"""One step of the model for clips that do not fit on the card at once: the tokens go through every layer in pieces.

As in Model.step, with the same kernels in the same order, so the clip has the same bits. What is large at once there is small here: every piece has its
own tensors, which go as soon as they are used, and the experts' inputs wait in 8 bits. The residual streams, 49 KB per token and by far the largest
part, can wait in locked RAM: a piece of them comes to the card before its attention and before its experts, and goes back changed.
If the card's memory runs out, the streams of one more piece go to RAM and only the work of the current piece is done again."""
import os
import time
import traceback
from dataclasses import replace

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import experts, fewer, kernels as k, nearby, stream_int10 as S10
from .cu import moved
from .layout import HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH, time_features, tokens
from .loader import lock, locked
from .order import places
from .second_sound import InPieces
from .when import looks
from .sharper import sharper

CHUNK = 8192                                                        # as in model.py: 32-bit products may depend on how many rows they have
LEAVE = 1.5                                                         # GB of RAM that stay free when more of a clip has to wait there
TILE = 128                                                          # keys in one tile of the attention kernels
ROW = 2 * STREAMS * WIDTH                                           # bytes of one token's streams


def _flag(name, default=True):
    """Runtime env toggle (0/false/off/no -> False, 1/true/on/yes -> True)."""
    v = os.environ.get(name)
    return default if v is None or v == "" else v.strip().lower() not in ("0", "false", "off", "no")


def _quant_kv_chunk(chunk):
    """Bit-exact k.quant_blocks(..., G=1024) on a [m, 1024] BF16 KV-group chunk via zero-copy [m//2, 2048] view
    (uses the precompiled D=2048, G=1024 kernel already in triton.zip & triton.sm86.zip)."""
    m = len(chunk)
    if m == 0:
        return torch.empty((0, 1024), dtype=torch.int8, device=chunk.device), torch.empty(0, device=chunk.device)
    if m % 2 == 0:
        q, s = k.quant_blocks(chunk.contiguous().view(m // 2, 2048))
        return q.view(m, 1024), s.view(m)
    pad = torch.zeros((m + 1, 1024), dtype=chunk.dtype, device=chunk.device)
    pad[:m] = chunk
    q, s = k.quant_blocks(pad.view((m + 1) // 2, 2048))
    return q.view(m + 1, 1024)[:m], s.view(m + 1)[:m]


def _lora_slice_1024(lora, kv):
    """Slices a K=8192 Lora to KV group `kv` (cols kv*1024..(kv+1)*1024), zero-padded to K=2048 to match precompiled _lora_in_k."""
    parts = []
    for a, b in lora.parts:
        p = torch.zeros((a.shape[0], 2048), dtype=a.dtype, device=a.device)
        p[:, :1024] = a[:, kv * 1024:(kv + 1) * 1024]
        parts.append((p, b))
    return type(lora)(parts)


class Piece:
    """Tokens a to b of clip number j, and what the layer has made of them so far."""
    def __init__(self, j, clip, a, b):
        self.j, self.a, self.b, self.n, start, self.sizes = j, a, b, b - a, 0, []
        for n in clip.sizes:
            self.sizes.append(max(0, min(b, start + n) - max(a, start)))
            start += n
        self.s = self.sq = self.ssc = self.room = self.last = self._d2h_ev = None


class Parts:
    """piece: tokens computed at once, a multiple of 128. waiting: tokens, from the end of the clip, whose streams wait in RAM. together: tokens for the experts at once. Lives as long as a clip."""
    trouble = staticmethod(lambda layer, tries: None)               # only for tests: may raise torch.cuda.OutOfMemoryError before any part of the work
    layer = -1                                                      # the layer at work, -1 at both ends of a step
    bias = want = None                                              # the plan's, for a clip that chooses its own experts: see loader.Plan
    beside = ()                                                     # for every clip its second sound in this step, or None: second_sound.InPieces

    def __init__(self, piece, waiting=0, device="cuda", memory=None, stream_int10=None, together=0):
        if piece < TILE or piece % TILE:
            raise ValueError(f"piece must be a multiple of {TILE}, not {piece}.")
        self.piece, self.waiting, self.device, self.pieces, self.moved = piece, waiting, torch.device(device), None, []
        self.stream_int10 = (S10.mode() == "on") if stream_int10 is None else bool(stream_int10)
        self._unpack_buf = None
        self.memory, self.rooms, self.free, self.shapes = memory, [], [], None                         # memory(bytes): locked RAM
        self.copied = self.copy_seconds = self.repeated = 0
        self._expert_batch_tokens = int(os.environ.get("MAGI2_EXPERTS_BATCH_TOKENS") or min(together, 122880))      # tokens that the experts take at once, if more than a piece
        self._h2d_stream = self._d2h_stream = self._spare = None
        self._slots, self._slot_state, self._slot_d2h_ev, self._slot_d2h_busy, self._slot_next = [], [], [], [], 0
        self._prefetched, self._active_slot, self._d2h_pending = {}, {}, []
        self._kept_h2d, self._kept_d2h_ev = None, {}

    def _use_async(self):
        return self.device.type == "cuda" and _flag("MAGI2_ASYNC_COPY", True)

    def _streams(self):
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream(self.device)
            self._d2h_stream = torch.cuda.Stream(self.device)
        return self._h2d_stream, self._d2h_stream

    def _reap_d2h(self, force_order=False):
        """Frees pending async D2H/H2D buffers on the default stream once done (or stream-ordered via wait_event), with zero record_stream()."""
        if not self._d2h_pending:
            return
        if not force_order:
            self._d2h_pending = [(buf, ev) for buf, ev in self._d2h_pending if not ev.query()]
            return
        if self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            for _, ev in self._d2h_pending:
                if not ev.query():
                    cur.wait_event(ev)
        self._d2h_pending.clear()

    def _drain_async(self):
        """Synchronizes async copy streams and releases all double-buffered piece slots and pending buffers."""
        if self.device.type == "cuda":
            if self._h2d_stream is not None:
                self._h2d_stream.synchronize()
            if self._d2h_stream is not None:
                self._d2h_stream.synchronize()
        self._prefetched.clear()
        self._active_slot.clear()
        self._d2h_pending.clear()
        self._slots.clear()
        self._slot_state.clear()
        self._slot_d2h_ev.clear()
        self._slot_d2h_busy.clear()
        self._slot_next = 0
        self._kept_h2d = None
        self._kept_d2h_ev.clear()
        self._unpack_buf = None
        for p in (p for some in self.pieces or [] for p in some):
            p._d2h_ev = None

    def _is_resident(self, p):
        return p.s is not None or p.sq is not None

    def _unpack_into_buf(self, p):
        if self._unpack_buf is None or self._unpack_buf.shape[0] < p.n:
            self._unpack_buf = None
            self._unpack_buf = torch.empty((p.n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
        dst = self._unpack_buf[:p.n]
        return S10.unpack_stream_int10(p.sq, p.ssc, out=dst)

    def _can_alloc_second_slot(self, slot_bytes):
        """Returns True if allocating a 2nd piece slot fits in already-reserved pool or leaves comfortable headroom above keep_free_gb."""
        cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        if cached >= slot_bytes:
            return True
        free = torch.cuda.mem_get_info(self.device)[0]
        spare = self._spare
        keep = spare.keep if (spare is not None and hasattr(spare, "keep")) else 1.0e9
        return free - (slot_bytes - cached) >= keep + 5e8

    def _pick_free_slot(self, n, allow_second=True):
        """Picks an idle free slot, allocates a 2nd slot for full-duplex overlap if allowed & Spare headroom permits, or falls back to the oldest free slot."""
        # piece is a cap. A clip or its final piece may have far fewer rows.
        # Grow an existing buffer only when a larger piece actually needs it.
        for idx, st in enumerate(self._slot_state):
            if st == "free" and (self._slot_d2h_ev[idx] is None or self._slot_d2h_ev[idx].query()):
                if self._slots[idx].shape[0] < n:
                    self._slots[idx] = torch.empty((n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
                    self._slot_d2h_ev[idx] = torch.cuda.current_stream(self.device).record_event()
                    self._slot_d2h_busy[idx] = False
                return idx
        if len(self._slots) == 0:
            buf = torch.empty((n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
            self._slots.append(buf)
            self._slot_state.append("free")
            self._slot_d2h_ev.append(torch.cuda.current_stream(self.device).record_event())
            self._slot_d2h_busy.append(False)
            return 0
        if len(self._slots) == 1 and allow_second:
            if self._can_alloc_second_slot(n * ROW):
                try:
                    buf = torch.empty((n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
                    self._slots.append(buf)
                    self._slot_state.append("free")
                    self._slot_d2h_ev.append(torch.cuda.current_stream(self.device).record_event())
                    self._slot_d2h_busy.append(False)
                    return 1
                except torch.cuda.OutOfMemoryError:
                    pass
        count = len(self._slots)
        for off in range(count):
            idx = (self._slot_next + off) % count
            if self._slot_state[idx] == "free":
                if self._slots[idx].shape[0] < n:
                    old_ev = self._slot_d2h_ev[idx]
                    if self._slot_d2h_busy[idx] and old_ev is not None and not old_ev.query():
                        self._d2h_pending.append((self._slots[idx], old_ev))
                    self._slots[idx] = torch.empty((n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
                    self._slot_d2h_ev[idx] = torch.cuda.current_stream(self.device).record_event()
                    self._slot_d2h_busy[idx] = False
                return idx
        return None

    def prefetch(self, p):
        """Best-effort async H2D of waiting piece p into a free double-buffered slot on h2d_stream. Returns True if launched."""
        if not self._use_async() or p is None or p.room is None or id(p) in self._prefetched or id(p) in self._active_slot:
            return False
        self._reap_d2h()
        try:
            idx = self._pick_free_slot(p.n, allow_second=True)
        except torch.cuda.OutOfMemoryError:
            return False
        if idx is None:
            return False
        h2d, _ = self._streams()
        slot_ev = self._slot_d2h_ev[idx]
        if slot_ev is not None:
            h2d.wait_event(slot_ev)
        if p._d2h_ev is not None:
            h2d.wait_event(p._d2h_ev)
        buf = self._slots[idx][:p.n]
        with torch.cuda.stream(h2d):
            buf.copy_(p.room, non_blocking=True)
            h2d_ev = h2d.record_event()
        self.copied += buf.nbytes
        self._slot_state[idx] = "prefetched"
        self._slot_d2h_ev[idx] = None
        self._slot_d2h_busy[idx] = False
        self._slot_next = (idx + 1) % len(self._slots)
        self._prefetched[id(p)] = (idx, buf, h2d_ev)
        return True

    def load_slot(self, p):
        """Loads piece p into a double-buffered slot (consuming any completed H2D prefetch). Must be paired with store() or release()."""
        if p.room is None:
            if self.stream_int10 and p.sq is not None:
                return self._unpack_into_buf(p)
            return p.s
        if not self._use_async():
            return self.load(p)
        cur = torch.cuda.current_stream(self.device)
        hit = self._prefetched.pop(id(p), None)
        if hit is None:
            idx = self._pick_free_slot(p.n, allow_second=False)
            if idx is None:
                return self.load(p)
            h2d, _ = self._streams()
            slot_ev = self._slot_d2h_ev[idx]
            if slot_ev is not None:
                h2d.wait_event(slot_ev)
            if p._d2h_ev is not None:
                h2d.wait_event(p._d2h_ev)
            buf = self._slots[idx][:p.n]
            with torch.cuda.stream(h2d):
                buf.copy_(p.room, non_blocking=True)
                h2d_ev = h2d.record_event()
            self.copied += buf.nbytes
            self._slot_d2h_ev[idx] = None
            self._slot_d2h_busy[idx] = False
            self._slot_next = (idx + 1) % len(self._slots)
        else:
            idx, buf, h2d_ev = hit
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record(cur)
        cur.wait_event(h2d_ev)
        t1.record(cur)
        self.moved.append((t0, t1))
        self._slot_state[idx] = "in_use"
        self._active_slot[id(p)] = idx
        return buf

    def release(self, p, s):
        """Releases a slot whose streams were read-only (unmodified in mix_in), skipping a redundant D2H copy."""
        if p.room is None:
            if not (self.stream_int10 and p.sq is not None):
                p.s = s
            return
        if not self._use_async():
            return
        idx = self._active_slot.pop(id(p), None)
        if idx is not None:
            self._slot_d2h_ev[idx] = torch.cuda.current_stream(self.device).record_event()
            self._slot_d2h_busy[idx] = False
            self._slot_state[idx] = "free"

    def release_other_slots(self, keep_piece):
        """Releases any idle slot not backing keep_piece's in-flight D2H (cuts Loop 2 peak by 1 slot before the last piece's feed_forward)."""
        if not self._use_async() or len(self._slots) <= 1 or self._active_slot or self._prefetched:
            return
        cur = torch.cuda.current_stream(self.device)
        keep_ev = keep_piece._d2h_ev if keep_piece is not None else None
        kept_slots, kept_state, kept_ev_list, kept_busy = [], [], [], []
        for idx, buf in enumerate(self._slots):
            st, ev, busy = self._slot_state[idx], self._slot_d2h_ev[idx], self._slot_d2h_busy[idx]
            if st == "free" and (keep_ev is None or ev is not keep_ev):
                if busy and ev is not None and not ev.query():
                    cur.wait_event(ev)
                continue
            kept_slots.append(buf)
            kept_state.append(st)
            kept_ev_list.append(ev)
            kept_busy.append(busy)
        self._slots, self._slot_state, self._slot_d2h_ev, self._slot_d2h_busy = kept_slots, kept_state, kept_ev_list, kept_busy
        self._slot_next = 0

    def release_slots(self):
        """Stream-orders and immediately frees all phase-scoped piece slots on the default stream so zero 1.2 GB buffers leak into chosen_pairs/experts."""
        self._unpack_buf = None
        if not self._slots and not self._prefetched:
            self._reap_d2h(force_order=True)
            return
        if self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            pref_ev = {idx: h2d_ev for idx, _, h2d_ev in self._prefetched.values()}
            for idx in range(len(self._slots)):
                st = self._slot_state[idx]
                if st == "prefetched":
                    ev = pref_ev.get(idx)
                    if ev is not None and not ev.query():
                        cur.wait_event(ev)
                elif st == "free" and self._slot_d2h_busy[idx]:
                    ev = self._slot_d2h_ev[idx]
                    if ev is not None and not ev.query():
                        cur.wait_event(ev)
        self._slots.clear()
        self._slot_state.clear()
        self._slot_d2h_ev.clear()
        self._slot_d2h_busy.clear()
        self._slot_next = 0
        self._prefetched.clear()
        self._active_slot.clear()
        self._reap_d2h(force_order=True)

    def prefetch_kept(self, sparse_obj, layer_i):
        """Asynchronously prefetches pinned s.kept[layer_i] (~1.6 MB) onto the GPU during attention Loop 1, allocating strictly on the default stream."""
        if not self._use_async() or sparse_obj is None or layer_i not in sparse_obj.kept:
            return
        src = sparse_obj.kept[layer_i]
        if not vars(src):
            return
        if self._kept_h2d is not None:
            _, _, old_ns, old_ev = self._kept_h2d
            self._kept_h2d = None
            if not old_ev.query():
                self._d2h_pending.append((old_ns, old_ev))
        h2d, _ = self._streams()

        def pin_host(x):
            if torch.is_tensor(x):
                return lock(x) if x.device.type == "cpu" and not x.is_pinned() else x
            if isinstance(x, (tuple, list)):
                return type(x)(pin_host(v) for v in x)
            return x
        pinned_src = SimpleNamespace(**{name: pin_host(v) for name, v in vars(src).items()})
        sparse_obj.kept[layer_i] = pinned_src

        copies = []

        def alloc_on_cur(x):
            if torch.is_tensor(x):
                dst = torch.empty(x.shape, dtype=x.dtype, device=self.device)
                copies.append((dst, x))
                return dst
            if isinstance(x, (tuple, list)):
                return type(x)(alloc_on_cur(v) for v in x)
            return x
        try:
            gpu_ns = SimpleNamespace(**{name: alloc_on_cur(v) for name, v in vars(pinned_src).items()})
        except torch.cuda.OutOfMemoryError:
            self._kept_h2d = None
            return
        prev_ev = self._kept_d2h_ev.pop((id(sparse_obj), layer_i), None)
        alloc_ev = torch.cuda.current_stream(self.device).record_event()
        with torch.cuda.stream(h2d):
            h2d.wait_event(alloc_ev)
            if prev_ev is not None:
                h2d.wait_event(prev_ev)
            for dst, src_t in copies:
                dst.copy_(src_t, non_blocking=True)
            h2d_ev = h2d.record_event()
        self._kept_h2d = (id(sparse_obj), layer_i, gpu_ns, h2d_ev)

    def take_kept(self, sparse_obj, layer_i):
        """Consumes prefetched s.kept[layer_i] (0 ms stall) or loads it onto the GPU."""
        if self._kept_h2d is not None and self._kept_h2d[0] == id(sparse_obj) and self._kept_h2d[1] == layer_i:
            _, _, gpu_ns, h2d_ev = self._kept_h2d
            self._kept_h2d = None
            torch.cuda.current_stream(self.device).wait_event(h2d_ev)
            return gpu_ns
        if self._kept_h2d is not None:
            _, _, old_ns, old_ev = self._kept_h2d
            self._kept_h2d = None
            if not old_ev.query():
                self._d2h_pending.append((old_ns, old_ev))
        if not self._use_async():
            return moved(sparse_obj.kept.get(layer_i, SimpleNamespace()), self.device)
        prev_ev = self._kept_d2h_ev.pop((id(sparse_obj), layer_i), None)
        if prev_ev is not None:
            torch.cuda.current_stream(self.device).wait_event(prev_ev)
        return moved(sparse_obj.kept.get(layer_i, SimpleNamespace()), self.device)

    def store_kept(self, sparse_obj, layer_i, kept):
        """Asynchronously copies kept (~1.6 MB) back to reusable pinned host tensors on d2h_stream without record_stream()."""
        if not self._use_async():
            sparse_obj.kept[layer_i] = moved(kept, "cpu")
            return
        prev = sparse_obj.kept.get(layer_i)
        cur = torch.cuda.current_stream(self.device)
        _, d2h = self._streams()
        ready_ev = cur.record_event()
        old_ev = self._kept_d2h_ev.pop((id(sparse_obj), layer_i), None)
        copies = []

        def make_pinned(x, reuse):
            if torch.is_tensor(x):
                if reuse is not None and torch.is_tensor(reuse) and reuse.device.type == "cpu" and reuse.is_pinned() and reuse.shape == x.shape and reuse.dtype == x.dtype:
                    dst = reuse
                else:
                    dst = locked(x.shape, x.dtype)
                copies.append((dst, x))
                return dst
            if isinstance(x, (tuple, list)):
                prev_seq = reuse if isinstance(reuse, (tuple, list)) and len(reuse) == len(x) else [None] * len(x)
                return type(x)(make_pinned(v, r) for v, r in zip(x, prev_seq))
            return x
        host_ns = SimpleNamespace(**{name: make_pinned(v, getattr(prev, name, None) if prev is not None else None) for name, v in vars(kept).items()})
        with torch.cuda.stream(d2h):
            d2h.wait_event(ready_ev)
            if old_ev is not None:
                d2h.wait_event(old_ev)
            for dst, src_t in copies:
                dst.copy_(src_t, non_blocking=True)
            done_ev = d2h.record_event()
        self._d2h_pending.append((kept, done_ev))
        sparse_obj.kept[layer_i] = host_ns
        self._kept_d2h_ev[(id(sparse_obj), layer_i)] = done_ev

    def record_share(self, sparse_obj, val):
        """Records Mamad-Attn exact-pair scalar without stalling the compute stream or using record_stream()."""
        if not self._use_async() or not torch.is_tensor(val) or not val.is_cuda:
            sparse_obj.shares.append(val.cpu() if torch.is_tensor(val) else val)
            return
        cur = torch.cuda.current_stream(self.device)
        _, d2h = self._streams()
        ready_ev = cur.record_event()
        dst = locked(val.shape, val.dtype)
        with torch.cuda.stream(d2h):
            d2h.wait_event(ready_ev)
            dst.copy_(val, non_blocking=True)
            done_ev = d2h.record_event()
        self._d2h_pending.append((val, done_ev))
        sparse_obj.shares.append(dst)

    def _make_look(self, model):
        """Gates Spare checks in async mode so we avoid ~9,700 cuMemGetInfo calls/step while still checking at every phase boundary and pool growth."""
        self._spare = model.look
        if not self._use_async():
            return lambda force=False: model.look(max(self.layer, 0))
        d = self.device
        state = {"reserved": -1}

        def gated(force=False):
            self._reap_d2h()
            if not force:
                reserved = torch.cuda.memory_reserved(d)
                allocated = torch.cuda.memory_allocated(d)
                if reserved <= state["reserved"] or reserved - allocated <= 3e8:
                    return
            model.look(max(self.layer, 0))
            state["reserved"] = torch.cuda.memory_reserved(d)
        return gated

    # ---- where the streams are

    def cut(self, clips):
        """The pieces of every clip. RAM that was locked in an earlier step is used again."""
        if self.pieces is None or self.shapes != [tuple(c.sizes) for c in clips]:
            self.shapes, self.free = [tuple(c.sizes) for c in clips], list(self.rooms)
            self.pieces, left = [[Piece(j, c, a, min(a + self.piece, c.T)) for a in range(0, c.T, self.piece)] for j, c in enumerate(clips)], self.waiting
            for p in reversed([p for some in self.pieces for p in some]):
                if left > 0:
                    self.lock(p)
                    left -= self.piece
        for p in (p for some in self.pieces for p in some):
            p.s = p.sq = p.ssc = p.last = p._d2h_ev = None
        return self.pieces

    def lock(self, p):
        if self.memory is None:
            from .loader import Memory
            self.memory = lambda size: Memory(size, self.device)
        room = min((room for room in self.free if room.size >= p.n * ROW), key=lambda room: room.size, default=None)
        if room is None:
            room = self.memory(p.n * ROW)
            self.rooms.append(room)
        else:
            self.free.remove(room)
        p.room = room.data[:p.n * ROW].view(torch.bfloat16).view(p.n, STREAMS * WIDTH)

    @property
    def ram_bytes(self):
        return sum(room.size for room in self.rooms)

    @staticmethod
    def ram():
        from .settings import free_ram_gb
        return free_ram_gb()

    def close(self):
        """Gives the RAM back."""
        self._drain_async()
        for p in (p for some in self.pieces or [] for p in some):
            p.s = p.sq = p.ssc = p.room = p.last = p._d2h_ev = None
        for room in self.rooms:
            room.close()
        self.rooms, self.free, self.pieces = [], [], None

    def copy(self, to, source):
        """On the card's own queue, so nothing overtakes it. The time is read at the end of the step."""
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2)) if self.device.type == "cuda" else (None, None)
        if start:
            start.record()
        to.copy_(source, non_blocking=True)
        if end:
            end.record()
            self.moved.append((start, end))
        self.copied += to.nbytes

    def load(self, p):
        if p.room is None:
            if self.stream_int10 and p.sq is not None:
                return S10.unpack_stream_int10(p.sq, p.ssc)
            return p.s
        if p._d2h_ev is not None and self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record(cur)
            cur.wait_event(p._d2h_ev)
            t1.record(cur)
            self.moved.append((t0, t1))
            p._d2h_ev = None
        s = torch.empty((p.n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
        self.copy(s, p.room)
        return s

    def store(self, p, s):
        if p.room is None:
            if self.stream_int10:
                if p.sq is None:
                    p.sq, p.ssc = S10.pack_stream_int10(s)
                else:
                    S10.pack_stream_int10(s, out_q=p.sq, out_sc=p.ssc)
                p.s = None
            else:
                p.s = s
            return
        if not self._use_async():
            self.copy(p.room, s)
            return
        cur = torch.cuda.current_stream(self.device)
        _, d2h = self._streams()
        idx = self._active_slot.pop(id(p), None)
        ready_ev = cur.record_event()
        with torch.cuda.stream(d2h):
            d2h.wait_event(ready_ev)
            p.room.copy_(s, non_blocking=True)
            d2h_ev = d2h.record_event()
        p._d2h_ev = d2h_ev
        self.copied += s.nbytes
        if idx is not None:
            self._slot_d2h_ev[idx] = d2h_ev
            self._slot_d2h_busy[idx] = True
            self._slot_state[idx] = "free"
        else:
            self._reap_d2h()
            self._d2h_pending.append((s, d2h_ev))
            large = [i for i, (b, _) in enumerate(self._d2h_pending) if torch.is_tensor(b) and b.nbytes >= 10_000_000]
            while len(large) >= 2:
                pos = large.pop(0)
                old_buf, old_ev = self._d2h_pending.pop(pos)
                large = [i - 1 if i > pos else i for i in large]
                if not old_ev.query():
                    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t0.record(cur)
                    cur.wait_event(old_ev)
                    t1.record(cur)
                    self.moved.append((t0, t1))
                    old_ev.synchronize()
                del old_buf

    def timed(self):
        """Seconds of the step that went into copies."""
        self.copy_seconds = sum(a.elapsed_time(b) for a, b in self.moved) / 1e3 if self.moved else 0.
        self.moved = []

    def safe(self, work, here=None):
        """work(), again if the card's memory runs out: first after the pool gave back what it holds, then with the streams of one more piece in RAM.
        work must leave everything as it was until its last allocation is made."""
        tries = 0
        while True:
            try:
                self.trouble(self.layer, tries)
                return work()
            except torch.cuda.OutOfMemoryError as e:
                traceback.clear_frames(e.__traceback__)
                error = e.with_traceback(None)
            self._drain_async()
            if tries:
                p = next((p for some in reversed(self.pieces) for p in reversed(some) if self._is_resident(p) and p is not here), None)
                if p is not None and not self.free and self.ram() < p.n * ROW / 1e9 + LEAVE:
                    p = None                                            # the system would close the program: better slower, or a message
                if p is None:
                    try:
                        raise error
                    finally:
                        del error                                       # else it would keep itself, and all that this step holds on the card
                self.lock(p)
                if p.sq is not None:
                    evict = 512
                    for i in range(0, p.n, evict):
                        j = min(p.n, i + evict)
                        try:
                            tmp = S10.unpack_stream_int10(p.sq[i:j], p.ssc[i:j])
                            self.copy(p.room[i:j], tmp)
                            del tmp
                        except torch.cuda.OutOfMemoryError as e_ev:
                            traceback.clear_frames(e_ev.__traceback__)
                            p.room[i:j].copy_(S10.unpack_stream_int10(p.sq[i:j].cpu(), p.ssc[i:j].cpu()))
                            self.copied += p.room[i:j].nbytes
                    p.sq = p.ssc = None
                else:
                    self.copy(p.room, p.s)
                    p.s = None
                self.waiting += self.piece
            tries, self.repeated = tries + 1, self.repeated + 1
            if self.device.type == "cuda":
                torch.cuda.synchronize()                                # the pool can only give back what the card has finished with
            torch.cuda.empty_cache()

    # ---- the ends of the step

    def embed(self, model, c, pieces, video, audio, tv, ta):
        """Model.embed_state, piece by piece."""
        times = torch.zeros(c.T, device=self.device)
        times[:c.V], times[c.S:c.S + c.A] = tv, ta
        seen = looks(c, times)
        def make(p):
            s = torch.empty((p.n, STREAMS * WIDTH), device=self.device, dtype=torch.bfloat16)
            for name, rows, more, first in (("video", tokens(video), seen, 0), ("audio", audio, c.refs[1], c.S)):
                count = len(rows) + (0 if more is None else len(more))
                a, b = max(p.a - first, 0), min(p.b - first, count)
                if a < b:
                    rows = (rows if more is None else torch.cat((rows, more))).float()
                    for q in range(a // CHUNK * CHUNK, b, CHUNK):          # the same products as for the whole clip
                        i, j = max(q, a), min(q + CHUNK, b)
                        s[first + i - p.a:first + j - p.a] = F.linear(rows[q:q + CHUNK], *model.embed[name]).bfloat16()[i - q:j - q]
            first = c.T - len(c.text)
            if p.b > first:
                a = max(p.a, first)
                s[a - p.a:] = c.text[a - first:p.b - first]
            s[:, :64] = time_features(64, times[p.a:p.b]).bfloat16()
            return s

        for p in pieces:
            self.store(p, self.safe(lambda: make(p), p))

    def velocities(self, model, c, pieces):
        """Model.velocities, piece by piece."""
        spans = [(w, q, min(first + n, q + CHUNK)) for w, first, n in ((model.final[0], 0, c.V), (model.final[1], c.S, c.A)) for q in range(first, first + n, CHUNK)]
        parts, open_ = [], {}
        def make(w, a, b):
            t = torch.empty((b - a, STREAMS * WIDTH), device=self.device)
            for p in pieces:
                if p.a < b and a < p.b:
                    i0, i1 = max(a - p.a, 0), min(p.b, b) - p.a
                    d0, d1 = max(p.a, a) - a, min(p.b, b) - a
                    if self.stream_int10 and p.room is None and p.sq is not None:
                        t[d0:d1] = S10.unpack_stream_int10(p.sq[i0:i1], p.ssc[i0:i1])
                    elif p in open_:
                        t[d0:d1] = open_[p][i0:i1]
                    else:
                        t[d0:d1] = p.room[i0:i1].to(self.device)
            for rows in t.split(1024):                              # in place and in small parts: a third of the memory
                rows.mul_(torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6))
            return F.linear(t, w)

        for w, a, b in spans:
            for p in pieces:
                if p.a < b and a < p.b and p not in open_ and not (self.stream_int10 and p.room is None and p.sq is not None):
                    open_[p] = self.safe(lambda: self.load(p), p)
            for p in [p for p in open_ if p.b <= a]:
                del open_[p]
            parts.append(self.safe(lambda: make(w, a, b)))
        n = -(-c.V // CHUNK)
        return torch.cat(parts[:n]).reshape(*c.grid, -1).permute(3, 0, 1, 2), torch.cat(parts[n:])

    # ---- one layer

    def step(self, model, clips, states, tv, ta, plan, loader, tick):
        each = lambda t: t if isinstance(t, list) else [t] * len(clips)
        self.bias, self.want, self.top_k = getattr(plan, "bias", None), plan.want if getattr(plan, "own", None) else None, getattr(model, "top_k", 8)
        cut, self.look = self.cut(clips), self._make_look(model)      # keeps a part of the card free without ~9,700 redundant driver queries
        try:
            for c, some, state, *t in zip(clips, cut, states, each(tv), each(ta)):
                self.embed(model, c, some, *state[:2], *t)
            self.beside = [InPieces(self, model, c.second, c.second.begins(state), t) if getattr(c, "second", None) else None for c, state, t in zip(clips, states, each(ta))]
            for i in range(LAYERS):
                self.layer, layer = i, model.layer(i)
                shared = layer.lora
                for c, some, second in zip(clips, cut, self.beside):
                    if getattr(c, "loras", None) is not None:               # all clips of a pass have the same
                        layer.lora = c.loras.get(i, {})
                    if second:
                        second.begin(layer)
                    attention(self, sharper(layer, c), c, some, second=second)
                    if second:
                        second.forward(layer, self.bias)
                    if c.sparse and i == LAYERS - 1:
                        if self._d2h_stream is not None:
                            self._d2h_stream.synchronize()
                        c.sparse.report(c.sparse.on())
                if layer.moe:
                    self.experts(model, layer, clips, [p for some in cut for p in some], plan, loader)
                layer.lora = shared
                del layer
                model.layer_done(i)
                tick()
            self.layer = -1
            out = [(*self.velocities(model, c, some), *([self.safe(lambda: model.velocity(second.s, 1))] if second else [])) for c, some, second in zip(clips, cut, self.beside)]
        finally:
            self.layer = -1
            self._spare, self.beside = None, ()
            self._drain_async()
            for p in (p for some in cut for p in some):
                p.s = p.sq = p.ssc = p.last = None
        if self.moved:
            torch.cuda.synchronize()
        self.timed()
        return out

    def experts(self, model, layer, clips, pieces, plan, loader):
        split, note = getattr(plan, "split", None), getattr(plan, "note", None)
        async_mode = self._use_async()
        megabatch_on = self.device.type == "cuda" and self._expert_batch_tokens > self.piece and _flag("MAGI2_EXPERTS_MEGABATCH")
        by_clip = [[p for p in pieces if p.j == j] for j in range(len(clips))]
        if self.want:
            self.want(layer.i - 2, torch.stack([sum(p.asked for p in some) for some in by_clip]))
            for p in pieces:
                p.asked = None
        clip_groups = [None] * len(clips)
        grp_now = [None] * len(clips)
        try:
            for h in range(HEADS):
                bank = loader.get((layer.i, h))
                found = [None] * len(clips)
                for level, some in split(layer.i - 2, h, bank["level"]) if split and "decode" not in bank else [(bank["level"], range(len(clips)))]:
                    weights = self.safe(lambda: bank["decode"]() if "decode" in bank else experts.decode_planes(bank["data"], bank["where"], level, bank["side"]))
                    for j in some:
                        cp = by_clip[j]
                        if h % 4 == 0:
                            use_mb = megabatch_on and len(cp) > 1 and not any(p.raw for p in cp)
                            clip_groups[j] = _expert_groups(cp, max(self.piece, self._expert_batch_tokens)) if use_mb else [[p] for p in cp]
                            grp_now[j] = [None] * len(clip_groups[j])
                        calls = []
                        g_idx = 0
                        while g_idx < len(clip_groups[j]):
                            grp = clip_groups[j][g_idx]
                            if len(grp) == 1:
                                p = grp[0]
                                energy, most = self.safe(lambda: head(layer, weights, p, h), p)
                                calls.append((energy, most, p.tok[h], p.counts[h], p.a))
                                if not async_mode:
                                    self.look()
                                g_idx += 1
                            else:
                                try:
                                    calls.append(head_group(layer, weights, grp, h, grp_now[j], g_idx))
                                    g_idx += 1
                                except torch.cuda.OutOfMemoryError as e:
                                    traceback.clear_frames(e.__traceback__)
                                    buf = grp_now[j][g_idx]
                                    grp_now[j][g_idx] = None
                                    if buf is not None and h % 4 > 0:
                                        a0 = grp[0].a
                                        for p in grp:
                                            off = p.a - a0
                                            p.now = buf[off:off + p.n]                # no copy: there is no memory for one
                                    del buf
                                    torch.cuda.empty_cache()
                                    self._expert_batch_tokens = max(self.piece, self._expert_batch_tokens // 2)
                                    clip_groups[j][g_idx:g_idx + 1] = [[p] for p in grp]
                                    grp_now[j][g_idx:g_idx + 1] = [None] * len(grp)
                        found[j] = energies_grouped(calls, clips[j].sizes)
                        del calls
                        if self.beside[j]:
                            self.beside[j].head(layer, weights, h)
                    weights = None
                note(layer.i - 2, h, found) if note else model.note(plan, layer.i, h, found)
                loader.release()
                del bank
                if async_mode:
                    if h % 4 == 3:
                        self.look(True)                              # keeps keep_free_gb free
                    else:
                        self._reap_d2h()
        finally:
            grp_now.clear()
        for second in filter(None, self.beside):
            second.merge(layer)
        for p in pieces:
            p.last = self.safe(lambda: finish(layer, p.hidden, p.sizes, p), p), p.post, p.res
            p.hidden = p.results = p.tok = p.w = p.counts = p.post = p.res = p.raw = p.after = None
            self.look()
        if async_mode:
            self.look(True)


def attention(parts, layer, c, pieces, may=True, second=None):
    """The streams get what the last layer's experts gave and this layer's attention. Leaves in every piece the input of its experts, and what its
    feed-forward part has made so far; in a layer without experts that is finished. may: whether it can be Mamad-Attn. second: the clip's second sound."""
    T, n, d = c.T, k.cdiv(c.T, TILE), parts.device
    lora, lora_out = layer.lora.get("attention.linear_qkv"), layer.lora.get("attention.linear_proj")
    plain = layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1
    norms = (layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous()) if plain else None
    chosen = may and plain and by_choice(layer, c)                     # Mamad-Attn: queries, keys and values of the whole clip first, then all of it at once
    if may and plain and c.sparse and c.sparse.broken and c.sparse.on() and not c.sparse.whole(layer.i, True):
        c.sparse.failed += 1                                            # for the report's line of this step
    v = parts.safe(lambda: torch.empty((8, T, 128), dtype=torch.bfloat16, device=d))
    if chosen:
        whole = parts.safe(lambda: [torch.empty((64, n * TILE, 128), dtype=torch.int8, device=d), torch.empty((64, n * TILE), device=d)])
        key, sk = parts.safe(lambda: torch.empty_like(v)), None
        parts.prefetch_kept(c.sparse, layer.i)
    elif plain:
        key, sk = parts.safe(lambda: (torch.empty((8, n, TILE, 128), dtype=torch.int8, device=d), torch.empty((8, n), device=d)))
    else:
        key, sk = parts.safe(lambda: torch.empty_like(v)), None

    def more(p):
        return lora and (p.more, lora.part()[1])

    def products(p):
        """Queries, keys and values in 16 bits, for the layers with a matrix per kind or a LoRA."""
        start = 0
        for kind, m in enumerate([p.n] if layer.qkv.mods == 1 else p.sizes):
            if m:
                sl = slice(start, start + m)
                raw = k.mm8(p.xq[sl], p.sx[sl], *layer.qkv(kind))
                if lora:
                    lora.up(p.more[sl], raw, p.sizes if layer.qkv.mods == 1 else [m if j == kind else 0 for j in range(3)])
                yield kind, sl, raw
            start += m

    first_w = next((q for q in pieces if q.room is not None), None)
    if first_w is not None:
        parts.prefetch(first_w)

    for idx_p, p in enumerate(pieces):
        next_w = next((pieces[j] for j in range(idx_p + 1, len(pieces)) if pieces[j].room is not None), None)

        def begin():
            s = parts.load_slot(p)
            modified = p.last is not None
            x, post, res = k.mix(s, p.last, layer.mixers[0], p.sizes)
            p.last, p.post, p.res = None, post, res                         # the streams have it now
            if modified or (not parts._use_async() and not (parts.stream_int10 and p.room is None and p.sq is not None)):
                parts.store(p, s)
            else:
                parts.release(p, s)
            return x
        x = parts.safe(begin, p)
        if getattr(c, "look", None) and c.look.on:
            parts.safe(lambda: c.look.see(layer, x, p.a), p)
        if second:
            second.see(x, p.a)
        if next_w is not None:
            parts.prefetch(next_w)
        elif p.room is not None:
            parts.release_other_slots(p)

        def quantise():
            p.g, start = torch.empty((p.n, 64), device=d), 0
            for kind, m in enumerate(p.sizes if len(layer.gate) > 1 else [p.n]):
                k.gates(x[start:start + m], layer.gate[kind], p.g[start:start + m])
                start += m
            p.xq, p.sx = k.quant_in(x, layer.norm, p.sizes)
            p.more = lora and lora.down(x, p.sizes, layer.norm)
        parts.safe(quantise, p)
        del x

        def keys():
            if chosen:
                (w, sw), low = layer.qkv(), more(p)
                q, sq = k.queries8(p.xq, p.sx, w, sw, norms[0], c.rope[p.a:p.b], low)
                whole[0][:, p.a:p.a + q.shape[1]], whole[1][:, p.a:p.a + q.shape[1]] = q, sq
                del q, sq
                raw = k.mm8(p.xq, p.sx, w[8192:9216], sw[8192:9216])
                k.norm_rope(k.lora_out(low[0], low[1][8192:9216], raw) if low else raw, 0, 8, norms[1], c.rope, key, p.a)
                v[:, p.a:p.b] = k.values16(p.xq, p.sx, w, sw, low).view(p.n, 8, 128).transpose(0, 1)
            elif plain:
                a, m = p.a // TILE, k.cdiv(p.n, TILE)
                key[:, a:a + m], sk[:, a:a + m] = k.keys8(p.xq, p.sx, *layer.qkv(), norms[1], c.rope[p.a:p.b], more(p))
                v[:, p.a:p.b] = k.values16(p.xq, p.sx, *layer.qkv(), more(p)).view(p.n, 8, 128).transpose(0, 1)
            else:
                for kind, sl, raw in products(p):
                    k.norm_rope(raw, 8192, 8, layer.k_norm[kind if len(layer.k_norm) > 1 else 0], c.rope, key, p.a + sl.start)
                    v[:, p.a + sl.start:p.a + sl.stop] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
        parts.safe(keys, p)
        if chosen:
            p.xq = p.sx = p.more = None
        parts.look()
    parts.release_slots()
    if second:
        second.attention(layer, key, sk, v)

    if chosen:
        whole += [key, v]
        key = v = sv = result = None
        try:
            result = chosen_pairs(parts, layer, c, whole, pieces, lora_out)
        except Exception as e:                                          # no room, a kernel's error or a wrong result
            traceback.clear_frames(e.__traceback__)                     # they hold the tables
            c.sparse.missed(layer, e)
        if result is None:
            whole.clear()
            parts._drain_async()
            torch.cuda.empty_cache()
            for p in pieces:
                p.g = p.xq = p.sx = p.more = None
            return attention(parts, layer, c, pieces, False, second)    # the streams have the last branch already (p.last is None), so the input comes out of them once more
    elif not plain:
        key, sk = parts.safe(lambda: k.pack(key, False))
    if not chosen:
        v, sv = parts.safe(lambda: k.pack(v, True))
        if parts._use_async():
            parts._reap_d2h(force_order=True)
            parts.look(True)

    first_w = next((q for q in pieces if q.room is not None), None)
    if first_w is not None:
        parts.prefetch(first_w)

    for idx_p, p in enumerate(pieces):
        next_w = next((pieces[j] for j in range(idx_p + 1, len(pieces)) if pieces[j].room is not None), None)

        def attend():
            if chosen:
                x8, s8, low = result
                return output(x8[p.a:p.b], s8[p.a:p.b], None if low is None else low[p.a:p.b])
            if plain:
                q = k.queries8(p.xq, p.sx, *layer.qkv(), norms[0], c.rope[p.a:p.b], more(p))
            else:
                q = torch.empty((64, p.n, 128), dtype=torch.bfloat16, device=d)
                for kind, sl, raw in products(p):
                    k.norm_rope(raw, 0, 64, layer.q_norm[kind if len(layer.q_norm) > 1 else 0], c.rope[p.a:p.b], q, sl.start)
                    del raw
                q = k.quantise(q, 0)
            out = nearby.attend(k, (*q, key, sk, v, sv), layer.sinks, T, p.g, c.near, p.a) if getattr(c, "close", False) else k.attend_part(*q, key, sk, v, sv, layer.sinks, T, p.g)
            del q
            return output(*k.quant_blocks(out), lora_out and lora_out.down(out, p.sizes))

        def output(xq, sx, low):
            start = 0
            x = torch.empty((p.n, WIDTH), dtype=torch.bfloat16, device=d)
            for kind, m in enumerate([p.n] if layer.proj.mods == 1 else p.sizes):
                if m:
                    k.mm8(xq[start:start + m], sx[start:start + m], *layer.proj(kind), dst=x[start:start + m], bm=256)
                start += m
            return lora_out.up(low, x, p.sizes) if lora_out else x
        x = parts.safe(attend, p)
        p.xq = p.sx = p.g = p.more = None

        def between():
            s = parts.load_slot(p)
            y, post, res = k.mix(s, (x, p.post, p.res), layer.mixers[1], p.sizes)
            p.post, p.res = post, res
            if layer.moe:
                parts.store(p, s)
            return y, s
        x, s = parts.safe(between, p)
        if next_w is not None:
            parts.prefetch(next_w)
        elif p.room is not None and layer.moe:
            parts.release_other_slots(p)
        if layer.moe:
            del s
            hidden, src = parts.safe(lambda: feed_forward(layer, x, p.sizes), p)
            del x

            def route():
                y = src.view(-1, HEADS, 512).contiguous()
                top_k = getattr(parts, "top_k", 8)
                p.tok, p.w, p.counts = k.route_all(y, layer.router, parts.bias(layer.i - 2, layer.bias) if parts.bias else layer.bias, ROUTE_SCALE, *(() if top_k == 8 else (top_k,)))
                if parts.want:
                    p.asked = fewer.wanted(y, layer.router, layer.bias, ROUTE_SCALE, c.sizes, p.a, top_k, c.stretches)
                extra = layer.lora.get("experts")
                p.raw = {h: y[:, h].clone() for h in extra.heads} if extra else {}
                p.inputs = [[experts.quantise(y[:, h]) for h in range(first, first + 4)] for first in range(0, HEADS, 4)]
            parts.safe(route, p)
            p.hidden, p.results, p.now, p.after = hidden, [], None, None
            del hidden, src
        else:
            ff = parts.safe(lambda: finish(layer, feed_forward(layer, x, p.sizes)[0], p.sizes), p)
            k.mix(s, (ff, p.post, p.res))
            parts.store(p, s)
            p.post = p.res = None
            del x, s, ff
        parts.look()
    parts.release_slots()
    if parts._use_async():
        parts.look(True)


def by_choice(layer, c):
    """Whether this layer gets Mamad-Attn now."""
    s = c.sparse
    if not s or s.choice.method != "mamad" or s.plain or s.broken or not s.on() or s.whole(layer.i, True):
        return False
    from . import mamad
    return mamad.fits(layer, c)


def chosen_pairs(parts, layer, c, whole, pieces, lora_out):
    """mamad.branch() from the queries and their scales, keys and values that the pieces have made. whole: a list with them, emptied here.
    -> the result in 8 bits [T, 8192] with its scales, as k.quant_blocks() gives it, and what the LoRA of the output matrix takes from it."""
    from . import mamad_check as check, sparse
    M = sparse.engine_of(c.sparse.choice)
    other = not hasattr(M, "run_ranges")                                # 0.7 computes only whole clips: 0.5 does this one from now on, with its own check
    if other:
        from . import mamad05 as M
        c.sparse.say(f"Attention: Mamad-Attn 0.5 instead of {c.sparse.choice.version}, because this clip is computed in pieces.", True)
        c.sparse.choice, c.sparse.error = replace(c.sparse.choice, version="0.5"), None
    s, T, V, d = c.sparse, c.T, c.V // TILE * TILE, parts.device
    # What a layer keeps for its next step (1.6 MB) waits in RAM. On the card it would lie between the large tensors, and ComfyUI's pool (cudaMallocAsync) could
    # neither give those places back nor join them: in a clip of 30 s more and more layers found no room, from step 5 on
    kept, want, rows, made = parts.take_kept(s, layer.i), None, None, []
    if other:
        s.kept.clear()                                                  # what 0.7 keeps for a step is not what 0.5 needs
        kept = SimpleNamespace()
    if not hasattr(kept, "size"):
        kept.size = parts.safe(lambda: M.value_matrix(*layer.proj()))
    gate = parts.safe(lambda: torch.cat([p.g for p in pieces]))
    for p in pieces:
        p.g = None
    if s.error is None:                                                 # once per clip, like mamad_check.check()
        try:
            rows = check.rows_of(c.V, d)
            want = check.exact_rows(*whole, layer.sinks, gate, rows)
        except torch.cuda.OutOfMemoryError as e:
            traceback.clear_frames(e.__traceback__)
            s.error = -1.
            s.say("Mamad-Attn was not checked on this card: no room for it.")
    v, key = whole.pop(), whole.pop()
    packed, first = [*whole, *parts.safe(lambda: M.pack_keys(key, layer.k_norm[0]))], M.first_frame(c)
    whole.clear()
    del key
    more = {"exact": parts.safe(lambda: M.exact_rows(*packed, v, layer.sinks, gate, T, V, first))} if hasattr(M, "exact_rows") else {}
    packed += parts.safe(lambda: (*M.pack_values(v), M.value_sizes(v, kept.size, V, k.cdiv(T, TILE))))
    del v

    def shrink(out):
        x8, s8, low = torch.empty((T, 8192), dtype=torch.int8, device=d), torch.empty((T, 8), device=d), None
        for i in range(0, T, CHUNK):
            j = min(T, i + CHUNK)
            x8[i:j], s8[i:j] = k.quant_blocks(out[i:j])
            if lora_out:
                a = lora_out.down(out[i:j], [j - i, 0, 0])
                low = torch.empty((T, a.shape[1]), dtype=a.dtype, device=d) if low is None else low
                low[i:j] = a
        return x8, s8, low

    def take(out):
        if want is not None:
            check.judge(layer, c, want, out[rows])
        made.extend(parts.safe(lambda: shrink(out)))

    if _flag("MAGI2_OUT_KV", True) and M.has_near4_kv():
        state = {}
        fast_quant = _flag("MAGI2_MAMAD_FAST", True) and hasattr(M, "quant_kv_strided") and M.has_fn("near", "quant_kv_strided")
        fast_lora = _flag("MAGI2_MAMAD_FAST", True) and hasattr(M, "lora_down_kv_add") and M.has_fn("near", "lora_down_kv_add")

        def prepare():
            state["x8"], state["s8"] = parts.safe(lambda: (torch.empty((T, 8192), dtype=torch.int8, device=d), torch.empty((T, 8), device=d)))
            if lora_out:
                rank = lora_out.part()[0].shape[0]
                if fast_lora and rank % 32 == 0 and len(lora_out.parts) == 1:
                    state["low"] = parts.safe(lambda: torch.empty((T, rank), dtype=torch.float32, device=d))
                    state["buf_x"] = None
                else:
                    state["low"] = parts.safe(lambda: torch.zeros((T, rank), dtype=torch.float32, device=d))
                    state["buf_x"] = parts.safe(lambda: torch.zeros((min(max(V, 1), CHUNK), 2048), dtype=torch.bfloat16, device=d))
            else:
                state["low"] = state["buf_x"] = None
            if want is not None:
                state["have"] = parts.safe(lambda: torch.empty((len(rows), 8192), dtype=torch.bfloat16, device=d))
                in_v = rows < V
                state["in_v"], state["rows_v"] = in_v, rows[in_v]
            else:
                state["have"] = None

        def take_kv(kv, out_kv):
            x8, s8, low, buf_x, have = state["x8"], state["s8"], state["low"], state["buf_x"], state["have"]
            col = slice(kv * 1024, (kv + 1) * 1024)
            if have is not None and len(state["rows_v"]):
                have[state["in_v"], col] = out_kv[state["rows_v"]]
            if fast_quant:
                M.quant_kv_strided(out_kv, x8, s8, kv)
            else:
                for i in range(0, V, CHUNK):
                    j = min(V, i + CHUNK)
                    q_c, s_c = parts.safe(lambda: _quant_kv_chunk(out_kv[i:j]))
                    x8[i:j, col] = q_c
                    s8[i:j, kv] = s_c
            if lora_out:
                if buf_x is None:
                    M.lora_down_kv_add(out_kv, lora_out.part()[0], low, kv)
                else:
                    lora_kv = parts.safe(lambda: _lora_slice_1024(lora_out, kv))
                    for i in range(0, V, CHUNK):
                        j = min(V, i + CHUNK)
                        m = j - i
                        buf_x[:m, :1024] = out_kv[i:j]
                        a = parts.safe(lambda: lora_kv.down(buf_x[:m], [m, 0, 0]))
                        low[i:j].add_(a)

        def take_exact(base, out_chunk):
            x8, s8, low, have = state["x8"], state["s8"], state["low"], state["have"]
            count = len(out_chunk)
            end = base + count
            if have is not None:
                hit = (rows >= base) & (rows < end)
                if hit.any():
                    have[hit] = out_chunk[rows[hit] - base]
            q_c, s_c = parts.safe(lambda: k.quant_blocks(out_chunk))
            x8[base:end], s8[base:end] = q_c, s_c
            if lora_out:
                low[base:end] = parts.safe(lambda: lora_out.down(out_chunk, [count, 0, 0]))

        def take_done():
            state["buf_x"] = None
            if want is not None:
                check.judge(layer, c, want, state["have"])
            made.extend((state["x8"], state["s8"], state["low"]))

        take.kv_stream = (prepare, take_kv, take_exact, take_done)

    read, chosen = M.shares(s.level, layer.i, M.table(s, c.V))
    parts._reap_d2h(force_order=True)
    parts.look(True)
    share = M.run_ranges(parts.safe, packed, layer.sinks, T, V, gate, read, chosen, kept, s.level, take, first, **more)
    parts.store_kept(s, layer.i, kept)
    parts.record_share(s, M.pairs(share, V, T, first))
    parts._reap_d2h(force_order=True)
    return made


def feed_forward(layer, x, sizes):
    """model.feed_forward up to the hidden values: those, per kind of token, and the experts' input."""
    from .model import gated_up
    xq, sx = k.quant_in(x, layer.mlp_norm, sizes)
    up, start, hidden = [pair[0] for pair in layer.ffn], 0, []
    names = ("mlp.shared_gate_up_proj", "mlp.shared_down_proj", "mlp.modality_gate_up_proj", "mlp.modality_down_proj") if layer.moe else ("mlp.gate_up_proj", "mlp.down_proj")
    lora = [layer.lora.get(name) for name in names]
    for kind, n in enumerate(sizes):
        if n:
            sl, only = slice(start, start + n), [n if j == kind else 0 for j in range(3)]
            hidden.append((kind, sl, only, [gated_up(xq[sl], sx[sl], *w(kind), lora[2 * i], kind, x[sl], layer.mlp_norm, lora[2 * i + 1]) for i, w in enumerate(up)]))
        start += n
    if not layer.moe:
        return hidden, None
    src, more = k.mm8(xq, sx, *layer.split(), bm=256), layer.lora.get("mlp.split_linear")
    return hidden, more.up(more.down(x, sizes, layer.mlp_norm), src, sizes) if more else src


def finish(layer, hidden, sizes, p=None):
    """The rest of model.feed_forward. p: the piece with what the experts add to it."""
    ff = torch.empty((sum(sizes), WIDTH), dtype=torch.bfloat16, device=layer.sinks.device)
    lora = [layer.lora.get(name) for name in (("mlp.shared_down_proj", "mlp.modality_down_proj") if layer.moe else ("mlp.down_proj",))]
    for kind, sl, only, made in hidden:
        k.down(*(x for i, (values, _) in enumerate(made) for x in (values, *layer.ffn[i][1](kind))), out=ff[sl])
        for i in reversed(range(len(made))):
            if lora[i]:
                lora[i].up(made[i][1], ff[sl], only)
    if p:
        if p.after is not None:
            layer.lora["mlp.merge_linear"].up(p.after, ff, sizes)
        k.mm8(torch.cat([q for q, _ in p.results], 1), torch.cat([s for _, s in p.results], 1), *layer.merge(), out=ff, bm=256)
    return ff


def head(layer, weights, p, h):
    """The experts of one head for one piece. Four heads together become 8-bit input of the next matrix. Returns the energy of every call, in 8 shares, and their bound."""
    if h % 4 == 0:
        p.now = torch.empty((p.n, 4, 512), dtype=torch.bfloat16, device=p.tok.device)
    out, rows, lora, merge = p.now[:, h % 4], p.tok.shape[1], layer.lora.get("experts"), layer.lora.get("mlp.merge_linear")
    energy, most = torch.empty((rows, 8), device=out.device), torch.empty(1, device=out.device)
    x, tok, w, counts = p.inputs[h // 4][h % 4], p.tok[h], p.w[h], p.counts[h]
    experts.apply(weights, x[0], tok, w, counts, _into=out, _ready=x, _most=most, _shares=(k.cuda("shares"), energy))
    if h in p.raw:
        lora.add(weights, p.raw[h], h, tok, w, counts, out, *places(layer, h))
    if h % 4 == 3:
        four = p.now.flatten(1)
        after = merge and type(merge)([(a[:, h * 512 - 1536:h * 512 + 512], b) for a, b in merge.parts]).down(four, p.sizes)      # a quarter of its input
        q = k.quant_blocks(four)
        p.after = after if p.after is None else p.after.add_(after)
        p.results, p.now, p.inputs[h // 4] = p.results + [q], None, None
    return energy, most


def _expert_groups(pieces, max_tokens):
    """Partitions contiguous pieces into mega-batches of at most max_tokens tokens so experts.apply re-reads weights fewer times."""
    groups, cur, cur_n = [], [], 0
    for p in pieces:
        if cur and (cur_n + p.n > max_tokens or cur[-1].b != p.a):
            groups.append(cur)
            cur, cur_n = [], 0
        cur.append(p)
        cur_n += p.n
    if cur:
        groups.append(cur)
    return groups


def _merge_routed(grp, h):
    """Merges K contiguous pieces' per-expert routed (tok, w, counts) into one contiguous mega-batch on GPU with zero CPU sync."""
    dev = grp[0].tok.device
    a0 = grp[0].a
    offs = [p.a - a0 for p in grp]
    n_tok = sum(p.n for p in grp)
    total_calls = sum(p.tok.shape[1] for p in grp)
    c_mat = torch.stack([p.counts[h] for p in grp], 0)
    counts = c_mat.sum(0)
    c_flat = c_mat.reshape(-1)
    src_start = c_flat.cumsum(0) - c_flat
    global_start = counts.cumsum(0) - counts
    in_exp_start = c_mat.cumsum(0) - c_mat
    dst_start = (global_start[None, :] + in_exp_start).reshape(-1)
    delta = dst_start - src_start
    pos = torch.arange(total_calls, device=dev) + torch.repeat_interleave(delta, c_flat, output_size=total_calls)
    src_tok = torch.cat([p.tok[h] + off for p, off in zip(grp, offs)], 0)
    src_w = torch.cat([p.w[h] for p in grp], 0)
    tok = torch.empty_like(src_tok)
    tok[pos] = src_tok
    w = torch.empty_like(src_w)
    w[pos] = src_w
    return tok, w, counts, offs, n_tok


def head_group(layer, weights, grp, h, grp_now, g_idx):
    """Bit-exact mega-batched experts.apply across K contiguous pieces: cuts weight DRAM re-reads and 128-token tail-tile waste."""
    tok, w, counts, offs, n_tok = _merge_routed(grp, h)
    dev = tok.device
    if h % 4 == 0:
        grp_now[g_idx] = torch.empty((n_tok, 4, 512), dtype=torch.bfloat16, device=dev)
    buf = grp_now[g_idx]
    out = buf[:, h % 4]
    xq = torch.cat([p.inputs[h // 4][h % 4][0] for p in grp], 0)
    sx = torch.cat([p.inputs[h // 4][h % 4][1] for p in grp], 0)
    energy = torch.empty((len(tok), 8), device=dev)
    most = torch.empty(1, device=dev)
    experts.apply(weights, xq, tok, w, counts, _into=out, _ready=(xq, sx), _most=most, _shares=(k.cuda("shares"), energy))
    del xq, sx
    if h % 4 == 3:
        merge = layer.lora.get("mlp.merge_linear")
        merge_q = merge and type(merge)([(a[:, h * 512 - 1536:h * 512 + 512], b) for a, b in merge.parts])
        done = []                                                    # first everything that needs memory: if it runs out here, no piece has its result yet and the caller can start again
        for p, off in zip(grp, offs):
            four = buf[off:off + p.n].flatten(1)
            done.append((merge_q and merge_q.down(four, p.sizes), k.quant_blocks(four)))
        for p, (after, q) in zip(grp, done):
            p.after = after if p.after is None else p.after.add_(after)
            p.results = p.results + [q]
            p.inputs[h // 4] = None
        grp_now[g_idx] = None
    return energy, most, tok, counts, grp[0].a


def energies_grouped(calls, sizes):
    """Bit-exact energies tally across mega-batched (or singleton) piece groups."""
    most = torch.stack([m for _, m, *_ in calls]).amax(0)
    total = torch.zeros(768, dtype=torch.int64, device=most.device)
    for energy, _, tok, counts, a0 in calls:
        k.cuda("part")("tally", k.cdiv(len(energy), 65536), 256, 0, energy, tok, counts.cumsum(0).int(), most, total, len(energy), sizes[0] - a0, sizes[0] + sizes[1] - a0)
    return experts.found(total, most)


def energies(pieces, calls, h, sizes):
    """What each expert added, [3, 256], as experts.apply gives it for a whole clip: every share is rounded to
    a whole number, in a unit that follows the largest bound of the clip, and only then added."""
    most, total = torch.stack([m for _, m in calls]).amax(0), torch.zeros(768, dtype=torch.int64, device=calls[0][0].device)
    for p, (energy, _) in zip(pieces, calls):
        k.cuda("part")("tally", k.cdiv(len(energy), 65536), 256, 0, energy, p.tok[h], p.counts[h].cumsum(0).int(), most, total, len(energy), sizes[0] - p.a, sizes[0] + sizes[1] - p.a)
    return experts.found(total, most)
