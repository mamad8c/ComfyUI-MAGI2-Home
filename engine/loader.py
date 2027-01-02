"""Experts at several precisions: before every step, the clip chooses how many bits each expert deserves.

An expert is stored in pieces: A is a 1-bit version, B a 2-bit version, C two more bits on top of B. A Plan picks 1, 2 or 4 bits
per expert, from what it added to this clip one step earlier. The disk brings only the pieces that this step needs. Evenly spread
heads keep theirs in RAM or on the card, and there only what changed is read again. The RAM share outlives the clip.
The first step reads every expert at 1 bit whatever the prompt is, so warm() can fetch a part of it while the text is still being encoded."""
import copy
import contextlib
import ctypes
import json
import logging
import os
import queue
import random
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import fewer
from .live import Lane
from .pieces import FILE, HEADS, read_index, read_side
from .system import PAGE, WINDOWS, close_file, forget, library, numa_cpus, numa_node_for_pci, open_direct, pages, prefer_numa

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT = 393216                                                     # 384 KiB: 1 bit per weight of one expert
HOST_SLOTS, CARD_SLOTS = 5, 3                                     # largest heads that fit the smallest ring in RAM, and heads on their way on the card
FEWEST_SLOTS = 3                                                  # of HOST_SLOTS, where the RAM is too short for more. The ring needs two: a head, and what stays empty at its end
THREADS = 64                                                      # that read. One drive gave 2.1 GB/s with 16, 2.8 with 32 and 3.6 with 64 (384 KiB pieces)
CREWS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)             # only a few different numbers of threads at once
WAY = (THREADS, 4 << 20, 0)                                       # how the SSD is read: reads at once, bytes of each, and how many times each file is opened for one read at a time. 0: one handle for all
ways = {}                                                         # file -> the way in which this PC reads it fastest, see settings.disk_speed()
RUN = 2 << 20                                                     # neighbours in the file that one drive reads together, where there are copies on others
AHEAD = 96                                                        # heads that may be read before the card needs them: far enough for its longest
#                                                                   pause, and short of a whole step


def container_ram(folder="/sys/fs/cgroup"):
    """(limit, used, of that page cache) of this container in bytes, for both kinds of limit that Linux has. None without a limit."""
    def read(name):
        with open(os.path.join(folder, name)) as f:
            return f.read()
    try:
        old = not os.path.exists(os.path.join(folder, "memory.max"))                        # cgroup 1
        stat = {k: int(v) for k, v in (line.split() for line in read("memory/memory.stat" if old else "memory.stat").splitlines())}
        if old:
            box = stat["hierarchical_memory_limit"], int(read("memory/memory.usage_in_bytes")), stat["total_inactive_file"] + stat["total_active_file"]
        else:
            box = int(read("memory.max")), int(read("memory.current")), stat["inactive_file"] + stat["active_file"]
    except (OSError, ValueError, KeyError):                                                 # "max" is not a number: no limit
        return None
    return box if box[0] < 1 << 50 else None                                                # the older kind writes a huge number instead


def unused_ram():
    """Bytes of RAM that nothing uses, not even the page cache."""
    import psutil
    free, box = psutil.virtual_memory().free, container_ram()
    return free if box is None else min(free, box[0] - box[1])


def processor_limit(folder="/sys/fs/cgroup"):
    """How many processors' time this container may use, or None without a limit. At least 1."""
    for names in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):          # the newer kind of limit, the older one
        try:
            words = []
            for name in names:
                with open(os.path.join(folder, name)) as f:
                    words += f.read().split()
            if int(words[0]) > 0:
                return max(1, int(words[0]) // int(words[1]))
        except (OSError, ValueError):                                                       # "max": no limit
            pass
    return None


def processors(folder="/sys/fs/cgroup"):
    """How many processors this program may use."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(count, processor_limit(folder) or count)


@contextlib.contextmanager
def fewer_threads():
    """While it is open, PyTorch computes on the processor with no more threads than the container's limit allows. PyTorch sees all processors of the PC
    and starts a thread for each; they use up the limit by waiting for each other. Without a limit, or with fewer threads already, nothing changes."""
    before, limit = torch.get_num_threads(), processor_limit()
    fewer = limit is not None and limit < before
    if fewer:
        torch.set_num_threads(limit)
    try:
        yield
    finally:
        if fewer:
            torch.set_num_threads(before)


_gpu_numa_cache = {}


def _cu_driver():
    """CUDA driver library (libcuda.so.1 / nvcuda.dll), or None if unavailable."""
    try:
        from . import cu
        return cu._d()
    except Exception:
        return None


def gpu_numa_node(device):
    """Linux NUMA node attached to this CUDA device, or None if unavailable / single-node."""
    if sys.platform != "linux" or not str(device).startswith("cuda"):
        return None
    try:
        if isinstance(device, torch.device) and device.index is not None:
            idx = device.index
        elif ":" in str(device):
            idx = int(str(device).split(":", 1)[1])
        else:
            idx = torch.cuda.current_device()
        if idx in _gpu_numa_cache:
            return _gpu_numa_cache[idx]
        drv = _cu_driver()
        node = None
        if drv is not None:
            dev = ctypes.c_int()
            if int(drv.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(idx))) == 0:
                buf = ctypes.create_string_buffer(32)
                if int(drv.cuDeviceGetPCIBusId(buf, ctypes.c_int(len(buf)), dev)) == 0:
                    node = numa_node_for_pci(buf.value.decode("ascii"))
        _gpu_numa_cache[idx] = node
        return node
    except Exception:
        return None


class HostPinLimit(MemoryError):
    """The system does not let the card read this much RAM directly. Windows stops at about half of all RAM, with what ComfyUI holds for its other models."""


REFUSED = 2, 304                                                 # out of memory, and an operating system that says no, as WSL and containers with a limit do
beside_text = threading.local()                                   # .now: this thread works while the text encoder does, which needs the RAM that ComfyUI holds


def _comfyui_gives(size):
    """Asks ComfyUI for so much of the RAM that the card reads directly for its other models, as ComfyUI does for its own. True if it gave any."""
    mm = sys.modules.get("comfy.model_management")
    held = lambda: getattr(mm, "TOTAL_PINNED_MEMORY", 0)
    before = held()
    if getattr(beside_text, "now", False) or not before or not hasattr(mm, "free_registrations"):
        return False
    try:
        mm.free_registrations(size)
    except Exception as e:                                        # the block is then refused as before
        logging.getLogger("MAGI-2 Home").warning("ComfyUI could not give RAM back: %r", e)
    return held() < before


def _forget_error(device):
    """CUDA keeps a refusal for this thread, and PyTorch's next kernel would stop with it. A tiny one takes it away, as in ComfyUI's discard_cuda_async_error()."""
    discard = getattr(sys.modules.get("comfy.model_management"), "discard_cuda_async_error", None)
    try:
        if discard:
            discard()
        else:
            torch.ones(1, dtype=torch.uint8, device=device) + 1
            torch.cuda.synchronize(device)
    except Exception:                                             # that was it
        pass


def locked(shape, dtype):
    """A small tensor in RAM that the card reads directly, or an ordinary one if the system refuses: other models in ComfyUI may have used up what it allows."""
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=dtype)


def lock(x):
    """The same for one that is there already."""
    try:
        return x.pin_memory()
    except RuntimeError:
        return x


def send(x, device):
    """A small tensor to the card, without waiting for it. From ordinary RAM it waits, because nobody else keeps x until the copy is done."""
    there = lock(x)
    return there.to(device, non_blocking=there is not x)


class Memory:
    """RAM of exactly this size that the card reads directly. Not through torch, which rounds pinned memory up to the next power
    of two (45 GB would take 68.7) and keeps it after use. If the system refuses, ordinary RAM does the same job more slowly: the driver copies it in between.
    locked: an error instead, for blocks that can also be smaller. The same beside the text encoder: there is a second try after it."""
    plain = False

    def __init__(self, size, device="cuda", locked=False):
        huge = size + (2 << 30) < unused_ram()                        # 2 MB pages are quicker to pin, but where the page cache must first make
        area = pages(size, huge)                                      # room for them, 20 GB took 35 s instead of 2
        self.data, self.size, self.pinned = torch.frombuffer(area, dtype=torch.uint8)[:size], len(area), False
        self.address = self.data.data_ptr()
        self.numa_node = None
        if str(device).startswith("cuda"):
            torch.cuda.init()
            node = gpu_numa_node(device)
            self.numa_node = node
            if node is not None:
                prefer_numa(self.address, self.size, node)
            local = numa_cpus(node)
            step = 1 << 28                                        # touched by several threads first: pinning alone is slow. Not with zero_(),
            def touch(a):
                prev = None
                if local:
                    try:
                        prev = os.sched_getaffinity(0)
                        os.sched_setaffinity(0, local)
                    except OSError:
                        prev = None
                try:
                    ctypes.memset(self.address + a, 0, min(step, self.size - a))
                finally:
                    if prev is not None:
                        try:
                            os.sched_setaffinity(0, prev)
                        except OSError:
                            pass
            with ThreadPoolExecutor(min(8, processors())) as pool:     # which brings PyTorch's own threads and takes nine times the processor time
                list(pool.map(touch, range(0, self.size, step)))
            error = self._register(device)
            if error in REFUSED and _comfyui_gives(self.size):
                error = self._register(device)
            if error in REFUSED and not locked and not getattr(beside_text, "now", False):
                self.plain = True
                logging.getLogger("MAGI-2 Home").info("The system did not let the card use %.1f GB more of RAM directly. They go through ordinary RAM: a little slower, the same clip.", self.size / 1e9)
                return
            if error:                                             # not "CUDA error": there ComfyUI's page says to update the driver
                raise (HostPinLimit if error in REFUSED else MemoryError)(
                    (f"Windows lets the card use only about half of the RAM directly, and refused {self.size / 1e9:.1f} GB more. " if WINDOWS and error == 2 else
                     f"The system did not let the card use {self.size / 1e9:.1f} GB of RAM directly (cudaHostRegister: {error}). ")
                    + "Lower 'ram_gb' in 'Load Model', close other programs, or restart ComfyUI.")
            self.pinned = True

    def _register(self, device):
        error = int(torch.cuda.cudart().cudaHostRegister(self.address, self.size, 0))
        if error:
            _forget_error(device)
        return error

    def close(self):
        """Gives the memory back to the system."""
        if self.pinned or self.plain:
            torch.cuda.synchronize()
        if self.pinned:
            torch.cuda.cudart().cudaHostUnregister(self.address)
        self.pinned, self.plain, self.data = False, False, None

    def __del__(self):                                            # also when ComfyUI drops the node: locked RAM is not given back by itself
        if (getattr(self, "pinned", False) or self.plain) and not sys.is_finalizing():
            try:
                self.close()
            except Exception:
                pass


def biggest(index):
    """The file with most of the experts, by its real name: the one that is tested."""
    file = max(filter(None, index["files"]), key=os.path.getsize)
    path = os.path.realpath(file)
    return path if os.path.exists(path) else file                     # a link to a file that lies only in RAM has no real name


def way_of(index):
    """How this file is read, see WAY."""
    try:
        return ways.get(biggest(index), WAY)
    except (OSError, TypeError, ValueError):                          # no file behind it
        return WAY


class Reads:
    """Reads on their way, oldest first. The threads that do them write into our memory, so nothing may be freed before drain()."""
    ending = False                                                 # inside drain(): what fails now is not needed any more

    def __init__(self, lib, fds, threads, most=None, more=()):
        """most: bytes on their way at once. Some drives become slower when they get more. more: the same files opened again and again, in the same order, each for one read at a time: the reads take turns."""
        self.files, self.most = len(fds), most
        fds = [*fds, *more]
        self.turns = len(fds) // max(1, self.files) - 1                                # 0: all through the first ones
        self.lib, self.fds, self.threads, self.flying = lib, (ctypes.c_int * len(fds))(*fds), threads, deque()

    def _send(self, pieces):
        n, turns = len(pieces), self.turns
        sizes = [p[1] for p in pieces]
        places = [p[0] + (1 + i % turns) * self.files * FILE for i, p in enumerate(pieces)] if turns > 0 else [p[0] for p in pieces]
        lists = (ctypes.c_int64 * n)(*places), (ctypes.c_int64 * n)(*sizes), (ctypes.c_void_p * n)(*[p[2] for p in pieces])
        return self._start(lists, sizes), lists

    def _start(self, lists, sizes):
        """The threads that read at once: as many as `most` allows for reads of this size."""
        total = sum(sizes)
        fit = self.most * len(sizes) / total if self.most and total else self.threads
        threads = min(self.threads, max((n for n in CREWS if n <= 1.2 * fit), default=1))
        return self.lib.submit(self.fds, ctypes.c_long(len(sizes)), *lists, threads)

    def submit(self, pieces):
        """pieces: (file offset, bytes, address). Returns at once."""
        self.flying.append(self._send(pieces))
        return sum(p[1] for p in pieces)

    def wait(self):
        """Until the oldest job is done."""
        job, lists = self.flying.popleft()
        if self.lib.wait_for(job) and not self._again(lists):      # ctypes lets the other Python threads run meanwhile
            raise OSError("Reading the experts file failed. It may be incomplete, or the SSD has a problem. Press Download in 'Load Model': it completes the file.")

    def _again(self, lists):
        """A drive that wakes up or a loose cable may fail once: a second later the same job is read again. True if that worked."""
        if self.ending:
            return False
        logging.getLogger("MAGI-2 Home").warning("Reading from the SSD failed. Trying once more.")
        time.sleep(1)
        return not self.lib.wait_for(self._start(lists, list(lists[1])))

    def drain(self):
        """Until every job is done. False if one failed."""
        good, self.ending = True, True
        while self.flying:
            try:
                self.wait()
            except OSError:
                good = False
        self.ending = False
        return good


class MultiReads(Reads):
    """Interleave groups within each head. Waiting on the head still covers every byte in it."""
    def __init__(self, lib, fds, threads, slots, copies, most=None):
        super().__init__(lib, fds, threads, most)
        self.slots, self.copies = slots, copies
        self.primaries = {file: copies[options[1]] for file, options in slots.items()}
        self.drive = {**{slot: copy.stamp[0] for slot, copy in copies.items()}, **{file: copy.primary[0] for file, copy in self.primaries.items()}}      # slot -> its drive: several files may lie on one
        self.speeds, self.given = {}, dict.fromkeys(self.drive.values(), 0.)      # by drive: GB/s, and the seconds of reading that it got
        self.most = most and most * max(1, len(self.given))                         # every drive gets as much as one alone

    def submit(self, pieces):
        slots, used, jobs = self.slots, set(), []
        slot = end = run = None
        for at, size, address in pieces:
            file, offset = divmod(at, FILE)
            if file not in slots:
                jobs.append((at, size, address))
                continue
            for a in range(0, size, RUN):
                n = min(RUN, size - a)
                if at + a != end or run + n > RUN:                                  # not the neighbour of the one before: to the drive that would be through first
                    slot, run = min(slots[file], key=lambda s: self.given[self.drive[s]] + n / self.speeds.get(self.drive[s], 1.)), 0
                self.given[self.drive[slot]] += n / self.speeds.get(self.drive[slot], 1.)
                end, run = at + a + n, run + n
                if slot != file:
                    used.add((slot, file))
                jobs.append((slot * FILE + offset + a, n, address + a))
        self.flying.append((*self._send(jobs), pieces, used))
        return sum(p[1] for p in pieces)

    def weigh(self, seconds=.2):
        """Measures each drive for a moment, so that a slow one gets less to read than a quick one."""
        for options in self.slots.values():
            size = self.copies[options[1]].primary[2] // RUN
            if size < 256:                                                          # a small file: not worth it
                continue
            memory = Memory(64 * RUN, "cpu")
            try:
                for slot in options:
                    if self.drive[slot] not in self.speeds:
                        total, start = 0, time.perf_counter()
                        while time.perf_counter() - start < seconds:
                            job, lists = self._send([(slot * FILE + random.randrange(size) * RUN, RUN, memory.address + i * RUN) for i in range(64)])
                            if self.lib.wait_for(job):
                                return self.speeds.clear()                          # submit() and wait() deal with it
                            total += 64 * RUN
                        self.speeds[self.drive[slot]] = total / (time.perf_counter() - start) / 1e9
            finally:
                memory.close()
        if self.speeds:
            logging.getLogger("MAGI-2 Home").info("The drives with copies read %s GB/s. Each gets its share.", ", ".join(f"{v:.1f}" for v in self.speeds.values()))

    def wait(self):
        from . import replicas
        job, lists, pieces, used = self.flying.popleft()
        failed = self.lib.wait_for(job)
        for slot, primary in used:
            copy = self.copies[slot]
            if not replicas.matches(copy, self.fds[slot], self.fds[primary]):
                if not replicas.unchanged(copy, self.fds[primary]):
                    raise OSError("The weights file changed while it was read. Press ComfyUI's 'Unload Models', then Run.")
                failed = True
        if failed and used:
            if self.slots:
                logging.getLogger("MAGI-2 Home").warning("A copy failed or changed. Reading from the primary drive only.")
            self.slots = {}
            # The first job is finished. Refill every destination before the card sees any of it.
            retry, lists = self._send(pieces)
            failed = self.lib.wait_for(retry)
        elif failed:
            failed = not self._again(lists)
        if failed:
            raise OSError("Reading the experts file failed. The file may be incomplete, or the SSD has a problem. Press Download in 'Load Model': it completes the file.")
        for primary in {at // FILE for at, _, _ in pieces}:
            if primary in self.primaries and not replicas.unchanged(self.primaries[primary], self.fds[primary]):
                raise OSError("The weights file changed while it was read. Press ComfyUI's 'Unload Models', then Run.")


def _readers(lib, fds, threads, files, way=WAY):
    """The loader owns the handles, including extra ones, until all pending reads finish."""
    from . import replicas
    opened, slots, copies = {}, {}, {}
    for primary, path in enumerate(files):
        if not path:
            continue
        for copy in replicas.verified(path):
            key = replicas.key(copy)
            if key not in opened:
                try:
                    fd, direct = open_direct(copy)
                except OSError:
                    continue
                if not direct or not replicas.matches(copy, fd, fds[primary]):
                    close_file(fd)
                    continue
                opened[key] = len(fds)
                copies[len(fds)] = copy
                fds.append(fd)
                forget(fd)
            slots.setdefault(primary, [primary]).append(opened[key])
    most = way[0] * way[1]
    if not slots:
        more = []
        with contextlib.suppress(OSError):
            for _ in range(way[2]):                                                  # the loader closes them with the others
                for path in files:
                    more.append(open_direct(path, True)[0] if path else -1)
        reads = Reads(lib, fds, threads, most, more)
        fds += more
        return reads
    logging.getLogger("MAGI-2 Home").info("Reading expert groups across up to %d drives using verified copies.", max(map(len, slots.values())))
    return MultiReads(lib, fds, threads, slots, copies, most)


class Ring:
    """Locked memory for the pieces on their way from the SSD to the card. Handed out and given back in the same order, so one ring is
    enough, and heads that stay in RAM take nothing from it: the reader gets as far ahead as the bytes allow."""
    def __init__(self, data):
        self.data, self.size, self.change = data, len(data), threading.Condition()
        self.reset()

    def reset(self):
        self.free, self.next, self.closed = self.size, 0, False

    def take(self, n):
        """n bytes in one piece. Returns where they start, and what to give back later."""
        turn = self.next + n > self.size                                             # the end is too short: go on at the beginning
        skip = self.size - self.next if turn else 0                                  # may be 0: the piece before ended exactly at the end
        with self.change:
            self.change.wait_for(lambda: self.free >= n + skip or self.closed)
            self.free -= n + skip
        at = 0 if turn else self.next
        self.next = at + n
        return at, n + skip

    def give(self, n):
        with self.change:
            self.free += n
            self.change.notify()

    def close(self):
        with self.change:
            self.closed = True
            self.change.notify()


def slot_size(index):
    """Bytes of one head on its way: all its experts at the most bits, and 8% more. A head that stays in RAM travels with its holes;
    without that room it would have to be read again as soon as the bits go up."""
    if "slot" in index:                                               # see one_size.py
        return index["slot"]
    most = 256 * max(sum(index["pieces"][p] for p in level) for level in index["levels"].values())
    return -(-most * 27 // 25 // UNIT) * UNIT


class Plan:
    """Level per expert for one clip, chosen again before every step from what the step before used.

    weight[layer, kind]: how much an error in this layer's experts moves the final video, sound and text.
    error[level, head]: measured relative error of a head's output when all its experts use that level.
    budget: the mean number of bits over all 147,456 experts, one number per step.
    least: the fewest bits that an expert may get, one number per step.
    active: [layer, 16, 256], False for experts that are left out, see fewer.py. The mean is then that of the others. None: all are used.
    own: experts per head that every step uses, those that the router wanted most in the step before. full: the clip's first steps that use all instead. 0: the first one uses the list of fewer.FIRST."""

    def __init__(self, bits, error, weight, budget, prior=None, least=None, active=None, own=None, full=None):
        self.bits, self.budget = torch.tensor(bits, dtype=torch.float64), list(budget)
        self.lows = [min(sum(b < m for b in bits), len(bits) - 1) for m in least or [1] * len(self.budget)]
        self.low = self.lows[0]                                                                     # the first level that this step may use
        self.weight, layers = weight.double(), len(weight)
        self.harm = error.double().square().T.reshape(layers, 16, 1, len(bits))                     # [layer, head, 1, level]
        self.active, self.part = active, 1. if active is None else round(active.double().mean().item(), 4)
        self.own, self.full, self.step, self.past, self.lock = own, fewer.FULL if full is None else full, 0, 0, threading.Lock()    # past: steps of the clip before this plan's first one
        if own:
            self._all()
        self.score = self.weight.sum(1)[:, None, None].expand(layers, 16, 256).clone() / 256
        if prior is not None:                                                                       # what other clips used
            self.score = (prior.double() * self.weight[:, None, :, None]).sum(2)
        if active is not None:
            self.score *= active
        self.informed = prior is not None                                                           # the first step's plan is already good
        self.level = torch.zeros(layers, 16, 256, dtype=torch.int64)
        self.coming, self.price, self.means, self.late, self.cancelled = {}, 0., [], AHEAD // 16 + 1, False
        self.learns = len(bits) > 1                                                                 # False: there is nothing to choose, so nobody asks what the experts added. See make_plan()
        self.known, self.follows, self.count, self.seen, self.scores = False, False, 0, {}, {}                         # follows, known: a step before this plan's first one is known. The rest is for again()

    heard = None                                                     # {step: {layer: (energy, event)}} if someone asks for all steps

    def _all(self):
        """Before the first step of a clip that chooses its own experts.
        asked: what the last step's router wanted, for layers that have not chosen with it yet. turn: how often each has chosen. wants: the same of two steps, for again()."""
        self.active = torch.ones(len(self.weight), 16, 256, dtype=torch.bool) if self.full else fewer.keep(fewer.usual(fewer.FIRST), self.own)
        self.asked, self.wants, self.turn, self.biases = {}, {}, [0] * len(self.weight), {}
        self.worth, self.looks, self.before = {}, 0, {}

    def want(self, layer, weights):
        """weights [clips, 16, rows, 256], see fewer.wanted(). Still on the GPU: copied without waiting."""
        found = weights.to("cpu", non_blocking=True), torch.cuda.current_stream(weights.device if weights.is_cuda else None).record_event()
        step, self.looks = self.looks // len(self.weight), self.looks + 1
        self.wants.setdefault(step, {})[layer] = found
        self.wants.pop(step - 2, None)
        self.asked[layer] = found

    def chosen(self, layer):
        """Chooses for the next step, once this one has asked. The loader's thread and the model's both come here: whoever is first does it."""
        with self.lock:
            if layer in self.asked:
                weights, event = self.asked.pop(layer)
                event.synchronize()
                best, self.worth[layer] = fewer.own(weights, self.own)
                self.turn[layer] += 1
                if self.past - self.known + self.turn[layer] >= self.full:
                    self.active[layer] = best
                    self.biases.pop(layer, None)
            return self.turn[layer]

    def bias(self, layer, bias):
        """The router's bias for this step."""
        if not self.own or not self.chosen(layer) and self.full:
            return bias
        if layer not in self.biases:
            self.biases[layer] = fewer.masked(bias, layer + 2, self.active)
        return self.biases[layer]

    def _wait_own(self, layer):
        """The step before may still compute this layer."""
        while self.chosen(layer) < self.step + self.known and not self.cancelled:
            time.sleep(.0005)

    def begins(self, r):
        """What step r chooses with, for resume.py and again()."""
        return dict(self.wants.get(r - 1, {}) if r else self.before)

    def _begin_with(self, asked, before=False):
        self._all()
        self.asked, self.known, self.lock = dict(asked), bool(asked), threading.Lock()
        if before:
            self.before = dict(asked)
        else:
            self.wants[-1] = dict(asked)

    def again(self, r):
        """The same plan from step r on, as it was before that step began. What it chooses then is the same, wherever the step was broken off."""
        new = copy.copy(self)
        new.past = self.past + r
        if not r:                                                                                   # a plan that began with what another one had learned, see after()
            new.score, new.coming, new.seen, new.scores, new.means, new.count, new.cancelled = self.start.clone(), {}, {}, {}, [], 0, False
            if self.own:
                new._begin_with(self.before, True)
            return new
        new.budget, new.lows, new.score, new.level = self.budget[r:], self.lows[r:], self.scores[r].clone(), self.level.clone()
        prev = self.seen.get(r - 1, {})
        new.coming, new.seen = dict(prev), {-1: prev}
        new.scores, new.means, new.count, new.cancelled, new.follows = {}, [], 0, False, True
        if self.own:
            new._begin_with(self.begins(r))
        return new

    def after(self, other):
        """Goes on with what a finished plan has learned."""
        for i in list(other.coming):
            other.learn(i)
        self.start, self.past = other.score.clone(), other.past + len(other.budget)
        self.score = self.start.clone()
        if self.own:
            self._begin_with(other.wants[max(other.wants)] if other.wants else {}, True)
        return self

    def pick(self, score, harm):
        return (score[..., None] * harm + self.price * self.bits)[..., self.low:].argmin(-1) + self.low

    def saw(self, layer, energy):
        """energy [16, 3, 256]: what each expert of this layer added in this step. Still on the GPU: copied without waiting."""
        if not self.learns and self.heard is None:
            return
        cur = torch.cuda.current_stream(energy.device if energy.is_cuda else None)
        found = self.coming[layer] = energy.to("cpu", non_blocking=True), cur.record_event()       # the reader's thread may take it out again at once
        step, self.count = self.count // len(self.score), self.count + 1
        if self.heard is not None:                                                                  # every step's, for sound_steps.py
            self.heard.setdefault(step, {})[layer] = found
        self.seen.setdefault(step, {})[layer] = found
        self.seen.pop(step - 2, None)

    def learn(self, layer):
        if self.own:
            self.chosen(layer)
        energy, event = self.coming.pop(layer)
        event.synchronize()
        share = energy.double() / energy.double().sum(-1, keepdim=True).clamp_min(1)                 # [16, 3, 256]
        if self.own and layer in self.worth:                                                        # new ones have done nothing yet: what they are worth to the router
            share = torch.where((energy.sum(1, keepdim=True) == 0) & self.active[layer][:, None], self.worth[layer][:, None], share)
        score = (share * self.weight[layer][None, :, None]).sum(1)
        self.score[layer] = score + 0.02 * score.mean(-1, keepdim=True)                             # unused so far, maybe next
        if self.active is not None:
            self.score[layer] *= self.active[layer]

    def begin(self, r):
        """Before step r: solves the mean over what the layers used in the step before. The last ones are still computing: see layer().
        Always the same layers, whatever the card's pace, so that two runs of a clip choose the same bits."""
        self.step = r
        self.scores[r] = self.score.clone()                                                         # the card may still work at the step before, so two are kept
        self.scores.pop(r - 2, None)
        if not self.learns:
            self.low = self.lows[r]
            return
        if r or self.follows:
            for i in range(len(self.score) - self.late):
                while i not in self.coming and not self.cancelled:                                  # soon there
                    time.sleep(.0005)
                if self.cancelled:
                    return
                self.learn(i)
        self.solve(self.budget[r], self.lows[r])

    def solve(self, budget, low):
        lo, hi, self.low, bits = -45., 5., low, self.bits[low:].tolist()
        first, *others = [part.contiguous().numpy() for part in (self.score[..., None] * self.harm)[..., low:].unbind(-1)]
        cost, least, less = np.empty_like(first), np.empty_like(first), np.empty(first.shape, dtype=bool)           # one place for all 26 rounds
        used = self.active
        if self.own and self.past + self.step >= max(1, self.full):                                        # the last layers may choose at any moment. Their scores are those of the step before, in every run
            used = used.clone()
            used[len(used) - self.late:] = fewer.keep(self.score[len(used) - self.late:], self.own)
        used = None if used is None else used.numpy()
        for _ in range(26):
            self.price = 2.718281828 ** ((lo + hi) / 2)
            np.add(first, self.price * bits[0], out=least)
            choice = np.zeros(first.shape, dtype=np.uint8)
            for i, harm in enumerate(others, 1):                                                    # the cheapest level of every expert, as in pick()
                np.less(np.add(harm, self.price * bits[i], out=cost), least, out=less)
                np.minimum(cost, least, out=least)
                np.putmask(choice, less, i)
            counted = choice.reshape(-1) if used is None else choice[used]
            mean = sum(n * b for n, b in zip(np.bincount(counted, minlength=len(bits)).tolist(), bits)) / counted.size
            lo, hi = (lo, (lo + hi) / 2) if mean < budget else ((lo + hi) / 2, hi)
        self.level = torch.from_numpy(choice.astype(np.int64) + low)

    def layer(self, i):
        if self.own:
            self._wait_own(i)
        if not self.learns:
            return
        if i in self.coming:
            self.learn(i)
            self.level[i] = self.pick(self.score[i], self.harm[i])

    def margins(self, i):
        """[16, 256, pieces] in layer i: how far each piece of every expert is from not being needed. Pieces near zero come and go from step to
        step, so what stays in memory should be the others. None if the file has not all three pieces."""
        if len(self.bits) != 3:
            return None
        gain = lambda a, b: (self.score[i] * (self.harm[i][..., a] - self.harm[i][..., b]) / (self.price * (self.bits[b] - self.bits[a]))).clamp_min(1e-30).log()
        low, high = gain(0, 1), gain(1, 2)
        if self.low:                                                                                # nobody goes back to 1 bit
            low = torch.full_like(low, 50.)
        out = torch.stack((-low, low, high), -1)
        return out if self.active is None else out.masked_fill_(~self.active[i][..., None], -1e9)

    def end(self):
        bits = self.bits[self.level]
        self.means.append(round((bits if self.active is None else bits[self.active]).mean().item(), 3))


class Region:
    """The pieces of one head that stay in RAM or on the card, in units of 384 KiB."""
    def __init__(self, start, units, on_card=False):
        self.start, self.units, self.idle, self.on_card = start, units, threading.Event(), on_card
        self.idle.set()
        self.clear()

    def clear(self):
        self.used, self.place = bytearray(self.units), None                                         # place: where every piece begins, -1 = not here. Numbered as in Loader._need

    @property
    def at(self):
        """{(expert, piece): where it begins}"""
        return {} if self.place is None else {(int(q) % 256, int(q) // 256): int(self.place[q]) for q in np.flatnonzero(self.place >= 0)}

    def keep(self, need, units_of, margin=None):
        """Drops what this step does not need and finds room for what is new, first where margin is largest. need: for every piece whether this step
        uses it. Returns the numbers of the new pieces that fit, and of the others."""
        if self.place is None:
            self.place = np.full(len(need), -1, dtype=np.int64)
        place, used, here = self.place, self.used, self.place >= 0
        for q in np.flatnonzero(here & ~need).tolist():
            pos, n = place[q], units_of[q >> 8]
            used[pos:pos + n] = bytes(n)
            place[q] = -1
        new, fit, late, hint = np.flatnonzero(need & ~here), [], [], {1: 0, 2: 0}
        if margin is not None and len(new) > 1:
            new = new[np.argsort(-margin[new], kind="stable")]
        for q in new.tolist():
            n = units_of[q >> 8]
            pos = used.find(bytes(n), hint[n]) if hint[n] >= 0 else -1
            hint[n] = pos
            if pos < 0:
                late.append(q)
            else:
                used[pos:pos + n] = b"\1" * n
                place[q] = pos
                fit.append(q)
        return fit, late


def head_rooms(typical, bits, least):
    """The minimum applies to all 256 experts. Only the bits above it vary by head."""
    if least <= 1:
        return typical
    extra = max(0., bits - least) / (max(bits, least) - 1)
    return [256 * least + (r - 256) * extra for r in typical]


def padded_room(units, least):
    """Only pieces above a 2- or 4-bit floor can vary in number."""
    fixed = 256 * least if least > 1 else 0
    return fixed + (units - fixed) * 17 / 16


def divide_rooms(want, least, units):
    """Whole units per head, in order. With a floor, cover it evenly before giving extra room to busy heads."""
    if least <= 1:
        share = units / sum(want)
        return [int(r * share) for r in want]
    base = int(256 * least)
    extra = units - base * len(want)
    above = sum(r - base for r in want)
    if extra <= 0 or above <= 0:
        # A 2-bit or 4-bit piece takes two units. Give whole pieces to as many heads as possible.
        each, spare = divmod(units // 2, len(want))
        return [2 * (each + (k < spare)) + (units % 2 if k == spare else 0) for k in range(len(want))]
    result, total, used = [], 0., 0
    for r in want:
        total += r - base
        end = int((extra // 2) * (total / above))
        result.append(base + 2 * (end - used))
        used = end
    return result


def _record_stream(t, stream):
    """Record cross-stream use on CUDA tensors, or when a CPU stream-order checker patches record_stream."""
    if t is not None and (t.is_cuda or hasattr(torch.Tensor.record_stream, "__code__")):
        t.record_stream(stream)


class Loader:
    """start() begins a clip, get() delivers the next head, stop() ends the clip and frees the card, close() frees the RAM."""

    def __init__(self, index, ram_gb, device="cuda", threads=THREADS, heads=None, ring_gb=0., *, shrink_cache=False):
        self.index = index if isinstance(index, dict) else read_index(index)
        self.ram_gb, self.device, self.N = ram_gb, device, heads or HEADS
        self.sizes = self.index["pieces"]
        self.units_of = [n // UNIT for n in self.sizes]
        self.size_of = np.repeat(np.array(self.sizes, dtype=np.int64), 256)                         # of every piece, and where it lies among those of its kind
        self.offset_of = np.tile(np.arange(256), len(self.sizes)) * self.size_of
        self.levels = [tuple(v) for _, v in sorted(self.index["levels"].items(), key=lambda kv: float(kv[0]))]   # pieces per level
        self.uses = np.array([[p in level for p in range(len(self.sizes))] for level in self.levels])            # [level, piece]
        self.level_bits = torch.tensor(sorted(float(b) for b in self.index["levels"]))
        self.slot_bytes = slot_size(self.index)
        self.lib, self.fds, self.memory, self.running, self.ring = library(), [], [], False, None
        self.regions, self.shared_for, self.card, self.card_bytes, self.margin, self.kept = {}, None, None, 0, None, None
        self.per_step, self.unused, self.lost = [], 0, 0            # bytes read in every step; bytes of the card's share that no head uses, and what that cost so far, see _same_rooms()
        self.stream_slots = CARD_SLOTS
        with open(os.path.join(HERE, "rooms.json")) as f:
            self.typical = json.load(f)                             # units per head at several mean numbers of bits
        self.direct = True
        try:
            for path in self.index["files"]:                                # -1: a file that is not there and not used
                fd, direct = open_direct(path) if path else (-1, True)
                self.fds.append(fd)
                self.direct = self.direct and direct
                if fd >= 0:
                    forget(fd)
            self.way = way_of(self.index)
            self.reads = Reads(self.lib, self.fds, threads, self.way[0] * self.way[1])
            self.side = self._memory(self.N * self.index["side_bytes"]).view(self.N, -1)
            with ThreadPoolExecutor(1) as beside:                                   # the experts' tables take the processor for a while: the rest of the RAM is reserved meanwhile
                tables = beside.submit(self._tables, getattr(beside_text, "now", False))
                self.ring = Ring(self._memory(max((FEWEST_SLOTS if ring_gb else HOST_SLOTS) * self.slot_bytes, int(ring_gb * 1e9) // UNIT * UNIT)))
                size = int(ram_gb * 1e9) // UNIT * UNIT
                self.arena = self._cache(size, shrink_cache)
            tables.result()
            self.reads = _readers(self.lib, self.fds, threads, self.index["files"], self.way)
            if isinstance(self.reads, MultiReads):
                self.reads.weigh()
        except BaseException:
            self.close()
            raise

    def _tables(self, text):
        """_fill_side() in a thread of its own, which begins with the first card of the PC."""
        beside_text.now = text
        with torch.cuda.device(self.device) if str(self.device).startswith("cuda") else contextlib.nullcontext(), torch.no_grad():
            self._fill_side()

    def _fill_side(self):
        read_side(self.index, self.side, self.reads, lambda size: Memory(size, "cpu"))

    def _cache(self, size, shrink):
        """The RAM for experts, or with `shrink` half of it if the system refuses, or none. A refused block goes before the next one is taken."""
        retry = True
        while size:
            try:
                return self._memory(size, locked=True)
            except HostPinLimit:
                if not shrink:
                    raise
            size = size // (2 * UNIT) * UNIT if retry else 0
            self.ram_gb = size / 1e9
            retry = False
        return None

    def _memory(self, size, locked=False):
        memory = Memory(size, self.device, locked)
        self.memory.append(memory)
        return memory.data                                          # not of self.memory[-1]: the tables are filled in another thread, which may take memory, too

    @property
    def host_bytes(self):
        return sum(m.size for m in self.memory)

    @property
    def there_gb(self):
        """GB of experts that lie in RAM or on the card already: from the clip before, or read beside the text encoder. Only for telling the time."""
        regions = list(self.regions.values())                       # the thread that reads ahead may be adding to them
        return sum(sum(r.used) * UNIT if hasattr(r, "used") else r.size * bool(r.there) for r in regions) / 1e9

    def close(self):
        """Gives RAM and card memory back."""
        self.stop()
        self.regions, self.shared_for = {}, None
        self.side = self.ring = self.arena = None
        for m in self.memory:
            m.close()
        self.memory = []
        for fd in self.fds:
            if fd >= 0:
                forget(fd)
                close_file(fd)
        self.fds = []

    def __del__(self):                                            # ComfyUI dropped the node: another workflow, or its "free memory" button
        if not sys.is_finalizing():
            try:
                self.close()
            except Exception:
                pass

    # ---- the reader's side: what to fetch, and where it goes

    def _at(self, k):
        """Where every piece of head k starts in the files."""
        return np.repeat(np.array([at[k] for at in self.index["at"]], dtype=np.int64), 256) + self.offset_of

    def _need(self, k):
        """Which pieces of head k this step uses, and the level per expert. Expert e's piece p has the number 256 * p + e: the order of the file.
        With bits per clip: the pieces that any clip needs, and every different choice of levels, [n, 256]. Experts that are left out need none."""
        at, active = divmod(k, 16), getattr(self.plan, "active", None)
        if hasattr(self.plan, "rows_of"):
            level, need = self.plan.rows_of(*at, self.levels, self.units_of)
            return need.numpy().T.reshape(-1), level
        level = self.plan.level[at].clone()
        need = self.uses[level.numpy()].T
        return (need if active is None else need & active[at].numpy()).reshape(-1), level

    def _share(self, bits, least=1, frac=1.):
        """Gives every head room in proportion to what heads usually need at this mean number of bits (rooms.json, from other clips): a few
        heads all of it on the card, the others the same part of it in RAM. What does not fit is read in every step."""
        for region in self.regions.values():
            region.idle.wait()
        self.regions = {}
        target = bits
        known = sorted(self.typical, key=float)
        bits = min(max(bits, float(known[0])), float(known[-1]))
        high = next(b for b in known if float(b) >= bits - 1e-9)
        low = known[max(0, known.index(high) - 1)]
        part = (bits - float(low)) / (float(high) - float(low)) if high != low else 0.
        want, most = [(1 - part) * a + part * b for a, b in zip(self.typical[low], self.typical[high])], self.slot_bytes // UNIT
        want = head_rooms(want, target, least)
        if frac < 1.:
            want = [max(1., r * frac) for r in want]
        left, start = list(range(self.N)), self.card_start
        for n in range(self.N, 0, -1):
            chosen = [k for k in left if (k + 1) * n // self.N > k * n // self.N]
            size = {k: min(most, int(padded_room(want[k], least if frac >= 1. else 1))) for k in chosen}
            if sum(size.values()) <= self.card_bytes // UNIT:
                for k in chosen:
                    self.regions[k] = Region(start, size[k], True)
                    start += size[k] * UNIT
                break
        left = [k for k in left if k not in self.regions]
        if self.arena is not None and left:
            sizes = divide_rooms([want[k] for k in left], least if frac >= 1. else 1, len(self.arena) // UNIT)
            start = 0
            for k, size in zip(left, sizes):
                n = min(most, size)
                self.regions[k] = Region(start, n)
                start += n * UNIT

    def _card_layout(self, card_gb, extra_slots=0):
        """Carves extra GPU streaming slots out of the existing card_gb buffer without using extra VRAM."""
        total_extra = int(card_gb * 1e9) // UNIT * UNIT
        max_slots = min(16, max(CARD_SLOTS, self.N - 1)) if self.N > CARD_SLOTS else CARD_SLOTS
        extra = max(0, min(int(extra_slots), max_slots - CARD_SLOTS, total_extra // self.slot_bytes))
        stream_slots = CARD_SLOTS + extra
        return stream_slots, total_extra - extra * self.slot_bytes, stream_slots * self.slot_bytes

    def _share_for(self):
        """Shares are made for the bits that most steps of the clip use, and kept while the next clip wants nearly the same."""
        lows = getattr(self.plan, "lows", None)
        floors = self.level_bits[lows].tolist() if lows else [1] * len(self.plan.budget)
        bits, least = sorted((max(b, m), m) for b, m in zip(self.plan.budget, floors))[len(floors) // 2]
        rooms, part = (self.card_start, self.card_bytes), getattr(self.plan, "part", 1.)
        if self.shared_for and self.shared_for[2:] == (least, part) and abs(bits - self.shared_for[0]) <= .3 and self.shared_for[1] != rooms and self._same_rooms():
            self.shared_for = self.shared_for[0], rooms, least, part
        if self.shared_for is None or self.shared_for[1:] != (rooms, least, part) or abs(bits - self.shared_for[0]) > .3:
            self._share(bits, least, part)
            self.shared_for = bits, rooms, least, part

    def _useful(self):
        """Bytes in RAM that the first step of the next clip can use again."""
        if hasattr(self.plan, "rows_of"):                                               # several clips with bits of their own, see together.py
            return 0
        pieces = {p for i in self.plan.level.unique().tolist() for p in self.levels[i]}
        return sum(self.sizes[p] for region in self.regions.values() if not region.on_card for _, p in region.at if p in pieces)

    def _same_rooms(self):
        """Another share of the card, as with another LoRA or length: what lies in RAM stays there, and only the card is divided again, among the heads it had. False if reading
        all of the RAM again costs less than what the card then leaves unused in every step."""
        size = lambda region: region.units * UNIT if hasattr(region, "units") else region.size
        had, chosen = [k for k, region in sorted(self.regions.items()) if region.on_card], []
        for n in range(len(had), 0, -1):
            chosen = [k for i, k in enumerate(had) if (i + 1) * n // len(had) > i * n // len(had)]
            if sum(size(self.regions[k]) for k in chosen) <= self.card_bytes:
                break
            chosen = []
        unused = self.card_bytes - sum(size(self.regions[k]) for k in chosen)
        if self.lost + unused * len(self.plan.budget) >= self._useful():
            self.lost = self.unused = 0
            return False
        self.unused = unused if unused >= self.slot_bytes else 0
        for region in self.regions.values():
            region.idle.wait()
        start, rooms = self.card_start, dict(self.regions)
        for k in had:
            region = rooms.pop(k)
            region.clear()
            if k in chosen:
                region.start, rooms[k] = start, region
                start += size(region)
        self.regions = rooms
        return True

    def _keep(self, k, region, need):
        """Finds room for what this step needs, first for the pieces that will stay useful the longest. Returns the numbers of the new pieces that got
        room, and of the others, both in the order of the file: neighbours are read together."""
        margin = None if self.margin is None else self.margin[k % 16].T.reshape(-1)
        new, late = region.keep(need, self.units_of, margin)
        if not region.on_card and region.used.rfind(1) + 1 + sum(self.units_of[q >> 8] for q in late) > self.slot_bytes // UNIT:
            region.clear()                                                          # too many holes for one slot: pack it again
            new, late = region.keep(need, self.units_of, margin)
        return np.array(sorted(new), dtype=np.int64), np.array(sorted(late), dtype=np.int64)

    @staticmethod
    def _join(reads, at, size, to):
        """Adds reads of `size` bytes from `at` to the address `to`. Neighbours in the file and in RAM become one read of about 8 MB at most."""
        if not len(at):
            return
        end, there = at + size, to + size
        first = np.flatnonzero(np.concatenate(([True], (at[1:] != end[:-1]) | (to[1:] != there[:-1]))))
        last = np.concatenate((first[1:], [len(at)])) - 1
        for i, j, a, n, t in zip(first.tolist(), last.tolist(), at[first].tolist(), (end[last] - at[first]).tolist(), to[first].tolist()):
            if n <= 8 << 20 and not (reads and reads[-1][0] + reads[-1][1] == a and reads[-1][2] + reads[-1][1] == t):
                reads.append((a, n, t))
                continue
            for a, n, t in zip(at[i:j + 1].tolist(), size[i:j + 1].tolist(), to[i:j + 1].tolist()):
                if reads and reads[-1][0] + reads[-1][1] == a and reads[-1][2] + reads[-1][1] == t and reads[-1][1] < 8 << 20:
                    reads[-1] = (reads[-1][0], reads[-1][1] + n, reads[-1][2])
                else:
                    reads.append((a, n, t))

    def _margins(self, layer):
        margin = self.plan.margins(layer)
        return None if margin is None else margin.numpy()

    def warm(self, plan, card_gb, go_on, extra_slots=0):
        """Before start(): reads what the first step needs into the RAM share, as long as go_on() is true. Does not use the card."""
        if self.running or self.arena is None:
            return 0
        self.plan, total = plan, 0
        self.stream_slots, self.card_bytes, self.card_start = self._card_layout(card_gb, extra_slots)
        try:
            plan.begin(0)
            self._share_for()
            for k, region in sorted(self.regions.items()):
                if not go_on():
                    break
                if k % 16 == 0 or self.margin is None:
                    self.margin = self._margins(k // 16)
                if not region.on_card:
                    reads = []
                    new = self._keep(k, region, self._need(k)[0])[0]
                    self._join(reads, self._at(k)[new], self.size_of[new], self.arena.data_ptr() + region.start + region.place[new] * UNIT)
                    total += self.reads.submit(reads)
                    if len(self.reads.flying) > 4:
                        self.reads.wait()
            while self.reads.flying:
                self.reads.wait()
        except BaseException:
            self.reads.drain()
            self.regions, self.shared_for = {}, None                                # a read may have failed halfway
            raise
        finally:
            self.plan = None
        return total

    def _request(self, r, k):
        """What to read for head k and how it gets to the card. None if the clip was stopped meanwhile."""
        layer, head = divmod(k, 16)
        if head == 0:
            if k == 0:
                self.plan.begin(r)
            self.plan.layer(layer)
            self.margin = self._margins(layer)
        if k == 0 and (self.arena is not None or self.card_bytes or self.regions):
            self._share_for()
        need, level = self._need(k)
        region = self.regions.get(k)
        where, reads, copies, pos, new = np.full(len(need), -1, dtype=np.int64), [], [], 0, ()
        if region:
            region.idle.wait()
            new, need = self._keep(k, region, need)
        else:
            need = np.flatnonzero(need)
        on_card, file, sizes = region is not None and region.on_card, self._at(k), self.size_of[need]
        read, through = int(sizes.sum()), self.size_of[new] if on_card else None
        at, back = self.ring.take(read + (int(through.sum()) if on_card else 0))
        if self.stopping:
            if region:
                region.clear()                                                      # its new pieces will not be read any more
            return None
        wait, here = at, self.ring.data.data_ptr()                                  # where this head's pieces wait for the card
        if region:
            kept = region.place >= 0
            where[kept] = region.place[kept] * UNIT + (region.start if on_card else 0)
            if on_card:                                                             # through the ring to their places on the card
                for a, size, to in zip(file[new].tolist(), through.tolist(), where[new].tolist()):
                    reads.append((a, size, here + wait))
                    copies.append((self.ring.data, wait, size, to))
                    wait += size
            else:
                base = region.start + self.arena.data_ptr()
                reads += [(a, size, base + u * UNIT) for a, size, u in zip(file[new].tolist(), self.size_of[new].tolist(), region.place[new].tolist())]
                pos = (region.used.rfind(1) + 1) * UNIT
                if pos:
                    copies.append((self.arena, region.start, pos, 0))
                    region.idle.clear()
        if read:
            to = np.cumsum(sizes) - sizes
            where[need] = pos + to
            self._join(reads, file[need], sizes, here + wait + to)
            copies.append((self.ring.data, wait, read, pos))
            pos += read
        if pos > self.slot_bytes:
            raise RuntimeError("a head needs more than a slot holds")
        where, active = where.reshape(len(self.sizes), 256), getattr(self.plan, "active", None)
        if active is not None:                                                      # the decoder reads something for every expert, so those that are left out
            out, p = ~active[layer, head].numpy(), self.levels[0][-1]               # point at a piece that is there. Nobody uses what comes of it
            there = where[p] if (where[p] >= 0).any() else where[where >= 0]
            where[:, out] = there[there >= 0][0]
            level[..., torch.from_numpy(out)] = 0
        if k == self.N - 1:
            self.plan.end()
        return level, torch.from_numpy(where.T.copy()), reads, copies, region, back

    # ---- a clip

    def fit_card(self, card_gb):
        """Release incompatible storage before the trunk and clip tensors are allocated."""
        if self.kept is not None and len(self.kept) != CARD_SLOTS * self.slot_bytes + int(card_gb * 1e9) // UNIT * UNIT:
            self.let_go()

    def start(self, plan, passes, card_gb=0., extra_slots=0):
        if self.running:
            self.stop()
        self.fit_card(card_gb)
        self.plan, self.passes, self.stopping, self.error, self.trust = plan, passes, False, None, True
        self.stream_slots, self.card_bytes, self.card_start = self._card_layout(card_gb, extra_slots)
        self.stream = torch.cuda.Stream(self.device)
        plan.late = min(AHEAD, self.N // 2) // 16 + 1
        if len(self.levels) == 1 and not self.index.get("more"):
            ahead = max(1, self.N - 1)
        elif self.N >= 128:
            ahead = max(min(AHEAD, self.N // 2), self.N - self.stream_slots - 32)
        else:
            ahead = min(AHEAD, self.N // 2)
        self.free, self.pending, self.ready, self.ahead = queue.Queue(), queue.Queue(), queue.Queue(), threading.Semaphore(ahead)
        self.ring.reset()
        for i in range(self.stream_slots):
            self.free.put((i * self.slot_bytes, None))
        self.gaps, self.gap_ms, self.per_step, self.finished, self.lane = deque(), 0., [], False, Lane()
        # Until the stream and both workers exist, stop() must still be able to invalidate the old regions.
        kept_was, self._stage = self.kept, None
        try:
            self.card = torch.empty(self.card_start + self.card_bytes, dtype=torch.uint8, device=self.device) if kept_was is None else kept_was
            drv = _cu_driver() if (self.card.is_cuda and hasattr(self.stream, "cuda_stream")) else None
            memcpy_htod = getattr(drv, "cuMemcpyHtoDAsync_v2", None) if drv is not None else None
            use_direct = memcpy_htod is not None
            dev_idx = self.card.device.index if use_direct else None
            card_ptr = self.card.data_ptr() if use_direct else 0
            stream_ptr = self.stream.cuda_stream if use_direct else 0
            side_bytes = self.index["side_bytes"]
            side_card = torch.empty((self.stream_slots, side_bytes), dtype=torch.uint8, device=self.device) if (use_direct and side_bytes <= 65536) else None
            if use_direct and len(self.levels) > 1:
                where_host = [locked((256, len(self.sizes)), torch.int64) for _ in range(self.stream_slots)]
                where_dev = [torch.empty((256, len(self.sizes)), dtype=torch.int64, device=self.device) for _ in range(self.stream_slots)]
                level_host = [locked((256,), torch.int32) for _ in range(self.stream_slots)]
                level_dev = [torch.empty((256,), dtype=torch.int32, device=self.device) for _ in range(self.stream_slots)]
            else:
                where_host = where_dev = level_host = level_dev = None
            self._stage = (side_card, where_host, where_dev, level_host, level_dev)
            # Under cudaMallocAsync, allocations above are stream-ordered on current_stream:
            # wait_stream ensures self.stream cannot write before cudaMallocAsync completes,
            # and record_stream prevents cross-stream reuse if torn down on another stream.
            self.stream.wait_stream(self._cur_stream())
            for t in (self.card, side_card, *(where_dev or ()), *(level_dev or ())):
                _record_stream(t, self.stream)
            self.kept = None
        except BaseException:
            if kept_was is None:
                self.card = None
            self._stage = None
            raise

        def reader():
            try:
                for r in range(passes):
                    self.per_step.append(0)
                    for k in range(self.N):
                        self.ahead.acquire()
                        job = None if self.stopping else self._request(r, k)
                        if job is None:
                            return
                        level, where, reads, copies, region, back = job
                        asked, size = time.perf_counter(), self.reads.submit(reads)
                        self.per_step[-1] += size
                        self.pending.put((k, back, level, where, copies, region, asked, size))
            except BaseException as e:
                self.error, self.trust = e, False
                self.ready.put(None)

        def loader():
            inflight = deque()
            slot_done = [None] * self.stream_slots
            if use_direct and dev_idx is not None:
                torch.cuda.set_device(dev_idx)

            def finish_one(sync):
                ev, reg, ret, begin, size = inflight.popleft()
                if sync:
                    ev.synchronize()
                self.lane.copied(size, begin.elapsed_time(ev) / 1000, True)          # by the card's clock: this thread does not wait for each copy
                if reg:
                    reg.idle.set()
                if ret:
                    self.ring.give(ret)
                self.ahead.release()

            def drain_ready():
                while inflight and inflight[0][0].query():
                    finish_one(False)

            def htod_async(dst_addr, src_addr, nbytes):
                err = int(memcpy_htod(
                    ctypes.c_uint64(dst_addr),
                    ctypes.c_void_p(src_addr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_void_p(stream_ptr),
                ))
                if err:
                    from .cu import failed
                    raise failed(err, "copying weights to the card")

            try:
                for _ in range(passes * self.N):
                    drain_ready()
                    while True:
                        if self.stopping:
                            return
                        try:
                            item = self.pending.get_nowait()
                            break
                        except queue.Empty:
                            if inflight:
                                finish_one(True)
                            else:
                                item = self.pending.get()
                                break
                    if item is None:
                        return
                    *item, asked, size = item
                    began = time.perf_counter()
                    self.reads.wait()
                    self.lane.read(size, asked, began, time.perf_counter())
                    drain_ready()
                    while True:
                        if self.stopping:
                            return
                        try:
                            place = self.free.get_nowait()
                            break
                        except queue.Empty:
                            if inflight:
                                finish_one(True)
                            else:
                                place = self.free.get()
                                break
                    if place is None or self.stopping:
                        return
                    (k, back, level, where, copies, region), (slot_at, last) = item, place
                    slot_idx = slot_at // self.slot_bytes
                    if last is not None:
                        self.stream.wait_event(last)
                    begin = self.stream.record_event(torch.cuda.Event(enable_timing=True))      # it also makes the card current in this thread, which the driver's own copies need
                    if use_direct:
                        for source, a, n, to in copies:
                            to += 0 if to >= self.card_start else slot_at           # places on the card count from the start of all slots
                            htod_async(card_ptr + to, source.data_ptr() + a, n)
                        if side_card is not None:
                            side = side_card[slot_idx]
                            htod_async(side.data_ptr(), self.side[k].data_ptr(), side_bytes)
                        else:
                            with torch.cuda.stream(self.stream):
                                side = self.side[k].to(self.device, non_blocking=True)
                        if where is not None:
                            where[(where >= 0) & (where < self.card_start)] += slot_at
                            if where_host is not None:
                                prev_ev = slot_done[slot_idx]
                                if prev_ev is not None:
                                    prev_ev.synchronize()
                                wh, wd = where_host[slot_idx], where_dev[slot_idx]
                                wh.copy_(where)
                                htod_async(wd.data_ptr(), wh.data_ptr(), wh.numel() * wh.element_size())
                                there = wd
                                bits_i32 = self.level_bits[level].int()
                                if tuple(bits_i32.shape) == (256,):
                                    lh, ld = level_host[slot_idx], level_dev[slot_idx]
                                    lh.copy_(bits_i32)
                                    htod_async(ld.data_ptr(), lh.data_ptr(), lh.numel() * lh.element_size())
                                    chosen = ld
                                else:
                                    with torch.cuda.stream(self.stream):
                                        chosen = send(bits_i32, self.device)
                            else:
                                with torch.cuda.stream(self.stream):
                                    there = send(where, self.device)
                                    chosen = None if level is None else send(self.level_bits[level].int(), self.device)
                        else:
                            there = chosen = None
                    else:
                        with torch.cuda.stream(self.stream):
                            for source, a, n, to in copies:
                                to += 0 if to >= self.card_start else slot_at       # places on the card count from the start of all slots
                                self.card[to:to + n].copy_(source[a:a + n], non_blocking=True)
                            side = self.side[k].to(self.device, non_blocking=True)
                            if where is not None:
                                where[(where >= 0) & (where < self.card_start)] += slot_at
                                there = send(where, self.device)
                                chosen = None if level is None else send(self.level_bits[level].int(), self.device)
                            else:
                                there = chosen = None
                    done = self.stream.record_event(torch.cuda.Event(enable_timing=True))
                    slot_done[slot_idx] = done
                    self.ready.put((k, slot_at, side, there, chosen, done))
                    inflight.append((done, region, back, begin, sum(n for _, _, n, _ in copies)))
                while inflight:
                    finish_one(True)
                self.finished = True
            except OSError as e:
                self.error, self.trust = e, False
                self.ready.put(None)
            except BaseException as e:
                self.error = e
                self.ready.put(None)

        self.workers = [threading.Thread(target=f, daemon=True, name=f"MAGI-2 {f.__name__}") for f in (reader, loader)]
        self.running = True
        try:
            for t in self.workers:
                t.start()
        except BaseException:
            self.trust = False
            self.stop()
            raise

    def waited(self):
        """Seconds in which the card stood still until a head was there, as far as it has worked. Timed on the card: this thread runs ahead of it."""
        while self.gaps and self.gaps[0][1].query():
            begin, end = self.gaps.popleft()
            self.gap_ms += begin.elapsed_time(end)
        return self.gap_ms / 1000

    def _cur_stream(self):
        return torch.cuda.current_stream(self.device if str(self.device).startswith("cuda") else None)

    def get(self, key, check=lambda: None):
        here = self._cur_stream()
        idle = here.record_event(torch.cuda.Event(enable_timing=True))          # the card is through with the work before
        while True:
            try:
                item = self.ready.get(timeout=.2)
                break
            except queue.Empty:
                check()                                                             # may raise: the user stopped the run
                if self.finished and self.ready.empty():                            # nothing more will come: better an error than waiting for ever
                    raise RuntimeError(f"the experts {key} were not planned for this step")
        if self.error:
            raise self.error
        k, slot_at, side, where, level, done = item
        if k != (key[0] - 2) * 16 + key[1]:
            raise RuntimeError(f"expected experts {key}, got head {k}")
        here = self._cur_stream()
        here.wait_event(done)
        self.gaps.append((idle, here.record_event(torch.cuda.Event(enable_timing=True))))
        for t in (side, where, level):                                              # made on the loader's stream: without this, their memory is used
            _record_stream(t, here)                                                 # again for a later head while the card still decodes this one
        self.held = slot_at
        return dict(data=self.card, side=side, where=where, level=level)

    def release(self):
        self.free.put((self.held, self._cur_stream().record_event()))

    def let_go(self):
        """Gives up the experts that stop(keep=True) left on the card."""
        if self.kept is not None:
            self.kept = None
            for region in self.regions.values():
                if region.on_card:
                    region.clear()

    def stop(self, keep=False):
        """Ends a clip, finished or not: both threads are over and the card's memory is free. What is in RAM stays valid.
        keep: what stays on the card stays there for the next start(), if every pass was finished and there is room for the same share."""
        if not self.running:
            return keep or self.let_go()
        self.stopping, self.running, self.plan.cancelled = True, False, True
        reader, loader = self.workers
        self.pending.put(None)                                                      # wakes both wherever they wait
        self.free.put(None)
        self.ring.close()
        if loader.ident is not None:
            loader.join()
        self.stream.synchronize()
        for region in self.regions.values():                                        # nothing is being copied any more
            region.idle.set()
        self.ahead.release()
        if reader.ident is not None:
            reader.join()
        self._cur_stream().synchronize()
        if not self.reads.drain() or not self.trust:                                # a read failed: do not trust the RAM share
            self.regions, self.shared_for = {}, None
        for region in self.regions.values():
            region.idle.set()                                                       # also the one that the reader took last
        self.lost += self.unused * len(self.per_step)
        if self.unused and self.arena is not None and self.lost > len(self.arena):                             # over several clips, dividing everything again would have been cheaper
            self.regions, self.shared_for, self.lost, self.unused = {}, None, 0, 0
        self.kept = self.card
        if not (keep and self.finished and self.card_bytes and any(r.on_card for r in self.regions.values())):
            self.let_go()
        self.card = self.plan = self.stream = self.free = self.pending = self.ready = self.ahead = self.workers = self._stage = None
        self.error = None


def make_plan(index, budget, least=None, kind=Plan, active=None, own=None, **how):
    """A plan that follows what each expert added for this clip in the step before. budget: mean bits per weight of every step."""
    bits = sorted(float(b) for b in index["levels"])
    typical = {1.: .28, 2.: .115, 4.: .04}                                          # for heads without a measurement
    error = torch.tensor([[typical[b] if v is None or v != v else v for v in index["error"][f"{b:g}"]] if index["error"] else [typical.get(b, .2)] * HEADS for b in bits])
    with open(os.path.join(HERE, "sens.json")) as f:
        sens = json.load(f)
    square = torch.stack([torch.tensor([[v[0] ** 2, v[1] ** 2] for v in case.values()]) for case in sens.values()]).mean(0)
    weight = torch.cat((square, square.mean(1, keepdim=True) / 4), 1)               # video, sound, text
    prior = os.path.join(index["folder"] or "", "prior.pt")
    plan = kind(bits, error, weight, budget, torch.load(prior, weights_only=True) if index["folder"] and os.path.exists(prior) else None, least, active=active, own=own, **how)
    plan.learns |= bool(index.get("more"))                                          # LatentFlow: one plane for all experts, finer ones for the busiest
    return plan
