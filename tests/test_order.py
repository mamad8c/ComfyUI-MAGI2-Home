"""Weights whose experts are moved within their head: engine/order.py finds the order, the router and the LoRAs follow it."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402
import tests.fake_card  # noqa: E402,F401
from engine import entropack, lora, model, order  # noqa: E402
from engine.order import follow  # noqa: E402
from engine.layout import EXPERT_LAYERS  # noqa: E402

ROWS = torch.randn(36, 4096, 512, generator=torch.Generator().manual_seed(1), dtype=torch.bfloat16)
MOVED = torch.stack([torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(100 * n + h)) for h in range(16)]) for n in range(36)])


def pack(name, moved, folder):
    """The part of an EntroPack that order.py reads."""
    path = folder / name
    path.write_bytes(b"x")
    keys = {order.KEY.format(i): n for n, i in enumerate(EXPERT_LAYERS)}
    rows = lambda key: ROWS[keys[key]].view(16, 256, 512)[torch.arange(16)[:, None], moved[keys[key]]].reshape(4096, 512).float()
    return SimpleNamespace(meta={key: {"permuted": moved is not PLAIN} for key in keys}, parts=[SimpleNamespace(path=str(path))], tensor=rows)


PLAIN = torch.arange(256).repeat(36, 16, 1)


def known():
    return patch.object(order, "_known", return_value=[order.marks(rows) for rows in ROWS])


def test_the_order_is_found(tmp_path):
    with known():
        files = pack("a", MOVED, tmp_path)
        assert torch.equal(order.of(dict(file=files)), MOVED)
        with patch.object(order, "marks", side_effect=AssertionError):                       # remembered
            assert torch.equal(order.of(SimpleNamespace(file=files)), MOVED)
        assert order.of(dict(file=pack("b", PLAIN, tmp_path))) is None
        assert order.of({}) is None and order.of(None) is None and order.of(SimpleNamespace(file=None)) is None


def test_an_unknown_row_is_refused(tmp_path):
    with known():
        files = pack("c", MOVED, tmp_path)
        broken = files.tensor(order.KEY.format(9)).clone()
        broken[300] += 1
        whole = files.tensor
        files.tensor = lambda key: broken if key == order.KEY.format(9) else whole(key)
        try:
            order.of(dict(file=files))
        except ValueError as e:
            assert "layer 9" in str(e) and "Download" in str(e)
        else:
            raise AssertionError("accepted")


def test_the_router_follows_once(tmp_path):
    """Every pair of experts and trunk: the router's rows end up in the order of the experts."""
    with known():
        a, b, plain = pack("d", MOVED, tmp_path), pack("e", MOVED.flip(0), tmp_path), pack("f", PLAIN, tmp_path)
        usual = SimpleNamespace(at={})
        for experts, there in ((a, MOVED), (b, MOVED.flip(0)), (plain, PLAIN)):
            for trunk, own in ((usual, PLAIN), (SimpleNamespace(file=a), MOVED), (SimpleNamespace(file=b), MOVED.flip(0)), (SimpleNamespace(file=plain), PLAIN)):
                got = order.given(dict(file=experts), trunk).get("order")
                rows = ROWS[7].view(16, 256, 512)[torch.arange(16)[:, None], own[7]]
                if got and got[0] is not None:
                    rows = rows[torch.arange(16)[:, None], got[0][7]]
                assert torch.equal(rows, ROWS[7].view(16, 256, 512)[torch.arange(16)[:, None], there[7]])
                if got:
                    assert torch.equal(got[1].gather(-1, there), PLAIN)                      # place is where each expert lies
                else:
                    assert there is PLAIN and own is PLAIN
        assert order.given(dict(file=a), SimpleNamespace(file=a))["order"][0] is None        # its own trunk: nothing is moved twice
        assert order.given({}, usual) == {}


def test_router_and_bias_together():
    router, bias = follow(MOVED[7], ROWS[7], torch.arange(4096.))
    assert torch.equal(router, ROWS[7][bias.long()]) and torch.equal(bias.view(16, 256) % 256, MOVED[7].float())


def test_a_lora_for_experts_follows():
    """The same experts at other places, with the same calls, change the result in the same way."""
    r = torch.Generator().manual_seed(3)
    n, calls = 6, [3, 0, 2, 4, 1, 2]
    bank = [torch.randint(-127, 128, (n, 4096, 512), dtype=torch.int8, generator=r), torch.rand((n, 4096), generator=r) / 5000,
            torch.randint(-127, 128, (n, 512, 2048), dtype=torch.int8, generator=r), torch.rand((n, 512), generator=r) / 5000]
    own = lora.ExpertLora({(0, e): {part: (torch.randn((4, width), generator=r).bfloat16() / 30, torch.randn((rows, 4), generator=r).bfloat16() / 30)
                                    for part, (rows, width) in lora.EXPERT_PARTS.items()} for e in (0, 3, 5)})
    x = torch.randn((5, 512), generator=r).bfloat16()
    tokens = [torch.randint(0, 5, (c,), generator=r) for c in calls]
    weights = [torch.rand(c, generator=r) for c in calls]
    lies = torch.tensor([4, 2, 0, 5, 1, 3])                                                  # which expert lies at each place
    results = []
    for order_, place in ((torch.arange(n), None), (lies, lies.argsort().tolist())):
        out = torch.zeros((5, 512), dtype=torch.bfloat16)
        own.add([m[order_] for m in bank], x, 0, torch.cat([tokens[e] for e in order_]), torch.cat([weights[e] for e in order_]), torch.tensor([calls[e] for e in order_]), out, place)
        results.append(out)
    assert results[0].any() and torch.equal(*results)
    assert order.places(SimpleNamespace(place=[[1, 0]]), 0) == ([1, 0],) and order.places(SimpleNamespace(), 0) == ()


def test_experts_that_are_left_out_follow(tmp_path):
    """fewer.py counts the experts as MAGI-2 does, the router's bias as they lie."""
    sizes = {"router.weight": (4096, 512), "linear_g.weight": (64, 6144), "pre_norm.weight": (1, 6144), "_norm.weight": (1, 128), ".proj.weight": (24, 24576)}

    class File:
        def tensor(self, key):
            return torch.arange(4096.) if key.endswith("expert_bias") else ROWS[0] if key.endswith("router.weight") else torch.zeros(next((s for end, s in sizes.items() if key.endswith(end)), (24,)))
    active = torch.rand((36, 16, 256), generator=torch.Generator().manual_seed(5)) > .3
    with known(), patch.object(model, "Matrix", lambda *a: None):
        order_ = order.given(dict(file=pack("g", MOVED, tmp_path)), SimpleNamespace(at={}))["order"]
        there = model.Layer(File(), 2, torch.device("cpu"), active=active, order=order_)
        plain = model.Layer(File(), 2, torch.device("cpu"), active=active)
    at = (MOVED[0] + torch.arange(16)[:, None] * 256).view(-1)
    assert torch.equal(there.bias, plain.bias[at]) and torch.equal(there.router, plain.router[at])


def test_the_slow_decoder_takes_every_number_of_slabs():
    """It is only there to compare. Both halves of a head, in slabs of 64 and of 32."""
    for n in (4, 8):
        each, asked = 256 // n, []

        def one(data, shape, info):
            asked.append((int(data[0]), len(data), shape, info))
            return torch.full(shape, info, dtype=torch.int8), torch.full((shape[0],), float(info))
        card = torch.arange(2 * n).repeat_interleave(64).byte()
        with patch.dict(sys.modules, {"engine.entropack_decode": SimpleNamespace()}), patch.object(engine, "entropack_decode", SimpleNamespace(), create=True), patch.object(entropack, "decode_matrix", one):
            found = entropack.decode_head(card, 0, [(0, 0, 0, 0, 64 * i, 64) for i in range(2 * n)], list(range(2 * n)))
        assert asked == [(i, 64, (each * (4096, 512)[i >= n], (512, 2048)[i >= n]), i) for i in range(2 * n)]
        for m in (0, 1):
            assert all(torch.equal(found[2 * m + 1][e], torch.full_like(found[2 * m + 1][e], n * m + e // each)) for e in range(256))


def test_the_real_marks():
    assert torch.tensor(order._known.__wrapped__()).shape == (36, 16, 256)
    assert all(len(set(head)) == 256 for layer in order._known.__wrapped__() for head in layer)


def test_slabs_of_32():
    name, rows, width = "block.layers.2.mlp.moe_mlp.W_gate_up", 4096, 512
    for each in (64, 32):
        chunks = [dict(bytes=300 + i, shape=[each * rows, width], orig_shape=[each, rows, width], experts=[each * i, each * (i + 1)], dtype="bfloat16", target_bpp=1.2 + i % 4) for i in range(4096 // each)]
        files = SimpleNamespace(meta={name: dict(kind="moe_entropack", orig_shape=[4096, rows, width], chunk_experts=each, chunks=chunks)},
                                at={f"{name}.ep_slab_{i:03d}": ("U8", [300 + i], 1000 * i, 300 + i) for i in range(len(chunks))})
        assert [info["experts"][0] for _, _, info in entropack.slabs(files, name, rows, width)] == list(range(0, 4096, each))
        chunks.pop()
        try:
            entropack.slabs(files, name, rows, width)
        except ValueError:
            continue
        raise AssertionError("a slab is missing")


if __name__ == "__main__":
    import tempfile
    torch.set_num_threads(4)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as folder:
                test(*[Path(folder)] * test.__code__.co_argcount)
            print(name)
