"""CPU checks for EntroPack expert indexing, cache allocation and INT8 layout."""
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine import entropack, experts, one_size
from engine.loader import UNIT
from engine.pieces import FILE, PAGE


def _fixture():
    files = SimpleNamespace(at={}, meta={}, parts=[])
    for shard, (matrix, rows, width) in enumerate(one_size.MATRICES):
        name = f"block.layers.2.mlp.moe_mlp.{matrix}"
        part = SimpleNamespace(path=f"shard-{shard}", at={})
        files.parts.append(part)
        offset, chunks = PAGE - 100, []
        for i in range(64):
            key = f"{name}.ep_slab_{i:03d}"
            size = UNIT + 1 if i == 4 else 257 + i
            part.at[key] = ("U8", [size], offset, size)
            files.at[key] = ("U8", [size], shard * FILE + offset, size)
            chunks.append(dict(bytes=size, shape=[64 * rows, width], orig_shape=[64, rows, width],
                               experts=[64 * i, 64 * (i + 1)], dtype="bfloat16", target_bpp=1.5 + .5 * shard))
            offset += size
        files.meta[name] = dict(kind="moe_entropack", orig_shape=[4096, rows, width],
                                chunk_experts=64, chunks=chunks)
    return files


def _read(files):
    with (patch.object(entropack, "Files", return_value=files), patch.object(one_size, "LAYERS_WITH", [2]),
          patch.object(entropack, "check_full"), patch.object(entropack, "os") as filesystem):
        filesystem.path.getsize.return_value = 2 * UNIT
        filesystem.stat.return_value.st_mtime_ns = 0
        return entropack.read_index("fixture")


def _shares(loader):
    entropack.Loader._share_for(loader)
    return {k: (r.start, r.size, r.on_card) for k, r in loader.regions.items()}


class EntroPackTests(TestCase):
    def test_slab_header_checked_and_cached_once(self):
        body = b"_" * 1200
        prefix = len(body).to_bytes(8, "little") + body
        slab = prefix + b"payload"
        info = dict(shape=[16, 512], bytes=len(slab))
        desc = {"shape": (16, 512), "dtype": torch.bfloat16}
        calls = []

        def read(header):
            calls.append(header)
            return desc

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "layer"
            path.write_bytes(b"pad" + slab)
            with patch.dict(sys.modules, {"engine.entropack_decode": SimpleNamespace(read=read)}):
                for _ in range(2):
                    entropack.prepare([None, path], [(FILE + 3, info)])
        self.assertEqual(calls, [prefix])
        self.assertIs(info[entropack._SPEC], desc)
        for data in (b"", b"\0" * 8, b"\xff" * 8, prefix[:-1]):
            with self.assertRaises(ValueError):
                entropack._read_spec(io.BytesIO(data), 0, info, read)
        for change in (dict(shape=[16, 513]), dict(dtype=torch.float32)):
            with self.assertRaises(ValueError):
                entropack._read_spec(io.BytesIO(slab), 0, info, lambda _: dict(desc, **change))

    def test_index_groups_slabs_and_sizes_each_head(self):
        files = _fixture()
        index = _read(files)
        self.assertEqual(len(index["segments"]), 16)
        self.assertTrue(all(len(head) == 8 for head in index["segments"]))
        self.assertEqual(index["slots"], [UNIT, 3 * UNIT] + [UNIT] * 14)
        self.assertEqual(index["slot"], 3 * UNIT)
        self.assertEqual(index["forms"], [[(1.5, 0, None), (2., 0, None)]] * 16)
        self.assertEqual(index["bits"], .001)
        self.assertEqual(len(index["chunks"]), 16)
        for head, chunks in enumerate(index["chunks"]):
            expected = [chunk for matrix in files.meta.values() for chunk in matrix["chunks"][4 * head:4 * head + 4]]
            self.assertEqual(chunks, expected)

        first = index["segments"][0]
        self.assertEqual(first[0], (0, 0, PAGE - 100, 2 * PAGE, 0, 257))
        self.assertEqual(first[1], (PAGE, 2 * PAGE, 157, PAGE, 512, 258))
        self.assertEqual(first[4], (FILE, 5 * PAGE, PAGE - 100, 2 * PAGE, 2048, 257))

    def test_index_rejects_bad_slab_metadata(self):
        files = _fixture()
        name = "block.layers.2.mlp.moe_mlp.W_gate_up"
        key = name + ".ep_slab_001"
        desc = files.meta[name]
        chunk = desc["chunks"][1]
        dtype, shape, offset, size = files.at[key]
        for record, field, value in (
            (desc, "orig_shape", [4095, 4096, 512]),
            (chunk, "experts", [65, 129]),
            (chunk, "shape", [64 * 4096, 511]),
            (chunk, "orig_shape", [63, 4096, 512]),
            (chunk, "dtype", "float32"),
            (chunk, "bytes", size + 1),
            (chunk, "target_bpp", 0.),
            (chunk, "target_bpp", 16.5),
            (chunk, "target_bpp", float("nan")),
            (chunk, "target_bpp", True),
            (files.at, key, ("I8", shape, offset, size)),
            (files.at, key, (dtype, [1, size], offset, size)),
            (files.at, key, (dtype, shape, offset, size - 1)),
        ):
            with self.subTest(field=field, value=value), patch.dict(record, {field: value}):
                with self.assertRaisesRegex(ValueError, "W_gate_up"):
                    _read(files)
        with patch.dict(desc, dict(chunk_experts=32)), self.assertRaisesRegex(ValueError, "or 128 of 32"):      # says 32, but has the slabs of 64
            _read(files)

    def test_shares_full_heads_on_card_and_level_reads_in_ram(self):
        slots = [UNIT, 2 * UNIT, UNIT, 3 * UNIT, 2 * UNIT, 7 * UNIT]
        start = 5 * UNIT
        loader = SimpleNamespace(index={"slots": slots}, N=5, card_start=start, card_bytes=3 * UNIT,
                                 arena=range(13 * PAGE - 1), regions={}, shared_for=None, _same_rooms=lambda: False, _ram_size=slots.__getitem__)
        self.assertEqual(_shares(loader), {
            2: (start, UNIT, True),
            3: (0, 12 * PAGE, False),
            4: (start + UNIT, 2 * UNIT, True),
        })
        regions = loader.regions
        _shares(loader)
        self.assertIs(loader.regions, regions)

        with patch.object(regions[2].idle, "wait") as wait:
            loader.card_bytes = 12 * UNIT
            self.assertEqual(_shares(loader), {
                k: (start + sum(slots[:k]), size, True) for k, size in enumerate(slots[:loader.N])
            })
            wait.assert_called_once_with()

    def test_ram_shares_respect_page_and_slot_limits(self):
        for capacity, expected in (
            (PAGE - 1, {}),
            (PAGE, {1: (0, PAGE, False)}),
            (4 * UNIT, {0: (0, UNIT, False), 1: (UNIT, 2 * UNIT, False)}),
        ):
            with self.subTest(capacity=capacity):
                loader = SimpleNamespace(index={"slots": [UNIT, 2 * UNIT]}, N=2, card_start=0, card_bytes=0,
                                         arena=range(capacity), regions={}, shared_for=None, _ram_size=[UNIT, 2 * UNIT].__getitem__)
                self.assertEqual(_shares(loader), expected)

    def test_store_codes_round_trips_through_experts_plain(self):
        rng = torch.Generator().manual_seed(7)
        codes = [torch.randint(-128, 128, (2, rows, width), dtype=torch.int8, generator=rng)
                 for _, rows, width in one_size.MATRICES]
        packed = [torch.empty_like(matrix) for matrix in codes]
        for out, matrix in zip(packed, codes):
            entropack.store_codes(out, matrix)
        for restored, matrix in zip(experts.plain([packed[0], None, packed[1], None]), codes):
            self.assertTrue(torch.equal(restored, matrix))


if __name__ == "__main__":
    main()
