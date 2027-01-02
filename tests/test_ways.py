"""The SSD is read in the way that is fastest on this PC: the same bytes, how many reads at once, what is chosen and remembered. python tests/test_ways.py"""
import ctypes
import json
import logging
import os
import pathlib
import random
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
package = types.ModuleType("magi2_ways")
package.__path__ = [str(ROOT)]
sys.modules["magi2_ways"] = package
from magi2_ways.engine import loader as L, settings as S, system  # noqa: E402

MB, said = 1 << 20, []
log = logging.getLogger("MAGI-2 Home")
log.setLevel(logging.INFO)
log.addHandler(type("Said", (logging.Handler,), {"emit": lambda self, r: said.append(r.getMessage())})())

# The number of threads follows the bytes on their way: reads of half the size, twice as many of them, but never more than the crew
class Crew:
    name = "crew"

    def submit(self, fds, n, at, size, to, threads):
        self.threads, self.at = threads, list(at)
        return 1

    def wait_for(self, job):
        return 0


crew = Crew()
for way, size, threads in (((64, 4, 0), 4, 64), ((64, 4, 0), 3.5, 64), ((16, 4, 0), 4, 16), ((16, 4, 0), 3.5, 16), ((16, 4, 0), 1, 64), ((16, 4, 0), .75, 64), ((8, 1, 0), 1, 8), ((8, 1, 0), 4, 2), ((12, 4, 24), 4, 12), ((12, 4, 24), 2, 24)):
    reads = L.Reads(crew, [3], L.THREADS, way[0] * way[1] * MB)
    reads.submit([(0, int(size * MB), 4096)] * 20)
    assert crew.threads == threads, (way, size, crew.threads)
L.Reads(crew, [3], 7).submit([(0, MB, 4096)])
assert crew.threads == 7                                             # without a limit: as many as it was given

# Handles of their own: the reads take turns, and each keeps its file and its place
reads = L.Reads(crew, [3, 4], 8, None, [5, 6, 7, 8])
reads.submit([(i % 2 * L.FILE + i * MB, MB, 4096) for i in range(6)])
assert [divmod(a, L.FILE) for a in crew.at] == [(2, 0), (5, MB), (2, 2 * MB), (5, 3 * MB), (2, 4 * MB), (5, 5 * MB)], crew.at
assert list(reads.fds) == [3, 4, 5, 6, 7, 8] and reads.turns == 2
assert L.Reads(crew, [3, 4], 8, None, [5]).turns == 0                  # not all files could be opened again: all reads through the first handles

with tempfile.TemporaryDirectory() as folder:
    files = [os.path.join(folder, name) for name in ("one.safetensors", "two.safetensors")]
    data = [random.Random(i).randbytes(24 * MB) for i in range(2)]
    for path, content in zip(files, data):
        with open(path, "wb") as f:
            f.write(content)
    lib = L.library()
    for way in (L.WAY, (16, 4 * MB, 0), (8, MB, 0), (12, 2 * MB, 24), (3, 4 * MB, 2)):
        fds = [L.open_direct(path)[0] for path in files]
        reads, memory = L._readers(lib, fds, L.THREADS, files, way), L.Memory(48 * MB, "cpu")
        assert len(fds) == 2 * (1 + way[2]) and reads.most == way[0] * way[1]
        for begin in (0, 1):                                            # two jobs on their way
            reads.submit([(f * L.FILE + at, way[1], memory.address + f * 24 * MB + at) for f in range(2) for at in range(0, 24 * MB, way[1]) if at // way[1] % 2 == begin])
        reads.wait(), reads.wait()
        assert ctypes.string_at(memory.address, 48 * MB) == b"".join(data), way
        memory.close()
        for fd in fds:
            L.close_file(fd)

    # The fastest way is taken, if it is more than 5% faster than the usual one, and remembered with the speed
    S.speeds_file, big = os.path.join(folder, "ssd.json"), os.path.join(folder, "big.safetensors")
    with open(big, "wb") as f:
        f.truncate(1_200_000_000)
    index, mixed = {"files": [big], "gb": 1.2}, {"files": [big]}
    path, name = S._experts_file(index)
    S.WAYS, tried, real = [*S.WAYS, (12, 4 * MB, 24)], [], S._reading          # with the way for Windows, on every system

    def told(speeds):
        def reading(lib, files, memory, way, at, seconds):
            tried.append(way)
            if speeds.get(way) is None:
                raise OSError("this way fails here")
            return speeds[way], at
        return reading

    def new_session():
        S._speeds.clear(), S._days.clear(), L.ways.clear(), tried.clear()

    usual = {way: 4. for way in S.WAYS}
    S._reading = told({**usual, (12, 4 * MB, 24): 6.3})
    assert not S.speed_known(index) and abs(S.disk_speed(index) - 6.3 / S.ONE_SSD) < 1e-9 and S.speed_known(index)
    assert L.ways == {path: (12, 4 * MB, 24)} and json.load(open(S.speeds_file))[name]["way"] == [12, 4 * MB, 24] and tried == [L.WAY, *S.WAYS]
    assert "12 x 4 MB (own handles) 6.3 GB/s" in said[-1] and "fastest way: 12 x 4 MB" in said[-1], said[-1]
    assert abs(S.shown(index, S.disk_speed(index)) - 6.3) < 1e-9 and S.shown(index, 5., 5.) == 5. and S.shown(mixed, 5.) == 5.
    new_session()                                                       # ComfyUI starts again: nothing is measured
    assert S.speed_known(index) and abs(S.disk_speed(index) - 6.3 / S.ONE_SSD) < 1e-3 and not tried and L.ways[path] == (12, 4 * MB, 24) and S.speed_day(index)
    line = S.doubt_speed(index, S.disk_speed(index), 10., 9., 80e9, 82e9)      # the first step gave 8 GB/s: the number that people see, and the way stays
    assert "8.0 GB/s" in line and "not 6.3" in line and json.load(open(S.speeds_file))[name]["way"] == [12, 4 * MB, 24], line
    S.forget_speed(index)
    assert not S.speed_known(index) and path not in L.ways
    S._reading = told({**usual, (16, 4 * MB, 0): 4.1})                       # hardly faster: the usual way stays
    S.disk_speed(index)
    assert L.ways[path] == L.WAY
    S.forget_speed(index), tried.clear()
    S._reading = told({**usual, (12, 4 * MB, 24): None, (16, 2 * MB, 0): 5.})  # a way that fails is left out
    S.disk_speed(index)
    assert L.ways[path] == (16, 2 * MB, 0) and len(tried) == 1 + len(S.WAYS)
    S.forget_speed(index), tried.clear()
    S._reading = told({way: .5 for way in S.WAYS})                             # a slow drive is not read six times
    S.disk_speed(index)
    assert tried == [L.WAY, L.WAY] and L.ways[path] == L.WAY

    # Remembered by an older version, without a way: tested again, once. A damaged entry too
    S._reading = told({**usual, (16, 4 * MB, 0): 6.})
    for old in ({"gb_s": 3.5, "day": "2026-12-30"}, {"gb_s": 3.5, "day": "2026-12-30", "way": [0, 4, 0]}, {"gb_s": 3.5, "day": "2026-12-30", "way": "fast"}):
        new_session()
        json.dump({name: old}, open(S.speeds_file, "w"))
        assert not S.speed_known(index) and abs(S.disk_speed(index) - 6. / S.ONE_SSD) < 1e-9 and L.ways[path] == (16, 4 * MB, 0)
    new_session()                                                       # a speed that the user typed: the way is found all the same
    os.remove(S.speeds_file)
    S.find_way(index)
    assert L.ways[path] == (16, 4 * MB, 0)

    # With real reads, of both kinds of files
    S._reading = real
    for one in (index, mixed):
        S.forget_speed(one)
        assert S.disk_speed(one) > 0 and L.ways[path] in S.WAYS
    small = os.path.join(folder, "one.safetensors")
    assert S.disk_speed({"files": [small]}) > 0 and L.ways[os.path.realpath(small)] == L.WAY      # a file too small for the test of the ways
assert system.WINDOWS or system.open_direct(__file__, True)[0] > 0
print("ok")
