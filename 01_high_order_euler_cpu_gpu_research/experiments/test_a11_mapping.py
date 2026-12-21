"""Offline index proof for the A11 K=1 face schedulers, independent of CUDA timing."""
from itertools import product
import unittest


PADS = (0, 1, 2, 4)
# 256² uses 16x16. The two larger grids share 8x32 but differ in padding.
SHAPES = ((8, 32), (16, 16))


def schedule(bx, by, split):
    """Yield (warp, direction, pass, face index) before partial-tile masking."""
    threads = bx * by
    counts = ((bx + 1) * by, bx * (by + 1))
    for lane in range(threads):
        warp = lane >> 5
        if split:
            axis = warp & 1
            start = (warp >> 1) * 32 + (lane & 31)
            for step, f in enumerate(range(start, counts[axis], threads // 2)):
                yield warp, axis, step, f
        else:
            for step, f in enumerate(range(lane, max(counts), threads)):
                for axis in (0, 1):
                    yield warp, axis, step, f


def materialize(tasks, bx, by, width, height, s, fpad):
    """Emit both face tables as address -> (stencil lower address, stride)."""
    pitch = bx + 4 + s
    interior = 2 * pitch + 2
    tables = ({}, {})
    work = [set() for _ in range(bx * by // 32)]
    for warp, axis, step, f in tasks:
        if axis == 0:
            y, x = divmod(f, bx + 1)
            if x > width or y >= height:
                continue
            lower, stride = interior + y * pitch + x - 1, 1
        else:
            y, x = divmod(f, bx)
            if x >= width or y > height:
                continue
            lower, stride = interior + (y - 1) * pitch + x, pitch
        dst = f + y * fpad
        if dst in tables[axis]:
            raise AssertionError(f"duplicate face {axis=} {dst=}")
        tables[axis][dst] = lower, stride
        work[warp].add((axis, step))
    return tables, [len(segments) for segments in work]


def verify(tables, bx, by, width, height, s, fpad):
    """Derive face and stencil coordinates independently from each consuming cell."""
    pitch = bx + 4 + s
    # Logical coordinates stored by the cooperative load, excluding padding.
    loaded = {i + (i // (bx + 4)) * s: (i % (bx + 4) - 2, i // (bx + 4) - 2)
              for i in range((bx + 4) * (by + 4))}
    if len(loaded) != (bx + 4) * (by + 4) or max(loaded) >= pitch * (by + 4):
        raise AssertionError("invalid state allocation")
    for axis, table in enumerate(tables):
        dx, dy = 1 - axis, axis
        face_pitch = bx + dx + fpad
        if len(table) != (width + dx) * (height + dy):
            raise AssertionError("missing or extra face")
        for address, (lower, stride) in table.items():
            y, x = divmod(address, face_pitch)
            if not (0 <= x < width + dx and 0 <= y < height + dy
                    and 0 <= address < face_pitch * (by + dy)):
                raise AssertionError("face outside valid tile")
            for k in (-1, 0, 1, 2):
                if loaded.get(lower + k * stride) != (x + (k - 1) * dx, y + (k - 1) * dy):
                    raise AssertionError("incorrect stencil or read from padding")
    fx, fy = tables
    for y in range(height):
        for x in range(width):
            left = y * (bx + 1 + fpad) + x
            bottom = y * (bx + fpad) + x
            if not (left in fx and left + 1 in fx and bottom in fy and bottom + bx + fpad in fy):
                raise AssertionError("uninitialized flux read by fixed_difference")


class FaceMapping(unittest.TestCase):
    def test_all_partial_tiles(self):
        for bx, by in SHAPES:
            schedules = [list(schedule(bx, by, split)) for split in (False, True)]
            cases = 0
            for width, height, s, fpad in product(range(1, bx + 1), range(1, by + 1), PADS, PADS):
                args = bx, by, width, height, s, fpad
                with self.subTest(tile=args):
                    original, old = materialize(schedules[0], *args)
                    candidate, new = materialize(schedules[1], *args)
                    self.assertEqual(original, candidate)
                    verify(candidate, *args)
                    cases += 1
            self.assertEqual(cases, 4096)
            # Last case is the full tile with the largest pads.
            self.assertEqual(old, [4, 2, 2, 2, 2, 2, 2, 2])
            self.assertEqual(new, [3, 3, 2, 2, 2, 2, 2, 2])
            print(f"{bx}x{by}: {cases} tiles, full-tile faces x/y "
                  f"{(bx+1)*by}/{bx*(by+1)}, nonempty warp segments {old} -> {new}")

    def test_reject_damaged_mapping(self):
        args = 8, 32, 7, 31, 1, 0
        tasks = list(schedule(8, 32, True))
        with self.assertRaisesRegex(AssertionError, "duplicate"):
            materialize(tasks + [tasks[0]], *args)
        tables, _ = materialize(tasks[1:], *args)
        with self.assertRaisesRegex(AssertionError, "missing"):
            verify(tables, *args)
        tables, _ = materialize(tasks, *args)
        tables[0][0] = (0, 1)
        with self.assertRaisesRegex(AssertionError, "stencil"):
            verify(tables, *args)


if __name__ == "__main__":
    unittest.main()
