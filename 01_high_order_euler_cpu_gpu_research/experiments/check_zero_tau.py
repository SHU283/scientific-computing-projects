"""Audit zero-tau timings against solver logs, including the full diagnostic repeat."""
import argparse
import itertools
import math
from pathlib import Path
import random
import re
import statistics as st

from run_a11_review import CASES, GRIDS, REPEATS, WARMUP, SIZES, load, read, save

ARMS = ("B", "Z", "R1C1", "Z4")
PAIRS = (("B","Z"), ("R1C1","Z4"), ("B","Z4"))


def verify_correctness(root):
    exact = {}
    for filename, cases in (("correctness.csv", CASES[:1]), ("tail.csv", CASES)):
        checks = read(root/filename)
        keys = set(itertools.product(SIZES, ARMS, cases, ("strict", "release")))
        for r in checks:
            key = r["grid"], r["arm"]
            keys.remove((*key, r["case"], r["build"]))
            if r["correctness_pass"] != "True" or r["finite"] != "True":
                raise ValueError(f"Numerical failure: {r}")
            bitwise = r["bitwise_trace"] == r["bitwise_state"] == "True"
            if (r["build"] == "strict" or r["arm"] == "B") and not bitwise:
                raise ValueError(f"Changed control: {r}")
            exact[key] = exact.get(key, True) and bitwise
        if keys:
            raise ValueError(f"Missing cases: {keys}")
    for grid, arm, tool in itertools.product(SIZES, ("Z","Z4"), ("memcheck","racecheck","synccheck")):
        log = (root/"sanitizer"/f"{grid}-{arm}-{tool}.log").read_text()
        if "ERROR SUMMARY: 0 errors" not in log and "RACECHECK SUMMARY: 0 hazards" not in log:
            raise ValueError(f"Sanitizer failed: {grid}/{arm}/{tool}")
    return exact


def samples(folder, grid, seed, exact):
    order = list(ARMS)
    rng = random.Random(seed)
    times = {a: [] for a in ARMS}
    rows = iter(read(folder/grid/"samples.csv"))
    for index in range(-WARMUP, REPEATS):
        rng.shuffle(order)
        for pos, arm in enumerate(order):
            r = next(rows)
            if (r["grid"], r["arm"], int(r["sample"]), int(r["position"]), r["warmup"]) != (
                    grid, arm, index, pos, str(index < 0)):
                raise ValueError(f"Unexpected trial: {r}")
            log = (folder/grid/"logs"/f"{arm}_{index}.log").read_text()
            [(seconds, steps)] = re.findall(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)", log)
            ms = float(seconds)*1000
            if not (int(steps) == int(r["steps"]) == GRIDS[grid] and 0 < ms <= float(r["process_ms"])
                    and math.isclose(ms, float(r["solver_ms"]), rel_tol=1e-12)):
                raise ValueError(f"Timer/step mismatch: {r}")
            if index >= 0:
                times[arm].append(ms)
    if next(rows, None) is not None:
        raise ValueError("Extra samples")
    summary = [r for r in read(folder/"summary.csv") if r["grid"] == grid]
    if [r["arm"] for r in summary] != list(ARMS):
        raise ValueError("Invalid summary arms")
    for r in summary:
        arm = r["arm"]
        if r["eligible"] != str(exact[grid, arm]) or not math.isclose(
                st.mean(times[arm]), float(r["mean_ms"]), rel_tol=1e-12):
            raise ValueError(f"Summary mismatch: {r}")
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    root = p.parse_args().review
    plan = load(root/"plan.json")
    if not plan["zero_tau"] or (plan["warmup"], plan["repeats"]) != (5, 10):
        raise ValueError("Unexpected plan")
    exact = verify_correctness(root)
    result = []
    for grid in SIZES:
        arms = plan["plans"][grid]
        for a, b in PAIRS[:2]:
            if arms[b] != arms[a] | {"FP_WENO3_A11_ZERO_TAU":"1"}:
                raise ValueError(f"Confounded comparison: {grid}/{a}/{b}")
        series = {s: samples(root/s, grid, plan[k], exact) for s, k in
                  (("screen", "seed"), ("repeat", "confirmation_seed"))}
        series["both"] = {a: series["screen"][a]+series["repeat"][a] for a in ARMS}
        for stage, values in series.items():
            for a, b in PAIRS:
                x, y = values[a], values[b]
                gain = [i-j for i, j in zip(x,y)]
                n = len(gain)
                margin = {10:2.262157, 20:2.093024}[n]*st.stdev(gain)/math.sqrt(n)
                result.append(dict(grid=grid, stage=stage, parent=a, arm=b, n=n,
                                   parent_ms=st.mean(x), mean_ms=st.mean(y), std_ms=st.stdev(y),
                                   speedup=st.mean(x)/st.mean(y), saving_pct=100*st.mean(gain)/st.mean(x),
                                   wins=sum(v>0 for v in gain), gain_ms=st.mean(gain),
                                   low_ms=st.mean(gain)-margin, high_ms=st.mean(gain)+margin,
                                   bitwise_vs_B=exact[grid,b]))
    save(root/"comparison.csv", result)
    print("Verified 360 solver logs, both builds, tail cases and 18 sanitizer logs.")


if __name__ == "__main__":
    main()
