"""Audit the two archived configurations and paired, unprofiled solver logs."""
import argparse
import math
from pathlib import Path
import random
import re
import statistics as st

from check_local_balance import paired
from run_a11_review import check_dispatch, read
from run_fixed_round import CASE, GRIDS, REPEATS, STOP, WARMUP, load, save
from run_same_gpu import SEED, prepare


def timings(folder, grid, group, samples_only=False):
    logs = folder / "logs"
    order = list(group)
    indices = range(-WARMUP, REPEATS)
    rows = read(folder / "samples.csv")
    names = {f"{tag}_{i}.log" for tag in order for i in indices}
    if len(rows) != len(names):
        raise ValueError(f"{grid}: missing or extra samples")
    if not samples_only:
        if {p.name for p in logs.glob("*.log")} != names | {f"{tag}.log" for tag in order}:
            raise ValueError(f"{grid}: missing or extra logs")
        for tag, env in group.items():
            check_dispatch((logs / f"{tag}.log").read_text(), env)
    headers = {"backend": "cuda", "method": "weno3", "problem": CASE, "boundary": "periodic",
               "cfl": "0.4", "final_time": str(STOP), "final time": str(STOP), "output": "none",
               "grid": grid.replace("x", " x "), "time steps": str(GRIDS[grid]),
               "cuda 2D weno3 solver": "passed"}
    rng = random.Random(SEED)
    times = {tag: [] for tag in order}
    rows = iter(rows)
    for i in indices:
        rng.shuffle(order)
        for pos, tag in enumerate(order):
            row = next(rows)
            if (row["grid"], row["arm"], int(row["sample"]), int(row["position"]),
                    row["warmup"], int(row["steps"])) != (grid, tag, i, pos, str(i < 0), GRIDS[grid]):
                raise ValueError(f"Unexpected sample: {row}")
            if samples_only:
                ms = float(row["solver_ms"])
                if not 0 < ms <= float(row["process_ms"]) < math.inf:
                    raise ValueError(f"{grid}: invalid solver time")
            else:
                path = logs / f"{tag}_{i}.log"
                text = path.read_text()
                for key, expected in headers.items():
                    if re.findall(r"^" + re.escape(key) + r" +: (.+)$", text, re.M) != [expected]:
                        raise ValueError(f"{path}: unexpected {key}")
                timer = re.findall(r"^CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)$", text, re.M)
                if len(timer) != 1 or int(timer[0][1]) != GRIDS[grid]:
                    raise ValueError(f"{path}: missing, duplicate or invalid solver timing")
                ms = 1000 * float(timer[0][0])
                if (not 0 < ms <= float(row["process_ms"]) < math.inf or
                        not math.isclose(ms, float(row["solver_ms"]), rel_tol=1e-12)):
                    raise ValueError(f"{path}: timer mismatch")
            if i >= 0:
                times[tag].append(ms)
    return times["old"], times["new"]


def audit(root, samples_only=False):
    plan = load(root / "plan.json")
    groups, candidates = prepare()
    if (plan["plans"] != groups or any(list(g) != ["old", "new"] for g in plan["plans"].values())
            or (plan["seed"], plan["warmup"], plan["repeats"]) != (18007, 5, 10)
            or (SEED, WARMUP, REPEATS) != (18007, 5, 10)
            or plan["case"] != CASE or plan["final_time"] != STOP
            or "A100" not in plan["device"]["gpu_name"] or plan["device"]["compute_capability"] != "8.0"
            or not re.fullmatch("[a-f0-9]{64}", plan["current_sha256"])):
        raise ValueError("Plan does not match the archived A100 comparison")
    summary = []
    for grid in GRIDS:
        old, new = timings(root / grid, grid, groups[grid], samples_only)
        stats = paired(old, new)
        summary.append(dict(grid=grid, old_arm=candidates["old"]["grids"][grid]["arm"],
                            new_arm=candidates["new"]["grids"][grid]["arm"], n=len(old),
                            old_mean_ms=st.mean(old), new_mean_ms=st.mean(new),
                            old_median_ms=st.median(old), new_median_ms=st.median(new),
                            old_std_ms=st.stdev(old), new_std_ms=st.stdev(new),
                            saving_pct=100*(1-st.mean(new)/st.mean(old)),
                            **{k: stats[k] for k in ("speedup", "wins", "gain_ms", "low_ms", "high_ms")}))
    save(root / "summary.csv", summary)
    for r in summary:
        print(("{grid} {old_arm} -> {new_arm}: {old_mean_ms:.3f} -> {new_mean_ms:.3f} ms, "
               "{speedup:.4f}x, saving {saving_pct:+.3f}%, {wins}/{n} wins, "
               "paired saving 95% CI [{low_ms:.3f}, {high_ms:.3f}] ms").format(**r))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples-only", action="store_true",
                        help="Recompute published CSV statistics without checking raw logs")
    args = parser.parse_args()
    if args.samples_only:
        print("Using CSV samples only. Raw logs are not checked.")
    audit(args.out, args.samples_only)
