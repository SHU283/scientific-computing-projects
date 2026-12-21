#!/usr/bin/env python3
"""Single-thread WENO-3 reference for the A100 comparison, one run at a time."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from cfl_opt01 import ROOT, save


def measure(exe, out, n, sample, env):
    label = "warmup" if sample < 0 else "sample"
    index = sample + 3 if sample < 0 else sample + 1
    name = f"{n}x{n}_{label}_{index}"
    cmd = [str(exe), "--backend=serial", "--method=weno3", "--problem=gaussian_advection_2d",
           f"--nx={n}", f"--ny={n}", "--boundary=periodic", "--cfl=0.4",
           "--final_time=0.0125", "--output=none"]
    print("Starting", name, flush=True)
    start = time.perf_counter()
    run = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
    wall = time.perf_counter() - start
    log = run.stdout + run.stderr
    (out / f"{name}.log").write_text(log)
    run.check_returncode()
    phase = next(line for line in log.splitlines() if line.startswith("PHASE_PROFILE "))
    fields = dict(item.split("=", 1) for item in phase.split()[1:])
    norms = dict(re.findall(r"2D density error (L1|L2|Linf)\s*:\s*(\S+)", log))
    final = float(re.search(r"final time\s*:\s*(\S+)", log)[1])
    steps = int(re.search(r"time steps\s*:\s*(\d+)", log)[1])
    if (fields["backend"] != "serial" or fields["method"] != "weno3"
            or int(fields["nx"]) != n or int(fields["ny"]) != n or final != 0.0125
            or steps != int(fields["steps"]) or steps <= 0 or len(norms) != 3
            or not all(math.isfinite(float(v)) for v in norms.values())
            or not 0 < float(fields["total_s"]) <= wall):
        raise ValueError(f"Unexpected solver output in {name}")
    print(name, fields["total_s"], "seconds", steps, "steps", flush=True)
    return dict(nx=n, ny=n, kind=label, run=index, steps=steps, final_time=final,
                solver_s=float(fields["total_s"]), process_s=wall, cfl_s=float(fields["cfl_s"]),
                **norms)


def summarize(rows):
    summary = []
    for n, repeats in ((256, 5), (600, 5), (1024, 2)):
        runs = [r for r in rows if int(r["nx"]) == int(r["ny"]) == n]
        group = [r for r in runs if r["kind"] == "sample"]
        if (len(runs) != repeats + 2 or [int(r["run"]) for r in group] != list(range(1, repeats + 1))
                or [int(r["run"]) for r in runs if r["kind"] == "warmup"] != [1, 2]):
            raise ValueError(f"Incomplete sample set for {n}")
        if len({(r["steps"], r["L1"], r["L2"], r["Linf"]) for r in runs}) != 1:
            raise ValueError(f"Nonreproducible diagnostics for {n}")
        statistic = "mean" if repeats == 2 else "median"
        aggregate = statistics.fmean if repeats == 2 else statistics.median
        record = dict(nx=n, ny=n, steps=group[0]["steps"], warmup=2, repeats=repeats,
                      statistic=statistic)
        for key in ("solver_s", "process_s", "cfl_s"):
            values = [float(r[key]) for r in group]
            record.update({key: aggregate(values), key + "_min": min(values),
                           key + "_max": max(values)})
        summary.append(record)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build-a100")
    parser.add_argument("--output", default="results/opt01_a100/cpu_serial")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Rebuild the summary from completed samples without running the solver")
    args = parser.parse_args()
    out = ROOT / args.output
    if args.summarize_only:
        with (out / "samples.csv").open(newline="") as stream:
            save(out / "summary.csv", summarize(list(csv.DictReader(stream))))
        return
    out.mkdir(parents=True, exist_ok=False)
    exe = ROOT / args.build_dir / "final_project"
    env = {k: v for k, v in os.environ.items() if not k.startswith("FP_")}
    env.update(OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE", FP_PHASE_PROFILE="1")
    rows = []
    for n, repeats in ((256, 5), (600, 5), (1024, 2)):
        for sample in range(-2, repeats):
            rows.append(measure(exe, out, n, sample, env))
            save(out / "samples.csv", rows)
    save(out / "summary.csv", summarize(rows))
    print("Completed all CPU reference runs", flush=True)


if __name__ == "__main__":
    main()
