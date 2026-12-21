#!/usr/bin/env python3
"""Validate and benchmark fixed launches and the fastest isolated CFL candidates."""
import argparse
import csv
import hashlib
import math
import random
import re
import statistics

from cfl_opt01 import CASES, MODES, ROOT, environment, gpu_snapshot, physical, read_trace, run, save

ALL_MODES = MODES + ("stride_thread_atomic", "stride_warp_atomic")
GRIDS = (256, 600, 1024)


def variants():
    for mode in ALL_MODES:
        for op in (("none",) if mode.endswith("two_stage") else ("cas", "max")):
            yield mode, op


def pick_launches(out, n):
    sm = int(re.search(r"sm=(\d+)", (out / f"sweep_{n*n}.log").read_text())[1])
    with (out / "sweep_summary.csv").open() as f:
        sweep = [r for r in csv.DictReader(f) if int(r["count"]) == n*n]
    configs = []
    for mode, op in variants():
        group = [r for r in sweep if r["mode"] == mode and r["strategy"] == op]
        full = (n*n + 255) // 256
        blocks = min(full, 4 * sm) if mode.startswith("stride_") else full
        fixed = next(r for r in group if int(r["threads"]) == 256 and int(r["blocks"]) == blocks)
        best = min(group, key=lambda r: float(r["chain_ms_median"]))
        for r in ([fixed] if fixed == best else [fixed, best]):
            if int(r["samples"]) != 5:
                raise ValueError("Expected five independent batches per launch")
            configs.append(dict(n=n, mode=mode, strategy=op, threads=int(r["threads"]),
                                blocks=int(r["blocks"]), fixed=int(r == fixed), tuned=int(r == best),
                                chain_ms=float(r["chain_ms_median"]),
                                chain_min_ms=float(r["chain_ms_min"]), chain_max_ms=float(r["chain_ms_max"])))
    return configs


def launch_env(c):
    env = environment(c["mode"], c["threads"], c["blocks"])
    if c["strategy"] != "none":
        env["FP_CUDA_CFL_ATOMIC"] = c["strategy"]
    return env


def tag(c):
    return "{n}_{mode}_{strategy}_{threads}_{blocks}".format(**c)


def validate(exe, out, configs):
    rows = []
    for n in GRIDS:
        for case in CASES:
            ref_trace = ref_state = None
            stop = 0.0125 if case == CASES[0] else 0.0005
            for c in configs:
                if c["n"] != n or (case != CASES[0] and not c["fixed"]):
                    continue
                name = case + "_" + tag(c)
                trace, state = out / (name + ".csv"), out / "candidate.bin"
                env = launch_env(c)
                env.update(FP_CUDA_CFL_TRACE=str(trace), FP_CUDA_CFL_STATE=str(state))
                _, steps, _ = run(exe, out, name, case, n, n, stop, env)
                raw, history = state.read_bytes(), read_trace(trace)
                if len(raw) != n*n*32 or not history or len(history) != steps or float(history[-1]["time"]) != stop:
                    raise ValueError("Incomplete output: " + name)
                if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0
                       for r in history for k in ("mx", "my", "dt", "time")):
                    raise ValueError("Nonphysical trace: " + name)
                if ref_state is None:
                    if (c["mode"], c["strategy"], c["fixed"]) != ("atomic", "cas", 1):
                        raise ValueError("Expected V0 CAS reference first")
                    ref_state, ref_trace = raw, history
                    rho, pressure = physical(raw)
                if raw != ref_state or history != ref_trace:
                    raise ValueError("State or per-step CFL mismatch: " + name)
                rows.append(dict(**c, case=case, steps=steps, final_time=stop,
                                 min_rho=rho, min_pressure=pressure, bitwise=True,
                                 state_sha256=hashlib.sha256(raw).hexdigest()))
                state.unlink()
                save(out / "correctness.csv", rows)
            print("Verified", n, case, flush=True)
    return {tag(r): r["steps"] for r in rows if r["case"] == CASES[0]}


def measure(exe, out, configs, expected):
    rng = random.Random(1701)
    rows = []
    for n in GRIDS:
        order = [c for c in configs if c["n"] == n]
        for sample in range(-2, 5):
            rng.shuffle(order)
            for c in order:
                name = tag(c)
                telemetry = gpu_snapshot()
                seconds, steps, wall = run(exe, out, name + "_" + str(sample), CASES[0],
                                           n, n, 0.0125, launch_env(c))
                if steps != expected[name] or not 0 < seconds <= wall:
                    raise ValueError("Inconsistent workload or timer: " + name)
                if sample >= 0:
                    rows.append(dict(**c, sample=sample, solver_s=seconds, steps=steps,
                                     process_s=wall, **telemetry))
                    save(out / "samples.csv", rows)
            print("Solver", n, "round", sample, flush=True)
    return rows


def summarize(out, configs, rows):
    summary = []
    for c in configs:
        group = [r for r in rows if tag(r) == tag(c)]
        if sorted(int(r["sample"]) for r in group) != list(range(5)):
            raise ValueError("Missing or repeated sample for " + tag(c))
        values = [float(r["solver_s"]) for r in group]
        summary.append(dict(**c, steps=group[0]["steps"], solver_s=statistics.median(values),
                            solver_min_s=min(values), solver_max_s=max(values)))
    for row in summary:
        ref = next(r for r in summary if r["n"] == row["n"] and r["fixed"]
                   and r["mode"] == "atomic" and r["strategy"] == "cas")
        row["chain_speedup"] = ref["chain_ms"] / row["chain_ms"]
        row["solver_speedup"] = ref["solver_s"] / row["solver_s"]
    save(out / "comparison.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--output", default="results/opt01_a100/atomic_ext")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    exe, out = ROOT / args.build_dir / "final_project", ROOT / args.output
    configs = [c for n in GRIDS for c in pick_launches(out, n)]
    if args.summarize_only:
        with (out / "runtime/samples.csv").open() as f:
            rows = list(csv.DictReader(f))
    else:
        for folder in ("check", "runtime"):
            (out / folder).mkdir(exist_ok=False)
        save(out / "launches.csv", configs)
        expected = validate(exe, out / "check", configs)
        rows = measure(exe, out / "runtime", configs, expected)
    summarize(out, configs, rows)


if __name__ == "__main__":
    main()
