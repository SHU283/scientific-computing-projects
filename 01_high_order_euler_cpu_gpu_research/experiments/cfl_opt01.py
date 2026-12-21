#!/usr/bin/env python3
"""OPT-01 solver validation and interleaved, reproducible performance samples.

Use the separate cfl_reduction_test executable for the full thread/grid sweep.
This script uses only Python's standard library; never relaxes bit equality.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import random
import re
import statistics
import struct
import subprocess
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("atomic", "cub_atomic", "shuffle_atomic", "shuffle_two_stage",
         "stride_two_stage", "stride_atomic", "cub_two_stage")
CASES = ("gaussian_advection_2d", "quadrant_riemann_2d", "shock_bubble_2d")


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def environment(mode, threads=256, blocks=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FP_")}
    env.update(FP_WENO3_TILE="faces", FP_WENO_FUSE_RK="0", FP_WENO3_LAUNCH="stream",
               FP_CUDA_CFL_MODE=mode, FP_CUDA_CFL_THREADS=str(threads), FP_CUDA_TIMING="1")
    if blocks is not None and mode.startswith("stride_"):
        env["FP_CUDA_CFL_BLOCKS"] = str(blocks)
    return env


def run(exe, out, name, case, nx, ny, final_time, env, csv_path="none"):
    command = [str(exe), "--backend=cuda", "--method=weno3", f"--problem={case}",
               f"--nx={nx}", f"--ny={ny}", f"--final_time={final_time}",
               "--boundary=" + ("periodic" if case == CASES[0] else "outflow"),
               "--cfl=" + ("0.4" if case == CASES[0] else "0.2"), f"--output={csv_path}"]
    start = time.perf_counter()
    process = subprocess.run(command, env=env, cwd=ROOT, text=True, capture_output=True)
    wall = time.perf_counter() - start
    text = process.stdout + process.stderr
    (out / (name + ".log")).write_text(text)
    if process.returncode:
        raise RuntimeError(text)
    match = re.search(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)", text)
    if not match:
        raise RuntimeError("No CUDA solver timing (CPU-only builds are not accepted)")
    return float(match[1]), int(match[2]), wall


def read_trace(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def gpu_snapshot():
    command = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    keys = ("temperature_c", "sm_clock_mhz", "memory_clock_mhz", "power_w")
    try:
        p = subprocess.run([command, "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=10)
        values = p.stdout.strip().splitlines()[0].split(",") if p.returncode == 0 else []
        return dict(zip(keys, (v.strip() for v in values))) if len(values) == 4 else dict.fromkeys(keys, "unavailable")
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return dict.fromkeys(keys, "unavailable")


def physical(raw):
    min_rho = min_p = math.inf
    for rho, mx, my, energy in struct.iter_unpack("=dddd", raw):
        if not all(map(math.isfinite, (rho, mx, my, energy))) or rho <= 0:
            raise AssertionError("Nonfinite or nonphysical conserved state")
        u, v = mx / rho, my / rho
        p = 0.4 * (energy - 0.5 * rho * (u*u + v*v))
        if not all(map(math.isfinite, (u, v, p))) or p <= 0:
            raise AssertionError("Nonfinite or nonpositive raw pressure")
        min_rho, min_p = min(min_rho, rho), min(min_p, p)
    return min_rho, min_p


def verify(args, exe, out):
    rows = []
    for size in args.sizes:
        nx, ny = map(int, size.split("x"))
        for case in CASES:
            ref_raw = ref_trace = None
            variants = [(m, 256) for m in MODES]
            if nx * ny <= 1023:
                variants += [(m, t) for t in (128, 512) for m in MODES]
            for mode, threads in variants:
                name = f"{case}_{size}_{mode}_{threads}"
                trace, state = out / (name + ".csv"), out / "candidate.bin"
                env = environment(mode, threads, args.blocks)
                env.update(FP_CUDA_CFL_TRACE=str(trace), FP_CUDA_CFL_STATE=str(state))
                _, steps, _ = run(exe, out, name, case, nx, ny, args.final_time, env)
                raw, history = state.read_bytes(), read_trace(trace)
                assert len(raw) == nx * ny * 32 and len(history) == steps and steps > 0
                for row in history:
                    assert all(math.isfinite(float(row[k])) for k in ("mx", "my", "dt", "time"))
                    assert float(row["dt"]) > 0
                assert float(history[-1]["time"]) == args.final_time
                if ref_raw is None:
                    ref_raw, ref_trace = raw, history
                    min_rho, min_p = physical(raw)
                assert raw == ref_raw, f"Conserved state differs bitwise: {name}"
                assert history == ref_trace, f"Mx/My/dt/time differs: {name}"
                rows.append(dict(case=case, nx=nx, ny=ny, mode=mode, threads=threads, steps=steps,
                                 final_time=history[-1]["time"], bitwise_state=True, bitwise_trace=True,
                                 min_rho=min_rho, min_raw_p=min_p, finite=True,
                                 sha256=hashlib.sha256(raw).hexdigest(),
                                 **{f"{v}_{norm}": 0.0 for v in ("rho", "u", "v", "p", "energy")
                                    for norm in ("l1", "l2", "linf")}))
                state.unlink()
                save(out / "correctness.csv", rows)
            print(f"PASS {case} {size}", flush=True)
    # Original source binary vs both retained paths: compare full precision CSV.
    if args.original:
        for case in CASES:
            for mode in MODES[:2]:
                original_csv = out / f"original_{case}_{mode}.csv"
                current_csv = out / f"current_{case}_{mode}.csv"
                env = environment(mode)
                env["FP_CUDA_BLOCK_CFL"] = str(int(mode == "cub_atomic"))
                old = run(Path(args.original).resolve(), out, f"original_{case}_{mode}",
                          case, 33, 31, args.final_time, env, original_csv)
                new = run(exe, out, f"current_{case}_{mode}", case, 33, 31,
                          args.final_time, env, current_csv)
                assert old[1] == new[1] and original_csv.read_bytes() == current_csv.read_bytes()
        (out / "original_comparison.txt").write_text("PASS 3 cases x V0/V1: steps and field CSV bytes identical\n")


def bench(args, exe, out):
    rows = []
    rng = random.Random(1701)
    for size in args.sizes:
        nx, ny = map(int, size.split("x"))
        for sample in range(-args.warmup, args.repeats):
            order = list(MODES)
            rng.shuffle(order)
            for mode in order:
                env = environment(mode, args.threads, args.blocks)
                name = f"{size}_{mode}_{sample}"
                if args.profile:
                    trace = out / (name + ".csv")
                    env.update(FP_CUDA_CFL_TRACE=str(trace), FP_CUDA_CFL_PROFILE="1")
                telemetry = gpu_snapshot()
                seconds, steps, wall = run(exe, out, name, CASES[0], nx, ny, args.final_time, env)
                if sample < 0:
                    continue
                row = dict(nx=nx, ny=ny, mode=mode, threads=args.threads, blocks=args.blocks or "auto",
                           sample=sample, steps=steps, solver_s=seconds, process_s=wall,
                           instrumented=args.profile, **telemetry)
                if args.profile:
                    data = read_trace(trace)
                    for key in ("stage1_ms", "stage2_ms", "chain_ms", "step_ms"):
                        row[key] = statistics.fmean(float(r[key]) for r in data)
                rows.append(row)
                save(out / "samples.csv", rows)
            print(f"completed {size} sample={sample}", flush=True)
    summary = []
    for size in args.sizes:
        nx, ny = map(int, size.split("x"))
        for mode in MODES:
            group = [r for r in rows if r["nx"] == nx and r["ny"] == ny and r["mode"] == mode]
            row = dict(nx=nx, ny=ny, mode=mode, repeats=len(group))
            for key in ("solver_s", "process_s", "stage1_ms", "stage2_ms", "chain_ms", "step_ms"):
                if key in group[0]:
                    values = [r[key] for r in group]
                    row.update({key + "_median": statistics.median(values),
                                key + "_min": min(values), key + "_max": max(values)})
            summary.append(row)
    save(out / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "bench"))
    p.add_argument("--build-dir", default="build-opt01")
    p.add_argument("--output", required=True)
    p.add_argument("--sizes", nargs="+", default=["7x3", "33x31", "256x256", "600x600", "1024x1024", "2048x2048"])
    p.add_argument("--final-time", type=float, default=0.0001)
    p.add_argument("--original")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--threads", type=int, choices=(128, 256, 512), default=256)
    p.add_argument("--blocks", type=int)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.action == "bench" and (args.repeats < 5 or args.warmup < 1):
        p.error("Use at least 5 repeats and at least one warmup")
    out = (ROOT / args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    exe = (ROOT / args.build_dir / "final_project").resolve()
    (verify if args.action == "check" else bench)(args, exe, out)


if __name__ == "__main__":
    main()
