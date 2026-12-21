"""Check CUDA variants on a tail block, then time interleaved runs on this device."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("weno2", "weno3", "ader3")
TIMING = re.compile(r"CUDA_SOLVER_TIME seconds=([\d.eE+-]+) steps=(\d+)")
FIELDS = ("rho", "u", "v", "p", "energy")
TILE_TOL = 32 * sys.float_info.epsilon


def run(exe, method, launch, block, fused, nx, ny, problem, final_time, output, *, tile="off"):
    smooth = problem == "gaussian_advection_2d"
    cfl = (0.25 if smooth else 0.14) if method == "ader3" else (0.4 if smooth else 0.2)
    env = {**os.environ, "FP_PHASE_PROFILE": "0", "FP_CUDA_TIMING": "1",
           "FP_WENO3_LAUNCH": launch, "FP_CUDA_BLOCK_CFL": str(block), "FP_WENO_FUSE_RK": str(fused),
           "FP_WENO3_TILE": tile}
    cmd = [str(exe), "--backend=cuda", f"--method={method}", f"--nx={nx}", f"--ny={ny}",
           f"--problem={problem}", f"--final_time={final_time}", f"--cfl={cfl}",
           "--boundary=" + ("periodic" if smooth else "outflow"), f"--output={output}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    match = TIMING.search(proc.stderr)
    if proc.returncode or not match:
        raise RuntimeError(f"{cmd}\n{proc.stdout}\n{proc.stderr}")
    seconds, steps = float(match[1]), int(match[2])
    if not math.isfinite(seconds) or seconds <= 0 or steps < 1:
        raise RuntimeError(f"Bad timing or step count: {match[0]}")
    return seconds, steps


def modes(method, compare_fusion, compare_tiling, *, timing=False):
    if compare_tiling and timing:
        return [("stream", 0, 0, tile) for tile in ("off", "state", "faces")]
    launches = ("baseline", "stream", "graph") if method == "weno3" else ("baseline",)
    fusion = (0, 1) if (compare_fusion or compare_tiling) and method in ("weno2", "weno3") else (0,)
    blocks = (0,) if timing and compare_fusion else (0, 1)
    tiles = ("off", "state", "faces") if compare_tiling else ("off",)
    return list(itertools.product(launches, blocks, fusion, tiles))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tiled_field_errors(field, reference):
    with field.open() as f:
        cells = list(csv.DictReader(f))
    if len(cells) != len(reference):
        raise RuntimeError(f"Cell count differs: {field.name}")
    max_abs = max_scaled = 0.0
    for cell, original in zip(cells, reference):
        if any(cell[k] != original[k] for k in original if k not in FIELDS):
            raise RuntimeError(f"Mesh columns differ: {field.name}")
        if min(float(cell["rho"]), float(cell["p"])) <= 0:
            raise RuntimeError(f"Nonpositive density or pressure: {field.name}")
        for k in FIELDS:
            value, expected = float(cell[k]), float(original[k])
            error = abs(value - expected)
            scaled = error / max(1.0, abs(expected))
            if not math.isfinite(value) or scaled > TILE_TOL:
                raise RuntimeError(f"{field.name}: {k}={value}, reference={expected}, scaled error={scaled}")
            max_abs = max(max_abs, error)
            max_scaled = max(max_scaled, scaled)
    return max_abs, max_scaled


def check_fields(exe, methods, out, compare_fusion, compare_tiling):
    rows = []
    problems = ["gaussian_advection_2d", "quadrant_riemann_2d"]
    if compare_fusion or compare_tiling:
        problems.append("shock_bubble_2d")
    with tempfile.TemporaryDirectory() as tmp:
        for method, problem in itertools.product(methods, problems):
            for launch, block, fused, tile in modes(method, compare_fusion, compare_tiling):
                field = Path(tmp) / f"{method}-{problem}-{launch}-{block}-{fused}-{tile}.csv"
                _, steps = run(exe, method, launch, block, fused, 33, 31, problem, 0.063, field, tile=tile)
                if (launch, block, fused, tile) == ("baseline", 0, 0, "off"):
                    with field.open() as f:
                        cells = list(csv.DictReader(f))
                    if len(cells) != 33*31 or steps < 3 or any(
                        min(float(c["rho"]), float(c["p"])) <= 0 or
                        not all(math.isfinite(float(c[k])) for k in FIELDS)
                        for c in cells
                    ):
                        raise RuntimeError(f"Invalid baseline: {method} {problem}")
                    reference = (steps, hashlib.sha256(field.read_bytes()).hexdigest())
                digest = hashlib.sha256(field.read_bytes()).hexdigest()
                exact = digest == reference[1]
                if steps != reference[0] or (tile == "off" and not exact):
                    raise RuntimeError(f"Exported field/steps differ: {method} {problem} {launch} block={block} fused={fused} tile={tile}")
                max_abs, max_scaled = (0.0, 0.0) if exact else tiled_field_errors(field, cells)
                rows.append(dict(method=method, problem=problem, launch=launch, block_cfl=block,
                                 fused_rk=fused, tile=tile, steps=steps, sha256=digest, exact=int(exact),
                                 max_abs=max_abs, max_scaled=max_scaled))
    write_csv(out / "field_checks.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", default="build")
    p.add_argument("--methods", choices=METHODS, nargs="+")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--compare-fusion", action="store_true",
                   help="compare split and fused WENO stages with baseline CFL; field checks cover both CFL modes")
    comparison.add_argument("--compare-tiling", action="store_true",
                   help="time WENO-3 off/state/faces on one stream with split RK; check all CUDA switches")
    p.add_argument("--sizes", type=int, nargs="+", default=[64, 128])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--final-time", type=float, default=0.05)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.compare_tiling and args.methods and args.methods != ["weno3"]:
        p.error("tiling is implemented for 2D WENO-3; use --methods weno3 or omit --methods")
    methods = args.methods or (("weno3",) if args.compare_tiling else METHODS)
    if args.warmup < 0 or args.repeats < 1 or min(args.sizes) < 4 or not 0 < args.final_time < math.inf:
        p.error("requires warmup >= 0, repeats >= 1, sizes >= 4, and a positive finite final time")
    exe = ROOT / args.build_dir / "final_project"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or ROOT / "results/cuda_variants" / stamp
    out.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    (out / "environment.json").write_text(json.dumps(dict(gpus=gpu, platform=platform.platform(),
        visible=os.getenv("CUDA_VISIBLE_DEVICES"), binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        final_time=args.final_time, warmup=args.warmup, repeats=args.repeats, statistic="mean", compare_fusion=args.compare_fusion,
        compare_tiling=args.compare_tiling, random_seed=17), indent=2))
    print(f"Checking fields; output: {out}", flush=True)
    check_fields(exe, methods, out, args.compare_fusion, args.compare_tiling)
    samples, summary = [], []
    rng = random.Random(17)
    for method, n in itertools.product(methods, args.sizes):
        order = modes(method, args.compare_fusion, args.compare_tiling, timing=True)
        baseline_mode = order[0]
        durations = {mode: [] for mode in order}
        expected_steps = None
        for repeat in range(1-args.warmup, args.repeats+1):
            rng.shuffle(order)
            for launch, block, fused, tile in order:
                sec, steps = run(exe, method, launch, block, fused, n, n, "gaussian_advection_2d",
                                 args.final_time, "none", tile=tile)
                if expected_steps is not None and steps != expected_steps:
                    raise RuntimeError(f"Timed variants have different step counts: {method} {n}")
                expected_steps = steps
                if repeat>0:
                    durations[(launch, block, fused, tile)].append(sec)
                    samples.append(dict(method=method, n=n, launch=launch, block_cfl=block,
                                        fused_rk=fused, tile=tile, repeat=repeat, seconds=sec, steps=steps))
        reference = statistics.mean(durations[baseline_mode])
        for (launch, block, fused, tile), values in durations.items():
            mean = statistics.mean(values)
            split = statistics.mean(durations[(launch, block, 0, tile)])
            untiled = statistics.mean(durations[(launch, block, fused, "off")])
            summary.append(dict(method=method, n=n, launch=launch, block_cfl=block, fused_rk=fused, tile=tile,
                                mean_s=mean, median_s=statistics.median(values), min_s=min(values), max_s=max(values),
                                speedup_vs_baseline=reference/mean, speedup_vs_same_launch_unfused=split/mean,
                                speedup_vs_untiled=untiled/mean))
        write_csv(out / "samples.csv", samples)
        write_csv(out / "summary.csv", summary)
        print(f"Completed {method}, {n} x {n}", flush=True)

if __name__ == "__main__":
    main()
