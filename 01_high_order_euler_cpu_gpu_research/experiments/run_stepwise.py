"""Run one paired CUDA comparison on three grids. Preview unless --run is given."""
import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

SIZES = ("256x256", "600x600", "1024x1024")
FIRST = "FP_OPT_WENO_FACE_REUSE"


def seed(size):
    from eng_plans import B1, ENGINE
    # OPT-01 A100 atomic_ext/comparison.csv, ranked by solver_s, not chain_ms.
    env = B1 | ENGINE | {"FP_CUDA_CFL_ATOMIC": "max"}
    if size == "1024x1024":
        return env | {"FP_CUDA_CFL_THREADS": "512", "FP_CUDA_CFL_BLOCKS": "216"}
    return env | {"FP_CUDA_CFL_MODE": "shuffle_atomic"}


def pair(current, key, value):
    from eng_plans import ALLOWED_KEYS, B1
    if key not in ALLOWED_KEYS or key == "FP_OPT_ENGINE" or not value:
        raise ValueError("Expected one solver setting, e.g. FP_OPT_WENO_FACE_REUSE=1")
    if current.get(key) == value:
        raise ValueError(f"No change for {key}={value}")
    return {
        "B1": dict(parent=None, env=B1, optimization="Numerical reference only",
                   build="main", validation_only=True),
        "Current": dict(parent="B1", env=current, optimization="Incumbent", build="main",
                        timing_parent="Current"),
        "Trial": dict(parent="B1", timing_parent="Current", env=current | {key: value}, build="main",
                      optimization=f"{key}={value}"),
    }


def select(rows, plan):
    times = {r["experiment_id"]: r["solver_time_ms"] for r in rows if r["correctness_pass"]}
    if set(times) != {"Current", "Trial"} or len(rows) != 2:
        raise ValueError("Both arms must pass verification and finish timing")
    winner = "Trial" if times["Trial"] < times["Current"] else "Current"
    return dict(mean_ms=times, speedup=times["Current"]/times["Trial"],
                winner=winner, env=plan[winner]["env"])


def main():
    if "--historical-generic" not in sys.argv[1:]:
        from run_fixed_step import main as fixed_main
        return fixed_main()
    import run_ablation as bench
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical-generic", action="store_true",
                   help="Reproduce the older runtime-configurable path explicitly")
    p.add_argument("--previous", type=Path, help="Completed round directory")
    p.add_argument("--change", help="One FP_KEY=value to test in all three pairs")
    p.add_argument("--run", action="store_true", help="Execute this round and stop")
    p.add_argument("--output", type=Path)
    p.add_argument("--build-dir", type=Path, default=bench.ROOT/"build-engineering")
    p.add_argument("--fma-control-dir", type=Path, default=bench.ROOT/"build-eng-strict")
    opt = p.parse_args()
    if opt.previous and not opt.change:
        p.error("--previous requires an explicit --change")
    prev = json.loads((opt.previous/"winners.json").read_text(encoding="utf-8")) if opt.previous else None
    if prev and any("FP_WENO3_FAST_ARITH" in g["env"] for g in prev["grids"].values()):
        p.error("A dedicated parent cannot be replayed by the historical generic runner")
    key, _, value = (opt.change or FIRST+"=1").partition("=")
    plans = {}
    for size in SIZES:
        current = prev["grids"][size]["env"] if prev else seed(size)
        if key == FIRST and key not in current:
            current = current | {FIRST: "0"}
        plans[size] = pair(current, key, value)
    spec = dict(previous=opt.previous.resolve() if opt.previous else None, change={key:value},
                case=bench.CASES[0], final_time=0.0125, warmup=bench.WARMUP, repeats=bench.REPEATS,
                statistic=bench.STATISTIC, plans=plans)
    if not opt.run:
        print(json.dumps(spec, indent=2, default=str))
        return
    device = bench.gpu_info(opt.build_dir)
    if prev and prev["device"] != device:
        p.error("Device or CUDA environment changed since the previous round")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (opt.output or bench.ROOT/"results/stepwise"/stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Output", out, flush=True)
    bench.put(out/"round.json", spec)
    grids = {}
    for size, plan in plans.items():
        args = bench.params(bench.parser().parse_args([
            "--suite", "single", "--events", "--sizes", size, "--cases", spec["case"],
            "--final-time", str(spec["final_time"]), "--warmup", str(spec["warmup"]),
            "--repeats", str(spec["repeats"]), "--build-dir", str(opt.build_dir),
            "--fma-control-dir", str(opt.fma_control_dir), "--output", str(out/size)]))
        rows = bench.execute(args, plan, out/size, device)
        grids[size] = select(rows, plan)
        print(size, grids[size]["mean_ms"], "ms", grids[size]["winner"], flush=True)
    # Incomplete rounds never supply a parent for the next experiment.
    bench.put(out/"winners.json", dict(device=device, grids=grids))


if __name__ == "__main__":
    main()
