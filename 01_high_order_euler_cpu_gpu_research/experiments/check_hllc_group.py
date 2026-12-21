#!/usr/bin/env python3
"""Audit a downloaded H0..H7 round and print paired contrasts. Never runs CUDA."""
import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

from profile_weno_group import validate_raw

ARMS = tuple(f"H{i}" for i in range(8))
FACTORS = ("FP_OPT_HLLC_PRIMITIVE_REUSE", "FP_OPT_HLLC_RECIPROCAL", "FP_OPT_HLLC_LAZY_BRANCH")
GRIDS = {"256x256": (28, 256), "600x600": (65, 1407), "1024x1024": (111, 216)}
CASE = "gaussian_advection_2d"
METRICS = ("solver_time_ms", "event_step_ms", "spatial_time_ms", "rk_time_ms", "cfl_time_ms")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    x = float(value)
    require(math.isfinite(x), f"nonfinite measurement {value}")
    return x


def match(row, key, expected, label):
    require(math.isclose(number(row[key]), expected, rel_tol=1e-10),
            f"{label} {key}: {row[key]} != {expected}")


def w2(size):
    large = size == "1024x1024"
    env = dict(FP_WENO3_TILE="faces", FP_WENO3_LAUNCH="stream", FP_WENO_FUSE_RK="0",
               FP_CUDA_CFL_MODE="stride_atomic" if large else "shuffle_atomic",
               FP_CUDA_CFL_ATOMIC="max", FP_CUDA_CFL_THREADS="512" if large else "256",
               FP_OPT_ENGINE="1", FP_OPT_WENO_FACE_REUSE="0", FP_OPT_WENO_RECIPROCAL="1")
    if large:
        env["FP_CUDA_CFL_BLOCKS"] = "216"
    return env


def workload(row, size, steps, gpu):
    require(row["grid_size"] == size and int(row["steps"]) == steps and
            row["gpu_name"] == gpu and row["problem"] == CASE and
            row["precision"] == "FP64" and row["block_shape"] == "16x16" and
            number(row["final_time"]) == .0125 and row["correctness_pass"] == "True",
            f"{size} workload or validation mismatch: {row['experiment_id']}")


def checks(folder, size, steps, gpu, strict=False, arms=ARMS):
    data = rows(folder/"correctness.csv")
    by_id = {r["experiment_id"]: r for r in data}
    # Only W0 and W1 lack *both* reciprocal optimizations.
    controls = {"W0","W1"}.intersection(arms)
    expected = {"B1", *(controls if strict else arms)}
    require(set(by_id) == expected and len(data) == len(expected), f"{folder}: incorrect validation set")
    for tag, r in by_id.items():
        workload(r, size, steps, gpu)
        label = f"{folder} {tag}"
        require(r["periodic_conservation"] == r["finite"] == "True" and
                min(number(r["min_rho"]), number(r["min_raw_pressure"])) > 0, label+" state")
        for key in ("rho", "mx", "my", "energy"):
            delta = number(r[key+"_change"])
            start = number(r[key+"_integral"]) - delta
            require(abs(delta) <= 128*sys.float_info.epsilon*steps*max(1., abs(start)), label+" conservation")
        for key, value in r.items():
            if key.endswith(("_l1", "_l2", "_linf")):
                require(number(value) >= 0, label+" "+key)
        if tag == "B1" or strict:
            require(r["bitwise_state"] == r["bitwise_trace"] == "True" and
                    number(r["max_scaled_error"]) == 0., label+" bitwise reference")
        else:
            controlled = tag in controls
            budget = 512*sys.float_info.epsilon*steps
            match(r, "tolerance", budget, label)
            require(r["comparison"] == ("controlled_contraction" if controlled else "reciprocal")
                    and r["strict_control_pass"] == ("True" if controlled else "N/A")
                    and 0 <= number(r["max_scaled_error"]) <= budget, label+" error gate")
    return by_id


def samples(folder, size, steps, gpu, event, arms=ARMS, warmup=2, repeats=5):
    data = rows(folder/("event_samples.csv" if event else "samples.csv"))
    keys = METRICS[1:] + ("event_solver_ms", "instrumented_solver_ms") if event else METRICS[:1]
    require(len(data) == (warmup+repeats)*len(arms), f"{size} incomplete samples, event={event}")
    values = {tag: {key: [] for key in keys} for tag in arms}
    for k in range(-warmup, repeats):
        group = [r for r in data if int(r["sample"]) == k]
        label = f"{size} event={event} round={k}"
        require({r["experiment_id"] for r in group} == set(arms) and
                sorted(int(r["position"]) for r in group) == list(range(len(arms))), label+" arm/order mismatch")
        for r in group:
            require(r["grid_size"] == size and int(r["steps"]) == steps and
                    r["warmup"] == str(k < 0), label+" workload")
            if not event:
                workload(r, size, steps, gpu)
                require(number(r["solver_time_ms"]) <= number(r["process_time_ms"]), label+" wall clock")
            else:
                trace = rows(folder/"events"/f"{r['experiment_id']}_{k}.csv")
                stages = ("cfl","rhs1","rk1","rhs2","rk2","rhs3","rk3","step")
                expect = [(j,name) for j in range(1,steps+1) for name in stages] + [(0,"solver")]
                require([(int(v["step"]),v["kernel"]) for v in trace] == expect, label+" event order")
                require(all(number(v["ms"])>0 for v in trace), label+" event duration")
                for key, prefix in (("spatial_time_ms","rhs"),("rk_time_ms","rk"),("cfl_time_ms","cfl"),
                                    ("event_step_ms","step"),("event_solver_ms","solver")):
                    match(r,key,math.fsum(number(v["ms"]) for v in trace if v["kernel"].startswith(prefix)),label)
            for key in keys:
                t = number(r[key])
                require(t > 0, label+" "+key)
                if k >= 0:
                    values[r["experiment_id"]][key].append(t)
    return values


def profile(folder, tag, env, digest, steps, mask):
    for tool in ("nsys", "ncu"):
        base = folder/(tool+"-"+tag)
        require(load(base/"SUCCESS.json")["binary_sha256"] == digest, f"{base} executable differs")
        lines = (base/"config.txt").read_text(encoding="utf-8").splitlines()
        actual = [line for line in lines if line.startswith("FP_")]
        require(sorted(actual) == sorted(f"{k}={v}" for k,v in (env | {"FP_OPT_PRINT":"1"}).items()),
                f"{base} profile env mismatch")
        n = folder.name.split("x")[0]
        require(set(lines[-1].split()[1:]) == {"--method=weno3", "--backend=cuda", f"--nx={n}",
                f"--ny={n}", "--problem="+CASE, "--boundary=periodic", "--final_time=0.0125",
                "--cfl=0.4", "--output=none"}, f"{base} command mismatch")
    kernel, = [r for r in load(folder/("nsys-"+tag)/"kernels.json") if "spatial" in r["kernel"]]
    require(kernel["calls"] == steps*3 and number(kernel["total_ms"]) > 0, f"{tag} timeline")
    base = folder/("ncu-"+tag)
    name = validate_raw(base/"raw.csv")
    stats = load(base/"roofline.json")
    require(name == stats["kernel_name"] == kernel["kernel"] and
            re.search(r"spatial<\(int\)16, \(int\)16, \(int\)0, \(int\)"+str(mask)+r", \(int\)1>", name),
            f"{base} spatial specialization")
    lines = (base/"raw.csv").read_text(encoding="utf-8").splitlines()
    idx = next(i for i,l in enumerate(lines) if "Kernel Name" in l and "ID" in l)
    raw = next(r for r in csv.DictReader(lines[idx:]) if r.get("Kernel Name"))

    def metric(key):
        x = number(raw[key].replace(",", ""))
        match(stats["metrics"], key, x, str(base))
        return x

    ops = sum(mult*metric("smsp__sass_thread_inst_executed_op_"+op+"_pred_on.sum")
              for op, mult in (("dadd",1), ("dmul",1), ("dfma",2)))
    dram = metric("dram__bytes_read.sum") + metric("dram__bytes_write.sum")
    match(stats, "fp64_ops", ops, str(base))
    match(stats, "dram_bytes", dram, str(base))
    print("  profile nsys_ms ncu_us fp64_ops warp_instructions occupancy_pct dram_B",
          kernel["total_ms"], metric("gpu__time_duration.sum")/1000, ops,
          number(raw["smsp__inst_executed.sum"].replace(",", "")),
          metric("sm__warps_active.avg.pct_of_peak_sustained_active"), dram)


def protocol(spec):
    """The ranking statistic applies to every time and ratio, not just the winner."""
    mode = spec.get("statistic", "median")
    n = (spec["warmup"], spec["repeats"])
    require((mode, n) in (("median", (2, 5)), ("mean", (5, 10))),
            f"unsupported statistic and warmup/repeat counts: {mode}, {n}")
    return st.mean if mode == "mean" else st.median


def audit(root, profiles, *, weno=False):
    arms = tuple(f"W{i}" for i in range(4)) if weno else ARMS
    factors = ("FP_OPT_WENO_FACE_REUSE", "FP_OPT_WENO_RECIPROCAL") if weno else FACTORS
    spec = load(root/"round.json")
    winners = load(root/"winners.json")
    summary = rows(root/"group_summary.csv")
    aggregate = protocol(spec)
    mode = spec.get("statistic", "median")
    result_key = mode+"_ms"
    warmup, repeats = spec["warmup"], spec["repeats"]
    require(spec["case"] == CASE and spec["final_time"] == .0125 and
            (weno or spec["fixed_weno"] == "W2") and tuple(spec["factors"]) == factors,
            "wrong protocol or factor order")
    count = len(arms)*len(GRIDS)
    require(len(summary) == count and set(spec["plans"]) == set(winners["grids"]) == set(GRIDS),
            "incomplete grid summary")
    if profiles:
        status = load(root/"profile_status.json")
        expected = {(s,a,t) for s in GRIDS for a in arms for t in ("nsys","ncu")}
        require(len(status) == len(expected) and
                {(r["grid"],r["arm"],r["tool"]) for r in status
                 if r["status"] in ("completed","skipped")} == expected, "profile jobs missing or failed")
    hashes = {}
    for size, (steps, blocks) in GRIDS.items():
        folder = root/size
        win = winners["grids"][size]
        plans = spec["plans"][size]
        require(set(plans) == {"B1", *arms} and plans["B1"]["validation_only"], size+" plan")
        parent = win["incumbent"]
        require(parent in (arms if weno else ("H0",)), size+" invalid incumbent")
        for build in ("", "strict"):
            manifest = load(folder/build/"environment.json")
            require(all(manifest[k] == v for k,v in winners["device"].items()), size+" hardware mismatch")
            digest = manifest["executables"]["main"]["sha256"]
            require(digest == hashes.setdefault(build, digest) and
                    manifest["compiler_settings"]["main"]["FP_STRICT_FP"] == ("ON" if build else "OFF"),
                    size+" binary or FMA settings")
        gpu = winners["device"]["gpu_name"]
        checks(folder/"strict", size, steps, gpu, strict=True, arms=arms)
        chk = checks(folder, size, steps, gpu, arms=arms)
        plain = samples(folder, size, steps, gpu, False, arms, warmup, repeats)
        events = samples(folder, size, steps, gpu, True, arms, warmup, repeats)
        values = {tag: plain[tag] | events[tag] for tag in arms}
        times = {tag: aggregate(values[tag]["solver_time_ms"]) for tag in arms}
        print(size, "ranking="+mode, "solver mean median min max, step spatial per_call_us,",
              "error registers speedup_vs_"+arms[0])
        for i, tag in enumerate(arms):
            label = f"{size} {tag}"
            env = plans[tag]["env"]
            expected = w2(size) | {f: str((i >> bit) & 1) for bit, f in enumerate(factors)}
            require(env == expected and plans[tag]["timing_parent"] == parent,
                    label+" unexpected inherited configuration, flags or baseline")
            mask = i if weno else 2+4*i
            log_path, = (folder/"logs").glob(f"*_{tag}_check.log")
            log = log_path.read_text(encoding="utf-8")
            require(f"mask={mask} " in log and
                    f"WENO_CFL mode={env['FP_CUDA_CFL_MODE']} native_max=1 "
                    f"threads={env['FP_CUDA_CFL_THREADS']} blocks={blocks}" in log, label+" dispatch")
            rec, = [r for r in summary if r["grid_size"] == size and r["experiment_id"] == tag]
            workload(rec, size, steps, gpu)
            v = values[tag]["solver_time_ms"]
            q = st.quantiles(v, n=20, method="inclusive")
            speedup = times[arms[0]]/times[tag]
            stats = dict(repeats=repeats, mean_ms=st.mean(v), min_ms=min(v), max_ms=max(v),
                         std_ms=st.stdev(v), p05_ms=q[0], p95_ms=q[-1],
                         spatial_per_call_us=aggregate(values[tag]["spatial_time_ms"])*1000/(3*steps))
            for key in METRICS:
                stats[key] = aggregate(values[tag][key])
            for key, val in stats.items():
                match(rec, key, val, label)
            stats["median_ms"] = st.median(v)
            if mode == "mean" or "median_ms" in rec:
                match(rec, "median_ms", stats["median_ms"], label)
            match(win[result_key], tag, times[tag], label)
            require(rec["parent_config"] == parent, label+" timing parent")
            match(rec, "speedup_vs_"+arms[0], speedup, label)
            match(rec, "speedup", times[parent]/times[tag], label)
            require(f"registers={rec['registers_per_thread']} " in log, label+" registers")
            print(tag, *(round(stats[k], 5) for k in ("mean_ms", "median_ms", "min_ms", "max_ms",
                      "event_step_ms", "spatial_time_ms", "spatial_per_call_us")),
                  chk[tag]["max_scaled_error"], rec["registers_per_thread"], round(speedup, 6))
            if profiles:
                profile(folder, tag, env, hashes[""], steps, mask)
        winner = min(arms, key=times.get)
        require(win["winner"] == winner and win["env"] == plans[winner]["env"] and
                set(win[result_key]) == set(arms), size+" winner mismatch")
        match(win, "speedup", times[parent]/times[winner], size+" winner")
        print("winner", winner, "solver speedup vs", parent, round(times[parent]/times[winner], 6))
        pairs = [(factor, left, arms[i | (1 << bit)]) for bit, factor in enumerate(factors)
                 for i, left in enumerate(arms) if not i & (1 << bit)]
        if weno:
            pairs.extend([("incumbent", parent, winner), ("baseline", arms[0], winner)])
        for factor, left, right in pairs:
            print(factor, left, right, "solver/step/spatial (% reduction, wins)",
                  *[(round(100*(1-aggregate(values[right][k])/aggregate(values[left][k])), 3),
                     sum(x>y for x,y in zip(values[left][k], values[right][k])))
                    for k in METRICS[:3]])
    runs = count*(warmup+repeats)
    print(f"PASS {count} configurations, {runs} solver runs and {runs} Event runs including warmups"
          + (f", {2*count} profiles" if profiles else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--profiles", action="store_true")
    args = parser.parse_args()
    audit(args.round, args.profiles)
