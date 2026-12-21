#!/usr/bin/env python3
"""Offline audit of the A06 Current/Trial pair produced by run_stepwise.py."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import statistics as st

from check_hllc_group import (CASE, FACTORS, GRIDS, checks, load, match, number,
                              profile, require, rows, samples, w2, workload)

ARMS = ("Current", "Trial")
LIFETIME = "FP_OPT_REGISTER_LIFETIME"
# Winners of the 5+10 HLLC round. --previous can supply another complete parent.
PARENT = {"256x256": "H3", "600x600": "H2", "1024x1024": "H2"}
STAGES = ("cfl", "rhs1", "rk1", "rhs2", "rk2", "rhs3", "rk3", "step")
SPANS = {"spatial_time_ms": "rhs", "rk_time_ms": "rk", "cfl_time_ms": "cfl",
         "event_step_ms": "step", "event_solver_ms": "solver"}


def parent_env(size, previous):
    if previous:
        prev = previous["grids"][size]
        times = prev["mean_ms"]
        require(set(times) == {f"H{i}" for i in range(8)} and
                all(number(t) > 0 for t in times.values()), size+" invalid parent means")
        chosen = min(times, key=times.get)
        require(chosen == prev["winner"], size+" invalid HLLC winner")
    else:
        chosen = PARENT[size]
    idx = int(chosen[1:])
    env = w2(size) | {key: str((idx >> b) & 1) for b,key in enumerate(FACTORS)}
    if previous:
        require(prev["env"] == env, size+" HLLC winner flags")
    return chosen, env, 2+4*idx


def event_times(folder, steps):
    """Rebuild complete step sums and cross-check the non-warmup kernel export."""
    expected = [(j,kind) for j in range(1,steps+1) for kind in STAGES] + [(0,"solver")]
    data = defaultdict(list)
    for r in rows(folder/"kernel_stats.csv"):
        if r["kernel"] == "spatial_attributes":
            continue
        require(r["grid_size"] == folder.name and r["problem"] == CASE, "event workload")
        data[int(r["sample"]), r["experiment_id"]].append(r)
    require(set(data) == {(j,t) for j in range(10) for t in ARMS}, "missing/unexpected Event samples")
    values = {t: defaultdict(list) for t in ARMS}
    for j in range(-5,10):
        positions = []
        for tag in ARMS:
            path = folder/"logs"/f"{CASE}_{folder.name}_{tag}_events{j}.csv"
            trace = rows(path)
            require([(int(r["step"]),r["kernel"]) for r in trace] == expected, f"{path} event order")
            times = [number(r["ms"]) for r in trace]
            require(min(times) > 0, f"{path} invalid Event time")
            if j < 0:
                continue
            exported = data[j,tag]
            require([(int(r["step"]),r["kernel"]) for r in exported] == expected and
                    [number(r["kernel_time_ms"]) for r in exported] == times,
                    f"{path} kernel_stats.csv differs")
            pos, = {int(r["position"]) for r in exported}
            positions.append(pos)
            for key,prefix in SPANS.items():
                values[tag][key].append(math.fsum(t for (_,k),t in zip(expected,times)
                                                  if k.startswith(prefix)))
        if j >= 0:
            require(sorted(positions)==[0,1], f"{folder} Event positions in {j}")
    return values


def audit(root, previous=None, profiles=False):
    spec, results = load(root/"round.json"), load(root/"winners.json")
    require(spec["statistic"] == "mean" and (spec["warmup"],spec["repeats"]) == (5,10)
            and spec["case"] == CASE and spec["final_time"] == .0125 and spec["previous"]
            and spec["change"] == {LIFETIME:"1"}
            and set(spec["plans"]) == set(results["grids"]) == set(GRIDS), "invalid A06 protocol")
    prior = load(previous/"winners.json") if previous else None
    if prior:
        require(prior["device"] == results["device"], "different parent hardware or CUDA version")
    if profiles:
        status = load(root/"profile_status.json")
        jobs = {(s,t,k) for s in GRIDS for t in ARMS for k in ("ncu","nsys")}
        require(len(status) == len(jobs) and
                {(r["grid"],r["arm"],r["tool"]) for r in status
                 if r["status"] in ("completed","skipped")} == jobs, "missing or failed profile jobs")
    hashes = {}
    gpu = results["device"]["gpu_name"]
    for size,(steps,blocks) in GRIDS.items():
        folder = root/size
        plan, win = spec["plans"][size], results["grids"][size]
        chosen, env, mask = parent_env(size,prior)
        require(set(plan) == {"B1",*ARMS} and plan["B1"]["validation_only"]
                and plan["Current"]["env"] == env and plan["Trial"]["env"] == env | {LIFETIME:"1"}
                and all(plan[t]["timing_parent"] == "Current" for t in ARMS), size+" inheritance")
        cfg = load(folder/"config.json")
        require(cfg["experiments"] == plan and cfg["args"]["events"] and
                (cfg["args"]["warmup"],cfg["args"]["repeats"]) == (5,10), size+" saved config")
        for build in ("", "strict"):
            manifest = load(folder/build/"environment.json")
            digest = manifest["executables"]["main"]["sha256"]
            require(all(manifest[k] == v for k,v in results["device"].items()) and
                    hashes.setdefault(build,digest) == digest and
                    manifest["compiler_settings"]["main"]["FP_STRICT_FP"] == ("ON" if build else "OFF"),
                    size+" hardware or binary mismatch")
        checks(folder/"strict",size,steps,gpu,strict=True,arms=ARMS)
        check = checks(folder,size,steps,gpu,arms=ARMS)
        raw = samples(folder,size,steps,gpu,False,ARMS,5,10)
        for row in rows(folder/"samples.csv"):
            path = folder/"logs"/f"{CASE}_{size}_{row['experiment_id']}_run{row['sample']}.log"
            match_log = re.search(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)",path.read_text(encoding="utf-8"))
            require(match_log and int(match_log[2]) == steps, f"{path} solver timer")
            match(row,"solver_time_ms",number(match_log[1])*1000,str(path))
        events = event_times(folder,steps)
        summary = rows(folder/"summary.csv")
        require(len(summary)==2 and set(win["mean_ms"])==set(ARMS), size+" summary")
        means = {tag:st.mean(raw[tag]["solver_time_ms"]) for tag in ARMS}
        print(size,chosen,"mean median min max std step spatial rk cfl spatial_us registers error speedup")
        for i,tag in enumerate(ARMS):
            label = f"{size} {tag}"
            rec, = [r for r in summary if r["experiment_id"] == tag]
            workload(rec,size,steps,gpu)
            require(rec["statistic"]=="mean" and rec["parent_config"]=="Current", label+" timing parent")
            log = (folder/"logs"/f"{CASE}_{size}_{tag}_check.log").read_text(encoding="utf-8")
            require(f"mask={mask} " in log and f"REGISTER_LIFETIME={i} " in log and
                    f"registers={rec['registers_per_thread']} " in log and
                    f"WENO_CFL mode={env['FP_CUDA_CFL_MODE']} native_max=1 "
                    f"threads={env['FP_CUDA_CFL_THREADS']} blocks={blocks}" in log, label+" dispatch")
            v = raw[tag]["solver_time_ms"]
            q = st.quantiles(v,n=20,method="inclusive")
            stats = dict(repeats=10,solver_time_ms=means[tag],mean_ms=means[tag],median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),std_ms=st.stdev(v),p05_ms=q[0],p95_ms=q[-1],
                         speedup=means["Current"]/means[tag])
            stats.update({key:st.mean(events[tag][key]) for key in SPANS})
            for key,val in stats.items():
                match(rec,key,val,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,*(round(stats[k],6) for k in ("mean_ms","median_ms","min_ms","max_ms","std_ms",
                  "event_step_ms","spatial_time_ms","rk_time_ms","cfl_time_ms")),
                  round(stats["spatial_time_ms"]*1000/(3*steps),5),rec["registers_per_thread"],
                  check[tag]["max_scaled_error"],round(stats["speedup"],6))
            if profiles:
                profile(folder,tag,plan[tag]["env"],hashes[""],steps,mask)
        # run_stepwise always reports Current / Trial, even if Current wins.
        winner = min(ARMS,key=means.get)
        match(win,"speedup",means["Current"]/means["Trial"],size)
        require(win["winner"] == winner and win["env"] == plan[winner]["env"], size+" winner")
        print("winner",winner,"Trial time reduction (%) and paired wins")
        for key,source in (("solver_time_ms",raw),("event_step_ms",events),("spatial_time_ms",events)):
            a,b = (source[tag][key] for tag in ARMS)
            print(key,round(100*(1-st.mean(b)/st.mean(a)),4),sum(x>y for x,y in zip(a,b)),"/ 10")
    print("PASS 6 configurations, 90 solver runs and 90 Event runs including warmups"
          + (", 12 profiles" if profiles else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round",type=Path)
    parser.add_argument("--previous",type=Path,help="Previous HLLC directory (default: recorded H3/H2/H2)")
    parser.add_argument("--profiles",action="store_true")
    opts = parser.parse_args()
    audit(opts.round,opts.previous,opts.profiles)
