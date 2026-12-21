#!/usr/bin/env python3
"""Audit downloaded A11 exports and join the 16 state/flux padding pairs per grid."""
import argparse
import csv
import math
from pathlib import Path
import re
import statistics

from check_fast_faces import load, match, matrix, number, require, rows
from check_fixed_profiles import audit
from profile_fast_faces import PAD_ARMS, PAD_SHAPES
from run_fixed_round import GRIDS, save
from summarize_fixed_global import summarize


RESOURCE = re.compile(r"^WENO_RESOURCES regs=(\d+) static=(\d+) dynamic=(\d+) active=(\d+)$", re.M)


def resources(folder, tag, shape, pads, device, profile):
    """Cross-check the normal run and both profilers against the static table sizes."""
    label = f"{folder.name}/{tag}"
    bx, by, k = shape
    s, f = pads
    require(k == 1, label+" A11 requires one output per thread")
    expected = 32*((bx+4+s)*(by+4)+(bx+1+f)*by+(bx+f)*(by+1))
    ncu = folder/("ncu-"+tag)
    logs = (folder/"logs"/(tag+"_check.log"), folder/("nsys-"+tag)/"solver.log", ncu/"solver.log")
    records = [RESOURCE.findall(path.read_text(encoding="utf-8")) for path in logs]
    require(len(records[0]) == 1 and records[0] == records[1] == records[2],
            label+" inconsistent WENO_RESOURCES markers")
    regs, static, dynamic, active = map(int, records[0][0])
    require(static == expected and dynamic == 0 and 0 < static <= device["shared_memory_per_block"]
            and 0 < active*bx*by <= device["max_threads_per_sm"]
            and active*static <= device["shared_memory_per_sm"], label+" unexpected padded tile capacity")

    lines = (ncu/"raw.csv").read_text(encoding="utf-8").splitlines()
    start = next(i for i,line in enumerate(lines) if "Kernel Name" in line and "ID" in line)
    units, raw = csv.DictReader(lines[start:])

    def value(key):
        x = number(raw[key].replace(",", ""))
        require(x >= 0, label+" negative "+key)
        return x

    def count(key):
        n = value(key)
        require(n.is_integer(), label+" fractional "+key)
        return int(n)

    limits = {k:count("launch__occupancy_limit_"+k) for k in ("blocks","registers","shared_mem","warps")}
    require(regs == count("launch__registers_per_thread") == int(profile["registers"])
            and static == count("launch__shared_mem_per_block_static")
            and dynamic == count("launch__shared_mem_per_block_dynamic")
            and units["launch__shared_mem_per_block_static"] == "byte/block"
            and active == min(limits.values()), label+" NCU and runtime resources differ")

    def pair(prefix):
        return [count(prefix+op+".sum") for op in ("ld","st")]

    ld, st = pair("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_")
    wl, ws = pair("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_")
    require(ld+st == int(profile["bank_conflicts"]) and wl+ws == int(profile["shared_wavefronts"])
            and wl == int(profile["shared_load_wavefronts"]) and ws == int(profile["shared_store_wavefronts"]),
            label+" shared traffic differs from profile summary")
    pipe = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed"
    require(units[pipe] == "%", label+" FP64 pipe metric unit")
    return dict(registers=regs, static_bytes=static, dynamic_bytes=dynamic,
                driver_shared_bytes=count("launch__shared_mem_per_block_driver"),
                active_blocks_per_sm=active, resident_warps=active*bx*by//32,
                register_limit_blocks=limits["registers"], shared_limit_blocks=limits["shared_mem"],
                occupancy_pct=profile["occupancy_pct"], bank_conflicts=ld+st,
                bank_conflicts_ld=ld, bank_conflicts_st=st, shared_wavefronts=wl+ws,
                shared_load_wavefronts=wl, shared_store_wavefronts=ws,
                excessive_wavefronts=count("derived__memory_l1_wavefronts_shared_excessive"),
                fp64_pipe_pct=value(pipe), fp64_ops=profile["fp64_ops"],
                warp_instructions=profile["warp_instructions"], local_sectors=profile["local_sectors"],
                sm_clock_mhz=value("sm__cycles_elapsed.avg.per_second")/1e6,
                active_threads_per_warp=value("smsp__thread_inst_executed_per_inst_executed.ratio"),
                branch_efficiency_pct=value("smsp__sass_average_branch_targets_threads_uniform.pct"),
                eligible_warps_per_scheduler=value("smsp__warps_eligible.avg.per_cycle_active"),
                barrier_cycles_per_issue=value("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"))


def analyze(root, overrides=(None,None,None)):
    plan = load(root/"plan.json")
    require(plan.get("fixed_pads") == dict.fromkeys(GRIDS, PAD_ARMS), "Expected a complete A11 padding matrix")
    audit(root, overrides)
    summarize(root)
    winners = load(root/"winners.json")["grids"]
    perf, checks, prof, traffic = (matrix(root/name, PAD_ARMS) for name in
                                  ("summary.csv","correctness.csv","profile-summary.csv","global-metrics.csv"))
    result = []
    for grid, steps in GRIDS.items():
        folder = root/grid
        nx, ny = map(int, grid.split("x"))
        bx, by, k = PAD_SHAPES[grid]
        samples = rows(folder/"samples.csv")
        winner = winners[grid]
        means = {}
        for tag, (s, f) in PAD_ARMS.items():
            label = f"{grid}/{tag}"
            r, c, p, m = (table[grid,tag] for table in (perf,checks,prof,traffic))
            shape = plan["fixed_shapes"][grid][tag]
            require(shape == PAD_SHAPES[grid], label+" different A10 parent shape")
            measured = [a for a in samples if a["arm"] == tag and a["warmup"] == "False"]
            require(sorted(int(a["sample"]) for a in measured) == list(range(plan["repeats"]))
                    and all(a["grid"] == grid and int(a["steps"]) == steps and number(a["solver_ms"]) > 0
                            for a in measured), label+" incomplete timed runs")
            mean = statistics.mean(number(a["solver_ms"]) for a in measured)
            match(r, "mean_ms", mean, label)
            match(winner["mean_ms"], tag, mean, label)
            match(r, "speedup", number(perf[grid,"S0F0"]["mean_ms"])/mean, label)
            eligible = c["correctness_pass"] == c["bitwise_state"] == c["bitwise_trace"] == "True"
            if eligible:
                means[tag] = mean
            metrics = resources(folder, tag, shape, (s, f), plan["device"], p)
            result.append(dict(grid=grid, arm=tag, bx=bx, by=by, outputs=k,
                               mask=r["mask"], layout=r["layout"], global_layout=r["global_layout"],
                               state_pad=s, flux_pad=f, eligible=eligible, selected=winner["winner"] == tag,
                               mean_ms=r["mean_ms"], std_ms=r["std_ms"], speedup=r["speedup"],
                               median_ms=r["median_ms"], reduction_pct=r["reduction_pct"],
                               faster_than_base=r["faster_than_base"],
                               blocks=math.ceil(nx/bx)*math.ceil(ny/by),
                               nsys_rhs_ms=m["rhs_ms"], nsys_rk_ms=m["rk_ms"],
                               nsys_cfl_kernel_ms=m["cfl_kernel_ms"], nsys_convert_ms=m["convert_ms"],
                               ncu_rhs_us=p["ncu_us"], ld_sectors=m["ld_sectors"], st_sectors=m["st_sectors"],
                               dram_read_bytes=m["dram_read_bytes"], dram_write_bytes=m["dram_write_bytes"],
                               **metrics))
        require(means and winner["winner"] == min(means,key=means.get)
                and winner["env"] == plan["plans"][grid][winner["winner"]],
                grid+" winner must be the fastest eligible padding pair")
    save(root/"padding-metrics.csv", result)
    print("PASS", len(result), "padding configurations, NSYS/NCU timings and resource checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    for key in ("cuda-visible-devices","fp64-gflops","dram-gbs"):
        parser.add_argument("--"+key, help="Original profiler environment value, if set")
    args = parser.parse_args()
    analyze(args.round, (args.cuda_visible_devices,args.fp64_gflops,args.dram_gbs))
