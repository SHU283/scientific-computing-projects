#!/usr/bin/env python3
"""Audit fixed arithmetic, memory layout, block shape and shared padding Nsight exports offline."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import shlex
from unittest.mock import patch

from analyze_engineering import roofline
from check_fast_faces import CASE, STOP, load, match, require, rows, signature
from profile_fast_faces import FIELDS, TOOLS, check_launch, ncu_stats, nsys_stats, profile_matrix
from profile_weno_group import METRICS


def check_config(folder, env, spec, overrides):
    signature(folder,env,spec,overrides)
    log=(folder/"solver.log").read_text(encoding="utf-8",errors="replace")
    n=int(folder.parent.name.split("x")[0])
    threads=int(env["FP_CUDA_CFL_THREADS"])
    blocks=int(env.get("FP_CUDA_CFL_BLOCKS",math.ceil(n*n/threads)))
    mode=env["FP_CUDA_CFL_MODE"]
    native=int(env["FP_CUDA_CFL_ATOMIC"]=="max")
    expected=f"WENO_CFL mode={mode} native_max={native} threads={threads} blocks={blocks}"
    require(re.findall(r"^WENO_CFL .*",log,re.M)==[expected] and
            re.findall(r"^grid\s*:\s*(\d+)\s*x\s*(\d+)",log,re.M)==[(str(n),str(n))] and
            re.findall(r"^final time\s*:\s*(\S+)",log,re.M)==[str(STOP)],
            f"{folder} solver grid, CFL configuration or stopping time")
    commands=(folder/"commands.log").read_text(encoding="utf-8").splitlines()
    cmd=shlex.split(commands[1])
    prefix=cmd[cmd.index("-o")+1]
    if folder.name.startswith("ncu-"):
        imports=["ncu","--import",prefix+".ncu-rep","--csv","--page"]
        expected=[imports+["raw","--print-units","base"],imports+["details"]]
    else:
        expected=[["nsys","export","--type","sqlite","-o",prefix+".sqlite",prefix+".nsys-rep"]]
    require([shlex.split(c) for c in commands[2:] if c.startswith(("nsys ","ncu "))]==expected,
            f"{folder} export commands")


def check_ncu(folder, data, device, overrides, shape=None):
    lines=(folder/"raw.csv").read_text(encoding="utf-8").splitlines()
    start=next(i for i,line in enumerate(lines) if "Kernel Name" in line and "ID" in line)
    units,raw=csv.DictReader(lines[start:])
    check_launch(raw,folder.parent.name,shape)
    require(units["gpu__time_duration.sum"]=="nsecond" and raw["Process Name"]=="final_project"
            and raw["CC"]==device["compute_capability"],f"{folder} units or device mismatch")
    detail=rows(folder/"sections.csv")
    identity=("ID","Process ID","Process Name","Kernel Name","Context","Stream",
              "Block Size","Grid Size","Device","CC")
    require(set(METRICS)<={r["Metric Name"] for r in detail}
            and all(all(r[k]==raw[k] for k in identity) for r in detail),f"{folder} details for wrong launch")
    peaks=dict(FP64_GFLOPS=overrides[1] or "0",DRAM_GBS=overrides[2] or "0")
    with patch.dict(os.environ,peaks):
        calculated=roofline(folder)
    require(load(folder/"roofline.json")==dict(calculated,kernel_name=raw["Kernel Name"]),
            f"{folder} derived metrics disagree with raw export")
    require(0<data["occupancy_pct"]<=100 and min(data[k] for k in (
        "registers","register_limit_blocks","warp_instructions","shared_wavefronts","fp64_ops"))>0,
        f"{folder} implausible occupancy, resources or counts")


def check_nsys(folder):
    kernels=load(folder/"kernels.json")
    stats=load(folder/"nsys.json")
    records=next(s for s in (stats["KERNEL"],stats["CONCURRENT_KERNEL"]) if isinstance(s,dict) and s["records"])
    require(all(type(k["calls"]) is int and k["calls"]>0 and math.isfinite(k["total_ms"])
                and k["total_ms"]>0 and math.isclose(k["total_ms"]*1000/k["calls"],k["mean_us"],rel_tol=1e-12)
                for k in kernels) and sum(k["calls"] for k in kernels)==records["records"],
            f"{folder} inconsistent timeline")
    match(records,"total_us",sum(k["total_ms"] for k in kernels)*1000,str(folder))


def audit(root, overrides=(None,None,None)):
    spec=load(root/"plan.json")
    require("fixed_masks" in spec and spec["case"]==CASE and spec["final_time"]==STOP
            and re.fullmatch(r"[0-9a-f]{64}",spec["current_sha256"]) and spec["device"]["gpu_name"],
            "Missing fixed mask plan, device, executable digest or workload mismatch")
    matrix=profile_matrix(spec)
    pairs={(grid,tag) for grid,arms in matrix.items() for tag in arms}
    jobs={(g,t,k) for g,t in pairs for k in TOOLS}
    status=load(root/"profile_status.json")
    require(len(status)==len(jobs) and {(r["grid"],r["arm"],r["tool"]) for r in status
            if r["status"] in ("completed","skipped")}==jobs,"Missing, failed or duplicate profile jobs")
    summary=rows(root/"profile-summary.csv")
    require(len(summary)==len(pairs) and {(r["grid"],r["arm"]) for r in summary}==pairs,
            "Missing, duplicate or unexpected summary rows")
    for row in summary:
        grid,tag=row["grid"],row["arm"]
        label=f"{grid} {tag}"
        mask=matrix[grid][tag]
        layout=spec.get("fixed_layouts",{}).get(grid,{}).get(tag)
        global_id=spec.get("fixed_globals",{}).get(grid,{}).get(tag)
        shape=spec.get("fixed_shapes",{}).get(grid,{}).get(tag)
        pads=spec.get("fixed_pads",{}).get(grid,{}).get(tag)
        env=spec["plans"][grid][tag]
        require(set(row)==set(FIELDS) and row["status"]=="completed" and env["FP_WENO3_TILE"]=="faces"
                and env["FP_WENO3_LAUNCH"]=="stream" and env.get("FP_WENO_FUSE_RK","0")=="0"
                and env.get("FP_OPT_ENGINE","0")=="0",label+" unexpected configuration or summary")
        nsys,ncu=root/grid/("nsys-"+tag),root/grid/("ncu-"+tag)
        for folder in (nsys,ncu):
            check_config(folder,env,spec,overrides)
        config=(grid,tag,mask,layout,global_id,shape,pads)
        data=nsys_stats(nsys,*config) | ncu_stats(ncu,*config)
        require(data["nsys_kernel_name"]==data["kernel_name"],label+" NSYS and NCU signatures differ")
        check_nsys(nsys)
        check_ncu(ncu,data,spec["device"],overrides,shape)
        for key,val in data.items():
            if isinstance(val,str):
                require(row[key]==val,label+" "+key)
            else:
                match(row,key,val,label)
    print(f"PASS {len(pairs)} fixed-mask configurations, {len(jobs)} profiles, all summary fields")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round",type=Path)
    for key in ("cuda-visible-devices","fp64-gflops","dram-gbs"):
        parser.add_argument("--"+key,help="Original profiler environment value, if set")
    args=parser.parse_args()
    audit(args.round,(args.cuda_visible_devices,args.fp64_gflops,args.dram_gbs))
