#!/usr/bin/env python3
"""Profile all measured arms in a completed WENO or HLLC round, optionally in batches."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys

from analyze_engineering import nsys, roofline

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("nsys", "ncu")
# These 14 metric names were checked against the A01 A100 raw exports.
METRICS = (
    *("smsp__sass_thread_inst_executed_op_"+op+"_pred_on.sum" for op in ("dadd", "dmul", "dfma")),
    "dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum",
    *(prefix + op + ".sum" for prefix in (
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_",
        "l1tex__t_sectors_pipe_lsu_mem_local_op_",
    ) for op in ("ld", "st")),
)


def put(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def kernel_summary(db):
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"):
        if table not in names:
            continue
        data = db.execute(f"""SELECT s.value, count(*), sum(k.end-k.start)/1e6,
                             avg(k.end-k.start)/1e3 FROM {table} k
                             JOIN StringIds s ON k.demangledName=s.id
                             GROUP BY s.value ORDER BY sum(k.end-k.start) DESC""").fetchall()
        if data:
            return [dict(kernel=k, calls=n, total_ms=t, mean_us=m) for k,n,t,m in data]
    raise ValueError("No GPU kernel timeline in Nsight Systems export")


def validate_raw(path, kernel_name="spatial"):
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i,line in enumerate(lines) if "Kernel Name" in line and "ID" in line), None)
    if start is None:
        raise ValueError("Missing NCU raw CSV header")
    rows = [r for r in csv.DictReader(lines[start:]) if r.get("Kernel Name")]
    if len(rows) != 1 or kernel_name not in rows[0]["Kernel Name"]:
        raise ValueError(f"Expected exactly one {kernel_name} kernel")
    row = rows[0]
    for key in METRICS:
        try:
            val = float(row[key].replace(",",""))
        except (KeyError, ValueError, AttributeError) as exc:
            raise ValueError("Missing A01 metric "+key) from exc
        if not math.isfinite(val) or val < 0 or (key == "gpu__time_duration.sum" and val == 0):
            raise ValueError("Invalid NCU metric "+key)
    return row["Kernel Name"]


def run_job(tool, out, args, env, gpu, binary_hash, kernel_name="spatial", check_output=None):
    if tool == "nsys":
        cmd = ["nsys", "profile", "--sample=none", "--trace=cuda", "--cuda-graph-trace=node",
               "--cpuctxsw=none", "-o", str(out/"trace"), *args]
    else:
        cmd = ["ncu", "--set", "full", "--metrics", ",".join(METRICS),
               "--kernel-name", "regex:"+kernel_name, "--launch-skip", "6", "--launch-count", "1",
               "-o", str(out/"kernel"), *args]
    config = "".join(f"{k}={v}\n" for k,v in sorted(env.items()) if k.startswith("FP_"))
    config += shlex.join(args) + "\n"
    key = hashlib.sha256(json.dumps([config,cmd,gpu,binary_hash,env.get("CUDA_VISIBLE_DEVICES"),
                                    env.get("FP64_GFLOPS"),env.get("DRAM_GBS")],
                                   sort_keys=True).encode()).hexdigest()
    outputs = ("kernels.json","nsys.json") if tool=="nsys" else ("roofline.json","raw.csv","sections.csv")
    if out.exists():
        marker = out/"SUCCESS.json"
        try:
            last = json.loads(marker.read_text())
            if last.get("signature")==key and all((out/f).stat().st_size for f in outputs):
                if check_output:
                    check_output(out)
                return "skipped"
        except (OSError, ValueError):
            pass
        # Preserve partial reports and logs; rerun in a fresh, canonical directory.
        out.rename(out.with_name(out.name+".previous-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
    out.mkdir(parents=True)
    (out/"config.txt").write_text(config)
    put(out/"gpu.json",gpu)

    def invoke(command, filename, capture=False):
        with (out/"commands.log").open("a") as log:
            print(shlex.join(command),file=log,flush=True)
            if capture:
                with (out/filename).open("w") as stream:
                    subprocess.run(command, check=True, env=env, cwd=ROOT, stdout=stream, stderr=log)
            else:
                with (out/filename).open("w") as stream:
                    subprocess.run(command, check=True, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)

    invoke([tool,"--version"],"version.txt")
    invoke(cmd,"solver.log")
    if tool=="nsys":
        sqlite = out/"trace.sqlite"
        invoke(["nsys","export","--type","sqlite","-o",str(sqlite),str(out/"trace.nsys-rep")],"export.log")
        put(out/"nsys.json",nsys(out))
        with sqlite3.connect(sqlite.as_uri()+"?mode=ro",uri=True) as db:
            data = kernel_summary(db)
        put(out/"kernels.json",data)
        spatial = [row for row in data if kernel_name in row["kernel"]]
        if not spatial:
            raise ValueError(f"Nsight Systems did not record any {kernel_name} kernel")
        steps = re.search(r"time steps\s*:\s*(\d+)", (out/"solver.log").read_text(errors="replace"))
        if steps and sum(row["calls"] for row in spatial) != 3*int(steps[1]):
            raise ValueError("Incomplete timeline: expected 3 spatial launches per RK3 step")
    else:
        prefix = ["ncu","--import",str(out/"kernel.ncu-rep"),"--csv","--page"]
        invoke(prefix+["raw","--print-units","base"],"raw.csv",True)
        invoke(prefix+["details"],"sections.csv",True)
        kernel = validate_raw(out/"raw.csv",kernel_name)
        stats = roofline(out)
        stats["kernel_name"] = kernel
        put(out/"roofline.json",stats)
    if not all((out/f).stat().st_size for f in outputs):
        raise ValueError("Empty profiling output")
    if check_output:
        check_output(out)
    put(out/"SUCCESS.json",dict(signature=key,binary_sha256=binary_hash))
    return "completed"


def select_plans(plans, sizes=None, arms=None):
    """Resolve filters before any tool launch. Never profile numerical references."""
    if not plans:
        raise ValueError("Empty round plan")
    available = {}
    for size, group in plans.items():
        if not re.fullmatch(r"[1-9]\d*x[1-9]\d*",size):
            raise ValueError("Invalid grid "+size)
        measured = {tag:plan for tag,plan in group.items() if not plan.get("validation_only",False)}
        if not measured or any(not re.fullmatch(r"[A-Za-z0-9_-]+",tag) for tag in measured):
            raise ValueError("Invalid or empty measured arm list for "+size)
        available[size] = measured
    requested = [s+"x"+s if s.isdigit() else s for s in sizes] if sizes else list(available)
    if len(set(requested)) != len(requested) or (arms and len(set(arms)) != len(arms)):
        raise ValueError("Duplicate grid or arm")
    selected = {}
    for size in requested:
        if size not in available:
            raise ValueError("Unknown grid "+size)
        group = available[size]
        if arms and set(arms)-group.keys():
            raise ValueError(f"Unknown or validation-only arm for {size}. Available: {', '.join(group)}")
        selected[size] = {tag:group[tag] for tag in (arms or group)}
    return available,selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_dir",type=Path)
    parser.add_argument("--build-dir",type=Path,default=ROOT/"build-engineering")
    parser.add_argument("--arms",nargs="+",help="Measured IDs, e.g. H0 H1 or W0 W1")
    parser.add_argument("--sizes",nargs="+",help="Grid sizes, e.g. 256x256 600x600 or 1024")
    args = parser.parse_args()
    root,build = args.round_dir.resolve(),args.build_dir.resolve()
    spec = json.loads((root/"round.json").read_text())
    if not (root/"winners.json").is_file():
        parser.error("Complete the uninstrumented round before profiling")
    if spec["case"]!="gaussian_advection_2d":
        parser.error("Expected the A01 periodic Gaussian benchmark")
    try:
        available,selected = select_plans(spec["plans"],args.sizes,args.arms)
    except ValueError as exc:
        parser.error(str(exc))
    # Merge completed batches in round order. A retry replaces the previous
    # record for this exact job, leaving unrequested arms and grids intact.
    status_path = root/"profile_status.json"
    keys = [(s,a,t) for s,group in available.items() for a in group for t in TOOLS]
    prior = json.loads(status_path.read_text()) if status_path.is_file() else []
    records = {(r["grid"],r["arm"],r["tool"]):r for r in prior}
    clean = {k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    exe = build/"final_project"
    binary_hash = hashlib.sha256(exe.read_bytes()).hexdigest()
    gpu = json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean,text=True))
    results = []
    for size,plans in selected.items():
        nx,ny = size.split("x")
        command = [str(exe),"--method=weno3","--backend=cuda",f"--nx={nx}",f"--ny={ny}",
                   "--problem="+spec["case"],"--boundary=periodic","--final_time="+str(spec["final_time"]),
                   "--cfl=0.4","--output=none"]
        for arm,plan in plans.items():
            for tool in TOOLS:
                out = root/size/(tool+"-"+arm)
                record = dict(grid=size,arm=arm,tool=tool)
                print(size,arm,tool,flush=True)
                try:
                    if plan.get("build","main")!="main":
                        raise ValueError("Arm requires a different executable")
                    env = clean | {k:str(v) for k,v in plan["env"].items() if k.startswith("FP_")}
                    for k in ("FP_PHASE_PROFILE","FP_OPT_EVENTS","FP_CUDA_CFL_PROFILE",
                              "FP_CUDA_CFL_TRACE","FP_CUDA_CFL_STATE","FP_CUDA_TIMING"):
                        env.pop(k,None)
                    env["FP_OPT_PRINT"]="1"
                    record["status"]=run_job(tool,out,command,env,gpu,binary_hash)
                except Exception as exc:
                    record.update(status="failed",error=str(exc))
                    if out.is_dir() and not (out/"SUCCESS.json").exists():
                        put(out/"FAILED.json",record)
                    print("FAILED",exc,file=sys.stderr,flush=True)
                results.append(record)
                records[size,arm,tool] = record
                put(status_path,[records[k] for k in keys if k in records])
                print(record["status"],flush=True)
    failures = sum(r["status"]=="failed" for r in results)
    pending = sum(k not in records for k in keys)
    total_failed = sum(records.get(k,{}).get("status")=="failed" for k in keys)
    print(f"{len(results)} selected jobs, {failures} failed. "
          f"Round: {len(keys)} jobs, {pending} pending, {total_failed} failed",flush=True)
    return int(failures>0)


if __name__=="__main__":
    sys.exit(main())
