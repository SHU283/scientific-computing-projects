#!/usr/bin/env python3
"""Use the arithmetic mean of timed runs. Record events and plain solver calls separately."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
from collections import defaultdict
from cfl_opt01 import ROOT, CASES, run, save
from eng_plans import B1, ENGINE, ARITH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir",type=Path,default=ROOT/"build-engineering")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--grid",default="256x256")
    parser.add_argument("--mask",type=int,default=0)
    parser.add_argument("--cell",action="store_true")
    parser.add_argument("--warmup",type=int,default=5,help="Untimed warmups per mode (default 5)")
    parser.add_argument("--repeats",type=int,default=10,help="Measured runs per mode (default 10)")
    parser.add_argument("--final-time",type=float,default=.0125)
    parser.add_argument("--case",choices=CASES,default=CASES[0])
    parser.add_argument("--mode",choices=("all","arithmetic","split","fused","deep"),default="all")
    args=parser.parse_args()
    nx,ny=map(int,args.grid.split("x"))
    if min(nx,ny,args.repeats,args.final_time)<=0 or args.warmup<0 or not 0<=args.mask<=63:
        parser.error("invalid mesh, iteration count, final time or mask")
    if args.cell and args.mask:
        parser.error("cell-centric solver is specialized only for mask 0")
    build=args.build_dir.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    device=json.loads(subprocess.check_output([build/"gpu_info"],text=True))
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    env=clean | B1 | ENGINE | {"FP_CUDA_TIMING":"1","FP_OPT_PRINT":"1"}
    for bit,key in enumerate(ARITH):
        if (args.mask>>bit)&1:
            env["FP_OPT_"+key]="1"
    if args.cell:
        env.update(FP_OPT_BLOCK_SHAPE="32x8",FP_OPT_FLUX_REUSE="cell_centric",FP_OPT_WENO_CELL_REUSE="1")
    (out/"environment.json").write_text(json.dumps(device,indent=2))
    (out/"config.json").write_text(json.dumps(dict(args=vars(args),primary_metric="mean_ms",
                                      env={k:v for k,v in env.items()
                                      if k.startswith("FP_")}),default=str,indent=2))
    rows=[]
    if args.mode in ("all","arithmetic"):
        cmd=[str(build/"arithmetic_bench"),"--count",str(nx*ny),"--mask",str(args.mask),
             "--warmup",str(args.warmup),"--repeats",str(args.repeats)]
        if args.cell: cmd.append("--cell")
        with (out/"arithmetic.csv").open("w") as f,(out/"arithmetic.log").open("w") as err:
            subprocess.run(cmd,env=clean,stdout=f,stderr=err,check=True)
        with (out/"arithmetic.csv").open() as f:
            for a in csv.DictReader(f):
                rows.append(dict(mode="arithmetic",sample=a["sample"],step=0,kernel=a["kernel"],ms=a["ms"]))
    for mode in ("split","fused","deep"):
        if args.mode not in ("all",mode): continue
        settings=env | {"FP_WENO_FUSE_RK":str(int(mode!="split")),"FP_OPT_RK_DEEP_FUSION":str(int(mode=="deep"))}
        expected=None
        for i in range(-args.warmup,args.repeats):
            name=mode+str(i)
            path=out/(name+".csv")
            _,steps,_=run(build/"final_project",out,name,args.case,nx,ny,args.final_time,
                          settings|{"FP_OPT_EVENTS":str(path)})
            if expected is None: expected=steps
            if steps!=expected or steps<=0: raise ValueError("inconsistent number of steps")
            # Warm the uninstrumented process separately. Never print resources
            # from inside its measured setup interval.
            plain={k:v for k,v in settings.items() if k!="FP_OPT_PRINT"}
            seconds,count,_=run(build/"final_project",out,name+"_plain",args.case,nx,ny,args.final_time,plain)
            if count!=steps: raise ValueError("workload changed")
            if i<0: continue
            with path.open() as f:
                samples=list(csv.DictReader(f))
            if sum(a["kernel"]=="step" for a in samples)!=steps: raise ValueError("missing step")
            rows.extend(dict(mode=mode,sample=i,**a) for a in samples)
            rows.append(dict(mode=mode,sample=i,step=0,kernel="solver_host_ms",ms=1000*seconds))
    save(out/"samples.csv",rows)
    groups=defaultdict(list)
    for a in rows: groups[a["mode"],a["kernel"]].append(float(a["ms"]))
    summary=[dict(mode=m,kernel=k,count=len(v),median_ms=statistics.median(v),
                  mean_ms=statistics.mean(v),min_ms=min(v),max_ms=max(v)) for (m,k),v in groups.items()]
    save(out/"summary.csv",summary)
    print(f"Warmups excluded: {args.warmup}. Timed runs per mode: {args.repeats}. "
          "Primary metric: mean_ms. Per-step rows include every measured step.")
    for row in summary:
        print(f"{row['mode']} {row['kernel']} mean_ms={row['mean_ms']:.9g} count={row['count']}")


if __name__=="__main__":
    main()
