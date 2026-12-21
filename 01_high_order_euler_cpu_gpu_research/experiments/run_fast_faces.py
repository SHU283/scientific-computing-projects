"""Matched fixed-faces WENO3 runs. Never activate the configurable tile solver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics as st
import subprocess

from cfl_opt01 import CASES, environment, gpu_snapshot, read_trace, run, save
from eng_check import Reference, history

TAGS = ("base", "weno", "rho", "both")
ARCHIVE_SHA = "4603ecab414231e5b9f8237d0ddc5ac1c22e13eb0366a1b56831d1aa0e87bbe8"
SIZES = (256,600,1024)
WARMUP, REPEATS = 5,10
CASE, STOP = CASES[0],.0125
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def plan(n, archive):
    e = environment("stride_atomic",512,216) if n==1024 else environment("shuffle_atomic",256)
    shared = {k:v for k,v in e.items() if k.startswith("FP_") and k!="FP_CUDA_TIMING"}
    shared["FP_CUDA_CFL_ATOMIC"]="max"
    group = {"archive":shared} if archive else {}
    for tag in TAGS:
        group[tag] = shared | {"FP_WENO3_FAST_ARITH":tag}
    return group

def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=str)+"\n",encoding="utf8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir",type=Path,default=Path("build"))
    p.add_argument("--archive",type=Path,help="Optional original OPT-01 extended executable")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1701)
    args=p.parse_args()
    build=args.build_dir.resolve()
    normal=build/"final_project"
    if args.archive:
        args.archive=args.archive.resolve()
        if sha(args.archive)!=ARCHIVE_SHA:
            raise ValueError("Expected the original OPT-01 extended executable")
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    device=json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean,text=True))
    spec=dict(plans={f"{n}x{n}":plan(n,args.archive) for n in SIZES}, device=device, case=CASE,
              final_time=STOP,warmup=WARMUP,repeats=REPEATS,seed=args.seed,statistic="mean",
              current_sha256=sha(normal),archive_sha256=sha(args.archive) if args.archive else None)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",spec)
    checks,summaries,winners=[],[],{}
    for n,steps in zip(SIZES,(28,65,111)):
        grid=f"{n}x{n}"
        group=spec["plans"][grid]
        logs=out/grid/"logs"
        logs.mkdir(parents=True)
        def launch(tag,name,extra=None,stop=STOP):
            env=clean|group[tag]|{"FP_CUDA_TIMING":"1"}|(extra or {})
            exe=args.archive if tag=="archive" else normal
            elapsed,count,wall=run(exe,logs,name,CASE,n,n,stop,env)
            if count!=(steps if stop else 0) or not 0<elapsed<=wall:
                raise ValueError(f"Bad count or timer: {grid} {name}")
            return elapsed*1000,wall*1000
        state=logs/"candidate.bin"
        launch("base","initial",{"FP_CUDA_CFL_STATE":str(state)},0.)
        initial=state.read_bytes()
        if len(initial)!=32*n*n: raise ValueError("Initial field truncated")
        state.unlink()
        for tag in group:
            trace=logs/(tag+".trace")
            launch(tag,tag+"_check",{"FP_CUDA_CFL_TRACE":str(trace),"FP_CUDA_CFL_STATE":str(state)})
            raw=state.read_bytes()
            hist=history(read_trace(trace),steps,STOP)
            if tag==next(iter(group)):
                ref=Reference(raw,hist,initial,CASE)
            # Reuse the same accuracy gates as the general suite. These aliases
            # only describe rounding for Reference.compare, never the device environment.
            policy={"FP_OPT_WENO_RECIPROCAL":str(int(tag in ("weno","both"))),
                    "FP_OPT_HLLC_RECIPROCAL":str(int(tag in ("rho","both")))}
            verdict=ref.compare(raw,hist,policy)
            checks.append(dict(grid=grid,arm=tag,steps=steps,**verdict))
            save(out/"correctness.csv",checks)
            if not verdict["correctness_pass"]:
                raise ValueError(f"Invalid solution: {grid} {tag}")
            state.unlink()
        print("Verified",grid,list(group),flush=True)
        samples=[]
        order=list(group)
        rng=random.Random(args.seed)
        for i in range(-WARMUP,REPEATS):
            rng.shuffle(order)
            for pos,tag in enumerate(order):
                snapshot=gpu_snapshot()
                ms,wall=launch(tag,f"{tag}_{i}")
                samples.append(dict(grid=grid,arm=tag,sample=i,warmup=i<0,position=pos,steps=steps,
                                    solver_ms=ms,process_ms=wall,**snapshot))
            save(out/grid/"samples.csv",samples)
        v={tag:[r["solver_ms"] for r in samples if r["arm"]==tag and not r["warmup"]] for tag in group}
        means={tag:st.mean(x) for tag,x in v.items()}
        for tag,x in v.items():
            if len(x)!=REPEATS: raise ValueError("Incomplete samples")
            summaries.append(dict(grid=grid,arm=tag,mean_ms=means[tag],std_ms=st.stdev(x),
                                  median_ms=st.median(x),min_ms=min(x),max_ms=max(x),
                                  speedup=means["base"]/means[tag],reduction_pct=100*(1-means[tag]/means["base"]),
                                  faster_than_base=sum(a<b for a,b in zip(x,v["base"]))))
        save(out/"summary.csv",summaries)
        best=min(TAGS,key=means.get)
        winners[grid]=dict(winner=best,env=group[best],mean_ms=means,speedup=means["base"]/means[best])
        print(grid,means,best,flush=True)
    write(out/"winners.json",dict(device=device,grids=winners))

if __name__=="__main__":
    main()
