#!/usr/bin/env python3
"""Dedicated fixed-tile path. Reproduce WENO, HLLC, lifetime; never enable FP_OPT_ENGINE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics as st
import subprocess

from cfl_opt01 import read_trace, run, save, gpu_snapshot
from eng_check import history, Reference
from run_fast_faces import plan, sha, write, CASE, STOP, WARMUP, REPEATS

GRIDS = {"256x256":28, "600x600":65, "1024x1024":111}
HLLC = {"W2":2, **{f"H{i}":2+4*i for i in range(1,8)}}
WENO = {f"W{i}":i for i in range(4)}
BLOCK_FLAG = "FP_WENO3_FIXED_BLOCK"
OUTPUT_FLAG = "FP_WENO3_FIXED_OUTPUTS"
STATE_PAD = "FP_WENO3_FIXED_STATE_PAD"
FLUX_PAD = "FP_WENO3_FIXED_FLUX_PAD"
PAD_WIDTHS = (0,1,2,4)
# Shared by the step planner and validation. run_fixed_layout imports both runners.
FIXED_SHAPES = {(f"{x}x{y}",str(k)):(x,y,k) for x,y,k in (
    (16,16,1),(8,8,1),(16,8,1),(32,4,1),(32,8,1),(8,32,1),(32,16,1),(16,8,2),(16,4,4),(16,16,2))}

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def lifetime_parent(grid):
    return "H3" if grid=="256x256" else "H2"

def flags(grid, mask):
    return plan(int(grid.split("x")[0]),False)["base"] | {"FP_WENO3_FAST_ARITH":f"mask{mask}"}

def design(grid):
    old=lifetime_parent(grid)
    masks=WENO | HLLC | {"LifeOld":HLLC[old]+32}
    parents={t:"W0" if t in WENO else "W2" for t in masks}
    parents["LifeOld"]=old
    return masks,parents

def validate(folder,grid,masks,binary,clean,strict=False,layouts=None,formats=None,shapes=None,pads=None):
    n,steps=int(grid.split("x")[0]),GRIDS[grid]
    if shapes is not None and (set(shapes)!=set(masks) or not formats or set(formats)!=set(masks)):
        raise ValueError(f"{grid}: expected block, outputs and global layout for every measured arm")
    if pads is not None and (not shapes or set(pads)!=set(masks)):
        raise ValueError(f"{grid}: padding requires matching fixed block configurations")
    logs=folder/"logs"
    logs.mkdir(parents=True)
    state=logs/"candidate.bin"
    def launch(tag,mask,stop,trace=None):
        arm=tag.removesuffix("_check")
        env=clean|flags(grid,mask)|dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",FP_CUDA_CFL_STATE=str(state))
        if layouts is not None:
            layout=layouts.get(arm,0)
            env["FP_WENO3_FIXED_LAYOUT"]=str(layout)
        if formats:
            fmt=formats.get(arm,"aos")
            env["FP_WENO3_FIXED_GLOBAL"]=fmt
        # The shape binary's W0 reference is the unmodified, unshaped AoS kernel.
        if shapes is not None and arm in shapes:
            bx,by,k=shapes[arm]
            block,outputs=f"{bx}x{by}",str(k)
            if (block,outputs) not in FIXED_SHAPES:
                raise ValueError(f"{grid}/{tag}: unsupported fixed block and outputs")
            env[BLOCK_FLAG],env[OUTPUT_FLAG]=block,outputs
        if pads is not None and arm in pads:
            s,f=pads[arm]
            env[STATE_PAD],env[FLUX_PAD]=str(s),str(f)
        if trace: env["FP_CUDA_CFL_TRACE"]=str(trace)
        _,count,_=run(binary,logs,tag,CASE,n,n,stop,env)
        text=(logs/(tag+".log")).read_text()
        if layouts is not None and f"WENO_LAYOUT {layout}" not in text.splitlines():
            raise ValueError(f"{grid}/{tag}: incorrect shared layout")
        if formats and f"WENO_GLOBAL {fmt}" not in text.splitlines():
            raise ValueError(f"{grid}/{tag}: incorrect global layout")
        if shapes is not None:
            actual=[line for line in text.splitlines() if line.startswith("WENO_SHAPE ")]
            expected=[f"WENO_SHAPE {block} k={outputs}"] if arm in shapes else []
            if actual!=expected:
                raise ValueError(f"{grid}/{tag}: incorrect fixed block or outputs")
        if pads is not None:
            actual=[line for line in text.splitlines() if line.startswith("WENO_PAD ")]
            expected=[f"WENO_PAD state={s} flux={f}"] if arm in pads else []
            if actual!=expected:
                raise ValueError(f"{grid}/{tag}: incorrect fixed padding")
        if (count!=(steps if stop else 0) or state.stat().st_size!=n*n*32 or
                f"WENO_FIXED mask{mask} faces=1 split=1" not in text or "engine=0" not in text):
            raise ValueError(f"Unexpected workload or dispatch: {grid}/{tag}")
        raw=state.read_bytes()
        state.unlink()
        return raw
    initial=launch("initial",0,0.)
    checked=[]
    cache={}
    for tag,mask in ({"W0":0}|masks).items():
        trace=logs/(tag+".trace")
        raw=launch(tag+"_check",mask,STOP,trace)
        h=history(read_trace(trace),steps,STOP)
        if layouts is not None and len(set(masks.values()))==1:
            if tag=="Current":
                current=raw,h
            elif tag=="Trial" and current!=(raw,h):
                raise ValueError(f"{grid}: layout-only change must be bitwise identical")
        if tag=="W0":
            ref=Reference(raw,h,initial,CASE)
        policy=dict(FP_OPT_WENO_RECIPROCAL=str(int(bool(mask&2))),
                    FP_OPT_HLLC_RECIPROCAL=str(int(bool(mask&8))))
        # Identical states and trajectories may share the costly whole-field comparison.
        # Hash the actual bytes returned by every invocation, even when using the cache.
        key=(hashlib.sha256(raw).digest(),tuple(h),bool(mask&10),mask==1)
        if key not in cache:
            cache[key]=ref.compare(raw,h,policy,contraction_control=(not strict and mask==1))
        verdict=cache[key]
        checked.append(dict(grid=grid,arm=tag,steps=steps,**verdict))
        if not verdict["correctness_pass"]:
            write(folder/"failed.json",checked[-1])
            raise ValueError(f"Numerical check failed for {grid}/{tag}")
    save(folder/"correctness.csv",checked)
    return checked

def bench(out,grid,group,parents,masks,binary,clean,seed):
    n=int(grid.split("x")[0])
    logs=out/grid/"logs"
    rng=random.Random(seed)
    order=list(group)
    samples=[]
    for sample in range(-WARMUP,REPEATS):
        rng.shuffle(order)
        for position,tag in enumerate(order):
            snapshot=gpu_snapshot()
            t,steps,wall=run(binary,logs,f"{tag}_{sample}",CASE,n,n,STOP,
                             clean|group[tag]|{"FP_CUDA_TIMING":"1"})
            if steps!=GRIDS[grid] or not 0<t<=wall: raise ValueError("Bad workload/timer")
            samples.append(dict(grid=grid,arm=tag,sample=sample,warmup=sample<0,position=position,
                                steps=steps,solver_ms=t*1000,process_ms=wall*1000,**snapshot))
        save(out/grid/"samples.csv",samples)
        print(grid,"completed round",sample,flush=True)
    values={tag:[r["solver_ms"] for r in samples if r["arm"]==tag and not r["warmup"]] for tag in group}
    means={t:st.mean(v) for t,v in values.items()}
    rows=[]
    for t,x in values.items():
        if len(x)!=REPEATS: raise ValueError("Missing timed run")
        p=parents[t]
        rows.append(dict(grid=grid,arm=t,parent=p,mask=masks[t],mean_ms=means[t],std_ms=st.stdev(x),
                         median_ms=st.median(x),min_ms=min(x),max_ms=max(x),speedup=means[p]/means[t],
                         reduction_pct=100*(1-means[t]/means[p]),
                         faster_than_base=sum(a<b for a,b in zip(x,values[p]))))
    return means,rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir",type=Path,default=Path("build"))
    ap.add_argument("--strict-dir",type=Path,default=Path("strict"))
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--previous",type=Path,help="Repeat A06 only where the new HLLC choice differs from the historical one")
    ap.add_argument("--seed",type=int,default=1701)
    args=ap.parse_args()
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    build=args.build_dir.resolve()
    binary=build/"final_project"
    strict=args.strict_dir.resolve()/"final_project"
    device=json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean,text=True))
    if "FP_STRICT_FP:BOOL=OFF" not in (build/"CMakeCache.txt").read_text() or "FP_STRICT_FP:BOOL=ON" not in (strict.parent/"CMakeCache.txt").read_text():
        raise ValueError("Expected matched default and strict floating point builds")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    masks,parents,grids={},{},{}
    if args.previous:
        prior=load(args.previous/"winners.json")
        prior_spec=load(args.previous/"plan.json")
        if prior["device"]!=device or prior_spec["current_sha256"]!=sha(binary):
            raise ValueError("Device or binary changed")
    for g in GRIDS:
        if not args.previous:
            masks[g],parents[g]=design(g)
        else:
            prev=prior["grids"][g]
            t=prev["winner"]
            if t==lifetime_parent(g):
                old=prev["mean_ms"]
                choice=min((t,"LifeOld"),key=old.get)
                grids[g]=dict(winner=choice,env=prior_spec["plans"][g][choice],mean_ms=old,
                              speedup=old[t]/old[choice],inherited=True)
                continue
            m=HLLC[t]
            if prev["env"]!=flags(g,m): raise ValueError("Winner inheritance mismatch")
            masks[g]=dict(Current=m,Trial=m+32)
            parents[g]=dict(Current="Current",Trial="Current")
    plans={g:{t:flags(g,m) for t,m in mm.items()} for g,mm in masks.items()}
    spec=dict(fixed_masks=masks,plans=plans,parents=parents,device=device,case=CASE,final_time=STOP,
              seed=args.seed,warmup=WARMUP,repeats=REPEATS,statistic="mean",current_sha256=sha(binary),
              strict_sha256=sha(strict),previous=args.previous)
    write(out/"plan.json",spec)
    checks,summary=[],[]
    for g,group in plans.items():
        if not args.previous:
            validate(out/g/"strict",g,{"W0":0,"W1":1},strict,clean,strict=True)
        checks.extend(validate(out/g,g,masks[g],binary,clean))
        save(out/"correctness.csv",checks)
        print("Verified",g,list(group),flush=True)
        means,rows=bench(out,g,group,parents[g],masks[g],binary,clean,args.seed)
        summary.extend(rows)
        save(out/"summary.csv",summary)
        best=min(group if args.previous else HLLC,key=means.get)
        grids[g]=dict(winner=best,env=group[best],mean_ms=means,
                      speedup=means["Current" if args.previous else "W2"]/means[best])
        if not args.previous:
            grids[g]["weno_winner"]=min(WENO,key=means.get)
        print("SELECT",g,best,means,flush=True)
    write(out/"winners.json",dict(device=device,grids=grids))

if __name__=="__main__":
    main()
