#!/usr/bin/env python3
"""Offline audit of fixed AoS, SoA and three AoSoA widths against the A07 winners."""
import argparse
from pathlib import Path
import re
import statistics as st

from check_fast_faces import (GRIDS, STOP, correctness, expected, load, match,
                              matrix, require, rows, timing)
from check_fixed_layout import FLAG as SHARED_FLAG, LAYOUTS, layout_log, protocol
from eng_check import CONSERVED, history

GLOBAL_FLAG = "FP_WENO3_FIXED_GLOBAL"
FORMATS = {"G0":"aos", "A08":"soa", "A09":"aosoa32", "A09w8":"aosoa8", "A09w16":"aosoa16"}
GLOBALS = {tag:i for i,tag in enumerate(FORMATS)}
ARMS = tuple(FORMATS)
# This experiment changes only global storage. These are the A07 arithmetic
# and shared-memory choices, independently checked against its raw timings.
INHERITED = {"256x256":(54,0), "600x600":(26,3), "1024x1024":(58,0)}


def parent(previous, size, steps, spec, win, checks):
    folder = previous/size
    values = timing(folder,tuple(LAYOUTS),steps,spec["seed"])
    means = {tag:st.mean(v) for tag,v in values.items()}
    best = min(LAYOUTS,key=means.get)
    mask,layout = INHERITED[size]
    env = expected(size,("archive",))["archive"] | {"FP_WENO3_FAST_ARITH":f"mask{mask}"}
    plan = {t:env | {SHARED_FLAG:str(v)} for t,v in LAYOUTS.items()}
    require(spec["fixed_masks"][size]==dict.fromkeys(LAYOUTS,mask)
            and spec["fixed_layouts"][size]==LAYOUTS and spec["plans"][size]==plan
            and spec["parents"][size]==dict.fromkeys(LAYOUTS,"M0") and LAYOUTS[best]==layout
            and win["winner"]==best and win["env"]==plan[best] and set(win["mean_ms"])==set(LAYOUTS),
            size+" A07 parent configuration or winner differs")
    for tag,mean in means.items():
        match(win["mean_ms"],tag,mean,size+" A07 mean")
    match(win,"speedup",means["M0"]/means[best],size+" A07")
    correctness(folder,tuple(LAYOUTS),steps,checks,None)
    layout_log(folder/"logs"/f"{best}_check.log",size,mask,layout)
    trace = history(rows(folder/"logs"/f"{best}.trace"),steps,STOP)
    return plan[best],checks[size,best],trace


def global_log(path, size, tag):
    layout_log(path,size,*INHERITED[size])
    lines = re.findall(r"(?m)^WENO_GLOBAL .+$",path.read_text(encoding="utf-8"))
    require(lines==[f"WENO_GLOBAL {FORMATS[tag]}"],f"{path}: global storage dispatch mismatch")


def verify_state(folder, steps, checks, ref, trace):
    size,logs = folder.name,folder/"logs"
    # All tags take the bitwise policy. G0 also has to match the previous
    # winning kernel, so a common change in all arms cannot pass silently.
    correctness(folder,ARMS,steps,checks,None)
    global_log(logs/"initial.log",size,"G0")
    local = folder/"correctness.csv"
    if local.exists():
        data = rows(local)
        require(len(data)==len(ARMS) and {r["arm"]:r for r in data}=={t:checks[size,t] for t in ARMS},
                size+" grid and round correctness exports differ")
    for tag in ARMS:
        global_log(logs/f"{tag}_check.log",size,tag)
        r = checks[size,tag]
        label = f"{size} {tag}"
        require(r["bitwise_state"]==r["bitwise_trace"]=="True" and
                r["state_sha256"]==ref["state_sha256"] and
                history(rows(logs/f"{tag}.trace"),steps,STOP)==trace,
                label+" final state hash or CFL history differs from A07")
        for key in ("min_rho","min_raw_pressure",*(v+"_integral" for v in CONSERVED),
                    *(v+"_change" for v in CONSERVED)):
            match(r,key,float(ref[key]),label+" A07")


def audit(root, previous):
    spec,result = load(root/"plan.json"),load(root/"winners.json")
    prior,old = load(previous/"plan.json"),load(previous/"winners.json")
    protocol(spec)
    protocol(prior)
    require(spec["device"]==result["device"]==prior["device"]==old["device"]
            and all(set(g)==set(GRIDS) for g in (spec["fixed_globals"],spec["fixed_layouts"],
                    prior["fixed_layouts"],result["grids"],old["grids"])),
            "device, CUDA version or grid set mismatch")
    refs = matrix(previous/"correctness.csv",tuple(LAYOUTS))
    checks = matrix(root/"correctness.csv",ARMS)
    summary = matrix(root/"summary.csv",ARMS)
    for size,(steps,_) in GRIDS.items():
        mask,layout = INHERITED[size]
        env,ref,trace = parent(previous,size,steps,prior,old["grids"][size],refs)
        plan = {t:env | {GLOBAL_FLAG:v} for t,v in FORMATS.items()}
        masks,layouts,global_ids = (spec[k][size] for k in ("fixed_masks","fixed_layouts","fixed_globals"))
        require(tuple(spec["plans"][size])==ARMS and spec["plans"][size]==plan
                and spec["parents"][size]==dict.fromkeys(ARMS,"G0") and global_ids==GLOBALS
                and masks==dict.fromkeys(ARMS,mask) and layouts==dict.fromkeys(ARMS,layout)
                and all(type(v) is int for group in (masks,layouts,global_ids) for v in group.values()),
                size+" inherited arithmetic, shared layout or global flags mismatch")
        verify_state(root/size,steps,checks,ref,trace)
        values = timing(root/size,ARMS,steps,spec["seed"])
        means = {t:st.mean(v) for t,v in values.items()}
        win = result["grids"][size]
        require(set(win["mean_ms"])==set(ARMS),size+" missing winner timings")
        print(size,f"mask{mask} shared={layout}","global mean_ms median_ms std_ms speedup paired_wins")
        for tag,v in values.items():
            r = summary[size,tag]
            label = f"{size} {tag}"
            require(r["parent"]=="G0" and int(r["mask"])==mask and int(r["layout"])==layout
                    and int(r["global_layout"])==GLOBALS[tag],label+" summary flags")
            stats = dict(mean_ms=means[tag],std_ms=st.stdev(v),median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),speedup=means["G0"]/means[tag],
                         reduction_pct=100*(1-means[tag]/means["G0"]),
                         faster_than_base=sum(a<b for a,b in zip(v,values["G0"])))
            for key,x in stats.items():
                match(r,key,x,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,FORMATS[tag],*(round(stats[k],6) for k in
                  ("mean_ms","median_ms","std_ms","speedup","faster_than_base")))
        best = min(ARMS,key=means.get)
        require(win["winner"]==best and win["env"]==plan[best],size+" winner or flags mismatch")
        match(win,"speedup",means["G0"]/means[best],size)
        print("winner",best)
    count = len(GRIDS)*len(ARMS)
    print(f"PASS {count} configurations, {5*count} warmups, {10*count} timed runs, "
          "A07 winner hashes and CFL trajectories")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--previous",type=Path,required=True,help="Downloaded A07 layout directory")
    args = p.parse_args()
    audit(args.round,args.previous)
