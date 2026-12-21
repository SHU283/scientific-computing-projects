#!/usr/bin/env python3
"""Offline A11 audit of the 4 x 4 state/flux padding sweep and its original A10 parents."""
import argparse
from pathlib import Path
import re
import statistics as st

import check_fixed_shape as shape
from check_fast_faces import (GRIDS, STOP, correctness, expected, load, match,
                              matrix, number, require, rows, timing)
from check_fixed_global import FORMATS, GLOBAL_FLAG
from check_fixed_layout import FLAG as SHARED_FLAG, protocol
from eng_check import CONSERVED, history

WIDTHS = (0,1,2,4)
PADS = {f"S{s}F{f}":[s,f] for s in WIDTHS for f in WIDTHS}
ARMS = tuple(PADS)
BASE = "S0F0"
STATE_FLAG = "FP_WENO3_FIXED_STATE_PAD"
FLUX_FLAG = "FP_WENO3_FIXED_FLUX_PAD"


def parent(previous, size, steps, spec, win, checks):
    """Rebuild the eligible A10 ranking, including strict controls for diagnostics."""
    folder = previous/size
    mask,layout,storage = shape.INHERITED[size]
    global_tag = tuple(FORMATS)[storage]
    env = expected(size,("archive",))["archive"] | {
        "FP_WENO3_FAST_ARITH":f"mask{mask}", SHARED_FLAG:str(layout), GLOBAL_FLAG:FORMATS[global_tag]}
    plan = shape.check_plan(spec,size,env)
    baseline = checks[size,shape.BASE]
    trace = history(rows(folder/"logs"/f"{shape.BASE}.trace"),steps,STOP)
    eligible = shape.verify_state(folder,steps,checks,global_tag,baseline,trace)
    values = timing(folder,shape.ARMS,steps,spec["seed"])
    means = {tag:st.mean(v) for tag,v in values.items()}
    best = min(eligible,key=means.get)
    require(win["winner"]==best and win["env"]==plan[best] and set(win["mean_ms"])==set(means),
            size+" original A10 winner or flags differ")
    for tag,mean in means.items():
        match(win["mean_ms"],tag,mean,size+" A10 mean")
    match(win,"speedup",means[shape.BASE]/means[best],size+" A10")
    return global_tag,best,plan[best],checks[size,best],trace


def check_plan(spec, size, best, env):
    plan = {tag:env | {STATE_FLAG:str(s),FLUX_FLAG:str(f)} for tag,(s,f) in PADS.items()}
    require(tuple(spec["plans"][size])==ARMS and spec["plans"][size]==plan and
            spec["parents"][size]==dict.fromkeys(ARMS,BASE),size+" unexpected arms, flags or parents")
    for key,value in zip(("fixed_masks","fixed_layouts","fixed_globals"),shape.INHERITED[size]):
        settings = spec[key][size]
        require(settings==dict.fromkeys(ARMS,value) and all(type(v) is int for v in settings.values()),
                size+" inherited "+key)
    shapes,pads = spec["fixed_shapes"][size],spec["fixed_pads"][size]
    require(shapes==dict.fromkeys(ARMS,shape.SHAPES[best]) and pads==PADS and
            all(type(v) is int for group in (shapes,pads) for item in group.values() for v in item),
            size+" block shape, output count or padding mismatch")
    return plan


def pad_log(path, size, global_tag, best, tag):
    shape.shape_log(path,size,global_tag,best)
    s,f = PADS[tag]
    markers = re.findall(r"(?m)^WENO_PAD .+$",path.read_text(encoding="utf-8"))
    require(markers==[f"WENO_PAD state={s} flux={f}"],f"{path}: padding dispatch mismatch")


def strict_control(folder, steps, global_tag, best):
    """Strict controls must agree with their own unpadded S0F0, including all steps."""
    size = folder.name
    data = rows(folder/"correctness.csv")
    checks = {(r["grid"],r["arm"]):r for r in data}
    require(len(data)==len(ARMS) and set(checks)=={(size,t) for t in ARMS},
            size+" missing, duplicate or unexpected strict controls")
    correctness(folder,ARMS,steps,checks,None)
    pad_log(folder/"logs"/"initial.log",size,global_tag,best,BASE)
    for tag in ARMS:
        pad_log(folder/"logs"/f"{tag}_check.log",size,global_tag,best,tag)


def verify_state(folder, steps, checks, global_tag, best, ref, trace):
    size,logs = folder.name,folder/"logs"
    eligible = tuple(t for t in ARMS if checks[size,t]["bitwise_state"]==
                     checks[size,t]["bitwise_trace"]=="True")
    require(BASE in eligible,size+" unpadded Release control must be bitwise")
    correctness(folder,eligible,steps,checks,None)
    pad_log(logs/"initial.log",size,global_tag,best,BASE)
    local = folder/"correctness.csv"
    if local.exists():
        data = rows(local)
        require(len(data)==len(ARMS) and {r["arm"]:r for r in data}=={t:checks[size,t] for t in ARMS},
                size+" grid and round correctness exports differ")
    for tag in ARMS:
        pad_log(logs/f"{tag}_check.log",size,global_tag,best,tag)
        r = checks[size,tag]
        label = f"{size} {tag}"
        require(r["bitwise_trace"]=="True" and
                history(rows(logs/f"{tag}.trace"),steps,STOP)==trace,
                label+" CFL trajectory differs from A10")
        if tag not in eligible:
            shape.diagnostic(folder,tag,steps,r,ref,allowed=ARMS[1:])
            continue
        require(r["state_sha256"]==ref["state_sha256"],label+" final state hash differs from A10")
        for key in ("min_rho","min_raw_pressure",*(k+"_integral" for k in CONSERVED),
                    *(k+"_change" for k in CONSERVED)):
            match(r,key,number(ref[key]),label+" A10")
    return eligible


def audit(root, previous):
    spec,result = load(root/"plan.json"),load(root/"winners.json")
    prior,old = load(previous/"plan.json"),load(previous/"winners.json")
    protocol(spec)
    protocol(prior)
    require(shape.round_shapes(prior)==shape.SHAPES and not spec.get("shape_pair")
            and all(re.fullmatch(r"[0-9a-f]{64}",s["strict_sha256"]) and
                    s["strict_sha256"]!=s["current_sha256"] for s in (prior,spec)),
            "expected original nine-arm A10 and distinct strict controls for both rounds")
    require(spec["device"]==result["device"]==prior["device"]==old["device"] and
            all(set(g)==set(GRIDS) for g in (spec["fixed_pads"],spec["fixed_shapes"],
                spec["fixed_globals"],spec["fixed_layouts"],prior["fixed_shapes"],
                prior["fixed_globals"],prior["fixed_layouts"],result["grids"],old["grids"])),
            "device, CUDA version or grid set mismatch")
    refs = matrix(previous/"correctness.csv",shape.ARMS)
    checks = matrix(root/"correctness.csv",ARMS)
    summary = matrix(root/"summary.csv",ARMS)
    parents = {}
    # Establish every strict control before admitting any Release diagnostics.
    for size,(steps,_) in GRIDS.items():
        parents[size] = parent(previous,size,steps,prior,old["grids"][size],refs)
        global_tag,best,env,_,_ = parents[size]
        check_plan(spec,size,best,env)
        strict_control(root/"strict"/size,steps,global_tag,best)
    for size,(steps,_) in GRIDS.items():
        mask,layout,storage = shape.INHERITED[size]
        global_tag,best,_,ref,trace = parents[size]
        plan = spec["plans"][size]
        eligible = verify_state(root/size,steps,checks,global_tag,best,ref,trace)
        values = timing(root/size,ARMS,steps,spec["seed"])
        means = {t:st.mean(v) for t,v in values.items()}
        win = result["grids"][size]
        require(set(win["mean_ms"])==set(ARMS),size+" missing winner timings")
        print(size,best,f"mask{mask} shared={layout} global={FORMATS[global_tag]}",
              "state_pad flux_pad mean_ms median_ms std_ms speedup paired_wins eligibility")
        for tag,v in values.items():
            r = summary[size,tag]
            label = f"{size} {tag}"
            require(r["parent"]==BASE and int(r["mask"])==mask and int(r["layout"])==layout
                    and int(r["global_layout"])==storage and
                    [int(r[k]) for k in ("bx","by","outputs")]==shape.SHAPES[best] and
                    [int(r[k]) for k in ("state_pad","flux_pad")]==PADS[tag],label+" summary flags")
            stats = dict(mean_ms=means[tag],std_ms=st.stdev(v),median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),speedup=means[BASE]/means[tag],
                         reduction_pct=100*(1-means[tag]/means[BASE]),
                         faster_than_base=sum(a<b for a,b in zip(v,values[BASE])))
            for key,x in stats.items():
                match(r,key,x,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,*PADS[tag],*(round(stats[k],6) for k in
                  ("mean_ms","median_ms","std_ms","speedup","faster_than_base")),
                  "bitwise" if tag in eligible else "diagnostic-only")
        selected = min(eligible,key=means.get)
        require(win["winner"]==selected and win["env"]==plan[selected],size+" winner or flags mismatch")
        match(win,"speedup",means[BASE]/means[selected],size)
        print("winner",selected)
    count = len(GRIDS)*len(ARMS)
    print(f"PASS {count} configurations, {5*count} warmups, {10*count} timed runs, "
          "all strict controls bitwise, all Release CFL trajectories match A10, "
          "ranking restricted to bitwise final states")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--previous",type=Path,required=True,help="Original nine-arm A10 layout directory")
    args = p.parse_args()
    audit(args.round,args.previous)
