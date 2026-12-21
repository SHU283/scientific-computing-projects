#!/usr/bin/env python3
"""Audit A07 fixed shared layouts against the downloaded A06 lifetime winners."""
import argparse
from pathlib import Path
import re
import statistics as st

from check_fast_faces import (CASE, GRIDS, STOP, correctness, expected, load, match,
                              matrix, number, require, rows, timing)
from check_fixed_round import PAIR, dispatch
from eng_check import CONSERVED, history

LAYOUTS = {"M0":0, "A07s":1, "A07f":2, "A07":3}
ARMS = tuple(LAYOUTS)
FLAG = "FP_WENO3_FIXED_LAYOUT"


def protocol(spec):
    require(spec["case"]==CASE and spec["final_time"]==STOP and spec["statistic"]=="mean"
            and (spec["warmup"],spec["repeats"])==(5,10) and type(spec["seed"]) is int
            and re.fullmatch(r"[0-9a-f]{64}",spec["current_sha256"])
            and spec["device"]["gpu_name"] and spec["previous"] and
            all(set(spec[key])==set(GRIDS) for key in ("plans","parents","fixed_masks")),
            "unexpected case, protocol, build or grids")


def parent(previous, size, steps, spec, winner, checks):
    """Recompute the selected parent from the original paired solver logs."""
    pair = timing(previous/size,PAIR,steps,spec["seed"])
    means = {t:st.mean(v) for t,v in pair.items()}
    best = min(PAIR,key=means.get)
    require(winner["winner"]==best and set(winner["mean_ms"])==set(PAIR),
            size+" parent winner")
    for t in PAIR:
        match(winner["mean_ms"],t,means[t],size+" parent")
    match(winner,"speedup",means["Current"]/means[best],size+" parent")
    masks = spec["fixed_masks"][size]
    require(masks["Current"] in range(2,31,4) and masks["Trial"]==masks["Current"]+32,
            size+" invalid lifetime pair")
    mask = masks[best]
    env = expected(size,("archive",))["archive"] | {"FP_WENO3_FAST_ARITH":f"mask{mask}"}
    require(winner["env"]==spec["plans"][size][best]==env,size+" parent flags")
    logs = previous/size/"logs"
    dispatch(logs/f"{best}_check.log",size,mask)
    ref = checks[size,best]
    require(ref["correctness_pass"]==ref["finite"]==ref["periodic_conservation"]=="True"
            and int(ref["steps"])==steps and re.fullmatch(r"[0-9a-f]{64}",ref["state_sha256"]),
            size+" invalid parent solution")
    trace = history(rows(logs/f"{best}.trace"),steps,STOP)
    return mask,env,ref,trace


def layout_log(path, size, mask, layout):
    dispatch(path,size,mask)
    lines = re.findall(r"(?m)^WENO_LAYOUT .+$",path.read_text(encoding="utf-8"))
    require(lines==[f"WENO_LAYOUT {layout}"],f"{path}: fixed layout dispatch mismatch")


def verify_state(folder, steps, checks, mask, ref, trace):
    size,logs = folder.name,folder/"logs"
    # All four arms use the identical arithmetic. No contraction/reciprocal budget applies.
    correctness(folder,ARMS,steps,checks,None)
    layout_log(logs/"initial.log",size,mask,0)
    local = folder/"correctness.csv"
    if local.exists():
        data = rows(local)
        require(len(data)==len(ARMS) and {r["arm"]:r for r in data}=={t:checks[size,t] for t in ARMS},
                size+" inconsistent grid and round correctness exports")
    for tag,layout in LAYOUTS.items():
        r = checks[size,tag]
        label = f"{size} {tag}"
        layout_log(logs/f"{tag}_check.log",size,mask,layout)
        require(r["state_sha256"]==ref["state_sha256"] and
                r["bitwise_state"]==r["bitwise_trace"]=="True" and
                history(rows(logs/f"{tag}.trace"),steps,STOP)==trace,
                label+" final state or CFL trajectory differs from A06")
        for key in ("min_rho","min_raw_pressure",*(k+"_integral" for k in CONSERVED),
                    *(k+"_change" for k in CONSERVED)):
            match(r,key,number(ref[key]),label+" A06")


def audit(root, previous):
    spec,result = load(root/"plan.json"),load(root/"winners.json")
    prior,old = load(previous/"plan.json"),load(previous/"winners.json")
    protocol(spec)
    protocol(prior)
    require(spec["device"]==result["device"]==prior["device"]==old["device"]
            and set(spec["fixed_layouts"])==set(result["grids"])==set(old["grids"])==set(GRIDS),
            "different device or missing grid")
    refs = matrix(previous/"correctness.csv",("W0",*PAIR))
    checks = matrix(root/"correctness.csv",ARMS)
    summary = matrix(root/"summary.csv",ARMS)
    for size,(steps,_) in GRIDS.items():
        mask,env,ref,trace = parent(previous,size,steps,prior,old["grids"][size],refs)
        plan = {t:env | {FLAG:str(layout)} for t,layout in LAYOUTS.items()}
        masks,layouts = spec["fixed_masks"][size],spec["fixed_layouts"][size]
        require(tuple(spec["plans"][size])==ARMS and spec["plans"][size]==plan
                and spec["parents"][size]==dict.fromkeys(ARMS,"M0")
                and masks==dict.fromkeys(ARMS,mask) and layouts==LAYOUTS
                and all(type(x) is int for x in (*masks.values(),*layouts.values())),
                size+" arithmetic, layout or inherited flags mismatch")
        verify_state(root/size,steps,checks,mask,ref,trace)
        values = timing(root/size,ARMS,steps,spec["seed"])
        means = {t:st.mean(v) for t,v in values.items()}
        win = result["grids"][size]
        require(set(win["mean_ms"])==set(ARMS),size+" missing winner timings")
        print(size,f"mask{mask}","layout mean_ms median_ms std_ms speedup paired_wins")
        for tag,v in values.items():
            r = summary[size,tag]
            label = f"{size} {tag}"
            require(r["parent"]=="M0" and int(r["mask"])==mask and int(r["layout"])==layouts[tag],
                    label+" summary flags")
            stats = dict(mean_ms=means[tag],std_ms=st.stdev(v),median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),speedup=means["M0"]/means[tag],
                         reduction_pct=100*(1-means[tag]/means["M0"]),
                         faster_than_base=sum(a<b for a,b in zip(v,values["M0"])))
            for k,x in stats.items():
                match(r,k,x,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,layouts[tag],*(round(stats[k],6) for k in
                  ("mean_ms","median_ms","std_ms","speedup","faster_than_base")))
        best = min(ARMS,key=means.get)
        require(win["winner"]==best and win["env"]==plan[best],size+" incorrect winner or flags")
        match(win,"speedup",means["M0"]/means[best],size)
        print("winner",best)
    print("PASS 12 layouts, 60 warmups, 120 timed runs, A06 winner hashes and CFL trajectories")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--previous",type=Path,required=True,help="Downloaded A06 lifetime directory")
    args = p.parse_args()
    audit(args.round,args.previous)
