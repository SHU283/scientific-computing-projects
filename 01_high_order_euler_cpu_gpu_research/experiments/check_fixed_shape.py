#!/usr/bin/env python3
"""Audit A10 block shapes and per-thread output counts against the A08/A09 winners."""
import argparse
import math
from pathlib import Path
import re
import statistics as st

from check_fast_faces import (GRIDS, STOP, correctness, expected, load, log_ms, match,
                              matrix, number, require, rows, timing)
from check_fixed_global import FORMATS, GLOBALS, GLOBAL_FLAG, global_log
from check_fixed_layout import FLAG as SHARED_FLAG, protocol
from eng_check import CONSERVED, EPS, VARIABLES, history

SHAPES = {
    "B16x16":[16,16,1], "B8x8":[8,8,1], "B16x8":[16,8,1],
    "B32x4":[32,4,1], "B32x8":[32,8,1], "B8x32":[8,32,1],
    "B32x16":[32,16,1], "K2":[16,8,2], "K4":[16,4,4],
}
ARMS = tuple(SHAPES)
BASE = "B16x16"
# Preserve the original nine-arm exports used by the warp and profile reports.
PAIR_SHAPES = {BASE:SHAPES[BASE], "B16x16K2":[16,16,2]}
ALL_SHAPES = SHAPES | PAIR_SHAPES
MULTI_OUTPUT = {tag for tag,(_,_,k) in ALL_SHAPES.items() if k>1}
INHERITED = {"256x256":(54,0,2), "600x600":(26,3,2), "1024x1024":(58,0,1)}


def round_shapes(spec):
    pair = spec.get("shape_pair",False)
    require(type(pair) is bool,"shape_pair must be a boolean")
    return PAIR_SHAPES if pair else SHAPES


def parent(previous, size, steps, spec, win, checks):
    """Rebuild the layout selection from its own 5+10 logs before inheriting it."""
    folder = previous/size
    values = timing(folder,tuple(FORMATS),steps,spec["seed"])
    means = {tag:st.mean(v) for tag,v in values.items()}
    best = min(FORMATS,key=means.get)
    mask,layout,storage = INHERITED[size]
    env = expected(size,("archive",))["archive"] | {
        "FP_WENO3_FAST_ARITH":f"mask{mask}", SHARED_FLAG:str(layout)}
    plan = {t:env | {GLOBAL_FLAG:v} for t,v in FORMATS.items()}
    require(spec["fixed_masks"][size]==dict.fromkeys(FORMATS,mask)
            and spec["fixed_layouts"][size]==dict.fromkeys(FORMATS,layout)
            and spec["fixed_globals"][size]==GLOBALS and spec["plans"][size]==plan
            and spec["parents"][size]==dict.fromkeys(FORMATS,"G0") and GLOBALS[best]==storage
            and win["winner"]==best and win["env"]==plan[best] and set(win["mean_ms"])==set(FORMATS),
            size+" parent configuration or global layout winner differs")
    for tag,mean in means.items():
        match(win["mean_ms"],tag,mean,size+" parent mean")
    match(win,"speedup",means["G0"]/means[best],size+" parent")
    correctness(folder,tuple(FORMATS),steps,checks,None)
    global_log(folder/"logs"/f"{best}_check.log",size,best)
    trace = history(rows(folder/"logs"/f"{best}.trace"),steps,STOP)
    return best,plan[best],checks[size,best],trace


def shape_log(path, size, parent_tag, tag):
    global_log(path,size,parent_tag)
    bx,by,k = ALL_SHAPES[tag]
    lines = re.findall(r"(?m)^WENO_SHAPE .+$",path.read_text(encoding="utf-8"))
    require(lines==[f"WENO_SHAPE {bx}x{by} k={k}"],f"{path}: block or output count mismatch")


def strict_control(folder, steps, parent_tag, arms=ARMS):
    """This build has its own B16x16 reference. Never compare its bytes to Release."""
    size = folder.name
    data = rows(folder/"correctness.csv")
    checks = {(r["grid"],r["arm"]):r for r in data}
    require(len(data)==len(arms) and set(checks)=={(size,t) for t in arms},
            size+" incomplete or duplicate strict controls")
    correctness(folder,arms,steps,checks,None)
    shape_log(folder/"logs"/"initial.log",size,parent_tag,BASE)
    for tag in arms:
        shape_log(folder/"logs"/f"{tag}_check.log",size,parent_tag,tag)


def diagnostic(folder, tag, steps, r, ref, *, allowed=MULTI_OUTPUT):
    """Audit the contraction allowance only after all strict controls pass."""
    label = f"{folder.name} {tag}"
    log_ms(folder/"logs"/f"{tag}_check.log",folder.name,steps)
    require(tag in allowed and int(r["steps"])==steps and
            r["comparison"]=="controlled_contraction" and r["bitwise_state"]=="False"
            and re.fullmatch(r"[0-9a-f]{64}",r["state_sha256"])
            and r["state_sha256"]!=ref["state_sha256"] and
            r["correctness_pass"]==r["finite"]==r["periodic_conservation"]=="True"
            and min(number(r["min_rho"]),number(r["min_raw_pressure"]))>0,
            label+" invalid contraction diagnostic")
    budget = 512*EPS*steps
    match(r,"tolerance",budget,label)
    err = number(r["max_scaled_error"])
    require(0<=err<=budget,label+" scaled error exceeds the per-step bound")
    for k in ("mx","my","dt","time"):
        match(r,"trace_"+k+"_linf",0.,label)
    for k in VARIABLES:
        a,b,c = (number(r[k+"_"+metric]) for metric in ("l1","l2","linf"))
        require(0<=a<=b*(1+1e-9) and 0<=b<=c*(1+1e-9) and c>=0,
                label+" inconsistent "+k+" error norms")
    require(err<=max(number(r[k+"_linf"]) for k in VARIABLES),label+" inconsistent scaled error")
    for k in CONSERVED:
        delta = number(r[k+"_change"])
        start = number(r[k+"_integral"])-delta
        require(abs(delta)<=128*EPS*steps*max(1.,abs(start)) and
                math.isclose(start,number(ref[k+"_integral"])-number(ref[k+"_change"]),
                             rel_tol=1e-14,abs_tol=1e-15),label+" "+k+" conservation")


def verify_state(folder, steps, checks, parent_tag, ref, trace, arms=ARMS):
    size,logs = folder.name,folder/"logs"
    strict_control(folder.parent/"strict"/size,steps,parent_tag,arms)
    eligible = tuple(t for t in arms if checks[size,t]["bitwise_state"]==
                     checks[size,t]["bitwise_trace"]=="True")
    require(set(arms)-set(eligible)<=MULTI_OUTPUT,size+" non-bitwise single-output kernel")
    correctness(folder,eligible,steps,checks,None)
    shape_log(logs/"initial.log",size,parent_tag,BASE)
    local = folder/"correctness.csv"
    if local.exists():
        data = rows(local)
        require(len(data)==len(arms) and {r["arm"]:r for r in data}=={t:checks[size,t] for t in arms},
                size+" grid and round correctness exports differ")
    for tag in arms:
        shape_log(logs/f"{tag}_check.log",size,parent_tag,tag)
        r = checks[size,tag]
        label = f"{size} {tag}"
        require(r["bitwise_trace"]=="True" and
                history(rows(logs/f"{tag}.trace"),steps,STOP)==trace,
                label+" CFL history differs from parent")
        if tag not in eligible:
            diagnostic(folder,tag,steps,r,ref)
            continue
        require(r["state_sha256"]==ref["state_sha256"],label+" final state hash differs from parent")
        for key in ("min_rho","min_raw_pressure",*(v+"_integral" for v in CONSERVED),
                    *(v+"_change" for v in CONSERVED)):
            match(r,key,float(ref[key]),label+" parent")
    return eligible


def check_plan(spec, size, env):
    expected_shapes = round_shapes(spec)
    arms = tuple(expected_shapes)
    plan = {tag:env | {"FP_WENO3_FIXED_BLOCK":f"{bx}x{by}", "FP_WENO3_FIXED_OUTPUTS":str(k)}
            for tag,(bx,by,k) in expected_shapes.items()}
    require(tuple(spec["plans"][size])==arms and spec["plans"][size]==plan and
            spec["parents"][size]==dict.fromkeys(arms,BASE),size+" unexpected arms or flags")
    for key,value in zip(("fixed_masks","fixed_layouts","fixed_globals"),INHERITED[size]):
        settings = spec[key][size]
        require(settings==dict.fromkeys(arms,value) and all(type(x) is int for x in settings.values()),
                size+" inherited "+key)
    shapes = spec["fixed_shapes"][size]
    require(shapes==expected_shapes and all(type(v) is int for shape in shapes.values() for v in shape),
            size+" invalid block shapes or outputs")
    return plan


def audit(root, previous):
    spec,result = load(root/"plan.json"),load(root/"winners.json")
    prior,old = load(previous/"plan.json"),load(previous/"winners.json")
    protocol(spec)
    protocol(prior)
    shapes = round_shapes(spec)
    arms = tuple(shapes)
    require(re.fullmatch(r"[0-9a-f]{64}",spec["strict_sha256"])
            and spec["strict_sha256"]!=spec["current_sha256"],"invalid strict control binary")
    require(spec["device"]==result["device"]==prior["device"]==old["device"]
            and all(set(g)==set(GRIDS) for g in (spec["fixed_shapes"],spec["fixed_globals"],
                    spec["fixed_layouts"],prior["fixed_globals"],prior["fixed_layouts"],
                    result["grids"],old["grids"])),"device, CUDA version or grid set mismatch")
    refs = matrix(previous/"correctness.csv",tuple(FORMATS))
    checks = matrix(root/"correctness.csv",arms)
    summary = matrix(root/"summary.csv",arms)
    for size,(steps,_) in GRIDS.items():
        mask,layout,storage = INHERITED[size]
        selected,env,ref,trace = parent(previous,size,steps,prior,old["grids"][size],refs)
        plan = check_plan(spec,size,env)
        eligible = verify_state(root/size,steps,checks,selected,ref,trace,arms)
        values = timing(root/size,arms,steps,spec["seed"])
        means = {t:st.mean(v) for t,v in values.items()}
        win = result["grids"][size]
        require(set(win["mean_ms"])==set(arms),size+" missing winner timings")
        print(size,f"mask{mask} shared={layout} global={FORMATS[selected]}",
              "bx by outputs mean_ms median_ms std_ms speedup paired_wins eligibility")
        for tag,v in values.items():
            r = summary[size,tag]
            label = f"{size} {tag}"
            require(r["parent"]==BASE and int(r["mask"])==mask and int(r["layout"])==layout
                    and int(r["global_layout"])==storage and
                    [int(r[k]) for k in ("bx","by","outputs")]==shapes[tag],label+" summary flags")
            stats = dict(mean_ms=means[tag],std_ms=st.stdev(v),median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),speedup=means[BASE]/means[tag],
                         reduction_pct=100*(1-means[tag]/means[BASE]),
                         faster_than_base=sum(a<b for a,b in zip(v,values[BASE])))
            for key,x in stats.items():
                match(r,key,x,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,*shapes[tag],*(round(stats[k],6) for k in
                  ("mean_ms","median_ms","std_ms","speedup","faster_than_base")),
                  "bitwise" if tag in eligible else "diagnostic-only")
        best = min(eligible,key=means.get)
        require(win["winner"]==best and win["env"]==plan[best],size+" winner or flags mismatch")
        match(win,"speedup",means[BASE]/means[best],size)
        print("winner",best)
    count = len(GRIDS)*len(arms)
    print(f"PASS {count} configurations, {5*count} warmups, {10*count} timed runs, "
          "all strict controls bitwise, Release ranking limited to bitwise state and trajectory")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--previous",type=Path,required=True,help="Downloaded A08/A09 layout directory")
    args = p.parse_args()
    audit(args.round,args.previous)
