#!/usr/bin/env python3
"""Audit the fixed-faces WENO/HLLC matrix or its paired A06 follow-up offline."""
import argparse
import math
from pathlib import Path
import re
import statistics as st

from check_fast_faces import (CASE, GRIDS, STOP, correctness, expected, load, log_ms,
                              match, matrix, number, require, rows, timing)
from eng_check import CONSERVED, EPS, VARIABLES, history

WENO = tuple(f"W{i}" for i in range(4))
HLLC = ("W2", *(f"H{i}" for i in range(1,8)))
FULL = (*WENO, *HLLC[1:], "LifeOld")
PAIR = ("Current","Trial")


def old_parent(size):
    return "H3" if size=="256x256" else "H2"


def design(size, prior=None):
    masks = {t:i for i,t in enumerate(WENO)}
    masks.update({t:2+4*i for i,t in enumerate(HLLC)})
    if prior is not None:
        winner = prior["grids"][size]["winner"]
        require(winner in HLLC,size+" invalid HLLC parent")
        masks = {"Current":masks[winner],"Trial":masks[winner]+32}
        parents = dict.fromkeys(PAIR,"Current")
    else:
        old = old_parent(size)
        masks["LifeOld"] = masks[old]+32
        parents = {**dict.fromkeys(WENO,"W0"), **dict.fromkeys(HLLC[1:],"W2"), "LifeOld":old}
    base = expected(size,("archive",))["archive"]
    plan = {t:base | {"FP_WENO3_FAST_ARITH":f"mask{m}"} for t,m in masks.items()}
    if prior is not None:
        require(prior["grids"][size]["env"]==plan["Current"],size+" HLLC parent flags")
    return masks,parents,plan


def dispatch(path, size, mask):
    text = path.read_text(encoding="utf-8")
    flags = expected(size,("archive",))["archive"]
    line = (f"WENO_CFL mode={flags['FP_CUDA_CFL_MODE']} native_max=1 "
            f"threads={flags['FP_CUDA_CFL_THREADS']} blocks={GRIDS[size][1]}")
    require(re.findall(r"(?m)^WENO_FIXED .+$",text)==[f"WENO_FIXED mask{mask} faces=1 split=1"]
            and re.findall(r"(?m)^WENO_CFL .+$",text)==[line]
            and re.search(r"(?m)^WENO_OPT .* mask=0 fused=0 engine=0$",text),
            f"{path} unexpected fixed kernel or CFL dispatch")


def states(logs, size, steps, data, masks, strict=False):
    """Compare recorded field metrics, trajectories and hashes with this build's own W0."""
    first = data["W0"]
    dispatch(logs/"initial.log",size,0)
    baseline = history(rows(logs/"W0.trace"),steps,STOP)
    for tag,r in data.items():
        label = f"{logs} {tag}"
        log_ms(logs/(tag+"_check.log"),size,steps)
        dispatch(logs/(tag+"_check.log"),size,masks[tag])
        trace = history(rows(logs/(tag+".trace")),steps,STOP)
        mode = r["comparison"]
        if strict or tag=="W0":
            allowed = ("bitwise",)
        elif tag=="W1":
            # The caller has already proved that the strict W0/W1 controls agree.
            allowed = ("bitwise","controlled_contraction")
            if "strict_control_pass" in r and mode=="controlled_contraction":
                require(r["strict_control_pass"]=="True",label+" failed strict control")
        else:
            allowed = ("reciprocal",)
        same = r["state_sha256"]==first["state_sha256"]
        require(r["grid"]==size and int(r["steps"])==steps and mode in allowed and
                re.fullmatch(r"[a-f0-9]{64}",r["state_sha256"]) and
                r["bitwise_state"]==str(same) and r["bitwise_trace"]==str(trace==baseline)
                and (mode!="bitwise" or (same and trace==baseline)) and
                r["correctness_pass"]==r["finite"]==r["periodic_conservation"]=="True"
                and min(number(r["min_rho"]),number(r["min_raw_pressure"]))>0,
                label+" invalid state, comparison mode or hash")
        budget = 0. if mode=="bitwise" else 512*EPS*steps
        match(r,"tolerance",budget,label)
        scaled = max(abs(x-y)/max(1.,abs(y)) for a,b in zip(trace,baseline) for x,y in zip(a,b))
        err = number(r["max_scaled_error"])
        require(scaled<=err<=budget and (not same or scaled==err),label+" error gate")
        for j,k in enumerate(("mx","my","dt","time")):
            match(r,"trace_"+k+"_linf",max(abs(a[j]-b[j]) for a,b in zip(trace,baseline)),label)
        for k in VARIABLES:
            a,b,c = (number(r[k+"_"+metric]) for metric in ("l1","l2","linf"))
            require(0<=a<=b*(1+1e-9) and 0<=b<=c*(1+1e-9) and c>=0 and (not same or c==0),
                    label+" "+k+" error norms")
        for k in CONSERVED:
            delta = number(r[k+"_change"])
            start = number(r[k+"_integral"])-delta
            require(abs(delta)<=128*EPS*steps*max(1.,abs(start)) and
                    math.isclose(start,number(first[k+"_integral"])-number(first[k+"_change"]),
                                 rel_tol=1e-14,abs_tol=1e-15),label+" "+k+" conservation")
        if same:
            for k in ("min_rho","min_raw_pressure",*(v+"_integral" for v in CONSERVED)):
                match(r,k,number(first[k]),label)


def verify_state(folder, steps, checks, reference, masks, pair):
    size = folder.name
    # The optional OPT-01 hash applies to the default binary, never the strict build.
    correctness(folder,("W0",),steps,checks,reference)
    local = rows(folder/"correctness.csv")
    group = {t:r for (g,t),r in checks.items() if g==size}
    require(len(local)==len(group) and {r["arm"]:r for r in local}==group,
            size+" grid and consolidated correctness differ")
    if not pair:
        sub = folder/"strict"
        strict = rows(sub/"correctness.csv")
        require(len(strict)==2 and {r["arm"] for r in strict}=={"W0","W1"},size+" strict control set")
        log_ms(sub/"logs"/"initial.log",size,0)
        states(sub/"logs",size,steps,{r["arm"]:r for r in strict},masks,strict=True)
    states(folder/"logs",size,steps,group,{"W0":0}|masks)


def selected_rows(path, grids, arms):
    if set(grids)==set(GRIDS):
        return matrix(path,arms)
    if not grids and not path.exists():
        return {}
    data = rows(path)
    indexed = {(r["grid"],r["arm"]):r for r in data}
    require(len(data)==len(indexed) and set(indexed)=={(s,t) for s in grids for t in arms},
            f"{path}: duplicates, missing arms or unexpected grids")
    return indexed


def reused(size, win, prior):
    chosen = old_parent(size)
    means = prior["grids"][size]["mean_ms"]
    best = min((chosen,"LifeOld"),key=means.get)
    plan = design(size)[2]
    require(win["winner"]==best and win["env"]==plan[best] and win["inherited"] is True and
            set(win["mean_ms"])==set(means),size+" reused pair")
    match(win,"speedup",means[chosen]/means[best],size+" reused speedup")
    for tag in win["mean_ms"]:
        match(win["mean_ms"],tag,means[tag],size+" reused mean")
    print(size,"reused",chosen,"vs LifeOld, winner",best)


def audit(root, reference=None, previous=None):
    spec,result = load(root/"plan.json"),load(root/"winners.json")
    pair = previous is not None
    arms = PAIR if pair else FULL
    require(spec["statistic"]=="mean" and (spec["warmup"],spec["repeats"])==(5,10)
            and spec["case"]==CASE and spec["final_time"]==STOP and type(spec["seed"]) is int
            and not spec.get("archive_sha256") and re.fullmatch(r"[0-9a-f]{64}",spec["current_sha256"])
            and spec["device"]==result["device"] and spec["device"]["gpu_name"]
            and re.fullmatch(r"[0-9a-f]{64}",spec["strict_sha256"])
            and spec["strict_sha256"]!=spec["current_sha256"] and bool(spec["previous"])==pair
            and set(spec["plans"])==set(spec["fixed_masks"])==set(spec["parents"])
            and set(result["grids"])==set(GRIDS),
            "invalid fixed-tile protocol or device")
    prior = audit(previous,reference) if pair else None
    grids = {s for s in GRIDS if not pair or prior["grids"][s]["winner"]!=old_parent(s)}
    require(set(spec["plans"])==grids,"wrong grid set for this round")
    if pair:
        require(prior["device"]==spec["device"] and
                spec["current_sha256"]==load(previous/"plan.json")["current_sha256"],
                "different device or executable from parent experiment")
    ref = rows(reference) if reference else None
    checks = selected_rows(root/"correctness.csv",grids,("W0",*PAIR) if pair else FULL)
    summary = selected_rows(root/"summary.csv",grids,arms)
    for size,(steps,_) in GRIDS.items():
        if size not in grids:
            reused(size,result["grids"][size],prior)
            continue
        masks,parents,plan = design(size,prior)
        group,win = spec["plans"][size],result["grids"][size]
        require(spec["fixed_masks"][size]==masks and all(type(m) is int for m in spec["fixed_masks"][size].values())
                and group==plan and tuple(group)==arms and spec["parents"][size]==parents
                and set(win["mean_ms"])==set(arms),size+" flags, masks, parents or coverage")
        verify_state(root/size,steps,checks,ref,masks,pair)
        values = timing(root/size,tuple(group),steps,spec["seed"])
        means = {tag:st.mean(v) for tag,v in values.items()}
        print(size,"mask parent mean_ms median_ms speedup paired_wins max_scaled_error")
        for tag in arms:
            label = f"{size} {tag}"
            parent = parents[tag]
            r,v = summary[size,tag],values[tag]
            require(r["parent"]==parent and int(r["mask"])==masks[tag],label+" parent/mask")
            stats = dict(mean_ms=means[tag],std_ms=st.stdev(v),median_ms=st.median(v),
                         min_ms=min(v),max_ms=max(v),speedup=means[parent]/means[tag],
                         reduction_pct=100*(1-means[tag]/means[parent]),
                         faster_than_base=sum(a<b for a,b in zip(v,values[parent])))
            for key,val in stats.items():
                match(r,key,val,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,masks[tag],parent,*(round(stats[k],6) for k in
                  ("mean_ms","median_ms","speedup","faster_than_base")),checks[size,tag]["max_scaled_error"])
        if not pair:
            require(win["weno_winner"]==min(WENO,key=means.get),size+" WENO winner")
        best = min(PAIR if pair else HLLC,key=means.get)
        require(win["winner"]==best and win["env"]==plan[best] and not win.get("inherited",False),
                size+" winner or winner flags")
        match(win,"speedup",means["Current" if pair else "W2"]/means[best],size)
        print("winner",best)
    count = len(arms)*len(grids)
    print(f"PASS {count} configurations, {5*count} warmups and {10*count} timed runs"
          + (", OPT-01 W0 hashes" if ref else "") + ("" if pair else ", strict W0/W1 controls"))
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--reference",type=Path,help="Original OPT-01 atomic_ext/check/correctness.csv")
    p.add_argument("--previous",type=Path,help="For a paired A06 round, supply its first-round directory")
    args = p.parse_args()
    audit(args.round,args.reference,args.previous)
