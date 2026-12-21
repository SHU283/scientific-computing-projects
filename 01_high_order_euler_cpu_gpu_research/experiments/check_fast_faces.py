#!/usr/bin/env python3
"""Offline audit of run_fast_faces.py. No executable or GPU access required."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shlex
import statistics as st

from check_hllc_group import CASE, GRIDS, load, match, number, require, rows
from eng_check import CONSERVED, EPS, VARIABLES, history
from run_fast_faces import ARCHIVE_SHA

TAGS = ("base", "weno", "rho", "both")
STOP = .0125


def matrix(path, arms):
    data = rows(path)
    indexed = {(r["grid"], r["arm"]): r for r in data}
    require(len(data) == len(indexed) and set(indexed) == {(g,t) for g in GRIDS for t in arms},
            f"{path}: missing, duplicate or unexpected grid/arm")
    return indexed


def expected(size, arms):
    large = size == "1024x1024"
    env = dict(FP_WENO3_TILE="faces", FP_WENO3_LAUNCH="stream", FP_WENO_FUSE_RK="0",
               FP_CUDA_CFL_MODE="stride_atomic" if large else "shuffle_atomic",
               FP_CUDA_CFL_ATOMIC="max", FP_CUDA_CFL_THREADS="512" if large else "256")
    if large:
        env["FP_CUDA_CFL_BLOCKS"] = "216"
    return {t:env if t=="archive" else env | {"FP_WENO3_FAST_ARITH":t} for t in arms}


def log_ms(path, size, steps):
    text = path.read_text(encoding="utf-8")
    fields = dict(re.findall(r"(?m)^([\w ]+?)\s*:\s*(.+?)\s*$",text))
    timed = re.findall(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)",text)
    require(len(timed)==1 and int(timed[0][1])==steps and number(timed[0][0])>0 and
            fields["backend"]=="cuda" and fields["method"]=="weno3" and fields["problem"]==CASE
            and fields["boundary"]=="periodic" and fields["grid"].replace(" ","")==size
            and number(fields["cfl"])==.4 and fields["output"]=="none"
            and int(fields["time steps"])==steps and fields["cuda 2D weno3 solver"]=="passed"
            and number(fields["final_time"])==number(fields["final time"])==(STOP if steps else 0.),
            f"{path}: solver log inconsistent")
    return number(timed[0][0])*1000


def correctness(folder, arms, steps, checks, reference):
    size, logs = folder.name, folder/"logs"
    log_ms(logs/"initial.log",size,0)
    first = checks[size,arms[0]]
    if reference is not None:
        old = [r for r in reference if r["case"]==CASE and r["n"]==size.split("x")[0]]
        require(old and all(r["bitwise"]=="True" and int(r["steps"])==steps and
                number(r["final_time"])==STOP and r["state_sha256"]==first["state_sha256"]
                for r in old), size+" OPT-01 state hash mismatch")
    for tag in arms:
        label = f"{size} {tag}"
        r = checks[size,tag]
        log_ms(logs/(tag+"_check.log"),size,steps)
        trace = history(rows(logs/(tag+".trace")),steps,STOP)
        if tag==arms[0]:
            baseline = trace
        same = r["state_sha256"]==first["state_sha256"]
        rounded = tag in ("weno","rho","both")
        budget = 512*EPS*steps if rounded else 0.
        require(int(r["steps"])==steps and re.fullmatch(r"[a-f0-9]{64}",r["state_sha256"])
                and r["correctness_pass"]==r["finite"]==r["periodic_conservation"]=="True"
                and min(number(r["min_rho"]),number(r["min_raw_pressure"]))>0
                and r["comparison"]==("reciprocal" if rounded else "bitwise")
                and r["bitwise_state"]==str(same) and r["bitwise_trace"]==str(trace==baseline)
                and (rounded or (same and trace==baseline)), label+" validation or hash")
        match(r,"tolerance",budget,label)
        err = number(r["max_scaled_error"])
        scaled = max(abs(x-y)/max(1.,abs(y)) for a,b in zip(trace,baseline) for x,y in zip(a,b))
        require(scaled<=err<=budget and (not same or err==scaled),label+" error bound")
        for j,k in enumerate(("mx","my","dt","time")):
            match(r,"trace_"+k+"_linf",max(abs(a[j]-b[j]) for a,b in zip(trace,baseline)),label)
        for k in VARIABLES:
            a,b,c = (number(r[k+"_"+m]) for m in ("l1","l2","linf"))
            require(0<=a<=b*(1+1e-9) and 0<=b<=c*(1+1e-9) and c>=0 and
                    (not same or c==0),label+" "+k+" error norms")
        for k in CONSERVED:
            delta = number(r[k+"_change"])
            start = number(r[k+"_integral"])-delta
            require(abs(delta)<=128*EPS*steps*max(1.,abs(start)) and
                    math.isclose(start,number(first[k+"_integral"])-number(first[k+"_change"]),
                                 rel_tol=1e-14,abs_tol=1e-15),label+" "+k+" conservation")
        if same:
            for k in ("min_rho","min_raw_pressure",*(v+"_integral" for v in CONSERVED)):
                match(r,k,number(first[k]),label)


def timing(folder, arms, steps, seed):
    size = folder.name
    data = rows(folder/"samples.csv")
    require(len(data)==15*len(arms),size+" incomplete sample count")
    rng, order = random.Random(seed), list(arms)
    values = {t:[] for t in arms}
    for sample in range(-5,10):
        rng.shuffle(order)
        group = [r for r in data if int(r["sample"])==sample]
        require(len(group)==len(arms),f"{size} sample {sample} incomplete")
        for pos,r in enumerate(sorted(group,key=lambda r:int(r["position"]))):
            tag = order[pos]
            label = f"{size} {tag} sample {sample}"
            require(int(r["position"])==pos and r["arm"]==tag and r["grid"]==size and
                    r["warmup"]==str(sample<0) and int(r["steps"])==steps and
                    0<number(r["solver_ms"])<=number(r["process_ms"]),label+" order or workload")
            elapsed = log_ms(folder/"logs"/f"{tag}_{sample}.log",size,steps)
            match(r,"solver_ms",elapsed,label)
            if sample>=0:
                values[tag].append(elapsed)
    return values


def signature(out, env, spec, overrides):
    from profile_fast_faces import NAME
    from profile_weno_group import METRICS
    size = out.parent.name
    tool = out.name.split("-")[0]
    config = (out/"config.txt").read_text(encoding="utf-8")
    lines = config.splitlines()
    actual = shlex.split(lines[-1])
    n = size.split("x")[0]
    params = ["--method=weno3","--backend=cuda",f"--nx={n}",f"--ny={n}","--problem="+CASE,
              "--boundary=periodic","--final_time=0.0125","--cfl=0.4","--output=none"]
    flags = env | {"FP_OPT_PRINT":"1"}
    require(lines[:-1]==[f"{k}={v}" for k,v in sorted(flags.items())] and actual[1:]==params,
            f"{out} profiler environment or arguments")
    cmd = shlex.split((out/"commands.log").read_text(encoding="utf-8").splitlines()[1])
    prefix = (["nsys","profile","--sample=none","--trace=cuda","--cuda-graph-trace=node",
               "--cpuctxsw=none","-o"] if tool=="nsys" else
              ["ncu","--set","full","--metrics",",".join(METRICS),"--kernel-name","regex:"+NAME,
               "--launch-skip","6","--launch-count","1","-o"])
    leaf = "trace" if tool=="nsys" else "kernel"
    require(cmd[:len(prefix)]==prefix and cmd[len(prefix)+1:]==actual and
            cmd[len(prefix)].endswith(f"/{size}/{out.name}/{leaf}"),f"{out} profiler command")
    marker, gpu = load(out/"SUCCESS.json"), load(out/"gpu.json")
    digest = spec["current_sha256"]
    material = [config,cmd,gpu,digest,*overrides]
    sha = hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest()
    require(gpu==spec["device"] and marker==dict(signature=sha,binary_sha256=digest)
            and not (out/"FAILED.json").exists(),f"{out} device, binary or signature mismatch")
    files = ("kernels.json","nsys.json") if tool=="nsys" else ("roofline.json","raw.csv","sections.csv")
    require(all((out/f).stat().st_size>0 for f in files),f"{out} empty export")


def profiles(root, spec, overrides):
    from profile_fast_faces import ncu_stats, nsys_stats
    status = load(root/"profile_status.json")
    jobs = {(s,t,k) for s in GRIDS for t in TAGS for k in ("nsys","ncu")}
    require(len(status)==len(jobs) and {(r["grid"],r["arm"],r["tool"]) for r in status
            if r["status"] in ("completed","skipped")}==jobs,"incomplete profile matrix")
    for (size,tag),r in matrix(root/"profile-summary.csv",TAGS).items():
        folder = root/size
        label = f"{size} {tag}"
        for tool in ("nsys","ncu"):
            signature(folder/(tool+"-"+tag),spec["plans"][size][tag],spec,overrides)
        ncu = folder/("ncu-"+tag)
        data = nsys_stats(folder/("nsys-"+tag),size,tag) | ncu_stats(ncu,size,tag)
        roof = load(ncu/"roofline.json")
        require(r["status"]=="completed" and data["nsys_calls"]==3*GRIDS[size][0] and
                data["nsys_kernel_name"]==data["kernel_name"]==roof["kernel_name"]
                and min(data["nsys_ms"],data["ncu_us"])>0,label+" kernel or profile status")
        match(data,"nsys_mean_us",data["nsys_ms"]*1000/data["nsys_calls"],label)
        lines = (ncu/"raw.csv").read_text(encoding="utf-8").splitlines()
        i = next(i for i,l in enumerate(lines) if "Kernel Name" in l and "ID" in l)
        raw = next(x for x in csv.DictReader(lines[i:]) if x.get("Kernel Name"))
        ops = sum(m*number(raw["smsp__sass_thread_inst_executed_op_"+op+"_pred_on.sum"].replace(",",""))
                  for op,m in (("dadd",1),("dmul",1),("dfma",2)))
        match(roof,"fp64_ops",ops,label)
        for key,val in data.items():
            if isinstance(val,str):
                require(r[key]==val,label+" "+key)
            else:
                match(r,key,val,label)


def audit(root, reference=None, with_profiles=False, overrides=(None,None,None)):
    spec, result = load(root/"plan.json"), load(root/"winners.json")
    require(spec["archive_sha256"] in (None,ARCHIVE_SHA) and
            re.fullmatch(r"[0-9a-f]{64}",spec["current_sha256"]) and
            spec["statistic"]=="mean" and (spec["warmup"],spec["repeats"])==(5,10)
            and spec["case"]==CASE and spec["final_time"]==STOP and type(spec["seed"]) is int
            and spec["device"]==result["device"] and spec["device"]["gpu_name"]
            and set(spec["plans"])==set(result["grids"])==set(GRIDS),"protocol or device mismatch")
    arms = ("archive",*TAGS) if spec["archive_sha256"] else TAGS
    checks, summary = (matrix(root/name,arms) for name in ("correctness.csv","summary.csv"))
    old = rows(reference) if reference else None
    for size,(steps,_) in GRIDS.items():
        plan, win = spec["plans"][size],result["grids"][size]
        require(plan==expected(size,arms) and set(win["mean_ms"])==set(arms),size+" inheritance")
        correctness(root/size,arms,steps,checks,old)
        values = timing(root/size,arms,steps,spec["seed"])
        means = {tag:st.mean(v) for tag,v in values.items()}
        print(size,"mean_ms median_ms speedup paired_wins max_scaled_error")
        for tag,v in values.items():
            label = f"{size} {tag}"
            stats = dict(mean_ms=means[tag],median_ms=st.median(v),std_ms=st.stdev(v),
                         min_ms=min(v),max_ms=max(v),speedup=means["base"]/means[tag],
                         reduction_pct=100*(1-means[tag]/means["base"]),
                         faster_than_base=sum(a<b for a,b in zip(v,values["base"])))
            for key,val in stats.items():
                match(summary[size,tag],key,val,label)
            match(win["mean_ms"],tag,means[tag],label)
            print(tag,*(round(stats[k],6) for k in ("mean_ms","median_ms","speedup","faster_than_base")),
                  checks[size,tag]["max_scaled_error"])
        best = min(TAGS,key=means.get)  # The archived binary is a control, never a deployable winner.
        require(win["winner"]==best and win["env"]==plan[best],size+" winner or inherited flags")
        match(win,"speedup",means["base"]/means[best],size)
        print("winner",best)
    if with_profiles:
        profiles(root,spec,overrides)
    count = len(arms)*len(GRIDS)
    print(f"PASS {count} configurations, {5*count} warmups, {10*count} timed runs"
          + (", OPT-01 reference hashes" if old else "") + (", 24 profiles" if with_profiles else ""))
    print("CFL traces recomputed. Final field hashes and error reports checked against saved records."
          " Raw final fields are not retained by the runner.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    p.add_argument("--reference",type=Path,help="Original OPT-01 atomic_ext/check/correctness.csv")
    p.add_argument("--profiles",action="store_true")
    for key in ("cuda-visible-devices","fp64-gflops","dram-gbs"):
        p.add_argument("--"+key,help="Original profiler environment value, if set")
    args = p.parse_args()
    audit(args.round,args.reference,args.profiles,(args.cuda_visible_devices,args.fp64_gflops,args.dram_gbs))
