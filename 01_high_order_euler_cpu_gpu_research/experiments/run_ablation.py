#!/usr/bin/env python3
"""Validated WENO-3 solver ablations. Use --plan-only before running a large design."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys

from cfl_opt01 import ROOT, CASES, run, read_trace
from eng_check import history, Reference
from eng_plans import design

NA = "N/A"
WARMUP = 5
REPEATS = 10
STATISTIC = "mean"
ALL_CASES = CASES + ("constant",)
FULL = ["1x1","7x3","33x31","256x256","600x600","1024x1024"]
COUNTERS = ("registers_per_thread","shared_memory_bytes","spill_load_bytes",
            "spill_store_bytes","dram_read_bytes","dram_write_bytes","achieved_occupancy")
DURATIONS = ("kernel_time_ms","cfl_time_ms","spatial_time_ms","rk_time_ms",
             "fused_time_ms","event_step_ms","event_solver_ms")


def event_totals(events,steps,env):
    """Diagnostic elapsed totals. Never add nested solver/step spans to child spans."""
    result=dict.fromkeys(DURATIONS,NA)
    def elapsed(names):
        durations=[]
        for name in names:
            values=[float(e["ms"]) for e in events if e["kernel"]==name]
            if len(values)!=(1 if name=="solver" else steps):
                return NA
            durations.extend(values)
        return math.fsum(durations)
    result["event_step_ms"]=elapsed(["step"])
    result["event_solver_ms"]=elapsed(["solver"])
    if env.get("FP_OPT_CFL_FUSION","off")=="off":
        result["cfl_time_ms"]=elapsed(["cfl"])
    if env.get("FP_WENO_FUSE_RK")=="1":
        names={"0":["fused1","fused2","fused3"],"1":["temporal12","fused3"],"2":["temporal123"]}
        result["fused_time_ms"]=elapsed(names[env.get("FP_OPT_TEMPORAL","0")])
    else:
        result["spatial_time_ms"]=elapsed(["rhs1","rhs2","rhs3"])
        result["rk_time_ms"]=elapsed(["rk1","rk2","rk3"])
    return result


def put(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=str)+"\n", encoding="utf-8")


def write(path, rows, empty=()):
    fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else list(empty)
    with path.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields,restval=NA)
        w.writeheader()
        w.writerows(rows)


def stats(v):
    q = statistics.quantiles(v,n=20,method="inclusive") if len(v)>1 else v
    mean=statistics.mean(v)
    return dict(repeats=len(v), solver_time_ms=mean, statistic=STATISTIC,
                mean_ms=mean, median_ms=statistics.median(v), std_ms=statistics.stdev(v) if len(v)>1 else NA,
                min_ms=min(v),max_ms=max(v),p05_ms=q[0],p95_ms=q[-1])


def report(out, summary):
    if not summary:
        return
    lines = ["# WENO-3 求解器消融实验", "",
             "下表给出未插桩求解器的算术平均耗时，排除预热并保留全部正式样本。加速比为同批父配置均值除以当前均值。",
             "","![求解器平均时间](solver.svg)","",
             "| 算例 | 网格 | 版本 | 父配置 | 耗时 ms | 最小–最大 ms | 加速比 |",
             "|---|---|---|---|---:|---:|---:|"]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{40+24*len(summary)}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="monospace" font-size="13" fill="#17334B">',
           '<text x="10" y="20">FP64 / Solver mean (ms)     Longer bar = longer duration</text>']
    peak = max(r["solver_time_ms"] for r in summary)
    for i,r in enumerate(summary):
        ms,tag = r["solver_time_ms"],r["experiment_id"]
        lines.append(f"| {r['problem']} | {r['grid_size']} | {tag} | {r['parent_config']} | "
                     f"{ms:.5f} | {r['min_ms']:.5f}–{r['max_ms']:.5f} | {r['speedup']:.4f}× |")
        y = 44+24*i
        color = "#768DA1" if tag in ("B1","E0") else "#087E80"
        caption = html.escape(f"{r['problem']} / {r['grid_size']} / {tag}")
        svg += [f'<text x="10" y="{y}">{caption}</text>',
                f'<rect x="420" y="{y-12}" width="{365*ms/peak:.2f}" height="14" fill="{color}"/>',
                f'<text x="798" y="{y}">{ms:.5f}</text>']
    (out/"solver.svg").write_text("\n".join(svg+["</g></svg>"]),encoding="utf-8")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=("single","quick","all","cumulative","loo","interaction",
                                      "convergence","custom"), default="quick")
    p.add_argument("--plan",type=Path,help="JSON list of {id, parent, env}, optionally build/optimization")
    p.add_argument("--ids",nargs="+",help="Add all required parents automatically")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--full-check",action="store_true",help="All six grids, all cases, validation only")
    p.add_argument("--events",action="store_true",help="Collect separate diagnostic runs on supported engine paths")
    p.add_argument("--sizes",nargs="+")
    p.add_argument("--cases",nargs="+",choices=ALL_CASES)
    p.add_argument("--final-time",type=float)
    p.add_argument("--warmup",type=int,default=WARMUP)
    p.add_argument("--repeats",type=int,default=REPEATS)
    p.add_argument("--seed",type=int,default=1701)
    p.add_argument("--output",type=Path)
    p.add_argument("--build-dir",type=Path,default=ROOT/"build-engineering")
    p.add_argument("--fma-control-dir",type=Path,help="Verify identical designs under FP_STRICT_FP=ON before admitting FMA roundoff")
    p.add_argument("--fma-reg-control-dir",type=Path,action="append",default=[],
                   help="Matching FP_STRICT_FP build for each --reg-build-dir")
    p.add_argument("--legacy-exe",type=Path)
    p.add_argument("--reg-build-dir",type=Path,action="append",default=[])
    return p


def params(args):
    if args.fma_reg_control_dir and not args.fma_control_dir:
        raise ValueError("--fma-reg-control-dir needs --fma-control-dir")
    if args.fma_control_dir and len(args.reg_build_dir)!=len(args.fma_reg_control_dir):
        raise ValueError("Provide one --fma-reg-control-dir per --reg-build-dir")
    if args.full_check:
        if args.sizes or args.cases or args.suite=="convergence":
            raise ValueError("--full-check sets all grids and cases")
        args.sizes,args.cases,args.check_only=FULL,ALL_CASES,True
    if args.suite=="convergence":
        args.cases,args.check_only=(CASES[0],),True
        args.sizes=args.sizes or ["32x32","64x64","128x128"]
    if args.suite=="custom" and not args.plan:
        raise ValueError("--suite custom requires --plan")
    args.sizes=args.sizes or (FULL[:3] if args.suite=="quick" else ["600x600"])
    args.cases=args.cases or [CASES[0]]
    if len(set(args.sizes))!=len(args.sizes) or len(set(args.cases))!=len(args.cases):
        raise ValueError("Duplicate size or case")
    if args.repeats<1 or args.warmup<0 or (args.final_time is not None and not 0<args.final_time<math.inf):
        raise ValueError("Invalid repeats, warmup, or final time")
    for size in args.sizes:
        if not re.fullmatch(r"[1-9]\d*x[1-9]\d*",size):
            raise ValueError("Use positive NxM dimensions, e.g. 33x31")
    if args.suite=="convergence":
        dims=[tuple(map(int,s.split("x"))) for s in args.sizes]
        if len(dims)<3 or any(n!=m for n,m in dims) or any(b<=a for a,b in zip(dims,dims[1:])):
            raise ValueError("Convergence requires >=3 strictly increasing square sizes")
    return args


def clean_env():
    return {k:v for k,v in os.environ.items() if not k.startswith("FP_")}


def gpu_info(build):
    return json.loads(subprocess.check_output([str((build/"gpu_info").resolve())],
                                              env=clean_env(),text=True))


def check_convergence(out, checks):
    results=[]
    orders={}
    for row in checks:
        tag=row["experiment_id"]
        n=int(row["grid_size"].split("x")[0])
        l1=row["density_exact_l1"]
        if not isinstance(l1,float) or not 0<l1<math.inf:
            raise ValueError("Convergence requires positive Gaussian density errors")
        if tag in orders:
            prev,error=orders[tag]
            order=math.log(error/l1)/math.log(n/prev)
            ref=next((r["order"] for r in results if r["experiment_id"]=="B1" and r["n"]==n),order)
            ok=order>0 and abs(order-ref)<=0.05
            results.append(dict(experiment_id=tag,n=n,l1=l1,order=order,B1_order=ref,passed=ok))
        orders[tag]=(n,l1)
    write(out/"convergence.csv",results)
    if not all(r["passed"] for r in results):
        raise ValueError("Gaussian order differs from B1 or error did not decrease")


def cache(build):
    path=build/"CMakeCache.txt"
    entries=dict(re.findall(r"^(\w+):\w+=(.*)$",path.read_text(),re.M))
    keys=("CMAKE_BUILD_TYPE","CMAKE_CUDA_ARCHITECTURES","FP_ENABLE_CUDA","FP_STRICT_FP",
          "FP_LAUNCH_BOUNDS","FP_MAX_REGISTERS","FP_NOINLINE","CMAKE_CUDA_FLAGS","CMAKE_CUDA_FLAGS_RELEASE")
    return {k:entries.get(k,"OFF" if k=="FP_STRICT_FP" else "") for k in keys}


def control(args, plan, out, device):
    if not args.fma_control_dir:
        return set()
    ctrl=argparse.Namespace(**vars(args))
    ctrl.build_dir,ctrl.reg_build_dir=args.fma_control_dir,args.fma_reg_control_dir
    ctrl.output,ctrl.check_only,ctrl.events=out/"strict",True,False
    ctrl.fma_control_dir,ctrl.fma_reg_control_dir=None,[]
    settings=[]
    for normal,strict in zip([args.build_dir,*args.reg_build_dir],[ctrl.build_dir,*ctrl.reg_build_dir]):
        a,b=cache(normal),cache(strict)
        if (b["FP_STRICT_FP"]!="ON" or a["FP_STRICT_FP"]!="OFF" or b["FP_ENABLE_CUDA"]!="ON"
                or (a | {"FP_STRICT_FP":"ON"})!=b):
            raise ValueError(f"Expected matched CUDA settings and FP_STRICT_FP OFF/ON: {a}, {b}")
        settings.append(dict(normal=a,strict=b))
    if gpu_info(ctrl.build_dir)!=device:
        raise ValueError("GPU properties, runtime or toolkit differ between control and measured builds")
    subset={k:v for k,v in plan.items() if v["build"]!="legacy" and not any(
        v["env"].get("FP_OPT_"+n+"_RECIPROCAL")=="1" for n in ("WENO","HLLC"))}
    if any(r["parent"] and r["parent"] not in subset for r in subset.values()):
        raise ValueError("A contraction control must also have a strict parent")
    ctrl.output.mkdir()
    run_design(ctrl,subset,ctrl.output,device,set())
    checkfile=ctrl.output/"correctness.csv"
    with checkfile.open() as f:
        verified={(r["experiment_id"],r["problem"],r["grid_size"]) for r in csv.DictReader(f)
                  if r["bitwise_state"]==r["bitwise_trace"]==r["correctness_pass"]=="True"}
    expected={(k,case,size) for k in subset for case in args.cases for size in args.sizes}
    if verified!=expected:
        raise ValueError("Missing verified FP_STRICT_FP reference for contraction-sensitive configurations")
    put(out/"fma_control.json",dict(settings=settings,verified=sorted(verified),
        strict_checks_sha256=hashlib.sha256(checkfile.read_bytes()).hexdigest()))
    return verified


def execute(args, plan, out, device=None):
    out.mkdir(parents=True,exist_ok=False)
    try:
        device=device or gpu_info(args.build_dir)
        verified=control(args,plan,out,device)
        return run_design(args,plan,out,device,verified)
    except Exception as err:
        put(out/"FAILED.json",dict(error=str(err),message="Incomplete experiment. Do not rank partial samples."))
        raise


def run_design(args,plan,out,device,verified):
    exe = {"main":(args.build_dir/"final_project").resolve()}
    if args.legacy_exe:
        exe["legacy"]=args.legacy_exe.resolve()
    for i,b in enumerate(args.reg_build_dir):
        exe[f"reg{i}"]=(b/"final_project").resolve()
    used={v["build"] for v in plan.values()}
    if not used.issubset(exe):
        raise ValueError("Missing executable mapping: "+str(used-set(exe)))
    gpu=device["gpu_name"]
    options={k:cache(v.parent) for k,v in exe.items()
             if k in used and (v.parent/"CMakeCache.txt").exists()}
    for key in used:
        if not key.startswith("reg"):
            continue
        if "main" not in options or key not in options:
            raise ValueError("Alternate compiler builds require both CMake caches")
        ignored={"FP_MAX_REGISTERS","FP_LAUNCH_BOUNDS","FP_NOINLINE"}
        if any(x not in ignored and options["main"][x]!=options[key][x] for x in options["main"]):
            raise ValueError("Register controls must use matching CUDA settings and contraction mode")
    put(out/"environment.json",dict(**device,platform=platform.platform(),
        compiler_settings=options,
        visible=os.environ.get("CUDA_VISIBLE_DEVICES"),python=sys.version,
        executables={k:dict(path=v,sha256=hashlib.sha256(v.read_bytes()).hexdigest())
                     for k,v in exe.items() if k in used}))
    put(out/"config.json",dict(args=vars(args),experiments=plan))
    rng=random.Random(args.seed)
    checks,samples,summary,kernels,skipped=[],[],[],[],[]
    logs=out/"logs"
    logs.mkdir()
    for name,fields in [("samples",("experiment_id","sample","solver_time_ms")),
                        ("summary",("experiment_id","solver_time_ms","speedup")),
                        ("correctness",("experiment_id","correctness_pass")),
                        ("kernel_stats",("experiment_id","kernel","kernel_time_ms",*COUNTERS))]:
        write(out/(name+".csv"),[],fields)
    for case in args.cases:
        constant=case=="constant"
        problem=CASES[0] if constant else case
        stop=args.final_time or (.0125 if problem==CASES[0] else .0005)
        for size in args.sizes:
            nx,ny=map(int,size.split("x"))
            active=dict(plan)
            for tag,item in plan.items():
                if constant and item["build"]=="legacy":
                    skipped.append(dict(experiment_id=tag,problem=case,grid_size=size,
                                        reason="Constant-field injection is not in the legacy binary"))
                    del active[tag]
                elif item["parent"] and item["parent"] not in active:
                    raise ValueError("Unavailable parent for "+tag)
            if skipped:
                write(out/"skipped.csv",skipped)
            if not active:
                continue
            stem=case+"_"+size+"_"
            def meta(tag):
                item=active[tag]
                return dict(experiment_id=tag,baseline_id="B1",parent_config=item.get("timing_parent") or item["parent"] or "B1",
                            optimization=item["optimization"],gpu_name=gpu,grid_size=size,problem=case,
                            block_shape=item["env"].get("FP_OPT_BLOCK_SHAPE","16x16"),
                            precision="FP64",final_time=stop)
            def invoke(tag, suffix, flags=None, csv_path="none", end=stop):
                name=stem+tag+"_"+suffix
                cfg=active[tag]
                env=clean_env() | cfg["env"] | {"FP_CUDA_TIMING":"1"}
                if constant:
                    env["FP_OPT_CONSTANT"]="1"
                return run(exe[cfg["build"]],logs,name,problem,nx,ny,end,env | (flags or {}),csv_path)
            initial_path=logs/(stem+"initial.bin")
            invoke("B1","initial",dict(FP_CUDA_CFL_STATE=str(initial_path)),end=0.)
            initial=initial_path.read_bytes()
            initial_path.unlink()
            if len(initial)!=nx*ny*32:
                raise ValueError("Initial mesh size mismatch")
            legacy=any(v["build"]=="legacy" for v in active.values())
            expected={}
            resources={tag:dict.fromkeys(COUNTERS,NA) for tag in active}
            diagnostic_totals={tag:dict.fromkeys(DURATIONS,NA) for tag in active}
            ref_csv=logs/(stem+"B1.csv")
            for tag,item in active.items():
                label=stem+tag
                fields=meta(tag)
                try:
                    if item["build"]=="legacy":
                        target=logs/(label+".csv")
                        _,steps,_=invoke(tag,"check",csv_path=target)
                        equal=ref_csv.read_bytes()==target.read_bytes()
                        fields.update(steps=steps,comparison="legacy_csv",csv_identical=equal,
                                      correctness_pass=equal and steps==expected["B1"])
                    else:
                        trace=logs/(label+".csv.trace")
                        state=logs/(label+".bin")
                        flags=dict(FP_CUDA_CFL_STATE=str(state),FP_CUDA_CFL_TRACE=str(trace),FP_OPT_PRINT="1")
                        _,steps,_=invoke(tag,"check",flags,ref_csv if tag=="B1" and legacy else "none")
                        checklog=(logs/(label+"_check.log")).read_text()
                        if "WENO_OPT " not in checklog:
                            raise ValueError("Missing WENO_OPT configuration. Rebuild the engineering executable")
                        usage=re.search(r"WENO_RESOURCE registers=(\d+) static_shared=(\d+) dynamic_shared=(\d+) local=(\d+) blocks_per_sm=(\d+)",checklog)
                        if usage and item["env"].get("FP_OPT_TEMPORAL","0")=="0":
                            reg,static,dyn,local,blocks=map(int,usage.groups())
                            resources[tag].update(registers_per_thread=reg,shared_memory_bytes=static+dyn,
                                                  local_bytes_per_thread=local,max_blocks_per_sm=blocks)
                        exact=re.search(r"2D density error L1\s*:\s*(\S+)",checklog)
                        fields.update(steps=steps,density_exact_l1=float(exact[1]) if exact and not constant else NA)
                        raw=state.read_bytes()
                        hist=history(read_trace(trace),steps,stop)
                        if tag=="B1":
                            ref=Reference(raw,hist,initial,case)
                        controlled=(tag,case,size) in verified
                        fields.update(ref.compare(raw,hist,item["env"],controlled and tag!="B1"))
                        fields["strict_control_pass"]=True if controlled else NA
                        if fields["correctness_pass"]:
                            state.unlink()
                    if not fields["correctness_pass"]:
                        raise ValueError(f"Numerical acceptance failed: {label}")
                    expected[tag]=steps
                except Exception as error:
                    fields.update(correctness_pass=False,error=str(error))
                    checks.append(fields)
                    write(out/"correctness.csv",checks)
                    raise
                checks.append(fields)
                write(out/"correctness.csv",checks)
            print(f"Verified {case} {size} x {len(active)}",flush=True)
            for tag,item in active.items():
                kernels.append(dict(**meta(tag),step=NA,kernel="spatial_attributes",
                                    kernel_time_ms=NA,**resources[tag]))
            write(out/"kernel_stats.csv",kernels)
            order=[tag for tag,item in active.items() if not item.get("validation_only")]
            if args.events and not args.check_only:
                eligible=[tag for tag in order if active[tag]["env"].get("FP_OPT_ENGINE")=="1"
                          and active[tag]["env"].get("FP_OPT_GRAPH","off")=="off"
                          and active[tag]["env"].get("FP_OPT_TIMESTEP","host")!="device_batch"]
                event_rng=random.Random(args.seed+1)
                measurements={tag:[] for tag in eligible}
                for sample in range(-args.warmup,args.repeats):
                    for pos,tag in enumerate(event_rng.sample(eligible,len(eligible))):
                        suffix=f"events{sample}"
                        diagnostic=logs/(stem+tag+"_"+suffix+".csv")
                        _,steps,_=invoke(tag,suffix,dict(FP_OPT_EVENTS=str(diagnostic)))
                        if steps!=expected[tag]:
                            raise ValueError("Instrumented workload differs")
                        data=read_trace(diagnostic)
                        if not data:
                            raise ValueError("No events recorded")
                        if sample>=0:
                            measurements[tag].append(event_totals(data,steps,active[tag]["env"]))
                        for event in data:
                            t=float(event["ms"])
                            if not 0<=t<math.inf:
                                raise ValueError("Invalid event duration")
                            if sample>=0:
                                kernels.append(dict(**meta(tag),sample=sample,position=pos,step=event["step"],
                                                    kernel=event["kernel"],kernel_time_ms=t,**dict.fromkeys(COUNTERS,NA)))
                for tag,spans in measurements.items():
                    for key in DURATIONS:
                        if all(r[key]!=NA for r in spans):
                            diagnostic_totals[tag][key]=statistics.mean(r[key] for r in spans)
                write(out/"kernel_stats.csv",kernels)
            if args.check_only:
                continue
            values={tag:[] for tag in order}
            for sample in range(-args.warmup,args.repeats):
                rng.shuffle(order)
                for pos,tag in enumerate(order):
                    try:
                        t,steps,wall=invoke(tag,f"run{sample}")
                        if not 0<t<=wall or steps!=expected[tag]:
                            raise ValueError(f"Timer or step count mismatch for {tag}")
                    except Exception as err:
                        samples.append(dict(**meta(tag),sample=sample,warmup=sample<0,position=pos,
                                            solver_time_ms=NA,error=str(err)))
                        write(out/"samples.csv",samples)
                        raise
                    row=dict(**meta(tag),steps=steps,sample=sample,warmup=sample<0,position=pos,
                             solver_time_ms=t*1000,process_time_ms=wall*1000,correctness_pass=True)
                    samples.append(row)
                    if sample>=0:
                        values[tag].append(t*1000)
                write(out/"samples.csv",samples)
            for tag,v in values.items():
                parent=meta(tag)["parent_config"]
                if expected[tag]!=expected[parent] or len(v)!=args.repeats:
                    raise ValueError("Workload differs from parent or incomplete run")
                summary.append(dict(**meta(tag),steps=expected[tag],**stats(v),
                                    speedup=statistics.mean(values[parent])/statistics.mean(v),
                                    speedup_vs_B1=statistics.mean(values["B1"])/statistics.mean(v) if "B1" in values else NA,
                                    correctness_pass=True,**resources[tag],**diagnostic_totals[tag]))
            write(out/"summary.csv",summary)
            report(out,summary)
    if args.suite=="convergence":
        check_convergence(out,checks)
    if not checks:
        raise ValueError("No comparisons were run")
    if args.check_only:
        (out/"report.md").write_text(f"# WENO-3 数值验证\n\n{len(checks)} 次检查通过。"
                                     f"跳过 {len(skipped)} 个不适用配置。未执行性能计时。\n",encoding="utf-8")
    return summary


def main():
    args=params(parser().parse_args())
    plan=design(args)
    if args.plan_only:
        print(json.dumps(dict(args=vars(args),experiments=plan),default=str,indent=2,ensure_ascii=False))
        return
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=(args.output or ROOT/"results/ablation"/stamp).resolve()
    print("Output",out,flush=True)
    execute(args, plan, out)


if __name__=="__main__":
    main()
