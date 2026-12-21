"""Repeatable A11 workload, independent face scheduling, register and live-range probes."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics as st
import struct
import subprocess
from cfl_opt01 import CASES, run, read_trace, save
from eng_check import history, Reference
from run_fixed_round import bench, load, write, sha, GRIDS, WARMUP, REPEATS, STOP

PREFIX = "FP_WENO3_A11_"
SIZES = ("1024x1024", "256x256", "600x600")
CLEAN = {k:v for k,v in os.environ.items() if not k.startswith("FP_")}
EXPECTED = {"1024x1024":("S1F0","mask58","0","soa","8x32"),
            "256x256":("S0F0","mask54","0","aosoa32","16x16"),
            "600x600":("S2F1","mask26","3","aosoa32","8x32")}

def design(previous):
    data=load(previous/"winners.json")
    groups={}
    for grid in SIZES:
        old=data["grids"][grid]
        base=old["env"]
        if (old["winner"],base["FP_WENO3_FAST_ARITH"],base["FP_WENO3_FIXED_LAYOUT"],
            base["FP_WENO3_FIXED_GLOBAL"],base["FP_WENO3_FIXED_BLOCK"])!=EXPECTED[grid]:
            raise ValueError("Expected the selected A11 parent for "+grid)
        if (old["winner"]!="S"+base["FP_WENO3_FIXED_STATE_PAD"]+"F"+base["FP_WENO3_FIXED_FLUX_PAD"]
                or base["FP_WENO3_FIXED_OUTPUTS"]!="1" or base["FP_WENO3_LAUNCH"]!="stream"
                or base["FP_WENO3_TILE"]!="faces" or base["FP_WENO_FUSE_RK"]!="0"
                or any(k.startswith(PREFIX) for k in base)):
            raise ValueError("Bad A11 switches")
        # 600 uses 36,992 B allocated/block. Four need 147,968 B, above 132 KiB.
        prefs=(80,100) if grid=="600x600" else (60,80)
        groups[grid]={"B":base,"W":base|{PREFIX+"WARP_FACES":"1"}}
        for r in (0,1):
            for c,p in enumerate(prefs):
                changes={PREFIX+"CARVEOUT":str(p)}
                if r: changes[PREFIX+"LB4"]="1"
                groups[grid][f"R{r}C{c}"]=base|changes
        groups[grid]["L"]=base|{PREFIX+"SCOPED_RELOAD":"1"}
    return dict(plans=groups,device=data["device"],warmup=WARMUP,repeats=REPEATS,
                case=CASES[0],final_time=STOP,seed=1701,confirmation_seed=2753)

def fusion_group(grid,base):
    parent=base|{PREFIX+"ZERO_TAU":"1"}
    if grid=="256x256":
        parent[PREFIX+"LOCAL"]="6"
    else:
        parent.update({PREFIX+"LOCAL":"7", PREFIX+"LB4":"1", PREFIX+"CARVEOUT":"100"})
    return {"B":base,"R":parent,"F":parent|{PREFIX+"STAGE":"1"},"V":parent|{PREFIX+"STAGE":"2"}}

def step_io_group(grid,base):
    selected={"256x256":"F","600x600":"R","1024x1024":"V"}[grid]
    parent=fusion_group(grid,base)[selected]
    return {"B":base,"R":parent,**{tag:parent|{PREFIX+"IO":str(i)}
                                   for i,tag in enumerate(("P","D","J"),1)}}

def check_dispatch(text,env):
    w,lb,l=[env.get(PREFIX+k,"0") for k in ("WARP_FACES","LB4","SCOPED_RELOAD")]
    c=env.get(PREFIX+"CARVEOUT","-1")
    stage=env.get(PREFIX+"STAGE","0")
    if [s for s in text.splitlines() if s.startswith("WENO_STAGE ")] != (
            [] if stage=="0" else ["WENO_STAGE "+stage]):
        raise ValueError("Incorrect fixed stage dispatch")
    io=env.get(PREFIX+"IO","0")
    if [s for s in text.splitlines() if s.startswith("WENO_IO ")] != (
            [] if io=="0" else ["WENO_IO "+io]):
        raise ValueError("Incorrect step I/O dispatch")
    required=[f"WENO_A11 warp={w} lb4={lb} reload={l} carveout={c}",
              "WENO_FIXED "+env["FP_WENO3_FAST_ARITH"]+" faces=1 split="+str(int(stage=="0")),
              "WENO_SHAPE "+env["FP_WENO3_FIXED_BLOCK"]+" k=1",
              "WENO_LAYOUT "+env["FP_WENO3_FIXED_LAYOUT"],"WENO_GLOBAL "+env["FP_WENO3_FIXED_GLOBAL"],
              "WENO_PAD state="+env["FP_WENO3_FIXED_STATE_PAD"]+" flux="+env["FP_WENO3_FIXED_FLUX_PAD"]]
    if ("WENO_ZERO_TAU 1" in text.splitlines()) != (env.get(PREFIX+"ZERO_TAU")=="1"):
        raise ValueError("Incorrect zero-tau dispatch")
    local=env.get(PREFIX+"LOCAL","0")
    if [s for s in text.splitlines() if s.startswith("WENO_LOCAL ")] != (
            [] if local=="0" else ["WENO_LOCAL "+local]):
        raise ValueError("Incorrect local-memory variant")
    for line in required:
        if line not in text.splitlines(): raise ValueError("Missing "+line+" in "+text[-1600:])

def diff(a,b,n):
    result=dict(first_xy_component="",max_ulp=0,max_abs=0.,max_rel_nonzero=0.)
    if a==b: return result
    def order(x):
        v=struct.unpack("=q",struct.pack("=d",x))[0]
        return -(1<<63)-v if v<0 else v
    for i,(x,y) in enumerate(zip(memoryview(a).cast("d"),memoryview(b).cast("d"))):
        if x==y: continue
        if not result["first_xy_component"]:
            result["first_xy_component"]=f"{i//4%n}/{i//4//n}/"+("rho","mx","my","energy")[i%4]
        result["max_ulp"]=max(result["max_ulp"],abs(order(x)-order(y)))
        result["max_abs"]=max(result["max_abs"],abs(x-y))
        if abs(y)>1e-12:
            result["max_rel_nonzero"]=max(result["max_rel_nonzero"],abs(x-y)/abs(y))
    return result

def validate(out,plan,build,strict,previous,tail):
    results=[]
    for grid,group in plan["plans"].items():
        n=int(grid.split("x")[0])
        nx,ny=(33,31) if tail else (n,n)
        old=EXPECTED[grid][0]
        for case in (CASES if tail else CASES[:1]):
            stop=STOP if case==CASES[0] else .0005
            for kind,exe in [("strict",strict),("release",build)]:
                logs=out/("tail" if tail else "checks")/grid/case/kind
                logs.mkdir(exist_ok=True,parents=True)
                state=logs/"state.bin"
                def solve(tag,env,end):
                    trace=logs/(tag+".trace")
                    flags=CLEAN|env|dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",FP_CUDA_CFL_STATE=str(state))
                    if end: flags["FP_CUDA_CFL_TRACE"]=str(trace)
                    _,steps,_=run(exe,logs,tag,case,nx,ny,end,flags)
                    raw=state.read_bytes()
                    state.unlink()
                    if len(raw)!=nx*ny*32 or (end and not tail and steps!=GRIDS[grid]):
                        raise ValueError("Workload mismatch")
                    check_dispatch((logs/(tag+".log")).read_text(),env)
                    return raw,history(read_trace(trace),steps,end) if end else []
                initial,_=solve("initial",group["B"],0.)
                cache={}
                io_reference=None
                for tag,env in group.items():
                    raw,h=solve(tag,env,stop)
                    if plan.get("step_io"):
                        if tag=="R":
                            io_reference=(raw,h)
                        elif tag in ("P","D","J") and (raw,h)!=io_reference:
                            raise ValueError(f"Step I/O changed R state or trajectory: {grid}/{case}/{kind}/{tag}")
                    if tag=="B":
                        ref=Reference(raw,h,initial,case)
                        if not tail and kind=="release":
                            with (previous/"correctness.csv").open() as f:
                                [expected]=[r for r in csv.DictReader(f) if r["grid"]==grid and r["arm"]==old]
                            if (expected["state_sha256"]!=hashlib.sha256(raw).hexdigest() or
                                history(read_trace(previous/grid/"logs"/(old+".trace")),GRIDS[grid],STOP)!=h):
                                raise ValueError("A11 parent changed for "+grid)
                    key=(hashlib.sha256(raw).digest(),tuple(h))
                    if key not in cache:
                        cache[key]=ref.compare(raw,h,{},contraction_control=kind=="release" and raw!=ref.raw)|diff(raw,ref.raw,nx)
                    row=dict(grid=grid,arm=tag,case=case,build=kind,steps=len(h),**cache[key])
                    results.append(row)
                    # Retain a rejected zero-tau trial for profiling only when a
                    # prior strict control matched, the numerical budget passed,
                    # and all original baseline checks still hold.
                    diagnostic=(kind=="release" and env.get(PREFIX+"ZERO_TAU")=="1"
                                and plan.get("zero_tau") and not row["bitwise_trace"])
                    if diagnostic:
                        print("DIAGNOSTIC ONLY: changed CFL",grid,case,tag,row["trace_dt_linf"],flush=True)
                    if not row["correctness_pass"] or (not row["bitwise_trace"] and not diagnostic):
                        write(out/"failed.json",row)
                        raise ValueError(str(row))
                print("CHECK",grid,case,kind,"exact",sum(r["bitwise_state"] for r in results[-len(group):]),"/",len(group),flush=True)
                save(out/("tail.csv" if tail else "correctness.csv"),results)

def sanitize(out,plan,binary):
    logs=out/"sanitizer"
    logs.mkdir(exist_ok=True)
    for grid in ("1024x1024","256x256","600x600"):
        tags=("T","Q") if plan.get("rounding") else ("S","M","D","P") if plan.get("local_balance") else (
            ("Z","Z4") if plan.get("zero_tau") else ("W","R1C1","L"))
        if plan.get("combo"):
            tags=("Q4","K") if grid=="256x256" else ("K",)
        if plan.get("stage_fusion"):
            tags=("P","D","J") if plan.get("step_io") else ("F","V")
        for tag in tags:
            for tool in ("memcheck","racecheck","synccheck"):
                key=grid+"-"+tag+"-"+tool
                path=logs/(key+".log")
                cmd=["compute-sanitizer","--tool",tool,"--error-exitcode","71",str(binary),
                     "--backend=cuda","--method=weno3","--problem="+CASES[0],"--nx=33","--ny=31",
                     "--final_time=0.0005","--cfl=0.4","--boundary=periodic","--output=none"]
                p=subprocess.run(cmd,env=CLEAN|plan["plans"][grid][tag]|{"FP_OPT_PRINT":"1"},
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
                path.write_text(p.stdout)
                check_dispatch(p.stdout,plan["plans"][grid][tag])
                if p.returncode or not ("ERROR SUMMARY: 0 errors" in p.stdout or "RACECHECK SUMMARY: 0 hazards" in p.stdout):
                    raise ValueError(key+" "+p.stdout[-1000:])
                print("SANITIZER",key,"pass",flush=True)

def read(path):
    with path.open() as f: return list(csv.DictReader(f))

def compare(d,grid,group):
    records=read(d/grid/"samples.csv")
    vals={}
    for arm in group:
        runs=[r for r in records if r["arm"]==arm]
        if [int(r["sample"]) for r in runs]!=list(range(-WARMUP,REPEATS)):
            raise ValueError("Incomplete samples")
        vals[arm]=[float(r["solver_ms"]) for r in runs if r["warmup"]=="False"]
    result=[]
    for tag,y in vals.items():
        delta=[x-t for x,t in zip(vals["B"],y)]
        margin=2.262157*st.stdev(delta)/math.sqrt(REPEATS)
        result.append(dict(grid=grid,arm=tag,mean_ms=st.mean(y),std_ms=st.stdev(y),median_ms=st.median(y),
                           speedup=st.mean(vals["B"])/st.mean(y),wins=sum(v>0 for v in delta),
                           gain_ms=st.mean(delta),low_ms=st.mean(delta)-margin,high_ms=st.mean(delta)+margin,
                           **{f"delta{i}":v for i,v in enumerate(delta)}))
    return result

def checked_cases(out,plan):
    checks=[]
    for name,cases in (("correctness.csv",CASES[:1]),("tail.csv",CASES)):
        expected={(grid,arm,case,kind) for grid,group in plan["plans"].items()
                  for arm,case,kind in itertools.product(group,cases,("strict","release"))}
        for row in read(out/name):
            key=tuple(row[k] for k in ("grid","arm","case","build"))
            if key not in expected or row["correctness_pass"]!="True":
                raise ValueError(f"Unexpected, duplicate or failed check in {name}: {key}")
            expected.remove(key)
            checks.append(row)
        if expected:
            raise ValueError(f"Missing checks in {name}: {sorted(expected)}")
    return checks

def measure(out,plan,binary,confirm,repeat=False,shared=False):
    if repeat and not plan.get("zero_tau"):
        raise ValueError("The full repeat is for the zero-tau diagnostic only")
    if shared and (not plan.get("local_balance") or plan.get("rounding") or plan.get("combo") or plan.get("stage_fusion")):
        raise ValueError("The matched carveout repeat requires --local-balance")
    d=out/("shared" if shared else "repeat" if repeat else "confirm" if confirm else "screen")
    summary=[]
    checks=checked_cases(out,plan)
    for grid,group in plan["plans"].items():
        good={k for k in group if all(c["bitwise_state"]==c["bitwise_trace"]=="True"
                                       for c in checks if c["grid"]==grid and c["arm"]==k)}
        seed=plan["confirmation_seed"] if repeat else plan["seed"]
        if shared:
            if grid!="1024x1024": continue
            seed=10039
            group={t:group[t] for t in ("B","Z4","C","S")}
        if repeat and plan.get("stage_fusion"):
            tags=("B","R","P","D","J") if plan.get("step_io") else ("B","R","F","V")
            group={t:group[t] for t in tags}
        elif repeat and plan.get("combo"):
            group={a:v for a,v in group.items() if a!="H"}
        elif repeat and plan.get("local_balance"):
            # Repeat the two quickest new policies, including the shared-memory
            # policy when it ranks in the top two. Keep its matched control.
            screen=read(out/"screen"/"summary.csv")
            policies=("T","Q") if plan.get("rounding") else ("S","M","D","P")
            candidates=[r for r in screen if r["grid"]==grid and r["arm"] in policies]
            if sorted(r["arm"] for r in candidates)!=sorted(policies):
                raise ValueError("Incomplete local-memory screen")
            top=[r["arm"] for r in sorted(candidates,key=lambda r:float(r["mean_ms"]))[:len(policies)//2]]
            control=["C"] if "S" in top and "C" in group else []
            group={t:group[t] for t in ["B","Z","Z4"]+control+top}
        if confirm:
            probed=read(out/"screen"/"summary.csv")
            cand=[r for r in probed if r["grid"]==grid and r["arm"] in good and float(r["gain_ms"])>0]
            if not cand: continue
            best=min(cand,key=lambda r:float(r["mean_ms"]))["arm"]
            group={t:group[t] for t in ("B",best)}
            seed=plan["confirmation_seed"]
        check_timing_env(group)
        (d/grid/"logs").mkdir(parents=True,exist_ok=False)
        bench(d,grid,group,dict.fromkeys(group,"B"),dict.fromkeys(group,EXPECTED[grid][1]),binary,CLEAN,seed)
        rows=compare(d,grid,group)
        for r in rows:r["eligible"]=r["arm"] in good
        summary.extend(rows)
        save(d/"summary.csv",summary)
        print("MEANS",grid,[(r["arm"],round(r["mean_ms"],3),r["eligible"]) for r in rows],flush=True)
    if not summary: print("No faster eligible candidates",flush=True)

def check_timing_env(group):
    # bench appends only FP_CUDA_TIMING to CLEAN and the selected switches.
    diagnostic={"FP_CUDA_CFL_TRACE","FP_CUDA_CFL_STATE","FP_CUDA_CFL_PROFILE",
                "FP_PHASE_PROFILE","FP_OPT_PRINT"}
    if any(diagnostic.intersection(env) for env in group.values()):
        raise ValueError("Trace, profiling or diagnostic flags in timing plan")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--zero-tau",action="store_true",help="Compare exact tau==0 bypass at both register budgets")
    mode.add_argument("--local-balance",action="store_true",help="Compare shared scratch and face loop policies on Z4")
    mode.add_argument("--rounding",action="store_true",help="Test two FP64 unit-rounding shortcuts")
    mode.add_argument("--combo",action="store_true",help="Combine mapped FP64 shortcut and shared scratch")
    mode.add_argument("--stage-fusion",action="store_true",help="Fuse fixed Q/K spatial and RK kernels")
    mode.add_argument("--step-io",action="store_true",help="Compare paired CFL transfers and deferred step synchronization")
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--build",type=Path,default=Path("build"))
    p.add_argument("--strict",type=Path,default=Path("strict"))
    p.add_argument("--out",type=Path,default=Path("review"))
    p.add_argument("stages",nargs="+",choices=["init","tail","sanitize","validate","screen","confirm","repeat","shared"])
    args=p.parse_args()
    out=args.out.resolve()
    binary=args.build.resolve()/"final_project"
    strict=args.strict.resolve()/"final_project"
    plan=design(args.previous)
    if args.zero_tau or args.local_balance or args.rounding or args.combo:
        plan.update(zero_tau=True,seed=5731,confirmation_seed=6749)
        for grid,group in plan["plans"].items():
            skip={PREFIX+"ZERO_TAU":"1"}
            plan["plans"][grid]={"B":group["B"],"Z":group["B"]|skip,
                                 "R1C1":group["R1C1"],"Z4":group["R1C1"]|skip}
    if args.step_io:
        plan.update(zero_tau=True,local_balance=True,stage_fusion=True,step_io=True,
                    seed=15013,confirmation_seed=16001)
        plan["plans"]={g:step_io_group(g,group["B"]) for g,group in plan["plans"].items()}
    elif args.stage_fusion:
        plan.update(zero_tau=True,local_balance=True,stage_fusion=True,seed=13001,confirmation_seed=14009)
        plan["plans"]={g:fusion_group(g,group["B"]) for g,group in plan["plans"].items()}
    elif args.combo:
        plan.update(local_balance=True,combo=True,seed=11003,confirmation_seed=12007)
        for grid,parents in plan["plans"].items():
            group={"B":parents["B"]}
            if grid=="256x256":
                group.update(Z=parents["Z"],Q=parents["Z"]|{PREFIX+"LOCAL":"6"})
            group.update(Z4=parents["Z4"],Q4=parents["Z4"]|{PREFIX+"LOCAL":"6"})
            high=group["Q4"]|{PREFIX+"CARVEOUT":"100"}
            if grid!="600x600":
                group["H"]=high
            group["K"]=high|{PREFIX+"LOCAL":"7"}
            plan["plans"][grid]=group
    elif args.rounding:
        plan.update(local_balance=True,rounding=True,seed=9137,confirmation_seed=9929)
        for grid,group in plan["plans"].items():
            del group["R1C1"]
            parent=group["Z"] if grid=="256x256" else group["Z4"]
            for i,tag in enumerate(("T","Q"),5):
                group[tag]=parent|{PREFIX+"LOCAL":str(i)}
    elif args.local_balance:
        plan.update(local_balance=True,seed=7993,confirmation_seed=8951)
        for grid,group in plan["plans"].items():
            del group["R1C1"]
            if grid=="1024x1024":
                group["C"]=group["Z4"]|{PREFIX+"CARVEOUT":"100"}
            for i,tag in enumerate(("S","M","D","P"),1):
                parent=group.get("C",group["Z4"]) if tag=="S" else group["Z4"]
                group[tag]=parent|{PREFIX+"LOCAL":str(i)}
    for exe,mode in ((binary,"OFF"),(strict,"ON")):
        flags=(exe.parent/"CMakeCache.txt").read_text().splitlines()
        required={"FP_FIXED_SET:STRING=padding","FP_STRICT_FP:BOOL="+mode,
                  "CMAKE_BUILD_TYPE:STRING=Release","FP_A11_REVIEW:BOOL=ON"}
        if plan.get("zero_tau"):
            required.add("FP_PROFILE_CUDA:BOOL=OFF")
        if not required.issubset(flags):
            raise ValueError("Wrong build flags")
    device=json.loads(subprocess.check_output([str(binary.parent/"gpu_info")],env=CLEAN))
    if plan.get("stage_fusion"):
        # A new A100 rental may expose a different driver or memory capacity.
        # Pin its actual identity in the plan and check it again at every stage.
        if "A100" not in device["gpu_name"] or str(device["compute_capability"])!="8.0":
            raise ValueError("The fixed-stage run requires an A100")
        plan.update(reference_device=plan["device"],device=device)
    elif device!=plan["device"]:
        raise ValueError("Device changed")
    plan.update(current_sha256=sha(binary),strict_sha256=sha(strict))
    for stage in args.stages:
        if stage=="init":
            out.mkdir(parents=True,exist_ok=False)
            write(out/"plan.json",plan)
        elif load(out/"plan.json")!=plan:
            raise ValueError("Changed experiment or binary")
        elif stage=="sanitize":sanitize(out,plan,binary)
        elif stage in ("tail","validate"):validate(out,plan,binary,strict,args.previous,stage=="tail")
        else:measure(out,plan,binary,stage=="confirm",stage=="repeat",stage=="shared")

if __name__=="__main__":main()
