"""Rerun just the archived Q/K and final D/J configurations on one A100."""
import argparse
import hashlib
import struct
import json
from pathlib import Path
import subprocess

from run_a11_review import CLEAN, check_dispatch, check_timing_env, diff, read
from run_fixed_round import (GRIDS, WARMUP, REPEATS, CASE, STOP, history, read_trace,
                             load, run, bench, sha, write, save)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"old":ROOT/"results/stepwise/a100-local-kRqGLiOe/combo/review",
           "new":ROOT/"results/stepwise/a100-stage-y2hSe9CV/io/review"}
SEED = 18007


def cfl_digest(series):
    """Hash the ordered FP64 (mx, my, dt, time) values, excluding diagnostic timings."""
    return hashlib.sha256(b"".join(struct.pack("<4d", *v) for v in series)).hexdigest()


def prepare():
    selected = {k:load(p/"diagnostic_candidates.json") for k,p in SOURCES.items()}
    if any(r["case"] != CASE or r["final_time"] != STOP for r in selected.values()):
        raise ValueError("Workload changed")
    groups = {}
    for g in ("1024x1024","256x256","600x600"):
        groups[g] = {k:r["grids"][g]["env"] for k,r in selected.items()}
        check_timing_env(groups[g])
        old,new = groups[g].values()
        if {k:v for k,v in new.items() if k not in ("FP_WENO3_A11_IO","FP_WENO3_A11_STAGE")} != old:
            raise ValueError(f"Unrelated changes on {g}")
    return groups,selected


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("pair"))
    ap.add_argument("--build",type=Path,default=Path("build"))
    args=ap.parse_args()
    out=args.out.resolve()
    exe=args.build.resolve()/"final_project"
    groups,selected=prepare()
    device=json.loads(subprocess.check_output([str(exe.parent/"gpu_info")],env=CLEAN))
    if "A100" not in device["gpu_name"] or device["compute_capability"]!="8.0":
        raise ValueError(device)
    cache=(exe.parent/"CMakeCache.txt").read_text().splitlines()
    for flag in ("CMAKE_BUILD_TYPE:STRING=Release","FP_STRICT_FP:BOOL=OFF","FP_FIXED_SET:STRING=padding",
                 "FP_A11_REVIEW:BOOL=ON","FP_PROFILE_CUDA:BOOL=OFF"):
        if flag not in cache:
            raise ValueError(flag)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",dict(plans=groups,seed=SEED,case=CASE,final_time=STOP,device=device,
                               warmup=WARMUP,repeats=REPEATS,current_sha256=sha(exe)))
    checks=[]
    for g,group in groups.items():
        n=int(g.split("x")[0])
        logs=out/g/"logs"
        logs.mkdir(parents=True)
        states,traces={},{}
        for tag,env in group.items():
            arm=selected[tag]["grids"][g]["arm"]
            prior=SOURCES[tag]
            expected,=[r for r in read(prior/"correctness.csv") if r["grid"]==g and
                       r["arm"]==arm and r["build"]=="release" and r["case"]==CASE]
            state=logs/(tag+".bin")
            trace=logs/(tag+".trace")
            cfg=CLEAN|env|dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",FP_CUDA_CFL_STATE=str(state),
                               FP_CUDA_CFL_TRACE=str(trace))
            _,steps,_=run(exe,logs,tag,CASE,n,n,STOP,cfg)
            check_dispatch((logs/(tag+".log")).read_text(),env)
            states[tag]=state.read_bytes()
            state.unlink()
            traces[tag]=history(read_trace(trace),steps,STOP)
            if (steps!=GRIDS[g] or len(states[tag])!=n*n*32 or expected["correctness_pass"]!="True"
                    or hashlib.sha256(states[tag]).hexdigest()!=expected["state_sha256"]
                    or cfl_digest(traces[tag])!=expected["cfl_sha256"]):
                raise ValueError(f"{g}/{tag}: archived field or CFL trace mismatch")
        delta=diff(states["new"],states["old"],n)
        checks.append(dict(grid=g,steps=GRIDS[g],old_sha256=hashlib.sha256(states["old"]).hexdigest(),
                           new_sha256=hashlib.sha256(states["new"]).hexdigest(),both_match_archives=True,
                           same_trace=traces["old"]==traces["new"],
                           max_dt=max(abs(a[2]-b[2]) for a,b in zip(*traces.values())),**delta))
        save(out/"checks.csv",checks)
        print("CHECK",g,"matched archived fields and CFL histories",delta["max_abs"],flush=True)
        del states
        means,_=bench(out,g,group,{tag:"old" for tag in group},
                      {tag:env["FP_WENO3_FAST_ARITH"] for tag,env in group.items()},exe,CLEAN,SEED)
        print("MEANS",g,means,flush=True)


if __name__=="__main__":
    main()
