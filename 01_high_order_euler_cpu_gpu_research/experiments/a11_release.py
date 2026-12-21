"""Independent non-lineinfo A11 repeat with original/default module controls on 256²."""
import argparse
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path
from cfl_opt01 import gpu_snapshot
from run_a11_review import (read, run, save, load, write, sha, history, compare, check_dispatch,
                            GRIDS, WARMUP, REPEATS, STOP, CLEAN, CASES, SIZES)
def require(ok,msg):
    if not ok:raise ValueError(msg)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("review"))
    p.add_argument("--old",type=Path)
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    out=args.out.resolve()
    spec=load(out/"plan.json")
    target=out/"release"
    controls=("Archive","Default","Lineinfo")
    seed=3751
    if not args.audit:
        target.mkdir()
        paths={"Archive":args.old.resolve(),"Default":Path("plain/final_project").resolve(),
               "Lineinfo":Path("build/final_project").resolve(),"Trial":Path("release/final_project").resolve()}
        for name,exe in paths.items():
            cache=(exe.parent/"CMakeCache.txt").read_text().splitlines()
            required={"FP_FIXED_SET:STRING=padding","CMAKE_BUILD_TYPE:STRING=Release","FP_STRICT_FP:BOOL=OFF",
                      "FP_PROFILE_CUDA:BOOL="+("ON" if name=="Lineinfo" else "OFF")}
            if name in ("Trial","Default"):required.add("FP_A11_REVIEW:BOOL="+("ON" if name=="Trial" else "OFF"))
            require(required.issubset(cache),name+" build flags")
        require(sha(paths["Lineinfo"])==spec["current_sha256"],"Unexpected profiling binary")
        require(json.loads(subprocess.check_output(["release/gpu_info"]))==spec["device"],"Device mismatch")
        write(target/"binaries.json",{k:dict(sha256=sha(v),bytes=v.stat().st_size) for k,v in paths.items()})
    summary=[]
    checks={}
    for grid in SIZES:
        n=int(grid.split("x")[0])
        group=spec["plans"][grid].copy()
        if grid=="256x256":
            group.update({k:group["B"] for k in controls})
        logs=target/grid/"logs"
        if not args.audit:
            logs.mkdir(parents=True)
            exes={t:paths[t] if t in controls else paths["Trial"] for t in group}
            checks[grid]={}
            for tag,env in group.items():
                key=tag if tag not in controls else "B"
                state=logs/"field.bin"
                trace=logs/(tag+".trace")
                flags=CLEAN|env|dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",
                                    FP_CUDA_CFL_STATE=str(state),FP_CUDA_CFL_TRACE=str(trace))
                _,steps,_=run(exes[tag],logs,tag+"_check",CASES[0],n,n,STOP,flags)
                digest=sha(state)
                state.unlink()
                checks[grid][tag]=digest
                [ref]=[x for x in read(out/"correctness.csv") if x["grid"]==grid and x["arm"]==key and x["build"]=="release"]
                require(digest==ref["state_sha256"] and steps==GRIDS[grid],"Build altered solution "+grid+"/"+tag)
                require(read(trace)==read(out/"checks"/grid/CASES[0]/"release"/(key+".trace")),"CFL drift")
                if tag!="Archive":check_dispatch((logs/(tag+"_check.log")).read_text(),env)
            write(target/"checks.json",checks)
            print("Verified",grid,"fields and traces",flush=True)
        rng=random.Random(seed)
        order=list(group)
        samples=read(target/grid/"samples.csv") if args.audit else []
        pos=0
        for rep in range(-WARMUP,REPEATS):
            rng.shuffle(order)
            for j,tag in enumerate(order):
                name=f"{tag}_{rep}"
                if args.audit:
                    x=samples[pos]
                    text=(logs/(name+".log")).read_text()
                    [(seconds,count)]=re.findall(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)",text)
                    require((tag,rep,j)==(x["arm"],int(x["sample"]),int(x["position"])) and
                            float(seconds)*1000==float(x["solver_ms"]) and int(count)==GRIDS[grid]
                            and "PHASE_PROFILE " not in text,"Timing log mismatch")
                else:
                    snap=gpu_snapshot()
                    sec,count,wall=run(exes[tag],logs,name,CASES[0],n,n,STOP,CLEAN|group[tag]|{"FP_CUDA_TIMING":"1"})
                    require(0<sec<=wall and count==GRIDS[grid],"Bad timer/steps")
                    samples.append(dict(grid=grid,arm=tag,sample=rep,warmup=rep<0,position=j,
                                        steps=count,solver_ms=sec*1000,process_ms=wall*1000,**snap))
                pos+=1
            if not args.audit:
                save(target/grid/"samples.csv",samples)
                print(grid,"completed round",rep,flush=True)
        require(pos==len(samples),"Incomplete sample set")
        rows=compare(target,grid,group)
        summary+=rows
        if not args.audit:save(target/"summary.csv",summary)
        print(grid,[(x["arm"],round(x["mean_ms"],3)) for x in rows],flush=True)
    if args.audit:
        reported=read(target/"summary.csv")
        require(len(reported)==len(summary),"Missing summary")
        for x,y in zip(summary,reported):
            for k,v in x.items():
                require(abs(float(y[k])-v)<1e-10 if isinstance(v,float) else str(v)==y[k],"Incorrect summary")
            g,t=x["grid"],x["arm"]
            key="B" if t in controls else t
            [ref]=[z for z in read(out/"correctness.csv") if z["grid"]==g and z["arm"]==key and z["build"]=="release"]
            require(load(target/"checks.json")[g][t]==ref["state_sha256"] and
                    read(target/g/"logs"/(t+".trace"))==read(out/"checks"/g/CASES[0]/"release"/(key+".trace")),"Output changed")
        print("Verified",len(summary)*WARMUP,"warmups and",len(summary)*REPEATS,"timed runs")
if __name__=="__main__":main()
