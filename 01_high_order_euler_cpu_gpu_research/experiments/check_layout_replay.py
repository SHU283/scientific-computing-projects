"""Interleave the archived A06 executable with the A07 control and selected layout."""
import argparse
import os
from pathlib import Path
import random
import statistics as st

from cfl_opt01 import run, save, gpu_snapshot
from run_fixed_round import CASE, STOP, GRIDS, WARMUP, REPEATS, load, sha, write


def audit(previous, folder, replay):
    from check_fast_faces import timing, require, rows, match
    protocol=load(replay/"plan.json")
    require(protocol==dict(old=load(previous/"plan.json")["current_sha256"],
                           new=load(folder/"plan.json")["current_sha256"], seed=1702,
                           warmup=5,repeats=10,case=CASE,final_time=STOP),"Replay protocol")
    summary=rows(replay/"summary.csv")
    count=0
    for grid,steps in GRIDS.items():
        parent=load(previous/"winners.json")["grids"][grid]["env"]
        winner=load(folder/"winners.json")["grids"][grid]
        group={"Archive":parent,"M0":parent | {"FP_WENO3_FIXED_LAYOUT":"0"},winner["winner"]:winner["env"]}
        require(load(replay/grid/"plans.json")==group,grid+" replay flags")
        data=timing(replay/grid,tuple(group),steps,1702)
        for tag,x in data.items():
            [r]=[r for r in summary if r["grid"]==grid and r["arm"]==tag]
            for k,v in dict(mean_ms=st.mean(x),median_ms=st.median(x),std_ms=st.stdev(x),
                            vs_archive=st.mean(data["Archive"])/st.mean(x),
                            wins_vs_archive=sum(u<v for u,v in zip(x,data["Archive"]))).items():
                match(r,k,v,grid+" "+tag)
            count+=1
        print(grid,{k:round(st.mean(v),5) for k,v in data.items()})
    require(len(summary)==count,"Extra replay rows")
    print("PASS",count,"configurations,",count*5,"warmups,",count*10,"timed runs")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true",help="Check local logs and statistics without a GPU")
    for key in ("previous","round","output"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("old","new"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.audit:
        return audit(a.previous,a.round,a.output)
    if not a.old or not a.new:
        p.error("Running the comparison requires --old and --new")
    old,new=a.old.resolve(),a.new.resolve()
    prior,spec=load(a.previous/"plan.json"),load(a.round/"plan.json")
    if sha(old)!=prior["current_sha256"] or sha(new)!=spec["current_sha256"]:
        raise ValueError("Archived or current binary changed")
    winner=load(a.round/"winners.json")["grids"]
    parents=load(a.previous/"winners.json")["grids"]
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    write(out/"plan.json",dict(old=sha(old),new=sha(new),seed=1702,
                                warmup=WARMUP,repeats=REPEATS,case=CASE,final_time=STOP))
    summary=[]
    for grid,steps in GRIDS.items():
        n=int(grid.split("x")[0])
        logs=out/grid/"logs"
        logs.mkdir(parents=True)
        selected=winner[grid]["winner"]
        group={"Archive":parents[grid]["env"],"M0":spec["plans"][grid]["M0"],
               selected:spec["plans"][grid][selected]}
        if group["M0"]!=group["Archive"] | {"FP_WENO3_FIXED_LAYOUT":"0"}:
            raise ValueError("Inherited settings changed")
        write(out/grid/"plans.json",group)
        rng=random.Random(1702)
        order=list(group)
        samples=[]
        for i in range(-WARMUP,REPEATS):
            rng.shuffle(order)
            for pos,tag in enumerate(order):
                snap=gpu_snapshot()
                elapsed,count,wall=run(old if tag=="Archive" else new,logs,f"{tag}_{i}",
                                       CASE,n,n,STOP,clean|group[tag]|{"FP_CUDA_TIMING":"1"})
                if count!=steps or not 0<elapsed<=wall:
                    raise ValueError("Wrong workload")
                samples.append(dict(grid=grid,arm=tag,sample=i,warmup=i<0,position=pos,
                                    steps=count,solver_ms=elapsed*1000,process_ms=wall*1000,**snap))
            save(out/grid/"samples.csv",samples)
        data={t:[r["solver_ms"] for r in samples if r["arm"]==t and not r["warmup"]] for t in group}
        for tag,x in data.items():
            summary.append(dict(grid=grid,arm=tag,mean_ms=st.mean(x),median_ms=st.median(x),
                                std_ms=st.stdev(x),vs_archive=st.mean(data["Archive"])/st.mean(x),
                                wins_vs_archive=sum(u<v for u,v in zip(x,data["Archive"]))))
        save(out/"summary.csv",summary)
        print(grid,{k:st.mean(x) for k,x in data.items()},flush=True)


if __name__=="__main__":
    main()
