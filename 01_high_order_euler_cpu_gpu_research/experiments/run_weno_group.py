"""W0-W3 paired A01 x A02 on all A01 grids, with independent CUDA Event samples."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import statistics

import run_ablation as b
from eng_plans import B1
from run_stepwise import FIRST, SIZES

SECOND = "FP_OPT_WENO_RECIPROCAL"
ARMS = ("W0","W1","W2","W3")


def make_plan(winner):
    env = winner["env"]
    incumbent = "W"+env[FIRST]
    plan = {"B1":dict(parent=None, env=B1, build="main", optimization="Validation only",validation_only=True)}
    for i,tag in enumerate(ARMS):
        plan[tag] = dict(parent="B1", timing_parent=incumbent, build="main",
                         optimization=f"face={i&1}, reciprocal={i>>1}",
                         env=env | {FIRST:str(i&1),SECOND:str(i>>1)})
    return plan


def events(args, plan, size, folder, steps):
    n = int(size.split("x")[0])
    arms = [name for name,item in plan.items() if not item.get("validation_only")]
    rng = random.Random(args.seed+1)
    logs = folder/"events"
    logs.mkdir()
    rows = []
    for sample in range(-args.warmup,args.repeats):
        for pos,arm in enumerate(rng.sample(arms,len(arms))):
            name = f"{arm}_{sample}"
            path = logs/(name+".csv")
            env = b.clean_env() | plan[arm]["env"] | dict(FP_CUDA_TIMING="1",FP_OPT_EVENTS=str(path))
            t,count,wall = b.run((args.build_dir/"final_project").resolve(),logs,name,
                                 args.cases[0],n,n,args.final_time,env)
            spans = b.event_totals(b.read_trace(path),count,env)
            if count!=steps or not 0<t<=wall or not all(
                isinstance(spans[k],float) and spans[k]>0 for k in
                ("spatial_time_ms","event_step_ms","rk_time_ms","cfl_time_ms","event_solver_ms")):
                raise ValueError("Invalid Event run "+name)
            rows.append(dict(grid_size=size,experiment_id=arm,sample=sample,position=pos,
                             warmup=sample<0,steps=count,instrumented_solver_ms=t*1000,**spans))
        b.write(folder/"event_samples.csv",rows)
    return {arm:{k:statistics.mean(row[k] for row in rows if row["experiment_id"]==arm and not row["warmup"])
                 for k in ("spatial_time_ms","event_step_ms","rk_time_ms","cfl_time_ms")}
            for arm in arms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run",action="store_true")
    opts = p.parse_args()
    prev = json.loads((opts.previous/"winners.json").read_text(encoding="utf-8"))
    plans = {s:make_plan(prev["grids"][s]) for s in SIZES}
    spec = dict(case=b.CASES[0],final_time=.0125,warmup=b.WARMUP,repeats=b.REPEATS,statistic=b.STATISTIC,previous=opts.previous.resolve(),
                factors=[FIRST,SECOND],plans=plans)
    if not opts.run:
        print(json.dumps(spec,default=str,indent=2))
        return
    out = opts.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    b.put(out/"round.json",spec)
    device=b.gpu_info(b.ROOT/"build-engineering")
    if device!=prev["device"]:
        raise ValueError("A01 device mismatch")
    summary,grids=[],{}
    for size,plan in plans.items():
        folder=out/size
        args=b.params(b.parser().parse_args(["--suite","single","--cases",spec["case"],"--sizes",size,
            "--warmup",str(spec["warmup"]),"--repeats",str(spec["repeats"]),"--final-time",str(spec["final_time"]),
            "--output",str(folder),"--fma-control-dir",str(b.ROOT/"build-eng-strict")]))
        for build,sub in [(args.build_dir,""),(args.fma_control_dir,"strict")]:
            manifest=json.loads((opts.previous/size/sub/"environment.json").read_text(encoding="utf-8"))
            if hashlib.sha256((build/"final_project").read_bytes()).hexdigest()!=manifest["executables"]["main"]["sha256"]:
                raise ValueError("Binary differs from A01")
        rows=b.execute(args,plan,folder,device)
        times={r["experiment_id"]:r["solver_time_ms"] for r in rows if r["correctness_pass"]}
        if set(times)!=set(ARMS):
            raise ValueError("Missing configuration")
        print("Solver",size,times,flush=True)
        ev=events(args,plan,size,folder,rows[0]["steps"])
        print("Events",size,ev,flush=True)
        winner=min(times,key=times.get)
        origin=plan["W0"]["timing_parent"]
        grids[size]=dict(mean_ms=times,winner=winner,incumbent=origin,env=plan[winner]["env"],
                         speedup=times[origin]/times[winner])
        for r in rows:
            arm=r["experiment_id"]
            summary.append(r | ev[arm] | dict(speedup_vs_W0=times["W0"]/times[arm],
                spatial_per_call_us=ev[arm]["spatial_time_ms"]*1000/(3*r["steps"])))
        b.write(out/"group_summary.csv",summary)
    b.put(out/"winners.json",dict(device=device,grids=grids))


if __name__=="__main__":
    main()
