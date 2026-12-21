"""Measure the eight HLLC combinations on a common W2 baseline at all three sizes."""
import argparse
import json
from pathlib import Path

import run_ablation as b
from eng_plans import B1
from run_stepwise import SIZES, FIRST
from run_weno_group import SECOND, events

FACTORS = ("FP_OPT_HLLC_PRIMITIVE_REUSE", "FP_OPT_HLLC_RECIPROCAL", "FP_OPT_HLLC_LAZY_BRANCH")
ARMS = tuple(f"H{i}" for i in range(8))


def make_plan(w2):
    if w2.get(FIRST)!="0" or w2.get(SECOND)!="1" or any(k.startswith("FP_OPT_HLLC_") for k in w2):
        raise ValueError("Expected the original W2 configuration with unmodified HLLC")
    plan={"B1":dict(parent=None, env=B1, build="main", optimization="Validation only",validation_only=True)}
    for i,tag in enumerate(ARMS):
        flags={k:str((i>>bit)&1) for bit,k in enumerate(FACTORS)}
        plan[tag]=dict(parent="B1",timing_parent="H0",build="main",env=w2|flags,
                       optimization="W2 + "+", ".join(k[12:].lower()+"="+v for k,v in flags.items()))
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,required=True,help="Completed A02 round")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run",action="store_true")
    opts=p.parse_args()
    def read(path):
        return json.loads((opts.previous/path).read_text(encoding="utf-8"))
    prev=read("winners.json")
    source=read("round.json")
    # Explicit user selection, including 256² where W3 won the previous solver median.
    plans={s:make_plan(source["plans"][s]["W2"]["env"]) for s in SIZES}
    spec=dict(case=source["case"],final_time=source["final_time"],warmup=b.WARMUP,repeats=b.REPEATS,statistic=b.STATISTIC,
              previous=opts.previous.resolve(),fixed_weno="W2",factors=FACTORS,plans=plans)
    if not opts.run:
        print(json.dumps(spec,default=str,indent=2))
        return
    out=opts.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    b.put(out/"round.json",spec)
    device=b.gpu_info(b.ROOT/"build-engineering")
    if device!=prev["device"]:
        raise ValueError("A02 device mismatch")
    summary,grids=[],{}
    for size,plan in plans.items():
        folder=out/size
        args=b.params(b.parser().parse_args(["--suite","single","--cases",spec["case"],"--sizes",size,
            "--warmup",str(spec["warmup"]),"--repeats",str(spec["repeats"]),"--final-time",str(spec["final_time"]),
            "--output",str(folder),"--fma-control-dir",str(b.ROOT/"build-eng-strict")]))
        for build,sub in [(args.build_dir,""),(args.fma_control_dir,"strict")]:
            manifest=read(Path(size)/sub/"environment.json")
            if b.cache(build)!=manifest["compiler_settings"]["main"]:
                raise ValueError("Compiler settings differ from A02")
        rows=b.execute(args,plan,folder,device)
        times={r["experiment_id"]:r["solver_time_ms"] for r in rows if r["correctness_pass"]}
        if set(times)!=set(ARMS):
            raise ValueError("Missing configuration")
        print("Solver",size,times,flush=True)
        ev=events(args,plan,size,folder,rows[0]["steps"])
        print("Spatial",size,{k:v["spatial_time_ms"] for k,v in ev.items()},flush=True)
        winner=min(times,key=times.get)
        grids[size]=dict(mean_ms=times,winner=winner,incumbent="H0",env=plan[winner]["env"],
                         speedup=times["H0"]/times[winner])
        for r in rows:
            arm=r["experiment_id"]
            summary.append(r | ev[arm] | dict(speedup_vs_H0=times["H0"]/times[arm],
                spatial_per_call_us=ev[arm]["spatial_time_ms"]*1000/(3*r["steps"])))
        b.write(out/"group_summary.csv",summary)
    b.put(out/"winners.json",dict(device=device,grids=grids))


if __name__=="__main__":
    main()
