#!/usr/bin/env python3
"""Rank verified solver runs by arithmetic mean after 5 warmups and 10 timed runs by default."""
from datetime import datetime, timezone
import json
import re

from eng_plans import B1, ENGINE, FUSE, SHAPES, opt
from run_ablation import ROOT, execute, gpu_info, params, parser, put


def candidates(stage, env, device, smoke):
    if smoke:
        yield [opt(BLOCK_SHAPE="32x8"),opt(SHARED_STATE_LAYOUT="soa"),
               opt(BLOCK_SHAPE="32x8",FLUX_REUSE="warp_hybrid"),FUSE,
               dict(FP_CUDA_CFL_THREADS="128")][stage]
    elif stage==0:
        for shape in SHAPES[1:]:
            yield opt(BLOCK_SHAPE=shape)
        for count in (2,4):
            yield opt(BLOCK_SHAPE=f"16x{16//count}",OUTPUTS_PER_THREAD=count)
    elif stage==1:
        soa=opt(SHARED_STATE_LAYOUT="soa",SHARED_FLUX_LAYOUT="soa")
        yield soa
        yield soa | opt(GLOBAL_LAYOUT="soa")
        for width in (8,16,32):
            yield soa | opt(GLOBAL_LAYOUT="aosoa",AOSOA_WIDTH=width)
        for pad in (1,2,4):
            yield opt(SHARED_STATE_PAD=pad)
            yield opt(SHARED_FLUX_PAD=pad)
    elif stage==2:
        for shape in ("16x16","32x8"):
            base=opt(BLOCK_SHAPE=shape,OUTPUTS_PER_THREAD=1)
            for kind in ("shared","reuse_buffer","warp_hybrid","cell_centric"):
                if shape=="16x16" and kind in ("warp_hybrid","cell_centric"):
                    continue
                yield base | opt(FLUX_REUSE=kind)
    elif stage==3:
        yield FUSE
        yield FUSE | opt(RK_DEEP_FUSION=1)
        for cf in ("off","atomic","two_stage"):
            fused=FUSE | opt(CFL_FUSION=cf,RK_INPLACE_FINAL=1)
            yield fused
            yield fused | opt(TIMESTEP="device_dt")
            yield fused | opt(TIMESTEP="device_graph",GRAPH="full_step")
        for b in (4,8,16,32):
            fused=FUSE | opt(RK_INPLACE_FINAL=1,GRAPH_BATCH_STEPS=b)
            yield fused | opt(TIMESTEP="device_batch")
            yield fused | opt(TIMESTEP="device_graph",GRAPH="batched")
    elif stage==4:
        for threads,multiple in ((128,1),(128,4),(256,2),(256,8),(512,2),(512,4)):
            yield dict(FP_CUDA_CFL_THREADS=str(threads),FP_CUDA_CFL_BLOCKS=str(multiple*device["sm_count"]))
        yield opt(INTERIOR_FAST_PATH=1)
        yield opt(SKIP_HALO_CORNERS=1)


def resource_limit(env, gpu):
    bx,by=map(int,env.get("FP_OPT_BLOCK_SHAPE","16x16").split("x"))
    if bx*by>gpu["max_threads_per_block"]:
        return "threads exceed device limit"
    h=by*int(env.get("FP_OPT_OUTPUTS_PER_THREAD",1))
    ns=(bx+4+int(env.get("FP_OPT_SHARED_STATE_PAD",0)))*(h+4)
    pad=int(env.get("FP_OPT_SHARED_FLUX_PAD",0))
    x,y=(bx+1+pad)*h,(bx+pad)*(h+1)
    strategy=env.get("FP_OPT_FLUX_REUSE","shared")
    nf={"shared":x+y,"reuse_buffer":max(x,y),"warp_hybrid":y,"cell_centric":y}[strategy]
    if 32*(ns+nf)>max(gpu["max_shared_memory_optin"],gpu["shared_memory_per_block"]):
        return "dynamic shared memory exceeds device limit"
    return None


def main():
    p=parser()
    p.description=__doc__
    p.add_argument("--smoke",action="store_true",help="One challenger per phase")
    p.set_defaults(sizes=["33x31"],cases=["gaussian_advection_2d"],suite="single",warmup=5,repeats=10)
    args=params(p.parse_args())
    if (args.suite!="single" or args.plan or args.ids or args.check_only or args.legacy_exe
            or len(args.sizes)!=1 or len(args.cases)!=1):
        p.error("Use one size and one case per search. Plan, suite, ids, legacy and check-only belong to run_ablation.")
    if args.plan_only:
        print(json.dumps([list(candidates(i,B1,{"sm_count":1},args.smoke)) for i in range(5)],indent=2))
        print("FP_CUDA_CFL_BLOCKS in preview is a multiple of visible device SM count.")
        return
    gpu=gpu_info(args.build_dir)
    identity=re.sub("[^a-zA-Z0-9_-]","_",gpu["gpu_name"])+"_"+args.sizes[0]+"_"+args.cases[0]
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=(args.output or ROOT/"results/autotune"/identity/stamp).resolve()
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(warmup=args.warmup,repeats=args.repeats,selection_metric="mean_ms")
    print("Output",out,protocol,flush=True)
    base=dict(env=B1,parent=None,build="main",optimization="B1")
    best=dict(env=B1|ENGINE,parent="B1",build="main",optimization="Experimental control")
    finalists,decisions,rejected=[],[],[]
    for stage,name in enumerate(("shape","layout","communication","pipeline","cfl","confirm")):
        plan={"B1":base}
        def add(entry):
            if any(r["env"]==entry["env"] and r["build"]==entry["build"] for r in plan.values()):
                return
            reason=resource_limit(entry["env"],gpu)
            if reason:
                rejected.append(dict(stage=name,config=entry,reason=reason))
            else:
                plan[f"S{stage}_{len(plan):02}"]=entry
        if stage<5:
            add(best)
            for change in candidates(stage,best["env"],gpu,args.smoke):
                add(dict(env=best["env"]|change,parent="B1",build=best["build"],
                         optimization=name+" "+str(change)))
            if stage==1:
                for i,build in enumerate(args.reg_build_dir):
                    add(dict(best,build=f"reg{i}",optimization="Compiler settings "+str(build)))
        else:
            for item in finalists:
                add(item)
        put(out/"skipped.json",rejected)
        results=execute(args,plan,out/name,gpu)
        pool=[r for r in results if stage==5 or r["experiment_id"]!="B1"]
        # Historical summaries stored the median in solver_time_ms. Explicit
        # mean_ms resolves both schemas without reinterpreting archived values.
        winner=min(pool,key=lambda r:float(r["mean_ms"]))
        best=plan[winner["experiment_id"]]
        finalists.append(best)
        decisions.append(dict(stage=name,config=best,measurement=winner,**protocol))
        put(out/"decisions.json",decisions)
    put(out/"selected.json",dict(device=gpu,grid=args.sizes[0],problem=args.cases[0],
        final_time=winner["final_time"],configuration=best,smoke=args.smoke,**protocol,
        builds=json.loads((out/"confirm/environment.json").read_text())["executables"]))
    print("Screening only. Re-run on independent samples before promoting any configuration.")


if __name__=="__main__":
    main()
