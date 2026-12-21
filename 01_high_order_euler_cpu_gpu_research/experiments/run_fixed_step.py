"""Continue one feature at a time on the original, statically tiled CUDA path."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from run_fixed_round import (GRIDS, WARMUP, REPEATS, CASE, STOP, bench, validate,
                             STATE_PAD, FLUX_PAD, PAD_WIDTHS,
                             BLOCK_FLAG, OUTPUT_FLAG, FIXED_SHAPES, flags, load, save, sha, write)

ROOT = Path(__file__).resolve().parents[1]
BITS = dict(WENO_FACE_REUSE=1, WENO_RECIPROCAL=2, HLLC_PRIMITIVE_REUSE=4,
            HLLC_RECIPROCAL=8, HLLC_LAZY_BRANCH=16, REGISTER_LIFETIME=32)
ALIASES = dict(base=0, weno=2, rho=8, both=10)
COMPILED = {0,1,2,3,8} | set(range(2,63,4))
LAYOUT = "FP_WENO3_FIXED_LAYOUT"
GLOBAL = "FP_WENO3_FIXED_GLOBAL"
GLOBAL_NAMES = ("aos","soa","aosoa32","aosoa8","aosoa16")
TABLES = {"SHARED_STATE_LAYOUT":1, "SHARED_FLUX_LAYOUT":2}
BLOCKS = tuple(block for block,k in FIXED_SHAPES if k=="1")
PADDING = {"SHARED_STATE_PAD":STATE_PAD,"SHARED_FLUX_PAD":FLUX_PAD}
PAD_OPTIONS = tuple(map(str,PAD_WIDTHS))


def read_shape(grid, env):
    if BLOCK_FLAG not in env and OUTPUT_FLAG not in env:
        return None
    pair=env.get(BLOCK_FLAG),env.get(OUTPUT_FLAG)
    if (GLOBAL not in env or not all(isinstance(v,str) for v in pair) or pair not in FIXED_SHAPES):
        raise ValueError(f"{grid}: expected a supported fixed block and output count with a global layout")
    return FIXED_SHAPES[pair]


def read_pads(grid,env):
    if STATE_PAD not in env and FLUX_PAD not in env:
        return None
    pair = env.get(STATE_PAD),env.get(FLUX_PAD)
    if read_shape(grid,env) is None or any(v not in PAD_OPTIONS for v in pair):
        raise ValueError(f"{grid}: expected fixed block and two padding settings in {PAD_OPTIONS}")
    return tuple(map(int,pair))


def read_mask(grid, env):
    env = env.copy()
    if read_pads(grid,env) is not None:
        del env[STATE_PAD],env[FLUX_PAD]
    if read_shape(grid,env) is not None:
        del env[BLOCK_FLAG],env[OUTPUT_FLAG]
    if env.pop(GLOBAL,"aos") not in GLOBAL_NAMES:
        raise ValueError(f"{grid}: invalid global layout")
    if env.pop(LAYOUT,"0") not in ("0","1","2","3"):
        raise ValueError(f"{grid}: invalid shared layout")
    raw = env.get("FP_WENO3_FAST_ARITH","")
    mask = ALIASES.get(raw)
    if mask is None and raw.startswith("mask") and raw[4:].isdigit():
        mask = int(raw[4:])
    if mask not in COMPILED or env != flags(grid,mask) | {"FP_WENO3_FAST_ARITH":raw}:
        raise ValueError(f"{grid}: expected a verified fixed-faces parent, its original CFL and split RK")
    return mask


def make_pair(grid, env, change):
    current = read_mask(grid,env)
    name,_,value = change.removeprefix("FP_OPT_").partition("=")
    if name not in BITS or value not in ("0","1","toggle"):
        raise ValueError("Use a dedicated compiled feature and 0, 1 or toggle. No automatic generic fallback.")
    bit=BITS[name]
    trial = current ^ bit if value=="toggle" else (current & ~bit) | (bit*int(value))
    if trial==current:
        raise ValueError(f"{grid}: {change} already present")
    if trial not in COMPILED:
        raise ValueError(f"{grid}: mask{trial} requires a new fixed kernel specialization")
    return dict(Current=current,Trial=trial)


def step_plan(grid, env, change):
    mask = read_mask(grid,env)
    layout = int(env.get(LAYOUT,"0"))
    name,_,value = (change or "").removeprefix("FP_OPT_").partition("=")
    if name in PADDING:
        if read_shape(grid,env) is None:
            raise ValueError("Padding requires a fixed A10 shape")
        key=PADDING[name]
        current={STATE_PAD:"0",FLUX_PAD:"0"} | env
        if value=="toggle":
            value="1" if current[key]=="0" else "0"
        if value not in PAD_OPTIONS or current[key]==value:
            raise ValueError(f"{grid}: choose a different padding value from {PAD_OPTIONS}")
        return (dict(Current=mask,Trial=mask),dict(Current=layout,Trial=layout),
                dict(Current=current,Trial=current | {key:value}))
    if name=="BLOCK_SHAPE":
        if GLOBAL not in env:
            raise ValueError(f"{grid}: BLOCK_SHAPE needs a fixed global layout parent")
        if env.get(OUTPUT_FLAG,"1")!="1":
            raise ValueError(f"{grid}: BLOCK_SHAPE requires one output per thread in Current")
        block=env.get(BLOCK_FLAG,"16x16")
        if value not in BLOCKS or value==block:
            raise ValueError(f"{grid}: select a different K=1 block shape from {BLOCKS}")
        current=env | {BLOCK_FLAG:block,OUTPUT_FLAG:"1"}
        return (dict(Current=mask,Trial=mask),dict(Current=layout,Trial=layout),
                dict(Current=current,Trial=current | {BLOCK_FLAG:value}))
    if name=="GLOBAL_LAYOUT":
        if value not in GLOBAL_NAMES or value==env.get(GLOBAL,"aos"):
            raise ValueError(f"{grid}: select a different global layout from {GLOBAL_NAMES}")
        masks = dict(Current=mask,Trial=mask)
        layouts = dict(Current=layout,Trial=layout)
    elif name in TABLES:
        if value not in ("aos","soa","toggle"):
            raise ValueError("Shared layout accepts aos, soa or toggle")
        bit = TABLES[name]
        trial = layout ^ bit if value=="toggle" else (layout & ~bit) | (bit if value=="soa" else 0)
        if trial==layout:
            raise ValueError(f"{grid}: {change} already present")
        masks = dict(Current=mask,Trial=mask)
        layouts = dict(Current=layout,Trial=trial)
    else:
        masks = make_pair(grid,env,change) if change else dict(Current=mask)
        layouts = dict.fromkeys(masks,layout)
    plans = {t:flags(grid,m) | {LAYOUT:str(layouts[t])} for t,m in masks.items()}
    if GLOBAL in env or name=="GLOBAL_LAYOUT":
        for tag,plan in plans.items():
            plan[GLOBAL] = value if name=="GLOBAL_LAYOUT" and tag=="Trial" else env.get(GLOBAL,"aos")
    if BLOCK_FLAG in env:
        for plan in plans.values():
            plan[BLOCK_FLAG],plan[OUTPUT_FLAG]=env[BLOCK_FLAG],env[OUTPUT_FLAG]
            if STATE_PAD in env:
                plan[STATE_PAD],plan[FLUX_PAD]=env[STATE_PAD],env[FLUX_PAD]
    return masks,layouts,plans


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,help="Directory containing the last fixed winners.json")
    p.add_argument("--change",help="Arithmetic 0/1 or shared layout aos/soa, or toggle. Registered: "+", ".join(BITS | TABLES)+". GLOBAL_LAYOUT accepts "+", ".join(GLOBAL_NAMES) + ". BLOCK_SHAPE (K=1) accepts "+", ".join(BLOCKS)+". SHARED_STATE_PAD / SHARED_FLUX_PAD accept 0, 1, 2, 4 or toggle")
    p.add_argument("--run",action="store_true",help="Execute. Without this flag only preview.")
    p.add_argument("--build-dir",type=Path,default=ROOT/"build")
    p.add_argument("--strict-dir",type=Path,default=ROOT/"strict")
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=1701)
    args=p.parse_args(argv)
    if args.run and not args.change: p.error("--run requires an explicit change")
    previous=args.previous or ROOT/load(ROOT/"experiments"/"fixed_baseline.json")["directory"]
    prior=load(previous/"winners.json")
    masks,layouts,parents,plans={},{},{},{}
    for grid in GRIDS:
        env=prior["grids"][grid]["env"]
        try:
            masks[grid],layouts[grid],plans[grid]=step_plan(grid,env,args.change)
        except ValueError as exc:
            p.error(str(exc))
        parents[grid]=dict.fromkeys(masks[grid],"Current")
    spec=dict(previous=previous,case=CASE,final_time=STOP,device=prior["device"],change=args.change,
              fixed_masks=masks,fixed_layouts=layouts,parents=parents,plans=plans,seed=args.seed,warmup=WARMUP,
              repeats=REPEATS,statistic="mean")
    if any(GLOBAL in group["Current"] for group in plans.values()):
        if not all(GLOBAL in group["Current"] for group in plans.values()):
            p.error("Global layout is missing from some parent grids")
        spec["fixed_globals"]={g:{t:GLOBAL_NAMES.index(e[GLOBAL]) for t,e in group.items()}
                               for g,group in plans.items()}
    if any(BLOCK_FLAG in group["Current"] for group in plans.values()):
        if not all(BLOCK_FLAG in group["Current"] for group in plans.values()):
            p.error("Fixed block and output settings are missing from some parent grids")
        spec["fixed_shapes"]={g:{t:list(read_shape(g,e)) for t,e in group.items()}
                              for g,group in plans.items()}
    if any(STATE_PAD in group["Current"] for group in plans.values()):
        if not all(STATE_PAD in group["Current"] for group in plans.values()):
            p.error("Padding is missing from some parent grids")
        spec["fixed_pads"]={g:{t:list(read_pads(g,e)) for t,e in group.items()}
                            for g,group in plans.items()}
    if not args.run:
        print(json.dumps(spec,indent=2,default=str))
        return
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    build=args.build_dir.resolve()
    binary=build/"final_project"
    if json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean,text=True))!=prior["device"]:
        p.error("Parent device or CUDA combination changed")
    if "FP_STRICT_FP:BOOL=OFF" not in (build/"CMakeCache.txt").read_text():
        p.error("Use the default floating-point build for timing")
    cache=(build/"CMakeCache.txt").read_text().splitlines()
    fixed_set=next((s.split("=",1)[1] for s in cache if s.startswith("FP_FIXED_SET:STRING=")),None)
    if fixed_set is None:
        p.error("Rebuild with the current fixed-layout selector before timing")
    for grid,mm in masks.items():
        for tag,m in mm.items():
            layout=layouts[grid][tag]
            fmt=plans[grid][tag].get(GLOBAL,"aos")
            if "fixed_pads" in spec or fixed_set=="padding":
                if fixed_set!="padding" or "fixed_pads" not in spec:
                    p.error("A11 requires both padding flags and -DFP_FIXED_SET=padding")
                shape=tuple(spec["fixed_shapes"][grid][tag])
                if (m,layout,GLOBAL_NAMES.index(fmt),shape) not in {
                        (54,0,2,(16,16,1)),(26,3,2,(8,32,1)),(58,0,1,(8,32,1))}:
                    p.error(f"{grid}/{tag}: not compiled into the A11 padding set")
                continue
            if "fixed_shapes" in spec or fixed_set=="shape":
                if fixed_set!="shape" or "fixed_shapes" not in spec:
                    p.error("An A10 parent requires its shape flags and -DFP_FIXED_SET=shape together")
                if (m,layout,GLOBAL_NAMES.index(fmt)) not in {(54,0,2),(26,3,2),(58,0,1)}:
                    p.error(f"{grid}/{tag}: mask{m}, layout {layout}, {fmt} needs a new fixed shape specialization")
                continue
            if fmt!="aos" and fixed_set!="global":
                p.error("Global SoA/AoSoA requires -DFP_FIXED_SET=global")
            if fixed_set=="global" and (m,layout) not in {(54,0),(26,3),(58,0)} and not (
                    fmt=="aos" and layout==0 and m in {0,2,8,10}):
                p.error(f"mask{m} shared layout {layout} is not compiled into the global layout set")
            if fixed_set=="arithmetic" and layout!=0:
                p.error("This parent needs -DFP_FIXED_SET=layout or all")
            if fixed_set=="layout" and m not in {22,26,54,58} and (layout or m not in {0,2,8,10}):
                p.error(f"mask{m} layout {layout} requires -DFP_FIXED_SET=all")
    spec["fixed_set"]=fixed_set
    spec["current_sha256"]=sha(binary)
    strict=args.strict_dir.resolve()/"final_project"
    if any(1 in mm.values() for mm in masks.values()):
        if "FP_STRICT_FP:BOOL=ON" not in (strict.parent/"CMakeCache.txt").read_text():
            p.error("The face-only control requires a strict build")
        spec["strict_sha256"]=sha(strict)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=(args.output or ROOT/"results"/"stepwise"/("fixed-"+stamp)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",spec)
    checks,summary,grids=[],[],{}
    for grid,group in plans.items():
        if 1 in masks[grid].values():
            validate(out/grid/"strict",grid,{"W0":0,"W1":1},strict,clean,strict=True)
        formats={t:e[GLOBAL] for t,e in group.items()} if "fixed_globals" in spec else None
        shapes=spec.get("fixed_shapes",{}).get(grid)
        pads=spec.get("fixed_pads",{}).get(grid)
        checks.extend(validate(out/grid,grid,masks[grid],binary,clean,layouts=layouts[grid],
                               formats=formats,shapes=shapes,pads=pads))
        save(out/"correctness.csv",checks)
        means,rows=bench(out,grid,group,parents[grid],masks[grid],binary,clean,args.seed)
        for r in rows:
            r["layout"]=layouts[grid][r["arm"]]
            if formats:
                r["global_layout"]=spec["fixed_globals"][grid][r["arm"]]
            if shapes:
                r["bx"],r["by"],r["outputs"]=shapes[r["arm"]]
            if pads:
                r["state_pad"],r["flux_pad"]=pads[r["arm"]]
            summary.append(r)
        save(out/"summary.csv",summary)
        winner=min(group,key=means.get)
        grids[grid]=dict(winner=winner,env=group[winner],mean_ms=means,
                         speedup=means["Current"]/means[winner])
        print(grid,winner,means,flush=True)
    write(out/"winners.json",dict(device=prior["device"],grids=grids))
    print(out)


if __name__=="__main__":
    main()
