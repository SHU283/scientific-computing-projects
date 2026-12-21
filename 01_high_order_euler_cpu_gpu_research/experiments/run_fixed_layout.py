"""Compare shared layouts, global layouts, or block shapes on the fixed faces path."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from cfl_opt01 import read_trace, run
from eng_check import Reference, history
from run_fixed_round import (GRIDS, CASE, STOP, WARMUP, REPEATS, bench, load, save,
                             STATE_PAD, FLUX_PAD, PAD_WIDTHS, BLOCK_FLAG, OUTPUT_FLAG,
                             sha, write)
from run_fixed_step import GLOBAL_NAMES, ROOT, read_mask

LAYOUTS = {"M0":0, "A07s":1, "A07f":2, "A07":3}
FLAG = "FP_WENO3_FIXED_LAYOUT"
GLOBAL_FLAG = "FP_WENO3_FIXED_GLOBAL"
FORMATS = {"G0":"aos", "A08":"soa", "A09":"aosoa32", "A09w8":"aosoa8", "A09w16":"aosoa16"}
SHAPES = {"B16x16":(16,16,1), "B8x8":(8,8,1), "B16x8":(16,8,1),
          "B32x4":(32,4,1), "B32x8":(32,8,1), "B8x32":(8,32,1),
          "B32x16":(32,16,1), "K2":(16,8,2), "K4":(16,4,4)}
SHAPE_PAIR = {"B16x16":(16,16,1), "B16x16K2":(16,16,2)}
PADS = {f"S{s}F{f}":(s,f) for s in PAD_WIDTHS for f in PAD_WIDTHS}


def design(previous, seed, global_layout=False, shape=False, shape_pair=False, padding=False):
    shape = shape or shape_pair
    if sum((global_layout,shape,padding))>1:
        raise ValueError("Choose only one layout, shape or padding experiment")
    prior = load(previous/"winners.json")
    spec = dict(previous=previous, seed=seed, device=prior["device"], case=CASE,
                final_time=STOP, warmup=WARMUP, repeats=REPEATS, statistic="mean",
                fixed_masks={}, fixed_layouts={}, parents={}, plans={})
    if global_layout or shape or padding:
        spec["fixed_globals"] = {}
    if padding:
        spec.update(fixed_shapes={},fixed_pads={})
    if shape:
        spec["fixed_shapes"] = {}
        shapes = SHAPE_PAIR if shape_pair else SHAPES
        if shape_pair:
            spec["shape_pair"] = True
    for grid in GRIDS:
        env = prior["grids"][grid]["env"]
        mask = read_mask(grid,env)
        if padding:
            layout = int(env[FLAG])
            storage = GLOBAL_NAMES.index(env[GLOBAL_FLAG])
            block = "B16x16" if grid=="256x256" else "B8x32"
            if (prior["grids"][grid]["winner"]!=block or env[BLOCK_FLAG]!=block[1:]
                    or env[OUTPUT_FLAG]!="1" or STATE_PAD in env or FLUX_PAD in env or
                    (mask,layout,storage)!={"256x256":(54,0,2),"600x600":(26,3,2),"1024x1024":(58,0,1)}[grid]):
                raise ValueError(f"{grid}: the A11 sweep requires the original A10 winner")
            spec["fixed_masks"][grid] = dict.fromkeys(PADS,mask)
            spec["fixed_layouts"][grid] = dict.fromkeys(PADS,layout)
            spec["fixed_globals"][grid] = dict.fromkeys(PADS,storage)
            spec["fixed_shapes"][grid] = dict.fromkeys(PADS,list(SHAPES[block]))
            spec["fixed_pads"][grid] = {t:list(v) for t,v in PADS.items()}
            spec["parents"][grid] = dict.fromkeys(PADS,"S0F0")
            spec["plans"][grid] = {t:env | {STATE_PAD:str(s),FLUX_PAD:str(f)}
                                   for t,(s,f) in PADS.items()}
            continue
        if shape:
            layout = int(env[FLAG])
            global_id = GLOBAL_NAMES.index(env[GLOBAL_FLAG])
            if (mask,layout,global_id) != {
                    "256x256":(54,0,2), "600x600":(26,3,2), "1024x1024":(58,0,1)}[grid]:
                raise ValueError(f"{grid}: start the shape experiment from its A08/A09 winner")
            spec["fixed_masks"][grid] = dict.fromkeys(shapes,mask)
            spec["fixed_layouts"][grid] = dict.fromkeys(shapes,layout)
            spec["fixed_globals"][grid] = dict.fromkeys(shapes,global_id)
            spec["fixed_shapes"][grid] = {t:list(v) for t,v in shapes.items()}
            spec["parents"][grid] = dict.fromkeys(shapes,"B16x16")
            spec["plans"][grid] = {
                t:env | {BLOCK_FLAG:f"{bx}x{by}", OUTPUT_FLAG:str(k)}
                for t,(bx,by,k) in shapes.items()}
            continue
        if global_layout:
            if GLOBAL_FLAG in env or (mask,int(env[FLAG])) != {
                    "256x256":(54,0),"600x600":(26,3),"1024x1024":(58,0)}[grid]:
                raise ValueError("Start A08/A09 from the selected A07 shared layouts")
            spec["fixed_masks"][grid] = dict.fromkeys(FORMATS,mask)
            spec["fixed_layouts"][grid] = dict.fromkeys(FORMATS,int(env[FLAG]))
            spec["fixed_globals"][grid] = {tag:i for i,tag in enumerate(FORMATS)}
            spec["parents"][grid] = dict.fromkeys(FORMATS,"G0")
            spec["plans"][grid] = {t:env | {GLOBAL_FLAG:v} for t,v in FORMATS.items()}
            continue
        if FLAG in env:
            raise ValueError("Start A07 from the pre-layout arithmetic winners")
        spec["fixed_masks"][grid] = dict.fromkeys(LAYOUTS,mask)
        spec["fixed_layouts"][grid] = LAYOUTS.copy()
        spec["parents"][grid] = dict.fromkeys(LAYOUTS,"M0")
        spec["plans"][grid] = {t:env | {FLAG:str(v)} for t,v in LAYOUTS.items()}
    return spec


def validate_layout(folder, grid, group, exe, clean, previous, *, strict=False, controlled=False):
    n,steps = int(grid.split("x")[0]), GRIDS[grid]
    logs = folder/"logs"
    logs.mkdir(parents=True)
    state = logs/"candidate.bin"
    winner = load(previous/"winners.json")["grids"][grid]["winner"]
    with (previous/"correctness.csv").open() as f:
        [old] = [r for r in csv.DictReader(f) if r["grid"]==grid and r["arm"]==winner]
    prior = history(read_trace(previous/grid/"logs"/(winner+".trace")),steps,STOP)
    def launch(tag, arm, stop, trace=None):
        env = clean | group[arm] | dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",
                                        FP_CUDA_CFL_STATE=str(state))
        if trace:
            env["FP_CUDA_CFL_TRACE"] = str(trace)
        _,count,_ = run(exe,logs,tag,CASE,n,n,stop,env)
        lines = (logs/(tag+".log")).read_text().splitlines()
        if (count!=(steps if stop else 0) or state.stat().st_size!=n*n*32
                or f"WENO_FIXED {env['FP_WENO3_FAST_ARITH']} faces=1 split=1" not in lines
                or f"WENO_LAYOUT {env[FLAG]}" not in lines
                or (GLOBAL_FLAG in env and f"WENO_GLOBAL {env[GLOBAL_FLAG]}" not in lines)
                or (BLOCK_FLAG in env and f"WENO_SHAPE {env[BLOCK_FLAG]} k={env[OUTPUT_FLAG]}" not in lines)
                or (STATE_PAD in env and f"WENO_PAD state={env[STATE_PAD]} flux={env[FLUX_PAD]}" not in lines)
                or not any(x.startswith("WENO_OPT ") and x.endswith("engine=0") for x in lines)):
            raise ValueError(f"{grid}/{tag}: unexpected workload or kernel")
        raw = state.read_bytes()
        state.unlink()
        return raw
    base = next(iter(group))
    initial = launch("initial",base,0.)
    checks = []
    cache = {}
    for arm in group:
        trace = logs/(arm+".trace")
        raw = launch(arm+"_check",arm,STOP,trace)
        h = history(read_trace(trace),steps,STOP)
        if arm==base:
            ref = Reference(raw,h,initial,CASE)
        # A distinct strict build must first match exactly. Rounded states never win.
        diagnostic = controlled and (arm in ("K2","K4","B16x16K2") or
                                     (STATE_PAD in group[arm] and arm!=base)) and raw != ref.raw
        key = (hashlib.sha256(raw).digest(),tuple(h),diagnostic)
        if key not in cache:
            cache[key] = ref.compare(raw,h,{},contraction_control=diagnostic)
        verdict = cache[key]
        checks.append(dict(grid=grid,arm=arm,steps=steps,**verdict))
        if (not verdict["correctness_pass"] or old["correctness_pass"]!="True"
                or (not strict and (h!=prior or
                    (not diagnostic and verdict["state_sha256"]!=old["state_sha256"])))):
            write(folder/"failed.json", checks[-1])
            raise ValueError(f"{grid}/{arm}: differs from the selected parent solution")
    save(folder/"correctness.csv",checks)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--build-dir",type=Path,default=ROOT/"build")
    p.add_argument("--strict-dir",type=Path,default=ROOT/"strict")
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=1701)
    p.add_argument("--run",action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--global-layout",action="store_true",help="Compare global SoA and AoSoA with the A07 winner")
    modes.add_argument("--shape",action="store_true",help="Compare block shapes and outputs using the A08/A09 winners")
    modes.add_argument("--shape-pair",action="store_true",help="Only compare 16x16 blocks with one vs two outputs along y")
    modes.add_argument("--padding",action="store_true",help="Sweep shared state and flux row padding at fixed A10 geometry")
    args = p.parse_args()
    spec = design(args.previous,args.seed,args.global_layout,args.shape,args.shape_pair,args.padding)
    args.shape = args.shape or args.shape_pair
    if not args.run:
        print(json.dumps(spec,indent=2,default=str))
        return
    if not args.output:
        p.error("--run needs a fresh --output directory")
    clean = {k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    build = args.build_dir.resolve()
    exe = build/"final_project"
    if json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean))!=spec["device"]:
        p.error("Device or CUDA changed")
    cache = (build/"CMakeCache.txt").read_text()
    if args.global_layout and "FP_FIXED_SET:STRING=global" not in cache:
        p.error("Use -DFP_FIXED_SET=global")
    if args.shape and "FP_FIXED_SET:STRING=shape" not in cache.splitlines():
        p.error("Use -DFP_FIXED_SET=shape")
    if args.padding and "FP_FIXED_SET:STRING=padding" not in cache.splitlines():
        p.error("Use -DFP_FIXED_SET=padding")
    if "FP_STRICT_FP:BOOL=OFF" not in cache or "CMAKE_BUILD_TYPE:STRING=Release" not in cache:
        p.error("Use regular Release for timing")
    spec["current_sha256"] = sha(exe)
    if args.shape or args.padding:
        control = args.strict_dir.resolve()
        strict_exe = control/"final_project"
        flags = (control/"CMakeCache.txt").read_text().splitlines()
        spec["strict_sha256"] = sha(strict_exe)
        selector = "padding" if args.padding else "shape"
        if (not {"FP_FIXED_SET:STRING="+selector,"FP_STRICT_FP:BOOL=ON",
                 "CMAKE_BUILD_TYPE:STRING=Release"}.issubset(flags)
                or spec["strict_sha256"]==spec["current_sha256"]):
            p.error("Use a separate strict Release build for this control")
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",spec)
    checks, summary, grids = [], [], {}
    for grid,group in spec["plans"].items():
        if args.shape or args.padding:
            validate_layout(out/"strict"/grid,grid,group,strict_exe,clean,args.previous,strict=True)
        batch = validate_layout(out/grid,grid,group,exe,clean,args.previous,controlled=args.shape or args.padding)
        checks.extend(batch)
        save(out/"correctness.csv",checks)
        print("BITWISE",grid,[r["arm"] for r in batch if r["bitwise_state"]],flush=True)
    for grid,group in spec["plans"].items():
        means,rows = bench(out,grid,group,spec["parents"][grid],spec["fixed_masks"][grid],
                           exe,clean,args.seed)
        for r in rows:
            r["layout"] = spec["fixed_layouts"][grid][r["arm"]]
            if "fixed_globals" in spec:
                r["global_layout"] = spec["fixed_globals"][grid][r["arm"]]
            if "fixed_shapes" in spec:
                r["bx"],r["by"],r["outputs"] = spec["fixed_shapes"][grid][r["arm"]]
            if args.padding:
                r["state_pad"],r["flux_pad"] = spec["fixed_pads"][grid][r["arm"]]
            summary.append(r)
        save(out/"summary.csv",summary)
        eligible = [r["arm"] for r in checks if r["grid"]==grid and
                    r["bitwise_state"] and r["bitwise_trace"]]
        winner = min(eligible,key=means.get)
        grids[grid] = dict(winner=winner,env=group[winner],mean_ms=means,
                           speedup=means[next(iter(group))]/means[winner])
        print("SELECT",grid,winner,means,flush=True)
    write(out/"winners.json",dict(device=spec["device"],grids=grids))


if __name__=="__main__":
    main()
