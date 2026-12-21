#!/usr/bin/env python3
"""Profile fixed-tile kernels after timing: python3 -u experiments/profile_fast_faces.py fast --build-dir build."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from profile_weno_group import ROOT, TOOLS, put, run_job, validate_raw

NAME = "fp_cuda_weno3_tiled_rhs_kernel"
BITS = {"base":(1,0,0),"weno":(1,1,0),"rho":(1,0,1),"both":(1,1,1)}
LEGACY_MASKS = {"base":0,"weno":2,"rho":8,"both":10}
A07_LAYOUTS = {"M0":0,"A07s":1,"A07f":2,"A07":3}
GLOBAL_ARMS = {"G0":0,"A08":1,"A09":2,"A09w8":3,"A09w16":4}
GLOBAL_NAMES = ("aos","soa","aosoa32","aosoa8","aosoa16")
GLOBAL_PARENTS = {"256x256":(54,0),"600x600":(26,3),"1024x1024":(58,0)}
SHAPE_PARENTS = {"256x256":(54,0,2),"600x600":(26,3,2),"1024x1024":(58,0,1)}
SHAPE_ARMS = {"B16x16":[16,16,1],"B8x8":[8,8,1],"B16x8":[16,8,1],"B32x4":[32,4,1],
              "B32x8":[32,8,1],"B8x32":[8,32,1],"B32x16":[32,16,1],"K2":[16,8,2],"K4":[16,4,4]}
SHAPE_FLAGS = {"FP_WENO3_FIXED_BLOCK","FP_WENO3_FIXED_OUTPUTS"}
SHAPE_PAIR = {"B16x16":[16,16,1],"B16x16K2":[16,16,2]}
SUPPORTED_SHAPES = (SHAPE_ARMS | SHAPE_PAIR).values()
PAD_VALUES = (0,1,2,4)
PAD_ARMS = {f"S{s}F{f}":[s,f] for s in PAD_VALUES for f in PAD_VALUES}
PAD_FLAGS = ("FP_WENO3_FIXED_STATE_PAD","FP_WENO3_FIXED_FLUX_PAD")
PAD_SHAPES = {"256x256":[16,16,1],"600x600":[8,32,1],"1024x1024":[8,32,1]}
CALLS = {"256x256":84,"600x600":195,"1024x1024":333}
FIELDS = ("grid","arm","nsys_ms","ncu_us","registers","occupancy_pct","fp64_ops",
          "warp_instructions","bank_conflicts","local_sectors","register_limit_blocks",
          "kernel_name","shared_wavefronts","shared_load_wavefronts","shared_store_wavefronts",
          "nsys_calls","nsys_mean_us","nsys_kernel_name","status")


def profile_matrix(spec):
    plans=spec["plans"]
    if not plans or set(plans)-CALLS.keys():
        raise ValueError("Expected one or more of "+", ".join(CALLS))
    fixed=spec.get("fixed_masks")
    if "fixed_masks" in spec and (not isinstance(fixed,dict) or set(fixed)!=set(plans)):
        raise ValueError("fixed_masks and plans grids differ")
    layouts=spec.get("fixed_layouts")
    if "fixed_layouts" in spec and (fixed is None or not isinstance(layouts,dict) or set(layouts)!=set(plans)):
        raise ValueError("fixed_layouts requires matching fixed_masks and plans grids")
    globals_by_grid=spec.get("fixed_globals")
    if "fixed_globals" in spec and (layouts is None or not isinstance(globals_by_grid,dict)
                                     or set(globals_by_grid)!=set(plans)):
        raise ValueError("fixed_globals requires matching fixed_layouts and plans grids")
    shapes=spec.get("fixed_shapes")
    expected_shapes=SHAPE_PAIR if spec.get("shape_pair") else SHAPE_ARMS
    if spec.get("shape_pair") and shapes is None:
        raise ValueError("The 16x16 output pair requires fixed_shapes")
    if "fixed_shapes" in spec and (globals_by_grid is None or not isinstance(shapes,dict) or set(shapes)!=set(plans)):
        raise ValueError("fixed_shapes requires matching fixed_globals and plans grids")
    pads=spec.get("fixed_pads")
    if "fixed_pads" in spec and (shapes is None or spec.get("shape_pair") or not isinstance(pads,dict)
                                 or set(pads)!=set(plans)):
        raise ValueError("fixed_pads requires matching fixed_shapes and the nine-arm A10 parent")
    matrix={}
    for size,group in plans.items():
        tags=set(group)-{"archive"}
        pair=tags=={"Current","Trial"}
        if pads is not None:
            if set(pads[size])!=tags or (not pair and (tags!=set(PAD_ARMS) or pads[size]!=PAD_ARMS)):
                raise ValueError(f"{size} requires the 16 A11 state/flux padding combinations")
            for arm,values in pads[size].items():
                if values not in PAD_ARMS.values() or any(type(v) is not int or group[arm].get(key)!=str(v)
                                                          for key,v in zip(PAD_FLAGS,values)):
                    raise ValueError(f"{size} invalid state/flux padding for {arm}")
            if pair and sum(a!=b for a,b in zip(pads[size]["Current"],pads[size]["Trial"]))!=1:
                raise ValueError(f"{size} paired padding must change exactly one pitch")
        elif any(key in group[arm] for arm in tags for key in PAD_FLAGS):
            raise ValueError(f"{size} fixed state and flux padding require fixed_pads")
        if shapes is not None:
            shape_map=shapes[size]
            required=dict.fromkeys(tags,PAD_SHAPES[size]) if pads is not None else expected_shapes
            if (not isinstance(shape_map,dict) or set(shape_map)!=tags or
                    ((not pair or spec.get("shape_pair") or pads is not None) and shape_map!=required)):
                raise ValueError(f"{size} does not match the selected block experiment")
            for arm,shape in shape_map.items():
                if shape not in SUPPORTED_SHAPES or any(type(v) is not int for v in shape):
                    raise ValueError(f"{size} invalid block shape for {arm}")
                bx,by,k=shape
                if (group[arm].get("FP_WENO3_FIXED_BLOCK")!=f"{bx}x{by}"
                        or group[arm].get("FP_WENO3_FIXED_OUTPUTS")!=str(k)):
                    raise ValueError(f"{size} fixed block or outputs do not match {arm}")
        elif any(SHAPE_FLAGS.intersection(group[arm]) for arm in tags):
            raise ValueError(f"{size} fixed block and outputs require fixed_shapes")
        if globals_by_grid is not None:
            paths=globals_by_grid[size]
            if not isinstance(paths,dict) or set(paths)!=tags or (not pair and shapes is None and paths!=GLOBAL_ARMS):
                raise ValueError(f"{size} requires G0, A08, A09, A09w8, A09w16 or Current, Trial")
            for arm,path in paths.items():
                if (type(path) is not int or path not in range(len(GLOBAL_NAMES))
                        or group[arm].get("FP_WENO3_FIXED_GLOBAL")!=GLOBAL_NAMES[path]):
                    raise ValueError(f"{size} invalid fixed global layout for {arm}")
        elif any("FP_WENO3_FIXED_GLOBAL" in group[arm] for arm in tags):
            raise ValueError(f"{size} FP_WENO3_FIXED_GLOBAL requires fixed_globals")
        if layouts is not None:
            if not isinstance(layouts[size],dict) or set(layouts[size])!=tags:
                raise ValueError(f"{size} fixed_layouts and plans tags differ")
            if not pair and globals_by_grid is None and layouts[size]!=A07_LAYOUTS:
                raise ValueError(f"{size} requires M0, A07s, A07f and A07 with layouts 0, 1, 2 and 3")
            for arm in tags:
                layout=layouts[size][arm]
                if type(layout) is not int or layout not in range(4) or group[arm].get("FP_WENO3_FIXED_LAYOUT")!=str(layout):
                    raise ValueError(f"{size} invalid fixed layout for {arm}")
        elif any("FP_WENO3_FIXED_LAYOUT" in group[arm] for arm in tags):
            raise ValueError(f"{size} FP_WENO3_FIXED_LAYOUT requires fixed_layouts")
        if fixed is None:
            if tags!=set(BITS):
                raise ValueError(f"{size} requires base, weno, rho and both")
            matrix[size]=dict.fromkeys(BITS)
            continue
        masks=fixed[size]
        if not tags or not isinstance(masks,dict) or set(masks)-{"archive"}!=tags:
            raise ValueError(f"{size} fixed_masks and measured tags differ")
        matrix[size]={}
        order=group
        if pads is not None and not pair:
            order=PAD_ARMS
        elif not pair and globals_by_grid is not None:
            order=expected_shapes if shapes is not None else GLOBAL_ARMS
        for arm in order:
            if arm=="archive":
                continue
            mask=masks[arm]
            if (not re.fullmatch(r"[A-Za-z0-9_-]+",arm) or type(mask) is not int or not 0<=mask<=63
                    or group[arm].get("FP_WENO3_FAST_ARITH")!=f"mask{mask}"):
                raise ValueError(f"{size} invalid fixed mask or tag for {arm}")
            matrix[size][arm]=mask
        if layouts is None:
            continue
        if pads is not None:
            base="Current" if pair else "S0F0"
            if (masks[base],layouts[size][base],paths[base])!=SHAPE_PARENTS[size]:
                raise ValueError(f"{size} S0F0 must inherit the A10 arithmetic and memory layouts")
            for arm in tags:
                if group[arm]!=group[base] | {key:group[arm][key] for key in PAD_FLAGS}:
                    raise ValueError(f"{size} padding experiment changed non-padding settings")
        elif shapes is not None and (not pair or shape_map["Current"]!=shape_map["Trial"]):
            base="Current" if pair else "B16x16"
            if not pair and (masks[base],layouts[size][base],paths[base])!=SHAPE_PARENTS[size]:
                raise ValueError(f"{size} B16x16 must inherit the preceding global layout winner")
            for arm in tags:
                if group[arm]!=group[base] | {key:group[arm][key] for key in SHAPE_FLAGS}:
                    raise ValueError(f"{size} shape experiment changed non-shape settings")
        elif pair:
            a,b=group["Current"],group["Trial"]
            changed={k for k in a.keys() | b.keys() if a.get(k)!=b.get(k)}
            bits=((layouts[size]["Current"] ^ layouts[size]["Trial"]).bit_count()
                  + (masks["Current"] ^ masks["Trial"]).bit_count()
                  + int("FP_WENO3_FIXED_GLOBAL" in changed))
            if bits!=1 or not changed <= {"FP_WENO3_FIXED_LAYOUT","FP_WENO3_FAST_ARITH","FP_WENO3_FIXED_GLOBAL"}:
                raise ValueError(f"{size} paired run must change exactly one feature")
        else:
            if globals_by_grid is None:
                base,flag="M0","FP_WENO3_FIXED_LAYOUT"
            else:
                base,flag="G0","FP_WENO3_FIXED_GLOBAL"
                if (masks[base],layouts[size][base])!=GLOBAL_PARENTS[size]:
                    raise ValueError(f"{size} G0 must inherit the previous arithmetic and shared layout")
            if any(group[arm]!=group[base] | {flag:group[arm][flag]} for arm in tags):
                raise ValueError(f"{size} arms must vary only {flag}")
    return matrix


def check_kernel(name, arm, mask=None, layout=None, global_id=None, shape=None, pads=None):
    match = re.search(r"\b"+NAME+r"\s*<([^<>]+)>", name)
    if not match:
        raise ValueError("Expected the specialized legacy tiled RHS, got "+name)
    args = [re.sub(r"\s+","",x) for x in match[1].split(",")]
    if pads is not None or len(args)==9:
        expected=PAD_ARMS["S0F0"] if pads is None else pads
        if (len(args)!=9 or list(expected) not in PAD_ARMS.values()
                or any(type(v) is not int or a not in (str(v),f"(int){v}") for a,v in zip(args[7:],expected))):
            raise ValueError(f"{arm} requires state/flux padding {expected}, got {name}")
        args=args[:7]
    if shape is not None or len(args)==7:
        expected=SHAPE_ARMS["B16x16"] if shape is None else shape
        if (len(args)!=7 or list(expected) not in SUPPORTED_SHAPES
                or any(type(v) is not int or a not in (str(v),f"(int){v}") for a,v in zip(args[4:],expected))):
            raise ValueError(f"{arm} requires block/output shape {expected}, got {name}")
        args=args[:4]
    if global_id is not None or len(args)==4:
        expected=0 if global_id is None else global_id
        if (type(expected) is not int or expected not in range(len(GLOBAL_NAMES)) or len(args)!=4
                or args[3] not in (str(expected),f"(int){expected}")):
            raise ValueError(f"{arm} requires global layout {expected}, got {name}")
        args=args[:3]
    if layout is None and len(args)==3 and args[2] in ("0","(int)0"):
        # Replaying an old mask-only plan on the new binary uses the default AoS tables.
        args=args[:2]
    if layout is not None:
        if (type(layout) is not int or not 0<=layout<=3 or mask is None or len(args)!=3
                or args[2] not in (str(layout),f"(int){layout}")):
            raise ValueError(f"{arm} requires layout {layout}, got {name}")
        args=args[:2]
    if mask is not None or len(args)==2:
        expected = LEGACY_MASKS[arm] if mask is None else mask
        if (type(expected) is not int or not 0<=expected<=63 or len(args)!=2
                or args[0] not in ("(bool)1","1","true")
                or args[1] not in (str(expected),f"(int){expected}")):
            raise ValueError(f"{arm} requires faces and mask {expected}, got {name}")
        return
    args=[re.sub(r"^\(bool\)","",x) for x in args]
    flags = {"true":1,"false":0,"1":1,"0":0}
    if tuple(flags.get(x) for x in args) != BITS[arm]:
        raise ValueError(f"{arm} requires {BITS[arm]} (faces, weno, rho), got {name}")


def check_solver(out,size,mask,layout=None,global_id=None,shape=None,pads=None):
    log=(out/"solver.log").read_text(errors="replace")
    opts=re.findall(r"^WENO_OPT .*",log,re.M)
    pad_lines=re.findall(r"^WENO_PAD .*",log,re.M)
    if pads is not None or pad_lines:
        s,f=PAD_ARMS["S0F0"] if pads is None else pads
        if pad_lines!=[f"WENO_PAD state={s} flux={f}"]:
            raise ValueError(f"{out} expected exactly one WENO_PAD state={s} flux={f} marker")
    shape_lines=re.findall(r"^WENO_SHAPE .*",log,re.M)
    if shape is not None or shape_lines:
        bx,by,k=SHAPE_ARMS["B16x16"] if shape is None else shape
        if shape_lines!=[f"WENO_SHAPE {bx}x{by} k={k}"]:
            raise ValueError(f"{out} expected exactly one WENO_SHAPE {bx}x{by} k={k} marker")
    markers=re.findall(r"^WENO_GLOBAL .*",log,re.M)
    if global_id is not None or markers:
        expected=GLOBAL_NAMES[0 if global_id is None else global_id]
        if markers!=[f"WENO_GLOBAL {expected}"]:
            raise ValueError(f"{out} expected exactly one WENO_GLOBAL {expected} marker")
    if layout is not None and re.findall(r"^WENO_LAYOUT .*",log,re.M)!=[f"WENO_LAYOUT {layout}"]:
        raise ValueError(f"{out} expected exactly one WENO_LAYOUT {layout} marker")
    if (len(opts)!=1 or not re.search(r"\bengine=0\b",opts[0]) or not re.search(r"\bfused=0\b",opts[0])
            or re.findall(r"^WENO_FIXED .*",log,re.M)!=[f"WENO_FIXED mask{mask} faces=1 split=1"]
            or re.findall(r"time steps\s*:\s*(\d+)",log)!=[str(CALLS[size]//3)]
            or "cuda 2D weno3 solver : passed" not in log):
        raise ValueError(f"{out} expected mask{mask}, split RK, engine=0 and {CALLS[size]//3} successful steps")


def nsys_stats(out, size, arm, mask=None, layout=None, global_id=None, shape=None, pads=None):
    rows = [r for r in json.loads((out/"kernels.json").read_text()) if NAME in r["kernel"]]
    if len(rows)!=1 or rows[0]["calls"]!=CALLS[size]:
        raise ValueError(f"Expected exactly {CALLS[size]} calls of one {NAME} specialization, got {rows}")
    row=rows[0]
    check_kernel(row["kernel"],arm,mask,layout,global_id,shape,pads)
    if mask is not None:
        check_solver(out,size,mask,layout,global_id,shape,pads)
        if not (math.isfinite(row["total_ms"]) and row["total_ms"]>0 and
                math.isclose(row["mean_us"],row["total_ms"]*1000/row["calls"],rel_tol=1e-12)):
            raise ValueError(f"{out} inconsistent NSYS timing")
    return dict(nsys_ms=row["total_ms"],nsys_calls=row["calls"],nsys_mean_us=row["mean_us"],
                nsys_kernel_name=row["kernel"])


def check_launch(row,size,shape=None):
    nx,ny=map(int,size.split("x"))
    bx,by,k=SHAPE_ARMS["B16x16"] if shape is None else shape
    gx,gy=math.ceil(nx/bx),math.ceil(ny/(by*k))
    if row["Block Size"]!=f"({bx}, {by}, 1)" or row["Grid Size"]!=f"({gx}, {gy}, 1)":
        raise ValueError(f"{size} expected {gx}x{gy} blocks of {bx}x{by} threads with k={k}")


def ncu_stats(out, size, arm, mask=None, layout=None, global_id=None, shape=None, pads=None):
    path=out/"raw.csv"
    name=validate_raw(path,NAME)
    check_kernel(name,arm,mask,layout,global_id,shape,pads)
    lines=path.read_text().splitlines()
    start=next(i for i,l in enumerate(lines) if "Kernel Name" in l and "ID" in l)
    row=next(r for r in csv.DictReader(lines[start:]) if r.get("Kernel Name"))
    if shape is not None:
        check_launch(row,size,shape)

    def val(k):
        try:
            x=float(row[k].replace(",",""))
        except (AttributeError,KeyError,ValueError) as e:
            raise ValueError("Missing metric "+k) from e
        if not math.isfinite(x) or x<0:
            raise ValueError("Invalid metric "+k)
        return x

    def pair(prefix):
        return [int(val(prefix+op+".sum")) for op in ("ld","st")]

    waves=pair("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_")
    roof=json.loads((out/"roofline.json").read_text())
    ops=roof["fp64_ops"]
    if mask is not None:
        check_solver(out,size,mask,layout,global_id,shape,pads)
        measured=sum(weight*val(f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum")
                     for op,weight in (("dadd",1),("dmul",1),("dfma",2)))
        if roof["kernel_name"]!=name or ops!=measured or ops<=0:
            raise ValueError(f"{out} inconsistent roofline kernel or FP64 count")
    return dict(ncu_us=val("gpu__time_duration.sum")/1000,registers=int(val("launch__registers_per_thread")),
                occupancy_pct=val("sm__warps_active.avg.pct_of_peak_sustained_active"),
                fp64_ops=int(ops),warp_instructions=int(val("smsp__inst_executed.sum")),
                bank_conflicts=sum(pair("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_")),
                local_sectors=sum(pair("l1tex__t_sectors_pipe_lsu_mem_local_op_")),
                register_limit_blocks=int(val("launch__occupancy_limit_registers")),
                kernel_name=name,shared_wavefronts=sum(waves),
                shared_load_wavefronts=waves[0],shared_store_wavefronts=waves[1])


def save_summary(root, rows):
    tmp=root/"profile-summary.csv.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,restval="N/A")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root/"profile-summary.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("round_dir",type=Path)
    p.add_argument("--build-dir",type=Path,default=ROOT/"build")
    args=p.parse_args()
    root,build=args.round_dir.resolve(),args.build_dir.resolve()
    spec=json.loads((root/"plan.json").read_text())
    plans=spec["plans"]
    if spec.get("case","gaussian_advection_2d")!="gaussian_advection_2d" or spec.get("final_time",.0125)!=.0125:
        p.error("The fixed faces profile requires periodic Gaussian advection to 0.0125")
    try:
        matrix=profile_matrix(spec)
    except ValueError as exc:
        p.error(str(exc))
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    exe=build/"final_project"
    digest=hashlib.sha256(exe.read_bytes()).hexdigest()
    gpu=json.loads(subprocess.check_output([str(build/"gpu_info")],env=clean,text=True))
    if spec.get("current_sha256",digest)!=digest or spec.get("device",gpu)!=gpu:
        p.error("Profiling executable or GPU environment differs from the measured plan")
    status,summary=[],[]
    for size,group in plans.items():
        nx,ny=size.split("x")
        cmd=[str(exe),"--method=weno3","--backend=cuda",f"--nx={nx}",f"--ny={ny}",
             "--problem=gaussian_advection_2d","--boundary=periodic","--final_time=0.0125",
             "--cfl=0.4","--output=none"]
        for arm,mask in matrix[size].items():
            layout=spec.get("fixed_layouts",{}).get(size,{}).get(arm)
            global_id=spec.get("fixed_globals",{}).get(size,{}).get(arm)
            shape=spec.get("fixed_shapes",{}).get(size,{}).get(arm)
            pads=spec.get("fixed_pads",{}).get(size,{}).get(arm)
            config=(size,arm,mask,layout,global_id,shape,pads)
            row=dict(grid=size,arm=arm,status="pending")
            summary.append(row)
            failed=False
            for tool in TOOLS:
                out=root/size/(tool+"-"+arm)
                result=dict(grid=size,arm=arm,tool=tool)
                print(size,arm,tool,flush=True)
                try:
                    env=clean | {k:str(v) for k,v in group[arm].items() if k.startswith("FP_")}
                    selector=arm if mask is None else f"mask{mask}"
                    if (env.get("FP_WENO3_FAST_ARITH","base")!=selector or env.get("FP_WENO3_TILE")!="faces"
                            or (mask is not None and env.get("FP_WENO3_LAUNCH")!="stream")
                            or env.get("FP_WENO_FUSE_RK","0")!="0" or env.get("FP_OPT_ENGINE","0")!="0"):
                        raise ValueError("Unexpected fixed-tile configuration for "+arm)
                    for k in ("FP_PHASE_PROFILE","FP_OPT_EVENTS","FP_CUDA_CFL_PROFILE",
                              "FP_CUDA_CFL_TRACE","FP_CUDA_CFL_STATE","FP_CUDA_TIMING"):
                        env.pop(k,None)
                    env["FP_OPT_PRINT"]="1"
                    read=nsys_stats if tool=="nsys" else ncu_stats
                    result["status"]=run_job(tool,out,cmd,env,gpu,digest,kernel_name=NAME,
                                             check_output=lambda folder:row.update(read(folder,*config)))
                except Exception as exc:
                    failed=True
                    result.update(status="failed",error=str(exc))
                    if out.is_dir() and not (out/"SUCCESS.json").exists():
                        put(out/"FAILED.json",result)
                    print("FAILED",exc,file=sys.stderr,flush=True)
                status.append(result)
                put(root/"profile_status.json",status)
                row["status"]="failed" if failed else ("completed" if tool==TOOLS[-1] else "pending")
                save_summary(root,summary)
                print(result["status"],flush=True)
    failures=sum(r["status"]=="failed" for r in status)
    print(f"{len(status)} jobs, {failures} failed. nsys_ms is the sum over all RHS calls; ncu_us is one RHS.",flush=True)
    return int(failures>0)


if __name__=="__main__":
    sys.exit(main())
