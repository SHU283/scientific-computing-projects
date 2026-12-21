"""Compare source-level face masks with measured A10 scheduling counters, offline."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from check_fast_faces import load, matrix, require
from run_fixed_layout import SHAPES, SHAPE_PAIR
from run_fixed_round import GRIDS, save


def face_groups(nx, ny, bx, by, k):
    # tiling.cuh increments f by the block thread count, a multiple of 32.
    # Count x and y separately, since each calls a different face function.
    height = by*k
    require((bx*by)%32==0, "Expected a whole number of warps per block")
    tiles = Counter((min(nx-i,bx),min(ny-j,height))
                    for i in range(0,nx,bx) for j in range(0,ny,height))
    faces = groups = partial = 0
    for (w,h),copies in tiles.items():
        for width,rows,pitch in ((w+1,h,bx+1),(w,h+1,bx)):
            lanes = Counter((j*pitch+i)//32 for j in range(rows) for i in range(width))
            groups += copies*len(lanes)
            partial += copies*sum(count<32 for count in lanes.values())
            faces += copies*sum(lanes.values())
    expected = 2*nx*ny + ny*((nx+bx-1)//bx) + nx*((ny+height-1)//height)
    require(faces==expected, "Face count differs from the sum of tile perimeters")
    return dict(blocks=sum(tiles.values()),tail_blocks=sum(tiles.values())-tiles[bx,height],
                faces=faces,face_warp_groups=groups,partial_face_groups=partial,
                mean_lanes_per_face_group=faces/groups)


def analyze(root):
    plan = load(root/"plan.json")
    shapes = SHAPE_PAIR if plan.get("shape_pair") else SHAPES
    metrics = matrix(root/"shape-metrics.csv",shapes)
    result = []
    for grid in GRIDS:
        nx,ny = map(int,grid.split("x"))
        for tag,shape in shapes.items():
            r = metrics[grid,tag]
            require(tuple(int(r[key]) for key in ("bx","by","outputs"))==tuple(shape),
                    f"{grid}/{tag} wrong block shape or output count")
            geometry = face_groups(nx,ny,*shape)
            require(int(r["blocks"])==geometry["blocks"], f"{grid}/{tag} wrong grid")
            folder = root/grid/("ncu-"+tag)
            with (folder/"sections.csv").open(encoding="utf8") as f:
                sec = {x["Metric Name"]:x["Metric Value"] for x in csv.DictReader(f)}
            lines = (folder/"raw.csv").read_text(encoding="utf8").splitlines()
            start = next(i for i,line in enumerate(lines) if "Kernel Name" in line and "ID" in line)
            units,raw = csv.DictReader(lines[start:])
            def value(name):
                return float(raw[name].replace(",",""))
            require(units["gpu__time_duration.sum"]=="nsecond" and
                    value("gpu__time_duration.sum")/1000==float(r["ncu_rhs_us"]) and
                    value("smsp__inst_executed.sum")==int(r["warp_instructions"]),
                    f"{grid}/{tag} unrelated NCU export")
            result.append(dict(grid=grid,arm=tag,**geometry,
                active_lanes=sec["Avg. Active Threads Per Warp"],
                pred_on_lanes=sec["Avg. Not Predicated Off Threads Per Warp"],
                barrier_cycles_per_issue=value("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
                eligible_warps_per_scheduler=sec["Eligible Warps Per Scheduler"],
                no_eligible_pct=sec["No Eligible"], sm_throughput_pct=sec["Compute (SM) Throughput"],
                fp64_pipe_elapsed_pct=value("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed"),
                sm_active_cycles_avg=value("sm__cycles_active.avg"),
                sm_active_cycles_max=value("sm__cycles_active.max"),
                **{key:r[key] for key in ("resident_warps","occupancy_pct","warp_instructions",
                    "ld_sectors","bank_conflicts","ncu_rhs_us","nsys_rhs_ms","mean_ms")}))
    save(root/"warp-analysis.csv",result)
    print("Verified",len(result),"sets of geometry and profiler counters")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    analyze(p.parse_args().round)
