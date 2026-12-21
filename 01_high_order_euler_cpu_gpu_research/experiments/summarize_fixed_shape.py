"""Join A10 solver timings, CUDA resource limits and independent profiler measurements."""
import argparse
import math
from pathlib import Path
import re

from check_fast_faces import load, matrix, require
from run_fixed_layout import SHAPES, SHAPE_PAIR
from run_fixed_round import GRIDS, save
from summarize_fixed_global import summarize


def analyze(root):
    summarize(root)
    plan = load(root/"plan.json")
    shapes = SHAPE_PAIR if plan.get("shape_pair") else SHAPES
    winners = load(root/"winners.json")["grids"]
    perf,checks,prof,traffic = (matrix(root/name,shapes) for name in
        ("summary.csv","correctness.csv","profile-summary.csv","global-metrics.csv"))
    result = []
    for grid in GRIDS:
        nx,ny = map(int,grid.split("x"))
        for tag,(x,y,k) in shapes.items():
            label = grid+" "+tag
            r,c,p,m = (table[grid,tag] for table in (perf,checks,prof,traffic))
            logs = [root/grid/"logs"/(tag+"_check.log")] + [
                root/grid/(tool+"-"+tag)/"solver.log" for tool in ("nsys","ncu")]
            pattern = r"(?m)^WENO_RESOURCES regs=(\d+) static=(\d+) dynamic=(\d+) active=(\d+)$"
            records = [re.findall(pattern,path.read_text(encoding="utf8")) for path in logs]
            require(len(records[0])==1 and records[0]==records[1]==records[2],
                    label+" inconsistent runtime resource markers")
            regs,static,dynamic,active = map(int,records[0][0])
            h = y*k
            blocks = math.ceil(nx/x)*math.ceil(ny/h)
            states = (x+4)*(h+4)
            shared = 32*(states+(x+1)*h+x*(h+1))
            device = plan["device"]
            require(regs==int(p["registers"]) and static+dynamic==shared and
                    dynamic==(32*states if shared>device["shared_memory_per_block"] else 0)
                    and 0<active*x*y<=device["max_threads_per_sm"]
                    and active*shared<=device["shared_memory_per_sm"], label+" inconsistent resources")
            eligible = c["bitwise_state"]==c["bitwise_trace"]==c["correctness_pass"]=="True"
            selected = winners[grid]["winner"]==tag
            require(not selected or eligible,label+" non-bitwise winner")
            result.append(dict(grid=grid,arm=tag,bx=x,by=y,outputs=k,eligible=eligible,
                selected=selected,mean_ms=r["mean_ms"],std_ms=r["std_ms"],speedup=r["speedup"],
                blocks=blocks,state_loads_per_cell=blocks*states/(nx*ny),
                registers=regs,static_bytes=static,dynamic_bytes=dynamic,active_blocks_per_sm=active,
                resident_warps=active*x*y//32,occupancy_pct=p["occupancy_pct"],
                nsys_rhs_ms=m["rhs_ms"],ncu_rhs_us=p["ncu_us"],ld_sectors=m["ld_sectors"],
                local_sectors=p["local_sectors"],bank_conflicts=p["bank_conflicts"],
                warp_instructions=p["warp_instructions"]))
    save(root/"shape-metrics.csv",result)
    print("PASS",len(result),"shape resource checks")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round",type=Path)
    analyze(parser.parse_args().round)
