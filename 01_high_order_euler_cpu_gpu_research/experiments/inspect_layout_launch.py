"""Separate first-use and later CUDA launches in an A07 NSYS SQLite export."""
import argparse
import sqlite3
from pathlib import Path

from cfl_opt01 import save
from run_fixed_round import GRIDS, load


def inspect(folder):
    with sqlite3.connect(folder.joinpath("trace.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        data=db.execute("""
            SELECT r.start, (r.end-r.start)/1e3, n.value
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId
            JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
            JOIN StringIds n ON n.id=k.demangledName
            WHERE s.value LIKE 'cudaLaunchKernel%' ORDER BY r.start
        """).fetchall()
    rhs=[d for _,d,name in data if "fp_cuda_weno3_tiled_rhs_kernel" in name]
    if len(rhs)!=3*GRIDS[folder.parent.name]:
        raise ValueError(f"Unexpected RHS count in {folder}")
    times=[v for _,v,_ in data]
    return dict(grid=folder.parent.name,arm=folder.name[5:],launches=len(data),
                total_us=sum(times),max_us=max(times),
                longest_kernel=data[times.index(max(times))][2],
                first_rhs_us=rhs[0],later_rhs_mean_us=sum(rhs[1:])/(len(rhs)-1))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    args=p.parse_args()
    plans=load(args.round/"plan.json")["plans"]
    save(args.round/"launch-api.csv",[inspect(args.round/g/("nsys-"+t)) for g in plans for t in plans[g]])
