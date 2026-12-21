"""Recompute global memory sectors and stage times from the downloaded Nsight exports."""
import argparse
import csv
from pathlib import Path

from run_fixed_round import GRIDS, load, save
from profile_fast_faces import NAME, profile_matrix


def summarize(root):
    spec=load(root/"plan.json")
    matrix=profile_matrix(spec)
    result=[]
    for grid,group in matrix.items():
        for tag in group:
            gid=spec["fixed_globals"][grid][tag]
            kernels=load(root/grid/("nsys-"+tag)/"kernels.json")
            def stage(names,expected):
                rows=[r for r in kernels if any(name in r["kernel"] for name in names)]
                if sum(r["calls"] for r in rows)!=expected:
                    raise ValueError(f"{grid}/{tag} unexpected {names} launch count")
                return sum(r["total_ms"] for r in rows)
            steps=GRIDS[grid]
            rhs=stage((NAME,),steps*3)
            cfl=stage(("cfl_stage1_fixed<" if gid else "cfl_stage1<",),steps)
            rk=stage(("fixed_euler<","fixed_blend<") if gid else (
                "fp_cuda_add_scaled_2d_kernel","fp_cuda_rk3_stage2_2d_kernel",
                "fp_cuda_rk3_finalize_2d_kernel"),steps*3)
            conv=stage(("fixed_convert<",),2 if gid else 0)
            path=root/grid/("ncu-"+tag)/"raw.csv"
            lines=path.read_text(encoding="utf-8").splitlines()
            start=next(i for i,line in enumerate(lines) if "Kernel Name" in line and "ID" in line)
            [units,raw]=csv.DictReader(lines[start:])
            def value(key):
                return int(raw[key].replace(",",""))
            prefix="l1tex__t_sectors_pipe_lsu_mem_global_op_"
            result.append(dict(grid=grid,arm=tag,rhs_ms=rhs,rk_ms=rk,cfl_kernel_ms=cfl,
                               convert_ms=conv,ld_sectors=value(prefix+"ld.sum"),
                               st_sectors=value(prefix+"st.sum"),
                               dram_read_bytes=value("dram__bytes_read.sum"),
                               dram_write_bytes=value("dram__bytes_write.sum")))
    save(root/"global-metrics.csv",result)
    print("PASS",len(result),"kernel breakdowns and global memory counters")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    summarize(p.parse_args().round)
