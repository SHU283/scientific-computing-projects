#!/usr/bin/env python3
"""Exercise terminal conditions, fixed-address updates, batch guards and CFL fusion."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from eng_plans import B1, FUSE, opt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir",type=Path,default=Path("build-eng-strict"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--conditional",action="store_true")
    a=p.parse_args()
    exe=(a.build_dir/"final_project").resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    base=B1|FUSE|opt(ENGINE=1,RK_INPLACE_FINAL=1)
    designs={"T1":opt(TIMESTEP="device_dt"),
             "Full":opt(TIMESTEP="device_graph",GRAPH="full_step")}
    for batch in (4,8,16,32):
        designs[f"T2-{batch}"]=opt(TIMESTEP="device_batch",GRAPH_BATCH_STEPS=batch)
        designs[f"Graph-{batch}"]=opt(TIMESTEP="device_graph",GRAPH="batched",GRAPH_BATCH_STEPS=batch)
    if a.conditional: designs["T3"]=opt(TIMESTEP="device_graph",GRAPH="conditional")
    for cf in ("atomic","two_stage"):
        for parent in ("T1","T2-8","Full","Graph-4"):
            designs[parent+"-"+cf]=designs[parent]|opt(CFL_FUSION=cf)
    stats=[]
    with TemporaryDirectory() as temp:
        trace,state=Path(temp)/"trace",Path(temp)/"state"
        def invoke(name, opts, stop, limit, cfl=".4", fail=False):
            state.unlink(missing_ok=True)
            trace.unlink(missing_ok=True)
            cmd=[str(exe),"--backend=cuda","--method=weno3","--problem=gaussian_advection_2d",
                 "--nx=33","--ny=31","--boundary=periodic","--output=none","--cfl="+cfl,
                 "--final_time="+str(stop),"--max_steps="+str(limit)]
            proc=subprocess.run(cmd,env=clean|opts|dict(FP_CUDA_CFL_TRACE=str(trace),
                FP_CUDA_CFL_STATE=str(state),FP_OPT_PRINT="1"),capture_output=True,text=True,timeout=45)
            if fail:
                if proc.returncode==0 or "WENO-3 configuration" not in proc.stderr and "Device CFL cannot advance" not in proc.stderr:
                    raise ValueError("Expected explicit rejection: "+name+proc.stderr)
                return
            if proc.returncode or "WENO_OPT " not in proc.stderr:
                raise RuntimeError(proc.stdout+proc.stderr)
            with trace.open() as f:
                steps=[tuple(row[k] for k in ("step","time","mx","my","dt")) for row in csv.DictReader(f)]
            if len(state.read_bytes())!=33*31*32: raise ValueError("bad length")
            return state.read_bytes(),steps
        for label,stop,limit in (("zero",0,70),("no_steps",.03,0),("single",1.e-7,5),
                                 ("limited",.1,3),("clipped",.03741,40)):
            ref=invoke("B1",B1,stop,limit)
            steps=ref[1]
            if (len(steps)>limit or (len(steps)<limit and (float(steps[-1][1]) if steps else 0.)!=stop)
                or label=="single" and len(steps)!=1 or label=="limited" and len(steps)!=3):
                raise ValueError("incorrect reference termination")
            for name,changes in designs.items():
                actual=invoke(name,base|changes,stop,limit)
                if actual!=ref: raise ValueError("time or raw field mismatch "+name+" "+label)
                stats.append([label,name,len(steps),steps[-1][1] if steps else "0","PASS"])
            print(label,len(steps),"PASS",len(designs),flush=True)
        for cfl in ("nan","inf","-1","0"):
            invoke("bad CFL",base|designs["Graph-4"],.01,3,cfl,fail=True)
            stats.append(["reject_cfl",cfl,0,0,"PASS"])
        for changes in (opt(BLOCK_SHAPE="32x7"),opt(FLUX_REUSE="warp_hybrid"),opt(ASYNC_COPY=1),
                        opt(TIMESTEP="device_graph"),opt(TEMPORAL=1),opt(WHAT=1),
                        opt(GLOBAL_LAYOUT="soa",VECTOR_LOAD=1),opt(GRAPH_BATCH_STEPS=8)):
            invoke("invalid config",base|changes,.01,3,fail=True)
            stats.append(["reject_config",str(changes),0,0,"PASS"])
    with (a.output/"checks.csv").open("w",newline="") as out:
        w=csv.writer(out); w.writerow(["case","mode","steps","time","status"]); w.writerows(stats)
    print(len(stats),"checks passed")

if __name__=="__main__": main()
