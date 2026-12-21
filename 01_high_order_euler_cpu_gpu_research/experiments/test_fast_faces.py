"""Small non-aligned grid regression for the static tile selector and shared Euler helpers."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from cfl_opt01 import CASES, environment, read_trace, run
from eng_check import Reference, history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--exe",type=Path,default=Path("build/final_project"))
    p.add_argument("--fixed-masks",action="store_true",help="Also test fixed W2/HLLC/lifetime variants and W3")
    args=p.parse_args()
    original,exe=args.archive.resolve(),args.exe.resolve()
    env=environment("shuffle_atomic",256)|{"FP_CUDA_CFL_ATOMIC":"max"}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for problem in CASES:
            stop=.0125 if problem==CASES[0] else .0005
            state,trace=folder/"state.bin",folder/"trace.csv"
            flags=env|dict(FP_CUDA_CFL_STATE=str(state),FP_CUDA_CFL_TRACE=str(trace))
            run(exe,folder,"init",problem,33,31,0.,flags)
            initial=state.read_bytes()
            variants = ["archive","default","base","weno","rho","both"]
            if args.fixed_masks:
                variants += ["mask3", *(f"mask{m}" for m in range(2,63,4))]
            for tag in variants:
                setting={} if tag in ("archive","default") else dict(FP_WENO3_FAST_ARITH=tag)
                _,steps,_=run(original if tag=="archive" else exe,folder,tag,problem,33,31,stop,flags|setting)
                raw=state.read_bytes()
                trajectory=history(read_trace(trace),steps,stop)
                if tag=="archive":
                    ref=Reference(raw,trajectory,initial,problem)
                mask=int(tag[4:]) if tag.startswith("mask") else {"weno":2,"rho":8,"both":10}.get(tag,0)
                policy={"FP_OPT_WENO_RECIPROCAL":str(int(bool(mask&2))),
                        "FP_OPT_HLLC_RECIPROCAL":str(int(bool(mask&8)))}
                r=ref.compare(raw,trajectory,policy)
                if not r["correctness_pass"]: raise ValueError((problem,tag,r))
                print("PASS",problem,tag,steps,r["max_scaled_error"])
        cmd=["--backend=cuda","--problem=gaussian_advection_2d","--nx=33","--ny=31",
             "--boundary=periodic","--cfl=0.4","--final_time=0.0125"]
        for method in ("weno2","weno3"):
            for fused in ("0","1"):
                p=env|{"FP_WENO_FUSE_RK":fused}
                files=[folder/"old.csv",folder/"new.csv"]
                for binary,path in zip((original,exe),files):
                    subprocess.run([str(binary),"--method="+method,*cmd,"--output="+str(path)],
                                   check=True,env=p,capture_output=True)
                if not files[0].read_bytes()==files[1].read_bytes(): raise ValueError((method,fused))
                print("PASS archived CSV",method,"fused="+fused)
        for bad in ({"FP_WENO3_FAST_ARITH":"invalid"},{"FP_OPT_ENGINE":"1"},
                    {"FP_WENO3_TILE":"state"},{"FP_WENO_FUSE_RK":"1"}):
            job=subprocess.run([str(exe),"--method=weno3",*cmd,"--output=none"],capture_output=True,
                               env=env|{"FP_WENO3_FAST_ARITH":"both"}|bad,text=True)
            if job.returncode==0 or "FP_WENO3_FAST_ARITH" not in job.stdout+job.stderr:
                raise ValueError("Expected selector error: "+str(bad))
            print("PASS rejected",bad)

if __name__=="__main__":
    main()
