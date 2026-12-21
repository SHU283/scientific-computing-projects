"""Recheck A10 multi-output and A11 padding differences reported by the partial-tile test."""
import argparse
import os
from pathlib import Path
import tempfile

from cfl_opt01 import CASES, read_trace, run
from eng_check import Reference, history
from run_fixed_layout import SHAPES, SHAPE_PAIR, PADS, STATE_PAD, FLUX_PAD, load, sha


def check(root, log, release, strict):
    plan = load(root/"plan.json")
    padding = "fixed_pads" in plan
    arms = PADS if padding else (SHAPE_PAIR if plan.get("shape_pair") else SHAPES)
    base = "S0F0" if padding else "B16x16"
    matrix = plan["fixed_pads" if padding else "fixed_shapes"]
    for grid,group in plan["plans"].items():
        if set(group)!=set(arms) or matrix[grid]!={t:list(s) for t,s in arms.items()}:
            raise ValueError(f"{grid} matrix does not match the selected experiment")
        if padding:
            for tag,(s,f) in PADS.items():
                if group[tag]!=group[base] | {STATE_PAD:str(s),FLUX_PAD:str(f)}:
                    raise ValueError(f"{grid}/{tag} padding or inherited settings differ")
    if (sha(release)!=plan["current_sha256"] or sha(strict)!=plan["strict_sha256"]
            or plan["current_sha256"]==plan["strict_sha256"]):
        raise ValueError("Tail recheck requires the two measured builds")
    rows = [line.split() for line in log.read_text().splitlines() if line.strip()]
    expected = {(g,c,t) for g in plan["plans"] for c in CASES for t in arms}
    if len(rows)!=len(expected) or {tuple(r[1:4]) for r in rows}!=expected:
        raise ValueError("Missing or duplicate tail checks")
    clean = {key:v for key,v in os.environ.items() if not key.startswith("FP_")}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        state,trace = folder/"state.bin",folder/"steps.csv"
        controls = {}
        for status,g,case,tag,steps,*details in rows:
            if not steps.isdigit() or int(steps)<=0 or (status=="PASS" and details):
                raise ValueError(f"Malformed tail record {g} {case} {tag}")
            if status=="PASS":
                continue
            diagnostic = tag!=base if padding else arms[tag][2]>1
            if status!="DIFF" or not diagnostic or details!=["trace_equal","True"]:
                raise ValueError(f"Unexpected tail difference {g} {case} {tag} {details}")
            stop = .0125 if case==CASES[0] else .0005
            def solve(exe,arm,end):
                env = clean | plan["plans"][g][arm] | dict(FP_CUDA_TIMING="1",FP_OPT_PRINT="1",
                        FP_CUDA_CFL_STATE=str(state),FP_CUDA_CFL_TRACE=str(trace))
                _,count,_=run(exe,folder,arm,case,33,31,end,env)
                if padding:
                    s,f=PADS[arm]
                    markers=[line for line in (folder/(arm+".log")).read_text().splitlines()
                             if line.startswith("WENO_PAD ")]
                    if markers!=[f"WENO_PAD state={s} flux={f}"]:
                        raise ValueError(f"{g}/{arm} incorrect padding dispatch")
                raw=state.read_bytes()
                state.unlink()
                if count!=(int(steps) if end else 0) or len(raw)!=33*31*32:
                    raise ValueError("Unexpected tail workload")
                return raw,history(read_trace(trace),count,end) if end else []
            key=(g,case,steps)
            if key not in controls:
                strict_base=solve(strict,base,stop)
                initial,_=solve(release,base,0.)
                controls[key]=strict_base,Reference(*solve(release,base,stop),initial,case)
            strict_base,ref=controls[key]
            if solve(strict,tag,stop)!=strict_base:
                raise ValueError(f"Strict mismatch {g} {case} {tag}")
            r=ref.compare(*solve(release,tag,stop),{},contraction_control=True)
            if r["bitwise_state"] or not r["bitwise_trace"] or not r["correctness_pass"]:
                raise ValueError(f"Unexpected Release result {g} {case} {tag}")
            print("DIAGNOSTIC",g,case,tag,"strict_bitwise",True,"max_scaled_error",r["max_scaled_error"])
    print("Verified",len(rows),"tail records including",sum(r[0]=="DIFF" for r in rows),"diagnostics")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("round","log","release","strict"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    check(a.round,a.log,a.release.resolve(),a.strict.resolve())
