"""Check partial groups and periodic/outflow halos against the measured parent binary."""
import argparse
import os
from pathlib import Path
import tempfile

from cfl_opt01 import CASES, read_trace, run
from eng_check import history
from run_fixed_layout import FORMATS, GLOBAL_FLAG, SHAPES, SHAPE_PAIR, BLOCK_FLAG, OUTPUT_FLAG, load, sha
from run_fixed_layout import PADS, STATE_PAD, FLUX_PAD


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("previous","round","old","new"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    old,new=a.old.resolve(),a.new.resolve()
    spec=load(a.round/"plan.json")
    shapes=SHAPE_PAIR if spec.get("shape_pair") else SHAPES
    padding="fixed_pads" in spec
    if sha(old)!=load(a.previous/"plan.json")["current_sha256"] or sha(new)!=spec["current_sha256"]:
        raise ValueError("Expected the measured parent and current executables")
    clean={k:v for k,v in os.environ.items() if not k.startswith("FP_")}
    parents=load(a.previous/"winners.json")["grids"]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for grid,group in spec["plans"].items():
            if padding:
                if set(group)!=set(PADS) or spec["fixed_pads"][grid]!={t:list(v) for t,v in PADS.items()}:
                    raise ValueError("Incomplete padding sweep")
                # Always verify the zero-padding control before any padded variant.
                group={t:group[t] for t in PADS}
            elif "fixed_shapes" in spec or spec.get("shape_pair"):
                expected={tag:list(shape) for tag,shape in shapes.items()}
                if set(group)!=set(shapes) or spec.get("fixed_shapes",{}).get(grid)!=expected:
                    raise ValueError(f"{grid} shape matrix does not match the selected experiment")
            for problem in CASES:
                stop=.0125 if problem==CASES[0] else .0005
                for tag,flags in ({"Archive":parents[grid]["env"]} | group).items():
                    if tag!="Archive":
                        if padding:
                            s,f=PADS[tag]
                            if flags!=parents[grid]["env"] | {STATE_PAD:str(s),FLUX_PAD:str(f)}:
                                raise ValueError("Padding or parent mismatch")
                        elif "fixed_shapes" in spec:
                            bx,by,k=shapes[tag]
                            if flags!=parents[grid]["env"] | {BLOCK_FLAG:f"{bx}x{by}",OUTPUT_FLAG:str(k)}:
                                raise ValueError("Shape or parent mismatch")
                        elif flags[GLOBAL_FLAG]!=FORMATS[tag]:
                            raise ValueError("Layout mismatch")
                    path=folder/(tag+".bin")
                    trace=folder/(tag+".csv")
                    env=clean|flags|dict(FP_CUDA_TIMING="1",FP_CUDA_CFL_STATE=str(path),
                                         FP_CUDA_CFL_TRACE=str(trace),FP_OPT_PRINT="1")
                    _,steps,_=run(old if tag=="Archive" else new,folder,tag,problem,33,31,stop,env)
                    if padding and tag!="Archive":
                        markers=[line for line in (folder/(tag+".log")).read_text().splitlines()
                                 if line.startswith("WENO_PAD ")]
                        if markers!=[f"WENO_PAD state={s} flux={f}"]:
                            raise ValueError(f"{grid} {problem} {tag} incorrect padding dispatch")
                    raw=path.read_bytes()
                    h=history(read_trace(trace),steps,stop)
                    path.unlink()
                    trace.unlink()
                    if len(raw)!=33*31*32:
                        raise ValueError("Wrong unpadded field size")
                    if tag=="Archive":
                        reference=raw,h
                        continue
                    if h!=reference[1]:
                        raise ValueError(f"{grid} {problem} {tag} CFL trace differs at 33x31")
                    if raw!=reference[0]:
                        diagnostic=(tag!="S0F0" if padding else "fixed_shapes" in spec and shapes[tag][2]>1)
                        if diagnostic:
                            print("DIFF",grid,problem,tag,steps,"trace_equal",True,flush=True)
                            continue
                        raise ValueError(f"{grid} {problem} {tag} differs at 33x31")
                    if padding and tag=="S0F0":
                        reference=raw,h
                    print("PASS",grid,problem,tag,steps,flush=True)


if __name__=="__main__":
    main()
