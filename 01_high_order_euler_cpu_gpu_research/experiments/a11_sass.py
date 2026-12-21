"""Extract only the 12 measured kernel bodies from cuobjdump -sass | gzip."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import re
from cfl_opt01 import save

GRIDS = {(58,0,1,8,32,1,1,0):"1024x1024", (54,0,2,16,16,1,0,0):"256x256",
         (26,3,2,8,32,1,2,1):"600x600"}
FAMILIES = {None:"B", "warp":"W", "reload":"L", "lb4":"R1"}
def summarize(path, out):
    out.mkdir(exist_ok=True)
    bodies={}
    key=None
    with gzip.open(path,"rt") as stream:
        for line in stream:
            if "Function :" in line:
                key=None
                m=re.search(r"fp_cuda_weno3_tiled_rhs_kernel(?:_(warp|reload|lb4))?ILb1E((?:Li\d+E){8})E",line)
                if m:
                    spec=tuple(map(int,re.findall(r"Li(\d+)E",m[2])))
                    if spec in GRIDS:
                        key=GRIDS[spec],FAMILIES[m[1]]
                        if key in bodies:raise ValueError("Repeated kernel "+str(key))
                        bodies[key]=[]
            if key:bodies[key].append(line)
    if len(bodies)!=12:raise ValueError(f"Missing SASS: {list(bodies)}")
    rows=[]
    for (grid,kind),lines in sorted(bodies.items()):
        content="".join(lines)
        with gzip.open(out/(grid+"-"+kind+".sass.gz"),"wt") as f:f.write(content)
        ops=re.findall(r"/\*([a-f0-9]+)\*/\s+(?:@!?P\w+\s+)?([A-Z0-9_.]+)\b",content)
        freq=Counter(op.split(".")[0] for _,op in ops)
        pcs=[pc for pc,op in ops if op.startswith("BAR.SYNC")]
        if not pcs:raise ValueError("No barrier found: "+str((grid,kind)))
        rows.append(dict(grid=grid,family=kind,barrier_pc=" ".join(pcs),static_instructions=len(ops),
                         **{op:freq[op] for op in ("CALL","RET","STL","LDL","DADD","DMUL","DFMA","LDS","STS")}))
        print(grid,kind,pcs,len(ops),freq["LDL"],freq["STL"],freq["CALL"])
    save(out/"summary.csv",rows)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    summarize(args.dump,args.out)
