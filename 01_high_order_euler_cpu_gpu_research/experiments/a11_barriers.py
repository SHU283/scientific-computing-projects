"""Locate PC sampling hotspots. Only import existing reports, without replaying the solver."""
import argparse
import csv
import gzip
from pathlib import Path
import subprocess
from cfl_opt01 import save
from run_a11_review import read

def extract(root):
    pcs={(x["grid"],x["family"]):[int(s,16) for s in x["barrier_pc"].split()] for x in read(root/"sass"/"summary.csv")}
    result=[]
    for info in read(root/"profiles.csv"):
        g,t=info["grid"],info["arm"]
        d=root/"profiles"/g/("ncu-"+t)
        dst=d/"source.csv.gz"
        if not dst.exists():
            raw=subprocess.check_output(["ncu","--import",str(d/"kernel.ncu-rep"),"--page","source","--print-source","sass","--csv"])
            dst.write_bytes(gzip.compress(raw))
        with gzip.open(dst,"rt") as f:
            source=f.readlines()
        start=next(i for i,s in enumerate(source) if s.startswith('"Address","Source"'))
        rows=[r for r in csv.DictReader(source[start:]) if r["Address"].startswith("0x")]
        base=int(rows[0]["Address"],16)
        def off(x):return int(x["Address"],16)-base
        bars=[off(x) for x in rows if "BAR.SYNC" in x["Source"]]
        kind=("R1" if t.startswith("R1") else "B" if t.startswith("R0") else t)
        if bars!=pcs[g,kind] or len(bars)!=2:raise ValueError((g,t,bars,pcs[g,kind]))
        def count(x):
            v=x["stall_barrier"].replace(",","")
            return int(v) if v.isdigit() else 0
        total=sum(map(count,rows))
        top=max(rows,key=count)
        record=dict(grid=g,arm=t,barrier_samples=total,top_pc=hex(off(top)),top_op=top["Source"].strip(),
                    top_samples=count(top))
        for i,b in enumerate(bars,1):
            # A deferred barrier may appear at a later consumer. A window is spatial, not attribution.
            record[f"bar{i}_pc"]=hex(b)
            record[f"bar{i}_at_pc"]=sum(count(x) for x in rows if off(x)==b)
            record[f"bar{i}_through_next_16"]=sum(count(x) for x in rows if b<=off(x)<=b+16*16)
        result.append(record)
        print(g,t,total,record["bar1_through_next_16"],record["bar2_through_next_16"],hex(off(top)),count(top),top["Source"].strip())
    save(root/"barriers.csv",result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    extract(p.parse_args().root)
