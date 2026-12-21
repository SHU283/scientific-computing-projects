"""Summarize field transfers and CFL boundaries in fixed-path NSYS SQLite exports."""
import argparse
import json
from pathlib import Path
import sqlite3

def summarize(db, steps):
    with sqlite3.connect(db.as_uri()+"?mode=ro", uri=True) as c:
        def timing(table, cond="1"):
            return list(c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_"+table+
                                  " WHERE "+cond+" ORDER BY start"))
        big = timing("MEMCPY", "bytes>16")
        copies = timing("MEMCPY", "bytes IN (8,16)")
        clears = timing("MEMSET", "bytes IN (8,16)")
        kernels = timing("KERNEL")
    if len(big)!=2 or len(copies) not in (steps,2*steps) or len(clears) not in (steps,2*steps):
        raise ValueError(f"unexpected copy counts in {db}")
    nc, nz = len(copies)//steps, len(clears)//steps
    # Exclude initialization, layout conversion and final field copy.
    boundary = sum(t-max(e for _,e in kernels if e<=t) for t,_ in clears[nz::nz])
    second = sum(copies[i+1][1]-copies[i][1] for i in range(0,len(copies),2)) if nc==2 else 0
    return [round(v/1e6,4) for v in (big[0][1]-big[0][0],big[1][1]-big[1][0],
                                    sum(e-s for s,e in copies),boundary,second)]

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review",type=Path)
    p=parser.parse_args().review.resolve()
    print("grid arm field_h2d_ms field_d2h_ms scalar_copy_ms step_gap_ms second_read_ms")
    for g,arms in json.loads((p/"plan.json").read_text())["plans"].items():
        for arm in arms:
            root=p/"profiles"/g/("nsys-"+arm)
            rows=json.loads((root/"kernels.json").read_text())
            steps=sum(r["calls"] for r in rows if "cfl_stage1_fixed" in r["kernel"])
            if not steps:
                raise ValueError(f"No fixed CFL kernel in {root}")
            print(g,arm,*summarize(root/"trace.sqlite",steps))
