"""Preselected second Release batch: best raw candidate and best bitwise candidate per grid."""
import argparse
from pathlib import Path
from run_a11_review import (read, load, save, sha, bench, compare, SIZES, EXPECTED, CLEAN)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("review"))
    p.add_argument("--exe",type=Path,default=Path("release/final_project"))
    args=p.parse_args()
    out=args.out.resolve()
    binary=args.exe.resolve()
    if load(out/"release/binaries.json")["Trial"]["sha256"]!=sha(binary):
        raise ValueError("Use the same normal Release binary")
    d=out/"repeat"
    groups=load(out/"plan.json")["plans"]
    rows=read(out/"release/summary.csv")
    good={(r["grid"],r["arm"]) for r in read(out/"screen/summary.csv") if r["eligible"]=="True"}
    results=[]
    for g in SIZES:
        candidates=sorted((r for r in rows if r["grid"]==g and r["arm"] in groups[g] and float(r["gain_ms"])>0),
                          key=lambda r:float(r["mean_ms"]))
        eligible=[r for r in candidates if (g,r["arm"]) in good]
        if not candidates:continue
        tags=list(dict.fromkeys(["B",candidates[0]["arm"]]+[r["arm"] for r in eligible[:1]]))
        (d/g/"logs").mkdir(parents=True,exist_ok=False)
        group={k:groups[g][k] for k in tags}
        bench(d,g,group,dict.fromkeys(tags,"B"),dict.fromkeys(tags,EXPECTED[g][1]),binary,CLEAN,4783)
        checks=compare(d,g,group)
        results+=checks
        save(d/"summary.csv",results)
        print(g,[(r["arm"],round(r["mean_ms"],3),r["wins"]) for r in checks],flush=True)
if __name__=="__main__":main()
