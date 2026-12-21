"""Offline A11 review audit. Recompute eligibility, order, means, paired deltas and resource contrasts."""
import argparse
import math
from pathlib import Path
import random
import re
import statistics as st
from run_a11_review import (CASES, GRIDS, SIZES, WARMUP, REPEATS, check_dispatch,
                            compare, design, load, read, save, history, EXPECTED, STOP)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def audit(out,previous):
    plan=load(out/"plan.json")
    spec=design(previous)
    require(all(plan[k]==v for k,v in spec.items()),"Baseline or design mismatch")
    valid={}
    checks=[]
    for filename,cases,kind in [("correctness.csv",CASES[:1],"checks"),("tail.csv",CASES,"tail")]:
        rows=read(out/filename)
        wanted={(g,a,c,b) for g,arms in spec["plans"].items() for a in arms for c in cases for b in ("release","strict")}
        seen={}
        for r in rows:
            key=tuple(r[k] for k in ("grid","arm","case","build"))
            g,a,c,b=key
            require(key in wanted and key not in seen,str(key))
            seen[key]=r
            require(all(r[k]=="True" for k in ("correctness_pass","finite","bitwise_trace")),str(key))
            require(float(r["min_rho"])>0 and float(r["min_raw_pressure"])>0 and
                    r["periodic_conservation"]==("True" if c==CASES[0] else "N/A"),str(key))
            logs=out/kind/g/c/b
            check_dispatch((logs/(a+".log")).read_text(),spec["plans"][g][a])
            steps=int(r["steps"])
            require(kind=="tail" or steps==GRIDS[g],"Step count")
            traces=history(read(logs/(a+".trace")),steps,STOP if c==CASES[0] else .0005)
            require(traces==history(read(logs/"B.trace"),steps,STOP if c==CASES[0] else .0005),"CFL drift")
            exact=r["bitwise_state"]=="True"
            require((b=="release" or exact) and float(r["max_scaled_error"])<=float(r["tolerance"]),str(key))
            valid[g,a]=valid.get((g,a),True) and exact
        require(set(seen)==wanted,"Missing "+filename)
        for (g,a,c,b),r in seen.items():
            base=seen[g,"B",c,b]
            require((r["state_sha256"]==base["state_sha256"])==(r["bitwise_state"]=="True"),"State digest")
            if a=="B" and b=="release" and kind=="checks":
                tag=EXPECTED[g][0]
                [parent]=[x for x in read(previous/"correctness.csv") if x["grid"]==g and x["arm"]==tag]
                require(parent["state_sha256"]==r["state_sha256"] and
                        read(previous/g/"logs"/(tag+".trace"))==read(out/kind/g/c/b/"B.trace"),"A11 mismatch")
        checks+=rows
        print(filename,len(rows),"exact",sum(x["bitwise_state"]=="True" for x in rows),
              "max scaled",max(float(x["max_scaled_error"]) for x in rows))
    for grid in SIZES:
        for arm in ("W","R1C1","L"):
            for tool in ("memcheck","racecheck","synccheck"):
                text=(out/"sanitizer"/f"{grid}-{arm}-{tool}.log").read_text()
                check_dispatch(text,spec["plans"][grid][arm])
                require(("RACECHECK SUMMARY: 0 hazards" if tool=="racecheck" else "ERROR SUMMARY: 0 errors") in text,tool)
    print("Sanitizer 27/27")
    contrasts=[]
    for stage in ("screen","confirm","repeat"):
        d=out/stage
        summary=read(d/"summary.csv") if (d/"summary.csv").exists() else []
        expect=set()
        for grid,arms in spec["plans"].items():
            seed=spec["seed"]
            if stage=="repeat":
                rows=read(out/"release"/"summary.csv")
                faster=sorted((r for r in rows if r["grid"]==grid and r["arm"] in arms
                               and float(r["gain_ms"])>0),key=lambda r:float(r["mean_ms"]))
                if not faster:continue
                chosen=[r["arm"] for r in faster if valid[grid,r["arm"]]]
                arms={a:arms[a] for a in ["B",faster[0]["arm"]]+chosen[:1]}
                seed=4783
            if stage=="confirm":
                winners=[r for r in read(out/"screen"/"summary.csv") if r["grid"]==grid and
                         valid[grid,r["arm"]] and float(r["gain_ms"])>0]
                if not winners:continue
                best=min(winners,key=lambda r:float(r["mean_ms"]))["arm"]
                arms={a:arms[a] for a in ("B",best)}
                seed=spec["confirmation_seed"]
            order=list(arms)
            rng=random.Random(seed)
            records=read(d/grid/"samples.csv")
            require(len(records)==len(arms)*(WARMUP+REPEATS),"Samples incomplete")
            j=0
            for rep in range(-WARMUP,REPEATS):
                rng.shuffle(order)
                for pos,arm in enumerate(order):
                    x=records[j]
                    j+=1
                    require((x["grid"],x["arm"],int(x["sample"]),int(x["position"]),x["warmup"])==
                            (grid,arm,rep,pos,str(rep<0)),"Order mismatch")
                    log=(d/grid/"logs"/f"{arm}_{rep}.log").read_text()
                    [(sec,num)]=re.findall(r"CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)",log)
                    require(float(sec)*1000==float(x["solver_ms"])>0 and int(num)==GRIDS[grid] and
                            "PHASE_PROFILE " not in log,"Timing mismatch")
            for r in compare(d,grid,arms):
                expect.add((grid,r["arm"]))
                [reported]=[x for x in summary if x["grid"]==grid and x["arm"]==r["arm"]]
                require(all(math.isclose(v,float(reported[k]),rel_tol=1e-13,abs_tol=1e-13)
                            if isinstance(v,float) else str(v)==reported[k] for k,v in r.items()) and
                        (stage=="repeat" or valid[grid,r["arm"]]==(reported["eligible"]=="True")),"Wrong summary")
            if stage=="screen":
                series={t:[float(r["solver_ms"]) for r in records if r["arm"]==t and r["warmup"]=="False"] for t in arms}
                for label,x,y in (("W-B","W","B"),("L-B","L","B"),("R0C1-R0C0","R0C1","R0C0"),
                                  ("R1C0-R0C0","R1C0","R0C0"),("R1C1-R0C0","R1C1","R0C0"),
                                  ("R1C1-R1C0","R1C1","R1C0"),("interaction","R1C1","R1C0")):
                    z=[v-w for v,w in zip(series[x],series[y])]
                    if label=="interaction":z=[v-b+a for v,b,a in zip(z,series["R0C1"],series["R0C0"])]
                    m=st.mean(z)
                    margin=2.262157*st.stdev(z)/math.sqrt(len(z))
                    contrasts.append(dict(grid=grid,contrast=label,delta_ms=m,low_ms=m-margin,high_ms=m+margin))
        require(len(summary)==len(expect),"Missing or extra rows")
        print(stage,len(summary)*WARMUP,"warmups",len(summary)*REPEATS,"measurements")
    save(out/"contrasts.csv",contrasts)
    print("PASS: paired timing, all validation records and baseline checks")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path,required=True)
    a=p.parse_args()
    audit(a.out,a.previous)
