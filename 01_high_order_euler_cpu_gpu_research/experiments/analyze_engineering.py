#!/usr/bin/env python3
"""Read only observed records. Leave absent metrics explicitly unavailable."""
import csv
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

NA="N/A"

def nsys(out):
    con=sqlite3.connect((out/"trace.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    names={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    busy=[]
    stats={}
    for k in ("KERNEL","CONCURRENT_KERNEL","MEMCPY","MEMSET","GRAPH_TRACE"):
        name="CUPTI_ACTIVITY_KIND_"+k
        if name not in names:
            stats[k]=NA
            continue
        spans=list(con.execute(f"SELECT start,end FROM {name} ORDER BY start"))
        stats[k]=dict(records=len(spans),total_us=sum(y-x for x,y in spans)/1000)
        if k!="GRAPH_TRACE": busy.extend(spans)
        if k=="MEMCPY":
            stats["copy_kind"]=[dict(kind=t,bytes=b,time_us=ns/1000)
                for t,b,ns in con.execute(f"SELECT copyKind,sum(bytes),sum(end-start) FROM {name} GROUP BY copyKind")]
    stats["gpu_activity_gap_us"]=NA
    if any(isinstance(stats[t],dict) and stats[t]["records"] for t in ("KERNEL","CONCURRENT_KERNEL")):
        end=gap=0
        for a,b in sorted(busy):
            if end: gap+=max(0,a-end)
            end=max(end,b)
        stats["gpu_activity_gap_us"]=gap/1000
    stats["runtime"]=NA
    if {"CUPTI_ACTIVITY_KIND_RUNTIME","StringIds"}<=names:
        rows=con.execute("""SELECT s.value,count(*),sum(r.end-r.start),avg(r.end-r.start)
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            GROUP BY s.value ORDER BY sum(r.end-r.start) DESC""")
        stats["runtime"]=[dict(api=n,calls=c,total_us=t/1000,avg_us=m/1000) for n,c,t,m in rows]
    con.close()
    return stats


def roofline(out):
    # Use raw metric base units. A DFMA is two FP64 operations, no tensor work.
    lines=(out/"raw.csv").read_text().splitlines()
    first=next(i for i,t in enumerate(lines) if "Kernel Name" in t and "ID" in t)
    rows=list(csv.DictReader(lines[first:]))
    row=rows[-1]
    def value(k):
        try: return float(row[k].replace(",",""))
        except (KeyError,ValueError,AttributeError): return None
    metrics={k:value(k) for k in row if k and re.search(
        "dram__|dadd|dmul|dfma|gpu__time_duration|bank_conflicts|wavefronts|warps_active|warps_eligible|"
        "warp_issue_stalled|branch|sectors|hit_rate|registers|local_|throughput|spill",k)}
    results={"metrics":{k:v if v is not None else NA for k,v in metrics.items()}}
    parts=[value("smsp__sass_thread_inst_executed_op_"+k+"_pred_on.sum") for k in ("dadd","dmul","dfma")]
    traffic=[value("dram__bytes_"+k+".sum") for k in ("read","write")]
    ns=value("gpu__time_duration.sum")
    peak=float(os.getenv("FP64_GFLOPS","0"))
    bw=float(os.getenv("DRAM_GBS","0"))
    results.update(fp64_ops=NA,dram_bytes=NA,op_per_byte=NA,observed_gflops=NA,roof_gflops=NA,
                   fp64_peak_gflops=peak or NA,bandwidth_gbs=bw or NA)
    if None not in traffic: results["dram_bytes"]=sum(traffic)
    if None not in parts:
        ops=parts[0]+parts[1]+2*parts[2]
        results["fp64_ops"]=ops
        if ns: results["observed_gflops"]=ops/ns
        if None not in traffic and sum(traffic)>0:
            intensity=ops/sum(traffic)
            results["op_per_byte"]=intensity
            if peak>0 and bw>0: results["roof_gflops"]=min(peak,bw*intensity)
    return results


def sass(out):
    entries=[]
    group=None
    ops=re.compile(r"\b(DFMA|DMUL|DADD|MUFU|LDG|STG|LDS|STS|SHFL|BAR|LDL|STL)(?:\.[A-Z0-9_]+)*\b")
    with gzip.open(out/"sass.txt.gz","rt") as f:
        for line in f:
            if "Function :" in line:
                group={"kernel":line.split("Function :",1)[1].strip()}
                entries.append(group)
            elif group is not None:
                match=ops.search(line)
                if match: group[match[0]]=group.get(match[0],0)+1
    if not entries: raise ValueError("Missing SASS functions")
    return entries


if __name__=="__main__":
    name,path=sys.argv[1:]
    out=Path(path)
    data={"nsys":nsys,"roofline":roofline,"sass":sass}[name](out)
    (out/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
