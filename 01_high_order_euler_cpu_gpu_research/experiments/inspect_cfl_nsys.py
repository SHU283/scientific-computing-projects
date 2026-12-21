#!/usr/bin/env python3
"""Extract actual Nsight API timings; explicitly count available GPU records."""
import csv
from pathlib import Path
import sqlite3
import sys

rows = []
for filename in sys.argv[1:]:
    db = sqlite3.connect(filename)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kernels = sum(db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                  for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
                  if t in tables)
    mode = Path(filename).stem
    print(f"{mode}: GPU kernel records={kernels}", file=sys.stderr)
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        continue
    query = """SELECT s.value, COUNT(*), SUM(r.end-r.start)/1e6,
                      MIN(r.end-r.start)/1e6, MAX(r.end-r.start)/1e6
               FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
               GROUP BY s.value"""
    for name, count, total, low, high in db.execute(query):
        rows.append(dict(mode=mode, gpu_kernel_records=kernels, api=name,
                         count=count, total_ms=total, min_ms=low, max_ms=high))
    db.close()
if not rows:
    raise SystemExit("No CUDA runtime records available")
writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
writer.writeheader()
writer.writerows(rows)
