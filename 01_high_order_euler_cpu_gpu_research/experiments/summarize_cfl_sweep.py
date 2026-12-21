#!/usr/bin/env python3
"""Summarize cfl_reduction_test --bench CSVs without dropping raw samples."""
import csv
from collections import defaultdict
from pathlib import Path
import statistics
import sys

groups = defaultdict(list)
for filename in sys.argv[1:]:
    with open(filename) as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("count", "mode", "threads", "blocks")) + (row.get("strategy", ""),)
            groups[key].append(row)
rows = []
for key, group in groups.items():
    result = dict(zip(("count", "mode", "threads", "blocks"), key))
    if key[-1]:
        result["strategy"] = key[-1]
    result["samples"] = len(group)
    for metric in ("stage1_ms", "stage2_ms", "chain_ms"):
        values = [float(row[metric]) for row in group]
        for name, function in (("median", statistics.median), ("min", min), ("max", max)):
            result[f"{metric}_{name}"] = function(values)
    rows.append(result)
if not rows:
    raise SystemExit("Pass one or more sweep CSV files")
writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
writer.writeheader()
writer.writerows(rows)
