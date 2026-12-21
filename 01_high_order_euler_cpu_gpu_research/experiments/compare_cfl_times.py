#!/usr/bin/env python3
"""Pair solver and event runs, checking workload equivalence before ranking."""
import csv
import math
import statistics
import sys
from pathlib import Path

from cfl_opt01 import MODES, read_trace, save


def read_samples(path, instrumented):
    runs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["nx"]), int(row["ny"]), row["mode"], int(row["sample"])
            if row["instrumented"] != str(instrumented) or key in runs:
                raise ValueError(f"Unexpected or duplicate sample in {path}: {key}")
            runs[key] = row
    return runs


def summarize(out, repeats=5):
    runtime = read_samples(out / "runtime/samples.csv", False)
    events = read_samples(out / "events/samples.csv", True)
    grids = sorted({key[:2] for key in runtime})
    expected = {(x, y, mode, i) for x, y in grids for mode in MODES for i in range(repeats)}
    if not expected or set(runtime) != expected or set(events) != expected:
        raise ValueError("Incomplete or mismatched timing groups")
    rows = []
    for x, y in grids:
        ref = None
        group = []
        for mode in MODES:
            keys = [(x, y, mode, i) for i in range(repeats)]
            for key in keys:
                trace = read_trace(out / "events" / f"{x}x{y}_{mode}_{key[-1]}.csv")
                history = [tuple(r[k] for k in ("step", "time", "mx", "my", "dt")) for r in trace]
                if ref is None:
                    ref = history
                if not history or history != ref or any(int(d[key]["steps"]) != len(ref)
                                                        for d in (runtime, events)):
                    raise ValueError(f"Different timestep history or step count at {key}")
                for field in ("threads", "blocks"):
                    if runtime[key][field] != events[key][field]:
                        raise ValueError(f"Launch configuration differs at {key}")
            result = dict(nx=x, ny=y, mode=mode, repeats=repeats, steps=len(ref),
                          final_time=ref[-1][1], threads=runtime[keys[0]]["threads"],
                          blocks=runtime[keys[0]]["blocks"])
            for field in ("solver_s", "chain_ms", "stage1_ms", "stage2_ms", "step_ms"):
                data = runtime if field == "solver_s" else events
                values = [float(data[k][field]) for k in keys]
                if any(not math.isfinite(v) or v < 0 for v in values):
                    raise ValueError(f"Invalid timing for {mode} {field}")
                if field != "stage2_ms" and min(values) <= 0:
                    raise ValueError(f"Missing timing for {mode} {field}")
                result[field + "_median"] = statistics.median(values)
                result[field + "_min"] = min(values)
                result[field + "_max"] = max(values)
            group.append(result)
        for row in group:
            for metric in ("solver_s", "chain_ms"):
                row[metric + "_speedup_vs_V0"] = group[0][metric + "_median"] / row[metric + "_median"]
            row["solver_ms_per_step"] = 1000 * row["solver_s_median"] / row["steps"]
        rows.extend(group)
    save(out / "comparison.csv", rows)
    print(f"Validated {len(expected)} runs per timing method. See {out / 'comparison.csv'}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5)
