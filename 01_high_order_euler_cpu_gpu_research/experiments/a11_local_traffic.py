"""Audit Nsight Compute local traffic and direct calls, one sampled RHS per row.

Run: python -B experiments/a11_local_traffic.py <review directory>

PCs are byte offsets from the kernel entry. CALL targets delimit address ranges,
not source-level functions. Per-PC theoretical L2 sectors and measured L1TEX
sectors have different definitions; their agreement here is an observed check.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
import subprocess


WARP = "Instructions Executed"
LANE = "Predicated-On Thread Instructions Executed"
LOCAL = "L2 Theoretical Sectors Local"
EMPTY_FIELDS = {
    "calls": "grid arm call_pc target_pc warp_instructions thread_calls",
    "local-pcs": "grid arm pc op sass warp_instructions thread_accesses requested_bytes theoretical_sectors preceding_call_target",
}
OP = re.compile(r"^(?:@!?P\w+\s+)?(LDL|STL|CALL|RET)\b")


def value(r, key):
    return int(r[key].replace(",", ""))


def source(file, kernel):
    with gzip.open(file, "rt", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
        if header[:2] != ["Kernel Name", kernel]:
            raise ValueError(f"{file}: wrong SASS kernel")
        rows = [r for r in csv.DictReader(f) if r["Address"].startswith("0x")]
    base = int(rows[0]["Address"], 16)
    pcs = {int(r["Address"], 16) - base: r for r in rows}
    if len(pcs) != len(rows) or min(pcs) != 0:
        raise ValueError(f"{file}: non-unique PCs or invalid entry")
    return base, pcs


def audit(folder, profile):
    grid, arm = profile["grid"], profile["arm"]
    tag = dict(grid=grid, arm=arm)
    file = folder/"profiles"/grid/("ncu-"+arm)/"source.csv.gz"
    base, pcs = source(file, profile["kernel_name"])
    calls, local = [], []
    sites = defaultdict(list)
    for pc, r in pcs.items():
        ins = r["Source"].strip()
        match = OP.match(ins)
        op = match[1] if match else ""
        if op == "CALL":
            addr = re.search(r"\b0x[0-9a-fA-F]+\s*$", ins)
            if not addr or int(addr[0], 16)-base not in pcs:
                raise ValueError(f"{file}: cannot resolve {ins}")
            target = int(addr[0], 16)-base
            sites[target].append(pc)
            calls.append(dict(**tag, call_pc=hex(pc), target_pc=hex(target),
                              warp_instructions=value(r, WARP), thread_calls=value(r, LANE)))
        elif op in ("LDL", "STL"):
            threads = value(r, LANE)
            if threads and r["Address Space"] != "Local":
                raise ValueError(f"{file}: address space mismatch at {pc:#x}")
            bits = value(r, "Access Size") if threads else 0
            local.append(dict(**tag, pc=hex(pc), op=op, sass=ins, warp_instructions=value(r, WARP),
                              thread_accesses=threads, requested_bytes=threads*bits//8,
                              theoretical_sectors=value(r, LOCAL)))
        elif LOCAL in r and value(r, LOCAL):
            raise ValueError(f"{file}: unhandled local access at {pc:#x}")

    targets = sorted(sites)
    grouped = defaultdict(list)
    for r in local:
        idx = bisect_right(targets, int(r["pc"], 16))-1
        target = targets[idx] if idx >= 0 else None
        r["preceding_call_target"] = hex(target) if target is not None else "entry"
        grouped[target].append(r)

    def count(records, field):
        return sum(r[field] for r in records)

    stats = dict(**tag, registers=profile["registers"], active_blocks_per_sm=profile["active_blocks_per_sm"])
    for op, name in (("LDL", "ld"), ("STL", "st")):
        selected = [r for r in local if r["op"] == op]
        measured = value(profile, f"local_{name}_sectors")
        stats.update({f"{name}_static_pcs": len(selected),
                      f"{name}_executed_pcs": sum(r["thread_accesses"] > 0 for r in selected),
                      f"{name}_warp_instructions": count(selected, "warp_instructions"),
                      f"{name}_thread_accesses": count(selected, "thread_accesses"),
                      f"{name}_requested_bytes": count(selected, "requested_bytes"),
                      f"{name}_l1tex_sectors": measured,
                      f"{name}_theoretical_sectors": count(selected, "theoretical_sectors")})
    total = stats["ld_l1tex_sectors"] + stats["st_l1tex_sectors"]
    if total != value(profile, "local_sectors"):
        raise ValueError(f"{file}: inconsistent measured sectors")
    theoretical = count(local, "theoretical_sectors")
    stats.update(local_sectors=total, sectors_agree=all(
        stats[k+"_l1tex_sectors"] == stats[k+"_theoretical_sectors"] for k in ("ld", "st")))
    # Use instruction addresses and observed counts only. Do not infer a C++
    # symbol, division, spill or cache miss from a target address or an opcode.
    hot = max(grouped, key=lambda t: count(grouped[t], "theoretical_sectors"), default=None)
    hot_pcs = grouped[hot] if theoretical else []
    entry = hot if theoretical else None
    next_target = next((x for x in targets if entry is not None and x > entry), max(pcs)+16)
    rets = [pc for pc, r in pcs.items() if entry is not None and entry <= pc < next_target
            and re.match(r"^(?:@!?P\w+\s+)?RET\b", r["Source"].strip())]
    incoming = [r for r in calls if entry is not None and int(r["target_pc"], 16) == entry]
    stats.update(hot_target=hex(entry) if entry is not None else ("entry" if theoretical else ""),
                 hot_ret_pcs=" ".join(map(hex, rets)),
                 hot_active_call_sites=sum(r["thread_calls"] > 0 for r in incoming),
                 hot_thread_calls=count(incoming, "thread_calls"),
                 hot_entry_threads=value(pcs[entry], LANE) if entry is not None else "",
                 hot_return_threads=sum(value(pcs[pc], LANE) for pc in rets),
                 hot_theoretical_sectors=count(hot_pcs, "theoretical_sectors"),
                 hot_pct=100*count(hot_pcs, "theoretical_sectors")/theoretical if theoretical else "")
    return stats, calls, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--export", action="store_true", help="Export SASS from the existing NCU reports")
    args = parser.parse_args()
    root = args.review
    with (root/"profiles.csv").open(encoding="utf-8-sig", newline="") as f:
        profiles = list(csv.DictReader(f))
    keys = {(r["grid"], r["arm"]) for r in profiles}
    if args.export:
        for grid, arm in sorted(keys):
            d = root/"profiles"/grid/("ncu-"+arm)
            dst = d/"source.csv.gz"
            if not dst.exists():
                raw = subprocess.check_output(["ncu", "--import", str(d/"kernel.ncu-rep"),
                                               "--page", "source", "--print-source", "sass", "--csv"])
                dst.write_bytes(gzip.compress(raw))
    files = {(p.parent.parent.name, p.parent.name[4:]) for p in
             (root/"profiles").glob("*/ncu-*/source.csv.gz")}
    if not keys or len(keys) != len(profiles) or keys != files or any(
            r["status"] != "completed" for r in profiles):
        raise ValueError("Missing, duplicate or incomplete profiles")
    summary, calls, local = [], [], []
    for profile in profiles:
        stats, sites, accesses = audit(root, profile)
        summary.append(stats)
        calls.extend(sites)
        local.extend(accesses)
        if stats["local_sectors"]:
            print(stats["grid"], stats["arm"], "LD/ST warp instructions",
                  stats["ld_warp_instructions"], stats["st_warp_instructions"],
                  "LD/ST thread accesses", stats["ld_thread_accesses"], stats["st_thread_accesses"],
                  "sectors", stats["local_sectors"], "hot target", stats["hot_target"],
                  "thread calls", stats["hot_thread_calls"], "hot %", stats["hot_pct"])
    dest = root/"local-traffic"
    dest.mkdir(exist_ok=True)
    for name, rows in (("summary", summary), ("calls", calls), ("local-pcs", local)):
        with (dest/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
            fields = list(rows[0]) if rows else EMPTY_FIELDS[name].split()
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(len(summary), "profiles;", sum(s["sectors_agree"] for s in summary),
          "with matching LD/ST sector sums;", len(calls), "CALL PCs;", len(local), "LDL/STL PCs")


if __name__ == "__main__":
    main()
