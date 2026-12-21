#!/usr/bin/env python3
"""Check the sm_80 SASS and resource usage of V7/V8 for all block sizes."""
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
resources = (out / "resources.txt").read_text()
seen = set()
print("mode strategy threads registers shared_bytes shuffle barrier cas64 max64")
for body in (out / "cfl_sass.txt").read_text().split("Function : ")[1:]:
    header = body.splitlines()[0]
    m = re.search(r"cfl_stage1<\(int\)(\d+), \(fp::CflMode\)([78]), \(bool\)([01])>", header)
    if not m:
        continue
    threads, mode, native = map(int, m.groups())
    usage = resources.split("Function " + header + ":")[1].splitlines()[1]
    reg, shared = [int(re.search(k + r":(\d+)", usage)[1]) for k in ("REG", "SHARED")]
    shuffle, barrier, cas, maximum = (len(re.findall(r"\b" + op, body)) for op in
        (r"SHFL\.", r"BAR\.", r"ATOMG\.E\.CAS\.64", r"ATOMG\.E\.MAX\.64"))
    print("V" + str(mode), "MAX" if native else "CAS", threads, reg, shared, shuffle, barrier, cas, maximum)
    if (shared or barrier or bool(shuffle) != (mode == 8) or
            bool(maximum) != bool(native) or bool(cas) == bool(native)):
        raise SystemExit("Unexpected instructions or shared storage: " + header)
    seen.add((threads, mode, native))
if seen != {(t, m, a) for t in (128, 256, 512) for m in (7, 8) for a in (0, 1)}:
    raise SystemExit("Missing specialization")
