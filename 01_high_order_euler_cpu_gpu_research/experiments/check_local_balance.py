"""Offline audit of A11 local-memory experiments, including independent paired repeats."""
import argparse
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics as st

from run_a11_review import (CASES, GRIDS, PREFIX, REPEATS, SIZES, STOP, WARMUP,
                            check_dispatch, check_timing_env, history, load, read, read_trace, save)

POLICIES = ("S", "M", "D", "P")
ROUNDING = ("T", "Q")
CONTROLS = ("B", "Z", "Z4")
TOOLS = ("memcheck", "racecheck", "synccheck")


def verify_plan(plan):
    rounding = plan.get("rounding", False)
    combo = plan.get("combo", False)
    fusion = plan.get("stage_fusion", False)
    step_io = plan.get("step_io", False)
    if step_io and not fusion:
        raise ValueError("Step I/O requires fixed-stage controls")
    if sum((combo,rounding,fusion))>1:
        raise ValueError("Mixed rounding and combination designs")
    seeds = (11003, 12007) if combo else (9137, 9929) if rounding else (7993, 8951)
    if fusion:
        seeds = (15013, 16001) if step_io else (13001, 14009)
    if (not plan.get("local_balance") or not plan.get("zero_tau")
            or set(plan["plans"]) != set(SIZES) or plan["case"] != CASES[0]
            or plan["final_time"] != STOP or (plan["seed"], plan["confirmation_seed"]) != seeds
            or (plan["warmup"], plan["repeats"]) != (5, 10)):
        raise ValueError("Unexpected local-balance design")
    sanitizer = {}
    for grid, env in plan["plans"].items():
        check_timing_env(env)
        b = env["B"]
        z = b | {PREFIX+"ZERO_TAU": "1"}
        z4 = z | {PREFIX+"LB4": "1", PREFIX+"CARVEOUT": "100" if grid == "600x600" else "80"}
        expected = {"B": b, "Z": z, "Z4": z4}
        if fusion:
            r = (z | {PREFIX+"LOCAL":"6"} if grid == "256x256" else
                 z4 | {PREFIX+"LOCAL":"7",PREFIX+"CARVEOUT":"100"})
            expected = dict(B=b, R=r, F=r|{PREFIX+"STAGE":"1"}, V=r|{PREFIX+"STAGE":"2"})
            sanitizer[grid] = ("F","V")
            if step_io:
                parent = expected[{"256x256":"F","600x600":"R","1024x1024":"V"}[grid]]
                expected = dict(B=b, R=parent, P=parent|{PREFIX+"IO":"1"},
                                D=parent|{PREFIX+"IO":"2"}, J=parent|{PREFIX+"IO":"3"})
                sanitizer[grid] = ("P","D","J")
        elif combo:
            q4 = z4 | {PREFIX+"LOCAL": "6"}
            expected = {"B": b}
            if grid == "256x256":
                expected.update(Z=z, Q=z | {PREFIX+"LOCAL": "6"})
            expected.update(Z4=z4, Q4=q4)
            if grid != "600x600":
                expected["H"] = q4 | {PREFIX+"CARVEOUT": "100"}
            expected["K"] = z4 | {PREFIX+"LOCAL": "7", PREFIX+"CARVEOUT": "100"}
            sanitizer[grid] = ("Q4", "K") if grid == "256x256" else ("K",)
        elif rounding:
            sanitizer[grid] = ROUNDING
            parent = z if grid == "256x256" else z4
            for i, arm in enumerate(ROUNDING, 5):
                expected[arm] = parent | {PREFIX+"LOCAL": str(i)}
        else:
            sanitizer[grid] = POLICIES
            if grid == "1024x1024":
                expected["C"] = z4 | {PREFIX+"CARVEOUT": "100"}
            for i, arm in enumerate(POLICIES, 1):
                parent = expected.get("C", z4) if arm == "S" else z4
                expected[arm] = parent | {PREFIX+"LOCAL": str(i)}
        if any(k.startswith(PREFIX) for k in b) or env != expected or list(env) != list(expected):
            raise ValueError(f"Missing or confounded controls: {grid}")
    return sanitizer


def verify_checks(root, plans, sanitizer):
    # State bytes are discarded by the runner. Compare its per-run hashes and
    # independently reconstruct the complete trajectory from retained traces.
    outcomes = {(g, a): {} for g, group in plans.items() for a in group}
    for folder, table, cases in (("checks", "correctness.csv", CASES[:1]), ("tail", "tail.csv", CASES)):
        missing = {(g, a, c, k) for g, group in plans.items()
                   for a, c, k in itertools.product(group, cases, ("strict", "release"))}
        records = read(root/table)
        for r in records:
            key = tuple(r[k] for k in ("grid", "arm", "case", "build"))
            if key not in missing:
                raise ValueError(f"Duplicate or unexpected check in {table}: {key}")
            missing.remove(key)
            g, a, case, build = key
            path = root/folder/g/case/build
            check_dispatch((path/(a+".log")).read_text(), plans[g][a])
            steps = int(r["steps"])
            trace = history(read_trace(path/(a+".trace")), steps, STOP if case == CASES[0] else .0005)
            digest = r["state_sha256"]
            if (not re.fullmatch("[0-9a-f]{64}", digest)
                    or (folder == "checks" and steps != GRIDS[g])
                    or r["correctness_pass"] != "True" or r["finite"] != "True"
                    or not 0 <= float(r["max_scaled_error"]) <= float(r["tolerance"]) <= 512*math.ulp(1.)*steps):
                raise ValueError(f"Failed numerical check in {table}: {key}")
            outcomes[g, a][folder, case, build] = digest, trace
        if missing:
            raise ValueError(f"Missing checks in {table}: {missing}")
        for r in records:
            g, a, case, build = (r[k] for k in ("grid", "arm", "case", "build"))
            state, trace = outcomes[g, a][folder, case, build]
            base, ref = outcomes[g, "B"][folder, case, build]
            if PREFIX+"IO" in plans[g][a] and (state, trace) != outcomes[g, "R"][folder, case, build]:
                raise ValueError(f"Step I/O changed R: {folder}/{g}/{a}/{case}/{build}")
            if (len(trace) != len(ref) or r["bitwise_state"] != str(state == base)
                    or r["bitwise_trace"] != str(trace == ref)
                    or (build == "strict" and (state != base or trace != ref))):
                raise ValueError(f"Incorrect comparison: {folder}/{g}/{a}/{case}/{build}")
    logs = root/"sanitizer"
    expected = {f"{g}-{a}-{tool}.log" for g, arms in sanitizer.items()
                for a, tool in itertools.product(arms, TOOLS)}
    if {p.name for p in logs.glob("*.log")} != expected:
        raise ValueError("Missing or unexpected sanitizer logs")
    for name in expected:
        g, a, tool = name[:-4].split("-")
        log = (logs/name).read_text()
        check_dispatch(log, plans[g][a])
        summary = re.findall(r"^=+ ((?:RACECHECK|ERROR) SUMMARY: .*)$", log, re.M)
        zero = "RACECHECK SUMMARY: 0 hazards" if tool == "racecheck" else "ERROR SUMMARY: 0 errors"
        if len(summary) != 1 or not summary[0].startswith(zero):
            raise ValueError(f"Bad sanitizer result: {name}")
    return outcomes


def paired(x, y):
    gain = [a-b for a, b in zip(x, y, strict=True)]
    margin = {10: 2.262157, 20: 2.093024}[len(gain)]*st.stdev(gain)/math.sqrt(len(gain))
    return dict(mean_ms=st.mean(y), std_ms=st.stdev(y), median_ms=st.median(y),
                speedup=st.mean(x)/st.mean(y), wins=sum(v > 0 for v in gain),
                gain_ms=st.mean(gain), low_ms=st.mean(gain)-margin, high_ms=st.mean(gain)+margin)


def samples(folder, grid, seed, expected, outcomes):
    summary = [r for r in read(folder/"summary.csv") if r["grid"] == grid]
    order = [r["arm"] for r in summary]
    if order != list(expected):
        raise ValueError(f"Unexpected selection or order in {folder}/{grid}: {order} vs {expected}")
    rng = random.Random(seed)
    times = {a: [] for a in order}
    logs = folder/grid/"logs"
    indices = range(-WARMUP, REPEATS)
    names = {f"{a}_{i}.log" for a in order for i in indices}
    rows = read(folder/grid/"samples.csv")
    if len(rows) != len(names) or {p.name for p in logs.glob("*.log")} != names:
        raise ValueError(f"Missing or extra samples or logs: {folder}/{grid}")
    rows = iter(rows)
    for i in indices:
        rng.shuffle(order)
        for pos, arm in enumerate(order):
            r = next(rows)
            if (r["grid"], r["arm"], int(r["sample"]), int(r["position"]), r["warmup"]) != (
                    grid, arm, i, pos, str(i < 0)):
                raise ValueError(f"Unexpected trial: {r}")
            log = (logs/f"{arm}_{i}.log").read_text()
            [(sec, steps)] = re.findall(r"^CUDA_SOLVER_TIME seconds=(\S+) steps=(\d+)$", log, re.M)
            ms, wall = float(sec)*1000, float(r["process_ms"])
            if (not 0 < ms <= wall < math.inf or not math.isclose(ms, float(r["solver_ms"]), rel_tol=1e-12)
                    or int(steps) != GRIDS[grid] or int(r["steps"]) != GRIDS[grid]
                    or re.findall(r"^grid +: (\d+ x \d+)$", log, re.M) != [grid.replace("x", " x ")]
                    or re.findall(r"^problem +: (\S+)$", log, re.M) != [CASES[0]]):
                raise ValueError(f"Timer or workload mismatch: {r}")
            if i >= 0:
                times[arm].append(ms)
    for r in summary:
        a = r["arm"]
        metrics = paired(times["B"], times[a])
        metrics.update({f"delta{i}": x-y for i, (x, y) in enumerate(zip(times["B"], times[a]))})
        if (r["eligible"] != str(outcomes[grid, a] == outcomes[grid, "B"])
                or any(not math.isclose(val, float(r[k]), rel_tol=1e-12, abs_tol=1e-12)
                       for k, val in metrics.items())):
            raise ValueError(f"Summary mismatch: {folder}/{grid}/{a}")
    return times


def audit(root):
    plan = load(root/"plan.json")
    sanitizer = verify_plan(plan)
    outcomes = verify_checks(root, plan["plans"], sanitizer)
    for stage in ("screen", "repeat"):
        if {r["grid"] for r in read(root/stage/"summary.csv")} != set(SIZES):
            raise ValueError(f"Invalid grids in {stage}")
    result, count = [], 0
    candidates = {}
    for grid, group in plan["plans"].items():
        screen = samples(root/"screen", grid, plan["seed"], group, outcomes)
        if plan.get("stage_fusion"):
            repeated = list(group)
        elif plan.get("combo"):
            # H measures carveout alone and is only included in the first batch.
            repeated = [a for a in group if a != "H"]
        else:
            policies, keep = (ROUNDING, 1) if plan.get("rounding") else (POLICIES, 2)
            top = sorted(policies, key=lambda a: st.mean(screen[a]))[:keep]
            control = ["C"] if "S" in top and "C" in group else []
            repeated = [*CONTROLS, *control, *top]
        repeat = samples(root/"repeat", grid, plan["confirmation_seed"], repeated, outcomes)
        count += (len(screen)+len(repeat))*(WARMUP+REPEATS)
        both = {a: screen[a]+repeat[a] for a in repeat}
        if plan.get("combo") or plan.get("stage_fusion"):
            fastest = min(both, key=lambda a: st.mean(both[a]))
            candidates[grid] = dict(arm=fastest, solver_ms=st.mean(both[fastest]),
                                    samples=len(both[fastest]), env=group[fastest],
                                    bitwise_vs_B=outcomes[grid,fastest] == outcomes[grid,"B"])
        batches = [("screen", screen), ("repeat", repeat), ("both", both)]
        if grid == "1024x1024" and "S" in group and (root/"shared").exists():
            shared = samples(root/"shared", grid, 10039, ("B","Z4","C","S"), outcomes)
            count += len(shared)*(WARMUP+REPEATS)
            batches.extend([("shared", shared), ("screen+shared", {a:screen[a]+shared[a] for a in shared})])
        for stage, values in batches:
            for arm, y in values.items():
                parents = ["R", "B"] if plan.get("stage_fusion") else ["Z4", "B"]
                if arm == "V":
                    parents.append("F")
                if arm == "J" and plan.get("step_io"):
                    parents.extend(("P", "D"))
                if grid == "256x256" and "Z" in values:
                    parents.append("Z")
                if arm == "S" and "C" in values:
                    parents.append("C")
                if arm == "Q" and "T" in values:
                    parents.append("T")
                if arm == "Q4" and "Q" in values:
                    parents.append("Q")
                if arm in ("H", "K"):
                    parents.append("Q4")
                if arm == "K" and "H" in values:
                    parents.append("H")
                for parent in parents:
                    if parent == arm:
                        continue
                    x = values[parent]
                    result.append(dict(grid=grid, stage=stage, parent=parent, arm=arm, n=len(y),
                                       parent_ms=st.mean(x), **paired(x, y),
                                       saving_pct=100*(1-st.mean(y)/st.mean(x)),
                                       bitwise_vs_B=outcomes[grid, arm] == outcomes[grid, "B"],
                                       bitwise_vs_parent=outcomes[grid, arm] == outcomes[grid, parent]))
    save(root/"comparison.csv", result)
    if candidates:
        # Deliberately separate from winners.json, which drives the default chain.
        record = dict(diagnostic_only=True, selection="lowest mean of both paired batches",
                      case=plan["case"], final_time=plan["final_time"],
                      binary_sha256=plan["current_sha256"], grids=candidates)
        (root/"diagnostic_candidates.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    print(f"Verified {count} solver logs, {sum(map(len, outcomes.values()))} numerical checks, "
          f"{sum(map(len, sanitizer.values()))*len(TOOLS)} sanitizer logs and {len(result)} paired comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    audit(parser.parse_args().review)
