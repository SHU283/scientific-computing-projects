#!/usr/bin/env python3
"""Profile the A11 review matrix. Repeating the same command resumes verified jobs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from profile_fast_faces import (CALLS, GLOBAL_NAMES, NAME, PAD_SHAPES, SHAPE_PARENTS,
                                check_kernel, check_launch, check_solver)
from profile_weno_group import TOOLS, put, run_job, select_plans, validate_raw

PADS = {"256x256": [0, 0], "600x600": [2, 1], "1024x1024": [1, 0]}
LOCAL_POLICIES = {"S": 1, "M": 2, "D": 3, "P": 4, "T": 5, "Q": 6, "Q4": 6, "H": 6, "K": 7}
STAGES = {"B": 0, "R": 0, "F": 1, "V": 2}
IO_POLICIES = {"B": 0, "R": 0, "P": 1, "D": 2, "J": 3}
IO_PARENTS = {"256x256": "F", "600x600": "R", "1024x1024": "V"}
DEBUG = ("FP_PHASE_PROFILE", "FP_OPT_EVENTS", "FP_CUDA_CFL_PROFILE",
         "FP_CUDA_CFL_TRACE", "FP_CUDA_CFL_STATE", "FP_CUDA_TIMING")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flags(env):
    w, r, l, c = (int(env.get("FP_WENO3_A11_" + key, default))
                  for key, default in (("WARP_FACES", 0), ("LB4", 0),
                                       ("SCOPED_RELOAD", 0), ("CARVEOUT", -1)))
    if (any(v not in (0, 1) for v in (w, r, l)) or w+r+l > 1 or c not in (-1, 60, 80, 100)):
        raise ValueError("Invalid A11 switch combination")
    return w, r, l, c


def stage_policy(grid, arm, env):
    level = int(env.get("FP_WENO3_A11_STAGE", 0))
    if level != STAGES.get(arm, 0):
        raise ValueError(f"{grid}/{arm}: unexpected A11 stage {level}")
    if arm in ("R", "F", "V"):
        local = 6 if grid == "256x256" else 7
        if (int(env.get("FP_WENO3_A11_LOCAL", 0)) != local
                or flags(env) != (0, int(local == 7), 0, 100 if local == 7 else -1)
                or env.get("FP_WENO3_A11_ZERO_TAU") != "1"):
            raise ValueError(f"{grid}/{arm}: expected the selected Q/K parent")
    return level


def check_fused_solver(out, grid, log, config):
    # The dedicated fused kernel keeps the generic engine and its RK flag off.
    mask, layout, global_id, (bx, by, k), (s, f) = config
    markers = {"FIXED": f"mask{mask} faces=1 split=0", "LAYOUT": str(layout),
               "GLOBAL": GLOBAL_NAMES[global_id], "SHAPE": f"{bx}x{by} k={k}",
               "PAD": f"state={s} flux={f}"}
    for key, value in markers.items():
        if re.findall(rf"^WENO_{key} (.*)$", log, re.M) != [value]:
            raise ValueError(f"{out}: expected WENO_{key} {value}")
    opts = re.findall(r"^WENO_OPT .*", log, re.M)
    if (len(opts) != 1 or not {"engine=0", "fused=0"}.issubset(opts[0].split())
            or re.findall(r"time steps\s*:\s*(\d+)", log) != [str(CALLS[grid]//3)]
            or "cuda 2D weno3 solver : passed" not in log):
        raise ValueError(f"{out}: invalid fused solver log")


def check_instance(out, grid, arm, env, name):
    w, r, l, c = flags(env)
    suffix = "_warp" if w else "_lb4" if r else "_reload" if l else ""
    zero = env.get("FP_WENO3_A11_ZERO_TAU") == "1"
    local = int(env.get("FP_WENO3_A11_LOCAL", 0))
    level = stage_policy(grid, arm, env)
    if level:
        suffix = f"_stage{level}"
    elif arm == "R":
        suffix += f"_local{local}"
    elif local:
        if not (zero and LOCAL_POLICIES.get(arm) == local and (r or arm in ("T","Q"))):
            raise ValueError(f"{grid}/{arm}: invalid local policy {local}")
        suffix += f"_local{local}"
    elif zero:
        suffix += "_zero"
    match = re.search(r"\b" + NAME + r"(\w*)\s*<", name)
    if not match or match[1] != suffix:
        raise ValueError(f"{grid}/{arm}: unexpected kernel specialization {name}")
    config = (*SHAPE_PARENTS[grid], PAD_SHAPES[grid], PADS[grid])
    check_kernel(name.replace(NAME + suffix, NAME), arm, *config)
    log = (out/"solver.log").read_text(errors="replace")
    io = int(env.get("FP_WENO3_A11_IO", 0))
    if re.findall(r"^WENO_IO .*", log, re.M) != ([f"WENO_IO {io}"] if io else []):
        raise ValueError(f"{out}: incorrect step I/O dispatch")
    if re.findall(r"^WENO_STAGE .*", log, re.M) != ([f"WENO_STAGE {level}"] if level else []):
        raise ValueError(f"{out}: incorrect fixed-stage dispatch")
    if level:
        check_fused_solver(out, grid, log, config)
    else:
        check_solver(out, grid, *config)
    if re.findall(r"^WENO_ZERO_TAU .*", log, re.M) != (["WENO_ZERO_TAU 1"] if zero else []):
        raise ValueError(f"{out}: incorrect zero-tau dispatch")
    if re.findall(r"^WENO_LOCAL .*", log, re.M) != ([f"WENO_LOCAL {local}"] if local else []):
        raise ValueError(f"{out}: incorrect local policy dispatch")
    marker = f"WENO_A11 warp={w} lb4={r} reload={l} carveout={c}"
    if re.findall(r"^WENO_A11 .*", log, re.M) != [marker]:
        raise ValueError(f"{out}: expected {marker}")
    resources = re.findall(r"^WENO_RESOURCES regs=(\d+) static=(\d+) dynamic=(\d+) active=(\d+)$", log, re.M)
    if len(resources) != 1:
        raise ValueError(f"{out}: missing or duplicate occupancy prediction")
    return tuple(map(int, resources[0]))


def check_step_io(out, grid, io):
    report = load(out/"nsys.json")
    steps = CALLS[grid]//3
    transfers = steps if io & 1 else 2*steps
    # H2D and D2H of the complete field plus the startup smoke-test D2H.
    expected = {"cudaMemcpy": transfers+3, "cudaMemsetAsync": transfers,
                "cudaStreamSynchronize": 0 if io & 2 else steps}
    for name, count in expected.items():
        found = sum(r["calls"] for r in report["runtime"]
                    if re.fullmatch(name + r"(?:_v\d+)?", r["api"]))
        if found != count:
            raise ValueError(f"{out}: expected {count} {name} calls, observed {found}")
    # The startup smoke test adds one synchronous memset. The CFL payload
    # stays two FP64 words per step even when combined into one transfer.
    n = int(grid.split("x")[0])
    d2h = sum(r["bytes"] for r in report["copy_kind"] if r["kind"] == 2)
    if (report["MEMCPY"]["records"] != transfers+3 or report["MEMSET"]["records"] != transfers+1
            or d2h != 32*n*n + 16*steps + 4):
        raise ValueError(f"{out}: inconsistent step transfer counts or payload")
    return dict(nsys_memcpy_calls=expected["cudaMemcpy"], nsys_memset_async_calls=transfers,
                nsys_stream_sync_calls=expected["cudaStreamSynchronize"])


def systems(out, grid, arm, env):
    rows = load(out/"kernels.json")
    kernels = [k for k in rows if NAME in k["kernel"]]
    calls = CALLS[grid]
    if len(kernels) != 1 or kernels[0]["calls"] != calls:
        raise ValueError(f"{out}: expected {calls} calls of one spatial kernel")
    k = kernels[0]
    check_instance(out, grid, arm, env, k["kernel"])

    def stage(names, expected):
        items = [x for x in rows if any(key in x["kernel"] for key in names)]
        if sum(x["calls"] for x in items) != expected:
            raise ValueError(f"{out}: incomplete {names} timeline")
        return sum(x["total_ms"] for x in items)

    if not (k["total_ms"] > 0 and math.isclose(k["mean_us"], 1000*k["total_ms"]/calls)):
        raise ValueError(f"{out}: invalid RHS timings")
    rk_calls = 0 if stage_policy(grid, arm, env) else calls
    return dict(nsys_rhs_ms=k["total_ms"], nsys_calls=calls, nsys_mean_us=k["mean_us"],
                nsys_rk_ms=stage(("fixed_euler<", "fixed_blend<"), rk_calls),
                nsys_cfl_kernel_ms=stage(("cfl_stage1_fixed<",), calls//3),
                nsys_convert_ms=stage(("fixed_convert<",), 2),
                nsys_kernel_ms=sum(x["total_ms"] for x in rows), nsys_kernel_name=k["kernel"])


def compute(out, grid, arm, env):
    name = validate_raw(out/"raw.csv", NAME)
    regs, static, dynamic, active = check_instance(out, grid, arm, env, name)
    lines = (out/"raw.csv").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "Kernel Name" in line and "ID" in line)
    units, data = csv.DictReader(lines[start:])
    check_launch(data, grid, PAD_SHAPES[grid])
    with (out/"sections.csv").open(encoding="utf-8", newline="") as f:
        details = {k["Metric Name"]: k["Metric Value"] for k in csv.DictReader(f) if k["Metric Name"]}

    def value(key, source=data):
        v = float(source[key].replace(",", ""))
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{out}: invalid {key}")
        return int(v) if v.is_integer() else v

    def pair(key):
        return [value("l1tex__" + key + "_op_" + op + ".sum") for op in ("ld", "st")]

    limits = {key: value("launch__occupancy_limit_" + key)
              for key in ("blocks", "warps", "registers", "shared_mem")}
    blocks = min(limits.values())
    if (regs != value("launch__registers_per_thread") or static != value("launch__shared_mem_per_block_static")
            or dynamic != value("launch__shared_mem_per_block_dynamic")
            or units["launch__shared_mem_config_size"] != "byte"
            or value("launch__block_size") != 256):
        raise ValueError(f"{out}: solver and profiler resource mismatch")
    ld, st = pair("t_sectors_pipe_lsu_mem_local")
    bl, bs = pair("data_bank_conflicts_pipe_lsu_mem_shared")
    wl, ws = pair("data_pipe_lsu_wavefronts_mem_shared")
    stalls = {key + "_cycles_per_issue": value("smsp__average_warps_issue_stalled_" + key +
                                               "_per_issue_active.ratio")
              for key in ("barrier", "wait", "math_pipe_throttle", "short_scoreboard", "long_scoreboard")}
    return dict(ncu_rhs_us=value("gpu__time_duration.sum")/1000, registers=regs,
                allocated_regs_per_block=value("launch__registers_per_thread_allocated"),
                static_bytes=static, dynamic_bytes=dynamic,
                driver_shared_bytes=value("launch__shared_mem_per_block_driver"),
                allocated_shared_bytes=value("launch__shared_mem_per_block_allocated"),
                carveout_bytes=value("launch__shared_mem_config_size"),
                register_limit_blocks=limits["registers"], shared_limit_blocks=limits["shared_mem"],
                runtime_predicted_blocks=active, active_blocks_per_sm=blocks,
                resident_warps=blocks*8, theoretical_occupancy_pct=value("Theoretical Occupancy", details),
                achieved_warps=value("sm__warps_active.avg.per_cycle_active"),
                occupancy_pct=value("sm__warps_active.avg.pct_of_peak_sustained_active"),
                local_ld_sectors=ld, local_st_sectors=st, local_sectors=ld+st, bank_conflicts=bl+bs,
                shared_wavefronts=wl+ws, shared_load_wavefronts=wl, shared_store_wavefronts=ws,
                warp_instructions=value("smsp__inst_executed.sum"),
                fp64_pipe_pct=value("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed"),
                fp64_ops=load(out/"roofline.json")["fp64_ops"],
                eligible_warps_per_scheduler=value("smsp__warps_eligible.avg.per_cycle_active"),
                no_eligible_pct=value("No Eligible", details), issue_busy_pct=value("Issue Slots Busy", details),
                sm_cycles_active=value("sm__cycles_active.avg"), sm_cycles_elapsed=value("sm__cycles_elapsed.avg"),
                sm_clock_mhz=value("sm__cycles_elapsed.avg.per_second")/1e6,
                l1_hit_pct=value("l1tex__t_sector_hit_rate.pct"), l2_hit_pct=value("lts__t_sector_hit_rate.pct"),
                dram_read_bytes=value("dram__bytes_read.sum"), dram_write_bytes=value("dram__bytes_write.sum"),
                kernel_name=name, **stalls)


def save(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("build/final_project"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true", help="Recheck local exports without GPU access")
    args = parser.parse_args()
    spec = load(args.plan)
    _, plans = select_plans(spec["plans"])
    if set(plans) - CALLS.keys() or spec.get("case", "gaussian_advection_2d") != "gaussian_advection_2d":
        parser.error("Unsupported A11 case or grid")
    root, exe = args.out.resolve(), args.exe.resolve()
    clean = {k: v for k, v in os.environ.items() if not k.startswith("FP_")}
    digest = spec.get("current_sha256")
    if not args.audit_only:
        actual = hashlib.sha256(exe.read_bytes()).hexdigest()
        if digest and actual != digest:
            parser.error("Profiler executable differs from measured plan")
        digest = actual
        gpu = json.loads(subprocess.check_output([str(exe.parent/"gpu_info")], env=clean, text=True))
        if spec.get("device", gpu) != gpu:
            parser.error("GPU differs from measured plan")
    status, summary = [], []
    for grid, group in plans.items():
        nx, ny = grid.split("x")
        if spec.get("step_io") and (not spec.get("stage_fusion") or set(group) != IO_POLICIES.keys()):
            raise ValueError(f"{grid}: incomplete step I/O design")
        cmd = [str(exe), "--method=weno3", "--backend=cuda", f"--nx={nx}", f"--ny={ny}",
               "--problem=gaussian_advection_2d", "--boundary=periodic", "--final_time=0.0125",
               "--cfl=0.4", "--output=none"]
        for arm, params in group.items():
            env = clean | {k: str(v) for k, v in params.items() if k.startswith("FP_") and k not in DEBUG}
            env["FP_OPT_PRINT"] = "1"
            w, r, l, c = flags(env)
            row = dict(grid=grid, arm=arm, warp=w, lb4=r, reload=l, carveout_request=c, status="pending")
            # I/O variants share the previous winner's exact device kernel.
            kernel_arm = arm
            io = int(env.get("FP_WENO3_A11_IO", 0))
            if spec.get("step_io"):
                if io != IO_POLICIES[arm]:
                    raise ValueError(f"{grid}/{arm}: step I/O policy does not match plan label")
                kernel_arm = "B" if arm == "B" else IO_PARENTS[grid]
                row["io_policy"] = io
            elif io:
                raise ValueError(f"{grid}/{arm}: unexpected step I/O variant")
            if spec.get("stage_fusion"):
                if kernel_arm not in STAGES:
                    raise ValueError(f"{grid}/{arm}: unexpected stage-fusion arm")
                row.update(local_policy=int(env.get("FP_WENO3_A11_LOCAL", 0)),
                           zero_tau=int(env.get("FP_WENO3_A11_ZERO_TAU", 0)),
                           stage_policy=stage_policy(grid, kernel_arm, env))
            elif spec.get("local_balance"):
                local = int(env.get("FP_WENO3_A11_LOCAL", 0))
                if local != LOCAL_POLICIES.get(arm, 0):
                    raise ValueError(f"{grid}/{arm}: local policy does not match plan label")
                row.update(local_policy=local, zero_tau=int(env.get("FP_WENO3_A11_ZERO_TAU", 0)))
            summary.append(row)
            for tool in TOOLS:
                out = root/"profiles"/grid/(tool+"-"+arm)
                record = dict(grid=grid, arm=arm, tool=tool)
                read = systems if tool == "nsys" else compute
                print(grid, arm, tool, flush=True)

                def check(folder):
                    report = "trace.nsys-rep" if tool == "nsys" else "kernel.ncu-rep"
                    if not (folder/report).stat().st_size:
                        raise ValueError(f"Empty {report}")
                    row.update(read(folder, grid, kernel_arm, env))
                    if spec.get("stage_fusion") and tool == "nsys":
                        row["nsys_rhs_rk_ms"] = row["nsys_rhs_ms"] + row["nsys_rk_ms"]
                        if spec.get("step_io"):
                            row.update(check_step_io(folder, grid, io))

                try:
                    if args.audit_only:
                        marker = load(out/"SUCCESS.json")
                        digest = digest or marker["binary_sha256"]
                        if marker["binary_sha256"] != digest:
                            raise ValueError("Mismatched captured executable")
                        check(out)
                        record["status"] = "verified"
                    else:
                        record["status"] = run_job(tool, out, cmd, env, gpu, digest, NAME, check)
                    if row["status"] != "failed" and tool == TOOLS[-1]:
                        row["status"] = "completed"
                except Exception as exc:
                    record.update(status="failed", error=str(exc))
                    row["status"] = "failed"
                    print("FAILED", exc, file=sys.stderr, flush=True)
                    if not args.audit_only and out.is_dir() and not (out/"SUCCESS.json").exists():
                        put(out/"FAILED.json", record)
                status.append(record)
                if not args.audit_only:
                    put(root/"profile_status.json", status)
                    save(root/"profiles.csv", summary)
    failures = sum(job["status"] == "failed" for job in status)
    if args.audit_only and not failures:
        with (root/"profiles.csv").open(encoding="utf-8", newline="") as f:
            expected = list(csv.DictReader(f))
        if len(expected) != len(summary):
            raise ValueError("Incomplete profiling summary")
        for saved, actual in zip(expected, summary):
            if saved.keys() != actual.keys():
                raise ValueError("Profile column mismatch")
            for key, value in actual.items():
                # Python 3.12 changed float summation. Permit roundoff in stage totals.
                if key in ("nsys_rk_ms", "nsys_rhs_rk_ms", "nsys_kernel_ms", "nsys_convert_ms", "nsys_cfl_kernel_ms"):
                    if math.isclose(float(saved[key]), value, rel_tol=1e-14, abs_tol=1e-14):
                        continue
                if saved[key] != str(value):
                    raise ValueError(f"{saved['grid']}/{saved['arm']}: {key} differs from export")
    print(f"{len(status)} jobs, {failures} failed", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
