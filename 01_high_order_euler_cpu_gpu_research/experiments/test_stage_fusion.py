"""Cross-check fused Q/K stages against their own split parent on a local GPU."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile

from eng_check import CONSTANT, Reference
from run_a11_review import (CASES, CLEAN, check_dispatch, design, fusion_group,
                            history, read_trace, run, diff)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--formal", action="store_true", help="Use the full periodic advection workload")
    scale.add_argument("--one-step", action="store_true", help="Check one full RK step on each production grid")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for grid, old in design(args.previous)["plans"].items():
            cfg = fusion_group(grid, old["B"])
            exact, count, max_abs, max_dt = 0, 0, 0., 0.
            large = args.formal or args.one_step
            sizes = [tuple(map(int,grid.split("x")))] if large else [(9,7),(17,33),(33,31),(64,64)]
            for nx,ny in sizes:
                for test in (CASES[:1] if large else ("constant", *CASES)):
                    case = CASES[0] if test == "constant" else test
                    stop = .00005 if args.one_step else .0125 if case == CASES[0] else .0005

                    def solve(tag, end):
                        state, trace = d/"raw", d/"trace.csv"
                        flags = dict(FP_CUDA_TIMING="1", FP_OPT_PRINT="1",
                                     FP_OPT_CONSTANT=str(int(test=="constant")),
                                     FP_CUDA_CFL_STATE=str(state))
                        if end:
                            flags["FP_CUDA_CFL_TRACE"] = str(trace)
                        _,steps,_ = run(args.exe.resolve(), d, tag, case, nx, ny,
                                       end, CLEAN|cfg[tag]|flags)
                        check_dispatch((d/(tag+".log")).read_text(), cfg[tag])
                        data = state.read_bytes()
                        if len(data) != nx*ny*32 or (test == "constant" and data != CONSTANT*nx*ny):
                            raise ValueError(f"{grid}/{tag}: incorrect field")
                        state.unlink()
                        if not end:
                            return data, []
                        if args.one_step and steps != 1:
                            raise ValueError("Expected exactly one SSP-RK3 step")
                        h = history(read_trace(trace),steps,end)
                        trace.unlink()
                        return data,h

                    initial = None if args.strict and args.one_step else solve("R",0.)[0]
                    base,ref_history = solve("R",stop)
                    ref = Reference(base,ref_history,initial,test) if initial is not None else None
                    for tag in ("F","V"):
                        raw,h = solve(tag,stop)
                        if ref is None:
                            if raw != base or h != ref_history:
                                raise ValueError(f"{grid}/{tag}: strict one-step mismatch")
                            count += 1
                            exact += 1
                            continue
                        stats = ref.compare(raw,h,{},contraction_control=not args.strict)
                        if not stats["correctness_pass"]:
                            raise ValueError(f"{grid}/{nx}x{ny}/{test}/{tag}: {stats}")
                        count += 1
                        exact += int(stats["bitwise_state"] and stats["bitwise_trace"])
                        max_abs = max(max_abs,diff(raw,base,nx)["max_abs"])
                        max_dt = max(max_dt,stats["trace_dt_linf"])
            print(grid, "bitwise", exact, "/", count, "max_abs", max_abs, "max_dt", max_dt,flush=True)


if __name__ == "__main__":
    main()
