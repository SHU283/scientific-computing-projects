"""Small periodic tail comparison on the local CUDA device; no performance claims."""
import argparse
from pathlib import Path
import tempfile

from run_a11_review import CLEAN, PREFIX, STOP, design, check_dispatch, run, read_trace, history, CASES


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--exe", type=Path, required=True)
    args.add_argument("--previous", type=Path, required=True)
    p = args.parse_args()
    with tempfile.TemporaryDirectory() as path:
        d = Path(path)
        for g, group in design(p.previous)["plans"].items():
            for tag in ("B", "R1C1"):
                states = []
                for z in (0, 1):
                    env = CLEAN | group[tag] | {PREFIX+"ZERO_TAU": str(z), "FP_CUDA_TIMING":"1",
                        "FP_OPT_PRINT":"1", "FP_CUDA_CFL_STATE":str(d/"raw"), "FP_CUDA_CFL_TRACE":str(d/"tr")}
                    _, n, _ = run(p.exe.resolve(), d, tag, CASES[0], 33, 31, STOP, env)
                    check_dispatch((d/(tag+".log")).read_text(), env)
                    raw = (d/"raw").read_bytes()
                    if len(raw) != 33*31*32:
                        raise ValueError("Incorrect field size")
                    states.append((raw, history(read_trace(d/"tr"), n, STOP)))
                    (d/"raw").unlink()
                    (d/"tr").unlink()
                if states[0][1] != states[1][1]:
                    raise ValueError(f"{g}/{tag} changed the CFL trace")
                print(g, tag, "trace exact; bitwise state", states[0][0] == states[1][0])


if __name__ == "__main__":
    main()
