"""Check bitwise preservation of a uniform field on awkward partial blocks."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from eng_check import CONSTANT
from run_a11_review import CASES, CLEAN, PREFIX, check_dispatch, design, run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        d = Path(work)
        for grid, arms in design(args.previous)["plans"].items():
            for policy in range(1,8):
                unrestricted = grid == "256x256" and policy in (5,6)
                cfg = arms["B" if unrestricted else "R1C1"] | {
                    PREFIX+"LOCAL":str(policy), PREFIX+"ZERO_TAU":"1"}
                if (grid == "1024x1024" and policy == 1) or policy == 7:
                    cfg[PREFIX+"CARVEOUT"]="100"
                for nx,ny in ((9,7), (17,33)):
                    name = f"{grid}-{policy}-{nx}-{ny}"
                    state = d/(name+".bin")
                    env = CLEAN | cfg | dict(FP_OPT_CONSTANT="1", FP_CUDA_TIMING="1",
                                             FP_OPT_PRINT="1", FP_CUDA_CFL_STATE=str(state))
                    _,steps,_ = run(args.exe.resolve(), d, name, CASES[0], nx, ny, .0125, env)
                    check_dispatch((d/(name+".log")).read_text(), cfg)
                    if steps <= 0 or state.read_bytes() != CONSTANT*nx*ny:
                        raise ValueError("Constant-state preservation failed: "+name)
            print(grid, "seven policies x two grids: bitwise constant")


if __name__ == "__main__":
    main()
