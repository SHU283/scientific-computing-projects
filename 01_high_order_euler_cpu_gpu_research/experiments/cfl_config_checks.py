#!/usr/bin/env python3
"""Check OPT-01 environment parsing, precedence and small-grid capping."""
import os
from pathlib import Path
import subprocess
import sys
exe = Path(sys.argv[1]).resolve()
base = {k:v for k,v in os.environ.items() if not k.startswith("FP_")}
cases = [
    ({}, 360000, "atomic 256 1407"),
    ({"FP_CUDA_BLOCK_CFL":"1"}, 360000, "cub_atomic 256 1407"),
    ({"FP_CUDA_BLOCK_CFL":"bad", "FP_CUDA_CFL_MODE":"shuffle_atomic"}, 360000, "shuffle_atomic 256 1407"),
    ({"FP_CUDA_CFL_MODE":"stride_two_stage", "FP_CUDA_CFL_BLOCKS":"128"}, 7, "stride_two_stage 256 1"),
    ({"FP_CUDA_CFL_MODE":"stride_atomic", "FP_CUDA_CFL_THREADS":"512", "FP_CUDA_CFL_BLOCKS":"128"}, 360000, "stride_atomic 512 128"),
    ({"FP_CUDA_CFL_MODE":"stride_thread_atomic", "FP_CUDA_CFL_ATOMIC":"max", "FP_CUDA_CFL_BLOCKS":"2"}, 1023, "stride_thread_atomic 256 2"),
    ({"FP_CUDA_CFL_MODE":"stride_warp_atomic", "FP_CUDA_CFL_ATOMIC":"cas", "FP_CUDA_CFL_BLOCKS":"8"}, 31, "stride_warp_atomic 256 1"),
]
for setting in ({"FP_CUDA_BLOCK_CFL":"2"}, {"FP_CUDA_CFL_MODE":"typo"},
                {"FP_CUDA_CFL_ATOMIC":"typo"},
                {"FP_CUDA_CFL_MODE":"cub_two_stage", "FP_CUDA_CFL_ATOMIC":"max"},
                {"FP_CUDA_CFL_THREADS":"32"}, {"FP_CUDA_CFL_THREADS":"256x"},
                {"FP_CUDA_CFL_BLOCKS":"128"},
                {"FP_CUDA_CFL_MODE":"stride_atomic", "FP_CUDA_CFL_BLOCKS":"0"},
                {"FP_CUDA_CFL_MODE":"stride_atomic", "FP_CUDA_CFL_BLOCKS":"-1"},
                {"FP_CUDA_CFL_MODE":"stride_atomic", "FP_CUDA_CFL_BLOCKS":"2147483648"}):
    cases.append((setting, 360000, None))
for settings, count, expected in cases:
    p = subprocess.run([str(exe), "--config", str(count)], env=base | settings,
                       capture_output=True, text=True)
    if expected is None:
        assert p.returncode != 0, (settings, p.stdout)
    else:
        assert p.returncode == 0 and p.stdout.strip() == expected, (settings, p.stdout, p.stderr)
    print("PASS", settings, expected)
print("PASS", len(cases), "configuration checks")
