#!/usr/bin/env bash
# Run on the GPU host from any directory. Choose one profiler per invocation.
set -euo pipefail
cd "$(dirname "$0")/.."
tool=${1:?usage: bash experiments/profile_cuda.sh nsys|ncu|ncu-fusion|ncu-tiling [build-dir]}
exe="${2:-build}/final_project"
test -x "$exe"
mkdir -p results/nsight
out=$(mktemp -d "results/nsight/${tool}-XXXXXXXX")
echo "Reports: $PWD/$out"
unset FP_PHASE_PROFILE
args=(--backend=cuda --method=weno3 --problem=gaussian_advection_2d --boundary=periodic
      --cfl=0.4 --output=none)
case "$tool" in
  nsys)
    nsys --version
    args+=(--nx=256 --ny=256 --final_time=0.14)
    for launch in baseline stream graph; do
      name="$out/$launch"
      FP_CUDA_BLOCK_CFL=0 FP_WENO3_LAUNCH="$launch" nsys profile --trace=cuda \
        --sample=none --cpuctxsw=none --cuda-trace-all-apis=true \
        --cuda-graph-trace="${FP_NSYS_GRAPH_TRACE:-graph}" -o "$name" "$exe" "${args[@]}" | tee "$name.log"
      nsys export --type sqlite -o "$name.sqlite" "$name.nsys-rep"
      python3 - "$name.sqlite" "$launch" "$name.log" "${FP_WENO_FUSE_RK:-0}" <<'PY'
import re, sqlite3, sys
from pathlib import Path
db = sqlite3.connect(sys.argv[1])
def count(table):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return 0
kernels = count("CUPTI_ACTIVITY_KIND_KERNEL") + count("CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
print("GPU kernel records:", kernels)
print("GPU graph records:", count("CUPTI_ACTIVITY_KIND_GRAPH_TRACE"))
if not kernels:
    print("Device kernel durations unavailable on this host; inspecting host API calls.", file=sys.stderr)
if not count("CUPTI_ACTIVITY_KIND_RUNTIME"):
    sys.exit("No CUDA runtime events in report.")
if sys.argv[2] == "graph":
    def api_count(prefix):
        return db.execute("""SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE ?""", (prefix + "%",)).fetchone()[0]
    launches = api_count("cudaGraphLaunch")
    instantiations = api_count("cudaGraphInstantiate")
    nodes = api_count("cudaGraphAddKernelNode")
    steps = re.search(r"time steps\s*:\s*(\d+)", Path(sys.argv[3]).read_text())
    print("CUDA graph launches:", launches, "instantiations:", instantiations, "kernel nodes added:", nodes)
    if not steps or launches != int(steps[1]) or instantiations != min(launches, 2):
        sys.exit("Graph trace does not match solver step count and ping-pong reuse.")
    if nodes != instantiations * (3 if sys.argv[4] == "1" else 6):
        sys.exit("Graph trace does not match the number of RK kernels per step.")
PY
    done ;;
  ncu)
    ncu --version
    args+=(--nx=128 --ny=128 --final_time=0.05)
    for block in 0 1; do
      kernel=fp_cuda_max_signal_speed_2d_kernel
      if [[ $block == 1 ]]; then kernel=fp_cuda_block_signal_speed_2d_kernel; fi
      FP_WENO3_LAUNCH=baseline FP_CUDA_BLOCK_CFL="$block" ncu --kernel-name "regex:$kernel" \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum --launch-count 1 \
        -o "$out/cfl-$block" "$exe" "${args[@]}"
      test -s "$out/cfl-$block.ncu-rep"
    done ;;
  ncu-fusion)
    ncu --version
    args+=(--nx=256 --ny=256 --final_time=0.025)
    for fused in 0 1; do
      kernels='fp_cuda_(weno3_rhs_2d_kernel|add_scaled_2d_kernel|rk3_stage2_2d_kernel|rk3_finalize_2d_kernel)'
      count=6
      if [[ $fused == 1 ]]; then
        kernels=fp_cuda_weno_fused_stage_2d_kernel
        count=3
      fi
      FP_WENO_FUSE_RK="$fused" FP_WENO3_TILE=off FP_WENO3_LAUNCH=stream FP_CUDA_BLOCK_CFL=0 \
        ncu --kernel-name "regex:$kernels" --launch-count "$count" \
        --cache-control none --replay-mode application \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread \
        -o "$out/rk-$fused" "$exe" "${args[@]}"
      test -s "$out/rk-$fused.ncu-rep"
    done ;;
  ncu-tiling)
    ncu --version
    args+=(--nx=256 --ny=256 --final_time=0.0125)
    for tile in off state faces; do
      kernel=fp_cuda_weno3_tiled_rhs_kernel
      if [[ $tile == off ]]; then kernel=fp_cuda_weno3_rhs_2d_kernel; fi
      FP_WENO3_TILE="$tile" FP_WENO_FUSE_RK=0 FP_WENO3_LAUNCH=stream FP_CUDA_BLOCK_CFL=0 \
        ncu --kernel-name "regex:$kernel" --launch-count 3 --replay-mode application --cache-control none \
        --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum \
        -o "$out/rhs-$tile" "$exe" "${args[@]}"
      test -s "$out/rhs-$tile.ncu-rep"
    done ;;
  *) echo "Expected nsys, ncu, ncu-fusion or ncu-tiling" >&2; exit 2 ;;
esac
