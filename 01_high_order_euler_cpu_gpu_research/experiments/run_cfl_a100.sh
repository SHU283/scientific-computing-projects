#!/usr/bin/env bash
# Run in a fresh checkout on a single A100. Keep profiler replays
# outside the five uninstrumented and five event-instrumented solver runs.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/opt01_a100}
side=${2:-600}
sizes=(600x600 256x256 1024x1024)
checks=(33x31 600x600)
counts=(1023 65536 360000 1048576 4194304)
if [[ $# -ge 2 ]]; then
  if [[ ! $side =~ ^[1-9][0-9]{0,4}$ ]] || (( side > 46340 )); then
    echo "Expected a positive square-grid side up to 46340" >&2
    exit 2
  fi
  sizes=("${side}x${side}")
  checks=("${sizes[@]}")
  counts=("$((side * side))")
fi
build=build-a100
mkdir -p "$out"
if [[ -e "$out/device.log" ]]; then
  echo "Use a fresh output directory to avoid mixing runs" >&2
  exit 2
fi
unset FP_CUDA_CFL_MODE FP_CUDA_CFL_THREADS FP_CUDA_CFL_BLOCKS FP_CUDA_BLOCK_CFL
unset FP_PHASE_PROFILE FP_CUDA_CFL_PROFILE FP_CUDA_CFL_TRACE FP_CUDA_CFL_STATE
unset PYTHONOPTIMIZE
export FP_WENO3_TILE=faces FP_WENO_FUSE_RK=0 FP_WENO3_LAUNCH=stream
export PYTHONUNBUFFERED=1
{
  date -u
  nvidia-smi
  nvcc --version
  cmake --version
  python3 --version
  for tool in ncu nsys; do
    "$tool" --version || echo "$tool unavailable"
  done
} 2>&1 | tee "$out/environment.log"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON \
  -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 2>&1 | tee "$out/configure.log"
cmake --build "$build" -j4 --target final_project cfl_reduction_test 2>&1 | tee "$out/build.log"
testbin=$build/cfl_reduction_test
"$testbin" --config "$((side * side))" 2>&1 | tee "$out/device.log"
grep -q 'device=.*A100' "$out/device.log" || { echo "Expected A100" >&2; exit 1; }
"$testbin" 2>&1 | tee "$out/reduction_checks.log"
python3 experiments/cfl_opt01.py check --build-dir "$build" --output "$out/check" \
  --sizes "${checks[@]}" --final-time 0.0005
for n in "${counts[@]}"; do
  echo "CFL sweep N=$n"
  "$testbin" --bench "$n" 5 > "$out/sweep_$n.csv" 2> "$out/sweep_$n.log"
done
python3 experiments/summarize_cfl_sweep.py "$out"/sweep_[0-9]*.csv > "$out/sweep_summary.csv"
base=(bench --build-dir "$build" --sizes "${sizes[@]}"
      --final-time 0.0125 --warmup 2 --repeats 5 --threads 256)
python3 experiments/cfl_opt01.py "${base[@]}" --output "$out/runtime"
python3 experiments/cfl_opt01.py "${base[@]}" --output "$out/events" --profile
python3 experiments/compare_cfl_times.py "$out"

prof=$out/profilers
mkdir -p "$prof"
args=(--backend=cuda --method=weno3 --problem=gaussian_advection_2d
      --nx="$side" --ny="$side" --boundary=periodic --cfl=0.4 --output=none --final_time=0.0125)
modes=(atomic cub_atomic shuffle_atomic shuffle_two_stage stride_two_stage stride_atomic cub_two_stage)
export FP_CUDA_CFL_THREADS=256
if command -v nsys >/dev/null; then
  for mode in "${modes[@]}"; do
    echo "nsys $mode"
    if FP_CUDA_CFL_MODE="$mode" nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        -o "$prof/$mode" "$build/final_project" "${args[@]}" > "$prof/nsys_$mode.log" 2>&1; then
      nsys export --type sqlite -o "$prof/$mode.sqlite" "$prof/$mode.nsys-rep" \
        >> "$prof/nsys_$mode.log" 2>&1 || echo "nsys export failed for $mode"
    else
      echo "nsys failed for $mode"
    fi
  done
  if compgen -G "$prof/*.sqlite" >/dev/null; then
    python3 experiments/inspect_cfl_nsys.py "$prof"/*.sqlite > "$out/nsys_api.csv" \
      2> "$out/nsys_gpu_records.log" || echo "Check Nsight Systems records"
  fi
fi
if command -v ncu >/dev/null; then
  for mode in "${modes[@]}"; do
    echo "ncu $mode"
    case "$mode" in
      atomic) kernel=fp_cuda_max_signal_speed_2d_kernel ;;
      cub_atomic) kernel=fp_cuda_block_signal_speed_2d_kernel ;;
      *) kernel='cfl_stage[12]' ;;
    esac
    count=1
    if [[ $mode == *_two_stage ]]; then count=2; fi
    # Skip the first two CFL steps. Only matching launches count towards skip.
    if FP_CUDA_CFL_MODE="$mode" ncu --set full --kernel-name "regex:$kernel" \
        --launch-skip "$((2 * count))" --launch-count "$count" --clock-control none \
        --cache-control none -o "$prof/$mode" "$build/final_project" "${args[@]}" \
        > "$prof/ncu_$mode.log" 2>&1 && [[ -s "$prof/$mode.ncu-rep" ]]; then
      ncu --import "$prof/$mode.ncu-rep" --page raw --csv > "$prof/ncu_$mode.csv" \
        2>> "$prof/ncu_$mode.log" || echo "ncu export failed for $mode"
    else
      echo "ncu failed for $mode"
      if grep -q ERR_NVGPUCTRPERM "$prof/ncu_$mode.log"; then
        echo "Performance counters unavailable on this device"
        break
      fi
    fi
  done
fi
nvidia-smi > "$out/device_end.log"
echo "Finished timing and profiler attempts. See $out and $prof for diagnostic logs."
