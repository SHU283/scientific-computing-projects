#!/usr/bin/env bash
# Reproduce the local OPT-01 performance runs sequentially (no competing jobs).
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/opt01
mkdir -p "$out"
python3 experiments/cfl_opt01.py check --output "$out/correctness_long" \
  --sizes 33x31 --final-time 0.02 > "$out/correctness_long.log" 2>&1
for n in 1023 65536 360000 1048576 4194304; do
  ./build-opt01/cfl_reduction_test --bench "$n" 10 > "$out/sweep_$n.csv" 2> "$out/sweep_$n.log"
done
python3 experiments/summarize_cfl_sweep.py "$out"/sweep_[0-9]*.csv > "$out/sweep_summary.csv"
python3 experiments/cfl_opt01.py bench --output "$out/runtime" \
  --sizes 256x256 600x600 1024x1024 --final-time 0.0005 --warmup 2 --repeats 10 \
  > "$out/runtime.log" 2>&1
python3 experiments/cfl_opt01.py bench --output "$out/events" \
  --sizes 256x256 600x600 1024x1024 --final-time 0.0005 --warmup 2 --repeats 10 --profile \
  > "$out/events.log" 2>&1
if ! bash experiments/profile_cfl_opt01.sh sanitizer; then
  echo "Sanitizer unavailable or reported errors; inspect $out/profilers/*check.log"
fi
bash experiments/profile_cfl_opt01.sh nsys > "$out/nsys.log" 2>&1
python3 experiments/inspect_cfl_nsys.py "$out"/profilers/*.sqlite \
  > "$out/nsys_api.csv" 2> "$out/nsys_gpu_records.log"
# Keep permissions errors as evidence; do not prevent delivery of other results.
bash experiments/profile_cfl_opt01.sh ncu || echo "Nsight Compute unavailable; inspect $out/profilers/ncu.log"
