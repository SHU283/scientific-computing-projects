#!/usr/bin/env bash
# Run from the report2 root. Reuse the A11 winners and their exact reference traces.
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
prev=${1:-results/stepwise/a100-A11-2GgBadwO/layout}
out=${2:-stage-review}
mode=${3:---stage-fusion}
case "$mode" in
  --stage-fusion|--step-io) ;;
  *) echo "Expected --stage-fusion or --step-io" >&2; exit 2 ;;
esac
if [[ -e "$out" ]]; then
  echo "Use a fresh output directory: $out exists." >&2
  exit 2
fi
for cmd in cmake nvcc python3 nvidia-smi ncu nsys compute-sanitizer; do
  command -v "$cmd" >/dev/null || { echo "Missing: $cmd" >&2; exit 2; }
done
for strict in OFF ON; do
  dir="${out}-build-$strict"
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON \
    -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=padding \
    -DFP_PROFILE_CUDA=OFF -DFP_STRICT_FP="$strict" -DFP_A11_REVIEW=ON
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
python3 -Bu experiments/run_a11_review.py "$mode" --previous "$prev" \
  --build "${out}-build-OFF" --strict "${out}-build-ON" --out "$out" \
  init tail sanitize validate screen repeat
python3 -B experiments/check_local_balance.py "$out"
python3 -Bu experiments/profile_a11_review.py --exe "${out}-build-OFF/final_project" \
  --out "$out" --plan "$out/plan.json"
python3 -B experiments/a11_local_traffic.py "$out" --export
python3 -B experiments/profile_a11_review.py --out "$out" --plan "$out/plan.json" --audit-only
python3 -B experiments/stage_copy_gaps.py "$out" > "$out/transfer_breakdown.txt"
