#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tool=${1:?usage: profile_cfl_opt01.sh nsys|ncu|sanitizer [build-dir] [output-dir]}
build=${2:-build-opt01}
out=${3:-results/opt01/profilers}
mkdir -p "$out"
unset FP_PHASE_PROFILE FP_CUDA_CFL_PROFILE FP_CUDA_CFL_TRACE FP_CUDA_CFL_STATE FP_CUDA_CFL_BLOCKS
export FP_WENO3_TILE=faces FP_WENO_FUSE_RK=0 FP_WENO3_LAUNCH=stream
export FP_CUDA_CFL_THREADS=256
args=(--backend=cuda --method=weno3 --problem=gaussian_advection_2d --boundary=periodic
      --cfl=0.4 --output=none --nx=600 --ny=600 --final_time=0.0005)
case "$tool" in
  sanitizer)
    injection=()
    # Debian's CUDA package stores injection libraries away from /usr/bin.
    library_dir=${FP_CUDA_SANITIZER_INJECTION:-/usr/lib/nvidia-cuda-toolkit/compute-sanitizer}
    if [[ -f "$library_dir/libsanitizer-collection.so" ]]; then
      injection=(--injection-path "$library_dir")
    fi
    status=0
    for check in memcheck racecheck synccheck; do
      if ! compute-sanitizer "${injection[@]}" --target-processes all --tool "$check" \
          --error-exitcode 23 "$build/cfl_reduction_test" --quick > "$out/$check.log" 2>&1; then
        status=1
      fi
    done
    exit "$status" ;;
  nsys)
    for mode in atomic cub_atomic shuffle_atomic shuffle_two_stage stride_two_stage stride_atomic cub_two_stage; do
      FP_CUDA_CFL_MODE="$mode" nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        --force-overwrite=true -o "$out/$mode" "$build/final_project" "${args[@]}" \
        > "$out/nsys_$mode.log" 2>&1
      nsys export --type sqlite --force-overwrite=true -o "$out/$mode.sqlite" "$out/$mode.nsys-rep"
    done ;;
  ncu)
    # Full sections include atomic traffic, memory, stalls, occupancy and spills.
    # Failure (e.g. ERR_NVGPUCTRPERM) is retained, never replaced with estimates.
    FP_CUDA_CFL_MODE=stride_two_stage ncu --set full --kernel-name 'regex:cfl_stage[12]' \
      --launch-count 2 --force-overwrite -o "$out/cfl" "$build/final_project" "${args[@]}" \
      > "$out/ncu.log" 2>&1 ;;
  *) echo "Expected nsys, ncu or sanitizer" >&2; exit 2 ;;
esac
