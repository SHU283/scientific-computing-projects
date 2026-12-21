#!/usr/bin/env bash
# Optional diagnostics. Run after all timed experiments on the same build.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/opt01_a100/atomic_retest}/profilers
mkdir "$out"
unset FP_CUDA_CFL_BLOCKS FP_CUDA_CFL_PROFILE FP_CUDA_CFL_TRACE FP_CUDA_CFL_STATE FP_PHASE_PROFILE
export FP_CUDA_CFL_THREADS=256 FP_WENO3_TILE=faces FP_WENO_FUSE_RK=0 FP_WENO3_LAUNCH=stream
args=(--backend=cuda --method=weno3 --problem=gaussian_advection_2d --boundary=periodic
      --nx=600 --ny=600 --cfl=0.4 --final_time=0.0005 --output=none)
for mode in atomic stride_atomic stride_thread_atomic stride_warp_atomic; do
    for op in cas max; do
        export FP_CUDA_CFL_MODE=$mode FP_CUDA_CFL_ATOMIC=$op
        name="$out/${mode}_$op"
        ncu --clock-control none --cache-control none --kernel-name 'regex:cfl_stage1|fp_cuda_max_signal_speed_2d_kernel' \
            --launch-skip 2 --launch-count 1 --metrics l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum \
            --csv --page raw build/final_project "${args[@]}" > "$name.ncu.csv" 2> "$name.ncu.log"
        echo "NCU $name"
        if [[ $mode == stride_thread_atomic || $mode == stride_warp_atomic ]]; then
            nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "$name" \
                build/final_project "${args[@]}" > "$name.nsys.log" 2>&1
            nsys stats --report cuda_gpu_kern_sum --format csv "$name.nsys-rep" \
                > "$name.nsys.csv" 2>> "$name.nsys.log"
            echo "NSYS $name"
        fi
    done
done
