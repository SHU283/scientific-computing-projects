#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tool=${1:?use ncu, nsys, sanitizer, sass, ptx or registers}
build=${2:-build-engineering}
out=${3:-results/engineering/profile-$tool-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$out")"
mkdir "$out"
exe="$build/final_project"
"$build/gpu_info" > "$out/gpu.json"
export FP_WENO3_TILE=faces FP_WENO3_LAUNCH=${FP_WENO3_LAUNCH:-stream}
export FP_CUDA_CFL_MODE=${FP_CUDA_CFL_MODE:-stride_atomic} FP_CUDA_CFL_ATOMIC=${FP_CUDA_CFL_ATOMIC:-cas}
export FP_WENO_FUSE_RK=${FP_WENO_FUSE_RK:-0} FP_OPT_ENGINE=${FP_OPT_ENGINE:-1} FP_OPT_PRINT=1
unset FP_PHASE_PROFILE FP_OPT_EVENTS FP_CUDA_CFL_PROFILE FP_CUDA_CFL_TRACE FP_CUDA_CFL_STATE
env | grep -E '^FP_(OPT_|CUDA_CFL_|WENO)' | sort > "$out/config.txt"
args=(--method=weno3 --backend=cuda --nx="${NX:-600}" --ny="${NY:-600}"
      --problem="${PROBLEM:-gaussian_advection_2d}" --boundary="${BOUNDARY:-periodic}"
      --final_time="${STOP:-0.001}" --cfl="${CFL:-0.4}" --output=none)
printf '%q ' "$exe" "${args[@]}" >> "$out/config.txt"
case "$tool" in
    nsys)
        nsys --version > "$out/version.txt"
        nsys profile --sample=none --trace=cuda --cuda-graph-trace=node --cpuctxsw=none \
            -o "$out/trace" "$exe" "${args[@]}" > "$out/solver.log" 2>&1
        nsys export --type sqlite -o "$out/trace.sqlite" "$out/trace.nsys-rep"
        python3 experiments/analyze_engineering.py nsys "$out"
        ;;
    ncu)
        ncu --version > "$out/version.txt"
        ncu --query-metrics --query-metrics-mode all > "$out/metrics.txt" 2>&1
        ncu --list-sections > "$out/sections.txt"
        metrics=()
        for candidate in smsp__sass_thread_inst_executed_op_{dadd,dmul,dfma}_pred_on.sum \
            dram__bytes_{read,write}.sum gpu__time_duration.sum \
            l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum \
            l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{ld,st}.sum \
            l1tex__t_sectors_pipe_lsu_mem_{global,local}_op_{ld,st}.sum; do
            if grep -Fwq "$candidate" "$out/metrics.txt"; then metrics+=("$candidate"); fi
        done
        add=()
        if ((${#metrics[@]})); then
            joined=$(IFS=,; echo "${metrics[*]}")
            add=(--metrics "$joined")
        fi
        # Full uses the metrics shipped with the installed chip-specific sections.
        ncu --set full "${add[@]}" --kernel-name "${KERNEL:-regex:spatial|temporal_kernel}" \
            --launch-skip "${SKIP:-0}" --launch-count 1 -o "$out/kernel" \
            "$exe" "${args[@]}" > "$out/solver.log" 2>&1
        test -s "$out/kernel.ncu-rep"
        ncu --import "$out/kernel.ncu-rep" --page raw --csv --print-units base > "$out/raw.csv"
        ncu --import "$out/kernel.ncu-rep" --page details --csv > "$out/sections.csv"
        python3 experiments/analyze_engineering.py roofline "$out"
        ;;
    sanitizer)
        extra=()
        lib=/usr/lib/nvidia-cuda-toolkit/compute-sanitizer
        if [[ -f "$lib/libsanitizer-collection.so" ]]; then extra+=(--injection-path "$lib"); fi
        failed=0
        for mode in memcheck racecheck synccheck initcheck; do
            log="$out/$mode.log"
            if ! compute-sanitizer "${extra[@]}" --target-processes all --error-exitcode 23 \
                  --tool "$mode" "$exe" "${args[@]}" > "$log" 2>&1 ||
                  ! grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$log"; then
                echo "UNVERIFIED or FAILED: $mode. Inspect $log" >&2; failed=1
            fi
        done
        exit "$failed"
        ;;
    sass)
        cuobjdump --dump-resource-usage "$exe" | cu++filt > "$out/resources.txt"
        cuobjdump --dump-sass "$exe" | cu++filt | gzip > "$out/sass.txt.gz"
        python3 experiments/analyze_engineering.py sass "$out"
        ;;
    ptx)
        arch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["compute_capability"].replace(".",""))' "$out/gpu.json")
        flags=()
        grep -q '^FP_STRICT_FP:BOOL=ON' "$build/CMakeCache.txt" && flags+=(--fmad=false)
        grep -q '^FP_NOINLINE:BOOL=ON' "$build/CMakeCache.txt" && flags+=(-DFP_NOINLINE=1)
        grep -q '^FP_LAUNCH_BOUNDS:BOOL=ON' "$build/CMakeCache.txt" && flags+=(-DFP_LAUNCH_BOUNDS=1)
        nvcc -std=c++17 -Iinclude -O3 -lineinfo -arch="compute_$arch" "${flags[@]}" \
            -ptx src/backends/weno3/opt_dispatch.cu -o "$out/dispatch.ptx"
        ;;
    registers)
        arch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["compute_capability"].replace(".",""))' "$out/gpu.json")
        for cap in ${CAPS:-default 48 64 80 96 128 bounds noinline}; do
            bin="$out/build-$cap"
            flags=()
            case "$cap" in
                default) ;;
                bounds) flags+=(-DFP_LAUNCH_BOUNDS=ON);;
                noinline) flags+=(-DFP_NOINLINE=ON);;
                *) flags+=(-DFP_MAX_REGISTERS="$cap");;
            esac
            grep -q '^FP_STRICT_FP:BOOL=ON' "$build/CMakeCache.txt" && flags+=(-DFP_STRICT_FP=ON)
            cmake -B "$bin" -S . -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_PROFILE_CUDA=ON \
                -DCMAKE_CUDA_ARCHITECTURES="$arch" "${flags[@]}" > "$out/$cap.log" 2>&1
            cmake --build "$bin" --target final_project gpu_info -j2 >> "$out/$cap.log" 2>&1
        done
        ;;
    *) echo "Unknown profiler $tool" >&2; exit 2 ;;
esac
