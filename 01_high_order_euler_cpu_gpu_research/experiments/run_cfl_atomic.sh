#!/usr/bin/env bash
# From the project root, with nvcc, CMake and Compute Sanitizer on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/opt01_a100/atomic_retest}
mkdir -p "$(dirname "$out")"
mkdir "$out"  # Never overwrite archived samples.
nvidia-smi > "$out/environment.log"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 > "$out/config.log" 2>&1
cmake --build build --parallel 6 > "$out/build.log" 2>&1
./build/cfl_reduction_test > "$out/test.log" 2>&1
cuobjdump --dump-resource-usage build/final_project | cu++filt > "$out/resources.txt"
for n in 65536 360000 1048576; do
 ./build/cfl_reduction_test --bench-all "$n" 5 > "$out/sweep_$n.csv" 2> "$out/sweep_$n.log"
done
python3 experiments/summarize_cfl_sweep.py "$out"/sweep_[0-9]*.csv > "$out/sweep_summary.csv"
python3 experiments/cfl_config_checks.py build/cfl_reduction_test > "$out/config_checks.log" 2>&1
python3 -u experiments/cfl_atomic_matrix.py --output "$out"
cuobjdump -sass build/cfl_reduction_test | cu++filt > "$out/cfl_sass.txt"
python3 experiments/check_cfl_sass.py "$out" > "$out/sass_check.txt"
for test in memcheck racecheck synccheck; do
    compute-sanitizer --tool "$test" --error-exitcode 23 build/cfl_reduction_test --quick > "$out/$test.log" 2>&1
    tail -2 "$out/$test.log"
done
