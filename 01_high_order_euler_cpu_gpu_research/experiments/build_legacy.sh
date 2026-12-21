#!/usr/bin/env bash
# Reconstruct the pre-OPT-01 source set in an isolated build directory.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:-build-eng-b0}
arch=${2:-86}
src="$dir/legacy-src"
mkdir -p "$dir"
mkdir "$src"
tar -xzf results/engineering/baseline/before.tar.gz -C "$src" src include
cp results/opt01/original/CMakeLists.txt "$src"
cp results/opt01/original/solver.cu "$src/src/backends/weno3/"
cp results/opt01/original/{weno_cfl.cu,weno_cfl.cuh,cfl_reduction.cuh} "$src/src/backends/common/"
extra=()
if [[ ${3:-default} == strict ]]; then extra+=(-DCMAKE_CUDA_FLAGS=--fmad=false); fi
cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" "${extra[@]}"
cmake --build "$dir" -j3
