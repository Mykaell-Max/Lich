#!/usr/bin/env bash
# Diagnostic only: held-out validation of rounding predictors and kernel timing.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
original="$PWD/build/m7-cross-backend/cpu-inputs.txt"
out="$PWD/build/m7-heldout"
test -f "$mpfr/include/mpfr.h"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461 "$original" \
  | sha256sum --check
mkdir -p "$out"

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

g++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
  -I"$mpfr/include" tests/diagnose_grhd_joint_feasibility.cpp \
  "$mpfr/lib/libmpfr.so" -Wl,-rpath,"$mpfr/lib" -lgmpxx -lgmp \
  -o "$out/joint_feasibility"
"$out/joint_feasibility" self-test

cmake --preset morgoth-cpu-release -DCMAKE_CXX_COMPILER="$cpu_cxx" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --target lich_grhd_heldout --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_heldout --parallel 12
cpu_tool=./build/morgoth-cpu-release/lich_grhd_heldout
cuda_tool=./build/morgoth-cuda-release/lich_grhd_heldout

# Predictions are written and hashed before any recovery method runs.
"$cpu_tool" sample "$out/states.txt"
"$out/joint_feasibility" predict "$out/states.txt" "$out/predictions.txt"
printf 'PREDICTION_SHA256\n'
sha256sum "$out/states.txt" "$out/predictions.txt" | tee "$out/predictions.sha256"

"$cpu_tool" recover "$out/states.txt" "$out/recovered-openmp.txt"
"$cuda_tool" recover "$out/states.txt" "$out/recovered-cuda.txt"
sha256sum --check "$out/predictions.sha256"
"$out/joint_feasibility" validate "$out/states.txt" "$out/predictions.txt" \
  "$out/recovered-openmp.txt" "$out/recovered-cuda.txt" "$out/validation.csv" \
  | tee "$out/summary.txt"

printf 'TIMING_METADATA omp_threads=%s\n' "$OMP_NUM_THREADS"
LC_ALL=C lscpu | grep 'Model name' || true
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$cpu_tool" bench "$original" | tee "$out/bench-openmp.txt"
"$cuda_tool" bench "$original" | tee "$out/bench-cuda.txt"

printf 'COMPILER_METADATA\n'
g++ -dumpfullversion
"$cuda_cxx" --version | tail -n 2
grep -E '^(CMAKE_CXX_FLAGS:|CMAKE_CXX_FLAGS_RELEASE:)' \
  build/morgoth-cpu-release/CMakeCache.txt build/morgoth-cuda-release/CMakeCache.txt
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
