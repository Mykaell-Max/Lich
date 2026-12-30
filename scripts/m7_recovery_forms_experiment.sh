#!/usr/bin/env bash
# Diagnostic only: FP64 recovery forms on stored-inverse and covariant metrics.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
inputs="$PWD/build/m7-cross-backend"
roots="$PWD/build/m7-mpfr-root"
prior="$PWD/build/m7-joint-feasibility"
out="$PWD/build/m7-recovery-forms"
test -f "$mpfr/include/mpfr.h"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461 "$inputs/cpu-inputs.txt" \
  f56ba1144e2239e99c460e884508b3f2628b7df918b9446b471a06ea087976b7 "$inputs/cuda-inputs.txt" \
  79b506552ebb4ad3e82158f123f1b4790743f4057eb27e381eee547ee361989a "$roots/cpu-root-brackets.csv" \
  c2e0bce846773046ce7df8a3d9b676695d0b303525c57ecd3226460ed5d6eac5 "$roots/cuda-root-brackets.csv" \
  7a6fb7a0ac13416cac1f2579b04c1fd6d524d23eca761187725fa398e39ba722 "$prior/cpu-candidates.txt" \
  d95a962a13b0afe81187a3d01911e8c4325b80dc834d59805bd3caddb7704c69 "$prior/cuda-candidates.txt" \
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
cmake --build --preset morgoth-cpu-release --target lich_grhd_joint_fp64 --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_joint_fp64 --parallel 12
cpu_tool=./build/morgoth-cpu-release/lich_grhd_joint_fp64
cuda_tool=./build/morgoth-cuda-release/lich_grhd_joint_fp64

for source in cpu cuda; do
  states="$inputs/$source-inputs.txt"
  "$cpu_tool" forms "$states" "$out/$source-forms-openmp.txt"
  "$cuda_tool" forms "$states" "$out/$source-forms-cuda.txt"
  cat "$prior/$source-candidates.txt" "$out/$source-forms-openmp.txt" \
    "$out/$source-forms-cuda.txt" > "$out/$source-candidates.txt"
  "$cpu_tool" trace "$states" "$out/$source-candidates.txt" "$out/$source-trace-openmp.txt"
  "$cuda_tool" trace "$states" "$out/$source-candidates.txt" "$out/$source-trace-cuda.txt"
  "$out/joint_feasibility" forms "$source" "$states" "$roots/$source-root-brackets.csv" \
    "$out/$source-trace-openmp.txt" "$out/$source-trace-cuda.txt" \
    "$out/$source-forms.csv" | tee "$out/$source-summary.txt"
done

printf 'COMPILER_METADATA\n'
g++ -dumpfullversion
"$cuda_cxx" --version | tail -n 2
grep -E '^(CMAKE_CXX_FLAGS:|CMAKE_CXX_FLAGS_RELEASE:)' \
  build/morgoth-cpu-release/CMakeCache.txt build/morgoth-cuda-release/CMakeCache.txt
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
