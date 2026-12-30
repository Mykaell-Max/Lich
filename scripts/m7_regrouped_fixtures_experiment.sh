#!/usr/bin/env bash
# Diagnostic only: D056 residual variants on the 358 frozen fixtures.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
inputs="$PWD/build/m7-cross-backend"
roots="$PWD/build/m7-mpfr-root"
out="$PWD/build/m7-regrouped-fixtures"
test -f "$mpfr/include/mpfr.h"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461 "$inputs/cpu-inputs.txt" \
  f56ba1144e2239e99c460e884508b3f2628b7df918b9446b471a06ea087976b7 "$inputs/cuda-inputs.txt" \
  79b506552ebb4ad3e82158f123f1b4790743f4057eb27e381eee547ee361989a "$roots/cpu-root-brackets.csv" \
  c2e0bce846773046ce7df8a3d9b676695d0b303525c57ecd3226460ed5d6eac5 "$roots/cuda-root-brackets.csv" \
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
cmake --build --preset morgoth-cpu-release --parallel 12 \
  --target lich_grhd_heldout lich_grhd_joint_fp64
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --parallel 12 \
  --target lich_grhd_heldout lich_grhd_joint_fp64
cpu=./build/morgoth-cpu-release
cuda=./build/morgoth-cuda-release

for source in cpu cuda; do
  states="$inputs/$source-inputs.txt"
  "$cpu/lich_grhd_heldout" ablate "$states" "$out/$source-openmp.txt"
  "$cuda/lich_grhd_heldout" ablate "$states" "$out/$source-cuda.txt"
  cat "$out/$source-openmp.txt" "$out/$source-cuda.txt" > "$out/$source-candidates.txt"
  "$cpu/lich_grhd_joint_fp64" trace "$states" "$out/$source-candidates.txt" \
    "$out/$source-trace-openmp.txt"
  "$cuda/lich_grhd_joint_fp64" trace "$states" "$out/$source-candidates.txt" \
    "$out/$source-trace-cuda.txt"
  "$out/joint_feasibility" forms "$source" "$states" "$roots/$source-root-brackets.csv" \
    "$out/$source-trace-openmp.txt" "$out/$source-trace-cuda.txt" \
    "$out/$source-forms.csv" | tee "$out/$source-summary.txt"
done

printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
