#!/usr/bin/env bash
# Diagnostic only: ablate the production pressure recovery, then run CTest.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
original="$PWD/build/m7-cross-backend/cpu-inputs.txt"
known="$PWD/build/m7-heldout/states.txt"
out="$PWD/build/m7-recovery-cause"
test -f "$mpfr/include/mpfr.h"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461 "$original" \
  1c97dee5f06380b773a9b820db5303035ba93d73c86806f0abb2d08e11990243 "$known" \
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

# Full builds: CTest below needs every registered test executable.
cmake --preset morgoth-cpu-release -DCMAKE_CXX_COMPILER="$cpu_cxx" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --parallel 12
cpu_tool=./build/morgoth-cpu-release/lich_grhd_heldout
cuda_tool=./build/morgoth-cuda-release/lich_grhd_heldout

cp "$known" "$out/known-states.txt"
"$cpu_tool" sample-fresh "$out/fresh-states.txt"
for sample in known fresh; do
  "$cpu_tool" ablate "$out/$sample-states.txt" "$out/$sample-openmp.txt"
  "$cuda_tool" ablate "$out/$sample-states.txt" "$out/$sample-cuda.txt"
  "$out/joint_feasibility" cause "$sample" "$out/$sample-states.txt" \
    "$out/$sample-openmp.txt" "$out/$sample-cuda.txt" "$out/$sample-cause.csv" \
    | tee "$out/$sample-summary.txt"
done

"$cpu_tool" bench-ablation "$original" | tee "$out/bench-openmp.txt"
"$cuda_tool" bench-ablation "$original" | tee "$out/bench-cuda.txt"

# Report both suites even if one fails; no gate is changed or hidden.
cpu_ctest=0
ctest --preset morgoth-cpu-release --output-on-failure \
  | tee "$out/cpu-ctest.txt" || cpu_ctest=$?
cuda_ctest=0
ctest --preset morgoth-cuda-release --output-on-failure \
  | tee "$out/cuda-ctest.txt" || cuda_ctest=$?
printf 'CTEST_EXIT cpu=%s cuda=%s\n' "$cpu_ctest" "$cuda_ctest"

printf 'COMPILER_METADATA\n'
g++ -dumpfullversion
"$cuda_cxx" --version | tail -n 2
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
