#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s\n' "$revision"
mkdir -p build/m7-eos-study

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

cmake --preset morgoth-cpu-release \
  -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --target lich_grhd_test --parallel 12
./build/morgoth-cpu-release/lich_grhd_test --stress-diagnostics \
  > build/m7-eos-study/cpu.txt

cmake --preset morgoth-cuda-release \
  -DCMAKE_CXX_COMPILER="$cuda_cxx" -DCMAKE_PREFIX_PATH="$cuda_prefix" \
  -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_test --parallel 12
./build/morgoth-cuda-release/lich_grhd_test --stress-diagnostics \
  > build/m7-eos-study/cuda.txt

python3 tests/diagnose_grhd_eos.py \
  build/m7-eos-study/cpu.txt build/m7-eos-study/cuda.txt \
  | tee build/m7-eos-study/report.txt
sha256sum build/m7-eos-study/cpu.txt build/m7-eos-study/cuda.txt \
  build/m7-eos-study/report.txt
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
