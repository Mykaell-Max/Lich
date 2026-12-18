#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
mkdir -p build/m7-recovery-compensated

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

cmake --preset morgoth-cpu-release -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --target lich_grhd_test --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_test --parallel 12

./build/morgoth-cpu-release/lich_grhd_test --candidate-study > build/m7-recovery-compensated/cpu-study.txt
./build/morgoth-cuda-release/lich_grhd_test --candidate-study > build/m7-recovery-compensated/cuda-study.txt
python3 tests/compare_grhd_recovery_candidates.py build/m7-recovery-compensated/cpu-study.txt build/m7-recovery-compensated/cuda-study.txt build/m7-recovery-compensated/reference-roots.txt | tee build/m7-recovery-compensated/report.txt

./build/morgoth-cpu-release/lich_grhd_test --candidate-probe build/m7-recovery-compensated/reference-roots.txt > build/m7-recovery-compensated/cpu-probe.txt
./build/morgoth-cuda-release/lich_grhd_test --candidate-probe build/m7-recovery-compensated/reference-roots.txt > build/m7-recovery-compensated/cuda-probe.txt
./build/morgoth-cpu-release/lich_grhd_test --candidate-bench > build/m7-recovery-compensated/cpu-bench.txt
./build/morgoth-cuda-release/lich_grhd_test --candidate-bench > build/m7-recovery-compensated/cuda-bench.txt
grep '^candidate_storage' build/m7-recovery-compensated/cpu-bench.txt build/m7-recovery-compensated/cuda-bench.txt
python3 tests/summarize_grhd_recovery_experiment.py build/m7-recovery-compensated/cpu-study.txt build/m7-recovery-compensated/cuda-study.txt build/m7-recovery-compensated/cpu-probe.txt build/m7-recovery-compensated/cuda-probe.txt build/m7-recovery-compensated/cpu-bench.txt build/m7-recovery-compensated/cuda-bench.txt | tee -a build/m7-recovery-compensated/report.txt

printf 'COMPILER_AND_KOKKOS_METADATA\n'
grep -E '^(CMAKE_CXX_COMPILER:|CMAKE_CXX_FLAGS_RELEASE:|Kokkos_DIR:)' build/morgoth-cpu-release/CMakeCache.txt build/morgoth-cuda-release/CMakeCache.txt
"$cpu_cxx" --version
"$cuda_cxx" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
grep -m1 'model name' /proc/cpuinfo
printf 'REPORT_SHA256\n'
sha256sum build/m7-recovery-compensated/report.txt build/m7-recovery-compensated/*-study.txt build/m7-recovery-compensated/*-probe.txt build/m7-recovery-compensated/*-bench.txt
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
