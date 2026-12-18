#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
out=build/m7-recovery-double-double
mkdir -p "$out"
cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

cmake --preset morgoth-cpu-release -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --target lich_grhd_dd_arithmetic lich_grhd_test --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_dd_arithmetic lich_grhd_test --parallel 12

./build/morgoth-cpu-release/lich_grhd_dd_arithmetic > "$out/cpu-arithmetic.txt"
./build/morgoth-cuda-release/lich_grhd_dd_arithmetic > "$out/cuda-arithmetic.txt"
python3 tests/audit_grhd_dd_arithmetic.py "$out/cpu-arithmetic.txt" "$out/cuda-arithmetic.txt" | tee "$out/arithmetic-audit.txt"

./build/morgoth-cpu-release/lich_grhd_test --candidate-study > "$out/cpu-study.txt"
./build/morgoth-cuda-release/lich_grhd_test --candidate-study > "$out/cuda-study.txt"
python3 tests/compare_grhd_recovery_candidates.py "$out/cpu-study.txt" "$out/cuda-study.txt" "$out/cpu-reference-roots.txt" "$out/cuda-reference-roots.txt" | tee "$out/study-audit.txt"

./build/morgoth-cpu-release/lich_grhd_test --candidate-probe "$out/cpu-reference-roots.txt" > "$out/cpu-probe.txt"
./build/morgoth-cuda-release/lich_grhd_test --candidate-probe "$out/cuda-reference-roots.txt" > "$out/cuda-probe.txt"
./build/morgoth-cpu-release/lich_grhd_test --candidate-bench > "$out/cpu-bench.txt"
./build/morgoth-cuda-release/lich_grhd_test --candidate-bench > "$out/cuda-bench.txt"
python3 tests/summarize_grhd_recovery_experiment.py "$out/cpu-study.txt" "$out/cuda-study.txt" "$out/cpu-probe.txt" "$out/cuda-probe.txt" "$out/cpu-bench.txt" "$out/cuda-bench.txt" | tee "$out/probe-bench-audit.txt"

printf 'COMPILER_AND_KOKKOS_METADATA\n'
grep -E '^(CMAKE_CXX_COMPILER:|CMAKE_CXX_FLAGS:|CMAKE_CXX_FLAGS_RELEASE:|Kokkos_DIR:)' build/morgoth-cpu-release/CMakeCache.txt build/morgoth-cuda-release/CMakeCache.txt
"$cpu_cxx" --version | head -n 1
"$cuda_cxx" --version | tail -n 4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
grep -m1 'model name' /proc/cpuinfo
if command -v cuobjdump >/dev/null 2>&1; then
  cuobjdump --dump-resource-usage build/morgoth-cuda-release/lich_grhd_test > "$out/cuda-resources.txt" 2> "$out/cuda-resources-stderr.txt" || true
  grep -Ei -m 20 'grhd_candidate|register|spill|stack|local' "$out/cuda-resources.txt" || true
else
  printf 'GPU_REGISTER_SPILL=NOT_AVAILABLE\n'
fi
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
