#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

source_dir=build/m7-recovery-adaptive
out=build/m7-cross-backend
mkdir -p "$out"
printf '%s\n' \
  'bc706158e2f7e926ff578a201ed711ebb2ecb55bc51ae79a56eb1c6b4fe972cf  build/m7-recovery-adaptive/cpu-study.txt' \
  '9b3bd4c785396a8f1ce6064df1c5b3b85c2b5510e2c4f7765aec5f8b87c6a949  build/m7-recovery-adaptive/cuda-study.txt' \
  | sha256sum --check

python3 tests/compare_grhd_cross_inputs.py export \
  "$source_dir/cpu-study.txt" "$out/cpu-inputs.txt"
python3 tests/compare_grhd_cross_inputs.py export \
  "$source_dir/cuda-study.txt" "$out/cuda-inputs.txt"
sha256sum "$out/cpu-inputs.txt" "$out/cuda-inputs.txt"

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8
cmake --preset morgoth-cpu-release -DCMAKE_CXX_COMPILER="$cpu_cxx" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --target lich_grhd_test --parallel 12
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --target lich_grhd_test --parallel 12

./build/morgoth-cpu-release/lich_grhd_test \
  --adaptive-cross "$out/cpu-inputs.txt" cpu > "$out/cpu-on-cpu.txt"
./build/morgoth-cuda-release/lich_grhd_test \
  --adaptive-cross "$out/cpu-inputs.txt" cpu > "$out/cpu-on-cuda.txt"
./build/morgoth-cpu-release/lich_grhd_test \
  --adaptive-cross "$out/cuda-inputs.txt" cuda > "$out/cuda-on-cpu.txt"
./build/morgoth-cuda-release/lich_grhd_test \
  --adaptive-cross "$out/cuda-inputs.txt" cuda > "$out/cuda-on-cuda.txt"

python3 tests/compare_grhd_cross_inputs.py compare \
  "$source_dir/cpu-study.txt" "$source_dir/cuda-study.txt" \
  "$out/cpu-on-cpu.txt" "$out/cpu-on-cuda.txt" \
  "$out/cuda-on-cpu.txt" "$out/cuda-on-cuda.txt" \
  | tee "$out/report.txt"
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES STAGE_A=BLOCKED\n' "$revision"
