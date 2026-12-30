#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

source_dir=build/m7-recovery-adaptive
out=build/m7-adversarial-eos
mkdir -p "$out"
test -s "$source_dir/cpu-study.txt"
test -s "$source_dir/cuda-study.txt"
test -s "$source_dir/cpu-roots.txt"
test -s "$source_dir/cuda-roots.txt"
printf '%s\n' \
  'bc706158e2f7e926ff578a201ed711ebb2ecb55bc51ae79a56eb1c6b4fe972cf  build/m7-recovery-adaptive/cpu-study.txt' \
  '9b3bd4c785396a8f1ce6064df1c5b3b85c2b5510e2c4f7765aec5f8b87c6a949  build/m7-recovery-adaptive/cuda-study.txt' \
  'f134a4521faf855ec1f90039f0c020c6a324df81b2dc24996345e0a86f242dea  build/m7-recovery-adaptive/cpu-roots.txt' \
  '58fec706d4bae7b3c0520b652ee184cf3b30b395eb13e35b93e96c7a03209323  build/m7-recovery-adaptive/cuda-roots.txt' \
  | sha256sum --check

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
  --adaptive-fixed "$source_dir/cpu-roots.txt" > "$out/cpu-fixed.txt"
./build/morgoth-cuda-release/lich_grhd_test \
  --adaptive-fixed "$source_dir/cuda-roots.txt" > "$out/cuda-fixed.txt"
python3 tests/diagnose_grhd_adversarial.py \
  "$source_dir/cpu-study.txt" "$source_dir/cuda-study.txt" \
  "$out/cpu-fixed.txt" "$out/cuda-fixed.txt" \
  "$out/cpu-details.csv" "$out/cuda-details.csv" \
  | tee "$out/report.txt"

printf 'COMPILER_AND_KOKKOS_METADATA\n'
grep -E '^(CMAKE_CXX_COMPILER:|CMAKE_CXX_FLAGS:|CMAKE_CXX_FLAGS_RELEASE:|Kokkos_DIR:)' \
  build/morgoth-cpu-release/CMakeCache.txt \
  build/morgoth-cuda-release/CMakeCache.txt
"$cpu_cxx" --version | head -n 1
"$cuda_cxx" --version | tail -n 4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES STAGE_A=BLOCKED\n' "$revision"
