#!/usr/bin/env bash
# Recheck all M6-supported release configurations on Morgoth before gate review.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ -n $(git status --porcelain) ]]; then
  echo 'M6 release matrix requires a clean checkout' >&2
  exit 2
fi
revision=$(git rev-parse HEAD)
cpu_prefix=${LICH_KOKKOS_CPU_PREFIX:-"$HOME/libs/kokkos-cpu-install"}
cuda_prefix=${LICH_KOKKOS_CUDA_PREFIX:-"$HOME/libs/kokkos-install"}
cpu_compiler=${LICH_CPU_CXX:-/usr/bin/g++}
cuda_compiler=${LICH_CUDA_CXX:-"$cuda_prefix/bin/nvcc_wrapper"}
output_dir=build/m6-release-matrix
mkdir -p "$output_dir"
echo "REVISION=$revision"

cmake --preset morgoth-cpu-release \
  -DCMAKE_CXX_COMPILER="$cpu_compiler" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8 \
  ctest --preset morgoth-cpu-release --output-on-failure | \
  tee "$output_dir/cpu.txt"

cmake --preset morgoth-cuda-release \
  -DCMAKE_CXX_COMPILER="$cuda_compiler" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" \
  -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cuda-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8 \
  ctest --preset morgoth-cuda-release --output-on-failure | \
  tee "$output_dir/cuda.txt"

cmake --preset morgoth-cpu-mpi-release \
  -DCMAKE_CXX_COMPILER="$cpu_compiler" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2 \
  ctest --preset morgoth-cpu-mpi-release --output-on-failure | \
  tee "$output_dir/cpu-mpi.txt"

cmake --preset morgoth-cpu-mpi-hdf5-release \
  -DCMAKE_CXX_COMPILER="$cpu_compiler" \
  -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-hdf5-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2 \
  ctest --preset morgoth-cpu-mpi-hdf5-release --output-on-failure | \
  tee "$output_dir/cpu-mpi-hdf5.txt"

cmake --preset morgoth-cuda-mpi-release \
  -DCMAKE_CXX_COMPILER="$cuda_compiler" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" \
  -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cuda-mpi-release \
  --target lich_mpi_cuda_transport_test --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2 \
  ctest --preset morgoth-cuda-mpi-release -R lich_mpi_cuda_transport_2 -V | \
  tee "$output_dir/cuda-mpi-probe.txt"

{
  "$cpu_compiler" --version | sed -n '1p'
  ompi_info --version | sed -n '1p'
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  for preset in morgoth-cpu-release morgoth-cuda-release \
                morgoth-cpu-mpi-release morgoth-cpu-mpi-hdf5-release \
                morgoth-cuda-mpi-release; do
    echo "PRESET=$preset"
    grep -E '^(CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS_RELEASE|Kokkos_DIR|LICH_ENABLE_MPI|LICH_ENABLE_HDF5|LICH_SOURCE_REVISION):' \
      "build/$preset/CMakeCache.txt"
  done
  ldd build/morgoth-cpu-mpi-hdf5-release/lich_mpi_hdf5_restart_test | \
    grep -E 'libhdf5|libmpi'
} | tee "$output_dir/environment.txt"

git status --short
test -z "$(git status --porcelain)"
echo "REVISION=$revision"
echo 'GIT_STATUS=CLEAN'
