#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s\n' "$revision"
mkdir -p build/m7-stage-a

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
test -f "$cpu_prefix/lib/cmake/Kokkos/KokkosConfig.cmake"
test -f "$cuda_prefix/lib/cmake/Kokkos/KokkosConfig.cmake"
test -x "$cpu_cxx"
test -x "$cuda_cxx"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

cmake --preset morgoth-cpu-release \
  -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-release --parallel 12
ctest --preset morgoth-cpu-release --output-on-failure | tee build/m7-stage-a/cpu-ctest.txt
./build/morgoth-cpu-release/lich_grhd_test --dump > build/m7-stage-a/cpu-fields.txt
./build/morgoth-cpu-release/lich_grhd_test --jacobian > build/m7-stage-a/jacobian.txt
grep '^M7 Stage A ' build/m7-stage-a/cpu-fields.txt

python_bin="${LICH_NUMPY_PYTHON:-}"
if test -z "$python_bin"; then
  if test -x build/m5-3d-four/plot-venv/bin/python; then
    python_bin=build/m5-3d-four/plot-venv/bin/python
  else
    python_bin=python3
  fi
fi
"$python_bin" -c 'import numpy; print("NUMPY_VERSION=" + numpy.__version__)'
"$python_bin" tests/verify_grhd_jacobian.py build/m7-stage-a/jacobian.txt \
  | tee build/m7-stage-a/jacobian-verification.txt

cmake --preset morgoth-cuda-release \
  -DCMAKE_CXX_COMPILER="$cuda_cxx" -DCMAKE_PREFIX_PATH="$cuda_prefix" \
  -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --parallel 12
ctest --preset morgoth-cuda-release --output-on-failure | tee build/m7-stage-a/cuda-ctest.txt
./build/morgoth-cuda-release/lich_grhd_test --dump > build/m7-stage-a/cuda-fields.txt
grep '^M7 Stage A ' build/m7-stage-a/cuda-fields.txt
python3 tests/compare_grhd_backends.py \
  build/m7-stage-a/cpu-fields.txt build/m7-stage-a/cuda-fields.txt \
  | tee build/m7-stage-a/backend-comparison.txt

cmake --preset morgoth-cpu-debug \
  -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos" -DLICH_BUILD_BENCHMARKS=OFF \
  '-DCMAKE_CXX_FLAGS_DEBUG=-g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer' \
  '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined'
cmake --build --preset morgoth-cpu-debug --target lich_grhd_test --parallel 12
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
  ./build/morgoth-cpu-debug/lich_grhd_test \
  | tee build/m7-stage-a/cpu-sanitizer.txt

export OMP_NUM_THREADS=2
cmake --preset morgoth-cpu-mpi-release \
  -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-mpi-release --parallel 12
ctest --preset morgoth-cpu-mpi-release --output-on-failure \
  | tee build/m7-stage-a/cpu-mpi-ctest.txt

cmake --preset morgoth-cpu-mpi-hdf5-release \
  -DCMAKE_CXX_COMPILER="$cpu_cxx" -DCMAKE_PREFIX_PATH="$cpu_prefix" \
  -DKokkos_DIR="$cpu_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cpu-mpi-hdf5-release --parallel 12
ctest --preset morgoth-cpu-mpi-hdf5-release --output-on-failure \
  | tee build/m7-stage-a/cpu-mpi-hdf5-ctest.txt

cmake --preset morgoth-cuda-mpi-release \
  -DCMAKE_CXX_COMPILER="$cuda_cxx" -DCMAKE_PREFIX_PATH="$cuda_prefix" \
  -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-mpi-release \
  --target lich_mpi_cuda_transport_test --parallel 12
ctest --preset morgoth-cuda-mpi-release -R '^lich_mpi_cuda_transport_2$' \
  --output-on-failure | tee build/m7-stage-a/cuda-mpi-probe.txt

for config in morgoth-cpu-release morgoth-cuda-release \
              morgoth-cpu-mpi-release morgoth-cpu-mpi-hdf5-release \
              morgoth-cuda-mpi-release; do
  grep -E '^(CMAKE_BUILD_TYPE:|CMAKE_CXX_COMPILER:|CMAKE_CXX_FLAGS_RELEASE:|Kokkos_DIR:|MPI_CXX_COMPILER:|HDF5_C_LIBRARY:)' \
    "build/$config/CMakeCache.txt" || true
done
g++ --version | head -n 1
ompi_info --version | head -n 1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
sha256sum build/m7-stage-a/cpu-fields.txt build/m7-stage-a/cuda-fields.txt \
  build/m7-stage-a/jacobian.txt
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
