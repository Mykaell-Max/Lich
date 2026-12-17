#!/usr/bin/env bash
# Validate and time single-node parallel-HDF5 checkpoint I/O on Morgoth.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ -n $(git status --porcelain) ]]; then
  echo 'M6 HDF5 I/O requires a clean checkout' >&2
  exit 2
fi
revision=$(git rev-parse HEAD)
kokkos_prefix=${LICH_KOKKOS_CPU_PREFIX:-"$HOME/libs/kokkos-cpu-install"}
compiler=${LICH_CPU_CXX:-/usr/bin/g++}
output_dir=build/m6-hdf5-io
mkdir -p "$output_dir"

cmake --preset morgoth-cpu-mpi-hdf5-release \
  -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_PREFIX_PATH="$kokkos_prefix" \
  -DKokkos_DIR="$kokkos_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-hdf5-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2 \
  ctest --preset morgoth-cpu-mpi-hdf5-release --output-on-failure | \
  tee "$output_dir/ctest.txt"

{
  echo "revision=$revision"
  echo "compiler=$compiler"
  echo "kokkos_prefix=$kokkos_prefix"
  echo "cpu=$(awk -F: '/model name/{gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo)"
  echo 'backend=OpenMP rank_threads=1x8,2x4,4x2'
  echo 'grid=64x64x64 trials=5 warmup=1'
  "$compiler" --version | sed -n '1p'
  ompi_info --version | sed -n '1p'
  grep -E '^(CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS_RELEASE|Kokkos_DIR):' \
    build/morgoth-cpu-mpi-hdf5-release/CMakeCache.txt
  ldd build/morgoth-cpu-mpi-hdf5-release/lich_mpi_hdf5_io_bench | \
    grep -E 'libhdf5|libmpi'
} | tee "$output_dir/metadata.txt"

export OMP_PLACES=cores OMP_PROC_BIND=spread
for ranks in 1 2 4; do
  threads=$((8 / ranks))
  echo "M6 HDF5 I/O launching ranks=$ranks threads_per_rank=$threads"
  timeout --signal=TERM --kill-after=10s 600s \
    env OMP_NUM_THREADS="$threads" \
    mpiexec -n "$ranks" --map-by "slot:PE=$threads" \
    --bind-to core --report-bindings \
    ./build/morgoth-cpu-mpi-hdf5-release/lich_mpi_hdf5_io_bench \
    "$output_dir/checkpoint" 2>&1 | tee "$output_dir/ranks-$ranks.txt"
done

python3 tests/compare_mpi_hdf5_io.py \
  "$output_dir/ranks-1.txt" "$output_dir/ranks-2.txt" \
  "$output_dir/ranks-4.txt" | tee "$output_dir/comparison.txt"
stat -c '%n %s bytes' "$output_dir"/*.h5 | tee "$output_dir/file-sizes.txt"
sha256sum "$output_dir"/*.h5 > "$output_dir/file-sha256.txt"
git status --short
test -z "$(git status --porcelain)"
echo 'GIT_STATUS=CLEAN'
