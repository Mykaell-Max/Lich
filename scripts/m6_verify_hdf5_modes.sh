#!/usr/bin/env bash
# Confirm actual /conserved transfer mode in the scientific V08 fixtures.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ -n $(git status --porcelain) ]]; then
  echo 'M6 V08 mode verification requires a clean checkout' >&2
  exit 2
fi
revision=$(git rev-parse HEAD)
kokkos_prefix=${LICH_KOKKOS_CPU_PREFIX:-"$HOME/libs/kokkos-cpu-install"}
compiler=${LICH_CPU_CXX:-/usr/bin/g++}
output_dir=build/m6-v08-modes
mkdir -p "$output_dir"

cmake --preset morgoth-cpu-mpi-hdf5-release \
  -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_PREFIX_PATH="$kokkos_prefix" \
  -DKokkos_DIR="$kokkos_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-hdf5-release --parallel 12
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2
ctest --preset morgoth-cpu-mpi-hdf5-release --output-on-failure | \
  tee "$output_dir/full-ctest.txt"
ctest --preset morgoth-cpu-mpi-hdf5-release \
  -R 'lich_mpi_hdf5_(roundtrip|restart)' -V | \
  tee "$output_dir/verbose-v08.txt"
grep 'M6 V08 ' "$output_dir/verbose-v08.txt"
sha256sum build/morgoth-cpu-mpi-hdf5-release/m6-hdf5-*.h5 \
  build/morgoth-cpu-mpi-hdf5-release/m6-restart-*.h5 | \
  tee "$output_dir/file-sha256.txt"
git status --short
test -z "$(git status --porcelain)"
echo "REVISION=$revision"
echo 'GIT_STATUS=CLEAN'
