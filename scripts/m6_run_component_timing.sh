#!/usr/bin/env bash
# Validate and compare the same-revision CPU MPI baseline and timing hooks.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ -n $(git status --porcelain) ]]; then
  echo 'M6 component timing requires a clean checkout' >&2
  exit 2
fi
revision=$(git rev-parse HEAD)
kokkos_prefix=${LICH_KOKKOS_CPU_PREFIX:-"$HOME/libs/kokkos-cpu-install"}
compiler=${LICH_CPU_CXX:-/usr/bin/g++}
mkdir -p build/m6-components

cmake --preset morgoth-cpu-mpi-hdf5-release \
  -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_PREFIX_PATH="$kokkos_prefix" \
  -DKokkos_DIR="$kokkos_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-hdf5-release --parallel 12
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=2 \
  ctest --preset morgoth-cpu-mpi-hdf5-release --output-on-failure | \
  tee build/m6-components/ctest.txt

bash scripts/m6_run_scaling.sh
bash scripts/m6_run_scaling.sh --components
