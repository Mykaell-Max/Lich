#!/usr/bin/env bash
# Run the predeclared M6 single-node CPU scaling protocol from a clean checkout.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
components=no
default_output=build/m6-scaling
if (( $# == 1 )) && [[ $1 == --components ]]; then
  components=yes
  default_output=build/m6-components
elif (( $# != 0 )); then
  echo 'usage: m6_run_scaling.sh [--components]' >&2
  exit 2
fi
revision=$(git rev-parse HEAD)
if [[ -n $(git status --porcelain) ]]; then
  echo 'M6 scaling requires a clean checkout' >&2
  exit 2
fi

kokkos_prefix=${LICH_KOKKOS_CPU_PREFIX:-"$HOME/libs/kokkos-cpu-install"}
compiler=${LICH_CPU_CXX:-/usr/bin/g++}
output_dir=${LICH_SCALING_OUTPUT_DIR:-$default_output}
mkdir -p "$output_dir"
if ! command -v timeout >/dev/null 2>&1; then
  echo 'GNU timeout is required to bound each benchmark job' >&2
  exit 2
fi

cmake --preset morgoth-cpu-mpi-release \
  -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_PREFIX_PATH="$kokkos_prefix" \
  -DKokkos_DIR="$kokkos_prefix/lib/cmake/Kokkos" \
  -DLICH_SOURCE_REVISION="$revision"
cmake --build --preset morgoth-cpu-mpi-release \
  --target lich_mpi_solver3d_bench --parallel 12

{
  echo "revision=$revision"
  echo "compiler=$compiler"
  echo "kokkos_prefix=$kokkos_prefix"
  echo "cpu=$(awk -F: '/model name/{gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo)"
  echo 'backend=OpenMP reconstruction=spatial_four_velocity'
  echo 'strong_grid=64x64x64 weak_local_grid=32x32x32'
  echo 'rank_threads=1x8,2x4,4x2 omp_places=cores omp_proc_bind=spread'
  echo 'trials=5 warmup_steps=1 timed_steps=5'
  echo "components=$components"
  "$compiler" --version | sed -n '1p'
  ompi_info --version | sed -n '1p'
  grep -E '^(CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS_RELEASE|Kokkos_DIR):' \
    build/morgoth-cpu-mpi-release/CMakeCache.txt
} | tee "$output_dir/metadata.txt"

hdf5_build=build/morgoth-cpu-mpi-hdf5-release
if [[ -f $hdf5_build/m6-hdf5-1.h5 &&
      -f $hdf5_build/m6-restart-2to4-0.h5 &&
      -x $hdf5_build/lich_mpi_hdf5_restart_test ]]; then
  stat -c '%n %s bytes' "$hdf5_build"/m6-hdf5-*.h5 \
    "$hdf5_build"/m6-restart-*.h5 | tee "$output_dir/hdf5-sizes.txt"
  sha256sum "$hdf5_build"/m6-hdf5-*.h5 \
    "$hdf5_build"/m6-restart-*.h5 | tee "$output_dir/hdf5-sha256.txt"
  ldd "$hdf5_build/lich_mpi_hdf5_restart_test" | \
    grep -E 'libhdf5|libmpi' | tee "$output_dir/hdf5-linkage.txt"
else
  echo 'M6 HDF5 artifact inventory=NOT_RUN files unavailable'
fi

export OMP_PLACES=cores OMP_PROC_BIND=spread
for kind in strong weak; do
  for ranks in 1 2 4; do
    threads=$((8 / ranks))
    echo "M6 scaling launching kind=$kind ranks=$ranks threads_per_rank=$threads"
    benchmark_args=("$kind")
    if [[ $components == yes ]]; then benchmark_args+=(--components); fi
    timeout --signal=TERM --kill-after=10s 600s \
      env OMP_NUM_THREADS="$threads" \
      mpiexec -n "$ranks" --map-by "slot:PE=$threads" \
      --bind-to core --report-bindings \
      ./build/morgoth-cpu-mpi-release/lich_mpi_solver3d_bench "${benchmark_args[@]}" \
      2>&1 | tee "$output_dir/$kind-$ranks.txt"
  done
done

python3 tests/compare_mpi_scaling.py \
  "$output_dir/strong-1.txt" "$output_dir/strong-2.txt" \
  "$output_dir/strong-4.txt" "$output_dir/weak-1.txt" \
  "$output_dir/weak-2.txt" "$output_dir/weak-4.txt" | \
  tee "$output_dir/comparison.txt"
if [[ $components == yes ]]; then
  python3 tests/summarize_mpi_components.py build/m6-scaling "$output_dir" | \
    tee "$output_dir/component-summary.txt"
fi

git status --short
test -z "$(git status --porcelain)"
echo 'GIT_STATUS=CLEAN'
