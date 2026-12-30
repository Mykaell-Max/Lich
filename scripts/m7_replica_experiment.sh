#!/usr/bin/env bash
# Diagnostic only (D060): repaired replica experiment for the pressure recovery.
# "strict" builds disable FMA contraction and decide; "default" builds report.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
known="$PWD/build/m7-heldout/states.txt"
out="$PWD/build/m7-replica"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  1c97dee5f06380b773a9b820db5303035ba93d73c86806f0abb2d08e11990243 "$known" \
  | sha256sum --check
mkdir -p "$out"

cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

g++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
  -I"$mpfr/include" tests/diagnose_grhd_joint_feasibility.cpp \
  "$mpfr/lib/libmpfr.so" -Wl,-rpath,"$mpfr/lib" -lgmpxx -lgmp \
  -o "$out/joint_feasibility"
"$out/joint_feasibility" self-test

build() {  # preset, compiler, Kokkos prefix, build directory, extra flags
  cmake --preset "$1" -B "$4" -DCMAKE_CXX_COMPILER="$2" \
    -DCMAKE_PREFIX_PATH="$3" -DKokkos_DIR="$3/lib/cmake/Kokkos" \
    -DCMAKE_CXX_FLAGS="$5" > "$4.configure.log"
  cmake --build "$4" --parallel 12 \
    --target lich_grhd_heldout lich_recovery_baseline
}
build morgoth-cpu-release "$cpu_cxx" "$cpu_prefix" \
  "$out/strict-openmp" "-ffp-contract=off"
build morgoth-cuda-release "$cuda_cxx" "$cuda_prefix" \
  "$out/strict-cuda" "--fmad=false -ffp-contract=off"
build morgoth-cpu-release "$cpu_cxx" "$cpu_prefix" "$out/default-openmp" ""
build morgoth-cuda-release "$cuda_cxx" "$cuda_prefix" "$out/default-cuda" ""

cp "$known" "$out/known-states.txt"
"$out/strict-openmp/lich_grhd_heldout" sample-replica "$out/new-states.txt"

for mode in strict default; do
  printf 'BUILD_MODE=%s\n' "$mode"
  for backend in openmp cuda; do
    tag="$mode-$backend"
    "$out/$tag/lich_recovery_baseline" legacy "$out/$tag-changed.txt" \
      | tee "$out/$tag-baseline.txt"
    python3 tests/classify_recovery_status.py "$tag" "$out/$tag-changed.txt" \
      | tee "$out/$tag-status.txt"
    for sample in known new; do
      "$out/$tag/lich_grhd_heldout" ablate "$out/$sample-states.txt" \
        "$out/$tag-$sample.txt"
    done
  done
  for sample in known new; do
    "$out/joint_feasibility" cause "$mode-$sample" "$out/$sample-states.txt" \
      "$out/$mode-openmp-$sample.txt" "$out/$mode-cuda-$sample.txt" \
      "$out/$mode-$sample.csv" | tee "$out/$mode-$sample-summary.txt"
  done
done

printf 'FLAGS\n'
grep -h '^CMAKE_CXX_FLAGS' "$out"/strict-*/CMakeCache.txt
printf 'COMPILER_METADATA\n'
g++ -dumpfullversion
"$cuda_cxx" --version | tail -n 2
printf 'REPORT_SHA256\n'
sha256sum "$out"/*.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
