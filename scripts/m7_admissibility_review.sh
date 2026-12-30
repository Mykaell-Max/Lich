#!/usr/bin/env bash
# Diagnostic only (D062): why the regrouped residual rejects some states that
# have a root, and whether any lies in the previously tested domain.
# "default" uses the release flags of production; "strict" disables FMA
# contraction and explains the counts reported for D060.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
tested=18820edd5eaf4e1684d5b687a4db611b44e53a92
git diff --quiet "$tested" HEAD -- include
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES HEADERS_EQUAL_TO=%s\n' "$revision" "$tested"

out="$PWD/build/m7-admissibility"
mkdir -p "$out"
cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8

build() {  # tag, preset, compiler, Kokkos prefix, extra flags
  cmake --preset "$2" -B "$out/$1" -DCMAKE_CXX_COMPILER="$3" \
    -DCMAKE_PREFIX_PATH="$4" -DKokkos_DIR="$4/lib/cmake/Kokkos" \
    -DCMAKE_CXX_FLAGS="$5" &&
  cmake --build "$out/$1" --parallel 2 --target lich_recovery_baseline
}
# Four independent single-file builds, run together.
tags=(strict-openmp strict-cuda default-openmp default-cuda)
jobs=()
build strict-openmp morgoth-cpu-release "$cpu_cxx" "$cpu_prefix" \
  "-ffp-contract=off" > "$out/strict-openmp.log" 2>&1 & jobs+=("$!")
build strict-cuda morgoth-cuda-release "$cuda_cxx" "$cuda_prefix" \
  "--fmad=false -ffp-contract=off" > "$out/strict-cuda.log" 2>&1 & jobs+=("$!")
build default-openmp morgoth-cpu-release "$cpu_cxx" "$cpu_prefix" "" \
  > "$out/default-openmp.log" 2>&1 & jobs+=("$!")
build default-cuda morgoth-cuda-release "$cuda_cxx" "$cuda_prefix" "" \
  > "$out/default-cuda.log" 2>&1 & jobs+=("$!")
built=1
for i in 0 1 2 3; do
  if ! wait "${jobs[$i]}"; then
    printf 'BUILD_FAILED %s\n' "${tags[$i]}"
    tail -n 40 "$out/${tags[$i]}.log"
    built=0
  fi
done
test "$built" -eq 1

failed=0
for mode in strict default; do
  for backend in openmp cuda; do
    tag="$mode-$backend"
    tool="$out/$tag/lich_recovery_baseline"
    "$tool" regrouped "$out/$tag-changed.txt" > "$out/$tag-identity.txt"
    grep 'production_vs' "$out/$tag-identity.txt"
    grep 'changed_status' "$out/$tag-identity.txt"
    grep -q 'verdict=VALID' "$out/$tag-identity.txt" || failed=1
    "$tool" admissibility "$out/$tag-states.txt"
  done
  if cmp -s "$out/$mode-openmp-states.txt" "$out/$mode-cuda-states.txt"; then
    printf 'BACKENDS mode=%s states=IDENTICAL one analysis covers both\n' "$mode"
    selected=(openmp)
  else
    printf 'BACKENDS mode=%s states=DIFFERENT\n' "$mode"
    selected=(openmp cuda)
  fi
  for backend in "${selected[@]}"; do
    python3 -B tests/analyze_admissibility.py "$mode-$backend" \
      "$out/$mode-$backend-states.txt" | tee "$out/$mode-$backend-report.txt" || failed=1
  done
done

sha256sum "$out"/*.txt
test -z "$(git status --porcelain)"
if test "$failed" -ne 0; then
  printf 'ADMISSIBILITY_REVIEW=FAIL REVISION=%s\n' "$revision"
  exit 1
fi
printf 'ADMISSIBILITY_REVIEW=PASS REVISION=%s\n' "$revision"
