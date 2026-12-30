#!/usr/bin/env bash
# Stage A EOS gate (D061): certified R_EOS<=1e-10 on the 262 approved fixtures,
# for the tuples returned by production on OpenMP and CUDA. MPFR is host only.
# Exit codes: 0 PASS, 1 FAIL, 2 NOT RUN.
set -euo pipefail
cd "$(dirname "$0")/.."

mpfr="${LICH_MPFR_PREFIX:-$PWD/build/m7-mpfr/install}"
cpu="${LICH_CPU_BUILD:-build/morgoth-cpu-release}"
cuda="${LICH_CUDA_BUILD:-build/morgoth-cuda-release}"
out="$PWD/build/m7-certified-eos"
for needed in "$mpfr/lib/libmpfr.so" "$cpu/lich_grhd_test" \
  "$cuda/lich_grhd_test" "$cpu/lich_grhd_heldout" "$cuda/lich_grhd_heldout"; do
  if ! test -f "$needed"; then
    printf 'CERTIFIED_EOS_GATE=NOT_RUN missing=%s\n' "$needed"
    exit 2
  fi
done
mkdir -p "$out"
g++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
  -I"$mpfr/include" tests/diagnose_grhd_joint_feasibility.cpp \
  "$mpfr/lib/libmpfr.so" -Wl,-rpath,"$mpfr/lib" -lgmpxx -lgmp \
  -o "$out/certify"
"$out/certify" self-test

failed=0
for backend in openmp cuda; do
  build="$cpu"
  if test "$backend" = cuda; then build="$cuda"; fi
  states="$out/$backend-states.txt"
  tuples="$out/$backend-tuples.txt"
  "$build/lich_grhd_test" --export-recovery "$states" "$tuples"
  "$out/certify" eos-gate "$backend" "$states" "$tuples" returned \
    | tee "$out/$backend-gate.txt" || failed=1
  # Negative control: the old residual, on the same states, must not pass.
  "$build/lich_grhd_heldout" ablate "$states" "$out/$backend-ablation.txt" \
    > "$out/$backend-ablation.log"
  sed -n 's/ replica_[A-Za-z]* / legacy /p' "$out/$backend-ablation.txt" \
    > "$out/$backend-legacy.txt"
  control=0
  "$out/certify" eos-gate "$backend" "$states" "$out/$backend-legacy.txt" legacy \
    | tee "$out/$backend-legacy-gate.txt" || control=$?
  if test "$control" -ne 3; then
    printf 'NEGATIVE_CONTROL backend=%s result=FAIL exit=%s\n' "$backend" "$control"
    failed=1
  else
    printf 'NEGATIVE_CONTROL backend=%s result=PASS\n' "$backend"
  fi
done
sha256sum "$out"/*.txt
if test "$failed" -ne 0; then printf 'CERTIFIED_EOS_GATE=FAIL\n'; exit 1; fi
printf 'CERTIFIED_EOS_GATE=PASS\n'
