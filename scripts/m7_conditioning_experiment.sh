#!/usr/bin/env bash
# Diagnostic only: conditioning of existing D056 outputs; recovers nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

mpfr="$PWD/build/m7-mpfr/install"
inputs="$PWD/build/m7-cross-backend"
fixtures="$PWD/build/m7-regrouped-fixtures"
samples="$PWD/build/m7-recovery-cause"
out="$PWD/build/m7-conditioning"
test -f "$mpfr/include/mpfr.h"
test -f "$mpfr/lib/libmpfr.so"
printf '%s  %s\n' \
  5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461 "$inputs/cpu-inputs.txt" \
  f56ba1144e2239e99c460e884508b3f2628b7df918b9446b471a06ea087976b7 "$inputs/cuda-inputs.txt" \
  8dbc83ef9061e59a0601679dd0a65c86165e9ae477cca50cf2c4e8ec200a143a "$fixtures/cpu-openmp.txt" \
  e0f79261bb41191c80b95536a50a4ee0b8447731b92003e3a8f48fa1fefb41fa "$fixtures/cpu-cuda.txt" \
  62add97ec91759b5339be3a49718968c0f0db38a06867505b628e1a554be7304 "$fixtures/cuda-openmp.txt" \
  fc599897d33a44054cf4bbd75066d787b8622cd8baae61026652a2492317e5bc "$fixtures/cuda-cuda.txt" \
  1c97dee5f06380b773a9b820db5303035ba93d73c86806f0abb2d08e11990243 "$samples/known-states.txt" \
  8cf5e5b56e5addfd409d18e2137d6b558fda4e4de217df58c92bd9b7218cb286 "$samples/known-openmp.txt" \
  69820471c781ce7ef6cbc687188934cdb70d047a9a7c78a0054c0b5af01f22e3 "$samples/known-cuda.txt" \
  f924db0c49e315f1fb9c23fbfb299a69bbc0dd877703bfb5f4f42ee535f490c2 "$samples/fresh-states.txt" \
  db7acc0702b53b4a0d17f46a40dc79fa2b342eed44b8652c95dab93ecd9cf096 "$samples/fresh-openmp.txt" \
  1ff70c8a41a55a3f6ea79471d016ac1f8a412ce1527342f3f5797ceed55fb6e0 "$samples/fresh-cuda.txt" \
  | sha256sum --check
mkdir -p "$out"

g++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
  -I"$mpfr/include" tests/diagnose_grhd_joint_feasibility.cpp \
  "$mpfr/lib/libmpfr.so" -Wl,-rpath,"$mpfr/lib" -lgmpxx -lgmp \
  -o "$out/joint_feasibility"

# Independent runs at once; two threads each on the eight physical cores.
export OMP_NUM_THREADS=2
unset OMP_PLACES OMP_PROC_BIND
tool="$out/joint_feasibility"
"$tool" self-test
pids=()
"$tool" conditioning fixtures-cpu fixtures "$inputs/cpu-inputs.txt" \
  "$fixtures/cpu-openmp.txt" "$fixtures/cpu-cuda.txt" \
  "$out/fixtures-cpu.csv" > "$out/fixtures-cpu.txt" & pids+=("$!")
"$tool" conditioning fixtures-cuda fixtures "$inputs/cuda-inputs.txt" \
  "$fixtures/cuda-openmp.txt" "$fixtures/cuda-cuda.txt" \
  "$out/fixtures-cuda.csv" > "$out/fixtures-cuda.txt" & pids+=("$!")
"$tool" conditioning known sample "$samples/known-states.txt" \
  "$samples/known-openmp.txt" "$samples/known-cuda.txt" \
  "$out/known.csv" > "$out/known.txt" & pids+=("$!")
"$tool" conditioning fresh sample "$samples/fresh-states.txt" \
  "$samples/fresh-openmp.txt" "$samples/fresh-cuda.txt" \
  "$out/fresh.csv" > "$out/fresh.txt" & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
cat "$out/fixtures-cpu.txt" "$out/fixtures-cuda.txt" "$out/known.txt" "$out/fresh.txt"

printf 'REPORT_SHA256\n'
sha256sum "$out"/fixtures-*.txt "$out"/known.txt "$out"/fresh.txt "$out"/*.csv
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
