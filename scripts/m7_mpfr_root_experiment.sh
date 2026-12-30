#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"

prefix="$PWD/build/m7-mpfr/install"
out="$PWD/build/m7-mpfr-root"
inputs="$PWD/build/m7-cross-backend"
test -f "$prefix/include/mpfr.h"
test -f "$prefix/lib/libmpfr.so"
test -s "$inputs/cpu-inputs.txt"
test -s "$inputs/cuda-inputs.txt"
printf '5e000b2964e54bcf8029f1f0a5e3ac7b8cd505b2a385cdb5d5c69d54ff5a4461  %s\n' \
  "$inputs/cpu-inputs.txt" | sha256sum --check
printf 'f56ba1144e2239e99c460e884508b3f2628b7df918b9446b471a06ea087976b7  %s\n' \
  "$inputs/cuda-inputs.txt" | sha256sum --check

mkdir -p "$out"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"
printf 'COMPILER='; g++ -dumpfullversion
printf 'GMP='; pkg-config --modversion gmp
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I"$prefix/include" tests/diagnose_grhd_mpfr_root.cpp \
  "$prefix/lib/libmpfr.so" -Wl,-rpath,"$prefix/lib" -lgmpxx -lgmp \
  -o "$out/diagnose_grhd_mpfr_root"
"$out/diagnose_grhd_mpfr_root" "$inputs/cpu-inputs.txt" \
  "$out/cpu-root-brackets.csv" | tee "$out/cpu-summary.txt"
"$out/diagnose_grhd_mpfr_root" "$inputs/cuda-inputs.txt" \
  "$out/cuda-root-brackets.csv" | tee "$out/cuda-summary.txt"
sha256sum "$out"/*-root-brackets.csv
printf 'M7 reference selected fixtures (IDs 258-261 and 262):\n'
for source in cpu cuda; do
  printf 'SOURCE=%s\n' "$source"
  awk -F, 'NR==1 || ($1>=258 && $1<=262) {print}' \
    "$out/$source-root-brackets.csv"
done
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN STAGE_A=BLOCKED STAGE_B=UNAUTHORIZED\n'
