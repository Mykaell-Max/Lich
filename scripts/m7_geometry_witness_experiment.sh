#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

source_dir=build/m7-recovery-adaptive
out=build/m7-geometry-witness-full
mkdir -p "$out"
printf '%s\n' \
  'bc706158e2f7e926ff578a201ed711ebb2ecb55bc51ae79a56eb1c6b4fe972cf  build/m7-recovery-adaptive/cpu-study.txt' \
  '9b3bd4c785396a8f1ce6064df1c5b3b85c2b5510e2c4f7765aec5f8b87c6a949  build/m7-recovery-adaptive/cuda-study.txt' \
  '65b353ab43bcd6935446c8596f7f68ec8c030a3f5cfa2e2b4a586f67a4c771d2  build/m7-geometry-contract/report.txt' \
  | sha256sum --check

python3 --version
PYTHONPYCACHEPREFIX="$out/pycache" python3 -m py_compile \
  tests/diagnose_grhd_geometry_witness.py
python3 tests/diagnose_grhd_geometry_witness.py \
  "$source_dir/cpu-study.txt" "$source_dir/cuda-study.txt" \
  "$out/cpu-details.csv" "$out/cuda-details.csv" \
  | tee "$out/report.txt"

printf 'REPORT_SHA256\n'
sha256sum "$out/report.txt" "$out/cpu-details.csv" "$out/cuda-details.csv"
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s DIAGNOSTIC_ONLY=YES STAGE_A=BLOCKED\n' "$revision"
