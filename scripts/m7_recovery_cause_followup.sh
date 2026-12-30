#!/usr/bin/env bash
# Diagnostic only: inspect existing D056 outputs; builds and recovers nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s DIAGNOSTIC_ONLY=YES\n' "$revision"

out="$PWD/build/m7-recovery-cause"
printf '%s  %s\n' \
  69820471c781ce7ef6cbc687188934cdb70d047a9a7c78a0054c0b5af01f22e3 "$out/known-cuda.txt" \
  8cf5e5b56e5addfd409d18e2137d6b558fda4e4de217df58c92bd9b7218cb286 "$out/known-openmp.txt" \
  1c97dee5f06380b773a9b820db5303035ba93d73c86806f0abb2d08e11990243 "$out/known-states.txt" \
  b43df16fc7dde138ef8e853753f663430d8a1cc6306a3eed0a4528d474acadbc "$out/known-cause.csv" \
  1ff70c8a41a55a3f6ea79471d016ac1f8a412ce1527342f3f5797ceed55fb6e0 "$out/fresh-cuda.txt" \
  db7acc0702b53b4a0d17f46a40dc79fa2b342eed44b8652c95dab93ecd9cf096 "$out/fresh-openmp.txt" \
  f924db0c49e315f1fb9c23fbfb299a69bbc0dd877703bfb5f4f42ee535f490c2 "$out/fresh-states.txt" \
  355c4d4ee33984eae09a422773f84b118db65a0ac7e64a83cf991b94a6255164 "$out/fresh-cause.csv" \
  | sha256sum --check

python3 -B tests/analyze_grhd_recovery_cause.py "$out" | tee "$out/followup.txt"
sha256sum "$out/followup.txt"

# Absolute path: another tool named objdump may come first in PATH.
if test -x /usr/bin/objdump; then
  /usr/bin/objdump -d build/morgoth-cpu-release/lich_grhd_heldout > "$out/cpu-disassembly.s"
  awk '/vfn?m(add|sub)/ {n++} END {print "CPU_BINARY_FMA_INSTRUCTIONS=" n+0}' \
    "$out/cpu-disassembly.s"
else
  printf 'CPU_BINARY_FMA_INSTRUCTIONS=NOT_MEASURED\n'
fi
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
