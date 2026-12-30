#!/usr/bin/env bash
# Stage A checks not covered by m7_regrouped_regression.sh: CPU/CUDA fixture
# comparison (GRHD and SRHD), flux Jacobian, and ASan/UBSan.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
tested=18820edd5eaf4e1684d5b687a4db611b44e53a92
git diff --quiet "$tested" HEAD -- include tests app CMakeLists.txt CMakePresets.json
printf 'REVISION=%s SOURCES_EQUAL_TO=%s\n' "$revision" "$tested"

out="$PWD/build/m7-stage-a-final"
mkdir -p "$out"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8
cpu=build/morgoth-cpu-release
cuda=build/morgoth-cuda-release
cmake --build "$cpu" --parallel 12 --target lich_grhd_test lich_srhd_test
cmake --build "$cuda" --parallel 12 --target lich_grhd_test lich_srhd_test

for name in grhd srhd; do
  "$cpu/lich_${name}_test" --dump > "$out/$name-cpu.txt"
  "$cuda/lich_${name}_test" --dump > "$out/$name-cuda.txt"
done
grep -h '^M7 Stage A ' "$out/grhd-cpu.txt" "$out/grhd-cuda.txt"
python3 -B tests/compare_grhd_backends.py "$out/grhd-cpu.txt" "$out/grhd-cuda.txt"
python3 -B tests/compare_backends.py "$out/srhd-cpu.txt" "$out/srhd-cuda.txt"

"$cpu/lich_grhd_test" --jacobian > "$out/jacobian.txt"
python_bin=
for candidate in "${LICH_NUMPY_PYTHON:-}" build/m3-plot-venv/bin/python \
  build/m5-3d-four/plot-venv/bin/python python3; do
  if test -n "$candidate" && "$candidate" -c 'import numpy' 2>/dev/null; then
    python_bin="$candidate"
    break
  fi
done
if test -z "$python_bin"; then
  printf 'JACOBIAN=NOT_RUN no Python with NumPy; set LICH_NUMPY_PYTHON\n'
  exit 1
fi
"$python_bin" -B tests/verify_grhd_jacobian.py "$out/jacobian.txt"

prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cmake --preset morgoth-cpu-debug \
  -DCMAKE_CXX_COMPILER="${LICH_CPU_CXX:-/usr/bin/g++}" \
  -DCMAKE_PREFIX_PATH="$prefix" -DKokkos_DIR="$prefix/lib/cmake/Kokkos" \
  -DLICH_BUILD_BENCHMARKS=OFF \
  '-DCMAKE_CXX_FLAGS_DEBUG=-g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer' \
  '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined' > "$out/configure.log"
cmake --build --preset morgoth-cpu-debug --parallel 12 \
  --target lich_grhd_test lich_srhd_test lich_cold_flow_test
for name in grhd srhd cold_flow; do
  ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
    "./build/morgoth-cpu-debug/lich_${name}_test" > "$out/sanitizer-$name.txt"
  tail -n 1 "$out/sanitizer-$name.txt"
  printf 'SANITIZER %s=PASS\n' "$name"
done

sha256sum "$out"/*.txt
test -z "$(git status --porcelain)"
printf 'STAGE_A_REMAINING=PASS REVISION=%s\n' "$revision"
