#!/usr/bin/env bash
# M7 Stage B increment 1 (D065): GRHD solver in Minkowski and constant lapse.
# Every section runs even if an earlier one fails.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

revision="$(git rev-parse HEAD)"
if test "$revision" != "$(git rev-parse origin/main)" ||
   test -n "$(git status --porcelain)"; then
  printf 'ERROR: checkout must be clean and equal to origin/main\n' >&2
  exit 1
fi
approved=e49580a6a6a1ec5ee6d2adeee3fbb724281fae74
existing=UNCHANGED
git diff --quiet "$approved" HEAD -- include ':!include/lich/grhd_solver3d.hpp' ||
  existing=CHANGED
printf 'REVISION=%s EXISTING_HEADERS=%s SINCE=%s\n' "$revision" "$existing" "$approved"

out="$PWD/build/m7-stage-b1"
rm -rf "$out"
mkdir -p "$out"
cpu_prefix="${LICH_CPU_KOKKOS_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8
failures=()
test "$existing" = UNCHANGED || failures+=(EXISTING_HEADERS)

build() {  # build directory, preset, compiler, prefix, extra cmake arguments
  local directory="$1" preset="$2" compiler="$3" prefix="$4"
  shift 4
  cmake --preset "$preset" -B "$directory" -DCMAKE_CXX_COMPILER="$compiler" \
    -DCMAKE_PREFIX_PATH="$prefix" -DKokkos_DIR="$prefix/lib/cmake/Kokkos" "$@"
}
openmp_build() {
  build "$PWD/build/morgoth-cpu-release" morgoth-cpu-release "$cpu_cxx" "$cpu_prefix" &&
  cmake --build "$PWD/build/morgoth-cpu-release" --parallel 5
}
cuda_build() {
  build "$PWD/build/morgoth-cuda-release" morgoth-cuda-release "$cuda_cxx" "$cuda_prefix" &&
  cmake --build "$PWD/build/morgoth-cuda-release" --parallel 5
}
sanitizer_build() {
  build "$out/sanitizer" morgoth-cpu-debug "$cpu_cxx" "$cpu_prefix" \
    -DLICH_BUILD_BENCHMARKS=OFF \
    '-DCMAKE_CXX_FLAGS_DEBUG=-g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer' \
    '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined' &&
  cmake --build "$out/sanitizer" --parallel 2 --target lich_grhd_solver3d_test
}

# The three builds are independent and run together with 12 jobs in total.
names=(openmp_build cuda_build sanitizer_build)
declare -A jobs built
for name in "${names[@]}"; do
  "$name" > "$out/$name.log" 2>&1 &
  jobs[$name]=$!
done
for name in "${names[@]}"; do
  if wait "${jobs[$name]}"; then
    built[$name]=1
    printf '%s=PASS\n' "$name"
  else
    built[$name]=0
    printf '%s=FAIL\n' "$name"
    failures+=("$name")
    grep -m 20 -E 'error|Error' "$out/$name.log"
    tail -n 25 "$out/$name.log"
  fi
done
grep -h -A3 'grhd_solver3d.*warning' "$out"/*_build.log | head -n 40

run() {  # name, required build, command...
  local name="$1" needs="$2"
  shift 2
  printf '\n=== %s\n' "$name"
  if test "${built[$needs]}" -ne 1; then
    printf '%s=NOT_RUN\n' "$name"
    failures+=("$name")
    return
  fi
  "$@" > "$out/$name.txt" 2>&1
  local code=$?
  grep -E '^M7B|^FAIL|^SRHD|Test +#|tests passed|tests failed|ERROR|runtime error' \
    "$out/$name.txt"
  if test "$code" -eq 0; then
    printf '%s=PASS\n' "$name"
  else
    printf '%s=FAIL code=%s\n' "$name" "$code"
    tail -n 20 "$out/$name.txt"
    failures+=("$name")
  fi
}
run CTEST_OPENMP openmp_build ctest --test-dir build/morgoth-cpu-release --output-on-failure
run CTEST_CUDA cuda_build ctest --test-dir build/morgoth-cuda-release --output-on-failure
run UNIT_OPENMP openmp_build build/morgoth-cpu-release/lich_grhd_solver3d_test --unit
run UNIT_CUDA cuda_build build/morgoth-cuda-release/lich_grhd_solver3d_test --unit
run SCIENCE_OPENMP openmp_build build/morgoth-cpu-release/lich_grhd_solver3d_test --science
run SCIENCE_CUDA cuda_build build/morgoth-cuda-release/lich_grhd_solver3d_test --science
export ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 OMP_NUM_THREADS=2
run SANITIZER sanitizer_build "$out/sanitizer/lich_grhd_solver3d_test" --unit

printf '\n'
test -z "$(git status --porcelain)" || failures+=(GIT_STATUS)
if test "${#failures[@]}" -ne 0; then
  printf 'STAGE_B1=FAIL SECTIONS=%s REVISION=%s\n' "${failures[*]}" "$revision"
  exit 1
fi
printf 'STAGE_B1=PASS REVISION=%s\n' "$revision"
