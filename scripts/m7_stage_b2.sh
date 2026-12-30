#!/usr/bin/env bash
# M7 Stage B increment 2 (D066): constant shift (B3) and tilted coordinates (B4).
# Increment 1 is repeated because the solver header gained a load function.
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

out="$PWD/build/m7-stage-b2"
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
  cmake --build "$out/sanitizer" --parallel 2 --target lich_grhd_solver3d_test lich_grhd_gauge_test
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
grep -h -A3 'grhd.*warning' "$out"/*_build.log | head -n 40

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
cpu=build/morgoth-cpu-release
cuda=build/morgoth-cuda-release
run CTEST_OPENMP openmp_build ctest --test-dir "$cpu" --output-on-failure
run CTEST_CUDA cuda_build ctest --test-dir "$cuda" --output-on-failure

# OpenMP and CUDA results are independent. They run together, with one core
# left for the CUDA host thread; nothing here is a timing measurement.
physics() {  # name, required build, binary directory
  run "INCREMENT1_$1" "$2" "$3/lich_grhd_solver3d_test" --science
  run "B3_$1" "$2" shift_profiles "$1" "$3"
  run "UNIT_$1" "$2" "$3/lich_grhd_gauge_test" --unit
  run "B4_$1" "$2" "$3/lich_grhd_gauge_test" --tilted
  printf '%s\n' "${failures[@]+"${failures[@]}"}" > "$out/failures-$1.txt"
}
shift_profiles() {  # name, binary directory
  local files=() n beta file
  for n in 200 400 800; do
    for beta in 0 0.4; do
      file="$out/shift-$1-$n-$beta.csv"
      "$2/lich_grhd_gauge_test" --shift "$n" "$beta" > "$file" || return 1
      files+=("$file")
    done
  done
  python3 -B tests/verify_grhd_shift.py "${files[@]}"
}
before=("${failures[@]+"${failures[@]}"}")
failures=()
(export OMP_NUM_THREADS=7; physics OPENMP openmp_build "$cpu") > "$out/openmp.txt" 2>&1 &
openmp_job=$!
(export OMP_NUM_THREADS=1 OMP_PROC_BIND=false; unset OMP_PLACES; physics CUDA cuda_build "$cuda") > "$out/cuda.txt" 2>&1 &
cuda_job=$!
wait "$openmp_job" "$cuda_job"
cat "$out/openmp.txt" "$out/cuda.txt"
failures=("${before[@]+"${before[@]}"}")
for name in OPENMP CUDA; do
  if test -f "$out/failures-$name.txt"; then
    while IFS= read -r line; do
      test -z "$line" || failures+=("$line")
    done < "$out/failures-$name.txt"
  else
    failures+=("PHYSICS_$name")
  fi
done

export ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 OMP_NUM_THREADS=2
run SANITIZER_SOLVER sanitizer_build "$out/sanitizer/lich_grhd_solver3d_test" --unit
run SANITIZER_GAUGE sanitizer_build "$out/sanitizer/lich_grhd_gauge_test" --unit

printf '\n'
test -z "$(git status --porcelain)" || failures+=(GIT_STATUS)
if test "${#failures[@]}" -ne 0; then
  printf 'STAGE_B2=FAIL SECTIONS=%s REVISION=%s\n' "${failures[*]}" "$revision"
  exit 1
fi
printf 'STAGE_B2=PASS REVISION=%s\n' "$revision"
