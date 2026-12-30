#!/usr/bin/env bash
# D061: regression of the regrouped pressure residual. Every section runs even
# if an earlier one fails; the final line lists the failed sections.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

old=e3e89753708fa4bb979cd9a0d2229b1b6af63d99  # last revision with the old residual
revision="$(git rev-parse HEAD)"
if test "$revision" != "$(git rev-parse origin/main)" ||
   test -n "$(git status --porcelain)"; then
  printf 'ERROR: checkout must be clean and equal to origin/main\n' >&2
  exit 1
fi
printf 'REVISION=%s BEFORE_HEADER=%s\n' "$revision" "$old"
out="$PWD/build/m7-regrouped-regression"
rm -rf "$out"
mkdir -p "$out/logs"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8
failures=()
section() {  # name, command...
  local name="$1"
  shift
  printf '\n=== %s\n' "$name"
  if "$@"; then
    printf '%s=PASS\n' "$name"
  else
    printf '%s=FAIL\n' "$name"
    failures+=("$name")
  fi
}

# 1. Every CTest suite: CPU, CUDA, MPI, parallel HDF5 and CUDA/MPI transport.
matrix() {
  bash scripts/m6_verify_release_matrix.sh > "$out/logs/matrix.log" 2>&1
  local code=$?
  grep -E 'Test +#|tests passed|tests failed|\(Failed\)|error:|GIT_STATUS' \
    "$out/logs/matrix.log"
  if test "$code" -ne 0; then tail -n 60 "$out/logs/matrix.log"; fi
  return "$code"
}
section R1_RELEASE_MATRIX matrix

# If the matrix stopped early, still build what the next sections need.
cpu_prefix="${LICH_KOKKOS_CPU_PREFIX:-$HOME/libs/kokkos-cpu-install}"
cuda_prefix="${LICH_KOKKOS_CUDA_PREFIX:-$HOME/libs/kokkos-install}"
cpu_cxx="${LICH_CPU_CXX:-/usr/bin/g++}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
targets=(lich lich_kelvin_helmholtz lich_srhd_test lich_solver_test
  lich_solver_m4_test lich_solver2d_test lich_solver3d_test lich_cold_flow_test
  lich_solver3d_bench)
configure() {  # source, build, preset, compiler, prefix, targets...
  local source="$1" build="$2" preset="$3" compiler="$4" prefix="$5"
  shift 5
  (cd "$source" && cmake --preset "$preset" -B "$build" \
     -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_PREFIX_PATH="$prefix" \
     -DKokkos_DIR="$prefix/lib/cmake/Kokkos" &&
   cmake --build "$build" --parallel 12 --target "$@") \
    > "$out/logs/build.log" 2>&1 ||
    { tail -n 40 "$out/logs/build.log"; return 1; }
}
builds() {
  # "before" is this revision with only include/lich/srhd.hpp restored.
  mkdir -p "$out/before" &&
  git archive "$revision" | tar -x -C "$out/before" &&
  git show "$old:include/lich/srhd.hpp" > "$out/before/include/lich/srhd.hpp" &&
  configure "$out/before" "$out/before/openmp" morgoth-cpu-release "$cpu_cxx" \
    "$cpu_prefix" "${targets[@]}" &&
  configure "$out/before" "$out/before/cuda" morgoth-cuda-release "$cuda_cxx" \
    "$cuda_prefix" "${targets[@]}" &&
  configure "$PWD" "$PWD/build/morgoth-cpu-release" morgoth-cpu-release \
    "$cpu_cxx" "$cpu_prefix" "${targets[@]}" lich_grhd_test lich_grhd_heldout \
    lich_recovery_baseline &&
  configure "$PWD" "$PWD/build/morgoth-cuda-release" morgoth-cuda-release \
    "$cuda_cxx" "$cuda_prefix" "${targets[@]}" lich_grhd_test lich_grhd_heldout \
    lich_recovery_baseline
}
section BUILDS builds
declare -A bin=(
  [before-openmp]="$out/before/openmp" [before-cuda]="$out/before/cuda"
  [after-openmp]="$PWD/build/morgoth-cpu-release"
  [after-cuda]="$PWD/build/morgoth-cuda-release")

# 2. Production must equal the form tested in D060, bit for bit.
identity() {
  local result=0 backend
  for backend in openmp cuda; do
    "${bin[after-$backend]}/lich_recovery_baseline" regrouped \
      "$out/logs/$backend-changed.txt" > "$out/logs/$backend-identity.txt" || result=1
    grep 'production_vs' "$out/logs/$backend-identity.txt"
    grep -q 'verdict=VALID' "$out/logs/$backend-identity.txt" || result=1
  done
  return "$result"
}
section R2_IDENTITY identity
pass_changes() {
  local replica="$PWD/build/m7-replica"
  printf '%s  %s\n' \
    b43df16fc7dde138ef8e853753f663430d8a1cc6306a3eed0a4528d474acadbc "$replica/default-known.csv" \
    1ba672fdc5e9831ddfba4cf8d3ce7093bc4e623c5d77dd9a247fa43a231bbb75 "$replica/default-new.csv" \
    | sha256sum --check &&
  python3 -B tests/compare_certified_passes.py "$replica/default-known.csv" \
    "$replica/default-new.csv"
}
section R2_PASS_CHANGES pass_changes

# 3. Stage A EOS gate.
section S3_CERTIFIED_EOS bash scripts/m7_certified_eos_gate.sh

# 4. Approved reference problems before and after, with their own criteria.
problems=("lich_srhd_test" "lich_solver_test" "lich_solver_m4_test"
  "lich_solver2d_test --science" "lich_solver2d_test --quadrant"
  "lich_solver3d_test --science" "lich_solver3d_test --science-four"
  "lich_solver3d_test --blast-four" "lich_cold_flow_test"
  "lich_solver_test --dump" "lich_solver_m4_test --dump"
  "lich_solver2d_test --dump-smooth" "lich_solver2d_test --dump-circular"
  "lich_solver2d_test --dump-quadrant" "lich_solver3d_test --dump-uniform"
  "lich_solver3d_test --dump-oblique" "lich_solver3d_test --dump-sphere-four")
reference_problems() {
  local result=0 backend problem name when code
  for backend in openmp cuda; do
    for problem in "${problems[@]}"; do
      name="${problem// --/_}"
      for when in before after; do
        code=0
        # shellcheck disable=SC2086
        "${bin[$when-$backend]}"/$problem > "$out/$when-$backend-$name.txt" \
          2> "$out/$when-$backend-$name.err" || code=$?
        if test "$code" -ne 0; then
          printf 'EXIT %s %s %s code=%s\n' "$when" "$backend" "$name" "$code"
          head -n 5 "$out/$when-$backend-$name.err"
          if test "$when" = after; then result=1; fi
        fi
      done
      python3 -B tests/compare_revisions.py "$backend/$name" \
        "$out/before-$backend-$name.txt" "$out/after-$backend-$name.txt" || result=1
    done
  done
  for backend in openmp cuda; do
    for when in before after; do
      printf 'COLD_FLOW %s %s\n' "$when" "$backend"
      cat "$out/$when-$backend-lich_cold_flow_test.txt"
    done
  done
  return "$result"
}
section R5_R6_REFERENCE_PROBLEMS reference_problems

# 5. Exact shock profiles (M3/M4 criteria), before and after.
shock_profiles() {
  local result=0 backend when method problem n
  for backend in openmp cuda; do
    for when in before after; do
      local files=()
      for method in first plm; do
        for problem in 1 2; do
          for n in 200 400 800; do
            local file="$out/$when-$backend-$method-blast$problem-$n.csv"
            "${bin[$when-$backend]}/lich" "blast$problem" "$n" "$method" \
              > "$file" || result=1
            files+=("$file")
          done
        done
      done
      if ! python3 -B tests/verify_m4_profiles.py "${files[@]}" \
          > "$out/$when-$backend-profiles.txt" 2>&1; then
        tail -n 5 "$out/$when-$backend-profiles.txt"
        if test "$when" = after; then result=1; fi
      fi
    done
    python3 -B tests/compare_revisions.py "$backend/exact_profiles" \
      "$out/before-$backend-profiles.txt" "$out/after-$backend-profiles.txt" || result=1
    tail -n 3 "$out/after-$backend-profiles.txt"
  done
  return "$result"
}
section R5_SHOCK_PROFILES shock_profiles

# 6. CPU/CUDA agreement with the original limits.
backend_agreement() {
  local result=0 name script
  while read -r name script; do
    python3 -B "tests/$script" "$out/after-openmp-$name.txt" \
      "$out/after-cuda-$name.txt" || result=1
  done <<'LIST'
lich_solver_test_dump compare_solver_backends.py
lich_solver_m4_test_dump compare_solver_backends.py
lich_solver2d_test_dump-smooth compare_solver2d_backends.py
lich_solver2d_test_dump-circular compare_solver2d_backends.py
lich_solver2d_test_dump-quadrant compare_solver2d_backends.py
lich_solver3d_test_dump-uniform compare_solver3d_backends.py
lich_solver3d_test_dump-oblique compare_solver3d_backends.py
lich_solver3d_test_dump-sphere-four compare_solver3d_backends.py
LIST
  return "$result"
}
section R7_BACKEND_AGREEMENT backend_agreement

# 7. Full-solver time, alternating the two builds. Reported, no limit.
performance() {
  local repeat backend when
  for repeat in 1 2 3 4 5; do
    for backend in openmp cuda; do
      for when in before after; do
        printf 'TIME3D %s %s repeat=%s ' "$when" "$backend" "$repeat"
        "${bin[$when-$backend]}/lich_solver3d_bench" 64 | grep '^summary' || return 1
      done
    done
    for when in before after; do
      printf 'TIME2D %s cuda repeat=%s ' "$when" "$repeat"
      "${bin[$when-cuda]}/lich_kelvin_helmholtz" 256 1 \
        "$out/kh-$when-$repeat" | grep '^KH RESULT' || return 1
    done
  done
}
section R9_PERFORMANCE performance

printf '\nCOMPILER_METADATA\n'
"$cpu_cxx" --version | sed -n '1p'
"$cuda_cxx" --version | tail -n 2
sha256sum "$out"/*.txt > "$out/logs/sha256.txt"
sha256sum "$out/logs/sha256.txt"
if test -z "$(git status --porcelain)"; then
  printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
else
  failures+=(GIT_STATUS)
fi
if test "${#failures[@]}" -eq 0; then
  printf 'REGRESSION=PASS\n'
else
  printf 'REGRESSION=FAIL sections=%s\n' "${failures[*]}"
  exit 1
fi
