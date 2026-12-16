#!/usr/bin/env bash
# Bounded, single-rank profiling of the existing 3D solver benchmark.
set -euo pipefail

if (( $# < 2 || $# > 4 )); then
  echo 'usage: m6_profile_single_device.sh BENCHMARK OUTPUT_DIR [16|32|64] [primitive|four]' >&2
  exit 2
fi
benchmark=$1
output_dir=$2
size=${3:-32}
mode=${4:-four}
if [[ $size != 16 && $size != 32 && $size != 64 ]] ||
   [[ $mode != primitive && $mode != four ]] || [[ ! -x $benchmark ]]; then
  echo 'invalid benchmark, size or reconstruction mode' >&2
  exit 2
fi
mkdir -p "$output_dir"
benchmark=$(realpath "$benchmark")
output_dir=$(realpath "$output_dir")
args=("$size")
if [[ $mode == four ]]; then args+=(--four); fi

{
  echo "revision=$(git rev-parse HEAD)"
  echo "benchmark=$benchmark"
  echo "size=$size reconstruction=$mode ranks=1"
  echo "omp_threads=${OMP_NUM_THREADS:-unset} omp_places=${OMP_PLACES:-unset} omp_proc_bind=${OMP_PROC_BIND:-unset}"
  echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cpu=$(awk -F: '/model name/{gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo)"
  cache=$(dirname "$benchmark")/CMakeCache.txt
  if [[ -f $cache ]]; then
    grep -E '^(CMAKE_CXX_COMPILER:|CMAKE_CXX_FLAGS_RELEASE:|Kokkos_DIR:)' "$cache"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  fi
} > "$output_dir/metadata.txt"

# This uninstrumented timer excludes startup/load/output, but includes all
# diagnostic and transfer work performed inside Solver::advance.
"$benchmark" "${args[@]}" > "$output_dir/baseline.txt"
head -n 1 "$output_dir/baseline.txt"
head -n 1 "$output_dir/baseline.txt" >> "$output_dir/metadata.txt"

if command -v nsys >/dev/null 2>&1; then
  nsys --version > "$output_dir/nsys-version.txt" 2>&1
  if nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --force-overwrite=true -o "$output_dir/solver" \
      "$benchmark" "${args[@]}" > "$output_dir/nsys-run.txt" 2>&1; then
    if nsys stats --report cuda_api_sum --report cuda_gpu_kern_sum \
        --report cuda_gpu_mem_time_sum "$output_dir/solver.nsys-rep" \
        > "$output_dir/nsys-stats.txt" 2>&1; then
      echo 'M6 nsys=PASS (instrumented timing; see nsys-stats.txt)'
      sed -n '1,140p' "$output_dir/nsys-stats.txt"
    else
      echo 'M6 nsys=FAIL stats; see nsys-stats.txt'
    fi
  else
    echo 'M6 nsys=FAIL profile; see nsys-run.txt'
    tail -n 25 "$output_dir/nsys-run.txt"
  fi
else
  echo 'M6 nsys=NOT_RUN tool unavailable'
fi

if command -v ncu >/dev/null 2>&1; then
  ncu --version > "$output_dir/ncu-version.txt" 2>&1
  # Five launch records bound replay cost. Names are retained so a later
  # profile can target a specific solver kernel after inspecting nsys.
  if ncu --set basic --launch-count 5 --csv --page raw \
      "$benchmark" "${args[@]}" > "$output_dir/ncu.csv" \
      2> "$output_dir/ncu-stderr.txt"; then
    echo 'M6 ncu=PASS five launch records (instrumented; see ncu.csv)'
    sed -n '1,35p' "$output_dir/ncu.csv"
  else
    echo 'M6 ncu=FAIL counter/tool access; see ncu-stderr.txt'
    tail -n 25 "$output_dir/ncu-stderr.txt"
  fi
else
  echo 'M6 ncu=NOT_RUN tool unavailable'
fi

cat "$output_dir/metadata.txt"
if [[ -f $output_dir/nsys-version.txt ]]; then cat "$output_dir/nsys-version.txt"; fi
if [[ -f $output_dir/ncu-version.txt ]]; then cat "$output_dir/ncu-version.txt"; fi
