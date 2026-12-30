#!/usr/bin/env bash
# Visual demonstration on one GPU: short 256^2 preview, then 1024^2 with video.
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test -z "$(git status --porcelain)"
printf 'REVISION=%s\n' "$revision"

# Find plotting libraries before spending GPU time. Nothing is installed.
python_bin=
for candidate in "${LICH_NUMPY_PYTHON:-}" build/m3-plot-venv/bin/python \
  build/m5-3d-four/plot-venv/bin/python python3; do
  if test -n "$candidate" && "$candidate" -c 'import matplotlib, numpy, PIL' 2>/dev/null; then
    python_bin="$candidate"
    break
  fi
done
if test -z "$python_bin"; then
  printf 'ERROR: no Python with matplotlib, numpy and Pillow; set LICH_NUMPY_PYTHON\n' >&2
  exit 1
fi
printf 'PYTHON=%s FFMPEG=%s\n' "$python_bin" "$(command -v ffmpeg || printf 'absent, GIF fallback')"

cuda_prefix="${LICH_CUDA_KOKKOS_PREFIX:-$HOME/libs/kokkos-install}"
cuda_cxx="${LICH_CUDA_CXX:-$cuda_prefix/bin/nvcc_wrapper}"
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=8
cmake --preset morgoth-cuda-release -DCMAKE_CXX_COMPILER="$cuda_cxx" \
  -DCMAKE_PREFIX_PATH="$cuda_prefix" -DKokkos_DIR="$cuda_prefix/lib/cmake/Kokkos"
cmake --build --preset morgoth-cuda-release --parallel 12 --target lich_kelvin_helmholtz
scene=./build/morgoth-cuda-release/lich_kelvin_helmholtz

out=build/kelvin-helmholtz
"$scene" 256 75 "$out/preview-256"
"$python_bin" -B scripts/render_kelvin_helmholtz.py "$out/preview-256"
"$scene" 1024 150 "$out/full-1024"
"$python_bin" -B scripts/render_kelvin_helmholtz.py "$out/full-1024"

sha256sum "$out"/*/series.csv "$out"/*/kelvin_helmholtz.* "$out"/*/*.png
du -sh "$out"
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN REVISION=%s\n' "$revision"
