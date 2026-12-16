"""Strict per-cell CPU/CUDA M5 Stage B comparison; no plotting dependency."""

import csv
import math
import pathlib
import sys


FIELDS = ("x", "y", "z", "D", "Sx", "Sy", "Sz", "tau",
          "rho", "vx", "vy", "vz", "p")
CONSERVED = ("D", "Sx", "Sy", "Sz", "tau")
PRIMITIVE = ("rho", "vx", "vy", "vz", "p")
META = ("case", "nx", "ny", "nz", "time", "gamma", "steps", "boundary",
        "reconstruction")


def read(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("# case="):
        raise ValueError(f"{path}: missing metadata")
    metadata = dict(part.split("=", 1) for part in lines[0][2:].split())
    if set(metadata) != set(META) | {"max_budget"}:
        raise ValueError(f"{path}: unexpected metadata")
    if metadata["case"] not in {"uniform", "oblique", "sphere"}:
        raise ValueError(f"{path}: invalid case")
    if metadata["reconstruction"] not in {"primitive_velocity", "spatial_four_velocity"}:
        raise ValueError(f"{path}: invalid reconstruction")
    nx, ny, nz = (int(metadata[key]) for key in ("nx", "ny", "nz"))
    if min(nx, ny, nz) < 2 or int(metadata["steps"]) < 1 or not all(
        math.isfinite(float(metadata[key]))
        for key in ("time", "gamma", "max_budget")
    ):
        raise ValueError(f"{path}: invalid metadata")
    reader = csv.DictReader(lines[1:])
    if reader.fieldnames != ["case", "nx", "ny", "nz", "i", "j", "k", *FIELDS]:
        raise ValueError(f"{path}: unexpected schema")
    rows = {}
    for row in reader:
        if any(row[key] != metadata[key] for key in ("case", "nx", "ny", "nz")):
            raise ValueError(f"{path}: row metadata mismatch")
        i, j, k = int(row["i"]), int(row["j"]), int(row["k"])
        key = i, j, k
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz) or key in rows:
            raise ValueError(f"{path}: duplicate or out-of-range index")
        values = {name: float(row[name]) for name in FIELDS}
        if not all(map(math.isfinite, values.values())):
            raise ValueError(f"{path}: nonfinite field")
        rows[key] = values
    if len(rows) != nx * ny * nz:
        raise ValueError(f"{path}: incomplete grid")
    return metadata, rows


def compare(cpu, cuda):
    cm, cr = read(cpu)
    gm, gr = read(cuda)
    if any(cm[key] != gm[key] for key in META):
        raise ValueError("CPU/CUDA metadata mismatch")
    if cr.keys() != gr.keys():
        raise ValueError("CPU/CUDA cell keys differ")
    limit = 1e-7 if cm["case"] == "sphere" else 1e-10
    maxima = {name: 0.0 for name in FIELDS}
    for index in cr:
        for name in FIELDS:
            a, b = cr[index][name], gr[index][name]
            maxima[name] = max(maxima[name], abs(a - b) / max(1.0, abs(a), abs(b)))
    coord = max(maxima[key] for key in ("x", "y", "z"))
    conserved = max(maxima[key] for key in CONSERVED)
    primitive = max(maxima[key] for key in PRIMITIVE)
    ok = max(coord, conserved, primitive) <= limit
    print(f"M5 3D V05 case={cm['case']} reconstruction={cm['reconstruction']} "
          f"cells={len(cr)} steps={cm['steps']} "
          f"coordinates={coord:.17g} conserved={conserved:.17g} "
          f"primitive={primitive:.17g} limit={limit:.1g} "
          f"result={'PASS' if ok else 'FAIL'}")
    if not ok:
        raise ValueError("predeclared CPU/CUDA limit exceeded")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_solver3d_backends.py CPU.csv CUDA.csv")
    try:
        compare(sys.argv[1], sys.argv[2])
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"M5 3D V05 FAIL: {exc}") from exc
