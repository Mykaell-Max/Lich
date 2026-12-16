"""Strict full-field CPU/CUDA comparison for M5 Stage A dumps."""

import csv
import math
import pathlib
import sys


FIELDS = ("x", "y", "D", "Sx", "Sy", "Sz", "tau", "rho", "vx", "vy", "vz", "p")
CONSERVED = ("D", "Sx", "Sy", "Sz", "tau")
PRIMITIVE = ("rho", "vx", "vy", "vz", "p")


def read(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("# case="):
        raise ValueError(f"{path}: missing metadata")
    metadata = dict(part.split("=", 1) for part in lines[0][2:].split())
    if set(metadata) != {"case", "n", "time", "gamma", "steps", "max_budget"}:
        raise ValueError(f"{path}: unexpected metadata")
    if metadata["case"] not in {"smooth", "circular", "quadrant"}:
        raise ValueError(f"{path}: unknown case")
    n = int(metadata["n"])
    if n < 2 or int(metadata["steps"]) < 1 or not all(
        math.isfinite(float(metadata[k]))
        for k in ("time", "gamma", "max_budget")
    ):
        raise ValueError(f"{path}: invalid metadata")
    reader = csv.DictReader(lines[1:])
    if reader.fieldnames != ["case", "n", "i", "j", *FIELDS]:
        raise ValueError(f"{path}: unexpected schema")
    rows = {}
    for row in reader:
        if row["case"] != metadata["case"] or int(row["n"]) != n:
            raise ValueError(f"{path}: row metadata mismatch")
        i, j = int(row["i"]), int(row["j"])
        if not (0 <= i < n and 0 <= j < n) or (i, j) in rows:
            raise ValueError(f"{path}: duplicate/out-of-range cell")
        values = {key: float(row[key]) for key in FIELDS}
        if not all(map(math.isfinite, values.values())):
            raise ValueError(f"{path}: nonfinite field")
        rows[i, j] = values
    if len(rows) != n * n:
        raise ValueError(f"{path}: expected {n*n} rows, got {len(rows)}")
    return metadata, rows


def compare(cpu_path, cuda_path):
    cm, cr = read(cpu_path)
    gm, gr = read(cuda_path)
    for key in ("case", "n", "time", "gamma", "steps"):
        if cm[key] != gm[key]:
            raise ValueError(f"metadata mismatch: {key}")
    if cr.keys() != gr.keys():
        raise ValueError("cell index mismatch")
    limit = 1e-10 if cm["case"] == "smooth" else 1e-7
    maxima = {key: 0.0 for key in FIELDS}
    for index in cr:
        for key in FIELDS:
            a, b = cr[index][key], gr[index][key]
            error = abs(a - b) / max(1.0, abs(a), abs(b))
            maxima[key] = max(maxima[key], error)
    coordinate = max(maxima["x"], maxima["y"])
    conserved = max(maxima[key] for key in CONSERVED)
    primitive = max(maxima[key] for key in PRIMITIVE)
    result = "PASS" if max(coordinate, conserved, primitive) <= limit else "FAIL"
    print(f"M5 2D V05 case={cm['case']} cells={len(cr)} steps={cm['steps']} "
          f"coordinates={coordinate:.17g} conserved={conserved:.17g} "
          f"primitive={primitive:.17g} limit={limit:.1g} result={result}")
    if result != "PASS":
        raise ValueError("CPU/CUDA difference exceeds predeclared limit")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_solver2d_backends.py CPU.csv CUDA.csv")
    try:
        compare(sys.argv[1], sys.argv[2])
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"M5 2D V05 FAIL: {exc}") from exc
