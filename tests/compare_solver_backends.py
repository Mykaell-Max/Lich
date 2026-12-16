#!/usr/bin/env python3
"""Compare deterministic M3 per-cell CPU and CUDA conserved/primitive dumps."""

import math
import sys
from pathlib import Path


def read(path: Path):
    rows = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "cell":
            continue
        if len(fields) != 14:
            raise ValueError(f"{path}: malformed cell row")
        case, n, index = fields[1], int(fields[2]), int(fields[3])
        values = tuple(float(value) for value in fields[4:])
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}: nonfinite {case}/{index}")
        key = (case, n, index)
        if key in rows:
            raise ValueError(f"{path}: duplicate {key}")
        rows[key] = values
    expected = {("smooth", 128): 128, ("blast1", 400): 400, ("blast2", 400): 400}
    if set((case, n) for case, n, _ in rows) != set(expected):
        raise ValueError(f"{path}: unexpected cases")
    for (case, n), count in expected.items():
        if {index for c, size, index in rows if (c, size) == (case, n)} != set(range(count)):
            raise ValueError(f"{path}: missing cell in {case}")
    return rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_solver_backends.py CPU_DUMP CUDA_DUMP")
    cpu, cuda = read(Path(sys.argv[1])), read(Path(sys.argv[2]))
    if cpu.keys() != cuda.keys():
        raise ValueError("backend keys differ")
    maxima = {case: [0.0, 0.0] for case in ("smooth", "blast1", "blast2")}
    for key, values in cpu.items():
        other = cuda[key]
        case = key[0]
        for j, (left, right) in enumerate(zip(values, other)):
            error = abs(left - right) / max(1.0, abs(left), abs(right))
            category = 0 if j < 5 else 1
            maxima[case][category] = max(maxima[case][category], error)
    ok = True
    for case, (conserved, primitive) in maxima.items():
        tolerance = 1e-10 if case == "smooth" else 1e-7
        passed = conserved <= tolerance and primitive <= tolerance
        ok &= passed
        print(f"V05 case={case} cells={128 if case == 'smooth' else 400} "
              f"conserved_max={conserved:.17g} primitive_max={primitive:.17g} "
              f"limit={tolerance:.1g} result={'PASS' if passed else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
