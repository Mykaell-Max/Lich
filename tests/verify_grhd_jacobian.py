#!/usr/bin/env python3
"""Independent host eigensolve for the fixed-metric Valencia flux Jacobian."""

import sys

import numpy as np


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0] != "jacobian":
                continue
            if len(fields) != 32:
                raise ValueError(f"expected 32 fields, got {len(fields)}")
            fixture, refinement, axis = map(int, fields[1:4])
            key = (fixture, refinement)
            if key in rows:
                raise ValueError(f"duplicate Jacobian {key}")
            waves = tuple(map(float, fields[4:7]))
            matrix = np.array(list(map(float, fields[7:])), dtype=float).reshape(5, 5)
            rows[key] = (axis, waves, matrix)
    if set(rows) != {(fixture, refinement)
                    for fixture in range(4) for refinement in range(2)}:
        raise ValueError("expected four fixtures and both perturbation sizes")
    return rows


def eigensystem(matrix):
    values, vectors = np.linalg.eig(matrix)
    order = np.argsort(values.real)
    values, vectors = values[order], vectors[:, order]
    norm = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    residual = max(float(np.linalg.norm(matrix @ vectors[:, i] -
                                        values[i]*vectors[:, i]) / norm)
                   for i in range(5))
    return values, residual


def scaled(left, right):
    return abs(left-right) / max(1.0, abs(left), abs(right))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_grhd_jacobian.py jacobian.txt")
    rows = read(sys.argv[1])
    maximum_analytic = maximum_refinement = maximum_imag = maximum_residual = 0.0
    for fixture in range(4):
        spectra = []
        reference_axis, reference_waves, _ = rows[(fixture, 0)]
        expected = sorted((reference_waves[0],) +
                          (reference_waves[1],)*3 + (reference_waves[2],))
        for refinement in range(2):
            axis, waves, matrix = rows[(fixture, refinement)]
            if axis != reference_axis or waves != reference_waves:
                raise ValueError(f"inconsistent fixture {fixture}")
            if not np.isfinite(matrix).all():
                raise ValueError(f"nonfinite matrix fixture {fixture}")
            values, residual = eigensystem(matrix)
            spectra.append(values)
            maximum_residual = max(maximum_residual, residual)
            maximum_imag = max(maximum_imag,
                               float(np.max(np.abs(values.imag))))
            for actual, target in zip(values.real, expected):
                maximum_analytic = max(maximum_analytic,
                                       scaled(float(actual), target))
        for coarse, fine in zip(spectra[0], spectra[1]):
            maximum_refinement = max(maximum_refinement,
                                     scaled(float(coarse.real), float(fine.real)))
    if maximum_analytic > 1e-6 or maximum_refinement > 1e-7 or \
       maximum_imag > 1e-7 or maximum_residual > 1e-7:
        raise ValueError("Jacobian spectrum outside frozen Stage A tolerances: "
                         f"analytic={maximum_analytic:.17g} "
                         f"h_refinement={maximum_refinement:.17g} "
                         f"imag={maximum_imag:.17g} "
                         f"residual={maximum_residual:.17g}")
    print("M7 Stage A Jacobian result=PASS fixtures=4 eigenvalues=5 "
          f"analytic_max={maximum_analytic:.17g} "
          f"h_refinement_max={maximum_refinement:.17g} "
          f"imag_max={maximum_imag:.17g} "
          f"eigen_residual_max={maximum_residual:.17g}")


if __name__ == "__main__":
    main()
