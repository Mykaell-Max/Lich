#!/usr/bin/env python3
"""Compare all deterministic Stage A local fields, including recovery and sources."""

import math
import sys


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if not parts or parts[0] != "fixture":
                continue
            identifier = int(parts[1])
            if identifier in rows:
                raise ValueError(f"duplicate fixture {identifier} in {path}")
            rows[identifier] = [float(value) for value in parts[2:]]
    if sorted(rows) != list(range(262)):
        raise ValueError(f"expected fixtures 0..261 in {path}")
    return rows


def category(index):
    if index < 8:
        return "status_iterations_residual"
    if index < 13:
        return "conserved"
    if index < 18:
        return "recovered"
    if index < 23:
        return "source"
    if index < 39:
        return "stress_energy"
    offset = (index - 39) % 10
    if offset < 2:
        return "directional_status"
    if offset < 7:
        return "flux"
    return "speeds"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_grhd_backends.py cpu.txt cuda.txt")
    cpu, cuda = read(sys.argv[1]), read(sys.argv[2])
    maximum = {}
    iteration_difference = 0
    for identifier in cpu:
        a, b = cpu[identifier], cuda[identifier]
        if len(a) != 69 or len(b) != 69:
            raise ValueError(f"field count fixture={identifier}: {len(a)}, {len(b)}")
        for index, (left, right) in enumerate(zip(a, b)):
            if not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError(f"nonfinite fixture={identifier} field={index}")
            label = category(index)
            # Status codes are exact. Bisection may stagnate one iteration
            # earlier on a backend while yielding numerically equal states.
            exact = index < 6 or (index >= 39 and (index-39)%10 < 2)
            if exact and left != right:
                raise ValueError(f"status mismatch fixture={identifier} field={index}")
            if index == 6:
                iteration_difference = max(iteration_difference,abs(left-right))
                continue
            error = abs(left-right)/max(1.0, abs(left), abs(right))
            maximum[label] = max(maximum.get(label, 0.0), error)
            if error > 1e-10:
                raise ValueError(
                    f"CPU/CUDA disagreement fixture={identifier} field={index} "
                    f"category={label} scaled_error={error:.17g}"
                )
    print(f"M7 Stage A CPU/CUDA result=PASS fixtures={len(cpu)}")
    print(f"recovery_iteration_max_difference={iteration_difference:.0f}")
    for label in sorted(maximum):
        print(f"{label} max_scaled_difference={maximum[label]:.17g}")


if __name__ == "__main__":
    main()
