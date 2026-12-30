"""B3: blast problem 1 with constant shift against the exact Riemann solution.

With X = x - beta0 t the profile at time t is the Minkowski one moved by
-beta0 t (R38 section 5.1). The exact solution is that of
verify_shock_profiles.py; lapse and spatial metric are one, so v^x is unchanged.
"""

import math
import pathlib
import sys

from verify_shock_profiles import ExactBlast

SIZES = (200, 400, 800)
SHIFT, TIME, RATIO = 0.4, 0.4, 1.25
FIELDS = ("rho", "vx", "p")


def read(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    meta = dict(part.split("=", 1) for part in lines[0][2:].split())
    if meta["case"] != "shifted_blast1" or lines[1] != "x,rho,vx,p":
        raise ValueError(f"{path}: unexpected header")
    n, beta0, time = int(meta["n"]), float(meta["beta0"]), float(meta["time"])
    rows = [tuple(map(float, line.split(","))) for line in lines[2:]]
    if len(rows) != n or time != TIME:
        raise ValueError(f"{path}: wrong row count or time")
    for i, row in enumerate(rows):
        if not all(map(math.isfinite, row)) or abs(row[0] - (i + 0.5) / n) > 1e-12:
            raise ValueError(f"{path}: invalid row {i}")
    return n, beta0, rows, meta


def l1(exact, n, rows, beta0):
    """Mean error against cell averages over [X, X+dX] + beta0 t."""
    total = [0.0, 0.0, 0.0]
    for i, row in enumerate(rows):
        reference = exact.cell_average(i + beta0 * TIME * n, n, TIME)
        for f in range(3):
            total[f] += abs(row[f + 1] - reference[f]) / n
    return total


def main():
    exact = ExactBlast(1)
    data = {}
    for path in sys.argv[1:]:
        n, beta0, rows, meta = read(path)
        data[n, beta0] = rows
        print(f"M7B B3 profile n={n} beta0={beta0} steps={meta['steps']} "
              f"budget={meta['budget']}")
    if set(data) != {(n, b) for n in SIZES for b in (0.0, SHIFT)}:
        raise ValueError("need n=200,400,800 with beta0=0 and 0.4")
    ok, previous, control_fails = True, {}, True
    for n in SIZES:
        base = l1(exact, n, data[n, 0.0], 0.0)
        moved = l1(exact, n, data[n, SHIFT], SHIFT)
        # Control: the same data against the profile without translation.
        control = l1(exact, n, data[n, SHIFT], 0.0)
        for f, field in enumerate(FIELDS):
            ratio = moved[f] / base[f]
            passed = ratio <= RATIO and moved[f] < previous.get(field, math.inf)
            control_fails &= control[f] / base[f] > RATIO
            previous[field] = moved[f]
            ok &= passed
            print(f"M7B B3 n={n} field={field} l1_unshifted={base[f]:.17g} "
                  f"l1_shifted={moved[f]:.17g} ratio={ratio:.6g} "
                  f"control_ratio={control[f] / base[f]:.6g} "
                  f"result={'PASS' if passed else 'FAIL'}")
    print(f"M7B B3 control_without_translation_fails="
          f"{'PASS' if control_fails else 'FAIL'}")
    ok &= control_fails
    print(f"M7B B3 OVERALL={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, IndexError) as error:
        raise SystemExit(f"M7B B3 FAIL: {error}") from error
