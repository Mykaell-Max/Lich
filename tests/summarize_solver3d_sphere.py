"""Compact text profiles for the published R17 first-octant sphere fixture."""

import csv
import math
import pathlib
import sys


def read(path, expected_n):
    with pathlib.Path(path).open(encoding="utf-8") as stream:
        first = stream.readline()
        if not first.startswith("# "):
            raise ValueError(f"{path}: missing metadata")
        meta = dict(token.split("=", 1) for token in first[2:].split())
        if (meta.get("case") != "sphere" or
            any(int(meta.get(key, 0)) != expected_n for key in ("nx", "ny", "nz")) or
            meta.get("reconstruction") not in {"primitive_velocity", "spatial_four_velocity"}):
            raise ValueError(f"{path}: wrong sphere metadata")
        profile = {(axis, i): None for axis in range(3) for i in range(expected_n)}
        count = 0
        peak = 0.0
        for row in csv.DictReader(stream):
            i, j, k = (int(row[key]) for key in ("i", "j", "k"))
            if not all(0 <= value < expected_n for value in (i, j, k)):
                raise ValueError(f"{path}: out-of-range cell")
            rho, p = float(row["rho"]), float(row["p"])
            speed = math.sqrt(sum(float(row[v]) ** 2 for v in ("vx", "vy", "vz")))
            if not all(math.isfinite(value) for value in (rho, p, speed)):
                raise ValueError(f"{path}: nonfinite field")
            peak = max(peak, rho)
            for axis, coordinate, others in ((0, i, (j, k)), (1, j, (i, k)),
                                             (2, k, (i, j))):
                if others == (0, 0):
                    key = axis, coordinate
                    if profile[key] is not None:
                        raise ValueError(f"{path}: duplicate axis cell")
                    profile[key] = (rho, p, speed)
            count += 1
    if count != expected_n ** 3 or any(value is None for value in profile.values()):
        raise ValueError(f"{path}: incomplete sphere")
    return meta, peak, profile


def main(path32, path64):
    for n, path in ((32, path32), (64, path64)):
        meta, peak, profile = read(path, n)
        print(f"M5 R17 profile n={n} reconstruction={meta['reconstruction']} "
              f"time={meta['time']} steps={meta['steps']} peak_rho={peak:.17g}")
        for i in sorted({0, n // 8, n // 4, 3 * n // 8, n // 2,
                         5 * n // 8, 3 * n // 4, 7 * n // 8, n - 1}):
            for axis, name in enumerate("xyz"):
                rho, p, speed = profile[axis, i]
                print(f"axis={name} n={n} r={(i + 0.5) / n:.9g} "
                      f"rho={rho:.17g} p={p:.17g} speed={speed:.17g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: summarize_solver3d_sphere.py sphere32.csv sphere64.csv")
    try:
        main(sys.argv[1], sys.argv[2])
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"M5 R17 profile FAIL: {exc}") from exc
