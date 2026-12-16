#!/usr/bin/env python3
"""Independent exact 1D SRHD blast reference and cell-average L1 checks.

Marti & Muller (2003), Living Reviews in Relativity 6:7, section 2.3,
equations (17), (23)-(30), and section 6.2/Table 7. This is an independent
Python calculation, not a translation of the review's RIEMANN source.
Only the zero-initial-velocity, left-rarefaction/right-shock gamma-law pattern
of the two specified blast fixtures is supported. Natural units c=1.
"""

import csv
import math
import sys
from pathlib import Path


GAMMA = 5.0 / 3.0
LEFT = {1: (10.0, 13.33), 2: (1.0, 1000.0)}
RIGHT = {1: (1.0, 1e-6), 2: (1.0, 0.01)}
N_VALUES = (200, 400, 800)
NODES = (-0.8611363115940526, -0.3399810435848563,
         0.3399810435848563, 0.8611363115940526)
WEIGHTS = (0.3478548451374538, 0.6521451548625461,
           0.6521451548625461, 0.3478548451374538)


def sound_speed(rho, pressure):
    h = 1.0 + GAMMA * pressure / ((GAMMA - 1.0) * rho)
    return math.sqrt(GAMMA * pressure / (rho * h))


class ExactBlast:
    def __init__(self, problem):
        self.problem = problem
        self.rho_l, self.p_l = LEFT[problem]
        self.rho_r, self.p_r = RIGHT[problem]
        self.cs_l = sound_speed(self.rho_l, self.p_l)
        lo, hi = self.p_r, self.p_l
        for _ in range(110):
            mid = (lo + hi) / 2.0
            if self.rare_velocity(mid) > self.shock_state(mid)[1]:
                lo = mid
            else:
                hi = mid
        self.p_star = (lo + hi) / 2.0
        self.v_star = self.rare_velocity(self.p_star)
        self.rho_l_star = self.rare_density(self.p_star)
        self.rho_r_star = self.shock_state(self.p_star)[0]
        self.head = -self.cs_l
        cs_star = sound_speed(self.rho_l_star, self.p_star)
        self.tail = (self.v_star - cs_star) / (1.0 - self.v_star * cs_star)
        self.contact = self.v_star
        d_star = self.rho_r_star / math.sqrt(1.0 - self.v_star**2)
        self.shock = d_star * self.v_star / (d_star - self.rho_r)
        if not self.head < self.tail < self.contact < self.shock < 1.0:
            raise ValueError("invalid exact wave ordering")

    def rare_density(self, pressure):
        return self.rho_l * (pressure / self.p_l) ** (1.0 / GAMMA)

    def rare_velocity(self, pressure):
        c = sound_speed(self.rare_density(pressure), pressure)
        a = math.sqrt(GAMMA - 1.0)
        invariant = (math.log((a + self.cs_l) / (a - self.cs_l)) -
                     math.log((a + c) / (a - c))) / a
        return math.tanh(invariant)

    def shock_state(self, pressure):
        dp = pressure - self.p_r
        h_r = 1.0 + GAMMA * self.p_r / ((GAMMA - 1.0) * self.rho_r)
        a = GAMMA / (GAMMA - 1.0)
        # Taub adiabat in x=1/rho, using the cancellation-safe positive root.
        qa = a * pressure * (a * pressure - dp)
        qb = 2.0 * a * pressure - dp
        qc = 1.0 - h_r * h_r - h_r * dp / self.rho_r
        x = -2.0 * qc / (qb + math.sqrt(qb * qb - 4.0 * qa * qc))
        rho = 1.0 / x
        e = rho + pressure / (GAMMA - 1.0)
        e_r = self.rho_r + self.p_r / (GAMMA - 1.0)
        velocity = math.sqrt(dp * (e - e_r) /
                             ((e_r + pressure) * (e + self.p_r)))
        return rho, velocity

    def rare_lambda(self, pressure):
        v = self.rare_velocity(pressure)
        c = sound_speed(self.rare_density(pressure), pressure)
        return (v - c) / (1.0 - v * c)

    def primitive(self, x, time=0.4):
        xi = (x - 0.5) / time
        if xi <= self.head:
            return self.rho_l, 0.0, self.p_l
        if xi < self.tail:
            lo, hi = self.p_star, self.p_l
            for _ in range(75):
                mid = (lo + hi) / 2.0
                if self.rare_lambda(mid) > xi:
                    lo = mid
                else:
                    hi = mid
            p = (lo + hi) / 2.0
            return self.rare_density(p), self.rare_velocity(p), p
        if xi < self.contact:
            return self.rho_l_star, self.v_star, self.p_star
        if xi < self.shock:
            return self.rho_r_star, self.v_star, self.p_star
        return self.rho_r, 0.0, self.p_r

    def cell_average(self, index, n, time=0.4):
        left, right = index / n, (index + 1) / n
        cuts = [left] + sorted(0.5 + time * speed for speed in
                               (self.head, self.tail, self.contact, self.shock)
                               if left < 0.5 + time * speed < right) + [right]
        total = [0.0, 0.0, 0.0]
        for a, b in zip(cuts[:-1], cuts[1:]):
            center, half = (a + b) / 2.0, (b - a) / 2.0
            for node, weight in zip(NODES, WEIGHTS):
                values = self.primitive(center + half * node, time)
                for j in range(3):
                    total[j] += half * weight * values[j]
        return tuple(value * n for value in total)


def read_profile(path, n):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["x", "rho", "vx", "vy", "vz", "p",
                                 "D", "Sx", "Sy", "Sz", "tau"]:
            raise ValueError(f"{path}: unexpected CSV header")
        rows = list(reader)
    if len(rows) != n:
        raise ValueError(f"{path}: expected {n} rows, found {len(rows)}")
    values = []
    for i, row in enumerate(rows):
        data = {name: float(value) for name, value in row.items()}
        if not all(math.isfinite(value) for value in data.values()):
            raise ValueError(f"{path}: nonfinite row {i}")
        if abs(data["x"] - (i + 0.5) / n) > 1e-12:
            raise ValueError(f"{path}: unexpected coordinate at row {i}")
        values.append(data)
    return values


def main():
    if len(sys.argv) != 7:
        raise ValueError("usage: verify_shock_profiles.py P1_N200 P1_N400 P1_N800 "
                         "P2_N200 P2_N400 P2_N800")
    all_passed = True
    for problem in (1, 2):
        exact = ExactBlast(problem)
        expected_velocity = 0.72 if problem == 1 else 0.960
        expected_shock = 0.83 if problem == 1 else 0.986
        expected_compression = 5.07 if problem == 1 else 10.75
        reference_ok = (abs(exact.v_star - expected_velocity) <= 0.02 and
                        abs(exact.shock - expected_shock) <= 0.02 and
                        abs(exact.rho_r_star / exact.rho_r - expected_compression) <= 0.5)
        all_passed &= reference_ok
        print(f"exact problem={problem} p_star={exact.p_star:.17g} "
              f"v_star={exact.v_star:.17g} shock_speed={exact.shock:.17g} "
              f"compression={exact.rho_r_star / exact.rho_r:.17g} "
              f"rho_l_star={exact.rho_l_star:.17g} "
              f"rho_r_star={exact.rho_r_star:.17g} "
              f"published_features={'PASS' if reference_ok else 'FAIL'}")
        errors = []
        for k, n in enumerate(N_VALUES):
            rows = read_profile(Path(sys.argv[1 + (problem - 1) * 3 + k]), n)
            l1 = [0.0, 0.0, 0.0]
            for i, row in enumerate(rows):
                reference = exact.cell_average(i, n)
                for j, field in enumerate(("rho", "vx", "p")):
                    l1[j] += abs(row[field] - reference[j]) / n
            errors.append(l1)
            print(f"V03 exact_profile problem={problem} n={n} "
                  f"l1_rho={l1[0]:.17g} l1_vx={l1[1]:.17g} "
                  f"l1_p={l1[2]:.17g}")
        decreasing = all(errors[k + 1][j] < errors[k][j]
                         for k in (0, 1) for j in range(3))
        all_passed &= decreasing
        print(f"V03 exact_profile problem={problem} decreasing_all_fields="
              f"{'PASS' if decreasing else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ZeroDivisionError) as error:
        raise SystemExit(str(error)) from error
