#!/usr/bin/env python3
"""Compare M3 and M4 blast profiles with the independent M3 exact solution.

Inputs are ordered by method, problem, then N=200,400,800. All profile
columns contain primitives recovered from numerical conserved cell averages;
the exact comparison integrates primitive variables over each cell.
"""

import sys
from pathlib import Path

from verify_shock_profiles import ExactBlast, N_VALUES, read_profile


FIELDS = ("rho", "vx", "p")


def shock_location(rows):
    candidates = ((rows[i]["p"] - rows[i - 1]["p"], rows[i]["x"])
                  for i in range(1, len(rows)) if rows[i]["x"] > 0.65)
    return min(candidates)[1]


def main():
    if len(sys.argv) != 13:
        raise ValueError("usage: verify_m4_profiles.py "
                         "FIRST_P1_N200 FIRST_P1_N400 FIRST_P1_N800 "
                         "FIRST_P2_N200 FIRST_P2_N400 FIRST_P2_N800 "
                         "PLM_P1_N200 PLM_P1_N400 PLM_P1_N800 "
                         "PLM_P2_N200 PLM_P2_N400 PLM_P2_N800")
    profiles = {}
    for method_index, method in enumerate(("first", "plm")):
        for problem in (1, 2):
            for resolution_index, n in enumerate(N_VALUES):
                argument = 1 + method_index * 6 + (problem - 1) * 3 + resolution_index
                profiles[method, problem, n] = read_profile(Path(sys.argv[argument]), n)

    passed = True
    for problem in (1, 2):
        exact = ExactBlast(problem)
        expected_velocity = 0.72 if problem == 1 else 0.960
        expected_shock = 0.83 if problem == 1 else 0.986
        expected_compression = 5.07 if problem == 1 else 10.75
        reference_ok = (abs(exact.v_star - expected_velocity) <= 0.02 and
                        abs(exact.shock - expected_shock) <= 0.02 and
                        abs(exact.rho_r_star / exact.rho_r - expected_compression) <= 0.5)
        print(f"M4 exact problem={problem} rho_r_star={exact.rho_r_star:.17g} "
              f"shock_x={0.5 + 0.4 * exact.shock:.17g} "
              f"published_features={'PASS' if reference_ok else 'FAIL'}")
        passed &= reference_ok
        errors = {method: {} for method in ("first", "plm")}
        for n in N_VALUES:
            expected = [exact.cell_average(i, n) for i in range(n)]
            for method in ("first", "plm"):
                rows = profiles[method, problem, n]
                error = [sum(abs(row[field] - expected[i][j]) for i, row in enumerate(rows)) / n
                         for j, field in enumerate(FIELDS)]
                errors[method][n] = error
                shock_x = shock_location(rows)
                shell_velocity = max(row["vx"] for row in rows if row["x"] > 0.6)
                peak = max(row["rho"] for row in rows if row["x"] > 0.6)
                print(f"M4 V03 problem={problem} method={method} n={n} "
                      f"l1_rho={error[0]:.17g} l1_vx={error[1]:.17g} "
                      f"l1_p={error[2]:.17g} shock_x={shock_x:.17g} "
                      f"shock_abs_error={abs(shock_x - (0.5 + 0.4 * exact.shock)):.17g} "
                      f"shell_velocity={shell_velocity:.17g} "
                      f"shell_velocity_abs_error={abs(shell_velocity - exact.v_star):.17g} "
                      f"peak_rho={peak:.17g} peak_fraction={peak / exact.rho_r_star:.17g}")
        decreasing = all(errors["plm"][b][j] < errors["plm"][a][j]
                         for a, b in zip(N_VALUES[:-1], N_VALUES[1:])
                         for j in range(3))
        no_worse = all(errors["plm"][800][j] <= errors["first"][800][j]
                       for j in range(3))
        density_improved = errors["plm"][800][0] <= 0.95 * errors["first"][800][0]
        print(f"M4 V03 problem={problem} decreasing_all_fields="
              f"{'PASS' if decreasing else 'FAIL'} n800_no_worse="
              f"{'PASS' if no_worse else 'FAIL'} n800_rho_5pct="
              f"{'PASS' if density_improved else 'FAIL'} "
              f"rho_l1_ratio={errors['plm'][800][0] / errors['first'][800][0]:.17g}")
        passed &= decreasing and no_worse and density_improved
        if problem == 2:
            first_peak = max(row["rho"] for row in profiles["first", 2, 800]
                             if row["x"] > 0.6)
            plm_peak = max(row["rho"] for row in profiles["plm", 2, 800]
                           if row["x"] > 0.6)
            shell_ok = plm_peak > first_peak and plm_peak >= 0.5 * exact.rho_r_star
            print(f"M4 V03 blast2_shell={'PASS' if shell_ok else 'FAIL'} "
                  f"first_peak={first_peak:.17g} plm_peak={plm_peak:.17g}")
            passed &= shell_ok
    print(f"M4 V03 exact_baseline_comparison={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ZeroDivisionError) as error:
        raise SystemExit(str(error)) from error
