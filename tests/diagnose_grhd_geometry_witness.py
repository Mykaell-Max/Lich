#!/usr/bin/env python3
"""Bounded binary64 representability probe for M7; diagnostic only.

The algebraic pressure at fixed rounded density/velocity is an existence
witness candidate, never a replacement for recovery from all five conserveds.
"""

import csv
import itertools
import math
import sys
from decimal import Decimal, localcontext

from audit_grhd_adaptive import parse
from diagnose_grhd_eos import dot_metric, exact, fp64_eos
from diagnose_grhd_geometry_contract import (
    LIMIT_EOS, STRESS_REENCODE, evaluate, recover_covariant, relative,
    reencode_python_fp64, round_exact, round_primitive,
)

ROOT_LIMIT = Decimal("1e-10")  # Existing adversarial diagnostic, not a new gate.


def neighbor(value, offset):
    if offset < 0:
        return math.nextafter(value, -math.inf)
    if offset > 0:
        return math.nextafter(value, math.inf)
    return value


def fixed_density_velocity_pressure(row, rho_fp64, v_fp64, g, sqrt_gamma,
                                    bar, gamma):
    rho = Decimal.from_float(rho_fp64)
    v = [Decimal.from_float(value) for value in v_fp64]
    v2 = dot_metric(g, v)
    if not (rho > 0 and 0 <= v2 < 1):
        return None
    W = 1 / (1-v2).sqrt()
    W2minus1 = W*W*v2
    Wminus1 = W2minus1/(W+1)
    D = bar[0]/sqrt_gamma
    tau = bar[4]/sqrt_gamma
    A = (gamma-1)*rho/(D*W)
    pressure = A*(tau-D*Wminus1)/(1+A*W2minus1)
    if not pressure > 0:
        return None
    pressure_fp64 = float(pressure)
    if not (math.isfinite(pressure_fp64) and pressure_fp64 > 0):
        return None
    return (rho_fp64, v_fp64, pressure_fp64)


def measure(row, state_fp64, root, g, sqrt_gamma, bar, gamma):
    state = round_exact(state_fp64)
    eos, reencode, _, physical = evaluate(
        row, state, g, sqrt_gamma, bar, gamma)
    fp_eos, _, _ = fp64_eos(row, True, state_fp64)
    fp_reencode, _ = reencode_python_fp64(
        state_fp64, g, sqrt_gamma, bar, gamma)
    pressure_error = relative(state[2], root)
    return {
        "rho": state[0], "vx": state[1][0], "vy": state[1][1],
        "vz": state[1][2], "p": state[2],
        "physical": physical, "eos_high": eos,
        "reencode_high": reencode, "eos_python_fp64_stable": fp_eos,
        "reencode_python_fp64": fp_reencode,
        "pressure_root_relative": pressure_error,
        "eos_reencode_high": physical and eos <= LIMIT_EOS and
            reencode <= STRESS_REENCODE,
        "eos_reencode_python_fp64_stable": physical and
            Decimal.from_float(fp_eos) <= LIMIT_EOS and
            fp_reencode <= STRESS_REENCODE,
        "root_relative_gate": pressure_error <= ROOT_LIMIT,
    }


def inspect(row):
    g = [[exact(row[f"g{i}{j}"]) for j in range(3)] for i in range(3)]
    sqrt_gamma = exact(row["sqrtgamma"])
    gamma = exact(row["Gamma"])
    bar = [exact(row["UbarD"])] + [exact(row[f"UbarS{i}"])
                                    for i in range(3)] + [exact(row["UbarTau"])]
    root = recover_covariant(bar, sqrt_gamma, gamma, g)
    rounded = round_primitive(root)
    baseline = measure(row, rounded, root["p"], g, sqrt_gamma, bar, gamma)
    if baseline["eos_reencode_high"]:
        return None

    tested = []
    for offsets in itertools.product((-1, 0, 1), repeat=4):
        rho = neighbor(rounded[0], offsets[0])
        velocity = [neighbor(rounded[1][i], offsets[i+1]) for i in range(3)]
        candidate = fixed_density_velocity_pressure(
            row, rho, velocity, g, sqrt_gamma, bar, gamma)
        if candidate is None:
            continue
        result = measure(row, candidate, root["p"], g, sqrt_gamma, bar, gamma)
        result["offsets"] = ",".join(str(value) for value in offsets)
        tested.append(result)
    if not tested:
        raise ValueError(f"no positive-pressure candidates for fixture {row['id']}")
    good = [item for item in tested if item["eos_reencode_high"]]
    fp_good = [item for item in tested
               if item["eos_reencode_python_fp64_stable"]]
    selected = (min(good, key=lambda item: item["pressure_root_relative"])
                if good else min(tested, key=lambda item: item["eos_high"]))
    selected_fp = (min(fp_good, key=lambda item: item["pressure_root_relative"])
                   if fp_good else min(tested,
                                       key=lambda item: item["eos_python_fp64_stable"]))
    only_pressure = next((item for item in tested
                          if item["offsets"] == "0,0,0,0"), None)
    return {
        "id": int(row["id"]), "baseline_eos_high": baseline["eos_high"],
        "baseline_reencode_high": baseline["reencode_high"],
        "baseline_root_relative": baseline["pressure_root_relative"],
        "pressure_only_eos_high": (only_pressure["eos_high"] if only_pressure
                                   else Decimal("Infinity")),
        "pressure_only_reencode_high": (only_pressure["reencode_high"]
                                        if only_pressure else Decimal("Infinity")),
        "pressure_only_root_relative": (only_pressure["pressure_root_relative"]
                                        if only_pressure else Decimal("Infinity")),
        "pressure_only_eos_reencode": (only_pressure["eos_reencode_high"]
                                       if only_pressure else False),
        "candidates_valid": len(tested), "candidates_eos_reencode": len(good),
        "candidates_python_fp64_stable": len(fp_good),
        "candidates_all_three": sum(item["eos_reencode_high"] and
                                    item["root_relative_gate"] for item in tested),
        "candidates_fp64_and_root": sum(
            item["eos_reencode_python_fp64_stable"] and item["root_relative_gate"]
            for item in tested),
        "candidates_all_four": sum(
            item["eos_reencode_high"] and
            item["eos_reencode_python_fp64_stable"] and
            item["root_relative_gate"] for item in tested),
        "best_fp_offsets": selected_fp["offsets"],
        "best_fp_eos": selected_fp["eos_python_fp64_stable"],
        "best_fp_root_relative": selected_fp["pressure_root_relative"],
        "best_fp_high_eos": selected_fp["eos_high"],
        "best_fp_reencode": selected_fp["reencode_high"],
        "best_offsets": selected["offsets"],
        "best_rho": selected["rho"], "best_vx": selected["vx"],
        "best_vy": selected["vy"], "best_vz": selected["vz"],
        "best_p": selected["p"],
        "best_eos_high": selected["eos_high"],
        "best_reencode_high": selected["reencode_high"],
        "best_eos_python_fp64_stable": selected["eos_python_fp64_stable"],
        "best_reencode_python_fp64": selected["reencode_python_fp64"],
        "best_root_relative": selected["pressure_root_relative"],
        "best_eos_reencode_high": selected["eos_reencode_high"],
        "best_eos_reencode_python_fp64_stable":
            selected["eos_reencode_python_fp64_stable"],
        "best_root_relative_gate": selected["root_relative_gate"],
    }


def summarize(label, rows, path):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"M7 witness source={label} failed_rounded={len(rows)} details={path}")
    for key in ("pressure_only_eos_reencode", "best_eos_reencode_high",
                "best_eos_reencode_python_fp64_stable", "best_root_relative_gate"):
        passed = sum(bool(row[key]) for row in rows)
        print(f"M7 witness source={label} criterion={key} pass={passed}/{len(rows)}")
    print(f"M7 witness source={label} criterion=three_way_pass "
          f"count={sum(row['candidates_all_three'] > 0 for row in rows)}/{len(rows)}")
    for key in ("candidates_python_fp64_stable", "candidates_fp64_and_root",
                "candidates_all_four"):
        print(f"M7 witness source={label} criterion={key}_exists "
              f"count={sum(row[key] > 0 for row in rows)}/{len(rows)}")
    for key in ("baseline_eos_high", "pressure_only_root_relative",
                "best_eos_high", "best_reencode_high",
                "best_eos_python_fp64_stable", "best_root_relative",
                "best_fp_eos", "best_fp_root_relative"):
        worst = max(rows, key=lambda item: item[key])
        print(f"M7 witness source={label} metric={key} "
              f"maximum={worst[key]:.9e} id={worst['id']}")
    for row in rows:
        print(f"M7 witness source={label} id={row['id']} "
              f"candidates={row['candidates_valid']} "
              f"eos_reencode={row['candidates_eos_reencode']} "
              f"all_three={row['candidates_all_three']} "
              f"fp64_stable={row['candidates_python_fp64_stable']} "
              f"all_four={row['candidates_all_four']} "
              f"pressure_only_eos={row['pressure_only_eos_high']:.9e} "
              f"pressure_only_root={row['pressure_only_root_relative']:.9e} "
              f"best_offsets={row['best_offsets']} "
              f"best_eos={row['best_eos_high']:.9e} "
              f"best_reencode={row['best_reencode_high']:.9e} "
              f"best_root={row['best_root_relative']:.9e} "
              f"best_python_fp64_stable_eos={row['best_eos_python_fp64_stable']:.9e} "
              f"best_fp_offsets={row['best_fp_offsets']} "
              f"best_fp_eos={row['best_fp_eos']:.9e} "
              f"best_fp_root={row['best_fp_root_relative']:.9e}")


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: diagnose_grhd_geometry_witness.py CPU_STUDY CUDA_STUDY CPU_CSV CUDA_CSV")
    with localcontext() as context:
        context.prec = 130
        for label, source, destination in (
                ("cpu", sys.argv[1], sys.argv[3]),
                ("cuda", sys.argv[2], sys.argv[4])):
            inputs = parse(source)
            rows = [result for index in range(358)
                    if (result := inspect(inputs[index])) is not None]
            if not rows:
                raise ValueError(f"no failing rounded fixtures for {label}")
            summarize(label, rows, destination)
    print("M7 witness result=DIAGNOSTIC_ONLY STAGE_A=BLOCKED "
          "PRODUCTION_METHOD=UNSELECTED IMPOSSIBILITY=NOT_ESTABLISHED")


if __name__ == "__main__":
    main()
