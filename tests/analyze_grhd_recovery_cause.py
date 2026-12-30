#!/usr/bin/env python3
"""Diagnostic only (D056 follow-up): inspect existing ablation outputs.

Measures (1) which fields differ between production and its replica, and
(2) how much of stored tau the rounded sum D+tau actually discards. Exact
differences use rational arithmetic; no recovery or verdict is recomputed.
"""
import csv
import math
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

FIELDS = ("rho", "v0", "v1", "v2", "p")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_recovered(path):
    methods = {}
    for line in path.read_text().splitlines():
        words = line.split()
        require(len(words) == 7, f"row in {path}")
        method = words[1].rsplit("_", 1)[0]
        rows = methods.setdefault(method, {})
        require(int(words[0]) not in rows, f"duplicate row in {path}")
        rows[int(words[0])] = tuple(float.fromhex(x) for x in words[2:])
    return methods


def compare(label, a, b):
    require(a.keys() == b.keys(), f"same states: {label}")
    differs = [0]*5
    largest = [0.0]*5
    identical = 0
    for i, x in a.items():
        y = b[i]
        identical += x == y
        for n in range(5):
            if x[n] != y[n]:
                differs[n] += 1
                size = max(abs(x[n]), abs(y[n]))
                largest[n] = max(largest[n], abs(x[n]-y[n])/size)
    text = " ".join(f"{name}:{count}:{value:.3e}" for name, count, value
                    in zip(FIELDS, differs, largest))
    print(f"M7 followup {label} identical={identical}/{len(a)} "
          f"field:differs:max_relative {text}")


def analyze(folder, sample):
    backends = {name: read_recovered(folder/f"{sample}-{name}.txt")
                for name in ("openmp", "cuda")}
    for name, methods in backends.items():
        compare(f"sample={sample} prod_vs_replica backend={name}",
                methods["prod"], methods["replica"])
    for method in ("prod", "regrouped", "tau_inv"):
        compare(f"sample={sample} openmp_vs_cuda method={method}",
                backends["openmp"][method], backends["cuda"][method])

    with (folder/f"{sample}-cause.csv").open(newline="") as stream:
        rows = {int(row["id"]): row for row in csv.DictReader(stream)}
    same_pass = sum(r["prod_pass"] == r["replica_pass"] for r in rows.values())
    same_error = sum(r["prod_error"] == r["replica_error"] for r in rows.values())
    print(f"M7 followup sample={sample} certified prod_vs_replica "
          f"same_pass={same_pass}/{len(rows)} same_error={same_error}/{len(rows)}")

    groups = {"all": [], "avoidable": [], "exposed": []}
    for line in (folder/f"{sample}-states.txt").read_text().splitlines():
        words = line.split()
        i = int(words[0])
        if i not in rows:
            continue
        gamma, root_g, mass = (float.fromhex(x) for x in words[1:4])
        D, tau = mass/root_g, float.fromhex(words[7])/root_g
        total = D+tau
        lost = abs(Fraction(D)+Fraction(tau)-Fraction(total))
        pressure = backends["openmp"]["tau_inv"][i][4]
        half_ulp = Fraction(math.ulp(total))/2
        # At rest delta p=(Gamma-1) delta tau; used only as a scale estimate.
        entry = (float(lost/half_ulp), float(lost/Fraction(tau)),
                 float((Fraction(gamma)-1)*lost/Fraction(pressure)),
                 float((Fraction(gamma)-1)*half_ulp/Fraction(pressure)))
        groups["all"].append(entry)
        safe = float(rows[i]["cond"]) <= 1e-10
        if safe and rows[i]["prod_pass"] == "0":
            groups["avoidable"].append(entry)
        if safe and float(rows[i]["energy"]) > 1e-8:
            groups["exposed"].append(entry)
    for name, entries in groups.items():
        if not entries:
            print(f"M7 followup sample={sample} group={name} n=0")
            continue
        columns = list(zip(*entries))
        zero = sum(x == 0.0 for x in columns[0])
        labels = ("lost/half_ulp_sum", "lost/tau", "lost_effect_on_p",
                  "half_ulp_effect_on_p")
        text = " ".join(f"{label}:median={median(c):.3e}:max={max(c):.3e}"
                        for label, c in zip(labels, columns))
        print(f"M7 followup sample={sample} group={name} n={len(entries)} "
              f"nothing_lost={zero} {text}")


def main():
    require(len(sys.argv) == 2, "usage: analyze_grhd_recovery_cause.py DIRECTORY")
    for sample in ("known", "fresh"):
        analyze(Path(sys.argv[1]), sample)


if __name__ == "__main__":
    main()
