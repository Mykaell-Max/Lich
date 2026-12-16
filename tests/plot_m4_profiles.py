#!/usr/bin/env python3
"""Plot exact, first-order and PLM N=800 blast profiles for M4 review."""

import sys
from pathlib import Path

from verify_shock_profiles import ExactBlast, read_profile


def main():
    if len(sys.argv) != 5:
        raise ValueError("usage: plot_m4_profiles.py PROBLEM FIRST.csv PLM.csv OUTPUT.svg")
    problem = int(sys.argv[1])
    if problem not in (1, 2):
        raise ValueError("problem must be 1 or 2")
    first = read_profile(Path(sys.argv[2]), 800)
    plm = read_profile(Path(sys.argv[3]), 800)
    exact = ExactBlast(problem)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_reference = [i / 4000 for i in range(4001)]
    reference = [exact.primitive(x) for x in x_reference]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    for axis, (field, j) in zip(axes, (("rho", 0), ("vx", 1), ("p", 2))):
        axis.plot(x_reference, [value[j] for value in reference],
                  color="black", linewidth=1.5, label="Exact Riemann")
        axis.plot([row["x"] for row in first], [row[field] for row in first],
                  ".", markersize=2, label="M3 HLLE/Euler")
        axis.plot([row["x"] for row in plm], [row[field] for row in plm],
                  ".", markersize=2, label="M4 PLM/SSPRK2")
        axis.set_ylabel(field)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlabel("x, c=1")
    fig.suptitle(f"SRHD blast {problem}, gamma=5/3, t=0.4, N=800")
    fig.tight_layout()
    fig.savefig(sys.argv[4], format="svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
