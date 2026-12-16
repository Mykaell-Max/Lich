#!/usr/bin/env python3
"""Plot M3 N=800 blast CSV against the independent exact solution."""

import sys
from pathlib import Path

from verify_shock_profiles import ExactBlast, read_profile


def main():
    if len(sys.argv) != 4:
        raise ValueError("usage: plot_shock_profiles.py PROBLEM PROFILE.csv OUTPUT.svg")
    problem = int(sys.argv[1])
    if problem not in (1, 2):
        raise ValueError("problem must be 1 or 2")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_profile(Path(sys.argv[2]), 800)
    exact = ExactBlast(problem)
    x_reference = [i / 4000 for i in range(4001)]
    reference = [exact.primitive(x) for x in x_reference]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    for axis, (name, j) in zip(axes, (("rho", 0), ("vx", 1), ("p", 2))):
        axis.plot(x_reference, [values[j] for values in reference],
                  "k-", linewidth=1.5, label="Exact Riemann")
        axis.plot([row["x"] for row in rows], [row[name] for row in rows],
                  ".", markersize=2, label="Lich HLLE/Euler, N=800")
        axis.set_ylabel(name)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlabel("x, c=1")
    fig.suptitle(f"SRHD blast {problem}, gamma=5/3, t=0.4")
    fig.tight_layout()
    fig.savefig(sys.argv[3], format="svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
