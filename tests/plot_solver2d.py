"""Render a full-field M5 Stage A dump as four scientific SVG panels.

Matplotlib is optional; this script runs on Morgoth, never in the solver.
"""

import argparse
import csv
import pathlib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with args.input.open(encoding="utf-8") as stream:
        metadata = stream.readline().strip()
        if not metadata.startswith("# case="):
            raise ValueError("missing case metadata")
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("empty field")
    case = rows[0]["case"]
    n = int(rows[0]["n"])
    if len(rows) != n * n:
        raise ValueError("incomplete grid")
    panels = {name: np.full((n, n), np.nan) for name in ("rho", "p", "vx", "vy")}
    xs = np.full(n, np.nan)
    ys = np.full(n, np.nan)
    for row in rows:
        i, j = int(row["i"]), int(row["j"])
        if row["case"] != case or int(row["n"]) != n:
            raise ValueError("mixed cases")
        xs[i], ys[j] = float(row["x"]), float(row["y"])
        for name in panels:
            panels[name][j, i] = float(row[name])
    if any(not np.isfinite(data).all() for data in [xs, ys, *panels.values()]):
        raise ValueError("missing or nonfinite values")
    dx = (xs[-1] - xs[0]) / (n - 1)
    dy = (ys[-1] - ys[0]) / (n - 1)
    extent = (xs[0] - dx / 2, xs[-1] + dx / 2,
              ys[0] - dy / 2, ys[-1] + dy / 2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, (name, data) in zip(axes.flat, panels.items()):
        image = ax.imshow(data, origin="lower", extent=extent,
                          interpolation="nearest", cmap="viridis", aspect="equal")
        ax.set(title=name, xlabel="x", ylabel="y")
        fig.colorbar(image, ax=ax)
    fig.suptitle(f"Lich M5 2D {case}, N={n}, " + metadata[2:])
    fig.savefig(args.output, format="svg")
    plt.close(fig)
    print(f"M5 2D plot={args.output} case={case} n={n}")


if __name__ == "__main__":
    main()
