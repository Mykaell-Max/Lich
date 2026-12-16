"""Comparable R17 first-octant cross sections with fixed per-field scales."""

import argparse
import csv
import math
import pathlib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sphere32", type=pathlib.Path)
    parser.add_argument("sphere64", type=pathlib.Path)
    parser.add_argument("output_dir", type=pathlib.Path)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import numpy as np

    def read(path, expected_n):
        with path.open(encoding="utf-8") as stream:
            metadata = dict(item.split("=", 1) for item in stream.readline()[2:].split())
            if (metadata.get("case") != "sphere" or int(metadata.get("nx", 0)) != expected_n or
                int(metadata.get("ny", 0)) != expected_n or int(metadata.get("nz", 0)) != expected_n):
                raise ValueError(f"{path}: wrong case/grid")
            if metadata.get("reconstruction") not in {"primitive_velocity", "spatial_four_velocity"}:
                raise ValueError(f"{path}: missing reconstruction mode")
            fields = {key: np.full((expected_n,) * 3, np.nan)
                      for key in ("rho", "p", "speed")}
            count = 0
            for row in csv.DictReader(stream):
                i, j, k = (int(row[key]) for key in ("i", "j", "k"))
                if not (0 <= i < expected_n and 0 <= j < expected_n and 0 <= k < expected_n):
                    raise ValueError(f"{path}: out-of-range index")
                if not np.isnan(fields["rho"][k, j, i]):
                    raise ValueError(f"{path}: duplicate index")
                fields["rho"][k, j, i] = float(row["rho"])
                fields["p"][k, j, i] = float(row["p"])
                fields["speed"][k, j, i] = math.sqrt(sum(float(row[v]) ** 2
                    for v in ("vx", "vy", "vz")))
                count += 1
        if count != expected_n ** 3 or not all(np.isfinite(a).all() for a in fields.values()):
            raise ValueError(f"{path}: incomplete or nonfinite grid")
        return fields, metadata["reconstruction"]

    fields32, mode32 = read(args.sphere32, 32)
    fields64, mode64 = read(args.sphere64, 64)
    if mode32 != mode64:
        raise ValueError("sphere plots require the same reconstruction mode")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("rho", "p", "speed"):
        low = min(float(fields32[name].min()), float(fields64[name].min()))
        high = max(float(fields32[name].max()), float(fields64[name].max()))
        if name == "p":
            if low <= 0:
                raise ValueError("nonpositive pressure for logarithmic scale")
            norm = LogNorm(vmin=low, vmax=high)
        else:
            norm = plt.Normalize(vmin=0 if name == "speed" else low, vmax=high)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
        for row_index, (n, fields) in enumerate(((32, fields32), (64, fields64))):
            cube = fields[name]
            slices = (cube[0, :, :], cube[:, 0, :], cube[:, :, 0])
            for col_index, (label, data) in enumerate(zip(("xy, z≈0", "xz, y≈0", "yz, x≈0"), slices)):
                ax = axes[row_index, col_index]
                image = ax.imshow(data, origin="lower", extent=(0, 1, 0, 1),
                                  interpolation="nearest", cmap="viridis", norm=norm)
                ax.set(title=f"N={n}: {label}", xlabel="first coordinate",
                       ylabel="second coordinate", aspect="equal")
        fig.colorbar(image, ax=axes, label=name)
        fig.suptitle(f"Lich M5 R17 sphere, {mode32}, t=0.4, {name}; common scale N32/N64")
        output = args.output_dir / f"sphere-{name}.svg"
        fig.savefig(output, format="svg")
        plt.close(fig)
        print(f"M5 3D plot={output} field={name} min={low:.17g} max={high:.17g}")


if __name__ == "__main__":
    main()
