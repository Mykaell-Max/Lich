"""Check and summarize the paired real-solver M5 Stage B timings."""

import math
import pathlib
import sys


def fields(line):
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def read(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    blocks = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith("M5 3D benchmark "):
            raise ValueError(f"{path}: unexpected line {index + 1}")
        meta = fields(line)
        n = int(meta["n"])
        if n not in (16, 32, 64) or n in blocks:
            raise ValueError(f"{path}: wrong or repeated size")
        trials = int(meta["trials"])
        steps = int(meta["steps_per_trial"])
        cells = int(meta["cells"])
        allocation = int(meta["allocation_bytes"])
        if trials != 5 or steps != 5 or cells != n ** 3 or allocation <= 0:
            raise ValueError(f"{path}: incorrect benchmark work or memory")
        extent = tuple(map(int, meta["extents"].split(",")))
        stride = tuple(map(int, meta["strides"].split(",")))
        if extent != (n + 2,) * 3 or stride[-1] != 1 or not all(s > 0 for s in stride):
            raise ValueError(f"{path}: unexpected layout")
        if meta["timing"] != "solver_advance_host_inclusive":
            raise ValueError(f"{path}: timing protocol mismatch")
        if meta["reconstruction"] not in {"primitive_velocity", "spatial_four_velocity"}:
            raise ValueError(f"{path}: invalid reconstruction")
        times = []
        for trial in range(trials):
            index += 1
            row = fields(lines[index])
            if int(row["trial"]) != trial:
                raise ValueError(f"{path}: missing trial")
            seconds = float(row["seconds"])
            mcups = float(row["mcups"])
            if not (math.isfinite(seconds) and seconds > 0 and
                    math.isclose(mcups, cells * steps / seconds / 1e6, rel_tol=1e-12)):
                raise ValueError(f"{path}: invalid trial timing")
            times.append(seconds)
        ordered = sorted(times)
        index += 1
        summary = fields(lines[index])
        if int(summary["n"]) != n or not all(math.isclose(float(summary[key]), value,
                rel_tol=1e-12) for key, value in (("min_s", ordered[0]),
                                                    ("median_s", ordered[2]),
                                                    ("max_s", ordered[4]))):
            raise ValueError(f"{path}: inconsistent summary")
        blocks[n] = dict(meta=meta, times=times)
        index += 1
    if set(blocks) != {16, 32, 64}:
        raise ValueError(f"{path}: missing sizes")
    return blocks


def main(cpu_path, cuda_path):
    cpu, cuda = read(cpu_path), read(cuda_path)
    for n in (16, 32, 64):
        c, g = cpu[n], cuda[n]
        if c["meta"]["backend"] != "OpenMP" or g["meta"]["backend"] != "Cuda":
            raise ValueError("unexpected execution spaces")
        if c["meta"]["allocation_bytes"] != g["meta"]["allocation_bytes"]:
            raise ValueError("different solver allocation sizes")
        if c["meta"]["reconstruction"] != g["meta"]["reconstruction"]:
            raise ValueError("different reconstruction modes")
        c_sorted, g_sorted = sorted(c["times"]), sorted(g["times"])
        ctime, gtime = c_sorted[2], g_sorted[2]
        updates = n ** 3 * 5 / 1e6
        print(f"M5 3D performance reconstruction={c['meta']['reconstruction']} "
              f"n={n} allocation_bytes={c['meta']['allocation_bytes']} "
              f"cpu_min_med_max_s={c_sorted[0]:.9g},{ctime:.9g},{c_sorted[4]:.9g} "
              f"gpu_min_med_max_s={g_sorted[0]:.9g},{gtime:.9g},{g_sorted[4]:.9g} "
              f"cpu_median_mcups={updates / ctime:.9g} "
              f"gpu_median_mcups={updates / gtime:.9g} "
              f"gpu_speedup={ctime / gtime:.9g}")
    for lower, upper in ((16, 32), (32, 64)):
        for label, blocks in (("cpu", cpu), ("gpu", cuda)):
            t0 = sorted(blocks[lower]["times"])[2]
            t1 = sorted(blocks[upper]["times"])[2]
            throughput0 = lower ** 3 * 5 / t0
            throughput1 = upper ** 3 * 5 / t1
            print(f"M5 3D scaling backend={label} n={lower}->{upper} "
                  f"wall_ratio={t1 / t0:.9g} mcups_ratio={throughput1 / throughput0:.9g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_solver3d_performance.py CPU.txt CUDA.txt")
    try:
        main(sys.argv[1], sys.argv[2])
    except (ValueError, OSError, KeyError, IndexError) as exc:
        raise SystemExit(f"M5 3D performance FAIL: {exc}") from exc
