"""Compare same-revision uninstrumented and instrumented M6 scaling logs."""

import math
import sys
from pathlib import Path

from compare_mpi_scaling import fields, read


CATEGORIES = (
    "physics", "halo_staging", "mpi_exchange",
    "collectives", "synchronization", "diagnostics",
)


def component_rows(path: Path) -> tuple[str, list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = [fields(line) for line in lines if line.startswith("M6 scaling ")]
    rows = [fields(line) for line in lines if line.startswith("component_trial=")]
    if len(header) != 1 or len(rows) != 5:
        raise ValueError(f"incomplete component log: {path}")
    if header[0].get("components") != "yes":
        raise ValueError(f"component timing disabled: {path}")
    if [int(row["component_trial"]) for row in rows] != list(range(5)):
        raise ValueError(f"missing component trial: {path}")
    for row in rows:
        wall_rank = int(row["wall_rank"])
        if wall_rank < 0 or wall_rank >= int(header[0]["ranks"]):
            raise ValueError(f"invalid wall rank: {path}")
        for category in CATEGORIES:
            maximum = float(row[f"{category}_max_s"])
            mean = float(row[f"{category}_mean_s"])
            critical = float(row[f"{category}_wall_rank_s"])
            if not math.isfinite(maximum) or not math.isfinite(mean) or (
                    not math.isfinite(critical) or maximum < 0 or mean < 0 or
                    critical < 0 or critical > maximum * (1 + 1e-12) + 1e-15 or
                    mean > maximum * (1 + 1e-12) + 1e-15):
                raise ValueError(f"invalid category {category}: {path}")
    return header[0]["revision"], rows


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: summarize_mpi_components.py BASELINE_DIR COMPONENT_DIR")
    baseline_dir, component_dir = map(Path, sys.argv[1:])
    for kind in ("strong", "weak"):
        for ranks in (1, 2, 4):
            name = f"{kind}-{ranks}.txt"
            baseline = baseline_dir / name
            instrumented = component_dir / name
            base_record = read(baseline)
            timed_record = read(instrumented)
            revision, rows = component_rows(instrumented)
            if (base_record[0:2] != (kind, ranks) or
                    timed_record[0:2] != (kind, ranks) or
                    base_record[4] != revision or
                    timed_record[4] != revision):
                raise ValueError(f"workload/revision mismatch: {name}")
            baseline_header = [fields(line) for line in
                               baseline.read_text(encoding="utf-8").splitlines()
                               if line.startswith("M6 scaling ")]
            if len(baseline_header) != 1 or baseline_header[0].get("components") != "no":
                raise ValueError(f"invalid uninstrumented baseline: {baseline}")
            overhead = timed_record[2] / base_record[2] - 1
            values = []
            for category in CATEGORIES:
                maximum = sorted(float(row[f"{category}_max_s"]) for row in rows)[2]
                mean = sorted(float(row[f"{category}_mean_s"]) for row in rows)[2]
                critical = sorted(float(row[f"{category}_wall_rank_s"])
                                  for row in rows)[2]
                values.append(f"{category}_median_max_s={maximum:.9g}")
                values.append(f"{category}_median_mean_s={mean:.9g}")
                values.append(f"{category}_median_wall_rank_s={critical:.9g}")
            print(f"M6 components kind={kind} ranks={ranks} "
                  f"baseline_median_s={base_record[2]:.9g} "
                  f"instrumented_median_s={timed_record[2]:.9g} "
                  f"overhead_fraction={overhead:.9g} "
                  + " ".join(values) + " result=PASS")


if __name__ == "__main__":
    main()
