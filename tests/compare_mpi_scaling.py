"""Summarize Morgoth P07/P08 logs; require complete five-trial evidence."""

import math
import re
import sys
from pathlib import Path


def fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def positive(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"invalid positive measurement: {value}")
    return result


def read(path: Path) -> tuple[str, int, float, float, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = [fields(line) for line in lines if line.startswith("M6 scaling ")]
    trials = [fields(line) for line in lines if line.startswith("trial=")]
    summary = [fields(line) for line in lines if line.startswith("summary ")]
    if len(header) != 1 or len(trials) != 5 or len(summary) != 1:
        raise ValueError(f"incomplete scaling log: {path}")
    h, s = header[0], summary[0]
    kind, ranks = h["kind"], int(h["ranks"])
    if kind not in {"strong", "weak"} or ranks not in {1, 2, 4}:
        raise ValueError(f"unexpected configuration: {path}")
    expected_grid = "64x64x64" if kind == "strong" else f"32x32x{32*ranks}"
    if (h["grid"] != expected_grid or h["backend"] != "OpenMP"
            or not re.fullmatch(r"[0-9a-f]{40}", h["revision"])
            or h["reconstruction"] != "spatial_four_velocity"
            or h["threads_per_rank"] != str(8 // ranks)
            or h["trials"] != "5" or h["timed_steps"] != "5"
            or h["warmup_steps"] != "1"
            or h["timing"] != "advance_host_inclusive_max_rank"
            or h["hdf5_in_timing"] != "no" or h["result"] != "PASS"
            or s["kind"] != kind or int(s["ranks"]) != ranks
            or s["result"] != "PASS"):
        raise ValueError(f"metadata mismatch: {path}")
    seconds = [positive(t["solver_max_s"]) for t in trials]
    if [int(t["trial"]) for t in trials] != list(range(5)):
        raise ValueError(f"missing trial index: {path}")
    for t in trials:
        if not math.isfinite(float(t["budget_max"])) or float(t["budget_max"]) > 1e-10:
            raise ValueError(f"conservation failure: {path}")
        positive(t["init_max_s"])
        positive(t["warmup_max_s"])
        positive(t["mcups"])
    ordered = sorted(seconds)
    median = ordered[2]
    if not math.isclose(median, positive(s["median_s"]), rel_tol=1e-12):
        raise ValueError(f"median mismatch: {path}")
    return kind, ranks, median, positive(s["median_mcups"]), h["revision"]


def main() -> None:
    if len(sys.argv) != 7:
        raise SystemExit("usage: compare_mpi_scaling.py strong-{1,2,4}.txt weak-{1,2,4}.txt")
    records = [read(Path(name)) for name in sys.argv[1:]]
    revisions = {revision for _, _, _, _, revision in records}
    if len(revisions) != 1:
        raise ValueError("scaling logs must share one source revision")
    table = {(kind, ranks): (seconds, mcups)
             for kind, ranks, seconds, mcups, _ in records}
    if len(table) != 6:
        raise ValueError("expected six distinct strong/weak configurations")
    for kind in ("strong", "weak"):
        base = table[kind, 1][0]
        for ranks in (1, 2, 4):
            seconds, mcups = table[kind, ranks]
            speedup = base / seconds
            efficiency = speedup / ranks if kind == "strong" else speedup
            print(f"M6 scaling kind={kind} ranks={ranks} median_s={seconds:.9g} "
                  f"median_mcups={mcups:.9g} speedup={speedup:.9g} "
                  f"efficiency={efficiency:.9g} result=PASS")


if __name__ == "__main__":
    main()
