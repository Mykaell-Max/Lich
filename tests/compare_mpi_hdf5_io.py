"""Check complete same-revision M6 parallel-HDF5 I/O trial logs."""

import math
import re
import sys
from pathlib import Path


def fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"invalid positive measurement: {value}")
    return number


def read(path: Path) -> tuple[int, str, bool]:
    lines = path.read_text(encoding="utf-8").splitlines()
    headers = [fields(line) for line in lines
               if line.startswith("M6 HDF5 IO revision=")]
    trials = [fields(line) for line in lines if line.startswith("trial=")]
    summaries = [fields(line) for line in lines
                 if line.startswith("M6 HDF5 IO summary ")]
    if len(headers) != 1 or len(trials) != 5 or len(summaries) != 1:
        raise ValueError(f"incomplete I/O log: {path}")
    header, summary = headers[0], summaries[0]
    ranks = int(header["ranks"])
    revision = header["revision"]
    if (ranks not in (1, 2, 4) or
            not re.fullmatch(r"[0-9a-f]{40}", revision) or
            header["backend"] != "OpenMP" or
            header["threads_per_rank"] != str(8 // ranks) or
            header["grid"] != "64x64x64" or
            header["trials"] != "5" or header["warmup"] != "1" or
            header["requested"] != "collective" or
            summary["ranks"] != str(ranks) or
            summary["bitwise"] != "PASS" or
            summary["result"] != "PASS" or
            [int(t["trial"]) for t in trials] != list(range(5))):
        raise ValueError(f"I/O metadata mismatch: {path}")
    collective = True
    for phase in ("init", "write", "read", "verify"):
        values = [positive(t[f"{phase}_max_s"]) for t in trials]
        ordered = sorted(values)
        for index, label in ((0, "min"), (2, "median"), (4, "max")):
            reported = positive(summary[f"{phase}_{label}_s"])
            if not math.isclose(reported, ordered[index], rel_tol=1e-12):
                raise ValueError(f"{phase} {label} mismatch: {path}")
    file_sizes = {int(t["file_bytes"]) for t in trials}
    if len(file_sizes) != 1 or min(file_sizes) < 64 ** 3 * 5 * 8:
        raise ValueError(f"unexpected checkpoint file size: {path}")
    for t in trials:
        if t["bitwise"] != "PASS":
            raise ValueError(f"invalid I/O trial: {path}")
        for rank in range(ranks):
            for phase in ("write", "read"):
                mode = int(t[f"rank{rank}_{phase}_mode"])
                local_cause = int(t[f"rank{rank}_{phase}_cause_local"])
                global_cause = int(t[f"rank{rank}_{phase}_cause_global"])
                if mode not in (0, 1, 2, 3, 4) or local_cause < 0 or global_cause < 0:
                    raise ValueError(f"invalid actual transfer mode: {path}")
                collective &= mode in (2, 4)
    if summary["actual_collective"] != ("yes" if collective else "no"):
        raise ValueError(f"incorrect collective summary: {path}")
    return ranks, revision, collective


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: compare_mpi_hdf5_io.py ranks-{1,2,4}.txt")
    records = [read(Path(name)) for name in sys.argv[1:]]
    if {rank for rank, _, _ in records} != {1, 2, 4} or len({rev for _, rev, _ in records}) != 1:
        raise ValueError("expected same-revision 1/2/4-rank logs")
    for ranks, revision, collective in records:
        print(f"M6 HDF5 IO verification ranks={ranks} revision={revision} "
              f"bitwise=PASS actual_collective={'yes' if collective else 'no'} "
              "five_trials=PASS result=PASS")


if __name__ == "__main__":
    main()
