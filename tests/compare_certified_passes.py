"""Count states whose certified pass changes from the old to the new residual.

Reads the D060 `cause` CSV files. A pass lost where cond<=1e-10 is a failure;
passes lost in worse-conditioned states are reported.
"""

import csv
import sys


def main():
    failed = False
    for path in sys.argv[1:]:
        with open(path, encoding="ascii", newline="") as stream:
            rows = list(csv.DictReader(stream))
        gained = [r for r in rows if r["replica_pass"] == "0" and r["regrouped_pass"] == "1"]
        lost = [r for r in rows if r["replica_pass"] == "1" and r["regrouped_pass"] == "0"]
        safe = [r for r in lost if float(r["cond"]) <= 1e-10]
        failed |= not rows or bool(safe)
        worst = max((float(r["regrouped_error"]) for r in lost), default=0.0)
        print(f"PASS_CHANGES file={path.rsplit('/', 1)[-1]} states={len(rows)} "
              f"gained={len(gained)} lost={len(lost)} "
              f"lost_with_cond_at_most_1e-10={len(safe)} max_error_among_lost={worst:.3e}")
    return 1 if failed or len(sys.argv) < 2 else 0


if __name__ == "__main__":
    raise SystemExit(main())
