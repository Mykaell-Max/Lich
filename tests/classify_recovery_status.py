"""Classify recovery status changes with exact rational arithmetic (D060).

For D>0 and E=D+tau>0 the pressure residual is negative at zero pressure, so a
positive root exists, exactly when E^2 > D^2 + S^2. Binary64 inputs are exact
rationals, so this test has no rounding. No solver code is used.
"""

import collections
import fractions
import pathlib
import sys


def main():
    label, path = sys.argv[1], sys.argv[2]
    counts = collections.Counter()
    example = {}
    for line in pathlib.Path(path).read_text(encoding="ascii").splitlines():
        parts = line.split()
        if len(parts) != 10:
            raise ValueError("changed-status row")
        D, sx, sy, sz, tau = (fractions.Fraction(float.fromhex(x)) for x in parts[3:8])
        E = D + tau
        root = D > 0 and E > 0 and E * E > D * D + sx * sx + sy * sy + sz * sz
        key = (parts[1], parts[8], parts[9], root)
        counts[key] += 1
        example.setdefault(key, parts[0])
    legacy_right = regrouped_right = new_rejections = 0
    for (group, before, after, root), number in sorted(counts.items()):
        legacy_right += number * ((before == "ok") == root)
        regrouped_right += number * ((after == "ok") == root)
        if group == "ordinary" and root and before == "ok" and after != "ok":
            new_rejections += number
        print(f"M7 status {label} group={group} {before}->{after} "
              f"exact_root={'yes' if root else 'no'} count={number} "
              f"example={example[(group, before, after, root)]}")
    passed = new_rejections == 0 and regrouped_right >= legacy_right
    print(f"M7 status {label} changed={sum(counts.values())} "
          f"legacy_right={legacy_right} regrouped_right={regrouped_right} "
          f"ordinary_new_rejections={new_rejections} "
          f"P4 verdict={'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
