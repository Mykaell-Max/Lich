"""Compare the text output of one program built before and after a change.

Numbers are matched by position. "scaled" is |a-b|/max(1,|a|,|b|) and
"relative" is |a-b|/max(|a|,|b|). This reports differences and sets no limit;
the programs apply the approved criteria themselves.
"""

import pathlib
import re
import sys


def number(token):
    try:
        return float(token)
    except ValueError:
        return None


def main():
    label = sys.argv[1]
    before, after = (pathlib.Path(p).read_text(encoding="utf-8").splitlines()
                     for p in sys.argv[2:4])
    scaled, relative, count, changed = (0.0, ""), (0.0, ""), 0, 0
    text = [] if len(before) == len(after) else [
        f"line count {len(before)} -> {len(after)}"]
    for old, new in zip(before, after):
        a, b = (re.split(r"[\s,=@/]+", line.strip()) for line in (old, new))
        if len(a) != len(b):
            text.append(f"{old[:150]} -> {new[:150]}")
            continue
        for x, y in zip(a, b):
            u, v = number(x), number(y)
            if u is None or v is None:
                if x != y:
                    text.append(f"{old[:150]} -> {new[:150]}")
                    break
                continue
            count += 1
            changed += u != v
            gap = abs(u - v)
            scaled = max(scaled, (gap / max(1.0, abs(u), abs(v)), new[:110]))
            if gap:
                relative = max(relative, (gap / max(abs(u), abs(v)), new[:110]))
    print(f"COMPARE {label} numbers={count} changed={changed} "
          f"max_scaled={scaled[0]:.3e} max_relative={relative[0]:.3e} "
          f"text_changes={len(text)}")
    if changed:
        print(f"  scaled at: {scaled[1]}\n  relative at: {relative[1]}")
    for line in text[:5]:
        print(f"  text: {line}")


if __name__ == "__main__":
    main()
