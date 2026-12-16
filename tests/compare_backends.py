"""Compare per-fixture SRHD test output from separate CPU and CUDA builds."""

import math
import sys


def load(path):
    records = {"state": {}, "stress_state": {}}
    stress_passes = set()
    summary_passed = False
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0] in records:
                kind = fields[0]
                expected_fields = 42
                if len(fields) != expected_fields:
                    raise ValueError(f"wrong {kind} field count in {path}: {len(fields)}")
                index = int(fields[1])
                if index in records[kind]:
                    raise ValueError(f"duplicate fixture {index} in {path}")
                records[kind][index] = tuple(float(value) for value in fields[2:])
            elif line.startswith("stress=") and "status=0" in fields and "result=PASS" in fields:
                stress_passes.add(int(fields[0].split("=", 1)[1]))
            elif line.startswith("M2 U01-U03 ") and "result=PASS" in fields:
                summary_passed = True
    for kind, count in (("state", 642), ("stress_state", 4)):
        if set(records[kind]) != set(range(count)):
            raise ValueError(f"expected {count} indexed {kind} fixtures in {path}")
    if stress_passes != set(range(4)) or not summary_passed:
        raise ValueError(f"missing passing stress or summary records in {path}")
    return records


def main(cpu_path, cuda_path):
    cpu, cuda = load(cpu_path), load(cuda_path)
    maxima = {"inputs": 0.0, "conserved": 0.0, "flux": 0.0,
              "speeds": 0.0, "recovered": 0.0,
              "stress_conserved": 0.0, "stress_flux": 0.0,
              "stress_speeds": 0.0, "stress_recovered": 0.0}
    for kind in ("state", "stress_state"):
        for index in sorted(cpu[kind]):
            left_values, right_values = cpu[kind][index], cuda[kind][index]
            for field, (left, right) in enumerate(zip(left_values, right_values)):
                if not math.isfinite(left) or not math.isfinite(right):
                    raise ValueError(f"nonfinite {kind} fixture={index} field={field}")
                error = abs(left - right) / max(abs(left), abs(right), 1e-10)
                category = ("inputs" if field < 6 else "conserved" if field < 11
                            else "flux" if field < 26 else "speeds" if field < 35
                            else "recovered")
                if kind == "stress_state" and category != "inputs":
                    category = "stress_" + category
                maxima[category] = max(maxima[category], error)
                if error > 1e-10:
                    raise ValueError(
                        f"CPU/CUDA mismatch {kind} fixture={index} field={field}: {error}"
                    )
    maximum = max(maxima.values())
    print(f"CPU/CUDA agreement PASS fixtures=642 stress=4 max_scaled_difference={maximum:.17g}")
    for category, error in maxima.items():
        print(f"{category} max_scaled_difference={error:.17g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_backends.py CPU_DUMP CUDA_DUMP")
    main(sys.argv[1], sys.argv[2])
