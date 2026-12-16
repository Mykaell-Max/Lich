"""Compare per-fixture SRHD test output from separate CPU and CUDA builds."""

import math
import sys


def load(path):
    states = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) == 6 and fields[0].isdigit():
                index = int(fields[0])
                if index in states:
                    raise ValueError(f"duplicate fixture {index} in {path}")
                states[index] = tuple(float(value) for value in fields[1:])
    if len(states) != 258 or set(states) != set(range(258)):
        raise ValueError(f"expected 258 indexed fixtures in {path}, got {len(states)}")
    return states


def main(cpu_path, cuda_path):
    cpu, cuda = load(cpu_path), load(cuda_path)
    maximum = 0.0
    for index in cpu:
        for left, right in zip(cpu[index], cuda[index]):
            if not math.isfinite(left) or not math.isfinite(right):
                raise ValueError(f"nonfinite value at fixture {index}")
            error = abs(left - right) / max(abs(left), abs(right), 1e-10)
            maximum = max(maximum, error)
            if error > 1e-10:
                raise ValueError(f"CPU/CUDA mismatch at fixture {index}: {error}")
    print(f"CPU/CUDA agreement PASS fixtures=258 max_scaled_difference={maximum:.17g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_backends.py CPU_DUMP CUDA_DUMP")
    main(sys.argv[1], sys.argv[2])
