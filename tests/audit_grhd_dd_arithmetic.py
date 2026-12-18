#!/usr/bin/env python3
"""Independent exact-binary-input, 120-digit arithmetic audit."""

import math
import sys
from decimal import Decimal, localcontext


def exact(value):
    return Decimal.from_float(float(value))


def parse(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("dd_arithmetic "):
            rows.append(dict(token.split("=", 1) for token in line.split()[1:]))
    if len(rows) != 10 or [int(row["id"]) for row in rows] != list(range(10)):
        raise ValueError(f"expected ordered ten arithmetic fixtures in {path}")
    return rows


def audit(path):
    rows = parse(path)
    errors = {}
    failed = []
    with localcontext() as context:
        context.prec = 120
        for row in rows:
            a = exact(row["ahi"]) + exact(row["alo"])
            b = exact(row["bhi"]) + exact(row["blo"])
            for field in ("ahi","alo","bhi","blo"):
                value = float(row[field])
                if not math.isfinite(value) or (value and abs(value) < sys.float_info.min):
                    failed.append((row["id"],field,"unsupported_input_range"))
            ahi, bhi = exact(row["ahi"]), exact(row["bhi"])
            expected = {"sum": ahi+bhi, "fast": ahi+bhi,
                        "product": ahi*bhi, "add": a+b, "sub": a-b,
                        "mul": a*b, "div_qc": a/b, "div_dw2": a/b}
            if a > 0:
                expected["sqrt"] = a.sqrt()
            for name, reference in expected.items():
                hi = float(row[name+"hi"])
                lo = float(row[name+"lo"])
                if (not math.isfinite(hi) or not math.isfinite(lo) or
                    (hi and abs(hi) < sys.float_info.min) or
                    (lo and abs(lo) < sys.float_info.min)):
                    failed.append((row["id"], name, "unsupported_output_range"))
                    continue
                result = exact(row[name+"hi"]) + exact(row[name+"lo"])
                if (result > 0) != (reference > 0) or (result < 0) != (reference < 0):
                    failed.append((row["id"], name, "wrong_sign"))
                scale = max(abs(reference), Decimal("1e-300"))
                if name in ("sum", "fast", "product", "add", "sub", "mul"):
                    scale = max(scale, abs(a), abs(b), abs(ahi), abs(bhi))
                error = abs(result-reference)/scale
                if error > errors.get(name, Decimal(0)):
                    errors[name] = error
                if error > Decimal("1e-28"):
                    failed.append((row["id"], name, f"error={error}"))
                if hi and abs(lo) > 0.5*math.ulp(hi):
                    failed.append((row["id"], name, "unnormalized"))
    return rows, errors, failed


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: audit_grhd_dd_arithmetic.py CPU.txt CUDA.txt")
    cpu, cpu_errors, cpu_failed = audit(sys.argv[1])
    cuda, cuda_errors, cuda_failed = audit(sys.argv[2])
    for name, errors, failed in (("cpu", cpu_errors, cpu_failed),
                                  ("cuda", cuda_errors, cuda_failed)):
        print(f"M7 DD arithmetic backend={name} cases=10 "
              f"max_scaled_errors={errors} failures={failed[:12]} "
              f"result={'PASS' if not failed else 'FAIL'}")
    disagreement = []
    with localcontext() as context:
        context.prec = 120
        for a, b in zip(cpu, cuda):
            for name in ("sum", "fast", "product", "add", "sub", "mul",
                         "div_qc", "div_dw2", "sqrt"):
                if name == "sqrt" and float(a["ahi"]) < 0:
                    continue
                va = exact(a[name+"hi"]) + exact(a[name+"lo"])
                vb = exact(b[name+"hi"]) + exact(b[name+"lo"])
                if abs(va-vb)/max(abs(va), abs(vb), Decimal("1e-300")) > Decimal("2e-28"):
                    disagreement.append((a["id"],name))
    print(f"M7 DD arithmetic CPU_CUDA disagreement={disagreement[:12]} "
          f"result={'PASS' if not disagreement else 'FAIL'}")
    if cpu_failed or cuda_failed or disagreement:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
