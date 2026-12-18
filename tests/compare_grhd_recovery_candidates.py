#!/usr/bin/env python3
"""Independent 100-digit audit of isolated Kokkos GRHD recovery candidates.

All printed FP64 inputs are converted to their exact binary values in Decimal.
This does not set or relax any Stage A acceptance threshold.
"""

import math
import statistics
import sys
from decimal import Decimal, localcontext

from diagnose_grhd_eos import conserved, exact, fp64_eos, metric, recover, relative, scaled


def parse(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if not line.startswith("candidate_case "):
            continue
        row = dict(part.split("=", 1) for part in line.split()[1:])
        index = int(row["id"])
        if index in rows:
            raise ValueError(f"duplicate fixture {index} in {path}")
        rows[index] = row
    if set(rows) != set(range(262)):
        raise ValueError(f"expected fixtures 0..261 in {path}, got {len(rows)}")
    return rows


def inspect(row, roots):
    g, inverse_exact, _ = metric(row)
    inverse_stored = [[exact(row[f"inv{i}{j}"]) for j in range(3)]
                      for i in range(3)]
    sqrt_gamma = exact(row["sqrtgamma"])
    gamma = exact(row["Gamma"])
    stored = [exact(row["UbarD"])] + [exact(row[f"UbarS{i}"])
              for i in range(3)] + [exact(row["UbarTau"])]
    reference = recover(stored, sqrt_gamma, inverse_stored, gamma)
    reference_exact_inverse = recover(stored, sqrt_gamma, inverse_exact, gamma)
    roots.append((int(row["id"]), float(reference[2])))
    answer = {"reference_pressure": reference[2],
              "inverse_sensitivity": relative(reference[2],
                                              reference_exact_inverse[2])}
    for method in ("prod", "balance", "fma", "compensated", "dd_qc", "dd_dw2"):
        status = int(row[f"{method}_status"])
        if status != 0:
            answer[method] = {"status": status}
            continue
        rho = exact(row[f"{method}_rho"])
        p = exact(row[f"{method}_p"])
        v = [exact(row[f"{method}_v{i}"]) for i in range(3)]
        v2 = sum(g[i][j]*v[i]*v[j] for i in range(3) for j in range(3))
        reconstructed = conserved(rho, v, p, gamma, g, sqrt_gamma)
        eos_relative, _, _ = fp64_eos(row, True,
            (float(rho), [float(x) for x in v], float(p)))
        record = {
            "status": status,
            "eos": eos_relative,
            "root": relative(p, reference[2]),
            "initial": relative(p, exact(row["p0"])),
            "reencode": max(scaled(a,b) for a,b in zip(stored,reconstructed)),
            "physical": rho > 0 and p > 0 and v2 >= 0 and v2 < 1,
            "iterations": int(row[f"{method}_iterations"]),
        }
        if method != "prod":
            low = exact(row[f"{method}_low"])
            high = exact(row[f"{method}_high"])
            record["bracket"] = low <= reference[2] <= high
            record["bracket_relative_width"] = (high-low)/reference[2]
            record["residual"] = exact(row[f"{method}_residual"])
        answer[method] = record
    return answer


def maximum(audits, indices, method, key):
    return max(((audits[i][method][key],i) for i in indices
                if key in audits[i][method]), default=(Decimal("NaN"),-1))


def backend_report(name, rows, roots):
    audits = {}
    with localcontext() as context:
        context.prec = 100
        for index, row in rows.items():
            audits[index] = inspect(row,roots)
    for group, indices in (("moderate",range(258)),("stress",range(258,262))):
        for method in ("prod", "balance", "fma", "compensated", "dd_qc", "dd_dw2"):
            counts = [audits[i][method] for i in indices]
            print(f"M7 candidate backend={name} group={group} method={method} "
                  f"statuses={','.join(str(x['status']) for x in counts if x['status']) or 'all_ok'} "
                  f"physical={sum(x.get('physical',False) for x in counts)}/{len(counts)} "
                  f"bracket={sum(x.get('bracket',False) for x in counts)}/{len(counts) if method != 'prod' else 0} "
                  f"eos_max={maximum(audits,indices,method,'eos')} "
                  f"root_max={maximum(audits,indices,method,'root')} "
                  f"reencode_max={maximum(audits,indices,method,'reencode')} "
                  f"iterations_mean={statistics.mean(x.get('iterations',0) for x in counts):.6g} "
                  f"iterations_max={max(x.get('iterations',0) for x in counts)}")
            if method in ("dd_qc","dd_dw2"):
                root_target = all(x.get("root",Decimal("Infinity")) <=
                                  Decimal("1e-10") for x in counts)
                print(f"M7 DD diagnostic backend={name} group={group} "
                      f"method={method} stored_root_relative_target_1e-10="
                      f"{'PASS' if root_target else 'FAIL'} "
                      f"strict_brackets={sum(x.get('bracket',False) for x in counts)}/{len(counts)} "
                      "certificate=NOT_ESTABLISHED")
    for index in range(258,262):
        row = rows[index]
        print(f"M7 candidate_stress backend={name} id={index} "
              f"p_input={row['p0']} p_hp_stored={audits[index]['reference_pressure']} "
              f"inverse_sensitivity={audits[index]['inverse_sensitivity']}")
        for method in ("prod", "balance", "fma", "compensated", "dd_qc", "dd_dw2"):
            print(f"  method={method} p={row[f'{method}_p']} "
                  f"audit={audits[index][method]}")
    return audits


def compare_backends(cpu, cuda):
    for method in ("prod", "balance", "fma", "compensated", "dd_qc", "dd_dw2"):
        max_difference = (0.0,-1,"")
        max_pressure_relative = (0.0,-1)
        iteration_mismatch = 0
        status_mismatch = 0
        for index in range(262):
            a,b = cpu[index],cuda[index]
            status_mismatch += a[f"{method}_status"] != b[f"{method}_status"]
            iteration_mismatch += a[f"{method}_iterations"] != b[f"{method}_iterations"]
            for field in ("rho","v0","v1","v2","p"):
                x,y = float(a[f"{method}_{field}"]),float(b[f"{method}_{field}"])
                difference = abs(x-y)/max(1.0,abs(x),abs(y))
                if difference > max_difference[0]:
                    max_difference = difference,index,field
                if field == "p":
                    pressure_relative = abs(x-y)/max(abs(x),abs(y),1e-300)
                    if pressure_relative > max_pressure_relative[0]:
                        max_pressure_relative = pressure_relative,index
        print(f"M7 candidate_cpu_cuda method={method} "
              f"status_mismatch={status_mismatch} "
              f"iteration_mismatch={iteration_mismatch} "
              f"max_scaled_difference={max_difference} "
              f"max_pressure_relative_difference={max_pressure_relative}")


def main():
    if len(sys.argv) not in (4,5):
        raise SystemExit("usage: compare_grhd_recovery_candidates.py CPU CUDA CPU_ROOTS.txt [CUDA_ROOTS.txt]")
    cpu,cuda = parse(sys.argv[1]),parse(sys.argv[2])
    roots,cuda_roots = [],[]
    backend_report("cpu",cpu,roots)
    backend_report("cuda",cuda,cuda_roots)
    compare_backends(cpu,cuda)
    with open(sys.argv[3],"w",encoding="utf-8") as stream:
        for index, pressure in roots:
            stream.write(f"{index} {pressure:.17g}\n")
    print(f"M7 candidate reference_roots={sys.argv[3]} count={len(roots)}")
    if len(sys.argv) == 5:
        with open(sys.argv[4],"w",encoding="utf-8") as stream:
            for index, pressure in cuda_roots:
                stream.write(f"{index} {pressure:.17g}\n")
        print(f"M7 candidate cuda_reference_roots={sys.argv[4]} "
              f"count={len(cuda_roots)}")


if __name__ == "__main__":
    main()
