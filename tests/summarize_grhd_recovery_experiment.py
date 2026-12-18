#!/usr/bin/env python3
"""Audit pressure-neighbor residual signs and summarize isolated timings."""

import statistics
import sys
from decimal import Decimal, localcontext

from compare_grhd_recovery_candidates import parse
from diagnose_grhd_eos import exact, metric


def records(path, prefix):
    result = []
    for line in open(path, encoding="utf-8"):
        if line.startswith(prefix + " "):
            result.append(dict(token.split("=", 1)
                               for token in line.split()[1:]))
    return result


def reference_balance(study, p):
    with localcontext() as context:
        context.prec = 100
        gamma = exact(study["Gamma"])
        sqrt_gamma = exact(study["sqrtgamma"])
        D = exact(study["UbarD"])/sqrt_gamma
        tau = exact(study["UbarTau"])/sqrt_gamma
        S = [exact(study[f"UbarS{i}"])/sqrt_gamma for i in range(3)]
        inverse = [[exact(study[f"inv{i}{j}"]) for j in range(3)]
                   for i in range(3)]
        s2 = sum(inverse[i][j]*S[i]*S[j]
                 for i in range(3) for j in range(3))
        q = D+tau+p
        v2 = s2/(q*q)
        W = 1/(1-v2).sqrt()
        wm1 = (W*W*v2)/(W+1)
        thermal = p*(gamma/(gamma-1)*W*W-1)
        residual = tau-D*wm1-thermal
        return {"D":D,"tau":tau,"s2":s2,"q":q,"v2":v2,
                "W":W,"kinetic":D*wm1,"thermal":thermal,
                "residual":residual}


def probe_report(backend, study, path):
    witness = records(path,"candidate_fma_witness")
    if len(witness) != 1:
        raise ValueError(f"missing FMA witness in {path}")
    fused = float(witness[0]["fused"])
    separate = float(witness[0]["separate"])
    sum_high = float(witness[0]["sum_high"])
    sum_low = float(witness[0]["sum_low"])
    product_high = float(witness[0]["product_high"])
    product_low = float(witness[0]["product_low"])
    expected = (fused == -2**-54 and separate == 0.0 and
                sum_high == 1.0 and sum_low == 2**-53 and
                product_high == 1.0 and product_low == -2**-54)
    print(f"M7 fma_witness backend={backend} fused={fused:.17g} "
          f"separate={separate:.17g} "
          f"sum_high={sum_high:.17g} sum_low={sum_low:.17g} "
          f"product_high={product_high:.17g} product_low={product_low:.17g} "
          f"expected_fused={-2**-54:.17g} "
          f"result={'PASS' if expected else 'UNEXPECTED'}")
    probes = records(path,"candidate_probe")
    if len(probes) != 262*5:
        raise ValueError(f"expected 1310 probe rows in {path}, got {len(probes)}")
    traces = records(path,"candidate_dd_trace")
    if len(traces) != 10:
        raise ValueError(f"expected ten fixture-260 DD traces in {path}")
    with localcontext() as context:
        context.prec = 120
        for trace in traces:
            source = probes[260*5+int(trace["neighbor"])]
            reference = reference_balance(study[260],exact(source["p"]))
            errors = {}
            for key in ("D","tau","s2","q","v2","W","kinetic",
                        "thermal","residual"):
                value = exact(trace[key+"hi"]) + exact(trace[key+"lo"])
                errors[key] = abs(value-reference[key])/exact(source["p"])
            print(f"M7 dd_trace backend={backend} id=260 "
                  f"neighbor={trace['neighbor']} method={trace['method']} "
                  f"errors_over_p={errors}")
    methods = ("balance","fma","compensated","dd_qc","dd_dw2")
    mismatches = {method: 0 for method in methods}
    unresolved = {method: 0 for method in methods}
    worst = {method: (Decimal(0),-1,-1) for method in methods}
    for row in probes:
        fixture, neighbor = int(row["id"]),int(row["neighbor"])
        reference = reference_balance(study[fixture],exact(row["p"]))
        hp_residual = reference["residual"]
        for method in methods:
            fp_residual = exact(row[method])
            if fp_residual == 0 and hp_residual != 0:
                unresolved[method] += 1
            elif (fp_residual > 0) != (hp_residual > 0):
                mismatches[method] += 1
            error = abs(fp_residual-hp_residual)/exact(row["p"])
            if error > worst[method][0]:
                worst[method] = (error,fixture,neighbor)
        if fixture == 260:
            p = exact(row["p"])
            errors = {key: abs(exact(row[key])-reference[key])/p
                      for key in ("D","tau","s2","q","v2","W",
                                  "kinetic","thermal")}
            errors["s2_fma"] = abs(exact(row["s2_fma"])-reference["s2"])/p
            errors["kinetic_fma"] = abs(exact(row["kinetic_fma"])-
                                         reference["kinetic"])/p
            errors["thermal_fma"] = abs(exact(row["thermal_fma"])-
                                         reference["thermal"])/p
            print(f"M7 probe backend={backend} id=260 neighbor={neighbor} "
                  f"p={row['p']} hp_residual={hp_residual:.14E} "
                  f"balance={row['balance']} fma={row['fma']} "
                  f"compensated={row['compensated']} "
                  f"dd_qc={row['dd_qc']} dd_dw2={row['dd_dw2']} "
                  f"hp_s2={reference['s2']:.17E} fp_s2={row['s2']} "
                  f"fp_s2_fma={row['s2_fma']} "
                  f"hp_q={reference['q']:.17E} fp_q={row['q']} "
                  f"hp_W={reference['W']:.17E} fp_W={row['W']} "
                  f"hp_kinetic={reference['kinetic']:.17E} "
                  f"hp_thermal={reference['thermal']:.17E} "
                  f"intermediate_error_over_p={errors}")
    for method in methods:
        print(f"M7 probe_summary backend={backend} method={method} "
              f"sign_mismatch={mismatches[method]}/1310 "
              f"unresolved_zero={unresolved[method]}/1310 "
              f"max_residual_error_over_p={worst[method]}")


def bench_report(backend, path):
    rows = records(path,"candidate_bench")
    if len(rows) != 36:
        raise ValueError(f"expected 36 benchmark trials in {path}, got {len(rows)}")
    medians = {}
    for group in ("moderate","stress"):
        for method in ("production","balance","fma","compensated","dd_qc","dd_dw2"):
            selected = [r for r in rows if r["group"] == group and
                        r["method"] == method]
            if sorted(int(r["trial"]) for r in selected) != [0,1,2]:
                raise ValueError(f"incomplete trials {backend} {group} {method}")
            seconds = [float(r["seconds"]) for r in selected]
            median = statistics.median(seconds)
            medians[(group,method)] = median
            print(f"M7 benchmark backend={backend} group={group} method={method} "
                  f"min_s={min(seconds):.9g} median_s={median:.9g} "
                  f"max_s={max(seconds):.9g} "
                  f"median_recovery_per_s={2048*4/median:.9g} "
                  f"mean_iterations={selected[0]['mean_iterations']} "
                  f"max_iterations={selected[0]['max_iterations']} "
                  f"failures={selected[0]['failures']} "
                  f"runtime_over_production="
                  f"{median/medians[(group,'production')]:.6g}")


def main():
    if len(sys.argv) != 7:
        raise SystemExit("usage: summarize_grhd_recovery_experiment.py "
                         "CPU_STUDY CUDA_STUDY CPU_PROBE CUDA_PROBE CPU_BENCH CUDA_BENCH")
    cpu,cuda = parse(sys.argv[1]),parse(sys.argv[2])
    probe_report("cpu",cpu,sys.argv[3])
    probe_report("cuda",cuda,sys.argv[4])
    bench_report("cpu",sys.argv[5])
    bench_report("cuda",sys.argv[6])


if __name__ == "__main__":
    main()
