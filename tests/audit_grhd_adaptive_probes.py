#!/usr/bin/env python3
"""Sample FP64 filter estimates against independent 100-digit residuals."""

import sys
from decimal import Decimal, localcontext

from audit_grhd_adaptive import parse
from diagnose_grhd_eos import exact
from summarize_grhd_recovery_experiment import reference_balance


def probe_rows(path):
    rows={}
    for line in open(path,encoding="utf-8"):
        if line.startswith("adaptive_probe "):
            row=dict(token.split("=",1) for token in line.split()[1:])
            key=int(row["id"]),int(row["neighbor"])
            if key in rows:raise ValueError(f"duplicate adaptive probe {key}")
            rows[key]=row
    if len(rows)!=358*5:
        raise ValueError(f"expected 1790 adaptive probes, got {len(rows)}")
    return rows


def report(label,study_path,probe_path):
    study=parse(study_path)
    probes=probe_rows(probe_path)
    for group,indices in (("moderate",range(258)),
                          ("stress",range(258,262)),
                          ("adversarial",range(262,358))):
        total=safe=covered=wrong_safe=wrong_dd=unusable=zero_reference=0
        worst=(Decimal(0),-1,-1)
        with localcontext() as context:
            context.prec=100
            for fixture in indices:
                for neighbor in range(5):
                    row=probes[fixture,neighbor]
                    hp=reference_balance(study[fixture],exact(row["p"]))["residual"]
                    fp64=exact(row["fp64"])
                    dd=exact(row["dd"])
                    estimate=exact(row["estimate"])
                    usable=int(row["usable"])==1
                    safe_sign=usable and abs(fp64)>estimate
                    total+=1
                    safe+=safe_sign
                    unusable+=not usable
                    covered+=usable and abs(fp64-hp)<=estimate
                    zero_reference+=hp==0
                    wrong_safe+=safe_sign and (hp==0 or (fp64>0)!=(hp>0))
                    wrong_dd+=(hp==0 and dd!=0) or (
                        hp!=0 and ((dd>0)!=(hp>0) or dd==0))
                    error=abs(dd-hp)/max(exact(row["p"]),Decimal("1e-300"))
                    if error>worst[0]:worst=error,fixture,neighbor
        print(f"M7 adaptive_probe_audit backend={label} group={group} "
              f"total={total} fp64_sign_selected={safe} "
              f"estimated_error_covered={covered}/{total-unusable} "
              f"undercovered={(total-unusable)-covered} "
              f"unusable={unusable} zero_reference={zero_reference} "
              f"wrong_selected_sign={wrong_safe} "
              f"wrong_dd_sign={wrong_dd} worst_dd_residual_error_over_p={worst} "
              f"sampled_result={'PASS' if wrong_safe==wrong_dd==0 and covered==total-unusable else 'FAIL'} "
              "certificate=NOT_ESTABLISHED")


def main():
    if len(sys.argv)!=5:
        raise SystemExit("usage: audit_grhd_adaptive_probes.py CPU_STUDY CUDA_STUDY CPU_PROBE CUDA_PROBE")
    report("cpu",sys.argv[1],sys.argv[3])
    report("cuda",sys.argv[2],sys.argv[4])


if __name__=="__main__":main()
