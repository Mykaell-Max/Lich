#!/usr/bin/env python3
"""Independent 100-digit audit of diagnostic adaptive GRHD recovery.

All 17-digit printed binary64 inputs are converted exactly before computing
the stored-state root. A passing sampled audit is not a proof of a sign bound.
"""

import statistics
import sys
from decimal import Decimal, localcontext

from diagnose_grhd_eos import conserved, exact, fp64_eos, metric, recover, relative, scaled

METHODS = ("dd", "filter", "state", "filter_shadow", "state_shadow")
GROUPS = (("moderate", range(258)), ("stress", range(258,262)),
          ("adversarial", range(262,358)))


def parse(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("adaptive_case "):
            row = dict(token.split("=",1) for token in line.split()[1:])
            index = int(row["id"])
            if index in rows:
                raise ValueError(f"duplicate adaptive fixture {index}")
            rows[index] = row
    if set(rows) != set(range(358)):
        raise ValueError(f"expected 358 adaptive fixtures, got {len(rows)}")
    return rows


def inspect(row):
    g, _, _ = metric(row)
    inverse = [[exact(row[f"inv{i}{j}"]) for j in range(3)] for i in range(3)]
    sqrtgamma = exact(row["sqrtgamma"])
    gamma = exact(row["Gamma"])
    stored = [exact(row["UbarD"])] + [exact(row[f"UbarS{i}"])
              for i in range(3)] + [exact(row["UbarTau"])]
    reference = recover(stored,sqrtgamma,inverse,gamma)
    root = reference[2]
    result = {"root": root}
    for method in METHODS:
        status = int(row[f"{method}_status"])
        counts = {key:int(row[f"{method}_{key}"]) for key in
                  ("fp64_signs","dd_signs","shadow_checks","false_safe",
                   "uncertain","escalated","dd_states","final_dd_checks")}
        if status:
            result[method] = {"status":status, "counts":counts}
            continue
        rho = exact(row[f"{method}_rho"])
        p = exact(row[f"{method}_p"])
        v = [exact(row[f"{method}_v{i}"]) for i in range(3)]
        v2 = sum(g[i][j]*v[i]*v[j] for i in range(3) for j in range(3))
        encoded = conserved(rho,v,p,gamma,g,sqrtgamma)
        eos, _, _ = fp64_eos(row,True,
            (float(rho),[float(value) for value in v],float(p)))
        lo = exact(row[f"{method}_low"])
        hi = exact(row[f"{method}_high"])
        result[method] = {
            "status":status, "counts":counts,
            "root_error":relative(p,root),
            "input_error":relative(p,exact(row["p0"])),
            "eos":eos,
            "reencode":max(scaled(a,b) for a,b in zip(stored,encoded)),
            "physical":rho>0 and p>0 and 0<=v2<1,
            "bracket":lo<=root<=hi,
            "iterations":int(row[f"{method}_iterations"]),
            "p":p,
        }
    return result


def summary(label, rows):
    with localcontext() as context:
        context.prec = 100
        audits = {index:inspect(row) for index,row in rows.items()}
        sampled = {key:[] for key in ("rho","p_over_rho","W","metric_cond_inf")}
        for index in range(262,358):
            row=rows[index]
            g, inverse, _=metric(row)
            rho,p=exact(row["rho0"]),exact(row["p0"])
            v=[exact(row[f"v0{i}"]) for i in range(3)]
            v2=sum(g[i][j]*v[i]*v[j] for i in range(3) for j in range(3))
            norm_g=max(sum(abs(x) for x in line) for line in g)
            norm_inverse=max(sum(abs(x) for x in line) for line in inverse)
            sampled["rho"].append(rho)
            sampled["p_over_rho"].append(p/rho)
            sampled["W"].append(1/(1-v2).sqrt())
            sampled["metric_cond_inf"].append(norm_g*norm_inverse)
        ranges={key:(min(values),max(values)) for key,values in sampled.items()}
        print(f"M7 adaptive_domain backend={label} seed=0x00c0ffee "
              f"adversarial=96 sampled_ranges={ranges}")
        for group, indices in GROUPS:
            for method in METHODS:
                selected = [audits[i][method] for i in indices]
                valid = [item for item in selected if item["status"]==0]
                def maximum(key):
                    return max(((item[key],i) for i,item in
                                ((i,audits[i][method]) for i in indices)
                                if key in item),default=(Decimal("NaN"),-1))
                counters = {key:sum(item["counts"][key] for item in selected)
                            for key in ("fp64_signs","dd_signs","shadow_checks",
                                        "false_safe","uncertain","escalated","dd_states",
                                        "final_dd_checks")}
                passed = (len(valid)==len(selected) and
                          all(item["physical"] and item["bracket"] and
                              item["root_error"]<=Decimal("1e-10") and
                              item["eos"]<=1e-10 and
                              item["reencode"]<=(Decimal("1e-9") if group=="moderate"
                                                  else Decimal("1e-6"))
                              for item in valid) and
                          counters["false_safe"]==0 and
                          counters["uncertain"]==0)
                print(f"M7 adaptive backend={label} group={group} method={method} "
                      f"valid={len(valid)}/{len(selected)} "
                      f"physical={sum(x.get('physical',False) for x in selected)}/{len(selected)} "
                      f"bracket={sum(x.get('bracket',False) for x in selected)}/{len(selected)} "
                      f"eos_max={maximum('eos')} root_max={maximum('root_error')} "
                      f"reencode_max={maximum('reencode')} "
                      f"mean_iterations={statistics.mean(x.get('iterations',0) for x in selected):.6g} "
                      f"max_iterations={max(x.get('iterations',0) for x in selected)} "
                      f"counts={counters} sampled_result={'PASS' if passed else 'FAIL'} "
                      "certificate=NOT_ESTABLISHED")
        for index in range(258,262):
            a=audits[index]
            print(f"M7 adaptive_stress backend={label} id={index} "
                  f"p_input={rows[index]['p0']} stored_root={a['root']} "
                  + " ".join(f"{m}_p={a[m].get('p','FAILED')} "
                             f"{m}_root={a[m].get('root_error','NA')} "
                             f"{m}_eos={a[m].get('eos','NA')}" for m in METHODS))
        mismatch = {method:0 for method in ("filter","state")}
        for index in range(358):
            for method in mismatch:
                a,b=audits[index][method],audits[index][method+"_shadow"]
                mismatch[method]+=a.get("p")!=b.get("p") or a["status"]!=b["status"]
        print(f"M7 adaptive_shadow backend={label} result_mismatches={mismatch} "
              f"sampled_result={'PASS' if all(x==0 for x in mismatch.values()) else 'FAIL'}")
    return audits


def compare(cpu,cuda):
    for method in METHODS:
        max_pressure=(0.0,-1)
        max_scaled=(0.0,-1,"")
        status=0
        for index in range(358):
            a,b=cpu[index],cuda[index]
            status+=a[f"{method}_status"]!=b[f"{method}_status"]
            pa,pb=float(a[f"{method}_p"]),float(b[f"{method}_p"])
            error=abs(pa-pb)/max(abs(pa),abs(pb),1e-300)
            if error>max_pressure[0]:max_pressure=error,index
            for field in ("rho","v0","v1","v2","p"):
                x,y=float(a[f"{method}_{field}"]),float(b[f"{method}_{field}"])
                difference=abs(x-y)/max(1.0,abs(x),abs(y))
                if difference>max_scaled[0]:max_scaled=difference,index,field
        print(f"M7 adaptive_cpu_cuda method={method} "
              f"status_mismatches={status} max_scaled_field={max_scaled} "
              f"max_pressure_relative={max_pressure} "
              f"scaled_target_1e-10={'PASS' if status==0 and max_scaled[0]<=1e-10 else 'FAIL'}")


def main():
    if len(sys.argv)!=5:
        raise SystemExit("usage: audit_grhd_adaptive.py CPU_STUDY CUDA_STUDY CPU_ROOTS CUDA_ROOTS")
    cpu,cuda=parse(sys.argv[1]),parse(sys.argv[2])
    cpu_audit=summary("cpu",cpu)
    cuda_audit=summary("cuda",cuda)
    for path,audit in ((sys.argv[3],cpu_audit),(sys.argv[4],cuda_audit)):
        with open(path,"w",encoding="utf-8") as stream:
            for index in range(358):
                stream.write(f"{index} {float(audit[index]['root']):.17g}\n")
        print(f"M7 adaptive_reference_roots path={path} count=358")
    compare(cpu,cuda)


if __name__=="__main__":
    main()
