#!/usr/bin/env python3
"""Export and audit exact-binary64 M7 cross-backend recovery replays.

The public code remains diagnostic only. Each replay uses identical serialized
stored conserved, metric, inverse, densitization and EOS inputs on both devices.
"""

import sys
from collections import Counter
from decimal import Decimal, localcontext

from audit_grhd_adaptive import parse
from diagnose_grhd_eos import exact, recover

FIELDS = ("Gamma","sqrtgamma","UbarD","UbarS0","UbarS1","UbarS2",
          "UbarTau") + tuple(f"g{i}{j}" for i in range(3) for j in range(3)) + \
         tuple(f"inv{i}{j}" for i in range(3) for j in range(3))
METHODS = ("prod","dd","filter")
PRIMITIVE = ("rho","p","v0","v1","v2")


def export(study, path):
    rows=parse(study)
    with open(path,"w",encoding="ascii",newline="\n") as stream:
        for i in range(358):
            stream.write(" ".join([str(i)] +
                         [float(rows[i][key]).hex() for key in FIELDS])+"\n")
    print(f"M7 cross export={path} rows=358 binary64_fields={len(FIELDS)}")


def parse_output(path, source, backend):
    rows={}
    for line in open(path,encoding="utf-8"):
        if line.startswith("cross_case "):
            row=dict(token.split("=",1) for token in line.split()[1:])
            i=int(row["id"])
            if i in rows or row["source"]!=source or row["backend"]!=backend:
                raise ValueError(f"invalid or duplicate cross row in {path}: {i}")
            rows[i]=row
    if set(rows)!=set(range(358)):
        raise ValueError(f"expected 358 rows from {source}/{backend} in {path}")
    return rows


def root(row):
    gamma=exact(row["Gamma"])
    sqrtg=exact(row["sqrtgamma"])
    inverse=[[exact(row[f"inv{i}{j}"]) for j in range(3)] for i in range(3)]
    conserved=[exact(row["UbarD"])] + [exact(row[f"UbarS{i}"])
                                        for i in range(3)] + [exact(row["UbarTau"])]
    return recover(conserved,sqrtg,inverse,gamma)[2]


def compare(study_cpu, study_cuda, cpu_cpu, cpu_cuda, cuda_cpu, cuda_cuda):
    studies={"cpu":parse(study_cpu),"cuda":parse(study_cuda)}
    records={
        ("cpu","OpenMP"):parse_output(cpu_cpu,"cpu","OpenMP"),
        ("cpu","Cuda"):parse_output(cpu_cuda,"cpu","Cuda"),
        ("cuda","OpenMP"):parse_output(cuda_cpu,"cuda","OpenMP"),
        ("cuda","Cuda"):parse_output(cuda_cuda,"cuda","Cuda"),
    }
    different=Counter()
    for i in range(358):
        for field in FIELDS:
            if float(studies["cpu"][i][field]).hex()!=float(studies["cuda"][i][field]).hex():
                different[field]+=1
    print(f"M7 cross input_bitwise_difference_by_field={dict(sorted(different.items()))}")
    with localcontext() as context:
        context.prec=130
        roots={source:[root(rows[i]) for i in range(358)]
               for source,rows in studies.items()}
        for source in ("cpu","cuda"):
            a,b=records[source,"OpenMP"],records[source,"Cuda"]
            for method in METHODS:
                mismatch=sum(a[i][method+"_status"]!=b[i][method+"_status"]
                             for i in range(358))
                peak_scaled=(Decimal(0),-1,"")
                peak_pressure=(Decimal(0),-1)
                root_error={backend:(Decimal(0),-1) for backend in ("OpenMP","Cuda")}
                bitwise_fields=0
                for i in range(358):
                    if a[i][method+"_status"]!="0" or b[i][method+"_status"]!="0":
                        continue
                    for field in PRIMITIVE:
                        x,y=exact(a[i][f"{method}_{field}"]),exact(b[i][f"{method}_{field}"])
                        if x==y:
                            bitwise_fields+=1
                        error=abs(x-y)/max(Decimal(1),abs(x),abs(y))
                        if error>peak_scaled[0]:
                            peak_scaled=error,i,field
                    pa,pb=exact(a[i][method+"_p"]),exact(b[i][method+"_p"])
                    pressure=abs(pa-pb)/max(abs(pa),abs(pb),Decimal("1e-100"))
                    if pressure>peak_pressure[0]:
                        peak_pressure=pressure,i
                    for backend,p in (("OpenMP",pa),("Cuda",pb)):
                        error=abs(p-roots[source][i])/max(abs(roots[source][i]),Decimal("1e-100"))
                        if error>root_error[backend][0]:
                            root_error[backend]=error,i
                print(f"M7 cross source={source} method={method} "
                      f"status_mismatches={mismatch} identical_fields={bitwise_fields}/1790 "
                      f"max_scaled={peak_scaled} max_pressure_relative={peak_pressure} "
                      f"root_error_cpu={root_error['OpenMP']} "
                      f"root_error_cuda={root_error['Cuda']}")
        for backend in ("OpenMP","Cuda"):
            a,b=records["cpu",backend],records["cuda",backend]
            for method in METHODS:
                peak=(Decimal(0),-1,"")
                for i in range(358):
                    for field in PRIMITIVE:
                        x,y=exact(a[i][f"{method}_{field}"]),exact(b[i][f"{method}_{field}"])
                        error=abs(x-y)/max(Decimal(1),abs(x),abs(y))
                        if error>peak[0]:
                            peak=error,i,field
                print(f"M7 cross construction_effect backend={backend} "
                      f"method={method} max_scaled={peak}")
    print("M7 cross conclusion=EMPIRICAL_IDENTICAL_INPUT_COMPARISON_ONLY "
          "CERTIFIED_SIGN_BOUND=NOT_ESTABLISHED STAGE_A=BLOCKED")


def main():
    if len(sys.argv)==4 and sys.argv[1]=="export":
        export(sys.argv[2],sys.argv[3])
    elif len(sys.argv)==8 and sys.argv[1]=="compare":
        compare(*sys.argv[2:])
    else:
        raise SystemExit("usage: compare_grhd_cross_inputs.py export STUDY OUTPUT | "
                         "compare CPU_STUDY CUDA_STUDY CPU_ON_CPU CPU_ON_CUDA "
                         "CUDA_ON_CPU CUDA_ON_CUDA")


if __name__=="__main__":
    main()
