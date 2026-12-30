#!/usr/bin/env python3
"""Independent M7 geometry-consistent reference; diagnostic only.

Exact stored binary64 values are lifted to 130-digit Decimal arithmetic.
The authoritative-G reference uses a fresh Cholesky solve G*x=S, never the
stored inverse. The established stored-H reference is retained separately.
"""

import csv
import math
import sys
from decimal import Decimal, localcontext

from audit_grhd_adaptive import parse
from diagnose_grhd_eos import conserved, dot_metric, exact, fp64_eos, metric, recover
from diagnose_grhd_adversarial import eos_high

LIMIT_EOS = Decimal("1e-10")
ORDINARY_REENCODE = Decimal("1e-9")
STRESS_REENCODE = Decimal("1e-6")


def cholesky(g):
    lower = [[Decimal(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(i+1):
            value = g[i][j]-sum(lower[i][k]*lower[j][k] for k in range(j))
            if i==j:
                if value<=0:
                    raise ValueError("non-positive Cholesky pivot")
                lower[i][j]=value.sqrt()
            else:
                lower[i][j]=value/lower[j][j]
    return lower


def solve(lower, right):
    y=[]
    for i in range(3):
        y.append((right[i]-sum(lower[i][k]*y[k] for k in range(i))) /
                 lower[i][i])
    x=[Decimal(0)]*3
    for i in (2,1,0):
        x[i]=((y[i]-sum(lower[k][i]*x[k] for k in range(i+1,3))) /
              lower[i][i])
    return y,x


def root_from_s2(D,tau,s2,gamma):
    E=D+tau
    if not (D>0 and s2>=0 and E>0 and E*E>D*D+s2):
        raise ValueError("inadmissible high-precision conserved state")

    def residual(p):
        q=E+p
        W=1/(1-s2/(q*q)).sqrt()
        rho=D/W
        h=1+gamma*p/((gamma-1)*rho)
        return rho*h*W*W-p-E

    low,high=Decimal(0),max(Decimal(1),E)
    if residual(low)>=0:
        raise ValueError("nonnegative lower pressure residual")
    for _ in range(128):
        if residual(high)>0:
            break
        high*=2
    else:
        raise ValueError("unbracketed pressure root")
    for _ in range(480):
        mid=(low+high)/2
        if mid==low or mid==high:
            break
        if residual(mid)<0:
            low=mid
        else:
            high=mid
    return (low+high)/2


def recover_covariant(bar,sqrt_gamma,gamma,g):
    lower=cholesky(g)
    D,S0,S1,S2,tau=[x/sqrt_gamma for x in bar]
    S=[S0,S1,S2]
    y,x=solve(lower,S)
    s2=sum(z*z for z in y)
    s2_other=sum(S[i]*x[i] for i in range(3))
    p=root_from_s2(D,tau,s2,gamma)
    q=tau+D+p
    W=1/(1-s2/(q*q)).sqrt()
    rho=D/W
    v=[z/q for z in x]
    return {"rho":rho,"v":v,"p":p,"W":W,"s2":s2,"s2_solve":s2_other,
            "D":D,"tau":tau,"S":S,"x":x,"lower":lower}


def scaled(a,b):
    return abs(a-b)/max(Decimal(1),abs(a),abs(b))


def relative(a,b):
    return abs(a-b)/max(abs(b),Decimal("1e-100"))


def primitive_tuple(state):
    return state["rho"],state["v"],state["p"]


def round_primitive(state):
    return (float(state["rho"]),[float(z) for z in state["v"]],
            float(state["p"]))


def round_exact(primitive):
    rho,v,p=primitive
    return (Decimal.from_float(rho),[Decimal.from_float(z) for z in v],
            Decimal.from_float(p))


def evaluate(row,primitive,g,sqrt_gamma,bar,gamma):
    converted=conserved(*primitive,gamma,g,sqrt_gamma)
    errors=[scaled(a,b) for a,b in zip(converted,bar)]
    eos=eos_high(row,primitive)["eos"]
    v2=dot_metric(g,primitive[1])
    physical=primitive[0]>0 and primitive[2]>0 and 0<=v2<1
    return eos,max(errors),errors,physical


def reencode_python_fp64(primitive,g,sqrt_gamma,bar,gamma):
    """Separately rounded binary64 model of grhd::to_conserved, not a device run."""
    rho,v,p=primitive
    gf=[[float(z) for z in line] for line in g]
    sg=float(sqrt_gamma)
    gm=float(gamma)
    v2=0.0
    for i in range(3):
        for j in range(3):
            v2+=gf[i][j]*v[i]*v[j]
    W=1/math.sqrt(1-v2)
    H=(rho+gm*p/(gm-1))*W*W
    D=rho*W
    S=[]
    for i in range(3):
        covariant=0.0
        for j in range(3):
            covariant+=gf[i][j]*v[j]
        S.append(H*covariant)
    tau=H-p-D
    encoded=[sg*D]+[sg*x for x in S]+[sg*tau]
    errors=[scaled(Decimal.from_float(value),target)
            for value,target in zip(encoded,bar)]
    return max(errors),errors


def inspect(row):
    g,computed_inverse,sqrt_det=metric(row)
    H=[[exact(row[f"inv{i}{j}"]) for j in range(3)] for i in range(3)]
    sqrt_stored=exact(row["sqrtgamma"])
    bar=[exact(row["UbarD"])] + [exact(row[f"UbarS{i}"])
                                       for i in range(3)] + [exact(row["UbarTau"])]
    gamma=exact(row["Gamma"])
    cov=recover_covariant(bar,sqrt_stored,gamma,g)
    old=recover(bar,sqrt_stored,H,gamma)
    old_p=old[2]
    q=old[2]+cov["D"]+cov["tau"]
    S=cov["S"]
    Hs=[sum(H[i][j]*S[j] for j in range(3)) for i in range(3)]
    vi2=sum(S[i]*Hs[i] for i in range(3))/(q*q)
    v_from_H=[z/q for z in Hs]
    vg2=dot_metric(g,v_from_H)
    delta=vg2-vi2
    algebra=sum(S[i]*(sum(H[k][i]*sum(g[k][l]*Hs[l]
                                        for l in range(3)) for k in range(3))-Hs[i])
                for i in range(3))/(q*q)
    residual=max(abs(sum(g[i][k]*H[k][j] for k in range(3))-
                     (1 if i==j else 0)) for i in range(3) for j in range(3))
    W_inverse=1/(1-vi2).sqrt()
    W_metric=1/(1-vg2).sqrt()
    original=(exact(row["rho0"]),[exact(row[f"v0{i}"]) for i in range(3)],
              exact(row["p0"]))
    bar_constructed=conserved(*original,gamma,g,sqrt_det)
    from_constructed=recover_covariant(bar_constructed,sqrt_det,gamma,g)
    with_sqrt_det=recover_covariant(bar,sqrt_det,gamma,g)
    unrounded=primitive_tuple(cov)
    rounded=round_primitive(cov)
    rounded_exact=round_exact(rounded)
    hp_eos,hp_reenc,_,hp_physical=evaluate(row,unrounded,g,sqrt_stored,bar,gamma)
    eos_round,reenc_round,components,physical=evaluate(
        row,rounded_exact,g,sqrt_stored,bar,gamma)
    fp_prod,_,_=fp64_eos(row,False,rounded)
    fp_stable,_,_=fp64_eos(row,True,rounded)
    fp_reenc,fp_components=reencode_python_fp64(
        rounded,g,sqrt_stored,bar,gamma)
    old_energy=eos_high(row,old[:3])
    cov_energy=eos_high(row,unrounded)
    eos_old=old_energy["eos"]
    solve_residual=max(abs(sum(g[i][j]*cov["x"][j] for j in range(3))-S[i])
                       for i in range(3))
    g_norm=max(sum(abs(z) for z in line) for line in g)
    inverse_norm=max(sum(abs(z) for z in line) for line in computed_inverse)
    solve_forward=max(abs(Hs[i]-cov["x"][i]) for i in range(3))/max(
        max(abs(z) for z in cov["x"]),Decimal("1e-100"))
    solve_scale=max(Decimal(1),max(abs(z) for z in S),
                    g_norm*max(abs(z) for z in cov["x"]))
    cholesky_residual=max(abs(g[i][j]-sum(cov["lower"][i][k]*
                     cov["lower"][j][k] for k in range(3)))
                     for i in range(3) for j in range(3))
    group="moderate" if int(row["id"])<258 else (
        "stress" if int(row["id"])<262 else "adversarial")
    reenc_limit=ORDINARY_REENCODE if group=="moderate" else STRESS_REENCODE
    answer={"id":int(row["id"]),"group":group,
            "root_stored_inverse":old_p,"root_covariant":cov["p"],
            "root_pressure_delta":relative(old_p,cov["p"]),
            "root_constructed_delta":relative(from_constructed["p"],cov["p"]),
            "root_sqrt_det_delta":relative(with_sqrt_det["p"],cov["p"]),
            "sqrtgamma_relative_delta":relative(sqrt_stored,sqrt_det),
            "inverse_max_abs_delta":max(abs(H[i][j]-computed_inverse[i][j])
                                     for i in range(3) for j in range(3)),
            "inverse_identity_max_abs":residual,
            "v2_inverse":vi2,"v2_metric":vg2,"delta_v2":delta,
            "delta_v2_abs":abs(delta),
            "delta_v2_identity_error":abs(delta-algebra),
            "W_inverse":W_inverse,"W_metric":W_metric,
            "W_relative_delta":relative(W_metric,W_inverse),
            "epsilon_old_metric":old_energy["N"]/(old_energy["D"]*W_metric),
            "epsilon_covariant":cov_energy["N"]/(cov_energy["D"]*cov["W"]),
            "metric_condition_inf":g_norm*inverse_norm,
            "solve_backward_scaled":solve_residual/solve_scale,
            "stored_inverse_solution_forward_relative":solve_forward,
            "cholesky_factor_abs_residual":cholesky_residual,
            "s2_cholesky_identity_error":abs(cov["s2"]-cov["s2_solve"]),
            "hp_eos":hp_eos,"hp_reencode_scaled":hp_reenc,
            "rounded_eos_high":eos_round,"rounded_eos_fp64_production":fp_prod,
            "rounded_eos_fp64_stable":fp_stable,
            "rounded_reencode_scaled":reenc_round,
            "rounded_reencode_python_fp64_scaled":fp_reenc,
            "rounded_physical":physical,"hp_physical":hp_physical,
            "rounded_simultaneous_high":physical and eos_round<=LIMIT_EOS and
                                         reenc_round<=reenc_limit,
            "rounded_simultaneous_fp64_production":physical and
                Decimal.from_float(fp_prod)<=LIMIT_EOS and fp_reenc<=reenc_limit,
            "rounded_simultaneous_fp64_stable":physical and
                Decimal.from_float(fp_stable)<=LIMIT_EOS and fp_reenc<=reenc_limit,
            "stored_inverse_eos_high":eos_old,
            "original_pressure_relative":relative(cov["p"],original[2]),
            "rho_high":cov["rho"],"p_high":cov["p"],
            "rho_rounded":rounded_exact[0],"p_rounded":rounded_exact[2]}
    for i in range(3):
        answer[f"v_high_{i}"]=cov["v"][i]
        answer[f"v_rounded_{i}"]=rounded_exact[1][i]
    for name,value,fp_value in zip(("D","S0","S1","S2","tau"),
                                   components,fp_components):
        answer[f"reencode_{name}_scaled"]=value
        answer[f"reencode_python_fp64_{name}_scaled"]=fp_value
    return answer


def maximum(rows,key):
    row=max(rows,key=lambda item:item[key])
    return row[key],row["id"]


def summarize(label,rows,path):
    with open(path,"w",newline="",encoding="utf-8") as output:
        writer=csv.DictWriter(output,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"M7 geometry source={label} fixtures={len(rows)} details={path}")
    for group in ("moderate","stress","adversarial"):
        selected=[row for row in rows if row["group"]==group]
        for key in ("inverse_identity_max_abs","inverse_max_abs_delta",
                    "metric_condition_inf","solve_backward_scaled",
                    "stored_inverse_solution_forward_relative",
                    "cholesky_factor_abs_residual",
                    "delta_v2_abs","delta_v2_identity_error","W_relative_delta",
                    "root_pressure_delta","root_constructed_delta",
                    "root_sqrt_det_delta","sqrtgamma_relative_delta",
                    "stored_inverse_eos_high","hp_eos","rounded_eos_high",
                    "rounded_eos_fp64_production","rounded_eos_fp64_stable",
                    "rounded_reencode_scaled","rounded_reencode_python_fp64_scaled",
                    "original_pressure_relative"):
            value,fixture=maximum(selected,key)
            print(f"M7 geometry source={label} group={group} metric={key} "
                  f"maximum={value:.9e} id={fixture}")
        for key in ("rounded_simultaneous_high",
                    "rounded_simultaneous_fp64_production",
                    "rounded_simultaneous_fp64_stable"):
            passed=sum(bool(row[key]) for row in selected)
            failed=[row["id"] for row in selected if not row[key]]
            print(f"M7 geometry source={label} group={group} criterion={key} "
                  f"pass={passed}/{len(selected)} failed_ids={failed}")
        limit=ORDINARY_REENCODE if group=="moderate" else STRESS_REENCODE
        for key,threshold in (("hp_eos",LIMIT_EOS),("rounded_eos_high",LIMIT_EOS),
                              ("rounded_eos_fp64_production",LIMIT_EOS),
                              ("rounded_eos_fp64_stable",LIMIT_EOS),
                              ("rounded_reencode_scaled",limit),
                              ("rounded_reencode_python_fp64_scaled",limit)):
            passed=sum(row[key]<=threshold for row in selected)
            print(f"M7 geometry source={label} group={group} criterion={key} "
                  f"pass={passed}/{len(selected)} limit={threshold}")
    for i in (260,262):
        row=rows[i]
        print("M7 geometry DETAIL source={} id={} root_H={:.17e} root_G={:.17e} "
              "delta_v2={:.9e} inverse_defect={:.9e} W_delta={:.9e} "
              "old_eos={:.9e} hp_eos={:.9e} rounded_eos_high={:.9e} "
              "rounded_eos_fp64_production={:.9e} rounded_eos_fp64_stable={:.9e} "
              "rounded_reencode={:.9e} simultaneous_high={}".format(
                  label,i,row["root_stored_inverse"],row["root_covariant"],
                  row["delta_v2"],row["inverse_identity_max_abs"],
                  row["W_relative_delta"],row["stored_inverse_eos_high"],
                  row["hp_eos"],row["rounded_eos_high"],
                  row["rounded_eos_fp64_production"],
                  row["rounded_eos_fp64_stable"],
                  row["rounded_reencode_scaled"],
                  row["rounded_simultaneous_high"]))


def main():
    if len(sys.argv)!=5:
        raise SystemExit("usage: diagnose_grhd_geometry_contract.py CPU_STUDY CUDA_STUDY CPU_CSV CUDA_CSV")
    with localcontext() as context:
        context.prec=130
        cpu=parse(sys.argv[1])
        cuda=parse(sys.argv[2])
        for label,source,path in (("cpu",cpu,sys.argv[3]),
                                  ("cuda",cuda,sys.argv[4])):
            rows=[inspect(source[i]) for i in range(358)]
            summarize(label,rows,path)
    print("M7 geometry result=DIAGNOSTIC_ONLY STAGE_A=BLOCKED "
          "PRODUCTION_METHOD=UNSELECTED")


if __name__=="__main__":
    main()
