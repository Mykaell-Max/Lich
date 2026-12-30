#!/usr/bin/env python3
"""M7 diagnostic only: decompose stored-FP64 GRHD recovery and EOS errors.

References: Valencia gamma-law state in D039-D045 and the frozen M7 Stage A
plan. All printed binary64 inputs are converted exactly with Decimal.from_float.
No production algorithm, fixture, tolerance, or status is changed here.
"""

import csv
import math
import sys
from decimal import Decimal, localcontext

from audit_grhd_adaptive import METHODS, parse
from diagnose_grhd_eos import conserved, dot_metric, exact, fp64_eos, metric, recover

LIMIT = Decimal("1e-10")


def components(row):
    gamma = exact(row["Gamma"])
    g, inverse_exact, sqrt_exact = metric(row)
    inverse = [[exact(row[f"inv{i}{j}"]) for j in range(3)] for i in range(3)]
    sqrt_stored = exact(row["sqrtgamma"])
    bar = [exact(row["UbarD"])] + [exact(row[f"UbarS{i}"]) for i in range(3)] + [exact(row["UbarTau"])]
    return gamma, g, inverse, inverse_exact, sqrt_stored, sqrt_exact, bar


def rel(a, b):
    return abs(a-b)/max(abs(b), Decimal("1e-100"))


def eos_high(row, primitive):
    """Independent energy-balance EOS from exact stored inputs and primitive.

    This uses the stored metric contraction; the separate pressure-root
    reference uses the stored inverse. Their difference is measured below.
    """
    rho, v, p = primitive
    gamma, g, _, _, sqrt_stored, _, bar = components(row)
    D = bar[0]/sqrt_stored
    tau = bar[4]/sqrt_stored
    v2 = dot_metric(g, v)
    if not (rho > 0 and p > 0 and 0 <= v2 < 1):
        raise ValueError("nonphysical diagnostic primitive")
    W = 1/(1-v2).sqrt()
    w2m1 = W*W*v2
    wm1 = w2m1/(W+1)
    kinetic = D*wm1
    pressure_work = p*w2m1
    numerator = tau-kinetic-pressure_work
    epsilon = numerator/(D*W)
    p_eos = (gamma-1)*rho*epsilon
    residual = abs(p-p_eos)/max(abs(p), abs(p_eos), Decimal("1e-100"))
    scale = abs(tau)+abs(kinetic)+abs(pressure_work)
    condition = (abs(tau)+abs(kinetic)+abs(pressure_work))/max(abs(numerator), Decimal("1e-100"))
    return {"eos":residual, "D":D, "tau":tau, "v2":v2, "W":W,
            "wm1":wm1, "w2m1":w2m1, "kinetic":kinetic,
            "pressure_work":pressure_work, "N":numerator, "kappa_N":condition,
            "thermal_to_kinetic":abs(numerator)/max(abs(kinetic), Decimal("1e-100")),
            "thermal_to_total":abs(numerator)/scale}


def eos_float(row, primitive):
    rho, v, p = primitive
    return (fp64_eos(row, False, (rho, v, p))[0],
            fp64_eos(row, True, (rho, v, p))[0])


def fixed_pressure(row, pressure, high):
    gamma, g, inverse, _, sqrt_stored, _, bar = components(row)
    if high:
        D, *rest = [x/sqrt_stored for x in bar]
        S, tau = rest[:3], rest[3]
        q = (D+tau)+Decimal.from_float(float(pressure))
        v = [sum(inverse[i][j]*S[j] for j in range(3))/q for i in range(3)]
        v2 = dot_metric(g, v)
        rho = D*(1-v2).sqrt()
        return float(rho), [float(x) for x in v], float(pressure)
    d = float(bar[0])/float(sqrt_stored)
    tau = float(bar[4])/float(sqrt_stored)
    S = [float(bar[i+1])/float(sqrt_stored) for i in range(3)]
    inv = [[float(x) for x in line] for line in inverse]
    raised = []
    for i in range(3):
        value = 0.0
        for j in range(3):
            value += inv[i][j]*S[j]
        raised.append(value)
    q = (d+tau)+float(pressure)
    v = [x/q for x in raised]
    gf = [[float(x) for x in line] for line in g]
    v2 = 0.0
    for i in range(3):
        for j in range(3):
            v2 += gf[i][j]*v[i]*v[j]
    return d*math.sqrt(1-v2), v, float(pressure)


def intermediate_errors(row, primitive):
    """Compare named Python-binary64 intermediates with exact-input Decimal.

    Ordinary Python operations here model separately rounded binary64; they
    are not claimed to reproduce backend FMA/contraction choices bitwise.
    """
    rho, velocity, pressure = primitive
    gamma, g, inv, _, sqrt_stored, _, bar = components(row)
    D = bar[0]/sqrt_stored
    S = [x/sqrt_stored for x in bar[1:4]]
    tau = bar[4]/sqrt_stored
    p = Decimal.from_float(float(pressure))
    v = [Decimal.from_float(float(x)) for x in velocity]
    raised = [sum(inv[i][j]*S[j] for j in range(3)) for i in range(3)]
    s2 = sum(S[i]*raised[i] for i in range(3))
    q = (tau+D)+p
    v2_momentum = s2/(q*q)
    v2_metric = dot_metric(g,v)
    W = 1/(1-v2_metric).sqrt()
    wm1 = W*W*v2_metric/(W+1)
    w2m1 = W*W*v2_metric
    kinetic = D*wm1
    pressure_work = p*w2m1
    N = tau-kinetic-pressure_work
    # Use the same nesting as the source where specified, but record that a
    # host/device compiler can contract ordinary arithmetic differently.
    sf = float(sqrt_stored)
    df = float(bar[0])/sf
    tf = float(bar[4])/sf
    Sm = [float(x)/sf for x in bar[1:4]]
    invf = [[float(x) for x in line] for line in inv]
    raisedf = []
    for i in range(3):
        x = 0.0
        for j in range(3):
            x += invf[i][j]*Sm[j]
        raisedf.append(x)
    s2f = 0.0
    for i in range(3):
        s2f += Sm[i]*raisedf[i]
    qf = (tf+df)+pressure
    v2mf = s2f/(qf*qf)
    gf = [[float(x) for x in line] for line in g]
    v2gf = sum(gf[i][j]*velocity[i]*velocity[j]
                for i in range(3) for j in range(3))
    Wf = 1/math.sqrt(1-v2gf)
    wm1f = Wf*Wf*v2gf/(Wf+1)
    w2m1f = Wf*Wf*v2gf
    kf = df*wm1f
    pf = pressure*w2m1f
    Nf = (tf-kf)-pf
    hp = {"D":D,"tau":tau,"S2":s2,"Q":q,"v2_momentum":v2_momentum,
          "v2_metric":v2_metric,"W":W,"W_minus_1":wm1,"W2_minus_1":w2m1,
          "kinetic":kinetic,"pressure_work":pressure_work,"N":N}
    fp = {"D":df,"tau":tf,"S2":s2f,"Q":qf,"v2_momentum":v2mf,
          "v2_metric":v2gf,"W":Wf,"W_minus_1":wm1f,"W2_minus_1":w2m1f,
          "kinetic":kf,"pressure_work":pf,"N":Nf}
    result={}
    for key, reference in hp.items():
        observed=Decimal.from_float(fp[key])
        result[f"{key}_abs_error"]=abs(observed-reference)
        result[f"{key}_rel_error"]=rel(observed,reference)
    result["v2_interpretation_gap"]=abs(v2_metric-v2_momentum)
    return result


def primitive_error(a, b):
    return max(rel(Decimal.from_float(float(x)), Decimal.from_float(float(y)))
               for x, y in zip([a[0], *a[1], a[2]], [b[0], *b[1], b[2]]))


def reencode(row, primitive):
    gamma, g, _, _, sqrt_stored, _, bar = components(row)
    rho, v, p = primitive
    values = conserved(Decimal.from_float(float(rho)),
                       [Decimal.from_float(float(x)) for x in v],
                       Decimal.from_float(float(p)), gamma, g, sqrt_stored)
    return [(abs(a-b),
             abs(a-b)/max(abs(b), Decimal("1e-100")),
             abs(a-b)/max(Decimal(1),abs(a),abs(b)))
            for a,b in zip(values,bar)]


def parse_fixed(path):
    rows={}
    for line in open(path,encoding="utf-8"):
        if line.startswith("adaptive_fixed "):
            row=dict(token.split("=",1) for token in line.split()[1:])
            index=int(row["id"])
            if index in rows:
                raise ValueError(f"duplicate fixed row {index}")
            rows[index]=row
    if set(rows)!=set(range(358)):
        raise ValueError(f"expected 358 fixed rows in {path}")
    return rows


def inverse_defect(row):
    _, g, inverse, exact_inverse, sqrt_stored, sqrt_exact, _ = components(row)
    identity = max(abs(sum(g[i][k]*inverse[k][j] for k in range(3))
                       - (1 if i==j else 0)) for i in range(3) for j in range(3))
    inverse_delta = max(abs(inverse[i][j]-exact_inverse[i][j])
                        for i in range(3) for j in range(3))
    return identity, inverse_delta, rel(sqrt_stored,sqrt_exact), rel(
        sqrt_stored*sqrt_stored,sqrt_exact*sqrt_exact)


def analyse(row, fixed_row):
    gamma, g, inverse, inverse_exact, sqrt_stored, sqrt_exact, bar = components(row)
    hp = recover(bar,sqrt_stored,inverse,gamma)
    hp_exact_inverse = recover(bar,sqrt_stored,inverse_exact,gamma)
    p_round = float(hp[2])
    hp_round = (float(hp[0]), [float(x) for x in hp[1]], p_round)
    fixed_fp = fixed_pressure(row,p_round,False)
    fixed_hp = fixed_pressure(row,p_round,True)
    original = (exact(row["rho0"]), [exact(row[f"v0{i}"]) for i in range(3)],
                exact(row["p0"]))
    constructed = conserved(*original,gamma,g,sqrt_exact)
    constructed_root = recover(constructed,sqrt_exact,inverse_exact,gamma)
    ident, inv_delta, sqrt_delta, det_delta = inverse_defect(row)
    result = {"id":int(row["id"]), "kind":row["kind"],
              "input_rho":original[0],"input_p":original[2],
              "root":hp[2], "root_exact_inverse_delta":rel(hp_exact_inverse[2],hp[2]),
              "constructed_root_delta":rel(constructed_root[2],hp[2]),
              "constructed_rho_delta":rel(constructed_root[0],hp[0]),
              "constructed_velocity_delta":max(rel(a,b) for a,b in zip(constructed_root[1],hp[1])),
              "constructed_conserved_scaled":max(abs(a-b)/max(Decimal(1),abs(a),abs(b))
                                                  for a,b in zip(constructed,bar)),
              "input_pressure_delta":rel(original[2],hp[2]),
              "inverse_identity":ident,"inverse_delta":inv_delta,
              "sqrtgamma_delta":sqrt_delta,"determinant_delta":det_delta}
    result["root_rho"]=hp[0]
    for i in range(3):
        result[f"input_v{i}"]=original[1][i]
        result[f"root_v{i}"]=hp[1][i]
    result["hp_root_eos_high"]=eos_high(row,hp[:3])["eos"]
    for name, primitive in (("rounded",hp_round),("fixed_fp",fixed_fp),
                            ("fixed_hp",fixed_hp)):
        fprod,fstable = eos_float(row,primitive)
        e=eos_high(row,(Decimal.from_float(primitive[0]),
                        [Decimal.from_float(x) for x in primitive[1]],
                        Decimal.from_float(primitive[2])))
        result[f"{name}_eos_production"]=fprod
        result[f"{name}_eos_stable"]=fstable
        result[f"{name}_eos_high"]=e["eos"]
        result[f"{name}_rho"]=primitive[0]
        result[f"{name}_p"]=primitive[2]
        for i in range(3):
            result[f"{name}_v{i}"]=primitive[1][i]
        errors=reencode(row,primitive)
        result[f"{name}_reencode_component"]=max(x[1] for x in errors)
        result[f"{name}_reencode_scaled"]=max(x[2] for x in errors)
        for component, (absolute,relative,scaled) in zip(
                ("D","S0","S1","S2","tau"),errors):
            result[f"{name}_reencode_{component}"]=relative
            result[f"{name}_reencode_{component}_absolute"]=absolute
            result[f"{name}_reencode_{component}_scaled"]=scaled
        result[f"{name}_primitive_delta"]=primitive_error(primitive,hp_round)
        if name=="rounded":
            for field in ("D","tau","v2","W","wm1","w2m1","kinetic",
                          "pressure_work","N","kappa_N","thermal_to_kinetic",
                          "thermal_to_total"):
                result[field]=e[field]
            result.update(intermediate_errors(row,primitive))
    for method in ("prod",*METHODS,"fixed_device"):
        source=fixed_row if method=="fixed_device" else row
        prefix="" if method=="fixed_device" else method+"_"
        status=int(source[f"{prefix}status"])
        result[f"{method}_status"]=status
        if status:
            continue
        primitive=(float(source[f"{prefix}rho"]),
                   [float(source[f"{prefix}v{i}"]) for i in range(3)],
                   float(source[f"{prefix}p"]))
        fprod,fstable=eos_float(row,primitive)
        e=eos_high(row,(Decimal.from_float(primitive[0]),
                        [Decimal.from_float(x) for x in primitive[1]],
                        Decimal.from_float(primitive[2])))
        result[f"{method}_pressure_root_error"]=rel(Decimal.from_float(primitive[2]),hp[2])
        result[f"{method}_eos_production"]=fprod
        result[f"{method}_eos_stable"]=fstable
        result[f"{method}_eos_high"]=e["eos"]
        result[f"{method}_rho"]=primitive[0]
        result[f"{method}_p"]=primitive[2]
        for i in range(3):
            result[f"{method}_v{i}"]=primitive[1][i]
        errors=reencode(row,primitive)
        result[f"{method}_reencode_component"]=max(x[1] for x in errors)
        result[f"{method}_reencode_scaled"]=max(x[2] for x in errors)
        for component, (absolute,relative,scaled) in zip(
                ("D","S0","S1","S2","tau"),errors):
            result[f"{method}_reencode_{component}"]=relative
            result[f"{method}_reencode_{component}_absolute"]=absolute
            result[f"{method}_reencode_{component}_scaled"]=scaled
        result[f"{method}_primitive_delta"]=primitive_error(primitive,hp_round)
    return result


def report(label, rows, fixed_rows, path):
    with localcontext() as context:
        context.prec=130
        data=[analyse(rows[i],fixed_rows[i]) for i in range(358)]
    with open(path,"w",newline="",encoding="utf-8") as stream:
        fields=list(dict.fromkeys(key for row in data for key in row))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    print(f"M7 adversarial backend={label} rows={len(data)} details={path}")
    for group, values in (("original",data[:262]),("adversarial",data[262:])):
        for method in ("rounded","fixed_fp","fixed_hp","fixed_device","prod",*METHODS):
            key=f"{method}_eos_high"
            valid=[x for x in values if key in x]
            if not valid:
                print(f"M7 adversarial backend={label} group={group} method={method} "
                      f"high_eos_failures=NA/0 failed_status={len(values)}")
                continue
            worst=max(valid,key=lambda x:x[key])
            failures=sum(x[key]>LIMIT for x in valid)
            print(f"M7 adversarial backend={label} group={group} method={method} "
                  f"high_eos_failures={failures}/{len(valid)} "
                  f"high_eos_max={worst[key]:.9e} id={worst['id']} "
                  f"fp64_production={worst[f'{method}_eos_production']:.9e} "
                  f"fp64_stable={worst[f'{method}_eos_stable']:.9e}")
        for key in ("inverse_identity","inverse_delta","sqrtgamma_delta",
                    "determinant_delta",
                    "root_exact_inverse_delta","constructed_root_delta",
                    "constructed_rho_delta","constructed_velocity_delta",
                    "constructed_conserved_scaled",
                    "input_pressure_delta","hp_root_eos_high","kappa_N","thermal_to_kinetic",
                    "thermal_to_total","rounded_reencode_component",
                    "v2_interpretation_gap", "D_rel_error", "tau_rel_error",
                    "S2_rel_error", "Q_rel_error", "v2_momentum_rel_error",
                    "v2_metric_rel_error", "W_rel_error", "W_minus_1_rel_error",
                    "W2_minus_1_rel_error", "kinetic_rel_error",
                    "pressure_work_rel_error", "N_rel_error"):
            if key in ("thermal_to_kinetic","thermal_to_total"):
                extreme=min(values,key=lambda x:x[key])
            else:
                extreme=max(values,key=lambda x:x[key])
            print(f"M7 adversarial backend={label} group={group} "
                  f"metric={key} value={extreme[key]:.9e} id={extreme['id']}")
        for term in ("D","tau","S2","Q","v2_momentum","v2_metric","W",
                     "W_minus_1","W2_minus_1","kinetic","pressure_work","N"):
            key=f"{term}_abs_error"
            worst=max(values,key=lambda x:x[key])
            print(f"M7 adversarial backend={label} group={group} "
                  f"term={term} fp64_abs_error_max={worst[key]:.9e} "
                  f"id={worst['id']}")
        for component in ("D","S0","S1","S2","tau"):
            key=f"dd_reencode_{component}"
            worst=max(values,key=lambda x:x[key])
            print(f"M7 adversarial backend={label} group={group} "
                  f"component={component} dd_reencode_relative_max={worst[key]:.9e} "
                  f"id={worst['id']}")
            key=f"dd_reencode_{component}_scaled"
            worst=max(values,key=lambda x:x[key])
            print(f"M7 adversarial backend={label} group={group} "
                  f"component={component} dd_reencode_scaled_max={worst[key]:.9e} "
                  f"id={worst['id']}")
    for i in (260,262):
        x=data[i]
        print(f"M7 adversarial DETAIL backend={label} id={i} root={x['root']:.17e} "
              f"root_exact_inverse_delta={x['root_exact_inverse_delta']:.9e} "
              f"constructed_root_delta={x['constructed_root_delta']:.9e} "
              f"inverse_identity={x['inverse_identity']:.9e} kappa_N={x['kappa_N']:.9e}")
        for method in ("rounded","fixed_fp","fixed_hp","fixed_device","prod","dd"):
            if f"{method}_eos_high" not in x:
                print(f"M7 adversarial DETAIL backend={label} id={i} "
                      f"method={method} status={x[f'{method}_status']}")
            else:
                print(f"M7 adversarial DETAIL backend={label} id={i} method={method} "
                      f"eos_high={x[f'{method}_eos_high']:.9e} "
                      f"eos_production={x[f'{method}_eos_production']:.9e} "
                      f"eos_stable={x[f'{method}_eos_stable']:.9e} "
                      f"reencode_component={x[f'{method}_reencode_component']:.9e}")
    return data


def compare_inputs(cpu,cuda):
    keys=("Gamma","sqrtgamma","rho0","p0","UbarD","UbarTau") + tuple(
        f"{prefix}{i}" for prefix in ("v0","UbarS") for i in range(3)) + tuple(
        f"{prefix}{i}{j}" for prefix in ("g","inv") for i in range(3) for j in range(3))
    differences=[]
    for i in range(358):
        for key in keys:
            if float(cpu[i][key]).hex()!=float(cuda[i][key]).hex():
                differences.append((i,key))
    print(f"M7 adversarial CPU_CUDA input_fields={len(keys)} "
          f"bitwise_differences={len(differences)} "
          f"affected_fixtures={len({i for i,_ in differences})} "
          f"first_12={differences[:12]}")
    return differences


def main():
    if len(sys.argv)!=7:
        raise SystemExit("usage: diagnose_grhd_adversarial.py CPU_STUDY CUDA_STUDY CPU_FIXED CUDA_FIXED CPU_CSV CUDA_CSV")
    cpu,cuda=parse(sys.argv[1]),parse(sys.argv[2])
    cpu_fixed,cuda_fixed=parse_fixed(sys.argv[3]),parse_fixed(sys.argv[4])
    differences=compare_inputs(cpu,cuda)
    a=report("cpu",cpu,cpu_fixed,sys.argv[5])
    b=report("cuda",cuda,cuda_fixed,sys.argv[6])
    for key in ("rounded_eos_high","fixed_fp_eos_high","fixed_hp_eos_high",
                "dd_eos_high","dd_eos_production"):
        value,i=max((abs(a[j][key]-b[j][key]),j) for j in range(358))
        print(f"M7 adversarial CPU_CUDA key={key} max_delta={value:.9e} id={i}")
    print("M7 adversarial conclusion=DIAGNOSTIC_ONLY_STAGE_A_BLOCKED "
          f"cross_backend_device_recovery={'REQUIRED' if differences else 'NOT_REQUIRED'}")


if __name__=="__main__":
    main()
