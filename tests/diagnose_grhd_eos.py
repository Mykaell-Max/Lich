#!/usr/bin/env python3
"""Isolated 100-digit EOS conditioning study; never changes production states.

Every parsed 17-digit FP64 value is first round-tripped to a Python float,
then converted to an exact decimal representation of that binary float.
"""

import math
import sys
from decimal import Decimal, localcontext


def exact(text):
    return Decimal.from_float(float(text))


def parse(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("stress_case "):
                continue
            row = dict(token.split("=", 1) for token in line.split()[1:])
            index = int(row["id"])
            if index in rows:
                raise ValueError(f"duplicate fixture {index} in {path}")
            rows[index] = row
    if set(rows) != set(range(258, 262)):
        raise ValueError(f"expected all four stress cases in {path}")
    return rows


def metric(row):
    g = [[exact(row[f"g{i}{j}"]) for j in range(3)] for i in range(3)]
    a, b, c = g[0]
    d, e = g[1][1:]
    f = g[2][2]
    det = a*(d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d)
    if det <= 0:
        raise ValueError("nonpositive metric determinant")
    inverse = [
        [(d*f-e*e)/det, (c*e-b*f)/det, (b*e-c*d)/det],
        [(c*e-b*f)/det, (a*f-c*c)/det, (b*c-a*e)/det],
        [(b*e-c*d)/det, (b*c-a*e)/det, (a*d-b*b)/det],
    ]
    return g, inverse, det.sqrt()


def dot_metric(g, v):
    return sum(g[i][j]*v[i]*v[j] for i in range(3) for j in range(3))


def conserved(rho, v, p, gamma, g, sqrt_gamma):
    v2 = dot_metric(g, v)
    W = 1/(1-v2).sqrt()
    H = (rho + gamma*p/(gamma-1))*W*W
    D = rho*W
    momentum = [H*sum(g[i][j]*v[j] for j in range(3)) for i in range(3)]
    tau = H-p-D
    return [sqrt_gamma*x for x in [D, *momentum, tau]]


def recover(bar, sqrt_gamma, inverse, gamma):
    D, *rest = [x/sqrt_gamma for x in bar]
    momentum, tau = rest[:3], rest[3]
    E = D+tau
    s2 = sum(inverse[i][j]*momentum[i]*momentum[j]
             for i in range(3) for j in range(3))
    if D <= 0 or E*E <= D*D+s2:
        raise ValueError("inadmissible high-precision conserved state")

    def residual(p):
        q = E+p
        W = 1/(1-s2/(q*q)).sqrt()
        rho = D/W
        h = 1+gamma*p/((gamma-1)*rho)
        return rho*h*W*W-p-E

    low, high = Decimal(0), max(Decimal(1), E)
    if residual(low) >= 0:
        raise ValueError("high-precision lower pressure bracket")
    for _ in range(128):
        if residual(high) >= 0:
            break
        high *= 2
    else:
        raise ValueError("high-precision upper pressure bracket")
    for _ in range(400):
        mid = (low+high)/2
        if mid == low or mid == high:
            break
        if residual(mid) < 0:
            low = mid
        else:
            high = mid
    p = (low+high)/2
    q = E+p
    v = [sum(inverse[i][j]*momentum[j] for j in range(3))/q
         for i in range(3)]
    W = 1/(1-s2/(q*q)).sqrt()
    rho = D/W
    return rho, v, p, W, 1+gamma*p/((gamma-1)*rho)


def equation_residual(bar, sqrt_gamma, inverse, gamma, p):
    D, S0, S1, S2, tau = [x/sqrt_gamma for x in bar]
    momentum = [S0,S1,S2]
    s2 = sum(inverse[i][j]*momentum[i]*momentum[j]
             for i in range(3) for j in range(3))
    E = D+tau
    q = E+p
    W = 1/(1-s2/(q*q)).sqrt()
    rho = D/W
    h = 1+gamma*p/((gamma-1)*rho)
    return abs(rho*h*W*W-p-E)/p


def relative(a, b):
    return abs(a-b)/max(abs(b), Decimal("1e-100"))


def scaled(a, b):
    return abs(a-b)/max(Decimal(1),abs(a),abs(b))


def fp64_eos(row, alternative, primitive=None):
    gamma = float(row["Gamma"])
    if primitive is None:
        rho, p = float(row["rho1"]), float(row["p1"])
        v = [float(row[f"v1{i}"]) for i in range(3)]
    else:
        rho, v, p = primitive
    g = [[float(row[f"g{i}{j}"]) for j in range(3)] for i in range(3)]
    v2 = sum(g[i][j]*v[i]*v[j] for i in range(3) for j in range(3))
    W = 1/math.sqrt(1-v2)
    sqrt_gamma = float(row["sqrtgamma"])
    D = float(row["UbarD"])/sqrt_gamma
    tau = float(row["UbarTau"])/sqrt_gamma
    if alternative:
        W2minus1 = W*W*v2
        Wminus1 = W2minus1/(W+1)
        epsilon = (tau-D*Wminus1-p*W2minus1)/(D*W)
    else:
        E = (float(row["UbarD"])+float(row["UbarTau"]))/sqrt_gamma
        h = (E+p)/(D*W)
        epsilon = h-1-p/rho
    p_eos = (gamma-1)*rho*epsilon
    return abs(p-p_eos)/max(p,p_eos,1e-300), \
           abs(p-p_eos)/max(1,abs(p),abs(p_eos)), p_eos


def stable_float_root(row, use_stored_inverse):
    """Diagnostic FP64 bisection of the energy balance, never production code."""
    gamma = float(row["Gamma"])
    sqrt_gamma = float(row["sqrtgamma"])
    D = float(row["UbarD"])/sqrt_gamma
    tau = float(row["UbarTau"])/sqrt_gamma
    E = D+tau
    S = [float(row[f"UbarS{i}"])/sqrt_gamma for i in range(3)]
    if use_stored_inverse:
        inverse = [[float(row[f"inv{i}{j}"]) for j in range(3)]
                   for i in range(3)]
    else:
        _, inverse_hp, _ = metric(row)
        inverse = [[float(x) for x in row_inverse]
                   for row_inverse in inverse_hp]
    raised = [math.fsum(inverse[i][j]*S[j] for j in range(3))
              for i in range(3)]
    s2 = math.fsum(S[i]*raised[i] for i in range(3))
    factor = gamma/(gamma-1)

    def residual(p):
        q = E+p
        v2 = s2/(q*q)
        W = 1/math.sqrt(1-v2)
        W2minus1 = W*W*v2
        Wminus1 = W2minus1/(W+1)
        return math.fsum((tau, -D*Wminus1,
                          -p*(factor*(W*W)-1)))

    low, high = 0.0, max(1.0,E)
    if not residual(low) > 0:
        raise ValueError("stable FP64 lower bracket failed")
    for _ in range(128):
        if residual(high) < 0:
            break
        high *= 2
    else:
        raise ValueError("stable FP64 upper bracket failed")
    reason = "stagnation"
    for iteration in range(120):
        mid = low+0.5*(high-low)
        if mid == low or mid == high:
            break
        value = residual(mid)
        if not math.isfinite(value):
            raise ValueError("stable FP64 residual nonfinite")
        if value > 0:
            low = mid
        else:
            high = mid
    else:
        iteration = 120
        reason = "iteration_limit"
    p = low+0.5*(high-low)
    q = E+p
    v = [raised[i]/q for i in range(3)]
    g = [[float(row[f"g{i}{j}"]) for j in range(3)] for i in range(3)]
    v2 = math.fsum(g[i][j]*v[i]*v[j]
                   for i in range(3) for j in range(3))
    W = 1/math.sqrt(1-v2)
    rho = D/W
    W2minus1 = W*W*v2
    Wminus1 = W2minus1/(W+1)
    epsilon = math.fsum((tau,-D*Wminus1,-p*W2minus1))/(D*W)
    p_eos = (gamma-1)*rho*epsilon
    eos_relative = abs(p-p_eos)/max(p,p_eos,1e-300)
    return p, rho, v, eos_relative, iteration, reason, low, high


def describe(row):
    gamma = exact(row["Gamma"])
    rho0, p0 = exact(row["rho0"]), exact(row["p0"])
    v0 = [exact(row[f"v0{i}"]) for i in range(3)]
    rho1, p1 = exact(row["rho1"]), exact(row["p1"])
    v1 = [exact(row[f"v1{i}"]) for i in range(3)]
    g, inverse, sqrt_hp = metric(row)
    inverse_stored = [[exact(row[f"inv{i}{j}"]) for j in range(3)]
                      for i in range(3)]
    sqrt_stored = exact(row["sqrtgamma"])
    stored = [exact(row["UbarD"])] + \
             [exact(row[f"UbarS{i}"]) for i in range(3)] + \
             [exact(row["UbarTau"])]
    generated = conserved(rho0,v0,p0,gamma,g,sqrt_hp)
    from_generated = recover(generated,sqrt_hp,inverse,gamma)
    from_stored = recover(stored,sqrt_stored,inverse,gamma)
    from_stored_inverse = recover(stored,sqrt_stored,inverse_stored,gamma)
    reconstructed = conserved(rho1,v1,p1,gamma,g,sqrt_hp)
    reconstructed_stored_metric = conserved(rho1,v1,p1,gamma,g,sqrt_stored)
    naive_rel, naive_scaled, _ = fp64_eos(row,False)
    stable_rel, stable_scaled, _ = fp64_eos(row,True)
    hp_root_rounded = (float(from_stored[0]),
                       [float(x) for x in from_stored[1]],
                       float(from_stored[2]))
    hp_root_naive_rel, _, _ = fp64_eos(row,False,hp_root_rounded)
    hp_root_stable_rel, _, _ = fp64_eos(row,True,hp_root_rounded)
    float_root_stored = stable_float_root(row,True)
    float_root_exact_inverse = stable_float_root(row,False)
    # Evaluate the current pressure through the same thermodynamic identity
    # in 100-digit arithmetic, using exact stored FP64 conserved values.
    D, tau = stored[0]/sqrt_stored, stored[4]/sqrt_stored
    W1 = 1/(1-dot_metric(g,v1)).sqrt()
    h_from_energy = (D+tau+p1)/(D*W1)
    epsilon_from_energy = h_from_energy-1-p1/rho1
    hp_eos_p = (gamma-1)*rho1*epsilon_from_energy
    hp_residual = relative(p1,hp_eos_p)
    bracket_scale = exact(row["bracket_scale"])
    bracket_low = exact(row["bracket_low_x"])*bracket_scale
    bracket_high = exact(row["bracket_high_x"])*bracket_scale
    bracket_width_relative = (bracket_high-bracket_low)/abs(from_stored[2])
    bracket_replay_matches = (
        int(row["bracket_iterations"]) == int(row["iterations"])
        and float(row["bracket_root"]) == float(row["p1"])
    )
    return {
        "backend": row["backend"],
        "fixture": int(row["id"]),
        "input": (rho0,v0,p0),
        "recovered": (rho1,v1,p1),
        "conserved": stored,
        "undensitized": [x/sqrt_stored for x in stored],
        "W0": 1/(1-dot_metric(g,v0)).sqrt(),
        "W1": W1,
        "h0": 1+gamma*p0/((gamma-1)*rho0),
        "h1": 1+gamma*p1/((gamma-1)*rho1),
        "naive_rel": naive_rel,
        "naive_scaled": naive_scaled,
        "stable_rel": stable_rel,
        "hp_root_naive_fp64_rel": hp_root_naive_rel,
        "hp_root_stable_fp64_rel": hp_root_stable_rel,
        "stable_scaled": stable_scaled,
        "hp_evaluation_rel": hp_residual,
        "hp_generated_p": from_generated[2],
        "hp_stored_p": from_stored[2],
        "hp_stored_inverse_p": from_stored_inverse[2],
        "hp_generated_equation_residual_relative": equation_residual(
            generated,sqrt_hp,inverse,gamma,from_generated[2]),
        "hp_stored_equation_residual_relative": equation_residual(
            stored,sqrt_stored,inverse,gamma,from_stored[2]),
        "construction_scaled": max(scaled(a,b) for a,b in zip(stored,generated)),
        "construction_tau_relative": relative(stored[4],generated[4]),
        "construction_tau_absolute": abs(stored[4]-generated[4]),
        "construction_tau_over_p": abs(stored[4]-generated[4])/p0,
        "stored_tau_ulp_over_p": Decimal.from_float(
            math.ulp(float(row["UbarTau"])))/p0,
        "reconstruction_scaled": max(scaled(a,b) for a,b in zip(stored,reconstructed)),
        "reconstruction_stored_metric_scaled": max(
            scaled(a,b) for a,b in zip(stored,reconstructed_stored_metric)),
        "reconstruction_components": [scaled(a,b) for a,b in zip(stored,reconstructed)],
        "primitive_scaled": max(
            scaled(a,b) for a,b in zip([rho0,*v0,p0],[rho1,*v1,p1])),
        "primitive_components": [scaled(a,b) for a,b in
                                 zip([rho0,*v0,p0],[rho1,*v1,p1])],
        "stored_vs_initial_p_rel": relative(from_stored[2],p0),
        "fp64_vs_initial_p_rel": relative(p1,p0),
        "fp64_vs_stored_root_p_rel": relative(p1,from_stored[2]),
        "stored_inverse_p_rel": relative(from_stored_inverse[2],
                                          from_stored[2]),
        "float_root_stored": float_root_stored,
        "float_root_exact_inverse": float_root_exact_inverse,
        "float_root_stored_vs_hp_rel": relative(
            exact(str(float_root_stored[0])),from_stored[2]),
        "float_root_exact_inverse_vs_hp_rel": relative(
            exact(str(float_root_exact_inverse[0])),from_stored[2]),
        "ideal_root_p_rel": relative(from_generated[2],p0),
        "iterations": int(row["iterations"]),
        "root_residual": row["root_residual"],
        "bracket": (bracket_low,bracket_high),
        "bracket_width_relative": bracket_width_relative,
        "bracket_contains_stored_root": (
            bracket_low <= from_stored[2] <= bracket_high),
        "bracket_reason": int(row["bracket_reason"]),
        "bracket_iterations": int(row["bracket_iterations"]),
        "bracket_pressure_delta": row["bracket_pressure_delta"],
        "bracket_replay_matches": bracket_replay_matches,
        "cpp_eos_naive_relative": exact(row["eos_naive_relative"]),
        "cpp_eos_stable_relative": exact(row["eos_stable_relative"]),
    }


def short(value):
    if isinstance(value, Decimal):
        return f"{value:.12E}"
    if isinstance(value, list):
        return "(" + ",".join(short(x) for x in value) + ")"
    return str(value)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: diagnose_grhd_eos.py cpu.txt cuda.txt")
    with localcontext() as context:
        context.prec = 100
        rows = [parse(path) for path in sys.argv[1:]]
        for fixture in range(258,262):
            for key in ("Gamma","rho0","p0","alpha", "sqrtgamma",
                        *(f"v0{i}" for i in range(3)),
                        *(f"beta{i}" for i in range(3)),
                        *(f"g{i}{j}" for i in range(3) for j in range(3))):
                if float(rows[0][fixture][key]) != float(rows[1][fixture][key]):
                    raise ValueError(f"CPU/CUDA input mismatch fixture={fixture} {key}")
        maxima = {}
        for backend_rows in rows:
            for fixture in range(258,262):
                if int(backend_rows[fixture]["pressure_status"]) != 0:
                    raise ValueError(f"recovery failed fixture={fixture}")
                data = describe(backend_rows[fixture])
                label = f"fixture={fixture} backend={data['backend']}"
                print(f"M7 EOS {label} input={short([data['input'][0],*data['input'][1],data['input'][2]])} "
                      f"recovered={short([data['recovered'][0],*data['recovered'][1],data['recovered'][2]])}")
                print(f"M7 EOS {label} Ubar={short(data['conserved'])} "
                      f"U={short(data['undensitized'])} "
                      f"W0={short(data['W0'])} W1={short(data['W1'])} "
                      f"h0={short(data['h0'])} h1={short(data['h1'])}")
                print(f"M7 EOS {label} naive_relative={short(data['naive_rel'])} "
                      f"stable_relative={short(data['stable_rel'])} "
                      f"hp_root_naive_fp64_relative={short(data['hp_root_naive_fp64_rel'])} "
                      f"hp_root_stable_fp64_relative={short(data['hp_root_stable_fp64_rel'])} "
                      f"cpp_naive_relative={short(data['cpp_eos_naive_relative'])} "
                      f"cpp_stable_relative={short(data['cpp_eos_stable_relative'])} "
                      f"naive_scaled={short(data['naive_scaled'])} "
                      f"stable_scaled={short(data['stable_scaled'])} "
                      f"hp_identity_relative={short(data['hp_evaluation_rel'])} "
                      f"primitive_scaled={short(data['primitive_scaled'])} "
                      f"primitive_components={short(data['primitive_components'])} "
                      f"reconstruction_scaled={short(data['reconstruction_scaled'])} "
                      f"reconstruction_stored_metric_scaled={short(data['reconstruction_stored_metric_scaled'])} "
                      f"reconstruction_components={short(data['reconstruction_components'])}")
                print(f"M7 EOS {label} hp_generated_p={short(data['hp_generated_p'])} "
                      f"hp_stored_p={short(data['hp_stored_p'])} "
                      f"hp_stored_inverse_p={short(data['hp_stored_inverse_p'])} "
                      f"hp_generated_equation_relative={short(data['hp_generated_equation_residual_relative'])} "
                      f"hp_stored_equation_relative={short(data['hp_stored_equation_residual_relative'])} "
                      f"construction_scaled={short(data['construction_scaled'])} "
                      f"construction_tau_relative={short(data['construction_tau_relative'])} "
                      f"construction_tau_absolute={short(data['construction_tau_absolute'])} "
                      f"construction_tau_over_p={short(data['construction_tau_over_p'])} "
                      f"stored_tau_ulp_over_p={short(data['stored_tau_ulp_over_p'])} "
                      f"stored_vs_initial_p_relative={short(data['stored_vs_initial_p_rel'])} "
                      f"fp64_vs_initial_p_relative={short(data['fp64_vs_initial_p_rel'])} "
                      f"fp64_vs_stored_root_p_relative={short(data['fp64_vs_stored_root_p_rel'])} "
                      f"stored_inverse_p_relative={short(data['stored_inverse_p_rel'])} "
                      f"ideal_root_p_relative={short(data['ideal_root_p_rel'])}")
                print(f"M7 EOS {label} iterations={data['iterations']} "
                      f"root_residual={data['root_residual']} "
                      f"bracket={short(list(data['bracket']))} "
                      f"bracket_width_relative={short(data['bracket_width_relative'])} "
                      f"bracket_contains_stored_root={data['bracket_contains_stored_root']} "
                      f"bracket_reason={data['bracket_reason']} "
                      f"bracket_iterations={data['bracket_iterations']} "
                      f"bracket_pressure_delta={data['bracket_pressure_delta']} "
                      f"bracket_replay_matches={data['bracket_replay_matches']}")
                for inverse_name in ("stored","exact_inverse"):
                    candidate = data[f"float_root_{inverse_name}"]
                    print(f"M7 EOS prototype {label} inverse={inverse_name} "
                          f"p={candidate[0]:.17g} rho={candidate[1]:.17g} "
                          f"v={candidate[2]} eos_relative={candidate[3]:.17g} "
                          f"iterations={candidate[4]} reason={candidate[5]} "
                          f"bracket=({candidate[6]:.17g},{candidate[7]:.17g}) "
                          f"vs_hp_stored_relative={short(data[f'float_root_{inverse_name}_vs_hp_rel'])}")
                for name in ("naive_rel","stable_rel","cpp_eos_naive_relative",
                             "cpp_eos_stable_relative","hp_evaluation_rel",
                             "stored_vs_initial_p_rel","fp64_vs_stored_root_p_rel",
                             "naive_scaled","stable_scaled",
                             "hp_root_naive_fp64_rel","hp_root_stable_fp64_rel",
                             "float_root_stored_vs_hp_rel",
                             "float_root_exact_inverse_vs_hp_rel"):
                    key = (name,data["backend"])
                    if key not in maxima or data[name] > maxima[key][0]:
                        maxima[key] = (data[name],fixture)
        for (name,backend),(value,fixture) in sorted(maxima.items()):
            print(f"M7 EOS maximum backend={backend} metric={name} "
                  f"fixture={fixture} value={short(value)}")
        print("M7 EOS diagnostic_only=YES decimal_digits=100 "
              "fp64_import=Decimal.from_float reason_0=stagnation")


if __name__ == "__main__":
    main()
