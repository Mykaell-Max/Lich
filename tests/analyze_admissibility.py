"""Exact admissibility analysis of recovery rejections (D062).

Stored binary64 inputs are exact rationals. A positive pressure root exists
exactly when g=tau^2+2 D tau-S^2>0 (that is E^2>D^2+S^2) for D>0, E>0. Roots are
refined in 80-digit arithmetic and certified by exact rational signs. No solver
code is used.
"""

import collections
import decimal
import fractions
import math
import multiprocessing
import statistics
import sys

F = fractions.Fraction
EPS = F(1, 2**52)
MIN_RATIO, MAX_Z = 1e-10, 50.0   # tested domain: p/rho>=1e-10 and W v<=50


def dec(x):
    return decimal.Decimal(x.numerator) / decimal.Decimal(x.denominator)


def root_sign(p, E, D, M, k):
    """Exact sign of F(p)=p-k(Q-M/Q)+k D sqrt(1-M/Q^2), Q=E+p."""
    Q = E + p
    B, C = p - k * (Q - M / Q), k * D
    if B >= 0:
        return 1
    difference = C * C * (1 - M / (Q * Q)) - B * B
    return (difference > 0) - (difference < 0)


def pressure_root(E, D, M, G):
    """80-digit root whose relative error is certified to be at most 1e-25."""
    k = (G - 1) / G
    e, d, m, kk = dec(E), dec(D), dec(M), dec(k)
    p = decimal.Decimal(0)
    for _ in range(60):
        q = e + p
        w = (1 - m / (q * q)).sqrt()
        value = p - kk * (q - m / q) + kk * d * w
        slope = 1 - kk * (1 + m / (q * q)) + kk * d * m / (q * q * q * w)
        step = value / slope
        p -= step
        if p <= 0:
            raise ValueError("Newton left the positive axis")
        if abs(step) <= p * decimal.Decimal("1e-60"):
            break
    exact, gap = F(p), F(1, 10**25)
    if not (root_sign(exact * (1 - gap), E, D, M, k) < 0 <
            root_sign(exact * (1 + gap), E, D, M, k)):
        raise ValueError("root certificate")
    return p


def scaled_sign_positive(D, S, tau):
    """Exact bracket t-e v^2+d v^2/(1+w) at x=0 for the rounded scaled inputs."""
    E = D + tau
    scale = max(E, D, *(abs(x) for x in S))
    d, e, t = (dec(F(x / scale)) for x in (D, E, tau))
    s2 = sum(dec(F(x / scale)) ** 2 for x in S)
    v2 = s2 / (e * e)
    return v2 < 1 and t - e * v2 + d * v2 / (1 + (1 - v2).sqrt()) > 0


def analyze(line):
    decimal.getcontext().prec = 80
    f = line.split()
    if len(f) != 14:
        raise ValueError("admissibility row")
    gamma, D, sx, sy, sz, tau = (float.fromhex(x) for x in f[2:8])
    old, new, old_n, new_n = f[8], f[9], int(f[10]), int(f[11])
    S = (sx, sy, sz)
    Df, tf, M = F(D), F(tau), sum(F(x) ** 2 for x in S)
    E = Df + tf
    out = {"id": int(f[0]), "group": f[1], "old": old, "new": new,
           "root": Df > 0 and E > 0 and tf * tf + 2 * Df * tf - M > 0}
    if not out["root"]:
        return out
    # Exact test: does a componentwise relative change of 2^-52 remove the root?
    low, high = 1 - EPS, 1 + EPS
    Dl, tl = Df * low, tf * low
    out["fragile"] = tf > 0 and tl * tl + 2 * Dl * tl - M * high * high <= 0
    weight = 2 * E * abs(tf) + 2 * Df * abs(tf) + 2 * M
    out["distance"] = float((tf * tf + 2 * Df * tf - M) / weight / EPS)
    p = pressure_root(E, Df, M, F(gamma))
    q = dec(E) + p
    v2 = dec(M) / (q * q)
    w = (1 - v2).sqrt()
    out["ratio"] = float(p / (dec(Df) * w))
    out["z"] = float(v2.sqrt() / w)
    out["domain"] = out["ratio"] >= MIN_RATIO and out["z"] <= MAX_Z
    scale = max(D + tau, D, *(abs(x) for x in S))
    x = p / dec(F(scale))
    out["x_log2"] = float(x.ln() / decimal.Decimal(2).ln())
    for key, status, value, n in (("old", old, f[12], old_n), ("new", new, f[13], new_n)):
        if status == "ok":
            returned = float.fromhex(value)
            out[key + "_error"] = float(abs(dec(F(returned)) / p - 1))
            # From width 1, bisection reaches spacing 2^(e-52) after 52-e steps.
            out[key + "_excess"] = n - (52 - (math.frexp(returned / scale)[1] - 1))
            out[key + "_n"] = n
    if new == "invalid_conserved":
        out["mechanism"] = "guard"
    elif new == "pressure_boundary":
        out["mechanism"] = ("residual_sign_evaluation" if scaled_sign_positive(D, S, tau)
                            else "residual_sign_scaled_inputs")
    elif new == "no_convergence" and new_n == 120:
        out["mechanism"] = "iteration_cap"
    elif new != "ok":
        out["mechanism"] = "UNEXPLAINED"
    return out


def spread(values):
    return (f"min={min(values):.3g} median={statistics.median(values):.3g} "
            f"max={max(values):.3g}") if values else "none"


def main():
    label, path = sys.argv[1], sys.argv[2]
    with open(path, encoding="ascii") as stream:
        lines = stream.read().splitlines()
    with multiprocessing.Pool(8) as pool:
        rows = pool.map(analyze, lines, chunksize=256)
    head = f"ADMISSIBILITY {label}"

    changed = [r for r in rows if r["old"] != r["new"]]
    truth = collections.Counter(((r["new"] == "ok") == r["root"],
                                 (r["old"] == "ok") == r["root"]) for r in changed)
    print(f"{head} rows={len(rows)} changed={len(changed)} "
          f"only_new_right={truth[True, False]} only_old_right={truth[False, True]} "
          f"both_right={truth[True, True]} both_wrong={truth[False, False]}")
    a1 = sum(truth.values()) == len(changed)

    with_root = [r for r in rows if r["root"]]
    lost = [r for r in with_root if r["old"] == "ok" and r["new"] != "ok"]
    gained = [r for r in with_root if r["old"] != "ok" and r["new"] == "ok"]
    for name, chosen in (("newly_rejected", lost), ("newly_accepted", gained),
                         ("rejected_by_both", [r for r in with_root if r["old"] != "ok"
                                               and r["new"] != "ok"])):
        for mechanism in sorted({r.get("mechanism", "accepted") for r in chosen}):
            part = [r for r in chosen if r.get("mechanism", "accepted") == mechanism]
            groups = dict(collections.Counter(r["group"] for r in part))
            print(f"{head} {name} mechanism={mechanism} count={len(part)} groups={groups} "
                  f"fragile={sum(r['fragile'] for r in part)} "
                  f"in_tested_domain={sum(r['domain'] for r in part)}\n"
                  f"    distance_eps: {spread([r['distance'] for r in part])}\n"
                  f"    p_over_rho: {spread([r['ratio'] for r in part])}\n"
                  f"    z: {spread([r['z'] for r in part])}\n"
                  f"    log2_scaled_root: {spread([r['x_log2'] for r in part])}\n"
                  f"    old_pressure_error: {spread([r['old_error'] for r in part if 'old_error' in r])}\n"
                  f"    new_pressure_error: {spread([r['new_error'] for r in part if 'new_error' in r])}")

    rejected_in_domain = [r for r in with_root if r["new"] != "ok" and r["domain"]]
    a2 = not rejected_in_domain and any(r["group"] == "domain_edge" for r in rows)
    a3 = all(r["mechanism"] != "UNEXPLAINED" for r in with_root if r["new"] != "ok")
    sign = [r for r in lost if r["mechanism"].startswith("residual_sign")]
    a4 = all(r["fragile"] for r in sign)
    capped = [r for r in with_root if r.get("mechanism") == "iteration_cap"]
    excess = [r[k + "_excess"] for r in with_root for k in ("old", "new")
              if k + "_excess" in r]
    a5 = bool(excess) and all(abs(x) <= 1 for x in excess)
    most = {k: max(r[k + "_n"] for r in with_root if k + "_n" in r) for k in ("old", "new")}
    print(f"{head} iterations max_old={most['old']} max_new={most['new']} (written rows) "
          f"excess_over_prediction: {spread(excess)}; capped={len(capped)} "
          f"log2_scaled_root: {spread([r['x_log2'] for r in capped])}")

    for group in dict.fromkeys(r["group"] for r in rows):
        part = [r for r in with_root if r["group"] == group and
                "old_error" in r and "new_error" in r and r["id"] % 16 == 0]
        better = sum(r["new_error"] < r["old_error"] for r in part)
        worse = sum(r["new_error"] > r["old_error"] for r in part)
        print(f"{head} accuracy group={group} states={len(part)} new_better={better} "
              f"new_worse={worse}\n    old: {spread([r['old_error'] for r in part])}\n"
              f"    new: {spread([r['new_error'] for r in part])}")

    results = {"A1_reconciliation": a1, "A2_tested_domain": a2, "A3_mechanisms": a3,
               "A4_within_rounding": a4, "A5_iterations": a5}
    print(f"{head} " + " ".join(f"{k}={'PASS' if v else 'FAIL'}"
                                for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
