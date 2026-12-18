#pragma once

#include <lich/grhd.hpp>

// Diagnostic-only algorithms. No production solver includes this file.
namespace lich::diagnostic {

enum class Method : int { balance = 0, explicit_fma = 1 };

struct Candidate {
  grhd::Status status;
  grhd::Primitive primitive;
  int iterations;
  Real pressure_low, pressure_high, pressure_residual;
};

struct BalanceInput {
  Real D, tau, momentum_squared, gamma;
};

KOKKOS_INLINE_FUNCTION
Real pressure_balance(Real p, BalanceInput u, Method method) {
  const Real E = u.D + u.tau;
  const Real q = E + p;
  const Real v2 = u.momentum_squared / (q*q);
  const Real W = 1.0 / Kokkos::sqrt(1.0-v2);
  if (method == Method::balance) {
    const Real W2 = W*W;
    const Real W2minus1 = W2*v2;
    const Real Wminus1 = W2minus1/(W+1.0);
    const Real thermal = p*((u.gamma/(u.gamma-1.0))*W2-1.0);
    return (u.tau-u.D*Wminus1)-thermal;
  }
  const Real W2 = Kokkos::fma(W,W,0.0);
  const Real W2minus1 = Kokkos::fma(W2,v2,0.0);
  const Real Wminus1 = W2minus1/(W+1.0);
  const Real thermal_factor = Kokkos::fma(u.gamma/(u.gamma-1.0),W2,-1.0);
  return Kokkos::fma(-p,thermal_factor,
                     Kokkos::fma(-u.D,Wminus1,u.tau));
}

KOKKOS_INLINE_FUNCTION
Candidate recover_candidate(grhd::Densitized weighted,
                            const grhd::Geometry& g, srhd::GammaLaw eos,
                            Method method) {
  const Candidate failed{grhd::Status::recovery_failure, {}, 0, 0.0, 0.0, 0.0};
  if (!srhd::valid_eos(eos) || !grhd::finite(weighted)) return failed;
  const Real D = weighted.D/g.sqrt_gamma;
  const Real tau = weighted.tau/g.sqrt_gamma;
  Real S[3]{}, raised[3]{};
  for (int i = 0; i < 3; ++i) S[i] = weighted.S[i]/g.sqrt_gamma;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      if (method == Method::explicit_fma)
        raised[i] = Kokkos::fma(g.inverse[i][j],S[j],raised[i]);
      else
        raised[i] += g.inverse[i][j]*S[j];
    }
  Real s2 = 0.0;
  for (int i = 0; i < 3; ++i) {
    if (method == Method::explicit_fma)
      s2 = Kokkos::fma(S[i],raised[i],s2);
    else
      s2 += S[i]*raised[i];
  }
  const Real E = D+tau;
  if (!(D > 0.0 && s2 >= 0.0 && E > 0.0 &&
        E*E > D*D+s2) || !Kokkos::isfinite(s2) ||
        !Kokkos::isfinite(E)) return failed;
  const BalanceInput u{D,tau,s2,eos.gamma};
  Real low = 0.0, high = E > 1.0 ? E : 1.0;
  const Real f_low = pressure_balance(low,u,method);
  Real f_high = pressure_balance(high,u,method);
  for (int i = 0; i < 128 && Kokkos::isfinite(f_high) && f_high >= 0.0;
       ++i) {
    high *= 2.0;
    f_high = pressure_balance(high,u,method);
  }
  if (!(f_low > 0.0 && f_high < 0.0) ||
      !Kokkos::isfinite(f_low) || !Kokkos::isfinite(f_high))
    return failed;
  int iteration = 0;
  Real x = 0.0;
  for (; iteration < 120; ++iteration) {
    x = low+0.5*(high-low);
    if (x == low || x == high) break;
    const Real f = pressure_balance(x,u,method);
    if (!Kokkos::isfinite(f)) return failed;
    if (f > 0.0) low = x;
    else high = x;
  }
  if (iteration == 120) return failed;
  const Real p = low+0.5*(high-low);
  const Real q = E+p;
  grhd::Primitive primitive{};
  primitive.p = p;
  for (int i = 0; i < 3; ++i) primitive.v[i] = raised[i]/q;
  const Real v2 = grhd::velocity_squared(primitive,g);
  primitive.rho = D*Kokkos::sqrt(1.0-v2);
  if (grhd::validate(primitive,g,eos) != grhd::Status::ok) return failed;
  const Real residual = pressure_balance(p,u,method);
  if (!Kokkos::isfinite(residual)) return failed;
  return {grhd::Status::ok,primitive,iteration,low,high,residual};
}

}  // namespace lich::diagnostic
