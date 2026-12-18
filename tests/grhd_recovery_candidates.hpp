#pragma once

#include <lich/grhd.hpp>
#include "grhd_double_double.hpp"

// Diagnostic-only algorithms. No production solver includes this file.
namespace lich::diagnostic {

enum class Method : int { balance = 0, explicit_fma = 1, compensated = 2,
                          dd_qc = 3, dd_dw2 = 4 };

struct Candidate {
  grhd::Status status;
  grhd::Primitive primitive;
  int iterations;
  Real pressure_low, pressure_high, pressure_residual;
};

struct BalanceInput {
  Real D, tau, momentum_squared, gamma;
  Real D_low{}, tau_low{}, momentum_squared_low{};
  dd::Input extended{};
};

// Error-free transformations under IEEE binary64, round-to-nearest, no
// reassociation/fast-math, and no overflow or underflow in the tested range.
struct HighLow { Real high, low; };

KOKKOS_INLINE_FUNCTION
HighLow two_sum(Real a, Real b) {
  const Real sum = a+b;
  const Real bb = sum-a;
  return {sum,(a-(sum-bb))+(b-bb)};
}

KOKKOS_INLINE_FUNCTION
HighLow two_product(Real a, Real b) {
  const Real product = a*b;
  return {product,Kokkos::fma(a,b,-product)};
}

KOKKOS_INLINE_FUNCTION
HighLow add(HighLow a, HighLow b) {
  const HighLow sum = two_sum(a.high,b.high);
  return two_sum(sum.high,(sum.low+a.low)+b.low);
}

KOKKOS_INLINE_FUNCTION
HighLow multiply(HighLow a, HighLow b) {
  const HighLow product = two_product(a.high,b.high);
  return two_sum(product.high,
                 (product.low+a.high*b.low)+a.low*b.high);
}

KOKKOS_INLINE_FUNCTION
HighLow divide_exact_binary_inputs(Real numerator, Real denominator) {
  const Real quotient = numerator/denominator;
  return {quotient,Kokkos::fma(-quotient,denominator,numerator)/denominator};
}

KOKKOS_INLINE_FUNCTION
BalanceInput compensated_input(grhd::Densitized weighted,
                                const grhd::Geometry& g,
                                srhd::GammaLaw eos) {
  const HighLow D = divide_exact_binary_inputs(weighted.D,g.sqrt_gamma);
  const HighLow tau = divide_exact_binary_inputs(weighted.tau,g.sqrt_gamma);
  HighLow S[3]{}, raised[3]{};
  for (int i = 0; i < 3; ++i)
    S[i] = divide_exact_binary_inputs(weighted.S[i],g.sqrt_gamma);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      raised[i] = add(raised[i],multiply({g.inverse[i][j],0.0},S[j]));
  HighLow s2{};
  for (int i = 0; i < 3; ++i)
    s2 = add(s2,multiply(S[i],raised[i]));
  return {D.high,tau.high,s2.high,eos.gamma,D.low,tau.low,s2.low};
}

KOKKOS_INLINE_FUNCTION
Real pressure_balance(Real p, BalanceInput u, Method method) {
  if (method == Method::dd_qc || method == Method::dd_dw2) {
    const dd::Word residual = dd::pressure_balance(
        p,u.extended,method == Method::dd_dw2);
    return residual.hi+residual.lo;
  }
  if (method == Method::compensated) {
    const HighLow D{u.D,u.D_low}, tau{u.tau,u.tau_low};
    const HighLow q = add(add(D,tau),{p,0.0});
    const HighLow q2 = multiply(q,q);
    const Real v2_high = u.momentum_squared/q2.high;
    const Real v2_low = (Kokkos::fma(-v2_high,q2.high,
                                    u.momentum_squared) +
                         u.momentum_squared_low - v2_high*q2.low)/q2.high;
    const Real v2 = v2_high+v2_low;
    const Real W = 1.0/Kokkos::sqrt(1.0-v2);
    const Real Wminus1 = W*W*v2/(W+1.0);
    const HighLow kinetic = multiply(D,{Wminus1,0.0});
    const Real factor = u.gamma/(u.gamma-1.0)*W*W-1.0;
    const HighLow thermal = two_product(p,factor);
    const HighLow difference = add(add(tau,{-kinetic.high,-kinetic.low}),
                                    {-thermal.high,-thermal.low});
    return difference.high+difference.low;
  }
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
  BalanceInput u = method == Method::compensated
      ? compensated_input(weighted,g,eos)
      : BalanceInput{D,tau,s2,eos.gamma};
  if (method == Method::dd_qc || method == Method::dd_dw2)
    u.extended = dd::prepare(weighted,g,eos,method == Method::dd_dw2);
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
