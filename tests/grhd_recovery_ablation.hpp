#pragma once

#include "grhd_recovery_candidates.hpp"
#include "srhd_recovery_baseline.hpp"

// Diagnostic only (D056): copies of the pre-D061 pressure recovery that each
// change one stated part, to locate the source of avoidable pressure error.
// `replica` keeps the old residual; production now uses the regrouped one.
// No production solver includes this file.
namespace lich::diagnostic::ablation {

enum class Variant : int { replica, unscaled, exact_sum, regrouped,
                           regrouped_unscaled, lost_tau };

struct Terms { Real d, e, e_low, t, s, a; };

template <Variant V>
KOKKOS_INLINE_FUNCTION
Real residual(Real x, const Terms& u) {
  if constexpr (V == Variant::replica || V == Variant::unscaled) {
    return baseline::LegacyResidual::evaluate(x, u.d, u.e, u.t, u.s, 0.0, 0.0,
                                              u.a);
  } else {
    const Real q = u.e+x;
    const Real v2 = (u.s/q)*(u.s/q);
    const Real w_inv = Kokkos::sqrt(1.0-v2);
    if constexpr (V == Variant::exact_sum) {
      return x-u.a*((q*(1.0-v2)-u.d*w_inv)+u.e_low*(1.0-v2));
    } else {
      // q(1-v^2)-d w = tau+x-q v^2+d v^2/(1+w), w=sqrt(1-v^2).
      return x-u.a*(((u.t-q*v2)+u.d*(v2/(1.0+w_inv)))+x);
    }
  }
}

template <Variant V>
KOKKOS_INLINE_FUNCTION
grhd::Result<grhd::Primitive> recover(const grhd::Densitized& weighted,
                                      const grhd::Geometry& g,
                                      srhd::GammaLaw eos) {
  const grhd::Result<grhd::Primitive> failed{grhd::Status::recovery_failure, {}};
  if (!srhd::valid_eos(eos) || !grhd::finite(weighted)) return failed;
  grhd::Conserved u{};
  u.D = weighted.D/g.sqrt_gamma;
  u.tau = weighted.tau/g.sqrt_gamma;
  for (int i = 0; i < 3; ++i) u.S[i] = weighted.S[i]/g.sqrt_gamma;
  Real raised[3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) raised[i] += g.inverse[i][j]*u.S[j];
  Real s2 = 0.0;
  for (int i = 0; i < 3; ++i) s2 += u.S[i]*raised[i];
  if (!Kokkos::isfinite(s2) || !(s2 >= 0.0) || !(u.D > 0.0)) return failed;
  const Real s = Kokkos::sqrt(s2);
  const Real E = u.D+u.tau;
  if (!(E > 0.0) || !Kokkos::isfinite(E)) return failed;
  Real size = E;
  if (u.D > size) size = u.D;
  if (s > size) size = s;
  constexpr bool scaled = V == Variant::replica || V == Variant::regrouped ||
                          V == Variant::lost_tau;
  const Real scale = scaled ? size : 1.0;
  Terms terms{};
  terms.d = u.D/scale;
  terms.e = E/scale;
  terms.s = s/scale;
  terms.a = (eos.gamma-1.0)/eos.gamma;
  terms.e_low = two_sum(u.D, u.tau).low;
  const Real tau = V == Variant::lost_tau ? E-u.D : u.tau;
  terms.t = tau/scale;
  if (!(terms.e > Kokkos::sqrt(terms.d*terms.d+terms.s*terms.s))) return failed;
  Real low = 0.0, high = scaled ? 1.0 : size;
  if (!(residual<V>(low, terms) < 0.0) || !(residual<V>(high, terms) > 0.0))
    return failed;
  Real x = 0.0;
  int iteration = 0;
  for (; iteration < 120; ++iteration) {
    x = low+0.5*(high-low);
    if (x == low || x == high) break;
    const Real f = residual<V>(x, terms);
    if (!Kokkos::isfinite(f)) return failed;
    if (f < 0.0) low = x;
    else high = x;
  }
  if (iteration == 120) return failed;
  const Real f = residual<V>(x, terms);
  if (!Kokkos::isfinite(f) || Kokkos::fabs(f) > 1e-12*(terms.e+x)) return failed;
  const Real vx = terms.s/(terms.e+x);
  grhd::Primitive p{};
  p.rho = u.D*Kokkos::sqrt(1.0-vx*vx);
  p.p = x*scale;
  const Real q = u.tau+u.D+p.p;
  if (!(q > 0.0) || !Kokkos::isfinite(q)) return failed;
  for (int i = 0; i < 3; ++i) p.v[i] = raised[i]/q;
  return {grhd::validate(p, g, eos), p};
}

}  // namespace lich::diagnostic::ablation
