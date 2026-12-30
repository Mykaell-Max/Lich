#pragma once

#include <lich/srhd.hpp>

// Diagnostic baseline: the pressure recovery of include/lich/srhd.hpp at
// revision 96a75c6, copied statement by statement with the residual as a
// parameter. LegacyResidual is the behaviour before D061; RegroupedResidual
// must match current production.
// No production solver includes this file.
namespace lich::diagnostic::baseline {

struct LegacyResidual {
  KOKKOS_INLINE_FUNCTION
  static Real evaluate(Real x, Real d, Real e, Real, Real sx, Real sy, Real sz,
                       Real a) {
    const Real q = e + x;
    const Real v2 = (sx / q) * (sx / q) + (sy / q) * (sy / q) +
                    (sz / q) * (sz / q);
    const Real w_inv = Kokkos::sqrt(1.0 - v2);
    return x - a * (q * (1.0 - v2) - d * w_inv);
  }
};

// With e=d+t and w=sqrt(1-v^2): q(1-v^2)-d w = t+x-q v^2+d v^2/(1+w).
struct RegroupedResidual {
  KOKKOS_INLINE_FUNCTION
  static Real evaluate(Real x, Real d, Real e, Real t, Real sx, Real sy, Real sz,
                       Real a) {
    const Real q = e + x;
    const Real v2 = (sx / q) * (sx / q) + (sy / q) * (sy / q) +
                    (sz / q) * (sz / q);
    const Real w_inv = Kokkos::sqrt(1.0 - v2);
    return x - a * (((t - q * v2) + d * (v2 / (1.0 + w_inv))) + x);
  }
};

template <class Residual>
KOKKOS_INLINE_FUNCTION
srhd::Recovery recover(srhd::Conserved u, srhd::GammaLaw eos) {
  using srhd::Primitive;
  using srhd::Recovery;
  using srhd::Status;
  const Recovery failed{Status::invalid_conserved, {}, 0, 0.0};
  if (!srhd::valid_eos(eos)) return {Status::invalid_eos, {}, 0, 0.0};
  if (!Kokkos::isfinite(u.D) || !Kokkos::isfinite(u.Sx) ||
      !Kokkos::isfinite(u.Sy) || !Kokkos::isfinite(u.Sz) ||
      !Kokkos::isfinite(u.tau))
    return {Status::nonfinite_input, {}, 0, 0.0};
  if (!(u.D > 0.0)) return failed;
  const Real E = u.D + u.tau;
  if (!Kokkos::isfinite(E)) return {Status::arithmetic_failure, {}, 0, 0.0};
  if (!(E > 0.0)) return failed;
  Real scale = E;
  if (u.D > scale) scale = u.D;
  if (Kokkos::fabs(u.Sx) > scale) scale = Kokkos::fabs(u.Sx);
  if (Kokkos::fabs(u.Sy) > scale) scale = Kokkos::fabs(u.Sy);
  if (Kokkos::fabs(u.Sz) > scale) scale = Kokkos::fabs(u.Sz);
  const Real d = u.D / scale, e = E / scale, t = u.tau / scale;
  const Real sx = u.Sx / scale, sy = u.Sy / scale, sz = u.Sz / scale;
  const Real s2 = sx * sx + sy * sy + sz * sz;
  if (!(e > Kokkos::sqrt(d * d + s2))) return failed;
  const Real a = (eos.gamma - 1.0) / eos.gamma;
  Real low = 0.0, high = 1.0;
  const Real f_low = Residual::evaluate(low, d, e, t, sx, sy, sz, a);
  const Real f_high = Residual::evaluate(high, d, e, t, sx, sy, sz, a);
  if (!Kokkos::isfinite(f_low) || !Kokkos::isfinite(f_high))
    return {Status::arithmetic_failure, {}, 0, 0.0};
  if (!(f_low < 0.0)) return {Status::pressure_boundary, {}, 0, Kokkos::fabs(f_low)};
  if (!(f_high > 0.0)) return {Status::arithmetic_failure, {}, 0, Kokkos::fabs(f_high)};
  Real x = 0.0, f = 0.0;
  int iteration = 0;
  for (; iteration < 120; ++iteration) {
    x = low + 0.5 * (high - low);
    if (x == low || x == high) break;
    f = Residual::evaluate(x, d, e, t, sx, sy, sz, a);
    if (!Kokkos::isfinite(f))
      return {Status::arithmetic_failure, {}, iteration + 1, 0.0};
    if (f < 0.0) low = x;
    else high = x;
  }
  if (iteration == 120) return {Status::no_convergence, {}, iteration, Kokkos::fabs(f)};
  f = Residual::evaluate(x, d, e, t, sx, sy, sz, a);
  if (!Kokkos::isfinite(f) || Kokkos::fabs(f) > 1e-12 * (e + x))
    return {Status::no_convergence, {}, iteration, Kokkos::fabs(f)};
  const Real q = e + x;
  const Real vx = sx / q, vy = sy / q, vz = sz / q;
  const Real rho = u.D * Kokkos::sqrt(1.0 - vx * vx - vy * vy - vz * vz);
  const Primitive p{rho, vx, vy, vz, x * scale};
  const Status status = srhd::validate(p, eos);
  if (status != Status::ok) return {Status::arithmetic_failure, {}, iteration, Kokkos::fabs(f)};
  return {Status::ok, p, iteration, Kokkos::fabs(f)};
}

}  // namespace lich::diagnostic::baseline
