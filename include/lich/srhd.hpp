#pragma once

#include <lich/runtime.hpp>

namespace lich::srhd {

// R4, Marti & Muller (2003), section 2.1, equations (3)-(13), c=1.
// Cartesian Minkowski coordinates; tau is total energy minus D.
struct Primitive {
  Real rho, vx, vy, vz, p;
};

struct Conserved {
  Real D, Sx, Sy, Sz, tau;
};

struct GammaLaw {
  Real gamma;
};

enum class Status : int {
  ok,
  nonfinite_input,
  invalid_eos,
  invalid_primitive,
  invalid_conserved,
  invalid_axis,
  arithmetic_failure,
  pressure_boundary,
  no_convergence
};

template <typename T>
struct Result {
  Status status;
  T value;
};

struct Recovery {
  Status status;
  Primitive value;
  int iterations;
  Real scaled_residual;
};

struct Speeds {
  Real minus, contact, plus;
};

KOKKOS_INLINE_FUNCTION
bool valid_eos(GammaLaw eos) {
  return Kokkos::isfinite(eos.gamma) && eos.gamma > 1.0 && eos.gamma <= 2.0;
}

KOKKOS_INLINE_FUNCTION
Real velocity_squared(Primitive p) {
  return p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
}

KOKKOS_INLINE_FUNCTION
Status validate(Primitive p, GammaLaw eos) {
  if (!valid_eos(eos)) return Status::invalid_eos;
  if (!Kokkos::isfinite(p.rho) || !Kokkos::isfinite(p.p) ||
      !Kokkos::isfinite(p.vx) || !Kokkos::isfinite(p.vy) ||
      !Kokkos::isfinite(p.vz)) return Status::nonfinite_input;
  if (!(p.rho > 0.0 && p.p > 0.0) ||
      Kokkos::fabs(p.vx) >= 1.0 || Kokkos::fabs(p.vy) >= 1.0 ||
      Kokkos::fabs(p.vz) >= 1.0 || velocity_squared(p) >= 1.0)
    return Status::invalid_primitive;
  return Status::ok;
}

KOKKOS_INLINE_FUNCTION
Result<Real> pressure_from_internal_energy(Real rho, Real epsilon, GammaLaw eos) {
  if (!valid_eos(eos)) return {Status::invalid_eos, 0.0};
  if (!Kokkos::isfinite(rho) || !Kokkos::isfinite(epsilon))
    return {Status::nonfinite_input, 0.0};
  if (!(rho > 0.0 && epsilon > 0.0)) return {Status::invalid_primitive, 0.0};
  const Real p = (eos.gamma - 1.0) * rho * epsilon;
  return Kokkos::isfinite(p) && p > 0.0
             ? Result<Real>{Status::ok, p}
             : Result<Real>{Status::arithmetic_failure, 0.0};
}

KOKKOS_INLINE_FUNCTION
Result<Real> specific_internal_energy(Primitive p, GammaLaw eos) {
  const Status status = validate(p, eos);
  if (status != Status::ok) return {status, 0.0};
  const Real epsilon = (p.p / p.rho) / (eos.gamma - 1.0);
  return Kokkos::isfinite(epsilon) && epsilon > 0.0
             ? Result<Real>{Status::ok, epsilon}
             : Result<Real>{Status::arithmetic_failure, 0.0};
}

KOKKOS_INLINE_FUNCTION
Result<Real> specific_enthalpy(Primitive p, GammaLaw eos) {
  const Status status = validate(p, eos);
  if (status != Status::ok) return {status, 0.0};
  const Real h = 1.0 + (eos.gamma / (eos.gamma - 1.0)) * (p.p / p.rho);
  return Kokkos::isfinite(h) ? Result<Real>{Status::ok, h}
                              : Result<Real>{Status::arithmetic_failure, 0.0};
}

KOKKOS_INLINE_FUNCTION
Result<Real> sound_speed_squared(Primitive p, GammaLaw eos) {
  const auto enthalpy = specific_enthalpy(p, eos);
  if (enthalpy.status != Status::ok) return {enthalpy.status, 0.0};
  const Real cs2 = eos.gamma * (p.p / p.rho) / enthalpy.value;
  return Kokkos::isfinite(cs2) && cs2 > 0.0 && cs2 < 1.0
             ? Result<Real>{Status::ok, cs2}
             : Result<Real>{Status::arithmetic_failure, 0.0};
}

KOKKOS_INLINE_FUNCTION
Result<Conserved> to_conserved(Primitive p, GammaLaw eos) {
  const Status status = validate(p, eos);
  if (status != Status::ok) return {status, {}};
  const Real W = 1.0 / Kokkos::sqrt(1.0 - velocity_squared(p));
  const Real rhoh = p.rho + (eos.gamma / (eos.gamma - 1.0)) * p.p;
  const Real H = rhoh * W * W;
  const Real D = p.rho * W;
  const Conserved u{D, H * p.vx, H * p.vy, H * p.vz, H - p.p - D};
  if (!Kokkos::isfinite(W) || !Kokkos::isfinite(rhoh) ||
      !Kokkos::isfinite(H) || !Kokkos::isfinite(u.D) ||
      !Kokkos::isfinite(u.Sx) || !Kokkos::isfinite(u.Sy) ||
      !Kokkos::isfinite(u.Sz) || !Kokkos::isfinite(u.tau))
    return {Status::arithmetic_failure, {}};
  return {Status::ok, u};
}

// Gamma-law pressure residual in scaled variables, with e=d+t and
// w=sqrt(1-v^2): q(1-v^2)-d w = t+x-q v^2+d v^2/(1+w). The right-hand side
// keeps the energy t and avoids cancelling two terms close to d in cold gas.
KOKKOS_INLINE_FUNCTION
Real pressure_residual(Real x, Real d, Real e, Real t, Real sx, Real sy,
                       Real sz, Real a) {
  const Real q = e + x;
  const Real v2 = (sx / q) * (sx / q) + (sy / q) * (sy / q) +
                  (sz / q) * (sz / q);
  const Real w_inv = Kokkos::sqrt(1.0 - v2);
  return x - a * (((t - q * v2) + d * (v2 / (1.0 + w_inv))) + x);
}

// R4 section 9.2, equations (73)-(77); R6 section 2, equation (5).
// Bisection on p/scale, with a zero-pressure lower bound and scale upper bound.
KOKKOS_INLINE_FUNCTION
Recovery recover(Conserved u, GammaLaw eos) {
  const Recovery failed{Status::invalid_conserved, {}, 0, 0.0};
  if (!valid_eos(eos)) return {Status::invalid_eos, {}, 0, 0.0};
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
  const Real f_low = pressure_residual(low, d, e, t, sx, sy, sz, a);
  const Real f_high = pressure_residual(high, d, e, t, sx, sy, sz, a);
  if (!Kokkos::isfinite(f_low) || !Kokkos::isfinite(f_high))
    return {Status::arithmetic_failure, {}, 0, 0.0};
  if (!(f_low < 0.0)) return {Status::pressure_boundary, {}, 0, Kokkos::fabs(f_low)};
  if (!(f_high > 0.0)) return {Status::arithmetic_failure, {}, 0, Kokkos::fabs(f_high)};
  Real x = 0.0, f = 0.0;
  int iteration = 0;
  for (; iteration < 120; ++iteration) {
    x = low + 0.5 * (high - low);
    if (x == low || x == high) break;
    f = pressure_residual(x, d, e, t, sx, sy, sz, a);
    if (!Kokkos::isfinite(f))
      return {Status::arithmetic_failure, {}, iteration + 1, 0.0};
    if (f < 0.0) low = x;
    else high = x;
  }
  if (iteration == 120) return {Status::no_convergence, {}, iteration, Kokkos::fabs(f)};
  f = pressure_residual(x, d, e, t, sx, sy, sz, a);
  if (!Kokkos::isfinite(f) || Kokkos::fabs(f) > 1e-12 * (e + x))
    return {Status::no_convergence, {}, iteration, Kokkos::fabs(f)};
  const Real q = e + x;
  const Real vx = sx / q, vy = sy / q, vz = sz / q;
  const Real rho = u.D * Kokkos::sqrt(1.0 - vx * vx - vy * vy - vz * vz);
  const Primitive p{rho, vx, vy, vz, x * scale};
  const Status status = validate(p, eos);
  if (status != Status::ok) return {Status::arithmetic_failure, {}, iteration, Kokkos::fabs(f)};
  return {Status::ok, p, iteration, Kokkos::fabs(f)};
}

KOKKOS_INLINE_FUNCTION
Result<Conserved> physical_flux(Primitive p, GammaLaw eos, int axis) {
  if (axis < 0 || axis > 2) return {Status::invalid_axis, {}};
  const auto converted = to_conserved(p, eos);
  if (converted.status != Status::ok) return converted;
  const Conserved u = converted.value;
  const Real vn = axis == 0 ? p.vx : (axis == 1 ? p.vy : p.vz);
  const Real sn = axis == 0 ? u.Sx : (axis == 1 ? u.Sy : u.Sz);
  const Conserved f{u.D * vn, u.Sx * vn + (axis == 0 ? p.p : 0.0),
                    u.Sy * vn + (axis == 1 ? p.p : 0.0),
                    u.Sz * vn + (axis == 2 ? p.p : 0.0), sn - u.D * vn};
  if (!Kokkos::isfinite(f.D) || !Kokkos::isfinite(f.Sx) ||
      !Kokkos::isfinite(f.Sy) || !Kokkos::isfinite(f.Sz) ||
      !Kokkos::isfinite(f.tau)) return {Status::arithmetic_failure, {}};
  return {Status::ok, f};
}

// R4 section 9.3, equations (80)-(81), including tangential velocities.
KOKKOS_INLINE_FUNCTION
Result<Speeds> characteristic_speeds(Primitive p, GammaLaw eos, int axis) {
  if (axis < 0 || axis > 2) return {Status::invalid_axis, {}};
  const auto cs = sound_speed_squared(p, eos);
  if (cs.status != Status::ok) return {cs.status, {}};
  const Real vn = axis == 0 ? p.vx : (axis == 1 ? p.vy : p.vz);
  const Real v2 = velocity_squared(p);
  const Real cs2 = cs.value;
  const Real radicand = (1.0 - v2) *
      (1.0 - vn * vn - (v2 - vn * vn) * cs2);
  const Real denominator = 1.0 - v2 * cs2;
  if (!(radicand > 0.0 && denominator > 0.0))
    return {Status::arithmetic_failure, {}};
  const Real acoustic = Kokkos::sqrt(cs2 * radicand);
  const Speeds waves{(vn * (1.0 - cs2) - acoustic) / denominator,
                     vn, (vn * (1.0 - cs2) + acoustic) / denominator};
  if (!(waves.minus > -1.0 && waves.plus < 1.0 &&
        waves.minus < waves.contact && waves.contact < waves.plus))
    return {Status::arithmetic_failure, {}};
  return {Status::ok, waves};
}

}  // namespace lich::srhd
