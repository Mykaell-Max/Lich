#pragma once

#include "grhd_recovery_candidates.hpp"

// Diagnostic-only FP64 recovery forms; no production solver includes this file.
// tau:    stable energy balance retaining tau, rho=D/W.
// master: Kastaun, Kalinani & Ciolfi (2021), arXiv:2005.01821, equations
//         (40)-(49) specialized to zero magnetic field and a gamma law, with
//         bisection in place of their root solver. Written from the equations.
// rhoeos: control with the pressure and velocity of tau and rho from the EOS.
namespace lich::diagnostic::forms {

enum class Form : int { tau, master, rhoeos };
enum class Contraction : int { stored_inverse, covariant };

struct Fluid { Real D, tau, gamma, M, x[3]; bool ok; };

KOKKOS_INLINE_FUNCTION
Fluid contract(const grhd::Densitized& u, const grhd::Geometry& g,
               srhd::GammaLaw eos, Contraction contraction) {
  Fluid f{};
  f.D = u.D/g.sqrt_gamma;
  f.tau = u.tau/g.sqrt_gamma;
  f.gamma = eos.gamma;
  Real S[3]{};
  for (int i = 0; i < 3; ++i) S[i] = u.S[i]/g.sqrt_gamma;
  if (contraction == Contraction::stored_inverse) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) f.x[i] += g.inverse[i][j]*S[j];
    for (int i = 0; i < 3; ++i) f.M += S[i]*f.x[i];
  } else {
    // G=L D L^T, unit lower L; M is then a sum of nonnegative terms.
    const auto& G = g.metric.gamma;
    const Real d0 = G[0][0];
    if (!(d0 > 0.0)) return f;
    const Real l10 = G[1][0]/d0, l20 = G[2][0]/d0;
    const Real d1 = G[1][1]-l10*G[1][0];
    if (!(d1 > 0.0)) return f;
    const Real l21 = (G[2][1]-l20*G[1][0])/d1;
    const Real d2 = G[2][2]-l20*G[2][0]-l21*l21*d1;
    if (!(d2 > 0.0)) return f;
    const Real y0 = S[0];
    const Real y1 = S[1]-l10*y0;
    const Real y2 = S[2]-l20*y0-l21*y1;
    f.x[2] = y2/d2;
    f.x[1] = y1/d1-l21*f.x[2];
    f.x[0] = y0/d0-l10*f.x[1]-l20*f.x[2];
    f.M = y0*y0/d0+y1*y1/d1+y2*y2/d2;
  }
  const Real E = f.D+f.tau;
  f.ok = f.D > 0.0 && f.M >= 0.0 && E > 0.0 && E*E > f.D*f.D+f.M &&
         Kokkos::isfinite(E) && Kokkos::isfinite(f.M);
  return f;
}

// Final adjacent-value bisection; negative_below is the sign of f(low).
template <class Function>
KOKKOS_INLINE_FUNCTION
bool bisect(Real low, Real high, bool negative_below, const Function& function,
            Real& root) {
  const auto below = [&](Real x) {
    const Real value = function(x);
    return negative_below ? value < 0.0 : value > 0.0;
  };
  if (!below(low) || below(high)) return false;
  for (int i = 0; i < 1100; ++i) {
    const Real middle = low+0.5*(high-low);
    if (middle == low || middle == high) {
      root = middle;
      return true;
    }
    if (below(middle)) low = middle;
    else high = middle;
  }
  return false;
}

struct MasterPoint { Real rho, epsilon, residual; };

KOKKOS_INLINE_FUNCTION
MasterPoint master_point(Real mu, Real q, Real r2, Real D, Real gamma) {
  const Real r = Kokkos::sqrt(r2);
  const Real limit = r/Kokkos::sqrt(1.0+r2);
  Real v = mu*r;
  if (v > limit) v = limit;
  const Real v2 = v*v;
  const Real W = 1.0/Kokkos::sqrt(1.0-v2);
  const Real reduced = q-mu*r2;
  const Real epsilon = W*reduced+v2*(W*W/(1.0+W));
  const Real bounded = epsilon > 0.0 ? epsilon : 0.0;
  const Real a = (gamma-1.0)*bounded/(1.0+bounded);
  const Real nu_a = (1.0+a)*(1.0+bounded)/W;
  const Real nu_b = (1.0+a)*(1.0+reduced);
  const Real nu = nu_a > nu_b ? nu_a : nu_b;
  return {D/W, epsilon, mu-1.0/(nu+r2*mu)};
}

KOKKOS_INLINE_FUNCTION
grhd::Result<grhd::Primitive> recover(const grhd::Densitized& u,
                                      const grhd::Geometry& g,
                                      srhd::GammaLaw eos, Form form,
                                      Contraction contraction) {
  const grhd::Result<grhd::Primitive> failed{grhd::Status::recovery_failure, {}};
  const Fluid f = contract(u, g, eos, contraction);
  if (!srhd::valid_eos(eos) || !f.ok) return failed;
  grhd::Primitive out{};
  if (form == Form::master) {
    const Real q = f.tau/f.D, r2 = f.M/(f.D*f.D);
    const Real high = 1.0/Kokkos::sqrt(1.0+r2)*(1.0+0x1p-50);
    Real mu = 0.0;
    if (!bisect(0.0, high, true, [&](Real x) {
          return master_point(x, q, r2, f.D, f.gamma).residual;
        }, mu)) return failed;
    const MasterPoint point = master_point(mu, q, r2, f.D, f.gamma);
    out.rho = point.rho;
    out.p = (f.gamma-1.0)*point.rho*point.epsilon;
    for (int i = 0; i < 3; ++i) out.v[i] = mu*(f.x[i]/f.D);
  } else {
    const BalanceInput balance{f.D, f.tau, f.M, f.gamma};
    const auto residual = [&](Real p) {
      return pressure_balance(p, balance, Method::balance);
    };
    const Real E = f.D+f.tau;
    Real high = E > 1.0 ? E : 1.0;
    for (int i = 0; i < 128 && residual(high) >= 0.0; ++i) high *= 2.0;
    if (!bisect(0.0, high, false, residual, out.p)) return failed;
    const Real Q = E+out.p;
    for (int i = 0; i < 3; ++i) out.v[i] = f.x[i]/Q;
    const Real v2 = grhd::velocity_squared(out, g);
    const Real root = Kokkos::sqrt(1.0-v2);
    out.rho = f.D*root;
    if (form == Form::rhoeos) {
      const Real W = 1.0/root;
      const Real epsilon = W*(f.tau/f.D-v2*(Q/f.D))+v2*(W*W/(1.0+W));
      out.rho = out.p/((f.gamma-1.0)*epsilon);
    }
  }
  const auto status = grhd::validate(out, g, eos);
  return {status, out};
}

}  // namespace lich::diagnostic::forms
