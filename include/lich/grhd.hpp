#pragma once

#include <lich/srhd.hpp>

namespace lich::grhd {

// R8; R9, sections 2.1.3 and 5.2; R28, section 3. Stationary prescribed
// metric, (-,+,+,+), G=c=1. Spatial indices are 0,1,2 in code.
struct MetricPoint {
  Real alpha;
  Real beta[3];                 // contravariant shift
  Real gamma[3][3];            // covariant spatial metric
  Real d_alpha[3];             // partial_j alpha
  Real d_beta[3][3];          // partial_j beta^i, indexed [j][i]
  Real d_gamma[3][3][3];     // partial_k gamma_ij, indexed [k][i][j]
};

struct Geometry {
  MetricPoint metric;
  Real inverse[3][3];
  Real K[3][3];                // K_ij = (Lie_beta gamma)_ij/(2 alpha)
  Real determinant;
  Real sqrt_gamma;
};

struct Primitive {
  Real rho;
  Real v[3];                 // Eulerian contravariant velocity
  Real p;
};

struct Conserved {
  Real D;
  Real S[3];                 // covariant momentum, undensitized
  Real tau;
};

struct Densitized {
  Real D;
  Real S[3];                 // covariant momentum times sqrt(gamma)
  Real tau;
};

enum class Status : int {
  ok,
  nonfinite_metric,
  invalid_metric,
  metric_arithmetic_failure,
  invalid_eos,
  nonfinite_state,
  invalid_primitive,
  invalid_conserved,
  invalid_axis,
  recovery_failure,
  arithmetic_failure
};

template <typename T>
struct Result {
  Status status;
  T value;
};

struct Recovery {
  Status status;
  srhd::Status pressure_status;
  Primitive value;
  int iterations;
  Real scaled_residual;
};

struct Speeds {
  Real minus, contact, plus;
};

struct StressEnergy {
  Real T[4][4];               // contravariant T^{mu nu}, time index 0
};

KOKKOS_INLINE_FUNCTION
bool finite(Conserved u) {
  return Kokkos::isfinite(u.D) && Kokkos::isfinite(u.S[0]) &&
         Kokkos::isfinite(u.S[1]) && Kokkos::isfinite(u.S[2]) &&
         Kokkos::isfinite(u.tau);
}

KOKKOS_INLINE_FUNCTION
bool finite(Densitized u) {
  return Kokkos::isfinite(u.D) && Kokkos::isfinite(u.S[0]) &&
         Kokkos::isfinite(u.S[1]) && Kokkos::isfinite(u.S[2]) &&
         Kokkos::isfinite(u.tau);
}

KOKKOS_INLINE_FUNCTION
Result<Geometry> prepare(MetricPoint m) {
  if (!Kokkos::isfinite(m.alpha)) return {Status::nonfinite_metric, {}};
  for (int i = 0; i < 3; ++i) {
    if (!Kokkos::isfinite(m.beta[i]) || !Kokkos::isfinite(m.d_alpha[i]))
      return {Status::nonfinite_metric, {}};
    for (int j = 0; j < 3; ++j) {
      if (!Kokkos::isfinite(m.gamma[i][j]) ||
          !Kokkos::isfinite(m.d_beta[i][j]))
        return {Status::nonfinite_metric, {}};
      for (int k = 0; k < 3; ++k)
        if (!Kokkos::isfinite(m.d_gamma[i][j][k]))
          return {Status::nonfinite_metric, {}};
    }
  }
  if (!(m.alpha > 0.0)) return {Status::invalid_metric, {}};
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j) {
      if (m.gamma[i][j] != m.gamma[j][i])
        return {Status::invalid_metric, {}};
      for (int k = 0; k < 3; ++k)
        if (m.d_gamma[k][i][j] != m.d_gamma[k][j][i])
          return {Status::invalid_metric, {}};
    }

  // Cholesky proves positive definiteness; positive determinant alone does not.
  const Real l00 = Kokkos::sqrt(m.gamma[0][0]);
  if (!(l00 > 0.0) || !Kokkos::isfinite(l00))
    return {Status::invalid_metric, {}};
  const Real l10 = m.gamma[1][0] / l00;
  const Real l20 = m.gamma[2][0] / l00;
  const Real p11 = m.gamma[1][1] - l10 * l10;
  if (!(p11 > 0.0) || !Kokkos::isfinite(p11))
    return {Status::invalid_metric, {}};
  const Real l11 = Kokkos::sqrt(p11);
  const Real l21 = (m.gamma[2][1] - l20 * l10) / l11;
  const Real p22 = m.gamma[2][2] - l20 * l20 - l21 * l21;
  if (!(p22 > 0.0) || !Kokkos::isfinite(p22))
    return {Status::invalid_metric, {}};
  const Real l22 = Kokkos::sqrt(p22);
  const Real sqrt_gamma = l00 * l11 * l22;
  const Real determinant = sqrt_gamma * sqrt_gamma;
  if (!(sqrt_gamma > 0.0) || !Kokkos::isfinite(determinant))
    return {Status::metric_arithmetic_failure, {}};

  Geometry g{};
  g.metric = m;
  g.sqrt_gamma = sqrt_gamma;
  g.determinant = determinant;
  // Invert through triangular solves, one basis vector per column.
  for (int col = 0; col < 3; ++col) {
    const Real y0 = (col == 0 ? 1.0 : 0.0) / l00;
    const Real y1 = ((col == 1 ? 1.0 : 0.0) - l10 * y0) / l11;
    const Real y2 = ((col == 2 ? 1.0 : 0.0) - l20 * y0 - l21 * y1) / l22;
    g.inverse[2][col] = y2 / l22;
    g.inverse[1][col] = (y1 - l21 * g.inverse[2][col]) / l11;
    g.inverse[0][col] = (y0 - l10 * g.inverse[1][col] -
                         l20 * g.inverse[2][col]) / l00;
  }
  Real inverse_error = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      if (!Kokkos::isfinite(g.inverse[i][j]))
        return {Status::metric_arithmetic_failure, {}};
      Real identity = 0.0;
      for (int k = 0; k < 3; ++k)
        identity += m.gamma[i][k] * g.inverse[k][j];
      const Real error = Kokkos::fabs(identity - (i == j ? 1.0 : 0.0));
      if (error > inverse_error) inverse_error = error;
    }
  if (!(inverse_error <= 1e-12))
    return {Status::metric_arithmetic_failure, {}};
  // Stationarity: partial_t gamma_ij = 0, K_ij = Lie_beta gamma_ij/(2 alpha).
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Real lie = 0.0;
      for (int k = 0; k < 3; ++k)
        lie += m.beta[k] * m.d_gamma[k][i][j] +
               m.gamma[i][k] * m.d_beta[j][k] +
               m.gamma[j][k] * m.d_beta[i][k];
      g.K[i][j] = lie / (2.0 * m.alpha);
      if (!Kokkos::isfinite(g.K[i][j]))
        return {Status::metric_arithmetic_failure, {}};
    }
  return {Status::ok, g};
}

KOKKOS_INLINE_FUNCTION
Real velocity_squared(Primitive p, const Geometry& g) {
  Real v2 = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      v2 += g.metric.gamma[i][j] * p.v[i] * p.v[j];
  return v2;
}

KOKKOS_INLINE_FUNCTION
Status validate(Primitive p, const Geometry& g, srhd::GammaLaw eos) {
  if (!srhd::valid_eos(eos)) return Status::invalid_eos;
  if (!Kokkos::isfinite(p.rho) || !Kokkos::isfinite(p.p))
    return Status::nonfinite_state;
  for (int i = 0; i < 3; ++i)
    if (!Kokkos::isfinite(p.v[i])) return Status::nonfinite_state;
  const Real v2 = velocity_squared(p, g);
  if (!Kokkos::isfinite(v2)) return Status::arithmetic_failure;
  if (!(p.rho > 0.0 && p.p > 0.0 && v2 >= 0.0 && v2 < 1.0))
    return Status::invalid_primitive;
  return Status::ok;
}

KOKKOS_INLINE_FUNCTION
Result<Conserved> to_undensitized(Primitive p, const Geometry& g,
                                 srhd::GammaLaw eos) {
  const Status check = validate(p, g, eos);
  if (check != Status::ok) return {check, {}};
  const Real W = 1.0 / Kokkos::sqrt(1.0 - velocity_squared(p, g));
  const Real H = (p.rho + eos.gamma * p.p / (eos.gamma - 1.0)) * W * W;
  Conserved u{};
  u.D = p.rho * W;
  for (int i = 0; i < 3; ++i) {
    Real covariant_v = 0.0;
    for (int j = 0; j < 3; ++j)
      covariant_v += g.metric.gamma[i][j] * p.v[j];
    u.S[i] = H * covariant_v;
  }
  u.tau = H - p.p - u.D;
  return finite(u) ? Result<Conserved>{Status::ok, u}
                   : Result<Conserved>{Status::arithmetic_failure, {}};
}

KOKKOS_INLINE_FUNCTION
Result<Densitized> to_conserved(Primitive p, const Geometry& g,
                               srhd::GammaLaw eos) {
  const auto undensitized = to_undensitized(p, g, eos);
  if (undensitized.status != Status::ok)
    return {undensitized.status, {}};
  Densitized u{};
  u.D = g.sqrt_gamma * undensitized.value.D;
  for (int i = 0; i < 3; ++i)
    u.S[i] = g.sqrt_gamma * undensitized.value.S[i];
  u.tau = g.sqrt_gamma * undensitized.value.tau;
  return finite(u) ? Result<Densitized>{Status::ok, u}
                   : Result<Densitized>{Status::arithmetic_failure, {}};
}

KOKKOS_INLINE_FUNCTION
Result<StressEnergy> stress_energy(Primitive p, const Geometry& g,
                                   srhd::GammaLaw eos) {
  const auto converted = to_undensitized(p, g, eos);
  if (converted.status != Status::ok) return {converted.status, {}};
  const Conserved u = converted.value;
  const Real E = u.D + u.tau;
  const Real H = E + p.p;
  Real raised[3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      raised[i] += g.inverse[i][j] * u.S[j];
  StressEnergy result{};
  const Real alpha = g.metric.alpha;
  result.T[0][0] = E / (alpha * alpha);
  for (int i = 0; i < 3; ++i) {
    result.T[0][i+1] = raised[i] / alpha -
                       E * g.metric.beta[i] / (alpha * alpha);
    result.T[i+1][0] = result.T[0][i+1];
    for (int j = 0; j < 3; ++j) {
      const Real Aij = H * p.v[i] * p.v[j] + p.p * g.inverse[i][j];
      result.T[i+1][j+1] = Aij -
          (g.metric.beta[i]*raised[j] + g.metric.beta[j]*raised[i])/alpha +
          E*g.metric.beta[i]*g.metric.beta[j]/(alpha*alpha);
    }
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      if (!Kokkos::isfinite(result.T[i][j]))
        return {Status::arithmetic_failure, {}};
  return {Status::ok, result};
}

KOKKOS_INLINE_FUNCTION
Recovery recover(Densitized weighted, const Geometry& g,
                 srhd::GammaLaw eos) {
  if (!srhd::valid_eos(eos))
    return {Status::invalid_eos, srhd::Status::invalid_eos, {}, 0, 0.0};
  if (!finite(weighted))
    return {Status::nonfinite_state, srhd::Status::nonfinite_input, {}, 0, 0.0};
  Conserved u{};
  u.D = weighted.D / g.sqrt_gamma;
  u.tau = weighted.tau / g.sqrt_gamma;
  for (int i = 0; i < 3; ++i) u.S[i] = weighted.S[i] / g.sqrt_gamma;
  if (!finite(u))
    return {Status::arithmetic_failure, srhd::Status::arithmetic_failure,
            {}, 0, 0.0};
  Real raised[3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      raised[i] += g.inverse[i][j] * u.S[j];
  Real s2 = 0.0;
  for (int i = 0; i < 3; ++i) s2 += u.S[i] * raised[i];
  if (!Kokkos::isfinite(s2) || !(s2 >= 0.0))
    return {Status::arithmetic_failure, srhd::Status::arithmetic_failure,
            {}, 0, 0.0};
  const Real s = Kokkos::sqrt(s2);
  if (!Kokkos::isfinite(s))
    return {Status::arithmetic_failure, srhd::Status::arithmetic_failure,
            {}, 0, 0.0};
  const auto root = srhd::recover({u.D, s, 0.0, 0.0, u.tau}, eos);
  if (root.status != srhd::Status::ok) {
    const Status status = root.status == srhd::Status::invalid_conserved
                              ? Status::invalid_conserved
                              : Status::recovery_failure;
    return {status, root.status, {}, root.iterations, root.scaled_residual};
  }
  const Real q = u.tau + u.D + root.value.p;
  if (!(q > 0.0) || !Kokkos::isfinite(q))
    return {Status::arithmetic_failure, srhd::Status::arithmetic_failure,
            {}, root.iterations, root.scaled_residual};
  Primitive p{};
  p.rho = root.value.rho;
  p.p = root.value.p;
  for (int i = 0; i < 3; ++i) p.v[i] = raised[i] / q;
  const Status check = validate(p, g, eos);
  if (check != Status::ok)
    return {Status::recovery_failure, root.status, {}, root.iterations,
            root.scaled_residual};
  return {Status::ok, root.status, p, root.iterations,
          root.scaled_residual};
}

KOKKOS_INLINE_FUNCTION
Result<Densitized> coordinate_flux(Primitive p, const Geometry& g,
                                   srhd::GammaLaw eos, int axis) {
  if (axis < 0 || axis > 2) return {Status::invalid_axis, {}};
  const auto converted = to_conserved(p, g, eos);
  if (converted.status != Status::ok) return converted;
  const Real transport = g.metric.alpha * p.v[axis] - g.metric.beta[axis];
  Densitized f{};
  f.D = converted.value.D * transport;
  for (int j = 0; j < 3; ++j)
    f.S[j] = converted.value.S[j] * transport +
             (j == axis ? g.metric.alpha * g.sqrt_gamma * p.p : 0.0);
  f.tau = converted.value.tau * transport +
          g.metric.alpha * g.sqrt_gamma * p.p * p.v[axis];
  return finite(f) ? Result<Densitized>{Status::ok, f}
                   : Result<Densitized>{Status::arithmetic_failure, {}};
}

KOKKOS_INLINE_FUNCTION
Result<Densitized> geometric_source(Primitive p, const Geometry& g,
                                    srhd::GammaLaw eos) {
  const auto converted = to_undensitized(p, g, eos);
  if (converted.status != Status::ok)
    return {converted.status, {}};
  const Conserved u = converted.value;
  const Real E = u.tau + u.D;
  const Real H = E + p.p;
  Real raised[3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      raised[i] += g.inverse[i][j] * u.S[j];
  Densitized q{};
  for (int j = 0; j < 3; ++j) {
    Real source = -E * g.metric.d_alpha[j];
    for (int k = 0; k < 3; ++k) {
      source += u.S[k] * g.metric.d_beta[j][k];
      for (int l = 0; l < 3; ++l) {
        const Real Akl = H * p.v[k] * p.v[l] + p.p * g.inverse[k][l];
        source += 0.5 * g.metric.alpha * Akl *
                  g.metric.d_gamma[j][k][l];
      }
    }
    q.S[j] = g.sqrt_gamma * source;
  }
  Real energy = 0.0;
  for (int i = 0; i < 3; ++i) {
    energy -= raised[i] * g.metric.d_alpha[i];
    for (int j = 0; j < 3; ++j) {
      const Real Aij = H * p.v[i] * p.v[j] + p.p * g.inverse[i][j];
      energy += g.metric.alpha * g.K[i][j] * Aij;
    }
  }
  q.tau = g.sqrt_gamma * energy;
  return finite(q) ? Result<Densitized>{Status::ok, q}
                   : Result<Densitized>{Status::arithmetic_failure, {}};
}

KOKKOS_INLINE_FUNCTION
Result<Speeds> characteristic_speeds(Primitive p, const Geometry& g,
                                    srhd::GammaLaw eos, int axis) {
  if (axis < 0 || axis > 2) return {Status::invalid_axis, {}};
  const Status check = validate(p, g, eos);
  if (check != Status::ok) return {check, {}};
  const Real v2 = velocity_squared(p, g);
  const Real h = 1.0 + eos.gamma * p.p /
                             ((eos.gamma - 1.0) * p.rho);
  const Real cs2 = eos.gamma * p.p / (p.rho * h);
  const Real denom = 1.0 - v2 * cs2;
  const Real rad = (1.0 - v2) *
      (g.inverse[axis][axis] * denom -
       p.v[axis] * p.v[axis] * (1.0 - cs2));
  if (!(cs2 > 0.0 && cs2 < 1.0 && denom > 0.0 && rad > 0.0) ||
      !Kokkos::isfinite(rad)) return {Status::arithmetic_failure, {}};
  const Real base = p.v[axis] * (1.0 - cs2);
  const Real acoustic = Kokkos::sqrt(cs2 * rad);
  const Speeds result{
      g.metric.alpha * (base - acoustic) / denom - g.metric.beta[axis],
      g.metric.alpha * p.v[axis] - g.metric.beta[axis],
      g.metric.alpha * (base + acoustic) / denom - g.metric.beta[axis]};
  if (!Kokkos::isfinite(result.minus) ||
      !Kokkos::isfinite(result.contact) ||
      !Kokkos::isfinite(result.plus) ||
      !(result.minus < result.contact && result.contact < result.plus))
    return {Status::arithmetic_failure, {}};
  return {Status::ok, result};
}

}  // namespace lich::grhd
