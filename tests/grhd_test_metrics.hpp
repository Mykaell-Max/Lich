#pragma once

#include <lich/grhd.hpp>

// Prescribed stationary metrics for solver tests. All describe flat spacetime
// unless stated. In a named namespace: nvcc rejects unnamed-namespace types as
// template arguments of a function that contains an extended lambda.
namespace lich_test {

using lich::Real;
using lich::grhd::MetricPoint;

KOKKOS_INLINE_FUNCTION
MetricPoint minkowski_point() {
  MetricPoint m{};
  m.alpha = 1.0;
  for (int i = 0; i < 3; ++i) m.gamma[i][i] = 1.0;
  return m;
}

// T = t/alpha0. alpha0 = 1 is Minkowski.
struct ConstantLapse {
  Real alpha0;
  KOKKOS_INLINE_FUNCTION
  MetricPoint operator()(Real, Real, Real) const {
    MetricPoint m = minkowski_point();
    m.alpha = alpha0;
    return m;
  }
};

// X = x - beta0 t.
struct ConstantShift {
  Real beta0;
  KOKKOS_INLINE_FUNCTION
  MetricPoint operator()(Real, Real, Real) const {
    MetricPoint m = minkowski_point();
    m.beta[0] = beta0;
    return m;
  }
};

// alpha = 1 + slope x. Not flat and not periodic: configuration checks only.
struct LinearLapse {
  Real slope;
  KOKKOS_INLINE_FUNCTION
  MetricPoint operator()(Real x, Real, Real) const {
    MetricPoint m = minkowski_point();
    m.alpha = 1.0 + slope * x;
    m.d_alpha[0] = slope;
    return m;
  }
};

}  // namespace lich_test
