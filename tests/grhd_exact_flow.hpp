#pragma once

#include <lich/grhd.hpp>

#include <array>
#include <cmath>
#include <numbers>

// Exact flat-spacetime flow seen in other coordinates. The densitized state is
// built from the four-dimensional stress-energy tensor and the Jacobian of the
// coordinate map, not from the 3+1 algebra of the solver:
//   Dbar = sqrt(-g) rho u^T,  Sbar_j = sqrt(-g) T^T_j,
//   taubar = sqrt(-g) alpha T^TT - Dbar,  alpha^2 = -1/g^TT.
// R9 section 2.1.3; R28 section 3.
namespace lich_test {

using Matrix4 = std::array<std::array<lich::Real, 4>, 4>;

// Minkowski point of a code point, forward[m][a]=dX^m/dx^a and its inverse.
struct MapPoint {
  std::array<lich::Real, 4> x;
  Matrix4 forward, inverse;
  lich::Real root_minus_g;
};

struct TiltedMap {
  lich::Real a;
  MapPoint operator()(lich::Real T, lich::Real X, lich::Real Y, lich::Real Z) const {
    const lich::Real q = std::sqrt(1.0 + a * a);
    MapPoint m{};
    m.x = {(T - a * X) / q, (X + a * T) / q, Y, Z};
    m.forward[0] = {1.0 / q, a / q, 0, 0};
    m.forward[1] = {-a / q, 1.0 / q, 0, 0};
    m.forward[2] = {0, 0, 1, 0};
    m.forward[3] = {0, 0, 0, 1};
    m.inverse[0] = {1.0 / q, -a / q, 0, 0};
    m.inverse[1] = {a / q, 1.0 / q, 0, 0};
    m.inverse[2] = {0, 0, 1, 0};
    m.inverse[3] = {0, 0, 0, 1};
    m.root_minus_g = 1.0;
    return m;
  }
};

// Entropy wave: rho = 1 + amplitude sin 2 pi (x + y - (v^x + v^y) t), constant
// v and p. amplitude = 0 is a uniform flow.
struct EntropyWave {
  lich::Real amplitude = 0.2;
  std::array<lich::Real, 3> v{0.2, 0.3, -0.1};
  lich::Real p = 1.0, gamma = 4.0 / 3.0;

  lich::Real density(const std::array<lich::Real, 4>& x) const {
    return 1.0 + amplitude * std::sin(2.0 * std::numbers::pi_v<lich::Real> *
                                      (x[1] - v[0] * x[0] + x[2] - v[1] * x[0]));
  }

  std::array<lich::Real, 4> four_velocity() const {
    const lich::Real W =
        1.0 / std::sqrt(1.0 - v[0] * v[0] - v[1] * v[1] - v[2] * v[2]);
    return {W, W * v[0], W * v[1], W * v[2]};
  }
};

struct ExactPoint {
  lich::grhd::Densitized u;
  lich::grhd::Primitive p;  // Eulerian v^i = (u^i/u^T + beta^i)/alpha
};

template <typename Map>
ExactPoint exact_point(const Map& map, const EntropyWave& flow, lich::Real T,
                       lich::Real X, lich::Real Y, lich::Real Z) {
  using lich::Real;
  const MapPoint m = map(T, X, Y, Z);
  const Real rho = flow.density(m.x);
  const auto w = flow.four_velocity();
  const Real eta[4] = {-1, 1, 1, 1};
  const Real rhoh = rho + flow.gamma / (flow.gamma - 1.0) * flow.p;
  Real stress[4][4]{};  // contravariant, Minkowski coordinates
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b)
      stress[a][b] = rhoh * w[a] * w[b] + (a == b ? eta[a] * flow.p : 0.0);
  Real velocity[4]{}, inverse_time[4]{}, energy = 0.0;
  for (int n = 0; n < 4; ++n)
    for (int a = 0; a < 4; ++a) {
      velocity[n] += m.forward[n][a] * w[a];
      inverse_time[n] += m.forward[0][a] * m.forward[n][a] * eta[a];
    }
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b)
      energy += m.forward[0][a] * m.forward[0][b] * stress[a][b];
  const Real alpha = 1.0 / std::sqrt(-inverse_time[0]);
  ExactPoint e{};
  e.u.D = m.root_minus_g * rho * velocity[0];
  for (int j = 0; j < 3; ++j) {
    Real mixed = 0.0;
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b)
        mixed += m.forward[0][a] * stress[a][b] * eta[b] * m.inverse[b][j + 1];
    e.u.S[j] = m.root_minus_g * mixed;
    // beta^j = alpha^2 g^{Tj}
    e.p.v[j] = (velocity[j + 1] / velocity[0] +
                alpha * alpha * inverse_time[j + 1]) / alpha;
  }
  e.u.tau = m.root_minus_g * alpha * energy - e.u.D;
  e.p.rho = rho;
  e.p.p = flow.p;
  return e;
}

}  // namespace lich_test
