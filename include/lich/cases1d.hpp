#pragma once

#include <lich/solver1d.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace lich::cases1d {

// R4, Marti & Muller (2003), Table 7 and sections 6.2.1-6.2.2.
// Problem 1's right pressure is the explicit positive 1e-6 approximation
// to the review's rounded 0.00, consistent with M2's p>0 domain.
inline std::vector<srhd::Primitive> blast(int problem, int n) {
  if ((problem != 1 && problem != 2) || n < 2 || n % 2 != 0) return {};
  const srhd::Primitive left = problem == 1
      ? srhd::Primitive{10, 0, 0, 0, 13.33}
      : srhd::Primitive{1, 0, 0, 0, 1000};
  const srhd::Primitive right = problem == 1
      ? srhd::Primitive{1, 0, 0, 0, 1e-6}
      : srhd::Primitive{1, 0, 0, 0, 0.01};
  std::vector<srhd::Primitive> result(n);
  for (int i = 0; i < n; ++i) result[i] = i < n / 2 ? left : right;
  return result;
}

// Cell averages for the exact constant-p, constant-v translated entropy wave.
inline std::vector<srhd::Primitive> entropy_wave(int n) {
  if (n < 2) return {};
  std::vector<srhd::Primitive> result(n);
  const Real sinc = std::sin(std::numbers::pi_v<Real> / n) /
                    (std::numbers::pi_v<Real> / n);
  for (int i = 0; i < n; ++i) {
    const Real x = (i + 0.5) / static_cast<Real>(n);
    result[i] = {1 + 0.1 * sinc * std::sin(2 * std::numbers::pi_v<Real> * x),
                 0.3, 0, 0, 1};
  }
  return result;
}

}  // namespace lich::cases1d
