#pragma once

#include <lich/grhd_solver3d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

// Host-side checks shared by the GRHD solver tests.
namespace lich_test {

namespace gr = lich::grhd_solver3d;
using lich::Real;
using lich::grhd::Densitized;
using lich::grhd::Primitive;
using lich::solver3d::Boundary;
using FlatPrimitive = lich::srhd::Primitive;
using FlatConserved = lich::srhd::Conserved;
using Vector5 = std::array<Real, 5>;

inline Vector5 values(const FlatPrimitive& p) { return {p.rho, p.vx, p.vy, p.vz, p.p}; }
inline Vector5 values(const Primitive& p) { return {p.rho, p.v[0], p.v[1], p.v[2], p.p}; }
inline Vector5 values(const FlatConserved& u) { return {u.D, u.Sx, u.Sy, u.Sz, u.tau}; }
inline Vector5 values(const Densitized& u) { return {u.D, u.S[0], u.S[1], u.S[2], u.tau}; }

template <typename A, typename B>
Real error(const A& left, const B& right) {
  const Vector5 a = values(left), b = values(right);
  Real worst = 0;
  for (int c = 0; c < 5; ++c) {
    const Real e = std::abs(a[c] - b[c]) /
                   std::max({Real(1), std::abs(a[c]), std::abs(b[c])});
    if (!std::isfinite(e)) return 1e300;
    worst = std::max(worst, e);
  }
  return worst;
}

template <typename A, typename B>
Real error(const std::vector<A>& a, const std::vector<B>& b) {
  if (a.empty() || a.size() != b.size()) return 1e300;
  Real worst = 0;
  for (std::size_t c = 0; c < a.size(); ++c) worst = std::max(worst, error(a[c], b[c]));
  return worst;
}

// B9: change of the volume integral against boundary flux plus source.
inline Real budget(const gr::Step& s) {
  const Vector5 a = values(s.before), b = values(s.after),
                f = values(s.boundary_change), q = values(s.source_change);
  Real worst = 0;
  for (int c = 0; c < 5; ++c)
    worst = std::max(worst, std::abs((b[c] - a[c]) - (f[c] + q[c])) /
                                std::max(Real(1), std::abs(a[c])));
  return worst;
}

inline bool verdict(bool ok) {
  std::cout << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return ok;
}

inline void report(const gr::Failure& f) {
  std::cerr << "FAIL grhd status=" << static_cast<int>(f.status)
            << " physics=" << static_cast<int>(f.physics)
            << " pressure=" << static_cast<int>(f.pressure)
            << " stage=" << f.stage << " axis=" << f.axis << " i=" << f.i
            << " j=" << f.j << " k=" << f.k << '\n';
}

inline std::array<Boundary, 6> all(Boundary b) { return {b, b, b, b, b, b}; }

struct Run {
  bool ok = false;
  int steps = 0;
  Real defect = 0, mass = 0, source = 0;
  std::vector<Primitive> primitives;
};

template <typename Solver>
Run evolve(Solver& solver, Real final_time) {
  Run run{};
  gr::Progress progress{};
  const Densitized first = solver.totals();
  while (progress.time < final_time && progress.accepted_steps < 20000) {
    const auto step = solver.advance(final_time - progress.time);
    if (!progress.accept(step, final_time)) {
      report(step.failure);
      return run;
    }
    run.defect = std::max(run.defect, budget(step));
    run.source = std::max(run.source, step.max_source);
  }
  run.primitives = solver.primitives();
  run.steps = progress.accepted_steps;
  run.mass = std::abs(solver.totals().D - first.D) / first.D;
  run.ok = progress.time == final_time && !run.primitives.empty();
  return run;
}

}  // namespace lich_test
