// Cold smooth flow with an independently evolved energy variable (D061).
// Exact solution: rho=1+0.1 sin 2pi(x-0.3t), v=0.3 and p constant. D, S and tau
// are linear in rho, so their cell averages are exact and any pressure error
// comes from rounding in the evolved energy and from the recovery.
#include <lich/solver1d.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <vector>

namespace {

using lich::Real;
using lich::solver1d::Boundary;
using lich::solver1d::Method;
using lich::solver1d::Solver;
using lich::solver1d::Totals;
using lich::srhd::Primitive;

constexpr Real pi = std::numbers::pi_v<Real>;

Real density(int i, int n, Real shift) {
  const Real sinc = std::sin(pi / n) / (pi / n);
  return 1 + 0.1 * sinc * std::sin(2 * pi * ((i + 0.5) / n - shift));
}

Real difference(Totals before, Totals after, Totals expected) {
  const auto component = [](Real old, Real now, Real change) {
    return std::abs((now - old) - change) / std::max(1.0, std::abs(old));
  };
  return std::max({component(before.D, after.D, expected.D),
                   component(before.Sx, after.Sx, expected.Sx),
                   component(before.Sy, after.Sy, expected.Sy),
                   component(before.Sz, after.Sz, expected.Sz),
                   component(before.tau, after.tau, expected.tau)});
}

struct Run {
  bool complete = false;
  int steps = 0;
  Real budget = 0, drift = 0, l1_rho = 0, mean_p = 0, max_p = 0, max_v = 0;
};

Run evolve(int n, Real pressure) {
  Run run;
  const lich::srhd::GammaLaw eos{5.0 / 3.0};
  Solver solver(n, 0, 1, eos, Boundary::periodic, 0.4, Method::plm_ssprk2);
  std::vector<Primitive> initial(n);
  for (int i = 0; i < n; ++i) initial[i] = {density(i, n, 0), 0.3, 0, 0, pressure};
  if (solver.load(initial).status != lich::solver1d::Status::ok) return run;
  const Totals start = solver.totals();
  constexpr Real final_time = 1;
  Real time = 0;
  while (time < final_time) {
    if (run.steps >= 10000) return run;
    const Real remaining = final_time - time;
    const auto step = solver.advance(remaining);
    if (step.failure.status != lich::solver1d::Status::ok) {
      std::cerr << "FAIL cold flow n=" << n << " p=" << pressure << " step="
                << run.steps << " stage=" << step.failure.stage << " index="
                << step.failure.index << " physics="
                << static_cast<int>(step.failure.physics) << '\n';
      return run;
    }
    run.budget = std::max(run.budget,
                          difference(step.before, step.after, step.boundary_change));
    time = step.dt == remaining ? final_time : time + step.dt;
    ++run.steps;
  }
  run.drift = difference(start, solver.totals(), {});
  const auto cells = solver.cells();
  for (int i = 0; i < n; ++i) {
    const auto p = lich::srhd::recover(cells[i], eos);
    if (p.status != lich::srhd::Status::ok) return run;
    const Real error = std::abs(p.value.p / pressure - 1);
    run.l1_rho += std::abs(p.value.rho - density(i, n, 0.3)) / n;
    run.mean_p += error / n;
    run.max_p = std::max(run.max_p, error);
    run.max_v = std::max(run.max_v, std::abs(p.value.vx - 0.3));
  }
  run.complete = true;
  return run;
}

bool cold_flow(Real pressure) {
  bool passed = true;
  std::vector<Real> errors;
  for (int n : {64, 128, 256}) {
    const Run run = evolve(n, pressure);
    if (!run.complete) return false;
    errors.push_back(run.l1_rho);
    passed &= run.budget <= 1e-10 && run.drift <= 1e-10;
    std::cout << "cold_flow p=" << pressure << " n=" << n << " steps=" << run.steps
              << " l1_rho=" << run.l1_rho << " mean_relative_p=" << run.mean_p
              << " max_relative_p=" << run.max_p << " max_v_error=" << run.max_v
              << " budget=" << run.budget << " drift=" << run.drift << '\n';
  }
  const Real order = std::log2(errors[1] / errors[2]);
  passed &= errors[0] > errors[1] && errors[1] > errors[2];
  passed &= order >= 1.7 && order <= 2.3;
  std::cout << "cold_flow p=" << pressure << " order_128_256=" << order
            << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  return passed;
}

}  // namespace

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::cout << std::setprecision(6);
  bool passed = true;
  for (Real pressure : {1e-4, 1e-7, 1e-10}) passed &= cold_flow(pressure);
  std::cout << "cold_flow backend=" << lich::ExecutionSpace::name()
            << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
