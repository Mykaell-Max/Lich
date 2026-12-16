#include <lich/cases1d.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {

using lich::Real;
using lich::solver1d::Boundary;
using lich::solver1d::Solver;
using lich::solver1d::Totals;
using lich::srhd::Conserved;
using lich::srhd::GammaLaw;
using lich::srhd::Primitive;
using lich::srhd::Status;

bool check(bool ok, const std::string& label) {
  if (!ok) std::cerr << "FAIL " << label << '\n';
  return ok;
}

Real scaled(Real actual, Real expected) {
  return std::abs(actual - expected) / std::max({1.0, std::abs(actual), std::abs(expected)});
}

Real max_component_error(Conserved a, Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz),
                   scaled(a.tau, b.tau)});
}

Real budget_error(Totals before, Totals after, Totals boundary) {
  const auto component = [](Real old, Real now, Real expected) {
    return std::abs((now - old) - expected) / std::max(1.0, std::abs(old));
  };
  return std::max({component(before.D, after.D, boundary.D),
                   component(before.Sx, after.Sx, boundary.Sx),
                   component(before.Sy, after.Sy, boundary.Sy),
                   component(before.Sz, after.Sz, boundary.Sz),
                   component(before.tau, after.tau, boundary.tau)});
}

struct Evolution {
  bool ok = false;
  int steps = 0;
  Real max_budget = 0;
  std::vector<Conserved> cells;
};

Evolution evolve(Solver& solver, Real final_time) {
  Evolution result{};
  Real time = 0;
  while (time < final_time) {
    if (result.steps >= 10000) {
      std::cerr << "FAIL step cap at time=" << time << '\n';
      return result;
    }
    auto step = solver.advance(final_time - time);
    if (step.failure.status != lich::solver1d::Status::ok) {
      std::cerr << "FAIL step=" << result.steps << " index=" << step.failure.index
                << " solver_status=" << static_cast<int>(step.failure.status)
                << " physics_status=" << static_cast<int>(step.failure.physics) << '\n';
      return result;
    }
    result.max_budget = std::max(result.max_budget,
                                 budget_error(step.before, step.after, step.boundary_change));
    const Real next_time = time + step.dt;
    if (!(next_time > time)) {
      std::cerr << "FAIL time stagnation at time=" << time << '\n';
      return result;
    }
    time = step.dt == final_time - time ? final_time : next_time;
    ++result.steps;
  }
  result.ok = result.max_budget <= 1e-10;
  if (!result.ok) std::cerr << "FAIL conservation budget=" << result.max_budget << '\n';
  result.cells = solver.cells();
  return result;
}

// Independent rest-state HLLE mass flux from the two acoustic speeds.
Real rest_mass_flux(Primitive left, Primitive right, GammaLaw eos) {
  const auto ul = lich::srhd::to_conserved(left, eos);
  const auto ur = lich::srhd::to_conserved(right, eos);
  const Real cl = std::sqrt(lich::srhd::sound_speed_squared(left, eos).value);
  const Real cr = std::sqrt(lich::srhd::sound_speed_squared(right, eos).value);
  const Real c = std::max(cl, cr);
  return -0.5 * c * (ur.value.D - ul.value.D);
}

bool tiny_grid_tests() {
  bool ok = true;
  const GammaLaw eos{5.0 / 3.0};
  const Primitive left{1, 0, 0, 0, 1}, right{2, 0, 0, 0, 1};
  Solver invalid_cfl(2, 0, 1, eos, Boundary::periodic, 0.5);
  Solver invalid_state(2, 0, 1, eos, Boundary::periodic);
  ok &= check(invalid_cfl.load({left, right}).status ==
                  lich::solver1d::Status::invalid_configuration &&
              invalid_state.load({left, {1, 1, 0, 0, 1}}).status ==
                  lich::solver1d::Status::invalid_initial_state &&
              invalid_state.advance(0.1).failure.status ==
                  lich::solver1d::Status::invalid_timestep,
              "explicit configuration and initial-state failures");
  const auto ul = lich::srhd::to_conserved(left, eos);
  const auto ur = lich::srhd::to_conserved(right, eos);
  const auto identical = lich::solver1d::hlle(ul.value, ul.value, eos);
  const auto physical = lich::srhd::physical_flux(left, eos, 0);
  ok &= check(identical.status == Status::ok && physical.status == Status::ok &&
              max_component_error(identical.value, physical.value) <= 1e-12,
              "identical HLLE face");
  const auto face = lich::solver1d::hlle(ul.value, ur.value, eos);
  ok &= check(face.status == Status::ok &&
              scaled(face.value.D, rest_mass_flux(left, right, eos)) <= 1e-12,
              "independent rest HLLE mass flux");
  for (const int n : {2, 3, 7}) for (const auto boundary : {Boundary::periodic, Boundary::outflow}) {
    std::vector<Primitive> initial(n, left);
    initial[n - 1] = right;
    Solver solver(n, 0, 1, eos, boundary);
    const auto loaded = solver.load(initial);
    ok &= check(loaded.status == lich::solver1d::Status::ok, "tiny load");
    if (loaded.status != lich::solver1d::Status::ok) return false;
    const auto step = solver.advance(0.01);
    ok &= check(step.failure.status == lich::solver1d::Status::ok &&
                budget_error(step.before, step.after, step.boundary_change) <= 1e-10,
                "tiny step and boundary budget");
    if (step.failure.status != lich::solver1d::Status::ok) return false;
    if (n == 2) {
      const Real interface_flux = rest_mass_flux(left, right, eos);
      const Real left_flux = boundary == Boundary::periodic
                                 ? rest_mass_flux(right, left, eos) : 0.0;
      const Real expected_first = ul.value.D - (step.dt / solver.dx()) *
                                                     (interface_flux - left_flux);
      ok &= check(scaled(solver.cells()[0].D, expected_first) <= 1e-12,
                  "two-cell ghost mapping and shared flux");
    }
  }
  std::cout << "U04 tiny_grid=" << (ok ? "PASS" : "FAIL") << '\n';
  return ok;
}

bool uniform_test() {
  const GammaLaw eos{5.0 / 3.0};
  const Primitive initial{1, 0.3, 0.1, -0.05, 1};
  Solver solver(37, 0, 1, eos, Boundary::periodic);
  if (solver.load(std::vector<Primitive>(37, initial)).status !=
      lich::solver1d::Status::ok) return false;
  const auto expected = lich::srhd::to_conserved(initial, eos).value;
  const auto initial_totals = solver.totals();
  Real budget = 0;
  for (int k = 0; k < 100; ++k) {
    const auto step = solver.advance(0.01);
    if (step.failure.status != lich::solver1d::Status::ok) return false;
    budget = std::max(budget, budget_error(step.before, step.after, step.boundary_change));
  }
  Real drift = 0;
  for (auto u : solver.cells()) drift = std::max(drift, max_component_error(u, expected));
  const auto final_totals = solver.totals();
  const Real total_drift = budget_error(initial_totals, final_totals, {});
  const bool ok = drift <= 1e-12 && budget <= 1e-10 && total_drift <= 1e-10;
  std::cout << "V01 uniform_drift=" << drift << " periodic_budget=" << budget
            << " total_drift=" << total_drift << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V01 uniform state");
}

struct SmoothResult {
  bool ok = false;
  Real error = 0, budget = 0;
  int steps = 0;
  std::vector<Conserved> cells;
};

SmoothResult smooth(int n, Real final_time) {
  const GammaLaw eos{5.0 / 3.0};
  Solver solver(n, 0, 1, eos, Boundary::periodic);
  const Real sinc = std::sin(std::numbers::pi_v<Real> / n) /
                    (std::numbers::pi_v<Real> / n);
  const auto initial = lich::cases1d::entropy_wave(n);
  if (solver.load(initial).status != lich::solver1d::Status::ok) return {};
  auto result = evolve(solver, final_time);
  if (!result.ok) return {};
  SmoothResult smooth_result{true, 0, result.max_budget, result.steps, result.cells};
  for (int i = 0; i < n; ++i) {
    const auto p = lich::srhd::recover(result.cells[i], eos);
    if (p.status != Status::ok) return {};
    const Real exact = 1 + 0.1 * sinc * std::sin(2 * std::numbers::pi_v<Real> *
                                                (solver.center(i) - 0.3 * final_time));
    smooth_result.error += std::abs(p.value.rho - exact) / n;
  }
  return smooth_result;
}

bool convergence_test() {
  std::vector<Real> errors;
  bool ok = true;
  for (int n : {64, 128, 256, 512}) {
    const auto result = smooth(n, 1.0);
    ok &= result.ok;
    if (!result.ok) return false;
    errors.push_back(result.error);
    std::cout << "V02 n=" << n << " l1_rho=" << result.error
              << " steps=" << result.steps << " budget=" << result.budget << '\n';
  }
  const Real order_128 = std::log2(errors[1] / errors[2]);
  const Real order_256 = std::log2(errors[2] / errors[3]);
  ok &= errors[0] > errors[1] && errors[1] > errors[2] && errors[2] > errors[3];
  ok &= order_128 >= 0.75 && order_128 <= 1.25 &&
        order_256 >= 0.75 && order_256 <= 1.25;
  std::cout << "V02 order_128_256=" << order_128 << " order_256_512=" << order_256
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V02 smooth first-order convergence");
}

struct BlastResult {
  bool ok = false;
  Real budget = 0, shock_position = 0, peak_velocity = 0, peak_density = 0;
  int steps = 0;
  std::vector<Conserved> cells;
};

BlastResult blast(int problem, int n) {
  const GammaLaw eos{5.0 / 3.0};
  Solver solver(n, 0, 1, eos, Boundary::outflow);
  const auto initial = lich::cases1d::blast(problem, n);
  if (solver.load(initial).status != lich::solver1d::Status::ok) return {};
  auto result = evolve(solver, 0.4);
  if (!result.ok) return {};
  BlastResult blast_result{true, result.max_budget, 0, 0, 0, result.steps, result.cells};
  Real most_negative_gradient = 0;
  Real previous_p = 0;
  for (int i = 0; i < n; ++i) {
    const auto p = lich::srhd::recover(result.cells[i], eos);
    if (p.status != Status::ok) return {};
    if (i > 0 && solver.center(i) > 0.65) {
      const Real gradient = p.value.p - previous_p;
      if (gradient < most_negative_gradient) {
        most_negative_gradient = gradient;
        blast_result.shock_position = solver.center(i);
      }
    }
    previous_p = p.value.p;
    if (solver.center(i) > 0.6) {
      blast_result.peak_velocity = std::max(blast_result.peak_velocity, p.value.vx);
      blast_result.peak_density = std::max(blast_result.peak_density, p.value.rho);
    }
  }
  return blast_result;
}

bool blast_tests() {
  bool ok = true;
  for (int problem : {1, 2}) for (int n : {200, 400, 800}) {
    const auto result = blast(problem, n);
    if (!result.ok) return false;
    const Real expected_x = problem == 1 ? 0.832 : 0.8944;
    const Real expected_v = problem == 1 ? 0.72 : 0.960;
    const Real position_error = std::abs(result.shock_position - expected_x);
    const Real velocity_error = std::abs(result.peak_velocity - expected_v);
    const bool passed = result.budget <= 1e-10 &&
        (n != 800 || (position_error <= 0.04 && velocity_error <= 0.12));
    ok &= passed;
    std::cout << "V03 problem=" << problem << " n=" << n
              << " shock_x=" << result.shock_position << " shock_error=" << position_error
              << " peak_vx=" << result.peak_velocity << " velocity_error=" << velocity_error
              << " peak_rho=" << result.peak_density << " steps=" << result.steps
              << " outflow_budget=" << result.budget
              << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  }
  return check(ok, "V03 blast features and V04 outflow budget");
}

bool dump(const char* name, const std::vector<Conserved>& cells, GammaLaw eos) {
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto u = cells[i];
    const auto p = lich::srhd::recover(u, eos);
    if (p.status != Status::ok) return false;
    std::cout << "cell " << name << ' ' << cells.size() << ' ' << i << ' '
              << u.D << ' ' << u.Sx << ' ' << u.Sy << ' ' << u.Sz << ' ' << u.tau << ' '
              << p.value.rho << ' ' << p.value.vx << ' ' << p.value.vy << ' '
              << p.value.vz << ' ' << p.value.p << '\n';
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const bool dump_mode = argc == 2 && std::string(argv[1]) == "--dump";
  const bool unit_mode = argc == 2 && std::string(argv[1]) == "--unit";
  if (argc != 1 && !dump_mode && !unit_mode) return 2;
  Kokkos::initialize(argc, argv);
  int exit_code = 0;
  {
    std::cout << std::setprecision(17);
    if (dump_mode) {
      const auto smooth_result = smooth(128, 1.0);
      const auto blast1 = blast(1, 400);
      const auto blast2 = blast(2, 400);
      if (!(smooth_result.ok && blast1.ok && blast2.ok)) exit_code = 1;
      else {
        const bool a = dump("smooth", smooth_result.cells, {5.0 / 3.0});
        const bool b = dump("blast1", blast1.cells, {5.0 / 3.0});
        const bool c = dump("blast2", blast2.cells, {5.0 / 3.0});
        if (!(a && b && c)) exit_code = 1;
      }
    } else if (unit_mode) {
      exit_code = tiny_grid_tests() && uniform_test() ? 0 : 1;
    } else {
      const bool a = tiny_grid_tests();
      const bool b = uniform_test();
      const bool c = convergence_test();
      const bool d = blast_tests();
      exit_code = a && b && c && d ? 0 : 1;
    }
  }
  Kokkos::finalize();
  return exit_code;
}
