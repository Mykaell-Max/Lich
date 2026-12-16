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
using lich::solver1d::Method;
using lich::solver1d::Solver;
using lich::solver1d::Totals;
using lich::srhd::Conserved;
using lich::srhd::GammaLaw;
using lich::srhd::Primitive;

bool check(bool passed, const char* label) {
  if (!passed) std::cerr << "FAIL " << label << '\n';
  return passed;
}

Real scaled(Real a, Real b) {
  return std::abs(a - b) / std::max({1.0, std::abs(a), std::abs(b)});
}

Real conserved_difference(Conserved a, Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz), scaled(a.tau, b.tau)});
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

struct Run {
  bool passed = false;
  int steps = 0;
  Real budget = 0;
  std::vector<Conserved> cells;
};

Run evolve(Solver& solver, Real final_time) {
  Run result{};
  Real time = 0;
  while (time < final_time) {
    if (result.steps >= 10000) return result;
    const Real remaining = final_time - time;
    const auto step = solver.advance(remaining);
    if (step.failure.status != lich::solver1d::Status::ok) {
      std::cerr << "FAIL step=" << result.steps << " stage=" << step.failure.stage
                << " index=" << step.failure.index << " status="
                << static_cast<int>(step.failure.status) << " physics="
                << static_cast<int>(step.failure.physics) << '\n';
      return result;
    }
    result.budget = std::max(result.budget,
                             budget_error(step.before, step.after, step.boundary_change));
    const Real next_time = time + step.dt;
    if (!(next_time > time)) return result;
    time = step.dt == remaining ? final_time : next_time;
    ++result.steps;
  }
  result.passed = result.budget <= 1e-10;
  if (!result.passed) std::cerr << "FAIL budget=" << result.budget << '\n';
  result.cells = solver.cells();
  return result;
}

bool unit_tests() {
  bool passed = true;
  using lich::solver1d::minmod;
  using lich::solver1d::limited_slope;
  using lich::solver1d::reconstructed;
  passed &= check(minmod(2, 1) == 1 && minmod(-2, -1) == -1 &&
                  minmod(1, -1) == 0 && minmod(0, 2) == 0,
                  "U05 minmod scalar references");
  const Primitive a{1, 0, 0, 0, 1}, b{2, 0.1, 0, 0, 2}, c{3, 0.2, 0, 0, 3};
  const auto constant = limited_slope(b, b, b);
  passed &= check(constant.rho == 0 && constant.vx == 0 &&
                  constant.vy == 0 && constant.vz == 0 && constant.p == 0,
                  "U05 constant state slopes vanish");
  const auto slope = limited_slope(a, b, c);
  const auto left_face = reconstructed(b, slope, -0.5);
  const auto right_face = reconstructed(b, slope, 0.5);
  passed &= check(scaled(left_face.rho, 1.5) <= 1e-12 &&
                  scaled(right_face.rho, 2.5) <= 1e-12 &&
                  scaled(left_face.p, 1.5) <= 1e-12 &&
                  scaled(right_face.p, 2.5) <= 1e-12 &&
                  scaled(right_face.vx, 0.15) <= 1e-12,
                  "U05 exact linear face reconstruction");
  const auto extremum = limited_slope(a, c, b);
  passed &= check(extremum.rho == 0 && extremum.p == 0,
                  "U05 extremum slope vanishes");

  const Conserved initial{1, 0, 0, 0, 0};
  const Real dt = 0.1;
  const Conserved euler_second{(1 - dt) * (1 - dt), 0, 0, 0, 0};
  const auto combined = lich::solver1d::ssprk2_average(initial, euler_second);
  passed &= check(scaled(combined.D, 1 - dt + dt * dt / 2) <= 1e-12,
                  "U05 independent linear ODE SSPRK2 reference");

  const GammaLaw eos{5.0 / 3.0};
  const Primitive high_left{1, 0.05, 0.9, 0, 1};
  const Primitive high_center{1, 0.7, 0.7, 0, 1};
  const Primitive high_right{1, 0.95, 0.05, 0, 1};
  const auto high_slope = limited_slope(high_left, high_center, high_right);
  const auto high_face = reconstructed(high_center, high_slope, 0.5);
  passed &= check(lich::srhd::validate(high_left, eos) == lich::srhd::Status::ok &&
                  lich::srhd::validate(high_center, eos) == lich::srhd::Status::ok &&
                  lich::srhd::validate(high_right, eos) == lich::srhd::Status::ok &&
                  lich::srhd::validate(high_face, eos) ==
                      lich::srhd::Status::invalid_primitive,
                  "U05 coupled velocity admissibility");
  Solver rejected(3, 0, 1, eos, Boundary::outflow, 0.4, Method::plm_ssprk2);
  passed &= check(rejected.load({high_left, high_center, high_right}).status ==
                      lich::solver1d::Status::ok, "U05 high velocity load");
  const auto saved = rejected.cells();
  const auto attempted = rejected.advance(0.01);
  Real drift = 0;
  const auto retained = rejected.cells();
  for (int i = 0; i < 3; ++i)
    drift = std::max(drift, conserved_difference(saved[i], retained[i]));
  passed &= check(attempted.failure.status == lich::solver1d::Status::physics_failure &&
                  attempted.failure.physics == lich::srhd::Status::invalid_primitive &&
                  attempted.failure.stage == 0 && drift == 0,
                  "U05 invalid face stops without cell change");

  for (int n : {2, 3, 7}) for (Boundary boundary : {Boundary::periodic, Boundary::outflow}) {
    std::vector<Primitive> initial_states(n, {1, 0, 0, 0, 1});
    initial_states[n - 1].rho = 2;
    Solver small(n, 0, 1, eos, boundary, 0.4, Method::plm_ssprk2);
    if (small.load(initial_states).status != lich::solver1d::Status::ok) return false;
    const auto step = small.advance(0.01);
    passed &= check(step.failure.status == lich::solver1d::Status::ok &&
                    budget_error(step.before, step.after, step.boundary_change) <= 1e-10,
                    "U05 tiny grid stage boundaries and budget");
    if (step.failure.status != lich::solver1d::Status::ok) return false;
  }
  std::cout << "M4 U05 result=" << (passed ? "PASS" : "FAIL") << '\n';
  return passed;
}

bool same_cells(const std::vector<Conserved>& left,
                const std::vector<Conserved>& right) {
  if (left.size() != right.size()) return false;
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (!(left[i].D == right[i].D && left[i].Sx == right[i].Sx &&
          left[i].Sy == right[i].Sy && left[i].Sz == right[i].Sz &&
          left[i].tau == right[i].tau)) return false;
  }
  return true;
}

bool rejected_stage_test(int stage) {
  const GammaLaw eos{5.0 / 3.0};
  const auto initial = lich::cases1d::entropy_wave(7);
  constexpr Real final_time = 0.4;
  Solver solver(7, 0, 1, eos, Boundary::periodic, 0.4, Method::plm_ssprk2);
  Solver control(7, 0, 1, eos, Boundary::periodic, 0.4, Method::plm_ssprk2);
  if (solver.load(initial).status != lich::solver1d::Status::ok ||
      control.load(initial).status != lich::solver1d::Status::ok) return false;
  lich::solver1d::Progress progress{};
  const auto warm = solver.advance(final_time);
  if (!progress.accept(warm, final_time)) return false;
  const auto saved = solver.cells();
  const Real accepted_time = progress.time;
  const int accepted_steps = progress.accepted_steps;
  const Real remaining = final_time - progress.time;

  solver.set_test_fault_stage(stage);
  const auto rejected = solver.advance(remaining);
  const bool recorded = progress.accept(rejected, final_time);
  const bool retained = same_cells(saved, solver.cells());
  const bool clock_unchanged = progress.time == accepted_time &&
      progress.accepted_steps == accepted_steps;
  solver.set_test_fault_stage(0);
  const auto resumed = solver.advance(remaining);
  const bool resumed_accepted = progress.accept(resumed, final_time);

  const auto reference_warm = control.advance(final_time);
  const auto reference_next = control.advance(remaining);
  const bool same_as_control = reference_warm.failure.status ==
          lich::solver1d::Status::ok &&
      reference_next.failure.status == lich::solver1d::Status::ok &&
      same_cells(solver.cells(), control.cells());
  const bool passed = warm.failure.status == lich::solver1d::Status::ok &&
      rejected.failure.status == lich::solver1d::Status::physics_failure &&
      rejected.failure.physics == lich::srhd::Status::invalid_conserved &&
      rejected.failure.stage == stage && rejected.failure.index == 0 &&
      !recorded && retained && clock_unchanged &&
      accepted_time > 0 && accepted_steps == 1 &&
      progress.accepted_steps == accepted_steps + 1 &&
      progress.time > accepted_time && resumed_accepted && same_as_control;
  std::cout << "M4 U05 rejected_stage=" << stage
            << " physics=" << static_cast<int>(rejected.failure.physics)
            << " cell_unchanged=" << (retained ? "PASS" : "FAIL")
            << " clock_unchanged=" << (clock_unchanged ? "PASS" : "FAIL")
            << " resumed_matches_control=" << (same_as_control ? "PASS" : "FAIL")
            << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  return check(passed, "M4 U05 intermediate/final rejection rollback");
}

bool uniform_test() {
  const GammaLaw eos{5.0 / 3.0};
  const Primitive uniform{1, 0.3, 0.1, -0.05, 1};
  Solver solver(37, 0, 1, eos, Boundary::periodic, 0.4, Method::plm_ssprk2);
  if (solver.load(std::vector<Primitive>(37, uniform)).status !=
      lich::solver1d::Status::ok) return false;
  const auto expected = lich::srhd::to_conserved(uniform, eos).value;
  Real max_budget = 0;
  for (int k = 0; k < 100; ++k) {
    const auto step = solver.advance(0.01);
    if (step.failure.status != lich::solver1d::Status::ok) return false;
    max_budget = std::max(max_budget,
                          budget_error(step.before, step.after, step.boundary_change));
  }
  Real drift = 0;
  for (auto value : solver.cells())
    drift = std::max(drift, conserved_difference(value, expected));
  const bool passed = drift <= 1e-12 && max_budget <= 1e-10;
  std::cout << "M4 V01 uniform_drift=" << drift << " max_budget=" << max_budget
            << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  return check(passed, "M4 V01 uniform and V04 periodic budget");
}

struct Smooth {
  bool passed = false;
  Real l1 = 0, budget = 0;
  int steps = 0;
  std::vector<Conserved> cells;
};

Smooth smooth(int n, Method method) {
  const GammaLaw eos{5.0 / 3.0};
  Solver solver(n, 0, 1, eos, Boundary::periodic, 0.4, method);
  if (solver.load(lich::cases1d::entropy_wave(n)).status !=
      lich::solver1d::Status::ok) return {};
  const auto evolved = evolve(solver, 1.0);
  if (!evolved.passed) return {};
  Smooth result{true, 0, evolved.budget, evolved.steps, evolved.cells};
  const Real sinc = std::sin(std::numbers::pi_v<Real> / n) /
                    (std::numbers::pi_v<Real> / n);
  for (int i = 0; i < n; ++i) {
    const auto recovered = lich::srhd::recover(evolved.cells[i], eos);
    if (recovered.status != lich::srhd::Status::ok) return {};
    const Real x = solver.center(i);
    const Real exact = 1 + 0.1 * sinc * std::sin(2 * std::numbers::pi_v<Real> *
                                                (x - 0.3));
    result.l1 += std::abs(recovered.value.rho - exact) / n;
  }
  return result;
}

bool smooth_test() {
  std::vector<Real> errors;
  bool passed = true;
  for (int n : {64, 128, 256, 512}) {
    const auto baseline = smooth(n, Method::first_order);
    const auto improved = smooth(n, Method::plm_ssprk2);
    if (!baseline.passed || !improved.passed) return false;
    errors.push_back(improved.l1);
    if (n == 512) passed &= improved.l1 <= 0.5 * baseline.l1;
    std::cout << "M4 V02 n=" << n << " first_l1=" << baseline.l1
              << " plm_l1=" << improved.l1 << " ratio=" << improved.l1 / baseline.l1
              << " steps=" << improved.steps << " budget=" << improved.budget << '\n';
  }
  const Real order1 = std::log2(errors[1] / errors[2]);
  const Real order2 = std::log2(errors[2] / errors[3]);
  passed &= errors[0] > errors[1] && errors[1] > errors[2] && errors[2] > errors[3];
  passed &= order1 >= 1.7 && order1 <= 2.3 && order2 >= 1.7 && order2 <= 2.3;
  std::cout << "M4 V02 order_128_256=" << order1 << " order_256_512=" << order2
            << " result=" << (passed ? "PASS" : "FAIL") << '\n';
  return check(passed, "M4 V02 second-order convergence and M3 comparison");
}

struct Blast {
  bool passed = false;
  Real peak_rho = 0, peak_vx = 0, shock_x = 0, budget = 0;
  int steps = 0;
  std::vector<Conserved> cells;
};

Blast blast(int problem, int n, Method method) {
  const GammaLaw eos{5.0 / 3.0};
  Solver solver(n, 0, 1, eos, Boundary::outflow, 0.4, method);
  if (solver.load(lich::cases1d::blast(problem, n)).status !=
      lich::solver1d::Status::ok) return {};
  const auto evolved = evolve(solver, 0.4);
  if (!evolved.passed) return {};
  Blast result{true, 0, 0, 0, evolved.budget, evolved.steps, evolved.cells};
  Real previous_p = 0, most_negative = 0;
  for (int i = 0; i < n; ++i) {
    const auto p = lich::srhd::recover(evolved.cells[i], eos);
    if (p.status != lich::srhd::Status::ok) return {};
    const Real x = solver.center(i);
    if (i > 0 && x > 0.65) {
      const Real gradient = p.value.p - previous_p;
      if (gradient < most_negative) {
        most_negative = gradient;
        result.shock_x = x;
      }
    }
    previous_p = p.value.p;
    if (x > 0.6) {
      result.peak_rho = std::max(result.peak_rho, p.value.rho);
      result.peak_vx = std::max(result.peak_vx, p.value.vx);
    }
  }
  return result;
}

bool blast_test() {
  bool passed = true;
  for (int problem : {1, 2}) for (int n : {200, 400, 800}) {
    const auto improved = blast(problem, n, Method::plm_ssprk2);
    if (!improved.passed) return false;
    if (problem == 2 && n == 800) {
      const auto baseline = blast(problem, n, Method::first_order);
      if (!baseline.passed) return false;
      passed &= improved.peak_rho > baseline.peak_rho &&
                improved.peak_rho >= 0.5 * 10.41558158273086;
      std::cout << "M4 V03 blast2_baseline_peak=" << baseline.peak_rho
                << " plm_peak=" << improved.peak_rho << '\n';
    }
    std::cout << "M4 V03 problem=" << problem << " n=" << n
              << " shock_x=" << improved.shock_x << " peak_rho=" << improved.peak_rho
              << " peak_vx=" << improved.peak_vx << " steps=" << improved.steps
              << " outflow_budget=" << improved.budget << '\n';
  }
  std::cout << "M4 V03 result=" << (passed ? "PASS" : "FAIL") << '\n';
  return check(passed, "M4 V03 blasts and V04 outflow budget");
}

bool dump(const char* name, const std::vector<Conserved>& cells) {
  const GammaLaw eos{5.0 / 3.0};
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto u = cells[i];
    const auto p = lich::srhd::recover(u, eos);
    if (p.status != lich::srhd::Status::ok) return false;
    std::cout << "cell " << name << ' ' << cells.size() << ' ' << i << ' '
              << u.D << ' ' << u.Sx << ' ' << u.Sy << ' ' << u.Sz << ' ' << u.tau << ' '
              << p.value.rho << ' ' << p.value.vx << ' ' << p.value.vy << ' '
              << p.value.vz << ' ' << p.value.p << '\n';
  }
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  const bool unit_mode = argc == 2 && std::string(argv[1]) == "--unit";
  const bool dump_mode = argc == 2 && std::string(argv[1]) == "--dump";
  if (argc != 1 && !unit_mode && !dump_mode) return 2;
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    std::cout << std::setprecision(17);
    if (dump_mode) {
      const auto s = smooth(128, Method::plm_ssprk2);
      const auto b1 = blast(1, 400, Method::plm_ssprk2);
      const auto b2 = blast(2, 400, Method::plm_ssprk2);
      if (!(s.passed && b1.passed && b2.passed)) result = 1;
      else if (!(dump("smooth", s.cells) && dump("blast1", b1.cells) &&
                 dump("blast2", b2.cells))) result = 1;
    } else if (unit_mode) {
      const bool a = unit_tests();
      const bool b = rejected_stage_test(1);
      const bool c = rejected_stage_test(2);
      const bool d = uniform_test();
      result = a && b && c && d ? 0 : 1;
    } else {
      const bool a = unit_tests();
      const bool b = rejected_stage_test(1);
      const bool c = rejected_stage_test(2);
      const bool d = uniform_test();
      const bool e = smooth_test();
      const bool f = blast_test();
      result = a && b && c && d && e && f ? 0 : 1;
    }
  }
  Kokkos::finalize();
  return result;
}
