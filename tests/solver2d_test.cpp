#include <lich/cases1d.hpp>
#include <lich/solver2d.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {
using lich::Real;
using lich::srhd::Conserved;
using lich::srhd::GammaLaw;
using lich::srhd::Primitive;
using lich::solver2d::Boundary;
using lich::solver2d::Solver;

bool check(bool ok, const char* label) {
  if (!ok) std::cerr << "FAIL " << label << '\n';
  return ok;
}

Real scaled(Real a, Real b) {
  return std::abs(a - b) / std::max({Real(1), std::abs(a), std::abs(b)});
}

Real state_error(Conserved a, Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz),
                   scaled(a.tau, b.tau)});
}

bool identical(const std::vector<Conserved>& a, const std::vector<Conserved>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(a[i].D == b[i].D && a[i].Sx == b[i].Sx &&
          a[i].Sy == b[i].Sy && a[i].Sz == b[i].Sz &&
          a[i].tau == b[i].tau)) return false;
  return true;
}

Real budget_error(Conserved before, Conserved after, Conserved boundary) {
  const auto part = [](Real a, Real b, Real c) {
    return std::abs((b - a) - c) / std::max(Real(1), std::abs(a));
  };
  return std::max({part(before.D, after.D, boundary.D),
                   part(before.Sx, after.Sx, boundary.Sx),
                   part(before.Sy, after.Sy, boundary.Sy),
                   part(before.Sz, after.Sz, boundary.Sz),
                   part(before.tau, after.tau, boundary.tau)});
}

struct Run {
  bool ok = false;
  int steps = 0;
  Real max_budget = 0;
  std::vector<Conserved> cells;
};

Run evolve(Solver& solver, Real final_time,
           Real cap = std::numeric_limits<Real>::infinity()) {
  Run run{};
  lich::solver2d::Progress progress{};
  while (progress.time < final_time) {
    if (progress.accepted_steps >= 20000) return run;
    const auto step = solver.advance(std::min(cap, final_time - progress.time));
    if (step.failure.status != lich::solver2d::Status::ok) {
      std::cerr << "FAIL stage=" << step.failure.stage << " axis="
                << step.failure.axis << " i=" << step.failure.i << " j="
                << step.failure.j << " physics="
                << static_cast<int>(step.failure.physics) << '\n';
      return run;
    }
    if (!progress.accept(step, final_time)) return run;
    run.max_budget = std::max(run.max_budget,
        budget_error(step.before, step.after, step.boundary_change));
  }
  run.steps = progress.accepted_steps;
  run.cells = solver.cells();
  run.ok = run.max_budget <= 1e-10;
  return run;
}

std::vector<Primitive> oblique_initial(int n) {
  const Real pi = std::numbers::pi_v<Real>;
  const Real sinc = std::sin(pi / n) / (pi / n);
  std::vector<Primitive> states(n * n);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const Real x = (i + 0.5) / n, y = (j + 0.5) / n;
    states[j * n + i] = {1 + 0.1 * sinc * sinc *
        std::sin(2 * pi * (x + y)), 0.2, 0.15, 0.05, 1};
  }
  return states;
}

bool units() {
  bool ok = true;
  const GammaLaw eos{5.0 / 3.0};
  const Primitive p{1.2, 0.2, -0.15, 0.07, 0.8};
  for (int axis : {0, 1}) {
    const auto f = lich::solver2d::hlle(p, p, eos, axis);
    const auto expected = lich::srhd::physical_flux(p, eos, axis);
    ok &= check(f.status == lich::srhd::Status::ok &&
                    expected.status == lich::srhd::Status::ok &&
                    state_error(f.value, expected.value) <= 1e-12,
                "U06 equal-state directional flux");
  }
  const Primitive q{0.7, -0.1, 0.12, -0.03, 0.4};
  Primitive py = p, qy = q;
  std::swap(py.vx, py.vy);
  std::swap(qy.vx, qy.vy);
  const auto fx = lich::solver2d::hlle(p, q, eos, 0);
  const auto fy = lich::solver2d::hlle(py, qy, eos, 1);
  Conserved rotated = fy.value;
  std::swap(rotated.Sx, rotated.Sy);
  const auto sx = lich::srhd::characteristic_speeds(p, eos, 0);
  const auto sy = lich::srhd::characteristic_speeds(py, eos, 1);
  ok &= check(fx.status == lich::srhd::Status::ok &&
                  fy.status == lich::srhd::Status::ok &&
                  sx.status == lich::srhd::Status::ok &&
                  sy.status == lich::srhd::Status::ok &&
                  state_error(fx.value, rotated) <= 1e-12 &&
                  scaled(sx.value.minus, sy.value.minus) <= 1e-12 &&
                  scaled(sx.value.plus, sy.value.plus) <= 1e-12,
              "U06 rotated HLLE and wave speeds");
  for (auto [nx, ny] : {std::pair{2, 3}, std::pair{3, 2}, std::pair{7, 5}})
    for (Boundary bx : {Boundary::periodic, Boundary::outflow})
      for (Boundary by : {Boundary::periodic, Boundary::outflow}) {
        Solver solver(nx, ny, 0, 1, 0, 1, eos, bx, by);
        std::vector<Primitive> initial(nx * ny, {1, 0.1, 0.05, 0.02, 1});
        initial[(ny - 1) * nx + nx - 1].rho = 1.1;
        if (solver.load(initial).status != lich::solver2d::Status::ok) return false;
        const auto step = solver.advance(0.001);
        ok &= check(step.failure.status == lich::solver2d::Status::ok &&
                        budget_error(step.before, step.after,
                                     step.boundary_change) <= 1e-10,
                    "U06 tiny grid boundaries and budget");
      }
  const Primitive left{1, 0.05, 0.9, 0, 1};
  const Primitive center{1, 0.7, 0.7, 0, 1};
  const Primitive right{1, 0.95, 0.05, 0, 1};
  Solver invalid(3, 2, 0, 1, 0, 1, eos, Boundary::outflow, Boundary::periodic);
  if (invalid.load({left, center, right, left, center, right}).status !=
      lich::solver2d::Status::ok) return false;
  const auto saved = invalid.cells();
  const auto rejected = invalid.advance(0.001);
  ok &= check(rejected.failure.status == lich::solver2d::Status::physics_failure &&
                  rejected.failure.stage == 0 && rejected.failure.axis == 0 &&
                  rejected.failure.physics == lich::srhd::Status::invalid_primitive &&
                  identical(saved, invalid.cells()),
              "U06 inadmissible face transaction");
  std::cout << "M5 2D U06 result=" << (ok ? "PASS" : "FAIL") << '\n';
  return ok;
}

bool rollback(int stage) {
  const GammaLaw eos{5.0 / 3.0};
  const auto initial = oblique_initial(5);
  Solver solver(5, 5, 0, 1, 0, 1, eos, Boundary::periodic, Boundary::periodic);
  Solver control(5, 5, 0, 1, 0, 1, eos, Boundary::periodic, Boundary::periodic);
  if (solver.load(initial).status != lich::solver2d::Status::ok ||
      control.load(initial).status != lich::solver2d::Status::ok) return false;
  lich::solver2d::Progress progress{};
  constexpr Real final_time = 0.2;
  const auto warm = solver.advance(final_time);
  if (!progress.accept(warm, final_time)) return false;
  const auto accepted = solver.cells();
  const Real previous_time = progress.time;
  const int previous_steps = progress.accepted_steps;
  const Real remaining = final_time - progress.time;
  solver.set_test_fault_stage(stage);
  const auto rejected = solver.advance(remaining);
  const bool recorded = progress.accept(rejected, final_time);
  const bool state_unchanged = identical(accepted, solver.cells());
  const bool clock_unchanged = progress.time == previous_time &&
      progress.accepted_steps == previous_steps;
  solver.set_test_fault_stage(0);
  const auto resumed = solver.advance(remaining);
  const bool accepted_resume = progress.accept(resumed, final_time);
  const auto control_first = control.advance(final_time);
  const auto control_second = control.advance(remaining);
  const bool same_control = control_first.failure.status ==
          lich::solver2d::Status::ok &&
      control_second.failure.status == lich::solver2d::Status::ok &&
      identical(solver.cells(), control.cells());
  const bool ok = rejected.failure.status == lich::solver2d::Status::physics_failure &&
      rejected.failure.physics == lich::srhd::Status::invalid_conserved &&
      rejected.failure.stage == stage && rejected.failure.i == 0 &&
      rejected.failure.j == 0 && !recorded && state_unchanged && clock_unchanged &&
      accepted_resume && same_control && progress.accepted_steps == 2;
  std::cout << "M5 2D U06 rejected_stage=" << stage
            << " cell_unchanged=" << (state_unchanged ? "PASS" : "FAIL")
            << " clock_unchanged=" << (clock_unchanged ? "PASS" : "FAIL")
            << " continuation=" << (same_control ? "PASS" : "FAIL")
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "U06 stage rejection rollback");
}

bool uniform() {
  const GammaLaw eos{5.0 / 3.0};
  const Primitive p{1, 0.2, 0.1, -0.05, 1};
  Solver solver(13, 11, 0, 1, 0, 1, eos, Boundary::periodic, Boundary::periodic);
  if (solver.load(std::vector<Primitive>(13 * 11, p)).status !=
      lich::solver2d::Status::ok) return false;
  const Conserved expected = lich::srhd::to_conserved(p, eos).value;
  Real budget = 0;
  for (int k = 0; k < 100; ++k) {
    const auto step = solver.advance(0.001);
    if (step.failure.status != lich::solver2d::Status::ok) return false;
    budget = std::max(budget, budget_error(step.before, step.after,
                                           step.boundary_change));
  }
  Real drift = 0;
  for (const auto& u : solver.cells()) drift = std::max(drift, state_error(u, expected));
  const bool ok = drift <= 1e-12 && budget <= 1e-10;
  std::cout << "M5 2D V01 uniform_drift=" << drift << " budget=" << budget
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V01 uniform and V04 conservation");
}

bool reduction(bool along_y, bool shock) {
  const int n = shock ? 200 : 64;
  const int nx = along_y ? (shock ? 3 : 5) : n;
  const int ny = along_y ? n : (shock ? 3 : 5);
  const GammaLaw eos{5.0 / 3.0};
  auto line = shock ? lich::cases1d::blast(1, n) : lich::cases1d::entropy_wave(n);
  if (!shock) for (auto& p : line) p.vz = 0.05;
  std::vector<Primitive> initial(nx * ny);
  for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
    Primitive p = line[along_y ? j : i];
    if (along_y) std::swap(p.vx, p.vy);
    initial[j * nx + i] = p;
  }
  const auto physical = shock ? Boundary::outflow : Boundary::periodic;
  Solver solver(nx, ny, 0, 1, 0, 1, eos,
                along_y ? Boundary::periodic : physical,
                along_y ? physical : Boundary::periodic);
  lich::solver1d::Solver reference(n, 0, 1, eos,
      shock ? lich::solver1d::Boundary::outflow
            : lich::solver1d::Boundary::periodic,
      0.4, lich::solver1d::Method::plm_ssprk2);
  if (solver.load(initial).status != lich::solver2d::Status::ok ||
      reference.load(line).status != lich::solver1d::Status::ok) return false;
  const int steps = shock ? 20 : 50;
  Real budget = 0;
  for (int k = 0; k < steps; ++k) {
    const auto a = solver.advance(0.001);
    const auto b = reference.advance(0.001);
    if (a.failure.status != lich::solver2d::Status::ok ||
        b.failure.status != lich::solver1d::Status::ok ||
        a.dt != 0.001 || b.dt != 0.001) return false;
    budget = std::max(budget, budget_error(a.before, a.after, a.boundary_change));
  }
  const auto cells = solver.cells(), expected = reference.cells();
  Real error = 0, transverse = 0, primitive_error = 0;
  for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
    Conserved u = cells[j * nx + i];
    if (along_y) std::swap(u.Sx, u.Sy);
    error = std::max(error, state_error(u, expected[along_y ? j : i]));
    const auto p = lich::srhd::recover(u, eos);
    const auto q = lich::srhd::recover(expected[along_y ? j : i], eos);
    if (p.status != lich::srhd::Status::ok || q.status != lich::srhd::Status::ok)
      return false;
    primitive_error = std::max({primitive_error, scaled(p.value.rho, q.value.rho),
        scaled(p.value.vx, q.value.vx), scaled(p.value.vy, q.value.vy),
        scaled(p.value.vz, q.value.vz), scaled(p.value.p, q.value.p)});
    if (along_y && i > 0)
      transverse = std::max(transverse,
          state_error(cells[j * nx + i], cells[j * nx]));
    if (!along_y && j > 0)
      transverse = std::max(transverse,
          state_error(cells[j * nx + i], cells[i]));
  }
  const Real limit = shock ? 1e-8 : 1e-10;
  const bool ok = error <= limit && primitive_error <= limit &&
                  transverse <= 1e-12 && budget <= 1e-10;
  std::cout << "M5 2D V06 axis=" << (along_y ? "y" : "x")
            << " case=" << (shock ? "blast1" : "smooth")
            << " conserved_error=" << error << " primitive_error="
            << primitive_error << " transverse_error=" << transverse
            << " budget=" << budget << " result=" << (ok ? "PASS" : "FAIL")
            << '\n';
  return check(ok, "V06 1D reduction");
}

bool oblique() {
  bool ok = true;
  Real previous = std::numeric_limits<Real>::infinity();
  Real error64 = 0, error128 = 0;
  const Real pi = std::numbers::pi_v<Real>;
  for (int n : {32, 64, 128}) {
    Solver solver(n, n, 0, 1, 0, 1, {5.0 / 3.0},
                  Boundary::periodic, Boundary::periodic);
    if (solver.load(oblique_initial(n)).status != lich::solver2d::Status::ok)
      return false;
    const Conserved initial_total = solver.totals();
    const auto run = evolve(solver, 0.5);
    if (!run.ok) return false;
    const Real total_drift = budget_error(initial_total, solver.totals(), {});
    ok &= total_drift <= 1e-10;
    const Real sinc = std::sin(pi / n) / (pi / n);
    Real error = 0;
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const auto p = lich::srhd::recover(run.cells[j * n + i], {5.0 / 3.0});
      if (p.status != lich::srhd::Status::ok) return false;
      const Real x = (i + 0.5) / n, y = (j + 0.5) / n;
      const Real exact = 1 + 0.1 * sinc * sinc *
          std::sin(2 * pi * (x + y - 0.35 * 0.5));
      error += std::abs(p.value.rho - exact) / (n * n);
    }
    ok &= error < previous;
    previous = error;
    if (n == 64) error64 = error;
    if (n == 128) error128 = error;
    std::cout << "M5 2D V02 n=" << n << " l1_rho=" << error
              << " steps=" << run.steps << " budget=" << run.max_budget
              << " total_drift=" << total_drift << '\n';
  }
  const Real order = std::log2(error64 / error128);
  ok &= order >= 1.6 && order <= 2.3;
  std::cout << "M5 2D V02 order_64_128=" << order
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V02 oblique convergence");
}

std::vector<Primitive> circular_initial(int n) {
  std::vector<Primitive> states(n * n);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const Real x = -0.5 + (i + 0.5) / n;
    const Real y = -0.5 + (j + 0.5) / n;
    states[j * n + i] = {1, 0, 0, 0, x * x + y * y < 0.04 ? 10 : 0.1};
  }
  return states;
}

std::vector<Primitive> quadrant_initial(int n) {
  std::vector<Primitive> states(n * n);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    if (j >= n / 2 && i >= n / 2) states[j * n + i] = {0.1, 0, 0, 0, 0.01};
    else if (j >= n / 2) states[j * n + i] = {0.1, 0.99, 0, 0, 1};
    else if (i < n / 2) states[j * n + i] = {0.5, 0, 0, 0, 1};
    else states[j * n + i] = {0.1, 0, 0.99, 0, 1};
  }
  return states;
}

bool symmetric_case(int n, bool quadrant) {
  Solver solver(n, n, quadrant ? -1 : -0.5, quadrant ? 1 : 0.5,
                quadrant ? -1 : -0.5, quadrant ? 1 : 0.5,
                {5.0 / 3.0}, Boundary::outflow, Boundary::outflow);
  const auto initial = quadrant ? quadrant_initial(n) : circular_initial(n);
  if (solver.load(initial).status != lich::solver2d::Status::ok) return false;
  const auto run = evolve(solver, quadrant ? 0.8 : 0.15);
  if (!run.ok) return false;
  Real symmetry = 0, peak = 0;
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const auto a = lich::srhd::recover(run.cells[j * n + i], {5.0 / 3.0});
    const auto b = lich::srhd::recover(run.cells[i * n + j], {5.0 / 3.0});
    if (a.status != lich::srhd::Status::ok || b.status != lich::srhd::Status::ok)
      return false;
    symmetry = std::max({symmetry, scaled(a.value.rho, b.value.rho),
        scaled(a.value.p, b.value.p), scaled(a.value.vx, b.value.vy),
        scaled(a.value.vy, b.value.vx)});
    if (!quadrant) {
      const auto c = lich::srhd::recover(run.cells[j * n + (n - 1 - i)],
                                         {5.0 / 3.0});
      if (c.status != lich::srhd::Status::ok) return false;
      symmetry = std::max({symmetry, scaled(a.value.rho, c.value.rho),
                                    scaled(a.value.p, c.value.p)});
    }
    peak = std::max(peak, a.value.rho);
  }
  const bool ok = symmetry <= 1e-10 && run.max_budget <= 1e-10;
  std::cout << "M5 2D " << (quadrant ? "R6_quadrant" : "circular")
            << " n=" << n << " symmetry=" << symmetry << " peak_rho="
            << peak << " steps=" << run.steps << " budget=" << run.max_budget
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V03/V06 multidimensional shock symmetry");
}

// Machine-readable full-field evidence for independent CPU/CUDA comparisons
// and optional scientific plots. A failed step never produces a partial field.
bool dump_case(const std::string& name) {
  const bool smooth = name == "smooth";
  const bool circular = name == "circular" || name == "circular-128";
  const bool quadrant = name == "quadrant" || name == "quadrant-200";
  if (!smooth && !circular && !quadrant) return false;
  const int n = name == "quadrant-200" ? 200 :
      name == "circular-128" ? 128 : quadrant ? 100 : 64;
  const char* case_name = smooth ? "smooth" : circular ? "circular" : "quadrant";
  const Real lower = quadrant ? -1 : circular ? -0.5 : 0;
  const Real upper = quadrant ? 1 : circular ? 0.5 : 1;
  const Real end = quadrant ? 0.8 : circular ? 0.15 : 0.5;
  const Boundary boundary = smooth ? Boundary::periodic : Boundary::outflow;
  const GammaLaw eos{5.0 / 3.0};
  Solver solver(n, n, lower, upper, lower, upper, eos, boundary, boundary);
  const auto initial = smooth ? oblique_initial(n) :
      circular ? circular_initial(n) : quadrant_initial(n);
  if (solver.load(initial).status != lich::solver2d::Status::ok) return false;
  const auto run = evolve(solver, end);
  if (!run.ok) return false;
  std::cout << "# case=" << case_name << " n=" << n << " time=" << end
            << " gamma=" << eos.gamma << " steps=" << run.steps
            << " max_budget=" << run.max_budget << '\n';
  std::cout << "case,n,i,j,x,y,D,Sx,Sy,Sz,tau,rho,vx,vy,vz,p\n";
  const Real dx = (upper - lower) / n;
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const Conserved u = run.cells[j * n + i];
    const auto p = lich::srhd::recover(u, eos);
    if (p.status != lich::srhd::Status::ok) return false;
    std::cout << case_name << ',' << n << ',' << i << ',' << j << ','
              << lower + (i + 0.5) * dx << ',' << lower + (j + 0.5) * dx
              << ',' << u.D << ',' << u.Sx << ',' << u.Sy << ',' << u.Sz
              << ',' << u.tau << ',' << p.value.rho << ',' << p.value.vx
              << ',' << p.value.vy << ',' << p.value.vz << ',' << p.value.p
              << '\n';
  }
  return true;
}
}  // namespace

int main(int argc, char* argv[]) {
  const std::string mode = argc == 2 ? argv[1] : "--unit";
  if (argc > 2 || (mode != "--unit" && mode != "--science" &&
                   mode != "--quadrant" && mode != "--dump-smooth" &&
                   mode != "--dump-circular" && mode != "--dump-circular-128" &&
                   mode != "--dump-quadrant" && mode != "--dump-quadrant-200")) return 2;
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    std::cout << std::setprecision(17);
    if (mode.rfind("--dump-", 0) == 0) {
      result = dump_case(mode.substr(7)) ? 0 : 1;
    } else if (mode == "--quadrant") {
      const bool q100 = symmetric_case(100, true);
      const bool q200 = symmetric_case(200, true);
      result = q100 && q200 ? 0 : 1;
    } else {
      const bool a = units();
      const bool b = rollback(1);
      const bool c = rollback(2);
      const bool d = uniform();
      const bool e = reduction(false, false);
      const bool f = reduction(true, false);
      const bool g = reduction(false, true);
      const bool h = reduction(true, true);
      bool science = true;
      if (mode == "--science")
        science = oblique() && symmetric_case(64, false) &&
                  symmetric_case(128, false);
      result = a && b && c && d && e && f && g && h && science ? 0 : 1;
    }
  }
  Kokkos::finalize();
  return result;
}
