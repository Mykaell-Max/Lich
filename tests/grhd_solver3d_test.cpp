// M7 Stage B, increment 1: Minkowski and constant lapse (B1, B2, B8, B9, B11).
// B1 compares with the unchanged SRHD 3D solver, B2 with the same GRHD solver
// at unit lapse. alpha0=2 at half the time follows R38 section 5.1.
#include <lich/cases1d.hpp>
#include <lich/grhd_solver3d.hpp>
#include <lich/solver3d.hpp>

#include "grhd_test_metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {
namespace flat = lich::solver3d;
namespace gr = lich::grhd_solver3d;
using lich::Real;
using lich::grhd::Densitized;
using lich::solver3d::Boundary;
using lich::solver3d::VelocityReconstruction;
using lich::srhd::GammaLaw;
using lich_test::ConstantLapse;
using FlatPrimitive = lich::srhd::Primitive;
using FlatConserved = lich::srhd::Conserved;
using Primitive = lich::grhd::Primitive;
using GrSolver = gr::Solver<ConstantLapse>;
using Vector5 = std::array<Real, 5>;

constexpr GammaLaw eos{5.0 / 3.0};
constexpr auto three_velocity = VelocityReconstruction::primitive_velocity;
constexpr auto four_velocity = VelocityReconstruction::spatial_four_velocity;

Vector5 values(const FlatPrimitive& p) { return {p.rho, p.vx, p.vy, p.vz, p.p}; }
Vector5 values(const Primitive& p) { return {p.rho, p.v[0], p.v[1], p.v[2], p.p}; }
Vector5 values(const FlatConserved& u) { return {u.D, u.Sx, u.Sy, u.Sz, u.tau}; }
Vector5 values(const Densitized& u) { return {u.D, u.S[0], u.S[1], u.S[2], u.tau}; }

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
Real budget(const gr::Step& s) {
  const Vector5 a = values(s.before), b = values(s.after),
                f = values(s.boundary_change), q = values(s.source_change);
  Real worst = 0;
  for (int c = 0; c < 5; ++c)
    worst = std::max(worst, std::abs((b[c] - a[c]) - (f[c] + q[c])) /
                                std::max(Real(1), std::abs(a[c])));
  return worst;
}

bool verdict(bool ok) {
  std::cout << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return ok;
}

void report(const gr::Failure& f) {
  std::cerr << "FAIL grhd status=" << static_cast<int>(f.status)
            << " physics=" << static_cast<int>(f.physics)
            << " pressure=" << static_cast<int>(f.pressure)
            << " stage=" << f.stage << " axis=" << f.axis << " i=" << f.i
            << " j=" << f.j << " k=" << f.k << '\n';
}

std::array<Boundary, 6> all(Boundary b) { return {b, b, b, b, b, b}; }

struct Case {
  const char* name;
  std::array<int, 3> n;
  std::array<Boundary, 6> boundary;
  VelocityReconstruction mode;
  Real final_time;
  std::vector<FlatPrimitive> initial;
};

Case uniform_case() {
  return {"uniform", {7, 5, 4}, all(Boundary::periodic), three_velocity, 0.1,
          std::vector<FlatPrimitive>(7 * 5 * 4, {1, 0.2, 0.1, -0.05, 1})};
}

// Initial data of the M5 oblique and R17 sphere tests.
Case oblique_case(int n) {
  const Real pi = std::numbers::pi_v<Real>;
  const Real sinc = std::sin(pi / n) / (pi / n);
  Case c{"oblique", {n, n, n}, all(Boundary::periodic), three_velocity, 0.2, {}};
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      c.initial.push_back({1 + 0.1 * sinc * sinc * sinc *
          std::sin(2 * pi * ((i + 0.5) / n + (j + 0.5) / n + (k + 0.5) / n)),
          0.2, 0.15, 0.1, 1});
  return c;
}

Case sphere_case(int n) {
  Case c{"sphere", {n, n, n},
         {Boundary::reflecting, Boundary::outflow, Boundary::reflecting,
          Boundary::outflow, Boundary::reflecting, Boundary::outflow},
         four_velocity, 0.4, {}};
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const Real x = (i + 0.5) / n, y = (j + 0.5) / n, z = (k + 0.5) / n;
      c.initial.push_back({1, 0, 0, 0, x * x + y * y + z * z < 0.25 ? 1000.0 : 1.0});
    }
  return c;
}

std::vector<Primitive> convert(const std::vector<FlatPrimitive>& input) {
  std::vector<Primitive> result;
  for (const auto& p : input) result.push_back({p.rho, {p.vx, p.vy, p.vz}, p.p});
  return result;
}

GrSolver make(const Case& c, Real alpha0) {
  return GrSolver(c.n, {0, 0, 0}, {1, 1, 1}, eos, c.boundary,
                  ConstantLapse{alpha0}, 0.4, c.mode);
}

bool flat_reduction(const Case& c) {
  flat::Solver reference(c.n[0], c.n[1], c.n[2], 0, 1, 0, 1, 0, 1, eos,
                         c.boundary, 0.4, c.mode);
  GrSolver solver = make(c, 1.0);
  if (reference.load(c.initial).status != flat::Status::ok ||
      solver.load(convert(c.initial)).status != gr::Status::ok) return false;
  flat::Progress a{};
  gr::Progress b{};
  const Densitized first = solver.totals();
  Real dt = 0, boundary = 0, defect = 0, source = 0;
  while ((a.time < c.final_time || b.time < c.final_time) &&
         a.accepted_steps < 20000) {
    const auto left = reference.advance(c.final_time - a.time);
    const auto right = solver.advance(c.final_time - b.time);
    if (!a.accept(left, c.final_time) || !b.accept(right, c.final_time)) {
      report(right.failure);
      std::cerr << "SRHD status=" << static_cast<int>(left.failure.status) << '\n';
      return false;
    }
    dt = std::max(dt, std::abs(left.dt - right.dt) / left.dt);  // relative
    boundary = std::max(boundary, error(left.boundary_change, right.boundary_change));
    defect = std::max(defect, budget(right));
    source = std::max(source, right.max_source);
  }
  std::vector<FlatPrimitive> recovered;
  for (const auto& u : reference.cells()) {
    const auto p = lich::srhd::recover(u, eos);
    if (p.status != lich::srhd::Status::ok) return false;
    recovered.push_back(p.value);
  }
  const Real conserved = error(reference.cells(), solver.cells());
  const Real primitive = error(recovered, solver.primitives());
  const Real mass = std::abs(solver.totals().D - first.D) / first.D;
  const bool periodic = c.boundary == all(Boundary::periodic);
  const bool ok = a.time == c.final_time && b.time == c.final_time &&
      a.accepted_steps == b.accepted_steps && conserved <= 1e-10 &&
      primitive <= 1e-10 && dt <= 1e-10 && boundary <= 1e-10 &&
      defect <= 1e-10 && source == 0 && (!periodic || mass <= 1e-12);
  std::cout << "M7B B1 case=" << c.name << " n=" << c.n[0] << " steps_srhd="
            << a.accepted_steps << " steps_grhd=" << b.accepted_steps
            << " conserved=" << conserved << " primitive=" << primitive
            << " dt_relative=" << dt << " boundary=" << boundary
            << " budget=" << defect << " max_source=" << source << " mass_drift=";
  if (periodic) std::cout << mass; else std::cout << "NOT_APPLICABLE";
  return verdict(ok);
}

struct Run {
  bool ok = false;
  int steps = 0;
  Real defect = 0, mass = 0, source = 0;
  std::vector<Primitive> primitives;
};

Run evolve(GrSolver& solver, Real final_time) {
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

// Blast problem 1 of R4 along one axis, in a slab of four transverse cells.
Case blast_case(int axis, int n) {
  Case c{"blast1", {4, 4, 4}, all(Boundary::periodic), three_velocity, 0.4, {}};
  c.n[axis] = n;
  c.boundary[2 * axis] = c.boundary[2 * axis + 1] = Boundary::outflow;
  const auto profile = lich::cases1d::blast(1, n);
  for (int k = 0; k < c.n[2]; ++k) for (int j = 0; j < c.n[1]; ++j)
    for (int i = 0; i < c.n[0]; ++i)
      c.initial.push_back(profile[axis == 0 ? i : axis == 1 ? j : k]);
  return c;
}

bool lapse_scaling(const Case& c, int axis) {
  GrSolver reference = make(c, 1.0);
  if (reference.load(convert(c.initial)).status != gr::Status::ok) return false;
  const Run unit = evolve(reference, c.final_time);
  bool all_ok = unit.ok;
  for (const Real alpha0 : {2.0, 0.8}) {
    GrSolver solver = make(c, alpha0);
    if (solver.load(convert(c.initial)).status != gr::Status::ok) return false;
    const Run run = evolve(solver, c.final_time / alpha0);
    const Real primitive = error(unit.primitives, run.primitives);
    const bool periodic = c.boundary == all(Boundary::periodic);
    const bool ok = unit.ok && run.ok && run.steps == unit.steps &&
        primitive <= 1e-10 && run.defect <= 1e-10 && unit.defect <= 1e-10 &&
        run.source == 0 && (!periodic || run.mass <= 1e-12);
    std::cout << "M7B B2 case=" << c.name << " axis=" << axis << " n="
              << c.n[axis] << " alpha0=" << alpha0 << " steps_unit=" << unit.steps
              << " steps=" << run.steps << " primitive=" << primitive
              << " budget=" << run.defect << " mass_drift=";
    if (periodic) std::cout << run.mass; else std::cout << "NOT_APPLICABLE";
    all_ok &= verdict(ok);
  }
  return all_ok;
}

bool rollback(int stage) {
  const Case c = oblique_case(5);
  GrSolver solver = make(c, 2.0), control = make(c, 2.0);
  if (solver.load(convert(c.initial)).status != gr::Status::ok ||
      control.load(convert(c.initial)).status != gr::Status::ok) return false;
  constexpr Real final_time = 0.1;
  gr::Progress progress{}, expected{};
  if (!progress.accept(solver.advance(final_time), final_time)) return false;
  const auto accepted = solver.cells();
  const Real time = progress.time;
  solver.set_test_fault_stage(stage);
  const auto rejected = solver.advance(final_time - time);
  const bool recorded = progress.accept(rejected, final_time);
  const auto after = solver.cells();
  bool unchanged = accepted.size() == after.size() && !accepted.empty();
  for (std::size_t i = 0; unchanged && i < after.size(); ++i)
    unchanged = values(accepted[i]) == values(after[i]);
  const bool clock = progress.time == time && progress.accepted_steps == 1;
  solver.set_test_fault_stage(0);
  const bool resumed = progress.accept(solver.advance(final_time - time), final_time);
  const bool controlled =
      expected.accept(control.advance(final_time), final_time) &&
      expected.accept(control.advance(final_time - expected.time), final_time);
  const Real difference = error(solver.cells(), control.cells());
  const auto& f = rejected.failure;
  const bool ok = !recorded && unchanged && clock && resumed && controlled &&
      progress.time == expected.time && progress.accepted_steps == 2 &&
      difference <= 1e-12 && f.status == gr::Status::physics_failure &&
      f.physics == lich::grhd::Status::invalid_conserved && f.stage == stage &&
      f.axis == -1 && f.i == 0 && f.j == 0 && f.k == 0;
  std::cout << "M7B B11 stage=" << stage << " state_unchanged=" << unchanged
            << " clock_unchanged=" << clock << " continuation=" << difference;
  return verdict(ok);
}

template <typename Metric>
gr::Status load_status(const std::array<Boundary, 6>& boundary, Metric metric,
                       Real rho = 1.0, Real cfl = 0.4) {
  gr::Solver<Metric> solver({4, 4, 4}, {0, 0, 0}, {1, 1, 1}, eos, boundary,
                            metric, cfl);
  return solver.load(std::vector<Primitive>(64, {rho, {0.1, 0, 0}, 1})).status;
}

bool configuration() {
  using lich_test::ConstantShift;
  using lich_test::LinearLapse;
  auto wall = all(Boundary::outflow);
  wall[0] = Boundary::reflecting;
  auto mixed = all(Boundary::periodic);
  mixed[0] = Boundary::outflow;
  const auto periodic = all(Boundary::periodic), open = all(Boundary::outflow);
  const auto bad_metric = gr::Status::incompatible_boundary_metric;
  const auto bad_input = gr::Status::invalid_configuration;
  const auto bad_state = gr::Status::invalid_initial_state;
  const bool ok =
      load_status(periodic, ConstantLapse{1.0}) == gr::Status::ok &&
      load_status(periodic, ConstantShift{0.4}) == gr::Status::ok &&
      load_status(open, LinearLapse{0.1}) == gr::Status::ok &&
      load_status(wall, ConstantLapse{1.0}) == gr::Status::ok &&
      load_status(periodic, LinearLapse{0.1}) == bad_metric &&
      load_status(wall, ConstantShift{0.4}) == bad_metric &&
      load_status(mixed, ConstantLapse{1.0}) == bad_input &&
      load_status(periodic, ConstantLapse{1.0}, 1.0, 0.5) == bad_input &&
      load_status(open, ConstantLapse{-1.0}) == bad_state &&
      load_status(open, ConstantLapse{1.0}, -1.0) == bad_state;
  std::cout << "M7B configuration_checks";
  return verdict(ok);
}
}  // namespace

int main(int argc, char* argv[]) {
  const std::string mode = argc == 2 ? argv[1] : "--unit";
  if (argc > 2 || (mode != "--unit" && mode != "--science")) return 2;
  Kokkos::initialize(argc, argv);
  bool ok = true;
  {
    std::cout << std::setprecision(17);
    std::cout << "M7B increment=1 mode=" << mode << " backend="
              << lich::ExecutionSpace::name() << '\n';
    if (mode == "--unit") {
      ok &= configuration();
      ok &= rollback(1);
      ok &= rollback(2);
      ok &= flat_reduction(uniform_case());
      ok &= flat_reduction(oblique_case(8));
      ok &= flat_reduction(sphere_case(8));
      ok &= lapse_scaling(oblique_case(8), 0);
      for (int axis = 0; axis < 3; ++axis) ok &= lapse_scaling(blast_case(axis, 40), axis);
    } else {
      ok &= flat_reduction(oblique_case(32));
      ok &= flat_reduction(sphere_case(32));
      for (const int n : {200, 400, 800}) ok &= lapse_scaling(blast_case(0, n), 0);
    }
    std::cout << "M7B increment=1 mode=" << mode << " OVERALL="
              << (ok ? "PASS" : "FAIL") << '\n';
  }
  Kokkos::finalize();
  return ok ? 0 : 1;
}
