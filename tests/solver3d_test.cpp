#include <lich/cases1d.hpp>
#include <lich/solver3d.hpp>

#include <algorithm>
#include <array>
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
using lich::solver3d::Boundary;
using lich::solver3d::Solver;
using lich::solver3d::VelocityReconstruction;

constexpr GammaLaw eos{5.0 / 3.0};

bool check(bool ok, const char* name) {
  if (!ok) std::cerr << "FAIL " << name << '\n';
  return ok;
}

Real scaled(Real a, Real b) {
  return std::abs(a - b) / std::max({Real(1), std::abs(a), std::abs(b)});
}

Real error(Conserved a, Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz),
                   scaled(a.tau, b.tau)});
}

Real error(Primitive a, Primitive b) {
  return std::max({scaled(a.rho, b.rho), scaled(a.vx, b.vx),
                   scaled(a.vy, b.vy), scaled(a.vz, b.vz),
                   scaled(a.p, b.p)});
}

bool identical(const std::vector<Conserved>& a, const std::vector<Conserved>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].D != b[i].D || a[i].Sx != b[i].Sx || a[i].Sy != b[i].Sy ||
        a[i].Sz != b[i].Sz || a[i].tau != b[i].tau) return false;
  return true;
}

Real budget(Conserved before, Conserved after, Conserved boundary) {
  const auto component = [](Real a, Real b, Real c) {
    return std::abs((b - a) - c) / std::max(Real(1), std::abs(a));
  };
  return std::max({component(before.D, after.D, boundary.D),
                   component(before.Sx, after.Sx, boundary.Sx),
                   component(before.Sy, after.Sy, boundary.Sy),
                   component(before.Sz, after.Sz, boundary.Sz),
                   component(before.tau, after.tau, boundary.tau)});
}

std::array<Boundary, 6> all(Boundary b) {
  return {b, b, b, b, b, b};
}

int index(int i, int j, int k, int nx, int ny) {
  return (k * ny + j) * nx + i;
}

Primitive permute(Primitive p, std::array<int, 3> axes) {
  const Real v[3] = {p.vx, p.vy, p.vz};
  Real result[3]{};
  for (int a = 0; a < 3; ++a) result[axes[a]] = v[a];
  return {p.rho, result[0], result[1], result[2], p.p};
}

Conserved inverse(Conserved u, std::array<int, 3> axes) {
  const Real s[3] = {u.Sx, u.Sy, u.Sz};
  return {u.D, s[axes[0]], s[axes[1]], s[axes[2]], u.tau};
}

std::array<int, 3> plane_axes(int plane) {
  return plane == 0 ? std::array{0, 1, 2} :
         plane == 1 ? std::array{0, 2, 1} : std::array{1, 2, 0};
}

std::vector<Primitive> oblique_initial(int n) {
  const Real pi = std::numbers::pi_v<Real>;
  const Real sinc = std::sin(pi / n) / (pi / n);
  std::vector<Primitive> states(n * n * n);
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const Real x = (i + 0.5) / n, y = (j + 0.5) / n, z = (k + 0.5) / n;
      states[index(i, j, k, n, n)] =
          {1 + 0.1 * sinc * sinc * sinc * std::sin(2 * pi * (x + y + z)),
           0.2, 0.15, 0.1, 1};
    }
  return states;
}

std::vector<Primitive> sphere_initial(int n) {
  std::vector<Primitive> states(n * n * n);
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const Real x = (i + 0.5) / n, y = (j + 0.5) / n, z = (k + 0.5) / n;
      states[index(i, j, k, n, n)] =
          {1, 0, 0, 0, x * x + y * y + z * z < 0.25 ? 1000.0 : 1.0};
    }
  return states;
}

struct Run {
  bool ok = false;
  int steps = 0;
  Real max_budget = 0;
  std::vector<Conserved> cells;
};

Run evolve(Solver& solver, Real final_time) {
  Run run{};
  lich::solver3d::Progress progress{};
  while (progress.time < final_time && progress.accepted_steps < 20000) {
    const auto step = solver.advance(final_time - progress.time);
    if (step.failure.status != lich::solver3d::Status::ok) {
      std::cerr << "FAIL time=" << progress.time << " accepted_steps="
                << progress.accepted_steps << " dt=" << step.dt
                << " stage=" << step.failure.stage << " axis="
                << step.failure.axis << " i=" << step.failure.i << " j="
                << step.failure.j << " k=" << step.failure.k << " physics="
                << static_cast<int>(step.failure.physics) << '\n';
      const auto face = solver.rejected_face(step.failure);
      if (face.available) {
        const auto show = [](const char* side, Primitive p) {
          const Real v2 = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
          std::cerr << "rejected_face " << side << " rho=" << p.rho
                    << " vx=" << p.vx << " vy=" << p.vy << " vz=" << p.vz
                    << " p=" << p.p << " v2=" << v2 << '\n';
        };
        show("left", face.left);
        show("right", face.right);
      }
      return run;
    }
    if (!progress.accept(step, final_time)) return run;
    run.max_budget = std::max(run.max_budget,
        budget(step.before, step.after, step.boundary_change));
  }
  if (progress.time != final_time) return run;
  run.ok = run.max_budget <= 1e-10;
  run.steps = progress.accepted_steps;
  run.cells = solver.cells();
  return run;
}

bool units() {
  bool ok = true;
  const Primitive p{1.2, 0.2, -0.15, 0.07, 0.8};
  const auto f = lich::solver2d::hlle(p, p, eos, 2);
  const auto expected = lich::srhd::physical_flux(p, eos, 2);
  ok &= check(f.status == lich::srhd::Status::ok &&
                  expected.status == lich::srhd::Status::ok &&
                  error(f.value, expected.value) <= 1e-12,
              "U06 z equal-state flux");
  for (const Primitive state : {Primitive{1, 0, 0, 0, 1},
                                Primitive{1, 0.6, 0.3, 0.2, 1},
                                Primitive{1, 0.9, 0.2, 0.1, 1}}) {
    const Real v2 = state.vx * state.vx + state.vy * state.vy +
                    state.vz * state.vz;
    const Real w = 1 / std::sqrt(1 - v2);
    const auto u = lich::solver3d::to_reconstruction(
        state, VelocityReconstruction::spatial_four_velocity);
    const auto back = lich::solver3d::from_reconstruction(
        u, VelocityReconstruction::spatial_four_velocity);
    ok &= check(scaled(u.vx, w * state.vx) <= 1e-12 &&
                    scaled(u.vy, w * state.vy) <= 1e-12 &&
                    scaled(u.vz, w * state.vz) <= 1e-12 &&
                    error(back, state) <= 1e-12,
                "U06 four-velocity analytic roundtrip");
  }
  for (Real magnitude : {1.0, 100.0}) {
    const Primitive u{1, magnitude, magnitude, magnitude, 1};
    const auto state = lich::solver3d::from_reconstruction(
        u, VelocityReconstruction::spatial_four_velocity);
    const Real v2 = state.vx * state.vx + state.vy * state.vy +
                    state.vz * state.vz;
    ok &= check(v2 < 1 && lich::srhd::to_conserved(state, eos).status ==
                    lich::srhd::Status::ok, "U06 finite four-velocity subluminal");
  }
  const Primitive nonfinite_u{1, std::numeric_limits<Real>::infinity(), 0, 0, 1};
  const auto invalid_u = lich::solver3d::from_reconstruction(
      nonfinite_u, VelocityReconstruction::spatial_four_velocity);
  ok &= check(lich::srhd::to_conserved(invalid_u, eos).status !=
                  lich::srhd::Status::ok,
              "U06 nonfinite four-velocity explicitly rejected");
  const std::array<Boundary, 6> reflect{
      Boundary::reflecting, Boundary::outflow,
      Boundary::reflecting, Boundary::outflow,
      Boundary::reflecting, Boundary::outflow};
  Solver ghost(2, 3, 4, 0, 1, 0, 1, 0, 1, eos, reflect);
  lich::solver3d::CellView data("ghost_fixture", 6, 5, 4);
  auto host = Kokkos::create_mirror_view(data);
  for (int k = 0; k < 6; ++k) for (int j = 0; j < 5; ++j)
    for (int i = 0; i < 4; ++i) host(k, j, i) = {};
  for (int k = 1; k <= 4; ++k) for (int j = 1; j <= 3; ++j)
    for (int i = 1; i <= 2; ++i) host(k, j, i) = {2, 0.2, -0.3, 0.4, 1};
  Kokkos::deep_copy(data, host);
  ghost.fill_boundary(data);
  auto filled = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, data);
  for (int k : {0, 5}) for (int j : {0, 4}) for (int i : {0, 3}) {
    const Conserved u = filled(k, j, i);
    ok &= check(u.D == 2 && u.tau == 1 &&
                    u.Sx == (i == 0 ? -0.2 : 0.2) &&
                    u.Sy == (j == 0 ? 0.3 : -0.3) &&
                    u.Sz == (k == 0 ? -0.4 : 0.4),
                "U06 reflecting corner signs");
  }
  for (auto dims : {std::array{2, 3, 4}, std::array{5, 3, 2}}) {
    Solver tiny(dims[0], dims[1], dims[2], 0, 1, 0, 1, 0, 1, eos, reflect);
    if (tiny.load(std::vector<Primitive>(dims[0] * dims[1] * dims[2],
                                         {1, 0, 0, 0, 1})).status !=
        lich::solver3d::Status::ok) return false;
    const auto step = tiny.advance(0.001);
    ok &= check(step.failure.status == lich::solver3d::Status::ok &&
                    budget(step.before, step.after, step.boundary_change) <= 1e-10,
                "U06 tiny reflecting grid");
  }
  Solver wall(3, 3, 3, 0, 1, 0, 1, 0, 1, eos, all(Boundary::reflecting));
  lich::solver3d::CellView wall_cells("wall_cells", 5, 5, 5);
  auto wall_host = Kokkos::create_mirror_view(wall_cells);
  for (int k = 0; k < 5; ++k) for (int j = 0; j < 5; ++j)
    for (int i = 0; i < 5; ++i) wall_host(k, j, i) = {};
  const auto wall_state = lich::srhd::to_conserved({1, 0.2, 0.1, -0.05, 1}, eos).value;
  for (int k = 1; k <= 3; ++k) for (int j = 1; j <= 3; ++j)
    for (int i = 1; i <= 3; ++i) wall_host(k, j, i) = wall_state;
  Kokkos::deep_copy(wall_cells, wall_host);
  const auto wall_status = wall.stage_fluxes(wall_cells, 0);
  const Conserved wall_flux = wall.edge_difference();
  ok &= check(wall_status.status == lich::solver3d::Status::ok &&
                  std::abs(wall_flux.D) <= 1e-12 &&
                  std::abs(wall_flux.tau) <= 1e-12,
              "U06 reflecting wall mass/energy flux");
  const Primitive left{1, 0.05, 0.9, 0, 1};
  const Primitive center{1, 0.7, 0.7, 0, 1};
  const Primitive right{1, 0.95, 0.05, 0, 1};
  const auto baseline_face = lich::solver2d::reconstructed(
      center, lich::solver2d::limited_slope(left, center, right), 0.5);
  ok &= check(lich::srhd::to_conserved(baseline_face, eos).status ==
                  lich::srhd::Status::invalid_primitive,
              "U06 ordinary velocity PLM rejects coupled face");
  const auto four_left = lich::solver3d::to_reconstruction(
      left, VelocityReconstruction::spatial_four_velocity);
  const auto four_center = lich::solver3d::to_reconstruction(
      center, VelocityReconstruction::spatial_four_velocity);
  const auto four_right = lich::solver3d::to_reconstruction(
      right, VelocityReconstruction::spatial_four_velocity);
  const auto slope = lich::solver2d::limited_slope(
      four_left, four_center, four_right);
  const auto face = lich::solver3d::from_reconstruction(
      lich::solver2d::reconstructed(four_center, slope, 0.5),
      VelocityReconstruction::spatial_four_velocity);
  const Real face_v2 = face.vx * face.vx + face.vy * face.vy + face.vz * face.vz;
  ok &= check(face_v2 < 1 && face.rho == center.rho && face.p == center.p &&
                  lich::srhd::to_conserved(face, eos).status == lich::srhd::Status::ok,
              "U06 reconstructed four-velocity admissible face");
  Solver invalid(3, 2, 2, 0, 1, 0, 1, 0, 1, eos, all(Boundary::outflow));
  std::vector<Primitive> initial(12);
  for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) {
    initial[index(0, j, k, 3, 2)] = left;
    initial[index(1, j, k, 3, 2)] = center;
    initial[index(2, j, k, 3, 2)] = right;
  }
  if (invalid.load(initial).status != lich::solver3d::Status::ok) return false;
  const auto saved = invalid.cells();
  const auto rejected = invalid.advance(0.001);
  ok &= check(rejected.failure.status == lich::solver3d::Status::physics_failure &&
                  rejected.failure.stage == 0 && rejected.failure.axis == 0 &&
                  rejected.failure.physics == lich::srhd::Status::invalid_primitive &&
                  identical(saved, invalid.cells()), "U06 invalid face rollback");
  std::cout << "M5 3D U06 result=" << (ok ? "PASS" : "FAIL") << '\n';
  return ok;
}

bool rollback(int stage) {
  Solver solver(5, 5, 5, 0, 1, 0, 1, 0, 1, eos, all(Boundary::periodic));
  Solver control(5, 5, 5, 0, 1, 0, 1, 0, 1, eos, all(Boundary::periodic));
  const auto initial = oblique_initial(5);
  if (solver.load(initial).status != lich::solver3d::Status::ok ||
      control.load(initial).status != lich::solver3d::Status::ok) return false;
  lich::solver3d::Progress progress{};
  constexpr Real final_time = 0.2;
  const auto warm = solver.advance(final_time);
  if (!progress.accept(warm, final_time)) return false;
  const auto accepted = solver.cells();
  const Real time = progress.time;
  const int steps = progress.accepted_steps;
  const Real remaining = final_time - time;
  solver.set_test_fault_stage(stage);
  const auto rejected = solver.advance(remaining);
  const bool recorded = progress.accept(rejected, final_time);
  const bool state_unchanged = identical(accepted, solver.cells());
  const bool clock_unchanged = time == progress.time && steps == progress.accepted_steps;
  solver.set_test_fault_stage(0);
  const auto resumed = solver.advance(remaining);
  const bool accepted_resume = progress.accept(resumed, final_time);
  const auto control_first = control.advance(final_time);
  const auto control_second = control.advance(remaining);
  const bool same_control = control_first.failure.status == lich::solver3d::Status::ok &&
      control_second.failure.status == lich::solver3d::Status::ok &&
      identical(solver.cells(), control.cells());
  const bool ok = rejected.failure.status == lich::solver3d::Status::physics_failure &&
      rejected.failure.physics == lich::srhd::Status::invalid_conserved &&
      rejected.failure.stage == stage && rejected.failure.i == 0 &&
      rejected.failure.j == 0 && rejected.failure.k == 0 && !recorded &&
      state_unchanged && clock_unchanged && accepted_resume && same_control &&
      progress.accepted_steps == 2;
  std::cout << "M5 3D rejected_stage=" << stage
            << " cell_unchanged=" << (state_unchanged ? "PASS" : "FAIL")
            << " clock_unchanged=" << (clock_unchanged ? "PASS" : "FAIL")
            << " continuation=" << (same_control ? "PASS" : "FAIL")
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "U06 rejected-stage rollback");
}

bool uniform(VelocityReconstruction mode = VelocityReconstruction::primitive_velocity) {
  const Primitive p{1, 0.2, 0.1, -0.05, 1};
  Solver solver(7, 5, 3, 0, 1, 0, 1, 0, 1, eos, all(Boundary::periodic),
                0.4, mode);
  if (solver.load(std::vector<Primitive>(7 * 5 * 3, p)).status !=
      lich::solver3d::Status::ok) return false;
  const Conserved expected = lich::srhd::to_conserved(p, eos).value;
  const Conserved first = solver.totals();
  Real max_budget = 0;
  for (int step_index = 0; step_index < 100; ++step_index) {
    const auto step = solver.advance(0.001);
    if (step.failure.status != lich::solver3d::Status::ok) return false;
    max_budget = std::max(max_budget,
        budget(step.before, step.after, step.boundary_change));
  }
  Real drift = 0;
  for (const auto& u : solver.cells()) drift = std::max(drift, error(u, expected));
  const Real total_drift = budget(first, solver.totals(), {});
  const bool ok = drift <= 1e-12 && total_drift <= 1e-10 && max_budget <= 1e-10;
  std::cout << "M5 3D V01 mode="
            << (mode == VelocityReconstruction::primitive_velocity ? "primitive" : "four_velocity")
            << " drift=" << drift << " total_drift=" << total_drift
            << " budget=" << max_budget << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V01 uniform flow");
}

bool reduction1d(int axis, bool shock) {
  const int n = shock ? 200 : 64, transverse = shock ? 3 : 5;
  int dims[3] = {transverse, transverse, transverse};
  dims[axis] = n;
  const auto line = shock ? lich::cases1d::blast(1, n) :
                            lich::cases1d::entropy_wave(n);
  std::vector<Primitive> initial(dims[0] * dims[1] * dims[2]);
  auto bc = all(Boundary::periodic);
  if (shock) bc[2 * axis] = bc[2 * axis + 1] = Boundary::outflow;
  const std::array<int, 3> axes = axis == 0 ? std::array{0, 1, 2} :
                                  axis == 1 ? std::array{1, 0, 2} :
                                              std::array{2, 1, 0};
  for (int k = 0; k < dims[2]; ++k) for (int j = 0; j < dims[1]; ++j)
    for (int i = 0; i < dims[0]; ++i) {
      Primitive p = line[axis == 0 ? i : axis == 1 ? j : k];
      if (!shock) p.vz = 0.05;
      initial[index(i, j, k, dims[0], dims[1])] = permute(p, axes);
    }
  Solver solver(dims[0], dims[1], dims[2], 0, 1, 0, 1, 0, 1, eos, bc);
  lich::solver1d::Solver reference(n, 0, 1, eos,
      shock ? lich::solver1d::Boundary::outflow : lich::solver1d::Boundary::periodic,
      0.4, lich::solver1d::Method::plm_ssprk2);
  auto reference_initial = line;
  if (!shock) for (auto& p : reference_initial) p.vz = 0.05;
  if (solver.load(initial).status != lich::solver3d::Status::ok ||
      reference.load(reference_initial).status != lich::solver1d::Status::ok) return false;
  Real max_budget = 0;
  for (int t = 0; t < (shock ? 20 : 50); ++t) {
    const auto a = solver.advance(0.001);
    const auto b = reference.advance(0.001);
    if (a.failure.status != lich::solver3d::Status::ok ||
        b.failure.status != lich::solver1d::Status::ok ||
        a.dt != 0.001 || b.dt != 0.001) return false;
    max_budget = std::max(max_budget, budget(a.before, a.after, a.boundary_change));
  }
  const auto cells = solver.cells(), expected = reference.cells();
  Real conserved = 0, primitive = 0, transverse_error = 0;
  for (int k = 0; k < dims[2]; ++k) for (int j = 0; j < dims[1]; ++j)
    for (int i = 0; i < dims[0]; ++i) {
      const int along = axis == 0 ? i : axis == 1 ? j : k;
      const Conserved u = cells[index(i, j, k, dims[0], dims[1])];
      const Conserved q = expected[along];
      const Conserved rotated = inverse(u, axes);
      conserved = std::max(conserved, error(rotated, q));
      const auto rp = lich::srhd::recover(rotated, eos);
      const auto rq = lich::srhd::recover(q, eos);
      if (rp.status != lich::srhd::Status::ok || rq.status != lich::srhd::Status::ok)
        return false;
      primitive = std::max(primitive, error(rp.value, rq.value));
      const int anchor[3] = {axis == 0 ? i : 0,
                             axis == 1 ? j : 0,
                             axis == 2 ? k : 0};
      transverse_error = std::max(transverse_error,
          error(u, cells[index(anchor[0], anchor[1], anchor[2], dims[0], dims[1])]));
    }
  const Real limit = shock ? 1e-8 : 1e-10;
  const bool ok = conserved <= limit && primitive <= limit &&
                  transverse_error <= 1e-12 && max_budget <= 1e-10;
  std::cout << "M5 3D V06 reduction1d axis=" << axis
            << " case=" << (shock ? "blast1" : "smooth")
            << " conserved=" << conserved << " primitive=" << primitive
            << " transverse=" << transverse_error << " budget=" << max_budget
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V06 1D reduction");
}

bool reduction2d(int plane, bool shock) {
  constexpr int n = 32, thin = 3;
  const auto axes = plane_axes(plane);
  int dims[3] = {thin, thin, thin};
  dims[axes[0]] = dims[axes[1]] = n;
  const Real lower = shock ? -0.5 : 0, upper = shock ? 0.5 : 1;
  Real low[3] = {0, 0, 0}, high[3] = {1, 1, 1};
  low[axes[0]] = low[axes[1]] = lower;
  high[axes[0]] = high[axes[1]] = upper;
  auto bc = all(Boundary::periodic);
  if (shock) {
    bc[2 * axes[0]] = bc[2 * axes[0] + 1] = Boundary::outflow;
    bc[2 * axes[1]] = bc[2 * axes[1] + 1] = Boundary::outflow;
  }
  std::vector<Primitive> plane_initial(n * n);
  const Real pi = std::numbers::pi_v<Real>;
  const Real sinc = std::sin(pi / n) / (pi / n);
  for (int b = 0; b < n; ++b) for (int a = 0; a < n; ++a) {
    const Real x = lower + (a + 0.5) / n;
    const Real y = lower + (b + 0.5) / n;
    plane_initial[b * n + a] = shock
        ? Primitive{1, 0, 0, 0, x * x + y * y < 0.04 ? 10 : 0.1}
        : Primitive{1 + 0.1 * sinc * sinc *
                        std::sin(2 * pi * (x + y)), 0.2, 0.15, 0.05, 1};
  }
  std::vector<Primitive> initial(dims[0] * dims[1] * dims[2]);
  for (int k = 0; k < dims[2]; ++k) for (int j = 0; j < dims[1]; ++j)
    for (int i = 0; i < dims[0]; ++i) {
      const int c[3] = {i, j, k};
      initial[index(i, j, k, dims[0], dims[1])] =
          permute(plane_initial[c[axes[1]] * n + c[axes[0]]], axes);
    }
  Solver solver(dims[0], dims[1], dims[2], low[0], high[0],
                low[1], high[1], low[2], high[2], eos, bc);
  lich::solver2d::Solver reference(n, n, lower, upper, lower, upper, eos,
      shock ? lich::solver2d::Boundary::outflow : lich::solver2d::Boundary::periodic,
      shock ? lich::solver2d::Boundary::outflow : lich::solver2d::Boundary::periodic);
  if (solver.load(initial).status != lich::solver3d::Status::ok ||
      reference.load(plane_initial).status != lich::solver2d::Status::ok) return false;
  Real max_budget = 0;
  for (int t = 0; t < 20; ++t) {
    const auto a = solver.advance(0.001);
    const auto b = reference.advance(0.001);
    if (a.failure.status != lich::solver3d::Status::ok ||
        b.failure.status != lich::solver2d::Status::ok ||
        a.dt != 0.001 || b.dt != 0.001) return false;
    max_budget = std::max(max_budget, budget(a.before, a.after, a.boundary_change));
  }
  const auto cells = solver.cells(), expected = reference.cells();
  Real conserved = 0, primitive = 0, transverse_error = 0;
  for (int k = 0; k < dims[2]; ++k) for (int j = 0; j < dims[1]; ++j)
    for (int i = 0; i < dims[0]; ++i) {
      const int c[3] = {i, j, k};
      const int a = c[axes[0]], b = c[axes[1]];
      const Conserved u = cells[index(i, j, k, dims[0], dims[1])];
      const Conserved rotated = inverse(u, axes);
      const Conserved q = expected[b * n + a];
      conserved = std::max(conserved, error(rotated, q));
      const auto rp = lich::srhd::recover(rotated, eos);
      const auto rq = lich::srhd::recover(q, eos);
      if (rp.status != lich::srhd::Status::ok || rq.status != lich::srhd::Status::ok)
        return false;
      primitive = std::max(primitive, error(rp.value, rq.value));
      int anchor[3] = {i, j, k};
      anchor[axes[2]] = 0;
      transverse_error = std::max(transverse_error,
          error(u, cells[index(anchor[0], anchor[1], anchor[2], dims[0], dims[1])]));
    }
  const Real limit = shock ? 1e-8 : 1e-10;
  const bool ok = conserved <= limit && primitive <= limit &&
                  transverse_error <= 1e-12 && max_budget <= 1e-10;
  std::cout << "M5 3D V06 reduction2d plane="
            << (plane == 0 ? "xy" : plane == 1 ? "xz" : "yz")
            << " case=" << (shock ? "circular" : "smooth")
            << " conserved=" << conserved << " primitive=" << primitive
            << " transverse=" << transverse_error << " budget=" << max_budget
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V06 2D reduction");
}

bool oblique(VelocityReconstruction mode = VelocityReconstruction::primitive_velocity) {
  bool ok = true;
  Real previous = std::numeric_limits<Real>::infinity();
  Real e32 = 0, e64 = 0;
  const Real pi = std::numbers::pi_v<Real>;
  for (int n : {16, 32, 64}) {
    Solver solver(n, n, n, 0, 1, 0, 1, 0, 1, eos, all(Boundary::periodic),
                  0.4, mode);
    if (solver.load(oblique_initial(n)).status != lich::solver3d::Status::ok)
      return false;
    const Conserved before = solver.totals();
    const auto run = evolve(solver, 0.2);
    if (!run.ok) return false;
    const Real drift = budget(before, solver.totals(), {});
    const Real sinc = std::sin(pi / n) / (pi / n);
    Real l1 = 0;
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const auto recovered = lich::srhd::recover(run.cells[index(i, j, k, n, n)], eos);
        if (recovered.status != lich::srhd::Status::ok) return false;
        const Real x = (i + 0.5) / n, y = (j + 0.5) / n, z = (k + 0.5) / n;
        const Real exact = 1 + 0.1 * sinc * sinc * sinc *
            std::sin(2 * pi * (x + y + z - 0.45 * 0.2));
        l1 += std::abs(recovered.value.rho - exact) / (n * n * n);
      }
    ok &= l1 < previous && drift <= 1e-10;
    previous = l1;
    if (n == 32) e32 = l1;
    if (n == 64) e64 = l1;
    std::cout << "M5 3D V02 mode="
              << (mode == VelocityReconstruction::primitive_velocity ? "primitive" : "four_velocity")
              << " n=" << n << " l1_rho=" << l1
              << " steps=" << run.steps << " budget=" << run.max_budget
              << " total_drift=" << drift << '\n';
  }
  const Real order = std::log2(e32 / e64);
  ok &= order >= 1.5 && order <= 2.3;
  std::cout << "M5 3D V02 mode="
            << (mode == VelocityReconstruction::primitive_velocity ? "primitive" : "four_velocity")
            << " order_32_64=" << order
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "V02 3D oblique convergence");
}

std::array<Boundary, 6> sphere_boundaries() {
  return {Boundary::reflecting, Boundary::outflow,
          Boundary::reflecting, Boundary::outflow,
          Boundary::reflecting, Boundary::outflow};
}

bool sphere(int n, VelocityReconstruction mode, Real* peak_out = nullptr) {
  Solver solver(n, n, n, 0, 1, 0, 1, 0, 1, eos, sphere_boundaries(), 0.4, mode);
  if (solver.load(sphere_initial(n)).status != lich::solver3d::Status::ok)
    return false;
  const auto run = evolve(solver, 0.4);
  if (!run.ok) return false;
  std::vector<Primitive> p(run.cells.size());
  for (std::size_t c = 0; c < p.size(); ++c) {
    const auto recovered = lich::srhd::recover(run.cells[c], eos);
    if (recovered.status != lich::srhd::Status::ok) return false;
    p[c] = recovered.value;
  }
  Real symmetry = 0, peak = 0;
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const Primitive a = p[index(i, j, k, n, n)];
      const Primitive xy = p[index(j, i, k, n, n)];
      const Primitive xz = p[index(k, j, i, n, n)];
      symmetry = std::max({symmetry, scaled(a.rho, xy.rho), scaled(a.p, xy.p),
          scaled(a.vx, xy.vy), scaled(a.vy, xy.vx), scaled(a.vz, xy.vz),
          scaled(a.rho, xz.rho), scaled(a.p, xz.p),
          scaled(a.vx, xz.vz), scaled(a.vy, xz.vy), scaled(a.vz, xz.vx)});
      peak = std::max(peak, a.rho);
    }
  const bool ok = symmetry <= 1e-9 && run.max_budget <= 1e-10;
  if (peak_out != nullptr) *peak_out = peak;
  std::cout << "M5 3D R17 sphere mode="
            << (mode == VelocityReconstruction::primitive_velocity ? "primitive" : "four_velocity")
            << " n=" << n << " symmetry=" << symmetry
            << " peak_rho=" << peak << " steps=" << run.steps
            << " budget=" << run.max_budget
            << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  return check(ok, "R17 sphere symmetry and budget");
}

bool dump_case(const std::string& name) {
  const bool uniform_case = name == "uniform";
  const bool wave = name == "oblique";
  const bool blast = name == "sphere" || name == "sphere-64" ||
                     name == "sphere-four" || name == "sphere-64-four";
  if (!uniform_case && !wave && !blast) return false;
  const bool four = name == "sphere-four" || name == "sphere-64-four";
  const int nx = uniform_case ? 7 :
      (name == "sphere-64" || name == "sphere-64-four") ? 64 : 32;
  const int ny = uniform_case ? 5 : nx, nz = uniform_case ? 3 : nx;
  const Real final_time = uniform_case ? 0.1 : wave ? 0.2 : 0.4;
  const auto bc = blast ? sphere_boundaries() : all(Boundary::periodic);
  const auto mode = four ? VelocityReconstruction::spatial_four_velocity :
                           VelocityReconstruction::primitive_velocity;
  Solver solver(nx, ny, nz, 0, 1, 0, 1, 0, 1, eos, bc, 0.4, mode);
  const auto initial = uniform_case
      ? std::vector<Primitive>(nx * ny * nz, {1, 0.2, 0.1, -0.05, 1})
      : wave ? oblique_initial(nx) : sphere_initial(nx);
  if (solver.load(initial).status != lich::solver3d::Status::ok) return false;
  Run run{};
  if (uniform_case) {
    for (int t = 0; t < 100; ++t) {
      const auto step = solver.advance(0.001);
      if (step.failure.status != lich::solver3d::Status::ok) return false;
      run.max_budget = std::max(run.max_budget,
          budget(step.before, step.after, step.boundary_change));
    }
    run.steps = 100;
    run.cells = solver.cells();
    run.ok = run.max_budget <= 1e-10;
  } else {
    run = evolve(solver, final_time);
  }
  if (!run.ok) return false;
  const char* label = uniform_case ? "uniform" : wave ? "oblique" : "sphere";
  std::cout << "# case=" << label << " nx=" << nx << " ny=" << ny
            << " nz=" << nz << " time=" << final_time << " gamma=" << eos.gamma
            << " steps=" << run.steps << " max_budget=" << run.max_budget
            << " boundary=" << (blast ? "reflect-outflow" : "periodic")
            << " reconstruction=" << (four ? "spatial_four_velocity" : "primitive_velocity")
            << '\n';
  std::cout << "case,nx,ny,nz,i,j,k,x,y,z,D,Sx,Sy,Sz,tau,rho,vx,vy,vz,p\n";
  for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const Conserved u = run.cells[index(i, j, k, nx, ny)];
      const auto p = lich::srhd::recover(u, eos);
      if (p.status != lich::srhd::Status::ok) return false;
      std::cout << label << ',' << nx << ',' << ny << ',' << nz << ','
                << i << ',' << j << ',' << k << ','
                << (i + 0.5) / nx << ',' << (j + 0.5) / ny << ','
                << (k + 0.5) / nz << ',' << u.D << ',' << u.Sx << ','
                << u.Sy << ',' << u.Sz << ',' << u.tau << ','
                << p.value.rho << ',' << p.value.vx << ',' << p.value.vy
                << ',' << p.value.vz << ',' << p.value.p << '\n';
    }
  return true;
}
}  // namespace

int main(int argc, char* argv[]) {
  const std::string mode = argc == 2 ? argv[1] : "--unit";
  if (argc > 2 || (mode != "--unit" && mode != "--science" &&
                   mode != "--science-four" && mode != "--blast" &&
                   mode != "--blast-four" && mode != "--dump-uniform" &&
                   mode != "--dump-oblique" && mode != "--dump-sphere" &&
                   mode != "--dump-sphere-64" &&
                   mode != "--dump-sphere-four" &&
                   mode != "--dump-sphere-64-four")) return 2;
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    std::cout << std::setprecision(17);
    std::cerr << std::setprecision(17);
    if (mode.rfind("--dump-", 0) == 0) {
      result = dump_case(mode.substr(7)) ? 0 : 1;
    } else if (mode == "--blast" || mode == "--blast-four") {
      const auto selected = mode == "--blast-four" ?
          VelocityReconstruction::spatial_four_velocity :
          VelocityReconstruction::primitive_velocity;
      Real peak32 = 0, peak64 = 0;
      const bool a = sphere(32, selected, &peak32);
      const bool b = sphere(64, selected, &peak64);
      const bool trend = a && b && peak64 >= peak32;
      std::cout << "M5 3D R17 mode="
                << (selected == VelocityReconstruction::primitive_velocity ?
                    "primitive" : "four_velocity") << " peak_trend="
                << (!a || !b ? "NOT_EVALUATED" : trend ? "PASS" : "FAIL")
                << " peak32=" << peak32 << " peak64=" << peak64 << '\n';
      result = a && b && trend ? 0 : 1;
    } else {
      bool ok = units();
      ok &= rollback(1);
      ok &= rollback(2);
      ok &= uniform();
      ok &= uniform(VelocityReconstruction::spatial_four_velocity);
      for (int axis = 0; axis < 3; ++axis) {
        ok &= reduction1d(axis, false);
        ok &= reduction1d(axis, true);
        ok &= reduction2d(axis, false);
        ok &= reduction2d(axis, true);
      }
      if (mode == "--science") ok &= oblique();
      if (mode == "--science-four")
        ok &= oblique(VelocityReconstruction::spatial_four_velocity);
      result = ok ? 0 : 1;
    }
  }
  Kokkos::finalize();
  return result;
}
