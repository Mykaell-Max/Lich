#include <lich/cases1d.hpp>
#include <lich/mpi_solver3d.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

namespace {

using lich::Real;
using lich::srhd::Conserved;
using lich::srhd::Primitive;
using lich::solver3d::Boundary;
using lich::solver3d::VelocityReconstruction;
constexpr int nx = 16, ny = 12, nz = 64;
constexpr lich::srhd::GammaLaw eos{5.0 / 3.0};
constexpr std::array<Boundary, 6> periodic{
    Boundary::periodic, Boundary::periodic,
    Boundary::periodic, Boundary::periodic,
    Boundary::periodic, Boundary::periodic};
constexpr Primitive state{1.0, 0.12, -0.08, 0.05, 0.3};

std::vector<Primitive> local_initial(lich::distributed::Slab slab) {
  return std::vector<Primitive>(static_cast<std::size_t>(slab.count) * nx * ny,
                                state);
}

std::vector<Primitive> global_initial() {
  return std::vector<Primitive>(static_cast<std::size_t>(nz) * nx * ny, state);
}

using Mode = VelocityReconstruction;

Real scaled(Real a, Real b) {
  if (!std::isfinite(a) || !std::isfinite(b))
    return std::numeric_limits<Real>::infinity();
  return std::abs(a - b) / std::max({Real(1), std::abs(a), std::abs(b)});
}

Real difference(Conserved a, Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz),
                   scaled(a.tau, b.tau)});
}

Real difference(Primitive a, Primitive b) {
  return std::max({scaled(a.rho, b.rho), scaled(a.vx, b.vx),
                   scaled(a.vy, b.vy), scaled(a.vz, b.vz),
                   scaled(a.p, b.p)});
}

bool exact(Conserved a, Conserved b) {
  return a.D == b.D && a.Sx == b.Sx && a.Sy == b.Sy &&
         a.Sz == b.Sz && a.tau == b.tau;
}

struct Check {
  bool ok = true;
  Real field_error = 0, budget_error = 0, dt_error = 0;
  int steps = 0;
};

struct NonuniformCheck {
  bool ok = true;
  Real conserved_error = 0, primitive_error = 0;
  Real budget_error = 0, drift_error = 0, rate_error = 0, dt_error = 0;
  Real exact_density_l1 = 0;
  int steps = 0;
};

std::vector<Primitive> nonuniform_initial(bool shock, int cells_y) {
  std::vector<Primitive> initial(static_cast<std::size_t>(nz) * cells_y * nx);
  const Real pi = std::numbers::pi_v<Real>;
  const Real sx = std::sin(pi / nx) / (pi / nx);
  const Real sy = std::sin(pi / cells_y) / (pi / cells_y);
  const Real sz = std::sin(pi / nz) / (pi / nz);
  const auto blast = shock ? lich::cases1d::blast(1, nz) :
                             std::vector<Primitive>{};
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < cells_y; ++j)
      for (int i = 0; i < nx; ++i) {
        const std::size_t index =
            (static_cast<std::size_t>(k) * cells_y + j) * nx + i;
        const Real x = (i + Real(0.5)) / nx;
        const Real y = (j + Real(0.5)) / cells_y;
        const Real z = (k + Real(0.5)) / nz;
        initial[index] = shock ? blast[k] :
            Primitive{1 + Real(0.1) * sx * sy * sz *
                          std::sin(2 * pi * (x + y + z)),
                      0.2, 0.15, 0.1, 1};
      }
  return initial;
}

NonuniformCheck nonuniform_fixture(bool shock, Mode mode, MPI_Comm comm) {
  const int cells_y = shock ? ny : nx;
  const Real final_time = shock ? Real(0.02) : Real(0.05);
  const Real field_limit = shock ? Real(1e-7) : Real(1e-10);
  auto boundaries = periodic;
  if (shock) boundaries[4] = boundaries[5] = Boundary::outflow;
  lich::distributed::HostStagedSolver3D solver(
      nx, cells_y, nz, 0, 1, 0, 1, 0, 1, eos, boundaries, 0.4, mode, comm);
  lich::solver3d::Solver reference(nx, cells_y, nz, 0, 1, 0, 1, 0, 1,
                                   eos, boundaries, 0.4, mode);
  const auto initial = nonuniform_initial(shock, cells_y);
  const auto slab = solver.slab();
  const auto first = initial.begin() +
      static_cast<std::size_t>(slab.begin) * cells_y * nx;
  const std::vector<Primitive> local_initial(
      first, first + static_cast<std::size_t>(slab.count) * cells_y * nx);
  const auto loaded = solver.load(local_initial);
  const auto reference_loaded = reference.load(initial);
  NonuniformCheck check{};
  check.ok = loaded.status == lich::distributed::ControlStatus::ok &&
             loaded.rank < 0 &&
             reference_loaded.status == lich::solver3d::Status::ok;
  int ready = 0;
  const int local_ready = check.ok;
  MPI_Allreduce(&local_ready, &ready, 1, MPI_INT, MPI_MIN, comm);
  if (!ready) return {false};

  lich::solver3d::Progress progress{};
  Conserved initial_totals{}, final_totals{};
  for (int attempt = 0; attempt < 100 && solver.time() < final_time; ++attempt) {
    const auto step = solver.advance(final_time);
    const auto reference_step = reference.advance(final_time - progress.time);
    if (attempt == 0) initial_totals = step.before;
    const bool accepted = step.accepted &&
        step.control == lich::distributed::ControlStatus::ok &&
        reference_step.failure.status == lich::solver3d::Status::ok;
    if (!accepted && slab.rank == 0)
      std::cerr << "M6 distributed_nonuniform case="
                << (shock ? "blast1" : "smooth")
                << " attempt=" << attempt
                << " mpi_rank=" << step.failing_rank
                << " stage=" << step.failure.stage
                << " status=" << static_cast<int>(step.failure.status)
                << " control=" << static_cast<int>(step.control)
                << " reference_status="
                << static_cast<int>(reference_step.failure.status) << '\n';
    check.ok &= accepted;
    if (accepted) check.ok &= progress.accept(reference_step, final_time);
    check.rate_error = std::max(check.rate_error,
                                 scaled(step.max_rate, reference_step.max_rate));
    check.dt_error = std::max(check.dt_error,
                               scaled(step.dt, reference_step.dt));
    const Conserved change{step.after.D - step.before.D,
                           step.after.Sx - step.before.Sx,
                           step.after.Sy - step.before.Sy,
                           step.after.Sz - step.before.Sz,
                           step.after.tau - step.before.tau};
    check.budget_error = std::max(check.budget_error,
                                   difference(change, step.boundary_change));
    final_totals = step.after;
    int all_ok = 0;
    const int local_ok = check.ok;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) return {false};
  }

  check.steps = solver.accepted_steps();
  int min_steps = 0, max_steps = 0;
  MPI_Allreduce(&check.steps, &min_steps, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&check.steps, &max_steps, 1, MPI_INT, MPI_MAX, comm);
  check.ok &= check.steps > 0 && min_steps == max_steps &&
              check.steps == progress.accepted_steps &&
              solver.time() == final_time && progress.time == final_time;
  if (!shock) check.drift_error = difference(initial_totals, final_totals);
  const auto local = solver.cells();
  const auto global = reference.cells();
  check.ok &= local.size() == static_cast<std::size_t>(slab.count) * cells_y * nx &&
              global.size() == initial.size();
  if (!check.ok) return {false};
  const Real pi = std::numbers::pi_v<Real>;
  const Real sx = std::sin(pi / nx) / (pi / nx);
  const Real sy = std::sin(pi / cells_y) / (pi / cells_y);
  const Real sz = std::sin(pi / nz) / (pi / nz);
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < cells_y; ++j)
      for (int i = 0; i < nx; ++i) {
        const std::size_t local_idx =
            (static_cast<std::size_t>(k) * cells_y + j) * nx + i;
        const std::size_t global_idx =
            (static_cast<std::size_t>(slab.begin + k) * cells_y + j) * nx + i;
        check.conserved_error = std::max(check.conserved_error,
                                          difference(local[local_idx], global[global_idx]));
        const auto a = lich::srhd::recover(local[local_idx], eos);
        const auto b = lich::srhd::recover(global[global_idx], eos);
        const bool admissible = a.status == lich::srhd::Status::ok &&
                                b.status == lich::srhd::Status::ok;
        check.ok &= admissible;
        if (!admissible) continue;
        check.primitive_error = std::max(check.primitive_error,
                                          difference(a.value, b.value));
        if (!shock) {
          const Real x = (i + Real(0.5)) / nx;
          const Real y = (j + Real(0.5)) / cells_y;
          const Real z = (slab.begin + k + Real(0.5)) / nz;
          const Real exact_rho = 1 + Real(0.1) * sx * sy * sz *
              std::sin(2 * pi * (x + y + z - Real(0.45) * final_time));
          check.exact_density_l1 +=
              std::abs(a.value.rho - exact_rho) /
              (static_cast<Real>(nx) * cells_y * nz);
        }
      }
  check.ok &= check.conserved_error <= field_limit &&
              check.primitive_error <= field_limit &&
              check.budget_error <= 1e-10 &&
              check.rate_error <= 1e-12 && check.dt_error <= 1e-12 &&
              (shock || check.drift_error <= 1e-10);
  return check;
}

lich::distributed::HostStagedSolver3D make_solver(Mode mode, MPI_Comm comm) {
  return {nx, ny, nz, 0, 1, 0, 1, 0, 1, eos, periodic, 0.4, mode, comm};
}

Check uniform_fixture(Mode mode, MPI_Comm comm) {
  auto solver = make_solver(mode, comm);
  lich::solver3d::Solver reference(nx, ny, nz, 0, 1, 0, 1, 0, 1,
                                   eos, periodic, 0.4, mode);
  const auto loaded = solver.load(local_initial(solver.slab()));
  const auto reference_loaded = reference.load(global_initial());
  Check check{};
  check.ok = loaded.status == lich::distributed::ControlStatus::ok &&
             loaded.rank < 0 &&
             reference_loaded.status == lich::solver3d::Status::ok;
  int all_ready = 0;
  const int local_ready = check.ok;
  MPI_Allreduce(&local_ready, &all_ready, 1, MPI_INT, MPI_MIN, comm);
  if (!all_ready) return {false};
  lich::solver3d::Progress reference_progress{};
  constexpr Real final_time = 0.05;
  const auto initial_u = lich::srhd::to_conserved(state, eos).value;
  for (int attempt = 0; attempt < 40 && solver.time() < final_time; ++attempt) {
    const auto step = solver.advance(final_time);
    const auto reference_step = reference.advance(final_time - reference_progress.time);
    if ((!step.accepted ||
         reference_step.failure.status != lich::solver3d::Status::ok) &&
        solver.slab().rank == 0)
      std::cerr << "M6 distributed_uniform rejected attempt=" << attempt
                << " mpi_rank=" << step.failing_rank
                << " stage=" << step.failure.stage
                << " status=" << static_cast<int>(step.failure.status)
                << " control=" << static_cast<int>(step.control)
                << " reference_status="
                << static_cast<int>(reference_step.failure.status) << '\n';
    check.ok &= step.accepted &&
                reference_step.failure.status == lich::solver3d::Status::ok &&
                reference_progress.accept(reference_step, final_time);
    check.dt_error = std::max(check.dt_error,
                              scaled(step.dt, reference_step.dt));
    check.budget_error = std::max(check.budget_error,
        difference({step.after.D - step.before.D,
                    step.after.Sx - step.before.Sx,
                    step.after.Sy - step.before.Sy,
                    step.after.Sz - step.before.Sz,
                    step.after.tau - step.before.tau},
                   step.boundary_change));
    int all_ok = 0;
    const int local_ok = check.ok;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) return {false};
  }
  check.ok &= solver.time() == final_time &&
              reference_progress.time == final_time &&
              solver.accepted_steps() == reference_progress.accepted_steps &&
              solver.accepted_steps() >= 3;
  check.steps = solver.accepted_steps();
  int min_steps = 0, max_steps = 0;
  const int local_steps = check.steps;
  MPI_Allreduce(&local_steps, &min_steps, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&local_steps, &max_steps, 1, MPI_INT, MPI_MAX, comm);
  check.ok &= min_steps == max_steps;
  const auto local = solver.cells();
  const auto global = reference.cells();
  const auto slab = solver.slab();
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const std::size_t local_idx =
            (static_cast<std::size_t>(k) * ny + j) * nx + i;
        const std::size_t global_idx =
            (static_cast<std::size_t>(slab.begin + k) * ny + j) * nx + i;
        const auto a = local[local_idx], b = global[global_idx];
        check.field_error = std::max(check.field_error, difference(a, b));
        check.field_error = std::max(check.field_error,
                                      difference(a, initial_u));
        const auto pa = lich::srhd::recover(a, eos);
        const auto pb = lich::srhd::recover(b, eos);
        check.ok &= pa.status == lich::srhd::Status::ok &&
                    pb.status == lich::srhd::Status::ok;
        if (check.ok)
          check.field_error = std::max(check.field_error,
                                        difference(pa.value, pb.value));
      }
  check.ok &= check.field_error <= 1e-10 && check.budget_error <= 1e-10 &&
              check.dt_error <= 1e-12;
  return check;
}

bool rejection_fixture(int stage, int rank, int ranks, MPI_Comm comm) {
  auto solver = make_solver(Mode::primitive_velocity, comm);
  auto control = make_solver(Mode::primitive_velocity, comm);
  const auto initial = local_initial(solver.slab());
  const auto loaded = solver.load(initial);
  const auto control_loaded = control.load(initial);
  if (loaded.status != lich::distributed::ControlStatus::ok ||
      control_loaded.status != lich::distributed::ControlStatus::ok ||
      loaded.rank >= 0 || control_loaded.rank >= 0) return false;
  const auto before = solver.cells();
  const int fault_rank = ranks > 1 ? 1 : 0;
  solver.set_test_fault_stage(stage, fault_rank);
  const auto rejected = solver.advance(0.01);
  bool ok = !rejected.accepted && rejected.failing_rank == fault_rank &&
            rejected.failure.status == lich::solver3d::Status::physics_failure &&
            rejected.failure.stage == stage &&
            solver.time() == 0 && solver.accepted_steps() == 0;
  const auto after_reject = solver.cells();
  ok &= before.size() == after_reject.size();
  for (std::size_t c = 0; c < before.size(); ++c)
    ok &= exact(before[c], after_reject[c]);
  solver.set_test_fault_stage(0, -1);
  const auto resumed = solver.advance(0.01);
  const auto expected = control.advance(0.01);
  ok &= resumed.accepted && expected.accepted &&
        scaled(resumed.dt, expected.dt) <= 1e-12 &&
        solver.time() == control.time() &&
        solver.accepted_steps() == control.accepted_steps();
  const auto actual_cells = solver.cells();
  const auto expected_cells = control.cells();
  ok &= actual_cells.size() == expected_cells.size();
  for (std::size_t c = 0; c < actual_cells.size(); ++c)
    ok &= difference(actual_cells[c], expected_cells[c]) <= 1e-12;
  return ok;
}

bool config_fixture(int rank, int ranks, MPI_Comm comm) {
  if (ranks == 1) return true;
  const lich::srhd::GammaLaw local_eos{
      rank == ranks - 1 ? Real(4.0 / 3.0) : eos.gamma};
  lich::distributed::HostStagedSolver3D solver(
      nx, ny, nz, 0, 1, 0, 1, 0, 1, local_eos,
      periodic, 0.4, Mode::primitive_velocity, comm);
  const auto loaded = solver.load(local_initial(solver.slab()));
  return loaded.status == lich::distributed::ControlStatus::ok &&
         loaded.rank == 0 &&
         loaded.failure.status == lich::solver3d::Status::invalid_configuration &&
         solver.cells().empty() && solver.time() == 0 &&
         solver.accepted_steps() == 0;
}

bool timing_invariance_fixture(MPI_Comm comm) {
  constexpr int cells_y = nx;
  lich::distributed::Timing timing{};
  lich::distributed::HostStagedSolver3D baseline(
      nx, cells_y, nz, 0, 1, 0, 1, 0, 1, eos, periodic, 0.4,
      Mode::spatial_four_velocity, comm);
  lich::distributed::HostStagedSolver3D measured(
      nx, cells_y, nz, 0, 1, 0, 1, 0, 1, eos, periodic, 0.4,
      Mode::spatial_four_velocity, comm, &timing);
  const auto initial = nonuniform_initial(false, cells_y);
  const auto slab = baseline.slab();
  const auto first = initial.begin() +
      static_cast<std::size_t>(slab.begin) * cells_y * nx;
  const std::vector<Primitive> local(
      first, first + static_cast<std::size_t>(slab.count) * cells_y * nx);
  const auto a_load = baseline.load(local);
  const auto b_load = measured.load(local);
  bool ok = a_load.status == lich::distributed::ControlStatus::ok &&
            b_load.status == lich::distributed::ControlStatus::ok &&
            a_load.rank < 0 && b_load.rank < 0;
  int all_ready = 0;
  const int ready = ok;
  MPI_Allreduce(&ready, &all_ready, 1, MPI_INT, MPI_MIN, comm);
  if (!all_ready) return false;
  timing = {};
  const auto a = baseline.advance(0.05);
  const auto b = measured.advance(0.05);
  ok &= a.accepted && b.accepted &&
        a.control == lich::distributed::ControlStatus::ok &&
        b.control == lich::distributed::ControlStatus::ok &&
        a.dt == b.dt && a.max_rate == b.max_rate &&
        exact(a.before, b.before) && exact(a.after, b.after) &&
        exact(a.boundary_change, b.boundary_change) &&
        baseline.time() == measured.time() &&
        baseline.accepted_steps() == measured.accepted_steps();
  const auto a_cells = baseline.cells();
  const auto b_cells = measured.cells();
  ok &= a_cells.size() == b_cells.size();
  if (a_cells.size() == b_cells.size())
    for (std::size_t i = 0; i < a_cells.size(); ++i)
      ok &= exact(a_cells[i], b_cells[i]);
  const std::array<double, 6> categories{
      timing.physics, timing.halo_staging, timing.mpi_exchange,
      timing.collectives, timing.synchronization, timing.diagnostics};
  for (double value : categories) ok &= std::isfinite(value) && value >= 0;
  ok &= timing.physics > 0 && timing.collectives > 0 &&
        timing.diagnostics > 0;
  return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const auto primitive = uniform_fixture(Mode::primitive_velocity, MPI_COMM_WORLD);
  const auto four = uniform_fixture(Mode::spatial_four_velocity, MPI_COMM_WORLD);
  const bool rollback1 = rejection_fixture(1, rank, ranks, MPI_COMM_WORLD);
  const bool rollback2 = rejection_fixture(2, rank, ranks, MPI_COMM_WORLD);
  const bool config = config_fixture(rank, ranks, MPI_COMM_WORLD);
  const bool timing_invariance = timing_invariance_fixture(MPI_COMM_WORLD);
  const auto smooth_primitive =
      nonuniform_fixture(false, Mode::primitive_velocity, MPI_COMM_WORLD);
  const auto smooth_four =
      nonuniform_fixture(false, Mode::spatial_four_velocity, MPI_COMM_WORLD);
  const auto blast =
      nonuniform_fixture(true, Mode::primitive_velocity, MPI_COMM_WORLD);
  const std::array<int, 6> local_ok{primitive.ok, four.ok,
                                     rollback1, rollback2, config,
                                     timing_invariance};
  std::array<int, 6> all_ok{};
  MPI_Allreduce(local_ok.data(), all_ok.data(), 6, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  Real local_errors[3]{std::max(primitive.field_error, four.field_error),
                       std::max(primitive.budget_error, four.budget_error),
                       std::max(primitive.dt_error, four.dt_error)};
  Real errors[3]{};
  MPI_Allreduce(local_errors, errors, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0)
    std::cout << "M6 V07 distributed_uniform ranks=" << ranks
              << " steps=" << primitive.steps
              << " field=" << errors[0] << " budget=" << errors[1]
              << " dt=" << errors[2]
              << " primitive=" << (all_ok[0] ? "PASS" : "FAIL")
              << " four_velocity=" << (all_ok[1] ? "PASS" : "FAIL")
              << " rollback1=" << (all_ok[2] ? "PASS" : "FAIL")
              << " rollback2=" << (all_ok[3] ? "PASS" : "FAIL")
              << " config=" << (all_ok[4] ? "PASS" : "FAIL")
              << " timing_invariance=" << (all_ok[5] ? "PASS" : "FAIL")
              << " result=" << (all_ok[0] && all_ok[1] &&
                                 all_ok[2] && all_ok[3] && all_ok[4] && all_ok[5]
                                     ? "PASS" : "FAIL") << '\n';
  const std::array<NonuniformCheck, 3> cases{smooth_primitive, smooth_four,
                                             blast};
  bool nonuniform_ok = true;
  for (int case_index = 0; case_index < 3; ++case_index) {
    const auto& result = cases[case_index];
    const int local_pass = result.ok;
    int all_pass = 0;
    MPI_Allreduce(&local_pass, &all_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    const std::array<Real, 7> local_metrics{
        result.conserved_error, result.primitive_error,
        result.budget_error, result.drift_error, result.rate_error,
        result.dt_error, result.exact_density_l1};
    std::array<Real, 7> max_metrics{};
    MPI_Allreduce(local_metrics.data(), max_metrics.data(), 6, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(local_metrics.data() + 6, max_metrics.data() + 6, 1,
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    nonuniform_ok &= all_pass;
    if (rank == 0)
      std::cout << "M6 V07 distributed_nonuniform ranks=" << ranks
                << " case=" << (case_index == 2 ? "blast1" : "smooth")
                << " reconstruction=" <<
                    (case_index == 1 ? "spatial_four_velocity" :
                                       "primitive_velocity")
                << " steps=" << result.steps
                << " conserved=" << max_metrics[0]
                << " primitive=" << max_metrics[1]
                << " budget=" << max_metrics[2]
                << " drift=" << max_metrics[3]
                << " rate=" << max_metrics[4]
                << " dt=" << max_metrics[5]
                << " exact_rho_l1=" << max_metrics[6]
                << " result=" << (all_pass ? "PASS" : "FAIL") << '\n';
  }
  Kokkos::finalize();
  MPI_Finalize();
  return all_ok[0] && all_ok[1] && all_ok[2] && all_ok[3] && all_ok[4] &&
         all_ok[5] &&
         nonuniform_ok
      ? 0 : 1;
}
