#include <lich/mpi_solver3d.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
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
  const std::array<int, 5> local_ok{primitive.ok, four.ok,
                                     rollback1, rollback2, config};
  std::array<int, 5> all_ok{};
  MPI_Allreduce(local_ok.data(), all_ok.data(), 5, MPI_INT, MPI_MIN,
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
              << " result=" << (all_ok[0] && all_ok[1] &&
                                 all_ok[2] && all_ok[3] && all_ok[4]
                                     ? "PASS" : "FAIL") << '\n';
  Kokkos::finalize();
  MPI_Finalize();
  return all_ok[0] && all_ok[1] && all_ok[2] && all_ok[3] && all_ok[4]
      ? 0 : 1;
}
