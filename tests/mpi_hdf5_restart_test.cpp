#include <lich/cases1d.hpp>
#include <lich/mpi_hdf5_checkpoint.hpp>
#include <lich/mpi_solver3d.hpp>

#include <mpi.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#ifndef LICH_SOURCE_REVISION
#define LICH_SOURCE_REVISION "unversioned"
#endif

namespace {

using lich::Real;
using lich::srhd::Conserved;
using lich::srhd::Primitive;
using lich::solver3d::Boundary;
using Mode = lich::solver3d::VelocityReconstruction;
using Solver = lich::distributed::HostStagedSolver3D;
using lich::distributed::checkpoint::Metadata;
using CheckpointStatus = lich::distributed::checkpoint::Status;
using lich::distributed::checkpoint::TransferObservation;

constexpr int nx = 16, nz = 64;
constexpr lich::srhd::GammaLaw eos{5.0 / 3.0};

bool all(bool value, MPI_Comm comm) {
  int input = value ? 1 : 0, output = 0;
  return MPI_Allreduce(&input, &output, 1, MPI_INT, MPI_MIN, comm) ==
             MPI_SUCCESS && output == 1;
}

bool collective(TransferObservation observed) {
  return observed.queried &&
      (observed.actual_mode == H5D_MPIO_CONTIGUOUS_COLLECTIVE ||
       observed.actual_mode == H5D_MPIO_CHUNK_COLLECTIVE) &&
      observed.local_no_collective_cause == 0 &&
      observed.global_no_collective_cause == 0;
}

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

bool identical(const std::vector<Conserved>& a,
               const std::vector<Conserved>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const std::array<Real, 5> x{a[i].D, a[i].Sx, a[i].Sy, a[i].Sz, a[i].tau};
    const std::array<Real, 5> y{b[i].D, b[i].Sx, b[i].Sy, b[i].Sz, b[i].tau};
    for (int c = 0; c < 5; ++c)
      if (std::bit_cast<std::uint64_t>(x[c]) !=
          std::bit_cast<std::uint64_t>(y[c])) return false;
  }
  return true;
}

Real difference(Primitive a, Primitive b) {
  return std::max({scaled(a.rho, b.rho), scaled(a.vx, b.vx),
                   scaled(a.vy, b.vy), scaled(a.vz, b.vz),
                   scaled(a.p, b.p)});
}

int cells_y(bool shock) { return shock ? 12 : nx; }

std::array<Boundary, 6> boundaries(bool shock) {
  std::array<Boundary, 6> result{};
  result.fill(Boundary::periodic);
  if (shock) result[4] = result[5] = Boundary::outflow;
  return result;
}

std::vector<Primitive> initial(lich::distributed::Slab slab, bool shock) {
  const int ny = cells_y(shock);
  std::vector<Primitive> result(static_cast<std::size_t>(slab.count) * ny * nx);
  const auto blast = shock ? lich::cases1d::blast(1, nz) :
                             std::vector<Primitive>{};
  const Real pi = std::numbers::pi_v<Real>;
  const Real sx = std::sin(pi / nx) / (pi / nx);
  const Real sy = std::sin(pi / ny) / (pi / ny);
  const Real sz = std::sin(pi / nz) / (pi / nz);
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const Real x = (i + Real(0.5)) / nx;
        const Real y = (j + Real(0.5)) / ny;
        const Real z = (slab.begin + k + Real(0.5)) / nz;
        result[(static_cast<std::size_t>(k) * ny + j) * nx + i] =
            shock ? blast[slab.begin + k] :
            Primitive{1 + Real(0.1) * sx * sy * sz *
                              std::sin(2 * pi * (x + y + z)),
                      0.2, 0.15, 0.1, 1};
      }
  return result;
}

Solver make_solver(bool shock, Mode mode, MPI_Comm comm) {
  return {nx, cells_y(shock), nz, 0, 1, 0, 1, 0, 1, eos,
          boundaries(shock), 0.4, mode, comm};
}

Metadata metadata(bool shock, Mode mode, int writers,
                  Real time, int steps) {
  Metadata meta{};
  meta.nx = nx;
  meta.ny = cells_y(shock);
  meta.nz = nz;
  meta.domain = {0, 1, 0, 1, 0, 1};
  meta.gamma = eos.gamma;
  meta.time = time;
  meta.accepted_steps = steps;
  meta.writer_ranks = writers;
  meta.reconstruction = static_cast<int>(mode);
  const auto boundary = boundaries(shock);
  for (int n = 0; n < 6; ++n)
    meta.boundaries[n] = static_cast<int>(boundary[n]);
  meta.revision = LICH_SOURCE_REVISION;
  meta.backend = "OpenMP";
  return meta;
}

bool run_to(Solver& solver, Real target, Real& budget) {
  for (int attempt = 0; attempt < 100 && solver.time() < target; ++attempt) {
    const auto step = solver.advance(target);
    if (!step.accepted || step.control != lich::distributed::ControlStatus::ok)
      return false;
    const Conserved delta{step.after.D - step.before.D,
                          step.after.Sx - step.before.Sx,
                          step.after.Sy - step.before.Sy,
                          step.after.Sz - step.before.Sz,
                          step.after.tau - step.before.tau};
    budget = std::max(budget, difference(delta, step.boundary_change));
  }
  return solver.time() == target;
}

struct Metrics { Real conserved = 0, primitive = 0, budget = 0; };

bool compare(const Solver& resumed, const Solver& control,
             MPI_Comm comm, Metrics& metrics) {
  const auto a = resumed.cells();
  const auto b = control.cells();
  bool local_ok = a.size() == b.size() &&
                  resumed.time() == control.time() &&
                  resumed.accepted_steps() == control.accepted_steps();
  if (!all(local_ok, comm)) return false;
  Real local_conserved = 0, local_primitive = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    local_conserved = std::max(local_conserved, difference(a[i], b[i]));
    const auto pa = lich::srhd::recover(a[i], eos);
    const auto pb = lich::srhd::recover(b[i], eos);
    local_ok &= pa.status == lich::srhd::Status::ok &&
                pb.status == lich::srhd::Status::ok;
    if (local_ok)
      local_primitive = std::max(local_primitive,
                                 difference(pa.value, pb.value));
  }
  if (!all(local_ok, comm)) return false;
  Real global[2]{};
  const Real local[2]{local_conserved, local_primitive};
  if (MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_MAX, comm) != MPI_SUCCESS)
    return false;
  metrics.conserved = std::max(metrics.conserved, global[0]);
  metrics.primitive = std::max(metrics.primitive, global[1]);
  return true;
}

bool fixture(const std::string& path, int writers, int readers,
             bool shock, Mode mode, int world_rank) {
  MPI_Comm writer = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD,
                 world_rank < writers ? 0 : MPI_UNDEFINED,
                 world_rank, &writer);
  Real checkpoint_time = shock ? Real(0.01) : Real(0.025);
  const Real final_time = shock ? Real(0.02) : Real(0.05);
  int checkpoint_steps = 0;
  int write_mode_min = 0, write_mode_max = 0;
  int read_mode_min = 0, read_mode_max = 0;
  bool local_ok = true;
  if (writer != MPI_COMM_NULL) {
    auto solver = make_solver(shock, mode, writer);
    const auto loaded = solver.load(initial(solver.slab(), shock));
    Real budget = 0;
    local_ok = loaded.status == lich::distributed::ControlStatus::ok &&
               loaded.rank < 0;
    if (local_ok) local_ok = run_to(solver, checkpoint_time, budget);
    local_ok = all(local_ok, writer);
    if (local_ok) {
      checkpoint_steps = solver.accepted_steps();
      TransferObservation observed{};
      const auto status = lich::distributed::checkpoint::write(
          path, metadata(shock, mode, writers, solver.time(), checkpoint_steps),
          solver.slab(), solver.cells(), writer, &observed);
      const int actual = static_cast<int>(observed.actual_mode);
      MPI_Allreduce(&actual, &write_mode_min, 1, MPI_INT, MPI_MIN, writer);
      MPI_Allreduce(&actual, &write_mode_max, 1, MPI_INT, MPI_MAX, writer);
      local_ok = status == CheckpointStatus::ok && collective(observed);
    }
    local_ok = all(local_ok, writer);
    MPI_Comm_free(&writer);
  }
  if (!all(local_ok, MPI_COMM_WORLD)) {
    if (world_rank == 0)
      std::cerr << "M6 V08 restart write_failed path=" << path << '\n';
    return false;
  }
  MPI_Bcast(&checkpoint_time, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(&checkpoint_steps, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  MPI_Comm reader = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD,
                 world_rank < readers ? 0 : MPI_UNDEFINED,
                 world_rank, &reader);
  Metrics metrics{};
  int final_steps = 0;
  bool rejected_restore = false;
  local_ok = true;
  if (reader != MPI_COMM_NULL) {
    auto resumed = make_solver(shock, mode, reader);
    auto control = make_solver(shock, mode, reader);
    const auto loaded = control.load(initial(control.slab(), shock));
    local_ok = loaded.status == lich::distributed::ControlStatus::ok &&
               loaded.rank < 0;
    Real control_budget = 0, resumed_budget = 0;
    if (local_ok) local_ok = run_to(control, checkpoint_time, control_budget);
    local_ok = all(local_ok, reader);
    std::vector<Conserved> owned;
    if (local_ok) {
      TransferObservation observed{};
      const auto status = lich::distributed::checkpoint::read(
          path, metadata(shock, mode, writers,
                         checkpoint_time, checkpoint_steps),
          resumed.slab(), owned, reader, &observed);
      const int actual = static_cast<int>(observed.actual_mode);
      MPI_Allreduce(&actual, &read_mode_min, 1, MPI_INT, MPI_MIN, reader);
      MPI_Allreduce(&actual, &read_mode_max, 1, MPI_INT, MPI_MAX, reader);
      local_ok = status == CheckpointStatus::ok && collective(observed);
    }
    local_ok = all(local_ok, reader);
    if (local_ok) {
      const auto restored = resumed.restore_conserved(
          owned, checkpoint_time, checkpoint_steps);
      local_ok = restored.status == lich::distributed::ControlStatus::ok &&
                 restored.rank < 0;
    }
    local_ok = all(local_ok, reader);
    if (local_ok) local_ok = compare(resumed, control, reader, metrics);
    local_ok = all(local_ok, reader);
    if (local_ok) {
      const auto before = resumed.cells();
      auto invalid = before;
      int rank = -1;
      MPI_Comm_rank(reader, &rank);
      if (rank == 0) invalid[0].D = -1;
      const auto rejected = resumed.restore_conserved(
          invalid, checkpoint_time, checkpoint_steps);
      rejected_restore = rejected.status ==
                             lich::distributed::ControlStatus::ok &&
                         rejected.rank == 0 &&
                         identical(resumed.cells(), before) &&
                         resumed.time() == checkpoint_time &&
                         resumed.accepted_steps() == checkpoint_steps;
      local_ok = all(rejected_restore, reader);
    }
    if (local_ok) {
      local_ok = run_to(resumed, final_time, resumed_budget) &&
                 run_to(control, final_time, control_budget);
      metrics.budget = std::max(resumed_budget, control_budget);
      local_ok = all(local_ok, reader);
    }
    if (local_ok) {
      local_ok = compare(resumed, control, reader, metrics);
      final_steps = resumed.accepted_steps();
      const Real bound = shock ? Real(1e-7) : Real(1e-10);
      local_ok &= metrics.conserved <= bound &&
                  metrics.primitive <= bound && metrics.budget <= 1e-10 &&
                  final_steps > checkpoint_steps &&
                  resumed.time() == final_time;
      local_ok = all(local_ok, reader);
    }
    MPI_Comm_free(&reader);
  }
  if (!all(local_ok, MPI_COMM_WORLD)) {
    if (world_rank == 0)
      std::cerr << "M6 V08 restart read_or_continue_failed path="
                << path << " conserved=" << metrics.conserved
                << " primitive=" << metrics.primitive
                << " budget=" << metrics.budget << '\n';
    return false;
  }
  if (world_rank == 0)
    std::cout << "M6 V08 restart writers=" << writers
              << " readers=" << readers
              << " case=" << (shock ? "blast1" : "smooth")
              << " reconstruction="
              << (mode == Mode::primitive_velocity ? "primitive_velocity" :
                                                     "spatial_four_velocity")
              << " checkpoint_steps=" << checkpoint_steps
              << " final_steps=" << final_steps
              << " conserved=" << metrics.conserved
              << " primitive=" << metrics.primitive
              << " budget=" << metrics.budget
              << " actual_write_mode_min=" << write_mode_min
              << " actual_write_mode_max=" << write_mode_max
              << " actual_read_mode_min=" << read_mode_min
              << " actual_read_mode_max=" << read_mode_max
              << " collective_mode=PASS"
              << " rejected_restore=" << (rejected_restore ? "PASS" : "FAIL")
              << " result=PASS\n";
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  bool ok = ranks == 4 && argc == 2 && argv[1][0] != '\0';
  if (all(ok, MPI_COMM_WORLD)) {
    for (int writers : {2, 4}) {
      const int readers = writers == 2 ? 4 : 1;
      for (int case_id = 0; case_id < 3; ++case_id) {
        const bool shock = case_id == 2;
        const Mode mode = case_id == 1 ? Mode::spatial_four_velocity :
                                           Mode::primitive_velocity;
        const std::string path = std::string(argv[1]) + "-" +
            std::to_string(writers) + "to" + std::to_string(readers) + "-" +
            std::to_string(case_id) + ".h5";
        ok = fixture(path, writers, readers, shock, mode, rank);
        if (!ok) break;
      }
      if (!ok) break;
    }
  } else {
    ok = false;
  }
  if (rank == 0 && !ok) std::cerr << "M6 V08 restart result=FAIL\n";
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
