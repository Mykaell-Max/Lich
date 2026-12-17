#include <lich/mpi_solver3d.hpp>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif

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

bool all(bool value) {
  int mine = value ? 1 : 0, every = 0;
  return MPI_Allreduce(&mine, &every, 1, MPI_INT, MPI_MIN,
                       MPI_COMM_WORLD) == MPI_SUCCESS && every == 1;
}

double maximum(double local) {
  double global = 0;
  if (MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD) != MPI_SUCCESS) return -1;
  return global;
}

Real defect(Conserved before, Conserved after, Conserved boundary) {
  const std::array<Real, 5> residual{
      after.D - before.D - boundary.D,
      after.Sx - before.Sx - boundary.Sx,
      after.Sy - before.Sy - boundary.Sy,
      after.Sz - before.Sz - boundary.Sz,
      after.tau - before.tau - boundary.tau};
  Real result = 0;
  for (Real x : residual) result = std::max(result, std::abs(x));
  return result;
}

std::vector<Primitive> initial(lich::distributed::Slab slab,
                               int nx, int ny, int cells_per_period_z) {
  std::vector<Primitive> result(static_cast<std::size_t>(slab.count) * ny * nx);
  const Real pi = std::numbers::pi_v<Real>;
  const Real sx = std::sin(pi / nx) / (pi / nx);
  const Real sy = std::sin(pi / ny) / (pi / ny);
  const Real sz = std::sin(pi / cells_per_period_z) /
                  (pi / cells_per_period_z);
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const Real x = (i + Real(0.5)) / nx;
        const Real y = (j + Real(0.5)) / ny;
        const Real z = (slab.begin + k + Real(0.5)) / cells_per_period_z;
        result[(static_cast<std::size_t>(k) * ny + j) * nx + i] =
            {1 + Real(0.1) * sx * sy * sz *
                     std::sin(2 * pi * (x + y + z)),
             0.2, 0.15, 0.1, 1};
      }
  return result;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const bool components = argc == 3 && std::string(argv[2]) == "--components";
  const bool arguments_valid = argc == 2 || components;
  const bool strong = argc >= 2 && std::string(argv[1]) == "strong";
  const bool weak = argc >= 2 && std::string(argv[1]) == "weak";
  bool ok = arguments_valid && (strong || weak) &&
            (ranks == 1 || ranks == 2 || ranks == 4);
  if (!all(ok)) {
    if (rank == 0)
      std::cerr << "usage: mpiexec -n {1,2,4} lich_mpi_solver3d_bench"
                   " {strong|weak} [--components]\n";
    Kokkos::finalize();
    MPI_Finalize();
    return 2;
  }

  const int nx = strong ? 64 : 32;
  const int ny = nx;
  const int nz = strong ? 64 : 32 * ranks;
  const int cells_per_period_z = strong ? 64 : 32;
  const Real z1 = strong ? Real(1) : Real(ranks);
  const std::array<Boundary, 6> periodic{
      Boundary::periodic, Boundary::periodic,
      Boundary::periodic, Boundary::periodic,
      Boundary::periodic, Boundary::periodic};
  constexpr int trials = 5, timed_steps = 5;
  std::array<double, trials> elapsed{}, initialized{}, warmed{}, budgets{};
  std::array<std::array<double, 6>, trials> component_max{}, component_mean{};
  std::array<std::array<double, 6>, trials> component_wall_rank{};
  std::array<int, trials> wall_rank{};
  for (int trial = 0; trial < trials; ++trial) {
    const double init_start = MPI_Wtime();
    lich::distributed::Timing measured{};
    Solver solver(nx, ny, nz, 0, 1, 0, 1, 0, z1,
                  {5.0 / 3.0}, periodic, 0.4,
                  Mode::spatial_four_velocity, MPI_COMM_WORLD,
                  components ? &measured : nullptr);
    const auto values = initial(solver.slab(), nx, ny, cells_per_period_z);
    const auto load = solver.load(values);
    initialized[trial] = MPI_Wtime() - init_start;
    ok = load.status == lich::distributed::ControlStatus::ok && load.rank < 0;
    if (!all(ok)) break;

    const double warm_start = MPI_Wtime();
    const auto warmup = solver.advance(1.0);
    Kokkos::fence();
    warmed[trial] = MPI_Wtime() - warm_start;
    ok = warmup.accepted &&
         warmup.control == lich::distributed::ControlStatus::ok;
    if (!all(ok)) break;
    Real budget = defect(warmup.before, warmup.after,
                         warmup.boundary_change);
    measured = {};

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int step = 0; step < timed_steps; ++step) {
      const auto completed = solver.advance(1.0);
      ok = completed.accepted &&
           completed.control == lich::distributed::ControlStatus::ok;
      if (!ok) break;
      budget = std::max(budget, defect(completed.before, completed.after,
                                       completed.boundary_change));
    }
    Kokkos::fence();
    elapsed[trial] = MPI_Wtime() - start;
    ok &= std::isfinite(elapsed[trial]) && elapsed[trial] > 0 &&
          std::isfinite(budget) && budget <= 1e-10 &&
          solver.accepted_steps() == timed_steps + 1;
    if (!all(ok)) break;
    initialized[trial] = maximum(initialized[trial]);
    warmed[trial] = maximum(warmed[trial]);
    const double local_elapsed = elapsed[trial];
    elapsed[trial] = maximum(local_elapsed);
    budgets[trial] = maximum(budget);
    if (components) {
      const std::array<double, 6> local{
          measured.physics, measured.halo_staging, measured.mpi_exchange,
          measured.collectives, measured.synchronization,
          measured.diagnostics};
      std::vector<double> rank_elapsed(static_cast<std::size_t>(ranks));
      const int gather_status = MPI_Allgather(&local_elapsed, 1, MPI_DOUBLE,
          rank_elapsed.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
      wall_rank[trial] = static_cast<int>(std::max_element(
          rank_elapsed.begin(), rank_elapsed.end()) - rank_elapsed.begin());
      component_wall_rank[trial] = local;
      const int wall_status = MPI_Bcast(component_wall_rank[trial].data(),
          6, MPI_DOUBLE, wall_rank[trial], MPI_COMM_WORLD);
      std::array<double, 6> sum{};
      const int max_status = MPI_Allreduce(local.data(),
          component_max[trial].data(), 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      const int sum_status = MPI_Allreduce(local.data(), sum.data(), 6,
          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      if (gather_status != MPI_SUCCESS || wall_status != MPI_SUCCESS ||
          max_status != MPI_SUCCESS || sum_status != MPI_SUCCESS) ok = false;
      for (int c = 0; c < 6; ++c)
        component_mean[trial][c] = sum[c] / ranks;
    }
    ok = initialized[trial] >= 0 && warmed[trial] >= 0 &&
         elapsed[trial] > 0 && budgets[trial] <= 1e-10 && ok;
    if (!all(ok)) break;
    if (rank == 0)
      std::cout << "progress=" << trial + 1 << '/' << trials
                << " kind=" << (strong ? "strong" : "weak")
                << " ranks=" << ranks
                << " solver_max_s=" << elapsed[trial] << std::endl;
  }

  double local_peak_kib = -1;
#if defined(__linux__)
  struct rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) == 0)
    local_peak_kib = static_cast<double>(usage.ru_maxrss);
#endif
  const double peak_kib = maximum(local_peak_kib);

  if (rank == 0) {
    if (!ok) {
      std::cerr << "M6 scaling result=FAIL kind="
                << (strong ? "strong" : "weak")
                << " ranks=" << ranks << '\n';
    } else {
      auto sorted = elapsed;
      std::sort(sorted.begin(), sorted.end());
      const double updates =
          static_cast<double>(nx) * ny * nz * timed_steps / 1e6;
      const char* threads = std::getenv("OMP_NUM_THREADS");
      std::cout << std::setprecision(17)
                << "M6 scaling kind=" << (strong ? "strong" : "weak")
                << " backend=" << lich::ExecutionSpace::name()
                << " revision=" << LICH_SOURCE_REVISION
                << " reconstruction=spatial_four_velocity"
                << " ranks=" << ranks
                << " threads_per_rank=" << (threads ? threads : "unset")
                << " grid=" << nx << 'x' << ny << 'x' << nz
                << " trials=" << trials
                << " warmup_steps=1 timed_steps=" << timed_steps
                << " timing=advance_host_inclusive_max_rank"
                << " components=" << (components ? "yes" : "no")
                << " hdf5_in_timing=no result=PASS\n";
      for (int trial = 0; trial < trials; ++trial)
        std::cout << "trial=" << trial
                  << " solver_max_s=" << elapsed[trial]
                  << " mcups=" << updates / elapsed[trial]
                  << " init_max_s=" << initialized[trial]
                  << " warmup_max_s=" << warmed[trial]
                  << " budget_max=" << budgets[trial] << '\n';
      if (components)
        for (int trial = 0; trial < trials; ++trial) {
          std::cout << "component_trial=" << trial
                    << " wall_rank=" << wall_rank[trial];
          constexpr std::array<const char*, 6> names{
              "physics", "halo_staging", "mpi_exchange",
              "collectives", "synchronization", "diagnostics"};
          for (int c = 0; c < 6; ++c)
            std::cout << ' ' << names[c] << "_max_s="
                      << component_max[trial][c]
                      << ' ' << names[c] << "_mean_s="
                      << component_mean[trial][c]
                      << ' ' << names[c] << "_wall_rank_s="
                      << component_wall_rank[trial][c];
          std::cout << '\n';
        }
      std::cout << "summary kind=" << (strong ? "strong" : "weak")
                << " ranks=" << ranks
                << " min_s=" << sorted.front()
                << " median_s=" << sorted[trials / 2]
                << " max_s=" << sorted.back()
                << " median_mcups=" << updates / sorted[trials / 2]
                << " rss_peak_max_rank_kib=" << peak_kib
                << " result=PASS\n";
    }
  }
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
