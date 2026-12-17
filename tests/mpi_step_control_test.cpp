#include <lich/mpi_step_control.hpp>

#include <mpi.h>

#include <array>
#include <iostream>
#include <limits>

namespace {

using lich::Real;
using lich::distributed::ControlStatus;
using lich::solver3d::Failure;
using lich::solver3d::Status;

bool same_failure(Failure a, Failure b) {
  return a.status == b.status && a.physics == b.physics &&
         a.stage == b.stage && a.axis == b.axis &&
         a.i == b.i && a.j == b.j && a.k == b.k;
}

bool failure_fixture(int rank, int ranks) {
  const auto clean = lich::distributed::collective_failure({}, MPI_COMM_WORLD);
  bool ok = clean.status == ControlStatus::ok && clean.rank == -1;

  const int owner = ranks > 1 ? 1 : 0;
  const Failure expected{Status::physics_failure,
                         lich::srhd::Status::arithmetic_failure,
                         1, 2, 3, 4, 5};
  const auto stage1 = lich::distributed::collective_failure(
      rank == owner ? expected : Failure{}, MPI_COMM_WORLD);
  ok &= stage1.status == ControlStatus::ok && stage1.rank == owner &&
        same_failure(stage1.failure, expected);

  const Failure first{Status::invalid_timestep,
                      lich::srhd::Status::arithmetic_failure,
                      2, -1, 7, 8, 9};
  const Failure last{Status::physics_failure,
                     lich::srhd::Status::arithmetic_failure,
                     2, 0, 1, 2, 3};
  const auto stage2 = lich::distributed::collective_failure(
      rank == 0 ? first : rank == ranks - 1 ? last : Failure{},
      MPI_COMM_WORLD);
  ok &= stage2.status == ControlStatus::ok && stage2.rank == 0 &&
        same_failure(stage2.failure, first);
  return ok;
}

bool cfl_fixture(int rank, int ranks) {
  const Real expected_rate = 1.0 + ranks;
  const Real expected_dt = 0.4 / expected_rate;
  const auto normal = lich::distributed::global_cfl(
      2.0 + rank, 1.0, 0.4, MPI_COMM_WORLD);
  bool ok = normal.status == ControlStatus::ok &&
            normal.max_rate == expected_rate && normal.dt == expected_dt;
  const auto capped = lich::distributed::global_cfl(
      2.0 + rank, 0.01, 0.4, MPI_COMM_WORLD);
  ok &= capped.status == ControlStatus::ok && capped.dt == 0.01;
  const auto invalid = lich::distributed::global_cfl(
      rank == ranks - 1 ? std::numeric_limits<Real>::quiet_NaN() : 2.0,
      1.0, 0.4, MPI_COMM_WORLD);
  ok &= invalid.status == ControlStatus::invalid_input;
  const auto mismatch = lich::distributed::global_cfl(
      2.0 + rank, rank == ranks - 1 ? 0.5 : 1.0, 0.4,
      MPI_COMM_WORLD);
  ok &= mismatch.status == (ranks == 1 ? ControlStatus::ok :
                            ControlStatus::invalid_input);
  return ok;
}

bool totals_fixture(int rank, int ranks) {
  const Real value = rank + 1;
  const Real sum = ranks * (ranks + 1) / 2;
  const lich::srhd::Conserved local{value, -2 * value, 3 * value,
                                   -4 * value, 5 * value};
  const auto result = lich::distributed::global_totals(local, MPI_COMM_WORLD);
  bool ok = result.status == ControlStatus::ok &&
            result.value.D == sum && result.value.Sx == -2 * sum &&
            result.value.Sy == 3 * sum && result.value.Sz == -4 * sum &&
            result.value.tau == 5 * sum;
  auto invalid = local;
  if (rank == ranks - 1)
    invalid.tau = std::numeric_limits<Real>::infinity();
  const auto rejected = lich::distributed::global_totals(invalid,
                                                          MPI_COMM_WORLD);
  ok &= rejected.status == ControlStatus::invalid_input;
  return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const std::array<int, 3> local{
      failure_fixture(rank, ranks), cfl_fixture(rank, ranks),
      totals_fixture(rank, ranks)};
  std::array<int, 3> global{};
  MPI_Allreduce(local.data(), global.data(), 3, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  const bool ok = global[0] && global[1] && global[2];
  if (rank == 0)
    std::cout << "M6 U07 control ranks=" << ranks
              << " failure_vote=" << (global[0] ? "PASS" : "FAIL")
              << " global_cfl=" << (global[1] ? "PASS" : "FAIL")
              << " global_totals=" << (global[2] ? "PASS" : "FAIL")
              << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  MPI_Finalize();
  return ok ? 0 : 1;
}
