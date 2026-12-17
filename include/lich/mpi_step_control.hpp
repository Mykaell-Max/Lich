#pragma once

#include <lich/solver3d.hpp>
#include <lich/mpi_timing.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>

namespace lich::distributed {

enum class ControlStatus { ok, invalid_input, mpi_failure };

struct FailureVote {
  ControlStatus status = ControlStatus::ok;
  int rank = -1;
  solver3d::Failure failure{};
};

// All ranks call this after the same stage. The lowest failing rank supplies
// one complete failure record; a clean vote returns rank=-1 on every rank.
inline FailureVote collective_failure(solver3d::Failure local, MPI_Comm comm,
                                      Timing* timing = nullptr) {
  ScopedTiming measured(timing ? &timing->collectives : nullptr);
  int rank = -1;
  if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  const int candidate = local.status == solver3d::Status::ok ? INT_MAX : rank;
  int owner = INT_MAX;
  if (MPI_Allreduce(&candidate, &owner, 1, MPI_INT, MPI_MIN, comm) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  if (owner == INT_MAX) return {};
  std::array<int, 7> fields{};
  if (rank == owner)
    fields = {static_cast<int>(local.status), static_cast<int>(local.physics),
              local.stage, local.axis, local.i, local.j, local.k};
  if (MPI_Bcast(fields.data(), static_cast<int>(fields.size()), MPI_INT,
                owner, comm) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  return {ControlStatus::ok, owner,
          {static_cast<solver3d::Status>(fields[0]),
           static_cast<srhd::Status>(fields[1]), fields[2], fields[3],
           fields[4], fields[5], fields[6]}};
}

struct GlobalStep {
  ControlStatus status = ControlStatus::ok;
  Real max_rate = 0;
  Real dt = 0;
};

// Check common time/CFL inputs before a global maximum; every rank then uses
// the same dt. Invalid rate or mismatched clock/CFL rejects the whole call.
inline GlobalStep global_cfl(Real local_max_rate, Real remaining, Real cfl,
                             MPI_Comm comm, Timing* timing = nullptr) {
  ScopedTiming measured(timing ? &timing->collectives : nullptr);
  const int local_valid = std::isfinite(local_max_rate) && local_max_rate > 0 &&
                          std::isfinite(remaining) && remaining > 0 &&
                          std::isfinite(cfl) && cfl > 0;
  int all_valid = 0;
  if (MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, comm) !=
      MPI_SUCCESS) return {ControlStatus::mpi_failure};
  if (!all_valid) return {ControlStatus::invalid_input};

  const std::array<Real, 2> parameters{remaining, cfl};
  std::array<Real, 2> minimum{}, maximum{};
  if (MPI_Allreduce(parameters.data(), minimum.data(), 2, MPI_DOUBLE,
                    MPI_MIN, comm) != MPI_SUCCESS ||
      MPI_Allreduce(parameters.data(), maximum.data(), 2, MPI_DOUBLE,
                    MPI_MAX, comm) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  if (minimum != maximum) return {ControlStatus::invalid_input};

  Real maximum_rate = 0;
  if (MPI_Allreduce(&local_max_rate, &maximum_rate, 1, MPI_DOUBLE,
                    MPI_MAX, comm) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  const Real dt = std::min(remaining, cfl / maximum_rate);
  if (!(dt > 0 && std::isfinite(dt))) return {ControlStatus::invalid_input};
  return {ControlStatus::ok, maximum_rate, dt};
}

struct GlobalTotals {
  ControlStatus status = ControlStatus::ok;
  srhd::Conserved value{};
};

// Reduce integrated conserved totals or outer-boundary budgets componentwise.
inline GlobalTotals global_totals(srhd::Conserved local, MPI_Comm comm,
                                  Timing* timing = nullptr) {
  ScopedTiming measured(timing ? &timing->collectives : nullptr);
  const std::array<Real, 5> input{local.D, local.Sx, local.Sy, local.Sz,
                                   local.tau};
  int local_valid = 1;
  for (Real x : input) local_valid &= std::isfinite(x);
  int all_valid = 0;
  if (MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, comm) !=
      MPI_SUCCESS) return {ControlStatus::mpi_failure};
  if (!all_valid) return {ControlStatus::invalid_input};
  std::array<Real, 5> result{};
  if (MPI_Allreduce(input.data(), result.data(), 5, MPI_DOUBLE, MPI_SUM,
                    comm) != MPI_SUCCESS)
    return {ControlStatus::mpi_failure};
  for (Real x : result)
    if (!std::isfinite(x)) return {ControlStatus::invalid_input};
  return {ControlStatus::ok,
          {result[0], result[1], result[2], result[3], result[4]}};
}

}  // namespace lich::distributed
