#pragma once

#include <lich/mpi_halo_z.hpp>

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <vector>

namespace lich::distributed {

// Every rank computes its upper z face. The rank on the lower-z side owns the
// interface and sends its five-component flux plane to the upper-z neighbor.
// With periodic z, the last rank owns the seam at global z=0. For one rank,
// the upper periodic face is copied to the lower face. The caller must complete
// face-state validation collectively before entering this exchange.
inline HaloStatus exchange_owned_z_flux(
    std::vector<srhd::Conserved>& lower_face,
    const std::vector<srhd::Conserved>& upper_face,
    int nx, int ny, Slab slab, MPI_Comm comm, int tag = 200,
    Timing* timing = nullptr) {
  int rank = -1, ranks = 0;
  if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS ||
      MPI_Comm_size(comm, &ranks) != MPI_SUCCESS)
    return HaloStatus::mpi_failure;

  const auto expected = partition_z(slab.global_nz, rank, ranks, slab.periodic);
  const bool dimensions_valid = nx >= 2 && ny >= 2 && nx <= INT_MAX / 5 / ny;
  const std::size_t plane = dimensions_valid
      ? static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) : 0;
  const int local_valid = dimensions_valid &&
      tag >= 0 && tag <= 32767 && expected.ok &&
      slab.rank == rank && slab.ranks == ranks &&
      slab.begin == expected.slab.begin && slab.count == expected.slab.count &&
      slab.lower == expected.slab.lower && slab.upper == expected.slab.upper &&
      lower_face.size() == plane && upper_face.size() == plane;
  int all_valid = 0;
  {
    ScopedTiming measured(timing ? &timing->collectives : nullptr);
    if (MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, comm) !=
        MPI_SUCCESS) return HaloStatus::mpi_failure;
  }
  if (!all_valid) return HaloStatus::invalid_configuration;
  if (ranks == 1) {
    if (slab.periodic) lower_face = upper_face;
    return HaloStatus::ok;
  }

  std::vector<Real> send(5 * plane), receive(5 * plane);
  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    for (std::size_t c = 0; c < plane; ++c) {
      const auto f = upper_face[c];
      send[5 * c + 0] = f.D;
      send[5 * c + 1] = f.Sx;
      send[5 * c + 2] = f.Sy;
      send[5 * c + 3] = f.Sz;
      send[5 * c + 4] = f.tau;
    }
  }
  const int source = slab.lower < 0 ? MPI_PROC_NULL : slab.lower;
  const int destination = slab.upper < 0 ? MPI_PROC_NULL : slab.upper;
  {
    ScopedTiming measured(timing ? &timing->mpi_exchange : nullptr);
    if (MPI_Sendrecv(send.data(), static_cast<int>(send.size()), MPI_DOUBLE,
                     destination, tag, receive.data(),
                     static_cast<int>(receive.size()), MPI_DOUBLE,
                     source, tag, comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
      return HaloStatus::mpi_failure;
  }
  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    if (source != MPI_PROC_NULL)
      for (std::size_t c = 0; c < plane; ++c)
        lower_face[c] = {receive[5 * c + 0], receive[5 * c + 1],
                         receive[5 * c + 2], receive[5 * c + 3],
                         receive[5 * c + 4]};
  }
  return HaloStatus::ok;
}

}  // namespace lich::distributed
