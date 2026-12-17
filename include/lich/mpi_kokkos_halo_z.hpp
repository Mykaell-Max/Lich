#pragma once

#include <lich/mpi_halo_z.hpp>

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <initializer_list>
#include <vector>

namespace lich::distributed {

// Stage-consistent host-staged halo transfer for a [z][y][x] Kokkos View.
// Only interior x/y cells in the four z halo planes are published back.
inline HaloStatus exchange_z_view_halos(
    solver3d::CellView view, int nx, int ny, Slab slab,
    solver3d::Boundary lower_boundary,
    solver3d::Boundary upper_boundary,
    MPI_Comm comm, int tag_base = 600, Timing* timing = nullptr) {
  int rank = -1, ranks = 0;
  if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS ||
      MPI_Comm_size(comm, &ranks) != MPI_SUCCESS)
    return HaloStatus::mpi_failure;
  const auto expected = partition_z(slab.global_nz, rank, ranks, slab.periodic);
  const bool valid_boundary =
      (lower_boundary == solver3d::Boundary::periodic ||
       lower_boundary == solver3d::Boundary::outflow ||
       lower_boundary == solver3d::Boundary::reflecting) &&
      (upper_boundary == solver3d::Boundary::periodic ||
       upper_boundary == solver3d::Boundary::outflow ||
       upper_boundary == solver3d::Boundary::reflecting) &&
      ((lower_boundary == solver3d::Boundary::periodic) ==
       (upper_boundary == solver3d::Boundary::periodic)) &&
      slab.periodic == (lower_boundary == solver3d::Boundary::periodic);
  const int local_valid = nx >= 2 && ny >= 2 &&
      nx <= INT_MAX / 10 / ny && slab.count <= INT_MAX - 4 &&
      tag_base >= 0 && tag_base < 32767 && valid_boundary && expected.ok &&
      slab.rank == rank && slab.ranks == ranks &&
      slab.begin == expected.slab.begin &&
      slab.count == expected.slab.count &&
      slab.lower == expected.slab.lower &&
      slab.upper == expected.slab.upper &&
      view.extent(0) == static_cast<std::size_t>(slab.count + 4) &&
      view.extent(1) == static_cast<std::size_t>(ny + 2) &&
      view.extent(2) == static_cast<std::size_t>(nx + 2);
  int all_valid = 0;
  {
    ScopedTiming measured(timing ? &timing->collectives : nullptr);
    if (MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, comm) !=
        MPI_SUCCESS) return HaloStatus::mpi_failure;
  }
  if (!all_valid) return HaloStatus::invalid_configuration;

  {
    ScopedTiming measured(timing ? &timing->synchronization : nullptr);
    Kokkos::fence();
  }
  auto host = [&] {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    auto mirror = Kokkos::create_mirror(view);
    Kokkos::deep_copy(mirror, view);
    return mirror;
  }();
  const std::size_t plane = static_cast<std::size_t>(nx) * ny;
  std::vector<srhd::Conserved> wire(
      static_cast<std::size_t>(slab.count + 4) * plane);
  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    for (int k = 0; k < slab.count + 4; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          wire[(static_cast<std::size_t>(k) * ny + j) * nx + i] =
              host(k, j + 1, i + 1);
  }
  const auto status = exchange_z_halos(wire, nx, ny, slab,
                                       lower_boundary, upper_boundary,
                                       comm, tag_base, timing);
  if (status != HaloStatus::ok) return status;
  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    for (int k : {0, 1, slab.count + 2, slab.count + 3})
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          host(k, j + 1, i + 1) =
              wire[(static_cast<std::size_t>(k) * ny + j) * nx + i];
    Kokkos::deep_copy(view, host);
  }
  {
    ScopedTiming measured(timing ? &timing->synchronization : nullptr);
    Kokkos::fence();
  }
  return HaloStatus::ok;
}

}  // namespace lich::distributed
