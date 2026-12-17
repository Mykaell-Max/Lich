#pragma once

#include <lich/partition_z.hpp>
#include <lich/solver3d.hpp>
#include <lich/mpi_timing.hpp>

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace lich::distributed {

static_assert(std::is_same_v<Real, double>, "MPI_DOUBLE requires Lich FP64 Real");

enum class HaloStatus { ok, invalid_configuration, mpi_failure };

// Flatten two complete z planes into an explicit FP64 wire representation.
inline std::vector<Real> pack_planes(const std::vector<srhd::Conserved>& cells,
                                     std::size_t plane_cells, int first) {
  std::vector<Real> packed(10 * plane_cells);
  for (std::size_t cell = 0; cell < 2 * plane_cells; ++cell) {
    const auto u = cells[static_cast<std::size_t>(first) * plane_cells + cell];
    packed[5 * cell + 0] = u.D;
    packed[5 * cell + 1] = u.Sx;
    packed[5 * cell + 2] = u.Sy;
    packed[5 * cell + 3] = u.Sz;
    packed[5 * cell + 4] = u.tau;
  }
  return packed;
}

inline void unpack_planes(std::vector<srhd::Conserved>& cells,
                          std::size_t plane_cells, int first,
                          const std::vector<Real>& packed) {
  for (std::size_t cell = 0; cell < 2 * plane_cells; ++cell) {
    cells[static_cast<std::size_t>(first) * plane_cells + cell] =
        {packed[5 * cell + 0], packed[5 * cell + 1], packed[5 * cell + 2],
         packed[5 * cell + 3], packed[5 * cell + 4]};
  }
}

inline srhd::Conserved boundary_copy(srhd::Conserved u,
                                     solver3d::Boundary boundary) {
  if (boundary == solver3d::Boundary::reflecting) u.Sz = -u.Sz;
  return u;
}

// Interior z planes occupy [2, count+1]. MPI_PROC_NULL is used only at
// physical global boundaries; Kokkos device Views will stage through these
// host buffers in the later solver adapter.
inline HaloStatus exchange_z_halos(std::vector<srhd::Conserved>& cells,
                                    int nx, int ny, Slab slab,
                                    solver3d::Boundary lower_boundary,
                                    solver3d::Boundary upper_boundary,
                                    MPI_Comm comm, int tag_base = 100,
                                    Timing* timing = nullptr) {
  const auto valid_boundary = [](solver3d::Boundary b) {
    return b == solver3d::Boundary::periodic ||
           b == solver3d::Boundary::outflow ||
           b == solver3d::Boundary::reflecting;
  };
  if (nx < 2 || ny < 2 || slab.count < 2 || slab.global_nz < 2 ||
      slab.ranks < 1 || slab.rank < 0 || slab.rank >= slab.ranks ||
      tag_base < 0 || tag_base >= INT_MAX ||
      !valid_boundary(lower_boundary) || !valid_boundary(upper_boundary) ||
      (lower_boundary == solver3d::Boundary::periodic) !=
          (upper_boundary == solver3d::Boundary::periodic) ||
      slab.periodic != (lower_boundary == solver3d::Boundary::periodic))
    return HaloStatus::invalid_configuration;
  const auto expected = partition_z(slab.global_nz, slab.rank, slab.ranks,
                                     slab.periodic);
  if (!expected.ok || expected.slab.begin != slab.begin ||
      expected.slab.count != slab.count || expected.slab.lower != slab.lower ||
      expected.slab.upper != slab.upper) return HaloStatus::invalid_configuration;
  const std::size_t plane_cells = static_cast<std::size_t>(nx) * ny;
  if (plane_cells > static_cast<std::size_t>(INT_MAX) / 10 ||
      cells.size() != static_cast<std::size_t>(slab.count + 4) * plane_cells)
    return HaloStatus::invalid_configuration;
  int comm_rank = -1, comm_size = 0;
  if (MPI_Comm_rank(comm, &comm_rank) != MPI_SUCCESS ||
      MPI_Comm_size(comm, &comm_size) != MPI_SUCCESS)
    return HaloStatus::mpi_failure;
  if (comm_rank != slab.rank || comm_size != slab.ranks)
    return HaloStatus::invalid_configuration;

  const int lower = slab.lower < 0 ? MPI_PROC_NULL : slab.lower;
  const int upper = slab.upper < 0 ? MPI_PROC_NULL : slab.upper;
  const int wire_count = static_cast<int>(10 * plane_cells);
  std::vector<Real> first, last;
  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    first = pack_planes(cells, plane_cells, 2);
    last = pack_planes(cells, plane_cells, slab.count);
  }
  std::vector<Real> received_upper(wire_count), received_lower(wire_count);
  {
    ScopedTiming measured(timing ? &timing->mpi_exchange : nullptr);
    if (MPI_Sendrecv(first.data(), wire_count, MPI_DOUBLE, lower, tag_base,
                     received_upper.data(), wire_count, MPI_DOUBLE, upper,
                     tag_base, comm, MPI_STATUS_IGNORE) != MPI_SUCCESS ||
        MPI_Sendrecv(last.data(), wire_count, MPI_DOUBLE, upper, tag_base + 1,
                     received_lower.data(), wire_count, MPI_DOUBLE, lower,
                     tag_base + 1, comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
      return HaloStatus::mpi_failure;
  }

  {
    ScopedTiming measured(timing ? &timing->halo_staging : nullptr);
    if (upper != MPI_PROC_NULL) {
      unpack_planes(cells, plane_cells, slab.count + 2, received_upper);
    } else {
      for (std::size_t c = 0; c < plane_cells; ++c) {
        const auto inner = cells[static_cast<std::size_t>(slab.count + 1) * plane_cells + c];
        const auto next = cells[static_cast<std::size_t>(slab.count) * plane_cells + c];
        cells[static_cast<std::size_t>(slab.count + 2) * plane_cells + c] =
            boundary_copy(inner, upper_boundary);
        cells[static_cast<std::size_t>(slab.count + 3) * plane_cells + c] =
            boundary_copy(upper_boundary == solver3d::Boundary::reflecting ? next : inner,
                          upper_boundary);
      }
    }
    if (lower != MPI_PROC_NULL) {
      unpack_planes(cells, plane_cells, 0, received_lower);
    } else {
      for (std::size_t c = 0; c < plane_cells; ++c) {
        const auto inner = cells[2 * plane_cells + c];
        const auto next = cells[3 * plane_cells + c];
        cells[plane_cells + c] = boundary_copy(inner, lower_boundary);
        cells[c] = boundary_copy(
            lower_boundary == solver3d::Boundary::reflecting ? next : inner,
            lower_boundary);
      }
    }
  }
  return HaloStatus::ok;
}

}  // namespace lich::distributed
