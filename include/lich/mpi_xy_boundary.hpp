#pragma once

#include <lich/solver3d.hpp>
#include <lich/mpi_timing.hpp>

#include <climits>
#include <cstddef>

namespace lich::distributed {

enum class BoundaryStatus { ok, invalid_configuration };

inline BoundaryStatus fill_xy_ghosts(
    solver3d::CellView view, int nx, int ny, int local_nz,
    solver3d::Boundary x_lower, solver3d::Boundary x_upper,
    solver3d::Boundary y_lower, solver3d::Boundary y_upper,
    Timing* timing = nullptr) {
  const auto valid = [](solver3d::Boundary b) {
    return b == solver3d::Boundary::periodic ||
           b == solver3d::Boundary::outflow ||
           b == solver3d::Boundary::reflecting;
  };
  if (nx < 2 || ny < 2 || local_nz < 2 ||
      nx > INT_MAX - 2 || ny > INT_MAX - 2 ||
      local_nz > INT_MAX - 4 ||
      (local_nz + 4) > INT_MAX / ny ||
      (local_nz + 4) > INT_MAX / (nx + 2) ||
      !valid(x_lower) || !valid(x_upper) ||
      !valid(y_lower) || !valid(y_upper) ||
      (x_lower == solver3d::Boundary::periodic) !=
          (x_upper == solver3d::Boundary::periodic) ||
      (y_lower == solver3d::Boundary::periodic) !=
          (y_upper == solver3d::Boundary::periodic) ||
      view.extent(0) != static_cast<std::size_t>(local_nz + 4) ||
      view.extent(1) != static_cast<std::size_t>(ny + 2) ||
      view.extent(2) != static_cast<std::size_t>(nx + 2))
    return BoundaryStatus::invalid_configuration;

  const bool px = x_lower == solver3d::Boundary::periodic;
  const bool py = y_lower == solver3d::Boundary::periodic;
  const bool rx = x_lower == solver3d::Boundary::reflecting;
  const bool rx_upper = x_upper == solver3d::Boundary::reflecting;
  const bool ry = y_lower == solver3d::Boundary::reflecting;
  const bool ry_upper = y_upper == solver3d::Boundary::reflecting;
  const int nz = local_nz + 4;
  {
  ScopedTiming measured(timing ? &timing->physics : nullptr);
  Kokkos::parallel_for(
      "mpi_boundary_x", Kokkos::RangePolicy<ExecutionSpace>(0, nz * ny),
      KOKKOS_LAMBDA(int flat) {
        const int k = flat / ny;
        const int j = flat % ny + 1;
        const auto lower = view(k, j, px ? nx : 1);
        const auto upper = view(k, j, px ? 1 : nx);
        view(k, j, 0) = rx ? solver3d::flip_normal(lower, 0) : lower;
        view(k, j, nx + 1) = rx_upper
            ? solver3d::flip_normal(upper, 0) : upper;
      });
  }
  {
    ScopedTiming measured(timing ? &timing->synchronization : nullptr);
    Kokkos::fence();
  }
  {
  ScopedTiming measured(timing ? &timing->physics : nullptr);
  Kokkos::parallel_for(
      "mpi_boundary_y", Kokkos::RangePolicy<ExecutionSpace>(0, nz * (nx + 2)),
      KOKKOS_LAMBDA(int flat) {
        const int k = flat / (nx + 2);
        const int i = flat % (nx + 2);
        const auto lower = view(k, py ? ny : 1, i);
        const auto upper = view(k, py ? 1 : ny, i);
        view(k, 0, i) = ry ? solver3d::flip_normal(lower, 1) : lower;
        view(k, ny + 1, i) = ry_upper
            ? solver3d::flip_normal(upper, 1) : upper;
      });
  }
  {
    ScopedTiming measured(timing ? &timing->synchronization : nullptr);
    Kokkos::fence();
  }
  return BoundaryStatus::ok;
}

}  // namespace lich::distributed
