#include <lich/mpi_face_physics_z.hpp>
#include <lich/mpi_step_control.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

using lich::Real;
using lich::distributed::Slab;
using lich::solver3d::Boundary;
using lich::solver3d::VelocityReconstruction;
constexpr int nx = 5, ny = 4;
constexpr lich::srhd::GammaLaw eos{5.0 / 3.0};

lich::srhd::Primitive primitive_at(Real z, bool linear, int stage) {
  return {1.0 + (linear ? 0.001 * z : 0.0),
          0.08, -0.03, 0.14,
          0.6 + 0.01 * stage + (linear ? 0.0005 * z : 0.0)};
}

Real scaled(Real a, Real b) {
  return std::abs(a - b) / std::max({Real(1), std::abs(a), std::abs(b)});
}

Real error(lich::srhd::Conserved a, lich::srhd::Conserved b) {
  return std::max({scaled(a.D, b.D), scaled(a.Sx, b.Sx),
                   scaled(a.Sy, b.Sy), scaled(a.Sz, b.Sz),
                   scaled(a.tau, b.tau)});
}

struct Check {
  bool ok = true;
  Real max_error = 0;
};

Check fixture(Slab slab, bool linear, VelocityReconstruction mode, int stage) {
  const std::size_t plane = nx * ny;
  std::vector<lich::srhd::Conserved> cells(
      static_cast<std::size_t>(slab.count + 4) * plane);
  for (int k = 0; k < slab.count; ++k)
    for (std::size_t c = 0; c < plane; ++c) {
      const auto converted = lich::srhd::to_conserved(
          primitive_at(slab.begin + k + 0.5, linear, stage), eos);
      if (converted.status != lich::srhd::Status::ok) return {false, 0};
      cells[static_cast<std::size_t>(k + 2) * plane + c] = converted.value;
    }
  const auto boundary = slab.periodic ? Boundary::periodic : Boundary::outflow;
  if (lich::distributed::exchange_z_halos(cells, nx, ny, slab, boundary,
                                          boundary, MPI_COMM_WORLD,
                                          300 + stage * 10) !=
      lich::distributed::HaloStatus::ok) return {false, 0};
  auto owned = lich::distributed::compute_owned_z_face(
      cells, nx, ny, slab, eos, mode, stage);
  const auto vote = lich::distributed::collective_failure(owned.failure,
                                                          MPI_COMM_WORLD);
  if (vote.status != lich::distributed::ControlStatus::ok || vote.rank >= 0)
    return {false, 0};
  const lich::srhd::Conserved sentinel{-99, -99, -99, -99, -99};
  std::vector<lich::srhd::Conserved> lower(plane, sentinel);
  if (lich::distributed::exchange_owned_z_flux(
          lower, owned.upper, nx, ny, slab, MPI_COMM_WORLD,
          400 + stage) != lich::distributed::HaloStatus::ok)
    return {false, 0};
  Check result{};
  result.ok = owned.has_face == (slab.upper >= 0);
  const int upper_coordinate = slab.periodic
      ? (slab.begin + slab.count) % slab.global_nz
      : slab.begin + slab.count;
  const auto upper_reference = lich::srhd::physical_flux(
      primitive_at(upper_coordinate, linear, stage), eos, 2);
  const auto lower_reference = lich::srhd::physical_flux(
      primitive_at(slab.begin, linear, stage), eos, 2);
  result.ok &= upper_reference.status == lich::srhd::Status::ok &&
               lower_reference.status == lich::srhd::Status::ok;
  if (!result.ok) return result;
  for (std::size_t c = 0; c < plane; ++c) {
    if (owned.has_face)
      result.max_error = std::max(result.max_error,
                                  error(owned.upper[c], upper_reference.value));
    if (slab.lower >= 0)
      result.max_error = std::max(result.max_error,
                                  error(lower[c], lower_reference.value));
    else
      result.ok &= error(lower[c], sentinel) == 0;
  }
  result.ok &= result.max_error <= 1e-12;
  return result;
}

bool rejected_face_fixture(Slab slab) {
  const std::size_t plane = nx * ny;
  std::vector<lich::srhd::Conserved> cells(
      static_cast<std::size_t>(slab.count + 4) * plane);
  const auto state = lich::srhd::to_conserved(primitive_at(0, false, 1), eos);
  if (state.status != lich::srhd::Status::ok) return false;
  for (int k = 2; k < slab.count + 2; ++k)
    for (std::size_t c = 0; c < plane; ++c)
      cells[static_cast<std::size_t>(k) * plane + c] = state.value;
  if (lich::distributed::exchange_z_halos(
          cells, nx, ny, slab, Boundary::periodic, Boundary::periodic,
          MPI_COMM_WORLD, 500) != lich::distributed::HaloStatus::ok)
    return false;
  if (slab.rank == 0)
    cells[static_cast<std::size_t>(slab.count + 3) * plane] = {};
  const auto owned = lich::distributed::compute_owned_z_face(
      cells, nx, ny, slab, eos,
      VelocityReconstruction::spatial_four_velocity, 1);
  const auto vote = lich::distributed::collective_failure(owned.failure,
                                                          MPI_COMM_WORLD);
  const int owner_face_k = lich::distributed::partition_z(
      slab.global_nz, 0, slab.ranks, true).slab.count % slab.global_nz;
  return vote.status == lich::distributed::ControlStatus::ok &&
         vote.rank == 0 &&
         vote.failure.status == lich::solver3d::Status::physics_failure &&
         vote.failure.stage == 1 && vote.failure.axis == 2 &&
         vote.failure.i == 0 && vote.failure.j == 0 &&
         vote.failure.k == owner_face_k;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  Check local{};
  for (int global_nz : {64, 65})
    for (bool linear : {false, true}) {
      if (linear) {
        const auto slab = lich::distributed::partition_z(global_nz, rank,
                                                          ranks, false).slab;
        for (auto mode : {VelocityReconstruction::primitive_velocity,
                          VelocityReconstruction::spatial_four_velocity})
          for (int stage : {0, 1}) {
            const auto checked = fixture(slab, true, mode, stage);
            local.ok &= checked.ok;
            local.max_error = std::max(local.max_error, checked.max_error);
          }
      } else {
        const auto slab = lich::distributed::partition_z(global_nz, rank,
                                                          ranks, true).slab;
        for (auto mode : {VelocityReconstruction::primitive_velocity,
                          VelocityReconstruction::spatial_four_velocity})
          for (int stage : {0, 1}) {
            const auto checked = fixture(slab, false, mode, stage);
            local.ok &= checked.ok;
            local.max_error = std::max(local.max_error, checked.max_error);
          }
      }
    }
  const auto slab = lich::distributed::partition_z(65, rank, ranks, true).slab;
  local.ok &= rejected_face_fixture(slab);
  int all_ok = 0;
  Real max_error = 0;
  const int local_ok = local.ok;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local.max_error, &max_error, 1, MPI_DOUBLE, MPI_MAX,
                MPI_COMM_WORLD);
  if (rank == 0)
    std::cout << "M6 U07 numerical_z_face ranks=" << ranks
              << " depths=64,65 modes=2 stages=2 max_scaled_error="
              << max_error << " limit=1e-12 result="
              << (all_ok ? "PASS" : "FAIL") << '\n';
  MPI_Finalize();
  return all_ok ? 0 : 1;
}
