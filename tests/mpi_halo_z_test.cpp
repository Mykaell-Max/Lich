#include <lich/mpi_halo_z.hpp>
#include <lich/mpi_face_z.hpp>

#include <mpi.h>

#include <array>
#include <iostream>
#include <vector>

namespace {
using lich::Real;
using lich::srhd::Conserved;
using lich::distributed::HaloStatus;
using lich::distributed::Slab;
using lich::solver3d::Boundary;

constexpr int nx = 5, ny = 3;

Conserved value(int global_k, int j, int i, int generation) {
  const Real base = 1.0 + generation * 1000000 + global_k * 1000 + j * 100 + i;
  return {base, base + 1, base + 2, base + 3, base + 4};
}

bool equal(Conserved a, Conserved b) {
  return a.D == b.D && a.Sx == b.Sx && a.Sy == b.Sy &&
         a.Sz == b.Sz && a.tau == b.tau;
}

Conserved expected_ghost(int global_k, int j, int i, int generation,
                         int global_nz, bool periodic, bool lower) {
  if (periodic)
    return value((global_k % global_nz + global_nz) % global_nz,
                 j, i, generation);
  if (global_k < 0) {
    auto u = value(lower ? -global_k - 1 : 0, j, i, generation);
    u.Sz = -u.Sz;
    return u;
  }
  return value(global_k >= global_nz ? global_nz - 1 : global_k,
               j, i, generation);
}

bool fixture(int global_nz, Slab slab, bool periodic, int generation) {
  const std::size_t plane = nx * ny;
  std::vector<Conserved> cells(static_cast<std::size_t>(slab.count + 4) * plane,
                               {-99, -99, -99, -99, -99});
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i)
      cells[static_cast<std::size_t>(k + 2) * plane + j * nx + i] =
          value(slab.begin + k, j, i, generation);
  const Boundary lo = periodic ? Boundary::periodic : Boundary::reflecting;
  const Boundary hi = periodic ? Boundary::periodic : Boundary::outflow;
  if (lich::distributed::exchange_z_halos(cells, nx, ny, slab, lo, hi,
                                          MPI_COMM_WORLD, 100 + generation * 10) !=
      HaloStatus::ok) return false;
  for (int k = 0; k < slab.count + 4; ++k)
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
      const int global_k = slab.begin + k - 2;
      Conserved expected{};
      if (k >= 2 && k < slab.count + 2) {
        expected = value(global_k, j, i, generation);
      } else if (global_k < 0) {
        expected = expected_ghost(global_k, j, i, generation,
                                  global_nz, periodic, true);
      } else {
        expected = expected_ghost(global_k, j, i, generation,
                                  global_nz, periodic, false);
      }
      if (!equal(cells[static_cast<std::size_t>(k) * plane + j * nx + i],
                 expected)) return false;
    }
  return true;
}

bool partition_fixture(int global_nz, int rank, int ranks, bool periodic) {
  const auto actual = lich::distributed::partition_z(global_nz, rank, ranks, periodic);
  if (!actual.ok) return false;
  const auto& s = actual.slab;
  const int quotient = global_nz / ranks;
  const int remainder = global_nz % ranks;
  const int expected_count = quotient + (rank < remainder ? 1 : 0);
  const int expected_begin = rank * quotient + (rank < remainder ? rank : remainder);
  if (s.begin != expected_begin || s.count != expected_count ||
      s.lower != (rank == 0 ? (periodic ? ranks - 1 : -1) : rank - 1) ||
      s.upper != (rank == ranks - 1 ? (periodic ? 0 : -1) : rank + 1))
    return false;
  std::array<int, 2> local{s.begin, s.count};
  std::vector<int> all(static_cast<std::size_t>(ranks) * 2);
  if (MPI_Allgather(local.data(), 2, MPI_INT, all.data(), 2, MPI_INT,
                    MPI_COMM_WORLD) != MPI_SUCCESS) return false;
  int next = 0;
  for (int r = 0; r < ranks; ++r) {
    if (all[2 * r] != next || all[2 * r + 1] < 2) return false;
    next += all[2 * r + 1];
  }
  return next == global_nz;
}

// The expected flux is indexed by the global face coordinate; no numerical
// Riemann calculation is needed to test ownership and exact transport.
Conserved face_value(int global_face, int j, int i, int generation) {
  const Real base = 1.0 + generation * 1000000 +
                    global_face * 1000 + j * 100 + i;
  return {base + 0.125, base + 0.25, base + 0.375,
          base + 0.5, base + 0.625};
}

bool face_fixture(int global_nz, Slab slab, bool periodic, int generation) {
  const std::size_t plane = nx * ny;
  const Conserved sentinel{-99, -99, -99, -99, -99};
  std::vector<Conserved> lower(plane, sentinel), upper(plane);
  const int upper_coordinate = periodic
      ? (slab.begin + slab.count) % global_nz : slab.begin + slab.count;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      upper[static_cast<std::size_t>(j * nx + i)] =
          face_value(upper_coordinate, j, i, generation);
  const auto original_upper = upper;
  if (lich::distributed::exchange_owned_z_flux(
          lower, upper, nx, ny, slab, MPI_COMM_WORLD, 200 + generation) !=
      HaloStatus::ok) return false;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(j * nx + i);
      const Conserved expected_lower = slab.lower < 0 ? sentinel :
          face_value(slab.begin, j, i, generation);
      if (!equal(lower[c], expected_lower) ||
          !equal(upper[c], original_upper[c])) return false;
    }
  return true;
}

bool invalid_face_fixture(Slab slab) {
  std::vector<Conserved> lower(nx * ny, {-99, -99, -99, -99, -99});
  const std::vector<Conserved> upper(nx * ny, {1, 2, 3, 4, 5});
  if (slab.rank == slab.ranks - 1) lower.pop_back();
  const auto before = lower;
  const auto result = lich::distributed::exchange_owned_z_flux(
      lower, upper, nx, ny, slab, MPI_COMM_WORLD, 205);
  if (result != HaloStatus::invalid_configuration || lower.size() != before.size())
    return false;
  for (std::size_t c = 0; c < lower.size(); ++c)
    if (!equal(lower[c], before[c])) return false;
  return true;
}
}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  bool partition_ok = (ranks == 1 || ranks == 2 || ranks == 4) &&
                      !lich::distributed::partition_z(3, 0, 2, false).ok;
  bool periodic_ok = true, physical_ok = true, face_ok = true;
  for (int global_nz : {64, 65}) {
    for (bool periodic : {false, true}) {
      const auto partition = lich::distributed::partition_z(
          global_nz, rank, ranks, periodic);
      partition_ok &= partition_fixture(global_nz, rank, ranks, periodic);
      if (periodic) {
        periodic_ok &= fixture(global_nz, partition.slab, true, 0);
        periodic_ok &= fixture(global_nz, partition.slab, true, 1);
      } else {
        physical_ok &= fixture(global_nz, partition.slab, false, 0);
        physical_ok &= fixture(global_nz, partition.slab, false, 1);
      }
      face_ok &= face_fixture(global_nz, partition.slab, periodic, 0);
      face_ok &= face_fixture(global_nz, partition.slab, periodic, 1);
    }
  }
  const auto invalid_slab = lich::distributed::partition_z(65, rank, ranks, true);
  const bool invalid_face_ok = invalid_face_fixture(invalid_slab.slab);
  std::array<int, 5> local{partition_ok, periodic_ok, physical_ok,
                           face_ok, invalid_face_ok};
  std::array<int, 5> global{};
  MPI_Allreduce(local.data(), global.data(), 5, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  const bool ok = global[0] && global[1] && global[2] && global[3] && global[4];
  if (rank == 0)
    std::cout << "M6 U07 z_halo ranks=" << ranks
              << " depths=64,65 generations=2 partition="
              << (global[0] ? "PASS" : "FAIL") << " periodic="
              << (global[1] ? "PASS" : "FAIL") << " physical="
              << (global[2] ? "PASS" : "FAIL")
              << " shared_face=" << (global[3] ? "PASS" : "FAIL")
              << " invalid_face=" << (global[4] ? "PASS" : "FAIL")
              << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  MPI_Finalize();
  return ok ? 0 : 1;
}
