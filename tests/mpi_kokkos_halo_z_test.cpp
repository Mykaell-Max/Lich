#include <lich/mpi_kokkos_halo_z.hpp>

#include <mpi.h>

#include <array>
#include <iostream>

namespace {

using lich::srhd::Conserved;
using lich::distributed::Slab;
using lich::solver3d::Boundary;
constexpr int nx = 5, ny = 3;
constexpr Conserved sentinel{-99, -99, -99, -99, -99};

Conserved value(int global_k, int j, int i, int generation) {
  const lich::Real base = 1.0 + generation * 1000000 +
                          global_k * 1000 + j * 100 + i;
  return {base, base + 1, base + 2, base + 3, base + 4};
}

bool equal(Conserved a, Conserved b) {
  return a.D == b.D && a.Sx == b.Sx && a.Sy == b.Sy &&
         a.Sz == b.Sz && a.tau == b.tau;
}

Conserved expected(int global_k, int j, int i, int generation,
                   int global_nz, bool periodic) {
  if (periodic)
    return value((global_k % global_nz + global_nz) % global_nz,
                 j, i, generation);
  if (global_k < 0) {
    auto reflected = value(-global_k - 1, j, i, generation);
    reflected.Sz = -reflected.Sz;
    return reflected;
  }
  return value(global_k >= global_nz ? global_nz - 1 : global_k,
               j, i, generation);
}

bool fixture(int global_nz, Slab slab, bool periodic, int generation) {
  lich::solver3d::CellView view("mpi_z_halo_view", slab.count + 4,
                                ny + 2, nx + 2);
  auto host = Kokkos::create_mirror(view);
  for (int k = 0; k < slab.count + 4; ++k)
    for (int j = 0; j < ny + 2; ++j)
      for (int i = 0; i < nx + 2; ++i)
        host(k, j, i) = sentinel;
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        host(k + 2, j + 1, i + 1) =
            value(slab.begin + k, j, i, generation);
  Kokkos::deep_copy(view, host);
  const auto lo = periodic ? Boundary::periodic : Boundary::reflecting;
  const auto hi = periodic ? Boundary::periodic : Boundary::outflow;
  if (lich::distributed::exchange_z_view_halos(
          view, nx, ny, slab, lo, hi, MPI_COMM_WORLD,
          600 + generation * 10) != lich::distributed::HaloStatus::ok)
    return false;
  Kokkos::deep_copy(host, view);
  for (int k = 0; k < slab.count + 4; ++k)
    for (int j = 0; j < ny + 2; ++j)
      for (int i = 0; i < nx + 2; ++i) {
        const auto want = i == 0 || i == nx + 1 || j == 0 || j == ny + 1
            ? sentinel
            : expected(slab.begin + k - 2, j - 1, i - 1,
                       generation, global_nz, periodic);
        if (!equal(host(k, j, i), want)) return false;
      }
  return true;
}

bool invalid_fixture(Slab slab) {
  lich::solver3d::CellView bad("invalid_mpi_z_view", slab.count + 4,
                               ny + 2, nx + 2 +
                                   (slab.rank == slab.ranks - 1 ? 1 : 0));
  return lich::distributed::exchange_z_view_halos(
             bad, nx, ny, slab, Boundary::periodic,
             Boundary::periodic, MPI_COMM_WORLD, 630) ==
         lich::distributed::HaloStatus::invalid_configuration;
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  std::array<int, 3> local{1, 1, 1};
  for (int global_nz : {64, 65}) {
    const auto periodic = lich::distributed::partition_z(global_nz, rank,
                                                          ranks, true).slab;
    const auto physical = lich::distributed::partition_z(global_nz, rank,
                                                          ranks, false).slab;
    for (int generation : {0, 1}) {
      local[0] &= fixture(global_nz, periodic, true, generation);
      local[1] &= fixture(global_nz, physical, false, generation);
    }
  }
  const auto invalid = lich::distributed::partition_z(65, rank,
                                                       ranks, true).slab;
  local[2] &= invalid_fixture(invalid);
  std::array<int, 3> global{};
  MPI_Allreduce(local.data(), global.data(), 3, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  const bool ok = global[0] && global[1] && global[2];
  if (rank == 0)
    std::cout << "M6 U07 kokkos_z_halo ranks=" << ranks
              << " depths=64,65 generations=2 periodic="
              << (global[0] ? "PASS" : "FAIL") << " physical="
              << (global[1] ? "PASS" : "FAIL") << " invalid="
              << (global[2] ? "PASS" : "FAIL")
              << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
