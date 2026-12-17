#include <lich/mpi_hdf5_checkpoint.hpp>

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#ifndef LICH_SOURCE_REVISION
#define LICH_SOURCE_REVISION "unversioned"
#endif

namespace {

using lich::distributed::checkpoint::Metadata;
using lich::distributed::checkpoint::Status;
using lich::distributed::checkpoint::TransferObservation;
using lich::srhd::Conserved;
constexpr int nx = 7, ny = 5, nz = 65;

bool same(Conserved a, Conserved b) {
  return std::bit_cast<std::uint64_t>(a.D) ==
             std::bit_cast<std::uint64_t>(b.D) &&
         std::bit_cast<std::uint64_t>(a.Sx) ==
             std::bit_cast<std::uint64_t>(b.Sx) &&
         std::bit_cast<std::uint64_t>(a.Sy) ==
             std::bit_cast<std::uint64_t>(b.Sy) &&
         std::bit_cast<std::uint64_t>(a.Sz) ==
             std::bit_cast<std::uint64_t>(b.Sz) &&
         std::bit_cast<std::uint64_t>(a.tau) ==
             std::bit_cast<std::uint64_t>(b.tau);
}

bool collective(TransferObservation observed) {
  return observed.queried &&
      (observed.actual_mode == H5D_MPIO_CONTIGUOUS_COLLECTIVE ||
       observed.actual_mode == H5D_MPIO_CHUNK_COLLECTIVE) &&
      observed.local_no_collective_cause == 0 &&
      observed.global_no_collective_cause == 0;
}

std::vector<Conserved> initial(lich::distributed::Slab slab) {
  std::vector<Conserved> result(static_cast<std::size_t>(slab.count) * nx * ny);
  const lich::srhd::GammaLaw eos{5.0 / 3.0};
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const std::size_t index =
            (static_cast<std::size_t>(k) * ny + j) * nx + i;
        const double rho = 1 + 0.001 * (slab.begin + k) +
                           0.0001 * j + 0.00001 * i;
        const auto converted = lich::srhd::to_conserved(
            {rho, 0.12, -0.08, 0.05, 0.3}, eos);
        if (converted.status != lich::srhd::Status::ok) return {};
        result[index] = converted.value;
      }
  return result;
}

Metadata metadata(int ranks) {
  Metadata result{};
  result.nx = nx;
  result.ny = ny;
  result.nz = nz;
  result.domain = {0, 1, 0, 1, 0, 1};
  result.gamma = 5.0 / 3.0;
  result.time = 0.125;
  result.reconstruction = 0;
  result.accepted_steps = 17;
  result.writer_ranks = ranks;
  result.boundaries = {0, 0, 0, 0, 1, 1};
  result.revision = LICH_SOURCE_REVISION;
  result.backend = "OpenMP";
  return result;
}

bool remove_metadata_text(const std::string& path, MPI_Comm comm) {
  hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  if (!lich::distributed::checkpoint::detail::all(access >= 0, comm))
    return false;
  const bool access_ok = H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0;
  if (!lich::distributed::checkpoint::detail::all(access_ok, comm)) {
    H5Pclose(access);
    return false;
  }
  hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, access);
  H5Pclose(access);
  if (!lich::distributed::checkpoint::detail::all(file >= 0, comm))
    return false;
  const bool deleted = H5Ldelete(file, "/metadata_text", H5P_DEFAULT) >= 0;
  const bool all_deleted =
      lich::distributed::checkpoint::detail::all(deleted, comm);
  const bool closed = H5Fclose(file) >= 0;
  return all_deleted &&
         lich::distributed::checkpoint::detail::all(closed, comm);
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const std::string path = argc == 2 ? argv[1] : "";
  const auto partition = lich::distributed::partition_z(nz, rank, ranks, false);
  bool ready = partition.ok && !path.empty();
  ready = lich::distributed::checkpoint::detail::all(ready, MPI_COMM_WORLD);
  bool roundtrip = false, mismatch = false, missing = false, mode_ok = false;
  std::array<int, 2> mode_min{}, mode_max{};
  if (ready) {
    const auto slab = partition.slab;
    const auto expected = initial(slab);
    const auto meta = metadata(ranks);
    TransferObservation write_mode{}, read_mode{};
    const auto wrote = lich::distributed::checkpoint::write(
        path, meta, slab, expected, MPI_COMM_WORLD, &write_mode);
    std::vector<Conserved> actual;
    const auto read = wrote == Status::ok
        ? lich::distributed::checkpoint::read(
              path, meta, slab, actual, MPI_COMM_WORLD, &read_mode)
        : Status::io_error;
    mode_ok = collective(write_mode) && collective(read_mode);
    mode_ok = lich::distributed::checkpoint::detail::all(
        mode_ok, MPI_COMM_WORLD);
    const std::array<int, 2> local_modes{
        static_cast<int>(write_mode.actual_mode),
        static_cast<int>(read_mode.actual_mode)};
    MPI_Allreduce(local_modes.data(), mode_min.data(), 2, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(local_modes.data(), mode_max.data(), 2, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    roundtrip = wrote == Status::ok && read == Status::ok &&
                actual.size() == expected.size();
    if (roundtrip)
      for (std::size_t i = 0; i < expected.size(); ++i)
        roundtrip &= same(expected[i], actual[i]);
    roundtrip = lich::distributed::checkpoint::detail::all(
        roundtrip, MPI_COMM_WORLD);
    if (roundtrip) {
      auto wrong = meta;
      wrong.gamma = 4.0 / 3.0;
      std::vector<Conserved> untouched{{-1, -2, -3, -4, -5}};
      mismatch = lich::distributed::checkpoint::read(
          path, wrong, slab, untouched, MPI_COMM_WORLD) ==
          Status::metadata_mismatch;
      mismatch &= untouched.size() == 1 &&
                  same(untouched[0], {-1, -2, -3, -4, -5});
      mismatch = lich::distributed::checkpoint::detail::all(
          mismatch, MPI_COMM_WORLD);
    }
    const std::string corrupt_path = path + ".corrupt.h5";
    const bool corrupt_copy = roundtrip && mismatch &&
        lich::distributed::checkpoint::write(
            corrupt_path, meta, slab, expected, MPI_COMM_WORLD) == Status::ok;
    if (corrupt_copy &&
        remove_metadata_text(corrupt_path, MPI_COMM_WORLD)) {
      H5E_auto2_t old_handler = nullptr;
      void* old_data = nullptr;
      H5Eget_auto2(H5E_DEFAULT, &old_handler, &old_data);
      H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
      std::vector<Conserved> untouched{{-1, -2, -3, -4, -5}};
      missing = lich::distributed::checkpoint::read(
          corrupt_path, meta, slab, untouched, MPI_COMM_WORLD) == Status::io_error;
      H5Eset_auto2(H5E_DEFAULT, old_handler, old_data);
      missing &= untouched.size() == 1 &&
                 same(untouched[0], {-1, -2, -3, -4, -5});
      missing = lich::distributed::checkpoint::detail::all(
          missing, MPI_COMM_WORLD);
    }
  }
  const std::array<int, 3> local{roundtrip, mismatch, missing};
  std::array<int, 3> global{};
  MPI_Allreduce(local.data(), global.data(), 3, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  const bool ok = global[0] && global[1] && global[2] && mode_ok;
  if (rank == 0) {
    unsigned major = 0, minor = 0, release = 0;
    H5get_libversion(&major, &minor, &release);
    std::cout << "M6 V08 hdf5_roundtrip ranks=" << ranks
              << " grid=" << nx << 'x' << ny << 'x' << nz
              << " schema=1 collective_requested=yes"
              << " hdf5=" << major << '.' << minor << '.' << release
              << " revision=" << LICH_SOURCE_REVISION
              << " bitwise=" << (global[0] ? "PASS" : "FAIL")
              << " mismatched_metadata=" << (global[1] ? "PASS" : "FAIL")
              << " missing_metadata=" << (global[2] ? "PASS" : "FAIL")
              << " actual_write_mode_min=" << mode_min[0]
              << " actual_write_mode_max=" << mode_max[0]
              << " actual_read_mode_min=" << mode_min[1]
              << " actual_read_mode_max=" << mode_max[1]
              << " collective_mode=" << (mode_ok ? "PASS" : "FAIL")
              << " result=" << (ok ? "PASS" : "FAIL") << '\n';
  }
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
