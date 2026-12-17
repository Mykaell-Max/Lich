#include <lich/mpi_hdf5_checkpoint.hpp>
#include <lich/srhd.hpp>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#ifndef LICH_SOURCE_REVISION
#define LICH_SOURCE_REVISION "unversioned"
#endif

namespace {

using lich::srhd::Conserved;
using lich::distributed::checkpoint::Metadata;
using lich::distributed::checkpoint::Status;
using lich::distributed::checkpoint::TransferObservation;
constexpr int n = 64, trials = 5;

bool all(bool value) {
  const int local = value;
  int global = 0;
  return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                       MPI_COMM_WORLD) == MPI_SUCCESS && global == 1;
}

double maximum(double value) {
  double result = 0;
  MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return result;
}

bool equal(Conserved a, Conserved b) {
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

std::vector<Conserved> initial(lich::distributed::Slab slab) {
  std::vector<Conserved> result(static_cast<std::size_t>(slab.count) * n * n);
  const lich::srhd::GammaLaw eos{5.0 / 3.0};
  for (int k = 0; k < slab.count; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const auto index = (static_cast<std::size_t>(k) * n + j) * n + i;
        const double rho = 1 + 0.001 * (slab.begin + k) / n +
                           0.0001 * j / n + 0.00001 * i / n;
        const auto converted = lich::srhd::to_conserved(
            {rho, 0.12, -0.08, 0.05, 0.3}, eos);
        if (converted.status != lich::srhd::Status::ok) return {};
        result[index] = converted.value;
      }
  return result;
}

Metadata metadata(int ranks) {
  Metadata result{};
  result.nx = result.ny = result.nz = n;
  result.gamma = 5.0 / 3.0;
  result.reconstruction = 1;
  result.accepted_steps = 0;
  result.writer_ranks = ranks;
  result.boundaries = {0, 0, 0, 0, 0, 0};
  result.revision = LICH_SOURCE_REVISION;
  result.backend = lich::ExecutionSpace::name();
  return result;
}

void print_phase(const char* name, std::array<double, trials> values) {
  std::sort(values.begin(), values.end());
  std::cout << ' ' << name << "_min_s=" << values.front()
            << ' ' << name << "_median_s=" << values[trials / 2]
            << ' ' << name << "_max_s=" << values.back();
}

}  // namespace

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const bool valid_args = argc == 2 &&
      (ranks == 1 || ranks == 2 || ranks == 4) &&
      std::string(argv[1]).size() > 0;
  if (!all(valid_args)) {
    if (rank == 0)
      std::cerr << "usage: mpiexec -n {1,2,4} lich_mpi_hdf5_io_bench OUTPUT_PREFIX\n";
    Kokkos::finalize();
    MPI_Finalize();
    return 2;
  }
  const auto slab = lich::distributed::partition_z(n, rank, ranks, true).slab;
  const auto meta = metadata(ranks);
  const std::string prefix = argv[1];
  std::array<double, trials> initialization{}, writing{}, reading{}, verification{};
  bool all_collective = true, ok = true;
  if (rank == 0)
    std::cout << "M6 HDF5 IO revision=" << LICH_SOURCE_REVISION
              << " backend=" << lich::ExecutionSpace::name()
              << " hdf5=" << H5_VERS_MAJOR << '.' << H5_VERS_MINOR
              << '.' << H5_VERS_RELEASE
              << " ranks=" << ranks << " threads_per_rank="
              << (std::getenv("OMP_NUM_THREADS") ?
                  std::getenv("OMP_NUM_THREADS") : "unset")
              << " grid=64x64x64 reconstruction=spatial_four_velocity"
              << " trials=5 warmup=1 timing=max_rank_complete_api"
              << " requested=collective" << std::endl;

  for (int trial = -1; trial < trials; ++trial) {
    const std::string path = prefix + "-" + std::to_string(ranks) + "-" +
        (trial < 0 ? "warmup" : std::to_string(trial)) + ".h5";
    MPI_Barrier(MPI_COMM_WORLD);
    const double init_start = MPI_Wtime();
    const auto expected = initial(slab);
    const double init_elapsed = MPI_Wtime() - init_start;
    if (!all(expected.size() == static_cast<std::size_t>(slab.count) * n * n)) {
      ok = false;
      break;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    TransferObservation written{};
    const double write_start = MPI_Wtime();
    const auto write_status = lich::distributed::checkpoint::write(
        path, meta, slab, expected, MPI_COMM_WORLD, &written);
    const double write_elapsed = MPI_Wtime() - write_start;
    if (!all(write_status == Status::ok && written.queried)) {
      ok = false;
      break;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    TransferObservation read_observation{};
    std::vector<Conserved> actual;
    const double read_start = MPI_Wtime();
    const auto read_status = lich::distributed::checkpoint::read(
        path, meta, slab, actual, MPI_COMM_WORLD, &read_observation);
    const double read_elapsed = MPI_Wtime() - read_start;
    const double verify_start = MPI_Wtime();
    bool same = read_status == Status::ok && read_observation.queried &&
                expected.size() == actual.size();
    if (same)
      for (std::size_t i = 0; i < expected.size(); ++i)
        same &= equal(expected[i], actual[i]);
    const double verify_elapsed = MPI_Wtime() - verify_start;
    if (!all(same)) {
      ok = false;
      break;
    }
    if (trial < 0) continue;
    const double init_max = maximum(init_elapsed);
    const double write_max = maximum(write_elapsed);
    const double read_max = maximum(read_elapsed);
    const double verify_max = maximum(verify_elapsed);
    initialization[trial] = init_max;
    writing[trial] = write_max;
    reading[trial] = read_max;
    verification[trial] = verify_max;
    const std::array<int, 6> local_modes{
        static_cast<int>(written.actual_mode),
        static_cast<int>(read_observation.actual_mode),
        static_cast<int>(written.local_no_collective_cause),
        static_cast<int>(written.global_no_collective_cause),
        static_cast<int>(read_observation.local_no_collective_cause),
        static_cast<int>(read_observation.global_no_collective_cause)};
    std::vector<int> modes(static_cast<std::size_t>(ranks) * local_modes.size());
    const int gathered = MPI_Allgather(local_modes.data(), local_modes.size(),
        MPI_INT, modes.data(), local_modes.size(), MPI_INT, MPI_COMM_WORLD);
    std::uintmax_t file_bytes = 0;
    std::error_code file_error;
    if (rank == 0) file_bytes = std::filesystem::file_size(path, file_error);
    const bool phase_ok = gathered == MPI_SUCCESS && !file_error &&
        init_max > 0 && write_max > 0 && read_max > 0 && verify_max >= 0 &&
        std::isfinite(init_max) && std::isfinite(write_max) &&
        std::isfinite(read_max) && std::isfinite(verify_max) &&
        (rank != 0 || file_bytes >= static_cast<std::uintmax_t>(n) * n * n *
            5 * sizeof(double));
    if (!all(phase_ok)) {
      ok = false;
      break;
    }
    for (int peer = 0; peer < ranks; ++peer)
      all_collective &= modes[6 * peer] == H5D_MPIO_CONTIGUOUS_COLLECTIVE ||
                        modes[6 * peer] == H5D_MPIO_CHUNK_COLLECTIVE;
    for (int peer = 0; peer < ranks; ++peer)
      all_collective &= modes[6 * peer + 1] == H5D_MPIO_CONTIGUOUS_COLLECTIVE ||
                        modes[6 * peer + 1] == H5D_MPIO_CHUNK_COLLECTIVE;
    if (rank == 0) {
      std::cout << std::setprecision(17) << "trial=" << trial
                << " init_max_s=" << init_max
                << " write_max_s=" << write_max
                << " read_max_s=" << read_max
                << " verify_max_s=" << verify_max
                << " file_bytes=" << file_bytes;
      for (int peer = 0; peer < ranks; ++peer)
        std::cout << " rank" << peer << "_write_mode=" << modes[6 * peer]
                  << " rank" << peer << "_read_mode=" << modes[6 * peer + 1]
                  << " rank" << peer << "_write_cause_local=" << modes[6 * peer + 2]
                  << " rank" << peer << "_write_cause_global=" << modes[6 * peer + 3]
                  << " rank" << peer << "_read_cause_local=" << modes[6 * peer + 4]
                  << " rank" << peer << "_read_cause_global=" << modes[6 * peer + 5];
      std::cout << " bitwise=PASS" << std::endl;
    }
  }
  if (rank == 0 && ok) {
    std::cout << std::setprecision(17) << "M6 HDF5 IO summary ranks=" << ranks;
    print_phase("init", initialization);
    print_phase("write", writing);
    print_phase("read", reading);
    print_phase("verify", verification);
    std::cout << " actual_collective=" << (all_collective ? "yes" : "no")
              << " bitwise=PASS result=PASS" << std::endl;
  }
  if (rank == 0 && !ok) std::cerr << "M6 HDF5 IO result=FAIL\n";
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
