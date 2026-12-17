#include <lich/runtime.hpp>

#include <mpi.h>

#if defined(OPEN_MPI) && OPEN_MPI && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <array>
#include <iostream>
#include <string>

#ifndef KOKKOS_ENABLE_CUDA
#error The CUDA MPI transport probe requires a CUDA-enabled Kokkos build.
#endif

namespace {

constexpr int bytes = 4096;

unsigned char pattern(int rank, int index) {
  return static_cast<unsigned char>((rank * 73 + index * 29 + 17) & 255);
}

template <class View>
bool matches(const View& received, int peer) {
  for (int i = 0; i < bytes; ++i)
    if (received(i) != pattern(peer, i)) return false;
  return true;
}

int compile_capability() {
#if defined(MPIX_CUDA_AWARE_SUPPORT)
  return MPIX_CUDA_AWARE_SUPPORT ? 1 : 0;
#else
  return -1;
#endif
}

int runtime_capability() {
#if defined(MPIX_CUDA_AWARE_SUPPORT)
  return MPIX_Query_cuda_support() == 1 ? 1 : 0;
#else
  return -1;
#endif
}

}  // namespace

int main(int argc, char* argv[]) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
  Kokkos::initialize(argc, argv);
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  const int compile_support = compile_capability();
  const int runtime_support = runtime_capability();
  const std::array<int, 3> local_metadata{
      compile_support, runtime_support, Kokkos::device_id()};
  std::array<int, 3> minimum_metadata{}, maximum_metadata{};
  MPI_Allreduce(local_metadata.data(), minimum_metadata.data(), 3, MPI_INT,
                MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(local_metadata.data(), maximum_metadata.data(), 3, MPI_INT,
                MPI_MAX, MPI_COMM_WORLD);
  const int local_capability = compile_support == 1 && runtime_support == 1;
  int all_capable = 0;
  MPI_Allreduce(&local_capability, &all_capable, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  bool staged_ok = false, direct_ok = false;
  bool direct_attempted = false;
  if (ranks == 2) {
    const int peer = 1 - rank;
    Kokkos::View<unsigned char*, Kokkos::CudaSpace> send_device(
        "mpi_probe_send", bytes);
    Kokkos::View<unsigned char*, Kokkos::CudaSpace> receive_device(
        "mpi_probe_receive", bytes);
    auto send_host = Kokkos::create_mirror_view(send_device);
    auto receive_host = Kokkos::create_mirror_view(receive_device);
    auto verify_host = Kokkos::create_mirror_view(receive_device);
    for (int i = 0; i < bytes; ++i) {
      send_host(i) = pattern(rank, i);
      receive_host(i) = 0;
    }
    Kokkos::deep_copy(send_device, send_host);
    Kokkos::deep_copy(receive_device, receive_host);
    Kokkos::fence();

    // The portable path explicitly stages the device payload through host memory.
    Kokkos::deep_copy(send_host, send_device);
    Kokkos::fence();
    const int staged_status = MPI_Sendrecv(
        send_host.data(), bytes, MPI_BYTE, peer, 840,
        receive_host.data(), bytes, MPI_BYTE, peer, 840,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (staged_status == MPI_SUCCESS) {
      Kokkos::deep_copy(receive_device, receive_host);
      Kokkos::fence();
      Kokkos::deep_copy(verify_host, receive_device);
      staged_ok = matches(verify_host, peer);
    }
    const int staged_pass = staged_ok;
    int all_staged = 0;
    MPI_Allreduce(&staged_pass, &all_staged, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);

    if (all_capable && all_staged) {
      direct_attempted = true;
      Kokkos::deep_copy(receive_device, static_cast<unsigned char>(0));
      Kokkos::fence();
      const int direct_status = MPI_Sendrecv(
          send_device.data(), bytes, MPI_BYTE, peer, 841,
          receive_device.data(), bytes, MPI_BYTE, peer, 841,
          MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      if (direct_status == MPI_SUCCESS) {
        Kokkos::fence();
        Kokkos::deep_copy(verify_host, receive_device);
        direct_ok = matches(verify_host, peer);
      }
    }
  }

  const std::array<int, 2> local_pass{staged_ok, !direct_attempted || direct_ok};
  std::array<int, 2> global_pass{};
  MPI_Allreduce(local_pass.data(), global_pass.data(), 2, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  const bool ok = ranks == 2 && global_pass[0] && global_pass[1];
  if (rank == 0) {
    std::array<char, MPI_MAX_LIBRARY_VERSION_STRING> library{};
    int length = 0;
    MPI_Get_library_version(library.data(), &length);
    std::string mpi_library(library.data(), static_cast<std::size_t>(length));
    std::replace(mpi_library.begin(), mpi_library.end(), '\n', ' ');
    std::cout << "M6 G07 cuda_mpi_transport ranks=" << ranks
              << " backend=Cuda visible_devices=" << Kokkos::num_devices()
              << " device_id_min=" << minimum_metadata[2]
              << " device_id_max=" << maximum_metadata[2]
              << " shared_device=" <<
                  (ranks == 2 && minimum_metadata[2] == maximum_metadata[2]
                       ? "yes" : "no")
              << " compile_capability_min=" << minimum_metadata[0]
              << " compile_capability_max=" << maximum_metadata[0]
              << " runtime_capability_min=" << minimum_metadata[1]
              << " runtime_capability_max=" << maximum_metadata[1]
              << " bytes=" << bytes
              << " staged=" << (global_pass[0] ? "PASS" : "FAIL")
              << " direct=" << (direct_attempted ?
                  (global_pass[1] ? "PASS" : "FAIL") : "SKIP")
              << " transport_selected=host_staging"
              << " result=" << (ok ? "PASS" : "FAIL")
              << " mpi_library=" << mpi_library << '\n';
  }
  Kokkos::finalize();
  MPI_Finalize();
  return ok ? 0 : 1;
}
