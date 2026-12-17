#pragma once

#include <lich/partition_z.hpp>
#include <lich/srhd.hpp>

#include <hdf5.h>
#include <mpi.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace lich::distributed::checkpoint {

// Schema 1: /conserved[z,y,x,component] (FP64 LE, component D,Sx,Sy,Sz,tau).
// /metadata_int, /metadata_real and /metadata_text are fixed-size typed arrays;
// /checksum holds five partition-independent XOR checksums of FP64 bit patterns.
// /complete is written last; its absence means the checkpoint is incomplete.
inline constexpr std::int64_t schema_version = 1;

struct Metadata {
  int nx = 0, ny = 0, nz = 0;
  std::array<double, 6> domain{0, 1, 0, 1, 0, 1};
  double gamma = 0, time = 0;
  int reconstruction = 0, accepted_steps = 0, writer_ranks = 0;
  std::array<int, 6> boundaries{};
  std::string revision, backend;
};

enum class Status { ok, invalid_input, io_error, metadata_mismatch, checksum_mismatch };

// Optional per-rank observation of the /conserved transfer. The requested
// collective mode alone does not establish the mode HDF5 actually used.
struct TransferObservation {
  bool queried = false;
  H5D_mpio_actual_io_mode_t actual_mode = H5D_MPIO_NO_COLLECTIVE;
  std::uint32_t local_no_collective_cause = 0;
  std::uint32_t global_no_collective_cause = 0;
};

namespace detail {

struct Id {
  hid_t value = -1;
  herr_t (*close)(hid_t) = nullptr;
  Id(hid_t id, herr_t (*closer)(hid_t)) : value(id), close(closer) {}
  Id(const Id&) = delete;
  Id& operator=(const Id&) = delete;
  Id(Id&& other) noexcept : value(std::exchange(other.value, -1)),
                            close(other.close) {}
  ~Id() { if (value >= 0 && close) close(value); }
  operator hid_t() const { return value; }
  hid_t release() { return std::exchange(value, -1); }
  bool finish() {
    if (value < 0) return true;
    return close(release()) >= 0;
  }
};

inline bool all(bool local, MPI_Comm comm) {
  const int mine = local ? 1 : 0;
  int result = 0;
  return MPI_Allreduce(&mine, &result, 1, MPI_INT, MPI_MIN, comm) ==
             MPI_SUCCESS && result == 1;
}

struct Manifest {
  // schema,nx,ny,nz,reconstruction,boundaries[6],steps,writer_ranks
  std::array<std::int64_t, 13> integers{};
  // x0,x1,y0,y1,z0,z1,gamma,time
  std::array<double, 8> reals{};
  // revision[64],backend[32],units[16],centering[16],components[64]
  std::array<unsigned char, 192> text{};
};

inline bool copy_text(std::array<unsigned char, 192>& output,
                      std::size_t begin, std::size_t capacity,
                      const std::string& value) {
  if (value.size() >= capacity) return false;
  std::memcpy(output.data() + begin, value.data(), value.size());
  return true;
}

inline bool make_manifest(const Metadata& meta, Manifest& manifest) {
  if (meta.nx < 2 || meta.ny < 2 || meta.nz < 2 ||
      meta.accepted_steps < 0 || meta.writer_ranks < 1 ||
      (meta.reconstruction != 0 && meta.reconstruction != 1) ||
      !(meta.gamma > 1 && meta.gamma <= 2) ||
      !(meta.time >= 0) || !std::isfinite(meta.time) ||
      meta.revision.empty() || meta.backend.empty()) return false;
  for (double x : meta.domain) if (!std::isfinite(x)) return false;
  for (int axis = 0; axis < 3; ++axis)
    if (!(meta.domain[2 * axis + 1] > meta.domain[2 * axis])) return false;
  for (int boundary : meta.boundaries)
    if (boundary < 0 || boundary > 2) return false;
  for (int axis = 0; axis < 3; ++axis)
    if ((meta.boundaries[2 * axis] == 0) !=
        (meta.boundaries[2 * axis + 1] == 0)) return false;
  manifest.integers = {schema_version, meta.nx, meta.ny, meta.nz,
                       meta.reconstruction, meta.boundaries[0],
                       meta.boundaries[1], meta.boundaries[2],
                       meta.boundaries[3], meta.boundaries[4],
                       meta.boundaries[5], meta.accepted_steps,
                       meta.writer_ranks};
  manifest.reals = {meta.domain[0], meta.domain[1], meta.domain[2],
                    meta.domain[3], meta.domain[4], meta.domain[5],
                    meta.gamma, meta.time};
  return copy_text(manifest.text, 0, 64, meta.revision) &&
         copy_text(manifest.text, 64, 32, meta.backend) &&
         copy_text(manifest.text, 96, 16, "c=1") &&
         copy_text(manifest.text, 112, 16, "cell") &&
         copy_text(manifest.text, 128, 64, "D,Sx,Sy,Sz,tau");
}

inline bool same_manifest(const Manifest& a, const Manifest& b) {
  if (a.integers != b.integers || a.text != b.text) return false;
  for (std::size_t i = 0; i < a.reals.size(); ++i)
    if (std::bit_cast<std::uint64_t>(a.reals[i]) !=
        std::bit_cast<std::uint64_t>(b.reals[i])) return false;
  return true;
}

inline std::array<std::uint64_t, 5> local_checksum(
    const std::vector<srhd::Conserved>& cells, Slab slab, int nx, int ny) {
  std::array<std::uint64_t, 5> result{};
  for (std::size_t local = 0; local < cells.size(); ++local) {
    const std::uint64_t global =
        static_cast<std::uint64_t>(slab.begin) * nx * ny + local;
    const auto& u = cells[local];
    const std::array<double, 5> fields{u.D, u.Sx, u.Sy, u.Sz, u.tau};
    for (std::size_t c = 0; c < 5; ++c)
      result[c] ^= std::bit_cast<std::uint64_t>(fields[c]) ^
                   ((global + 1) * UINT64_C(0x9e3779b97f4a7c15)) ^
                   ((c + 1) * UINT64_C(0xbf58476d1ce4e5b9));
  }
  return result;
}

inline bool global_checksum(const std::vector<srhd::Conserved>& cells,
                            Slab slab, int nx, int ny,
                            std::array<std::uint64_t, 5>& result,
                            MPI_Comm comm) {
  const auto local = local_checksum(cells, slab, nx, ny);
  return MPI_Allreduce(local.data(), result.data(), 5, MPI_UINT64_T,
                       MPI_BXOR, comm) == MPI_SUCCESS;
}

inline std::vector<double> pack(const std::vector<srhd::Conserved>& cells) {
  std::vector<double> result(cells.size() * 5);
  for (std::size_t i = 0; i < cells.size(); ++i) {
    result[5 * i + 0] = cells[i].D;
    result[5 * i + 1] = cells[i].Sx;
    result[5 * i + 2] = cells[i].Sy;
    result[5 * i + 3] = cells[i].Sz;
    result[5 * i + 4] = cells[i].tau;
  }
  return result;
}

inline std::vector<srhd::Conserved> unpack(const std::vector<double>& packed) {
  std::vector<srhd::Conserved> result(packed.size() / 5);
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = {packed[5 * i + 0], packed[5 * i + 1],
                 packed[5 * i + 2], packed[5 * i + 3], packed[5 * i + 4]};
  return result;
}

// Every rank calls this helper in the same order. Metadata datasets select
// their full extent on rank zero and no elements on other ranks for writing.
inline bool dataset(hid_t file, const char* name, bool writing,
                    int dimensions, const hsize_t* full,
                    const hsize_t* offset, const hsize_t* count,
                    hid_t file_type, hid_t memory_type, void* buffer,
                    bool root_only, int rank, MPI_Comm comm,
                    TransferObservation* observation = nullptr) {
  Id created_space(writing ? H5Screate_simple(dimensions, full, nullptr) : -1,
                   H5Sclose);
  if (writing && !all(created_space.value >= 0, comm)) return false;
  Id data(writing ? H5Dcreate2(file, name, file_type, created_space,
                              H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
                  : H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
  if (!all(data.value >= 0, comm)) return false;
  Id actual_type(H5Dget_type(data), H5Tclose);
  if (!all(actual_type.value >= 0 &&
           H5Tequal(actual_type, file_type) > 0, comm)) return false;
  Id file_space(H5Dget_space(data), H5Sclose);
  if (!all(file_space.value >= 0, comm)) return false;
  hsize_t actual[4]{};
  const bool shape_ok = H5Sget_simple_extent_ndims(file_space) == dimensions &&
      H5Sget_simple_extent_dims(file_space, actual, nullptr) >= 0;
  bool matching = shape_ok;
  if (shape_ok)
    for (int d = 0; d < dimensions; ++d) matching &= actual[d] == full[d];
  if (!all(matching, comm)) return false;
  Id memory_space(H5Screate_simple(dimensions, count, nullptr), H5Sclose);
  if (!all(memory_space.value >= 0, comm)) return false;
  const bool none = writing && root_only && rank != 0;
  const bool selected = none
      ? H5Sselect_none(file_space) >= 0 &&
            H5Sselect_none(memory_space) >= 0
      : H5Sselect_hyperslab(file_space, H5S_SELECT_SET, offset,
                             nullptr, count, nullptr) >= 0;
  if (!all(selected, comm)) return false;
  Id transfer(H5Pcreate(H5P_DATASET_XFER), H5Pclose);
  if (!all(transfer.value >= 0, comm)) return false;
  if (!all(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE) >= 0, comm))
    return false;
  const herr_t moved = writing
      ? H5Dwrite(data, memory_type, memory_space, file_space,
                 transfer, buffer)
      : H5Dread(data, memory_type, memory_space, file_space,
                transfer, buffer);
  bool observed = true;
  if (moved >= 0 && observation) {
    TransferObservation candidate{};
    observed = H5Pget_mpio_actual_io_mode(
        transfer, &candidate.actual_mode) >= 0 &&
        H5Pget_mpio_no_collective_cause(
            transfer, &candidate.local_no_collective_cause,
            &candidate.global_no_collective_cause) >= 0;
    if (observed) {
      candidate.queried = true;
      *observation = candidate;
    }
  }
  bool closed = transfer.finish();
  closed &= memory_space.finish();
  closed &= file_space.finish();
  closed &= actual_type.finish();
  closed &= data.finish();
  closed &= created_space.finish();
  return all(moved >= 0 && observed && closed, comm);
}

inline bool manifest_dataset(hid_t file, const char* name, bool writing,
                             hsize_t size, hid_t file_type, hid_t memory_type,
                             void* buffer, int rank, MPI_Comm comm) {
  const hsize_t offset[1]{0}, count[1]{size};
  return dataset(file, name, writing, 1, count, offset, count,
                 file_type, memory_type, buffer, true, rank, comm);
}

inline bool manifest_io(hid_t file, Manifest& manifest, bool writing,
                        int rank, MPI_Comm comm) {
  return manifest_dataset(file, "/metadata_int", writing,
                          manifest.integers.size(), H5T_STD_I64LE,
                          H5T_NATIVE_INT64, manifest.integers.data(), rank, comm) &&
         manifest_dataset(file, "/metadata_real", writing,
                          manifest.reals.size(), H5T_IEEE_F64LE,
                          H5T_NATIVE_DOUBLE, manifest.reals.data(), rank, comm) &&
         manifest_dataset(file, "/metadata_text", writing,
                          manifest.text.size(), H5T_STD_U8LE,
                          H5T_NATIVE_UCHAR, manifest.text.data(), rank, comm);
}

inline bool valid_input(const Metadata& meta, Slab slab,
                        std::size_t cells, MPI_Comm comm,
                        Manifest& manifest) {
  int rank = -1, ranks = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &ranks);
  const auto expected = partition_z(meta.nz, rank, ranks, slab.periodic);
  const bool local = make_manifest(meta, manifest) && expected.ok &&
      meta.writer_ranks > 0 && slab.rank == rank && slab.ranks == ranks &&
      slab.global_nz == meta.nz && slab.begin == expected.slab.begin &&
      slab.count == expected.slab.count &&
      slab.periodic == (meta.boundaries[4] == 0) &&
      cells == static_cast<std::size_t>(slab.count) * meta.nx * meta.ny;
  if (!all(local, comm)) return false;
  Manifest root = manifest;
  MPI_Bcast(root.integers.data(), root.integers.size(), MPI_INT64_T, 0, comm);
  MPI_Bcast(root.reals.data(), root.reals.size(), MPI_DOUBLE, 0, comm);
  MPI_Bcast(root.text.data(), root.text.size(), MPI_UNSIGNED_CHAR, 0, comm);
  return all(same_manifest(manifest, root), comm);
}

inline bool same_path(const std::string& path, MPI_Comm comm) {
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
  if (!all(!path.empty() && path.size() <= 4096 &&
           path.find('\0') == std::string::npos, comm)) return false;
  const int root_size = rank == 0 ? static_cast<int>(path.size()) : 0;
  int length = root_size;
  if (MPI_Bcast(&length, 1, MPI_INT, 0, comm) != MPI_SUCCESS)
    return false;
  std::string root(static_cast<std::size_t>(length), '\0');
  if (rank == 0) root = path;
  if (MPI_Bcast(root.data(), length, MPI_CHAR, 0, comm) != MPI_SUCCESS)
    return false;
  return all(path == root, comm);
}

inline Id open_file(const std::string& path, bool writing, MPI_Comm comm) {
  Id access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  if (!all(access.value >= 0, comm)) return {-1, H5Fclose};
  if (!all(H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0, comm))
    return {-1, H5Fclose};
  const hid_t file = writing
      ? H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access)
      : H5Fopen(path.c_str(), H5F_ACC_RDONLY, access);
  if (!all(file >= 0, comm)) {
    if (file >= 0) H5Fclose(file);
    return {-1, H5Fclose};
  }
  return {file, H5Fclose};
}

}  // namespace detail

inline Status write(const std::string& path, const Metadata& meta,
                    Slab slab, const std::vector<srhd::Conserved>& cells,
                    MPI_Comm comm,
                    TransferObservation* observation = nullptr) {
  if (observation) *observation = {};
  detail::Manifest manifest{};
  if (!detail::valid_input(meta, slab, cells.size(), comm, manifest))
    return Status::invalid_input;
  if (!detail::same_path(path, comm)) return Status::invalid_input;
  if (!detail::all(meta.writer_ranks == slab.ranks, comm))
    return Status::invalid_input;
  bool finite = true;
  for (const auto& u : cells)
    finite &= std::isfinite(u.D) && std::isfinite(u.Sx) &&
              std::isfinite(u.Sy) && std::isfinite(u.Sz) &&
              std::isfinite(u.tau);
  if (!detail::all(finite, comm)) return Status::invalid_input;
  std::array<std::uint64_t, 5> checksum{};
  if (!detail::global_checksum(cells, slab, meta.nx, meta.ny,
                               checksum, comm)) return Status::io_error;
  auto file = detail::open_file(path, true, comm);
  if (file.value < 0) return Status::io_error;
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
  if (!detail::manifest_io(file, manifest, true, rank, comm) ||
      !detail::manifest_dataset(file, "/checksum", true, checksum.size(),
                                H5T_STD_U64LE, H5T_NATIVE_UINT64,
                                checksum.data(), rank, comm))
    return Status::io_error;
  auto packed = detail::pack(cells);
  const hsize_t full[4]{static_cast<hsize_t>(meta.nz),
                        static_cast<hsize_t>(meta.ny),
                        static_cast<hsize_t>(meta.nx), 5};
  const hsize_t offset[4]{static_cast<hsize_t>(slab.begin), 0, 0, 0};
  const hsize_t count[4]{static_cast<hsize_t>(slab.count), full[1], full[2], 5};
  if (!detail::dataset(file, "/conserved", true, 4, full, offset, count,
                       H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, packed.data(),
                       false, rank, comm, observation)) return Status::io_error;
  std::int64_t complete = 1;
  if (!detail::manifest_dataset(file, "/complete", true, 1,
                                H5T_STD_I64LE, H5T_NATIVE_INT64,
                                &complete, rank, comm)) return Status::io_error;
  if (!detail::all(file.finish(), comm)) return Status::io_error;
  return Status::ok;
}

inline Status read(const std::string& path, const Metadata& expected,
                   Slab slab, std::vector<srhd::Conserved>& output,
                   MPI_Comm comm,
                   TransferObservation* observation = nullptr) {
  if (observation) *observation = {};
  detail::Manifest want{};
  const std::size_t count =
      static_cast<std::size_t>(slab.count) * expected.nx * expected.ny;
  if (!detail::valid_input(expected, slab, count, comm, want))
    return Status::invalid_input;
  if (!detail::same_path(path, comm)) return Status::invalid_input;
  auto file = detail::open_file(path, false, comm);
  if (file.value < 0) return Status::io_error;
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
  std::int64_t complete = 0;
  if (!detail::manifest_dataset(file, "/complete", false, 1,
                                H5T_STD_I64LE, H5T_NATIVE_INT64,
                                &complete, rank, comm)) return Status::io_error;
  if (!detail::all(complete == 1, comm)) return Status::metadata_mismatch;
  detail::Manifest actual{};
  if (!detail::manifest_io(file, actual, false, rank, comm))
    return Status::io_error;
  if (!detail::all(detail::same_manifest(actual, want), comm))
    return Status::metadata_mismatch;
  std::array<std::uint64_t, 5> stored_checksum{};
  if (!detail::manifest_dataset(file, "/checksum", false,
                                stored_checksum.size(), H5T_STD_U64LE,
                                H5T_NATIVE_UINT64, stored_checksum.data(),
                                rank, comm)) return Status::io_error;
  std::vector<double> packed(count * 5);
  const hsize_t full[4]{static_cast<hsize_t>(expected.nz),
                        static_cast<hsize_t>(expected.ny),
                        static_cast<hsize_t>(expected.nx), 5};
  const hsize_t offset[4]{static_cast<hsize_t>(slab.begin), 0, 0, 0};
  const hsize_t local[4]{static_cast<hsize_t>(slab.count), full[1], full[2], 5};
  if (!detail::dataset(file, "/conserved", false, 4, full, offset, local,
                       H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, packed.data(),
                       false, rank, comm, observation)) return Status::io_error;
  auto candidate = detail::unpack(packed);
  std::array<std::uint64_t, 5> computed{};
  if (!detail::global_checksum(candidate, slab, expected.nx, expected.ny,
                               computed, comm)) return Status::io_error;
  if (!detail::all(computed == stored_checksum, comm))
    return Status::checksum_mismatch;
  if (!detail::all(file.finish(), comm)) return Status::io_error;
  output = std::move(candidate);
  return Status::ok;
}

}  // namespace lich::distributed::checkpoint
