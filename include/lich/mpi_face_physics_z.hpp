#pragma once

#include <lich/mpi_face_z.hpp>

#include <climits>
#include <cstddef>
#include <vector>

namespace lich::distributed {

struct OwnedFace {
  solver3d::Failure failure{};
  bool has_face = false;
  std::vector<srhd::Conserved> upper{};
};

// Compute the upper numerical z face from two owned and two halo planes.
// Cells are [count+4][ny][nx], with the owned interval [2,count+1].
// The caller has already exchanged stage-consistent conserved halos.
inline OwnedFace compute_owned_z_face(
    const std::vector<srhd::Conserved>& cells, int nx, int ny, Slab slab,
    srhd::GammaLaw eos, solver3d::VelocityReconstruction mode, int stage) {
  OwnedFace result{};
  const auto expected = partition_z(slab.global_nz, slab.rank,
                                     slab.ranks, slab.periodic);
  if (nx < 2 || ny < 2 || nx > INT_MAX / 10 / ny || !expected.ok ||
      slab.count > INT_MAX - 4 ||
      slab.begin != expected.slab.begin ||
      slab.count != expected.slab.count ||
      slab.upper != expected.slab.upper ||
      cells.size() != static_cast<std::size_t>(slab.count + 4) * nx * ny ||
      !srhd::valid_eos(eos) ||
      (mode != solver3d::VelocityReconstruction::primitive_velocity &&
       mode != solver3d::VelocityReconstruction::spatial_four_velocity)) {
    result.failure.status = solver3d::Status::invalid_configuration;
    return result;
  }
  const std::size_t plane = static_cast<std::size_t>(nx) * ny;
  result.upper.resize(plane);
  result.has_face = slab.upper >= 0;
  if (!result.has_face) return result;

  const int face_k = slab.periodic
      ? (slab.begin + slab.count) % slab.global_nz
      : slab.begin + slab.count;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      srhd::Primitive p[4]{};
      for (int offset = 0; offset < 4; ++offset) {
        const auto recovered = srhd::recover(
            cells[(static_cast<std::size_t>(slab.count + offset) * ny + j) *
                  nx + i], eos);
        if (recovered.status != srhd::Status::ok) {
          result.failure = {solver3d::Status::physics_failure,
                            recovered.status, stage, 2, i, j, face_k};
          return result;
        }
        p[offset] = solver3d::to_reconstruction(recovered.value, mode);
      }
      const auto left_slope = solver2d::limited_slope(p[0], p[1], p[2]);
      const auto right_slope = solver2d::limited_slope(p[1], p[2], p[3]);
      const auto left = solver3d::from_reconstruction(
          solver2d::reconstructed(p[1], left_slope, 0.5), mode);
      const auto right = solver3d::from_reconstruction(
          solver2d::reconstructed(p[2], right_slope, -0.5), mode);
      const auto face = solver2d::hlle(left, right, eos, 2);
      if (face.status != srhd::Status::ok) {
        result.failure = {solver3d::Status::physics_failure,
                          face.status, stage, 2, i, j, face_k};
        return result;
      }
      result.upper[static_cast<std::size_t>(j) * nx + i] = face.value;
    }
  return result;
}

}  // namespace lich::distributed
