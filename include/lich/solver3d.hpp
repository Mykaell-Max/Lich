#pragma once

#include <lich/solver2d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace lich::solver3d {

using srhd::Conserved;
using srhd::GammaLaw;
using srhd::Primitive;
using solver2d::Slope;

enum class Boundary : int { periodic, outflow, reflecting };
enum class VelocityReconstruction : int { primitive_velocity, spatial_four_velocity };
enum class Status : int {
  ok, invalid_configuration, invalid_initial_state, physics_failure,
  invalid_timestep
};

struct Failure {
  Status status = Status::ok;
  srhd::Status physics = srhd::Status::ok;
  int stage = 0, axis = -1, i = -1, j = -1, k = -1;
};

struct Step {
  Failure failure{};
  Real dt = 0, max_rate = 0;
  Conserved before{}, after{}, boundary_change{};
};

struct Progress {
  Real time = 0;
  int accepted_steps = 0;
  bool accept(const Step& step, Real final_time) {
    if (step.failure.status != Status::ok) return false;
    const Real remaining = final_time - time;
    const Real next = time + step.dt;
    if (!(remaining > 0 && step.dt > 0 && step.dt <= remaining &&
          next > time && std::isfinite(next))) return false;
    time = step.dt == remaining ? final_time : next;
    ++accepted_steps;
    return true;
  }
};

// R19 section 2.1 equation (3) and section 4.1: reconstruct u^i = W v^i.
// The same Primitive-shaped record carries (rho,u^x,u^y,u^z,p) only inside
// these reconstruction functions. M2 always receives physical three-velocity.
KOKKOS_INLINE_FUNCTION
Primitive to_reconstruction(Primitive p, VelocityReconstruction mode) {
  if (mode == VelocityReconstruction::primitive_velocity) return p;
  const Real v2 = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
  const Real w = 1.0 / Kokkos::sqrt(1.0 - v2);
  return {p.rho, w * p.vx, w * p.vy, w * p.vz, p.p};
}

KOKKOS_INLINE_FUNCTION
Primitive from_reconstruction(Primitive q, VelocityReconstruction mode) {
  if (mode == VelocityReconstruction::primitive_velocity) return q;
  const Real u2 = q.vx * q.vx + q.vy * q.vy + q.vz * q.vz;
  if (!Kokkos::isfinite(u2) || !(u2 >= 0))
    return q;  // Preserve invalid data for the existing M2 face-state rejection.
  const Real divisor = Kokkos::sqrt(1.0 + u2);
  return {q.rho, q.vx / divisor, q.vy / divisor, q.vz / divisor, q.p};
}

KOKKOS_INLINE_FUNCTION
Conserved flip_normal(Conserved u, int axis) {
  if (axis == 0) u.Sx = -u.Sx;
  if (axis == 1) u.Sy = -u.Sy;
  if (axis == 2) u.Sz = -u.Sz;
  return u;
}

KOKKOS_INLINE_FUNCTION
Conserved update(Conserved u, Conserved xl, Conserved xr,
                 Conserved yl, Conserved yr, Conserved zl, Conserved zr,
                 Real rx, Real ry, Real rz) {
  return {u.D - rx * (xr.D - xl.D) - ry * (yr.D - yl.D) - rz * (zr.D - zl.D),
          u.Sx - rx * (xr.Sx - xl.Sx) - ry * (yr.Sx - yl.Sx) - rz * (zr.Sx - zl.Sx),
          u.Sy - rx * (xr.Sy - xl.Sy) - ry * (yr.Sy - yl.Sy) - rz * (zr.Sy - zl.Sy),
          u.Sz - rx * (xr.Sz - xl.Sz) - ry * (yr.Sz - yl.Sz) - rz * (zr.Sz - zl.Sz),
          u.tau - rx * (xr.tau - xl.tau) - ry * (yr.tau - yl.tau) - rz * (zr.tau - zl.tau)};
}

KOKKOS_INLINE_FUNCTION
Conserved average(Conserved a, Conserved b) {
  return {0.5 * a.D + 0.5 * b.D, 0.5 * a.Sx + 0.5 * b.Sx,
          0.5 * a.Sy + 0.5 * b.Sy, 0.5 * a.Sz + 0.5 * b.Sz,
          0.5 * a.tau + 0.5 * b.tau};
}

inline void add_scaled(Conserved& sum, Conserved a, Conserved b, Real scale) {
  sum.D += scale * (a.D - b.D);
  sum.Sx += scale * (a.Sx - b.Sx);
  sum.Sy += scale * (a.Sy - b.Sy);
  sum.Sz += scale * (a.Sz - b.Sz);
  sum.tau += scale * (a.tau - b.tau);
}

using CellView = Kokkos::View<Conserved***, Kokkos::LayoutRight, MemorySpace>;
using PrimitiveView = Kokkos::View<Primitive***, Kokkos::LayoutRight, MemorySpace>;
using SlopeView = Kokkos::View<Slope***, Kokkos::LayoutRight, MemorySpace>;
using StatusView = Kokkos::View<int***, Kokkos::LayoutRight, MemorySpace>;
using RateView = Kokkos::View<Real***, Kokkos::LayoutRight, MemorySpace>;
using Policy3D = Kokkos::MDRangePolicy<
    ExecutionSpace,
    Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

class Solver {
 public:
  Solver(int nx, int ny, int nz,
         Real x0, Real x1, Real y0, Real y1, Real z0, Real z1,
         GammaLaw eos, std::array<Boundary, 6> boundary, Real cfl = 0.4,
         VelocityReconstruction reconstruction = VelocityReconstruction::primitive_velocity)
      : nx_(nx), ny_(ny), nz_(nz),
        dx_(nx > 0 ? (x1 - x0) / nx : 0),
        dy_(ny > 0 ? (y1 - y0) / ny : 0),
        dz_(nz > 0 ? (z1 - z0) / nz : 0),
        eos_(eos), boundary_(boundary), cfl_(cfl), reconstruction_(reconstruction),
        cells_("cells3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        stage1_("stage1_3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        final_("final3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        primitive_("primitive3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        sx_("slope_x_3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        sy_("slope_y_3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        sz_("slope_z_3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        fx_("flux_x_3d", nz > 0 ? nz : 0, ny > 0 ? ny : 0, nx > 0 ? nx + 1 : 0),
        fy_("flux_y_3d", nz > 0 ? nz : 0, ny > 0 ? ny + 1 : 0, nx > 0 ? nx : 0),
        fz_("flux_z_3d", nz > 0 ? nz + 1 : 0, ny > 0 ? ny : 0, nx > 0 ? nx : 0),
        cs_("cell_status3d", nz > 0 ? nz + 2 : 0, ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        xs_("face_status_x3d", nz > 0 ? nz : 0, ny > 0 ? ny : 0, nx > 0 ? nx + 1 : 0),
        ys_("face_status_y3d", nz > 0 ? nz : 0, ny > 0 ? ny + 1 : 0, nx > 0 ? nx : 0),
        zs_("face_status_z3d", nz > 0 ? nz + 1 : 0, ny > 0 ? ny : 0, nx > 0 ? nx : 0),
        rates_("rate3d", nz > 0 ? nz : 0, ny > 0 ? ny : 0, nx > 0 ? nx : 0) {}

  int nx() const { return nx_; }
  int ny() const { return ny_; }
  int nz() const { return nz_; }
  Real dx() const { return dx_; }
  Real dy() const { return dy_; }
  Real dz() const { return dz_; }
  VelocityReconstruction reconstruction() const { return reconstruction_; }

  std::size_t allocation_bytes() const {
    return (cells_.span() + stage1_.span() + final_.span() + fx_.span() +
            fy_.span() + fz_.span()) * sizeof(Conserved) +
           primitive_.span() * sizeof(Primitive) +
           (sx_.span() + sy_.span() + sz_.span()) * sizeof(Slope) +
           (cs_.span() + xs_.span() + ys_.span() + zs_.span()) * sizeof(int) +
           rates_.span() * sizeof(Real);
  }

  std::array<std::size_t, 6> cell_layout() const {
    return {cells_.extent(0), cells_.extent(1), cells_.extent(2),
            cells_.stride(0), cells_.stride(1), cells_.stride(2)};
  }

#if defined(LICH_TEST_3D_STAGE_FAULTS)
  void set_test_fault_stage(int stage) { test_fault_stage_ = stage; }

  struct RejectedFace {
    bool available = false;
    Primitive left{}, right{};
  };

  RejectedFace rejected_face(Failure failure) const {
    if (failure.axis < 0 || failure.axis > 2 || failure.i < 0 ||
        failure.j < 0 || failure.k < 0) return {};
    auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, primitive_);
    const int i = failure.i, j = failure.j, k = failure.k;
    const VelocityReconstruction mode = reconstruction_;
    const Slope zero{};
    RejectedFace result{};
    result.available = true;
    if (failure.axis == 0) {
      auto s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sx_);
      const Slope ls = i == 0 ?
          (boundary_[0] == Boundary::periodic ? s(k + 1, j + 1, nx_) : zero)
          : s(k + 1, j + 1, i);
      const Slope rs = i == nx_ ?
          (boundary_[1] == Boundary::periodic ? s(k + 1, j + 1, 1) : zero)
          : s(k + 1, j + 1, i + 1);
      result.left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i), mode), ls, 0.5), mode);
      result.right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (i == 0 && boundary_[0] == Boundary::reflecting) {
        result.left = result.right; result.left.vx = -result.right.vx;
      }
      if (i == nx_ && boundary_[1] == Boundary::reflecting) {
        result.right = result.left; result.right.vx = -result.left.vx;
      }
    } else if (failure.axis == 1) {
      auto s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sy_);
      const Slope ls = j == 0 ?
          (boundary_[2] == Boundary::periodic ? s(k + 1, ny_, i + 1) : zero)
          : s(k + 1, j, i + 1);
      const Slope rs = j == ny_ ?
          (boundary_[3] == Boundary::periodic ? s(k + 1, 1, i + 1) : zero)
          : s(k + 1, j + 1, i + 1);
      result.left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j, i + 1), mode), ls, 0.5), mode);
      result.right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (j == 0 && boundary_[2] == Boundary::reflecting) {
        result.left = result.right; result.left.vy = -result.right.vy;
      }
      if (j == ny_ && boundary_[3] == Boundary::reflecting) {
        result.right = result.left; result.right.vy = -result.left.vy;
      }
    } else {
      auto s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sz_);
      const Slope ls = k == 0 ?
          (boundary_[4] == Boundary::periodic ? s(nz_, j + 1, i + 1) : zero)
          : s(k, j + 1, i + 1);
      const Slope rs = k == nz_ ?
          (boundary_[5] == Boundary::periodic ? s(1, j + 1, i + 1) : zero)
          : s(k + 1, j + 1, i + 1);
      result.left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k, j + 1, i + 1), mode), ls, 0.5), mode);
      result.right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (k == 0 && boundary_[4] == Boundary::reflecting) {
        result.left = result.right; result.left.vz = -result.right.vz;
      }
      if (k == nz_ && boundary_[5] == Boundary::reflecting) {
        result.right = result.left; result.right.vz = -result.left.vz;
      }
    }
    return result;
  }
#endif

  Failure load(const std::vector<Primitive>& initial) {
    loaded_ = false;
    if (nx_ < 2 || ny_ < 2 || nz_ < 2 ||
        !(dx_ > 0 && dy_ > 0 && dz_ > 0 && std::isfinite(dx_) &&
          std::isfinite(dy_) && std::isfinite(dz_)) ||
        !srhd::valid_eos(eos_) || !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
        initial.size() != static_cast<std::size_t>(nx_) * ny_ * nz_ ||
        (reconstruction_ != VelocityReconstruction::primitive_velocity &&
         reconstruction_ != VelocityReconstruction::spatial_four_velocity))
      return {Status::invalid_configuration};
    for (int d = 0; d < 3; ++d) {
      const auto lower = boundary_[2 * d], upper = boundary_[2 * d + 1];
      if ((lower != Boundary::periodic && lower != Boundary::outflow &&
           lower != Boundary::reflecting) ||
          (upper != Boundary::periodic && upper != Boundary::outflow &&
           upper != Boundary::reflecting) ||
          ((lower == Boundary::periodic) != (upper == Boundary::periodic)))
        return {Status::invalid_configuration};
    }
    auto host = Kokkos::create_mirror_view(cells_);
    for (int k = 0; k < nz_ + 2; ++k)
      for (int j = 0; j < ny_ + 2; ++j)
        for (int i = 0; i < nx_ + 2; ++i) host(k, j, i) = {};
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i) {
        const auto result = srhd::to_conserved(initial[(k * ny_ + j) * nx_ + i], eos_);
        if (result.status != srhd::Status::ok)
          return {Status::invalid_initial_state, result.status, 0, -1, i, j, k};
        host(k + 1, j + 1, i + 1) = result.value;
      }
    Kokkos::deep_copy(cells_, host);
    fill_boundary(cells_);
    Kokkos::deep_copy(stage1_, cells_);
    Kokkos::deep_copy(final_, cells_);
    loaded_ = true;
    return {};
  }

  std::vector<Conserved> cells() const {
    if (!loaded_) return {};
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells_);
    std::vector<Conserved> result(static_cast<std::size_t>(nx_) * ny_ * nz_);
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i)
        result[(k * ny_ + j) * nx_ + i] = host(k + 1, j + 1, i + 1);
    return result;
  }

  Conserved totals() const {
    Conserved sum{};
    const Real volume = dx_ * dy_ * dz_;
    for (const auto& u : cells()) {
      sum.D += volume * u.D;
      sum.Sx += volume * u.Sx;
      sum.Sy += volume * u.Sy;
      sum.Sz += volume * u.Sz;
      sum.tau += volume * u.tau;
    }
    return sum;
  }

  // Lambda-containing methods are public for nvcc extended-lambda compatibility.
  void fill_boundary(CellView input) {
    const int nx = nx_, ny = ny_, nz = nz_;
    const bool pxlo = boundary_[0] == Boundary::periodic;
    const bool pxhi = boundary_[1] == Boundary::periodic;
    const bool pylo = boundary_[2] == Boundary::periodic;
    const bool pyhi = boundary_[3] == Boundary::periodic;
    const bool pzlo = boundary_[4] == Boundary::periodic;
    const bool pzhi = boundary_[5] == Boundary::periodic;
    const bool rxlo = boundary_[0] == Boundary::reflecting;
    const bool rxhi = boundary_[1] == Boundary::reflecting;
    const bool rylo = boundary_[2] == Boundary::reflecting;
    const bool ryhi = boundary_[3] == Boundary::reflecting;
    const bool rzlo = boundary_[4] == Boundary::reflecting;
    const bool rzhi = boundary_[5] == Boundary::reflecting;
    Kokkos::parallel_for("boundary_x_3d", Policy3D({1, 1, 0}, {nz + 1, ny + 1, 1}),
                         KOKKOS_LAMBDA(int k, int j, int) {
      Conserved lo = input(k, j, pxlo ? nx : 1);
      Conserved hi = input(k, j, pxhi ? 1 : nx);
      input(k, j, 0) = rxlo ? flip_normal(lo, 0) : lo;
      input(k, j, nx + 1) = rxhi ? flip_normal(hi, 0) : hi;
    });
    Kokkos::parallel_for("boundary_y_3d", Policy3D({1, 0, 0}, {nz + 1, 1, nx + 2}),
                         KOKKOS_LAMBDA(int k, int, int i) {
      Conserved lo = input(k, pylo ? ny : 1, i);
      Conserved hi = input(k, pyhi ? 1 : ny, i);
      input(k, 0, i) = rylo ? flip_normal(lo, 1) : lo;
      input(k, ny + 1, i) = ryhi ? flip_normal(hi, 1) : hi;
    });
    Kokkos::parallel_for("boundary_z_3d", Policy3D({0, 0, 0}, {1, ny + 2, nx + 2}),
                         KOKKOS_LAMBDA(int, int j, int i) {
      Conserved lo = input(pzlo ? nz : 1, j, i);
      Conserved hi = input(pzhi ? 1 : nz, j, i);
      input(0, j, i) = rzlo ? flip_normal(lo, 2) : lo;
      input(nz + 1, j, i) = rzhi ? flip_normal(hi, 2) : hi;
    });
  }

  Failure stage_fluxes(CellView input, int stage) {
    fill_boundary(input);
    const int nx = nx_, ny = ny_, nz = nz_;
    const bool pxlo = boundary_[0] == Boundary::periodic;
    const bool pxhi = boundary_[1] == Boundary::periodic;
    const bool pylo = boundary_[2] == Boundary::periodic;
    const bool pyhi = boundary_[3] == Boundary::periodic;
    const bool pzlo = boundary_[4] == Boundary::periodic;
    const bool pzhi = boundary_[5] == Boundary::periodic;
    const bool rxlo = boundary_[0] == Boundary::reflecting;
    const bool rxhi = boundary_[1] == Boundary::reflecting;
    const bool rylo = boundary_[2] == Boundary::reflecting;
    const bool ryhi = boundary_[3] == Boundary::reflecting;
    const bool rzlo = boundary_[4] == Boundary::reflecting;
    const bool rzhi = boundary_[5] == Boundary::reflecting;
    const GammaLaw eos = eos_;
    const VelocityReconstruction mode = reconstruction_;
    auto p = primitive_;
    auto sx = sx_, sy = sy_, sz = sz_;
    auto cs = cs_, xs = xs_, ys = ys_, zs = zs_;
    auto fx = fx_, fy = fy_, fz = fz_;
    Kokkos::parallel_for("recover_3d", Policy3D({0, 0, 0}, {nz + 2, ny + 2, nx + 2}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const auto result = srhd::recover(input(k, j, i), eos);
      cs(k, j, i) = static_cast<int>(result.status);
      if (result.status == srhd::Status::ok) p(k, j, i) = result.value;
    });
    Failure failure = inspect(cs_, nz + 2, ny + 2, nx + 2, stage, -1);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("slopes_3d", Policy3D({1, 1, 1}, {nz + 1, ny + 1, nx + 1}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      sx(k, j, i) = solver2d::limited_slope(
          to_reconstruction(p(k, j, i - 1), mode),
          to_reconstruction(p(k, j, i), mode),
          to_reconstruction(p(k, j, i + 1), mode));
      sy(k, j, i) = solver2d::limited_slope(
          to_reconstruction(p(k, j - 1, i), mode),
          to_reconstruction(p(k, j, i), mode),
          to_reconstruction(p(k, j + 1, i), mode));
      sz(k, j, i) = solver2d::limited_slope(
          to_reconstruction(p(k - 1, j, i), mode),
          to_reconstruction(p(k, j, i), mode),
          to_reconstruction(p(k + 1, j, i), mode));
    });
    Kokkos::parallel_for("faces_x_3d", Policy3D({0, 0, 0}, {nz, ny, nx + 1}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const Slope zero{};
      const Slope ls = i == 0 ? (pxlo ? sx(k + 1, j + 1, nx) : zero)
                              : sx(k + 1, j + 1, i);
      const Slope rs = i == nx ? (pxhi ? sx(k + 1, j + 1, 1) : zero)
                               : sx(k + 1, j + 1, i + 1);
      Primitive left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i), mode), ls, 0.5), mode);
      Primitive right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (i == 0 && rxlo) { left = right; left.vx = -right.vx; }
      if (i == nx && rxhi) { right = left; right.vx = -left.vx; }
      const auto face = solver2d::hlle(left, right, eos, 0);
      xs(k, j, i) = static_cast<int>(face.status);
      if (face.status == srhd::Status::ok) fx(k, j, i) = face.value;
    });
    failure = inspect(xs_, nz, ny, nx + 1, stage, 0);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("faces_y_3d", Policy3D({0, 0, 0}, {nz, ny + 1, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const Slope zero{};
      const Slope ls = j == 0 ? (pylo ? sy(k + 1, ny, i + 1) : zero)
                              : sy(k + 1, j, i + 1);
      const Slope rs = j == ny ? (pyhi ? sy(k + 1, 1, i + 1) : zero)
                               : sy(k + 1, j + 1, i + 1);
      Primitive left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j, i + 1), mode), ls, 0.5), mode);
      Primitive right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (j == 0 && rylo) { left = right; left.vy = -right.vy; }
      if (j == ny && ryhi) { right = left; right.vy = -left.vy; }
      const auto face = solver2d::hlle(left, right, eos, 1);
      ys(k, j, i) = static_cast<int>(face.status);
      if (face.status == srhd::Status::ok) fy(k, j, i) = face.value;
    });
    failure = inspect(ys_, nz, ny + 1, nx, stage, 1);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("faces_z_3d", Policy3D({0, 0, 0}, {nz + 1, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const Slope zero{};
      const Slope ls = k == 0 ? (pzlo ? sz(nz, j + 1, i + 1) : zero)
                              : sz(k, j + 1, i + 1);
      const Slope rs = k == nz ? (pzhi ? sz(1, j + 1, i + 1) : zero)
                               : sz(k + 1, j + 1, i + 1);
      Primitive left = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k, j + 1, i + 1), mode), ls, 0.5), mode);
      Primitive right = from_reconstruction(solver2d::reconstructed(
          to_reconstruction(p(k + 1, j + 1, i + 1), mode), rs, -0.5), mode);
      if (k == 0 && rzlo) { left = right; left.vz = -right.vz; }
      if (k == nz && rzhi) { right = left; right.vz = -left.vz; }
      const auto face = solver2d::hlle(left, right, eos, 2);
      zs(k, j, i) = static_cast<int>(face.status);
      if (face.status == srhd::Status::ok) fz(k, j, i) = face.value;
    });
    return inspect(zs_, nz + 1, ny, nx, stage, 2);
  }

  Conserved edge_difference() const {
    auto fx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fx_);
    auto fy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fy_);
    auto fz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fz_);
    Conserved result{};
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      add_scaled(result, fx(k, j, nx_), fx(k, j, 0), dy_ * dz_);
    for (int k = 0; k < nz_; ++k) for (int i = 0; i < nx_; ++i)
      add_scaled(result, fy(k, ny_, i), fy(k, 0, i), dx_ * dz_);
    for (int j = 0; j < ny_; ++j) for (int i = 0; i < nx_; ++i)
      add_scaled(result, fz(nz_, j, i), fz(0, j, i), dx_ * dy_);
    return result;
  }

  Step advance(Real remaining) {
    Step step{};
    if (!loaded_ || !(remaining > 0 && std::isfinite(remaining))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    step.before = totals();
    step.failure = stage_fluxes(cells_, 0);
    if (step.failure.status != Status::ok) return step;
    const int nx = nx_, ny = ny_, nz = nz_;
    const GammaLaw eos = eos_;
    const Real ix = 1 / dx_, iy = 1 / dy_, iz = 1 / dz_;
    auto p = primitive_;
    auto status = cs_;
    auto rates = rates_;
    Kokkos::parallel_for("cfl_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const auto state = p(k + 1, j + 1, i + 1);
      const auto wx = srhd::characteristic_speeds(state, eos, 0);
      const auto wy = srhd::characteristic_speeds(state, eos, 1);
      const auto wz = srhd::characteristic_speeds(state, eos, 2);
      const auto failure = wx.status != srhd::Status::ok ? wx.status :
          wy.status != srhd::Status::ok ? wy.status : wz.status;
      status(k, j, i) = static_cast<int>(failure);
      if (failure == srhd::Status::ok) {
        const Real xm = Kokkos::fabs(wx.value.minus), xp = Kokkos::fabs(wx.value.plus);
        const Real ym = Kokkos::fabs(wy.value.minus), yp = Kokkos::fabs(wy.value.plus);
        const Real zm = Kokkos::fabs(wz.value.minus), zp = Kokkos::fabs(wz.value.plus);
        rates(k, j, i) = (xm > xp ? xm : xp) * ix +
                         (ym > yp ? ym : yp) * iy + (zm > zp ? zm : zp) * iz;
      }
    });
    step.failure = inspect(cs_, nz, ny, nx, 0, -1);
    if (step.failure.status != Status::ok) return step;
    auto host_rate = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rates_);
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const Real rate = host_rate(k, j, i);
        if (!(rate > 0 && std::isfinite(rate))) {
          step.failure = {Status::invalid_timestep, srhd::Status::arithmetic_failure,
                          0, -1, i, j, k};
          return step;
        }
        step.max_rate = std::max(step.max_rate, rate);
      }
    step.dt = std::min(remaining, cfl_ / step.max_rate);
    if (!(step.dt > 0 && std::isfinite(step.dt))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    const Conserved edge0 = edge_difference();
    const Real rx = step.dt * ix, ry = step.dt * iy, rz = step.dt * iz;
    auto original = cells_, intermediate = stage1_, completed = final_;
    auto fx = fx_, fy = fy_, fz = fz_;
#if defined(LICH_TEST_3D_STAGE_FAULTS)
    const int test_fault_stage = test_fault_stage_;
#endif
    Kokkos::parallel_for("stage1_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const Conserved next = update(original(k + 1, j + 1, i + 1),
          fx(k, j, i), fx(k, j, i + 1), fy(k, j, i), fy(k, j + 1, i),
          fz(k, j, i), fz(k + 1, j, i), rx, ry, rz);
#if defined(LICH_TEST_3D_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 1 && i == 0 && j == 0 && k == 0
          ? Conserved{} : next;
#else
      const Conserved checked = next;
#endif
      const auto recovered = srhd::recover(checked, eos);
      status(k, j, i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) intermediate(k + 1, j + 1, i + 1) = checked;
    });
    step.failure = inspect(cs_, nz, ny, nx, 1, -1);
    if (step.failure.status != Status::ok) return step;
    step.failure = stage_fluxes(stage1_, 1);
    if (step.failure.status != Status::ok) return step;
    const Conserved edge1 = edge_difference();
    Kokkos::parallel_for("stage2_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const Conserved euler = update(intermediate(k + 1, j + 1, i + 1),
          fx(k, j, i), fx(k, j, i + 1), fy(k, j, i), fy(k, j + 1, i),
          fz(k, j, i), fz(k + 1, j, i), rx, ry, rz);
      const Conserved next = average(original(k + 1, j + 1, i + 1), euler);
#if defined(LICH_TEST_3D_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 2 && i == 0 && j == 0 && k == 0
          ? Conserved{} : next;
#else
      const Conserved checked = next;
#endif
      const auto recovered = srhd::recover(checked, eos);
      status(k, j, i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) completed(k + 1, j + 1, i + 1) = checked;
    });
    step.failure = inspect(cs_, nz, ny, nx, 2, -1);
    if (step.failure.status != Status::ok) return step;
    const Real weight = -0.5 * step.dt;
    step.boundary_change = {weight * (edge0.D + edge1.D),
                            weight * (edge0.Sx + edge1.Sx),
                            weight * (edge0.Sy + edge1.Sy),
                            weight * (edge0.Sz + edge1.Sz),
                            weight * (edge0.tau + edge1.tau)};
    std::swap(cells_, final_);
    step.after = totals();
    return step;
  }

 private:
  Failure inspect(StatusView view, int nk, int nj, int ni, int stage, int axis) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    for (int k = 0; k < nk; ++k) for (int j = 0; j < nj; ++j)
      for (int i = 0; i < ni; ++i)
        if (host(k, j, i) != 0)
          return {Status::physics_failure, static_cast<srhd::Status>(host(k, j, i)),
                  stage, axis, i, j, k};
    return {};
  }

  int nx_, ny_, nz_;
  Real dx_, dy_, dz_;
  GammaLaw eos_;
  std::array<Boundary, 6> boundary_;
  Real cfl_;
  VelocityReconstruction reconstruction_;
  bool loaded_ = false;
  CellView cells_, stage1_, final_, fx_, fy_, fz_;
  PrimitiveView primitive_;
  SlopeView sx_, sy_, sz_;
  StatusView cs_, xs_, ys_, zs_;
  RateView rates_;
#if defined(LICH_TEST_3D_STAGE_FAULTS)
  int test_fault_stage_ = 0;
#endif
};

}  // namespace lich::solver3d
