#pragma once

#include <lich/srhd.hpp>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace lich::solver2d {

using srhd::Conserved;
using srhd::GammaLaw;
using srhd::Primitive;

enum class Boundary : int { periodic, outflow };
enum class Status : int {
  ok, invalid_configuration, invalid_initial_state, physics_failure,
  invalid_timestep
};

struct Failure {
  Status status = Status::ok;
  srhd::Status physics = srhd::Status::ok;
  int stage = 0, axis = -1, i = -1, j = -1;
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

struct Slope {
  Real rho, vx, vy, vz, p;
};

KOKKOS_INLINE_FUNCTION
Real minmod(Real a, Real b) {
  if (a > 0 && b > 0) return a < b ? a : b;
  if (a < 0 && b < 0) return a > b ? a : b;
  return 0;
}

KOKKOS_INLINE_FUNCTION
Slope limited_slope(Primitive left, Primitive center, Primitive right) {
  return {minmod(center.rho - left.rho, right.rho - center.rho),
          minmod(center.vx - left.vx, right.vx - center.vx),
          minmod(center.vy - left.vy, right.vy - center.vy),
          minmod(center.vz - left.vz, right.vz - center.vz),
          minmod(center.p - left.p, right.p - center.p)};
}

KOKKOS_INLINE_FUNCTION
Primitive reconstructed(Primitive center, Slope slope, Real sign) {
  return {center.rho + sign * slope.rho,
          center.vx + sign * slope.vx,
          center.vy + sign * slope.vy,
          center.vz + sign * slope.vz,
          center.p + sign * slope.p};
}

struct Flux {
  srhd::Status status;
  Conserved value;
};

// R4 section 3.6, with R4 section 9.3 full directional acoustic speeds.
KOKKOS_INLINE_FUNCTION
Flux hlle(Primitive left, Primitive right, GammaLaw eos, int axis) {
  const auto ul = srhd::to_conserved(left, eos);
  if (ul.status != srhd::Status::ok) return {ul.status, {}};
  const auto ur = srhd::to_conserved(right, eos);
  if (ur.status != srhd::Status::ok) return {ur.status, {}};
  const auto fl = srhd::physical_flux(left, eos, axis);
  if (fl.status != srhd::Status::ok) return {fl.status, {}};
  const auto fr = srhd::physical_flux(right, eos, axis);
  if (fr.status != srhd::Status::ok) return {fr.status, {}};
  const auto sl = srhd::characteristic_speeds(left, eos, axis);
  if (sl.status != srhd::Status::ok) return {sl.status, {}};
  const auto sr = srhd::characteristic_speeds(right, eos, axis);
  if (sr.status != srhd::Status::ok) return {sr.status, {}};
  Real am = 0, ap = 0;
  if (sl.value.minus < am) am = sl.value.minus;
  if (sr.value.minus < am) am = sr.value.minus;
  if (sl.value.plus > ap) ap = sl.value.plus;
  if (sr.value.plus > ap) ap = sr.value.plus;
  const Real width = ap - am;
  if (!(width > 0 && Kokkos::isfinite(width)))
    return {srhd::Status::arithmetic_failure, {}};
  const Real product = ap * am;
  const Conserved f{
      (ap * fl.value.D - am * fr.value.D + product * (ur.value.D - ul.value.D)) / width,
      (ap * fl.value.Sx - am * fr.value.Sx + product * (ur.value.Sx - ul.value.Sx)) / width,
      (ap * fl.value.Sy - am * fr.value.Sy + product * (ur.value.Sy - ul.value.Sy)) / width,
      (ap * fl.value.Sz - am * fr.value.Sz + product * (ur.value.Sz - ul.value.Sz)) / width,
      (ap * fl.value.tau - am * fr.value.tau + product * (ur.value.tau - ul.value.tau)) / width};
  if (!Kokkos::isfinite(f.D) || !Kokkos::isfinite(f.Sx) ||
      !Kokkos::isfinite(f.Sy) || !Kokkos::isfinite(f.Sz) ||
      !Kokkos::isfinite(f.tau)) return {srhd::Status::arithmetic_failure, {}};
  return {srhd::Status::ok, f};
}

using CellView = Kokkos::View<Conserved**, Kokkos::LayoutRight, MemorySpace>;
using PrimitiveView = Kokkos::View<Primitive**, Kokkos::LayoutRight, MemorySpace>;
using SlopeView = Kokkos::View<Slope**, Kokkos::LayoutRight, MemorySpace>;
using StatusView = Kokkos::View<int**, Kokkos::LayoutRight, MemorySpace>;
using RateView = Kokkos::View<Real**, Kokkos::LayoutRight, MemorySpace>;
using Policy2D = Kokkos::MDRangePolicy<
    ExecutionSpace,
    Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

class Solver {
 public:
  Solver(int nx, int ny, Real x0, Real x1, Real y0, Real y1, GammaLaw eos,
         Boundary bx, Boundary by, Real cfl = 0.4)
      : nx_(nx), ny_(ny), dx_(nx > 0 ? (x1 - x0) / nx : 0),
        dy_(ny > 0 ? (y1 - y0) / ny : 0), eos_(eos), bx_(bx), by_(by), cfl_(cfl),
        cells_("cells2d", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        stage1_("stage1_2d", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        final_("final2d", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        primitives_("primitives2d", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        slope_x_("slope_x", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        slope_y_("slope_y", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        flux_x_("flux_x", ny > 0 ? ny : 0, nx > 0 ? nx + 1 : 0),
        flux_y_("flux_y", ny > 0 ? ny + 1 : 0, nx > 0 ? nx : 0),
        cell_status_("cell_status2d", ny > 0 ? ny + 2 : 0, nx > 0 ? nx + 2 : 0),
        face_status_x_("face_status_x", ny > 0 ? ny : 0, nx > 0 ? nx + 1 : 0),
        face_status_y_("face_status_y", ny > 0 ? ny + 1 : 0, nx > 0 ? nx : 0),
        rates_("rates2d", ny > 0 ? ny : 0, nx > 0 ? nx : 0) {}

  int nx() const { return nx_; }
  int ny() const { return ny_; }
  Real dx() const { return dx_; }
  Real dy() const { return dy_; }

#if defined(LICH_TEST_2D_STAGE_FAULTS)
  void set_test_fault_stage(int stage) { test_fault_stage_ = stage; }
#endif

  Failure load(const std::vector<Primitive>& initial) {
    loaded_ = false;
    if (nx_ < 2 || ny_ < 2 || !(dx_ > 0 && dy_ > 0 &&
        std::isfinite(dx_) && std::isfinite(dy_)) ||
        !srhd::valid_eos(eos_) || !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
        (bx_ != Boundary::periodic && bx_ != Boundary::outflow) ||
        (by_ != Boundary::periodic && by_ != Boundary::outflow) ||
        initial.size() != static_cast<std::size_t>(nx_) * ny_)
      return {Status::invalid_configuration};
    auto host = Kokkos::create_mirror_view(cells_);
    for (int j = 0; j < ny_ + 2; ++j)
      for (int i = 0; i < nx_ + 2; ++i) host(j, i) = {};
    for (int j = 0; j < ny_; ++j) for (int i = 0; i < nx_; ++i) {
      const auto converted = srhd::to_conserved(initial[j * nx_ + i], eos_);
      if (converted.status != srhd::Status::ok)
        return {Status::invalid_initial_state, converted.status, 0, -1, i, j};
      host(j + 1, i + 1) = converted.value;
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
    std::vector<Conserved> result(static_cast<std::size_t>(nx_) * ny_);
    for (int j = 0; j < ny_; ++j) for (int i = 0; i < nx_; ++i)
      result[j * nx_ + i] = host(j + 1, i + 1);
    return result;
  }

  Conserved totals() const {
    Conserved sum{};
    for (const auto& u : cells()) {
      const Real volume = dx_ * dy_;
      sum.D += volume * u.D;
      sum.Sx += volume * u.Sx;
      sum.Sy += volume * u.Sy;
      sum.Sz += volume * u.Sz;
      sum.tau += volume * u.tau;
    }
    return sum;
  }

  // Public because nvcc extended device lambdas reject private enclosing methods.
  void fill_boundary(CellView input) {
    const int nx = nx_, ny = ny_;
    const bool px = bx_ == Boundary::periodic;
    const bool py = by_ == Boundary::periodic;
    Kokkos::parallel_for("boundary_x_2d", Kokkos::RangePolicy<ExecutionSpace>(0, ny),
                         KOKKOS_LAMBDA(int j) {
      input(j + 1, 0) = input(j + 1, px ? nx : 1);
      input(j + 1, nx + 1) = input(j + 1, px ? 1 : nx);
    });
    Kokkos::parallel_for("boundary_y_2d", Kokkos::RangePolicy<ExecutionSpace>(0, nx + 2),
                         KOKKOS_LAMBDA(int i) {
      input(0, i) = input(py ? ny : 1, i);
      input(ny + 1, i) = input(py ? 1 : ny, i);
    });
  }

  Failure stage_fluxes(CellView input, int stage) {
    fill_boundary(input);
    const int nx = nx_, ny = ny_;
    const bool px = bx_ == Boundary::periodic;
    const bool py = by_ == Boundary::periodic;
    const GammaLaw eos = eos_;
    auto primitive = primitives_;
    auto sx = slope_x_, sy = slope_y_;
    auto cstatus = cell_status_, xs = face_status_x_, ys = face_status_y_;
    auto fx = flux_x_, fy = flux_y_;
    Kokkos::parallel_for("recover_2d", Policy2D({0, 0}, {ny + 2, nx + 2}),
                         KOKKOS_LAMBDA(int j, int i) {
      const auto result = srhd::recover(input(j, i), eos);
      cstatus(j, i) = static_cast<int>(result.status);
      if (result.status == srhd::Status::ok) primitive(j, i) = result.value;
    });
    Failure failure = inspect_cells(ny + 2, nx + 2, stage);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("slopes_2d", Policy2D({1, 1}, {ny + 1, nx + 1}),
                         KOKKOS_LAMBDA(int j, int i) {
      sx(j, i) = limited_slope(primitive(j, i - 1), primitive(j, i),
                               primitive(j, i + 1));
      sy(j, i) = limited_slope(primitive(j - 1, i), primitive(j, i),
                               primitive(j + 1, i));
    });
    Kokkos::parallel_for("faces_x_2d", Policy2D({0, 0}, {ny, nx + 1}),
                         KOKKOS_LAMBDA(int j, int i) {
      const Slope zero{0, 0, 0, 0, 0};
      const Slope ls = i == 0 ? (px ? sx(j + 1, nx) : zero) : sx(j + 1, i);
      const Slope rs = i == nx ? (px ? sx(j + 1, 1) : zero) : sx(j + 1, i + 1);
      const auto face = hlle(reconstructed(primitive(j + 1, i), ls, 0.5),
                             reconstructed(primitive(j + 1, i + 1), rs, -0.5),
                             eos, 0);
      xs(j, i) = static_cast<int>(face.status);
      if (face.status == srhd::Status::ok) fx(j, i) = face.value;
    });
    failure = inspect_faces(face_status_x_, ny, nx + 1, stage, 0);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("faces_y_2d", Policy2D({0, 0}, {ny + 1, nx}),
                         KOKKOS_LAMBDA(int j, int i) {
      const Slope zero{0, 0, 0, 0, 0};
      const Slope ls = j == 0 ? (py ? sy(ny, i + 1) : zero) : sy(j, i + 1);
      const Slope rs = j == ny ? (py ? sy(1, i + 1) : zero) : sy(j + 1, i + 1);
      const auto face = hlle(reconstructed(primitive(j, i + 1), ls, 0.5),
                             reconstructed(primitive(j + 1, i + 1), rs, -0.5),
                             eos, 1);
      ys(j, i) = static_cast<int>(face.status);
      if (face.status == srhd::Status::ok) fy(j, i) = face.value;
    });
    return inspect_faces(face_status_y_, ny + 1, nx, stage, 1);
  }

  Conserved edge_difference() const {
    auto fx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flux_x_);
    auto fy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flux_y_);
    Conserved delta{};
    for (int j = 0; j < ny_; ++j) {
      delta.D += dy_ * (fx(j, nx_).D - fx(j, 0).D);
      delta.Sx += dy_ * (fx(j, nx_).Sx - fx(j, 0).Sx);
      delta.Sy += dy_ * (fx(j, nx_).Sy - fx(j, 0).Sy);
      delta.Sz += dy_ * (fx(j, nx_).Sz - fx(j, 0).Sz);
      delta.tau += dy_ * (fx(j, nx_).tau - fx(j, 0).tau);
    }
    for (int i = 0; i < nx_; ++i) {
      delta.D += dx_ * (fy(ny_, i).D - fy(0, i).D);
      delta.Sx += dx_ * (fy(ny_, i).Sx - fy(0, i).Sx);
      delta.Sy += dx_ * (fy(ny_, i).Sy - fy(0, i).Sy);
      delta.Sz += dx_ * (fy(ny_, i).Sz - fy(0, i).Sz);
      delta.tau += dx_ * (fy(ny_, i).tau - fy(0, i).tau);
    }
    return delta;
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
    const int nx = nx_, ny = ny_;
    const GammaLaw eos = eos_;
    const Real inv_dx = 1.0 / dx_, inv_dy = 1.0 / dy_;
    auto primitive = primitives_;
    auto rate = rates_;
    auto status = cell_status_;
    Kokkos::parallel_for("cfl_2d", Policy2D({0, 0}, {ny, nx}),
                         KOKKOS_LAMBDA(int j, int i) {
      const auto p = primitive(j + 1, i + 1);
      const auto wx = srhd::characteristic_speeds(p, eos, 0);
      const auto wy = srhd::characteristic_speeds(p, eos, 1);
      const auto failed = wx.status != srhd::Status::ok ? wx.status : wy.status;
      status(j, i) = static_cast<int>(failed);
      if (failed == srhd::Status::ok) {
        const Real xm = Kokkos::fabs(wx.value.minus);
        const Real xp = Kokkos::fabs(wx.value.plus);
        const Real ym = Kokkos::fabs(wy.value.minus);
        const Real yp = Kokkos::fabs(wy.value.plus);
        const Real ax = xm > xp ? xm : xp;
        const Real ay = ym > yp ? ym : yp;
        rate(j, i) = ax * inv_dx + ay * inv_dy;
      }
    });
    step.failure = inspect_cells(ny, nx, 0);
    if (step.failure.status != Status::ok) return step;
    auto host_rate = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rates_);
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
      if (!(host_rate(j, i) > 0 && std::isfinite(host_rate(j, i)))) {
        step.failure = {Status::invalid_timestep,
                        srhd::Status::arithmetic_failure, 0, -1, i, j};
        return step;
      }
      step.max_rate = std::max(step.max_rate, host_rate(j, i));
    }
    step.dt = std::min(remaining, cfl_ / step.max_rate);
    if (!(step.dt > 0 && std::isfinite(step.dt))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    const Conserved edge0 = edge_difference();
    const Real rx = step.dt * inv_dx, ry = step.dt * inv_dy;
    auto original = cells_, intermediate = stage1_, completed = final_;
    auto fx = flux_x_, fy = flux_y_;
#if defined(LICH_TEST_2D_STAGE_FAULTS)
    const int test_fault_stage = test_fault_stage_;
#endif
    Kokkos::parallel_for("stage1_2d", Policy2D({0, 0}, {ny, nx}),
                         KOKKOS_LAMBDA(int j, int i) {
      const Conserved u = original(j + 1, i + 1);
      const Conserved xl = fx(j, i), xr = fx(j, i + 1);
      const Conserved yl = fy(j, i), yr = fy(j + 1, i);
      const Conserved next{
          u.D - rx * (xr.D - xl.D) - ry * (yr.D - yl.D),
          u.Sx - rx * (xr.Sx - xl.Sx) - ry * (yr.Sx - yl.Sx),
          u.Sy - rx * (xr.Sy - xl.Sy) - ry * (yr.Sy - yl.Sy),
          u.Sz - rx * (xr.Sz - xl.Sz) - ry * (yr.Sz - yl.Sz),
          u.tau - rx * (xr.tau - xl.tau) - ry * (yr.tau - yl.tau)};
#if defined(LICH_TEST_2D_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 1 && i == 0 && j == 0
          ? Conserved{0, 0, 0, 0, 0} : next;
#else
      const Conserved checked = next;
#endif
      const auto recovered = srhd::recover(checked, eos);
      status(j, i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) intermediate(j + 1, i + 1) = checked;
    });
    step.failure = inspect_cells(ny, nx, 1);
    if (step.failure.status != Status::ok) return step;
    step.failure = stage_fluxes(stage1_, 1);
    if (step.failure.status != Status::ok) return step;
    const Conserved edge1 = edge_difference();
    Kokkos::parallel_for("stage2_2d", Policy2D({0, 0}, {ny, nx}),
                         KOKKOS_LAMBDA(int j, int i) {
      const Conserved u0 = original(j + 1, i + 1);
      const Conserved u1 = intermediate(j + 1, i + 1);
      const Conserved xl = fx(j, i), xr = fx(j, i + 1);
      const Conserved yl = fy(j, i), yr = fy(j + 1, i);
      const Conserved euler{
          u1.D - rx * (xr.D - xl.D) - ry * (yr.D - yl.D),
          u1.Sx - rx * (xr.Sx - xl.Sx) - ry * (yr.Sx - yl.Sx),
          u1.Sy - rx * (xr.Sy - xl.Sy) - ry * (yr.Sy - yl.Sy),
          u1.Sz - rx * (xr.Sz - xl.Sz) - ry * (yr.Sz - yl.Sz),
          u1.tau - rx * (xr.tau - xl.tau) - ry * (yr.tau - yl.tau)};
      const Conserved next{0.5 * u0.D + 0.5 * euler.D,
                            0.5 * u0.Sx + 0.5 * euler.Sx,
                            0.5 * u0.Sy + 0.5 * euler.Sy,
                            0.5 * u0.Sz + 0.5 * euler.Sz,
                            0.5 * u0.tau + 0.5 * euler.tau};
#if defined(LICH_TEST_2D_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 2 && i == 0 && j == 0
          ? Conserved{0, 0, 0, 0, 0} : next;
#else
      const Conserved checked = next;
#endif
      const auto recovered = srhd::recover(checked, eos);
      status(j, i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) completed(j + 1, i + 1) = checked;
    });
    step.failure = inspect_cells(ny, nx, 2);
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
  Failure inspect_cells(int rows, int columns, int stage) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cell_status_);
    for (int j = 0; j < rows; ++j) for (int i = 0; i < columns; ++i)
      if (host(j, i) != 0)
        return {Status::physics_failure, static_cast<srhd::Status>(host(j, i)),
                stage, -1, i, j};
    return {};
  }

  Failure inspect_faces(StatusView status, int rows, int columns, int stage,
                        int axis) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, status);
    for (int j = 0; j < rows; ++j) for (int i = 0; i < columns; ++i)
      if (host(j, i) != 0)
        return {Status::physics_failure, static_cast<srhd::Status>(host(j, i)),
                stage, axis, i, j};
    return {};
  }

  int nx_, ny_;
  Real dx_, dy_;
  GammaLaw eos_;
  Boundary bx_, by_;
  Real cfl_;
  bool loaded_ = false;
  CellView cells_, stage1_, final_, flux_x_, flux_y_;
  PrimitiveView primitives_;
  SlopeView slope_x_, slope_y_;
  StatusView cell_status_, face_status_x_, face_status_y_;
  RateView rates_;
#if defined(LICH_TEST_2D_STAGE_FAULTS)
  int test_fault_stage_ = 0;
#endif
};

}  // namespace lich::solver2d
