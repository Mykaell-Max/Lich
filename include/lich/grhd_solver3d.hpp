#pragma once

#include <lich/grhd.hpp>
#include <lich/solver3d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

// Finite-volume GRHD in a stationary prescribed metric:
//   d/dt Ubar + d/dx^i Fbar^i = Sbar,  Ubar = sqrt(gamma)(D,S_j,tau),
// R8; R9 section 2.1.3; R28 section 3. PLM/minmod, HLLE and SSPRK2 as in the
// SRHD 3D solver. Both states of a face use the same face-centre metric; the
// geometric source uses the cell-centre metric (R29 section 3.6).
//
// Metric is a trivially copyable device-callable type:
//   KOKKOS_INLINE_FUNCTION grhd::MetricPoint operator()(Real, Real, Real) const;
namespace lich::grhd_solver3d {

using grhd::Densitized;
using grhd::Geometry;
using grhd::MetricPoint;
using grhd::Primitive;
using solver3d::Boundary;
using solver3d::Policy3D;
using solver3d::VelocityReconstruction;
using srhd::GammaLaw;

enum class Status : int {
  ok, invalid_configuration, incompatible_boundary_metric,
  invalid_initial_state, physics_failure, invalid_timestep
};

struct Failure {
  Status status = Status::ok;
  grhd::Status physics = grhd::Status::ok;
  srhd::Status pressure = srhd::Status::ok;
  int stage = 0, axis = -1, i = -1, j = -1, k = -1;
};

struct Step {
  Failure failure{};
  Real dt = 0, max_rate = 0;
  // Largest |source| component seen in either stage.
  Real max_source = 0;
  // after - before = boundary_change + source_change up to rounding.
  Densitized before{}, after{}, boundary_change{}, source_change{};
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

// A kernel status holds the GRHD status and, for recovery, the pressure status.
KOKKOS_INLINE_FUNCTION
int encode(grhd::Status status, srhd::Status pressure = srhd::Status::ok) {
  return 16 * static_cast<int>(status) + static_cast<int>(pressure);
}

KOKKOS_INLINE_FUNCTION
Primitive limited_slope(Primitive left, Primitive center, Primitive right) {
  using solver2d::minmod;
  Primitive s{};
  s.rho = minmod(center.rho - left.rho, right.rho - center.rho);
  for (int a = 0; a < 3; ++a)
    s.v[a] = minmod(center.v[a] - left.v[a], right.v[a] - center.v[a]);
  s.p = minmod(center.p - left.p, right.p - center.p);
  return s;
}

KOKKOS_INLINE_FUNCTION
Primitive reconstructed(Primitive center, Primitive slope, Real sign) {
  Primitive r{};
  r.rho = center.rho + sign * slope.rho;
  for (int a = 0; a < 3; ++a) r.v[a] = center.v[a] + sign * slope.v[a];
  r.p = center.p + sign * slope.p;
  return r;
}

KOKKOS_INLINE_FUNCTION
Real contract(const MetricPoint& m, const Real (&a)[3]) {
  Real sum = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) sum += m.gamma[i][j] * a[i] * a[j];
  return sum;
}

// In spatial_four_velocity mode v[] carries W v^i between these two functions.
// The inverse uses the face metric and is subluminal for any SPD metric.
KOKKOS_INLINE_FUNCTION
Primitive to_reconstruction(Primitive p, const MetricPoint& m,
                            VelocityReconstruction mode) {
  if (mode == VelocityReconstruction::primitive_velocity) return p;
  const Real w = 1.0 / Kokkos::sqrt(1.0 - contract(m, p.v));
  for (int a = 0; a < 3; ++a) p.v[a] *= w;
  return p;
}

KOKKOS_INLINE_FUNCTION
Primitive from_reconstruction(Primitive q, const MetricPoint& m,
                              VelocityReconstruction mode) {
  if (mode == VelocityReconstruction::primitive_velocity) return q;
  const Real u2 = contract(m, q.v);
  if (!Kokkos::isfinite(u2) || !(u2 >= 0))
    return q;  // Left invalid for the face-state check to reject.
  const Real divisor = Kokkos::sqrt(1.0 + u2);
  for (int a = 0; a < 3; ++a) q.v[a] /= divisor;
  return q;
}

KOKKOS_INLINE_FUNCTION
Real hlle_component(Real am, Real ap, Real fl, Real fr, Real ul, Real ur) {
  return (ap * fl - am * fr + ap * am * (ur - ul)) / (ap - am);
}

// HLLE for densitized variables with coordinate speeds.
KOKKOS_INLINE_FUNCTION
grhd::Result<Densitized> hlle(Primitive left, Primitive right,
                              const Geometry& g, GammaLaw eos, int axis) {
  const auto ul = grhd::to_conserved(left, g, eos);
  if (ul.status != grhd::Status::ok) return ul;
  const auto ur = grhd::to_conserved(right, g, eos);
  if (ur.status != grhd::Status::ok) return ur;
  const auto fl = grhd::coordinate_flux(left, g, eos, axis);
  if (fl.status != grhd::Status::ok) return fl;
  const auto fr = grhd::coordinate_flux(right, g, eos, axis);
  if (fr.status != grhd::Status::ok) return fr;
  const auto sl = grhd::characteristic_speeds(left, g, eos, axis);
  if (sl.status != grhd::Status::ok) return {sl.status, {}};
  const auto sr = grhd::characteristic_speeds(right, g, eos, axis);
  if (sr.status != grhd::Status::ok) return {sr.status, {}};
  Real am = 0, ap = 0;
  if (sl.value.minus < am) am = sl.value.minus;
  if (sr.value.minus < am) am = sr.value.minus;
  if (sl.value.plus > ap) ap = sl.value.plus;
  if (sr.value.plus > ap) ap = sr.value.plus;
  if (!(ap - am > 0 && Kokkos::isfinite(ap - am)))
    return {grhd::Status::arithmetic_failure, {}};
  Densitized f{};
  f.D = hlle_component(am, ap, fl.value.D, fr.value.D, ul.value.D, ur.value.D);
  for (int a = 0; a < 3; ++a)
    f.S[a] = hlle_component(am, ap, fl.value.S[a], fr.value.S[a],
                            ul.value.S[a], ur.value.S[a]);
  f.tau = hlle_component(am, ap, fl.value.tau, fr.value.tau,
                         ul.value.tau, ur.value.tau);
  if (!grhd::finite(f)) return {grhd::Status::arithmetic_failure, {}};
  return {grhd::Status::ok, f};
}

KOKKOS_INLINE_FUNCTION
Real update_component(Real u, Real xl, Real xr, Real yl, Real yr, Real zl,
                      Real zr, Real rx, Real ry, Real rz, Real source) {
  return u - rx * (xr - xl) - ry * (yr - yl) - rz * (zr - zl) + source;
}

KOKKOS_INLINE_FUNCTION
Densitized update(Densitized u, Densitized xl, Densitized xr, Densitized yl,
                  Densitized yr, Densitized zl, Densitized zr, Real rx,
                  Real ry, Real rz, Densitized source, Real dt) {
  Densitized r{};
  r.D = update_component(u.D, xl.D, xr.D, yl.D, yr.D, zl.D, zr.D, rx, ry, rz,
                         dt * source.D);
  for (int a = 0; a < 3; ++a)
    r.S[a] = update_component(u.S[a], xl.S[a], xr.S[a], yl.S[a], yr.S[a],
                              zl.S[a], zr.S[a], rx, ry, rz, dt * source.S[a]);
  r.tau = update_component(u.tau, xl.tau, xr.tau, yl.tau, yr.tau, zl.tau,
                           zr.tau, rx, ry, rz, dt * source.tau);
  return r;
}

KOKKOS_INLINE_FUNCTION
Densitized average(Densitized a, Densitized b) {
  Densitized r{};
  r.D = 0.5 * a.D + 0.5 * b.D;
  for (int c = 0; c < 3; ++c) r.S[c] = 0.5 * a.S[c] + 0.5 * b.S[c];
  r.tau = 0.5 * a.tau + 0.5 * b.tau;
  return r;
}

inline void add_scaled(Densitized& sum, const Densitized& a, Real scale) {
  sum.D += scale * a.D;
  for (int c = 0; c < 3; ++c) sum.S[c] += scale * a.S[c];
  sum.tau += scale * a.tau;
}

template <typename Metric>
class Solver {
 public:
  using CellView = Kokkos::View<Densitized***, Kokkos::LayoutRight, MemorySpace>;
  using PrimitiveView = Kokkos::View<Primitive***, Kokkos::LayoutRight, MemorySpace>;
  using StatusView = solver3d::StatusView;
  using RateView = solver3d::RateView;

  Solver(std::array<int, 3> cells, std::array<Real, 3> lower,
         std::array<Real, 3> upper, GammaLaw eos,
         std::array<Boundary, 6> boundary, Metric metric, Real cfl = 0.4,
         VelocityReconstruction reconstruction =
             VelocityReconstruction::primitive_velocity)
      : nx_(cells[0]), ny_(cells[1]), nz_(cells[2]),
        x0_(lower[0]), y0_(lower[1]), z0_(lower[2]),
        dx_(cells[0] > 0 ? (upper[0] - lower[0]) / cells[0] : 0),
        dy_(cells[1] > 0 ? (upper[1] - lower[1]) / cells[1] : 0),
        dz_(cells[2] > 0 ? (upper[2] - lower[2]) / cells[2] : 0),
        eos_(eos), boundary_(boundary), metric_(metric), cfl_(cfl),
        reconstruction_(reconstruction) {}

  Real dx() const { return dx_; }
  Real dy() const { return dy_; }
  Real dz() const { return dz_; }

#if defined(LICH_TEST_GRHD3D_STAGE_FAULTS)
  void set_test_fault_stage(int stage) { test_fault_stage_ = stage; }
#endif

  // Point primitives at cell centres, x fastest.
  Failure load(const std::vector<Primitive>& initial) {
    const GammaLaw eos = eos_;
    return load_states(initial, [eos](const Primitive& p, const Geometry& g) {
      return grhd::to_conserved(p, g, eos);
    });
  }

  // Cell averages of the densitized state, x fastest. Each must be recoverable
  // with the cell-centre metric.
  Failure load_averages(const std::vector<Densitized>& initial) {
    const GammaLaw eos = eos_;
    return load_states(initial, [eos](const Densitized& u, const Geometry& g) {
      return grhd::Result<Densitized>{grhd::recover(u, g, eos).status, u};
    });
  }

  std::vector<Densitized> cells() const {
    if (!loaded_) return {};
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells_);
    std::vector<Densitized> result(static_cast<std::size_t>(nx_) * ny_ * nz_);
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i)
        result[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i] = host(k, j, i);
    return result;
  }

  // Recovered at cell centres on the host. Empty if any cell fails.
  std::vector<Primitive> primitives() const {
    const auto state = cells();
    std::vector<Primitive> result(state.size());
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i) {
        const std::size_t c = (static_cast<std::size_t>(k) * ny_ + j) * nx_ + i;
        if (c >= state.size()) return {};
        const auto g = grhd::prepare(metric_(x0_ + (i + 0.5) * dx_,
                                             y0_ + (j + 0.5) * dy_,
                                             z0_ + (k + 0.5) * dz_));
        if (g.status != grhd::Status::ok) return {};
        const auto p = grhd::recover(state[c], g.value, eos_);
        if (p.status != grhd::Status::ok) return {};
        result[c] = p.value;
      }
    return result;
  }

  Densitized totals() const {
    Densitized sum{};
    const Real volume = dx_ * dy_ * dz_;
    for (const auto& u : cells()) add_scaled(sum, u, volume);
    return sum;
  }

  Step advance(Real remaining) {
    Step step{};
    if (!loaded_ || !(remaining > 0 && std::isfinite(remaining))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    step.before = totals();
    step.failure = stage_operator(cells_, 0);
    if (step.failure.status != Status::ok) return step;
    step.failure = time_step(remaining, step);
    if (step.failure.status != Status::ok) return step;
    add_scaled(step.boundary_change, edge_difference(), -0.5 * step.dt);
    add_scaled(step.source_change, source_integral(step.max_source), 0.5 * step.dt);

    step.failure = euler(cells_, cells_, stage1_, step.dt, 1);
    if (step.failure.status != Status::ok) return step;
    step.failure = stage_operator(stage1_, 1);
    if (step.failure.status != Status::ok) return step;
    add_scaled(step.boundary_change, edge_difference(), -0.5 * step.dt);
    add_scaled(step.source_change, source_integral(step.max_source), 0.5 * step.dt);
    step.failure = euler(cells_, stage1_, final_, step.dt, 2);
    if (step.failure.status != Status::ok) return step;

    std::swap(cells_, final_);
    step.after = totals();
    return step;
  }

  // Lambda-containing methods are public for nvcc extended-lambda compatibility.

  // Recovery, geometric source, ghost primitives and the three face fluxes.
  Failure stage_operator(CellView input, int stage) {
    const int nx = nx_, ny = ny_, nz = nz_;
    const Real x0 = x0_, y0 = y0_, z0 = z0_, dx = dx_, dy = dy_, dz = dz_;
    const GammaLaw eos = eos_;
    const Metric metric = metric_;
    const VelocityReconstruction mode = reconstruction_;
    auto p = primitive_, q = reconstruction_state_;
    auto source = source_;
    auto status = cell_status_;
    Kokkos::parallel_for("grhd_recover_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const auto g = grhd::prepare(metric(x0 + (i + 0.5) * dx,
                                          y0 + (j + 0.5) * dy,
                                          z0 + (k + 0.5) * dz));
      if (g.status != grhd::Status::ok) {
        status(k, j, i) = encode(g.status);
        return;
      }
      const auto r = grhd::recover(input(k, j, i), g.value, eos);
      if (r.status != grhd::Status::ok) {
        status(k, j, i) = encode(r.status, r.pressure_status);
        return;
      }
      const auto s = grhd::geometric_source(r.value, g.value, eos);
      status(k, j, i) = encode(s.status);
      if (s.status != grhd::Status::ok) return;
      p(k + 1, j + 1, i + 1) = r.value;
      source(k, j, i) = s.value;
    });
    Failure failure = inspect(cell_status_, nz, ny, nx, stage, -1);
    if (failure.status != Status::ok) return failure;
    for (int axis = 0; axis < 3; ++axis) fill_ghosts(primitive_, axis, false);
    // Edge and corner ghosts are not used by the dimension-by-dimension stencil.
    Kokkos::parallel_for("grhd_to_reconstruction_3d",
                         Policy3D({0, 0, 0}, {nz + 2, ny + 2, nx + 2}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      q(k, j, i) = to_reconstruction(p(k, j, i),
                                     metric(x0 + (i - 0.5) * dx,
                                            y0 + (j - 0.5) * dy,
                                            z0 + (k - 0.5) * dz), mode);
    });
    for (int axis = 0; axis < 3; ++axis) {
      failure = face_fluxes(axis, stage);
      if (failure.status != Status::ok) return failure;
    }
    return {};
  }

  // Ghost layer of one axis. Values are copied for periodic and outflow and
  // mirrored for reflecting. Slopes are copied for periodic, otherwise zero.
  void fill_ghosts(PrimitiveView view, int axis, bool slopes) {
    const int n[3] = {nx_, ny_, nz_};
    const int last = n[axis];
    const bool plo = boundary_[2 * axis] == Boundary::periodic;
    const bool phi = boundary_[2 * axis + 1] == Boundary::periodic;
    const bool rlo = boundary_[2 * axis] == Boundary::reflecting;
    const bool rhi = boundary_[2 * axis + 1] == Boundary::reflecting;
    const int na = axis == 0 ? ny_ : nx_;
    const int nb = axis == 2 ? ny_ : nz_;
    Kokkos::parallel_for("grhd_ghosts_3d", Policy3D({0, 1, 1}, {2, nb + 1, na + 1}),
                         KOKKOS_LAMBDA(int side, int b, int a) {
      const bool periodic = side == 0 ? plo : phi;
      const bool reflecting = side == 0 ? rlo : rhi;
      const int ghost = side == 0 ? 0 : last + 1;
      const int from = side == 0 ? (periodic ? last : 1) : (periodic ? 1 : last);
      Primitive value = axis == 0 ? view(b, a, from)
                      : axis == 1 ? view(b, from, a) : view(from, b, a);
      if (slopes && !periodic) value = Primitive{};
      if (!slopes && reflecting) value.v[axis] = -value.v[axis];
      if (axis == 0) view(b, a, ghost) = value;
      else if (axis == 1) view(b, ghost, a) = value;
      else view(ghost, b, a) = value;
    });
  }

  Failure face_fluxes(int axis, int stage) {
    const int nx = nx_, ny = ny_, nz = nz_;
    const Real x0 = x0_, y0 = y0_, z0 = z0_, dx = dx_, dy = dy_, dz = dz_;
    const GammaLaw eos = eos_;
    const Metric metric = metric_;
    const VelocityReconstruction mode = reconstruction_;
    const int ax = axis == 0 ? 1 : 0, ay = axis == 1 ? 1 : 0, az = axis == 2 ? 1 : 0;
    auto q = reconstruction_state_, s = slope_;
    Kokkos::parallel_for("grhd_slopes_3d",
                         Policy3D({1, 1, 1}, {nz + 1, ny + 1, nx + 1}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      s(k, j, i) = limited_slope(q(k - az, j - ay, i - ax), q(k, j, i),
                                 q(k + az, j + ay, i + ax));
    });
    fill_ghosts(slope_, axis, true);
    const bool rlo = boundary_[2 * axis] == Boundary::reflecting;
    const bool rhi = boundary_[2 * axis + 1] == Boundary::reflecting;
    const int last = axis == 0 ? nx : axis == 1 ? ny : nz;
    auto flux = flux_[axis];
    auto status = face_status_[axis];
    Kokkos::parallel_for("grhd_faces_3d",
                         Policy3D({0, 0, 0}, {nz + az, ny + ay, nx + ax}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const MetricPoint m = metric(x0 + (i + (ax == 1 ? 0.0 : 0.5)) * dx,
                                   y0 + (j + (ay == 1 ? 0.0 : 0.5)) * dy,
                                   z0 + (k + (az == 1 ? 0.0 : 0.5)) * dz);
      const auto g = grhd::prepare(m);
      if (g.status != grhd::Status::ok) {
        status(k, j, i) = encode(g.status);
        return;
      }
      Primitive left = from_reconstruction(reconstructed(
          q(k + 1 - az, j + 1 - ay, i + 1 - ax),
          s(k + 1 - az, j + 1 - ay, i + 1 - ax), 0.5), m, mode);
      Primitive right = from_reconstruction(reconstructed(
          q(k + 1, j + 1, i + 1), s(k + 1, j + 1, i + 1), -0.5), m, mode);
      const int face = axis == 0 ? i : axis == 1 ? j : k;
      if (face == 0 && rlo) { left = right; left.v[axis] = -right.v[axis]; }
      if (face == last && rhi) { right = left; right.v[axis] = -left.v[axis]; }
      const auto f = hlle(left, right, g.value, eos, axis);
      status(k, j, i) = encode(f.status);
      if (f.status == grhd::Status::ok) flux(k, j, i) = f.value;
    });
    return inspect(face_status_[axis], nz + az, ny + ay, nx + ax, stage, axis);
  }

  Failure time_step(Real remaining, Step& step) {
    const int nx = nx_, ny = ny_, nz = nz_;
    const Real x0 = x0_, y0 = y0_, z0 = z0_, dx = dx_, dy = dy_, dz = dz_;
    const Real ix = 1 / dx_, iy = 1 / dy_, iz = 1 / dz_;
    const GammaLaw eos = eos_;
    const Metric metric = metric_;
    auto p = primitive_;
    auto status = cell_status_;
    auto rates = rates_;
    Kokkos::parallel_for("grhd_cfl_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      const auto g = grhd::prepare(metric(x0 + (i + 0.5) * dx,
                                          y0 + (j + 0.5) * dy,
                                          z0 + (k + 0.5) * dz));
      if (g.status != grhd::Status::ok) {
        status(k, j, i) = encode(g.status);
        return;
      }
      const Real inverse_width[3] = {ix, iy, iz};
      Real rate = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        const auto w = grhd::characteristic_speeds(p(k + 1, j + 1, i + 1),
                                                   g.value, eos, axis);
        if (w.status != grhd::Status::ok) {
          status(k, j, i) = encode(w.status);
          return;
        }
        const Real minus = Kokkos::fabs(w.value.minus);
        const Real plus = Kokkos::fabs(w.value.plus);
        rate += (minus > plus ? minus : plus) * inverse_width[axis];
      }
      status(k, j, i) = encode(grhd::Status::ok);
      rates(k, j, i) = rate;
    });
    const Failure failure = inspect(cell_status_, nz, ny, nx, 0, -1);
    if (failure.status != Status::ok) return failure;
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rates_);
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const Real rate = host(k, j, i);
        if (!(rate > 0 && std::isfinite(rate)))
          return {Status::invalid_timestep, grhd::Status::arithmetic_failure,
                  srhd::Status::ok, 0, -1, i, j, k};
        step.max_rate = std::max(step.max_rate, rate);
      }
    step.dt = std::min(remaining, cfl_ / step.max_rate);
    if (!(step.dt > 0 && std::isfinite(step.dt)))
      return {Status::invalid_timestep};
    return {};
  }

  // Stage 1: output = base + dt L(base). Stage 2: output is the average of
  // original and base + dt L(base). The result must be recoverable.
  Failure euler(CellView original, CellView base, CellView output, Real dt,
                int stage) {
    const int nx = nx_, ny = ny_, nz = nz_;
    const Real x0 = x0_, y0 = y0_, z0 = z0_, dx = dx_, dy = dy_, dz = dz_;
    const Real rx = dt * (1 / dx_), ry = dt * (1 / dy_), rz = dt * (1 / dz_);
    const GammaLaw eos = eos_;
    const Metric metric = metric_;
    const bool second = stage == 2;
    auto fx = flux_[0], fy = flux_[1], fz = flux_[2];
    auto source = source_;
    auto status = cell_status_;
#if defined(LICH_TEST_GRHD3D_STAGE_FAULTS)
    const bool fault = test_fault_stage_ == stage;
#endif
    Kokkos::parallel_for("grhd_update_3d", Policy3D({0, 0, 0}, {nz, ny, nx}),
                         KOKKOS_LAMBDA(int k, int j, int i) {
      Densitized next = update(base(k, j, i), fx(k, j, i), fx(k, j, i + 1),
                               fy(k, j, i), fy(k, j + 1, i), fz(k, j, i),
                               fz(k + 1, j, i), rx, ry, rz, source(k, j, i), dt);
      if (second) next = average(original(k, j, i), next);
#if defined(LICH_TEST_GRHD3D_STAGE_FAULTS)
      if (fault && i == 0 && j == 0 && k == 0) next = Densitized{};
#endif
      const auto g = grhd::prepare(metric(x0 + (i + 0.5) * dx,
                                          y0 + (j + 0.5) * dy,
                                          z0 + (k + 0.5) * dz));
      if (g.status != grhd::Status::ok) {
        status(k, j, i) = encode(g.status);
        return;
      }
      const auto r = grhd::recover(next, g.value, eos);
      status(k, j, i) = r.status == grhd::Status::ok
                            ? encode(r.status)
                            : encode(r.status, r.pressure_status);
      if (r.status == grhd::Status::ok) output(k, j, i) = next;
    });
    return inspect(cell_status_, nz, ny, nx, stage, -1);
  }

 private:
  template <typename State, typename Convert>
  Failure load_states(const std::vector<State>& initial, Convert convert) {
    loaded_ = false;
    const Failure configuration = check_configuration();
    if (configuration.status != Status::ok) return configuration;
    if (initial.size() != static_cast<std::size_t>(nx_) * ny_ * nz_)
      return {Status::invalid_configuration};
    allocate();
    auto host = Kokkos::create_mirror_view(cells_);
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i) {
        const auto g = grhd::prepare(metric_(x0_ + (i + 0.5) * dx_,
                                             y0_ + (j + 0.5) * dy_,
                                             z0_ + (k + 0.5) * dz_));
        if (g.status != grhd::Status::ok)
          return {Status::invalid_initial_state, g.status, srhd::Status::ok,
                  0, -1, i, j, k};
        const grhd::Result<Densitized> u = convert(
            initial[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i], g.value);
        if (u.status != grhd::Status::ok)
          return {Status::invalid_initial_state, u.status, srhd::Status::ok,
                  0, -1, i, j, k};
        host(k, j, i) = u.value;
      }
    Kokkos::deep_copy(cells_, host);
    loaded_ = true;
    return {};
  }

  void allocate() {
    const int gx = nx_ + 2, gy = ny_ + 2, gz = nz_ + 2;
    cells_ = CellView("grhd_cells", nz_, ny_, nx_);
    stage1_ = CellView("grhd_stage1", nz_, ny_, nx_);
    final_ = CellView("grhd_final", nz_, ny_, nx_);
    source_ = CellView("grhd_source", nz_, ny_, nx_);
    primitive_ = PrimitiveView("grhd_primitive", gz, gy, gx);
    reconstruction_state_ = PrimitiveView("grhd_reconstruction", gz, gy, gx);
    slope_ = PrimitiveView("grhd_slope", gz, gy, gx);
    cell_status_ = StatusView("grhd_cell_status", nz_, ny_, nx_);
    rates_ = RateView("grhd_rate", nz_, ny_, nx_);
    for (int a = 0; a < 3; ++a) {
      const int fz = nz_ + (a == 2), fy = ny_ + (a == 1), fx = nx_ + (a == 0);
      flux_[a] = CellView("grhd_flux", fz, fy, fx);
      face_status_[a] = StatusView("grhd_face_status", fz, fy, fx);
    }
  }

  Failure check_configuration() const {
    if (nx_ < 2 || ny_ < 2 || nz_ < 2 ||
        !(dx_ > 0 && dy_ > 0 && dz_ > 0 && std::isfinite(dx_) &&
          std::isfinite(dy_) && std::isfinite(dz_)) ||
        !(std::isfinite(x0_) && std::isfinite(y0_) && std::isfinite(z0_)) ||
        !srhd::valid_eos(eos_) ||
        !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
        (reconstruction_ != VelocityReconstruction::primitive_velocity &&
         reconstruction_ != VelocityReconstruction::spatial_four_velocity))
      return {Status::invalid_configuration};
    for (const Boundary b : boundary_)
      if (b != Boundary::periodic && b != Boundary::outflow &&
          b != Boundary::reflecting) return {Status::invalid_configuration};
    for (int axis = 0; axis < 3; ++axis) {
      const Boundary lower = boundary_[2 * axis], upper = boundary_[2 * axis + 1];
      if ((lower == Boundary::periodic) != (upper == Boundary::periodic))
        return {Status::invalid_configuration};
      const Failure failure = check_boundary_metric(axis, lower, upper);
      if (failure.status != Status::ok) return failure;
    }
    return {};
  }

  // Periodic: the metric must repeat, to 1e-12 scaled, at the outer faces and
  // ghost centres. Reflecting: v^n -> -v^n is a symmetry of the face metric
  // only without normal shift and normal-tangential metric components.
  Failure check_boundary_metric(int axis, Boundary lower, Boundary upper) const {
    const int n[3] = {nx_, ny_, nz_};
    const Real origin[3] = {x0_, y0_, z0_}, width[3] = {dx_, dy_, dz_};
    const int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
    const auto at = [&](Real normal, int ia, int ib) {
      Real x[3]{};
      x[axis] = origin[axis] + normal * width[axis];
      x[a] = origin[a] + (ia + 0.5) * width[a];
      x[b] = origin[b] + (ib + 0.5) * width[b];
      return metric_(x[0], x[1], x[2]);
    };
    for (int ib = 0; ib < n[b]; ++ib) for (int ia = 0; ia < n[a]; ++ia) {
      int cell[3]{};
      cell[a] = ia;
      cell[b] = ib;
      const Failure failed{Status::incompatible_boundary_metric,
                           grhd::Status::invalid_metric, srhd::Status::ok,
                           0, axis, cell[0], cell[1], cell[2]};
      if (lower == Boundary::periodic) {
        const Real first[3] = {0.0, -0.5, 0.5};
        for (const Real f : first)
          if (!same_metric(at(f, ia, ib), at(f + n[axis], ia, ib))) return failed;
      }
      for (int side = 0; side < 2; ++side) {
        if ((side == 0 ? lower : upper) != Boundary::reflecting) continue;
        const MetricPoint m = at(side == 0 ? 0.0 : n[axis], ia, ib);
        if (m.beta[axis] != 0.0 || m.gamma[axis][a] != 0.0 ||
            m.gamma[axis][b] != 0.0) return failed;
      }
    }
    return {};
  }

  static bool same_metric(const MetricPoint& p, const MetricPoint& q) {
    const auto close = [](Real x, Real y) {
      return std::abs(x - y) <=
             1e-12 * std::max({Real(1), std::abs(x), std::abs(y)});
    };
    bool same = close(p.alpha, q.alpha);
    for (int i = 0; i < 3; ++i) {
      same = same && close(p.beta[i], q.beta[i]);
      for (int j = 0; j < 3; ++j) same = same && close(p.gamma[i][j], q.gamma[i][j]);
    }
    return same;
  }

  Failure inspect(StatusView view, int nk, int nj, int ni, int stage,
                  int axis) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    for (int k = 0; k < nk; ++k) for (int j = 0; j < nj; ++j)
      for (int i = 0; i < ni; ++i)
        if (host(k, j, i) != 0)
          return {Status::physics_failure,
                  static_cast<grhd::Status>(host(k, j, i) / 16),
                  static_cast<srhd::Status>(host(k, j, i) % 16),
                  stage, axis, i, j, k};
    return {};
  }

  // Integral of outward flux over the domain boundary.
  Densitized edge_difference() const {
    Densitized result{};
    const Real area[3] = {dy_ * dz_, dx_ * dz_, dx_ * dy_};
    const int n[3] = {nx_, ny_, nz_};
    for (int axis = 0; axis < 3; ++axis) {
      auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flux_[axis]);
      const int na = axis == 0 ? ny_ : nx_, nb = axis == 2 ? ny_ : nz_;
      for (int b = 0; b < nb; ++b) for (int a = 0; a < na; ++a) {
        const auto face = [&](int index) -> const Densitized& {
          return axis == 0 ? f(b, a, index)
               : axis == 1 ? f(b, index, a) : f(index, b, a);
        };
        add_scaled(result, face(n[axis]), area[axis]);
        add_scaled(result, face(0), -area[axis]);
      }
    }
    return result;
  }

  Densitized source_integral(Real& largest) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, source_);
    Densitized result{};
    const Real volume = dx_ * dy_ * dz_;
    for (int k = 0; k < nz_; ++k) for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i) {
        const Densitized& s = host(k, j, i);
        add_scaled(result, s, volume);
        largest = std::max({largest, std::abs(s.D), std::abs(s.S[0]),
                            std::abs(s.S[1]), std::abs(s.S[2]), std::abs(s.tau)});
      }
    return result;
  }

  int nx_, ny_, nz_;
  Real x0_, y0_, z0_, dx_, dy_, dz_;
  GammaLaw eos_;
  std::array<Boundary, 6> boundary_;
  Metric metric_;
  Real cfl_;
  VelocityReconstruction reconstruction_;
  bool loaded_ = false;
  CellView cells_, stage1_, final_, source_;
  PrimitiveView primitive_, reconstruction_state_, slope_;
  StatusView cell_status_;
  RateView rates_;
  std::array<CellView, 3> flux_;
  std::array<StatusView, 3> face_status_;
#if defined(LICH_TEST_GRHD3D_STAGE_FAULTS)
  int test_fault_stage_ = 0;
#endif
};

}  // namespace lich::grhd_solver3d
