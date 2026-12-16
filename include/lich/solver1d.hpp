#pragma once

#include <lich/srhd.hpp>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace lich::solver1d {

using srhd::Conserved;
using srhd::GammaLaw;
using srhd::Primitive;

enum class Boundary : int { periodic, outflow };
enum class Method : int { first_order, plm_ssprk2 };
enum class Status : int {
  ok, invalid_configuration, invalid_initial_state, physics_failure,
  invalid_timestep
};

struct Failure {
  Status status = Status::ok;
  srhd::Status physics = srhd::Status::ok;
  int index = -1;
  int stage = 0;
};

struct Totals {
  Real D = 0, Sx = 0, Sy = 0, Sz = 0, tau = 0;
};

struct Step {
  Failure failure{};
  Real dt = 0;
  Real max_speed = 0;
  Totals before{}, after{}, boundary_change{};
};

// Host-side bookkeeping shared by the executable and rejection regression.
struct Progress {
  Real time = 0;
  int accepted_steps = 0;

  bool accept(const Step& step, Real final_time) {
    if (step.failure.status != Status::ok) return false;
    const Real remaining = final_time - time;
    const Real next_time = time + step.dt;
    if (!(remaining > 0 && step.dt > 0 && step.dt <= remaining &&
          next_time > time && std::isfinite(next_time))) return false;
    time = step.dt == remaining ? final_time : next_time;
    ++accepted_steps;
    return true;
  }
};

struct FaceFlux {
  srhd::Status status;
  Conserved value;
};

struct PrimitiveSlope {
  Real rho, vx, vy, vz, p;
};

// R5, piecewise-linear reconstruction: componentwise minmod on primitive data.
KOKKOS_INLINE_FUNCTION
Real minmod(Real left, Real right) {
  if (left > 0.0 && right > 0.0) return left < right ? left : right;
  if (left < 0.0 && right < 0.0) return left > right ? left : right;
  return 0.0;
}

KOKKOS_INLINE_FUNCTION
PrimitiveSlope limited_slope(Primitive left, Primitive center, Primitive right) {
  return {minmod(center.rho - left.rho, right.rho - center.rho),
          minmod(center.vx - left.vx, right.vx - center.vx),
          minmod(center.vy - left.vy, right.vy - center.vy),
          minmod(center.vz - left.vz, right.vz - center.vz),
          minmod(center.p - left.p, right.p - center.p)};
}

KOKKOS_INLINE_FUNCTION
Primitive reconstructed(Primitive center, PrimitiveSlope slope, Real half_sign) {
  return {center.rho + half_sign * slope.rho,
          center.vx + half_sign * slope.vx,
          center.vy + half_sign * slope.vy,
          center.vz + half_sign * slope.vz,
          center.p + half_sign * slope.p};
}

KOKKOS_INLINE_FUNCTION
Conserved ssprk2_average(Conserved original, Conserved euler_second) {
  return {0.5 * original.D + 0.5 * euler_second.D,
          0.5 * original.Sx + 0.5 * euler_second.Sx,
          0.5 * original.Sy + 0.5 * euler_second.Sy,
          0.5 * original.Sz + 0.5 * euler_second.Sz,
          0.5 * original.tau + 0.5 * euler_second.tau};
}

// R4 section 3.6: HLL/HLLE flux, with all three M2 momentum components.
KOKKOS_INLINE_FUNCTION
FaceFlux hlle(Conserved left, Conserved right, GammaLaw eos) {
  const auto pl = srhd::recover(left, eos);
  if (pl.status != srhd::Status::ok) return {pl.status, {}};
  const auto pr = srhd::recover(right, eos);
  if (pr.status != srhd::Status::ok) return {pr.status, {}};
  const auto fl = srhd::physical_flux(pl.value, eos, 0);
  if (fl.status != srhd::Status::ok) return {fl.status, {}};
  const auto fr = srhd::physical_flux(pr.value, eos, 0);
  if (fr.status != srhd::Status::ok) return {fr.status, {}};
  const auto sl = srhd::characteristic_speeds(pl.value, eos, 0);
  if (sl.status != srhd::Status::ok) return {sl.status, {}};
  const auto sr = srhd::characteristic_speeds(pr.value, eos, 0);
  if (sr.status != srhd::Status::ok) return {sr.status, {}};
  Real am = 0.0, ap = 0.0;
  if (sl.value.minus < am) am = sl.value.minus;
  if (sr.value.minus < am) am = sr.value.minus;
  if (sl.value.plus > ap) ap = sl.value.plus;
  if (sr.value.plus > ap) ap = sr.value.plus;
  const Real denominator = ap - am;
  if (!(denominator > 0.0 && Kokkos::isfinite(denominator)))
    return {srhd::Status::arithmetic_failure, {}};
  const Real diffusion = ap * am;
  const Conserved f{
      (ap * fl.value.D - am * fr.value.D + diffusion * (right.D - left.D)) / denominator,
      (ap * fl.value.Sx - am * fr.value.Sx + diffusion * (right.Sx - left.Sx)) / denominator,
      (ap * fl.value.Sy - am * fr.value.Sy + diffusion * (right.Sy - left.Sy)) / denominator,
      (ap * fl.value.Sz - am * fr.value.Sz + diffusion * (right.Sz - left.Sz)) / denominator,
      (ap * fl.value.tau - am * fr.value.tau + diffusion * (right.tau - left.tau)) / denominator};
  if (!Kokkos::isfinite(f.D) || !Kokkos::isfinite(f.Sx) ||
      !Kokkos::isfinite(f.Sy) || !Kokkos::isfinite(f.Sz) ||
      !Kokkos::isfinite(f.tau)) return {srhd::Status::arithmetic_failure, {}};
  return {srhd::Status::ok, f};
}

class Solver {
 public:
  Solver(int n, Real x0, Real x1, GammaLaw eos, Boundary boundary, Real cfl = 0.4,
         Method method = Method::first_order)
      : n_(n), x0_(x0), dx_(n > 0 ? (x1 - x0) / n : 0), eos_(eos),
        boundary_(boundary), cfl_(cfl), method_(method),
        cells_("cells", n > 0 ? n + 2 : 0), next_("next", n > 0 ? n + 2 : 0),
        faces_("faces", n > 0 ? n + 1 : 0),
        cell_status_("cell_status", n > 0 ? n + 2 : 0),
        face_status_("face_status", n > 0 ? n + 1 : 0),
        speeds_("speeds", n > 0 ? n : 0),
        final_("final", n > 0 && method == Method::plm_ssprk2 ? n + 2 : 0),
        primitives_("primitives", n > 0 && method == Method::plm_ssprk2 ? n + 2 : 0),
        slopes_("slopes", n > 0 && method == Method::plm_ssprk2 ? n + 2 : 0) {}

  int size() const { return n_; }
  Real dx() const { return dx_; }
  Real center(int i) const { return x0_ + (i + 0.5) * dx_; }

#if defined(LICH_TEST_STAGE_FAULTS)
  // Available only to the dedicated M4 test target; absent from production.
  void set_test_fault_stage(int stage) { test_fault_stage_ = stage; }
#endif

  Failure load(const std::vector<Primitive>& initial) {
    loaded_ = false;
    if (n_ < 2 || !(dx_ > 0 && std::isfinite(dx_)) ||
        !srhd::valid_eos(eos_) || !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
        (method_ != Method::first_order && method_ != Method::plm_ssprk2) ||
        initial.size() != static_cast<std::size_t>(n_))
      return {Status::invalid_configuration, srhd::Status::ok, -1};
    auto host = Kokkos::create_mirror_view(cells_);
    for (int i = 0; i < n_; ++i) {
      const auto converted = srhd::to_conserved(initial[i], eos_);
      if (converted.status != srhd::Status::ok)
        return {Status::invalid_initial_state, converted.status, i};
      host(i + 1) = converted.value;
    }
    host(0) = host(boundary_ == Boundary::periodic ? n_ : 1);
    host(n_ + 1) = host(boundary_ == Boundary::periodic ? 1 : n_);
    Kokkos::deep_copy(cells_, host);
    Kokkos::deep_copy(next_, host);
    if (method_ == Method::plm_ssprk2) Kokkos::deep_copy(final_, host);
    loaded_ = true;
    return {};
  }

  std::vector<Conserved> cells() const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells_);
    std::vector<Conserved> result(n_);
    for (int i = 0; i < n_; ++i) result[i] = host(i + 1);
    return result;
  }

  Totals totals() const {
    const auto values = cells();
    Totals total{};
    for (const auto& u : values) {
      total.D += dx_ * u.D;
      total.Sx += dx_ * u.Sx;
      total.Sy += dx_ * u.Sy;
      total.Sz += dx_ * u.Sz;
      total.tau += dx_ * u.tau;
    }
    return total;
  }

  Step advance(Real remaining) {
    if (method_ == Method::plm_ssprk2) return advance_plm(remaining);
    Step step{};
    if (!loaded_ || !(remaining > 0 && std::isfinite(remaining))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    step.before = totals();
    auto cells = cells_;
    auto next = next_;
    auto cell_status = cell_status_;
    auto speeds = speeds_;
    const int n = n_;
    const GammaLaw eos = eos_;
    const int periodic = boundary_ == Boundary::periodic ? 1 : 0;
    Kokkos::parallel_for("boundary", Kokkos::RangePolicy<ExecutionSpace>(0, 2),
                         KOKKOS_LAMBDA(int side) {
      if (side == 0) cells(0) = cells(periodic ? n : 1);
      else cells(n + 1) = cells(periodic ? 1 : n);
    });
    Kokkos::parallel_for("cell_speeds", Kokkos::RangePolicy<ExecutionSpace>(0, n),
                         KOKKOS_LAMBDA(int i) {
      const auto p = srhd::recover(cells(i + 1), eos);
      if (p.status != srhd::Status::ok) {
        cell_status(i) = static_cast<int>(p.status); return;
      }
      const auto wave = srhd::characteristic_speeds(p.value, eos, 0);
      cell_status(i) = static_cast<int>(wave.status);
      if (wave.status == srhd::Status::ok) {
        const Real minus = Kokkos::fabs(wave.value.minus);
        const Real plus = Kokkos::fabs(wave.value.plus);
        speeds(i) = minus > plus ? minus : plus;
      }
    });
    auto statuses = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cell_status_);
    auto speed_values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, speeds_);
    for (int i = 0; i < n; ++i) {
      if (statuses(i) != 0) {
        step.failure = {Status::physics_failure, static_cast<srhd::Status>(statuses(i)), i};
        return step;
      }
      if (!(speed_values(i) > 0 && std::isfinite(speed_values(i)))) {
        step.failure = {Status::invalid_timestep, srhd::Status::arithmetic_failure, i};
        return step;
      }
      step.max_speed = std::max(step.max_speed, speed_values(i));
    }
    step.dt = std::min(remaining, cfl_ * dx_ / step.max_speed);
    if (!(step.dt > 0 && std::isfinite(step.dt))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    auto faces = faces_;
    auto face_status = face_status_;
    Kokkos::parallel_for("hlle_faces", Kokkos::RangePolicy<ExecutionSpace>(0, n + 1),
                         KOKKOS_LAMBDA(int i) {
      const auto flux = hlle(cells(i), cells(i + 1), eos);
      face_status(i) = static_cast<int>(flux.status);
      if (flux.status == srhd::Status::ok) faces(i) = flux.value;
    });
    auto fstatus = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, face_status_);
    for (int i = 0; i <= n; ++i) if (fstatus(i) != 0) {
      step.failure = {Status::physics_failure, static_cast<srhd::Status>(fstatus(i)), i};
      return step;
    }
    auto edge = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, faces_);
    const Real dt = step.dt;
    step.boundary_change = {
        -dt * (edge(n).D - edge(0).D),
        -dt * (edge(n).Sx - edge(0).Sx),
        -dt * (edge(n).Sy - edge(0).Sy),
        -dt * (edge(n).Sz - edge(0).Sz),
        -dt * (edge(n).tau - edge(0).tau)};
    const Real ratio = dt / dx_;
    Kokkos::parallel_for("euler_update", Kokkos::RangePolicy<ExecutionSpace>(0, n),
                         KOKKOS_LAMBDA(int i) {
      const Conserved u = cells(i + 1);
      const Conserved f0 = faces(i), f1 = faces(i + 1);
      const Conserved updated{
          u.D - ratio * (f1.D - f0.D),
          u.Sx - ratio * (f1.Sx - f0.Sx),
          u.Sy - ratio * (f1.Sy - f0.Sy),
          u.Sz - ratio * (f1.Sz - f0.Sz),
          u.tau - ratio * (f1.tau - f0.tau)};
      const auto recovered = srhd::recover(updated, eos);
      cell_status(i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) next(i + 1) = updated;
    });
    statuses = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cell_status_);
    for (int i = 0; i < n; ++i) if (statuses(i) != 0) {
      step.failure = {Status::physics_failure, static_cast<srhd::Status>(statuses(i)), i};
      return step;
    }
    std::swap(cells_, next_);
    step.after = totals();
    return step;
  }

 private:
  Failure inspect_cell_status(int count, int stage) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cell_status_);
    for (int i = 0; i < count; ++i) if (host(i) != 0)
      return {Status::physics_failure, static_cast<srhd::Status>(host(i)), i, stage};
    return {};
  }

  Failure inspect_face_status(int stage) const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, face_status_);
    for (int i = 0; i <= n_; ++i) if (host(i) != 0)
      return {Status::physics_failure, static_cast<srhd::Status>(host(i)), i, stage};
    return {};
  }

 public:
  // nvcc extended device lambdas require a public enclosing member function.
  // These are implementation entry points; advance() remains the mode selector.
  // Reapply boundaries, recover cell primitives, limit slopes, and build
  // one shared HLLE flux at each face of the current SSPRK2 stage.
  Failure plm_faces(Kokkos::View<Conserved*, MemorySpace> input, int stage) {
    const int n = n_;
    const int periodic = boundary_ == Boundary::periodic ? 1 : 0;
    const GammaLaw eos = eos_;
    auto primitive = primitives_;
    auto slope = slopes_;
    auto cell_status = cell_status_;
    auto face_status = face_status_;
    auto faces = faces_;
    Kokkos::parallel_for("plm_boundary", Kokkos::RangePolicy<ExecutionSpace>(0, 2),
                         KOKKOS_LAMBDA(int side) {
      if (side == 0) input(0) = input(periodic ? n : 1);
      else input(n + 1) = input(periodic ? 1 : n);
    });
    Kokkos::parallel_for("plm_recover", Kokkos::RangePolicy<ExecutionSpace>(0, n + 2),
                         KOKKOS_LAMBDA(int i) {
      const auto result = srhd::recover(input(i), eos);
      cell_status(i) = static_cast<int>(result.status);
      if (result.status == srhd::Status::ok) primitive(i) = result.value;
    });
    Failure failure = inspect_cell_status(n + 2, stage);
    if (failure.status != Status::ok) return failure;
    Kokkos::parallel_for("plm_slopes", Kokkos::RangePolicy<ExecutionSpace>(1, n + 1),
                         KOKKOS_LAMBDA(int i) {
      slope(i) = limited_slope(primitive(i - 1), primitive(i), primitive(i + 1));
    });
    Kokkos::parallel_for("plm_faces", Kokkos::RangePolicy<ExecutionSpace>(0, n + 1),
                         KOKKOS_LAMBDA(int i) {
      const PrimitiveSlope zero{0, 0, 0, 0, 0};
      const PrimitiveSlope left_slope = i == 0
          ? (periodic ? slope(n) : zero) : slope(i);
      const PrimitiveSlope right_slope = i == n
          ? (periodic ? slope(1) : zero) : slope(i + 1);
      const Primitive left = reconstructed(primitive(i), left_slope, 0.5);
      const Primitive right = reconstructed(primitive(i + 1), right_slope, -0.5);
      const auto ul = srhd::to_conserved(left, eos);
      if (ul.status != srhd::Status::ok) {
        face_status(i) = static_cast<int>(ul.status); return;
      }
      const auto ur = srhd::to_conserved(right, eos);
      if (ur.status != srhd::Status::ok) {
        face_status(i) = static_cast<int>(ur.status); return;
      }
      const auto flux = hlle(ul.value, ur.value, eos);
      face_status(i) = static_cast<int>(flux.status);
      if (flux.status == srhd::Status::ok) faces(i) = flux.value;
    });
    return inspect_face_status(stage);
  }

  Totals face_difference() const {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, faces_);
    const Conserved left = host(0), right = host(n_);
    return {right.D - left.D, right.Sx - left.Sx, right.Sy - left.Sy,
            right.Sz - left.Sz, right.tau - left.tau};
  }

  Step advance_plm(Real remaining) {
    Step step{};
    if (method_ != Method::plm_ssprk2 || !loaded_ ||
        !(remaining > 0 && std::isfinite(remaining))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    step.before = totals();
    step.failure = plm_faces(cells_, 0);
    if (step.failure.status != Status::ok) return step;
    const int n = n_;
    const GammaLaw eos = eos_;
    auto primitive = primitives_;
    auto speed = speeds_;
    auto cell_status = cell_status_;
    Kokkos::parallel_for("plm_cfl", Kokkos::RangePolicy<ExecutionSpace>(0, n),
                         KOKKOS_LAMBDA(int i) {
      const auto wave = srhd::characteristic_speeds(primitive(i + 1), eos, 0);
      cell_status(i) = static_cast<int>(wave.status);
      if (wave.status == srhd::Status::ok) {
        const Real minus = Kokkos::fabs(wave.value.minus);
        const Real plus = Kokkos::fabs(wave.value.plus);
        speed(i) = minus > plus ? minus : plus;
      }
    });
    step.failure = inspect_cell_status(n, 0);
    if (step.failure.status != Status::ok) return step;
    auto speed_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, speeds_);
    for (int i = 0; i < n; ++i) {
      if (!(speed_host(i) > 0 && std::isfinite(speed_host(i)))) {
        step.failure = {Status::invalid_timestep, srhd::Status::arithmetic_failure, i, 0};
        return step;
      }
      step.max_speed = std::max(step.max_speed, speed_host(i));
    }
    step.dt = std::min(remaining, cfl_ * dx_ / step.max_speed);
    if (!(step.dt > 0 && std::isfinite(step.dt))) {
      step.failure.status = Status::invalid_timestep;
      return step;
    }
    const Totals first_edges = face_difference();
    auto original = cells_;
    auto stage1 = next_;
    auto final = final_;
    auto faces = faces_;
    const Real ratio = step.dt / dx_;
#if defined(LICH_TEST_STAGE_FAULTS)
    const int test_fault_stage = test_fault_stage_;
#endif
    Kokkos::parallel_for("plm_stage1", Kokkos::RangePolicy<ExecutionSpace>(0, n),
                         KOKKOS_LAMBDA(int i) {
      const Conserved u = original(i + 1);
      const Conserved f0 = faces(i), f1 = faces(i + 1);
      const Conserved updated{u.D - ratio * (f1.D - f0.D),
                              u.Sx - ratio * (f1.Sx - f0.Sx),
                              u.Sy - ratio * (f1.Sy - f0.Sy),
                              u.Sz - ratio * (f1.Sz - f0.Sz),
                              u.tau - ratio * (f1.tau - f0.tau)};
#if defined(LICH_TEST_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 1 && i == 0
          ? Conserved{0, 0, 0, 0, 0} : updated;
#else
      const Conserved checked = updated;
#endif
      const auto recovered = srhd::recover(checked, eos);
      cell_status(i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) stage1(i + 1) = checked;
    });
    step.failure = inspect_cell_status(n, 1);
    if (step.failure.status != Status::ok) return step;
    step.failure = plm_faces(next_, 1);
    if (step.failure.status != Status::ok) return step;
    const Totals second_edges = face_difference();
    Kokkos::parallel_for("plm_stage2", Kokkos::RangePolicy<ExecutionSpace>(0, n),
                         KOKKOS_LAMBDA(int i) {
      const Conserved u = stage1(i + 1);
      const Conserved f0 = faces(i), f1 = faces(i + 1);
      const Conserved euler{u.D - ratio * (f1.D - f0.D),
                            u.Sx - ratio * (f1.Sx - f0.Sx),
                            u.Sy - ratio * (f1.Sy - f0.Sy),
                            u.Sz - ratio * (f1.Sz - f0.Sz),
                            u.tau - ratio * (f1.tau - f0.tau)};
      const Conserved updated = ssprk2_average(original(i + 1), euler);
#if defined(LICH_TEST_STAGE_FAULTS)
      const Conserved checked = test_fault_stage == 2 && i == 0
          ? Conserved{0, 0, 0, 0, 0} : updated;
#else
      const Conserved checked = updated;
#endif
      const auto recovered = srhd::recover(checked, eos);
      cell_status(i) = static_cast<int>(recovered.status);
      if (recovered.status == srhd::Status::ok) final(i + 1) = checked;
    });
    step.failure = inspect_cell_status(n, 2);
    if (step.failure.status != Status::ok) return step;
    const Real weight = -0.5 * step.dt;
    step.boundary_change = {weight * (first_edges.D + second_edges.D),
                            weight * (first_edges.Sx + second_edges.Sx),
                            weight * (first_edges.Sy + second_edges.Sy),
                            weight * (first_edges.Sz + second_edges.Sz),
                            weight * (first_edges.tau + second_edges.tau)};
    std::swap(cells_, final_);
    step.after = totals();
    return step;
  }

 private:
  int n_;
  Real x0_, dx_;
  GammaLaw eos_;
  Boundary boundary_;
  Real cfl_;
  Method method_;
  bool loaded_ = false;
  Kokkos::View<Conserved*, MemorySpace> cells_, next_;
  Kokkos::View<Conserved*, MemorySpace> faces_;
  Kokkos::View<int*, MemorySpace> cell_status_, face_status_;
  Kokkos::View<Real*, MemorySpace> speeds_;
  Kokkos::View<Conserved*, MemorySpace> final_;
  Kokkos::View<Primitive*, MemorySpace> primitives_;
  Kokkos::View<PrimitiveSlope*, MemorySpace> slopes_;
#if defined(LICH_TEST_STAGE_FAULTS)
  int test_fault_stage_ = 0;
#endif
};

}  // namespace lich::solver1d
