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
enum class Status : int {
  ok, invalid_configuration, invalid_initial_state, physics_failure,
  invalid_timestep
};

struct Failure {
  Status status = Status::ok;
  srhd::Status physics = srhd::Status::ok;
  int index = -1;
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

struct FaceFlux {
  srhd::Status status;
  Conserved value;
};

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
  Solver(int n, Real x0, Real x1, GammaLaw eos, Boundary boundary, Real cfl = 0.4)
      : n_(n), x0_(x0), dx_(n > 0 ? (x1 - x0) / n : 0), eos_(eos),
        boundary_(boundary), cfl_(cfl),
        cells_("cells", n > 0 ? n + 2 : 0), next_("next", n > 0 ? n + 2 : 0),
        faces_("faces", n > 0 ? n + 1 : 0),
        cell_status_("cell_status", n > 0 ? n + 2 : 0),
        face_status_("face_status", n > 0 ? n + 1 : 0),
        speeds_("speeds", n > 0 ? n : 0) {}

  int size() const { return n_; }
  Real dx() const { return dx_; }
  Real center(int i) const { return x0_ + (i + 0.5) * dx_; }

  Failure load(const std::vector<Primitive>& initial) {
    loaded_ = false;
    if (n_ < 2 || !(dx_ > 0 && std::isfinite(dx_)) ||
        !srhd::valid_eos(eos_) || !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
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
  int n_;
  Real x0_, dx_;
  GammaLaw eos_;
  Boundary boundary_;
  Real cfl_;
  bool loaded_ = false;
  Kokkos::View<Conserved*, MemorySpace> cells_, next_;
  Kokkos::View<Conserved*, MemorySpace> faces_;
  Kokkos::View<int*, MemorySpace> cell_status_, face_status_;
  Kokkos::View<Real*, MemorySpace> speeds_;
};

}  // namespace lich::solver1d
