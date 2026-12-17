#pragma once

#include <lich/mpi_face_z.hpp>
#include <lich/mpi_face_physics_z.hpp>
#include <lich/mpi_kokkos_halo_z.hpp>
#include <lich/mpi_step_control.hpp>
#include <lich/mpi_xy_boundary.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace lich::distributed {

// CPU correctness baseline. Conserved fields live in Kokkos Views; this first
// distributed driver evaluates local physics on independent host mirrors.
// CUDA kernels and narrower staging are later, separately verified stages.
class HostStagedSolver3D {
 public:
  using Boundary = solver3d::Boundary;
  using Mode = solver3d::VelocityReconstruction;
  using Failure = solver3d::Failure;
  using Status = solver3d::Status;
  using Conserved = srhd::Conserved;
  using Primitive = srhd::Primitive;
  using Slope = solver2d::Slope;
  using View = solver3d::CellView;

  struct Step {
    Failure failure{};
    int failing_rank = -1;
    ControlStatus control = ControlStatus::ok;
    Real dt = 0, max_rate = 0;
    Conserved before{}, after{}, boundary_change{};
    bool accepted = false;
  };

  HostStagedSolver3D(int nx, int ny, int global_nz,
                     Real x0, Real x1, Real y0, Real y1, Real z0, Real z1,
                     srhd::GammaLaw eos, std::array<Boundary, 6> boundaries,
                     Real cfl, Mode mode, MPI_Comm comm, Timing* timing = nullptr)
      : nx_(nx), ny_(ny), global_nz_(global_nz),
        dx_(nx > 0 ? (x1 - x0) / nx : 0),
        dy_(ny > 0 ? (y1 - y0) / ny : 0),
        dz_(global_nz > 0 ? (z1 - z0) / global_nz : 0),
        eos_(eos), boundary_(boundaries), cfl_(cfl), mode_(mode),
        comm_(comm), timing_(timing) {
    int rank = -1, ranks = 0;
    if (MPI_Comm_rank(comm_, &rank) != MPI_SUCCESS ||
        MPI_Comm_size(comm_, &ranks) != MPI_SUCCESS) return;
    const bool periodic = boundary_[4] == Boundary::periodic &&
                          boundary_[5] == Boundary::periodic;
    const auto part = partition_z(global_nz_, rank, ranks, periodic);
    if (!part.ok || part.slab.count > INT_MAX - 4) return;
    slab_ = part.slab;
    const int nz_alloc = slab_.count + 4;
    const int ny_alloc = ny_ >= 2 && ny_ <= INT_MAX - 2 ? ny_ + 2 : 0;
    const int nx_alloc = nx_ >= 2 && nx_ <= INT_MAX - 2 ? nx_ + 2 : 0;
    cells_ = View("mpi_cells3d", nz_alloc, ny_alloc, nx_alloc);
    stage1_ = View("mpi_stage1_3d", nz_alloc, ny_alloc, nx_alloc);
    final_ = View("mpi_final3d", nz_alloc, ny_alloc, nx_alloc);
  }

  Slab slab() const { return slab_; }
  Real time() const { return time_; }
  int accepted_steps() const { return accepted_steps_; }
  Mode reconstruction() const { return mode_; }

#if defined(LICH_TEST_MPI_STAGE_FAULTS)
  void set_test_fault_stage(int stage, int rank) {
    test_fault_stage_ = stage;
    test_fault_rank_ = rank;
  }
#endif

  FailureVote load(const std::vector<Primitive>& initial) {
    Failure local{};
    if (!valid_config() ||
        initial.size() != static_cast<std::size_t>(slab_.count) * nx_ * ny_)
      local.status = Status::invalid_configuration;
    auto vote = collective_failure(local, comm_);
    if (vote.status != ControlStatus::ok || vote.rank >= 0) return vote;
    if (!common_config())
      return collective_failure({Status::invalid_configuration}, comm_);

    auto host = Kokkos::create_mirror(cells_);
    for (int k = 0; k < slab_.count + 4; ++k)
      for (int j = 0; j < ny_ + 2; ++j)
        for (int i = 0; i < nx_ + 2; ++i) host(k, j, i) = {};
    for (int k = 0; k < slab_.count && local.status == Status::ok; ++k)
      for (int j = 0; j < ny_ && local.status == Status::ok; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto converted = srhd::to_conserved(
              initial[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i], eos_);
          if (converted.status != srhd::Status::ok) {
            local = {Status::invalid_initial_state, converted.status,
                     0, -1, i, j, slab_.begin + k};
            break;
          }
          host(k + 2, j + 1, i + 1) = converted.value;
        }
    vote = collective_failure(local, comm_);
    if (vote.status != ControlStatus::ok || vote.rank >= 0) return vote;
    Kokkos::deep_copy(cells_, host);
    Kokkos::deep_copy(stage1_, cells_);
    Kokkos::deep_copy(final_, cells_);
    loaded_ = true;
    time_ = 0;
    accepted_steps_ = 0;
    return vote;
  }

  // Publish an already accepted checkpoint without a primitive roundtrip.
  // All ranks must agree on the checkpoint clock before any View is changed.
  FailureVote restore_conserved(const std::vector<Conserved>& owned,
                                Real checkpoint_time, int checkpoint_steps) {
    Failure local{};
    if (!valid_config() ||
        owned.size() != static_cast<std::size_t>(slab_.count) * nx_ * ny_ ||
        !(checkpoint_time >= 0) || !std::isfinite(checkpoint_time) ||
        checkpoint_steps < 0 ||
        (checkpoint_time == 0) != (checkpoint_steps == 0))
      local.status = Status::invalid_configuration;
    auto vote = collective_failure(local, comm_);
    if (vote.status != ControlStatus::ok || vote.rank >= 0) return vote;
    if (!common_config())
      return collective_failure({Status::invalid_configuration}, comm_);

    Real min_time = 0, max_time = 0;
    int min_steps = 0, max_steps = 0;
    if (MPI_Allreduce(&checkpoint_time, &min_time, 1, MPI_DOUBLE, MPI_MIN,
                      comm_) != MPI_SUCCESS ||
        MPI_Allreduce(&checkpoint_time, &max_time, 1, MPI_DOUBLE, MPI_MAX,
                      comm_) != MPI_SUCCESS ||
        MPI_Allreduce(&checkpoint_steps, &min_steps, 1, MPI_INT, MPI_MIN,
                      comm_) != MPI_SUCCESS ||
        MPI_Allreduce(&checkpoint_steps, &max_steps, 1, MPI_INT, MPI_MAX,
                      comm_) != MPI_SUCCESS)
      return {ControlStatus::mpi_failure};
    if (min_time != max_time || min_steps != max_steps)
      return {ControlStatus::invalid_input};

    auto host = Kokkos::create_mirror(cells_);
    for (int k = 0; k < slab_.count + 4; ++k)
      for (int j = 0; j < ny_ + 2; ++j)
        for (int i = 0; i < nx_ + 2; ++i) host(k, j, i) = {};
    for (int k = 0; k < slab_.count && local.status == Status::ok; ++k)
      for (int j = 0; j < ny_ && local.status == Status::ok; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto u = owned[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i];
          const auto recovered = srhd::recover(u, eos_);
          if (recovered.status != srhd::Status::ok) {
            local = {Status::invalid_initial_state, recovered.status,
                     0, -1, i, j, slab_.begin + k};
            break;
          }
          host(k + 2, j + 1, i + 1) = u;
        }
    vote = collective_failure(local, comm_);
    if (vote.status != ControlStatus::ok || vote.rank >= 0) return vote;
    Kokkos::deep_copy(cells_, host);
    Kokkos::deep_copy(stage1_, cells_);
    Kokkos::deep_copy(final_, cells_);
    loaded_ = true;
    time_ = checkpoint_time;
    accepted_steps_ = checkpoint_steps;
    return vote;
  }

  std::vector<Conserved> cells() const {
    if (!loaded_) return {};
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells_);
    std::vector<Conserved> result(static_cast<std::size_t>(slab_.count) * nx_ * ny_);
    for (int k = 0; k < slab_.count; ++k)
      for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i)
          result[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i] =
              host(k + 2, j + 1, i + 1);
    return result;
  }

  Step advance(Real final_time) {
    Step step{};
    Failure initial{};
    if (!loaded_ || !(final_time > time_) || !std::isfinite(final_time))
      initial.status = Status::invalid_timestep;
    auto vote = collective_failure(initial, comm_, timing_);
    if (assign_vote(step, vote)) return step;

    const auto before = global_totals(local_totals(cells_), comm_, timing_);
    if (before.status != ControlStatus::ok) {
      step.control = before.status;
      return step;
    }
    step.before = before.value;
    auto first = stage_fluxes(cells_, 0);
    if (assign_vote(step, first.vote)) return step;
    if (first.control != ControlStatus::ok) {
      step.control = first.control;
      return step;
    }
    const auto rate = local_max_rate(first.primitive);
    vote = collective_failure(rate.second, comm_, timing_);
    if (assign_vote(step, vote)) return step;
    const auto timing = global_cfl(rate.first, final_time - time_, cfl_,
                                   comm_, timing_);
    if (timing.status != ControlStatus::ok) {
      step.control = timing.status;
      return step;
    }
    step.dt = timing.dt;
    step.max_rate = timing.max_rate;
    const Conserved edge0 = edge_difference(first);

    vote = update_candidate(cells_, cells_, stage1_, first, step.dt, 1);
    if (assign_vote(step, vote)) return step;
    auto second = stage_fluxes(stage1_, 1);
    if (assign_vote(step, second.vote)) return step;
    if (second.control != ControlStatus::ok) {
      step.control = second.control;
      return step;
    }
    const Conserved edge1 = edge_difference(second);
    vote = update_candidate(cells_, stage1_, final_, second, step.dt, 2);
    if (assign_vote(step, vote)) return step;

    const auto after = global_totals(local_totals(final_), comm_, timing_);
    if (after.status != ControlStatus::ok) {
      step.control = after.status;
      return step;
    }
    step.after = after.value;
    const Real weight = -0.5 * step.dt;
    const Conserved local_change{
        weight * (edge0.D + edge1.D),
        weight * (edge0.Sx + edge1.Sx),
        weight * (edge0.Sy + edge1.Sy),
        weight * (edge0.Sz + edge1.Sz),
        weight * (edge0.tau + edge1.tau)};
    const auto change = global_totals(local_change, comm_, timing_);
    if (change.status != ControlStatus::ok) {
      step.control = change.status;
      return step;
    }
    step.boundary_change = change.value;
    std::swap(cells_, final_);
    time_ = step.dt == final_time - time_ ? final_time : time_ + step.dt;
    ++accepted_steps_;
    step.accepted = true;
    return step;
  }

 private:
  struct Operator {
    FailureVote vote{};
    ControlStatus control = ControlStatus::ok;
    std::vector<Primitive> primitive{};
    std::vector<Conserved> fx{}, fy{}, fz{};
  };

  bool valid_config() const {
    if (nx_ < 2 || ny_ < 2 || nx_ > INT_MAX - 2 ||
        ny_ > INT_MAX - 2 || slab_.count < 2 ||
        !(dx_ > 0 && dy_ > 0 && dz_ > 0 && std::isfinite(dx_) &&
          std::isfinite(dy_) && std::isfinite(dz_)) ||
        !srhd::valid_eos(eos_) || !(cfl_ > 0 && cfl_ <= 0.4 && std::isfinite(cfl_)) ||
        (mode_ != Mode::primitive_velocity && mode_ != Mode::spatial_four_velocity))
      return false;
    for (int axis = 0; axis < 3; ++axis) {
      const auto lo = boundary_[2 * axis], hi = boundary_[2 * axis + 1];
      const auto valid = [](Boundary b) {
        return b == Boundary::periodic || b == Boundary::outflow ||
               b == Boundary::reflecting;
      };
      if (!valid(lo) || !valid(hi) ||
          (lo == Boundary::periodic) != (hi == Boundary::periodic))
        return false;
    }
    return cells_.extent(0) == static_cast<std::size_t>(slab_.count + 4) &&
           cells_.extent(1) == static_cast<std::size_t>(ny_ + 2) &&
           cells_.extent(2) == static_cast<std::size_t>(nx_ + 2);
  }

  bool common_config() const {
    const std::array<int, 10> integers{
        nx_, ny_, global_nz_, static_cast<int>(mode_),
        static_cast<int>(boundary_[0]), static_cast<int>(boundary_[1]),
        static_cast<int>(boundary_[2]), static_cast<int>(boundary_[3]),
        static_cast<int>(boundary_[4]), static_cast<int>(boundary_[5])};
    std::array<int, 10> min_int{}, max_int{};
    const std::array<Real, 5> reals{dx_, dy_, dz_, eos_.gamma, cfl_};
    std::array<Real, 5> min_real{}, max_real{};
    if (MPI_Allreduce(integers.data(), min_int.data(), 10, MPI_INT,
                      MPI_MIN, comm_) != MPI_SUCCESS ||
        MPI_Allreduce(integers.data(), max_int.data(), 10, MPI_INT,
                      MPI_MAX, comm_) != MPI_SUCCESS ||
        MPI_Allreduce(reals.data(), min_real.data(), 5, MPI_DOUBLE,
                      MPI_MIN, comm_) != MPI_SUCCESS ||
        MPI_Allreduce(reals.data(), max_real.data(), 5, MPI_DOUBLE,
                      MPI_MAX, comm_) != MPI_SUCCESS)
      return false;
    return min_int == max_int && min_real == max_real;
  }

  bool assign_vote(Step& step, FailureVote vote) const {
    step.control = vote.status;
    if (vote.rank >= 0) {
      step.failure = vote.failure;
      step.failing_rank = vote.rank;
    }
    return vote.status != ControlStatus::ok || vote.rank >= 0;
  }

  std::size_t cell_index(int k, int j, int i) const {
    return (static_cast<std::size_t>(k) * (ny_ + 2) + j) * (nx_ + 2) + i;
  }
  std::size_t x_index(int k, int j, int i) const {
    return (static_cast<std::size_t>(k) * ny_ + j) * (nx_ + 1) + i;
  }
  std::size_t y_index(int k, int j, int i) const {
    return (static_cast<std::size_t>(k) * (ny_ + 1) + j) * nx_ + i;
  }
  std::size_t z_index(int k, int j, int i) const {
    return (static_cast<std::size_t>(k) * ny_ + j) * nx_ + i;
  }

  Conserved local_totals(View view) const {
    ScopedTiming measured(timing_ ? &timing_->diagnostics : nullptr);
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    Conserved sum{};
    const Real volume = dx_ * dy_ * dz_;
    for (int k = 0; k < slab_.count; ++k)
      for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto u = host(k + 2, j + 1, i + 1);
          sum.D += volume * u.D;
          sum.Sx += volume * u.Sx;
          sum.Sy += volume * u.Sy;
          sum.Sz += volume * u.Sz;
          sum.tau += volume * u.tau;
        }
    return sum;
  }

  Operator stage_fluxes(View input, int stage) const {
    Operator op{};
    const auto halo = exchange_z_view_halos(input, nx_, ny_, slab_,
        boundary_[4], boundary_[5], comm_, 1000 + stage * 10, timing_);
    if (halo != HaloStatus::ok) {
      if (halo == HaloStatus::mpi_failure) op.control = ControlStatus::mpi_failure;
      else op.vote = collective_failure({Status::invalid_configuration}, comm_,
                                        timing_);
      return op;
    }
    const auto boundary_status = fill_xy_ghosts(input, nx_, ny_, slab_.count,
        boundary_[0], boundary_[1], boundary_[2], boundary_[3], timing_);
    if (boundary_status != BoundaryStatus::ok) {
      op.vote = collective_failure({Status::invalid_configuration}, comm_,
                                    timing_);
      return op;
    }
    auto host = [&] {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, input);
    }();
    const std::size_t size = static_cast<std::size_t>(slab_.count + 4) *
                             (ny_ + 2) * (nx_ + 2);
    op.primitive.resize(size);
    Failure failure{};
    {
      ScopedTiming measured(timing_ ? &timing_->physics : nullptr);
      for (int k = 0; k < slab_.count + 4 && failure.status == Status::ok; ++k)
        for (int j = 0; j < ny_ + 2 && failure.status == Status::ok; ++j)
          for (int i = 0; i < nx_ + 2; ++i) {
            const auto recovered = srhd::recover(host(k, j, i), eos_);
            if (recovered.status != srhd::Status::ok) {
              failure = {Status::physics_failure, recovered.status,
                         stage, -1, i - 1, j - 1, slab_.begin + k - 2};
              break;
            }
            op.primitive[cell_index(k, j, i)] = recovered.value;
          }
    }
    op.vote = collective_failure(failure, comm_, timing_);
    if (op.vote.status != ControlStatus::ok || op.vote.rank >= 0) return op;

    {
      ScopedTiming measured(timing_ ? &timing_->physics : nullptr);
    std::vector<Slope> sx(size), sy(size), sz(size);
    const auto& p = op.primitive;
    const auto q = [&](int k, int j, int i) {
      return solver3d::to_reconstruction(p[cell_index(k, j, i)], mode_);
    };
    for (int k = 1; k < slab_.count + 3; ++k)
      for (int j = 1; j <= ny_; ++j)
        for (int i = 1; i <= nx_; ++i) {
          const auto idx = cell_index(k, j, i);
          sx[idx] = solver2d::limited_slope(q(k, j, i - 1), q(k, j, i),
                                              q(k, j, i + 1));
          sy[idx] = solver2d::limited_slope(q(k, j - 1, i), q(k, j, i),
                                              q(k, j + 1, i));
          sz[idx] = solver2d::limited_slope(q(k - 1, j, i), q(k, j, i),
                                              q(k + 1, j, i));
        }
    op.fx.resize(static_cast<std::size_t>(slab_.count) * ny_ * (nx_ + 1));
    op.fy.resize(static_cast<std::size_t>(slab_.count) * (ny_ + 1) * nx_);
    op.fz.resize(static_cast<std::size_t>(slab_.count + 1) * ny_ * nx_);
    const Slope zero{};

    for (int k = 0; k < slab_.count && failure.status == Status::ok; ++k)
      for (int j = 0; j < ny_ && failure.status == Status::ok; ++j)
        for (int i = 0; i <= nx_; ++i) {
          const int vk = k + 2, vj = j + 1;
          const Slope ls = i == 0 ?
              (boundary_[0] == Boundary::periodic
                  ? sx[cell_index(vk, vj, nx_)] : zero)
              : sx[cell_index(vk, vj, i)];
          const Slope rs = i == nx_ ?
              (boundary_[1] == Boundary::periodic
                  ? sx[cell_index(vk, vj, 1)] : zero)
              : sx[cell_index(vk, vj, i + 1)];
          auto left = solver3d::from_reconstruction(
              solver2d::reconstructed(q(vk, vj, i), ls, 0.5), mode_);
          auto right = solver3d::from_reconstruction(
              solver2d::reconstructed(q(vk, vj, i + 1), rs, -0.5), mode_);
          if (i == 0 && boundary_[0] == Boundary::reflecting) {
            left = right; left.vx = -right.vx;
          }
          if (i == nx_ && boundary_[1] == Boundary::reflecting) {
            right = left; right.vx = -left.vx;
          }
          const auto face = solver2d::hlle(left, right, eos_, 0);
          if (face.status != srhd::Status::ok) {
            failure = {Status::physics_failure, face.status,
                       stage, 0, i, j, slab_.begin + k};
            break;
          }
          op.fx[x_index(k, j, i)] = face.value;
        }
    for (int k = 0; k < slab_.count && failure.status == Status::ok; ++k)
      for (int j = 0; j <= ny_ && failure.status == Status::ok; ++j)
        for (int i = 0; i < nx_; ++i) {
          const int vk = k + 2, vi = i + 1;
          const Slope ls = j == 0 ?
              (boundary_[2] == Boundary::periodic
                  ? sy[cell_index(vk, ny_, vi)] : zero)
              : sy[cell_index(vk, j, vi)];
          const Slope rs = j == ny_ ?
              (boundary_[3] == Boundary::periodic
                  ? sy[cell_index(vk, 1, vi)] : zero)
              : sy[cell_index(vk, j + 1, vi)];
          auto left = solver3d::from_reconstruction(
              solver2d::reconstructed(q(vk, j, vi), ls, 0.5), mode_);
          auto right = solver3d::from_reconstruction(
              solver2d::reconstructed(q(vk, j + 1, vi), rs, -0.5), mode_);
          if (j == 0 && boundary_[2] == Boundary::reflecting) {
            left = right; left.vy = -right.vy;
          }
          if (j == ny_ && boundary_[3] == Boundary::reflecting) {
            right = left; right.vy = -left.vy;
          }
          const auto face = solver2d::hlle(left, right, eos_, 1);
          if (face.status != srhd::Status::ok) {
            failure = {Status::physics_failure, face.status,
                       stage, 1, i, j, slab_.begin + k};
            break;
          }
          op.fy[y_index(k, j, i)] = face.value;
        }
    for (int k = 0; k <= slab_.count && failure.status == Status::ok; ++k)
      for (int j = 0; j < ny_ && failure.status == Status::ok; ++j)
        for (int i = 0; i < nx_; ++i) {
          if ((k == 0 && slab_.lower >= 0) ||
              (k == slab_.count && slab_.upper >= 0)) continue;
          const int vj = j + 1, vi = i + 1;
          const Slope ls = k == 0 ? zero :
              sz[cell_index(k + 1, vj, vi)];
          const Slope rs = k == slab_.count ? zero :
              sz[cell_index(k + 2, vj, vi)];
          auto left = solver3d::from_reconstruction(
              solver2d::reconstructed(q(k + 1, vj, vi), ls, 0.5), mode_);
          auto right = solver3d::from_reconstruction(
              solver2d::reconstructed(q(k + 2, vj, vi), rs, -0.5), mode_);
          if (k == 0 && boundary_[4] == Boundary::reflecting) {
            left = right; left.vz = -right.vz;
          }
          if (k == slab_.count && boundary_[5] == Boundary::reflecting) {
            right = left; right.vz = -left.vz;
          }
          const auto face = solver2d::hlle(left, right, eos_, 2);
          if (face.status != srhd::Status::ok) {
            failure = {Status::physics_failure, face.status,
                       stage, 2, i, j, slab_.begin + k};
            break;
          }
          op.fz[z_index(k, j, i)] = face.value;
        }
    if (failure.status == Status::ok && slab_.upper >= 0) {
      std::vector<Conserved> compact(static_cast<std::size_t>(slab_.count + 4) *
                                     nx_ * ny_);
      for (int k = 0; k < slab_.count + 4; ++k)
        for (int j = 0; j < ny_; ++j)
          for (int i = 0; i < nx_; ++i)
            compact[(static_cast<std::size_t>(k) * ny_ + j) * nx_ + i] =
                host(k, j + 1, i + 1);
      const auto owned = compute_owned_z_face(compact, nx_, ny_, slab_,
                                               eos_, mode_, stage);
      failure = owned.failure;
      if (failure.status == Status::ok)
        for (int j = 0; j < ny_; ++j)
          for (int i = 0; i < nx_; ++i)
            op.fz[z_index(slab_.count, j, i)] =
                owned.upper[static_cast<std::size_t>(j) * nx_ + i];
    }
    }
    op.vote = collective_failure(failure, comm_, timing_);
    if (op.vote.status != ControlStatus::ok || op.vote.rank >= 0) return op;

    std::vector<Conserved> lower(static_cast<std::size_t>(nx_) * ny_);
    std::vector<Conserved> upper(static_cast<std::size_t>(nx_) * ny_);
    {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto idx = static_cast<std::size_t>(j) * nx_ + i;
          lower[idx] = op.fz[z_index(0, j, i)];
          upper[idx] = op.fz[z_index(slab_.count, j, i)];
        }
    }
    const auto exchanged = exchange_owned_z_flux(lower, upper, nx_, ny_,
                                                  slab_, comm_, 1200 + stage,
                                                  timing_);
    if (exchanged != HaloStatus::ok) {
      op.control = exchanged == HaloStatus::mpi_failure
          ? ControlStatus::mpi_failure : ControlStatus::invalid_input;
      return op;
    }
    {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i)
          op.fz[z_index(0, j, i)] = lower[static_cast<std::size_t>(j) * nx_ + i];
    }
    return op;
  }

  FailureVote update_candidate(View original, View working, View destination,
                               const Operator& op, Real dt, int stage) const {
    auto base = [&] {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, original);
    }();
    auto current = [&] {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, working);
    }();
    auto candidate = [&] {
      ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
      auto mirror = Kokkos::create_mirror(destination);
      Kokkos::deep_copy(mirror, working);
      return mirror;
    }();
    Failure failure{};
    {
      ScopedTiming measured(timing_ ? &timing_->physics : nullptr);
    for (int k = 0; k < slab_.count && failure.status == Status::ok; ++k)
      for (int j = 0; j < ny_ && failure.status == Status::ok; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto euler = solver3d::update(current(k + 2, j + 1, i + 1),
              op.fx[x_index(k, j, i)], op.fx[x_index(k, j, i + 1)],
              op.fy[y_index(k, j, i)], op.fy[y_index(k, j + 1, i)],
              op.fz[z_index(k, j, i)], op.fz[z_index(k + 1, j, i)],
              dt / dx_, dt / dy_, dt / dz_);
          Conserved next = stage == 1 ? euler :
              solver3d::average(base(k + 2, j + 1, i + 1), euler);
#if defined(LICH_TEST_MPI_STAGE_FAULTS)
          if (test_fault_stage_ == stage && slab_.rank == test_fault_rank_ &&
              k == 0 && j == 0 && i == 0) next = {};
#endif
          const auto recovered = srhd::recover(next, eos_);
          if (recovered.status != srhd::Status::ok) {
            failure = {Status::physics_failure, recovered.status,
                       stage, -1, i, j, slab_.begin + k};
            break;
          }
          candidate(k + 2, j + 1, i + 1) = next;
        }
    }
    const auto vote = collective_failure(failure, comm_, timing_);
    if (vote.status == ControlStatus::ok && vote.rank < 0) {
      {
        ScopedTiming measured(timing_ ? &timing_->halo_staging : nullptr);
        Kokkos::deep_copy(destination, candidate);
      }
      {
        ScopedTiming measured(timing_ ? &timing_->synchronization : nullptr);
        Kokkos::fence();
      }
    }
    return vote;
  }

  std::pair<Real, Failure> local_max_rate(const std::vector<Primitive>& p) const {
    ScopedTiming measured(timing_ ? &timing_->physics : nullptr);
    Real maximum = 0;
    for (int k = 0; k < slab_.count; ++k)
      for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i) {
          const auto state = p[cell_index(k + 2, j + 1, i + 1)];
          const auto wx = srhd::characteristic_speeds(state, eos_, 0);
          const auto wy = srhd::characteristic_speeds(state, eos_, 1);
          const auto wz = srhd::characteristic_speeds(state, eos_, 2);
          const auto status = wx.status != srhd::Status::ok ? wx.status :
              wy.status != srhd::Status::ok ? wy.status : wz.status;
          if (status != srhd::Status::ok)
            return {Real(0), Failure{Status::physics_failure, status, 0, -1,
                                     i, j, slab_.begin + k}};
          const Real ax = std::max(std::abs(wx.value.minus),
                                   std::abs(wx.value.plus));
          const Real ay = std::max(std::abs(wy.value.minus),
                                   std::abs(wy.value.plus));
          const Real az = std::max(std::abs(wz.value.minus),
                                   std::abs(wz.value.plus));
          const Real value = ax / dx_ + ay / dy_ + az / dz_;
          if (!(value > 0 && std::isfinite(value)))
            return {Real(0), Failure{Status::invalid_timestep,
                                     srhd::Status::arithmetic_failure,
                                     0, -1, i, j, slab_.begin + k}};
          maximum = std::max(maximum, value);
        }
    return {maximum, Failure{}};
  }

  Conserved edge_difference(const Operator& op) const {
    ScopedTiming measured(timing_ ? &timing_->diagnostics : nullptr);
    Conserved result{};
    for (int k = 0; k < slab_.count; ++k)
      for (int j = 0; j < ny_; ++j)
        solver3d::add_scaled(result,
            op.fx[x_index(k, j, nx_)], op.fx[x_index(k, j, 0)], dy_ * dz_);
    for (int k = 0; k < slab_.count; ++k)
      for (int i = 0; i < nx_; ++i)
        solver3d::add_scaled(result,
            op.fy[y_index(k, ny_, i)], op.fy[y_index(k, 0, i)], dx_ * dz_);
    for (int j = 0; j < ny_; ++j)
      for (int i = 0; i < nx_; ++i) {
        const auto upper = slab_.upper < 0 ? op.fz[z_index(slab_.count, j, i)]
                                           : Conserved{};
        const auto lower = slab_.lower < 0 ? op.fz[z_index(0, j, i)]
                                           : Conserved{};
        solver3d::add_scaled(result, upper, lower, dx_ * dy_);
      }
    return result;
  }

  int nx_, ny_, global_nz_;
  Real dx_, dy_, dz_;
  srhd::GammaLaw eos_;
  std::array<Boundary, 6> boundary_;
  Real cfl_;
  Mode mode_;
  MPI_Comm comm_;
  Timing* timing_ = nullptr;
  Slab slab_{};
  bool loaded_ = false;
  Real time_ = 0;
  int accepted_steps_ = 0;
  View cells_, stage1_, final_;
#if defined(LICH_TEST_MPI_STAGE_FAULTS)
  int test_fault_stage_ = 0, test_fault_rank_ = -1;
#endif
};

}  // namespace lich::distributed
