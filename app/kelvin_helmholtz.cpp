// Visual demonstration: 2D relativistic Kelvin-Helmholtz instability.
//
// Initial data: Radice & Rezzolla (2012), arXiv:1206.6502, section 3.2.6,
// equations (47)-(49), c=1, Gamma=4/3, p=1, periodic. For y<=0 equation (47)
// as printed contradicts their text (rho=1 where v^x=0.5) and jumps at y=0, so
// the lower layer uses -tanh, which agrees with the text and with (49).
// Domain: -1<=x<=1, two periods of their unit-length box, so that N x N cells
// are square and N=1024 has their 512 x 1024 spacing. The second period is
// redundant and serves as a translation-symmetry check. Point values at cell
// centers initialize the averages. This is not a convergence study.
#include <lich/solver2d.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace lich::kelvin_helmholtz {

using srhd::Conserved;
using srhd::GammaLaw;
using srhd::Primitive;
using solver2d::Boundary;
using solver2d::Solver;

constexpr GammaLaw eos{4.0 / 3.0};
constexpr Real final_time = 3.0;
constexpr Real step_budget_limit = 1e-10;  // same limit as solver2d_test.cpp

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<Primitive> initial_state(int n) {
  constexpr Real shear = 0.5, width = 0.01, amplitude = 0.1, sigma = 0.1;
  constexpr Real rho0 = 0.505, rho1 = 0.495;
  std::vector<Primitive> state(static_cast<std::size_t>(n) * n);
  for (int j = 0; j < n; ++j) {
    const Real y = -1 + (j + 0.5) * 2 / n;
    const Real side = y > 0 ? 1 : -1;
    const Real offset = y - side * 0.5;
    const Real layer = side * std::tanh(offset / width);
    for (int i = 0; i < n; ++i) {
      const Real x = -1 + (i + 0.5) * 2 / n;
      const Real vy = side * amplitude * shear *
          std::sin(2 * std::numbers::pi_v<Real> * x) *
          std::exp(-offset * offset / sigma);
      state[static_cast<std::size_t>(j) * n + i] =
          {rho0 + rho1 * layer, shear * layer, vy, 0, 1};
    }
  }
  return state;
}

std::vector<Primitive> recover_all(const std::vector<Conserved>& cells) {
  const std::size_t count = cells.size();
  Kokkos::View<Conserved*, Kokkos::LayoutRight, MemorySpace> input("kh_input", count);
  Kokkos::View<Primitive*, Kokkos::LayoutRight, MemorySpace> output("kh_output", count);
  Kokkos::deep_copy(input,
      Kokkos::View<const Conserved*, Kokkos::LayoutRight, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cells.data(), count));
  const GammaLaw law = eos;
  int failures = 0;
  Kokkos::parallel_reduce("kh_recover",
      Kokkos::RangePolicy<ExecutionSpace>(0, static_cast<int>(count)),
      KOKKOS_LAMBDA(int i, int& failed) {
        const auto result = srhd::recover(input(i), law);
        if (result.status == srhd::Status::ok) output(i) = result.value;
        else ++failed;
      }, failures);
  require(failures == 0, "primitive recovery for output");
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
  return std::vector<Primitive>(host.data(), host.data() + count);
}

Real relative_change(Real before, Real after, Real boundary = 0) {
  return std::abs(after - before - boundary) / std::max(Real(1), std::abs(before));
}

Real budget(const Conserved& a, const Conserved& b, const Conserved& edge) {
  return std::max({relative_change(a.D, b.D, edge.D),
                   relative_change(a.Sx, b.Sx, edge.Sx),
                   relative_change(a.Sy, b.Sy, edge.Sy),
                   relative_change(a.Sz, b.Sz, edge.Sz),
                   relative_change(a.tau, b.tau, edge.tau)});
}

void write_frame(const std::filesystem::path& directory, int frame,
                 const std::vector<Primitive>& state) {
  char name[32];
  std::snprintf(name, sizeof name, "rho_%04d.f32", frame);
  std::vector<float> rho(state.size());
  for (std::size_t i = 0; i < state.size(); ++i)
    rho[i] = static_cast<float>(state[i].rho);
  std::ofstream stream(directory / name, std::ios::binary);
  stream.write(reinterpret_cast<const char*>(rho.data()),
               static_cast<std::streamsize>(rho.size() * sizeof(float)));
  stream.flush();
  require(bool(stream), "write density frame");
}

void run(int n, int frames, const std::filesystem::path& directory) {
  require(n >= 32 && n <= 4096 && n % 2 == 0, "N must be even, 32 to 4096");
  require(frames >= 1 && frames <= 2000, "FRAMES must be 1 to 2000");
  std::filesystem::create_directories(directory);
  std::ofstream series(directory / "series.csv");
  require(bool(series), "open series.csv");
  series << "frame,n,time,steps,rms_vy,rho_min,rho_max,max_lorentz,"
            "max_step_budget,translation_error\n" << std::setprecision(17);

  Solver solver(n, n, -1, 1, -1, 1, eos, Boundary::periodic, Boundary::periodic);
  require(solver.load(initial_state(n)).status == solver2d::Status::ok,
          "load initial state");
  const Conserved start = solver.totals();
  solver2d::Progress progress{};
  Real max_budget = 0, max_translation = 0;
  Kokkos::Timer timer;
  for (int frame = 0; frame <= frames; ++frame) {
    const Real target = final_time * frame / frames;
    while (progress.time < target) {
      const auto step = solver.advance(target - progress.time);
      if (step.failure.status != solver2d::Status::ok)
        throw std::runtime_error("solver rejected a step at time " +
            std::to_string(progress.time) + ": status=" +
            std::to_string(static_cast<int>(step.failure.status)) + " physics=" +
            std::to_string(static_cast<int>(step.failure.physics)) + " stage=" +
            std::to_string(step.failure.stage) + " i=" +
            std::to_string(step.failure.i) + " j=" + std::to_string(step.failure.j));
      require(progress.accept(step, target), "step clock");
      max_budget = std::max(max_budget,
                            budget(step.before, step.after, step.boundary_change));
      require(max_budget <= step_budget_limit, "per-step conservation budget");
    }
    const auto state = recover_all(solver.cells());
    Real vy2 = 0, low = state[0].rho, high = low, lorentz = 1, translation = 0;
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const Primitive& p = state[static_cast<std::size_t>(j) * n + i];
      vy2 += p.vy * p.vy;
      low = std::min(low, p.rho);
      high = std::max(high, p.rho);
      lorentz = std::max(lorentz, 1 / std::sqrt(1 - srhd::velocity_squared(p)));
      if (i < n / 2) {
        const Real other = state[static_cast<std::size_t>(j) * n + i + n / 2].rho;
        translation = std::max(translation,
                               std::abs(p.rho - other) / std::max(p.rho, other));
      }
    }
    max_translation = std::max(max_translation, translation);
    const Real rms = std::sqrt(vy2 / (static_cast<Real>(n) * n));
    write_frame(directory, frame, state);
    series << frame << ',' << n << ',' << progress.time << ','
           << progress.accepted_steps << ',' << rms << ',' << low << ',' << high
           << ',' << lorentz << ',' << max_budget << ',' << translation << '\n';
    series.flush();
    require(bool(series), "write series.csv");
    if (frame % 10 == 0 || frame == frames)
      std::cout << "KH n=" << n << " frame=" << frame << '/' << frames
                << " time=" << progress.time << " steps="
                << progress.accepted_steps << " rms_vy=" << rms
                << " rho=" << low << ".." << high << " elapsed_s="
                << timer.seconds() << std::endl;
  }
  std::cout << std::setprecision(6) << "KH RESULT n=" << n << " execution_space="
            << ExecutionSpace::name() << " steps=" << progress.accepted_steps
            << " max_step_budget=" << max_budget << " total_drift="
            << budget(start, solver.totals(), {}) << " max_translation_error="
            << max_translation << " elapsed_s=" << timer.seconds()
            << " conservation=PASS\n";
}

}  // namespace lich::kelvin_helmholtz

int main(int argc, char* argv[]) {
  int code = 0;
  Kokkos::initialize(argc, argv);
  try {
    if (argc != 4)
      throw std::runtime_error("usage: lich_kelvin_helmholtz N FRAMES DIRECTORY");
    lich::kelvin_helmholtz::run(std::stoi(argv[1]), std::stoi(argv[2]), argv[3]);
  } catch (const std::exception& error) {
    std::cerr << "KH ERROR: " << error.what() << '\n';
    code = 1;
  }
  Kokkos::finalize();
  return code;
}
