#include <lich/solver3d.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
  if (argc != 2 && argc != 3) {
    std::cerr << "usage: lich_solver3d_bench N (16, 32 or 64) [--four]\n";
    return 2;
  }
  const std::string requested = argv[1];
  if (requested != "16" && requested != "32" && requested != "64") return 2;
  if (argc == 3 && std::string(argv[2]) != "--four") return 2;
  const bool four = argc == 3;
  const int n = std::stoi(requested);
  constexpr int trials = 5, steps = 5;
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    using lich::srhd::Primitive;
    using lich::solver3d::Boundary;
    using lich::solver3d::Solver;
    using lich::solver3d::VelocityReconstruction;
    const auto mode = four ? VelocityReconstruction::spatial_four_velocity :
                             VelocityReconstruction::primitive_velocity;
    const std::array<Boundary, 6> periodic{
        Boundary::periodic, Boundary::periodic,
        Boundary::periodic, Boundary::periodic,
        Boundary::periodic, Boundary::periodic};
    const std::vector<Primitive> initial(n * n * n, {1, 0.2, 0.1, -0.05, 1});
    std::vector<double> seconds;
    const std::size_t cells = static_cast<std::size_t>(n) * n * n;
    std::size_t bytes = 0;
    std::array<std::size_t, 6> layout{};
    for (int trial = 0; trial < trials; ++trial) {
      Solver solver(n, n, n, 0, 1, 0, 1, 0, 1, {5.0 / 3.0}, periodic, 0.4, mode);
      bytes = solver.allocation_bytes();
      layout = solver.cell_layout();
      if (solver.load(initial).status != lich::solver3d::Status::ok) {
        result = 1; break;
      }
      const auto warmup = solver.advance(1.0);
      if (warmup.failure.status != lich::solver3d::Status::ok) {
        result = 1; break;
      }
      Kokkos::fence();
      const auto start = std::chrono::steady_clock::now();
      bool accepted = true;
      for (int step = 0; step < steps; ++step) {
        const auto completed = solver.advance(1.0);
        if (completed.failure.status != lich::solver3d::Status::ok) {
          accepted = false;
          break;
        }
      }
      Kokkos::fence();
      const auto finish = std::chrono::steady_clock::now();
      if (!accepted) { result = 1; break; }
      const double elapsed = std::chrono::duration<double>(finish - start).count();
      if (!(elapsed > 0 && std::isfinite(elapsed))) { result = 1; break; }
      seconds.push_back(elapsed);
    }
    if (result == 0 && seconds.size() == trials) {
      auto ordered = seconds;
      std::sort(ordered.begin(), ordered.end());
      const double updates = static_cast<double>(cells) * steps / 1e6;
      std::cout << std::setprecision(17)
                << "M5 3D benchmark backend=" << lich::ExecutionSpace::name()
                << " n=" << n << " cells=" << cells << " trials=" << trials
                << " steps_per_trial=" << steps << " allocation_bytes=" << bytes
                << " extents=" << layout[0] << ',' << layout[1] << ',' << layout[2]
                << " strides=" << layout[3] << ',' << layout[4] << ',' << layout[5]
                << " reconstruction=" << (four ? "spatial_four_velocity" : "primitive_velocity")
                << " timing=solver_advance_host_inclusive\n";
      for (int trial = 0; trial < trials; ++trial)
        std::cout << "trial=" << trial << " seconds=" << seconds[trial]
                  << " mcups=" << updates / seconds[trial] << '\n';
      std::cout << "summary n=" << n << " min_s=" << ordered.front()
                << " median_s=" << ordered[trials / 2]
                << " max_s=" << ordered.back()
                << " min_mcups=" << updates / ordered.back()
                << " median_mcups=" << updates / ordered[trials / 2]
                << " max_mcups=" << updates / ordered.front() << '\n';
    } else {
      std::cerr << "M5 3D benchmark FAIL backend="
                << lich::ExecutionSpace::name() << " n=" << n << '\n';
    }
  }
  Kokkos::finalize();
  return result;
}
