#include <lich/cases1d.hpp>

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
  if (argc != 1 && argc != 3 && argc != 4) {
    std::cerr << "usage: lich [blast1|blast2|smooth CELLS [first|plm]]\n";
    return 2;
  }
  std::string case_name;
  std::string method_name = "first";
  int n = 0;
  if (argc >= 3) {
    case_name = argv[1];
    if (argc == 4) method_name = argv[3];
    try {
      std::size_t consumed = 0;
      n = std::stoi(argv[2], &consumed);
      if (consumed != std::string(argv[2]).size()) return 2;
    } catch (const std::exception&) { return 2; }
    if (n < 2 || (method_name != "first" && method_name != "plm") ||
        (case_name != "smooth" && n % 2 != 0) ||
        (case_name != "smooth" && case_name != "blast1" && case_name != "blast2")) {
      std::cerr << "invalid case or cell count\n";
      return 2;
    }
  }
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    if (argc == 1) {
      std::cout << lich::project_name << " runtime: "
                << lich::ExecutionSpace::name() << '\n';
    } else {
      const lich::srhd::GammaLaw eos{5.0 / 3.0};
      const bool smooth = case_name == "smooth";
      lich::solver1d::Solver solver(n, 0, 1, eos,
          smooth ? lich::solver1d::Boundary::periodic
                 : lich::solver1d::Boundary::outflow,
          0.4, method_name == "plm" ? lich::solver1d::Method::plm_ssprk2
                                    : lich::solver1d::Method::first_order);
      const std::vector<lich::srhd::Primitive> initial = smooth
          ? lich::cases1d::entropy_wave(n)
          : lich::cases1d::blast(case_name == "blast1" ? 1 : 2, n);
      const auto loaded = solver.load(initial);
      if (loaded.status != lich::solver1d::Status::ok) {
        std::cerr << "load failure status=" << static_cast<int>(loaded.status)
                  << " physics=" << static_cast<int>(loaded.physics)
                  << " cell=" << loaded.index << '\n';
        result = 1;
      } else {
        const lich::Real final_time = smooth ? 1.0 : 0.4;
        lich::Real time = 0;
        int steps = 0;
        while (time < final_time && steps < 10000) {
          const lich::Real remaining = final_time - time;
          const auto step = solver.advance(remaining);
          if (step.failure.status != lich::solver1d::Status::ok) {
            std::cerr << "step failure step=" << steps << " stage="
                      << step.failure.stage << " cell_or_face="
                      << step.failure.index << " status="
                      << static_cast<int>(step.failure.status) << " physics="
                      << static_cast<int>(step.failure.physics) << '\n';
            result = 1;
            break;
          }
          const lich::Real next_time = time + step.dt;
          if (!(next_time > time)) { result = 1; break; }
          time = step.dt == remaining ? final_time : next_time;
          ++steps;
        }
        if (time != final_time) result = 1;
        if (result == 0) {
          std::cerr << std::setprecision(17) << "case=" << case_name
                    << " cells=" << n << " time=" << time << " steps=" << steps
                    << " method=" << method_name
                    << " backend=" << lich::ExecutionSpace::name() << '\n';
          std::cout << std::setprecision(17)
                    << "x,rho,vx,vy,vz,p,D,Sx,Sy,Sz,tau\n";
          const auto values = solver.cells();
          for (int i = 0; i < n; ++i) {
            const auto u = values[i];
            const auto p = lich::srhd::recover(u, eos);
            if (p.status != lich::srhd::Status::ok) { result = 1; break; }
            std::cout << solver.center(i) << ',' << p.value.rho << ','
                      << p.value.vx << ',' << p.value.vy << ',' << p.value.vz
                      << ',' << p.value.p << ',' << u.D << ',' << u.Sx << ','
                      << u.Sy << ',' << u.Sz << ',' << u.tau << '\n';
          }
        }
      }
    }
  }
  Kokkos::finalize();
  return result;
}
