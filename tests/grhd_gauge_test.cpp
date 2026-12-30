// M7 Stage B, increment 2: constant shift (B3) and tilted coordinates (B4).
// B3 writes profiles for tests/verify_grhd_shift.py, which holds the exact
// Riemann solution. beta^x=0.4 follows R38 section 5.1; B4 uses R29 eq. (37).
#include <lich/cases1d.hpp>
#include <lich/grhd_solver3d.hpp>

#include "grhd_exact_flow.hpp"
#include "grhd_solver_checks.hpp"
#include "grhd_test_metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace lich_test;
using lich::srhd::GammaLaw;

// Blast problem 1 of R4 along x with a constant shift, four transverse cells.
bool shifted_blast(int n, Real beta0, bool write) {
  constexpr GammaLaw eos{5.0 / 3.0};
  auto boundary = all(Boundary::periodic);
  boundary[0] = boundary[1] = Boundary::outflow;
  gr::Solver<ConstantShift> solver({n, 4, 4}, {0, 0, 0}, {1, 1, 1}, eos,
                                   boundary, ConstantShift{beta0});
  std::vector<Primitive> initial;
  const auto profile = lich::cases1d::blast(1, n);
  for (int c = 0; c < 16; ++c)
    for (const auto& p : profile)
      initial.push_back({p.rho, {p.vx, p.vy, p.vz}, p.p});
  if (solver.load(initial).status != gr::Status::ok) return false;
  const Run run = evolve(solver, 0.4);
  Real transverse = run.ok ? 0 : 1e300;
  for (std::size_t c = 0; c < run.primitives.size(); ++c)
    transverse = std::max(transverse, error(run.primitives[c],
                                            run.primitives[c % n]));
  const bool ok = run.ok && run.defect <= 1e-10 && run.source == 0 &&
                  transverse <= 1e-12;
  if (!write) {
    std::cout << "M7B B3 smoke n=" << n << " beta0=" << beta0 << " steps="
              << run.steps << " budget=" << run.defect << " max_source="
              << run.source << " transverse=" << transverse;
    return verdict(ok);
  }
  if (!ok) return false;
  std::cout << "# case=shifted_blast1 n=" << n << " beta0=" << beta0
            << " time=0.4 steps=" << run.steps << " budget=" << run.defect
            << " transverse=" << transverse << '\n' << "x,rho,vx,p\n";
  for (int i = 0; i < n; ++i) {
    const Primitive& p = run.primitives[i];
    std::cout << (i + 0.5) / n << ',' << p.rho << ',' << p.v[0] << ',' << p.p << '\n';
  }
  return true;
}

constexpr Real tilt = 0.1;  // R29 section 4.1

// The tensor reference and the solver's local 3+1 conversion must agree.
bool tilted_reference() {
  const EntropyWave flow{};
  Real state = 0, primitive = 0;
  for (int s = 0; s < 64; ++s) {
    const Real T = 0.37 * (s % 4), X = 0.123 * (s % 8), Y = 0.071 * s;
    const auto e = exact_point(TiltedMap{tilt}, flow, T, X, Y, 0.25);
    const auto g = lich::grhd::prepare(Tilted{tilt}(X, Y, 0.25));
    if (g.status != lich::grhd::Status::ok) return false;
    const auto u = lich::grhd::to_conserved(e.p, g.value, {flow.gamma});
    const auto p = lich::grhd::recover(e.u, g.value, {flow.gamma});
    if (u.status != lich::grhd::Status::ok || p.status != lich::grhd::Status::ok)
      return false;
    state = std::max(state, error(u.value, e.u));
    primitive = std::max(primitive, error(p.value, e.p));
  }
  std::cout << "M7B B4 reference state=" << state << " primitive=" << primitive;
  return verdict(state <= 1e-12 && primitive <= 1e-10);
}

struct WaveRun {
  bool ok = false;
  Vector5 l1{};
};

WaveRun tilted_wave(int n) {
  WaveRun result{};
  const EntropyWave flow{};
  const TiltedMap map{tilt};
  // At fixed T the phase grows by (1 + a(v^x+v^y))/q per unit X.
  const Real length = std::sqrt(1 + tilt * tilt) /
                      (1 + tilt * (flow.v[0] + flow.v[1]));
  constexpr int nz = 4;
  constexpr Real final_time = 1.0;
  gr::Solver<Tilted> solver({n, n, nz}, {0, 0, 0}, {length, 1, 1}, {flow.gamma},
                            all(Boundary::periodic), Tilted{tilt});
  const Real node[4] = {-0.8611363115940526, -0.3399810435848563,
                        0.3399810435848563, 0.8611363115940526};
  const Real weight[4] = {0.3478548451374538, 0.6521451548625461,
                          0.6521451548625461, 0.3478548451374538};
  const auto averages = [&](Real T) {
    std::vector<Densitized> plane;
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      Densitized sum{};
      for (int b = 0; b < 4; ++b) for (int a = 0; a < 4; ++a)
        gr::add_scaled(sum, exact_point(map, flow, T,
            (i + 0.5 + 0.5 * node[a]) * length / n,
            (j + 0.5 + 0.5 * node[b]) / n, 0.5).u, 0.25 * weight[a] * weight[b]);
      plane.push_back(sum);
    }
    std::vector<Densitized> cells;
    for (int k = 0; k < nz; ++k) cells.insert(cells.end(), plane.begin(), plane.end());
    return cells;
  };
  const auto loaded = solver.load_averages(averages(0));
  if (loaded.status != gr::Status::ok) { report(loaded); return result; }
  const Run run = evolve(solver, final_time);
  const auto cells = solver.cells();
  const auto exact = averages(final_time);
  if (!run.ok || cells.size() != exact.size()) return result;
  for (std::size_t c = 0; c < cells.size(); ++c) {
    const Vector5 a = values(cells[c]), b = values(exact[c]);
    for (int q = 0; q < 5; ++q) result.l1[q] += std::abs(a[q] - b[q]) / cells.size();
  }
  result.ok = run.defect <= 1e-10 && run.mass <= 1e-12 && run.source == 0;
  std::cout << "M7B B4 n=" << n << " steps=" << run.steps << " budget="
            << run.defect << " mass_drift=" << run.mass << " max_source="
            << run.source << " L1";
  for (const Real e : result.l1) std::cout << ' ' << e;
  verdict(result.ok);
  return result;
}

bool tilted_convergence(const std::vector<int>& sizes, bool gate_order) {
  std::vector<WaveRun> runs;
  bool ok = true;
  for (const int n : sizes) {
    runs.push_back(tilted_wave(n));
    ok &= runs.back().ok;
  }
  if (!ok) return false;
  for (std::size_t r = 1; r < runs.size(); ++r) {
    const bool finest = r + 1 == runs.size();
    bool pair = true;
    std::cout << "M7B B4 order " << sizes[r - 1] << "->" << sizes[r];
    for (int q = 0; q < 5; ++q) {
      const Real order = std::log2(runs[r - 1].l1[q] / runs[r].l1[q]);
      std::cout << ' ' << order;
      pair &= runs[r].l1[q] < runs[r - 1].l1[q];
      if (gate_order && finest) pair &= order >= 1.7 && order <= 2.3;
    }
    std::cout << " gate=" << (gate_order && finest ? "[1.7,2.3]" : "decreasing");
    ok &= verdict(pair);
  }
  return ok;
}
}  // namespace

int main(int argc, char* argv[]) {
  const std::string mode = argc >= 2 ? argv[1] : "--unit";
  int n = 0;
  Real beta0 = 0;
  if (mode == "--shift" && argc == 4) {
    try {
      n = std::stoi(argv[2]);
      beta0 = std::stod(argv[3]);
    } catch (const std::exception&) { return 2; }
    if (n < 2 || n % 2 != 0) return 2;
  } else if (argc > 2 || (mode != "--unit" && mode != "--tilted")) {
    return 2;
  }
  Kokkos::initialize(argc, argv);
  bool ok = true;
  {
    std::cout << std::setprecision(17);
    if (mode == "--shift") {
      ok = shifted_blast(n, beta0, true);
    } else {
      std::cout << "M7B increment=2 mode=" << mode << " backend="
                << lich::ExecutionSpace::name() << '\n';
      ok &= tilted_reference();
      if (mode == "--unit") {
        ok &= shifted_blast(40, 0.4, false);
        ok &= tilted_convergence({16, 32}, false);
      } else {
        ok &= tilted_convergence({64, 128, 256}, true);
      }
      std::cout << "M7B increment=2 mode=" << mode << " OVERALL="
                << (ok ? "PASS" : "FAIL") << '\n';
    }
  }
  Kokkos::finalize();
  return ok ? 0 : 1;
}
