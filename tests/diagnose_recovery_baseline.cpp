// Diagnostic only (not a CTest), D060:
//  1. production recovery against the preserved baseline, bit for bit;
//  2. legacy against regrouped residual: statuses and iterations.
// States with a changed status are written for exact rational classification.
// Mode "admissibility" (D062) writes every state rejected by either form, and
// every 16th accepted one, for tests/analyze_admissibility.py.
#include "srhd_recovery_baseline.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lich::Real;
namespace sh = lich::srhd;
namespace bl = lich::diagnostic::baseline;

constexpr std::uint64_t seed = 0x4c69636820443630ull;
constexpr std::uint64_t edge_seed = 0x4c69636820443632ull;  // D062
constexpr int group_size = 65536;
constexpr int group_count = 5;
// The last group is used only by "admissibility": the hardest corner of the
// tested domain, p/rho in [1e-10,1e-9] and W v in [10,50].
const char* const group_names[group_count+1]{
    "ordinary", "cold", "extreme_scale", "near_guard", "high_lorentz",
    "domain_edge"};
constexpr int status_count = 9;
const char* const status_names[status_count]{
    "ok", "nonfinite_input", "invalid_eos", "invalid_primitive",
    "invalid_conserved", "invalid_axis", "arithmetic_failure",
    "pressure_boundary", "no_convergence"};

struct Input { sh::Conserved u; sh::GammaLaw eos; };
struct Output { sh::Recovery production, legacy, regrouped; };
using InputView = Kokkos::View<Input*, lich::MemorySpace>;
using OutputView = Kokkos::View<Output*, lich::MemorySpace>;

// One launch per method, so each recovery is compiled in the same context.
template <int M>
struct Kernel {
  InputView in;
  OutputView out;
  KOKKOS_INLINE_FUNCTION
  void operator()(const int i) const {
    const Input& s = in(i);
    if constexpr (M == 0) out(i).production = sh::recover(s.u, s.eos);
    else if constexpr (M == 1)
      out(i).legacy = bl::recover<bl::LegacyResidual>(s.u, s.eos);
    else out(i).regrouped = bl::recover<bl::RegroupedResidual>(s.u, s.eos);
  }
};

std::vector<Input> generate(std::uint64_t start, int first, int last) {
  std::mt19937_64 random(start);
  const auto uniform = [&random](double low, double high) {
    return low+(high-low)*(static_cast<double>(random() >> 11)*0x1p-53);
  };
  const auto power = [&uniform](double low, double high) {
    return std::pow(10.0, uniform(low, high));
  };
  std::vector<Input> states;
  for (int group = first; group < last; ++group)
    for (int n = 0; n < group_size; ++n) {
      const double gamma = uniform(1.1, 2.0);
      double z = power(-3.0, 1.7), rho = power(-6.0, 6.0), ratio = power(-10.0, 2.0);
      if (group == 1 || group == 3) {
        z = power(-6.0, 1.0);
        ratio = power(-20.0, -8.0);
      } else if (group == 2) {
        z = power(-3.0, 1.0);
        rho = power(-306.0, 304.0);
        ratio = power(-8.0, 2.0);
      } else if (group == 4) {
        z = power(1.0, 4.0);
      } else if (group == group_count) {
        z = power(1.0, std::log10(50.0));
        ratio = power(-10.0, -9.0);
      }
      double direction[3]{}, length2 = 0.0;
      for (double& x : direction) { x = uniform(-1.0, 1.0); length2 += x*x; }
      const double W = std::sqrt(1.0+z*z), p = rho*ratio;
      const double k = gamma/(gamma-1.0);
      Input in{};
      in.eos.gamma = gamma;
      in.u.D = rho*W;
      const double momentum = (rho+k*p)*W*z/std::sqrt(length2);
      in.u.Sx = momentum*direction[0];
      in.u.Sy = momentum*direction[1];
      in.u.Sz = momentum*direction[2];
      // tau=D(W-1)+p(k W^2-1), W-1=z^2/(W+1), keeps small thermal energy.
      in.u.tau = in.u.D*(z*z/(W+1.0))+p*(k*W*W-1.0);
      if (group == 3) {
        const int steps = static_cast<int>(random()%17)-8;
        const double toward = steps < 0 ? -std::numeric_limits<double>::infinity()
                                        : std::numeric_limits<double>::infinity();
        for (int s = 0; s < std::abs(steps); ++s)
          in.u.tau = std::nextafter(in.u.tau, toward);
      }
      states.push_back(in);
    }
  return states;
}

bool same(double a, double b) {
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

struct Differences { int status{}, iterations{}, residual{}, pressure{}, velocity{}, rho{}; };

Differences compare(const Output& row, bool regrouped) {
  const sh::Recovery& a = row.production;
  const sh::Recovery& b = regrouped ? row.regrouped : row.legacy;
  return {a.status != b.status, a.iterations != b.iterations,
          !same(a.scaled_residual, b.scaled_residual), !same(a.value.p, b.value.p),
          !same(a.value.vx, b.value.vx) || !same(a.value.vy, b.value.vy) ||
              !same(a.value.vz, b.value.vz),
          !same(a.value.rho, b.value.rho)};
}

Kokkos::View<Output*, Kokkos::HostSpace> evaluate(const std::vector<Input>& states) {
  const int count = static_cast<int>(states.size());
  InputView in("baseline_in", count);
  OutputView out("baseline_out", count);
  auto host_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < count; ++i) host_in(i) = states[i];
  Kokkos::deep_copy(in, host_in);
  const Kokkos::RangePolicy<lich::ExecutionSpace> range(0, count);
  Kokkos::parallel_for("production", range, Kernel<0>{in, out});
  Kokkos::parallel_for("legacy", range, Kernel<1>{in, out});
  Kokkos::parallel_for("regrouped", range, Kernel<2>{in, out});
  Kokkos::fence();
  Kokkos::View<Output*, Kokkos::HostSpace> rows("baseline_rows", count);
  const auto mirror = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
  for (int i = 0; i < count; ++i) rows(i) = mirror(i);
  return rows;
}

void admissibility(const char* path) {
  auto states = generate(seed, 0, group_count);
  for (const Input& in : generate(edge_seed, group_count, group_count+1))
    states.push_back(in);
  const auto rows = evaluate(states);
  std::ofstream stream(path);
  if (!stream) throw std::runtime_error("open admissibility output");
  int written = 0;
  for (int i = 0; i < static_cast<int>(states.size()); ++i) {
    const sh::Recovery& a = rows(i).legacy;
    const sh::Recovery& b = rows(i).production;
    if (a.status == sh::Status::ok && b.status == sh::Status::ok && i%16 != 0)
      continue;
    ++written;
    const Input& s = states[i];
    stream << std::dec << i << ' ' << group_names[i/group_size] << std::hexfloat
           << ' ' << s.eos.gamma << ' ' << s.u.D << ' ' << s.u.Sx << ' ' << s.u.Sy
           << ' ' << s.u.Sz << ' ' << s.u.tau << ' '
           << status_names[static_cast<int>(a.status)] << ' '
           << status_names[static_cast<int>(b.status)] << std::dec << ' '
           << a.iterations << ' ' << b.iterations << std::hexfloat << ' '
           << a.value.p << ' ' << b.value.p << '\n';
  }
  stream.flush();
  if (!stream) throw std::runtime_error("write admissibility output");
  std::cout << "M7 admissibility backend=" << lich::ExecutionSpace::name()
            << " states=" << states.size() << " written=" << written << '\n';
}

void run(const std::string& expected, const char* path) {
  if (expected != "legacy" && expected != "regrouped")
    throw std::runtime_error("expected residual must be legacy or regrouped");
  const auto states = generate(seed, 0, group_count);
  const int count = static_cast<int>(states.size());
  const auto rows = evaluate(states);

  const std::string head = std::string("M7 baseline backend=")+
                           lich::ExecutionSpace::name();
  Differences total{};
  int identical = 0;
  for (int i = 0; i < count; ++i) {
    const Differences d = compare(rows(i), expected == "regrouped");
    total.status += d.status;
    total.iterations += d.iterations;
    total.residual += d.residual;
    total.pressure += d.pressure;
    total.velocity += d.velocity;
    total.rho += d.rho;
    identical += d.status+d.iterations+d.residual+d.pressure+d.velocity+d.rho == 0;
  }
  std::cout << head << " production_vs=" << expected << " states=" << count
            << " bit_identical=" << identical << " different: status="
            << total.status << " iterations=" << total.iterations << " residual="
            << total.residual << " pressure=" << total.pressure << " velocity="
            << total.velocity << " rho=" << total.rho << " verdict="
            << (identical == count ? "VALID" : "INVALID") << '\n';

  std::ofstream stream(path);
  if (!stream) throw std::runtime_error("open changed-status output");
  int changed = 0;
  for (int g = 0; g < group_count; ++g) {
    int table[status_count][status_count]{};
    int most[2]{}, same_iterations = 0, both_ok = 0;
    double sum[2]{}, largest = 0.0;
    for (int i = g*group_size; i < (g+1)*group_size; ++i) {
      const sh::Recovery& a = rows(i).legacy;
      const sh::Recovery& b = rows(i).regrouped;
      const int before = static_cast<int>(a.status), after = static_cast<int>(b.status);
      ++table[before][after];
      if (before == 0 && after == 0) {
        ++both_ok;
        same_iterations += a.iterations == b.iterations;
        sum[0] += a.iterations;
        sum[1] += b.iterations;
        most[0] = std::max(most[0], a.iterations);
        most[1] = std::max(most[1], b.iterations);
        largest = std::max(largest, std::abs(a.value.p-b.value.p)/
                                    std::max(a.value.p, b.value.p));
      }
      if (before != after) {
        ++changed;
        const Input& s = states[i];
        stream << std::dec << i << ' ' << group_names[g] << std::hexfloat << ' '
               << s.eos.gamma << ' ' << s.u.D << ' ' << s.u.Sx << ' ' << s.u.Sy
               << ' ' << s.u.Sz << ' ' << s.u.tau << ' ' << status_names[before]
               << ' ' << status_names[after] << '\n';
      }
    }
    std::cout << head << " group=" << group_names[g] << " both_ok=" << both_ok
              << " equal_iterations=" << same_iterations << std::setprecision(4)
              << " mean_iterations legacy=" << sum[0]/std::max(both_ok, 1)
              << " regrouped=" << sum[1]/std::max(both_ok, 1)
              << " max_iterations legacy=" << most[0] << " regrouped=" << most[1]
              << " max_relative_pressure_change=" << largest << " statuses:";
    for (int a = 0; a < status_count; ++a)
      for (int b = 0; b < status_count; ++b)
        if (table[a][b] != 0)
          std::cout << ' ' << status_names[a] << "->" << status_names[b] << '='
                    << table[a][b];
    std::cout << '\n';
  }
  stream.flush();
  if (!stream) throw std::runtime_error("write changed-status output");
  std::cout << head << " changed_status=" << changed << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  try {
    if (argc != 3)
      throw std::runtime_error("usage: lich_recovery_baseline legacy|regrouped|admissibility OUTPUT");
    if (std::string(argv[1]) == "admissibility") admissibility(argv[2]);
    else run(argv[1], argv[2]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "M7 baseline ERROR: " << error.what() << '\n';
    return 1;
  }
}
