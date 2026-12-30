// Diagnostic only (not a CTest): deterministic held-out GRHD states, recovery by
// production and test-only methods, and isolated recovery-kernel timing.
#include <lich/grhd.hpp>
#include "grhd_adaptive_recovery.hpp"
#include "grhd_recovery_ablation.hpp"
#include "grhd_recovery_forms.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lich::Real;
namespace gh = lich::grhd;
namespace sh = lich::srhd;
namespace ad = lich::diagnostic::adaptive;
namespace fm = lich::diagnostic::forms;
namespace ab = lich::diagnostic::ablation;

constexpr int stratum_size = 2048;
constexpr std::uint64_t sample_seed = 0x4c696368204d3755ull;  // D055
constexpr std::uint64_t fresh_seed = 0x4c696368204d3756ull;   // D056
constexpr std::uint64_t replica_seed = 0x4c696368204d3757ull; // D060

struct Stored {
  gh::Densitized u;
  gh::Geometry g;
  sh::GammaLaw eos;
};

using InputView = Kokkos::View<Stored*, lich::MemorySpace>;
using PrimitiveView = Kokkos::View<gh::Primitive*, lich::MemorySpace>;
using StatusView = Kokkos::View<int*, lich::MemorySpace>;

enum Method : int { production, dd, tau_inv, tau_cov, master_inv, master_cov,
                    replica, unscaled, exact_sum, regrouped, regrouped_unscaled,
                    lost_tau, method_count };
const char* const method_names[method_count]{"prod", "dd", "tau_inv", "tau_cov",
                                             "master_inv", "master_cov",
                                             "replica", "unscaled", "exact_sum",
                                             "regrouped", "regrouped_unscaled",
                                             "lost_tau"};

void require(bool yes, const char* message) {
  if (!yes) throw std::runtime_error(message);
}

std::vector<Stored> read_inputs(const char* path) {
  std::ifstream stream(path);
  require(bool(stream), "open input states");
  std::vector<Stored> rows;
  int id = -1;
  while (stream >> id) {
    require(id == static_cast<int>(rows.size()), "ordered input state id");
    const auto number = [&stream]() {
      std::string token;
      require(bool(stream >> token) && token.find("0x") != std::string::npos,
              "hexadecimal binary64 token");
      char* end = nullptr;
      const double value = std::strtod(token.c_str(), &end);
      require(*end == '\0' && std::isfinite(value), "finite binary64 token");
      return value;
    };
    Stored in{};
    in.eos.gamma = number();
    in.g.sqrt_gamma = number();
    in.g.determinant = in.g.sqrt_gamma*in.g.sqrt_gamma;
    in.u.D = number();
    for (int j = 0; j < 3; ++j) in.u.S[j] = number();
    in.u.tau = number();
    in.g.metric.alpha = 1.0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) in.g.metric.gamma[j][k] = number();
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) in.g.inverse[j][k] = number();
    rows.push_back(in);
  }
  require(stream.eof() && !rows.empty(), "input state file format");
  return rows;
}

void sample(const char* path, std::uint64_t seed) {
  std::mt19937_64 random(seed);
  const auto uniform = [&random](double low, double high) {
    const double unit = static_cast<double>(random() >> 11)*0x1p-53;
    return low+(high-low)*unit;
  };
  std::ofstream stream(path);
  require(bool(stream), "open sample output");
  for (int id = 0; id < 2*stratum_size; ++id) {
    const bool wide = id >= stratum_size;
    const double correlation = wide ? 0.3 : 0.08;
    gh::MetricPoint m{};
    m.alpha = 1.0;
    for (int i = 0; i < 3; ++i) m.gamma[i][i] = uniform(0.6, 3.0);
    for (int i = 0; i < 3; ++i)
      for (int j = i+1; j < 3; ++j)
        m.gamma[i][j] = m.gamma[j][i] = uniform(-correlation, correlation)*
            std::sqrt(m.gamma[i][i]*m.gamma[j][j]);
    double direction[3]{}, length2 = 0.0;
    for (double& x : direction) x = uniform(-1.0, 1.0);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        length2 += m.gamma[i][j]*direction[i]*direction[j];
    double speed = 0.0, rho = 0.0, ratio = 0.0, gamma = 0.0;
    if (wide) {
      const double z = std::pow(10.0, uniform(-3.0, std::log10(50.0)));
      speed = z/std::sqrt(1.0+z*z);
      rho = std::pow(10.0, uniform(-6.0, 6.0));
      ratio = std::pow(10.0, uniform(-10.0, 2.0));
      gamma = uniform(1.1, 2.0);
    } else {
      const double drawn = uniform(0.05, 0.99);
      speed = id%7 == 0 ? 0.99875 : drawn;
      rho = std::pow(10.0, uniform(-4.0, 3.0));
      ratio = std::pow(10.0, uniform(-8.0, 2.0));
      gamma = id%3 == 0 ? 4.0/3.0 : id%3 == 1 ? 5.0/3.0 : 2.0;
    }
    gh::Primitive p{};
    p.rho = rho;
    p.p = rho*ratio;
    for (int i = 0; i < 3; ++i) p.v[i] = speed*direction[i]/std::sqrt(length2);
    const auto g = gh::prepare(m);
    require(g.status == gh::Status::ok, "sample geometry");
    const auto u = gh::to_conserved(p, g.value, {gamma});
    require(u.status == gh::Status::ok, "sample conserved state");
    stream << std::dec << id << std::hexfloat << ' ' << gamma << ' '
           << g.value.sqrt_gamma << ' ' << u.value.D;
    for (double x : u.value.S) stream << ' ' << x;
    stream << ' ' << u.value.tau;
    for (const auto& row : m.gamma) for (double x : row) stream << ' ' << x;
    for (const auto& row : g.value.inverse)
      for (double x : row) stream << ' ' << x;
    stream << '\n';
  }
  stream.flush();
  require(bool(stream), "write sample");
  std::cout << "M7 heldout sample states=" << 2*stratum_size << " seed=0x"
            << std::hex << seed << std::dec << '\n';
}

template <int M>
struct RecoverKernel {
  InputView in;
  PrimitiveView out;
  StatusView status;
  KOKKOS_INLINE_FUNCTION
  void operator()(const int i) const {
    const Stored& s = in(i);
    if constexpr (M == production) {
      const auto r = gh::recover(s.u, s.g, s.eos);
      out(i) = r.value;
      status(i) = static_cast<int>(r.status);
    } else if constexpr (M == dd) {
      const auto r = ad::recover(s.u, s.g, s.eos,
                                 ad::Strategy::unconditional_dd, false);
      out(i) = r.candidate.primitive;
      status(i) = static_cast<int>(r.candidate.status);
    } else if constexpr (M >= replica) {
      constexpr auto variant = static_cast<ab::Variant>(M-replica);
      const auto r = ab::recover<variant>(s.u, s.g, s.eos);
      out(i) = r.value;
      status(i) = static_cast<int>(r.status);
    } else {
      constexpr auto form = M == tau_inv || M == tau_cov ? fm::Form::tau
                                                       : fm::Form::master;
      constexpr auto metric = M == tau_inv || M == master_inv
          ? fm::Contraction::stored_inverse : fm::Contraction::covariant;
      const auto r = fm::recover(s.u, s.g, s.eos, form, metric);
      out(i) = r.value;
      status(i) = static_cast<int>(r.status);
    }
  }
};

template <int M>
void launch(const InputView& in, const PrimitiveView& out,
            const StatusView& status) {
  Kokkos::parallel_for(method_names[M],
      Kokkos::RangePolicy<lich::ExecutionSpace>(0, static_cast<int>(in.extent(0))),
      RecoverKernel<M>{in, out, status});
}

InputView upload(const std::vector<Stored>& rows, std::size_t count) {
  InputView in("heldout_in", count);
  auto host = Kokkos::create_mirror_view(in);
  for (std::size_t i = 0; i < count; ++i) host(i) = rows[i%rows.size()];
  Kokkos::deep_copy(in, host);
  return in;
}

template <int M>
void recover_one(const InputView& in, std::ostream& stream) {
  const std::size_t count = in.extent(0);
  PrimitiveView out("heldout_out", count);
  StatusView status("heldout_status", count);
  launch<M>(in, out, status);
  Kokkos::fence();
  const auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
  const auto code = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                      status);
  int rejected = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (code(i) != 0) {
      ++rejected;
      continue;
    }
    stream << std::dec << i << ' ' << method_names[M] << '_'
           << lich::ExecutionSpace::name() << std::hexfloat << ' ' << p(i).rho
           << ' ' << p(i).v[0] << ' ' << p(i).v[1] << ' ' << p(i).v[2] << ' '
           << p(i).p << '\n';
  }
  std::cout << "M7 heldout recover backend=" << lich::ExecutionSpace::name()
            << " method=" << method_names[M] << " states=" << count
            << " rejected=" << rejected << '\n';
}

void recover(const char* input, const char* output) {
  const auto rows = read_inputs(input);
  const InputView in = upload(rows, rows.size());
  std::ofstream stream(output);
  require(bool(stream), "open recovery output");
  recover_one<production>(in, stream);
  recover_one<dd>(in, stream);
  recover_one<tau_inv>(in, stream);
  recover_one<tau_cov>(in, stream);
  recover_one<master_inv>(in, stream);
  recover_one<master_cov>(in, stream);
  stream.flush();
  require(bool(stream), "write recovery output");
}

void ablate(const char* input, const char* output) {
  const auto rows = read_inputs(input);
  const InputView in = upload(rows, rows.size());
  std::ofstream stream(output);
  require(bool(stream), "open ablation output");
  recover_one<production>(in, stream);
  recover_one<tau_inv>(in, stream);
  recover_one<replica>(in, stream);
  recover_one<unscaled>(in, stream);
  recover_one<exact_sum>(in, stream);
  recover_one<regrouped>(in, stream);
  recover_one<regrouped_unscaled>(in, stream);
  recover_one<lost_tau>(in, stream);
  stream.flush();
  require(bool(stream), "write ablation output");
}

template <int M>
double measure(const InputView& in, const PrimitiveView& out,
               const StatusView& status, int launches) {
  Kokkos::fence();
  Kokkos::Timer timer;
  for (int n = 0; n < launches; ++n) {
    launch<M>(in, out, status);
    Kokkos::fence();
  }
  return static_cast<double>(in.extent(0))*launches/timer.seconds()*1e-6;
}

// The first selected method is the reference.
void bench(const char* input, const std::vector<int>& selected) {
  const auto rows = read_inputs(input);
  require(rows.size() == 358, "original stored states for timing");
  constexpr int trials = 5;
  const int timed = static_cast<int>(selected.size());
  const char* groups[2]{"ordinary", "difficult"};
  for (int group = 0; group < 2; ++group) {
    const std::vector<Stored> states(
        group == 0 ? rows.begin() : rows.begin()+258,
        group == 0 ? rows.begin()+258 : rows.end());
    for (const std::size_t batch : {std::size_t{2048}, std::size_t{262144}}) {
      const int launches = batch == 2048 ? 64 : 2;
      const InputView in = upload(states, batch);
      PrimitiveView out("bench_out", batch);
      StatusView status("bench_status", batch);
      const auto run = [&](int method) {
        if (method == production)
          return measure<production>(in, out, status, launches);
        if (method == tau_inv)
          return measure<tau_inv>(in, out, status, launches);
        if (method == tau_cov)
          return measure<tau_cov>(in, out, status, launches);
        if (method == regrouped)
          return measure<regrouped>(in, out, status, launches);
        require(method == dd, "timed method");
        return measure<dd>(in, out, status, launches);
      };
      std::vector<std::vector<double>> rate(timed);
      for (int m = 0; m < timed; ++m) {
        run(selected[m]);  // warm-up; also check that every state is accepted
        const auto code = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, status);
        for (std::size_t i = 0; i < batch; ++i)
          require(code(i) == 0, "timed recovery status");
      }
      for (int trial = 0; trial < trials; ++trial)
        for (int m = 0; m < timed; ++m) {
          const int index = (m+trial)%timed;
          rate[index].push_back(run(selected[index]));
        }
      double reference = 0.0;
      for (int m = 0; m < timed; ++m) {
        std::sort(rate[m].begin(), rate[m].end());
        const double median = rate[m][trials/2];
        if (m == 0) reference = median;
        std::cout << std::setprecision(4) << "M7 heldout bench backend="
                  << lich::ExecutionSpace::name() << " group=" << groups[group]
                  << " batch=" << batch << " method="
                  << method_names[selected[m]] << " median_Mstates_per_s="
                  << median << " min=" << rate[m].front() << " max="
                  << rate[m].back() << " time_over_production="
                  << reference/median << '\n';
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "sample" && argc == 3) sample(argv[2], sample_seed);
    else if (mode == "sample-fresh" && argc == 3) sample(argv[2], fresh_seed);
    else if (mode == "sample-replica" && argc == 3) sample(argv[2], replica_seed);
    else if (mode == "ablate" && argc == 4) ablate(argv[2], argv[3]);
    else if (mode == "recover" && argc == 4) recover(argv[2], argv[3]);
    else if (mode == "bench" && argc == 3)
      bench(argv[2], {production, tau_inv, tau_cov, dd});
    else if (mode == "bench-ablation" && argc == 3)
      bench(argv[2], {production, tau_inv, regrouped});
    else throw std::runtime_error(
        "usage: sample OUTPUT | sample-fresh OUTPUT | sample-replica OUTPUT | "
        "recover INPUT OUTPUT | "
        "ablate INPUT OUTPUT | bench ORIGINAL_INPUT | "
        "bench-ablation ORIGINAL_INPUT");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "M7 heldout ERROR: " << error.what() << '\n';
    return 1;
  }
}
