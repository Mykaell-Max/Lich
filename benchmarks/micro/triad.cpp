#include <lich/runtime.hpp>
#include <Kokkos_Timer.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

std::size_t positive_number(const char* value) {
  std::size_t parsed = 0;
  const std::string_view text(value);
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || parsed == 0) {
    throw std::invalid_argument("expected a positive integer");
  }
  return parsed;
}

struct Parameters {
  std::size_t size = 10'000'000;
  std::size_t repeats = 20;
  std::size_t trials = 5;
};

Parameters parse(int argc, char* argv[]) {
  Parameters p;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) throw std::invalid_argument("missing option value");
    const std::string_view option(argv[i]);
    const auto value = positive_number(argv[i + 1]);
    if (option == "--size") p.size = value;
    else if (option == "--repeats") p.repeats = value;
    else if (option == "--trials") p.trials = value;
    else throw std::invalid_argument("unknown option");
  }
  if (p.size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("size exceeds RangePolicy index limit");
  }
  return p;
}

int run(const Parameters& p) {
  using View = Kokkos::View<lich::Real*, lich::MemorySpace>;
  View a("a", p.size), b("b", p.size), c("c", p.size);
  Kokkos::deep_copy(a, 0.0);
  Kokkos::deep_copy(b, 2.0);
  Kokkos::deep_copy(c, 0.5);
  const auto policy = Kokkos::RangePolicy<lich::ExecutionSpace>(0, static_cast<int>(p.size));
  const auto kernel = [&]() {
    Kokkos::parallel_for("triad", policy, KOKKOS_LAMBDA(const int i) {
      a(i) = b(i) + 2.0 * c(i);
    });
  };

  kernel();
  lich::ExecutionSpace().fence();
  std::vector<double> seconds;
  seconds.reserve(p.trials);
  for (std::size_t trial = 0; trial < p.trials; ++trial) {
    Kokkos::Timer timer;
    for (std::size_t repeat = 0; repeat < p.repeats; ++repeat) kernel();
    lich::ExecutionSpace().fence();
    seconds.push_back(timer.seconds() / static_cast<double>(p.repeats));
  }

  lich::Real checksum = 0.0;
  Kokkos::parallel_reduce("checksum", policy,
                          KOKKOS_LAMBDA(const int i, lich::Real& local) {
                            local += a(i);
                          }, checksum);
  const double expected = 3.0 * static_cast<double>(p.size);
  if (!std::isfinite(checksum) || std::abs(checksum - expected) > 1e-12 * expected) {
    std::cerr << "triad FAIL: checksum=" << checksum << " expected=" << expected << '\n';
    return 1;
  }
  std::sort(seconds.begin(), seconds.end());
  const double median = (seconds[(p.trials - 1) / 2] + seconds[p.trials / 2]) / 2.0;
  const double bytes = 3.0 * sizeof(lich::Real) * static_cast<double>(p.size);
  std::cout << std::setprecision(17)
            << "backend=" << lich::ExecutionSpace::name()
            << " size=" << p.size << " repeats=" << p.repeats
            << " trials=" << p.trials << " checksum=" << checksum
            << " min_ms=" << seconds.front() * 1e3
            << " median_ms=" << median * 1e3
            << " max_ms=" << seconds.back() * 1e3
            << " effective_GBps=" << bytes / median / 1e9 << '\n';
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  Parameters p;
  try {
    p = parse(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\nusage: lich_triad [--size N] [--repeats N] [--trials N]\n";
    return 2;
  }
  Kokkos::initialize(argc, argv);
  int result = 1;
  {
    result = run(p);
  }
  Kokkos::finalize();
  return result;
}
