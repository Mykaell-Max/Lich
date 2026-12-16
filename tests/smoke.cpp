#include <lich/runtime.hpp>

#include <cmath>
#include <iostream>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    constexpr int size = 101;
    Kokkos::View<lich::Real*, lich::MemorySpace> values("values", size);
    Kokkos::parallel_for("fill", Kokkos::RangePolicy<lich::ExecutionSpace>(0, size),
                         KOKKOS_LAMBDA(const int i) {
                           values(i) = static_cast<lich::Real>(i + 1);
                         });
    lich::Real sum = 0.0;
    Kokkos::parallel_reduce("sum", Kokkos::RangePolicy<lich::ExecutionSpace>(0, size),
                            KOKKOS_LAMBDA(const int i, lich::Real& local) {
                              local += values(i);
                            }, sum);
    constexpr lich::Real expected = size * (size + 1) / 2.0;
    if (!std::isfinite(sum) || std::abs(sum - expected) > 1e-10) {
      std::cerr << "smoke FAIL: sum=" << sum << " expected=" << expected << '\n';
      result = 1;
    } else {
      std::cout << "smoke PASS: " << lich::ExecutionSpace::name() << " sum=" << sum << '\n';
    }
  }
  Kokkos::finalize();
  return result;
}
