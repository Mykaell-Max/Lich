#pragma once

#include <chrono>

namespace lich::distributed {

// Optional host-side accumulators. Per-rank values, never device-kernel clocks.
struct Timing {
  double physics = 0;
  double halo_staging = 0;
  double mpi_exchange = 0;
  double collectives = 0;
  double synchronization = 0;
  double diagnostics = 0;
};

class ScopedTiming {
 public:
  explicit ScopedTiming(double* total)
      : total_(total), started_(total ? clock::now() : clock::time_point{}) {}
  ScopedTiming(const ScopedTiming&) = delete;
  ScopedTiming& operator=(const ScopedTiming&) = delete;
  ~ScopedTiming() {
    if (total_)
      *total_ += std::chrono::duration<double>(clock::now() - started_).count();
  }

 private:
  using clock = std::chrono::steady_clock;
  double* total_;
  clock::time_point started_;
};

}  // namespace lich::distributed
