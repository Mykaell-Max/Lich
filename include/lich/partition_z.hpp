#pragma once

#include <algorithm>

namespace lich::distributed {

struct Slab {
  int global_nz = 0;
  int rank = -1;
  int ranks = 0;
  int begin = 0;
  int count = 0;
  int lower = -1;
  int upper = -1;
  bool periodic = false;
};

struct Partition {
  bool ok = false;
  Slab slab{};
};

// Quotient/remainder partition: lower ranks own the extra planes.
inline Partition partition_z(int global_nz, int rank, int ranks, bool periodic) {
  if (global_nz < 2 || ranks < 1 || rank < 0 || rank >= ranks ||
      global_nz / ranks < 2) return {};
  const int quotient = global_nz / ranks;
  const int remainder = global_nz % ranks;
  const int count = quotient + (rank < remainder ? 1 : 0);
  const int begin = rank * quotient + std::min(rank, remainder);
  const int lower = rank > 0 ? rank - 1 : periodic ? ranks - 1 : -1;
  const int upper = rank + 1 < ranks ? rank + 1 : periodic ? 0 : -1;
  return {true, {global_nz, rank, ranks, begin, count, lower, upper, periodic}};
}

}  // namespace lich::distributed
