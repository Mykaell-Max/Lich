#pragma once

#include <Kokkos_Core.hpp>

namespace lich {

using Real = double;
using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace = ExecutionSpace::memory_space;

inline constexpr const char* project_name = "Lich";

}  // namespace lich
