cmake_minimum_required(VERSION 3.24)
project(Lich VERSION 0.1.0 LANGUAGES CXX)

option(LICH_BUILD_TESTS "Build CTest smoke tests" ON)
option(LICH_BUILD_BENCHMARKS "Build Kokkos microbenchmarks" ON)
option(LICH_ENABLE_MPI "Enable MPI integration (future milestone)" OFF)
option(LICH_ENABLE_HDF5 "Enable HDF5 integration (future milestone)" OFF)

if(LICH_ENABLE_MPI OR LICH_ENABLE_HDF5)
  message(FATAL_ERROR "MPI and HDF5 integration are reserved for a later milestone")
endif()

find_package(Kokkos 5 CONFIG REQUIRED)

add_library(lich_core INTERFACE)
target_compile_features(lich_core INTERFACE cxx_std_20)
target_include_directories(lich_core INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(lich_core INTERFACE Kokkos::kokkos)

add_executable(lich app/main.cpp)
target_link_libraries(lich PRIVATE lich_core)

if(LICH_BUILD_TESTS)
  enable_testing()
  add_executable(lich_smoke tests/smoke.cpp)
  target_link_libraries(lich_smoke PRIVATE lich_core)
  add_test(NAME lich_smoke COMMAND lich_smoke)
  add_executable(lich_srhd_test tests/srhd_test.cpp)
  target_link_libraries(lich_srhd_test PRIVATE lich_core)
  add_test(NAME lich_srhd COMMAND lich_srhd_test)
  add_executable(lich_solver_test tests/solver1d_test.cpp)
  target_link_libraries(lich_solver_test PRIVATE lich_core)
  add_test(NAME lich_solver COMMAND lich_solver_test)
endif()

if(LICH_BUILD_BENCHMARKS)
  add_executable(lich_triad benchmarks/micro/triad.cpp)
  target_link_libraries(lich_triad PRIVATE lich_core)
endif()
