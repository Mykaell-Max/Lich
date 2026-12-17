cmake_minimum_required(VERSION 3.24)
project(Lich VERSION 0.1.0 LANGUAGES CXX)

option(LICH_BUILD_TESTS "Build CTest smoke tests" ON)
option(LICH_BUILD_BENCHMARKS "Build Kokkos microbenchmarks" ON)
option(LICH_ENABLE_MPI "Enable optional MPI targets" OFF)
option(LICH_ENABLE_HDF5 "Enable HDF5 integration (future milestone)" OFF)
option(LICH_ENABLE_CUDA_MPI_PROBE "Build the opt-in two-rank CUDA/MPI transport probe" OFF)

if(LICH_ENABLE_HDF5)
  message(FATAL_ERROR "Parallel HDF5 integration is reserved for a later M6 stage")
endif()

find_package(Kokkos 5 CONFIG REQUIRED)
if(LICH_ENABLE_CUDA_MPI_PROBE AND
   (NOT LICH_BUILD_TESTS OR NOT LICH_ENABLE_MPI OR NOT Kokkos_ENABLE_CUDA))
  message(FATAL_ERROR "CUDA/MPI probe requires tests, MPI and CUDA-enabled Kokkos")
endif()
if(LICH_ENABLE_MPI)
  find_package(MPI COMPONENTS CXX REQUIRED)
endif()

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
  add_executable(lich_solver_m4_test tests/solver1d_m4_test.cpp)
  target_link_libraries(lich_solver_m4_test PRIVATE lich_core)
  target_compile_definitions(lich_solver_m4_test PRIVATE LICH_TEST_STAGE_FAULTS=1)
  add_test(NAME lich_solver_m4 COMMAND lich_solver_m4_test)
  add_executable(lich_solver2d_test tests/solver2d_test.cpp)
  target_link_libraries(lich_solver2d_test PRIVATE lich_core)
  target_compile_definitions(lich_solver2d_test PRIVATE LICH_TEST_2D_STAGE_FAULTS=1)
  add_test(NAME lich_solver2d COMMAND lich_solver2d_test)
  add_executable(lich_solver3d_test tests/solver3d_test.cpp)
  target_link_libraries(lich_solver3d_test PRIVATE lich_core)
  target_compile_definitions(lich_solver3d_test PRIVATE LICH_TEST_3D_STAGE_FAULTS=1)
  add_test(NAME lich_solver3d COMMAND lich_solver3d_test)
  if(LICH_ENABLE_MPI)
    add_executable(lich_mpi_halo_z_test tests/mpi_halo_z_test.cpp)
    target_link_libraries(lich_mpi_halo_z_test PRIVATE lich_core MPI::MPI_CXX)
    add_executable(lich_mpi_step_control_test tests/mpi_step_control_test.cpp)
    target_link_libraries(lich_mpi_step_control_test PRIVATE lich_core MPI::MPI_CXX)
    add_executable(lich_mpi_face_physics_z_test tests/mpi_face_physics_z_test.cpp)
    target_link_libraries(lich_mpi_face_physics_z_test PRIVATE lich_core MPI::MPI_CXX)
    add_executable(lich_mpi_kokkos_halo_z_test tests/mpi_kokkos_halo_z_test.cpp)
    target_link_libraries(lich_mpi_kokkos_halo_z_test PRIVATE lich_core MPI::MPI_CXX)
    add_executable(lich_mpi_xy_boundary_test tests/mpi_xy_boundary_test.cpp)
    target_link_libraries(lich_mpi_xy_boundary_test PRIVATE lich_core MPI::MPI_CXX)
    add_executable(lich_mpi_solver3d_test tests/mpi_solver3d_test.cpp)
    target_link_libraries(lich_mpi_solver3d_test PRIVATE lich_core MPI::MPI_CXX)
    target_compile_definitions(lich_mpi_solver3d_test PRIVATE LICH_TEST_MPI_STAGE_FAULTS=1)
    if(LICH_ENABLE_CUDA_MPI_PROBE)
      add_executable(lich_mpi_cuda_transport_test tests/mpi_cuda_transport_test.cpp)
      target_link_libraries(lich_mpi_cuda_transport_test PRIVATE lich_core MPI::MPI_CXX)
      add_test(NAME lich_mpi_cuda_transport_2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                $<TARGET_FILE:lich_mpi_cuda_transport_test>)
      set_tests_properties(lich_mpi_cuda_transport_2 PROPERTIES TIMEOUT 90)
    endif()
    foreach(rank_count 1 2 4)
      add_test(NAME lich_mpi_halo_z_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_halo_z_test>)
      add_test(NAME lich_mpi_step_control_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_step_control_test>)
      add_test(NAME lich_mpi_face_physics_z_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_face_physics_z_test>)
      add_test(NAME lich_mpi_kokkos_halo_z_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_kokkos_halo_z_test>)
      add_test(NAME lich_mpi_xy_boundary_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_xy_boundary_test>)
      add_test(NAME lich_mpi_solver3d_${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                $<TARGET_FILE:lich_mpi_solver3d_test>)
      set_tests_properties(lich_mpi_solver3d_${rank_count} PROPERTIES TIMEOUT 180)
    endforeach()
  endif()
endif()

if(LICH_BUILD_BENCHMARKS)
  add_executable(lich_triad benchmarks/micro/triad.cpp)
  target_link_libraries(lich_triad PRIVATE lich_core)
  add_executable(lich_solver3d_bench benchmarks/solver/solver3d.cpp)
  target_link_libraries(lich_solver3d_bench PRIVATE lich_core)
endif()
