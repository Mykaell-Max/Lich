cmake_minimum_required(VERSION 3.24)
project(Lich VERSION 0.1.0 LANGUAGES CXX)

option(LICH_BUILD_TESTS "Build CTest smoke tests" ON)
option(LICH_BUILD_BENCHMARKS "Build Kokkos microbenchmarks" ON)
option(LICH_ENABLE_MPI "Enable optional MPI targets" OFF)
option(LICH_ENABLE_HDF5 "Enable optional parallel HDF5 checkpoint targets" OFF)
option(LICH_ENABLE_CUDA_MPI_PROBE "Build the opt-in two-rank CUDA/MPI transport probe" OFF)

if(LICH_ENABLE_HDF5 AND NOT LICH_ENABLE_MPI)
  message(FATAL_ERROR "Parallel HDF5 checkpoints require LICH_ENABLE_MPI=ON")
endif()
if(LICH_ENABLE_HDF5)
  enable_language(C)
endif()

find_package(Kokkos 5 CONFIG REQUIRED)
if(LICH_ENABLE_CUDA_MPI_PROBE AND
   (NOT LICH_BUILD_TESTS OR NOT LICH_ENABLE_MPI OR NOT Kokkos_ENABLE_CUDA))
  message(FATAL_ERROR "CUDA/MPI probe requires tests, MPI and CUDA-enabled Kokkos")
endif()
if(LICH_ENABLE_MPI)
  if(LICH_ENABLE_HDF5)
    find_package(MPI COMPONENTS C CXX REQUIRED)
  else()
    find_package(MPI COMPONENTS CXX REQUIRED)
  endif()
endif()
if(LICH_ENABLE_HDF5)
  set(HDF5_PREFER_PARALLEL TRUE)
  find_package(HDF5 REQUIRED COMPONENTS C)
  if(NOT HDF5_IS_PARALLEL)
    message(FATAL_ERROR "LICH_ENABLE_HDF5 requires a parallel HDF5 C library")
  endif()
  message(STATUS "Lich parallel HDF5 version: ${HDF5_VERSION}")
  message(STATUS "Lich parallel HDF5 C libraries: ${HDF5_C_LIBRARIES}")
endif()

add_library(lich_core INTERFACE)
target_compile_features(lich_core INTERFACE cxx_std_20)
target_include_directories(lich_core INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(lich_core INTERFACE Kokkos::kokkos)

add_executable(lich app/main.cpp)
target_link_libraries(lich PRIVATE lich_core)
add_executable(lich_kelvin_helmholtz app/kelvin_helmholtz.cpp)
target_link_libraries(lich_kelvin_helmholtz PRIVATE lich_core)

if(LICH_BUILD_TESTS)
  enable_testing()
  add_executable(lich_smoke tests/smoke.cpp)
  target_link_libraries(lich_smoke PRIVATE lich_core)
  add_test(NAME lich_smoke COMMAND lich_smoke)
  add_executable(lich_srhd_test tests/srhd_test.cpp)
  target_link_libraries(lich_srhd_test PRIVATE lich_core)
  add_test(NAME lich_srhd COMMAND lich_srhd_test)
  add_executable(lich_grhd_test tests/grhd_test.cpp)
  target_link_libraries(lich_grhd_test PRIVATE lich_core)
  add_test(NAME lich_grhd COMMAND lich_grhd_test)
  add_executable(lich_grhd_dd_arithmetic tests/grhd_dd_arithmetic.cpp)
  target_link_libraries(lich_grhd_dd_arithmetic PRIVATE lich_core)
  add_executable(lich_grhd_joint_fp64 tests/diagnose_grhd_joint_fp64.cpp)
  target_link_libraries(lich_grhd_joint_fp64 PRIVATE lich_core)
  add_executable(lich_grhd_heldout tests/diagnose_grhd_heldout.cpp)
  target_link_libraries(lich_grhd_heldout PRIVATE lich_core)
  add_executable(lich_recovery_baseline tests/diagnose_recovery_baseline.cpp)
  target_link_libraries(lich_recovery_baseline PRIVATE lich_core)
  add_executable(lich_solver_test tests/solver1d_test.cpp)
  target_link_libraries(lich_solver_test PRIVATE lich_core)
  add_test(NAME lich_solver COMMAND lich_solver_test)
  add_executable(lich_solver_m4_test tests/solver1d_m4_test.cpp)
  target_link_libraries(lich_solver_m4_test PRIVATE lich_core)
  target_compile_definitions(lich_solver_m4_test PRIVATE LICH_TEST_STAGE_FAULTS=1)
  add_test(NAME lich_solver_m4 COMMAND lich_solver_m4_test)
  add_executable(lich_cold_flow_test tests/cold_flow_test.cpp)
  target_link_libraries(lich_cold_flow_test PRIVATE lich_core)
  add_test(NAME lich_cold_flow COMMAND lich_cold_flow_test)
  add_executable(lich_solver2d_test tests/solver2d_test.cpp)
  target_link_libraries(lich_solver2d_test PRIVATE lich_core)
  target_compile_definitions(lich_solver2d_test PRIVATE LICH_TEST_2D_STAGE_FAULTS=1)
  add_test(NAME lich_solver2d COMMAND lich_solver2d_test)
  add_executable(lich_solver3d_test tests/solver3d_test.cpp)
  target_link_libraries(lich_solver3d_test PRIVATE lich_core)
  target_compile_definitions(lich_solver3d_test PRIVATE LICH_TEST_3D_STAGE_FAULTS=1)
  add_test(NAME lich_solver3d COMMAND lich_solver3d_test)
  add_executable(lich_grhd_solver3d_test tests/grhd_solver3d_test.cpp)
  target_link_libraries(lich_grhd_solver3d_test PRIVATE lich_core)
  target_compile_definitions(lich_grhd_solver3d_test PRIVATE LICH_TEST_GRHD3D_STAGE_FAULTS=1)
  add_test(NAME lich_grhd_solver3d COMMAND lich_grhd_solver3d_test)
  add_executable(lich_grhd_gauge_test tests/grhd_gauge_test.cpp)
  target_link_libraries(lich_grhd_gauge_test PRIVATE lich_core)
  add_test(NAME lich_grhd_gauge COMMAND lich_grhd_gauge_test)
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
    if(LICH_ENABLE_HDF5)
      if(NOT LICH_SOURCE_REVISION)
        find_package(Git QUIET)
        if(Git_FOUND)
          execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            OUTPUT_VARIABLE LICH_SOURCE_REVISION
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        endif()
      endif()
      if(NOT LICH_SOURCE_REVISION)
        message(FATAL_ERROR "Set LICH_SOURCE_REVISION for reproducible HDF5 metadata")
      endif()
      add_executable(lich_mpi_hdf5_roundtrip_test
        tests/mpi_hdf5_roundtrip_test.cpp)
      target_link_libraries(lich_mpi_hdf5_roundtrip_test
        PRIVATE lich_core MPI::MPI_CXX HDF5::HDF5)
      target_compile_definitions(lich_mpi_hdf5_roundtrip_test
        PRIVATE LICH_SOURCE_REVISION="${LICH_SOURCE_REVISION}")
      add_executable(lich_mpi_hdf5_restart_test
        tests/mpi_hdf5_restart_test.cpp)
      target_link_libraries(lich_mpi_hdf5_restart_test
        PRIVATE lich_core MPI::MPI_CXX HDF5::HDF5)
      target_compile_definitions(lich_mpi_hdf5_restart_test
        PRIVATE LICH_SOURCE_REVISION="${LICH_SOURCE_REVISION}")
      add_test(NAME lich_mpi_hdf5_restart_4
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                $<TARGET_FILE:lich_mpi_hdf5_restart_test>
                "${CMAKE_CURRENT_BINARY_DIR}/m6-restart")
      set_tests_properties(lich_mpi_hdf5_restart_4 PROPERTIES TIMEOUT 180)
    endif()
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
      if(LICH_ENABLE_HDF5)
        add_test(NAME lich_mpi_hdf5_roundtrip_${rank_count}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count}
                  $<TARGET_FILE:lich_mpi_hdf5_roundtrip_test>
                  "${CMAKE_CURRENT_BINARY_DIR}/m6-hdf5-${rank_count}.h5")
        set_tests_properties(lich_mpi_hdf5_roundtrip_${rank_count}
          PROPERTIES TIMEOUT 90)
      endif()
    endforeach()
  endif()
endif()

if(LICH_BUILD_BENCHMARKS)
  add_executable(lich_triad benchmarks/micro/triad.cpp)
  target_link_libraries(lich_triad PRIVATE lich_core)
  add_executable(lich_solver3d_bench benchmarks/solver/solver3d.cpp)
  target_link_libraries(lich_solver3d_bench PRIVATE lich_core)
  if(LICH_ENABLE_MPI)
    if(NOT LICH_SOURCE_REVISION)
      find_package(Git QUIET)
      if(Git_FOUND)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
          WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
          OUTPUT_VARIABLE LICH_SOURCE_REVISION
          OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      endif()
    endif()
    if(NOT LICH_SOURCE_REVISION)
      message(FATAL_ERROR "Set LICH_SOURCE_REVISION for reproducible MPI benchmarks")
    endif()
    add_executable(lich_mpi_solver3d_bench benchmarks/solver/mpi_solver3d.cpp)
    target_link_libraries(lich_mpi_solver3d_bench PRIVATE lich_core MPI::MPI_CXX)
    target_compile_definitions(lich_mpi_solver3d_bench
      PRIVATE LICH_SOURCE_REVISION="${LICH_SOURCE_REVISION}")
    if(LICH_ENABLE_HDF5)
      add_executable(lich_mpi_hdf5_io_bench benchmarks/solver/mpi_hdf5_io.cpp)
      target_link_libraries(lich_mpi_hdf5_io_bench
        PRIVATE lich_core MPI::MPI_CXX HDF5::HDF5)
      target_compile_definitions(lich_mpi_hdf5_io_bench
        PRIVATE LICH_SOURCE_REVISION="${LICH_SOURCE_REVISION}")
    endif()
  endif()
endif()
