#include <lich/runtime.hpp>

#include <iostream>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  {
    std::cout << lich::project_name << " M1 runtime: "
              << lich::ExecutionSpace::name() << '\n';
  }
  Kokkos::finalize();
}
