#include "grhd_double_double.hpp"
#include <Kokkos_Core.hpp>
#include <iomanip>
#include <iostream>

using lich::Real;
namespace dd = lich::diagnostic::dd;

struct Row { dd::Word a,b; };
struct Results { dd::Word sum,fast,product,addition,subtraction,
                          multiplication,qc,dw2,square_root; };

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  constexpr int count = 10;
  const Row rows[count]{
      {{1.0,0x1p-54},{1.0,-0x1p-54}},
      {{1.0,0x1p-53},{-1.0,0x1p-54}},
      {{0x1.0000001p+20,0x1p-35},{0x1.fffffffep-21,-0x1p-75}},
      {{0x1p-80,0x1p-133},{0x1.23p-40,0x1p-93}},
      {{0x1p+80,-0x1p+27},{0x1.35p+20,0x1p-33}},
      {{0x1.fffffffffffffp-1,-0x1p-55},{0x1.0000000000001p+0,0x1p-53}},
      {{0x1.5p+0,0x1p-54},{0x1.1p+0,-0x1p-54}},
      {{0x1p-30,-0x1p-83},{-0x1p-30,0x1p-84}},
      {{0x1.23456789abcdp+0,0x1p-54},{0x1.111111111111p+0,-0x1p-54}},
      {{0x1.fffffffffffffp+10,0x1p-43},{0x1.0000000000001p-10,-0x1p-63}}};
  Kokkos::View<Row*,lich::MemorySpace> input("dd_input",count);
  Kokkos::View<Results*,lich::MemorySpace> output("dd_output",count);
  auto host = Kokkos::create_mirror_view(input);
  for (int i=0;i<count;++i) host(i)=rows[i];
  Kokkos::deep_copy(input,host);
  Kokkos::parallel_for("dd_arithmetic",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,count),
      KOKKOS_LAMBDA(int i) {
    const Row r=input(i);
    output(i)={dd::two_sum(r.a.hi,r.b.hi),
               dd::fast_two_sum_guarded(r.b.hi,r.a.hi),
               dd::two_prod(r.a.hi,r.b.hi),
               dd::add(r.a,r.b),dd::sub(r.a,r.b),dd::mul(r.a,r.b),
               dd::div_qc(r.a,r.b),dd::div_dw2(r.a,r.b),
               r.a.hi>0.0 ? dd::sqrt_newton(r.a,false) : dd::Word{0.0,0.0}};
  });
  const auto result=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},output);
  std::cout<<std::setprecision(17);
  for (int i=0;i<count;++i) {
    std::cout<<"dd_arithmetic id="<<i<<" backend="<<lich::ExecutionSpace::name()
             <<" ahi="<<rows[i].a.hi<<" alo="<<rows[i].a.lo
             <<" bhi="<<rows[i].b.hi<<" blo="<<rows[i].b.lo;
    const char* names[9]{"sum","fast","product","add","sub","mul",
                         "div_qc","div_dw2","sqrt"};
    const dd::Word values[9]{result(i).sum,result(i).fast,result(i).product,
                             result(i).addition,result(i).subtraction,
                             result(i).multiplication,result(i).qc,
                             result(i).dw2,result(i).square_root};
    for (int k=0;k<9;++k)
      std::cout<<' '<<names[k]<<"hi="<<values[k].hi
               <<' '<<names[k]<<"lo="<<values[k].lo;
    std::cout<<'\n';
  }
}
