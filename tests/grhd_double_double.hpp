#pragma once

#include <lich/grhd.hpp>

// Isolated diagnostic arithmetic; finite normal-range inputs only. The
// published algorithms motivate these operations but confer no proven bound
// on this implementation. No production header includes this file.
namespace lich::diagnostic::dd {

struct Word { Real hi, lo; };

KOKKOS_INLINE_FUNCTION
Word two_sum(Real a, Real b) {
  const Real s = a+b;
  const Real z = s-a;
  return {s,(a-(s-z))+(b-z)};
}

KOKKOS_INLINE_FUNCTION
Word fast_two_sum_guarded(Real a, Real b) {
  if (Kokkos::abs(a) < Kokkos::abs(b)) {
    const Real t = a; a = b; b = t;
  }
  const Real s = a+b;
  return {s,b-(s-a)};
}

KOKKOS_INLINE_FUNCTION
Word two_prod(Real a, Real b) {
  const Real p = a*b;
  return {p,Kokkos::fma(a,b,-p)};
}

KOKKOS_INLINE_FUNCTION
Word norm(Word x) { return fast_two_sum_guarded(x.hi,x.lo); }

KOKKOS_INLINE_FUNCTION
Word neg(Word x) { return {-x.hi,-x.lo}; }

KOKKOS_INLINE_FUNCTION
Word add(Word a, Word b) {
  const Word s = two_sum(a.hi,b.hi);
  const Word t = two_sum(a.lo,b.lo);
  const Word u = two_sum(s.lo,t.hi);
  const Word v = fast_two_sum_guarded(s.hi,u.hi);
  return norm({v.hi,v.lo+u.lo+t.lo});
}

KOKKOS_INLINE_FUNCTION
Word sub(Word a, Word b) { return add(a,neg(b)); }

KOKKOS_INLINE_FUNCTION
Word mul(Word a, Word b) {
  const Word p = two_prod(a.hi,b.hi);
  const Word c = two_sum(a.hi*b.lo,a.lo*b.hi);
  const Word s = two_sum(p.lo,c.hi);
  const Word t = fast_two_sum_guarded(p.hi,s.hi);
  return norm({t.hi,t.lo+s.lo+c.lo+a.lo*b.lo});
}

// Three quotient corrections, each with a two-word remainder.
KOKKOS_INLINE_FUNCTION
Word div_qc(Word a, Word b) {
  const Real q1 = a.hi/b.hi;
  const Word r1 = sub(a,mul(b,{q1,0.0}));
  const Real q2 = r1.hi/b.hi;
  const Word r2 = sub(r1,mul(b,{q2,0.0}));
  const Real q3 = r2.hi/b.hi;
  return add(add({q1,0.0},{q2,0.0}),{q3,0.0});
}

// DWDivDW2 structure (Joldes, Muller, Popescu 2017, Algorithm 17).
// This independent implementation does not claim its published error bound.
KOKKOS_INLINE_FUNCTION
Word div_dw2(Word a, Word b) {
  const Real q1 = a.hi/b.hi;
  const Word product = mul(b,{q1,0.0});
  const Real delta_h = a.hi-product.hi;
  const Real delta_l = a.lo-product.lo;
  const Real delta = delta_h+delta_l;
  const Real q2 = delta/b.hi;
  return fast_two_sum_guarded(q1,q2);
}

KOKKOS_INLINE_FUNCTION
Word divide(Word a, Word b, bool dw2) {
  return dw2 ? div_dw2(a,b) : div_qc(a,b);
}

KOKKOS_INLINE_FUNCTION
Word sqrt_newton(Word a, bool dw2) {
  const Real seed = Kokkos::sqrt(a.hi);
  const Word base{seed,0.0};
  const Word defect = sub(a,mul(base,base));
  const Word correction = divide(defect,{2.0*seed,0.0},dw2);
  return add(base,correction);
}

struct Input { Word D, tau, s2, gamma; };
struct Trace { Word D, tau, s2, q, v2, W, kinetic, thermal, residual; };

KOKKOS_INLINE_FUNCTION
Input prepare(grhd::Densitized weighted, const grhd::Geometry& g,
              srhd::GammaLaw eos, bool dw2) {
  const Word scale{g.sqrt_gamma,0.0};
  const Word D = divide({weighted.D,0.0},scale,dw2);
  const Word tau = divide({weighted.tau,0.0},scale,dw2);
  Word S[3]{}, raised[3]{};
  for (int i=0; i<3; ++i)
    S[i] = divide({weighted.S[i],0.0},scale,dw2);
  for (int i=0; i<3; ++i)
    for (int j=0; j<3; ++j)
      raised[i] = add(raised[i],mul({g.inverse[i][j],0.0},S[j]));
  Word s2{};
  for (int i=0; i<3; ++i) s2 = add(s2,mul(S[i],raised[i]));
  return {D,tau,s2,{eos.gamma,0.0}};
}

KOKKOS_INLINE_FUNCTION
Trace trace(Real p, Input u, bool dw2) {
  const Word one{1.0,0.0};
  const Word q = add(add(u.D,u.tau),{p,0.0});
  const Word v2 = divide(u.s2,mul(q,q),dw2);
  const Word W = divide(one,sqrt_newton(sub(one,v2),dw2),dw2);
  const Word W2 = mul(W,W);
  const Word Wminus1 = divide(mul(W2,v2),add(W,one),dw2);
  const Word factor = sub(mul(divide(u.gamma,sub(u.gamma,one),dw2),W2),one);
  const Word kinetic = mul(u.D,Wminus1);
  const Word thermal = mul({p,0.0},factor);
  const Word residual = sub(sub(u.tau,kinetic),thermal);
  return {u.D,u.tau,u.s2,q,v2,W,kinetic,thermal,residual};
}

KOKKOS_INLINE_FUNCTION
Word pressure_balance(Real p, Input u, bool dw2) {
  return trace(p,u,dw2).residual;
}

}  // namespace lich::diagnostic::dd
