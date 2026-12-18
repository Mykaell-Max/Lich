#pragma once

#include "grhd_recovery_candidates.hpp"

// Test-only pressure-sign filter. The forward-error expression below is a
// conditioning-based estimate, NOT a proven enclosure. All resulting brackets
// are numerical/empirical, including when a shadow DD evaluation agrees.
namespace lich::diagnostic::adaptive {

enum class Strategy : int { per_residual, per_state, unconditional_dd };

struct Counts {
  int fp64_signs{}, dd_signs{}, shadow_checks{}, false_safe{}, uncertain{};
  int escalated{}, dd_states{}, final_dd_checks{};
};

struct Result { Candidate candidate; Counts counts; };

struct Input {
  Real D, tau, s2, momentum_abs, gamma;
  Real raised[3];
  dd::Input extended;
  bool dd_ready{};
};

struct Estimate { Real residual, error; bool usable; };

KOKKOS_INLINE_FUNCTION
Input prepare(grhd::Densitized weighted, const grhd::Geometry& g,
              srhd::GammaLaw eos) {
  Input u{};
  u.D = weighted.D/g.sqrt_gamma;
  u.tau = weighted.tau/g.sqrt_gamma;
  u.gamma = eos.gamma;
  Real S[3]{};
  for (int i=0;i<3;++i) S[i]=weighted.S[i]/g.sqrt_gamma;
  for (int i=0;i<3;++i)
    for (int j=0;j<3;++j) {
      const Real term=g.inverse[i][j]*S[j];
      u.raised[i]+=term;
      u.momentum_abs+=Kokkos::abs(S[i]*term);
    }
  for (int i=0;i<3;++i) u.s2+=S[i]*u.raised[i];
  return u;
}

// Operation-count/conditioning model for the complete stable residual.
// gamma_n accounts for n rounded operations; the contraction allowance of 32
// covers the divisions, nine products, six row sums and three final products
// and sums. Error-radius arithmetic itself is FP64 and not outward rounded:
// this is an ESTIMATE, not a mathematically certified bound.
KOKKOS_INLINE_FUNCTION
Estimate estimate(Real p, const Input& u) {
  const Real q=(u.D+u.tau)+p;
  const Real q2=q*q;
  if (!(q>0.0 && q2>0.0 && u.s2>=0.0 && u.gamma>1.0))
    return {0.0,0.0,false};
  const Real v2=u.s2/q2;
  if (!(v2>=0.0 && v2<1.0)) return {0.0,0.0,false};
  const Real W=1.0/Kokkos::sqrt(1.0-v2);
  const Real W2=W*W;
  const Real wm1=W2*v2/(W+1.0);
  const Real gamma_factor=u.gamma/(u.gamma-1.0);
  const Real factor=gamma_factor*W2-1.0;
  const Real kinetic=u.D*wm1;
  const Real thermal=p*factor;
  const Real residual=(u.tau-kinetic)-thermal;
  constexpr Real unit=0x1p-53;
  const Real g1=unit/(1.0-unit);
  const Real g3=3.0*unit/(1.0-3.0*unit);
  const Real g4=4.0*unit/(1.0-4.0*unit);
  const Real g32=32.0*unit/(1.0-32.0*unit);
  const Real D_error=g1*Kokkos::abs(u.D);
  const Real tau_error=g1*Kokkos::abs(u.tau);
  const Real q_error=D_error+tau_error+
      g4*(Kokkos::abs(u.D)+Kokkos::abs(u.tau)+Kokkos::abs(p));
  const Real s2_error=g32*u.momentum_abs;
  const Real q2_error=2.0*Kokkos::abs(q)*q_error+q_error*q_error+
      g1*Kokkos::abs(q2);
  if (!(q2_error>=0.0 && q2_error<0.5*q2))
    return {residual,0.0,false};
  const Real v2_error=s2_error/(q2-q2_error)+
      Kokkos::abs(u.s2)*q2_error/(q2*(q2-q2_error))+g1*Kokkos::abs(v2);
  const Real one_minus=1.0-v2;
  const Real rad_error=v2_error+g1*Kokkos::abs(one_minus);
  if (!(rad_error>=0.0 && rad_error<0.5*one_minus))
    return {residual,0.0,false};
  const Real W_max=1.0/Kokkos::sqrt(one_minus-rad_error);
  const Real W_error=0.5*W_max*W_max*W_max*rad_error+g3*W_max;
  const Real W2_error=(2.0*W+W_error)*W_error+g1*W2;
  const Real numerator=W2*v2;
  const Real num_error=Kokkos::abs(W2)*v2_error+
      Kokkos::abs(v2)*W2_error+W2_error*v2_error+g1*Kokkos::abs(numerator);
  const Real denominator=W+1.0;
  const Real den_error=W_error+g1*Kokkos::abs(denominator);
  if (!(den_error>=0.0 && den_error<0.5*denominator))
    return {residual,0.0,false};
  const Real wm1_error=num_error/(denominator-den_error)+
      Kokkos::abs(numerator)*den_error/
          (denominator*(denominator-den_error))+g1*Kokkos::abs(wm1);
  const Real kinetic_error=Kokkos::abs(u.D)*wm1_error+
      D_error*Kokkos::abs(wm1)+D_error*wm1_error+g1*Kokkos::abs(kinetic);
  const Real ratio_error=g3*Kokkos::abs(gamma_factor);
  const Real factor_error=Kokkos::abs(gamma_factor)*W2_error+
      ratio_error*Kokkos::abs(W2)+ratio_error*W2_error+
      g3*(Kokkos::abs(gamma_factor*W2)+1.0);
  const Real thermal_error=Kokkos::abs(p)*factor_error+
      g1*Kokkos::abs(thermal);
  const Real error=tau_error+kinetic_error+thermal_error+
      g3*(Kokkos::abs(u.tau)+Kokkos::abs(kinetic)+Kokkos::abs(thermal));
  return {residual,error,Kokkos::isfinite(residual) &&
      Kokkos::isfinite(error) && error>0.0};
}

struct Sign { int value; bool fp64_accepted; bool uncertain; };

KOKKOS_INLINE_FUNCTION
Sign sign(Real p, Input& u, grhd::Densitized weighted,
          const grhd::Geometry& g, srhd::GammaLaw eos,
          Strategy strategy, bool shadow,
          bool& state_escalated, Counts& counts) {
  const bool always_dd=strategy==Strategy::unconditional_dd ||
      (strategy==Strategy::per_state && state_escalated);
  if (!always_dd) {
    const Estimate trial=estimate(p,u);
    if (trial.usable && Kokkos::abs(trial.residual)>trial.error) {
      ++counts.fp64_signs;
      const int fp_sign=trial.residual>0.0 ? 1 : -1;
      if (shadow) {
        if (!u.dd_ready) {
          u.extended=dd::prepare(weighted,g,eos,true);
          u.dd_ready=true;
        }
        ++counts.shadow_checks;
        const dd::Word exact=dd::pressure_balance(p,u.extended,true);
        const Real value=exact.hi+exact.lo;
        const int dd_sign=value>0.0 ? 1 : value<0.0 ? -1 : 0;
        if (dd_sign!=fp_sign) ++counts.false_safe;
        if (dd_sign==0 || !Kokkos::isfinite(value)) {
          ++counts.uncertain;
          return {0,true,true};
        }
        // Shadow mode updates from the DD sign; no uncertified sign is used.
        return {dd_sign,true,false};
      }
      return {fp_sign,true,false};
    }
  }
  if (strategy==Strategy::per_state && !state_escalated) {
    state_escalated=true;
    ++counts.escalated;
  }
  if (counts.dd_signs==0) ++counts.dd_states;
  ++counts.dd_signs;
  if (!u.dd_ready) {
    u.extended=dd::prepare(weighted,g,eos,true);
    u.dd_ready=true;
  }
  const dd::Word accurate=dd::pressure_balance(p,u.extended,true);
  const Real value=accurate.hi+accurate.lo;
  if (!Kokkos::isfinite(value) || value==0.0) {
    ++counts.uncertain;
    return {0,false,true};
  }
  return {value>0.0 ? 1 : -1,false,false};
}

KOKKOS_INLINE_FUNCTION
Result recover(grhd::Densitized weighted, const grhd::Geometry& g,
               srhd::GammaLaw eos, Strategy strategy, bool shadow) {
  Result result{};
  result.candidate.status=grhd::Status::recovery_failure;
  if (!srhd::valid_eos(eos)) {
    result.candidate.status=grhd::Status::invalid_eos;
    return result;
  }
  if (!grhd::finite(weighted)) {
    result.candidate.status=grhd::Status::nonfinite_state;
    return result;
  }
  if (!(g.sqrt_gamma>0.0 && Kokkos::isfinite(g.sqrt_gamma))) {
    result.candidate.status=grhd::Status::invalid_metric;
    return result;
  }
  Input u=prepare(weighted,g,eos);
  const Real E=u.D+u.tau;
  if (!(u.D>0.0 && u.s2>=0.0 && E>0.0 &&
        E*E>u.D*u.D+u.s2) || !Kokkos::isfinite(E) ||
      !Kokkos::isfinite(u.s2)) {
    result.candidate.status=grhd::Status::invalid_conserved;
    return result;
  }
  bool state_escalated=false;
  Real low=0.0,high=E>1.0 ? E : 1.0;
  Sign left=sign(low,u,weighted,g,eos,strategy,shadow,state_escalated,result.counts);
  Sign right=sign(high,u,weighted,g,eos,strategy,shadow,state_escalated,result.counts);
  for (int i=0;i<128 && !right.uncertain && right.value>=0;++i) {
    high*=2.0;
    right=sign(high,u,weighted,g,eos,strategy,shadow,state_escalated,result.counts);
  }
  if (left.uncertain || right.uncertain || left.value<=0 || right.value>=0)
    return result;
  int iteration=0;
  for (;iteration<120;++iteration) {
    const Real mid=low+0.5*(high-low);
    if (mid==low || mid==high) break;
    const Sign s=sign(mid,u,weighted,g,eos,strategy,shadow,state_escalated,result.counts);
    if (s.uncertain) return result;
    if (s.value>0) low=mid;
    else high=mid;
  }
  if (iteration==120) return result;
  const Real p=low+0.5*(high-low),q=E+p;
  grhd::Primitive primitive{};
  primitive.p=p;
  for (int i=0;i<3;++i) primitive.v[i]=u.raised[i]/q;
  const Real v2=grhd::velocity_squared(primitive,g);
  primitive.rho=u.D*Kokkos::sqrt(1.0-v2);
  const auto primitive_status=grhd::validate(primitive,g,eos);
  if (primitive_status!=grhd::Status::ok) {
    result.candidate.status=primitive_status;
    return result;
  }
  if (!u.dd_ready) u.extended=dd::prepare(weighted,g,eos,true);
  ++result.counts.final_dd_checks;
  const dd::Word final_residual=dd::pressure_balance(p,u.extended,true);
  const Real residual=final_residual.hi+final_residual.lo;
  if (!Kokkos::isfinite(residual)) {
    result.candidate.status=grhd::Status::arithmetic_failure;
    return result;
  }
  result.candidate={grhd::Status::ok,primitive,iteration,low,high,residual};
  return result;
}

}  // namespace lich::diagnostic::adaptive
