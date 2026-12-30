#include <lich/grhd.hpp>
#include "grhd_recovery_candidates.hpp"
#include "grhd_adaptive_recovery.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lich::Real;
namespace gh = lich::grhd;
namespace sh = lich::srhd;

void require(bool yes, const char* message) {
  if (!yes) throw std::runtime_error(message);
}

double scaled(double a, double b) {
  return std::abs(a - b) / std::max({1.0, std::abs(a), std::abs(b)});
}

struct Input {
  gh::MetricPoint metric;
  gh::Primitive primitive;
  sh::GammaLaw eos;
};

struct Output {
  int metric_status, state_status, recovery_status, pressure_status;
  int source_status, stress_status;
  gh::Densitized conserved, source, flux[3];
  gh::StressEnergy stress;
  gh::Primitive recovered;
  gh::Speeds speeds[3];
  int flux_status[3], speed_status[3], iterations;
  Real residual;
};

// Diagnostic replay of the M2 pressure bisection on the selected execution
// space. It calls the production residual but does not modify recovery.
struct BracketTrace {
  Real low, high, scale, root;
  int iterations, reason;  // 0=stagnation, 1=invalid bracket, 2=max, 3=residual
};

KOKKOS_INLINE_FUNCTION
BracketTrace trace_bracket(gh::Densitized weighted, const gh::Geometry& g,
                           sh::GammaLaw eos) {
  const Real D = weighted.D/g.sqrt_gamma;
  const Real E = D+weighted.tau/g.sqrt_gamma;
  Real momentum[3]{}, raised[3]{};
  for (int i = 0; i < 3; ++i)
    momentum[i] = weighted.S[i]/g.sqrt_gamma;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      raised[i] += g.inverse[i][j]*momentum[j];
  Real momentum2 = 0.0;
  for (int i = 0; i < 3; ++i) momentum2 += momentum[i]*raised[i];
  const Real magnitude = Kokkos::sqrt(momentum2);
  Real scale = E;
  if (D > scale) scale = D;
  if (magnitude > scale) scale = magnitude;
  const Real d = D/scale, e = E/scale, s = magnitude/scale;
  const Real t = weighted.tau/g.sqrt_gamma/scale;
  const Real a = (eos.gamma-1.0)/eos.gamma;
  Real low = 0.0, high = 1.0;
  const Real f_low = sh::pressure_residual(low,d,e,t,s,0.0,0.0,a);
  const Real f_high = sh::pressure_residual(high,d,e,t,s,0.0,0.0,a);
  if (!Kokkos::isfinite(f_low) || !Kokkos::isfinite(f_high) ||
      !(f_low < 0.0 && f_high > 0.0))
    return {low,high,scale,0.0,0,1};
  Real x = 0.0, f = 0.0;
  int iteration = 0;
  for (; iteration < 120; ++iteration) {
    x = low + 0.5*(high-low);
    if (x == low || x == high) break;
    f = sh::pressure_residual(x,d,e,t,s,0.0,0.0,a);
    if (!Kokkos::isfinite(f))
      return {low,high,scale,x*scale,iteration+1,3};
    if (f < 0.0) low = x;
    else high = x;
  }
  if (iteration == 120) return {low,high,scale,x*scale,iteration,2};
  f = sh::pressure_residual(x,d,e,t,s,0.0,0.0,a);
  if (!Kokkos::isfinite(f) || Kokkos::fabs(f) > 1e-12*(e+x))
    return {low,high,scale,x*scale,iteration,3};
  return {low,high,scale,x*scale,iteration,0};
}

gh::MetricPoint flat() {
  gh::MetricPoint m{};
  m.alpha = 1.0;
  for (int i = 0; i < 3; ++i) m.gamma[i][i] = 1.0;
  return m;
}

gh::MetricPoint transformed() {
  auto m = flat();
  m.alpha = 0.8;
  m.beta[0] = 0.2 / 1.5;
  m.gamma[0][0] = 2.25;
  return m;
}

gh::MetricPoint curved() {
  auto m = flat();
  m.alpha = 0.9;
  m.beta[0] = 0.08; m.beta[1] = -0.06; m.beta[2] = 0.04;
  m.gamma[0][0] = 1.5; m.gamma[1][1] = 1.2; m.gamma[2][2] = 1.8;
  m.gamma[0][1] = m.gamma[1][0] = 0.2;
  m.gamma[0][2] = m.gamma[2][0] = -0.1;
  m.gamma[1][2] = m.gamma[2][1] = 0.15;
  m.d_alpha[0] = 0.07; m.d_alpha[1] = -0.04; m.d_alpha[2] = 0.03;
  for (int k = 0; k < 3; ++k) {
    for (int i = 0; i < 3; ++i) {
      m.d_beta[k][i] = 0.012 * (k + 1) * (i - 1);
      for (int j = i; j < 3; ++j) {
        m.d_gamma[k][i][j] = m.d_gamma[k][j][i] =
            0.008 * (k + 1) * (i + j - 1);
      }
    }
  }
  return m;
}

// Host-only reference: build the 4-metric, its inverse, and Christoffels
// independently of the production 3+1 source and Cholesky implementation.
struct Reference {
  long double inv3[3][3]{}, g4[4][4]{}, inv4[4][4]{}, dg[4][4][4]{};
  long double christoffel[4][4][4]{}, u4[4]{}, T[4][4]{};
  long double sqrt_gamma{}, D{}, S[3]{}, tau{}, flux[3][5]{}, source[5]{};
  long double normalization{};
};

Reference reference(const Input& in) {
  const auto& m = in.metric;
  const auto& p = in.primitive;
  Reference r{};
  const long double rho = p.rho, pressure = p.p, adiabatic = in.eos.gamma;
  const long double shift[3]{m.beta[0],m.beta[1],m.beta[2]};
  const long double velocity[3]{p.v[0],p.v[1],p.v[2]};
  const long double a = m.gamma[0][0], b = m.gamma[0][1], c = m.gamma[0][2];
  const long double d = m.gamma[1][1], e = m.gamma[1][2], f = m.gamma[2][2];
  const long double det = a * (d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d);
  require(det > 0.0L, "reference metric determinant");
  r.sqrt_gamma = std::sqrt(det);
  r.inv3[0][0] = (d*f-e*e)/det;
  r.inv3[0][1] = r.inv3[1][0] = (c*e-b*f)/det;
  r.inv3[0][2] = r.inv3[2][0] = (b*e-c*d)/det;
  r.inv3[1][1] = (a*f-c*c)/det;
  r.inv3[1][2] = r.inv3[2][1] = (b*c-a*e)/det;
  r.inv3[2][2] = (a*d-b*b)/det;
  const long double alpha = m.alpha;
  r.g4[0][0] = -alpha*alpha;
  r.inv4[0][0] = -1.0L/(alpha*alpha);
  for (int i = 0; i < 3; ++i) {
    r.inv4[0][i+1] = r.inv4[i+1][0] = shift[i]/(alpha*alpha);
    for (int j = 0; j < 3; ++j) {
      r.g4[0][0] += m.gamma[i][j]*shift[i]*shift[j];
      r.g4[0][i+1] += m.gamma[i][j]*shift[j];
      r.g4[i+1][j+1] = m.gamma[i][j];
      r.inv4[i+1][j+1] = r.inv3[i][j] -
          shift[i]*shift[j]/(alpha*alpha);
    }
    r.g4[i+1][0] = r.g4[0][i+1];
  }
  for (int k = 0; k < 3; ++k) {
    r.dg[k+1][0][0] = -2.0L*alpha*m.d_alpha[k];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        r.dg[k+1][0][0] += m.d_gamma[k][i][j]*shift[i]*shift[j] +
            2.0L*m.gamma[i][j]*shift[i]*m.d_beta[k][j];
        r.dg[k+1][0][i+1] += m.d_gamma[k][i][j]*shift[j] +
                                  m.gamma[i][j]*m.d_beta[k][j];
        r.dg[k+1][i+1][j+1] = m.d_gamma[k][i][j];
      }
    for (int i = 0; i < 3; ++i)
      r.dg[k+1][i+1][0] = r.dg[k+1][0][i+1];
  }
  for (int upper = 0; upper < 4; ++upper)
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu)
        for (int sigma = 0; sigma < 4; ++sigma)
          r.christoffel[upper][mu][nu] += 0.5L*r.inv4[upper][sigma]*
              (r.dg[mu][sigma][nu] + r.dg[nu][sigma][mu] -
               r.dg[sigma][mu][nu]);
  long double v2 = 0.0L;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      v2 += m.gamma[i][j]*velocity[i]*velocity[j];
  const long double W = 1.0L/std::sqrt(1.0L-v2);
  r.u4[0] = W/alpha;
  for (int i = 0; i < 3; ++i)
    r.u4[i+1] = W*(velocity[i]-shift[i]/alpha);
  for (int mu = 0; mu < 4; ++mu)
    for (int nu = 0; nu < 4; ++nu) {
      r.normalization += r.g4[mu][nu]*r.u4[mu]*r.u4[nu];
      r.T[mu][nu] = (rho + adiabatic*pressure/(adiabatic-1.0L))*
                        r.u4[mu]*r.u4[nu] + pressure*r.inv4[mu][nu];
    }
  r.D = rho*alpha*r.u4[0];
  for (int j = 0; j < 3; ++j)
    for (int nu = 0; nu < 4; ++nu)
      r.S[j] += alpha*r.T[0][nu]*r.g4[nu][j+1];
  r.tau = alpha*alpha*r.T[0][0]-r.D;
  for (int i = 0; i < 3; ++i) {
    const long double mass = alpha*r.sqrt_gamma*rho*r.u4[i+1];
    r.flux[i][0] = mass;
    for (int j = 0; j < 3; ++j)
      for (int nu = 0; nu < 4; ++nu)
        r.flux[i][j+1] += alpha*r.sqrt_gamma*r.T[i+1][nu]*r.g4[nu][j+1];
    r.flux[i][4] = alpha*alpha*r.sqrt_gamma*r.T[i+1][0]-mass;
  }
  for (int j = 0; j < 3; ++j)
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu)
        for (int lambda = 0; lambda < 4; ++lambda)
          r.source[j+1] += alpha*r.sqrt_gamma*r.T[mu][nu]*
              r.g4[nu][lambda]*r.christoffel[lambda][mu][j+1];
  for (int mu = 0; mu < 4; ++mu) {
    if (mu > 0) r.source[4] +=
        alpha*r.sqrt_gamma*r.T[mu][0]*m.d_alpha[mu-1];
    for (int nu = 0; nu < 4; ++nu)
      r.source[4] -= alpha*alpha*r.sqrt_gamma*r.T[mu][nu]*
                      r.christoffel[0][mu][nu];
  }
  return r;
}

struct ReferenceErrors {
  double geometry = 0.0, stress = 0.0, conserved = 0.0;
  double flux = 0.0, source = 0.0, normalization = 0.0;
  double pressure_root = 0.0;
};

// Separate host-only long-double bracketed pressure solve from the independently
// contracted 4D conserved state. No production recovery routine is used here.
long double reference_pressure(const Reference& r, long double gamma) {
  const long double energy = r.D + r.tau;
  long double momentum2 = 0.0L;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      momentum2 += r.inv3[i][j] * r.S[i] * r.S[j];
  auto residual = [&](long double pressure) {
    const long double q = energy + pressure;
    require(q > 0.0L && q*q > momentum2,
            "reference pressure trial inadmissible");
    const long double W = q/std::sqrt(q*q-momentum2);
    const long double rho = r.D/W;
    const long double enthalpy = 1.0L + gamma*pressure/
        ((gamma-1.0L)*rho);
    return rho*enthalpy*W*W-pressure-energy;
  };
  long double lower = 0.0L;
  long double upper = std::max(1.0L, energy);
  require(residual(lower) <= 0.0L, "reference pressure lower bracket");
  for (int iteration = 0; iteration < 128 && residual(upper) < 0.0L;
       ++iteration) upper *= 2.0L;
  require(residual(upper) >= 0.0L, "reference pressure upper bracket");
  for (int iteration = 0; iteration < 160; ++iteration) {
    const long double middle = lower + (upper-lower)/2.0L;
    if (residual(middle) < 0.0L) lower = middle;
    else upper = middle;
  }
  return lower + (upper-lower)/2.0L;
}

void check_reference(const Input& in, const Output& out, ReferenceErrors& error) {
  const auto r = reference(in);
  error.pressure_root = std::max(error.pressure_root,
      scaled(out.recovered.p, static_cast<double>(
          reference_pressure(r, in.eos.gamma))));
  require(error.pressure_root <= 1e-9,
          "independent long-double pressure recovery reference");
  const auto geometry = gh::prepare(in.metric);
  require(geometry.status == gh::Status::ok, "reference geometry preparation");
  error.geometry = std::max(error.geometry,
      scaled(geometry.value.sqrt_gamma,static_cast<double>(r.sqrt_gamma)));
  error.geometry = std::max(error.geometry,
      scaled(geometry.value.determinant,
             static_cast<double>(r.sqrt_gamma*r.sqrt_gamma)));
  require(scaled(geometry.value.sqrt_gamma,
                 static_cast<double>(r.sqrt_gamma)) <= 1e-12 &&
          scaled(geometry.value.determinant,
                 static_cast<double>(r.sqrt_gamma*r.sqrt_gamma)) <= 1e-12,
          "independent determinant reference");
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      error.geometry = std::max(error.geometry,
          scaled(geometry.value.inverse[i][j],
                 static_cast<double>(r.inv3[i][j])));
      error.geometry = std::max(error.geometry,
          scaled(geometry.value.K[i][j],
                 static_cast<double>(-in.metric.alpha*
                     r.christoffel[0][i+1][j+1])));
      require(scaled(geometry.value.inverse[i][j],
                     static_cast<double>(r.inv3[i][j])) <= 1e-12,
              "independent inverse reference");
      require(scaled(geometry.value.K[i][j],
                     static_cast<double>(-in.metric.alpha*
                         r.christoffel[0][i+1][j+1])) <= 1e-11,
              "extrinsic curvature sign and Christoffel reference");
      require(scaled(geometry.value.K[i][j],geometry.value.K[j][i]) <= 1e-12,
              "extrinsic curvature symmetry");
    }
  error.normalization = std::max(error.normalization,
      std::abs(static_cast<double>(r.normalization+1.0L)));
  require(error.normalization <= 1e-10,
          "four velocity normalization");
  const double sg = static_cast<double>(r.sqrt_gamma);
  const double expected[5]{sg*static_cast<double>(r.D),
      sg*static_cast<double>(r.S[0]), sg*static_cast<double>(r.S[1]),
      sg*static_cast<double>(r.S[2]), sg*static_cast<double>(r.tau)};
  const double actual[5]{out.conserved.D, out.conserved.S[0],
      out.conserved.S[1], out.conserved.S[2], out.conserved.tau};
  for (int mu = 0; mu < 4; ++mu)
    for (int nu = 0; nu < 4; ++nu) {
      error.stress = std::max(error.stress,
          scaled(out.stress.T[mu][nu], static_cast<double>(r.T[mu][nu])));
      require(scaled(out.stress.T[mu][nu], static_cast<double>(r.T[mu][nu]))
                  <= 1e-12, "4D stress-energy reference");
    }
  for (int c = 0; c < 5; ++c) {
    error.conserved = std::max(error.conserved,
                               scaled(actual[c], expected[c]));
    require(scaled(actual[c], expected[c]) <= 1e-12, "4D conserved reference");
  }
  for (int axis = 0; axis < 3; ++axis) {
    const double flux[5]{out.flux[axis].D, out.flux[axis].S[0],
        out.flux[axis].S[1], out.flux[axis].S[2], out.flux[axis].tau};
    for (int c = 0; c < 5; ++c) {
      error.flux = std::max(error.flux,
                         scaled(flux[c], static_cast<double>(r.flux[axis][c])));
      require(scaled(flux[c], static_cast<double>(r.flux[axis][c])) <= 1e-12,
              "4D coordinate flux reference");
    }
  }
  const double source[5]{out.source.D, out.source.S[0], out.source.S[1],
                          out.source.S[2], out.source.tau};
  for (int c = 0; c < 5; ++c) {
    error.source = std::max(error.source,
        scaled(source[c], static_cast<double>(r.source[c])));
    require(scaled(source[c], static_cast<double>(r.source[c])) <= 1e-11,
            "4D Christoffel source reference");
  }
}

std::vector<Input> fixtures() {
  std::vector<Input> cases;
  const gh::MetricPoint metrics[3]{flat(), transformed(), curved()};
  const double gammas[3]{4.0/3.0, 5.0/3.0, 2.0};
  for (int i = 0; i < 258; ++i) {
    const double rho = std::pow(10.0, -6.0 + 9.0*(i%43)/42.0);
    const double prho = std::pow(10.0, -4.0 + 7.0*((i*17)%43)/42.0);
    const double vx = 0.24*std::sin(0.31*i);
    const double vy = 0.22*std::cos(0.17*i);
    const double vz = 0.18*std::sin(0.23*i+0.3);
    cases.push_back({metrics[i%3], {rho, {vx,vy,vz}, rho*prho},
                     {gammas[(i/3)%3]}});
  }
  cases.push_back({flat(), {1.0, {0.99995,0.0,0.0}, 1.0},
                   {5.0/3.0}});
  cases.push_back({curved(), {0.5, {0.6,-0.2,0.1}, 1e-6},
                   {4.0/3.0}});
  cases.push_back({transformed(), {1.0, {0.1,0.05,0.02}, 1e-8},
                   {5.0/3.0}});
  cases.push_back({curved(), {1.0, {0.8,0.0,0.0}, 0.2},
                   {2.0}});
  return cases;
}

std::vector<Output> evaluate(const std::vector<Input>& inputs) {
  Kokkos::View<Input*, lich::MemorySpace> device_in("grhd_inputs", inputs.size());
  Kokkos::View<Output*, lich::MemorySpace> device_out("grhd_outputs", inputs.size());
  auto host_in = Kokkos::create_mirror_view(device_in);
  for (std::size_t i = 0; i < inputs.size(); ++i) host_in(i) = inputs[i];
  Kokkos::deep_copy(device_in, host_in);
  Kokkos::parallel_for("grhd_local", Kokkos::RangePolicy<lich::ExecutionSpace>(
      0, static_cast<int>(inputs.size())), KOKKOS_LAMBDA(const int index) {
    const Input in = device_in(index);
    Output out{};
    const auto geometry = gh::prepare(in.metric);
    out.metric_status = static_cast<int>(geometry.status);
    if (geometry.status == gh::Status::ok) {
      const auto state = gh::to_conserved(in.primitive, geometry.value, in.eos);
      out.state_status = static_cast<int>(state.status);
      if (state.status == gh::Status::ok) {
        out.conserved = state.value;
        const auto recovery = gh::recover(state.value, geometry.value, in.eos);
        out.recovery_status = static_cast<int>(recovery.status);
        out.pressure_status = static_cast<int>(recovery.pressure_status);
        out.recovered = recovery.value;
        out.iterations = recovery.iterations;
        out.residual = recovery.scaled_residual;
        const auto source = gh::geometric_source(in.primitive, geometry.value,
                                                 in.eos);
        const auto stress = gh::stress_energy(in.primitive, geometry.value,
                                              in.eos);
        out.source_status = static_cast<int>(source.status);
        out.source = source.value;
        out.stress_status = static_cast<int>(stress.status);
        out.stress = stress.value;
        for (int axis = 0; axis < 3; ++axis) {
          const auto flux = gh::coordinate_flux(in.primitive, geometry.value,
                                                in.eos, axis);
          const auto speeds = gh::characteristic_speeds(in.primitive,
                                                         geometry.value,
                                                         in.eos, axis);
          out.flux_status[axis] = static_cast<int>(flux.status);
          out.speed_status[axis] = static_cast<int>(speeds.status);
          out.flux[axis] = flux.value;
          out.speeds[axis] = speeds.value;
        }
      }
    }
    device_out(index) = out;
  });
  Kokkos::fence();
  const auto host_out = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, device_out);
  std::vector<Output> outputs(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) outputs[i] = host_out(i);
  return outputs;
}

std::vector<Input> adaptive_fixtures() {
  auto cases=fixtures();
  // Host-generated, deterministic independent sample. Seed and ranges are
  // fixed here and printed by the diagnostic driver; no existing case changes.
  std::uint32_t state=0x00c0ffeeu;
  const auto uniform=[&state]() {
    state=1664525u*state+1013904223u;
    return static_cast<double>(state >> 8)/16777216.0;
  };
  for (int n=0;n<96;++n) {
    gh::MetricPoint m=flat();
    const double a=0.6+2.4*uniform(),b=0.6+2.4*uniform();
    const double c=0.6+2.4*uniform();
    m.gamma[0][0]=a; m.gamma[1][1]=b; m.gamma[2][2]=c;
    const double xy=0.08*std::sqrt(a*b)*(2.0*uniform()-1.0);
    const double xz=0.08*std::sqrt(a*c)*(2.0*uniform()-1.0);
    const double yz=0.08*std::sqrt(b*c)*(2.0*uniform()-1.0);
    m.gamma[0][1]=m.gamma[1][0]=xy;
    m.gamma[0][2]=m.gamma[2][0]=xz;
    m.gamma[1][2]=m.gamma[2][1]=yz;
    m.alpha=0.6+1.4*uniform();
    for (int i=0;i<3;++i) m.beta[i]=0.2*(2.0*uniform()-1.0);
    double dir[3]{2.0*uniform()-1.0,2.0*uniform()-1.0,
                  2.0*uniform()-1.0};
    double length2=0.0;
    for (int i=0;i<3;++i)
      for (int j=0;j<3;++j) length2+=m.gamma[i][j]*dir[i]*dir[j];
    const double speed=n%7==0 ? 0.99875 : 0.05+0.94*uniform();
    const double scale=speed/std::sqrt(length2);
    const double rho=std::pow(10.0,-4.0+7.0*uniform());
    const double ratio=std::pow(10.0,-8.0+10.0*uniform());
    cases.push_back({m,{rho,{scale*dir[0],scale*dir[1],scale*dir[2]},
                        rho*ratio},{n%3==0 ? 4.0/3.0 :
                                    n%3==1 ? 5.0/3.0 : 2.0}});
  }
  return cases;
}

struct AdaptiveSet {
  lich::diagnostic::adaptive::Result dd,filter,state,filter_shadow,state_shadow;
};

struct AdaptiveUnitOutput {
  int positive,negative,uncertain,fp64_signs,dd_signs;
};

void adaptive_unit() {
  namespace ad=lich::diagnostic::adaptive;
  const auto g=gh::prepare(flat());
  require(g.status==gh::Status::ok,"adaptive unit metric");
  const sh::GammaLaw eos{2.0};
  const gh::Primitive primitive{1.0,{0.0,0.0,0.0},1.0};
  const auto conserved=gh::to_conserved(primitive,g.value,eos);
  require(conserved.status==gh::Status::ok,"adaptive unit conserved");
  Kokkos::View<AdaptiveUnitOutput*,lich::MemorySpace> device_out(
      "adaptive_unit",1);
  const auto weighted=conserved.value;
  const auto geometry=g.value;
  Kokkos::parallel_for("grhd_adaptive_unit",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,1),
      KOKKOS_LAMBDA(const int i) {
    auto u=ad::prepare(weighted,geometry,eos);
    ad::Counts counts{};
    bool escalated=false;
    const auto positive=ad::sign(0.5,u,weighted,geometry,eos,
        ad::Strategy::per_residual,true,escalated,counts);
    const auto negative=ad::sign(2.0,u,weighted,geometry,eos,
        ad::Strategy::per_residual,true,escalated,counts);
    const auto zero=ad::sign(1.0,u,weighted,geometry,eos,
        ad::Strategy::per_residual,true,escalated,counts);
    device_out(i)={positive.value,negative.value,zero.uncertain ? 1 : 0,
                   counts.fp64_signs,counts.dd_signs};
  });
  const auto result=Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_out);
  require(result(0).positive>0 && result(0).negative<0 &&
          result(0).uncertain==1 && result(0).fp64_signs>=2 &&
          result(0).dd_signs>=1,"adaptive sign/uncertainty unit");
  std::cout<<"M7 adaptive_unit backend="<<lich::ExecutionSpace::name()
           <<" positive="<<result(0).positive
           <<" negative="<<result(0).negative
           <<" exact_root_uncertain="<<result(0).uncertain
           <<" fp64_signs="<<result(0).fp64_signs
           <<" dd_signs="<<result(0).dd_signs<<" result=PASS\n";
}

void adaptive_study(const std::vector<Input>& inputs,
                    const std::vector<Output>& outputs) {
  namespace ad=lich::diagnostic::adaptive;
  Kokkos::View<Input*,lich::MemorySpace> device_in("adaptive_in",inputs.size());
  Kokkos::View<gh::Densitized*,lich::MemorySpace> device_u("adaptive_u",inputs.size());
  Kokkos::View<AdaptiveSet*,lich::MemorySpace> device_out("adaptive_out",inputs.size());
  auto host_in=Kokkos::create_mirror_view(device_in);
  auto host_u=Kokkos::create_mirror_view(device_u);
  for (std::size_t i=0;i<inputs.size();++i) {
    host_in(i)=inputs[i]; host_u(i)=outputs[i].conserved;
  }
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::deep_copy(device_u,host_u);
  Kokkos::parallel_for("grhd_adaptive_study",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,static_cast<int>(inputs.size())),
      KOKKOS_LAMBDA(const int i) {
    const Input in=device_in(i);
    const auto g=gh::prepare(in.metric);
    AdaptiveSet row{};
    if (g.status==gh::Status::ok) {
      row.dd=ad::recover(device_u(i),g.value,in.eos,
                         ad::Strategy::unconditional_dd,false);
      row.filter=ad::recover(device_u(i),g.value,in.eos,
                             ad::Strategy::per_residual,false);
      row.state=ad::recover(device_u(i),g.value,in.eos,
                            ad::Strategy::per_state,false);
      row.filter_shadow=ad::recover(device_u(i),g.value,in.eos,
                                    ad::Strategy::per_residual,true);
      row.state_shadow=ad::recover(device_u(i),g.value,in.eos,
                                   ad::Strategy::per_state,true);
    }
    device_out(i)=row;
  });
  const auto result=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},device_out);
  std::cout<<std::setprecision(17)
           <<"adaptive_domain seed=0x00c0ffee generated=96 "
           <<"rho=1e-4..1e3 p_over_rho=1e-8..1e2 speed=0.05..0.99875 "
           <<"metric_diagonal=0.6..3 off_diagonal_correlation<=0.08 "
           <<"alpha=0.6..2 shift_component=-0.2..0.2\n";
  for (std::size_t i=0;i<inputs.size();++i) {
    const auto& in=inputs[i];
    const auto& original=outputs[i];
    const auto g=gh::prepare(in.metric);
    require(g.status==gh::Status::ok && original.state_status==0,
            "adaptive fixture geometry/conserved state");
    std::cout<<"adaptive_case id="<<i
             <<" kind="<<(i<258 ? "moderate" : i<262 ? "stress" : "adversarial")
             <<" backend="<<lich::ExecutionSpace::name()
             <<" Gamma="<<in.eos.gamma<<" rho0="<<in.primitive.rho
             <<" p0="<<in.primitive.p
             <<" sqrtgamma="<<g.value.sqrt_gamma
             <<" UbarD="<<original.conserved.D
             <<" UbarTau="<<original.conserved.tau
             <<" prod_status="<<original.recovery_status
             <<" prod_iterations="<<original.iterations
             <<" prod_rho="<<original.recovered.rho
             <<" prod_p="<<original.recovered.p;
    for (int k=0;k<3;++k)
      std::cout<<" UbarS"<<k<<'='<<original.conserved.S[k]
               <<" v0"<<k<<'='<<in.primitive.v[k]
               <<" prod_v"<<k<<'='<<original.recovered.v[k];
    for (int j=0;j<3;++j)
      for (int k=0;k<3;++k)
        std::cout<<" g"<<j<<k<<'='<<in.metric.gamma[j][k]
                 <<" inv"<<j<<k<<'='<<g.value.inverse[j][k];
    const ad::Result methods[5]{result(i).dd,result(i).filter,result(i).state,
                                result(i).filter_shadow,result(i).state_shadow};
    const char* names[5]{"dd","filter","state","filter_shadow","state_shadow"};
    for (int m=0;m<5;++m) {
      const auto& r=methods[m];
      const auto& c=r.candidate;
      std::cout<<' '<<names[m]<<"_status="<<static_cast<int>(c.status)
               <<' '<<names[m]<<"_iterations="<<c.iterations
               <<' '<<names[m]<<"_rho="<<c.primitive.rho
               <<' '<<names[m]<<"_p="<<c.primitive.p
               <<' '<<names[m]<<"_low="<<c.pressure_low
               <<' '<<names[m]<<"_high="<<c.pressure_high
               <<' '<<names[m]<<"_residual="<<c.pressure_residual
               <<' '<<names[m]<<"_fp64_signs="<<r.counts.fp64_signs
               <<' '<<names[m]<<"_dd_signs="<<r.counts.dd_signs
               <<' '<<names[m]<<"_shadow_checks="<<r.counts.shadow_checks
               <<' '<<names[m]<<"_false_safe="<<r.counts.false_safe
               <<' '<<names[m]<<"_uncertain="<<r.counts.uncertain
               <<' '<<names[m]<<"_escalated="<<r.counts.escalated
               <<' '<<names[m]<<"_dd_states="<<r.counts.dd_states
               <<' '<<names[m]<<"_final_dd_checks="<<r.counts.final_dd_checks;
      for (int k=0;k<3;++k)
        std::cout<<' '<<names[m]<<"_v"<<k<<'='<<c.primitive.v[k];
    }
    std::cout<<'\n';
  }
}

struct CandidateSet {
  lich::diagnostic::Candidate balance, fma, compensated, dd_qc, dd_dw2;
};

void candidate_study(const std::vector<Input>& inputs,
                     const std::vector<Output>& outputs) {
  using namespace lich::diagnostic;
  Kokkos::View<Input*, lich::MemorySpace> device_in("candidate_inputs",inputs.size());
  Kokkos::View<gh::Densitized*, lich::MemorySpace> device_u(
      "candidate_conserved",inputs.size());
  Kokkos::View<CandidateSet*, lich::MemorySpace> device_results(
      "candidate_results",inputs.size());
  auto host_in = Kokkos::create_mirror_view(device_in);
  auto host_u = Kokkos::create_mirror_view(device_u);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    host_in(i) = inputs[i];
    host_u(i) = outputs[i].conserved;
  }
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::deep_copy(device_u,host_u);
  Kokkos::parallel_for("grhd_candidate_study",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,static_cast<int>(inputs.size())),
      KOKKOS_LAMBDA(const int i) {
    const auto g = gh::prepare(device_in(i).metric);
    CandidateSet row{};
    if (g.status == gh::Status::ok) {
      row.balance = recover_candidate(device_u(i),g.value,device_in(i).eos,
                                       Method::balance);
      row.fma = recover_candidate(device_u(i),g.value,device_in(i).eos,
                                   Method::explicit_fma);
      row.compensated = recover_candidate(device_u(i),g.value,device_in(i).eos,
                                           Method::compensated);
      row.dd_qc = recover_candidate(device_u(i),g.value,device_in(i).eos,
                                     Method::dd_qc);
      row.dd_dw2 = recover_candidate(device_u(i),g.value,device_in(i).eos,
                                      Method::dd_dw2);
    }
    device_results(i) = row;
  });
  const auto results = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_results);
  std::cout << std::setprecision(17);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto g = gh::prepare(inputs[i].metric);
    require(g.status == gh::Status::ok,"candidate metric");
    const auto& in = inputs[i];
    const auto& out = outputs[i];
    std::cout << "candidate_case id=" << i << " kind="
              << (i < 258 ? "moderate" : "stress")
              << " backend=" << lich::ExecutionSpace::name()
              << " Gamma=" << in.eos.gamma
              << " rho0=" << in.primitive.rho
              << " p0=" << in.primitive.p
              << " sqrtgamma=" << g.value.sqrt_gamma
              << " UbarD=" << out.conserved.D
              << " UbarTau=" << out.conserved.tau
              << " prod_status=" << out.recovery_status
              << " prod_iterations=" << out.iterations
              << " prod_rho=" << out.recovered.rho
              << " prod_p=" << out.recovered.p;
    for (int k = 0; k < 3; ++k)
      std::cout << " UbarS" << k << '=' << out.conserved.S[k]
                << " v0" << k << '=' << in.primitive.v[k]
                << " prod_v" << k << '=' << out.recovered.v[k];
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        std::cout << " g" << j << k << '=' << in.metric.gamma[j][k]
                  << " inv" << j << k << '=' << g.value.inverse[j][k];
    for (int method = 0; method < 5; ++method) {
      const char* name = method == 0 ? "balance" :
                         method == 1 ? "fma" :
                         method == 2 ? "compensated" :
                         method == 3 ? "dd_qc" : "dd_dw2";
      const auto& c = method == 0 ? results(i).balance :
                      method == 1 ? results(i).fma :
                      method == 2 ? results(i).compensated :
                      method == 3 ? results(i).dd_qc : results(i).dd_dw2;
      std::cout << ' ' << name
                << "_status=" << static_cast<int>(c.status)
                << ' ' << name
                << "_iterations=" << c.iterations
                << ' ' << name
                << "_rho=" << c.primitive.rho
                << ' ' << name
                << "_p=" << c.primitive.p
                << ' ' << name
                << "_low=" << c.pressure_low
                << ' ' << name
                << "_high=" << c.pressure_high
                << ' ' << name
                << "_residual=" << c.pressure_residual;
      for (int k = 0; k < 3; ++k)
        std::cout << ' ' << name
                  << "_v" << k << '=' << c.primitive.v[k];
    }
    std::cout << '\n';
  }
}

struct BenchInput {
  gh::Densitized conserved;
  gh::Geometry geometry;
  sh::GammaLaw eos;
};

struct AdaptiveProbeOutput {
  Real fp64,estimated_error,dd;
  int estimate_usable;
};

void adaptive_probe(const std::vector<Input>& inputs,
                    const std::vector<Output>& outputs,
                    const char* reference_path) {
  std::ifstream reference(reference_path);
  require(bool(reference),"open adaptive reference roots");
  constexpr int neighbors=5;
  const int total=static_cast<int>(inputs.size())*neighbors;
  Kokkos::View<BenchInput*,lich::MemorySpace> device_in("adaptive_probe_in",total);
  Kokkos::View<Real*,lich::MemorySpace> device_p("adaptive_probe_p",total);
  Kokkos::View<AdaptiveProbeOutput*,lich::MemorySpace> device_out(
      "adaptive_probe_out",total);
  auto host_in=Kokkos::create_mirror_view(device_in);
  auto host_p=Kokkos::create_mirror_view(device_p);
  for (int fixture=0;fixture<static_cast<int>(inputs.size());++fixture) {
    int identifier=-1;
    Real root=0.0;
    require(bool(reference>>identifier>>root) && identifier==fixture &&
            root>0.0 && std::isfinite(root),"ordered adaptive roots");
    Real pressures[neighbors]{root,root,root,root,root};
    pressures[1]=std::nextafter(root,0.0);
    pressures[2]=std::nextafter(pressures[1],0.0);
    pressures[3]=std::nextafter(root,std::numeric_limits<Real>::infinity());
    pressures[4]=std::nextafter(pressures[3],
                              std::numeric_limits<Real>::infinity());
    const auto g=gh::prepare(inputs[fixture].metric);
    require(g.status==gh::Status::ok,"adaptive probe metric");
    for (int neighbor=0;neighbor<neighbors;++neighbor) {
      const int index=fixture*neighbors+neighbor;
      host_in(index)={outputs[fixture].conserved,g.value,inputs[fixture].eos};
      host_p(index)=pressures[neighbor];
    }
  }
  int extra=-1;
  require(!(reference>>extra),"adaptive root file length");
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::deep_copy(device_p,host_p);
  Kokkos::parallel_for("grhd_adaptive_probe",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,total),
      KOKKOS_LAMBDA(const int i) {
    const auto in=device_in(i);
    const auto u=lich::diagnostic::adaptive::prepare(in.conserved,
                                                     in.geometry,in.eos);
    const auto estimate=lich::diagnostic::adaptive::estimate(device_p(i),u);
    const auto extended=lich::diagnostic::dd::prepare(in.conserved,
                                                     in.geometry,in.eos,true);
    const auto value=lich::diagnostic::dd::pressure_balance(
        device_p(i),extended,true);
    device_out(i)={estimate.residual,estimate.error,value.hi+value.lo,
                   estimate.usable ? 1 : 0};
  });
  const auto result=Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_out);
  std::cout<<std::setprecision(17);
  for (int fixture=0;fixture<static_cast<int>(inputs.size());++fixture)
    for (int neighbor=0;neighbor<neighbors;++neighbor) {
      const int i=fixture*neighbors+neighbor;
      std::cout<<"adaptive_probe id="<<fixture
               <<" backend="<<lich::ExecutionSpace::name()
               <<" neighbor="<<neighbor<<" p="<<host_p(i)
               <<" fp64="<<result(i).fp64
               <<" estimate="<<result(i).estimated_error
               <<" usable="<<result(i).estimate_usable
               <<" dd="<<result(i).dd<<'\n';
    }
}

// Diagnostic only: hold pressure at the independently computed stored-state
// root rounded to binary64, then run the existing FP64 postprocessing on the
// configured Kokkos execution space. This is not a recovery fallback.
void adaptive_fixed(const std::vector<Input>& inputs,
                    const std::vector<Output>& outputs,
                    const char* reference_path) {
  std::ifstream reference(reference_path);
  require(bool(reference),"open adaptive fixed roots");
  Kokkos::View<BenchInput*,lich::MemorySpace> device_in("adaptive_fixed_in",inputs.size());
  Kokkos::View<Real*,lich::MemorySpace> device_p("adaptive_fixed_p",inputs.size());
  Kokkos::View<gh::Primitive*,lich::MemorySpace> device_out("adaptive_fixed_out",inputs.size());
  Kokkos::View<int*,lich::MemorySpace> device_status("adaptive_fixed_status",inputs.size());
  auto host_in=Kokkos::create_mirror_view(device_in);
  auto host_p=Kokkos::create_mirror_view(device_p);
  for (std::size_t i=0;i<inputs.size();++i) {
    int identifier=-1;
    Real root=0.0;
    require(bool(reference>>identifier>>root) && identifier==static_cast<int>(i)
            && root>0.0 && std::isfinite(root),"ordered adaptive fixed roots");
    const auto g=gh::prepare(inputs[i].metric);
    require(g.status==gh::Status::ok,"adaptive fixed geometry");
    host_in(i)={outputs[i].conserved,g.value,inputs[i].eos};
    host_p(i)=root;
  }
  int extra=-1;
  require(!(reference>>extra),"adaptive fixed root file length");
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::deep_copy(device_p,host_p);
  Kokkos::parallel_for("grhd_adaptive_fixed",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,static_cast<int>(inputs.size())),
      KOKKOS_LAMBDA(const int i) {
    const auto in=device_in(i);
    const auto& g=in.geometry;
    const auto u=in.conserved;
    const Real D=u.D/g.sqrt_gamma;
    const Real tau=u.tau/g.sqrt_gamma;
    Real S[3]{},raised[3]{};
    for (int j=0;j<3;++j) S[j]=u.S[j]/g.sqrt_gamma;
    for (int j=0;j<3;++j)
      for (int k=0;k<3;++k) raised[j]+=g.inverse[j][k]*S[k];
    const Real q=(D+tau)+device_p(i);
    gh::Primitive result{};
    result.p=device_p(i);
    for (int j=0;j<3;++j) result.v[j]=raised[j]/q;
    const Real v2=gh::velocity_squared(result,g);
    result.rho=D*Kokkos::sqrt(1.0-v2);
    device_out(i)=result;
    device_status(i)=static_cast<int>(gh::validate(result,g,in.eos));
  });
  const auto result=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},device_out);
  const auto status=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},device_status);
  std::cout<<std::setprecision(17);
  for (std::size_t i=0;i<inputs.size();++i)
    std::cout<<"adaptive_fixed id="<<i<<" backend="<<lich::ExecutionSpace::name()
             <<" status="<<status(i)<<" rho="<<result(i).rho
             <<" p="<<result(i).p<<" v0="<<result(i).v[0]
             <<" v1="<<result(i).v[1]<<" v2="<<result(i).v[2]<<'\n';
}

// Diagnostic cross-backend replay from exact hexadecimal binary64 inputs.
// Only the prepared geometry components used by local recovery are supplied;
// no metric preparation or conserved construction occurs on the replay backend.
struct CrossInput {
  gh::Densitized u;
  gh::Geometry g;
  sh::GammaLaw eos;
};

struct CrossOutput {
  gh::Recovery production;
  lich::diagnostic::adaptive::Result dd,filter;
};

Real cross_number(std::istream& stream) {
  std::string token;
  require(bool(stream>>token),"cross input number");
  char* end=nullptr;
  const double value=std::strtod(token.c_str(),&end);
  require(end!=token.c_str() && *end=='\0' && std::isfinite(value),
          "finite hexadecimal cross input number");
  return value;
}

void adaptive_cross(const char* input_path,const char* source_label) {
  std::ifstream stream(input_path);
  require(bool(stream),"open cross input");
  constexpr int count=358;
  Kokkos::View<CrossInput*,lich::MemorySpace> device_in("adaptive_cross_in",count);
  Kokkos::View<CrossOutput*,lich::MemorySpace> device_out("adaptive_cross_out",count);
  auto host_in=Kokkos::create_mirror_view(device_in);
  for (int i=0;i<count;++i) {
    int id=-1;
    require(bool(stream>>id) && id==i,"ordered cross input id");
    CrossInput in{};
    in.eos.gamma=cross_number(stream);
    in.g.sqrt_gamma=cross_number(stream);
    in.g.determinant=in.g.sqrt_gamma*in.g.sqrt_gamma;
    in.u.D=cross_number(stream);
    for (int j=0;j<3;++j) in.u.S[j]=cross_number(stream);
    in.u.tau=cross_number(stream);
    in.g.metric.alpha=1.0;
    for (int j=0;j<3;++j)
      for (int k=0;k<3;++k) in.g.metric.gamma[j][k]=cross_number(stream);
    for (int j=0;j<3;++j)
      for (int k=0;k<3;++k) in.g.inverse[j][k]=cross_number(stream);
    host_in(i)=in;
  }
  std::string extra;
  require(!(stream>>extra),"cross input length");
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::parallel_for("grhd_adaptive_cross",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,count),
      KOKKOS_LAMBDA(const int i) {
    const auto in=device_in(i);
    CrossOutput out{};
    out.production=gh::recover(in.u,in.g,in.eos);
    out.dd=lich::diagnostic::adaptive::recover(
        in.u,in.g,in.eos,
        lich::diagnostic::adaptive::Strategy::unconditional_dd,false);
    out.filter=lich::diagnostic::adaptive::recover(
        in.u,in.g,in.eos,
        lich::diagnostic::adaptive::Strategy::per_residual,false);
    device_out(i)=out;
  });
  const auto result=Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_out);
  std::cout<<std::setprecision(17);
  for (int i=0;i<count;++i) {
    const auto& x=result(i);
    std::cout<<"cross_case id="<<i<<" source="<<source_label
             <<" backend="<<lich::ExecutionSpace::name();
    const gh::Primitive p[3]{x.production.value,x.dd.candidate.primitive,
                             x.filter.candidate.primitive};
    const int status[3]{static_cast<int>(x.production.status),
                        static_cast<int>(x.dd.candidate.status),
                        static_cast<int>(x.filter.candidate.status)};
    const char* names[3]{"prod","dd","filter"};
    for (int m=0;m<3;++m)
      std::cout<<' '<<names[m]<<"_status="<<status[m]
               <<' '<<names[m]<<"_rho="<<p[m].rho
               <<' '<<names[m]<<"_p="<<p[m].p
               <<' '<<names[m]<<"_v0="<<p[m].v[0]
               <<' '<<names[m]<<"_v1="<<p[m].v[1]
               <<' '<<names[m]<<"_v2="<<p[m].v[2];
    std::cout<<'\n';
  }
}

struct BenchOutput {
  int status, iterations;
  Real pressure;
};

void candidate_bench(const std::vector<Input>& inputs,
                     const std::vector<Output>& outputs) {
  constexpr int trials = 3, repeats = 4, batch = 2048;
  std::cout << std::setprecision(17);
  std::cout << "candidate_storage backend=" << lich::ExecutionSpace::name()
            << " balance_input_bytes=" << sizeof(lich::diagnostic::BalanceInput)
            << " highlow_bytes=" << sizeof(lich::diagnostic::HighLow)
            << " dd_input_bytes=" << sizeof(lich::diagnostic::dd::Input)
            << " diagnostic_output_bytes=" << sizeof(CandidateSet)
            << " persistent_production_bytes_added=0\n";
  for (int group = 0; group < 2; ++group) {
    const int first = group == 0 ? 0 : 258;
    const int count = group == 0 ? 258 : 4;
    Kokkos::View<BenchInput*, lich::MemorySpace> device_in("bench_in",batch);
    Kokkos::View<BenchOutput*, lich::MemorySpace> device_out("bench_out",batch);
    auto host_in = Kokkos::create_mirror_view(device_in);
    for (int i = 0; i < batch; ++i) {
      const int fixture = first + i%count;
      const auto g = gh::prepare(inputs[fixture].metric);
      require(g.status == gh::Status::ok,"benchmark metric");
      host_in(i) = {outputs[fixture].conserved,g.value,inputs[fixture].eos};
    }
    Kokkos::deep_copy(device_in,host_in);
    for (int method = 0; method < 6; ++method) {
      auto run = [&]() {
        Kokkos::parallel_for("grhd_candidate_bench",
            Kokkos::RangePolicy<lich::ExecutionSpace>(0,batch),
            KOKKOS_LAMBDA(const int i) {
          const auto in = device_in(i);
          BenchOutput out{};
          if (method == 0) {
            const auto recovered = gh::recover(in.conserved,in.geometry,in.eos);
            out = {static_cast<int>(recovered.status),recovered.iterations,
                   recovered.value.p};
          } else {
            const auto recovered = lich::diagnostic::recover_candidate(
                in.conserved,in.geometry,in.eos,
                method == 1 ? lich::diagnostic::Method::balance :
                method == 2 ? lich::diagnostic::Method::explicit_fma :
                method == 3 ? lich::diagnostic::Method::compensated :
                method == 4 ? lich::diagnostic::Method::dd_qc :
                              lich::diagnostic::Method::dd_dw2);
            out = {static_cast<int>(recovered.status),recovered.iterations,
                   recovered.primitive.p};
          }
          device_out(i) = out;
        });
        Kokkos::fence();
      };
      run();  // untimed warm-up on the same batch
      for (int trial = 0; trial < trials; ++trial) {
        const auto start = std::chrono::steady_clock::now();
        for (int repetition = 0; repetition < repeats; ++repetition) run();
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now()-start).count();
        const auto host_out = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{},device_out);
        long long sum_iterations = 0;
        int max_iterations = 0, failures = 0;
        double pressure_sum = 0.0;
        for (int i = 0; i < batch; ++i) {
          sum_iterations += host_out(i).iterations;
          max_iterations = std::max(max_iterations,host_out(i).iterations);
          failures += host_out(i).status != 0;
          pressure_sum += host_out(i).pressure;
        }
        std::cout << "candidate_bench backend=" << lich::ExecutionSpace::name()
                  << " group=" << (group == 0 ? "moderate" : "stress")
                  << " method=" << (method == 0 ? "production" :
                                     method == 1 ? "balance" :
                                     method == 2 ? "fma" :
                                     method == 3 ? "compensated" :
                                     method == 4 ? "dd_qc" : "dd_dw2")
                  << " trial=" << trial << " batch=" << batch
                  << " repeats=" << repeats << " seconds=" << seconds
                  << " throughput_per_s=" << (batch*repeats/seconds)
                  << " mean_iterations=" << double(sum_iterations)/batch
                  << " max_iterations=" << max_iterations
                  << " failures=" << failures
                  << " pressure_checksum=" << pressure_sum << '\n';
      }
    }
  }
}

struct AdaptiveBenchOutput {
  int status,iterations;
  Real pressure;
  lich::diagnostic::adaptive::Counts counts;
};

void adaptive_bench(const std::vector<Input>& inputs,
                    const std::vector<Output>& outputs) {
  namespace ad=lich::diagnostic::adaptive;
  constexpr int batch=2048,repeats=4,trials=3;
  const int fractions[5]{0,1,10,50,100};
  std::cout<<std::setprecision(17)
           <<"adaptive_bench_metadata batch="<<batch<<" repeats="<<repeats
           <<" trials="<<trials<<" difficult_set=4_stress_plus_96_adversarial"
           <<" timing=kernel_launch_and_fence_only\n";
  for (const int fraction:fractions) {
    int difficult_count=0;
    Kokkos::View<BenchInput*,lich::MemorySpace> device_in("adaptive_bench_in",batch);
    Kokkos::View<AdaptiveBenchOutput*,lich::MemorySpace> device_out(
        "adaptive_bench_out",batch);
    auto host_in=Kokkos::create_mirror_view(device_in);
    for (int i=0;i<batch;++i) {
      const bool difficult=(i%100)<fraction;
      difficult_count+=difficult ? 1 : 0;
      const int fixture=difficult ?
          (i%2==0 ? 258+(i/2)%4 : 262+(i/2)%96) : i%258;
      const auto g=gh::prepare(inputs[fixture].metric);
      require(g.status==gh::Status::ok && outputs[fixture].state_status==0,
              "adaptive benchmark fixture");
      host_in(i)={outputs[fixture].conserved,g.value,inputs[fixture].eos};
    }
    Kokkos::deep_copy(device_in,host_in);
    for (int method=0;method<4;++method) {
      const auto run=[&]() {
        Kokkos::parallel_for("grhd_adaptive_bench",
            Kokkos::RangePolicy<lich::ExecutionSpace>(0,batch),
            KOKKOS_LAMBDA(const int i) {
          const auto in=device_in(i);
          AdaptiveBenchOutput out{};
          if (method==0) {
            const auto r=gh::recover(in.conserved,in.geometry,in.eos);
            out.status=static_cast<int>(r.status);
            out.iterations=r.iterations;
            out.pressure=r.value.p;
          } else {
            const ad::Strategy strategy=method==1 ? ad::Strategy::unconditional_dd :
                method==2 ? ad::Strategy::per_residual : ad::Strategy::per_state;
            const auto r=ad::recover(in.conserved,in.geometry,in.eos,
                                     strategy,false);
            out.status=static_cast<int>(r.candidate.status);
            out.iterations=r.candidate.iterations;
            out.pressure=r.candidate.primitive.p;
            out.counts=r.counts;
          }
          device_out(i)=out;
        });
        Kokkos::fence();
      };
      run();
      for (int trial=0;trial<trials;++trial) {
        const auto start=std::chrono::steady_clock::now();
        for (int repeat=0;repeat<repeats;++repeat) run();
        const double seconds=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-start).count();
        const auto host_out=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{},device_out);
        long long iterations=0,fp64=0,dd=0,escalated=0,dd_states=0;
        long long uncertain=0,final_dd=0;
        int max_iterations=0,failures=0;
        double checksum=0.0;
        for (int i=0;i<batch;++i) {
          const auto& r=host_out(i);
          iterations+=r.iterations;
          max_iterations=std::max(max_iterations,r.iterations);
          fp64+=r.counts.fp64_signs;
          dd+=r.counts.dd_signs;
          escalated+=r.counts.escalated;
          dd_states+=r.counts.dd_states;
          uncertain+=r.counts.uncertain;
          final_dd+=r.counts.final_dd_checks;
          failures+=r.status!=0;
          checksum+=r.pressure;
        }
        std::cout<<"adaptive_bench backend="<<lich::ExecutionSpace::name()
                 <<" difficult_percent="<<fraction
                 <<" difficult_count="<<difficult_count
                 <<" method="<<(method==0 ? "production" :
                                   method==1 ? "dd" :
                                   method==2 ? "filter" : "state")
                 <<" trial="<<trial<<" batch="<<batch
                 <<" repeats="<<repeats<<" seconds="<<seconds
                 <<" throughput_per_s="<<(batch*repeats/seconds)
                 <<" mean_iterations="<<double(iterations)/batch
                 <<" max_iterations="<<max_iterations
                 <<" fp64_signs="<<fp64<<" dd_signs="<<dd
                 <<" escalated_states="<<escalated
                 <<" dd_states="<<dd_states
                 <<" final_dd_checks="<<final_dd
                 <<" uncertain="<<uncertain
                 <<" failures="<<failures
                 <<" pressure_checksum="<<checksum<<'\n';
      }
    }
  }
}

struct ProbeOutput {
  Real balance, fma, compensated, dd_qc, dd_dw2;
  Real D, tau, s2, s2_fma, q, v2, W;
  Real kinetic, thermal, kinetic_fma, thermal_fma;
  Real witness_fused, witness_separate;
  Real witness_sum_high, witness_sum_low;
  Real witness_product_high, witness_product_low;
  lich::diagnostic::dd::Trace qc_trace, dw2_trace;
};

void candidate_probe(const std::vector<Input>& inputs,
                     const std::vector<Output>& outputs,
                     const char* reference_path) {
  std::ifstream reference(reference_path);
  require(bool(reference),"open candidate reference roots");
  constexpr int neighbors = 5;
  const int total = static_cast<int>(inputs.size())*neighbors;
  Kokkos::View<BenchInput*, lich::MemorySpace> device_in("probe_in",total);
  Kokkos::View<Real*, lich::MemorySpace> device_p("probe_p",total);
  Kokkos::View<ProbeOutput*, lich::MemorySpace> device_out("probe_out",total);
  auto host_in = Kokkos::create_mirror_view(device_in);
  auto host_p = Kokkos::create_mirror_view(device_p);
  for (int fixture = 0; fixture < static_cast<int>(inputs.size()); ++fixture) {
    int identifier = -1;
    Real root = 0.0;
    require(bool(reference >> identifier >> root) && identifier == fixture &&
            root > 0.0 && std::isfinite(root),"ordered candidate reference roots");
    Real pressures[neighbors]{root,root,root,root,root};
    pressures[1] = std::nextafter(root,0.0);
    pressures[2] = std::nextafter(pressures[1],0.0);
    pressures[3] = std::nextafter(root,std::numeric_limits<Real>::infinity());
    pressures[4] = std::nextafter(pressures[3],
                                   std::numeric_limits<Real>::infinity());
    const auto g = gh::prepare(inputs[fixture].metric);
    require(g.status == gh::Status::ok,"probe geometry");
    for (int neighbor = 0; neighbor < neighbors; ++neighbor) {
      const int index = fixture*neighbors+neighbor;
      host_in(index) = {outputs[fixture].conserved,g.value,inputs[fixture].eos};
      host_p(index) = pressures[neighbor];
    }
  }
  int extra = -1;
  require(!(reference >> extra),"candidate reference root count");
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::deep_copy(device_p,host_p);
  Kokkos::parallel_for("grhd_candidate_probe",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,total),
      KOKKOS_LAMBDA(const int i) {
    const auto in = device_in(i);
    const Real D = in.conserved.D/in.geometry.sqrt_gamma;
    const Real tau = in.conserved.tau/in.geometry.sqrt_gamma;
    Real S[3]{}, raised[3]{}, raised_fma[3]{};
    for (int j = 0; j < 3; ++j) S[j] = in.conserved.S[j]/in.geometry.sqrt_gamma;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
      {
        raised[j] += in.geometry.inverse[j][k]*S[k];
        raised_fma[j] = Kokkos::fma(in.geometry.inverse[j][k],S[k],raised_fma[j]);
      }
    Real s2 = 0.0, s2_fma = 0.0;
    for (int j = 0; j < 3; ++j) {
      s2 += S[j]*raised[j];
      s2_fma = Kokkos::fma(S[j],raised_fma[j],s2_fma);
    }
    const Real p = device_p(i);
    const Real q = D+tau+p;
    const Real v2 = s2/(q*q);
    const Real W = 1.0/Kokkos::sqrt(1.0-v2);
    const Real v2_fma = s2_fma/(q*q);
    const Real W_fma = 1.0/Kokkos::sqrt(1.0-v2_fma);
    const Real kinetic = D*(W*W*v2/(W+1.0));
    const Real thermal = p*((in.eos.gamma/(in.eos.gamma-1.0))*W*W-1.0);
    const Real kinetic_fma = D*(Kokkos::fma(W_fma*W_fma,v2_fma,0.0)/
                                (W_fma+1.0));
    const Real thermal_fma = p*Kokkos::fma(
        in.eos.gamma/(in.eos.gamma-1.0),W_fma*W_fma,-1.0);
    const Real witness_a = 1.0 + 0x1p-27;
    const Real witness_b = 1.0 - 0x1p-27;
    volatile Real rounded_product = witness_a*witness_b;
    const auto witness_sum = lich::diagnostic::two_sum(1.0,0x1p-53);
    const auto witness_product = lich::diagnostic::two_product(
        witness_a,witness_b);
    const lich::diagnostic::BalanceInput u{D,tau,s2,in.eos.gamma};
    const lich::diagnostic::BalanceInput u_fma{D,tau,s2_fma,in.eos.gamma};
    const auto u_compensated = lich::diagnostic::compensated_input(
        in.conserved,in.geometry,in.eos);
    auto u_dd_qc = u;
    auto u_dd_dw2 = u;
    u_dd_qc.extended = lich::diagnostic::dd::prepare(
        in.conserved,in.geometry,in.eos,false);
    u_dd_dw2.extended = lich::diagnostic::dd::prepare(
        in.conserved,in.geometry,in.eos,true);
    device_out(i) = {
        lich::diagnostic::pressure_balance(p,u,lich::diagnostic::Method::balance),
        lich::diagnostic::pressure_balance(p,u_fma,lich::diagnostic::Method::explicit_fma),
        lich::diagnostic::pressure_balance(p,u_compensated,
                                            lich::diagnostic::Method::compensated),
        lich::diagnostic::pressure_balance(p,u_dd_qc,
                                            lich::diagnostic::Method::dd_qc),
        lich::diagnostic::pressure_balance(p,u_dd_dw2,
                                            lich::diagnostic::Method::dd_dw2),
        D,tau,s2,s2_fma,q,v2,W,
        kinetic,thermal,kinetic_fma,thermal_fma,
        Kokkos::fma(witness_a,witness_b,-1.0),rounded_product-1.0,
        witness_sum.high,witness_sum.low,
        witness_product.high,witness_product.low,
        lich::diagnostic::dd::trace(p,u_dd_qc.extended,false),
        lich::diagnostic::dd::trace(p,u_dd_dw2.extended,true)};
  });
  const auto result = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_out);
  std::cout << std::setprecision(17);
  for (int fixture = 0; fixture < static_cast<int>(inputs.size()); ++fixture)
    for (int neighbor = 0; neighbor < neighbors; ++neighbor) {
      const int index = fixture*neighbors+neighbor;
      const auto& r = result(index);
      if (index == 0)
        std::cout << "candidate_fma_witness backend="
                  << lich::ExecutionSpace::name()
                  << " fused=" << r.witness_fused
                  << " separate=" << r.witness_separate
                  << " sum_high=" << r.witness_sum_high
                  << " sum_low=" << r.witness_sum_low
                  << " product_high=" << r.witness_product_high
                  << " product_low=" << r.witness_product_low << '\n';
      std::cout << "candidate_probe id=" << fixture
                << " backend=" << lich::ExecutionSpace::name()
                << " neighbor=" << neighbor
                << " p=" << host_p(index)
                << " balance=" << r.balance << " fma=" << r.fma
                << " compensated=" << r.compensated
                << " dd_qc=" << r.dd_qc << " dd_dw2=" << r.dd_dw2
                << " D=" << r.D << " tau=" << r.tau
                << " s2=" << r.s2 << " s2_fma=" << r.s2_fma
                << " q=" << r.q
                << " v2=" << r.v2 << " W=" << r.W
                << " kinetic=" << r.kinetic
                << " thermal=" << r.thermal
                << " kinetic_fma=" << r.kinetic_fma
                << " thermal_fma=" << r.thermal_fma << '\n';
      if (fixture == 260) {
        const lich::diagnostic::dd::Trace traces[2]{r.qc_trace,r.dw2_trace};
        for (int method=0;method<2;++method) {
          const auto& t=traces[method];
          const char* names[9]{"D","tau","s2","q","v2","W",
                               "kinetic","thermal","residual"};
          const lich::diagnostic::dd::Word values[9]{
              t.D,t.tau,t.s2,t.q,t.v2,t.W,t.kinetic,t.thermal,t.residual};
          std::cout << "candidate_dd_trace id=260 backend="
                    << lich::ExecutionSpace::name()
                    << " neighbor=" << neighbor
                    << " method=" << (method==0 ? "dd_qc" : "dd_dw2");
          for (int k=0;k<9;++k)
            std::cout << ' ' << names[k] << "hi=" << values[k].hi
                      << ' ' << names[k] << "lo=" << values[k].lo;
          std::cout << '\n';
        }
      }
    }
}

struct DiagnosticInput {
  gh::MetricPoint metric;
  gh::Densitized conserved;
  sh::GammaLaw eos;
};

void stress_diagnostics(const std::vector<Input>& inputs,
                        const std::vector<Output>& outputs) {
  constexpr int first = 258, count = 4;
  Kokkos::View<DiagnosticInput*, lich::MemorySpace> device_in(
      "grhd_diagnostic_inputs", count);
  Kokkos::View<BracketTrace*, lich::MemorySpace> device_trace(
      "grhd_diagnostic_brackets", count);
  auto host_in = Kokkos::create_mirror_view(device_in);
  for (int i = 0; i < count; ++i)
    host_in(i) = DiagnosticInput{inputs[first+i].metric,
                                  outputs[first+i].conserved,
                                  inputs[first+i].eos};
  Kokkos::deep_copy(device_in,host_in);
  Kokkos::parallel_for("grhd_bracket_trace",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0,count),
      KOKKOS_LAMBDA(const int i) {
        const auto in = device_in(i);
        const auto geometry = gh::prepare(in.metric);
        device_trace(i) = geometry.status == gh::Status::ok
            ? trace_bracket(in.conserved,geometry.value,in.eos)
            : BracketTrace{0.0,0.0,0.0,0.0,0,4};
      });
  const auto traces = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},device_trace);
  std::cout << std::setprecision(17);
  for (int i = 0; i < count; ++i) {
    const int id = first+i;
    const auto& in = inputs[id];
    const auto& out = outputs[id];
    const auto g = gh::prepare(in.metric);
    require(g.status == gh::Status::ok, "stress diagnostic geometry");
    const auto& trace = traces(i);
    const auto reencoded = gh::to_conserved(out.recovered,g.value,in.eos);
    require(reencoded.status == gh::Status::ok,
            "stress diagnostic re-encoding");
    double reencode_error = std::max(
        scaled(reencoded.value.D,out.conserved.D),
        scaled(reencoded.value.tau,out.conserved.tau));
    double primitive_error = std::max(
        scaled(in.primitive.rho,out.recovered.rho),
        scaled(in.primitive.p,out.recovered.p));
    for (int j = 0; j < 3; ++j) {
      reencode_error = std::max(reencode_error,
          scaled(reencoded.value.S[j],out.conserved.S[j]));
      primitive_error = std::max(primitive_error,
          scaled(in.primitive.v[j],out.recovered.v[j]));
    }
    const Real W_in = 1.0/std::sqrt(1.0-gh::velocity_squared(
        in.primitive,g.value));
    const Real W_out = 1.0/std::sqrt(1.0-gh::velocity_squared(
        out.recovered,g.value));
    const Real h_in = 1.0 + in.eos.gamma*in.primitive.p/
        ((in.eos.gamma-1.0)*in.primitive.rho);
    const Real h_out = 1.0 + in.eos.gamma*out.recovered.p/
        ((in.eos.gamma-1.0)*out.recovered.rho);
    const Real D = out.conserved.D/g.value.sqrt_gamma;
    const Real tau = out.conserved.tau/g.value.sqrt_gamma;
    const Real E = (out.conserved.D+out.conserved.tau)/g.value.sqrt_gamma;
    const Real epsilon_naive = (E+out.recovered.p)/(D*W_out) - 1.0 -
                               out.recovered.p/out.recovered.rho;
    const Real p_eos_naive = (in.eos.gamma-1.0)*out.recovered.rho*
                             epsilon_naive;
    const Real v2 = gh::velocity_squared(out.recovered,g.value);
    const Real W2minus1 = W_out*W_out*v2;
    const Real Wminus1 = W2minus1/(W_out+1.0);
    const Real epsilon_stable =
        (tau-D*Wminus1-out.recovered.p*W2minus1)/(D*W_out);
    const Real p_eos_stable = (in.eos.gamma-1.0)*out.recovered.rho*
                              epsilon_stable;
    const Real eos_naive_relative = Kokkos::fabs(
        out.recovered.p-p_eos_naive)/
        std::max({out.recovered.p,p_eos_naive,1e-300});
    const Real eos_stable_relative = Kokkos::fabs(
        out.recovered.p-p_eos_stable)/
        std::max({out.recovered.p,p_eos_stable,1e-300});
    std::cout << "stress_case id=" << id
              << " backend=" << lich::ExecutionSpace::name()
              << " Gamma=" << in.eos.gamma
              << " rho0=" << in.primitive.rho
              << " p0=" << in.primitive.p
              << " rho1=" << out.recovered.rho
              << " p1=" << out.recovered.p
              << " alpha=" << in.metric.alpha
              << " sqrtgamma=" << g.value.sqrt_gamma
              << " W0=" << W_in << " W1=" << W_out
              << " h0=" << h_in << " h1=" << h_out;
    for (int j = 0; j < 3; ++j)
      std::cout << " v0" << j << '=' << in.primitive.v[j]
                << " v1" << j << '=' << out.recovered.v[j]
                << " beta" << j << '=' << in.metric.beta[j]
                << " UbarS" << j << '=' << out.conserved.S[j]
                << " US" << j << '=' << out.conserved.S[j]/g.value.sqrt_gamma;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        std::cout << " g" << j << k << '=' << in.metric.gamma[j][k]
                  << " inv" << j << k << '=' << g.value.inverse[j][k];
    std::cout << " UbarD=" << out.conserved.D
              << " UbarTau=" << out.conserved.tau
              << " UD=" << out.conserved.D/g.value.sqrt_gamma
              << " UTau=" << out.conserved.tau/g.value.sqrt_gamma
              << " primitive_scaled=" << primitive_error
              << " reencoded_scaled=" << reencode_error
              << " eos_naive_relative=" << eos_naive_relative
              << " eos_stable_relative=" << eos_stable_relative
              << " eos_naive_scaled=" << scaled(out.recovered.p,p_eos_naive)
              << " eos_stable_scaled=" << scaled(out.recovered.p,p_eos_stable)
              << " iterations=" << out.iterations
              << " pressure_status=" << out.pressure_status
              << " root_residual=" << out.residual
              << " bracket_low=" << trace.low*trace.scale
              << " bracket_high=" << trace.high*trace.scale
              << " bracket_low_x=" << trace.low
              << " bracket_high_x=" << trace.high
              << " bracket_scale=" << trace.scale
              << " bracket_root=" << trace.root
              << " bracket_iterations=" << trace.iterations
              << " bracket_reason=" << trace.reason
              << " bracket_pressure_delta=" << trace.root-out.recovered.p
              << '\n';
  }
}

void device_invalid_tests() {
  Kokkos::View<int*, lich::MemorySpace> codes("grhd_invalid_codes", 12);
  const double invalid_value = std::numeric_limits<double>::quiet_NaN();
  Kokkos::parallel_for("grhd_invalid", Kokkos::RangePolicy<lich::ExecutionSpace>(0,12),
      KOKKOS_LAMBDA(const int index) {
    gh::MetricPoint m{};
    m.alpha = 1.0;
    for (int i = 0; i < 3; ++i) m.gamma[i][i] = 1.0;
    if (index == 0) m.alpha = 0.0;
    if (index == 1) {
      m.gamma[0][0] = -1.0;
      m.gamma[1][1] = -1.0;  // determinant positive, metric indefinite
    }
    if (index == 2) m.gamma[0][1] = 0.01;
    if (index == 3) m.d_gamma[0][1][1] = invalid_value;
    if (index == 9) m.gamma[2][2] = 0.0;
    if (index == 11) m.d_gamma[0][0][1] = 0.01;
    const auto g = gh::prepare(m);
    if (index <= 3 || index == 9 || index == 11) {
      codes(index) = static_cast<int>(g.status);
    } else if (g.status != gh::Status::ok) {
      codes(index) = -1;
    } else if (index == 4) {
      codes(index) = static_cast<int>(gh::recover(
          {-1.0,{0.0,0.0,0.0},0.0},g.value,{5.0/3.0}).status);
    } else if (index == 5) {
      codes(index) = static_cast<int>(gh::to_conserved(
          {1.0,{1.0,0.0,0.0},1.0},g.value,{5.0/3.0}).status);
    } else if (index == 6) {
      codes(index) = static_cast<int>(gh::to_conserved(
          {1.0,{0.1,0.0,0.0},-1.0},g.value,{5.0/3.0}).status);
    } else if (index == 7) {
      codes(index) = static_cast<int>(gh::to_conserved(
          {1.0,{0.1,0.0,0.0},1.0},g.value,{1.0}).status);
    } else if (index == 8) {
      codes(index) = static_cast<int>(gh::to_conserved(
          {1.0,{0.1,0.0,0.0},invalid_value},g.value,{5.0/3.0}).status);
    } else {
      codes(index) = static_cast<int>(gh::recover(
          {invalid_value,{0.0,0.0,0.0},1.0},g.value,
          {5.0/3.0}).status);
    }
  });
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},codes);
  const gh::Status expected[12]{gh::Status::invalid_metric,
      gh::Status::invalid_metric, gh::Status::invalid_metric,
      gh::Status::nonfinite_metric, gh::Status::invalid_conserved,
      gh::Status::invalid_primitive, gh::Status::invalid_primitive,
      gh::Status::invalid_eos, gh::Status::nonfinite_state,
      gh::Status::invalid_metric, gh::Status::nonfinite_state,
      gh::Status::invalid_metric};
  for (int i = 0; i < 12; ++i)
    require(host(i) == static_cast<int>(expected[i]),
            "device invalid geometry or state status");
}

// Stored conserved states and the primitives returned for them, bit exact, for
// the certified EOS gate (scripts/m7_certified_eos_gate.sh).
void export_recovery(const std::vector<Input>& inputs,
                     const std::vector<Output>& outputs, const char* states_path,
                     const char* tuples_path) {
  std::ofstream states(states_path), tuples(tuples_path);
  require(bool(states) && bool(tuples), "open recovery export");
  states << std::hexfloat;
  tuples << std::hexfloat;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& out = outputs[i];
    const auto g = gh::prepare(inputs[i].metric);
    require(g.status == gh::Status::ok && out.metric_status == 0 &&
            out.state_status == 0 && out.recovery_status == 0,
            "exported fixture status");
    states << i << ' ' << inputs[i].eos.gamma << ' ' << g.value.sqrt_gamma
           << ' ' << out.conserved.D;
    for (double x : out.conserved.S) states << ' ' << x;
    states << ' ' << out.conserved.tau;
    for (const auto& row : inputs[i].metric.gamma)
      for (double x : row) states << ' ' << x;
    for (const auto& row : g.value.inverse)
      for (double x : row) states << ' ' << x;
    states << '\n';
    tuples << i << " returned " << out.recovered.rho;
    for (double x : out.recovered.v) tuples << ' ' << x;
    tuples << ' ' << out.recovered.p << '\n';
  }
  states.flush();
  tuples.flush();
  require(bool(states) && bool(tuples), "write recovery export");
  std::cout << "M7 Stage A export backend=" << lich::ExecutionSpace::name()
            << " fixtures=" << inputs.size() << '\n';
}

void dump(const std::vector<Input>& inputs, const std::vector<Output>& outputs) {
  std::cout << std::setprecision(17);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& out = outputs[i];
    std::cout << "fixture " << i << ' ' << out.metric_status << ' '
              << out.state_status << ' ' << out.recovery_status << ' '
              << out.pressure_status << ' '
              << out.source_status << ' ' << out.stress_status << ' '
              << out.iterations << ' '
              << out.residual << ' ' << out.conserved.D;
    for (double x : out.conserved.S) std::cout << ' ' << x;
    std::cout << ' ' << out.conserved.tau << ' ' << out.recovered.rho;
    for (double x : out.recovered.v) std::cout << ' ' << x;
    std::cout << ' ' << out.recovered.p << ' ' << out.source.D;
    for (double x : out.source.S) std::cout << ' ' << x;
    std::cout << ' ' << out.source.tau;
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu)
        std::cout << ' ' << out.stress.T[mu][nu];
    for (int axis = 0; axis < 3; ++axis) {
      std::cout << ' ' << out.flux_status[axis] << ' '
                << out.speed_status[axis] << ' ' << out.flux[axis].D;
      for (double x : out.flux[axis].S) std::cout << ' ' << x;
      std::cout << ' ' << out.flux[axis].tau << ' '
                << out.speeds[axis].minus << ' '
                << out.speeds[axis].contact << ' '
                << out.speeds[axis].plus;
    }
    std::cout << '\n';
  }
}

double component(const gh::Densitized& u, int c) {
  return c == 0 ? u.D : (c == 4 ? u.tau : u.S[c-1]);
}

void set_component(gh::Densitized& u, int c, double value) {
  if (c == 0) u.D = value;
  else if (c == 4) u.tau = value;
  else u.S[c-1] = value;
}

void print_jacobians() {
  std::cout << std::setprecision(17);
  Input selected[4]{
      {flat(), {1.0, {0.2,-0.1,0.05}, 0.5}, {5.0/3.0}},
      {transformed(), {1.2, {0.1,0.05,-0.03}, 0.4}, {4.0/3.0}},
      {curved(), {1.0, {0.1,-0.1,0.07}, 0.3}, {5.0/3.0}},
      {curved(), {1.3, {-0.15,0.05,0.08}, 0.7}, {2.0}}};
  const int axes[4]{0,0,1,2};
  for (int fixture = 0; fixture < 4; ++fixture) {
    const auto& in = selected[fixture];
    const auto geo = gh::prepare(in.metric);
    require(geo.status == gh::Status::ok, "jacobian metric");
    const auto state = gh::to_conserved(in.primitive, geo.value, in.eos);
    require(state.status == gh::Status::ok, "jacobian state");
    const auto waves = gh::characteristic_speeds(in.primitive,
                                                  geo.value, in.eos,
                                                  axes[fixture]);
    require(waves.status == gh::Status::ok, "jacobian waves");
    for (int refinement = 0; refinement < 2; ++refinement) {
      double matrix[5][5]{};
      for (int column = 0; column < 5; ++column) {
        const double h = 2e-4 *
            std::max(1.0, std::abs(component(state.value, column))) /
            (refinement == 0 ? 1.0 : 2.0);
        for (int offset : {-2,-1,1,2}) {
          auto perturbed = state.value;
          set_component(perturbed, column,
                        component(state.value, column) + offset*h);
          const auto recovered = gh::recover(perturbed, geo.value, in.eos);
          require(recovered.status == gh::Status::ok,
                  "jacobian perturbed recovery");
          const auto flux = gh::coordinate_flux(recovered.value, geo.value,
                                                 in.eos, axes[fixture]);
          require(flux.status == gh::Status::ok, "jacobian perturbed flux");
          const double coefficient = offset == -2 ? 1.0 :
                                     offset == -1 ? -8.0 :
                                     offset == 1 ? 8.0 : -1.0;
          for (int row = 0; row < 5; ++row)
            matrix[row][column] += coefficient*component(flux.value,row)/(12*h);
        }
      }
      std::cout << "jacobian " << fixture << ' ' << refinement << ' '
                << axes[fixture] << ' ' << waves.value.minus << ' '
                << waves.value.contact << ' ' << waves.value.plus;
      for (const auto& row : matrix)
        for (double x : row) std::cout << ' ' << x;
      std::cout << '\n';
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  try {
    const bool want_dump = argc > 1 && std::string(argv[1]) == "--dump";
    const bool want_jacobian = argc > 1 && std::string(argv[1]) == "--jacobian";
    const bool want_stress = argc > 1 &&
        std::string(argv[1]) == "--stress-diagnostics";
    const bool want_candidate_study = argc > 1 &&
        std::string(argv[1]) == "--candidate-study";
    const bool want_candidate_bench = argc > 1 &&
        std::string(argv[1]) == "--candidate-bench";
    const bool want_candidate_probe = argc > 1 &&
        std::string(argv[1]) == "--candidate-probe";
    const bool want_adaptive_study = argc > 1 &&
        std::string(argv[1]) == "--adaptive-study";
    const bool want_adaptive_bench = argc > 1 &&
        std::string(argv[1]) == "--adaptive-bench";
    const bool want_adaptive_probe = argc > 1 &&
        std::string(argv[1]) == "--adaptive-probe";
    const bool want_adaptive_fixed = argc > 1 &&
        std::string(argv[1]) == "--adaptive-fixed";
    const bool want_adaptive_cross = argc > 1 &&
        std::string(argv[1]) == "--adaptive-cross";
    const bool want_adaptive_unit = argc > 1 &&
        std::string(argv[1]) == "--adaptive-unit";
    const bool want_export = argc == 4 &&
        std::string(argv[1]) == "--export-recovery";
    require(argc == 1 || want_export || ((want_dump || want_jacobian || want_stress ||
            want_candidate_study || want_candidate_bench ||
            want_adaptive_study || want_adaptive_bench || want_adaptive_unit) && argc == 2) ||
            ((want_candidate_probe || want_adaptive_probe ||
              want_adaptive_fixed) && argc == 3) ||
            (want_adaptive_cross && argc == 4),
            "usage: lich_grhd_test [--dump|--export-recovery STATES TUPLES|--jacobian|--stress-diagnostics|--candidate-study|--candidate-bench|--candidate-probe ROOTS.txt|--adaptive-unit|--adaptive-study|--adaptive-bench|--adaptive-probe ROOTS.txt|--adaptive-fixed ROOTS.txt|--adaptive-cross INPUT.txt SOURCE_LABEL]");
    if (want_jacobian) {
      print_jacobians();
      return 0;
    }
    if (want_adaptive_unit) {
      adaptive_unit();
      return 0;
    }
    if (want_adaptive_cross) {
      adaptive_cross(argv[2],argv[3]);
      return 0;
    }
    if (want_adaptive_study || want_adaptive_bench || want_adaptive_probe ||
        want_adaptive_fixed) {
      const auto adaptive_inputs=adaptive_fixtures();
      const auto adaptive_outputs=evaluate(adaptive_inputs);
      if (want_adaptive_study) adaptive_study(adaptive_inputs,adaptive_outputs);
      else if (want_adaptive_bench) adaptive_bench(adaptive_inputs,adaptive_outputs);
      else if (want_adaptive_probe)
        adaptive_probe(adaptive_inputs,adaptive_outputs,argv[2]);
      else adaptive_fixed(adaptive_inputs,adaptive_outputs,argv[2]);
      return 0;
    }
    const auto inputs = fixtures();
    const auto outputs = evaluate(inputs);
    if (want_candidate_study) {
      candidate_study(inputs,outputs);
      return 0;
    }
    if (want_candidate_bench) {
      candidate_bench(inputs,outputs);
      return 0;
    }
    if (want_candidate_probe) {
      candidate_probe(inputs,outputs,argv[2]);
      return 0;
    }
    if (want_export) {
      export_recovery(inputs,outputs,argv[2],argv[3]);
      return 0;
    }
    if (want_stress) {
      stress_diagnostics(inputs,outputs);
      return 0;
    }
    device_invalid_tests();
    ReferenceErrors reference_errors{};
    double max_recovery = 0.0, max_stress_recovery = 0.0;
    double max_reencoded = 0.0, max_stress_reencoded = 0.0;
    double max_pressure_relative = 0.0;
    double max_eos_residual = 0.0, max_stress_eos_residual = 0.0;
    double max_eos_scaled = 0.0, max_stress_eos_scaled = 0.0;
    double max_root_residual = 0.0;
    int max_iterations = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& out = outputs[i];
      require(out.metric_status == 0 && out.state_status == 0 &&
              out.recovery_status == 0 && out.source_status == 0 &&
              out.stress_status == 0,
              "fixture state status");
      for (int axis = 0; axis < 3; ++axis)
        require(out.flux_status[axis] == 0 && out.speed_status[axis] == 0,
                "fixture directional status");
      const auto& p = inputs[i].primitive;
      const auto g = gh::prepare(inputs[i].metric);
      require(g.status == gh::Status::ok, "fixture geometry for EOS check");
      max_iterations = std::max(max_iterations,out.iterations);
      max_root_residual = std::max(max_root_residual,out.residual);
      max_pressure_relative = std::max(max_pressure_relative,
          std::abs(p.p-out.recovered.p)/std::max(p.p,1e-12));
      const double D = out.conserved.D/g.value.sqrt_gamma;
      const double E = (out.conserved.tau+out.conserved.D)/g.value.sqrt_gamma;
      const double W = 1.0/std::sqrt(1.0-gh::velocity_squared(out.recovered,
                                                               g.value));
      const double h = (E+out.recovered.p)/(D*W);
      const double epsilon = h-1.0-out.recovered.p/out.recovered.rho;
      const double eos_pressure = (inputs[i].eos.gamma-1.0)*
                                   out.recovered.rho*epsilon;
      const double eos_residual = std::abs(out.recovered.p-eos_pressure)/
          std::max({out.recovered.p,eos_pressure,1e-300});
      const double eos_scaled = scaled(out.recovered.p,eos_pressure);
      require(std::isfinite(eos_residual) && std::isfinite(eos_scaled),
              "finite recovered EOS residual");
      require(eos_scaled <= 1e-10,
              "frozen scaled EOS residual for all fixtures");
      if (i < 258) {
        require(eos_residual <= 1e-10,
                "ordinary EOS residual from conserved energy");
        max_eos_residual = std::max(max_eos_residual,eos_residual);
        max_eos_scaled = std::max(max_eos_scaled,eos_scaled);
      } else {
        max_stress_eos_residual = std::max(max_stress_eos_residual,eos_residual);
        max_stress_eos_scaled = std::max(max_stress_eos_scaled,eos_scaled);
        std::cout << "M7 Stage A stress_eos fixture=" << i
                  << std::setprecision(17)
                  << " p_input=" << p.p
                  << " p_recovered=" << out.recovered.p
                  << " p_from_conserved=" << eos_pressure
                  << " relative=" << eos_residual
                  << " scaled=" << eos_scaled << '\n';
      }
      double recovery_error = std::max(scaled(p.rho,out.recovered.rho),
                                       scaled(p.p,out.recovered.p));
      for (int axis = 0; axis < 3; ++axis)
        recovery_error = std::max(recovery_error,
            scaled(p.v[axis],out.recovered.v[axis]));
      if (i < 258) {
        max_recovery = std::max(max_recovery,recovery_error);
        require(max_recovery <= 1e-9, "ordinary primitive recovery");
      } else {
        max_stress_recovery = std::max(max_stress_recovery,recovery_error);
        require(max_stress_recovery <= 1e-6, "stress primitive recovery");
      }
      const auto reencoded = gh::to_conserved(out.recovered,g.value,
                                              inputs[i].eos);
      require(reencoded.status == gh::Status::ok,
              "recovered state re-encoding");
      double reencode_error = std::max(
          scaled(reencoded.value.D,out.conserved.D),
          scaled(reencoded.value.tau,out.conserved.tau));
      for (int axis = 0; axis < 3; ++axis)
        reencode_error = std::max(reencode_error,
            scaled(reencoded.value.S[axis],out.conserved.S[axis]));
      if (i < 258) {
        max_reencoded = std::max(max_reencoded,reencode_error);
        require(max_reencoded <= 1e-9,
                "ordinary conserved re-encoding");
      } else {
        max_stress_reencoded = std::max(max_stress_reencoded,reencode_error);
        require(max_stress_reencoded <= 1e-6,
                "stress conserved re-encoding");
      }
      if (i < 12) check_reference(inputs[i], out, reference_errors);
      if (i < 258 && i % 3 == 0) {
        const auto& x = inputs[i];
        const sh::Primitive flat_p{x.primitive.rho, x.primitive.v[0],
                                   x.primitive.v[1], x.primitive.v[2],
                                   x.primitive.p};
        const auto u = sh::to_conserved(flat_p, x.eos);
        require(u.status == sh::Status::ok, "Minkowski M2 state");
        require(scaled(out.conserved.D,u.value.D) <= 1e-12 &&
                scaled(out.conserved.S[0],u.value.Sx) <= 1e-12 &&
                scaled(out.conserved.S[1],u.value.Sy) <= 1e-12 &&
                scaled(out.conserved.S[2],u.value.Sz) <= 1e-12 &&
                scaled(out.conserved.tau,u.value.tau) <= 1e-12,
                "Minkowski M2 conserved equivalence");
        require(out.source.D == 0.0 && out.source.S[0] == 0.0 &&
                out.source.S[1] == 0.0 && out.source.S[2] == 0.0 &&
                out.source.tau == 0.0,
                "Minkowski source exactly zero");
        for (int axis = 0; axis < 3; ++axis) {
          const auto f = sh::physical_flux(flat_p,x.eos,axis);
          const auto w = sh::characteristic_speeds(flat_p,x.eos,axis);
          require(f.status == sh::Status::ok && w.status == sh::Status::ok,
                  "Minkowski M2 directional state");
          require(scaled(out.flux[axis].D,f.value.D) <= 1e-12 &&
                  scaled(out.flux[axis].S[0],f.value.Sx) <= 1e-12 &&
                  scaled(out.flux[axis].S[1],f.value.Sy) <= 1e-12 &&
                  scaled(out.flux[axis].S[2],f.value.Sz) <= 1e-12 &&
                  scaled(out.flux[axis].tau,f.value.tau) <= 1e-12 &&
                  scaled(out.speeds[axis].minus,w.value.minus) <= 1e-12 &&
                  scaled(out.speeds[axis].contact,w.value.contact) <= 1e-12 &&
                  scaled(out.speeds[axis].plus,w.value.plus) <= 1e-12,
                  "Minkowski M2 flux and speed equivalence");
        }
      }
    }
    const auto geo = gh::prepare(transformed());
    require(geo.status == gh::Status::ok &&
            std::abs(geo.value.sqrt_gamma-1.5) <= 1e-12,
            "transformed metric determinant");
    const auto rest_flux = gh::coordinate_flux({1.0,{0.0,0.0,0.0},0.4},
                                                geo.value,{5.0/3.0},0);
    require(rest_flux.status == gh::Status::ok &&
            std::abs(rest_flux.value.S[0] - 0.8*1.5*0.4) <= 1e-12,
            "alpha sqrt gamma pressure factor");
    const auto constant_source = gh::geometric_source(
        {1.0,{0.1,0.05,-0.03},0.4},geo.value,{5.0/3.0});
    require(constant_source.status == gh::Status::ok &&
            constant_source.value.D == 0.0 &&
            constant_source.value.S[0] == 0.0 &&
            constant_source.value.S[1] == 0.0 &&
            constant_source.value.S[2] == 0.0 &&
            constant_source.value.tau == 0.0,
            "constant nontrivial metric source exactly zero");
    auto bad = flat(); bad.alpha = 0.0;
    require(gh::prepare(bad).status == gh::Status::invalid_metric,
            "nonpositive lapse rejection");
    bad = flat(); bad.gamma[0][0] = -1.0; bad.gamma[1][1] = -1.0;
    require(gh::prepare(bad).status == gh::Status::invalid_metric,
            "positive determinant indefinite rejection");
    bad = flat(); bad.gamma[0][1] = 0.01;
    require(gh::prepare(bad).status == gh::Status::invalid_metric,
            "asymmetric spatial metric rejection");
    bad = flat(); bad.d_gamma[0][1][1] = std::numeric_limits<double>::quiet_NaN();
    require(gh::prepare(bad).status == gh::Status::nonfinite_metric,
            "nonfinite derivative rejection");
    const auto flat_geo = gh::prepare(flat());
    require(flat_geo.status == gh::Status::ok, "flat metric preparation");
    auto fast_coordinates = flat();
    fast_coordinates.alpha = 2.0;
    const auto fast_geometry = gh::prepare(fast_coordinates);
    require(fast_geometry.status == gh::Status::ok,
            "positive fast-coordinate metric");
    const auto fast_waves = gh::characteristic_speeds(
        {1.0,{0.0,0.0,0.0},0.4},fast_geometry.value,{5.0/3.0},0);
    require(fast_waves.status == gh::Status::ok &&
            fast_waves.value.plus > 1.0 && fast_waves.value.minus < -1.0,
            "coordinate acoustic speeds may exceed one");
    require(gh::recover({-1.0,{0.0,0.0,0.0},0.0},flat_geo.value,
                        {5.0/3.0}).status == gh::Status::invalid_conserved,
            "inadmissible conserved rejection");
    require(gh::to_conserved({1.0,{1.0,0.0,0.0},1.0},flat_geo.value,
                            {5.0/3.0}).status == gh::Status::invalid_primitive,
            "superluminal primitive rejection");
    bad = flat(); bad.d_beta[0][0] = 0.2;
    const auto shifted = gh::prepare(bad);
    require(shifted.status == gh::Status::ok &&
            std::abs(shifted.value.K[0][0]-0.2) <= 1e-12 &&
            shifted.value.K[0][1] == shifted.value.K[1][0],
            "stationary shift extrinsic curvature sign and symmetry");
    const auto ordinary = gh::to_conserved(
        {1.0,{0.99995,0.0,0.0},1.0},flat_geo.value,{5.0/3.0});
    require(ordinary.status == gh::Status::ok &&
            gh::recover(ordinary.value,flat_geo.value,{5.0/3.0}).status ==
                gh::Status::ok, "high Lorentz factor recovery");
    const auto cold = gh::to_conserved(
        {1.0,{0.1,0.05,-0.02},1e-8},flat_geo.value,{5.0/3.0});
    require(cold.status == gh::Status::ok &&
            gh::recover(cold.value,flat_geo.value,{5.0/3.0}).status ==
                gh::Status::ok, "near cold positive pressure recovery");
    const auto longitudinal = gh::characteristic_speeds(
        {1.0,{0.2/1.5,0.0,0.0},0.4},geo.value,{5.0/3.0},0);
    const auto inertial = sh::characteristic_speeds(
        {1.0,0.2,0.0,0.0,0.4},{5.0/3.0},0);
    require(longitudinal.status == gh::Status::ok &&
            inertial.status == sh::Status::ok &&
            std::abs(longitudinal.value.minus -
                (0.8*inertial.value.minus-0.2)/1.5) <= 1e-12 &&
            std::abs(longitudinal.value.contact -
                (0.8*inertial.value.contact-0.2)/1.5) <= 1e-12 &&
            std::abs(longitudinal.value.plus -
                (0.8*inertial.value.plus-0.2)/1.5) <= 1e-12,
            "coordinate transformed characteristic speeds");
    // In cold stress states this literal binary64 value can be dominated by
    // its own rounding. It is reported here; the pressure-relative 1e-10 limit
    // is enforced on all fixtures by scripts/m7_certified_eos_gate.sh (D061).
    std::cout << "M7 Stage A literal_stress_eos=" << std::setprecision(17)
              << max_stress_eos_residual << " at_most_1e-10="
              << (max_stress_eos_residual <= 1e-10 ? "YES" : "NO")
              << " certified_eos_gate=SEPARATE\n";
    if (want_dump) dump(inputs, outputs);
    std::cout << "M7 Stage A backend=" << lich::ExecutionSpace::name()
              << " fixtures=" << inputs.size() << std::setprecision(17)
              << " metric=" << reference_errors.geometry
              << " normalization=" << reference_errors.normalization
              << " stress=" << reference_errors.stress
              << " conserved=" << reference_errors.conserved
              << " flux=" << reference_errors.flux
              << " source=" << reference_errors.source
              << " pressure_root=" << reference_errors.pressure_root
              << " recovery=" << max_recovery
              << " stress_recovery=" << max_stress_recovery
              << " reencoded=" << max_reencoded
              << " stress_reencoded=" << max_stress_reencoded
              << " pressure_relative=" << max_pressure_relative
              << " eos_residual=" << max_eos_residual
              << " stress_eos_residual=" << max_stress_eos_residual
              << " eos_scaled=" << max_eos_scaled
              << " stress_eos_scaled=" << max_stress_eos_scaled
              << " root_residual=" << max_root_residual
              << " max_iterations=" << max_iterations << " result=PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "M7 Stage A result=FAIL reason=" << error.what() << '\n';
    return 1;
  }
}
