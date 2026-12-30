// Diagnostic only: raw binary64 trace of the frozen Stage A EOS expression and
// of the original conserved re-encoding, on the host and on the configured
// Kokkos execution space, from identical serialized inputs and primitives.
// No production source, fixture or acceptance threshold is modified here.
#include <lich/grhd.hpp>
#include "grhd_adaptive_recovery.hpp"
#include "grhd_recovery_forms.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lich::Real;
namespace gh = lich::grhd;
namespace sh = lich::srhd;
namespace ad = lich::diagnostic::adaptive;
namespace fm = lich::diagnostic::forms;

constexpr int fixture_count = 358;
// Trace order; diagnose_grhd_joint_feasibility.cpp uses the same order:
// D tau+D E v2[9] 1-v2 sqrt W D*W E+p h h-1 p/rho eps Gamma-1 (Gamma-1)*rho
// p_eos |p-p_eos| denominator residual | untraced residual |
// reencoded D S0 S1 S2 tau | re-encoding scaled maximum | re-encoding status.
constexpr int trace_count = 35;

struct Stored {
  gh::Densitized u;
  gh::Geometry g;
  sh::GammaLaw eos;
};

struct Trace { Real t[trace_count]; };

struct Candidate {
  int id;
  std::string label;
  gh::Primitive p;
};

void require(bool yes, const char* message) {
  if (!yes) throw std::runtime_error(message);
}

double number(std::istream& stream) {
  std::string token;
  require(bool(stream >> token), "missing binary64 token");
  require(token.find("0x") != std::string::npos, "token is not hexadecimal");
  char* end = nullptr;
  const double value = std::strtod(token.c_str(), &end);
  require(end != token.c_str() && *end == '\0' && std::isfinite(value),
          "invalid binary64 token");
  return value;
}

std::vector<Stored> read_inputs(const char* path) {
  std::ifstream stream(path);
  require(bool(stream), "open input states");
  std::vector<Stored> rows;
  for (int i = 0; i < fixture_count; ++i) {
    int id = -1;
    require(bool(stream >> id) && id == i, "ordered input state id");
    Stored in{};
    in.eos.gamma = number(stream);
    in.g.sqrt_gamma = number(stream);
    in.g.determinant = in.g.sqrt_gamma*in.g.sqrt_gamma;
    in.u.D = number(stream);
    for (int j = 0; j < 3; ++j) in.u.S[j] = number(stream);
    in.u.tau = number(stream);
    in.g.metric.alpha = 1.0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) in.g.metric.gamma[j][k] = number(stream);
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) in.g.inverse[j][k] = number(stream);
    rows.push_back(in);
  }
  std::string extra;
  require(!(stream >> extra), "input state file length");
  return rows;
}

std::vector<Candidate> read_candidates(const char* path) {
  std::ifstream stream(path);
  require(bool(stream), "open candidate primitives");
  std::vector<Candidate> rows;
  int id = -1;
  while (stream >> id) {
    Candidate c{};
    c.id = id;
    require(id >= 0 && id < fixture_count, "candidate fixture id");
    require(bool(stream >> c.label), "candidate label");
    c.p.rho = number(stream);
    for (int j = 0; j < 3; ++j) c.p.v[j] = number(stream);
    c.p.p = number(stream);
    rows.push_back(c);
  }
  require(stream.eof() && !rows.empty(), "candidate file format");
  return rows;
}

// Same source expression as the frozen host gate in tests/grhd_test.cpp.
Real frozen_host(const gh::Primitive& recovered, const Stored& in) {
  const double D = in.u.D/in.g.sqrt_gamma;
  const double E = (in.u.tau+in.u.D)/in.g.sqrt_gamma;
  const double W = 1.0/std::sqrt(1.0-gh::velocity_squared(recovered, in.g));
  const double h = (E+recovered.p)/(D*W);
  const double epsilon = h-1.0-recovered.p/recovered.rho;
  const double eos_pressure = (in.eos.gamma-1.0)*recovered.rho*epsilon;
  return std::abs(recovered.p-eos_pressure)/
         std::max({recovered.p,eos_pressure,1e-300});
}

// Device form: identical arithmetic with Kokkos math and explicit maxima.
KOKKOS_INLINE_FUNCTION
Real frozen_device(const gh::Primitive& recovered, const Stored& in) {
  const Real D = in.u.D/in.g.sqrt_gamma;
  const Real E = (in.u.tau+in.u.D)/in.g.sqrt_gamma;
  const Real W = 1.0/Kokkos::sqrt(1.0-gh::velocity_squared(recovered, in.g));
  const Real h = (E+recovered.p)/(D*W);
  const Real epsilon = h-1.0-recovered.p/recovered.rho;
  const Real eos_pressure = (in.eos.gamma-1.0)*recovered.rho*epsilon;
  Real denominator = recovered.p;
  if (denominator < eos_pressure) denominator = eos_pressure;
  if (denominator < 1e-300) denominator = 1e-300;
  return Kokkos::fabs(recovered.p-eos_pressure)/denominator;
}

KOKKOS_INLINE_FUNCTION
Real scaled_error(Real a, Real b) {
  Real scale = 1.0;
  if (scale < Kokkos::fabs(a)) scale = Kokkos::fabs(a);
  if (scale < Kokkos::fabs(b)) scale = Kokkos::fabs(b);
  return Kokkos::fabs(a-b)/scale;
}

KOKKOS_INLINE_FUNCTION
Trace evaluate(const gh::Primitive& c, const Stored& in) {
  Trace out{};
  Real* t = out.t;
  int n = 0;
  const Real D = in.u.D/in.g.sqrt_gamma;
  t[n++] = D;
  const Real sum = in.u.tau+in.u.D;
  t[n++] = sum;
  const Real E = sum/in.g.sqrt_gamma;
  t[n++] = E;
  Real v2 = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      v2 += in.g.metric.gamma[i][j]*c.v[i]*c.v[j];
      t[n++] = v2;
    }
  const Real remaining = 1.0-v2;
  t[n++] = remaining;
  const Real root = Kokkos::sqrt(remaining);
  t[n++] = root;
  const Real W = 1.0/root;
  t[n++] = W;
  const Real DW = D*W;
  t[n++] = DW;
  const Real Q = E+c.p;
  t[n++] = Q;
  const Real h = Q/DW;
  t[n++] = h;
  const Real excess = h-1.0;
  t[n++] = excess;
  const Real ratio = c.p/c.rho;
  t[n++] = ratio;
  const Real epsilon = excess-ratio;
  t[n++] = epsilon;
  const Real gm1 = in.eos.gamma-1.0;
  t[n++] = gm1;
  const Real weight = gm1*c.rho;
  t[n++] = weight;
  const Real eos_pressure = weight*epsilon;
  t[n++] = eos_pressure;
  const Real difference = Kokkos::fabs(c.p-eos_pressure);
  t[n++] = difference;
  Real denominator = c.p;
  if (denominator < eos_pressure) denominator = eos_pressure;
  if (denominator < 1e-300) denominator = 1e-300;
  t[n++] = denominator;
  t[n++] = difference/denominator;
  t[n++] = 0.0;  // untraced residual, assigned by the caller

  const auto encoded = gh::to_conserved(c, in.g, in.eos);
  const Real a[5]{encoded.value.D, encoded.value.S[0], encoded.value.S[1],
                  encoded.value.S[2], encoded.value.tau};
  const Real b[5]{in.u.D, in.u.S[0], in.u.S[1], in.u.S[2], in.u.tau};
  Real largest = 0.0;
  for (int k = 0; k < 5; ++k) {
    t[n++] = a[k];
    const Real error = scaled_error(a[k], b[k]);
    if (error > largest) largest = error;
  }
  t[n++] = largest;
  t[n++] = static_cast<Real>(static_cast<int>(encoded.status));
  return out;
}

void write_primitive(std::ostream& stream, int id, const char* method,
                     const gh::Primitive& p) {
  stream << id << ' ' << method << '_' << lich::ExecutionSpace::name()
         << std::hexfloat << ' ' << p.rho << ' ' << p.v[0] << ' ' << p.v[1]
         << ' ' << p.v[2] << ' ' << p.p << std::defaultfloat << '\n';
}

struct Recovered {
  gh::Primitive p[3];
  int status[3];
};

void recover(const char* input_path, const char* output_path) {
  const auto rows = read_inputs(input_path);
  Kokkos::View<Stored*, lich::MemorySpace> device_in("joint_in", rows.size());
  Kokkos::View<Recovered*, lich::MemorySpace> device_out("joint_recovered",
                                                       rows.size());
  auto host_in = Kokkos::create_mirror_view(device_in);
  for (std::size_t i = 0; i < rows.size(); ++i) host_in(i) = rows[i];
  Kokkos::deep_copy(device_in, host_in);
  Kokkos::parallel_for("joint_recover",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0, fixture_count),
      KOKKOS_LAMBDA(const int i) {
    const Stored in = device_in(i);
    Recovered out{};
    const auto production = gh::recover(in.u, in.g, in.eos);
    out.p[0] = production.value;
    out.status[0] = static_cast<int>(production.status);
    const auto dd = ad::recover(in.u, in.g, in.eos,
                                ad::Strategy::unconditional_dd, false);
    out.p[1] = dd.candidate.primitive;
    out.status[1] = static_cast<int>(dd.candidate.status);
    const auto filter = ad::recover(in.u, in.g, in.eos,
                                    ad::Strategy::per_residual, false);
    out.p[2] = filter.candidate.primitive;
    out.status[2] = static_cast<int>(filter.candidate.status);
    device_out(i) = out;
  });
  Kokkos::fence();
  const auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                        device_out);
  std::ofstream stream(output_path);
  require(bool(stream), "open recovered candidate output");
  const char* names[3]{"prod", "dd", "filter"};
  int rejected = 0;
  for (int i = 0; i < fixture_count; ++i)
    for (int m = 0; m < 3; ++m) {
      if (result(i).status[m] != 0) {
        ++rejected;
        std::cout << "M7 joint recover id=" << i << " method=" << names[m]
                  << " status=" << result(i).status[m] << '\n';
        continue;
      }
      write_primitive(stream, i, names[m], result(i).p[m]);
    }
  require(bool(stream), "write recovered candidates");
  std::cout << "M7 joint recover backend=" << lich::ExecutionSpace::name()
            << " input=" << input_path << " rejected=" << rejected << '\n';
}

constexpr int form_count = 6;
const char* const form_names[form_count]{"tau_inv", "tau_cov", "master_inv",
                                         "master_cov", "rhoeos_inv",
                                         "rhoeos_cov"};

struct Forms { gh::Result<gh::Primitive> r[form_count]; };

std::vector<Forms> run_forms(const std::vector<Stored>& rows) {
  const int count = static_cast<int>(rows.size());
  Kokkos::View<Stored*, lich::MemorySpace> device_in("forms_in", count);
  Kokkos::View<Forms*, lich::MemorySpace> device_out("forms_out", count);
  auto host_in = Kokkos::create_mirror_view(device_in);
  for (int i = 0; i < count; ++i) host_in(i) = rows[i];
  Kokkos::deep_copy(device_in, host_in);
  Kokkos::parallel_for("recovery_forms",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0, count),
      KOKKOS_LAMBDA(const int i) {
    const Stored in = device_in(i);
    Forms out{};
    for (int n = 0; n < form_count; ++n)
      out.r[n] = fm::recover(in.u, in.g, in.eos, static_cast<fm::Form>(n/2),
                             static_cast<fm::Contraction>(n%2));
    device_out(i) = out;
  });
  Kokkos::fence();
  const auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                        device_out);
  std::vector<Forms> out(rows.size());
  for (int i = 0; i < count; ++i) out[i] = result(i);
  return out;
}

// Warm states with hand-derived primitives, plus one nondiagonal round trip.
void test_forms() {
  std::vector<Stored> rows;
  std::vector<gh::Primitive> expected;
  const auto add = [&](const double (&gamma)[3][3], double adiabatic,
                       const gh::Primitive& p) {
    gh::MetricPoint metric{};
    metric.alpha = 1.0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) metric.gamma[i][j] = gamma[i][j];
    const auto geometry = gh::prepare(metric);
    require(geometry.status == gh::Status::ok, "form test geometry");
    Stored in{};
    in.g = geometry.value;
    in.eos.gamma = adiabatic;
    const auto state = gh::to_conserved(p, in.g, in.eos);
    require(state.status == gh::Status::ok, "form test state");
    in.u = state.value;
    rows.push_back(in);
    expected.push_back(p);
  };
  const double flat[3][3]{{1.0,0.0,0.0},{0.0,1.0,0.0},{0.0,0.0,1.0}};
  const double diagonal[3][3]{{4.0,0.0,0.0},{0.0,1.0,0.0},{0.0,0.0,1.0}};
  const double full[3][3]{{2.0,0.5,0.1},{0.5,1.5,0.25},{0.1,0.25,1.0}};
  add(flat, 1.5, {1.0, {0.0,0.0,0.0}, 0.5});
  add(diagonal, 2.0, {1.0, {0.25,0.0,0.0}, 1.0});
  add(full, 5.0/3.0, {0.7, {0.3,-0.2,0.4}, 0.2});
  // Static Gamma=3/2: D=tau=1. diag(4,1,1): v^2=1/4, H=4, S_0=sg*H*g00*v^0=8.
  rows[0].u = {1.0, {0.0,0.0,0.0}, 1.0};
  require(std::abs(rows[1].u.S[0]-8.0) <= 1e-14, "analytic momentum");
  const auto result = run_forms(rows);
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (int n = 0; n < form_count; ++n) {
      const auto& r = result[i].r[n];
      require(r.status == gh::Status::ok, "form test status");
      double error = std::max(std::abs(r.value.rho-expected[i].rho),
                              std::abs(r.value.p-expected[i].p));
      for (int j = 0; j < 3; ++j)
        error = std::max(error, std::abs(r.value.v[j]-expected[i].v[j]));
      require(error <= 1e-13, form_names[n]);
    }
  std::cout << "M7 forms self_test=PASS backend="
            << lich::ExecutionSpace::name() << '\n';
}

void forms(const char* input_path, const char* output_path) {
  test_forms();
  const auto result = run_forms(read_inputs(input_path));
  std::ofstream stream(output_path);
  require(bool(stream), "open form output");
  int rejected = 0;
  for (int i = 0; i < fixture_count; ++i)
    for (int n = 0; n < form_count; ++n) {
      const auto& r = result[i].r[n];
      if (r.status != gh::Status::ok) {
        ++rejected;
        std::cout << "M7 forms rejected id=" << i << " form=" << form_names[n]
                  << " status=" << static_cast<int>(r.status) << '\n';
        continue;
      }
      write_primitive(stream, i, form_names[n], r.value);
    }
  require(bool(stream), "write forms");
  std::cout << "M7 forms backend=" << lich::ExecutionSpace::name()
            << " input=" << input_path << " rejected=" << rejected << '\n';
}

void write_trace(std::ostream& stream, const Candidate& c, const char* space,
                 const Trace& trace) {
  const auto bits = [&stream](double x) {
    stream << ' ' << std::setw(16) << std::bit_cast<std::uint64_t>(x);
  };
  stream << std::dec << c.id << ' ' << c.label << ' ' << space << std::hex
         << std::setfill('0');
  bits(c.p.rho);
  for (int j = 0; j < 3; ++j) bits(c.p.v[j]);
  bits(c.p.p);
  for (int k = 0; k < trace_count; ++k) bits(trace.t[k]);
  stream << std::dec << '\n';
}

void trace(const char* input_path, const char* candidate_path,
           const char* output_path) {
  const auto rows = read_inputs(input_path);
  const auto candidates = read_candidates(candidate_path);
  const int count = static_cast<int>(candidates.size());
  Kokkos::View<Stored*, lich::MemorySpace> device_in("joint_trace_in", count);
  Kokkos::View<gh::Primitive*, lich::MemorySpace> device_p("joint_trace_p",
                                                         count);
  Kokkos::View<Trace*, lich::MemorySpace> device_out("joint_trace_out", count);
  auto host_in = Kokkos::create_mirror_view(device_in);
  auto host_p = Kokkos::create_mirror_view(device_p);
  for (int i = 0; i < count; ++i) {
    host_in(i) = rows[candidates[i].id];
    host_p(i) = candidates[i].p;
  }
  Kokkos::deep_copy(device_in, host_in);
  Kokkos::deep_copy(device_p, host_p);
  Kokkos::parallel_for("joint_trace",
      Kokkos::RangePolicy<lich::ExecutionSpace>(0, count),
      KOKKOS_LAMBDA(const int i) {
    const Stored in = device_in(i);
    const gh::Primitive p = device_p(i);
    Trace out = evaluate(p, in);
    out.t[27] = frozen_device(p, in);
    device_out(i) = out;
  });
  Kokkos::fence();
  const auto result = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                        device_out);
  std::ofstream stream(output_path);
  require(bool(stream), "open trace output");
  for (int i = 0; i < count; ++i) {
    const Stored& in = rows[candidates[i].id];
    Trace host = evaluate(candidates[i].p, in);
    host.t[27] = frozen_host(candidates[i].p, in);
    write_trace(stream, candidates[i], "host", host);
    write_trace(stream, candidates[i], "exec", result(i));
  }
  require(bool(stream), "write traces");
  std::cout << "M7 joint trace backend=" << lich::ExecutionSpace::name()
            << " input=" << input_path << " candidates=" << count
            << " output=" << output_path << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "recover" && argc == 4) recover(argv[2], argv[3]);
    else if (mode == "forms" && argc == 4) forms(argv[2], argv[3]);
    else if (mode == "trace" && argc == 5) trace(argv[2], argv[3], argv[4]);
    else throw std::runtime_error(
        "usage: recover INPUT OUTPUT | forms INPUT OUTPUT | trace INPUT CANDIDATES OUTPUT");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "M7 joint fp64 ERROR: " << error.what() << '\n';
    return 1;
  }
}
