// Diagnostic only; never linked to Lich. For identical stored Valencia inputs
// and identical binary64 primitive tuples this tool separates
//   (1) certified relative error against the exact-sign pressure-root bracket,
//   (2) certified mathematical EOS and re-encoding errors, and
//   (3) the binary64 operation sequence, emulated with MPFR.
// It also searches for tuples satisfying every unchanged criterion. A found
// tuple proves existence for that stored state only; it is not a recovery
// algorithm. A failed search proves nothing about infeasibility.
//
// Certified bounds: every quantity is an exact GMP rational except
// sqrt(1-v^2), which is enclosed by outward-rounded MPFR. Binary64 emulation
// follows the MPFR manual (emin=-1073, emax=1024, mpfr_subnormalize).
// Build with -ffp-contract=off so that the native search sequence is explicit.
#include <mpfr.h>
#include <gmpxx.h>

#include <algorithm>
#include <array>
#include <bit>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Rational = mpq_class;
__extension__ typedef __float128 Quad;

constexpr int fixture_count = 358;
constexpr double eos_limit = 1e-10;    // frozen pressure-relative EOS limit
constexpr double root_limit = 1e-10;   // predeclared covariant-root limit
constexpr int eos_fields = 27;
constexpr int encode_fields = 7;
constexpr int trace_count = eos_fields+1+encode_fields;  // = 35

double encode_limit(int id) { return id < 258 ? 1e-9 : 1e-6; }

void require(bool yes, const std::string& message) {
  if (!yes) throw std::runtime_error(message);
}

std::uint64_t bits(double x) { return std::bit_cast<std::uint64_t>(x); }

// ---------------------------------------------------------------------------
// Exact and outward-rounded arithmetic
// ---------------------------------------------------------------------------

struct Float {
  mpfr_t x;
  explicit Float(mpfr_prec_t precision) { mpfr_init2(x, precision); }
  ~Float() { mpfr_clear(x); }
  Float(const Float&) = delete;
  Float& operator=(const Float&) = delete;
};

Rational exact(double value) {
  require(std::isfinite(value), "nonfinite binary64 value");
  Rational q;
  mpq_set_d(q.get_mpq_t(), value);
  return q;
}

double rounded(const Rational& q, mpfr_rnd_t direction) {
  Float f(53);
  mpfr_set_q(f.x, q.get_mpq_t(), direction);
  return mpfr_get_d(f.x, direction);
}

double nearest(const Rational& q) { return rounded(q, MPFR_RNDN); }

struct Range { Rational lo, hi; };

Range sqrt_range(const Rational& q) {
  require(sgn(q) >= 0, "square root of a negative rational");
  Float f(256);
  Range r;
  mpfr_set_q(f.x, q.get_mpq_t(), MPFR_RNDD);
  mpfr_sqrt(f.x, f.x, MPFR_RNDD);
  require(mpfr_number_p(f.x) != 0, "nonfinite lower square root");
  mpfr_get_q(r.lo.get_mpq_t(), f.x);
  mpfr_set_q(f.x, q.get_mpq_t(), MPFR_RNDU);
  mpfr_sqrt(f.x, f.x, MPFR_RNDU);
  require(mpfr_number_p(f.x) != 0, "nonfinite upper square root");
  mpfr_get_q(r.hi.get_mpq_t(), f.x);
  return r;
}

Rational larger(const Rational& a, const Rational& b) { return a < b ? b : a; }
Rational smaller(const Rational& a, const Rational& b) { return b < a ? b : a; }
Rational magnitude(const Rational& a) { return sgn(a) < 0 ? Rational(-a) : a; }

Range absolute(const Range& r) {
  if (sgn(r.lo) >= 0) return r;
  if (sgn(r.hi) <= 0) return {Rational(-r.hi), Rational(-r.lo)};
  return {Rational(0), larger(Rational(-r.lo), r.hi)};
}

// Enclosure of |a-b|/max(floor,|a|,|b|) for a in the range and exact b.
Range relative(const Range& a, const Rational& b, const Rational& floor) {
  const Range numerator = absolute({Rational(a.lo-b), Rational(a.hi-b)});
  const Range size = absolute(a);
  const Rational fixed = larger(floor, magnitude(b));
  const Rational low = larger(fixed, size.lo), high = larger(fixed, size.hi);
  return {Rational(numerator.lo/high), Rational(numerator.hi/low)};
}

Range scale(const Range& r, const Rational& factor) {
  if (sgn(factor) >= 0) return {Rational(r.lo*factor), Rational(r.hi*factor)};
  return {Rational(r.hi*factor), Rational(r.lo*factor)};
}

enum class Verdict { pass, fail, inconclusive };

Verdict classify(const Range& error, double limit) {
  const Rational threshold = exact(limit);
  if (error.hi <= threshold) return Verdict::pass;
  if (error.lo > threshold) return Verdict::fail;
  return Verdict::inconclusive;
}

const char* name(Verdict v) {
  return v == Verdict::pass ? "PASS" :
         v == Verdict::fail ? "FAIL" : "INCONCLUSIVE";
}

// ---------------------------------------------------------------------------
// Stored states and primitive tuples
// ---------------------------------------------------------------------------

struct Stored {
  double gamma, sg, D, S[3], tau, g[3][3], inverse[3][3];
};

struct Primitive { double rho, v[3], p; };

struct State {
  Rational gamma, sg, D, E, M, g[3][3], inv[3][3];
  Rational conserved[5];  // stored densitized D,S0,S1,S2,tau
  Rational raised[3];     // exact G^-1 S with S undensitized
};

struct Bracket { double lower, upper; };

double read_hex(std::istream& stream) {
  std::string token;
  require(bool(stream >> token), "missing binary64 token");
  require(token.find("0x") != std::string::npos, "token is not hexadecimal");
  char* end = nullptr;
  const double value = std::strtod(token.c_str(), &end);
  require(end != token.c_str() && *end == '\0' && std::isfinite(value),
          "invalid binary64 token");
  return value;
}

std::vector<Stored> read_inputs(const char* path, int count = fixture_count) {
  std::ifstream stream(path);
  require(bool(stream), "open input states");
  std::vector<Stored> rows;
  for (int i = 0; i < count; ++i) {
    int id = -1;
    require(bool(stream >> id) && id == i, "ordered input state id");
    Stored in{};
    in.gamma = read_hex(stream);
    in.sg = read_hex(stream);
    in.D = read_hex(stream);
    for (double& s : in.S) s = read_hex(stream);
    in.tau = read_hex(stream);
    for (auto& row : in.g) for (double& x : row) x = read_hex(stream);
    for (auto& row : in.inverse) for (double& x : row) x = read_hex(stream);
    rows.push_back(in);
  }
  std::string extra;
  require(!(stream >> extra), "input state file length");
  return rows;
}

State prepare(const Stored& in) {
  State s;
  s.gamma = exact(in.gamma);
  s.sg = exact(in.sg);
  require(s.gamma > 1 && s.gamma <= 2 && s.sg > 0, "EOS or densitization");
  Rational a[3][6];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      require(in.g[i][j] == in.g[j][i], "covariant metric symmetry");
      s.g[i][j] = exact(in.g[i][j]);
      a[i][j] = s.g[i][j];
      a[i][j+3] = i == j ? 1 : 0;
    }
  // Exact Gauss-Jordan elimination. Positive pivots certify an SPD matrix.
  for (int k = 0; k < 3; ++k) {
    const Rational pivot = a[k][k];
    require(sgn(pivot) > 0, "covariant metric is not SPD");
    for (int j = 0; j < 6; ++j) a[k][j] /= pivot;
    for (int i = 0; i < 3; ++i) if (i != k) {
      const Rational factor = a[i][k];
      for (int j = 0; j < 6; ++j) a[i][j] -= factor*a[k][j];
    }
  }
  s.conserved[0] = exact(in.D);
  for (int i = 0; i < 3; ++i) s.conserved[i+1] = exact(in.S[i]);
  s.conserved[4] = exact(in.tau);
  s.D = s.conserved[0]/s.sg;
  s.E = (s.conserved[4]+s.conserved[0])/s.sg;
  s.M = 0;
  for (int i = 0; i < 3; ++i) {
    s.raised[i] = 0;
    for (int j = 0; j < 3; ++j) {
      s.inv[i][j] = a[i][j+3];
      s.raised[i] += s.inv[i][j]*s.conserved[j+1]/s.sg;
    }
    s.M += s.raised[i]*s.conserved[i+1]/s.sg;
  }
  require(s.D > 0 && s.E > 0 && s.E*s.E > s.M, "stored conserved state");
  return s;
}

// Exact sign of F(p)=p-k(Q-M/Q)+k D sqrt(1-M/Q^2), k=(Gamma-1)/Gamma.
int root_sign(const State& s, const Rational& p) {
  const Rational Q = s.E+p, k = (s.gamma-1)/s.gamma;
  const Rational B = p-k*(Q-s.M/Q), C = k*s.D, A = 1-s.M/(Q*Q);
  if (sgn(B) >= 0) return 1;
  const Rational difference = C*C*A-B*B;
  return sgn(difference);
}

std::vector<Bracket> read_brackets(const char* path,
                                   const std::vector<State>& states) {
  std::ifstream stream(path);
  require(bool(stream), "open certified root brackets");
  std::string line;
  require(bool(std::getline(stream, line)) &&
          line.rfind("id,lower_hex,upper_hex,", 0) == 0, "bracket header");
  std::vector<Bracket> rows;
  while (std::getline(stream, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    int id = -1;
    require(bool(row >> id) && id == static_cast<int>(rows.size()) &&
            id < fixture_count, "bracket id");
    Bracket b{};
    b.lower = read_hex(row);
    b.upper = read_hex(row);
    require(b.lower > 0.0 && bits(b.upper) == bits(b.lower)+1,
            "bracket endpoints are positive and adjacent");
    // Re-certify instead of trusting the file.
    require(root_sign(states[id], exact(b.lower)) < 0 &&
            root_sign(states[id], exact(b.upper)) >= 0,
            "exact bracket signs");
    rows.push_back(b);
  }
  require(rows.size() == fixture_count, "bracket file length");
  return rows;
}

// ---------------------------------------------------------------------------
// Certified mathematical criteria
// ---------------------------------------------------------------------------

struct Certified {
  bool physical{};
  Range root, eos, component[5], encode;
  Verdict root_verdict{Verdict::fail}, eos_verdict{Verdict::fail};
  Verdict encode_verdict{Verdict::fail};
  int worst{};
};

Certified certify(const Primitive& c, const State& s, const Bracket& b,
                  double limit) {
  Certified out;
  const Rational rho = exact(c.rho), p = exact(c.p);
  Rational v[3], cov[3], v2 = 0;
  for (int i = 0; i < 3; ++i) v[i] = exact(c.v[i]);
  for (int i = 0; i < 3; ++i) {
    cov[i] = 0;
    for (int j = 0; j < 3; ++j) cov[i] += s.g[i][j]*v[j];
    v2 += cov[i]*v[i];
  }
  const Rational A = 1-v2;
  out.physical = sgn(rho) > 0 && sgn(p) > 0 && sgn(A) > 0;
  if (!out.physical) return out;

  // E_p=|p-p_*|/p_* over all p_* in the certified bracket.
  const Rational low = p/exact(b.upper)-1, high = p/exact(b.lower)-1;
  out.root = absolute({low, high});
  out.root_verdict = classify(out.root, root_limit);

  const Range root_A = sqrt_range(A);
  const Rational per_root = (s.E+p)/s.D;       // h=(E+p)/(D W)
  const Rational gm1 = s.gamma-1;
  Range pressure;
  pressure.lo = gm1*(rho*per_root*root_A.lo-rho-p);
  pressure.hi = gm1*(rho*per_root*root_A.hi-rho-p);
  // Frozen denominator max(p,p_eos,1e-300) without an absolute value on p_eos.
  const Range difference = absolute({Rational(pressure.lo-p),
                                     Rational(pressure.hi-p)});
  const Rational fixed = larger(p, exact(1e-300));
  out.eos = {Rational(difference.lo/larger(fixed, pressure.hi)),
             Rational(difference.hi/larger(fixed, pressure.lo))};
  out.eos_verdict = classify(out.eos, eos_limit);

  const Rational H = (rho+s.gamma*p/gm1)/A;
  require(sgn(root_A.lo) > 0, "positive square-root enclosure");
  const Range mass{Rational(rho/root_A.hi), Rational(rho/root_A.lo)};
  Range encoded[5];
  encoded[0] = scale(mass, s.sg);
  for (int i = 0; i < 3; ++i) {
    const Rational momentum = s.sg*H*cov[i];
    encoded[i+1] = {momentum, momentum};
  }
  encoded[4] = {Rational(s.sg*(H-p-mass.hi)), Rational(s.sg*(H-p-mass.lo))};
  out.encode = {Rational(0), Rational(0)};
  for (int i = 0; i < 5; ++i) {
    out.component[i] = relative(encoded[i], s.conserved[i], Rational(1));
    if (out.component[i].hi > out.encode.hi) out.worst = i;
    out.encode.lo = larger(out.encode.lo, out.component[i].lo);
    out.encode.hi = larger(out.encode.hi, out.component[i].hi);
  }
  out.encode_verdict = classify(out.encode, limit);
  return out;
}

// ---------------------------------------------------------------------------
// Binary64 operation sequences: native and MPFR-emulated
// ---------------------------------------------------------------------------

struct Native {
  static double add(double a, double b) { return a+b; }
  static double sub(double a, double b) { return a-b; }
  static double mul(double a, double b) { return a*b; }
  static double div(double a, double b) { return a/b; }
  static double root(double a) { return std::sqrt(a); }
  static double fma(double a, double b, double c) { return std::fma(a,b,c); }
};

// IEEE binary64, round-to-nearest-even, including subnormals and overflow.
struct Soft {
  struct Exponents {
    mpfr_exp_t low, high;
    Exponents() : low(mpfr_get_emin()), high(mpfr_get_emax()) {
      mpfr_set_emin(-1073);
      mpfr_set_emax(1024);
    }
    ~Exponents() { mpfr_set_emin(low); mpfr_set_emax(high); }
    Exponents(const Exponents&) = delete;
    Exponents& operator=(const Exponents&) = delete;
  };
  template <class Operation>
  static double apply(double a, double b, double c, Operation operation) {
    thread_local Float x(53), y(53), z(53), r(53);
    const Exponents range;
    mpfr_set_d(x.x, a, MPFR_RNDN);
    mpfr_set_d(y.x, b, MPFR_RNDN);
    mpfr_set_d(z.x, c, MPFR_RNDN);
    int ternary = operation(r.x, x.x, y.x, z.x);
    ternary = mpfr_subnormalize(r.x, ternary, MPFR_RNDN);
    static_cast<void>(ternary);
    return mpfr_get_d(r.x, MPFR_RNDN);
  }
  static double add(double a, double b) {
    return apply(a, b, 0.0, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y,
        mpfr_srcptr) { return mpfr_add(r, x, y, MPFR_RNDN); });
  }
  static double sub(double a, double b) {
    return apply(a, b, 0.0, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y,
        mpfr_srcptr) { return mpfr_sub(r, x, y, MPFR_RNDN); });
  }
  static double mul(double a, double b) {
    return apply(a, b, 0.0, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y,
        mpfr_srcptr) { return mpfr_mul(r, x, y, MPFR_RNDN); });
  }
  static double div(double a, double b) {
    return apply(a, b, 0.0, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y,
        mpfr_srcptr) { return mpfr_div(r, x, y, MPFR_RNDN); });
  }
  static double root(double a) {
    return apply(a, 0.0, 0.0, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr,
        mpfr_srcptr) { return mpfr_sqrt(r, x, MPFR_RNDN); });
  }
  static double fma(double a, double b, double c) {
    return apply(a, b, c, [](mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y,
        mpfr_srcptr z) { return mpfr_fma(r, x, y, z, MPFR_RNDN); });
  }
};

template <class O>
double multiply_add(bool fused, double a, double b, double c) {
  return fused ? O::fma(a, b, c) : O::add(c, O::mul(a, b));
}

template <class O>
double velocity_squared(const Primitive& c, const Stored& in, bool fused,
                        double* partial) {
  double v2 = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      v2 = multiply_add<O>(fused, O::mul(in.g[i][j], c.v[i]), c.v[j], v2);
      if (partial) partial[3*i+j] = v2;
    }
  return v2;
}

// variant bit 0: v^2 accumulation fused; bit 1: p-(weight*eps) fused.
template <class O>
void eos_sequence(const Primitive& c, const Stored& in, int variant,
                  double* t) {
  t[0] = O::div(in.D, in.sg);
  t[1] = O::add(in.tau, in.D);
  t[2] = O::div(t[1], in.sg);
  const double v2 = velocity_squared<O>(c, in, (variant&1) != 0, t+3);
  t[12] = O::sub(1.0, v2);
  t[13] = O::root(t[12]);
  t[14] = O::div(1.0, t[13]);
  t[15] = O::mul(t[0], t[14]);
  t[16] = O::add(t[2], c.p);
  t[17] = O::div(t[16], t[15]);
  t[18] = O::sub(t[17], 1.0);
  t[19] = O::div(c.p, c.rho);
  t[20] = O::sub(t[18], t[19]);
  t[21] = O::sub(in.gamma, 1.0);
  t[22] = O::mul(t[21], c.rho);
  t[23] = O::mul(t[22], t[20]);
  t[24] = std::fabs((variant&2) != 0 ? O::fma(-t[22], t[20], c.p)
                                     : O::sub(c.p, t[23]));
  t[25] = std::max({c.p, t[23], 1e-300});
  t[26] = O::div(t[24], t[25]);
}

// variant bits: 0 v^2, 1 covariant velocity, 2 H-p, 3 (H-p)-rho*W,
// 4 the final re-encoding difference.
template <class O>
void encode_sequence(const Primitive& c, const Stored& in, int variant,
                     double* t) {
  std::fill(t, t+encode_fields, 0.0);
  const double v2 = velocity_squared<O>(c, in, (variant&1) != 0, nullptr);
  double u[5]{};
  if (!(c.rho > 0.0 && c.p > 0.0 && v2 >= 0.0 && v2 < 1.0)) {
    t[6] = 6.0;  // grhd::Status::invalid_primitive
  } else {
    const double W = O::div(1.0, O::root(O::sub(1.0, v2)));
    const double enthalpy = O::add(c.rho, O::div(O::mul(in.gamma, c.p),
                                                 O::sub(in.gamma, 1.0)));
    const double HW = O::mul(enthalpy, W);
    const double H = O::mul(HW, W);
    u[0] = O::mul(c.rho, W);
    for (int i = 0; i < 3; ++i) {
      double covariant = 0.0;
      for (int j = 0; j < 3; ++j)
        covariant = multiply_add<O>((variant&2) != 0, in.g[i][j], c.v[j],
                                    covariant);
      u[i+1] = O::mul(H, covariant);
    }
    const double reduced = (variant&4) != 0 ? O::fma(HW, W, -c.p)
                                            : O::sub(H, c.p);
    u[4] = (variant&8) != 0 ? O::fma(-c.rho, W, reduced)
                            : O::sub(reduced, u[0]);
  }
  const double stored[5]{in.D, in.S[0], in.S[1], in.S[2], in.tau};
  double largest = 0.0;
  for (int i = 0; i < 5; ++i) {
    t[i] = O::mul(in.sg, u[i]);
    const double difference = std::fabs((variant&16) != 0
        ? O::fma(in.sg, u[i], -stored[i]) : O::sub(t[i], stored[i]));
    const double size = std::max({1.0, std::fabs(t[i]), std::fabs(stored[i])});
    largest = std::max(largest, O::div(difference, size));
  }
  t[5] = largest;
}

struct Scaling { double r12, r31; };
Scaling scaling(const State& s, const Bracket& b);
struct Prediction { double z, r12, literature, condition, energy; };
bool find_bracket(const State& s, Bracket& b);
Prediction predict_error(const State& s, const Bracket& b);
double binomial_tail(int n, int successes);
double conditioned_limit(double condition);

// ---------------------------------------------------------------------------
// Self-tests with independently known results
// ---------------------------------------------------------------------------

void self_test() {
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double normal = std::numeric_limits<double>::min();
  const double huge = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  const auto same = [](double a, double b, const char* what) {
    require(bits(a) == bits(b), std::string("binary64 emulation: ")+what);
  };
  same(Soft::mul(tiny, 0.5), 0.0, "tie to even underflow");
  same(Soft::mul(3.0*tiny, 0.5), 2.0*tiny, "subnormal tie to even");
  same(Soft::mul(normal, 0.5), 0x1p-1023, "exact subnormal");
  same(Soft::mul(0x1.0000000000001p-1022, 0.5), 0x1p-1023,
       "subnormal rounding");
  same(Soft::mul(huge, 2.0), inf, "overflow");
  same(Soft::add(1.0, 0x1p-53), 1.0, "tie to even");
  same(Soft::add(0x1.0000000000001p0, 0x1p-53), 0x1.0000000000002p0,
       "odd tie to even");
  same(Soft::fma(0x1.0000000000001p0, 0x1.0000000000001p0,
                 -0x1.0000000000002p0), 0x1p-104, "single-rounding FMA");
  same(Soft::root(2.0), 0x1.6a09e667f3bcdp0, "square root of two");
  same(Soft::div(1.0, 3.0), 0x1.5555555555555p-2, "one third");
  std::mt19937_64 random(0x00c0ffeeull);
  const auto draw = [&random](int spread) {
    const std::uint64_t raw = random();
    const std::uint64_t exponent = spread == 0 ? 1023-40+(random()%80)
                                               : random()%40;
    return std::bit_cast<double>((raw & 0x800fffffffffffffull) |
                                 (exponent << 52));
  };
  for (int n = 0; n < 100000; ++n) {
    const double a = draw(0), b = draw(n%2), c = draw(n%2);
    same(Soft::add(a, b), Native::add(a, b), "random add");
    same(Soft::sub(b, c), Native::sub(b, c), "random subtract");
    same(Soft::mul(a, b), Native::mul(a, b), "random multiply");
    same(Soft::div(b, a), Native::div(b, a), "random divide");
    same(Soft::root(std::fabs(b)), Native::root(std::fabs(b)), "random root");
    same(Soft::fma(a, b, c), Native::fma(a, b, c), "random FMA");
  }

  // Static gas, Gamma=3/2, D=tau=1: p=(Gamma-1)(E-D)=1/2 exactly.
  Stored still{};
  still.gamma = 1.5; still.sg = 1.0; still.D = 1.0; still.tau = 1.0;
  for (int i = 0; i < 3; ++i) still.g[i][i] = still.inverse[i][i] = 1.0;
  const State s = prepare(still);
  require(root_sign(s, Rational(1,2)) == 0 && root_sign(s, Rational(1,4)) < 0 &&
          root_sign(s, Rational(1)) > 0, "static analytic root");
  const Bracket b{std::nextafter(0.5, 0.0), 0.5};
  const Certified good = certify({1.0, {0.0, 0.0, 0.0}, 0.5}, s, b, 1e-9);
  require(good.physical && good.root_verdict == Verdict::pass &&
          good.eos_verdict == Verdict::pass && sgn(good.eos.hi) == 0 &&
          sgn(good.encode.hi) == 0, "static exact tuple");
  const Certified bad = certify({1.0, {0.0, 0.0, 0.0}, 0.5+0x1p-21}, s, b, 1e-9);
  const Rational shift(1, 1048576), expected = shift/(1+shift);
  require(bad.root_verdict == Verdict::fail && bad.root.lo <= shift &&
          bad.root.hi >= shift && bad.eos_verdict == Verdict::fail &&
          bad.eos.lo == expected && bad.eos.hi == expected,
          "static perturbed tuple");
  require(classify({Rational(0), Rational(1)}, 1e-10) == Verdict::inconclusive,
          "overlap classification");

  // Curved spatial metric diag(4,1,1), Gamma=2, rho=p=1, v^0=1/4:
  // v^2=1/4, H=(1+2)/(3/4)=4, S_0=4; D=W and tau=3-W with W=2/sqrt(3).
  Stored moving = still;
  moving.gamma = 2.0; moving.sg = 2.0;
  moving.g[0][0] = 4.0; moving.inverse[0][0] = 0.25;
  const double W = 2.0/std::sqrt(3.0);
  moving.D = 2.0*W; moving.S[0] = 8.0; moving.tau = 2.0*(3.0-W);
  const State m = prepare(moving);
  const Certified curved = certify({1.0, {0.25, 0.0, 0.0}, 1.0}, m,
                                   {std::nextafter(1.0, 0.0), 1.0}, 1e-9);
  require(curved.encode_verdict == Verdict::pass &&
          curved.eos_verdict == Verdict::pass &&
          sgn(curved.component[1].hi) == 0 &&
          sgn(curved.component[2].hi) == 0, "moving metric tuple");
  // The two scalings obey z^2/epsilon=Gamma(Gamma-1)Mach^2/[h(1-c_s^2)]:
  // here z^2=1/3, epsilon=1, h=3 and c_s^2=2/3.
  const Scaling model = scaling(m, {std::nextafter(1.0, 0.0), 1.0});
  const double unit = std::numeric_limits<double>::epsilon();
  require(std::fabs(model.r12/unit-4.0/3.0) < 1e-12 &&
          std::fabs(model.r31/unit-7.0/6.0) < 1e-12, "error scalings");
  // Same state, v^2=1/4: 1+1/3+2*(1/3)/(1-1/6)=32/15.
  require(std::fabs(predict_error(m, {std::nextafter(1.0, 0.0), 1.0}).literature/
                    unit-32.0/15.0) < 1e-12, "literature predictor");
  // At rest p=(Gamma-1)tau/sqrt(gamma), so the condition number is 1+1.
  require(std::fabs(predict_error(s, b).condition/unit-2.0) < 1e-12,
          "static condition number");
  require(conditioned_limit(5e-11) == 1e-10 && conditioned_limit(1e-10) == 1e-10 &&
          conditioned_limit(2e-10) == 10.0*2e-10, "conditioned limit regimes");
  // Adding |F_tau|E/(p F_p)=(1/3)*2/((1/2)*(2/3))=2 for a rounded energy sum.
  require(std::fabs(predict_error(s, b).energy/unit-4.0) < 1e-12,
          "static energy-sum predictor");
  Bracket searched{};
  require(find_bracket(s, searched) && bits(searched.lower) == bits(b.lower) &&
          bits(searched.upper) == bits(b.upper), "static root bracket");
  Stored cold = still;
  cold.tau = -0.5;
  require(!find_bracket(prepare(cold), searched), "state without a root");
  // Independent check: central differences of the certified root itself.
  Stored general{};
  general.gamma = 1.4; general.sg = 1.6; general.D = 1.2; general.tau = 0.9;
  const double momentum[3]{0.5, -0.3, 0.4};
  const double metric[3][3]{{2.0, 0.3, 0.1}, {0.3, 1.5, -0.2}, {0.1, -0.2, 1.0}};
  for (int i = 0; i < 3; ++i) {
    general.S[i] = momentum[i];
    for (int j = 0; j < 3; ++j) general.g[i][j] = metric[i][j];
  }
  const auto pressure = [](const Stored& in) {
    Bracket found{};
    require(find_bracket(prepare(in), found), "perturbed root");
    return found.lower;
  };
  constexpr double step = 0x1p-20;
  const double center = pressure(general);
  double summed = 0.0;
  for (int n = 0; n < 12; ++n) {
    double side[2]{};
    for (int k = 0; k < 2; ++k) {
      Stored moved = general;
      const double factor = k == 0 ? 1.0-step : 1.0+step;
      if (n == 0) moved.sg *= factor;
      else if (n == 1) moved.D *= factor;
      else if (n == 2) moved.tau *= factor;
      else if (n < 6) moved.S[n-3] *= factor;
      else {
        const int row[6]{0, 1, 2, 0, 0, 1}, column[6]{0, 1, 2, 1, 2, 2};
        const int i = row[n-6], j = column[n-6];
        moved.g[i][j] *= factor;
        if (i != j) moved.g[j][i] *= factor;
      }
      side[k] = pressure(moved);
    }
    summed += std::fabs(side[1]-side[0])/(2.0*step*center);
  }
  Bracket middle{};
  require(find_bracket(prepare(general), middle), "general root");
  const double predicted = predict_error(prepare(general), middle).condition/unit;
  require(std::fabs(summed/predicted-1.0) < 1e-6,
          "condition number against finite differences");
  require(std::fabs(binomial_tail(3, 2)-0.5) < 1e-13 &&
          std::fabs(binomial_tail(10, 10)-0x1p-10) < 1e-13 &&
          binomial_tail(0, 0) == 1.0, "binomial tail");
  const Range two = sqrt_range(Rational(2));
  require(two.lo*two.lo < 2 && two.hi*two.hi > 2, "directed square root");
  double native[eos_fields], soft[eos_fields];
  double native_e[encode_fields], soft_e[encode_fields];
  const Primitive sample{1.1, {0.21, -0.13, 0.4}, 1e-8};
  for (int variant = 0; variant < 32; ++variant) {
    eos_sequence<Native>(sample, moving, variant&3, native);
    eos_sequence<Soft>(sample, moving, variant&3, soft);
    encode_sequence<Native>(sample, moving, variant, native_e);
    encode_sequence<Soft>(sample, moving, variant, soft_e);
    for (int i = 0; i < eos_fields; ++i) same(soft[i], native[i], "EOS sequence");
    for (int i = 0; i < encode_fields; ++i)
      same(soft_e[i], native_e[i], "encoding sequence");
  }
}

// ---------------------------------------------------------------------------
// Constructive search, sensitivities and necessary domain
// ---------------------------------------------------------------------------

Quad quad_root(Quad a) {
  Quad x = std::sqrt(static_cast<double>(a));
  for (int i = 0; i < 2; ++i) x = (x+a/x)/2;
  return x;
}

struct QuadState { Quad D, E, gm1, gamma; };

QuadState quad_state(const Stored& in) {
  return {static_cast<Quad>(in.D)/in.sg,
          (static_cast<Quad>(in.tau)+in.D)/in.sg,
          static_cast<Quad>(in.gamma)-1, static_cast<Quad>(in.gamma)};
}

Quad quad_remaining(const Primitive& c, const Stored& in) {
  Quad v2 = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      v2 += static_cast<Quad>(in.g[i][j])*c.v[i]*c.v[j];
  return 1-v2;
}

// Uncertified 113-bit estimate of (p_eos-p)/p; used only to rank or prefilter.
double quad_defect(const Primitive& c, const Stored& in, const QuadState& q) {
  const Quad h = (q.E+c.p)*quad_root(quad_remaining(c, in))/q.D;
  const Quad pressure = q.gm1*(c.rho*(h-1)-c.p);
  return static_cast<double>((pressure-c.p)/c.p);
}

double shift(double x, long steps) {
  // Consecutive binary64 values within one sign.
  const auto magnitude_bits = static_cast<std::int64_t>(bits(std::fabs(x)));
  const std::int64_t moved = magnitude_bits+(x < 0.0 ? -steps : steps);
  require(moved > 0, "ULP shift crosses zero");
  return std::copysign(std::bit_cast<double>(static_cast<std::uint64_t>(moved)),
                       x);
}

Primitive rounded_reference(const State& s, double p) {
  const Rational Q = s.E+exact(p);
  Primitive c{};
  c.p = p;
  for (int i = 0; i < 3; ++i) c.v[i] = nearest(Rational(s.raised[i]/Q));
  const Range root = sqrt_range(Rational(1-s.M/(Q*Q)));
  c.rho = nearest(Rational(s.D*(root.lo+root.hi)/2));
  return c;
}

struct Found { bool yes{}; Primitive value{}; long radius{}; };

struct Search {
  Found frozen, strict;
  long evaluations{}, maximum_radius{};
};

bool frozen_pass(const Primitive& c, const Stored& in) {
  double t[eos_fields];
  for (int variant = 0; variant < 4; ++variant) {
    eos_sequence<Native>(c, in, variant, t);
    if (!(t[26] <= eos_limit)) return false;
  }
  return true;
}

Search search(const Stored& in, const State& s, const Bracket& b, int id) {
  Search out;
  const QuadState q = quad_state(in);
  const double limit = encode_limit(id);
  const Primitive base[2]{rounded_reference(s, b.lower),
                          rounded_reference(s, b.upper)};
  int active = 0;
  for (double v : base[0].v) if (v != 0.0) ++active;
  // Fixed finite budgets, declared before any result is known.
  const long reach = active == 3 ? 64 : active == 2 ? 300 : active == 1 ? 4000 : 0;
  for (long r = 0; r <= reach; ++r) {
    out.maximum_radius = r;
    const long ri = base[0].v[0] != 0.0 ? r : 0;
    const long rj = base[0].v[1] != 0.0 ? r : 0;
    const long rk = base[0].v[2] != 0.0 ? r : 0;
    for (long i = -ri; i <= ri; ++i)
      for (long j = -rj; j <= rj; ++j)
        for (long k = -rk; k <= rk; ++k) {
          if (std::max({std::labs(i), std::labs(j), std::labs(k)}) != r) continue;
          for (const Primitive& start : base) {
            Primitive c = start;
            if (i != 0) c.v[0] = shift(c.v[0], i);
            if (j != 0) c.v[1] = shift(c.v[1], j);
            if (k != 0) c.v[2] = shift(c.v[2], k);
            ++out.evaluations;
            double t[2][eos_fields];
            bool usable = true;
            for (int fused = 0; fused < 2; ++fused) {
              eos_sequence<Native>(c, in, fused, t[fused]);
              usable = usable && t[fused][12] > 0.0 && t[fused][18] > 0.0;
            }
            const Quad remaining = quad_remaining(c, in);
            if (!usable || !(remaining > 0)) continue;
            // The FP64 gate sees h only through its rounded value, so solve the
            // gamma law for rho at that value; h itself does not depend on rho.
            const Quad root = quad_root(remaining);
            const Quad exact_h = (q.E+c.p)*root/q.D;
            const auto solve = [&](Quad excess) {
              return static_cast<double>(q.gamma*c.p/(q.gm1*excess));
            };
            const Quad h0 = static_cast<Quad>(t[0][17])-1;
            const Quad h1 = static_cast<Quad>(t[1][17])-1;
            const double choices[5]{static_cast<double>(q.D*root), solve(h0),
                                    solve(h1), solve((h0+h1)/2),
                                    solve(((h0+h1)/2+(exact_h-1))/2)};
            for (const double rho : choices) {
              if (!(rho > 0.0) || !std::isfinite(rho)) continue;
              c.rho = rho;
              if (!frozen_pass(c, in)) continue;
              double e[encode_fields];
              encode_sequence<Native>(c, in, 0, e);
              if (!(e[6] == 0.0 && e[5] <= limit)) continue;
              const bool balanced =
                  std::fabs(quad_defect(c, in, q)) <= 0.999*eos_limit;
              if (out.frozen.yes && !balanced) continue;
              const Certified proof = certify(c, s, b, limit);
              if (!(proof.physical && proof.root_verdict == Verdict::pass &&
                    proof.encode_verdict == Verdict::pass)) continue;
              if (!out.frozen.yes) out.frozen = {true, c, r};
              if (proof.eos_verdict == Verdict::pass) {
                out.strict = {true, c, r};
                return out;
              }
            }
          }
        }
  }
  return out;
}

struct Sensitivity { double change[5]; double h_rounding; int dominant; };

Sensitivity sensitivity(const Primitive& c, const Stored& in) {
  const QuadState q = quad_state(in);
  const double base = quad_defect(c, in, q);
  Sensitivity out{};
  for (int n = 0; n < 5; ++n) {
    Primitive moved = c;
    double& x = n == 0 ? moved.rho : n == 4 ? moved.p : moved.v[n-1];
    if (x == 0.0) continue;
    x = shift(x, 1);
    out.change[n] = std::fabs(quad_defect(moved, in, q)-base);
    if (out.change[n] > out.change[out.dominant]) out.dominant = n;
  }
  const double h = static_cast<double>(
      (q.E+c.p)*quad_root(quad_remaining(c, in))/q.D);
  const double ulp = std::nextafter(h, 2.0*h)-h;
  out.h_rounding = (in.gamma-1.0)*c.rho*0.5*ulp/c.p;
  return out;
}

// Necessary box for (rho,v,p) implied by the certified root limit and the
// MATHEMATICAL re-encoding limit; the FP64 gate would need rounding slack too.
struct Domain { double rho[2], v[3][2], p[2]; double log2_size; };

long double ordinal(double x) {
  const long double n = static_cast<long double>(bits(std::fabs(x)));
  return x < 0.0 ? -n : n;
}

Domain necessary_domain(const State& s, const Bracket& b, double limit_value) {
  const Rational limit = exact(limit_value), root = exact(root_limit);
  const Range p{Rational(exact(b.lower)*(1-root)),
                Rational(exact(b.upper)*(1+root))};
  // |a-b|<=t*max(1,|a|,|b|) implies |a-b|<=t*max(1,|b|)/(1-t).
  Range u[5];
  for (int i = 0; i < 5; ++i) {
    const Rational slack = limit*larger(Rational(1), magnitude(s.conserved[i]))/
                           (1-limit);
    u[i] = {Rational((s.conserved[i]-slack)/s.sg),
            Rational((s.conserved[i]+slack)/s.sg)};
  }
  // H=D+tau+p holds exactly for every encoded tuple, and v_i=S_i/H.
  const Range H{Rational(u[0].lo+u[4].lo+p.lo), Rational(u[0].hi+u[4].hi+p.hi)};
  Domain out{};
  out.p[0] = rounded(p.lo, MPFR_RNDD);
  out.p[1] = rounded(p.hi, MPFR_RNDU);
  Range cov[3];
  const bool bounded = sgn(H.lo) > 0;
  if (bounded)
    for (int i = 0; i < 3; ++i) {
      const Range& S = u[i+1];
      cov[i].lo = S.lo/(sgn(S.lo) < 0 ? H.lo : H.hi);
      cov[i].hi = S.hi/(sgn(S.hi) > 0 ? H.lo : H.hi);
    }
  for (int i = 0; i < 3; ++i) {
    const Rational causal = sqrt_range(s.inv[i][i]).hi;  // |v^i|<=sqrt(g^ii)
    Range v{Rational(-causal), causal};
    if (bounded) {
      Range sum{Rational(0), Rational(0)};
      for (int j = 0; j < 3; ++j) {
        const Range part = scale(cov[j], s.inv[i][j]);
        sum.lo += part.lo;
        sum.hi += part.hi;
      }
      v = {larger(v.lo, sum.lo), smaller(v.hi, sum.hi)};
    }
    out.v[i][0] = rounded(v.lo, MPFR_RNDD);
    out.v[i][1] = rounded(v.hi, MPFR_RNDU);
  }
  // rho<=D_encoded and rho=D/W with W<=h W=H/D.
  Rational low = 0;
  if (sgn(u[0].lo) > 0 && bounded) low = u[0].lo*u[0].lo/H.hi;
  out.rho[0] = rounded(low, MPFR_RNDD);
  out.rho[1] = rounded(u[0].hi, MPFR_RNDU);
  const auto count = [](const double* x) {
    return static_cast<double>(
        std::log2(ordinal(x[1])-ordinal(x[0])+1.0L));
  };
  out.log2_size = count(out.rho)+count(out.p);
  for (const auto& v : out.v) out.log2_size += count(v);
  return out;
}

struct Labelled { int id; std::string label; Primitive p; };

std::vector<Labelled> read_candidates(const char* path,
                                      int count = fixture_count) {
  std::ifstream stream(path);
  require(bool(stream), "open recovered primitives");
  std::vector<Labelled> rows;
  int id = -1;
  while (stream >> id) {
    Labelled c{};
    c.id = id;
    require(id >= 0 && id < count && bool(stream >> c.label),
            "recovered primitive row");
    c.p.rho = read_hex(stream);
    for (double& v : c.p.v) v = read_hex(stream);
    c.p.p = read_hex(stream);
    rows.push_back(c);
  }
  require(stream.eof(), "recovered primitive file format");
  return rows;
}

std::ostream& operator<<(std::ostream& stream, const Primitive& c) {
  stream << std::hexfloat << c.rho;
  for (double v : c.v) stream << ' ' << v;
  return stream << ' ' << c.p << std::defaultfloat;
}

struct Generated {
  std::vector<Labelled> rows;
  Search found;
  Sensitivity local;
  Domain domain;
  std::string error;
};

void generate(const char* input, const char* brackets, const char* cpu,
              const char* cuda, const char* candidate_path,
              const char* search_path) {
  const auto stored = read_inputs(input);
  std::vector<State> states;
  for (const Stored& in : stored) states.push_back(prepare(in));
  const auto roots = read_brackets(brackets, states);
  std::vector<Generated> all(fixture_count);
  for (const char* path : {cpu, cuda})
    for (const Labelled& row : read_candidates(path))
      all[row.id].rows.push_back(row);

  // Each fixture is independent. Run serially if MPFR lacks thread-local state.
  const bool thread_safe = mpfr_buildopt_tls_p() != 0;
#pragma omp parallel for schedule(dynamic, 1) if(thread_safe)
  for (int i = 0; i < fixture_count; ++i) {
    Generated& g = all[i];
    try {
      const Primitive low = rounded_reference(states[i], roots[i].lower);
      const Primitive high = rounded_reference(states[i], roots[i].upper);
      g.rows.push_back({i, "rounded_lower", low});
      g.rows.push_back({i, "rounded_upper", high});
      // Mathematical EOS solved for rho at the rounded velocity and pressure.
      const QuadState q = quad_state(stored[i]);
      Primitive math = low;
      const Quad excess =
          (q.E+low.p)*quad_root(quad_remaining(low, stored[i]))/q.D-1;
      math.rho = static_cast<double>(q.gamma*low.p/(q.gm1*excess));
      if (std::isfinite(math.rho) && math.rho > 0.0)
        g.rows.push_back({i, "math_rho", math});
      g.found = search(stored[i], states[i], roots[i], i);
      if (g.found.frozen.yes)
        g.rows.push_back({i, "witness_frozen", g.found.frozen.value});
      if (g.found.strict.yes)
        g.rows.push_back({i, "witness_strict", g.found.strict.value});
      g.local = sensitivity(low, stored[i]);
      g.domain = necessary_domain(states[i], roots[i], encode_limit(i));
    } catch (const std::exception& error) {
      g.error = error.what();
    }
  }

  std::ofstream candidates(candidate_path), csv(search_path);
  require(bool(candidates) && bool(csv), "open generator outputs");
  const char* component[5]{"rho", "v0", "v1", "v2", "p"};
  csv << "id,frozen_found,frozen_radius,strict_found,strict_radius,evaluations,"
         "maximum_radius,ulp_rho,ulp_v0,ulp_v1,ulp_v2,ulp_p,dominant,"
         "half_ulp_h,rho_lo,rho_hi,v0_lo,v0_hi,v1_lo,v1_hi,v2_lo,v2_hi,"
         "p_lo,p_hi,log2_domain\n" << std::setprecision(17);
  int frozen = 0, strict = 0;
  double smallest = std::numeric_limits<double>::infinity(), largest = 0.0;
  for (int i = 0; i < fixture_count; ++i) {
    const Generated& g = all[i];
    require(g.error.empty(), "fixture "+std::to_string(i)+": "+g.error);
    for (const Labelled& row : g.rows)
      candidates << row.id << ' ' << row.label << ' ' << row.p << '\n';
    frozen += g.found.frozen.yes;
    strict += g.found.strict.yes;
    smallest = std::min(smallest, g.domain.log2_size);
    largest = std::max(largest, g.domain.log2_size);
    csv << i << ',' << g.found.frozen.yes << ',' << g.found.frozen.radius << ','
        << g.found.strict.yes << ',' << g.found.strict.radius << ','
        << g.found.evaluations << ',' << g.found.maximum_radius;
    for (double x : g.local.change) csv << ',' << x;
    csv << ',' << component[g.local.dominant] << ',' << g.local.h_rounding
        << std::hexfloat << ',' << g.domain.rho[0] << ',' << g.domain.rho[1];
    for (const auto& v : g.domain.v) csv << ',' << v[0] << ',' << v[1];
    csv << ',' << g.domain.p[0] << ',' << g.domain.p[1] << std::defaultfloat
        << ',' << g.domain.log2_size << '\n';
  }
  candidates.flush();
  csv.flush();
  require(bool(candidates) && bool(csv), "write generator outputs");
  std::cout << "M7 joint generate input=" << input << " fixtures=358"
            << " search_frozen=" << frozen << " search_strict=" << strict
            << " log2_domain_min=" << smallest << " log2_domain_max=" << largest
            << " search=HOST_PREDICTION_ONLY\n";
}

// ---------------------------------------------------------------------------
// Audit of actual backend traces
// ---------------------------------------------------------------------------

struct Row {
  int id;
  std::string label, space;
  Primitive p;
  std::array<double, trace_count> t;
};

std::vector<Row> read_trace(const char* path) {
  std::ifstream stream(path);
  require(bool(stream), "open backend trace");
  std::vector<Row> rows;
  std::string line;
  while (std::getline(stream, line)) {
    std::istringstream text(line);
    Row row{};
    require(bool(text >> row.id >> row.label >> row.space), "trace row");
    const auto value = [&text]() {
      std::string token;
      require(bool(text >> token) && token.size() == 16, "trace bits");
      std::size_t used = 0;
      const std::uint64_t raw = std::stoull(token, &used, 16);
      require(used == 16, "trace hexadecimal bits");
      return std::bit_cast<double>(raw);
    };
    row.p.rho = value();
    for (double& v : row.p.v) v = value();
    row.p.p = value();
    for (double& x : row.t) x = value();
    std::string extra;
    require(!(text >> extra), "trace row length");
    rows.push_back(row);
  }
  return rows;
}

bool same_primitive(const Primitive& a, const Primitive& b) {
  return bits(a.rho) == bits(b.rho) && bits(a.p) == bits(b.p) &&
         bits(a.v[0]) == bits(b.v[0]) && bits(a.v[1]) == bits(b.v[1]) &&
         bits(a.v[2]) == bits(b.v[2]);
}

// All matching variants as a list such as "0/2", or NONE.
std::string matches(const std::vector<std::vector<double>>& variants,
                    const double* actual) {
  std::string out;
  for (std::size_t n = 0; n < variants.size(); ++n) {
    bool equal = true;
    for (std::size_t i = 0; i < variants[n].size(); ++i)
      equal = equal && bits(variants[n][i]) == bits(actual[i]);
    if (equal) out += (out.empty() ? "" : "/")+std::to_string(n);
  }
  return out.empty() ? "NONE" : out;
}

struct Tally {
  int count{}, physical{}, root{}, math_eos{}, math_encode{}, inconclusive{};
  int fp_eos[4]{}, fp_encode[4]{}, joint{}, strict{};
};

struct Fixture {
  bool frozen{}, strict{}, representable{}, returned{};
  std::string frozen_label{"-"}, strict_label{"-"}, reference;
  std::map<std::string, std::string> detail;
};

void write_range(std::ostream& stream, const Range& r) {
  stream << ',' << std::hexfloat << rounded(r.lo, MPFR_RNDD) << ','
         << rounded(r.hi, MPFR_RNDU) << std::defaultfloat;
}

void audit(const char* source, const char* input, const char* brackets,
           const char* cpu, const char* cuda, const char* candidate_path,
           const char* fixture_path) {
  const auto stored = read_inputs(input);
  std::vector<State> states;
  for (const Stored& in : stored) states.push_back(prepare(in));
  const auto roots = read_brackets(brackets, states);
  const auto a = read_trace(cpu), b = read_trace(cuda);
  require(!a.empty() && a.size() == b.size() && a.size()%2 == 0, "trace lengths");
  const char* evaluators[4]{"cpu_build_host", "cpu_build_exec",
                            "cuda_build_host", "cuda_build_exec"};
  std::ofstream csv(candidate_path), report(fixture_path);
  require(bool(csv) && bool(report), "open audit outputs");
  csv << "id,label,rho,v0,v1,v2,p,physical,root_lo,root_hi,root,math_eos_lo,"
         "math_eos_hi,math_eos,math_encode_lo,math_encode_hi,math_encode,"
         "worst_component";
  for (const char* e : evaluators)
    csv << ",eos_" << e << ",encode_" << e << ",status_" << e
        << ",traced_variant_" << e << ",frozen_variant_" << e
        << ",encode_variant_" << e;
  csv << ",joint_frozen,joint_strict\n";

  std::map<std::string, Tally> tallies;
  std::map<std::string, int> variants_seen[4];
  std::vector<Fixture> fixtures(fixture_count);
  const char* component[5]{"D", "S0", "S1", "S2", "tau"};
  int unmatched = 0, trace_differs = 0;
  for (std::size_t n = 0; n < a.size(); n += 2) {
    const Row* rows[4]{&a[n], &a[n+1], &b[n], &b[n+1]};
    const int id = rows[0]->id;
    require(id >= 0 && id < fixture_count, "trace fixture id");
    for (int e = 0; e < 4; ++e)
      require(rows[e]->id == id && rows[e]->label == rows[0]->label &&
              rows[e]->space == (e%2 == 0 ? "host" : "exec") &&
              same_primitive(rows[e]->p, rows[0]->p),
              "identical tuple in every evaluator");
    const Primitive& c = rows[0]->p;
    const std::string& label = rows[0]->label;
    const double limit = encode_limit(id);
    const Certified math = certify(c, states[id], roots[id], limit);

    std::vector<std::vector<double>> eos_variants, last_variants, encode_variants;
    for (int variant = 0; variant < 4; ++variant) {
      std::vector<double> t(eos_fields);
      eos_sequence<Soft>(c, stored[id], variant, t.data());
      last_variants.push_back({t.back()});
      eos_variants.push_back(t);
    }
    for (int variant = 0; variant < 32; ++variant) {
      std::vector<double> t(encode_fields);
      encode_sequence<Soft>(c, stored[id], variant, t.data());
      encode_variants.push_back(t);
    }

    Tally& tally = tallies[label];
    ++tally.count;
    tally.physical += math.physical;
    tally.root += math.root_verdict == Verdict::pass;
    tally.math_eos += math.eos_verdict == Verdict::pass;
    tally.math_encode += math.encode_verdict == Verdict::pass;
    tally.inconclusive += math.root_verdict == Verdict::inconclusive ||
                          math.eos_verdict == Verdict::inconclusive ||
                          math.encode_verdict == Verdict::inconclusive;
    csv << id << ',' << label << std::hexfloat << ',' << c.rho << ',' << c.v[0]
        << ',' << c.v[1] << ',' << c.v[2] << ',' << c.p << std::defaultfloat
        << ',' << math.physical;
    write_range(csv, math.root);
    csv << ',' << name(math.root_verdict);
    write_range(csv, math.eos);
    csv << ',' << name(math.eos_verdict);
    write_range(csv, math.encode);
    csv << ',' << name(math.encode_verdict) << ',' << component[math.worst];

    bool eos_all = true, encode_all = true;
    std::ostringstream fp;
    fp << std::setprecision(4);
    for (int e = 0; e < 4; ++e) {
      const auto& t = rows[e]->t;
      const bool eos_pass = t[27] <= eos_limit;
      const bool encode_pass = t[34] == 0.0 && t[33] <= limit;
      eos_all = eos_all && eos_pass;
      encode_all = encode_all && encode_pass;
      tally.fp_eos[e] += eos_pass;
      tally.fp_encode[e] += encode_pass;
      const std::string traced = matches(eos_variants, t.data());
      const std::string frozen = matches(last_variants, t.data()+27);
      const std::string encoded = matches(encode_variants, t.data()+28);
      unmatched += (traced == "NONE")+(frozen == "NONE")+(encoded == "NONE");
      trace_differs += bits(t[26]) != bits(t[27]);
      ++variants_seen[e]["traced:"+traced];
      ++variants_seen[e]["frozen:"+frozen];
      ++variants_seen[e]["encode:"+encoded];
      csv << std::hexfloat << ',' << t[27] << ',' << t[33] << std::defaultfloat
          << ',' << t[34] << ',' << traced << ',' << frozen << ',' << encoded;
      fp << (e ? "/" : "") << t[27];
    }
    const bool joint = math.physical && math.root_verdict == Verdict::pass &&
                       eos_all && encode_all;
    const bool strict = joint && math.eos_verdict == Verdict::pass &&
                        math.encode_verdict == Verdict::pass;
    tally.joint += joint;
    tally.strict += strict;
    csv << ',' << joint << ',' << strict << '\n';

    Fixture& f = fixtures[id];
    const bool returned = label.rfind("prod_", 0) == 0 ||
        label.rfind("dd_", 0) == 0 || label.rfind("filter_", 0) == 0;
    if (joint && !f.frozen) { f.frozen = true; f.frozen_label = label; }
    if (strict && !f.strict) { f.strict = true; f.strict_label = label; }
    f.returned = f.returned || (joint && returned);
    f.representable = f.representable || (math.physical &&
        math.root_verdict == Verdict::pass &&
        math.eos_verdict == Verdict::pass &&
        math.encode_verdict == Verdict::pass);
    std::ostringstream text;
    text << std::setprecision(4) << "root_hi=" << rounded(math.root.hi, MPFR_RNDU)
         << ':' << name(math.root_verdict) << " math_eos_hi="
         << rounded(math.eos.hi, MPFR_RNDU) << ':' << name(math.eos_verdict)
         << " fp_eos=" << fp.str() << ':' << (eos_all ? "PASS" : "FAIL")
         << " math_encode_hi=" << rounded(math.encode.hi, MPFR_RNDU) << ':'
         << name(math.encode_verdict) << " fp_encode="
         << (encode_all ? "PASS" : "FAIL");
    f.detail[label] = text.str();
    if (label == "rounded_lower") {
      std::ostringstream line;
      line << name(math.root_verdict) << ',' << name(math.eos_verdict) << ','
           << (eos_all ? "PASS" : "FAIL") << ',' << name(math.encode_verdict)
           << ',' << (encode_all ? "PASS" : "FAIL");
      f.reference = line.str();
    }
  }

  report << "id,rounded_root,rounded_math_eos,rounded_frozen_fp64_eos,"
            "rounded_math_encode,rounded_fp64_encode,primitive_representable,"
            "existing_method_joint,joint_frozen,frozen_tuple,joint_strict,"
            "strict_tuple,remaining_uncertainty\n";
  int frozen[3]{}, strict[3]{}, returned[3]{}, representable[3]{}, total[3]{};
  std::string open_frozen, open_strict;
  for (int i = 0; i < fixture_count; ++i) {
    const Fixture& f = fixtures[i];
    require(!f.reference.empty(), "rounded reference for every fixture");
    const int group = i < 258 ? 0 : i < 262 ? 1 : 2;
    ++total[group];
    frozen[group] += f.frozen;
    strict[group] += f.strict;
    returned[group] += f.returned;
    representable[group] += f.representable;
    if (!f.frozen) open_frozen += ' '+std::to_string(i);
    if (!f.strict) open_strict += ' '+std::to_string(i);
    report << i << ',' << f.reference << ','
           << (f.representable ? "PROVEN" : "UNRESOLVED") << ','
           << (f.returned ? "YES" : "NO") << ','
           << (f.frozen ? "FEASIBLE" : "UNRESOLVED") << ',' << f.frozen_label
           << ',' << (f.strict ? "FEASIBLE" : "UNRESOLVED") << ','
           << f.strict_label << ','
           << (f.strict ? "NONE_FOR_EXISTENCE" :
               f.frozen ? "MATH_EOS_WITH_FP64_GATES_NOT_FOUND" :
                          "NO_WITNESS_FOUND_NOT_PROVEN_INFEASIBLE") << '\n';
  }
  csv.flush();
  report.flush();
  require(bool(csv) && bool(report), "write audit outputs");

  std::cout << "M7 joint source=" << source << " tuples=" << a.size()/2
            << " emulation_unmatched_groups=" << unmatched
            << " traced_vs_literal_residual_differences=" << trace_differs
            << '\n';
  for (int e = 0; e < 4; ++e) {
    std::cout << "M7 joint source=" << source << " evaluator=" << evaluators[e]
              << " matching_variants";
    for (const auto& [key, count] : variants_seen[e])
      std::cout << ' ' << key << '=' << count;
    std::cout << '\n';
  }
  for (const auto& [label, t] : tallies) {
    std::cout << "M7 joint source=" << source << " candidate=" << label
              << " n=" << t.count << " physical=" << t.physical
              << " root=" << t.root << " math_eos=" << t.math_eos
              << " math_encode=" << t.math_encode
              << " inconclusive=" << t.inconclusive << " fp_eos=";
    for (int e = 0; e < 4; ++e) std::cout << (e ? "/" : "") << t.fp_eos[e];
    std::cout << " fp_encode=";
    for (int e = 0; e < 4; ++e) std::cout << (e ? "/" : "") << t.fp_encode[e];
    std::cout << " joint_frozen=" << t.joint << " joint_strict=" << t.strict
              << '\n';
  }
  const char* groups[3]{"ordinary", "stress", "adversarial"};
  for (int g = 0; g < 3; ++g)
    std::cout << "M7 joint source=" << source << " group=" << groups[g]
              << " fixtures=" << total[g]
              << " representable=" << representable[g]
              << " existing_method_joint=" << returned[g]
              << " joint_frozen=" << frozen[g]
              << " joint_strict=" << strict[g] << '\n';
  std::cout << "M7 joint source=" << source << " unresolved_frozen="
            << (open_frozen.empty() ? " none" : open_frozen) << '\n'
            << "M7 joint source=" << source << " unresolved_strict="
            << (open_strict.empty() ? " none" : open_strict) << '\n';
  for (int i : {258,259,260,261,262,273,283,286,288,290,294,296,308,309,325,
                346,355})
    for (const char* label : {"rounded_lower", "witness_frozen",
                              "witness_strict"}) {
      const auto found = fixtures[i].detail.find(label);
      if (found != fixtures[i].detail.end())
        std::cout << "M7 joint source=" << source << " id=" << i << ' ' << label
                  << ' ' << found->second << '\n';
    }
}

// ---------------------------------------------------------------------------
// Recovery-form comparison (D054): certified errors against published scalings
// ---------------------------------------------------------------------------

struct Worst {
  double value{};
  int id{-1};
  void take(double x, int i) {
    if (id < 0 || x > value) { value = x; id = i; }
  }
};

std::ostream& operator<<(std::ostream& stream, const Worst& w) {
  return stream << w.value << '@' << w.id;
}

struct FormTally {
  int n{}, root{}, eos{}, encode{}, fp_eos[4]{}, fp_encode[4]{};
  int frozen{}, certified{}, inconclusive{};
  Worst root_error, eos_error, encode_error, mass_error;
  Worst root_r12, eos_r12, root_r31, eos_r31;
  std::string root_failures, eos_failures, gate_failures;
};

// eps*(1+z^2/epsilon) [arXiv:2005.01821, section IV.B] and eps*(1+Mach^2)
// [arXiv:2012.11130, equations (19)-(20)] at the certified root.
Scaling scaling(const State& s, const Bracket& b) {
  const Rational Q = s.E+exact(b.lower);
  const double z2 = nearest(Rational(s.M/(Q*Q-s.M)));
  const double rho = rounded_reference(s, b.lower).rho;
  const double gamma = nearest(s.gamma);
  const double epsilon = b.lower/((gamma-1.0)*rho);
  const double h = 1.0+gamma*epsilon;
  const double cs2 = gamma*b.lower/(rho*h);
  const double eps = std::numeric_limits<double>::epsilon();
  return {eps*(1.0+z2/epsilon), eps*(1.0+z2*(1.0-cs2)/cs2)};
}

void compare_forms(const char* source, const char* input, const char* brackets,
                   const char* cpu, const char* cuda, const char* path) {
  const auto stored = read_inputs(input);
  std::vector<State> states;
  for (const Stored& in : stored) states.push_back(prepare(in));
  const auto roots = read_brackets(brackets, states);
  const auto a = read_trace(cpu), b = read_trace(cuda);
  require(!a.empty() && a.size() == b.size() && a.size()%2 == 0, "trace lengths");
  std::vector<Scaling> models;
  int above_r12 = 0, above_r31 = 0;
  std::string ids;
  for (int i = 0; i < fixture_count; ++i) {
    models.push_back(scaling(states[i], roots[i]));
    above_r31 += models[i].r31 > root_limit;
    if (models[i].r12 > root_limit) {
      ++above_r12;
      ids += ' '+std::to_string(i);
    }
  }
  std::cout << std::setprecision(4)
            << "M7 forms source=" << source
            << " model_above_1e-10: r12=" << above_r12 << " r31=" << above_r31
            << " r12_ids=" << (ids.empty() ? " none" : ids) << '\n';

  std::ofstream csv(path);
  require(bool(csv), "open form comparison output");
  csv << std::setprecision(17)
      << "id,label,model_r12,model_r31,physical,root_hi,root,math_eos_hi,"
         "math_eos,math_encode_hi,math_encode,D_error_hi,fp_eos_cpu_host,"
         "fp_eos_openmp,fp_eos_cuda_host,fp_eos_cuda,fp_encode_all,"
         "joint_frozen,joint_certified\n";
  std::map<std::string, FormTally> tallies[2];
  std::map<std::string, std::map<int, Primitive>> by_label;
  for (std::size_t n = 0; n < a.size(); n += 2) {
    const Row* rows[4]{&a[n], &a[n+1], &b[n], &b[n+1]};
    const int id = rows[0]->id;
    require(id >= 0 && id < fixture_count, "trace fixture id");
    for (int e = 0; e < 4; ++e)
      require(rows[e]->id == id && rows[e]->label == rows[0]->label &&
              rows[e]->space == (e%2 == 0 ? "host" : "exec") &&
              same_primitive(rows[e]->p, rows[0]->p),
              "identical tuple in every evaluator");
    const std::string& label = rows[0]->label;
    if (label.rfind("witness_", 0) == 0) continue;
    const Primitive& c = rows[0]->p;
    require(by_label[label].emplace(id, c).second, "unique candidate label");
    const double limit = encode_limit(id);
    const Certified math = certify(c, states[id], roots[id], limit);
    require(math.physical, "exactly physical recovered tuple");
    const double root_hi = rounded(math.root.hi, MPFR_RNDU);
    const double eos_hi = rounded(math.eos.hi, MPFR_RNDU);
    const double encode_hi = rounded(math.encode.hi, MPFR_RNDU);
    const double mass_hi = rounded(math.component[0].hi, MPFR_RNDU);
    FormTally& t = tallies[id < 262 ? 0 : 1][label];
    ++t.n;
    const bool root = math.root_verdict == Verdict::pass;
    const bool eos = math.eos_verdict == Verdict::pass;
    const bool encode = math.encode_verdict == Verdict::pass;
    t.root += root;
    t.eos += eos;
    t.encode += encode;
    t.inconclusive += math.root_verdict == Verdict::inconclusive ||
                      math.eos_verdict == Verdict::inconclusive ||
                      math.encode_verdict == Verdict::inconclusive;
    bool gate = true, fp_encode = true;
    for (int e = 0; e < 4; ++e) {
      const bool eos_pass = rows[e]->t[27] <= eos_limit;
      const bool encode_pass = rows[e]->t[34] == 0.0 && rows[e]->t[33] <= limit;
      t.fp_eos[e] += eos_pass;
      t.fp_encode[e] += encode_pass;
      gate = gate && eos_pass;
      fp_encode = fp_encode && encode_pass;
    }
    t.frozen += root && gate && fp_encode;
    t.certified += root && eos && encode;
    t.root_error.take(root_hi, id);
    t.eos_error.take(eos_hi, id);
    t.encode_error.take(encode_hi, id);
    t.mass_error.take(mass_hi, id);
    t.root_r12.take(root_hi/models[id].r12, id);
    t.eos_r12.take(eos_hi/models[id].r12, id);
    t.root_r31.take(root_hi/models[id].r31, id);
    t.eos_r31.take(eos_hi/models[id].r31, id);
    if (!root) t.root_failures += ' '+std::to_string(id);
    if (!eos) t.eos_failures += ' '+std::to_string(id);
    if (!gate) t.gate_failures += ' '+std::to_string(id);
    csv << id << ',' << label << ',' << models[id].r12 << ',' << models[id].r31
        << ',' << math.physical << ',' << root_hi << ','
        << name(math.root_verdict) << ',' << eos_hi << ','
        << name(math.eos_verdict) << ',' << encode_hi << ','
        << name(math.encode_verdict) << ',' << mass_hi;
    for (const Row* row : rows) csv << ',' << row->t[27];
    csv << ',' << fp_encode << ',' << (root && gate && fp_encode) << ','
        << (root && eos && encode) << '\n';
  }
  csv.flush();
  require(bool(csv), "write form comparison output");

  const char* groups[2]{"original262", "adversarial96"};
  for (int g = 0; g < 2; ++g)
    for (const auto& [label, t] : tallies[g]) {
      const std::string head = std::string("M7 forms source=")+source+
          " group="+groups[g]+" form="+label;
      std::cout << head << " n=" << t.n << " root=" << t.root
                << " math_eos=" << t.eos << " math_encode=" << t.encode
                << " inconclusive=" << t.inconclusive << " fp_eos=";
      for (int e = 0; e < 4; ++e) std::cout << (e ? "/" : "") << t.fp_eos[e];
      std::cout << " fp_encode=";
      for (int e = 0; e < 4; ++e) std::cout << (e ? "/" : "") << t.fp_encode[e];
      std::cout << " joint_frozen=" << t.frozen
                << " joint_certified=" << t.certified
                << " max_root=" << t.root_error << " max_eos=" << t.eos_error
                << " max_encode=" << t.encode_error
                << " max_D=" << t.mass_error
                << " root/r12=" << t.root_r12 << " eos/r12=" << t.eos_r12
                << " root/r31=" << t.root_r31 << " eos/r31=" << t.eos_r31
                << '\n';
      if (!t.root_failures.empty())
        std::cout << head << " root_failures=" << t.root_failures << '\n';
      if (!t.eos_failures.empty())
        std::cout << head << " math_eos_failures=" << t.eos_failures << '\n';
      if (!t.gate_failures.empty())
        std::cout << head << " fp_eos_failures=" << t.gate_failures << '\n';
    }
  for (const auto& [label, values] : by_label) {
    const std::string suffix = "_OpenMP";
    if (label.size() <= suffix.size() ||
        label.compare(label.size()-suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string form = label.substr(0, label.size()-suffix.size());
    const auto other = by_label.find(form+"_Cuda");
    if (other == by_label.end()) continue;
    int both = 0, identical = 0;
    Worst pressure, density;
    for (const auto& [id, x] : values) {
      const auto y = other->second.find(id);
      if (y == other->second.end()) continue;
      ++both;
      identical += same_primitive(x, y->second);
      pressure.take(std::fabs(x.p-y->second.p)/std::max(x.p, y->second.p), id);
      density.take(std::fabs(x.rho-y->second.rho)/
                   std::max(x.rho, y->second.rho), id);
    }
    std::cout << "M7 forms source=" << source << " backends form=" << form
              << " common=" << both << " bit_identical=" << identical
              << " max_relative_p=" << pressure
              << " max_relative_rho=" << density << '\n';
  }
}

// ---------------------------------------------------------------------------
// Held-out validation (D055): predictions are written before any recovery runs
// ---------------------------------------------------------------------------

constexpr int heldout_stratum = 2048;
constexpr int heldout_count = 2*heldout_stratum;
constexpr double heldout_encode_limit = 1e-6;
constexpr double heldout_factor = 100.0;

// Adjacent binary64 bracket of the unique positive root by exact signs.
bool find_bracket(const State& s, Bracket& b) {
  if (root_sign(s, Rational(0)) >= 0) return false;
  double high = nearest(s.E);
  for (int i = 0; root_sign(s, exact(high)) < 0; ++i) {
    require(i < 64, "root upper bound");
    high *= 2.0;
  }
  std::uint64_t below = 0, above = bits(high);
  while (above-below > 1) {
    const std::uint64_t middle = below+(above-below)/2;
    if (root_sign(s, exact(std::bit_cast<double>(middle))) < 0) below = middle;
    else above = middle;
  }
  b = {std::bit_cast<double>(below), std::bit_cast<double>(above)};
  require(b.lower > 0.0, "positive lower bracket");
  return true;
}

Prediction predict_error(const State& s, const Bracket& b) {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const Rational p = exact(b.lower), Q = s.E+p, k = (s.gamma-1)/s.gamma;
  const Rational v2 = s.M/(Q*Q), tau = s.E-s.D;
  const Rational root = sqrt_range(Rational(1-v2)).lo;
  Prediction out{};
  const double z2 = nearest(Rational(s.M/(Q*Q-s.M)));
  out.z = std::sqrt(z2);
  out.r12 = scaling(s, b).r12;
  const double gamma = nearest(s.gamma), rho = nearest(Rational(s.D*root));
  const double cs2 = gamma*b.lower/(rho+gamma*b.lower/(gamma-1.0));
  out.literature = out.r12+eps*gamma*z2/(1.0-nearest(v2)*cs2);

  const Rational ratio = s.D*s.M/(Q*Q*Q*root);
  const Rational by_tau = k*(ratio-1-v2), by_D = by_tau+k*root;
  const Rational by_M = k*(1/Q-s.D/(2*Q*Q*root)), by_p = 1+by_tau;
  require(sgn(by_p) > 0, "monotonic pressure root");
  Rational momentum = 0, geometry = 0;
  for (int i = 0; i < 3; ++i) {
    momentum += magnitude(Rational(s.conserved[i+1]*s.raised[i]/s.sg));
    for (int j = 0; j < 3; ++j)
      geometry += magnitude(Rational(s.raised[i]*s.g[i][j]*s.raised[j]));
  }
  const Rational change = magnitude(by_D)*s.D+magnitude(by_tau)*magnitude(tau)+
                          magnitude(by_M)*(2*momentum+geometry);
  out.condition = eps*nearest(Rational(1+change/(p*by_p)));
  out.energy = eps*nearest(Rational(1+(change+magnitude(by_tau)*s.E)/(p*by_p)));
  return out;
}

// P(X>=successes) for X~Binomial(n,1/2): the one-sided exact McNemar p-value.
double binomial_tail(int n, int successes) {
  double sum = 0.0;
  for (int k = n; k >= successes; --k)
    sum += std::exp(std::lgamma(n+1.0)-std::lgamma(k+1.0)-std::lgamma(n-k+1.0)-
                    n*std::log(2.0));
  return std::min(sum, 1.0);
}

void predict(const char* input, const char* path) {
  const auto stored = read_inputs(input, heldout_count);
  std::vector<std::string> lines(heldout_count), errors(heldout_count);
  std::vector<int> valid(heldout_count, 0);
  std::vector<Prediction> all(heldout_count);
  const bool thread_safe = mpfr_buildopt_tls_p() != 0;
#pragma omp parallel for schedule(dynamic, 16) if(thread_safe)
  for (int i = 0; i < heldout_count; ++i) {
    try {
      const State s = prepare(stored[i]);
      Bracket b{};
      if (!find_bracket(s, b)) continue;
      all[i] = predict_error(s, b);
      std::ostringstream line;
      line << i << std::hexfloat << ' ' << b.lower << ' ' << b.upper << ' '
           << all[i].z << ' ' << all[i].r12 << ' ' << all[i].literature << ' '
           << all[i].condition << '\n';
      lines[i] = line.str();
      valid[i] = 1;
    } catch (const std::exception& error) {
      errors[i] = error.what();
    }
  }
  std::ofstream stream(path);
  require(bool(stream), "open prediction output");
  int usable = 0;
  std::string excluded;
  int low[2]{}, middle[2]{}, high[2]{};
  for (int i = 0; i < heldout_count; ++i) {
    require(errors[i].empty(), "held-out state "+std::to_string(i)+": "+errors[i]);
    if (!valid[i]) {
      excluded += ' '+std::to_string(i);
      continue;
    }
    ++usable;
    stream << lines[i];
    const double values[2]{all[i].literature, all[i].condition};
    for (int n = 0; n < 2; ++n)
      ++(values[n] <= 1e-10 ? low[n] : values[n] > 1e-9 ? high[n] : middle[n]);
  }
  stream.flush();
  require(bool(stream), "write prediction output");
  std::cout << "M7 heldout predict states=" << heldout_count << " usable="
            << usable << " no_positive_root=" << (excluded.empty() ? " none" : excluded)
            << '\n';
  const char* names[2]{"lit", "cond"};
  for (int n = 0; n < 2; ++n)
    std::cout << "M7 heldout predict predictor=" << names[n] << " at_most_1e-10="
              << low[n] << " between=" << middle[n] << " above_1e-9=" << high[n]
              << '\n';
}

struct Score {
  bool pass{}, root{}, eos{}, encode{}, inconclusive{}, returned{};
  double error{std::numeric_limits<double>::infinity()};
};

Score score(const Primitive& c, const State& s, const Bracket& b) {
  const Certified math = certify(c, s, b, heldout_encode_limit);
  Score out{};
  if (!math.physical) return out;
  out.returned = true;
  out.root = math.root_verdict == Verdict::pass;
  out.eos = math.eos_verdict == Verdict::pass;
  out.encode = math.encode_verdict == Verdict::pass;
  out.inconclusive = math.root_verdict == Verdict::inconclusive ||
                     math.eos_verdict == Verdict::inconclusive ||
                     math.encode_verdict == Verdict::inconclusive;
  out.pass = out.root && out.eos && out.encode;
  out.error = std::max(rounded(math.root.hi, MPFR_RNDU),
                       rounded(math.eos.hi, MPFR_RNDU));
  return out;
}

void validate_heldout(const char* input, const char* predictions,
                      const char* openmp, const char* cuda, const char* path) {
  const std::vector<std::string> methods{"prod", "dd", "tau_inv", "tau_cov",
                                         "master_inv", "master_cov", "rounded"};
  const int method_count = static_cast<int>(methods.size()), rounded_index = 6;
  const auto stored = read_inputs(input, heldout_count);
  std::vector<int> usable(heldout_count, 0);
  std::vector<Bracket> roots(heldout_count);
  std::vector<Prediction> models(heldout_count);
  {
    std::ifstream stream(predictions);
    require(bool(stream), "open predictions");
    int id = -1;
    while (stream >> id) {
      require(id >= 0 && id < heldout_count && !usable[id], "prediction id");
      usable[id] = 1;
      roots[id].lower = read_hex(stream);
      roots[id].upper = read_hex(stream);
      models[id].z = read_hex(stream);
      models[id].r12 = read_hex(stream);
      models[id].literature = read_hex(stream);
      models[id].condition = read_hex(stream);
    }
    require(stream.eof(), "prediction file format");
  }
  // recovered[method][backend][id]
  std::vector<std::map<int, Primitive>> recovered(2*method_count);
  const char* paths[2]{openmp, cuda};
  const char* suffix[2]{"_OpenMP", "_Cuda"};
  for (int e = 0; e < 2; ++e)
    for (const Labelled& row : read_candidates(paths[e], heldout_count)) {
      int found = -1;
      for (int m = 0; m < rounded_index; ++m)
        if (row.label == methods[m]+suffix[e]) found = m;
      require(found >= 0, "recovery label "+row.label);
      require(recovered[2*found+e].emplace(row.id, row.p).second,
              "unique recovery row");
    }
  for (int m = 0; m < 2*rounded_index; ++m)
    require(!recovered[m].empty(), "every method on every backend");

  // Combined over backends: larger error, and every criterion on both.
  std::vector<std::vector<Score>> scores(heldout_count,
                                         std::vector<Score>(method_count));
  std::vector<std::string> errors(heldout_count);
  const bool thread_safe = mpfr_buildopt_tls_p() != 0;
#pragma omp parallel for schedule(dynamic, 16) if(thread_safe)
  for (int i = 0; i < heldout_count; ++i) {
    if (!usable[i]) continue;
    try {
      const State s = prepare(stored[i]);
      require(bits(roots[i].upper) == bits(roots[i].lower)+1 &&
              root_sign(s, exact(roots[i].lower)) < 0 &&
              root_sign(s, exact(roots[i].upper)) >= 0, "exact bracket signs");
      for (int m = 0; m < rounded_index; ++m) {
        Score both[2];
        for (int e = 0; e < 2; ++e) {
          const auto row = recovered[2*m+e].find(i);
          if (row != recovered[2*m+e].end())
            both[e] = score(row->second, s, roots[i]);
        }
        Score& out = scores[i][m];
        out.returned = both[0].returned && both[1].returned;
        out.root = both[0].root && both[1].root;
        out.eos = both[0].eos && both[1].eos;
        out.encode = both[0].encode && both[1].encode;
        out.pass = both[0].pass && both[1].pass;
        out.inconclusive = both[0].inconclusive || both[1].inconclusive;
        out.error = std::max(both[0].error, both[1].error);
      }
      scores[i][rounded_index] =
          score(rounded_reference(s, roots[i].lower), s, roots[i]);
    } catch (const std::exception& error) {
      errors[i] = error.what();
    }
  }

  std::ofstream csv(path);
  require(bool(csv), "open validation output");
  csv << std::setprecision(17) << "id,stratum,z,r12,lit,cond";
  for (const auto& m : methods) csv << ',' << m << "_error," << m << "_pass";
  csv << '\n';
  for (int i = 0; i < heldout_count; ++i) {
    require(errors[i].empty(), "held-out state "+std::to_string(i)+": "+errors[i]);
    if (!usable[i]) continue;
    csv << i << ',' << (i < heldout_stratum ? 'A' : 'B') << ',' << models[i].z
        << ',' << models[i].r12 << ',' << models[i].literature << ','
        << models[i].condition;
    for (const Score& x : scores[i]) csv << ',' << x.error << ',' << x.pass;
    csv << '\n';
  }
  csv.flush();
  require(bool(csv), "write validation output");

  std::cout << std::setprecision(4);
  const char* strata[3]{"A", "B", "all"};
  const char* names[2]{"lit", "cond"};
  for (int g = 0; g < 3; ++g)
    for (int m = 0; m < method_count; ++m) {
      int n = 0, returned = 0, root = 0, eos = 0, encode = 0, pass = 0;
      int inconclusive = 0;
      Worst error, ratio[2];
      int count[2][3]{}, fails[2][3]{};
      for (int i = 0; i < heldout_count; ++i) {
        if (!usable[i] || (g < 2 && (i < heldout_stratum) != (g == 0))) continue;
        const Score& x = scores[i][m];
        ++n;
        returned += x.returned;
        root += x.root;
        eos += x.eos;
        encode += x.encode;
        pass += x.pass;
        inconclusive += x.inconclusive;
        error.take(x.error, i);
        const double value[2]{models[i].literature, models[i].condition};
        for (int k = 0; k < 2; ++k) {
          const int bin = value[k] <= 1e-10 ? 0 : value[k] > 1e-9 ? 2 : 1;
          ++count[k][bin];
          fails[k][bin] += !x.pass;
          ratio[k].take(x.error/value[k], i);
        }
      }
      std::cout << "M7 heldout stratum=" << strata[g] << " method=" << methods[m]
                << " n=" << n << " returned=" << returned << " pass=" << pass
                << " root=" << root << " eos=" << eos << " encode=" << encode
                << " inconclusive=" << inconclusive << " max_error=" << error;
      for (int k = 0; k < 2; ++k)
        std::cout << ' ' << names[k] << "_fail_low/mid/high=" << fails[k][0]
                  << ':' << count[k][0] << '/' << fails[k][1] << ':'
                  << count[k][1] << '/' << fails[k][2] << ':' << count[k][2]
                  << " max_error/" << names[k] << '=' << ratio[k];
      std::cout << '\n';
    }

  // Predeclared hypotheses for tau_cov.
  constexpr int subject = 3, production = 0;
  for (int k = 0; k < 2; ++k) {
    int low = 0, low_fail = 0, high = 0, high_fail = 0, exceed = 0, missing = 0;
    Worst ratio;
    for (int i = 0; i < heldout_count; ++i) {
      if (!usable[i]) continue;
      const Score& x = scores[i][subject];
      const double value = k == 0 ? models[i].literature : models[i].condition;
      missing += !x.returned;
      if (x.returned) ratio.take(x.error/value, i);
      exceed += x.returned && x.error > heldout_factor*value;
      if (value <= 1e-10) { ++low; low_fail += !x.pass; }
      if (value > 1e-9) { ++high; high_fail += !x.pass; }
    }
    std::cout << "M7 heldout H1 predictor=" << names[k] << " verdict="
              << (exceed == 0 && missing == 0 ? "SUPPORTED" : "REJECTED")
              << " exceed_100x=" << exceed << " not_returned=" << missing
              << " max_error/prediction=" << ratio << '\n';
    const char* verdict = low == 0 || high == 0 ? "NOT_EVALUABLE" :
        100*low_fail <= low && 100*high_fail >= 80*high ? "SUPPORTED" : "REJECTED";
    std::cout << "M7 heldout H2 predictor=" << names[k] << " verdict=" << verdict
              << " fail_when_at_most_1e-10=" << low_fail << '/' << low
              << " fail_when_above_1e-9=" << high_fail << '/' << high << '\n';
  }
  int only_subject = 0, only_production = 0;
  for (int i = 0; i < heldout_count; ++i) {
    if (!usable[i]) continue;
    only_subject += scores[i][subject].pass && !scores[i][production].pass;
    only_production += !scores[i][subject].pass && scores[i][production].pass;
  }
  const double p_value = binomial_tail(only_subject+only_production, only_subject);
  std::cout << "M7 heldout H3 verdict="
            << (only_subject > only_production && p_value < 0.01 ? "SUPPORTED"
                                                               : "REJECTED")
            << " only_tau_cov=" << only_subject << " only_production="
            << only_production << " mcnemar_p=" << p_value << '\n';
}

// ---------------------------------------------------------------------------
// Cause of avoidable production error (D056)
// ---------------------------------------------------------------------------

void find_cause(const char* sample, const char* input, const char* openmp,
                const char* cuda, const char* path) {
  const std::vector<std::string> methods{"prod", "tau_inv", "replica", "unscaled",
      "exact_sum", "regrouped", "regrouped_unscaled", "lost_tau"};
  constexpr int production = 0, replica = 2, regrouped = 5, lost_tau = 7;
  const int method_count = static_cast<int>(methods.size());
  const auto stored = read_inputs(input, heldout_count);
  std::vector<std::map<int, Primitive>> recovered(2*method_count);
  const char* paths[2]{openmp, cuda};
  const char* suffix[2]{"_OpenMP", "_Cuda"};
  for (int e = 0; e < 2; ++e)
    for (const Labelled& row : read_candidates(paths[e], heldout_count)) {
      int found = -1;
      for (int m = 0; m < method_count; ++m)
        if (row.label == methods[m]+suffix[e]) found = m;
      require(found >= 0, "ablation label "+row.label);
      require(recovered[2*found+e].emplace(row.id, row.p).second,
              "unique ablation row");
    }

  bool valid = true;
  for (int e = 0; e < 2; ++e) {
    const auto& a = recovered[2*production+e];
    const auto& b = recovered[2*replica+e];
    int identical = 0;
    for (const auto& [id, p] : a) {
      const auto other = b.find(id);
      identical += other != b.end() && same_primitive(p, other->second);
    }
    const bool same = !a.empty() && a.size() == b.size() &&
                      identical == static_cast<int>(a.size());
    valid = valid && same;
    std::cout << "M7 cause sample=" << sample << " replica" << suffix[e]
              << " bit_identical=" << identical << '/' << a.size()
              << " verdict=" << (same ? "VALID" : "INVALID") << '\n';
  }

  std::vector<int> usable(heldout_count, 0);
  std::vector<Prediction> models(heldout_count);
  std::vector<std::vector<Score>> scores(heldout_count,
                                         std::vector<Score>(method_count));
  std::vector<std::string> errors(heldout_count);
  const bool thread_safe = mpfr_buildopt_tls_p() != 0;
#pragma omp parallel for schedule(dynamic, 16) if(thread_safe)
  for (int i = 0; i < heldout_count; ++i) {
    try {
      const State s = prepare(stored[i]);
      Bracket root{};
      if (!find_bracket(s, root)) continue;
      models[i] = predict_error(s, root);
      usable[i] = 1;
      for (int m = 0; m < method_count; ++m) {
        Score both[2];
        for (int e = 0; e < 2; ++e) {
          const auto row = recovered[2*m+e].find(i);
          if (row != recovered[2*m+e].end())
            both[e] = score(row->second, s, root);
        }
        Score& out = scores[i][m];
        out.returned = both[0].returned && both[1].returned;
        out.pass = both[0].pass && both[1].pass;
        out.inconclusive = both[0].inconclusive || both[1].inconclusive;
        out.error = std::max(both[0].error, both[1].error);
      }
    } catch (const std::exception& error) {
      errors[i] = error.what();
    }
  }

  std::ofstream csv(path);
  require(bool(csv), "open cause output");
  csv << std::setprecision(17) << "id,stratum,z,cond,energy";
  for (const auto& m : methods) csv << ',' << m << "_error," << m << "_pass";
  csv << '\n';
  int states = 0, safe = 0, avoidable = 0, exposed = 0;
  int exceed = 0, not_returned = 0;
  Worst production_ratio;
  std::vector<int> pass(method_count), safe_fail(method_count);
  std::vector<int> cured(method_count), exposed_fail(method_count);
  std::vector<int> returned(method_count), inconclusive(method_count);
  std::vector<Worst> by_condition(method_count), by_energy(method_count);
  for (int i = 0; i < heldout_count; ++i) {
    require(errors[i].empty(), "ablation state "+std::to_string(i)+": "+errors[i]);
    if (!usable[i]) continue;
    ++states;
    const Prediction& model = models[i];
    const Score& p = scores[i][production];
    const bool is_safe = model.condition <= 1e-10;
    const bool is_avoidable = is_safe && !p.pass;
    const bool is_exposed = is_safe && model.energy > 1e-8;
    safe += is_safe;
    avoidable += is_avoidable;
    exposed += is_exposed;
    not_returned += !p.returned;
    if (p.returned) production_ratio.take(p.error/model.energy, i);
    exceed += p.returned && p.error > heldout_factor*model.energy;
    csv << i << ',' << (i < heldout_stratum ? 'A' : 'B') << ',' << model.z << ','
        << model.condition << ',' << model.energy;
    for (int m = 0; m < method_count; ++m) {
      const Score& x = scores[i][m];
      pass[m] += x.pass;
      returned[m] += x.returned;
      inconclusive[m] += x.inconclusive;
      safe_fail[m] += is_safe && !x.pass;
      cured[m] += is_avoidable && x.pass;
      exposed_fail[m] += is_exposed && !x.pass;
      by_condition[m].take(x.error/model.condition, i);
      by_energy[m].take(x.error/model.energy, i);
      csv << ',' << x.error << ',' << x.pass;
    }
    csv << '\n';
  }
  csv.flush();
  require(bool(csv), "write cause output");

  std::cout << std::setprecision(4) << "M7 cause sample=" << sample
            << " states=" << states << " cond_at_most_1e-10=" << safe
            << " avoidable_failures=" << avoidable
            << " exposed_energy_above_1e-8=" << exposed << '\n';
  for (int m = 0; m < method_count; ++m)
    std::cout << "M7 cause sample=" << sample << " method=" << methods[m]
              << " returned=" << returned[m] << " pass=" << pass[m]
              << " inconclusive=" << inconclusive[m]
              << " fail_when_cond_safe=" << safe_fail[m] << '/' << safe
              << " passes_avoidable=" << cured[m] << '/' << avoidable
              << " fails_exposed=" << exposed_fail[m] << '/' << exposed
              << " max_error/cond=" << by_condition[m]
              << " max_error/energy=" << by_energy[m] << '\n';
  const auto verdict = [valid](bool evaluable, bool supported) {
    return !valid ? "INVALID_REPLICA" : !evaluable ? "NOT_EVALUABLE" :
           supported ? "SUPPORTED" : "REJECTED";
  };
  std::cout << "M7 cause sample=" << sample << " K1 verdict="
            << verdict(states > 0, exceed == 0 && not_returned == 0)
            << " exceed_100x=" << exceed << " not_returned=" << not_returned
            << " max_error/energy=" << production_ratio << '\n'
            << "M7 cause sample=" << sample << " K2 verdict="
            << verdict(avoidable > 0, 100*cured[regrouped] >= 99*avoidable)
            << " regrouped_passes=" << cured[regrouped] << '/' << avoidable << '\n'
            << "M7 cause sample=" << sample << " K3 verdict="
            << verdict(exposed > 0, 100*exposed_fail[lost_tau] >= 80*exposed)
            << " lost_tau_fails=" << exposed_fail[lost_tau] << '/' << exposed
            << '\n';
}

// ---------------------------------------------------------------------------
// Conditioning-aware limit applied to existing recoveries (D058)
// ---------------------------------------------------------------------------

constexpr double conditioned_factor = 10.0;

// The frozen limit applies wherever first-order conditioning allows it.
double conditioned_limit(double condition) {
  return condition <= root_limit ? root_limit : conditioned_factor*condition;
}

struct Conditioned {
  bool returned{}, frozen{}, rule_root{}, rule_both{}, encode{};
  double root{std::numeric_limits<double>::infinity()};
  double eos{std::numeric_limits<double>::infinity()};
};

Conditioned judge(const Primitive& c, const State& s, const Bracket& b,
                  double limit, double encoding) {
  const Certified math = certify(c, s, b, encoding);
  Conditioned out{};
  if (!math.physical) return out;
  out.returned = true;
  out.encode = math.encode_verdict == Verdict::pass;
  const bool root = classify(math.root, limit) == Verdict::pass;
  const bool eos_fixed = math.eos_verdict == Verdict::pass;
  out.frozen = math.root_verdict == Verdict::pass && eos_fixed && out.encode;
  out.rule_root = root && eos_fixed && out.encode;
  out.rule_both = root && classify(math.eos, limit) == Verdict::pass && out.encode;
  out.root = rounded(math.root.hi, MPFR_RNDU);
  out.eos = rounded(math.eos.hi, MPFR_RNDU);
  return out;
}

void apply_conditioning(const std::string& dataset, const std::string& kind,
                        const char* input, const char* openmp, const char* cuda,
                        const char* path) {
  require(kind == "fixtures" || kind == "sample", "dataset kind");
  const bool fixtures = kind == "fixtures";
  const int count = fixtures ? fixture_count : heldout_count;
  const std::vector<std::string> methods{"prod", "regrouped",
      "regrouped_unscaled", "tau_inv", "rounded"};
  constexpr int production = 0, regrouped = 1, rounded_index = 4;
  const int method_count = static_cast<int>(methods.size());
  const auto stored = read_inputs(input, count);
  std::vector<std::map<int, Primitive>> recovered(2*rounded_index);
  const char* paths[2]{openmp, cuda};
  const char* suffix[2]{"_OpenMP", "_Cuda"};
  for (int e = 0; e < 2; ++e)
    for (const Labelled& row : read_candidates(paths[e], count))
      for (int m = 0; m < rounded_index; ++m)
        if (row.label == methods[m]+suffix[e])
          require(recovered[2*m+e].emplace(row.id, row.p).second,
                  "unique recovery row");
  for (const auto& rows : recovered)
    require(!rows.empty(), "every method on every backend");

  std::vector<int> usable(count, 0);
  std::vector<Prediction> models(count);
  std::vector<std::vector<Conditioned>> results(
      count, std::vector<Conditioned>(method_count));
  std::vector<std::string> errors(count);
  const bool thread_safe = mpfr_buildopt_tls_p() != 0;
#pragma omp parallel for schedule(dynamic, 8) if(thread_safe)
  for (int i = 0; i < count; ++i) {
    try {
      const State s = prepare(stored[i]);
      Bracket root{};
      if (!find_bracket(s, root)) {
        require(!fixtures, "fixture without a positive root");
        continue;
      }
      models[i] = predict_error(s, root);
      require(std::isfinite(models[i].condition) && models[i].condition > 0.0 &&
              std::isfinite(models[i].literature) && models[i].literature > 0.0,
              "finite positive predictors");
      usable[i] = 1;
      const double limit = conditioned_limit(models[i].condition);
      const double encoding = fixtures ? encode_limit(i) : heldout_encode_limit;
      for (int m = 0; m < rounded_index; ++m) {
        Conditioned both[2];
        for (int e = 0; e < 2; ++e) {
          const auto row = recovered[2*m+e].find(i);
          if (row != recovered[2*m+e].end())
            both[e] = judge(row->second, s, root, limit, encoding);
        }
        Conditioned& out = results[i][m];
        out.returned = both[0].returned && both[1].returned;
        out.encode = both[0].encode && both[1].encode;
        out.frozen = both[0].frozen && both[1].frozen;
        out.rule_root = both[0].rule_root && both[1].rule_root;
        out.rule_both = both[0].rule_both && both[1].rule_both;
        out.root = std::max(both[0].root, both[1].root);
        out.eos = std::max(both[0].eos, both[1].eos);
      }
      results[i][rounded_index] = judge(rounded_reference(s, root.lower), s,
                                        root, limit, encoding);
    } catch (const std::exception& error) {
      errors[i] = error.what();
    }
  }

  std::ofstream csv(path);
  require(bool(csv), "open conditioning output");
  csv << std::setprecision(17) << "id,z,r12,lit,cond,limit";
  for (const auto& m : methods)
    csv << ',' << m << "_root," << m << "_eos," << m << "_encode," << m
        << "_frozen," << m << "_rule_root," << m << "_rule_both";
  csv << '\n';
  int states = 0, low = 0, near = 0;
  for (int i = 0; i < count; ++i) {
    require(errors[i].empty(), dataset+" state "+std::to_string(i)+": "+errors[i]);
    if (!usable[i]) continue;
    const Prediction& model = models[i];
    ++states;
    low += model.condition <= root_limit;
    near += model.condition > 0.9*root_limit && model.condition < 1.1*root_limit;
    csv << i << ',' << model.z << ',' << model.r12 << ',' << model.literature
        << ',' << model.condition << ',' << conditioned_limit(model.condition);
    for (const Conditioned& x : results[i])
      csv << ',' << x.root << ',' << x.eos << ',' << x.encode << ',' << x.frozen
          << ',' << x.rule_root << ',' << x.rule_both;
    csv << '\n';
  }
  csv.flush();
  require(bool(csv), "write conditioning output");
  require(states > 0, "usable states");

  std::cout << std::setprecision(6) << "M7 conditioning dataset=" << dataset
            << " states=" << states << " cond_at_most_1e-10=" << low
            << " cond_above=" << states-low << " within_10pct_of_boundary="
            << near << '\n';
  int low_fail[5]{}, high_root_fail[5]{}, high_both_fail[5]{};
  Worst by_literature[5];
  for (int m = 0; m < method_count; ++m) {
    int returned = 0, frozen = 0, rule_root = 0, rule_both = 0;
    Worst by_condition;
    std::string low_ids, high_root_ids, high_both_ids;
    for (int i = 0; i < count; ++i) {
      if (!usable[i]) continue;
      const Conditioned& x = results[i][m];
      returned += x.returned;
      frozen += x.frozen;
      rule_root += x.rule_root;
      rule_both += x.rule_both;
      const double error = std::max(x.root, x.eos);
      by_condition.take(error/models[i].condition, i);
      by_literature[m].take(error/models[i].literature, i);
      const std::string id = ' '+std::to_string(i);
      if (models[i].condition <= root_limit) {
        if (!x.frozen) { ++low_fail[m]; low_ids += id; }
      } else {
        if (!x.rule_root) { ++high_root_fail[m]; high_root_ids += id; }
        if (!x.rule_both) { ++high_both_fail[m]; high_both_ids += id; }
      }
    }
    std::cout << "M7 conditioning dataset=" << dataset << " method=" << methods[m]
              << " returned=" << returned << " frozen_pass=" << frozen
              << " rule_root_pass=" << rule_root << " rule_both_pass=" << rule_both
              << " low_fail=" << low_fail[m] << '/' << low << " high_root_fail="
              << high_root_fail[m] << '/' << states-low << " high_both_fail="
              << high_both_fail[m] << '/' << states-low << " max_error/cond="
              << by_condition << " max_error/lit=" << by_literature[m];
    if (fixtures)
      std::cout << " low_fail_ids=[" << low_ids << " ] high_root_fail_ids=["
                << high_root_ids << " ] high_both_fail_ids=[" << high_both_ids
                << " ]";
    std::cout << '\n';
  }

  if (fixtures)
    for (int i = 0; i < count; ++i) {
      if (i != 260 && i != 322 && results[i][regrouped].frozen) continue;
      const Conditioned& x = results[i][regrouped];
      std::cout << "M7 conditioning dataset=" << dataset << " fixture=" << i
                << " cond=" << models[i].condition << " lit="
                << models[i].literature << " limit="
                << conditioned_limit(models[i].condition) << " regrouped_root="
                << x.root << " regrouped_eos=" << x.eos << " encode=" << x.encode
                << " frozen=" << x.frozen << " rule_root=" << x.rule_root
                << " rule_both=" << x.rule_both << " production_root="
                << results[i][production].root << " production_eos="
                << results[i][production].eos << '\n';
    }

  const auto report = [&](const char* criterion, bool evaluable, bool holds) {
    std::cout << "M7 conditioning dataset=" << dataset << ' ' << criterion
              << " verdict=" << (!evaluable ? "NOT_EVALUABLE" :
                                 holds ? "SUPPORTED" : "REJECTED") << '\n';
  };
  report("C1", low > 0, low_fail[regrouped] == 0);
  report("C2_root", states > low, high_root_fail[regrouped] == 0);
  report("C2_both", states > low, high_both_fail[regrouped] == 0);
  report("C3", low > 0, low_fail[production] > 0);
  report("C4", true, by_literature[regrouped].value <= conditioned_factor);
}

// ---------------------------------------------------------------------------
// Certified Stage A EOS gate (D061)
// ---------------------------------------------------------------------------

constexpr int gate_count = 262;

// Judges the tuples named `subject`: every fixture must be returned once and
// have a certified upper bound of R_EOS at most 1e-10. The literal binary64
// residual, root and re-encoding errors are reported only.
bool eos_gate(const std::string& backend, const char* input, const char* tuples,
              const std::string& subject) {
  const auto stored = read_inputs(input, gate_count);
  std::map<int, Primitive> returned;
  for (const Labelled& row : read_candidates(tuples, gate_count))
    if (row.label == subject)
      require(returned.emplace(row.id, row.p).second, "unique returned tuple");
  const std::string head = "M7 eos_gate backend="+backend+" tuples="+subject;
  int pass = 0, fail = 0, inconclusive = 0, missing = 0, literal_fail = 0;
  int encode_fail = 0, root_above = 0;
  double worst = 0.0;
  int worst_id = -1;
  std::string disagreements;
  for (int i = 0; i < gate_count; ++i) {
    const auto row = returned.find(i);
    if (row == returned.end()) {
      ++missing;
      continue;
    }
    const State s = prepare(stored[i]);
    Bracket root{};
    require(find_bracket(s, root), "positive pressure root");
    const Certified c = certify(row->second, s, root, encode_limit(i));
    double literal = 0.0;
    bool literal_pass = true;
    for (int variant = 0; variant < 4; ++variant) {
      double t[eos_fields];
      eos_sequence<Native>(row->second, stored[i], variant, t);
      literal_pass = literal_pass && t[26] <= eos_limit;
      literal = std::max(literal, t[26]);
    }
    const Verdict verdict = c.physical ? c.eos_verdict : Verdict::fail;
    pass += verdict == Verdict::pass;
    fail += verdict == Verdict::fail;
    inconclusive += verdict == Verdict::inconclusive;
    literal_fail += !literal_pass;
    encode_fail += !c.physical || c.encode_verdict != Verdict::pass;
    root_above += !c.physical || c.root_verdict != Verdict::pass;
    if ((verdict == Verdict::pass) != literal_pass)
      disagreements += " "+std::to_string(i);
    if (!c.physical) {
      std::cout << head << " fixture=" << i << " physical=NO\n";
      continue;
    }
    const double eos = rounded(c.eos.hi, MPFR_RNDU);
    if (worst_id < 0 || eos > worst) {
      worst = eos;
      worst_id = i;
    }
    if (i >= 258 || verdict != Verdict::pass || !literal_pass)
      std::cout << head << " fixture=" << i << std::setprecision(6)
                << " certified_eos=" << eos << " verdict=" << name(verdict)
                << " literal_eos=" << literal << " root="
                << rounded(c.root.hi, MPFR_RNDU) << " reencode="
                << rounded(c.encode.hi, MPFR_RNDU) << '\n';
  }
  const bool accepted = pass == gate_count;
  std::cout << head << " fixtures=" << gate_count << " limit=1e-10 pass=" << pass
            << " fail=" << fail << " inconclusive=" << inconclusive
            << " missing=" << missing << " max_certified_eos=" << worst << '@'
            << worst_id << " reported_only: literal_above=" << literal_fail
            << " root_above_1e-10=" << root_above << " reencode_above="
            << encode_fail << " disagreements=[" << disagreements << " ]"
            << " GATE=" << (accepted ? "PASS" : "FAIL") << '\n';
  return accepted;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::setlocale(LC_NUMERIC, "C");
    require(std::string(mpfr_get_version()) == MPFR_VERSION_STRING,
            "MPFR header/runtime version mismatch");
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "self-test" && argc == 2) {
      self_test();
      std::cout << "M7 joint self_test=PASS mpfr=" << mpfr_get_version() << '\n';
    } else if (mode == "eos-gate" && argc == 6) {
      if (!eos_gate(argv[2], argv[3], argv[4], argv[5])) return 3;
    } else if (mode == "generate" && argc == 8) {
      generate(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    } else if (mode == "audit" && argc == 9) {
      audit(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], argv[8]);
    } else if (mode == "forms" && argc == 8) {
      compare_forms(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    } else if (mode == "predict" && argc == 4) {
      predict(argv[2], argv[3]);
    } else if (mode == "cause" && argc == 7) {
      find_cause(argv[2], argv[3], argv[4], argv[5], argv[6]);
    } else if (mode == "conditioning" && argc == 8) {
      apply_conditioning(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    } else if (mode == "validate" && argc == 7) {
      validate_heldout(argv[2], argv[3], argv[4], argv[5], argv[6]);
    } else {
      throw std::runtime_error(
          "usage: self-test | eos-gate BACKEND STATES TUPLES LABEL | conditioning DATASET fixtures|sample INPUT "
          "OPENMP_RECOVERED CUDA_RECOVERED CSV | cause SAMPLE INPUT OPENMP_RECOVERED "
          "CUDA_RECOVERED CSV | predict INPUT PREDICTIONS | validate INPUT "
          "PREDICTIONS OPENMP_RECOVERED CUDA_RECOVERED CSV | forms SOURCE INPUT BRACKETS CPU_TRACE CUDA_TRACE "
          "CSV | generate INPUT BRACKETS CPU_RECOVERED "
          "CUDA_RECOVERED CANDIDATES SEARCH_CSV | audit SOURCE INPUT BRACKETS "
          "CPU_TRACE CUDA_TRACE CANDIDATE_CSV FIXTURE_CSV");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "M7 joint ERROR: " << error.what() << '\n';
    return 1;
  }
}
