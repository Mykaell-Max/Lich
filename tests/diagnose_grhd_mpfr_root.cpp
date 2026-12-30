// Diagnostic only: exact-rational pressure-root signs and independently rounded
// MPFR interval checks for stored binary64 Valencia data. Never linked to Lich.
#include <mpfr.h>
#include <gmpxx.h>

#include <algorithm>
#include <bit>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Rational = mpq_class;

struct Interval {
  mpfr_t lo, hi;
  explicit Interval(mpfr_prec_t bits) { mpfr_init2(lo, bits); mpfr_init2(hi, bits); }
  ~Interval() { mpfr_clear(lo); mpfr_clear(hi); }
  Interval(const Interval&) = delete;
  Interval& operator=(const Interval&) = delete;
};

Rational exact(double value) {
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite binary64 input");
  Rational q;
  mpq_set_d(q.get_mpq_t(), value);
  return q;
}

Rational endpoint(mpfr_srcptr value) {
  if (!mpfr_number_p(value)) throw std::runtime_error("nonfinite MPFR endpoint");
  Rational q;
  mpfr_get_q(q.get_mpq_t(), value);
  return q;
}

void from_rational(Interval& out, const Rational& q) {
  mpfr_set_q(out.lo, q.get_mpq_t(), MPFR_RNDD);
  mpfr_set_q(out.hi, q.get_mpq_t(), MPFR_RNDU);
  if (!mpfr_number_p(out.lo) || !mpfr_number_p(out.hi))
    throw std::runtime_error("MPFR rational conversion outside range");
}

int sign(const Rational& q) { return mpq_sgn(q.get_mpq_t()); }

struct State {
  Rational adiabatic, D, tau, M;
};

Rational determinant2(const Rational& a, const Rational& b,
                      const Rational& c) { return a*c-b*b; }

State parse_state(const std::vector<double>& fields) {
  // Export order: Gamma, sqrtgamma, UbarD, UbarS[3], UbarTau,
  // covariant gamma[3][3], stored inverse gamma[3][3].
  if (fields.size() != 25) throw std::runtime_error("expected 25 binary64 fields");
  const Rational gamma=exact(fields[0]), sqrtg=exact(fields[1]);
  if (!(gamma > 1 && gamma <= 2 && sqrtg > 0))
    throw std::runtime_error("unsupported EOS or densitization");
  Rational a[3][3], rhs[3];
  for (int i=0;i<3;++i) {
    rhs[i]=exact(fields[3+i])/sqrtg;
    for (int j=0;j<3;++j) a[i][j]=exact(fields[7+3*i+j]);
  }
  for (int i=0;i<3;++i)
    for (int j=0;j<3;++j)
      if (a[i][j]!=a[j][i]) throw std::runtime_error("covariant metric asymmetric");
  const Rational det3=a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
                      -a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
                      +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
  if (!(a[0][0]>0 && determinant2(a[0][0],a[0][1],a[1][1])>0 && det3>0))
    throw std::runtime_error("covariant metric not SPD");
  // Exact rational Gaussian elimination; no stored inverse participates.
  for (int k=0;k<3;++k) {
    const Rational pivot=a[k][k];
    for (int j=k;j<3;++j) a[k][j]/=pivot;
    rhs[k]/=pivot;
    for (int i=0;i<3;++i) if (i!=k) {
      const Rational factor=a[i][k];
      for (int j=k;j<3;++j) a[i][j]-=factor*a[k][j];
      rhs[i]-=factor*rhs[k];
    }
  }
  Rational M=0;
  for (int i=0;i<3;++i) M+=exact(fields[3+i])/sqrtg*rhs[i];
  const Rational D=exact(fields[2])/sqrtg;
  const Rational tau=exact(fields[6])/sqrtg;
  if (!(D>0 && M>=0 && tau+D>0 && (tau+D)*(tau+D)>M))
    throw std::runtime_error("nonphysical stored conserved state at p=0");
  return {gamma,D,tau,M};
}

struct Terms { Rational A,B,C; };

Terms terms(const State& s, const Rational& p) {
  const Rational Q=s.tau+s.D+p;
  if (!(p>=0 && Q>0 && Q*Q>s.M))
    throw std::runtime_error("pressure outside physical interval");
  const Rational k=(s.adiabatic-1)/s.adiabatic;
  return {1-s.M/(Q*Q), p-k*(Q-s.M/Q), k*s.D};
}

// F=B+C sqrt(A). For B<0, its sign is the exact rational sign of
// C^2 A-B^2. This is independent of the MPFR square-root calculation.
int exact_sign(const Terms& t) {
  if (!(t.A>0 && t.C>0)) throw std::runtime_error("invalid root terms");
  if (t.B>=0) return 1;
  return sign(t.C*t.C*t.A-t.B*t.B);
}

// Evaluate the unsquared F with directed rounding at a fixed precision.
// Returns 0 if the interval contains zero and cannot determine the sign.
int interval_sign(const Terms& t, mpfr_prec_t bits) {
  Interval a(bits), b(bits), c(bits), root(bits), result(bits);
  from_rational(a,t.A); from_rational(b,t.B); from_rational(c,t.C);
  mpfr_sqrt(root.lo,a.lo,MPFR_RNDD);
  mpfr_sqrt(root.hi,a.hi,MPFR_RNDU);
  mpfr_mul(result.lo,c.lo,root.lo,MPFR_RNDD);
  mpfr_mul(result.hi,c.hi,root.hi,MPFR_RNDU);
  mpfr_add(result.lo,result.lo,b.lo,MPFR_RNDD);
  mpfr_add(result.hi,result.hi,b.hi,MPFR_RNDU);
  if (!mpfr_number_p(result.lo) || !mpfr_number_p(result.hi))
    throw std::runtime_error("nonfinite MPFR pressure residual");
  if (mpfr_sgn(result.lo)>0) return 1;
  if (mpfr_sgn(result.hi)<0) return -1;
  return 0;
}

void self_test() {
  for (double value: {std::numeric_limits<double>::denorm_min(),
                      -std::numeric_limits<double>::denorm_min(),
                      0.1,-0.1,1.0}) {
    Interval x(256);
    const Rational q=exact(value);
    from_rational(x,q);
    if (!(endpoint(x.lo)<=q && q<=endpoint(x.hi)))
      throw std::runtime_error("binary64-to-MPFR enclosure self-test failed");
  }
  Interval two(256), root(256);
  from_rational(two,Rational(2));
  mpfr_sqrt(root.lo,two.lo,MPFR_RNDD);
  mpfr_sqrt(root.hi,two.hi,MPFR_RNDU);
  const Rational low=endpoint(root.lo), high=endpoint(root.hi);
  if (!(low*low<=2 && high*high>=2 && low<high))
    throw std::runtime_error("directed sqrt self-test failed");
  const State simple{Rational(5,3),Rational(1),Rational(1),Rational(0)};
  if (!(exact_sign(terms(simple,Rational(0)))<0 &&
        exact_sign(terms(simple,Rational(2,3)))==0 &&
        exact_sign(terms(simple,Rational(1)))>0))
    throw std::runtime_error("analytic stationary-root self-test failed");
  for (const Rational p: {Rational(0),Rational(1)})
    if (interval_sign(terms(simple,p),256)!=exact_sign(terms(simple,p)))
      throw std::runtime_error("analytic MPFR sign self-test failed");
  const State moving{Rational(5,3),Rational(1),Rational(1),Rational(1)};
  if (!(exact_sign(terms(moving,Rational(0)))<0 &&
        exact_sign(terms(moving,Rational(1)))>0))
    throw std::runtime_error("moving-state rational sign self-test failed");
  for (const Rational p: {Rational(0),Rational(1)})
    if (interval_sign(terms(moving,p),256)!=exact_sign(terms(moving,p)))
      throw std::runtime_error("moving-state MPFR sign self-test failed");
}

double read_double(const std::string& token) {
  if (token.find("0x")==std::string::npos && token.find("0X")==std::string::npos)
    throw std::runtime_error("input is not serialized hex binary64");
  char* end=nullptr;
  const double value=std::strtod(token.c_str(),&end);
  if (end==token.c_str() || *end!='\0' || !std::isfinite(value))
    throw std::runtime_error("invalid binary64 token");
  return value;
}

void run(const char* path, const char* output) {
  std::ifstream input(path);
  std::ofstream csv(output);
  if (!input || !csv) throw std::runtime_error("cannot open input/output file");
  input.imbue(std::locale::classic());
  csv.imbue(std::locale::classic());
  csv << "id,lower_hex,upper_hex,lower_bits,upper_bits,mpfr_lower,mpfr_upper,precision_bits\n";
  int count=0, interval_unresolved=0, exact_endpoint=0;
  double max_relative_width=0;
  while (count<358) {
    int id=-1;
    if (!(input>>id)) throw std::runtime_error("missing input row");
    if (id!=count) throw std::runtime_error("out-of-order fixture ID");
    std::vector<double> fields;
    for (int j=0;j<25;++j) {
      std::string token;
      if (!(input>>token)) throw std::runtime_error("incomplete input row");
      fields.push_back(read_double(token));
    }
    const State state=parse_state(fields);
    const int zero=exact_sign(terms(state,Rational(0)));
    if (zero>=0) throw std::runtime_error("nonnegative residual at p=0, fixture "+std::to_string(id));
    double high=1.0;
    while (exact_sign(terms(state,exact(high)))<0) {
      high*=2;
      if (!std::isfinite(high)) throw std::runtime_error("root high bound overflow");
    }
    std::uint64_t low_bits=0, high_bits=std::bit_cast<std::uint64_t>(high);
    while (high_bits-low_bits>1) {
      const auto middle=low_bits+(high_bits-low_bits)/2;
      const int side=exact_sign(terms(state,exact(std::bit_cast<double>(middle))));
      if (side<0) low_bits=middle;
      else high_bits=middle;
    }
    const double lower=std::bit_cast<double>(low_bits);
    const double upper=std::bit_cast<double>(high_bits);
    const Terms lo=terms(state,exact(lower)), hi=terms(state,exact(upper));
    const int exact_lo=exact_sign(lo), exact_hi=exact_sign(hi);
    if (!(exact_lo<0 && exact_hi>=0)) throw std::runtime_error("invalid exact root bracket");
    if (exact_hi==0) ++exact_endpoint;
    int mpfr_lo=0,mpfr_hi=0;
    mpfr_prec_t used=0;
    for (mpfr_prec_t bits: {256L,512L,1024L,2048L}) {
      mpfr_lo=interval_sign(lo,bits);
      mpfr_hi=interval_sign(hi,bits);
      used=bits;
      if (mpfr_lo!=0 && (mpfr_hi!=0 || exact_hi==0)) break;
    }
    if ((mpfr_lo!=0 && mpfr_lo!=exact_lo) || (mpfr_hi!=0 && mpfr_hi!=exact_hi))
      throw std::runtime_error("MPFR/exact sign mismatch, fixture "+std::to_string(id));
    if (mpfr_lo==0 || (mpfr_hi==0 && exact_hi!=0)) ++interval_unresolved;
    const double width=(upper-lower)/upper;
    max_relative_width=std::max(max_relative_width,width);
    csv << id << ',' << std::hexfloat << lower << ',' << upper << std::defaultfloat
        << ',' << low_bits << ',' << high_bits << ',' << mpfr_lo << ',' << mpfr_hi
        << ',' << used << '\n';
    ++count;
  }
  std::string extra;
  if (input>>extra) throw std::runtime_error("more than 358 input rows");
  std::cout << "M7 exact_root input=" << path << " fixtures=" << count
            << " adjacent_binary64_brackets=" << count
            << " exact_upper_endpoints=" << exact_endpoint
            << " mpfr_interval_unresolved=" << interval_unresolved
            << " max_relative_bracket_width=" << std::setprecision(17)
            << max_relative_width << " output=" << output << '\n';
  std::cout << "M7 exact_root scope=stored_covariant_metric diagnosis_only=yes "
               "eos_gate=NOT_EVALUATED stage_a=BLOCKED\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    std::setlocale(LC_NUMERIC,"C");
    if (argc!=3) throw std::runtime_error("usage: diagnose_grhd_mpfr_root INPUT OUTPUT");
    if (std::string(mpfr_get_version())!=MPFR_VERSION_STRING)
      throw std::runtime_error("MPFR header/runtime version mismatch");
    self_test();
    std::cout << "M7 exact_root self_test=PASS mpfr=" << mpfr_get_version() << '\n';
    run(argv[1],argv[2]);
  } catch (const std::exception& e) {
    std::cerr << "M7 exact_root ERROR: " << e.what() << '\n';
    return 1;
  }
}
