// The reproducible mode (reproducible.hpp) and its elementary functions (own_math.hpp): the double nearest the exact value,
// as CORE-MATH's correctly rounded functions give it, or the next; C's Annex F at the edges; the mode's reach.

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  namespace inner = numerical::detail;
  using numerical::detail::number_pair;

  constexpr double unbounded           {std::numeric_limits<double>::infinity()};
  constexpr double not_a_number        {std::numeric_limits<double>::quiet_NaN()};
  constexpr double top_double          {std::numeric_limits<double>::max()};

  //! \brief The reproducible mode on for a scope, then as it was.
  class reproducible_scope
  {
  public:

    reproducible_scope()
      : before_ {numerical::set_reproducible(true)}
    {}

    ~reproducible_scope()
    {
      (void)numerical::set_reproducible(before_);
    }

    reproducible_scope(const reproducible_scope&)            = delete;
    reproducible_scope(reproducible_scope&&)                 = delete;
    reproducible_scope& operator=(const reproducible_scope&) = delete;
    reproducible_scope& operator=(reproducible_scope&&)      = delete;

  private:

    bool before_;
  };

  //! \brief A point and a function's value there.
  struct sample
  {
    double x;     //!< The point.
    double value; //!< The double nearest the exact value.
  };

  //! \brief Two arguments and a function's value there.
  struct pair_sample
  {
    double a;     //!< The first.
    double b;     //!< The second.
    double value; //!< The double nearest the exact value.
  };

  //! \brief Whether \p got is \p expected or a double beside it, the same zero, infinity or NaN.
  bool close(double got,
             double expected)
  {
    if (std::isnan(expected) || std::isinf(expected) || expected == 0.0) {
      return std::isnan(expected) ? std::isnan(got) : (got == expected && std::signbit(got) == std::signbit(expected));
    }
    return got >= std::nextafter(expected, -unbounded) && got <= std::nextafter(expected, unbounded);
  }

  template <std::size_t N>
  bool all_close(double (                    *f )(double) noexcept,
                 const std::array<sample, N>& samples)
  {
    bool good {true};
    for (const sample& s : samples) {
      good = good && close(f(s.x), s.value);
    }
    return good;
  }

  template <std::size_t N>
  bool all_close(double (*f)(double, double) noexcept,
                 const std::array<pair_sample, N>& samples)
  {
    bool good {true};
    for (const pair_sample& s : samples) {
      good = good && close(f(s.a, s.b), s.value);
    }
    return good;
  }

  constexpr std::array<sample, 7> log_samples {{
    {.x = 0x1.6666666666666p-1, .value = -0x1.6d3c324e13f5p-2},
    {.x = 0x1.4cccccccccccdp+0, .value = 0x1.0ca937be1b9dcp-2},
    {.x = 0x1.000001ad7f29bp+0, .value = 0x1.ad7f2847b6492p-24},
    {.x = 0x1.4p+3, .value = std::numbers::ln10},
    {.x = 0x1.7e43c8800759cp+996, .value = 0x1.5963447f87fb5p+9},
    {.x = 0x1.b9cd12959408p-1029, .value = -0x1.6459f44103e87p+9},
    {.x = 0x1p-1074, .value = -0x1.74385446d71c3p+9},
  }};

  constexpr std::array<sample, 4> log2_samples {{
    {.x = 0x1.6666666666666p-1, .value = -0x1.0776228967d13p-1},
    {.x = 0x1p+3, .value = 0x1.8p+1},
    {.x = 0x1.56e1fc2f8f359p-997, .value = -0x1.f24a09f1a8b89p+9},
    {.x = 0x1.8p+1, .value = 0x1.95c01a39fbd68p+0},
  }};

  constexpr std::array<sample, 3> log10_samples {{
    {.x = 0x1.f4p+9, .value = 0x1.8p+1},
    {.x = 0x1.47ae147ae147bp-6, .value = -0x1.b2efb2bd8218p+0},
    {.x = 0x1.24a35bcdc760fp+667, .value = 0x1.91b0b0b0b78ccp+7},
  }};

  constexpr std::array<sample, 6> exp_samples {{
    {.x = 0x1p+0, .value = std::numbers::e},
    {.x = -0x1.a666666666666p+1, .value = 0x1.2e259bb85be85p-5},
    {.x = 0x1.5e0cccccccccdp+9, .value = 0x1.058614179b2a5p+1010},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.000000044b83p+0},
    {.x = -0x1.684p+9, .value = 0x1.73c23ffcp-1040},
    {.x = -0x1.748p+9, .value = 0x1p-1074},
  }};

  constexpr std::array<sample, 4> exp2_samples {{
    {.x = 0x1p-1, .value = std::numbers::sqrt2},
    {.x = -0x1.cp+2, .value = 0x1p-7},
    {.x = 0x1.f42p+9, .value = 0x1.306fe0a31b715p+1000},
    {.x = -0x1.092p+10, .value = 0x1.6a08p-1061},
  }};

  constexpr std::array<sample, 10> sine_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.2e9cd95baba33p-2},
    {.x = 0x1.8p+1, .value = 0x1.210386db6d55bp-3},
    {.x = 0x1.f44p+9, .value = 0x1.fd948c50a7a0dp-1},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.12e0be826d695p-30},
    {.x = 0x1.000018p+20, .value = 0x1.edfd304b953b9p-1},
    {.x = -0x1.dcd65p+29, .value = -0x1.1778cae83c69bp-1},
    {.x = 0x1.0f0cf064dd592p+73, .value = -0x1.b453ab76bf397p-1},
    {.x = -0x1.e42d130773b76p+1023, .value = 0x1.30c567d277075p-1},
    {.x = 0x1.921fb54442d18p+600, .value = 0x1.e36d20021864cp-1},
    {.x = 0x1p+100, .value = -0x1.be8ed97ac1f59p-1},
  }};

  constexpr std::array<sample, 8> cosine_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.e921dd42f09bap-1},
    {.x = 0x1.8p+1, .value = -0x1.fae04be85e5d2p-1},
    {.x = 0x1.f44p+9, .value = 0x1.8dbff75eb664fp-4},
    {.x = 0x1.000018p+20, .value = -0x1.0d3669fe6c521p-2},
    {.x = -0x1.dcd65p+29, .value = 0x1.acff8c7364234p-1},
    {.x = 0x1.0f0cf064dd592p+73, .value = 0x1.0be2cef01c8f4p-1},
    {.x = 0x1.e42d130773b76p+1023, .value = 0x1.9b6913f41bde3p-1},
    {.x = 0x1.6ac5b262ca1ffp+849, .value = -0x1.14ae72e6ba22fp-61},
  }};

  constexpr std::array<sample, 6> tan_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.3cc2a44e29998p-2},
    {.x = -0x1.8p+1, .value = 0x1.23ef71254b86fp-3},
    {.x = 0x1.921fb54442d18p+0, .value = 0x1.d02967c31cdb5p+53},
    {.x = 0x1.e848p+19, .value = -0x1.7e9768ab734cp-2},
    {.x = -0x1.0f0cf064dd592p+73, .value = 0x1.a0f79c1b6b257p+0},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.12e0be826d695p-30},
  }};

  constexpr std::array<sample, 6> asin_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.380159e14f6ffp-2},
    {.x = -0x1.ccccccccccccdp-1, .value = -0x1.1ea93705fa172p+0},
    {.x = 0x1p+0, .value = 0x1.921fb54442d18p+0},
    {.x = -0x1p+0, .value = -0x1.921fb54442d18p+0},
    {.x = 0x1.6a09e65dc27dfp-1, .value = 0x1.921fb535d8c9cp-1},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.12e0be826d695p-30},
  }};

  constexpr std::array<sample, 7> acos_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.441f5ecbeef59p+0},
    {.x = -0x1.ccccccccccccdp-1, .value = 0x1.586476251e745p+1},
    {.x = 0x1p+0, .value = 0x0p+0},
    {.x = -0x1p+0, .value = std::numbers::pi},
    {.x = 0x1.fffeb074a771dp-1, .value = 0x1.25160dad27316p-8},
    {.x = -0x1.3333333333333p-1, .value = 0x1.1b6e192ebbe44p+1},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.921fb53ff74e9p+0},
  }};

  constexpr std::array<sample, 5> asinh_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.2ec4ea565fcc1p-2},
    {.x = -0x1.4p+4, .value = -0x1.d841a9abe2ebbp+1},
    {.x = 0x1.4f8b588e368f1p-17, .value = 0x1.4f8b588e1e8a2p-17},
    {.x = 0x1.7e43c8800759cp+996, .value = 0x1.59bbfd8b83e44p+9},
    {.x = -0x1.12e0be826d695p-30, .value = -0x1.12e0be826d695p-30},
  }};

  constexpr std::array<sample, 4> acosh_samples {{
    {.x = 0x1p+0, .value = 0x0p+0},
    {.x = 0x1.0000a7c5ac472p+0, .value = 0x1.2515eda9e793p-8},
    {.x = 0x1.8p+1, .value = 0x1.c34366179d427p+0},
    {.x = 0x1.7e43c8800759cp+996, .value = 0x1.59bbfd8b83e44p+9},
  }};

  constexpr std::array<sample, 4> atanh_samples {{
    {.x = 0x1.3333333333333p-2, .value = 0x1.3cf2b50617c95p-2},
    {.x = -0x1.fae147ae147aep-1, .value = -0x1.52c581997cd85p+1},
    {.x = 0x1.a36e2eb1c432dp-14, .value = 0x1.a36e2ec938ff8p-14},
    {.x = 0x1.12e0be826d695p-30, .value = 0x1.12e0be826d695p-30},
  }};

  constexpr std::array<pair_sample, 10> pow_samples {{
    {.a = 0x1p+1, .b = 0x1p-1, .value = std::numbers::sqrt2},
    {.a = 0x1.4p+3, .b = -0x1.8p+1, .value = 0x1.0624dd2f1a9fcp-10},
    {.a = 0x1.00068db8bac71p+0, .b = 0x1.117p+16, .value = 0x1.120ff6a767154p+10},
    {.a = 0x1.3333333333333p-2, .b = 0x1.9p+7, .value = 0x1.85e0ec1235ca8p-348},
    {.a = -0x1p+1, .b = 0x1.8p+1, .value = -0x1p+3},
    {.a = -0x1p+1, .b = 0x1p+2, .value = 0x1p+4},
    {.a = 0x1.8p+1, .b = -0x1.5ep+9, .value = 0x0p+0},
    {.a = 0x1.8p+1, .b = 0x1.5ep+9, .value = unbounded},
    {.a = 0x1.2688b70e62bp-1030, .b = 0x1p-2, .value = 0x1.76f469c18674cp-258},
    {.a = -0x1.8p+0, .b = 0x1p+53, .value = unbounded},
  }};

  constexpr std::array<pair_sample, 10> atan2_samples {{
    {.a = 0x1p+0, .b = 0x1p+1, .value = 0x1.dac670561bb4fp-2},
    {.a = 0x1p+1, .b = 0x1p+0, .value = 0x1.1b6e192ebbe44p+0},
    {.a = -0x1p+0, .b = 0x1p+1, .value = -0x1.dac670561bb4fp-2},
    {.a = 0x1p+0, .b = -0x1p+1, .value = 0x1.56c6e7397f5aep+1},
    {.a = 0x1p+1, .b = -0x1p+0, .value = 0x1.0468a8ace4df6p+1},
    {.a = -0x1.8p+1, .b = -0x1p+0, .value = -0x1.e47df3d0dd4d1p+0},
    {.a = 0x1.79ca10c924223p-67, .b = 0x1.4p+2, .value = 0x1.2e3b40a0e9b4fp-69},
    {.a = 0x1.79ca10c924223p-67, .b = -0x1.4p+2, .value = std::numbers::pi},
    {.a = 0x1.2688b70e62bp-1030, .b = 0x1.2688b70e62bp-1029, .value = 0x1.dac670561bb4fp-2},
    {.a = 0x1.2688b70e62bp-1030, .b = -0x1.b9cd12959408p-1029, .value = 0x1.68f095fdf593cp+1},
  }};

  constexpr std::array<pair_sample, 6> hypot_samples {{
    {.a = 0x1.8p+1, .b = 0x1p+2, .value = 0x1.4p+2},
    {.a = 0x1.7e43c8800759cp+996, .b = 0x1.7e43c8800759cp+997, .value = 0x1.ab629052228b2p+997},
    {.a = 0x1.56e1fc2f8f359p-997, .b = 0x1.01297d23ab683p-995, .value = 0x1.0f1297202ba7fp-995},
    {.a = 0x1p+0, .b = 0x1.79ca10c924223p-67, .value = 0x1p+0},
    {.a = 0x1.999999999999ap-4, .b = 0x1.6666666666666p-1, .value = 0x1.6a09e667f3bccp-1},
    {.a = 0x1.4p+2, .b = 0x1.0c6f7a0b5ed8dp-20, .value = 0x1.4000000000071p+2},
  }};
} // namespace

TEST(own_logarithms)
{
  EXPECT(all_close(&inner::own_log, log_samples) && all_close(&inner::own_log2, log2_samples) && all_close(&inner::own_log10, log10_samples));
  EXPECT(inner::own_log2(0x1p-1074) == -1074.0 && inner::own_log10(1e22) == 22.0);
  for (const auto f : {&inner::own_log, &inner::own_log2, &inner::own_log10}) {
    EXPECT(f(1.0) == 0.0 && f(0.0) == -unbounded && f(-0.0) == -unbounded && f(unbounded) == unbounded);
    EXPECT(std::isnan(f(-1.0)) && std::isnan(f(-unbounded)) && std::isnan(f(not_a_number)));
  }
}

TEST(own_exponentials)
{
  EXPECT(all_close(&inner::own_exp, exp_samples) && all_close(&inner::own_exp2, exp2_samples));
  for (const auto f : {&inner::own_exp, &inner::own_exp2}) {
    EXPECT(f(0.0) == 1.0 && f(-unbounded) == 0.0 && f(-2000.0) == 0.0 && f(unbounded) == unbounded && f(2000.0) == unbounded && std::isnan(f(not_a_number)));
  }
  EXPECT(close(inner::own_exp(inner::own_log(27.0) / 3.0), 3.0) && inner::own_cbrt(27.0) == 3.0 && close(inner::own_cbrt(-1e-310), -0x1.a9d1b0b5d7427p-344));
  EXPECT(inner::own_cbrt(0.0) == 0.0 && std::signbit(inner::own_cbrt(-0.0)) && inner::own_cbrt(-unbounded) == -unbounded && std::isnan(inner::own_cbrt(not_a_number)));
  for (const double root : {1.0, 1.2, 1.26, 1.5, 1.587, 1.9, 0x1p-340, 0x1p-350, 0x1.8p+340}) { // a cube of each third of the exponents, and both ends
    EXPECT(close(inner::own_cbrt(root * root * root), root) && inner::own_cbrt(-(root * root * root)) == -inner::own_cbrt(root * root * root));
  }
}

TEST(own_circular_functions)
{
  EXPECT(all_close(&inner::own_sine<false>, sine_samples) && all_close(&inner::own_sine<true>, cosine_samples) && all_close(&inner::own_tan, tan_samples));
  EXPECT(all_close(&inner::own_asin, asin_samples) && all_close(&inner::own_acos, acos_samples));
  for (const auto f : {&inner::own_sine<false>, &inner::own_sine<true>, &inner::own_tan}) {
    EXPECT(std::isnan(f(unbounded)) && std::isnan(f(-unbounded)) && std::isnan(f(not_a_number)));
  }
  for (const auto f : {&inner::own_asin, &inner::own_acos}) {
    EXPECT(std::isnan(f(1.5)) && std::isnan(f(-unbounded)) && std::isnan(f(not_a_number)));
  }
  EXPECT(std::signbit(inner::own_sine<false>(-0.0)) && std::signbit(inner::own_tan(-0.0)) && std::signbit(inner::own_asin(-0.0)));
}

TEST(own_reduction_of_far_angles)
{
  // sin² + cos² = 1 and sin(2x) = 2 sin x cos x across the exponents, where a wrong digit of 1/(2π) would show
  bool good {true};
  for (int e {21}; e < 1023; ++e) {
    const double x {std::ldexp(1.2345678901234567, e)};
    const double s {inner::own_sine<false>(x)};
    const double c {inner::own_sine<true>(x)};
    good = good && std::abs((s * s) + (c * c) - 1.0) < 1e-15 && std::abs(inner::own_sine<false>(2.0 * x) - (2.0 * s * c)) < 1e-15;
  }
  EXPECT(good);
}

TEST(own_hyperbolic_functions)
{
  EXPECT(all_close(&inner::own_asinh, asinh_samples) && all_close(&inner::own_acosh, acosh_samples) && all_close(&inner::own_atanh, atanh_samples));
  EXPECT(std::signbit(inner::own_asinh(-0.0)) && inner::own_asinh(-unbounded) == -unbounded && std::isnan(inner::own_asinh(not_a_number)));
  EXPECT(inner::own_acosh(unbounded) == unbounded && std::isnan(inner::own_acosh(0.5)) && std::isnan(inner::own_acosh(not_a_number)));
  EXPECT(inner::own_atanh(1.0) == unbounded && inner::own_atanh(-1.0) == -unbounded && std::isnan(inner::own_atanh(1.5)) && std::isnan(inner::own_atanh(not_a_number)));
}

TEST(own_power)
{
  EXPECT(all_close(&inner::own_pow, pow_samples) && inner::own_pow(10.0, 22.0) == 1e22 && inner::own_pow(0.0, 0.0) == 1.0);
  EXPECT(inner::own_pow(not_a_number, 0.0) == 1.0 && inner::own_pow(1.0, not_a_number) == 1.0 && std::isnan(inner::own_pow(not_a_number, 1.0)) && std::isnan(inner::own_pow(2.0, not_a_number)));
  EXPECT(inner::own_pow(-1.0, unbounded) == 1.0 && inner::own_pow(2.0, unbounded) == unbounded && inner::own_pow(0.5, unbounded) == 0.0);
  EXPECT(inner::own_pow(2.0, -unbounded) == 0.0 && inner::own_pow(-0.5, -unbounded) == unbounded);
  EXPECT(inner::own_pow(0.0, 2.5) == 0.0 && inner::own_pow(-0.0, -3.0) == -unbounded && inner::own_pow(-0.0, -2.0) == unbounded && std::signbit(inner::own_pow(-0.0, 3.0)));
  EXPECT(inner::own_pow(unbounded, 0.1) == unbounded && inner::own_pow(-unbounded, 3.0) == -unbounded && inner::own_pow(-unbounded, -3.0) == 0.0);
  EXPECT(std::isnan(inner::own_pow(-8.0, 1.0 / 3.0)) && inner::own_pow(10.0, 400.0) == unbounded && inner::own_pow(10.0, -400.0) == 0.0);
}

TEST(own_angle_and_length)
{
  EXPECT(all_close(&inner::own_atan2, atan2_samples) && all_close(&inner::own_hypot, hypot_samples));
  const double pi {std::numbers::pi};
  EXPECT(inner::own_atan2(0.0, 1.0) == 0.0 && inner::own_atan2(0.0, -1.0) == pi && inner::own_atan2(-0.0, -0.0) == -pi && std::signbit(inner::own_atan2(-0.0, 0.0)));
  EXPECT(inner::own_atan2(1.0, 0.0) == pi / 2 && inner::own_atan2(-unbounded, 3.0) == -pi / 2 && inner::own_atan2(1.0, unbounded) == 0.0 && inner::own_atan2(1.0, -unbounded) == pi);
  EXPECT(inner::own_atan2(unbounded, unbounded) == pi / 4 && close(inner::own_atan2(unbounded, -unbounded), 3 * pi / 4));
  EXPECT(std::isnan(inner::own_atan2(not_a_number, 1.0)) && std::isnan(inner::own_atan2(1.0, not_a_number)));
  EXPECT(inner::own_hypot(unbounded, not_a_number) == unbounded && inner::own_hypot(not_a_number, -unbounded) == unbounded && std::isnan(inner::own_hypot(not_a_number, 1.0)) && std::isnan(inner::own_hypot(1.0, not_a_number)));
  EXPECT(inner::own_hypot(0.0, 0.0) == 0.0 && inner::own_hypot(-3.0, 0.0) == 3.0 && inner::own_hypot(top_double, top_double) == unbounded);
  EXPECT(inner::pair_sqrt(number_pair {}).high == 0.0);
}

namespace {

  //! \brief Each of the functions the library calls at \p x and \p y, in the mode that is on.
  template <typename T>
  std::array<T, 23> called(T x,
                           T y)
  {
    namespace m = numerical::detail::libm;
    return {m::exp(x), m::exp2(x), m::expm1(x), m::log(x), m::log2(x), m::log10(x), m::log1p(x), m::sin(x), m::cos(x), m::tan(x), m::asin(x), m::acos(x),
            m::atan(x), m::sinh(x), m::cosh(x), m::tanh(x), m::asinh(x), m::acosh(x + T {1}), m::atanh(x), m::cbrt(x), m::pow(x, y), m::atan2(x, y), m::hypot(x, y)};
  }

  template <typename R>
  bool modes_agree(R tolerance)
  {
    namespace m = numerical::detail::libm;
    using C     = std::complex<R>;
    const C    z                         {R(0.3), R(-1.2)};
    const auto both                      {[&] {
                                            return std::array<C, 7> {m::exp(z), m::log(z), m::pow(z, R(0.7)), m::polar(R(1.5), R(0.4)), C {m::abs(z)}, C {m::arg(z)}, C {m::abs(R(-2))}};
                                          }};
    const auto               reals_c     {called(R(0.37), R(2.3))};
    const auto               complex_c   {both()};
    const reproducible_scope on;
    const auto               reals_own   {called(R(0.37), R(2.3))};
    const auto               complex_own {both()};
    bool                     good        {true};
    for (std::size_t i {0}; i < reals_c.size(); ++i) {
      good = good && std::abs(reals_c[i] - reals_own[i]) <= tolerance * std::abs(reals_c[i]);
    }
    for (std::size_t i {0}; i < complex_c.size(); ++i) {
      good = good && std::abs(complex_c[i] - complex_own[i]) <= tolerance * std::abs(complex_c[i]);
    }
    return good;
  }
} // namespace

TEST(reproducible_calls_agree_with_the_c_library)
{
  EXPECT(modes_agree<double>(1e-15));
  EXPECT(modes_agree<float>(4e-7F));
}

namespace {
  //! \brief The bits of \p x, one NaN's for all.
  std::uint64_t one_nan(double x)
  {
    return std::bit_cast<std::uint64_t>(std::isnan(x) ? not_a_number : x);
  }

  //! \brief Whether \p into gives \p scalar's bits for every element, in place, whatever the count up to past two blocks:
  //!        numbers of \p exponents exponents from \p least, which the vectors take, of both signs where \p both_signs.
  bool runs_as_the_scalar(void (*into)(const double*, double*, std::size_t),
                          double (*scalar)(double),
                          int least,
                          int exponents,
                          bool both_signs)
  {
    // a block and more of numbers the vectors take, then the edges among others
    std::vector<double> x;
    for (std::size_t i {0}; i < 150; ++i) {
      const double magnitude {std::ldexp(1.0 + (static_cast<double>((i * 37) % 128) / 128.0), (static_cast<int>(i * 53) % exponents) + least)};
      x.push_back(both_signs && i % 3 == 0 ? -magnitude : magnitude);
    }
    for (const double edge : {0.0, -0.0, unbounded, -unbounded, not_a_number, -1.0, 1.0, top_double, 0x1p-1022, 0x1.fffffffffffffp-1023, 0x1p-1074,
                              0x1p-27, 0x1.fffffffffffffp-28, 0x1p28, 0x1.fffffffffffffp+27, 0x1.fffffffffffffp-1, 1.5}) {
      x.push_back(edge);
      x.push_back(1.0 + std::ldexp(1.0, -static_cast<int>(x.size() % 52)));
    }
    bool same {true};
    for (std::size_t count {0}; count <= x.size(); ++count) {
      std::vector<double> y(x);
      into(y.data(), y.data(), count);
      for (std::size_t i {0}; i < x.size(); ++i) {
        same = same && one_nan(y[i]) == one_nan(i < count ? scalar(x[i]) : x[i]);
      }
    }
    // each edge alone in a block of numbers the vectors take: one let in shows
    const std::vector<double> block(x.begin(), x.begin() + 64);
    for (const double edge : {0.0, -0.0, unbounded, not_a_number, -1.0, 1.0, 1.2, -1.2, 0x1p-1023, 0x1p-600, -0x1p-600, 0x1p-28, 0x1p28, 0x1p600, top_double}) {
      std::vector<double> y {block};
      y[21] = edge;
      into(y.data(), y.data(), y.size());
      same = same && one_nan(y[21]) == one_nan(scalar(edge)) && one_nan(y[20]) == one_nan(scalar(block[20]));
    }
    return same;
  }
}

TEST(own_functions_in_vectors_are_the_scalar_ones)
{
  EXPECT(runs_as_the_scalar(&inner::own_log_into, &inner::own_log, -1022, 2046, false));
  EXPECT(runs_as_the_scalar(&inner::own_log2_into, &inner::own_log2, -1022, 2046, false));
  EXPECT(runs_as_the_scalar(&inner::own_log10_into, &inner::own_log10, -1022, 2046, false));
  EXPECT(runs_as_the_scalar(&inner::own_asin_into, &inner::own_asin, -27, 27, true));
  EXPECT(runs_as_the_scalar(&inner::own_asinh_into, &inner::own_asinh, -27, 55, true));
}

namespace {
  //! \brief \p count numbers of [−1/2, 1/2), drawn by a congruential generator from \p seed.
  template <typename T>
  std::vector<T> drawn(std::size_t   count,
                       std::uint64_t seed)
  {
    std::vector<T> out(count);
    for (T& x : out) {
      seed = (seed * 6364136223846793005U) + 1442695040888963407U;
      x    = static_cast<T>((static_cast<double>(seed >> 11U) * 0x1p-53) - 0.5);
    }
    return out;
  }

  //! \brief The products `C += A·B`, their lower triangle's and those by an operand packed once, of several shapes.
  template <typename T>
  std::vector<T> products()
  {
    std::vector<T> out;
    for (const std::size_t m : {std::size_t {3}, std::size_t {5}, std::size_t {12}, std::size_t {251}}) { // 3 and 251 rows: packed, whatever the threads
      for (const std::size_t n : {std::size_t {7}, std::size_t {32}, std::size_t {293}}) {
        for (const std::size_t k : {std::size_t {9}, std::size_t {130}, std::size_t {270}}) {
          const std::vector<T>  a {drawn<T>(m * k, 1)};
          const std::vector<T>  b {drawn<T>(k * n, 2)};
          std::vector<T>        c {drawn<T>(m * n, 3)};
          inner::gemm<T>(m, n, k, a.data(), k, b.data(), n, c.data(), n);
          numerical::buffer<T>  storage;
          const auto            left {inner::pack_left<T>(m, n, k, a.data(), k, storage)};
          inner::gemm_with<T>(left, n, b.data(), n, c.data(), n);
          out.insert(out.end(), c.begin(), c.end());
        }
      }
    }
    const std::size_t    order {61};
    const std::size_t    depth {40};
    const std::vector<T> a     {drawn<T>(order * depth, 4)};
    const std::vector<T> b     {drawn<T>(depth * order, 5)};
    std::vector<T>       c     {drawn<T>(order * order, 6)};
    inner::gemm_triangle<inner::a_rows, inner::b_rows>(order, depth, a.data(), depth, b.data(), order, c.data(), order, true);
    for (std::size_t i {0}; i < order; ++i) {
      out.insert(out.end(), c.data() + (i * order), c.data() + (i * order) + i + 1);
    }
    return out;
  }

  //! \brief Whether the mode's products have the bits of the portable kernel's.
  template <typename T>
  bool products_are_the_portable_ones()
  {
    (void)numerical::limit_gemm_path(numerical::gemm_path::portable);
    const std::vector<T>     portable {products<T>()};
    (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
    const reproducible_scope on;
    return products<T>() == portable;
  }
}

TEST(reproducible_products_are_the_portable_kernels)
{
  EXPECT(products_are_the_portable_ones<double>());
  EXPECT(products_are_the_portable_ones<float>());
}

TEST(reproducible_mode_and_the_kernel_limit)
{
  const numerical::gemm_path best {numerical::limit_gemm_path(numerical::gemm_path::amx)};
  EXPECT(!numerical::reproducible() && !numerical::set_reproducible(true) && numerical::reproducible());
  EXPECT(numerical::gemm_path_in_use() == numerical::gemm_path::portable);
  EXPECT(numerical::limit_gemm_path(numerical::gemm_path::neon) == numerical::gemm_path::portable && numerical::reproducible());
  EXPECT(numerical::limit_gemm_path(numerical::gemm_path::amx) == numerical::gemm_path::portable);
  EXPECT(numerical::set_reproducible(true) && numerical::set_reproducible(false) && !numerical::reproducible());
  EXPECT(numerical::gemm_path_in_use() == best);
}

namespace {
  //! \brief A 64-bit FNV-1a hash of the bits of \p values.
  template <typename Values>
  std::uint64_t bits_of(const Values& values)
  {
    std::uint64_t hash {0xcbf29ce484222325U};
    for (const double value : values) {
      hash = (hash ^ std::bit_cast<std::uint64_t>(value)) * 0x100000001b3U;
    }
    return hash;
  }

  //! \brief The elements of \p a by rows.
  std::vector<double> elements_of(const numerical::matrix<double>& a)
  {
    std::vector<double> out;
    for (std::size_t i {0}; i < a.rows(); ++i) {
      for (std::size_t j {0}; j < a.cols(); ++j) {
        out.push_back(a(i, j));
      }
    }
    return out;
  }

  //! \brief An `n × n` matrix whose elements are exact in every arithmetic.
  numerical::matrix<double> drawn(std::size_t n)
  {
    numerical::buffer<double> a     (n * n);
    std::uint32_t             state {12345U};
    for (double& element : a) {
      state   = (state * 69069U) + 1U;
      element = std::ldexp(static_cast<double>(state), -31) - 1.0;
    }
    return numerical::matrix<double> {n, n, std::move(a)};
  }
} // namespace

// A subnormal result is rounded once: macOS's `ldexp` rounds the first of these twice.
TEST(scaled_by_a_power_of_two_once)
{
  using numerical::detail::scaled_once;
  EXPECT(scaled_once(0x1.69defde8a0208p-15, -1025) == 0x1.69defde8cp-1040);
  EXPECT(scaled_once(-0x1.69defde8a0208p-15, -1025) == -0x1.69defde8cp-1040);
  EXPECT(scaled_once(3.0, -1075) == 0x1p-1073 && scaled_once(1.0, -1075) == 0.0 && scaled_once(0x1.8p0, -1075) == 0x1p-1074); // halves to even
  EXPECT(std::signbit(scaled_once(-1.0, -2000)) && scaled_once(-1.0, -2000) == 0.0);
  EXPECT(scaled_once(0x1p1000, -1500) == 0x1p-500 && scaled_once(0x1p-1074, 1074) == 1.0 && scaled_once(0.0, 5) == 0.0);
  EXPECT(scaled_once(2.0, 1024) == std::numeric_limits<double>::infinity() && std::isnan(scaled_once(std::nan(""), -3)));
  // a float: halves to even among its subnormals, the smallest, and past it
  EXPECT(scaled_once(3.0F, -150) == 0x1p-148F && scaled_once(1.0F, -150) == 0.0F && scaled_once(0x1.8p0F, -150) == 0x1p-149F);
  EXPECT(scaled_once(-0x1.000002p0F, -149) == -0x1p-149F && scaled_once(1.0F, -126) == 0x1p-126F && scaled_once(1.5F, 3) == 12.0F);
  EXPECT(std::signbit(scaled_once(-1.0F, -2000)) && scaled_once(-1.0F, -2000) == 0.0F);
  EXPECT(scaled_once(3.0F, -150) == 0x1p-148F && scaled_once(0x1.000002p0F, -150) == 0x1p-149F && scaled_once(1.0F, -5000) == 0.0F);
}

// Equal eigenvalues and singular values keep the order they came in, whatever the library's sort.
TEST(repeated_values_keep_their_order)
{
  for (const std::size_t n : {17U, 40U, 70U}) {
    numerical::buffer<double> ones(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      ones[i * (n + 1)] = 1.0;
    }
    const numerical::matrix<double>  unit   {n, n, ones};
    const numerical::symmetric_eigen solved {unit};
    EXPECT(elements_of(solved.vectors()) == elements_of(unit));
  }
}

TEST(reproducible_bits)
{
  const reproducible_scope on;
  const auto               a       {drawn(300)}; // an order where the processors' LUs would take panels of their own widths
  const auto               product {a * a};
  EXPECT(bits_of(elements_of(product)) == 0x90ffc085c0b4cf6aU);
  const auto inverse               {numerical::inverse(a)};
  EXPECT(bits_of(elements_of(inverse)) == 0x724ea298bdcc06cbU);
  using C = std::complex<double>;
  const numerical::tensor<C> z {{3}, {C {0.3, -1.2}, C {2.5, 0.75}, C {-1e-3, 4.0}}};
  const numerical::tensor<C> w {{3}, {C {1.5, 0.1}, C {-0.4, 3.25}, C {2.0, 2.5}}};
  std::vector<double>        parts;
  for (const auto& t : {numerical::exp(z), numerical::log(z), numerical::sqrt(z), numerical::tan(z), numerical::tanh(z), z * w, z / w, numerical::pow(z, w), numerical::detail::numpy_multiply(z, w), numerical::detail::numpy_divide(z, w), numerical::detail::numpy_power(z, w)}) {
    for (const C& value : t.data()) {
      parts.push_back(value.real());
      parts.push_back(value.imag());
    }
  }
  EXPECT(bits_of(parts) == 0x864ebcf5bec51e8eU);
  const numerical::tensor<double> x {{4}, {0.3, 1e7, 2.5, 800.0}};
  parts.clear();
  for (const auto& t : {numerical::exp(-x), numerical::exp2(-x), numerical::log(x), numerical::sin(x), numerical::cos(x), numerical::tan(x), numerical::log1p(x)}) {
    parts.insert(parts.end(), t.data().begin(), t.data().end());
  }
  EXPECT(bits_of(parts) == 0x33b2f3a293fe8c5fU);
  const numerical::tensor<float> f {{4}, {0.3F, 1e7F, 2.5F, 80.0F}};
  parts.clear();
  for (const auto& t : {numerical::exp(-f), numerical::log(f), numerical::sin(f), numerical::cos(f), numerical::tan(f), numerical::log1p(f)}) {
    parts.insert(parts.end(), t.data().begin(), t.data().end());
  }
  EXPECT(bits_of(parts) == 0x248249e4203c2305U);
}
