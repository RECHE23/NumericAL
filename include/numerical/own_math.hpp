/*!
 * \file own_math.hpp
 * \brief The real elementary functions by \ref elementary.hpp's tables and IEEE 754's operations alone, and the choice between
 *        them and the C library's: the same bits wherever `+`, `−`, `×`, `/`, `sqrt` and `fma` round as IEEE 754 says. Each
 *        within an ulp of the exact value where that is a normal number.
 */
#ifndef NUMERICAL_OWN_MATH_HPP
#define NUMERICAL_OWN_MATH_HPP

#include "core/floating_point.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

// A function kept out of its callers, in the spelling each compiler takes.
#if !defined(NUMERICAL_OUT_OF_LINE)
#  if defined(_MSC_VER) && !defined(__clang__)
#    define NUMERICAL_OUT_OF_LINE __declspec(noinline)
#  else
#    define NUMERICAL_OUT_OF_LINE [[gnu::noinline]] // NOLINT(cppcoreguidelines-macro-usage): an attribute, which no function can stand for
#  endif
#endif

#include "elementary.hpp"
#include "reproducible.hpp"
#include "x86.hpp"

namespace numerical::detail {

  /*!
   * \brief \p x · 2^\p e rounded once, as C's `ldexp`: macOS's rounds a subnormal result twice. The powers of two of the
   *        slow path are exact, its last product rounds.
   */
  template <std::floating_point T>
  [[nodiscard]] inline T scaled_once(T   x,
                                     int e)
  {
    const T scaled {std::ldexp(x, e)};
    if (!(std::abs(scaled) <= std::numeric_limits<T>::min()) || x == T {0}) {
      return scaled;
    }
    int          exponent {0};
    const double part     {std::frexp(static_cast<double>(x), &exponent)};
    const auto   total    {static_cast<std::int64_t>(exponent) + e};
    if constexpr (sizeof(T) < sizeof(double)) {
      return static_cast<T>(total < -1000 ? std::copysign(0.0, part) : std::ldexp(part, static_cast<int>(total)));
    }
    return static_cast<T>(total < -1100 ? std::copysign(0.0, part) : std::ldexp(part, static_cast<int>(total) + 1000) * 0x1p-1000);
  }

  //! \brief An unrounded number, `high` + `low`, |low| at most half an ulp of high.
  struct number_pair
  {
    double high {0.0}; //!< The number rounded.
    double low  {0.0}; //!< What `high` leaves out.
  };

  //! \brief \p a + \p b as a pair.
  [[nodiscard]] inline number_pair pair_of(double a,
                                           double b) noexcept
  {
    number_pair out {};
    two_sum(a, b, out.high, out.low);
    return out;
  }

  //! \brief \p a · \p b as a pair (exact but where it underflows).
  [[nodiscard]] inline number_pair pair_product(double a,
                                                double b) noexcept
  {
    const double product {a * b};
    return {.high = product, .low = std::fma(a, b, -product)};
  }

  //! \brief \p a / \p b, to some 2⁻¹⁰⁴ of it.
  [[nodiscard]] inline number_pair pair_quotient(const number_pair& a,
                                                 const number_pair& b) noexcept
  {
    const double quotient {a.high / b.high};
    const double residual {std::fma(-quotient, b.high, a.high)};
    return pair_of(quotient, std::fma(-quotient, b.low, residual + a.low) / b.high);
  }

  //! \brief The square root of \p a, 0 or more, to some 2⁻¹⁰⁴ of it.
  [[nodiscard]] inline number_pair pair_sqrt(const number_pair& a) noexcept
  {
    const double root {std::sqrt(a.high)};
    if (root == 0.0) {
      return {};
    }
    return pair_of(root, (std::fma(-root, root, a.high) + a.low) / (2.0 * root));
  }

  //! \brief ln(\p u + \p u_low) for \p u positive and finite and |u_low| at most half an ulp of it.
  [[nodiscard]] inline number_pair pair_log(double u,
                                            double u_low) noexcept
  {
    const bool   subnormal {u < std::numeric_limits<double>::min()};
    double       sum       {};
    double       small     {};
    log_parts(subnormal ? u * 0x1p54 : u, subnormal ? 0.0 : u_low, sum, small);
    if (subnormal) {
      const number_pair shifted {pair_of(sum, -54.0 * log_ln2_high)}; // the product exact
      return pair_of(shifted.high, shifted.low + std::fma(-54.0, log_ln2_low, small));
    }
    return pair_of(sum, small);
  }

  //! \brief What a logarithm of \p x is where \p x is not positive and finite: −∞ at ±0, +∞ at +∞, NaN elsewhere.
  [[nodiscard]] inline double log_edge(double x) noexcept
  {
    if (x == 0.0) {
      return -std::numeric_limits<double>::infinity();
    }
    return x > 0.0 || std::isnan(x) ? x : std::numeric_limits<double>::quiet_NaN();
  }

  //! \brief Whether \p x is positive and finite.
  [[nodiscard]] inline bool positive_finite(double x) noexcept
  {
    return x > 0.0 && x <= std::numeric_limits<double>::max();
  }

  //! \brief ln(\p x).
  [[nodiscard]] inline double own_log(double x) noexcept
  {
    return positive_finite(x) ? pair_log(x, 0.0).high : log_edge(x);
  }

  //! \brief ln(\p x) times \p high + \p low, 1 / ln of the base.
  [[nodiscard]] inline double own_log_scaled(double x,
                                             double high,
                                             double low) noexcept
  {
    if (!positive_finite(x)) {
      return log_edge(x);
    }
    const number_pair log     {pair_log(x, 0.0)};
    const number_pair product {pair_product(log.high, high)};
    return product.high + std::fma(log.low, high, std::fma(log.high, low, product.low));
  }

  //! \brief The scale of the natural logarithm: none.
  struct natural_scale {};

  //! \brief 1 / ln of a logarithm's base, `high` + `low`.
  struct log_scale
  {
    double high {}; //!< The `double` nearest.
    double low  {}; //!< What `high` leaves out.
  };

  //! \brief 1 / ln 2.
  inline constexpr log_scale log2_scale {.high = 0x1.71547652b82fep+0, .low = 0x1.777d0ffda0d24p-56};

  //! \brief 1 / ln 10.
  inline constexpr log_scale log10_scale {.high = 0x1.bcb7b1526e50ep-2, .low = 0x1.95355baaafad3p-57};

  //! \brief log₂(\p x), exact at the powers of two.
  [[nodiscard]] inline double own_log2(double x) noexcept
  {
    return own_log_scaled(x, log2_scale.high, log2_scale.low);
  }

  //! \brief log₁₀(\p x), exact at the powers of ten.
  [[nodiscard]] inline double own_log10(double x) noexcept
  {
    return own_log_scaled(x, log10_scale.high, log10_scale.low);
  }

#ifdef NUMERICAL_EXP_NEON
  //! \brief A natural logarithm's parts \p sum + \p small rounded, as \ref own_log does, in each lane.
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE float64x2_t rounded_log(float64x2_t sum,
                                                                float64x2_t small,
                                                                natural_scale /*scale*/) noexcept
  {
    return vaddq_f64(sum, small);
  }

  //! \brief A natural logarithm's parts \p sum + \p small by \p scale, rounded, as \ref own_log_scaled does, in each lane.
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE float64x2_t rounded_log(float64x2_t      sum,
                                                                float64x2_t      small,
                                                                const log_scale& scale) noexcept
  {
    const float64x2_t by      {vdupq_n_f64(scale.high)};
    float64x2_t       high    {};
    float64x2_t       low     {};
    two_sum(sum, small, high, low);
    const float64x2_t product {vmulq_f64(high, by)};
    const float64x2_t left    {vfmaq_f64(vnegq_f64(product), high, by)};
    return vaddq_f64(product, vfmaq_f64(vfmaq_f64(left, high, vdupq_n_f64(scale.low)), low, by));
  }

  //! \brief The logarithm by \p scale of each lane of \p x, normal numbers above 0: \ref own_log's operations or \ref
  //!        own_log_scaled's.
  template <typename Scale>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE float64x2_t log_of_normal(float64x2_t  x,
                                                                  const Scale& scale) noexcept
  {
    float64x2_t sum   {};
    float64x2_t small {};
    log_parts(x, vdupq_n_f64(0.0), sum, small);
    return rounded_log(sum, small, scale);
  }

#else
  //! \brief A natural logarithm's parts \p sum + \p small rounded, as \ref own_log does.
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE double rounded_log(double sum,
                                                           double small,
                                                           natural_scale /*scale*/) noexcept
  {
    return sum + small;
  }

  //! \brief A natural logarithm's parts \p sum + \p small by \p scale, rounded, as \ref own_log_scaled does.
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE double rounded_log(double           sum,
                                                           double           small,
                                                           const log_scale& scale) noexcept
  {
    double high          {};
    double low           {};
    two_sum(sum, small, high, low);
    const double product {high * scale.high};
    const double left    {std::fma(high, scale.high, -product)};
    return product + std::fma(low, scale.high, std::fma(high, scale.low, left));
  }

  //! \brief The logarithm by \p scale of \p x, a normal number above 0: \ref own_log's operations or \ref own_log_scaled's,
  //!        without a branch.
  template <typename Scale>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE double log_of_normal(double       x,
                                                             const Scale& scale) noexcept
  {
    double sum   {};
    double small {};
    log_parts(x, 0.0, sum, small);
    return rounded_log(sum, small, scale);
  }

#endif

  //! \brief \ref own_log of any \p x.
  [[nodiscard]] inline double log_by(double x,
                                     natural_scale /*scale*/) noexcept
  {
    return own_log(x);
  }

  //! \brief \ref own_log_scaled of any \p x.
  [[nodiscard]] inline double log_by(double           x,
                                     const log_scale& scale) noexcept
  {
    return own_log_scaled(x, scale.high, scale.low);
  }

  //! \brief The elements a function's own kernel takes at once.
  inline constexpr std::size_t own_block {64};

  //! \brief A whole block of `double`s.
  using own_block_values = std::array<double, own_block>;

  //! \brief Whether \p x is outside [\p from, \p to), both above 0, the least and the greatest a kernel takes.
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::uint64_t outside(double x,
                                                              double from,
                                                              double to) noexcept
  {
    const auto least {std::bit_cast<std::uint64_t>(from)}; // the bits of numbers above 0 are in their order, a negative one's past them
    return static_cast<std::uint64_t>(std::bit_cast<std::uint64_t>(x) - least >= std::bit_cast<std::uint64_t>(to) - least);
  }

  /*!
   * \brief \p kernel's function of the \p count doubles at \p in into \p out, which may be \p in: `kernel.block` for the blocks
   *        whose elements it takes, all of them (`kernel.odd` 0), `kernel.each` one by one in the others and in a short last one.
   */
  template <typename Kernel>
  NUMERICAL_ALWAYS_INLINE void own_run(const double* in,
                                       double*       out,
                                       std::size_t   count,
                                       const Kernel& kernel) noexcept
  {
    constexpr std::size_t few {16}; // under which a whole block costs more than its elements one by one
    own_block_values      x   {};   // whole blocks, apart from what is read and written: loops GCC vectorises at -O2
    own_block_values      y   {};
    for (std::size_t first {0}; first < count; first += own_block) {
      const std::size_t size {std::min(own_block, count - first)};
      if (size < own_block) {
        x.fill(0.5); // which every kernel takes
      }
      std::copy_n(in + first, size, x.begin());
      std::uint64_t odd {0};
      for (std::size_t i {0}; i < own_block; ++i) {
        odd |= kernel.odd(x[i]);
      }
      if (odd != 0 || size < few) {
        for (std::size_t i {0}; i < size; ++i) {
          y[i] = kernel.each(x[i]);
        }
      }
      else {
        kernel.block(x, y);
      }
      std::copy_n(y.begin(), size, out + first);
    }
  }

  //! \brief \ref own_run's kernel of \ref own_log, or by a \ref log_scale of \ref own_log_scaled, over the normal numbers above 0.
  template <typename Scale>
  struct log_kernel
  {
    Scale scale {}; //!< The logarithm's.

    //! \brief Whether \p x is not a normal number above 0.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::uint64_t odd(double x) const noexcept
    {
      return outside(x, std::numeric_limits<double>::min(), std::numeric_limits<double>::infinity());
    }

    //! \brief The logarithm of any \p x.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE double each(double x) const noexcept
    {
      return log_by(x, scale);
    }

    //! \brief The logarithms of \p x into \p y.
    NUMERICAL_ALWAYS_INLINE void block(const own_block_values& x,
                                       own_block_values&       y) const noexcept
    {
#ifdef NUMERICAL_EXP_NEON
      for (std::size_t i {0}; i < own_block; i += 2) {
        vst1q_f64(y.data() + i, log_of_normal(vld1q_f64(x.data() + i), scale));
      }
#else
      for (std::size_t i {0}; i < own_block; ++i) {
        y[i] = log_of_normal(x[i], scale);
      }
#endif
    }
  };

  //! \brief exp(\p x): \ref table_exp where the result is a number other than 0, 0 below.
  [[nodiscard]] inline double own_exp(double x) noexcept
  {
    return x < -746.0 ? 0.0 : table_exp(x);
  }

  //! \brief exp(\p x + \p low), |low| at most half an ulp of \p x.
  [[nodiscard]] inline double own_exp_pair(double x,
                                           double low) noexcept
  {
    if (x < -746.0) {
      return 0.0;
    }
    if (x > 710.0) {
      return std::numeric_limits<double>::infinity();
    }
    constexpr double shifter {0x1.8p52};
    const double     z       {std::fma(x, exp_inv_ln2_128, shifter)};
    const double     k       {z - shifter};
    const double     r       {std::fma(-k, exp_ln2_128_low, std::fma(-k, exp_ln2_128_high, x)) + low};
    return exp_scaled(std::bit_cast<std::int64_t>(z) - std::bit_cast<std::int64_t>(shifter), r);
  }

  //! \brief 2^\p x: \ref table_exp2 where the result is a number other than 0, 0 below.
  [[nodiscard]] inline double own_exp2(double x) noexcept
  {
    return x < -1076.0 ? 0.0 : table_exp2(x);
  }

  //! \brief Whether \p y is an odd integer.
  [[nodiscard]] inline bool odd_integer(double y) noexcept
  {
    return std::fabs(std::fmod(y, 2.0)) == 1.0;
  }

  //! \brief \p x to the power \p y for \p x of ±0 or an infinity and \p y neither 0 nor NaN, as C's Annex F has it.
  [[nodiscard]] inline double pow_of_edge(double x,
                                          double y) noexcept
  {
    const double magnitude {(x == 0.0) == (y > 0.0) ? 0.0 : std::numeric_limits<double>::infinity()};
    return std::signbit(x) && odd_integer(y) ? -magnitude : magnitude;
  }

  //! \brief \p x to the power \p y, as C's Annex F has it at the edges: exp(y ln |x|), the logarithm and the product pairs.
  [[nodiscard]] inline double own_pow(double x,
                                      double y) noexcept
  {
    if (y == 0.0 || x == 1.0) {
      return 1.0;
    }
    if (std::isnan(x) || std::isnan(y)) {
      return x + y;
    }
    const double magnitude {std::fabs(x)};
    if (std::isinf(y)) {
      if (magnitude == 1.0) {
        return 1.0;
      }
      return (magnitude > 1.0) == (y > 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
    }
    if (x == 0.0 || std::isinf(x)) {
      return pow_of_edge(x, y);
    }
    if (x < 0.0 && std::trunc(y) != y) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const number_pair log     {pair_log(magnitude, 0.0)};
    const number_pair product {pair_product(y, log.high)};
    const double      power   {own_exp_pair(product.high, std::fma(y, log.low, product.low))};
    return x < 0.0 && odd_integer(y) ? -power : power;
  }

  /*!
   * \brief The cube root of \p x, a normal number above 0, within an ulp: a third of the exponent and of the leading bits, off by
   *        a thirtieth at most, brought within 2^-24 by a polynomial for (t³ / x)^(-1/3), and to rounding by one step of Halley's.
   */
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE double cbrt_of_normal(double x) noexcept
  {
    const std::uint64_t third {((std::bit_cast<std::uint64_t>(x) >> 32U) * 0xaaaaaaabU) >> 33U}; // of the upper half, exactly
    const double        t     {std::bit_cast<double>((third + 715092163U) << 32U)};
    const double        u     {std::fma(t * t, t / x, -1.0)};
    const double        upper {std::fma(std::fma(0x1.2a93e56628cf0p-3, u, -0x1.64dc5a715c6fbp-3), u, 0x1.c718d28246017p-3)};
    const double        near  {t * std::fma(std::fma(upper, u, -0x1.555480f726337p-2), u, 0x1.00000011a920bp+0)};
    const double        other {x / (near * near)}; // near, were it the root
    return std::fma(near, (other - near) / (near + near + other), near);
  }

  //! \brief The cube root of \p x, within an ulp: \ref cbrt_of_normal, a subnormal scaled by 2^54.
  [[nodiscard]] inline double own_cbrt(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!positive_finite(magnitude)) {
      return x;
    }
    const double root {magnitude < std::numeric_limits<double>::min() ? cbrt_of_normal(magnitude * 0x1p54) * 0x1p-18 : cbrt_of_normal(magnitude)};
    return std::copysign(root, x);
  }

  //! \brief atan(\p a / \p b) for 0 ≤ a ≤ b, b positive.
  [[nodiscard]] inline number_pair pair_atan(const number_pair& a,
                                             const number_pair& b) noexcept
  {
    const number_pair ratio {pair_quotient(a, b)};
    double            sum   {};
    double            small {};
    atan_parts(ratio.high, ratio.low, sum, small);
    return {.high = sum, .low = small};
  }

  //! \brief The angle in [0, π] of the point (\p x, \p y), y 0 or more, both finite and not both 0, neither so small that a
  //!        product of theirs underflows; \p x_negative the sign of its abscissa, whose magnitude \p x is.
  [[nodiscard]] inline double angle_of(const number_pair& y,
                                       const number_pair& x,
                                       bool               x_negative) noexcept
  {
    const bool        steep {y.high > x.high};
    const number_pair part  {steep ? pair_atan(x, y) : pair_atan(y, x)};
    if (!steep && !x_negative) {
      return part.high + part.low;
    }
    const double      turns {steep ? 1.0 : 2.0};           // quarter turns
    const double      sign  {steep && x_negative ? 1.0 : -1.0};
    const number_pair sum   {pair_of(turns * half_pi_parts[0], sign * part.high)};
    return sum.high + std::fma(turns, half_pi_parts[1], std::fma(sign, part.low, sum.low));
  }

  //! \brief atan2(\p y, \p x), as C's Annex F has it at the edges.
  [[nodiscard]] inline double own_atan2(double y,
                                        double x) noexcept
  {
    if (std::isnan(x) || std::isnan(y)) {
      return x + y;
    }
    double a {std::fabs(y)};
    double b {std::fabs(x)};
    if (std::isinf(a) || std::isinf(b)) { // the same angle, of finite numbers
      a = std::isinf(a) ? 1.0 : 0.0;
      b = std::isinf(b) ? 1.0 : 0.0;
    }
    const bool x_negative {std::signbit(x)};
    if (a == 0.0) {
      return std::copysign(x_negative ? 2.0 * half_pi_parts[0] : 0.0, y);
    }
    if (!x_negative && a < b * 0x1p-27) { // atan(q) − q under half an ulp of q
      return std::copysign(a / b, y);
    }
    const double scale {std::fmax(a, b) < 0x1p-400 ? 0x1p600 : 1.0};
    return std::copysign(angle_of({.high = a * scale, .low = 0.0}, {.high = b * scale, .low = 0.0}, x_negative), y);
  }

  //! \brief 1 − \p x² for |x| ≤ 1.
  [[nodiscard]] inline number_pair one_less_square(double x) noexcept
  {
    const number_pair square {pair_product(x, x)};
    const number_pair rest   {pair_of(1.0, -square.high)};
    return pair_of(rest.high, rest.low - square.low);
  }

  //! \brief asin(\p x), the angle of (√(1 − x²), x).
  [[nodiscard]] inline double own_asin(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!(magnitude <= 1.0)) {
      return std::isnan(x) ? x : std::numeric_limits<double>::quiet_NaN();
    }
    if (magnitude < 0x1p-27) {
      return x;
    }
    return std::copysign(angle_of({.high = magnitude, .low = 0.0}, pair_sqrt(one_less_square(x)), false), x);
  }

  //! \brief acos(\p x), the angle of (x, √(1 − x²)).
  [[nodiscard]] inline double own_acos(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!(magnitude <= 1.0)) {
      return std::isnan(x) ? x : std::numeric_limits<double>::quiet_NaN();
    }
    return angle_of(pair_sqrt(one_less_square(x)), {.high = magnitude, .low = 0.0}, x < 0.0);
  }

  //! \brief ln(\p x + √(x² + \p one)) for one of ±1 and \p x from 2⁻²⁷ (from 1 where one is −1) to 2²⁸.
  [[nodiscard]] inline double log_of_sum(double x,
                                         double one) noexcept
  {
    const number_pair square {pair_product(x, x)};
    const number_pair moved  {pair_of(square.high, one)};
    const number_pair root   {pair_sqrt(pair_of(moved.high, moved.low + square.low))};
    const number_pair sum    {pair_of(root.high, x)};
    const number_pair whole  {pair_of(sum.high, sum.low + root.low)};
    return pair_log(whole.high, whole.low).high;
  }

  //! \brief ln(2 \p x) for \p x positive and finite.
  [[nodiscard]] inline double log_of_double(double x) noexcept
  {
    const number_pair log {pair_log(x, 0.0)};
    const number_pair sum {pair_of(log.high, log_ln2_high)};
    return sum.high + (sum.low + (log.low + log_ln2_low));
  }

  //! \brief asinh(\p x).
  [[nodiscard]] inline double own_asinh(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!(magnitude >= 0x1p-27) || std::isinf(x)) { // NaN fails the comparison
      return x;
    }
    return std::copysign(magnitude >= 0x1p28 ? log_of_double(magnitude) : log_of_sum(magnitude, 1.0), x);
  }

  //! \brief A block of \ref number_pair, their parts apart.
  struct own_block_pairs
  {
    own_block_values high {}; //!< The `high`s.
    own_block_values low  {}; //!< The `low`s.
  };

  //! \brief \ref pair_sqrt of each of \p a, above 0, in place: the square roots by vectors where the compiler would call the C
  //!        library's for its `errno`.
  NUMERICAL_ALWAYS_INLINE void block_sqrt(own_block_pairs& a) noexcept
  {
    own_block_values roots {};
#if defined(NUMERICAL_EXP_NEON)
    for (std::size_t i {0}; i < own_block; i += 2) {
      vst1q_f64(roots.data() + i, vsqrtq_f64(vld1q_f64(a.high.data() + i)));
    }
#elif defined(NUMERICAL_X86_COMPILED)
    for (std::size_t i {0}; i < own_block; i += 2) {
      _mm_storeu_pd(roots.data() + i, _mm_sqrt_pd(_mm_loadu_pd(a.high.data() + i)));
    }
#else
    for (std::size_t i {0}; i < own_block; ++i) {
      roots[i] = std::sqrt(a.high[i]);
    }
#endif
    for (std::size_t i {0}; i < own_block; ++i) {
      const double      root {roots[i]};
      const number_pair pair {pair_of(root, (std::fma(-root, root, a.high[i]) + a.low[i]) / (2.0 * root))};
      a.high[i] = pair.high;
      a.low[i]  = pair.low;
    }
  }

  //! \brief \ref own_run's kernel of \ref own_asin, over 2⁻²⁷ ≤ |x| < 1. Its operations, both of \ref angle_of's octants computed.
  struct asin_kernel
  {
    //! \brief Whether the block's operations do not hold for \p x.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::uint64_t odd(double x) const noexcept
    {
      return outside(std::fabs(x), 0x1p-27, 1.0);
    }

    //! \brief asin of any \p x.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE double each(double x) const noexcept
    {
      return own_asin(x);
    }

    //! \brief The arcsines of \p x into \p y.
    NUMERICAL_ALWAYS_INLINE void block(const own_block_values& x,
                                       own_block_values&       y) const noexcept
    {
      own_block_pairs cosine {};
      for (std::size_t i {0}; i < own_block; ++i) {
        const number_pair square {one_less_square(x[i])};
        cosine.high[i] = square.high;
        cosine.low[i]  = square.low;
      }
      block_sqrt(cosine);
      for (std::size_t i {0}; i < own_block; ++i) {
        const double      sine  {std::fabs(x[i])};
        const double      high  {cosine.high[i]};
        const double      low   {cosine.low[i]};
        const bool        steep {sine > high};
        const number_pair part  {pair_atan({.high = blend(steep, high, sine), .low = blend(steep, low, 0.0)},
                                           {.high = blend(steep, sine, high), .low = blend(steep, 0.0, low)})};
        const number_pair rest  {pair_of(half_pi_parts[0], -part.high)};
        const double      far   {rest.high + std::fma(1.0, half_pi_parts[1], std::fma(-1.0, part.low, rest.low))};
        y[i] = std::copysign(blend(steep, far, part.high + part.low), x[i]);
      }
    }
  };

  //! \brief \ref own_run's kernel of \ref own_asinh, over 2⁻²⁷ ≤ |x| < 2²⁸, by \ref log_of_sum's operations.
  struct asinh_kernel
  {
    //! \brief Whether the block's operations do not hold for \p x.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::uint64_t odd(double x) const noexcept
    {
      return outside(std::fabs(x), 0x1p-27, 0x1p28);
    }

    //! \brief asinh of any \p x.
    [[nodiscard]] NUMERICAL_ALWAYS_INLINE double each(double x) const noexcept
    {
      return own_asinh(x);
    }

    //! \brief The inverse hyperbolic sines of \p x into \p y.
    NUMERICAL_ALWAYS_INLINE void block(const own_block_values& x,
                                       own_block_values&       y) const noexcept
    {
      own_block_pairs whole {};
      for (std::size_t i {0}; i < own_block; ++i) {
        const number_pair square {pair_product(std::fabs(x[i]), std::fabs(x[i]))};
        const number_pair moved  {pair_of(square.high, 1.0)};
        const number_pair under  {pair_of(moved.high, moved.low + square.low)};
        whole.high[i] = under.high;
        whole.low[i]  = under.low;
      }
      block_sqrt(whole);
      for (std::size_t i {0}; i < own_block; ++i) {
        const number_pair sum {pair_of(whole.high[i], std::fabs(x[i]))};
        const number_pair all {pair_of(sum.high, sum.low + whole.low[i])};
        whole.high[i] = all.high;
        whole.low[i]  = all.low;
      }
#ifdef NUMERICAL_EXP_NEON
      for (std::size_t i {0}; i < own_block; i += 2) {
        float64x2_t sum   {};
        float64x2_t small {};
        log_parts(vld1q_f64(whole.high.data() + i), vld1q_f64(whole.low.data() + i), sum, small);
        vst1q_f64(y.data() + i, rounded_log(sum, small, natural_scale {}));
      }
#else
      for (std::size_t i {0}; i < own_block; ++i) {
        double sum   {};
        double small {};
        log_parts(whole.high[i], whole.low[i], sum, small);
        y[i] = rounded_log(sum, small, natural_scale {});
      }
#endif
      for (std::size_t i {0}; i < own_block; ++i) {
        y[i] = std::copysign(y[i], x[i]);
      }
    }
  };

  //! \brief acosh(\p x).
  [[nodiscard]] inline double own_acosh(double x) noexcept
  {
    if (!(x >= 1.0) || std::isinf(x)) {
      return x < 1.0 ? std::numeric_limits<double>::quiet_NaN() : x;
    }
    return x >= 0x1p28 ? log_of_double(x) : log_of_sum(x, -1.0);
  }

  //! \brief atanh(\p x) = ln((1 + x) / (1 − x)) / 2.
  [[nodiscard]] inline double own_atanh(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!(magnitude >= 0x1p-27)) { // NaN fails the comparison
      return x;
    }
    if (magnitude >= 1.0) {
      return magnitude == 1.0 ? std::copysign(std::numeric_limits<double>::infinity(), x) : std::numeric_limits<double>::quiet_NaN();
    }
    const number_pair ratio {pair_quotient(pair_of(1.0, magnitude), pair_of(1.0, -magnitude))};
    return std::copysign(0.5 * pair_log(ratio.high, ratio.low).high, x);
  }

  //! \brief √(\p x² + \p y²), its rounding corrected (Borges); +∞ where one is infinite, though the other be NaN.
  [[nodiscard]] inline double own_hypot(double x,
                                        double y) noexcept
  {
    double a {std::fabs(x)};
    double b {std::fabs(y)};
    if (std::isinf(a) || std::isinf(b)) {
      return std::numeric_limits<double>::infinity();
    }
    if (std::isnan(a) || std::isnan(b)) {
      return a + b;
    }
    if (a < b) {
      std::swap(a, b);
    }
    if (b <= a * 0x1p-27) { // b² / (2 a) is under half an ulp of a
      return a;
    }
    double scale {1.0};
    if (a > 0x1p510) {
      scale = 0x1p600;
    }
    else if (b < 0x1p-450) {
      scale = 0x1p-600;
    }
    a = a / scale;
    b = b / scale;
    const double root    {std::sqrt(std::fma(a, a, b * b))};
    const double root_sq {root * root};
    const double a_sq    {a * a};
    const double excess  {(std::fma(-b, b, root_sq - a_sq) + std::fma(root, root, -root_sq)) - std::fma(a, a, -a_sq)};
    return (root - (excess / (2.0 * root))) * scale;
  }

  //! \brief 1/(2π) after its point, 32 bits an element: one of 0, then the digits (`tools/turn_table.py` derives them).
  inline constexpr std::array<std::uint32_t, 41> turn_digits {
    0U,
    0x28be60dbU, 0x9391054aU, 0x7f09d5f4U, 0x7d4d3770U, 0x36d8a566U, 0x4f10e410U, 0x7f9458eaU, 0xf7aef158U,
    0x6dc91b8eU, 0x909374b8U, 0x01924bbaU, 0x82746487U, 0x3f877ac7U, 0x2c4a69cfU, 0xba208d7dU, 0x4baed121U,
    0x3a671c09U, 0xad17df90U, 0x4e64758eU, 0x60d4ce7dU, 0x272117e2U, 0xef7e4a0eU, 0xc7fe25ffU, 0xf7816603U,
    0xfbcbc462U, 0xd6829b47U, 0xdb4d9fb3U, 0xc9f2c26dU, 0xd3d18fd9U, 0xa797fa8bU, 0x5d49eeb1U, 0xfaf97c5eU,
    0xcf41ce7dU, 0xe294a4baU, 0x9afed7ecU, 0x47e35742U, 0x1580cc11U, 0xbf1edaeaU, 0xfc33ef08U, 0x26bd0d87U,
  };

  //! \brief An angle as \p step · π/32 + r, |r| ≤ π/64 and a little.
  struct reduced_angle
  {
    std::uint64_t step {0}; //!< From 0 to 63.
    number_pair   rest {};  //!< r.
  };

  /*!
   * \brief \p x, finite, from 2²⁰ up, less its whole turns (Payne and Hanek): x = m 2^e, and m times the 256 bits of 1/(2π)
   *        whose products are no whole number of turns, by 32 bits, to 2⁻¹⁷⁰ of a turn; the nearest double to a multiple
   *        of π/2 leaves some 2⁻⁶⁴ of one.
   */
  [[nodiscard]] inline reduced_angle reduce_far_angle(double x) noexcept
  {
    constexpr std::size_t              limbs    {8};
    const auto                         bits     {std::bit_cast<std::uint64_t>(x)};
    const std::uint64_t                mantissa {(bits & 0x000fffffffffffffU) | 0x0010000000000000U};
    const std::size_t                  place    {static_cast<std::size_t>(bits >> 52U) - 1075U + 32U}; // e, past the digits' leading 0
    const std::size_t                  first    {place / 32U};
    const auto                         shift    {static_cast<unsigned>(place % 32U)};
    const std::array<std::uint64_t, 3> m        {(mantissa << shift) & 0xffffffffU, ((mantissa >> 1U) >> (31U - shift)) & 0xffffffffU,
                                                 (mantissa >> 32U) >> (32U - shift)};
    std::array<std::uint64_t, limbs> turn       {}; // the fraction of a turn, 32 bits an element, the highest first
    for (std::size_t i {0}; i < m.size(); ++i) {
      std::uint64_t carry {0};
      for (std::size_t k {limbs}; k-- > 0;) { // digit k times m[i], whose weight is 2^(32 i): at element k − i
        const std::uint64_t product {(m[i] * turn_digits[first + k]) + carry + (k >= i ? turn[k - i] : 0U)};
        carry = product >> 32U;
        if (k >= i) {
          turn[k - i] = product & 0xffffffffU;
        }
      }
    }
    std::uint64_t step  {turn[0] >> 26U};
    turn[0] &= 0x03ffffffU;
    const bool    above {turn[0] >= 0x02000000U}; // the nearer step is the next: what is left to it
    if (above) {
      step = (step + 1U) & 63U;
      std::uint64_t carry {1};
      for (std::size_t k {limbs}; k-- > 0;) {
        const std::uint64_t flipped {((~turn[k]) & 0xffffffffU) + carry};
        turn[k] = flipped & 0xffffffffU;
        carry   = flipped >> 32U;
      }
      turn[0] &= 0x03ffffffU;
    }
    number_pair fraction {}; // of a step
    double      unit     {0x1p-26};
    for (const std::uint64_t digits : turn) {
      const number_pair sum {pair_of(fraction.high, static_cast<double>(digits) * unit)};
      fraction = {.high = sum.high, .low = fraction.low + sum.low};
      unit    *= 0x1p-32;
    }
    const number_pair r    {pair_product(fraction.high, sine_step_parts[0])};
    const number_pair rest {pair_of(r.high, std::fma(fraction.high, sine_step_parts[1], std::fma(fraction.low, sine_step_parts[0], r.low)))};
    return {.step = step, .rest = above ? number_pair {.high = -rest.high, .low = -rest.low} : rest};
  }

  //! \brief \p x, finite, 0 or more, less its nearest multiple of π/32.
  [[nodiscard]] inline reduced_angle reduce_angle(double x) noexcept
  {
    if (x > sine_reduction_bound) {
      return reduce_far_angle(x);
    }
    constexpr double  shifter {0x1.8p52};
    const double      shifted {std::fma(x, sine_inverse_step, shifter)};
    const double      j       {shifted - shifter};
    const number_pair t       {pair_product(-j, sine_step_parts[1])};
    const number_pair r       {pair_of(std::fma(-j, sine_step_parts[0], x), t.high)};
    return {.step = std::bit_cast<std::uint64_t>(shifted) & 63U,
            .rest = {.high = r.high, .low = std::fma(-j, sine_step_parts[2], r.low + t.low)}};
  }

  //! \brief sin, or cos where \p Cosine, of \p angle.
  template <bool Cosine>
  [[nodiscard]] number_pair pair_sine(const reduced_angle& angle) noexcept
  {
    number_pair out {};
    sine_parts(sine_terms_of<Cosine>(4U * angle.step, 0.0), angle.rest.high, angle.rest.low, out.high, out.low);
    return pair_of(out.high, out.low);
  }

  //! \brief sin(\p x), or cos(\p x) where \p Cosine: \ref table_sine to \ref sine_reduction_bound, the same past it from
  //!        \ref reduce_far_angle.
  template <bool Cosine>
  [[nodiscard]] double own_sine(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (magnitude <= sine_reduction_bound) {
      return table_sine<Cosine>(x);
    }
    if (!(magnitude <= std::numeric_limits<double>::max())) {
      return x - x;
    }
    const number_pair sine  {pair_sine<Cosine>(reduce_far_angle(magnitude))};
    return !Cosine && x < 0.0 ? -sine.high : sine.high;
  }

  //! \brief tan(\p x), the sine over the cosine, both pairs.
  [[nodiscard]] inline double own_tan(double x) noexcept
  {
    const double magnitude {std::fabs(x)};
    if (!(magnitude <= std::numeric_limits<double>::max())) {
      return x - x;
    }
    if (magnitude < 0x1p-27) {
      return x;
    }
    const reduced_angle angle {reduce_angle(magnitude)};
    return std::copysign(1.0, x) * pair_quotient(pair_sine<false>(angle), pair_sine<true>(angle)).high;
  }

  //! \brief \ref table_atan, a function of its own.
  [[nodiscard]] inline double own_atan(double x) noexcept
  {
    return table_atan(x);
  }

  //! \brief \ref table_sinh, a function of its own.
  [[nodiscard]] inline double own_sinh(double x) noexcept
  {
    return table_sinh(x);
  }

  //! \brief \ref table_cosh, a function of its own.
  [[nodiscard]] inline double own_cosh(double x) noexcept
  {
    return table_cosh(x);
  }

  //! \brief \ref table_tanh, a function of its own.
  [[nodiscard]] inline double own_tanh(double x) noexcept
  {
    return table_tanh(x);
  }

  //! \brief \ref table_expm1, a function of its own.
  [[nodiscard]] inline double own_expm1(double x) noexcept
  {
    return table_expm1(x);
  }

  //! \brief \ref table_log1p, a function of its own.
  [[nodiscard]] inline double own_log1p(double x) noexcept
  {
    return table_log1p(x);
  }

  /*!
   * \brief The elementary functions the library calls, by their C names: the C library's, or in the reproducible mode this
   *        library's own (\ref numerical::set_reproducible). A `float`'s own is the `double`'s rounded. Those of a complex
   *        number are in \ref complex_math.hpp.
   */
  namespace libm {
#if defined(NUMERICAL_X86_COMPILED) && (!defined(_MSC_VER) || defined(__clang__))
    //! \brief \ref own in a function built for AVX2 and FMA, \p F and all it calls inlined into it: `std::fma` is an instruction
    //!        there, a call of the C library's in code for the base x86-64. The same bits.
    template <auto F, std::floating_point T, std::floating_point... Rest>
    [[gnu::flatten, gnu::noinline]] NUMERICAL_TARGET("avx2,fma") T own_with_fma(T       x,
                                                                                Rest... y)
    {
      return static_cast<T>(F(static_cast<double>(x), static_cast<double>(y)...));
    }

#endif

    //! \brief \p F of \p x and \p y as `T`s, out of line: beside a call of the C library's in a loop, this library's functions
    //!        would take its registers.
    template <auto F, std::floating_point T, std::floating_point... Rest>
    NUMERICAL_OUT_OF_LINE T own(T       x,
                                Rest... y)
    {
#if defined(NUMERICAL_X86_COMPILED) && (!defined(_MSC_VER) || defined(__clang__))
      if (cpu_features().avx2_fma) {
        return own_with_fma<F>(x, y ...);
      }
#endif
      return static_cast<T>(F(static_cast<double>(x), static_cast<double>(y)...));
    }

    //! \brief `std::exp`, or \ref own_exp.
    template <std::floating_point T>
    [[nodiscard]] T exp(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_exp>(x);
      }
      return std::exp(x);
    }

    //! \brief `std::exp2`, or \ref own_exp2.
    template <std::floating_point T>
    [[nodiscard]] T exp2(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_exp2>(x);
      }
      return std::exp2(x);
    }

    //! \brief `std::expm1`, or \ref own_expm1.
    template <std::floating_point T>
    [[nodiscard]] T expm1(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_expm1>(x);
      }
      return std::expm1(x);
    }

    //! \brief `std::log`, or \ref own_log.
    template <std::floating_point T>
    [[nodiscard]] T log(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_log>(x);
      }
      return std::log(x);
    }

    //! \brief `std::log2`, or \ref own_log2.
    template <std::floating_point T>
    [[nodiscard]] T log2(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_log2>(x);
      }
      return std::log2(x);
    }

    //! \brief `std::log10`, or \ref own_log10.
    template <std::floating_point T>
    [[nodiscard]] T log10(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_log10>(x);
      }
      return std::log10(x);
    }

    //! \brief `std::log1p`, or \ref own_log1p.
    template <std::floating_point T>
    [[nodiscard]] T log1p(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_log1p>(x);
      }
      return std::log1p(x);
    }

    //! \brief `std::sin`, or \ref own_sine.
    template <std::floating_point T>
    [[nodiscard]] T sin(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_sine<false>>(x);
      }
      return std::sin(x);
    }

    //! \brief `std::cos`, or \ref own_sine.
    template <std::floating_point T>
    [[nodiscard]] T cos(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_sine<true>>(x);
      }
      return std::cos(x);
    }

    //! \brief `std::tan`, or \ref own_tan.
    template <std::floating_point T>
    [[nodiscard]] T tan(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_tan>(x);
      }
      return std::tan(x);
    }

    //! \brief `std::asin`, or \ref own_asin.
    template <std::floating_point T>
    [[nodiscard]] T asin(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_asin>(x);
      }
      return std::asin(x);
    }

    //! \brief `std::acos`, or \ref own_acos.
    template <std::floating_point T>
    [[nodiscard]] T acos(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_acos>(x);
      }
      return std::acos(x);
    }

    //! \brief `std::atan`, or \ref own_atan.
    template <std::floating_point T>
    [[nodiscard]] T atan(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_atan>(x);
      }
      return std::atan(x);
    }

    //! \brief `std::sinh`, or \ref own_sinh.
    template <std::floating_point T>
    [[nodiscard]] T sinh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_sinh>(x);
      }
      return std::sinh(x);
    }

    //! \brief `std::cosh`, or \ref own_cosh.
    template <std::floating_point T>
    [[nodiscard]] T cosh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_cosh>(x);
      }
      return std::cosh(x);
    }

    //! \brief `std::tanh`, or \ref own_tanh.
    template <std::floating_point T>
    [[nodiscard]] T tanh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_tanh>(x);
      }
      return std::tanh(x);
    }

    //! \brief `std::asinh`, or \ref own_asinh.
    template <std::floating_point T>
    [[nodiscard]] T asinh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_asinh>(x);
      }
      return std::asinh(x);
    }

    //! \brief `std::acosh`, or \ref own_acosh.
    template <std::floating_point T>
    [[nodiscard]] T acosh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_acosh>(x);
      }
      return std::acosh(x);
    }

    //! \brief `std::atanh`, or \ref own_atanh.
    template <std::floating_point T>
    [[nodiscard]] T atanh(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_atanh>(x);
      }
      return std::atanh(x);
    }

    //! \brief `std::cbrt`, or \ref own_cbrt.
    template <std::floating_point T>
    [[nodiscard]] T cbrt(T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_cbrt>(x);
      }
      return std::cbrt(x);
    }

    //! \brief `std::pow`, or \ref own_pow.
    template <std::floating_point T>
    [[nodiscard]] T pow(T x,
                        T y)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_pow>(x, y);
      }
      return std::pow(x, y);
    }

    //! \brief `std::atan2`, or \ref own_atan2.
    template <std::floating_point T>
    [[nodiscard]] T atan2(T y,
                          T x)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_atan2>(y, x);
      }
      return std::atan2(y, x);
    }

    //! \brief `std::hypot`, or \ref own_hypot.
    template <std::floating_point T>
    [[nodiscard]] T hypot(T x,
                          T y)
    {
      if (reproducible()) [[unlikely]] {
        return own<&own_hypot>(x, y);
      }
      return std::hypot(x, y);
    }

    //! \brief `std::abs` of anything but a complex number.
    template <typename T>
    [[nodiscard]] auto abs(const T& x)
    {
      return std::abs(x);
    }
  } // namespace libm
} // namespace numerical::detail

#endif // NUMERICAL_OWN_MATH_HPP
