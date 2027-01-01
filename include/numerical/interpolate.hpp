/*!
 * \file interpolate.hpp
 * \brief Piecewise polynomials and the cubic interpolants built on them, as `scipy.interpolate`'s `PPoly`,
 *        `CubicHermiteSpline`, `CubicSpline`, `PchipInterpolator` and `Akima1DInterpolator`: the coefficients each
 *        interval's local power basis, highest degree first, evaluated as SciPy's `_ppoly` evaluates them (the powers
 *        of `x − x[i]` accumulated term by term, not Horner's rule), and the interpolants' derivatives and coefficients
 *        computed in NumPy's order of operations, a complex value's by NumPy's complex arithmetic.
 */
#ifndef NUMERICAL_INTERPOLATE_HPP
#define NUMERICAL_INTERPOLATE_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "banded.hpp"
#include "factorizations.hpp"
#include "parallel.hpp"
#include "tensor.hpp"
#include "tensor_ops.hpp"

namespace numerical {

  //! \brief A value a piecewise polynomial takes: a double or a complex double, as SciPy's `PPoly`.
  template <typename T>
  concept piecewise_value = std::same_as<T, double> || std::same_as<T, std::complex<double>>;

  //! \brief What a piecewise polynomial is past its breakpoints, as SciPy's `extrapolate`: a NaN, its end
  //!        intervals' polynomials, or itself again, the breakpoints' span its period.
  enum class extrapolation
  {
    none,     //!< `extrapolate=False`: a NaN.
    extend,   //!< `extrapolate=True`: the first interval's polynomial below, the last's above.
    periodic, //!< `extrapolate='periodic'`.
  };

  namespace detail {

    //! \brief `a · b` of two reals.
    [[nodiscard]] inline double numpy_product(double a,
                                              double b)
    {
      return a * b;
    }

    //! \brief `a · b` as NumPy multiplies two complex numbers, `(ac − bd, ad + bc)`, each product rounded (one of them a
    //!        real made complex here, so that NumPy's fused builds round alike).
    [[nodiscard]] inline std::complex<double> numpy_product(const std::complex<double>& a,
                                                            const std::complex<double>& b)
    {
      return numpy_multiply(a, b, false);
    }

    //! \brief `a / b` of two reals.
    [[nodiscard]] inline double numpy_quotient(double a,
                                               double b)
    {
      return a / b;
    }

    //! \brief `a / b` as NumPy divides two complex numbers (Smith's method: \ref numpy_divide); a real divisor `(d, 0)`
    //!        scales by `1 / d`, not dividing, as NumPy's does (its fused builds round alike: the ratio is zero).
    [[nodiscard]] inline std::complex<double> numpy_quotient(const std::complex<double>& a,
                                                             const std::complex<double>& b)
    {
      return numpy_divide(a, b, false);
    }

    //! \brief `v · (−1)` as the hardware multiplies: the opposite, a NaN as it is (the compilers' `−v` flips its sign).
    [[nodiscard]] inline double times_minus_one(double v)
    {
      return std::isnan(v) ? v : -v;
    }

    //! \brief `v · (±1)` as NumPy multiplies an array by the integer 1 or −1 (−1 where \p negative): a NaN kept.
    [[nodiscard]] inline double numpy_signed(double v,
                                             bool   negative)
    {
      return negative ? times_minus_one(v) : v;
    }

    //! \brief The \ref numpy_signed of a complex number: `v · (±1 + 0i)`, each part by `±1` and the other's by `0`, added (a
    //!        NaN part spreads).
    [[nodiscard]] inline std::complex<double> numpy_signed(const std::complex<double>& v,
                                                           bool                        negative)
    {
      const double re {negative ? times_minus_one(v.real()) : v.real()};
      const double im {negative ? times_minus_one(v.imag()) : v.imag()};
      return {re - (v.imag() * 0.0), (v.real() * 0.0) + im};
    }

    /*!
     * \brief The interval of the sorted \p x (of \p count, at least 2) holding \p at, as SciPy's
     *        `find_interval_ascending` and `_descending`: the last breakpoint not past \p at (not below it on a
     *        descending \p x), the last interval closed at its end; below and above the first and the last intervals
     *        where \p extrapolate, else −1, as for a NaN.
     */
    [[nodiscard]] inline std::ptrdiff_t piecewise_interval(const double* x,
                                                           std::size_t   count,
                                                           double        at,
                                                           bool          extrapolate)
    {
      const double first         {x[0]};
      const double last          {x[count - 1]};
      const auto   last_interval {static_cast<std::ptrdiff_t>(count) - 2};
      if (last >= first) {
        if (!(first <= at && at <= last)) {
          if (extrapolate && at < first) {
            return 0;
          }
          return extrapolate && at > last ? last_interval : -1;
        }
        return at == last ? last_interval : std::distance(x, std::upper_bound(x, x + count, at)) - 1;
      }
      if (!(last <= at && at <= first)) {
        if (extrapolate && at > first) {
          return 0;
        }
        return extrapolate && at < last ? last_interval : -1;
      }
      return at == last ? last_interval : std::distance(x, std::upper_bound(x, x + count, at, std::greater<> {})) - 1;
    }

    //! \brief `res + term · factor`, each product rounded: an unfused build's, and every complex term.
    template <bool Fused, piecewise_value T>
    requires(!Fused || !std::same_as<T, double>)
    [[nodiscard]] T plus_term(const T& res,
                              const T& term,
                              double   factor)
    {
      return res + numpy_product(term, T {factor});
    }

    //! \brief `res + term · factor` of a real term in one multiply-add, as SciPy's arm64 builds contract it.
    template <bool Fused, piecewise_value T>
    requires(Fused && std::same_as<T, double>)
    [[nodiscard]] T plus_term(const T& res,
                              const T& term,
                              double   factor)
    {
      return std::fma(term, factor, res);
    }

    /*!
     * \brief The \p dx-th derivative (an antiderivative of order `−dx` for a negative \p dx, its constants zero) at
     *        `x[i] + s` of the polynomial of \p degrees coefficients at \p c, \p stride apart, highest first. SciPy's
     *        `evaluate_poly1`: `Σ c[k − 1 − j] · s^(j − dx) · (j! / (j − dx)!)`, the power and the factor built up term
     *        by term, the products in its order. \p Fused adds each real term as one multiply-add of its factor,
     *        `fma(c · z, factor, res)`, as SciPy's arm64 builds contract it (a complex term is not contracted).
     */
    template <bool Fused, piecewise_value T>
    [[nodiscard]] T local_polynomial(double      s,
                                     const T*    c,
                                     std::size_t degrees,
                                     std::size_t stride,
                                     int         dx)
    {
      T res {};
      T z   {1.0};
      for (int k {0}; k < -dx; ++k) {
        z = numpy_product(z, T {s});
      }
      for (int kp {0}; std::cmp_less(kp, degrees); ++kp) {
        double prefactor {1.0};
        if (dx > 0) {
          if (kp < dx) {
            continue;
          }
          for (int k {kp}; k > kp - dx; --k) {
            prefactor *= k;
          }
        }
        for (int k {kp}; k < kp - dx; ++k) {
          prefactor /= k + 1;
        }
        const T term {numpy_product(c[(degrees - static_cast<std::size_t>(kp) - 1) * stride], z)};
        res = plus_term<Fused>(res, term, prefactor);
        if (std::cmp_less(kp, degrees - 1)) { // SciPy's `kp >= dx` too: always, past the `continue`
          z = numpy_product(z, T {s});
        }
      }
      return res;
    }

    //! \brief `a mod b` as NumPy's and Python's `%` take it: the sign of \p b, `+0` with it where it divides.
    [[nodiscard]] inline double floored_remainder(double a,
                                                  double b)
    {
      double mod {std::fmod(a, b)};
      if (mod != 0.0) {
        if ((b < 0.0) != (mod < 0.0)) {
          mod += b;
        }
        return mod;
      }
      return std::copysign(0.0, b);
    }

    //! \brief NumPy's `divmod(a, b)` of two doubles: the floored quotient (rounded where `(a − mod) / b` misses it),
    //!        `a / b` for a zero \p b.
    [[nodiscard]] inline double floored_quotient(double a,
                                                 double b)
    {
      if (b == 0.0) {
        return a / b;
      }
      const double mod {std::fmod(a, b)};
      double       div {(a - mod) / b};
      if (mod != 0.0 && (b < 0.0) != (mod < 0.0)) {
        div -= 1.0;
      }
      if (div == 0.0) {
        return std::copysign(0.0, a / b);
      }
      double floor {std::floor(div)};
      if (div - floor > 0.5) {
        floor += 1.0;
      }
      return floor;
    }

    //! \brief `(a)_n = a (a + 1) ⋯ (a + n − 1)` as SciPy's `poch` multiplies it, from the last factor down.
    [[nodiscard]] inline double rising_factorial(double a,
                                                 int    n)
    {
      double r {1.0};
      for (int m {n}; m >= 1; --m) {
        r *= a + (m - 1);
      }
      return r;
    }
  } // namespace detail

  /*!
   * \brief A piecewise polynomial in the local power basis, as SciPy's `PPoly`: between `x[i]` and `x[i + 1]`,
   *        `Σ_j c[j, i, …] (x − x[i])^(k − 1 − j)`, for every trailing index `…` of the coefficients at once. The
   *        breakpoints rise or fall (repeats allowed); each interval is closed on the left, the last also on the right.
   */
  template <piecewise_value T>
  class piecewise_polynomial
  {
  public:

    /*!
     * \brief From the coefficients `(k, m, …)` (`k ≥ 1` of them for each of `m` intervals) and the `m + 1`
     *        breakpoints, sorted either way; \p fused where its real terms are each one multiply-add, as SciPy's
     *        arm64 builds evaluate them (\ref detail::local_polynomial), else each product rounded.
     * \throws dimension_error If the coefficients have fewer than 2 axes or none along the first, or the breakpoints
     *         are fewer than 2 or not one more than the intervals.
     * \throws argument_error If the breakpoints neither rise nor fall throughout.
     */
    piecewise_polynomial(tensor<T>           coefficients,
                         std::vector<double> breakpoints,
                         extrapolation       extrapolate = extrapolation::extend,
                         bool                fused       = false)
      : c_(coefficients.contiguous() ? std::move(coefficients) : coefficients.materialized()), x_(std::move(breakpoints)),
        extrapolate_(extrapolate), fused_(fused)
    {
      if (c_.shape().size() < 2 || c_.shape()[0] == 0) {
        throw dimension_error("piecewise_polynomial: the coefficients need 2 axes and a first of at least one");
      }
      if (x_.size() < 2 || c_.shape()[1] != x_.size() - 1) {
        throw dimension_error("piecewise_polynomial: the breakpoints must be 2 or more, one more than the intervals");
      }
      const bool rises {std::ranges::adjacent_find(x_, [](double a, double b) { return !(a <= b); }) == x_.end()};
      const bool falls {std::ranges::adjacent_find(x_, [](double a, double b) { return !(a >= b); }) == x_.end()};
      if (!rises && !falls) {
        throw argument_error("piecewise_polynomial: the breakpoints must be increasing or decreasing");
      }
    }

    //! \brief The coefficients, `(k, m, …)`.
    [[nodiscard]] const tensor<T>& coefficients() const noexcept
    {
      return c_;
    }

    //! \brief The breakpoints.
    [[nodiscard]] const std::vector<double>& breakpoints() const noexcept
    {
      return x_;
    }

    //! \brief What the polynomial is past its breakpoints.
    [[nodiscard]] extrapolation extrapolates() const noexcept
    {
      return extrapolate_;
    }

    //! \brief Whether each real term is one multiply-add, as SciPy's arm64 builds take it.
    [[nodiscard]] bool fuses() const noexcept
    {
      return fused_;
    }

    //! \brief The polynomials of each interval: `k`.
    [[nodiscard]] std::size_t degrees() const noexcept
    {
      return c_.shape()[0];
    }

    //! \brief The values of the trailing axes: the polynomials of one interval.
    [[nodiscard]] std::size_t columns() const noexcept
    {
      return c_.size() / (c_.shape()[0] * c_.shape()[1]);
    }

    /*!
     * \brief The \p nu-th derivative at every point of \p points, of shape `points.shape + c.shape[2:]`, as SciPy's
     *        `PPoly.__call__`: each interval's polynomial differentiated alone, a NaN point (or one past the
     *        breakpoints, without extrapolation) NaN. A periodic polynomial takes each point into its period first.
     *        The points are split among the threads, each point's answer its own.
     * \throws argument_error If \p nu is negative.
     */
    [[nodiscard]] tensor<T> operator()(const tensor<double>& points,
                                       int                   nu = 0) const
    {
      return (*this)(points, nu, extrapolate_);
    }

    //! \brief The \p nu-th derivative at every point of \p points, extrapolated as \p extrapolate says.
    [[nodiscard]] tensor<T> operator()(const tensor<double>& points,
                                       int                   nu,
                                       extrapolation         extrapolate) const
    {
      if (nu < 0) {
        throw argument_error("piecewise_polynomial: the order of a derivative cannot be negative");
      }
      const tensor<double> flat   {points.contiguous() ? points : points.materialized()};
      const std::size_t    count  {flat.size()};
      const double*        at     {flat.origin()};
      const std::size_t    n      {columns()};
      const std::size_t    k      {degrees()};
      const std::size_t    m      {c_.shape()[1]};
      buffer<T>            out(detail::checked_mul(count, n));
      T*                   into   {out.data()};
      const T*             c      {c_.origin()};
      const std::size_t    chunks {(count + detail::elementwise_chunk - 1) / detail::elementwise_chunk};
      detail::parallel_for(chunks, detail::elementwise_chunk * (n * k + 16), [&](std::size_t part) {
                             const std::size_t last {std::min(count, (part + 1) * detail::elementwise_chunk)};
                             for (std::size_t i {part * detail::elementwise_chunk}; i < last; ++i) {
                               const double x {extrapolate == extrapolation::periodic
                                                 ? wrapped(at[i])
                                                 : at[i]};
                               const std::ptrdiff_t interval {detail::piecewise_interval(x_.data(), x_.size(), x,
                                                                                         extrapolate == extrapolation::extend)};
                               if (interval < 0) {
                                 std::fill_n(into + (i * n), n, T {std::numeric_limits<double>::quiet_NaN()});
                                 continue;
                               }
                               const auto j {static_cast<std::size_t>(interval)};
                               for (std::size_t column {0}; column < n; ++column) {
                                 into[(i * n) + column] = local(x - x_[j], c + (j * n) + column, k, m * n, nu);
                               }
                             }
                           });
      std::vector<std::size_t> shape {points.shape()};
      shape.insert(shape.end(), c_.shape().begin() + 2, c_.shape().end());
      return tensor<T> {std::move(shape), std::move(out)};
    }

    /*!
     * \brief The \p nu-th derivative, as SciPy's `PPoly.derivative`: the coefficients of degree below \p nu dropped
     *        (a zero polynomial if none is left), the others multiplied by the falling factorial of their degree;
     *        the antiderivative of order `−nu` for a negative \p nu.
     */
    [[nodiscard]] piecewise_polynomial derivative(int nu = 1) const
    {
      if (nu < 0) {
        return antiderivative(-nu);
      }
      const std::size_t        k                          {degrees()};
      const std::size_t        row                        {c_.size() / k};
      const auto               drop                       {static_cast<std::size_t>(nu)};
      const std::size_t        kept                       {drop < k ? k - drop : 0};
      std::vector<std::size_t> shape                      {c_.shape()};
      shape[0] = std::max<std::size_t>(kept, 1);
      buffer<T> c(detail::checked_mul(shape[0], row), T   {});
      for (std::size_t j {0}; j < kept; ++j) {
        const double factor {detail::rising_factorial(static_cast<double>(kept - j), nu)};
        for (std::size_t e {0}; e < row; ++e) {
          c[(j * row) + e] = detail::numpy_product(c_.origin()[(j * row) + e], T {factor});
        }
      }
      return piecewise_polynomial {tensor<T> {std::move(shape), std::move(c)}, x_, extrapolate_, fused_};
    }

    /*!
     * \brief The \p nu-th antiderivative, as SciPy's `PPoly.antiderivative`: each coefficient divided by the rising
     *        factorial of its degree, \p nu degrees added, the constants then set interval after interval so that the
     *        antiderivative and its derivatives below \p nu are continuous (SciPy's `fix_continuity`), zero at the
     *        first breakpoint. A periodic polynomial's antiderivative is not periodic: it does not extrapolate. The
     *        derivative of order `−nu` for a non-positive \p nu.
     */
    [[nodiscard]] piecewise_polynomial antiderivative(int nu = 1) const
    {
      if (nu <= 0) {
        return derivative(-nu);
      }
      const std::size_t        k     {degrees()};
      const std::size_t        m     {c_.shape()[1]};
      const std::size_t        n     {columns()};
      const std::size_t        row   {m * n};
      const auto               added                     {static_cast<std::size_t>(nu)};
      std::vector<std::size_t> shape                     {c_.shape()};
      shape[0] = k + added;
      buffer<T> c(detail::checked_mul(shape[0], row), T  {});
      for (std::size_t j {0}; j < k; ++j) {
        const double factor {detail::rising_factorial(static_cast<double>(k - j), nu)};
        for (std::size_t e {0}; e < row; ++e) {
          c[(j * row) + e] = detail::numpy_quotient(c_.origin()[(j * row) + e], T {factor});
        }
      }
      const std::size_t degrees_now {k + added};
      detail::parallel_for(n, m * degrees_now * added * degrees_now, [&](std::size_t column) {
                             for (std::size_t i {1}; i + 1 < x_.size(); ++i) {
                               for (int dx {nu - 1}; dx >= 0; --dx) {
                                 T res {local(x_[i] - x_[i - 1], c.data() + ((i - 1) * n) + column, degrees_now, row, dx)};
                                 for (int kp {0}; kp < dx; ++kp) {
                                   res = detail::numpy_quotient(res, T {static_cast<double>(kp + 1)});
                                 }
                                 c[((degrees_now - static_cast<std::size_t>(dx) - 1) * row) + (i * n) + column] = res;
                               }
                             }
                           });
      return piecewise_polynomial {tensor<T> {std::move(shape), std::move(c)}, x_,
                                   extrapolate_ == extrapolation::periodic ? extrapolation::none : extrapolate_, fused_};
    }

    /*!
     * \brief The integral from \p a to \p b, of shape `c.shape[2:]`, as SciPy's `PPoly.integrate`: each interval's
     *        antiderivative between its ends, summed from the first interval to the last, negated for `b < a` (and
     *        for falling breakpoints); NaN past the breakpoints without extrapolation. A periodic polynomial's
     *        integral is its whole periods' (one period's times their count) and the rest's, wrapped into the period.
     * \throws argument_error If \p a or \p b is a NaN (SciPy's "Integral bounds not in order").
     */
    [[nodiscard]] tensor<T> integrate(double a,
                                      double b) const
    {
      return integrate(a, b, extrapolate_);
    }

    //! \brief The integral from \p a to \p b, extrapolated as \p extrapolate says.
    [[nodiscard]] tensor<T> integrate(double        a,
                                      double        b,
                                      extrapolation extrapolate) const
    {
      if (std::isnan(a) || std::isnan(b)) {
        throw argument_error("piecewise_polynomial: integral bounds not in order");
      }
      const bool reversed {b < a};
      if (reversed) {
        std::swap(a, b);
      }
      std::vector<T> total;
      if (extrapolate == extrapolation::periodic) {
        const double xs       {std::min(x_.front(), x_.back())}; // falling breakpoints in rising order
        const double xe       {std::max(x_.front(), x_.back())};
        const double period   {xe - xs};
        const double interval {b - a};
        const double periods  {detail::floored_quotient(interval, period)};
        const double left     {detail::floored_remainder(interval, period)};
        if (periods > 0.0) {
          total = integral(xs, xe, false);
          for (T& v : total) {
            v = detail::numpy_product(v, T {periods});
          }
        }
        else {
          total.assign(columns(), T {});
        }
        a = std::min(xs + detail::floored_remainder(a - xs, period), xe); // no further, by a rounding
        b = a + left;
        const std::vector<T> rest {integral(a, std::min(b, xe), false)};
        std::ranges::transform(total, rest, total.begin(), std::plus<> {});
        if (b > xe) {
          const std::vector<T> wrapped {integral(xs, std::clamp(((xs + left) + a) - xe, xs, xe), false)};
          std::ranges::transform(total, wrapped, total.begin(), std::plus<> {});
        }
      }
      else {
        total = integral(a, b, extrapolate == extrapolation::extend);
      }
      std::ranges::transform(total, total.begin(), [reversed](const T& v) { return detail::numpy_signed(v, reversed); });
      return tensor<T> {std::vector<std::size_t>(c_.shape().begin() + 2, c_.shape().end()), buffer<T>(total.begin(), total.end())};
    }

  private:

    //! \brief \p x brought into the breakpoints' interval by a whole number of its lengths, and no further by a rounding.
    [[nodiscard]] double wrapped(double x) const
    {
      const double first {x_.front()};
      const double last  {x_.back()};
      const double point {first + detail::floored_remainder(x - first, last - first)};
      return std::clamp(point, std::min(first, last), std::max(first, last)); // a NaN, which compares with neither, as it is
    }

    //! \brief SciPy's `_ppoly.integrate` for `a ≤ b`: each column's sum of its intervals' antiderivatives' rises.
    [[nodiscard]] std::vector<T> integral(double a,
                                          double b,
                                          bool   extrapolate) const
    {
      const std::size_t n         {columns()};
      const std::size_t k         {degrees()};
      const std::size_t row       {c_.shape()[1] * n};
      const bool        ascending {x_.back() >= x_.front()};
      if (!ascending) {
        std::swap(a, b);
      }
      const std::ptrdiff_t start    {detail::piecewise_interval(x_.data(), x_.size(), a, extrapolate)};
      const std::ptrdiff_t end      {detail::piecewise_interval(x_.data(), x_.size(), b, extrapolate)};
      std::vector<T>       out(n, T {std::numeric_limits<double>::quiet_NaN()});
      if (start < 0 || end < 0) {
        return out;
      }
      const T* c {c_.origin()};
      for (std::size_t column {0}; column < n; ++column) {
        T total {};
        for (auto i {static_cast<std::size_t>(start)}; std::cmp_less_equal(i, end); ++i) {
          const T* here {c + (i * n) + column};
          const T  vb   {local(std::cmp_equal(i, end) ? b - x_[i] : x_[i + 1] - x_[i], here, k, row, -1)};
          const T  va   {local(std::cmp_equal(i, start) ? a - x_[i] : 0.0, here, k, row, -1)};
          total = total + (vb - va);
        }
        out[column] = ascending ? total : -total;
      }
      return out;
    }

    //! \brief \ref detail::local_polynomial, fused or not as this polynomial is.
    [[nodiscard]] T local(double      s,
                          const T*    c,
                          std::size_t degrees,
                          std::size_t stride,
                          int         dx) const
    {
      return fused_ ? detail::local_polynomial<true>(s, c, degrees, stride, dx) : detail::local_polynomial<false>(s, c, degrees, stride, dx);
    }

    tensor<T>           c_;           //!< The coefficients, `(k, m, …)`, row-major.
    std::vector<double> x_;           //!< The breakpoints.
    extrapolation       extrapolate_; //!< Past the breakpoints.
    bool                fused_;       //!< Each real term one multiply-add.
  };


  namespace detail {

    //! \brief Whether \p v is finite.
    [[nodiscard]] inline bool finite_value(double v)
    {
      return std::isfinite(v);
    }

    //! \brief Whether both parts of \p v are finite.
    [[nodiscard]] inline bool finite_value(const std::complex<double>& v)
    {
      return std::isfinite(v.real()) && std::isfinite(v.imag());
    }

    //! \brief Whether every value of \p v is finite.
    template <piecewise_value T>
    [[nodiscard]] bool all_finite_values(const tensor<T>& v)
    {
      const tensor<T> flat {v.contiguous() ? v : v.materialized()};
      return std::all_of(flat.origin(), flat.origin() + flat.size(), [](const T& e) { return finite_value(e); });
    }

    /*!
     * \brief SciPy's `prepare_input`: \p y `(n, …)` for the 2 or more points \p x, finite and strictly increasing,
     *        \p y finite; its messages.
     * \throws dimension_error       If \p x has fewer than 2 points or \p y is not `(n, …)`.
     * \throws argument_error If \p x is not finite or not strictly increasing.
     * \throws non_finite_error      If \p y is not finite.
     */
    template <piecewise_value T>
    void require_samples(const std::vector<double>& x,
                         const tensor<T>&           y,
                         const char*                name)
    {
      if (x.size() < 2 || y.shape().empty() || y.shape()[0] != x.size()) {
        throw dimension_error(std::string {name} + ": y must be (n, ...) for n >= 2 points x");
      }
      if (!std::ranges::all_of(x, [](double v) { return std::isfinite(v); })) {
        throw argument_error("`x` must contain only finite values.");
      }
      if (!all_finite_values(y)) {
        throw non_finite_error("`y` must contain only finite values.");
      }
      if (std::ranges::adjacent_find(x, [](double a, double b) { return !(b - a > 0.0); }) != x.end()) {
        throw argument_error("`x` must be strictly increasing sequence.");
      }
    }
  } // namespace detail

  /*!
   * \brief The cubic Hermite interpolant of the values \p y and the derivatives \p dydx at the strictly increasing
   *        \p x, as SciPy's `CubicHermiteSpline`: \p y and \p dydx of shape `(n, …)`, the `n` points first; each
   *        interval's cubic, from `Δx`, the slope `Δy / Δx` and `t = (y'ᵢ + y'ᵢ₊₁ − 2 slope) / Δx`, the coefficients
   *        `t / Δx`, `(slope − y'ᵢ) / Δx − t`, `y'ᵢ`, `yᵢ`, each rounded in NumPy's order (a complex value divided
   *        by NumPy's complex division).
   * \throws dimension_error       If \p x has fewer than 2 points or \p y and \p dydx are not `(n, …)` alike.
   * \throws argument_error If \p x is not finite or not strictly increasing.
   * \throws non_finite_error      If \p y or \p dydx is not finite (SciPy's refusal: an interpolant whose derivatives
   *         overflow is refused here).
   */
  template <piecewise_value T>
  [[nodiscard]] piecewise_polynomial<T> cubic_hermite_spline(const std::vector<double>& x,
                                                             const tensor<T>&           y,
                                                             const tensor<T>&           dydx,
                                                             extrapolation              extrapolate = extrapolation::extend,
                                                             bool                       fused       = false)
  {
    detail::require_samples(x, y, "cubic_hermite_spline");
    if (dydx.shape() != y.shape()) {
      throw dimension_error("cubic_hermite_spline: y and dydx must be (n, ...) alike");
    }
    if (!detail::all_finite_values(dydx)) {
      throw non_finite_error("`dydx` must contain only finite values.");
    }
    const std::size_t n       {x.size()};
    const std::size_t columns {y.size() / n};
    const tensor<T>   flat_y  {y.contiguous() ? y : y.materialized()};
    const tensor<T>   flat_d  {dydx.contiguous() ? dydx : dydx.materialized()};
    const T*          at      {flat_y.origin()};
    const T*          slopes  {flat_d.origin()};
    const std::size_t row     {(n - 1) * columns};
    buffer<T>         c(4 * row);
    for (std::size_t i {0}; i + 1 < n; ++i) {
      const T dx {x[i + 1] - x[i]};
      for (std::size_t column {0}; column < columns; ++column) {
        const std::size_t here  {(i * columns) + column};
        const std::size_t next  {here + columns};
        const T           slope {detail::numpy_quotient(at[next] - at[here], dx)};
        const T           t     {detail::numpy_quotient((slopes[here] + slopes[next]) - detail::numpy_product(T {2.0}, slope), dx)};
        c[here]               = detail::numpy_quotient(t, dx);
        c[row + here]         = detail::numpy_quotient(slope - slopes[here], dx) - t;
        c[(2 * row) + here]   = slopes[here];
        c[(3 * row) + here]   = at[here];
      }
    }
    std::vector<std::size_t> shape {y.shape()};
    shape[0] = n - 1;
    shape.insert(shape.begin(), 4);
    return piecewise_polynomial<T> {tensor<T> {std::move(shape), std::move(c)}, x, extrapolate, fused};
  }

  /*!
   * \brief A cubic spline's condition at one end, as SciPy's `bc_type`: not-a-knot (the third derivative continuous
   *        at the second point), periodic (both ends alike), or the first or second derivative given, one value for
   *        each column of the values.
   */
  template <piecewise_value T>
  struct spline_end
  {
    //! \brief The kind of condition.
    enum class kind
    {
      not_a_knot, //!< `'not-a-knot'`.
      periodic,   //!< `'periodic'`: both ends.
      first,      //!< `(1, value)`: the first derivative (`'clamped'`: zero).
      second,     //!< `(2, value)`: the second derivative (`'natural'`: zero).
    };

    kind           condition {kind::not_a_knot}; //!< The condition.
    std::vector<T> value     {};                 //!< The derivative, for each column (`first` and `second`).
  };

  namespace detail {

    //! \brief `3 · (a · p + b · q)`, NumPy's order and complex products: SciPy's right-hand sides.
    template <piecewise_value T>
    [[nodiscard]] T three_times_sum(double   a,
                                    const T& p,
                                    double   b,
                                    const T& q)
    {
      return numpy_product(T {3.0}, numpy_product(T {a}, p) + numpy_product(T {b}, q));
    }

    /*!
     * \brief The derivatives of SciPy's `CubicSpline` at its points, `(n, columns)` row-major: the slopes \p slope
     *        (`(n − 1, columns)`) and \p dx between the \p x, the ends' conditions \p start and \p end.
     */
    template <piecewise_value T>
    [[nodiscard]] buffer<T> spline_derivatives(const std::vector<double>& x,
                                               const std::vector<double>& dx,
                                               const T*                   y,
                                               const buffer<T>&           slope,
                                               std::size_t                columns,
                                               spline_end<T>              start,
                                               spline_end<T>              end)
    {
      using kind = typename spline_end<T>::kind;
      const std::size_t n {x.size()};
      if (n == 2) {
        for (spline_end<T>* side : {&start, &end}) {
          if (side->condition == kind::not_a_knot || side->condition == kind::periodic) {
            *side = spline_end<T> {kind::first, std::vector<T>(slope.begin(), slope.begin() + static_cast<std::ptrdiff_t>(columns))};
          }
        }
      }
      buffer<T> s(n * columns);
      if (n == 3 && start.condition == kind::not_a_knot && end.condition == kind::not_a_knot) {
        matrix<T> a {3, 3, buffer<T> {T {1.0}, T {1.0}, T {}, T {dx[1]}, T {2.0 * (dx[0] + dx[1])}, T {dx[0]}, T {}, T {1.0}, T {1.0}}};
        buffer<T> b(3 * columns);
        for (std::size_t column {0}; column < columns; ++column) {
          b[column]                 = numpy_product(T {2.0}, slope[column]);
          b[columns + column]       = three_times_sum(dx[0], slope[columns + column], dx[1], slope[column]);
          b[(2 * columns) + column] = numpy_product(T {2.0}, slope[columns + column]);
        }
        const matrix<T> solved {solve(std::move(a), matrix<T> {3, columns, std::move(b)})};
        std::copy(solved.begin(), solved.end(), s.begin());
        return s;
      }
      if (n == 3 && start.condition == kind::periodic) {
        for (std::size_t column {0}; column < columns; ++column) {
          const T over {numpy_quotient(slope[column], T {dx[0]}) + numpy_quotient(slope[columns + column], T {dx[1]})};
          const T t    {numpy_quotient(over, T {(1.0 / dx[0]) + (1.0 / dx[1])})};
          for (std::size_t i {0}; i < 3; ++i) {
            s[(i * columns) + column] = t;
          }
        }
        return s;
      }
      // SciPy's band as gtsv takes it (its diagonals d, du above and dl below): 2 (Δxⱼ₋₁ + Δxⱼ) inside, Δxⱼ₋₁ above
      // and Δxⱼ₊₁ below; solved as SciPy solves it (check_finite=False: no entry refused)
      buffer<T> d(n, T      {});
      buffer<T> du(n - 1, T {});
      buffer<T> dl(n - 1, T {});
      for (std::size_t j {1}; j + 1 < n; ++j) {
        d[j]      = T {2.0 * (dx[j - 1] + dx[j])};
        du[j]     = T {dx[j - 1]};
        dl[j - 1] = T {dx[j]};
      }
      buffer<T> b(n * columns);
      for (std::size_t i {1}; i + 1 < n; ++i) {
        for (std::size_t column {0}; column < columns; ++column) {
          b[(i * columns) + column] = three_times_sum(dx[i], slope[((i - 1) * columns) + column], dx[i - 1], slope[(i * columns) + column]);
        }
      }
      if (start.condition == kind::periodic) {
        // the last point's row dropped (it is the first's); the corner Δxₙ₋₂ of the first row and the last solved for
        // apart: two solves of the inner m = n − 2 rows, for the right-hand sides and for the corner's column
        const std::size_t m {n - 2};
        d[0]  = T {2.0 * (dx[n - 2] + dx[0])};
        du[0] = T {dx[n - 2]};
        for (std::size_t column {0}; column < columns; ++column) {
          b[column]                 = three_times_sum(dx[0], slope[((n - 2) * columns) + column], dx[n - 2], slope[column]);
          b[(m * columns) + column] = three_times_sum(dx[n - 2], slope[((n - 3) * columns) + column], dx[n - 3], slope[((n - 2) * columns) + column]);
        }
        const auto solved {[&](buffer<T> rhs) {
                             buffer<T> inner_dl(dl.data(), dl.data() + (m - 1));
                             buffer<T> inner_d(d.data(), d.data() + m);
                             buffer<T> inner_du(du.data(), du.data() + (m - 1));
                             tridiagonal_solve(inner_dl, inner_d, inner_du, rhs, m, columns);
                             return rhs;
                           }};
        buffer<T> corner(m * columns, T {});
        for (std::size_t column {0}; column < columns; ++column) {
          corner[column]                       = T {-dx[0]};
          corner[((m - 1) * columns) + column] = T {-dx[n - 4]};
        }
        const buffer<T> s1      {solved(buffer<T>(b.data(), b.data() + (m * columns)))};
        const buffer<T> s2      {solved(std::move(corner))};
        const double    a_m1_0  {dx[n - 3]};
        const double    a_m1_m2 {dx[n - 2]};
        const double    a_m1_m1 {2.0 * (dx[n - 2] + dx[n - 3])};
        for (std::size_t column {0}; column < columns; ++column) {
          const T first_1     {s1[column]};
          const T last_1      {s1[((m - 1) * columns) + column]};
          const T numerator   {(b[(m * columns) + column] - numpy_product(T {a_m1_0}, first_1)) - numpy_product(T {a_m1_m2}, last_1)};
          const T denominator {(T {a_m1_m1} + numpy_product(T {a_m1_0}, s2[column])) + numpy_product(T {a_m1_m2}, s2[((m - 1) * columns) + column])};
          const T s_m1        {numpy_quotient(numerator, denominator)};
          for (std::size_t i {0}; i < m; ++i) {
            s[(i * columns) + column] = s1[(i * columns) + column] + numpy_product(s_m1, s2[(i * columns) + column]);
          }
          s[(m * columns) + column]       = s_m1;
          s[((n - 1) * columns) + column] = s[column];
        }
        return s;
      }
      // the ends' rows: d and du for the first, dl and d for the last
      const auto ends {[&](const spline_end<T>& side, bool first) {
                         T&                diagonal {first ? d[0] : d[n - 1]};
                         T&                beside   {first ? du[0] : dl[n - 2]};
                         const std::size_t row      {first ? 0 : n - 1};
                         const double      h        {first ? dx[0] : dx[n - 2]};
                         if (side.condition == kind::not_a_knot) {
                           const double span {first ? x[2] - x[0] : x[n - 1] - x[n - 3]};
                           diagonal = T {first ? dx[1] : dx[n - 3]};
                           beside   = T {span};
                           for (std::size_t column {0}; column < columns; ++column) {
                             T near {};
                             if (first) {
                               near = numpy_product(T {(dx[0] + (2.0 * span)) * dx[1]}, slope[column]) + numpy_product(T {dx[0] * dx[0]}, slope[columns + column]);
                             }
                             else {
                               near = numpy_product(T {dx[n - 2] * dx[n - 2]}, slope[((n - 3) * columns) + column])
                                      + numpy_product(T {((2.0 * span) + dx[n - 2]) * dx[n - 3]}, slope[((n - 2) * columns) + column]);
                             }
                             b[(row * columns) + column] = numpy_quotient(near, T {span});
                           }
                           return;
                         }
                         if (side.condition == kind::first) {
                           diagonal = T {1.0};
                           beside   = T {};
                           std::copy(side.value.begin(), side.value.end(), b.begin() + static_cast<std::ptrdiff_t>(row * columns));
                           return;
                         }
                         diagonal = T {2.0 * h};
                         beside   = T {h};
                         for (std::size_t column {0}; column < columns; ++column) {
                           const T rise {first ? y[columns + column] - y[column] : y[((n - 1) * columns) + column] - y[((n - 2) * columns) + column]};
                           b[(row * columns) + column] = numpy_product(numpy_product(T {first ? -0.5 : 0.5}, side.value[column]), T {h * h}) + numpy_product(T {3.0}, rise);
                         }
                       }};
      ends(start, true);
      ends(end, false);
      tridiagonal_solve(dl, d, du, b, n, columns);
      return b;
    }
  } // namespace detail

  /*!
   * \brief The cubic spline through the values \p y at the strictly increasing \p x, twice continuously
   *        differentiable, as SciPy's `CubicSpline`: \p y `(n, …)`, the points first; \p start and \p end the ends'
   *        conditions (both periodic or neither); the derivatives at the points by SciPy's tridiagonal system (LAPACK's
   *        `gtsv`, \ref solve_banded; for three points not-a-knot at both ends, its dense solve; periodic, the
   *        corner's two solves), then \ref cubic_hermite_spline. Two points not-a-knot or periodic take the line
   *        through them.
   * \throws dimension_error       If \p x has fewer than 2 points or \p y is not `(n, …)`, or a given derivative has not
   *         one value per column.
   * \throws argument_error If \p x is not finite or not strictly increasing, or only one end is periodic.
   * \throws non_finite_error      If \p y, or the derivatives the system gives, are not finite.
   */
  template <piecewise_value T>
  [[nodiscard]] piecewise_polynomial<T> cubic_spline(const std::vector<double>& x,
                                                     const tensor<T>&           y,
                                                     const spline_end<T>&       start,
                                                     const spline_end<T>&       end,
                                                     extrapolation              extrapolate = extrapolation::extend,
                                                     bool                       fused       = false)
  {
    using kind = typename spline_end<T>::kind;
    detail::require_samples(x, y, "cubic_spline");
    if ((start.condition == kind::periodic) != (end.condition == kind::periodic)) {
      throw argument_error("cubic_spline: a periodic condition holds at both ends");
    }
    const std::size_t n       {x.size()};
    const std::size_t columns {y.size() / n};
    for (const spline_end<T>* side : {&start, &end}) {
      if ((side->condition == kind::first || side->condition == kind::second) && side->value.size() != columns) {
        throw dimension_error("cubic_spline: a given derivative needs one value per column");
      }
    }
    const tensor<T>     flat {y.contiguous() ? y : y.materialized()};
    const T*            at   {flat.origin()};
    std::vector<double> dx(n - 1);
    buffer<T>           slope((n - 1) * columns);
    for (std::size_t i {0}; i + 1 < n; ++i) {
      dx[i] = x[i + 1] - x[i];
      for (std::size_t column {0}; column < columns; ++column) {
        slope[(i * columns) + column] = detail::numpy_quotient(at[((i + 1) * columns) + column] - at[(i * columns) + column], T {dx[i]});
      }
    }
    buffer<T> s {columns == 0 ? buffer<T>(0) : detail::spline_derivatives(x, dx, at, slope, columns, start, end)};
    return cubic_hermite_spline(x, flat, tensor<T> {y.shape(), std::move(s)}, extrapolate, fused);
  }

  namespace detail {

    //! \brief `numpy.sign`: −1, 0 (signed as \p v) or 1, a NaN for a NaN.
    [[nodiscard]] inline double numpy_sign(double v)
    {
      if (v > 0.0) {
        return 1.0;
      }
      if (v < 0.0) {
        return -1.0;
      }
      return v == 0.0 ? v : std::numeric_limits<double>::quiet_NaN();
    }

    /*!
     * \brief SciPy's `PchipInterpolator._edge_case`: the one-sided three-point derivative at an end, from the end
     *        interval's \p h0 and slope \p m0 and the next one's \p h1 and \p m1, zero where its sign is not the
     *        slope's, `3 m0` where the slopes' signs differ and it is past three times the end slope.
     */
    [[nodiscard]] inline double pchip_end(double h0,
                                          double h1,
                                          double m0,
                                          double m1)
    {
      const double d {((((2.0 * h0) + h1) * m0) - (h0 * m1)) / (h0 + h1)};
      if (numpy_sign(d) != numpy_sign(m0)) {
        return 0.0;
      }
      if (numpy_sign(m0) != numpy_sign(m1) && std::abs(d) > 3.0 * std::abs(m0)) {
        return 3.0 * m0;
      }
      return d;
    }
  } // namespace detail

  /*!
   * \brief The monotone cubic interpolant of the real values \p y at the strictly increasing \p x, as SciPy's
   *        `PchipInterpolator` (Fritsch and Butland's derivatives): \p y `(n, …)`, the points first; at an inner point
   *        zero where the slopes on either side differ in sign or one is zero, else their weighted harmonic mean;
   *        at an end the one-sided three-point formula (\ref detail::pchip_end); two points take their line.
   * \throws dimension_error       If \p x has fewer than 2 points or \p y is not `(n, …)`.
   * \throws argument_error If \p x is not finite or not strictly increasing.
   * \throws non_finite_error      If \p y, or the derivatives, are not finite.
   */
  [[nodiscard]] inline piecewise_polynomial<double> pchip(const std::vector<double>& x,
                                                          const tensor<double>&      y,
                                                          extrapolation              extrapolate = extrapolation::extend,
                                                          bool                       fused       = false)
  {
    detail::require_samples(x, y, "pchip");
    const std::size_t    n       {x.size()};
    const std::size_t    columns {y.size() / n};
    const tensor<double> flat    {y.contiguous() ? y : y.materialized()};
    const double*        at      {flat.origin()};
    std::vector<double>  h(n - 1);
    buffer<double>       m((n - 1) * columns);
    for (std::size_t i {0}; i + 1 < n; ++i) {
      h[i] = x[i + 1] - x[i];
      for (std::size_t column {0}; column < columns; ++column) {
        m[(i * columns) + column] = (at[((i + 1) * columns) + column] - at[(i * columns) + column]) / h[i];
      }
    }
    buffer<double> d(n * columns, 0.0);
    for (std::size_t column {0}; column < columns; ++column) {
      if (n == 2) {
        d[column]           = m[column];
        d[columns + column] = m[column];
        continue;
      }
      for (std::size_t i {0}; i + 2 < n; ++i) {
        const double before {m[(i * columns) + column]};
        const double after  {m[((i + 1) * columns) + column]};
        if (detail::numpy_sign(after) != detail::numpy_sign(before) || after == 0.0) { // SciPy's `before == 0` too: of the same sign
          continue;
        }
        const double w1 {(2.0 * h[i + 1]) + h[i]};
        const double w2 {h[i + 1] + (2.0 * h[i])};
        d[((i + 1) * columns) + column] = 1.0 / (((w1 / before) + (w2 / after)) / (w1 + w2));
      }
      d[column]                       = detail::pchip_end(h[0], h[1], m[column], m[columns + column]);
      d[((n - 1) * columns) + column] = detail::pchip_end(h[n - 2], h[n - 3], m[((n - 2) * columns) + column], m[((n - 3) * columns) + column]);
    }
    return cubic_hermite_spline(x, flat, tensor<double> {y.shape(), std::move(d)}, extrapolate, fused);
  }

  /*!
   * \brief Akima's interpolant of the real values \p y at the strictly increasing \p x, as SciPy's
   *        `Akima1DInterpolator` (`method='makima'` where \p modified): \p y `(n, …)`, the points first; the slopes
   *        extended by two on each side linearly, each point's derivative their mean weighted by the differences of
   *        the slopes beyond (and, modified, their sums' moduli), the mean of the two nearest where the weights are
   *        past `10⁻⁹` of the largest of all the columns'. Two points take their line. SciPy's default is not to
   *        extrapolate.
   * \throws dimension_error       If \p x has fewer than 2 points or \p y is not `(n, …)`.
   * \throws argument_error If \p x is not finite or not strictly increasing.
   * \throws non_finite_error      If \p y, or the derivatives, are not finite.
   */
  [[nodiscard]] inline piecewise_polynomial<double> akima(const std::vector<double>& x,
                                                          const tensor<double>&      y,
                                                          bool                       modified    = false,
                                                          extrapolation              extrapolate = extrapolation::none,
                                                          bool                       fused       = false)
  {
    detail::require_samples(x, y, "akima");
    const std::size_t    n       {x.size()};
    const std::size_t    columns {y.size() / n};
    const tensor<double> flat    {y.contiguous() ? y : y.materialized()};
    const double*        at      {flat.origin()};
    buffer<double>       t(n * columns, 0.0);
    // m: the n − 1 slopes at rows 2 to n, two rows extended on each side
    buffer<double> m((n + 3) * columns);
    const auto     slope {[&](std::size_t r, std::size_t column) -> double& { return m[(r * columns) + column]; }};
    for (std::size_t i {0}; i + 1 < n; ++i) {
      const double h {x[i + 1] - x[i]};
      for (std::size_t column {0}; column < columns; ++column) {
        slope(i + 2, column) = (at[((i + 1) * columns) + column] - at[(i * columns) + column]) / h;
      }
    }
    if (n == 2) {
      for (std::size_t column {0}; column < columns; ++column) {
        t[column]           = slope(2, column);
        t[columns + column] = slope(2, column);
      }
      return cubic_hermite_spline(x, flat, tensor<double> {y.shape(), std::move(t)}, extrapolate, fused);
    }
    for (std::size_t column {0}; column < columns; ++column) {
      slope(1, column)     = (2.0 * slope(2, column)) - slope(3, column);
      slope(0, column)     = (2.0 * slope(1, column)) - slope(2, column);
      slope(n + 1, column) = (2.0 * slope(n, column)) - slope(n - 1, column);
      slope(n + 2, column) = (2.0 * slope(n + 1, column)) - slope(n, column);
    }
    const auto weight {[&](std::size_t r, std::size_t column) {
                         const double difference {std::abs(slope(r + 1, column) - slope(r, column))};
                         return modified ? difference + (0.5 * std::abs(slope(r + 1, column) + slope(r, column))) : difference;
                       }};
    buffer<double> f1(n * columns);
    buffer<double> f2(n * columns);
    buffer<double> f12(n * columns);
    double         largest {-std::numeric_limits<double>::infinity()};
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t column {0}; column < columns; ++column) {
        const std::size_t e {(i * columns) + column};
        t[e]    = 0.5 * (slope(i + 3, column) + slope(i, column));
        f1[e]   = weight(i + 2, column);
        f2[e]   = weight(i, column);
        f12[e]  = f1[e] + f2[e];
        largest = std::isnan(largest) || std::isnan(f12[e]) ? std::numeric_limits<double>::quiet_NaN() : std::max(largest, f12[e]);
      }
    }
    const double floor {1e-9 * largest};
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t column {0}; column < columns; ++column) {
        const std::size_t e {(i * columns) + column};
        if (f12[e] > floor) {
          t[e] = slope(i + 1, column) + ((f2[e] / f12[e]) * (slope(i + 2, column) - slope(i + 1, column)));
        }
      }
    }
    return cubic_hermite_spline(x, flat, tensor<double> {y.shape(), std::move(t)}, extrapolate, fused);
  }
} // namespace numerical

#endif // NUMERICAL_INTERPOLATE_HPP
