/*!
 * \file bspline.hpp
 * \brief Splines in the B-spline basis, as `scipy.interpolate`'s `BSpline`: evaluated by de Boor's recurrence in SciPy's
 *        order of operations, differentiated, integrated, their knots inserted, to and from piecewise polynomials; and the
 *        splines `make_interp_spline`, `make_lsq_spline` and `make_smoothing_spline` build, by interpolation, least
 *        squares, and a penalty on the curvature.
 */
#ifndef NUMERICAL_BSPLINE_HPP
#define NUMERICAL_BSPLINE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "banded.hpp"
#include "interpolate.hpp"
#include "parallel.hpp"
#include "tensor.hpp"

namespace numerical {

  namespace detail {

    //! \brief The doubles of a value: a complex number's two parts, a spline's basis being real.
    template <piecewise_value T>
    inline constexpr std::size_t real_parts {std::same_as<T, double> ? 1 : 2};

    //! \brief The values at \p v as their doubles, a complex number's parts side by side.
    [[nodiscard]] inline const double* parts_of(const double* v)
    {
      return v;
    }

    //! \brief The parts of the complex numbers at \p v, by the array access std::complex guarantees.
    [[nodiscard]] inline const double* parts_of(const std::complex<double>* v)
    {
      return reinterpret_cast<const double*>(v); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
    }

    //! \brief The writable \ref parts_of.
    [[nodiscard]] inline double* parts_of(double* v)
    {
      return v;
    }

    //! \brief The writable \ref parts_of.
    [[nodiscard]] inline double* parts_of(std::complex<double>* v)
    {
      return reinterpret_cast<double*>(v); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
    }

    /*!
     * \brief The interval `l` of the knots \p t with `t[l] ≤ x < t[l + 1]`, `k ≤ l < n` (\p n the coefficients), the
     *        last closed at its end, as SciPy's `_find_interval`: the first or the last past the base interval
     *        `[t[k], t[n]]` where \p extrapolate, else −1, as for a NaN. \p near is tried first.
     */
    [[nodiscard]] inline std::ptrdiff_t knot_interval(const std::vector<double>& t,
                                                      std::size_t                k,
                                                      std::size_t                n,
                                                      double                     x,
                                                      std::ptrdiff_t             near,
                                                      bool                       extrapolate)
    {
      if (std::isnan(x) || (!extrapolate && (x < t[k] || x > t[n]))) {
        return -1;
      }
      if (near >= 0) {
        const auto l {static_cast<std::size_t>(near)};
        if (t[l] <= x && x < t[l + 1]) {
          return near;
        }
        if (l + 1 < n && t[l + 1] <= x && x < t[l + 2]) { // sorted points go to the next
          return near + 1;
        }
      }
      const auto     inner {t.begin() + static_cast<std::ptrdiff_t>(k) + 1};
      std::ptrdiff_t l     {std::distance(t.begin(), std::upper_bound(inner, t.begin() + static_cast<std::ptrdiff_t>(n), x)) - 1};
      // The base interval's end repeated in it: the last interval that is not empty, where SciPy's stays on an empty one. A
      // spline of degree 0 may hold its last value there.
      while (k > 0 && std::cmp_greater(l, k) && t[static_cast<std::size_t>(l)] == t[static_cast<std::size_t>(l) + 1]) {
        --l;
      }
      return l;
    }

    /*!
     * \brief The \p nu-th derivatives at \p x of the `k + 1` B-splines of degree \p k not zero on the interval \p l of
     *        the knots \p t, into \p h, from the first to the last (SciPy's `_deBoor_D`): `k − nu` steps of de Boor's
     *        recurrence, then \p nu of the derivatives'. \p h holds `2 k + 2` doubles, the second half scratch. Its
     *        sums each one multiply-add where \p Fused, as SciPy's arm64 builds contract them. `nu ≤ k`. \p k may be a
     *        constant (\ref with_degree).
     */
    template <bool Fused, typename Degree>
    void basis_functions(const double* t,
                         double        x,
                         Degree        k,
                         std::size_t   l,
                         std::size_t   nu,
                         double*       h)
    {
      double* const before {h + k + 1};
      h[0] = 1.0;
      for (std::size_t j {1}; j <= k; ++j) {
        const bool derived {j + nu > k};
        std::copy_n(h, j, before);
        h[0] = 0.0;
        for (std::size_t i {1}; i <= j; ++i) {
          const double above {t[l + i]};
          const double below {t[l + i - j]};
          if (above == below) {
            h[i] = 0.0;
            continue;
          }
          if (derived) {
            const double w {static_cast<double>(j) * before[i - 1] / (above - below)};
            h[i - 1] -= w;
            h[i]      = w;
          }
          else {
            const double w {before[i - 1] / (above - below)};
            h[i - 1] = plus_term<Fused>(h[i - 1], w, above - x);
            h[i]     = w * (x - below);
          }
        }
      }
    }

    //! \brief `act(k)`, \p k a constant of the compiler's for the degrees 1 to 5, whose loops it then unrolls.
    template <typename F>
    decltype(auto) with_degree(std::size_t k,
                               const F&    act)
    {
      switch (k) {
        case 1: return act(std::integral_constant<std::size_t, 1> {});
        case 2: return act(std::integral_constant<std::size_t, 2> {});
        case 3: return act(std::integral_constant<std::size_t, 3> {});
        case 4: return act(std::integral_constant<std::size_t, 4> {});
        case 5: return act(std::integral_constant<std::size_t, 5> {});
        default: return act(k);
      }
    }

    /*!
     * \brief Refuses knots \p t that are not `2 k + 2` or more, finite and sorted.
     * \throws dimension_error       If they are too few.
     * \throws argument_error If they are not finite or not sorted.
     */
    inline void require_knots(const std::vector<double>& t,
                              std::size_t                k,
                              const char*                name)
    {
      if (t.size() < (2 * k) + 2) {
        throw dimension_error(std::string {name} + ": a spline of degree k needs 2 k + 2 knots");
      }
      if (!std::ranges::all_of(t, [](double v) { return std::isfinite(v); })) {
        throw argument_error(std::string {name} + ": the knots must be finite");
      }
      if (!std::ranges::is_sorted(t)) {
        throw argument_error(std::string {name} + ": the knots must not decrease");
      }
    }

    //! \brief The interval of the knots \p t holding each of the points \p x; a NaN is refused, and a point past the base
    //!        interval without \p extrapolate.
    [[nodiscard]] inline std::vector<std::size_t> intervals_of(const std::vector<double>& x,
                                                               const std::vector<double>& t,
                                                               std::size_t                k,
                                                               const char*                name,
                                                               bool                       extrapolate = false)
    {
      std::vector<std::size_t> out;
      out.reserve(x.size());
      std::ptrdiff_t           l {-1};
      for (const double at : x) {
        l = knot_interval(t, k, t.size() - k - 1, at, l, extrapolate);
        if (l < 0) {
          throw argument_error(std::string {name} + ": a point is out of the knots' base interval");
        }
        out.push_back(static_cast<std::size_t>(l));
      }
      return out;
    }

    //! \brief The `k + 1` B-splines not zero at each of the points \p x, of the intervals \p l, a row a point.
    [[nodiscard]] inline buffer<double> basis_rows(const std::vector<double>&      x,
                                                   const std::vector<double>&      t,
                                                   std::size_t                     degree,
                                                   const std::vector<std::size_t>& l,
                                                   bool                            fused = false)
    {
      buffer<double>      rows(checked_mul(x.size(), degree + 1));
      std::vector<double> basis((2 * degree) + 2);
      with_degree(degree, [&](auto k) {
                    for (std::size_t i {0}; i < x.size(); ++i) {
                      if (fused) {
                        basis_functions<true>(t.data(), x[i], k, l[i], 0, basis.data());
                      }
                      else {
                        basis_functions<false>(t.data(), x[i], k, l[i], 0, basis.data());
                      }
                      std::copy_n(basis.data(), k + 1, rows.data() + (i * (k + 1)));
                    }
                  });
      return rows;
    }
  } // namespace detail

  /*!
   * \brief A spline `Σ_j c[j, …] B_j(x)` of degree `k` in the basis of the B-splines of its knots `t`, as SciPy's
   *        `BSpline`, for every trailing index of the coefficients at once: `n = len(t) − k − 1` of them, those past the
   *        `n`-th unused. The base interval is `[t[k], t[n]]`, each interval closed on the left, the last also on the
   *        right.
   */
  template <piecewise_value T>
  class b_spline
  {
  public:

    /*!
     * \brief From the knots, sorted, the coefficients `(n or more, …)` and the degree; \p fused where its real sums are
     *        each one multiply-add, as SciPy's arm64 builds take them, else each product rounded.
     * \throws dimension_error       If there are fewer than `2 k + 2` knots or than `n` coefficients.
     * \throws argument_error If the knots are not finite or not sorted.
     */
    b_spline(std::vector<double> knots,
             tensor<T>           coefficients,
             std::size_t         degree,
             extrapolation       extrapolate = extrapolation::extend,
             bool                fused       = false)
      : t_(std::move(knots)), c_(coefficients.contiguous() ? std::move(coefficients) : coefficients.materialized()), k_(degree),
        extrapolate_(extrapolate), fused_(fused)
    {
      detail::require_knots(t_, k_, "b_spline");
      if (c_.shape().empty() || c_.shape()[0] < count()) {
        throw dimension_error("b_spline: a spline needs len(t) - k - 1 coefficients");
      }
    }

    //! \brief The knots.
    [[nodiscard]] const std::vector<double>& knots() const noexcept
    {
      return t_;
    }

    //! \brief The coefficients.
    [[nodiscard]] const tensor<T>& coefficients() const noexcept
    {
      return c_;
    }

    //! \brief The degree.
    [[nodiscard]] std::size_t degree() const noexcept
    {
      return k_;
    }

    //! \brief What the spline is past its base interval.
    [[nodiscard]] extrapolation extrapolates() const noexcept
    {
      return extrapolate_;
    }

    //! \brief The B-splines of the knots: `len(t) − k − 1`.
    [[nodiscard]] std::size_t count() const noexcept
    {
      return t_.size() - k_ - 1;
    }

    //! \brief The values of the trailing axes: the splines held.
    [[nodiscard]] std::size_t columns() const noexcept
    {
      return c_.size() / c_.shape()[0];
    }

    /*!
     * \brief The \p nu-th derivative at every point of \p points, of shape `points.shape + c.shape[1:]`, as SciPy's
     *        `BSpline.__call__`: zero past the degree; a NaN point (or one past the base interval, without extrapolation)
     *        NaN. A periodic spline takes each point into its period first. The points are split among the threads, each
     *        point's answer its own.
     */
    [[nodiscard]] tensor<T> operator()(const tensor<double>& points,
                                       std::size_t           nu = 0) const
    {
      return (*this)(points, nu, extrapolate_);
    }

    //! \brief The \p nu-th derivative at every point of \p points, extrapolated as \p extrapolate says.
    [[nodiscard]] tensor<T> operator()(const tensor<double>& points,
                                       std::size_t           nu,
                                       extrapolation         extrapolate) const
    {
      const tensor<double> flat                                 {points.contiguous() ? points : points.materialized()};
      const std::size_t    count                                {flat.size()};
      const std::size_t    n                                    {columns()};
      buffer<T>            out(detail::checked_mul(count, n), T {});
      const std::size_t    chunks                               {(count + detail::elementwise_chunk - 1) / detail::elementwise_chunk};
      detail::parallel_for(chunks, detail::elementwise_chunk * (((k_ + 1) * ((2 * k_) + n)) + 16), [&](std::size_t part) {
                             const std::size_t first {part * detail::elementwise_chunk};
                             const std::size_t taken {std::min(count - first, detail::elementwise_chunk)};
                             evaluate(flat.origin() + first, taken, nu, extrapolate, out.data() + (first * n));
                           });
      std::vector<std::size_t> shape {points.shape()};
      shape.insert(shape.end(), c_.shape().begin() + 1, c_.shape().end());
      return tensor<T> {std::move(shape), std::move(out)};
    }

    /*!
     * \brief The spline of the \p nu-th derivative, of degree `k − nu`, as SciPy's `BSpline.derivative`: \p nu times,
     *        `c[j] ← (c[j + 1] − c[j]) k / (t[j + k + 1] − t[j + 1])` over the knots less the first and the last, the
     *        coefficients followed by zeros up to the knots' number.
     * \throws argument_error If \p nu is past the degree, or a knot repeated within makes a derivative jump.
     */
    [[nodiscard]] b_spline derivative(std::size_t nu = 1) const
    {
      if (nu > k_) {
        throw argument_error("Order of derivative (n = " + std::to_string(nu) + ") must be <= order of spline (k = " + std::to_string(k_) + ")");
      }
      std::vector<double> t {t_};
      buffer<T>           c {padded()};
      const std::size_t   n {columns()};
      for (std::size_t step {0}; step < nu; ++step) {
        const std::size_t k                                             {k_ - step};
        const std::size_t kept                                          {t.size() - k - 2};
        buffer<T>         below(detail::checked_mul(t.size() - 2, n), T {});
        for (std::size_t j {0}; j < kept; ++j) {
          if (t[j + k + 1] == t[j + 1]) {
            throw argument_error("The spline has internal repeated knots and is not differentiable " + std::to_string(nu) + " times");
          }
        }
        const T    times {static_cast<double>(k)};
        const auto slope = [&](std::size_t j, std::size_t e) {
                             const T rise {c[((j + 1) * n) + e] - c[(j * n) + e]};
                             below[(j * n) + e] = detail::numpy_quotient(detail::numpy_product(rise, times), T {t[j + k + 1] - t[j + 1]});
                           };
        for (std::size_t j {0}; n == 1 && j < kept; ++j) { // one column, side by side
          slope(j, 0);
        }
        for (std::size_t j {0}; n != 1 && j < kept; ++j) {
          for (std::size_t e {0}; e < n; ++e) {
            slope(j, e);
          }
        }
        c = std::move(below);
        t = std::vector<double>(t.begin() + 1, t.end() - 1);
      }
      return with(std::move(t), std::move(c), k_ - nu, extrapolate_);
    }

    /*!
     * \brief The spline of the \p nu-th antiderivative, of degree `k + nu`, as SciPy's `BSpline.antiderivative`: zero at
     *        the first knot, \p nu times the running sums of `c[j] (t[j + k + 1] − t[j]) / (k + 1)`. A periodic spline's
     *        is not periodic: it does not extrapolate.
     */
    [[nodiscard]] b_spline antiderivative(std::size_t nu = 1) const
    {
      std::vector<double> t {t_};
      buffer<T>           c {padded()};
      const std::size_t   n {columns()};
      for (std::size_t step {0}; step < nu; ++step) {
        const std::size_t k                                             {k_ + step};
        const std::size_t kept                                          {t.size() - k - 1};
        buffer<T>         above(detail::checked_mul(t.size() + 2, n), T {});
        for (std::size_t e {0}; e < n; ++e) {
          T sum {};
          for (std::size_t j {0}; j < kept; ++j) {
            const T term {detail::numpy_product(c[(j * n) + e], T {t[j + k + 1] - t[j]})};
            sum                      = j == 0 ? term : sum + term;
            above[((j + 1) * n) + e] = detail::numpy_quotient(sum, T {static_cast<double>(k + 1)});
          }
          for (std::size_t j {kept + 1}; j < t.size() + 2; ++j) {
            above[(j * n) + e] = above[(kept * n) + e];
          }
        }
        c = std::move(above);
        t.insert(t.begin(), t.front());
        t.push_back(t.back());
      }
      return with(std::move(t), std::move(c), k_ + nu, extrapolate_ == extrapolation::periodic ? extrapolation::none : extrapolate_);
    }

    //! \brief The integral from \p a to \p b, of shape `c.shape[1:]`, extrapolated as the spline is.
    [[nodiscard]] tensor<T> integrate(double a,
                                      double b) const
    {
      return integrate(a, b, extrapolate_);
    }

    /*!
     * \brief The integral from \p a to \p b, of shape `c.shape[1:]`, as SciPy's `BSpline.integrate`: the rise of the
     *        antiderivative, negated for `b < a`; the spline zero past the base interval without extrapolation; a periodic
     *        spline's its whole periods' and the rest's. NaN for a NaN bound.
     */
    [[nodiscard]] tensor<T> integrate(double        a,
                                      double        b,
                                      extrapolation extrapolate) const
    {
      const std::vector<std::size_t> shape              {c_.shape().begin() + 1, c_.shape().end()};
      const double                   first              {t_[k_]};
      const double                   last               {t_[count()]};
      const bool                     reversed           {b < a};
      buffer<T>                      total(columns(), T {});
      if (std::isnan(a) || std::isnan(b)) {
        std::ranges::fill(total, T {std::numeric_limits<double>::quiet_NaN()});
        return tensor<T> {shape, std::move(total)};
      }
      if (reversed) {
        std::swap(a, b);
      }
      const b_spline primitive {antiderivative()};
      const auto     add = [&](double from, double to, double times) {
                             const tensor<T> ends {primitive(tensor<double> {{2}, buffer<double> {from, to}}, 0, extrapolation::extend)};
                             for (std::size_t e {0}; e < total.size(); ++e) {
                               total[e] += detail::numpy_product(ends.origin()[total.size() + e] - ends.origin()[e], T {times});
                             }
                           };
      if (extrapolate == extrapolation::periodic) {
        const double period  {last - first};
        const double periods {detail::floored_quotient(b - a, period)};
        const double left    {detail::floored_remainder(b - a, period)};
        if (periods > 0.0) {
          add(first, last, periods);
        }
        a = first + detail::floored_remainder(a - first, period);
        b = a + left;
        add(a, std::min(b, last), 1.0);
        if (b > last) {
          add(first, (first + b) - last, 1.0);
        }
      }
      else if (extrapolate == extrapolation::extend) {
        add(a, b, 1.0);
      }
      else if (std::max(a, first) < std::min(b, last)) {
        add(std::max(a, first), std::min(b, last), 1.0);
      }
      std::ranges::transform(total, total.begin(), [reversed](const T& v) { return reversed ? -v : v; });
      return tensor<T> {shape, std::move(total)};
    }

    /*!
     * \brief The same spline with the knot \p x once more, as SciPy's `BSpline.insert_knot` (Boehm's algorithm, as
     *        FITPACK's `insert`); a periodic spline's knots and coefficients made periodic again at the other end.
     * \throws argument_error If \p x is not in the base interval, or a periodic spline has too few knots within.
     */
    [[nodiscard]] b_spline insert_knot(double x) const
    {
      const std::size_t n {count()};
      std::ptrdiff_t    l {detail::knot_interval(t_, k_, n, x, -1, false)};
      if (l < 0) {
        throw argument_error("Cannot insert a knot at " + std::to_string(x) + ".");
      }
      if (t_[k_] == t_[count()]) {
        throw argument_error("Cannot insert a knot in an empty base interval.");
      }
      const bool periodic {extrapolate_ == extrapolation::periodic};
      const auto at       {static_cast<std::size_t>(l)};
      if (periodic && at + 1 <= 2 * k_ && at + 1 + (2 * k_) >= t_.size()) {
        throw argument_error("Not enough internal knots.");
      }
      std::vector<double> t       {t_};
      t.insert(t.begin() + static_cast<std::ptrdiff_t>(at) + 1, x);
      const std::size_t   columns {this->columns()};
      const std::size_t   rows    {c_.shape()[0]};
      const T*            c       {c_.origin()};
      buffer<T>           cc((rows + 1) * columns);
      const auto          row = [columns](std::size_t i) { return static_cast<std::ptrdiff_t>(i * columns); };
      std::copy(c, c + row(at - k_ + 1), cc.begin());
      std::copy(c + row(at), c + row(rows), cc.begin() + row(at + 1));
      for (std::size_t i {at}; i > at - k_; --i) {
        const double share {(x - t[i]) / (t[i + k_ + 1] - t[i])};
        for (std::size_t e {0}; e < columns; ++e) {
          cc[(i * columns) + e] = detail::numpy_product(T {share}, c[(i * columns) + e]) + detail::numpy_product(T {1.0 - share}, c[((i - 1) * columns) + e]);
        }
      }
      if (periodic) {
        const std::size_t size   {t.size()};
        const std::size_t end    {size - k_ - 1};
        const std::size_t again  {end - k_}; // the coefficient equal to the first
        const double      period {t[end] - t[k_]};
        if (at + k_ >= end) {
          for (std::size_t i {0}; i < k_; ++i) {
            t[i] = t[end - k_ + i] - period;
          }
          std::copy(cc.begin() + row(again), cc.begin() + row(again + k_), cc.begin());
        }
        if (at + 1 <= 2 * k_) {
          for (std::size_t i {0}; i < k_; ++i) {
            t[size - k_ + i] = t[k_ + 1 + i] + period;
          }
          std::copy(cc.begin(), cc.begin() + row(k_), cc.begin() + row(again));
        }
      }
      return with(std::move(t), std::move(cc), k_, extrapolate_);
    }

    /*!
     * \brief The spline as a piecewise polynomial over all its knots, as SciPy's `PPoly.from_spline`: each interval's
     *        coefficients the spline's derivatives at its first knot over the factorials, highest first; the first and
     *        the last interval's polynomials extended past the base interval.
     */
    [[nodiscard]] piecewise_polynomial<T> to_piecewise() const
    {
      const std::size_t        intervals {t_.size() - 1};
      const std::size_t        row       {detail::checked_mul(intervals, columns())};
      const tensor<double>     starts    {{intervals}, buffer<double>(t_.begin(), t_.end() - 1)};
      buffer<T>                c(detail::checked_mul(k_ + 1, row));
      double                   factorial {1.0};
      for (std::size_t m {0}; m <= k_; ++m) {
        factorial *= m == 0 ? 1.0 : static_cast<double>(m);
        const tensor<T> values {(*this)(starts, m, extrapolation::extend)};
        std::transform(values.origin(), values.origin() + row, c.begin() + static_cast<std::ptrdiff_t>((k_ - m) * row),
                       [factorial](const T& v) { return detail::numpy_quotient(v, T {factorial}); });
      }
      std::vector<std::size_t> shape {k_ + 1, intervals};
      shape.insert(shape.end(), c_.shape().begin() + 1, c_.shape().end());
      return piecewise_polynomial<T> {tensor<T> {std::move(shape), std::move(c)}, t_, extrapolate_, fused_};
    }

  private:

    //! \brief The \p nu-th derivative at the \p taken points at \p at, into \p into, zeros, a row a point.
    void evaluate(const double* at,
                  std::size_t   taken,
                  std::size_t   nu,
                  extrapolation extrapolate,
                  T*            into) const
    {
      detail::with_degree(k_, [&](auto k) {
                            if (fused_) {
                              evaluate<true>(at, taken, nu, extrapolate, into, k);
                            }
                            else {
                              evaluate<false>(at, taken, nu, extrapolate, into, k);
                            }
                          });
    }

    //! \brief The same, its sums fused or not and its degree \p k perhaps a constant: the B-splines at each point, then
    //!        `Σ_a c[a, e] B_a` for each column, the terms added in order.
    template <bool Fused, typename Degree>
    void evaluate(const double* at,
                  std::size_t   taken,
                  std::size_t   nu,
                  extrapolation extrapolate,
                  T*            into,
                  Degree        k) const
    {
      const std::size_t   n     {count()};
      const std::size_t   width {columns() * detail::real_parts<T>};
      const double*       c     {detail::parts_of(c_.origin())};
      double*             out   {detail::parts_of(into)};
      const double        first {t_[k]};
      const double        last  {t_[n]};
      std::vector<double> basis((2 * k) + 2);
      double* const       b     {basis.data()};
      std::ptrdiff_t      l     {-1};
      for (std::size_t i {0}; i < taken; ++i, out += width) {
        const double x {extrapolate == extrapolation::periodic ? first + detail::floored_remainder(at[i] - first, last - first) : at[i]};
        l = detail::knot_interval(t_, k, n, x, l, extrapolate == extrapolation::extend);
        if (l < 0) {
          std::fill_n(into + (i * columns()), columns(), T {std::numeric_limits<double>::quiet_NaN()});
          continue;
        }
        if (nu > k) {
          continue;
        }
        const auto interval {static_cast<std::size_t>(l)};
        detail::basis_functions<Fused>(t_.data(), x, k, interval, nu, b);
        const double* row   {c + ((interval - k) * width)};
        if (width == 1) {
          double sum {0.0};
          for (std::size_t a {0}; a <= k; ++a) {
            sum = detail::plus_term<Fused>(sum, row[a], b[a]);
          }
          *out = sum;
          continue;
        }
        for (std::size_t a {0}; a <= k; ++a, row += width) {
          for (std::size_t e {0}; e < width; ++e) {
            out[e] = detail::plus_term<Fused>(out[e], row[e], b[a]);
          }
        }
      }
    }

    //! \brief The first `n` coefficients, zeros after them up to a row a knot.
    [[nodiscard]] buffer<T> padded() const
    {
      buffer<T> c(t_.size() * columns(), T {});
      std::copy_n(c_.origin(), count() * columns(), c.begin());
      return c;
    }

    //! \brief A spline of this one's trailing axes.
    [[nodiscard]] b_spline with(std::vector<double> t,
                                buffer<T>           c,
                                std::size_t         k,
                                extrapolation       extrapolate) const
    {
      std::vector<std::size_t> shape {c_.shape()};
      shape[0] = columns() == 0 ? t.size() : c.size() / columns();
      return b_spline {std::move(t), tensor<T> {std::move(shape), std::move(c)}, k, extrapolate, fused_};
    }

    std::vector<double> t_;           //!< The knots.
    tensor<T>           c_;           //!< The coefficients, row-major.
    std::size_t         k_;           //!< The degree.
    extrapolation       extrapolate_; //!< Past the base interval.
    bool                fused_;       //!< Each real sum one multiply-add.
  };

  /*!
   * \brief The spline of a piecewise polynomial `(k + 1, m, …)` over rising breakpoints, smooth enough for the knots
   *        \p t of degree \p k, as SciPy's `BSpline.from_power_basis`: by Marsden's identity, `c_j` the value of the dual
   *        polynomial of `B_j` from the polynomial of the interval `min(j, m − 1)`.
   * \throws dimension_error If the knots are fewer than `2 k + 2`.
   */
  template <piecewise_value T>
  [[nodiscard]] b_spline<T> b_spline_of(const piecewise_polynomial<T>& p,
                                        std::vector<double>            t)
  {
    const std::size_t k                                        {p.degrees() - 1};
    detail::require_knots(t, k, "b_spline_of");
    const std::size_t   m                                      {p.breakpoints().size() - 1};
    const std::size_t   columns                                {p.columns()};
    const std::size_t   n                                      {t.size() - k - 1};
    const T*            c                                      {p.coefficients().origin()};
    buffer<T>           out(detail::checked_mul(n, columns), T {});
    std::vector<double> symmetric(k + 1);
    for (std::size_t j {0}; j < n; ++j) {
      const std::size_t i  {std::min(j, m - 1)};
      std::ranges::fill(symmetric, 0.0);
      symmetric[0] = 1.0; // the elementary symmetric polynomials of the k values t[j + q] − x[i]
      for (std::size_t q {1}; q <= k; ++q) {
        const double root {t[j + q] - p.breakpoints()[i]};
        for (std::size_t r {q}; r >= 1; --r) {
          symmetric[r] += symmetric[r - 1] * root;
        }
      }
      double share {1.0}; // 1 / C(k, r)
      for (std::size_t r {0}; r <= k; ++r) {
        for (std::size_t e {0}; e < columns; ++e) {
          out[(j * columns) + e] += detail::numpy_product(c[((((k - r) * m) + i) * columns) + e], T {symmetric[r] * share});
        }
        share = share * static_cast<double>(r + 1) / static_cast<double>(std::max<std::size_t>(k - r, 1));
      }
    }
    std::vector<std::size_t> shape {p.coefficients().shape().begin() + 1, p.coefficients().shape().end()};
    shape[0] = n;
    return b_spline<T> {std::move(t), tensor<T> {std::move(shape), std::move(out)}, k, p.extrapolates(), p.fuses()};
  }

  /*!
   * \brief The `k + 1` B-splines of degree \p k not zero at each of the points \p x, `(len(x), k + 1)`, over the knots
   *        \p t: a row of a design matrix, whose first column is the point's interval less \p k; \p fused as \ref b_spline's.
   * \throws dimension_error, std::invalid_argument As \ref b_spline's knots; or for a point that is a NaN, or out of the
   *         base interval without \p extrapolate.
   */
  [[nodiscard]] inline tensor<double> b_spline_basis(const std::vector<double>& t,
                                                     std::size_t                k,
                                                     const std::vector<double>& x,
                                                     bool                       extrapolate = false,
                                                     bool                       fused       = false)
  {
    detail::require_knots(t, k, "b_spline_basis");
    return tensor<double> {{x.size(), k + 1}, detail::basis_rows(x, t, k, detail::intervals_of(x, t, k, "b_spline_basis", extrapolate), fused)};
  }

  /*!
   * \brief The knots of the spline of degree \p k through the points \p x with no condition at its ends, as SciPy's
   *        `make_interp_spline` takes them (de Boor's not-a-knot): the ends `k + 1` times, and within the points, or for an
   *        even degree their midpoints, less the first and last `⌈k / 2⌉`.
   */
  [[nodiscard]] inline std::vector<double> not_a_knot_knots(const std::vector<double>& x,
                                                            std::size_t                k)
  {
    std::vector<double> inner    {x};
    const std::size_t   dropped  {(k + 1) / 2};
    if (k % 2 == 0) {
      for (std::size_t i {0}; i + 1 < x.size(); ++i) {
        inner[i] = (x[i + 1] + x[i]) / 2.0;
      }
      inner.pop_back();
    }
    std::vector<double> t(k + 1, x.front());
    for (std::size_t i {dropped}; i + dropped < inner.size(); ++i) {
      t.push_back(inner[i]);
    }
    t.insert(t.end(), k + 1, x.back());
    return t;
  }

  //! \brief The knots of the spline of degree \p k through the points \p x with derivatives given at its ends: every
  //!        point, the ends `k + 1` times.
  [[nodiscard]] inline std::vector<double> clamped_knots(const std::vector<double>& x,
                                                         std::size_t                k)
  {
    std::vector<double> t(k, x.front());
    t.insert(t.end(), x.begin(), x.end());
    t.insert(t.end(), k, x.back());
    return t;
  }

  //! \brief The knots of the periodic spline of degree \p k through the points \p x, their span the period: the points,
  //!        or for an even degree their midpoints between the ends, `k` more on each side a period away.
  [[nodiscard]] inline std::vector<double> periodic_knots(const std::vector<double>& x,
                                                          std::size_t                k)
  {
    const std::size_t   n      {x.size()};
    std::vector<double> circle {x};
    if (k % 2 == 0) {
      for (std::size_t i {1}; i + 1 < n; ++i) {
        circle[i] -= (x[i] - x[i - 1]) / 2.0;
      }
    }
    std::vector<double> t(n + (2 * k));
    std::ranges::copy(circle, t.begin() + static_cast<std::ptrdiff_t>(k));
    const auto gap = [&circle](std::size_t i) { return circle[i + 1] - circle[i]; };
    for (std::size_t i {0}; i < k; ++i) {
      t[k - i - 1] = t[k - i] - gap(n - 2 - (i % (n - 1)));
      t[n + k + i] = t[n + k + i - 1] + gap(i % (n - 1));
    }
    return t;
  }

  //! \brief A derivative given at a spline's end: its order, and a value a column.
  template <piecewise_value T>
  struct end_derivative
  {
    std::size_t    order; //!< The order of the derivative.
    std::vector<T> value; //!< Its value for each column.
  };

  namespace detail {

    /*!
     * \brief The \p width right-hand sides of \p b (row-major) solved in place against the collocation matrix whose row `i`
     *        holds \p rows' `k + 1` entries from the column `l[i] − k`, by elimination without exchanges: the B-splines'
     *        matrix is totally positive, which makes it stable (de Boor and Pinkus). False, \p b spoilt, where rounding
     *        leaves a pivot that is not positive.
     */
    [[nodiscard]] inline bool collocation_solve(const buffer<double>&           rows,
                                                const std::vector<std::size_t>& l,
                                                std::size_t                     degree,
                                                buffer<double>&                 b,
                                                std::size_t                     width)
    {
      return with_degree(degree, [&](auto k) {
                           const std::size_t   n     {l.size()};
                           const std::size_t   order {k + 1};
                           buffer<double>      upper(checked_mul(n, order), 0.0); // U's rows, each from its diagonal
                           std::vector<double> held((2 * k) + 1);                 // the row at hand, from the column i − k
                           for (std::size_t i {0}; i < n; ++i) {
                             std::ranges::fill(held, 0.0);
                             const std::size_t first {l[i] - k};                   // i − k ≤ first ≤ i: the points determine
                             for (std::size_t a {0}; a < order; ++a) {
                               held[first + k - i + a] = rows[(i * order) + a];
                             }
                             double* const here {b.data() + (i * width)};
                             for (std::size_t q {first + k - i}; q < k; ++q) {     // the column i − k + q
                               const std::size_t j      {i + q - k};
                               const double*     pivot  {upper.data() + (j * order)};
                               const double      factor {held[q] / pivot[0]};
                               for (std::size_t a {1}; a < order; ++a) {
                                 held[q + a] -= factor * pivot[a];
                               }
                               const double* above {b.data() + (j * width)};
                               for (std::size_t e {0}; e < width; ++e) {
                                 here[e] -= factor * above[e];
                               }
                             }
                             if (!(held[k] > 0.0)) {
                               return false;
                             }
                             std::copy_n(held.data() + k, order, upper.data() + (i * order));
                           }
                           for (std::size_t i {n}; i-- > 0;) {
                             const double* row  {upper.data() + (i * order)};
                             double* const here {b.data() + (i * width)};
                             for (std::size_t a {1}; a < std::min(order, n - i); ++a) {
                               for (std::size_t e {0}; e < width; ++e) {
                                 here[e] -= row[a] * here[(a * width) + e];
                               }
                             }
                             for (std::size_t e {0}; e < width; ++e) {
                               here[e] /= row[0];
                             }
                           }
                           return true;
                         });
    }

    //! \brief The values \p y as doubles, `(n, columns · parts)`, row-major.
    template <piecewise_value T>
    [[nodiscard]] buffer<double> rows_as_doubles(const tensor<T>& y)
    {
      const tensor<T> flat {y.contiguous() ? y : y.materialized()};
      const double*   at   {parts_of(flat.origin())};
      return buffer<double>(at, at + (flat.size() * real_parts<T>));
    }

    //! \brief The spline of the coefficients \p c, doubles as \ref rows_as_doubles gives them, of the trailing axes of \p y.
    template <piecewise_value T>
    [[nodiscard]] b_spline<T> spline_from(std::vector<double>   t,
                                          const buffer<double>& c,
                                          std::size_t           rows,
                                          std::size_t           k,
                                          const tensor<T>&      y,
                                          extrapolation         extrapolate,
                                          bool                  fused)
    {
      std::vector<std::size_t> shape {y.shape()};
      shape[0] = rows;
      buffer<T> values(c.size() / real_parts<T>);
      std::ranges::copy(c, parts_of(values.data()));
      return b_spline<T> {std::move(t), tensor<T> {std::move(shape), std::move(values)}, k, extrapolate, fused};
    }

    /*!
     * \brief Refuses points \p x that are not finite, not one a row of \p y, or that decrease, and values that are not
     *        finite.
     * \throws dimension_error, std::invalid_argument, non_finite_error As said.
     */
    template <piecewise_value T>
    void require_abscissas(const std::vector<double>& x,
                           const tensor<T>&           y,
                           const char*                name)
    {
      if (y.shape().empty() || y.shape()[0] != x.size() || x.empty()) {
        throw dimension_error(std::string {name} + ": y must be (n, ...) for n points x");
      }
      if (!std::ranges::all_of(x, [](double v) { return std::isfinite(v); }) || !std::ranges::is_sorted(x)) {
        throw argument_error(std::string {name} + ": the points must be finite and not decrease");
      }
      if (!all_finite_values(y)) {
        throw non_finite_error(std::string {name} + ": the values must be finite");
      }
    }

    /*!
     * \brief Refuses observations that leave one of the \p n coefficients undetermined, by Schoenberg and Whitney's
     *        condition: a point of its own for each B-spline, in order, where it is not zero. Rounding would hide it in the
     *        factors. \p rows holds the B-splines at each point (`k + 1` of them, from the interval less \p k), zeros where
     *        the point does not count.
     * \throws singular_matrix_error If it does not hold.
     */
    inline void require_determined(const std::vector<double>&      x,
                                   const std::vector<std::size_t>& intervals,
                                   const buffer<double>&           rows,
                                   std::size_t                     k,
                                   std::size_t                     n,
                                   const char*                     name)
    {
      std::size_t j     {0};
      double      taken {std::numeric_limits<double>::quiet_NaN()};
      for (std::size_t i {0}; i < x.size() && j < n; ++i) {
        const std::size_t first {intervals[i] - k};
        if (j < first) {
          break; // every point left is past the B-spline j
        }
        if (x[i] != taken && j <= intervals[i] && rows[(i * (k + 1)) + (j - first)] != 0.0) {
          taken = x[i];
          ++j;
        }
      }
      if (j < n) {
        throw singular_matrix_error(std::string {name} + ": the points leave a coefficient undetermined");
      }
    }
  } // namespace detail

  /*!
   * \brief The spline of degree \p k and knots \p t through the values \p y `(n, …)` at the increasing points \p x, with
   *        the derivatives \p left at the first and \p right at the last, as SciPy's `make_interp_spline`: the collocation
   *        matrix, a band, factored with partial pivoting (LAPACK's `gbsv`).
   * \throws dimension_error       If \p y is not `(n, …)`, a derivative is not a value a column, or the values and the
   *         derivatives are not as many as the coefficients.
   * \throws argument_error If \p x or \p t is not sorted and finite, a point is out of the base interval, or a
   *         derivative's order is past the degree.
   * \throws non_finite_error      If a value or a derivative is not finite.
   * \throws singular_matrix_error If the points leave a coefficient undetermined (Schoenberg and Whitney's condition).
   */
  template <piecewise_value T>
  [[nodiscard]] b_spline<T> interpolating_spline(const std::vector<double>&            x,
                                                 const tensor<T>&                      y,
                                                 std::vector<double>                   t,
                                                 std::size_t                           k,
                                                 const std::vector<end_derivative<T>>& left  = {},
                                                 const std::vector<end_derivative<T>>& right = {},
                                                 bool                                  fused = false)
  {
    const char* const name    {"interpolating_spline"};
    detail::require_abscissas(x, y, name);
    detail::require_knots(t, k, name);
    const std::size_t n       {t.size() - k - 1};
    const std::size_t columns {y.size() / x.size()};
    const std::size_t width   {columns * detail::real_parts<T>};
    if (left.size() + x.size() + right.size() != n) {
      throw dimension_error("interpolating_spline: the values and the derivatives must be as many as the coefficients");
    }
    const std::vector<std::size_t> intervals {detail::intervals_of(x, t, k, name)};
    if (n == x.size()) {
      const buffer<double> rows   {detail::basis_rows(x, t, k, intervals)};
      buffer<double>       values {detail::rows_as_doubles(y)};
      detail::require_determined(x, intervals, rows, k, n, name);
      if (detail::collocation_solve(rows, intervals, k, values, width)) {
        return detail::spline_from(std::move(t), values, n, k, y, extrapolation::extend, fused);
      }
    }
    const std::size_t              diagonal  {(2 * k) + 1};
    detail::band_storage<double>   ab        {.entries = buffer<double>(detail::checked_mul((3 * k) + 1, n), 0.0), .ldab = (3 * k) + 1};
    buffer<double>                 rhs(n * width);
    std::vector<double>            basis((2 * k) + 2);
    const auto                     fill = [&](std::size_t row, double at, std::size_t l, std::size_t order) {
                                            detail::basis_functions<false>(t.data(), at, k, l, order, basis.data());
                                            for (std::size_t a {0}; a <= k; ++a) {
                                              const std::size_t column {l - k + a};
                                              if (row + k >= column && column + k >= row) {
                                                ab(diagonal + row - column, column + 1) = basis[a];
                                              }
                                              else if (basis[a] != 0.0) {
                                                throw singular_matrix_error("singular matrix"); // a coefficient no point determines
                                              }
                                            }
                                          };
    const auto derivatives = [&](const std::vector<end_derivative<T>>& given, std::size_t row, double at, std::size_t l) {
                               for (const end_derivative<T>& d : given) {
                                 if (d.order > k) {
                                   throw argument_error("interpolating_spline: a derivative's order is past the degree");
                                 }
                                 if (d.value.size() != columns) {
                                   throw dimension_error("interpolating_spline: a given derivative needs one value per column");
                                 }
                                 if (!std::ranges::all_of(d.value, [](const T& v) { return detail::finite_value(v); })) {
                                   throw non_finite_error("interpolating_spline: the derivatives must be finite");
                                 }
                                 fill(row, at, l, d.order);
                                 std::copy_n(detail::parts_of(d.value.data()), width, rhs.data() + (row * width));
                                 ++row;
                               }
                             };
    derivatives(left, 0, x.front(), intervals.front());
    for (std::size_t i {0}; i < x.size(); ++i) {
      fill(left.size() + i, x[i], intervals[i], 0);
    }
    const buffer<double> values {detail::rows_as_doubles(y)};
    std::ranges::copy(values, rhs.data() + (left.size() * width));
    derivatives(right, left.size() + x.size(), x.back(), intervals.back());
    std::vector<std::size_t> pivots;
    detail::band_lu(ab, n, k, k, pivots);
    detail::band_lu_solve(ab, n, k, k, pivots, rhs, width);
    return detail::spline_from(std::move(t), rhs, n, k, y, extrapolation::extend, fused);
  }

  /*!
   * \brief The periodic spline of degree `k ≥ 2` through the values \p y `(n, …)` at the increasing points \p x, their span
   *        the period, as SciPy's `make_interp_spline(..., bc_type='periodic')`; the last row of \p y, the first again, is
   *        not read. The `n − 1` coefficients of a period solve a cyclic band; its unknowns and equations taken from both
   *        ends in turn, it is a band of twice the width, factored with partial pivoting.
   * \throws dimension_error       If there are fewer than 2 points or \p y is not `(n, …)`.
   * \throws argument_error If \p x is not finite or not increasing.
   * \throws non_finite_error      If \p y is not finite.
   * \throws singular_matrix_error If the system is singular.
   */
  template <piecewise_value T>
  [[nodiscard]] b_spline<T> periodic_interpolating_spline(const std::vector<double>& x,
                                                          const tensor<T>&           y,
                                                          std::size_t                k,
                                                          bool                       fused = false)
  {
    const char* const name    {"periodic_interpolating_spline"};
    detail::require_samples(x, y, name);
    std::vector<double> t     {periodic_knots(x, k)};
    detail::require_knots(t, k, name);
    const std::size_t   n     {x.size() - 1};
    const std::size_t   width {(y.size() / x.size()) * detail::real_parts<T>};
    const auto          place = [n](std::size_t i) { return i < (n + 1) / 2 ? 2 * i : (2 * (n - 1 - i)) + 1; };
    struct entry
    {
      std::size_t row;
      std::size_t column;
      double      value;
    };
    std::vector<entry>             entries;
    std::vector<double>            basis((2 * k) + 2);
    std::size_t                    reach     {0}; // the band's half-width
    const std::vector<std::size_t> intervals {detail::intervals_of(x, t, k, name)};
    for (std::size_t i {0}; i < n; ++i) {
      detail::basis_functions<false>(t.data(), x[i], k, intervals[i], 0, basis.data());
      for (std::size_t a {0}; a <= k; ++a) {
        if (basis[a] != 0.0) { // coefficient c goes with equation c − k / 2, on whose point its B-spline is centred
          const std::size_t column {place((intervals[i] - k + a + (n * k) - (k / 2)) % n)};
          const std::size_t row    {place(i)};
          entries.push_back({row, column, basis[a]});
          reach = std::max(reach, row > column ? row - column : column - row);
        }
      }
    }
    detail::band_storage<double> ab {.entries = buffer<double>(detail::checked_mul((3 * reach) + 1, n), 0.0), .ldab = (3 * reach) + 1};
    for (const entry& e : entries) { // a period of few points has a B-spline more than once at a point
      ab((2 * reach) + 1 + e.row - e.column, e.column + 1) += e.value;
    }
    const buffer<double> values {detail::rows_as_doubles(y)};
    buffer<double>       rhs(n * width);
    for (std::size_t i {0}; i < n; ++i) {
      std::copy_n(values.data() + (i * width), width, rhs.data() + (place(i) * width));
    }
    std::vector<std::size_t> pivots;
    detail::band_lu(ab, n, reach, reach, pivots);
    detail::band_lu_solve(ab, n, reach, reach, pivots, rhs, width);
    buffer<double> c((n + k) * width);
    for (std::size_t i {0}; i < n + k; ++i) {
      std::copy_n(rhs.data() + (place((i + (n * k) - (k / 2)) % n) * width), width, c.data() + (i * width));
    }
    return detail::spline_from(std::move(t), c, n + k, k, y, extrapolation::periodic, fused);
  }

  //! \brief How least_squares_spline() solves its problem.
  enum class spline_solver
  {
    qr,               //!< The observations' rows reduced by Givens rotations, as FITPACK (SciPy's `method='qr'`).
    normal_equations, //!< `Aᵀ W² A c = Aᵀ W² y` by Cholesky's factorisation (`'norm-eq'`): quicker, half the digits.
  };

  /*!
   * \brief The spline of degree \p k and knots \p t nearest the values \p y `(m, …)` at the points \p x, in the sum of the
   *        squares of `w[i] (s(x[i]) − y[i])`, as SciPy's `make_lsq_spline`.
   * \throws dimension_error             If \p y is not `(m, …)`, \p w not one a point, or there are fewer points than
   *         coefficients.
   * \throws argument_error       If \p x or \p t is not sorted and finite or a point is out of the base interval.
   * \throws non_finite_error            If a value or a weight is not finite.
   * \throws singular_matrix_error       If the points leave a coefficient undetermined, by rotations.
   * \throws not_positive_definite_error The same, by the normal equations.
   */
  template <piecewise_value T>
  [[nodiscard]] b_spline<T> least_squares_spline(const std::vector<double>& x,
                                                 const tensor<T>&           y,
                                                 std::vector<double>        t,
                                                 std::size_t                k,
                                                 const std::vector<double>& w,
                                                 spline_solver              solver = spline_solver::qr,
                                                 bool                       fused  = false)
  {
    const char* const name  {"least_squares_spline"};
    detail::require_abscissas(x, y, name);
    detail::require_knots(t, k, name);
    const std::size_t n     {t.size() - k - 1};
    const std::size_t width {(y.size() / x.size()) * detail::real_parts<T>};
    if (w.size() != x.size() || x.size() < n) {
      throw dimension_error("least_squares_spline: there must be a weight a point, and as many points as coefficients");
    }
    if (!std::ranges::all_of(w, [](double v) { return std::isfinite(v); })) {
      throw non_finite_error("least_squares_spline: the weights must be finite");
    }
    const std::vector<std::size_t> intervals {detail::intervals_of(x, t, k, name)};
    const std::size_t              order     {k + 1};
    buffer<double>                 rows      {detail::basis_rows(x, t, k, intervals)}; // each point's B-splines, and its values, weighted
    buffer<double>                 values    {detail::rows_as_doubles(y)};
    for (std::size_t i {0}; i < x.size(); ++i) {
      for (std::size_t a {0}; a < order; ++a) {
        rows[(i * order) + a] *= w[i];
      }
      for (std::size_t e {0}; e < width; ++e) {
        values[(i * width) + e] *= w[i];
      }
    }
    detail::require_determined(x, intervals, rows, k, n, name);
    buffer<double> c(detail::checked_mul(n, width), 0.0);
    if (solver == spline_solver::normal_equations) {
      detail::band_storage<double> ab {.entries = buffer<double>(detail::checked_mul(order, n), 0.0), .ldab = order};
      for (std::size_t i {0}; i < x.size(); ++i) {
        const std::size_t first {intervals[i] - k};
        const double*     row   {rows.data() + (i * order)};
        for (std::size_t r {0}; r < order; ++r) {
          for (std::size_t s {0}; s <= r; ++s) {
            ab(order + s - r, first + r + 1) += row[r] * row[s];
          }
          for (std::size_t e {0}; e < width; ++e) {
            c[((first + r) * width) + e] += row[r] * values[(i * width) + e];
          }
        }
      }
      detail::band_cholesky(ab, n, k, name);
      detail::band_cholesky_solve(ab, n, k, c, width);
      return detail::spline_from(std::move(t), c, n, k, y, extrapolation::extend, fused);
    }
    buffer<double> r(detail::checked_mul(n, order), 0.0); // R's rows, each from its diagonal, zero until a point's row reaches it
    for (std::size_t i {0}; i < x.size(); ++i) {
      double* const row   {rows.data() + (i * order)};
      double* const value {values.data() + (i * width)};
      for (std::size_t a {0}; a < order; ++a) {
        if (row[a] == 0.0) {
          continue;
        }
        const std::size_t j      {intervals[i] - k + a};
        double* const     above  {r.data() + (j * order)};
        const double      length {std::hypot(above[0], row[a])};
        const double      cosine {above[0] / length};
        const double      sine   {row[a] / length};
        above[0] = length;
        const auto        turn   = [cosine, sine](double& p, double& q) {
                                     const double turned {(cosine * p) + (sine * q)};
                                     q = (cosine * q) - (sine * p);
                                     p = turned;
                                   };
        for (std::size_t b {a + 1}; b < order; ++b) {
          turn(above[b - a], row[b]);
        }
        for (std::size_t e {0}; e < width; ++e) {
          turn(c[(j * width) + e], value[e]);
        }
      }
    }
    for (std::size_t j {n}; j-- > 0;) {
      const double* above {r.data() + (j * order)};
      for (std::size_t b {1}; b <= std::min(k, n - 1 - j); ++b) {
        for (std::size_t e {0}; e < width; ++e) {
          c[(j * width) + e] -= above[b] * c[((j + b) * width) + e];
        }
      }
      for (std::size_t e {0}; e < width; ++e) {
        c[(j * width) + e] /= above[0];
      }
    }
    return detail::spline_from(std::move(t), c, n, k, y, extrapolation::extend, fused);
  }

  namespace detail {

    /*!
     * \brief The least \p f takes on `[a, b]`, about, as SciPy's `minimize_scalar(..., method='bounded')` (Brent's
     *        `fminbnd`: golden sections and parabolas, never at the ends), its place within \p tolerance.
     * \throws argument_error If \p f is a NaN where it ends, or 500 values do not suffice.
     */
    [[nodiscard]] inline double bounded_minimum(const std::function<double(double)>& f,
                                                double                               a,
                                                double                               b,
                                                double                               tolerance = 1e-5)
    {
      const double root_eps {std::sqrt(2.2e-16)};
      const double golden   {0.5 * (3.0 - std::sqrt(5.0))};
      double       best     {a + (golden * (b - a))};
      double       second   {best};
      double       third    {best};
      double       at_best  {f(best)};
      double       at_second{at_best};
      double       at_third {at_best};
      double       latest   {at_best};
      double       step     {0.0};
      double       previous {0.0};
      double       middle   {0.5 * (a + b)};
      double       tol      {(root_eps * std::abs(best)) + (tolerance / 3.0)};
      for (int calls {1}; std::abs(best - middle) > (2.0 * tol) - (0.5 * (b - a)); ++calls) {
        if (calls >= 500) {
          throw argument_error("Unable to find minimum of the GCV function: Maximum number of function calls reached.");
        }
        bool section {true};
        if (std::abs(previous) > tol) { // the parabola through the three best
          double r {(best - second) * (at_best - at_third)};
          double q {(best - third) * (at_best - at_second)};
          double p {((best - third) * q) - ((best - second) * r)};
          q = 2.0 * (q - r);
          if (q > 0.0) {
            p = -p;
          }
          q        = std::abs(q);
          r        = previous;
          previous = step;
          if (std::abs(p) < std::abs(0.5 * q * r) && p > q * (a - best) && p < q * (b - best)) {
            section = false;
            step    = p / q;
            const double x {best + step};
            if (x - a < 2.0 * tol || b - x < 2.0 * tol) {
              step = middle >= best ? tol : -tol;
            }
          }
        }
        if (section) {
          previous = best >= middle ? a - best : b - best;
          step     = golden * previous;
        }
        const double x {best + (std::max(std::abs(step), tol) * (step >= 0.0 ? 1.0 : -1.0))};
        latest = f(x);
        if (latest <= at_best) {
          (x >= best ? a : b) = best;
          third               = second;
          at_third            = at_second;
          second              = best;
          at_second           = at_best;
          best                = x;
          at_best             = latest;
        }
        else {
          (x < best ? a : b) = x;
          if (latest <= at_second || second == best) {
            third     = second;
            at_third  = at_second;
            second    = x;
            at_second = latest;
          }
          else if (latest <= at_third || third == best || third == second) {
            third    = x;
            at_third = latest;
          }
        }
        middle = 0.5 * (a + b);
        tol    = (root_eps * std::abs(best)) + (tolerance / 3.0);
      }
      if (std::isnan(at_best) || std::isnan(latest)) {
        throw argument_error("Unable to find minimum of the GCV function: NaN result encountered.");
      }
      return best;
    }

    //! \brief The bands of a matrix of two superdiagonals and two subdiagonals: `A(r, c)` at `[r + 2 − c][c]`.
    using five_bands = std::array<std::vector<double>, 5>;

    //! \brief The upper bands of a symmetric matrix of three superdiagonals: `A(j − d, j)` at `[d][j]`.
    using upper_bands = std::array<std::vector<double>, 4>;

    /*!
     * \brief A smoothing spline's problem in the basis of the natural cubic splines of its points (E. Zemlyanoy's, after
     *        Woltring): `(X + λ W⁻¹ E) c = y`, \p X the basis at the points, \p E the penalty.
     */
    class smoothing_problem
    {
    public:

      //! \brief For the points \p x, 5 or more, increasing, and their weights \p w.
      smoothing_problem(const std::vector<double>& x,
                        const std::vector<double>& w)
        : n_(x.size())
      {
        x_.fill(std::vector<double>(n_));
        e_.fill(std::vector<double>(n_));
        design(x);
        penalty(x, w);
        gram_    = product(x_, w);
        coupled_ = product(e_, w);
      }

      //! \brief The coefficients for the penalty \p lam of the \p width right-hand sides \p c, in place.
      void solve(double          lam,
                 buffer<double>& c,
                 std::size_t     width) const
      {
        band_storage<double> ab {.entries = buffer<double>(7 * n_, 0.0), .ldab = 7};
        for (std::size_t band {0}; band < 5; ++band) {
          for (std::size_t j {0}; j < n_; ++j) {
            ab(3 + band, j + 1) = x_[band][j] + (lam * e_[band][j]);
          }
        }
        std::vector<std::size_t> pivots;
        band_lu(ab, n_, 2, 2, pivots);
        band_lu_solve(ab, n_, 2, 2, pivots, c, width);
      }

      /*!
       * \brief The generalised cross-validation of the values \p y smoothed by \p lam: the mean square of what is left of
       *        them over the square of one less the mean of the smoother's diagonal, its trace from the central bands of
       *        `(Xᵀ W X + λ Xᵀ E)⁻¹` (Hutchinson and de Hoog).
       * \throws argument_error If that matrix is not positive definite.
       */
      [[nodiscard]] double cross_validation(double                lam,
                                            const buffer<double>& y) const
      {
        buffer<double> c {y};
        solve(lam, c, 1);
        double left      {0.0};
        for (std::size_t i {0}; i < n_; ++i) {
          double sum {0.0};
          for (std::size_t j {i >= 2 ? i - 2 : 0}; j < std::min(n_, i + 3); ++j) {
            sum += e_[i + 2 - j][j] * c[j];
          }
          left += (lam * sum) * (lam * sum);
        }
        const auto   size  {static_cast<double>(n_)};
        const double share {1.0 - (trace(lam) / size)};
        return left / size / (share * share);
      }

    private:

      //! \brief The natural splines at the points: three bands, the first and last splines straight past the ends.
      void design(const std::vector<double>& x)
      {
        std::vector<double> t(3, x.front());
        t.insert(t.end(), x.begin(), x.end());
        t.insert(t.end(), 3, x.back());
        std::vector<std::array<double, 4>> rows(n_); // row i: the B-splines i … i + 3, the last point's shifted by one
        std::array<double, 8>              basis {};
        for (std::size_t i {0}; i < n_; ++i) {
          basis_functions<false>(t.data(), x[i], std::integral_constant<std::size_t, 3> {}, std::min(i + 3, n_ + 1), 0, basis.data());
          std::copy_n(basis.begin(), 4, rows[i].begin());
        }
        for (std::size_t c {2}; c + 2 < n_; ++c) { // the B-spline c + 1, at the points c − 1, c and c + 1
          x_[1][c] = rows[c - 1][2];
          x_[2][c] = rows[c][1];
          x_[3][c] = rows[c + 1][0];
        }
        const std::size_t e {n_ - 1};
        x_[1][1]     = rows[0][0];
        x_[2][0]     = (x[2] + x[1] - (2.0 * x[0])) * rows[0][0];
        x_[2][1]     = rows[1][0] + rows[1][1];
        x_[3][0]     = (x[2] - x[0]) * rows[1][0];
        x_[3][1]     = rows[2][0];
        x_[1][e - 1] = rows[e - 2][2];
        x_[1][e]     = (x[e] - x[e - 2]) * rows[e - 1][2];
        x_[2][e - 1] = rows[e - 1][1] + rows[e - 1][2];
        x_[2][e]     = ((2.0 * x[e]) - x[e - 1] - x[e - 2]) * rows[e][3];
        x_[3][e - 1] = rows[e][3];
      }

      //! \brief The penalty over the weights: divided differences of the points about each.
      void penalty(const std::vector<double>& x,
                   const std::vector<double>& w)
      {
        const auto column = [&](std::size_t c, std::size_t first, std::size_t count, double factor) {
                              for (std::size_t i {first}; i < first + count; ++i) {
                                double product {1.0};
                                for (std::size_t q {first}; q < first + count; ++q) {
                                  product *= q == i ? 1.0 : x[i] - x[q];
                                }
                                e_[i + 2 - c][c] = 6.0 * (factor / product / w[i]);
                              }
                            };
        column(0, 0, 3, 1.0);
        column(1, 0, 4, 1.0);
        for (std::size_t c {2}; c + 2 < n_; ++c) {
          column(c, c - 2, 5, x[c + 2] - x[c - 2]);
        }
        column(n_ - 2, n_ - 4, 4, -1.0);
        column(n_ - 1, n_ - 3, 3, 1.0);
      }

      //! \brief The upper bands of `Xᵀ W Y`, symmetric, \p y the bands of `Y`.
      [[nodiscard]] upper_bands product(const five_bands&          y,
                                        const std::vector<double>& w) const
      {
        upper_bands out;
        out.fill(std::vector<double>(n_));
        for (std::size_t i {0}; i < n_; ++i) {
          for (std::size_t d {0}; d < std::min<std::size_t>(4, n_ - i); ++d) {
            double sum {0.0};
            for (std::size_t s {0}; s + d < 5; ++s) { // row i + d + s − 2
              const std::size_t row {i + d + s};
              if (row >= 2 && row - 2 < n_) {
                sum += x_[d + s][i] * (y[s][i + d] * w[row - 2]);
              }
            }
            out[d][i + d] = sum;
          }
        }
        return out;
      }

      //! \brief The trace of the smoother for the penalty \p lam: `Uᵀ D U` of the matrix, three bands, then the central bands of its
      //!        inverse from the last row up.
      [[nodiscard]] double trace(double lam) const
      {
        std::vector<std::array<double, 4>> unit(n_); // row i of U right of its diagonal, D's entry before it
        for (std::size_t i {0}; i < n_; ++i) {
          for (std::size_t d {0}; d < std::min<std::size_t>(4, n_ - i); ++d) {
            double sum {gram_[d][i + d] + (lam * coupled_[d][i + d])};
            for (std::size_t q {1}; q <= std::min(i, 3 - d); ++q) {
              sum -= unit[i - q][q] * unit[i - q][q + d] * unit[i - q][0];
            }
            if (d == 0 && !(sum > 0.0)) {
              throw argument_error("Seems like the problem is ill-posed");
            }
            unit[i][d] = d == 0 ? sum : sum / unit[i][0];
          }
        }
        upper_bands inverse;
        inverse.fill(std::vector<double>(n_));
        double      total {0.0};
        for (std::size_t i {n_}; i-- > 0;) {
          const std::size_t range {std::min<std::size_t>(3, n_ - i - 1)};
          for (std::size_t d {range + 1}; d-- > 0;) {
            double sum {d == 0 ? 1.0 / unit[i][0] : 0.0};
            for (std::size_t q {1}; q <= range; ++q) {
              sum -= unit[i][q] * inverse[q > d ? q - d : d - q][i + std::max(q, d)];
            }
            inverse[d][i + d] = sum;
            total            += (d == 0 ? 1.0 : 2.0) * sum * gram_[d][i + d];
          }
        }
        return total;
      }

      std::size_t n_;       //!< The points.
      five_bands  x_;       //!< The natural splines at the points.
      five_bands  e_;       //!< The penalty over the weights.
      upper_bands gram_;    //!< `Xᵀ W X`.
      upper_bands coupled_; //!< `Xᵀ E`.
    };
  } // namespace detail

  /*!
   * \brief The cubic smoothing spline of the real values \p y `(n, …)` at 5 or more increasing points \p x, as SciPy's
   *        `make_smoothing_spline`: the least of `Σ w[i] (y[i] − f(x[i]))² + λ ∫ f″²`, natural (straight past the points).
   *        Without \p lam, each column's `λ` is the least of its generalised cross-validation on `[0, n]`, to `1e-5` as
   *        SciPy finds it.
   * \throws dimension_error       If \p y is not `(n, …)`, \p w not one a point, or there are fewer than 5 points.
   * \throws argument_error If \p x is not finite or not increasing, a weight not positive, \p lam negative or a NaN,
   *         or no `λ` is found.
   * \throws non_finite_error      If \p y is not finite.
   */
  [[nodiscard]] inline b_spline<double> smoothing_spline(const std::vector<double>& x,
                                                         const tensor<double>&      y,
                                                         const std::vector<double>& w,
                                                         std::optional<double>      lam   = std::nullopt,
                                                         bool                       fused = false)
  {
    detail::require_samples(x, y, "smoothing_spline");
    const std::size_t n     {x.size()};
    const std::size_t width {y.size() / n};
    if (n < 5 || w.size() != n) {
      throw dimension_error("smoothing_spline: there must be 5 points or more, and a weight a point");
    }
    if (!std::ranges::all_of(w, [](double v) { return v > 0.0; })) {
      throw argument_error("Invalid vector of weights");
    }
    if (lam && !(*lam >= 0.0)) {
      throw argument_error("Regularization parameter should be non-negative");
    }
    const detail::smoothing_problem problem {x, w};
    buffer<double>                  c       {detail::rows_as_doubles(y)};
    if (lam) {
      problem.solve(*lam, c, width);
    }
    else {
      detail::parallel_for(width, n * 4000, [&](std::size_t e) {
                             buffer<double> column(n);
                             for (std::size_t i {0}; i < n; ++i) {
                               column[i] = c[(i * width) + e];
                             }
                             const double found {detail::bounded_minimum([&](double at) { return problem.cross_validation(at, column); }, 0.0, static_cast<double>(n))};
                             problem.solve(found, column, 1);
                             for (std::size_t i {0}; i < n; ++i) {
                               c[(i * width) + e] = column[i];
                             }
                           });
    }
    std::vector<double> t   {clamped_knots(x, 3)};
    buffer<double>      out((n + 2) * width);
    std::ranges::copy(c.begin() + static_cast<std::ptrdiff_t>(width), c.end() - static_cast<std::ptrdiff_t>(width), out.begin() + static_cast<std::ptrdiff_t>(2 * width));
    for (std::size_t e {0}; e < width; ++e) { // the first and last natural splines in the B-splines
      const double head  {c[e]};
      const double next  {c[width + e]};
      const double tail  {c[((n - 1) * width) + e]};
      const double prior {c[((n - 2) * width) + e]};
      out[e]                       = (head * (x[2] + x[1] - (2.0 * x[0]))) + next;
      out[width + e]               = (head * (x[2] - x[0])) + next;
      out[(n * width) + e]         = (tail * (x[n - 1] - x[n - 3])) + prior;
      out[((n + 1) * width) + e]   = (tail * ((2.0 * x[n - 1]) - x[n - 2] - x[n - 3])) + prior;
    }
    return detail::spline_from(std::move(t), out, n + 2, 3, y, extrapolation::extend, fused);
  }
} // namespace numerical

#endif // NUMERICAL_BSPLINE_HPP
