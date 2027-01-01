// Splines in the B-spline basis against what defines them and SciPy's (1.18): the B-splines by their recursive definition;
// values and derivatives against the piecewise polynomial and the antiderivative; integrals of each extrapolation; knots
// inserted without changing the spline; polynomials reproduced by interpolation of every degree and end, periodic functions
// by the periodic one down to two points; least squares against the normal equations' residual; the smoothing spline
// between the interpolant and the line, its penalty the least of the cross-validation; points that leave a coefficient
// undetermined, and the other refusals.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::b_spline;
  using numerical::extrapolation;
  using numerical::tensor;
  using C     = std::complex<double>;
  using shape = std::vector<std::size_t>;
  using reals = std::vector<double>;

  constexpr double infinite {std::numeric_limits<double>::infinity()};
  constexpr double quiet    {std::numeric_limits<double>::quiet_NaN()};

  tensor<double> row(const reals& v)
  {
    return tensor<double> {{v.size()}, v};
  }

  //! \brief The element \p i of \p t, row-major.
  template <typename T>
  T item(const tensor<T>& t,
         std::size_t      i = 0)
  {
    return t.origin()[i];
  }

  template <typename T>
  std::vector<T> items(const tensor<T>& t)
  {
    return {t.origin(), t.origin() + t.size()};
  }

  bool near(double a,
            double b,
            double within = 1e-12)
  {
    return std::abs(a - b) <= within * std::max(1.0, std::abs(b));
  }

  template <typename T>
  bool near(const tensor<T>&      got,
            const std::vector<T>& want,
            double                within = 1e-12)
  {
    if (got.size() != want.size()) {
      return false;
    }
    for (std::size_t i {0}; i < want.size(); ++i) {
      if (!(std::abs(got.origin()[i] - want[i]) <= within * std::max(1.0, std::abs(want[i])))) {
        return false;
      }
    }
    return true;
  }

  //! \brief `B_{j, k}(x)` by its definition, the last interval of \p n closed at its end.
  double basis(const reals& t,
               std::size_t  j,
               std::size_t  k,
               double       x,
               std::size_t  n)
  {
    if (k == 0) {
      const bool last {x == t[n] && t[j] < x && t[j + 1] == x};
      return (t[j] <= x && x < t[j + 1]) || last ? 1.0 : 0.0;
    }
    double out {0.0};
    if (t[j + k] > t[j]) {
      out += (x - t[j]) / (t[j + k] - t[j]) * basis(t, j, k - 1, x, n);
    }
    if (t[j + k + 1] > t[j + 1]) {
      out += (t[j + k + 1] - x) / (t[j + k + 1] - t[j + 1]) * basis(t, j + 1, k - 1, x, n);
    }
    return out;
  }

  //! \brief Knots of degree \p k over `[0, 4]`, one repeated within.
  reals knots_of(std::size_t k)
  {
    reals t(k + 1, 0.0);
    t.insert(t.end(), {1.0, 1.5, 1.5, 3.0});
    t.insert(t.end(), k + 1, 4.0);
    return t;
  }

  reals coefficients_of(std::size_t n)
  {
    reals c(n);
    for (std::size_t i {0}; i < n; ++i) {
      c[i] = std::sin(3.0 * static_cast<double>(i)) + 0.25;
    }
    return c;
  }

  constexpr std::array<double, 10> grid {0.0, 0.3, 1.0, 1.2, 1.5, 2.0, 2.999, 3.0, 3.7, 4.0};

  const reals& sites()
  {
    static const reals held(grid.begin(), grid.end());
    return held;
  }

  double power(double      x,
               std::size_t k)
  {
    return std::pow(x, static_cast<double>(k));
  }
} // namespace

// Every degree, the constants and those past the compiler's constants: the values against the definition, in one column, three
// and complex, shuffled points or sorted, fused or not.
TEST(a_spline_is_the_sum_of_its_b_splines)
{
  for (std::size_t k {0}; k <= 7; ++k) {
    const reals       t {knots_of(k)};
    const std::size_t n {t.size() - k - 1};
    const reals       c {coefficients_of(n)};
    reals             want;
    for (const double x : sites()) {
      double sum {0.0};
      for (std::size_t j {0}; j < n; ++j) {
        sum += c[j] * basis(t, j, k, x, n);
      }
      want.push_back(sum);
    }
    const b_spline<double> plain {t, row(c), k};
    const b_spline<double> fused {t, row(c), k, extrapolation::extend, true};
    EXPECT(near(plain(row(sites())), want));
    EXPECT(near(fused(row(sites())), want));
    const reals back(sites().rbegin(), sites().rend());
    EXPECT(near(plain(row(back)), reals(want.rbegin(), want.rend())));

    std::vector<C> wide;
    std::vector<C> wide_want;
    for (const double v : c) {
      wide.insert(wide.end(), {C {v, -v}, C {2.0 * v, 0.0}});
    }
    for (const double v : want) {
      wide_want.insert(wide_want.end(), {C {v, -v}, C {2.0 * v, 0.0}});
    }
    const b_spline<C>  both   {t, tensor<C> {{n, 2}, wide}, k, extrapolation::none, true};
    const tensor<C>    values {both(row(sites()))};
    EXPECT(values.shape() == shape({sites().size(), 2}));
    EXPECT(near(values, wide_want));
    const b_spline<C> unfused {t, tensor<C> {{n, 2}, wide}, k};
    EXPECT(near(unfused(row(sites())), wide_want));
    EXPECT(plain.knots() == t && plain.degree() == k && plain.columns() == 1 && plain.count() == n);
    EXPECT(plain.coefficients().size() == n && plain.extrapolates() == extrapolation::extend);
    EXPECT(near(item(numerical::b_spline_basis(t, k, sites()), (sites().size() * (k + 1)) - 1), k == 0 || t[n - 1] < 4.0 ? 1.0 : 0.0));
  }
}

// The derivatives of the values, of the spline of the derivative and of the piecewise polynomial agree; zero past the degree.
TEST(derivatives_and_the_piecewise_polynomial)
{
  const reals            t  {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.5, 4.0, 4.0, 4.0, 4.0};
  const reals            c  {coefficients_of(8)};
  const reals            at {0.0, 0.4, 1.0, 1.9, 2.0, 3.0, 3.9, 5.0, -1.0};
  const b_spline<double> s  {t, row(c), 3};
  const auto             p  {s.to_piecewise()};
  for (std::size_t nu {0}; nu <= 3; ++nu) {
    const tensor<double> direct {s(row(at), nu)};
    const reals          want   {items(direct)};
    EXPECT(near(p(row(at), static_cast<int>(nu)), want, 1e-11));
    if (nu <= 2) { // the third derivative jumps at the double knot
      EXPECT(near(s.derivative(nu)(row(at)), want, 1e-11));
    }
  }
  EXPECT(near(s(row({1.0, 9.0}), 4), reals {0.0, 0.0}));
  EXPECT_THROWS(static_cast<void>(s.derivative(3)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(s.derivative(4)), numerical::argument_error);
  EXPECT(near(s.antiderivative(2).derivative(2)(row(at)), items(s(row(at))), 1e-10));

         const b_spline<C>    z      {t, tensor<C> {{8, 1}, std::vector<C>(8, C {0.0, 2.0})}, 3};
         const tensor<C>      flat   {z.derivative()(row({1.0, 3.0}))};
         EXPECT(near(flat, std::vector<C>(2, C {})));
  EXPECT(near(z.antiderivative()(row({1.0, 3.0})), {C {0.0, 2.0}, C {0.0, 6.0}}));
         EXPECT(z.derivative().coefficients().shape() == shape({10, 1}));

  // two columns, and coefficients past those used
  const b_spline<double> two {{0.0, 0.0, 1.0, 2.0, 2.0}, tensor<double> {{4, 2}, {0.0, 1.0, 1.0, 3.0, 4.0, 5.0, 99.0, 99.0}}, 1};
  EXPECT(near(two.derivative()(row({0.5, 1.5})), reals {1.0, 2.0, 3.0, 2.0}));
}

// Past the base interval: extended, NaN, repeated; a NaN point NaN; the knots before the base interval unused.
TEST(the_extrapolations_of_a_spline)
{
  const reals            t  {-1.0, 0.0, 1.0, 2.0, 3.0};
  const b_spline<double> s  {t, row({0.0, 1.0, 4.0}), 1};
  EXPECT(near(s(row({-1.0, 0.5, 4.0})), reals {-1.0, 0.5, 10.0}));
  const tensor<double> none {s(row({-0.5, 0.0, 2.0, 2.5, quiet}), 0, extrapolation::none)};
  EXPECT(std::isnan(item(none, 0)) && item(none, 1) == 0.0 && item(none, 2) == 4.0 && std::isnan(item(none, 3)) && std::isnan(item(none, 4)));
  EXPECT(near(s(row({-0.5, 2.5, 4.0}), 0, extrapolation::periodic), reals {2.5, 0.5, 0.0}));
  EXPECT(near(s(row({0.5, 1.5}), 2), reals {0.0, 0.0}));
  EXPECT(std::isnan(item(s(row({quiet})))));
  const tensor<double> square  {{2, 2}, {0.5, 1.5, 0.25, 1.0}};
  EXPECT(near(s(square.transposed()), reals {0.5, 0.25, 2.5, 1.0})); // a view of points
  const b_spline<double> views {{0.0, 0.0, 1.0, 1.0}, square.transposed(), 1};
  EXPECT(near(views(row({0.5})), reals {1.0, 0.625}));
  EXPECT(near(numerical::interpolating_spline({0.0, 1.0}, square.transposed(), {0.0, 0.0, 1.0, 1.0}, 1)(row({0.5})), reals {1.0, 0.625}));
  const b_spline<double> circle {t, row({0.0, 1.0, 0.0}), 1, extrapolation::periodic};
  EXPECT(circle.antiderivative().extrapolates() == extrapolation::none);
  const b_spline<double> empty  {t, tensor<double> {{3, 0}, reals {}}, 1};
  EXPECT(empty.derivative().coefficients().shape() == shape({3, 0}) && empty(row({0.5})).shape() == shape({1, 0}));
  EXPECT(near(numerical::b_spline_basis(t, 1, {3.0}, true), reals {-1.0, 2.0}));
  EXPECT(near(numerical::b_spline_basis(t, 1, {3.0}, true, true), reals {-1.0, 2.0}));
  // the last knot of the base interval past the multiplicity k + 1: no interval ends there, and the B-splines are zero
  EXPECT(near(b_spline<double> {{0.0, 1.0, 2.0, 2.0, 2.0}, row({1.0, 1.0, 1.0}), 1}(row({1.5, 2.0})), reals {1.0, 1.0}));
  EXPECT_THROWS(static_cast<void>(numerical::b_spline_basis(t, 1, {3.0})), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::b_spline_basis(t, 1, {quiet}, true)), numerical::argument_error);
}

// Integrals: the line `x` on [0, 2] then past it as each extrapolation says; reversed; NaN; complex columns.
TEST(the_integrals_of_a_spline)
{
  const b_spline<double> s {{0.0, 0.0, 1.0, 2.0, 2.0}, row({0.0, 1.0, 2.0}), 1};
  const auto             integral = [&s](double a, double b, extrapolation past) { return item(s.integrate(a, b, past)); };
  EXPECT(near(item(s.integrate(0.0, 2.0)), 2.0));
  EXPECT(near(integral(-1.0, 3.0, extrapolation::extend), 4.0));
  EXPECT(near(integral(3.0, -1.0, extrapolation::extend), -4.0));
  EXPECT(near(integral(-1.0, 1.0, extrapolation::none), 0.5));
  EXPECT(near(integral(1.0, 9.0, extrapolation::none), 1.5));
  EXPECT(integral(5.0, 6.0, extrapolation::none) == 0.0);
  EXPECT(near(integral(0.5, 1.0, extrapolation::periodic), 0.375));
  EXPECT(near(integral(1.0, 6.0, extrapolation::periodic), 1.5 + 4.0));
  EXPECT(near(integral(1.0, 7.0, extrapolation::periodic), 6.0));
  EXPECT(near(integral(1.0, 3.5, extrapolation::periodic), 2.0 + 0.625));
  EXPECT(near(integral(1.0, 2.5, extrapolation::periodic), 1.5 + 0.125));
  EXPECT(std::isnan(integral(quiet, 1.0, extrapolation::extend)));
  EXPECT(std::isnan(integral(0.0, quiet, extrapolation::none)));
  const b_spline<C> z {{0.0, 0.0, 2.0, 2.0}, tensor<C> {{2, 2}, {C {1.0, 1.0}, C {}, C {1.0, 1.0}, C {0.0, 4.0}}}, 1};
  EXPECT(near(z.integrate(2.0, 0.0), {C {-2.0, -2.0}, C {0.0, -4.0}}));
}

// A knot more changes no value: within, at a knot, at the ends of each side, a periodic spline's made periodic again.
TEST(a_knot_inserted_leaves_the_spline)
{
  const reals            t    {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0};
  const b_spline<double> s    {t, tensor<double> {{6, 2}, coefficients_of(12)}, 2};
  const tensor<double>   want {s(row(sites()))};
  const reals            held {items(want)};
  for (const double x : {0.0, 0.5, 1.0, 2.5, 3.999, 4.0}) {
    const b_spline<double> more   {s.insert_knot(x)};
    EXPECT(more.knots().size() == 10 && std::ranges::is_sorted(more.knots()));
    const tensor<double> got      {more(row(sites()))};
    for (std::size_t i {0}; i < held.size(); ++i) { // at the last knot too, past multiplicity 3
      EXPECT(near(got.origin()[i], held[i]));
    }
  }
  const b_spline<double> twice {s.insert_knot(4.0).insert_knot(4.0)}; // the second past the multiplicity k + 1
  EXPECT(twice.knots().size() == 11 && near(twice(row({0.5, 3.75})), items(s(row({0.5, 3.75})))));
  EXPECT(std::ranges::all_of(items(twice.coefficients()), [](double v) { return std::isfinite(v); }));
  EXPECT_THROWS(static_cast<void>(s.insert_knot(4.5)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(s.insert_knot(quiet)), numerical::argument_error);
  const b_spline<double> point {{1.0, 1.0}, tensor<double> {{1}, {5.0}}, 0};
  EXPECT_THROWS(static_cast<void>(point.insert_knot(1.0)), numerical::argument_error);
  for (std::size_t k {1}; k <= 7; ++k) { // no interval at all
    for (const bool fused : {false, true}) {
      const b_spline<double> none {reals((2 * k) + 2, 1.0), tensor<double> {{k + 1}, reals(k + 1, 5.0)}, k, extrapolation::extend, fused};
      EXPECT(near(none(row({1.0})), reals {0.0}));
    }
  }

  reals x;
  reals y;
  for (std::size_t i {0}; i <= 12; ++i) {
    x.push_back(static_cast<double>(i));
    y.push_back(std::sin(static_cast<double>(i % 12)));
  }
  const b_spline<double> circle {numerical::periodic_interpolating_spline(x, row(y), 3)};
  const reals            around {-3.3, 0.0, 0.2, 5.5, 11.9, 12.0, 14.25};
  const tensor<double>   value  {circle(row(around))};
  for (const double at : {0.25, 1.5, 6.5, 10.5, 11.75}) {
    const b_spline<double> more {circle.insert_knot(at)};
    EXPECT(near(more(row(around)), items(value), 1e-11));
    const auto&       knots     {more.knots()};
    const std::size_t n         {knots.size() - 4};
    for (std::size_t i {0}; i < 7; ++i) {
      EXPECT(near(knots[i + n - 3] - knots[i], 12.0));
    }
  }
  const b_spline<double> tight {{0.0, 1.0, 2.0, 3.0, 4.0, 5.0}, row({1.0, 2.0, 1.0}), 2, extrapolation::periodic};
  EXPECT_THROWS(static_cast<void>(tight.insert_knot(2.5)), numerical::argument_error);
}

// The interpolant of every degree is the polynomial its data come from: not-a-knot, derivatives given at one end or both, real
// and complex; the knots SciPy chooses.
TEST(interpolation_reproduces_polynomials)
{
  const reals x  {0.0, 0.5, 1.25, 2.0, 3.0, 3.5, 4.0, 5.0};
  const reals at {0.1, 0.9, 2.2, 4.9};
  for (std::size_t k {1}; k <= 7; ++k) {
    reals          y;
    std::vector<C> z;
    reals          want;
    std::vector<C> wide;
    for (const double v : x) {
      y.push_back(power(v, k));
      z.insert(z.end(), {C {power(v, k), 1.0}, C {0.0, v}});
    }
    for (const double v : at) {
      want.push_back(power(v, k));
      wide.insert(wide.end(), {C {power(v, k), 1.0}, C {0.0, v}});
    }
    const reals            t {numerical::not_a_knot_knots(x, k)};
    EXPECT(t.size() == x.size() + k + 1);
    const b_spline<double> s {numerical::interpolating_spline(x, row(y), t, k)};
    EXPECT(near(s(row(at)), want, 1e-9));
    EXPECT(near(numerical::interpolating_spline(x, tensor<C> {{8, 2}, z}, t, k)(row(at)), wide, 1e-9));
    if (k == 3 || k == 5) {
      using end = std::vector<numerical::end_derivative<double>>;
      end left  {{.order = 1, .value = {0.0}}};
      end right {{.order = 1, .value = {static_cast<double>(k) * power(5.0, k - 1)}}};
      if (k == 5) {
        left.push_back({.order  = 2, .value = {0.0}});
        right.push_back({.order = 2, .value = {20.0 * 125.0}});
      }
      const reals            every {numerical::clamped_knots(x, k)};
      const b_spline<double> given {numerical::interpolating_spline(x, row(y), every, k, left, right)};
      EXPECT(near(given(row(at)), want, 1e-9));
      EXPECT(near(given(row({0.0, 5.0}), 1), reals {0.0, right[0].value[0]}, 1e-9));
    }
  }
  EXPECT(numerical::not_a_knot_knots({0.0, 1.0, 2.0, 4.0}, 2) == reals({0.0, 0.0, 0.0, 1.5, 4.0, 4.0, 4.0}));
  EXPECT(numerical::not_a_knot_knots({0.0, 1.0, 2.0, 4.0, 5.0}, 3) == reals({0.0, 0.0, 0.0, 0.0, 2.0, 5.0, 5.0, 5.0, 5.0}));
  EXPECT(numerical::not_a_knot_knots({0.0, 1.0}, 3).size() == 8);
}

// The periodic interpolant passes through its points, its derivatives alike at both ends, for every degree and from two points,
// whose period holds a B-spline more than once.
TEST(periodic_interpolation)
{
  for (std::size_t k {2}; k <= 6; ++k) {
    for (const std::size_t n : {std::size_t {2}, std::size_t {3}, std::size_t {4}, std::size_t {5}, std::size_t {8}, std::size_t {40}}) {
      reals          x;
      std::vector<C> y;
      for (std::size_t i {0}; i < n; ++i) {
        const auto at {static_cast<double>(i)};
        x.push_back(at + (0.2 * std::sin(at)));
        y.push_back(i + 1 == n ? y.front() : C {std::cos(2.0 * at), at});
      }
      const b_spline<C> s {numerical::periodic_interpolating_spline(x, tensor<C> {{n}, y}, k)};
      EXPECT(s.extrapolates() == extrapolation::periodic);
      EXPECT(near(s(row(x)), y, 1e-10));
      const double period {x.back() - x.front()};
      EXPECT(near(item(s(row({x[0] + 0.3 + period}))).real(), item(s(row({x[0] + 0.3}))).real(), 1e-9));
      for (std::size_t nu {0}; nu < k; ++nu) {
        const tensor<C> ends {s(row({x.front(), x.back()}), nu, extrapolation::extend)};
        EXPECT(std::abs(item(ends, 0) - item(ends, 1)) <= 1e-7 * std::max(1.0, std::abs(item(ends, 0))));
      }
    }
  }
}

// Least squares: a polynomial's own coefficients back by both solvers; the residual orthogonal to the B-splines; weights; a
// weight of zero as a point fewer; repeated points.
TEST(least_squares)
{
  const reals t {0.0, 0.0, 0.0, 0.0, 2.0, 5.0, 5.0, 5.0, 5.0};
  reals       x;
  reals       y;
  reals       w;
  for (std::size_t i {0}; i <= 20; ++i) {
    const auto at {static_cast<double>(i)};
    x.push_back(at / 4.0);
    y.insert(y.end(), {power(at / 4.0, 3), std::sin(at)});
    w.push_back(1.0 + (0.5 * std::cos(at)));
  }
  x[7]  = x[6];
  y[14] = y[12];
  for (const auto solver : {numerical::spline_solver::qr, numerical::spline_solver::normal_equations}) {
    const b_spline<double> s      {numerical::least_squares_spline(x, tensor<double> {{21, 2}, y}, t, 3, w, solver)};
    const tensor<double>   fitted {s(row(x))};
    const tensor<double>   b      {numerical::b_spline_basis(t, 3, x)};
    reals                  against(5, 0.0);
    for (std::size_t i {0}; i < x.size(); ++i) {
      EXPECT(near(item(fitted, 2 * i), y[2 * i], 1e-9));
      const std::size_t first {x[i] < 2.0 ? std::size_t {0} : std::size_t {1}};
      for (std::size_t a {0}; a < 4; ++a) {
        against[first + a] += item(b, (4 * i) + a) * w[i] * w[i] * (y[(2 * i) + 1] - item(fitted, (2 * i) + 1));
      }
    }
    EXPECT(std::ranges::all_of(against, [](double v) { return std::abs(v) < 1e-10; }));
  }
  const auto line = [](const reals& at, const reals& values, const reals& weights) {
                      return numerical::least_squares_spline(at, row(values), {0.0, 0.0, 3.0, 3.0}, 1, weights)(row({0.0, 3.0}));
                    };
  const tensor<double> fewer {line({0.0, 2.0, 3.0}, {1.0, 0.0, 2.0}, {1.0, 1.0, 1.0})};
  EXPECT(near(line({0.0, 1.0, 2.0, 3.0}, {1.0, 77.0, 0.0, 2.0}, {1.0, 0.0, 1.0, 1.0}), reals {item(fewer, 0), item(fewer, 1)}));
}

// Points that leave a coefficient undetermined are refused by structure, where rounding hides it from the factors: by
// interpolation, by both solvers, by weights of zero, by one point given many times.
TEST(undetermined_coefficients_are_refused)
{
  const reals x    {0.0, 1.0, 2.0, 3.0, 4.0};
  const reals ones (5, 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, row(x), {0.0, 0.0, 0.0, 0.2, 0.3, 4.0, 4.0, 4.0}, 2)), numerical::singular_matrix_error);
  for (const auto solver : {numerical::spline_solver::qr, numerical::spline_solver::normal_equations}) {
    EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(x, row(x), {0.0, 0.0, 0.2, 0.3, 4.0, 4.0}, 1, ones, solver)), numerical::singular_matrix_error);
    EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(x, row(x), {0.0, 0.0, 3.5, 3.6, 4.0, 4.0}, 1, ones, solver)), numerical::singular_matrix_error);
    EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(reals(5, 1.0), row(x), {0.0, 0.0, 4.0, 4.0}, 1, ones, solver)), numerical::singular_matrix_error);
    EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(x, row(x), {0.0, 0.0, 4.0, 4.0}, 1, reals(5, 0.0), solver)), numerical::singular_matrix_error);
  }
  // derivatives given where the points leave no room for them: a zero row, and a B-spline out of the band
  using end = std::vector<numerical::end_derivative<double>>;
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 3.5, 3.6, 4.0}, tensor<double> {{4}, {0.0, 1.0, 2.0, 3.0}}, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0}, 1,
                                                                  end {{1, {0.0}}})),
                numerical::singular_matrix_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 4.0}, tensor<double> {{2}, {0.0, 1.0}}, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0}, 1,
                                                                  end {{1, {0.0}}, {1, {0.0}}, {1, {0.0}}})),
                numerical::singular_matrix_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({1.0, 2.0, 3.0, 4.0}, tensor<double> {{4}, {0.0, 1.0, 2.0, 3.0}}, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0}, 1, {},
                                                                  end {{1, {0.0}}})),
                numerical::singular_matrix_error);
}

// A pivot that rounding leaves at zero sends the system to the solver with exchanges.
TEST(a_pivot_lost_to_rounding)
{
  numerical::buffer<double>       b    {1.0, 1.0};
  const numerical::buffer<double> flat {0.5, 0.5, 0.5, 0.5};
  EXPECT(!numerical::detail::collocation_solve(flat, {1, 1}, 1, b, 1));
  // points so near that their rows are one another's to the last bit
  const double         near_one {std::nextafter(1.0, 2.0)};
  const reals          t        {-1e9, -1e9, 1e9, 1e9};
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({1.0, near_one}, row({1.0, 2.0}), t, 1)), numerical::singular_matrix_error);
}

// The smoothing spline: the interpolant without a penalty, the weighted line for a huge one, natural ends; two columns each its
// own; the penalty found no worse by the cross-validation than its neighbours.
TEST(smoothing)
{
  reals x;
  reals y;
  reals w;
  for (std::size_t i {0}; i < 25; ++i) {
    const auto at {static_cast<double>(i)};
    x.push_back(at + (0.3 * std::sin(at * at)));
    y.insert(y.end(), {std::sin(at / 4.0) + (0.2 * std::cos(37.0 * at)), at});
    w.push_back(1.0 + (0.5 * std::cos(at)));
  }
  const tensor<double>   values {{25, 2}, y};
  const b_spline<double> exact  {numerical::smoothing_spline(x, values, w, 0.0)};
  EXPECT(near(exact(row(x)), y, 1e-10));
  const tensor<double> bend     {exact(row({x.front(), x.back()}), 2)};
  EXPECT(std::ranges::all_of(bend.data(), [](double v) { return std::abs(v) < 1e-8; }));
  const b_spline<double> stiff  {numerical::smoothing_spline(x, values, w, 1e9)};
  EXPECT(near(item(stiff(row({5.0, 10.0})), 3) - item(stiff(row({5.0, 10.0})), 1), 5.0, 0.05));
  EXPECT(std::abs(item(stiff(row({12.0}), 2))) < 1e-6);

  const b_spline<double> found {numerical::smoothing_spline(x, values, w)};
  EXPECT(near(item(found(row({5.0}))), item(numerical::smoothing_spline(x, row([&] {
                                                                                 reals first;
                                                                                 for (std::size_t i {0}; i < 25; ++i) {
                                                                                   first.push_back(y[2 * i]);
                                                                                 }
                                                                                 return first;
                                                                               }()), w)(row({5.0})))));
  const numerical::detail::smoothing_problem problem {x, w};
  numerical::buffer<double>                  first(25);
  for (std::size_t i {0}; i < 25; ++i) {
    first[i] = y[2 * i];
  }
  const auto   score = [&](double lam) { return problem.cross_validation(lam, first); };
  const double best  {numerical::detail::bounded_minimum(score, 0.0, 25.0)};
  EXPECT(score(best) <= score(best * 0.98) && score(best) <= score(best * 1.02));
}

// SciPy's coefficients, for a penalty given and for the one found; the cross-validation by its definition, the smoother's diagonal read
// off the splines of the unit vectors.
TEST(smoothing_as_scipy)
{
  const reals          x {0.0, 1.0, 2.5, 3.0, 5.0, 6.0};
  const tensor<double> y {row({1.0, 3.0, 2.0, 4.0, 1.0, 0.0})};
  const reals          w {1.0, 2.0, 1.0, 0.5, 1.0, 3.0};
  EXPECT(near(numerical::smoothing_spline(x, y, w, 0.7).coefficients(), reals {1.6056827857553457, 1.9678138107920016, 2.873141373383641, 2.8779580453590614, 2.5838012542205977, 1.480530876595836, 0.38734413461731076, 0.022948553957802265}, 1e-11));
  EXPECT(near(numerical::smoothing_spline(x, y, w).coefficients(), reals {1.9040313135907718, 2.1161559926754974, 2.646467690387311, 2.714433694308226, 2.3664865032788405, 1.4183993003569808, 0.41710700543600976, 0.08334290712901948}, 1e-4));
  reals          eye(36, 0.0);
  for (std::size_t i {0}; i < 6; ++i) {
    eye[7 * i] = 1.0;
  }
  const tensor<double> smoother {numerical::smoothing_spline(x, tensor<double> {{6, 6}, eye}, w, 0.7)(row(x))};
  const tensor<double> fitted   {numerical::smoothing_spline(x, y, w, 0.7)(row(x))};
  double               trace    {0.0};
  double               left     {0.0};
  for (std::size_t i {0}; i < 6; ++i) {
    trace += item(smoother, 7 * i);
    left  += (item(y, i) - item(fitted, i)) * (item(y, i) - item(fitted, i));
  }
  const double share {1.0 - (trace / 6.0)};
  EXPECT(near(numerical::detail::smoothing_problem {x, w}.cross_validation(0.7, {1.0, 3.0, 2.0, 4.0, 1.0, 0.0}), left / 6.0 / (share * share), 1e-11));
}

// The bounded minimiser: parabolas, sections, a least at each end, a flat function, a NaN, and one that never ends.
TEST(the_bounded_minimum)
{
  using numerical::detail::bounded_minimum;
  EXPECT(near(bounded_minimum([](double v) { return (v - 2.0) * (v - 2.0); }, 0.0, 9.0), 2.0, 1e-5));
  EXPECT(near(bounded_minimum([](double v) { return std::cos(v) + (v / 10.0); }, 0.0, 7.0), 3.0414, 1e-4));
  EXPECT(near(bounded_minimum([](double v) { return std::abs(v - 1.0); }, -4.0, 3.0), 1.0, 1e-5));
  EXPECT(bounded_minimum([](double v) { return v; }, 1.0, 2.0) < 1.0001);
  EXPECT(bounded_minimum([](double v) { return -v; }, 1.0, 2.0) > 1.9999);
  EXPECT(near(bounded_minimum([](double v) { return std::pow(v - 0.7, 4.0); }, 0.0, 5.0), 0.7, 1e-2));
  EXPECT(std::isfinite(bounded_minimum([](double) { return 1.0; }, 0.0, 1.0)));
  // functions of many turns and of an exponential, whose parabolas fall past either end and whose third best is kept by each rule
  const auto least = [](const std::function<double(double)>& f, double end) {
                       const double at {bounded_minimum(f, 0.0, end)};
                       return f(at) <= f(std::max(0.0, at - 1e-3)) + 1e-5 && f(at) <= f(std::min(end, at + 1e-3)) + 1e-5; // an end is never taken
                     };
  EXPECT(least([](double v) { return std::pow(std::abs(v - 0.77), 5.2); }, 1.0));
  EXPECT(least([](double v) { return std::cos(6.3 * v) + (0.29 * v); }, 1.0));
  EXPECT(least([](double v) { return std::cos(8.5 * v) + (0.39 * v); }, 4.0));
  EXPECT(least([](double v) { return std::exp(3.4 * v) - (0.36 * v * 9.0); }, 1.0));
  EXPECT(least([](double v) { return std::cos(8.0 * v) + (0.24 * v); }, 5.0));
  EXPECT_THROWS(static_cast<void>(bounded_minimum([](double) { return quiet; }, 0.0, 1.0)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(bounded_minimum([](double v) { return v < 0.9 ? 1.0 / v : quiet; }, 0.0, 1.0)), numerical::argument_error);
  int calls {0};
  EXPECT_THROWS(static_cast<void>(bounded_minimum([&calls](double v) { ++calls; return v; }, 0.0, 1.0, -1.0)), numerical::argument_error);
  EXPECT(calls == 500);
  // SciPy's minimize_scalar(method='bounded') step for step
  EXPECT(near(bounded_minimum([](double v) { return std::cos(6.3 * v) + (0.29 * v); }, 0.0, 1.0), 0.4913563195630707, 1e-10));
  EXPECT(near(bounded_minimum([](double v) { return std::cos(8.5 * v) + (0.39 * v); }, 0.0, 4.0), 2.5817938829481113, 1e-10));
  EXPECT(near(bounded_minimum([](double v) { return std::cos(8.0 * v) + (0.24 * v); }, 0.0, 5.0), 1.174346649123785, 1e-10));
  EXPECT(near(bounded_minimum([](double v) { return std::pow(std::abs(v - 0.77), 5.2); }, 0.0, 1.0), 0.7699985828453484, 1e-10));
}

// A cubic spline and its B-spline are one function, for each condition's knots, two columns and complex.
TEST(from_the_power_basis)
{
  using kind = numerical::spline_end<double>::kind;
  const reals          x  {0.0, 1.0, 2.5, 3.0, 5.0};
  const tensor<double> y  {{5, 2}, {1.0, 0.0, 3.0, 2.0, 2.0, 5.0, 4.0, 1.0, 1.0, 0.0}};
  const reals          at {-0.5, 0.0, 0.7, 2.5, 2.9, 4.4, 5.0, 6.0};
  const auto           agrees = [&](kind condition, const reals& t) {
                                  const numerical::spline_end<double> end  {.condition = condition, .value = condition == kind::second ? reals {0.0, 0.0} : reals {}};
                                  const auto                          p    {numerical::cubic_spline(x, y, end, end)};
                                  const tensor<double>                want {p(row(at))};
                                  return near(numerical::b_spline_of(p, t)(row(at)), items(want), 1e-10);
                                };
  EXPECT(agrees(kind::not_a_knot, numerical::not_a_knot_knots(x, 3)));
  EXPECT(agrees(kind::second, numerical::clamped_knots(x, 3)));
  EXPECT(agrees(kind::periodic, numerical::periodic_knots(x, 3)));
}

TEST(the_splines_refusals)
{
  const reals          t    {0.0, 0.0, 1.0, 1.0};
  const reals          x    {0.0, 0.5, 1.0};
  const tensor<double> y    {row({0.0, 1.0, 2.0})};
  const reals          ones (3, 1.0);
  EXPECT_THROWS(static_cast<void>(b_spline<double> {{0.0, 1.0, 2.0}, y, 1}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(b_spline<double> {{0.0, 1.0, 0.5, 2.0}, y, 1}), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(b_spline<double> {{0.0, 1.0, 2.0, infinite}, y, 1}), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(b_spline<double> {t, row({1.0}), 1}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(b_spline<double> {t, tensor<double> {shape {}, reals {1.0}}, 1}), numerical::dimension_error);

  const reals knots {0.0, 0.0, 0.5, 1.0, 1.0};
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 1.0}, y, knots, 1)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({}, row({}), knots, 1)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 1.0}, tensor<double> {shape {}, reals {1.0}}, knots, 1)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 0.5, 0.2}, y, knots, 1)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 0.5, infinite}, y, knots, 1)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline({0.0, 0.5, 1.5}, y, knots, 1)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, row({0.0, quiet, 1.0}), knots, 1)), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, y, t, 1)), numerical::dimension_error);
  using end = std::vector<numerical::end_derivative<double>>;
  const reals more {0.0, 0.0, 0.3, 0.6, 1.0, 1.0};
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, y, more, 1, end {{2, {0.0}}})), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, y, more, 1, end {{1, {0.0, 0.0}}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::interpolating_spline(x, y, more, 1, end {{1, {quiet}}})), numerical::non_finite_error);

  EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(x, y, t, 1, {1.0})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline({0.0}, row({1.0}), t, 1, {1.0})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::least_squares_spline(x, y, t, 1, {1.0, quiet, 1.0})), numerical::non_finite_error);

  const reals          five   {0.0, 1.0, 2.0, 3.0, 4.0};
  const tensor<double> values {row({0.0, 1.0, 0.0, 1.0, 0.0})};
  const reals          w      (5, 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::smoothing_spline(x, y, ones)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::smoothing_spline(five, values, ones)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::smoothing_spline(five, values, {1.0, 1.0, 0.0, 1.0, 1.0})), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::smoothing_spline(five, values, w, -1.0)), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::smoothing_spline(five, values, w, quiet)), numerical::argument_error);
  const numerical::detail::smoothing_problem problem {five, w};
  EXPECT_THROWS(static_cast<void>(problem.cross_validation(-1e6, numerical::buffer<double>(5, 1.0))), numerical::argument_error);
}
