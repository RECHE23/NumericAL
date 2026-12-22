// numerical::sparse_lu_decomposition: P A Q = L U and the solutions of the three systems on drawn matrices of many densities, in each
// element type; the order of the columns, a permutation that keeps the factors of a grid sparse; the pivots chosen; triangular
// systems by rows and by columns; the refusals.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::buffer;
  using numerical::csr_matrix;
  using numerical::matrix;
  using numerical::sparse_lu_decomposition;
  using numerical::vector;
  using numerical::detail::column_ordering;
  using numerical::detail::csr_arrays;
  using numerical::detail::csr_view;
  using numerical::detail::sparse_elimination;
  using numerical::detail::sparse_factors;
  using numerical::detail::sparse_system;

  //! \brief The next number of a small linear congruential generator, the same on every platform.
  std::uint32_t drawn(std::uint32_t& state)
  {
    state = (state * 1103515245U) + 12345U;
    return state >> 16U;
  }

  template <typename T>
  T entry(std::uint32_t& state)
  {
    const auto part {(static_cast<double>(drawn(state) % 2001U) / 1000.0) - 1.0};
    if constexpr (numerical::detail::split_complex<T>) {
      using R = T::value_type;
      return {static_cast<R>(part), static_cast<R>((static_cast<double>(drawn(state) % 2001U) / 1000.0) - 1.0)};
    }
    else {
      return static_cast<T>(part);
    }
  }

  //! \brief A square matrix of about \p percent elements in a hundred, a greater one on a scrambled diagonal so that none is singular.
  template <typename T>
  csr_matrix<T> scrambled(std::size_t   n,
                          std::uint32_t percent,
                          std::uint32_t seed)
  {
    std::uint32_t             state {seed};
    std::vector<std::int64_t> row;
    std::vector<std::int64_t> column;
    std::vector<T>            values;
    for (std::size_t i {0}; i < n; ++i) {
      row.push_back(static_cast<std::int64_t>(i));
      column.push_back(static_cast<std::int64_t>((i + (n / 3) + 1) % n));
      values.push_back(entry<T>(state) + T((static_cast<float>(n * percent) / 60.0F) + 2.0F));
      for (std::size_t j {0}; j < n; ++j) {
        if (drawn(state) % 100U < percent) {
          row.push_back(static_cast<std::int64_t>(i));
          column.push_back(static_cast<std::int64_t>(j));
          values.push_back(entry<T>(state));
        }
      }
    }
    return csr_matrix<T>::from_triplets(n, n, row, column, values);
  }

  template <typename T>
  csr_view<T> view_of(const csr_matrix<T>& a)
  {
    return {a.rows(), a.cols(), a.offsets().data(), a.columns().data(), a.values().data()};
  }

  template <typename T>
  csr_view<T> view_of(const csr_arrays<T>& a)
  {
    const std::size_t n {a.offsets.size() - 1};
    return {n, n, a.offsets.data(), a.columns.data(), a.values.data()};
  }

  template <typename T>
  double size_of(const T& x)
  {
    return static_cast<double>(std::abs(x));
  }

  //! \brief Whether the rows of each column strictly increase.
  template <typename T>
  bool in_order(const csr_arrays<T>& a)
  {
    bool ok {true};
    for (std::size_t j {0}; j + 1 < a.offsets.size(); ++j) {
      for (auto k {static_cast<std::size_t>(a.offsets[j]) + 1}; k < static_cast<std::size_t>(a.offsets[j + 1]); ++k) {
        ok = ok && a.columns[k - 1] < a.columns[k];
      }
    }
    return ok;
  }

  //! \brief Whether \p places holds each of 0, 1, … once.
  bool permutes(const buffer<std::int64_t>& places)
  {
    std::vector<std::int64_t> sorted(places.begin(), places.end());
    std::ranges::sort(sorted);
    std::vector<std::int64_t> want(places.size());
    std::iota(want.begin(), want.end(), 0);
    return sorted == want;
  }

  //! \brief Factorises the matrix whose columns are \p a's rows, and checks the factors and the three systems.
  template <typename T>
  bool factorises(const csr_matrix<T>& a,
                  bool                 natural,
                  double               threshold,
                  double               tolerance)
  {
    const std::size_t        n {a.rows()};
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t {0});
    if (!natural) {
      order = column_ordering {a.offsets(), a.columns()}.order();
    }
    const sparse_factors<T> f       {sparse_elimination<T> {view_of(a), threshold}.factors(order)};
    bool                    ok      {permutes(f.row_places) && permutes(f.column_places) && in_order(f.lower) && in_order(f.upper)};
    const buffer<T>         columns {numerical::detail::csr_dense(view_of(a))}; // the columns of the matrix, one after the other
    const buffer<T>         l       {numerical::detail::csr_dense(view_of(f.lower))};
    const buffer<T>         u       {numerical::detail::csr_dense(view_of(f.upper))};
    for (std::size_t j {0}; j < n; ++j) {
      const auto to {static_cast<std::size_t>(f.column_places[j])};
      ok = ok && l[(j * n) + j] == T(1);
      for (std::size_t i {0}; i < n; ++i) {
        const auto row {static_cast<std::size_t>(f.row_places[i])};
        T          sum {};
        for (std::size_t k {0}; k <= std::min(row, to); ++k) {
          sum += l[(k * n) + row] * u[(to * n) + k];
        }
        ok = ok && size_of(sum - columns[(j * n) + i]) < tolerance && (i >= j || l[(j * n) + i] == T {}) && (i <= j || u[(j * n) + i] == T {});
      }
    }
    std::uint32_t state {static_cast<std::uint32_t>(n) + 5U};
    buffer<T>     x(n * 2);
    std::generate(x.begin(), x.end(), [&] { return entry<T>(state); });
    for (const sparse_system system : {sparse_system::plain, sparse_system::transposed, sparse_system::adjoint}) {
      buffer<T> b(n * 2, T {});
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t j {0}; j < n; ++j) {
          T value {system == sparse_system::plain ? columns[(j * n) + i] : columns[(i * n) + j]};
          if constexpr (numerical::detail::split_complex<T>) {
            value = system == sparse_system::adjoint ? std::conj(value) : value;
          }
          b[2 * i]       += value * x[2 * j];
          b[(2 * i) + 1] += value * x[(2 * j) + 1];
        }
      }
      const buffer<T> y {numerical::detail::solve_factored<T>(view_of(f.lower), view_of(f.upper), f.row_places, f.column_places, system, b.data(), 2)};
      for (std::size_t k {0}; k < y.size(); ++k) {
        ok = ok && size_of(y[k] - x[k]) < 20 * tolerance;
      }
    }
    return ok;
  }

  template <typename T>
  bool factorises_all(double tolerance)
  {
    bool          ok   {true};
    std::uint32_t seed {1};
    for (const std::size_t n : {std::size_t {1}, std::size_t {2}, std::size_t {9}, std::size_t {40}, std::size_t {150}}) {
      for (const std::uint32_t percent : {0U, 2U, 10U, 60U}) {
        const csr_matrix<T> a {scrambled<T>(n, percent, ++seed)};
        ok = ok && factorises(a, false, 1.0, tolerance) && factorises(a, true, 1.0, tolerance) && factorises(a, false, 0.1, 10 * tolerance);
      }
    }
    return ok;
  }

  struct triplets
  {
    std::vector<std::int64_t> row;
    std::vector<std::int64_t> column;
    std::vector<double>       values;

    void put(std::size_t i,
             std::size_t j,
             double      value)
    {
      row.push_back(static_cast<std::int64_t>(i));
      column.push_back(static_cast<std::int64_t>(j));
      values.push_back(value);
    }
  };

  //! \brief The five-point operator on a \p side × \p side grid.
  csr_matrix<double> grid(std::size_t side)
  {
    triplets out;
    for (std::size_t i {0}; i < side; ++i) {
      for (std::size_t j {0}; j < side; ++j) {
        const std::size_t at {(i * side) + j};
        out.put(at, at, 4.5);
        if (j + 1 < side) {
          out.put(at, at + 1, -1.25);
          out.put(at + 1, at, -0.75);
        }
        if (i + 1 < side) {
          out.put(at, at + side, -1.0);
          out.put(at + side, at, -0.875);
        }
      }
    }
    return csr_matrix<double>::from_triplets(side * side, side * side, out.row, out.column, out.values);
  }

  template <typename T>
  bool solves_and_refuses(double tolerance)
  {
    const csr_matrix<T>              a     {scrambled<T>(60, 5, 77)};
    const sparse_lu_decomposition<T> lu    {a};
    std::uint32_t                    state {3};
    buffer<T>                        whole(120);
    std::generate(whole.begin(), whole.end(), [&] { return entry<T>(state); });
    const matrix<T> x  {matrix<T>(60, 2, whole)};
    const matrix<T> y  {lu.solve(a * x)};
    const vector<T> v  {vector<T>(buffer<T>(whole.begin(), whole.begin() + 60))};
    const vector<T> w  {lu.solve(a * v)};
    bool            ok {lu.stored() >= a.stored()};
    for (std::size_t i {0}; i < 60; ++i) {
      ok = ok && size_of(w[i] - v[i]) < tolerance && size_of(y(i, 0) - x(i, 0)) < tolerance && size_of(y(i, 1) - x(i, 1)) < tolerance;
    }
    EXPECT_THROWS((void)lu.solve(vector<T> {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)lu.solve(matrix<T>(2, 1, buffer<T>(2, T(1)))), numerical::dimension_error);
    EXPECT_THROWS((void)sparse_lu_decomposition<T> {csr_matrix<T>::from_triplets(2, 3, {0}, {1}, {T(1)})}, numerical::dimension_error);
    EXPECT_THROWS((void)sparse_lu_decomposition<T> {csr_matrix<T>::from_triplets(2, 2, {0}, {1}, {T(1)})}, numerical::singular_matrix_error);
    EXPECT_THROWS((void)sparse_lu_decomposition<T> {csr_matrix<T>::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T(1), T(2), T(2), T(4)})},
                  numerical::singular_matrix_error);
    return ok;
  }

  template <typename T>
  bool triangular_systems()
  {
    using numerical::detail::triangular_system;
    // [[2, ·, ·], [1, 4, ·], [3, 0, 5]] by its rows, with elements above the diagonal that are not read.
    const csr_matrix<T> a  {csr_matrix<T>::from_triplets(3, 3, {0, 0, 1, 1, 2, 2}, {0, 2, 0, 1, 0, 2}, {T(2), T(9), T(1), T(4), T(3), T(5)})};
    buffer<T>           x  {T(2), T(9), T(13)};
    numerical::detail::solve_triangular(view_of(a), triangular_system {}, x.data(), 1);
    bool                ok {x == buffer<T> {T(1), T(2), T(2)}};
    // The same lines as the columns of an upper triangular matrix, and by rows of one.
    buffer<T>           y  {T(9), T(8), T(10)};
    numerical::detail::solve_triangular(view_of(a), {.lower = true, .across = true, .unit = false, .conjugate = false}, y.data(), 1);
    ok                                                      = ok && y == buffer<T> {T(0.5F), T(2), T(2)};
    buffer<T> z {T(20), T(8), T(10)};
    numerical::detail::solve_triangular(view_of(a), {.lower = false, .across = false, .unit = false, .conjugate = false}, z.data(), 1);
    ok                                                      = ok && z == buffer<T> {T(1), T(2), T(2)};
    buffer<T> w {T(1), T(2), T(11)};
    numerical::detail::solve_triangular(view_of(a), {.lower = false, .across = true, .unit = true, .conjugate = true}, w.data(), 1);
    ok                                                      = ok && w == buffer<T> {T(1), T(2), T(2)};
    // A unit diagonal needs none stored.
    const csr_matrix<T> strict {csr_matrix<T>::from_triplets(2, 2, {0}, {1}, {T(3)})};
    buffer<T>           q      {T(7), T(2)};
    numerical::detail::solve_triangular(view_of(strict), {.lower = false, .across = false, .unit = true, .conjugate = false}, q.data(), 1);
    ok                                                           = ok && q == buffer<T> {T(1), T(2)};
    const csr_matrix<T> hollow {csr_matrix<T>::from_triplets(2, 2, {0, 1}, {0, 0}, {T(1), T(1)})};
    const csr_matrix<T> zero   {csr_matrix<T>::from_triplets(2, 2, {0, 1}, {0, 1}, {T(1), T(0)})};
    buffer<T>           v(2, T(1));
    EXPECT_THROWS(numerical::detail::solve_triangular(view_of(hollow), triangular_system {}, v.data(), 1), numerical::singular_matrix_error);
    const csr_matrix<T> beyond {csr_matrix<T>::from_triplets(2, 2, {0, 1}, {1, 1}, {T(1), T(1)})};
    EXPECT_THROWS(numerical::detail::solve_triangular(view_of(beyond), triangular_system {}, v.data(), 1), numerical::singular_matrix_error);
    EXPECT_THROWS(numerical::detail::solve_triangular(view_of(zero), triangular_system {}, v.data(), 1), numerical::singular_matrix_error);
    return ok;
  }

  template <typename T>
  bool chooses_its_pivots()
  {
    const std::vector<std::size_t> order   {0, 1};
    const auto                     a       {csr_matrix<T>::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T(1), T(2), T(1), T(1)})}; // columns (1, 2) and (1, 1)
    const sparse_factors<T>        partial {sparse_elimination<T> {view_of(a), 1.0}.factors(order)};
    const sparse_factors<T>        relaxed {sparse_elimination<T> {view_of(a), 0.5}.factors(order)};
    bool                           ok      {partial.row_places[0] == 1 && relaxed.row_places[0] == 0};
    // A diagonal of exactly zero is no pivot, whatever the threshold.
    const auto              b              {csr_matrix<T>::from_triplets(2, 2, {0, 0, 1}, {0, 1, 0}, {T(0), T(1), T(1)})};
    const sparse_factors<T> zero           {sparse_elimination<T> {view_of(b), 0.0}.factors(order)};
    ok = ok && zero.row_places[0] == 1;
    const T         nan                    {std::numeric_limits<float>::quiet_NaN()};
    const auto      c                      {csr_matrix<T>::from_triplets(2, 2, {0, 0, 1}, {0, 1, 1}, {nan, T(1), T(1)})};
    const vector<T> x                      {sparse_lu_decomposition<T> {c}.solve(vector<T> {T(1), T(1)})};
    return ok && std::isnan(size_of(x[0]));
  }
} // namespace

TEST(sparse_lu_factorises_and_solves_every_system)
{
  EXPECT(factorises_all<double>(1e-10));
  EXPECT(factorises_all<float>(2e-2));
  EXPECT(factorises_all<std::complex<double>>(1e-10));
  EXPECT(factorises_all<std::complex<float>>(2e-2));
}

TEST(sparse_lu_solves_and_refuses_what_does_not_fit)
{
  EXPECT(solves_and_refuses<double>(1e-10));
  EXPECT(solves_and_refuses<float>(1e-2));
  EXPECT(solves_and_refuses<std::complex<double>>(1e-10));
  EXPECT(solves_and_refuses<std::complex<float>>(1e-2));
}

TEST(sparse_triangular_systems_read_their_triangle)
{
  EXPECT(triangular_systems<double>());
  EXPECT(triangular_systems<float>());
  EXPECT(triangular_systems<std::complex<double>>());
  EXPECT(triangular_systems<std::complex<float>>());
}

// The order of a grid's columns fills a small part of what their own does, and blocks past the widest hold.
TEST(sparse_lu_orders_a_grid)
{
  const csr_matrix<double> a {grid(40)};
  std::vector<std::size_t> natural(1600);
  std::iota(natural.begin(), natural.end(), std::size_t {0});
  const auto ordered {column_ordering {a.offsets(), a.columns()}.order()};
  const auto few     {sparse_elimination<double> {view_of(a), 1.0}.factors(ordered)};
  const auto many    {sparse_elimination<double> {view_of(a), 1.0}.factors(natural)};
  EXPECT(few.lower.values.size() + few.upper.values.size() < 80000);
  EXPECT(many.lower.values.size() + many.upper.values.size() > 120000);
  EXPECT(factorises(scrambled<double>(300, 100, 9), true, 1.0, 1e-8)); // full: blocks of 128 columns
  // A row nearly full joins every column: left out of the order, the others' stays the grid's.
  std::vector<std::int64_t> row;
  std::vector<std::int64_t> column;
  std::vector<double>       values;
  for (std::size_t i {0}; i < 1600; ++i) {
    row.push_back(static_cast<std::int64_t>(i));
    column.push_back(static_cast<std::int64_t>(i));
    values.push_back(4.0);
    row.push_back(static_cast<std::int64_t>(i)); // the lines are columns: an element of each in row 0
    column.push_back(0);
    values.push_back(0.5);
  }
  const auto arrow {csr_matrix<double>::from_triplets(1600, 1600, row, column, values)};
  const auto kept  {sparse_elimination<double> {view_of(arrow), 1.0}.factors(column_ordering {arrow.offsets(), arrow.columns()}.order())};
  EXPECT(kept.lower.values.size() + kept.upper.values.size() < 5000);
}

// The diagonal is the pivot where its magnitude reaches the threshold's part of the greatest; a NaN is kept for the solution to show.
TEST(sparse_lu_chooses_its_pivots)
{
  EXPECT(chooses_its_pivots<double>());
  EXPECT(chooses_its_pivots<float>());
  EXPECT(chooses_its_pivots<std::complex<double>>());
  EXPECT(chooses_its_pivots<std::complex<float>>());
}
