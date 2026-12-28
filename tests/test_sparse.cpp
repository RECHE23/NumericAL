// numerical::csr_matrix: each operation against the dense one of the same matrices, drawn at several densities in every
// element type, integers wrapped; the order of the elements, the zeros kept and left out, the threads, the refusals.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::csr_matrix;
  using numerical::buffer;
  using numerical::matrix;
  using numerical::sparse_operation;
  using numerical::vector;

  //! \brief The next number of a small linear congruential generator, the same on every platform.
  std::uint32_t drawn(std::uint32_t& state)
  {
    state = (state * 1103515245U) + 12345U;
    return state >> 16U;
  }

  //! \brief A small whole number of \p T, complex numbers with two parts: every sum and product of them is exact.
  template <typename T>
  T entry(std::uint32_t& state)
  {
    const auto part {static_cast<int>(drawn(state) % 9U) - 4};
    if constexpr (numerical::detail::split_complex<T>) {
      using R = T::value_type;
      return {static_cast<R>(part), static_cast<R>(static_cast<int>(drawn(state) % 5U) - 2)};
    }
    else {
      return static_cast<T>(part);
    }
  }

  //! \brief A matrix written element by element.
  template <typename T>
  struct grid
  {
    std::size_t rows;
    std::size_t cols;
    buffer<T>   elements;

    grid(std::size_t r,
         std::size_t c)
      : rows {r}, cols {c}, elements(r * c, T {})
    {}

    T& operator()(std::size_t i,
                  std::size_t j)
    {
      return elements[(i * cols) + j];
    }

    [[nodiscard]] matrix<T> whole() const
    {
      return matrix<T>(rows, cols, elements);
    }
  };

  //! \brief A matrix with about \p percent elements in a hundred not zero.
  template <typename T>
  matrix<T> sparse_dense(std::size_t    rows,
                         std::size_t    cols,
                         std::uint32_t  percent,
                         std::uint32_t& state)
  {
    grid<T> out(rows, cols);
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        out(i, j) = drawn(state) % 100U < percent ? entry<T>(state) : T {};
      }
    }
    return out.whole();
  }

  template <typename T>
  bool same(const matrix<T>& a,
            const matrix<T>& b)
  {
    return a.rows() == b.rows() && a.cols() == b.cols() && std::equal(a.begin(), a.end(), b.begin());
  }

  //! \brief Whether \p a is canonical and holds no zero.
  template <typename T>
  bool canonical(const csr_matrix<T>& a)
  {
    bool ok {a.offsets().size() == a.rows() + 1 && a.offsets().front() == 0 && a.columns().size() == a.stored()};
    for (std::size_t i {0}; ok && i < a.rows(); ++i) {
      for (auto k {static_cast<std::size_t>(a.offsets()[i])}; k < static_cast<std::size_t>(a.offsets()[i + 1]); ++k) {
        ok = ok && a.values()[k] != T {} && (k == static_cast<std::size_t>(a.offsets()[i]) || a.columns()[k - 1] < a.columns()[k]);
      }
    }
    return ok;
  }

  //! \brief `op` of two dense elements, as \ref sparse_operation defines it.
  template <typename T>
  T dense_operation(sparse_operation operation,
                    const T&         a,
                    const T&         b)
  {
    const auto less {[](const T& x, const T& y) {
                       if constexpr (numerical::detail::split_complex<T>) {
                         return x.real() != y.real() ? x.real() < y.real() : x.imag() < y.imag();
                       }
                       else {
                         return x < y;
                       }
                     }};
    switch (operation) {
      case sparse_operation::plus:
        return a + b;
      case sparse_operation::minus:
        return a - b;
      case sparse_operation::times:
        return a * b;
      case sparse_operation::maximum:
        return less(a, b) ? b : a;
      case sparse_operation::minimum:
        return less(b, a) ? b : a;
      case sparse_operation::unequal:
        return a != b ? T(1) : T(0);
      case sparse_operation::less:
        return less(a, b) ? T(1) : T(0);
      default:
        return less(b, a) ? T(1) : T(0);
    }
  }

  template <typename T>
  bool agrees_with_dense(std::size_t   rows,
                         std::size_t   cols,
                         std::uint32_t percent)
  {
    std::uint32_t       state {static_cast<std::uint32_t>((rows * 31) + cols + percent)};
    const matrix<T>     a     {sparse_dense<T>(rows, cols, percent, state)};
    const matrix<T>     b     {sparse_dense<T>(rows, cols, percent, state)};
    const matrix<T>     c     {sparse_dense<T>(cols, 13, percent, state)};
    const csr_matrix<T> sa    {csr_matrix<T>::from_dense(a)};
    const csr_matrix<T> sb    {csr_matrix<T>::from_dense(b)};
    const csr_matrix<T> sc    {csr_matrix<T>::from_dense(c)};
    bool                ok    {canonical(sa) && same(sa.dense(), a)};
    grid<T>             turned(cols, rows);
    grid<T>             product(rows, 13);
    buffer<T>           x(cols, T {});
    buffer<T>           y(rows, T {});
    for (std::size_t j {0}; j < cols; ++j) {
      x[j] = entry<T>(state);
    }
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        turned(j, i) = a(i, j);
        y[i]        += a(i, j) * x[j];
        for (std::size_t k {0}; k < 13; ++k) {
          product(i, k) += a(i, j) * c(j, k);
        }
      }
    }
    ok = ok && canonical(sa.transposed()) && same(sa.transposed().dense(), turned.whole());
    const vector<T> sy {sa * vector<T>(x)};
    for (std::size_t i {0}; i < rows; ++i) {
      ok = ok && sy[i] == y[i];
    }
    ok = ok && same(sa * c, product.whole()) && same((sa * sc).dense(), product.whole()) && canonical(sa * sc);
    // Aᵀ X by A's elements, against the transpose's product
    std::vector<T>  left(cols * 13);
    const matrix<T> beside {sparse_dense<T>(rows, 13, 60, state)};
    numerical::detail::csr_transposed_times<T>({rows, cols, sa.offsets().data(), sa.columns().data(), sa.values().data()}, std::to_address(beside.begin()), 13, left.data());
    const matrix<T> right  {sa.transposed() * beside};
    ok = ok && std::equal(left.begin(), left.end(), right.begin());
    for (const sparse_operation operation : {sparse_operation::plus, sparse_operation::minus, sparse_operation::times, sparse_operation::maximum,
                                             sparse_operation::minimum, sparse_operation::unequal, sparse_operation::less, sparse_operation::greater}) {
      grid<T> want(rows, cols);
      for (std::size_t i {0}; i < rows; ++i) {
        for (std::size_t j {0}; j < cols; ++j) {
          want(i, j) = dense_operation(operation, a(i, j), b(i, j));
        }
      }
      const csr_matrix<T> got {sa.combined(operation, sb)};
      ok = ok && canonical(got) && same(got.dense(), want.whole());
    }
    return ok && same((sa + sb).dense(), sa.combined(sparse_operation::plus, sb).dense()) && (sb - csr_matrix<T>::from_dense(b)).stored() == 0;
  }

  template <typename T>
  bool agrees()
  {
    bool ok {true};
    for (const std::uint32_t percent : {0U, 5U, 40U, 100U}) {
      ok = ok && agrees_with_dense<T>(1, 1, percent) && agrees_with_dense<T>(7, 19, percent) && agrees_with_dense<T>(24, 6, percent)
           && agrees_with_dense<T>(600, 40, percent) && agrees_with_dense<T>(0, 5, percent) && agrees_with_dense<T>(5, 0, percent);
    }
    return ok;
  }

  template <typename T>
  bool built_from_any_order()
  {
    // Rows out of order, a position three times, one whose sum is zero, a zero given.
    const csr_matrix<T>             a       {csr_matrix<T>::from_triplets(3, 4, {2, 0, 0, 2, 0, 1, 1, 2}, {3, 2, 0, 1, 2, 1, 1, 3}, {T(1), T(2), T(3), T(0), T(4), T(5), T(-5), T(6)})};
    const std::vector<std::int64_t> offsets {0, 2, 3, 5};
    const std::vector<std::int64_t> columns {0, 2, 1, 1, 3};
    bool                            ok      {std::equal(offsets.begin(), offsets.end(), a.offsets().begin(), a.offsets().end())
                                             && std::equal(columns.begin(), columns.end(), a.columns().begin(), a.columns().end())};
    ok = ok && a.at(0, 2) == T(6) && a.at(2, 3) == T(7) && a.at(2, 1) == T {} && a.at(0, 1) == T {} && a.at(0, 3) == T {};
    const csr_matrix<T> b    {csr_matrix<T>::from_arrays(4, {0, 3, 3, 5}, {2, 0, 2, 3, 1}, {T(1), T(2), T(3), T(4), T(5)})};
    ok = ok && b.rows() == 3 && b.cols() == 4 && b.stored() == 4 && b.at(0, 2) == T(4) && b.at(0, 0) == T(2) && b.at(2, 1) == T(5) && b.at(2, 3) == T(4);
    const csr_matrix<T> rows {b.selected({2, 0, 2})};
    return ok && rows.rows() == 3 && rows.stored() == 6 && rows.at(0, 3) == T(4) && rows.at(1, 0) == T(2) && rows.at(2, 1) == T(5)
           && b.selected({}).rows() == 0;
  }

  template <typename T>
  bool refuses()
  {
    using M = csr_matrix<T>;
    const M a {M::from_triplets(2, 3, {0}, {1}, {T(1)})};
    EXPECT_THROWS((void)M::from_triplets(2, 3, {0}, {1, 2}, {T(1), T(2)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_triplets(2, 3, {0, 1}, {1}, {T(1), T(2)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_triplets(2, 3, {2}, {1}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_triplets(2, 3, {0}, {-1}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {}, {}, {}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {0, 1}, {0, 1}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {1, 1}, {0}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {0, 2}, {0}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {0, 2, 1}, {0}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)M::from_arrays(3, {0, 1}, {3}, {T(1)}), numerical::dimension_error);
    EXPECT_THROWS((void)a.selected({2}), numerical::dimension_error);
    EXPECT_THROWS((void)a.at(0, 3), numerical::dimension_error);
    EXPECT_THROWS((void)a.at(2, 0), numerical::dimension_error);
    EXPECT_THROWS((void)(a * a), numerical::dimension_error);
    EXPECT_THROWS((void)(a * vector<T> {T(1), T(2)}), numerical::dimension_error);
    EXPECT_THROWS((void)(a * grid<T>(2, 2).whole()), numerical::dimension_error);
    EXPECT_THROWS((void)(a + a.transposed()), numerical::dimension_error);
    EXPECT_THROWS((void)(a + M::from_triplets(2, 4, {}, {}, {})), numerical::dimension_error);
    const std::vector<std::int64_t> one {0};
    const std::vector<std::int64_t> two {0, 0};
    EXPECT_THROWS((void)numerical::detail::csr_sampled<T>({2, 3, a.offsets().data(), a.columns().data(), a.values().data()}, one, two),
                  numerical::dimension_error);
    return true;
  }
} // namespace

TEST(sparse_operations_agree_with_the_dense_ones)
{
  EXPECT(agrees<double>());
  EXPECT(agrees<float>());
  EXPECT(agrees<std::complex<double>>());
  EXPECT(agrees<std::complex<float>>());
  EXPECT(agrees<std::int64_t>());
}

TEST(sparse_matrices_are_canonical_whatever_the_order_given)
{
  EXPECT(built_from_any_order<double>());
  EXPECT(built_from_any_order<float>());
  EXPECT(built_from_any_order<std::complex<double>>());
  EXPECT(built_from_any_order<std::complex<float>>());
  EXPECT(built_from_any_order<std::int64_t>());
}

TEST(sparse_matrices_refuse_what_does_not_fit)
{
  EXPECT(refuses<double>());
  EXPECT(refuses<float>());
  EXPECT(refuses<std::complex<double>>());
  EXPECT(refuses<std::complex<float>>());
  EXPECT(refuses<std::int64_t>());
  const std::vector<std::int64_t> none;
  const std::vector<double>       no_values;
  EXPECT_THROWS(static_cast<void>(numerical::detail::csr_from_triplets<double>(std::numeric_limits<std::size_t>::max(), 1, none, none, no_values)), numerical::dimension_error);
}

TEST(sparse_extremes_keep_a_nan_and_integers_wrap)
{
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  const auto   a   {csr_matrix<double>::from_triplets(1, 3, {0, 0}, {0, 1}, {nan, 1.0})};
  const auto   b   {csr_matrix<double>::from_triplets(1, 3, {0, 0}, {0, 1}, {2.0, nan})};
  for (const sparse_operation operation : {sparse_operation::maximum, sparse_operation::minimum}) {
    const auto c {a.combined(operation, b)};
    EXPECT_EQ(c.stored(), 2U);
    EXPECT(std::isnan(c.at(0, 0)) && std::isnan(c.at(0, 1)));
  }
  // The elements of one position are summed in the order they came, a long row's too: (((1e16 + 1) - 1e16) + 1) + ...
  std::vector<std::int64_t> columns(60, 1);
  std::vector<double>       values;
  double                    sum {0.0};
  for (std::size_t k {0}; k < 60; ++k) {
    columns[k] = static_cast<std::int64_t>(k % 3U);
    values.push_back(1.0 + static_cast<double>(k));
    if (k % 9U == 0U || k % 9U == 6U) {
      values.back() = k % 9U == 0U ? 1e16 : -1e16;
    }
    sum += k % 3U == 0U ? values.back() : 0.0;
  }
  EXPECT_EQ(csr_matrix<double>::from_triplets(1, 3, std::vector<std::int64_t>(60, 0), columns, values).at(0, 0), sum);
  constexpr std::int64_t most {std::numeric_limits<std::int64_t>::max()};
  const auto             big  {csr_matrix<std::int64_t>::from_triplets(1, 1, {0, 0}, {0, 0}, {most, 1})};
  EXPECT_EQ(big.at(0, 0), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ((big - csr_matrix<std::int64_t>::from_triplets(1, 1, {0}, {0}, {1})).at(0, 0), most);
  EXPECT_EQ((big * big).stored(), 0U); // 2^126 wrapped
}

// Each row's extremes against the whole row's, by every rule: the zeros between the elements, the first column of ties, a NaN.
TEST(sparse_rows_answer_their_extremes)
{
  const double              nan        {std::numeric_limits<double>::quiet_NaN()};
  std::uint32_t             state      {11};
  const std::vector<double> drawn_from {-2.0, -1.0, 0.0, 1.0, 2.0, nan};
  for (const bool largest : {true, false}) {
    for (const bool stored_only : {true, false}) {
      for (const bool skip_nan : {true, false}) {
        bool ok {true};
        for (std::size_t cols {0}; cols < 6; ++cols) {
          std::vector<std::int64_t> offsets {0};
          std::vector<std::int64_t> columns;
          std::vector<double>       values;
          std::vector<double>       want;
          std::vector<std::int64_t> where;
          for (std::size_t i {0}; i < 300; ++i) {
            bool         found {false};
            double       best  {0.0};
            std::int64_t place {0};
            for (std::size_t j {0}; j < cols; ++j) {
              const bool   stored {drawn(state) % 2U == 0U};
              const double value  {stored ? drawn_from[drawn(state) % drawn_from.size()] : 0.0};
              if (stored) {
                columns.push_back(static_cast<std::int64_t>(j));
                values.push_back(value);
              }
              if (stored || !stored_only) {
                bool better {largest ? value > best : value < best};
                if (std::isnan(value) || std::isnan(best)) {
                  better = skip_nan ? !std::isnan(value) : !std::isnan(best);
                }
                if (!found || better) {
                  best  = value;
                  place = static_cast<std::int64_t>(j);
                }
                found = true;
              }
            }
            offsets.push_back(static_cast<std::int64_t>(values.size()));
            want.push_back(best);
            where.push_back(place);
          }
          const auto got {numerical::detail::csr_extremes<double>({.rows = 300, .cols = cols, .offsets = offsets.data(), .columns = columns.data(), .values = values.data()}, largest, stored_only, skip_nan)};
          for (std::size_t i {0}; i < 300; ++i) {
            ok = ok && (got.values[i] == want[i] || (std::isnan(got.values[i]) && std::isnan(want[i]))) && got.columns[i] == where[i];
          }
        }
        EXPECT(ok);
      }
    }
  }
}

// The bits of a product do not depend on the threads that take its rows.
TEST(sparse_products_take_the_same_bits_on_any_threads)
{
  std::uint32_t             state {7};
  std::vector<std::int64_t> row;
  std::vector<std::int64_t> column;
  std::vector<double>       values;
  constexpr std::size_t     n {6000};
  for (std::size_t k {0}; k < 12 * n; ++k) {
    row.push_back(static_cast<std::int64_t>(((drawn(state) << 8U) ^ drawn(state)) % n));
    column.push_back(static_cast<std::int64_t>(((drawn(state) << 8U) ^ drawn(state)) % n));
    values.push_back((static_cast<double>(drawn(state)) / 7.0) - 4000.0);
  }
  const auto     a {csr_matrix<double>::from_triplets(n, n, row, column, values)};
  buffer<double> x(n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    x[i] = static_cast<double>(drawn(state)) / 3.0;
  }
  const std::size_t threads {numerical::max_threads()};
  numerical::set_max_threads(1);
  const vector<double>     y {a * vector<double>(x)};
  const csr_matrix<double> c {a * a};
  numerical::set_max_threads(threads);
  const vector<double>     z {a * vector<double>(x)};
  const csr_matrix<double> d {a * a};
  EXPECT(y == z);
  EXPECT(c.values() == d.values() && c.columns() == d.columns() && c.offsets() == d.offsets());
}
