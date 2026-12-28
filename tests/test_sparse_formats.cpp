// numerical::detail's matrices by diagonals and by blocks: read back in full, multiplied by vectors, matrices and one another against the
// dense ones, in every element type, exactly; the diagonals out of the matrix, the zeros kept or not, the threads.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::buffer;
  using numerical::detail::block_shape;
  using numerical::detail::bsr_view;
  using numerical::detail::csr_arrays;
  using numerical::detail::csr_view;
  using numerical::detail::dia_arrays;
  using numerical::detail::dia_view;

  //! \brief The next number of a small linear congruential generator, the same on every platform.
  std::uint32_t drawn(std::uint32_t& state)
  {
    state = (state * 1103515245U) + 12345U;
    return state >> 16U;
  }

  //! \brief A small whole number, zero more often than not: every sum and product of a few is exact.
  template <typename T>
  T entry(std::uint32_t& state)
  {
    const auto part {drawn(state) % 5U < 3U ? 0 : static_cast<int>(drawn(state) % 9U) - 4};
    if constexpr (numerical::detail::split_complex<T>) {
      using R = T::value_type;
      return {static_cast<R>(part), static_cast<R>(static_cast<int>(drawn(state) % 5U) * (part == 0 ? 0 : 1))};
    }
    else {
      return static_cast<T>(part);
    }
  }

  template <typename T>
  buffer<T> elements(std::size_t   count,
                     std::uint32_t seed)
  {
    buffer<T> out(count);
    std::generate(out.begin(), out.end(), [&] { return entry<T>(seed); });
    return out;
  }

  template <typename T>
  csr_arrays<T> by_rows(const buffer<T>& dense,
                        std::size_t      cols)
  {
    csr_arrays<T> out {buffer<std::int64_t>(1, 0), {}, {}};
    for (std::size_t k {0}; k < dense.size(); ++k) {
      if (dense[k] != T {}) {
        out.columns.push_back(static_cast<std::int64_t>(k % cols));
        out.values.push_back(dense[k]);
      }
      if ((k + 1) % cols == 0) {
        out.offsets.push_back(static_cast<std::int64_t>(out.values.size()));
      }
    }
    return out;
  }

  template <typename T>
  csr_view<T> view_of(const csr_arrays<T>& a,
                      std::size_t          cols)
  {
    return {a.offsets.size() - 1, cols, a.offsets.data(), a.columns.data(), a.values.data()};
  }

  template <typename T>
  dia_view<T> view_of(const dia_arrays<T>& a,
                      std::size_t          height,
                      std::size_t          breadth)
  {
    return {height, breadth, a.offsets, a.offsets.empty() ? 0 : a.values.size() / a.offsets.size(), a.values.data()};
  }

  template <typename T>
  bsr_view<T> view_of(const csr_arrays<T>& a,
                      const block_shape&   shape)
  {
    return {a.offsets.size() - 1, shape, a.offsets.data(), a.columns.data(), a.values.data()};
  }

  template <typename T>
  buffer<T> times(const buffer<T>& a,
                  const buffer<T>& b,
                  std::size_t      inner,
                  std::size_t      width)
  {
    const std::size_t rows                {a.size() / inner};
    buffer<T>         out(rows * width, T {});
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t k {0}; k < inner; ++k) {
        for (std::size_t j {0}; j < width; ++j) {
          out[(i * width) + j] += a[(i * inner) + k] * b[(k * width) + j];
        }
      }
    }
    return out;
  }

  template <typename T>
  bool by_diagonals(std::size_t rows,
                    std::size_t cols)
  {
    const buffer<T>     dense {elements<T>(rows * cols, static_cast<std::uint32_t>(rows + (31 * cols)))};
    const csr_arrays<T> a     {by_rows(dense, cols)};
    const dia_arrays<T> d     {numerical::detail::dia_from_csr(view_of(a, cols))};
    const csr_arrays<T> back  {numerical::detail::csr_from_dia(view_of(d, rows, cols))};
    bool                ok    {std::ranges::is_sorted(d.offsets) && back.offsets == a.offsets && back.columns == a.columns && back.values == a.values};
    for (const std::size_t width : {std::size_t {1}, std::size_t {3}}) {
      const buffer<T> x {elements<T>(cols * width, 77)};
      buffer<T>       y(rows * width);
      numerical::detail::dia_times(view_of(d, rows, cols), x.data(), width, y.data());
      ok = ok && y == times(dense, x, cols, width);
    }
    const std::size_t   across  {rows + 2};
    const buffer<T>     right   {elements<T>(cols * across, 5)};
    const csr_arrays<T> b       {by_rows(right, across)};
    const dia_arrays<T> e       {numerical::detail::dia_from_csr(view_of(b, across))};
    const dia_arrays<T> p       {numerical::detail::dia_product(view_of(d, rows, cols), view_of(e, cols, across))};
    return ok && std::ranges::is_sorted(p.offsets) &&
           numerical::detail::csr_dense(view_of(numerical::detail::csr_from_dia(view_of(p, rows, across)), across)) == times(dense, right, cols, across);
  }

  template <typename T>
  bool by_blocks(std::size_t        rows,
                 std::size_t        cols,
                 const block_shape& shape)
  {
    const buffer<T>     dense {elements<T>(rows * cols, static_cast<std::uint32_t>(rows + (17 * cols)))};
    const csr_arrays<T> a     {by_rows(dense, cols)};
    const csr_arrays<T> b     {numerical::detail::bsr_from_csr(view_of(a, cols), shape)};
    const csr_arrays<T> back  {numerical::detail::csr_from_bsr(view_of(b, shape))};
    bool                ok    {b.offsets.size() == (rows / shape.rows) + 1 && b.columns.size() == numerical::detail::csr_blocks(view_of(a, cols), shape)};
    ok = ok && b.values.size() == b.columns.size() * shape.rows * shape.cols && back.values.size() == b.values.size();
    ok = ok && numerical::detail::csr_dense(view_of(back, cols)) == dense;
    for (std::size_t i {0}; i + 1 < back.offsets.size(); ++i) {
      ok = ok && std::is_sorted(back.columns.begin() + back.offsets[i], back.columns.begin() + back.offsets[i + 1]);
    }
    for (const std::size_t width : {std::size_t {1}, std::size_t {3}}) {
      const buffer<T> x {elements<T>(cols * width, 78)};
      buffer<T>       y(rows * width);
      numerical::detail::bsr_times(view_of(b, shape), x.data(), width, y.data());
      ok = ok && y == times(dense, x, cols, width);
    }
    return ok;
  }

  template <typename T>
  bool in_each_type()
  {
    return by_diagonals<T>(1, 1) && by_diagonals<T>(7, 12) && by_diagonals<T>(12, 7) && by_diagonals<T>(40, 40) && by_blocks<T>(6, 8, {2, 2}) &&
           by_blocks<T>(12, 6, {3, 1}) && by_blocks<T>(8, 30, {4, 5}) && by_blocks<T>(5, 5, {5, 5}) && by_blocks<T>(40, 40, {1, 1});
  }
} // namespace

TEST(sparse_formats_match_the_dense_ones)
{
  EXPECT(in_each_type<double>());
  EXPECT(in_each_type<float>());
  EXPECT(in_each_type<std::int64_t>());
  EXPECT(in_each_type<std::complex<double>>());
  EXPECT(in_each_type<std::complex<float>>());
}

// The diagonals in any order, wider or narrower than the matrix, or out of it; a zero stored is not carried to the rows.
TEST(sparse_diagonals_are_read_inside_the_matrix_only)
{
  const std::vector<std::int64_t> offsets {1, -2, 9, 0, -9};
  const buffer<double>            values  {90, 1, 0, 3, 90, 4, 90, 90, 90, 90, 90, 90, 90, 90, 90, 5, 6, 7, 90, 90, 90, 90, 90, 90, 90};
  const dia_view<double>          wide    {.rows = 3, .cols = 3, .offsets = offsets, .width = 5, .values = values.data()};
  EXPECT(numerical::detail::csr_dense(view_of(numerical::detail::csr_from_dia(wide), 3)) == (buffer<double> {5, 1, 0, 0, 6, 0, 4, 0, 7}));
  EXPECT(numerical::detail::csr_from_dia(wide).values.size() == 5);
  const buffer<double> x {1, 2, 3};
  buffer<double>       y(3);
  numerical::detail::dia_times(wide, x.data(), 1, y.data());
  EXPECT(y == (buffer<double> {7, 12, 25}));
  const buffer<double>   first  {8, 8, 8, 8, 8};
  const dia_view<double> narrow {.rows = 3, .cols = 3, .offsets = offsets, .width = 1, .values = first.data()}; // one column of each
  EXPECT(numerical::detail::csr_dense(view_of(numerical::detail::csr_from_dia(narrow), 3)) == (buffer<double> {8, 0, 0, 0, 0, 0, 8, 0, 0}));
  numerical::detail::dia_times(narrow, x.data(), 1, y.data());                                                  // a diagonal of the matrix, no column of it stored
  EXPECT(y == (buffer<double> {8, 0, 8}));
  const dia_arrays<double> none {numerical::detail::dia_product(dia_view<double> {.rows = 3, .cols = 3, .offsets = std::span {offsets}.subspan(2, 1), .width = 5, .values = values.data()}, wide)};
  EXPECT(none.offsets.empty() && none.values.empty());
}

// Offsets at both ends of the range, and at the matrix's: no sum of them passes it, and none outside the matrix is read.
TEST(sparse_diagonals_past_the_matrix_hold_nothing)
{
  constexpr std::int64_t          least   {std::numeric_limits<std::int64_t>::min()};
  constexpr std::int64_t          most    {std::numeric_limits<std::int64_t>::max()};
  const std::vector<std::int64_t> offsets {least, least + 1, -3, 3, most - 1, most, 0};
  const buffer<double>            values  {9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 1, 2, 3};
  const dia_view<double>          a       {.rows = 3, .cols = 3, .offsets = offsets, .width = 3, .values = values.data()};
  const buffer<double>            only    {1, 0, 0, 0, 2, 0, 0, 0, 3};
  EXPECT(numerical::detail::csr_dense(view_of(numerical::detail::csr_from_dia(a), 3)) == only);
  const buffer<double> x                  {1, 1, 1};
  buffer<double>       y(3);
  numerical::detail::dia_times(a, x.data(), 1, y.data());
  EXPECT(y == (buffer<double> {1, 2, 3}));
  const dia_arrays<double> square {numerical::detail::dia_product(a, a)};
  EXPECT(square.offsets == (buffer<std::int64_t> {0}) && square.values == (buffer<double> {1, 4, 9}));
  const dia_view<double> tall     {.rows = static_cast<std::size_t>(most), .cols = 2, .offsets = std::span {offsets}.subspan(6), .width = 3, .values = values.data() + 18};
  EXPECT(tall.last(0) == 2 && !tall.outside(0)); // no sum of the rows and an offset either
}

// The rows are shared among the threads by blocks of them: the same bits on any number.
TEST(sparse_formats_have_the_same_bits_on_any_threads)
{
  const std::size_t               n       {30000};
  const std::vector<std::int64_t> offsets {0, 1, -1, 170, -170};
  buffer<double>                  values(offsets.size() * n);
  for (std::size_t k {0}; k < values.size(); ++k) {
    values[k] = 1.0 / static_cast<double>(k + 1);
  }
  buffer<double> x(2 * n);
  for (std::size_t k {0}; k < x.size(); ++k) {
    x[k] = 1.0 / static_cast<double>((3 * k) + 1);
  }
  const dia_view<double>            a       {.rows = n, .cols = n, .offsets = offsets, .width = n, .values = values.data()};
  const csr_arrays<double>          rows    {numerical::detail::csr_from_dia(a)};
  const block_shape                 shape   {.rows = 3, .cols = 2};
  const csr_arrays<double>          b       {numerical::detail::bsr_from_csr(view_of(rows, n), shape)};
  const std::size_t                 threads {numerical::max_threads()};
  std::vector<buffer<double>>       found;
  for (const std::size_t count : {std::size_t {1}, std::size_t {4}}) {
    numerical::set_max_threads(count);
    for (const std::size_t width : {std::size_t {1}, std::size_t {2}}) {
      buffer<double> y(n * width);
      numerical::detail::dia_times(a, x.data(), width, y.data());
      found.push_back(y);
      numerical::detail::bsr_times(view_of(b, shape), x.data(), width, y.data());
      found.push_back(y);
    }
  }
  numerical::set_max_threads(threads);
  for (std::size_t k {0}; k < 4; ++k) {
    EXPECT(found[k] == found[k + 4]);
  }
  buffer<double> y(n);
  numerical::detail::csr_times(view_of(rows, n), x.data(), 1, y.data()); // a row's sum in the order of its elements, as by rows
  EXPECT(found[1] == y);
}
