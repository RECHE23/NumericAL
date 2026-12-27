// LU factorisation and what it powers: reusing one factorisation for several
// right-hand sides, the determinant (incl. a singular matrix), the inverse
// (checked by A·A⁻¹ ≈ I), and the rejections (singular, non-square).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::approx_equal;
  using numerical::cholesky;
  using numerical::cholesky_decomposition;
  using numerical::determinant;
  using numerical::inverse;
  using numerical::lu_decomposition;
  using numerical::matrix;
  using numerical::qr;
  using numerical::solve;
  using numerical::svd_decomposition;
  using numerical::symmetric_eigen;
  using numerical::transpose;
  using numerical::vector;

  //! \brief Builds an `n × n` diagonal matrix from \p entries.
  matrix<double> diagonal_matrix(const vector<double>& entries)
  {
    const std::size_t   n {entries.size()};
    std::vector<double> data(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      data[(i * n) + i] = entries[i];
    }
    return matrix<double> {n, n, data};
  }

  // Reconstruct a symmetric matrix from its eigendecomposition: V Λ Vᵀ.
  matrix<double> reconstruct(const symmetric_eigen& e)
  {
    return e.vectors() * diagonal_matrix(e.values()) * transpose(e.vectors());
  }

  // Reconstruct a matrix from its SVD: U Σ Vᴴ.
  template <typename T>
  matrix<T> reconstruct(const svd_decomposition<T>& s)
  {
    const std::size_t k              {s.singular_values().size()};
    std::vector<T>    sigma(k * k, T {});
    for (std::size_t i {0}; i < k; ++i) {
      sigma[(i * k) + i] = T {s.singular_values()[i]};
    }
    return s.u() * matrix<T> {k, k, sigma} *s.vh();
  }

  //! \brief The largest entry of |Mᴴ M − I|: how far \p m's columns are from orthonormal.
  template <typename T>
  double orthonormality_error(const matrix<T>& m)
  {
    double worst {0.0};
    for (std::size_t i {0}; i < m.cols(); ++i) {
      for (std::size_t j {0}; j < m.cols(); ++j) {
        std::complex<double> dot {};
        for (std::size_t r {0}; r < m.rows(); ++r) {
          dot += std::conj(std::complex<double> {m(r, i)}) * std::complex<double> {m(r, j)};
        }
        worst = std::max(worst, std::abs(dot - std::complex<double> {i == j ? 1.0 : 0.0}));
      }
    }
    return worst;
  }

  //! \brief The `n × n` Hilbert matrix, whose condition number grows like e^{3.5 n}.
  matrix<double> hilbert(std::size_t n)
  {
    std::vector<double> entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        entries[(i * n) + j] = 1.0 / static_cast<double>(i + j + 1);
      }
    }
    return matrix<double> {n, n, entries};
  }
} // namespace

// The reduction's spelled-out complex corrections are subtract_products' to the bit on finite parts: the same
// The pivoted LU of an m × n matrix (lu_factors): rows[i] of A is row i of L U within rounding, L unit lower trapezoidal
// and U upper, for square, wide (the square part, U's other columns by L⁻¹), tall within four times as many rows as
// columns (beside zero columns) and taller (by columns), real and complex; a zero pivot by columns left in L; the
// pivots of the blocked and the column factorisations the same; empty matrices.
TEST(lu_factors_any_shape)
{
  const auto check = [](const auto& a, double tolerance) {
                       using T = std::decay_t<decltype(a(0, 0))>;
                       const auto        f       {numerical::lu_factors(a)};
                       const std::size_t m       {a.rows()};
                       const std::size_t n       {a.cols()};
                       const std::size_t k       {std::min(m, n)};
                       bool              fine    {f.l.rows() == m && f.l.cols() == k && f.u.rows() == k && f.u.cols() == n};
                       const matrix<T>   product {f.l * f.u};
                       for (std::size_t i {0}; i < m && fine; ++i) {
                         for (std::size_t j {0}; j < n; ++j) {
                           fine = fine && std::abs(product(i, j) - a(f.rows[i], j)) <= tolerance;
                         }
                         for (std::size_t j {i}; j < k; ++j) {
                           fine = fine && f.l(i, j) == (i == j ? T {1} : T {});
                         }
                       }
                       for (std::size_t i {0}; i < k && fine; ++i) {
                         for (std::size_t j {0}; j < i; ++j) {
                           fine = fine && f.u(i, j) == T {};
                         }
                       }
                       return fine;
                     };
  // tall ones past lu_tall_ratio by tall_lu_columns, 400 × 40 and 2000 × 70 through its recursion's splits, 81 × 40's
  // right half (20 columns, 61 rows) too short for its products, unblocked
  for (const auto& [m, n] : {std::pair<std::size_t, std::size_t> {4, 4}, {3, 7}, {7, 3}, {30, 5}, {5, 30}, {1, 1}, {400, 40}, {2000, 70}, {81, 40}}) {
    std::vector<double>               real(m * n);
    std::vector<std::complex<double>> complex(m * n);
    for (std::size_t e {0}; e < m * n; ++e) {
      const double x {static_cast<double>(e)};
      real[e]    = std::sin(1.0 + (0.7 * x) + (0.013 * x * x));
      complex[e] = {real[e], std::cos(0.3 * x)};
    }
    EXPECT(check(matrix<double> {m, n, real}, 1e-13));
    EXPECT(check(matrix<std::complex<double>> {m, n, complex}, 1e-13));
  }
  // a zero column by columns (nine rows, two columns): its pivot 0, its multipliers left 0
  const matrix<double> tall                                          {{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}, {5.0, 0.0}, {6.0, 0.0}, {7.0, 0.0}, {8.0, 0.0}, {9.0, 0.0}};
  const auto           zero                                          {numerical::lu_factors(tall)};
  EXPECT(check(tall, 1e-15) && zero.u(1, 1) == 0.0 && zero.l(8, 1) == 0.0);
  const matrix<std::complex<double>> complex_tall                    {numerical::detail::as_complex(tall)};
  const auto                         complex_zero                    {numerical::lu_factors(complex_tall)};
  EXPECT(check(complex_tall, 1e-15) && complex_zero.u(1, 1) == 0.0);
  std::vector<std::complex<double>> ordered(18, std::complex<double> {}); // pivots in place: no row exchanged
  for (std::size_t i {0}; i < 9; ++i) {
    ordered[i * 2]       = {9.0 - static_cast<double>(i), 0.0};
    ordered[(i * 2) + 1] = {i == 1 ? 5.0 : 0.0, 0.0};
  }
  EXPECT(check(matrix<std::complex<double>> {9, 2, ordered}, 1e-14));
  EXPECT(numerical::lu_factors(matrix<std::complex<double>> {0, 2, std::vector<std::complex<double>> {}}).l.rows() == 0);
  // a tall matrix both ways: by columns, and its top rows beside zero columns (within twice): one choice of pivots
  const matrix<double> wide_enough {{1.0, 2.0}, {3.0, 1.0}, {-4.0, 0.5}, {2.0, 2.0}, {0.5, -1.0}, {1.0, 1.0}, {9.0, 0.0}, {0.0, 3.0}, {1.0, -7.0}};
  const auto           by_columns  {numerical::lu_factors(wide_enough)};
  std::vector<double>  top(wide_enough.begin(), wide_enough.begin() + 8);
  const auto           blocked     {numerical::lu_factors(matrix<double> {4, 2, top})};
  EXPECT(by_columns.rows[0] == 6 && blocked.rows[0] == 2);
  EXPECT(numerical::lu_factors(matrix<double> {0, 3, std::vector<double> {}}).u.cols() == 3);
  EXPECT(numerical::lu_factors(matrix<double> {3, 0, std::vector<double> {}}).l.rows() == 3);
  EXPECT_THROWS(static_cast<void>(numerical::lu_factors(matrix<double> {{std::nan("")}})), numerical::non_finite_error);
}

// statements, without the operator's rescue of a NaN product, which finite parts never take.
TEST(the_reduction_s_corrections_are_subtract_products)
{
  using c = std::complex<double>;
  std::uniform_real_distribution<double> part {-1.0, 1.0};
  // on every path this processor runs: the fused kernels where they are, the spelled-out statements on the portable one
  for (const numerical::gemm_path path : {numerical::gemm_path::portable, numerical::gemm_path::neon, numerical::gemm_path::avx2,
                                          numerical::gemm_path::avx512, numerical::gemm_path::amx}) {
    if (numerical::limit_gemm_path(path) != path) {
      continue; // a path this processor does not run
    }
    for (const auto& [terms, count] : {std::array<std::size_t, 2> {1, 1}, {4, 7}, {6, 33}, {62, 40}}) {
      std::mt19937      draw {static_cast<std::mt19937::result_type>((terms * 131) + count)};
      const std::size_t ldx  {count + 3};
      std::vector<c>    f(terms);
      std::vector<c>    x(terms * ldx);
      std::vector<c>    y(count);
      for (c& value : f) {
        value = {part(draw), part(draw)};
      }
      for (c& value : x) {
        value = {part(draw), part(draw)};
      }
      for (c& value : y) {
        value = {part(draw), part(draw)};
      }
      std::vector<c> want {y};
      numerical::detail::subtract_products(want.data(), f.data(), x.data(), ldx, terms, count);
      numerical::detail::subtract_corrections(y.data(), f.data(), x.data(), ldx, terms, count);
      EXPECT(y == want);
      std::vector<double> ry(count, 0.5);
      std::vector<double> rwant {ry};
      std::vector<double> rf(terms, -0.25);
      std::vector<double> rx(terms * ldx, 0.75);
      numerical::detail::subtract_products(rwant.data(), rf.data(), rx.data(), ldx, terms, count);
      numerical::detail::subtract_corrections(ry.data(), rf.data(), rx.data(), ldx, terms, count);
      EXPECT(ry == rwant);
    }
  }
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

TEST(lu_factorisation_is_reused_for_solve_and_determinant)
{
  const matrix<double>           a  {{2.0, 1.0}, {1.0, 3.0}}; // no row swap needed (det = 5)
  const lu_decomposition<double> lu {a};
  const vector<double>           x1 {lu.solve(vector<double> {3.0, 5.0})};
  const vector<double>           x2 {lu.solve(vector<double> {1.0, 1.0})};
  EXPECT(approx_equal(x1, vector<double> {0.8, 1.4}));
  EXPECT(approx_equal(x2, vector<double> {0.4, 0.2}));
  EXPECT(std::abs(lu.determinant() - 5.0) < 1e-9);
}

TEST(determinant_matches_the_closed_form)
{
  const matrix<double> a        {{1.0, 2.0}, {3.0, 4.0}}; // a row swap ⇒ sign flips; det = -2
  EXPECT(std::abs(determinant(a) - (-2.0)) < 1e-9);
  const matrix<double> singular {{1.0, 2.0}, {2.0, 4.0}};
  EXPECT(std::abs(determinant(singular)) < 1e-12);        // a zero pivot ⇒ determinant 0
}

// A singular matrix whose other pivots overflow together: 0, as its documentation says, where their product times the
// zero pivot was ∞·0, a NaN; a finite product kept as it was (its zero's sign the pivots').
TEST(a_singular_determinant_is_zero_where_the_other_pivots_overflow)
{
  const matrix<double> a   {{1e200, 0.0, 0.0}, {0.0, 1e200, 0.0}, {0.0, 0.0, 0.0}};
  const double         det {lu_decomposition<double> {a}.determinant()};
  EXPECT(det == 0.0 && !std::signbit(det));
  const matrix<double> b   {{1e200, 0.0, 0.0}, {0.0, -1e200, 0.0}, {0.0, 0.0, 0.0}};
  EXPECT(std::signbit(lu_decomposition<double> {b}.determinant()));
  using C = std::complex<double>;
  const matrix<C> c           {{C {1e200, 0.0}, C {}, C {}}, {C {}, C {0.0, 1e200}, C {}}, {C {}, C {}, C {}}};
  const C         complex_det {lu_decomposition<C> {c}.determinant()};
  EXPECT(complex_det.real() == 0.0 && complex_det.imag() == 0.0);
}

// Pivots past the doubles together whose product is not: their product brought near 1 by powers of 2 as it goes,
// exactly, the power applied once at the end (det of diag(2⁹⁰⁰, 2⁹⁰⁰, 2⁻¹⁰⁰⁰) was ∞; NumPy's, by slogdet, 2⁸⁰⁰ to a
// few ulps). Complex, float and Cholesky alike; a product that stays among the doubles keeps its bits.
TEST(a_determinant_whose_partial_products_pass_the_doubles_is_exact)
{
  const double         big  {std::ldexp(1.0, 900)};
  const matrix<double> a    {{big, 0.0, 0.0}, {0.0, big, 0.0}, {0.0, 0.0, std::ldexp(1.0, -1000)}};
  EXPECT(lu_decomposition<double> {a}.determinant() == std::ldexp(1.0, 800));
  const matrix<double> tiny {{std::ldexp(1.0, -900), 0.0, 0.0}, {0.0, std::ldexp(-1.0, -900), 0.0}, {0.0, 0.0, std::ldexp(1.0, 1000)}};
  EXPECT(lu_decomposition<double> {tiny}.determinant() == std::ldexp(-1.0, -800));
  using C = std::complex<double>;
  const matrix<C> c          {{C {0.0, big}, C {}}, {C {}, C {std::ldexp(1.0, -1000), 0.0}}};
  const C         value      {lu_decomposition<C> {c}.determinant()};
  EXPECT(value.real() == 0.0 && value.imag() == std::ldexp(1.0, -100));
  const matrix<float> f      {{std::ldexp(1.0F, 100), 0.0F}, {0.0F, std::ldexp(1.0F, -110)}};
  EXPECT(lu_decomposition<float> {f}.determinant() == std::ldexp(1.0F, -10));
  const matrix<double> spd   {{std::ldexp(1.0, 1000), 0.0, 0.0}, {0.0, std::ldexp(1.0, 1000), 0.0}, {0.0, 0.0, std::ldexp(1.0, -1022)}};
  EXPECT(cholesky_decomposition<double> {spd}.determinant() == std::ldexp(1.0, 978));
  // a subnormal pivot (its product then subnormal, scaled up by 2¹⁰⁶⁰ exactly, not by a 2¹⁰⁶⁰ that overflows), parts
  // near the largest double (their larger one measured, not their sum, which overflows), a subnormal float
  const matrix<double> subnormal {{std::ldexp(1.0, -1060), 0.0}, {0.0, std::ldexp(1.0, 1000)}};
  EXPECT(lu_decomposition<double> {subnormal}.determinant() == std::ldexp(1.0, -60));
  const matrix<C> near_largest   {{C {std::ldexp(1.0, 1023), std::ldexp(1.0, 1023)}, C {}}, {C {}, C {1.0}}};
  EXPECT(lu_decomposition<C> {near_largest}.determinant() == (C {std::ldexp(1.0, 1023), std::ldexp(1.0, 1023)}));
  const matrix<float> small      {{std::ldexp(1.0F, -140), 0.0F}, {0.0F, std::ldexp(1.0F, 100)}};
  EXPECT(lu_decomposition<float> {small}.determinant() == std::ldexp(1.0F, -40));
  const matrix<double> plain     {{3.0, 1.0, 0.5}, {1.0, 2.0, 0.25}, {0.5, 0.25, 4.0}};
  const auto           lu        {lu_decomposition<double> {plain}};
  EXPECT(lu.determinant() == determinant(plain));
}

// A complex pivot under the smallest normal number: divided by, its reciprocal (2¹⁰³⁰, past the largest double) not
// taken, in the factorisation and in both solves; x = (1, 1) exactly.
TEST(a_subnormal_complex_pivot_divides_where_its_reciprocal_would_overflow)
{
  using C = std::complex<double>;
  const C                     p   {std::ldexp(1.0, -1030), 0.0};
  const matrix<C>             a   {{p, C {}}, {p, C {1.0, 0.0}}};
  const lu_decomposition<C>   lu  {a};
  const numerical::vector<C>  x   {lu.solve(numerical::vector<C> {std::vector<C> {p, p + C {1.0, 0.0}}})};
  const C                     one {1.0, 0.0};
  EXPECT(x[0] == one && x[1] == one);
  const matrix<C> many            {lu.solve(matrix<C> {{p, p}, {p + C {1.0, 0.0}, p + C {1.0, 0.0}}})};
  EXPECT(many(0, 0) == one && many(1, 1) == one);
  // A zero pivot: its column left, the determinant 0.
  const lu_decomposition<C> singular {matrix<C> {{one, one}, {one, one}}};
  EXPECT(singular.determinant() == C {});
}

namespace {
  // The row an LU of order n pivots its first column on, the column 3 in row 0, 2 + 2i in the last, and smaller
  // entries between: |Re| + |Im| (LAPACK's izamax) picks 2 + 2i (4 against 3), the modulus would pick 3 (2.83 against 3).
  template <typename R>
  std::size_t first_complex_pivot(std::size_t n)
  {
    using C = std::complex<R>;
    std::vector<C> entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        entries[(i * n) + j] = C {static_cast<R>(i == j ? 8.0 : 0.25 / static_cast<double>(1 + i + j)), static_cast<R>(0.125)};
      }
    }
    entries[0]           = C {R {3}, R {0}};
    entries[(n - 1) * n] = C {R {2}, R {2}};
    return lu_decomposition<C> {matrix<C> {n, n, entries}}.pivots()[0];
  }
} // namespace

// A complex column pivots on its entry of largest |Re| + |Im|, as LAPACK's zgetrf and cgetrf: the same rows interchanged.
TEST(a_complex_lu_pivots_on_the_largest_sum_of_the_parts_magnitudes)
{
  for (const std::size_t n : {std::size_t {3}, std::size_t {100}}) {
    EXPECT_EQ(first_complex_pivot<double>(n), n - 1);
    EXPECT_EQ(first_complex_pivot<float>(n), n - 1);
  }
}

// lu_factors pivots alike on every path: a matrix more than lu_tall_ratio times as tall as wide (tall_lu_columns), a less
// tall one (beside zero columns) and a wide one (its square part).
TEST(lu_factors_pivots_a_complex_column_as_izamax)
{
  using C = std::complex<double>;
  for (const auto& [m, n] : {std::pair<std::size_t, std::size_t> {12, 2}, {4, 2}, {3, 5}}) {
    std::vector<C> entries(m * n, C {0.25, 0.125});
    entries[0]           = C {3.0, 0.0};
    entries[(m - 1) * n] = C {2.0, 2.0};
    EXPECT_EQ(numerical::lu_factors(matrix<C> {m, n, entries}).rows[0], m - 1);
  }
}

TEST(a_zero_pivot_column_gives_no_terms_not_even_a_signed_zero)
{
  // Column 1 is zero from its diagonal down: its terms, ±0, would turn column 2's −0 into +0. The unblocked
  // factorisation leaves such a column out, so U's last pivot stays −0, and the determinant 1·0·(−0) with it.
  const matrix<double> a   {{1.0, 1.0, 0.0}, {1.0, 1.0, -0.0}, {1.0, 1.0, -0.0}};
  const double         det {lu_decomposition<double> {a}.determinant()};
  EXPECT(det == 0.0);
  EXPECT(std::signbit(det));
}

TEST(inverse_times_the_matrix_is_identity)
{
  const matrix<double> a        {{4.0, 7.0}, {2.0, 6.0}};
  const matrix<double> identity {{1.0, 0.0}, {0.0, 1.0}};
  EXPECT(approx_equal(a * inverse(a), identity));
}

TEST(inverse_of_a_large_matrix)
{
  // Large enough that inverse() solves its columns in parallel; A·A⁻¹ ≈ I checks
  // the threaded result is still correct (and deterministic).
  const std::size_t   n {40};
  std::vector<double> entries(n * n, 0.0);
  std::vector<double> unit(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    unit[(i * n) + i] = 1.0;
    for (std::size_t j {0}; j < n; ++j) {
      entries[(i * n) + j] = (i == j) ? (static_cast<double>(n) + 1.0) : 0.5; // diagonally dominant
    }
  }
  const matrix<double> a        {n, n, entries};
  const matrix<double> identity {n, n, unit};
  EXPECT(approx_equal(a * inverse(a), identity));
}

// LAPACK's dsgesv: a float32 factorisation refined in double gives the double solve's answer to rounding, residuals
// at double's level, whatever the scale (operands of 10³⁰⁰ and 10⁻³⁰⁰, past float32's range, scaled by powers of two),
// for one right-hand side or several (order 3, past four entries' chains by one). None where an entry of A or B is not
// finite, A is singular in float32, A is too ill-conditioned for float32 (a Hilbert matrix of order 10, condition
// 1.6e13: the corrections stall), or the solution overflows (its residual infinite, or NaN by 0 · ∞).
TEST(mixed_precision_solve_refines_a_float32_factorisation)
{
  using numerical::detail::mixed_precision_solve;
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed): a fixed draw, the same on every run
  std::mt19937_64                        generator {5};
  std::uniform_real_distribution<double> uniform   {-1.0, 1.0};
  for (const std::size_t n : {std::size_t {3}, std::size_t {70}}) {
    std::vector<double> entries(n * n);
    std::vector<double> right(n * 2);
    for (double& x : entries) {
      x = uniform(generator);
    }
    for (double& x : right) {
      x = uniform(generator);
    }
    for (const double scale : {1.0, 1e300, 1e-300}) {
      const matrix<double> a      {scale * matrix<double> {n, n, entries}};
      const matrix<double> b      {n, 2, right};
      const auto           x      {mixed_precision_solve(a, b)};
      const matrix<double> direct {lu_decomposition<double> {a}.solve(b)};
      double               gap    {0.0};
      double               size   {0.0};
      for (std::size_t i {0}; i < n * 2; ++i) {
        gap  = std::max(gap, std::abs((x->begin())[static_cast<std::ptrdiff_t>(i)] - direct.begin()[static_cast<std::ptrdiff_t>(i)]));
        size = std::max(size, std::abs(direct.begin()[static_cast<std::ptrdiff_t>(i)]));
      }
      EXPECT(gap < 1e-12 * size);
      const matrix<double> r {b - (a * *x)};
      EXPECT(numerical::detail::residual_ratio(*x, r) < 1e-15 * scale * static_cast<double>(n));
      // The reciprocal condition number from the single factors of the scaled A: the double factors' to 1 %
      double         rcond {0.0};
      const auto     again {mixed_precision_solve(a, b, &rcond)};
      double         norm  {0.0};
      for (std::size_t j {0}; j < n; ++j) {
        double column {0.0};
        for (std::size_t i {0}; i < n; ++i) {
          column += std::abs(a(i, j));
        }
        norm = std::max(norm, column);
      }
      const double exact {lu_decomposition<double> {a}.reciprocal_condition(norm)};
      EXPECT(again && std::abs(rcond - exact) < 0.01 * exact);
    }
  }
  constexpr double     infinity {std::numeric_limits<double>::infinity()};
  constexpr double     nan      {std::numeric_limits<double>::quiet_NaN()};
  const matrix<double> one      {{1.0}};
  EXPECT(!mixed_precision_solve(matrix<double> {{infinity}}, one));
  EXPECT(!mixed_precision_solve(one, matrix<double> {{infinity}}));
  EXPECT(!mixed_precision_solve(matrix<double> {{1.0, 1.0}, {1.0, 1.0}}, matrix<double> {{1.0}, {2.0}}));
  EXPECT(!mixed_precision_solve(one, matrix<double> {{nan}}));
  EXPECT(!mixed_precision_solve(matrix<double> {{1e-10, 0.0}, {0.0, 1e-10}}, matrix<double> {{1e300}, {1e300}})); // 0 · ∞
  EXPECT(!mixed_precision_solve(matrix<double> {{1e-10}}, matrix<double> {{1e300}}));                             // r = −∞
  std::vector<double> hilbert(100);
  for (std::size_t i {0}; i < 10; ++i) {
    for (std::size_t j {0}; j < 10; ++j) {
      hilbert[(i * 10) + j] = 1.0 / static_cast<double>(i + j + 1);
    }
  }
  EXPECT(!mixed_precision_solve(matrix<double> {10, 10, hilbert}, matrix<double> {10, 1, std::vector<double>(10, 1.0)}));
}

TEST(large_matrices_are_checked_for_non_finite_entries_on_the_threads)
{
  // Past two chunks of the shared check: a NaN in the triangle read is refused, one above it alone is not read.
  const std::size_t   n {300};
  std::vector<double> entries(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    entries[(i * n) + i] = 2.0;
  }
  std::vector<double> above           {entries};
  above[(5 * n) + 250] = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> below           {entries};
  below[(290 * n) + 3] = std::numeric_limits<double>::infinity();
  const matrix<double> nan_above      {n, n, above};
  const matrix<double> infinite_below {n, n, below};
  const matrix<double> finite         {n, n, entries};
  EXPECT(numerical::cholesky_decomposition<double> {nan_above}.lower()(n - 1, n - 1) == std::sqrt(2.0));
         EXPECT_THROWS(numerical::cholesky_decomposition<double> {infinite_below}, numerical::non_finite_error);
  EXPECT_THROWS(numerical::lu_decomposition<double> {nan_above}, numerical::non_finite_error);
  EXPECT(numerical::lu_decomposition<double> {finite}.determinant() > 0.0);
}

// A NaN or an infinity is found wherever it lies: in each of the lanes a step checks (eight doubles, sixteen floats),
// and in the values past the last whole step; the largest finite value and the smallest subnormal are finite.
template <typename R>
bool finiteness_check_sees_every_position()
{
  bool all {true};
  for (const std::size_t count : {std::size_t {7}, std::size_t {8}, std::size_t {16}, std::size_t {19}, std::size_t {37}}) {
    std::vector<R> values(count, R(1.5));
    values.front() = std::numeric_limits<R>::max();
    values.back()  = -std::numeric_limits<R>::denorm_min();
    all            = all && numerical::detail::all_finite(values.data(), count);
    for (std::size_t at {0}; at < count; ++at) {
      for (const R bad : {std::numeric_limits<R>::quiet_NaN(), -std::numeric_limits<R>::infinity()}) {
        std::vector<R> flawed {values};
        flawed[at] = bad;
        all        = all && !numerical::detail::all_finite(flawed.data(), count);
      }
    }
  }
  return all;
}

TEST(the_finiteness_check_sees_every_position)
{
  EXPECT(finiteness_check_sees_every_position<double>());
  EXPECT(finiteness_check_sees_every_position<float>());
}

TEST(factorisation_rejects_singular_and_non_square)
{
  const matrix<double> singular   {{1.0, 2.0}, {2.0, 4.0}};
  EXPECT_THROWS(inverse(singular), numerical::singular_matrix_error);
  const matrix<double> non_square {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EXPECT_THROWS(determinant(non_square), numerical::dimension_error); // factorisation needs a square
  EXPECT_THROWS(inverse(non_square), numerical::dimension_error);
}

TEST(cholesky_factor_reconstructs_the_matrix)
{
  const matrix<double>                 a    {{4.0, 2.0}, {2.0, 3.0}}; // symmetric, positive-definite
  const cholesky_decomposition<double> chol {a};
  EXPECT(approx_equal(chol.lower() * transpose(chol.lower()), a));    // L Lᵀ == A
}

TEST(cholesky_solves_and_gives_the_determinant)
{
  const matrix<double> a    {{4.0, 2.0}, {2.0, 3.0}};
  const auto           chol {cholesky(a)};
  EXPECT(approx_equal(chol.solve(vector<double> {1.0, 1.0}), vector<double> {0.125, 0.25}));
  EXPECT(std::abs(chol.determinant() - 8.0) < 1e-9);                                     // det = 12 - 4
  EXPECT_THROWS(chol.solve(vector<double> {1.0, 2.0, 3.0}), numerical::dimension_error); // wrong RHS size
}

namespace {
  //! \brief A positive-definite (Hermitian) matrix of order \p n of \p T, and \p cols right-hand sides, drawn.
  template <typename T>
  std::pair<matrix<T>, matrix<T>> definite_system(std::size_t n,
                                                  std::size_t cols,
                                                  std::size_t seed)
  {
    // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed): a fixed draw, the same on every run
    std::mt19937_64                  g {seed};
    std::normal_distribution<double> d;
    const auto                       draw = [&]() -> T {
                                              if constexpr (std::is_same_v<T, double>) {
                                                return d(g);
                                              }
                                              else {
                                                return T {d(g), d(g)};
                                              }
                                            };
    std::vector<T> g_entries(n * n);
    std::vector<T> b_entries(n * cols);
    for (T& v : g_entries) {
      v = draw();
    }
    for (T& v : b_entries) {
      v = draw();
    }
    std::vector<T> a(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        T sum {i == j ? T(static_cast<double>(n)) : T {}};
        for (std::size_t k {0}; k < n; ++k) {
          sum += g_entries[(i * n) + k] * numerical::detail::conj_of(g_entries[(j * n) + k]);
        }
        a[(i * n) + j] = sum;
      }
    }
    return {matrix<T> {n, n, a}, matrix<T> {n, cols, b_entries}};
  }

  //! \brief Whether each column of the Cholesky decomposition's solve of every column at once is its vector solve's,
  //!        to the bit.
  template <typename T>
  bool cholesky_solves_every_column_as_one(std::size_t n,
                                           std::size_t cols)
  {
    const auto [a, b] {definite_system<T>(n, cols, n + cols)};
    const cholesky_decomposition<T> chol {a};
    const matrix<T>                 x    {chol.solve(b)};
    bool                            same {x.rows() == n && x.cols() == cols};
    for (std::size_t c {0}; same && c < cols; ++c) {
      std::vector<T> column(n);
      for (std::size_t i {0}; i < n; ++i) {
        column[i] = b(i, c);
      }
      const vector<T> alone {chol.solve(vector<T> {column})};
      for (std::size_t i {0}; i < n; ++i) {
        same = same && x(i, c) == alone[i];
      }
    }
    return same;
  }
} // namespace

// The Cholesky and QR decompositions solve every column of B at once: Cholesky's each column its vector solve's bits
// (one column; nine; forty, the threads sharing them), real and complex; QR's to rounding; their errors as the vector's.
TEST(cholesky_and_qr_solve_every_right_hand_side_at_once)
{
  for (const std::size_t cols : {std::size_t {1}, std::size_t {9}, std::size_t {40}}) {
    EXPECT(cholesky_solves_every_column_as_one<double>(23, cols));
    EXPECT(cholesky_solves_every_column_as_one<std::complex<double>>(17, cols));
  }
  const auto [a, b] {definite_system<double>(12, 5, 3)};
  EXPECT_THROWS((void)cholesky(a).solve(matrix<double> {3, 2, std::vector<double>(6, 1.0)}), numerical::dimension_error);
  const matrix<double> tall {{1.0, 2.0}, {3.0, 4.0}, {5.0, 7.0}, {1.0, 0.0}};
  const matrix<double> rhs  {{1.0, 0.0, 2.0}, {0.0, 1.0, 1.0}, {2.0, 1.0, 0.0}, {1.0, 1.0, 1.0}};
  const auto           q    {qr(tall)};
  const matrix<double> x    {q.solve(rhs)};
  for (std::size_t c {0}; c < 3; ++c) {
    const vector<double> alone {q.solve(vector<double> {rhs(0, c), rhs(1, c), rhs(2, c), rhs(3, c)})};
    EXPECT(std::abs(x(0, c) - alone[0]) < 1e-12 && std::abs(x(1, c) - alone[1]) < 1e-12);
  }
  using C = std::complex<double>;
  const matrix<C> complex_tall {{C {1.0, 1.0}, C {0.0, 2.0}}, {C {2.0, 0.0}, C {1.0, -1.0}}, {C {0.0, 1.0}, C {3.0, 0.0}}};
  const matrix<C> complex_rhs  {{C {1.0, 0.0}, C {0.0, 1.0}}, {C {2.0, 1.0}, C {1.0, 0.0}}, {C {0.5, 0.0}, C {0.0, -1.0}}};
  const auto      complex_q    {qr(complex_tall)};
  const matrix<C> y            {complex_q.solve(complex_rhs)};
  for (std::size_t c {0}; c < 2; ++c) {
    const vector<C> alone {complex_q.solve(vector<C> {complex_rhs(0, c), complex_rhs(1, c), complex_rhs(2, c)})};
    EXPECT(std::abs(y(0, c) - alone[0]) < 1e-12 && std::abs(y(1, c) - alone[1]) < 1e-12);
  }
  EXPECT_THROWS((void)q.solve(matrix<double> {3, 1, std::vector<double>(3, 1.0)}), numerical::dimension_error);
  EXPECT_THROWS((void)qr(transpose(tall)).solve(matrix<double> {2, 1, std::vector<double>(2, 1.0)}), numerical::dimension_error);
  const matrix<double> deficient {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};
  EXPECT_THROWS((void)qr(deficient).solve(matrix<double> {3, 1, std::vector<double>(3, 1.0)}), numerical::singular_matrix_error);
}

TEST(cholesky_rejects_non_positive_definite_and_non_square)
{
  const matrix<double> indefinite {{1.0, 2.0}, {2.0, 1.0}}; // det = -3, not positive-definite
  EXPECT_THROWS(cholesky(indefinite), numerical::not_positive_definite_error);
  const matrix<double> non_square {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EXPECT_THROWS(cholesky(non_square), numerical::dimension_error);
}

TEST(cholesky_is_generic_over_a_complex_hermitian_matrix)
{
  using c = std::complex<double>;
  // [[2, 1-i], [1+i, 3]] is Hermitian and positive-definite (det = 4).
  const matrix<c> a    {{c {2.0, 0.0}, c {1.0, -1.0}}, {c {1.0, 1.0}, c {3.0, 0.0}}};
  const vector<c> b    {c {1.0, 0.0}, c {0.0, 1.0}};
  const auto      chol {cholesky(a)};
  // Validate the complex factor and solve against the trusted LU.
  EXPECT(approx_equal(chol.solve(b), solve(a, b)));
  EXPECT(std::abs(chol.determinant() - determinant(a)) < 1e-9);
}

// A complex Cholesky factor divides by its diagonal, real and positive: each part over it, one rounding each, in the
// factor and in both triangular solves (a complex division rounded twice under libc++).
TEST(complex_cholesky_divides_each_part_by_the_real_diagonal)
{
  using c = std::complex<double>;
  for (int t {1}; t <= 64; ++t) {
    const double    d     {1.0 + (0.37 * t)};
    const c         z     {std::sin(static_cast<double>(t)), std::cos(3.0 * t)};
    const c         below {d * z};
    const matrix<c> a     {{c {d * d, 0.0}, std::conj(below)}, {below, c {std::norm(z) + 1.0, 0.0}}};
    const matrix<c> l     {cholesky(a).lower()};
    const double    pivot {l(0, 0).real()};
    EXPECT(l(1, 0) == (c {below.real() / pivot, below.imag() / pivot}));
    const matrix<c> one   {{c {d * d, 0.0}}};
    const c         x     {cholesky(one).solve(vector<c> {z})[0]};
    const c         y     {z.real() / pivot, z.imag() / pivot};
    EXPECT(x == (c {y.real() / pivot, y.imag() / pivot}));
  }
}

TEST(qr_factor_is_orthonormal_and_reconstructs_the_matrix)
{
  const matrix<double> a        {{1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};     // 3×2, full column rank
  const auto           factored {qr(a)};
  const matrix<double> identity {{1.0, 0.0}, {0.0, 1.0}};
  EXPECT(approx_equal(factored.q() * factored.r(), a));                   // Q R == A
  EXPECT(approx_equal(transpose(factored.q()) * factored.q(), identity)); // Qᵀ Q == I
}

TEST(qr_and_svd_of_columns_of_the_identity_are_exact)
{
  // e₁, e₂, e₅ of order 5: each reflection maps a unit vector onto a unit vector, w = (1, 0, …, 1) with τ = 1 as
  // LAPACK's dlarfg forms it; a unit Householder vector there holds 1/√2 and its products round. SciPy's
  // subspace_angles takes an arcsin of the singular values: 1 − 2⁻⁵² there is an angle off by 2e-8.
  const matrix<double> a {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}};
  const auto           exact {[](const matrix<double>& m) {
                                return std::ranges::all_of(m, [](double x) { return x == 0.0 || x == 1.0 || x == -1.0; });
                              }};
  const auto factored               {qr(a)};
  EXPECT(exact(factored.q()) && exact(factored.r()));
  const svd_decomposition<double> s {a};
  EXPECT(s.singular_values()[0] == 1.0 && s.singular_values()[1] == 1.0 && s.singular_values()[2] == 1.0);
  EXPECT(exact(s.u()) && exact(s.vh()));
}

TEST(qr_solve_is_the_least_squares_solution)
{
  // Overdetermined system: QR's solution must match the normal equations.
  const matrix<double> a           {{1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};
  const vector<double> b           {2.0, 3.0, 5.0};
  const vector<double> from_qr     {qr(a).solve(b)};
  const vector<double> from_normal {solve(transpose(a) * a, transpose(a) * b)}; // (AᵀA) x = Aᵀb
  EXPECT(approx_equal(from_qr, from_normal));
}

// A wide matrix factorises as NumPy's reduced qr does — Q m × m, R m × n upper trapezoidal — but its system
// is underdetermined, which solve leaves to lstsq.
TEST(qr_factorises_any_shape_and_solves_only_full_column_rank)
{
  const matrix<double> wide      {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};                    // 2×3, rows < columns
  const auto           short_qr  {qr(wide)};
  EXPECT(short_qr.q().rows() == 2 && short_qr.q().cols() == 2 && short_qr.r().rows() == 2 && short_qr.r().cols() == 3);
  EXPECT(approx_equal(short_qr.q() * short_qr.r(), wide));
  EXPECT(orthonormality_error(short_qr.q()) < 1e-14);
  EXPECT(short_qr.r()(1, 0) == 0.0);
         EXPECT_THROWS(short_qr.solve(vector<double> {1.0, 2.0}), numerical::dimension_error);
  // A rank-deficient matrix factorises (a zero on R's diagonal); its least squares are lstsq's.
  const matrix<double> dependent {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};                  // column 2 = 2 × column 1
  const auto           factored  {qr(dependent)};
  EXPECT(approx_equal(factored.q() * factored.r(), dependent));
  EXPECT(std::abs(factored.r()(1, 1)) < 1e-12);
         EXPECT_THROWS(factored.solve(vector<double> {1.0, 2.0, 3.0}), numerical::singular_matrix_error);
  const matrix<double> tall      {{1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};
  EXPECT_THROWS(qr(tall).solve(vector<double> {1.0, 2.0}), numerical::dimension_error); // wrong RHS size
}

// qr_r is the decomposition's R to the bit, Q never formed: tall, wide, square past one block of reflectors, complex,
// a rank-deficient matrix; a non-finite entry refused as the decomposition refuses it.
TEST(qr_r_is_the_decompositions_r_to_the_bit)
{
  using c = std::complex<double>;
  const auto real_case {[](std::size_t rows, std::size_t cols) {
                          std::vector<double> e(rows * cols);
                          for (std::size_t i {0}; i < e.size(); ++i) {
                            e[i] = std::sin(static_cast<double>(i) * 0.37) + ((i % 7 == 0) ? 1.0 : 0.0);
                          }
                          const matrix<double> a {rows, cols, e};
                          return numerical::qr_r(a) == qr(a).r();
                        }};
  EXPECT(real_case(70, 40) && real_case(40, 70) && real_case(65, 65) && real_case(1, 1));
  std::vector<c> e(std::size_t {33} *29);
  for (std::size_t i {0}; i < e.size(); ++i) {
    e[i] = c {std::cos(static_cast<double>(i) * 0.11), std::sin(static_cast<double>(i) * 0.23)};
  }
  const matrix<c> complex_a      {33, 29, e};
  EXPECT(numerical::qr_r(complex_a) == qr(complex_a).r());
  const matrix<double> dependent {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};
  EXPECT(numerical::qr_r(dependent) == qr(dependent).r());
  const matrix<double> bad       {{1.0, std::numeric_limits<double>::quiet_NaN()}, {0.0, 1.0}};
  EXPECT_THROWS(numerical::qr_r(bad), numerical::non_finite_error);
}

TEST(qr_is_generic_over_a_complex_scalar)
{
  using c = std::complex<double>;
  const matrix<c> a        {{c {1.0, 1.0}, c {2.0, 0.0}}, {c {0.0, 1.0}, c {1.0, 0.0}}};
  const vector<c> b        {c {1.0, 0.0}, c {0.0, 1.0}};
  const auto      factored {qr(a)};
  EXPECT(approx_equal(factored.q() * factored.r(), a));     // Q R == A
  EXPECT(approx_equal(factored.solve(b), solve(a, b)));     // square ⇒ matches the LU solve
}

namespace {
  // Whether the column-major factorisation (the x86-64 units') and the row-major one (arm64's) of the same rows × cols
  // matrix leave the same R and reflectors in place, and the same blocks' T, to rounding: past one block of reflectors,
  // tall and wide. Without \p reflectors (R alone asked): the same R to the bit as with them, and a tall or square
  // matrix's last block not gathered.
  template <typename T>
  bool qr_layouts_agree(std::size_t rows,
                        std::size_t cols,
                        bool        reflectors = true)
  {
    numerical::buffer<T> by_rows(rows * cols);
    numerical::buffer<T> by_columns(rows * cols);
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        const double x {std::sin(static_cast<double>((i * 5) + (j * 11) + 1))};
        by_rows[(i * cols) + j]    = numerical::detail::from_carried<T>(x) + (i == j ? T {2} : T {});
        by_columns[(j * rows) + i] = by_rows[(i * cols) + j];
      }
    }
    if constexpr (!std::is_floating_point_v<T>) { // an imaginary part, so that the adjoints are not transposes
      for (std::size_t e {0}; e < rows * cols; e += 3) {
        by_rows[e] += T {0.0, 0.5};
      }
      for (std::size_t i {0}; i < rows; ++i) {
        for (std::size_t j {0}; j < cols; ++j) {
          by_columns[(j * rows) + i] = by_rows[(i * cols) + j];
        }
      }
    }
    numerical::buffer<T> kept_rows     {by_rows};
    numerical::buffer<T> kept_columns  {by_columns};
    const auto           row_blocks    {numerical::detail::reflect_in_rows<T>(by_rows, rows, cols, nullptr, reflectors)};
    const auto           column_blocks {numerical::detail::reflect_in_columns(by_columns, rows, cols, reflectors)};
    bool                 agree         {row_blocks.size() == column_blocks.size()};
    if (!reflectors) { // with them: one block more where the last ends at the last column, and the same R
      const auto all_rows    {numerical::detail::reflect_in_rows(kept_rows, rows, cols)};
      const auto all_columns {numerical::detail::reflect_in_columns(kept_columns, rows, cols)};
      agree = agree && all_rows.size() == row_blocks.size() + (rows >= cols ? 1 : 0) && all_columns.size() == all_rows.size();
      for (std::size_t i {0}; i < std::min(rows, cols); ++i) {
        for (std::size_t j {i}; j < cols; ++j) {
          agree = agree && kept_rows[(i * cols) + j] == by_rows[(i * cols) + j] && kept_columns[(j * rows) + i] == by_columns[(j * rows) + i];
        }
      }
    }
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        agree = agree && std::abs(by_rows[(i * cols) + j] - by_columns[(j * rows) + i]) < 1e-12;
      }
    }
    for (std::size_t b {0}; agree && b < row_blocks.size(); ++b) {
      for (std::size_t e {0}; e < row_blocks[b].t.size(); ++e) {
        agree = agree && std::abs(row_blocks[b].t[e] - column_blocks[b].t[e]) < 1e-12;
      }
    }
    return agree;
  }
} // namespace

// On one thread and on all (each layout looks ahead from three); an empty matrix has no reflectors either way.
TEST(qr_factorises_alike_column_major_and_row_major)
{
  for (const std::size_t threads : {std::size_t {1}, std::size_t {0}}) {
    numerical::set_max_threads(threads);
    EXPECT(qr_layouts_agree<double>(70, 40));
    EXPECT(qr_layouts_agree<double>(40, 70));
    EXPECT(qr_layouts_agree<double>(33, 33));
    EXPECT((qr_layouts_agree<std::complex<double>>(70, 40)));
    EXPECT((qr_layouts_agree<std::complex<double>>(40, 70)));
    // R alone: every panel's block but a tall matrix's last, none of a single panel.
    EXPECT(qr_layouts_agree<double>(70, 40, false));
    EXPECT(qr_layouts_agree<double>(40, 70, false));
    EXPECT(qr_layouts_agree<double>(130, 100, false));
    EXPECT(qr_layouts_agree<double>(70, 20, false));
    EXPECT((qr_layouts_agree<std::complex<double>>(70, 40, false)));
  }
  EXPECT(qr_layouts_agree<double>(0, 5));
  EXPECT(qr_layouts_agree<double>(5, 0));
}

// Householder reflections keep Q orthonormal to rounding however ill-conditioned A is: Hilbert-12
// (condition ~1e16) factorises with |QᵀQ − I| near the machine epsilon, and R's diagonal is real and
// non-negative, for a complex matrix too.
TEST(qr_stays_orthonormal_on_an_ill_conditioned_matrix)
{
  for (const std::size_t n : {std::size_t {10}, std::size_t {12}, std::size_t {14}}) {
    const auto factored {qr(hilbert(n))};
    EXPECT(orthonormality_error(factored.q()) < 1e-14);
    EXPECT(approx_equal(factored.q() * factored.r(), hilbert(n), 1e-14));
  }
  using c = std::complex<double>;
  const matrix<c> a        {{c {0.0, 2.0}, c {1.0, 0.0}}, {c {-1.0, 0.0}, c {0.0, 1.0}}, {c {0.0, 0.0}, c {2.0, -1.0}}};
  const auto      factored {qr(a)};
  for (std::size_t i {0}; i < 2; ++i) {
    EXPECT(factored.r()(i, i).imag() == 0.0 && factored.r()(i, i).real() > 0.0);
  }
  EXPECT(orthonormality_error(factored.q()) < 1e-14);
}

namespace {

  constexpr std::array<numerical::eigen_method, 3> eigen_methods {numerical::eigen_method::divide_and_conquer,
                                                                  numerical::eigen_method::tridiagonal_ql,
                                                                  numerical::eigen_method::jacobi};
  constexpr std::array<numerical::svd_method, 3>   svd_methods   {numerical::svd_method::divide_and_conquer,
                                                                  numerical::svd_method::bidiagonal_qr,
                                                                  numerical::svd_method::jacobi};
}

TEST(symmetric_eigen_of_a_diagonal_matrix)
{
  const matrix<double> a {{5.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 8.0}};
  for (const numerical::eigen_method method : eigen_methods) {
    const symmetric_eigen e {a, method};
    EXPECT(approx_equal(e.values(), vector<double> {2.0, 5.0, 8.0})); // ascending
    EXPECT(approx_equal(reconstruct(e), a));
  }
}

// A diagonal matrix's eigenvalues and singular values exactly its entries: the matrix divided by a power of two, and
// the values multiplied back by it, exactly, where a division by the largest entry rounded 7/25 and 14/25 and the
// product back missed 7 and 14.
TEST(a_diagonal_matrix_decomposes_to_its_entries_exactly)
{
  const matrix<double> a {{7.0, 0.0, 0.0}, {0.0, 14.0, 0.0}, {0.0, 0.0, 25.0}};
  for (const numerical::eigen_method method : eigen_methods) {
    const symmetric_eigen e {a, method};
    EXPECT(e.values()[0] == 7.0 && e.values()[1] == 14.0 && e.values()[2] == 25.0);
  }
  const vector<double> sigma            {singular_values(a)};
  EXPECT(sigma[0] == 25.0 && sigma[1] == 14.0 && sigma[2] == 7.0);
  const vector<double> lambda           {symmetric_eigenvalues(a)};
  EXPECT(lambda[0] == 7.0 && lambda[1] == 14.0 && lambda[2] == 25.0);
  const svd_decomposition<double> s     {a};
  EXPECT(s.singular_values()[0] == 25.0 && s.singular_values()[1] == 14.0 && s.singular_values()[2] == 7.0);
  const matrix<std::complex<double>> h  {{{7.0, 0.0}, {}, {}}, {{}, {14.0, 0.0}, {}}, {{}, {}, {25.0, 0.0}}};
  const numerical::hermitian_eigen   he {h};
  EXPECT(he.values()[0] == 7.0 && he.values()[1] == 14.0 && he.values()[2] == 25.0);
}

TEST(symmetric_eigen_of_a_dense_matrix)
{
  const matrix<double> a {{2.0, 1.0}, {1.0, 2.0}};
  for (const numerical::eigen_method method : eigen_methods) {
    const symmetric_eigen e {a, method};
    EXPECT(approx_equal(e.values(), vector<double> {1.0, 3.0}));
    EXPECT(approx_equal(reconstruct(e), a));
  }
}

TEST(symmetric_eigen_handles_negative_rotations_and_zero_off_diagonals)
{
  // (0,1) gives a negative rotation angle; (0,2) and (1,2) are structurally zero, a column the tridiagonal
  // reduction leaves unreflected.
  const matrix<double> a {{5.0, 2.0, 0.0}, {2.0, 1.0, 0.0}, {0.0, 0.0, 3.0}};
  for (const numerical::eigen_method method : eigen_methods) {
    const symmetric_eigen e {a, method};
    EXPECT(approx_equal(reconstruct(e), a));
  }
}

// eigh reads the lower triangle, as numpy.linalg.eigh does by default: an upper triangle that does not
// mirror it changes nothing, under either method. Both are bounded: one Jacobi sweep does not diagonalise a
// dense 3 × 3, nor does one QL step its tridiagonal.
TEST(symmetric_eigen_reads_the_lower_triangle_and_bounds_its_iterations)
{
  const matrix<double> lower_only {{2.0, 99.0, -7.0}, {1.0, 3.0, 50.0}, {0.5, -1.0, 4.0}};
  const matrix<double> mirrored   {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 4.0}};
  for (const numerical::eigen_method method : eigen_methods) {
    const symmetric_eigen e {lower_only, method};
    EXPECT(approx_equal(e.values(), symmetric_eigen {mirrored, method}.values()));
    EXPECT(approx_equal(reconstruct(e), mirrored));
  }
  numerical::buffer<double> a     {2.0, 1.0, 0.5, 1.0, 3.0, -1.0, 0.5, -1.0, 4.0};
  numerical::buffer<double> v     {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  EXPECT_THROWS(numerical::detail::cyclic_jacobi(a, v, 3, 1), numerical::convergence_error);
  numerical::buffer<double> d     {2.0, 3.0, 4.0};
  numerical::buffer<double> e     {1.0, -1.0, 0.0};
  EXPECT_THROWS(numerical::detail::tridiagonal_ql(d, e, v, 3, 0), numerical::convergence_error);      // by QL
  numerical::buffer<double> up    {4.0, 3.0, 2.0};
  numerical::buffer<double> upper {-1.0, 1.0, 0.0};
  EXPECT_THROWS(numerical::detail::tridiagonal_ql(up, upper, v, 3, 0), numerical::convergence_error); // by QR
  numerical::buffer<double> none;
  numerical::buffer<double> d_values     {2.0, 3.0, 4.0};
  numerical::buffer<double> e_values     {1.0, -1.0, 0.0};
  EXPECT_THROWS(numerical::detail::tridiagonal_ql(d_values, e_values, none, 3, 0), numerical::convergence_error);      // root-free QL
  numerical::buffer<double> up_values    {4.0, 3.0, 2.0};
  numerical::buffer<double> upper_values {-1.0, 1.0, 0.0};
  EXPECT_THROWS(numerical::detail::tridiagonal_ql(up_values, upper_values, none, 3, 0), numerical::convergence_error); // root-free QR
}

// The root-free iteration's rotation of a zero cosine (its shift on a diagonal entry exactly): [0 1 0; 1 0 ½; 0 ½ −1]
// by QL and its mirror by QR, each to its eigenvalues (those of the same matrix through the rotations, dsteqr's).
TEST(the_root_free_iteration_takes_a_shift_on_a_diagonal_entry)
{
  for (const bool upwards : {false, true}) {
    numerical::buffer<double> d         {upwards ? numerical::buffer<double> {-1.0, 0.0, 0.0} : numerical::buffer<double> {0.0, 0.0, -1.0}};
    numerical::buffer<double> e         {upwards ? numerical::buffer<double> {0.5, 1.0, 0.0} : numerical::buffer<double> {1.0, 0.5, 0.0}};
    numerical::buffer<double> d_rotated {d};
    numerical::buffer<double> e_rotated {e};
    numerical::buffer<double> none;
    numerical::buffer<double> identity  {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    numerical::detail::tridiagonal_ql(d, e, none, 3, 90);
    numerical::detail::tridiagonal_ql(d_rotated, e_rotated, identity, 3, 90);
    std::ranges::sort(d);
    std::ranges::sort(d_rotated);
    for (std::size_t i {0}; i < 3; ++i) {
      EXPECT(std::abs(d[i] - d_rotated[i]) <= 8.0 * std::numeric_limits<double>::epsilon());
    }
  }
}

namespace {
  // [c s; −s c] [a b; b c'] [c −s; s c] = diag(larger, smaller), |larger| ≥ |smaller|, within a few roundings of
  // the matrix's largest entry.
  bool diagonalizes(double a,
                    double b,
                    double c)
  {
    const numerical::detail::symmetric_two_by_two r      {numerical::detail::symmetric_eigen_2x2(a, b, c)};
    const double                                  ra     {(r.c * a) + (r.s * b)};
    const double                                  rb     {(r.c * b) + (r.s * c)};
    const double                                  sa     {(-r.s * a) + (r.c * b)};
    const double                                  sb     {(-r.s * b) + (r.c * c)};
    const double                                  top    {(ra * r.c) + (rb * r.s)};
    const double                                  off    {(-ra * r.s) + (rb * r.c)};
    const double                                  bottom {(-sa * r.s) + (sb * r.c)};
    const double                                  size   {std::max({std::abs(a), std::abs(b), std::abs(c)})};
    const double                                  near   {8.0 * std::numeric_limits<double>::epsilon() * size};
    return std::abs(top - r.larger) <= near && std::abs(bottom - r.smaller) <= near && std::abs(off) <= near
           && std::abs(r.larger) >= std::abs(r.smaller) && std::abs((r.c * r.c) + (r.s * r.s) - 1.0) <= 4e-16;
  }
} // namespace

// LAPACK's dlaev2 and dlartg as the tridiagonal iteration takes them, every branch: a spread wider than, narrower
// than or equal to the coupling, a sum of either sign or zero, a difference of either sign, no coupling at all.
TEST(the_two_by_two_eigensystem_and_the_plane_rotation_of_the_tridiagonal_iteration)
{
  EXPECT(diagonalizes(3.0, 1.0, 1.0));   // spread equal to the coupling
  EXPECT(diagonalizes(1.0, 0.1, 2.0));   // wider spread, the second entry the larger
  EXPECT(diagonalizes(1.0, 2.0, 1.0));   // no spread
  EXPECT(diagonalizes(-1.0, 0.5, -3.0)); // a negative sum
  EXPECT(diagonalizes(1.0, 1.0, -1.0));  // a sum of zero
  EXPECT(diagonalizes(1.0, 0.0, 1.0));   // nothing to rotate
  EXPECT(diagonalizes(2.0, -3.0, 5.0));  // coupling past the spread, a negative difference
  const numerical::detail::plane_rotation_real none    {numerical::detail::plane_rotation_to_zero(-2.0, 0.0)};
  EXPECT(none.c == 1.0 && none.s == 0.0 && none.r == -2.0);
  const numerical::detail::plane_rotation_real turn    {numerical::detail::plane_rotation_to_zero(-3.0, 4.0)};
  EXPECT(turn.r == -5.0 && std::abs(turn.c - 0.6) < 1e-16 && std::abs(turn.s + 0.8) < 1e-16);
  const numerical::detail::plane_rotation_real quarter {numerical::detail::plane_rotation_to_zero(0.0, -2.0)};
  EXPECT(quarter.c == 0.0 && quarter.s == -1.0 && quarter.r == 2.0);
}

namespace {
  // The eigenvalues of the tridiagonal d = gⁱ·(1 + i/7), e = ½√(dᵢ dᵢ₊₁), times `size`, against the same matrix's
  // eigenvalues at size 1 scaled by `size`: graded down (QL) or up (QR), each to 1e-12 of itself (the smallest, near
  // 1e-18 of the largest, within 4e-14 as dsteqr's; the iteration before lost every digit of it).
  bool graded_eigenvalues_keep_their_digits(std::size_t n,
                                            double      grade,
                                            double      size,
                                            bool        upwards,
                                            bool        vectors = false)
  {
    numerical::buffer<double> d(n);
    numerical::buffer<double> e(n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      const std::size_t at {upwards ? n - 1 - i : i};
      d[at] = std::pow(grade, static_cast<double>(i)) * (1.0 + (static_cast<double>(i) / 7.0));
    }
    for (std::size_t i {0}; i + 1 < n; ++i) {
      e[i] = 0.5 * std::sqrt(d[i] * d[i + 1]);
    }
    numerical::buffer<double> unit_d {d};
    numerical::buffer<double> unit_e {e};
    numerical::buffer<double> rows(vectors ? n * n : 0, 0.0); // the identity's rows where the vectors are kept
    for (std::size_t i {0}; vectors && i < n; ++i) {
      rows[(i * n) + i] = 1.0;
    }
    numerical::buffer<double> unit_rows {rows};
    numerical::detail::tridiagonal_ql(unit_d, unit_e, unit_rows, n, 30 * n);
    for (std::size_t i {0}; i < n; ++i) {
      d[i] *= size;
      e[i] *= size;
    }
    numerical::detail::tridiagonal_ql(d, e, rows, n, 30 * n);
    std::ranges::sort(unit_d);
    std::ranges::sort(d);
    bool kept {true};
    for (std::size_t i {0}; i < n; ++i) {
      kept = kept && std::abs((d[i] / size) - unit_d[i]) <= 1e-12 * std::abs(unit_d[i]);
    }
    return kept;
  }
} // namespace

// A graded tridiagonal's small eigenvalues keep their relative accuracy, as LAPACK's dsteqr keeps them: graded down
// or up, at the scale of 1, of 1e200 and of 1e-200 (each block scaled into the safe range, then back).
TEST(a_graded_tridiagonal_keeps_the_relative_accuracy_of_its_small_eigenvalues)
{
  for (const bool upwards : {false, true}) {
    EXPECT(graded_eigenvalues_keep_their_digits(10, 0.01, 1.0, upwards));
    EXPECT(graded_eigenvalues_keep_their_digits(10, 0.01, 1e200, upwards));
    EXPECT(graded_eigenvalues_keep_their_digits(10, 0.01, 1e-200, upwards));
    EXPECT(graded_eigenvalues_keep_their_digits(24, 0.3, 1.0, upwards));
    for (const double size : {1.0, 1e200, 1e-200}) { // with the eigenvectors: dsteqr's rotations
      EXPECT(graded_eigenvalues_keep_their_digits(10, 0.01, size, upwards, true));
    }
  }
}

// The two methods agree, and the default reaches rounding: a 40 × 40 Hilbert matrix (eigenvalues down to
// 1e-18 of the largest) with half its diagonal shifted keeps orthonormal vectors and residuals near machine
// precision.
TEST(symmetric_eigen_methods_agree_and_reach_rounding)
{
  const std::size_t         n {40};
  numerical::buffer<double> entries(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      entries[(i * n) + j] = 1.0 / static_cast<double>(1 + i + j); // Hilbert
    }
  }
  for (std::size_t i {0}; i < n / 2; ++i) {
    entries[(i * n) + i] += 2.0; // half the spectrum shifted away from the other half
  }
  const matrix<double>  a      {n, n, std::move(entries)};
  const symmetric_eigen ql     {a};
  const symmetric_eigen jacobi {a, numerical::eigen_method::jacobi};
  EXPECT(approx_equal(ql.values(), jacobi.values(), 1e-10));
  EXPECT(orthonormality_error(ql.vectors()) < 1e-13);
  EXPECT(approx_equal(reconstruct(ql), a, 1e-13));
}

// Orders whose reductions share their steps with the threads (the coefficients among the products' tasks, the
// corrections and the next column by bands): the same bits on one thread as on all, an orthonormal basis, A back.
TEST(a_reduction_large_enough_to_share_its_steps)
{
  const std::size_t         n     {520};
  numerical::buffer<double> entries(n * n, 0.0);
  std::uint64_t             state {7};
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      state                  = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      entries[(i * n) + j]   = (static_cast<double>(state >> 11U) * 0x1.0p-52) - 0.5;
      entries[(j * n) + i]   = entries[(i * n) + j];
    }
  }
  const matrix<double>  a   {n, n, std::move(entries)};
  const symmetric_eigen all {a};
  numerical::set_max_threads(1);
  const symmetric_eigen one {a};
  numerical::set_max_threads(0);
  EXPECT(all.values() == one.values());
  EXPECT(all.vectors() == one.vectors());
  EXPECT(orthonormality_error(all.vectors()) < 1e-12);
  EXPECT(approx_equal(reconstruct(all), a, 1e-11));
  // And a bidiagonal reduction whose steps share theirs on x86-64 (from 256 rows): the same values on one thread.
  const std::size_t   m {300};
  std::vector<double> general(m * m);
  for (double& entry : general) {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    entry = (static_cast<double>(state >> 11U) * 0x1.0p-52) - 0.5;
  }
  const matrix<double> g      {m, m, general};
  const vector<double> values {numerical::singular_values(g)};
  numerical::set_max_threads(1);
  const vector<double> alone  {numerical::singular_values(g)};
  numerical::set_max_threads(0);
  EXPECT(values == alone);
  EXPECT(values.size() == m && values[0] >= values[m - 1] && values[m - 1] > 0.0);
}

// Implicit QL on request gives the divide and conquer's eigenvalues, past the order where the divide and conquer
// splits (QL alone below it); the Jacobi method has no complex form and is refused.
TEST(hermitian_eigen_by_implicit_ql_on_request)
{
  using c = std::complex<double>;
  const std::size_t n {70};
  std::vector<c>    entries(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      const c z {std::sin(2.0 + static_cast<double>((i * n) + j)), i == j ? 0.0 : std::cos(static_cast<double>((2 * i) + j))};
      entries[(i * n) + j] = z;
      entries[(j * n) + i] = std::conj(z);
    }
  }
  const matrix<c>                  a  {n, n, entries};
  const numerical::hermitian_eigen ql {a, numerical::eigen_method::tridiagonal_ql};
  const numerical::hermitian_eigen dc {a};
  EXPECT(orthonormality_error(ql.vectors()) < 1e-13);
  EXPECT(approx_equal(ql.values(), dc.values(), 1e-12));
  EXPECT_THROWS(numerical::hermitian_eigen(a, numerical::eigen_method::jacobi), std::invalid_argument);
}

namespace {
  // `y += conj(x) · f`, the factor in registers.
  void add_conjugate(std::complex<double>*       y,
                     const std::complex<double>* x,
                     std::complex<double>        f,
                     std::size_t                 count)
  {
    numerical::detail::add_conjugate_product(y, x, f, count);
  }

  // `y −= f · conj(x)`, element by element.
  void subtract_conjugate(std::complex<double>*       y,
                          const std::complex<double>* x,
                          std::complex<double>        f,
                          std::size_t                 count)
  {
    for (std::size_t i {0}; i < count; ++i) {
      y[i] -= numerical::detail::times(f, numerical::detail::conj_of(x[i]));
    }
  }
}

// `y += conj(x) · f` and `y −= f · conj(x)` over rows of small integers, exact, and the row of a Hermitian product on the
// portable path: GCC 14 at -O3 for a processor with ARMv8.3's FCMLA vectorised these loops with the conjugate of the wrong
// factor. Called through volatile pointers: inlined here, where the factor is known, the loops are others.
TEST(conjugate_products_conjugate_their_own_factor)
{
  using c          = std::complex<double>;
  using row_update = void (*)(c*, const c*, c, std::size_t);
  using row_kernel = c (*)(numerical::detail::symmetric_row_kernel, const c*, const c*, c*, std::size_t);
  const volatile row_update add       {&add_conjugate};
  const volatile row_update subtract  {&subtract_conjugate};
  const volatile row_kernel hermitian {&numerical::detail::hermitian_row};
  const c                   f         {3.0, -2.0};
  (void)numerical::limit_gemm_path(numerical::gemm_path::portable);
  for (const std::size_t n : {std::size_t {1}, std::size_t {2}, std::size_t {5}, std::size_t {16}, std::size_t {33}}) {
    std::vector<c> x(n + 1);
    std::vector<c> want(n);
    for (std::size_t j {0}; j < n; ++j) {
      const int re {static_cast<int>(j % 5) - 2};
      const int im {static_cast<int>(j % 7) - 3};
      x[j]    = c {static_cast<double>(re), static_cast<double>(im)};
      want[j] = c {static_cast<double>((3 * re) - (2 * im)), static_cast<double>((-2 * re) - (3 * im))};
    }
    std::vector<c> added(n);
    std::vector<c> subtracted(n);
    std::vector<c> product(n + 1);
    std::vector<c> v(n + 1);
    v[n] = f;
    add(added.data(), x.data(), f, n);
    subtract(subtracted.data(), x.data(), f, n);
    (void)hermitian(nullptr, x.data(), v.data(), product.data(), n);
    for (std::size_t j {0}; j < n; ++j) {
      EXPECT(added[j] == want[j]);
      EXPECT(subtracted[j] == -want[j]);
      EXPECT(product[j] == want[j]);
    }
  }
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

namespace {
  // `a · b` rounded, whatever the compiler would fuse it with.
  template <typename R>
  R rounded_apart(R a,
                  R b)
  {
    const volatile R product {a * b};
    return product;
  }

  // `y += f · x`, element by element.
  template <typename C>
  void add_scaled(C*          y,
                  const C*    x,
                  const C*    f,
                  std::size_t count)
  {
    for (std::size_t i {0}; i < count; ++i) {
      numerical::detail::complex_scaled_add(y[i], *f, x[i]);
    }
  }

  // `y −= f · x`, a panel's correction of one term.
  template <typename C>
  void subtract_correction(C*          y,
                           const C*    x,
                           const C*    f,
                           std::size_t count)
  {
    numerical::detail::subtract_corrections(y, f, x, count, 1, count);
  }

  // Whether both loops give the elements whose four part products are rounded before their sums, on numbers whose products
  // are not exact. Called through volatile pointers, as the test above.
  template <typename R>
  bool products_rounded_apart()
  {
    using C          = std::complex<R>;
    using row_update = void (*)(C*, const C*, const C*, std::size_t);
    const volatile row_update add      {&add_scaled<C>};
    const volatile row_update subtract {&subtract_correction<C>};
    const auto                part     = [](std::size_t k) { return (static_cast<R>((k * 37) % 101) - R {50}) / R {77}; };
    bool                      held {true};
    for (std::size_t draw {0}; draw < 200; ++draw) {
      const std::size_t n {1 + (draw % 9)}; // short rows: the fusion was in the elements past the vectors
      const C           f {part(draw + 3), part((5 * draw) + 8)};
      std::vector<C>    x(n);
      std::vector<C>    y(n);
      for (std::size_t i {0}; i < n; ++i) {
        x[i] = C {part((2 * i) + (3 * draw) + 1), part((3 * i) + draw + 2)};
        y[i] = C {part((5 * i) + (7 * draw) + 4), part((7 * i) + (11 * draw) + 6)};
      }
      std::vector<C> added      {y};
      std::vector<C> subtracted {y};
      add(added.data(), x.data(), &f, n);
      subtract(subtracted.data(), x.data(), &f, n);
      for (std::size_t i {0}; i < n; ++i) {
        const R re {rounded_apart(f.real(), x[i].real()) - rounded_apart(f.imag(), x[i].imag())};
        const R im {rounded_apart(f.real(), x[i].imag()) + rounded_apart(f.imag(), x[i].real())};
        held = held && added[i] == C {y[i].real() + re, y[i].imag() + im} && subtracted[i] == C {y[i].real() - re, y[i].imag() - im};
      }
    }
    return held;
  }
}

// `y += f · x` and `y −= f · x` on the portable path round each part product before its sum, under a compiler that has a
// fused complex instruction too (GCC for ARMv8.3's FCMLA).
TEST(complex_updates_round_their_products_apart)
{
  (void)numerical::limit_gemm_path(numerical::gemm_path::portable);
  EXPECT(products_rounded_apart<double>());
  EXPECT(products_rounded_apart<float>());
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// A complex Hermitian matrix: real eigenvalues, a unitary V with A = V Λ Vᴴ. [[2, 1−i], [1+i, 3]] has
// eigenvalues 1 and 4. The lower triangle is read and the diagonal's imaginary part ignored, as NumPy reads
// it; a real symmetric matrix gives symmetric_eigen's values.
TEST(hermitian_eigen_reconstructs_with_a_unitary_basis)
{
  using c = std::complex<double>;
  const numerical::hermitian_eigen two {matrix<c> {{c {2.0, 0.0}, c {1.0, -1.0}}, {c {1.0, 1.0}, c {3.0, 0.0}}}};
  EXPECT(approx_equal(two.values(), vector<double> {1.0, 4.0}, 1e-14));
  const std::size_t n                  {30};
  std::vector<c>    entries(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      const c z {std::sin(1.0 + static_cast<double>((i * n) + j)), i == j ? 0.0 : std::cos(static_cast<double>(i + (3 * j)))};
      entries[(i * n) + j] = z;
      entries[(j * n) + i] = std::conj(z);
    }
  }
  const matrix<c>                  a {n, n, entries};
  const numerical::hermitian_eigen e {a};
  const matrix<c>&                 v {e.vectors()};
  EXPECT(orthonormality_error(v) < 1e-13);
  double residual                    {0.0};
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      c sum {};
      for (std::size_t k {0}; k < n; ++k) {
        sum += v(i, k) * e.values()[k] * std::conj(v(j, k));
      }
      residual = std::max(residual, std::abs(sum - a(i, j)));
    }
  }
  EXPECT(residual < 1e-13);
  for (std::size_t k {1}; k < n; ++k) {
    EXPECT(e.values()[k - 1] <= e.values()[k]);
  }
  // The upper triangle and the diagonal's imaginary part are not read.
  const numerical::hermitian_eigen lower       {matrix<c> {{c {2.0, 7.0}, c {99.0, 99.0}}, {c {1.0, 1.0}, c {3.0, -5.0}}}};
  EXPECT(approx_equal(lower.values(), two.values(), 1e-14));
  // Of order 3, so a reflection updates the diagonal: an imaginary part left there would move the values.
  const matrix<c> clean {{c {2.0}, c {1.0, -1.0}, c {0.5, 2.0}}, {c {1.0, 1.0}, c {3.0}, c {-1.0, 0.5}},
    {c {0.5, -2.0}, c {-1.0, -0.5}, c {4.0}}};
  const matrix<c> noisy {{c {2.0, 3.0}, c {1.0, -1.0}, c {0.5, 2.0}}, {c {1.0, 1.0}, c {3.0, -4.0}, c {-1.0, 0.5}},
    {c {0.5, -2.0}, c {-1.0, -0.5}, c {4.0, 5.0}}};
  EXPECT(approx_equal(numerical::hermitian_eigen {noisy}.values(), numerical::hermitian_eigen {clean}.values(), 1e-13));
  const matrix<double>             real_matrix {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 4.0}};
  const numerical::hermitian_eigen as_complex  {matrix<c> {{c {2.0}, c {1.0}, c {0.5}}, {c {1.0}, c {3.0}, c {-1.0}}, {c {0.5}, c {-1.0}, c {4.0}}}};
  EXPECT(approx_equal(as_complex.values(), symmetric_eigen {real_matrix}.values(), 1e-13));
  EXPECT_THROWS(numerical::hermitian_eigen {(matrix<c> {{c {1.0}, c {2.0}}})}, numerical::dimension_error);
  EXPECT((numerical::hermitian_eigen {matrix<c> {0, 0, {}}}.values().size() == 0));
  EXPECT((numerical::hermitian_eigen {matrix<c> {{c {0.0}, c {0.0}}, {c {0.0}, c {0.0}}}}.values()[1] == 0.0));
  EXPECT_THROWS(numerical::hermitian_eigen {(matrix<c> {{c {std::numeric_limits<double>::quiet_NaN()}}})}, numerical::non_finite_error);
  EXPECT_THROWS(numerical::hermitian_eigen {(matrix<c> {{c {1.0}, c {}}, {c {std::numeric_limits<double>::infinity()}, c {1.0}}})},
                numerical::non_finite_error); // a lower entry's real part
  EXPECT_THROWS(numerical::hermitian_eigen {(matrix<c> {{c {1.0}, c {}}, {c {0.0, std::numeric_limits<double>::quiet_NaN()}, c {1.0}}})},
                numerical::non_finite_error); // and its imaginary part
  // The diagonal's imaginary part is ignored, as NumPy's eigh ignores it: a huge or infinite one changes no value.
  for (const double odd : {1e300, std::numeric_limits<double>::infinity()}) {
    const matrix<c> real_diagonal {{c {2.0}, c {}}, {c {1.0, 1.0}, c {3.0}}};
    const matrix<c> odd_diagonal  {{c {2.0, odd}, c {}}, {c {1.0, 1.0}, c {3.0, -odd}}};
    EXPECT(approx_equal(numerical::hermitian_eigen {odd_diagonal}.values(), numerical::hermitian_eigen {real_diagonal}.values(), 1e-14));
  }
}

TEST(symmetric_eigen_rejects_non_square)
{
  const matrix<double> non_square {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EXPECT_THROWS(symmetric_eigen {non_square}, numerical::dimension_error);
}

namespace {

  //! \brief The pencil `A − λ B` of order \p n, a Hermitian `A` and a well-conditioned positive-definite
  //!        `B = M Mᴴ + n I`, through \p Eigen: `A X = B X Λ` and `Xᴴ B X = I` to rounding, the values ascending.
  template <typename Eigen, typename T>
  bool pencil_holds(std::size_t             n,
                    numerical::eigen_method method)
  {
    std::vector<T> a_entries(n * n);
    std::vector<T> m_entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        const double angle {static_cast<double>((i * n) + j)};
        if constexpr (std::is_same_v<T, double>) {
          m_entries[(i * n) + j] = std::sin(1.0 + (0.7 * angle));
        }
        else {
          m_entries[(i * n) + j] = T {std::sin(1.0 + (0.7 * angle)), std::cos(0.3 * angle)};
        }
        if (j <= i) {
          T z {std::cos(2.0 + angle)};
          if constexpr (!std::is_same_v<T, double>) {
            z = i == j ? T {std::cos(2.0 + angle)} : T {std::cos(2.0 + angle), std::sin(angle)};
          }
          a_entries[(i * n) + j] = z;
          a_entries[(j * n) + i] = numerical::detail::conj_of(z);
        }
      }
    }
    std::vector<T> b_entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        T sum {i == j ? static_cast<double>(n) : 0.0};
        for (std::size_t k {0}; k < n; ++k) {
          sum += m_entries[(i * n) + k] * numerical::detail::conj_of(m_entries[(j * n) + k]);
        }
        b_entries[(i * n) + j] = sum;
      }
    }
    const matrix<T>  a        {n, n, a_entries};
    const matrix<T>  b        {n, n, b_entries};
    const Eigen      e        {a, b, method};
    const matrix<T>& x        {e.vectors()};
    double           residual {0.0};
    double           gram     {0.0};
    double           size     {0.0};
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t c {0}; c < n; ++c) {
        T ax  {};
        T bx  {};
        T xbx {};
        for (std::size_t k {0}; k < n; ++k) {
          ax += a(i, k) * x(k, c);
          bx += b(i, k) * x(k, c);
          T column_k {};
          for (std::size_t l {0}; l < n; ++l) {
            column_k += b(k, l) * x(l, c);
          }
          xbx += numerical::detail::conj_of(x(k, i)) * column_k;
        }
        residual = std::max(residual, std::abs(ax - (e.values()[c] * bx)));
        gram     = std::max(gram, std::abs(xbx - (i == c ? T {1.0} : T {})));
        size     = std::max({size, std::abs(a(i, c)), std::abs(b(i, c)) * std::abs(e.values()[c])});
      }
    }
    bool ascending {true};
    for (std::size_t k {1}; k < n; ++k) {
      ascending = ascending && e.values()[k - 1] <= e.values()[k];
    }
    const double bound {64.0 * static_cast<double>(n) * std::numeric_limits<double>::epsilon()};
    return ascending && residual <= bound * size * static_cast<double>(n) && gram <= bound * static_cast<double>(n);
  }
} // namespace

// The pencil A − λ B, as scipy.linalg.eigh(a, b): A X = B X Λ with Xᴴ B X = I, every method, orders past a block of the
// triangular solves; [[2, 0], [0, 3]] against [[2, 0], [0, 1]] has the values 1 and 3, the vectors (1/√2, 0) and (0, 1);
// B = I gives the one matrix's values; the upper triangles are not read; the errors.
TEST(symmetric_and_hermitian_eigen_of_a_definite_pencil)
{
  using c = std::complex<double>;
  using numerical::eigen_method;
  for (const std::size_t n : {std::size_t {1}, std::size_t {7}, std::size_t {40}, std::size_t {130}}) {
    for (const eigen_method method : {eigen_method::divide_and_conquer, eigen_method::tridiagonal_ql, eigen_method::jacobi}) {
      EXPECT((pencil_holds<symmetric_eigen, double>(n, method)));
    }
    for (const eigen_method method : {eigen_method::divide_and_conquer, eigen_method::tridiagonal_ql}) {
      EXPECT((pencil_holds<numerical::hermitian_eigen, c>(n, method)));
    }
  }
  const double          nan {std::numeric_limits<double>::quiet_NaN()};
  const symmetric_eigen two {matrix<double> {{2.0, nan}, {0.0, 3.0}}, matrix<double> {{2.0, nan}, {0.0, 1.0}}};
  EXPECT(approx_equal(two.values(), vector<double> {1.0, 3.0}, 1e-15));
  EXPECT(std::abs(std::abs(two.vectors()(0, 0)) - std::sqrt(0.5)) < 1e-15 && two.vectors()(1, 0) == 0.0);
         EXPECT(std::abs(std::abs(two.vectors()(1, 1)) - 1.0) < 1e-15 && two.vectors()(0, 1) == 0.0);
                const matrix<double> a         {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 4.0}};
                const matrix<double> identity  {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                EXPECT(approx_equal(symmetric_eigen(a, identity).values(), symmetric_eigen {a}.values(), 1e-14));
  const numerical::hermitian_eigen complex_two {matrix<c> {{c {2.0, 5.0}, c {nan}}, {c {}, c {3.0}}},
                                                matrix<c> {{c {2.0}, c {nan}}, {c {}, c {1.0, -9.0}}}};
  EXPECT(approx_equal(complex_two.values(), vector<double> {1.0, 3.0}, 1e-15));
  // A's diagonal's imaginary part is not read, B coupling the rows: L⁻¹ would carry it off the diagonal.
  const matrix<c> coupled {{c {4.0}, c {}}, {c {1.0, 2.0}, c {3.0}}};
  const matrix<c> clean   {{c {2.0}, c {}}, {c {0.5, -1.0}, c {-1.0}}};
  const matrix<c> noisy   {{c {2.0, 6.0}, c {}}, {c {0.5, -1.0}, c {-1.0, -3.0}}};
  EXPECT(approx_equal(numerical::hermitian_eigen(noisy, coupled).values(), numerical::hermitian_eigen(clean, coupled).values(), 1e-14));
  EXPECT((symmetric_eigen {matrix<double> {0, 0, {}}, matrix<double> {0, 0, {}}}.values().size() == 0));
  EXPECT_THROWS((symmetric_eigen {a, matrix<double> {{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}}}),
                numerical::not_positive_definite_error);
  EXPECT_THROWS((symmetric_eigen {a, matrix<double> {{1.0, 0.0}, {0.0, 1.0}}}), numerical::dimension_error);
  EXPECT_THROWS((symmetric_eigen {a, matrix<double> {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}}), numerical::dimension_error);
  EXPECT_THROWS((symmetric_eigen {matrix<double> {{1.0, 2.0}}, matrix<double> {{1.0, 2.0}}}), numerical::dimension_error);
  EXPECT_THROWS((symmetric_eigen {matrix<double> {{1.0, 0.0}, {nan, 1.0}}, matrix<double> {{1.0, 0.0}, {0.0, 1.0}}}),
                numerical::non_finite_error);
  EXPECT_THROWS((numerical::hermitian_eigen {matrix<c> {{c {1.0}}}, matrix<c> {{c {1.0}}}, eigen_method::jacobi}),
                std::invalid_argument);
}

TEST(svd_reconstructs_with_orthonormal_factors)
{
  const matrix<double> a        {{1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}}; // 3×2, full column rank
  const matrix<double> identity {{1.0, 0.0}, {0.0, 1.0}};
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition s {a, method};
    EXPECT(approx_equal(s.vh(), transpose(s.v())));           // Vᴴ is Vᵀ for a real A
    EXPECT(approx_equal(reconstruct(s), a));                  // U Σ Vᵀ == A
    EXPECT(approx_equal(transpose(s.v()) * s.v(), identity)); // Vᵀ V == I
    EXPECT(approx_equal(transpose(s.u()) * s.u(), identity)); // Uᵀ U == I (full rank)
    EXPECT(s.singular_values()[0] >= s.singular_values()[1]); // descending
  }
}

TEST(svd_handles_a_rank_deficient_matrix)
{
  const matrix<double> a   {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}; // column 2 = 2 × column 1, rank 1
  const matrix<double> one {{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition s {a, method};
    EXPECT(approx_equal(reconstruct(s), a));         // reconstruction holds despite a zero σ
    EXPECT(std::abs(s.singular_values()[1]) < 1e-9); // the second singular value is ~0
    EXPECT(orthonormality_error(s.u()) < 1e-14);     // and U is still orthonormal
    // An exactly zero σ leaves no column of AV to normalise: U is completed to an orthonormal basis.
    const svd_decomposition z {one, method};
    EXPECT(approx_equal(z.singular_values(), vector<double> {1.0, 0.0, 0.0}));
    EXPECT(orthonormality_error(z.u()) < 1e-14);
    EXPECT(orthonormality_error(z.v()) < 1e-14);
  }
}

namespace {
  // The singular values of [[0, 0], [1, 1]], alone or as the top of an identity of order n (n − 1 ones then), and of
  // its complex form [[0, 0], [1, i]]: √2 and an exact 0, as LAPACK's dlarfg reflectors leave them (its first
  // reflection exact: w = (1, 1), τ = 1, where a unit reflector held 1/√2, rounded, and left 1.3e-16 for the 0).
  template <typename T>
  bool exact_zero_as_lapack(std::size_t n,
                            const T&    corner)
  {
    std::vector<T> entries(n * n, T {});
    for (std::size_t i {2}; i < n; ++i) {
      entries[(i * n) + i] = T {1.0};
    }
    entries[n]     = T {1.0};
    entries[n + 1] = corner;
    const matrix<T>                 a      {n, n, entries};
    const numerical::vector<double> alone  {numerical::singular_values(a)};
    const svd_decomposition<T>      s      {a};
    const bool                      values {alone[0] == std::numbers::sqrt2 && alone[n - 1] == 0.0};
    return values && s.singular_values()[0] == std::numbers::sqrt2 && s.singular_values()[n - 1] == 0.0;
  }
} // namespace

// An exactly rank-deficient matrix keeps the exact zero LAPACK keeps (Julia's cond(·, 2) of [0 0; 1 1] is Inf), by
// the unblocked reduction and past its crossover by the blocked one, real and complex.
TEST(singular_values_keep_the_exact_zero_lapack_keeps)
{
  for (const std::size_t n : {std::size_t {2}, std::size_t {5}, std::size_t {130}}) {
    EXPECT(exact_zero_as_lapack<double>(n, 1.0));
    EXPECT(exact_zero_as_lapack<std::complex<double>>(n, std::complex<double> {0.0, 1.0}));
  }
}

// Neither method squares the condition, as a decomposition of AᵀA did (it returned 9.7e-9 and 0 for the
// last two): a diagonal with σ from 1 down to 1e-12, its rows and columns permuted, comes back exactly.
TEST(svd_keeps_small_singular_values)
{
  const matrix<double>      a    {{0.0, 0.0, 1e-8, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1e-12}, {0.0, 1e-4, 0.0, 0.0}};
  const std::vector<double> want {1.0, 1e-4, 1e-8, 1e-12};
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition s {a, method};
    for (std::size_t i {0}; i < want.size(); ++i) {
      EXPECT(std::abs((s.singular_values()[i] / want[i]) - 1.0) < 1e-14);
    }
    const svd_decomposition h {hilbert(12), method};
    EXPECT(orthonormality_error(h.u()) < 1e-13);
    EXPECT(orthonormality_error(h.v()) < 1e-13);
    EXPECT(approx_equal(reconstruct(h), hilbert(12), 1e-14));
  }
}

// A complex matrix past the bidiagonal reduction's crossover is reduced by panels, its bidiagonal turned real by unit
// phases on its rows and columns: A = U Σ Vᴴ with U and V unitary, the singular values those of the unblocked
// reduction's bidiagonal, and the same on one thread as on all (past 256 rows the steps share theirs on x86-64).
TEST(a_complex_matrix_past_the_crossover_is_reduced_by_panels)
{
  using c = std::complex<double>;
  std::uint64_t state {11};
  for (const std::size_t n : {numerical::detail::bidiagonal_crossover + 3, std::size_t {300}}) {
    std::vector<c> entries(n * n);
    for (c& entry : entries) {
      state                   = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      const double re {(static_cast<double>(state >> 11U) * 0x1.0p-52) - 0.5};
      state                   = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      entry                   = c {re, (static_cast<double>(state >> 11U) * 0x1.0p-52) - 0.5};
    }
    const matrix<c>         a {n, n, entries};
    const svd_decomposition s {a, numerical::svd_method::bidiagonal_qr};
    EXPECT(approx_equal(reconstruct(s), a, 1e-12));
    EXPECT(orthonormality_error(s.u()) < 1e-13);
    EXPECT(orthonormality_error(s.v()) < 1e-13);
    numerical::buffer<c>      b(entries.begin(), entries.end());
    numerical::buffer<c>      none;
    numerical::buffer<c>      none_too;
    numerical::buffer<double> d(n);
    numerical::buffer<double> e(n);
    numerical::detail::bidiagonalize_unblocked(b, n, d, e, none, none_too, false);
    numerical::detail::bidiagonal_qr(d, e, none, none_too, n, 30 * n);
    const vector<double> values {numerical::singular_values(a)};
    double               gap    {0.0};
    for (std::size_t k {0}; k < n; ++k) {
      gap = std::max(gap, std::abs(values[k] - d[k]));
    }
    EXPECT(gap < 1e-12 * d[0]);
    numerical::set_max_threads(1);
    const vector<double> alone {numerical::singular_values(a)};
    numerical::set_max_threads(0);
    EXPECT(values == alone);
  }
}

// A matrix under 1.25 times as tall (or wide) as it is wide: its singular values from its own bidiagonal, where a QR
// factorisation came first; within a few units in the last place of the values through its R, real and complex, tall
// and wide, the same on one thread.
TEST(singular_values_of_a_nearly_square_matrix_from_its_own_bidiagonal)
{
  using c = std::complex<double>;
  std::uint64_t state {0x9e3779b97f4a7c15ULL};
  const auto    draw  = [&state] {
                          state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
                          return (static_cast<double>(state >> 11U) * 0x1.0p-52) - 0.5;
                        };
  const auto agrees = [](const vector<double>& values, numerical::buffer<double> through_r) {
                        double gap {0.0};
                        for (std::size_t k {0}; k < values.size(); ++k) {
                          gap = std::max(gap, std::abs(values[k] - through_r[k]));
                        }
                        return values.size() == through_r.size() && gap < 16.0 * std::numeric_limits<double>::epsilon() * through_r[0];
                      };
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {6, 5}, {5, 6}, {40, 39}, {39, 40}, {50, 41}}) {
    std::vector<double> real_entries(rows * cols);
    std::vector<c>      complex_entries(rows * cols);
    for (std::size_t i {0}; i < rows * cols; ++i) {
      real_entries[i]    = draw();
      complex_entries[i] = c {draw(), draw()};
    }
    const matrix<double>      a    {rows, cols, real_entries};
    const matrix<c>           z    {rows, cols, complex_entries};
    const matrix<double>      at   {rows >= cols ? a : numerical::detail::adjoint(a)};
    const matrix<c>           zt   {rows >= cols ? z : numerical::detail::adjoint(z)};
    const std::size_t         tall {std::max(rows, cols)};
    const std::size_t         n    {std::min(rows, cols)};
    numerical::buffer<double> real_copy(at.begin(), at.end());
    numerical::buffer<c>      complex_copy(zt.begin(), zt.end());
    const vector<double>      values         {numerical::singular_values(a)};
    const vector<double>      complex_values {numerical::singular_values(z)};
    EXPECT(agrees(values, numerical::detail::square_singular_values(numerical::detail::householder_reflect(std::move(real_copy), tall, n, false).r, n)));
    EXPECT(agrees(complex_values,
                  numerical::detail::square_singular_values(numerical::detail::householder_reflect(std::move(complex_copy), tall, n, false).r, n)));
    numerical::set_max_threads(1);
    EXPECT(numerical::singular_values(a) == values);
    EXPECT(numerical::singular_values(z) == complex_values);
    numerical::set_max_threads(0);
  }
}

// A wide or complex matrix decomposes too: U is m × k and V n × k with k = min(m, n), and A = U Σ Vᴴ.
TEST(svd_of_a_wide_and_of_a_complex_matrix)
{
  const matrix<double> wide {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  using c = std::complex<double>;
  const matrix<c> z         {{c {1.0, 1.0}, c {2.0, 0.0}, c {0.0, 1.0}}, {c {0.0, -1.0}, c {1.0, 0.0}, c {3.0, 2.0}},
    {c {2.0, 0.0}, c {0.0, -2.0}, c {1.0, 1.0}}, {c {1.0, 0.0}, c {1.0, 0.0}, c {1.0, 0.0}}};
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition w {wide, method};
    EXPECT(w.u().rows() == 2 && w.u().cols() == 2 && w.v().rows() == 3 && w.v().cols() == 2);
    EXPECT(approx_equal(reconstruct(w), wide));
    const svd_decomposition s {z, method};
    EXPECT(approx_equal(reconstruct(s), z, 1e-13));
    EXPECT(orthonormality_error(s.u()) < 1e-14);
    EXPECT(orthonormality_error(s.v()) < 1e-14);
  }
}

namespace {

  //! \brief Runs the bidiagonal QR on (d, e) of order n and checks B = U Σ Vᵀ, Σ descending and non-negative.
  bool bidiagonal_qr_reconstructs(numerical::buffer<double> d,
                                  numerical::buffer<double> e)
  {
    const std::size_t   n {d.size()};
    std::vector<double> b(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      b[(i * n) + i] = d[i];
      if (i + 1 < n) {
        b[(i * n) + i + 1] = e[i];
      }
    }
    numerical::buffer<double> ut(n * n, 0.0);
    numerical::buffer<double> vt(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      ut[(i * n) + i] = 1.0;
      vt[(i * n) + i] = 1.0;
    }
    numerical::detail::bidiagonal_qr(d, e, ut, vt, n, 30 * n);
    bool ok {true};
    for (std::size_t i {0}; i < n; ++i) {
      ok = ok && d[i] >= 0.0 && (i == 0 || d[i - 1] >= d[i]);
      for (std::size_t j {0}; j < n; ++j) {
        double sum {0.0};
        for (std::size_t k {0}; k < n; ++k) {
          sum += ut[(k * n) + i] * d[k] * vt[(k * n) + j];
        }
        ok = ok && std::abs(sum - b[(i * n) + j]) < 1e-14;
      }
    }
    return ok;
  }
} // namespace

// The shift is what makes the iteration converge in about two steps per singular value: twenty bidiagonals
// of order 20 take 840 steps in all. A shift half as large takes 999, none 1070; the bound of 900 keeps the
// shift honest, which the answers alone cannot (every shift converges to the same values).
TEST(bidiagonal_qr_converges_in_about_two_steps_per_value)
{
  const auto least_steps = [](const std::vector<double>& d0, const std::vector<double>& e0) {
                             const std::size_t n {d0.size()};
                             for (std::size_t bound {0};; ++bound) {
                               numerical::buffer<double> d(d0.begin(), d0.end());
                               numerical::buffer<double> e(e0.begin(), e0.end());
                               numerical::buffer<double> ut(n * n, 0.0);
                               numerical::buffer<double> vt(n * n, 0.0);
                               try {
                                 numerical::detail::bidiagonal_qr(d, e, ut, vt, n, bound);
                                 return bound;
                               }
                               catch (const numerical::convergence_error&) { // the bound was short: one more step
                               }
                             }
                           };
  std::size_t total {0};
  for (std::size_t t {0}; t < 20; ++t) {
    std::vector<double> d(20);
    std::vector<double> e(20, 0.0);
    for (std::size_t i {0}; i < 20; ++i) {
      d[i] = std::sin(1.0 + static_cast<double>(i) + (31.0 * static_cast<double>(t)));
      if (i + 1 < 20) {
        e[i] = std::cos(2.0 + (3.0 * static_cast<double>(i)) + (17.0 * static_cast<double>(t)));
      }
    }
    total += least_steps(d, e);
  }
  EXPECT(total <= 900U);
}

// A bidiagonal graded up, each diagonal entry 2²⁶ times the one above it: the bulge chased from the top never brought
// its small entries down (a convergence_error from every method but Jacobi), from its larger end the iteration
// converges. Graded down, the same. U Σ Vᵀ = A with U and V orthonormal either way.
TEST(svd_converges_on_a_bidiagonal_graded_either_way)
{
  constexpr std::size_t n {17};
  for (const bool up : {true, false}) {
    std::vector<double> entries(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      const int place {static_cast<int>(up ? n - 1 - i : i)};
      entries[(i * n) + i] = std::ldexp(1.0, -26 * place);
      if (i + 1 < n) {
        entries[(i * n) + i + 1] = std::ldexp(1.0, (-26 * place) + (up ? 13 : -13));
      }
    }
    const matrix<double> a {n, n, entries};
    for (const numerical::svd_method method : svd_methods) {
      const svd_decomposition s {a, method};
      EXPECT(approx_equal(reconstruct(s), a, 1e-15));
      EXPECT(orthonormality_error(s.u()) < 1e-14);
      EXPECT(orthonormality_error(s.v()) < 1e-14);
      EXPECT(std::abs((s.singular_values()[n - 1] / 5.9091062713565978771e-126) - 1.0) < 1e-12);
    }
  }
}

// The bidiagonal of a 12 × 12 with entries from 1e-240 to 1e263 (scaled.py, seed 473287463 case 224), as svd reduces
// it: a block of 1e-257 beside two of 1e-283, where the first QR step's rotation met two entries underflowed to zero
// and divided by their zero length (0 / 0): NaNs, and a convergence_error once the steps ran out, from svd and lstsq.
// The rotation of (0, 0) is the identity, as LAPACK's dlartg makes it: the iteration converges, its six values above
// the smallest doubles LAPACK's dbdsqr's (the reference LAPACK 3.12) to 1e-14, B = U Σ Vᵀ, U and V orthonormal.
TEST(bidiagonal_qr_rotates_entries_underflowed_together)
{
  const auto zero              {numerical::detail::rotation_to_zero(0.0, 0.0)};
  EXPECT(zero.cs == 1.0 && zero.sn == 0.0 && zero.r == 0.0);
  const auto three_four        {numerical::detail::rotation_to_zero(3.0, 4.0)};
  EXPECT(three_four.cs == 0.6 && three_four.sn == 0.8 && three_four.r == 5.0);
  const std::vector<double> d0 {0.0024121084314436651,   2.1600982765627205e-11,  2.6317865046730978e-68,
                                1.3158850957045991e-257, 1.4165188062909639e-283, 7.2126628431374339e-284,
                                2.5520597553516062e-304, 0.0, 0.0, 0.0, 0.0, 0.0};
  const std::vector<double> e0 {1.1572702062812135,      1.4254579479560417e-39,  1.101518350074871e-102,
                                3.3487214602776287e-273, 7.0345707516678382e-284, 7.2554334757511001e-289,
                                3.7039590695517427e-300, 0.0, 0.0, 0.0, 0.0, 0.0};
  const std::array<double, 6> lapack {1.1572727200678532,      4.5023019857742541e-14,  2.6317865046730978e-68,
                                      1.3158850957045991e-257, 1.6198022110930585e-283, 6.307481550164192e-284};
  EXPECT(bidiagonal_qr_reconstructs(numerical::buffer<double>(d0.begin(), d0.end()), numerical::buffer<double>(e0.begin(), e0.end())));
  const std::size_t         n {d0.size()};
  numerical::buffer<double> d(d0.begin(), d0.end());
  numerical::buffer<double> e(e0.begin(), e0.end());
  numerical::buffer<double> ut(n * n, 0.0);
  numerical::buffer<double> vt(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    ut[(i * n) + i] = 1.0;
    vt[(i * n) + i] = 1.0;
  }
  numerical::detail::bidiagonal_qr(d, e, ut, vt, n, numerical::detail::svd_qr_steps_per_value * n);
  for (std::size_t k {0}; k < lapack.size(); ++k) {
    EXPECT(std::abs((d[k] / lapack[k]) - 1.0) < 1e-14);
  }
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      double u_dot {0.0};
      double v_dot {0.0};
      for (std::size_t k {0}; k < n; ++k) {
        u_dot += ut[(i * n) + k] * ut[(j * n) + k];
        v_dot += vt[(i * n) + k] * vt[(j * n) + k];
      }
      EXPECT(std::abs(u_dot - (i == j ? 1.0 : 0.0)) < 1e-14 && std::abs(v_dot - (i == j ? 1.0 : 0.0)) < 1e-14);
    }
  }
}

// The deflations of the bidiagonal iteration each have a bidiagonal that reaches them: a zero at the end of
// the block (chased up from two rows away), a zero inside it (the block splits), a negative entry (its sign
// moves into V), an order to restore, and the two ways the shift's `b` vanishes. A matrix with no column
// has no singular value, by either method.
TEST(bidiagonal_qr_deflates_and_bounds_its_steps)
{
  EXPECT(bidiagonal_qr_reconstructs({-3.0}, {0.0}));
  EXPECT(bidiagonal_qr_reconstructs({1.0, 2.0, 0.0}, {1.0, 1.0, 0.0}));
  EXPECT(bidiagonal_qr_reconstructs({1.0, 0.0, 2.0}, {1.0, 1.0, 0.0}));
  EXPECT(bidiagonal_qr_reconstructs({1.0, 3.0, -2.0, 4.0}, {0.0, 0.0, 0.0, 0.0}));
  {
    // A chain falling by 1e-8 per entry: no link is negligible next to its neighbours, yet at its tail the
    // shift's terms underflow to zero together.
    numerical::buffer<double> chain_d(13, 0.0);
    numerical::buffer<double> chain_e(13, 0.0);
    for (std::size_t i {0}; i < 13; ++i) {
      chain_d[i] = std::pow(1e-8, static_cast<double>(2 * i));
      if (i + 1 < 13) {
        chain_e[i] = std::pow(1e-8, static_cast<double>((2 * i) + 1));
      }
    }
    EXPECT(bidiagonal_qr_reconstructs(chain_d, chain_e));
  }
  EXPECT(bidiagonal_qr_reconstructs({8.0, 3.0, 5.0}, {1.0, 4.0, 0.0}));          // b = 0 exactly, c is not
  numerical::buffer<double> d {2.0, 3.0, 4.0};
  numerical::buffer<double> e {1.0, -1.0, 0.0};
  numerical::buffer<double> ut(9, 0.0);
  numerical::buffer<double> vt(9, 0.0);
  EXPECT_THROWS(numerical::detail::bidiagonal_qr(d, e, ut, vt, 3, 0), numerical::convergence_error);
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition none {matrix<double> {3, 0, {}}, method};
    EXPECT(none.singular_values().size() == 0 && none.u().rows() == 3 && none.u().cols() == 0);
  }
}

// Jacobi's sweeps are bounded: one sweep does not orthogonalise a dense 3 × 3, which is then an error.
TEST(one_sided_jacobi_reports_a_sweep_bound_reached)
{
  numerical::buffer<double> w {4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0};
  numerical::buffer<double> v {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  EXPECT_THROWS(numerical::detail::one_sided_jacobi(w, v, 3, 1), numerical::convergence_error);
}

// Jacobi converges quadratically when each rotation takes the smaller angle: this dense 8 × 8 orthogonalises
// in 9 sweeps under clang and GCC, at -O0 and -O3, and in 11 to 16 with the larger angle.
TEST(one_sided_jacobi_converges_in_few_sweeps)
{
  const std::size_t         n               {8};
  numerical::buffer<double> w(n * n, double {});
  numerical::buffer<double> v(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    v[(i * n) + i] = 1.0;
    for (std::size_t j {0}; j < n; ++j) {
      w[(i * n) + j] = std::sin(1.0 + (0.7 * static_cast<double>(i)) + (1.3 * static_cast<double>(j * j)));
    }
  }
  numerical::detail::one_sided_jacobi(w, v, n, 10);
}

// slogdet, matrix_rank and pinv as numpy.linalg gives them: a determinant whose product underflows keeps
// its logarithm, a rank-deficient matrix its rank, and the pseudo-inverse satisfies A A⁺ A = A.
TEST(log_determinant_rank_and_pseudo_inverse)
{
  const std::size_t   n {200};
  std::vector<double> scaled(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    scaled[(i * n) + i] = 1e-2;
  }
  const matrix<double> small {n, n, scaled};
  EXPECT(determinant(small) == 0.0); // 1e-400 underflows
  const auto [sign, logarithm] {lu_decomposition<double> {small}.log_determinant()};
  EXPECT(sign == 1.0 && std::abs(logarithm - (200.0 * std::log(1e-2))) < 1e-9);
  const auto [negative, log_two] {lu_decomposition<double> {matrix<double> {{0.0, 2.0}, {1.0, 0.0}}}.log_determinant()};
  EXPECT(negative == -1.0 && std::abs(log_two - std::log(2.0)) < 1e-15);
  const auto [zero, minus_infinity] {lu_decomposition<double> {matrix<double> {{1.0, 2.0}, {2.0, 4.0}}}.log_determinant()};
  EXPECT(zero == 0.0 && minus_infinity == -std::numeric_limits<double>::infinity());
  using c = std::complex<double>;
  const auto [phase, log_magnitude] {lu_decomposition<c> {matrix<c> {{c {0.0, 2.0}}}}.log_determinant()};
  EXPECT(std::abs(phase - c {0.0, 1.0}) < 1e-15 && std::abs(log_magnitude - std::log(2.0)) < 1e-15);

  const matrix<double> rank_one {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};
  EXPECT_EQ(numerical::matrix_rank(rank_one), 1U);
  EXPECT_EQ(numerical::matrix_rank(hilbert(8)), 8U);
  EXPECT_EQ(numerical::matrix_rank(matrix<double> {{0.0, 0.0}, {0.0, 0.0}}), 0U);
  for (const matrix<double>& a : {rank_one, hilbert(6), matrix<double> {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}}}) {
    const matrix<double> plus {numerical::pinv(a)};
    EXPECT(plus.rows() == a.cols() && plus.cols() == a.rows());
    EXPECT(approx_equal(a * plus * a, a, 1e-9));
    double largest {0.0}; // A⁺ of an ill-conditioned A is large: its rounding scales with it
    for (std::size_t i {0}; i < plus.rows(); ++i) {
      for (std::size_t j {0}; j < plus.cols(); ++j) {
        largest = std::max(largest, std::abs(plus(i, j)));
      }
    }
    EXPECT(approx_equal(plus * a * plus, plus, 1e-9 * largest));
  }
  const matrix<c> z {{c {1.0, 1.0}, c {0.0, 2.0}}, {c {2.0, 0.0}, c {1.0, -1.0}}};
  EXPECT(approx_equal(numerical::pinv(z), numerical::inverse(z)));
}

// A phase is of unit modulus at any magnitude a scalar holds, and 1 at zero: in float the factor that rescues a
// subnormal once overflowed to infinity, and zero times it was NaN.
TEST(the_phase_of_a_scalar_is_of_unit_modulus_in_every_precision)
{
  using numerical::detail::phase_of;
  using cf = std::complex<float>;
  EXPECT(phase_of(0.0F) == 1.0F && phase_of(cf {}) == cf {1.0F});
  EXPECT(phase_of(0.0) == 1.0 && phase_of(std::complex<double> {}) == std::complex<double> {1.0});
  const float tiny {std::numeric_limits<float>::denorm_min() * 7.0F};
  EXPECT(phase_of(-tiny) == -1.0F);
  EXPECT(std::abs(std::abs(phase_of(cf {tiny, tiny})) - 1.0F) < 4.0F * std::numeric_limits<float>::epsilon());
  EXPECT(std::abs(std::abs(phase_of(std::complex<double> {1e-320, -3e-320})) - 1.0) < 4.0 * std::numeric_limits<double>::epsilon());
}

// A cutoff is NumPy's by default (the largest singular value times ε times the larger dimension), relative to the
// largest as rcond and rtol, or absolute as tol; a singular value at or under it counts as zero in the rank, the
// pseudo-inverse and the least-squares solution, on the QR's road as on the decomposition's.
TEST(rank_pseudo_inverse_and_lstsq_take_numpys_cutoffs)
{
  using numerical::rank_cutoff;
  const matrix<double> d {diagonal_matrix(vector<double> {1.0, 1e-3, 1e-9, 0.0})};
  EXPECT_EQ(numerical::matrix_rank(d), 3U);
  EXPECT_EQ(numerical::matrix_rank(d, rank_cutoff::relative(1e-6)), 2U);
  EXPECT_EQ(numerical::matrix_rank(d, rank_cutoff::relative(1e-3)), 1U); // at the cutoff counts as zero
  EXPECT_EQ(numerical::matrix_rank(d, rank_cutoff::relative(0.0)), 3U);
  EXPECT_EQ(numerical::matrix_rank(d, rank_cutoff::absolute(1e-9)), 2U);
  EXPECT_EQ(numerical::matrix_rank(d, rank_cutoff::absolute(2.0)), 0U);
  EXPECT_THROWS(static_cast<void>(rank_cutoff::relative(-1e-3)), std::invalid_argument);
  EXPECT_THROWS(static_cast<void>(rank_cutoff::absolute(std::numeric_limits<double>::quiet_NaN())), std::invalid_argument);
  EXPECT(approx_equal(numerical::pinv(d, rank_cutoff::relative(1e-6)), diagonal_matrix(vector<double> {1.0, 1e3, 0.0, 0.0})));
  const vector<double> ones                           {1.0, 1.0, 1.0, 1.0};
  EXPECT(approx_equal(numerical::lstsq(d, ones, rank_cutoff::relative(1e-6)), vector<double> {1.0, 1e3, 0.0, 0.0}));
  const numerical::least_squares_solution<double> cut {
    numerical::least_squares(d, matrix<double> {4, 1, std::vector<double>(4, 1.0)}, rank_cutoff::relative(1e-6))};
  EXPECT_EQ(cut.rank, 2U);
  // Tall and full-rank: the QR's road, which must still drop what the cutoff drops, at any scale.
  const matrix<double> tall {{2.0, 0.0}, {0.0, 1e-3}, {0.0, 0.0}};
  EXPECT(approx_equal(numerical::lstsq(tall, vector<double> {2.0, 1.0, 5.0}), vector<double> {1.0, 1e3}));
  EXPECT(approx_equal(numerical::lstsq(tall, vector<double> {2.0, 1.0, 5.0}, rank_cutoff::absolute(1e-2)),
                      vector<double> {1.0, 0.0}));
  const matrix<double> huge {{1e300, 0.0}, {0.0, 1e297}, {0.0, 0.0}};
  EXPECT(approx_equal(numerical::lstsq(huge, vector<double> {1e300, 1e297, 0.0}, rank_cutoff::absolute(1e298)),
                      vector<double> {1.0, 0.0}));
  EXPECT(approx_equal(numerical::lstsq(huge, vector<double> {1e300, 1e297, 0.0}, rank_cutoff::absolute(1e296)),
                      vector<double> {1.0, 1.0}));
  // Tiny: unscaled, the cutoff would look negligible beside the scaled values, and the QR's road keep what it drops.
  const matrix<double> tiny {{1e-300, 0.0}, {0.0, 1e-303}, {0.0, 0.0}};
  EXPECT(approx_equal(numerical::lstsq(tiny, vector<double> {1e-300, 1e-303, 0.0}, rank_cutoff::absolute(1e-302)),
                      vector<double> {1.0, 0.0}));
  EXPECT(approx_equal(numerical::lstsq(tiny, vector<double> {1e-300, 1e-303, 0.0}, rank_cutoff::absolute(1e-304)),
                      vector<double> {1.0, 1.0}));
  const numerical::least_squares_solution<double> full {
    numerical::least_squares(tall, matrix<double> {{2.0}, {1.0}, {5.0}}, rank_cutoff::relative(1e-6))};
  EXPECT(full.rank == 2U && full.residuals.size() == 1U && std::abs(full.residuals[0] - 25.0) < 1e-9);
}

// hermitian, as NumPy's: the rank from the eigenvalues' magnitudes and the pseudo-inverse from the eigendecomposition,
// the lower triangle alone read (what lies above it, a NaN even, is not looked at); square or refused.
TEST(rank_and_pseudo_inverse_of_a_hermitian_matrix_read_its_lower_triangle)
{
  const double         nan {std::numeric_limits<double>::quiet_NaN()};
  const matrix<double> s   {{2.0, 1.0, 0.0}, {1.0, -3.0, 0.0}, {0.0, 0.0, 0.0}}; // indefinite, rank 2
  const matrix<double> low {{2.0, 99.0, nan}, {1.0, -3.0, 7.0}, {0.0, 0.0, 0.0}};
  EXPECT_EQ(numerical::matrix_rank(low, {}, true), 2U);
  EXPECT(approx_equal(numerical::pinv(low, {}, true), numerical::pinv(s), 1e-12));
  EXPECT_EQ(numerical::matrix_rank(s, numerical::rank_cutoff::absolute(2.5), true), 1U); // |−3.2| kept, 2.2 not
  using c = std::complex<double>;
  const matrix<c> z      {{c {2.0, 0.0}, c {1.0, 1.0}}, {c {1.0, -1.0}, c {3.0, 0.0}}};
  const matrix<c> z_low  {{c {2.0, 5.0}, c {nan, 0.0}}, {c {1.0, -1.0}, c {3.0, 0.0}}};  // the diagonal's real part
  EXPECT(approx_equal(numerical::pinv(z_low, {}, true), numerical::inverse(z), 1e-12));
  EXPECT_EQ(numerical::matrix_rank(z_low, {}, true), 2U);
  const matrix<double> wide {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EXPECT_THROWS(static_cast<void>(numerical::pinv(wide, {}, true)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::matrix_rank(wide, {}, true)), numerical::dimension_error);
  const matrix<double> nan_below {{1.0, 0.0}, {nan, 1.0}};
  EXPECT_THROWS(static_cast<void>(numerical::pinv(nan_below, {}, true)), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::matrix_rank(nan_below, {}, true)), numerical::non_finite_error);
}

// lstsq is NumPy's: the least-squares solution of a full-rank tall system, accurate on a Vandermonde
// fit (modified Gram–Schmidt left a coefficient error of 0.6 at degree 11), and the minimum-norm one
// of a rank-deficient or wide system.
// A matrix right-hand side is one system per column, from one factorisation: each column of the answer is the
// vector solve of that column.
// A rank-deficient system's least squares, several right-hand sides at once (the singular value decomposition's
// coefficients and solution through the matrix product): pinv(a)·b, real and complex; a zero matrix's, zeros.
TEST(a_rank_deficient_lstsq_of_several_right_hand_sides_is_the_pseudo_inverse_times_them)
{
  const matrix<double> a {{1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}}; // rank 2: column 3 = 1 + 2
  const matrix<double> b {{1.0, 0.0, 2.0}, {0.0, 1.0, -1.0}, {3.0, 1.0, 0.0}, {1.0, 2.0, 1.0}};
  EXPECT(approx_equal(numerical::lstsq(a, b), numerical::pinv(a) * b, 1e-12));
  using C = std::complex<double>;
  const matrix<C> z         {{C {1.0, 1.0}, C {2.0, 2.0}}, {C {0.0, 1.0}, C {0.0, 2.0}}, {C {1.0, 0.0}, C {2.0, 0.0}}}; // rank 1
  const matrix<C> w         {{C {1.0, 0.0}, C {0.0, 1.0}}, {C {2.0, -1.0}, C {1.0, 1.0}}, {C {0.5, 0.0}, C {-1.0, 0.0}}};
  EXPECT(approx_equal(numerical::lstsq(z, w), numerical::pinv(z) * w, 1e-12));
  const matrix<double> none {numerical::lstsq(matrix<double> {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}, b)};
  EXPECT(none.rows() == 2 && none.cols() == 3 && std::ranges::all_of(none, [](double v) { return v == 0.0; }));
}

TEST(solve_and_lstsq_take_one_right_hand_side_per_column)
{
  const matrix<double> a   {{3.0, 1.0}, {1.0, 2.0}};
  const matrix<double> rhs {{9.0, 1.0}, {8.0, 0.0}};
  const matrix<double> x   {numerical::solve(a, rhs)};
  EXPECT(approx_equal(a * x, rhs));
  EXPECT(approx_equal(vector<double> {x(0, 1), x(1, 1)}, numerical::solve(a, vector<double> {1.0, 0.0})));
  EXPECT_THROWS(numerical::solve(a, matrix<double> {{1.0}, {2.0}, {3.0}}), numerical::dimension_error);
  const matrix<double> wide {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  const matrix<double> y    {numerical::lstsq(wide, rhs)};
  EXPECT(y.rows() == 3 && y.cols() == 2);
  EXPECT(approx_equal(wide * y, rhs));
  EXPECT(approx_equal(vector<double> {y(0, 0), y(1, 0), y(2, 0)}, numerical::lstsq(wide, vector<double> {9.0, 8.0})));
  EXPECT_THROWS(numerical::lstsq(wide, matrix<double> {{1.0}, {2.0}, {3.0}}), numerical::dimension_error);
}

TEST(lstsq_is_the_minimum_norm_least_squares_solution)
{
  const std::size_t   rows   {50};
  const std::size_t   degree {11};
  std::vector<double> entries(rows * (degree + 1));
  std::vector<double> coefficients(degree + 1);
  std::vector<double> b(rows, 0.0);
  for (std::size_t k {0}; k <= degree; ++k) {
    coefficients[k] = static_cast<double>(k % 3) - 1.0 + (0.1 * static_cast<double>(k));
  }
  for (std::size_t i {0}; i < rows; ++i) {
    const double x     {-1.0 + (2.0 * static_cast<double>(i) / static_cast<double>(rows - 1))};
    double       power {1.0};
    for (std::size_t k {0}; k <= degree; ++k) {
      entries[(i * (degree + 1)) + k] = power;
      b[i]                           += coefficients[k] * power;
      power                          *= x;
    }
  }
  const vector<double> fit {numerical::lstsq(matrix<double> {rows, degree + 1, entries}, vector<double> {b})};
  for (std::size_t k {0}; k <= degree; ++k) {
    EXPECT(std::abs(fit[k] - coefficients[k]) < 1e-9);
  }
  // Rank 1: every x with x₀ + 2 x₁ = 1 fits exactly; the smallest is (1, 2) / 5.
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}, vector<double> {1.0, 2.0, 3.0}),
                      vector<double> {0.2, 0.4}));
  // Wide: one equation x₀ + x₁ + x₂ = 3, smallest solution (1, 1, 1).
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {{1.0, 1.0, 1.0}}, vector<double> {3.0}), vector<double> {1.0, 1.0, 1.0}));
  using c = std::complex<double>;
  const matrix<c> square {{c {1.0, 1.0}, c {2.0, 0.0}}, {c {0.0, 1.0}, c {1.0, 0.0}}};
  const vector<c> rhs    {c {1.0, 0.0}, c {0.0, 1.0}};
  EXPECT(approx_equal(numerical::lstsq(square, rhs), solve(square, rhs)));
  EXPECT_THROWS(numerical::lstsq(square, vector<c> {c {1.0, 0.0}}), numerical::dimension_error);
  EXPECT_THROWS(numerical::lstsq(matrix<double> {{1.0}}, vector<double> {1.0, 2.0}), numerical::dimension_error);
}

namespace {
  // A deterministic matrix of the given shape, far from rank-deficient.
  template <typename T>
  matrix<T> spread(std::size_t rows,
                   std::size_t cols)
  {
    std::vector<T> entries(rows * cols);
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        const double angle {static_cast<double>((i * 7) + (j * 13) + ((i * j) % 11))};
        if constexpr (std::is_same_v<T, double>) {
          entries[(i * cols) + j] = std::sin(angle) + (i == j ? 3.0 : 0.0);
        }
        else {
          entries[(i * cols) + j] = T {std::sin(angle) + (i == j ? 3.0 : 0.0), std::cos(angle * 0.5)};
        }
      }
    }
    return matrix<T> {rows, cols, std::move(entries)};
  }

  // lstsq against the pseudo-inverse (from the SVD): the same solution, to rounding.
  template <typename T>
  bool lstsq_is_pinv_times(const matrix<T>& a)
  {
    std::vector<T> b(a.rows());
    for (std::size_t i {0}; i < a.rows(); ++i) {
      b[i] = T {std::cos(static_cast<double>(i))};
    }
    const vector<T> got  {numerical::lstsq(a, vector<T> {b})};
    const matrix<T> want {numerical::pinv(a) * matrix<T> {a.rows(), 1, b}};
    bool            same {got.size() == a.cols()};
    for (std::size_t j {0}; j < a.cols(); ++j) {
      same = same && std::abs(got[j] - want(j, 0)) < 1e-10;
    }
    return same;
  }
} // namespace

// Where a bound on the condition number shows the rank full with room to spare, lstsq answers by one QR (of A, or
// of Aᴴ for a wide A); elsewhere by the SVD: a zero matrix, a scale past a power of two's range, a zero on R's
// diagonal, a bound too near NumPy's rank tolerance.
TEST(lstsq_takes_a_qr_where_the_rank_is_surely_full)
{
  using c = std::complex<double>;
  EXPECT(lstsq_is_pinv_times(spread<double>(150, 100))); // R⁻¹ in two chunks of columns
  EXPECT(lstsq_is_pinv_times(spread<c>(40, 30)));
  EXPECT(lstsq_is_pinv_times(spread<c>(30, 40)));
  EXPECT(lstsq_is_pinv_times(spread<double>(20, 90)));
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {3, 2, std::vector<double>(6, 0.0)}, vector<double> {1.0, 2.0, 3.0}),
                      vector<double> {0.0, 0.0}));
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {{1e-310, 0.0}, {0.0, 2e-310}}, vector<double> {1e-310, 2e-310}),
                      vector<double> {1.0, 1.0}));
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {{1e305, 0.0}, {0.0, 2e305}}, vector<double> {1e305, 2e305}),
                      vector<double> {1.0, 1.0}));
  EXPECT(approx_equal(numerical::lstsq(matrix<double> {{1.0, 0.0}, {0.0, 0.0}, {2.0, 0.0}}, vector<double> {1.0, 1.0, 2.0}),
                      vector<double> {1.0, 0.0}));
  // κ about 4e14: full rank for NumPy, too near its tolerance for the bound; the residual stays small.
  const matrix<double> near {{1.0, 1.0}, {1.0, 1.0 + 1e-14}, {0.0, 0.0}};
  const vector<double> rhs  {2.0, 2.0 + 1e-14, 0.0};
  const vector<double> x    {numerical::lstsq(near, rhs)};
  EXPECT(std::abs((x[0] + x[1]) - 2.0) < 1e-6);
}

// An expiring matrix or decomposition hands its storage over: the same factors as by copy, the source left empty.
TEST(decompositions_take_and_give_their_storage_without_copies)
{
  const matrix<double>            spd   {{4.0, 2.0, 0.0}, {2.0, 5.0, 1.0}, {0.0, 1.0, 3.0}};
  matrix<double>                  spare {spd};
  const numerical::buffer<double> taken {std::move(spare).elements()};
  EXPECT(taken == std::vector<double>(spd.begin(), spd.end()));
  EXPECT(spare.rows() == 0U && spare.cols() == 0U); // NOLINT(bugprone-use-after-move,hicpp-invalid-access-moved): the state a move leaves is the point
  const numerical::tensor<double> moved {matrix<double> {spd}};
  EXPECT(moved == numerical::tensor<double> {spd});
  EXPECT(numerical::cholesky_decomposition<double> {matrix<double> {spd}}.lower() == numerical::cholesky_decomposition<double> {spd}.lower());
  EXPECT(numerical::cholesky(matrix<double> {spd}).lower() == numerical::cholesky(spd).lower());
  EXPECT(numerical::lu_decomposition<double> {matrix<double> {spd}}.inverse() == numerical::inverse(spd));
  EXPECT(numerical::determinant(matrix<double> {spd}) == numerical::determinant(spd));
  EXPECT(numerical::solve(matrix<double> {spd}, vector<double> {1.0, 2.0, 3.0}) == numerical::solve(spd, vector<double> {1.0, 2.0, 3.0}));
  numerical::qr_decomposition<double> qr     {matrix<double> {spd}};
  const matrix<double>                q_copy {qr.q()};
  const matrix<double>                r_copy {qr.r()};
  EXPECT(std::move(qr).q() == q_copy);
  EXPECT(std::move(qr).r() == r_copy); // NOLINT(bugprone-use-after-move,hicpp-invalid-access-moved): q() && leaves R
  numerical::symmetric_eigen eigen   {spd};
  const matrix<double>       vectors {eigen.vectors()};
  EXPECT(std::move(eigen).vectors() == vectors);
  using c = std::complex<double>;
  numerical::hermitian_eigen complex_eigen   {matrix<c> {{c {2.0, 0.0}, c {0.0, 1.0}}, {c {0.0, -1.0}, c {3.0, 0.0}}}};
  const matrix<c>            complex_vectors {complex_eigen.vectors()};
  EXPECT(std::move(complex_eigen).vectors() == complex_vectors);
  numerical::svd_decomposition<double> svd   {spd};
  const matrix<double>                 u     {svd.u()};
  EXPECT(std::move(svd).u() == u);
  EXPECT(svd.v().rows() == 3U); // NOLINT(bugprone-use-after-move,hicpp-invalid-access-moved): u() && leaves V
}

TEST(svd_of_a_tall_matrix)
{
  // Enough columns that the left singular vectors are computed in parallel;
  // reconstruction confirms the threaded result is correct.
  const std::size_t   rows {40};
  const std::size_t   cols {20};
  std::vector<double> data(rows * cols);
  for (std::size_t i {0}; i < data.size(); ++i) {
    data[i] = std::sin(0.1 * static_cast<double>(i)) + 0.5;
  }
  const matrix<double> a {rows, cols, data};
  for (const numerical::svd_method method : svd_methods) {
    const svd_decomposition s {a, method};
    EXPECT(approx_equal(reconstruct(s), a, 1e-7));
  }
}

TEST(eigen_qr_and_svd_do_not_depend_on_the_matrix_scale)
{
  // A sum of squares overflows for entries near 1e155 and underflows to 0 near 1e-155. Each
  // decomposition works at the scale of the matrix, so a scaled matrix gives the scaled answer:
  // eigenvalues and singular values times the scale, a QR whose R carries it, and no spurious
  // "linearly dependent" refusal.
  for (const double scale : {1e-170, 1.0, 1e170, 1e200}) {
    const matrix<double>  a {{2.0 * scale, 1.0 * scale}, {1.0 * scale, 2.0 * scale}};
    const symmetric_eigen e {a};
    EXPECT(std::abs((e.values()[0] / scale) - 1.0) < 1e-12);
    EXPECT(std::abs((e.values()[1] / scale) - 3.0) < 1e-12);
    const auto qr_of_a                          {numerical::qr(a)};
    EXPECT(std::abs((qr_of_a.r()(0, 0) / scale) - std::sqrt(5.0)) < 1e-12);
           const numerical::svd_decomposition d {matrix<double> {{3.0 * scale, 0.0}, {0.0, 4.0 * scale}, {0.0, 0.0}}};
           EXPECT(std::abs((d.singular_values()[0] / scale) - 4.0) < 1e-12);
    EXPECT(std::abs((d.singular_values()[1] / scale) - 3.0) < 1e-12);
  }
}

// The scale past one band of rows: the largest entries in the first rows alone, the rest of order one. The singular
// values are those of the matrix at unit scale, times the scale.
// Rows of scales far apart: the largest entries in the first 32 rows alone, the rest of order one. Divided by the
// largest, the small rows' squares underflow, and one-sided Jacobi judged such a pair by sums of squares of 0 (and past
// a ratio of 1e150 its tangent overflowed to no rotation): it did not converge. Its singular values are the others',
// the large ones at least, whatever the method.
TEST(svd_of_rows_of_scales_far_apart)
{
  const std::size_t   n     {40};
  std::vector<double> unit(n * n, 0.0);
  std::uint64_t       state {7};
  for (double& x : unit) {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    x     = (static_cast<double>(state >> 11U) * 0x1.0p-53) - 0.5;
  }
  for (const double scale : {1e100, 1e150, 1e200, 1e300}) {
    std::vector<double> scaled {unit};
    for (std::size_t e {0}; e < 32 * n; ++e) {
      scaled[e] *= scale;
    }
    std::vector<double> columns {unit}; // the first columns large instead
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n / 2; ++j) {
        columns[(i * n) + j] *= scale;
      }
    }
    const svd_decomposition by_columns     {matrix<double> {n, n, columns}, numerical::svd_method::jacobi};
    bool                    columns_finite {std::isfinite(by_columns.singular_values()[0])};
    for (std::size_t i {0}; i < n; ++i) {
      columns_finite = columns_finite && std::isfinite(by_columns.u()(i, 0)) && std::isfinite(by_columns.v()(i, 0));
    }
    EXPECT(columns_finite);
    const svd_decomposition jacobi {matrix<double> {n, n, scaled}, numerical::svd_method::jacobi};
    const svd_decomposition other  {matrix<double> {n, n, scaled}};
    bool                    same   {true};
    for (std::size_t i {0}; i < 32; ++i) {
      same = same && std::abs((jacobi.singular_values()[i] / other.singular_values()[i]) - 1.0) < 1e-12;
    }
    bool finite {true};
    for (std::size_t i {0}; i < n; ++i) {
      finite = finite && std::isfinite(jacobi.singular_values()[i]) && std::isfinite(jacobi.u()(i, 0)) && std::isfinite(jacobi.v()(i, 0));
    }
    EXPECT(same && finite);
  }
  // Orthonormal factors to rounding while the small rows stay above the subnormals (to a ratio of 1e250), each
  // row reconstructed to its own scale.
  for (const double scale : {1e100, 1e150, 1e200, 1e250}) {
    for (const bool by_rows : {true, false}) {
      std::vector<double> apart {unit};
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t j {0}; j < n; ++j) {
          apart[(i * n) + j] *= (by_rows ? i : j) < n / 2 ? scale : 1.0;
        }
      }
      const svd_decomposition jacobi {matrix<double> {n, n, apart}, numerical::svd_method::jacobi};
      double                  off    {0.0};
      for (std::size_t a {0}; a < n; ++a) {
        for (std::size_t b {0}; b < n; ++b) {
          double uu {a == b ? -1.0 : 0.0};
          double vv {a == b ? -1.0 : 0.0};
          for (std::size_t k {0}; k < n; ++k) {
            uu += jacobi.u()(k, a) * jacobi.u()(k, b);
            vv += jacobi.v()(k, a) * jacobi.v()(k, b);
          }
          off = std::max({off, std::abs(uu), std::abs(vv)});
        }
      }
      EXPECT(off < 1e-12);
    }
  }
  // A pair whose ratio ζ is near the largest double: its tangent underflowed to no rotation, and the sweeps never ended.
  std::vector<double> near  {unit};
  std::uint64_t       other {40};
  for (double& x : near) {
    other = (other * 6364136223846793005ULL) + 1442695040888963407ULL;
    x     = (static_cast<double>(other >> 11U) * 0x1.0p-53) - 0.5;
  }
  for (std::size_t e {0}; e < (n / 2) * n; ++e) {
    near[e] *= 1e300;
  }
  const svd_decomposition far {matrix<double> {n, n, near}, numerical::svd_method::jacobi};
  EXPECT(std::isfinite(far.singular_values()[0]) && far.singular_values()[0] > 1e299);
}

TEST(decompositions_of_a_zero_or_non_finite_matrix_keep_their_scale_at_one)
{
  // A zero matrix has no largest entry to divide by, and an infinite one no finite scale: both are
  // decomposed as given. A zero column is dependent on any other, whatever the column norms' scale.
  const matrix<double>  zero {{0.0, 0.0}, {0.0, 0.0}};
  const symmetric_eigen e    {zero};
  EXPECT(approx_equal(e.values(), vector<double> {0.0, 0.0}));
  const svd_decomposition d  {matrix<double> {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}};
  EXPECT(approx_equal(d.singular_values(), vector<double> {0.0, 0.0}));
  EXPECT_THROWS(qr(matrix<double> {{0.0, 1.0}, {0.0, 2.0}}).solve(vector<double> {1.0, 2.0}),
                numerical::singular_matrix_error);
}

// One non-finite policy for every decomposition, checked where it starts: an infinite or NaN entry is a
// non_finite_error. The iterative ones would otherwise stop at once on a NaN off the diagonal and return
// plausible values (eigh of [[1, nan], [nan, 2]] read as 1 and 2).
TEST(every_decomposition_refuses_a_non_finite_entry)
{
  const double inf {std::numeric_limits<double>::infinity()};
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  for (const double bad : {inf, -inf, nan}) {
    const matrix<double> off_diagonal {{1.0, bad}, {bad, 2.0}};
    const matrix<double> on_diagonal  {{bad, 0.0}, {0.0, 1.0}};
    for (const matrix<double>& m : {off_diagonal, on_diagonal}) {
      // Each refusal names the decomposition asked for, not one it builds on (lstsq runs an SVD, the SVD a QR).
      const auto refuses {[](auto&& decompose, std::string_view name) {
                            try {
                              decompose();
                            }
                            catch (const numerical::non_finite_error& error) {
                              return std::string_view {error.what()}.starts_with(name);
                            }
                            return false;
                          }};
      EXPECT(refuses([&] { static_cast<void>(symmetric_eigen {m}); }, "symmetric eigendecomposition"));
      EXPECT(refuses([&] { static_cast<void>(svd_decomposition {m}); }, "SVD"));
      EXPECT(refuses([&] { static_cast<void>(qr(m)); }, "QR"));
      EXPECT(refuses([&] { static_cast<void>(lu_decomposition<double> {m}); }, "LU"));
      EXPECT(refuses([&] { static_cast<void>(cholesky_decomposition<double> {m}); }, "Cholesky"));
      EXPECT(refuses([&] { static_cast<void>(numerical::lstsq(m, vector<double> {1.0, 2.0})); }, "lstsq"));
    }
  }
  // A complex entry is finite only when both of its parts are.
  using complex = std::complex<double>;
  const complex zero {0.0, 0.0};
  const complex one  {1.0, 0.0};
  const complex two  {2.0, 0.0};
  for (const complex bad : {complex {inf, 0.0}, complex {0.0, nan}}) {
    const matrix<complex> m {{one, bad}, {bad, two}};
    EXPECT_THROWS(lu_decomposition<complex> {m}, numerical::non_finite_error);
    EXPECT_THROWS(qr(m), numerical::non_finite_error);
  }
  // Another scalar, checked entry by entry: a long double LU refuses an infinity as a double one does.
  using wide = long double;
  EXPECT_THROWS((lu_decomposition<wide> {matrix<wide> {{1.0L, std::numeric_limits<wide>::infinity()}, {0.0L, 1.0L}}}),
                numerical::non_finite_error);
  // A zero column is dependent, complex as real: it factorises, and its solve refuses.
  const matrix<complex> zero_column {{zero, one}, {zero, two}};
  EXPECT_THROWS(qr(zero_column).solve(numerical::vector<complex> {one, two}), numerical::singular_matrix_error);
  bool named                        {false};
  try {
    static_cast<void>(symmetric_eigen {matrix<double> {{1.0, nan}, {nan, 2.0}}});
  }
  catch (const numerical::non_finite_error& error) {
    named = std::string {error.what()}.find("infinite or NaN") != std::string::npos;
  }
  EXPECT(named);
}

namespace {

  // The unblocked algorithm the blocked one regroups: partial pivoting, whole-row swaps, each update
  // applied at its step; a complex pivot's reciprocal taken once and multiplied by, as LAPACK's zgetf2 (a real
  // pivot divides). Returns the determinant and the solution of `A x = b`.
  template <typename T>
  T over(const T& x,
         const T& pivot)
  {
    if constexpr (std::is_same_v<T, std::complex<double>>) {
      return x * numerical::detail::quotient_of(T {1.0}, pivot); // zgetf2's reciprocal, LAPACK's division
    }
    else {
      return x / pivot;
    }
  }

  // The magnitude partial pivoting compares, LAPACK's: |x| of a real x, |Re x| + |Im x| of a complex one (izamax).
  template <typename T>
  auto pivot_size(const T& x)
  {
    if constexpr (std::is_floating_point_v<T>) {
      return std::abs(x);
    }
    else {
      return std::abs(x.real()) + std::abs(x.imag());
    }
  }

  template <typename T>
  std::pair<T, std::vector<T>> unblocked_lu_solve(std::size_t    n,
                                                  std::vector<T> a,
                                                  std::vector<T> b)
  {
    T sign {1.0};
    for (std::size_t k {0}; k < n; ++k) {
      std::size_t pivot {k};
      for (std::size_t r {k + 1}; r < n; ++r) {
        if (pivot_size(a[(r * n) + k]) > pivot_size(a[(pivot * n) + k])) {
          pivot = r;
        }
      }
      if (pivot != k) {
        for (std::size_t c {0}; c < n; ++c) {
          std::swap(a[(k * n) + c], a[(pivot * n) + c]);
        }
        std::swap(b[k], b[pivot]);
        sign = -sign;
      }
      for (std::size_t r {k + 1}; r < n; ++r) {
        const T factor {over(a[(r * n) + k], a[(k * n) + k])};
        a[(r * n) + k] = factor;
        for (std::size_t c {k + 1}; c < n; ++c) {
          a[(r * n) + c] -= factor * a[(k * n) + c];
        }
      }
    }
    T determinant {sign};
    for (std::size_t i {0}; i < n; ++i) {
      determinant *= a[(i * n) + i];
    }
    std::vector<T> x(n);
    for (std::size_t i {0}; i < n; ++i) {
      T sum {b[i]};
      for (std::size_t j {0}; j < i; ++j) {
        sum -= a[(i * n) + j] * x[j];
      }
      x[i] = sum;
    }
    for (std::size_t i {n}; i-- > 0;) {
      T sum {x[i]};
      for (std::size_t j {i + 1}; j < n; ++j) {
        sum -= a[(i * n) + j] * x[j];
      }
      x[i] = over(sum, a[(i * n) + i]);
    }
    return {determinant, x};
  }

  // Uniform in [-1, 1) from a fixed linear congruential sequence: well conditioned (a random matrix of
  // order n has a condition number of order n) and not diagonally dominant, so partial pivoting brings rows
  // from far below, across panels.
  inline double next_uniform(std::uint64_t& state)
  {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    return (static_cast<double>(state >> 11U) / 4503599627370496.0) - 1.0; // 2^52: [0, 2) shifted to [-1, 1)
  }

  template <typename T>
  std::vector<T> pivoting_entries(std::size_t n);

  template <>
  std::vector<double> pivoting_entries<double>(std::size_t n)
  {
    std::uint64_t       state {12345};
    std::vector<double> entries(n * n);
    for (double& x : entries) {
      x = next_uniform(state);
    }
    return entries;
  }

  template <>
  std::vector<std::complex<double>> pivoting_entries<std::complex<double>>(std::size_t n)
  {
    std::uint64_t                     state {54321};
    std::vector<std::complex<double>> entries(n * n);
    for (std::complex<double>& x : entries) {
      const double re {next_uniform(state)};
      x = {re, next_uniform(state)};
    }
    return entries;
  }

  // The blocked factorisation regroups the unblocked one's updates without reordering any: each element
  // receives its updates in ascending order of the pivot, and adding the product of a negated multiplier
  // is subtracting the product. So the two agree to the bit (the test target builds without multiply-add
  // fusion, which a compiler may apply to one loop and not the other).
  template <typename T>
  bool blocked_lu_equals_unblocked(std::size_t n)
  {
    const std::vector<T>   entries            {pivoting_entries<T>(n)};
    const std::vector<T>   rhs(n, T           {1.0});
    const auto             [determinant, solution] {unblocked_lu_solve(n, entries, rhs)};
    const numerical::lu_decomposition<T> lu   {matrix<T> {n, n, entries}};
    const vector<T>                      x    {lu.solve(vector<T> {rhs})};
    bool                                 same {lu.determinant() == determinant};
    for (std::size_t i {0}; i < n; ++i) {
      same = same && x[i] == solution[i];
    }
    return same;
  }
} // namespace

// The LU's panel width by order: narrow panels up to lu_small_order, 64 columns above, and 128 from lu_wide_order,
// where the trailing updates' memory traffic sets the time.
TEST(lu_panel_width_follows_the_order)
{
  using numerical::detail::lu_block_for;
  EXPECT_EQ(lu_block_for(numerical::detail::lu_small_order), numerical::detail::lu_small_block);
  EXPECT_EQ(lu_block_for(numerical::detail::lu_small_order + 1), numerical::detail::lu_block);
  EXPECT_EQ(lu_block_for(numerical::detail::lu_wide_order - 1), numerical::detail::lu_block);
  EXPECT_EQ(lu_block_for(numerical::detail::lu_wide_order), numerical::detail::lu_wide_block);
}

// Past one panel: panels of `lu_block_for(n)` columns, the last partial. On the portable path: on a fused one the trailing products fuse
// their multiply-adds and the panels do not, which a later test bounds instead, and complex products sum the real
// and imaginary parts apart.
TEST(blocked_lu_equals_the_unblocked_algorithm_to_the_bit)
{
  const std::size_t n   {(2 * numerical::detail::lu_block) + 22};
  (void)numerical::limit_gemm_path(numerical::gemm_path::portable);
  EXPECT(blocked_lu_equals_unblocked<double>(n));
  EXPECT(blocked_lu_equals_unblocked<std::complex<double>>(numerical::detail::lu_block + 40));
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// A zero column in a later panel makes the matrix singular there, and the panels after it still run.
TEST(blocked_lu_meets_a_zero_column_in_a_later_panel)
{
  const std::size_t   n {(2 * numerical::detail::lu_block) + 22};
  std::vector<double> entries(n * n, 0.25);
  for (std::size_t i {0}; i < n; ++i) {
    entries[(i * n) + i] = static_cast<double>(n);
  }
  const std::size_t zero {numerical::detail::lu_block + 36};
  for (std::size_t i {0}; i < n; ++i) {
    entries[(i * n) + zero] = 0.0;
  }
  const numerical::lu_decomposition<double> lu {matrix<double> {n, n, entries}};
  EXPECT(lu.determinant() == 0.0);
  const vector<double> b                       {std::vector<double>(n, 1.0)};
  EXPECT_THROWS((void)lu.solve(b), numerical::singular_matrix_error);
}

namespace {

  // The unblocked Cholesky the blocked one regroups, row by row:
  // L[i][j] = (A[i][j] − Σₖ L[i][k]·conj(L[j][k])) / L[j][j], k ascending.
  template <typename T>
  std::vector<T> unblocked_cholesky(std::size_t           n,
                                    const std::vector<T>& a)
  {
    std::vector<T> l(n * n, T {});
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j <= i; ++j) {
        T sum {a[(i * n) + j]};
        for (std::size_t k {0}; k < j; ++k) {
          sum -= l[(i * n) + k] * numerical::detail::conj_of(l[(j * n) + k]);
        }
        l[(i * n) + j] = i == j ? T {std::sqrt(numerical::detail::real_part(sum))} : numerical::detail::over_real_diagonal(sum, l[(j * n) + j]);
      }
    }
    return l;
  }

  // M Mᴴ + n·I: Hermitian positive definite, with no structure the panels could lean on.
  template <typename T>
  std::vector<T> hermitian_positive_definite(std::size_t n)
  {
    const std::vector<T> m          {pivoting_entries<T>(n)};
    std::vector<T>       a(n * n, T {});
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        T sum {i == j ? T {static_cast<double>(n)} : T {}};
        for (std::size_t k {0}; k < n; ++k) {
          sum += m[(i * n) + k] * numerical::detail::conj_of(m[(j * n) + k]);
        }
        a[(i * n) + j] = sum;
      }
    }
    return a;
  }

  template <typename T>
  bool blocked_cholesky_equals_unblocked(std::size_t n)
  {
    const std::vector<T> a     {hermitian_positive_definite<T>(n)};
    const matrix<T>      lower {numerical::cholesky(matrix<T> {n, n, a}).lower()};
    return lower == matrix<T> {n, n, unblocked_cholesky(n, a)};
  }
} // namespace

// Past numerical::detail::lu_lookahead_columns: the first steps update the trailing block as one product, the last
// ones factorise the next panel beside the update of the rest. The same factors on one thread as on all of them,
// and a solve to rounding.
TEST(lu_solves_an_expiring_right_hand_side_in_its_own_storage)
{
  // Rows permuted in place, cycle by cycle: the same bits as the copying solve, the factors moved out the same too.
  std::vector<double> entries(std::size_t {60} *60);
  for (std::size_t i {0}; i < entries.size(); ++i) {
    entries[i] = std::sin(static_cast<double>(i) * 0.37) + std::cos(static_cast<double>(i * i) * 0.011);
  }
  const matrix<double>                  a               {60, 60, entries};
  numerical::lu_decomposition<double>   lu              {a};
  std::vector<double>                   rhs(std::size_t {60} *7);
  for (std::size_t i {0}; i < rhs.size(); ++i) {
    rhs[i] = std::cos(static_cast<double>(i) * 0.5);
  }
  const matrix<double> b                             {60, 7, rhs};
  const matrix<double> copied                        {lu.solve(b)};
  const matrix<double> taken                         {lu.solve(matrix<double> {b})};
  EXPECT(std::equal(copied.begin(), copied.end(), taken.begin()));
  const matrix<double> kept                          {lu.factors()};
  const matrix<double> moved                         {std::move(lu).factors()};
  EXPECT(std::equal(kept.begin(), kept.end(), moved.begin()));
  const numerical::lu_decomposition<double> again    {a};
  EXPECT_THROWS((void)again.solve(matrix<double> {59, 1, std::vector<double>(59, 1.0)}), numerical::dimension_error);
  const numerical::lu_decomposition<double> singular {matrix<double> {{1.0, 2.0}, {2.0, 4.0}}};
  EXPECT_THROWS((void)singular.solve(matrix<double> {2, 1, std::vector<double>(2, 1.0)}), numerical::singular_matrix_error);
}

TEST(lu_looks_ahead_one_panel_with_the_same_factors)
{
  const std::size_t   n     {numerical::detail::lu_lookahead_columns + (2 * numerical::detail::lu_block) + 5};
  std::vector<double> entries(n * n);
  std::uint64_t       state {12345};
  for (std::size_t i {0}; i < n * n; ++i) { // pseudo-random in [-1, 1), a diagonal of 40 on top: well-conditioned
    state      = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    entries[i] = (static_cast<double>(state >> 11U) * 0x1.0p-52) - 1.0 + (i % (n + 1) == 0 ? 40.0 : 0.0);
  }
  const matrix<double> a   {n, n, entries};
  const vector<double> b   {std::vector<double>(n, 1.0)};
  const vector<double> all {numerical::lu_decomposition<double> {a}.solve(b)};
  numerical::set_max_threads(1);
  const vector<double> one {numerical::lu_decomposition<double> {a}.solve(b)};
  numerical::set_max_threads(0);
  EXPECT(all == one);
  double residual {0.0};
  for (std::size_t i {0}; i < n; ++i) {
    double sum {0.0};
    for (std::size_t j {0}; j < n; ++j) {
      sum += a(i, j) * all[j];
    }
    residual = std::max(residual, std::abs(sum - 1.0));
  }
  EXPECT(residual < 1e-8);
}

// Each block of the update beside the panel solves its own rows of U₁₂ up to lu_fused_columns trailing columns, and
// all of them are solved first past it and on one thread: the same factors and pivots, to the bit, on one thread as
// on all, real and complex, an order with panels on either side of the bound and one within it.
TEST(lu_solving_u12_by_blocks_gives_the_same_bits_on_one_thread_as_on_all)
{
  const auto same = []<typename T>(T /*type*/, std::size_t n) {
                      std::vector<T> entries(n * n);
                      std::uint64_t  state {n};
                      for (T& x : entries) {
                        if constexpr (std::is_same_v<T, double>) {
                          x = next_uniform(state);
                        }
                        else {
                          const double re {next_uniform(state)};
                          x = T {re, next_uniform(state)};
                        }
                      }
                      const matrix<T> a                        {n, n, entries};
                      numerical::set_max_threads(1);
                      const numerical::lu_decomposition<T> one {a};
                      numerical::set_max_threads(0);
                      const numerical::lu_decomposition<T> all {a};
                      return one.factors() == all.factors() && one.pivots() == all.pivots();
                    };
  const std::size_t past {numerical::detail::lu_fused_columns + (2 * numerical::detail::lu_block_for(numerical::detail::lu_fused_columns)) + 5};
  EXPECT(same(0.0, past));
  EXPECT(same(0.0, 300));
  EXPECT(same(std::complex<double> {}, past));
  EXPECT(same(std::complex<double> {}, 300));
}

// The pencil's standard form by blocks (detail::reduce_pencil, from pencil_reduction_least) against the two whole
// triangular solves, to rounding, on its lower triangle, the upper left as it was; pencil_standard_form either way,
// whole and Hermitian, the solves' to the bit. One block, a block and a column, a last block of six rows (the rank-2k
// update by rows), whole blocks, real and complex.
TEST(a_pencil_reduced_by_blocks_is_the_two_solves)
{
  const auto agrees = []<typename T>(T /*type*/, std::size_t n) {
                        std::uint64_t  state {n + 3};
                        std::vector<T> m(n * n);
                        std::vector<T> a(n * n);
                        for (std::size_t i {0}; i < n * n; ++i) {
                          if constexpr (std::is_same_v<T, double>) {
                            m[i] = next_uniform(state);
                            a[i] = next_uniform(state);
                          }
                          else {
                            const double re    {next_uniform(state)};
                            m[i] = T {re, next_uniform(state)};
                            const double other {next_uniform(state)};
                            a[i] = T {other, next_uniform(state)};
                          }
                        }
                        std::vector<T> b(n * n);
                        for (std::size_t i {0}; i < n; ++i) {
                          for (std::size_t j {0}; j < n; ++j) {
                            T sum {i == j ? static_cast<double>(n) : 0.0};
                            for (std::size_t k {0}; k < n; ++k) {
                              sum += m[(i * n) + k] * numerical::detail::conj_of(m[(j * n) + k]);
                            }
                            b[(i * n) + j] = sum;
                          }
                        }
                        const matrix<T>      l                 {numerical::cholesky_decomposition<T> {matrix<T> {n, n, b}}.lower()};
                        const T* const       lower             {std::to_address(l.begin())};
                        numerical::buffer<T> triangle(n * n, T {});
                        std::vector<T>       blocked(n * n, T  {std::numeric_limits<double>::quiet_NaN()});
                        for (std::size_t i {0}; i < n; ++i) {
                          for (std::size_t j {0}; j <= i; ++j) {
                            triangle[(i * n) + j] = i == j ? T {numerical::detail::real_part(a[(i * n) + j])} : a[(i * n) + j];
                            blocked[(i * n) + j]  = triangle[(i * n) + j];
                          }
                        }
                        const numerical::buffer<T> solves {numerical::detail::pencil_standard_form(triangle, lower, n, false)};
                        const numerical::buffer<T> blocks {numerical::detail::pencil_standard_form(triangle, lower, n, true)};
                        numerical::detail::reduce_pencil(blocked.data(), lower, n);
                        double error                      {0.0};
                        double size                       {0.0};
                        bool   upper                      {true};
                        bool   whole                      {true};
                        for (std::size_t i {0}; i < n; ++i) {
                          for (std::size_t j {0}; j < n; ++j) {
                            error = std::max(error, std::abs(blocks[(i * n) + j] - solves[(i * n) + j]));
                            size  = std::max(size, std::abs(solves[(i * n) + j]));
                            if (j <= i) {
                              whole = whole && blocked[(i * n) + j] == blocks[(i * n) + j]
                                      && blocks[(j * n) + i] == numerical::detail::conj_of(blocks[(i * n) + j]);
                            }
                            else {
                              upper = upper && std::isnan(std::abs(blocked[(i * n) + j]));
                            }
                          }
                        }
                        return upper && whole && error <= 64.0 * static_cast<double>(n) * std::numeric_limits<double>::epsilon() * size;
                      };
  for (const std::size_t n : {std::size_t {0}, std::size_t {1}, std::size_t {64}, std::size_t {65}, std::size_t {70}, std::size_t {128}, std::size_t {200}}) {
    EXPECT(agrees(0.0, n));
    EXPECT(agrees(std::complex<double> {}, n));
  }
}

// The divide and conquer of eigh and of the SVD solves blocks of its tree on separate threads, each on one thread
// below a depth and the joins above it a level at a time; on one thread it is the recursion's order. Every block
// takes the same inputs either way: the same values and vectors, to the bit. Past eight threads' worth of leaves, so
// a thread's block has halves of its own.
TEST(divide_and_conquer_gives_the_same_bits_on_one_thread_as_on_all)
{
  const std::size_t   n     {(16 * numerical::detail::divide_leaf) + 9};
  std::vector<double> entries(n * n);
  std::uint64_t       state {2024};
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      entries[(i * n) + j] = entries[(j * n) + i] = next_uniform(state);
    }
  }
  const matrix<double> a                          {n, n, entries};
  const matrix<double> wide                       {n - 40, n, std::vector<double>(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>((n - 40) * n))};
  numerical::set_max_threads(1);
  const symmetric_eigen                 eigen_one {a};
  const svd_decomposition<double>       svd_one   {wide};
  numerical::set_max_threads(0);
  const symmetric_eigen                 eigen_all {a};
  const svd_decomposition<double>       svd_all   {wide};
  EXPECT(eigen_one.values() == eigen_all.values());
  EXPECT(eigen_one.vectors() == eigen_all.vectors());
  EXPECT(svd_one.singular_values() == svd_all.singular_values());
  EXPECT(svd_one.u() == svd_all.u());
  EXPECT(svd_one.v() == svd_all.v());
}

// A complex inverse splits its columns by the threads (an LU solve's slices): past the portable path every complex
// product, whatever its shape, runs on the one kernel, so each element is the same however narrow its slice, and the
// inverse is the same to the bit on one thread as on all. At order 131 a slice of 64 columns rounded its products in
// the plain loop where the whole width took the real kernel. A product with an empty side leaves C alone.
TEST(complex_inverse_gives_the_same_bits_on_one_thread_as_on_all)
{
  using complex = std::complex<double>;
  const std::size_t    n     {131};
  std::vector<complex> entries(n * n);
  std::uint64_t        state {77};
  for (complex& z : entries) {
    const double re {next_uniform(state)};
    z = complex {re, next_uniform(state)};
  }
  const matrix<complex> a   {n, n, entries};
  numerical::set_max_threads(1);
  const matrix<complex> one {inverse(a)};
  numerical::set_max_threads(0);
  const matrix<complex> all {inverse(a)};
  EXPECT(one == all);
  const auto leaves_c       {[]<typename Z>(Z /*type*/) {
                               const std::vector<Z> operand(4, Z {1, 1});
                               Z                    untouched {2, -3};
                               for (const auto& [rows, cols, depth] : {std::array<std::size_t, 3> {0, 1, 4}, {1, 0, 4}, {1, 1, 0}}) {
                                 numerical::detail::gemm<Z>(rows, cols, depth, operand.data(), 4, operand.data(), 1, &untouched, 1);
                               }
                               return untouched == Z {2, -3};
                             }};
  EXPECT(leaves_c(complex {}));
  EXPECT(leaves_c(std::complex<float> {}));
  // On the portable path a small complex product keeps the plain loop, shallow or not: whole complex products,
  // summed in order (small integers, so exactly).
  numerical::limit_gemm_path(numerical::gemm_path::portable);
  for (const std::size_t depth : {std::size_t {2}, numerical::detail::gemm_min_depth}) {
    std::vector<std::complex<float>> left(depth);
    std::vector<std::complex<float>> right(depth);
    std::complex<float>              want {};
    for (std::size_t p {0}; p < depth; ++p) {
      left[p]  = {static_cast<float>(p + 1), static_cast<float>(2 - static_cast<int>(p))};
      right[p] = {static_cast<float>(p % 3), -1.0F};
      want    += left[p] * right[p];
    }
    std::complex<float> sum {};
    numerical::detail::gemm<std::complex<float>>(1, 1, depth, left.data(), depth, right.data(), 1, &sum, 1);
    EXPECT(sum == want);
  }
  numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// Each thread keeps the joins' buffers from one decomposition to the next, and lets a large one go after it: at order
// 700 the last join's buffers are larger than it keeps. The decompositions on either side of it are the same to the
// bit, whatever the buffers held before.
TEST(eigh_keeps_its_buffers_and_lets_the_large_ones_go)
{
  const auto symmetric {[](std::size_t n, std::uint64_t seed) {
                          std::vector<double> entries(n * n);
                          std::uint64_t       state {seed};
                          for (std::size_t i {0}; i < n; ++i) {
                            for (std::size_t j {0}; j <= i; ++j) {
                              entries[(i * n) + j] = entries[(j * n) + i] = next_uniform(state);
                            }
                          }
                          return matrix<double> {n, n, entries};
                        }};
  const matrix<double>  small  {symmetric(200, 7)};
  const symmetric_eigen before {small};
  const symmetric_eigen large  {symmetric(700, 11)};
  const symmetric_eigen after  {small};
  EXPECT(before.values() == after.values());
  EXPECT(before.vectors() == after.vectors());
  EXPECT(approx_equal(reconstruct(large), symmetric(700, 11), 1e-9));
}

// The SVD's joins keep their buffers too, and let a large one go: an svd of order 700 between two of the same smaller
// matrix, taller than wide so both bases are joined, leaves the second the first's to the bit.
TEST(svd_keeps_its_buffers_and_lets_the_large_ones_go)
{
  const auto general {[](std::size_t rows, std::size_t cols, std::uint64_t seed) {
                        std::vector<double> entries(rows * cols);
                        std::uint64_t       state {seed};
                        for (double& x : entries) {
                          x = next_uniform(state) - 0.5;
                        }
                        return matrix<double> {rows, cols, entries};
                      }};
  const matrix<double>                 small  {general(230, 200, 3)};
  const svd_decomposition<double>      before {small};
  const matrix<double>                 big    {general(700, 700, 5)};
  const svd_decomposition<double>      large  {big};
  const svd_decomposition<double>      after  {small};
  EXPECT(before.singular_values() == after.singular_values());
  EXPECT(before.u() == after.u());
  EXPECT(before.v() == after.v());
  std::vector<double> us(std::size_t {700} *700);
  for (std::size_t i {0}; i < 700; ++i) {
    for (std::size_t j {0}; j < 700; ++j) {
      us[(i * 700) + j] = large.u()(i, j) * large.singular_values()[j];
    }
  }
  EXPECT(approx_equal(matrix<double> {700, 700, us} *large.vh(), big, 1e-9));
}

// Complete (NumPy's mode="complete"): Q is m × m, its columns past min(m, n) an orthonormal basis of the complement,
// and R m × n with zero rows past min(m, n); the reduced factors are its first columns and rows, to the bit.
TEST(qr_complete_extends_the_reduced_factors)
{
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {7, 3}, {3, 7}, {5, 5}, {80, 41}}) {
    std::vector<double> entries(rows * cols);
    std::uint64_t       state {(rows * 100) + cols};
    for (double& x : entries) {
      x = next_uniform(state) - 0.5;
    }
    const matrix<double> a        {rows, cols, entries};
    const auto           reduced  {numerical::qr_decomposition<double> {a}};
    const auto           complete {numerical::qr_decomposition<double> {a, numerical::qr_mode::complete}};
    const std::size_t    k        {std::min(rows, cols)};
    EXPECT(complete.q().rows() == rows && complete.q().cols() == rows);
    EXPECT(complete.r().rows() == rows && complete.r().cols() == cols);
    EXPECT(orthonormality_error(complete.q()) < 1e-13);
    EXPECT(approx_equal(complete.q() * complete.r(), a, 1e-12));
    bool same {true};
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < k; ++j) {
        same = same && complete.q()(i, j) == reduced.q()(i, j);
      }
      for (std::size_t j {0}; j < cols; ++j) {
        same = same && complete.r()(i, j) == (i < k ? reduced.r()(i, j) : 0.0);
      }
    }
    EXPECT(same);
  }
}

// Full (NumPy's full_matrices=True): U is m × m and V n × n, orthonormal, U Σ Vᴴ = A with Σ padded to m × n; the thin
// factors are their first columns, and the singular values the same, to the bit, by every method.
TEST(svd_full_extends_the_thin_factors)
{
  for (const auto method : {numerical::svd_method::divide_and_conquer, numerical::svd_method::bidiagonal_qr,
                            numerical::svd_method::jacobi}) {
    for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {9, 4}, {4, 9}, {6, 6}, {150, 70}}) {
      std::vector<double> entries(rows * cols);
      std::uint64_t       state {(rows * 1000) + cols};
      for (double& x : entries) {
        x = next_uniform(state) - 0.5;
      }
      const matrix<double>                       a    {rows, cols, entries};
      const numerical::svd_decomposition<double> thin {a, method};
      const numerical::svd_decomposition<double> full {a, method, true};
      const std::size_t                          k    {std::min(rows, cols)};
      EXPECT(full.u().rows() == rows && full.u().cols() == rows);
      EXPECT(full.v().rows() == cols && full.v().cols() == cols);
      EXPECT(orthonormality_error(full.u()) < 1e-12 && orthonormality_error(full.v()) < 1e-12);
      EXPECT(full.singular_values() == thin.singular_values());
      std::vector<double> padded(rows * cols, 0.0);
      for (std::size_t i {0}; i < k; ++i) {
        padded[(i * cols) + i] = full.singular_values()[i];
      }
      const matrix<double> sigma {rows, cols, padded};
      EXPECT(approx_equal(full.u() * sigma * full.vh(), a, 1e-11));
      bool same                  {true};
      for (std::size_t j {0}; j < k; ++j) {
        for (std::size_t i {0}; i < rows; ++i) {
          same = same && full.u()(i, j) == thin.u()(i, j);
        }
        for (std::size_t i {0}; i < cols; ++i) {
          same = same && full.v()(i, j) == thin.v()(i, j);
        }
      }
      EXPECT(same);
    }
  }
}

// Past one panel: the diagonal blocks, the rows below them by leaves (or, under many rows, as one leaf), and
// the trailing products.
TEST(blocked_cholesky_equals_the_unblocked_algorithm_to_the_bit)
{
  (void)numerical::limit_gemm_path(numerical::gemm_path::portable);
  EXPECT(blocked_cholesky_equals_unblocked<double>((2 * numerical::detail::cholesky_block) + 22));
  EXPECT(blocked_cholesky_equals_unblocked<double>((9 * numerical::detail::cholesky_block) + 5));
  EXPECT(blocked_cholesky_equals_unblocked<std::complex<double>>(numerical::detail::cholesky_block + 40));
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// A diagonal that turns non-positive in a later panel is refused there.
TEST(blocked_cholesky_refuses_a_later_panel_that_is_not_positive_definite)
{
  const std::size_t   n {(2 * numerical::detail::cholesky_block) + 22};
  std::vector<double> entries(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    entries[(i * n) + i] = 2.0;
  }
  entries[((numerical::detail::cholesky_block + 36) * n) + numerical::detail::cholesky_block + 36] = -1.0;
  EXPECT_THROWS((void)numerical::cholesky(matrix<double> {n, n, entries}), numerical::not_positive_definite_error);
}

namespace {

  // The blocked solve for many right-hand sides against the vector solve, column by column, past one block of
  // rows and one chunk of columns: the backward pass orders each row's terms differently, so they agree to
  // rounding, relative to the solution's size.
  template <typename T>
  bool matrix_solve_agrees_with_column_solves(std::size_t n,
                                              std::size_t k)
  {
    const matrix<T>                      a     {n, n, pivoting_entries<T>(n)};
    const std::vector<T>                 rhs   {pivoting_entries<T>(n)};
    const matrix<T>                      b     {n, k, std::vector<T>(rhs.begin(), rhs.begin() + static_cast<std::ptrdiff_t>(n * k))};
    const numerical::lu_decomposition<T> lu    {a};
    const matrix<T>                      x     {lu.solve(b)};
    bool                                 close {true};
    for (std::size_t c {0}; c < k; ++c) {
      std::vector<T> column(n);
      for (std::size_t i {0}; i < n; ++i) {
        column[i] = b(i, c);
      }
      const vector<T> expected {lu.solve(vector<T> {column})};
      double          scale    {0.0};
      for (std::size_t i {0}; i < n; ++i) {
        scale = std::max(scale, std::abs(expected[i]));
      }
      for (std::size_t i {0}; i < n; ++i) {
        close = close && std::abs(x(i, c) - expected[i]) <= 1e-12 * scale;
      }
    }
    return close;
  }
} // namespace

TEST(blocked_matrix_solve_agrees_with_column_solves)
{
  EXPECT(matrix_solve_agrees_with_column_solves<double>((2 * numerical::detail::lu_block) + 22, 70));
  EXPECT(matrix_solve_agrees_with_column_solves<std::complex<double>>(numerical::detail::lu_block + 40, 3));
  const numerical::lu_decomposition<double> singular    {matrix<double> {{1.0, 2.0}, {2.0, 4.0}}};
  const matrix<double>                      two_columns {{1.0, 0.0}, {0.0, 1.0}};
  EXPECT_THROWS((void)singular.solve(two_columns), numerical::singular_matrix_error);
  EXPECT_THROWS((void)singular.solve(matrix<double> {{1.0, 0.0}}), numerical::dimension_error);
}

// A few right-hand sides go row by row, each row's terms in the blocked passes' order: the solution of the first
// sixteen columns is the blocked solve's of seventeen to the bit, past one block of rows, on every path whose
// products fuse as the rows do (the portable path, fusing neither; AVX2 and AVX-512, both, where the rows go so at
// any order) and at orders whose blocked products all run the matrix kernel (192 is whole blocks, 200 a last
// block deep enough); off the x86-64 units the rows go so at any order too.
TEST(narrow_solve_equals_the_blocked_solve_to_the_bit)
{
  const numerical::lu_decomposition<double> small {matrix<double> {{2.0, 1.0}, {1.0, 3.0}}};
  const matrix<double>                      none  {small.solve(matrix<double> {2, 0, std::vector<double> {}})};
  EXPECT(none.rows() == 2U && none.cols() == 0U); // no right-hand side: nothing to solve, by either road
  for (const numerical::gemm_path path : {numerical::gemm_path::portable, numerical::gemm_path::avx2, numerical::gemm_path::avx512}) {
    if (numerical::limit_gemm_path(path) != path) {
      continue;
    }
    for (const std::size_t n : {std::size_t {192}, std::size_t {200}}) {
      const std::size_t                         wide {numerical::detail::narrow_solve + 1};
      const numerical::lu_decomposition<double> lu   {matrix<double> {n, n, pivoting_entries<double>(n)}};
      const std::vector<double>                 rhs  {pivoting_entries<double>(n)};
      const matrix<double>                      b    {n, wide, std::vector<double>(rhs.begin(), rhs.begin() + static_cast<std::ptrdiff_t>(n * wide))};
      std::vector<double>                       first(n * numerical::detail::narrow_solve);
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t c {0}; c < numerical::detail::narrow_solve; ++c) {
          first[(i * numerical::detail::narrow_solve) + c] = b(i, c);
        }
      }
      const matrix<double> blocked {lu.solve(b)};
      const matrix<double> narrow  {lu.solve(matrix<double> {n, numerical::detail::narrow_solve, first})};
      bool                 same    {true};
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t c {0}; c < numerical::detail::narrow_solve; ++c) {
          same = same && narrow(i, c) == blocked(i, c);
        }
      }
      EXPECT(same);
    }
  }
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// Many right-hand sides go to the threads by column slices, each through every block of rows: the same bits as
// one slice on one thread, whether the slices are capped by the threads (two) or by the columns (all threads).
TEST(lu_solves_column_slices_to_the_same_bits)
{
  const std::size_t    n {300};
  const matrix<double> a {n, n, pivoting_entries<double>(n)};
  std::vector<double>  rhs(n * 200);
  for (std::size_t i {0}; i < rhs.size(); ++i) {
    rhs[i] = (static_cast<double>((i * 7919U) % 1000U) / 500.0) - 1.0;
  }
  const matrix<double>                       b  {n, 200, rhs};
  const numerical::lu_decomposition<double>  lu {a};
  numerical::set_max_threads(1);
  const matrix<double> inverse_one              {lu.inverse()};
  const matrix<double> solve_one                {lu.solve(b)};
  for (const std::size_t threads : {std::size_t {2}, std::size_t {0}}) {
    numerical::set_max_threads(threads);
    EXPECT(lu.inverse() == inverse_one);
    EXPECT(lu.solve(b) == solve_one);
  }
  numerical::set_max_threads(0);
}

TEST(blocked_inverse_times_the_matrix_is_the_identity)
{
  const std::size_t    n {(2 * numerical::detail::lu_block) + 22};
  const matrix<double> a {n, n, pivoting_entries<double>(n)};
  std::vector<double>  unit(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    unit[(i * n) + i] = 1.0;
  }
  EXPECT(approx_equal(a * inverse(a), matrix<double> {n, n, unit}, 1e-10));
}

namespace {

  // Past one panel of reflectors: Q orthonormal, Q R = A, R upper trapezoidal with a non-negative diagonal,
  // real to rounding; every entry of Q R within rounding of A's scale.
  template <typename T>
  bool blocked_qr_holds(std::size_t rows,
                        std::size_t cols,
                        std::size_t zero_column)
  {
    std::vector<T> entries {pivoting_entries<T>(std::max(rows, cols))};
    entries.resize(rows * cols);
    for (std::size_t i {0}; i < rows && zero_column < cols; ++i) {
      entries[(i * cols) + zero_column] = T {};
    }
    const matrix<T>                      a        {rows, cols, entries};
    const numerical::qr_decomposition<T> factored {a};
    const matrix<T>                      q        {factored.q()};
    const matrix<T>                      r        {factored.r()};
    bool                                 holds    {orthonormality_error(q) < 1e-13};
    const matrix<T>                      product  {q * r};
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        holds = holds && std::abs(product(i, j) - a(i, j)) < 1e-12;
      }
    }
    for (std::size_t i {0}; i < r.rows(); ++i) {
      // Real to rounding: the phase that makes it real is itself rounded.
      holds = holds && std::abs(std::imag(std::complex<double> {r(i, i)})) < 1e-13 && std::real(std::complex<double> {r(i, i)}) >= 0.0;
      for (std::size_t j {0}; j < i && j < r.cols(); ++j) {
        holds = holds && r(i, j) == T {};
      }
    }
    return holds;
  }
} // namespace

TEST(blocked_qr_across_panels_any_shape)
{
  const std::size_t past {(2 * numerical::detail::qr_block) + 13};
  EXPECT(blocked_qr_holds<double>(past + 40, past, past));                       // tall
  EXPECT(blocked_qr_holds<double>(past - 20, past + 30, past + 30));             // wide: k = rows
  EXPECT(blocked_qr_holds<double>(past, past, numerical::detail::qr_block + 5)); // a zero column, later panel
  EXPECT(blocked_qr_holds<std::complex<double>>(past + 7, past, past));
  // one column or one row (one reflector, a vector transposed as it is), a last panel of one column
  EXPECT(blocked_qr_holds<double>(past * 4, 1, 1));
  EXPECT(blocked_qr_holds<std::complex<double>>(past * 4, 1, 1));
  EXPECT(blocked_qr_holds<double>(1, past, past));
  EXPECT(blocked_qr_holds<double>(past + 40, (2 * numerical::detail::qr_block) + 1, past + 40));
  EXPECT(blocked_qr_holds<std::complex<double>>(past + 40, (2 * numerical::detail::qr_block) + 1, past + 40));
}

// The QR's transpose: a row, a column (copied as they are) and a matrix of tiles and a partial one, each element where
// its transpose puts it.
TEST(the_qr_transpose_moves_each_element_to_its_place)
{
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {1, 70}, {70, 1}, {1, 1}, {37, 70}}) {
    std::vector<double> from(rows * cols);
    for (std::size_t i {0}; i < from.size(); ++i) {
      from[i] = static_cast<double>(i) + 0.5;
    }
    std::vector<double> to(rows * cols, -1.0);
    numerical::detail::transpose_into(from.data(), rows, cols, to.data());
    bool placed {true};
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        placed = placed && to[(j * rows) + i] == from[(i * cols) + j];
      }
    }
    EXPECT(placed);
  }
}

// On every path this processor runs (fused trailing products on the AVX and AMX ones) the blocked factorisations solve to
// within a small multiple of the rounding: the bound the bit-identity above gives on the vector path alone.
TEST(blocked_factorisations_solve_accurately_on_every_path)
{
  const std::size_t n {(2 * numerical::detail::lu_block) + 22};
  for (const numerical::gemm_path path : {numerical::gemm_path::portable, numerical::gemm_path::neon, numerical::gemm_path::avx2,
                                          numerical::gemm_path::avx512, numerical::gemm_path::amx}) {
    if (numerical::limit_gemm_path(path) != path) {
      continue;
    }
    std::vector<double> entries(n * n);
    for (std::size_t i {0}; i < n * n; ++i) {
      entries[i] = std::sin(static_cast<double>(i) * 0.37) + (i % (n + 1) == 0 ? static_cast<double>(n) : 0.0);
    }
    const matrix<double> a     {n, n, entries};
    const vector<double> b     {std::vector<double>(n, 1.0)};
    const vector<double> x     {numerical::solve(a, b)};
    const vector<double> r     {a * x};
    double               worst {0.0};
    for (std::size_t i {0}; i < n; ++i) {
      worst = std::max(worst, std::abs(r[i] - 1.0));
    }
    EXPECT(worst < 1e-12);
    const std::vector<double> spd {hermitian_positive_definite<double>(n)};
    const matrix<double>      lower {numerical::cholesky(matrix<double> {n, n, spd}).lower()};
    const matrix<double>      back {lower * numerical::transpose(lower)};
    double                    gap {0.0};
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        const double want {spd[(i * n) + j]};
        gap = std::max(gap, std::abs(back(i, j) - want) / std::max(1.0, std::abs(want)));
      }
    }
    EXPECT(gap < 1e-12);
  }
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

namespace {

  // Divide and conquer against implicit QL on one matrix: the same eigenvalues, orthonormal vectors, and the
  // matrix rebuilt, each to a few rounding errors of its order.
  bool divide_and_conquer_agrees(const matrix<double>& a)
  {
    const double          tolerance {1e-12};
    const symmetric_eigen fast      {a, numerical::eigen_method::divide_and_conquer};
    const symmetric_eigen ql        {a, numerical::eigen_method::tridiagonal_ql};
    return approx_equal(fast.values(), ql.values(), tolerance) && orthonormality_error(fast.vectors()) < tolerance
           && approx_equal(reconstruct(fast), a, tolerance);
  }
} // namespace

// Past the order QL handles alone, so the halves merge: a dense matrix; Wilkinson's W⁺₂₀₁, whose eigenvalues
// come in pairs closer than rounding (poles rotated together, then deflated); two blocks with no coupling
// (every weight negligible); and three values repeated many times under a rank-one coupling (equal poles).
TEST(divide_and_conquer_merges_and_deflates)
{
  const std::size_t   n {201};
  std::vector<double> dense(n * n);
  std::vector<double> wilkinson(n * n, 0.0);
  std::vector<double> blocks(n * n, 0.0);
  std::vector<double> repeated(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      dense[(i * n) + j] = std::sin(static_cast<double>((i + 1) * (j + 1))) + (i == j ? 3.0 : 0.0);
    }
    wilkinson[(i * n) + i] = std::abs(static_cast<double>(i) - 100.0);
    if (i + 1 < n) {
      wilkinson[(i * n) + i + 1]   = 1.0;
      wilkinson[((i + 1) * n) + i] = 1.0;
    }
    blocks[(i * n) + i]   = static_cast<double>(i % 7);
    repeated[(i * n) + i] = static_cast<double>(i % 3);
  }
  for (std::size_t i {0}; i < n; ++i) { // the blocks: [0, 100) and [100, 201), coupled within only
    for (std::size_t j {0}; j < n; ++j) {
      if (i != j && (i < 100) == (j < 100)) {
        blocks[(i * n) + j] = 1.0 / static_cast<double>(2 + i + j);
      }
    }
  }
  for (std::size_t i {0}; i < n; ++i) { // three values, each many times, plus a rank-one coupling of them all
    for (std::size_t j {0}; j < n; ++j) {
      repeated[(i * n) + j] += 1e-3;
    }
  }
  EXPECT(divide_and_conquer_agrees(matrix<double> {n, n, dense}));
  EXPECT(divide_and_conquer_agrees(matrix<double> {n, n, wilkinson}));
  EXPECT(divide_and_conquer_agrees(matrix<double> {n, n, blocks}));
  EXPECT(divide_and_conquer_agrees(matrix<double> {n, n, repeated}));
  using c = std::complex<double>;
  const std::size_t m {70};
  std::vector<c>    entries(m * m);
  for (std::size_t i {0}; i < m; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      entries[(i * m) + j] = i == j ? c {static_cast<double>(i % 5), 0.0}
                                    : c {std::cos(static_cast<double>(i + (2 * j))), std::sin(static_cast<double>(i * j))};
      entries[(j * m) + i] = std::conj(entries[(i * m) + j]);
    }
  }
  const matrix<c>                  h       {m, m, entries};
  const numerical::hermitian_eigen e       {h};
  matrix<c>                        rebuilt {m, m, std::vector<c>(m * m)};
  double                           worst   {0.0};
  for (std::size_t i {0}; i < m; ++i) {
    for (std::size_t j {0}; j < m; ++j) {
      c sum {};
      for (std::size_t k {0}; k < m; ++k) {
        sum += e.vectors()(i, k) * e.values()[k] * std::conj(e.vectors()(j, k));
      }
      worst = std::max(worst, std::abs(sum - h(i, j)));
    }
  }
  EXPECT(worst < 1e-12);
}

// Roots of the secular equation against references computed to 80 digits: one 5e-30 past a pole of 8e-13
// (found as its distance from the pole, which the eigenvector needs, not as a sum that rounds it away), and one
// whose fit takes the quadratic's other form.
TEST(the_secular_equation_finds_its_roots_from_the_nearer_pole)
{
  const numerical::buffer<double> d               {-8.122808264515302e-13, 6.04530122336367e-12, 5.219248898251512e-06};
  const numerical::buffer<double> z               {4.2711462701151146e-10, 0.48318236791802455, 0.8755197309787659};
  numerical::buffer<double>       delta(3, double {});
  (void)numerical::detail::secular_root(d, z, 283.3625584139991, 0, numerical::detail::secular_iterations, delta.data());
  EXPECT(std::abs(delta[0] - -5.3584091596269844e-30) < 1e-14 * 5.4e-30);
  EXPECT(std::abs(delta[1] - 6.8575820498152e-12) < 1e-14 * 6.9e-12);
  const numerical::buffer<double> d6 {-0.8949247533967253, -0.16141637105958684, -0.0008046271488207429,
                                      -1.6560228279009447e-08, -6.869457203538978e-09, 0.9963928059764295};
  const numerical::buffer<double> z6 {-0.005944540988224872, -0.589814085218663, -0.016380413260955785,
                                      0.45405424328337657, 0.6675689734376589, -0.0014488724105117632};
  std::vector<double>       delta6(6);
  const double              root {numerical::detail::secular_root(d6, z6, 1.0448293818862207, 4, numerical::detail::secular_iterations,
                                                                  delta6.data())};
  EXPECT(std::abs(root - 0.9932959321048296) < 1e-14); // to a few rounding errors of the equation's terms
}

// The secular equations' iterations are bounded: one step does not reach a root.
TEST(the_secular_equation_bounds_its_iterations)
{
  const numerical::buffer<double> d               {0.0, 1.0, 2.0};
  const numerical::buffer<double> z               {0.6, 0.48, 0.64};
  numerical::buffer<double>       delta(3, double {});
  EXPECT_THROWS((void)numerical::detail::secular_root(d, z, 1.0, 0, 1, delta.data()), numerical::convergence_error);
  numerical::buffer<double> above(3, double       {}); // the singular values' equation likewise
  EXPECT_THROWS((void)numerical::detail::singular_secular_root(d, z, 0, 1, delta.data(), above.data()), numerical::convergence_error);
}

namespace {

  // Divide and conquer against implicit-shift QR on one matrix: the same singular values, orthonormal vectors,
  // and the matrix rebuilt, each to a few rounding errors of its order.
  template <typename T>
  bool svd_divide_and_conquer_agrees(const matrix<T>& a)
  {
    const double                tolerance {1e-12};
    const svd_decomposition<T>  fast      {a, numerical::svd_method::divide_and_conquer};
    const svd_decomposition<T>  qr        {a, numerical::svd_method::bidiagonal_qr};
    return approx_equal(fast.singular_values(), qr.singular_values(), tolerance) && orthonormality_error(fast.u()) < tolerance
           && orthonormality_error(fast.v()) < tolerance && approx_equal(reconstruct(fast), a, tolerance);
  }
} // namespace

// Past the order QR handles alone, so the halves merge (and a half with an extra column is squared by
// rotations first): a dense matrix; one whose bidiagonal has zeros on its diagonal (values near the zero pole,
// rotated into it); repeated singular values under a small coupling (close values rotated together); a
// rank-deficient one (negligible weights); and a complex one.
TEST(svd_divide_and_conquer_merges_and_deflates)
{
  const std::size_t   n {150};
  std::vector<double> dense(n * n);
  std::vector<double> repeated(n * n, 0.0);
  std::vector<double> deficient(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      dense[(i * n) + j]     = std::sin(static_cast<double>((i + 1) * (j + 2)));
      deficient[(i * n) + j] = (std::cos(static_cast<double>(i)) * std::sin(static_cast<double>(j)))
                               + (std::sin(static_cast<double>(2 * i)) * std::cos(static_cast<double>(3 * j)));
      repeated[(i * n) + j]  = (i == j ? static_cast<double>(1 + (i % 3)) : 0.0) + 1e-4;
    }
  }
  EXPECT(svd_divide_and_conquer_agrees(matrix<double> {n, n, dense}));
  EXPECT(svd_divide_and_conquer_agrees(matrix<double> {n, n, repeated}));
  EXPECT(svd_divide_and_conquer_agrees(matrix<double> {n, n, deficient}));
  numerical::buffer<double> d(n, 0.0);
  numerical::buffer<double> e(n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    d[i] = i % 5 == 2 ? 0.0 : std::cos(static_cast<double>(i));
    e[i] = i + 1 < n ? 1.0 / static_cast<double>(i + 2) : 0.0;
  }
  numerical::buffer<double> sigma;
  numerical::buffer<double> u;
  numerical::buffer<double> v;
  numerical::detail::bidiagonal_divide(d.data(), e.data(), n, 0, sigma, u, v);
  double worst {0.0}; // B v_j − σ_j u_j
  for (std::size_t j {0}; j < n; ++j) {
    for (std::size_t i {0}; i < n; ++i) {
      const double product {(d[i] * v[(i * n) + j]) + (i + 1 < n ? e[i] * v[((i + 1) * n) + j] : 0.0)};
      worst = std::max(worst, std::abs(product - (sigma[j] * u[(i * n) + j])));
    }
  }
  EXPECT(worst < 1e-13);
  EXPECT(std::ranges::is_sorted(sigma));
  // A row with neither entry at a split of a half with an extra column (no weight on either null vector), and a
  // leaf whose extra column and last diagonal entry are both zero (nothing to rotate).
  const std::size_t         r            {70};
  numerical::buffer<double> rd(r, double {});
  numerical::buffer<double> re(r, double {});
  for (std::size_t i {0}; i < r; ++i) {
    rd[i] = i == 16 || i == 17 ? 0.0 : std::cos(static_cast<double>(i));
    re[i] = i == 16 || i == 17 || i + 1 == r ? 0.0 : 1.0 / static_cast<double>(i + 2);
  }
  numerical::detail::bidiagonal_divide(rd.data(), re.data(), r, 0, sigma, u, v);
  worst = 0.0;
  for (std::size_t j {0}; j < r; ++j) {
    for (std::size_t i {0}; i < r; ++i) {
      const double product {(rd[i] * v[(i * r) + j]) + (i + 1 < r ? re[i] * v[((i + 1) * r) + j] : 0.0)};
      worst = std::max(worst, std::abs(product - (sigma[j] * u[(i * r) + j])));
    }
  }
  EXPECT(worst < 1e-13);
  EXPECT(orthonormality_error(matrix<double> {r, r, u}) < 1e-13 && orthonormality_error(matrix<double> {r, r, v}) < 1e-13);
  using c = std::complex<double>;
  const std::size_t m {60};
  std::vector<c>    z(m * (m + 7));
  for (std::size_t i {0}; i < z.size(); ++i) {
    z[i] = c {std::sin(static_cast<double>(i)), std::cos(static_cast<double>(3 * i))};
  }
  EXPECT(svd_divide_and_conquer_agrees(matrix<c> {m, m + 7, z}));
  // A zero matrix past the leaves: every arrow is zero (no weight anywhere, nothing to solve), its singular
  // values zeros and its vectors orthonormal.
  const svd_decomposition<double> zero {matrix<double> {70, 70, std::vector<double>(4900, 0.0)}};
  EXPECT(std::ranges::all_of(zero.singular_values(), [](double value) { return value == 0.0; }));
  EXPECT(orthonormality_error(zero.u()) < 1e-15 && orthonormality_error(zero.v()) < 1e-15);
  // Complex, already bidiagonal (no reflection needed on either side), and with no columns at all.
  const matrix<c>            bidiagonal {{c {1.0, 1.0}, c {0.0, 2.0}, c {}}, {c {}, c {3.0, 0.0}, c {1.0, -1.0}}, {c {}, c {}, c {0.0, -2.0}}};
  const svd_decomposition<c> two_sided  {bidiagonal};
  EXPECT(approx_equal(reconstruct(two_sided), bidiagonal, 1e-14));
  const svd_decomposition<c> none       {matrix<c> {3, 0, {}}};
  EXPECT(none.singular_values().size() == 0 && none.u().rows() == 3 && none.u().cols() == 0);
}

// Subnormal entries: a Householder vector or a phase computed among subnormal numbers is off unit length by the
// coarse grid's error, which no input scaling removes when one column alone is tiny. Every reflector and phase is
// scaled up first, exactly: the bases stay orthonormal.
TEST(subnormal_columns_keep_the_bases_orthonormal)
{
  using c = std::complex<double>;
  const std::size_t   n {40};
  std::vector<double> sym(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    sym[(i * n) + i] = 1.0 + (0.01 * static_cast<double>(i));
  }
  for (std::size_t i {1}; i < n; ++i) {
    sym[i * n] = sym[i] = 1e-320 * static_cast<double>((i % 7) + 1);
  }
  const symmetric_eigen tiny_column {matrix<double> {n, n, sym}};
  EXPECT(orthonormality_error(tiny_column.vectors()) < 1e-13);
  EXPECT(approx_equal(reconstruct(tiny_column), matrix<double> {n, n, sym}, 1e-13));
  std::vector<double> small(36);
  for (std::size_t i {0}; i < small.size(); ++i) {
    small[i] = 1e-318 * std::sin(static_cast<double>(i + 1));
  }
  const auto factored {numerical::qr(matrix<double> {6, 6, small})};
  EXPECT(orthonormality_error(factored.q()) < 1e-14);
  std::vector<c> small_complex(36);
  for (std::size_t i {0}; i < small_complex.size(); ++i) {
    small_complex[i] = c {small[i], 1e-318 * std::cos(static_cast<double>(i + 1))};
  }
  const auto factored_complex {numerical::qr(matrix<c> {6, 6, small_complex})};
  EXPECT(orthonormality_error(factored_complex.q()) < 1e-14);
  std::vector<double> bidiagonal(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    bidiagonal[(i * n) + i] = 1.0 + (0.01 * static_cast<double>(i));
    if (i > 0) {
      bidiagonal[i * n] = 1e-320 * static_cast<double>(i);
    }
  }
  const svd_decomposition<double> tiny_rows {matrix<double> {n, n, bidiagonal}};
  EXPECT(orthonormality_error(tiny_rows.u()) < 1e-13 && orthonormality_error(tiny_rows.v()) < 1e-13);
  std::vector<c> hermitian(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    hermitian[(i * n) + i] = c {1.0 + (0.01 * static_cast<double>(i)), 0.0};
    if (i + 1 < n) {
      hermitian[((i + 1) * n) + i] = c {1e-321, 1e-321} *static_cast<double>((i % 3) + 1);
      hermitian[(i * n) + i + 1]   = std::conj(hermitian[((i + 1) * n) + i]);
    }
  }
  const numerical::hermitian_eigen tiny_phases {matrix<c> {n, n, hermitian}};
  EXPECT(orthonormality_error(tiny_phases.vectors()) < 1e-13);
  std::vector<c> upper(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    upper[(i * n) + i] = c {1.0 + (0.01 * static_cast<double>(i)), 0.0};
    if (i + 1 < n) {
      upper[(i * n) + i + 1] = c {1e-321, 1e-321};
    }
  }
  const svd_decomposition<c> complex_tiny {matrix<c> {n, n, upper}};
  EXPECT(orthonormality_error(complex_tiny.v()) < 1e-13 && orthonormality_error(complex_tiny.u()) < 1e-13);
}

// eigh reads the lower triangle and the diagonal's real part, as numpy.linalg.eigh does: what lies elsewhere may
// be anything, a NaN included; a non-finite entry it reads is refused.
TEST(eigh_checks_only_what_it_reads)
{
  using c        = std::complex<double>;
  const double         nan       {std::numeric_limits<double>::quiet_NaN()};
  const matrix<double> upper_nan {{1.0, nan}, {2.0, 1.0}};
  EXPECT(approx_equal(symmetric_eigen {upper_nan}.values(), vector<double> {-1.0, 3.0}, 1e-14));
  EXPECT_THROWS(symmetric_eigen(matrix<double> {{1.0, 0.0}, {nan, 1.0}}), numerical::non_finite_error);
  EXPECT_THROWS(symmetric_eigen(matrix<double> {{1.0, 0.0}, {0.0, nan}}), numerical::non_finite_error);
  const matrix<c> imaginary_nan {{c {1.0, nan}, c {nan, nan}}, {c {2.0, 0.0}, c {1.0, 0.0}}};
  EXPECT(approx_equal(numerical::hermitian_eigen {imaginary_nan}.values(), vector<double> {-1.0, 3.0}, 1e-14));
  EXPECT_THROWS(numerical::hermitian_eigen(matrix<c> {{c {1.0, 0.0}, c {}}, {c {nan, 0.0}, c {1.0, 0.0}}}),
                numerical::non_finite_error);
}

// A norm summed plainly where its squares neither overflow nor underflow, and at scale where they would: the same
// norm, to rounding, from 1e-300 to 1e300, real and complex, and for a type summed at scale alone.
TEST(scaled_norm_is_exact_to_rounding_at_every_scale)
{
  for (const double size : {1e-300, 1e-160, 1.0, 1e160, 1e300}) {
    numerical::buffer<double>               real(37, double                  {});
    numerical::buffer<std::complex<double>> complex(37, std::complex<double> {});
    numerical::buffer<long double>          wide(37, 0.0L);
    double                                  want                             {0.0}; // Σ (3 + i mod 5)², at unit size
    for (std::size_t i {0}; i < real.size(); ++i) {
      const double unit {3.0 + static_cast<double>(i % 5)};
      real[i]     = unit * size;
      complex[i]  = std::complex<double> {unit * 0.6, unit * 0.8} *size;
      wide[i]     = static_cast<long double>(unit * size);
      want       += unit * unit;
    }
    want = std::sqrt(want) * size;
    EXPECT(std::abs(numerical::detail::scaled_norm(real) - want) <= 1e-14 * want);
    EXPECT(std::abs(numerical::detail::scaled_norm(complex) - want) <= 1e-14 * want);
    EXPECT(std::abs(numerical::detail::scaled_norm(wide) - want) <= 1e-14 * want);
  }
  EXPECT(numerical::detail::scaled_norm(numerical::buffer<double>(3, 0.0)) == 0.0);
}

// Divide and conquer called on a tridiagonal far from unit size: it works on the tridiagonal scaled to it, by an
// exact power of two, so its deflation tolerance stays relative.
TEST(divide_and_conquer_is_relative_to_the_tridiagonal_size)
{
  for (const double size : {1e-15, 1e15}) {
    const std::size_t         n {80};
    std::vector<double>       d(n);
    numerical::buffer<double> e(n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      d[i] = size * std::cos(static_cast<double>(i));
      e[i] = size * (i + 1 < n ? 1.0 / static_cast<double>(i + 2) : 0.0);
    }
    numerical::buffer<double> values(d.begin(), d.end());
    numerical::buffer<double> q;
    numerical::detail::divide_and_conquer(values.data(), e.data(), n, q);
    double worst {0.0}; // ‖T q − λ q‖ over ‖T‖
    for (std::size_t j {0}; j < n; ++j) {
      for (std::size_t i {0}; i < n; ++i) {
        const double tq {(d[i] * q[(i * n) + j]) + (i > 0 ? e[i - 1] * q[((i - 1) * n) + j] : 0.0)
                         + (i + 1 < n ? e[i] * q[((i + 1) * n) + j] : 0.0)};
        worst = std::max(worst, std::abs(tq - (values[j] * q[(i * n) + j])) / size);
      }
    }
    EXPECT(worst < 1e-13);
  }
}

// The symmetric product of the tridiagonal reduction on every path this processor runs (its row kernel there, the
// portable one's weight off it): the same decomposition to rounding, A V = V Λ.
TEST(eigh_runs_every_kernel_path)
{
  const std::size_t   n {48};
  std::vector<double> entries(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      entries[(i * n) + j] = entries[(j * n) + i] = std::sin(static_cast<double>((i * 31) + (j * 17)));
    }
  }
  const matrix<double> a {n, n, entries};
  for (const numerical::gemm_path path : {numerical::gemm_path::portable, numerical::gemm_path::neon, numerical::gemm_path::avx2,
                                          numerical::gemm_path::avx512, numerical::gemm_path::amx}) {
    if (numerical::limit_gemm_path(path) != path) {
      continue;
    }
    const numerical::symmetric_eigen eigen {a};
    double                           worst {0.0};
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        double av {0.0};
        for (std::size_t k {0}; k < n; ++k) {
          av += a(i, k) * eigen.vectors()(k, j);
        }
        worst = std::max(worst, std::abs(av - (eigen.vectors()(i, j) * eigen.values()[j])));
      }
    }
    EXPECT(worst < 1e-12 * static_cast<double>(n));
  }
  (void)numerical::limit_gemm_path(numerical::gemm_path::amx);
}

// A graded symmetric matrix, scaled to its largest entry yet spanning 1e-200 to 1: a QL shift's ratio reaches 5e199,
// whose square overflows, so a rotation's length is taken without squaring there. Both iterations find every
// eigenvalue, A V = V Λ to rounding of the largest.
TEST(eigh_of_a_graded_matrix)
{
  const matrix<double> two {{1e-200, 1e-200}, {1e-200, 1.0}};
  for (const numerical::eigen_method method : {numerical::eigen_method::tridiagonal_ql, numerical::eigen_method::divide_and_conquer}) {
    const numerical::symmetric_eigen eigen {two, method};
    EXPECT(std::abs(eigen.values()[0] - 1e-200) <= 1e-214 && std::abs(eigen.values()[1] - 1.0) <= 1e-15);
  }
  for (const std::size_t n : {std::size_t {5}, std::size_t {40}}) {
    std::vector<double> entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j <= i; ++j) {
        const double scale {std::pow(10.0, -200.0 * static_cast<double>(n - 1 - i) / static_cast<double>(n - 1))
                            * std::pow(10.0, -200.0 * static_cast<double>(n - 1 - j) / static_cast<double>(n - 1))};
        entries[(i * n) + j] = entries[(j * n) + i] = scale * (i == j ? 2.0 : std::sin(static_cast<double>((i * 7) + j)));
      }
    }
    const matrix<double> a {n, n, entries};
    for (const numerical::eigen_method method : {numerical::eigen_method::tridiagonal_ql, numerical::eigen_method::divide_and_conquer}) {
      const numerical::symmetric_eigen eigen {a, method};
      double                           worst {0.0};
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t j {0}; j < n; ++j) {
          double av {0.0};
          for (std::size_t k {0}; k < n; ++k) {
            av += a(i, k) * eigen.vectors()(k, j);
          }
          worst = std::max(worst, std::abs(av - (eigen.vectors()(i, j) * eigen.values()[j])));
        }
      }
      EXPECT(std::isfinite(worst) && worst < 1e-12 * static_cast<double>(n));
    }
  }
}

// The singular values without the vectors are the decomposition's, for every shape, a complex matrix, a zero one, and
// one far past the range where squares overflow; the rank follows from them.
TEST(symmetric_eigenvalues_alone_are_the_decompositions)
{
  // Fixed seed: the matrices are part of the test, so a failure names the same one every run.
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed)
  std::mt19937_64                  generator {11};
  std::normal_distribution<double> normal;
  for (const std::size_t n : {std::size_t {1}, std::size_t {3}, std::size_t {40}, std::size_t {150}}) {
    std::vector<double>               real(n * n);
    std::vector<std::complex<double>> complex(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j <= i; ++j) {
        real[(i * n) + j]    = normal(generator);
        real[(j * n) + i]    = real[(i * n) + j];
        complex[(i * n) + j] = i == j ? std::complex<double> {normal(generator), 0.0} : std::complex<double> {normal(generator), normal(generator)};
        complex[(j * n) + i] = std::conj(complex[(i * n) + j]);
      }
    }
    const matrix<double>               a(n, n, real);
    const matrix<std::complex<double>> h(n, n, complex);
    const vector<double>               alone           {numerical::symmetric_eigenvalues(a)};
    const vector<double>               hermitian_alone {numerical::symmetric_eigenvalues(h)};
    const numerical::symmetric_eigen   full            {a};
    const numerical::hermitian_eigen   hermitian_full  {h};
    for (std::size_t i {0}; i < n; ++i) {
      EXPECT(std::abs(alone[i] - full.values()[i]) <= 1e-12 * static_cast<double>(n));
      EXPECT(std::abs(hermitian_alone[i] - hermitian_full.values()[i]) <= 1e-12 * static_cast<double>(n));
      EXPECT(i == 0 || alone[i - 1] <= alone[i]);
    }
  }
  EXPECT(numerical::symmetric_eigenvalues(matrix<double>(0, 0, std::vector<double> {})).size() == 0);
  const vector<double> scaled {numerical::symmetric_eigenvalues(matrix<double> {{2e200, 0.0}, {0.0, -3e200}})};
  EXPECT(std::abs(scaled[0] + 3e200) <= 1e-14 * 3e200 && std::abs(scaled[1] - 2e200) <= 1e-14 * 3e200);
  const vector<double> zero   {numerical::symmetric_eigenvalues(matrix<double> {{0.0, 0.0}, {0.0, 0.0}})};
  EXPECT(zero[0] == 0.0 && zero[1] == 0.0);
  EXPECT_THROWS(numerical::symmetric_eigenvalues(matrix<double> {{1.0, 2.0, 3.0}}), numerical::dimension_error);
  EXPECT_THROWS(numerical::symmetric_eigenvalues(matrix<double> {{1.0, 0.0}, {std::nan(""), 1.0}}), numerical::non_finite_error);
}

// A symmetric tridiagonal's eigenvalues alone and with their vectors are the dense matrix's, at orders on both sides of
// the divide-and-conquer leaf and at scales past the range of squares; the vectors orthonormal and each its value's. Its
// last two thirds by bisection, and their indices from a range of values, as dstebz selects them; the zero matrix's
// interval bisected down to adjacent doubles, a zero pivot of Sturm's sequence, an empty range, bad indices refused.
TEST(tridiagonal_eigen_is_the_dense_matrix_s)
{
  // Fixed seed: the matrices are part of the test, so a failure names the same one every run.
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed)
  std::mt19937_64                  generator {29};
  std::normal_distribution<double> normal;
  for (const double scale : {1.0, 1e300, 1e-300}) {
    for (const std::size_t n : {std::size_t {1}, std::size_t {2}, std::size_t {7}, std::size_t {60}, std::size_t {130}}) {
      std::vector<double> d(n);
      std::vector<double> e(n - 1);
      std::vector<double> dense(n * n, 0.0);
      for (std::size_t i {0}; i < n; ++i) {
        d[i]                 = scale * normal(generator);
        dense[(i * n) + i]   = d[i];
        if (i + 1 < n) {
          e[i]                     = scale * normal(generator);
          dense[(i * n) + i + 1]   = e[i];
          dense[((i + 1) * n) + i] = e[i];
        }
      }
      const vector<double> expected {numerical::symmetric_eigenvalues(matrix<double>(n, n, dense))};
      const vector<double> alone    {numerical::tridiagonal_eigenvalues(vector<double> {d}, vector<double> {e})};
      const vector<double> chosen   {numerical::tridiagonal_eigenvalues(vector<double> {d}, vector<double> {e}, n / 3, n - 1)}; // by bisection
      const double         below    {n / 3 == 0 ? expected[0] - scale : (expected[(n / 3) - 1] + expected[n / 3]) / 2.0};       // between neighbours
      const auto [first, last] {numerical::tridiagonal_eigenvalue_range(vector<double> {d}, vector<double> {e}, below, expected[n - 1] + scale)};
      EXPECT(std::cmp_equal(first, n / 3) && std::cmp_equal(last, n - 1));
      const auto [values, vectors] {numerical::tridiagonal_eigen(vector<double> {d}, vector<double> {e})};
      const double tolerance        {1e-12 * static_cast<double>(n) * std::max(std::abs(expected[0]), std::abs(expected[n - 1]))};
      for (std::size_t j {0}; j < n; ++j) {
        EXPECT(std::abs(alone[j] - expected[j]) <= tolerance);
        EXPECT(j < n / 3 || std::abs(chosen[j - (n / 3)] - expected[j]) <= tolerance);
        EXPECT(std::abs(values[j] - expected[j]) <= tolerance);
        EXPECT(j == 0 || (alone[j - 1] <= alone[j] && values[j - 1] <= values[j]));
        for (std::size_t r {0}; r < n; ++r) { // (T v)_r − λ v_r, and vᵀ w over the other columns
          double residual {(d[r] * vectors(r, j)) - (values[j] * vectors(r, j))};
          residual += r > 0 ? e[r - 1] * vectors(r - 1, j) : 0.0;
          residual += r + 1 < n ? e[r] * vectors(r + 1, j) : 0.0;
          EXPECT(std::abs(residual) <= tolerance);
        }
        for (std::size_t k {0}; k < n; ++k) {
          double dot {0.0};
          for (std::size_t r {0}; r < n; ++r) {
            dot += vectors(r, j) * vectors(r, k);
          }
          EXPECT(std::abs(dot - (j == k ? 1.0 : 0.0)) <= 1e-12 * static_cast<double>(n));
        }
      }
    }
  }
  EXPECT(numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {}}, vector<double> {std::vector<double> {}}).size() == 0);
  EXPECT(numerical::tridiagonal_eigen(vector<double> {std::vector<double> {}}, vector<double> {std::vector<double> {}}).second.rows() == 0);
  const vector<double> zero {numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {0.0, 0.0}}, vector<double> {std::vector<double> {0.0}})};
  EXPECT(zero[0] == 0.0 && zero[1] == 0.0);
  // bisection of the zero matrix's interval of 4 pivmin down to adjacent doubles; a zero pivot taken as −pivmin
  const vector<double> zero_chosen {numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {0.0, 0.0}}, vector<double> {std::vector<double> {0.0}}, 0, 1)};
  EXPECT(std::abs(zero_chosen[0]) <= 1e-300 && std::abs(zero_chosen[1]) <= 1e-300);
  const vector<double> pivot       {numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {1.0, 1.0}}, vector<double> {std::vector<double> {1.0}}, 0, 0)};
  EXPECT(std::abs(pivot[0]) <= 1e-15); // eigenvalues 0 and 2: Sturm's count at x = 1 meets a zero pivot
  const auto [none_first, none_last] {numerical::tridiagonal_eigenvalue_range(vector<double> {std::vector<double> {1.0, 3.0}}, vector<double> {std::vector<double> {0.0}}, 1.5, 2.5)};
  EXPECT(none_last < none_first);
  const auto [empty_first, empty_last] {numerical::tridiagonal_eigenvalue_range(vector<double> {std::vector<double> {}}, vector<double> {std::vector<double> {}}, 0.0, 1.0)};
  EXPECT(empty_last < empty_first);
  EXPECT_THROWS(numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {1.0, 2.0}}, vector<double> {std::vector<double> {0.0}}, 1, 0), numerical::dimension_error);
  EXPECT_THROWS(numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {1.0, 2.0}}, vector<double> {std::vector<double> {0.0}}, 0, 2), numerical::dimension_error);
  EXPECT_THROWS(numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {1.0, 2.0}}, vector<double> {std::vector<double> {1.0, 2.0}}),
                numerical::dimension_error);
  EXPECT_THROWS(numerical::tridiagonal_eigen(vector<double> {std::vector<double> {}}, vector<double> {std::vector<double> {1.0}}), numerical::dimension_error);
  EXPECT_THROWS(numerical::tridiagonal_eigenvalues(vector<double> {std::vector<double> {1.0, std::nan("")}}, vector<double> {std::vector<double> {1.0}}),
                numerical::non_finite_error);
  EXPECT_THROWS(numerical::tridiagonal_eigen(vector<double> {std::vector<double> {1.0, 2.0}}, vector<double> {std::vector<double> {INFINITY}}),
                numerical::non_finite_error);
}

TEST(singular_values_alone_are_the_decompositions)
{
  // Fixed seed: the matrices are part of the test, so a failure names the same one every run.
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed)
  std::mt19937_64                  generator {7};
  std::normal_distribution<double> normal;
  for (const auto& [rows, cols] : std::vector<std::pair<std::size_t, std::size_t>> {{1, 1}, {4, 4}, {9, 4}, {4, 9},
         {150, 150}, {200, 140}, {140, 200}}) {
    std::vector<double> entries(rows * cols);
    for (double& x : entries) {
      x = normal(generator);
    }
    const matrix<double>                       a(rows, cols, entries);
    const vector<double>                       alone         {numerical::singular_values(a)};
    const numerical::svd_decomposition<double> decomposition {a};
    const vector<double>&                      full          {decomposition.singular_values()};
    EXPECT(alone.size() == std::min(rows, cols));
    for (std::size_t i {0}; i < alone.size(); ++i) {
      EXPECT(std::abs(alone[i] - full[i]) <= 1e-13 * full[0]);
    }
  }
  const matrix<std::complex<double>>                       c                     {{{1.0, 2.0}, {0.0, -1.0}}, {{3.0, 0.5}, {2.0, 2.0}}, {{-1.0, 1.0}, {0.5, 0.0}}};
  const vector<double>                                     complex_alone         {numerical::singular_values(c)};
  const numerical::svd_decomposition<std::complex<double>> complex_decomposition {c};
  const vector<double>&                                    complex_full          {complex_decomposition.singular_values()};
  EXPECT(std::abs(complex_alone[0] - complex_full[0]) <= 1e-13 * complex_full[0]
         && std::abs(complex_alone[1] - complex_full[1]) <= 1e-13 * complex_full[0]);
  const vector<double> zero {numerical::singular_values(matrix<double> {{0.0, 0.0}, {0.0, 0.0}})};
  EXPECT(zero[0] == 0.0 && zero[1] == 0.0);
  // Already bidiagonal, a zero inside its diagonal: the iteration splits there, and with no basis records nothing.
  const matrix<double> split       {{1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 1.0}}; // σ = √2, √2, 0
  const vector<double> split_alone {numerical::singular_values(split)};
  EXPECT(std::abs(split_alone[0] - std::sqrt(2.0)) <= 1e-15 && std::abs(split_alone[1] - std::sqrt(2.0)) <= 1e-15
         && std::abs(split_alone[2]) <= 1e-15);
  EXPECT(split_alone == numerical::svd_decomposition<double> {split}.singular_values());
  const vector<double> huge {numerical::singular_values(matrix<double> {{3e200, 0.0}, {0.0, 4e200}})};
  EXPECT(std::abs(huge[0] - 4e200) <= 1e-14 * 4e200 && std::abs(huge[1] - 3e200) <= 1e-14 * 4e200);
  EXPECT_EQ(numerical::matrix_rank(matrix<double> {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}), 1U);
  EXPECT_THROWS((void)numerical::singular_values(matrix<double> {{1.0, std::nan("")}}), numerical::non_finite_error);
}

// least_squares adds NumPy's residuals, rank and singular values to lstsq's solution: the residual sums of squares for a
// tall matrix of full column rank, one per right-hand side, and none for a square, wide or rank-deficient one.
TEST(least_squares_reports_what_numpy_lstsq_reports)
{
  const matrix<double>                            tall  {{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
  const matrix<double>                            b     {{1.0, 2.0}, {1.0, 0.0}, {1.0, 1.0}};
  const numerical::least_squares_solution<double> found {numerical::least_squares(tall, b)};
  EXPECT(approx_equal(found.solution, numerical::lstsq(tall, b)));
  EXPECT_EQ(found.rank, 2U);
  EXPECT(found.residuals.size() == 2);
  for (std::size_t c {0}; c < 2; ++c) { // ‖b − A x‖² per column, from the solution
    double sum {0.0};
    for (std::size_t i {0}; i < 3; ++i) {
      const double r {b(i, c) - ((tall(i, 0) * found.solution(0, c)) + (tall(i, 1) * found.solution(1, c)))};
      sum += r * r;
    }
    EXPECT(std::abs(found.residuals[c] - sum) <= 1e-14);
  }
  EXPECT(approx_equal(found.singular_values, numerical::singular_values(tall)));
  // From the QR's R of A over a power of two, scaled back: a matrix far from 1 keeps its singular values.
  const matrix<double> large        {{3e10, 0.0}, {0.0, 4e10}, {0.0, 0.0}};
  const vector<double> large_values {numerical::least_squares(large, matrix<double> {{1.0}, {1.0}, {1.0}}).singular_values};
  EXPECT(large_values[0] == 4e10 && large_values[1] == 3e10);
  EXPECT(numerical::least_squares(matrix<double> {{2.0, 1.0}, {1.0, 3.0}}, matrix<double> {{1.0}, {2.0}}).residuals.size() == 0);
  // A coarse cutoff (single precision's) that the Frobenius bound on R misses: R's singular values decide, and the QR
  // solution stands where they clear the margin (all three 1 here, the bound 1/√3 against √3 times 0.5); where one
  // does not (0.3 against 0.5), the decomposition answers. Each the SVD's solution.
  const matrix<double> unit  {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}};
  const matrix<double> lower {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 0.3}, {0.0, 0.0, 0.0}};
  const matrix<double> rhs   {{1.0}, {2.0}, {3.0}, {4.0}};
  for (const matrix<double>* m : {&unit, &lower}) {
    const numerical::least_squares_solution<double> coarse {numerical::least_squares(*m, rhs, numerical::rank_cutoff::relative(5e-3))};
    EXPECT(coarse.rank == 3 && approx_equal(coarse.solution, numerical::lstsq(*m, rhs)));
    EXPECT(approx_equal(coarse.singular_values, numerical::singular_values(*m)));
  }
  EXPECT(numerical::least_squares(matrix<double> {{1.0, 2.0, 3.0}}, matrix<double> {{1.0}}).residuals.size() == 0);
  const numerical::least_squares_solution<double> deficient {
    numerical::least_squares(matrix<double> {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}, matrix<double> {{1.0}, {0.0}, {1.0}})};
  EXPECT(deficient.rank == 1 && deficient.residuals.size() == 0);
  const matrix<std::complex<double>>                            c             {{{1.0, 1.0}}, {{0.0, 2.0}}, {{1.0, 0.0}}};
  const numerical::least_squares_solution<std::complex<double>> complex_found {
    numerical::least_squares(c, matrix<std::complex<double>> {{{1.0, 0.0}}, {{0.0, 0.0}}, {{0.0, 1.0}}})};
  EXPECT(complex_found.rank == 1 && complex_found.residuals.size() == 1 && complex_found.residuals[0] > 0.0);
  EXPECT_THROWS((void)numerical::least_squares(tall, matrix<double> {{1.0}}), numerical::dimension_error);
}

// A matrix without rows or columns decomposes into empty factors of NumPy's shapes, each method, thin or full: 0 × 0
// read the largest of no band of rows.
TEST(svd_of_empty_matrices_has_empty_factors)
{
  for (const auto method : {numerical::svd_method::divide_and_conquer, numerical::svd_method::bidiagonal_qr,
                            numerical::svd_method::jacobi}) {
    for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {0, 0}, {0, 3}, {3, 0}}) {
      for (const bool full : {false, true}) {
        const matrix<double>                       a   {rows, cols, std::vector<double> {}};
        const numerical::svd_decomposition<double> svd {a, method, full};
        const std::size_t                          k   {std::min(rows, cols)};
        EXPECT(svd.singular_values().size() == 0);
        EXPECT(svd.u().rows() == rows && svd.u().cols() == (full ? rows : k));
        EXPECT(svd.v().rows() == cols && svd.v().cols() == (full ? cols : k));
      }
    }
  }
}

// A decomposition of an expiring matrix, scaled in its own storage, gives the bits of the decomposition of a constant
// one: svd of tall, wide and square matrices by each method (complex too), symmetric_eigen by each method (its upper
// triangle holding values it must not read), eigen_decomposition with its vectors on both sides.
template <typename T>
numerical::matrix<T> drawn_matrix(std::size_t rows,
                                  std::size_t cols,
                                  unsigned    seed)
{
  std::mt19937_64     generator {seed};
  std::vector<double> parts(2 * rows * cols);
  for (double& part : parts) {
    part = std::ldexp(static_cast<double>(generator() >> 11U), -53) - 0.5;
  }
  std::vector<T> entries(rows * cols);
  for (std::size_t e {0}; e < entries.size(); ++e) {
    if constexpr (numerical::detail::split_complex<T>) {
      using R    = T::value_type;
      entries[e] = T {static_cast<R>(parts[2 * e]), static_cast<R>(parts[(2 * e) + 1])};
    }
    else {
      entries[e] = static_cast<T>(parts[2 * e]);
    }
  }
  return numerical::matrix<T> {rows, cols, entries};
}

template <typename T>
bool expiring_svd_has_the_bits_of_a_constant_one()
{
  bool all {true};
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {9, 5}, {5, 9}, {7, 7}}) {
    for (const numerical::svd_method method : {numerical::svd_method::divide_and_conquer, numerical::svd_method::bidiagonal_qr, numerical::svd_method::jacobi}) {
      for (const bool full : {false, true}) {
        const numerical::matrix<T>            a        {drawn_matrix<T>(rows, cols, 7U)};
        const numerical::svd_decomposition<T> constant {a, method, full};
        const numerical::svd_decomposition<T> expiring {drawn_matrix<T>(rows, cols, 7U), method, full};
        all = all && constant.singular_values() == expiring.singular_values() && constant.u() == expiring.u() && constant.v() == expiring.v();
      }
    }
  }
  return all;
}

TEST(a_decomposition_of_an_expiring_matrix_has_the_bits_of_a_constant_one)
{
  EXPECT(expiring_svd_has_the_bits_of_a_constant_one<double>());
  EXPECT(expiring_svd_has_the_bits_of_a_constant_one<std::complex<double>>());
  constexpr std::size_t           order             {11};
  std::vector<double>             lower(order * order);
  const numerical::matrix<double> drawn             {drawn_matrix<double>(order, order, 3U)};
  for (std::size_t i {0}; i < order; ++i) {
    for (std::size_t j {0}; j < order; ++j) {
      lower[(i * order) + j] = j <= i ? drawn(i, j) : 1e300; // above the diagonal: never read
    }
  }
  const numerical::matrix<double> symmetric {order, order, lower};
  for (const numerical::eigen_method method : {numerical::eigen_method::divide_and_conquer, numerical::eigen_method::tridiagonal_ql, numerical::eigen_method::jacobi}) {
    const numerical::symmetric_eigen constant {symmetric, method};
    const numerical::symmetric_eigen expiring {numerical::matrix<double> {symmetric}, method};
    EXPECT(constant.values() == expiring.values() && constant.vectors() == expiring.vectors());
  }
  const numerical::matrix<double>                   square                    {drawn_matrix<double>(13, 13, 5U)};
  const numerical::eigen_decomposition<double>      constant                  {square, true, true};
  const numerical::eigen_decomposition<double>      expiring                  {numerical::matrix<double> {square}, true, true};
  EXPECT(constant.values() == expiring.values() && constant.vectors() == expiring.vectors() && constant.left_vectors() == expiring.left_vectors());
  const numerical::matrix<std::complex<double>>              complex_square   {drawn_matrix<std::complex<double>>(6, 6, 9U)};
  const numerical::eigen_decomposition<std::complex<double>> complex_constant {complex_square};
  const numerical::eigen_decomposition<std::complex<double>> complex_expiring {numerical::matrix<std::complex<double>> {complex_square}};
  EXPECT(complex_constant.values() == complex_expiring.values() && complex_constant.vectors() == complex_expiring.vectors());
}

// Divide and conquer on Wilkinson's W61 (diagonal |−30|…|30|, ones beside it): its residual ‖T V − V Λ‖_F within
// 0.15 n ε ‖T‖, LAPACK's dstevd's level (0.098); leaves of 32 rows by QL left it at 0.22, those of 25 (dstedc's
// smlsiz) at 0.10.
TEST(divide_and_conquer_holds_lapacks_residual_on_wilkinsons_w61)
{
  constexpr std::size_t n {61};
  std::vector<double>   entries(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    entries[(i * n) + i] = std::abs(static_cast<double>(i) - 30.0);
    if (i + 1 < n) {
      entries[(i * n) + i + 1]   = 1.0;
      entries[((i + 1) * n) + i] = 1.0;
    }
  }
  const numerical::matrix<double>  t       {n, n, entries};
  const numerical::symmetric_eigen e       {t};
  long double                      squares {0.0L};
  for (std::size_t j {0}; j < n; ++j) {
    for (std::size_t i {0}; i < n; ++i) {
      // (d_i − λ) v_i first, its difference exact where v_i is large (λ near d_i), then the neighbours times 1.
      long double r {(static_cast<long double>(t(i, i)) - e.values()[j]) * e.vectors()(i, j)};
      if (i > 0) {
        r += e.vectors()(i - 1, j);
      }
      if (i + 1 < n) {
        r += e.vectors()(i + 1, j);
      }
      squares += r * r;
    }
  }
  const long double norm {32.0L}; // the largest row sum: 30 + 1 + 1
  EXPECT(std::sqrt(squares) / (norm * n * std::numeric_limits<double>::epsilon()) < 0.15L);
}

// The QR's look-ahead (from three threads, the next panel factorised while the other threads update the columns past
// it) gives the bits of one thread: tall, wide and square, real and complex, past several panels.
template <typename T>
bool qr_has_the_bits_of_one_thread()
{
  bool all {true};
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t> {150, 130}, {90, 170}, {129, 129}, {300, 41}}) {
    const numerical::matrix<T> a               {drawn_matrix<T>(rows, cols, 21U)};
    numerical::set_max_threads(1);
    const numerical::qr_decomposition<T> alone {a};
    for (const std::size_t threads : {std::size_t {2}, std::size_t {3}, std::size_t {4}, std::size_t {8}}) {
      numerical::set_max_threads(threads);
      const numerical::qr_decomposition<T> shared {a};
      all = all && shared.q() == alone.q() && shared.r() == alone.r();
    }
  }
  numerical::set_max_threads(0);
  return all;
}

TEST(the_qr_look_ahead_gives_the_bits_of_one_thread)
{
  EXPECT(qr_has_the_bits_of_one_thread<double>());
  EXPECT(qr_has_the_bits_of_one_thread<std::complex<double>>());
}

// solve_triangular: op(A) X = B to rounding for every triangle, operation and diagonal, real and complex, single and
// double, orders past one block of rows (64) and several right-hand sides; the other triangle never read (a NaN there
// changes nothing); a zero on the diagonal named by its row, as SciPy's message; the errors of shape and of NaN.
template <typename T>
bool triangular_solves_hold()
{
  using R = decltype(std::abs(T {}));
  bool all {true};
  for (const std::size_t n : {std::size_t {1}, std::size_t {5}, std::size_t {64}, std::size_t {65}, std::size_t {130}}) {
    for (const std::size_t k : {std::size_t {1}, std::size_t {3}, std::size_t {70}}) {
      for (const bool lower : {true, false}) {
        for (const numerical::triangular_op op : {numerical::triangular_op::none, numerical::triangular_op::transpose, numerical::triangular_op::adjoint}) {
          for (const bool unit : {false, true}) {
            const numerical::matrix<T> drawn {drawn_matrix<T>(n, n, 13U)};
            std::vector<T>             entries(n * n);
            for (std::size_t i {0}; i < n; ++i) {
              for (std::size_t j {0}; j < n; ++j) {
                const bool outside {lower ? j > i : j < i};
                entries[(i * n) + j] = outside ? T(std::numeric_limits<R>::quiet_NaN()) : drawn(i, j) + (i == j ? T(R(n)) : T {}); // never read; well conditioned
              }
            }
            const numerical::matrix<T> a     {n, n, entries};
            const numerical::matrix<T> b     {drawn_matrix<T>(n, k, 17U)};
            const numerical::matrix<T> x     {numerical::solve_triangular(a, b, lower, op, unit)};
            double                     worst {0.0};
            for (std::size_t i {0}; i < n; ++i) {
              for (std::size_t c {0}; c < k; ++c) {
                T sum {};
                for (std::size_t j {0}; j < n; ++j) {
                  const std::size_t r      {op == numerical::triangular_op::none ? i : j};
                  const std::size_t s      {op == numerical::triangular_op::none ? j : i};
                  const bool        inside {lower ? s <= r : s >= r};
                  if (!inside) {
                    continue;
                  }
                  T entry {r == s && unit ? T(1) : a(r, s)};
                  if (op == numerical::triangular_op::adjoint) {
                    entry = numerical::detail::conj_of(entry);
                  }
                  sum += entry * x(j, c);
                }
                worst = std::max(worst, static_cast<double>(std::abs(sum - b(i, c))));
              }
            }
            double largest {1.0}; // a unit diagonal lets X grow: the residual bound scales with it
            for (std::size_t e {0}; e < n * k; ++e) {
              largest = std::max(largest, static_cast<double>(std::abs(*(x.begin() + static_cast<std::ptrdiff_t>(e)))));
            }
            all = all && worst < 64.0 * static_cast<double>(n) * largest * static_cast<double>(std::numeric_limits<R>::epsilon());
          }
        }
      }
    }
  }
  return all;
}

namespace {

  //! \brief The errors of solve_triangular in \p T: a zero on the diagonal (none with a unit diagonal), an infinite or NaN
  //!        entry of the triangle read or of the right-hand side, not one of the triangle left unread.
  template <typename T>
  bool triangular_errors_hold()
  {
    const T                    nan       {static_cast<T>(std::numeric_limits<double>::quiet_NaN())};
    const numerical::matrix<T> singular  {2, 2, std::vector<T> {T {2}, T {}, T {1}, T {}}};
    const numerical::matrix<T> rhs       {2, 1, std::vector<T> {T {2}, T {1}}};
    const numerical::matrix<T> lower_nan {2, 2, std::vector<T> {T {1}, T {}, nan, T {1}}};
    const numerical::matrix<T> rhs_nan   {2, 1, std::vector<T> {T {1}, nan}};
    bool                       held      {true};
    try {
      (void)numerical::solve_triangular(singular, rhs, true);
      held = false;
    }
    catch (const numerical::singular_matrix_error&) {}
    const numerical::matrix<T> unit {numerical::solve_triangular(singular, rhs, true, numerical::triangular_op::none, true)};
    held = held && unit(0, 0) == T {2} && unit(1, 0) == T {-1};
    try {
      (void)numerical::solve_triangular(lower_nan, rhs, true);
      held = false;
    }
    catch (const numerical::non_finite_error&) {}
    try {
      (void)numerical::solve_triangular(singular, rhs_nan, true, numerical::triangular_op::none, true);
      held = false;
    }
    catch (const numerical::non_finite_error&) {}
    return held && numerical::solve_triangular(lower_nan, rhs, false).rows() == 2;
  }
} // namespace

TEST(solve_triangular_solves_every_triangle_and_operation)
{
  EXPECT(triangular_errors_hold<double>());
  EXPECT(triangular_errors_hold<float>());
  EXPECT(triangular_errors_hold<std::complex<double>>());
  EXPECT(triangular_solves_hold<double>());
  EXPECT(triangular_solves_hold<float>());
  EXPECT(triangular_solves_hold<std::complex<double>>());
  // The columns' blocks on the threads (300 columns) and the products' threads (40): the bits of one thread.
  for (const std::size_t k : {std::size_t {300}, std::size_t {40}}) {
    const numerical::matrix<double> a      {drawn_matrix<double>(150, 150, 3U)};
    const numerical::matrix<double> b      {drawn_matrix<double>(150, k, 4U)};
    numerical::set_max_threads(1);
    const numerical::matrix<double> alone  {numerical::solve_triangular(a, b, true)};
    numerical::set_max_threads(0);
    const numerical::matrix<double> shared {numerical::solve_triangular(a, b, true)};
    EXPECT(std::equal(alone.begin(), alone.end(), shared.begin()));
  }
  const auto                      ones {[](std::size_t rows, std::size_t cols) { return numerical::matrix<double> {rows, cols, std::vector<double>(rows * cols, 1.0)}; }};
  const numerical::matrix<double> a {3, 3, std::vector<double> {2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0}};
  const numerical::vector<double> b {std::vector<double> {2.0, 1.0, 3.0}};
  EXPECT_THROWS(numerical::solve_triangular(a, b, true), numerical::singular_matrix_error);
  try {
    (void)numerical::solve_triangular(a, b, true);
  }
  catch (const numerical::singular_matrix_error& error) {
    EXPECT(std::string {error.what()} == "singular matrix: resolution failed at diagonal 2");
  }
  const numerical::vector<double> unit {numerical::solve_triangular(a, b, true, numerical::triangular_op::none, true)};
  EXPECT(unit[0] == 2.0 && unit[1] == -1.0 && unit[2] == 3.0 - 8.0 + 5.0);
  EXPECT_THROWS(numerical::solve_triangular(ones(2, 3), ones(2, 1), true), numerical::dimension_error);
  EXPECT_THROWS(numerical::solve_triangular(ones(2, 2), ones(3, 1), true), numerical::dimension_error);
  numerical::matrix<double> with_nan {2, 2, std::vector<double> {1.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 1.0}};
  EXPECT_THROWS(numerical::solve_triangular(with_nan, ones(2, 1), true), numerical::non_finite_error);
  EXPECT(numerical::solve_triangular(with_nan, numerical::matrix<double> {2, 1, std::vector<double> {1.0, 2.0}}, false).cols() == 1);
  EXPECT_THROWS(numerical::solve_triangular(numerical::matrix<double> {2, 2, std::vector<double> {1.0, 0.0, 0.0, 1.0}},
                                            numerical::matrix<double> {2, 1, std::vector<double> {1.0, std::numeric_limits<double>::infinity()}}, true),
                numerical::non_finite_error);
}

namespace {

  //! \brief `‖A‖₁`, the largest column sum of moduli of \p a.
  template <typename T>
  double column_norm(const matrix<T>& a)
  {
    double largest {0.0};
    for (std::size_t j {0}; j < a.cols(); ++j) {
      double sum {0.0};
      for (std::size_t i {0}; i < a.rows(); ++i) {
        sum += std::abs(a(i, j));
      }
      largest = std::max(largest, sum);
    }
    return largest;
  }

  //! \brief A random `n × n` matrix of normal entries (normal parts for a complex `T`).
  template <typename T>
  matrix<T> normal_matrix(std::size_t      n,
                          std::mt19937_64& engine)
  {
    std::normal_distribution<double> normal {};
    std::vector<T>                   a(n * n);
    for (T& entry : a) {
      if constexpr (std::is_same_v<T, double>) {
        entry = normal(engine);
      }
      else {
        const double re {normal(engine)};
        entry = T {re, normal(engine)};
      }
    }
    return matrix<T> {n, n, a};
  }

  //! \brief The identity of order \p n.
  template <typename T>
  matrix<T> identity(std::size_t n)
  {
    std::vector<T> one(n * n, T {});
    for (std::size_t i {0}; i < n; ++i) {
      one[(i * n) + i] = T {1};
    }
    return matrix<T> {n, n, one};
  }

  //! \brief `A Aᴴ + I`, Hermitian positive definite.
  template <typename T>
  matrix<T> gram_plus_identity(const matrix<T>& a)
  {
    const std::size_t n          {a.rows()};
    std::vector<T>    h(n * n, T {});
    for (std::size_t i {0}; i < n; ++i) {
      h[(i * n) + i] = T {1};
      for (std::size_t j {0}; j < n; ++j) {
        for (std::size_t k {0}; k < n; ++k) {
          h[(i * n) + j] += a(i, k) * numerical::detail::conj_of(a(j, k));
        }
      }
    }
    return matrix<T> {n, n, h};
  }

  //! \brief The upper triangle of \p a, \p shift added to its diagonal.
  template <typename T>
  matrix<T> shifted_upper(const matrix<T>& a,
                          double           shift)
  {
    const std::size_t n          {a.rows()};
    std::vector<T>    u(n * n, T {});
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {i}; j < n; ++j) {
        u[(i * n) + j] = a(i, j) + (i == j ? T {shift} : T {});
      }
    }
    return matrix<T> {n, n, u};
  }

  //! \brief Whether \p estimate, a reciprocal condition number from an estimate of `‖A⁻¹‖₁` (a lower bound of it),
  //!        lies between the exact \p exact and three times it, as Hager's estimate does in practice.
  bool within_three(double estimate,
                    double exact)
  {
    return estimate >= exact * (1.0 - 1e-10) && estimate <= 3.0 * exact;
  }
} // namespace

// The reciprocal condition numbers of random matrices, real and complex, from the LU factors (gecon), from a Hermitian
// one's Cholesky factor (pocon) and of a triangle (trcon): the exact one's, 1 / (‖A‖₁ ‖A⁻¹‖₁), to a factor of 3.
TEST(the_reciprocal_condition_numbers_bound_the_exact_ones)
{
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed): a fixed draw, the same on every run
  std::mt19937_64 engine {20261031};
  const auto      check = [&]<typename T>(std::type_identity<T>) {
                            bool fine {true};
                            for (const std::size_t n : {1U, 2U, 3U, 7U, 20U, 40U}) {
                              const matrix<T> a          {normal_matrix<T>(n, engine)};
                              const double    exact      {1.0 / (column_norm(a) * column_norm(inverse(a)))};
                              fine = fine && within_three(lu_decomposition<T> {a}.reciprocal_condition(column_norm(a)), exact);
                              const matrix<T> h          {gram_plus_identity(a)};
                              const double    exact_h    {1.0 / (column_norm(h) * column_norm(inverse(h)))};
                              fine = fine && within_three(cholesky_decomposition<T> {h}.reciprocal_condition(column_norm(h)), exact_h);
                              const matrix<T> l          {cholesky_decomposition<T> {h}.lower()}; // the same from U = Lᴴ in the upper triangle
                              std::vector<T>  u(n * n, T {});
                              for (std::size_t i {0}; i < n; ++i) {
                                for (std::size_t k {0}; k <= i; ++k) {
                                  u[(k * n) + i] = numerical::detail::conj_of(l(i, k));
                                }
                              }
                              fine = fine && within_three(numerical::detail::cholesky_reciprocal_condition(u.data(), n, false, column_norm(h)), exact_h);
                              const matrix<T> upper   {shifted_upper(a, static_cast<double>(n))};
                              const double    exact_u {1.0 / (column_norm(upper) * column_norm(inverse(upper)))};
                              fine = fine && within_three(numerical::triangular_reciprocal_condition(upper, false), exact_u);
                              fine = fine && within_three(numerical::triangular_reciprocal_condition(transpose(upper), true), 1.0 / (column_norm(transpose(upper)) * column_norm(inverse(transpose(upper)))));
                            }
                            return fine;
                          };
  EXPECT(check(std::type_identity<double> {}));
  EXPECT(check(std::type_identity<std::complex<double>> {}));
  // Hilbert's matrix of order 12: about 3.7e-17 (κ₁ = 2.7e16), the estimate exact here.
  std::vector<double> entries(144);
  for (std::size_t i {0}; i < 12; ++i) {
    for (std::size_t j {0}; j < 12; ++j) {
      entries[(i * 12) + j] = 1.0 / static_cast<double>(i + j + 1);
    }
  }
  const matrix<double> hilbert {12, 12, entries};
  const double         rcond   {lu_decomposition<double> {hilbert}.reciprocal_condition(column_norm(hilbert))};
  EXPECT(rcond > 1e-17 && rcond < 1e-16);
}

// The ends of the estimate: an empty matrix 1, a singular one or a zero norm 0, a zero on a triangle's diagonal 0; a
// triangle not square, or with an infinite entry, refused.
TEST(the_reciprocal_condition_number_s_ends)
{
  const matrix<double> empty    {0, 0, std::vector<double> {}};
  const matrix<double> singular {2, 2, std::vector<double> {1.0, 2.0, 2.0, 4.0}};
  EXPECT(lu_decomposition<double> {empty}.reciprocal_condition(0.0) == 1.0);
  EXPECT(lu_decomposition<double> {singular}.reciprocal_condition(6.0) == 0.0);
  EXPECT(lu_decomposition<double> {identity<double>(3)}.reciprocal_condition(0.0) == 0.0);
  EXPECT(lu_decomposition<double> {identity<double>(3)}.reciprocal_condition(1.0) == 1.0);
  EXPECT(numerical::triangular_reciprocal_condition(matrix<double> {2, 2, std::vector<double> {1.0, 5.0, 0.0, 0.0}}, false) == 0.0);
  EXPECT(numerical::triangular_reciprocal_condition(matrix<double> {0, 0, std::vector<double> {}}, true) == 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::triangular_reciprocal_condition(matrix<double> {2, 3, std::vector<double>(6, 1.0)}, true)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::triangular_reciprocal_condition(matrix<double> {2, 2, std::vector<double> {1.0, 0.0, std::numeric_limits<double>::infinity(), 1.0}}, true)),
                numerical::non_finite_error);
  // The upper triangle alone read: an infinity below it is never seen.
  EXPECT(numerical::triangular_reciprocal_condition(matrix<double> {2, 2, std::vector<double> {1.0, 0.0, std::numeric_limits<double>::infinity(), 1.0}}, false) == 1.0);
}

// The climb of the estimate on operators made to take each of its turns: a real operator whose sign vectors never
// repeat and whose estimate grows climbs five times and stops; one whose estimate falls stops at once; one product
// overflowing, wherever it falls, answers infinity; a complex product's zero entry takes the sign 1.
TEST(the_one_norm_estimate_s_climb)
{
  using numerical::detail::one_norm_estimate;
  constexpr std::size_t n {4};
  std::size_t           forward {0};     // B's products so far
  std::size_t           backward {0};    // Bᴴ's
  std::size_t           calls {0};
  std::size_t           overflow_at {0}; // the product that overflows (from 1), 0 for none
  const auto            climber = [&](double* x, bool adjoint) {
                                    ++calls;
                                    if (adjoint) {
                                      ++backward;
                                      for (std::size_t i {0}; i < n; ++i) {
                                        x[i] = i == backward % n ? 2.0 : 1.0; // the largest entry moves each time
                                      }
                                    }
                                    else {
                                      ++forward;
                                      const double sign {forward % 2 == 0 ? 1.0 : -1.0}; // the signs flip each time, the sums grow
                                      for (std::size_t i {0}; i < n; ++i) {
                                        x[i] = static_cast<double>(forward) * sign * (i % 2 == 0 ? 1.0 : -1.0);
                                      }
                                    }
                                    if (calls == overflow_at) {
                                      x[0] = std::numeric_limits<double>::infinity();
                                    }
                                  };
  const double climbed {one_norm_estimate<double>(n, climber)};
  EXPECT(forward == 6 && backward == 5); // the first two products, four climbs of two, the last climb's limit, the alternating one
  EXPECT(climbed == 5.0 * n);
  const std::size_t total      {calls};
  bool              overflowed {true};
  for (overflow_at = 1; overflow_at <= total; ++overflow_at) {
    forward    = 0;
    backward   = 0;
    calls      = 0;
    overflowed = overflowed && std::isinf(one_norm_estimate<double>(n, climber));
  }
  EXPECT(overflowed);
  std::size_t  falls  {0};
  const double fallen {one_norm_estimate<double>(n, [&](double* x, bool adjoint) {
                                                   falls += adjoint ? 0 : 1;
                                                   for (std::size_t i {0}; i < n; ++i) { // the second product smaller than the first, its signs others
                                                     const double alternating {i % 2 == 0 ? 1.0 : -1.0};
                                                     const double straight {falls == 1 ? 3.0 : alternating};
                                                     const double peak {i == 2 ? 2.0 : 1.0};
                                                     x[i] = adjoint ? peak : straight;
                                                   }
                                                 })};
  EXPECT(fallen == 4.0 && falls == 3); // the fallen sum kept, as dlacn2 keeps it (both are lower bounds of ‖B‖₁)
  using C = std::complex<double>;
  const double zero_entry {one_norm_estimate<C>(3, [](C* x, bool adjoint) {
                                                  if (!adjoint) {
                                                    x[0] = C {0.0, 2.0};
                                                    x[1] = C {};
                                                    x[2] = C {1.0, 0.0};
                                                  }
                                                })};
  EXPECT(zero_entry == 3.0);
  EXPECT(one_norm_estimate<C>(1, [](C* x, bool) { x[0] *= C {0.0, -4.0}; }) == 4.0);
}

namespace {

  //! \brief Whether \p v's columns are orthonormal and eigenvectors of \p a for \p w, to \p tolerance times `n ‖A‖`.
  template <typename T>
  bool eigenpairs_hold(const matrix<T>&      a,
                       const vector<double>& w,
                       const matrix<T>&      v,
                       double                tolerance)
  {
    const std::size_t n    {a.rows()};
    const std::size_t k    {v.cols()};
    double            size {1.0};
    for (const T& entry : a) {
      size = std::max(size, std::abs(entry));
    }
    double residual   {0.0};
    double orthogonal {0.0};
    for (std::size_t j {0}; j < k; ++j) {
      for (std::size_t i {0}; i < n; ++i) {
        T row {};
        for (std::size_t l {0}; l < n; ++l) {
          row += a(i, l) * v(l, j);
        }
        residual = std::max(residual, std::abs(row - (w[j] * v(i, j))));
      }
      for (std::size_t p {0}; p < k; ++p) {
        T dot {};
        for (std::size_t i {0}; i < n; ++i) {
          dot += numerical::detail::conj_of(v(i, p)) * v(i, j);
        }
        orthogonal = std::max(orthogonal, std::abs(dot - T {p == j ? 1.0 : 0.0}));
      }
    }
    const double bound {tolerance * static_cast<double>(std::max<std::size_t>(n, 1)) * std::numeric_limits<double>::epsilon()};
    return residual <= bound * size && orthogonal <= bound;
  }

  //! \brief `Q diag(d) Qᵀ` for the orthogonal Q of a random matrix's QR.
  matrix<double> with_spectrum(const std::vector<double>& d,
                               std::mt19937_64&           engine)
  {
    const std::size_t   n {d.size()};
    const auto          q {qr(normal_matrix<double>(n, engine)).q()};
    std::vector<double> entries(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        for (std::size_t l {0}; l < n; ++l) {
          entries[(i * n) + j] += q(i, l) * d[l] * q(j, l);
        }
      }
    }
    return matrix<double> {n, n, entries};
  }
} // namespace

// Some eigenpairs of a Hermitian matrix by bisection and inverse iteration: those of random real and complex matrices,
// the whole spectrum's to the bit in their values (the same bisection) and eigenpairs to rounding; a multiple
// eigenvalue, a tight cluster, one too large to iterate together (the whole spectrum's vectors), Wilkinson's close
// pairs; by value, an empty interval; values alone.
TEST(hermitian_eigen_subset_finds_some_eigenpairs)
{
  // NOLINTNEXTLINE(cert-msc51-cpp,cert-msc32-c,bugprone-random-generator-seed): a fixed draw, the same on every run
  std::mt19937_64 engine {20261101};
  const auto      symmetric = [&](std::size_t n) {
                                const matrix<double> g {normal_matrix<double>(n, engine)};
                                return g + transpose(g);
                              };
  bool fine {true};
  for (const std::size_t n : {1U, 2U, 5U, 40U, 130U}) {
    const matrix<double> a                  {symmetric(n)};
    const auto           part               {numerical::hermitian_eigen_subset(a, 0, std::min<std::size_t>(n - 1, 9))};
    const vector<double> all                {numerical::symmetric_eigenvalues(a)};
    fine = fine && eigenpairs_hold(a, part.values, part.vectors, 64.0) && std::abs(part.values[0] - all[0]) <= 1e-13 * std::abs(all[n - 1] - all[0] + 1.0);
    const matrix<std::complex<double>>  c   {gram_plus_identity(normal_matrix<std::complex<double>>(n, engine))};
    const auto                          top {numerical::hermitian_eigen_subset(c, n - 1, n - 1)};
    fine = fine && eigenpairs_hold(c, top.values, top.vectors, 64.0);
  }
  EXPECT(fine);
  std::vector<double> spectrum(120);
  for (std::size_t i {0}; i < 120; ++i) { // a 30-fold eigenvalue, then a cluster of 80 within 10⁻¹⁰, then spread
    const double spread {i < 110 ? 2.0 + (1e-10 * static_cast<double>(i)) : static_cast<double>(i)};
    spectrum[i] = i < 30 ? 1.0 : spread;
  }
  const matrix<double> clustered            {with_spectrum(spectrum, engine)};
  const auto           multiple             {numerical::hermitian_eigen_subset(clustered, 0, 39)};
  EXPECT(eigenpairs_hold(clustered, multiple.values, multiple.vectors, 64.0));
  const auto large                          {numerical::hermitian_eigen_subset(clustered, 30, 115)}; // 80 in one cluster: past what iterates together
  EXPECT(eigenpairs_hold(clustered, large.values, large.vectors, 64.0) && large.vectors.cols() == 86);
  std::vector<double> wilkinson(std::size_t {21} *21, 0.0);                                          // W₂₁⁺: pairs within 10⁻¹⁴ at its top
  for (std::size_t i {0}; i < 21; ++i) {
    wilkinson[(i * 21) + i] = std::abs(static_cast<double>(i) - 10.0);
    if (i + 1 < 21) {
      wilkinson[(i * 21) + i + 1]   = 1.0;
      wilkinson[((i + 1) * 21) + i] = 1.0;
    }
  }
  const matrix<double> w21     {21, 21, wilkinson};
  const auto           pairs   {numerical::hermitian_eigen_subset(w21, 15, 20)};
  EXPECT(eigenpairs_hold(w21, pairs.values, pairs.vectors, 64.0));
  const matrix<double> a       {symmetric(30)};
  const vector<double> all     {numerical::symmetric_eigenvalues(a)};
  const auto           between {numerical::hermitian_eigen_subset_by_value(a, (all[3] + all[4]) / 2, (all[7] + all[8]) / 2)}; // λ₄ … λ₇, the bounds between eigenvalues
  EXPECT(between.values.size() == 4 && eigenpairs_hold(a, between.values, between.vectors, 64.0));
  const auto none              {numerical::hermitian_eigen_subset_by_value(a, all[29] + 1.0, all[29] + 2.0)};
  EXPECT(none.values.size() == 0 && none.vectors.rows() == 30 && none.vectors.cols() == 0);
  const auto values_alone      {numerical::hermitian_eigen_subset(a, 2, 4, false)};
  const auto with_vectors      {numerical::hermitian_eigen_subset(a, 2, 4)}; // the same bisection: the same values
  EXPECT(values_alone.values.size() == 3 && values_alone.vectors.cols() == 0 && values_alone.values[0] == with_vectors.values[0]
         && values_alone.values[2] == with_vectors.values[2]);
  const auto empty {numerical::hermitian_eigen_subset_by_value(matrix<double> {0, 0, std::vector<double> {}}, -1.0, 1.0)};
  EXPECT(empty.values.size() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::hermitian_eigen_subset(a, 4, 2)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::hermitian_eigen_subset(a, 0, 30)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::hermitian_eigen_subset_by_value(matrix<double> {2, 3, std::vector<double>(6, 1.0)}, 0.0, 1.0)), numerical::dimension_error);
}

// The eigenvectors of a tridiagonal for given eigenvalues: the bisection's, to rounding; a cluster too large to
// iterate together, the whole spectrum's nearest, each its own column; too few solves refused; the refusals.
TEST(tridiagonal_eigenvectors_by_inverse_iteration)
{
  const std::size_t   n {50};
  std::vector<double> d(n);
  std::vector<double> e(n - 1);
  for (std::size_t i {0}; i < n; ++i) {
    d[i] = std::sin(static_cast<double>(i));
    if (i + 1 < n) {
      e[i] = 1.0 + std::cos(static_cast<double>(i));
    }
  }
  std::vector<double> dense(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    dense[(i * n) + i] = d[i];
    if (i + 1 < n) {
      dense[(i * n) + i + 1]   = e[i];
      dense[((i + 1) * n) + i] = e[i];
    }
  }
  const matrix<double> t        {n, n, dense};
  const vector<double> diagonal {d};
  const vector<double> off      {e};
  const vector<double> some     {numerical::tridiagonal_eigenvalues(diagonal, off, 10, 19)};
  EXPECT(eigenpairs_hold(t, some, numerical::tridiagonal_eigenvectors(diagonal, off, some), 64.0));
  // A cluster past what iterates together (69 within 10⁻¹² and the top one far): the whole spectrum's nearest
  std::vector<double> flat_d(80, 1.0);
  std::vector<double> flat_e(79, 1e-13);
  flat_d[79] = 3.0;
  const vector<double> flat_diagonal {flat_d};
  const vector<double> flat_off      {flat_e};
  const vector<double> flat_all      {numerical::tridiagonal_eigenvalues(flat_diagonal, flat_off)};
  std::vector<double>  wanted(flat_all.begin() + 10, flat_all.end());
  wanted.back() += 1.0; // above every eigenvalue: the last column
  std::vector<double> flat_dense(std::size_t {80} *80, 0.0);
  for (std::size_t i {0}; i < 80; ++i) {
    flat_dense[(i * 80) + i] = flat_d[i];
    if (i + 1 < 80) {
      flat_dense[(i * 80) + i + 1]   = 1e-13;
      flat_dense[((i + 1) * 80) + i] = 1e-13;
    }
  }
  const matrix<double> flat_vectors {numerical::tridiagonal_eigenvectors(flat_diagonal, flat_off, vector<double> {wanted})};
  wanted.back() -= 1.0;
  EXPECT(eigenpairs_hold(matrix<double> {80, 80, flat_dense}, vector<double> {wanted}, flat_vectors, 64.0));
  // A diagonal (no off-diagonal to pivot on) whose shift is one of its entries: a zero pivot moved by the tolerance
  const vector<double> twice   {std::vector<double> {1.0, 1.0}};
  const matrix<double> axes    {numerical::tridiagonal_eigenvectors(vector<double> {std::vector<double> {1.0, 1.0, 3.0}}, vector<double> {std::vector<double> {0.0, 0.0}}, twice)};
  EXPECT(eigenpairs_hold(matrix<double> {3, 3, std::vector<double> {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0}}, twice, axes, 64.0));
  const matrix<double> nothing {numerical::tridiagonal_eigenvectors(vector<double> {std::vector<double> {}}, vector<double> {std::vector<double> {}},
                                                                    vector<double> {std::vector<double> {}})};
  EXPECT(nothing.rows() == 0 && nothing.cols() == 0);
  // A shift far from a tiny matrix's spectrum: the iterate never grows to √(0.1 / n), so no vector converges
  numerical::buffer<double> far;
  EXPECT(!numerical::detail::inverse_iteration(numerical::buffer<double> {1e-6, 2e-6, 3e-6}, numerical::buffer<double> {1e-7, 1e-7}, 3,
                                               numerical::buffer<double> {1.0}, far));
  // Too few solves to converge: refused, z not set
  numerical::buffer<double> z;
  EXPECT(!numerical::detail::inverse_iteration(numerical::buffer<double>(d.begin(), d.end()), numerical::buffer<double>(e.begin(), e.end()), n,
                                               numerical::buffer<double>(some.begin(), some.end()), z, 1));
  const matrix<double> one {numerical::tridiagonal_eigenvectors(vector<double> {std::vector<double> {2.0}}, vector<double> {std::vector<double> {}},
                                                                vector<double> {std::vector<double> {2.0}})};
  EXPECT(one.rows() == 1 && one.cols() == 1 && one(0, 0) == 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::tridiagonal_eigenvectors(diagonal, off, vector<double> {std::vector<double> {2.0, 1.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::tridiagonal_eigenvectors(diagonal, off, vector<double> {std::vector<double> {std::numeric_limits<double>::quiet_NaN()}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::tridiagonal_eigenvectors(vector<double> {std::vector<double> {1.0}}, vector<double> {std::vector<double> {}},
                                                                      vector<double> {std::vector<double> {1.0, 1.0}})),
                numerical::dimension_error);
}

// dlagts' guards on a pivot: zero (moved by the tolerance, which is ε where every factor is zero), one whose quotient
// would overflow (moved), and a subnormal one the quotient survives (both scaled up).
TEST(the_shifted_tridiagonal_solve_guards_its_pivots)
{
  using numerical::detail::shifted_tridiagonal;
  using numerical::detail::solve_shifted_tridiagonal;
  shifted_tridiagonal zero {.a = {0.0}, .b = {}, .c = {}, .d = {0.0}, .swapped = {false}};
  double              y    {1.0};
  double              tol  {0.0};
  solve_shifted_tridiagonal(zero, 1, &y, tol);
  EXPECT(tol == std::numeric_limits<double>::epsilon() && std::isfinite(y) && y != 0.0);
  shifted_tridiagonal overflowing {.a = {1e-300}, .b = {}, .c = {}, .d = {0.0}, .swapped = {false}};
  double              big         {1e10};
  tol = 1e-300;
  solve_shifted_tridiagonal(overflowing, 1, &big, tol);
  EXPECT(std::isfinite(big));
  shifted_tridiagonal tiny  {.a = {1e-310}, .b = {}, .c = {}, .d = {0.0}, .swapped = {false}}; // a subnormal pivot the quotient would overflow: moved
  double              large {1e10};
  tol = 1e-300;
  solve_shifted_tridiagonal(tiny, 1, &large, tol);
  EXPECT(std::isfinite(large));
  shifted_tridiagonal subnormal {.a = {1e-310}, .b = {}, .c = {}, .d = {0.0}, .swapped = {false}};
  double              small     {1e-300};
  tol = 1.0;
  solve_shifted_tridiagonal(subnormal, 1, &small, tol);
  EXPECT(std::abs((small * 1e-310) - 1e-300) <= 1e-312);
}

TEST(jacobi_svd_of_rank_deficient_and_nearly_diagonal_matrices)
{
  using C = std::complex<double>;
  // U and V orthonormal and U Σ Vᴴ the input, to rounding
  const auto holds = []<typename T>(const matrix<T>& a) {
                       const svd_decomposition<T> s     {a, numerical::svd_method::jacobi};
                       const matrix<T>&           u     {s.u()};
                       const matrix<T>&           v     {s.v()};
                       double                     worst {0.0};
                       for (std::size_t i {0}; i < u.cols(); ++i) {
                         for (std::size_t j {0}; j < u.cols(); ++j) {
                           T uu {};
                           T vv {};
                           for (std::size_t r {0}; r < u.rows(); ++r) {
                             uu += numerical::detail::conj_of(u(r, i)) * u(r, j);
                           }
                           for (std::size_t r {0}; r < v.rows(); ++r) {
                             vv += numerical::detail::conj_of(v(r, i)) * v(r, j);
                           }
                           const double one {i == j ? 1.0 : 0.0};
                           worst = std::max({worst, std::abs(uu - T {one}), std::abs(vv - T {one})});
                         }
                       }
                       double residual {0.0};
                       double largest  {0.0};
                       for (std::size_t r {0}; r < a.rows(); ++r) {
                         for (std::size_t c {0}; c < a.cols(); ++c) {
                           T sum {};
                           for (std::size_t k {0}; k < u.cols(); ++k) {
                             sum += u(r, k) * s.singular_values()[k] * numerical::detail::conj_of(v(c, k));
                           }
                           residual = std::max(residual, std::abs(sum - a(r, c)));
                           largest  = std::max(largest, std::abs(a(r, c)));
                         }
                       }
                       const double bound {4.0 * static_cast<double>(std::max(a.rows(), a.cols())) * std::numeric_limits<double>::epsilon() * s.singular_values()[0]};
                       return worst < 1e-13 && residual < std::max(bound, 1e-13 * largest);
                     };
  // ones(10, 7): a column of norm 1e-309 beside the first, normalised along it (U off by 1)
  EXPECT(holds(matrix<double> {10, 7, std::vector<double>(70, 1.0)}));
  // ones(25, 28): subnormal columns whose cosine stops near their own spacing (60 sweeps, no convergence)
  EXPECT(holds(matrix<double> {25, 28, std::vector<double>(700, 1.0)}));
  EXPECT(holds(matrix<C> {25, 28, std::vector<C>(700, C {1.0, 1.0})}));
  // ones((200, 200)): columns along each other to rounding, whose rest the sweeps took a few digits a sweep (past 60
  // sweeps from order 160), then a completion of U that cost n⁴
  EXPECT(holds(matrix<double> {200, 200, std::vector<double>(40000, 1.0)}));
  // a float matrix of rank 1: thresholds at float's precision
  const svd_decomposition<float> single {matrix<float> {10, 7, std::vector<float>(70, 1.0F)}, numerical::svd_method::jacobi};
  double                         off    {0.0};
  for (std::size_t i {0}; i < 7; ++i) {
    for (std::size_t j {0}; j < 7; ++j) {
      float dot {0.0F};
      for (std::size_t r {0}; r < 10; ++r) {
        dot += single.u()(r, i) * single.u()(r, j);
      }
      off = std::max(off, std::abs(static_cast<double>(dot) - (i == j ? 1.0 : 0.0)));
    }
  }
  EXPECT(off < 1e-6 && std::abs(single.singular_values()[0] - std::sqrt(70.0)) < 1e-5);
  // I + 1e-9 on the superdiagonal, order 200: inner products rounded past a bound of ε alone (no convergence)
  constexpr std::size_t order {200};
  std::vector<double>   near(order * order, 0.0);
  for (std::size_t i {0}; i < order; ++i) {
    near[(i * order) + i] = 1.0;
    if (i + 1 < order) {
      near[(i * order) + i + 1] = 1e-9;
    }
  }
  EXPECT(holds(matrix<double> {order, order, near}));
}

TEST(jacobi_eigh_reaches_rounding)
{
  // min(i, j) + 1, order 7: a stop at 1e-12 of the norm left a residual of 3589 ε ‖A‖
  std::vector<double> m(49);
  for (std::size_t i {0}; i < 7; ++i) {
    for (std::size_t j {0}; j < 7; ++j) {
      m[(i * 7) + j] = static_cast<double>(std::min(i, j)) + 1.0;
    }
  }
  const matrix<double>  a        {7, 7, m};
  const symmetric_eigen e        {a, numerical::eigen_method::jacobi};
  double                residual {0.0};
  for (std::size_t r {0}; r < 7; ++r) {
    for (std::size_t c {0}; c < 7; ++c) {
      double sum {0.0};
      for (std::size_t k {0}; k < 7; ++k) {
        sum += a(r, k) * e.vectors()(k, c);
      }
      residual = std::max(residual, std::abs(sum - (e.vectors()(r, c) * e.values()[c])));
    }
  }
  EXPECT(residual < 16.0 * std::numeric_limits<double>::epsilon() * 7.0);
}

// A complex division is Smith's method, as gfortran compiles LAPACK's and libstdc++ divides (its quotients on x86-64,
// to the bit): the ratio of the divisor's smaller part to its larger, either way round, a real divisor each part over
// it; and a complex LU solve takes them, its bits libstdc++'s under every standard library (libc++'s own division gave
// others under Clang on macOS).
TEST(complex_quotients_are_lapacks_under_every_standard_library)
{
  using C = std::complex<double>;
  const auto same {[](const C& a, const C& b) {
                     return std::bit_cast<std::uint64_t>(a.real()) == std::bit_cast<std::uint64_t>(b.real())
                            && std::bit_cast<std::uint64_t>(a.imag()) == std::bit_cast<std::uint64_t>(b.imag());
                   }};
  using numerical::detail::quotient_of;
  EXPECT(same(quotient_of(C {1.0, 2.0}, C {3.0, 4.0}), C {0x1.c28f5c28f5c29p-2, 0x1.47ae147ae147bp-4}));
  EXPECT(same(quotient_of(C {-1.5, 0.25}, C {2.5, -0.5}), C {-0x1.313b13b13b13bp-1, -0x1.3b13b13b13b18p-6}));
  // the divisors with a zero part read from memory: a zero the compiler sees is MSVC's C4723 (potential divide by 0)
  const std::vector<C> zero_parts {C {0.75, 0.0}, C {}};
  EXPECT(same(quotient_of(C {0.3, -0.7}, zero_parts[0]), C {0x1.9999999999999p-2, -0x1.dddddddddddddp-1}));
  EXPECT(same(quotient_of(C {1e-3, 5.0}, C {-2.0, 1e-3}), C {0x1.8937455563939p-11, -0x1.3ffffcdab19fp+1}));
  EXPECT(same(quotient_of(C {0.3, -0.7}, 0.75), C {0x1.9999999999999p-2, -0x1.dddddddddddddp-1}));
  EXPECT(std::isnan(quotient_of(C {1.0, 1.0}, zero_parts[1]).real()));
  const matrix<C> a {{C {0.5, 1.0}, C {2.0, -1.0}, C {-1.0, 0.25}}, {C {1.5, 0.5}, C {-0.5, -2.0}, C {0.75, 1.0}}, {C {-2.0, 0.5}, C {1.0, 1.0}, C {0.25, -0.75}}};
  const matrix<C> x {numerical::solve(a, matrix<C> {3, 1, std::vector<C> {C {1.0, -1.0}, C {0.5, 2.0}, C {-1.5, 0.0}}})};
  EXPECT(same(x(0, 0), C {0x1.125a63d2697b4p+1, 0x1.72fde0b79c054p-1}));
  EXPECT(same(x(1, 0), C {0x1.46d18c24c8e6cp+0, -0x1.ff36c8be86b8cp-2}));
  EXPECT(same(x(2, 0), C {0x1.07778cee00286p+0, 0x1.7ce5328a2dbecp+0}));
}
