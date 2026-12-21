// expm against closed forms: a diagonal, a rotation, a nilpotent block, a scalar times the identity, an upper triangular
// matrix with equal and distinct diagonal entries, and a symmetric matrix of large norm through its eigenvalues; each
// degree of the approximant and the squarings, the backward error bound's extra squarings, the refusals. The Fréchet
// derivative of the exponential and its condition number, Sylvester's equation, the square root, and funm.

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::matrix;
  using C = std::complex<double>;

  //! \brief The largest modulus of `x − y` over that of `y` (or 1).
  template <typename T>
  double relative_gap(const matrix<T>& x,
                      const matrix<T>& y)
  {
    double gap  {0.0};
    double size {0.0};
    for (std::size_t i {0}; i < y.rows(); ++i) {
      for (std::size_t j {0}; j < y.cols(); ++j) {
        gap  = std::max(gap, std::abs(x(i, j) - y(i, j)));
        size = std::max(size, std::abs(y(i, j)));
      }
    }
    return gap / std::max(size, 1.0);
  }
} // namespace

// The degrees by the norm of the powers: 1e-3 (3), 0.1 (5), 0.8 (7), 2 (9), 5 and 40 (13, squared); a diagonal matrix's
// exponential its entries'.
TEST(expm_of_a_triangle_whose_diagonal_entries_lie_far_apart)
{
  // e^{(a + c)/2} sinch((a − c)/2) overflowed sinh while the exponential underflowed (0 · ∞): a gap past about 1420
  // gave NaN or ∞ where SciPy's (e^a − e^c)/(a − c) is exact. Past a half gap of 64 the band is that quotient, each
  // exponential divided by the gap first where the difference overflows.
  const auto band = [](double a, double b, double c) { return numerical::expm(matrix<double> {{a, b}, {0.0, c}})(0, 1); };
  EXPECT(std::abs(band(0.0, 1.0, -1500.0) - (1.0 / 1500.0)) < 1e-18);
  EXPECT(band(-1e4, 1e4, 0.0) == 1.0);
  EXPECT(std::abs((band(709.0, 1.0, -745.0) / (std::exp(709.0) / 1454.0)) - 1.0) < 1e-13);
  EXPECT(std::abs((band(710.0, 1.0, -1000.0) / std::exp(710.0 - std::log(1710.0))) - 1.0) < 1e-13); // e⁷¹⁰ alone overflows
  EXPECT(std::isinf(band(720.0, 1.0, -800.0)));                                                     // e⁷²⁰ / 1520 does too
  const matrix<C> z     {{C {0.0, 3.0}, C {1.0, 0.0}}, {C {0.0, 0.0}, C {-1500.0, 7.0}}};
  const C         exact {(std::exp(C {0.0, 3.0}) - std::exp(C {-1500.0, 7.0})) / C {1500.0, -4.0}};
  EXPECT(std::abs(numerical::expm(z)(0, 1) - exact) < 1e-15 * std::abs(exact));
}

// A matrix of order 1: the exponential of its entry, to the bit (the approximant's was up to 4.5 ulp from it).
TEST(expm_of_order_one_is_its_entrys_exponential)
{
  for (const double x : {-700.0, -3.7, -1e-9, 0.0, 0.3, 2.5, 30.0, 709.0}) {
    EXPECT(numerical::expm(matrix<double> {{x}})(0, 0) == std::exp(x));
    EXPECT(numerical::expm(matrix<C> {{C {x, 1.0 - x}}})(0, 0) == std::exp(C {x, 1.0 - x}));
  }
}

TEST(expm_of_a_diagonal_matrix_is_its_entries_exponentials)
{
  for (const double scale : {1e-3, 0.1, 0.8, 2.0, 5.0, 40.0}) {
    const std::vector<double> d {scale, -0.5 * scale, 0.25 * scale};
    std::vector<double>       a(9, 0.0);
    std::vector<double>       e(9, 0.0);
    for (std::size_t i {0}; i < 3; ++i) {
      a[(i * 3) + i] = d[i];
      e[(i * 3) + i] = std::exp(d[i]);
    }
    EXPECT(relative_gap(numerical::expm(matrix<double> {3, 3, a}), matrix<double> {3, 3, e}) < 1e-14);
  }
}

// A rotation's generator gives the rotation, a nilpotent block 1 + N, a complex scalar times the identity e^z I; the
// zero matrix the identity, an empty one an empty one.
TEST(expm_of_closed_forms)
{
  for (const double angle : {0.3, 2.0, 25.0}) {
    const matrix<double> generator {{0.0, -angle}, {angle, 0.0}};
    const matrix<double> rotation  {{std::cos(angle), -std::sin(angle)}, {std::sin(angle), std::cos(angle)}};
    EXPECT(relative_gap(numerical::expm(generator), rotation) < 1e-13);
  }
  const matrix<double> nilpotent {{0.0, 1.0}, {0.0, 0.0}};
  EXPECT((numerical::expm(nilpotent) == matrix<double> {{1.0, 1.0}, {0.0, 1.0}}));
  const C         z              {0.5, 3.0};
  const matrix<C> scalar         {{z, C {}}, {C {}, z}};
  EXPECT(relative_gap(numerical::expm(scalar), matrix<C> {{std::exp(z), C {}}, {C {}, std::exp(z)}}) < 1e-15);
  EXPECT((numerical::expm(matrix<double> {2, 2, std::vector<double>(4, 0.0)}) == matrix<double> {{1.0, 0.0}, {0.0, 1.0}}));
  EXPECT(numerical::expm(matrix<double> {0, 0, std::vector<double> {}}).rows() == 0);
}

// An upper triangular matrix: its diagonal and first superdiagonal written exactly at each squaring, e^a and
// b e^{(a + c)/2} sinch((a − c)/2), equal diagonal entries (the series of sinch) and distinct ones.
TEST(expm_of_an_upper_triangular_matrix)
{
  for (const auto& [a, c] : {std::pair {3.0, 3.0}, std::pair {12.0, -7.0}, std::pair {0.01, 0.01}}) {
    const double         b      {5.0};
    const matrix<double> t      {{a, b}, {0.0, c}};
    const double         corner {a == c ? b * std::exp(a) : b * (std::exp(a) - std::exp(c)) / (a - c)};
    const matrix<double> e      {{std::exp(a), corner}, {0.0, std::exp(c)}};
    EXPECT(relative_gap(numerical::expm(t), e) < 1e-14);
  }
  const matrix<C> complex_t {{C {1.0, 2.0}, C {3.0}}, {C {}, C {-2.0, 1.0}}};
  const C         a         {1.0, 2.0};
  const C         c         {-2.0, 1.0};
  const matrix<C> e         {{std::exp(a), C {3.0} *(std::exp(a) - std::exp(c)) / (a - c)}, {C {}, std::exp(c)}};
  EXPECT(relative_gap(numerical::expm(complex_t), e) < 1e-14);
}

// A symmetric matrix of norm some 30, through its eigenvalues: V e^Λ Vᵀ.
TEST(expm_of_a_symmetric_matrix_through_its_eigenvalues)
{
  const std::size_t   n {12};
  std::vector<double> entries(n * n);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j <= i; ++j) {
      entries[(i * n) + j] = entries[(j * n) + i] = 4.0 * std::sin(1.0 + static_cast<double>((i * n) + j));
    }
  }
  const matrix<double>             a {n, n, entries};
  const numerical::symmetric_eigen e {a};
  std::vector<double>              expected(n * n, 0.0);
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      for (std::size_t k {0}; k < n; ++k) {
        expected[(i * n) + j] += e.vectors()(i, k) * std::exp(e.values()[k]) * e.vectors()(j, k);
      }
    }
  }
  EXPECT(relative_gap(numerical::expm(a), matrix<double> {n, n, expected}) < 1e-13);
}

// A matrix whose powers are small but far from normal: c [[1, 1], [−1, −1]] squares to 0, so the norms of its powers
// admit the lowest degree, which the backward error bound (‖ |A|²ᵐ⁺¹ ‖) refuses, then the squarings it adds: e^A = I + A
// to rounding, where the lowest degree alone left 5e-10 of it at c = 10⁴. [[δ, b], [0, −δ]] likewise.
TEST(expm_adds_the_squarings_the_backward_error_bound_asks)
{
  const double         c         {1e4};
  const matrix<double> nilpotent {{c, c}, {-c, -c}};
  EXPECT(relative_gap(numerical::expm(nilpotent), matrix<double> {{1.0 + c, c}, {-c, 1.0 - c}}) < 1e-13);
  const double         delta     {1e-3};
  const double         b         {1e3};
  const matrix<double> a         {{delta, b}, {0.0, -delta}};
  const double         corner    {b * (std::exp(delta) - std::exp(-delta)) / (2.0 * delta)};
  const matrix<double> e         {{std::exp(delta), corner}, {0.0, std::exp(-delta)}};
  EXPECT(relative_gap(numerical::expm(a), e) < 1e-14);
  const matrix<double> full      {{delta, b, 0.0}, {0.0, -delta, 0.0}, {1e-3, 0.0, delta}}; // not triangular: squared whole
  const matrix<double> image     {numerical::expm(full)};
  EXPECT(std::abs(image(0, 1) - corner) < 1e-11 * corner);
}

// The degree-13 cases: η₃ ≤ θ₁₃ (3 I, no squaring whatever ‖A¹⁰‖), d₈ ≥ d₆ (6 I: every dₚ is 6) and d₈ < d₆ with η₃ past
// θ₁₃ (5 I plus a nilpotent 200, ‖Aᵖ‖₁ = 5ᵖ (1 + 40 p)), where A¹⁰ is formed for η₅.
TEST(expm_forms_the_tenth_power_only_where_it_decides)
{
  for (const double c : {3.0, 6.0}) {
    EXPECT(relative_gap(numerical::expm(matrix<double> {{c, 0.0}, {0.0, c}}), matrix<double> {{std::exp(c), 0.0}, {0.0, std::exp(c)}}) < 1e-14);
  }
  const double e5 {std::exp(5.0)};
  EXPECT(relative_gap(numerical::expm(matrix<double> {{5.0, 200.0}, {0.0, 5.0}}), matrix<double> {{e5, 200.0 * e5}, {0.0, e5}}) < 1e-14);
}

namespace {

  //! \brief Blocks `[[a, b], [0, a]]` down the diagonal of order \p n (even), rows and columns sent alike to `7 i mod n`
  //!        (neither triangular nor Hermitian), and their exponential, `e^a [[1, b], [0, 1]]` each, sent the same.
  template <typename T>
  std::pair<matrix<T>, matrix<T>> permuted_blocks(std::size_t n,
                                                  T           a,
                                                  T           b)
  {
    std::vector<T> entries(n * n, T {});
    std::vector<T> exponential(n * n, T {});
    const auto     at = [n](std::size_t i, std::size_t j) { return ((((7 * i) % n) * n) + ((7 * j) % n)); };
    for (std::size_t i {0}; i < n; i += 2) {
      entries[at(i, i)]             = a;
      entries[at(i + 1, i + 1)]     = a;
      entries[at(i, i + 1)]         = b;
      exponential[at(i, i)]         = std::exp(a);
      exponential[at(i + 1, i + 1)] = std::exp(a);
      exponential[at(i, i + 1)]     = std::exp(a) * b;
    }
    return {matrix<T> {n, n, entries}, matrix<T> {n, n, exponential}};
  }
} // namespace

// From order 400 (expm_estimate_least) ‖A⁸‖₁ and ‖A¹⁰‖₁ are estimated: a = 0.5 with b = 0.01 takes the degree 7,
// a = 1.5 the degree 9 (A⁸ formed for it), a = 5 with b = 200 the degree 13 with d₈ < d₆ (d₁₀ estimated, squared);
// real, and complex at the angle π/3.
TEST(expm_estimates_the_norms_of_the_eighth_and_tenth_powers_from_order_400)
{
  const std::size_t n    {400};
  const C           turn {std::polar(1.0, std::numbers::pi / 3.0)};
  for (const auto& [a, b] : {std::pair {0.5, 0.01}, std::pair {1.5, 0.01}, std::pair {5.0, 200.0}}) {
    const auto [real, real_exponential] {permuted_blocks(n, a, b)};
    EXPECT(relative_gap(numerical::expm(real), real_exponential) < 1e-13);
    const auto [complex, complex_exponential] {permuted_blocks(n, a * turn, b * turn)};
    EXPECT(relative_gap(numerical::expm(complex), complex_exponential) < 1e-13);
  }
}

TEST(expm_refuses_what_it_cannot_take)
{
  EXPECT_THROWS(static_cast<void>(numerical::expm(matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm(matrix<double> {{std::numeric_limits<double>::quiet_NaN()}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm(matrix<C> {{C {std::numeric_limits<double>::infinity()}}})), numerical::non_finite_error);
}

namespace {

  //! \brief `‖A X + X B − Q‖ / (‖A‖ ‖X‖ + ‖X‖ ‖B‖ + ‖Q‖)` (largest moduli) for \p x = solve_sylvester(a, b, q).
  template <typename T>
  double sylvester_residual(const matrix<T>& a,
                            const matrix<T>& b,
                            const matrix<T>& q,
                            const matrix<T>& x)
  {
    const matrix<T> r {(a * x) + (x * b)};
    const auto      largest = [](const matrix<T>& m) {
                                double value {0.0};
                                for (std::size_t i {0}; i < m.rows(); ++i) {
                                  for (std::size_t j {0}; j < m.cols(); ++j) {
                                    value = std::max(value, std::abs(m(i, j)));
                                  }
                                }
                                return value;
                              };
    return largest(r - q) / ((largest(a) * largest(x)) + (largest(x) * largest(b)) + largest(q));
  }

  //! \brief An `rows × cols` matrix of `sin` and `cos` of its entries' index, offset by \p seed.
  template <typename T>
  matrix<T> trigonometric(std::size_t rows,
                          std::size_t cols,
                          double      seed)
  {
    std::vector<T> entries(rows * cols);
    for (std::size_t e {0}; e < entries.size(); ++e) {
      const double angle {seed + (0.7 * static_cast<double>(e))};
      if constexpr (std::is_same_v<T, double>) {
        entries[e] = std::sin(angle);
      }
      else {
        entries[e] = T {std::sin(angle), std::cos(1.3 * angle)};
      }
    }
    return matrix<T> {rows, cols, entries};
  }
} // namespace

// A X + X B = Q, as scipy.linalg.solve_sylvester: real matrices (their Schur forms with 2 × 2 blocks, R's and S's) and
// complex ones, square and not, to rounding; a scalar equation; A and −B sharing an eigenvalue, a pivot perturbed as
// LAPACK's trsyl and the answer large but finite; empty operands; the refusals.
TEST(solve_sylvester_solves_the_equation)
{
  for (const auto& [m, n] : {std::pair<std::size_t, std::size_t> {1, 1}, {2, 3}, {7, 5}, {30, 40}}) {
    const matrix<double> a {trigonometric<double>(m, m, 1.0)};
    const matrix<double> b {trigonometric<double>(n, n, 2.0)};
    const matrix<double> q {trigonometric<double>(m, n, 3.0)};
    EXPECT(sylvester_residual(a, b, q, numerical::solve_sylvester(a, b, q)) < 1e-14);
    const matrix<C> ac     {trigonometric<C>(m, m, 1.0)};
    const matrix<C> bc     {trigonometric<C>(n, n, 2.0)};
    const matrix<C> qc     {trigonometric<C>(m, n, 3.0)};
    EXPECT(sylvester_residual(ac, bc, qc, numerical::solve_sylvester(ac, bc, qc)) < 1e-14);
  }
  EXPECT((numerical::solve_sylvester(matrix<double> {{2.0}}, matrix<double> {{3.0}}, matrix<double> {{10.0}}) == matrix<double> {{2.0}}));
  const matrix<double> shared {numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {{-1.0}}, matrix<double> {{1.0}})};
  EXPECT(std::isfinite(shared(0, 0)) && std::abs(shared(0, 0)) > 1e12);
  EXPECT(numerical::solve_sylvester(matrix<double> {0, 0, std::vector<double> {}}, matrix<double> {{1.0}}, matrix<double> {0, 1, std::vector<double> {}}).rows() == 0);
  EXPECT(numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {0, 0, std::vector<double> {}}, matrix<double> {1, 0, std::vector<double> {}}).cols() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::solve_sylvester(matrix<double> {{1.0, 2.0}}, matrix<double> {{1.0}}, matrix<double> {{1.0}})),
                numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {{1.0}}, matrix<double> {{1.0, 2.0}})),
                numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {{1.0, 2.0}}, matrix<double> {{1.0}})),
                numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {{1.0}}, matrix<double> {{1.0}, {2.0}})),
                numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_sylvester(matrix<double> {{1.0}}, matrix<double> {{std::numeric_limits<double>::quiet_NaN()}},
                                                             matrix<double> {{1.0}})),
                numerical::non_finite_error);
}

// A X + X Aᴴ = Q from one Schur form, as scipy.linalg.solve_continuous_lyapunov: real (2 × 2 blocks in R, so in
// J Rᴴ J) and complex, to rounding and to solve_sylvester with b = Aᴴ; empty; the refusals.
TEST(solve_continuous_lyapunov_takes_one_schur_form)
{
  const auto shifted = []<typename T>(const matrix<T>& m) {
                         std::vector<T> entries(m.begin(), m.end());
                         for (std::size_t i {0}; i < m.rows(); ++i) {
                           entries[(i * m.rows()) + i] += T {1.0};
                         }
                         return matrix<T> {m.rows(), m.rows(), entries};
                       };
  for (const std::size_t n : {std::size_t {1}, std::size_t {2}, std::size_t {7}, std::size_t {40}}) {
    // A shifted by I: its trigonometric part is of rank 2, and λᵢ + conj(λⱼ) of its zero eigenvalues would vanish
    const matrix<double> a {shifted(trigonometric<double>(n, n, 1.0))};
    const matrix<double> q {trigonometric<double>(n, n, 3.0)};
    const matrix<double> x {numerical::solve_continuous_lyapunov(a, q)};
    EXPECT(sylvester_residual(a, numerical::detail::adjoint_of(a), q, x) < 1e-14);
    EXPECT(relative_gap(x, numerical::solve_sylvester(a, numerical::detail::adjoint_of(a), q)) < 1e-12);
    const matrix<C> ac {shifted(trigonometric<C>(n, n, 1.0))};
    const matrix<C> qc {trigonometric<C>(n, n, 3.0)};
    const matrix<C> xc {numerical::solve_continuous_lyapunov(ac, qc)};
    EXPECT(sylvester_residual(ac, numerical::detail::adjoint_of(ac), qc, xc) < 1e-14);
    EXPECT(relative_gap(xc, numerical::solve_sylvester(ac, numerical::detail::adjoint_of(ac), qc)) < 1e-12);
  }
  EXPECT(numerical::solve_continuous_lyapunov(matrix<double> {0, 0, std::vector<double> {}}, matrix<double> {0, 0, std::vector<double> {}}).rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::solve_continuous_lyapunov(matrix<double> {{1.0, 2.0}}, matrix<double> {{1.0, 2.0}})),
                numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_continuous_lyapunov(matrix<double> {{1.0}}, matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_continuous_lyapunov(matrix<double> {{1.0}}, matrix<double> {{1.0}, {2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_continuous_lyapunov(matrix<double> {{std::numeric_limits<double>::quiet_NaN()}}, matrix<double> {{1.0}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::solve_continuous_lyapunov(matrix<double> {{1.0}}, matrix<double> {{std::numeric_limits<double>::infinity()}})),
                numerical::non_finite_error);
}

// The principal square root, as scipy.linalg.sqrtm: X² = A for a symmetric positive-definite matrix, a general real
// one with complex pairs (a rotation's root the half rotation), a complex one; a real eigenvalue below 0 refused in
// real arithmetic and its root +i √|λ| in complex; no root (a zero in a Jordan block) infinite there, the zero matrix's
// zero, an upper triangular matrix its own Schur form, an empty one empty; the refusals.
TEST(sqrtm_squares_back)
{
  const auto squares = []<typename T>(const matrix<T>& a, const matrix<T>& x) { return relative_gap(x * x, a) < 1e-13; };
  for (const std::size_t n : {std::size_t {1}, std::size_t {5}, std::size_t {30}}) {
    const matrix<double> m {trigonometric<double>(n, n, 1.0)};
    std::vector<double>  eye(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      eye[(i * n) + i] = 1.0;
    }
    const matrix<double> identity {n, n, eye};
    const matrix<double> spd      {(m * numerical::transpose(m)) + identity};
    EXPECT(squares(spd, numerical::sqrtm(spd)));
    const matrix<double> shifted  {m + (3.0 * identity)}; // complex pairs, none below 0
    EXPECT(squares(shifted, numerical::sqrtm(shifted)));
    std::vector<C> shift(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      shift[(i * n) + i] = C {3.0};
    }
    const matrix<C> complex {trigonometric<C>(n, n, 2.0) + matrix<C> {n, n, shift}}; // away from singular (its root ill-conditioned there)
    EXPECT(squares(complex, numerical::sqrtm(complex)));
  }
  const double         half     {std::sqrt(0.5)};
  const matrix<double> rotation {{0.0, -1.0}, {1.0, 0.0}};
  EXPECT(relative_gap(numerical::sqrtm(rotation), matrix<double> {{half, -half}, {half, half}}) < 1e-15);
  const matrix<double> negative {{-4.0, 1.0}, {0.0, -9.0}};
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(negative)), std::domain_error);
  EXPECT((numerical::complex_sqrtm(negative) == matrix<C> {{C {0.0, 2.0}, C {0.0, -0.2}}, {C {}, C {0.0, 3.0}}}));
  const matrix<double> pair_below {{-1.0, 2.0, 0.5}, {-3.0, -1.0, 1.0}, {0.0, 0.0, -2.0}}; // a pair and -2 (rsf2csf)
  const matrix<C>      root       {numerical::complex_sqrtm(pair_below)};
  std::vector<C>       entries(9);
  for (std::size_t i {0}; i < 3; ++i) {
    for (std::size_t j {0}; j < 3; ++j) {
      entries[(i * 3) + j] = C {pair_below(i, j)};
    }
  }
  EXPECT(relative_gap(root * root, matrix<C> {3, 3, entries}) < 1e-14);
  const matrix<double> jordan {numerical::sqrtm(matrix<double> {{0.0, 1.0}, {0.0, 0.0}})};
  EXPECT(jordan(0, 0) == 0.0 && std::isinf(jordan(0, 1)) && jordan(1, 0) == 0.0 && jordan(1, 1) == 0.0);
  EXPECT((numerical::sqrtm(matrix<double> {2, 2, std::vector<double>(4, 0.0)}) == matrix<double> {2, 2, std::vector<double>(4, 0.0)}));
  EXPECT((numerical::sqrtm(matrix<double> {{4.0, 0.0}, {0.0, 9.0}}) == matrix<double> {{2.0, 0.0}, {0.0, 3.0}}));
  EXPECT((numerical::sqrtm(matrix<C> {{C {-1.0}}}) == matrix<C> {{C {0.0, 1.0}}}));
  EXPECT(numerical::sqrtm(matrix<double> {0, 0, std::vector<double> {}}).rows() == 0);
  EXPECT(numerical::complex_sqrtm(matrix<double> {0, 0, std::vector<double> {}}).rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(matrix<C> {{C {1.0}, C {2.0}}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::complex_sqrtm(matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(matrix<double> {{std::numeric_limits<double>::infinity()}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(matrix<C> {{C {std::numeric_limits<double>::quiet_NaN()}}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::complex_sqrtm(matrix<double> {{std::numeric_limits<double>::quiet_NaN()}})), numerical::non_finite_error);
  // detail::real_matrix_root: sqrtm's real root where there is one, else complex_sqrtm's to the bit (Hermitian,
  // triangular, general), its eigensystem or Schur form computed once
  const matrix<double> symmetric_below {{-2.0, 1.0}, {1.0, 3.0}};
  const matrix<double> general_below   {{1.0, 2.0, 0.0}, {3.0, -1.0, 1.0}, {0.5, 1.0, -4.0}};
  for (const matrix<double>& below : {negative, pair_below, symmetric_below, general_below}) {
    matrix<C> complex_root;
    EXPECT(!numerical::detail::real_matrix_root(below, &complex_root).has_value());
    EXPECT((complex_root == numerical::complex_sqrtm(below)));
    EXPECT(!numerical::detail::real_matrix_root(below, nullptr).has_value());
  }
  const matrix<double> spd {{4.0, 1.0}, {1.0, 3.0}};
  for (const matrix<double>& real : {rotation, spd, matrix<double> {{4.0, 1.0}, {0.0, 9.0}}}) {
    matrix<C>                           untouched;
    const std::optional<matrix<double>> real_root {numerical::detail::real_matrix_root(real, &untouched)};
    EXPECT(real_root.has_value() && (*real_root == numerical::sqrtm(real)) && untouched.rows() == 0);
  }
}

namespace {

  //! \brief Whether `expm_frechet(a, e)` holds for \p a and \p e (`n × n`): `expm(a)` beside it, a central difference
  //!        of expm within \p tolerance, and the block matrix's exponential the same.
  template <typename T>
  bool frechet_holds(const matrix<T>& a,
                     const matrix<T>& e,
                     double           tolerance)
  {
    const auto [x, l] {numerical::expm_frechet(a, e)};
    double     largest {1.0};
    for (const T& v : a) {
      largest = std::max(largest, std::abs(v));
    }
    const double    h          {1e-6 * largest};
    const matrix<T> difference {T {1.0 / (2.0 * h)} *(numerical::expm(a + (T {h} *e)) - numerical::expm(a - (T {h} *e)))};
    const auto [xb, lb] {numerical::expm_frechet(a, e, numerical::frechet_method::block_enlarge)};
    return relative_gap(x, numerical::expm(a)) < 1e-13 && relative_gap(l, difference) < tolerance && relative_gap(xb, x) < 1e-12
           && relative_gap(lb, l) < 1e-11;
  }
} // namespace

// The Fréchet derivative of the exponential, as scipy.linalg.expm_frechet: a central difference of expm, real and
// complex, at norms taking each degree (3, 5, 7, 9) and 13 without and with squarings; expm itself beside it; the
// block matrix's exponential the same; empty operands; the refusals.
TEST(expm_frechet_is_the_derivative)
{
  for (const double scale : {1e-3, 0.03, 0.15, 0.35, 1.0, 20.0}) {
    EXPECT(frechet_holds(scale * trigonometric<double>(4, 4, 1.0), trigonometric<double>(4, 4, 2.0), 1e-5));
    EXPECT(frechet_holds(C {scale} *trigonometric<C>(4, 4, 1.0), trigonometric<C>(4, 4, 2.0), 1e-5));
  }
  const matrix<C> empty_c {0, 0, std::vector<C> {}};
  EXPECT(numerical::expm_frechet(empty_c, empty_c).second.rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<C> {{C {1.0}, C {2.0}}}, matrix<C> {{C {1.0}, C {2.0}}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<C> {{C {1.0}}}, matrix<C> {{C {1.0}, C {2.0}}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<C> {{C {1.0}}}, matrix<C> {{C {1.0}}, {C {2.0}}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<C> {{C {1.0}}}, matrix<C> {{C {std::numeric_limits<double>::quiet_NaN()}}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<C> {{C {std::numeric_limits<double>::infinity()}}}, matrix<C> {{C {1.0}}})),
                numerical::non_finite_error);
  const matrix<double> empty {0, 0, std::vector<double> {}};
  EXPECT(numerical::expm_frechet(empty, empty).second.rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<double> {{1.0, 2.0}}, matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<double> {{1.0}}, matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<double> {{1.0}}, matrix<double> {{1.0}, {2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<double> {{1.0}}, matrix<double> {{std::numeric_limits<double>::quiet_NaN()}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_frechet(matrix<double> {{std::numeric_limits<double>::infinity()}}, matrix<double> {{1.0}})),
                numerical::non_finite_error);
}

// The exponential's condition number, as scipy.linalg.expm_cond: a scalar's |a|; a diagonal matrix's from the divided
// differences of e^x (K diagonal, its entries (e^a − e^b) / (a − b) and e^a); complex; an empty matrix's 0; refusals.
TEST(expm_cond_of_closed_forms)
{
  EXPECT(std::abs(numerical::expm_cond(matrix<double> {{2.0}}) - 2.0) < 1e-14);
  EXPECT(std::abs(numerical::expm_cond(matrix<C> {{C {0.0, 3.0}}}) - 3.0) < 1e-14);
  const double gap {(std::exp(2.0) - std::numbers::e) / 1.0};
  const double k {std::max({std::numbers::e, std::exp(2.0), gap})};
  const double expected {k * std::sqrt(5.0) / std::sqrt(std::exp(2.0) + std::exp(4.0))};
  EXPECT(std::abs(numerical::expm_cond(matrix<double> {{1.0, 0.0}, {0.0, 2.0}}) - expected) < 1e-13 * expected);
  EXPECT(numerical::expm_cond(matrix<double> {0, 0, std::vector<double> {}}) == 0.0);
  EXPECT_THROWS(static_cast<void>(numerical::expm_cond(matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_cond(matrix<double> {{std::numeric_limits<double>::quiet_NaN()}})), numerical::non_finite_error);
}

// A function of a matrix by its Schur form and Parlett's recurrence, as scipy.linalg.funm: x² is A² (SciPy's example),
// e^x is expm with a small error estimate, a complex matrix's; a repeated eigenvalue (a zero denominator, left
// undivided as SciPy's) estimated at 1; an infinite value at infinity; an empty matrix; the refusals, f's count of values
// among them.
TEST(funm_of_eigenvalues_decades_apart)
{
  // Eigenvalues within a tenth of the largest modulus gathered under one circle: 0 and −30 beside −500, whose circle
  // of radius 60 lost all under exp (an error of 10¹⁰), 1 and 300 beside 10⁵ under √ (7 %). Parlett's recurrence
  // divides by their gaps alone; the entries are divided differences.
  using values = std::vector<C>;
  const auto apply = [](C (*g)(const C&)) {
                       return [g](const values& x) {
                                values y(x.size());
                                std::ranges::transform(x, y.begin(), g);
                                return y;
                              };
                     };
  const matrix<double>         t   {{0.0, 1.0, 0.0}, {0.0, -30.0, 1.0}, {0.0, 0.0, -500.0}};
  const numerical::funm_result e   {numerical::funm(t, apply([](const C& z) { return std::exp(z); }))};
  const double                 e01 {-std::expm1(-30.0) / 30.0};
  const double                 e12 {(std::exp(-30.0) - std::exp(-500.0)) / 470.0};
  const double                 e02 {(e01 - e12) / 500.0};
  EXPECT(std::abs(e.f(0, 1) - e01) < 1e-15 * e01 && std::abs(e.f(1, 2) - e12) < 1e-13 * e12 && std::abs(e.f(0, 2) - e02) < 1e-13 * e02);
  const matrix<double>         b   {{1.0, 1.0, 0.0}, {0.0, 300.0, 1.0}, {0.0, 0.0, 1e5}};
  const numerical::funm_result r   {numerical::funm(b, apply([](const C& z) { return std::sqrt(z); }))};
  const double                 r01 {1.0 / (1.0 + std::sqrt(300.0))};
  const double                 r12 {1.0 / (std::sqrt(300.0) + std::sqrt(1e5))};
  const double                 r02 {(r01 - r12) / (1.0 - 1e5)};
  EXPECT(std::abs(r.f(0, 1) - r01) < 1e-14 * r01 && std::abs(r.f(1, 2) - r12) < 1e-14 * r12 && std::abs(r.f(0, 2) - r02) < 1e-12 * std::abs(r02));
}

TEST(funm_of_a_tight_pair_beside_an_eigenvalue_30_away)
{
  // 0 and −10⁻¹² beside −30 and −5000: both relative bounds (a tenth and a hundredth of 5000) join −30 to the pair, and
  // Parlett's recurrence divides by 10⁻¹² (2·10⁻⁶); Davies and Higham's absolute bound of 0.1 gathers the pair alone.
  // Bidiagonal, ones above the diagonal: each entry a divided difference of exp.
  using values = std::vector<C>;
  const double                 l0 {0.0};
  const double                 l1 {-1e-12};
  const double                 l2 {-30.0};
  const double                 l3 {-5000.0};
  const matrix<double>         t  {{l0, 1.0, 0.0, 0.0}, {0.0, l1, 1.0, 0.0}, {0.0, 0.0, l2, 1.0}, {0.0, 0.0, 0.0, l3}};
  const numerical::funm_result e  {numerical::funm(t, [](const values& x) {
                                                     values y(x.size());
                                                     std::ranges::transform(x, y.begin(), [](const C& z) { return std::exp(z); });
                                                     return y;
                                                   })};
  const double d01 {-std::expm1(l1) / (l0 - l1)}; // (e⁰ − e^{l1}) / (0 − l1) without cancellation
  const double d12 {(std::exp(l1) - std::exp(l2)) / (l1 - l2)};
  const double d23 {(std::exp(l2) - std::exp(l3)) / (l2 - l3)};
  const double d02 {(d01 - d12) / (l0 - l2)};
  const double d13 {(d12 - d23) / (l1 - l3)};
  const double d03 {(d02 - d13) / (l0 - l3)};
  for (const auto& [i, j, exact] : {std::tuple {0, 1, d01}, std::tuple {1, 2, d12}, std::tuple {0, 2, d02}, std::tuple {1, 3, d13}, std::tuple {0, 3, d03}}) {
    EXPECT(std::abs(e.f(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) - exact) < 1e-13 * std::abs(exact));
  }
  EXPECT(e.error < 1e-12);
}

TEST(funm_by_parlett)
{
  using values = std::vector<C>;
  const auto square = [](const values& x) {
                        values y(x.size());
                        std::ranges::transform(x, y.begin(), [](const C& z) { return z * z; });
                        return y;
                      };
  const auto exponential = [](const values& x) {
                             values y(x.size());
                             std::ranges::transform(x, y.begin(), [](const C& z) { return std::exp(z); });
                             return y;
                           };
  const matrix<double>         a       {{1.0, 3.0}, {1.0, 4.0}};
  const numerical::funm_result squared {numerical::funm(a, square)};
  EXPECT(relative_gap(squared.f, numerical::detail::as_complex(a * a)) < 1e-14 && squared.error < 1e-14);
  const matrix<double>         b       {trigonometric<double>(6, 6, 1.0) + matrix<double> {{1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 2.0, 0.0, 0.0, 0.0, 0.0},
                                          {0.0, 0.0, 3.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 4.0, 0.0, 0.0},
                                          {0.0, 0.0, 0.0, 0.0, 5.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 6.0}}};
  const numerical::funm_result exp_b {numerical::funm(b, exponential)};
  EXPECT(relative_gap(exp_b.f, numerical::detail::as_complex(numerical::expm(b))) < 1e3 * exp_b.error && exp_b.error < 1e-12);
  const matrix<C>              c {trigonometric<C>(5, 5, 2.0)};
  EXPECT(relative_gap(numerical::funm(c, exponential).f, numerical::expm(c)) < 1e-10);
  const matrix<double>         block  {{2.0, 1.0}, {0.0, 2.0}}; // a repeated eigenvalue: Cauchy's integral on its block
  const numerical::funm_result jordan {numerical::funm(block, exponential)};
  EXPECT(relative_gap(jordan.f, numerical::detail::as_complex(numerical::expm(block))) < 1e-15 && jordan.error < 1e-15);
  const auto                   reciprocal = [](const values& x) {
                                              values y(x.size());
                                              std::ranges::transform(x, y.begin(), [](const C& z) { return C {1.0} / z.real(); });
                                              return y;
                                            };
  EXPECT(std::isinf(numerical::funm(matrix<double> {{0.0, 1.0}, {0.0, 3.0}}, reciprocal).error));
  EXPECT(numerical::funm(matrix<double> {0, 0, std::vector<double> {}}, exponential).f.rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::funm(matrix<double> {{1.0, 2.0}}, exponential)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::funm(matrix<C> {{C {std::numeric_limits<double>::quiet_NaN()}}}, exponential)), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::funm(matrix<double> {{1.0}}, [](const values&) { return values {}; })), numerical::dimension_error);
  const matrix<C> one {{C {1.0}}};
  EXPECT_THROWS(static_cast<void>(numerical::funm_from_schur(matrix<C> {{C {1.0}, C {2.0}}}, one, values {C {1.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::funm_from_schur(one, one, values {})), numerical::dimension_error);
  const matrix<C> none         {0, 0, std::vector<C> {}};
  EXPECT(numerical::funm_from_schur(none, none, values {}).f.rows() == 0);
  const matrix<C> repeated     {{C {2.0}, C {1.0}}, {C {}, C {2.0}}}; // Parlett's recurrence at a repeated eigenvalue: no division
  const matrix<C> identity_two {{C {1.0}, C {}}, {C {}, C {1.0}}};
  EXPECT(numerical::funm_from_schur(repeated, identity_two, values {C {std::exp(2.0)}, C {std::exp(2.0)}}).error == 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::funm_from_schur(one, matrix<C> {{C {1.0}, C {2.0}}}, values {C {1.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::funm_from_schur(one, matrix<C> {{C {1.0}}, {C {2.0}}}, values {C {1.0}})), numerical::dimension_error);
}

namespace {

  //! \brief Whether `expm(logm(a))` is \p a within \p tolerance (relative to its largest entry).
  template <typename T>
  bool logm_inverts(const matrix<T>& a,
                    double           tolerance)
  {
    const numerical::logm_result r {numerical::logm(a)};
    return relative_gap(numerical::expm(r.log), numerical::detail::as_complex(a)) < tolerance && !r.exactly_singular && !r.nearly_singular;
  }
} // namespace

// The principal logarithm, as scipy.linalg.logm: expm undoes it for real and complex matrices of every scale (the
// square roots and the Padé degrees each takes), real ones with complex pairs and with negative eigenvalues (a complex
// logarithm), upper triangular ones (no Schur form), near the identity (degrees 1 and 2); closed forms: a Jordan block
// (equal eigenvalues), -I (iπ I), eigenvalues close together and across the negative real axis (the unwinding number);
// zero and tiny eigenvalues reported; the refusals.
TEST(logm_inverts_expm)
{
  const matrix<double> identity3 {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  for (const double scale : {1e-9, 1e-4, 1e-2, 0.1, 0.5, 2.0, 10.0, 1e3}) {
    for (const std::size_t n : {std::size_t {1}, std::size_t {3}, std::size_t {8}}) {
      matrix<double>      a {trigonometric<double>(n, n, 1.0)};
      std::vector<double> shifted(a.begin(), a.end());
      for (std::size_t i {0}; i < n; ++i) {
        shifted[(i * n) + i] += 2.0 + static_cast<double>(i);
      }
      const matrix<double> b {scale * matrix<double> {n, n, shifted}};
      EXPECT(logm_inverts(b, 1e-12));
    }
    EXPECT(logm_inverts(identity3 + (scale * trigonometric<double>(3, 3, 4.0)), 1e-10));
    EXPECT(logm_inverts(numerical::detail::as_complex(identity3) + (C {0.0, scale} *trigonometric<C>(3, 3, 4.0)), 1e-10));
    EXPECT(logm_inverts(C {scale} *(trigonometric<C>(4, 4, 2.0) + C {0.0, 1.0} *numerical::detail::as_complex(trigonometric<double>(4, 4, 3.0))), 1e-11));
  }
  const matrix<double> rotation   {{0.0, -2.0}, {2.0, 0.0}}; // eigenvalues ±2i
  EXPECT(logm_inverts(rotation, 1e-14));
  const matrix<double> negative   {{-2.0, 1.0, 0.0}, {0.5, -3.0, 0.2}, {0.0, 0.1, 4.0}};
  EXPECT(logm_inverts(negative, 1e-13));
  const matrix<double> triangular {{2.0, 1.0, 3.0}, {0.0, 3.0, 1.0}, {0.0, 0.0, 0.5}};
  EXPECT(logm_inverts(triangular, 1e-14));
  EXPECT(logm_inverts(matrix<double> {{-2.0, 1.0}, {0.0, 3.0}}, 1e-14));
  const numerical::logm_result jordan {numerical::logm(matrix<double> {{2.0, 1.0}, {0.0, 2.0}})};
  EXPECT(relative_gap(jordan.log, matrix<C> {{C {std::log(2.0)}, C {0.5}}, {C {}, C {std::log(2.0)}}}) < 1e-15);
  const numerical::logm_result minus  {numerical::logm(matrix<double> {{-1.0, 0.0}, {0.0, -1.0}})};
  EXPECT(relative_gap(minus.log, matrix<C> {{C {0.0, std::numbers::pi}, C {}}, {C {}, C {0.0, std::numbers::pi}}}) < 1e-15);
  EXPECT(logm_inverts(matrix<double> {{1.0, 1.0}, {0.0, 1.0001}}, 1e-14));
  const C l1 {-1.0, 0.01};
  const C l2 {-1.0, -0.01};
  EXPECT(logm_inverts(matrix<C> {{l1, C {1.0}}, {C {}, l2}}, 1e-13));
  EXPECT(logm_inverts(matrix<C> {{C {-1.0, 0.5}, C {2.0}}, {C {}, C {-1.0, 0.5}}}, 1e-13));
  EXPECT(logm_inverts(matrix<C> {{C {1.3, 0.05}, C {0.01}}, {C {}, C {1.29, 0.05}}}, 1e-14)); // one square root
  const numerical::logm_result zero {numerical::logm(matrix<double> {{0.0, 1.0}, {0.0, 1.0}})};
  EXPECT(zero.exactly_singular && !zero.nearly_singular);
  const numerical::logm_result tiny {numerical::logm(matrix<double> {{1e-25, 0.0}, {0.0, 1.0}})};
  EXPECT(tiny.nearly_singular && !tiny.exactly_singular);
  EXPECT(numerical::logm(matrix<double> {0, 0, std::vector<double> {}}).log.rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::logm(matrix<double> {{1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::logm(matrix<C> {{C {std::numeric_limits<double>::quiet_NaN()}}})), numerical::non_finite_error);
}

// A real matrix whose real Schur form is triangular with no eigenvalue below 0 (dense or upper triangular, orders 2 to
// 150, past the square root's blocks of 64, eigenvalues spread, repeated, clustered about 1 and one 0) keeps real
// arithmetic: its logarithm's imaginary parts exactly 0 and its real parts the complex path's, and exp(log A) = A. The
// complex path's blocked square roots: a complex matrix of order 100, and a triangular one of order 70 with a zero on
// its diagonal (entry by entry there).
TEST(logm_keeps_real_arithmetic)
{
  for (const std::size_t n : {std::size_t {2}, std::size_t {9}, std::size_t {65}, std::size_t {150}}) {
    const matrix<double> mix {trigonometric<double>(n, n, 1.0)};
    std::vector<double>  spread(n * n, 0.0);
    std::vector<double>  repeated(n * n, 0.0);
    std::vector<double>  clustered(n * n, 0.0);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {i}; j < n; ++j) {
        const double off {i == j ? 0.0 : mix(i, j) / static_cast<double>(n)};
        spread[(i * n) + j]    = off;
        repeated[(i * n) + j]  = off;
        clustered[(i * n) + j] = off;
      }
      spread[(i * n) + i]    = 0.5 + (3.0 * static_cast<double>(i) / static_cast<double>(n));
      repeated[(i * n) + i]  = i % 2 == 0 ? 1.0 : 2.0;
      clustered[(i * n) + i] = 1.0 + (1e-4 * static_cast<double>(i % 3));
    }
    const matrix<double> similar {mix + (static_cast<double>(n) * matrix<double> {n, n, std::vector<double>(spread)})};
    for (const matrix<double>& a : {matrix<double> {n, n, spread}, matrix<double> {n, n, repeated}, matrix<double> {n, n, clustered},
                                    numerical::solve(similar, matrix<double> {n, n, spread} *similar)}) {
      const matrix<C> real_path {numerical::logm(a).log};
      EXPECT(std::ranges::all_of(real_path, [](const C& x) { return x.imag() == 0.0; }));
      EXPECT(relative_gap(real_path, numerical::logm(numerical::detail::as_complex(a)).log) < 1e-12);
      EXPECT(logm_inverts(a, 1e-12));
    }
  }
  const matrix<double>         zero_first {{0.0, 1.0, 2.0}, {0.0, 2.0, 1.0}, {0.0, 0.0, 3.0}};
  const numerical::logm_result singular   {numerical::logm(zero_first)};
  EXPECT(singular.exactly_singular && std::ranges::all_of(singular.log, [](const C& x) { return x.imag() == 0.0; }));
  const matrix<C>      dense              {trigonometric<C>(100, 100, 2.0) + (C {0.0, 1.0} *numerical::detail::as_complex(trigonometric<double>(100, 100, 3.0)))};
  numerical::buffer<C> shift(10000, C     {});
  numerical::buffer<C> upper(4900, C      {});
  for (std::size_t i {0}; i < 100; ++i) {
    shift[(i * 100) + i] = C {12.0};
  }
  EXPECT(logm_inverts(dense + matrix<C> {100, 100, shift}, 1e-11));
  for (std::size_t i {0}; i < 70; ++i) {
    for (std::size_t j {i}; j < 70; ++j) {
      upper[(i * 70) + j] = i == j ? C {i == 30 ? 0.0 : 1.0 + (static_cast<double>(i) / 10.0), i == 30 ? 0.0 : 0.5} : C {1.0 / static_cast<double>(1 + j - i)};
    }
  }
  const matrix<C> triangular {70, 70, std::move(upper)};
  const matrix<C> root       {numerical::sqrtm(triangular)};
  EXPECT(relative_gap(root * root, triangular) < 1e-12);
}

// The moduli the norms of expm take: √(x² + y²) where the largest part is within [2⁻⁵⁰⁰, 2⁵⁰⁰], hypot outside it, where
// a square would overflow (3e300 + 4e300 i, 5e300) or vanish (3e-310 + 4e-310 i, 5e-310); a real entry's |x|.
TEST(expm_moduli_keep_to_the_range_of_their_squares)
{
  using numerical::buffer;
  EXPECT((numerical::detail::entry_moduli(buffer<C> {C {3.0, 4.0}, C {0.0, -1.0}}) == buffer<double> {5.0, 1.0}));
  EXPECT((numerical::detail::entry_moduli(buffer<C> {C {3e300, 4e300}, C {1.0}}) == buffer<double> {std::abs(C {3e300, 4e300}), 1.0}));
  EXPECT(numerical::detail::entry_moduli(buffer<C> {C {3e-310, 4e-310}})[0] == std::abs(C {3e-310, 4e-310}));
  EXPECT(numerical::detail::entry_moduli(buffer<C> {C {3e-310, 4e-310}})[0] > 0.0);
  EXPECT((numerical::detail::entry_moduli(buffer<double> {-2.0, 3.0}) == buffer<double> {2.0, 3.0}));
  EXPECT(numerical::detail::one_norm(buffer<C> {C {3.0, 4.0}, C {}, C {0.0, 1.0}, C {1.0}}, 2) == 6.0);
}

// A real form's 2 × 2 blocks scaled before their eigenvalue (b·c past √DBL_MAX overflowed, the rotation NaN): logm and
// the complex square root of matrices from 10⁻³⁰⁰ to 10³⁰⁰ with a pair of complex eigenvalues; log(s R) = ln s I + π/2 R
// for the rotation R by a quarter turn. A triangular form whose square roots are not finite refused, not iterated for
// ever.
TEST(logm_and_sqrtm_hold_at_extreme_scales)
{
  for (const double s : {1e-300, 1e-200, 1e150, 1e160, 1e200, 1e300}) {
    const matrix<double> rotation {{0.0, -s}, {s, 0.0}};
    const double         half_pi  {std::numbers::pi / 2.0};
    const matrix<C>      want     {{C {std::log(s)}, C {-half_pi}}, {C {half_pi}, C {std::log(s)}}};
    EXPECT(relative_gap(numerical::logm(rotation).log, want) < 1e-14);
    const matrix<double> pair     {{-s, 0.5 * s}, {-0.5 * s, -s}};
    const matrix<C>      root     {numerical::complex_sqrtm(pair)};
    EXPECT(relative_gap(root * root, numerical::detail::as_complex(pair)) < 1e-14);
  }
  const numerical::buffer<C> broken {C {4.0}, C {std::numeric_limits<double>::quiet_NaN()}, C {}, C {9.0}};
  EXPECT_THROWS(static_cast<void>(numerical::detail::inverse_squaring(broken, 2)), numerical::convergence_error);
}

namespace {

  //! \brief `x` to the whole power \p k, complex.
  matrix<C> whole_power(const matrix<C>& x,
                        int              k)
  {
    matrix<C> result {x};
    for (int i {1}; i < k; ++i) {
      result = result * x;
    }
    return result;
  }
} // namespace

// Fractional powers: (A^(1/k))^k = A for k = 2, 3 and 4, of a dense real matrix (by its Schur form), an upper
// triangular one, a diagonal one, a complex one, one with a negative eigenvalue (no principal branch there: no
// diagonal written exactly); A^p A^(−p) = I with p from the floor (1.3) and from the ceiling (2.7) of the condition's
// choice; whole powers by repeated squaring (0, 3, −2); a singular A by funm (its smallest singular value 0, and a
// zero on its triangular form's diagonal behind a nonzero one), a negative power of it refused; a symmetric A with
// p > 0 by its eigendecomposition (the diagonal one, an indefinite one), with p < 0 by its eigenvectors' similarity;
// the refusals.
TEST(fractional_matrix_power_inverts_whole_powers)
{
  const auto           complex_of = [](const matrix<double>& a) { return numerical::detail::as_complex(a); };
  const matrix<double> dense      {{4.0, 1.0, 0.5}, {0.3, 3.0, 0.2}, {0.1, 0.4, 2.0}};
  const matrix<double> triangular {{4.0, 1.0, 0.5}, {0.0, 3.0, 0.2}, {0.0, 0.0, 2.0}};
  const matrix<double> diagonal   {{4.0, 0.0}, {0.0, 9.0}};
  const matrix<C>      complex    {{C {2.0, 1.0}, C {0.5, -0.3}}, {C {0.2, 0.1}, C {3.0, -0.5}}};
  const matrix<double> negative   {{-2.0, 1.0}, {0.0, 3.0}};
  for (const int k : {2, 3, 4}) {
    const double p {1.0 / k};
    EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(dense, p), k), complex_of(dense)) < 1e-14);
    EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(triangular, p), k), complex_of(triangular)) < 1e-14);
    EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(diagonal, p), k), complex_of(diagonal)) < 1e-14);
    EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(complex, p), k), complex) < 1e-14);
    EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(negative, p), k), complex_of(negative)) < 1e-13); // no exact diagonal there
  }
  const matrix<C> identity {{C {1.0}, C {}, C {}}, {C {}, C {1.0}, C {}}, {C {}, C {}, C {1.0}}};
  for (const double p : {1.3, 2.7, -1.25}) {
    EXPECT(relative_gap(numerical::fractional_matrix_power(dense, p) * numerical::fractional_matrix_power(dense, -p), identity) < 1e-14);
  }
  EXPECT(relative_gap(numerical::fractional_matrix_power(dense, 0.0), identity) == 0.0);
  EXPECT(relative_gap(numerical::fractional_matrix_power(dense, 3.0), complex_of(dense * dense * dense)) < 1e-15);
  EXPECT(relative_gap(numerical::fractional_matrix_power(dense, -2.0) * complex_of(dense * dense), identity) < 1e-14);
  const matrix<double> indefinite      {{1.0, 2.0}, {2.0, 1.0}}; // symmetric, eigenvalues 3 and −1: V Λᵖ Vᴴ, complex
  EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(indefinite, 0.5), 2), complex_of(indefinite)) < 1e-15);
  // a diagonal triangular form entry by entry: a negative power (no eigendecomposition then), a complex diagonal
  EXPECT(relative_gap(numerical::fractional_matrix_power(diagonal, -0.5), matrix<C> {{C {0.5}, C {}}, {C {}, C {1.0 / 3.0}}}) < 1e-15);
  const matrix<C> complex_diagonal     {{C {0.0, 4.0}, C {}}, {C {}, C {9.0}}};
  EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(complex_diagonal, 0.5), 2), complex_diagonal) < 1e-15);
  // a Hermitian A's negative power by the upper triangle of Vᴴ A V, V its eigenvectors: real symmetric, indefinite (the
  // principal branch: (−1)^(−1/2) = −i), complex
  const matrix<double> symmetric {{4.0, 1.0, 0.5}, {1.0, 3.0, 0.2}, {0.5, 0.2, 2.0}};
  EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(symmetric, -0.5), 2) * complex_of(symmetric), identity) < 1e-14);
  EXPECT(relative_gap(numerical::fractional_matrix_power(symmetric, -1.25) * numerical::fractional_matrix_power(symmetric, 1.25), identity) < 1e-14);
  const matrix<C> pair_identity        {{C {1.0}, C {}}, {C {}, C {1.0}}};
  EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(indefinite, -0.5), 2) * complex_of(indefinite), pair_identity) < 1e-14);
  const matrix<C> hermitian            {{C {2.0}, C {0.5, -0.3}}, {C {0.5, 0.3}, C {3.0}}};
  EXPECT(relative_gap(whole_power(numerical::fractional_matrix_power(hermitian, -0.5), 2) * hermitian, pair_identity) < 1e-14);
  const matrix<double> zero_eigenvalue {{0.0, 0.0}, {0.0, 4.0}};
  EXPECT(relative_gap(numerical::fractional_matrix_power(zero_eigenvalue, 1.5), matrix<C> {{C {}, C {}}, {C {}, C {8.0}}}) < 1e-15);
  const matrix<double> rank_one        {{3.0, 1.0}, {3.0, 1.0}};                                               // its smallest singular value 3e-16, its Schur form's 0 exact
  EXPECT(relative_gap(numerical::fractional_matrix_power(rank_one, 0.5), complex_of(0.5 * rank_one)) < 1e-15); // A² = 4A
  const matrix<double> zero_first      {{0.0, 1.0}, {0.0, 4.0}};                                               // T(0, 0) = 0: no Schur–Padé, funm of x^0.5
  const matrix<C>      root            {numerical::fractional_matrix_power(zero_first, 0.5)};
  EXPECT(relative_gap(root * root, complex_of(zero_first)) < 1e-14);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(zero_first, -0.5)), numerical::singular_matrix_error);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(zero_eigenvalue, -0.5)), numerical::singular_matrix_error);
  // singular Hermitian matrices whose smallest singular value rounds above 0: a zero on Vᴴ A V's diagonal refuses alike
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(matrix<double> {{1.0, 1.0}, {1.0, 1.0}}, -0.5)), numerical::singular_matrix_error);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(matrix<C> {{C {1.0}, C {0.0, 1.0}}, {C {0.0, -1.0}, C {1.0}}}, -0.5)),
                numerical::singular_matrix_error);
  EXPECT(numerical::fractional_matrix_power(matrix<double> {0, 0, std::vector<double> {}}, 0.5).rows() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(matrix<double> {{1.0, 2.0}}, 0.5)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(matrix<double> {{std::numeric_limits<double>::quiet_NaN()}}, 0.5)),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::fractional_matrix_power(dense, std::numeric_limits<double>::infinity())), std::invalid_argument);
}

// A triangle whose strict upper part is a rounding (1e-7 of its diagonal here) to a fractional power to first order in
// that part: the Padé steps' power to the square of it, its diagonal positive, negative (the principal branch) and
// complex; without the part, 1e-7 apart; a real one of positive diagonal in real arithmetic, the complex one's.
TEST(a_nearly_diagonal_triangle_s_power_to_first_order)
{
  namespace d = numerical::detail;
  const std::size_t                  n          {4};
  const std::vector<C>               diagonal   {C {4.0}, C {1.0}, C {-0.25}, C {2.0, 1.0}};
  numerical::buffer<C>               t(n * n, C {});
  std::uint64_t                      state      {12345};
  for (std::size_t i {0}; i < n; ++i) {
    t[(i * n) + i] = diagonal[i];
    for (std::size_t j {i + 1}; j < n; ++j) {
      state          = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      t[(i * n) + j] = C {1e-7 * ((static_cast<double>(state >> 11U) / 9007199254740992.0) - 0.5)};
    }
  }
  for (const double p : {-0.5, 0.3, -0.75}) {
    const matrix<C> first               {n, n, d::nearly_diagonal_power(t, n, p)};
    const matrix<C> pade                {n, n, d::triangular_power(t, n, p)};
    EXPECT(relative_gap(first, pade) < 1e-13);
    numerical::buffer<C> alone(n * n, C {});
    for (std::size_t i {0}; i < n; ++i) {
      alone[(i * n) + i] = pade(i, i);
    }
    EXPECT(relative_gap(matrix<C> {n, n, std::move(alone)}, pade) > 1e-9); // the part matters at this size
  }
  // a real triangle of positive diagonal in real arithmetic: the complex one's to rounding
  numerical::buffer<double> real(n * n, 0.0);
  numerical::buffer<C>      as_complex(n * n, C {});
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {i}; j < n; ++j) {
      real[(i * n) + j]       = i == j ? 0.5 + static_cast<double>(i) : t[(i * n) + j].real();
      as_complex[(i * n) + j] = C {real[(i * n) + j]};
    }
  }
  for (const double p : {-0.5, 0.3}) {
    const matrix<double> real_power {n, n, d::nearly_diagonal_power(matrix<double> {n, n, real}, p)};
    EXPECT(relative_gap(d::as_complex(real_power), matrix<C> {n, n, d::nearly_diagonal_power(as_complex, n, p)}) < 1e-15);
    EXPECT(relative_gap(d::as_complex(real_power), matrix<C> {n, n, d::triangular_power(as_complex, n, p)}) < 1e-13);
  }
}

namespace {

  //! \brief A symmetric (Hermitian, for complex) matrix of order \p n, its eigenvalues from 1 to about 1 + \p n / 4.
  template <typename T>
  matrix<T> hermitian_drawn(std::size_t n,
                            double      shift)
  {
    std::vector<T> entries(n * n);
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j <= i; ++j) {
        const double re    {std::sin(static_cast<double>((i * 7) + (j * 3)))};
        T            value {re / std::sqrt(static_cast<double>(n))};
        if constexpr (std::is_same_v<T, C>) {
          value += C {0.0, i == j ? 0.0 : std::cos(static_cast<double>(i + (2 * j))) / std::sqrt(static_cast<double>(n))};
        }
        entries[(i * n) + j] = i == j ? T {shift + std::abs(re)} : value;
        entries[(j * n) + i] = numerical::detail::conj_of(entries[(i * n) + j]);
      }
    }
    return matrix<T> {n, n, entries};
  }
} // namespace

// A Hermitian matrix (to the bit) by its eigendecomposition, V f(Λ) Vᴴ: expm from order 64 (e^A e^−A = I; below, the
// Padé path), logm and sqrtm (expm(logm A) = A, (√A)² = A, Hermitian results), real and complex; a negative eigenvalue
// (a complex logarithm and root, the real sqrtm refused); an eigenvalue 0 left to the general logm (SciPy's singular
// cases, flagged); funm of x ↦ 1/x at 0 (an infinite estimate); a diagonal with an imaginary part, and an asymmetric
// entry, not taken as Hermitian; order 0.
TEST(hermitian_matrix_functions_take_the_eigendecomposition)
{
  for (const std::size_t n : {std::size_t {5}, std::size_t {80}}) {
    const matrix<double> a {hermitian_drawn<double>(n, 3.0)};
    const matrix<C>      h {hermitian_drawn<C>(n, 3.0)};
    EXPECT(relative_gap(numerical::detail::as_complex(numerical::expm(a) * numerical::expm(-1.0 * a)),
                        numerical::detail::as_complex(numerical::expm(matrix<double> {n, n, std::vector<double>(n * n, 0.0)})))
           < 1e-12);
    EXPECT(relative_gap(numerical::expm(h) * numerical::expm(C {-1.0} *h), numerical::expm(matrix<C> {n, n, std::vector<C>(n * n, C {})})) < 1e-12);
    EXPECT(logm_inverts(a, 1e-12));
    EXPECT(logm_inverts(h, 1e-12));
    const matrix<double> root {numerical::sqrtm(a)};
    EXPECT(relative_gap(numerical::detail::as_complex(root * root), numerical::detail::as_complex(a)) < 1e-13);
    EXPECT((root == numerical::transpose(root)));
    const matrix<C> complex_root {numerical::sqrtm(h)};
    EXPECT(relative_gap(complex_root * complex_root, h) < 1e-13);
    EXPECT(relative_gap(numerical::complex_sqrtm(a) * numerical::complex_sqrtm(a), numerical::detail::as_complex(a)) < 1e-13);
  }
  std::vector<double> lopsided(std::size_t {80} *80, 0.0); // order 80, not symmetric: the Padé path
  for (std::size_t i {0}; i < 80; ++i) {
    lopsided[(i * 80) + i]              = 0.5;
    lopsided[(i * 80) + ((i + 1) % 80)] = 0.25;
  }
  const matrix<double> shift {80, 80, lopsided};
  EXPECT(relative_gap(numerical::detail::as_complex(numerical::expm(shift) * numerical::expm(-1.0 * shift)),
                      numerical::detail::as_complex(numerical::expm(matrix<double> {80, 80, std::vector<double>(std::size_t {80} *80, 0.0)})))
         < 1e-12);
  std::vector<C> cyclic(std::size_t {130} *130, C {}); // complex, its diagonal real, not Hermitian: Padé, a solve of 130 columns
  for (std::size_t i {0}; i < 130; ++i) {
    cyclic[(i * 130) + i]               = C {0.5};
    cyclic[(i * 130) + ((i + 1) % 130)] = C {0.0, 0.25};
  }
  const matrix<C> turn {130, 130, cyclic};
  EXPECT(!numerical::detail::exactly_hermitian(turn));
  EXPECT(relative_gap(numerical::expm(turn) * numerical::expm(C {-1.0} *turn), numerical::expm(matrix<C> {130, 130, std::vector<C>(std::size_t {130} *130, C {})})) < 1e-12);
  const matrix<double> idempotent {{0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}}; // A² = A: its root, 0 over 0 inside
  EXPECT(relative_gap(numerical::detail::as_complex(numerical::sqrtm(idempotent)), numerical::detail::as_complex(idempotent)) < 1e-15);
  EXPECT(relative_gap(numerical::complex_sqrtm(idempotent), numerical::detail::as_complex(idempotent)) < 1e-15);
  const matrix<double> indefinite           {{-1.0, 0.5}, {0.5, 2.0}};
  const matrix<C>      hermitian_indefinite {{C {-1.0}, C {0.5, 0.5}}, {C {0.5, -0.5}, C {2.0}}};
  const matrix<C>      complex_root         {numerical::sqrtm(hermitian_indefinite)};
  EXPECT(relative_gap(complex_root * complex_root, hermitian_indefinite) < 1e-14);
  const matrix<C>      root                 {numerical::complex_sqrtm(indefinite)};
  EXPECT(relative_gap(root * root, numerical::detail::as_complex(indefinite)) < 1e-14);
  EXPECT(logm_inverts(indefinite, 1e-13));
  EXPECT_THROWS(static_cast<void>(numerical::sqrtm(indefinite)), std::domain_error);
  const matrix<double>         singular {{0.0, 0.0}, {0.0, 1.0}};
  const numerical::logm_result zero     {numerical::logm(singular)};
  EXPECT(zero.exactly_singular);
  const auto reciprocal = [](const std::vector<C>& x) {
                            std::vector<C> y(x.size());
                            std::ranges::transform(x, y.begin(), [](const C& z) { return C {1.0} / z; });
                            return y;
                          };
  EXPECT(std::isinf(numerical::funm(singular, reciprocal).error));
  EXPECT(numerical::funm(matrix<double> {{2.0, 1.0}, {1.0, 3.0}}, reciprocal).error == std::numeric_limits<double>::epsilon());
  EXPECT(!numerical::detail::exactly_hermitian(matrix<C> {{C {1.0, 1.0}}}));
  EXPECT(!numerical::detail::exactly_hermitian(matrix<double> {{1.0, 2.0}, {3.0, 1.0}}));
  EXPECT(numerical::sqrtm(matrix<double> {0, 0, std::vector<double> {}}).rows() == 0);
  EXPECT(numerical::sqrtm(matrix<C> {0, 0, std::vector<C> {}}).rows() == 0);
}

// funm's clusters within 0.1 and their circles' points as their integrals ask: gaps of 0.03 (Parlett's recurrence lost
// 4·10⁶ ε there), an evenly spread spectrum (64 eigenvalues on [0.05, 1]: 10¹³ ε), a random matrix's cluster of 17
// that wants 1024 points; chained clusters no circle separates (order 44) taken within 0.01 at once; a pole of f
// between two eigenvalues 0.06 apart, inside their circle, answered within 0.01 (Parlett's recurrence there); f
// whose circle values make each integral's estimate halve at each doubling, up to the most points; f answering
// other than one value per point when asked for more, refused; a plan's counts other than its circles', refused.
TEST(funm_takes_the_points_its_integrals_ask)
{
  using values = std::vector<C>;
  const auto exponential = [](const values& x) {
                             values y(x.size());
                             std::ranges::transform(x, y.begin(), [](const C& z) { return std::exp(z); });
                             return y;
                           };
  const auto sine_matrix = [](std::size_t n) { // a random-like matrix of spectral radius about 2
                             std::vector<double> entries(n * n);
                             for (std::size_t e {0}; e < n * n; ++e) {
                               const double k {static_cast<double>(e)};
                               entries[e] = std::sin(1.0 + (0.7 * k) + (0.013 * k * k)) * 2.0 / std::sqrt(static_cast<double>(n));
                             }
                             return matrix<double> {n, n, entries};
                           };
  std::vector<double> gaps(64, 0.0);
  for (std::size_t i {0}; i < 8; ++i) {
    gaps[(i * 8) + i] = 1.0 + (0.03 * static_cast<double>(i));
    for (std::size_t j {i + 1}; j < 8; ++j) {
      gaps[(i * 8) + j] = std::sin(1.0 + static_cast<double>((i * 8) + j));
    }
  }
  const std::size_t   m {64};
  std::vector<double> line(m * m, 0.0); // eigenvalues 0.05 … 1 on the diagonal of an upper triangle
  for (std::size_t i {0}; i < m; ++i) {
    line[(i * m) + i] = 0.05 + (0.95 * static_cast<double>(i) / static_cast<double>(m - 1));
    for (std::size_t j {i + 1}; j < m; ++j) {
      line[(i * m) + j] = 0.3 * std::sin(static_cast<double>((i * m) + j));
    }
  }
  for (const matrix<double>& a : {matrix<double> {8, 8, gaps}, matrix<double> {m, m, line}, sine_matrix(96), sine_matrix(44)}) {
    const numerical::funm_result r {numerical::funm(a, exponential)};
    EXPECT(relative_gap(r.f, numerical::detail::as_complex(numerical::expm(a))) < 1e-13 && r.error < 1e-12);
  }
  const matrix<double>         pair    {{1.0, 1.0}, {0.0, 1.06}};
  const C                      pole    {1.03};
  const numerical::funm_result inverse {numerical::funm(pair, [pole](const values& x) {
                                                          values y(x.size());
                                                          std::ranges::transform(x, y.begin(), [pole](const C& z) { return C {1.0} / (z - pole); });
                                                          return y;
                                                        })};
  EXPECT(relative_gap(inverse.f, numerical::detail::as_complex(numerical::inverse(matrix<double> {{1.0 - 1.03, 1.0}, {0.0, 1.06 - 1.03}}))) < 1e-14);
  const matrix<double> close {{1.0, 1.0}, {0.0, 1.001}};
  std::size_t          calls {0};
  std::size_t          asked {0};
  const auto           noisy = [&](const values& x) { // the first call's circle values 1 % low, then exact
                                 values y {exponential(x)};
                                 for (std::size_t k {calls == 0 ? 2 : y.size()}; k < y.size(); ++k) {
                                   y[k] *= 0.99;
                                 }
                                 ++calls;
                                 asked += x.size();
                                 return y;
                               };
  const numerical::funm_result capped {numerical::funm(close, noisy)};
  EXPECT(asked >= 2 + numerical::detail::contour_points_most && relative_gap(capped.f, numerical::detail::as_complex(numerical::expm(close))) < 1e-14);
  std::size_t later                   {0};
  EXPECT_THROWS(static_cast<void>(numerical::funm(sine_matrix(96), [&](const values& x) { return ++later == 1 ? exponential(x) : values {C {1.0}}; })),
                numerical::dimension_error);
  // the plan and its points by hand, finished at once (the one pass of each circle's 64 points); Parlett's recurrence
  // through every superdiagonal of eigenvalues well apart
  const matrix<double>       mixed    {{1.0, 1.0, 0.5}, {0.0, 1.001, 1.0}, {0.0, 0.0, 3.0}}; // a cluster and one eigenvalue alone
  const matrix<double>       distinct {{1.0, 3.0}, {0.0, 4.0}};                              // eigenvalues 1 and 4: no cluster, Parlett's recurrence
  const numerical::funm_plan plain    {numerical::plan_funm(distinct)};
  EXPECT(plain.counts.empty() && relative_gap(numerical::finish_funm(plain, exponential(plain.points)).f, numerical::detail::as_complex(numerical::expm(distinct))) < 1e-14);
  EXPECT_THROWS(static_cast<void>(numerical::funm(distinct, [](const values&) { return values {C {1.0, 0.0}}; })), numerical::dimension_error);
  const numerical::funm_plan by_hand {numerical::plan_funm(mixed)};
  EXPECT(relative_gap(numerical::finish_funm(by_hand, exponential(by_hand.points)).f, numerical::detail::as_complex(numerical::expm(mixed))) < 1e-14);
  const matrix<double> apart         {{1.0, 0.5, 0.25, 0.125}, {0.0, 2.0, 0.5, 0.25}, {0.0, 0.0, 3.0, 0.5}, {0.0, 0.0, 0.0, 4.0}};
  EXPECT(relative_gap(numerical::funm(apart, exponential).f, numerical::detail::as_complex(numerical::expm(apart))) < 1e-14);
  numerical::funm_plan plan          {numerical::plan_funm(sine_matrix(96))};
  plan.counts.push_back(64);
  EXPECT_THROWS(static_cast<void>(numerical::finish_funm(plan, exponential(plan.points))), numerical::dimension_error);
  // a plan's counts or points other than its circles': an odd count, none, a sum the points do not hold, fewer
  // points than eigenvalues
  const matrix<double> two {{1.0, 1.0, 0.5, 0.2}, {0.0, 1.001, 1.0, 0.5}, {0.0, 0.0, 3.0, 1.0}, {0.0, 0.0, 0.0, 3.001}}; // two clusters
  for (const std::size_t count : {std::size_t {3}, std::size_t {0}}) { // the other circle's points kept
    numerical::funm_plan edited {numerical::plan_funm(two)};
    edited.counts[0] = count;
    edited.points    = numerical::funm_points(edited);
    EXPECT_THROWS(static_cast<void>(numerical::finish_funm(edited, exponential(edited.points))), numerical::dimension_error);
  }
  numerical::funm_plan stale {numerical::plan_funm(mixed)};
  stale.counts[0] = 128; // its points still 64 on the circle
  EXPECT_THROWS(static_cast<void>(numerical::finish_funm(stale, exponential(stale.points))), numerical::dimension_error);
  numerical::funm_plan empty {numerical::plan_funm(mixed)};
  empty.points.clear();
  EXPECT_THROWS(static_cast<void>(numerical::finish_funm(empty, values {})), numerical::dimension_error);
}


// funm where eigenvalues gather (within 10⁻² of the largest, or of 1): the Schur form reordered by clusters, each
// cluster's block by Cauchy's integral on a circle (64 trapezoidal points, the even 32's the estimate), the blocks above
// by the block recurrence. Jordan blocks (exp, cos), eigenvalues 10⁻⁸ apart, a cluster beside a single eigenvalue
// (its circle kept off it), a similarity of a Jordan block, eigenvalues 0.003 and 0.009 apart (Parlett's recurrence lost
// 10¹¹ ε there), all within a few ε of the exponential; f identically 0 on
// a cluster; f not finite at an eigenvalue (∞), a circle over f's singularity (its diagonal not f's: 1); f's values
// not one per point refused.
TEST(funm_of_gathered_eigenvalues_takes_cauchys_integral)
{
  using values = std::vector<C>;
  const auto map = [](auto g) {
                     return [g](const values& x) {
                              values y(x.size());
                              std::ranges::transform(x, y.begin(), g);
                              return y;
                            };
                   };
  const auto exponential = map([](const C& z) { return std::exp(z); });
  const auto jordan      = [](std::size_t n, double lambda) {
                             std::vector<double> entries(n * n, 0.0);
                             for (std::size_t i {0}; i < n; ++i) {
                               entries[(i * n) + i] = lambda;
                               if (i + 1 < n) {
                                 entries[(i * n) + i + 1] = 1.0;
                               }
                             }
                             return matrix<double> {n, n, entries};
                           };
  for (const auto& a : {jordan(4, 0.5), jordan(8, 2.0), matrix<double> {{1.0, 1.0, 0.5}, {0.0, 1.0 + 1e-8, 1.0}, {0.0, 0.0, 1.0 + 2e-8}},
                        matrix<double> {{1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0005}}, matrix<double> {{3.0, 1.0, 2.0}, {0.0, 1.0, 1.0}, {0.0, 0.0, 1.0}}, matrix<double> {{1.0, 1.0, 2.0}, {0.0, 1.0, 1.0}, {0.0, 0.0, 3.0}}}) {
    const numerical::funm_result r {numerical::funm(a, exponential)};
    EXPECT(relative_gap(r.f, numerical::detail::as_complex(numerical::expm(a))) < 1e-14 && r.error < 1e-14);
  }
  for (const double gap : {0.003, 0.009}) { // eigenvalues 1 + k gap, within the bound: one cluster, no recurrence by gap
    std::vector<double> entries(64, 0.0);
    for (std::size_t i {0}; i < 8; ++i) {
      entries[(i * 8) + i] = 1.0 + (gap * static_cast<double>(i));
      for (std::size_t j {i + 1}; j < 8; ++j) {
        entries[(i * 8) + j] = std::sin(1.0 + static_cast<double>((i * 8) + j));
      }
    }
    const matrix<double> a {8, 8, entries};
    EXPECT(relative_gap(numerical::funm(a, exponential).f, numerical::detail::as_complex(numerical::expm(a))) < 1e-14);
  }
  const matrix<double> q       {{1, 2, 0, 1, 0}, {0, 1, 3, 0, 1}, {1, 0, 1, 2, 0}, {2, 1, 0, 1, 1}, {0, 1, 1, 0, 2}};
  const matrix<double> similar {q * jordan(5, 0.5) * numerical::inverse(q)};
  EXPECT(relative_gap(numerical::funm(similar, exponential).f, numerical::detail::as_complex(numerical::expm(similar))) < 1e-13);
  const matrix<C> cosine {numerical::funm(jordan(8, 2.0), map([](const C& z) { return std::cos(z); })).f};
  const matrix<C> i_j    {C {0.0, 1.0} *numerical::detail::as_complex(jordan(8, 2.0))};
  EXPECT(relative_gap(C {2.0} *cosine, numerical::expm(i_j) + numerical::expm(C {-1.0} *i_j)) < 1e-14);
  EXPECT(numerical::funm(jordan(3, 1.0), map([](const C&) { return C {}; })).error < 1e-15);
  EXPECT(std::isinf(numerical::funm(jordan(3, 0.0), map([](const C& z) { return C {1.0} / z; })).error));
  EXPECT(numerical::funm(jordan(3, 0.05), map([](const C& z) { return std::log(z); })).error == 1.0);
  EXPECT_THROWS(static_cast<void>(numerical::funm(jordan(3, 1.0), [](const values&) { return values {C {1.0}}; })), numerical::dimension_error);
}

namespace {

  //! \brief An `rows × cols` matrix of pseudo-random entries in [−scale, scale) (complex parts for a complex `T`).
  template <typename T>
  matrix<T> drawn_matrix(std::size_t   rows,
                         std::size_t   cols,
                         double        scale,
                         std::uint64_t seed)
  {
    std::uint64_t  state {seed};
    const auto     draw = [&state, scale] {
                            state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
                            return scale * ((static_cast<double>(state >> 11U) * 0x1.0p-52) - 1.0);
                          };
    std::vector<T> entries(rows * cols);
    for (T& entry : entries) {
      if constexpr (std::is_same_v<T, double>) {
        entry = draw();
      }
      else {
        const double re {draw()};
        entry = T {re, draw()};
      }
    }
    return matrix<T> {rows, cols, entries};
  }

  //! \brief `t A`.
  template <typename T>
  matrix<T> scaled_by(const matrix<T>& a,
                      double           t)
  {
    std::vector<T> entries(a.begin(), a.end());
    for (T& entry : entries) {
      entry *= t;
    }
    return matrix<T> {a.rows(), a.cols(), entries};
  }
} // namespace

// e^{tA} B without e^{tA}: expm(t A) B's to rounding for real and complex matrices of small and large norm (the
// exact norm's plan and the estimated powers'), one and several columns, a negative time; a multiple of the identity
// (the trace shift leaves nothing), a zero time, empty shapes; the refusals.
TEST(expm_multiply_is_expm_times_b)
{
  bool close {true};
  for (const double scale : {0.05, 1.0, 12.0}) {
    for (const std::size_t k : {std::size_t {1}, std::size_t {3}}) {
      const matrix<double> a {drawn_matrix<double>(40, 40, scale, 7)};
      const matrix<double> b {drawn_matrix<double>(40, k, 1.0, 11)};
      for (const double t : {1.0, -0.7}) {
        close = close && relative_gap(numerical::expm_multiply(a, b, t), numerical::expm(scaled_by(a, t)) * b) < 1e-12;
      }
    }
  }
  const matrix<C> c {drawn_matrix<C>(20, 20, 3.0, 5)};
  const matrix<C> v {drawn_matrix<C>(20, 2, 1.0, 9)};
  close = close && relative_gap(numerical::expm_multiply(c, v, 0.4), numerical::expm(scaled_by(c, 0.4)) * v) < 1e-12;
  EXPECT(close);
  std::vector<double> diagonal(9, 0.0);
  diagonal[0] = diagonal[4] = diagonal[8] = 2.5;
  const matrix<double> b {drawn_matrix<double>(3, 2, 1.0, 3)};
  EXPECT(relative_gap(numerical::expm_multiply(matrix<double> {3, 3, diagonal}, b), scaled_by(b, std::exp(2.5))) < 1e-15);
  EXPECT(relative_gap(numerical::expm_multiply(drawn_matrix<double>(3, 3, 1.0, 1), b, 0.0), b) == 0.0);
  EXPECT(numerical::expm_multiply(matrix<double> {0, 0, std::vector<double> {}}, matrix<double> {0, 2, std::vector<double> {}}).cols() == 2);
  EXPECT(numerical::expm_multiply(drawn_matrix<double>(4, 4, 1.0, 2), matrix<double> {4, 0, std::vector<double> {}}).cols() == 0);
  EXPECT_THROWS(static_cast<void>(numerical::expm_multiply(drawn_matrix<double>(3, 4, 1.0, 2), b)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_multiply(drawn_matrix<double>(4, 4, 1.0, 2), b)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::expm_multiply(drawn_matrix<double>(3, 3, 1.0, 2), b, std::numeric_limits<double>::infinity())),
                numerical::non_finite_error);
  std::vector<double> nan(9, std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROWS(static_cast<void>(numerical::expm_multiply(matrix<double> {3, 3, nan}, b)), numerical::non_finite_error);
}

// funm's estimate follows its error where Parlett's recurrence grows it far from normality, against expm: eight
// clusters of 16 at order 128 (centres on [−2, 2], each spread over 0.02, the strict upper triangle's entries of
// deviation 0.3), whose integrals are right to 10⁻¹³ and whose blocks above them are not (SciPy's estimate said
// 8·10⁻¹⁴ of an error of 4·10⁻¹²), reported past SciPy's 10³ ε; and eigenvalues 0.27 apart at order 16 with entries of
// deviation 5, Parlett's recurrence alone, where SciPy's said 6·10⁻¹⁴ of 2·10⁻¹¹. An estimate, not a bound: it models
// the roundings in directions of their own, and leaves out the Schur form's own error grown by f's condition, which
// both share with SciPy's; measured from 0.66 (the first matrix under glibc 2.43's exp on an AMD EPYC, 1.8 under
// macOS's) to 8.6 times the error, within four times it here.
TEST(funm_estimate_bounds_its_error)
{
  using values = std::vector<C>;
  const auto exponential = [](const values& x) {
                             values y(x.size());
                             std::ranges::transform(x, y.begin(), [](const C& z) { return std::exp(z); });
                             return y;
                           };
  const auto triangle = [](std::size_t n, const std::vector<double>& diagonal, double deviation, std::uint64_t seed) {
                          const matrix<double> drawn {drawn_matrix<double>(n, n, deviation * std::numbers::sqrt3, seed)};
                          std::vector<double>  entries(n * n, 0.0);
                          for (std::size_t i {0}; i < n; ++i) {
                            entries[(i * n) + i] = diagonal[i];
                            for (std::size_t j {i + 1}; j < n; ++j) {
                              entries[(i * n) + j] = drawn(i, j);
                            }
                          }
                          return matrix<double> {n, n, entries};
                        };
  const std::size_t    n      {128};
  const matrix<double> spread {drawn_matrix<double>(n, 1, 0.01, 21)};
  std::vector<double>  clustered(n);
  for (std::size_t i {0}; i < n; ++i) { // the clusters interleaved along the diagonal: the Schur form reordered
    clustered[i] = -2.0 + ((4.0 / 7.0) * static_cast<double>((i * 5) % 8)) + spread(i, 0);
  }
  std::vector<double> apart(16);
  for (std::size_t i {0}; i < 16; ++i) {
    apart[i] = -2.0 + ((4.0 / 15.0) * static_cast<double>((i * 7) % 16));
  }
  for (const matrix<double>& a : {triangle(n, clustered, 0.3, 22), triangle(16, apart, 5.0, 23)}) {
    const numerical::funm_result r     {numerical::funm(a, exponential)};
    const double                 error {relative_gap(r.f, numerical::detail::as_complex(numerical::expm(a)))};
    EXPECT(error > 1e3 * std::numeric_limits<double>::epsilon() && r.error >= error / 4 && r.error < 1e3 * error);
  }
}

// sinh(x) / x of a complex x is glibc's sinh (complex_sinh) over it, where std::sinh was each standard library's own;
// of a real x the C library's.
TEST(sinch_of_a_complex_number_takes_glibcs_sinh)
{
  const auto same {[](const C& a, const C& b) {
                     return std::bit_cast<std::uint64_t>(a.real()) == std::bit_cast<std::uint64_t>(b.real())
                            && std::bit_cast<std::uint64_t>(a.imag()) == std::bit_cast<std::uint64_t>(b.imag());
                   }};
  for (const C z : {C {0.3, -1.7}, C {-2.5, 0.75}, C {1e-3, 2.0}, C {4.0, 3.0}}) {
    EXPECT(same(numerical::detail::sinch(z), numerical::detail::quotient_of(numerical::detail::complex_sinh(z), z)));
  }
  EXPECT(numerical::detail::sinch(0.75) == std::sinh(0.75) / 0.75);
}
