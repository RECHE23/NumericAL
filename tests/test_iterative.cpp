// numerical::conjugate_gradient and its preconditioners: solutions against the sparse LU's on Laplacians in two and three dimensions,
// the same bits on 1, 2, 4 and 8 threads, every way the iterations end, IC(0)'s shift on Kershaw's matrix, and the refusals.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::conjugate_gradient;
  using numerical::csr_matrix;
  using numerical::incomplete_cholesky_preconditioner;
  using numerical::iteration_status;
  using numerical::jacobi_preconditioner;
  using numerical::vector;

  // The matrix of the given triplets, n × n.
  template <typename T>
  csr_matrix<T> assembled(std::size_t                      n,
                          const std::vector<std::int64_t>& rows,
                          const std::vector<std::int64_t>& columns,
                          const std::vector<T>&            values)
  {
    return csr_matrix<T>::from_triplets(n, n, rows, columns, values);
  }

  // The Laplacian of side `side` in `dimensions` dimensions, Dirichlet's, with each diagonal element raised by `raise`: the
  // second differences of a finite-element or finite-difference model, of order side^dimensions.
  template <typename T>
  csr_matrix<T> laplacian(std::size_t side,
                          std::size_t dimensions,
                          T           raise = T {})
  {
    std::size_t n {1};
    for (std::size_t d {0}; d < dimensions; ++d) {
      n *= side;
    }
    std::vector<std::int64_t> rows;
    std::vector<std::int64_t> columns;
    std::vector<T>            values;
    for (std::size_t i {0}; i < n; ++i) {
      rows.push_back(static_cast<std::int64_t>(i));
      columns.push_back(static_cast<std::int64_t>(i));
      values.push_back((static_cast<T>(2 * dimensions)) + raise);
      std::size_t stride {1};
      for (std::size_t d {0}; d < dimensions; ++d) {
        const std::size_t coordinate {(i / stride) % side};
        if (coordinate + 1 < side) {
          for (const auto& [from, to] : {std::pair {i, i + stride}, std::pair {i + stride, i}}) {
            rows.push_back(static_cast<std::int64_t>(from));
            columns.push_back(static_cast<std::int64_t>(to));
            values.push_back(T {-1});
          }
        }
        stride *= side;
      }
    }
    return assembled<T>(n, rows, columns, values);
  }

  // A right-hand side of every scale of sign.
  template <typename T>
  vector<T> right_side(std::size_t n)
  {
    std::vector<T> b(n);
    for (std::size_t i {0}; i < n; ++i) {
      b[i] = static_cast<T>(std::sin(static_cast<double>(i) * 0.37) + 0.25);
    }
    return vector<T>(b);
  }

  // |b − A x| computed here, in long double, the oracle of the solution's residual.
  template <typename T>
  long double true_residual(const csr_matrix<T>& a,
                            const vector<T>&     b,
                            const vector<T>&     x)
  {
    long double sum {0};
    for (std::size_t i {0}; i < a.rows(); ++i) {
      long double row {static_cast<long double>(b[i])};
      for (auto k {static_cast<std::size_t>(a.offsets()[i])}; k < static_cast<std::size_t>(a.offsets()[i + 1]); ++k) {
        row -= static_cast<long double>(a.values()[k]) * static_cast<long double>(x[static_cast<std::size_t>(a.columns()[k])]);
      }
      sum += row * row;
    }
    return std::sqrt(sum);
  }

  // Whether the residual reported is |b − A x| to within its own rounding, √n · ε · (|b| + Σ_ij |a_ij| |x_j|), next to the
  // long double oracle.
  template <typename T>
  bool residual_holds(const csr_matrix<T>& a,
                      const vector<T>&     b,
                      const vector<T>&     x,
                      double               reported)
  {
    long double scale {0};
    for (std::size_t i {0}; i < a.rows(); ++i) {
      scale += std::abs(static_cast<long double>(b[i]));
      for (auto k {static_cast<std::size_t>(a.offsets()[i])}; k < static_cast<std::size_t>(a.offsets()[i + 1]); ++k) {
        scale += std::abs(static_cast<long double>(a.values()[k]) * static_cast<long double>(x[static_cast<std::size_t>(a.columns()[k])]));
      }
    }
    const long double bound {std::sqrt(static_cast<long double>(a.rows())) * static_cast<long double>(std::numeric_limits<T>::epsilon()) * scale};
    return std::abs(static_cast<long double>(reported) - true_residual(a, b, x)) <= bound;
  }

  // The largest |x_i − y_i| over the largest |y_i|.
  template <typename T>
  double relative_gap(const vector<T>& x,
                      const vector<T>& y)
  {
    double gap  {0};
    double size {0};
    for (std::size_t i {0}; i < x.size(); ++i) {
      gap  = std::max(gap, std::abs(static_cast<double>(x[i]) - static_cast<double>(y[i])));
      size = std::max(size, std::abs(static_cast<double>(y[i])));
    }
    return gap / size;
  }

  // |v|.
  template <typename T>
  double length(const vector<T>& v)
  {
    double sum {0};
    for (const T& x : v) {
      sum += static_cast<double>(x) * static_cast<double>(x);
    }
    return std::sqrt(sum);
  }

  // A preconditioner that answers −r: not positive definite.
  struct negating
  {
    void apply(std::span<const double> r,
               std::span<double>       z) const
    {
      for (std::size_t i {0}; i < r.size(); ++i) {
        z[i] = -r[i];
      }
    }
  };

  static_assert(numerical::preconditioner<negating, double>);
  static_assert(numerical::preconditioner<jacobi_preconditioner<double>, double>);
  static_assert(!numerical::preconditioner<jacobi_preconditioner<double>, float>);
} // namespace

TEST(iterative_small_example)
{
  // scipy.sparse.linalg.cg's documented example, and the Python cg's answer.
  const auto a {assembled<double>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {4.0, 1.0, 1.0, 3.0})};
  const auto s {conjugate_gradient(a, vector<double> {1.0, 2.0}, {.rtol = 1e-10})};
  EXPECT(s.status == iteration_status::converged);
  EXPECT(s.iterations == 2);
  EXPECT(std::abs(s.x[0] - (1.0 / 11.0)) < 1e-12 && std::abs(s.x[1] - (7.0 / 11.0)) < 1e-12);
  EXPECT(s.residual < 1e-10 * std::sqrt(5.0));
}

TEST(iterative_laplacians_against_lu)
{
  // Two and three dimensions, each preconditioner: the sparse LU's solution to the tolerance, and the residual reported the true one.
  for (const std::size_t dimensions : {std::size_t {2}, std::size_t {3}}) {
    const csr_matrix<double>                                 a       {laplacian<double>(dimensions == 2 ? 40 : 12, dimensions)};
    const vector<double>                                     b       {right_side<double>(a.rows())};
    const vector<double>                                     exact   {numerical::sparse_lu_decomposition<double> {a}.solve(b)};
    const jacobi_preconditioner<double>                      jacobi  {a};
    const incomplete_cholesky_preconditioner<double>         ic      {a};
    const numerical::iteration_rules                         rules   {.rtol = 1e-12};
    const std::vector<numerical::iterative_solution<double>> answers {conjugate_gradient(a, b, rules), conjugate_gradient(a, b, jacobi, rules),
                                                                      conjugate_gradient(a, b, ic, rules)};
    for (const auto& s : answers) {
      EXPECT(s.status == iteration_status::converged);
      EXPECT(relative_gap(s.x, exact) < 1e-9);
      EXPECT(residual_holds(a, b, s.x, s.residual));
      EXPECT(s.residual < 1e-12 * length(b));
    }
    EXPECT(ic.shift() == 0.0);
    EXPECT(answers[2].iterations < answers[0].iterations / 2); // IC(0) earns its keep
  }
}

TEST(iterative_float)
{
  const csr_matrix<float>                         a  {laplacian<float>(20, 2)};
  const vector<float>                             b  {right_side<float>(a.rows())};
  const incomplete_cholesky_preconditioner<float> ic {a};
  const auto                                      s  {conjugate_gradient(a, b, ic, {.rtol = 1e-5})};
  EXPECT(s.status == iteration_status::converged);
  EXPECT(s.residual < 1e-5 * length(b));
}

TEST(iterative_same_bits_on_any_threads)
{
  // Order 32 768: two blocks of the inner products and of the updates.
  const csr_matrix<double>                         a       {laplacian<double>(32, 3)};
  const vector<double>                             b       {right_side<double>(a.rows())};
  const incomplete_cholesky_preconditioner<double> ic      {a};
  const jacobi_preconditioner<double>              jacobi  {a};
  const std::size_t                                threads {numerical::max_threads()};
  std::vector<std::vector<double>>                 answers;
  for (const std::size_t count : {std::size_t {1}, std::size_t {2}, std::size_t {4}, std::size_t {8}}) {
    numerical::set_max_threads(count);
    for (const auto& s : {conjugate_gradient(a, b, {.rtol = 1e-10}), conjugate_gradient(a, b, jacobi, {.rtol = 1e-10}),
                          conjugate_gradient(a, b, ic, {.rtol = 1e-10})}) {
      answers.emplace_back(s.x.begin(), s.x.end());
      answers.back().push_back(s.residual);
      answers.back().push_back(static_cast<double>(s.iterations));
    }
  }
  numerical::set_max_threads(threads);
  for (std::size_t k {3}; k < answers.size(); ++k) {
    EXPECT(answers[k] == answers[k % 3]); // bit for bit
  }
}

TEST(iterative_endings)
{
  const csr_matrix<double> a {laplacian<double>(10, 2)};
  const vector<double>     b {right_side<double>(a.rows())};
  // A limit, reached.
  const auto limited         {conjugate_gradient(a, b, {.rtol = 1e-12, .iterations = 3})};
  EXPECT(limited.status == iteration_status::limit_reached && limited.iterations == 3);
  // The default limit is ten times the order; a converging solve uses far fewer.
  EXPECT(conjugate_gradient(a, b).iterations < 10 * a.rows());
  // The solution as the first iterate: no iteration.
  const auto solved {conjugate_gradient(a, b, {.rtol  = 1e-13})};
  const auto again  {conjugate_gradient(a, b, {.rtol  = 1e-8}, &solved.x)};
  EXPECT(again.status == iteration_status::converged && again.iterations == 0);
  // b = 0: x = 0 at once, whatever the first iterate.
  const vector<double> zero(std::vector<double>(a.rows(), 0.0));
  const auto           none {conjugate_gradient(a, zero, {}, &b)};
  EXPECT(none.status == iteration_status::converged && none.iterations == 0 && none.residual == 0.0 && none.x[0] == 0.0);
  const auto at_once        {conjugate_gradient(a, zero)};
  EXPECT(at_once.status == iteration_status::converged && at_once.iterations == 0 && at_once.residual == 0.0);
  // rtol and atol 0: on until the residual is exactly 0 or the limit.
  const auto exhaustive {conjugate_gradient(a, b, {.rtol = 0.0, .iterations = 500})};
  EXPECT(exhaustive.status == iteration_status::limit_reached || exhaustive.residual == 0.0);
  // atol alone.
  const auto absolute {conjugate_gradient(a, b, {.rtol = 0.0, .atol = 1e-6})};
  EXPECT(absolute.status == iteration_status::converged && absolute.residual < 1e-6);
}

TEST(iterative_true_residual_decides)
{
  // The Hilbert matrix of order 12 (condition 10^16): the recurrence's residual falls past any tolerance while x stalls. A tolerance
  // the true residual cannot reach is refused at the limit, never reported as met.
  const std::size_t         n {12};
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> columns;
  std::vector<double>       values;
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      rows.push_back(static_cast<std::int64_t>(i));
      columns.push_back(static_cast<std::int64_t>(j));
      values.push_back(1.0 / static_cast<double>(i + j + 1));
    }
  }
  const auto a {assembled<double>(n, rows, columns, values)};
  const auto b {right_side<double>(n)};
  const auto s {conjugate_gradient(a, b, {.rtol = 1e-17, .iterations = 400})};
  EXPECT(s.status != iteration_status::converged || s.residual < 1e-17 * length(b));
  EXPECT(residual_holds(a, b, s.x, s.residual));
}

TEST(iterative_refusals)
{
  const csr_matrix<double> spd        {laplacian<double>(6, 2)};
  const vector<double>     b          {right_side<double>(spd.rows())};
  // Symmetric, indefinite: a negative curvature.
  const csr_matrix<double> indefinite {laplacian<double>(6, 2, -3.5)};
  EXPECT(conjugate_gradient(indefinite, b).status == iteration_status::not_positive_definite);
  // Not symmetric: refused before iterating, x the first iterate.
  const auto skew       {assembled<double>(2, {0, 0, 1}, {0, 1, 1}, {2.0, 1.0, 2.0})};
  const auto refused    {conjugate_gradient(skew, vector<double> {1.0, 1.0})};
  EXPECT(refused.status == iteration_status::not_symmetric && refused.iterations == 0 && refused.x[0] == 0.0);
  const auto unequal    {assembled<double>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {2.0, 1.0, 1.5, 2.0})};
  EXPECT(conjugate_gradient(unequal, vector<double> {1.0, 1.0}).status == iteration_status::not_symmetric);
  const auto lower_only {assembled<double>(2, {0, 1, 1}, {0, 0, 1}, {2.0, 1.0, 2.0})};
  EXPECT(conjugate_gradient(lower_only, vector<double> {1.0, 1.0}).status == iteration_status::not_symmetric);
  // A NaN on the diagonal: a NaN curvature. An infinite one: an infinite curvature.
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    const auto poisoned {assembled<double>(2, {0, 1}, {0, 1}, {bad, 1.0})};
    EXPECT(conjugate_gradient(poisoned, vector<double> {1.0, 1.0}).status == iteration_status::broken_down);
  }
  // A preconditioner that is not positive definite, and one that gives an infinite r·Mr.
  EXPECT(conjugate_gradient(spd, b, negating {}).status == iteration_status::broken_down);
  const auto huge {assembled<double>(2, {0, 1}, {0, 1}, {1e-300, 1e-300})};
  EXPECT(conjugate_gradient(huge, vector<double> {1e5, 1e5}, jacobi_preconditioner<double> {huge}).status == iteration_status::broken_down);
  // Sizes and rules.
  const auto wide {csr_matrix<double>::from_triplets(2, 3, {0}, {0}, {1.0})};
  EXPECT_THROWS(static_cast<void>(conjugate_gradient(wide, vector<double> {1.0, 1.0})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(conjugate_gradient(spd, vector<double> {1.0})), numerical::dimension_error);
  const vector<double> short_first {1.0};
  EXPECT_THROWS(static_cast<void>(conjugate_gradient(spd, b, {}, &short_first)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(conjugate_gradient(spd, b, {.rtol = -1.0})), numerical::argument_error);
  EXPECT_THROWS(static_cast<void>(conjugate_gradient(spd, b, {.atol = std::numeric_limits<double>::quiet_NaN()})), numerical::argument_error);
  // The preconditioners refuse a matrix that cannot be positive definite.
  EXPECT_THROWS(jacobi_preconditioner<double> {wide}, numerical::dimension_error);
  EXPECT_THROWS(incomplete_cholesky_preconditioner<double> {wide}, numerical::dimension_error);
  const auto hollow   {assembled<double>(2, {0, 1, 1}, {1, 0, 1}, {1.0, 1.0, 1.0})};
  EXPECT_THROWS(jacobi_preconditioner<double> {hollow}, numerical::argument_error);
  const auto negative {assembled<double>(2, {0, 1}, {0, 1}, {-1.0, 1.0})};
  EXPECT_THROWS(incomplete_cholesky_preconditioner<double> {negative}, numerical::argument_error);
  const auto infinite {assembled<double>(2, {0, 1}, {0, 1}, {std::numeric_limits<double>::infinity(), 1.0})};
  EXPECT_THROWS(jacobi_preconditioner<double> {infinite}, numerical::argument_error);
  // An infinite element off the diagonal: no shift helps.
  const auto inf_off {assembled<double>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {1.0, std::numeric_limits<double>::infinity(),
                                                                        std::numeric_limits<double>::infinity(), 1.0})};
  EXPECT_THROWS(incomplete_cholesky_preconditioner<double> {inf_off}, numerical::argument_error);
}

TEST(iterative_incomplete_cholesky_shift)
{
  // Kershaw's matrix: symmetric positive definite, its IC(0) meets a negative pivot; the shifted one serves, and CG converges.
  const auto a                                        {assembled<double>(4, {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3}, {0, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3},
                                                                         {3.0, -2.0, 2.0, -2.0, 3.0, -2.0, -2.0, 3.0, -2.0, 2.0, -2.0, 3.0})};
  const incomplete_cholesky_preconditioner<double> ic {a};
  EXPECT(ic.shift() > 0.0);
  const vector<double> b                              {1.0, 2.0, 3.0, 4.0};
  const auto           s                              {conjugate_gradient(a, b, ic, {.rtol = 1e-12})};
  EXPECT(s.status == iteration_status::converged);
  EXPECT(relative_gap(s.x, numerical::sparse_lu_decomposition<double> {a}.solve(b)) < 1e-10);
}

TEST(iterative_incomplete_cholesky_of_a_full_pattern)
{
  // On a full pattern no fill is lost: IC(0) is Cholesky's factorisation, and one iteration solves the system, in each type.
  const std::size_t         n {6};
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> columns;
  std::vector<double>       values;
  for (std::size_t i {0}; i < n; ++i) {
    for (std::size_t j {0}; j < n; ++j) {
      rows.push_back(static_cast<std::int64_t>(i));
      columns.push_back(static_cast<std::int64_t>(j));
      values.push_back((1.0 / static_cast<double>(i + j + 1)) + (i == j ? 1.0 : 0.0));
    }
  }
  const auto                                       a  {assembled<double>(n, rows, columns, values)};
  const incomplete_cholesky_preconditioner<double> ic {a};
  const auto                                       s  {conjugate_gradient(a, right_side<double>(n), ic, {.rtol = 1e-13})};
  EXPECT(ic.shift() == 0.0 && s.status == iteration_status::converged && s.iterations == 1);
  std::vector<float> narrow;
  narrow.reserve(values.size());
  for (const double v : values) {
    narrow.push_back(static_cast<float>(v));
  }
  const auto                                      f   {assembled<float>(n, rows, columns, narrow)};
  const incomplete_cholesky_preconditioner<float> fic {f};
  const auto                                      fs  {conjugate_gradient(f, right_side<float>(n), fic, {.rtol = 1e-5})};
  EXPECT(fs.status == iteration_status::converged && fs.iterations <= 2);
}

namespace {
  // The checks and endings in one type: each of its instantiations meets every branch.
  template <typename T>
  void refusals_in()
  {
    constexpr T         nan                      {std::numeric_limits<T>::quiet_NaN()};
    constexpr T         inf                      {std::numeric_limits<T>::infinity()};
    const vector<T>     ones                     {T {1}, T {1}};
    const vector<T>     zero(std::vector<T>(2, T {}));
    const csr_matrix<T> unit                     {assembled<T>(2, {0, 1}, {0, 1}, {T {1}, T {1}})};
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 0, 1}, {0, 1, 1}, {T {2}, T {1}, T {2}}), ones).status == iteration_status::not_symmetric);
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 1, 1}, {0, 0, 1}, {T {2}, T {1}, T {2}}), ones).status == iteration_status::not_symmetric);
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {2}, T {1}, T {3}, T {2}}), ones).status ==
           iteration_status::not_symmetric);
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 1}, {0, 1}, {T {-1}, T {1}}), ones).status == iteration_status::not_positive_definite);
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 1}, {0, 1}, {nan, T {1}}), ones).status == iteration_status::broken_down);
    // A finite residual whose image overflows: an infinite curvature, and ∞ − ∞, a NaN one.
    const T         big   {std::numeric_limits<T>::max() / T {2}};
    const vector<T> fours {T {4}, T {4}};
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 1}, {0, 1}, {big, T {1}}), fours).status == iteration_status::broken_down);
    EXPECT(conjugate_gradient(assembled<T>(2, {0, 1}, {0, 1}, {big, -big}), fours).status == iteration_status::broken_down);
    // |b|² overflows: refused at once; |r|² overflows from a first iterate far from b.
    EXPECT(conjugate_gradient(unit, vector<T> {big, big}).status == iteration_status::broken_down);
    const vector<T> far_first  {big, big};
    const auto      overflowed {conjugate_gradient(unit, ones, {}, &far_first)};
    EXPECT(overflowed.status == iteration_status::broken_down && overflowed.iterations == 0);
    EXPECT(conjugate_gradient(unit, zero, {}, &ones).status == iteration_status::converged);
    EXPECT(conjugate_gradient(unit, ones, {}, &ones).iterations == 0);
    const csr_matrix<T> a {laplacian<T>(8, 2)};
    const vector<T>     b {right_side<T>(a.rows())};
    EXPECT(conjugate_gradient(a, b, {.rtol                               = 0.0, .iterations = 2}, &b).status == iteration_status::limit_reached);
    EXPECT(conjugate_gradient(a, b, jacobi_preconditioner<T> {a}, {.rtol = 1e-4}).status == iteration_status::converged);
    const auto wide {csr_matrix<T>::from_triplets(2, 3, {0}, {0}, {T {1}})};
    EXPECT_THROWS(static_cast<void>(conjugate_gradient(wide, ones)), numerical::dimension_error);
    EXPECT_THROWS(static_cast<void>(conjugate_gradient(unit, vector<T> {T {1}})), numerical::dimension_error);
    EXPECT_THROWS(static_cast<void>(conjugate_gradient(unit, ones, {.rtol = -1.0})), numerical::argument_error);
    EXPECT_THROWS(jacobi_preconditioner<T> {wide}, numerical::dimension_error);
    EXPECT_THROWS(incomplete_cholesky_preconditioner<T> {wide}, numerical::dimension_error);
    EXPECT_THROWS(jacobi_preconditioner<T> {assembled<T>(2, {0, 1, 1}, {1, 0, 1}, {T {1}, T {1}, T {1}})}, numerical::argument_error);
    EXPECT_THROWS(jacobi_preconditioner<T> {assembled<T>(2, {0, 1}, {0, 1}, {inf, T {1}})}, numerical::argument_error);
    EXPECT_THROWS(incomplete_cholesky_preconditioner<T> {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {1}, inf, inf, T {1}})},
                  numerical::argument_error);
  }
} // namespace

TEST(iterative_refusals_in_each_type)
{
  refusals_in<double>();
  refusals_in<float>();
}

namespace {
  // A b whose squares underflow is solved as b scaled to 1, with the same bits; an infinite |b| ends at once.
  template <typename T>
  void scaling_in()
  {
    const csr_matrix<T> a       {laplacian<T>(8, 2)};
    const vector<T>     b       {right_side<T>(a.rows())};
    const int           down    {(std::numeric_limits<T>::max_exponent / 2) + 10};
    std::vector<T>      small_b(b.begin(), b.end());
    for (T& e : small_b) {
      e = std::ldexp(e, -down);
    }
    const vector<T> tiny      {small_b};
    const auto      reference {conjugate_gradient(a, b, {.rtol    = 1e-4})};
    const auto      scaled    {conjugate_gradient(a, tiny, {.rtol = 1e-4})};
    EXPECT(scaled.status == iteration_status::converged && scaled.iterations == reference.iterations && scaled.iterations > 0);
    bool same                 {scaled.residual == std::ldexp(reference.residual, -down)};
    for (std::size_t i {0}; i < a.rows(); ++i) {
      same = same && scaled.x[i] == std::ldexp(reference.x[i], -down);
    }
    EXPECT(same);
    // The first iterate scaled as b is, and an absolute tolerance against the residual as it is.
    const auto from_tiny {conjugate_gradient(a, tiny, {.rtol = 0.0, .iterations = 3}, &tiny)};
    const auto from_b    {conjugate_gradient(a, b, {.rtol    = 0.0, .iterations = 3}, &b)};
    EXPECT(from_tiny.status == iteration_status::limit_reached && from_tiny.x[5] == std::ldexp(from_b.x[5], -down));
    const auto loose     {conjugate_gradient(a, tiny, {.rtol = 0.0, .atol = 1.0})};
    EXPECT(loose.status == iteration_status::converged && loose.iterations == 0 && loose.x[0] == T {});
    const auto close     {conjugate_gradient(a, tiny, {.rtol = 0.0, .atol = std::ldexp(reference.residual * 1.5, -down)})};
    EXPECT(close.status == iteration_status::converged && close.residual < std::ldexp(reference.residual * 1.5, -down));
    // Not finite: no tolerance holds.
    const csr_matrix<T> unit {assembled<T>(2, {0, 1}, {0, 1}, {T {1}, T {1}})};
    for (const T bad : {std::numeric_limits<T>::infinity(), std::numeric_limits<T>::quiet_NaN()}) {
      const auto ended {conjugate_gradient(unit, vector<T> {bad, T {1}})};
      EXPECT(ended.status == iteration_status::broken_down && ended.iterations == 0);
    }
  }

  // A preconditioner of another order refuses the vectors.
  template <typename T>
  void preconditioner_sizes_in()
  {
    const csr_matrix<T>                         two         {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {2}, T {1}, T {1}, T {2}})};
    const jacobi_preconditioner<T>              j           {two};
    const incomplete_cholesky_preconditioner<T> ic          {two};
    std::vector<T>                              two_r (2, T {1});
    std::vector<T>                              three (3, T {1});
    const std::span<const T>                    r2          {two_r};
    const std::span<const T>                    r3          {three};
    std::vector<T>                              out2  (2);
    std::vector<T>                              out3  (3);
    EXPECT_THROWS(j.apply(r3, std::span<T> {out3}), numerical::dimension_error);
    EXPECT_THROWS(j.apply(r2, std::span<T> {out3}), numerical::dimension_error);
    EXPECT_THROWS(ic.apply(r3, std::span<T> {out3}), numerical::dimension_error);
    EXPECT_THROWS(ic.apply(r2, std::span<T> {out3}), numerical::dimension_error);
    j.apply(r2, std::span<T> {out2});
    EXPECT(out2[0] == T {1} / T {2});
    const csr_matrix<T> a {laplacian<T>(4, 2)};
    EXPECT_THROWS(static_cast<void>(conjugate_gradient(a, right_side<T>(a.rows()), j)), numerical::dimension_error);
    EXPECT_THROWS(static_cast<void>(conjugate_gradient(a, right_side<T>(a.rows()), ic)), numerical::dimension_error);
  }

  // Symmetric to rounding: a_ij and a_ji assembled in two orders differ by a few units of the diagonal's scale.
  template <typename T>
  void rounding_symmetry_in()
  {
    constexpr T     eps  {std::numeric_limits<T>::epsilon()};
    const vector<T> ones {T {1}, T {1}};
    const auto      near {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {2}, T {1} + eps, T {1}, T {2}})};
    EXPECT(conjugate_gradient(near, ones).status == iteration_status::converged);
    // A cancelled sum on one side, a few roundings of the diagonal on the other; a missing element is a zero.
    const auto cancelled {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {1}, T {}, 4 * eps, T {1}})};
    EXPECT(conjugate_gradient(cancelled, ones).status == iteration_status::converged);
    const auto missing   {assembled<T>(2, {0, 1, 1}, {0, 0, 1}, {T {1}, 4 * eps, T {1}})};
    EXPECT(conjugate_gradient(missing, ones).status == iteration_status::converged);
    // Beyond 64 units of rounding: refused.
    const auto far           {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {2}, T {1} + (256 * eps), T {1}, T {2}})};
    EXPECT(conjugate_gradient(far, ones).status == iteration_status::not_symmetric);
    const auto far_cancelled {assembled<T>(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {T {1}, T {}, 128 * eps, T {1}})};
    EXPECT(conjugate_gradient(far_cancelled, ones).status == iteration_status::not_symmetric);
    // No diagonal: the elements alone set the scale.
    const auto hollow {assembled<T>(2, {0, 1, 1}, {1, 0, 1}, {T {1}, T {1} + eps, T {1}})};
    EXPECT(conjugate_gradient(hollow, ones).status != iteration_status::not_symmetric);
  }
} // namespace

TEST(iterative_small_right_side_and_infinite_one)
{
  scaling_in<double>();
  scaling_in<float>();
}

TEST(iterative_preconditioner_of_another_order)
{
  preconditioner_sizes_in<double>();
  preconditioner_sizes_in<float>();
}

TEST(iterative_symmetry_to_rounding)
{
  rounding_symmetry_in<double>();
  rounding_symmetry_in<float>();
}
