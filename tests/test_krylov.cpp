// numerical::detail::krylov_basis: its products against sums written out, in each scalar type, across its blocks and on several threads.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::buffer;
  using numerical::detail::krylov_basis;

  template <typename T>
  T entry(std::uint32_t& state)
  {
    const auto next {[&] {
                       state = (state * 1103515245U) + 12345U;
                       return (static_cast<double>((state >> 16U) % 2001U) / 1000.0) - 1.0;
                     }};
    const double part {next()};
    if constexpr (numerical::detail::split_complex<T>) {
      using R = T::value_type;
      return {static_cast<R>(part), static_cast<R>(next())};
    }
    else {
      return static_cast<T>(part);
    }
  }

  template <typename T>
  T conjugated(const T& x)
  {
    if constexpr (numerical::detail::split_complex<T>) {
      return std::conj(x);
    }
    else {
      return x;
    }
  }

  template <typename T>
  buffer<T> drawn(std::size_t   n,
                  std::uint32_t seed)
  {
    buffer<T> out(n);
    std::generate(out.begin(), out.end(), [&] { return entry<T>(seed); });
    return out;
  }

  template <typename T>
  T inner(std::span<const T> x,
          std::span<const T> y)
  {
    T sum {};
    for (std::size_t i {0}; i < x.size(); ++i) {
      sum += conjugated(x[i]) * y[i];
    }
    return sum;
  }

  template <typename T>
  double apart(std::span<const T> x,
               std::span<const T> y)
  {
    double most {0.0};
    for (std::size_t i {0}; i < x.size(); ++i) {
      most = std::max(most, static_cast<double>(std::abs(x[i] - y[i])));
    }
    return x.size() == y.size() ? most : 1.0;
  }

  //! \brief Orthonormal vectors by \ref krylov_basis::clear, and every other product on them.
  template <typename T>
  bool holds(std::size_t n,
             std::size_t count,
             double      tolerance)
  {
    krylov_basis<T> basis {count + 1, n};
    bool            ok    {basis.size() == 0 && basis.length() == n};
    for (std::size_t k {0}; k <= count; ++k) {
      const buffer<T> given {drawn<T>(n, static_cast<std::uint32_t>((17 * k) + 1))};
      buffer<T>       x     {given};
      buffer<T>       along(k);
      const auto      found {basis.clear(x, along)};
      ok = ok && std::abs(found.before - std::sqrt(static_cast<double>(std::abs(inner<T>(given, given))))) < tolerance * static_cast<double>(n);
      ok = ok && std::abs(found.after - std::sqrt(static_cast<double>(std::abs(inner<T>(x, x))))) < tolerance * static_cast<double>(n);
      buffer<T> whole {x}; // with its components again, the vector given
      for (std::size_t j {0}; j < k; ++j) {
        ok = ok && std::abs(inner<T>(basis[j], x)) < tolerance * found.before && std::abs(along[j] - inner<T>(basis[j], given)) < tolerance * found.before;
        for (std::size_t i {0}; i < n; ++i) {
          whole[i] += along[j] * basis[j][i];
        }
      }
      ok = ok && apart<T>(whole, given) < tolerance;
      basis.add(x, 1.0 / found.after);
    }
    const buffer<T> x     {drawn<T>(n, 99)};
    const buffer<T> parts {basis.components(x)};
    buffer<T>       left  {x};
    basis.subtract(parts, left);
    buffer<T> want        {x};
    for (std::size_t j {0}; j <= count; ++j) {
      ok = ok && std::abs(parts[j] - inner<T>(basis[j], x)) < tolerance * static_cast<double>(n);
      for (std::size_t i {0}; i < n; ++i) {
        want[i] -= parts[j] * basis[j][i];
      }
    }
    ok = ok && apart<T>(left, want) < tolerance;
    // Two combinations of the vectors but the last, beside them and in their place, the last after them.
    const buffer<T> by       {drawn<T>(2 * count, 5)};
    buffer<T>       combined(2 * n);
    basis.combine(by.data(), 2, count, combined.data());
    buffer<T> sums(2 * n, T {});
    for (std::size_t r {0}; r < 2; ++r) {
      for (std::size_t j {0}; j < count; ++j) {
        for (std::size_t i {0}; i < n; ++i) {
          sums[(r * n) + i] += by[(r * count) + j] * basis[j][i];
        }
      }
    }
    ok = ok && apart<T>(combined, sums) < tolerance;
    const buffer<T> last(basis[count].begin(), basis[count].end());
    basis.turn(by.data(), 2, count);
    const auto rows {std::span<const T>(sums)};
    ok = ok && basis.size() == 3 && apart<T>(basis[0], rows.first(n)) < tolerance && apart<T>(basis[1], rows.last(n)) < tolerance
         && apart<T>(basis[2], last) == 0.0;
    // As many as are combined: the one after them stays where it is; and all of them, with none after.
    const buffer<T> swap {T {}, T(1), T(1), T {}};
    basis.turn(swap.data(), 2, 2);
    ok = ok && basis.size() == 3 && apart<T>(basis[1], rows.first(n)) < tolerance && apart<T>(basis[2], last) == 0.0;
    const buffer<T> only {T {}, T {}, T(1)};
    basis.turn(only.data(), 1, 3);
    return ok && basis.size() == 1 && apart<T>(basis[0], last) < tolerance;
  }

  template <typename T>
  bool holds_all(double tolerance)
  {
    return holds<T>(7, 3, tolerance) && holds<T>(512, 5, tolerance) && holds<T>(1300, 21, tolerance);
  }

  template <typename T>
  bool refuses()
  {
    krylov_basis<T> basis {1, 3};
    buffer<T>       x     {T(3), T(0), T(4)};
    buffer<T>       short_one(2, T(1));
    buffer<T>       none;
    EXPECT_THROWS(basis.add(short_one, 1.0), numerical::dimension_error);
    basis.add(x, 0.2);
    EXPECT_THROWS(basis.add(x, 1.0), numerical::dimension_error);
    EXPECT_THROWS((void)basis.components(short_one), numerical::dimension_error);
    EXPECT_THROWS(basis.subtract(none, x), numerical::dimension_error);
    EXPECT_THROWS((void)basis.clear(x, none), numerical::dimension_error);
    EXPECT_THROWS(basis.combine(x.data(), 1, 2, x.data()), numerical::dimension_error);
    EXPECT_THROWS(basis.turn(x.data(), 2, 1), numerical::dimension_error);
    EXPECT_THROWS(basis.turn(x.data(), 1, 2), numerical::dimension_error);
    return basis.size() == 1;
  }

  //! \brief The same bits on one thread and on four.
  bool same_on_any_threads()
  {
    std::vector<buffer<double>> answers;
    for (const std::size_t threads : {std::size_t {1}, std::size_t {4}}) {
      numerical::set_max_threads(threads);
      krylov_basis<double> basis {12, 60000};
      buffer<double>       x;
      for (std::uint32_t k {0}; k < 12; ++k) {
        x = drawn<double>(60000, k + 1);
        buffer<double> along(basis.size());
        basis.add(x, 1.0 / basis.clear(x, along).after);
      }
      answers.push_back(x);
    }
    numerical::set_max_threads(0);
    return answers[0] == answers[1];
  }
} // namespace

TEST(krylov_basis_multiplies_its_vectors)
{
  EXPECT(holds_all<double>(1e-12));
  EXPECT(holds_all<float>(2e-4));
  EXPECT(holds_all<std::complex<double>>(1e-12));
  EXPECT(holds_all<std::complex<float>>(2e-4));
}

TEST(krylov_basis_refuses_what_does_not_fit)
{
  EXPECT(refuses<double>());
  EXPECT(refuses<float>());
  EXPECT(refuses<std::complex<double>>());
  EXPECT(refuses<std::complex<float>>());
}

TEST(krylov_basis_answers_the_same_bits_on_any_threads)
{
  EXPECT(same_on_any_threads());
}
