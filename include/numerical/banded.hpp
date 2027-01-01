/*!
 * \file banded.hpp
 * \brief Structured systems: banded matrices, in LAPACK's diagonal-ordered storage, the general band by its LU
 *        factorisation with partial pivoting (`gbsv`, `gtsv` for three diagonals), the Hermitian positive-definite
 *        band by its Cholesky factor (`pbsv`, `ptsv`'s `L D Lᴴ` for three); Toeplitz matrices by Levinson's recursion; circulant matrices by the Fourier transform. And the
 *        structured matrices themselves, as `scipy.linalg` forms them: Toeplitz, circulant, Hankel, block diagonal.
 */
#ifndef NUMERICAL_BANDED_HPP
#define NUMERICAL_BANDED_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "factorizations.hpp"
#include "fft.hpp"

namespace numerical {

  namespace detail {

    //! \brief A band's entries in LAPACK's column-major band storage: `AB(i, j)` (from 1) at `(i − 1) + (j − 1) ldab`.
    template <typename T>
    struct band_storage
    {
      buffer<T>   entries; //!< The columns, \ref ldab apart.
      std::size_t ldab;    //!< The rows of the storage.

      //! \brief `AB(i, j)`, from 1.
      [[nodiscard]] T& operator()(std::size_t i,
                                  std::size_t j)
      {
        return entries[(i - 1) + ((j - 1) * ldab)];
      }
    };

    /*!
     * \brief The LU factorisation with partial pivoting of the `n × n` band of \p kl subdiagonals and \p ku
     *        superdiagonals in \p ab (`2 kl + ku + 1` rows, the band from row `kl + 1`, the rows above for the fill
     *        the interchanges bring), in place, as LAPACK's `gbtf2`: each column's pivot the entry of largest
     *        \ref pivot_magnitude (`|Re| + |Im|` for complex numbers, as `izamax`; the first of them) within the band
     *        below the diagonal, its row swapped to the reach of the rows it touches, the multipliers below (over the
     *        pivot as the dense LU takes them, \ref over_pivot) and the rank-1 update right of it, column by column as
     *        the dense LU's row updates (\ref subtract_product, fused where those are). \p pivots (from 1) the rows
     *        swapped.
     * \throws singular_matrix_error If a pivot is zero (`gbtf2`'s `info`; LAPACK goes on, SciPy then raises).
     */
    template <typename T>
    void band_lu(band_storage<T>&          ab,
                 std::size_t               n,
                 std::size_t               kl,
                 std::size_t               ku,
                 std::vector<std::size_t>& pivots)
    {
      const std::size_t kv {ku + kl};
      pivots.assign(n, 0);
      std::size_t ju       {1};
      for (std::size_t j {1}; j <= n; ++j) {
        if (j + kv <= n) {
          for (std::size_t i {1}; i <= kl; ++i) {
            ab(i, j + kv) = T {};
          }
        }
        const std::size_t km      {std::min(kl, n - j)};
        std::size_t       jp      {1};
        double            largest {pivot_magnitude(ab(kv + 1, j))};
        for (std::size_t r {2}; r <= km + 1; ++r) {
          if (pivot_magnitude(ab(kv + r, j)) > largest) {
            largest = pivot_magnitude(ab(kv + r, j));
            jp      = r;
          }
        }
        pivots[j - 1] = jp + j - 1;
        if (ab(kv + jp, j) == T {}) {
          throw singular_matrix_error("singular matrix");
        }
        ju = std::max(ju, std::min(j + ku + jp - 1, n));
        if (jp != 1) { // rows j and j + jp − 1 over columns j … ju, along the storage's rows
          for (std::size_t c {0}; c <= ju - j; ++c) {
            std::swap(ab(kv + jp - c, j + c), ab(kv + 1 - c, j + c));
          }
        }
        T* const   multipliers {ab.entries.data() + kv + 1 + ((j - 1) * ab.ldab)}; // AB(kv + 2, j) on, km of them
        const auto divisor     {pivot_divisor(ab(kv + 1, j))};
        for (std::size_t r {0}; r < km; ++r) {
          multipliers[r] = over_pivot(multipliers[r], divisor);
        }
        // The rows below take the multiples of row j, column by column: column j + c from AB(kv + 2 − c, j + c), its
        // factor AB(kv + 1 − c, j + c) just above, both ldab − 1 apart from one column to the next
        const std::size_t stride       {ab.ldab - 1};
        T* const          first_column {multipliers + stride}; // AB(kv + 1, j + 1)
        std::size_t       c            {0};                    // the columns done
        if constexpr (std::is_floating_point_v<T>) {
          for (; c + product_rows <= ju - j; c += product_rows) { // eight columns a call
            subtract_rows(first_column + (c * stride), stride, first_column - 1 + (c * stride), stride, multipliers, 0, 1, km);
          }
        }
        for (; c < ju - j; ++c) {
          T* const column {first_column + (c * stride)};
          subtract_product(column, multipliers, *(column - 1), km);
        }
      }
    }

    /*!
     * \brief The \p k right-hand sides of \p b (`n × k`, row-major) solved in place against \ref band_lu's factors,
     *        as LAPACK's `gbtrs` (no transpose): the interchanges and `L` column by column, then `U`, a band of
     *        `kl + ku` superdiagonals, by back substitution.
     */
    template <typename T>
    void band_lu_solve(band_storage<T>&                ab,
                       std::size_t                     n,
                       std::size_t                     kl,
                       std::size_t                     ku,
                       const std::vector<std::size_t>& pivots,
                       buffer<T>&                      b,
                       std::size_t                     k)
    {
      const std::size_t kd {ku + kl + 1};
      const auto        at = [&ab](std::size_t i, std::size_t j) { return ab.entries.data() + (i - 1) + ((j - 1) * ab.ldab); }; // &AB(i, j)
      for (std::size_t j {1}; j < n; ++j) {
        const std::size_t lm {std::min(kl, n - j)};
        const std::size_t l  {pivots[j - 1]};
        if (l != j) {
          std::swap_ranges(b.begin() + static_cast<std::ptrdiff_t>((l - 1) * k), b.begin() + static_cast<std::ptrdiff_t>(l * k),
                           b.begin() + static_cast<std::ptrdiff_t>((j - 1) * k));
        }
        if (k == 1) { // down L's column at once: each entry its term as the rows take it
          subtract_product(b.data() + j, at(kd + 1, j), b[j - 1], lm);
          continue;
        }
        for (std::size_t r {1}; r <= lm; ++r) {
          subtract_product(b.data() + ((j - 1 + r) * k), ab(kd + r, j), b.data() + ((j - 1) * k), k);
        }
      }
      for (std::size_t j {n}; j >= 1; --j) {
        const auto divisor {pivot_divisor(ab(kd, j))};
        for (std::size_t c {0}; c < k; ++c) {
          b[((j - 1) * k) + c] = over_pivot(b[((j - 1) * k) + c], divisor);
        }
        const std::size_t first {j > kl + ku ? j - kl - ku : 1};
        if (k == 1) { // up U's column at once
          subtract_product(b.data() + (first - 1), at(kd + first - j, j), b[j - 1], j - first);
          continue;
        }
        for (std::size_t i {first}; i < j; ++i) {
          subtract_product(b.data() + ((i - 1) * k), ab(kd + i - j, j), b.data() + ((j - 1) * k), k);
        }
      }
    }

    /*!
     * \brief One right-hand side \p x (\p n entries) solved in place against the adjoint of \ref band_lu's factors,
     *        `Aᴴ x = b`, as LAPACK's `gbtrs` (conjugate transpose): `Uᴴ`, a band of `kl + ku` subdiagonals, by forward
     *        substitution, then `Lᴴ` and the interchanges column by column from the last.
     */
    template <typename T>
    void band_lu_solve_adjoint(band_storage<T>&                ab,
                               std::size_t                     n,
                               std::size_t                     kl,
                               std::size_t                     ku,
                               const std::vector<std::size_t>& pivots,
                               T*                              x)
    {
      const std::size_t kd {ku + kl + 1};
      for (std::size_t j {1}; j <= n; ++j) {
        const std::size_t first {j > kl + ku ? j - kl - ku : 1};
        for (std::size_t i {first}; i < j; ++i) {
          x[j - 1] -= conj_of(ab(kd + i - j, j)) * x[i - 1];
        }
        x[j - 1] = quotient_of(x[j - 1], conj_of(ab(kd, j)));
      }
      for (std::size_t j {n}; j-- > 1;) {
        const std::size_t lm {std::min(kl, n - j)};
        for (std::size_t r {1}; r <= lm; ++r) {
          x[j - 1] -= conj_of(ab(kd + r, j)) * x[j - 1 + r];
        }
        const std::size_t l {pivots[j - 1]};
        if (l != j) {
          std::swap(x[l - 1], x[j - 1]);
        }
      }
    }

    /*!
     * \brief The Cholesky factor `U` (`A = Uᴴ U`) of the Hermitian positive-definite band of \p kd superdiagonals in
     *        \p ab (`kd + 1` rows, `AB(kd + 1 + i − j, j) = A(i, j)`), in place, as LAPACK's `pbtf2` (upper): each
     *        diagonal entry's square root, the row right of it over it (\ref over_real_diagonal, as the dense
     *        Cholesky's), the trailing band less its outer product, column by column (\ref subtract_product).
     * \throws not_positive_definite_error If a diagonal entry is not positive when reached.
     */
    template <typename T>
    void band_cholesky(band_storage<T>&   ab,
                       std::size_t        n,
                       std::size_t        kd,
                       const std::string& name)
    {
      buffer<T> row(kd); // conj(U(j, j + 1 … j + kd)), the update's left operand, side by side
      for (std::size_t j {1}; j <= n; ++j) {
        const double ajj {std::real(ab(kd + 1, j))};
        if (!(ajj > 0.0)) {
          throw not_positive_definite_error(name + ": the matrix is not positive definite (leading minor " + std::to_string(j) + ")");
        }
        const double root    {std::sqrt(ajj)};
        ab(kd + 1, j) = T {root};
        const std::size_t kn {std::min(kd, n - j)};
        for (std::size_t c {1}; c <= kn; ++c) { // row j of U right of the diagonal: AB(kd + 1 − c, j + c)
          ab(kd + 1 - c, j + c)  = over_real_diagonal(ab(kd + 1 - c, j + c), T {root});
          row[c - 1]             = conj_of(ab(kd + 1 - c, j + c));
        }
        for (std::size_t c {1}; c <= kn; ++c) {                                       // A(j + r, j + c) −= conj(U(j, j + r)) U(j, j + c), r ≤ c, the upper band
          T* const column {ab.entries.data() + kd + 1 - c + ((j + c - 1) * ab.ldab)}; // AB(kd + 2 − c, j + c) on
          subtract_product(column, row.data(), ab(kd + 1 - c, j + c), c);
        }
      }
    }

    /*!
     * \brief The \p k right-hand sides of \p b (`n × k`, row-major) solved in place against \ref band_cholesky's `U`,
     *        as LAPACK's `pbtrs`: `Uᴴ y = b` forward, then `U x = y` back.
     */
    template <typename T>
    void band_cholesky_solve(band_storage<T>& ab,
                             std::size_t      n,
                             std::size_t      kd,
                             buffer<T>&       b,
                             std::size_t      k)
    {
      buffer<T> terms(k == 1 ? kd : 0); // conj(U(first … j − 1, j)), one right-hand side's factors side by side
      for (std::size_t j {1}; j <= n; ++j) { // Uᴴ: column j of Uᴴ is row j of U, conjugated
        const std::size_t first {j > kd ? j - kd : 1};
        if (k == 1) { // the terms' chain in one call, each term as a call of its own adds it
          for (std::size_t i {first}; i < j; ++i) {
            terms[i - first] = conj_of(ab(kd + 1 + i - j, j));
          }
          subtract_products(b.data() + (j - 1), terms.data(), b.data() + (first - 1), 1, j - first, 1);
        }
        else {
          for (std::size_t i {first}; i < j; ++i) {
            subtract_product(b.data() + ((j - 1) * k), conj_of(ab(kd + 1 + i - j, j)), b.data() + ((i - 1) * k), k);
          }
        }
        const T diagonal {ab(kd + 1, j)};
        for (std::size_t c {0}; c < k; ++c) {
          b[((j - 1) * k) + c] = over_real_diagonal(b[((j - 1) * k) + c], diagonal);
        }
      }
      for (std::size_t j {n}; j >= 1; --j) {
        const T diagonal {ab(kd + 1, j)};
        for (std::size_t c {0}; c < k; ++c) {
          b[((j - 1) * k) + c] = over_real_diagonal(b[((j - 1) * k) + c], diagonal);
        }
        const std::size_t first {j > kd ? j - kd : 1};
        if (k == 1) { // up U's column at once
          subtract_product(b.data() + (first - 1), ab.entries.data() + kd + first - j + ((j - 1) * ab.ldab), b[j - 1], j - first);
          continue;
        }
        for (std::size_t i {first}; i < j; ++i) {
          subtract_product(b.data() + ((i - 1) * k), ab(kd + 1 + i - j, j), b.data() + ((j - 1) * k), k);
        }
      }
    }

    /*!
     * \brief The \p k right-hand sides of \p b (`n × k`, row-major) solved in place against the tridiagonal matrix of
     *        subdiagonal \p dl, diagonal \p d and superdiagonal \p du (`n − 1`, `n`, `n − 1` entries, overwritten), as
     *        LAPACK's `gtsv`, which `scipy.linalg.solve_banded` calls for one sub- and one superdiagonal: Gaussian
     *        elimination with partial pivoting, row `i + 1` exchanged with row `i` where its subdiagonal entry is the
     *        larger (\p dl then holding the second superdiagonal the exchange brings), then back substitution.
     * \throws singular_matrix_error If a pivot is zero.
     */
    template <typename T>
    void tridiagonal_solve(buffer<T>&  dl,
                           buffer<T>&  d,
                           buffer<T>&  du,
                           buffer<T>&  b,
                           std::size_t n,
                           std::size_t k)
    {
      for (std::size_t i {0}; i + 1 < n; ++i) {
        T* const here {b.data() + (i * k)};
        T* const next {b.data() + ((i + 1) * k)};
        if (pivot_magnitude(d[i]) >= pivot_magnitude(dl[i])) {
          if (d[i] == T {}) {
            throw singular_matrix_error("singular matrix");
          }
          const T fact {quotient_of(dl[i], d[i])};
          d[i + 1] = d[i + 1] - (fact * du[i]);
          for (std::size_t c {0}; c < k; ++c) {
            next[c] = next[c] - (fact * here[c]);
          }
          dl[i] = T {};
        }
        else {
          const T fact     {quotient_of(d[i], dl[i])};
          d[i]                 = dl[i];
          const T diagonal {d[i + 1]};
          d[i + 1] = du[i] - (fact * diagonal);
          if (i + 2 < n) {
            dl[i]     = du[i + 1];
            du[i + 1] = -fact * dl[i];
          }
          du[i] = diagonal;
          for (std::size_t c {0}; c < k; ++c) {
            const T top {here[c]};
            here[c] = next[c];
            next[c] = top - (fact * next[c]);
          }
        }
      }
      if (d[n - 1] == T {}) {
        throw singular_matrix_error("singular matrix");
      }
      for (std::size_t c {0}; c < k; ++c) {
        b[((n - 1) * k) + c] = quotient_of(b[((n - 1) * k) + c], d[n - 1]);
      }
      if (n > 1) {
        for (std::size_t c {0}; c < k; ++c) {
          b[((n - 2) * k) + c] = quotient_of(b[((n - 2) * k) + c] - (du[n - 2] * b[((n - 1) * k) + c]), d[n - 2]);
        }
      }
      for (std::size_t i {n - std::min<std::size_t>(n, 2)}; i-- > 0;) {
        for (std::size_t c {0}; c < k; ++c) {
          b[(i * k) + c] = quotient_of(b[(i * k) + c] - (du[i] * b[((i + 1) * k) + c]) - (dl[i] * b[((i + 2) * k) + c]), d[i]);
        }
      }
    }

    //! \brief `pttrf`'s step for a real tridiagonal: `e ← e / d`, \return `next − e·e_old`, the next pivot.
    [[nodiscard]] inline double positive_pivot_step(double  d,
                                                    double& e,
                                                    double  next)
    {
      const double ei {e};
      e = ei / d;
      return next - (e * ei);
    }

    //! \brief `zpttrf`'s step for a complex one: `e ← e / d` by parts, \return `next − f·Re e − g·Im e`.
    [[nodiscard]] inline double positive_pivot_step(double                d,
                                                    std::complex<double>& e,
                                                    double                next)
    {
      const double real {e.real()};
      const double imag {e.imag()};
      const double f    {real / d};
      const double g    {imag / d};
      e = std::complex<double> {f, g};
      return next - (f * real) - (g * imag);
    }

    //! \brief `dptts2`'s last two passes, after `L`: `D` and `Lᵀ` in one, `b ← b / d − b_next e` from the end.
    inline void positive_back_substitution(const buffer<double>& d,
                                           const buffer<double>& e,
                                           buffer<double>&       b,
                                           std::size_t           n,
                                           std::size_t           k)
    {
      for (std::size_t c {0}; c < k; ++c) {
        b[((n - 1) * k) + c] = quotient_of(b[((n - 1) * k) + c], d[n - 1]);
      }
      for (std::size_t i {n - 1}; i-- > 0;) {
        for (std::size_t c {0}; c < k; ++c) {
          b[(i * k) + c] = (b[(i * k) + c] / d[i]) - (b[((i + 1) * k) + c] * e[i]);
        }
      }
    }

    //! \brief `zptts2`'s (lower): `D`, then `Lᴴ`, `b ← b − b_next conj(e)` from the end.
    inline void positive_back_substitution(const buffer<double>&               d,
                                           const buffer<std::complex<double>>& e,
                                           buffer<std::complex<double>>&       b,
                                           std::size_t                         n,
                                           std::size_t                         k)
    {
      for (std::size_t i {0}; i < n; ++i) {
        for (std::size_t c {0}; c < k; ++c) {
          b[(i * k) + c] = b[(i * k) + c] / d[i];
        }
      }
      for (std::size_t i {n - 1}; i-- > 0;) {
        for (std::size_t c {0}; c < k; ++c) {
          b[(i * k) + c] = b[(i * k) + c] - (b[((i + 1) * k) + c] * std::conj(e[i]));
        }
      }
    }

    /*!
     * \brief The \p k right-hand sides of \p b (`n × k`, row-major) solved in place against the Hermitian positive
     *        definite tridiagonal matrix of real diagonal \p d and subdiagonal \p e (`n` and `n − 1` entries,
     *        overwritten), as LAPACK's `ptsv`, which `scipy.linalg.solveh_banded` calls for one off-diagonal: `A = L D
     *        Lᴴ` (`pttrf`, `e` becoming `L`'s subdiagonal), then `L`, `D` and `Lᴴ` in turn (`ptts2`).
     * \throws not_positive_definite_error If a pivot of `D` is not positive.
     */
    template <typename T>
    void positive_tridiagonal_solve(buffer<double>& d,
                                    buffer<T>&      e,
                                    buffer<T>&      b,
                                    std::size_t     n,
                                    std::size_t     k)
    {
      for (std::size_t i {0}; i < n; ++i) {
        if (!(d[i] > 0.0)) {
          throw not_positive_definite_error("solveh_banded: the matrix is not positive definite (leading minor " + std::to_string(i + 1) + ")");
        }
        if (i + 1 < n) {
          d[i + 1] = positive_pivot_step(d[i], e[i], d[i + 1]);
        }
      }
      for (std::size_t i {1}; i < n; ++i) {
        for (std::size_t c {0}; c < k; ++c) {
          b[(i * k) + c] = b[(i * k) + c] - (b[((i - 1) * k) + c] * e[i - 1]);
        }
      }
      positive_back_substitution(d, e, b, n, k);
    }

    //! \brief A complex value as a real result takes it: its real part (the imaginary part rounding's alone).
    [[nodiscard]] inline double taken_as(const std::complex<double>& z,
                                         std::type_identity<double> /*result*/)
    {
      return z.real();
    }

    //! \brief A complex value as a complex result takes it: whole.
    [[nodiscard]] inline std::complex<double> taken_as(const std::complex<double>& z,
                                                       std::type_identity<std::complex<double>> /*result*/)
    {
      return z;
    }

    //! \brief Refuses a band that is not \p rows × `n` and right-hand sides not of `n` rows.
    template <typename T>
    void require_band(const matrix<T>&   ab,
                      std::size_t        rows,
                      const matrix<T>&   b,
                      const std::string& name)
    {
      if (ab.rows() != rows) {
        throw dimension_error(name + ": the band must have " + std::to_string(rows) + " rows");
      }
      if (b.rows() != ab.cols()) {
        throw dimension_error(name + ": the right-hand sides must have as many rows as the band has columns");
      }
      require_finite(ab, name.c_str());
      require_finite(b, name.c_str());
    }
  } // namespace detail

  /*!
   * \brief The solution `X` of `A X = B` for the `n × n` band `A` of \p lower subdiagonals and \p upper superdiagonals,
   *        given as `scipy.linalg.solve_banded` takes it: \p ab of `lower + upper + 1` rows and `n` columns,
   *        `ab[upper + i − j][j] = A(i, j)` (its corners, outside the matrix, not read). By the LU factorisation with
   *        partial pivoting in LAPACK's band storage (`gbsv`): `O(n · lower · (lower + upper))` operations; one
   *        sub- and one superdiagonal by \ref detail::tridiagonal_solve (`gtsv`), as SciPy.
   * \tparam T `double` or `std::complex<double>`.
   * \throws dimension_error       If \p ab has not `lower + upper + 1` rows or \p b not `n` rows.
   * \throws non_finite_error      If an entry is infinite or NaN.
   * \throws singular_matrix_error If a pivot is zero.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> solve_banded(std::size_t      lower,
                                       std::size_t      upper,
                                       const matrix<T>& ab,
                                       const matrix<T>& b)
  {
    detail::require_band(ab, lower + upper + 1, b, "solve_banded");
    const std::size_t        n    {ab.cols()};
    if (lower == 1 && upper == 1 && n > 0) { // gtsv, as SciPy
      buffer<T> dl(n - 1);
      buffer<T> d(n);
      buffer<T> du(n - 1);
      for (std::size_t j {0}; j < n; ++j) {
        d[j] = ab(1, j);
        if (j + 1 < n) {
          du[j] = ab(0, j + 1);
          dl[j] = ab(2, j);
        }
      }
      buffer<T> x(b.begin(), b.end());
      detail::tridiagonal_solve(dl, d, du, x, n, b.cols());
      return matrix<T> {b.rows(), b.cols(), std::move(x)};
    }
    const std::size_t        ldab {(2 * lower) + upper + 1};
    detail::band_storage<T>  work {buffer<T>(ldab * n, T {}), ldab};
    for (std::size_t r {0}; r < lower + upper + 1; ++r) {
      for (std::size_t j {0}; j < n; ++j) {
        work(lower + r + 1, j + 1) = ab(r, j);
      }
    }
    std::vector<std::size_t> pivots;
    detail::band_lu(work, n, lower, upper, pivots);
    buffer<T> x(b.begin(), b.end());
    detail::band_lu_solve(work, n, lower, upper, pivots, x, b.cols());
    return matrix<T> {b.rows(), b.cols(), std::move(x)};
  }

  //! \brief A solution and the reciprocal condition number of its system (\ref solve_banded_conditioned).
  template <typename T>
  struct conditioned_solution
  {
    matrix<T> x;                    //!< The solution.
    double    reciprocal_condition; //!< `1 / (‖A‖₁ ‖A⁻¹‖₁)`, `‖A⁻¹‖₁` estimated.
  };

  /*!
   * \brief \ref solve_banded with the reciprocal condition number of the band, as `scipy.linalg.solve` takes them from
   *        LAPACK's `gbsv` and `gbcon`: the band's LU factorisation for any band (`gtsv`'s partial pivoting for three
   *        diagonals), `‖A‖₁` its largest column sum of moduli, `‖A⁻¹‖₁` estimated from the factors (Hager's method,
   *        a few solves of `O(n (lower + upper))` each), so within a small factor of the exact.
   * \tparam T `double` or `std::complex<double>`.
   * \throws dimension_error       If \p ab has not `lower + upper + 1` rows or \p b not `n` rows.
   * \throws non_finite_error      If an entry is infinite or NaN.
   * \throws singular_matrix_error If a pivot is zero.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] conditioned_solution<T> solve_banded_conditioned(std::size_t      lower,
                                                                 std::size_t      upper,
                                                                 const matrix<T>& ab,
                                                                 const matrix<T>& b)
  {
    detail::require_band(ab, lower + upper + 1, b, "solve_banded");
    const std::size_t        n        {ab.cols()};
    const std::size_t        ldab     {(2 * lower) + upper + 1};
    detail::band_storage<T>  work     {buffer<T>(ldab * n, T {}), ldab};
    double                   one_norm {0.0};
    for (std::size_t j {0}; j < n; ++j) { // column j holds rows j − upper … j + lower of A
      double column {0.0};
      for (std::size_t r {upper > j ? upper - j : 0}; r < std::min(lower + upper + 1, upper + n - j); ++r) {
        column += std::abs(ab(r, j));
      }
      one_norm = std::max(one_norm, column);
    }
    for (std::size_t r {0}; r < lower + upper + 1; ++r) {
      for (std::size_t j {0}; j < n; ++j) {
        work(lower + r + 1, j + 1) = ab(r, j);
      }
    }
    std::vector<std::size_t> pivots;
    detail::band_lu(work, n, lower, upper, pivots);
    buffer<T> x(b.begin(), b.end());
    detail::band_lu_solve(work, n, lower, upper, pivots, x, b.cols());
    const double reciprocal {detail::reciprocal_condition<T>(n, one_norm, [&](T* v, bool adjoint) {
                                                               if (adjoint) {
                                                                 detail::band_lu_solve_adjoint(work, n, lower, upper, pivots, v);
                                                                 return;
                                                               }
                                                               buffer<T> column(v, v + n);
                                                               detail::band_lu_solve(work, n, lower, upper, pivots, column, 1);
                                                               std::copy(column.begin(), column.end(), v);
                                                             })};
    return {matrix<T> {b.rows(), b.cols(), std::move(x)}, reciprocal};
  }

  namespace detail {
    //! \brief The upper band of `kd` superdiagonals of the band \p ab in either of `scipy.linalg`'s forms (\ref
    //!        solveh_banded), `AB(kd + 1 + i − j, j) = A(i, j)` for `i ≤ j`, as \ref band_cholesky takes it.
    template <typename T>
    [[nodiscard]] band_storage<T> upper_band(const matrix<T>& ab,
                                             bool             lower_form)
    {
      const std::size_t kd   {ab.rows() - 1};
      const std::size_t n    {ab.cols()};
      band_storage<T>   work {buffer<T>((kd + 1) * n, T {}), kd + 1};
      for (std::size_t j {0}; j < n; ++j) {
        for (std::size_t i {j > kd ? j - kd : 0}; i <= j; ++i) {
          work(kd + 1 + i - j, j + 1) = lower_form ? conj_of(ab(j - i, i)) : ab(kd + i - j, j);
        }
      }
      return work;
    }
  } // namespace detail

  /*!
   * \brief The solution `X` of `A X = B` for the Hermitian positive-definite band `A`, given as
   *        `scipy.linalg.solveh_banded` takes it: \p ab of `kd + 1` rows and `n` columns, its upper form
   *        `ab[kd + i − j][j] = A(i, j)` for `i ≤ j` or, \p lower_form, its lower `ab[i − j][j] = A(i, j)` for `i ≥ j`
   *        (the diagonal's imaginary part, and the corners, not read). By the band's Cholesky factor (LAPACK's `pbsv`);
   *        one off-diagonal by \ref detail::positive_tridiagonal_solve (`ptsv`), as SciPy.
   * \tparam T `double` or `std::complex<double>`.
   * \throws dimension_error              If \p b has not `n` rows, or \p ab has no row.
   * \throws non_finite_error             If an entry is infinite or NaN.
   * \throws not_positive_definite_error  If `A` is not positive definite.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> solveh_banded(const matrix<T>& ab,
                                        const matrix<T>& b,
                                        bool             lower_form = false)
  {
    if (ab.rows() == 0) {
      throw dimension_error("solveh_banded: the band must have at least one row");
    }
    const std::size_t kd         {ab.rows() - 1};
    detail::require_band(ab, kd + 1, b, "solveh_banded");
    const std::size_t       n    {ab.cols()};
    if (kd == 1 && n > 0) { // ptsv, as SciPy: the diagonal's real part, the subdiagonal (the superdiagonal conjugated)
      buffer<double> d(n);
      buffer<T>      e(n - 1);
      for (std::size_t j {0}; j < n; ++j) {
        d[j] = std::real(lower_form ? ab(0, j) : ab(1, j));
        if (j + 1 < n) {
          e[j] = lower_form ? ab(1, j) : detail::conj_of(ab(0, j + 1));
        }
      }
      buffer<T> x(b.begin(), b.end());
      detail::positive_tridiagonal_solve(d, e, x, n, b.cols());
      return matrix<T> {b.rows(), b.cols(), std::move(x)};
    }
    detail::band_storage<T> work {detail::upper_band(ab, lower_form)};
    detail::band_cholesky(work, n, kd, "solveh_banded");
    buffer<T> x(b.begin(), b.end());
    detail::band_cholesky_solve(work, n, kd, x, b.cols());
    return matrix<T> {b.rows(), b.cols(), std::move(x)};
  }

  /*!
   * \brief The Cholesky factor of the Hermitian positive-definite band \p ab, as `scipy.linalg.cholesky_banded`
   *        (LAPACK's `pbtrf`): in \p ab's own form, `U` (`A = Uᴴ U`) in the upper one, `L = Uᴴ` (`A = L Lᴴ`) with
   *        \p lower_form, the corners outside the band as \p ab has them.
   * \throws dimension_error             If \p ab has no row.
   * \throws non_finite_error            If an entry is infinite or NaN.
   * \throws not_positive_definite_error If `A` is not positive definite.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> cholesky_banded(const matrix<T>& ab,
                                          bool             lower_form = false)
  {
    if (ab.rows() == 0) {
      throw dimension_error("cholesky_banded: the band must have at least one row");
    }
    detail::require_finite(ab, "cholesky_banded");
    const std::size_t       kd   {ab.rows() - 1};
    const std::size_t       n    {ab.cols()};
    detail::band_storage<T> work {detail::upper_band(ab, lower_form)};
    detail::band_cholesky(work, n, kd, "cholesky_banded");
    buffer<T> out(ab.begin(), ab.end());
    for (std::size_t j {0}; j < n; ++j) {
      for (std::size_t i {j > kd ? j - kd : 0}; i <= j; ++i) { // U(i, j), or L(j, i) = conj(U(i, j))
        if (lower_form) {
          out[((j - i) * n) + i] = detail::conj_of(work(kd + 1 + i - j, j + 1));
        }
        else {
          out[((kd + i - j) * n) + j] = work(kd + 1 + i - j, j + 1);
        }
      }
    }
    return matrix<T> {kd + 1, n, std::move(out)};
  }

  /*!
   * \brief The solution `X` of `A X = B` from \ref cholesky_banded's factor \p cb of `A`, as
   *        `scipy.linalg.cho_solve_banded((cb, lower_form), b)` (LAPACK's `pbtrs`).
   * \throws dimension_error  If \p cb has no row, or \p b has not as many rows as \p cb has columns.
   * \throws non_finite_error If an entry is infinite or NaN.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> cho_solve_banded(const matrix<T>& cb,
                                           const matrix<T>& b,
                                           bool             lower_form = false)
  {
    if (cb.rows() == 0) {
      throw dimension_error("cho_solve_banded: the band must have at least one row");
    }
    detail::require_band(cb, cb.rows(), b, "cho_solve_banded");
    detail::band_storage<T> work {detail::upper_band(cb, lower_form)};
    buffer<T>               x(b.begin(), b.end());
    detail::band_cholesky_solve(work, cb.cols(), cb.rows() - 1, x, b.cols());
    return matrix<T> {b.rows(), b.cols(), std::move(x)};
  }

  /*!
   * \brief The solution `X` of `T X = B` for the `n × n` Toeplitz `T` of first column \p c and first row \p r (`T(i, j)
   *        = c[i − j]` for `i ≥ j`, `r[j − i]` above; `r[0]` not read), as `scipy.linalg.solve_toeplitz`: Levinson's
   *        recursion as Numerical Recipes' `toeplz` (which SciPy's follows), every right-hand side at once, `O(n²)`
   *        operations a column: the solutions of the leading principal systems grown by one row at a time, the
   *        forward and backward vectors `g` and `h` beside them. It needs every leading principal minor nonsingular
   *        (not only `T`), and like all Levinson recursions it is stable for a well-conditioned symmetric positive
   *        definite `T` and may lose accuracy otherwise.
   * \tparam T `double` or `std::complex<double>`.
   * \throws dimension_error       If \p c and \p r differ in length or \p b has not `n` rows.
   * \throws non_finite_error      If an entry is infinite or NaN.
   * \throws singular_matrix_error If a leading principal minor is singular (SciPy's "Singular principal minor").
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> solve_toeplitz(const vector<T>& c,
                                         const vector<T>& r,
                                         const matrix<T>& b)
  {
    const std::size_t n {c.size()};
    if (r.size() != n || b.rows() != n) {
      throw dimension_error("solve_toeplitz: c and r must be of b's row count");
    }
    detail::require_finite(b, "solve_toeplitz");
    for (std::size_t i {0}; i < n; ++i) {
      if (!detail::is_finite_entry(c[i]) || (i > 0 && !detail::is_finite_entry(r[i]))) {
        throw non_finite_error("solve_toeplitz: an entry of c or r is infinite or NaN");
      }
    }
    const std::size_t k {b.cols()};
    if (n == 0) {
      return matrix<T> {0, k, buffer<T> {}};
    }
    // T(i, j) = c[i − j] on and below the diagonal, r[j − i] above: the recursion's entries c[m − j] and r[m − j]
    const auto  singular = [] { return singular_matrix_error("solve_toeplitz: singular principal minor"); };
    const T     diagonal {c[0]};
    if (diagonal == T {}) {
      throw singular();
    }
    if (n == 1) {
      buffer<T> x(k);
      for (std::size_t col {0}; col < k; ++col) {
        x[col] = detail::quotient_of(b(0, col), diagonal);
      }
      return matrix<T> {1, k, std::move(x)};
    }
    buffer<T> x(n * k, T {}); // by columns, each right-hand side's solution contiguous: its sums and updates go down it
    for (std::size_t col {0}; col < k; ++col) {
      x[col * n] = detail::quotient_of(b(0, col), diagonal);
    }
    // c and r reversed, and g and h kept reversed beside them, so that each sum of a step is a dot product of
    // contiguous vectors (\ref detail::dot_product, vectorised): c[m − j] for j from 0 is crev[n − 1 − m + j], g[m − 1
    // − j] is grev[n − m + j]
    buffer<T> crev(n);
    buffer<T> rrev(n);
    for (std::size_t i {0}; i < n; ++i) {
      crev[n - 1 - i] = c[i];
      rrev[n - 1 - i] = r[i];
    }
    buffer<T> g(n, T    {});
    buffer<T> h(n, T    {});
    buffer<T> grev(n, T {});
    buffer<T> hrev(n, T {});
    g[0]        = detail::quotient_of(r[1], diagonal);
    h[0]        = detail::quotient_of(c[1], diagonal);
    grev[n - 1] = g[0];
    hrev[n - 1] = h[0];
    for (std::size_t m {1}; m < n; ++m) {                     // the system of order m + 1 from that of order m
      const bool     grows       {m + 1 < n};
      const T* const cm          {crev.data() + (n - 1 - m)}; // c[m], c[m − 1], …, c[1]
      const T* const rm          {rrev.data() + (n - 1 - m)}; // r[m], …, r[1]
      const T* const gm          {grev.data() + (n - m)};     // g[m − 1], …, g[0]
      const T* const hm          {hrev.data() + (n - m)};     // h[m − 1], …, h[0]
      const T        denominator {-diagonal + detail::dot_product(cm, gm, m)};
      if (denominator == T {}) {
        throw singular();
      }
      for (std::size_t col {0}; col < k; ++col) {
        T* const solution {x.data() + (col * n)};
        const T  last     {detail::quotient_of(-b(m, col) + detail::dot_product(cm, solution, m), denominator)};
        solution[m] = last;
        for (std::size_t j {0}; j < m; ++j) {
          solution[j] -= detail::operator_times(last, gm[j]);
        }
      }
      if (!grows) {
        break;
      }
      const T g_denominator {-diagonal + detail::dot_product(rm, hm, m)};
      if (g_denominator == T {}) {
        throw singular();
      }
      g[m] = detail::quotient_of(-r[m + 1] + detail::dot_product(rm, g.data(), m), g_denominator);
      h[m] = detail::quotient_of(-c[m + 1] + detail::dot_product(cm, h.data(), m), denominator);
      const T forward  {g[m]};
      const T backward {h[m]};
      for (std::size_t j {0}; j < m; ++j) { // from the reversed copies, still the previous step's
        g[j] -= detail::operator_times(forward, hm[j]);
        h[j] -= detail::operator_times(backward, gm[j]);
      }
      for (std::size_t j {0}; j <= m; ++j) {
        grev[n - 1 - j] = g[j];
        hrev[n - 1 - j] = h[j];
      }
    }
    if (k == 1) {
      return matrix<T> {n, 1, std::move(x)};
    }
    buffer<T> rows(n * k);
    detail::transpose_into(x.data(), k, n, rows.data());
    return matrix<T> {n, k, std::move(rows)};
  }

  /*!
   * \brief The solution `X` of `C X = B` for the `n × n` circulant `C` of first column \p c (`C(i, j) = c[(i − j) mod
   *        n]`), as `scipy.linalg.solve_circulant`: the Fourier transform diagonalises it, `X = F⁻¹ (F B / F c)`,
   *        `O(n log n)` a column. An eigenvalue `F c` of modulus at most \p tol (by default `n ε max |F c|`, as
   *        `numpy.linalg.matrix_rank` judges) makes `C` near singular: refused, or with \p least_squares its terms
   *        left out (the minimum-norm least-squares solution, SciPy's `singular="lstsq"`). Real `c` and `b` give a
   *        real `X` (the transform's real part, as SciPy's).
   * \tparam T `double` or `std::complex<double>`.
   * \throws dimension_error       If \p b has not `n` rows.
   * \throws non_finite_error      If an entry is infinite or NaN.
   * \throws singular_matrix_error If `C` is near singular and \p least_squares is not set.
   */
  template <typename T>
  requires std::same_as<T, double> || std::same_as<T, std::complex<double>>
  [[nodiscard]] matrix<T> solve_circulant(const vector<T>&      c,
                                          const matrix<T>&      b,
                                          bool                  least_squares = false,
                                          std::optional<double> tol           = std::nullopt)
  {
    using C = std::complex<double>;
    const std::size_t n {c.size()};
    const std::size_t k {b.cols()};
    if (b.rows() != n) {
      throw dimension_error("solve_circulant: b must have as many rows as c has entries");
    }
    detail::require_finite(b, "solve_circulant");
    for (std::size_t i {0}; i < n; ++i) {
      if (!detail::is_finite_entry(c[i])) {
        throw non_finite_error("solve_circulant: an entry of c is infinite or NaN");
      }
    }
    if (n == 0 || k == 0) {
      return matrix<T> {n, k, buffer<T>(n * k, T {})};
    }
    const tensor<C> eigenvalues {fft(tensor<T> {{n}, buffer<T>(c.begin(), c.end())})};
    double          largest     {0.0};
    for (const C& value : eigenvalues.data()) {
      largest = std::max(largest, std::abs(value));
    }
    const double threshold {tol.value_or(largest * static_cast<double>(n) * std::numeric_limits<double>::epsilon())};
    bool         near      {false};
    for (const C& value : eigenvalues.data()) {
      near = near || std::abs(value) <= threshold;
    }
    if (near && !least_squares) {
      throw singular_matrix_error("solve_circulant: near singular circulant matrix");
    }
    const tensor<C> transformed {fft(tensor<T> {{n, k}, buffer<T>(b.begin(), b.end())}, std::nullopt, 0)};
    buffer<C>       quotients(n * k);
    for (std::size_t i {0}; i < n; ++i) {
      const C value {eigenvalues.data()[i]};
      for (std::size_t col {0}; col < k; ++col) {
        quotients[(i * k) + col] = std::abs(value) <= threshold ? C {} : detail::quotient_of(transformed.data()[(i * k) + col], value);
      }
    }
    const tensor<C> x {ifft(tensor<C> {{n, k}, std::move(quotients)}, std::nullopt, 0)};
    buffer<T>       out(n * k);
    for (std::size_t e {0}; e < n * k; ++e) {
      out[e] = detail::taken_as(x.data()[e], std::type_identity<T> {});
    }
    return matrix<T> {n, k, std::move(out)};
  }

  /*!
   * \brief The `m × n` Toeplitz matrix of first column \p c (`m` entries) and first row \p r (`n`), as
   *        `scipy.linalg.toeplitz`: `T(i, j) = c[i − j]` for `i ≥ j`, `r[j − i]` above (`r[0]` not read).
   */
  template <typename T>
  [[nodiscard]] matrix<T> toeplitz(const vector<T>& c,
                                   const vector<T>& r)
  {
    const std::size_t m {c.size()};
    const std::size_t n {r.size()};
    buffer<T>         out(detail::checked_mul(m, n));
    for (std::size_t i {0}; i < m; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        out[(i * n) + j] = i >= j ? c[i - j] : r[j - i];
      }
    }
    return matrix<T> {m, n, std::move(out)};
  }

  //! \brief The `n × n` circulant matrix of first column \p c, as `scipy.linalg.circulant`: `C(i, j) = c[(i − j) mod n]`.
  template <typename T>
  [[nodiscard]] matrix<T> circulant(const vector<T>& c)
  {
    const std::size_t n {c.size()};
    buffer<T>         out(detail::checked_mul(n, n));
    for (std::size_t i {0}; i < n; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        out[(i * n) + j] = c[(i + n - j) % n];
      }
    }
    return matrix<T> {n, n, std::move(out)};
  }

  /*!
   * \brief The `m × n` Hankel matrix of first column \p c (`m` entries) and last row \p r (`n`), as
   *        `scipy.linalg.hankel`: `H(i, j) = c[i + j]` while `i + j < m`, `r[i + j − m + 1]` past it (`r[0]` not read).
   */
  template <typename T>
  [[nodiscard]] matrix<T> hankel(const vector<T>& c,
                                 const vector<T>& r)
  {
    const std::size_t m {c.size()};
    const std::size_t n {r.size()};
    buffer<T>         out(detail::checked_mul(m, n));
    for (std::size_t i {0}; i < m; ++i) {
      for (std::size_t j {0}; j < n; ++j) {
        out[(i * n) + j] = i + j < m ? c[i + j] : r[i + j + 1 - m];
      }
    }
    return matrix<T> {m, n, std::move(out)};
  }

  //! \brief The block diagonal matrix of \p blocks, in order, as `scipy.linalg.block_diag`: zeros off the blocks.
  template <typename T>
  [[nodiscard]] matrix<T> block_diag(const std::vector<matrix<T>>& blocks)
  {
    std::size_t rows {0};
    std::size_t cols {0};
    for (const matrix<T>& block : blocks) {
      rows = detail::checked_add(rows, block.rows());
      cols = detail::checked_add(cols, block.cols());
    }
    buffer<T>   out(detail::checked_mul(rows, cols), T {});
    std::size_t r0                                     {0};
    std::size_t c0                                     {0};
    for (const matrix<T>& block : blocks) {
      for (std::size_t i {0}; i < block.rows(); ++i) {
        for (std::size_t j {0}; j < block.cols(); ++j) {
          out[((r0 + i) * cols) + c0 + j] = block(i, j);
        }
      }
      r0 += block.rows();
      c0 += block.cols();
    }
    return matrix<T> {rows, cols, std::move(out)};
  }
} // namespace numerical

#endif // NUMERICAL_BANDED_HPP
