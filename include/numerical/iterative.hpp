/*!
 * \file iterative.hpp
 * \brief The conjugate gradient method on a sparse symmetric positive definite matrix, with or without a preconditioner:
 *        \ref numerical::conjugate_gradient "conjugate_gradient", \ref numerical::jacobi_preconditioner "jacobi_preconditioner"
 *        and \ref numerical::incomplete_cholesky_preconditioner "incomplete_cholesky_preconditioner".
 *
 * The same operands give the same bits on any number of threads: the inner products add partial sums of fixed length in their
 * order, and every other step computes each element one way. A failure is an answer, \ref numerical::iteration_status, not an
 * exception; only operands of the wrong sizes and rules out of range throw. Nothing is allocated during the iterations.
 */
#ifndef NUMERICAL_ITERATIVE_HPP
#define NUMERICAL_ITERATIVE_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>

#include "buffer.hpp"
#include "gemm.hpp"
#include "parallel.hpp"
#include "sparse.hpp"
#include "vector.hpp"

namespace numerical {

  //! \brief How \ref conjugate_gradient ended.
  enum class iteration_status : std::uint8_t
  {
    converged,             //!< The residual `|b − A x|`, computed anew, is within the tolerance.
    limit_reached,         //!< The iterations ran out first.
    not_symmetric,         //!< The matrix is not symmetric to rounding: no iteration was made.
    not_positive_definite, //!< A direction `p` gave `p·Ap ≤ 0`: the matrix is not positive definite.
    broken_down,           //!< `|b|` is not finite, a NaN or an overflow appeared, or the preconditioner gave `r·Mr ≤ 0` (it is not positive definite).
  };

  //! \brief When \ref conjugate_gradient stops: at `|b − A x| < max(rtol · |b|, atol)` (or 0), or after `iterations`.
  struct iteration_rules
  {
    double                     rtol       {1e-5}; //!< The tolerance relative to `|b|`, at least 0.
    double                     atol       {0.0};  //!< The absolute tolerance, at least 0.
    std::optional<std::size_t> iterations {};     //!< The most iterations, ten times the matrix's order by default.
  };

  //! \brief What \ref conjugate_gradient answers.
  template <typename T>
  struct iterative_solution
  {
    vector<T>        x;          //!< The last iterate.
    iteration_status status;     //!< How the iterations ended.
    std::size_t      iterations; //!< The updates of `x` made.
    double           residual;   //!< `|b − A x|`, computed anew from `x` (not the one the recurrence carries).
  };

  /*!
   * \brief An approximate inverse `M` of the matrix: `apply(r, z)` writes `z = M r`, the two of the matrix's order and never the
   *        same array. \ref numerical::conjugate_gradient "conjugate_gradient" needs `M` symmetric positive definite.
   */
  template <typename P,
            typename T>
  concept preconditioner = requires(const P& p, std::span<const T> r, std::span<T> z) {
    p.apply(r, z);
  };

  namespace detail {
    //! \brief The elements of one block of the vector updates of \ref conjugate_gradient.
    inline constexpr std::size_t iteration_block {std::size_t {1} << 14U};

    //! \brief `body(first, last)` over `[0, n)` in blocks of \ref iteration_block, on several threads: each element one way.
    template <typename F>
    void for_blocks(std::size_t n,
                    const F&    body)
    {
      const std::size_t blocks {(n + iteration_block - 1) / iteration_block};
      parallel_for(blocks, memory_element_weight * iteration_block, [&](std::size_t block) {
                     body(block * iteration_block, std::min(n, (block + 1) * iteration_block));
                   });
    }

    //! \brief The view of \p a's arrays that the kernels read.
    template <typename T>
    [[nodiscard]] csr_view<T> view_of(const csr_matrix<T>& a) noexcept
    {
      return {a.rows(), a.cols(), a.offsets().data(), a.columns().data(), a.values().data()};
    }

    //! \brief `√(x·x)`, the sum as \ref chunked_dot adds it.
    template <typename T>
    [[nodiscard]] T length_of(const buffer<T>& x)
    {
      return std::sqrt(chunked_dot(x.data(), x.data(), x.size()));
    }

    //! \brief Where (\p row, \p column) is stored in \p a, or `npos`: a row's columns rise in a canonical matrix.
    template <typename T>
    [[nodiscard]] std::size_t stored_at(const csr_view<T>& a,
                                        std::size_t        row,
                                        std::size_t        column) noexcept
    {
      const std::int64_t* const first {a.columns + a.start(row)};
      const std::int64_t* const last  {a.columns + a.start(row + 1)};
      const std::int64_t* const at    {std::lower_bound(first, last, static_cast<std::int64_t>(column))};
      return at != last && *at == static_cast<std::int64_t>(column) ? static_cast<std::size_t>(at - a.columns)
                                                                    : std::numeric_limits<std::size_t>::max();
    }

    //! \brief The units of rounding by which `a_ij` and `a_ji` may differ: an assembly sums each from element contributions
    //!        in its own order.
    inline constexpr double symmetry_units {64.0};

    /*!
     * \brief Whether \p a is its transpose to rounding: `|a_ij − a_ji| ≤ 64 ε max(√|a_ii a_jj|, |a_ij|, |a_ji|)`, a missing
     *        element a zero. A sum's rounding is relative to its terms, which the diagonal bounds when `a_ij` cancels.
     */
    template <typename T>
    [[nodiscard]] bool symmetric(const csr_view<T>& a) noexcept
    {
      constexpr std::size_t npos {std::numeric_limits<std::size_t>::max()};
      const auto            diagonal = [&](std::size_t i) {
                                         const std::size_t at {stored_at(a, i, i)};
                                         return at == npos ? T {} : std::abs(a.values[at]);
                                       };
      const T               units {static_cast<T>(symmetry_units) * std::numeric_limits<T>::epsilon()};
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          const std::size_t j {a.column(k)};
          if (j == i) {
            continue;
          }
          const std::size_t mirror {stored_at(a, j, i)};
          const T           other  {mirror == npos ? T {} : a.values[mirror]};
          const T           own    {a.values[k]};
          if (other == own) {
            continue;
          }
          const T size {std::max({std::sqrt(diagonal(i)) * std::sqrt(diagonal(j)), std::abs(own), std::abs(other)})};
          if (!(std::abs(own - other) <= units * size)) {
            return false;
          }
        }
      }
      return true;
    }

    //! \brief The diagonal of a square matrix, a missing element a zero. \throws dimension_error If it is not square.
    template <typename T>
    [[nodiscard]] buffer<T> positive_diagonal(const csr_matrix<T>& a,
                                              const char*          what)
    {
      if (a.rows() != a.cols()) {
        throw dimension_error(std::string {what} + ": the matrix is not square");
      }
      const csr_view<T> v {view_of(a)};
      buffer<T>         d(a.rows());
      for (std::size_t i {0}; i < a.rows(); ++i) {
        const std::size_t at {stored_at(v, i, i)};
        d[i] = at == std::numeric_limits<std::size_t>::max() ? T {} : v.values[at];
        if (!(d[i] > T {}) || !std::isfinite(d[i])) {
          throw argument_error(std::string {what} + ": the diagonal element of row " + std::to_string(i) +
                               " is not positive and finite, so the matrix is not positive definite");
        }
      }
      return d;
    }

    //! \brief The preconditioner of no preconditioning: `z = r`.
    template <typename T>
    struct identity_preconditioner
    {
      //! \brief `z = r`.
      void apply(std::span<const T> r,
                 std::span<T>       z) const
      {
        for_blocks(r.size(), [&](std::size_t first, std::size_t last) { std::copy(r.begin() + static_cast<std::ptrdiff_t>(first), r.begin() + static_cast<std::ptrdiff_t>(last), z.begin() + static_cast<std::ptrdiff_t>(first)); });
      }
    };

    //! \brief `y = b − A x` into \p y.
    template <typename T>
    void residual_into(const csr_view<T>& a,
                       const buffer<T>&   b,
                       const buffer<T>&   x,
                       buffer<T>&         y)
    {
      csr_times(a, x.data(), 1, y.data());
      for_blocks(y.size(), [&](std::size_t first, std::size_t last) {
                   for (std::size_t i {first}; i < last; ++i) {
                     y[i] = b[i] - y[i];
                   }
                 });
    }

    //! \brief The iterations of \ref conjugate_gradient, the operands checked.
    template <std::floating_point T,
              typename P>
    [[nodiscard]] iterative_solution<T> conjugate_gradient_checked(const csr_matrix<T>&   a,
                                                                   const vector<T>&       b_in,
                                                                   const P&               m,
                                                                   const iteration_rules& rules,
                                                                   const vector<T>*       first)
    {
      const std::size_t n      {a.rows()};
      const csr_view<T> av     {view_of(a)};
      // x is linear in b: a small b and x are solved over 2^power, b's largest finite element brought to [1, 2), so that |b|²
      // does not underflow; scaled up only, so that x cannot overflow once scaled back. A power of two changes no bit.
      T                 largest {};
      for (const T e : b_in) {
        largest = std::isfinite(e) ? std::max(largest, std::abs(e)) : largest;
      }
      const int         power {largest > T {} ? std::min(std::ilogb(largest), 0) : 0};
      const auto        scaled = [power](buffer<T>& v, int by) {
                                   if (power == 0) {
                                     return;
                                   }
                                   for (T& e : v) {
                                     e = std::ldexp(e, by);
                                   }
                                 };
      buffer<T>         b(b_in.begin(), b_in.end());
      scaled(b, -power);
      buffer<T>         x(n, T {});
      if (first != nullptr) {
        std::copy(first->begin(), first->end(), x.begin());
        scaled(x, -power);
      }
      buffer<T>         r(n);
      buffer<T>         z(n);
      buffer<T>         p(n, T {});
      buffer<T>         q(n);
      const auto        answer = [&](iteration_status status, std::size_t iterations) {
                                   residual_into(av, b, x, q);
                                   const double size {std::ldexp(static_cast<double>(length_of(q)), power)};
                                   scaled(x, power);
                                   return iterative_solution<T> {vector<T>(std::move(x)), status, iterations, size};
                                 };
      if (!symmetric(av)) {
        return answer(iteration_status::not_symmetric, 0);
      }
      const double      scale {static_cast<double>(length_of(b))};
      if (scale == 0.0) { // x = 0 solves it exactly, whatever the first iterate
        std::fill(x.begin(), x.end(), T {});
        return answer(iteration_status::converged, 0);
      }
      if (!std::isfinite(scale)) { // an element of b infinite or NaN, or |b|² beyond the type: no tolerance holds
        return answer(iteration_status::broken_down, 0);
      }
      const double      relative {rules.rtol * scale};
      const std::size_t limit {rules.iterations.value_or(detail::checked_mul(n, 10))};
      // atol against the residual scaled back, which cannot overflow: atol scaled instead could.
      const auto        within = [&](double size) { return size < relative || std::ldexp(size, power) < rules.atol || size == 0.0; };
      residual_into(av, b, x, r);
      std::size_t iterations {0};
      bool        fresh      {true}; // the next direction is the preconditioned residual alone
      T           before     {};
      for (;;) {
        if (within(static_cast<double>(length_of(r)))) {
          // The recurrence's residual drifts from the true one by rounding: the answer stands on the true one, which replaces it.
          residual_into(av, b, x, r);
          if (within(static_cast<double>(length_of(r)))) {
            return answer(iteration_status::converged, iterations);
          }
          fresh = true;
        }
        if (iterations == limit) {
          return answer(iteration_status::limit_reached, iterations);
        }
        m.apply(std::span<const T> {r.data(), n}, std::span<T> {z.data(), n});
        const T rho {chunked_dot(r.data(), z.data(), n)};
        if (!(rho > T {}) || !std::isfinite(rho)) {
          return answer(iteration_status::broken_down, iterations);
        }
        const T beta {fresh ? T {} : rho / before};
        for_blocks(n, [&](std::size_t from, std::size_t to) {
                     for (std::size_t i {from}; i < to; ++i) {
                       p[i] = z[i] + (beta * p[i]);
                     }
                   });
        csr_times(av, p.data(), 1, q.data());
        const T curvature {chunked_dot(p.data(), q.data(), n)};
        if (!std::isfinite(curvature)) {
          return answer(iteration_status::broken_down, iterations);
        }
        if (!(curvature > T {})) {
          return answer(iteration_status::not_positive_definite, iterations);
        }
        const T alpha {rho / curvature};
        for_blocks(n, [&](std::size_t from, std::size_t to) {
                     for (std::size_t i {from}; i < to; ++i) {
                       x[i] += alpha * p[i];
                       r[i] -= alpha * q[i];
                     }
                   });
        before = rho;
        fresh  = false;
        ++iterations;
      }
    }

    //! \brief The checks of \ref conjugate_gradient's operands. \throws dimension_error, argument_error As it documents.
    template <typename T>
    void check_iteration_operands(const csr_matrix<T>&   a,
                                  const vector<T>&       b,
                                  const iteration_rules& rules,
                                  const vector<T>*       first)
    {
      if (a.rows() != a.cols()) {
        throw dimension_error("conjugate_gradient: the matrix is not square");
      }
      if (b.size() != a.rows() || (first != nullptr && first->size() != a.rows())) {
        throw dimension_error("conjugate_gradient: the vectors' sizes are not the matrix's order");
      }
      if (!(rules.rtol >= 0.0) || !(rules.atol >= 0.0)) {
        throw argument_error("conjugate_gradient: the tolerances must be at least 0");
      }
    }
  } // namespace detail

  /*!
   * \brief The preconditioner of the diagonal (Jacobi's): `z_i = r_i / a_ii`.
   * \tparam T A real floating type.
   */
  template <std::floating_point T>
  class jacobi_preconditioner
  {
  public:

    /*!
     * \brief The preconditioner of \p a.
     * \throws dimension_error If \p a is not square.
     * \throws argument_error If a diagonal element is not positive and finite: \p a is then not positive definite.
     */
    explicit jacobi_preconditioner(const csr_matrix<T>& a)
      : diagonal_ {detail::positive_diagonal(a, "jacobi_preconditioner")}
    {}

    //! \brief `z = D⁻¹ r`. \param[in] r The vector. \param[out] z Its image, of the same size.
    //! \throws dimension_error If a size is not the matrix's order.
    void apply(std::span<const T> r,
               std::span<T>       z) const
    {
      if (r.size() != diagonal_.size() || z.size() != diagonal_.size()) {
        throw dimension_error("jacobi_preconditioner: the vectors' sizes are not the matrix's order");
      }
      detail::for_blocks(r.size(), [&](std::size_t first, std::size_t last) {
                           for (std::size_t i {first}; i < last; ++i) {
                             z[i] = r[i] / diagonal_[i];
                           }
                         });
    }

  private:

    buffer<T> diagonal_;
  };

  /*!
   * \brief The incomplete Cholesky factorisation without fill, IC(0): `L Lᵀ ≈ A`, `L` lower triangular on the pattern of `A`'s lower
   *        triangle, and `z = (L Lᵀ)⁻¹ r` by two triangular solves.
   *
   * A symmetric positive definite matrix may still meet a pivot that is not positive, as no fill is kept: the factorisation is then
   * that of `A + α diag(A)`, `α` the least of `10⁻³ · 2^k` that succeeds, given by \ref shift.
   *
   * \tparam T A real floating type.
   */
  template <std::floating_point T>
  class incomplete_cholesky_preconditioner
  {
  public:

    /*!
     * \brief The factorisation of \p a, from its lower triangle.
     * \throws dimension_error If \p a is not square.
     * \throws argument_error If a diagonal element is not positive and finite: \p a is then not positive definite.
     */
    explicit incomplete_cholesky_preconditioner(const csr_matrix<T>& a)
      : n_ {a.rows()}
    {
      const buffer<T>           diagonal {detail::positive_diagonal(a, "incomplete_cholesky_preconditioner")};
      const detail::csr_view<T> v        {detail::view_of(a)};
      offsets_.push_back(0);
      for (std::size_t i {0}; i < n_; ++i) {
        // The diagonal is stored (positive_diagonal refused a zero) and ends the row's lower part: the columns rise.
        for (std::size_t k {v.start(i)}; k < v.start(i + 1) && v.column(k) <= i; ++k) {
          columns_.push_back(static_cast<std::int64_t>(v.column(k)));
          values_.push_back(v.values[k]);
        }
        offsets_.push_back(static_cast<std::int64_t>(values_.size()));
      }
      const buffer<T> lower       {values_};
      constexpr T     first_shift {static_cast<T>(1e-3)};
      constexpr int   shifts      {64};
      for (int attempt {0}; !factored(lower, diagonal); ++attempt) {
        if (attempt == shifts) {
          throw argument_error("incomplete_cholesky_preconditioner: no shift of the diagonal lets the factorisation end");
        }
        shift_ = attempt == 0 ? first_shift : 2 * shift_;
      }
      transpose();
    }

    //! \brief `α`, the multiple of the diagonal added before the factorisation; 0 where none was needed.
    [[nodiscard]] double shift() const noexcept
    {
      return static_cast<double>(shift_);
    }

    //! \brief `z = (L Lᵀ)⁻¹ r`. \param[in] r The vector. \param[out] z Its image, of the same size.
    //! \throws dimension_error If a size is not the matrix's order.
    void apply(std::span<const T> r,
               std::span<T>       z) const
    {
      if (r.size() != n_ || z.size() != n_) {
        throw dimension_error("incomplete_cholesky_preconditioner: the vectors' sizes are not the matrix's order");
      }
      // L y = r, y in z; then Lᵀ z = y, each unknown as the rows of Lᵀ give it.
      for (std::size_t i {0}; i < n_; ++i) {
        const auto last {static_cast<std::size_t>(offsets_[i + 1]) - 1}; // the diagonal, last of its row
        T          sum  {r[i]};
        for (auto k {static_cast<std::size_t>(offsets_[i])}; k < last; ++k) {
          sum -= values_[k] * z[static_cast<std::size_t>(columns_[k])];
        }
        z[i] = sum / values_[last];
      }
      for (std::size_t i {n_}; i-- > 0;) {
        const auto diagonal {static_cast<std::size_t>(upper_offsets_[i])}; // first of its row
        T          sum      {z[i]};
        for (std::size_t k {diagonal + 1}; k < static_cast<std::size_t>(upper_offsets_[i + 1]); ++k) {
          sum -= upper_values_[k] * z[static_cast<std::size_t>(upper_columns_[k])];
        }
        z[i] = sum / upper_values_[diagonal];
      }
    }

  private:

    //! \brief Factors `A + shift · diag(A)` into \ref values_ from \p lower; whether every pivot was positive and finite.
    [[nodiscard]] bool factored(const buffer<T>& lower,
                                const buffer<T>& diagonal)
    {
      for (std::size_t i {0}; i < n_; ++i) {
        const auto begin {static_cast<std::size_t>(offsets_[i])};
        const auto last  {static_cast<std::size_t>(offsets_[i + 1]) - 1};
        for (std::size_t k {begin}; k < last; ++k) {
          // l_ij = (a_ij − Σ_(m<j) l_im l_jm) / l_jj, the sum over the columns rows i and j share, in their order.
          const auto j     {static_cast<std::size_t>(columns_[k])};
          auto       other {static_cast<std::size_t>(offsets_[j])};
          const auto end   {static_cast<std::size_t>(offsets_[j + 1]) - 1};
          T          sum   {lower[k]};
          for (std::size_t own {begin}; own < k && other < end;) {
            if (columns_[own] < columns_[other]) {
              ++own;
            }
            else if (columns_[other] < columns_[own]) {
              ++other;
            }
            else {
              sum -= values_[own++] * values_[other++];
            }
          }
          values_[k] = sum / values_[end];
        }
        T pivot {lower[last] + (shift_ * diagonal[i])};
        for (std::size_t k {begin}; k < last; ++k) {
          pivot -= values_[k] * values_[k];
        }
        if (!(pivot > T {})) { // NaN too; never +∞, a_ii and the shift being finite and the squares taken away
          return false;
        }
        values_[last] = std::sqrt(pivot);
      }
      return true;
    }

    //! \brief `Lᵀ` by rows into the upper arrays, each row's diagonal first.
    void transpose()
    {
      upper_offsets_ = buffer<std::int64_t>(n_ + 1, 0);
      for (std::size_t k {0}; k < columns_.size(); ++k) {
        ++upper_offsets_[static_cast<std::size_t>(columns_[k]) + 1];
      }
      for (std::size_t i {0}; i < n_; ++i) {
        upper_offsets_[i + 1] += upper_offsets_[i];
      }
      upper_columns_ = buffer<std::int64_t>(columns_.size(), 0);
      upper_values_  = buffer<T>(values_.size());
      buffer<std::int64_t> next(upper_offsets_.begin(), upper_offsets_.end() - 1);
      for (std::size_t i {0}; i < n_; ++i) {
        for (auto k {static_cast<std::size_t>(offsets_[i])}; k < static_cast<std::size_t>(offsets_[i + 1]); ++k) {
          const auto place {static_cast<std::size_t>(next[static_cast<std::size_t>(columns_[k])]++)};
          upper_columns_[place] = static_cast<std::int64_t>(i);
          upper_values_[place]  = values_[k];
        }
      }
    }

    std::size_t          n_;
    T                    shift_ {};
    buffer<std::int64_t> offsets_;
    buffer<std::int64_t> columns_;
    buffer<T>            values_;
    buffer<std::int64_t> upper_offsets_;
    buffer<std::int64_t> upper_columns_;
    buffer<T>            upper_values_;
  };

  /*!
   * \brief The solution of `A x = b` by conjugate gradients, `A` symmetric positive definite, preconditioned by \p m.
   *
   * \code
   * const auto k = numerical::csr_matrix<double>::from_triplets(n, n, rows, columns, values); // assembled
   * const numerical::incomplete_cholesky_preconditioner<double> m {k};
   * const auto s = numerical::conjugate_gradient(k, f, m, {.rtol = 1e-10});
   * if (s.status != numerical::iteration_status::converged) { ... }
   * \endcode
   *
   * \param[in] a     The matrix: square, positive definite, symmetric to rounding (else `not_symmetric`, without iterating):
   *                  `|a_ij − a_ji| ≤ 64 ε max(√|a_ii a_jj|, |a_ij|, |a_ji|)`, as an assembly that sums in two orders gives.
   * \param[in] b     The right-hand side.
   * \param[in] m     The preconditioner, symmetric positive definite.
   * \param[in] rules The tolerances and the most iterations.
   * \param[in] first The first iterate, zero where null.
   * \return The last iterate, how the iterations ended, their number and the true residual. For `b = 0`, `x = 0`.
   * \throws dimension_error If \p a is not square or a vector's size is not its order.
   * \throws argument_error If a tolerance is below 0 or NaN.
   */
  template <std::floating_point T,
            preconditioner<T>   P>
  [[nodiscard]] iterative_solution<T> conjugate_gradient(const csr_matrix<T>&   a,
                                                         const vector<T>&       b,
                                                         const P&               m,
                                                         const iteration_rules& rules = {},
                                                         const vector<T>*       first = nullptr)
  {
    detail::check_iteration_operands(a, b, rules, first);
    return detail::conjugate_gradient_checked(a, b, m, rules, first);
  }

  //! \brief \ref conjugate_gradient without a preconditioner.
  template <std::floating_point T>
  [[nodiscard]] iterative_solution<T> conjugate_gradient(const csr_matrix<T>&   a,
                                                         const vector<T>&       b,
                                                         const iteration_rules& rules = {},
                                                         const vector<T>*       first = nullptr)
  {
    detail::check_iteration_operands(a, b, rules, first);
    return detail::conjugate_gradient_checked(a, b, detail::identity_preconditioner<T> {}, rules, first);
  }
} // namespace numerical

#endif // NUMERICAL_ITERATIVE_HPP
