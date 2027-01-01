/*!
 * \file krylov.hpp
 * \brief The basis a Krylov method builds, a vector after the other: what orthogonalises the next against it, and turns it at a restart.
 */
#ifndef NUMERICAL_KRYLOV_HPP
#define NUMERICAL_KRYLOV_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>

#include "buffer.hpp"
#include "concepts.hpp"
#include "factorizations.hpp"
#include "gemm.hpp"
#include "matrix.hpp"
#include "parallel.hpp"
#include "simd.hpp"

namespace numerical::detail {

  /*!
   * \brief Up to a given number of vectors of one length, the rows of one array. Sums along the vectors go by blocks of fixed
   *        length, added in their order: the same bits on any number of threads.
   * \tparam T A real or complex floating type.
   */
  template <typename T>
  class krylov_basis
  {
  public:

    //! \brief The lengths of a vector before and after \ref clear.
    struct lengths
    {
      double before {0.0}; //!< Of the vector given.
      double after  {0.0}; //!< Of what is left of it.
    };

    //! \brief Room for \p capacity vectors of \p length elements.
    krylov_basis(std::size_t capacity,
                 std::size_t length)
      : capacity_ {capacity}, length_ {length}, elements_(detail::checked_mul(capacity, length))
    {}

    //! \brief The number of vectors.
    [[nodiscard]] std::size_t size() const noexcept
    {
      return size_;
    }

    //! \brief The elements of each vector.
    [[nodiscard]] std::size_t length() const noexcept
    {
      return length_;
    }

    //! \brief Vector \p i.
    [[nodiscard]] std::span<const T> operator[](std::size_t i) const
    {
      return std::span<const T>(elements_).subspan(i * length_, length_);
    }

    //! \brief Adds `scale · x`. \throws dimension_error If there is no room, or \p x has another length.
    void add(std::span<const T> x,
             double             scale)
    {
      if (size_ == capacity_) {
        throw dimension_error("krylov: the basis is full");
      }
      fits(x.size());
      const auto by {static_cast<magnitude_t<T>>(scale)};
      std::transform(x.begin(), x.end(), row(size_), [by](const T& v) { return v * by; });
      ++size_;
    }

    //! \brief The inner product of each vector, conjugated, with \p x. \throws dimension_error If \p x has another length.
    [[nodiscard]] buffer<T> components(std::span<const T> x) const
    {
      fits(x.size());
      buffer<T> partial(blocks() * size_);
      each_block(1, [&](std::size_t b, std::size_t first, std::size_t count) { dots(first, count, x.data() + first, partial.data() + (b * size_)); });
      return summed(partial);
    }

    //! \brief Takes from \p x the combination of the vectors by \p by. \throws dimension_error If a length differs.
    void subtract(std::span<const T> by,
                  std::span<T>       x) const
    {
      fits(x.size());
      if (by.size() != size_) {
        throw dimension_error("krylov: as many factors as vectors");
      }
      each_block(1, [&](std::size_t /*b*/, std::size_t first, std::size_t count) {
                   subtract_products(x.data() + first, by.data(), elements_.data() + first, length_, size_, count);
                 });
    }

    /*!
     * \brief Takes from \p x its components along the vectors, orthonormal, then those left by the rounding; \p along receives the sums
     *        of the two. \throws dimension_error If a length differs.
     */
    lengths clear(std::span<T> x,
                  std::span<T> along) const
    {
      if (along.size() != size_) {
        throw dimension_error("krylov: as many components as vectors");
      }
      fits(x.size());
      buffer<double>  squares(blocks());
      buffer<T>       partial(blocks() * size_);
      const auto      total    {[&] { return std::sqrt(std::accumulate(squares.begin(), squares.end(), 0.0)); }};
      lengths         found;
      each_block(1, [&](std::size_t b, std::size_t first, std::size_t count) {
                   squares[b] = square(x.data() + first, count);
                   dots(first, count, x.data() + first, partial.data() + (b * size_));
                 });
      found.before = total();
      const buffer<T> once {summed(partial)};
      each_block(2, [&](std::size_t b, std::size_t first, std::size_t count) {
                   subtract_products(x.data() + first, once.data(), elements_.data() + first, length_, size_, count);
                   dots(first, count, x.data() + first, partial.data() + (b * size_));
                 });
      const buffer<T> again {summed(partial)};
      each_block(1, [&](std::size_t b, std::size_t first, std::size_t count) {
                   subtract_products(x.data() + first, again.data(), elements_.data() + first, length_, size_, count);
                   squares[b] = square(x.data() + first, count);
                 });
      found.after = total();
      std::transform(once.begin(), once.end(), again.begin(), along.begin(), std::plus<> {});
      return found;
    }

    //! \brief The \p rows combinations of the first \p across vectors by \p by, row after row, into \p out, \ref length apart.
    //! \throws dimension_error If there are fewer vectors.
    void combine(const T*    by,
                 std::size_t rows,
                 std::size_t across,
                 T*          out) const
    {
      held(across);
      gemm(rows, length_, across, by, across, elements_.data(), length_, out, length_, c_start::zero);
    }

    /*!
     * \brief Puts \p rows combinations of the first \p across vectors by \p by, row after row, in the place of all, and after them the
     *        vector that was at \p across, if there is one. \throws dimension_error If there are fewer vectors than \p across, or fewer
     *        of those than \p rows.
     */
    void turn(const T*    by,
              std::size_t rows,
              std::size_t across)
    {
      held(across);
      if (rows > across) {
        throw dimension_error("krylov: more combinations than vectors combined");
      }
      each_block(rows, [&](std::size_t /*b*/, std::size_t first, std::size_t count) {
                   buffer<T> turned(rows * count);
                   gemm(rows, count, across, by, across, elements_.data() + first, length_, turned.data(), count, c_start::zero);
                   for (std::size_t r {0}; r < rows; ++r) {
                     std::copy_n(turned.data() + (r * count), count, row(r) + first);
                   }
                 });
      const bool more {across < size_};
      if (more && rows != across) {
        std::copy_n(row(across), length_, row(rows));
      }
      size_ = rows + (more ? 1U : 0U);
    }

  private:

    static constexpr std::size_t block_length {512}; //!< The elements of a block: twenty vectors of them fit the caches near a core.

    [[nodiscard]] T* row(std::size_t i)
    {
      return elements_.data() + (i * length_);
    }

    [[nodiscard]] std::size_t blocks() const noexcept
    {
      return (length_ + block_length - 1) / block_length;
    }

    void fits(std::size_t count) const
    {
      if (count != length_) {
        throw dimension_error("krylov: a vector of another length");
      }
    }

    void held(std::size_t count) const
    {
      if (count > size_) {
        throw dimension_error("krylov: more vectors than the basis has");
      }
    }

    //! \brief `body(block, first, count)` for each block, of \p weight products with the vectors.
    template <typename Body>
    void each_block(std::size_t weight,
                    const Body& body) const
    {
      parallel_for(blocks(), weight * block_length * (size_ + 1), [&](std::size_t b) {
                     const std::size_t first {b * block_length};
                     body(b, first, std::min(block_length, length_ - first));
                   });
    }

    //! \brief The sums of \p partial, a row of them for each block.
    [[nodiscard]] buffer<T> summed(const buffer<T>& partial) const
    {
      buffer<T> out(size_, T {});
      for (std::size_t b {0}; b < blocks(); ++b) {
        for (std::size_t i {0}; i < size_; ++i) {
          out[i] += partial[(b * size_) + i];
        }
      }
      return out;
    }

    //! \brief The inner products of the vectors, conjugated, with \p x on \p count elements from \p first.
    void dots(std::size_t first,
              std::size_t count,
              const T*    x,
              T*          out) const
    {
      row_dots(elements_.data() + first, length_, size_, x, count, out);
    }

    //! \brief The same of complex numbers.
    void dots(std::size_t first,
              std::size_t count,
              const T*    x,
              T*          out) const
    requires split_complex<T>
    {
      std::array<T, block_length> conjugate {};
      std::transform(x, x + count, conjugate.begin(), [](const T& v) { return std::conj(v); });
      row_dots(elements_.data() + first, length_, size_, conjugate.data(), count, out);
      std::transform(out, out + size_, out, [](const T& v) { return std::conj(v); });
    }

    //! \brief The sum of the squares of \p count numbers.
    [[nodiscard]] static double square(const T*    x,
                                       std::size_t count)
    {
      return static_cast<double>(dot_product(x, x, count));
    }

    //! \brief The sum of the squared magnitudes of \p count complex numbers.
    [[nodiscard]] static double square(const T*    x,
                                       std::size_t count)
    requires split_complex<T>
    {
      return static_cast<double>(conjugate_dot_product(x, x, count).real());
    }

    std::size_t capacity_;
    std::size_t length_;
    std::size_t size_ {0};
    buffer<T>   elements_;
  };
} // namespace numerical::detail

#endif // NUMERICAL_KRYLOV_HPP
