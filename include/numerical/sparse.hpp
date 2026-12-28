/*!
 * \file sparse.hpp
 * \brief Sparse matrices by compressed rows (CSR): built from triplets or from the three arrays, transposed, multiplied
 *        by vectors, dense matrices and one another, combined element by element, their rows selected.
 *
 * Each matrix is canonical: the columns of a row strictly increasing, no position twice. A zero given is kept; a zero an
 * operation gives is not.
 */
#ifndef NUMERICAL_SPARSE_HPP
#define NUMERICAL_SPARSE_HPP

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "buffer.hpp"
#include "matrix.hpp"
#include "parallel.hpp"
#include "simd.hpp"
#include "tensor_ops.hpp"
#include "vector.hpp"

namespace numerical {

  //! \brief The element-by-element operations of two sparse matrices (\ref csr_matrix::combined).
  enum class sparse_operation
  {
    plus,     //!< `a + b`.
    minus,    //!< `a - b`.
    times,    //!< `a · b`.
    maximum,  //!< The greater of `a` and `b`, a NaN of either.
    minimum,  //!< The lesser of `a` and `b`, a NaN of either.
    unequal,  //!< 1 where `a != b`.
    less,     //!< 1 where `a < b`.
    greater,  //!< 1 where `a > b`.
  };

  namespace detail {

    //! \brief The three arrays of a matrix by compressed rows.
    template <typename T>
    struct csr_arrays
    {
      buffer<std::int64_t> offsets; //!< Where each row starts, and the last one ends.
      buffer<std::int64_t> columns; //!< The column of each element, row after row.
      buffer<T>            values;  //!< Each element.
    };

    //! \brief A canonical matrix by compressed rows, read where its arrays lie.
    template <typename T>
    struct csr_view
    {
      std::size_t         rows;    //!< The number of rows.
      std::size_t         cols;    //!< The number of columns.
      const std::int64_t* offsets; //!< Where each row starts, `rows + 1` of them.
      const std::int64_t* columns; //!< The column of each element.
      const T*            values;  //!< Each element.

      //! \brief The number of elements stored.
      [[nodiscard]] std::size_t stored() const noexcept
      {
        return static_cast<std::size_t>(offsets[rows]);
      }

      //! \brief Where row \p i starts, or for `i = rows` the last one ends.
      [[nodiscard]] std::size_t start(std::size_t i) const noexcept
      {
        return static_cast<std::size_t>(offsets[i]);
      }

      //! \brief The column of element \p k.
      [[nodiscard]] std::size_t column(std::size_t k) const noexcept
      {
        return static_cast<std::size_t>(columns[k]);
      }
    };

    //! \brief `a · b`: a complex number's parts by the plain formula, an integer wrapped.
    template <typename T>
    [[nodiscard]] T sparse_product(const T& a,
                                   const T& b) noexcept
    {
      return typename arithmetic<T>::multiplies {}(a, b);
    }

    //! \brief `a · b` of two complex numbers, by the plain formula.
    template <split_complex T>
    [[nodiscard]] T sparse_product(const T& a,
                                   const T& b) noexcept
    {
      return rounded_product(a, b);
    }

    //! \brief `a + b`, an integer wrapped.
    template <typename T>
    [[nodiscard]] T sparse_sum(const T& a,
                               const T& b) noexcept
    {
      return typename arithmetic<T>::plus {}(a, b);
    }

    //! \brief Whether `a < b`.
    template <typename T>
    [[nodiscard]] bool sparse_less(const T& a,
                                   const T& b) noexcept
    {
      return a < b;
    }

    //! \brief Whether `a < b` of two complex numbers, by their real parts, then their imaginary ones, as NumPy orders them.
    template <split_complex T>
    [[nodiscard]] bool sparse_less(const T& a,
                                   const T& b) noexcept
    {
      return a.real() < b.real() || (a.real() == b.real() && a.imag() < b.imag());
    }

    //! \brief The one of \p a and \p b the comparison \p second takes, or the one that is a NaN, \p a first.
    template <typename T>
    [[nodiscard]] T sparse_extreme(const T& a,
                                   const T& b,
                                   bool     second) noexcept
    {
      if (a != a) { // NOLINT(misc-redundant-expression): a NaN alone differs from itself
        return a;
      }
      return second || b != b ? b : a; // NOLINT(misc-redundant-expression): as above
    }

    //! \brief `a op b`, a comparison's as 1 or 0.
    template <typename T>
    [[nodiscard]] T sparse_combined(sparse_operation operation,
                                    const T&         a,
                                    const T&         b) noexcept
    {
      switch (operation) {
        case sparse_operation::plus:
          return sparse_sum(a, b);
        case sparse_operation::minus:
          return typename arithmetic<T>::minus {}(a, b);
        case sparse_operation::times:
          return sparse_product(a, b);
        case sparse_operation::maximum:
          return sparse_extreme(a, b, sparse_less(a, b));
        case sparse_operation::minimum:
          return sparse_extreme(a, b, sparse_less(b, a));
        case sparse_operation::unequal:
          return a != b ? T(1) : T(0);
        case sparse_operation::less:
          return sparse_less(a, b) ? T(1) : T(0);
        default:
          return sparse_less(b, a) ? T(1) : T(0);
      }
    }

    //! \brief The rows a thread takes at a time.
    inline constexpr std::size_t sparse_block {256};

    /*!
     * \brief Puts the rows of \p a in order, each by its columns, the elements of one position summed in the order they
     *        came; a row already in order is not touched.
     */
    template <typename T>
    void make_canonical(csr_arrays<T>& a)
    {
      std::vector<std::pair<std::int64_t, T>> row;
      std::size_t                             kept  {0};
      std::size_t                             begin {0};
      for (std::size_t i {0}; i + 1 < a.offsets.size(); ++i) {
        const auto end     {static_cast<std::size_t>(a.offsets[i + 1])};
        const bool ordered {std::is_sorted(a.columns.begin() + static_cast<std::ptrdiff_t>(begin), a.columns.begin() + static_cast<std::ptrdiff_t>(end))};
        if (!ordered) {
          row.clear();
          for (std::size_t k {begin}; k < end; ++k) {
            row.emplace_back(a.columns[k], a.values[k]);
          }
          std::stable_sort(row.begin(), row.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
          for (std::size_t k {begin}; k < end; ++k) {
            a.columns[k] = row[k - begin].first;
            a.values[k]  = row[k - begin].second;
          }
        }
        const std::size_t first {kept};
        for (std::size_t k {begin}; k < end; ++k) {
          if (kept > first && a.columns[kept - 1] == a.columns[k]) {
            a.values[kept - 1] = sparse_sum(a.values[kept - 1], a.values[k]);
          }
          else {
            a.columns[kept] = a.columns[k];
            a.values[kept]  = a.values[k];
            ++kept;
          }
        }
        begin            = end;
        a.offsets[i + 1] = static_cast<std::int64_t>(kept);
      }
      a.columns.resize(kept);
      a.values.resize(kept);
    }

    //! \brief Refuses an index of \p indices outside `[0, extent)`. \throws dimension_error Naming \p what.
    inline void check_sparse_indices(std::span<const std::int64_t> indices,
                                     std::size_t                   extent,
                                     const char*                   what)
    {
      if (std::any_of(indices.begin(), indices.end(), [extent](std::int64_t k) { return static_cast<std::uint64_t>(k) >= extent; })) {
        throw dimension_error(what);
      }
    }

    //! \brief The matrix of `rows × cols` whose elements are \p values at (\p row, \p column), those of one position summed.
    //!        \throws dimension_error If the three differ in length or an index is outside the shape.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_from_triplets(std::size_t                   rows,
                                                  std::size_t                   cols,
                                                  std::span<const std::int64_t> row,
                                                  std::span<const std::int64_t> column,
                                                  std::span<const T>            values)
    {
      if (row.size() != values.size() || column.size() != values.size()) {
        throw dimension_error("sparse: the row, column and data arrays differ in length");
      }
      if (std::cmp_greater_equal(std::max(rows, cols), std::numeric_limits<std::int64_t>::max())) {
        throw dimension_error("sparse: an extent is past the range of the indices");
      }
      check_sparse_indices(row, rows, "sparse: a row index is outside the shape");
      check_sparse_indices(column, cols, "sparse: a column index is outside the shape");
      csr_arrays<T> out {buffer<std::int64_t>(rows + 1, 0), buffer<std::int64_t>(values.size(), 0), buffer<T>(values.size())};
      for (const std::int64_t i : row) {
        ++out.offsets[static_cast<std::size_t>(i) + 1];
      }
      for (std::size_t i {0}; i < rows; ++i) {
        out.offsets[i + 1] += out.offsets[i];
      }
      buffer<std::int64_t> next(out.offsets.begin(), out.offsets.end());
      for (std::size_t k {0}; k < values.size(); ++k) {
        const auto place {static_cast<std::size_t>(next[static_cast<std::size_t>(row[k])]++)};
        out.columns[place] = column[k];
        out.values[place]  = values[k];
      }
      make_canonical(out);
      return out;
    }

    //! \brief The canonical arrays of the matrix of `offsets.size() - 1` rows and \p cols columns the three give, in any order;
    //!        what \p columns and \p values hold past the last offset is left out.
    //!        \throws dimension_error If the offsets do not rise from 0 to at most the number of elements, or a column is outside the
    //!                shape.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_from_arrays(std::size_t                   cols,
                                                std::span<const std::int64_t> offsets,
                                                std::span<const std::int64_t> columns,
                                                std::span<const T>            values)
    {
      if (columns.size() != values.size()) {
        throw dimension_error("sparse: the indices and data arrays differ in length");
      }
      if (offsets.empty() || offsets.front() != 0 || !std::is_sorted(offsets.begin(), offsets.end())
          || static_cast<std::uint64_t>(offsets.back()) > values.size()) {
        throw dimension_error("sparse: the index pointer must rise from 0 to the number of elements");
      }
      columns = columns.first(static_cast<std::size_t>(offsets.back()));
      values  = values.first(columns.size());
      check_sparse_indices(columns, cols, "sparse: an index is outside the shape");
      csr_arrays<T> out {buffer<std::int64_t>(offsets.begin(), offsets.end()), buffer<std::int64_t>(columns.begin(), columns.end()),
                         buffer<T>(values.begin(), values.end())};
      make_canonical(out);
      return out;
    }

    //! \brief The transpose of \p a: its columns' elements, row after row.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_transposed(const csr_view<T>& a)
    {
      const std::size_t stored {a.stored()};
      csr_arrays<T>     out    {buffer<std::int64_t>(a.cols + 1, 0), buffer<std::int64_t>(stored, 0), buffer<T>(stored)};
      for (std::size_t k {0}; k < stored; ++k) {
        ++out.offsets[a.column(k) + 1];
      }
      for (std::size_t j {0}; j < a.cols; ++j) {
        out.offsets[j + 1] += out.offsets[j];
      }
      buffer<std::int64_t> next(out.offsets.begin(), out.offsets.end());
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          const auto place {static_cast<std::size_t>(next[a.column(k)]++)};
          out.columns[place] = static_cast<std::int64_t>(i);
          out.values[place]  = a.values[k];
        }
      }
      return out;
    }

    /*!
     * \brief `y = A X`, \p x of \p width columns row after row (1 for a vector): each row's sum in the order of its elements,
     *        so the same bits whatever the threads the rows are shared among.
     */
    template <typename T>
    void csr_times(const csr_view<T>& a,
                   const T*           x,
                   std::size_t        width,
                   T*                 y)
    {
      const std::size_t blocks {(a.rows + sparse_block - 1) / sparse_block};
      parallel_for(blocks, (memory_element_weight * width * a.stored() / std::max<std::size_t>(blocks, 1)) + 1, [&](std::size_t block) {
                     const std::size_t last {std::min(a.rows, (block + 1) * sparse_block)};
                     for (std::size_t i {block * sparse_block}; i < last; ++i) {
                       if (width == 1) {
                         T sum {};
                         for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
                           sum = sparse_sum(sum, sparse_product(a.values[k], x[a.column(k)]));
                         }
                         y[i] = sum;
                         continue;
                       }
                       T* const row {y + (i * width)};
                       std::fill_n(row, width, T {});
                       for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
                         const T        value {a.values[k]};
                         const T* const from  {x + (a.column(k) * width)};
                         for (std::size_t j {0}; j < width; ++j) {
                           row[j] = sparse_sum(row[j], sparse_product(value, from[j]));
                         }
                       }
                     }
                   });
    }

    //! \brief `y = Aᵀ X`, \p x of \p width columns row after row: \p a's elements in their order, on one thread.
    template <typename T>
    void csr_transposed_times(const csr_view<T>& a,
                              const T*           x,
                              std::size_t        width,
                              T*                 y)
    {
      std::fill_n(y, a.cols * width, T {});
      for (std::size_t i {0}; i < a.rows; ++i) {
        const T* const from {x + (i * width)};
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          const T  value {a.values[k]};
          T* const to    {y + (a.column(k) * width)};
          for (std::size_t j {0}; j < width; ++j) {
            to[j] = sparse_sum(to[j], sparse_product(value, from[j]));
          }
        }
      }
    }

    //! \brief One matrix's arrays from those of its \p blocks of rows, \p rows in all, each block's offsets the lengths of its rows.
    template <typename T>
    [[nodiscard]] csr_arrays<T> joined_rows(const std::vector<csr_arrays<T>>& blocks,
                                            std::size_t                       rows)
    {
      std::size_t stored {0};
      for (const csr_arrays<T>& block : blocks) {
        stored += block.values.size();
      }
      csr_arrays<T> out {buffer<std::int64_t>(1, 0), {}, {}};
      out.offsets.reserve(rows + 1);
      out.columns.reserve(stored);
      out.values.reserve(stored);
      for (const csr_arrays<T>& block : blocks) {
        for (const std::int64_t length : block.offsets) {
          out.offsets.push_back(out.offsets.back() + length);
        }
        out.columns.insert(out.columns.end(), block.columns.begin(), block.columns.end());
        out.values.insert(out.values.end(), block.values.begin(), block.values.end());
      }
      return out;
    }

    /*!
     * \brief The product of two sparse matrices, row by row (Gustavson): each element summed in the order of \p a's row, a sum
     *        of zero left out. The rows are shared among the threads, each block with a row of \p b's columns of its own.
     */
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_product(const csr_view<T>& a,
                                            const csr_view<T>& b)
    {
      std::size_t work {0};
      for (std::size_t k {0}; k < a.stored(); ++k) {
        work += b.start(a.column(k) + 1) - b.start(a.column(k));
      }
      const std::size_t          most   {std::max<std::size_t>(1, (work * memory_element_weight) / (b.cols + 1))}; // blocks whose rows of columns the work pays for
      const std::size_t          blocks {std::min({4 * max_threads(), most, std::max<std::size_t>(1, (a.rows + sparse_block - 1) / sparse_block)})};
      const std::size_t          height {std::max<std::size_t>(1, (a.rows + blocks - 1) / blocks)};
      std::vector<csr_arrays<T>> found(blocks);
      parallel_for(blocks, (4 * memory_element_weight * work / blocks) + 1, [&](std::size_t block) {
                     csr_arrays<T>&           out {found[block]};
                     std::vector<std::size_t> seen(b.cols, 0); // the row, from 1, that last touched each column
                     buffer<T>                sums(b.cols);
                     std::vector<std::size_t> touched;
                     const std::size_t        last {std::min(a.rows, (block + 1) * height)};
                     for (std::size_t i {block * height}; i < last; ++i) {
                       touched.clear();
                       for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
                         const std::size_t row {a.column(k)};
                         for (std::size_t m {b.start(row)}; m < b.start(row + 1); ++m) {
                           const std::size_t j       {b.column(m)};
                           const T           product {sparse_product(a.values[k], b.values[m])};
                           if (seen[j] != i + 1) {
                             seen[j] = i + 1;
                             sums[j] = product;
                             touched.push_back(j);
                           }
                           else {
                             sums[j] = sparse_sum(sums[j], product);
                           }
                         }
                       }
                       std::sort(touched.begin(), touched.end());
                       const std::size_t before {out.values.size()};
                       for (const std::size_t j : touched) {
                         if (sums[j] != T {}) {
                           out.columns.push_back(static_cast<std::int64_t>(j));
                           out.values.push_back(sums[j]);
                         }
                       }
                       out.offsets.push_back(static_cast<std::int64_t>(out.values.size() - before));
                     }
                   });
      return joined_rows(found, a.rows);
    }

    //! \brief `a op b` element by element, over the positions of either, a zero standing for one not stored; a result of zero
    //!        left out.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_combined(sparse_operation   operation,
                                             const csr_view<T>& a,
                                             const csr_view<T>& b)
    {
      csr_arrays<T>     out  {buffer<std::int64_t>(1, 0), {}, {}};
      const std::size_t most {operation == sparse_operation::times ? std::min(a.stored(), b.stored()) : a.stored() + b.stored()};
      out.offsets.reserve(a.rows + 1);
      out.columns.reserve(most);
      out.values.reserve(most);
      const auto keep {[&](std::size_t column, const T& value) {
                         if (value != T {}) {
                           out.columns.push_back(static_cast<std::int64_t>(column));
                           out.values.push_back(value);
                         }
                       }};
      for (std::size_t i {0}; i < a.rows; ++i) {
        std::size_t p {a.start(i)};
        std::size_t q {b.start(i)};
        while (p < a.start(i + 1) || q < b.start(i + 1)) {
          const std::size_t left   {p < a.start(i + 1) ? a.column(p) : a.cols};
          const std::size_t right  {q < b.start(i + 1) ? b.column(q) : a.cols};
          const std::size_t column {std::min(left, right)};
          const T           x      {left == column ? a.values[p++] : T {}};
          const T           y      {right == column ? b.values[q++] : T {}};
          keep(column, sparse_combined(operation, x, y));
        }
        out.offsets.push_back(static_cast<std::int64_t>(out.values.size()));
      }
      return out;
    }

    //! \brief The rows \p rows of \p a, in that order, any of them more than once. \throws dimension_error For one it has not.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_selected(const csr_view<T>&            a,
                                             std::span<const std::int64_t> rows)
    {
      check_sparse_indices(rows, a.rows, "sparse: a row index is outside the shape");
      csr_arrays<T> out {buffer<std::int64_t>(1, 0), {}, {}};
      out.offsets.reserve(rows.size() + 1);
      for (const std::int64_t row : rows) {
        const auto i {static_cast<std::size_t>(row)};
        out.offsets.push_back(out.offsets.back() + (a.offsets[i + 1] - a.offsets[i]));
      }
      out.columns.reserve(static_cast<std::size_t>(out.offsets.back()));
      out.values.reserve(static_cast<std::size_t>(out.offsets.back()));
      for (const std::int64_t row : rows) {
        const auto i {static_cast<std::size_t>(row)};
        out.columns.insert(out.columns.end(), a.columns + a.start(i), a.columns + a.start(i + 1));
        out.values.insert(out.values.end(), a.values + a.start(i), a.values + a.start(i + 1));
      }
      return out;
    }

    //! \brief The element of \p a at each (\p row, \p column), zero where none is stored. \throws dimension_error For a position
    //!        outside the shape.
    template <typename T>
    [[nodiscard]] buffer<T> csr_sampled(const csr_view<T>&            a,
                                        std::span<const std::int64_t> row,
                                        std::span<const std::int64_t> column)
    {
      if (row.size() != column.size()) {
        throw dimension_error("sparse: the row and column indices differ in length");
      }
      check_sparse_indices(row, a.rows, "sparse: a row index is outside the shape");
      check_sparse_indices(column, a.cols, "sparse: a column index is outside the shape");
      buffer<T> out(row.size(), T {});
      for (std::size_t k {0}; k < row.size(); ++k) {
        const auto                i     {static_cast<std::size_t>(row[k])};
        const std::int64_t* const end   {a.columns + a.start(i + 1)};
        const std::int64_t* const found {std::lower_bound(a.columns + a.start(i), end, column[k])};
        if (found != end && *found == column[k]) {
          out[k] = a.values[found - a.columns];
        }
      }
      return out;
    }

    //! \brief The extreme of each row and the first column that holds it.
    template <typename T>
    struct row_extremes
    {
      buffer<T>            values;  //!< The extremes.
      buffer<std::int64_t> columns; //!< Their columns.
    };

    /*!
     * \brief The greatest element of each row (\p largest) or the least, and the first column that holds it: of its stored
     *        elements and, unless \p stored_only, the zeros between them. A NaN is an extreme, the first of a row its place,
     *        or with \p skip_nan none beside a number. A row without an element answers zero, at column 0.
     */
    template <typename T>
    [[nodiscard]] row_extremes<T> csr_extremes(const csr_view<T>& a,
                                               bool               largest,
                                               bool               stored_only,
                                               bool               skip_nan)
    {
      row_extremes<T> out {buffer<T>(a.rows, T {}), buffer<std::int64_t>(a.rows, 0)};
      for (std::size_t i {0}; i < a.rows; ++i) {
        bool         found {false};
        T            best  {};
        std::int64_t place {0};
        const auto   offer {[&](const T& value, std::size_t column) {
                              const bool is_nan {value != value}; // NOLINT(misc-redundant-expression): a NaN alone differs from itself
                              const bool had    {best != best};   // NOLINT(misc-redundant-expression): as above
                              bool       better {largest ? sparse_less(best, value) : sparse_less(value, best)};
                              if (is_nan || had) {
                                better = skip_nan ? !is_nan : !had;
                              }
                              if (!found || better) {
                                found = true;
                                best  = value;
                                place = static_cast<std::int64_t>(column);
                              }
                            }};
        std::size_t next {0}; // the first column no element was seen in yet
        bool        zero {stored_only};
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          if (!zero && a.column(k) > next) {
            offer(T {}, next);
            zero = true;
          }
          offer(a.values[k], a.column(k));
          next = a.column(k) + 1;
        }
        if (!zero && next < a.cols) {
          offer(T {}, next);
        }
        out.values[i]  = best;
        out.columns[i] = place;
      }
      return out;
    }

    //! \brief The elements of \p a in full, row after row.
    template <typename T>
    [[nodiscard]] buffer<T> csr_dense(const csr_view<T>& a)
    {
      buffer<T> out(checked_mul(a.rows, a.cols), T {});
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          out[(i * a.cols) + a.column(k)] = a.values[k];
        }
      }
      return out;
    }
  } // namespace detail

  /*!
   * \brief A sparse matrix by compressed rows, canonical: the columns of each row strictly increasing. Immutable.
   *
   * \code
   * const auto a = numerical::csr_matrix<double>::from_triplets(2, 3, {0, 1, 1}, {2, 0, 2}, {1.0, 2.0, 3.0});
   * const auto y = a * numerical::vector<double> {1.0, 1.0, 1.0}; // {1, 5}
   * \endcode
   *
   * \tparam T The element type: a real or complex floating type, or a signed integer (whose sums and products wrap).
   */
  template <typename T>
  class csr_matrix
  {
  public:

    /*!
     * \brief The matrix whose elements are \p values at (\p row, \p column), in any order, those of one position summed.
     * \throws dimension_error If the three differ in length or an index is outside the shape.
     */
    [[nodiscard]] static csr_matrix from_triplets(std::size_t                      rows,
                                                  std::size_t                      cols,
                                                  const std::vector<std::int64_t>& row,
                                                  const std::vector<std::int64_t>& column,
                                                  const std::vector<T>&            values)
    {
      return {rows, cols, detail::csr_from_triplets<T>(rows, cols, row, column, values)};
    }

    /*!
     * \brief The matrix of \p cols columns by its three arrays, a row's columns in any order, those of one position summed.
     * \param[in] cols    The number of columns.
     * \param[in] offsets Where each row starts among the elements, and the last one ends.
     * \param[in] columns The column of each element.
     * \param[in] values  The elements.
     * \throws dimension_error If \p offsets does not rise from 0 to the number of elements, or a column is outside the shape.
     */
    [[nodiscard]] static csr_matrix from_arrays(std::size_t                      cols,
                                                const std::vector<std::int64_t>& offsets,
                                                const std::vector<std::int64_t>& columns,
                                                const std::vector<T>&            values)
    {
      detail::csr_arrays<T> arrays {detail::csr_from_arrays<T>(cols, offsets, columns, values)};
      return {offsets.size() - 1, cols, std::move(arrays)};
    }

    //! \brief The elements of \p dense that are not zero.
    [[nodiscard]] static csr_matrix from_dense(const matrix<T>& dense)
    {
      detail::csr_arrays<T> arrays {buffer<std::int64_t>(1, 0), {}, {}};
      for (std::size_t i {0}; i < dense.rows(); ++i) {
        for (std::size_t j {0}; j < dense.cols(); ++j) {
          if (dense(i, j) != T {}) {
            arrays.columns.push_back(static_cast<std::int64_t>(j));
            arrays.values.push_back(dense(i, j));
          }
        }
        arrays.offsets.push_back(static_cast<std::int64_t>(arrays.values.size()));
      }
      return {dense.rows(), dense.cols(), std::move(arrays)};
    }

    //! \brief The number of rows.
    [[nodiscard]] std::size_t rows() const noexcept
    {
      return rows_;
    }

    //! \brief The number of columns.
    [[nodiscard]] std::size_t cols() const noexcept
    {
      return cols_;
    }

    //! \brief The number of elements stored.
    [[nodiscard]] std::size_t stored() const noexcept
    {
      return arrays_.values.size();
    }

    //! \brief Where each row starts among the elements, and the last one ends.
    [[nodiscard]] const buffer<std::int64_t>& offsets() const noexcept
    {
      return arrays_.offsets;
    }

    //! \brief The column of each element, row after row.
    [[nodiscard]] const buffer<std::int64_t>& columns() const noexcept
    {
      return arrays_.columns;
    }

    //! \brief The elements, row after row.
    [[nodiscard]] const buffer<T>& values() const noexcept
    {
      return arrays_.values;
    }

    //! \brief The element at (\p i, \p j), zero where none is stored. \throws dimension_error Outside the shape.
    [[nodiscard]] T at(std::size_t i,
                       std::size_t j) const
    {
      const std::int64_t row    {static_cast<std::int64_t>(i)};
      const std::int64_t column {static_cast<std::int64_t>(j)};
      return detail::csr_sampled<T>(view(), {&row, 1}, {&column, 1}).front();
    }

    //! \brief The transpose.
    [[nodiscard]] csr_matrix transposed() const
    {
      return {cols_, rows_, detail::csr_transposed(view())};
    }

    //! \brief The rows \p rows, in that order. \throws dimension_error For one the matrix has not.
    [[nodiscard]] csr_matrix selected(const std::vector<std::int64_t>& rows) const
    {
      return {rows.size(), cols_, detail::csr_selected<T>(view(), rows)};
    }

    /*!
     * \brief `this op other` element by element, a zero standing for an element not stored, a result of zero left out.
     * \throws dimension_error If the shapes differ.
     */
    [[nodiscard]] csr_matrix combined(sparse_operation  operation,
                                      const csr_matrix& other) const
    {
      if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw dimension_error("sparse: the shapes differ");
      }
      return {rows_, cols_, detail::csr_combined(operation, view(), other.view())};
    }

    //! \brief The matrix in full.
    [[nodiscard]] matrix<T> dense() const
    {
      return matrix<T>(rows_, cols_, detail::csr_dense(view()));
    }

    //! \brief The product with a vector. \throws dimension_error If its size is not \ref cols.
    [[nodiscard]] friend vector<T> operator*(const csr_matrix& a,
                                             const vector<T>&  x)
    {
      if (x.size() != a.cols_) {
        throw dimension_error("sparse: the matrix's columns do not match the vector's size");
      }
      buffer<T> y(a.rows_);
      detail::csr_times(a.view(), std::to_address(x.begin()), 1, y.data());
      return vector<T>(std::move(y));
    }

    //! \brief The product with a dense matrix. \throws dimension_error If its rows are not \ref cols.
    [[nodiscard]] friend matrix<T> operator*(const csr_matrix& a,
                                             const matrix<T>&  x)
    {
      if (x.rows() != a.cols_) {
        throw dimension_error("sparse: the matrix's columns do not match the other's rows");
      }
      buffer<T> y(detail::checked_mul(a.rows_, x.cols()));
      detail::csr_times(a.view(), std::to_address(x.begin()), x.cols(), y.data());
      return matrix<T>(a.rows_, x.cols(), std::move(y));
    }

    //! \brief The product of two sparse matrices. \throws dimension_error If the inner extents differ.
    [[nodiscard]] friend csr_matrix operator*(const csr_matrix& a,
                                              const csr_matrix& b)
    {
      if (a.cols_ != b.rows_) {
        throw dimension_error("sparse: the matrix's columns do not match the other's rows");
      }
      return {a.rows_, b.cols_, detail::csr_product(a.view(), b.view())};
    }

    //! \brief The sum. \throws dimension_error If the shapes differ.
    [[nodiscard]] friend csr_matrix operator+(const csr_matrix& a,
                                              const csr_matrix& b)
    {
      return a.combined(sparse_operation::plus, b);
    }

    //! \brief The difference. \throws dimension_error If the shapes differ.
    [[nodiscard]] friend csr_matrix operator-(const csr_matrix& a,
                                              const csr_matrix& b)
    {
      return a.combined(sparse_operation::minus, b);
    }

  private:

    csr_matrix(std::size_t           rows,
               std::size_t           cols,
               detail::csr_arrays<T> arrays)
      : rows_ {rows}, cols_ {cols}, arrays_ {std::move(arrays)}
    {}

    //! \brief The arrays, read where they lie.
    [[nodiscard]] detail::csr_view<T> view() const noexcept
    {
      return {rows_, cols_, arrays_.offsets.data(), arrays_.columns.data(), arrays_.values.data()};
    }

    std::size_t           rows_;
    std::size_t           cols_;
    detail::csr_arrays<T> arrays_;
  };
} // namespace numerical

#endif // NUMERICAL_SPARSE_HPP
