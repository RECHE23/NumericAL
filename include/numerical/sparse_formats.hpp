/*!
 * \file sparse_formats.hpp
 * \brief Sparse matrices by diagonals and by blocks of compressed rows: their products with vectors and matrices, and the ways from
 *        and to compressed rows.
 */
#ifndef NUMERICAL_SPARSE_FORMATS_HPP
#define NUMERICAL_SPARSE_FORMATS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "buffer.hpp"
#include "sparse.hpp"

namespace numerical {

  namespace detail {

    //! \brief A matrix by diagonals, read where its arrays lie: the element of column `j` on diagonal `offsets[d]` is
    //!        `values[d * width + j]`, those outside the matrix never read.
    template <typename T>
    struct dia_view
    {
      std::size_t                   rows    {0};       //!< The number of rows.
      std::size_t                   cols    {0};       //!< The number of columns.
      std::span<const std::int64_t> offsets {};        //!< The place of each diagonal, 0 the main one, above it positive.
      std::size_t                   width   {0};       //!< The columns stored of each diagonal.
      const T*                      values  {nullptr}; //!< The diagonals, one after the other.

      //! \brief Whether no element of diagonal \p d is in the matrix: its offset is then used in no sum, which it could overflow.
      [[nodiscard]] bool outside(std::size_t d) const
      {
        return offsets[d] <= -static_cast<std::int64_t>(rows) || offsets[d] >= static_cast<std::int64_t>(cols);
      }

      //! \brief The first column of diagonal \p d in the matrix.
      [[nodiscard]] std::int64_t first(std::size_t d) const
      {
        return std::max<std::int64_t>(offsets[d], 0);
      }

      //! \brief One past the last column stored of diagonal \p d, not \ref outside, in the matrix; no more than \ref first where it has none.
      [[nodiscard]] std::int64_t last(std::size_t d) const
      {
        const auto stored {static_cast<std::int64_t>(std::min(width, cols))};
        const auto height {static_cast<std::int64_t>(rows)};
        return offsets[d] >= stored - height ? stored : height + offsets[d];
      }
    };

    //! \brief The diagonals of a matrix.
    template <typename T>
    struct dia_arrays
    {
      buffer<std::int64_t> offsets; //!< The place of each, increasing.
      buffer<T>            values;  //!< Their elements by columns, one diagonal after the other, each of the same width.
    };

    //! \brief `y = A X`, \p x of \p width columns row after row: each row's sum in the order of the diagonals, so the same bits
    //!        whatever the threads the rows are shared among.
    template <typename T>
    void dia_times(const dia_view<T>& a,
                   const T*           x,
                   std::size_t        width,
                   T*                 y)
    {
      constexpr std::size_t height {8 * sparse_block};
      parallel_for((a.rows + height - 1) / height, (memory_element_weight * width * height * a.offsets.size()) + 1, [&](std::size_t block) {
                     const std::size_t top    {block * height};
                     const std::size_t bottom {std::min(a.rows, top + height)};
                     std::fill(y + (top * width), y + (bottom * width), T {});
                     for (std::size_t d {0}; d < a.offsets.size(); ++d) {
                       if (a.outside(d)) {
                         continue;
                       }
                       const std::int64_t offset {a.offsets[d]};
                       const std::int64_t begin  {std::max(a.first(d) - offset, static_cast<std::int64_t>(top))};
                       const std::int64_t end    {std::min(a.last(d) - offset, static_cast<std::int64_t>(bottom))};
                       if (begin >= end) {
                         continue;
                       }
                       const auto     count {static_cast<std::size_t>(end - begin)};
                       const auto     j     {static_cast<std::size_t>(begin + offset)};
                       const T* const held  {a.values + (d * a.width) + j};
                       const T* const from  {x + (j * width)};
                       T* const       to    {y + (static_cast<std::size_t>(begin) * width)};
                       for (std::size_t i {0}; i < count; ++i) {
                         for (std::size_t c {0}; c < width; ++c) {
                           to[(i * width) + c] = sparse_sum(to[(i * width) + c], sparse_product(held[i], from[(i * width) + c]));
                         }
                       }
                     }
                   });
    }

    //! \brief The elements of \p a that are not zero, by compressed rows.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_from_dia(const dia_view<T>& a)
    {
      std::vector<std::size_t> order;
      for (std::size_t d {0}; d < a.offsets.size(); ++d) {
        if (!a.outside(d)) {
          order.push_back(d);
        }
      }
      std::sort(order.begin(), order.end(), [&](std::size_t p, std::size_t q) { return a.offsets[p] < a.offsets[q]; });
      std::size_t most {0};
      for (const std::size_t d : order) {
        most += static_cast<std::size_t>(std::max<std::int64_t>(a.last(d) - a.first(d), 0));
      }
      csr_arrays<T> out {buffer<std::int64_t>(1, 0), buffer<std::int64_t>(most), buffer<T>(most)};
      std::size_t   at  {0};
      out.offsets.reserve(a.rows + 1);
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (const std::size_t d : order) {
          const std::int64_t j {static_cast<std::int64_t>(i) + a.offsets[d]};
          if (j < a.first(d) || j >= a.last(d)) {
            continue;
          }
          const T& value {a.values[(d * a.width) + static_cast<std::size_t>(j)]};
          if (value != T {}) {
            out.columns[at] = j;
            out.values[at]  = value;
            ++at;
          }
        }
        out.offsets.push_back(static_cast<std::int64_t>(at));
      }
      out.columns.resize(at);
      out.values.resize(at);
      return out;
    }

    //! \brief The diagonals of \p a that hold an element, each as wide as the last column with one.
    template <typename T>
    [[nodiscard]] dia_arrays<T> dia_from_csr(const csr_view<T>& a)
    {
      std::vector<std::int64_t> place(a.rows + a.cols, -1); // of diagonal k at k + rows
      std::size_t               width {0};
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          place[a.column(k) + a.rows - i] = 0;
          width                           = std::max(width, a.column(k) + 1);
        }
      }
      dia_arrays<T> out;
      for (std::size_t d {0}; d < place.size(); ++d) {
        if (place[d] == 0) {
          place[d] = static_cast<std::int64_t>(out.offsets.size());
          out.offsets.push_back(static_cast<std::int64_t>(d) - static_cast<std::int64_t>(a.rows));
        }
      }
      out.values.assign(checked_mul(out.offsets.size(), width), T {});
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          out.values[(static_cast<std::size_t>(place[a.column(k) + a.rows - i]) * width) + a.column(k)] = a.values[k];
        }
      }
      return out;
    }

    //! \brief The product of two matrices by diagonals, its diagonals of `b.cols` columns: every one two of theirs meet on.
    template <typename T>
    [[nodiscard]] dia_arrays<T> dia_product(const dia_view<T>& a,
                                            const dia_view<T>& b)
    {
      std::vector<std::int64_t> place(a.rows + b.cols, -1); // of diagonal k at k + rows
      const auto                each {[&](auto&& f) {
                                        for (std::size_t p {0}; p < a.offsets.size(); ++p) {
                                          for (std::size_t q {0}; q < b.offsets.size(); ++q) {
                                            if (a.outside(p) || b.outside(q)) {
                                              continue;
                                            }
                                            // The columns of b whose element meets one of a's.
                                            const std::int64_t begin {std::max(b.first(q), a.first(p) + b.offsets[q])};
                                            const std::int64_t end   {std::min(b.last(q), a.last(p) + b.offsets[q])};
                                            if (begin < end) {
                                              f(p, q, static_cast<std::size_t>(begin), static_cast<std::size_t>(end),
                                                place[static_cast<std::size_t>(a.offsets[p] + b.offsets[q] + static_cast<std::int64_t>(a.rows))]);
                                            }
                                          }
                                        }
                                      }};
      each([](std::size_t, std::size_t, std::size_t, std::size_t, std::int64_t& at) { at = 0; });
      dia_arrays<T> out;
      for (std::size_t d {0}; d < place.size(); ++d) {
        if (place[d] == 0) {
          place[d] = static_cast<std::int64_t>(out.offsets.size());
          out.offsets.push_back(static_cast<std::int64_t>(d) - static_cast<std::int64_t>(a.rows));
        }
      }
      out.values.assign(checked_mul(out.offsets.size(), b.cols), T {});
      each([&](std::size_t p, std::size_t q, std::size_t begin, std::size_t end, const std::int64_t& at) {
             T* const       to    {out.values.data() + (static_cast<std::size_t>(at) * b.cols)};
             const T* const right {b.values + (q * b.width)};
             const T* const left  {a.values + (p * a.width)};
             for (std::size_t j {begin}; j < end; ++j) {
               to[j] = sparse_sum(to[j], sparse_product(left[static_cast<std::size_t>(static_cast<std::int64_t>(j) - b.offsets[q])], right[j]));
             }
           });
      return out;
    }

    //! \brief The extents of a block.
    struct block_shape
    {
      std::size_t rows; //!< Its rows.
      std::size_t cols; //!< Its columns.
    };

    //! \brief How many blocks of \p shape, on their grid, hold an element of \p a.
    template <typename T>
    [[nodiscard]] std::size_t csr_blocks(const csr_view<T>& a,
                                         const block_shape& shape)
    {
      std::vector<std::size_t> seen((a.cols / shape.cols) + 1, 0); // the row of blocks, from 1, that last touched each column of them
      std::size_t              count {0};
      for (std::size_t i {0}; i < a.rows; ++i) {
        const std::size_t row {(i / shape.rows) + 1};
        for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
          count += static_cast<std::size_t>(std::exchange(seen[a.column(k) / shape.cols], row) != row);
        }
      }
      return count;
    }

    //! \brief The blocks of \p shape that hold an element of \p a, whose extents are multiples of the shape's, by compressed rows of
    //!        blocks: the columns are blocks', the values each block's elements row after row.
    template <typename T>
    [[nodiscard]] csr_arrays<T> bsr_from_csr(const csr_view<T>& a,
                                             const block_shape& shape)
    {
      const std::size_t        area {checked_mul(shape.rows, shape.cols)};
      std::vector<std::size_t> place(a.cols / shape.cols, 0); // of each column's block, where the row holds it
      csr_arrays<T>            out  {buffer<std::int64_t>(1, 0), {}, {}};
      for (std::size_t top {0}; top < a.rows; top += shape.rows) {
        const std::size_t before {out.columns.size()};
        for (std::size_t k {a.start(top)}; k < a.start(top + shape.rows); ++k) {
          const std::size_t column {a.column(k) / shape.cols};
          if (place[column] <= before) { // not met in this row: places are from 1
            out.columns.push_back(static_cast<std::int64_t>(column));
            place[column] = before + 1;
          }
        }
        std::sort(out.columns.begin() + static_cast<std::ptrdiff_t>(before), out.columns.end());
        for (std::size_t b {before}; b < out.columns.size(); ++b) {
          place[static_cast<std::size_t>(out.columns[b])] = b + 1;
        }
        out.values.resize(checked_mul(out.columns.size(), area), T {});
        for (std::size_t i {top}; i < top + shape.rows; ++i) {
          for (std::size_t k {a.start(i)}; k < a.start(i + 1); ++k) {
            const std::size_t block {place[a.column(k) / shape.cols] - 1};
            out.values[(block * area) + ((i - top) * shape.cols) + (a.column(k) % shape.cols)] = a.values[k];
          }
        }
        out.offsets.push_back(static_cast<std::int64_t>(out.columns.size()));
      }
      return out;
    }

    //! \brief A matrix by compressed rows of blocks, read where its arrays lie: \p rows and the columns are blocks'.
    template <typename T>
    struct bsr_view
    {
      std::size_t         rows;    //!< The rows of blocks.
      block_shape         shape;   //!< The extents of each block.
      const std::int64_t* offsets; //!< Where each row of blocks starts.
      const std::int64_t* columns; //!< The column of each block.
      const T*            values;  //!< The elements of each block, row after row.

      //! \brief Where row \p i of blocks starts, or for `i = rows` the last one ends.
      [[nodiscard]] std::size_t start(std::size_t i) const
      {
        return static_cast<std::size_t>(offsets[i]);
      }
    };

    //! \brief Every element of the blocks of \p a, its zeros too, by compressed rows.
    template <typename T>
    [[nodiscard]] csr_arrays<T> csr_from_bsr(const bsr_view<T>& a)
    {
      const std::size_t area   {a.shape.rows * a.shape.cols};
      const std::size_t stored {a.start(a.rows) * area};
      csr_arrays<T>     out    {buffer<std::int64_t>(1, 0), buffer<std::int64_t>(stored), buffer<T>(stored)};
      std::size_t       at     {0};
      out.offsets.reserve(checked_mul(a.rows, a.shape.rows) + 1);
      for (std::size_t i {0}; i < a.rows; ++i) {
        for (std::size_t r {0}; r < a.shape.rows; ++r) {
          for (std::size_t b {a.start(i)}; b < a.start(i + 1); ++b) {
            const T* const     row   {a.values + (b * area) + (r * a.shape.cols)};
            const std::int64_t first {a.columns[b] * static_cast<std::int64_t>(a.shape.cols)};
            for (std::size_t c {0}; c < a.shape.cols; ++c) {
              out.columns[at + c] = first + static_cast<std::int64_t>(c);
              out.values[at + c]  = row[c];
            }
            at += a.shape.cols;
          }
          out.offsets.push_back(static_cast<std::int64_t>(at));
        }
      }
      return out;
    }

    //! \brief `y = A X`, \p x of \p width columns row after row: each row's sum in the order of its elements, as \ref csr_times's.
    template <typename T>
    void bsr_times(const bsr_view<T>& a,
                   const T*           x,
                   std::size_t        width,
                   T*                 y)
    {
      const auto [high, wide] {a.shape};
      const std::size_t height {std::max<std::size_t>(1, sparse_block / high)};
      const std::size_t blocks {(a.rows + height - 1) / height};
      const std::size_t work   {a.start(a.rows) * high * wide};
      parallel_for(blocks, (memory_element_weight * width * work / std::max<std::size_t>(blocks, 1)) + 1, [&](std::size_t block) {
                     const std::size_t last {std::min(a.rows, (block + 1) * height)};
                     if (width == 1) {
                       for (std::size_t i {block * height * high}; i < last * high; ++i) {
                         const std::size_t line {i / high};
                         const T*          row  {a.values + (((a.start(line) * high) + (i % high)) * wide)};
                         T                 sum  {};
                         for (std::size_t b {a.start(line)}; b < a.start(line + 1); ++b) {
                           const T* const from {x + (static_cast<std::size_t>(a.columns[b]) * wide)};
                           for (std::size_t c {0}; c < wide; ++c) {
                             sum = sparse_sum(sum, sparse_product(row[c], from[c]));
                           }
                           row += high * wide;
                         }
                         y[i] = sum;
                       }
                       return;
                     }
                     std::fill(y + (block * height * high * width), y + (last * high * width), T {});
                     for (std::size_t i {block * height}; i < last; ++i) {
                       for (std::size_t b {a.start(i)}; b < a.start(i + 1); ++b) {
                         const T* value {a.values + (b * high * wide)};
                         const T* from  {x + (static_cast<std::size_t>(a.columns[b]) * wide * width)};
                         for (std::size_t r {0}; r < high; ++r) {
                           T* const to {y + (((i * high) + r) * width)};
                           for (std::size_t c {0}; c < wide; ++c) {
                             for (std::size_t j {0}; j < width; ++j) {
                               to[j] = sparse_sum(to[j], sparse_product(*value, from[(c * width) + j]));
                             }
                             ++value;
                           }
                         }
                       }
                     }
                   });
    }
  } // namespace detail
} // namespace numerical

#endif // NUMERICAL_SPARSE_FORMATS_HPP
