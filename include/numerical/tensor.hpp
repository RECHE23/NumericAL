/*!
 * \file tensor.hpp
 * \brief A dense, row-major, N-dimensional tensor and Einstein summation.
 *
 * \ref numerical::tensor is generic over its element type `T` (the scalar) and over
 * its rank: rank-1 is a vector, rank-2 a matrix, rank-0 a scalar. It is the
 * unifying primitive of the library's vector/tensor algebra. A tensor is built
 * directly from a shape and a row-major buffer, or from a \ref numerical::vector or
 * \ref numerical::matrix (its rank-1 / rank-2 special cases).
 *
 * \ref numerical::einsum evaluates an Einstein-summation specification such as
 * `"ij,jk->ik"` (matrix product), `"i,i->"` (dot product), `"ij->ji"`
 * (transpose), `"ii->"` (trace) or `"i,j->ij"` (outer product), over one or more
 * operands. Each single letter is an index label; a label shared by several axes
 * ties them together; a label absent from the output is summed over. Labels are
 * ASCII letters. Summation runs in a deterministic order (labels sorted
 * ascending), so results are reproducible; a plain dot product (`"i,i->"`) sums in a fixed vectorised order
 * instead, the same on any number of threads (`detail::chunked_dot`).
 */
#ifndef NUMERICAL_TENSOR_HPP
#define NUMERICAL_TENSOR_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex> // so std::abs resolves for a complex scalar, regardless of include order
#include <cstddef>
#include <deque>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "complex_math.hpp"
#include "gemm.hpp"
#include "matrix.hpp"
#include "parallel.hpp"
#include "vector.hpp"

namespace numerical {

  //! \brief Thrown when an einsum specification is malformed or inconsistent.
  class einsum_error : public detail::tagged<std::runtime_error>
  {
  public:

    //! \brief Builds the error. \param[in] message Human-readable cause.
    explicit einsum_error(const std::string& message)
      : tagged(message)
    {}
  };

  template <typename T>
  class tensor;

  namespace detail {
    template <typename T>
    [[nodiscard]] buffer<T> permuted(const T*                           data,
                                     std::size_t                        count,
                                     const std::string&                 from,
                                     const std::string&                 to,
                                     const std::map<char, std::size_t>& sizes,
                                     std::size_t                        ld = 0);
  } // namespace detail

  //! \brief The most elements \ref tensor::sliced copies at once rather than viewing (4 KiB of doubles).
  inline constexpr std::size_t sliced_copy_most {512};

  /*!
   * \brief A dense N-dimensional tensor of `T` with value semantics, read row-major. Its elements are immutable once
   *        built, so tensors share them: a copy, a tensor of another shape over the same elements (\ref reshaped), one
   *        with its axes permuted (\ref transposed) and a slice of them (\ref sliced), views reading them along other
   *        strides, hold the one buffer, freed with the last of them. A view's elements in row-major order (\ref data) are copied out on first need,
   *        once, and shared with the view's copies.
   * \tparam T The scalar element type.
   */
  template <typename T>
  class tensor
  {
  public:

    /*!
     * \brief From a shape and a flat row-major buffer.
     * \param[in] shape    The size of each axis (empty ⇒ a rank-0 scalar).
     * \param[in] elements The `prod(shape)` elements, row-major (moved in).
     * \throws dimension_error If `elements.size()` is not `prod(shape)`.
     */
    tensor(std::vector<std::size_t> shape,
           buffer<T>                elements)
      : shape_(std::move(shape)), data_(std::make_shared<const buffer<T>>(std::move(elements)))
    {
      finalize();
    }

    /*!
     * \brief From a shape and a flat row-major std::vector, copied into the storage (a \ref buffer moves in instead).
     * \param[in] shape    The size of each axis.
     * \param[in] elements The `prod(shape)` elements, row-major.
     * \throws dimension_error If `elements.size()` is not `prod(shape)`.
     */
    tensor(std::vector<std::size_t> shape,
           const std::vector<T>&    elements)
      : tensor(std::move(shape),
               buffer<T>(elements.begin(), elements.end()))
    {}

    //! \brief From a shape and a braced list of the elements, row-major.
    tensor(std::vector<std::size_t> shape,
           std::initializer_list<T> elements)
      : tensor(std::move(shape),
               buffer<T>(elements))
    {}

    //! \brief A rank-1 tensor from a vector. \param[in] v The vector.
    explicit tensor(const vector<T>& v)
      : tensor(std::vector<std::size_t> {v.size()},
               buffer<T>(v.begin(), v.end()))
    {}

    //! \brief A rank-2 tensor taking over an expiring matrix's elements, without a copy. \param[in] m The matrix.
    //!        The members are initialised in their order, the extents before the elements move: a call's arguments,
    //!        and MSVC's braced lists, have none.
    explicit tensor(matrix<T>&& m)
      : shape_ {m.rows(), m.cols()}, data_ {std::make_shared<const buffer<T>>(std::move(m).elements())}
    {
      finalize();
    }

    //! \brief A rank-2 tensor from a matrix. \param[in] m The matrix.
    explicit tensor(const matrix<T>& m)
      : tensor(std::vector<std::size_t> {m.rows(), m.cols()},
               buffer<T>(m.begin(), m.end()))
    {}

    /*!
     * \brief This tensor's elements in \p shape, without a copy: the new tensor shares the buffer, as NumPy's
     *        reshape of a contiguous array is a view. A view's are read where they lie where NumPy's reshape of it is
     *        a view too (\ref reshaped_strides; axes of extent 1 put in or taken out, an axis split, axes whose
     *        elements lie one stride from the next joined); else they are its row-major copy (\ref data), made if
     *        not yet made.
     * \throws dimension_error If \p shape holds another number of elements.
     */
    [[nodiscard]] tensor reshaped(std::vector<std::size_t> shape) const
    {
      if (copy_ == nullptr) {
        return tensor {std::move(shape), data_};
      }
      std::size_t count {1};
      for (const std::size_t extent : shape) {
        count = detail::checked_mul(count, extent);
      }
      if (count != count_) {
        throw dimension_error("tensor: data size does not match the shape");
      }
      if (auto strides {reshaped_strides(shape)}) {
        return tensor {std::move(shape), std::move(*strides), offset_, data_};
      }
      // A view's copy shared as it is held, with the view's state (an aliasing pointer, which that state never holds).
      return tensor {std::move(shape), std::shared_ptr<const buffer<T>>(copy_, &copied_out())};
    }

    /*!
     * \brief This tensor with its axes in the order \p axes (axis `k` of the result is axis `axes[k]` of this one),
     *        without a copy, as NumPy's transpose: a view over the same elements, whose row-major copy (\ref data) is
     *        made on first need. A permutation that leaves them row-major (one that moves only axes of extent 1, or
     *        undoes an earlier one) gives a tensor that shares them as they lie.
     * \throws dimension_error If \p axes is not a permutation of the axes.
     */
    [[nodiscard]] tensor transposed(const std::vector<std::size_t>& axes) const
    {
      const std::size_t rank {shape_.size()};
      std::vector<bool> seen(rank, false);
      for (const std::size_t axis : axes) {
        if (axis >= rank || seen[axis]) {
          throw dimension_error("tensor: transposed takes a permutation of the axes");
        }
        seen[axis] = true;
      }
      if (axes.size() != rank) {
        throw dimension_error("tensor: transposed takes a permutation of the axes");
      }
      std::vector<std::size_t>    shape(rank);
      std::vector<std::ptrdiff_t> strides(rank);
      for (std::size_t k {0}; k < rank; ++k) {
        shape[k]   = shape_[axes[k]];
        strides[k] = strides_[axes[k]];
      }
      return tensor {std::move(shape), std::move(strides), offset_, data_};
    }

    /*!
     * \brief The elements `starts[a] + i·steps[a]` for `i < counts[a]` along each axis `a`, without a copy, as NumPy's
     *        basic slicing: a view over the same elements, whose row-major copy (\ref data) is made on first need. An
     *        axis whose \p keep is false (an integer index, its count 1) is dropped from the result's shape. A step may
     *        be negative (`::-1`); a count of 0 gives an empty tensor.
     * \throws dimension_error If the arguments do not hold one entry per axis, or a dropped axis's count is not 1.
     * \throws index_error If a range of a nonzero count leaves its axis.
     */
    template <typename Keep = std::vector<bool>>
    [[nodiscard]] tensor sliced(const std::vector<std::size_t>&    starts,
                                const std::vector<std::ptrdiff_t>& steps,
                                const std::vector<std::size_t>&    counts,
                                const Keep&                        keep) const
    {
      const std::size_t rank {shape_.size()};
      if (starts.size() != rank || steps.size() != rank || counts.size() != rank || keep.size() != rank) {
        throw dimension_error("tensor: sliced takes one range per axis");
      }
      std::vector<std::size_t>    shape;
      std::vector<std::ptrdiff_t> strides;
      shape.reserve(rank);
      strides.reserve(rank);
      std::ptrdiff_t              offset {static_cast<std::ptrdiff_t>(offset_)};
      for (std::size_t axis {0}; axis < rank; ++axis) {
        if (!static_cast<bool>(keep[axis]) && counts[axis] != 1) {
          throw dimension_error("tensor: sliced drops an axis of one index only");
        }
        if (!detail::range_within(starts[axis], counts[axis], steps[axis], shape_[axis])) {
          throw index_error("tensor: a range of sliced leaves its axis");
        }
        if (counts[axis] != 0) {
          offset += static_cast<std::ptrdiff_t>(starts[axis]) * strides_[axis];
        }
        if (static_cast<bool>(keep[axis])) {
          // A range of one index or none takes no step: any step, PTRDIFF_MIN among them, times the stride would
          // overflow where the range is not walked.
          shape.push_back(counts[axis]);
          strides.push_back(counts[axis] > 1 ? strides_[axis] * steps[axis] : strides_[axis]);
        }
      }
      // Checked: a step of 0 repeats an index any number of times, whose product may pass std::size_t.
      const std::size_t count {detail::element_count(shape.begin(), shape.end())};
      if (count != 0 && count <= sliced_copy_most) {
        // A few elements copied at once: a view's shared state and its later copy cost more than they spare (M1 Pro,
        // `t[1:3] + 1` of 8 × 8 1.42 → 1.47 µs), and the copy keeps no larger buffer alive.
        buffer<T> elements {gathered(shape, strides, static_cast<std::size_t>(offset), *data_)};
        return tensor {std::move(shape), std::move(elements)};
      }
      return tensor {std::move(shape), std::move(strides), static_cast<std::size_t>(offset), data_};
    }

    /*!
     * \brief The \p length elements from (\p row, \p column) down the diagonal of each matrix (the last two axes),
     *        without a copy: a view over the same elements, the batch's axes then the diagonal's, whose row-major copy
     *        (\ref data) is made on first need; a few elements copied at once, as \ref sliced.
     * \pre The rank is at least 2, and \p length elements from (\p row, \p column) lie in each matrix (any start for
     *      a length of 0).
     */
    [[nodiscard]] tensor diagonal_view(std::size_t row,
                                       std::size_t column,
                                       std::size_t length) const
    {
      const std::size_t           rank {shape_.size()};
      std::vector<std::size_t>    shape(shape_.begin(), shape_.end() - 1);
      std::vector<std::ptrdiff_t> strides(strides_.begin(), strides_.end() - 1);
      shape.back()   = length;
      strides.back() = strides_[rank - 2] + strides_[rank - 1];
      std::size_t count {length};
      for (std::size_t axis {0}; axis + 2 < rank; ++axis) {
        count *= shape_[axis];
      }
      if (count == 0) {
        return tensor {std::move(shape), buffer<T> {}};
      }
      const auto offset {static_cast<std::size_t>(static_cast<std::ptrdiff_t>(offset_)
                                                  + (static_cast<std::ptrdiff_t>(row) * strides_[rank - 2])
                                                  + (static_cast<std::ptrdiff_t>(column) * strides_[rank - 1]))};
      if (count <= sliced_copy_most) {
        buffer<T> elements {gathered(shape, strides, offset, *data_)};
        return tensor {std::move(shape), std::move(elements)};
      }
      return tensor {std::move(shape), std::move(strides), offset, data_};
    }

    /*!
     * \brief Where this view reaches each of its elements once from the first (a transpose's, \ref transposed): its
     *        axes in the order the elements lie (the widest stride first), with the tensor over those elements
     *        row-major in that order, no element copied; nothing for a tensor laid out row-major or any other view.
     *        Along each axis the elements are the same, in the same order: what is computed line by line along an axis
     *        of this view is computed along the matching axis of the laid out tensor.
     */
    [[nodiscard]] std::optional<std::pair<tensor, std::vector<std::size_t>>> laid_out() const
    {
      if (copy_ == nullptr || !permutes_elements()) {
        return std::nullopt;
      }
      // An axis of extent 1 moves nothing and lies anywhere among its ties.
      std::vector<std::size_t> order {lying_order()};
      std::vector<std::size_t> shape(order.size());
      for (std::size_t k {0}; k < order.size(); ++k) {
        shape[k] = shape_[order[k]];
      }
      return std::pair {tensor {std::move(shape), data_}, std::move(order)};
    }

    //! \brief \ref transposed with the axes reversed: a matrix's transpose, NumPy's `.T`.
    [[nodiscard]] tensor transposed() const
    {
      std::vector<std::size_t> axes(shape_.size());
      std::iota(axes.rbegin(), axes.rend(), std::size_t {0});
      return transposed(axes);
    }

    //! \brief The number of axes (0 for a scalar).
    [[nodiscard]] std::size_t rank() const noexcept
    {
      return shape_.size();
    }

    //! \brief The total number of elements.
    [[nodiscard]] std::size_t size() const noexcept
    {
      return count_;
    }

    //! \brief The size of each axis.
    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept
    {
      return shape_;
    }

    //! \brief The first element where the elements are held (index 0 along every axis): a view (\ref transposed,
    //!        \ref sliced) reads the others along \ref strides from it. Past the end of nothing for an empty tensor.
    [[nodiscard]] const T* origin() const noexcept
    {
      return data_->data() + offset_;
    }

    //! \brief Each axis's step, in elements, from the first element (\ref origin), row-major unless a view, negative
    //!        along an axis a view reverses.
    [[nodiscard]] const std::vector<std::ptrdiff_t>& strides() const noexcept
    {
      return strides_;
    }

    //! \brief Whether the elements lie row-major where they are held: \ref data then copies nothing.
    [[nodiscard]] bool contiguous() const noexcept
    {
      return copy_ == nullptr;
    }

    /*!
     * \brief This tensor holding its own elements row-major and nothing more: itself where they lie so, else its
     *        row-major copy (\ref data) without the view's base, which no longer stays alive through it (a copy of a
     *        slice of a large array frees that array, as `ndarray.copy`'s does).
     * \throws std::bad_alloc If a view finds no memory for its copy.
     */
    [[nodiscard]] tensor materialized() const
    {
      if (copy_ == nullptr) {
        return *this;
      }
      return tensor {shape_, std::shared_ptr<const buffer<T>>(copy_, &copied_out())};
    }

    /*!
     * \brief The elements, row-major. A view's (\ref transposed) are copied out by the first call, one thread copying
     *        while any other waits, and kept for the later calls and for the view's copies.
     * \throws std::bad_alloc If a view finds no memory for its copy (a later call tries again).
     */
    [[nodiscard]] const buffer<T>& data() const
    {
      return copy_ == nullptr ? *data_ : copied_out();
    }

    //! \brief The element at a multi-index, read where it lies. \pre Its length is \ref rank, in bounds.
    [[nodiscard]] const T& operator()(const std::vector<std::size_t>& index) const
    {
      std::ptrdiff_t flat {static_cast<std::ptrdiff_t>(offset_)};
      for (std::size_t axis {0}; axis < index.size(); ++axis) {
        flat += strides_[axis] * static_cast<std::ptrdiff_t>(index[axis]);
      }
      return (*data_)[static_cast<std::size_t>(flat)];
    }

    //! \brief Exact equality (same shape and equal elements).
    [[nodiscard]] bool operator==(const tensor& other) const
    {
      return shape_ == other.shape_ && data() == other.data();
    }

  private:

    //! \brief This view's axes from the widest stride to the narrowest, ties in their order.
    [[nodiscard]] std::vector<std::size_t> lying_order() const
    {
      std::vector<std::size_t> order(shape_.size());
      std::iota(order.begin(), order.end(), std::size_t {0});
      std::stable_sort(order.begin(), order.end(), [this](std::size_t a, std::size_t b) { return strides_[a] > strides_[b]; });
      return order;
    }

    /*!
     * \brief Whether this view reaches every element of its buffer once, from the first: its axes longer than 1, from
     *        the widest stride to the narrowest, have the strides of a row-major tensor of those extents (a transpose's).
     *        A slice that only starts at the first element and counts as many (a step of 0 repeating a row, a reversed
     *        axis of extent 1 beside a longer one) reaches some elements twice and others never: not one.
     */
    [[nodiscard]] bool permutes_elements() const
    {
      if (offset_ != 0 || count_ != data_->size()) {
        return false;
      }
      std::size_t acc {1};
      for (const std::size_t axis : std::views::reverse(lying_order())) {
        if (shape_[axis] < 2) {
          continue;
        }
        if (strides_[axis] != static_cast<std::ptrdiff_t>(acc)) {
          return false;
        }
        acc *= shape_[axis];
      }
      return true;
    }

    //! \brief A view's elements in row-major order, copied out by the first \ref data call and shared with the view's
    //!        copies.
    struct row_major_copy
    {
      std::once_flag made;     //!< Set once the elements are copied out.
      buffer<T>      elements; //!< The copy.
    };

    //! \brief Over the shared row-major elements \p elements, in \p shape (\ref reshaped).
    tensor(std::vector<std::size_t>         shape,
           std::shared_ptr<const buffer<T>> elements)
      : shape_(std::move(shape)), data_(std::move(elements))
    {
      finalize();
    }

    //! \brief Over the shared elements \p elements, read along \p strides from the element at \p offset (\ref
    //!        transposed, \ref sliced): a view, unless they are the whole of \p elements, row-major along the axes
    //!        longer than 1, or none.
    tensor(std::vector<std::size_t>         shape,
           std::vector<std::ptrdiff_t>      strides,
           std::size_t                      offset,
           std::shared_ptr<const buffer<T>> elements)
      : shape_(std::move(shape)), strides_(std::move(strides)), data_(std::move(elements)), offset_ {offset},
        count_ {detail::element_count(shape_.begin(), shape_.end())}
    {
      // count_ checked first (an extent repeated by a stride of 0 may pass std::size_t): the products below then stay
      // within it, and an empty shape's are never formed past its zero.
      std::size_t acc       {1};
      bool        row_major {true};
      for (std::size_t axis {shape_.size()}; count_ != 0 && axis-- > 0;) {
        // an axis of extent 1 moves nothing
        row_major = row_major && (shape_[axis] < 2 || strides_[axis] == static_cast<std::ptrdiff_t>(acc));
        acc      *= shape_[axis];
      }
      if (count_ == 0) { // nothing to read: an empty tensor of its own
        data_ = std::make_shared<const buffer<T>>();
        finalize();
      }
      else if (row_major && offset_ == 0 && count_ == data_->size()) {
        finalize();
      }
      else {
        copy_ = std::make_shared<row_major_copy>();
      }
    }

    /*!
     * \brief The strides that read this view's elements, in row-major order, under \p shape (as many elements), as
     *        NumPy's reshape without a copy finds them; nothing where none do. The axes longer than 1 of each, in
     *        order, are cut into runs of equal counts of elements: a run of this view's axes is read as one where each
     *        axis but its last steps by the next one's whole extent, the run of \p shape's axes then row-major over
     *        the last one's stride. An axis of extent 1 moves nothing: any stride.
     */
    [[nodiscard]] std::optional<std::vector<std::ptrdiff_t>> reshaped_strides(const std::vector<std::size_t>& shape) const
    {
      std::vector<std::size_t>    from;
      std::vector<std::ptrdiff_t> steps;
      for (std::size_t axis {0}; axis < shape_.size(); ++axis) {
        if (shape_[axis] != 1) {
          from.push_back(shape_[axis]);
          steps.push_back(strides_[axis]);
        }
      }
      std::vector<std::ptrdiff_t> strides(shape.size(), 1);
      // Every extent is 1 or more (an empty tensor is no view) and both hold as many elements: a run's counts meet
      // before either side runs out.
      for (std::size_t to {0}, at {0}; to < shape.size() && at < from.size();) {
        std::size_t to_end   {to + 1};
        std::size_t at_end   {at + 1};
        std::size_t to_count {shape[to]};
        std::size_t at_count {from[at]};
        while (to_count != at_count) {
          if (to_count < at_count) {
            to_count *= shape[to_end++];
          }
          else {
            at_count *= from[at_end++];
          }
        }
        for (std::size_t k {at}; k + 1 < at_end; ++k) {
          if (steps[k] != static_cast<std::ptrdiff_t>(from[k + 1]) * steps[k + 1]) {
            return std::nullopt;
          }
        }
        strides[to_end - 1] = steps[at_end - 1];
        for (std::size_t k {to_end - 1}; k > to; --k) {
          strides[k - 1] = strides[k] * static_cast<std::ptrdiff_t>(shape[k]);
        }
        to = to_end;
        at = at_end;
      }
      return strides;
    }

    //! \brief A view's elements in row-major order, copied out on the first call.
    [[nodiscard]] const buffer<T>& copied_out() const
    {
      std::call_once(copy_->made, [this] {
                       // A view of up to 128 × 128 elements read in its order directly, row after row: detail::permuted's labels cost
                       // more than its tiles save there (M1 Pro, a transpose's copy: 8 × 8 182 against 335 ns, 96 × 96 3.5 against
                       // 3.7 µs, 128 × 128 equal); its tiles and threads pay from 256 × 256 (28 against 47 µs). They take a
                       // permutation of the whole of the elements only (\ref transposed's): a slice's rows, past it, on the threads.
                       constexpr std::size_t read_directly {std::size_t {1} << 14};
                       if (count_ <= read_directly || !permutes_elements()) {
                         copy_->elements = gathered(shape_, strides_, offset_, *data_);
                         return;
                       }
                       // The strides a permutation of row-major axes leaves: the axes from the widest stride to the narrowest are
                       // the order the elements lie in, each a label for detail::permuted. An axis of extent 1 moves nothing and
                       // takes none, so the labels number at most 64 (each other axis at least doubles the elements' count).
                       std::vector<std::size_t> lying;
                       for (std::size_t axis {0}; axis < shape_.size(); ++axis) {
                         if (shape_[axis] > 1) {
                           lying.push_back(axis);
                         }
                       }
                       std::string                 to;
                       std::map<char, std::size_t> sizes;
                       std::map<std::size_t, char> label;
                       for (const std::size_t axis : lying) {
                         label[axis] = static_cast<char>(to.size() + 1);
                         to.push_back(label[axis]);
                         sizes[label[axis]] = shape_[axis];
                       }
                       std::stable_sort(lying.begin(), lying.end(), [this](std::size_t a, std::size_t b) { return strides_[a] > strides_[b]; });
                       std::string from;
                       for (const std::size_t axis : lying) {
                         from.push_back(label[axis]);
                       }
                       copy_->elements = detail::permuted(data_->data(), data_->size(), from, to, sizes);
                     });
      return copy_->elements;
    }

    //! \brief The elements of \p data in \p shape, read along \p strides from \p offset, in row-major order: row after
    //!        row along the last axis (a run as it lies copied as one), the rows on the threads where they are many.
    [[nodiscard]] static buffer<T> gathered(const std::vector<std::size_t>&    shape,
                                            const std::vector<std::ptrdiff_t>& strides,
                                            std::size_t                        offset,
                                            const buffer<T>&                   data)
    {
      if (shape.empty()) { // a rank-0 slice: its one element
        return buffer<T> {data[offset]};
      }
      std::size_t count {1};
      for (const std::size_t extent : shape) {
        count *= extent;
      }
      buffer<T>         out(count);
      const std::size_t inner {shape.back()};
      const auto        step  {strides.back()};
      const T* const    from  {data.data()};
      detail::parallel_for(count / inner, detail::memory_element_weight * inner, [&](std::size_t row) {
                             // the row's first element: its index along each outer axis times that axis's stride
                             auto at {static_cast<std::ptrdiff_t>(offset)};
                             for (std::size_t axis {shape.size() - 1}, rest {row}; axis-- > 0;) {
                               at   += static_cast<std::ptrdiff_t>(rest % shape[axis]) * strides[axis];
                               rest /= shape[axis];
                             }
                             T* const to {out.data() + (row * inner)};
                             if (step == 1) { // a run as it lies, copied as one
                               std::copy_n(from + at, inner, to);
                               return;
                             }
                             for (std::size_t i {0}; i < inner; ++i) {
                               to[i] = from[at + (static_cast<std::ptrdiff_t>(i) * step)];
                             }
                           });
      return out;
    }

    //! \brief Computes row-major strides and checks the buffer against the shape.
    void finalize()
    {
      strides_.assign(shape_.size(), 1);
      std::size_t acc {1};
      for (std::size_t axis {shape_.size()}; axis-- > 0;) {
        strides_[axis] = static_cast<std::ptrdiff_t>(acc);
        acc            = detail::checked_mul(acc, shape_[axis]); // guard the element-count product
      }
      if (data_->size() != acc) {
        throw dimension_error("tensor: data size does not match the shape");
      }
      offset_ = 0;
      count_  = acc;
    }

    std::vector<std::size_t>         shape_;      //!< The size of each axis.
    std::vector<std::ptrdiff_t>      strides_;    //!< Each axis's step from origin_: row-major unless a view.
    std::shared_ptr<const buffer<T>> data_;       //!< The elements, shared with the tensors that hold them.
    std::size_t                      offset_ {0}; //!< Where in data_ the first element lies (a view's, \ref sliced).
    std::size_t                      count_  {0}; //!< The number of elements: data_'s, unless a view.
    std::shared_ptr<row_major_copy>  copy_;       //!< A view's row-major copy; null where the elements lie row-major.
  };

  /*!
   * \brief Element-wise closeness within a tolerance (for inexact scalars).
   * \param[in] a,b       Tensors to compare.
   * \param[in] tolerance Maximum allowed magnitude of each element-wise difference.
   * \return `true` if the shapes match and every element pair is equal or differs by at most
   *         \p tolerance; a NaN is close to nothing.
   */
  template <typename T>
  [[nodiscard]] bool approx_equal(const tensor<T>& a,
                                  const tensor<T>& b,
                                  double           tolerance = 1e-9)
  {
    if (a.shape() != b.shape()) {
      return false;
    }
    for (std::size_t i {0}; i < a.size(); ++i) {
      // Equal, or within the tolerance: a NaN is neither, so it is never close, and two equal
      // infinities are equal although their difference is NaN.
      if (!(a.data()[i] == b.data()[i]) && !(detail::libm::abs(a.data()[i] - b.data()[i]) <= tolerance)) {
        return false;
      }
    }
    return true;
  }

  namespace detail {
    //! \brief A shape as NumPy prints it, `(2, 3)`, for a message.
    [[nodiscard]] inline std::string shape_text(const std::vector<std::size_t>& shape)
    {
      std::string out {"("};
      for (std::size_t i {0}; i < shape.size(); ++i) {
        out += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
      }
      return out + (shape.size() == 1 ? ",)" : ")");
    }

    //! \brief A shape as NumPy's own messages print it, `(2,3)`, without spaces.
    [[nodiscard]] inline std::string numpy_shape_text(const std::vector<std::size_t>& shape)
    {
      std::string out {"("};
      for (std::size_t i {0}; i < shape.size(); ++i) {
        out += (i == 0 ? "" : ",") + std::to_string(shape[i]);
      }
      return out + (shape.size() == 1 ? ",)" : ")");
    }

    //! \brief The row-major strides of \p shape, with a stride of 0 on each axis of extent 1 (it broadcasts),
    //!        aligned on the last axis of a result of rank \p rank (missing leading axes stride 0 too).
    [[nodiscard]] inline std::vector<std::size_t> broadcast_strides(const std::vector<std::size_t>& shape,
                                                                    std::size_t                     rank)
    {
      std::vector<std::size_t> strides(rank, 0);
      std::size_t              stride {1};
      for (std::size_t i {shape.size()}; i-- > 0;) {
        strides[rank - shape.size() + i] = shape[i] == 1 ? 0 : stride;
        stride                          *= shape[i];
      }
      return strides;
    }
  } // namespace detail

  /*!
   * \brief The shape two shapes broadcast to, as NumPy's `broadcast_shapes`.
   * \throws dimension_error If an axis has two extents, neither of them 1.
   */
  [[nodiscard]] inline std::vector<std::size_t> broadcast_shape(const std::vector<std::size_t>& a,
                                                                const std::vector<std::size_t>& b)
  {
    const std::size_t        rank {std::max(a.size(), b.size())};
    std::vector<std::size_t> out(rank);
    for (std::size_t i {0}; i < rank; ++i) {
      const std::size_t x {i < rank - a.size() ? 1 : a[i - (rank - a.size())]};
      const std::size_t y {i < rank - b.size() ? 1 : b[i - (rank - b.size())]};
      if (x != y && x != 1 && y != 1) {
        throw dimension_error("operands could not be broadcast together with shapes " + detail::numpy_shape_text(a) + " "
                              + detail::numpy_shape_text(b) + " ");
      }
      out[i] = x == 1 ? y : x;
    }
    return out;
  }

  namespace detail {
    //! \brief `body(0)`, where `std::fma` is the instruction (`with_fma_instruction`) on an x86-64 processor with AVX2
    //!        and FMA: a body whose multiply-adds are all `std::fma`'s, `NUMERICAL_INLINE_LAMBDA`, as what it calls must be.
    template <typename Body>
    void run_fused(const Body& body)
    {
#ifdef NUMERICAL_X86_COMPILED
      if (cpu_features().avx2_fma) {
        with_fma_instruction(body, 0);
        return;
      }
#endif
      body(0);
    }

    //! \brief The row-major strides of \p shape, in elements.
    [[nodiscard]] inline std::vector<std::ptrdiff_t> row_major_strides(const std::vector<std::size_t>& shape)
    {
      std::vector<std::ptrdiff_t> strides(shape.size());
      std::ptrdiff_t              stride {1};
      for (std::size_t i {shape.size()}; i-- > 0;) {
        strides[i]  = stride;
        stride     *= static_cast<std::ptrdiff_t>(shape[i]);
      }
      return strides;
    }

    //! \brief Whether elements \p strides apart along the axes of \p shape lie row-major from the first (an axis of
    //!        fewer than two elements stepping anything).
    [[nodiscard]] inline bool lies_row_major(const std::vector<std::size_t>&    shape,
                                             const std::vector<std::ptrdiff_t>& strides)
    {
      std::ptrdiff_t stride {1};
      for (std::size_t i {shape.size()}; i-- > 0;) {
        if (shape[i] > 1 && strides[i] != stride) {
          return false;
        }
        stride *= static_cast<std::ptrdiff_t>(shape[i]);
      }
      return true;
    }

    /*!
     * \brief `op(a, b)` element by element of the row-major \p a and \p b, both of shape \p shape, in `op`'s result
     *        type `R`, by chunks of \ref elementwise_chunk among the threads.
     */
    template <typename T,
              typename Op,
              typename R = std::invoke_result_t<const Op&, const T&, const T&>>
    [[nodiscard]] tensor<R> pairs_into(const T*                        a,
                                       const T*                        b,
                                       const std::vector<std::size_t>& shape,
                                       const Op&                       op)
    {
      const std::size_t size   {detail::element_count(shape.begin(), shape.end())};
      buffer<R>         out(size);
      const std::size_t chunks {(size + detail::elementwise_chunk - 1) / detail::elementwise_chunk};
      detail::parallel_for(chunks, detail::elementwise_chunk, [&](std::size_t c) {
                             const std::size_t first {c * detail::elementwise_chunk};
                             const std::size_t last {std::min(first + detail::elementwise_chunk, size)};
                             std::transform(a + first, a + last, b + first, out.data() + first, op);
                           });
      return tensor<R> {shape, std::move(out)};
    }

    /*!
     * \brief `op(a, b)` element by element of \p a, of shape \p a_shape, its elements \p a_strides apart along each axis
     *        from \p a (negative along an axis it reverses), and of \p b likewise, broadcast against each other
     *        (\ref broadcast_apply's, its operands read where they lie), in `op`'s result type `R`, row-major. Each
     *        element alone: the bits of the same operands laid row-major.
     * \throws dimension_error If the shapes do not broadcast.
     */
    template <typename T,
              typename Op,
              typename R = std::invoke_result_t<const Op&, const T&, const T&>>
    [[nodiscard]] tensor<R> broadcast_into(const T*                           a,
                                           const std::vector<std::size_t>&    a_shape,
                                           const std::vector<std::ptrdiff_t>& a_strides,
                                           const T*                           b,
                                           const std::vector<std::size_t>&    b_shape,
                                           const std::vector<std::ptrdiff_t>& b_strides,
                                           const Op&                          op)
    {
      if (a_shape == b_shape && lies_row_major(a_shape, a_strides) && lies_row_major(b_shape, b_strides)) {
        return pairs_into(a, b, a_shape, op);
      }
      std::vector<std::size_t> shape     {broadcast_shape(a_shape, b_shape)};
      const std::size_t        full_rank {shape.size()};
      const auto               aligned   {[full_rank](const std::vector<std::size_t>&    extents,
                                                      const std::vector<std::ptrdiff_t>& steps) {
                                            std::vector<std::ptrdiff_t> out(full_rank, 0); // a missing axis broadcasts
                                            for (std::size_t i {0}; i < extents.size(); ++i) {
                                              out[full_rank - extents.size() + i] = extents[i] == 1 ? 0 : steps[i];
                                            }
                                            return out;
                                          }};
      const std::vector<std::ptrdiff_t> full_sa {aligned(a_shape, a_strides)};
      const std::vector<std::ptrdiff_t> full_sb {aligned(b_shape, b_strides)};
      const std::size_t                 count   {detail::element_count(shape.begin(), shape.end())};
      buffer<R>                         out(count); // every element written below
      if (count == 0) {
        return tensor<R> {std::move(shape), std::move(out)};
      }
      // Neighbouring axes each operand steps through as one (its stride on the outer the inner's times the inner's
      // extent, a broadcast axis 0 on both) run as one axis: the same elements in the same order.
      std::vector<std::size_t>    dims {shape[0]};
      std::vector<std::ptrdiff_t> sa   {full_sa[0]};
      std::vector<std::ptrdiff_t> sb   {full_sb[0]};
      for (std::size_t axis {1}; axis < full_rank; ++axis) {
        const auto extent {static_cast<std::ptrdiff_t>(shape[axis])};
        if (sa.back() == full_sa[axis] * extent && sb.back() == full_sb[axis] * extent) {
          dims.back() *= shape[axis];
          sa.back()    = full_sa[axis];
          sb.back()    = full_sb[axis];
          continue;
        }
        dims.push_back(shape[axis]);
        sa.push_back(full_sa[axis]);
        sb.push_back(full_sb[axis]);
      }
      const std::size_t rank {dims.size()};
      // The innermost axis runs as one loop, each operand stepping along it (1, or 0 where it broadcasts, a scalar or
      // a row against a matrix a plain vector loop); the odometer turns only between rows. The rows go by tasks, each
      // task's odometer set from its first row; a row longer than \ref elementwise_chunk (a vector, or a whole
      // row-major operand against a scalar, its axes run as one) by pieces of it, each piece a task.
      const std::size_t    inner          {dims[rank - 1]};
      const std::ptrdiff_t step_a         {sa[rank - 1]};
      const std::ptrdiff_t step_b         {sb[rank - 1]};
      const std::size_t    rows           {count / inner};
      const std::size_t    pieces         {(inner + detail::elementwise_chunk - 1) / detail::elementwise_chunk};
      const std::size_t    rows_per_task  {std::max<std::size_t>(1, detail::elementwise_chunk / inner)};
      const std::size_t    tasks          {pieces > 1 ? rows * pieces : (rows + rows_per_task - 1) / rows_per_task};
      const auto           row_apart      {static_cast<std::ptrdiff_t>(inner)};
      detail::parallel_for(tasks, pieces > 1 ? detail::elementwise_chunk : rows_per_task * inner, [&](std::size_t task) {
                             const std::size_t           first {pieces > 1 ? task / pieces : task * rows_per_task};
                             const std::size_t           last {pieces > 1 ? first + 1 : std::min(first + rows_per_task, rows)};
                             const std::size_t           from {pieces > 1 ? (task % pieces) * detail::elementwise_chunk : 0};
                             const std::size_t           to {pieces > 1 ? std::min(inner, from + detail::elementwise_chunk) : inner};
                             std::vector<std::size_t>    index(rank, 0);
                             std::ptrdiff_t              ia {0};
                             std::ptrdiff_t              ib {0};
                             for (std::size_t axis {rank - 1}, rest {first}; axis-- > 0;) { // the first row's position
                               index[axis]  = rest % dims[axis];
                               rest        /= dims[axis];
                               ia          += static_cast<std::ptrdiff_t>(index[axis]) * sa[axis];
                               ib          += static_cast<std::ptrdiff_t>(index[axis]) * sb[axis];
                             }
                             // Two axes, short rows, one operand's row the same for every row (stride 0) and the other's rows
                             // together (stepping 1 along a row of two axes, its rows `inner` apart): that row repeated into
                             // a run of at least 64, the task's rows one loop against it.
                             if (rank == 2 && inner < 32 && step_a == 1 && step_b == 1 && (sa[0] == 0) != (sb[0] == 0)
                                 && (sa[0] == 0 ? sb[0] : sa[0]) == row_apart) {
                               const bool        a_repeats {sa[0] == 0};
                               const T* const    row_of    {a_repeats ? a : b};
                               const T* const    whole     {(a_repeats ? b : a) + (first * inner)};
                               R* const          po        {out.data() + (first * inner)};
                               const std::size_t span      {((64 + inner - 1) / inner) * inner};
                               std::array<T, 96> repeated {};
                               for (std::size_t i {0}; i < span; ++i) {
                                 repeated[i] = row_of[i % inner];
                               }
                               const std::size_t total {(last - first) * inner};
                               for (std::size_t at {0}; at < total; at += span) {
                                 const std::size_t n {std::min(span, total - at)};
                                 if (a_repeats) {
                                   for (std::size_t i {0}; i < n; ++i) {
                                     po[at + i] = op(repeated[i], whole[at + i]);
                                   }
                                 }
                                 else {
                                   for (std::size_t i {0}; i < n; ++i) {
                                     po[at + i] = op(whole[at + i], repeated[i]);
                                   }
                                 }
                               }
                               return;
                             }
                             // Two axes, short rows, one operand a column (one element a row, stepping 0 along it, its rows
                             // together) and the other's rows together: each run of rows' column elements spread over their
                             // rows, one loop against them.
                             if (rank == 2 && inner < 32 && ((step_a == 0 && step_b == 1) || (step_a == 1 && step_b == 0))
                                 && (step_a == 1 ? sb[0] : sa[0]) == 1 && (step_a == 1 ? sa[0] : sb[0]) == row_apart) {
                               const bool        a_spreads {step_a == 0};
                               const T* const    column    {(a_spreads ? a : b) + first};
                               const T* const    whole     {(a_spreads ? b : a) + (first * inner)};
                               R* const          po        {out.data() + (first * inner)};
                               const std::size_t run       {256 / inner};
                               std::array<T, 256> spread {};
                               for (std::size_t at {0}; at < last - first; at += run) {
                                 const std::size_t n {std::min(run, last - first - at)};
                                 for (std::size_t r {0}; r < n; ++r) {
                                   std::fill_n(spread.data() + (r * inner), inner, column[at + r]);
                                 }
                                 const T* const w {whole + (at * inner)};
                                 R* const       o {po + (at * inner)};
                                 if (a_spreads) {
                                   for (std::size_t i {0}; i < n * inner; ++i) {
                                     o[i] = op(spread[i], w[i]);
                                   }
                                 }
                                 else {
                                   for (std::size_t i {0}; i < n * inner; ++i) {
                                     o[i] = op(w[i], spread[i]);
                                   }
                                 }
                               }
                               return;
                             }
                             const std::size_t n {to - from};
                             for (std::size_t row {first}; row < last; ++row) {
                               const T* const pa {a + ia + (static_cast<std::ptrdiff_t>(from) * step_a)};
                               const T* const pb {b + ib + (static_cast<std::ptrdiff_t>(from) * step_b)};
                               R* const       po {out.data() + (row * inner) + from};
                               if (step_a == 1 && step_b == 1) {
                                 for (std::size_t i {0}; i < n; ++i) {
                                   po[i] = op(pa[i], pb[i]);
                                 }
                               }
                               else if (step_a == 1 && step_b == 0) {
                                 const T y {pb[0]};
                                 for (std::size_t i {0}; i < n; ++i) {
                                   po[i] = op(pa[i], y);
                                 }
                               }
                               else if (step_a == 0 && step_b == 1) {
                                 const T x {pa[0]};
                                 for (std::size_t i {0}; i < n; ++i) {
                                   po[i] = op(x, pb[i]);
                                 }
                               }
                               else if (step_a == 0 && step_b == 0) {
                                 std::fill(po, po + n, op(pa[0], pb[0]));
                               }
                               else { // a view's steps (reversed, or every few elements)
                                 for (std::size_t i {0}; i < n; ++i) {
                                   const auto at {static_cast<std::ptrdiff_t>(i)};
                                   po[i] = op(pa[at * step_a], pb[at * step_b]);
                                 }
                               }
                               for (std::size_t axis {rank - 1}; axis-- > 0;) { // odometer over the outer axes: carry on wrap
                                 ++index[axis];
                                 ia += sa[axis];
                                 ib += sb[axis];
                                 if (index[axis] < dims[axis]) {
                                   break;
                                 }
                                 ia          -= sa[axis] * static_cast<std::ptrdiff_t>(dims[axis]);
                                 ib          -= sb[axis] * static_cast<std::ptrdiff_t>(dims[axis]);
                                 index[axis]  = 0;
                               }
                             }
                           });
      return tensor<R> {std::move(shape), std::move(out)};
    }

    /*!
     * \brief `op(a, b)` element by element of the row-major \p a (\p a_shape) and \p b (\p b_shape), broadcast against
     *        each other, in `op`'s result type `R`.
     * \throws dimension_error If the shapes do not broadcast.
     */
    template <typename T,
              typename Op,
              typename R = std::invoke_result_t<const Op&, const T&, const T&>>
    [[nodiscard]] tensor<R> broadcast_into(const T*                        a,
                                           const std::vector<std::size_t>& a_shape,
                                           const T*                        b,
                                           const std::vector<std::size_t>& b_shape,
                                           const Op&                       op)
    {
      return broadcast_into(a, a_shape, row_major_strides(a_shape), b, b_shape, row_major_strides(b_shape), op);
    }
  }    // namespace detail

  namespace detail {
    //! \brief The partial sums \ref pairwise_sum interleaves, and the multiple of which its first half is long.
    inline constexpr std::size_t pairwise_lanes {8};

    //! \brief Four partial sums at \p p, \p width apart, added pairwise: `(p₀ + p₁) + (p₂ + p₃)`.
    template <typename T>
    [[nodiscard]] T pairwise_quad(const T*    p,
                                  std::size_t width)
    {
      return (p[0] + p[width]) + (p[2 * width] + p[3 * width]);
    }

    /*!
     * \brief The shape of NumPy's pairwise summation tree over the values of type `T`: below `lanes` values summed in
     *        order; up to `block` in `lanes` interleaved partial sums, added pairwise, then the remainder in order;
     *        above, the first \ref half and the rest summed apart. NumPy counts in reals: a real's 8 partial sums and
     *        blocks of 128 are a complex number's 4 (its parts side by side) and 64, its half a multiple of 4.
     */
    template <typename T>
    struct pairwise_tree {
      static constexpr std::size_t lanes {pairwise_lanes}; //!< The partial sums.
      static constexpr std::size_t block {128};            //!< The most values one block sums.

      //! \brief The first half's length: half of \p count, less its remainder by 8.
      [[nodiscard]] static constexpr std::size_t half(std::size_t count) noexcept
      {
        return (count / 2) - ((count / 2) % pairwise_lanes);
      }

      //! \brief The partial sums at \p p, \p width apart, added pairwise: its two fours, then the two.
      [[nodiscard]] static T combine(const T*    p,
                                     std::size_t width = 1)
      {
        return pairwise_quad(p, width) + pairwise_quad(p + (4 * width), width);
      }
    };

    //! \brief \ref pairwise_tree of complex numbers, as NumPy's sums their parts interleaved.
    template <split_complex C>
    struct pairwise_tree<C> {
      static constexpr std::size_t lanes {4};  //!< The partial sums.
      static constexpr std::size_t block {64}; //!< The most values one block sums.

      //! \brief The first half's length: NumPy's half of the parts (`count` of them, less their remainder by 8), in
      //!        complex numbers.
      [[nodiscard]] static constexpr std::size_t half(std::size_t count) noexcept
      {
        return (count - (count % 8)) / 2;
      }

      //! \brief The partial sums at \p p, \p width apart, added pairwise.
      [[nodiscard]] static C combine(const C*    p,
                                     std::size_t width = 1)
      {
        return pairwise_quad(p, width);
      }
    };

    /*!
     * \brief Sum of `count` values from \p first at stride \p stride, by NumPy's pairwise summation
     *        (\ref pairwise_tree).
     */
    template <typename T>
    [[nodiscard]] T pairwise_sum(const T*    first,
                                 std::size_t count,
                                 std::size_t stride)
    {
      using tree = pairwise_tree<T>;
      constexpr std::size_t lanes {tree::lanes};
      if (count < lanes) {
        T sum {};
        for (std::size_t i {0}; i < count; ++i) {
          sum += first[i * stride];
        }
        return sum;
      }
      if (count <= tree::block) {
        std::array<T, lanes> partial {};
        for (std::size_t j {0}; j < lanes; ++j) {
          partial[j] = first[j * stride];
        }
        std::size_t i {lanes};
        for (; i < count - (count % lanes); i += lanes) {
          for (std::size_t j {0}; j < lanes; ++j) {
            partial[j] += first[(i + j) * stride];
          }
        }
        T sum {tree::combine(partial.data())};
        for (; i < count; ++i) {
          sum += first[i * stride];
        }
        return sum;
      }
      const std::size_t half {tree::half(count)};
      return pairwise_sum(first, half, stride) + pairwise_sum(first + (half * stride), count - half, stride);
    }

    //! \brief Where \ref pairwise_sum_apart reads next: a row of a matrix whose rows lie apart, and a column of it.
    template <typename T>
    struct rows_apart_cursor {
      const T*    row;    //!< The row's first value.
      std::size_t column; //!< The next value's column in it, short of the row's length.
    };

    /*!
     * \brief \ref pairwise_sum of the next \p count values at \p at (moved past them) of a matrix whose rows of \p cols
     *        values lie \p ld apart, taken in row-major order: the same tree, its halves summed left to right, each
     *        block of it within one row read where it lies, one that reaches a row's end gathered first, the same
     *        additions of the same values: the bits of pairwise_sum over the rows copied together.
     */
    template <typename T>
    [[nodiscard]] T pairwise_sum_apart(rows_apart_cursor<T>& at,
                                       std::size_t           count,
                                       std::size_t           cols,
                                       std::size_t           ld)
    {
      using tree = pairwise_tree<T>;
      if (count > tree::block) {
        const std::size_t half  {tree::half(count)};
        const T           left  {pairwise_sum_apart(at, half, cols, ld)};
        const T           right {pairwise_sum_apart(at, count - half, cols, ld)};
        return left + right;
      }
      if (at.column + count < cols) {
        const T sum {pairwise_sum(at.row + at.column, count, 1)};
        at.column += count;
        return sum;
      }
      std::array<T, tree::block> values; // NOLINT(cppcoreguidelines-pro-type-member-init): the first count written below
      std::size_t                taken {0};
      while (taken < count) { // this row's rest, then whole rows, then the start of one
        const std::size_t part {std::min(cols - at.column, count - taken)};
        std::copy_n(at.row + at.column, part, values.begin() + static_cast<std::ptrdiff_t>(taken));
        taken     += part;
        at.column += part;
        if (at.column == cols) {
          at.row   += ld;
          at.column = 0;
        }
      }
      return pairwise_sum(values.data(), count, 1);
    }

    //! \brief The longest subtree of \ref pairwise_sum's tree \ref parallel_pairwise_sum sums on one thread: 256 KiB
    //!        of `double`.
    inline constexpr std::size_t pairwise_leaf {std::size_t {1} << 15U};

    //! \brief The lengths of \ref pairwise_sum's subtrees of at most \ref pairwise_leaf values of type `T` over
    //!        \p count, in order.
    template <typename T>
    void pairwise_leaves(std::size_t               count,
                         std::vector<std::size_t>& out)
    {
      if (count <= pairwise_leaf) {
        out.push_back(count);
        return;
      }
      const std::size_t half {pairwise_tree<T>::half(count)};
      pairwise_leaves<T>(half, out);
      pairwise_leaves<T>(count - half, out);
    }

    //! \brief The subtrees' sums from \p next on (\ref pairwise_leaves' order) added as \ref pairwise_sum's tree over
    //!        \p count values adds its halves.
    template <typename T>
    [[nodiscard]] T pairwise_combine(std::size_t count,
                                     const T*&   next)
    {
      if (count <= pairwise_leaf) {
        return *next++;
      }
      const std::size_t half     {pairwise_tree<T>::half(count)};
      const T           left     {pairwise_combine(half, next)};
      const T           right    {pairwise_combine(count - half, next)};
      return left + right;
    }

    /*!
     * \brief \ref pairwise_sum of \p count contiguous values on the threads, to the bit: the tree's subtrees of at most
     *        \ref pairwise_leaf values summed in parallel, each as pairwise_sum sums it, then added in the tree's order.
     *        The subtrees follow from the count alone. Four subtrees or fewer: on the caller (2¹⁶ doubles, ten AVX-512
     *        cores: 11.7 µs alone, 14.5 shared; 2²⁰ 247 → 44 µs, 2²⁴ 12.5 → 2.2 ms). Where \p ld is not 0 the values
     *        are a matrix's rows of \p cols values \p ld apart, in row-major order (\ref pairwise_sum_apart).
     */
    template <typename T>
    [[nodiscard]] T parallel_pairwise_sum(const T*    first,
                                          std::size_t count,
                                          std::size_t cols = 0,
                                          std::size_t ld   = 0)
    {
      const auto run = [&](std::size_t start, std::size_t length) {
                         if (ld == 0) {
                           return pairwise_sum(first + start, length, 1);
                         }
                         rows_apart_cursor<T> at {first + ((start / cols) * ld), start % cols};
                         return pairwise_sum_apart(at, length, cols, ld);
                       };
      if (count <= 4 * pairwise_leaf) {
        return run(0, count);
      }
      std::vector<std::size_t> lengths;
      pairwise_leaves<T>(count, lengths);
      std::vector<std::size_t> starts(lengths.size());
      std::exclusive_scan(lengths.begin(), lengths.end(), starts.begin(), std::size_t {0});
      buffer<T> sums(lengths.size());
      parallel_for(lengths.size(), pairwise_leaf, [&](std::size_t leaf) { sums[leaf] = run(starts[leaf], lengths[leaf]); });
      const T* next {sums.data()};
      return pairwise_combine(count, next);
    }

    //! \brief `sums[q] += next[q]` for \p width elements.
    template <typename T>
    void add_row(T*          sums,
                 const T*    next,
                 std::size_t width) noexcept
    {
      for (std::size_t q {0}; q < width; ++q) {
        sums[q] += next[q];
      }
    }

    /*!
     * \brief \ref add_row of complex numbers, their parts added as reals (their array access, [complex.numbers]): each
     *        sum's the same additions, which Clang vectorised for `double` alone (160 × 709 complex128 summed along the
     *        first axis: 50.9 µs, NumPy 36.1).
     */
    template <split_complex C>
    void add_row(C*          sums,
                 const C*    next,
                 std::size_t width) noexcept
    {
      using real_type = typename C::value_type;
      auto* const       to   {reinterpret_cast<real_type*>(sums)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number's array access
      const auto* const from {reinterpret_cast<const real_type*>(next)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
      for (std::size_t q {0}; q < 2 * width; ++q) {
        to[q] += from[q];
      }
    }

    /*!
     * \brief \ref pairwise_sum of \p width neighbouring columns at once, into \p out: column `q`'s sum that of
     *        `pairwise_sum(first + q, count, stride)`, to the bit, each step adding a whole row of the columns
     *        (contiguous, \p stride apart) where a column was walked down \p stride at a time.
     */
    template <typename T>
    void pairwise_sum_rows(const T*    first,
                           std::size_t count,
                           std::size_t stride,
                           std::size_t width,
                           T*          out)
    {
      using tree = pairwise_tree<T>;
      constexpr std::size_t lanes {tree::lanes};
      constexpr std::size_t block {tree::block};
      const auto            row = [&](std::size_t i) { return first + (i * stride); };
      if (count < lanes) {
        std::fill_n(out, width, T {});
        for (std::size_t i {0}; i < count; ++i) {
          add_row(out, row(i), width);
        }
        return;
      }
      if (count <= block) {
        buffer<T> partial(lanes * width); // every element written before it is read
        for (std::size_t j {0}; j < lanes; ++j) {
          std::copy_n(row(j), width, partial.data() + (j * width));
        }
        std::size_t i {lanes};
        for (; i < count - (count % lanes); i += lanes) {
          for (std::size_t j {0}; j < lanes; ++j) {
            add_row(partial.data() + (j * width), row(i + j), width);
          }
        }
        const T* const p {partial.data()};
        for (std::size_t q {0}; q < width; ++q) {
          out[q] = tree::combine(p + q, width);
        }
        for (; i < count; ++i) {
          add_row(out, row(i), width);
        }
        return;
      }
      const std::size_t half {tree::half(count)};
      buffer<T>         second(width);
      pairwise_sum_rows(first, half, stride, width, out);
      pairwise_sum_rows(row(half), count - half, stride, width, second.data());
      for (std::size_t q {0}; q < width; ++q) {
        out[q] = out[q] + second[q];
      }
    }

    //! \brief The columns \ref pairwise_sum_rows sums at once: its partial sums of eight rows, 32 KiB of doubles,
    //!        stay in the L1 cache.
    inline constexpr std::size_t pairwise_columns {512};

    /*!
     * \brief The pairwise sums of \p outer blocks of \p count rows of \p inner elements (row-major), each
     *        column of a block summed down its rows, into \p out (`outer × inner`): one column at a time where
     *        \p inner is 1, else by rows (\ref pairwise_sum_rows), the same bits. The blocks, and their runs of
     *        \ref pairwise_columns columns, shared among the threads: each sum computed alike by whichever thread.
     *        A block's rows lie \p row elements apart (\p inner where 0) and the blocks \p block apart (`count`
     *        rows where 0): a matrix of rows `ld` apart summed along its rows is `ld` blocks apart of one row each,
     *        along its columns one block of rows `ld` apart. Where \p inner is 1 a block's row is one element apart.
     */
    template <typename T>
    void pairwise_sums(const T*    data,
                       std::size_t outer,
                       std::size_t count,
                       std::size_t inner,
                       T*          out,
                       std::size_t row   = 0,
                       std::size_t block = 0)
    {
      const std::size_t apart {row == 0 ? inner : row};
      const std::size_t step  {block == 0 ? count * apart : block};
      const std::size_t runs  {(inner + pairwise_columns - 1) / pairwise_columns}; // a block's runs of columns
      parallel_for(outer * runs, count * std::min(inner, pairwise_columns), [&](std::size_t task) {
                     const std::size_t o    {task / runs};
                     const T* const    base {data + (o * step)};
                     if (inner == 1) {
                       out[o] = parallel_pairwise_sum(base, count);
                       return;
                     }
                     const std::size_t q {(task % runs) * pairwise_columns};
                     pairwise_sum_rows(base + q, count, apart, std::min(pairwise_columns, inner - q), out + (o * inner) + q);
                   });
    }

    //! \brief Is \p ch an ASCII letter (a valid index label)?
    [[nodiscard]] inline bool is_label(char ch)
    {
      return std::isalpha(static_cast<unsigned char>(ch)) != 0;
    }

    //! \brief Splits an einsum left-hand side into per-operand subscripts.
    [[nodiscard]] inline std::vector<std::string> split_inputs(const std::string& lhs)
    {
      std::vector<std::string> groups;
      std::string              current;
      for (const char ch : lhs) {
        if (ch == ',') {
          groups.push_back(current);
          current.clear();
        }
        else if (is_label(ch)) {
          current.push_back(ch);
        }
        else {
          throw einsum_error("einsum: invalid character in input subscripts");
        }
      }
      groups.push_back(current);
      return groups;
    }

    /*!
     * \brief Matrix product `C(M×N) = A(M×K) · B(K×N)`, row-major.
     *
     * The fast path for a plain two-operand single-contraction einsum (matmul, matrix–vector, dot), by
     * \ref detail::gemm. Every element of C is summed in ascending order of the contraction, the
     * general engine's order, so no tolerance changes.
     */
    template <typename T>
    [[nodiscard]] tensor<T> tile_gemm(const T*                 a,
                                      std::size_t              lda,
                                      const T*                 b,
                                      std::size_t              ldb,
                                      std::size_t              rows,
                                      std::size_t              inner,
                                      std::size_t              cols,
                                      std::vector<std::size_t> out_shape)
    {
      buffer<T> c(rows * cols); // the caller routes only an output of two elements or more here
      gemm(rows, cols, inner, a, lda, b, ldb, c.data(), cols, c_start::zero);
      return tensor<T> {std::move(out_shape), std::move(c)};
    }

    //! \brief The columns a thread takes of a vector times a matrix: each of its rows added to them in order.
    inline constexpr std::size_t vector_chunk {128};

    //! \brief The real multiply-adds of a term `a · b` of `T`, as \ref parallel_for counts work: four for a complex one.
    template <typename T>
    inline constexpr std::size_t term_work {is_complex_number<T> ? 4 : 1};

    //! \brief The columns of B one task of \ref vector_times_columns sums together: their sums' chains interleaved,
    //!        each waiting on its own last addition.
    inline constexpr std::size_t strided_columns {8};

    //! \brief `sum += f · x` of \ref strided_column_group, one fused multiply-add.
    template <typename T>
    void add_column_term(std::true_type /*fused*/,
                         T&       sum,
                         const T& f,
                         const T& x)
    {
      sum = std::fma(f, x, sum);
    }

    //! \brief `sum += f · x` of \ref strided_column_group, as \ref gemm_rows' plain loop rounds a term where it fuses
    //!        none (\ref rounded_apart_add, a complex product's infinities recovered as the library's).
    template <typename T>
    void add_column_term(std::false_type /*fused*/,
                         T&       sum,
                         const T& f,
                         const T& x)
    {
      sum = rounded_apart_add(sum, f, x);
    }

    //! \brief Columns \p j to `j + Width` of \ref vector_times_columns into \p y, their sums held through the rows: each
    //!        term one fused multiply-add where \p Fused (as \ref add_product adds each row on the arm64 fused paths),
    //!        else \ref add_one_product.
    template <std::size_t Width, bool Fused = false, typename T>
    void strided_column_group(const T*    a,
                              const T*    b,
                              std::size_t row_step,
                              std::size_t column_step,
                              std::size_t inner,
                              std::size_t j,
                              T*          y)
    {
      std::array<T, Width> sums {};
      for (std::size_t k {0}; k < inner; ++k) {
        const T        f   {a[k]};
        const T* const row {b + (k * row_step) + (j * column_step)};
        for (std::size_t c {0}; c < Width; ++c) {
          add_column_term(std::bool_constant<Fused> {}, sums[c], f, row[c * column_step]);
        }
      }
      std::copy(sums.begin(), sums.end(), y + j);
    }

    /*!
     * \brief \ref canonical_product's vector \p a (\p inner) times a matrix \p b whose element `B[k][j]` is
     *        `b[(k · row_step) + (j · column_step)]`: each element of the product the sum canonical_product forms,
     *        `a[k] · B[k][j]` added in ascending order of `k` with \ref add_product's arithmetic (\ref
     *        add_one_product), so the same bits; \ref strided_columns columns' sums held at once, where add_product
     *        stores and reloads them for every row of B.
     */
    template <typename T, bool Fused = false>
    [[nodiscard]] buffer<T> vector_times_columns(const T*    a,
                                                 const T*    b,
                                                 std::size_t row_step,
                                                 std::size_t column_step,
                                                 std::size_t inner,
                                                 std::size_t cols)
    {
      static_assert(strided_columns == 8, "the switch below names each narrower last group");
      buffer<T> y(cols);
      parallel_for((cols + vector_chunk - 1) / vector_chunk, term_work<T> * inner * vector_chunk, [&](std::size_t chunk) {
                     const std::size_t last {std::min((chunk + 1) * vector_chunk, cols)};
                     std::size_t j {chunk * vector_chunk};
                     for (; j + strided_columns <= last; j += strided_columns) {
                       strided_column_group<strided_columns, Fused>(a, b, row_step, column_step, inner, j, y.data());
                     }
                     switch (last - j) {
                       case 1: strided_column_group<1, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 2: strided_column_group<2, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 3: strided_column_group<3, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 4: strided_column_group<4, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 5: strided_column_group<5, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 6: strided_column_group<6, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       case 7: strided_column_group<7, Fused>(a, b, row_step, column_step, inner, j, y.data()); break;
                       default: break; // a whole number of groups
                     }
                   });
      return y;
    }

    //! \brief \ref vector_times_columns for `float`: each term as \ref gemm_rows rounds it, fused on the x86-64 AVX paths
    //!        (`avx2_strided_columns`) and on arm64's NEON and AMX paths, elsewhere the template's arithmetic.
    [[nodiscard]] inline buffer<float> vector_times_columns(const float* a,
                                                            const float* b,
                                                            std::size_t  row_step,
                                                            std::size_t  column_step,
                                                            std::size_t  inner,
                                                            std::size_t  cols)
    {
      [[maybe_unused]] const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_X86_COMPILED
      if (path == gemm_path::avx2 || path == gemm_path::avx512) {
        buffer<float> y(cols);
        parallel_for((cols + vector_chunk - 1) / vector_chunk, inner * vector_chunk, [&](std::size_t chunk) {
                       avx2_strided_columns(a, b, row_step, column_step, inner, chunk * vector_chunk, std::min((chunk + 1) * vector_chunk, cols), y.data());
                     });
        return y;
      }
#endif
#ifdef NUMERICAL_NEON_COMPILED
      if (path == gemm_path::neon || path == gemm_path::amx) {
        return vector_times_columns<float, true>(a, b, row_step, column_step, inner, cols);
      }
#endif
      return vector_times_columns<float>(a, b, row_step, column_step, inner, cols);
    }

    //! \brief \ref vector_times_columns for `double`: on the x86-64 fused paths, where \ref add_product adds each row by
    //!        fused multiply-adds, by `avx2_strided_columns`; on the arm64 NEON and AMX paths, where it does too, by
    //!        fused terms; elsewhere the template's arithmetic.
    [[nodiscard]] inline buffer<double> vector_times_columns(const double* a,
                                                             const double* b,
                                                             std::size_t   row_step,
                                                             std::size_t   column_step,
                                                             std::size_t   inner,
                                                             std::size_t   cols)
    {
      [[maybe_unused]] const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_X86_COMPILED
      if (path == gemm_path::avx2 || path == gemm_path::avx512) {
        buffer<double> y(cols);
        parallel_for((cols + vector_chunk - 1) / vector_chunk, inner * vector_chunk, [&](std::size_t chunk) {
                       avx2_strided_columns(a, b, row_step, column_step, inner, chunk * vector_chunk, std::min((chunk + 1) * vector_chunk, cols), y.data());
                     });
        return y;
      }
#endif
#ifdef NUMERICAL_NEON_COMPILED
      if (path == gemm_path::neon || path == gemm_path::amx) {
        return vector_times_columns<double, true>(a, b, row_step, column_step, inner, cols);
      }
#endif
      return vector_times_columns<double>(a, b, row_step, column_step, inner, cols);
    }

#ifdef NUMERICAL_X86_COMPILED
    //! \brief The depth of one panel of the x86-64 complex tile of \p C: `gemm_kc` parts of each operand's rows.
    template <split_complex C>
    inline constexpr std::size_t complex_tile_depth {std::is_same_v<C, std::complex<double>> ? gemm_kc / 2 : gemm_kc};

    static_assert(complex_tile_depth<std::complex<double>> == avx2_complex_tile_kernel::depth
                  && complex_tile_depth<std::complex<double>> == avx512_complex_tile_kernel::depth
                  && complex_tile_depth<std::complex<float>> == avx2_complex_tile_kernel_f32::depth
                  && complex_tile_depth<std::complex<float>> == avx512_complex_tile_kernel_f32::depth,
                  "avx2_complex_row_panels sums by the complex tiles' panels");
#endif

    //! \brief The columns of a task of \ref complex_vector_times_columns divide: the most its kernels hold in registers
    //!        at once (sixteen NEON registers of complex `float`).
    inline constexpr std::size_t complex_row_columns {32};

    /*!
     * \brief The complex vector \p a (\p inner) times a matrix \p b whose element `B[k][j]` is
     *        `b[(k · row_step) + (j · column_step)]`, each element of the product rounded as the path's complex
     *        product rounds it (\ref complex_terms, past \c complex_term::compiler): so the bits of its row in any
     *        product of a matrix by B. On the x86-64 complex tiles by their panels (`avx2_complex_row_panels`), on
     *        arm64 by `gemm_split`'s blocks (`split_row_columns`).
     */
    template <split_complex C>
    [[nodiscard]] buffer<C> complex_vector_times_columns(const C*    a,
                                                         const C*    b,
                                                         std::size_t row_step,
                                                         std::size_t column_step,
                                                         std::size_t inner,
                                                         std::size_t cols)
    {
      if (inner == 0) {
        return buffer<C>(cols, C {});
      }
      // Columns a task: a share of them for each thread, a whole number of complex_row_columns, at most vector_chunk;
      // a narrow B then shared out where one chunk would keep it on one thread.
      const std::size_t share {(cols + max_threads() - 1) / max_threads()};
      const std::size_t width {std::clamp(((share + complex_row_columns - 1) / complex_row_columns) * complex_row_columns, complex_row_columns, vector_chunk)};
      buffer<C>         y(cols);
      parallel_for((cols + width - 1) / width, term_work<C> * inner * width, [&](std::size_t chunk) {
                     const std::size_t first {chunk * width};
                     const std::size_t last {std::min(first + width, cols)};
#ifdef NUMERICAL_X86_COMPILED
                     using R = typename C::value_type;
                     avx2_complex_row_panels(reinterpret_cast<const R*>(a),                             // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
                                             reinterpret_cast<const R*>(b + (first * column_step)),     // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
                                             row_step, column_step, inner, complex_tile_depth<C>, last - first,
                                             reinterpret_cast<R*>(y.data() + first));                   // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
#else
#  ifdef NUMERICAL_NEON_COMPILED
                     if (column_step == 1) {
                       neon_split_row_columns(a, b, row_step, inner, first, last, y.data());
                       return;
                     }
#  endif
                     split_row_columns(a, b, row_step, column_step, inner, first, last, y.data());
#endif
                   });
      return y;
    }

    //! \brief \ref vector_times_columns of a matrix given as its transpose \p bt (`cols × inner`, its rows \p ldbt
    //!         apart, B's columns); a complex one past \c complex_term::compiler by \ref complex_vector_times_columns.
    template <typename T>
    [[nodiscard]] buffer<T> vector_times_transposed(const T*    a,
                                                    const T*    bt,
                                                    std::size_t ldbt,
                                                    std::size_t inner,
                                                    std::size_t cols)
    {
      if constexpr (split_complex<T>) {
        if (complex_terms() != complex_term::compiler) {
          return complex_vector_times_columns(a, bt, 1, ldbt, inner, cols);
        }
      }
      return vector_times_columns(a, bt, 1, ldbt, inner, cols);
    }

    //! \brief `y[j] += Σₖ a[k] · b[(k · ldb) + j]` for \p count columns, B's \p inner rows added in order to a vector
    //!        times a matrix by \ref add_product, an integer's exact.
    template <typename T>
    void add_row_terms(T*          y,
                       const T*    a,
                       const T*    b,
                       std::size_t ldb,
                       std::size_t inner,
                       std::size_t count)
    {
      for (std::size_t k {0}; k < inner; ++k) {
        add_product(y, a[k], b + (k * ldb), count);
      }
    }

#ifdef NUMERICAL_NEON_COMPILED
    /*!
     * \brief `add_row_terms` of `double` on arm64: \p y's elements held in registers through every row of B, each the
     *        same fused terms in the same order as \ref neon_scaled_add's row after row, `fma(−(−a[k]), b, y)` by
     *        \ref neon_subtract_products, the negations exact. \p y read and written once, where each row read and
     *        wrote it: 1 × 406 by 406 × 583 on one M1 Pro core 50.5 → 35.9 µs.
     */
    inline void neon_add_row_terms(double*       y,
                                   const double* a,
                                   const double* b,
                                   std::size_t   ldb,
                                   std::size_t   inner,
                                   std::size_t   count)
    {
      std::vector<double> negated(inner);
      for (std::size_t k {0}; k < inner; ++k) {
        negated[k] = -a[k];
      }
      neon_subtract_products(y, negated.data(), b, ldb, inner, count);
    }

    //! \brief `add_row_terms` of `float` on arm64: \ref neon_scaled_add row after row.
    inline void neon_add_row_terms(float*       y,
                                   const float* a,
                                   const float* b,
                                   std::size_t  ldb,
                                   std::size_t  inner,
                                   std::size_t  count)
    {
      for (std::size_t k {0}; k < inner; ++k) {
        neon_scaled_add(y, b + (k * ldb), a[k], count);
      }
    }

#endif

    //! \brief `add_row_terms` of a floating-point `T`: each term as \ref gemm_rows rounds it (`rows_terms_fuse`),
    //!        so a vector times a matrix has the bits of its row in a product of a matrix by it; the path read once.
    template <std::floating_point T>
    void add_row_terms(T*          y,
                       const T*    a,
                       const T*    b,
                       std::size_t ldb,
                       std::size_t inner,
                       std::size_t count)
    {
      [[maybe_unused]] const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_X86_COMPILED
      if (path == gemm_path::avx2 || path == gemm_path::avx512) {
        for (std::size_t k {0}; k < inner; ++k) {
          if constexpr (std::is_same_v<T, double>) {
            add_product(y, a[k], b + (k * ldb), count); // fused there, AVX-512's own where it runs
          }
          else {
            avx2_scaled_add(y, b + (k * ldb), a[k], count);
          }
        }
        return;
      }
#endif
#ifdef NUMERICAL_NEON_COMPILED
      if (path == gemm_path::neon || path == gemm_path::amx) {
        neon_add_row_terms(y, a, b, ldb, inner, count);
        return;
      }
#endif
      for (std::size_t k {0}; k < inner; ++k) {
        const T        f   {a[k]};
        const T* const row {b + (k * ldb)};
        for (std::size_t j {0}; j < count; ++j) {
          y[j] = rounded_apart_add(y[j], f, row[j]);
        }
      }
    }

    //! \brief Whether every part of \p count complex numbers from \p x is finite.
    template <split_complex C>
    [[nodiscard]] bool parts_finite(const C*    x,
                                    std::size_t count) noexcept
    {
      bool finite {true};
      for (std::size_t i {0}; i < count; ++i) {
        finite &= std::isfinite(x[i].real()) && std::isfinite(x[i].imag());
      }
      return finite;
    }

    /*!
     * \brief `add_row_terms` of complex numbers as \ref gemm_rows' plain loop rounds them (\ref rounded_apart_add): a
     *        row by \ref add_product's vectors where its factor and itself are finite, whose products are then the
     *        library's (both of a product's parts are NaN only from an infinite or NaN operand); else term by term, the
     *        library recovering a product of infinities.
     */
    template <split_complex C>
    void add_row_terms(C*          y,
                       const C*    a,
                       const C*    b,
                       std::size_t ldb,
                       std::size_t inner,
                       std::size_t count)
    {
      for (std::size_t k {0}; k < inner; ++k) {
        const C        f   {a[k]};
        const C* const row {b + (k * ldb)};
        if (std::isfinite(f.real()) && std::isfinite(f.imag()) && parts_finite(row, count)) {
          add_product(y, f, row, count);
          continue;
        }
        for (std::size_t j {0}; j < count; ++j) {
          y[j] = rounded_apart_add(y[j], f, row[j]);
        }
      }
    }

    /*!
     * \brief The columns under which \ref canonical_product sums a vector times a matrix by \ref vector_times_columns,
     *        the same bits as its rows added in order: below it faster for every type from a depth of a hundred (a few
     *        nanoseconds either way under it), from it slower for a real type. On x86-64 the rows' vectors of eight
     *        `float` (AVX2) make the rows' loop the faster sooner.
     */
#if defined(__aarch64__) || defined(_M_ARM64)
    inline constexpr std::size_t column_sums_below {16};
#else
    inline constexpr std::size_t column_sums_below {9};
#endif

    /*!
     * \brief The product of the row-major `rows × inner` \p a and `inner × cols` \p b, shaped \p out_shape: the
     *        canonical two-operand contraction of \ref einsum_impl (a matrix times a vector, a vector times a
     *        matrix, a matrix product, a dot product). A matrix's rows lie \p lda (\p a) and \p ldb (\p b) apart,
     *        each row's elements together; a vector's elements together (\p b of one column: \p ldb then 1).
     */
    template <typename T>
    [[nodiscard]] tensor<T> canonical_product(const T*                 a,
                                              std::size_t              lda,
                                              const T*                 b,
                                              std::size_t              ldb,
                                              std::size_t              rows,
                                              std::size_t              inner,
                                              std::size_t              cols,
                                              std::vector<std::size_t> out_shape)
    {
      if (cols == 1 && rows > 1 && inner != 0) { // a matrix times a vector: each row's dot product, as "i,i->"
        buffer<T> y(rows);
        matrix_times_vector(a, lda, rows, inner, b, y.data());
        return tensor<T> {std::move(out_shape), std::move(y)};
      }
      if (rows == 1 && cols > 1 && inner != 0) { // a vector times a matrix: its rows scaled and added in order
        if constexpr (split_complex<T>) {
          if (complex_terms() != complex_term::compiler) { // the terms of the path's complex product
            return tensor<T> {std::move(out_shape), complex_vector_times_columns(a, b, ldb, 1, inner, cols)};
          }
        }
        if (cols < column_sums_below) {          // a narrow one: its columns' sums held instead, the same bits
          return tensor<T> {std::move(out_shape), vector_times_columns(a, b, ldb, 1, inner, cols)};
        }
        buffer<T> y(cols, T {});
        parallel_for((cols + vector_chunk - 1) / vector_chunk, term_work<T> * inner * vector_chunk, [&](std::size_t chunk) {
                       const std::size_t first {chunk * vector_chunk};
                       const std::size_t count {std::min(vector_chunk, cols - first)};
                       add_row_terms(y.data() + first, a, b + first, ldb, inner, count);
                     });
        return tensor<T> {std::move(out_shape), std::move(y)};
      }
      if (rows * cols != 1) { // the product, an empty one included; a single element is one dot product
        return tile_gemm<T>(a, lda, b, ldb, rows, inner, cols, std::move(out_shape));
      }
      return tensor<T> {std::move(out_shape), buffer<T> {chunked_dot(a, b, inner)}};
    }

    /*!
     * \brief einsum of one row-major operand \p data (\p shape, labelled \p in, \p distinct labels in all) whose last
     *        two labels are one (…ii), the others each once and \p output those in order, with that label (…ii->…i,
     *        each matrix's diagonal) or without (…ii->…, its sum by pairwise halving, as \ref pairwise_sums adds a
     *        run: the same bits as trace's sum of the diagonal). None for any other spec.
     */
    template <typename T>
    [[nodiscard]] std::optional<tensor<T>> diagonal_labels(const std::string&              in,
                                                           const std::string&              output,
                                                           std::size_t                     distinct,
                                                           const std::vector<std::size_t>& shape,
                                                           const T*                        data)
    {
      const std::size_t rank {in.size()};
      if (distinct + 1 != rank || in[rank - 1] != in[rank - 2]) { // a rank of 2 or more, its other labels once
        return std::nullopt;
      }
      const std::string batch {in.substr(0, rank - 2)};
      const bool        kept  {output == batch + in[rank - 1]};
      if (!kept && output != batch) {
        return std::nullopt;
      }
      const std::size_t        n     {shape[rank - 1]};
      const std::size_t        outer {element_count(shape.begin(), shape.end() - 2)};
      std::vector<std::size_t> out_shape(shape.begin(), shape.end() - 2);
      buffer<T>                along(outer * n);
      for (std::size_t b {0}; b < outer; ++b) {
        for (std::size_t i {0}; i < n; ++i) {
          along[(b * n) + i] = data[(b * n * n) + (i * (n + 1))];
        }
      }
      if (kept) {
        out_shape.push_back(n);
        return tensor<T> {std::move(out_shape), std::move(along)};
      }
      buffer<T> sums(outer, T {});
      if (n > 0) {
        pairwise_sums(along.data(), outer, n, 1, sums.data());
      }
      return tensor<T> {std::move(out_shape), std::move(sums)};
    }

    /*!
     * \brief einsum of one row-major operand \p data (\p shape, its axes labelled \p in, each label once) into the
     *        labels \p output, where those it sums are one run of its axes and \p output the others in order (ij->i,
     *        ij->, ij->j, ijk->ik): each output element the sum of evenly spaced elements, by pairwise halving as sum()
     *        adds them (\ref pairwise_sums), where einsum's general loop added them one after another. None for any
     *        other spec (nothing summed, the summed labels apart, the output reordered). \p ld, where not 0, is the
     *        distance between a matrix's rows (a NumPy array of every other row) for a sum over one of its two axes or
     *        both.
     */
    template <typename T>
    [[nodiscard]] std::optional<tensor<T>> sum_over_run(const std::string&              in,
                                                        const std::string&              output,
                                                        const std::vector<std::size_t>& shape,
                                                        const T*                        data,
                                                        std::size_t                     ld = 0)
    {
      const std::size_t first {in.find_first_not_of(output)};
      if (first == std::string::npos) {
        return std::nullopt; // nothing summed: a permutation, or the operand itself
      }
      const std::size_t next {in.find_first_of(output, first)};
      const std::size_t past {next == std::string::npos ? in.size() : next};
      if (in.substr(0, first) + in.substr(past) != output) {
        return std::nullopt;
      }
      std::vector<std::size_t> out_shape;
      for (std::size_t k {0}; k < in.size(); ++k) {
        if (k < first || k >= past) {
          out_shape.push_back(shape[k]);
        }
      }
      // The result's elements: none where a kept extent is 0, whatever the others (each part then 0); else their
      // checked product, which bounds the parts, and the run's with them the operand's.
      const std::size_t kept  {element_count(out_shape.begin(), out_shape.end())};
      if (kept == 0) {
        return tensor<T> {std::move(out_shape), buffer<T> {}};
      }
      const auto        begin {shape.begin()};
      const std::size_t outer {element_count(begin, begin + static_cast<std::ptrdiff_t>(first))};
      const std::size_t run   {element_count(begin + static_cast<std::ptrdiff_t>(first), begin + static_cast<std::ptrdiff_t>(past))};
      const std::size_t inner {element_count(begin + static_cast<std::ptrdiff_t>(past), shape.end())};
      buffer<T>         sums(kept); // the tensor's own storage, moved in
      if (ld != 0 && out_shape.empty()) { // a matrix of rows ld apart summed whole: its rows taken in turn
        sums[0] = parallel_pairwise_sum(data, run, std::max<std::size_t>(1, shape[1]), ld);
      }
      else if (ld != 0 && first == 0) {   // summed down its columns: one block of rows ld apart
        pairwise_sums(data, outer, run, inner, sums.data(), ld);
      }
      else if (ld != 0) {                 // along its rows: blocks ld apart, of one row each
        pairwise_sums(data, outer, run, inner, sums.data(), 0, ld);
      }
      else {
        pairwise_sums(data, outer, run, inner, sums.data());
      }
      return tensor<T> {std::move(out_shape), std::move(sums)};
    }

    /*!
     * \brief The elements of \p data, whose axes carry the labels \p from (extents in \p sizes), laid out row-major
     *        along the labels \p to, a permutation of \p from that differs from it (so at least one label): a transpose
     *        of the last two labels by tiles, each slice of the leading ones; any other row by row of \p to's last
     *        label, a strided sweep. The threads share the work. \p data holds \p count elements, the product of the
     *        extents; a matrix (two labels) may have its rows \p ld elements apart (a NumPy array of every other row),
     *        0 for contiguous ones.
     */
    template <typename T>
    [[nodiscard]] buffer<T> permuted(const T*                           data,
                                     std::size_t                        count,
                                     const std::string&                 from,
                                     const std::string&                 to,
                                     const std::map<char, std::size_t>& sizes,
                                     std::size_t                        ld)
    {
      buffer<T> out(count); // every element written below
      if (count == 0) {
        return out;
      }
      const std::size_t lead {to.size() - 2}; // the leading axes a transpose of the last two keeps
      if (to.compare(0, lead, from, 0, lead) == 0) { // the leading labels kept: the last two exchanged, `to` differing from `from`
        // A transpose of the last two axes, each slice of the leading ones by tiles, each read and written in the cache;
        // the slices' bands of rows shared among the threads.
        const std::size_t rows   {sizes.at(from[lead])};
        const std::size_t cols   {sizes.at(from[lead + 1])};
        const std::size_t apart  {ld == 0 ? cols : ld}; // the elements between one row of a slice and the next
        const std::size_t slices {count / (rows * cols)};
        const std::size_t bands  {(rows + transpose_tile - 1) / transpose_tile};
        const std::size_t piece  {transpose_piece(cols * sizeof(T), rows * sizeof(T))};
        parallel_for(slices * bands, transpose_tile * cols, [&](std::size_t task) {
                       const std::size_t slice {task / bands};
                       const std::size_t r0    {(task % bands) * transpose_tile};
                       const std::size_t r1    {std::min(r0 + transpose_tile, rows)};
                       const T* const    in    {data + (slice * rows * apart)};
                       T* const          into  {out.data() + (slice * rows * cols)};
                       for (std::size_t c0 {0}; c0 < cols; c0 += transpose_tile) {
                         transpose_walk(r0, r1, c0, std::min(c0 + transpose_tile, cols), piece,
                                        [&](std::size_t r, std::size_t c) { into[(c * rows) + r] = in[(r * apart) + c]; });
                       }
                     });
        return out;
      }
      const std::size_t           rank {to.size()};
      std::map<char, std::size_t> source; // each label's stride in data
      std::size_t                 step {1};
      for (std::size_t axis {from.size()}; axis-- > 0;) {
        source[from[axis]]  = step;
        step               *= sizes.at(from[axis]);
      }
      std::vector<std::size_t> stride(rank);
      std::vector<std::size_t> extent(rank);
      for (std::size_t axis {0}; axis < rank; ++axis) {
        stride[axis] = source.at(to[axis]);
        extent[axis] = sizes.at(to[axis]);
      }
      // Each row of the result along its last label from its own index (its outer labels' strides summed), a strided
      // sweep; the rows shared among the threads.
      const std::size_t inner {extent[rank - 1]};
      const std::size_t sweep {stride[rank - 1]};
      parallel_for(count / inner, memory_element_weight * inner, [&](std::size_t row) {
                     std::size_t rest   {row};
                     std::size_t offset {0};
                     for (std::size_t axis {rank - 1}; axis-- > 0;) {
                       offset += (rest % extent[axis]) * stride[axis];
                       rest   /= extent[axis];
                     }
                     for (std::size_t i {0}; i < inner; ++i) {
                       out[(row * inner) + i] = data[offset + (i * sweep)];
                     }
                   });
      return out;
    }

    //! \brief \ref permuted of a buffer's elements.
    template <typename T>
    [[nodiscard]] buffer<T> permuted(const buffer<T>&                   data,
                                     const std::string&                 from,
                                     const std::string&                 to,
                                     const std::map<char, std::size_t>& sizes)
    {
      return permuted(data.data(), data.size(), from, to, sizes);
    }

    //! \brief The elements of an operand of \ref einsum_pair, row-major along its labels: a tensor's, or an array's read
    //!        where it lies.
    template <typename T>
    struct operand_span
    {
      const T*    data;  //!< The first element.
      std::size_t count; //!< The elements, the product of the extents.
    };

    /*!
     * \brief `std::fma(p, q, +0)` without the instruction (in code built for any x86-64, `std::fma` is a call to the
     *        library, 40 000 elements of an outer product 18 → 114 µs on four AVX2 cores): the rounded product, which
     *        keeps the sign of a product that underflows to zero, plus +0 where an operand is zero, as the fused sum
     *        of an exact zero product and +0 is.
     */
    template <std::floating_point T>
    [[nodiscard]] inline T fused_from_zero(T p,
                                           T q) noexcept
    {
      const T product {p * q};
#ifdef NUMERICAL_X86_COMPILED
      // One comparison, then −0 added (which leaves every number as it is) or +0 (which turns a zero +0): GCC
      // vectorizes it, where it kept `p == 0 || q == 0` a branch per element (einsum `ij,j->ij` of 30 × 134 on eight
      // AVX2 cores, 9.8 → 5.5 µs). On arm64 the two comparisons are the faster (Clang, 40 200 elements: 9.8 µs
      // against 12.8).
      return product + (std::min(detail::libm::abs(p), detail::libm::abs(q)) == T {} ? T {} : -T {});
#else
      return p == T {} || q == T {} ? product + T {} : product;
#endif
    }

    //! \brief `0 + p·q` of complex numbers as the x86-64 complex tiles round it (\c complex_term::tiles): each part's
    //!        product from zero, their difference and their sum, each added to 0.
    template <std::floating_point R>
    [[nodiscard]] inline std::complex<R> tile_product(const std::complex<R>& p,
                                                      const std::complex<R>& q) noexcept
    {
      const R re {fused_from_zero(p.real(), q.real()) - fused_from_zero(p.imag(), q.imag())};
      const R im {fused_from_zero(p.real(), q.imag()) + fused_from_zero(p.imag(), q.real())};
      return {R {} + re, R {} + im};
    }

    //! \brief `0 + p·q` of complex numbers as arm64's real kernel rounds it (\c complex_term::split), a product of
    //!        `[Re p | −Im p]` by `[[Re q, Im q], [Im q, −Re q]]`: each part's first product from zero, the second fused
    //!        into it.
    template <std::floating_point R>
    [[nodiscard]] inline std::complex<R> split_product(const std::complex<R>& p,
                                                       const std::complex<R>& q) noexcept
    {
      return {std::fma(-p.imag(), q.imag(), fused_from_zero(p.real(), q.real())),
              std::fma(-p.imag(), -q.real(), fused_from_zero(p.real(), q.imag()))};
    }

    //! \brief The products that sum nothing of \ref each_product, \p x and \p y broadcast against each other (\ref
    //!        broadcast_into), for a real or integer `T`: a fused first term where \ref gemm_rows fuses one (\ref
    //!        rows_terms_fuse), else as the compiler rounds `0 + x·y`.
    template <typename T>
    requires std::is_arithmetic_v<T>
    [[nodiscard]] tensor<T> each_rounded(const T*                        x,
                                         const std::vector<std::size_t>& x_shape,
                                         const T*                        y,
                                         const std::vector<std::size_t>& y_shape)
    {
      if constexpr (std::is_floating_point_v<T>) { // gemm_rows fuses no integer's terms
        if (rows_terms_fuse<T>()) {
          return broadcast_into(x, x_shape, y, y_shape, [](T p, T q) { return fused_from_zero(p, q); });
        }
      }
      return broadcast_into(x, x_shape, y, y_shape, [](T p, T q) { return rounded_apart_add(T {}, p, q); });
    }

    //! \brief \ref each_rounded for complex numbers: as the path's complex product rounds a first term (\ref complex_terms).
    template <split_complex T>
    [[nodiscard]] tensor<T> each_rounded(const T*                        x,
                                         const std::vector<std::size_t>& x_shape,
                                         const T*                        y,
                                         const std::vector<std::size_t>& y_shape)
    {
      if (complex_terms() != complex_term::compiler) {
#ifdef NUMERICAL_X86_COMPILED
        return broadcast_into(x, x_shape, y, y_shape, [](const T& p, const T& q) { return tile_product(p, q); });
#else
        return broadcast_into(x, x_shape, y, y_shape, [](const T& p, const T& q) { return split_product(p, q); });
#endif
      }
      return broadcast_into(x, x_shape, y, y_shape, [](const T& p, const T& q) { return rounded_apart_add(T {}, p, q); });
    }

    //! \brief The element types `each_product` takes: those `each_rounded` rounds as a product of depth one.
    template <typename T>
    concept element_product = std::is_arithmetic_v<T> || split_complex<T>;

    /*!
     * \brief A batch of two-operand products that sum nothing (`ij,j->ij`, `ijk,ik->ijk`), each element of the output its operands'
     *        product added to 0 as \ref gemm_rows rounds a product's first term (`rows_terms_fuse`), a complex one as
     *        the path's complex product rounds it (\ref complex_terms): the bits of \ref contract_pair's products of depth
     *        one. Each operand's axes in the output's order (a copy only where they lie otherwise), broadcast against the
     *        other (\ref broadcast_into), where those products went one matrix product of depth one per element of the
     *        batch (1000 × 1000 times a row of 1000, six AVX2 cores: 19.7 → 0.5 ms).
     */
    template <typename T>
    [[nodiscard]] tensor<T> each_product(const std::string&                 sa,
                                         operand_span<T>                    a,
                                         const std::string&                 sb,
                                         operand_span<T>                    b,
                                         const std::string&                 output,
                                         const std::map<char, std::size_t>& sizes)
    {
      const auto in_output_order {[&](const std::string& labels, operand_span<T> t, buffer<T>& copy, std::vector<std::size_t>& shape) {
                                    std::string order;
                                    for (const char label : output) {
                                      const bool carried {labels.find(label) != std::string::npos};
                                      shape.push_back(carried ? sizes.at(label) : 1);
                                      if (carried) {
                                        order.push_back(label);
                                      }
                                    }
                                    if (order == labels) {
                                      return t.data;
                                    }
                                    copy = permuted(t.data, t.count, labels, order, sizes);
                                    return static_cast<const T*>(copy.data());
                                  }};
      buffer<T>                a_copy;
      buffer<T>                b_copy;
      std::vector<std::size_t> a_shape;
      std::vector<std::size_t> b_shape;
      const T* const           x {in_output_order(sa, a, a_copy, a_shape)};
      const T* const           y {in_output_order(sb, b, b_copy, b_shape)};
      return each_rounded(x, a_shape, y, b_shape);
    }

    /*!
     * \brief A two-operand contraction as matrix products: the labels both operands and the output carry (batch),
     *        those one operand and the output carry (free), and those both operands carry alone (summed, in
     *        ascending order, the order the general loop sums them in, so each element takes the same terms in the
     *        same order) regroup each operand as a stack of matrices, `A` as `batch × free_a × summed` and `B` as
     *        `batch × summed × free_b`, multiplied batch by batch through the packed kernel, batches in parallel;
     *        the result is laid out in the output's order; a dot product per batch by \ref dot_product. Each label of
     *        an operand once, and each in the other operand or the output: \ref einsum_impl sums an operand's own
     *        labels and reads a repeated one's diagonal first.
     */
    template <typename T>
    [[nodiscard]] tensor<T> contract_pair(const std::string&                 sa,
                                          operand_span<T>                    a,
                                          const std::string&                 sb,
                                          operand_span<T>                    b,
                                          const std::string&                 output,
                                          const std::string&                 summed,
                                          const std::map<char, std::size_t>& sizes)
    {
      std::string batch;
      std::string free_a;
      std::string free_b;
      for (const char label : output) {
        const bool in_a {sa.find(label) != std::string::npos};
        const bool in_b {sb.find(label) != std::string::npos};
        (in_a && in_b ? batch : (in_a ? free_a : free_b)).push_back(label);
      }
      if (batch + free_a + free_b != output && batch + free_b + free_a == output) {
        // The other operand first lays the result out in the output's order: the same terms in the same order
        // (each a product of the same two numbers), with no permutation of the result.
        return contract_pair(sb, b, sa, a, output, summed, sizes);
      }
      std::size_t inner {1};
      for (const char label : summed) {
        inner *= sizes.at(label);
      }
      if constexpr (element_product<T>) {
        // A batch of such products (ij,j->ij: one of depth one per row; ij,ij->ij: one per element) element by
        // element; a single one (i,j->ij, an outer product) stays one product of depth one, whose kernel the
        // processor's vectors run (four AVX2 cores, 200 by 200: 21 µs, 25 element by element in code built for any
        // x86-64).
        if (summed.empty() && !batch.empty()) {
          return each_product(sa, a, sb, b, output, sizes);
        }
      }
      const auto extent_of {[&sizes](const std::string& labels) {
                              std::size_t product {1};
                              for (const char label : labels) {
                                product = checked_mul(product, sizes.at(label));
                              }
                              return product;
                            }};
      const std::size_t    batches                                            {extent_of(batch)};
      const std::size_t    rows                                               {extent_of(free_a)};
      const std::size_t    cols                                               {extent_of(free_b)};
      const std::string    left_order                                         {batch + free_a + summed};
      const std::string    right_order                                        {batch + summed + free_b};
      const buffer<T>      left                                               {sa == left_order ? buffer<T> {} : permuted(a.data, a.count, sa, left_order, sizes)};
      const buffer<T>      right                                              {sb == right_order ? buffer<T> {} : permuted(b.data, b.count, sb, right_order, sizes)};
      const T* const       left_data                                          {sa == left_order ? a.data : left.data()};
      const T* const       right_data                                         {sb == right_order ? b.data : right.data()};
      buffer<T>            c(checked_mul(batches, checked_mul(rows, cols)));
      if (rows == 1 && cols == 1) { // a dot product per batch, as `chunked_dot` sums each chunk
        parallel_for(batches, inner, [&](std::size_t p) {
                       c[p] = dot_product(left_data + (p * inner), right_data + (p * inner), inner);
                     });
      }
      else {
        const auto product {[&](std::size_t p) {
                              gemm(rows, cols, inner, left_data + (p * rows * inner), inner, right_data + (p * inner * cols), cols,
                                   c.data() + (p * rows * cols), cols, c_start::zero);
                            }};
        if (batches < max_threads()) { // fewer than the threads: one after another, each on all of them
          for (std::size_t p {0}; p < batches; ++p) {
            product(p);
          }
        }
        else {
          parallel_for(batches, rows * cols * inner / gemm_kernel_speedup, product);
        }
      }
      std::vector<std::size_t> shape;
      for (const char label : output) {
        shape.push_back(sizes.at(label));
      }
      const std::string order {batch + free_a + free_b};
      return tensor<T> {std::move(shape), order == output ? std::move(c) : permuted(c, order, output, sizes)};
    }

    //! \brief The operands at most whose contraction order \ref contraction_path searches exhaustively; more take
    //!        the cheapest pair at each step.
    inline constexpr std::size_t exhaustive_path_operands {4};

    //! \brief One step of a contraction path: the operands at \p first and \p second of the current list, whose
    //!        result goes to the list's end.
    struct contraction_step
    {
      std::size_t first;  //!< The first operand's position.
      std::size_t second; //!< The second's, past the first.
    };

    //! \brief The labels of \p labels[\p i] and \p labels[\p j] that the output or another operand carries, in their
    //!        order of appearance, once each: what their contraction keeps.
    [[nodiscard]] inline std::string pair_keeps(const std::vector<std::string>& labels,
                                                std::size_t                     i,
                                                std::size_t                     j,
                                                const std::string&              output)
    {
      std::string elsewhere {output};
      for (std::size_t k {0}; k < labels.size(); ++k) {
        elsewhere += k == i || k == j ? std::string {} : labels[k];
      }
      std::string keep;
      for (const char label : labels[i] + labels[j]) {
        if (elsewhere.find(label) != std::string::npos && keep.find(label) == std::string::npos) {
          keep.push_back(label);
        }
      }
      return keep;
    }

    //! \brief The product of the extents of \p labels' distinct labels, as a `double` (a cost: it may pass `size_t`).
    [[nodiscard]] inline double extent_product(const std::string&                 labels,
                                               const std::map<char, std::size_t>& sizes)
    {
      double      product {1.0};
      std::string seen;
      for (const char label : labels) {
        if (seen.find(label) == std::string::npos) {
          seen.push_back(label);
          product *= static_cast<double>(sizes.at(label));
        }
      }
      return product;
    }

    //! \brief The list after a contraction step: the two operands' labels removed, their result's appended.
    [[nodiscard]] inline std::vector<std::string> after_step(const std::vector<std::string>& labels,
                                                             contraction_step                step,
                                                             const std::string&              output)
    {
      std::vector<std::string> next;
      for (std::size_t k {0}; k < labels.size(); ++k) {
        if (k != step.first && k != step.second) {
          next.push_back(labels[k]);
        }
      }
      next.push_back(pair_keeps(labels, step.first, step.second, output));
      return next;
    }

    //! \brief The cheapest order of contraction from \p labels, and its cost and largest intermediate: every order
    //!        tried, the first found kept among equals.
    inline void cheapest_path(const std::vector<std::string>&    labels,
                              const std::string&                 output,
                              const std::map<char, std::size_t>& sizes,
                              std::vector<contraction_step>&     path,
                              double&                            cost,
                              double&                            largest)
    {
      if (labels.size() < 2) {
        path.clear();
        cost    = 0.0;
        largest = 0.0;
        return;
      }
      bool found {false};
      for (std::size_t i {0}; i < labels.size(); ++i) {
        for (std::size_t j {i + 1}; j < labels.size(); ++j) {
          const contraction_step        step         {.first = i, .second = j};
          std::vector<contraction_step> rest;
          double                        rest_cost    {0.0};
          double                        rest_largest {0.0};
          cheapest_path(after_step(labels, step, output), output, sizes, rest, rest_cost, rest_largest);
          const double here                          {extent_product(labels[i] + labels[j], sizes)};
          const double size                          {extent_product(pair_keeps(labels, i, j, output), sizes)};
          const double total                         {here + rest_cost};
          const double peak                          {std::max(size, rest_largest)};
          if (!found || total < cost || (total == cost && peak < largest)) {
            found   = true;
            cost    = total;
            largest = peak;
            path.assign(1, step);
            path.insert(path.end(), rest.begin(), rest.end());
          }
        }
      }
    }

    /*!
     * \brief The order in which to contract operands labelled \p labels into \p output, as `opt_einsum` chooses it:
     *        the cheapest in multiply-adds (the product of the extents a pair's labels span), the smaller largest
     *        intermediate among equals, over every order up to \ref exhaustive_path_operands operands; past it, the
     *        cheapest pair at each step among those sharing a label (an outer product, cheap in itself, would leave
     *        its labels to every later step), the smaller result, then the first pair, among equals. It depends on
     *        the shapes alone, so a result is the same on any number of threads.
     */
    [[nodiscard]] inline std::vector<contraction_step> contraction_path(std::vector<std::string>           labels,
                                                                        const std::string&                 output,
                                                                        const std::map<char, std::size_t>& sizes)
    {
      std::vector<contraction_step> path;
      if (labels.size() <= exhaustive_path_operands) {
        double cost    {0.0};
        double largest {0.0};
        cheapest_path(labels, output, sizes, path, cost, largest);
        return path;
      }
      const auto shares {[&labels](std::size_t i, std::size_t j) {
                           return labels[i].find_first_of(labels[j]) != std::string::npos;
                         }};
      while (labels.size() > 1) {
        contraction_step best      {.first = 0, .second = 1};
        double           best_cost {-1.0};
        double           best_size {0.0};
        bool             connected {false}; // a pair sharing a label exists: an outer product waits
        for (std::size_t i {0}; i < labels.size(); ++i) {
          for (std::size_t j {i + 1}; j < labels.size(); ++j) {
            connected = connected || shares(i, j);
          }
        }
        for (std::size_t i {0}; i < labels.size(); ++i) {
          for (std::size_t j {i + 1}; j < labels.size(); ++j) {
            if (connected && !shares(i, j)) {
              continue;
            }
            const double here {extent_product(labels[i] + labels[j], sizes)};
            const double size {extent_product(pair_keeps(labels, i, j, output), sizes)};
            if (best_cost < 0.0 || here < best_cost || (here == best_cost && size < best_size)) {
              best      = {.first = i, .second = j};
              best_cost = here;
              best_size = size;
            }
          }
        }
        path.push_back(best);
        labels = after_step(labels, best, output);
      }
      return path;
    }

    //! \brief Evaluates a parsed einsum over its operands. \see numerical::einsum
    //!
    //! After parsing and the consistency checks, the contraction runs over a
    //! single integer index space — the output (free) labels first, then the
    //! summed labels. Each operand's flat offset is carried incrementally by a
    //! mixed-radix odometer using a per-label stride coefficient computed once,
    //! so the hot loop allocates nothing and performs no map lookups; its
    //! innermost reduction is a strided accumulation the compiler can
    //! auto-vectorise. (Pairwise contraction-path optimisation, as in opt_einsum,
    //! and a BLAS reduction are deliberately not included — they would trade the
    //! library's generic simplicity and zero dependencies for raw throughput.)
    //! \brief The position of the ellipsis in \p subscripts, or `npos` where there is none: `'.'` only as one `...`.
    //! \throws einsum_error If a `'.'` stands otherwise.
    [[nodiscard]] inline std::size_t ellipsis_in(const std::string& subscripts)
    {
      const std::size_t at   {subscripts.find("...")};
      const auto        dots {static_cast<std::size_t>(std::count(subscripts.begin(), subscripts.end(), '.'))};
      if (dots != (at == std::string::npos ? 0U : 3U)) {
        throw einsum_error("einsum: '.' stands only as one ellipsis, '...', per subscript");
      }
      return at;
    }

    /*!
     * \brief einsum of two operands \p a (labels \p s0) and \p b (\p s1) into \p output, \p summed the labels neither
     *        the output carries (ascending), \p sizes each label's extent: each label of an operand once, and each in
     *        the other operand or the output (\ref einsum_impl sums an operand's own labels and reads a repeated one's
     *        diagonal first). A tensor's elements or an array's read where it lies, the same bits either way.
     */
    template <typename T>
    [[nodiscard]] tensor<T> einsum_pair(const std::string&                 s0,
                                        operand_span<T>                    a,
                                        const std::string&                 s1,
                                        operand_span<T>                    b,
                                        const std::string&                 output,
                                        const std::string&                 summed,
                                        const std::map<char, std::size_t>& sizes)
    {
      // Fast path: a plain two-operand single contraction in canonical layout —
      // `A` ending with the contracted label, `B` starting with it, and the
      // output being A's leading free labels then B's trailing ones — is exactly
      // a matrix product, routed to the packed kernel (gemm.hpp).
      if (summed.size() == 1) {
        const char contracted {summed.front()};
        if (s0.back() == contracted && s1.front() == contracted // the contracted label in both, so neither empty
            && output == s0.substr(0, s0.size() - 1) + s1.substr(1)) {
          const std::size_t        inner {sizes.at(contracted)};
          std::vector<std::size_t> out_shape;
          for (std::size_t k {0}; k + 1 < s0.size(); ++k) {
            out_shape.push_back(sizes.at(s0[k]));
          }
          for (std::size_t k {1}; k < s1.size(); ++k) {
            out_shape.push_back(sizes.at(s1[k]));
          }
          // The result's elements, 0 where one of its extents is 0 whatever the others (an empty contraction's
          // operands may hold any number along their other axes); else checked, and the rows and columns within.
          if (element_count(out_shape.begin(), out_shape.end()) == 0) {
            return tensor<T> {std::move(out_shape), buffer<T> {}};
          }
          const auto        split {out_shape.begin() + static_cast<std::ptrdiff_t>(s0.size() - 1)};
          const std::size_t rows  {element_count(out_shape.begin(), split)};
          const std::size_t cols  {element_count(split, out_shape.end())};
          return canonical_product<T>(a.data, inner, b.data, cols, rows, inner, cols, std::move(out_shape));
        }
      }
      return contract_pair<T>(s0, a, s1, b, output, summed, sizes);
    }

    template <typename T>
    [[nodiscard]] tensor<T> einsum_impl(const std::string&                   spec_in,
                                        const std::vector<const tensor<T>*>& operands);

    template <std::signed_integral T>
    [[nodiscard]] tensor<T> einsum_impl(const std::string&                   spec_in,
                                        const std::vector<const tensor<T>*>& operands);

    /*!
     * \brief \ref einsum_impl of a spec with ellipses, as NumPy reads them: each `...` stands for an operand's axes its
     *        letters leave, aligned from the right across the operands and broadcast (an extent of 1 repeated), named by
     *        letters the spec does not use. An operand's axis of extent 1 under the ellipsis where another's is longer is
     *        dropped with its letter, so that operand repeats along it. The output: its `...` the broadcast axes (an
     *        output without one, where an operand has such axes, is refused, as NumPy refuses it); with no `->`, the
     *        broadcast axes then the letters that appear once, in order.
     */
    template <typename T>
    [[nodiscard]] tensor<T> einsum_ellipsis(const std::string&                   spec,
                                            const std::vector<const tensor<T>*>& operands)
    {
      const std::size_t        arrow  {spec.find("->")};
      std::vector<std::string> inputs {""};
      for (const char ch : spec.substr(0, arrow)) {
        if (ch == ',') {
          inputs.emplace_back();
        }
        else {
          inputs.back().push_back(ch);
        }
      }
      if (inputs.size() != operands.size()) {
        throw einsum_error("einsum: number of operands does not match the spec");
      }
      std::vector<std::size_t> at(inputs.size());
      std::vector<std::size_t> under(inputs.size(), 0); // the axes each operand's ellipsis stands for
      std::size_t              widest {0};
      for (std::size_t i {0}; i < inputs.size(); ++i) {
        at[i] = ellipsis_in(inputs[i]);
        if (at[i] != std::string::npos) {
          const std::size_t letters {inputs[i].size() - 3};
          if (operands[i]->rank() < letters) {
            throw einsum_error("einsum: operand rank does not match its subscripts");
          }
          under[i] = operands[i]->rank() - letters;
          widest   = std::max(widest, under[i]);
        }
      }
      static constexpr std::string_view alphabet {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"};
      std::string                       fresh;
      for (const char letter : alphabet) {
        if (fresh.size() < widest && spec.find(letter) == std::string::npos) {
          fresh.push_back(letter);
        }
      }
      if (fresh.size() < widest) {
        throw einsum_error("einsum: too many axes under the ellipsis for the letters left");
      }
      std::vector<std::size_t> extent(widest, 1);
      for (std::size_t i {0}; i < inputs.size(); ++i) {
        for (std::size_t d {0}; d < under[i]; ++d) {
          const std::size_t dim       {operands[i]->shape()[at[i] + d]};
          std::size_t&      broadcast {extent[widest - under[i] + d]};
          if (dim != 1 && broadcast != 1 && dim != broadcast) {
            throw dimension_error("einsum: the axes under the ellipsis do not broadcast");
          }
          broadcast = dim == 1 ? broadcast : dim;
        }
      }
      std::deque<tensor<T>>         owned; // the operands with axes dropped (a deque keeps their addresses)
      std::vector<const tensor<T>*> next;
      std::string                   rewritten;
      for (std::size_t i {0}; i < inputs.size(); ++i) {
        rewritten += i == 0 ? "" : ",";
        if (at[i] == std::string::npos) {
          rewritten += inputs[i];
          next.push_back(operands[i]);
          continue;
        }
        std::string              labels {inputs[i].substr(0, at[i])};
        std::vector<std::size_t> shape(operands[i]->shape().begin(), operands[i]->shape().begin() + static_cast<std::ptrdiff_t>(at[i]));
        for (std::size_t d {0}; d < under[i]; ++d) {
          const std::size_t axis {widest - under[i] + d};
          const std::size_t dim  {operands[i]->shape()[at[i] + d]};
          if (dim != extent[axis]) { // 1 where another operand's is longer: repeated, its letter dropped
            continue;
          }
          labels.push_back(fresh[axis]);
          shape.push_back(dim);
        }
        labels += inputs[i].substr(at[i] + 3);
        shape.insert(shape.end(), operands[i]->shape().begin() + static_cast<std::ptrdiff_t>(at[i] + under[i]), operands[i]->shape().end());
        rewritten += labels;
        if (shape.size() == operands[i]->rank()) {
          next.push_back(operands[i]);
        }
        else {
          owned.emplace_back(std::move(shape), buffer<T>(operands[i]->data().begin(), operands[i]->data().end()));
          next.push_back(&owned.back());
        }
      }
      std::string output;
      if (arrow != std::string::npos) {
        output                  = spec.substr(arrow + 2);
        const std::size_t where {ellipsis_in(output)};
        if (where == std::string::npos && widest > 0) {
          throw einsum_error("einsum: the output keeps the axes under the ellipsis: '...' in it, as NumPy requires");
        }
        if (where != std::string::npos) {
          output.replace(where, 3, fresh);
        }
      }
      else { // implicit: the broadcast axes, then the letters that appear once, in order
        std::map<char, std::size_t> seen;
        for (const char label : spec) {
          if (is_label(label)) {
            ++seen[label];
          }
        }
        output = fresh;
        for (const auto& [label, count] : seen) {
          if (count == 1) {
            output.push_back(label);
          }
        }
      }
      return einsum_impl<T>(rewritten + "->" + output, next);
    }

    //! \brief A copy of \p t, each element converted to `To` (between a signed integer type and its unsigned one, the
    //!        same bits, modulo 2ⁿ), by chunks of \ref elementwise_chunk among the threads: one thread's copy and its
    //!        pages' first touches were most of an int64 `dot` (10⁶ elements, M1 Pro: 0.49 of 0.61 ms).
    template <typename To,
              typename From>
    [[nodiscard]] tensor<To> converted(const tensor<From>& t)
    {
      const std::size_t count {t.size()};
      const From* const in    {t.data().data()};
      buffer<To>        out(count);
      parallel_for((count + elementwise_chunk - 1) / elementwise_chunk, memory_element_weight * elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     std::transform(in + first, in + std::min(count, first + elementwise_chunk), out.data() + first,
                                    [](const From& x) { return static_cast<To>(x); });
                   });
      return tensor<To> {t.shape(), std::move(out)};
    }

    //! \brief \ref einsum_impl of a type whose sums and products are defined past its range: a float, a complex, an
    //!        unsigned integer.
    template <typename T>
    [[nodiscard]] tensor<T> einsum_spec(const std::string&                    spec_in,
                                        const std::vector<const tensor<T>*>&  operands)
    {
      // Tolerate whitespace anywhere in the spec, the way NumPy does ("ij, jk -> ik").
      std::string spec {spec_in};
      spec.erase(std::remove_if(spec.begin(), spec.end(),
                                [](unsigned char ch) { return std::isspace(ch) != 0; }),
                 spec.end());
      if (spec.find('.') != std::string::npos) {
        return einsum_ellipsis<T>(spec, operands);
      }
      if (spec.find("->") == std::string::npos) {
        // Implicit mode, as NumPy reads it: the output is every label that appears once, in ASCII order (`"ij,jk"`
        // is `"ij,jk->ik"`, `"ii"` the trace, `"ba"` the transpose).
        std::map<char, std::size_t> seen;
        for (const char label : spec) {
          if (label != ',') {
            ++seen[label];
          }
        }
        spec += "->";
        for (const auto& [label, count] : seen) {
          if (count == 1) {
            spec += label;
          }
        }
      }
      const std::size_t              arrow  {spec.find("->")};
      const std::vector<std::string> inputs {split_inputs(spec.substr(0, arrow))};
      const std::string              rhs    {spec.substr(arrow + 2)};

      if (operands.size() != inputs.size()) {
        throw einsum_error("einsum: number of operands does not match the spec");
      }

      // A transposed matrix read where its elements lie, as the binding's borrowed einsum reads it: summed over one
      // axis (ij->j, ij->i), its diagonal (ii->i, ii->) or permuted (ij->ji), the einsum of the matrix laid out
      // under it (tensor::laid_out) with its labels reversed, the view never copied out (one AVX2 core, ij->j of
      // order 256 84 → 16 µs, 1024 2.4 → 0.22 ms). Each element the same terms in the same order, so the same bits; a
      // sum of every element (ij->), another rank and a pair would take theirs in another order, and keep the copy.
      if (operands.size() == 1 && inputs[0].size() == 2 && (!rhs.empty() || inputs[0][0] == inputs[0][1])) {
        if (std::optional<std::pair<tensor<T>, std::vector<std::size_t>>> lying {operands[0]->laid_out()}) {
          const std::string                   reversed {inputs[0][1], inputs[0][0]};
          const std::vector<const tensor<T>*> base     {&lying->first};
          return einsum_spec<T>(reversed + "->" + rhs, base);
        }
      }

      // Each label's extent, checked for consistency across every axis it labels.
      std::map<char, std::size_t> sizes;
      for (std::size_t i {0}; i < operands.size(); ++i) {
        if (inputs[i].size() != operands[i]->rank()) {
          throw einsum_error("einsum: operand rank does not match its subscripts");
        }
        for (std::size_t axis {0}; axis < inputs[i].size(); ++axis) {
          const char        label {inputs[i][axis]};
          const std::size_t dim   {operands[i]->shape()[axis]};
          const auto        found {sizes.find(label)};
          if (found == sizes.end()) {
            sizes.emplace(label, dim);
          }
          else if (found->second != dim) {
            throw dimension_error("einsum: inconsistent extent for a repeated label");
          }
        }
      }

      // Output (free) labels: each must be present in the inputs and appear once.
      std::string output;
      for (const char ch : rhs) {
        if (!is_label(ch)) {
          throw einsum_error("einsum: invalid character in output subscripts");
        }
        if (sizes.find(ch) == sizes.end()) {
          throw einsum_error("einsum: output label not present in any input");
        }
        if (output.find(ch) != std::string::npos) {
          throw einsum_error("einsum: repeated output label");
        }
        output.push_back(ch);
      }

      // Summed labels: those that do not survive into the output (sorted, by map).
      std::string summed;
      for (const auto& entry : sizes) {
        if (output.find(entry.first) == std::string::npos) {
          summed.push_back(entry.first);
        }
      }

      // Two operands or more: first sum each one over the labels no other operand and not the output carries
      // (`ijk,jl->il` sums k in `ijk->ij` first: I·J·K + I·J·L terms, where one loop over every label ran I·J·K·L),
      // then contract them two at a time in the cheapest order (\ref contraction_path), each intermediate keeping
      // only the labels still to come. One loop over every label of `ij,jk,kl->il` runs n⁴ terms; pairs run 2·n³, and
      // `i,j,k,l,m->` over 65 536 ones each runs five sums of 65 536 instead of 2⁸⁰. A repeated label kept is read
      // once, on its diagonal (`ii,i->i` takes `ii->i`).
      if (operands.size() > 1) {
        std::deque<tensor<T>>         owned; // the reductions and intermediates (a deque keeps their addresses)
        std::vector<const tensor<T>*> current;
        std::vector<std::string>      kept;
        bool                          reduced {false};
        for (std::size_t i {0}; i < operands.size(); ++i) {
          std::string elsewhere {output};
          for (std::size_t j {0}; j < operands.size(); ++j) {
            elsewhere += j == i ? std::string {} : inputs[j];
          }
          std::string keep;
          for (const char label : inputs[i]) {
            if (elsewhere.find(label) != std::string::npos && keep.find(label) == std::string::npos) {
              keep.push_back(label);
            }
          }
          if (keep == inputs[i]) { // nothing of its own to sum: the operand itself
            current.push_back(operands[i]);
          }
          else {
            const std::vector<const tensor<T>*> alone {operands[i]};
            owned.push_back(einsum_impl<T>(inputs[i] + "->" + keep, alone));
            current.push_back(&owned.back());
            reduced = true;
          }
          kept.push_back(std::move(keep));
        }
        if (operands.size() > 2 || reduced) { // a pair with nothing of its own to sum is contracted below
          for (const contraction_step step : contraction_path(kept, output, sizes)) {
            const std::string                   keep {kept.size() == 2 ? output : pair_keeps(kept, step.first, step.second, output)};
            const std::vector<const tensor<T>*> pair {current[step.first], current[step.second]};
            owned.push_back(einsum_impl<T>(kept[step.first] + "," + kept[step.second] + "->" + keep, pair));
            current.erase(current.begin() + static_cast<std::ptrdiff_t>(step.second));
            current.erase(current.begin() + static_cast<std::ptrdiff_t>(step.first));
            kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(step.second));
            kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(step.first));
            current.push_back(&owned.back());
            kept.push_back(keep);
          }
          return std::move(owned.back()); // the last contraction's, the output
        }
      }

      // Fast path: one operand, nothing summed, each label once: a permutation of its axes (a transpose), a view.
      if (operands.size() == 1 && summed.empty() && inputs[0].size() == output.size()) {
        std::vector<std::size_t> axes;
        for (const char label : output) {
          axes.push_back(inputs[0].find(label));
        }
        return operands[0]->transposed(axes);
      }

      // Fast path: one operand, each label once, its summed labels one run of its axes and the output the others in
      // order (ij->i, ij->, ij->j, ijk->ik): sum_over_run.
      if (operands.size() == 1 && sizes.size() == inputs[0].size()) {
        if (std::optional<tensor<T>> sums {sum_over_run(inputs[0], output, operands[0]->shape(), operands[0]->data().data())}) {
          return *std::move(sums);
        }
      }

      // Fast path: one operand whose last two labels are one (…ii), each other label once and the output those in
      // order, with the diagonal's label (…ii->…i: the diagonal) or without (…ii->…: its sum, pairwise as sum() adds,
      // so the same bits as trace()). The general loop below added the diagonal's terms one after another.
      if (operands.size() == 1) {
        if (std::optional<tensor<T>> diagonal {diagonal_labels(inputs[0], output, sizes.size(), operands[0]->shape(), operands[0]->data().data())}) {
          return *std::move(diagonal);
        }
      }

      if (operands.size() == 2) {
        return einsum_pair<T>(inputs[0], {operands[0]->data().data(), operands[0]->size()}, inputs[1],
                              {operands[1]->data().data(), operands[1]->size()}, output, summed, sizes);
      }

      // One operand from here (pairs and more are contracted above), its labels repeated (a diagonal) or summed in
      // no run. Every distinct label, output (free) first then summed: this fixes the
      // index space and the row-major order of the result.
      const std::string labels   {output + summed};
      const std::size_t n_labels {labels.size()};
      const std::size_t n_free   {output.size()};
      const std::size_t n_ops    {operands.size()};

      std::vector<std::size_t> extent(n_labels);
      for (std::size_t k {0}; k < n_labels; ++k) {
        extent[k] = sizes.at(labels[k]);
      }

      // coef[i][k]: operand i's flat-offset change per unit of label k — the sum
      // of its row-major strides over the axes carrying that label (so a label
      // repeated within one operand, e.g. "ii", walks that operand's diagonal).
      std::vector<std::vector<std::size_t>> coef(n_ops, std::vector<std::size_t>(n_labels, 0));
      for (std::size_t i {0}; i < n_ops; ++i) {
        const std::vector<std::size_t>& shape  {operands[i]->shape()};
        std::size_t                     stride {1};
        for (std::size_t axis {inputs[i].size()}; axis-- > 0;) {
          coef[i][labels.find(inputs[i][axis])]  += stride;
          stride                                 *= shape[axis];
        }
      }

      // Fast path: peel the innermost label of each group — the last free label
      // and the last summed label — into a tight unit-of-stride inner loop, and
      // run the odometer only over the *remaining* (outer) labels. The innermost
      // axis is then a contiguous sweep amortising one odometer step over its
      // whole extent: a strided write for a transpose/broadcast, a strided
      // multiply-accumulate for a contraction — both auto-vectoriser-friendly.
      const bool        has_free_inner {n_free > 0};
      const bool        has_sum_inner  {n_labels > n_free};
      const std::size_t inner_free     {has_free_inner ? extent[n_free - 1] : 1};
      const std::size_t inner_sum      {has_sum_inner ? extent[n_labels - 1] : 1};
      const std::size_t free_outer_end {has_free_inner ? n_free - 1 : 0};
      const std::size_t sum_outer_end  {has_sum_inner ? n_labels - 1 : n_free};

      // Per-operand stride of each peeled axis (0 when that axis is absent).
      std::vector<std::size_t> free_step(n_ops, 0);
      std::vector<std::size_t> sum_step(n_ops, 0);
      for (std::size_t i {0}; i < n_ops; ++i) {
        if (has_free_inner) {
          free_step[i] = coef[i][n_free - 1];
        }
        if (has_sum_inner) {
          sum_step[i] = coef[i][n_labels - 1];
        }
      }

      std::size_t out_size {1};
      for (std::size_t k {0}; k < n_free; ++k) {
        out_size = detail::checked_mul(out_size, extent[k]); // guard the result allocation size
      }
      std::vector<std::size_t> out_shape(extent.begin(),
                                         extent.begin() + static_cast<std::ptrdiff_t>(n_free));
      if (out_size == 0) { // an empty result computes nothing, whatever its other extents multiply to
        return tensor<T> {std::move(out_shape), buffer<T> {}};
      }
      std::size_t out_outer {1}; // bounded by out_size
      for (std::size_t k {0}; k < free_outer_end; ++k) {
        out_outer *= extent[k];
      }
      std::size_t sum_outer {1};
      for (std::size_t k {n_free}; k < sum_outer_end; ++k) {
        sum_outer = detail::checked_mul(sum_outer, extent[k]); // a wrapped count would sum nothing, silently
      }

      std::vector<std::size_t> index(n_labels, 0); // value of each outer label
      std::vector<std::size_t> offset(n_ops, 0);   // each operand's flat offset (outer labels only)
      buffer<T>                result;
      result.reserve(out_size);

      for (std::size_t of {0}; of < out_outer; ++of) {
        for (std::size_t fe {0}; fe < inner_free; ++fe) {
          T acc {};
          for (std::size_t os {0}; os < sum_outer; ++os) {
            for (std::size_t se {0}; se < inner_sum; ++se) {
              // The element itself: a complex 1 times it was no identity (0 · inf is a NaN, and −0 − (−0) a +0), so a
              // trace or a sum of complex infinities or signed zeros went wrong.
              acc += operands[0]->data()[offset[0] + (fe * free_step[0]) + (se * sum_step[0])];
            }
            // Step the outer-summed odometer (labels [n_free, sum_outer_end)).
            for (std::size_t k {sum_outer_end}; k-- > n_free;) {
              if (++index[k] < extent[k]) {
                for (std::size_t i {0}; i < n_ops; ++i) {
                  offset[i] += coef[i][k];
                }
                break;
              }
              index[k] = 0;
              for (std::size_t i {0}; i < n_ops; ++i) {
                offset[i] -= coef[i][k] * (extent[k] - 1);
              }
            }
          }
          result.push_back(acc);
        }
        // Step the outer-free odometer (labels [0, free_outer_end)).
        for (std::size_t k {free_outer_end}; k-- > 0;) {
          if (++index[k] < extent[k]) {
            for (std::size_t i {0}; i < n_ops; ++i) {
              offset[i] += coef[i][k];
            }
            break;
          }
          index[k] = 0;
          for (std::size_t i {0}; i < n_ops; ++i) {
            offset[i] -= coef[i][k] * (extent[k] - 1);
          }
        }
      }
      return tensor<T> {std::move(out_shape), std::move(result)};
    }

    //! \brief Einstein summation of \p operands as \p spec_in reads it (\ref einsum): \ref einsum_spec.
    template <typename T>
    [[nodiscard]] tensor<T> einsum_impl(const std::string&                   spec_in,
                                        const std::vector<const tensor<T>*>& operands)
    {
      return einsum_spec<T>(spec_in, operands);
    }

    //! \brief \ref einsum_impl of a signed integer type: through its unsigned type, modulo 2ⁿ the same bits, so that an
    //!        overflow wraps as NumPy's integers wrap it, where the signed operation is undefined.
    template <std::signed_integral T>
    [[nodiscard]] tensor<T> einsum_impl(const std::string&                   spec_in,
                                        const std::vector<const tensor<T>*>& operands)
    {
      using unsigned_type = std::make_unsigned_t<T>;
      std::vector<tensor<unsigned_type>>        held;
      std::vector<const tensor<unsigned_type>*> wrapped;
      held.reserve(operands.size());
      for (const tensor<T>* operand : operands) {
        held.push_back(converted<unsigned_type>(*operand));
      }
      for (const tensor<unsigned_type>& operand : held) {
        wrapped.push_back(&operand);
      }
      return converted<T>(einsum_spec<unsigned_type>(spec_in, wrapped));
    }
  } // namespace detail

  /*!
   * \brief Einstein summation over one or more tensor operands.
   *
   * Evaluates \p spec — input subscripts separated by `,`, then `->`, then the
   * output subscripts — against the operands. Examples: `"ij,jk->ik"` (matrix
   * product), `"i,i->"` (dot product), `"ij->ji"` (transpose), `"ii->"` (trace),
   * `"i,j->ij"` (outer product), `"ij->i"` (row sums).
   *
   * \param[in] spec  The einsum specification.
   * \param[in] first The first operand (fixes the scalar type).
   * \param[in] rest  Any further operands.
   * \return The resulting tensor (rank-0 when the output subscripts are empty).
   * \throws einsum_error    If the spec is malformed, the operand count or a rank
   *                         disagrees with it, or an output label is invalid.
   * \throws dimension_error If a shared label labels axes of differing extents.
   */
  template <typename T, typename ... Rest>
  [[nodiscard]] tensor<T> einsum(const std::string& spec,
                                 const tensor<T>&   first,
                                 const Rest& ...    rest)
  {
    const std::vector<const tensor<T>*> operands {&first, (&rest)...};
    return detail::einsum_impl<T>(spec, operands);
  }

  /*!
   * \brief Einstein summation over operands counted at run time: \ref einsum for a caller that holds
   *        them in a container (an interpreter evaluating `einsum("ij,jk->ik", a, b)` from a parse).
   * \param[in] spec     The einsum specification.
   * \param[in] operands The operands, in the spec's order (none null).
   * \return The resulting tensor.
   * \throws einsum_error    As \ref einsum, and if \p operands is empty.
   * \throws dimension_error As \ref einsum.
   */
  template <typename T>
  [[nodiscard]] tensor<T> einsum(const std::string&                   spec,
                                 const std::vector<const tensor<T>*>& operands)
  {
    return detail::einsum_impl<T>(spec, operands);
  }

  namespace detail {
    //! \brief \ref numerical::matmul of a type whose sums and products are defined past its range: a float, a complex,
    //!        an unsigned integer.
    template <typename T>
    [[nodiscard]] tensor<T> stacked_matmul(const tensor<T>& a,
                                           const tensor<T>& b)
    {
      const std::vector<std::size_t>& sa {a.shape()};
      const std::vector<std::size_t>& sb {b.shape()};
      if (sa.empty() || sb.empty()) {
        throw dimension_error("matmul: a rank-0 operand has no matrix to multiply");
      }
      const bool        row    {sa.size() == 1};
      const bool        column {sb.size() == 1};
      const std::size_t m      {row ? 1 : sa[sa.size() - 2]};
      const std::size_t k      {sa.back()};
      const std::size_t n      {column ? 1 : sb.back()};
      if ((column ? sb[0] : sb[sb.size() - 2]) != k) {
        throw dimension_error("matmul: the inner extents of the operands differ");
      }
      const std::size_t        lead_a {sa.size() - (row ? 1 : 2)};
      const std::size_t        lead_b {sb.size() - (column ? 1 : 2)};
      const std::size_t        rank   {std::max(lead_a, lead_b)};
      std::vector<std::size_t> batch(rank);
      std::vector<std::size_t> stride_a(rank, 0); // 0 along an axis the operand repeats
      std::vector<std::size_t> stride_b(rank, 0);
      std::size_t              step_a {m * k};
      std::size_t              step_b {k * n};
      for (std::size_t d {rank}; d-- > 0;) {
        const std::size_t da {d + lead_a >= rank ? sa[d + lead_a - rank] : 1};
        const std::size_t db {d + lead_b >= rank ? sb[d + lead_b - rank] : 1};
        if (da != db && da != 1 && db != 1) {
          throw dimension_error("matmul: the leading axes of the operands do not broadcast");
        }
        batch[d]    = da == 1 ? db : da;
        stride_a[d] = da == 1 ? 0 : step_a;
        stride_b[d] = db == 1 ? 0 : step_b;
        step_a      = detail::checked_mul(step_a, da);
        step_b      = detail::checked_mul(step_b, db);
      }
      std::size_t count {1};
      for (const std::size_t extent : batch) {
        count = detail::checked_mul(count, extent);
      }
      std::vector<std::size_t> shape {batch};
      if (!row) {
        shape.push_back(m);
      }
      if (!column) {
        shape.push_back(n);
      }
      const std::array<std::size_t, 3> elements {count, m, n};
      buffer<T>                        c(detail::element_count(elements.begin(), elements.end()));
      if (rank == 0) { // no stack: one product
        detail::gemm(m, n, k, a.data().data(), k, b.data().data(), n, c.data(), n, detail::c_start::zero);
        return tensor<T> {std::move(shape), std::move(c)};
      }
      // B shared by the whole stack and A's matrices one after another: one product of all A's rows, B packed once
      // (1000 × 3 by 3 × 64 matrices times 64 × 64, ten AVX-512 cores, 165 → 87 µs). Each element of C the same.
      const bool shared_b {std::ranges::all_of(stride_b, [](std::size_t s) { return s == 0; }) && std::ranges::none_of(stride_a, [](std::size_t s) { return s == 0; })};
      if (shared_b) {
        detail::gemm(count * m, n, k, a.data().data(), k, b.data().data(), n, c.data(), n, detail::c_start::zero);
        return tensor<T> {std::move(shape), std::move(c)};
      }
      const auto product {[&](std::size_t p) {
                            std::size_t rest {p};
                            std::size_t offset_a {0};
                            std::size_t offset_b {0};
                            for (std::size_t d {batch.size()}; d-- > 0;) {
                              const std::size_t index {rest % batch[d]};
                              rest     /= batch[d];
                              offset_a += index * stride_a[d];
                              offset_b += index * stride_b[d];
                            }
                            detail::gemm(m, n, k, a.data().data() + offset_a, k, b.data().data() + offset_b, n, c.data() + (p * m * n), n, detail::c_start::zero);
                          }};
      // Fewer products than threads: one after another, each on all of them, where the stack's products in parallel held
      // each to one (two products of order 1000, ten AVX-512 cores: 28.0 → 7.2 ms); else the stack's products in parallel.
      if (count < max_threads()) {
        for (std::size_t p {0}; p < count; ++p) {
          product(p);
        }
        return tensor<T> {std::move(shape), std::move(c)};
      }
      detail::parallel_for(count, m * n * k / detail::gemm_kernel_speedup, product);
      return tensor<T> {std::move(shape), std::move(c)};
    }
  } // namespace detail

  /*!
   * \brief The matrix product of two tensors, as NumPy's `matmul`: each operand a stack of matrices along its leading
   *        axes, those axes broadcast against the other's (aligned from the right, an extent of 1 repeated), one product
   *        per matrix of the broadcast stack through the packed kernel, the products in parallel. A vector first is a
   *        row (its axis absent from the result), a vector second a column (likewise); two vectors give their dot
   *        product, of rank 0. The broadcast operands are not copied: a repeated matrix is read where it is.
   * \param[in] a,b The operands, of rank 1 or more.
   * \return `a @ b`, of the broadcast leading axes, then the rows of \p a and the columns of \p b.
   * \throws dimension_error If an operand is of rank 0, the inner extents differ, or the leading axes do not broadcast.
   */
  template <typename T>
  [[nodiscard]] tensor<T> matmul(const tensor<T>& a,
                                 const tensor<T>& b)
  {
    return detail::stacked_matmul(a, b);
  }

  //! \brief \ref matmul of a signed integer type: through its unsigned type, wrapped as NumPy's (\ref detail::einsum_impl).
  template <std::signed_integral T>
  [[nodiscard]] tensor<T> matmul(const tensor<T>& a,
                                 const tensor<T>& b)
  {
    using unsigned_type = std::make_unsigned_t<T>;
    return detail::converted<T>(detail::stacked_matmul(detail::converted<unsigned_type>(a), detail::converted<unsigned_type>(b)));
  }
} // namespace numerical

#endif // NUMERICAL_TENSOR_HPP
