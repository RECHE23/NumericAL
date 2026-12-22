/*!
 * \file sparse_lu.hpp
 * \brief Sparse linear systems: the LU factorisation of a square sparse matrix with partial pivoting (Gilbert and Peierls), its
 *        columns first put in an order that keeps the factors sparse, and the triangular systems.
 */
#ifndef NUMERICAL_SPARSE_LU_HPP
#define NUMERICAL_SPARSE_LU_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "buffer.hpp"
#include "factorizations.hpp"
#include "matrix.hpp"
#include "sparse.hpp"
#include "vector.hpp"

namespace numerical {

  //! \brief What an incomplete LU factorisation leaves out (\ref sparse_lu_decomposition), its defaults SuperLU's.
  struct incomplete_lu_rules
  {
    double drop      {1e-4};  //!< The tolerance: an element of U under this part of its column's greatest in A, one of L under it, is left out.
    double fill      {10.0};  //!< The fill: how many elements the factors may hold for one of A's.
    double threshold {0.1};   //!< The diagonal element is the pivot where its magnitude is at least this part of its column's greatest.
    bool   by_area   {true};  //!< Whether the fill bounds the factors up to each column, its least elements left out past it.
    bool   by_column {false}; //!< Whether it bounds each column on its own.
    bool   dynamic   {false}; //!< Whether the tolerance doubles while the factors exceed the fill, and halves back.
  };

  namespace detail {

    /*!
     * \brief The columns of a matrix in an order that keeps the LU factors sparse whatever the rows exchanged: at each step the
     *        one of least approximate degree in \f$A^T A\f$ (as COLAMD's, Davis, Gilbert, Larimore and Ng), the rows its elements
     *        never formed: a row is a set of columns, and eliminating a column joins the sets it is in.
     */
    class column_ordering
    {
    public:

      /*!
       * \param[in] offsets Where each column starts in \p rows.
       * \param[in] rows    The rows of each column's elements.
       */
      column_ordering(std::span<const std::int64_t> offsets,
                      std::span<const std::int64_t> rows)
        : n_ {offsets.size() - 1}, sets_(n_), within_(n_), weight_(n_, 1), degree_(n_, 0), next_(n_, none), previous_(n_, none), heads_(n_ + 1, none),
          merged_(n_), left_(n_, 0), stamp_(n_, none), seen_(n_, none), made_(n_, none)
      {
        for (std::size_t j {0}; j < n_; ++j) {
          for (auto k {static_cast<std::size_t>(offsets[j])}; k < static_cast<std::size_t>(offsets[j + 1]); ++k) {
            sets_[static_cast<std::size_t>(rows[k])].push_back(j);
          }
        }
        // A row nearly full joins every column whatever the order: left out, it hides nothing.
        const auto dense {static_cast<std::size_t>(std::max(16.0, 10.0 * std::sqrt(static_cast<double>(n_))))};
        size_.assign(n_, 0);
        for (std::size_t s {0}; s < n_; ++s) {
          if (sets_[s].size() > dense) {
            sets_[s].clear();
          }
          size_[s] = sets_[s].size();
          for (const std::size_t j : sets_[s]) {
            within_[j].push_back(s);
            degree_[j] += size_[s] - 1;
          }
        }
        for (std::size_t j {n_}; j-- > 0;) {
          degree_[j] = std::min(degree_[j], n_ - 1);
          link(j);
        }
      }

      //! \brief The columns, the first eliminated first: those of each branch of the elimination tree together, which changes
      //!        no element of the factors and puts the columns of one pattern side by side.
      [[nodiscard]] std::vector<std::size_t> order()
      {
        std::size_t least {0};
        std::size_t done  {0};
        while (done < n_) {
          while (heads_[least] == none) {
            ++least;
          }
          const std::size_t pivot {heads_[least]};
          unlink(pivot);
          steps_.emplace_back();
          append(steps_.back().columns, pivot);
          eliminate(pivot);
          done += steps_.back().columns.size();
          least = 0;
        }
        std::vector<std::size_t> out;
        out.reserve(n_);
        std::vector<std::pair<std::size_t, bool>> stack; // a step, and whether those under it are done
        for (std::size_t root {0}; root < steps_.size(); ++root) {
          if (steps_[root].under) {
            continue;
          }
          stack.emplace_back(root, false);
          while (!stack.empty()) {
            const auto [step, ready] {stack.back()};
            stack.pop_back();
            if (ready) {
              out.insert(out.end(), steps_[step].columns.begin(), steps_[step].columns.end());
              continue;
            }
            stack.emplace_back(step, true);
            for (const std::size_t before : steps_[step].before) {
              stack.emplace_back(before, false);
            }
          }
        }
        return out;
      }

    private:

      static constexpr std::size_t none {static_cast<std::size_t>(-1)};

      //! \brief A pivot and the columns eliminated with it.
      struct elimination_step
      {
        std::vector<std::size_t> columns;       //!< The columns.
        std::vector<std::size_t> before;        //!< The steps whose joined sets this one joined.
        bool                     under {false}; //!< Whether a later step joined its own.
      };

      //! \brief Set \p s, joined or found within the last step's: the step that made it, if one did, comes before that one.
      void close(std::size_t s)
      {
        if (made_[s] != none) {
          steps_.back().before.push_back(made_[s]);
          steps_[made_[s]].under = true;
        }
        size_[s] = 0;
        sets_[s] = {};
      }

      void link(std::size_t j)
      {
        std::size_t& head {heads_[degree_[j]]};
        next_[j]     = head;
        previous_[j] = none;
        if (head != none) {
          previous_[head] = j;
        }
        head = j;
      }

      void unlink(std::size_t j)
      {
        if (previous_[j] == none) {
          heads_[degree_[j]] = next_[j];
        }
        else {
          next_[previous_[j]] = next_[j];
        }
        if (next_[j] != none) {
          previous_[next_[j]] = previous_[j];
        }
      }

      //! \brief Column \p j and those that stood for it, eliminated.
      void append(std::vector<std::size_t>& out,
                  std::size_t               j)
      {
        weight_[j] = 0;
        std::vector<std::size_t> stack {j};
        while (!stack.empty()) {
          const std::size_t k {stack.back()};
          stack.pop_back();
          out.push_back(k);
          stack.insert(stack.end(), merged_[k].begin(), merged_[k].end());
        }
      }

      //! \brief Joins the sets \p pivot is in, into the first, and brings the degrees of its columns up to date.
      void eliminate(std::size_t pivot)
      {
        if (within_[pivot].empty()) {
          return;
        }
        std::vector<std::size_t> joined;
        const std::size_t        target {within_[pivot].front()};
        for (const std::size_t s : within_[pivot]) {
          for (const std::size_t j : sets_[s]) {
            if (weight_[j] != 0 && seen_[j] != pivot) {
              seen_[j] = pivot;
              joined.push_back(j);
              unlink(j);
            }
          }
          close(s);
        }
        made_[target] = steps_.size() - 1;
        // What each other set keeps outside the joined one.
        for (const std::size_t j : joined) {
          std::erase_if(within_[j], [this](std::size_t s) { return size_[s] == 0; });
          for (const std::size_t s : within_[j]) {
            if (stamp_[s] != pivot) {
              stamp_[s] = pivot;
              left_[s]  = size_[s];
            }
            left_[s] -= weight_[j];
          }
        }
        std::vector<std::pair<std::size_t, std::size_t>> hashes;
        std::size_t                                      total {0};
        std::size_t                                      kept  {0};
        for (const std::size_t j : joined) {
          std::erase_if(within_[j], [this](std::size_t s) {
                          if (left_[s] == 0 && size_[s] != 0) { // a set within the joined one says nothing more
                            close(s);
                          }
                          return left_[s] == 0;
                        });
          if (within_[j].empty()) { // its elements fall where the pivot's do: eliminated with it
            append(steps_.back().columns, j);
            continue;
          }
          joined[kept++] = j;
          total         += weight_[j];
          std::size_t hash {0};
          for (const std::size_t s : within_[j]) {
            hash += s;
          }
          hashes.emplace_back(hash, j);
        }
        joined.resize(kept);
        // Columns in the same sets are one from now on.
        std::sort(hashes.begin(), hashes.end());
        for (std::size_t a {0}; a < hashes.size(); ++a) {
          const std::size_t j {hashes[a].second};
          for (std::size_t b {a + 1}; weight_[j] != 0 && b < hashes.size() && hashes[b].first == hashes[a].first; ++b) {
            const std::size_t k {hashes[b].second};
            if (weight_[k] != 0 && std::is_permutation(within_[j].begin(), within_[j].end(), within_[k].begin(), within_[k].end())) {
              weight_[j] += weight_[k];
              weight_[k]  = 0;
              merged_[j].push_back(k);
              within_[k] = {};
            }
          }
        }
        std::erase_if(joined, [this](std::size_t j) { return weight_[j] == 0; });
        size_[target] = total;
        for (const std::size_t j : joined) {
          std::size_t degree {total - weight_[j]};
          for (const std::size_t s : within_[j]) {
            degree += left_[s];
          }
          within_[j].push_back(target);
          degree_[j] = std::min(degree, n_ - 1);
          link(j);
        }
        sets_[target] = std::move(joined);
      }

      std::size_t                           n_;
      std::vector<std::vector<std::size_t>> sets_;     // the columns of each row, or of the rows joined into it
      std::vector<std::vector<std::size_t>> within_;   // the sets each column is in
      std::vector<std::size_t>              weight_;   // the columns each stands for, 0 once eliminated or merged
      std::vector<std::size_t>              size_;     // the columns in each set, by weight
      std::vector<std::size_t>              degree_;   // the columns of each degree, linked
      std::vector<std::size_t>              next_;
      std::vector<std::size_t>              previous_;
      std::vector<std::size_t>              heads_;
      std::vector<std::vector<std::size_t>> merged_;
      std::vector<std::size_t>              left_;
      std::vector<std::size_t>              stamp_;
      std::vector<std::size_t>              seen_;
      std::vector<std::size_t>              made_; // the step that joined each set, if one did
      std::vector<elimination_step>         steps_;
    };

    //! \brief The factors of `Pr A Pc = L U`: L and U by compressed columns, the unit diagonal of L stored.
    template <typename T>
    struct sparse_factors
    {
      csr_arrays<T>        lower;         //!< L's columns.
      csr_arrays<T>        upper;         //!< U's columns.
      buffer<std::int64_t> row_places;    //!< The row of L and U each row of A became.
      buffer<std::int64_t> column_places; //!< The column of U each column of A became.
    };

    //! \brief Names the rows of the L of \p found by their places, and puts each column of both factors in the order of its rows:
    //!        transposed twice, in time proportional to its elements.
    template <typename T>
    void put_in_order(sparse_factors<T>& found)
    {
      for (std::int64_t& row : found.lower.columns) {
        row = found.row_places[static_cast<std::size_t>(row)];
      }
      for (csr_arrays<T>* const factor : {&found.lower, &found.upper}) {
        for (int turn {0}; turn < 2; ++turn) {
          const std::size_t n {factor->offsets.size() - 1};
          *factor = csr_transposed<T>({n, n, factor->offsets.data(), factor->columns.data(), factor->values.data()});
        }
      }
    }

    /*!
     * \brief The LU factorisation of a square matrix, column by column, each solved against those before it (Gilbert and Peierls:
     *        only the elements that may differ from zero visited), with row exchanges.
     *
     *        Successive columns of L of one pattern below their pivots are a block (a supernode): their elements below its last
     *        pivot lie in the same order in each, so that the search visits the block once and its update runs over whole columns.
     */
    template <typename T>
    class sparse_elimination
    {
    public:

      /*!
       * \param[in] a         The matrix's transpose by compressed rows: its columns.
       * \param[in] threshold The diagonal element is the pivot where its magnitude is at least this part of the greatest's.
       */
      sparse_elimination(const csr_view<T>& a,
                         double             threshold)
        : a_ {a}, threshold_ {threshold}, x_(a.rows, T {}), sums_(a.rows, T {}), mark_(a.rows, 0), first_(a.rows, 0), last_(a.rows, 0), low_(a.rows, 0),
          entered_(a.rows, 0), cursor_(a.rows, 0), pivots_(a.rows, 0)
      {
        out_.lower.offsets.assign(1, 0);
        out_.upper.offsets.assign(1, 0);
        out_.row_places.assign(a.rows, unplaced);
        out_.column_places.assign(a.rows, 0);
      }

      //! \brief The factors, the columns eliminated in \p order. \throws singular_matrix_error If a column has no pivot that differs from zero.
      [[nodiscard]] sparse_factors<T> factors(const std::vector<std::size_t>& order) &&
      {
        for (std::size_t k {0}; k < order.size(); ++k) {
          out_.column_places[order[k]] = static_cast<std::int64_t>(k);
          reach(order[k], k);
          for (std::size_t p {a_.start(order[k])}; p < a_.start(order[k] + 1); ++p) {
            x_[a_.column(p)] = a_.values[p];
          }
          for (std::size_t b {blocks_.size()}; b-- > 0;) {
            subtract(blocks_[b]);
          }
          store(order[k], k);
        }
        put_in_order(out_);
        return std::move(out_);
      }

    private:

      static constexpr std::int64_t unplaced {-1};

      //! \brief The most columns of a block: past it a block's exchanges cost more than it spares.
      static constexpr std::size_t block_width {128};

      //! \brief Where column \p k of L starts: at its unit diagonal.
      [[nodiscard]] std::size_t start(std::size_t k) const
      {
        return static_cast<std::size_t>(out_.lower.offsets[k]);
      }

      //! \brief Where the rows below pivot \p last start in column \p p of its block.
      [[nodiscard]] std::size_t below(std::size_t p,
                                      std::size_t last) const
      {
        return start(p) + (last - p) + 1;
      }

      //! \brief The rows \p column reaches: those not placed yet in `below_`, the blocks in `blocks_`, each after those it updates.
      void reach(std::size_t column,
                 std::size_t k)
      {
        blocks_.clear();
        below_.clear();
        for (std::size_t p {a_.start(column)}; p < a_.start(column + 1); ++p) {
          visit(a_.column(p), k);
          while (!path_.empty()) {
            const std::size_t block {path_.back()};
            const std::size_t end   {start(last_[block] + 1)};
            const std::size_t depth {path_.size()};
            while (cursor_[block] < end && path_.size() == depth) {
              visit(static_cast<std::size_t>(out_.lower.columns[cursor_[block]++]), k);
            }
            if (path_.size() == depth) {
              path_.pop_back();
              blocks_.push_back(block);
            }
          }
        }
      }

      //! \brief Reaches \p row at step \p k: a block entered for the first time goes on the path.
      void visit(std::size_t row,
                 std::size_t k)
      {
        const std::int64_t place {out_.row_places[row]};
        if (place == unplaced) {
          if (mark_[row] != k + 1) {
            mark_[row] = k + 1;
            below_.push_back(row);
          }
          return;
        }
        const auto        at    {static_cast<std::size_t>(place)};
        const std::size_t block {first_[at]};
        if (entered_[block] != k + 1) {
          entered_[block] = k + 1;
          low_[block]     = at;
          cursor_[block]  = start(last_[block]) + 1;
          path_.push_back(block);
        }
        low_[block] = std::min(low_[block], at);
      }

      //! \brief The part of U in block \p block, solved, stored and taken from the rows below it.
      void subtract(std::size_t block)
      {
        const std::size_t last  {last_[block]};
        const std::size_t tail  {start(last) + 1};
        const std::size_t count {start(last + 1) - tail};
        const T* const    held  {out_.lower.values.data()};
        solved_.clear();
        for (std::size_t p {low_[block]}; p <= last; ++p) {
          const T value {std::exchange(x_[pivots_[p]], T {})};
          out_.upper.columns.push_back(static_cast<std::int64_t>(p));
          out_.upper.values.push_back(value);
          solved_.push_back(value);
          const T* const column {held + start(p)};
          for (std::size_t q {p + 1}; q <= last; ++q) {
            x_[pivots_[q]] -= sparse_product(column[q - p], value);
          }
        }
        // The rows below, four columns at a time.
        T* const          sums  {sums_.data()};
        const std::size_t low   {low_[block]};
        std::fill_n(sums, count, T {});
        std::size_t c           {0};
        for (; c + 4 <= solved_.size(); c += 4) {
          const std::array<T, 4>        value {solved_[c], solved_[c + 1], solved_[c + 2], solved_[c + 3]};
          const std::array<const T*, 4> from  {held + below(low + c, last), held + below(low + c + 1, last), held + below(low + c + 2, last), held + below(low + c + 3, last)};
          for (std::size_t r {0}; r < count; ++r) {
            const T one {sparse_product(from[0][r], value[0]) + sparse_product(from[1][r], value[1])};
            const T two {sparse_product(from[2][r], value[2]) + sparse_product(from[3][r], value[3])};
            sums[r] += one + two;
          }
        }
        for (; c < solved_.size(); ++c) {
          const T        value {solved_[c]};
          const T* const from  {held + below(low + c, last)};
          for (std::size_t r {0}; r < count; ++r) {
            sums[r] += sparse_product(from[r], value);
          }
        }
        for (std::size_t r {0}; r < count; ++r) {
          x_[static_cast<std::size_t>(out_.lower.columns[tail + r])] -= sums_[r];
        }
      }

      //! \brief Chooses the pivot of step \p k, and stores the column of L.
      void store(std::size_t column,
                 std::size_t k)
      {
        std::size_t pivot    {a_.rows};
        double      greatest {0.0};
        for (const std::size_t row : below_) {
          const auto size {static_cast<double>(pivot_magnitude(x_[row]))};
          if (size > greatest || std::isnan(size)) { // a NaN is kept, for the solutions to show
            greatest = size;
            pivot    = row;
          }
        }
        if (pivot == a_.rows) {
          throw singular_matrix_error("sparse: the matrix is exactly singular");
        }
        if (mark_[column] == k + 1 && x_[column] != T {} && static_cast<double>(pivot_magnitude(x_[column])) >= threshold_ * greatest) {
          pivot = column;
        }
        csr_arrays<T>& l        {out_.lower};
        const T        diagonal {x_[pivot]};
        out_.upper.columns.push_back(static_cast<std::int64_t>(k));
        out_.upper.values.push_back(diagonal);
        out_.upper.offsets.push_back(static_cast<std::int64_t>(out_.upper.values.size()));
        out_.row_places[pivot] = static_cast<std::int64_t>(k);
        pivots_[k]             = pivot;
        l.columns.push_back(static_cast<std::int64_t>(pivot));
        l.values.push_back(T(1));
        if (continues(k)) {
          const std::size_t block {first_[k - 1]};
          first_[k]    = block;
          last_[block] = k;
          bring_first(block, k, pivot);
          for (std::size_t p {start(k - 1) + 2}; p < start(k); ++p) {
            put(static_cast<std::size_t>(l.columns[p]), diagonal);
          }
        }
        else {
          first_[k] = k;
          last_[k]  = k;
          for (const std::size_t row : below_) {
            if (row != pivot) {
              put(row, diagonal);
            }
          }
        }
        x_[pivot] = T {};
        l.offsets.push_back(static_cast<std::int64_t>(l.values.size()));
      }

      //! \brief Stores the element of L at \p row, over \p diagonal, and clears it.
      void put(std::size_t row,
               const T&    diagonal)
      {
        out_.lower.columns.push_back(static_cast<std::int64_t>(row));
        out_.lower.values.push_back(quotient_of(x_[row], diagonal));
        x_[row] = T {};
      }

      //! \brief Whether column \p k has the rows of the one before it below its pivot, and joins its block: that block, reached,
      //!        gives every one of its rows, so as many are the same.
      [[nodiscard]] bool continues(std::size_t k) const
      {
        return k > 0 && entered_[first_[k - 1]] == k + 1 && below_.size() == start(k) - start(k - 1) - 1 && k - first_[k - 1] < block_width;
      }

      //! \brief Puts \p pivot, the row of step \p k, first of the rows below the pivots of each column of \p block before it.
      void bring_first(std::size_t block,
                       std::size_t k,
                       std::size_t pivot)
      {
        csr_arrays<T>&    l    {out_.lower};
        const std::size_t tail {start(k - 1) + 1};
        std::size_t       at   {0};
        while (static_cast<std::size_t>(l.columns[tail + at]) != pivot) {
          ++at;
        }
        for (std::size_t p {block}; p < k; ++p) {
          const std::size_t first {start(p) + (k - p)};
          std::swap(l.columns[first], l.columns[first + at]);
          std::swap(l.values[first], l.values[first + at]);
        }
      }

      csr_view<T>              a_;
      double                   threshold_;
      sparse_factors<T>        out_;
      buffer<T>                x_;       // the column being solved, in full
      buffer<T>                sums_;    // a block's update of the rows below it
      std::vector<std::size_t> mark_;    // the step, from 1, that last reached each row not placed
      std::vector<std::size_t> first_;   // the first column of the block each column is in
      std::vector<std::size_t> last_;    // the last column of each block, by its first
      std::vector<std::size_t> low_;     // the first column reached of each block
      std::vector<std::size_t> entered_; // the step, from 1, that last reached each block
      std::vector<std::size_t> cursor_;  // where the search is among each block's rows
      std::vector<std::size_t> pivots_;  // the row of each pivot
      std::vector<std::size_t> blocks_;
      std::vector<std::size_t> below_;
      std::vector<std::size_t> path_;
      std::vector<T>           solved_; // the elements of U in the block being subtracted
    };

    //! \brief A set of integers below a bound, taken out in increasing order: a bit for each, and one for each word of them that is
    //!        not zero.
    class ordered_places
    {
    public:

      //! \param[in] bound One past the greatest it may hold.
      explicit ordered_places(std::size_t bound)
        : words_((bound / width) + 1, 0), filled_((bound / (width * width)) + 1, 0)
      {}

      //! \brief Puts \p place in.
      void insert(std::size_t place)
      {
        const std::size_t word {place / width};
        words_[word]           |= std::uint64_t {1} << (place % width);
        filled_[word / width]  |= std::uint64_t {1} << (word % width);
      }

      //! \brief Takes out the least, no less than \p from, under which there is none; \ref none when it is empty.
      [[nodiscard]] std::size_t take(std::size_t from)
      {
        for (std::size_t block {from / (width * width)}; block < filled_.size(); ++block) {
          if (filled_[block] != 0) {
            const std::size_t word  {(block * width) + static_cast<std::size_t>(std::countr_zero(filled_[block]))};
            const std::size_t place {(word * width) + static_cast<std::size_t>(std::countr_zero(words_[word]))};
            words_[word]            &= words_[word] - 1;
            if (words_[word] == 0) {
              filled_[block] &= filled_[block] - 1;
            }
            return place;
          }
        }
        return none;
      }

      static constexpr std::size_t none {std::numeric_limits<std::size_t>::max()}; //!< No place.

    private:

      static constexpr std::size_t width {64};

      std::vector<std::uint64_t> words_;
      std::vector<std::uint64_t> filled_;
    };

    /*!
     * \brief The incomplete LU factorisation of a matrix by columns, with threshold partial pivoting (Saad's ILUTP): the complete
     *        one's steps, each column's small elements left out as they come (\ref incomplete_lu_rules).
     */
    template <typename T>
    class incomplete_elimination
    {
    public:

      /*!
       * \param[in] a     The matrix, by compressed columns.
       * \param[in] rules What is left out.
       */
      incomplete_elimination(const csr_view<T>&         a,
                             const incomplete_lu_rules& rules)
        : a_ {a}, rules_ {rules}, tolerance_ {rules.drop}, x_(a.rows, T {}), mark_(a.rows, 0), pivots_(a.rows, 0), waiting_ {a.rows}
      {
        out_.lower.offsets.assign(1, 0);
        out_.upper.offsets.assign(1, 0);
        out_.row_places.assign(a.rows, unplaced);
        out_.column_places.assign(a.rows, 0);
      }

      //! \brief The factors, the columns eliminated in \p order. \throws singular_matrix_error If a column has no pivot that
      //!        differs from zero, and nothing was left out before it.
      [[nodiscard]] sparse_factors<T> factors(const std::vector<std::size_t>& order) &&
      {
        std::size_t given {0};
        for (std::size_t k {0}; k < order.size(); ++k) {
          const std::size_t column {order[k]};
          const std::size_t count  {a_.start(column + 1) - a_.start(column)};
          given                     += count;
          out_.column_places[column] = static_cast<std::int64_t>(k);
          eliminate(column, k);
          choose_pivot(column, k);
          std::size_t most {unlimited};
          if (rules_.by_column) {
            most = allowed(count);
          }
          if (rules_.by_area) {
            const std::size_t all    {allowed(given)};
            const std::size_t stored {out_.lower.values.size() + out_.upper.values.size() + 2}; // with the two diagonals
            most = std::min(most, all > stored ? all - stored : 0);
          }
          keep_greatest(most);
          store(k);
          if (rules_.dynamic) {
            const bool over {out_.lower.values.size() + out_.upper.values.size() > allowed(given)};
            tolerance_ = over ? std::min(1.0, std::max(2.0 * tolerance_, std::numeric_limits<double>::epsilon())) : std::max(rules_.drop, tolerance_ / 2.0);
          }
        }
        put_in_order(out_);
        return std::move(out_);
      }

    private:

      static constexpr std::int64_t unplaced  {-1};
      static constexpr std::size_t  unlimited {std::numeric_limits<std::size_t>::max()};

      //! \brief An element of the column being eliminated.
      struct candidate
      {
        double      size;  //!< Its magnitude beside its column's of A (in U) or its pivot's (in L).
        bool        upper; //!< Whether it is of U.
        std::size_t place; //!< The place of its row in U, or its row in L.
        T           value; //!< Itself.
      };

      //! \brief The elements the fill allows for \p count of A's.
      [[nodiscard]] std::size_t allowed(std::size_t count) const
      {
        const double most {rules_.fill * static_cast<double>(count)};
        return most < static_cast<double>(unlimited) ? static_cast<std::size_t>(most) : unlimited;
      }

      //! \brief Adds \p value at \p row of the column of step \p k, a row met for the first time put with those to eliminate or those below.
      void add(std::size_t row,
               const T&    value,
               std::size_t k)
      {
        if (mark_[row] != k + 1) {
          mark_[row] = k + 1;
          if (out_.row_places[row] == unplaced) {
            below_.push_back(row);
          }
          else {
            waiting_.insert(static_cast<std::size_t>(out_.row_places[row]));
          }
        }
        x_[row] += value;
      }

      //! \brief Subtracts from \p column the columns of L its elements of U ask for, the first first; one below the tolerance is left
      //!        out, and its column with it.
      void eliminate(std::size_t column,
                     std::size_t k)
      {
        kept_.clear();
        below_.clear();
        greatest_ = 0.0;
        for (std::size_t p {a_.start(column)}; p < a_.start(column + 1); ++p) {
          greatest_ = std::max(greatest_, static_cast<double>(pivot_magnitude(a_.values[p])));
          add(a_.column(p), a_.values[p], k);
        }
        for (std::size_t place {waiting_.take(0)}; place != ordered_places::none; place = waiting_.take(place)) {
          const T      value {std::exchange(x_[pivots_[place]], T {})};
          const double size  {static_cast<double>(pivot_magnitude(value))};
          if (value == T {}) {
            continue;
          }
          if (size < tolerance_ * greatest_) {
            left_out_ = true;
            continue;
          }
          kept_.push_back({size / greatest_, true, place, value});
          for (auto p {static_cast<std::size_t>(out_.lower.offsets[place]) + 1}; p < static_cast<std::size_t>(out_.lower.offsets[place + 1]); ++p) {
            add(static_cast<std::size_t>(out_.lower.columns[p]), -sparse_product(out_.lower.values[p], value), k);
          }
        }
      }

      //! \brief Places the pivot of step \p k, and puts the quotients of the rows below it with the elements kept.
      void choose_pivot(std::size_t column,
                        std::size_t k)
      {
        std::size_t pivot    {a_.rows};
        double      greatest {0.0};
        for (const std::size_t row : below_) {
          const auto size {static_cast<double>(pivot_magnitude(x_[row]))};
          if (size > greatest || std::isnan(size)) { // a NaN is kept, for the solutions to show
            greatest = size;
            pivot    = row;
          }
        }
        if (pivot == a_.rows) {
          pivot = substitute(column);
        }
        else if (mark_[column] == k + 1 && x_[column] != T {} && // of a row placed, eliminated, x_ holds a zero
                 static_cast<double>(pivot_magnitude(x_[column])) >= rules_.threshold * greatest) {
          pivot = column;
        }
        diagonal_              = x_[pivot];
        pivots_[k]             = pivot;
        out_.row_places[pivot] = static_cast<std::int64_t>(k);
        for (const std::size_t row : below_) {
          const T value {std::exchange(x_[row], T {})};
          if (row == pivot || value == T {}) {
            continue;
          }
          const T      quotient {quotient_of(value, diagonal_)};
          const double size     {static_cast<double>(pivot_magnitude(quotient))};
          if (size < tolerance_) {
            left_out_ = true;
            continue;
          }
          kept_.push_back({size, false, row, quotient});
        }
      }

      //! \brief A row for the pivot of a column the elements left out took it from, its element made the greatest of the column of A.
      //! \throws singular_matrix_error If none was left out, or that column is zero.
      [[nodiscard]] std::size_t substitute(std::size_t column)
      {
        if (!left_out_ || greatest_ == 0.0) {
          throw singular_matrix_error("sparse: the matrix is exactly singular");
        }
        while (out_.row_places[free_] != unplaced) {
          ++free_;
        }
        const std::size_t row {out_.row_places[column] == unplaced ? column : free_};
        x_[row] = T(static_cast<magnitude_t<T>>(greatest_));
        return row;
      }

      //! \brief Leaves out all but the \p most greatest elements kept, those of one size the first of U, then of L by their rows.
      void keep_greatest(std::size_t most)
      {
        if (kept_.size() <= most) {
          return;
        }
        const auto before {[](const candidate& a, const candidate& b) {
                             const bool a_nan {std::isnan(a.size)};
                             const bool b_nan {std::isnan(b.size)};
                             if (a_nan != b_nan) {
                               return a_nan;
                             }
                             if (!a_nan && a.size != b.size) {
                               return a.size > b.size;
                             }
                             return a.upper != b.upper ? a.upper : a.place < b.place;
                           }};
        std::nth_element(kept_.begin(), kept_.begin() + static_cast<std::ptrdiff_t>(most), kept_.end(), before);
        kept_.resize(most);
        left_out_ = true;
      }

      //! \brief Stores the elements kept, and the two diagonals.
      void store(std::size_t k)
      {
        csr_arrays<T>& l {out_.lower};
        csr_arrays<T>& u {out_.upper};
        l.columns.push_back(static_cast<std::int64_t>(pivots_[k]));
        l.values.push_back(T(1));
        for (const candidate& element : kept_) {
          csr_arrays<T>& factor {element.upper ? u : l};
          factor.columns.push_back(static_cast<std::int64_t>(element.place));
          factor.values.push_back(element.value);
        }
        u.columns.push_back(static_cast<std::int64_t>(k));
        u.values.push_back(diagonal_);
        l.offsets.push_back(static_cast<std::int64_t>(l.values.size()));
        u.offsets.push_back(static_cast<std::int64_t>(u.values.size()));
      }

      csr_view<T>              a_;
      incomplete_lu_rules      rules_;
      double                   tolerance_;
      sparse_factors<T>        out_;
      buffer<T>                x_;                // the column being eliminated, in full
      std::vector<std::size_t> mark_;             // the step, from 1, that last met each row
      std::vector<std::size_t> pivots_;           // the row of each pivot
      ordered_places           waiting_;          // the places in U still to eliminate
      std::vector<std::size_t> below_;            // the rows met that are not placed
      std::vector<candidate>   kept_;
      T                        diagonal_ {};
      double                   greatest_ {0.0};   // of the column of A
      std::size_t              free_     {0};     // no row before it is without a place
      bool                     left_out_ {false}; // whether an element has been
    };

    //! \brief How \ref solve_triangular reads its matrix.
    struct triangular_system
    {
      bool lower     {true};  //!< Whether the elements at or before each line's own place are the triangle's, or those from it on.
      bool across    {false}; //!< Whether the lines are the system's columns, or its rows.
      bool unit      {false}; //!< Whether the diagonal is one, whatever is stored.
      bool conjugate {false}; //!< Whether each element is conjugated.
    };

    //! \brief \p x, a real number its own conjugate.
    template <typename T>
    [[nodiscard]] T conjugate_if(const T& x,
                                 bool /*conjugate*/) noexcept
    {
      return x;
    }

    //! \brief The conjugate of \p x where \p conjugate, else \p x.
    template <split_complex T>
    [[nodiscard]] T conjugate_if(const T& x,
                                 bool     conjugate) noexcept
    {
      return conjugate ? std::conj(x) : x;
    }

    /*!
     * \brief Solves the triangular system of \p a in place, \p x of \p width columns row after row. The elements of \p a outside
     *        the triangle are not read.
     * \throws singular_matrix_error If an element of the diagonal is zero or not stored.
     */
    template <typename T>
    void solve_triangular(const csr_view<T>&       a,
                          const triangular_system& system,
                          T*                       x,
                          std::size_t              width)
    {
      const bool forward {system.lower != system.across};
      for (std::size_t step {0}; step < a.rows; ++step) {
        const std::size_t         i     {forward ? step : a.rows - 1 - step};
        const std::int64_t* const first {a.columns + a.start(i)};
        const std::int64_t* const last  {a.columns + a.start(i + 1)};
        const std::int64_t* const own   {std::lower_bound(first, last, static_cast<std::int64_t>(i))};
        const bool                held  {own != last && *own == static_cast<std::int64_t>(i)};
        const auto                place {static_cast<std::size_t>(own - a.columns)};
        const std::size_t         begin {system.lower ? a.start(i) : place + (held ? 1U : 0U)};
        const std::size_t         end   {system.lower ? place : a.start(i + 1)};
        const T                   pivot {system.unit ? T(1) : held ? conjugate_if(a.values[place], system.conjugate) : T {}};
        if (pivot == T {}) {
          throw singular_matrix_error("sparse: the triangular matrix has a zero on its diagonal");
        }
        T* const row {x + (i * width)};
        if (!system.across) {
          for (std::size_t k {begin}; k < end; ++k) {
            const T        value {conjugate_if(a.values[k], system.conjugate)};
            const T* const from  {x + (a.column(k) * width)};
            for (std::size_t j {0}; j < width; ++j) {
              row[j] -= sparse_product(value, from[j]);
            }
          }
        }
        for (std::size_t j {0}; j < width && !system.unit; ++j) {
          row[j] = quotient_of(row[j], pivot);
        }
        if (system.across) {
          for (std::size_t k {begin}; k < end; ++k) {
            const T  value {conjugate_if(a.values[k], system.conjugate)};
            T* const to    {x + (a.column(k) * width)};
            for (std::size_t j {0}; j < width; ++j) {
              to[j] -= sparse_product(value, row[j]);
            }
          }
        }
      }
    }

    //! \brief Which of `A x = b`, `Aᵀ x = b` and `Aᴴ x = b` \ref solve_factored solves.
    enum class sparse_system
    {
      plain,      //!< `A x = b`.
      transposed, //!< `Aᵀ x = b`.
      adjoint,    //!< `Aᴴ x = b`.
    };

    //! \brief Solves a system of `Pr A Pc = L U`, L and U by columns (\p l and \p u their lines), \p b of \p width columns row after row.
    template <typename T>
    [[nodiscard]] buffer<T> solve_factored(const csr_view<T>&            l,
                                           const csr_view<T>&            u,
                                           std::span<const std::int64_t> row_places,
                                           std::span<const std::int64_t> column_places,
                                           sparse_system                 system,
                                           const T*                      b,
                                           std::size_t                   width)
    {
      const std::size_t n        {l.rows};
      const bool        plain    {system == sparse_system::plain};
      const bool        adjoint  {system == sparse_system::adjoint};
      const auto        given    {plain ? row_places : column_places};
      const auto        answered {plain ? column_places : row_places};
      buffer<T>         y(n * width);
      for (std::size_t i {0}; i < n; ++i) {
        std::copy_n(b + (i * width), width, y.data() + (static_cast<std::size_t>(given[i]) * width));
      }
      const triangular_system lower {.lower = false, .across = plain, .unit = true, .conjugate = adjoint}; // L's columns run from its diagonal on
      const triangular_system upper {.lower = true, .across = plain, .unit = false, .conjugate = adjoint};
      solve_triangular(plain ? l : u, plain ? lower : upper, y.data(), width);
      solve_triangular(plain ? u : l, plain ? upper : lower, y.data(), width);
      buffer<T> x(n * width);
      for (std::size_t i {0}; i < n; ++i) {
        std::copy_n(y.data() + (static_cast<std::size_t>(answered[i]) * width), width, x.data() + (i * width));
      }
      return x;
    }
  } // namespace detail

  /*!
   * \brief The LU factorisation of a square sparse matrix with partial pivoting, to solve systems with.
   *
   * \code
   * const numerical::sparse_lu_decomposition<double> lu {a}; // a csr_matrix<double>
   * const auto x = lu.solve(b);
   * \endcode
   *
   * \tparam T A real or complex floating type.
   */
  template <typename T>
  class sparse_lu_decomposition
  {
  public:

    /*!
     * \brief Factorises \p a.
     * \throws dimension_error If it is not square.
     * \throws singular_matrix_error If it is exactly singular.
     */
    explicit sparse_lu_decomposition(const csr_matrix<T>& a)
      : n_ {a.rows()}
    {
      if (a.rows() != a.cols()) {
        throw dimension_error("sparse: the matrix to factorise is not square");
      }
      // A's rows are its transpose's columns: that is the matrix factorised, and A the transpose of the systems solved.
      detail::column_ordering ordering {a.offsets(), a.columns()};
      factors_ = detail::sparse_elimination<T> {{n_, n_, a.offsets().data(), a.columns().data(), a.values().data()}, 1.0}.factors(ordering.order());
    }

    /*!
     * \brief Factorises \p a incompletely: the product of the factors is near \p a, and \ref solve a preconditioner.
     * \throws dimension_error If it is not square.
     * \throws singular_matrix_error If a column has no pivot that differs from zero, and nothing was left out before it.
     */
    sparse_lu_decomposition(const csr_matrix<T>&       a,
                            const incomplete_lu_rules& rules)
      : n_ {a.rows()}
    {
      if (a.rows() != a.cols()) {
        throw dimension_error("sparse: the matrix to factorise is not square");
      }
      detail::column_ordering ordering {a.offsets(), a.columns()};
      factors_ = detail::incomplete_elimination<T> {{n_, n_, a.offsets().data(), a.columns().data(), a.values().data()}, rules}.factors(ordering.order());
    }

    //! \brief The number of elements of the two factors.
    [[nodiscard]] std::size_t stored() const noexcept
    {
      return factors_.lower.values.size() + factors_.upper.values.size();
    }

    //! \brief The solution of `A x = b`. \throws dimension_error If the sizes differ.
    [[nodiscard]] vector<T> solve(const vector<T>& b) const
    {
      if (b.size() != n_) {
        throw dimension_error("sparse: the right-hand side does not fit the matrix");
      }
      return vector<T>(solved(std::to_address(b.begin()), 1));
    }

    //! \brief The solution of `A X = B`. \throws dimension_error If the rows differ.
    [[nodiscard]] matrix<T> solve(const matrix<T>& b) const
    {
      if (b.rows() != n_) {
        throw dimension_error("sparse: the right-hand side does not fit the matrix");
      }
      return matrix<T>(n_, b.cols(), solved(std::to_address(b.begin()), b.cols()));
    }

  private:

    [[nodiscard]] buffer<T> solved(const T*    b,
                                   std::size_t width) const
    {
      const detail::csr_arrays<T>& l {factors_.lower};
      const detail::csr_arrays<T>& u {factors_.upper};
      return detail::solve_factored<T>({n_, n_, l.offsets.data(), l.columns.data(), l.values.data()}, {n_, n_, u.offsets.data(), u.columns.data(), u.values.data()},
                                       factors_.row_places, factors_.column_places, detail::sparse_system::transposed, b, width);
    }

    std::size_t               n_;
    detail::sparse_factors<T> factors_;
  };
} // namespace numerical

#endif // NUMERICAL_SPARSE_LU_HPP
