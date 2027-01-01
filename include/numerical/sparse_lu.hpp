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
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "buffer.hpp"
#include "factorizations.hpp"
#include "gemm.hpp"
#include "matrix.hpp"
#include "simd.hpp"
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
        : n_ {offsets.size() - 1}, sets_(n_), within_(n_), of_columns_(rows.size()), weight_(n_, 1), degree_(n_, 0), next_(n_, none), previous_(n_, none),
          heads_(n_ + 1, none), merged_(n_, none), left_(n_, 0), stamp_(n_, none), seen_(n_, none), made_(n_, none), above_(n_, none)
      {
        // A row nearly full joins every column whatever the order: left out, it hides nothing. A column nearly full is read again
        // at each pivot it meets: put last, as COLAMD's, where it fills nothing else.
        const auto dense   {static_cast<std::size_t>(std::max(16.0, 10.0 * std::sqrt(static_cast<double>(n_))))};
        const auto entries {[&](std::size_t j) {
                              return rows.subspan(static_cast<std::size_t>(offsets[j]), static_cast<std::size_t>(offsets[j + 1] - offsets[j]));
                            }};
        for (std::size_t j {0}; j < n_; ++j) {
          if (entries(j).size() > dense) {
            weight_[j] = 0;
            aside_.push_back(j);
            continue;
          }
          for (const std::int64_t row : entries(j)) {
            ++sets_[static_cast<std::size_t>(row)].room;
          }
        }
        std::size_t total {0};
        for (column_set& set : sets_) {
          set.room  = set.room > dense ? 0 : set.room;
          set.begin = total;
          set.size  = set.room;
          total    += set.room;
        }
        of_sets_.resize(total);
        std::size_t at {0};
        for (std::size_t j {0}; j < n_; ++j) {
          within_[j].begin = at;
          if (weight_[j] == 0) {
            continue;
          }
          for (const std::int64_t row : entries(j)) {
            const auto  s   {static_cast<std::size_t>(row)};
            column_set& set {sets_[s]};
            if (set.room != 0) {
              of_sets_[set.begin + set.count++] = j;
              of_columns_[at++]                 = s;
              degree_[j]                       += set.size - 1;
            }
          }
          within_[j].count = at - within_[j].begin;
        }
        least_ = n_;
        for (std::size_t j {n_}; j-- > 0;) {
          if (weight_[j] != 0) {
            degree_[j] = std::min(degree_[j], n_ - 1);
            link(j);
          }
        }
      }

      //! \brief The columns, the first eliminated first: those of each branch of the elimination tree together, which changes
      //!        no element of the factors and puts the columns of one pattern side by side.
      [[nodiscard]] std::vector<std::size_t> order()
      {
        eliminated_.reserve(n_);
        const std::size_t ordered {n_ - aside_.size()};
        while (eliminated_.size() < ordered) {
          while (heads_[least_] == none) {
            ++least_;
          }
          const std::size_t pivot {heads_[least_]};
          unlink(pivot);
          steps_.push_back(eliminated_.size());
          append(pivot);
          eliminate(pivot);
        }
        // The steps under each, linked; a step comes after all those under it.
        const std::size_t        count {steps_.size()};
        std::vector<std::size_t> first(count + 1, none);
        std::vector<std::size_t> other(count, none);
        steps_.push_back(ordered);
        for (std::size_t step {0}; step < count; ++step) {
          const std::size_t parent {above_[step] == none ? count : above_[step]};
          other[step]   = first[parent];
          first[parent] = step;
        }
        std::vector<std::size_t> out;
        out.reserve(n_);
        std::vector<std::size_t> path;
        for (std::size_t root {first[count]}; root != none; root = other[root]) {
          path.push_back(root);
          while (!path.empty()) {
            const std::size_t step {path.back()};
            if (first[step] != none) {
              path.push_back(std::exchange(first[step], other[first[step]]));
              continue;
            }
            path.pop_back();
            for (std::size_t p {steps_[step]}; p < steps_[step + 1]; ++p) {
              out.push_back(eliminated_[p]);
            }
          }
        }
        out.insert(out.end(), aside_.begin(), aside_.end());
        return out;
      }

    private:

      static constexpr std::size_t none {static_cast<std::size_t>(-1)};

      //! \brief The columns of a row, or of the rows joined into it.
      struct column_set
      {
        std::size_t begin {0}; //!< Where they start in `of_sets_`.
        std::size_t count {0}; //!< How many are there, some of them eliminated or merged since.
        std::size_t room  {0}; //!< How many fit.
        std::size_t size  {0}; //!< Those left, by weight: 0 once joined to another.
      };

      //! \brief The sets a column is in.
      struct set_list
      {
        std::size_t begin {0}; //!< Where they start in `of_columns_`.
        std::size_t count {0}; //!< How many.
      };

      [[nodiscard]] std::span<std::size_t> columns_of(std::size_t s)
      {
        return std::span<std::size_t>(of_sets_).subspan(sets_[s].begin, sets_[s].count);
      }

      [[nodiscard]] std::span<std::size_t> sets_of(std::size_t j)
      {
        return std::span<std::size_t>(of_columns_).subspan(within_[j].begin, within_[j].count);
      }

      //! \brief Takes the sets \p gone says from those of column \p j.
      template <typename Gone>
      void leave(std::size_t j,
                 Gone        gone)
      {
        const auto sets {sets_of(j)};
        within_[j].count = static_cast<std::size_t>(std::remove_if(sets.begin(), sets.end(), gone) - sets.begin());
      }

      //! \brief Set \p s, joined or found within the last step's: the step that made it, if one did, comes before that one.
      void close(std::size_t s)
      {
        if (made_[s] != none) {
          above_[made_[s]] = steps_.size() - 1;
        }
        sets_[s].size  = 0;
        sets_[s].count = 0;
      }

      void link(std::size_t j)
      {
        std::size_t& head {heads_[degree_[j]]};
        next_[j]     = head;
        previous_[j] = none;
        if (head != none) {
          previous_[head] = j;
        }
        head   = j;
        least_ = std::min(least_, degree_[j]);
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

      //! \brief Column \p j and those merged into it, eliminated at the last step.
      void append(std::size_t j)
      {
        weight_[j] = 0;
        for (std::size_t k {j}; k != none; k = merged_[k]) {
          eliminated_.push_back(k);
        }
      }

      //! \brief Merges column \p k into column \p j, in the same sets: one from now on.
      void merge(std::size_t j,
                 std::size_t k)
      {
        weight_[j]      += weight_[k];
        weight_[k]       = 0;
        within_[k].count = 0;
        std::size_t last {k};
        while (merged_[last] != none) {
          last = merged_[last];
        }
        merged_[last] = std::exchange(merged_[j], k);
      }

      //! \brief Joins the sets \p pivot is in, into the first, and brings the degrees of its columns up to date.
      void eliminate(std::size_t pivot)
      {
        const auto pivot_sets {sets_of(pivot)};
        if (pivot_sets.empty()) {
          return;
        }
        joined_.clear();
        const std::size_t target {pivot_sets.front()};
        std::size_t       widest {target};
        for (const std::size_t s : pivot_sets) {
          for (const std::size_t j : columns_of(s)) {
            if (weight_[j] != 0 && seen_[j] != pivot) {
              seen_[j] = pivot;
              joined_.push_back(j);
              unlink(j);
            }
          }
          close(s);
          widest = sets_[s].room > sets_[widest].room ? s : widest;
        }
        made_[target] = steps_.size() - 1;
        // What each other set keeps outside the joined one.
        for (const std::size_t j : joined_) {
          leave(j, [this](std::size_t s) { return sets_[s].size == 0; });
          for (const std::size_t s : sets_of(j)) {
            if (stamp_[s] != pivot) {
              stamp_[s] = pivot;
              left_[s]  = sets_[s].size;
            }
            left_[s] -= weight_[j];
          }
        }
        hashes_.clear();
        std::size_t total {0};
        for (const std::size_t j : joined_) {
          leave(j, [this](std::size_t s) {
                  if (left_[s] == 0 && sets_[s].size != 0) { // a set within the joined one says nothing more
                    close(s);
                  }
                  return left_[s] == 0;
                });
          if (within_[j].count == 0) { // its elements fall where the pivot's do: eliminated with it
            append(j);
            continue;
          }
          total += weight_[j];
          const auto sets {sets_of(j)};
          hashes_.emplace_back(std::accumulate(sets.begin(), sets.end(), std::size_t {0}), j);
        }
        // Columns in the same sets are one from now on.
        std::sort(hashes_.begin(), hashes_.end());
        for (std::size_t a {0}; a < hashes_.size(); ++a) {
          const std::size_t j    {hashes_[a].second};
          const auto        sets {sets_of(j)};
          for (std::size_t b {a + 1}; weight_[j] != 0 && b < hashes_.size() && hashes_[b].first == hashes_[a].first; ++b) {
            const std::size_t k      {hashes_[b].second};
            const auto        others {sets_of(k)};
            if (weight_[k] != 0 && std::is_permutation(sets.begin(), sets.end(), others.begin(), others.end())) {
              merge(j, k);
            }
          }
        }
        std::erase_if(joined_, [this](std::size_t j) { return weight_[j] == 0; });
        for (const std::size_t j : joined_) {
          std::size_t degree {total - weight_[j]};
          for (const std::size_t s : sets_of(j)) {
            degree += left_[s];
          }
          of_columns_[within_[j].begin + within_[j].count++] = target; // in the place of one of the sets joined
          degree_[j]                                         = std::min(degree, n_ - 1);
          link(j);
        }
        // In the room of the widest of the sets joined, or past them all.
        column_set& set {sets_[target]};
        std::swap(set.begin, sets_[widest].begin);
        std::swap(set.room, sets_[widest].room);
        if (joined_.size() > set.room) {
          set.begin = of_sets_.size();
          set.room  = joined_.size();
          of_sets_.resize(set.begin + set.room);
        }
        std::copy(joined_.begin(), joined_.end(), of_sets_.begin() + static_cast<std::ptrdiff_t>(set.begin));
        set.count = joined_.size();
        set.size  = total;
      }

      std::size_t                                      n_;
      std::vector<column_set>                          sets_;
      std::vector<std::size_t>                         of_sets_;    // the columns of each
      std::vector<set_list>                            within_;
      std::vector<std::size_t>                         of_columns_; // the sets of each column
      std::vector<std::size_t>                         aside_;      // the columns nearly full, eliminated last
      std::vector<std::size_t>                         weight_;     // the columns each stands for, 0 once eliminated or merged
      std::vector<std::size_t>                         degree_;     // the columns of each degree, linked
      std::vector<std::size_t>                         next_;
      std::vector<std::size_t>                         previous_;
      std::vector<std::size_t>                         heads_;
      std::size_t                                      least_ {0};  // no column has a degree under it
      std::vector<std::size_t>                         merged_;     // the next of those merged into one
      std::vector<std::size_t>                         left_;
      std::vector<std::size_t>                         stamp_;
      std::vector<std::size_t>                         seen_;
      std::vector<std::size_t>                         made_;       // the step that joined each set, if one did
      std::vector<std::size_t>                         above_;      // the step that joined each step's set, if one did
      std::vector<std::size_t>                         steps_;      // where each starts in `eliminated_`: a pivot, and the columns eliminated with it
      std::vector<std::size_t>                         eliminated_;
      std::vector<std::size_t>                         joined_;     // the columns of the set being joined
      std::vector<std::pair<std::size_t, std::size_t>> hashes_;     // each of them, after the sum of its sets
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
     *        Successive columns of L of one pattern below their pivots are a block (a supernode), a rectangle by columns whose rows
     *        are listed once, those of its pivots first: the search visits the block once and its update runs over whole columns.
     *        Columns go by panels: each block before the panel updates all of those it reaches in one product, and what is left to
     *        solve of a column, against those of its own panel, reaches no block before it.
     *
     *        Once the pivot of a later column that a block updates is among the block's rows, that column has the others: the
     *        search goes through it, and visits no more of the block than its rows placed by then (Eisenstat and Liu).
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
        : a_ {a}, threshold_ {threshold}, x_(a.rows * panel_width, T {}), sums_(a.rows * panel_width, T {}), mark_(a.rows, 0), first_(a.rows, 0), held_(a.rows), low_(a.rows, 0),
          entered_(a.rows, 0), pivots_(a.rows, 0)
      {
        out_.upper.offsets.assign(1, 0);
        out_.row_places.assign(a.rows, unplaced);
        out_.column_places.assign(a.rows, 0);
      }

      //! \brief The factors, the columns eliminated in \p order. \throws singular_matrix_error If a column has no pivot that differs from zero.
      [[nodiscard]] sparse_factors<T> factors(const std::vector<std::size_t>& order) &&
      {
        for (std::size_t begin {0}; begin < order.size(); begin += panel_width) {
          const auto columns {std::span<const std::size_t>(order).subspan(begin, std::min(panel_width, order.size() - begin))};
          update_panel(columns);
          for (std::size_t j {0}; j < columns.size(); ++j) {
            const std::size_t k {begin + j};
            out_.column_places[columns[j]] = static_cast<std::int64_t>(k);
            finish(columns[j], begin, j);
          }
        }
        gather_lower();
        return std::move(out_);
      }

    private:

      static constexpr std::int64_t unplaced {-1};

      //! \brief The columns of a panel.
      static constexpr std::size_t panel_width {16};

      //! \brief The most columns of a block: past it a block's exchanges cost more than it spares.
      static constexpr std::size_t block_width {128};

      //! \brief The columns of a block's triangle solved one by one before their update of its others.
      static constexpr std::size_t group {8};

      //! \brief A block of columns of L, each of its rows' elements from the first pivot's on, those over its own not set.
      struct column_block
      {
        std::size_t last   {0}; //!< Its last column.
        std::size_t height {0}; //!< Its rows.
        std::size_t rows   {0}; //!< Where they start in `rows_`.
        std::size_t values {0}; //!< Where its elements start in the values of L.
        std::size_t begin  {0}; //!< The first of the places its search visits in `search_`, once pruned.
        std::size_t end    {0}; //!< One past the last: none while it is not pruned, for a pruned one has a place at least.
        std::size_t zeros  {0}; //!< The elements it holds only to be a rectangle.
      };

      //! \brief What a column of the panel takes from a block.
      struct block_part
      {
        std::size_t block  {0}; //!< The block, by its first column.
        std::size_t column {0}; //!< The column of the panel.
        std::size_t low    {0}; //!< The first column of the block it reaches.
      };

      //! \brief The rows below the last pivot of \p block, a block's first column.
      [[nodiscard]] std::span<const std::size_t> rows_below(std::size_t block) const
      {
        const column_block& held  {held_[block]};
        const std::size_t   width {held.last - block + 1};
        return std::span<const std::size_t>(rows_).subspan(held.rows + width, held.height - width);
      }

      //! \brief Reads the panel \p columns into `x_`, and solves it against the blocks before it.
      void update_panel(std::span<const std::size_t> columns)
      {
        parts_.clear();
        for (std::size_t j {0}; j < columns.size(); ++j) {
          start_search();
          for (std::size_t p {a_.start(columns[j])}; p < a_.start(columns[j] + 1); ++p) {
            x_[(a_.column(p) * panel_width) + j] = a_.values[p];
            visit(a_.column(p));
          }
          search();
          panel_below_[j].swap(below_);
          for (const std::size_t block : blocks_) {
            parts_.push_back({block, j, low_[block]});
          }
          panel_parts_[j].clear();
        }
        std::sort(parts_.begin(), parts_.end(), [](const block_part& a, const block_part& b) { return a.block != b.block ? a.block < b.block : a.column < b.column; });
        for (std::size_t from {0}, to {0}; from < parts_.size(); from = to) {
          while (to < parts_.size() && parts_[to].block == parts_[from].block) {
            panel_parts_[parts_[to].column].push_back(parts_[to]);
            ++to;
          }
          subtract(std::span<const block_part>(parts_).subspan(from, to - from));
        }
      }

      //! \brief Solves column \p j of the panel from \p begin against those before it there, and stores it.
      void finish(std::size_t column,
                  std::size_t begin,
                  std::size_t j)
      {
        start_search();
        for (const std::size_t row : panel_below_[j]) {
          visit(row);
        }
        search();
        for (const block_part& part : panel_parts_[j]) {
          store_upper(part.low, std::min(held_[part.block].last + 1, begin), j);
        }
        std::sort(blocks_.begin(), blocks_.end());
        for (const std::size_t block : blocks_) {
          const block_part part {block, j, low_[block]};
          subtract({&part, 1});
          store_upper(part.low, held_[block].last + 1, j);
        }
        store(column, begin + j, j);
        for (const block_part& part : panel_parts_[j]) {
          if (held_[part.block].last < begin) { // one grown since has rows the column may not: reached in the panel, or not pruned
            prune(part.block, begin + j);
          }
        }
        for (const std::size_t block : blocks_) {
          prune(block, begin + j);
        }
      }

      //! \brief Moves the elements of U between places \p from and \p to from column \p j of the panel to U.
      void store_upper(std::size_t from,
                       std::size_t to,
                       std::size_t j)
      {
        csr_arrays<T>& u  {out_.upper};
        std::size_t    at {u.values.size()};
        u.columns.resize(at + (to - from));
        u.values.resize(at + (to - from));
        for (std::size_t p {from}; p < to; ++p) {
          const T value {std::exchange(x_[(pivots_[p] * panel_width) + j], T {})};
          u.columns[at] = static_cast<std::int64_t>(p);
          u.values[at]  = value;
          at           += value != T {} ? 1U : 0U;
        }
        u.columns.resize(at);
        u.values.resize(at);
      }

      //! \brief Nothing reached yet.
      void start_search()
      {
        ++search_step_;
        blocks_.clear();
        below_.clear();
      }

      //! \brief All that the rows visited reach: rows not placed yet in `below_`, blocks in `blocks_`.
      void search()
      {
        for (std::size_t next {0}; next < blocks_.size(); ++next) {
          const std::size_t   block {blocks_[next]};
          const column_block& held  {held_[block]};
          for (std::size_t p {held.begin}; p < held.end; ++p) {
            enter(search_[p]);
          }
          if (held.end == 0) {
            for (const std::size_t row : rows_below(block)) {
              visit(row);
            }
          }
        }
      }

      //! \brief Reaches \p row.
      void visit(std::size_t row)
      {
        const std::int64_t place {out_.row_places[row]};
        if (place != unplaced) {
          enter(static_cast<std::size_t>(place));
        }
        else if (mark_[row] != search_step_) {
          mark_[row] = search_step_;
          below_.push_back(row);
        }
      }

      //! \brief Reaches the row of pivot \p place, and its block with it.
      void enter(std::size_t place)
      {
        const std::size_t block {first_[place]};
        if (entered_[block] != search_step_) {
          entered_[block] = search_step_;
          low_[block]     = place;
          blocks_.push_back(block);
        }
        low_[block] = std::min(low_[block], place);
      }

      //! \brief Prunes \p block, that updated column \p k, if it has its pivot's row: what it reaches past the rows placed, k does.
      void prune(std::size_t block,
                 std::size_t k)
      {
        column_block& held {held_[block]};
        if (held.end != 0 || block == first_[k]) {
          return;
        }
        const auto rows {rows_below(block)};
        if (std::find(rows.begin(), rows.end(), pivots_[k]) == rows.end()) {
          return;
        }
        places_.clear();
        for (const std::size_t row : rows) {
          if (out_.row_places[row] != unplaced) {
            places_.push_back(static_cast<std::size_t>(out_.row_places[row]));
          }
        }
        // Of the places in one block, the least stands for the others.
        std::sort(places_.begin(), places_.end());
        const auto past {std::unique(places_.begin(), places_.end(), [this](std::size_t p, std::size_t q) { return first_[p] == first_[q]; })};
        held.begin = search_.size();
        search_.insert(search_.end(), places_.begin(), past);
        held.end = search_.size();
      }

      //! \brief Solves the columns of \p parts, of one block, against its triangle, and takes their product from the rows below it.
      void subtract(std::span<const block_part> parts)
      {
        const std::size_t   block {parts.front().block};
        const column_block& held  {held_[block]};
        std::size_t         low   {held.last};
        for (const block_part& part : parts) {
          low = std::min(low, part.low);
        }
        const std::size_t width  {held.last - low + 1};
        const std::size_t above  {low - block};
        const T* const    l      {out_.lower.values.data() + held.values + (above * held.height) + above}; // its element at row and column `low`
        const auto        pivots {std::span<const std::size_t>(pivots_).subspan(low, width)};
        solved_.resize(checked_mul(parts.size(), width));
        for (std::size_t p {0}; p < width; ++p) {
          for (std::size_t c {0}; c < parts.size(); ++c) {
            solved_[(c * width) + p] = x_[(pivots[p] * panel_width) + parts[c].column];
          }
        }
        for (std::size_t c {0}; c < parts.size() && width > 1; ++c) {
          T* const solved {solved_.data() + (c * width)};
          for (std::size_t from {0}; from < width; from += group) {
            const std::size_t to {std::min(from + group, width)};
            for (std::size_t p {from}; p < to; ++p) {
              for (std::size_t q {p + 1}; q < to; ++q) {
                solved[q] -= sparse_product(l[(p * held.height) + q], solved[p]);
              }
            }
            subtract_products(solved + to, solved + from, l + (from * held.height) + to, held.height, to - from, width - to);
          }
          for (std::size_t p {0}; p < width; ++p) {
            x_[(pivots[p] * panel_width) + parts[c].column] = solved[p];
          }
        }
        const auto        rows  {rows_below(block)};
        const std::size_t count {rows.size()};
        if (parts.size() == 1) {
          std::fill_n(sums_.data(), count, T {});
          subtract_products(sums_.data(), solved_.data(), l + width, held.height, width, count);
          for (std::size_t r {0}; r < count; ++r) {
            x_[(rows[r] * panel_width) + parts.front().column] += sums_[r];
          }
          return;
        }
        gemm(parts.size(), count, width, solved_.data(), width, l + width, held.height, sums_.data(), count, c_start::zero);
        for (std::size_t r {0}; r < count; ++r) {
          T* const row {x_.data() + (rows[r] * panel_width)};
          for (std::size_t c {0}; c < parts.size(); ++c) {
            row[parts[c].column] -= sums_[(c * count) + r];
          }
        }
      }

      //! \brief Chooses the pivot of step \p k, column \p j of the panel, and stores that of L.
      void store(std::size_t column,
                 std::size_t k,
                 std::size_t j)
      {
        T* const    x        {x_.data() + j};
        std::size_t pivot    {a_.rows};
        double      greatest {0.0};
        for (const std::size_t row : below_) {
          const auto size {static_cast<double>(pivot_magnitude(x[row * panel_width]))};
          if (size > greatest || std::isnan(size)) { // a NaN is kept, for the solutions to show
            greatest = size;
            pivot    = row;
          }
        }
        if (pivot == a_.rows) {
          throw singular_matrix_error("sparse: the matrix is exactly singular");
        }
        if (mark_[column] == search_step_ && x[column * panel_width] != T {} && static_cast<double>(pivot_magnitude(x[column * panel_width])) >= threshold_ * greatest) {
          pivot = column;
        }
        const T diagonal {x[pivot * panel_width]};
        out_.upper.columns.push_back(static_cast<std::int64_t>(k));
        out_.upper.values.push_back(diagonal);
        out_.upper.offsets.push_back(static_cast<std::int64_t>(out_.upper.values.size()));
        out_.row_places[pivot] = static_cast<std::int64_t>(k);
        pivots_[k]             = pivot;
        buffer<T>& values {out_.lower.values};
        if (continues(k, j)) {
          first_[k]             = first_[k - 1];
          widen(held_[first_[k]], k - first_[k]);
          held_[first_[k]].last = k;
          bring_first(first_[k], k);
        }
        else {
          first_[k] = k;
          held_[k]  = {.last = k, .height = below_.size(), .rows = rows_.size(), .values = values.size()};
          rows_.push_back(pivot);
          std::copy_if(below_.begin(), below_.end(), std::back_inserter(rows_), [pivot](std::size_t row) { return row != pivot; });
        }
        const std::size_t begin {values.size()};
        const std::size_t own   {k - first_[k]};
        const auto        rows  {rows_below(first_[k])};
        values.resize(begin + held_[first_[k]].height);
        values[begin + own]              = T(1);
        x[pivot * panel_width]           = T {};
        T* const to {values.data() + begin + own + 1};
        for (std::size_t r {0}; r < rows.size(); ++r) {
          to[r] = quotient_of(std::exchange(x[rows[r] * panel_width], T {}), diagonal);
        }
      }

      //! \brief Whether column \p k has the rows of the one before it below its pivot, and joins its block: that block, reached,
      //!        gives every one of its rows, so as many are the same.
      [[nodiscard]] bool continues(std::size_t k,
                                   std::size_t j) const
      {
        if (k == 0) {
          return false;
        }
        const std::size_t block   {first_[k - 1]};
        const bool        reached {entered_[block] == search_step_ || (j == 0 && !panel_parts_[0].empty() && panel_parts_[0].back().block == block)};
        if (!reached || k - block == block_width) {
          return false;
        }
        const column_block& held  {held_[block]};
        const std::size_t   more  {below_.size() - rows_below(block).size()};
        const std::size_t   zeros {held.zeros + (more * (k - block))};
        return more == 0 || static_cast<double>(zeros) <= 0.2 * static_cast<double>((held.height + more) * (k - block + 1));
      }

      //! \brief Gives \p held, the last block, of \p width columns, the rows the column being stored has and it has not.
      void widen(column_block& held,
                 std::size_t   width)
      {
        const std::size_t height {held.height};
        const std::size_t more   {below_.size() - (height - width)};
        if (more == 0) {
          return;
        }
        for (std::size_t r {held.rows + width}; r < held.rows + height; ++r) {
          mark_[rows_[r]] = 0;
        }
        std::copy_if(below_.begin(), below_.end(), std::back_inserter(rows_), [this](std::size_t row) { return mark_[row] == search_step_; });
        held.height += more;
        held.zeros  += more * width;
        out_.lower.values.resize(held.values + checked_mul(width, held.height));
        T* const values {out_.lower.values.data() + held.values};
        for (std::size_t c {width}; c-- > 0;) {
          if (c != 0) {
            std::copy_backward(values + (c * height), values + ((c + 1) * height), values + (c * held.height) + height);
          }
          std::fill_n(values + (c * held.height) + height, more, T {});
        }
      }

      //! \brief Puts the row of pivot \p k after those of the pivots of \p block before it.
      void bring_first(std::size_t block,
                       std::size_t k)
      {
        const column_block& held  {held_[block]};
        const auto          rows  {std::span<std::size_t>(rows_).subspan(held.rows, held.height)};
        const auto          place {rows.begin() + static_cast<std::ptrdiff_t>(k - block)};
        const auto          found {std::find(place, rows.end(), pivots_[k])};
        std::iter_swap(place, found);
        T* const          own     {out_.lower.values.data() + held.values + (k - block)};
        const auto        at      {static_cast<std::size_t>(found - place)};
        for (std::size_t p {0}; p < k - block; ++p) {
          std::swap(own[p * held.height], own[(p * held.height) + at]);
        }
      }

      //! \brief L by compressed columns, its blocks closed up in place, each column in the order of its rows' places, without zeros.
      void gather_lower()
      {
        csr_arrays<T>& l {out_.lower};
        l.offsets.assign(1, 0);
        l.columns.resize(l.values.size());
        std::vector<std::pair<std::int64_t, std::size_t>> order; // the place of each row below a block, and where it was
        std::size_t                                       to {0};
        for (std::size_t block {0}; block < a_.rows; block = held_[block].last + 1) {
          const column_block& held {held_[block]};
          order.clear();
          for (const std::size_t row : rows_below(block)) {
            order.emplace_back(out_.row_places[row], order.size());
          }
          std::sort(order.begin(), order.end());
          const auto keep {[&](std::size_t place, const T& value) {
                             l.columns[to] = static_cast<std::int64_t>(place);
                             l.values[to]  = value;
                             to           += value != T {} ? 1U : 0U;
                           }};
          for (std::size_t p {block}; p <= held.last; ++p) {
            const std::size_t above {held.last - p + 1};
            const T* const    from  {l.values.data() + held.values + ((p - block) * held.height) + (p - block)};
            for (std::size_t r {0}; r < order.size(); ++r) {
              sums_[r] = from[above + order[r].second];
            }
            for (std::size_t r {0}; r < above; ++r) {
              keep(p + r, from[r]);
            }
            for (std::size_t r {0}; r < order.size(); ++r) {
              keep(static_cast<std::size_t>(order[r].first), sums_[r]);
            }
            l.offsets.push_back(static_cast<std::int64_t>(to));
          }
        }
        l.columns.resize(to);
        l.values.resize(to);
      }

      csr_view<T>               a_;
      double                    threshold_;
      sparse_factors<T>         out_;                                 // the values of L in blocks until the last column's
      buffer<T>                 x_;                                   // the panel being solved, in full, by rows
      buffer<T>                 sums_;                                // a block's update of the rows below it, by columns
      std::vector<std::size_t>  mark_;                                // the search, from 1, that last reached each row not placed
      std::vector<std::size_t>  first_;                               // the first column of the block each column is in
      std::vector<column_block> held_;                                // each block, by its first column
      std::vector<std::size_t>  rows_;                                // the rows of the blocks
      std::vector<std::size_t>  low_;                                 // the first column reached of each block
      std::vector<std::size_t>  entered_;                             // the search, from 1, that last reached each block
      std::vector<std::size_t>  search_;                              // the places the pruned blocks reach
      std::vector<std::size_t>  places_;                              // those of the block being pruned
      std::vector<std::size_t>  pivots_;                              // the row of each pivot
      std::vector<std::size_t>  blocks_;
      std::vector<std::size_t>  below_;
      buffer<T>                 solved_;                              // the elements of U in the block being subtracted, by columns
      std::size_t               search_step_ {0};
      std::vector<block_part>   parts_;                               // what the panel takes from the blocks before it

      std::array<std::vector<block_part>, panel_width>  panel_parts_; // the same, of each column
      std::array<std::vector<std::size_t>, panel_width> panel_below_; // the rows each column reaches, not placed before the panel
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

    //! \brief A line of a triangular system: its elements off the diagonal, and the one on it.
    template <typename T>
    struct triangular_line
    {
      std::size_t begin; //!< Its first element.
      std::size_t end;   //!< One past its last.
      T           pivot; //!< The diagonal's.
    };

    //! \brief Line \p i of \p a as \p system reads it. \throws singular_matrix_error If its diagonal element is zero or not stored.
    template <typename T>
    [[nodiscard]] triangular_line<T> line_of(const csr_view<T>&       a,
                                             const triangular_system& system,
                                             std::size_t              i)
    {
      const std::int64_t* const first {a.columns + a.start(i)};
      const std::int64_t* const last  {a.columns + a.start(i + 1)};
      const bool                any   {first != last};
      const std::int64_t* const end   {any && system.lower ? last - 1 : first}; // where a triangular matrix has it, sought no further
      const std::int64_t* const own   {any && *end == static_cast<std::int64_t>(i) ? end : std::lower_bound(first, last, static_cast<std::int64_t>(i))};
      const bool                held  {own != last && *own == static_cast<std::int64_t>(i)};
      const auto                place {static_cast<std::size_t>(own - a.columns)};
      const T                   pivot {system.unit ? T(1) : held ? conjugate_if(a.values[place], system.conjugate) : T {}};
      if (pivot == T {}) {
        throw singular_matrix_error("sparse: the triangular matrix has a zero on its diagonal");
      }
      return {system.lower ? a.start(i) : place + (held ? 1U : 0U), system.lower ? place : a.start(i + 1), pivot};
    }

    //! \brief \ref solve_triangular for one column, each unknown in a register while its line is read.
    template <typename T>
    void solve_triangular_column(const csr_view<T>&       a,
                                 const triangular_system& system,
                                 T*                       x)
    {
      const bool forward {system.lower != system.across};
      for (std::size_t step {0}; step < a.rows; ++step) {
        const std::size_t        i     {forward ? step : a.rows - 1 - step};
        const triangular_line<T> line  {line_of(a, system, i)};
        T                        value {x[i]};
        if (!system.across) {
          for (std::size_t k {line.begin}; k < line.end; ++k) {
            value -= sparse_product(conjugate_if(a.values[k], system.conjugate), x[a.column(k)]);
          }
        }
        if (!system.unit) {
          value = quotient_of(value, line.pivot);
        }
        x[i] = value;
        if (system.across) {
          for (std::size_t k {line.begin}; k < line.end; ++k) {
            x[a.column(k)] -= sparse_product(conjugate_if(a.values[k], system.conjugate), value);
          }
        }
      }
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
      if (width == 1) {
        solve_triangular_column(a, system, x);
        return;
      }
      const bool forward {system.lower != system.across};
      for (std::size_t step {0}; step < a.rows; ++step) {
        const std::size_t        i    {forward ? step : a.rows - 1 - step};
        const triangular_line<T> line {line_of(a, system, i)};
        T* const                 row  {x + (i * width)};
        if (!system.across) {
          for (std::size_t k {line.begin}; k < line.end; ++k) {
            const T        value {conjugate_if(a.values[k], system.conjugate)};
            const T* const from  {x + (a.column(k) * width)};
            for (std::size_t j {0}; j < width; ++j) {
              row[j] -= sparse_product(value, from[j]);
            }
          }
        }
        for (std::size_t j {0}; j < width && !system.unit; ++j) {
          row[j] = quotient_of(row[j], line.pivot);
        }
        if (system.across) {
          for (std::size_t k {line.begin}; k < line.end; ++k) {
            const T  value {conjugate_if(a.values[k], system.conjugate)};
            T* const to    {x + (a.column(k) * width)};
            for (std::size_t j {0}; j < width; ++j) {
              to[j] -= sparse_product(value, row[j]);
            }
          }
        }
      }
    }

    //! \brief Which of `A x = b`, `Aᵀ x = b` and `Aᴴ x = b` solve_factored() solves.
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
