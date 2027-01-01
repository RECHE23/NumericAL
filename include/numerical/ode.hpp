/*!
 * \file ode.hpp
 * \brief Initial value problems `dy/dt = f(t, y)`: \ref numerical::lsoda, ODEPACK's `lsoda` one step at a time, as
 *        `scipy.integrate.LSODA` takes them. It starts with the implicit Adams methods (orders 1 to 12, functional
 *        iteration), goes to the backward differentiation formulas (orders 1 to 5, Newton's chord iteration) where
 *        the problem turns stiff, and back. Each sum is in SciPy's order.
 */
#ifndef NUMERICAL_ODE_HPP
#define NUMERICAL_ODE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "banded.hpp"
#include "blas.hpp"
#include "memory.hpp"

namespace numerical {

  //! \brief What a step of lsoda came to. After any other than `success` the solver is not to be stepped again.
  enum class lsoda_status
  {
    success,              //!< The step was taken.
    excess_work,          //!< The last 500 steps were too short to move the time, or the end is as near as the times' spacing allows.
    excess_accuracy,      //!< The tolerances ask for more than the precision holds.
    error_test_failures,  //!< The local error stayed too large, ten times or down to the least step.
    convergence_failures, //!< The corrector did not converge, ten times or down to the least step.
    zero_error_weight     //!< A component came to 0 where its absolute tolerance is 0.
  };

  //! \brief The bandwidths of a Jacobian: `∂f_i/∂y_j` is 0 but for `i − lower ≤ j ≤ i + upper`.
  struct jacobian_band
  {
    std::size_t lower {0}; //!< The subdiagonals.
    std::size_t upper {0}; //!< The superdiagonals.
  };

  //! \brief The tolerances and limits of \ref lsoda.
  struct lsoda_options
  {
    std::vector<double>          relative_tolerance {1e-3};                                    //!< One for all the components, or one for each.
    std::vector<double>          absolute_tolerance {1e-6};                                    //!< The same.
    double                       first_step         {0.0};                                     //!< The size of the first step; 0, the solver's own.
    double                       least_step         {0.0};                                     //!< The least size of a step.
    double                       largest_step       {std::numeric_limits<double>::infinity()}; //!< The largest.
    std::optional<jacobian_band> band               {std::nullopt};                            //!< The Jacobian's band; none, a full matrix.
  };

  //! \brief The polynomial of a \ref lsoda step: component `i` at `t` is `Σ_j columns[i + j n] ((t − end) / step)^j`.
  struct lsoda_interpolant
  {
    double         step;    //!< The length the columns are scaled to.
    std::size_t    order;   //!< The degree.
    buffer<double> columns; //!< `n × (order + 1)`, column-major.
  };

  namespace detail {

    inline constexpr std::size_t lsoda_adams_order {12};
    inline constexpr std::size_t lsoda_bdf_order   {5};

    //! \brief The coefficients of one family of methods, for each order less one (ODEPACK's `cfode`).
    struct lsoda_family
    {
      std::array<std::array<double, 13>, 12> corrector {}; //!< `elco`: the polynomial of the correction.
      std::array<std::array<double, 3>, 12>  test      {}; //!< `tesco`: the error constants an order down, at it, up.

      //! \brief The error constant of the method of order \p q (`cm1`, `cm2`).
      [[nodiscard]] constexpr double error_constant(std::size_t q) const
      {
        return test[q - 1][1] * corrector[q - 1][q];
      }
    };

    //! \brief The implicit Adams methods: the integral of `(x + 1) … (x + q − 1) / (q − 1)!`.
    [[nodiscard]] constexpr lsoda_family lsoda_adams()
    {
      lsoda_family           family;
      std::array<double, 12> pc         {1.0};
      double                 factorial  {1.0}; // the inverse of (q − 1)!
      family.corrector[0][0] = 1.0;
      family.corrector[0][1] = 1.0;
      family.test[0][1]      = 2.0;
      family.test[1][0]      = 1.0;
      for (std::size_t nq {1}; nq < lsoda_adams_order; ++nq) {
        const auto   order {static_cast<double>(nq)};
        const double last  {factorial};
        factorial = factorial / (order + 1.0);
        for (std::size_t i {nq}; i > 0; --i) {
          pc[i] = pc[i - 1] + (order * pc[i]);
        }
        pc[0] = order * pc[0];
        double integral {pc[0]};
        double moment   {pc[0] * 0.5};
        double sign     {1.0};
        for (std::size_t i {1}; i <= nq; ++i) {
          const auto k {static_cast<double>(i)};
          sign      = -sign;
          integral += sign * pc[i] / (k + 1.0);
          moment   += sign * pc[i] / (k + 2.0);
        }
        std::array<double, 13>& corrector {family.corrector[nq]};
        corrector[0] = integral * last;
        corrector[1] = 1.0;
        for (std::size_t i {1}; i <= nq; ++i) {
          corrector[i + 1] = last * pc[i] / static_cast<double>(i + 1);
        }
        const double test {1.0 / (factorial * moment)};
        family.test[nq][1]     = test;
        family.test[nq - 1][2] = test;
        if (nq + 1 < lsoda_adams_order) {
          family.test[nq + 1][0] = test * factorial / (order + 2.0);
        }
      }
      return family;
    }

    //! \brief The backward differentiation formulas: `(x + 1) … (x + q) / (q! (1 + 1/2 + … + 1/q))`.
    [[nodiscard]] constexpr lsoda_family lsoda_bdf()
    {
      lsoda_family          family;
      std::array<double, 6> pc        {1.0};
      double                factorial {1.0};
      for (std::size_t nq {1}; nq <= lsoda_bdf_order; ++nq) {
        const auto order {static_cast<double>(nq)};
        for (std::size_t i {nq}; i > 0; --i) {
          pc[i] = pc[i - 1] + (order * pc[i]);
        }
        pc[0] = order * pc[0];
        std::array<double, 13>& corrector {family.corrector[nq - 1]};
        for (std::size_t i {0}; i <= nq; ++i) {
          corrector[i] = pc[i] / pc[1];
        }
        family.test[nq - 1] = {factorial, (order + 1.0) / corrector[0], (order + 2.0) / corrector[0]};
        factorial           = factorial / order;
      }
      return family;
    }

    inline constexpr lsoda_family           lsoda_nonstiff  {lsoda_adams()};
    inline constexpr lsoda_family           lsoda_stiff     {lsoda_bdf()};
    //! \brief The reach of each Adams method's region of stability, times the Lipschitz constant (`sm1`).
    inline constexpr std::array<double, 12> lsoda_stability {0.5, 0.575, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.075, 0.050, 0.025};

    //! \brief The factor a step may take, from the error \p d of a method and \p steps, its order and one.
    [[nodiscard]] inline double lsoda_growth(double d,
                                             double steps,
                                             double safety)
    {
      return 1.0 / ((safety * std::pow(d, 1.0 / steps)) + (safety * 1e-6));
    }
  } // namespace detail

  /*!
   * \brief The solver of `dy/dt = f(t, y)` from \p t0 to an end, by steps of the size, order and method it chooses,
   *        each within `relative_tolerance |y| + absolute_tolerance` (the largest component counts).
   *
   * `f(t, y, dydt)` takes a `double`, a `std::span<const double>` and a `std::span<double>` it fills. The Jacobian is
   * by differences of `f`, or `jacobian(t, y, entries)`, which fills a `std::span<double>` of zeros: `∂f_i/∂y_j` at
   * `i + j n`, or, of a band, at `(upper + i − j) + j (lower + upper + 1)`. An exception of either leaves the solver
   * where it is not to be stepped again.
   *
   * A value of `f` that is not finite is a corrector that does not converge: the step is tried again shorter. (ODEPACK's
   * norm passes over a NaN, and takes the step.)
   */
  class lsoda
  {
  public:

    /*!
     * \brief A solver at \p t0, where the state is \p y0, that goes to \p end, later or earlier.
     * \throws dimension_error If a tolerance is neither one value nor one for each component.
     * \throws argument_error If \p end is \p t0 or one of them NaN, a tolerance or a step is negative or NaN,
     *         `first_step` is past \p end, or the band is wider than the matrix.
     */
    lsoda(double                     t0,
          std::span<const double>    y0,
          double                     end,
          lsoda_options              options = {})
      : n_       {y0.size()},
        options_ {std::move(options)},
        t_       {t0},
        end_     {end},
        history_ (y0.size() * (detail::lsoda_adams_order + 1), 0.0),
        weight_  (y0.size()),
        y_       (y0.begin(), y0.end()),
        slope_   (y0.size()),
        change_  (y0.size())
    {
      const auto negative = [](double x) { return !(x >= 0.0); };   // or NaN
      for (const std::vector<double>* const tolerance : {&options_.relative_tolerance, &options_.absolute_tolerance}) {
        if (tolerance->size() != 1 && tolerance->size() != n_) {
          throw dimension_error("lsoda: a tolerance for all the components, or one for each");
        }
        if (std::ranges::any_of(*tolerance, negative)) {
          throw argument_error("lsoda: the tolerances must not be negative");
        }
      }
      if (!(std::abs(end - t0) > 0.0)) {
        throw argument_error("lsoda: the end must differ from the start");
      }
      if (negative(options_.first_step) || negative(options_.least_step) || !(options_.largest_step > 0.0)) {
        throw argument_error("lsoda: the steps' sizes must be positive");
      }
      if (options_.first_step > std::abs(end - t0)) {
        throw argument_error("lsoda: the first step goes past the end");
      }
      if (options_.band.has_value() && std::max(options_.band->lower, options_.band->upper) >= std::max<std::size_t>(n_, 1)) {
        throw argument_error("lsoda: the band is wider than the matrix");
      }
      std::ranges::copy(y0, history_.begin());
    }

    //! \brief The time the last step reached.
    [[nodiscard]] double time() const noexcept
    {
      return t_;
    }

    //! \brief The state there.
    [[nodiscard]] std::span<const double> state() const noexcept
    {
      return {history_.data(), n_};
    }

    //! \brief The size of the last step, signed; 0 before the first.
    [[nodiscard]] double step_size() const noexcept
    {
      return last_h_;
    }

    //! \brief The order of the last step's method; 0 before the first.
    [[nodiscard]] std::size_t order() const noexcept
    {
      return last_order_;
    }

    //! \brief Whether the next step takes a backward differentiation formula.
    [[nodiscard]] bool is_stiff() const noexcept
    {
      return stiff_;
    }

    //! \brief The calls of `f`, those of the Jacobian's differences among them.
    [[nodiscard]] std::size_t evaluations() const noexcept
    {
      return evaluations_;
    }

    //! \brief The Jacobians taken, each factorised once.
    [[nodiscard]] std::size_t jacobians() const noexcept
    {
      return jacobians_;
    }

    //! \brief A step, the Jacobian by differences.
    template <typename F>
    lsoda_status step(const F& f)
    {
      return take_step(f, [this, &f] { difference_jacobian(f); });
    }

    //! \brief A step, the Jacobian by \p jacobian.
    template <typename F, typename J>
    lsoda_status step(const F& f,
                      const J& jacobian)
    {
      return take_step(f, [this, &jacobian] {
                         jacobian_.assign(options_.band.has_value() ? (options_.band->lower + options_.band->upper + 1) * n_ : n_ * n_, 0.0);
                         jacobian(t_, std::span<const double> {y_}, std::span<double> {jacobian_});
                         each_column([this](double* column, std::size_t j, std::size_t first, std::size_t last) {
                                       const std::size_t    above  {options_.band.has_value() ? options_.band->upper : j};
                                       const std::size_t    height {jacobian_.size() / n_};
                                       const double* const  given  {jacobian_.data() + (j * height)};
                                       for (std::size_t i {first}; i <= last; ++i) {
                                         column[i] = given[above + i - j] * -(h_ * l0_);
                                       }
                                     });
                       });
    }

    //! \brief The polynomial over the last step, which must have been taken.
    [[nodiscard]] lsoda_interpolant interpolant() const
    {
      lsoda_interpolant p {.step = h_, .order = last_order_, .columns = buffer<double>(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>((last_order_ + 1) * n_))};
      if (order_ < last_order_) {   // the last column was left at the scale of the step taken
        const double scale {std::pow(h_ / last_h_, static_cast<double>(last_order_))};
        std::for_each(p.columns.end() - static_cast<std::ptrdiff_t>(n_), p.columns.end(), [scale](double& x) { x *= scale; });
      }
      return p;
    }

  private:

    static constexpr double      epsilon_     {std::numeric_limits<double>::epsilon()};
    static constexpr std::size_t nil_limit_   {500};
    static constexpr int         failures_    {10};
    static constexpr int         corrections_ {3};
    static constexpr int         patience_    {20};   // the steps before a change of method, and a Jacobian's life

    //! \brief Column \p j of the history: `h^j y^(j) / j!` at the present time.
    [[nodiscard]] double* column(std::size_t j) noexcept
    {
      return history_.data() + (j * n_);
    }

    //! \brief The largest `|v_i| w_i`; NaN if one is.
    [[nodiscard]] double norm(const double* v) const noexcept
    {
      double largest {0.0};
      for (std::size_t i {0}; i < n_; ++i) {
        const double size {std::abs(v[i]) * weight_[i]};
        if (!(size <= largest)) {
          if (std::isnan(size)) {
            return size;
          }
          largest = size;
        }
      }
      return largest;
    }

    [[nodiscard]] const detail::lsoda_family& family() const noexcept
    {
      return stiff_ ? detail::lsoda_stiff : detail::lsoda_nonstiff;
    }

    [[nodiscard]] std::size_t largest_order() const noexcept
    {
      return stiff_ ? detail::lsoda_bdf_order : detail::lsoda_adams_order;
    }

    //! \brief The error constant of the present order: 0 for an order down, 1 at it, 2 up.
    [[nodiscard]] double test(std::size_t which) const noexcept
    {
      return family().test[order_ - 1][which];
    }

    //! \brief The weights of the errors from the present state. \return Whether none is infinite.
    [[nodiscard]] bool weigh() noexcept
    {
      const std::vector<double>& relative {options_.relative_tolerance};
      const std::vector<double>& absolute {options_.absolute_tolerance};
      for (std::size_t i {0}; i < n_; ++i) {
        const double tolerance {(relative[relative.size() == 1 ? 0 : i] * std::abs(history_[i])) + absolute[absolute.size() == 1 ? 0 : i]};
        if (tolerance <= 0.0) {
          return false;
        }
        weight_[i] = 1.0 / tolerance;
      }
      return true;
    }

    //! \brief The coefficients of the present order (`stoda`'s label 150).
    void take_coefficients() noexcept
    {
      rc_ = rc_ * family().corrector[order_ - 1][0] / l0_;
      l0_ = family().corrector[order_ - 1][0];
    }

    //! \brief \ref rescale, to no less than the least step.
    void resize(double ratio) noexcept
    {
      rescale(std::max(ratio, options_.least_step / std::abs(h_)));
    }

    //! \brief The step \p ratio times as long, within the limits, the history with it (labels 170 to 180).
    void rescale(double ratio) noexcept
    {
      ratio = std::min(ratio, largest_ratio_);
      ratio = ratio / std::max(1.0, std::abs(h_) * (1.0 / options_.largest_step) * ratio);
      if (!stiff_) {
        restricted_ = false;
        const double reach {stiffness()};
        if (ratio * reach * 1.00001 >= detail::lsoda_stability[order_ - 1]) {
          ratio       = detail::lsoda_stability[order_ - 1] / reach;
          restricted_ = true;
        }
      }
      double power {1.0};
      for (std::size_t j {1}; j <= order_; ++j) {
        power *= ratio;
        std::for_each(column(j), column(j) + n_, [power](double& x) { x *= power; });
      }
      h_   *= ratio;
      rc_  *= ratio;
      wait_ = static_cast<int>(order_) + 1;
    }

    //! \brief The step times the last estimate of the Lipschitz constant.
    [[nodiscard]] double stiffness() const noexcept
    {
      return std::max(std::abs(h_) * lipschitz_, 0.000001);
    }

    //! \brief The history at the end of the step, by Pascal's triangle, and the time there.
    void predict() noexcept
    {
      if (std::abs(rc_ - 1.0) > 0.3 || steps_ >= jacobian_step_ + static_cast<std::size_t>(patience_)) {
        renew_ = true;
      }
      t_ += h_;
      for (std::size_t first {order_}; first > 0; --first) {
        for (double* x {column(first - 1)}; x != column(order_); ++x) {
          *x += x[n_];
        }
      }
    }

    //! \brief The history before \ref predict, and the time \p t.
    void retract(double t) noexcept
    {
      t_ = t;
      for (std::size_t first {order_}; first > 0; --first) {
        for (double* x {column(first - 1)}; x != column(order_); ++x) {
          *x -= x[n_];
        }
      }
    }

    //! \brief The first derivative and the first step. \return The status that refuses the problem, or `success`.
    template <typename F>
    lsoda_status start(const F& f)
    {
      f(t_, std::span<const double> {y_}, std::span<double> {column(1), n_});
      ++evaluations_;
      if (!weigh()) {
        return lsoda_status::zero_error_weight;
      }
      const double span      {std::abs(end_ - t_)};
      const double direction {end_ < t_ ? -1.0 : 1.0};
      const double size      {norm(column(1))};
      if (!std::isfinite(size)) {
        return lsoda_status::convergence_failures;
      }
      double h {options_.first_step};
      if (h == 0.0) {
        const double farthest  {std::max(std::abs(t_), std::abs(end_))};
        const double reach     {std::isinf(farthest) ? std::max(std::abs(t_), 1.0) : farthest};
        double       tolerance {*std::ranges::max_element(options_.relative_tolerance)};
        if (tolerance <= 0.0) {
          const std::vector<double>& absolute {options_.absolute_tolerance};
          for (std::size_t i {0}; i < n_; ++i) {
            if (y_[i] != 0.0) {
              tolerance = std::max(tolerance, absolute[absolute.size() == 1 ? 0 : i] / std::abs(y_[i]));
            }
          }
        }
        tolerance = std::clamp(tolerance, 100.0 * epsilon_, 0.001);
        h         = std::min(1.0 / std::sqrt((1.0 / (tolerance * reach * reach)) + (tolerance * size * size)), span);
      }
      const double excess {h * (1.0 / options_.largest_step)};
      h_ = direction * (excess > 1.0 ? h / excess : h);
      std::for_each(column(1), column(1) + n_, [this](double& x) { x = h_ * x; });
      last_h_ = h_;
      take_coefficients();
      return lsoda_status::success;
    }

    //! \brief `f(column, j, first, last)` for each column of the matrix and its rows, `column[i]` the entry of row `i`.
    template <typename G>
    void each_column(const G& g)
    {
      for (std::size_t j {0}; j < n_; ++j) {
        visit_column(j, g);
      }
    }

    //! \brief \ref each_column for the column \p j.
    template <typename G>
    void visit_column(std::size_t j,
                      const G&    g)
    {
      if (!options_.band.has_value()) {
        g(matrix_.entries.data() + (j * n_), j, std::size_t {0}, n_ - 1);
        return;
      }
      const auto [lower, upper] {*options_.band};
      double* const diagonal    {matrix_.entries.data() + (j * matrix_.ldab) + lower + upper};
      g(diagonal - j, j, j - std::min(j, upper), std::min(j + lower, n_ - 1));
    }

    //! \brief `−h l₀ ∂f/∂y` at the prediction by forward differences, the columns no row of a band shares at once.
    template <typename F>
    void difference_jacobian(const F& f)
    {
      const std::size_t apart {options_.band.has_value() ? std::min(options_.band->lower + options_.band->upper + 1, n_) : n_};
      const double      noise {1000.0 * std::abs(h_) * epsilon_ * static_cast<double>(n_) * norm(slope_.data())};
      const double      floor {noise == 0.0 ? 1.0 : noise};
      const auto        size = [this, floor](std::size_t j) { return std::max(std::sqrt(epsilon_) * std::abs(column(0)[j]), floor / weight_[j]); };
      for (std::size_t group {0}; group < apart; ++group) {
        for (std::size_t j {group}; j < n_; j += apart) {
          y_[j] += size(j);
        }
        f(t_, std::span<const double> {y_}, std::span<double> {change_});
        ++evaluations_;
        for (std::size_t j {group}; j < n_; j += apart) {
          y_[j] = column(0)[j];
          const double factor {-(h_ * l0_) / size(j)};
          visit_column(j, [this, factor](double* entries, std::size_t, std::size_t first, std::size_t last) {
                         for (std::size_t i {first}; i <= last; ++i) {
                           entries[i] = (change_[i] - slope_[i]) * factor;
                         }
                       });
        }
      }
    }

    //! \brief `I − h l₀ J` factorised, `J` by \p jacobian (`prja`). \return Whether it is regular.
    template <typename J>
    [[nodiscard]] bool factorise(const J& jacobian)
    {
      ++jacobians_;
      matrix_.ldab = options_.band.has_value() ? (2 * options_.band->lower) + options_.band->upper + 1 : n_;
      matrix_.entries.assign(detail::checked_mul(matrix_.ldab, n_), 0.0); // more than the state holds, and than the Jacobian will
      jacobian();
      row_sums_.assign(n_, 0.0);
      each_column([this](const double* entries, std::size_t j, std::size_t first, std::size_t last) {
                    for (std::size_t i {first}; i <= last; ++i) {
                      row_sums_[i] += std::abs(entries[i]) / weight_[j];
                    }
                  });
      jacobian_norm_ = norm(row_sums_.data()) / std::abs(h_ * l0_);
      each_column([](double* entries, std::size_t j, std::size_t, std::size_t) { entries[j] += 1.0; });
      if (!options_.band.has_value()) {
        interchanges_.resize(n_);
        const auto n {static_cast<std::ptrdiff_t>(n_)};
        return blas::getrf(n, n, matrix_.entries.data(), n, interchanges_.data()) == 0;
      }
      try {
        detail::band_lu(matrix_, n_, options_.band->lower, options_.band->upper, band_interchanges_);
      }
      catch (const singular_matrix_error&) {
        return false;
      }
      return true;
    }

    //! \brief \ref y_ solved against the factors (`solsy`).
    void solve()
    {
      if (options_.band.has_value()) {
        detail::band_lu_solve(matrix_, n_, options_.band->lower, options_.band->upper, band_interchanges_, y_, 1);
        return;
      }
      const auto n {static_cast<std::ptrdiff_t>(n_)};
      static_cast<void>(blas::getrs('N', n, 1, matrix_.entries.data(), n, interchanges_.data(), y_.data(), n));
    }

    //! \brief The corrector (labels 220 to 410): \ref change_ the correction of the prediction, scaled, and \ref local_error_
    //!        its error. \return Whether it converged.
    template <typename F, typename J>
    [[nodiscard]] bool correct(const F& f,
                               const J& jacobian)
    {
      predicted_norm_ = norm(column(0));
      bool fresh {false};   // whether the factors are of this prediction
      for (;;) {
        std::copy_n(column(0), n_, y_.begin());
        f(t_, std::span<const double> {y_}, std::span<double> {slope_});
        ++evaluations_;
        if (stiff_ && renew_) {
          const bool regular {factorise(jacobian)};
          fresh          = true;
          renew_         = false;
          rc_            = 1.0;
          jacobian_step_ = steps_;
          contraction_   = 0.7;
          if (!regular) {
            return false;
          }
        }
        if (iterate(f)) {
          return true;
        }
        if (!stiff_ || fresh) {
          return false;
        }
        renew_ = true;
      }
    }

    //! \brief The corrector's iterations, functional or by the factors.
    template <typename F>
    [[nodiscard]] bool iterate(const F& f)
    {
      double rate {0.0};
      double last {0.0};
      std::ranges::fill(change_, 0.0);
      for (int m {0};; ) {
        const double* const predicted {column(0)};
        const double* const slope     {column(1)};
        double              del       {0.0};
        if (stiff_) {
          for (std::size_t i {0}; i < n_; ++i) {
            y_[i] = (h_ * slope_[i]) - (slope[i] + change_[i]);
          }
          solve();
          del = norm(y_.data());
          for (std::size_t i {0}; i < n_; ++i) {
            change_[i] += y_[i];
            y_[i]       = predicted[i] + (l0_ * change_[i]);
          }
        }
        else {
          for (std::size_t i {0}; i < n_; ++i) {
            slope_[i] = (h_ * slope_[i]) - slope[i];
            y_[i]     = slope_[i] - change_[i];
          }
          del = norm(y_.data());
          for (std::size_t i {0}; i < n_; ++i) {
            y_[i]      = predicted[i] + (l0_ * slope_[i]);
            change_[i] = slope_[i];
          }
        }
        if (!std::isfinite(del)) {
          return false;
        }
        bool converged {del <= 100.0 * predicted_norm_ * epsilon_};
        if (!converged && (m != 0 || stiff_)) {
          if (m != 0) {
            const double ratio {del <= 1024.0 * last ? del / last : 1024.0};
            rate         = std::max(rate, ratio);
            contraction_ = std::max(0.2 * contraction_, ratio);
          }
          const double slack {0.5 / static_cast<double>(order_ + 2)};
          converged = del * std::min(1.0, 1.5 * contraction_) / (test(1) * slack) <= 1.0;
          if (converged) {
            estimate_ = std::max(estimate_, rate / std::abs(h_ * l0_));
            if (estimate_ != 0.0) {
              lipschitz_ = estimate_;
            }
          }
        }
        if (converged) {
          local_error_ = (m == 0 ? del : norm(change_.data())) / test(1);
          return true;
        }
        ++m;
        if (m == corrections_ || (m >= 2 && del > 2.0 * last)) {
          return false;
        }
        last = del;
        f(t_, std::span<const double> {y_}, std::span<double> {slope_});
        ++evaluations_;
      }
    }

    //! \brief One step (`lsoda`'s block e and `stoda`), \p jacobian filling the matrix with `−h l₀ ∂f/∂y`.
    template <typename F, typename J>
    lsoda_status take_step(const F& f,
                           const J& jacobian)
    {
      if (steps_ == 0) {
        if (const lsoda_status refused {start(f)}; refused != lsoda_status::success) {
          return refused;
        }
      }
      else {
        if (((t_ + (h_ * (1.0 + (4.0 * epsilon_)))) - end_) * h_ > 0.0) {
          h_ = (end_ - t_) * (1.0 - (4.0 * epsilon_));
        }
        if (!weigh()) {
          return lsoda_status::zero_error_weight;
        }
      }
      if (epsilon_ * norm(column(0)) > 0.01) {
        return lsoda_status::excess_accuracy;
      }
      if (nil_steps_ == nil_limit_) {
        return lsoda_status::excess_work;
      }
      if (switched_) {
        switched_ = false;
        renew_    = true;
        wait_     = static_cast<int>(order_) + 1;
        take_coefficients();
      }
      if (h_ != held_h_ && steps_ != 0) {   // cut short of the end
        const double ratio {h_ / held_h_};
        h_ = held_h_;
        rescale(ratio);
      }
      const double       from   {t_};
      const lsoda_status status {advance(f, jacobian)};
      held_h_    = h_;
      nil_steps_ = t_ == from ? nil_steps_ + 1 : 0;
      if (status == lsoda_status::success && std::abs(t_ - end_) <= 100.0 * epsilon_ * (std::abs(t_) + std::abs(h_))) {
        // The step itself, not the times' difference: a step under their spacing is rounded to the end it did not reach.
        if (std::abs((end_ - from) - last_h_) > 0.01 * std::abs(last_h_)) {
          return lsoda_status::excess_work;
        }
        t_ = end_;
      }
      return status;
    }

    //! \brief The attempts at a step, shorter and of a lower order each, until one passes the test of the local error.
    template <typename F, typename J>
    lsoda_status advance(const F& f,
                         const J& jacobian)
    {
      const double from        {t_};
      int          rejected    {0};
      int          unconverged {0};
      const auto   shortest = [this] { return std::abs(h_) <= options_.least_step * 1.00001; };
      for (;;) {
        predict();
        if (!correct(f, jacobian)) {
          retract(from);
          largest_ratio_ = 2.0;
          ++unconverged;
          if (shortest() || unconverged == failures_) {
            return lsoda_status::convergence_failures;
          }
          renew_ = true;
          resize(0.25);
          continue;
        }
        if (!(local_error_ > 1.0)) {
          accept();
          return lsoda_status::success;
        }
        retract(from);
        largest_ratio_ = 2.0;
        ++rejected;
        if (shortest() || rejected == failures_) {
          return lsoda_status::error_test_failures;
        }
        if (rejected < 3) {
          choose_order(rejected, 0.0);
          continue;
        }
        // the history's derivatives have errors of the wrong order: from the first one again
        h_ *= std::max(options_.least_step / std::abs(h_), 0.1);
        std::copy_n(column(0), n_, y_.begin());
        f(t_, std::span<const double> {y_}, std::span<double> {slope_});
        ++evaluations_;
        std::ranges::transform(slope_, column(1), [this](double x) { return h_ * x; });
        renew_ = true;
        wait_  = 5;
        if (order_ != 1) {
          order_ = 1;
          take_coefficients();
        }
      }
    }

    //! \brief The step taken: the history corrected, then the method, the order and the size of the next one.
    void accept()
    {
      ++steps_;
      last_h_     = h_;
      last_order_ = order_;
      const std::array<double, 13>& corrector {family().corrector[order_ - 1]};
      for (std::size_t j {0}; j <= order_; ++j) {
        double* const target {column(j)};
        for (std::size_t i {0}; i < n_; ++i) {
          target[i] += corrector[j] * change_[i];
        }
      }
      --patience_left_;
      if (patience_left_ < 0) {
        if (const double ratio {stiff_ ? ratio_to_adams() : ratio_to_bdf()}; ratio > 0.0) {
          patience_left_ = patience_;
          stiff_         = !stiff_;
          switched_      = true;
          lipschitz_     = 0.0;
          resize(ratio);
          largest_ratio_ = 10.0;
          return;
        }
      }
      --wait_;
      const std::size_t top {largest_order()};
      if (wait_ != 0) {
        if (wait_ == 1 && order_ != top) {   // the correction, for the error an order up
          std::ranges::copy(change_, column(top));
        }
        return;
      }
      double up {0.0};
      if (order_ != top) {
        for (std::size_t i {0}; i < n_; ++i) {
          slope_[i] = change_[i] - column(top)[i];
        }
        up = detail::lsoda_growth(norm(slope_.data()) / test(2), static_cast<double>(order_ + 2), 1.4);
      }
      if (choose_order(0, up)) {
        largest_ratio_ = 10.0;
      }
      else {
        wait_ = 3;
      }
    }

    //! \brief The step's ratio on going from Adams to the stiff formulas, or 0 to stay (label 470).
    [[nodiscard]] double ratio_to_bdf() const
    {
      if (order_ > detail::lsoda_bdf_order) {
        return 0.0;
      }
      if (local_error_ <= 100.0 * predicted_norm_ * epsilon_ || estimate_ == 0.0) {   // lost in the rounding
        return restricted_ ? 2.0 : 0.0;
      }
      const auto   steps {static_cast<double>(order_ + 1)};
      const double here  {stable(detail::lsoda_growth(local_error_, steps, 1.2), lipschitz_ * std::abs(h_))};
      const double there {detail::lsoda_growth(local_error_ * (detail::lsoda_nonstiff.error_constant(order_) / detail::lsoda_stiff.error_constant(order_)),
                                               steps, 1.2)};
      return there >= 5.0 * here ? there : 0.0;
    }

    //! \brief The step's ratio on going from the stiff formulas to Adams, or 0 to stay (label 480).
    [[nodiscard]] double ratio_to_adams() const
    {
      const auto   steps {static_cast<double>(order_ + 1)};
      const double error {local_error_ * (detail::lsoda_stiff.error_constant(order_) / detail::lsoda_nonstiff.error_constant(order_))};
      const double there {stable(detail::lsoda_growth(error, steps, 1.2), jacobian_norm_ * std::abs(h_))};
      const double here  {detail::lsoda_growth(local_error_, steps, 1.2)};
      if (!(there * 5.0 >= 5.0 * here)) {
        return 0.0;
      }
      return std::pow(std::max(0.001, there), 1.0 / steps) * error > 1000.0 * epsilon_ * predicted_norm_ ? there : 0.0;
    }

    //! \brief The \p ratio of an Adams step within the region of stability, \p reach the step times the Lipschitz constant.
    [[nodiscard]] double stable(double ratio,
                                double reach) const noexcept
    {
      return std::min(ratio, reach * ratio > 0.00001 ? detail::lsoda_stability[order_ - 1] / reach : 2.0 * ratio);
    }

    //! \brief The order, one less or one more by the longest step each allows, and that step (label 540), after
    //!        \p rejected attempts, \p up the ratio an order up. \return Whether the step changes: not by less than a
    //!        tenth after a success.
    bool choose_order(int    rejected,
                      double up)
    {
      const std::size_t top   {largest_order()};
      const double      reach {stiffness()};
      double            same  {detail::lsoda_growth(local_error_, static_cast<double>(order_ + 1), 1.2)};
      double            down  {0.0};
      if (order_ != 1) {
        down = detail::lsoda_growth(norm(column(order_)) / test(0), static_cast<double>(order_), 1.3);
      }
      if (!stiff_) {
        if (order_ < top) {
          up = std::min(up, detail::lsoda_stability[order_] / reach);
        }
        same = std::min(same, detail::lsoda_stability[order_ - 1] / reach);
        if (order_ > 1) {
          down = std::min(down, detail::lsoda_stability[order_ - 2] / reach);
        }
        estimate_ = 0.0;
      }
      if (same < up && up > down) {
        if (up < 1.1) {
          return false;
        }
        const double factor {family().corrector[order_ - 1][order_] / static_cast<double>(order_ + 1)};
        std::ranges::transform(change_, column(order_ + 1), [factor](double x) { return x * factor; });
        ++order_;
        take_coefficients();
        resize(up);
        return true;
      }
      const bool   lower {same < up || same < down};
      double       ratio {lower ? down : same};
      const double wall  {detail::lsoda_stability[lower ? order_ - 2 : order_ - 1]};
      if (rejected > 0) {
        if (lower) {
          ratio = std::min(ratio, 1.0);
        }
        if (rejected > 1) {
          ratio = std::min(ratio, 0.2);
        }
      }
      else if (ratio < 1.1 && (stiff_ || ratio * reach * 1.00001 < wall)) {
        return false;
      }
      if (lower) {
        --order_;
        take_coefficients();
      }
      resize(ratio);
      return true;
    }

    std::size_t                  n_;
    lsoda_options                options_;
    double                       t_;
    double                       end_;
    double                       h_              {0.0}; // the next step's
    double                       held_h_         {0.0}; // the one the history is scaled to
    double                       last_h_         {0.0};
    std::size_t                  order_          {1};
    std::size_t                  last_order_     {0};
    bool                         stiff_          {false};
    bool                         switched_       {false};   // the method, by the last step
    bool                         restricted_     {false};   // the step, by the region of stability
    bool                         renew_          {false};   // the factors, before the next correction
    int                          wait_           {2};       // the steps before a change of order
    int                          patience_left_  {patience_};
    double                       l0_             {1.0};
    double                       rc_             {0.0};     // h l₀ over its value in the factors
    double                       contraction_    {0.7};     // the corrector's rate
    double                       estimate_       {0.0};     // the Lipschitz constant's, since the last choice of an order
    double                       lipschitz_      {0.0};     // the last one that is not 0
    double                       jacobian_norm_  {0.0};
    double                       largest_ratio_  {10000.0}; // of a step to the one before
    double                       predicted_norm_ {0.0};
    double                       local_error_    {0.0};
    std::size_t                  steps_          {0};
    std::size_t                  nil_steps_      {0};
    std::size_t                  jacobian_step_  {0};
    std::size_t                  evaluations_    {0};
    std::size_t                  jacobians_      {0};
    buffer<double>               history_;   // n × 13: h^j y^(j) / j!
    std::vector<double>          weight_;
    buffer<double>               y_;
    std::vector<double>          slope_;
    std::vector<double>          change_;
    std::vector<double>          jacobian_;
    std::vector<double>          row_sums_;
    detail::band_storage<double> matrix_ {};
    std::vector<int>             interchanges_;
    std::vector<std::size_t>     band_interchanges_;
  };
} // namespace numerical

#endif // NUMERICAL_ODE_HPP
