// numerical::lsoda against exact solutions and SciPy 1.18's counts (scipy.integrate.LSODA): stiff problems and not, the
// changes of method both ways, a full or a band Jacobian given or by differences, the interpolants, the limits on a
// step, and each way a step fails.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::jacobian_band;
  using numerical::lsoda;
  using numerical::lsoda_options;
  using numerical::lsoda_status;
  //! \brief Every right-hand side and every Jacobian of these tests: one type, so that a step is one instantiation, measured whole.
  using function = std::function<void (double, std::span<const double>, std::span<double>)>;

  constexpr double infinite {std::numeric_limits<double>::infinity()};
  constexpr double quiet    {std::numeric_limits<double>::quiet_NaN()};

  //! \brief The options of one tolerance, relative and absolute.
  lsoda_options within(double relative,
                       double absolute)
  {
    lsoda_options options;
    options.relative_tolerance = {relative};
    options.absolute_tolerance = {absolute};
    return options;
  }

  //! \brief The steps of \p solver to \p end, or to one that fails, each interpolant held to the ends of its step.
  //!        \return Their number, with what the last one came to.
  struct outcome
  {
    std::size_t  steps    {0};
    lsoda_status status   {lsoda_status::success};
    std::size_t  switches {0};
    double       gap      {0.0}; // the largest between an interpolant and the state its step starts from
  };

  outcome run(lsoda&          solver,
              double          end,
              const function& f,
              const function& jacobian = nullptr)
  {
    outcome result;
    while (solver.time() != end && result.steps < 100000) {
      const std::vector<double> before {solver.state().begin(), solver.state().end()};
      const double              start  {solver.time()};
      const bool                stiff  {solver.is_stiff()};
      result.status = jacobian ? solver.step(f, jacobian) : solver.step(f);
      if (result.status != lsoda_status::success) {
        return result;
      }
      ++result.steps;
      result.switches += solver.is_stiff() != stiff ? 1U : 0U;
      const numerical::lsoda_interpolant p {solver.interpolant()};
      const std::size_t                  n {before.size()};
      const double                       x {(start - solver.time()) / p.step};
      for (std::size_t i {0}; i < n; ++i) {
        double value {0.0};
        for (std::size_t j {p.order + 1}; j > 0; --j) {
          value = (value * x) + p.columns[i + ((j - 1) * n)];
        }
        result.gap = std::max({result.gap, std::abs(value - before[i]) / (1.0 + std::abs(before[i])), std::abs(p.columns[i] - solver.state()[i])});
      }
    }
    return result;
  }

  void oscillator(double                  /*t*/,
                  std::span<const double> y,
                  std::span<double>       dy)
  {
    dy[0] = y[1];
    dy[1] = -y[0];
  }

  //! \brief Van der Pol's oscillator, stiff but for its fronts where \p mu is large.
  function van_der_pol(double mu)
  {
    return [mu](double, std::span<const double> y, std::span<double> dy) {
             dy[0] = y[1];
             dy[1] = (mu * (1.0 - (y[0] * y[0])) * y[1]) - y[0];
           };
  }

  function van_der_pol_jacobian(double mu)
  {
    return [mu](double, std::span<const double> y, std::span<double> entries) {
             entries[1] = (-2.0 * mu * y[0] * y[1]) - 1.0;
             entries[2] = 1.0;
             entries[3] = mu * (1.0 - (y[0] * y[0]));
           };
  }

  //! \brief The heat equation's right-hand side, `k (y[i − 1] − 2 y[i] + y[i + 1])`.
  function heat(double k)
  {
    return [k](double, std::span<const double> y, std::span<double> dy) {
             for (std::size_t i {0}; i < y.size(); ++i) {
               dy[i] = k * ((i > 0 ? y[i - 1] : 0.0) - (2.0 * y[i]) + (i + 1 < y.size() ? y[i + 1] : 0.0));
             }
           };
  }

  bool near(double x,
            double expected,
            double tolerance)
  {
    return std::abs(x - expected) <= tolerance;
  }

  //! \brief Whether \p count is SciPy's, to what another platform's rounding may move it.
  bool about(std::size_t count,
             std::size_t expected)
  {
    const auto apart {static_cast<double>(count) - static_cast<double>(expected)};
    return std::abs(apart) <= 3.0 + (0.15 * static_cast<double>(expected));
  }
} // namespace

TEST(lsoda_adams_forwards_and_backwards)
{
  for (const double end : {20.0, -20.0}) {
    lsoda solver         {0.0, std::vector<double> {1.0, 0.0}, end, within(1e-9, 1e-11)};
    EXPECT(solver.order() == 0 && solver.step_size() == 0.0 && solver.evaluations() == 0);
    const outcome result {run(solver, end, oscillator)};
    EXPECT(result.status == lsoda_status::success && result.gap < 1e-12 && result.switches == 0);
    EXPECT(near(solver.state()[0], std::cos(end), 2e-6) && near(solver.state()[1], -std::sin(end), 2e-6));
    EXPECT(about(result.steps, 301) && about(solver.evaluations(), 617));
    EXPECT(solver.jacobians() == 0 && solver.order() > 5 && solver.step_size() * end > 0.0);
  }
}

TEST(lsoda_changes_its_method_with_the_stiffness)
{
  for (const bool given : {false, true}) {
    lsoda         solver {0.0, std::vector<double> {2.0, 0.0}, 3000.0};
    const outcome result {run(solver, 3000.0, van_der_pol(1000.0), given ? van_der_pol_jacobian(1000.0) : function {})};
    EXPECT(result.status == lsoda_status::success && result.gap < 1e-7 && result.switches == 7);
    EXPECT(near(solver.state()[0], -1.49741, 1e-4) && near(solver.state()[1], 0.00120541, 1e-6));
    EXPECT(about(result.steps, 727) && about(solver.evaluations(), given ? 1543 : 1803) && about(solver.jacobians(), 130));
  }
  lsoda         solver {0.0, std::vector<double> {2.0, 0.0}, 200.0, within(1e-6, 1e-8)};
  const outcome result {run(solver, 200.0, van_der_pol(30.0))};
  EXPECT(result.status == lsoda_status::success && result.gap < 1e-7 && about(result.steps, 2404));
  EXPECT(near(solver.state()[0], -1.20316, 1e-3));
}

TEST(lsoda_steps_as_scipy_does)
{
  // problems whose counts no platform's rounding moves: steps, evaluations, Jacobians, changes of method
  const auto counts = [](const function& f, std::vector<double> y0, double end, double first) {
                        lsoda_options options;
                        options.first_step = first;
                        lsoda         solver {0.0, y0, end, options};
                        const outcome result {run(solver, end, f)};
                        return std::vector<std::size_t> {result.steps, solver.evaluations(), solver.jacobians(), result.switches};
                      };
  const auto to_cosine = [](double t, std::span<const double> y, std::span<double> dy) { dy[0] = -1e4 * (y[0] - std::cos(t)); };
  const auto to_one    = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = 1.0 - y[0]; };
  EXPECT(counts(van_der_pol(30.0), {2.0, 0.0}, 200.0, 0.0) == (std::vector<std::size_t> {913, 2288, 129, 15}));
  EXPECT(counts(to_cosine, {0.0}, 20.0, 0.0) == (std::vector<std::size_t> {170, 318, 38, 1}));
  EXPECT(counts(to_one, {1.0 + 1e-9}, 100.0, 0.5) == (std::vector<std::size_t> {27, 48, 3, 1}));
}

TEST(lsoda_renews_its_jacobian)
{
  lsoda_options options;
  options.largest_step = 0.1; // the factors serve twenty steps at most
  lsoda         solver {0.0, std::vector<double> {0.0}, 100.0, options};
  const outcome result {run(solver, 100.0, [](double t, std::span<const double> y, std::span<double> dy) { dy[0] = -1e4 * (y[0] - std::cos(t)); })};
  EXPECT(result.steps >= 1000 && solver.is_stiff() && solver.jacobians() >= result.steps / 20);
}

TEST(lsoda_takes_a_tolerance_for_each_component)
{
  const function robertson = [](double, std::span<const double> y, std::span<double> dy) {
                               const double slow {(-0.04 * y[0]) + (1e4 * y[1] * y[2])};
                               dy[2] = 3e7 * y[1] * y[1];
                               dy[0] = slow;
                               dy[1] = -slow - dy[2];
                             };
  lsoda_options options;
  options.relative_tolerance = {1e-6, 1e-6, 1e-6};
  options.absolute_tolerance = {1e-8, 1e-12, 1e-8};
  lsoda         solver {0.0, std::vector<double> {1.0, 0.0, 0.0}, 1e5, options};
  const outcome result {run(solver, 1e5, robertson)};
  EXPECT(result.status == lsoda_status::success && solver.is_stiff());
  EXPECT(about(result.steps, 561) && about(solver.evaluations(), 1115) && about(solver.jacobians(), 85));
  EXPECT(near(solver.state()[0], 0.0178659, 1e-6) && near(solver.state()[1], 7.27475e-8, 1e-12) && near(solver.state()[2], 0.982134, 1e-6));
}

TEST(lsoda_jacobian_by_bands)
{
  constexpr std::size_t n {40};
  std::vector<double>   y0(n);
  for (std::size_t i {0}; i < n; ++i) {
    y0[i] = static_cast<double>(i + 1) / 40.0;
  }
  const double k {1000.0};
  const auto   entries = [k](std::size_t lower, std::size_t upper, bool band) {
                           return function {[k, lower, upper, band](double, std::span<const double> y, std::span<double> out) {
                                              const std::size_t size {y.size()};
                                              for (std::size_t j {0}; j < size; ++j) {
                                                const std::size_t diagonal {band ? upper + (j * (lower + upper + 1)) : j + (j * size)};
                                                out[diagonal] = -2.0 * k;
                                                if (j > 0) {
                                                  out[diagonal - 1] = k;
                                                }
                                                if (j + 1 < size) {
                                                  out[diagonal + 1] = k;
                                                }
                                              }
                                            }};
                         };
  lsoda full {0.0, y0, 0.5};
  EXPECT(run(full, 0.5, heat(k)).status == lsoda_status::success && about(full.evaluations(), 546) && about(full.jacobians(), 10));
  EXPECT(near(full.state()[0], 0.00265681, 1e-7) && near(full.state()[2], 0.00790818, 1e-7));
  lsoda given {0.0, y0, 0.5};
  EXPECT(run(given, 0.5, heat(k), entries(0, 0, false)).status == lsoda_status::success && about(given.evaluations(), 165) && about(given.jacobians(), 8));
  EXPECT(near(given.state()[1], full.state()[1], 1e-4));
  for (const jacobian_band band : {jacobian_band {.lower = 1, .upper = 1}, jacobian_band {.lower = 2, .upper = 1}, jacobian_band {.lower = 1, .upper = 3}, jacobian_band {.lower = n - 1, .upper = n - 1}}) {
    lsoda_options options;
    options.band = band;
    lsoda differences {0.0, y0, 0.5, options};
    EXPECT(run(differences, 0.5, heat(k)).status == lsoda_status::success);
    EXPECT(about(differences.evaluations(), 146 + (10 * std::min(n, band.lower + band.upper + 1))));
    EXPECT(near(differences.state()[2], full.state()[2], 1e-8));
    lsoda banded {0.0, y0, 0.5, options};
    EXPECT(run(banded, 0.5, heat(k), entries(band.lower, band.upper, true)).status == lsoda_status::success);
    EXPECT(near(banded.state()[2], given.state()[2], 1e-8));
  }
}

TEST(lsoda_steps_within_their_limits)
{
  lsoda_options options {within(1e-6, 1e-8)};
  options.largest_step = 0.01;
  options.first_step   = 0.5;
  lsoda  solver  {1.0, std::vector<double> {1.0, 0.0}, 2.0, options};
  double largest {0.0};
  while (solver.time() != 2.0) {
    if (solver.step(function {oscillator}) != lsoda_status::success) {
      break;
    }
    largest = std::max(largest, solver.step_size());
  }
  EXPECT(near(largest, 0.01, 1e-12) && near(solver.state()[0], std::cos(1.0), 1e-5));
  // a slope each step is exact for: the steps are the largest ones, the last one's end the end itself
  const function rises = [](double, std::span<const double>, std::span<double> dy) { dy[0] = 1.0; };
  for (const double given : {0.25, 0.75}) {
    options.largest_step = 0.25;
    options.first_step   = given;
    lsoda exact {0.0, std::vector<double> {0.0}, 1.0, options};
    EXPECT(run(exact, 1.0, rises).steps == 4 && exact.time() == 1.0 && exact.evaluations() < 12);
  }
  // the first step as given
  options              = within(1e-3, 1e-3);
  options.first_step   = 0.001;
  lsoda first {0.0, std::vector<double> {1.0, 0.0}, 5.0, options};
  EXPECT(first.step(function {oscillator}) == lsoda_status::success && first.time() == 0.001 && first.order() == 1);
  // an error that would have it shorter than the least step
  options.first_step         = 1.0;
  options.least_step         = 0.5;
  options.relative_tolerance = {1e-9};
  options.absolute_tolerance = {1e-9};
  lsoda least {0.0, std::vector<double> {1.0, 0.0}, 5.0, options};
  EXPECT(run(least, 5.0, oscillator).status != lsoda_status::success && least.time() == 0.0 && least.state()[0] == 1.0);
  EXPECT(least.evaluations() <= 8);
}

TEST(lsoda_fails_at_its_least_step)
{
  lsoda_options options;
  options.least_step = 1e-3;
  const function undefined = [](double t, std::span<const double>, std::span<double> dy) { dy[0] = t > 0.5 ? quiet : 1.0; };
  lsoda          first {0.0, std::vector<double> {0.0}, 1.0, options};
  EXPECT(run(first, 1.0, undefined).status == lsoda_status::convergence_failures && near(first.time(), 0.5, 1e-2));
  const function leaps = [](double t, std::span<const double>, std::span<double> dy) { dy[0] = t > 0.5 ? 1e6 : 1.0; };
  lsoda          second {0.0, std::vector<double> {0.0}, 1.0, options};
  EXPECT(run(second, 1.0, leaps).status == lsoda_status::error_test_failures && near(second.time(), 0.5, 1e-2));
}

TEST(lsoda_first_step_without_relative_tolerance_or_without_end)
{
  lsoda_options absolute;
  absolute.relative_tolerance = {0.0};
  absolute.absolute_tolerance = {1e-7, 1e-6};
  lsoda solver {0.0, std::vector<double> {1.0, 0.0}, 3.0, absolute};
  EXPECT(run(solver, 3.0, oscillator).status == lsoda_status::success && near(solver.state()[0], std::cos(3.0), 1e-4));
  absolute.absolute_tolerance = {1e-7};
  lsoda one {0.0, std::vector<double> {1.0, 0.0}, 3.0, absolute};
  EXPECT(run(one, 3.0, oscillator).status == lsoda_status::success && near(one.state()[0], std::cos(3.0), 1e-4));

  const function still = [](double, std::span<const double>, std::span<double> dy) { std::ranges::fill(dy, 0.0); };
  for (const double end : {infinite, -infinite}) { // a constant has no scale of its own
    lsoda endless {2.0, std::vector<double> {1.0}, end};
    EXPECT(endless.step(still) == lsoda_status::success);
    EXPECT(std::isfinite(endless.time()) && (endless.time() - 2.0) * end > 0.0 && endless.state()[0] == 1.0);
  }
}

TEST(lsoda_failures)
{
  // a start, or a value found on the way, from which the tolerances allow no error
  lsoda          zero {0.0, std::vector<double> {0.0}, 1.0, within(1e-3, 0.0)};
  const function falls = [](double, std::span<const double>, std::span<double> dy) { std::ranges::fill(dy, -1.0); };
  EXPECT(zero.step(falls) == lsoda_status::zero_error_weight);
  lsoda_options options {within(1e-3, 0.0)};
  options.first_step   = 1.0;
  options.largest_step = 1.0;
  lsoda through {0.0, std::vector<double> {1.0}, 3.0, options};
  EXPECT(through.step(falls) == lsoda_status::success && through.state()[0] == 0.0);
  EXPECT(through.step(falls) == lsoda_status::zero_error_weight);
  // more digits than there are
  lsoda exact {0.0, std::vector<double> {1.0, 0.0}, 1.0, within(0.0, 1e-20)};
  EXPECT(exact.step(function {oscillator}) == lsoda_status::excess_accuracy);
  // a time the steps are too short to move
  options              = within(1e-3, 1e-3);
  options.largest_step = 1.0;
  lsoda         stopped {1e17, std::vector<double> {1.0, 0.0}, 2e17, options};
  const outcome nil     {run(stopped, 2e17, oscillator)};
  EXPECT(nil.status == lsoda_status::excess_work && nil.steps == 500 && stopped.time() == 1e17);
  // an end some spacings of the times away, which the first step does not reach
  const function fades = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
  lsoda          brief {1e14, std::vector<double> {1.0}, 1e14 + 2.0};
  EXPECT(run(brief, 1e14 + 2.0, fades).status == lsoda_status::excess_work && brief.time() < 1e14 + 2.0);
  // the same at every span of a few spacings: the answer, or none
  for (const double end : {1e16, -1e16}) {
    for (int spacings {1}; spacings <= 100; ++spacings) {
      const double   until {end + (2.0 * spacings)};
      const function decay = [&](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0] / (until - end); };
      lsoda          short_of {end, std::vector<double> {1.0}, until};
      const bool     answered {run(short_of, until, decay).status == lsoda_status::success};
      EXPECT(!answered || near(short_of.state()[0], std::exp(-1.0), 1e-2));
    }
  }
  // a slope no step is short enough for
  const function wall = [](double t, std::span<const double>, std::span<double> dy) { std::ranges::fill(dy, t > 0.0 ? 1e40 : 0.0); };
  lsoda          steep {0.0, std::vector<double> {1.0}, 1.0};
  EXPECT(steep.step(wall) == lsoda_status::error_test_failures && steep.time() == 0.0 && steep.state()[0] == 1.0);
  // values that are not finite, at the start and past it
  lsoda          blind {0.0, std::vector<double> {1.0}, 1.0};
  const function gone = [](double t, std::span<const double>, std::span<double> dy) { dy[0] = t > 0.0 ? quiet : 1.0; };
  EXPECT(blind.step(gone) == lsoda_status::convergence_failures && blind.evaluations() == 11); // one for each attempt
  for (const double value : {quiet, infinite}) {
    const function from_start = [value](double, std::span<const double>, std::span<double> dy) { std::ranges::fill(dy, value); };
    lsoda          first {0.0, std::vector<double> {1.0}, 1.0};
    EXPECT(first.step(from_start) == lsoda_status::convergence_failures && first.time() == 0.0);
    const function after = [value](double t, std::span<const double> y, std::span<double> dy) { dy[0] = t > 0.5 ? value : -y[0]; };
    lsoda          later {0.0, std::vector<double> {1.0}, 1.0};
    EXPECT(run(later, 1.0, after).status != lsoda_status::success && near(later.time(), 0.5, 1e-9) && near(later.state()[0], std::exp(-0.5), 1e-2));
    const function after_stiff = [value](double t, std::span<const double> y, std::span<double> dy) { dy[0] = t > 0.5 ? value : -1e6 * (y[0] - 1.0); };
    lsoda          stiff {0.0, std::vector<double> {2.0}, 1.0};
    EXPECT(run(stiff, 1.0, after_stiff).status != lsoda_status::success && stiff.is_stiff() && near(stiff.time(), 0.5, 1e-9));
  }
}

TEST(lsoda_coefficients)
{
  // the implicit Adams methods' first coefficients (1, 1/2, 5/12, 3/8, 251/720) and the formulas' (1, 2/3, 6/11, …)
  const numerical::detail::lsoda_family adams {numerical::detail::lsoda_adams()};
  const std::vector<double>             first {1.0, 1.0 / 2.0, 5.0 / 12.0, 3.0 / 8.0, 251.0 / 720.0};
  for (std::size_t q {0}; q < first.size(); ++q) {
    EXPECT(near(adams.corrector[q][0], first[q], 1e-15) && adams.corrector[q][1] == 1.0);
  }
  EXPECT(adams.test[0][1] == 2.0 && near(adams.test[1][1], 12.0, 1e-13) && near(adams.test[2][1], 24.0, 1e-13));
  const numerical::detail::lsoda_family bdf    {numerical::detail::lsoda_bdf()};
  double                                series {0.0};
  for (std::size_t q {1}; q <= 5; ++q) {
    series += 1.0 / static_cast<double>(q);
    EXPECT(near(bdf.corrector[q - 1][0], 1.0 / series, 1e-15) && near(bdf.test[q - 1][1], static_cast<double>(q + 1) * series, 1e-13));
  }
}

TEST(lsoda_reaches_order_twelve)
{
  const function cosine = [](double t, std::span<const double>, std::span<double> dy) { dy[0] = std::cos(t); };
  lsoda          solver  {0.0, std::vector<double> {0.0}, 60.0, within(1e-12, 1e-12)};
  std::size_t    highest {0};
  while (solver.time() != 60.0 && solver.step(cosine) == lsoda_status::success) {
    highest = std::max(highest, solver.order());
  }
  EXPECT(solver.time() == 60.0 && highest == 12 && near(solver.state()[0], std::sin(60.0), 1e-9));
}

TEST(lsoda_starts_again_from_a_corner)
{
  // the slope leaps at t = 1/2: steps rejected at an order past 1, down to one that takes the corner
  for (const double leap : {10.0, 1e8}) {
    const function corner = [leap](double t, std::span<const double>, std::span<double> dy) { dy[0] = t > 0.5 ? leap : std::cos(t); };
    lsoda          solver {0.0, std::vector<double> {0.0}, 1.0, within(1e-7, 1e-9)};
    EXPECT(run(solver, 1.0, corner).status == lsoda_status::success);
    EXPECT(near(solver.state()[0], std::sin(0.5) + (0.5 * leap), 1e-6 * leap));
  }
  // corners all along the way, some of them close behind a step
  for (int k {1}; k <= 100; ++k) {
    const double   at     {0.4 + (0.001 * k)};
    const function corner = [at](double t, std::span<const double>, std::span<double> dy) { dy[0] = t > at ? 100.0 : std::cos(t); };
    lsoda          solver {0.0, std::vector<double> {0.0}, 1.0, within(1e-7, 1e-9)};
    EXPECT(run(solver, 1.0, corner).status == lsoda_status::success);
    EXPECT(near(solver.state()[0], std::sin(at) + (100.0 * (1.0 - at)), 1e-4));
  }
}

TEST(lsoda_from_a_first_step_too_long)
{
  // the functional iteration grows by a million a turn
  const function decay = [](double t, std::span<const double> y, std::span<double> dy) { dy[0] = -1e6 * (y[0] - std::cos(t)); };
  lsoda_options  options;
  options.first_step = 0.01;
  lsoda solver {0.0, std::vector<double> {0.0}, 2.0, options};
  EXPECT(run(solver, 2.0, decay).status == lsoda_status::success && solver.is_stiff() && near(solver.state()[0], std::cos(2.0), 1e-3));
}

TEST(lsoda_at_rest)
{
  // a stiff equilibrium: to it, from nearer and nearer, and once it holds nothing any more
  const function relaxes = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -1e6 * (y[0] - 1.0); };
  for (int digits {0}; digits < 17; ++digits) {
    lsoda solver {0.0, std::vector<double> {1.0 + std::pow(10.0, -digits)}, 100.0};
    EXPECT(run(solver, 100.0, relaxes).status == lsoda_status::success && near(solver.state()[0], 1.0, 1e-3));
  }
  const function slowly = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = 1.0 - y[0]; };
  for (int digits {7}; digits < 14; ++digits) { // the error lost in the rounding, the step held by the region of stability
    lsoda_options options;
    options.first_step = 0.5;
    lsoda solver {0.0, std::vector<double> {1.0 + std::pow(10.0, -digits)}, 100.0, options};
    EXPECT(run(solver, 100.0, slowly).status == lsoda_status::success && near(solver.state()[0], 1.0, 1e-6));
  }
  const function released = [](double t, std::span<const double> y, std::span<double> dy) { dy[0] = t < 0.5 ? -1e6 * (y[0] - 1.0) : 0.0; };
  lsoda          solver {0.0, std::vector<double> {2.0}, 100.0};
  EXPECT(run(solver, 100.0, released).status == lsoda_status::success && near(solver.state()[0], 1.0, 1e-3));
  // a slope that hardly depends on the state
  const function given = [](double t, std::span<const double> y, std::span<double> dy) { dy[0] = std::cos(10.0 * t) + (1e-7 * y[0]); };
  lsoda          free {0.0, std::vector<double> {0.0}, 10.0};
  EXPECT(run(free, 10.0, given).status == lsoda_status::success && !free.is_stiff() && near(free.state()[0], std::sin(100.0) / 10.0, 1e-2));
}

TEST(lsoda_shortens_a_step_whose_values_are_not_finite)
{
  // y' = −√y, whose steps past 0 give NaN: the solution (1 − t/2)² to near its zero
  const function root = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -std::sqrt(y[0]); };
  lsoda          solver {0.0, std::vector<double> {1.0}, 1.99, within(1e-4, 1e-10)};
  EXPECT(run(solver, 1.99, root).status == lsoda_status::success && near(solver.state()[0], 2.5e-5, 1e-5));
}

TEST(lsoda_singular_iteration_matrix)
{
  // each Jacobian such that 1 is lost beside its entries: two equal rows
  const function decay = [](double, std::span<const double> y, std::span<double> dy) {
                           std::ranges::transform(y, dy.begin(), [](double x) { return -1e6 * (x - 1.0); });
                         };
  const function equal = [](double, std::span<const double>, std::span<double> out) { std::ranges::fill(out, 1e300); };
  for (const bool band : {false, true}) {
    lsoda_options options;
    if (band) {
      options.band = jacobian_band {.lower = 1, .upper = 1};
    }
    lsoda         solver {0.0, std::vector<double> {2.0, 3.0}, 1.0, options};
    const outcome result {run(solver, 1.0, decay, equal)};
    EXPECT(result.status == lsoda_status::convergence_failures && solver.is_stiff() && solver.jacobians() == 10);
  }
}

TEST(lsoda_singular_iteration_matrix_by_differences)
{
  // at rest until t = 1/2, then slopes past every step, the same for both components
  const function released = [](double t, std::span<const double> y, std::span<double> dy) {
                              const double both {t > 0.5 ? 1e290 * ((y[0] - 1.0) + (y[1] - 1.0)) : 0.0};
                              dy[0] = t > 0.5 ? both : -1e6 * (y[0] - 1.0);
                              dy[1] = t > 0.5 ? both : -1e6 * (y[1] - 1.0);
                            };
  for (const bool band : {false, true}) {
    lsoda_options options;
    if (band) {
      options.band = jacobian_band {.lower = 1, .upper = 1};
    }
    lsoda         solver {0.0, std::vector<double> {2.0, 3.0}, 1000.0, options};
    const outcome result {run(solver, 1000.0, released)};
    EXPECT(result.status != lsoda_status::success && near(solver.time(), 0.5, 0.5));
  }
}

TEST(lsoda_an_exception_of_the_function_goes_through)
{
  const function refuses = [](double t, std::span<const double> y, std::span<double> dy) {
                             if (t > 0.1) {
                               throw std::domain_error("past");
                             }
                             dy[0] = -y[0];
                           };
  lsoda solver {0.0, std::vector<double> {1.0}, 1.0};
  EXPECT_THROWS(run(solver, 1.0, refuses), std::domain_error);
}

TEST(lsoda_without_a_component)
{
  const function nothing = [](double, std::span<const double>, std::span<double>) {};
  lsoda          solver {0.0, std::vector<double> {}, 1.0};
  EXPECT(solver.step(nothing) == lsoda_status::success && solver.state().empty() && solver.time() > 0.0);
}

TEST(lsoda_refusals)
{
  const std::vector<double> y0 {1.0, 0.0};
  const auto                with = [&y0](auto change, double end = 1.0) {
                                     lsoda_options options;
                                     change(options);
                                     return lsoda {0.0, y0, end, options};
                                   };
  EXPECT_THROWS(with([](lsoda_options& o) { o.relative_tolerance = {1e-3, 1e-3, 1e-3}; }), numerical::dimension_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.absolute_tolerance = {}; }), numerical::dimension_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.absolute_tolerance = {-1.0}; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.relative_tolerance = {1e-3, quiet}; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.first_step = -0.1; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.first_step = 1.5; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.least_step = quiet; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.largest_step = 0.0; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.band = jacobian_band {.lower = 0, .upper = 2}; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options& o) { o.band = jacobian_band {.lower = 2, .upper = 0}; }), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options&) {}, 0.0), numerical::argument_error);
  EXPECT_THROWS(with([](lsoda_options&) {}, quiet), numerical::argument_error);
}
