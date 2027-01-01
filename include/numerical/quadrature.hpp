/*!
 * \file quadrature.hpp
 * \brief Adaptive quadrature of a function of one variable, as QUADPACK's `qagse` (a finite interval: Gauss–Kronrod's
 *        21 points, bisection of the interval of largest error, Wynn's ε-algorithm), `qagie` (a half-line or the
 *        line, mapped onto (0, 1]: 15 points), `qagpe` (a finite interval with break points), and its weighted rules:
 *        `qawoe` and `qawfe` (cos ωx or sin ωx over a finite interval or a half-line: Clenshaw–Curtis with modified
 *        moments), `qawse` ((x − a)^α (b − x)^β and their logarithms) and `qawce` (Cauchy's principal value), in
 *        `scipy.integrate.quad`'s steps and so to its bits: each sum in its order, each `s + w · f` one fused
 *        multiply-add where SciPy's build contracts it (its arm64 builds), and its status codes.
 */
#ifndef NUMERICAL_QUADRATURE_HPP
#define NUMERICAL_QUADRATURE_HPP

#include <algorithm>
#include <array>
#include <utility>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

#include "tensor_ops.hpp"

namespace numerical {

  //! \brief What an adaptive quadrature found: QUADPACK's outputs, its `infodict` in `scipy.integrate.quad`.
  struct quadrature_result
  {
    double              value       {0.0}; //!< The integral's estimate.
    double              error       {0.0}; //!< The estimate of its absolute error.
    int                 evaluations {0};   //!< The integrand's evaluations (`neval`).
    int                 status      {0};   //!< QUADPACK's `ier`: 0 converged, 1 to 7 its diagnostics.
    int                 intervals   {0};   //!< The subintervals the last step held (`last`).
    std::vector<double> starts;            //!< Each subinterval's left end (`alist`), `limit` of them unless `whole_lists` is false.
    std::vector<double> ends;              //!< Each subinterval's right end (`blist`).
    std::vector<double> values;            //!< Each subinterval's integral (`rlist`).
    std::vector<double> errors;            //!< Each subinterval's error estimate (`elist`).
    std::vector<int>    order;             //!< The subintervals by decreasing error, the first ones (`iord`).
    std::vector<double> points;            //!< The break points, sorted, the ends among them (`pts`).
    std::vector<int>    levels;            //!< Each subinterval's bisections from its break points (`level`).
    std::vector<int>    initial_estimates; //!< Whether each first interval's error was its own (`ndin`).
  };

  //! \brief The tolerances and limits of an adaptive quadrature.
  struct quadrature_options
  {
    double absolute_tolerance {1.49e-8}; //!< `epsabs`.
    double relative_tolerance {1.49e-8}; //!< `epsrel`.
    int    limit              {50};      //!< The most subintervals.
    bool   fused              {false};   //!< Each `s + w · f` of the rules one fused multiply-add.
    bool   whole_lists        {true};    //!< The result's lists `limit` long, zero past the subintervals made; else no longer than those need.
  };

  namespace detail {

    inline constexpr double quadrature_underflow {std::numeric_limits<double>::min()};
    inline constexpr double quadrature_overflow  {std::numeric_limits<double>::max()};
    inline constexpr double quadrature_epsilon   {std::numeric_limits<double>::epsilon()};

    //! \brief A Gauss–Kronrod rule's answers over one interval: the integral, its error, `∫|f|` and `∫|f − mean|`.
    struct kronrod_estimate
    {
      double result;
      double abserr;
      double resabs;
      double resasc;
    };

    //! \brief The error of a rule from its two estimates' difference, as QUADPACK scales it.
    [[nodiscard]] inline double kronrod_error(double difference,
                                              double resabs,
                                              double resasc)
    {
      double abserr {std::abs(difference)};
      if ((resasc != 0.0) && (abserr != 0.0)) {
        abserr = resasc * std::fmin(1.0, std::pow(200.0 * abserr / resasc, 1.5));
      }
      if (resabs > quadrature_underflow / (50.0 * quadrature_epsilon)) {
        abserr = std::fmax(quadrature_epsilon * 50.0 * resabs, abserr);
      }
      return abserr;
    }

    //! \brief The 21-point Gauss–Kronrod rule over [a, b] (`dqk21`): the centre, then the Gauss points' pairs, then
    //!        the Kronrod points' pairs, each pair left then right.
    template <typename F>
    [[nodiscard]] kronrod_estimate kronrod21(F&     f,
                                             double a,
                                             double b,
                                             bool   fused)
    {
      static constexpr std::array<double, 5>  wg {0.066671344308688137593568809893332, 0.149451349150580593145776339657697,
                                                  0.219086362515982043995534934228163, 0.269266719309996355091226921569469,
                                                  0.295524224714752870173892994651338};
      static constexpr std::array<double, 11> xgk {
        0.995657163025808080735527280689003, 0.973906528517171720077964012084452, 0.930157491355708226001207180059508,
        0.865063366688984510732096688423493, 0.780817726586416897063717578345042, 0.679409568299024406234327365114874,
        0.562757134668604683339000099272694, 0.433395394129247190799265943165784, 0.294392862701460198131126603103866,
        0.148874338981631210884826001129720, 0.0};
      static constexpr std::array<double, 11> wgk {
        0.011694638867371874278064396062192, 0.032558162307964727478818972459390, 0.054755896574351996031381300244580,
        0.075039674810919952767043140916190, 0.093125454583697605535065465083366, 0.109387158802297641899210590325805,
        0.123491976262065851077958109831074, 0.134709217311473325928054001771707, 0.142775938577060080797094273138717,
        0.147739104901338491374841515972068, 0.149445554002916905664936468389821};
      const double           centr  {0.5 * (a + b)};
      const double           hlgth  {0.5 * (b - a)};
      const double           dhlgth {std::abs(hlgth)};
      std::array<double, 10> fv1    {};
      std::array<double, 10> fv2    {};
      const double           fc     {f(centr)};
      double                 resg   {0.0};
      double                 resk   {wgk[10] * fc};
      double                 resabs {std::abs(resk)};
      for (std::size_t j {0}; j < 5; ++j) {
        const std::size_t jtw   {(2 * j) + 1};
        const double      absc  {hlgth * xgk[jtw]};
        const double      fval1 {f(centr - absc)};
        const double      fval2 {f(centr + absc)};
        fv1[jtw] = fval1;
        fv2[jtw] = fval2;
        const double fsum {fval1 + fval2};
        resg   = numpy_muladd(wg[j], fsum, resg, fused);
        resk   = numpy_muladd(wgk[jtw], fsum, resk, fused);
        resabs = numpy_muladd(wgk[jtw], std::abs(fval1) + std::abs(fval2), resabs, fused);
      }
      for (std::size_t j {0}; j < 5; ++j) {
        const std::size_t jtwm1 {2 * j};
        const double      absc  {hlgth * xgk[jtwm1]};
        const double      fval1 {f(centr - absc)};
        const double      fval2 {f(centr + absc)};
        fv1[jtwm1] = fval1;
        fv2[jtwm1] = fval2;
        const double fsum {fval1 + fval2};
        resk   = numpy_muladd(wgk[jtwm1], fsum, resk, fused);
        resabs = numpy_muladd(wgk[jtwm1], std::abs(fval1) + std::abs(fval2), resabs, fused);
      }
      const double reskh  {resk * 0.5};
      double       resasc {wgk[10] * std::abs(fc - reskh)};
      for (std::size_t j {0}; j < 10; ++j) {
        resasc = numpy_muladd(wgk[j], std::abs(fv1[j] - reskh) + std::abs(fv2[j] - reskh), resasc, fused);
      }
      resabs = resabs * dhlgth;
      resasc = resasc * dhlgth;
      return {resk * hlgth, kronrod_error((resk - resg) * hlgth, resabs, resasc), resabs, resasc};
    }

    //! \brief The 15-point Gauss–Kronrod rule over [a, b] ⊂ (0, 1] of `f` on a half-line or the line, through
    //!        `x = bound + sign · (1 − t) / t` (`dqk15i`; on the line `f(x) + f(−x)`).
    template <typename F>
    [[nodiscard]] kronrod_estimate kronrod15_infinite(F&     f,
                                                      double bound,
                                                      int    inf,
                                                      double a,
                                                      double b,
                                                      bool   fused)
    {
      static constexpr std::array<double, 8> wg  {0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780,
                                                  0.0, 0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327};
      static constexpr std::array<double, 8> xgk {0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                                                  0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                                                  0.586087235467691130294144838258730, 0.405845151377397166906606412076961,
                                                  0.207784955007898467600689403773245, 0.0};
      static constexpr std::array<double, 8> wgk {0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                                                  0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                                                  0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                                                  0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
      const double dinf {inf > 1 ? 1.0 : static_cast<double>(inf)};
      const double centr {0.5 * (a + b)};
      const double hlgth {0.5 * (b - a)};
      // f at the point t maps to, and on the line at its opposite too
      const auto at = [&](double t) {
                        const double x     {bound + (dinf * (1.0 - t) / t)};
                        double       value {f(x)};
                        if (inf == 2) {
                          value = value + f(-x);
                        }
                        return value;
                      };
      const double           fc     {(at(centr) / centr) / centr};
      double                 resg   {fc * wg[7]};
      double                 resk   {fc * wgk[7]};
      double                 resabs {std::abs(resk)};
      std::array<double, 7>  fv1    {};
      std::array<double, 7>  fv2    {};
      for (std::size_t j {0}; j < 7; ++j) {
        const double absc  {hlgth * xgk[j]};
        const double absc1 {centr - absc};
        const double absc2 {centr + absc};
        const double x1    {bound + (dinf * (1.0 - absc1) / absc1)};
        const double x2    {bound + (dinf * (1.0 - absc2) / absc2)};
        double       fval1 {f(x1)};
        double       fval2 {f(x2)};
        if (inf == 2) {
          fval1 = fval1 + f(-x1);
          fval2 = fval2 + f(-x2);
        }
        fval1  = (fval1 / absc1) / absc1;
        fval2  = (fval2 / absc2) / absc2;
        fv1[j] = fval1;
        fv2[j] = fval2;
        const double fsum {fval1 + fval2};
        resg   = numpy_muladd(wg[j], fsum, resg, fused);
        resk   = numpy_muladd(wgk[j], fsum, resk, fused);
        resabs = numpy_muladd(wgk[j], std::abs(fval1) + std::abs(fval2), resabs, fused);
      }
      const double reskh  {resk * 0.5};
      double       resasc {wgk[7] * std::abs(fc - reskh)};
      for (std::size_t j {0}; j < 7; ++j) {
        resasc = numpy_muladd(wgk[j], std::abs(fv1[j] - reskh) + std::abs(fv2[j] - reskh), resasc, fused);
      }
      resabs = resabs * hlgth;
      resasc = resasc * hlgth;
      return {resk * hlgth, kronrod_error((resk - resg) * hlgth, resabs, resasc), resabs, resasc};
    }

    //! \brief Wynn's ε-algorithm on the table `epstab` of `n + 1` estimates (`dqelg`): the extrapolated limit, its
    //!        error from the last three, the table shifted down where it is full.
    struct epsilon_table
    {
      std::array<double, 52> epstab {};
      std::array<double, 3>  res3la {};
      int                    n      {0};
      int                    nres   {0};
    };

    inline void extrapolate(epsilon_table& table,
                            double&        result,
                            double&        abserr)
    {
      auto&     epstab = table.epstab;
      int&      n      = table.n;
      const int starting_n {n};
      table.nres += 1;
      abserr      = quadrature_overflow;
      result      = epstab[static_cast<std::size_t>(n)];
      if (n < 2) {
        abserr = std::fmax(abserr, 5.0 * quadrature_epsilon * std::abs(result));
        return;
      }
      constexpr int limexp {49};
      epstab[static_cast<std::size_t>(n) + 2] = epstab[static_cast<std::size_t>(n)];
      const int newelm     {n / 2};
      epstab[static_cast<std::size_t>(n)] = quadrature_overflow;
      int k1               {n};
      for (int i {0}; i < newelm; ++i) {
        const auto   k2     {static_cast<std::size_t>(k1 - 1)};
        const auto   k3     {static_cast<std::size_t>(k1 - 2)};
        double       res    {epstab[static_cast<std::size_t>(k1) + 2]};
        const double e0     {epstab[k3]};
        const double e1     {epstab[k2]};
        const double e2     {res};
        const double e1abs  {std::abs(e1)};
        const double delta2 {e2 - e1};
        const double err2   {std::abs(delta2)};
        const double tol2   {std::fmax(std::abs(e2), e1abs) * quadrature_epsilon};
        const double delta3 {e1 - e0};
        const double err3   {std::abs(delta3)};
        const double tol3   {std::fmax(e1abs, std::abs(e0)) * quadrature_epsilon};
        if (!((err2 > tol2) || (err3 > tol3))) {
          result = res;
          abserr = err2 + err3;
          abserr = std::fmax(abserr, 5.0 * quadrature_epsilon * std::abs(result));
          if (n == limexp) { // a full table gives back its last place: sums that are NaN come here at every call
            n                                   = limexp - 1;
            epstab[static_cast<std::size_t>(n)] = epstab[static_cast<std::size_t>(limexp)];
          }
          return;
        }
        const double e3     {epstab[static_cast<std::size_t>(k1)]};
        epstab[static_cast<std::size_t>(k1)] = e1;
        const double delta1 {e1 - e3};
        const double err1   {std::abs(delta1)};
        const double tol1   {std::fmax(e1abs, std::abs(e3)) * quadrature_epsilon};
        if ((err1 <= tol1) || (err2 <= tol2) || (err3 <= tol3)) {
          n = i + i;
          break;
        }
        const double ss     {(1.0 / delta1) + (1.0 / delta2) - (1.0 / delta3)};
        const double epsinf {std::abs(ss * e1)};
        if (!(epsinf > 1e-4)) {
          n = i + i;
          break;
        }
        res                                  = e1 + (1.0 / ss);
        epstab[static_cast<std::size_t>(k1)] = res;
        k1                                  -= 2;
        const double error {err2 + std::abs(res - e2) + err3};
        if (!(error > abserr)) {
          abserr = error;
          result = res;
        }
      }
      if (n == limexp) {
        n = 2 * (limexp / 2);
      }
      const int n2_rem {starting_n % 2};
      for (int i {0}; i <= newelm; ++i) {
        epstab[(2 * static_cast<std::size_t>(i)) + static_cast<std::size_t>(n2_rem)] = epstab[(2 * static_cast<std::size_t>(i)) + 2 + static_cast<std::size_t>(n2_rem)];
      }
      if (n != starting_n) {
        int index {starting_n - n};
        for (int i {0}; i <= n; ++i) {
          epstab[static_cast<std::size_t>(i)] = epstab[static_cast<std::size_t>(index)];
          ++index;
        }
      }
      auto& res3la = table.res3la;
      if (table.nres < 4) {
        res3la[static_cast<std::size_t>(table.nres - 1)] = result;
        abserr                                           = quadrature_overflow;
      }
      else {
        abserr    = std::abs(result - res3la[2]) + std::abs(result - res3la[1]) + std::abs(result - res3la[0]);
        res3la[0] = res3la[1];
        res3la[1] = res3la[2];
        res3la[2] = result;
      }
      abserr = std::fmax(abserr, 5.0 * quadrature_epsilon * std::abs(result));
    }

    //! \brief The subintervals' order by decreasing error kept up to date after a bisection (`dqpsrt`): the one to
    //!        bisect next in `maxerr`, its error in `ermax`.
    inline void sort_errors(int                 limit,
                            int                 last,
                            int&                maxerr,
                            double&             ermax,
                            const double*       elist,
                            std::vector<int>&   iord,
                            int&                nrmax)
    {
      const auto at = [](int i) { return static_cast<std::size_t>(i); };
      if (last <= 2) {
        iord[0] = 0;
        iord[1] = 1;
        maxerr  = iord[at(nrmax)];
        ermax   = elist[maxerr];
        return;
      }
      const double errmax {elist[maxerr]};
      while ((nrmax > 0) && (errmax > elist[iord[at(nrmax - 1)]])) {
        iord[at(nrmax)] = iord[at(nrmax - 1)];
        nrmax          -= 1;
      }
      const int    jupbn  {last > (limit / 2) + 2 ? limit - last + 2 : last - 1};
      const double errmin {elist[last - 1]};
      const int    jbnd   {jupbn - 1};
      const int    ibeg   {nrmax + 1};
      int          i      {ibeg};
      bool         placed {false};
      for (; i <= jbnd; ++i) {
        if (errmax >= elist[iord[at(i)]]) {
          placed = true;
          break;
        }
        iord[at(i - 1)] = iord[at(i)];
      }
      if (!placed) {
        iord[at(jbnd)]  = maxerr;
        iord[at(jupbn)] = last - 1;
        maxerr          = iord[at(nrmax)];
        ermax           = elist[maxerr];
        return;
      }
      iord[at(i - 1)] = maxerr;
      int k {jbnd};
      for (int j {i}; j <= jbnd; ++j) {
        if (errmin < elist[iord[at(k)]]) {
          break;
        }
        iord[at(k + 1)] = iord[at(k)];
        --k;
      }
      if (errmin < elist[iord[at(k)]]) {
        iord[at(k + 1)] = last - 1;
      }
      else {
        iord[at(i)] = last - 1;
      }
      maxerr = iord[at(nrmax)];
      ermax  = elist[maxerr];
    }

    //! \brief Whether the tolerances can be met at all: an absolute one, or a relative one past 50 ε.
    [[nodiscard]] inline bool quadrature_tolerances_valid(double epsabs,
                                                          double epsrel)
    {
      return !((epsabs <= 0.0) && (epsrel < std::fmax(50.0 * quadrature_epsilon, 0.5e-28)));
    }

    //! \brief A result's lists and \p levels brought to \p size elements, zero past those written.
    template <typename ... Levels>
    void quadrature_resize(quadrature_result&  out,
                           std::size_t         size,
                           Levels&...          levels)
    {
      out.starts.resize(size, 0.0);
      out.ends.resize(size, 0.0);
      out.values.resize(size, 0.0);
      out.errors.resize(size, 0.0);
      out.order.resize(size, 0);
      (levels.resize(size, 0), ...);
    }

    //! \brief A result's lists, zero where QUADPACK leaves them unwritten: `limit` long, or for the first subintervals alone,
    //!        quadrature_room() then making place for the others.
    [[nodiscard]] inline quadrature_result quadrature_lists(const quadrature_options& options)
    {
      constexpr int     first {16};
      quadrature_result out;
      quadrature_resize(out, static_cast<std::size_t>(std::max(options.whole_lists ? options.limit : std::min(options.limit, first), 1)));
      return out;
    }

    //! \brief Place for \p made subintervals, no more than \p limit, in a result's lists and \p levels: their length doubles.
    template <typename ... Levels>
    void quadrature_room(quadrature_result&  out,
                         int                 made,
                         int                 limit,
                         Levels&...          levels)
    {
      const auto needed {static_cast<std::size_t>(made)};
      if (needed > out.starts.size()) {
        quadrature_resize(out, std::min(std::max(needed, 2 * out.starts.size()), static_cast<std::size_t>(limit)), levels ...);
      }
    }

    //! \brief QUADPACK's status as its routines report it: its internal 3 to 6 one less (4, the interval too small,
    //!        reported 3; 6, divergence, reported 5).
    [[nodiscard]] inline int reported_status(int ier)
    {
      return ier > 2 ? ier - 1 : ier;
    }

    //! \brief The bisections and extrapolation shared by `qagse` and `qagie` over the rule `rule(a, b)`: `finite`
    //!        selects `qagse`'s few differences (the sign test's ≥, |b − a| in the extrapolation's test, the first
    //!        small interval `0.375 |b − a|`, the evaluation count 42 per step).
    inline void bisect_and_extrapolate(const std::function<kronrod_estimate(double, double)>& rule,
                                       double                                                 a,
                                       double                                                 b,
                                       double                                                 epsabs,
                                       double                                                 epsrel,
                                       int                                                    limit,
                                       bool                                                   finite,
                                       quadrature_result&                                     out)
    {
      auto&                  alist = out.starts;
      auto&                  blist = out.ends;
      auto&                  rlist = out.values;
      auto&                  elist = out.errors;
      auto&                  iord  = out.order;
      double&                result {out.value};
      double&                abserr {out.error};
      int&                   ier {out.status};
      int&                   last {out.intervals};
      const auto             at = [](int i) { return static_cast<std::size_t>(i); };
      double                 small  {0.0};
      double                 erlarg {0.0};
      double                 ertest {0.0};
      double                 correc {0.0};
      int                    ierror {0};
      const kronrod_estimate whole  {rule(alist[0], blist[0])};
      result = whole.result;
      abserr = whole.abserr;
      const double defabs {whole.resabs};
      const double dres   {std::abs(result)};
      double       errbnd {std::fmax(epsabs, epsrel * dres)};
      last     = 1;
      rlist[0] = result;
      elist[0] = abserr;
      iord[0]  = 0;
      if ((abserr <= 100.0 * quadrature_epsilon * defabs) && (abserr > errbnd)) {
        ier = 2;
      }
      if (limit == 1) {
        ier = 1;
      }
      if ((ier != 0) || ((abserr <= errbnd) && (abserr != whole.resasc)) || (abserr == 0.0)) {
        return;
      }
      epsilon_table table;
      table.epstab[0] = result;
      double errmax          {abserr};
      int    maxerr          {0};
      double area            {result};
      double errsum          {abserr};
      abserr = quadrature_overflow;
      int  nrmax             {0};
      int  ktmin             {0};
      bool extrap            {false};
      bool noext             {false};
      int  iroff1            {0};
      int  iroff2            {0};
      int  iroff3            {0};
      table.n = 1;
      const double sign_test {(1.0 - 50.0 * quadrature_epsilon) * defabs};
      const int    ksgn      {(finite ? dres >= sign_test : dres > sign_test) ? 1 : -1};
      int          L         {1};
      bool         summed    {false}; // to the sum of the intervals' integrals (LINE115)
      for (;; ++L) { // L < limit: the last subinterval allowed sets ier, which ends the loop
        last = L + 1;
        quadrature_room(out, last, limit);
        const double           a1      {alist[at(maxerr)]};
        const double           b1      {0.5 * (alist[at(maxerr)] + blist[at(maxerr)])};
        const double           a2      {b1};
        const double           b2      {blist[at(maxerr)]};
        const double           erlast  {errmax};
        const kronrod_estimate left    {rule(a1, b1)};
        const kronrod_estimate right   {rule(a2, b2)};
        const double           area1   {left.result};
        const double           area2   {right.result};
        const double           error1  {left.abserr};
        const double           error2  {right.abserr};
        const double           area12  {area1 + area2};
        const double           error12 {error1 + error2};
        errsum = errsum + error12 - errmax;
        area   = area + area12 - rlist[at(maxerr)];
        if ((left.resasc != error1) && (right.resasc != error2)) {
          if (!((std::abs(rlist[at(maxerr)] - area12) > 1.0e-5 * std::abs(area12)) || (error12 < 0.99 * errmax))) {
            if (extrap) {
              ++iroff2;
            }
            else {
              ++iroff1;
            }
          }
          if ((L > 9) && (error12 > errmax)) {
            ++iroff3;
          }
        }
        rlist[at(maxerr)] = area1;
        rlist[at(L)]      = area2;
        errbnd            = std::fmax(epsabs, epsrel * std::abs(area));
        if (((iroff1 + iroff2) >= 10) || (iroff3 >= 20)) {
          ier = 2;
        }
        if (iroff2 >= 5) {
          ierror = 3;
        }
        if (last == limit) {
          ier = 1;
        }
        if (std::fmax(std::abs(a1), std::abs(b2)) <= (1.0 + 100.0 * quadrature_epsilon) * (std::abs(a2) + 1000.0 * quadrature_underflow)) {
          ier = 4;
        }
        if (!(error2 > error1)) {
          alist[at(L)]      = a2;
          blist[at(maxerr)] = b1;
          blist[at(L)]      = b2;
          elist[at(maxerr)] = error1;
          elist[at(L)]      = error2;
        }
        else {
          alist[at(maxerr)] = a2;
          alist[at(L)]      = a1;
          blist[at(L)]      = b1;
          rlist[at(maxerr)] = area2;
          rlist[at(L)]      = area1;
          elist[at(maxerr)] = error2;
          elist[at(L)]      = error1;
        }
        sort_errors(limit, last, maxerr, errmax, elist.data(), iord, nrmax);
        if (errsum <= errbnd) {
          summed = true;
          break;
        }
        if (ier != 0) {
          break;
        }
        if (L == 1) {
          small           = finite ? std::abs(b - a) * 0.375 : 0.375;
          erlarg          = errsum;
          ertest          = errbnd;
          table.epstab[1] = area;
          continue;
        }
        if (noext) {
          continue;
        }
        erlarg = erlarg - erlast;
        if (std::abs(b1 - a1) > small) {
          erlarg = erlarg + error12;
        }
        if (!extrap) {
          const double width {blist[at(maxerr)] - alist[at(maxerr)]};
          if ((finite ? std::abs(width) : width) > small) {
            continue;
          }
          extrap = true;
          nrmax  = 1;
        }
        if ((ierror != 3) && !(erlarg <= ertest)) {
          const int jupbnd {last > 2 + (limit / 2) ? limit + 3 - last : last};
          bool      large  {false};
          for (int k {nrmax}; k < jupbnd; ++k) {
            maxerr = iord[at(nrmax)];
            errmax = elist[at(maxerr)];
            if (std::abs(blist[at(maxerr)] - alist[at(maxerr)]) > small) {
              large = true;
              break;
            }
            ++nrmax;
          }
          if (large) {
            continue;
          }
        }
        table.n                  += 1;
        table.epstab[at(table.n)] = area;
        double reseps {0.0};
        double abseps {0.0};
        extrapolate(table, reseps, abseps);
        ktmin += 1;
        if ((ktmin > 5) && (abserr < 1.0e-3 * errsum)) {
          ier = 5;
        }
        if (!(abseps >= abserr)) {
          ktmin  = 0;
          abserr = abseps;
          result = reseps;
          correc = erlarg;
          ertest = std::fmax(epsabs, epsrel * std::abs(reseps));
          if (abserr <= ertest) {
            break;
          }
        }
        if (table.n == 0) {
          noext = true;
        }
        if (ier == 5) {
          break;
        }
        maxerr = iord[0];
        errmax = elist[at(maxerr)];
        nrmax  = 0;
        extrap = false;
        small  = small * 0.5;
        erlarg = errsum;
      }
      if (!summed) {
        if (abserr == quadrature_overflow) {
          summed = true;
        }
        else if ((ier + ierror) != 0) {
          if (ierror == 3) {
            abserr = abserr + correc;
          }
          if (ier == 0) {
            ier = 3;
          }
          if ((result != 0.0) && (area != 0.0)) {
            summed = abserr / std::abs(result) > errsum / std::abs(area);
          }
          else if (abserr > errsum) {
            summed = true;
          }
          else if (area == 0.0) {
            ier = reported_status(ier);
            return;
          }
        }
        if (!summed) {
          if (!((ksgn == -1) && (std::fmax(std::abs(result), std::abs(area)) <= defabs * 0.01))) {
            if ((0.01 > (result / area)) || ((result / area) > 100.0) || (errsum > std::abs(area))) {
              ier = 6;
            }
          }
          ier = reported_status(ier);
          return;
        }
      }
      result = 0.0;
      for (int k {0}; k <= L; ++k) {
        result = result + rlist[at(k)];
      }
      abserr = errsum;
      ier    = reported_status(ier);
    }

    //! \brief `a · b + c · d` as SciPy's arm64 build contracts it (the left product fused, the right one rounded)
    //!        where \p fused, else both products rounded.
    [[nodiscard]] inline double products_sum(double a,
                                             double b,
                                             double c,
                                             double d,
                                             bool   fused)
    {
      const double right {c * d};
      return numpy_muladd(a, b, right, fused);
    }

    //! \brief `s + a · b` one rounding where \p fused (`s − a · b` with a negative \p a).
    [[nodiscard]] inline double plus_product(double s,
                                             double a,
                                             double b,
                                             bool   fused)
    {
      if (fused) {
        return std::fma(a, b, s);
      }
      const double product {a * b};
      return s + product;
    }

    //! \brief `s − a · b` one rounding where \p fused.
    [[nodiscard]] inline double minus_product(double s,
                                              double a,
                                              double b,
                                              bool   fused)
    {
      if (fused) {
        return std::fma(-a, b, s);
      }
      const double product {a * b};
      return s - product;
    }

    //! \brief `a · b − c` one rounding where \p fused.
    [[nodiscard]] inline double product_minus(double a,
                                              double b,
                                              double c,
                                              bool   fused)
    {
      if (fused) {
        return std::fma(a, b, -c);
      }
      const double product {a * b};
      return product - c;
    }

    //! \brief `a · b − c · d`, the left product fused where \p fused.
    [[nodiscard]] inline double products_difference(double a,
                                                    double b,
                                                    double c,
                                                    double d,
                                                    bool   fused)
    {
      const double right {c * d};
      return product_minus(a, b, right, fused);
    }

    //! \brief The cosines of the 24-point Clenshaw–Curtis abscissae, x[k] = cos((k + 1) π / 24).
    inline constexpr std::array<double, 11> clenshaw_curtis_x {
      0.991444861373810411144557526928563, 0.965925826289068286749743199728897, 0.923879532511286756128183189396788,
      0.866025403784438646763723170752936, 0.793353340291235164579776961501299, 0.707106781186547524400844362104849,
      0.608761429008720639416097542898164, 0.500000000000000000000000000000000, 0.382683432365089771728459984030399,
      0.258819045102520762348898837624048, 0.130526192220051591548406227895489};

    //! \brief The Chebyshev coefficients of degrees 12 and 24 of the 25 values \p fval (`dqcheb`; \p fval is
    //!        overwritten), each expression's products contracted as SciPy's arm64 build contracts them.
    inline void chebyshev_series(std::array<double, 25>& fval,
                                 std::array<double, 13>& cheb12,
                                 std::array<double, 25>& cheb24,
                                 bool                    fused)
    {
      const auto&            x = clenshaw_curtis_x;
      std::array<double, 12> v {};
      for (std::size_t i {0}; i < 12; ++i) {
        const std::size_t j {24 - i};
        v[i]    = fval[i] - fval[j];
        fval[i] = fval[i] + fval[j];
      }
      double alam1 {v[0] - v[8]};
      double alam2 {x[5] * (v[2] - v[6] - v[10])};
      cheb12[3] = alam1 + alam2;
      cheb12[9] = alam1 - alam2;
      alam1     = v[1] - v[7] - v[9];
      alam2     = v[3] - v[5] - v[11];
      double alam {products_sum(x[2], alam1, x[8], alam2, fused)};
      cheb24[3]  = cheb12[3] + alam;
      cheb24[21] = cheb12[3] - alam;
      alam       = products_difference(x[8], alam1, x[2], alam2, fused);
      cheb24[9]  = cheb12[9] + alam;
      cheb24[15] = cheb12[9] - alam;
      const double part1 {x[3] * v[4]};
      const double part2 {x[7] * v[8]};
      const double part3 {x[5] * v[6]};
      alam1      = v[0] + part1 + part2;
      alam2      = plus_product(numpy_muladd(x[1], v[2], part3, fused), x[9], v[10], fused);
      cheb12[1]  = alam1 + alam2;
      cheb12[11] = alam1 - alam2;
      alam       = products_sum(x[0], v[1], x[2], v[3], fused);
      alam       = plus_product(alam, x[4], v[5], fused);
      alam       = plus_product(alam, x[6], v[7], fused);
      alam       = plus_product(alam, x[8], v[9], fused);
      alam       = plus_product(alam, x[10], v[11], fused);
      cheb24[1]  = cheb12[1] + alam;
      cheb24[23] = cheb12[1] - alam;
      alam       = products_difference(x[10], v[1], x[8], v[3], fused);
      alam       = plus_product(alam, x[6], v[5], fused);
      alam       = minus_product(alam, x[4], v[7], fused);
      alam       = plus_product(alam, x[2], v[9], fused);
      alam       = minus_product(alam, x[0], v[11], fused);
      cheb24[11] = cheb12[11] + alam;
      cheb24[13] = cheb12[11] - alam;
      alam1      = v[0] - part1 + part2;
      alam2      = plus_product(product_minus(x[9], v[2], part3, fused), x[1], v[10], fused);
      cheb12[5]  = alam1 + alam2;
      cheb12[7]  = alam1 - alam2;
      alam       = products_difference(x[4], v[1], x[8], v[3], fused);
      alam       = minus_product(alam, x[0], v[5], fused);
      alam       = minus_product(alam, x[10], v[7], fused);
      alam       = plus_product(alam, x[2], v[9], fused);
      alam       = plus_product(alam, x[6], v[11], fused);
      cheb24[5]  = cheb12[5] + alam;
      cheb24[19] = cheb12[5] - alam;
      alam       = products_difference(x[6], v[1], x[2], v[3], fused);
      alam       = minus_product(alam, x[10], v[5], fused);
      alam       = plus_product(alam, x[0], v[7], fused);
      alam       = minus_product(alam, x[8], v[9], fused);
      alam       = minus_product(alam, x[4], v[11], fused);
      cheb24[7]  = cheb12[7] + alam;
      cheb24[17] = cheb12[7] - alam;
      for (std::size_t i {0}; i < 6; ++i) {
        const std::size_t j {12 - i};
        v[i]    = fval[i] - fval[j];
        fval[i] = fval[i] + fval[j];
      }
      alam1      = numpy_muladd(x[7], v[4], v[0], fused);
      alam2      = x[3] * v[2];
      cheb12[2]  = alam1 + alam2;
      cheb12[10] = alam1 - alam2;
      cheb12[6]  = v[0] - v[4];
      alam       = plus_product(products_sum(x[1], v[1], x[5], v[3], fused), x[9], v[5], fused);
      cheb24[2]  = cheb12[2] + alam;
      cheb24[22] = cheb12[2] - alam;
      alam       = x[5] * (v[1] - v[3] - v[5]);
      cheb24[6]  = cheb12[6] + alam;
      cheb24[18] = cheb12[6] - alam;
      alam       = plus_product(products_difference(x[9], v[1], x[5], v[3], fused), x[1], v[5], fused);
      cheb24[10] = cheb12[10] + alam;
      cheb24[14] = cheb12[10] - alam;
      for (std::size_t i {0}; i < 3; ++i) {
        const std::size_t j {6 - i};
        v[i]    = fval[i] - fval[j];
        fval[i] = fval[i] + fval[j];
      }
      cheb12[4]  = numpy_muladd(x[7], v[2], v[0], fused);
      cheb12[8]  = minus_product(fval[0], x[7], fval[2], fused);
      alam       = x[3] * v[1];
      cheb24[4]  = cheb12[4] + alam;
      cheb24[20] = cheb12[4] - alam;
      alam       = product_minus(x[7], fval[1], fval[3], fused);
      cheb24[8]  = cheb12[8] + alam;
      cheb24[16] = cheb12[8] - alam;
      cheb12[0]  = fval[0] + fval[2];
      alam       = fval[1] + fval[3];
      cheb24[0]  = cheb12[0] + alam;
      cheb24[24] = cheb12[0] - alam;
      cheb12[12] = v[0] - v[2];
      cheb24[12] = cheb12[12];
      alam       = 1.0 / 6.0;
      for (std::size_t i {1}; i < 12; ++i) {
        cheb12[i] = cheb12[i] * alam;
      }
      alam       = 0.5 * alam;
      cheb12[0]  = cheb12[0] * alam;
      cheb12[12] = cheb12[12] * alam;
      for (std::size_t i {1}; i < 24; ++i) {
        cheb24[i] = cheb24[i] * alam;
      }
      cheb24[0]  = 0.5 * alam * cheb24[0];
      cheb24[24] = 0.5 * alam * cheb24[24];
    }

    //! \brief The 15-point Gauss–Kronrod rule of `f(x) · w(x)` over [a, b] (`dqk15w`), QUADPACK's short weights.
    template <typename F, typename W>
    [[nodiscard]] kronrod_estimate kronrod15_weighted(F&       f,
                                                      const W& w,
                                                      double   a,
                                                      double   b,
                                                      bool     fused)
    {
      static constexpr std::array<double, 4> wg {0.1294849661688697, 0.2797053914892767, 0.3818300505051189, 0.4179591836734694};
      static constexpr std::array<double, 8> xgk {0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993944,
                                                  0.5860872354676911, 0.4058451513773972, 0.2077849550078985, 0.0000000000000000};
      static constexpr std::array<double, 8> wgk {0.2293532201052922e-01, 0.6309209262997855e-01, 0.1047900103222502, 0.1406532597155259,
                                                  0.1690047266392679,     0.1903505780647854,     0.2044329400752989, 0.2094821410847278};
      const double          centr {0.5 * (b + a)};
      const double          hlgth {0.5 * (b - a)};
      const double          dhlgth {std::abs(hlgth)};
      const double          fc {f(centr) * w(centr)};
      double                resg {wg[3] * fc};
      double                resk {wgk[7] * fc};
      double                resabs {std::abs(resk)};
      std::array<double, 7> fv1 {};
      std::array<double, 7> fv2 {};
      const auto            pair = [&](std::size_t k) {
                                     const double absc  {hlgth * xgk[k]};
                                     const double absc1 {centr - absc};
                                     const double absc2 {centr + absc};
                                     const double fval1 {f(absc1) * w(absc1)};
                                     const double fval2 {f(absc2) * w(absc2)};
                                     fv1[k] = fval1;
                                     fv2[k] = fval2;
                                     return std::array<double, 2> {fval1, fval2};
                                   };
      for (std::size_t j {0}; j < 3; ++j) {
        const std::size_t jtw    {(2 * j) + 1};
        const auto        values {pair(jtw)};
        const double      fsum   {values[0] + values[1]};
        resg   = numpy_muladd(wg[j], fsum, resg, fused);
        resk   = numpy_muladd(wgk[jtw], fsum, resk, fused);
        resabs = numpy_muladd(wgk[jtw], std::abs(values[0]) + std::abs(values[1]), resabs, fused);
      }
      for (std::size_t j {0}; j < 4; ++j) {
        const std::size_t jtwm1  {2 * j};
        const auto        values {pair(jtwm1)};
        const double      fsum   {values[0] + values[1]};
        resk   = numpy_muladd(wgk[jtwm1], fsum, resk, fused);
        resabs = numpy_muladd(wgk[jtwm1], std::abs(values[0]) + std::abs(values[1]), resabs, fused);
      }
      const double reskh  {resk * 0.5};
      double       resasc {wgk[7] * std::abs(fc - reskh)};
      for (std::size_t j {0}; j < 7; ++j) {
        resasc = numpy_muladd(wgk[j], std::abs(fv1[j] - reskh) + std::abs(fv2[j] - reskh), resasc, fused);
      }
      resabs = resabs * dhlgth;
      resasc = resasc * dhlgth;
      return {resk * hlgth, kronrod_error((resk - resg) * hlgth, resabs, resasc), resabs, resasc};
    }

    //! \brief The Cauchy principal value of ∫ f(x) / (x − c) over [a, b] by Clenshaw–Curtis (`dqc25c`): the modified
    //!        rule of 25 points where c lies within 1.1 half-widths of the centre, else the 15-point rule of
    //!        `f / (x − c)` (and \p krul decremented); the evaluations in \p neval.
    template <typename F>
    [[nodiscard]] std::array<double, 2> cauchy_clenshaw_curtis(F&     f,
                                                               double a,
                                                               double b,
                                                               double c,
                                                               int&   krul,
                                                               int&   neval,
                                                               bool   fused)
    {
      const double cc {((2.0 * c) - b - a) / (b - a)};
      if (std::abs(cc) >= 1.1) {
        krul -= 1;
        const auto             w = [c](double x) { return 1.0 / (x - c); };
        const kronrod_estimate r {kronrod15_weighted(f, w, a, b, fused)};
        neval = 15;
        if (r.resasc == r.abserr) {
          krul += 1;
        }
        return {r.result, r.abserr};
      }
      const auto&            x = clenshaw_curtis_x;
      const double           hlgth {0.5 * (b - a)};
      const double           centr {0.5 * (b + a)};
      std::array<double, 25> fval  {};
      neval    = 25;
      fval[0]  = 0.5 * f(centr + hlgth);
      fval[12] = f(centr);
      fval[24] = 0.5 * f(centr - hlgth);
      for (std::size_t i {1}; i < 12; ++i) {
        const double u {hlgth * x[i - 1]};
        fval[i]      = f(centr + u);
        fval[24 - i] = f(centr - u);
      }
      std::array<double, 13> cheb12 {};
      std::array<double, 25> cheb24 {};
      chebyshev_series(fval, cheb12, cheb24, fused);
      double amom0                  {std::log(std::abs((1.0 - cc) / (1.0 + cc)))};
      double amom1                  {numpy_muladd(cc, amom0, 2.0, fused)};
      double res12                  {products_sum(cheb12[0], amom0, cheb12[1], amom1, fused)};
      double res24                  {products_sum(cheb24[0], amom0, cheb24[1], amom1, fused)};
      for (std::size_t k {2}; k < 25; ++k) {
        double       amom2 {product_minus(2.0 * cc, amom1, amom0, fused)};
        const double ak22  {static_cast<double>((k - 1) * (k - 1))};
        if ((k % 2) == 1) {
          amom2 = amom2 - (4.0 / (ak22 - 1.0));
        }
        if (k < 13) {
          res12 = numpy_muladd(cheb12[k], amom2, res12, fused);
        }
        res24 = numpy_muladd(cheb24[k], amom2, res24, fused);
        amom0 = amom1;
        amom1 = amom2;
      }
      return {res24, std::abs(res24 - res12)};
    }

    //! \brief The modified Chebyshev moments of the algebraic–logarithmic weights on [−1, 1] (`dqmomo`): `ri`, `rj`
    //!        of `(1 + x)^α` and `(1 − x)^β`, `rg`, `rh` with their logarithms, as \p integr asks.
    struct jacobi_moments
    {
      std::array<double, 25> ri {};
      std::array<double, 25> rj {};
      std::array<double, 25> rg {};
      std::array<double, 25> rh {};
    };

    [[nodiscard]] inline jacobi_moments algebraic_moments(double alfa,
                                                          double beta,
                                                          int    integr,
                                                          bool   fused)
    {
      jacobi_moments m;
      auto&          ri = m.ri;
      auto&          rj = m.rj;
      auto&          rg = m.rg;
      auto&          rh = m.rh;
      const double   alfp1 {alfa + 1.0};
      const double   betp1 {beta + 1.0};
      const double   alfp2 {alfa + 2.0};
      const double   betp2 {beta + 2.0};
      const double   ralf  {std::pow(2.0, alfp1)};
      const double   rbet  {std::pow(2.0, betp1)};
      ri[0] = ralf / alfp1;
      rj[0] = rbet / betp1;
      ri[1] = ri[0] * alfa / alfp2;
      rj[1] = rj[0] * beta / betp2;
      double an {2.0};
      for (std::size_t i {2}; i < 25; ++i) {
        ri[i] = -numpy_muladd(an * (an - alfp2), ri[i - 1], ralf, fused) / ((an - 1.0) * (an + alfp1));
        rj[i] = -numpy_muladd(an * (an - betp2), rj[i - 1], rbet, fused) / ((an - 1.0) * (an + betp1));
        an    = an + 1.0;
      }
      const auto negate_odd = [](std::array<double, 25>& r) {
                                for (std::size_t i {1}; i < 25; i += 2) {
                                  r[i] = -r[i];
                                }
                              };
      // −(an (an − p2) r[i−1] − an s[i−1] + (an − 1) s[i]) / ((an − 1)(an + p1)), contracted as SciPy's arm64 build
      const auto logarithmic = [fused](std::array<double, 25>& r, const std::array<double, 25>& s, double ral, double p1,
                                       double p2) {
                                 r[0]      = -s[0] / p1;
                                 r[1]      = -(ral + ral) / (p2 * p2) - r[0];
                                 double order {2.0};
                                 for (std::size_t i {2}; i < 25; ++i) {
                                   const double first {products_difference(order * (order - p2), r[i - 1], order, s[i - 1], fused)};
                                   r[i]  = -plus_product(first, order - 1.0, s[i], fused) / ((order - 1.0) * (order + p1));
                                   order = order + 1.0;
                                 }
                               };
      if (integr == 1) {
        negate_odd(rj);
        return m;
      }
      if (integr != 3) {
        logarithmic(rg, ri, ralf, alfp1, alfp2);
        if (integr == 2) {
          negate_odd(rj);
          return m;
        }
      }
      logarithmic(rh, rj, rbet, betp1, betp2);
      negate_odd(rh);
      negate_odd(rj);
      return m;
    }

    //! \brief `Σ c[i] · r[i]` for the \p count first terms, each a multiply-add where \p fused.
    template <std::size_t N>
    [[nodiscard]] double moment_sum(const std::array<double, N>&  c,
                                    const std::array<double, 25>& r,
                                    bool                          fused)
    {
      double sum {0.0};
      for (std::size_t i {0}; i < N; ++i) {
        sum = numpy_muladd(c[i], r[i], sum, fused);
      }
      return sum;
    }

    //! \brief The integral of `f(x) (x − a)^α (b − x)^β [log(x − a)] [log(b − x)]` over [bl, br] ⊂ [a, b] (`dqc25s`):
    //!        Clenshaw–Curtis with the moments \p m on a subinterval touching an end where that end's factor is
    //!        singular, the 15-point rule elsewhere. Returns the integral, its error, `resasc` and the evaluations.
    template <typename F>
    [[nodiscard]] std::array<double, 4> algebraic_clenshaw_curtis(F&                    f,
                                                                  double                a,
                                                                  double                b,
                                                                  double                bl,
                                                                  double                br,
                                                                  double                alfa,
                                                                  double                beta,
                                                                  const jacobi_moments& m,
                                                                  int                   integr,
                                                                  bool                  fused)
    {
      const auto&             x = clenshaw_curtis_x;
      const bool              left  {(bl == a) && ((alfa != 0.0) || (integr == 2) || (integr == 4))};
      const bool              right {!left && (br == b) && ((beta != 0.0) || (integr == 3) || (integr == 4))};
      if (!left && !right) {
        const auto w = [&](double t) {
                         const double xma {t - a};
                         const double bmx {b - t};
                         double       ret {std::pow(xma, alfa) * std::pow(bmx, beta)};
                         if (integr == 2) {
                           ret = ret * std::log(xma);
                         }
                         else if (integr == 3) {
                           ret = ret * std::log(bmx);
                         }
                         else if (integr == 4) {
                           ret = ret * std::log(xma) * std::log(bmx);
                         }
                         return ret;
                       };
        const kronrod_estimate r {kronrod15_weighted(f, w, bl, br, fused)};
        return {r.result, r.abserr, r.resasc, 15.0};
      }
      // the singular end's side: on the left, (b − x)^β regular and the moments ri/rg; on the right, (x − a)^α and rj/rh
      const double hlgth {left ? 0.5 * (br - bl) : 0.5 * (b - bl)};
      const double centr {0.5 * (br + bl)};
      const double fix {left ? b - centr : centr - a};
      const double power {left ? beta : alfa};
      // the regular factor at the point centr + s·u: (fix − s·u)^β on the left, (fix + s·u)^α on the right
      const auto             regular = [&](double offset) { return left ? fix - offset : fix + offset; };
      std::array<double, 25> fval {};
      fval[0]  = 0.5 * f(centr + hlgth) * std::pow(regular(hlgth), power);
      fval[12] = f(centr) * std::pow(fix, power);
      fval[24] = 0.5 * f(centr - hlgth) * std::pow(regular(-hlgth), power);
      for (std::size_t i {1}; i < 12; ++i) {
        const double u {hlgth * x[i - 1]};
        fval[i]      = f(centr + u) * std::pow(regular(u), power);
        fval[24 - i] = f(centr - u) * std::pow(regular(-u), power);
      }
      const double factor {std::pow(hlgth, (left ? alfa : beta) + 1.0)};
      const auto&  plain  = left ? m.ri : m.rj;
      const auto&  logged = left ? m.rg : m.rh;
      // whether the regular factor carries its logarithm, and whether the singular one does
      const bool regular_log  {left ? (integr == 3 || integr == 4) : (integr == 2 || integr == 4)};
      const bool singular_log {left ? (integr == 2 || integr == 4) : (integr == 3 || integr == 4)};
      if (regular_log) {
        fval[0]  = fval[0] * std::log(regular(hlgth));
        fval[12] = fval[12] * std::log(fix);
        fval[24] = fval[24] * std::log(regular(-hlgth));
        for (std::size_t i {1}; i < 12; ++i) {
          const double u {hlgth * x[i - 1]};
          fval[i]      = fval[i] * std::log(regular(u));
          fval[24 - i] = fval[24 - i] * std::log(regular(-u));
        }
      }
      std::array<double, 13> cheb12 {};
      std::array<double, 25> cheb24 {};
      chebyshev_series(fval, cheb12, cheb24, fused);
      double result                 {0.0};
      double abserr                 {0.0};
      double res12                  {moment_sum(cheb12, plain, fused)};
      double res24                  {moment_sum(cheb24, plain, fused)};
      if (singular_log) {
        const double dc {std::log(br - bl)};
        result = res24 * dc;
        abserr = std::abs((res24 - res12) * dc);
        res12  = moment_sum(cheb12, logged, fused);
        res24  = moment_sum(cheb24, logged, fused);
      }
      return {(result + res24) * factor, (abserr + std::abs(res24 - res12)) * factor, quadrature_overflow, 25.0};
    }

    //! \brief The Chebyshev moments of `cos` and `sin` kept from one subinterval's level to the next (`chebmo`,
    //!        `momcom`): `chebmo[m + maxp1 · j]`, the j-th moment at the level m.
    struct oscillation_moments
    {
      int                 maxp1  {50};
      int                 momcom {0};
      std::vector<double> chebmo;
    };

    //! \brief A rule's answer over one subinterval: the integral, its error, the evaluations and `∫|f|`, `∫|f − mean|`.
    struct weighted_estimate
    {
      double result;
      double abserr;
      int    neval;
      double resabs;
      double resasc;
    };

    //! \brief The moments of one level by the tridiagonal system's elimination (|ω h| ≤ 24) or the forward recurrence:
    //!        \p v holds v[0], v[1] (and v[2] for the cosines) on entry, the next ones on return (`dqc25f`'s two halves,
    //!        \p first the index of the first unknown: 3 for the cosines, 2 for the sines).
    inline void oscillation_moment_level(std::array<double, 28>& v,
                                         std::size_t             first,
                                         double                  parint,
                                         double                  par2,
                                         double                  par22,
                                         double                  ac,
                                         double                  as,
                                         double                  sinpar,
                                         double                  cospar,
                                         bool                    fused)
    {
      const bool cosines {first == 3};
      if (std::abs(parint) <= 24.0) {
        constexpr std::size_t   noequ {24};
        std::array<double, 25>  d {};
        std::array<double, 25>  d1 {};
        std::array<double, 25>  d2 {};
        double                  an {cosines ? 6.0 : 5.0};
        double                  an2 {0.0};
        // the right side: as − (an² − 4) ac for the cosines, ac + (an² − 4) as for the sines
        const auto right = [&](double square) {
                             return cosines ? minus_product(as, square - 4.0, ac, fused) : numpy_muladd(square - 4.0, as, ac, fused);
                           };
        for (std::size_t k {0}; k < noequ; ++k) {
          an2          = an * an;
          d[k]         = -2.0 * (an2 - 4.0) * (par22 - an2 - an2);
          d2[k]        = (an - 1.0) * (an - 2.0) * par2;
          d1[k + 1]    = (an + 3.0) * (an + 4.0) * par2;
          v[k + first] = right(an2);
          an           = an + 2.0;
        }
        an2              = an * an;
        d[noequ]         = -2.0 * (an2 - 4.0) * (par22 - an2 - an2);
        v[noequ + first] = right(an2);
        double asap {};
        if (cosines) {
          v[3] = minus_product(v[3], 56.0 * par2, v[2], fused);
          const double ass   {parint * sinpar};
          double       inner {products_difference(numpy_muladd(210.0, par2, -1.0, fused), cospar,
                                                  numpy_muladd(105.0, par2, -63.0, fused), ass, fused) / an2};
          inner = plus_product(minus_product(inner, numpy_muladd(-15.0, par2, 1.0, fused), cospar, fused), 15.0, ass, fused) / an2;
          inner = plus_product(inner - cospar, 3.0, ass, fused) / an2;
          asap  = (inner - cospar) / an2;
        }
        else {
          v[2] = minus_product(v[2], 42.0 * par2, v[1], fused);
          const double ass   {parint * cospar};
          double       inner {products_sum(numpy_muladd(105.0, par2, -63.0, fused), ass, numpy_muladd(210.0, par2, -1.0, fused), sinpar, fused)
                              / an2};
          inner = minus_product(plus_product(inner, numpy_muladd(15.0, par2, -1.0, fused), sinpar, fused), 15.0, ass, fused) / an2;
          inner = (minus_product(inner, 3.0, ass, fused) - sinpar) / an2;
          asap  = (inner - sinpar) / an2;
        }
        v[noequ + first] = minus_product(v[noequ + first], 2.0 * asap * par2 * (an - 1.0), an - 2.0, fused);
        for (std::size_t i {0}; i < noequ - 1; ++i) {
          if (std::abs(d[i]) >= std::abs(d1[i + 1])) {
            const double fact {d1[i + 1] / d[i]};
            d[i + 1]         = minus_product(d[i + 1], fact, d2[i], fused);
            v[first + i + 1] = minus_product(v[first + i + 1], fact, v[first + i], fused);
            d1[i + 1]        = 0.0;
          }
          else {
            const double fact {d[i] / d1[i + 1]};
            d[i] = d1[i + 1];
            double temp       {d[i + 1]};
            d[i + 1]         = minus_product(d2[i], fact, temp, fused);
            d1[i + 1]        = d2[i + 1]; // i < noequ − 1 here: QUADPACK's test of i ≠ noequ − 1 always holds
            d2[i + 1]        = -fact * d1[i + 1];
            d2[i]            = temp;
            temp             = v[first + i];
            v[first + i]     = v[first + i + 1];
            v[first + i + 1] = minus_product(temp, fact, v[first + i + 1], fused);
          }
        }
        v[first + noequ]    /= d[noequ];
        v[first + noequ - 1] = minus_product(v[first + noequ - 1], d2[noequ - 1], v[first + noequ], fused) / d[noequ - 1];
        for (std::size_t i {noequ - 1}; i-- > 0;) {
          v[first + i] = minus_product(minus_product(v[first + i], d2[i], v[first + i + 1], fused), d1[i + 1], v[first + i + 2], fused) / d[i];
        }
        return;
      }
      double an {cosines ? 4.0 : 3.0};
      for (std::size_t i {first}; i < first + 10; ++i) {
        const double an2   {an * an};
        const double inner {cosines ? product_minus(2.0 * (par22 - an2 - an2), v[i - 1], ac, fused)
                                    : numpy_muladd(2.0 * (par22 - an2 - an2), v[i - 1], as, fused)};
        const double outer {numpy_muladd(an2 - 4.0, inner, cosines ? as : ac, fused)};
        v[i] = minus_product(outer, par2 * (an + 1.0) * (an + 2.0), v[i - 2], fused) / (par2 * (an - 1.0) * (an - 2.0));
        an   = an + 2.0;
      }
    }

    //! \brief The integral of `f(x) cos(ωx)` (\p integr 1) or `f(x) sin(ωx)` (2) over [a, b] (`dqc25f`):
    //!        Clenshaw–Curtis with the moments of the level \p nrmom (computed once and kept in \p moments) where
    //!        |ω (b − a) / 2| > 2, the 15-point rule of the product elsewhere.
    template <typename F>
    [[nodiscard]] weighted_estimate oscillatory_clenshaw_curtis(F&                   f,
                                                                double               a,
                                                                double               b,
                                                                double               omega,
                                                                int                  integr,
                                                                int                  nrmom,
                                                                int                  ksave,
                                                                oscillation_moments& moments,
                                                                bool                 fused)
    {
      const double centr  {0.5 * (b + a)};
      const double hlgth  {0.5 * (b - a)};
      const double parint {omega * hlgth};
      if (std::abs(parint) <= 2.0) {
        const auto w = [omega, integr](double x) {
                         const double omx {omega * x};
                         return integr == 1 ? std::cos(omx) : std::sin(omx);
                       };
        const kronrod_estimate r {kronrod15_weighted(f, w, a, b, fused)};
        return {r.result, r.abserr, 15, r.resabs, r.resasc};
      }
      const double conc {hlgth * std::cos(centr * omega)};
      const double cons {hlgth * std::sin(centr * omega)};
      const int    maxp1 {moments.maxp1};
      auto&        chebmo = moments.chebmo;
      const auto   at = [maxp1](int m, int j) { return static_cast<std::size_t>(m) + (static_cast<std::size_t>(maxp1) * static_cast<std::size_t>(j)); };
      int          m {0};
      if ((nrmom >= moments.momcom) && (ksave != 1)) {
        m = moments.momcom;
        const double           par2   {parint * parint};
        const double           par22  {par2 + 2.0};
        const double           sinpar {std::sin(parint)};
        const double           cospar {std::cos(parint)};
        std::array<double, 28> v      {};
        v[0] = 2.0 * sinpar / parint;
        v[1] = numpy_muladd(8.0, cospar, (par2 + par2 - 8.0) * sinpar / parint, fused) / par2;
        v[2] = numpy_muladd(32.0 * (par2 - 12.0), cospar, (2.0 * numpy_muladd(par2 - 80.0, par2, 192.0, fused) * sinpar) / parint, fused)
               / (par2 * par2);
        oscillation_moment_level(v, 3, parint, par2, par22, 8.0 * cospar, 24.0 * parint * sinpar, sinpar, cospar, fused);
        for (int j {0}; j < 13; ++j) {
          chebmo[at(moments.momcom, 2 * j)] = v[static_cast<std::size_t>(j)];
        }
        v[0] = 2.0 * minus_product(sinpar, parint, cospar, fused) / par2;
        v[1] = ((18.0 - 48.0 / par2) * sinpar / par2) + ((-2.0 + 48.0 / par2) * cospar / parint);
        oscillation_moment_level(v, 2, parint, par2, par22, -24.0 * parint * cospar, -8.0 * sinpar, sinpar, cospar, fused);
        for (int j {0}; j < 12; ++j) {
          chebmo[at(m, (2 * j) + 1)] = v[static_cast<std::size_t>(j)];
        }
      }
      if (nrmom < moments.momcom) {
        m = nrmom;
      }
      if ((moments.momcom < (maxp1 - 1)) && (nrmom >= moments.momcom)) {
        moments.momcom += 1;
      }
      const auto&            x = clenshaw_curtis_x;
      std::array<double, 25> fval {};
      fval[0]  = 0.5 * f(centr + hlgth);
      fval[12] = f(centr);
      fval[24] = 0.5 * f(centr - hlgth);
      for (std::size_t i {1}; i < 12; ++i) {
        fval[i]      = f(numpy_muladd(hlgth, x[i - 1], centr, fused));
        fval[24 - i] = f(minus_product(centr, hlgth, x[i - 1], fused));
      }
      std::array<double, 13> cheb12 {};
      std::array<double, 25> cheb24 {};
      chebyshev_series(fval, cheb12, cheb24, fused);
      double resc12                 {cheb12[12] * chebmo[at(m, 12)]};
      double ress12                 {0.0};
      for (int k {10}; k >= 0; k -= 2) {
        resc12 = numpy_muladd(cheb12[static_cast<std::size_t>(k)], chebmo[at(m, k)], resc12, fused);
        ress12 = numpy_muladd(cheb12[static_cast<std::size_t>(k) + 1], chebmo[at(m, k + 1)], ress12, fused);
      }
      double resc24 {cheb24[24] * chebmo[at(m, 24)]};
      double ress24 {0.0};
      double resabs {std::abs(cheb24[24])};
      for (int k {22}; k >= 0; k -= 2) {
        resc24 = numpy_muladd(cheb24[static_cast<std::size_t>(k)], chebmo[at(m, k)], resc24, fused);
        ress24 = numpy_muladd(cheb24[static_cast<std::size_t>(k) + 1], chebmo[at(m, k + 1)], ress24, fused);
        resabs = resabs + std::abs(cheb24[static_cast<std::size_t>(k)]) + std::abs(cheb24[static_cast<std::size_t>(k) + 1]);
      }
      const double estc {std::abs(resc24 - resc12)};
      const double ests {std::abs(ress24 - ress12)};
      resabs = resabs * std::abs(hlgth);
      if (integr != 2) {
        return {products_difference(conc, resc24, cons, ress24, fused), std::abs(conc * estc) + std::abs(cons * ests), 25, resabs,
                quadrature_overflow};
      }
      return {products_sum(conc, ress24, cons, resc24, fused), std::abs(conc * ests) + std::abs(cons * estc), 25, resabs, quadrature_overflow};
    }
  } // namespace detail

  /*!
   * \brief The integral of \p f over the finite interval [\p a, \p b] by QUADPACK's `qagse`: the 21-point
   *        Gauss–Kronrod rule, the interval of largest error bisected, Wynn's ε-algorithm on the sums.
   */
  template <typename F>
  [[nodiscard]] quadrature_result quadrature_finite(F                          f,
                                                    double                     a,
                                                    double                     b,
                                                    const quadrature_options&  options = {})
  {
    const int         limit {options.limit};
    quadrature_result out   {detail::quadrature_lists(options)};
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      return out;
    }
    out.status    = 0;
    out.starts[0] = a;
    out.ends[0]   = b;
    if (!detail::quadrature_tolerances_valid(options.absolute_tolerance, options.relative_tolerance)) {
      out.status = 6;
      return out;
    }
    const bool fused {options.fused};
    auto       rule = [&](double lower, double upper) { return detail::kronrod21(f, lower, upper, fused); };
    detail::bisect_and_extrapolate(rule, a, b, options.absolute_tolerance, options.relative_tolerance, limit, true, out);
    out.evaluations = (42 * out.intervals) - 21;
    return out;
  }

  /*!
   * \brief The integral of \p f over [\p bound, ∞) (\p inf 1), (−∞, \p bound] (−1) or the line (2) by QUADPACK's
   *        `qagie`: the range mapped onto (0, 1] by `x = bound ± (1 − t) / t`, the 15-point rule there.
   */
  template <typename F>
  [[nodiscard]] quadrature_result quadrature_infinite(F                          f,
                                                      double                     bound,
                                                      int                        inf,
                                                      const quadrature_options&  options = {})
  {
    const int         limit {options.limit};
    quadrature_result out   {detail::quadrature_lists(options)};
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      return out;
    }
    out.status    = 0;
    out.starts[0] = 0.0;
    out.ends[0]   = 1.0;
    if (!detail::quadrature_tolerances_valid(options.absolute_tolerance, options.relative_tolerance)) {
      out.status = 6;
      return out;
    }
    const double boun {inf == 2 ? 0.0 : bound};
    const bool   fused {options.fused};
    auto         rule = [&](double lower, double upper) { return detail::kronrod15_infinite(f, boun, inf, lower, upper, fused); };
    detail::bisect_and_extrapolate(rule, 0.0, 1.0, options.absolute_tolerance, options.relative_tolerance, limit, false, out);
    out.evaluations = (30 * out.intervals) - 15;
    if (inf == 2) {
      out.evaluations *= 2;
    }
    return out;
  }

  /*!
   * \brief The integral of \p f over [\p a, \p b] with the break points \p breaks inside it by QUADPACK's `qagpe`:
   *        each piece by the 21-point rule first, then the bisections of `qagse`, the pieces' levels standing for
   *        `qagse`'s small intervals. \p breaks as `scipy.integrate.quad` passes them: the interior points, sorted
   *        here; `npts2` = their count plus 2.
   */
  template <typename F>
  [[nodiscard]] quadrature_result quadrature_breakpoints(F                           f,
                                                         double                      a,
                                                         double                      b,
                                                         const std::vector<double>&  breaks,
                                                         const quadrature_options&   options = {})
  {
    const int         limit {options.limit};
    const int         npts2 {static_cast<int>(breaks.size()) + 2};
    quadrature_result out   {detail::quadrature_lists(options)};
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      return out;
    }
    const auto at = [](int i) { return static_cast<std::size_t>(i); };
    out.points.assign(at(npts2), 0.0);
    out.levels.assign(out.starts.size(), 0);
    out.initial_estimates.assign(at(npts2), 0);
    auto&        alist = out.starts;
    auto&        blist = out.ends;
    auto&        rlist = out.values;
    auto&        elist = out.errors;
    auto&        iord  = out.order;
    auto&        pts   = out.points;
    auto&        level = out.levels;
    auto&        ndin  = out.initial_estimates;
    double&      result {out.value};
    double&      abserr {out.error};
    int&         ier    {out.status};
    int&         last   {out.intervals};
    int&         neval  {out.evaluations};
    const double epsabs {options.absolute_tolerance};
    const double epsrel {options.relative_tolerance};
    alist[0]       = a;
    blist[0]       = b;
    const int npts {npts2 - 2};
    if ((limit <= npts) || !detail::quadrature_tolerances_valid(epsabs, epsrel)) { // npts2 ≥ 2: the ends
      return out;
    }
    ier = 0;
    const double sign {a > b ? -1.0 : 1.0};
    pts[0]          = std::fmin(a, b);
    for (int i {0}; i < npts; ++i) {
      pts[at(i + 1)] = breaks[at(i)];
    }
    pts[at(npts + 1)] = std::fmax(a, b);
    const int nint {npts + 1};
    detail::quadrature_room(out, nint, limit, level);
    double    a1   {pts[0]};
    if (npts != 0) {
      for (int i {0}; i < nint; ++i) {
        for (int j {i + 1}; j < nint + 1; ++j) {
          if (pts[at(i)] <= pts[at(j)]) {
            continue;
          }
          std::swap(pts[at(i)], pts[at(j)]);
        }
      }
      if ((pts[0] != std::fmin(a, b)) || (pts[at(nint)] != std::fmax(a, b))) {
        ier = 6;
        return out;
      }
    }
    const bool fused  {options.fused};
    double     resabs {0.0};
    for (int i {0}; i < nint; ++i) {
      const double                   b1    {pts[at(i + 1)]};
      const detail::kronrod_estimate piece {detail::kronrod21(f, a1, b1, fused)};
      abserr      = abserr + piece.abserr;
      result      = result + piece.result;
      ndin[at(i)] = 0;
      if ((piece.abserr == piece.resasc) && (piece.abserr != 0.0)) {
        ndin[at(i)] = 1;
      }
      resabs       = resabs + piece.resabs;
      level[at(i)] = 0;
      elist[at(i)] = piece.abserr;
      alist[at(i)] = a1;
      blist[at(i)] = b1;
      rlist[at(i)] = piece.result;
      iord[at(i)]  = i;
      a1           = b1;
    }
    double errsum {0.0};
    for (int i {0}; i < nint; ++i) {
      if (ndin[at(i)] == 1) {
        elist[at(i)] = abserr;
      }
      errsum = errsum + elist[at(i)];
    }
    last  = nint;
    neval = 21 * nint;
    const double dres   {std::abs(result)};
    double       errbnd {std::fmax(epsabs, epsrel * dres)};
    if ((abserr <= 100.0 * detail::quadrature_epsilon * resabs) && (abserr > errbnd)) {
      ier = 2;
    }
    if (nint != 1) {
      int k {0};
      for (int i {0}; i < npts; ++i) {
        int ind1 {iord[at(i)]};
        for (int j {i + 1}; j < nint; ++j) {
          const int ind2 {iord[at(j)]};
          if (elist[at(ind1)] > elist[at(ind2)]) {
            continue;
          }
          ind1 = ind2;
          k    = j;
        }
        if (ind1 == iord[at(i)]) {
          continue;
        }
        iord[at(k)] = iord[at(i)];
        iord[at(i)] = ind1;
      }
      if (limit < npts2) {
        ier = 1;
      }
    }
    const auto finish = [&] {
                          ier    = detail::reported_status(ier);
                          result = result * sign;
                          return out;
                        };
    if ((ier != 0) || (abserr <= errbnd)) {
      return finish();
    }
    detail::epsilon_table table;
    table.epstab[0] = result;
    int    maxerr    {iord[0]};
    double errmax    {elist[at(maxerr)]};
    double area      {result};
    int    nrmax     {0};
    int    ktmin     {0};
    bool   extrap    {false};
    bool   noext     {false};
    double erlarg    {errsum};
    double ertest    {errbnd};
    int    levmax    {1};
    int    iroff1    {0};
    int    iroff2    {0};
    int    iroff3    {0};
    int    ierror    {0};
    double correc    {0.0};
    abserr = detail::quadrature_overflow;
    const int ksgn   {dres >= (1.0 - 50 * detail::quadrature_epsilon) * resabs ? 1 : -1};
    int       L      {npts2 - 1};
    bool      summed {false};
    for (; L < limit; ++L) { // not entered for one piece and a limit of 1: qagpe checks the limit for several
      last = L + 1;
      detail::quadrature_room(out, last, limit, level);
      const int                      levcur {level[at(maxerr)] + 1};
      const double                   lower  {alist[at(maxerr)]};
      const double                   b1     {0.5 * (alist[at(maxerr)] + blist[at(maxerr)])};
      const double                   a2     {b1};
      const double                   b2     {blist[at(maxerr)]};
      const double                   erlast {errmax};
      const detail::kronrod_estimate left   {detail::kronrod21(f, lower, b1, fused)};
      const detail::kronrod_estimate right  {detail::kronrod21(f, a2, b2, fused)};
      neval += 42;
      const double area1                    {left.result};
      const double area2                    {right.result};
      const double error1                   {left.abserr};
      const double error2                   {right.abserr};
      const double area12                   {area1 + area2};
      const double error12                  {error1 + error2};
      errsum = errsum + error12 - errmax;
      area   = area + area12 - rlist[at(maxerr)];
      if ((left.resasc != error1) && (right.resasc != error2)) {
        if (!((std::abs(rlist[at(maxerr)] - area12) > 1.0e-5 * std::abs(area12)) || (error12 < 0.99 * errmax))) {
          if (extrap) {
            ++iroff2;
          }
          else {
            ++iroff1;
          }
        }
        if ((L > 9) && (error12 > errmax)) {
          ++iroff3;
        }
      }
      level[at(maxerr)] = levcur;
      level[at(L)]      = levcur;
      rlist[at(maxerr)] = area1;
      rlist[at(L)]      = area2;
      errbnd            = std::fmax(epsabs, epsrel * std::abs(area));
      if (((iroff1 + iroff2) >= 10) || (iroff3 >= 20)) {
        ier = 2;
      }
      if (iroff2 >= 5) {
        ierror = 3;
      }
      if (last == limit) {
        ier = 1;
      }
      if (std::fmax(std::abs(lower), std::abs(b2)) <= (1.0 + 100.0 * detail::quadrature_epsilon) * (std::abs(a2) + 1000.0 * detail::quadrature_underflow)) {
        ier = 4;
      }
      if (!(error2 > error1)) {
        alist[at(L)]      = a2;
        blist[at(maxerr)] = b1;
        blist[at(L)]      = b2;
        elist[at(maxerr)] = error1;
        elist[at(L)]      = error2;
      }
      else {
        alist[at(maxerr)] = a2;
        alist[at(L)]      = lower;
        blist[at(L)]      = b1;
        rlist[at(maxerr)] = area2;
        rlist[at(L)]      = area1;
        elist[at(maxerr)] = error2;
        elist[at(L)]      = error1;
      }
      detail::sort_errors(limit, last, maxerr, errmax, elist.data(), iord, nrmax);
      if (errsum <= errbnd) {
        summed = true;
        break;
      }
      if (ier != 0) {
        break;
      }
      if (noext) {
        continue;
      }
      erlarg = erlarg - erlast;
      if (levcur + 1 <= levmax) {
        erlarg = erlarg + error12;
      }
      if (!extrap) {
        if (level[at(maxerr)] + 1 <= levmax) {
          continue;
        }
        extrap = true;
        nrmax  = 1;
      }
      if ((ierror != 3) && !(erlarg <= ertest)) {
        const int jupbnd  {last > 2 + (limit / 2) ? limit + 3 - last : last};
        bool      shallow {false};
        for (int k {nrmax}; k < jupbnd; ++k) {
          maxerr = iord[at(nrmax)];
          errmax = elist[at(maxerr)];
          if (level[at(maxerr)] + 1 <= levmax) {
            shallow = true;
            break;
          }
          ++nrmax;
        }
        if (shallow) {
          continue;
        }
      }
      table.n                  += 1;
      table.epstab[at(table.n)] = area;
      if (table.n > 1) {
        double reseps {0.0};
        double abseps {0.0};
        detail::extrapolate(table, reseps, abseps);
        ++ktmin;
        if ((ktmin > 5) && (abserr < 1.0e-3 * errsum)) {
          ier = 5;
        }
        if (!(abseps >= abserr)) {
          ktmin  = 0;
          abserr = abseps;
          result = reseps;
          correc = erlarg;
          ertest = std::fmax(epsabs, epsrel * std::abs(reseps));
          if (abserr < ertest) {
            break;
          }
        }
        if (table.n == 0) {
          noext = true;
        }
        if (ier >= 5) {
          break;
        }
      }
      maxerr  = iord[0];
      errmax  = elist[at(maxerr)];
      nrmax   = 0;
      extrap  = false;
      levmax += 1;
      erlarg  = errsum;
    }
    if (!summed) {
      if (abserr == detail::quadrature_overflow) {
        summed = true;
      }
      else if ((ier + ierror) != 0) {
        if (ierror == 3) {
          abserr = abserr + correc;
        }
        if (ier == 0) {
          ier = 3;
        }
        if ((result != 0.0) && (area != 0.0)) {
          summed = abserr / std::abs(result) > errsum / std::abs(area);
        }
        else if (abserr > errsum) {
          summed = true;
        }
        else if (area == 0.0) {
          return finish();
        }
      }
      if (!summed) {
        if (!((ksgn == -1) && (std::fmax(std::abs(result), std::abs(area)) <= resabs * 0.01))) {
          if ((0.01 > result / area) || (result / area > 100.0) || (errsum > std::abs(area))) {
            ier = 6;
          }
        }
        return finish();
      }
    }
    result = 0.0;
    for (int k {0}; k < last; ++k) { // last, not L + 1: with the loop not entered, L is already past the pieces
      result = result + rlist[at(k)];
    }
    abserr = errsum;
    return finish();
  }

  /*!
   * \brief The Cauchy principal value of ∫ f(x) / (x − c) over [\p a, \p b] by QUADPACK's `qawce`: Clenshaw–Curtis's
   *        modified rule on the subintervals about c, the 15-point rule elsewhere, the interval of largest error
   *        bisected (at the middle, or about c), no extrapolation.
   */
  template <typename F>
  [[nodiscard]] quadrature_result quadrature_cauchy(F                          f,
                                                    double                     a,
                                                    double                     b,
                                                    double                     c,
                                                    const quadrature_options&  options = {})
  {
    const int         limit {options.limit};
    quadrature_result out   {detail::quadrature_lists(options)};
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      return out;
    }
    const auto   at = [](int i) { return static_cast<std::size_t>(i); };
    auto&        alist = out.starts;
    auto&        blist = out.ends;
    auto&        rlist = out.values;
    auto&        elist = out.errors;
    auto&        iord  = out.order;
    double&      result {out.value};
    double&      abserr {out.error};
    int&         ier    {out.status};
    int&         last   {out.intervals};
    int&         neval  {out.evaluations};
    const double epsabs {options.absolute_tolerance};
    const double epsrel {options.relative_tolerance};
    const bool   fused  {options.fused};
    alist[0] = a;
    blist[0] = b;
    if ((c == a) || (c == b) || !detail::quadrature_tolerances_valid(epsabs, epsrel)) {
      return out;
    }
    ier = 0;
    const double aa    {a > b ? b : a};
    const double bb    {a > b ? a : b};
    int          krule {1};
    const auto   whole {detail::cauchy_clenshaw_curtis(f, aa, bb, c, krule, neval, fused)};
    result   = whole[0];
    abserr   = whole[1];
    last     = 1;
    rlist[0] = result;
    elist[0] = abserr;
    iord[0]  = 0;
    double errbnd {std::fmax(epsabs, epsrel * std::abs(result))};
    if (limit == 1) {
      ier = 1;
    }
    if ((abserr < std::fmin(0.01 * std::abs(result), errbnd)) || (ier == 1)) {
      if (aa == b) {
        result = -result;
      }
      return out;
    }
    alist[0] = aa;
    blist[0] = bb;
    double errmax {abserr};
    int    maxerr {0};
    double area   {result};
    double errsum {abserr};
    int    nrmax  {0};
    int    iroff1 {0};
    int    iroff2 {0};
    int    L      {1};
    for (;; ++L) { // L < limit: the last subinterval allowed sets ier, which ends the loop
      last = L + 1;
      detail::quadrature_room(out, last, limit);
      const double a1 {alist[at(maxerr)]};
      double       b1 {0.5 * (alist[at(maxerr)] + blist[at(maxerr)])};
      const double b2 {blist[at(maxerr)]};
      if ((c <= b1) && (c > a1)) {
        b1 = 0.5 * (c + b2);
      }
      if ((c > b1) && (c < b2)) {
        b1 = 0.5 * (a1 + c);
      }
      const double a2      {b1};
      krule = 2;
      int        nev       {0};
      const auto left      {detail::cauchy_clenshaw_curtis(f, a1, b1, c, krule, nev, fused)};
      neval += nev;
      const auto right     {detail::cauchy_clenshaw_curtis(f, a2, b2, c, krule, nev, fused)};
      neval += nev;
      const double area1   {left[0]};
      const double error1  {left[1]};
      const double area2   {right[0]};
      const double error2  {right[1]};
      const double area12  {area1 + area2};
      const double error12 {error1 + error2};
      errsum = errsum + error12 - errmax;
      area   = area + area12 - rlist[at(maxerr)];
      if ((std::abs(rlist[at(maxerr)] - area12) < (1.0e-5 * std::abs(area12))) && (error12 >= 0.99 * errmax) && (krule == 0)) {
        ++iroff1;
      }
      if ((L > 9) && (error12 > errmax) && (krule == 0)) {
        ++iroff2;
      }
      rlist[at(maxerr)] = area1;
      rlist[at(L)]      = area2;
      errbnd            = std::fmax(epsabs, epsrel * std::abs(area));
      if (!(errsum <= errbnd)) {
        if ((iroff1 >= 6) && (iroff2 > 20)) {
          ier = 2;
        }
        if (last == limit) {
          ier = 1;
        }
        if (std::fmax(std::abs(a1), std::abs(b2)) <= (1.0 + 100.0 * detail::quadrature_epsilon) * (std::abs(a2) + 1000.0 * detail::quadrature_underflow)) {
          ier = 3;
        }
      }
      if (!(error2 > error1)) {
        alist[at(L)]      = a2;
        blist[at(maxerr)] = b1;
        blist[at(L)]      = b2;
        elist[at(maxerr)] = error1;
        elist[at(L)]      = error2;
      }
      else {
        alist[at(maxerr)] = a2;
        alist[at(L)]      = a1;
        blist[at(L)]      = b1;
        rlist[at(maxerr)] = area2;
        rlist[at(L)]      = area1;
        elist[at(maxerr)] = error2;
        elist[at(L)]      = error1;
      }
      detail::sort_errors(limit, last, maxerr, errmax, elist.data(), iord, nrmax);
      if ((ier != 0) || (errsum <= errbnd)) {
        break;
      }
    }
    result = 0.0;
    for (int k {0}; k <= L; ++k) {
      result = result + rlist[at(k)];
    }
    abserr = errsum;
    if (aa == b) {
      result = -result;
    }
    return out;
  }

  /*!
   * \brief The integral of `f(x) (x − a)^α (b − x)^β`, times `log(x − a)` (\p integr 2), `log(b − x)` (3) or both
   *        (4), over [\p a, \p b] by QUADPACK's `qawse`: the modified Clenshaw–Curtis rule on the subintervals at the
   *        ends, the 15-point rule inside, bisection without extrapolation.
   */
  template <typename F>
  [[nodiscard]] quadrature_result quadrature_algebraic(F                          f,
                                                       double                     a,
                                                       double                     b,
                                                       double                     alfa,
                                                       double                     beta,
                                                       int                        integr,
                                                       const quadrature_options&  options = {})
  {
    const int         limit {options.limit};
    quadrature_result out   {detail::quadrature_lists(options)};
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      return out;
    }
    const auto   at = [](int i) { return static_cast<std::size_t>(i); };
    auto&        alist = out.starts;
    auto&        blist = out.ends;
    auto&        rlist = out.values;
    auto&        elist = out.errors;
    auto&        iord  = out.order;
    double&      result {out.value};
    double&      abserr {out.error};
    int&         ier    {out.status};
    int&         last   {out.intervals};
    int&         neval  {out.evaluations};
    const double epsabs {options.absolute_tolerance};
    const double epsrel {options.relative_tolerance};
    const bool   fused  {options.fused};
    if ((b <= a) || ((epsabs == 0.0) && (epsrel < std::fmax(50 * detail::quadrature_epsilon, 0.5e-28))) || (alfa <= -1.0) || (beta <= -1.0)
        || (integr < 1) || (integr > 4) || (limit < 2)) {
      return out;
    }
    ier = 0;
    const detail::jacobi_moments moments {detail::algebraic_moments(alfa, beta, integr, fused)};
    const auto                   rule = [&](double lower, double upper) {
                                          return detail::algebraic_clenshaw_curtis(f, a, b, lower, upper, alfa, beta, moments, integr, fused);
                                        };
    const double centre {0.5 * (b + a)};
    const auto   first  {rule(a, centre)};
    neval = static_cast<int>(first[3]);
    const auto second   {rule(centre, b)};
    last   = 2;
    neval += static_cast<int>(second[3]);
    double area1  {first[0]};
    double error1 {first[1]};
    double area2  {second[0]};
    double error2 {second[1]};
    result = area1 + area2;
    abserr = error1 + error2;
    double errbnd {std::fmax(epsabs, epsrel * std::abs(result))};
    if (!(error2 > error1)) {
      alist[0] = a;
      alist[1] = centre;
      blist[0] = centre;
      blist[1] = b;
      rlist[0] = area1;
      rlist[1] = area2;
      elist[0] = error1;
      elist[1] = error2;
    }
    else {
      alist[0] = centre;
      alist[1] = a;
      blist[0] = b;
      blist[1] = centre;
      rlist[0] = area2;
      rlist[1] = area1;
      elist[0] = error2;
      elist[1] = error1;
    }
    iord[0] = 0;
    iord[1] = 1;
    if (limit == 2) {
      ier = 1;
    }
    if ((abserr <= errbnd) || (ier == 1)) {
      return out;
    }
    double errmax {elist[0]};
    int    maxerr {0};
    int    nrmax  {0};
    double area   {result};
    double errsum {abserr};
    int    iroff1 {0};
    int    iroff2 {0};
    int    L      {2};
    for (;; ++L) { // L < limit: the last subinterval allowed sets ier, which ends the loop
      last = L + 1;
      detail::quadrature_room(out, last, limit);
      const double a1   {alist[at(maxerr)]};
      const double b1   {0.5 * (alist[at(maxerr)] + blist[at(maxerr)])};
      const double a2   {b1};
      const double b2   {blist[at(maxerr)]};
      const auto   left {rule(a1, b1)};
      neval += static_cast<int>(left[3]);
      const auto right  {rule(a2, b2)};
      neval += static_cast<int>(right[3]);
      area1  = left[0];
      error1 = left[1];
      area2  = right[0];
      error2 = right[1];
      const double area12  {area1 + area2};
      const double error12 {error1 + error2};
      errsum = errsum + error12 - errmax;
      area   = area + area12 - rlist[at(maxerr)];
      if (!((a == a1) || (b == b2))) {
        if ((left[2] != error1) && (right[2] != error2)) {
          if ((std::abs(rlist[at(maxerr)] - area12) < (1.0e-5 * std::abs(area12))) && (error12 >= (0.99 * errmax))) {
            ++iroff1;
          }
          if ((L > 9) && (error12 > errmax)) {
            ++iroff2;
          }
        }
      }
      rlist[at(maxerr)] = area1;
      rlist[at(L)]      = area2;
      errbnd            = std::fmax(epsabs, epsrel * std::abs(area));
      if (!(errsum <= errbnd)) {
        if (last == limit) {
          ier = 1;
        }
        if ((iroff1 >= 6) || (iroff2 >= 20)) {
          ier = 2;
        }
        if (std::fmax(std::abs(a1), std::abs(b2)) <= ((1.0 + 100.0 * detail::quadrature_epsilon) * (std::abs(a2) + 1.0e3 * detail::quadrature_underflow))) {
          ier = 3;
        }
      }
      if (!(error2 > error1)) {
        alist[at(L)]      = a2;
        blist[at(maxerr)] = b1;
        blist[at(L)]      = b2;
        elist[at(maxerr)] = error1;
        elist[at(L)]      = error2;
      }
      else {
        alist[at(maxerr)] = a2;
        alist[at(L)]      = a1;
        blist[at(L)]      = b1;
        rlist[at(maxerr)] = area2;
        rlist[at(L)]      = area1;
        elist[at(maxerr)] = error2;
        elist[at(L)]      = error1;
      }
      detail::sort_errors(limit, last, maxerr, errmax, elist.data(), iord, nrmax);
      if ((ier != 0) || (errsum <= errbnd)) {
        break;
      }
    }
    result = 0.0;
    for (int k {0}; k <= L; ++k) {
      result = result + rlist[at(k)];
    }
    abserr = errsum;
    return out;
  }

  //! \brief What an oscillatory quadrature adds to \ref quadrature_result, the levels of the subintervals' moments and
  //!        the moments themselves (`nnlog`, `momcom`, `chebmo`).
  struct oscillatory_result : quadrature_result
  {
    std::vector<int>    moment_levels; //!< Each subinterval's level of bisection (`nnlog`).
    int                 momcom {0};    //!< The levels whose moments are computed.
    std::vector<double> chebmo;        //!< The moments, `maxp1` per level (`chebmo[m + maxp1 · j]`).
  };

  /*!
   * \brief The integral of `f(x) cos(ωx)` (\p integr 1) or `f(x) sin(ωx)` (2) over [\p a, \p b] by QUADPACK's
   *        `qawoe`: Clenshaw–Curtis with modified moments on the subintervals where ω makes them oscillate, the
   *        15-point rule elsewhere, bisection and Wynn's ε-algorithm. \p icall 2 reuses the moments of \p previous
   *        (`wopts`); \p maxp1 bounds their levels.
   */
  template <typename F>
  [[nodiscard]] oscillatory_result quadrature_oscillatory(F                           f,
                                                          double                      a,
                                                          double                      b,
                                                          double                      omega,
                                                          int                         integr,
                                                          int                         icall,
                                                          int                         maxp1,
                                                          const quadrature_options&   options     = {},
                                                          const oscillatory_result *  previous    = nullptr)
  {
    const int          limit {options.limit};
    oscillatory_result out;
    static_cast<quadrature_result&>(out) = detail::quadrature_lists(options);
    out.moment_levels.assign(out.starts.size(), 0);
    detail::oscillation_moments moments;
    moments.maxp1 = maxp1;
    moments.chebmo.assign(static_cast<std::size_t>(std::max(maxp1, 1)) * 25, 0.0);
    // the moments given index the table: a count of levels past it, or another table's size, is refused
    const bool usable {previous == nullptr
                       || ((previous->momcom >= 0) && (previous->momcom < maxp1) && (previous->chebmo.size() == moments.chebmo.size()))};
    if (usable && previous != nullptr) {
      moments.momcom = previous->momcom;
      moments.chebmo = previous->chebmo;
    }
    const auto finish = [&]() -> oscillatory_result {
                          out.momcom = moments.momcom;
                          out.chebmo = std::move(moments.chebmo);
                          return std::move(out);
                        };
    out.status = 6;
    if (limit < 1) {
      out.starts.clear();
      out.ends.clear();
      out.values.clear();
      out.errors.clear();
      out.order.clear();
      out.moment_levels.clear();
      return finish();
    }
    const auto   at = [](int i) { return static_cast<std::size_t>(i); };
    auto&        alist = out.starts;
    auto&        blist = out.ends;
    auto&        rlist = out.values;
    auto&        elist = out.errors;
    auto&        iord  = out.order;
    auto&        nnlog = out.moment_levels;
    double&      result {out.value};
    double&      abserr {out.error};
    int&         ier    {out.status};
    int&         last   {out.intervals};
    int&         neval  {out.evaluations};
    const double epsabs {options.absolute_tolerance};
    const double epsrel {options.relative_tolerance};
    const bool   fused  {options.fused};
    alist[0] = a;
    blist[0] = b;
    if (((integr != 1) && (integr != 2)) || !detail::quadrature_tolerances_valid(epsabs, epsrel) || (icall < 1) || (maxp1 < 1) || !usable) {
      return finish();
    }
    ier = 0;
    const double domega {std::abs(omega)};
    if (icall < 2) {
      moments.momcom = 0;
    }
    const auto negated = [&] {
                           if ((integr == 2) && (omega < 0.0)) {
                             result = -result;
                           }
                         };
    const detail::weighted_estimate whole {detail::oscillatory_clenshaw_curtis(f, a, b, domega, integr, 0, 0, moments, fused)};
    result = whole.result;
    abserr = whole.abserr;
    neval  = whole.neval;
    const double defabs {whole.resabs};
    const double dres   {std::abs(result)};
    double       errbnd {std::fmax(epsabs, epsrel * dres)};
    rlist[0] = result;
    elist[0] = abserr;
    iord[0]  = 0;
    if ((abserr <= 100.0 * detail::quadrature_epsilon * defabs) && (abserr > errbnd)) {
      ier = 2;
    }
    if (limit == 1) {
      ier = 1;
    }
    if ((ier != 0) || (abserr <= errbnd)) {
      negated();
      return finish();
    }
    double errmax                {abserr};
    int    maxerr                {0};
    double area                  {result};
    double errsum                {abserr};
    abserr = detail::quadrature_overflow;
    int                   nrmax  {0};
    bool                  extrap {false};
    bool                  noext  {false};
    int                   ierror {0};
    int                   iroff1 {0};
    int                   iroff2 {0};
    int                   iroff3 {0};
    int                   ktmin  {0};
    double                small  {std::abs(b - a) * 0.75};
    bool                  extall {false};
    double                correc {0.0};
    double                erlarg {0.0};
    double                ertest {0.0};
    detail::epsilon_table table;
    table.n = -1;
    if ((0.5 * std::abs(b - a) * domega) <= 2.0) {
      table.n         = 0;
      extall          = true;
      table.epstab[0] = result;
    }
    else if ((0.25 * std::abs(b - a) * domega) <= 2.0) {
      extall = true;
    }
    const int ksgn   {dres >= (1.0 - 50.0 * detail::quadrature_epsilon) * defabs ? 1 : -1};
    int       L      {1};
    bool      summed {false};
    for (;; ++L) { // L < limit: the last subinterval allowed sets ier, which ends the loop
      last = L + 1;
      detail::quadrature_room(out, last, limit, nnlog);
      const int                       nrmom  {nnlog[at(maxerr)] + 1};
      const double                    a1     {alist[at(maxerr)]};
      const double                    b1     {0.5 * (alist[at(maxerr)] + blist[at(maxerr)])};
      const double                    a2     {b1};
      const double                    b2     {blist[at(maxerr)]};
      const double                    erlast {errmax};
      const detail::weighted_estimate left   {detail::oscillatory_clenshaw_curtis(f, a1, b1, domega, integr, nrmom, 0, moments, fused)};
      neval += left.neval;
      const detail::weighted_estimate right  {detail::oscillatory_clenshaw_curtis(f, a2, b2, domega, integr, nrmom, 1, moments, fused)};
      neval += right.neval;
      const double area1                     {left.result};
      const double error1                    {left.abserr};
      const double area2                     {right.result};
      const double error2                    {right.abserr};
      const double area12                    {area1 + area2};
      const double error12                   {error1 + error2};
      errsum = errsum + error12 - errmax;
      area   = area + area12 - rlist[at(maxerr)];
      if ((left.resasc != error1) && (right.resasc != error2)) {
        if (!((std::abs(rlist[at(maxerr)] - area12) > 1.0e-5 * std::abs(area12)) || (error12 < 0.99 * errmax))) {
          if (extrap) {
            ++iroff2;
          }
          else {
            ++iroff1;
          }
        }
        if ((L > 9) && (error12 > errmax)) {
          ++iroff3;
        }
      }
      rlist[at(maxerr)] = area1;
      rlist[at(L)]      = area2;
      nnlog[at(maxerr)] = nrmom;
      nnlog[at(L)]      = nrmom;
      errbnd            = std::fmax(epsabs, epsrel * std::abs(area));
      if ((iroff1 + iroff2 >= 10) || iroff3 >= 20) {
        ier = 2;
      }
      if (iroff2 >= 5) {
        ierror = 3;
      }
      if (last == limit) {
        ier = 1;
      }
      if (std::fmax(std::abs(a1), std::abs(b2)) <= (1.0 + 100.0 * detail::quadrature_epsilon) * (std::abs(a2) + 1.0e3 * detail::quadrature_epsilon)) {
        ier = 4;
      }
      if (!(error2 > error1)) {
        alist[at(L)]      = a2;
        blist[at(maxerr)] = b1;
        blist[at(L)]      = b2;
        elist[at(maxerr)] = error1;
        elist[at(L)]      = error2;
      }
      else {
        alist[at(maxerr)] = a2;
        alist[at(L)]      = a1;
        blist[at(L)]      = b1;
        rlist[at(maxerr)] = area2;
        rlist[at(L)]      = area1;
        elist[at(maxerr)] = error2;
        elist[at(L)]      = error1;
      }
      detail::sort_errors(limit, last, maxerr, errmax, elist.data(), iord, nrmax);
      if (errsum <= errbnd) {
        summed = true;
        break;
      }
      if (ier != 0) {
        break;
      }
      if ((L == 1) && extall) {
        // LINE120, then LINE130
        small                     = small * 0.5;
        table.n                  += 1;
        table.epstab[at(table.n)] = area;
        ertest                    = errbnd;
        erlarg                    = errsum;
        continue;
      }
      if (noext) {
        continue;
      }
      bool to_extrapolation {false}; // LINE70
      if (extall) {
        erlarg = erlarg - erlast;
        if (std::abs(b1 - a1) > small) {
          erlarg = erlarg + error12;
        }
        to_extrapolation = extrap;
      }
      if (!to_extrapolation) {
        // LINE50
        const double width {std::abs(blist[at(maxerr)] - alist[at(maxerr)])};
        if (width > small) {
          continue;
        }
        if (!extall) {
          small = small * 0.5;
          if (0.25 * width * domega > 2.0) {
            continue;
          }
          extall = true;
          ertest = errbnd; // LINE130
          erlarg = errsum;
          continue;
        }
        extrap = true;
        nrmax  = 1;
      }
      // LINE70
      if ((ierror != 3) && !(erlarg <= ertest)) {
        const int jupbnd {last > 2 + (limit / 2) ? limit + 3 - last : last};
        bool      large  {false};
        for (int k {nrmax}; k < jupbnd; ++k) {
          maxerr = iord[at(nrmax)];
          errmax = elist[at(maxerr)];
          if (std::abs(blist[at(maxerr)] - alist[at(maxerr)]) > small) {
            large = true;
            break;
          }
          ++nrmax;
        }
        if (large) {
          continue;
        }
      }
      // LINE90
      table.n                  += 1;
      table.epstab[at(table.n)] = area;
      if (table.n >= 2) {
        double reseps {0.0};
        double abseps {0.0};
        detail::extrapolate(table, reseps, abseps);
        ++ktmin;
        if ((ktmin > 5) && (abserr < 1.0e-3 * errsum)) {
          ier = 5;
        }
        if (!(abseps >= abserr)) {
          ktmin  = 0;
          abserr = abseps;
          result = reseps;
          correc = erlarg;
          ertest = std::fmax(epsabs, epsrel * std::abs(reseps));
          if (abserr <= ertest) {
            break;
          }
        }
        if (table.n == 0) {
          noext = true;
        }
        if (ier == 5) {
          break;
        }
      }
      // LINE110
      maxerr = iord[0];
      errmax = elist[at(maxerr)];
      nrmax  = 0;
      extrap = false;
      small  = small * 0.5;
      erlarg = errsum;
    }
    const auto decremented = [&] {
                               ier = detail::reported_status(ier);
                               negated();
                               return finish();
                             };
    if (!summed) {
      // QUADPACK also sums where nres is 0; but abserr leaves the overflow only by an extrapolation, which counts in nres
      if (abserr == detail::quadrature_overflow) {
        summed = true;
      }
      else if ((ier + ierror) != 0) {
        if (ierror == 3) {
          abserr = abserr + correc;
        }
        if (ier == 0) {
          ier = 3;
        }
        if ((result != 0.0) && (area != 0.0)) {
          summed = (abserr / std::abs(result)) > errsum / std::abs(area);
        }
        else if (abserr > errsum) {
          summed = true;
        }
        else if (area == 0.0) {
          return decremented();
        }
      }
      if (!summed) {
        if (!((ksgn == -1) && (std::fmax(std::abs(result), std::abs(area)) <= defabs * 0.01))) {
          if ((0.01 > result / area) || (result / area > 100.0) || (errsum >= std::abs(area))) {
            ier = 6;
          }
        }
        return decremented();
      }
    }
    result = 0.0;
    for (int k {0}; k <= L; ++k) {
      result = result + rlist[at(k)];
    }
    abserr = errsum;
    return decremented();
  }

  //! \brief What a Fourier integral over a half-line adds to \ref quadrature_result, each cycle's integral, error and
  //!        status (`rslst`, `erlst`, `ierlst`) and the cycles taken (`lst`).
  struct fourier_result : quadrature_result
  {
    std::vector<double> cycle_values; //!< `rslst`, `limlst` of them.
    std::vector<double> cycle_errors; //!< `erlst`.
    std::vector<int>    cycle_status; //!< `ierlst`.
    int                 cycles {0};   //!< `lst`.
  };

  /*!
   * \brief The integral of `f(x) cos(ωx)` (\p integr 1) or `f(x) sin(ωx)` (2) over [\p a, ∞) by QUADPACK's `qawfe`:
   *        `qawoe` over cycles of (2⌊|ω|⌋ + 1) π / |ω|, their sums extrapolated by Wynn's ε-algorithm; at most
   *        \p limlst cycles, \p limit subintervals and \p maxp1 moment levels in each. Only the absolute tolerance
   *        counts. For ω = 0, `qagie` over [\p a, ∞) (as SciPy since its #26809: 1.18 took 0 for the bound).
   */
  template <typename F>
  [[nodiscard]] fourier_result quadrature_fourier(F                          f,
                                                  double                     a,
                                                  double                     omega,
                                                  int                        integr,
                                                  int                        limlst,
                                                  int                        maxp1,
                                                  const quadrature_options&  options = {})
  {
    const int      limit {options.limit};
    fourier_result out;
    out.status = 6;
    if (limit < 1) {
      return out;
    }
    const auto at = [](int i) { return static_cast<std::size_t>(i); };
    out.cycle_values.assign(at(std::max(limlst, 0)), 0.0);
    out.cycle_errors.assign(at(std::max(limlst, 0)), 0.0);
    out.cycle_status.assign(at(std::max(limlst, 0)), 0);
    double&      result {out.value};
    double&      abserr {out.error};
    int&         ier    {out.status};
    int&         neval  {out.evaluations};
    int&         lst    {out.cycles};
    const double epsabs {options.absolute_tolerance};
    const bool   fused  {options.fused};
    if (((integr != 1) && (integr != 2)) || (epsabs <= 0.0) || (limlst < 3)) {
      return out;
    }
    ier = 0;
    if (omega == 0.0) {
      if (integr == 1) {
        quadrature_options plain  {options};
        plain.relative_tolerance = 0.0;
        const quadrature_result r {quadrature_infinite(f, a, 1, plain)};
        static_cast<quadrature_result&>(out)  = r;
        out.intervals                         = 0;
      }
      out.cycle_values[0] = result;
      out.cycle_errors[0] = abserr;
      out.cycle_status[0] = ier;
      lst                 = 1;
      return out;
    }
    constexpr double      p      {0.9};
    constexpr double      pi     {3.14159265358979323846264338327950};
    const double          dl     {(2.0 * std::floor(std::abs(omega))) + 1.0}; // in double: ω may pass any integer type
    const double          cycle  {dl * pi / std::abs(omega)};
    int                   ktmin  {0};
    double                c1     {a};
    double                c2     {cycle + a};
    const double          p1     {1.0 - p};
    double                eps    {epsabs > (detail::quadrature_underflow / p1) ? epsabs * p1 : epsabs};
    const double          ep     {eps};
    double                fact   {1.0};
    double                correc {0.0};
    double                errsum {0.0};
    double                drl    {0.0};
    int                   ll     {0};
    detail::epsilon_table table;
    table.n = -1;
    auto&               psum = table.epstab;
    oscillatory_result  previous;
    quadrature_options  inner {options};
    inner.relative_tolerance = 0.0;
    inner.whole_lists        = false;  // no cycle's lists are kept
    bool sum_of_cycles        {false}; // LINE80
    bool done                 {false}; // LINE60 reached by a goto
    for (int iter {0};; ++iter) { // iter < limlst: the last cycle allowed sets ier, which ends the loop
      lst                        = iter + 1;
      inner.absolute_tolerance   = eps * fact;
      previous                   = quadrature_oscillatory(f, c1, c2, omega, integr, lst, maxp1, inner, lst > 1 ? &previous : nullptr);
      out.cycle_values[at(iter)] = previous.value;
      out.cycle_errors[at(iter)] = previous.error;
      out.cycle_status[at(iter)] = previous.status;
      neval                     += previous.evaluations;
      fact                       = fact * p;
      errsum                     = errsum + out.cycle_errors[at(iter)];
      drl                        = 50.0 * std::abs(out.cycle_values[at(iter)]);
      if (((errsum + drl) <= epsabs) && (iter >= 5)) {
        sum_of_cycles = true;
        break;
      }
      correc = std::fmax(correc, out.cycle_errors[at(iter)]);
      if (out.cycle_status[at(iter)] != 0) {
        eps = std::fmax(ep, correc * p1);
        ier = 7;
      }
      if ((ier == 7) && ((errsum + drl) <= (correc * 10.0)) && (iter > 4)) {
        sum_of_cycles = true;
        break;
      }
      table.n += 1;
      if (iter == 0) {
        psum[0] = out.cycle_values[0];
      }
      else {
        psum[at(table.n)] = psum[at(ll)] + out.cycle_values[at(iter)];
        if (iter != 1) {
          if (lst == limlst) {
            ier = 1;
          }
          double reseps {0.0};
          double abseps {0.0};
          detail::extrapolate(table, reseps, abseps);
          ktmin += 1;
          if ((ktmin >= 15) && (abserr <= 0.001 * (errsum + drl))) {
            ier = 4;
          }
          if (!((abseps > abserr) && (iter != 2))) {
            abserr = abseps;
            result = reseps;
            ktmin  = 0;
            if ((detail::plus_product(abserr, 10.0, correc, fused) <= epsabs) || ((abserr <= epsabs) && (10.0 * correc >= epsabs))) {
              done = true;
              break;
            }
          }
          if ((ier != 0) && (ier != 7)) {
            done = true;
            break;
          }
        }
      }
      ll = table.n;
      c1 = c2;
      c2 = c2 + cycle;
    }
    static_cast<void>(done);
    if (!sum_of_cycles) {
      abserr = detail::plus_product(abserr, 10.0, correc, fused);
      if (ier == 0) {
        return out;
      }
      const double last_sum {psum[at(table.n)]};
      if (!((result != 0.0) && (last_sum != 0.0))) {
        if (abserr > errsum) {
          sum_of_cycles = true;
        }
        else if (last_sum == 0.0) {
          return out;
        }
      }
      if (!sum_of_cycles) {
        if (abserr / std::abs(result) > (errsum + drl) / std::abs(last_sum)) {
          sum_of_cycles = true;
        }
        else {
          if (ier != 7) { // ier ≥ 1 here: 0 returned above
            abserr = abserr + drl;
          }
          return out;
        }
      }
    }
    result = psum[at(table.n)];
    abserr = errsum + drl;
    return out;
  }
} // namespace numerical

#endif
