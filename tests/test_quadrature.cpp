// QUADPACK's adaptive quadratures against SciPy 1.18's (scipy.integrate._quadpack): qagse, qagie and qagpe over
// integrands of exactly rounded operations (+ − × ÷, square roots, floor), each tolerance and limit, their values and
// error estimates to the bit, their evaluations, statuses and subintervals; unfused against SciPy's x86-64 build, fused
// against its arm64 macOS build, both on every platform. The lists of subintervals, the break points' order, the
// refusals of an invalid input.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::quadrature_options;
  using numerical::quadrature_result;
  //! \brief Every integrand of these tests: one type, so that each routine is one instantiation, measured whole.
  using integrand = std::function<double (double)>;

  constexpr double quiet {std::numeric_limits<double>::quiet_NaN()};

  //! \brief The fractional part of \p x less a half: a saw tooth of period 1.
  double wrapped(double x)
  {
    return (x - std::floor(x)) - 0.5;
  }

  double saw(double x)
  {
    return ((x * 37.0) - std::floor(x * 37.0)) - 0.5;
  }

  //! \brief The finite intervals' integrands, as the oracle's Python computes them.
  double finite_integrand(const std::string& name,
                          double             x)
  {
    if (name == "cubic") {
      return (x * x * x) - (2.0 * x);
    }
    if (name == "lorentz") {
      return 1.0 / (1.0 + (x * x));
    }
    if (name == "rsqrt") {
      return x > 0.0 ? 1.0 / std::sqrt(x) : 0.0;
    }
    if (name == "cusp") {
      return x != 0.3 ? 1.0 / std::sqrt(std::abs(x - 0.3)) : 0.0;
    }
    if (name == "step") {
      return x > 0.3 ? 1.0 : 0.0;
    }
    if (name == "pole") {
      return x > 0.0 ? 1.0 / x : 0.0;
    }
    if (name == "pole32") {
      return x > 0.0 ? 1.0 / (x * std::sqrt(x)) : 0.0;
    }
    if (name == "zero") {
      return 0.0;
    }
    if (name == "saw") {
      return saw(x);
    }
    if (name == "nan") {
      return x > 0.5 ? quiet : x;
    }
    if (name == "tiny") {
      return 1e-310 * x;
    }
    if (name == "huge") {
      return 1e305 * x;
    }
    if (name == "flat") {
      return 2.0;
    }
    throw std::invalid_argument(name);
  }

  //! \brief The integrand families of the cases that reach QUADPACK's rarer paths, as the oracle's Python computes them.
  double family(int    id,
                double c,
                double k,
                double x)
  {
    const double side {x > c ? 1.0 : -1.0};
    switch (id) {
      case 1:
        return x != c ? 1.0 / std::sqrt(std::abs(x - c)) : 0.0;
      case 2:
        return x > c ? 1.0 : 0.0;
      case 4:
        return x != c ? 1.0 / ((x - c) * std::sqrt(std::abs(x - c))) : 0.0;
      case 5:
        return wrapped(k * x);
      case 6:
        return std::sqrt(std::abs(x - c)) * wrapped(k * x);
      case 9:
        return x > c ? std::numeric_limits<double>::quiet_NaN() : x;
      case 10:
        return 1e308 * k;
      case 11:
        return x != c ? (k / std::sqrt(std::abs(x - c))) - 1.0 : 0.0;
      case 12:
        return wrapped(k * x) / (1.0 + (x * x));
      case 13:
        return x > c ? k : -1.0;
      case 14:
        return x != c ? side / std::sqrt(std::abs(x - c)) : 0.0;
      case 15:
        return x != c ? side / ((x - c) * (x - c)) : 0.0;
      case 16:
        return wrapped(k * (x - c)) * side;
      case 17:
        return x != c ? (x - c) / std::abs((x - c) * (x - c) * (x - c)) : 0.0;
      case 18:
        return x != c ? k * side / std::abs(x - c) : 0.0;
      case 19:
        return 1.0 / (1.0 + (x * x));
      case 20:
        return (x * x * x) - (2.0 * x);
      case 21:
        return x > 0.0 ? 1.0 / std::sqrt(x) : 0.0;
      case 23:
        return 2.0;
      case 24:
        return (x < c || x > k) ? 1.0 / (1.0 + x) : 0.0;
      default:
        throw std::invalid_argument(std::to_string(id));
    }
  }

  //! \brief 1, 1.5, 0.75 by call, negated on every other cycle of 4, divided by cos(ωx) to make the rule's product
  //!        exactly that: each cycle's integral the exact negation of the last, the partial sums alternating with 0.
  double alternating(int    n,
                     double x,
                     double omega)
  {
    constexpr std::array<double, 3> pattern {1.0, 1.5, 0.75};
    const double                    want    {(std::fmod(std::floor(x / 4.0), 2.0) == 0.0 ? 1.0 : -1.0) * pattern[static_cast<std::size_t>(n % 3)]};
    const double                    w       {std::cos(omega * x)};
    double                          v       {want / w};
    for (int i {0}; i < 8 && v * w != want; ++i) {
      v = std::nextafter(v, ((v * w < want) == (w > 0.0)) ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
    }
    return v;
  }

  //! \brief \p pattern[n] (negated on every other run of 15 · \p flip calls) divided by the weight cos(kx) (sin(|k|x) for
  //!        a negative k), nudged so that the rule's product is exactly that value: sums that cancel exactly.
  double controlled(int                        n,
                    double                     x,
                    int                        flip,
                    double                     k,
                    const std::vector<double>& pattern)
  {
    double want {pattern[static_cast<std::size_t>(n) % pattern.size()]};
    if (flip != 0 && ((n / (15 * flip)) % 2) != 0) {
      want = -want;
    }
    const double w {k > 0.0 ? std::cos(k * x) : std::sin(-k * x)};
    if (w == 0.0) {
      return 0.0;
    }
    double v {want / w};
    for (int i {0}; i < 8 && v * w != want; ++i) {
      v = std::nextafter(v, ((v * w < want) == (w > 0.0)) ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
    }
    return v;
  }

  //! \brief The infinite ranges' integrands.
  double infinite_integrand(const std::string& name,
                            double             x)
  {
    if (name == "lorentz") {
      return 1.0 / (1.0 + (x * x));
    }
    if (name == "half") {
      return x != 0.0 ? 1.0 / (std::sqrt(std::abs(x)) * (1.0 + std::abs(x))) : 0.0;
    }
    if (name == "slow") {
      return 1.0 / (1.0 + std::abs(x));
    }
    if (name == "decay") {
      return 1.0 / ((1.0 + (x * x)) * (1.0 + (x * x)));
    }
    if (name == "zero") {
      return 0.0;
    }
    if (name == "saw") {
      return saw(x);
    }
    throw std::invalid_argument(name);
  }

  //! \brief Each case of the oracle: the routine, its integrand and arguments | SciPy x86-64's value, error, evaluations,
  //!        status and intervals [| its arm64 macOS build's, where they differ].
  constexpr auto oracle = std::to_array<std::string_view>({
    "qagse cubic 0.0 1.0 1.49e-08 1.49e-08 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 21 0 1",
    "qagse cubic 0.0 1.0 0.0 1e-13 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 21 0 1",
    "qagse cubic 0.0 1.0 1.49e-08 1.49e-08 3 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 21 0 1",
    "qagse cubic 0.0 1.0 1.49e-08 1.49e-08 1 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 21 1 1",
    "qagse cubic 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse cubic -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.7fffffffffffep-1 0x1.142aaf3c9550ep-45 21 0 1 | 0x1.8000000000000p-1 0x1.142aaf3c9550fp-45 21 0 1",
    "qagse cubic -1.0 2.0 0.0 1e-13 50 | 0x1.7fffffffffffep-1 0x1.142aaf3c9550ep-45 21 0 1 | 0x1.8000000000000p-1 0x1.142aaf3c9550fp-45 21 0 1",
    "qagse cubic -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.7fffffffffffep-1 0x1.142aaf3c9550ep-45 21 0 1 | 0x1.8000000000000p-1 0x1.142aaf3c9550fp-45 21 0 1",
    "qagse cubic -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.7fffffffffffep-1 0x1.142aaf3c9550ep-45 21 1 1 | 0x1.8000000000000p-1 0x1.142aaf3c9550fp-45 21 1 1",
    "qagse cubic -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse lorentz 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.921fb54442d19p-1 0x1.3a28c59d5433cp-47 21 0 1 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 21 0 1",
    "qagse lorentz 0.0 1.0 0.0 1e-13 50 | 0x1.921fb54442d19p-1 0x1.3a28c59d5433cp-47 21 0 1 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 21 0 1",
    "qagse lorentz 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.921fb54442d19p-1 0x1.3a28c59d5433cp-47 21 0 1 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 21 0 1",
    "qagse lorentz 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.921fb54442d19p-1 0x1.3a28c59d5433cp-47 21 1 1 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 21 1 1",
    "qagse lorentz 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse lorentz -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.e47df3d0dd4d1p+0 0x1.66e28a1c00000p-36 63 0 2 | 0x1.e47df3d0dd4d1p+0 0x1.66e2a56000000p-36 63 0 2",
    "qagse lorentz -1.0 2.0 0.0 1e-13 50 | 0x1.e47df3d0dd4d0p+0 0x1.7a8265ee49400p-46 105 0 3 | 0x1.e47df3d0dd4d0p+0 0x1.7a826c8009400p-46 105 0 3",
    "qagse lorentz -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.e47df3d0dd4d1p+0 0x1.66e28a1c00000p-36 63 0 2 | 0x1.e47df3d0dd4d1p+0 0x1.66e2a56000000p-36 63 0 2",
    "qagse lorentz -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.e47df3d0dcd3fp+0 0x1.09ce06859a06ap-14 21 1 1",
    "qagse lorentz -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse rsqrt 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.ffffffffffff9p+0 0x1.a000000000000p-48 231 0 6 | 0x1.ffffffffffffdp+0 0x1.1000000000000p-48 231 0 6",
    "qagse rsqrt 0.0 1.0 0.0 1e-13 50 | 0x1.ffffffffffff9p+0 0x1.a000000000000p-48 231 0 6 | 0x1.ffffffffffffdp+0 0x1.1000000000000p-48 231 0 6",
    "qagse rsqrt 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.fbd7e1f3b92f7p+0 0x1.e7c68f3943976p-2 105 1 3 | 0x1.fbd7e1f3b92f7p+0 0x1.e7c68f3943978p-2 105 1 3",
    "qagse rsqrt 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.f7afc3e7725eep+0 0x1.e7c68f39438b1p-1 21 1 1 | 0x1.f7afc3e7725efp+0 0x1.e7c68f39438b2p-1 21 1 1",
    "qagse rsqrt 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse rsqrt -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.6a09e667f3bd2p+1 0x1.4000000000000p-47 315 0 8",
    "qagse rsqrt -1.0 2.0 0.0 1e-13 50 | 0x1.6a09e667f3bd2p+1 0x1.4000000000000p-47 441 0 11",
    "qagse rsqrt -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.6db9833db017dp+1 0x1.0d38e76107f15p+0 105 1 3",
    "qagse rsqrt -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.716920136c72ep+1 0x1.0d38e76103e8dp+1 21 1 1",
    "qagse rsqrt -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse cusp 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.6266e5a399bc3p+1 0x1.bc00000000000p-45 399 0 10",
    "qagse cusp 0.0 1.0 0.0 1e-13 50 | 0x1.6266e5a399bbep+1 0x1.e800000000000p-45 567 0 14",
    "qagse cusp 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.52ae193c59528p+1 0x1.2627cbc072b10p-1 105 1 3",
    "qagse cusp 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.4602e6d44ff91p+1 0x1.21508c32ea4aap+0 21 1 1",
    "qagse cusp 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse cusp -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.38d58361cc072p+2 0x1.b20e200000000p-31 693 0 17 | 0x1.38d58361cc070p+2 0x1.b20ee00000000p-31 693 0 17",
    "qagse cusp -1.0 2.0 0.0 1e-13 50 | 0x1.38d58361e0bb5p+2 0x1.a0a0000000000p-39 1869 4 45 | 0x1.38d58361e0bb3p+2 0x1.a0a0000000000p-39 1869 4 45",
    "qagse cusp -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.2ccb826c2668fp+2 0x1.f930f51412b43p-1 105 1 3 | 0x1.2ccb826c2668fp+2 0x1.f930f51412b3bp-1 105 1 3",
    "qagse cusp -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.3e0e7796c2ae2p+2 0x1.4b92625664649p+1 21 1 1 | 0x1.3e0e7796c2ae1p+2 0x1.4b92625664648p+1 21 1 1",
    "qagse cusp -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse step 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 357 0 9",
    "qagse step 0.0 1.0 0.0 1e-13 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 357 0 9",
    "qagse step 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.67e66cc01a3a8p-1 0x1.38ff6ebc1425cp-4 105 1 3",
    "qagse step 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.5d8039ce392a8p-1 0x1.bbb32b8c9e60fp-2 21 1 1",
    "qagse step 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse step -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.b333333333335p+0 0x1.1000000000001p-49 525 0 13",
    "qagse step -1.0 2.0 0.0 1e-13 50 | 0x1.b333333333335p+0 0x1.1000000000001p-49 525 0 13",
    "qagse step -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.b0014d359b997p+0 0x1.200534c45c485p-2 105 1 3 | 0x1.b0014d359b997p+0 0x1.200534c45c486p-2 105 1 3",
    "qagse step -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.9cb18c413b39ap+0 0x1.7ddb1ec9a8001p+0 21 1 1",
    "qagse step -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse pole 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.4d6a2b71ab27cp+5 0x1.2b37ca633d2f8p+3 2079 1 50 | 0x1.4d6a2b71ab270p+5 0x1.2b37ca633d2f9p+3 2079 1 50",
    "qagse pole 0.0 1.0 0.0 1e-13 50 | 0x1.4d6a2b71ab27cp+5 0x1.2b37ca633d2f8p+3 2079 1 50 | 0x1.4d6a2b71ab270p+5 0x1.2b37ca633d2f9p+3 2079 1 50",
    "qagse pole 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.232a60f6bbf99p+3 0x1.2b37ca633d23cp+3 105 1 3 | 0x1.232a60f6bbf98p+3 0x1.2b37ca633d23dp+3 105 1 3",
    "qagse pole 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.ed9bb5f18f0b5p+2 0x1.2b37ca633d234p+3 21 1 1 | 0x1.ed9bb5f18f0b5p+2 0x1.2b37ca633d235p+3 21 1 1",
    "qagse pole 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse pole -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.2af07ccc369ebp+5 0x1.d995d7573257cp+1 2079 1 50",
    "qagse pole -1.0 2.0 0.0 1e-13 50 | 0x1.a46ee1a09b6e2p+4 0x1.d995d754335bcp+1 2079 1 50 | 0x1.a46ee1a09b6e1p+4 0x1.d995d754335bcp+1 2079 1 50",
    "qagse pole -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.dec34fe46a49dp+2 0x1.ca8565e775bc6p+2 105 1 3 | 0x1.dec34fe46a49dp+2 0x1.ca8565e775bc7p+2 105 1 3",
    "qagse pole -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.860a43e881621p+2 0x1.ca8565e765c12p+2 21 1 1",
    "qagse pole -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse pole32 0.0 1.0 1.49e-08 1.49e-08 50 | -0x1.0000000000008p+1 0x1.4300000000000p-43 231 5 6 | -0x1.0000000000184p+1 0x1.2580000000000p-40 231 5 6",
    "qagse pole32 0.0 1.0 0.0 1e-13 50 | -0x1.0000000000008p+1 0x1.4300000000000p-43 231 5 6 | -0x1.0000000000003p+1 0x1.f200000000000p-44 399 5 10",
    "qagse pole32 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.431e98908aa8cp+7 0x1.13d5468da5653p+8 105 1 3 | 0x1.431e98908aa8bp+7 0x1.13d5468da5653p+8 105 1 3",
    "qagse pole32 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.3f1e98908aa8cp+6 0x1.13d5468da5653p+7 21 1 1 | 0x1.3f1e98908aa8bp+6 0x1.13d5468da5653p+7 21 1 1",
    "qagse pole32 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse pole32 -1.0 2.0 1.49e-08 1.49e-08 50 | -0x1.6a09e667f3bebp+0 0x1.2b00000000000p-44 315 5 8",
    "qagse pole32 -1.0 2.0 0.0 1e-13 50 | -0x1.6a09e667f3bebp+0 0x1.2b00000000000p-44 441 5 11",
    "qagse pole32 -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.32a9935ecce7ap+5 0x1.c062dc3a38333p+5 105 1 3 | 0x1.32a9935ecce7ap+5 0x1.c062dc3a38334p+5 105 1 3",
    "qagse pole32 -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.2759442b8d49cp+4 0x1.c062dc3a25651p+4 21 1 1 | 0x1.2759442b8d49cp+4 0x1.c062dc3a25652p+4 21 1 1",
    "qagse pole32 -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse zero 0.0 1.0 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero 0.0 1.0 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero 0.0 1.0 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero 0.0 1.0 1.49e-08 1.49e-08 1 | 0x0.0p+0 0x0.0p+0 21 1 1",
    "qagse zero 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse zero -1.0 2.0 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero -1.0 2.0 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero -1.0 2.0 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 21 0 1",
    "qagse zero -1.0 2.0 1.49e-08 1.49e-08 1 | 0x0.0p+0 0x0.0p+0 21 1 1",
    "qagse zero -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse saw 0.0 1.0 1.49e-08 1.49e-08 50 | -0x1.602ca3196154ap-53 0x1.9e41b6096f9cep-49 21 0 1 | -0x1.602ca3196154cp-53 0x1.9e41b6096f9cdp-49 21 0 1",
    "qagse saw 0.0 1.0 0.0 1e-13 50 | -0x1.602ca3196154ap-53 0x1.9e41b6096f9cep-49 21 2 1 | -0x1.602ca3196154cp-53 0x1.9e41b6096f9cdp-49 21 2 1",
    "qagse saw 0.0 1.0 1.49e-08 1.49e-08 3 | -0x1.602ca3196154ap-53 0x1.9e41b6096f9cep-49 21 0 1 | -0x1.602ca3196154cp-53 0x1.9e41b6096f9cdp-49 21 0 1",
    "qagse saw 0.0 1.0 1.49e-08 1.49e-08 1 | -0x1.602ca3196154ap-53 0x1.9e41b6096f9cep-49 21 1 1 | -0x1.602ca3196154cp-53 0x1.9e41b6096f9cdp-49 21 1 1",
    "qagse saw 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse saw -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.50cde8fed1162p-50 0x1.fe167bc11d848p-48 21 0 1",
    "qagse saw -1.0 2.0 0.0 1e-13 50 | 0x1.50cde8fed1162p-50 0x1.fe167bc11d848p-48 21 2 1",
    "qagse saw -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.50cde8fed1162p-50 0x1.fe167bc11d848p-48 21 0 1",
    "qagse saw -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.50cde8fed1162p-50 0x1.fe167bc11d848p-48 21 1 1",
    "qagse saw -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse nan 0.0 1.0 1.49e-08 1.49e-08 50 | nan nan 441 2 11",
    "qagse nan 0.0 1.0 0.0 1e-13 50 | nan nan 441 2 11",
    "qagse nan 0.0 1.0 1.49e-08 1.49e-08 3 | nan nan 105 1 3",
    "qagse nan 0.0 1.0 1.49e-08 1.49e-08 1 | nan nan 21 1 1",
    "qagse nan 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse nan -1.0 2.0 1.49e-08 1.49e-08 50 | nan nan 441 2 11",
    "qagse nan -1.0 2.0 0.0 1e-13 50 | nan nan 441 2 11",
    "qagse nan -1.0 2.0 1.49e-08 1.49e-08 3 | nan nan 105 1 3",
    "qagse nan -1.0 2.0 1.49e-08 1.49e-08 1 | nan nan 21 1 1",
    "qagse nan -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse tiny 0.0 1.0 1.49e-08 1.49e-08 50 | 0x0.0093445b87316p-1022 0x0.0p+0 21 0 1",
    "qagse tiny 0.0 1.0 0.0 1e-13 50 | 0x0.0093445b87316p-1022 0x0.0p+0 21 0 1",
    "qagse tiny 0.0 1.0 1.49e-08 1.49e-08 3 | 0x0.0093445b87316p-1022 0x0.0p+0 21 0 1",
    "qagse tiny 0.0 1.0 1.49e-08 1.49e-08 1 | 0x0.0093445b87316p-1022 0x0.0p+0 21 1 1",
    "qagse tiny 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse tiny -1.0 2.0 1.49e-08 1.49e-08 50 | 0x0.01b9cd1295942p-1022 0x0.0p+0 21 0 1",
    "qagse tiny -1.0 2.0 0.0 1e-13 50 | 0x0.01b9cd1295942p-1022 0x0.0p+0 21 0 1",
    "qagse tiny -1.0 2.0 1.49e-08 1.49e-08 3 | 0x0.01b9cd1295942p-1022 0x0.0p+0 21 0 1",
    "qagse tiny -1.0 2.0 1.49e-08 1.49e-08 1 | 0x0.01b9cd1295942p-1022 0x0.0p+0 21 1 1",
    "qagse tiny -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse huge 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 21 0 1 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7434p+965 21 0 1",
    "qagse huge 0.0 1.0 0.0 1e-13 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 21 0 1 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7434p+965 21 0 1",
    "qagse huge 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 21 0 1 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7434p+965 21 0 1",
    "qagse huge 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 21 1 1 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7434p+965 21 1 1",
    "qagse huge 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse huge -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.b577a25c44697p+1013 0x1.1cf688b898d80p+968 21 0 1",
    "qagse huge -1.0 2.0 0.0 1e-13 50 | 0x1.b577a25c44697p+1013 0x1.1cf688b898d80p+968 21 0 1",
    "qagse huge -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.b577a25c44697p+1013 0x1.1cf688b898d80p+968 21 0 1",
    "qagse huge -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.b577a25c44697p+1013 0x1.1cf688b898d80p+968 21 1 1",
    "qagse huge -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse flat 0.0 1.0 1.49e-08 1.49e-08 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 21 0 1",
    "qagse flat 0.0 1.0 0.0 1e-13 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 21 0 1",
    "qagse flat 0.0 1.0 1.49e-08 1.49e-08 3 | 0x1.0000000000000p+1 0x1.9000000000000p-46 21 0 1",
    "qagse flat 0.0 1.0 1.49e-08 1.49e-08 1 | 0x1.0000000000000p+1 0x1.9000000000000p-46 21 1 1",
    "qagse flat 0.0 1.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse flat -1.0 2.0 1.49e-08 1.49e-08 50 | 0x1.8000000000000p+2 0x1.2c00000000000p-44 21 0 1",
    "qagse flat -1.0 2.0 0.0 1e-13 50 | 0x1.8000000000000p+2 0x1.2c00000000000p-44 21 0 1",
    "qagse flat -1.0 2.0 1.49e-08 1.49e-08 3 | 0x1.8000000000000p+2 0x1.2c00000000000p-44 21 0 1",
    "qagse flat -1.0 2.0 1.49e-08 1.49e-08 1 | 0x1.8000000000000p+2 0x1.2c00000000000p-44 21 1 1",
    "qagse flat -1.0 2.0 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie lorentz 0.0 1 1.49e-08 1.49e-08 50 | 0x1.921fb54442d18p+0 0x1.1b6e617d80000p-32 45 0 2",
    "qagie lorentz 0.0 1 0.0 1e-13 50 | 0x1.921fb54442d18p+0 0x1.3a28c00f0a000p-46 105 0 4 | 0x1.921fb54442d18p+0 0x1.3a28c00f0c000p-46 105 0 4",
    "qagie lorentz 0.0 1 1.49e-08 1.49e-08 3 | 0x1.921fb54442d18p+0 0x1.1b6e617d80000p-32 45 0 2",
    "qagie lorentz 0.0 1 1.49e-08 1.49e-08 1 | 0x1.921fb5447bdcep+0 0x1.9abd7908be2b2p-13 15 1 1 | 0x1.921fb5447bdcep+0 0x1.9abd7908f2f9fp-13 15 1 1",
    "qagie lorentz 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie lorentz 0.5 -1 1.49e-08 1.49e-08 50 | 0x1.0468a8ace4df6p+1 0x1.e35f57eb9e000p-38 105 0 4 | 0x1.0468a8ace4df6p+1 0x1.e35fb04674000p-38 105 0 4",
    "qagie lorentz 0.5 -1 0.0 1e-13 50 | 0x1.0468a8ace4df6p+1 0x1.aaf20933b19c0p-46 165 0 6 | 0x1.0468a8ace4df6p+1 0x1.aae6b81155480p-46 165 0 6",
    "qagie lorentz 0.5 -1 1.49e-08 1.49e-08 3 | 0x1.0468a8ace4e6dp+1 0x1.3825d83d04707p-25 75 1 3 | 0x1.0468a8ace4e6dp+1 0x1.3825d81066199p-25 75 1 3",
    "qagie lorentz 0.5 -1 1.49e-08 1.49e-08 1 | 0x1.0468a82e8af4cp+1 0x1.61801e298f214p-5 15 1 1",
    "qagie lorentz 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie lorentz 0.0 2 1.49e-08 1.49e-08 50 | 0x1.921fb54442d18p+1 0x1.1b6e617d80000p-31 90 0 2",
    "qagie lorentz 0.0 2 0.0 1e-13 50 | 0x1.921fb54442d18p+1 0x1.3a28c00f0a000p-45 210 0 4 | 0x1.921fb54442d18p+1 0x1.3a28c00f0c000p-45 210 0 4",
    "qagie lorentz 0.0 2 1.49e-08 1.49e-08 3 | 0x1.921fb54442d18p+1 0x1.1b6e617d80000p-31 90 0 2",
    "qagie lorentz 0.0 2 1.49e-08 1.49e-08 1 | 0x1.921fb5447bdcep+1 0x1.9abd7908be2b2p-12 30 1 1 | 0x1.921fb5447bdcep+1 0x1.9abd7908f2f9fp-12 30 1 1",
    "qagie lorentz 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie half 0.0 1 1.49e-08 1.49e-08 50 | 0x1.921fb544438cbp+1 0x1.0319bc0000000p-28 405 0 14 | 0x1.921fb544438cbp+1 0x1.0319de0000000p-28 405 0 14",
    "qagie half 0.0 1 0.0 1e-13 50 | 0x1.921fb54442bfap+1 0x1.08e0000000000p-40 885 4 30",
    "qagie half 0.0 1 1.49e-08 1.49e-08 3 | 0x1.8b11072bbd8cfp+1 0x1.114a0d370647cp+0 75 1 3 | 0x1.8b11072bbd8cfp+1 0x1.114a0d370647dp+0 75 1 3",
    "qagie half 0.0 1 1.49e-08 1.49e-08 1 | 0x1.866e9180553bcp+1 0x1.2cebac0100826p+0 15 1 1 | 0x1.866e9180553bbp+1 0x1.2cebac0100825p+0 15 1 1",
    "qagie half 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie half 0.5 -1 1.49e-08 1.49e-08 50 | 0x1.17d7e4a42cdb9p+2 0x1.692be00000000p-31 915 0 31 | 0x1.17d7e4a42cdbbp+2 0x1.692bc00000000p-31 915 0 31",
    "qagie half 0.5 -1 0.0 1e-13 50 | 0x1.17d7e4a4336dap+2 0x1.9f44f42000000p-23 1485 1 50 | 0x1.17d7e4a4336dbp+2 0x1.9f44f4c000000p-23 1485 1 50",
    "qagie half 0.5 -1 1.49e-08 1.49e-08 3 | 0x1.0482ae56c212fp+2 0x1.320291dc9a7a3p+0 75 1 3",
    "qagie half 0.5 -1 1.49e-08 1.49e-08 1 | 0x1.e317020b51046p+1 0x1.81445fc3486a4p+0 15 1 1 | 0x1.e317020b51046p+1 0x1.81445fc3486a3p+0 15 1 1",
    "qagie half 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie half 0.0 2 1.49e-08 1.49e-08 50 | 0x1.921fb544438cbp+2 0x1.0319bc0000000p-27 810 0 14 | 0x1.921fb544438cbp+2 0x1.0319de0000000p-27 810 0 14",
    "qagie half 0.0 2 0.0 1e-13 50 | 0x1.921fb54442bfap+2 0x1.08e0000000000p-39 1770 4 30",
    "qagie half 0.0 2 1.49e-08 1.49e-08 3 | 0x1.8b11072bbd8cfp+2 0x1.114a0d370647cp+1 150 1 3 | 0x1.8b11072bbd8cfp+2 0x1.114a0d370647dp+1 150 1 3",
    "qagie half 0.0 2 1.49e-08 1.49e-08 1 | 0x1.866e9180553bcp+2 0x1.2cebac0100826p+1 30 1 1 | 0x1.866e9180553bbp+2 0x1.2cebac0100825p+1 30 1 1",
    "qagie half 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie slow 0.0 1 1.49e-08 1.49e-08 50 | 0x1.47f7d591a5d6ep+5 0x1.04ffb67992236p+3 1485 1 50 | 0x1.47f7d591a5d6ep+5 0x1.04ffb6799223ap+3 1485 1 50",
    "qagie slow 0.0 1 0.0 1e-13 50 | 0x1.47f7d591a5d6ep+5 0x1.04ffb67992236p+3 1485 1 50 | 0x1.47f7d591a5d6ep+5 0x1.04ffb6799223ap+3 1485 1 50",
    "qagie slow 0.0 1 1.49e-08 1.49e-08 3 | 0x1.0d610976a6b63p+3 0x1.04ffb6798d74ep+3 75 1 3",
    "qagie slow 0.0 1 1.49e-08 1.49e-08 1 | 0x1.c20906f16484ap+2 0x1.04ffb6798d41ep+3 15 1 1",
    "qagie slow 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie slow 0.5 -1 1.49e-08 1.49e-08 50 | 0x1.2f7c65dfe8043p+5 0x1.050190d10e3dep+3 1485 1 50 | 0x1.2f7c65dfe8042p+5 0x1.050190d10e3e6p+3 1485 1 50",
    "qagie slow 0.5 -1 0.0 1e-13 50 | 0x1.1ed9b3f5353b0p+5 0x1.05000ad439212p+3 1485 1 50 | 0x1.1ed9b3f5353afp+5 0x1.05000ad43921cp+3 1485 1 50",
    "qagie slow 0.5 -1 1.49e-08 1.49e-08 3 | 0x1.1a5407bf01771p+3 0x1.0ed48621dac68p+3 75 1 3 | 0x1.1a5407bf01772p+3 0x1.0ed48621dac67p+3 75 1 3",
    "qagie slow 0.5 -1 1.49e-08 1.49e-08 1 | 0x1.dbbf79395f03ep+2 0x1.0644cf7fac2dap+3 15 1 1",
    "qagie slow 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie slow 0.0 2 1.49e-08 1.49e-08 50 | 0x1.47f7d591a5d6ep+6 0x1.04ffb67992236p+4 2970 1 50 | 0x1.47f7d591a5d6ep+6 0x1.04ffb6799223ap+4 2970 1 50",
    "qagie slow 0.0 2 0.0 1e-13 50 | 0x1.47f7d591a5d6ep+6 0x1.04ffb67992236p+4 2970 1 50 | 0x1.47f7d591a5d6ep+6 0x1.04ffb6799223ap+4 2970 1 50",
    "qagie slow 0.0 2 1.49e-08 1.49e-08 3 | 0x1.0d610976a6b63p+4 0x1.04ffb6798d74ep+4 150 1 3",
    "qagie slow 0.0 2 1.49e-08 1.49e-08 1 | 0x1.c20906f16484ap+3 0x1.04ffb6798d41ep+4 30 1 1",
    "qagie slow 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie decay 0.0 1 1.49e-08 1.49e-08 50 | 0x1.921fb54442d18p-1 0x1.0b4cb691d8000p-29 45 0 2 | 0x1.921fb54442d18p-1 0x1.0b4cb6b1bc000p-29 45 0 2",
    "qagie decay 0.0 1 0.0 1e-13 50 | 0x1.921fb54442d1ap-1 0x1.893b88f7c0000p-47 105 0 4 | 0x1.921fb54442d1ap-1 0x1.8943f73930000p-47 105 0 4",
    "qagie decay 0.0 1 1.49e-08 1.49e-08 3 | 0x1.921fb54442d18p-1 0x1.0b4cb691d8000p-29 45 0 2 | 0x1.921fb54442d18p-1 0x1.0b4cb6b1bc000p-29 45 0 2",
    "qagie decay 0.0 1 1.49e-08 1.49e-08 1 | 0x1.921fb5447bdcdp-1 0x1.b1cefbe8844dbp-15 15 1 1",
    "qagie decay 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie decay 0.5 -1 1.49e-08 1.49e-08 50 | 0x1.379bdbe018129p+0 0x1.1341a060ca000p-34 105 0 4 | 0x1.379bdbe018129p+0 0x1.13418c82be000p-34 105 0 4",
    "qagie decay 0.5 -1 0.0 1e-13 50 | 0x1.379bdbe018129p+0 0x1.3421d0e7fa800p-46 165 0 6 | 0x1.379bdbe018129p+0 0x1.333f116814000p-46 165 0 6",
    "qagie decay 0.5 -1 1.49e-08 1.49e-08 3 | 0x1.379bdbe018017p+0 0x1.e894f8af88aa8p-21 75 1 3 | 0x1.379bdbe018017p+0 0x1.e894f8b75af50p-21 75 1 3",
    "qagie decay 0.5 -1 1.49e-08 1.49e-08 1 | 0x1.379bed0fe3316p+0 0x1.9f9a233478121p-1 15 1 1",
    "qagie decay 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie decay 0.0 2 1.49e-08 1.49e-08 50 | 0x1.921fb54442d18p+0 0x1.0b4cb691d8000p-28 90 0 2 | 0x1.921fb54442d18p+0 0x1.0b4cb6b1bc000p-28 90 0 2",
    "qagie decay 0.0 2 0.0 1e-13 50 | 0x1.921fb54442d1ap+0 0x1.893b88f7c0000p-46 210 0 4 | 0x1.921fb54442d1ap+0 0x1.8943f73930000p-46 210 0 4",
    "qagie decay 0.0 2 1.49e-08 1.49e-08 3 | 0x1.921fb54442d18p+0 0x1.0b4cb691d8000p-28 90 0 2 | 0x1.921fb54442d18p+0 0x1.0b4cb6b1bc000p-28 90 0 2",
    "qagie decay 0.0 2 1.49e-08 1.49e-08 1 | 0x1.921fb5447bdcdp+0 0x1.b1cefbe8844dbp-14 30 1 1",
    "qagie decay 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie zero 0.0 1 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.0 1 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.0 1 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.0 1 1.49e-08 1.49e-08 1 | 0x0.0p+0 0x0.0p+0 15 1 1",
    "qagie zero 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie zero 0.5 -1 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.5 -1 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.5 -1 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 15 0 1",
    "qagie zero 0.5 -1 1.49e-08 1.49e-08 1 | 0x0.0p+0 0x0.0p+0 15 1 1",
    "qagie zero 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie zero 0.0 2 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 30 0 1",
    "qagie zero 0.0 2 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 30 0 1",
    "qagie zero 0.0 2 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 30 0 1",
    "qagie zero 0.0 2 1.49e-08 1.49e-08 1 | 0x0.0p+0 0x0.0p+0 30 1 1",
    "qagie zero 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie saw 0.0 1 1.49e-08 1.49e-08 50 | 0x1.1db4768630e32p+13 0x1.171944a774102p+15 1485 1 50 | 0x1.1db4768630e32p+13 0x1.171944a774100p+15 1485 1 50",
    "qagie saw 0.0 1 0.0 1e-13 50 | 0x1.1db4768630e32p+13 0x1.171944a774102p+15 1485 1 50 | 0x1.1db4768630e32p+13 0x1.171944a774100p+15 1485 1 50",
    "qagie saw 0.0 1 1.49e-08 1.49e-08 3 | 0x1.282c31150b05bp+8 0x1.694654aa01f7ep+9 75 1 3",
    "qagie saw 0.0 1 1.49e-08 1.49e-08 1 | -0x1.32d8424a03943p+6 0x1.282d42bf46859p+7 15 1 1 | -0x1.32d8424a03942p+6 0x1.282d42bf46858p+7 15 1 1",
    "qagie saw 0.0 1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie saw 0.5 -1 1.49e-08 1.49e-08 50 | 0x1.183e5e12511d0p+8 0x1.1595e4f758237p+7 1485 5 50",
    "qagie saw 0.5 -1 0.0 1e-13 50 | 0x1.183e5e12511d0p+8 0x1.1595e4f758237p+7 1485 5 50",
    "qagie saw 0.5 -1 1.49e-08 1.49e-08 3 | 0x1.9d016a8c472fep+9 0x1.b98cddb23f423p+10 75 1 3",
    "qagie saw 0.5 -1 1.49e-08 1.49e-08 1 | -0x1.0124d7e16ef5fp+8 0x1.fed8a44668686p+8 15 1 1 | -0x1.0124d7e16ef5fp+8 0x1.fed8a44668685p+8 15 1 1",
    "qagie saw 0.5 -1 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagie saw 0.0 2 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x1.8000000000000p-52 330 5 6",
    "qagie saw 0.0 2 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 390 5 7",
    "qagie saw 0.0 2 1.49e-08 1.49e-08 3 | -0x1.ad04f9087090fp+0 0x1.80155e5c80542p+1 150 1 3",
    "qagie saw 0.0 2 1.49e-08 1.49e-08 1 | -0x1.ad04f9087090fp-2 0x1.80155e5c80543p-1 30 1 1",
    "qagie saw 0.0 2 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cubic 0.3 1.49e-08 1.49e-08 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2 | -0x1.7ffffffffffffp-1 0x1.2bfffffffffffp-47 42 0 2",
    "qagpe cubic 0.3 0.0 1e-13 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2 | -0x1.7ffffffffffffp-1 0x1.2bfffffffffffp-47 42 0 2",
    "qagpe cubic 0.3 1.49e-08 1.49e-08 3 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2 | -0x1.7ffffffffffffp-1 0x1.2bfffffffffffp-47 42 0 2",
    "qagpe cubic 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cubic 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 84 0 4",
    "qagpe cubic 0.25,0.5,0.75 0.0 1e-13 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 84 0 4",
    "qagpe cubic 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cubic 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cubic 0.5 1.49e-08 1.49e-08 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2",
    "qagpe cubic 0.5 0.0 1e-13 50 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2",
    "qagpe cubic 0.5 1.49e-08 1.49e-08 3 | -0x1.8000000000000p-1 0x1.2c00000000000p-47 42 0 2",
    "qagpe cubic 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe lorentz 0.3 1.49e-08 1.49e-08 50 | 0x1.921fb54442d17p-1 0x1.3a28c59d5433ap-47 42 0 2 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433ap-47 42 0 2",
    "qagpe lorentz 0.3 0.0 1e-13 50 | 0x1.921fb54442d17p-1 0x1.3a28c59d5433ap-47 42 0 2 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433ap-47 42 0 2",
    "qagpe lorentz 0.3 1.49e-08 1.49e-08 3 | 0x1.921fb54442d17p-1 0x1.3a28c59d5433ap-47 42 0 2 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433ap-47 42 0 2",
    "qagpe lorentz 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe lorentz 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.921fb54442d17p-1 0x1.3a28c59d5433bp-47 84 0 4 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 84 0 4",
    "qagpe lorentz 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.921fb54442d17p-1 0x1.3a28c59d5433bp-47 84 0 4 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 84 0 4",
    "qagpe lorentz 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe lorentz 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe lorentz 0.5 1.49e-08 1.49e-08 50 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 42 0 2",
    "qagpe lorentz 0.5 0.0 1e-13 50 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 42 0 2",
    "qagpe lorentz 0.5 1.49e-08 1.49e-08 3 | 0x1.921fb54442d18p-1 0x1.3a28c59d5433bp-47 42 0 2",
    "qagpe lorentz 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe rsqrt 0.3 1.49e-08 1.49e-08 50 | 0x1.0000000000001p+1 0x1.b000000000000p-48 252 0 7",
    "qagpe rsqrt 0.3 0.0 1e-13 50 | 0x1.0000000000001p+1 0x1.b000000000000p-48 252 0 7",
    "qagpe rsqrt 0.3 1.49e-08 1.49e-08 3 | 0x1.fcc7bcfc5d537p+0 0x1.79d451c777a60p-2 84 1 3 | 0x1.fcc7bcfc5d537p+0 0x1.79d451c777a62p-2 84 1 3",
    "qagpe rsqrt 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe rsqrt 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.ffffffffffffcp+0 0x1.6000000000000p-49 294 0 9 | 0x1.ffffffffffffap+0 0x1.6000000000000p-48 294 0 9",
    "qagpe rsqrt 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.ffffffffffffcp+0 0x1.6000000000000p-49 294 0 9 | 0x1.ffffffffffffap+0 0x1.6000000000000p-48 294 0 9",
    "qagpe rsqrt 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe rsqrt 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe rsqrt 0.5 1.49e-08 1.49e-08 50 | 0x1.ffffffffffffbp+0 0x1.2000000000000p-47 252 0 7 | 0x1.0000000000000p+1 0x1.a000000000000p-48 252 0 7",
    "qagpe rsqrt 0.5 0.0 1e-13 50 | 0x1.ffffffffffffbp+0 0x1.2000000000000p-47 252 0 7 | 0x1.0000000000000p+1 0x1.a000000000000p-48 252 0 7",
    "qagpe rsqrt 0.5 1.49e-08 1.49e-08 3 | 0x1.fbd7e1f3b92f7p+0 0x1.e7c68f3943978p-2 84 1 3 | 0x1.fbd7e1f3b92f7p+0 0x1.e7c68f394397ap-2 84 1 3",
    "qagpe rsqrt 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cusp 0.3 1.49e-08 1.49e-08 50 | 0x1.6266e5a399b5ap+1 0x1.dc00000000000p-43 462 0 12 | 0x1.6266e5a399b58p+1 0x1.e600000000000p-43 462 0 12",
    "qagpe cusp 0.3 0.0 1e-13 50 | 0x1.6266e5a399b5ap+1 0x1.dc00000000000p-43 462 0 12 | 0x1.6266e5a399b58p+1 0x1.e600000000000p-43 462 0 12",
    "qagpe cusp 0.3 1.49e-08 1.49e-08 3 | 0x1.5daa83feef9dbp+1 0x1.e1eb8604da56fp+0 84 1 3",
    "qagpe cusp 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cusp 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.6266e5a399b86p+1 0x1.c400000000000p-45 462 0 13 | 0x1.6266e5a399b88p+1 0x1.c400000000000p-45 462 0 13",
    "qagpe cusp 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.6266e5a399babp+1 0x1.9800000000000p-46 672 0 18 | 0x1.6266e5a399badp+1 0x1.9800000000000p-46 672 0 18",
    "qagpe cusp 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cusp 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe cusp 0.5 1.49e-08 1.49e-08 50 | 0x1.6266e5a399baep+1 0x1.a000000000000p-46 420 0 11",
    "qagpe cusp 0.5 0.0 1e-13 50 | 0x1.6266e5a399ba8p+1 0x1.d000000000000p-46 588 0 15",
    "qagpe cusp 0.5 1.49e-08 1.49e-08 3 | 0x1.52ae193c59528p+1 0x1.2627cbc072b0fp-1 84 1 3 | 0x1.52ae193c59528p+1 0x1.2627cbc072b11p-1 84 1 3",
    "qagpe cusp 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe step 0.3 1.49e-08 1.49e-08 50 | 0x1.6666666666666p-1 0x1.1800000000000p-47 42 0 2",
    "qagpe step 0.3 0.0 1e-13 50 | 0x1.6666666666666p-1 0x1.1800000000000p-47 42 0 2",
    "qagpe step 0.3 1.49e-08 1.49e-08 3 | 0x1.6666666666666p-1 0x1.1800000000000p-47 42 0 2",
    "qagpe step 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe step 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 336 0 10",
    "qagpe step 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 336 0 10",
    "qagpe step 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe step 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe step 0.5 1.49e-08 1.49e-08 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 294 0 8",
    "qagpe step 0.5 0.0 1e-13 50 | 0x1.6666666666667p-1 0x1.c000000000001p-51 294 0 8",
    "qagpe step 0.5 1.49e-08 1.49e-08 3 | 0x1.67e66cc01a3a8p-1 0x1.38ff6ebc1425cp-4 84 1 3",
    "qagpe step 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole 0.3 1.49e-08 1.49e-08 50 | 0x1.518057304b6c9p+5 0x1.2b37ca633d52ep+3 2058 1 50",
    "qagpe pole 0.3 0.0 1e-13 50 | 0x1.4bf4c6708cde1p+5 0x1.2b37ca633d2dep+3 2058 1 50",
    "qagpe pole 0.3 1.49e-08 1.49e-08 3 | 0x1.33830ff13d0cep+3 0x1.2b37ca633d472p+3 84 1 3",
    "qagpe pole 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.47de9ab1ec994p+5 0x1.2b37ca633d2f4p+3 2016 1 50 | 0x1.47de9ab1ec988p+5 0x1.2b37ca633d2f7p+3 2016 1 50",
    "qagpe pole 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.47de9ab1ec994p+5 0x1.2b37ca633d2f4p+3 2016 1 50 | 0x1.47de9ab1ec988p+5 0x1.2b37ca633d2f7p+3 2016 1 50",
    "qagpe pole 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole 0.5 1.49e-08 1.49e-08 50 | 0x1.4d6a2b71ab27cp+5 0x1.2b37ca633d2f8p+3 2058 1 50 | 0x1.4d6a2b71ab270p+5 0x1.2b37ca633d2f9p+3 2058 1 50",
    "qagpe pole 0.5 0.0 1e-13 50 | 0x1.4d6a2b71ab27cp+5 0x1.2b37ca633d2f8p+3 2058 1 50 | 0x1.4d6a2b71ab270p+5 0x1.2b37ca633d2f9p+3 2058 1 50",
    "qagpe pole 0.5 1.49e-08 1.49e-08 3 | 0x1.232a60f6bbf99p+3 0x1.2b37ca633d23cp+3 84 1 3 | 0x1.232a60f6bbf98p+3 0x1.2b37ca633d23dp+3 84 1 3",
    "qagpe pole 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole32 0.3 1.49e-08 1.49e-08 50 | -0x1.fffffffffffd0p+0 0x1.60e0000000000p-40 252 5 7 | -0x1.fffffffffffafp+0 0x1.6850000000000p-40 252 5 7",
    "qagpe pole32 0.3 0.0 1e-13 50 | -0x1.0000000000001p+1 0x1.6400000000000p-46 378 5 10 | -0x1.0000000000006p+1 0x1.8300000000000p-43 378 5 10",
    "qagpe pole32 0.3 1.49e-08 1.49e-08 3 | 0x1.a24f39fbfd78dp+7 0x1.641958c8392f0p+8 84 1 3 | 0x1.a24f39fbfd78ep+7 0x1.641958c8392f0p+8 84 1 3",
    "qagpe pole32 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole32 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | -0x1.000000000000fp+1 0x1.4200000000000p-42 294 5 9 | -0x1.0000000000308p+1 0x1.2580000000000p-39 294 5 9",
    "qagpe pole32 0.25,0.5,0.75 0.0 1e-13 50 | -0x1.0000000000003p+1 0x1.9100000000000p-43 336 5 10 | -0x1.ffffffffffff1p+0 0x1.ce00000000000p-45 504 5 14",
    "qagpe pole32 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole32 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe pole32 0.5 1.49e-08 1.49e-08 50 | -0x1.000000000000bp+1 0x1.cf80000000000p-42 252 5 7 | -0x1.0000000000026p+1 0x1.6480000000000p-41 252 5 7",
    "qagpe pole32 0.5 0.0 1e-13 50 | -0x1.000000000000fp+1 0x1.6e00000000000p-43 294 5 8 | -0x1.0000000000003p+1 0x1.6000000000000p-45 378 5 10",
    "qagpe pole32 0.5 1.49e-08 1.49e-08 3 | 0x1.431e98908aa8cp+7 0x1.13d5468da5653p+8 84 1 3 | 0x1.431e98908aa8bp+7 0x1.13d5468da5653p+8 84 1 3",
    "qagpe pole32 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe zero 0.3 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.3 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.3 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe zero 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 84 0 4",
    "qagpe zero 0.25,0.5,0.75 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 84 0 4",
    "qagpe zero 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe zero 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe zero 0.5 1.49e-08 1.49e-08 50 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.5 0.0 1e-13 50 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.5 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 42 0 2",
    "qagpe zero 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe saw 0.3 1.49e-08 1.49e-08 50 | 0x1.3e6bfcdb5ba9fp-7 0x1.1bfb435fab10dp-4 2058 1 50 | 0x1.3e6bfcdb5ba9fp-7 0x1.1bfb435fab0ffp-4 2058 1 50",
    "qagpe saw 0.3 0.0 1e-13 50 | 0x1.c9a8023970370p-12 0x1.30133d4056e8dp-3 2058 1 50 | 0x1.c9a8023970380p-12 0x1.30133d4056e87p-3 2058 1 50",
    "qagpe saw 0.3 1.49e-08 1.49e-08 3 | 0x1.7a76d562457afp-5 0x1.68cca0cfcb47ap-2 84 1 3 | 0x1.7a76d562457afp-5 0x1.68cca0cfcb477p-2 84 1 3",
    "qagpe saw 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe saw 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | -0x1.0000000000000p-59 0x1.dac13137d7f18p-4 2016 1 50",
    "qagpe saw 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.f9d2b8f5d2dfap-11 0x1.47fc8c7629619p-3 2016 1 50 | 0x1.f9d2b8f5d2dfep-11 0x1.47fc8c7629615p-3 2016 1 50",
    "qagpe saw 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe saw 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe saw 0.5 1.49e-08 1.49e-08 50 | -0x1.0000000000000p-59 0x1.dac13137d7f14p-4 2058 1 50 | -0x1.0000000000000p-59 0x1.dac13137d7f10p-4 2058 1 50",
    "qagpe saw 0.5 0.0 1e-13 50 | 0x1.f9d2b8f5d2dfap-11 0x1.47fc8c7629617p-3 2058 1 50 | 0x1.f9d2b8f5d2dfep-11 0x1.47fc8c7629611p-3 2058 1 50",
    "qagpe saw 0.5 1.49e-08 1.49e-08 3 | -0x1.d41cc259b6358p-7 0x1.7df664395e299p-2 84 1 3",
    "qagpe saw 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe nan 0.3 1.49e-08 1.49e-08 50 | nan nan 462 2 12",
    "qagpe nan 0.3 0.0 1e-13 50 | nan nan 462 2 12",
    "qagpe nan 0.3 1.49e-08 1.49e-08 3 | nan nan 84 1 3",
    "qagpe nan 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe nan 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | nan nan 504 2 14",
    "qagpe nan 0.25,0.5,0.75 0.0 1e-13 50 | nan nan 504 2 14",
    "qagpe nan 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe nan 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe nan 0.5 1.49e-08 1.49e-08 50 | nan nan 462 2 12",
    "qagpe nan 0.5 0.0 1e-13 50 | nan nan 462 2 12",
    "qagpe nan 0.5 1.49e-08 1.49e-08 3 | nan nan 84 1 3",
    "qagpe nan 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe tiny 0.3 1.49e-08 1.49e-08 50 | 0x0.0093445b87315p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.3 0.0 1e-13 50 | 0x0.0093445b87315p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.3 1.49e-08 1.49e-08 3 | 0x0.0093445b87315p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe tiny 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x0.0093445b87315p-1022 0x0.0p+0 84 0 4",
    "qagpe tiny 0.25,0.5,0.75 0.0 1e-13 50 | 0x0.0093445b87315p-1022 0x0.0p+0 84 0 4",
    "qagpe tiny 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe tiny 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe tiny 0.5 1.49e-08 1.49e-08 50 | 0x0.0093445b87316p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.5 0.0 1e-13 50 | 0x0.0093445b87316p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.5 1.49e-08 1.49e-08 3 | 0x0.0093445b87316p-1022 0x0.0p+0 42 0 2",
    "qagpe tiny 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe huge 0.3 1.49e-08 1.49e-08 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 42 0 2",
    "qagpe huge 0.3 0.0 1e-13 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 42 0 2",
    "qagpe huge 0.3 1.49e-08 1.49e-08 3 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7433p+965 42 0 2",
    "qagpe huge 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe huge 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7432p+965 84 0 4 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7432p+965 84 0 4",
    "qagpe huge 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.23a516e82d9bbp+1012 0x1.c7b1f3cac7432p+965 84 0 4 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7432p+965 84 0 4",
    "qagpe huge 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe huge 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe huge 0.5 1.49e-08 1.49e-08 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7432p+965 42 0 2",
    "qagpe huge 0.5 0.0 1e-13 50 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7432p+965 42 0 2",
    "qagpe huge 0.5 1.49e-08 1.49e-08 3 | 0x1.23a516e82d9bap+1012 0x1.c7b1f3cac7432p+965 42 0 2",
    "qagpe huge 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe flat 0.3 1.49e-08 1.49e-08 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.3 0.0 1e-13 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.3 1.49e-08 1.49e-08 3 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.3 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe flat 0.25,0.5,0.75 1.49e-08 1.49e-08 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 84 0 4",
    "qagpe flat 0.25,0.5,0.75 0.0 1e-13 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 84 0 4",
    "qagpe flat 0.25,0.5,0.75 1.49e-08 1.49e-08 3 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe flat 0.25,0.5,0.75 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe flat 0.5 1.49e-08 1.49e-08 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.5 0.0 1e-13 50 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.5 1.49e-08 1.49e-08 3 | 0x1.0000000000000p+1 0x1.9000000000000p-46 42 0 2",
    "qagpe flat 0.5 0.0 1e-30 50 | 0x0.0p+0 0x0.0p+0 0 6 0"
  });

  //! \brief The cases that reach QUADPACK's rarer paths (an interval too small to bisect, the extrapolation table
  //!        full, roundoff in the extrapolation, break points unsorted or outside, a sum that cancels to zero), each a
  //!        family of integrands; `after` and `pattern` integrands answer differently from a given call on.
  constexpr auto paths = std::to_array<std::string_view>({
    "qagse 4 1.375 3.0 0.0 10.0 1e-10 0.0 200 | 0x1.064c3801c523cp+0 0x1.1ac2000000000p-36 945 5 23 | 0x1.064c3801c50d3p+0 0x1.09c2000000000p-36 945 5 23",
    "qagpe 14 0.5 23.0 0.0 1.0 0.0 1e-13 50 0.25,0.5 | -0x1.37ac3a3438300p-12 0x1.8c677dee46a4fp-11 2037 1 50 | -0x1.37ac3a3438580p-12 0x1.8c677dee466b0p-11 2037 1 50",
    "pattern 4 1.0 31.0 0 1.0,1.0,-1.0,-1.0,0.0,0.0,-1.0,-1.0,0.0 0.0 1.0 0.001 0.0 200 | -0x1.c251e4454fc1ep-3 0x1.19732eab51d93p-52 651 5 16",
    "patternpe 9 0.125 40.0 0 1.0,1.0,-1.0 0.0 10.0 1e-06 1e-06 1000 2.5,5.0 | 0x1.f400a8b848787p+1 0x1.388069732d4b4p-48 441 5 12",
    "qagpe 5 1.25 20.0 0.0 1.0 0.001 0.0 200 0.25,0.5 | 0x1.c8a353b4bbc2fp-55 0x1.8400000000000p-49 105 0 4",
    "qagse 12 0.5 23.0 0.0 10.0 1e-10 0.0 200 | -0x1.7b49291e1bea0p-4 0x1.6a177cba694a0p-9 8379 5 200 | -0x1.7b49291e1be9dp-4 0x1.6a177cba69480p-9 8379 5 200",
    "patternpe 15 0.375 35.0 0 -1.0,-1.0,0.5,0.0,-1.0,0.0,1.0,-1.0,1.0 0.0 10.0 1e-06 1e-06 1000 2.5,5.0 | -0x1.e442e966974fbp+0 0x1.2ab2eac36a488p-3 7917 5 190",
    "pattern 6 0.875 11.0 0 -1.0,0.0,1.0,-1.0,0.0,0.5 0.0 10.0 1e-06 1e-06 1000 | -0x1.3a1607b73dd21p+0 0x1.18bca19975e78p+2 2331 2 56",
    "patternpe 15 1.0 26.0 567 0.0,0.0 0.0 1.0 1e-10 0.0 1000 0.25,0.5 | -0x1.fff00000001ebp+12 0x0.0p+0 609 0 16 | 0x1.0000000e23f73p+0 0x1.0fc6de3000000p-25 41937 5 1000",
    "pattern 16 0.0 22.0 357 -1.0,1.0 0.0 1.0 0.0 1e-13 1000 | 0x1.60000000000a0p-54 0x1.fcf10be7c9c32p-52 41979 1 1000 | 0x1.6000000000096p-54 0x1.47fd8d5736f40p-51 41979 1 1000",
    "patternpe 6 0.0 40.0 0 0.0,1.0,0.0,-1.0,0.0,1.0,0.0,-1.0 0.0 10.0 1e-300 1e-13 200 2.5,5.0 | 0x0.0p+0 0x1.0000000000000p-59 8337 1 200",
    "qagse 5 0.25 1.0 0.0 10.0 0.0 1e-13 1000 | 0x0.0p+0 0x1.e60c763dc4e87p-49 14679 3 350 | 0x0.0p+0 0x1.ffbcdbabc8598p-49 14679 3 350",
    "qagpe 1 0.5 1.0 0.0 1.0 1.49e-08 1.49e-08 1 - | 0x1.03dcace0d354cp+1 0x1.5be633c1ceff3p-1 21 0 1 | 0x1.03dcace0d354cp+1 0x1.5be633c1ceff4p-1 21 0 1",
    "qagpe 1 0.5 1.0 0.0 1.0 1.49e-08 1.49e-08 50 - | 0x1.6a09e667f3c5ep+1 0x1.7b00000000000p-42 483 0 12",
    "qagpe 1 0.5 1.0 1.0 0.0 1.49e-08 1.49e-08 50 0.25 | -0x1.6a09e667f3bd3p+1 0x1.b400000000000p-45 252 0 7",
    "qagpe 1 0.5 1.0 0.0 1.0 1.49e-08 1.49e-08 50 -0.5 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe 1 0.5 1.0 0.0 1.0 1.49e-08 1.49e-08 1 0.25 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagpe 1 0.3 1.0 0.0 1.0 1e-300 0.0 50 0.7,0.3 | 0x1.6266e5a399b7bp+1 0x1.8d88000000000p-42 1281 4 32 | 0x1.6266e5a399b80p+1 0x1.8f38000000000p-42 1281 4 32",
    "qagpe 2 0.3 1.0 0.0 1.0 1e-300 0.0 2 0.3 | 0x1.6666666666666p-1 0x1.1800000000000p-47 42 1 2",
    "qagpe 5 1.0 3.0 0.0 1.0 1e-300 0.0 50 0.25,0.5,0.75 | 0x0.0p+0 0x1.3200000000000p-51 462 2 13 | 0x1.880ad6b0000d8p-28 0x1.4cc65a8aa4322p-23 2016 1 50",
    "qagpe 1 0.3 1.0 0.0 1.0 1.49e-08 1.49e-08 2 1.5 | 0x0.0p+0 0x0.0p+0 0 6 0",
    "qagse 1 0.3 1.0 0.3 0.30000000001 1.49e-08 1.49e-08 50 | 0x1.a86432eb79109p-18 0x1.734b5f26e9000p-26 483 3 12",
    "qagpe 1 0.3 1.0 0.3 0.30000000001 1.49e-08 1.49e-08 50 0.3 | 0x1.a86432eb79109p-18 0x1.734b5f26e9000p-26 504 3 13",
    "qagpe 1 1.0 3.0 0.0 10.0 0.001 0.0 50 0.25,0.5,0.75 | 0x1.fffd2de915073p+2 0x1.4833344c8b213p-11 1134 0 29 | 0x1.fffd2de915073p+2 0x1.4833344c8b137p-11 1134 0 29",
    "qagie 2 1.0 3.0 0.0 2 0.0 1e-13 50 | -0x1.0000000000000p+1 0x1.4000000000000p-49 630 5 11 | -0x1.0000000000000p+1 0x1.7000280000000p-30 990 5 17",
    "qagpe 5 0.3 1.0 -1.0 1.0 0.0 1e-13 200 0.7,0.3 | 0x1.6000000000000p-55 0x1.99356cb87ba13p-48 2583 2 63 | 0x1.c000000000000p-56 0x1.9b338ab96e38bp-48 2583 2 63",
    "qagpe 6 0.0 1.0 -1.0 1.0 0.0 1e-13 50 0.7,0.3 | -0x1.0000000000000p-55 0x1.2c587c3c55104p-48 2037 1 50 | -0x1.8000000000000p-55 0x1.2a2dfb435c330p-48 2037 1 50",
    "after 6 0.5 1.0 231 0.0 0.0 10.0 0.0 1e-13 50 | 0x0.0p+0 0x1.8000000000000p-52 2079 1 50 | 0x0.0p+0 0x1.0000000000000p-51 2079 1 50",
    "pattern 6 0.625 5.0 168 0.0,-1.0,0.0,1.0 0.0 1.0 1e-300 1e-13 38 | 0x0.0p+0 0x1.b99968f672cbbp-8 1575 1 38 | -0x1.0000000000000p-58 0x1.b99968f672cc8p-8 1575 1 38"
  });

  //! \brief Splits \p line into its case and its answers, unfused and fused.
  std::istringstream case_of(const std::string& line,
                             std::string&       want_unfused,
                             std::string&       want_fused)
  {
    const auto bar    {line.find('|')};
    const auto second {line.find('|', bar + 1)};
    want_unfused = line.substr(bar + 1, second == std::string::npos ? std::string::npos : second - bar - 1);
    want_fused   = second == std::string::npos ? want_unfused : line.substr(second + 1);
    return std::istringstream {line.substr(0, bar)};
  }

  //! \brief The values listed with commas in \p listed.
  std::vector<double> listed_values(const std::string& listed)
  {
    std::vector<double> values;
    if (listed == "-") { // none
      return values;
    }
    std::istringstream each {listed};
    for (std::string value; std::getline(each, value, ',');) {
      values.push_back(std::strtod(value.c_str(), nullptr));
    }
    return values;
  }

  //! \brief The answer of one \ref paths line's case.
  quadrature_result computed_path(const std::string& line,
                                  bool               fused,
                                  std::string&       want_unfused,
                                  std::string&       want_fused)
  {
    std::istringstream in {case_of(line, want_unfused, want_fused)};
    std::string        kind;
    int                id {};
    double             c  {};
    double             k  {};
    in >> kind >> id >> c >> k;
    quadrature_options options;
    options.fused = fused;
    const integrand plain = [&](double x) { return family(id, c, k, x); };
    if (kind == "qagie") {
      double bound {};
      int    inf   {};
      in >> bound >> inf >> options.absolute_tolerance >> options.relative_tolerance >> options.limit;
      return numerical::quadrature_infinite(plain, bound, inf, options);
    }
    int         count {};
    std::string after;
    if (kind == "after" || kind == "pattern" || kind == "patternpe") {
      in >> count >> after;
    }
    double a {};
    double b {};
    in >> a >> b >> options.absolute_tolerance >> options.relative_tolerance >> options.limit;
    if (kind == "qagpe") {
      std::string points;
      in >> points;
      return numerical::quadrature_breakpoints(plain, a, b, listed_values(points), options);
    }
    if (kind == "qagse") {
      return numerical::quadrature_finite(plain, a, b, options);
    }
    const std::vector<double> later {listed_values(after)};
    int                       calls {0};
    const integrand           counted = [&](double x) {
                                          const int n {calls++};
                                          return n < count ? family(id, c, k, x) : later[static_cast<std::size_t>(n - count) % later.size()];
                                        };
    if (kind == "patternpe") {
      std::string points;
      in >> points;
      return numerical::quadrature_breakpoints(counted, a, b, listed_values(points), options);
    }
    return numerical::quadrature_finite(counted, a, b, options);
  }

  //! \brief The answer of one oracle line's case, computed fused or not.
  quadrature_result computed(const std::string& line,
                             bool               fused,
                             std::string&       want_unfused,
                             std::string&       want_fused)
  {
    std::istringstream in {case_of(line, want_unfused, want_fused)};
    std::string        kind;
    std::string        name;
    in >> kind >> name;
    if (kind == "qagse") {
      double             a {};
      double             b {};
      quadrature_options options;
      in >> a >> b >> options.absolute_tolerance >> options.relative_tolerance >> options.limit;
      options.fused = fused;
      const integrand f = [&](double x) { return finite_integrand(name, x); };
      return numerical::quadrature_finite(f, a, b, options);
    }
    if (kind == "qagie") {
      double             bound {};
      int                inf   {};
      quadrature_options options;
      in >> bound >> inf >> options.absolute_tolerance >> options.relative_tolerance >> options.limit;
      options.fused = fused;
      const integrand f = [&](double x) { return infinite_integrand(name, x); };
      return numerical::quadrature_infinite(f, bound, inf, options);
    }
    std::string         listed;
    quadrature_options  options;
    in >> listed >> options.absolute_tolerance >> options.relative_tolerance >> options.limit;
    options.fused = fused;
    std::vector<double> points;
    std::istringstream  each {listed};
    for (std::string point; std::getline(each, point, ',');) {
      points.push_back(std::strtod(point.c_str(), nullptr));
    }
    const integrand f = [&](double x) { return finite_integrand(name, x); };
    return numerical::quadrature_breakpoints(f, 0.0, 1.0, points, options);
  }

  //! \brief A value, an error, evaluations, a status and intervals as one line: `%a` for the doubles.
  std::string text(double value,
                   double error,
                   int    neval,
                   int    ier,
                   int    last)
  {
    std::array<char, 128> out {};
    static_cast<void>(std::snprintf(out.data(), out.size(), "%a %a %d %d %d", value, error, neval, ier, last));
    return out.data();
  }

  //! \brief \p r as \ref text writes it.
  std::string text(const quadrature_result& r)
  {
    return text(r.value, r.error, r.evaluations, r.status, r.intervals);
  }

  //! \brief The oracle's `value error neval ier last` (Python's hexadecimal floats) as \ref text writes it.
  std::string text(const std::string& want)
  {
    std::istringstream in {want};
    std::string        value;
    std::string        error;
    int                neval {};
    int                ier   {};
    int                last  {};
    in >> value >> error >> neval >> ier >> last;
    return text(std::strtod(value.c_str(), nullptr), std::strtod(error.c_str(), nullptr), neval, ier, last);
  }
} // namespace

TEST(quadrature_answers_as_scipys_quadpack_fused_and_not)
{
  int statuses[8] {};
  for (const std::string_view entry : oracle) {
    const std::string       line {entry};
    std::string             unfused_answer;
    std::string             fused_answer;
    const quadrature_result unfused {computed(line, false, unfused_answer, fused_answer)};
    const quadrature_result fused   {computed(line, true, unfused_answer, fused_answer)};
    EXPECT_EQ(line + " -> " + text(unfused), line + " -> " + text(unfused_answer));
    EXPECT_EQ(line + " -> " + text(fused), line + " -> " + text(fused_answer));
    ++statuses[unfused.status];
  }
  // every status QUADPACK reports among the cases but the 3 of a subinterval too small and the 7 of the weighted rules
  for (const int status : {0, 1, 2, 4, 5, 6}) {
    EXPECT(statuses[status] > 0);
  }
}

TEST(quadratures_reach_quadpacks_rarer_paths_as_scipy)
{
  for (const std::string_view entry : paths) {
    const std::string line {entry};
    std::string       unfused_answer;
    std::string       fused_answer;
    // computed first: the call fills the answers, and a compiler may take a check's operands in either order
    const std::string start   {line + " -> "};
    const std::string unfused {text(computed_path(line, false, unfused_answer, fused_answer))};
    const std::string fused   {text(computed_path(line, true, unfused_answer, fused_answer))};
    EXPECT_EQ(start + unfused, start + text(unfused_answer));
    EXPECT_EQ(start + fused, start + text(fused_answer));
  }
}

TEST(quadratures_refuse_a_limit_below_one_with_nothing_listed)
{
  quadrature_options none;
  none.limit = 0;
  const integrand f = [](double x) { return x; };
  for (const quadrature_result& r : {numerical::quadrature_finite(f, 0.0, 1.0, none), numerical::quadrature_infinite(f, 0.0, 1, none),
                                     numerical::quadrature_breakpoints(f, 0.0, 1.0, {0.5}, none)}) {
    EXPECT_EQ(r.status, 6);
    EXPECT_EQ(r.evaluations, 0);
    EXPECT(r.value == 0.0 && r.error == 0.0);
    EXPECT(r.starts.empty() && r.ends.empty() && r.values.empty() && r.errors.empty() && r.order.empty());
  }
}

TEST(quadrature_lists_grow_with_the_subintervals_where_whole_ones_are_not_asked)
{
  // tolerances out of reach, and many subintervals: the same answers and lists, without the room the limit would take
  const integrand           wild = [](double x) { return std::floor(7.3 * x) + std::sqrt(std::abs(x - 0.3)); };
  const integrand           away = [](double x) { return (2.0 + std::floor(3.0 / (1.0 + x))) / (1.0 + (x * x)); };
  const std::vector<double> many {[] {
                                    std::vector<double> points;
                                    for (int i {1}; i < 40; ++i) {
                                      points.push_back(i / 40.0);
                                    }
                                    return points;
                                  }()};
  const auto               answers = [&](bool whole, int limit) {
                                       const quadrature_options options {0.0, 1e-13, limit, false, whole};
                                       const auto               waves   {numerical::quadrature_oscillatory(wild, 0.0, 1.0, 9.0, 1, 1, 50, options)};
                                       return std::vector<std::pair<quadrature_result, std::vector<int>>> {
                                         {numerical::quadrature_finite(wild, 0.0, 1.0, options), {}},
                                         {numerical::quadrature_infinite(away, 0.0, 1, options), {}},
                                         {numerical::quadrature_breakpoints(wild, 0.0, 1.0, {0.5}, options), {}},
                                         {numerical::quadrature_breakpoints(wild, 0.0, 1.0, many, options), {}},
                                         {numerical::quadrature_cauchy(wild, 0.0, 1.0, 0.55, options), {}},
                                         {numerical::quadrature_algebraic(wild, 0.0, 1.0, 0.5, -0.5, 1, options), {}},
                                         {waves, waves.moment_levels}};
                                     };
  std::size_t longest {0};
  for (const int limit : {2, 15, 16, 17, 45, 1000}) {
    const auto whole      {answers(true, limit)};
    const auto short_ones {answers(false, limit)};
    for (std::size_t i {0}; i < whole.size(); ++i) {
      const auto&       [all, levels] = whole[i];
      const auto&       [made, held]  = short_ones[i];
      const std::size_t size {made.starts.size()};
      const auto        same = [&](const auto& long_list, const auto& list) {
                                 return list.size() == size && std::equal(list.begin(), list.end(), long_list.begin())
                                        && std::all_of(long_list.begin() + static_cast<std::ptrdiff_t>(size), long_list.end(), [](auto e) { return e == 0; });
                               };
      longest = std::max(longest, static_cast<std::size_t>(made.intervals));
      EXPECT(made.value == all.value && made.error == all.error && made.status == all.status && made.intervals == all.intervals);
      EXPECT_EQ(all.starts.size(), static_cast<std::size_t>(limit));
      EXPECT(size >= static_cast<std::size_t>(made.intervals) && size <= std::max<std::size_t>(16, 2 * static_cast<std::size_t>(made.intervals)));
      EXPECT(same(all.starts, made.starts) && same(all.ends, made.ends) && same(all.values, made.values) && same(all.errors, made.errors));
      EXPECT(same(all.order, made.order) && (levels.empty() || same(levels, held)) && (all.levels.empty() || same(all.levels, made.levels)));
    }
  }
  EXPECT(longest > 32);
}

TEST(quadrature_lists_hold_the_subintervals_as_scipys)
{
  // ∫₀¹ 1/√x: bisected toward 0, the intervals by decreasing error, their sum the value
  quadrature_options      options;
  const integrand         f = [](double x) { return x > 0.0 ? 1.0 / std::sqrt(x) : 0.0; };
  const quadrature_result r {numerical::quadrature_finite(f, 0.0, 1.0, options)};
  EXPECT_EQ(r.status, 0);
  EXPECT_EQ(r.starts.size(), std::size_t {50});
  double smallest {1.0};
  for (int i {0}; i < r.intervals; ++i) {
    smallest = std::min(smallest, r.starts[static_cast<std::size_t>(i)]);
    EXPECT(r.starts[static_cast<std::size_t>(i)] < r.ends[static_cast<std::size_t>(i)]);
  }
  EXPECT_EQ(smallest, 0.0);
  for (int i {1}; i < r.intervals && i < 25; ++i) {
    EXPECT(r.errors[static_cast<std::size_t>(r.order[static_cast<std::size_t>(i - 1)])] >= r.errors[static_cast<std::size_t>(r.order[static_cast<std::size_t>(i)])]);
  }
}

namespace {

  //! \brief The weighted rules' cases (`qawce`, `qawse`, `qawoe`, `qawfe`): `rule family c k N pattern epsabs epsrel
  //!        limit a b p1 p2 p3`, the integrand turning to `pattern` from its N-th call (never for a negative N) |
  //!        SciPy's x86-64 answer (unfused, glibc's libm) | its arm64 macOS answer (fused, Apple's libm) | `u` where the
  //!        unfused answer holds under either libm, `f` where the fused one does. Their weights and moments call cos,
  //!        sin, log and pow, each libm's own: the answers hold to the bit under the oracle's libm, and to the
  //!        estimated error elsewhere.
  constexpr auto weighted = std::to_array<std::string_view>({
    "qawfe 21 0.0 1.0 -1 0.0 1e-10 0.0 200 0.0 0.0 25.0 1.0 3.0 | 0x1.00b03e68d8a4bp-2 0x1.60de41c55ce79p-10 615 1 3 | 0x1.00b03e68d8a31p-2 0x1.60de41c5607ccp-10 615 1 3 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1e-10 0.0 200 0.0 1.0 -0.9 -0.9 4.0 | 0x1.11531bf4bdb32p+2 0x1.45afc6d82bf17p-32 6520 1 200 | 0x1.11531bf4bdb35p+2 0x1.45afe6f7dc84bp-32 6520 1 200 | ",
    "qawce 23 0.0 1.0 -1 0.0 0.0 1e-13 50 2.0 0.0 1.0 0.0 0.0 | -0x1.5a00000000000p-51 0x1.1542457337d40p-46 1505 1 50 | -0x1.9000000000000p-51 0x1.1542457337d40p-46 1505 1 50 | uf",
    "qawfe 20 0.0 1.0 -1 0.0 1e-10 0.0 200 0.0 0.0 0.5 2.0 50.0 | -0x1.a0ab9a8f911c6p+19 0x1.20053a73e1dc3p+26 960 7 12 | -0x1.a0ab9a8f911c7p+19 0x1.20053a73e1dc3p+26 960 7 12 | f",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 2 0.0 1.0 -0.5 0.0 2.0 | -0x1.efe5462f2658ep+1 0x1.cba3983669ccap-42 40 1 2 | -0x1.efe5462f2658ep+1 0x1.cba3fc9afddf6p-42 40 1 2 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 1.49e-08 0.0 50 0.0 0.0 0.0 1.0 50.0 | 0x1.921fb54442d18p+0 0x1.1b6e617d80000p-32 45 0 1 | 0x1.921fb54442d18p+0 0x1.1b6e617d80000p-32 45 0 1 | uf",
    "qawoe 2 0.3 1.0 -1 0.0 0.0 1e-13 50 0.0 1.0 -7.0 1.0 0.0 | -0x1.e2addab667211p-6 0x1.c1cedf0000000p-48 715 2 24 | -0x1.e2addab667219p-6 0x1.c147530000000p-48 715 2 24 | ",
    "qawfe 19 0.0 1.0 -1 0.0 1.49e-08 0.0 2 0.0 0.0 0.5 1.0 50.0 | 0x1.e7c8dae6e4869p-1 0x1.9f00dc5eccfa1p-9 195 7 11 | 0x1.e7c8dae6e4869p-1 0x1.9f00dc5eccfa3p-9 195 7 11 | ",
    "qawce 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 1 2.0 0.0 1.0 0.0 0.0 | 0x1.e97028ee60ea6p-1 0x1.ac50086b00000p-21 25 1 1 | 0x1.e97028ee60ea5p-1 0x1.ac50086900000p-21 25 1 1 | uf",
    "qawfe 20 0.0 1.0 -1 0.0 1e-10 0.0 200 0.0 0.0 0.5 1.0 50.0 | 0x1.9fffffff729bcp+6 0x1.f93cc005ca815p-21 435 7 21 | 0x1.9fffffff72753p+6 0x1.af26356c171e3p-20 495 7 25 | ",
    "qawce 2 0.3 1.0 -1 0.0 1e-10 0.0 200 -1.0 2.0 0.3 0.0 0.0 | 0x1.201d2bc20f8b4p+5 0x1.488a26918e380p-9 3845 3 97 | 0x1.201d2bc20f8b4p+5 0x1.488a26918efe2p-9 3845 3 97 | uf",
    "qawfe 23 0.0 1.0 -1 0.0 1.49e-08 0.0 1 0.0 0.0 0.5 1.0 50.0 | 0x1.fed592f99576ap-49 0x1.a855bca84c1fap-40 90 7 6 | 0x1.edd814affc4efp-49 0x1.a82016c68a7fep-40 90 7 6 | ",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 -0.5 0.0 1.0 | 0x1.bbe3e22647daap+0 0x1.6eb25f97f97cap-45 40 0 2 | 0x1.bbe3e22647daap+0 0x1.6eaf4a226b1a4p-45 40 0 2 | uf",
    "qawce 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 -0.5 0.0 5.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 -0.5 3.0 | -0x1.2029524f759d7p+1 0x1.3743517d8742ep-43 40 0 2 | -0x1.2029524f759d7p+1 0x1.3742c79fbe4bep-43 40 0 2 | uf",
    "qawoe 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.5 3.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawoe 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 -7.0 2.0 0.0 | -0x1.761fed81698b2p-4 0x1.aa00f6581e25bp-39 25 0 0 | -0x1.761fed81698b1p-4 0x1.aa00f6581e25bp-39 25 0 0 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 1.49e-08 0.0 50 0.0 0.0 0.0 1.0 2.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 1.49e-08 0.0 50 0.0 0.0 0.5 1.0 50.0 | 0x1.e7cd07c4283c5p-1 0x1.107871c8b11a3p-27 270 0 12 | 0x1.e7cd07c4283c5p-1 0x1.107871c8b11a3p-27 270 0 12 | uf",
    "qawoe 2 0.3 1.0 -1 0.0 0.0 1e-13 50 0.0 10.0 25.0 2.0 0.0 | 0x1.14f2828d87d64p-8 0x1.3100000000000p-50 1505 3 47 | 0x1.14f2828d87d62p-8 0x1.3100000000000p-50 1505 3 47 | uf",
    "qawse 18 0.75 6.0 -1 1.0,-1.0,-1.0,0.0,0.0,1.0 1e-300 1e-13 1000 0.0 10.0 0.8999999999999998 -0.9 1.0 | 0x1.f81c88197bccep+5 0x1.006fc9baccf9cp+3 1550 3 51 | 0x1.f81c88197bccep+5 0x1.006fc9baccfa6p+3 1550 3 51 | uf",
    "qawoe 4 0.5 22.0 -1 0.0,0.0,0.0,1.0,0.0,-1.0,-1.0,0.0,-1.0 1e-10 0.0 1000 0.0 1.0 -54.5 2.0 0.0 | 0x1.3421d61e87ad0p+4 0x1.08c4a0bb4c1f3p-24 4095 5 132 | 0x1.3421d61e87ad1p+4 0x1.08c3afbb4c1f3p-24 3915 5 126 | ",
    "qawse 14 0.625 8.0 150 1.0,0.0,-1.0,-1.0,0.0,1.0,1.0 1e-300 1e-13 1000 0.0 10.0 -0.6000000000000001 0.6 3.0 | 0x1.f499aa5656485p+3 0x1.c3bfa8797fcf3p+2 5960 2 194 | 0x1.f499aa5656485p+3 0x1.c3bfa8797fd02p+2 5960 2 194 | u",
    "qawce 10 -0.125 40.0 195 1.0 1.49e-08 1.49e-08 1000 0.0 10.0 0.5700000000000001 0.0 0.0 | 0x1.672b800052b89p+1 nan 2495 2 82 | 0x1.672b800052b88p+1 nan 2315 2 76 | uf",
    "qawfe 18 0.0 15.0 195 0.0,0.0 1e-300 0.0 10 0.0 0.0 32.75 2.0 23.0 | 0x1.fffffffffffffp+1023 0x1.6b10274193000p-47 525 7 3 | 0x1.fffffffffffffp+1023 0x1.19090e606a000p-48 525 7 3 | uf",
    "qawfe 6 1.0 31.0 270 0.0 1e-300 0.0 50 0.0 0.0 -63.5 1.0 26.0 | 0x1.fffffffffffffp+1023 0x1.8000000000000p-57 1325 7 3 | 0x1.fffffffffffffp+1023 0x1.0000000000000p-55 1925 7 3 | uf",
    "qawce 13 0.5 25.0 -1 0.0,1.0,0.0,0.0,-1.0,1.0 0.0 1e-13 200 0.0 10.0 24.5 0.0 0.0 | -0x1.9276de2b8b7cfp+3 0x1.ce2f88f689eb0p-41 1275 0 43 | -0x1.9276de2b8b7cfp+3 0x1.ce3f7af68c810p-41 1275 0 43 | uf",
    "qawoe 6 -0.25 27.0 -1 1.0,0.0,-1.0,1.0,-1.0,0.0 1e-300 1e-13 50 0.0 10.0 -43.75 1.0 0.0 | -0x1.1b898844d9a72p-3 0x1.76feaeada6ae2p-1 2235 1 50 | -0x1.1b898844d9a73p-3 0x1.76feaeada6ae2p-1 2235 1 50 | uf",
    "qawse 13 0.625 12.0 -1 1.0,1.0,-1.0,-1.0 0.001 0.0 200 0.0 10.0 0.29999999999999993 -1.1102230246251565e-16 4.0 | 0x1.d262c260d9180p+7 0x1.b980000000000p-39 170 0 5 | 0x1.d262c260d9180p+7 0x1.be7c000000000p-39 170 0 5 | uf",
    "qawfe 5 0.75 3.0 240 0.0,1.0 1e-300 0.0 10 0.0 0.0 -3.75 2.0 42.0 | -0x1.4ef3f0eddd610p+4 0x1.5caa994dcc8bep+5 14910 1 42 | -0x1.4ef3f0eddd610p+4 0x1.5caa994dcc8bcp+5 14910 1 42 | uf",
    "qawce 17 0.0 6.0 120 -1.0,-1.0,0.0,0.0,-1.0 1e-300 1e-13 1000 0.0 10.0 20.1 0.0 0.0 | 0x1.603d7e9b66553p-9 0x1.c33f24d1d45bcp-6 29985 1 1000 | 0x1.603d7e9b66556p-9 0x1.c33f24d1d55bcp-6 29985 1 1000 | uf",
    "qawfe 11 0.125 6.0 -1 0.0,1.0,0.0,0.0,0.0,-1.0,0.0 0.001 0.0 200 0.0 0.0 71.25 2.0 15.0 | 0x1.1ae5264e42d0cp+0 0x1.c5746e4665000p-11 1275 0 9 | 0x1.1ae5264e42d12p+0 0x1.c5746e4665000p-11 1275 0 9 | f",
    "qawfe 10 1.375 13.0 90 0.0 0.5 0.0 10 0.0 0.0 -71.75 2.0 62.0 | -0x0.0p+0 0x0.0p+0 485 7 3 | -0x0.0p+0 0x0.0p+0 485 7 3 | uf",
    "qawoe 15 0.25 33.0 0 0.0,-1.0,0.5,1.0,-1.0,-1.0,0.5,0.0,0.0 1.49e-08 1.49e-08 50 0.0 10.0 0.25 2.0 0.0 | -0x1.b3df0095213f7p-3 0x1.53fb64a2990aep-2 1485 5 50 | -0x1.b3df009521406p-3 0x1.53fb64a2990a4p-2 1485 5 50 | ",
    "qawoe 2 1.375 10.0 0 0.5,1.0,-1.0 0.0 1e-13 200 0.0 10.0 -77.0 2.0 0.0 | -0x1.2e9e6e348c70ep-3 0x1.b3d0416e85930p-1 2825 2 57 | -0x1.2e9e6e348c6ffp-3 0x1.b3d0416e8592dp-1 2825 2 57 | ",
    "qawoe 5 0.5 16.0 0 0.0,0.0,-1.0,-1.0,1.0,1.0,0.0,1.0 0.001 0.0 1000 0.0 1.0 -94.75 2.0 0.0 | -0x1.5a8444c7920b1p-3 0x1.1d0a6b45d15e0p-1 30295 5 1000 | -0x1.5a8444c792073p-3 0x1.1d0a6b45d15b2p-1 30295 5 1000 | ",
    "qawse 9 0.125 3.0 -1 0.5 0.001 0.0 50 0.0 1.0 -0.9 -1.1102230246251565e-16 2.0 | nan nan 710 2 22 | nan nan 710 2 22 | uf",
    "qawoe 6 0.5 1.0 125 0.0 0.0 1e-13 50 0.0 10.0 0.05 2.0 0.0 | 0x0.0p+0 0x1.c000000000000p-53 1485 1 50 | 0x0.0p+0 0x1.c000000000000p-53 1485 1 50 | uf",
    "qawfe 25 0.0 0.7853981633974483 -1 0.0 1e-300 0.0 1 0.0 0.0 0.7853981633974483 1.0 12.0 | 0x1.0d80f481d395ap+2 0x1.32cb79dc7361ap+3 180 1 12 | 0x1.0d80f481d395ap+2 0x1.32cb79dc7361ap+3 180 1 12 | uf",
    "qawoe 19 0.0 1.0 -1 0.0 0.0 1e-13 200 0.0 10.0 25.0 1.0 2.0 | 0x1.7f76bb3ab71e8p-5 0x1.39d27500b1128p-49 475 0 10 | 0x1.7f76bb3ab71e7p-5 0x1.38b028266aaa0p-49 475 0 10 | uf",
    "qawce 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 1 0.0 1.0 0.3 0.0 0.0 | 0x1.f21aeeb923004p-3 0x1.61c9074000000p-29 25 1 1 | 0x1.f21aeeb923003p-3 0x1.61c9070000000p-29 25 1 1 | uf",
    "qawse 19 0.0 1.0 -1 0.0 0.0 1e-30 50 0.0 1.0 -0.5 0.0 1.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 0.0 1e-13 50 0.0 1.0 -0.5 0.0 1.0 | 0x1.bbe3e22647daap+0 0x1.6eb25f97f97cap-45 40 0 2 | 0x1.bbe3e22647daap+0 0x1.6eaf4a226b1a4p-45 40 0 2 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 1.49e-08 0.0 50 0.0 0.0 0.0 2.0 50.0 | 0x0.0p+0 0x0.0p+0 0 0 1 | 0x0.0p+0 0x0.0p+0 0 0 1 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 1e-307 0.0 50 0.0 0.0 3.0 1.0 50.0 | 0x1.4054358823e80p-4 0x1.f3be35f344a95p-22 1920 1 50 | 0x1.4054358823e80p-4 0x1.f3be35f349a77p-22 1920 1 50 | uf",
    "qawoe 26 2.0 -0.3125 -1 -1.0,0.0,1.0,-1.0,-1.0,0.0,0.5,1.0,0.5,1.0 1e-300 1e-13 33 0.0 8.0 0.3125 2.0 0.0 | -0x1.17a01092e3ff3p-3 0x1.48097afcb6613p+2 975 1 33 | 0x0.0p+0 0x1.7e28ada610e23p-1 975 5 33 | uf",
    "qawoe 26 2.0 0.4375 -1 0.0,1.0,1.0,0.5,0.0,0.5,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,0.0,0.5,1.0,-1.0,0.0,1.0,0.0,-1.0,0.0,0.5,-1.0,1.0,0.5,1.0,-1.0,1.0 1e-12 0.0 62 0.0 8.0 0.4375 1.0 0.0 | -0x1.3b13b13b13b14p-57 0x1.2fb250bb884bcp-4 1845 1 62 | -0x1.6666666666666p-54 0x1.2fb250bb884b4p-4 1845 1 62 | ",
    "qawce 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawce 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 1.0 0.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 -1.0 0.0 1.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 -1.0 1.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 1 0.0 1.0 0.0 0.0 1.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 2 0.0 1.0 0.0 0.0 1.0 | 0x1.f7bb3814ae6fcp+0 0x1.52384dd9bf1f4p-1 30 1 2 | 0x1.f7bb3814ae6fcp+0 0x1.52384dd9bf1f5p-1 30 1 2 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.3 2.0 | -0x1.eb8d5f6461a02p+1 0x1.f13845836a95ep-24 1970 1 50 | -0x1.eb8d5f6461a02p+1 0x1.f138457c3846ap-24 1970 1 50 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.0 4.0 | 0x1.2ba1b6b7169afp-1 0x1.5e7e4fbc7329ep-27 450 0 12 | 0x1.2ba1b6b7169afp-1 0x1.5e7e4fbc7309ep-27 450 0 12 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.0 3.0 | -0x1.3a37a020bfd09p+0 0x1.721efc1ef7370p-27 430 0 15 | -0x1.3a37a020bfd09p+0 0x1.721efc1fad5acp-27 430 0 15 | uf",
    "qawse 21 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.3 0.2 4.0 | 0x1.77606f8c97c91p-2 0x1.fc3ed9d0268e4p-28 290 0 8 | 0x1.77606f8c97c91p-2 0x1.fc3ed9d02a1c4p-28 290 0 8 | uf",
    "qawse 19 0.0 1.0 -1 0.0 1.49e-08 1.49e-08 50 0.0 1.0 0.0 0.3 4.0 | 0x1.d1a071288a367p-3 0x1.9369d45d37608p-46 50 0 2 | 0x1.d1a071288a367p-3 0x1.9369d45d37608p-46 50 0 2 | uf",
    "qawoe 19 0.0 1.0 -1 0.0 0.0 1e-30 50 0.0 1.0 3.0 1.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawce 19 0.0 1.0 -1 0.0 0.0 1e-30 50 0.0 1.0 0.5 0.0 0.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawfe 19 0.0 1.0 -1 0.0 0.0 0.0 50 0.0 0.0 3.0 1.0 50.0 | 0x0.0p+0 0x0.0p+0 0 6 0 | 0x0.0p+0 0x0.0p+0 0 6 0 | uf",
    "qawfe 24 18.849554921538758 28.27433488230814 -1 0.0 1.49e-08 0.0 50 0.0 0.0 1.0 1.0 50.0 | 0x1.5bdf02239b039p-2 0x1.0dfaecde4fb38p-28 595 0 13 | 0x1.5bdf02239b039p-2 0x1.0dfaebf499f48p-28 595 0 13 | uf"
  });

  //! \brief What a weighted rule answers: its value, error, evaluations, status and intervals (cycles for `qawfe`).
  struct answer
  {
    double value;
    double error;
    int    evaluations;
    int    status;
    int    intervals;
  };

  //! \brief The answer of one \ref weighted case.
  answer computed_weighted(const std::string& key,
                           bool               fused)
  {
    std::istringstream in    {key};
    std::string        rule;
    int                id    {};
    double             c     {};
    double             k     {};
    int                count {};
    std::string        pattern;
    quadrature_options options;
    double             a  {};
    double             b  {};
    double             p1 {};
    double             p2 {};
    double             p3 {};
    in >> rule >> id >> c >> k >> count >> pattern >> options.absolute_tolerance >> options.relative_tolerance >> options.limit >> a >> b >> p1 >> p2
    >> p3;
    options.fused = fused;
    const std::vector<double> later {listed_values(pattern)};
    int                       calls {0};
    const integrand           f = [&](double x) {
                                    const int n {calls++};
                                    if (id == 25) {
                                      return alternating(n, x, k);
                                    }
                                    if (id == 26) {
                                      return controlled(n, x, static_cast<int>(c), k, later);
                                    }
                                    return (count < 0 || n < count) ? family(id, c, k, x) : later[static_cast<std::size_t>(n - count) % later.size()];
                                  };
    const auto of = [](const quadrature_result& r, int intervals) { return answer {.value = r.value, .error = r.error, .evaluations = r.evaluations, .status = r.status, .intervals = intervals}; };
    if (rule == "qawce") {
      const quadrature_result r {numerical::quadrature_cauchy(f, a, b, p1, options)};
      return of(r, r.intervals);
    }
    if (rule == "qawse") {
      const quadrature_result r {numerical::quadrature_algebraic(f, a, b, p1, p2, static_cast<int>(p3), options)};
      return of(r, r.intervals);
    }
    if (rule == "qawoe") {
      const int                           maxp1 {p3 > 0.0 ? static_cast<int>(p3) : 50};
      const numerical::oscillatory_result r     {numerical::quadrature_oscillatory(f, a, b, p1, static_cast<int>(p2), 1, maxp1, options)};
      return of(r, r.intervals);
    }
    const numerical::fourier_result r {numerical::quadrature_fourier(f, a, p1, static_cast<int>(p2), static_cast<int>(p3), 50, options)};
    return of(r, r.cycles);
  }

  //! \brief Whether \p r answers \p want to the bit under the oracle's libm (\p exact), else to its estimated error.
  void expect_answer(const std::string& line,
                     const answer&      r,
                     const std::string& want,
                     bool               exact)
  {
    if (exact) {
      EXPECT_EQ(line + " -> " + text(r.value, r.error, r.evaluations, r.status, r.intervals), line + " -> " + text(want));
      return;
    }
    std::istringstream in {want};
    std::string        value;
    std::string        error;
    int                neval {};
    int                ier   {};
    in >> value >> error >> neval >> ier;
    if (ier == 0) {
      const double expected  {std::strtod(value.c_str(), nullptr)};
      const double tolerance {std::max(4.0 * std::strtod(error.c_str(), nullptr), 1e-14 * std::abs(expected))};
      EXPECT(std::abs(r.value - expected) <= tolerance);
    }
  }
} // namespace

TEST(weighted_quadratures_answer_as_scipys_quadpack)
{
  for (const std::string_view entry : weighted) {
    const std::string  line  {entry};
    std::istringstream parts {line};
    std::string        key;
    std::string        unfused_answer;
    std::string        fused_answer;
    std::string        portable;
    std::getline(parts, key, '|');
    std::getline(parts, unfused_answer, '|');
    std::getline(parts, fused_answer, '|');
    std::getline(parts, portable);
#if defined(__GLIBC__)
    // glibc's libm, the x86-64 oracle's: the unfused answers to the bit, the fused ones where they hold under either
    const bool unfused_exact {true};
    const bool fused_exact   {portable.find('f') != std::string::npos};
#elif defined(__APPLE__)
    // Apple's libm, the arm64 oracle's: the fused answers to the bit, the unfused ones where they hold under either
    const bool unfused_exact {portable.find('u') != std::string::npos};
    const bool fused_exact   {true};
#else
    const bool unfused_exact {false};
    const bool fused_exact   {false};
#endif
    expect_answer(line, computed_weighted(key, false), unfused_answer, unfused_exact);
    expect_answer(line, computed_weighted(key, true), fused_answer, fused_exact);
  }
}

TEST(weighted_quadratures_refuse_a_limit_below_one_and_invalid_weights)
{
  quadrature_options none;
  none.limit = 0;
  const integrand f = [](double x) { return x; };
  EXPECT_EQ(numerical::quadrature_cauchy(f, 0.0, 1.0, 0.5, none).status, 6);
  EXPECT(numerical::quadrature_cauchy(f, 0.0, 1.0, 0.5, none).starts.empty());
  EXPECT_EQ(numerical::quadrature_algebraic(f, 0.0, 1.0, 0.5, 0.5, 1, none).status, 6);
  EXPECT(numerical::quadrature_algebraic(f, 0.0, 1.0, 0.5, 0.5, 1, none).order.empty());
  EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 1.0, 3.0, 1, 1, 50, none).status, 6);
  EXPECT(numerical::quadrature_oscillatory(f, 0.0, 1.0, 3.0, 1, 1, 50, none).moment_levels.empty());
  EXPECT_EQ(numerical::quadrature_fourier(f, 0.0, 3.0, 1, 50, 50, none).status, 6);
  quadrature_options options;
  EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 1.0, 3.0, 3, 1, 50, options).status, 6);
  EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 1.0, 3.0, 1, 0, 50, options).status, 6);
  EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 1.0, 3.0, 1, 1, 0, options).status, 6);
  EXPECT_EQ(numerical::quadrature_algebraic(f, 1.0, 0.0, 0.5, 0.5, 1, options).status, 6);
  EXPECT_EQ(numerical::quadrature_fourier(f, 0.0, 3.0, 3, 50, 50, options).status, 6);
}

TEST(oscillatory_moments_carry_from_one_call_to_the_next)
{
  // qawoe's icall 2: the moments a first call computed serve a second over the same width
  const integrand             f = [](double x) { return 1.0 / (1.0 + (x * x)); };
  quadrature_options          options;
  const auto                  first {numerical::quadrature_oscillatory(f, 0.0, 10.0, 25.0, 1, 1, 50, options)};
  const auto                  again {numerical::quadrature_oscillatory(f, 0.0, 10.0, 25.0, 1, 2, 50, options, &first)};
  EXPECT(first.momcom > 0);
  EXPECT_EQ(again.momcom, first.momcom);
  EXPECT(again.value == first.value && again.error == first.error);
  // moments that do not fit the table are refused, never read past its end
  for (const int momcom : {-1, 50, 1000}) {
    numerical::oscillatory_result wrong {first};
    wrong.momcom = momcom;
    EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 10.0, 25.0, 1, 2, 50, options, &wrong).status, 6);
  }
  EXPECT_EQ(numerical::quadrature_oscillatory(f, 0.0, 10.0, 25.0, 1, 2, 21, options, &first).status, 6);
}

TEST(fourier_quadrature_takes_a_frequency_past_every_integer)
{
  // |∫₀^∞ cos(ωx) / (1 + x²) dx| = (π / 2) e^{−ω}: nothing left at such ω
  const integrand    f = [](double x) { return 1.0 / (1.0 + (x * x)); };
  quadrature_options options;
  options.relative_tolerance = 0.0;
  for (const double omega : {1e10, -1e10, 1e12}) {
    const numerical::fourier_result r {numerical::quadrature_fourier(f, 0.0, omega, 1, 50, 50, options)};
    EXPECT_EQ(r.status, 0);
    EXPECT(std::abs(r.value) <= options.absolute_tolerance);
  }
}

TEST(fourier_quadrature_of_nans_stays_within_wynns_table)
{
  // each cycle's NaN adds a sum that the epsilon algorithm never folds: more cycles than its table has places
  const integrand    f = [](double) { return quiet; };
  quadrature_options options;
  for (const int cycles : {40, 60, 200}) {
    const numerical::fourier_result r {numerical::quadrature_fourier(f, 0.0, 1.0, 1, cycles, 50, options)};
    EXPECT(std::isnan(r.value));
    EXPECT(r.status != 0);
    EXPECT_EQ(r.cycles, cycles);
  }
}
