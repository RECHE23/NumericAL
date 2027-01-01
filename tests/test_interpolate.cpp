// The piecewise polynomials and the cubic interpolants against SciPy (1.18, x86-64, scipy-openblas: no multiply-add
// fused): every coefficient of each interpolant of five points, each boundary condition, PCHIP, Akima and makima,
// real and complex, to the bit; a polynomial's values and derivatives, antiderivatives and integrals where they are
// exact; SciPy's fused and rounded answers of a cubic's derivative; the interval search against the last breakpoint not
// past the point; each extrapolation, breakpoints rising and falling; NaN's bits; one thread against all; views; the
// refusals.

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {

  using numerical::extrapolation;
  using numerical::piecewise_polynomial;
  using numerical::tensor;
  using C     = std::complex<double>;
  using shape = std::vector<std::size_t>;

  constexpr double infinite   {std::numeric_limits<double>::infinity()};
  constexpr double quiet      {std::numeric_limits<double>::quiet_NaN()};

  //! \brief Whether \p a and \p b hold the same bits.
  bool same(double a,
            double b)
  {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
  }

  bool same(const C& a,
            const C& b)
  {
    return same(a.real(), b.real()) && same(a.imag(), b.imag());
  }

  //! \brief Whether the elements of \p t hold the bits of \p want, in row-major order.
  template <typename T>
  bool holds(const tensor<T>&      t,
             const std::vector<T>& want)
  {
    if (t.size() != want.size()) {
      return false;
    }
    const tensor<T> flat {t.contiguous() ? t : t.materialized()};
    for (std::size_t i {0}; i < want.size(); ++i) {
      if (!same(flat.origin()[i], want[i])) {
        return false;
      }
    }
    return true;
  }

  //! \brief SciPy's coefficients (`c.reshape(4, -1)`, row-major) of the interpolants of `oracle.py`.
  const std::map<std::string, std::vector<double>>& real_oracle()
  {
    static const std::map<std::string, std::vector<double>> values {
      {"not_a_knot", {0x1.044e798a49b80p-5, 0x1.044e798a49b00p-5, -0x1.2a59007a7f490p+1, -0x1.2a59007a7f47fp+1, 0x1.c1654892bdce0p+0, 0x1.d9cca3f7b4b74p+0, 0x1.fe67ad0f27148p+0, -0x1.80a3546056c56p+0, -0x1.3261ef17c406fp+2, -0x1.2e55cfd49d968p+0, 0x1.257e2a6d6b069p+2, 0x1.3536b58345105p+2, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"clamped", {0x1.9555555555552p+1, -0x1.c71c71c71c715p-3, -0x1.d555555555550p+2, 0x1.bda12f684bda1p+1, -0x1.8aaaaaaaaaaa7p+2, 0x1.aaaaaaaaaaaaap+1, 0x1.2aaaaaaaaaaa4p+1, -0x1.1555555555555p+3, -0x1.0000000000000p-49, -0x1.6aaaaaaaaaaaap+1, 0x1.6aaaaaaaaaaabp+2, 0x1.4000000000000p+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"natural", {0x1.5e824b3d7a090p-1, 0x1.8ac180f7f2239p-4, -0x1.6cbb2ecbb2ec8p+2, 0x1.58ccb7eb9c167p+0, 0x0.0p+0, 0x1.06e1b86e1b86dp+1, 0x1.3e64ee90f9934p+1, -0x1.83e64ee90f994p+2, -0x1.d7a092cf5e824p+1, -0x1.a17db4c285f6ep+0, 0x1.4b95900eae565p+2, 0x1.b277487cc9dd2p+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"given", {0x1.ca91d7a91d7a9p+1, -0x1.9fce59fce59f9p-2, -0x1.418d3018d3018p+2, 0x1.198388b4aa525p+0, -0x1.c548ebd48ebd4p+2, 0x1.d523af523af52p+1, 0x1.d67f3967f3960p+0, -0x1.6cb3f9cb3f9cbp+2, 0x1.0000000000000p-1, -0x1.756e2856e2857p+1, 0x1.559364d9364dap+2, 0x1.b4129e4129e41p+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"mixed", {0x1.30a3d70a3d708p-1, -0x1.f7a80308b9171p-5, -0x1.24b17e4b17e40p+1, -0x1.24b17e4b17e51p+1, 0x1.8000000000008p-2, 0x1.147ae147ae149p+1, 0x1.e222222222220p+0, -0x1.8bf258bf258b2p+0, -0x1.fc28f5c28f5c3p+1, -0x1.6f5c28f5c28f5p+0, 0x1.2851eb851eb84p+2, 0x1.3317e4b17e4b3p+2, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"periodic", {0x1.4e1227f179a58p-1, 0x1.0816728c4bec7p-4, -0x1.3dbb01d0cb590p+2, 0x1.27c7389d21d60p+0, 0x1.cb8337f41db20p-4, 0x1.08e9b7b4bc29ap+1, 0x1.2e0cdfd076d70p+1, -0x1.459212d0f599ep+2, -0x1.e1e0a3bbff56fp+1, -0x1.9535a48f447f6p+0, 0x1.43eb888015208p+2, 0x1.d94b6e1770126p+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"periodic4", {0x1.9364d9364d936p+1, -0x1.45d1745d1745dp+0, -0x1.3e0f83e0f83e0p+1, -0x1.4ba2e8ba2e8bap+2, 0x1.11745d1745d17p+2, -0x1.745d1745d1748p+0, -0x1.f07c1f07c1f09p-1, -0x1.e0f83e0f83e0fp+0, 0x1.2c9b26c9b26cap+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1}},
      {"periodic3", {0x1.fffffffffffffp+1, -0x1.5555555555555p+1, -0x1.7ffffffffffffp+2, 0x1.8000000000000p+2, -0x1.0000000000001p+0, -0x1.0000000000001p+0, 0x1.0000000000000p+0, -0x1.0000000000000p+1}},
      {"two", {0x0.0p+0, 0x0.0p+0, -0x1.8000000000000p+1, 0x1.0000000000000p+0}},
      {"three_natural", {0x1.ddddddddddde0p-1, -0x1.3e93e93e93e95p-1, 0x0.0p+0, 0x1.6666666666666p+1, -0x1.f777777777778p+1, -0x1.2222222222222p+0, 0x1.0000000000000p+0, -0x1.0000000000000p+1}},
      {"pchip", {0x1.2222222222224p+0, -0x1.13d32daef9f79p-2, -0x1.d1745d1745d18p+4, -0x1.2f684bda12f69p+0, 0x1.7777777777770p-1, 0x1.83e0f83e0f83fp+0, 0x1.31745d1745d18p+4, 0x1.0000000000000p-52, -0x1.3777777777777p+2, 0x0.0p+0, 0x1.5d1745d1745d1p+1, 0x0.0p+0, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"pchip_plateau", {-0x1.3333333333334p-1, 0x0.0p+0, 0x0.0p+0, -0x1.2f684bda12f6bp-4, 0x1.99999999999a0p-3, 0x0.0p+0, 0x0.0p+0, 0x1.1c71c71c71c72p-1, 0x1.6666666666666p+0, 0x0.0p+0, 0x0.0p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0}},
      // NOLINTNEXTLINE(modernize-use-std-numbers): SciPy's coefficient, which is not log10(e)
      {"three_start_knot", {-0x1.dddddddddddd0p-2, -0x1.ddddddddddde0p-2, 0x1.bfffffffffffcp+1, 0x1.0cccccccccccep+1, -0x1.8222222222221p+2, -0x1.bbbbbbbbbbbc0p-2, 0x1.0000000000000p+0, -0x1.0000000000000p+1}},
      {"akima_bump", {0x0.0p+0, 0x0.0p+0, -0x1.0c6f82d800000p-20, 0x1.0c6f737300000p-18, -0x1.ffffe6d58da80p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0c6f7e7200000p-19, -0x1.92a72e4600000p-18, 0x1.7ffff583a5c83p+2, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.000010c6f7140p+0, 0x1.000010c6f6874p+0, 0x0.0p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+1, 0x1.800008637bd06p+1, 0x1.0000000000000p+2}},
      {"pchip_flat", {-0x1.3333333333334p-1, 0x0.0p+0, -0x1.0000000000000p+3, 0x0.0p+0, 0x1.99999999999a0p-3, 0x0.0p+0, 0x1.0000000000000p+3, 0x0.0p+0, 0x1.6666666666666p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+1, 0x0.0p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+1}},
      {"akima", {0x1.8e38e38e38e40p-2, -0x1.36ec9c253e192p-2, -0x1.194caace73092p+4, 0x1.57a1c283976abp-1, 0x1.f1c71c71c71c8p+0, 0x1.c072cd847c070p+0, 0x1.9de97efc9352ep+3, -0x1.246ae1d4e700ep+2, -0x1.5555555555556p+2, -0x1.1c71c71c71c68p-2, 0x1.76c657a3bf6c7p+1, 0x1.56a052bf5a816p+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"makima", {0x1.8e38e38e38e3cp+0, -0x1.166bc1166bc0bp-2, -0x1.22086ed53ba20p+4, 0x1.55e6f8091a2b3p+0, -0x1.3e93e93e93ea0p-2, 0x1.a6fc51a6fc516p+0, 0x1.a70d73da40a70p+3, -0x1.5ea61d950c83fp+2, -0x1.0fa4fa4fa4fa5p+2, -0x1.9999999999980p-3, 0x1.75f5f5f5f5f60p+1, 0x1.45f92c5f92c5fp+1, 0x1.0000000000000p+0, -0x1.0000000000000p+1, 0x1.0000000000000p-1, 0x1.8000000000000p+1}},
      {"akima_flat", {0x1.99999999999a0p-4, 0x1.43a2730abee4dp-2, -0x1.c71c71c71c718p+0, 0x1.948b0fcd6ea00p-5, -0x1.1111111111114p-2, -0x1.4dbf86a314dc0p-1, 0x1.5555555555554p+1, 0x1.2f684bda12f40p-4, 0x1.2aaaaaaaaaaabp+0, 0x1.ddddddddddddep-1, 0x1.1c71c71c71c72p+0, 0x1.38e38e38e38e4p+1, 0x0.0p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+1, 0x1.8000000000000p+1}},
      {"makima_two", {0x0.0p+0, 0x0.0p+0, -0x1.8000000000000p+1, 0x1.0000000000000p+0}},
      {"pchip_two", {0x0.0p+0, 0x0.0p+0, -0x1.8000000000000p+1, 0x1.0000000000000p+0}},
    };
    return values;
  }

  const std::map<std::string, std::vector<C>>& complex_oracle()
  {
    static const std::map<std::string, std::vector<C>> values {
      {"complex", {C {0x1.c9b26c9b26c9ap+1, -0x1.9c8253c8253c8p+1}, C {-0x1.9364d9364d92dp-2, 0x1.6b925c0e7b162p+1}, C {-0x1.4f83e0f83e0f0p+2, -0x1.24129e4129e40p+3}, C {0x1.5478ac63fc8d5p+0, 0x1.4d0eff7b9aa26p+0}, C {-0x1.c4d9364d9364cp+2, 0x1.2e4129e4129e4p+2}, C {0x1.d364d9364d934p+1, -0x1.3c8253c8253c7p+2}, C {0x1.e0f83e0f83df8p+0, 0x1.f586fb586fb57p+2}, C {-0x1.7f07c1f07c1f0p+2, -0x1.76b0df6b0df6cp+2}, C {0x1.ffffffffffff5p-2, -0x1.0000000000000p-2}, C {-0x1.764d9364d9365p+1, -0x1.e4129e4129e42p-2}, C {0x1.57c1f07c1f07dp+2, 0x1.ee8ba2e8ba2e9p+1}, C {0x1.a8ba2e8ba2e8cp+1, 0x1.36b0df6b0df6cp+2}, C {0x1.0000000000000p+0, 0x1.0000000000000p-2}, C {-0x1.0000000000000p+1, 0x1.8000000000000p+0}, C {0x1.0000000000000p-1, -0x1.8000000000000p-1}, C {0x1.8000000000000p+1, 0x1.0000000000000p+1}}},
      {"complex_periodic", {C {0x1.4e1227f179a58p-1, -0x1.a44fe2f34a709p+1}, C {0x1.0816728c4bed5p-4, 0x1.768264aef5458p+1}, C {-0x1.3dbb01d0cb590p+2, -0x1.53f8bcd29c244p+3}, C {0x1.27c7389d21d60p+0, 0x1.66fe83b6b735ep+1}, C {0x1.cb8337f41db20p-4, 0x1.3379f9ba58ccap+2}, C {0x1.08e9b7b4bc298p+1, -0x1.42fddab296dc3p+2}, C {0x1.2e0cdfd076d70p+1, 0x1.03d3c3eb88800p+3}, C {-0x1.459212d0f599ep+2, -0x1.f442aea0c36cbp+2}, C {-0x1.e1e0a3bbff56fp+1, -0x1.1520840b3945ep-2}, C {-0x1.9535a48f447f6p+0, -0x1.06af49c78d1f5p-1}, C {0x1.43eb888015208p+2, 0x1.06289a7dc5922p+2}, C {0x1.d94b6e1770126p+1, 0x1.0fdb0718ec5bcp+2}, C {0x1.0000000000000p+0, 0x1.0000000000000p-2}, C {-0x1.0000000000000p+1, 0x1.8000000000000p+0}, C {0x1.0000000000000p-1, -0x1.8000000000000p-1}, C {0x1.8000000000000p+1, 0x1.0000000000000p+1}}},
    };
    return values;
  }

  const std::vector<double>& five_x()
  {
    static const std::vector<double> values {0.0, 1.0, 2.5, 3.0, 4.5};
    return values;
  }

  const std::vector<double>& five_y()
  {
    static const std::vector<double> values {1.0, -2.0, 0.5, 3.0, -1.0};
    return values;
  }

  const std::vector<double>& other_y()
  {
    static const std::vector<double> values {0.25, 1.5, -0.75, 2.0, 0.5};
    return values;
  }

  //! \brief The first \p n points of \p values as a column `(n)`.
  template <typename T>
  tensor<T> column(const std::vector<T>& values,
                   std::size_t           n)
  {
    return tensor<T> {{n}, std::vector<T>(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(n))};
  }

  template <typename T>
  using end              = numerical::spline_end<T>;
  using end_kind         = numerical::spline_end<double>::kind;
  using complex_kind     = numerical::spline_end<C>::kind;

  end<double> given(end_kind k,
                    double   v)
  {
    return end<double> {.condition = k, .value = {v}};
  }

  //! \brief The local cubics of `x³ − 2x + 1` on [0, 1], [1, 2], [2, 4]: about each left end `a`, `(x − a)³ + 3a (x − a)²
  //!        + (3a² − 2)(x − a) + a³ − 2a + 1`, exact in doubles; one column.
  tensor<double> cubic_pieces()
  {
    std::vector<double>         c(12);
    const std::array<double, 3> left {0.0, 1.0, 2.0};
    for (std::size_t i {0}; i < 3; ++i) {
      const double a {left[i]};
      c[i]     = 1.0;
      c[3 + i] = 3.0 * a;
      c[6 + i] = (3.0 * a * a) - 2.0;
      c[9 + i] = (a * a * a) - (2.0 * a) + 1.0;
    }
    return tensor<double> {{4, 3}, c};
  }

  double cubic(double x)
  {
    return (x * x * x) - (2.0 * x) + 1.0;
  }

  double cubic_derivative(double x,
                          int    nu)
  {
    switch (nu) {
      case 0: return cubic(x);
      case 1: return (3.0 * x * x) - 2.0;
      case 2: return 6.0 * x;
      case 3: return 6.0;
      default: return 0.0;
    }
  }

  //! \brief The last breakpoint of the sorted \p x not past \p at (not below it, falling), SciPy's interval.
  std::ptrdiff_t reference_interval(const std::vector<double>& x,
                                    double                     at,
                                    bool                       extrapolate)
  {
    const bool           rising {x.back() >= x.front()};
    const auto           last   {static_cast<std::ptrdiff_t>(x.size()) - 2};
    const double         low    {rising ? x.front() : x.back()};
    const double         high   {rising ? x.back() : x.front()};
    if (std::isnan(at) || ((at < low || at > high) && !extrapolate)) {
      return -1;
    }
    if (at == x.back()) {
      return last;
    }
    if (rising ? at < low : at > high) {
      return 0;
    }
    if (rising ? at > high : at < low) {
      return last;
    }
    std::ptrdiff_t found {0};
    for (std::ptrdiff_t i {0}; i <= last; ++i) {
      if (rising ? x[static_cast<std::size_t>(i)] <= at : x[static_cast<std::size_t>(i)] >= at) {
        found = i;
      }
    }
    return found;
  }
} // namespace

// Each interpolant of `oracle.py`'s five points (and their first two, three, four) holds SciPy's coefficients.
TEST(the_interpolants_hold_scipys_coefficients_to_the_bit)
{
  const tensor<double> y {column(five_y(), 5)};
  std::vector<double>  periodic_y {five_y()};
  periodic_y[4] = periodic_y[0];
  const auto coefficients {[](const piecewise_polynomial<double>& p) { return p.coefficients(); }};
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), y, end<double> {}, end<double> {})), real_oracle().at("not_a_knot")));
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), y, given(end_kind::first, 0.0), given(end_kind::first, 0.0))), real_oracle().at("clamped")));
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), y, given(end_kind::second, 0.0), given(end_kind::second, 0.0))), real_oracle().at("natural")));
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), y, given(end_kind::first, 0.5), given(end_kind::second, -1.5))), real_oracle().at("given")));
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), y, given(end_kind::second, 0.75), end<double> {})), real_oracle().at("mixed")));
  const end<double> periodic        {.condition = end_kind::periodic, .value = {}};
  EXPECT(holds(coefficients(numerical::cubic_spline(five_x(), column(periodic_y, 5), periodic, periodic)), real_oracle().at("periodic")));
  const std::vector<double> four_y  {five_y()[0], five_y()[1], five_y()[2], five_y()[0]};
  EXPECT(holds(coefficients(numerical::cubic_spline({0.0, 1.0, 2.5, 3.0}, column(four_y, 4), periodic, periodic)), real_oracle().at("periodic4")));
  const std::vector<double> three_y {five_y()[0], five_y()[1], five_y()[0]};
  EXPECT(holds(coefficients(numerical::cubic_spline({0.0, 1.0, 2.5}, column(three_y, 3), periodic, periodic)), real_oracle().at("periodic3")));
  EXPECT(holds(coefficients(numerical::cubic_spline({0.0, 1.0}, column(five_y(), 2), end<double> {}, end<double> {})), real_oracle().at("two")));
  EXPECT(holds(coefficients(numerical::cubic_spline({0.0, 1.0, 2.5}, column(five_y(), 3), given(end_kind::second, 0.0), given(end_kind::second, 0.0))),
               real_oracle().at("three_natural")));
  EXPECT(holds(coefficients(numerical::pchip(five_x(), y)), real_oracle().at("pchip")));
  EXPECT(holds(coefficients(numerical::pchip(five_x(), tensor<double> {{5}, {0.0, 1.0, 1.0, 2.0, 5.0}})), real_oracle().at("pchip_flat")));
  EXPECT(holds(coefficients(numerical::pchip(five_x(), tensor<double> {{5}, {0.0, 1.0, 1.0, 1.0, 2.0}})), real_oracle().at("pchip_plateau")));
  EXPECT(holds(coefficients(numerical::cubic_spline({0.0, 1.0, 2.5}, column(five_y(), 3), end<double> {}, given(end_kind::second, 0.0))),
               real_oracle().at("three_start_knot")));
  EXPECT(holds(coefficients(numerical::pchip({0.0, 1.0}, column(five_y(), 2))), real_oracle().at("pchip_two")));
  EXPECT(holds(coefficients(numerical::akima(five_x(), y)), real_oracle().at("akima")));
  EXPECT(holds(coefficients(numerical::akima(five_x(), y, true)), real_oracle().at("makima")));
  EXPECT(holds(coefficients(numerical::akima(five_x(), tensor<double> {{5}, {0.0, 1.0, 2.0, 3.0, 7.0}})), real_oracle().at("akima_flat")));
  EXPECT(holds(coefficients(numerical::akima({0.0, 1.0}, column(five_y(), 2), true)), real_oracle().at("makima_two")));
  EXPECT(holds(coefficients(numerical::akima({0.0, 1.0, 2.0, 3.0, 4.0, 5.0}, tensor<double> {{6}, {0.0, 1.0, 2.0, 3.0 + 1e-6, 4.0, 9.0}})),
               real_oracle().at("akima_bump"))); // weights past 10⁻⁹ of the largest, and some short of it
  std::vector<C> values(5);
  std::vector<C> periodic_values(5);
  for (std::size_t i {0}; i < 5; ++i) {
    values[i]          = C {five_y()[i], other_y()[i]};
    periodic_values[i] = C {periodic_y[i], i == 4 ? other_y()[0] : other_y()[i]};
  }
  const end<C> start            {.condition = complex_kind::first, .value = {C {0.5, -0.25}}};
  const end<C> natural          {.condition = complex_kind::second, .value = {C {}}};
  EXPECT(holds(numerical::cubic_spline(five_x(), column(values, 5), start, natural).coefficients(), complex_oracle().at("complex")));
  const end<C> complex_periodic {.condition = complex_kind::periodic, .value = {}};
  EXPECT(holds(numerical::cubic_spline(five_x(), column(periodic_values, 5), complex_periodic, complex_periodic).coefficients(),
               complex_oracle().at("complex_periodic")));
}

// Two points, periodic or not-a-knot, take their line, as the first derivative their slope gives; three not-a-knot at
// both ends take the parabola through them (SciPy's dense solve: within rounding of it).
TEST(few_points_take_their_line_or_their_parabola)
{
  const tensor<double> two      {{2, 1}, {3.0, 3.0}};
  const end<double>    periodic {.condition = end_kind::periodic, .value = {}};
  EXPECT(holds(numerical::cubic_spline({1.0, 2.0}, two, periodic, periodic).coefficients(), {0.0, 0.0, 0.0, 3.0}));
  EXPECT(holds(numerical::cubic_spline({1.0, 2.0}, two, end<double> {}, given(end_kind::first, 0.0)).coefficients(), {0.0, 0.0, 0.0, 3.0}));
  const piecewise_polynomial<double> parabola {numerical::cubic_spline({0.0, 1.0, 3.0}, tensor<double> {{3}, {0.0, 1.0, 9.0}}, end<double> {}, end<double> {})};
  const tensor<double>               at       {parabola(tensor<double> {{4}, {0.0, 0.5, 1.0, 2.0}}, 1)};
  for (std::size_t i {0}; i < 4; ++i) {
    EXPECT(std::abs(at.data()[i] - (2.0 * std::array<double, 4> {0.0, 0.5, 1.0, 2.0}[i])) < 1e-14);
  }
  EXPECT(holds(parabola(tensor<double> {{3}, {0.0, 1.0, 3.0}}), {0.0, 1.0, 9.0}));
  const tensor<C> complex_three    {{3}, {C {0.0, 1.0}, C {1.0, 0.0}, C {9.0, -2.0}}};
  const auto      complex_parabola {numerical::cubic_spline({0.0, 1.0, 3.0}, complex_three, end<C> {}, end<C> {})};
  EXPECT(holds(complex_parabola(tensor<double> {{3}, {0.0, 1.0, 3.0}}), {C {0.0, 1.0}, C {1.0, 0.0}, C {9.0, -2.0}}));
}

// A cubic in pieces: its values and derivatives at dyadic points exact, below, inside and past the breakpoints (the
// end intervals extended), fused or not; NaN past them without extrapolation and at a NaN point.
TEST(a_piecewise_cubic_takes_its_exact_values_and_derivatives)
{
  for (const bool fused : {false, true}) {
    const piecewise_polynomial<double> p {cubic_pieces(), {0.0, 1.0, 2.0, 4.0}, extrapolation::extend, fused};
    EXPECT(p.fuses() == fused && p.degrees() == 4 && p.columns() == 1 && p.extrapolates() == extrapolation::extend);
    const std::vector<double> points     {-1.5, 0.0, 0.25, 1.0, 1.75, 2.0, 3.5, 4.0, 5.25};
    for (int nu {0}; nu <= 4; ++nu) {
      const tensor<double> y {p(tensor<double> {{points.size()}, points}, nu)};
      for (std::size_t i {0}; i < points.size(); ++i) {
        EXPECT(same(y.data()[i], cubic_derivative(points[i], nu)));
      }
    }
    EXPECT(holds(p.integrate(0.0, 4.0), {52.0}) && holds(p.antiderivative()(tensor<double> {{2}, {2.0, 3.0}}), {2.0, 14.25}));
           const tensor<double> outside {p(tensor<double> {{3}, {-0.5, 4.5, quiet}}, 0, extrapolation::none)};
           EXPECT(std::isnan(outside.data()[0]) && std::isnan(outside.data()[1]) && std::isnan(outside.data()[2]));
    EXPECT_THROWS(static_cast<void>(p(tensor<double> {{1}, {0.0}}, -1)), std::invalid_argument);
  }
}

// SciPy's derivative of one cubic: its arm64 build adds each term in one multiply-add, its x86-64 build rounds the
// product first; each answer to the bit.
TEST(fused_terms_are_scipys_arm64_answers_and_rounded_ones_its_x86_64)
{
  const tensor<double> c  {{4, 1}, {-0.12853466294403426, 1.3664634705496859, -0.6651946734866135, 0.3515100700930197}};
  const tensor<double> at {{1}, {0.6538466003331285}};
  EXPECT(same(piecewise_polynomial<double> {c, {0.0, 1.0}, extrapolation::extend, true}(at, 1).data()[0], 0x1.e9eab119db6bbp-1));
  EXPECT(same(piecewise_polynomial<double> {c, {0.0, 1.0}}(at, 1).data()[0], 0x1.e9eab119db6bcp-1));
  const tensor<C> complex_c {{4, 1}, {C {-0.12853466294403426, 1.0}, C {1.3664634705496859, 0.0}, C {-0.6651946734866135, 0.5}, C {0.3515100700930197, 0.0}}};
  const auto      fused     {piecewise_polynomial<C> {complex_c, {0.0, 1.0}, extrapolation::extend, true}(at, 1).data()[0]};
  EXPECT(same(fused, piecewise_polynomial<C> {complex_c, {0.0, 1.0}}(at, 1).data()[0]));
}

// The interval of every point, breakpoints rising and falling with repeats: the last breakpoint not past it (not below
// it, falling), the last interval closed; the end intervals or −1 outside.
TEST(the_interval_is_the_last_breakpoint_not_past_the_point)
{
  const std::vector<double> rising {0.0, 1.0, 1.0, 2.0, 3.5, 3.5, 5.0};
  const std::vector<double> falling(rising.rbegin(), rising.rend());
  for (const auto* x : {&rising, &falling}) {
    for (int quarter {-4}; quarter <= 24; ++quarter) {
      const double at {quarter / 4.0};
      for (const bool extrapolate : {false, true}) {
        EXPECT(numerical::detail::piecewise_interval(x->data(), x->size(), at, extrapolate) == reference_interval(*x, at, extrapolate));
      }
    }
    EXPECT(numerical::detail::piecewise_interval(x->data(), x->size(), quiet, true) == -1);
  }
}

// Periodic: each point taken into [x₀, xₙ) first, the polynomial then its own; its antiderivative not extrapolated.
TEST(a_periodic_polynomial_repeats_its_breakpoints_span)
{
  const piecewise_polynomial<double> p       {cubic_pieces(), {0.0, 1.0, 2.0, 4.0}, extrapolation::periodic};
  const tensor<double>               base    {p(tensor<double> {{4}, {0.5, 1.25, 2.0, 3.75}})};
  const tensor<double>               shifted {p(tensor<double> {{4}, {8.5, -2.75, -6.0, 15.75}})};
  EXPECT(holds(shifted, std::vector<double>(base.data().begin(), base.data().end())));
  EXPECT(p.antiderivative().extrapolates() == extrapolation::none);
  EXPECT(p.derivative().extrapolates() == extrapolation::periodic);
}

// The derivatives drop a degree each (a zero polynomial past the degree); the antiderivative is continuous, zero at
// the first breakpoint, and its derivative the polynomial again; negative orders swap the two.
TEST(derivatives_and_antiderivatives_invert_each_other)
{
  const piecewise_polynomial<double> p {cubic_pieces(), {0.0, 1.0, 2.0, 4.0}};
  EXPECT(p.derivative().degrees() == 3 && p.derivative(4).degrees() == 1 && p.derivative(9).degrees() == 1);
  EXPECT(holds(p.derivative(4).coefficients(), {0.0, 0.0, 0.0}));
  EXPECT(holds(p.derivative(0).coefficients(), std::vector<double>(p.coefficients().data().begin(), p.coefficients().data().end())));
  const piecewise_polynomial<double> twice {p.antiderivative(2)};
  EXPECT(twice.degrees() == 6);
  EXPECT(holds(p.antiderivative().derivative().coefficients(), std::vector<double>(p.coefficients().data().begin(), p.coefficients().data().end())));
  EXPECT(holds(p.derivative(-2).coefficients(), std::vector<double>(twice.coefficients().data().begin(), twice.coefficients().data().end())));
  const piecewise_polynomial<double> slope {p.derivative()};
  EXPECT(holds(p.antiderivative(-1).coefficients(), std::vector<double>(slope.coefficients().data().begin(), slope.coefficients().data().end())));
  EXPECT(holds(p.antiderivative(0).coefficients(), std::vector<double>(p.coefficients().data().begin(), p.coefficients().data().end())));
  // the second antiderivative of 1 on [0, 1], [1, 3] is x²/2, its constants continuous: exact at dyadic points
  const piecewise_polynomial<double> one {tensor<double> {{1, 2}, {1.0, 1.0}}, {0.0, 1.0, 3.0}};
  EXPECT(holds(one.antiderivative(2)(tensor<double> {{3}, {0.5, 1.5, 3.0}}), {0.125, 1.125, 4.5}));
         // ∫₀ˣ (t³ − 2t + 1) dt = x⁴/4 − x² + x, exact at these points
         const tensor<double> once {p.antiderivative()(tensor<double> {{5}, {0.0, 1.0, 2.0, 3.0, 4.0}})};
         EXPECT(holds(once, {0.0, 0.25, 2.0, 14.25, 52.0}));
}

// The integral: exact for the cubic; negated for reversed bounds; over a span past the breakpoints the end intervals
// extended, else NaN (positive, SciPy's bits, reversed or not); over falling breakpoints, the same integral; periodic,
// whole periods and the rest (wrapped past the end or not); NaN bounds refused.
TEST(integrals_are_exact_signed_and_periodic_as_scipys)
{
  const piecewise_polynomial<double> p {cubic_pieces(), {0.0, 1.0, 2.0, 4.0}};
  EXPECT(holds(p.integrate(0.0, 4.0), {52.0}));
  EXPECT(holds(p.integrate(4.0, 1.0), {-51.75}));
  EXPECT(holds(p.integrate(-2.0, 0.0), {2.0}));
  EXPECT(holds(p.integrate(-1.0, 5.0, extrapolation::none), {quiet}));
  EXPECT(holds(p.integrate(5.0, -1.0, extrapolation::none), {quiet}));
  EXPECT(holds(p.integrate(0.5, 5.0, extrapolation::none), {quiet}));
  const piecewise_polynomial<double> falling  {tensor<double> {{1, 2}, {1.0, 1.0}}, {2.0, 1.0, 0.0}};
  EXPECT(holds(falling.integrate(0.0, 2.0), {2.0}) && holds(falling.integrate(0.5, 1.5), {1.0}));
  const piecewise_polynomial<double> periodic {cubic_pieces(), {0.0, 1.0, 2.0, 4.0}, extrapolation::periodic};
  EXPECT(holds(periodic.integrate(0.0, 10.0), {(2.0 * 52.0) + 2.0}));
  EXPECT(holds(periodic.integrate(3.0, 13.0), {142.0}));
  EXPECT(holds(periodic.integrate(1.0, 2.0), {1.75}));
  EXPECT(holds(periodic.integrate(14.0, 1.0), {-157.75}));
  const piecewise_polynomial<double> round {tensor<double> {{1, 2}, {1.0, 3.0}}, {2.0, 1.0, 0.0}, extrapolation::periodic};
  EXPECT(holds(round.integrate(0.0, 2.0), {4.0}) && holds(round.integrate(0.5, 5.0), {9.5}));
  const double                       under {std::nextafter(0.1, 0.0)};
  const piecewise_polynomial<double> ends  {tensor<double> {{1, 2}, {1.0, 3.0}}, {0.1, 0.4, 1.7}, extrapolation::periodic};
  EXPECT(std::isfinite(ends(tensor<double> {{1}, {under}}).data()[0]) && std::isfinite(ends.integrate(under, 1.0).data()[0]));
  EXPECT_THROWS(static_cast<void>(p.integrate(quiet, 1.0)), std::invalid_argument);
  EXPECT_THROWS(static_cast<void>(p.integrate(0.0, quiet)), std::invalid_argument);
  const piecewise_polynomial<C> complex_p {tensor<C> {{1, 1}, {C {1.0, -2.0}}}, {0.0, 1.0}};
  EXPECT(holds(complex_p.integrate(1.0, 0.25), {C {-0.75, 1.5}}));
  const tensor<C> nan_sum                 {complex_p.integrate(0.0, 2.0, extrapolation::none)};
  EXPECT(std::isnan(nan_sum.data()[0].real()) && std::isnan(nan_sum.data()[0].imag()));
}

// Many points, columns and intervals: each point's value its own, one thread against all; the antiderivative's columns
// alike.
TEST(a_piecewise_polynomial_gives_the_same_bits_on_one_thread_as_on_all)
{
  const std::size_t   m       {40};
  const std::size_t   columns {3};
  std::vector<double> x(m + 1);
  std::vector<double> c(5 * m * columns);
  std::uint64_t       state {5};
  const auto          draw  {[&state] {
                               state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
                               return (static_cast<double>(state >> 11U) * 0x1.0p-52) - 1.0;
                             }};
  for (std::size_t i {0}; i <= m; ++i) {
    x[i] = static_cast<double>(i) + (0.5 * draw());
  }
  for (double& e : c) {
    e = draw();
  }
  const piecewise_polynomial<double> p     {tensor<double> {{5, m, columns}, c}, x};
  const std::size_t                  count {(3 * numerical::detail::elementwise_chunk) + 11};
  std::vector<double>                points(count);
  for (double& e : points) {
    e = 45.0 * draw();
  }
  const tensor<double> at       {{count}, points};
  numerical::set_max_threads(1);
  const tensor<double> one      {p(at, 1)};
  const tensor<double> one_anti {p.antiderivative(2).coefficients()};
  numerical::set_max_threads(0);
  EXPECT(holds(p(at, 1), std::vector<double>(one.data().begin(), one.data().end())));
  EXPECT(holds(p.antiderivative(2).coefficients(), std::vector<double>(one_anti.data().begin(), one_anti.data().end())));
  EXPECT(one.shape() == (shape {count, columns}));
}

// Coefficients and points as views (permuted axes): read where they lie.
TEST(a_piecewise_polynomial_reads_views)
{
  const tensor<double>               view {tensor<double> {{2, 2}, {1.0, 3.0, 2.0, 4.0}}.transposed({1, 0})};
  const piecewise_polynomial<double> p    {view, {0.0, 1.0, 2.0}};
  EXPECT(!view.contiguous() && p.coefficients().contiguous());
  const tensor<double> grid               {{2, 2}, {0.5, 1.5, 0.0, 2.0}};
  const tensor<double> y                  {p(grid.transposed({1, 0}))};
  EXPECT(y.shape() == (shape {2, 2}) && holds(y, {3.5, 3.0, 5.0, 6.0}));
}

TEST(a_piecewise_polynomial_refuses_shapes_and_unsorted_breakpoints)
{
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {{2}, {1.0, 2.0}}, {0.0, 1.0}}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {shape {0, 1}, std::vector<double> {}}, {0.0, 1.0}}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {{1, 1}, {1.0}}, {0.0}}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {{1, 1}, {1.0}}, {0.0, 1.0, 2.0}}), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {{1, 2}, {1.0, 1.0}}, {0.0, 2.0, 1.0}}), std::invalid_argument);
}

// NumPy's arithmetic, each branch: the complex quotient by Smith's method (a zero divisor, the larger part real or
// imaginary), the floored quotient and remainder of divmod (a correction up, a sign moved, exact, zero, by zero),
// numpy.sign of a NaN, ±1 times a NaN kept.
TEST(numpys_arithmetic_is_followed_branch_by_branch)
{
  using numerical::detail::floored_quotient;
  using numerical::detail::floored_remainder;
  // zeros read from memory: a division by a zero the compiler sees is MSVC's C4723 (potential divide by 0)
  const std::vector<double> zero {0.0};
  EXPECT(same(numerical::detail::numpy_quotient(C {1.0, 2.0}, C {zero[0], zero[0]}), C {infinite, infinite}));
  EXPECT(same(numerical::detail::numpy_quotient(C {1.0, 2.0}, C {1.0, 4.0}), C {0x1.0f0f0f0f0f0f1p-1, -0x1.e1e1e1e1e1e1ep-4}));
  EXPECT(same(numerical::detail::numpy_quotient(C {-3.0, 0.5}, C {0.25, -2.0}), C {-0x1.b91b91b91b91cp-2, -0x1.7237237237238p+0}));
  EXPECT(same(floored_quotient(79.74042475543028, 1.2487988579093152), 63.0));
  EXPECT(same(floored_remainder(79.74042475543028, 1.2487988579093152), 0x1.10ebb6bb8de65p+0));
  EXPECT(same(floored_quotient(-1.0, 3.0), -1.0) && same(floored_remainder(-1.0, 3.0), 2.0));
  EXPECT(same(floored_quotient(6.0, 3.0), 2.0) && same(floored_remainder(6.0, 3.0), 0.0));
  EXPECT(same(floored_quotient(0.5, 3.0), 0.0) && same(floored_remainder(0.5, 3.0), 0.5));
  EXPECT(same(floored_quotient(-0.5, 3.0), -1.0) && same(floored_remainder(-0.5, 3.0), 2.5));
  EXPECT(same(floored_quotient(0.0, -3.0), -0.0) && same(floored_remainder(0.0, -3.0), -0.0));
  EXPECT(same(floored_quotient(2.0, zero[0]), infinite) && std::isnan(floored_remainder(2.0, zero[0])));
  EXPECT(std::isnan(numerical::detail::numpy_sign(quiet)) && same(numerical::detail::numpy_sign(-0.0), -0.0));
  EXPECT(same(numerical::detail::numpy_signed(quiet, true), quiet) && same(numerical::detail::numpy_signed(-2.0, true), 2.0));
  EXPECT(same(numerical::detail::numpy_signed(C {1.0, -0.0}, true), C {-1.0, 0.0}));
  EXPECT(same(numerical::detail::pchip_end(1.0, 1.0, 1.0, -10.0), 3.0));
  EXPECT(same(numerical::detail::pchip_end(1.0, 1.0, 1.0, 10.0), 0.0));
  EXPECT(same(numerical::detail::pchip_end(1.0, 2.0, 1.0, 1.0), 1.0));
}

// A cubic Hermite spline of columns: each column's cubic; none (zero columns) takes no coefficient; complex values by
// NumPy's complex division.
TEST(a_cubic_hermite_spline_interpolates_values_and_derivatives)
{
  const tensor<double> y    {{3, 2}, {0.0, 1.0, 1.0, 2.0, 8.0, 3.0}};
  const tensor<double> dydx {{3, 2}, {0.0, 0.0, 3.0, 0.0, 12.0, 0.0}};
  const auto           h    {numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, y, dydx)};
  EXPECT(h.coefficients().shape() == (shape {4, 2, 2}));
  const tensor<double> at   {h(tensor<double> {{3}, {0.5, 1.5, 2.0}})};
  EXPECT(holds(at, {0.125, 1.5, 3.375, 2.5, 8.0, 3.0}));
  const auto empty          {numerical::cubic_hermite_spline({0.0, 1.0}, tensor<double> {shape {2, 0}, std::vector<double> {}},
                                                             tensor<double> {shape {2, 0}, std::vector<double> {}})};
  EXPECT(empty.coefficients().shape() == (shape {4, 1, 0}));
  EXPECT(numerical::cubic_spline({0.0, 1.0, 2.0}, tensor<double> {shape {3, 0}, std::vector<double> {}}, end<double> {}, end<double> {})
         .coefficients()
         .shape()
         == (shape {4, 2, 0}));
  const auto complex_h {numerical::cubic_hermite_spline({0.0, 2.0}, tensor<C> {{2}, {C {0.0, 1.0}, C {8.0, 1.0}}},
                                                        tensor<C> {{2}, {C {}, C {12.0, 0.0}}})};
  EXPECT(holds(complex_h(tensor<double> {{1}, {1.0}}), {C {1.0, 1.0}}));
  const tensor<double>      view   {tensor<double> {{2, 3}, {0.0, 1.0, 8.0, 1.0, 2.0, 3.0}}.transposed({1, 0})};
  const tensor<double>      slopes {tensor<double> {{2, 3}, {0.0, 3.0, 12.0, 0.0, 0.0, 0.0}}.transposed({1, 0})};
  const std::vector<double> want(h.coefficients().data().begin(), h.coefficients().data().end());
  EXPECT(holds(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, view, dydx).coefficients(), want));
  EXPECT(holds(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, y, slopes).coefficients(), want));
  const auto as_given {numerical::cubic_spline({0.0, 1.0, 2.0}, y, end<double> {}, end<double> {.condition    = end_kind::second, .value = {0.0, 0.0}})};
  const auto as_view  {numerical::cubic_spline({0.0, 1.0, 2.0}, view, end<double> {}, end<double> {.condition = end_kind::second, .value = {0.0, 0.0}})};
  EXPECT(holds(as_view.coefficients(), std::vector<double>(as_given.coefficients().data().begin(), as_given.coefficients().data().end())));
}

// SciPy's refusals: too few points, other shapes, x not finite or not increasing, y not finite, derivatives that
// overflow (Akima's slopes past the largest double), a single periodic end, a derivative per column missing.
TEST(the_interpolants_refuse_what_scipy_refuses)
{
  const tensor<double> y {{3}, {0.0, 1.0, 2.0}};
  EXPECT_THROWS(static_cast<void>(numerical::pchip({0.0}, tensor<double> {{1}, {0.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::pchip({0.0, 1.0}, y)), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::pchip({0.0, 1.0}, tensor<double> {shape {}, std::vector<double> {1.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, infinite}, y)), std::invalid_argument);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, 1.0}, y)), std::invalid_argument);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, 2.0}, tensor<double> {{3}, {0.0, quiet, 2.0}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, y, tensor<double> {{3}, {0.0, infinite, 2.0}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, y, tensor<double> {{3, 1}, {0.0, 1.0, 2.0}})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, tensor<C> {{3}, {C {}, C {0.0, infinite}, C {}}}, tensor<C> {{3}, {C {}, C {}, C {}}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_hermite_spline({0.0, 1.0, 2.0}, tensor<C> {{3}, {C {}, C {quiet, 0.0}, C {}}}, tensor<C> {{3}, {C {}, C {}, C {}}})),
                numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, 2.0, 3.0}, tensor<double> {{4}, {1.5e308, -1.5e308, 1.5e308, -1.5e308}})), numerical::non_finite_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_spline({0.0, 1.0, 2.0}, y, end<double> {end_kind::periodic, {}}, end<double> {})), std::invalid_argument);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_spline({0.0, 1.0, 2.0}, y, end<double> {end_kind::first, {}}, end<double> {})), numerical::dimension_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_spline({0.0, 1.0, 2.0}, y, end<double> {}, end<double> {.condition = end_kind::second, .value = {1.0, 2.0}})), numerical::dimension_error);
}

TEST(every_refusal_is_a_numerical_error)
{
  using numerical::argument_error;
  const piecewise_polynomial<double> p        {tensor<double> {{1, 1}, {1.0}}, {0.0, 1.0}};
  const tensor<double>               y        {{3}, {0.0, 1.0, 0.0}};
  EXPECT_THROWS(static_cast<void>(piecewise_polynomial<double> {tensor<double> {{1, 2}, {1.0, 1.0}}, {0.0, 2.0, 1.0}}), argument_error);
  EXPECT_THROWS(static_cast<void>(p(tensor<double> {{1}, {0.0}}, -1)), argument_error);
  EXPECT_THROWS(static_cast<void>(p.integrate(quiet, 1.0)), argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, infinite}, y)), argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::akima({0.0, 1.0, 1.0}, y)), argument_error);
  EXPECT_THROWS(static_cast<void>(numerical::cubic_spline({0.0, 1.0, 2.0}, y, end<double> {end_kind::periodic, {}}, end<double> {})), argument_error);
}
