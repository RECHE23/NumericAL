// NumericAL — Python extension module: piecewise polynomials, as scipy.interpolate's (their helpers in binding.hpp).

#include "binding.hpp"

namespace numerical_binding {

namespace {

    // The piecewise polynomial of the coefficients c ((k, m, ...), float64 or complex128) over the float64 breakpoints
    // x, as numerical.interpolate.PPoly holds them (it checks their shapes and order as SciPy does).
    template <typename T>
    numerical::piecewise_polynomial<T> piecewise(const any_tensor& c, const any_tensor& x, int extrapolate, bool fused)
    {
        const auto& breaks {std::get<real_tensor>(x).data()};
        return numerical::piecewise_polynomial<T> {std::get<numerical::tensor<T>>(c), std::vector<double>(breaks.begin(), breaks.end()),
                                                   static_cast<numerical::extrapolation>(extrapolate), fused};
    }

    void require_piecewise(const any_tensor& c, const any_tensor& x, int extrapolate)
    {
        if ((c.index() != 0 && c.index() != 1) || x.index() != 0 || extrapolate < 0 || extrapolate > 2) {
            throw std::runtime_error("_ppoly expects float64 or complex128 coefficients, float64 breakpoints and extrapolate 0, 1 or 2");
        }
    }

    template <typename F>
    any_tensor on_piecewise(const any_tensor& c, const any_tensor& x, int extrapolate, bool fused, const F& act)
    {
        require_piecewise(c, x, extrapolate);
        if (is_complex(c)) {
            return any_tensor {act(piecewise<std::complex<double>>(c, x, extrapolate, fused))};
        }
        return any_tensor {act(piecewise<double>(c, x, extrapolate, fused))};
    }
} // namespace

// _ppoly_call(c, x, points, nu, extrapolate, fused) -> Tensor: the nu-th derivative at the float64 points, extrapolate
// 0 (none), 1 (extend) or 2 (periodic), of shape points.shape + c.shape[2:]; fused where SciPy's build contracts each
// real term into one multiply-add.
any_tensor ppoly_call(const any_tensor& c, const any_tensor& x, const any_tensor& points, int nu, int extrapolate, bool fused)
{
    if (points.index() != 0) {
        throw std::runtime_error("_ppoly_call expects float64 points");
    }
    const auto&                  at {std::get<real_tensor>(points)};
    const sb::scoped_gil_release unlocked {releases_gil(at.size() * count_of(c) / std::max<std::size_t>(1, shape_of(c)[1]))};
    return on_piecewise(c, x, extrapolate, fused, [&](const auto& p) { return p(at, nu); });
}

// _ppoly_derivative(c, x, nu, fused) -> Tensor: the coefficients of the nu-th derivative (the antiderivative for a negative
// nu), over the same breakpoints.
any_tensor ppoly_derivative(const any_tensor& c, const any_tensor& x, int nu, bool fused)
{
    return on_piecewise(c, x, 1, fused, [&](const auto& p) { return p.derivative(nu).coefficients(); });
}

// _ppoly_integrate(c, x, a, b, extrapolate, fused) -> Tensor: the integral from a to b, of shape c.shape[2:].
any_tensor ppoly_integrate(const any_tensor& c, const any_tensor& x, double a, double b, int extrapolate, bool fused)
{
    return on_piecewise(c, x, extrapolate, fused, [&](const auto& p) { return p.integrate(a, b); });
}

namespace {

    std::vector<double> points_of(const any_tensor& x)
    {
        const auto& at {std::get<real_tensor>(x).data()};
        return {at.begin(), at.end()};
    }

    void require_values(const any_tensor& x, const any_tensor& y, bool real_only)
    {
        if (x.index() != 0 || shape_of(x).size() != 1 || (y.index() != 0 && (real_only || y.index() != 1)) || shape_of(y).empty()
            || shape_of(y)[0] != shape_of(x)[0] || shape_of(x)[0] < 2) {
            throw std::runtime_error("the interpolant expects 2 or more float64 points x and values y of shape (len(x), ...), float64 or complex128");
        }
    }

    template <typename T>
    numerical::spline_end<T> end_of(int kind, const any_tensor& value)
    {
        const auto& at {std::get<numerical::tensor<T>>(value).data()};
        return numerical::spline_end<T> {static_cast<typename numerical::spline_end<T>::kind>(kind), std::vector<T>(at.begin(), at.end())};
    }
} // namespace

// _cubic_hermite(x, y, dydx) -> Tensor: the coefficients (4, n - 1, ...) of scipy.interpolate.CubicHermiteSpline, y and
// dydx (n, ...) of one dtype.
any_tensor cubic_hermite(const any_tensor& x, const any_tensor& y, const any_tensor& dydx)
{
    require_values(x, y, false);
    if (dydx.index() != y.index() || shape_of(dydx) != shape_of(y)) {
        throw std::runtime_error("_cubic_hermite expects dydx of y's shape and dtype");
    }
    if (is_complex(y)) {
        return any_tensor {numerical::cubic_hermite_spline(points_of(x), std::get<cplx_tensor>(y), std::get<cplx_tensor>(dydx)).coefficients()};
    }
    return any_tensor {numerical::cubic_hermite_spline(points_of(x), std::get<real_tensor>(y), std::get<real_tensor>(dydx)).coefficients()};
}

// _cubic_spline(x, y, start, start_value, end, end_value) -> Tensor: the coefficients of scipy.interpolate.CubicSpline,
// each end 0 (not-a-knot), 1 (periodic), 2 (first derivative) or 3 (second), its value one per column of y, in y's
// dtype.
any_tensor cubic_spline(const any_tensor& x, const any_tensor& y, int start, const any_tensor& start_value, int end, const any_tensor& end_value)
{
    require_values(x, y, false);
    if (start < 0 || start > 3 || end < 0 || end > 3 || start_value.index() != y.index() || end_value.index() != y.index()) {
        throw std::runtime_error("_cubic_spline expects ends 0 to 3 and their values in y's dtype");
    }
    if (is_complex(y)) {
        using C = std::complex<double>;
        return any_tensor {numerical::cubic_spline(points_of(x), std::get<cplx_tensor>(y), end_of<C>(start, start_value), end_of<C>(end, end_value)).coefficients()};
    }
    return any_tensor {numerical::cubic_spline(points_of(x), std::get<real_tensor>(y), end_of<double>(start, start_value), end_of<double>(end, end_value)).coefficients()};
}

// _pchip(x, y) -> Tensor: the coefficients of scipy.interpolate.PchipInterpolator, y float64 (n, ...).
any_tensor pchip(const any_tensor& x, const any_tensor& y)
{
    require_values(x, y, true);
    return any_tensor {numerical::pchip(points_of(x), std::get<real_tensor>(y)).coefficients()};
}

// _akima(x, y, modified) -> Tensor: the coefficients of scipy.interpolate.Akima1DInterpolator (method='makima' where
// modified), y float64 (n, ...).
any_tensor akima(const any_tensor& x, const any_tensor& y, bool modified)
{
    require_values(x, y, true);
    return any_tensor {numerical::akima(points_of(x), std::get<real_tensor>(y), modified).coefficients()};
}

} // namespace numerical_binding
