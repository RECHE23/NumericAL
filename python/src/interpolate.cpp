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

// _ppoly_derivative(c, x, nu, fused) -> Tensor: the coefficients of the nu-th derivative (the antiderivative for a negative
// nu), over the same breakpoints.
any_tensor ppoly_derivative(const any_tensor& c, const any_tensor& x, int nu, bool fused)
{
    return on_piecewise(c, x, 1, fused, [&](const auto& p) { return p.derivative(nu).coefficients(); });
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

namespace {

    // The spline of the knots t, the coefficients c ((n or more, ...), float64 or complex128) and the degree k, given to act.
    template <typename F>
    any_tensor on_spline(const any_tensor& t, const any_tensor& c, int k, int extrapolate, bool fused, const F& act)
    {
        if ((c.index() != 0 && c.index() != 1) || t.index() != 0 || k < 0 || extrapolate < 0 || extrapolate > 2) {
            throw std::runtime_error("_bspline expects float64 or complex128 coefficients, float64 knots, a degree and extrapolate 0, 1 or 2");
        }
        const auto past {static_cast<numerical::extrapolation>(extrapolate)};
        const auto degree {static_cast<std::size_t>(k)};
        if (is_complex(c)) {
            return any_tensor {act(numerical::b_spline<std::complex<double>> {points_of(t), std::get<cplx_tensor>(c), degree, past, fused})};
        }
        return any_tensor {act(numerical::b_spline<double> {points_of(t), std::get<real_tensor>(c), degree, past, fused})};
    }

    real_tensor knots_tensor(const std::vector<double>& t)
    {
        return real_tensor {{t.size()}, numerical::buffer<double>(t.begin(), t.end())};
    }

    // The values y, float64 or complex128, given to act.
    template <typename F>
    any_tensor on_values(const any_tensor& x, const any_tensor& y, const F& act)
    {
        if (x.index() != 0 || (y.index() != 0 && y.index() != 1)) {
            throw std::runtime_error("a spline expects float64 points and values, float64 or complex128");
        }
        return is_complex(y) ? any_tensor {act(std::get<cplx_tensor>(y))} : any_tensor {act(std::get<real_tensor>(y))};
    }

    // The derivatives given at an end: their orders, float64, and their values (len(orders), ...), y's dtype.
    template <typename T>
    std::vector<numerical::end_derivative<T>> derivatives_of(const any_tensor& orders, const any_tensor& values)
    {
        const auto&                               given {std::get<real_tensor>(orders).data()};
        const auto&                               at {std::get<numerical::tensor<T>>(values).data()};
        const std::size_t                         columns {given.empty() ? 0 : at.size() / given.size()};
        std::vector<numerical::end_derivative<T>> out;
        for (std::size_t i {0}; i < given.size(); ++i) {
            const auto first {at.begin() + static_cast<std::ptrdiff_t>(i * columns)};
            out.push_back({static_cast<std::size_t>(given[i]), std::vector<T>(first, first + static_cast<std::ptrdiff_t>(columns))});
        }
        return out;
    }
} // namespace

// _bspline_derivative(t, c, k, nu) -> Tensor: the coefficients of the nu-th derivative (the antiderivative for a negative
// nu); its knots are t less nu at each end (or -nu more of them).
any_tensor bspline_derivative(const any_tensor& t, const any_tensor& c, int k, int nu)
{
    return on_spline(t, c, k, 1, false, [&](const auto& s) {
        return (nu >= 0 ? s.derivative(static_cast<std::size_t>(nu)) : s.antiderivative(static_cast<std::size_t>(-nu))).coefficients();
    });
}

namespace {

    // A piecewise polynomial or a spline checked once, for its calls to evaluate: what _ppoly and _bspline hold in a capsule.
    using held_curve = std::variant<numerical::piecewise_polynomial<double>, numerical::piecewise_polynomial<std::complex<double>>,
                                    numerical::b_spline<double>, numerical::b_spline<std::complex<double>>>;

    constexpr const char* curve_name {"numerical._curve"};

    void destroy_curve(PyObject* capsule)
    {
        delete static_cast<held_curve*>(PyCapsule_GetPointer(capsule, curve_name));
    }

    template <typename Make>
    PyObject* curve_capsule(const Make& make)
    {
        try {
            auto            held {std::make_unique<held_curve>(make())};
            PyObject* const capsule {PyCapsule_New(held.get(), curve_name, destroy_curve)};
            if (capsule != nullptr) {
                static_cast<void>(held.release());
            }
            return capsule;
        }
        catch (...) {
            return set_cpp_error();
        }
    }

    // What the capsule holds, and the extrapolation asked, or a null pointer with a Python error set.
    const held_curve* curve_of(PyObject* capsule, int extrapolate)
    {
        const auto* const held {static_cast<const held_curve*>(PyCapsule_GetPointer(capsule, curve_name))};
        if (held != nullptr && (extrapolate < 0 || extrapolate > 2)) {
            PyErr_SetString(PyExc_ValueError, "extrapolate is 0, 1 or 2");
            return nullptr;
        }
        return held;
    }
} // namespace

// _ppoly(c, x, fused) -> capsule: the piecewise polynomial of the coefficients (k, m, ...) over the breakpoints, checked; fused
// where SciPy's build contracts each real term into one multiply-add.
PyObject* module_ppoly(PyObject* /*self*/, PyObject* args)
{
    PyObject* c {nullptr};
    PyObject* x {nullptr};
    int       fused {0};
    if (PyArg_ParseTuple(args, "OOp", &c, &x, &fused) == 0) {
        return nullptr;
    }
    const any_tensor* const coefficients {as_tensor(c)};
    const any_tensor* const breaks {coefficients == nullptr ? nullptr : as_tensor(x)};
    if (breaks == nullptr) {
        return nullptr;
    }
    return curve_capsule([&]() -> held_curve {
        require_piecewise(*coefficients, *breaks, 1);
        if (is_complex(*coefficients)) {
            return piecewise<std::complex<double>>(*coefficients, *breaks, 1, fused != 0);
        }
        return piecewise<double>(*coefficients, *breaks, 1, fused != 0);
    });
}

// _bspline(t, c, k, fused) -> capsule: the spline of the knots, the coefficients (n or more, ...) and the degree, checked.
PyObject* module_bspline(PyObject* /*self*/, PyObject* args)
{
    PyObject* t {nullptr};
    PyObject* c {nullptr};
    int       k {0};
    int       fused {0};
    if (PyArg_ParseTuple(args, "OOip", &t, &c, &k, &fused) == 0) {
        return nullptr;
    }
    const any_tensor* const knots {as_tensor(t)};
    const any_tensor* const coefficients {knots == nullptr ? nullptr : as_tensor(c)};
    if (coefficients == nullptr) {
        return nullptr;
    }
    return curve_capsule([&]() -> held_curve {
        std::optional<held_curve> held;
        static_cast<void>(on_spline(*knots, *coefficients, k, 1, fused != 0, [&held](const auto& s) {
            held.emplace(s);
            return real_tensor {{0}, numerical::buffer<double> {}};
        }));
        return std::move(*held);
    });
}

// _curve_call(curve, points, nu, extrapolate) -> Tensor: the nu-th derivative at the float64 points, extrapolate 0 (none), 1
// (extend) or 2 (periodic), of shape points.shape and the coefficients' trailing axes.
PyObject* module_curve_call(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* where {nullptr};
    int       nu {0};
    int       extrapolate {0};
    if (PyArg_ParseTuple(args, "OOii", &capsule, &where, &nu, &extrapolate) == 0) {
        return nullptr;
    }
    const held_curve* const held {curve_of(capsule, extrapolate)};
    const any_tensor* const points {held == nullptr ? nullptr : as_tensor(where)};
    if (points == nullptr) {
        return nullptr;
    }
    if (points->index() != 0 || nu < 0) {
        PyErr_SetString(PyExc_ValueError, "_curve_call expects float64 points and an order of 0 or more");
        return nullptr;
    }
    try {
        const auto&               at {std::get<real_tensor>(*points)};
        std::optional<any_tensor> out;
        std::visit([&](const auto& curve) {
            const sb::scoped_gil_release unlocked {releases_gil(at.size() * curve.columns())};
            if constexpr (requires { curve.degrees(); }) {
                out.emplace(curve(at, nu, static_cast<numerical::extrapolation>(extrapolate)));
            }
            else {
                out.emplace(curve(at, static_cast<std::size_t>(nu), static_cast<numerical::extrapolation>(extrapolate)));
            }
        }, *held);
        return wrap(std::move(*out));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _curve_integrate(curve, a, b, extrapolate) -> Tensor: the integral from a to b, of the shape of the coefficients' trailing axes.
PyObject* module_curve_integrate(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    double    a {0.0};
    double    b {0.0};
    int       extrapolate {0};
    if (PyArg_ParseTuple(args, "Oddi", &capsule, &a, &b, &extrapolate) == 0) {
        return nullptr;
    }
    const held_curve* const held {curve_of(capsule, extrapolate)};
    if (held == nullptr) {
        return nullptr;
    }
    try {
        return wrap(std::visit([&](const auto& curve) { return any_tensor {curve.integrate(a, b, static_cast<numerical::extrapolation>(extrapolate))}; }, *held));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _bspline_insert(t, c, k, x, periodic, knots) -> Tensor: the knots (where knots) or the coefficients with x inserted.
any_tensor bspline_insert(const any_tensor& t, const any_tensor& c, int k, double x, bool periodic, bool knots)
{
    if (knots) {
        return on_spline(t, c, k, periodic ? 2 : 1, false, [&](const auto& s) { return knots_tensor(s.insert_knot(x).knots()); });
    }
    return on_spline(t, c, k, periodic ? 2 : 1, false, [&](const auto& s) { return s.insert_knot(x).coefficients(); });
}

// _bspline_piecewise(t, c, k, fused) -> Tensor: the coefficients (k + 1, len(t) - 1, ...) of the spline as a PPoly over t.
any_tensor bspline_piecewise(const any_tensor& t, const any_tensor& c, int k, bool fused)
{
    return on_spline(t, c, k, 1, fused, [&](const auto& s) { return s.to_piecewise().coefficients(); });
}

// _bspline_of(c, x, t) -> Tensor: the coefficients over the knots t of the piecewise polynomial of c and x.
any_tensor bspline_of(const any_tensor& c, const any_tensor& x, const any_tensor& t)
{
    return on_piecewise(c, x, 1, false, [&](const auto& p) { return numerical::b_spline_of(p, points_of(t)).coefficients(); });
}

// _bspline_basis(t, k, points, extrapolate, fused) -> Tensor: the k + 1 B-splines not zero at each float64 point (len, k + 1).
any_tensor bspline_basis(const any_tensor& t, int k, const any_tensor& points, bool extrapolate, bool fused)
{
    if (t.index() != 0 || points.index() != 0 || k < 0) {
        throw std::runtime_error("_bspline_basis expects float64 knots and points, and a degree");
    }
    return any_tensor {numerical::b_spline_basis(points_of(t), static_cast<std::size_t>(k), points_of(points), extrapolate, fused)};
}

// _spline_knots(x, k, kind) -> Tensor: the knots of the spline of degree k through x, kind 0 (not-a-knot), 1 (derivatives
// given at the ends) or 2 (periodic).
any_tensor spline_knots(const any_tensor& x, int k, int kind)
{
    if (x.index() != 0 || k < 0 || count_of(x) < 2) {
        throw std::runtime_error("_spline_knots expects 2 or more float64 points and a degree");
    }
    const auto degree {static_cast<std::size_t>(k)};
    return any_tensor {knots_tensor(kind == 0 ? numerical::not_a_knot_knots(points_of(x), degree)
                                  : (kind == 1 ? numerical::clamped_knots(points_of(x), degree) : numerical::periodic_knots(points_of(x), degree)))};
}

// _spline_interpolate(x, y, t, k, left, left_values, right, right_values) -> Tensor: the coefficients of
// scipy.interpolate.make_interp_spline, the derivatives' orders float64, their values (len(left), ...) in y's dtype.
any_tensor spline_interpolate(const any_tensor& x, const any_tensor& y, const any_tensor& t, int k, const any_tensor& left, const any_tensor& left_values,
                              const any_tensor& right, const any_tensor& right_values)
{
    if (t.index() != 0 || k < 0 || left.index() != 0 || right.index() != 0 || left_values.index() != y.index() || right_values.index() != y.index()) {
        throw std::runtime_error("_spline_interpolate expects float64 knots, a degree, and derivatives in y's dtype");
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(y))};
    return on_values(x, y, [&]<typename T>(const numerical::tensor<T>& values) {
        return numerical::interpolating_spline(points_of(x), values, points_of(t), static_cast<std::size_t>(k), derivatives_of<T>(left, left_values),
                                               derivatives_of<T>(right, right_values))
            .coefficients();
    });
}

// _spline_periodic(x, y, k) -> Tensor: the coefficients of make_interp_spline(x, y, k, bc_type='periodic').
any_tensor spline_periodic(const any_tensor& x, const any_tensor& y, int k)
{
    const sb::scoped_gil_release unlocked {releases_gil(count_of(y))};
    return on_values(x, y, [&](const auto& values) {
        return numerical::periodic_interpolating_spline(points_of(x), values, static_cast<std::size_t>(k)).coefficients();
    });
}

// _spline_least_squares(x, y, t, k, w, normal) -> Tensor: the coefficients of scipy.interpolate.make_lsq_spline, by the normal
// equations where normal.
any_tensor spline_least_squares(const any_tensor& x, const any_tensor& y, const any_tensor& t, int k, const any_tensor& w, bool normal)
{
    if (t.index() != 0 || w.index() != 0 || k < 0) {
        throw std::runtime_error("_spline_least_squares expects float64 knots and weights, and a degree");
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(y))};
    return on_values(x, y, [&](const auto& values) {
        return numerical::least_squares_spline(points_of(x), values, points_of(t), static_cast<std::size_t>(k), points_of(w),
                                               normal ? numerical::spline_solver::normal_equations : numerical::spline_solver::qr)
            .coefficients();
    });
}

// _spline_smoothing(x, y, w, lam) -> Tensor: the coefficients of scipy.interpolate.make_smoothing_spline, y float64, lam a NaN
// for the least of the cross-validation.
any_tensor spline_smoothing(const any_tensor& x, const any_tensor& y, const any_tensor& w, double lam)
{
    if (x.index() != 0 || y.index() != 0 || w.index() != 0) {
        throw std::runtime_error("_spline_smoothing expects float64 points, values and weights");
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(y))};
    return any_tensor {numerical::smoothing_spline(points_of(x), std::get<real_tensor>(y), points_of(w), std::isnan(lam) ? std::nullopt : std::optional {lam}).coefficients()};
}

} // namespace numerical_binding
