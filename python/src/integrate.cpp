// NumericAL — Python extension module: adaptive quadrature, as scipy.integrate.quad's QUADPACK (its helpers in
// binding.hpp).

#include "binding.hpp"

namespace numerical_binding {

namespace {

    // f(x, *args) as a double, as SciPy's thunk reads it (PyFloat_AsDouble, __float__ honoured); a Python error
    // raised by f or by the reading ends the integration and propagates.
    class integrand
    {
      public:
        integrand(PyObject* function, PyObject* args)
            : function_ {function},
              args_ {args}
        {
            if (PyTuple_Check(args) == 0) {
                throw std::runtime_error("quad's extra arguments are a tuple");
            }
        }

        double operator()(double x) const
        {
            const Py_ssize_t count {PyTuple_Size(args_)};
            PyObject* const  call_args {PyTuple_New(count + 1)};
            if (call_args == nullptr) {
                throw sb::error_already_set {};
            }
            PyObject* const point {PyFloat_FromDouble(x)};
            if (point == nullptr) {
                Py_DECREF(call_args);
                throw sb::error_already_set {};
            }
            PyTuple_SetItem(call_args, 0, point); // steals point
            for (Py_ssize_t i {0}; i < count; ++i) {
                PyObject* const item {PyTuple_GetItem(args_, i)}; // borrowed
                Py_INCREF(item);
                PyTuple_SetItem(call_args, i + 1, item); // steals item
            }
            PyObject* const answer {PyObject_CallObject(function_, call_args)};
            Py_DECREF(call_args);
            if (answer == nullptr) {
                throw sb::error_already_set {};
            }
            const double value {PyFloat_AsDouble(answer)};
            Py_DECREF(answer);
            if (value == -1.0 && PyErr_Occurred() != nullptr) {
                throw sb::error_already_set {};
            }
            return value;
        }

      private:
        PyObject* function_;
        PyObject* args_;
    };

    quadrature_tuple as_tuple(numerical::quadrature_result&& r)
    {
        return {r.value,
                r.error,
                r.evaluations,
                r.status,
                r.intervals,
                std::move(r.starts),
                std::move(r.ends),
                std::move(r.values),
                std::move(r.errors),
                std::move(r.order),
                std::move(r.points),
                std::move(r.levels),
                std::move(r.initial_estimates)};
    }

    numerical::quadrature_options options_of(double epsabs, double epsrel, int limit, bool fused)
    {
        return numerical::quadrature_options {epsabs, epsrel, limit, fused};
    }
} // namespace

// _qagse(f, a, b, args, epsabs, epsrel, limit, fused) -> (result, abserr, neval, ier, last, alist, blist, rlist, elist,
// iord, pts, level, ndin): QUADPACK's qagse over [a, b], f called with the GIL held as f(x, *args).
quadrature_tuple quadrature_qagse(PyObject* f, double a, double b, PyObject* args, double epsabs, double epsrel, int limit, bool fused)
{
    const integrand function {f, args};
    return as_tuple(numerical::quadrature_finite(function, a, b, options_of(epsabs, epsrel, limit, fused)));
}

// _qagie(f, bound, inf, args, epsabs, epsrel, limit, fused) -> the same: qagie over [bound, ∞) (inf 1), (−∞, bound]
// (−1) or the line (2).
quadrature_tuple quadrature_qagie(PyObject* f, double bound, int inf, PyObject* args, double epsabs, double epsrel, int limit, bool fused)
{
    const integrand function {f, args};
    return as_tuple(numerical::quadrature_infinite(function, bound, inf, options_of(epsabs, epsrel, limit, fused)));
}

// _qagpe(f, a, b, points, args, epsabs, epsrel, limit, fused) -> the same: qagpe over [a, b] with the interior break
// points (a Python sequence of floats).
quadrature_tuple quadrature_qagpe(PyObject* f, double a, double b, PyObject* points, PyObject* args, double epsabs, double epsrel,
                                  int limit, bool fused)
{
    numerical::buffer<double> breaks;
    if (!read_buffer(points, breaks)) {
        throw sb::error_already_set {};
    }
    const integrand function {f, args};
    return as_tuple(numerical::quadrature_breakpoints(function, a, b, std::vector<double>(breaks.begin(), breaks.end()),
                                                      options_of(epsabs, epsrel, limit, fused)));
}

// _qawce(f, a, b, c, args, epsabs, epsrel, limit, fused) -> the quadrature tuple: QUADPACK's qawce, the principal
// value of f(x) / (x − c) over [a, b].
quadrature_tuple quadrature_qawce(PyObject* f, double a, double b, double c, PyObject* args, double epsabs, double epsrel, int limit,
                                  bool fused)
{
    const integrand function {f, args};
    return as_tuple(numerical::quadrature_cauchy(function, a, b, c, options_of(epsabs, epsrel, limit, fused)));
}

// _qawse(f, a, b, alpha, beta, integr, args, epsabs, epsrel, limit, fused) -> the quadrature tuple: QUADPACK's qawse,
// f(x) (x − a)^alpha (b − x)^beta, times log(x − a) (integr 2), log(b − x) (3) or both (4).
quadrature_tuple quadrature_qawse(PyObject* f, double a, double b, double alpha, double beta, int integr, PyObject* args, double epsabs,
                                  double epsrel, int limit, bool fused)
{
    const integrand function {f, args};
    return as_tuple(numerical::quadrature_algebraic(function, a, b, alpha, beta, integr, options_of(epsabs, epsrel, limit, fused)));
}

// _qawoe(f, a, b, omega, integr, args, epsabs, epsrel, limit, maxp1, icall, momcom, chebmo, fused) -> (result, abserr,
// neval, ier, last, alist, blist, rlist, elist, iord, nnlog, momcom, chebmo): QUADPACK's qawoe, f(x) cos(omega x)
// (integr 1) or sin (2) over [a, b]; icall 2 starts from the moments chebmo (25 · maxp1 values, a sequence) and momcom.
oscillatory_tuple quadrature_qawoe(PyObject* f, double a, double b, double omega, int integr, PyObject* args, double epsabs, double epsrel,
                                   int limit, int maxp1, int icall, int momcom, PyObject* chebmo, bool fused)
{
    numerical::oscillatory_result previous;
    const bool                    given {chebmo != Py_None};
    if (given) {
        numerical::buffer<double> moments;
        if (!read_buffer(chebmo, moments)) {
            throw sb::error_already_set {};
        }
        previous.chebmo.assign(moments.begin(), moments.end());
        previous.momcom = momcom;
    }
    const integrand               function {f, args};
    numerical::oscillatory_result r {numerical::quadrature_oscillatory(function, a, b, omega, integr, icall, maxp1,
                                                                       options_of(epsabs, epsrel, limit, fused), given ? &previous : nullptr)};
    return {r.value,
            r.error,
            r.evaluations,
            r.status,
            r.intervals,
            std::move(r.starts),
            std::move(r.ends),
            std::move(r.values),
            std::move(r.errors),
            std::move(r.order),
            std::move(r.moment_levels),
            r.momcom,
            std::move(r.chebmo)};
}

// _qawfe(f, a, omega, integr, args, epsabs, limlst, limit, maxp1, fused) -> (result, abserr, neval, ier, lst, rslst,
// erlst, ierlst): QUADPACK's qawfe, f(x) cos(omega x) (integr 1) or sin (2) over [a, ∞).
fourier_tuple quadrature_qawfe(PyObject* f, double a, double omega, int integr, PyObject* args, double epsabs, int limlst, int limit, int maxp1,
                               bool fused)
{
    const integrand           function {f, args};
    numerical::fourier_result r {numerical::quadrature_fourier(function, a, omega, integr, limlst, maxp1, options_of(epsabs, 0.0, limit, fused))};
    return {r.value, r.error, r.evaluations, r.status, r.cycles, std::move(r.cycle_values), std::move(r.cycle_errors), std::move(r.cycle_status)};
}

} // namespace numerical_binding
