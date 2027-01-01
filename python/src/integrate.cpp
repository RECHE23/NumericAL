// NumericAL — Python extension module: adaptive quadrature, as scipy.integrate.quad's QUADPACK, and ODEPACK's
// lsoda (its helpers in binding.hpp).

#include "binding.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <span>
#include <variant>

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

    // The lists of the subintervals made, without the room past them: an infodict's zeros are added where one is asked.
    template <typename... Lists>
    void cut(int intervals, Lists&... lists)
    {
        const auto made {static_cast<std::size_t>(std::max(intervals, 0))};
        (lists.resize(std::min(lists.size(), made)), ...);
    }

    quadrature_tuple as_tuple(numerical::quadrature_result&& r)
    {
        cut(r.intervals, r.starts, r.ends, r.values, r.errors, r.order, r.levels);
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
        return numerical::quadrature_options {epsabs, epsrel, limit, fused, false}; // the lists of the subintervals made alone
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
    cut(r.intervals, r.starts, r.ends, r.values, r.errors, r.order, r.moment_levels);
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

namespace {

    constexpr const char* lsoda_name {"numerical.lsoda"};

    // The solver, and whether one of its steps is being taken: the functions it calls may call it, and so may another thread.
    struct held_lsoda
    {
        numerical::lsoda  solver;
        std::atomic<bool> busy {false};

        explicit held_lsoda(numerical::lsoda&& begun)
            : solver {std::move(begun)}
        {
        }
    };

    // The solver for this scope alone, or the Python error in its place.
    class lsoda_hold
    {
      public:
        explicit lsoda_hold(held_lsoda& held)
            : held_ {held.busy.exchange(true, std::memory_order_acquire) ? nullptr : &held}
        {
            if (held_ == nullptr) {
                PyErr_SetString(PyExc_RuntimeError, "a step of this solver is being taken");
            }
        }

        ~lsoda_hold()
        {
            if (held_ != nullptr) {
                held_->busy.store(false, std::memory_order_release);
            }
        }

        lsoda_hold(const lsoda_hold&) = delete;
        lsoda_hold(lsoda_hold&&) = delete;
        lsoda_hold& operator=(const lsoda_hold&) = delete;
        lsoda_hold& operator=(lsoda_hold&&) = delete;

        [[nodiscard]] bool taken() const
        {
            return held_ != nullptr;
        }

      private:
        held_lsoda* held_;
    };

    void destroy_lsoda(PyObject* capsule)
    {
        delete static_cast<held_lsoda*>(PyCapsule_GetPointer(capsule, lsoda_name)); // NOLINT(cppcoreguidelines-owning-memory): the capsule's own
    }

    // An object this scope owns, or the Python error in its place.
    class owned
    {
      public:
        explicit owned(PyObject* object)
            : object_ {object}
        {
            if (object == nullptr) {
                throw sb::error_already_set {};
            }
        }

        owned(const owned&)            = delete;
        owned(owned&&)                 = delete;
        owned& operator=(const owned&) = delete;
        owned& operator=(owned&&)      = delete;

        ~owned()
        {
            Py_DECREF(object_);
        }

        [[nodiscard]] PyObject* get() const
        {
            return object_;
        }

      private:
        PyObject* object_;
    };

    PyObject* vector_of(std::span<const double> elements)
    {
        return wrap(any_tensor {numerical::tensor<double> {{elements.size()}, numerical::buffer<double>(elements.begin(), elements.end())}});
    }

    // function(t, y), y a new Tensor: one the function may keep.
    PyObject* called(PyObject* function, double t, std::span<const double> y)
    {
        const owned state {vector_of(y)};
        return PyObject_CallFunction(function, "dO", t, state.get());
    }

    // The elements of a float64 Tensor of `count` over `rank` axes, or nullptr for anything else.
    const double* elements_of(PyObject* obj, std::size_t rank, std::size_t count)
    {
        if (PyObject_TypeCheck(obj, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) == 0) {
            return nullptr;
        }
        const auto* const t {std::get_if<numerical::tensor<double>>(as_tensor(obj))};
        return t != nullptr && t->rank() == rank && t->size() == count ? t->data().data() : nullptr;
    }

    // Whether `obj` is a list of as many floats, Python's or float64 Tensors of rank 0, as `out`, then read into it.
    bool read_floats(PyObject* obj, std::span<double> out)
    {
        if (PyList_CheckExact(obj) == 0 || PyList_Size(obj) != static_cast<Py_ssize_t>(out.size())) {
            return false;
        }
        for (std::size_t i {0}; i < out.size(); ++i) {
            PyObject* const item {PyList_GetItem(obj, static_cast<Py_ssize_t>(i))}; // borrowed
            if (PyFloat_CheckExact(item) != 0) {
                out[i] = PyFloat_AsDouble(item);
            }
            else if (const double* const element {elements_of(item, 0, 1)}; element != nullptr) {
                out[i] = *element;
            }
            else {
                return false;
            }
        }
        return true;
    }
} // namespace

PyObject* module_lsoda(PyObject* /*self*/, PyObject* args)
{
    double                   t0 {0.0};
    double                   end {0.0};
    PyObject*                state {nullptr};
    PyObject*                rtol {nullptr};
    PyObject*                atol {nullptr};
    numerical::lsoda_options options;
    Py_ssize_t               lower {0};
    Py_ssize_t               upper {0};
    if (PyArg_ParseTuple(args, "dOdOOdddnn", &t0, &state, &end, &rtol, &atol, &options.first_step, &options.least_step,
                         &options.largest_step, &lower, &upper) == 0) {
        return nullptr;
    }
    try {
        const auto elements = [](PyObject* obj) { return of_dtype<double>(obj).data(); };
        const auto y0       {elements(state)};
        const auto relative {elements(rtol)};
        const auto absolute {elements(atol)};
        options.relative_tolerance.assign(relative.begin(), relative.end());
        options.absolute_tolerance.assign(absolute.begin(), absolute.end());
        if (lower >= 0) {
            options.band = numerical::jacobian_band {static_cast<std::size_t>(lower), static_cast<std::size_t>(upper)};
        }
        auto            held {std::make_unique<held_lsoda>(numerical::lsoda {t0, std::span<const double> {y0.data(), y0.size()}, end, std::move(options)})};
        PyObject* const capsule {PyCapsule_New(held.get(), lsoda_name, destroy_lsoda)};
        if (capsule != nullptr) {
            static_cast<void>(held.release());
        }
        return capsule;
    }
    catch (...) {
        return set_cpp_error();
    }
}

PyObject* module_lsoda_step(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* fun {nullptr};
    PyObject* read {nullptr};
    PyObject* jac {nullptr};
    if (PyArg_ParseTuple(args, "OOOO", &capsule, &fun, &read, &jac) == 0) {
        return nullptr;
    }
    auto* const held {static_cast<held_lsoda*>(PyCapsule_GetPointer(capsule, lsoda_name))};
    if (held == nullptr) {
        return nullptr;
    }
    const auto slope = [fun, read](double t, std::span<const double> y, std::span<double> out) {
        const owned answer {called(fun, t, y)};
        if (const double* const direct {elements_of(answer.get(), 1, out.size())}; direct != nullptr) {
            std::copy_n(direct, out.size(), out.begin());
        }
        else if (!read_floats(answer.get(), out)) {
            const owned vector {PyObject_CallFunctionObjArgs(read, answer.get(), nullptr)};
            const auto  elements {of_dtype<double>(vector.get()).data()};
            if (elements.size() != out.size()) {
                throw numerical::dimension_error("lsoda: the right-hand side has one value for each component");
            }
            std::ranges::copy(elements, out.begin());
        }
    };
    const auto jacobian = [jac](double t, std::span<const double> y, std::span<double> out) {
        const owned       answer {called(jac, t, y)};
        const auto        elements {of_dtype<double>(answer.get()).data()}; // by rows
        const std::size_t columns {y.size()};
        const std::size_t rows {out.size() / columns};
        if (elements.size() != out.size()) {
            throw numerical::dimension_error("lsoda: the Jacobian has a column for each component");
        }
        for (std::size_t j {0}; j < columns; ++j) {
            for (std::size_t i {0}; i < rows; ++i) {
                out[i + (j * rows)] = elements[(i * columns) + j];
            }
        }
    };
    Py_INCREF(capsule); // whatever the functions let go of
    PyObject* result {nullptr};
    if (const lsoda_hold hold {*held}; hold.taken()) {
        try {
            const numerical::lsoda_status status {jac == Py_None ? held->solver.step(slope) : held->solver.step(slope, jacobian)};
            const owned                   state {vector_of(held->solver.state())};
            result = Py_BuildValue("idOnn", static_cast<int>(status), held->solver.time(), state.get(), static_cast<Py_ssize_t>(held->solver.evaluations()),
                                   static_cast<Py_ssize_t>(held->solver.jacobians()));
        }
        catch (...) {
            result = set_cpp_error();
        }
    }
    Py_DECREF(capsule);
    return result;
}

PyObject* module_lsoda_interpolant(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    if (PyArg_ParseTuple(args, "O", &capsule) == 0) {
        return nullptr;
    }
    auto* const held {static_cast<held_lsoda*>(PyCapsule_GetPointer(capsule, lsoda_name))};
    if (held == nullptr) {
        return nullptr;
    }
    const lsoda_hold hold {*held};
    if (!hold.taken()) {
        return nullptr;
    }
    try {
        const numerical::lsoda_interpolant p {held->solver.interpolant()};
        const std::size_t                  terms {p.order + 1};
        const std::size_t                  rows {p.columns.size() / terms};
        numerical::buffer<double>          elements(p.columns.size());
        for (std::size_t j {0}; j < terms; ++j) {
            for (std::size_t i {0}; i < rows; ++i) {
                elements[(i * terms) + j] = p.columns[i + (j * rows)];
            }
        }
        const owned columns {wrap(any_tensor {numerical::tensor<double> {{rows, terms}, std::move(elements)}})};
        return Py_BuildValue("dO", p.step, columns.get());
    }
    catch (...) {
        return set_cpp_error();
    }
}
} // namespace numerical_binding
