// NumericAL — Python extension module: the basis of numerical.sparse.linalg's Krylov methods (its helpers in binding.hpp). It lies in a
// capsule the method alone holds, for it changes where a Tensor does not.

#include "binding.hpp"

#include <array>
#include <complex>
#include <variant>

namespace numerical_binding {

namespace {

    using numerical::detail::krylov_basis;
    using any_basis = std::variant<krylov_basis<double>, krylov_basis<float>, krylov_basis<std::complex<double>>, krylov_basis<std::complex<float>>>;

    constexpr const char* capsule_name {"numerical.krylov_basis"};

    void destroy_basis(PyObject* capsule)
    {
        delete static_cast<any_basis*>(PyCapsule_GetPointer(capsule, capsule_name)); // NOLINT(cppcoreguidelines-owning-memory): the capsule's own
    }

    // `f(basis)` for the basis a capsule holds; a C++ exception as a Python one.
    template <typename F>
    PyObject* by_basis(PyObject* capsule, const F& f)
    {
        auto* const held {static_cast<any_basis*>(PyCapsule_GetPointer(capsule, capsule_name))};
        if (held == nullptr) {
            return nullptr;
        }
        try {
            return std::visit(f, *held);
        }
        catch (...) {
            return set_cpp_error();
        }
    }

    // The elements of a vector.
    template <typename T>
    std::span<const T> elements_of(PyObject* obj)
    {
        const numerical::tensor<T>& t {of_dtype<T>(obj)};
        if (t.shape().size() != 1) {
            throw numerical::dimension_error("krylov: a vector");
        }
        return {t.data().data(), t.size()};
    }

    // The matrix whose rows are combinations' factors.
    template <typename T>
    const numerical::tensor<T>& factors_of(PyObject* obj)
    {
        const numerical::tensor<T>& t {of_dtype<T>(obj)};
        if (t.shape().size() != 2) {
            throw numerical::dimension_error("krylov: a matrix of factors");
        }
        return t;
    }

    template <typename T>
    PyObject* vector_of(numerical::buffer<T> elements)
    {
        const std::size_t count {elements.size()};
        return wrap(any_tensor {numerical::tensor<T> {{count}, std::move(elements)}});
    }

} // namespace

PyObject* module_krylov_basis(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t capacity {0};
    PyObject*  like {nullptr};
    if (PyArg_ParseTuple(args, "nO", &capacity, &like) == 0) {
        return nullptr;
    }
    const any_tensor* const held {as_tensor(like)};
    if (held == nullptr) {
        return nullptr;
    }
    try {
        return std::visit([&]<typename T>(const numerical::tensor<T>& t) -> PyObject* {
            if constexpr (std::is_same_v<T, std::int64_t> || std::is_same_v<T, boolean>) {
                throw dtype_not_taken("krylov: a float or complex vector");
            }
            else {
                auto            basis {std::make_unique<any_basis>(krylov_basis<T>(static_cast<std::size_t>(capacity), t.size()))};
                PyObject* const capsule {PyCapsule_New(basis.get(), capsule_name, destroy_basis)};
                if (capsule != nullptr) {
                    static_cast<void>(basis.release());
                }
                return capsule;
            }
        }, *held);
    }
    catch (...) {
        return set_cpp_error();
    }
}

PyObject* module_krylov_add(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* x {nullptr};
    double    scale {0.0};
    if (PyArg_ParseTuple(args, "OOd", &capsule, &x, &scale) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(krylov_basis<T>& basis) {
        basis.add(elements_of<T>(x), scale);
        const std::span<const T> added {basis[basis.size() - 1]};
        return vector_of(numerical::buffer<T>(added.begin(), added.end()));
    });
}

PyObject* module_krylov_components(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* x {nullptr};
    if (PyArg_ParseTuple(args, "OO", &capsule, &x) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(const krylov_basis<T>& basis) {
        const std::span<const T> from {elements_of<T>(x)};
        return vector_of(computed(from.size() * basis.size(), [&] { return basis.components(from); }));
    });
}

PyObject* module_krylov_subtract(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* by {nullptr};
    PyObject* x {nullptr};
    if (PyArg_ParseTuple(args, "OOO", &capsule, &by, &x) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(const krylov_basis<T>& basis) {
        const std::span<const T> factors {elements_of<T>(by)};
        const std::span<const T> from {elements_of<T>(x)};
        numerical::buffer<T>     left(from.begin(), from.end());
        computed(from.size() * basis.size(), [&] { basis.subtract(factors, left); });
        return vector_of(std::move(left));
    });
}

PyObject* module_krylov_clear(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* x {nullptr};
    if (PyArg_ParseTuple(args, "OO", &capsule, &x) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(const krylov_basis<T>& basis) -> PyObject* {
        const std::span<const T> from {elements_of<T>(x)};
        numerical::buffer<T>     left(from.begin(), from.end());
        numerical::buffer<T>     along(basis.size());
        const auto               lengths {computed(from.size() * basis.size() * 4, [&] { return basis.clear(left, along); })};
        PyObject* const          rest {vector_of(std::move(left))};
        PyObject* const          found {vector_of(std::move(along))};
        PyObject* const          all {rest == nullptr || found == nullptr ? nullptr : Py_BuildValue("OOdd", rest, found, lengths.before, lengths.after)};
        Py_XDECREF(rest);
        Py_XDECREF(found);
        return all;
    });
}

PyObject* module_krylov_combine(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* by {nullptr};
    if (PyArg_ParseTuple(args, "OO", &capsule, &by) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(const krylov_basis<T>& basis) {
        const numerical::tensor<T>& factors {factors_of<T>(by)};
        const std::size_t           rows {factors.shape()[0]};
        const T* const              from {factors.data().data()};
        numerical::buffer<T>        out(numerical::detail::checked_mul(rows, basis.length()));
        computed(factors.size() * basis.length(), [&] { basis.combine(from, rows, factors.shape()[1], out.data()); });
        return wrap(any_tensor {numerical::tensor<T> {{rows, basis.length()}, std::move(out)}});
    });
}

PyObject* module_krylov_turn(PyObject* /*self*/, PyObject* args)
{
    PyObject* capsule {nullptr};
    PyObject* by {nullptr};
    if (PyArg_ParseTuple(args, "OO", &capsule, &by) == 0) {
        return nullptr;
    }
    return by_basis(capsule, [&]<typename T>(krylov_basis<T>& basis) -> PyObject* {
        const numerical::tensor<T>& factors {factors_of<T>(by)};
        const T* const              from {factors.data().data()};
        computed(factors.size() * basis.length(), [&] { basis.turn(from, factors.shape()[0], factors.shape()[1]); });
        return Py_NewRef(Py_None);
    });
}

} // namespace numerical_binding
