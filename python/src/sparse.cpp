// NumericAL — Python extension module: the sparse matrices of numerical.sparse, by compressed rows (its helpers in
// binding.hpp). Each matrix arrives as (cols, offsets, columns, values), int64 vectors and a vector of any dtype but bool,
// whose canonical order and bounds numerical.sparse holds: those _csr_from_coo and _csr_from_arrays answer.

#include "binding.hpp"

namespace numerical_binding {

namespace {

    // The elements of an int64 Tensor, or an exception.
    std::span<const std::int64_t> integers(PyObject* obj)
    {
        const any_tensor* const held {as_tensor(obj)};
        if (held == nullptr) {
            throw sb::error_already_set {};
        }
        const auto* const t {std::get_if<int_tensor>(held)};
        if (t == nullptr) {
            throw dtype_not_taken("sparse: the indices are an int64 tensor");
        }
        return {t->data().data(), t->size()};
    }

    // A matrix read where its Tensors lie, of the element type of `values`.
    template <typename T>
    numerical::detail::csr_view<T> view_of(Py_ssize_t cols, PyObject* offsets, PyObject* columns, const numerical::tensor<T>& values)
    {
        const std::span<const std::int64_t> starts {integers(offsets)};
        const std::span<const std::int64_t> places {integers(columns)};
        if (starts.empty() || places.size() != values.size() || static_cast<std::size_t>(starts.back()) != values.size()) {
            throw numerical::dimension_error("sparse: the arrays do not fit one another");
        }
        return {starts.size() - 1, static_cast<std::size_t>(cols), starts.data(), places.data(), values.data().data()};
    }

    template <typename T>
    PyObject* wrap_vector(numerical::buffer<T>&& elements)
    {
        const std::size_t count {elements.size()};
        return wrap(any_tensor {numerical::tensor<T> {{count}, std::move(elements)}});
    }

    // (offsets, columns, values), each a Tensor.
    template <typename T>
    PyObject* wrap_arrays(numerical::detail::csr_arrays<T> arrays)
    {
        PyObject* const offsets {wrap_vector(std::move(arrays.offsets))};
        PyObject* const columns {wrap_vector(std::move(arrays.columns))};
        PyObject* const values {wrap_vector(std::move(arrays.values))};
        PyObject* const all {offsets == nullptr || columns == nullptr || values == nullptr ? nullptr : PyTuple_Pack(3, offsets, columns, values)};
        Py_XDECREF(offsets);
        Py_XDECREF(columns);
        Py_XDECREF(values);
        return all;
    }

    // `f(tensor)` for the tensor `values` holds, of any dtype but bool; a C++ exception as a Python one.
    template <typename F>
    PyObject* by_values(PyObject* values, const F& f)
    {
        const any_tensor* const held {arithmetic_tensor(values)};
        if (held == nullptr) {
            return nullptr;
        }
        try {
            return std::visit([&]<typename T>(const numerical::tensor<T>& t) -> PyObject* {
                if constexpr (std::is_same_v<T, boolean>) {
                    return nullptr; // arithmetic_tensor refused it
                }
                else {
                    return f(t);
                }
            }, *held);
        }
        catch (...) {
            return set_cpp_error();
        }
    }

    // The other operand's tensor, of the first one's element type.
    template <typename T>
    const numerical::tensor<T>& of_dtype(PyObject* obj)
    {
        const any_tensor* const held {as_tensor(obj)};
        if (held == nullptr) {
            throw sb::error_already_set {};
        }
        const auto* const t {std::get_if<numerical::tensor<T>>(held)};
        if (t == nullptr) {
            throw dtype_not_taken("sparse: the operands share one dtype");
        }
        return *t;
    }

    // `f()`, the GIL released where `work` elements pay for it.
    template <typename F>
    auto computed(std::size_t work, const F& f)
    {
        const sb::scoped_gil_release unlocked {releases_gil(work)};
        return f();
    }
} // namespace

PyObject* module_csr_from_coo(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t rows {0};
    Py_ssize_t cols {0};
    PyObject*  row {nullptr};
    PyObject*  column {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nnOOO", &rows, &cols, &row, &column, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const std::span<const std::int64_t> i {integers(row)};
        const std::span<const std::int64_t> j {integers(column)};
        const std::span<const T>            v {t.data().data(), t.size()};
        return wrap_arrays(computed(v.size(), [&] {
            return numerical::detail::csr_from_triplets<T>(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), i, j, v);
        }));
    });
}

PyObject* module_csr_from_arrays(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nOOO", &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const std::span<const std::int64_t> starts {integers(offsets)};
        const std::span<const std::int64_t> places {integers(columns)};
        const std::span<const T>            v {t.data().data(), t.size()};
        return wrap_arrays(computed(v.size(), [&] { return numerical::detail::csr_from_arrays<T>(static_cast<std::size_t>(cols), starts, places, v); }));
    });
}

PyObject* module_csr_transposed(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nOOO", &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(cols, offsets, columns, t)};
        return wrap_arrays(computed(t.size(), [&] { return numerical::detail::csr_transposed(a); }));
    });
}

PyObject* module_csr_times(PyObject* /*self*/, PyObject* args)
{
    int        transposed {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    PyObject*  other {nullptr};
    if (PyArg_ParseTuple(args, "pnOOOO", &transposed, &cols, &offsets, &columns, &values, &other) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto                  a {view_of(cols, offsets, columns, t)};
        const numerical::tensor<T>& x {of_dtype<T>(other)};
        const std::size_t           rank {x.shape().size()};
        if (rank < 1 || rank > 2 || x.shape()[0] != (transposed != 0 ? a.rows : a.cols)) {
            throw numerical::dimension_error("sparse: the other operand does not fit the matrix");
        }
        std::vector<std::size_t> shape {x.shape()};
        const std::size_t        width {rank == 1 ? 1 : shape[1]};
        shape[0] = transposed != 0 ? a.cols : a.rows;
        const T* const       from {x.data().data()};
        numerical::buffer<T> y(shape[0] * width);
        computed(t.size() * width, [&] {
            transposed != 0 ? numerical::detail::csr_transposed_times(a, from, width, y.data()) : numerical::detail::csr_times(a, from, width, y.data());
        });
        return wrap(any_tensor {numerical::tensor<T> {std::move(shape), std::move(y)}});
    });
}

PyObject* module_csr_product(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t               inner {0};
    Py_ssize_t               cols {0};
    std::array<PyObject*, 6> given {};
    if (PyArg_ParseTuple(args, "nOOOnOOO", &inner, given.data(), &given[1], &given[2], &cols, &given[3], &given[4], &given[5]) == 0) {
        return nullptr;
    }
    return by_values(given[2], [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(inner, given[0], given[1], t)};
        const auto b {view_of(cols, given[3], given[4], of_dtype<T>(given[5]))};
        if (a.cols != b.rows) {
            throw numerical::dimension_error("sparse: the matrix's columns do not match the other's rows");
        }
        return wrap_arrays(computed(a.stored() + b.stored(), [&] { return numerical::detail::csr_product(a, b); }));
    });
}

PyObject* module_csr_combined(PyObject* /*self*/, PyObject* args)
{
    int                      operation {0};
    Py_ssize_t               cols {0};
    std::array<PyObject*, 6> given {};
    if (PyArg_ParseTuple(args, "inOOOOOO", &operation, &cols, given.data(), &given[1], &given[2], &given[3], &given[4], &given[5]) == 0) {
        return nullptr;
    }
    return by_values(given[2], [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(cols, given[0], given[1], t)};
        const auto b {view_of(cols, given[3], given[4], of_dtype<T>(given[5]))};
        if (a.rows != b.rows) {
            throw numerical::dimension_error("sparse: the shapes differ");
        }
        return wrap_arrays(computed(a.stored() + b.stored(),
                                       [&] { return numerical::detail::csr_combined(static_cast<numerical::sparse_operation>(operation), a, b); }));
    });
}

PyObject* module_csr_selected(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    PyObject*  rows {nullptr};
    if (PyArg_ParseTuple(args, "nOOOO", &cols, &offsets, &columns, &values, &rows) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(cols, offsets, columns, t)};
        const auto chosen {integers(rows)};
        return wrap_arrays(computed(chosen.size(), [&] { return numerical::detail::csr_selected(a, chosen); }));
    });
}

PyObject* module_csr_sampled(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    PyObject*  row {nullptr};
    PyObject*  column {nullptr};
    if (PyArg_ParseTuple(args, "nOOOOO", &cols, &offsets, &columns, &values, &row, &column) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(cols, offsets, columns, t)};
        const auto i {integers(row)};
        const auto j {integers(column)};
        return wrap_vector(computed(i.size(), [&] { return numerical::detail::csr_sampled(a, i, j); }));
    });
}

PyObject* module_csr_extremes(PyObject* /*self*/, PyObject* args)
{
    int        largest {0};
    int        stored_only {0};
    int        skip_nan {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "pppnOOO", &largest, &stored_only, &skip_nan, &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) -> PyObject* {
        const auto                                      a {view_of(cols, offsets, columns, t)};
        numerical::detail::row_extremes<T>              found {computed(t.size(), [&] {
            return numerical::detail::csr_extremes(a, largest != 0, stored_only != 0, skip_nan != 0);
        })};
        PyObject* const extremes {wrap_vector(std::move(found.values))};
        PyObject* const places {wrap_vector(std::move(found.columns))};
        PyObject* const both {extremes == nullptr || places == nullptr ? nullptr : PyTuple_Pack(2, extremes, places)};
        Py_XDECREF(extremes);
        Py_XDECREF(places);
        return both;
    });
}

PyObject* module_csr_dense(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nOOO", &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto               a {view_of(cols, offsets, columns, t)};
        std::vector<std::size_t> shape {a.rows, a.cols};
        return wrap(any_tensor {numerical::tensor<T> {std::move(shape), computed(t.size(), [&] { return numerical::detail::csr_dense(a); })}});
    });
}
} // namespace numerical_binding
