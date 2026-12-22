// NumericAL — Python extension module: the sparse matrices of numerical.sparse, by compressed rows (its helpers in
// binding.hpp). Each matrix arrives as (cols, offsets, columns, values), int64 vectors and a vector of any dtype but bool,
// whose canonical order and bounds numerical.sparse holds: those _csr_from_coo and _csr_from_arrays answer.

#include "binding.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <string_view>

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

    // by_values of a float or complex tensor, an int64 one refused.
    template <typename F>
    PyObject* by_inexact(PyObject* values, const F& f)
    {
        return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) -> PyObject* {
            if constexpr (std::is_same_v<T, std::int64_t>) {
                throw dtype_not_taken("sparse: a float or complex matrix");
            }
            else {
                return f(t);
            }
        });
    }

    // The columns of a right-hand side of `rows` rows, 1 for a vector.
    template <typename T>
    std::size_t columns_beside(const numerical::tensor<T>& b, std::size_t rows)
    {
        const std::vector<std::size_t>& shape {b.shape()};
        if (shape.empty() || shape.size() > 2 || shape[0] != rows) {
            throw numerical::dimension_error("sparse: the right-hand side does not fit the matrix");
        }
        return shape.size() == 1 ? 1 : shape[1];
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

    // (L, U, perm_r, perm_c) by `eliminate(matrix, order)`, the matrix by compressed columns, its columns in their own order where
    // `natural`, else in the one that keeps the factors sparse.
    template <typename F>
    PyObject* by_factors(bool natural, PyObject* offsets, PyObject* rows, PyObject* values, const F& eliminate)
    {
        return by_inexact(values, [&]<typename T>(const numerical::tensor<T>& t) -> PyObject* {
            const std::span<const std::int64_t>  starts {integers(offsets)};
            const std::span<const std::int64_t>  places {integers(rows)};
            const auto                           a {view_of(static_cast<Py_ssize_t>(starts.size()) - 1, offsets, rows, t)};
            numerical::detail::sparse_factors<T> found {computed(t.size(), [&] {
                std::vector<std::size_t> order(a.rows);
                std::iota(order.begin(), order.end(), std::size_t {0});
                if (!natural) {
                    order = numerical::detail::column_ordering {starts, places}.order();
                }
                return eliminate(a, order);
            })};
            PyObject* const lower {wrap_arrays(std::move(found.lower))};
            PyObject* const upper {wrap_arrays(std::move(found.upper))};
            PyObject* const row_places {wrap_vector(std::move(found.row_places))};
            PyObject* const column_places {wrap_vector(std::move(found.column_places))};
            const bool      whole {lower != nullptr && upper != nullptr && row_places != nullptr && column_places != nullptr};
            PyObject* const all {whole ? PyTuple_Pack(4, lower, upper, row_places, column_places) : nullptr};
            for (PyObject* const part : {lower, upper, row_places, column_places}) {
                Py_XDECREF(part);
            }
            return all;
        });
    }

    // A matrix by diagonals read where its Tensors lie: `values` a row for each diagonal.
    template <typename T>
    numerical::detail::dia_view<T> diagonals_of(Py_ssize_t rows, Py_ssize_t cols, PyObject* offsets, const numerical::tensor<T>& values)
    {
        const std::span<const std::int64_t> places {integers(offsets)};
        if (values.shape().size() != 2 || values.shape()[0] != places.size()) {
            throw numerical::dimension_error("sparse: the arrays do not fit one another");
        }
        return {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), places, values.shape()[1], values.data().data()};
    }

    // (offsets, values), the values a matrix of a row for each diagonal.
    template <typename T>
    PyObject* wrap_diagonals(numerical::detail::dia_arrays<T> found)
    {
        const std::size_t count {found.offsets.size()};
        const std::size_t width {count == 0 ? 0 : found.values.size() / count};
        PyObject* const   offsets {wrap_vector(std::move(found.offsets))};
        PyObject* const   values {wrap(any_tensor {numerical::tensor<T> {{count, width}, std::move(found.values)}})};
        PyObject* const   both {offsets == nullptr || values == nullptr ? nullptr : PyTuple_Pack(2, offsets, values)};
        Py_XDECREF(offsets);
        Py_XDECREF(values);
        return both;
    }

    // A matrix by rows of blocks read where its Tensors lie: `values` of rank 3, a block after the other.
    template <typename T>
    numerical::detail::bsr_view<T> blocks_of(PyObject* offsets, PyObject* columns, const numerical::tensor<T>& values)
    {
        const std::span<const std::int64_t> starts {integers(offsets)};
        const std::span<const std::int64_t> places {integers(columns)};
        const std::vector<std::size_t>&     shape {values.shape()};
        if (shape.size() != 3 || starts.empty() || places.size() != shape[0] || static_cast<std::size_t>(starts.back()) != shape[0] || shape[1] == 0 || shape[2] == 0) {
            throw numerical::dimension_error("sparse: the arrays do not fit one another");
        }
        return {starts.size() - 1, {shape[1], shape[2]}, starts.data(), places.data(), values.data().data()};
    }

    // `times(x, width, y)` for a matrix of `rows` × `cols`, x a vector or a matrix of `cols` rows: a Tensor.
    template <typename T, typename F>
    PyObject* product_with(PyObject* other, std::size_t rows, std::size_t cols, std::size_t work, const F& times)
    {
        const numerical::tensor<T>& x {of_dtype<T>(other)};
        const std::size_t           width {columns_beside(x, cols)};
        std::vector<std::size_t>    shape {x.shape()};
        shape[0] = rows;
        numerical::buffer<T> y(rows * width);
        const T* const       from {x.data().data()};
        computed(work * width, [&] { times(from, width, y.data()); });
        return wrap(any_tensor {numerical::tensor<T> {std::move(shape), std::move(y)}});
    }

    // The numbers of `size` bytes each at `from`, of the type F, their bytes reversed where `swapped`, as T's.
    template <typename F, typename T>
    void read_numbers(const char* from, bool swapped, std::span<T> to)
    {
        for (T& value : to) {
            std::array<char, sizeof(F)> bytes {};
            std::copy_n(from, bytes.size(), bytes.begin());
            if (swapped) {
                std::reverse(bytes.begin(), bytes.end());
            }
            value = static_cast<T>(std::bit_cast<F>(bytes));
            from += sizeof(F);
        }
    }

    // A tensor of one axis of the `count` numbers of the type F at `from`.
    template <typename F, typename T>
    PyObject* numbers_of(const char* from, bool swapped, std::size_t count)
    {
        numerical::buffer<T> out(count);
        read_numbers<F>(from, swapped, std::span<T> {out.data(), count});
        return wrap_vector(std::move(out));
    }

    // The same of complex numbers of the parts F.
    template <typename F>
    PyObject* pairs_of(const char* from, bool swapped, std::size_t count)
    {
        numerical::buffer<F> parts(2 * count);
        read_numbers<F>(from, swapped, std::span<F> {parts.data(), 2 * count});
        numerical::buffer<std::complex<F>> out(count);
        for (std::size_t k {0}; k < count; ++k) {
            out[k] = {parts[2 * k], parts[(2 * k) + 1]};
        }
        return wrap_vector(std::move(out));
    }
} // namespace

PyObject* module_from_bytes(PyObject* /*self*/, PyObject* args)
{
    const char* kind {nullptr};
    int         swapped {0};
    PyObject*   data {nullptr};
    if (PyArg_ParseTuple(args, "spO!", &kind, &swapped, &PyBytes_Type, &data) == 0) {
        return nullptr;
    }
    const std::string_view name {kind};
    const char* const      from {PyBytes_AsString(data)};
    const auto             size {static_cast<std::size_t>(PyBytes_Size(data))};
    const bool             turned {swapped != 0};
    try {
        if (name == "i1") {
            return numbers_of<std::int8_t, std::int64_t>(from, turned, size);
        }
        if (name == "u1") {
            return numbers_of<std::uint8_t, std::int64_t>(from, turned, size);
        }
        if (name == "i2") {
            return numbers_of<std::int16_t, std::int64_t>(from, turned, size / 2);
        }
        if (name == "u2") {
            return numbers_of<std::uint16_t, std::int64_t>(from, turned, size / 2);
        }
        if (name == "i4") {
            return numbers_of<std::int32_t, std::int64_t>(from, turned, size / 4);
        }
        if (name == "u4") {
            return numbers_of<std::uint32_t, std::int64_t>(from, turned, size / 4);
        }
        if (name == "i8") {
            return numbers_of<std::int64_t, std::int64_t>(from, turned, size / 8);
        }
        if (name == "f4") {
            return numbers_of<float, float>(from, turned, size / 4);
        }
        if (name == "f8") {
            return numbers_of<double, double>(from, turned, size / 8);
        }
        if (name == "c8") {
            return pairs_of<float>(from, turned, size / 8);
        }
        if (name == "c16") {
            return pairs_of<double>(from, turned, size / 16);
        }
    }
    catch (...) {
        return set_cpp_error();
    }
    PyErr_Format(PyExc_ValueError, "_from_bytes: no numbers of kind %s", kind);
    return nullptr;
}

PyObject* module_splu(PyObject* /*self*/, PyObject* args)
{
    int       natural {0};
    double    threshold {1.0};
    PyObject* offsets {nullptr};
    PyObject* rows {nullptr};
    PyObject* values {nullptr};
    if (PyArg_ParseTuple(args, "pdOOO", &natural, &threshold, &offsets, &rows, &values) == 0) {
        return nullptr;
    }
    return by_factors(natural != 0, offsets, rows, values, [&]<typename T>(const numerical::detail::csr_view<T>& a, const std::vector<std::size_t>& order) {
        return numerical::detail::sparse_elimination<T> {a, threshold}.factors(order);
    });
}

PyObject* module_spilu(PyObject* /*self*/, PyObject* args)
{
    int                            natural {0};
    numerical::incomplete_lu_rules rules;
    int                            by_area {0};
    int                            by_column {0};
    int                            dynamic {0};
    PyObject*                      offsets {nullptr};
    PyObject*                      rows {nullptr};
    PyObject*                      values {nullptr};
    if (PyArg_ParseTuple(args, "pdddpppOOO", &natural, &rules.drop, &rules.fill, &rules.threshold, &by_area, &by_column, &dynamic, &offsets, &rows, &values) == 0) {
        return nullptr;
    }
    rules.by_area = by_area != 0;
    rules.by_column = by_column != 0;
    rules.dynamic = dynamic != 0;
    return by_factors(natural != 0, offsets, rows, values, [&]<typename T>(const numerical::detail::csr_view<T>& a, const std::vector<std::size_t>& order) {
        return numerical::detail::incomplete_elimination<T> {a, rules}.factors(order);
    });
}

PyObject* module_splu_solve(PyObject* /*self*/, PyObject* args)
{
    int                      system {0};
    std::array<PyObject*, 9> given {};
    if (PyArg_ParseTuple(args, "iOOOOOOOOO", &system, given.data(), &given[1], &given[2], &given[3], &given[4], &given[5], &given[6], &given[7], &given[8]) == 0) {
        return nullptr;
    }
    return by_inexact(given[2], [&]<typename T>(const numerical::tensor<T>& t) {
        const auto                          n {static_cast<Py_ssize_t>(integers(given[6]).size())};
        const auto                          l {view_of(n, given[0], given[1], t)};
        const auto                          u {view_of(n, given[3], given[4], of_dtype<T>(given[5]))};
        const std::span<const std::int64_t> row_places {integers(given[6])};
        const std::span<const std::int64_t> column_places {integers(given[7])};
        const numerical::tensor<T>&         b {of_dtype<T>(given[8])};
        const std::size_t                   width {columns_beside(b, l.rows)};
        const T* const                      from {b.data().data()};
        numerical::buffer<T>                x {computed(t.size() * width, [&] {
            return numerical::detail::solve_factored(l, u, row_places, column_places, static_cast<numerical::detail::sparse_system>(system), from, width);
        })};
        return wrap(any_tensor {numerical::tensor<T> {b.shape(), std::move(x)}});
    });
}

PyObject* module_solve_sparse_triangular(PyObject* /*self*/, PyObject* args)
{
    int       lower {0};
    int       across {0};
    int       unit {0};
    PyObject* offsets {nullptr};
    PyObject* columns {nullptr};
    PyObject* values {nullptr};
    PyObject* other {nullptr};
    if (PyArg_ParseTuple(args, "pppOOOO", &lower, &across, &unit, &offsets, &columns, &values, &other) == 0) {
        return nullptr;
    }
    return by_inexact(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto                  a {view_of(static_cast<Py_ssize_t>(integers(offsets).size()) - 1, offsets, columns, t)};
        const numerical::tensor<T>& b {of_dtype<T>(other)};
        const std::size_t           width {columns_beside(b, a.rows)};
        numerical::buffer<T>        x {b.data()};
        computed(t.size() * width, [&] {
            numerical::detail::solve_triangular(a, {.lower = lower != 0, .across = across != 0, .unit = unit != 0, .conjugate = false}, x.data(), width);
        });
        return wrap(any_tensor {numerical::tensor<T> {b.shape(), std::move(x)}});
    });
}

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
PyObject* module_dia_times(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t rows {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  values {nullptr};
    PyObject*  other {nullptr};
    if (PyArg_ParseTuple(args, "nnOOO", &rows, &cols, &offsets, &values, &other) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {diagonals_of(rows, cols, offsets, t)};
        return product_with<T>(other, a.rows, a.cols, t.size(), [&](const T* x, std::size_t width, T* y) { numerical::detail::dia_times(a, x, width, y); });
    });
}

PyObject* module_dia_product(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t rows {0};
    Py_ssize_t inner {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  values {nullptr};
    PyObject*  other_offsets {nullptr};
    PyObject*  other_values {nullptr};
    if (PyArg_ParseTuple(args, "nnnOOOO", &rows, &inner, &cols, &offsets, &values, &other_offsets, &other_values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {diagonals_of(rows, inner, offsets, t)};
        const auto b {diagonals_of(inner, cols, other_offsets, of_dtype<T>(other_values))};
        return wrap_diagonals(computed(t.size() * b.offsets.size(), [&] { return numerical::detail::dia_product(a, b); }));
    });
}

PyObject* module_csr_from_dia(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t rows {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nnOO", &rows, &cols, &offsets, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {diagonals_of(rows, cols, offsets, t)};
        return wrap_arrays(computed(t.size(), [&] { return numerical::detail::csr_from_dia(a); }));
    });
}

PyObject* module_dia_from_csr(PyObject* /*self*/, PyObject* args)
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
        return wrap_diagonals(computed(t.size(), [&] { return numerical::detail::dia_from_csr(a); }));
    });
}

PyObject* module_csr_blocks(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t high {0};
    Py_ssize_t wide {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nnnOOO", &high, &wide, &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {view_of(cols, offsets, columns, t)};
        return PyLong_FromSize_t(computed(t.size(), [&] { return numerical::detail::csr_blocks(a, {static_cast<std::size_t>(high), static_cast<std::size_t>(wide)}); }));
    });
}

PyObject* module_bsr_from_csr(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t high {0};
    Py_ssize_t wide {0};
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    if (PyArg_ParseTuple(args, "nnnOOO", &high, &wide, &cols, &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto                           a {view_of(cols, offsets, columns, t)};
        const numerical::detail::block_shape shape {static_cast<std::size_t>(high), static_cast<std::size_t>(wide)};
        if (shape.rows == 0 || shape.cols == 0 || a.rows % shape.rows != 0 || a.cols % shape.cols != 0) {
            throw numerical::dimension_error("sparse: the blocks do not fit the matrix");
        }
        return wrap_arrays(computed(t.size(), [&] { return numerical::detail::bsr_from_csr(a, shape); }));
    });
}

PyObject* module_csr_from_bsr(PyObject* /*self*/, PyObject* args)
{
    PyObject* offsets {nullptr};
    PyObject* columns {nullptr};
    PyObject* values {nullptr};
    if (PyArg_ParseTuple(args, "OOO", &offsets, &columns, &values) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {blocks_of(offsets, columns, t)};
        return wrap_arrays(computed(t.size(), [&] { return numerical::detail::csr_from_bsr(a); }));
    });
}

PyObject* module_bsr_times(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t cols {0};
    PyObject*  offsets {nullptr};
    PyObject*  columns {nullptr};
    PyObject*  values {nullptr};
    PyObject*  other {nullptr};
    if (PyArg_ParseTuple(args, "nOOOO", &cols, &offsets, &columns, &values, &other) == 0) {
        return nullptr;
    }
    return by_values(values, [&]<typename T>(const numerical::tensor<T>& t) {
        const auto a {blocks_of(offsets, columns, t)};
        return product_with<T>(other, a.rows * a.shape.rows, static_cast<std::size_t>(cols), t.size(),
                               [&](const T* x, std::size_t width, T* y) { numerical::detail::bsr_times(a, x, width, y); });
    });
}

} // namespace numerical_binding
