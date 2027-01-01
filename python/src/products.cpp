// NumericAL — Python extension module: the products, einsum, indexing, reshaping and creation (their helpers in
// binding.hpp).

#include "binding.hpp"

namespace numerical_binding {

// einsum(spec, *operands): all operands must share a dtype.
PyObject* module_einsum(PyObject* /*self*/, PyObject* args)
{
    const Py_ssize_t count = PyTuple_Size(args);
    if (count < 2) {
        PyErr_SetString(sciforge_module_error(), "einsum(spec, *operands) needs a spec and ≥1 operand");
        return nullptr;
    }
    PyObject* spec_bytes = PyUnicode_AsUTF8String(PyTuple_GetItem(args, 0)); // new ref
    if (spec_bytes == nullptr) {
        return nullptr;
    }
    char*      spec_data = nullptr;
    Py_ssize_t spec_size = 0;
    if (PyBytes_AsStringAndSize(spec_bytes, &spec_data, &spec_size) < 0) {
        Py_DECREF(spec_bytes);
        return nullptr;
    }
    const std::string spec {spec_data, static_cast<std::size_t>(spec_size)};
    Py_DECREF(spec_bytes);

    std::vector<const any_tensor*> holders;
    holders.reserve(static_cast<std::size_t>(count - 1));
    std::size_t elements {0};
    for (Py_ssize_t i = 1; i < count; ++i) {
        const any_tensor* h = arithmetic_tensor(PyTuple_GetItem(args, i));
        if (h == nullptr) {
            return nullptr;
        }
        holders.push_back(h);
        elements += count_of(*h);
    }
    for (const any_tensor* h : holders) {
        if (h->index() != holders.front()->index()) {
            PyErr_SetString(sciforge_module_error(), "einsum operands must share one dtype");
            return nullptr;
        }
    }
    try {
        std::optional<any_tensor> result;
        if (is_int(*holders.front())) { // NumPy's integers: wrapped, computed on their unsigned bits (the same bits)
            std::vector<numerical::tensor<std::uint64_t>> bits;
            bits.reserve(holders.size());
            for (const any_tensor* h : holders) {
                const int_tensor&                   t {std::get<int_tensor>(*h)};
                numerical::buffer<std::uint64_t>    data(t.size());
                std::transform(t.data().begin(), t.data().end(), data.begin(), [](std::int64_t x) { return std::bit_cast<std::uint64_t>(x); });
                bits.emplace_back(t.shape(), std::move(data));
            }
            std::vector<const numerical::tensor<std::uint64_t>*> operands;
            for (const numerical::tensor<std::uint64_t>& t : bits) {
                operands.push_back(&t);
            }
            std::optional<numerical::tensor<std::uint64_t>> product;
            {
                const sb::scoped_gil_release unlocked {releases_gil(elements)};
                product.emplace(numerical::detail::einsum_impl<std::uint64_t>(spec, operands));
            }
            numerical::buffer<std::int64_t> data(product->size());
            std::transform(product->data().begin(), product->data().end(), data.begin(), [](std::uint64_t x) { return std::bit_cast<std::int64_t>(x); });
            return wrap(any_tensor {int_tensor {product->shape(), std::move(data)}});
        }
        {
            const sb::scoped_gil_release unlocked {releases_gil(elements)};
            visit_arithmetic([&](const auto& first) {
                           using tensor_type = std::decay_t<decltype(first)>;
                           std::vector<const tensor_type*> operands;
                           operands.reserve(holders.size());
                           for (const any_tensor* h : holders) {
                               operands.push_back(&std::get<tensor_type>(*h));
                           }
                           result.emplace(numerical::detail::einsum_impl<element_of_t<tensor_type>>(spec, operands));
                       }, *holders.front());
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

PyObject* module_set_matmul_fallback(PyObject* /*self*/, PyObject* fallback)
{
    PyObject* previous {matmul_fallback};
    matmul_fallback = Py_NewRef(fallback);
    Py_XDECREF(previous);
    Py_RETURN_NONE;
}

// `self @ other` for two Tensors of one dtype, each a vector or a matrix, as `_matmul` computes it (the same
// einsum), without its Python frame, attribute reads and spec lookup: a product of order 64 took 4.8 µs through
// it, 3.4 in C++.
PyObject* tensor_matmul(PyObject* self, PyObject* other)
{
    if (PyObject_TypeCheck(other, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0) {
        const any_tensor* a = as_tensor(self);
        const any_tensor* b = as_tensor(other);
        if (a == nullptr || b == nullptr) {
            return nullptr;
        }
        // A view (a transpose) read where it lies, as a column-major NumPy array is, by the products' kernels for
        // that layout: the same bits as its copy's, and no copy made (M1 Pro, one thread: a transpose times B of
        // order 100 20.8 → 18.6 µs, a vector times the transpose 5.9 → 2.2, A times a transpose of order 112 25.3 → 21.2).
        const auto is_view = [](const any_tensor& t) { return std::visit([](const auto& x) { return !x.contiguous(); }, t); };
        if (is_view(*a) || is_view(*b)) {
            if (const std::optional<PyObject*> product {borrowed_product(self, other)}) {
                return *product;
            }
        }
        const std::size_t ranks[2] {shape_of(*a).size(), shape_of(*b).size()};
        static constexpr std::array<std::array<const char*, 2>, 2> specs {{{"i,i->", "i,ij->j"}, {"ij,j->i", "ij,jk->ik"}}};
        // inner dimensions that differ go to the fallback, which says so with both shapes
        if (a->index() == b->index() && !is_bool(*a) && !is_int(*a) && ranks[0] >= 1 && ranks[0] <= 2 && ranks[1] >= 1 && ranks[1] <= 2
            && shape_of(*a).back() == shape_of(*b).front()) {
            const std::string spec {specs.at(ranks[0] - 1).at(ranks[1] - 1)};
            try {
                std::optional<any_tensor> result;
                {
                    const sb::scoped_gil_release unlocked {releases_gil(count_of(*a) + count_of(*b))};
                    visit_arithmetic([&](const auto& x) {
                                   using tensor_type = std::decay_t<decltype(x)>;
                                   const std::vector<const tensor_type*> operands {&x, &std::get<tensor_type>(*b)};
                                   result.emplace(numerical::detail::einsum_impl<element_of_t<tensor_type>>(spec, operands));
                               }, *a);
                }
                return wrap(std::move(*result));
            }
            catch (...) {
                return set_cpp_error();
            }
        }
    }
    else if (const std::optional<PyObject*> product {borrowed_product(self, other)}) { // a NumPy array, read in place
        return *product;
    }
    if (matmul_fallback == nullptr) {
        PyErr_SetString(sciforge_module_error(), "Tensor._matmul: numerical/__init__.py set no fallback");
        return nullptr;
    }
    return PyObject_CallFunctionObjArgs(matmul_fallback, self, other, nullptr);
}

// _matmul_nd(a, b) -> Tensor: numerical::matmul, the product of two stacks of one dtype, their leading axes broadcast
// (int64 wrapped, as NumPy's).
PyObject* module_matmul_nd(PyObject* /*self*/, PyObject* args)
{
    PyObject* x = nullptr;
    PyObject* y = nullptr;
    if (PyArg_ParseTuple(args, "OO", &x, &y) == 0) {
        return nullptr;
    }
    const any_tensor* a = arithmetic_tensor(x);
    const any_tensor* b = a == nullptr ? nullptr : arithmetic_tensor(y);
    if (b == nullptr) {
        return nullptr;
    }
    try {
        if (a->index() != b->index()) {
            throw std::runtime_error("_matmul_nd: the operands share one dtype");
        }
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(count_of(*a) + count_of(*b))};
            result.emplace(visit_arithmetic([&](const auto& t) -> any_tensor {
                                                using tensor_type = std::decay_t<decltype(t)>;
                                                return numerical::matmul(t, std::get<tensor_type>(*b));
                                            }, *a));
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _take(t, starts, steps, counts, keep) -> Tensor or number: the indexing behind Tensor.__getitem__, whose
// Python side resolves every key to these per-axis ranges (the bounds are its job; the copy is this one's).
PyObject* module_take(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj    = nullptr;
    PyObject* starts = nullptr;
    PyObject* steps  = nullptr;
    PyObject* counts = nullptr;
    PyObject* keep   = nullptr;
    if (PyArg_ParseTuple(args, "OOOOO", &obj, &starts, &steps, &counts, &keep) == 0) {
        return nullptr;
    }
    const any_tensor* h = as_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    std::vector<Py_ssize_t> start_raw;
    std::vector<Py_ssize_t> step_raw;
    std::vector<Py_ssize_t> count_raw;
    std::vector<Py_ssize_t> keep_raw;
    if (!read_integers(starts, start_raw) || !read_integers(steps, step_raw) || !read_integers(counts, count_raw)
        || !read_integers(keep, keep_raw)) {
        return nullptr;
    }
    const std::size_t rank {shape_of(*h).size()};
    if (start_raw.size() != rank || step_raw.size() != rank || count_raw.size() != rank || keep_raw.size() != rank) {
        PyErr_SetString(sciforge_module_error(), "_take: one range per axis");
        return nullptr;
    }
    std::vector<std::size_t>    start_v(rank);
    std::vector<std::ptrdiff_t> step_v(rank);
    std::vector<std::size_t>    count_v(rank);
    std::vector<std::size_t>    keep_v(rank);
    for (std::size_t a = 0; a < rank; ++a) {
        // The Python side resolves every key in bounds; a direct call that did not is refused, not read (whatever its
        // step and count: numerical::detail::range_within forms no product that overflows).
        if (count_raw[a] < 0 || (count_raw[a] > 0 && start_raw[a] < 0)
            || !numerical::detail::range_within(static_cast<std::size_t>(start_raw[a]), static_cast<std::size_t>(count_raw[a]),
                                                static_cast<std::ptrdiff_t>(step_raw[a]), shape_of(*h)[a])) {
            PyErr_SetString(PyExc_IndexError, "_take: a range leaves its axis");
            return nullptr;
        }
        start_v[a] = static_cast<std::size_t>(start_raw[a]);
        step_v[a]  = static_cast<std::ptrdiff_t>(step_raw[a]);
        count_v[a] = static_cast<std::size_t>(count_raw[a]);
        keep_v[a]  = keep_raw[a] != 0 ? 1U : 0U;
    }
    try {
        return std::visit([&](const auto& t) { return take_from(t, start_v, step_v, count_v, keep_v); }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

namespace {
// A dtype compared with a string is a string's comparison; with a type, `_stands_for` of its class answers.
PyObject* dtype_compare(PyObject* self, PyObject* other, int operation)
{
    if (PyUnicode_Check(other) != 0 || (operation != Py_EQ && operation != Py_NE)) {
        return PyUnicode_RichCompare(self, other, operation);
    }
    PyObject* found {PyObject_CallMethod(self, "_stands_for", "O", other)};
    if (found == nullptr || found == Py_NotImplemented || operation == Py_EQ) {
        return found;
    }
    const int same {PyObject_IsTrue(found)};
    Py_DECREF(found);
    return same < 0 ? nullptr : PyBool_FromLong(same == 0 ? 1 : 0);
}

// The string's own: a class that defines its comparison inherits no hash.
Py_hash_t dtype_hash(PyObject* self)
{
    static const auto hash {reinterpret_cast<hashfunc>(PyType_GetSlot(&PyUnicode_Type, Py_tp_hash))};
    return hash(self);
}
}

PyObject* module_dtype_base(PyObject* /*self*/, PyObject* /*unused*/)
{
    static std::array<PyType_Slot, 3> slots {{
        {Py_tp_richcompare, reinterpret_cast<void*>(&dtype_compare)},
        {Py_tp_hash, reinterpret_cast<void*>(&dtype_hash)},
        {0, nullptr},
    }};
    static PyType_Spec spec {"numerical._numerical.dtype_base", 0, 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, slots.data()};
    return PyType_FromSpecWithBases(&spec, reinterpret_cast<PyObject*>(&PyUnicode_Type));
}

PyObject* module_set_dtype_objects(PyObject* /*self*/, PyObject* objects)
{
    if (PyTuple_Check(objects) == 0 || PyTuple_Size(objects) != static_cast<Py_ssize_t>(dtype_names.size())) {
        PyErr_SetString(PyExc_TypeError, "_set_dtype_objects takes a tuple of the dtypes");
        return nullptr;
    }
    PyObject* previous {dtype_objects};
    dtype_objects = Py_NewRef(objects);
    Py_XDECREF(previous);
    Py_RETURN_NONE;
}

PyObject* module_set_getitem_fallback(PyObject* /*self*/, PyObject* fallback)
{
    PyObject* previous {getitem_fallback};
    getitem_fallback = Py_NewRef(fallback);
    Py_XDECREF(previous);
    Py_RETURN_NONE;
}

namespace {

// The element of `t` at `key`, an integer for each axis (one alone for a vector), or nullptr without an error set for any
// other key or one out of its axis: tensor_getitem then reads it. Its four lists of ranges took half of `v[0]`'s 220 ns.
PyObject* element_at(const any_tensor& t, PyObject* key)
{
    const std::vector<std::size_t>& shape {shape_of(t)};
    const bool                      tuple {PyTuple_CheckExact(key) != 0};
    if (tuple ? PyTuple_Size(key) != static_cast<Py_ssize_t>(shape.size()) : shape.size() != 1 || PyLong_CheckExact(key) == 0) {
        return nullptr;
    }
    return std::visit([&](const auto& held) -> PyObject* {
        const auto* at {held.origin()};
        for (std::size_t axis {0}; axis < shape.size(); ++axis) {
            PyObject* const item {tuple ? PyTuple_GetItem(key, static_cast<Py_ssize_t>(axis)) : key}; // borrowed
            if (PyLong_CheckExact(item) == 0) {
                return nullptr;
            }
            const auto extent {static_cast<Py_ssize_t>(shape[axis])};
            Py_ssize_t index {PyLong_AsSsize_t(item)};
            if (index == -1 && PyErr_Occurred() != nullptr) {
                PyErr_Clear();
                return nullptr;
            }
            index += index < 0 ? extent : 0;
            if (index < 0 || index >= extent) {
                return nullptr;
            }
            at += index * held.strides()[axis];
        }
        return wrap_element(*at);
    }, t);
}

// A key's range along each axis, as tensor::sliced takes them.
struct axis_ranges
{
    std::vector<std::size_t>    starts;
    std::vector<std::ptrdiff_t> steps;
    std::vector<std::size_t>    counts;
    std::vector<std::size_t>    keep;
};

// The room of the thread's last ranges, taken for one key and given back: a slice's __index__ may read another key meanwhile,
// which then finds none and makes its own. The four allocations took a third of `v[:2]`.
class kept_ranges
{
  public:
    kept_ranges()
        : ranges_ {std::move(last())}
    {}

    kept_ranges(const kept_ranges&)            = delete;
    kept_ranges(kept_ranges&&)                 = delete;
    kept_ranges& operator=(const kept_ranges&) = delete;
    kept_ranges& operator=(kept_ranges&&)      = delete;

    ~kept_ranges()
    {
        last() = std::move(ranges_);
    }

    axis_ranges* operator->() const
    {
        return &ranges_;
    }

  private:
    static axis_ranges& last()
    {
        static thread_local axis_ranges ranges;
        return ranges;
    }

    mutable axis_ranges ranges_;
};
} // namespace

// `self[key]` for a key of integers (not bools), slices and one ellipsis, an entry per axis at most, as `_getitem`
// reads it (basic indexing: an integer drops its axis, a slice keeps one, the ellipsis and the axes past the key left
// whole), without its Python frame; any other key (None, an array, a bool, an integer out of its axis) goes to the
// fallback, which answers it or says what is wrong. t[1:] of four elements took 1.4 µs through the fallback.
PyObject* tensor_getitem(PyObject* self, PyObject* key)
{
    const any_tensor* h = as_tensor(self);
    if (h == nullptr) {
        return nullptr;
    }
    try {
        if (PyObject* const element {element_at(*h, key)}; element != nullptr || PyErr_Occurred() != nullptr) {
            return element;
        }
    }
    catch (...) {
        return set_cpp_error();
    }
    const std::vector<std::size_t>& shape {shape_of(*h)};
    const bool                      tuple {PyTuple_Check(key) != 0};
    const Py_ssize_t                given {tuple ? PyTuple_Size(key) : 1};
    const auto                      rank {static_cast<Py_ssize_t>(shape.size())};
    // One ellipsis at most stands for the axes the other entries leave; with it, the entries after it index the last
    // axes. More entries than axes, or a second ellipsis, go to the fallback, which says so.
    Py_ssize_t ellipsis {-1};
    for (Py_ssize_t a = 0; a < given; ++a) {
        if ((tuple ? PyTuple_GetItem(key, a) : key) == Py_Ellipsis) {
            ellipsis = ellipsis < 0 ? a : given + rank; // a second one: past any count, so the fallback answers
        }
    }
    const Py_ssize_t            named {given - (ellipsis >= 0 ? 1 : 0)};
    bool                        basic {named <= rank && ellipsis <= given};
    const kept_ranges            room;
    std::vector<std::size_t>&    start_v {room->starts};
    std::vector<std::ptrdiff_t>& step_v {room->steps};
    std::vector<std::size_t>&    count_v {room->counts};
    std::vector<std::size_t>&    keep_v {room->keep};
    start_v.assign(shape.size(), 0);
    step_v.assign(shape.size(), 1);
    count_v.assign(shape.begin(), shape.end());
    keep_v.assign(shape.size(), 1);
    for (Py_ssize_t a = 0; basic && a < given; ++a) {
        PyObject* const item {tuple ? PyTuple_GetItem(key, a) : key};
        if (a == ellipsis) {
            continue;
        }
        const auto       axis {static_cast<std::size_t>(ellipsis >= 0 && a > ellipsis ? a - given + rank : a)};
        const Py_ssize_t dim {static_cast<Py_ssize_t>(shape[axis])};
        if (PyLong_CheckExact(item) != 0) {
            Py_ssize_t index {PyLong_AsSsize_t(item)};
            if (index == -1 && PyErr_Occurred() != nullptr) {
                PyErr_Clear();
                basic = false;
                break;
            }
            index += index < 0 ? dim : 0;
            if (index < 0 || index >= dim) { // the fallback says so, in NumPy's words
                basic = false;
                break;
            }
            start_v[axis] = static_cast<std::size_t>(index);
            count_v[axis] = 1;
            keep_v[axis]  = 0;
        }
        else if (PySlice_Check(item) != 0) {
            Py_ssize_t first {0};
            Py_ssize_t stop {0};
            Py_ssize_t step {0};
            if (PySlice_Unpack(item, &first, &stop, &step) < 0) { // a zero step: the fallback raises as Python does
                PyErr_Clear();
                basic = false;
                break;
            }
            const Py_ssize_t length {PySlice_AdjustIndices(dim, &first, &stop, step)};
            start_v[axis] = length > 0 ? static_cast<std::size_t>(first) : 0;
            step_v[axis]  = static_cast<std::ptrdiff_t>(step);
            count_v[axis] = static_cast<std::size_t>(length);
        }
        else {
            basic = false;
        }
    }
    if (!basic) {
        if (getitem_fallback == nullptr) {
            PyErr_SetString(sciforge_module_error(), "Tensor.__getitem__: numerical/__init__.py set no fallback");
            return nullptr;
        }
        return PyObject_CallFunctionObjArgs(getitem_fallback, self, key, nullptr);
    }
    try {
        return std::visit([&](const auto& t) { return take_from(t, start_v, step_v, count_v, keep_v); }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// A group of _gather's offsets: a bytes object's int64 values (this machine's byte order), read where they lie, or a
// tuple (start, step, count)'s progression, held here.
struct offset_group
{
    std::vector<std::int64_t> held;
    const char*               bytes {nullptr};
    std::size_t               count {0};

    [[nodiscard]] std::int64_t operator[](std::size_t k) const
    {
        std::int64_t value {0};
        std::memcpy(&value, bytes + (k * sizeof(std::int64_t)), sizeof(std::int64_t)); // bytes need not be aligned
        return value;
    }
};

// `group` read from `obj`, or false with an error set.
bool read_offsets(PyObject* obj, offset_group& group)
{
    if (PyTuple_Check(obj) != 0) {
        std::vector<Py_ssize_t> progression;
        if (!read_integers(obj, progression)) {
            return false;
        }
        if (progression.size() != 3 || progression[2] < 0) {
            PyErr_SetString(sciforge_module_error(), "_gather: a progression is (start, step, count), count >= 0");
            return false;
        }
        group.held.resize(static_cast<std::size_t>(progression[2]));
        for (std::size_t k = 0; k < group.held.size(); ++k) {
            group.held[k] = static_cast<std::int64_t>(progression[0]) + (static_cast<std::int64_t>(k) * static_cast<std::int64_t>(progression[1]));
        }
        group.bytes = reinterpret_cast<const char*>(group.held.data());
        group.count = group.held.size();
        return true;
    }
    char*      data {nullptr};
    Py_ssize_t size {0};
    if (PyBytes_AsStringAndSize(obj, &data, &size) < 0) {
        return false;
    }
    if (size % static_cast<Py_ssize_t>(sizeof(std::int64_t)) != 0) {
        PyErr_SetString(sciforge_module_error(), "_gather: a group's bytes are not whole int64 values");
        return false;
    }
    group.bytes = data;
    group.count = static_cast<std::size_t>(size) / sizeof(std::int64_t);
    return true;
}

// _gather(t, groups, shape) -> Tensor.
PyObject* module_gather(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj       = nullptr;
    PyObject* groups    = nullptr;
    PyObject* shape_obj = nullptr;
    if (PyArg_ParseTuple(args, "OOO", &obj, &groups, &shape_obj) == 0) {
        return nullptr;
    }
    const any_tensor*        h = as_tensor(obj);
    std::vector<std::size_t> shape;
    if (h == nullptr || !read_shape(shape_obj, shape)) {
        return nullptr;
    }
    const Py_ssize_t group_count {PySequence_Size(groups)};
    if (group_count < 1) {
        if (group_count == 0) {
            PyErr_SetString(sciforge_module_error(), "_gather: at least one group");
        }
        return nullptr;
    }
    // The bytes groups point into their objects, which the list holds through the call (a tuple's items, a list's
    // until someone changes it: the Python side passes a list no one else sees).
    std::vector<offset_group> offsets(static_cast<std::size_t>(group_count));
    for (Py_ssize_t g = 0; g < group_count; ++g) {
        PyObject* const item {PySequence_GetItem(groups, g)}; // new ref
        if (item == nullptr) {
            return nullptr;
        }
        const bool read {read_offsets(item, offsets[static_cast<std::size_t>(g)])};
        Py_DECREF(item);
        if (!read) {
            return nullptr;
        }
    }
    try {
        std::size_t total {1};
        for (const offset_group& group : offsets) {
            total = numerical::detail::checked_mul(total, group.count);
        }
        if (total != numerical::detail::element_count(shape.begin(), shape.end())) {
            PyErr_SetString(sciforge_module_error(), "_gather: the groups' sizes do not make the shape's elements");
            return nullptr;
        }
        // Every element's offset is one value of each group summed, so the largest sum is the groups' largest values'.
        if (total != 0) {
            const auto   size {static_cast<std::int64_t>(count_of(*h))};
            std::int64_t most {0};
            for (const offset_group& group : offsets) {
                std::int64_t low {group[0]};
                std::int64_t high {low};
                for (std::size_t k = 1; k < group.count; ++k) {
                    low  = std::min(low, group[k]);
                    high = std::max(high, group[k]);
                }
                if (low < 0 || high >= size - most) {
                    PyErr_SetString(PyExc_IndexError, "_gather: an offset leaves the tensor");
                    return nullptr;
                }
                most += high;
            }
        }
        return std::visit([&](const auto& t) -> PyObject* {
            using T = element_of_t<std::decay_t<decltype(t)>>;
            numerical::buffer<T> out(total);
            if (total != 0) {
                // A row per value of every group but the last, its offset theirs summed, cut in pieces of the last
                // group's values; the pieces on the threads.
                const sb::scoped_gil_release unlocked {releases_gil(total)};
                constexpr std::size_t        piece {4096};
                const offset_group&          last   {offsets.back()};
                const std::size_t            width  {last.count};
                const std::size_t            pieces {(width + piece - 1) / piece};
                const std::size_t            outer  {offsets.size() - 1};
                numerical::detail::parallel_for(total / width * pieces, numerical::detail::memory_element_weight * std::min(width, piece), [&](std::size_t task) {
                    const std::size_t row   {task / pieces};
                    const std::size_t begin {(task % pieces) * piece};
                    const std::size_t end   {std::min(width, begin + piece)};
                    std::size_t       rest  {row};
                    std::int64_t      base  {0};
                    for (std::size_t g = outer; g-- > 0;) {
                        base += offsets[g][rest % offsets[g].count];
                        rest /= offsets[g].count;
                    }
                    const T* const from {t.data().data() + base};
                    T* const       to   {out.data() + (row * width)};
                    for (std::size_t j = begin; j < end; ++j) {
                        to[j] = from[last[j]];
                    }
                });
            }
            return wrap(any_tensor {numerical::tensor<T> {std::move(shape), std::move(out)}});
        }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _true_offsets(mask, strides) -> bytes.
PyObject* module_true_offsets(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj     = nullptr;
    PyObject* strides = nullptr;
    if (PyArg_ParseTuple(args, "OO", &obj, &strides) == 0) {
        return nullptr;
    }
    const any_tensor*       h = as_tensor(obj);
    std::vector<Py_ssize_t> stride_raw;
    if (h == nullptr || !read_integers(strides, stride_raw)) {
        return nullptr;
    }
    if (!is_bool(*h)) {
        PyErr_SetString(sciforge_module_error(), "_true_offsets: the mask is a bool tensor");
        return nullptr;
    }
    const bool_tensor&              mask {std::get<bool_tensor>(*h)};
    const std::vector<std::size_t>& shape {mask.shape()};
    if (stride_raw.size() != shape.size()) {
        PyErr_SetString(sciforge_module_error(), "_true_offsets: one stride per axis");
        return nullptr;
    }
    try {
        // The coordinates counted up in C order alongside the flat index, the offset kept as their strides' sum.
        std::vector<std::int64_t> out;
        out.reserve(static_cast<std::size_t>(std::count_if(mask.data().begin(), mask.data().end(), [](boolean b) { return b.value; })));
        std::vector<std::size_t> at(shape.size(), 0);
        std::int64_t              offset {0};
        for (const boolean element : mask.data()) {
            if (element.value) {
                out.push_back(offset);
            }
            for (std::size_t a = shape.size(); a-- > 0;) {
                offset += stride_raw[a];
                if (++at[a] < shape[a]) {
                    break;
                }
                offset -= static_cast<std::int64_t>(shape[a]) * stride_raw[a];
                at[a] = 0;
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()),
                                         static_cast<Py_ssize_t>(out.size() * sizeof(std::int64_t)));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _bandwidth(a) -> (lower, upper).
PyObject* module_bandwidth(PyObject* /*self*/, PyObject* obj)
{
    const any_tensor* h = as_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    if (shape_of(*h).size() != 2) {
        PyErr_SetString(PyExc_ValueError, "Input array must be a 2D array.");
        return nullptr;
    }
    const std::size_t rows {shape_of(*h)[0]};
    const std::size_t cols {shape_of(*h)[1]};
    std::vector<std::size_t> below(rows, 0);
    std::vector<std::size_t> above(rows, 0);
    try {
        const sb::scoped_gil_release unlocked {releases_gil(rows * cols)};
        std::visit([&](const auto& t) {
            using T = element_of_t<std::decay_t<decltype(t)>>;
            const T* const data {t.data().data()};
            // Each row from its edges inwards to its diagonal, stopping at its first nonzero entry from either side.
            numerical::detail::parallel_for(rows, cols, [&](std::size_t i) {
                const T* const row {data + (i * cols)};
                for (std::size_t j = 0; j < std::min(i, cols); ++j) {
                    if (truth(row[j])) {
                        below[i] = i - j;
                        break;
                    }
                }
                for (std::size_t j = cols; j-- > i + 1;) {
                    if (truth(row[j])) {
                        above[i] = j - i;
                        break;
                    }
                }
            });
        }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
    const std::size_t lower {rows == 0 ? 0 : *std::max_element(below.begin(), below.end())};
    const std::size_t upper {rows == 0 ? 0 : *std::max_element(above.begin(), above.end())};
    return Py_BuildValue("nn", static_cast<Py_ssize_t>(lower), static_cast<Py_ssize_t>(upper));
}

// _materialized(t) -> Tensor: t itself where its elements lie row-major in what it holds, else its row-major copy,
// the view's base no longer held (copy(), asarray(copy=True) and astype(copy=True) of a view).
PyObject* module_materialized(PyObject* /*self*/, PyObject* obj)
{
    const any_tensor* h = as_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    if (std::visit([](const auto& t) { return t.contiguous(); }, *h)) {
        return Py_NewRef(obj);
    }
    try {
        return std::visit([](const auto& t) { return wrap(any_tensor {t.materialized()}); }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _tobytes(t) -> bytes.
PyObject* module_tobytes(PyObject* /*self*/, PyObject* obj)
{
    const any_tensor* h = as_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    const std::size_t bytes {std::visit([](const auto& t) { return t.size() * sizeof(element_of_t<std::decay_t<decltype(t)>>); }, *h)};
    return PyBytes_FromStringAndSize(static_cast<const char*>(data_of(*h)), static_cast<Py_ssize_t>(bytes));
}

// _frombytes(data, shape, dtype, swapped) -> Tensor.
PyObject* module_frombytes(PyObject* /*self*/, PyObject* args)
{
    PyObject*   data      = nullptr;
    PyObject*   shape_obj = nullptr;
    const char* name      = nullptr;
    int         swapped   = 0;
    if (PyArg_ParseTuple(args, "SOsp", &data, &shape_obj, &name, &swapped) == 0) {
        return nullptr;
    }
    const std::optional<std::size_t> dtype {dtype_named(name)};
    std::vector<std::size_t>         shape;
    if (!dtype || !read_shape(shape_obj, shape)) {
        return nullptr;
    }
    try {
        const std::size_t count {numerical::detail::element_count(shape.begin(), shape.end())};
        const auto        rebuilt = [&]<typename T>(std::type_identity<T>) -> PyObject* {
            if (static_cast<std::size_t>(PyBytes_Size(data)) != numerical::detail::checked_mul(count, sizeof(T))) {
                PyErr_SetString(PyExc_ValueError, "_frombytes: the bytes are not the shape's elements");
                return nullptr;
            }
            numerical::buffer<T> values(count);
            const auto* const    source {reinterpret_cast<const unsigned char*>(PyBytes_AsString(data))};
            if constexpr (std::is_same_v<T, boolean>) { // any byte but 0 a true, as NumPy reads a bool
                for (std::size_t i = 0; i < count; ++i) {
                    values[i] = boolean {source[i] != 0};
                }
            }
            else if (count != 0) {
                std::memcpy(values.data(), source, count * sizeof(T));
                if (swapped != 0) {
                    constexpr std::size_t part {complex_scalar<T> ? sizeof(T) / 2 : sizeof(T)};
                    auto* const           bytes {reinterpret_cast<unsigned char*>(values.data())};
                    for (std::size_t at = 0; at < count * sizeof(T); at += part) {
                        std::reverse(bytes + at, bytes + at + part);
                    }
                }
            }
            return wrap(any_tensor {numerical::tensor<T> {std::move(shape), std::move(values)}});
        };
        switch (*dtype) {
            case 0: return rebuilt(std::type_identity<double> {});
            case 1: return rebuilt(std::type_identity<std::complex<double>> {});
            case 2: return rebuilt(std::type_identity<float> {});
            case 3: return rebuilt(std::type_identity<std::complex<float>> {});
            case 4: return rebuilt(std::type_identity<boolean> {});
            default: return rebuilt(std::type_identity<std::int64_t> {});
        }
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _permute(t, order) -> Tensor: a view of `t` (any dtype) with its axes in `order` (tensor::transposed).
PyObject* module_permute(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj   = nullptr;
    PyObject* order = nullptr;
    if (PyArg_ParseTuple(args, "OO", &obj, &order) == 0) {
        return nullptr;
    }
    const any_tensor*       h = as_tensor(obj);
    std::vector<Py_ssize_t> axes;
    if (h == nullptr || !read_integers(order, axes)) {
        return nullptr;
    }
    const std::vector<std::size_t>& shape {shape_of(*h)};
    const std::size_t               rank {shape.size()};
    std::vector<bool>               seen(rank, false);
    const auto                      permutes {[&] {
        for (const Py_ssize_t axis : axes) {
            if (axis < 0 || static_cast<std::size_t>(axis) >= rank || seen[static_cast<std::size_t>(axis)]) {
                return false;
            }
            seen[static_cast<std::size_t>(axis)] = true;
        }
        return axes.size() == rank;
    }};
    if (!permutes()) {
        PyErr_SetString(sciforge_module_error(), "_permute: the order is a permutation of the tensor's axes");
        return nullptr;
    }
    const std::vector<std::size_t> permutation(axes.begin(), axes.end());
    try {
        return std::visit([&](const auto& t) { return wrap(any_tensor {t.transposed(permutation)}); }, *h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _stack_last(parts) -> Tensor: the tensors of `parts` (a sequence of one shape and one dtype) side by side along a
// new last axis, as numpy.stack(parts, axis=-1): a copy, element by element, where assembling them by products with
// unit vectors multiplied each by zeros (an infinite part made the others NaN).
PyObject* module_stack_last(PyObject* /*self*/, PyObject* args)
{
    PyObject* seq = nullptr;
    if (PyArg_ParseTuple(args, "O", &seq) == 0) {
        return nullptr;
    }
    const Py_ssize_t count = PySequence_Size(seq);
    if (count <= 0) {
        if (count == 0) {
            PyErr_SetString(PyExc_ValueError, "_stack_last: at least one tensor");
        }
        return nullptr;
    }
    std::vector<const any_tensor*> parts;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* item = PySequence_GetItem(seq, i); // new ref; the sequence keeps the tensor alive
        if (item == nullptr) {
            return nullptr;
        }
        const any_tensor* part = as_tensor(item);
        Py_DECREF(item);
        if (part == nullptr) {
            return nullptr;
        }
        if (!parts.empty() && (part->index() != parts.front()->index() || shape_of(*part) != shape_of(*parts.front()))) {
            PyErr_SetString(sciforge_module_error(), "_stack_last: the tensors differ in shape or dtype");
            return nullptr;
        }
        parts.push_back(part);
    }
    try {
        return std::visit([&](const auto& first) {
            using T = std::remove_cvref_t<decltype(first.data()[0])>;
            const std::size_t        k {parts.size()};
            const std::size_t        n {first.data().size()};
            std::vector<std::size_t> shape {first.shape()};
            shape.push_back(k);
            numerical::buffer<T> out(numerical::detail::checked_mul(n, k));
            for (std::size_t j = 0; j < k; ++j) {
                const auto& values {std::get<std::decay_t<decltype(first)>>(*parts[j]).data()};
                for (std::size_t i = 0; i < n; ++i) {
                    out[(i * k) + j] = values[i];
                }
            }
            return wrap(any_tensor {numerical::tensor<T> {std::move(shape), std::move(out)}});
        }, *parts.front());
    }
    catch (...) {
        return set_cpp_error();
    }
}

namespace {

// The longest run of a row (a part's elements in one row of a join) copied part by part: when every part's is shorter,
// joined_rows copies each part in turn through a block of joined_block_rows rows (at most 8 x 1024 elements a part,
// 64 KiB of doubles: in the cache while the other parts write the block's rows).
constexpr std::size_t joined_short_run {8};
constexpr std::size_t joined_block_rows {1024};

// One part of a join: its elements in C order, and its extent along the axis.
template <typename T>
struct join_part
{
    const T*    data;
    std::size_t extent;
};

// The parts one after the other along the axis `along` of `shape` (the first part's), `outer` blocks before it and
// `inner` elements after it, `total` its joined extent: each row of the output written in turn, every part's run of it
// one after the other, so that the writes go forward through the output (part by part, a join along the last axis
// hopped between its rows).
template <typename T>
numerical::tensor<T> joined_rows(const std::vector<join_part<T>>& parts, std::vector<std::size_t> shape, std::size_t along,
                                 std::size_t outer, std::size_t inner, std::size_t total)
{
    shape[along] = total;
    numerical::buffer<T> out(numerical::detail::checked_mul(numerical::detail::checked_mul(outer, total), inner));
    const std::size_t    row {total * inner};
    // Every part's run of a row shorter than joined_short_run (a join along the last axis of narrow parts): the rows
    // taken by blocks of joined_block_rows, and in each block each part copied in turn, its runs `row` apart, where the
    // rows' loop paid its turn through the parts for a few elements (859 x 1 twice along the last axis: 5.0 us, NumPy
    // 1.3); a block's rows stay in the cache while the parts write them.
    if (std::ranges::all_of(parts, [&](const join_part<T>& part) { return part.extent * inner < joined_short_run; })) {
        for (std::size_t first = 0; first < outer; first += joined_block_rows) {
            const std::size_t rows {std::min(joined_block_rows, outer - first)};
            std::size_t       offset {first * row};
            for (const join_part<T>& part : parts) {
                const std::size_t run {part.extent * inner};
                T* const          to {out.data() + offset};
                const T* const    from {part.data + (first * run)};
                if (run == 1) {
                    for (std::size_t o = 0; o < rows; ++o) {
                        to[o * row] = from[o];
                    }
                }
                else {
                    for (std::size_t o = 0; o < rows; ++o) {
                        for (std::size_t k = 0; k < run; ++k) {
                            to[(o * row) + k] = from[(o * run) + k];
                        }
                    }
                }
                offset += run;
            }
        }
        return numerical::tensor<T> {std::move(shape), std::move(out)};
    }
    T* at {out.data()};
    for (std::size_t o = 0; o < outer; ++o) {
        for (const join_part<T>& part : parts) {
            const std::size_t run {part.extent * inner};
            const T*          from {part.data + (o * run)};
            if (run < 8) { // a few elements: copied one by one, where a call to copy them cost more than they do
                for (std::size_t k = 0; k < run; ++k) {
                    at[k] = from[k];
                }
                at += run;
            }
            else {
                at = std::copy_n(from, run, at);
            }
        }
    }
    return numerical::tensor<T> {std::move(shape), std::move(out)};
}

// A join's parts read where they lie: each one's elements, shape and dtype (the any_tensor index), the borrowed arrays
// held while they are read (`held`, one allocation for all of them: a few small allocations a part were most of a
// join of two small arrays).
struct join_operands
{
    std::vector<const void*>              data;
    std::vector<const std::vector<std::size_t>*> shapes; // the Tensors' own, or `held`'s
    std::vector<std::size_t>                     dtypes;
    std::unique_ptr<borrowed_operand[]>          held; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays): borrowed_operand neither copies nor moves

    explicit join_operands(std::size_t count)
    {
        data.reserve(count);
        shapes.reserve(count);
        dtypes.reserve(count);
    }
};

// The parts `along` an axis of `shapes[0]`'s rank joined, in the dtype of every part (the caller checked it); the
// shapes checked by the caller to differ along it alone. With `transpose`, the answer is the joined tensor's transpose
// (tensor::transposed, a view).
PyObject* join(const join_operands& operands, std::size_t along, bool transpose = false)
{
    const std::vector<std::size_t>& first {*operands.shapes.front()};
    std::size_t                     total {0};
    for (const std::vector<std::size_t>* shape : operands.shapes) {
        total = numerical::detail::checked_add(total, (*shape)[along]);
    }
    const std::size_t outer {numerical::detail::element_count(first.begin(), first.begin() + static_cast<std::ptrdiff_t>(along))};
    const std::size_t inner {numerical::detail::element_count(first.begin() + static_cast<std::ptrdiff_t>(along) + 1, first.end())};
    const auto        joined = [&]<typename T>(std::type_identity<T>) {
        std::vector<join_part<T>> parts;
        parts.reserve(operands.data.size());
        for (std::size_t i = 0; i < operands.data.size(); ++i) {
            parts.push_back({static_cast<const T*>(operands.data[i]), (*operands.shapes[i])[along]});
        }
        numerical::tensor<T> answer {joined_rows(parts, first, along, outer, inner, total)};
        return wrap(any_tensor {transpose ? answer.transposed() : std::move(answer)});
    };
    switch (operands.dtypes.front()) {
    case 0: return joined(std::type_identity<double> {});
    case 1: return joined(std::type_identity<std::complex<double>> {});
    case 2: return joined(std::type_identity<float> {});
    case 3: return joined(std::type_identity<std::complex<float>> {});
    case bool_index: return joined(std::type_identity<boolean> {});
    default: return joined(std::type_identity<std::int64_t> {});
    }
}

// Whether every shape is of `first`'s rank and extents but along `along`.
bool joinable(const std::vector<const std::vector<std::size_t>*>& shapes, std::size_t along)
{
    const std::vector<std::size_t>& first {*shapes.front()};
    return std::ranges::all_of(shapes, [&](const std::vector<std::size_t>* each) {
        const std::vector<std::size_t>& shape {*each};
        if (shape.size() != first.size()) {
            return false;
        }
        for (std::size_t d = 0; d < shape.size(); ++d) {
            if (d != along && shape[d] != first[d]) {
                return false;
            }
        }
        return true;
    });
}

// Whether `t` is a matrix's transpose lying where it lies: two axes longer than 1, its columns one after the other
// (borrow_operand's columns).
bool lies_in_columns(const any_tensor& t)
{
    return std::visit([](const auto& each) {
        return each.rank() == 2 && each.shape()[0] >= 2 && each.shape()[1] >= 2 && !each.contiguous() && each.strides()[0] == 1
            && each.strides()[1] == static_cast<std::ptrdiff_t>(each.shape()[0]);
    }, t);
}

// A matrix `borrowed` in its columns (borrow_operand's columns: column-major, its columns `ld` apart) copied in C order
// into `gathered`, `data` pointing there.
void gather_rows(borrowed_operand& borrowed)
{
    const auto rows_of = [&]<typename T>(std::type_identity<T>) {
        const auto                    size {static_cast<Py_ssize_t>(sizeof(T))};
        const std::vector<Py_ssize_t> strides {size, static_cast<Py_ssize_t>(borrowed.ld) * size};
        std::vector<std::byte>        rows(borrowed.shape[0] * borrowed.shape[1] * sizeof(T));
        gather_typed<T>(static_cast<const unsigned char*>(borrowed.data), borrowed.shape, strides, reinterpret_cast<T*>(rows.data())); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): bytes from the allocator, aligned for any scalar
        borrowed.gathered = std::move(rows);
    };
    switch (borrowed.dtype) {
    case 0: rows_of(std::type_identity<double> {}); break;
    case 1: rows_of(std::type_identity<std::complex<double>> {}); break;
    case 2: rows_of(std::type_identity<float> {}); break;
    default: rows_of(std::type_identity<std::complex<float>> {}); break;
    }
    borrowed.data       = borrowed.gathered.data();
    borrowed.transposed = false;
    borrowed.ld         = borrowed.shape[1];
}

} // namespace

// _concatenate(parts, axis) -> Tensor: tensors of one dtype and rank, of one shape but along `axis`, one after the
// other along it (a copy), as numpy.concatenate once the caller has promoted them to one dtype.
PyObject* module_concatenate(PyObject* /*self*/, PyObject* args)
{
    PyObject*  seq  = nullptr;
    Py_ssize_t axis = 0;
    if (PyArg_ParseTuple(args, "On", &seq, &axis) == 0) {
        return nullptr;
    }
    const Py_ssize_t count = PySequence_Size(seq);
    if (count <= 0) {
        if (count == 0) {
            PyErr_SetString(PyExc_ValueError, "need at least one array to concatenate");
        }
        return nullptr;
    }
    join_operands operands {static_cast<std::size_t>(count)};
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* item = PySequence_GetItem(seq, i); // new ref; the sequence keeps the tensor alive
        if (item == nullptr) {
            return nullptr;
        }
        const any_tensor* part = as_tensor(item);
        Py_DECREF(item);
        if (part == nullptr) {
            return nullptr;
        }
        operands.data.push_back(data_of(*part));
        operands.shapes.push_back(&shape_of(*part));
        operands.dtypes.push_back(part->index());
    }
    const auto rank {static_cast<Py_ssize_t>(operands.shapes.front()->size())};
    if (axis < 0 || axis >= rank) {
        PyErr_SetString(PyExc_ValueError, "_concatenate: the axis is out of the tensors' rank");
        return nullptr;
    }
    const auto along {static_cast<std::size_t>(axis)};
    if (!joinable(operands.shapes, along)
        || !std::ranges::all_of(operands.dtypes, [&](std::size_t dtype) { return dtype == operands.dtypes.front(); })) {
        PyErr_SetString(PyExc_ValueError, "all the input array dimensions except for the concatenation axis must match exactly");
        return nullptr;
    }
    try {
        return join(operands, along);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _concatenate_fast(parts, axis) -> Tensor or NotImplemented: numpy.concatenate of a list or tuple of Tensors and NumPy
// arrays read where they lie (borrow_operand: float or complex, contiguous or small), all of one dtype and rank (1 or
// more), of one shape but along `axis` (negative counted from the end); NotImplemented for anything else (two dtypes,
// an array not so read, a bad axis or shape), which concatenate then promotes, converts or refuses as before. A NumPy
// array was copied into a Tensor first, and Python checked the parts: 2.5 µs for two 3 × 4 arrays, NumPy 0.5.
// Matrices that all lie in their columns (Fortran order, a transpose: borrow_operand's columns, a Tensor's .T) are
// their transposes joined along the other axis, the answer that join's transpose, a view (NumPy's answer is in
// Fortran order too): their copy in C order was most of the join (two 38 × 68 transposed float32 matrices: 3.4 µs,
// NumPy 1.4). Among parts in C order, those in columns are copied in C order.
PyObject* module_concatenate_fast(PyObject* /*self*/, PyObject* args)
{
    PyObject*  seq  = nullptr;
    Py_ssize_t axis = 0;
    if (PyArg_ParseTuple(args, "On", &seq, &axis) == 0) {
        return nullptr;
    }
    if ((PyList_Check(seq) == 0 && PyTuple_Check(seq) == 0) || PySequence_Size(seq) <= 0) {
        return Py_NewRef(Py_NotImplemented);
    }
    const Py_ssize_t count {PySequence_Size(seq)};
    auto* const      type {reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())};
    join_operands                  operands {static_cast<std::size_t>(count)};
    std::vector<const any_tensor*> tensors(static_cast<std::size_t>(count)); // a Tensor part, or null for an array
    std::size_t                    in_columns {0};
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* item {PyList_Check(seq) != 0 ? PyList_GetItem(seq, i) : PyTuple_GetItem(seq, i)}; // borrowed
        if (PyObject_TypeCheck(item, type) != 0) {
            const any_tensor* part {reinterpret_cast<sb::wrapper<any_tensor>*>(item)->held};
            if (part == nullptr) {
                return Py_NewRef(Py_NotImplemented);
            }
            const bool columns {lies_in_columns(*part)};
            in_columns += columns ? 1 : 0;
            tensors[static_cast<std::size_t>(i)] = part;
            operands.data.push_back(columns ? std::visit([](const auto& t) { return static_cast<const void*>(t.origin()); }, *part) : data_of(*part));
            operands.shapes.push_back(&shape_of(*part));
            operands.dtypes.push_back(part->index());
            continue;
        }
        if (operands.held == nullptr) { // the first array: a borrowed operand for it and every part after it
            operands.held = std::make_unique<borrowed_operand[]>(static_cast<std::size_t>(count)); // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays): as join_operands::held
        }
        borrowed_operand& borrowed {operands.held[static_cast<std::size_t>(i)]};
        if (!borrow_operand(item, borrowed, true)) {
            return Py_NewRef(Py_NotImplemented);
        }
        in_columns += borrowed.transposed ? 1 : 0;
        operands.data.push_back(borrowed.data);
        operands.shapes.push_back(&borrowed.shape);
        operands.dtypes.push_back(borrowed.dtype);
    }
    const auto rank {static_cast<Py_ssize_t>(operands.shapes.front()->size())};
    if (rank == 0 || axis < -rank || axis >= rank) {
        return Py_NewRef(Py_NotImplemented);
    }
    const auto along {static_cast<std::size_t>(axis < 0 ? axis + rank : axis)};
    if (!joinable(operands.shapes, along)
        || !std::ranges::all_of(operands.dtypes, [&](std::size_t dtype) { return dtype == operands.dtypes.front(); })) {
        return Py_NewRef(Py_NotImplemented);
    }
    try {
        if (in_columns == operands.data.size()) { // every part a matrix in its columns: their transposes in C order
            std::vector<std::vector<std::size_t>> transposed_shapes;
            transposed_shapes.reserve(operands.shapes.size());
            for (std::size_t i = 0; i < operands.shapes.size(); ++i) {
                const std::vector<std::size_t>& shape {*operands.shapes[i]};
                operands.shapes[i] = &transposed_shapes.emplace_back(std::vector<std::size_t> {shape[1], shape[0]});
            }
            return join(operands, 1 - along, true);
        }
        for (std::size_t i = 0; in_columns != 0 && i < operands.data.size(); ++i) { // those in columns in C order
            if (tensors[i] != nullptr && lies_in_columns(*tensors[i])) {
                operands.data[i] = data_of(*tensors[i]);
            }
            else if (tensors[i] == nullptr && operands.held[i].transposed) {
                gather_rows(operands.held[i]);
                operands.data[i] = operands.held[i].data;
            }
        }
        return join(operands, along);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _reshape(a, shape) -> Tensor.
// _broadcast_to(a, shape) -> Tensor: numerical::broadcast_to, a's elements repeated to the shape (the caller checks it).
PyObject* module_broadcast_to(PyObject* /*self*/, PyObject* args)
{
    PyObject* x   = nullptr;
    PyObject* seq = nullptr;
    if (PyArg_ParseTuple(args, "OO", &x, &seq) == 0) {
        return nullptr;
    }
    const any_tensor*        a = as_tensor(x);
    std::vector<std::size_t> shape;
    if (a == nullptr || !read_shape(seq, shape)) {
        return nullptr;
    }
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(count_of(*a))};
            std::visit([&](const auto& t) { result.emplace(numerical::broadcast_to(t, std::move(shape))); }, *a);
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

PyObject* module_reshape(PyObject* /*self*/, PyObject* args)
{
    PyObject* x   = nullptr;
    PyObject* seq = nullptr;
    if (PyArg_ParseTuple(args, "OO", &x, &seq) == 0) {
        return nullptr;
    }
    const any_tensor*        a = as_tensor(x);
    std::vector<std::size_t> shape;
    if (a == nullptr || !read_shape(seq, shape)) {
        return nullptr;
    }
    try {
        return std::visit([&](const auto& t) { return wrap(any_tensor {numerical::reshape(t, std::move(shape))}); }, *a);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _diagonal(a, offset) -> the offset diagonal of each matrix of a, read where it lies.
PyObject* module_diagonal(PyObject* /*self*/, PyObject* args)
{
    PyObject*  x      = nullptr;
    Py_ssize_t offset = 0;
    if (PyArg_ParseTuple(args, "On", &x, &offset) == 0) {
        return nullptr;
    }
    const any_tensor* a = as_tensor(x);
    if (a == nullptr) {
        return nullptr;
    }
    try {
        return std::visit([&](const auto& t) { return wrap(any_tensor {numerical::diagonal(t, offset)}); }, *a);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _triangle(a, k, lower) -> the matrices of a zero above their k diagonal (lower) or below it.
PyObject* module_triangle(PyObject* /*self*/, PyObject* args)
{
    PyObject*  x     = nullptr;
    Py_ssize_t k     = 0;
    int        lower = 0;
    if (PyArg_ParseTuple(args, "Onp", &x, &k, &lower) == 0) {
        return nullptr;
    }
    const any_tensor* a = as_tensor(x);
    if (a == nullptr) {
        return nullptr;
    }
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(count_of(*a))};
            std::visit([&](const auto& t) { result.emplace(numerical::triangle(t, k, lower != 0)); }, *a);
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _diag(v, k) -> the square matrix with the vector v on its k diagonal.
PyObject* module_diag(PyObject* /*self*/, PyObject* args)
{
    PyObject*  x = nullptr;
    Py_ssize_t k = 0;
    if (PyArg_ParseTuple(args, "On", &x, &k) == 0) {
        return nullptr;
    }
    const any_tensor* a = as_tensor(x);
    if (a == nullptr) {
        return nullptr;
    }
    try {
        return std::visit([&](const auto& t) { return wrap(any_tensor {numerical::diag(t, k)}); }, *a);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _triangle_indices(rows, cols, k, lower) -> (rows, cols) int64 tensors of the part to and below the k diagonal (lower)
// or to and above it.
PyObject* module_triangle_indices(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t rows  = 0;
    Py_ssize_t cols  = 0;
    Py_ssize_t k     = 0;
    int        lower = 0;
    if (PyArg_ParseTuple(args, "nnnp", &rows, &cols, &k, &lower) == 0) {
        return nullptr;
    }
    if (rows < 0 || cols < 0) {
        PyErr_SetString(PyExc_ValueError, "_triangle_indices: non-negative extents");
        return nullptr;
    }
    try {
        std::optional<std::array<int_tensor, 2>> found;
        {
            const sb::scoped_gil_release unlocked {releases_gil(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols))};
            found.emplace(numerical::triangle_indices(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), k, lower != 0));
        }
        PyObject* first = wrap(any_tensor {std::move((*found)[0])});
        if (first == nullptr) {
            return nullptr;
        }
        PyObject* second = wrap(any_tensor {std::move((*found)[1])});
        if (second == nullptr) {
            Py_DECREF(first);
            return nullptr;
        }
        return Py_BuildValue("(NN)", first, second);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _full(shape, value, dtype) -> Tensor of that dtype.
PyObject* module_full(PyObject* /*self*/, PyObject* args)
{
    PyObject*   seq   = nullptr;
    PyObject*   value = nullptr;
    const char* name  = nullptr;
    if (PyArg_ParseTuple(args, "OOs", &seq, &value, &name) == 0) {
        return nullptr;
    }
    std::vector<std::size_t>         shape;
    const std::optional<std::size_t> dtype {dtype_named(name)};
    if (!dtype || !read_shape(seq, shape)) {
        return nullptr;
    }
    if (*dtype == int_index) { // an int as itself, exactly; a real truncated toward zero, as NumPy's
        std::int64_t element {0};
        if (PyLong_Check(value) != 0) {
            element = PyLong_AsLongLong(value);
            if (PyErr_Occurred() != nullptr) {
                return nullptr;
            }
        }
        else {
            const double real {PyFloat_AsDouble(value)};
            if (PyErr_Occurred() != nullptr) {
                return nullptr;
            }
            try {
                element = converted<std::int64_t>(real);
            }
            catch (...) {
                return set_conversion_error();
            }
        }
        try {
            return wrap(any_tensor {numerical::full(std::move(shape), element)});
        }
        catch (...) {
            return set_cpp_error();
        }
    }
    const double re = PyComplex_RealAsDouble(value); // the Limited API has no Py_complex accessor
    if (PyErr_Occurred() != nullptr) { // before another call: one made with an exception set raises SystemError
        return nullptr;
    }
    const double im = PyComplex_ImagAsDouble(value);
    if (PyErr_Occurred() != nullptr) {
        return nullptr;
    }
    try {
        switch (*dtype) {
            case 0: return wrap(any_tensor {numerical::full(std::move(shape), re)});
            case 1: return wrap(any_tensor {numerical::full(std::move(shape), std::complex<double> {re, im})});
            case 2: return wrap(any_tensor {numerical::full(std::move(shape), static_cast<float>(re))});
            case 3: return wrap(any_tensor {numerical::full(std::move(shape), std::complex<float> {static_cast<float>(re), static_cast<float>(im)})});
            default: return wrap(any_tensor {numerical::full(std::move(shape), converted<boolean>(std::complex<double> {re, im}))}); // bool: int64 above
        }
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _eye(n, dtype) -> Tensor of that dtype.
PyObject* module_eye(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t  n    = 0;
    const char* name = nullptr;
    if (PyArg_ParseTuple(args, "ns", &n, &name) == 0) {
        return nullptr;
    }
    const std::optional<std::size_t> dtype {dtype_named(name)};
    if (!dtype) {
        return nullptr;
    }
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "negative dimensions are not allowed");
        return nullptr;
    }
    const auto order {static_cast<std::size_t>(n)};
    try {
        switch (*dtype) {
            case 0: return wrap(any_tensor {numerical::eye<double>(order)});
            case 1: return wrap(any_tensor {numerical::eye<std::complex<double>>(order)});
            case 2: return wrap(any_tensor {numerical::eye<float>(order)});
            case 3: return wrap(any_tensor {numerical::eye<std::complex<float>>(order)});
            case 5: return wrap(any_tensor {numerical::eye<std::int64_t>(order)});
            default: {
                numerical::buffer<boolean> diagonal(numerical::detail::checked_mul(order, order), boolean {false});
                for (std::size_t i = 0; i < order; ++i) {
                    diagonal[(i * order) + i] = boolean {true};
                }
                return wrap(any_tensor {bool_tensor {{order, order}, std::move(diagonal)}});
            }
        }
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _arange(start, stop, step, fused) -> Tensor (float64).
PyObject* module_arange(PyObject* /*self*/, PyObject* args)
{
    double start = 0.0;
    double stop  = 0.0;
    double step  = 1.0;
    int    fused = 1;
    if (PyArg_ParseTuple(args, "ddd|p", &start, &stop, &step, &fused) == 0) {
        return nullptr;
    }
    try {
        return wrap(any_tensor {numerical::arange(start, stop, step, fused != 0)});
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _linspace(start, stop, num) -> Tensor (float64).
PyObject* module_linspace(PyObject* /*self*/, PyObject* args)
{
    double     start = 0.0;
    double     stop  = 0.0;
    Py_ssize_t num   = 0;
    if (PyArg_ParseTuple(args, "ddn", &start, &stop, &num) == 0) {
        return nullptr;
    }
    if (num < 0) {
        PyErr_SetString(PyExc_ValueError, "linspace: the number of samples must be non-negative");
        return nullptr;
    }
    try { // a count past what memory holds is a Python exception, not an abort
        return wrap(any_tensor {numerical::linspace(start, stop, static_cast<std::size_t>(num))});
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _geomspace_exponents(num, endpoint) -> (s, t, es, et), four float64 Tensors of `num` elements: element k's two
// exponents s = (d − k)/d and t = k/d, d = num − 1 with the end point (num alone without it, or for one sample), and
// what each rounding left out of it, (d − k − s·d)/d and (k − t·d)/d. `start^s · stop^t` loses those roundings times
// log(start) and log(stop), 700 ulps over 10^±300; `1 + es·log(start) + et·log(stop)` gives them back. A correctly
// rounded quotient leaves a representable remainder, which fma gives exactly.
PyObject* module_geomspace_exponents(PyObject* /*self*/, PyObject* args)
{
    Py_ssize_t num      = 0;
    int        endpoint = 1;
    if (PyArg_ParseTuple(args, "np", &num, &endpoint) == 0) {
        return nullptr;
    }
    if (num < 0) {
        PyErr_SetString(PyExc_ValueError, "geomspace: the number of samples must be non-negative");
        return nullptr;
    }
    try {
        const auto                count {static_cast<std::size_t>(num)};
        const double              d {static_cast<double>(endpoint != 0 && count > 1 ? count - 1 : count)};
        numerical::buffer<double> s(count);
        numerical::buffer<double> t(count);
        numerical::buffer<double> es(count);
        numerical::buffer<double> et(count);
        for (std::size_t k {0}; k < count; ++k) {
            const double up {static_cast<double>(k)};
            const double down {d - up};
            s[k]  = down / d;
            t[k]  = up / d;
            es[k] = std::fma(-s[k], d, down) / d;
            et[k] = std::fma(-t[k], d, up) / d;
        }
        const auto wrapped = [count](numerical::buffer<double>&& b) {
            return wrap(any_tensor {real_tensor {{count}, std::move(b)}});
        };
        return Py_BuildValue("(NNNN)", wrapped(std::move(s)), wrapped(std::move(t)), wrapped(std::move(es)),
                             wrapped(std::move(et)));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_einsum(spec, x) -> Tensor or NotImplemented: einsum of one Tensor or contiguous NumPy array read where it
// lies, for a spec that sums a run of its axes into the others in order ("ij->i", "ij->", "ij->j", "ijk->ik":
// numerical::detail::sum_over_run, the bits of einsum's own path), or permutes them ("ij->ji": a view of a copy as
// they lie, as a Tensor's permutation); NotImplemented for any other spec or operand, which
// einsum then reads from a copy as before. A NumPy array was copied into a Tensor first: 344 × 961 doubles summed by
// rows, 16 µs of the 217. A matrix of rows apart (every other row) summed over one axis is read in place too, its
// rows' distance to sum_over_run: gathered first, 409 × 142 doubles summed down the columns took 42 µs, 11 contiguous.
PyObject* module_borrowed_einsum(PyObject* /*self*/, PyObject* args)
{
    const char* spec_text = nullptr;
    PyObject*   obj       = nullptr;
    if (PyArg_ParseTuple(args, "sO", &spec_text, &obj) == 0) {
        return nullptr;
    }
    std::string spec;
    for (const char* c = spec_text; *c != '\0'; ++c) {
        if (*c != ' ') {
            spec.push_back(*c);
        }
    }
    const std::size_t arrow {spec.find("->")};
    if (arrow == std::string::npos) {
        return Py_NewRef(Py_NotImplemented);
    }
    const std::string in {spec.substr(0, arrow)};
    const std::string out {spec.substr(arrow + 2)};
    const auto letters_once = [](const std::string& labels) {
        for (std::size_t k = 0; k < labels.size(); ++k) {
            if (std::isalpha(static_cast<unsigned char>(labels[k])) == 0 || labels.find(labels[k], k + 1) != std::string::npos) {
                return false;
            }
        }
        return true;
    };
    // A matrix summed over one of its axes may lie column-major: it is then its transpose row-major, read with its
    // labels and extents reversed, each output element the same pairwise sum of the same elements (a column summed
    // down a block by rows is the pairwise sum of that column alone). A whole sum would take them in another order;
    // its rows may lie apart (every other row), taken in turn in the order of the rows together.
    // A permutation of an array's axes (each label kept) likewise: a copy as the elements lie, a column-major one's
    // labels reversed first, and a view of it in the output's order, as a Tensor's, whose elements are copied in that
    // order only when an operation needs them so (310 × 260 doubles, every other row, ij->ji: 33 µs in the output's
    // order).
    const bool one_axis {in.size() == 2 && out.size() == 1};
    const bool permutes {out.size() == in.size()};
    const bool labelled {letters_once(in) && letters_once(out) && out.find_first_not_of(in) == std::string::npos};
    // A Tensor's permutation: a view of it (tensor::transposed), whose elements are copied in the output's order only
    // when an operation needs them so.
    if (labelled && permutes && PyObject_TypeCheck(obj, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0) {
        const any_tensor* v {reinterpret_cast<sb::wrapper<any_tensor>*>(obj)->held};
        if (v != nullptr && !is_bool(*v) && !is_int(*v) && shape_of(*v).size() == in.size()) {
            std::vector<std::size_t> axes;
            for (const char label : out) {
                axes.push_back(in.find(label));
            }
            try {
                return std::visit([&](const auto& t) { return wrap(any_tensor {t.transposed(axes)}); }, *v);
            }
            catch (...) {
                return set_cpp_error();
            }
        }
    }
    borrowed_operand x;
    if (!labelled || !borrow_operand(obj, x, one_axis || permutes, in.size() == 2)
        || x.shape.size() != in.size()) {
        return Py_NewRef(Py_NotImplemented);
    }
    std::string labels {in};
    if (x.transposed) {
        std::reverse(labels.begin(), labels.end());
        std::reverse(x.shape.begin(), x.shape.end());
    }
    try {
        std::optional<any_tensor> result;
        {
            std::size_t count {1};
            for (const std::size_t extent : x.shape) {
                count *= extent;
            }
            const sb::scoped_gil_release unlocked {releases_gil(count)};
            const auto sum = [&]<typename T>(std::type_identity<T>) {
                const auto* const data {static_cast<const T*>(x.data)};
                if (permutes) { // the elements copied as they lie, then a view in the output's order, as a Tensor's
                    const bool           apart {x.shape.size() == 2 && x.ld != x.shape[1]}; // a matrix of rows ld apart
                    numerical::buffer<T> elements;
                    if (apart) { // its rows gathered
                        elements.reserve(count);
                        for (std::size_t r {0}; r < x.shape[0]; ++r) {
                            elements.insert(elements.end(), data + (r * x.ld), data + (r * x.ld) + x.shape[1]);
                        }
                    }
                    else {
                        elements.assign(data, data + count);
                    }
                    std::vector<std::size_t> axes;
                    for (const char label : out) {
                        axes.push_back(labels.find(label));
                    }
                    result.emplace(numerical::tensor<T> {x.shape, std::move(elements)}.transposed(axes));
                }
                else if (std::optional<numerical::tensor<T>> sums {numerical::detail::sum_over_run(labels, out, x.shape, data, x.shape.size() == 2 && x.ld != x.shape[1] ? x.ld : 0)}) {
                    result.emplace(*std::move(sums));
                }
            };
            switch (x.dtype) {
            case 0: sum(std::type_identity<double> {}); break;
            case 1: sum(std::type_identity<std::complex<double>> {}); break;
            case 2: sum(std::type_identity<float> {}); break;
            default: sum(std::type_identity<std::complex<float>> {}); break;
            }
        }
        return result ? wrap(std::move(*result)) : Py_NewRef(Py_NotImplemented);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_einsum_pair(spec, a, b) -> Tensor or NotImplemented: einsum of two Tensors or C-ordered NumPy arrays of one
// dtype read where they lie, for an explicit spec whose operands carry each
// label once, none of them its own alone (numerical::detail::einsum_pair, the path einsum takes for such a pair, so its
// bits); NotImplemented for anything else, which einsum then reads from copies (and refuses there, as before). Two
// NumPy arrays were copied into Tensors first: ij,i->ij on 112 × 204, 36 µs where the product takes 14.
PyObject* module_borrowed_einsum_pair(PyObject* /*self*/, PyObject* args)
{
    const char* spec_text = nullptr;
    PyObject*   a_obj     = nullptr;
    PyObject*   b_obj     = nullptr;
    if (PyArg_ParseTuple(args, "sOO", &spec_text, &a_obj, &b_obj) == 0) {
        return nullptr;
    }
    std::string spec;
    for (const char* c = spec_text; *c != '\0'; ++c) {
        if (*c != ' ') {
            spec.push_back(*c);
        }
    }
    const std::size_t arrow {spec.find("->")};
    const std::size_t comma {spec.find(',')};
    if (arrow == std::string::npos || comma == std::string::npos || comma > arrow || spec.find(',', comma + 1) != std::string::npos) {
        return Py_NewRef(Py_NotImplemented);
    }
    const std::string s0 {spec.substr(0, comma)};
    const std::string s1 {spec.substr(comma + 1, arrow - comma - 1)};
    const std::string out {spec.substr(arrow + 2)};
    const auto letters_once = [](const std::string& labels) {
        for (std::size_t k = 0; k < labels.size(); ++k) {
            if (std::isalpha(static_cast<unsigned char>(labels[k])) == 0 || labels.find(labels[k], k + 1) != std::string::npos) {
                return false;
            }
        }
        return true;
    };
    const auto elsewhere = [&out](const std::string& labels, const std::string& other) {
        return std::all_of(labels.begin(), labels.end(), [&](char label) { return other.find(label) != std::string::npos || out.find(label) != std::string::npos; });
    };
    if (!letters_once(s0) || !letters_once(s1) || !letters_once(out) || !elsewhere(s0, s1) || !elsewhere(s1, s0)
        || out.find_first_not_of(s0 + s1) != std::string::npos) {
        return Py_NewRef(Py_NotImplemented);
    }
    borrowed_operand x;
    borrowed_operand y;
    // A column-major matrix stays with the copy: read with its labels reversed, the pair would take another route
    // (ji,j->i is no canonical product), and other bits.
    if (!borrow_operand(a_obj, x, false) || !borrow_operand(b_obj, y, false) || x.dtype != y.dtype || x.shape.size() != s0.size()
        || y.shape.size() != s1.size()) {
        return Py_NewRef(Py_NotImplemented);
    }
    std::map<char, std::size_t> sizes;
    for (auto [labels, operand] : {std::pair<const std::string*, const borrowed_operand*> {&s0, &x}, std::pair<const std::string*, const borrowed_operand*> {&s1, &y}}) {
        for (std::size_t axis {0}; axis < labels->size(); ++axis) {
            const auto [at, fresh] {sizes.emplace((*labels)[axis], operand->shape[axis])};
            if (!fresh && at->second != operand->shape[axis]) {
                return Py_NewRef(Py_NotImplemented); // einsum's own path refuses it
            }
        }
    }
    std::string summed;
    for (const auto& [label, extent] : sizes) {
        if (out.find(label) == std::string::npos) {
            summed.push_back(label);
        }
    }
    const auto count_of = [](const borrowed_operand& operand) {
        std::size_t count {1};
        for (const std::size_t extent : operand.shape) {
            count *= extent;
        }
        return count;
    };
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(count_of(x) + count_of(y))};
            const auto pair = [&]<typename T>(std::type_identity<T>) {
                result.emplace(numerical::detail::einsum_pair<T>(s0, {static_cast<const T*>(x.data), count_of(x)}, s1,
                                                                 {static_cast<const T*>(y.data), count_of(y)}, out, summed, sizes));
            };
            switch (x.dtype) {
            case 0: pair(std::type_identity<double> {}); break;
            case 1: pair(std::type_identity<std::complex<double>> {}); break;
            case 2: pair(std::type_identity<float> {}); break;
            default: pair(std::type_identity<std::complex<float>> {}); break;
            }
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_product(a, b) -> Tensor, number or NotImplemented: numerical.matmul's product of operands read where they
// lie (borrowed_product), NotImplemented when they cannot be, the caller then converting them.
PyObject* module_borrowed_product(PyObject* /*self*/, PyObject* args)
{
    PyObject* a = nullptr;
    PyObject* b = nullptr;
    if (PyArg_ParseTuple(args, "OO", &a, &b) == 0) {
        return nullptr;
    }
    if (const std::optional<PyObject*> product {borrowed_product(a, b)}) {
        return *product;
    }
    Py_RETURN_NOTIMPLEMENTED;
}

} // namespace numerical_binding
