#ifndef NUMERICAL_PYTHON_BINDING_HPP
#define NUMERICAL_PYTHON_BINDING_HPP

// NumericAL — Python extension module (CPython Limited API, abi3): the types and helpers its units share, each
// `inline` or a template, so a unit compiles only those its functions use; the functions the module registers are
// declared where they read them and defined in their family's unit (linalg.cpp, eigen.cpp, fft.cpp, elementwise.cpp,
// products.cpp), the Tensor type and the registration in _numerical.cpp.
//
// Exposes one unifying object — numerical.Tensor (rank-1 is a vector, rank-2 a
// matrix, rank-0 a scalar) — plus the algebra over it:
//   numerical.Tensor(data, shape=None, dtype="float64")  # float64 or complex128
//   numerical.einsum(spec, *operands) -> Tensor          # Einstein summation
//   numerical.solve(a, b) -> Tensor                       # LU linear solve
//   numerical.asarray(obj, dtype=None) -> Tensor          # from __array_interface__
//   numerical.error                                       # raised on bad input
//
// A Tensor interoperates zero-copy with the scientific Python stack:
//   * __array_interface__  → np.asarray(t) shares the buffer (read-only view)
//   * __dlpack__ / __dlpack_device__ → torch/jax/cupy/np.from_dlpack(t)
// Storage is row-major contiguous, matching both protocols natively.

#define PY_SSIZE_T_CLEAN
// Py_LIMITED_API (0x030B0000, abi3) comes from setup.py, which leaves it out for a free-threaded CPython: its
// headers refuse the limited API, and that build is a wheel of its own.
#include <Python.h>

#include <numerical/numerical.hpp>
#include <sciforge/binding/class.hpp>
#include <sciforge/binding/convert.hpp>
#include <sciforge/binding/dispatch.hpp>
#include <sciforge/binding/error.hpp>
#include <sciforge/binding/gil.hpp>
#include <sciforge/binding/module.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
#include <new>
#include <array>
#include <optional>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

// The module error type (numerical.error) is created by SCIFORGE_MODULE at the bottom and
// reached through this fixed-name getter; the helpers below route errors through it.
SCIFORGE_BINDING_ERROR_GETTER;

namespace numerical_binding {


namespace sb = sciforge::binding;

using real_tensor    = numerical::tensor<double>;
using cplx_tensor    = numerical::tensor<std::complex<double>>;
using single_tensor  = numerical::tensor<float>;
using csingle_tensor = numerical::tensor<std::complex<float>>;
// A bool element in one byte that the storage holds as itself: std::vector<bool>, numerical::buffer<bool>'s, packs
// bits and has no data() for NumPy and DLPack to read.
struct boolean
{
    bool value;

    friend bool operator==(boolean, boolean) = default;
};
using bool_tensor    = numerical::tensor<boolean>;
using int_tensor     = numerical::tensor<std::int64_t>;
// float64, complex128, float32, complex64, bool, int64: the index is the dtype (dtype_names).
using any_tensor = std::variant<real_tensor, cplx_tensor, single_tensor, csingle_tensor, bool_tensor, int_tensor>;

// The variant index of the bool dtype: comparisons' answers and masks, outside the arithmetic.
constexpr std::size_t bool_index {4};

// The variant index of the int64 dtype.
constexpr std::size_t int_index {5};

// A bool element is NumPy's and DLPack's one byte, 0 or 1, so that both read the buffer where it lies.
static_assert(sizeof(boolean) == 1 && sizeof(bool) == 1);

// The dtypes by variant index, and the array-interface type codes of their elements.
constexpr std::array<const char*, 6> dtype_names {"float64", "complex128", "float32", "complex64", "bool", "int64"};
constexpr std::array<const char*, 6> type_codes {"f8", "c16", "f4", "c8", "b1", "i8"};

// The refusal of a dtype name that is none of dtype_names.
constexpr const char* unknown_dtype {"dtype must be 'float64', 'complex128', 'float32', 'complex64', 'bool' or 'int64'"};

// The variant index of a dtype's name, or nothing.
inline std::optional<std::size_t> dtype_index(std::string_view name)
{
    for (std::size_t i = 0; i < dtype_names.size(); ++i) {
        if (name == dtype_names[i]) {
            return i;
        }
    }
    return std::nullopt;
}

// Whether T is a complex scalar, and its real counterpart.
template <typename T>
inline constexpr bool complex_scalar = false;
template <typename U>
inline constexpr bool complex_scalar<std::complex<U>> = true;

template <typename T>
struct real_of
{
    using type = T;
};
template <typename U>
struct real_of<std::complex<U>>
{
    using type = U;
};
template <typename T>
using real_of_t = typename real_of<T>::type;

// The element type of a tensor type.
template <typename Tensor>
struct element_of;
template <typename T>
struct element_of<numerical::tensor<T>>
{
    using type = T;
};
template <typename Tensor>
using element_of_t = typename element_of<Tensor>::type;

// A tensor of a dtype an operation does not take (a bool one where it computes, an int64 one where it computes in
// floating point): a TypeError, as NumPy's for a ufunc without that loop.
struct dtype_not_taken : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

// Bridge the in-flight C++ exception to a Python error via the shared substrate:
// bad_alloc -> MemoryError, dtype_not_taken -> TypeError, length_error (a container past its max_size, whose what() names
// only the container) -> numerical.error saying so, other std::exception -> numerical.error, else internal error.
inline PyObject* set_cpp_error()
{
    try {
        throw;
    }
    catch (const dtype_not_taken& refused) {
        PyErr_SetString(PyExc_TypeError, refused.what());
        return nullptr;
    }
    catch (const std::length_error&) {
        PyErr_SetString(sciforge_module_error(), "array is too big: its size in bytes is larger than the maximum possible size");
        return nullptr;
    }
    catch (...) {
        return sb::set_cpp_error(sciforge_module_error());
    }
}

// --- a minimal DLPack ABI (CPU, classic DLManagedTensor) -------------------
constexpr int          kDLCPU     = 1;
constexpr std::uint8_t kDLInt     = 0;
constexpr std::uint8_t kDLUInt    = 1;
constexpr std::uint8_t kDLFloat   = 2;
constexpr std::uint8_t kDLComplex = 5;
constexpr std::uint8_t kDLBool    = 6;

struct DLDevice
{
    int device_type;
    int device_id;
};
struct DLDataType
{
    std::uint8_t  code;
    std::uint8_t  bits;
    std::uint16_t lanes;
};
struct DLTensor
{
    void*         data;
    DLDevice      device;
    int           ndim;
    DLDataType    dtype;
    std::int64_t* shape;
    std::int64_t* strides;
    std::uint64_t byte_offset;
};
struct DLManagedTensor
{
    DLTensor dl_tensor;
    void*    manager_ctx;
    void (*deleter)(DLManagedTensor* self);
};
// DLPack 1.0: only the versioned tensor carries the read-only flag.
struct DLPackVersion
{
    std::uint32_t major;
    std::uint32_t minor;
};
struct DLManagedTensorVersioned
{
    DLPackVersion version;
    void*         manager_ctx;
    void (*deleter)(DLManagedTensorVersioned* self);
    std::uint64_t flags;
    DLTensor      dl_tensor;
};
constexpr std::uint64_t dlpack_read_only = 1U;
constexpr std::uint64_t dlpack_is_copied = 2U;

// --- the wrapped value -----------------------------------------------------
// The Python object is class_<any_tensor>: wrapper<any_tensor>{PyObject_HEAD; any_tensor*
// held}, identical to the former PyTensorObject. The variant lives directly in the wrapped
// value (the old vestigial holder is gone). caster<any_tensor> (SCIFORGE_WRAPPED below)
// unwraps an argument / wraps a return; as_tensor is the manual unwrap for the .raw functions.
inline const std::vector<std::size_t>& shape_of(const any_tensor& v)
{
    return std::visit([](const auto& t) -> const std::vector<std::size_t>& { return t.shape(); }, v);
}

inline std::size_t count_of(const any_tensor& v)
{
    return std::visit([](const auto& t) { return t.size(); }, v);
}

// An empty tensor's buffer has no address; the exchange protocols get one that is never read: NumPy 2.2
// refuses a null data pointer and falls back to the sequence protocol, which an empty tensor cannot serve.
inline const void* data_of(const any_tensor& v)
{
    static constexpr std::complex<double> placeholder {};
    const void* data = std::visit([](const auto& t) { return static_cast<const void*>(t.data().data()); }, v);
    return data != nullptr ? data : &placeholder;
}

inline bool is_complex(const any_tensor& v)
{
    return v.index() == 1 || v.index() == 3;
}

// Whether a tensor holds single-precision elements, float32 or complex64.
inline bool is_single(const any_tensor& v)
{
    return v.index() == 2 || v.index() == 3;
}

// Whether a tensor holds bool elements.
inline bool is_bool(const any_tensor& v)
{
    return v.index() == bool_index;
}

// Whether a tensor holds int64 elements.
inline bool is_int(const any_tensor& v)
{
    return v.index() == int_index;
}

// `f(t)` of the float or complex tensor `v` holds, as std::visit, never instantiated for a bool or int64 one: a
// dtype_not_taken for those (a TypeError through set_cpp_error), where no caller refused it first.
template <typename F>
decltype(auto) visit_numeric(F&& f, const any_tensor& v)
{
    switch (v.index()) {
        case 0: return std::forward<F>(f)(std::get<real_tensor>(v));
        case 1: return std::forward<F>(f)(std::get<cplx_tensor>(v));
        case 2: return std::forward<F>(f)(std::get<single_tensor>(v));
        case 3: return std::forward<F>(f)(std::get<csingle_tensor>(v));
        default: throw dtype_not_taken(v.index() == bool_index ? "a bool tensor has no arithmetic: convert it first, as t.astype(\"float64\")"
                                                               : "an int64 tensor is not taken here: convert it first, as t.astype(\"float64\")");
    }
}

// visit_numeric, an int64 tensor too: for the operations NumPy's integers have (+, −, ·, //, %, **, negation).
template <typename F>
decltype(auto) visit_arithmetic(F&& f, const any_tensor& v)
{
    if (const auto* integers {std::get_if<int_tensor>(&v)}) {
        return std::forward<F>(f)(*integers);
    }
    return visit_numeric(std::forward<F>(f), v);
}

inline const char* dtype_name(const any_tensor& v)
{
    return dtype_names.at(v.index());
}

// The native byte-order character used by the array-interface typestr.
inline char byte_order()
{
    const std::uint16_t one {1};
    return (*reinterpret_cast<const char*>(&one) == 1) ? '<' : '>';
}

inline std::string typestr_of(const any_tensor& v)
{
    std::string out(1, is_bool(v) ? '|' : byte_order()); // one byte: no order
    out += type_codes.at(v.index());
    return out;
}

// The wrapped any_tensor of a Tensor argument, or nullptr (with numerical.error set) — the
// manual unwrap for the .raw functions (the m.def functions use caster<any_tensor> instead,
// which raises TypeError on a non-Tensor; the .raw path keeps the historical numerical.error).
// The object's real type is checked, never its `__class__`: a mock that claims to be a Tensor holds
// no any_tensor, and reading one out of it crashed the interpreter.
inline any_tensor* as_tensor(PyObject* obj)
{
    if (PyObject_TypeCheck(obj, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) == 0) {
        PyErr_SetString(sciforge_module_error(), "expected a numerical.Tensor");
        return nullptr;
    }
    any_tensor* v = reinterpret_cast<sb::wrapper<any_tensor>*>(obj)->held;
    if (v == nullptr) {
        PyErr_SetString(sciforge_module_error(), "uninitialized numerical.Tensor");
        return nullptr;
    }
    return v;
}

// Wraps a freshly computed tensor in a new Python Tensor (for the .raw functions).
// NumPy's bound on a rank: past it, the recursions over a Tensor's axes (tolist, repr, the reading of nested lists)
// would overflow the stack, and a list that holds itself would be walked forever.
constexpr std::size_t rank_limit {64};

// A Tensor of `value`, or nullptr with NumPy's ValueError past rank_limit.
inline PyObject* wrap(any_tensor value)
{
    const std::size_t rank {std::visit([](const auto& t) { return t.rank(); }, value)};
    if (rank > rank_limit) {
        PyErr_Format(PyExc_ValueError, "maximum supported dimension for a Tensor is 64, found %zu", rank);
        return nullptr;
    }
    return sb::class_wrap<any_tensor>(std::move(value));
}

// A new Python Tensor of rank 0 that holds `value`.
template <typename T>
PyObject* wrap_element(T value)
{
    return sb::class_wrap<any_tensor>(any_tensor {std::in_place_type<numerical::tensor<T>>, std::vector<std::size_t> {}, numerical::buffer<T>(1, value)});
}

// The module numpy where one is imported, borrowed, or nullptr.
inline PyObject* imported_numpy()
{
    static PyObject* const name {PyUnicode_InternFromString("numpy")};
    PyObject* const        modules {PyImport_GetModuleDict()}; // borrowed
    PyObject* const        numpy {name == nullptr || modules == nullptr ? nullptr : PyDict_GetItemWithError(modules, name)}; // borrowed
    if (numpy == nullptr) {
        PyErr_Clear();
    }
    return numpy;
}

// The float or complex tensor of a Tensor argument, or nullptr with an error set: numerical.error for anything else
// (as \ref as_tensor), TypeError for a bool one, whose elements no arithmetic takes, or an int64 one, which this
// operation does not take.
inline any_tensor* numeric_tensor(PyObject* obj)
{
    any_tensor* v = as_tensor(obj);
    if (v != nullptr && is_bool(*v)) {
        PyErr_SetString(PyExc_TypeError, "a bool tensor has no arithmetic: convert it first, as t.astype(\"float64\")");
        return nullptr;
    }
    if (v != nullptr && is_int(*v)) {
        PyErr_SetString(PyExc_TypeError, "an int64 tensor is not taken here: convert it first, as t.astype(\"float64\")");
        return nullptr;
    }
    return v;
}

// numeric_tensor, an int64 tensor taken too: for \ref visit_arithmetic's operations.
inline any_tensor* arithmetic_tensor(PyObject* obj)
{
    any_tensor* v = as_tensor(obj);
    if (v != nullptr && is_bool(*v)) {
        PyErr_SetString(PyExc_TypeError, "a bool tensor has no arithmetic: convert it first, as t.astype(\"float64\")");
        return nullptr;
    }
    return v;
}

// --- reading Python data into typed buffers --------------------------------
template <typename T>
T to_scalar(PyObject* item);

template <>
inline double to_scalar<double>(PyObject* item)
{
    return PyFloat_AsDouble(item);
}

template <>
inline float to_scalar<float>(PyObject* item)
{
    return static_cast<float>(PyFloat_AsDouble(item));
}

template <>
inline std::complex<float> to_scalar<std::complex<float>>(PyObject* item)
{
    return {static_cast<float>(PyComplex_RealAsDouble(item)), static_cast<float>(PyComplex_ImagAsDouble(item))};
}

template <>
inline std::int64_t to_scalar<std::int64_t>(PyObject* item)
{
    return PyLong_AsLongLong(item); // -1 with an error set (not an int, or outside int64), which the caller reads
}

template <>
inline boolean to_scalar<boolean>(PyObject* item)
{
    return boolean {PyObject_IsTrue(item) == 1}; // -1 with an error set, which the caller reads
}

template <>
inline std::complex<double> to_scalar<std::complex<double>>(PyObject* item)
{
    // Py_complex / PyComplex_AsCComplex are outside the Limited API; these are in.
    const double real = PyComplex_RealAsDouble(item);
    const double imag = PyComplex_ImagAsDouble(item);
    return {real, imag};
}

template <typename T>
PyObject* from_scalar(T value);

template <>
inline PyObject* from_scalar<double>(double value)
{
    return PyFloat_FromDouble(value);
}

template <>
inline PyObject* from_scalar<std::complex<double>>(std::complex<double> value)
{
    return PyComplex_FromDoubles(value.real(), value.imag());
}

template <>
inline PyObject* from_scalar<float>(float value)
{
    return PyFloat_FromDouble(static_cast<double>(value));
}

template <>
inline PyObject* from_scalar<std::complex<float>>(std::complex<float> value)
{
    return PyComplex_FromDoubles(static_cast<double>(value.real()), static_cast<double>(value.imag()));
}

template <>
inline PyObject* from_scalar<std::int64_t>(std::int64_t value)
{
    return PyLong_FromLongLong(value);
}

template <>
inline PyObject* from_scalar<boolean>(boolean value)
{
    return PyBool_FromLong(value.value ? 1 : 0);
}

template <typename T>
bool read_buffer(PyObject* sequence, numerical::buffer<T>& out)
{
    const Py_ssize_t size = PySequence_Size(sequence);
    if (size < 0) {
        return false;
    }
    out.reserve(static_cast<std::size_t>(size));
    for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject* item = PySequence_GetItem(sequence, i); // new ref
        if (item == nullptr) {
            return false;
        }
        const T value = to_scalar<T>(item);
        Py_DECREF(item);
        if (PyErr_Occurred() != nullptr) {
            return false;
        }
        out.push_back(value);
    }
    return true;
}

// A real that no int64 holds, converted to one: NaN or an infinity (a ValueError, as Python's int()), or a finite
// value outside the range (an OverflowError), where C++'s conversion is undefined and NumPy's answers by platform.
struct integer_conversion_error : std::domain_error
{
    using std::domain_error::domain_error;
};
struct integer_conversion_overflow : std::overflow_error
{
    using std::overflow_error::overflow_error;
};

// set_cpp_error, a refused integer conversion as Python's own error for it.
inline PyObject* set_conversion_error()
{
    try {
        throw;
    }
    catch (const integer_conversion_error& refused) {
        PyErr_SetString(PyExc_ValueError, refused.what());
    }
    catch (const integer_conversion_overflow& refused) {
        PyErr_SetString(PyExc_OverflowError, refused.what());
    }
    catch (...) {
        return set_cpp_error();
    }
    return nullptr;
}

// `x` as an element of `Out`, a dtype's conversion: a complex `Out` takes each part in the type of its parts, where
// building it from a wider number narrowed that implicitly (MSVC's C4244, clang's -Wconversion); a real `x` into an
// integer `Out` truncated toward zero, as NumPy's, refused where no integer of `Out` holds it.
template <typename Out, typename In>
Out converted(const In& x)
{
    if constexpr (std::is_same_v<In, boolean>) {
        return converted<Out>(x.value);
    }
    else if constexpr (std::is_integral_v<Out> && !std::is_same_v<Out, bool> && std::is_floating_point_v<In>) {
        if (!std::isfinite(x)) {
            throw integer_conversion_error("cannot convert NaN or infinity to an integer");
        }
        const In bound {std::ldexp(In {1}, std::numeric_limits<Out>::digits)}; // 2⁶³, exact in either precision
        if (x >= bound || x < -bound) {
            throw integer_conversion_overflow("a value outside int64's range converted to it");
        }
        return static_cast<Out>(x);
    }
    else if constexpr (std::is_same_v<Out, boolean>) { // NumPy's: a nonzero number (either part of a complex one) is true
        return boolean {x != In {}};
    }
    else if constexpr (complex_scalar<Out>) {
        using R = typename Out::value_type;
        if constexpr (complex_scalar<In>) {
            return Out {static_cast<R>(x.real()), static_cast<R>(x.imag())};
        }
        else {
            return Out {static_cast<R>(x)};
        }
    }
    else {
        return static_cast<Out>(x);
    }
}

inline bool read_shape(PyObject* shape_obj, std::vector<std::size_t>& out)
{
    const Py_ssize_t size = PySequence_Size(shape_obj);
    if (size < 0) {
        return false;
    }
    for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject* item = PySequence_GetItem(shape_obj, i); // new ref
        if (item == nullptr) {
            return false;
        }
        const Py_ssize_t extent = PyLong_AsSsize_t(item); // a pointer's width everywhere, where long is 32 bits under Windows
        Py_DECREF(item);
        if (PyErr_Occurred() != nullptr) {
            return false;
        }
        if (extent < 0) {
            PyErr_SetString(sciforge_module_error(), "shape extents must be non-negative");
            return false;
        }
        out.push_back(static_cast<std::size_t>(extent));
    }
    return true;
}

// Reads a contiguous buffer of T from `data_obj` and builds the variant value, throwing on
// a bad element (the dispatched tp_init turns the throw into numerical.error).
template <typename T>
any_tensor build_any(PyObject* data_obj, const std::vector<std::size_t>& shape)
{
    numerical::buffer<T> buffer;
    if (!read_buffer<T>(data_obj, buffer)) {
        throw std::runtime_error("Tensor: could not read the data buffer");
    }
    return any_tensor {numerical::tensor<T> {shape, std::move(buffer)}};
}

// --- the constructor (def_init factory) ------------------------------------
// Tensor(data, shape=None, dtype="float64"): shape None infers a 1-D shape from the data
// length. A free function returning the wrapped value; domain failures throw -> numerical.error.
inline any_tensor tensor_factory(PyObject*                 data,
                          std::optional<PyObject*>  shape_obj,
                          std::string               dtype)
{
    std::vector<std::size_t> shape;
    if (!shape_obj.has_value() || *shape_obj == Py_None) {
        const Py_ssize_t length = PySequence_Size(data);
        if (length < 0) {
            throw std::runtime_error("Tensor: data has no length to infer a shape from");
        }
        shape.push_back(static_cast<std::size_t>(length));
    }
    else if (!read_shape(*shape_obj, shape)) {
        throw std::runtime_error("Tensor: invalid shape");
    }
    if (shape.size() > rank_limit) {
        throw std::runtime_error("Tensor: maximum supported dimension is 64, found " + std::to_string(shape.size()));
    }
    switch (dtype_index(dtype).value_or(dtype_names.size())) {
        case 0: return build_any<double>(data, shape);
        case 1: return build_any<std::complex<double>>(data, shape);
        case 2: return build_any<float>(data, shape);
        case 3: return build_any<std::complex<float>>(data, shape);
        case 4: return build_any<boolean>(data, shape);
        case 5: return build_any<std::int64_t>(data, shape);
        default: throw std::runtime_error(unknown_dtype);
    }
}

inline PyObject* shape_tuple(const any_tensor& v)
{
    const std::vector<std::size_t>& shape = shape_of(v);
    PyObject*                       tuple = PyTuple_New(static_cast<Py_ssize_t>(shape.size()));
    if (tuple == nullptr) {
        return nullptr;
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        PyObject* extent = PyLong_FromSize_t(shape[i]);
        if (extent == nullptr) {
            Py_DECREF(tuple);
            return nullptr;
        }
        PyTuple_SetItem(tuple, static_cast<Py_ssize_t>(i), extent); // steals ref
    }
    return tuple;
}

// def_prop_ro getters take the unwrapped value. ndim/size/dtype return a C++ value (the
// value-caster builds the int/str); shape and __array_interface__ return a computed PyObject*
// (a dynamic tuple / dict) which def_prop_ro passes straight through (sciforge-build 2026.6.15).
inline PyObject* get_shape(const any_tensor& v)
{
    return shape_tuple(v);
}

inline std::size_t get_ndim(const any_tensor& v)
{
    return shape_of(v).size();
}

inline std::size_t get_size(const any_tensor& v)
{
    return count_of(v);
}

// The dtypes a Tensor answers, in dtype_names' order: strings with the attributes of NumPy's (numerical.DType), a tuple the package
// gives once at its import.
inline PyObject* dtype_objects = nullptr;
PyObject* module_set_dtype_objects(PyObject* /*self*/, PyObject* objects); // in products.cpp
PyObject* module_dtype_base(PyObject* /*self*/, PyObject* /*unused*/);     // in products.cpp

inline PyObject* get_dtype(const any_tensor& v)
{
    if (dtype_objects == nullptr) {
        return PyUnicode_FromString(dtype_name(v));
    }
    return Py_XNewRef(PyTuple_GetItem(dtype_objects, static_cast<Py_ssize_t>(v.index())));
}

inline PyObject* get_array_interface(const any_tensor& v)
{
    PyObject* shape = shape_tuple(v);
    if (shape == nullptr) {
        return nullptr;
    }
    const std::string typestr = typestr_of(v);
    // 'data' is (address, read-only): the view shares our immutable buffer. A Tensor's own view (a transpose, a slice)
    // is read where it lies, from its first element along its strides in bytes (negative along a reversed axis).
    const bool contiguous {std::visit([](const auto& t) { return t.contiguous(); }, v)};
    if (contiguous) {
        return Py_BuildValue("{s:N,s:s,s:(NO),s:i}",
                             "shape", shape,
                             "typestr", typestr.c_str(),
                             "data", PyLong_FromVoidPtr(const_cast<void*>(data_of(v))), Py_True,
                             "version", 3);
    }
    PyObject* strides = std::visit([](const auto& t) {
        PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(t.strides().size()));
        for (std::size_t axis = 0; out != nullptr && axis < t.strides().size(); ++axis) {
            PyObject* bytes = PyLong_FromSsize_t(static_cast<Py_ssize_t>(t.strides()[axis]) * static_cast<Py_ssize_t>(sizeof(*t.origin())));
            if (bytes == nullptr || PyTuple_SetItem(out, static_cast<Py_ssize_t>(axis), bytes) != 0) { // steals bytes
                Py_CLEAR(out);
            }
        }
        return out;
    }, v);
    if (strides == nullptr) {
        Py_DECREF(shape);
        return nullptr;
    }
    const void* origin = std::visit([](const auto& t) { return static_cast<const void*>(t.origin()); }, v);
    return Py_BuildValue("{s:N,s:s,s:(NO),s:N,s:i}",
                         "shape", shape,
                         "typestr", typestr.c_str(),
                         "data", PyLong_FromVoidPtr(const_cast<void*>(origin)), Py_True,
                         "strides", strides,
                         "version", 3);
}

// --- DLPack export ---------------------------------------------------------
// A Tensor's elements are shared with its copies and reshapes, so a consumer may write only to a private copy: a
// versioned capsule of the shared buffer says read-only; a legacy capsule cannot, and gets a copy.
struct dlpack_ctx
{
    PyObject*     owner;  // the Tensor whose buffer is shared, kept alive while the capsule lives; or null
    void*         copied; // the private copy, or null
    std::int64_t* shape;
};

inline void dlpack_release(void* manager_ctx)
{
    auto* ctx = static_cast<dlpack_ctx*>(manager_ctx);
    if (ctx != nullptr) {
        Py_XDECREF(ctx->owner);
        std::free(ctx->copied);
        std::free(ctx->shape);
        delete ctx;
    }
}

inline void dlpack_deleter(DLManagedTensor* managed)
{
    dlpack_release(managed->manager_ctx);
    std::free(managed);
}

inline void dlpack_versioned_deleter(DLManagedTensorVersioned* managed)
{
    dlpack_release(managed->manager_ctx);
    std::free(managed);
}

inline void dlpack_capsule_destructor(PyObject* capsule)
{
    if (PyCapsule_IsValid(capsule, "dltensor") == 0) {
        return; // already consumed (renamed to "used_dltensor")
    }
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (managed != nullptr && managed->deleter != nullptr) {
        managed->deleter(managed);
    }
}

inline void dlpack_versioned_capsule_destructor(PyObject* capsule)
{
    if (PyCapsule_IsValid(capsule, "dltensor_versioned") == 0) {
        return; // already consumed (renamed to "used_dltensor_versioned")
    }
    auto* managed = static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, "dltensor_versioned"));
    if (managed != nullptr && managed->deleter != nullptr) {
        managed->deleter(managed);
    }
}

// The consumer's max_version: whether it reads DLPack 1.0 capsules (None and a major below 1 do not).
inline std::optional<bool> dlpack_versioned(PyObject* max_version)
{
    if (max_version == Py_None) {
        return false;
    }
    if (PyTuple_Check(max_version) == 0 || PyTuple_Size(max_version) != 2) {
        PyErr_SetString(PyExc_TypeError, "__dlpack__: max_version is None or a (major, minor) tuple");
        return std::nullopt;
    }
    const long major = PyLong_AsLong(PyTuple_GetItem(max_version, 0));
    if (major == -1 && PyErr_Occurred() != nullptr) {
        return std::nullopt;
    }
    return major >= 1;
}

// dl_device: None or the CPU, (kDLCPU, 0).
inline bool dlpack_on_cpu(PyObject* dl_device)
{
    if (dl_device == Py_None) {
        return true;
    }
    long type = -1;
    long id   = -1;
    if (PyTuple_Check(dl_device) != 0 && PyTuple_Size(dl_device) == 2) {
        type = PyLong_AsLong(PyTuple_GetItem(dl_device, 0));
        id   = PyLong_AsLong(PyTuple_GetItem(dl_device, 1));
    }
    if (PyErr_Occurred() == nullptr && type == kDLCPU && id == 0) {
        return true;
    }
    PyErr_Clear();
    PyErr_SetString(PyExc_BufferError, "__dlpack__: a Tensor's elements are on the CPU, dl_device (1, 0)");
    return false;
}

inline PyObject* tensor_dlpack(PyObject* self, PyObject* args, PyObject* kwds)
{
    const any_tensor* h = as_tensor(self);
    if (h == nullptr) {
        return nullptr;
    }
    static const char* keywords[] = {"stream", "max_version", "dl_device", "copy", nullptr};
    PyObject*          stream      = Py_None;
    PyObject*          max_version = Py_None;
    PyObject*          dl_device   = Py_None;
    PyObject*          copy        = Py_None;
    if (PyArg_ParseTupleAndKeywords(args, kwds, "|O$OOO:__dlpack__", const_cast<char**>(keywords), &stream,
                                    &max_version, &dl_device, &copy) == 0) {
        return nullptr;
    }
    const std::optional<bool> versioned = dlpack_versioned(max_version);
    if (!versioned || !dlpack_on_cpu(dl_device)) {
        return nullptr;
    }
    const int asked = copy == Py_None ? -1 : PyObject_IsTrue(copy);
    if (copy != Py_None && asked < 0) {
        return nullptr;
    }
    if (!*versioned && asked == 0) {
        PyErr_SetString(PyExc_BufferError, "__dlpack__: a Tensor's buffer is read-only, which a capsule before DLPack "
                                           "1.0 cannot say; ask for max_version (1, 0) or a copy");
        return nullptr;
    }
    // A reversed view (a negative stride, t[::-1]) is never shared: NumPy reads one, but PyTorch refuses it.
    const bool reversed = std::visit([](const auto& t) { return std::ranges::any_of(t.strides(), [](std::ptrdiff_t step) { return step < 0; }); }, *h);
    if (reversed && asked == 0) {
        PyErr_SetString(PyExc_BufferError, "__dlpack__: a reversed view (a negative stride) is not shared; ask for a copy");
        return nullptr;
    }
    const bool copied = asked == 1 || !*versioned || reversed;

    const std::vector<std::size_t>& shape         = shape_of(*h);
    const int                       ndim          = static_cast<int>(shape.size());
    const std::size_t               bytes         = count_of(*h) * std::visit([](const auto& t) { return sizeof(*t.origin()); }, *h);
    // A Tensor's own view (a transpose, a slice) shared where it lies, from its first element along its strides (in
    // elements, as DLPack counts them; negative along a reversed axis).
    const bool                      strided       = !copied && !std::visit([](const auto& t) { return t.contiguous(); }, *h);
    const std::size_t               managed_bytes = *versioned ? sizeof(DLManagedTensorVersioned) : sizeof(DLManagedTensor);

    void* managed = std::malloc(managed_bytes);
    auto* axes    = static_cast<std::int64_t*>(std::malloc(sizeof(std::int64_t) * (ndim > 0 ? 2 * static_cast<std::size_t>(ndim) : 1))); // the extents, then any strides
    void* buffer  = copied ? std::malloc(bytes > 0 ? bytes : 1) : nullptr;
    auto* ctx     = new (std::nothrow) dlpack_ctx {copied ? nullptr : Py_NewRef(self), buffer, axes};
    if (managed == nullptr || axes == nullptr || (copied && buffer == nullptr) || ctx == nullptr) {
        std::free(managed);
        std::free(axes);
        std::free(buffer);
        delete ctx;
        if (!copied) {
            Py_DECREF(self); // undo Py_NewRef: the context that held it is gone
        }
        return PyErr_NoMemory();
    }
    for (int i = 0; i < ndim; ++i) {
        axes[i] = static_cast<std::int64_t>(shape[static_cast<std::size_t>(i)]);
    }
    if (strided) {
        std::visit([&](const auto& t) {
            for (int i = 0; i < ndim; ++i) {
                axes[ndim + i] = static_cast<std::int64_t>(t.strides()[static_cast<std::size_t>(i)]);
            }
        }, *h);
    }
    if (copied && bytes > 0) {
        std::memcpy(buffer, data_of(*h), bytes);
    }

    DLTensor tensor {};
    tensor.data        = copied ? buffer : strided ? const_cast<void*>(std::visit([](const auto& t) { return static_cast<const void*>(t.origin()); }, *h)) : const_cast<void*>(data_of(*h));
    tensor.device      = DLDevice {kDLCPU, 0};
    tensor.ndim        = ndim;
    const auto bits    = static_cast<std::uint8_t>(is_bool(*h) ? 8 : (is_single(*h) ? 32 : 64) * (is_complex(*h) ? 2 : 1));
    tensor.dtype       = DLDataType {is_bool(*h) ? kDLBool : is_int(*h) ? kDLInt : is_complex(*h) ? kDLComplex : kDLFloat, bits, 1};
    tensor.shape       = axes;
    tensor.strides     = strided ? axes + ndim : nullptr; // else compact, row-major
    tensor.byte_offset = 0;

    PyObject* capsule = nullptr;
    if (*versioned) {
        auto* out        = static_cast<DLManagedTensorVersioned*>(managed);
        out->version     = DLPackVersion {1, 0};
        out->manager_ctx = ctx;
        out->deleter     = dlpack_versioned_deleter;
        out->flags       = copied ? dlpack_is_copied : dlpack_read_only;
        out->dl_tensor   = tensor;
        capsule          = PyCapsule_New(out, "dltensor_versioned", dlpack_versioned_capsule_destructor);
        if (capsule == nullptr) {
            dlpack_versioned_deleter(out);
        }
    }
    else {
        auto* out        = static_cast<DLManagedTensor*>(managed);
        out->dl_tensor   = tensor;
        out->manager_ctx = ctx;
        out->deleter     = dlpack_deleter;
        capsule          = PyCapsule_New(out, "dltensor", dlpack_capsule_destructor);
        if (capsule == nullptr) {
            dlpack_deleter(out);
        }
    }
    return capsule;
}

// __dlpack_device__ as a .def method (free function + self-unwrap): always (kDLCPU, 0),
// returned through the tuple-caster.
inline std::tuple<int, int> tensor_dlpack_device(const any_tensor& /*v*/)
{
    return {kDLCPU, 0};
}

// --- tolist (nested, numpy-style; rank-0 yields a bare scalar) -------------
template <typename T>
PyObject* nested(const T* data, const std::vector<std::size_t>& shape,
                 std::size_t axis, std::size_t& offset)
{
    if (axis == shape.size()) {
        return from_scalar<T>(data[offset++]);
    }
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(shape[axis]));
    if (list == nullptr) {
        return nullptr;
    }
    for (std::size_t i = 0; i < shape[axis]; ++i) {
        PyObject* child = nested<T>(data, shape, axis + 1, offset);
        if (child == nullptr) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SetItem(list, static_cast<Py_ssize_t>(i), child); // steals ref
    }
    return list;
}

inline PyObject* tensor_tolist(PyObject* self, PyObject* /*ignored*/)
{
    const any_tensor* h = as_tensor(self);
    if (h == nullptr) {
        return nullptr;
    }
    std::size_t offset = 0;
    return std::visit([&offset](const auto& tensor) { return nested(tensor.data().data(), tensor.shape(), 0, offset); }, *h);
}

// --- module functions ------------------------------------------------------
// Whether a computation over this many elements releases the GIL. Re-acquiring it may wait out another
// thread's switch interval (5 ms by default), which a small matrix would pay many times over; from 64 × 64
// up, the computation dominates. The operands stay readable meanwhile: a Tensor never changes once built,
// and the call holds a reference to each.
//
// A stack of matrices releases the GIL once, around the whole stack: the computations of each matrix, on this thread
// or on the pool's, then run with `gil_released` set, and release nothing more (a thread that does not hold the GIL
// cannot release it).
inline thread_local bool gil_released {false};

inline bool releases_gil(std::size_t elements)
{
    return elements >= std::size_t {4096} && !gil_released;
}

// Whether a decomposition of a matrix of this many elements releases the GIL: its work grows as their 3/2 power (n³ for
// n × n), so from about 47 × 47 (n³ past 10⁵) the computation outweighs a wait for the GIL. Counted in elements, a
// 50 × 50 eigh computed 0.2 ms holding it, and four Python threads calling it gained nothing (NumPy's, 2.2 times).
inline bool releases_gil_cubic(std::size_t elements)
{
    const auto count {static_cast<double>(elements)};
    return count * std::sqrt(count) >= 1e5 && !gil_released;
}

// Marks the calling thread's computations as running without the GIL, for its lifetime.
class without_gil
{
public:

    without_gil() : previous_(gil_released)
    {
        gil_released = true;
    }

    ~without_gil()
    {
        gil_released = previous_;
    }

    without_gil(const without_gil&)            = delete;
    without_gil& operator=(const without_gil&) = delete;
    without_gil(without_gil&&)                 = delete;
    without_gil& operator=(without_gil&&)      = delete;

private:

    bool previous_;
};

// einsum(spec, *operands): all operands must share a dtype.
PyObject* module_einsum(PyObject* /*self*/, PyObject* args); // in products.cpp

// The product of `a` and `b` read where they lie (a Tensor's elements, a NumPy array's), when both can be and it is a
// plain one (defined below, beside NumPy's __array_struct__): nullopt otherwise, the caller then converting.
std::optional<PyObject*> borrowed_product(PyObject* a, PyObject* b);

// The Python `_matmul` (numerical/__init__.py), set once at import: every product Tensor._matmul does not take
// itself (an operand to convert, a rank past 2, two dtypes) goes there, so its conversions and errors stay one.
inline PyObject* matmul_fallback = nullptr;
// The Python indexing Tensor.__getitem__ hands every key it does not take (set by numerical/__init__.py).
inline PyObject* getitem_fallback = nullptr;
PyObject* module_set_getitem_fallback(PyObject* /*self*/, PyObject* fallback); // in products.cpp
PyObject* tensor_getitem(PyObject* self, PyObject* key);                      // in products.cpp

PyObject* module_set_matmul_fallback(PyObject* /*self*/, PyObject* fallback); // in products.cpp

// `self @ other` for two Tensors of one dtype, each a vector or a matrix, as `_matmul` computes it (the same
// einsum), without its Python frame, attribute reads and spec lookup: a product of order 64 took 4.8 µs through
// it, 3.4 in C++.
PyObject* tensor_matmul(PyObject* self, PyObject* other); // in products.cpp

// _matmul_nd(a, b) -> Tensor: numerical::matmul, the product of two stacks of one dtype, their leading axes broadcast.
PyObject* module_matmul_nd(PyObject* self, PyObject* args); // in products.cpp

// --- the linear-algebra functions (m.def: any_tensor in/out through caster<any_tensor>) ---
// Validation failures throw -> numerical.error; the variant dispatch (is_complex / std::get)
// stays here in the consumer (the substrate grows no variant machinery).
// The rows × cols matrix of the row-major elements at `data`, copied on threads (its pages faulted in there).
template <typename T>
numerical::matrix<T> matrix_of_elements(const T* data, std::size_t rows, std::size_t cols)
{
    numerical::buffer<T> values(rows * cols);
    numerical::detail::parallel_copy(data, rows * cols, values.data());
    return numerical::matrix<T> {rows, cols, std::move(values)};
}

template <typename T>
numerical::matrix<T> matrix_from(const numerical::tensor<T>& t)
{
    return matrix_of_elements(t.data().data(), t.shape()[0], t.shape()[1]);
}

// A tensor's elements in another scalar type, converted one by one, by chunks on the threads (each element the same
// conversion; the threads touch no Python object, so it runs as it is, whether or not its caller holds the GIL).
template <typename Out, typename In>
numerical::tensor<Out> converted(const numerical::tensor<In>& t)
{
    return numerical::detail::parallel_map(t, [](const In& x) { return converted<Out>(x); });
}

// A float32 or complex64 tensor in double precision, float64 or complex128: the decompositions compute there, and
// \ref narrowed rounds their answers back. Any other, as it is.
inline any_tensor widened(const any_tensor& v)
{
    if (const auto* single {std::get_if<single_tensor>(&v)}) {
        return any_tensor {converted<double>(*single)};
    }
    if (const auto* csingle {std::get_if<csingle_tensor>(&v)}) {
        return any_tensor {converted<std::complex<double>>(*csingle)};
    }
    return v;
}

// A float32 matrix of at least this order is factorised in single precision, as NumPy's and SciPy's LAPACK does it: the
// factorisation's time dominates there, and single precision halves it (an LU of order 2000 2.2 times faster on one
// core); below it the binding's time does, and double precision gives the answer to within an ulp of float32.
inline constexpr std::size_t native_single_least {500};

// Whether \p v is a float32 matrix that \ref native_single_least sends to single-precision arithmetic.
inline bool native_single(const any_tensor& v)
{
    return std::holds_alternative<single_tensor>(v) && shape_of(v).size() == 2 && shape_of(v)[0] >= native_single_least;
}

// A float64 or complex128 answer rounded to float32 or complex64 (a single-precision input's dtype, as NumPy's
// linalg returns it); an integer (a rank) as it is.
inline any_tensor narrowed(const any_tensor& v)
{
    if (const auto* real {std::get_if<real_tensor>(&v)}) {
        return any_tensor {converted<float>(*real)};
    }
    if (const auto* complex {std::get_if<cplx_tensor>(&v)}) {
        return any_tensor {converted<std::complex<float>>(*complex)};
    }
    return v;
}

inline std::size_t narrowed(std::size_t n)
{
    return n;
}

template <typename... Ts>
std::tuple<Ts...> narrowed(const std::tuple<Ts...>& values)
{
    return std::apply([](const auto&... each) { return std::tuple<Ts...> {narrowed(each)...}; }, values);
}

// --- stacks of matrices: (..., m, n), the leading axes a batch, as NumPy's linalg takes them --------------------

// The order up to which the matrices of a stack go to the threads together, one each, however few: a decomposition
// that small shares little of itself among threads. A larger one keeps its own threads, the stack going a matrix at a
// time, unless there are as many matrices as threads.
constexpr std::size_t stack_order {128};

// The work a stacked matrix costs past its arithmetic, in multiply-adds, for parallel_for's split: its slice copied in
// and its answer's tensor built, about 300 ns where a 2 × 2 inverse's arithmetic is ten (M1 Pro). Counted as its
// order cubed alone, a stack of 1000 matrices of order 4 stayed on one thread; with it, inv and det of 256 to 1000
// matrices of order 2 to 6 take 0.4 to 0.6 times as long, 16 and fewer the same (8192 doubled those).
constexpr std::size_t stack_item_work {2048};

// The leading axes of a stacked tensor (rank ≥ 2) and its matrices' rows and columns.
struct stack_shape
{
    std::vector<std::size_t> batch;
    std::size_t              count {1};
    std::size_t              rows {0};
    std::size_t              cols {0};
};

inline stack_shape stack_of(const any_tensor& v)
{
    const std::vector<std::size_t>& shape {shape_of(v)};
    stack_shape                     out {{shape.begin(), shape.end() - 2}, 1, shape[shape.size() - 2], shape.back()};
    out.count = numerical::detail::element_count(out.batch.begin(), out.batch.end()); // empty matrices: any batch
    return out;
}

// Matrix `i` of the stack `v` (its last two axes `rows` × `cols`), a rank-2 tensor of its dtype.
inline any_tensor matrix_of(const any_tensor& v, std::size_t rows, std::size_t cols, std::size_t i)
{
    return visit_numeric([&](const auto& t) -> any_tensor {
                          using T = element_of_t<std::decay_t<decltype(t)>>;
                          const auto first {t.data().begin() + static_cast<std::ptrdiff_t>(i * rows * cols)};
                          return numerical::tensor<T> {{rows, cols}, numerical::buffer<T>(first, first + static_cast<std::ptrdiff_t>(rows * cols))};
                      }, v);
}

// The `rows` × `cols` identity (ones on the diagonal) of `v`'s dtype: an empty stack's answers take their shapes and
// dtypes from those of a matrix every function takes.
inline any_tensor identity_like(const any_tensor& v, std::size_t rows, std::size_t cols)
{
    return visit_numeric([&](const auto& t) -> any_tensor {
                          using T = element_of_t<std::decay_t<decltype(t)>>;
                          numerical::buffer<T> values(rows * cols, T {});
                          for (std::size_t d = 0; d < std::min(rows, cols); ++d) {
                              values[(d * cols) + d] = T {1};
                          }
                          return numerical::tensor<T> {{rows, cols}, std::move(values)};
                      }, v);
}

// The answers `parts` (one per matrix, all of one shape and dtype; `probe` stands for them when there are none)
// stacked along the leading axes `batch`.
inline any_tensor stacked(const std::vector<any_tensor>& parts, const std::vector<std::size_t>& batch, const any_tensor& probe)
{
    const any_tensor& first {parts.empty() ? probe : parts.front()};
    return visit_numeric([&](const auto& t) -> any_tensor {
                          using tensor_type = std::decay_t<decltype(t)>;
                          using T           = element_of_t<tensor_type>;
                          std::vector<std::size_t> shape {batch};
                          shape.insert(shape.end(), t.shape().begin(), t.shape().end());
                          numerical::buffer<T> values;
                          values.reserve(parts.size() * t.size());
                          for (const any_tensor& part : parts) {
                              const auto& data {std::get<tensor_type>(part).data()};
                              values.insert(values.end(), data.begin(), data.end());
                          }
                          return tensor_type {std::move(shape), std::move(values)};
                      }, first);
}

template <typename... Ts>
std::tuple<Ts...> stacked(const std::vector<std::tuple<Ts...>>& parts, const std::vector<std::size_t>& batch,
                          const std::tuple<Ts...>& probe)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        const auto component {[&](auto index) {
            std::vector<any_tensor> each;
            each.reserve(parts.size());
            for (const auto& part : parts) {
                each.push_back(std::get<decltype(index)::value>(part));
            }
            return stacked(each, batch, std::get<decltype(index)::value>(probe));
        }};
        return std::tuple<Ts...> {component(std::integral_constant<std::size_t, I> {})...};
    }(std::index_sequence_for<Ts...> {});
}

// `answer(i)` for each of the `count` items of a batch of leading axes `batch`, stacked (`probe()` answers for an
// empty one): the GIL released once around them all, the items to the threads together where their matrices are no
// larger than `stack_order` or there are as many as threads (each one's own computation is then on one thread), else
// one at a time, each with the threads. Every item's answer is the same to the bit either way.
template <typename Result, typename Answer, typename Probe>
Result over_batch(const std::vector<std::size_t>& batch, std::size_t count, std::size_t order, std::size_t elements,
                  Answer answer, Probe probe)
{
    if (count == 0) {
        return stacked(std::vector<Result> {}, batch, probe());
    }
    std::vector<std::optional<Result>> parts(count);
    {
        const sb::scoped_gil_release unlocked {releases_gil(elements)};
        const without_gil            inside;
        if (order <= stack_order || count >= numerical::max_threads()) {
            numerical::detail::parallel_for(count, (order * order * order) + stack_item_work, [&](std::size_t i) {
                const without_gil worker;
                parts[i].emplace(answer(i));
            });
        }
        else {
            for (std::size_t i = 0; i < count; ++i) {
                parts[i].emplace(answer(i));
            }
        }
    }
    std::vector<Result> answers;
    answers.reserve(count);
    for (std::optional<Result>& part : parts) {
        answers.push_back(std::move(*part));
    }
    return stacked(answers, batch, answers.front()); // the probe stands in for an empty stack's answers alone
}

// `f` of every matrix of the stack `v` (rank > 2), stacked.
template <typename Result, typename F>
Result over_stack(const any_tensor& v, F f)
{
    const stack_shape s {stack_of(v)};
    return over_batch<Result>(s.batch, s.count, std::max(s.rows, s.cols), count_of(v),
                              [&](std::size_t i) { return f(matrix_of(v, s.rows, s.cols, i)); },
                              [&] { return f(identity_like(v, s.rows, s.cols)); });
}

// `each(i)` for each of the `count` items of a batch: the GIL released once around them all, the items to the threads
// together where their matrices are no larger than `stack_order` or there are as many as threads, else one at a time,
// each with the threads (over_batch's policy).
template <typename Each>
void for_batch(std::size_t count, std::size_t order, std::size_t elements, Each each)
{
    const sb::scoped_gil_release unlocked {releases_gil(elements)};
    const without_gil            inside;
    if (order <= stack_order || count >= numerical::max_threads()) {
        numerical::detail::parallel_for(count, (order * order * order) + stack_item_work, [&](std::size_t i) {
            const without_gil worker;
            each(i);
        });
    }
    else {
        for (std::size_t i = 0; i < count; ++i) {
            each(i);
        }
    }
}

// The shape `batch` + `item`.
inline std::vector<std::size_t> batch_shape(const std::vector<std::size_t>& batch, const std::vector<std::size_t>& item)
{
    std::vector<std::size_t> shape {batch};
    shape.insert(shape.end(), item.begin(), item.end());
    return shape;
}

// `write(i, out)` for each of the `count` items of a batch of leading axes `batch` (for_batch), item `i` writing its
// answer (`item` its shape) at `out` in one output of T: no tensor, variant or copy per item, which cost a 2 × 2 inverse
// 400 ns against its 170 of computing. over_batch's answers to the bit.
template <typename T, typename Write>
any_tensor into_batch(const std::vector<std::size_t>& batch, std::size_t count, std::size_t order, std::size_t elements,
                      const std::vector<std::size_t>& item, Write write)
{
    const std::size_t    per {numerical::detail::element_count(item.begin(), item.end())};
    numerical::buffer<T> out(count * per);
    for_batch(count, order, elements, [&](std::size_t i) { write(i, out.data() + (i * per)); });
    return any_tensor {numerical::tensor<T> {batch_shape(batch, item), std::move(out)}};
}

// Matrix `i` (`rows` × `cols`) of the data of a stack, as the numerical::matrix its one-matrix path builds.
template <typename T>
numerical::matrix<T> matrix_at(const numerical::buffer<T>& data, std::size_t rows, std::size_t cols, std::size_t i)
{
    const auto first {data.begin() + static_cast<std::ptrdiff_t>(i * rows * cols)};
    return numerical::matrix<T> {rows, cols, numerical::buffer<T>(first, first + static_cast<std::ptrdiff_t>(rows * cols))};
}

// `kernel(m)` of every matrix `m` (a numerical::matrix of its dtype) of the double or complex stack `v` (rank > 2), each
// answer (a range of `item`'s element count: a matrix, an array of one scalar) written into one output (into_batch):
// the same numerical calls as one matrix's path, so the same bits. A single-precision stack is widened, and its
// answers narrowed, whole.
template <typename Kernel>
any_tensor over_stack_into(const any_tensor& v, const std::vector<std::size_t>& item, Kernel kernel)
{
    if (is_single(v)) {
        return narrowed(over_stack_into(widened(v), item, kernel));
    }
    const stack_shape s {stack_of(v)};
    return visit_numeric([&](const auto& t) -> any_tensor {
                          using T = element_of_t<std::decay_t<decltype(t)>>;
                          return into_batch<T>(s.batch, s.count, std::max(s.rows, s.cols), t.data().size(), item, [&](std::size_t i, T* out) {
                              const auto answer {kernel(matrix_at(t.data(), s.rows, s.cols, i))};
                              std::copy(answer.begin(), answer.end(), out);
                          });
                      }, v);
}

// The relative cutoff of a float32 or complex64 matrix's rank where neither tolerance is given: NumPy's default at
// float32's epsilon (its LAPACK computes in it), where the double default would count its rounding as rank.
inline std::optional<double> single_rtol(const any_tensor& a, std::optional<double> rtol, std::optional<double> tol)
{
    if (rtol || tol) {
        return rtol;
    }
    const std::vector<std::size_t>& shape {shape_of(a)};
    return static_cast<double>(std::numeric_limits<float>::epsilon()) * static_cast<double>(std::max(shape[0], shape[1]));
}

// The answer of a solver for a rank-1 b (a vector) or a rank-2 b (one right-hand side per column).
template <typename T, typename VectorSolver, typename MatrixSolver>
any_tensor solve_for(const numerical::tensor<T>& b, VectorSolver by_vector, MatrixSolver by_matrix)
{
    if (b.shape().size() == 2) {
        return any_tensor {numerical::tensor<T> {by_matrix(matrix_from(b))}};
    }
    const numerical::vector<T> answer {by_vector(numerical::vector<T> {b.data()})};
    return any_tensor {numerical::tensor<T> {{answer.size()}, numerical::buffer<T>(answer.begin(), answer.end())}};
}

// A triangular `a` (zeros below its diagonal, or above it) solved by substitution, as SciPy's solve detects it, where
// the LU took n³/3: order 1000 upper 37 → 2 ms. The scan stops at a general matrix's first entry off the triangles. A
// zero on the diagonal is refused as the factorisation refuses an exactly singular matrix, and an entry not finite as
// it refuses one. None where `a` is neither triangle.
template <typename T>
std::optional<any_tensor> solve_triangle(const numerical::matrix<T>& a, const numerical::tensor<T>& b)
{
    const std::size_t n {a.rows()};
    if (a.cols() != n || b.shape().empty() || b.shape()[0] != n) {
        return std::nullopt; // the factorisation's checks say what is wrong
    }
    const T*   at {std::to_address(a.begin())};
    bool       upper {true};
    bool       lower {true};
    for (std::size_t i {1}; i < n && (upper || lower); ++i) {
        for (std::size_t j {0}; j < i && (upper || lower); ++j) {
            upper = upper && at[(i * n) + j] == T {};
            lower = lower && at[(j * n) + i] == T {};
        }
    }
    if (!upper && !lower) {
        return std::nullopt;
    }
    if (!std::all_of(a.begin(), a.end(), [](const T& x) { return numerical::detail::is_finite_entry(x); })) {
        throw numerical::non_finite_error("LU decomposition: the matrix holds an infinite or NaN entry");
    }
    for (std::size_t i {0}; i < n; ++i) {
        if (at[(i * n) + i] == T {}) {
            throw numerical::singular_matrix_error("solve: matrix is singular");
        }
    }
    const std::size_t    k {b.shape().size() == 1 ? 1 : b.shape()[1]};
    numerical::buffer<T> x(b.data().begin(), b.data().end());
    numerical::detail::solve_triangular_in_place(at, n, lower, numerical::triangular_op::none, false, x.data(), k);
    return any_tensor {numerical::tensor<T> {b.shape(), std::move(x)}};
}

// A solved for b, `a` the copy of A the factorisation takes in place.
template <typename T>
any_tensor solve_copied(numerical::matrix<T> a, const numerical::tensor<T>& b)
{
    if (auto triangle {solve_triangle(a, b)}) {
        return std::move(*triangle);
    }
    const numerical::lu_decomposition<T> factored {std::move(a)};
    return solve_for(b, [&factored](const numerical::vector<T>& rhs) { return factored.solve(rhs); },
                     [&factored](numerical::matrix<T>&& rhs) { return factored.solve(std::move(rhs)); });
}

template <typename T>
any_tensor do_solve(const numerical::tensor<T>& a, const numerical::tensor<T>& b)
{
    const sb::scoped_gil_release unlocked {releases_gil_cubic(a.data().size())};
    return solve_copied(matrix_from(a), b);
}

// A float64 system of at least this order, with at most one right-hand side for 64 rows, is solved as LAPACK's dsgesv
// (numerical::detail::mixed_precision_solve): the factorisation in float32, the answer refined to double's accuracy
// (order 2000, four right-hand sides: 1.2 times faster on every thread of an M-series Mac or of six x86-64 cores, 1.4 on
// one; order 1000 was 0.8 times on every thread). Each correction costs a product and a solve of n² k, hence the few
// right-hand sides; a matrix too ill-conditioned for float32 falls back to the double factorisation.
inline constexpr std::size_t mixed_precision_least {2000};

// A float64 system, A the n × n row-major \p source (read, never written), solved as do_solve_mixed says: the one path
// whatever holds A, a Tensor or a NumPy array read where it lies.
template <typename Copy>
any_tensor solve_mixed_of(const Copy& copy, std::size_t n, const real_tensor& b)
{
    const std::size_t k {b.shape().size() == 1 ? 1 : b.shape()[1]};
    if (n < mixed_precision_least || b.shape()[0] != n || k * 64 > n) {
        return solve_copied(copy(), b);
    }
    numerical::matrix<double> a {copy()};
    if (auto triangle {solve_triangle(a, b)}) { // substitution before any factorisation
        return std::move(*triangle);
    }
    std::optional<numerical::matrix<double>> x {
        numerical::detail::mixed_precision_solve(std::move(a), numerical::matrix<double> {n, k, numerical::buffer<double>(b.data().begin(), b.data().end())})};
    if (x) {
        return any_tensor {real_tensor {b.shape(), std::move(*x).elements()}};
    }
    return solve_copied(copy(), b);
}

// The solve of the row-major `n × n` at `source`, as solve_mixed_of, each copy of it its elements in order.
inline any_tensor solve_mixed(const double* source, std::size_t n, const real_tensor& b)
{
    return solve_mixed_of([source, n] { return matrix_of_elements(source, n, n); }, n, b);
}

inline any_tensor do_solve_mixed(const real_tensor& a, const real_tensor& b)
{
    if (a.shape()[1] != a.shape()[0]) {
        return do_solve<double>(a, b); // the factorisation's refusal
    }
    const sb::scoped_gil_release unlocked {releases_gil_cubic(a.data().size())};
    return solve_mixed(a.data().data(), a.shape()[0], b);
}

// The leading axes two stacks' answers take: `x` and `y` right-aligned, an axis of 1 (or a missing one) taking the
// other's extent, as NumPy broadcasts them.
inline std::vector<std::size_t> broadcast_batch(const std::vector<std::size_t>& x, const std::vector<std::size_t>& y)
{
    std::vector<std::size_t> out(std::max(x.size(), y.size()), 1);
    for (std::size_t k = 0; k < out.size(); ++k) {
        const std::size_t from_x {k < x.size() ? x[x.size() - 1 - k] : 1};
        const std::size_t from_y {k < y.size() ? y[y.size() - 1 - k] : 1};
        if (from_x != from_y && from_x != 1 && from_y != 1) {
            throw std::runtime_error("solve: the stacks' leading axes do not broadcast together");
        }
        out[out.size() - 1 - k] = from_x == 1 ? from_y : from_x;
    }
    return out;
}

// The index, in a stack of leading axes `own`, of item `i` of the broadcast leading axes `out`.
inline std::size_t broadcast_index(std::size_t i, const std::vector<std::size_t>& out, const std::vector<std::size_t>& own)
{
    std::size_t index {0};
    std::size_t stride {1};
    for (std::size_t k = 0; k < own.size(); ++k) {
        const std::size_t axis {out.size() - 1 - k};
        std::size_t       position {i};
        for (std::size_t later = out.size() - 1; later > axis; --later) {
            position /= out[later];
        }
        position %= out[axis];
        const std::size_t extent {own[own.size() - 1 - k]};
        index += (extent == 1 ? 0 : position) * stride;
        stride *= extent;
    }
    return index;
}

// solve(a, b), sharing a dtype: a a matrix or a stack of them (..., m, m); b a vector (m,), solved against every
// matrix, or matrices (..., m, k), the leading axes broadcast as NumPy 2 broadcasts them.
any_tensor solve(const any_tensor& a, const any_tensor& b); // in linalg.cpp

// The determinant of the matrix `m` as a rank-0 tensor of its dtype (a single-precision one's computed in double and
// rounded): a stack's determinants, stacked.
inline any_tensor determinant_tensor(const any_tensor& m)
{
    // A double matrix read as it is: widened() would copy it whole for nothing (8 MiB at order 1024).
    const auto of = [](const any_tensor& wide) {
        return is_complex(wide)
                   ? any_tensor {cplx_tensor {{}, numerical::buffer<std::complex<double>> {numerical::determinant(matrix_from(std::get<cplx_tensor>(wide)))}}}
                   : any_tensor {real_tensor {{}, numerical::buffer<double> {numerical::determinant(matrix_from(std::get<real_tensor>(wide)))}}};
    };
    if (native_single(m)) { // a float32 matrix of order 500 or more: its LU in single precision, as NumPy's sgetrf
        return any_tensor {single_tensor {{}, numerical::buffer<float> {numerical::determinant(matrix_from(std::get<single_tensor>(m)))}}};
    }
    return is_single(m) ? narrowed(of(widened(m))) : of(m);
}

// The sign (of `m`'s dtype) and the logarithm of the magnitude (real, of its precision) of the matrix `m`'s
// determinant, as rank-0 tensors: a stack's, stacked.
inline std::tuple<any_tensor, any_tensor> slogdet_tensors(const any_tensor& m)
{
    // As determinant_tensor: a double matrix read as it is.
    const auto of = [](const any_tensor& wide) -> std::tuple<any_tensor, any_tensor> {
        if (is_complex(wide)) {
            const auto [sign, logarithm] {numerical::lu_decomposition<std::complex<double>> {matrix_from(std::get<cplx_tensor>(wide))}.log_determinant()};
            return {cplx_tensor {{}, numerical::buffer<std::complex<double>> {sign}}, real_tensor {{}, numerical::buffer<double> {logarithm}}};
        }
        const auto [sign, logarithm] {numerical::lu_decomposition<double> {matrix_from(std::get<real_tensor>(wide))}.log_determinant()};
        return {real_tensor {{}, numerical::buffer<double> {sign}}, real_tensor {{}, numerical::buffer<double> {logarithm}}};
    };
    if (native_single(m)) { // as determinant_tensor: float32 from order 500 in single precision, its logarithm too
        const auto [sign, logarithm] {numerical::lu_decomposition<float> {matrix_from(std::get<single_tensor>(m))}.log_determinant()};
        return {single_tensor {{}, numerical::buffer<float> {sign}}, single_tensor {{}, numerical::buffer<float> {static_cast<float>(logarithm)}}};
    }
    return is_single(m) ? narrowed(of(widened(m))) : of(m);
}


// slogdet_tensors of every matrix of the stack `m` (rank > 2), the signs and logarithms written into two outputs
// (for_batch): no tensors per matrix, the one-matrix path's calls and bits; single precision widened and narrowed whole.
inline std::tuple<any_tensor, any_tensor> slogdet_stack(const any_tensor& m)
{
    if (is_single(m)) {
        return narrowed(slogdet_stack(widened(m)));
    }
    const auto of = [&m]<typename T>(const numerical::tensor<T>& t) -> std::tuple<any_tensor, any_tensor> {
        const stack_shape         s {stack_of(m)};
        numerical::buffer<T>      signs(s.count);
        numerical::buffer<double> logarithms(s.count);
        for_batch(s.count, std::max(s.rows, s.cols), t.data().size(), [&](std::size_t i) {
            const auto [sign, logarithm] {numerical::lu_decomposition<T> {matrix_at(t.data(), s.rows, s.cols, i)}.log_determinant()};
            signs[i]      = sign;
            logarithms[i] = logarithm;
        });
        return {any_tensor {numerical::tensor<T> {s.batch, std::move(signs)}}, any_tensor {real_tensor {s.batch, std::move(logarithms)}}};
    };
    return is_complex(m) ? of(std::get<cplx_tensor>(m)) : of(std::get<real_tensor>(m));
}

// determinant(a) -> float or complex: a dtype-dependent scalar (a variant return no single
// caster covers), so it stays a manual .raw function; a stack's determinants, a Tensor.
PyObject* module_determinant(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// The integers of a sequence (a list from the Python indexing code), or false with an error set.
inline bool read_integers(PyObject* seq, std::vector<Py_ssize_t>& out)
{
    const Py_ssize_t n = PySequence_Size(seq); // the Limited API has no PySequence_Fast accessors
    if (n < 0) {
        return false;
    }
    out.resize(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(seq, i);
        if (item == nullptr) {
            return false;
        }
        const Py_ssize_t value = PyNumber_AsSsize_t(item, PyExc_OverflowError);
        Py_DECREF(item);
        if (value == -1 && PyErr_Occurred() != nullptr) {
            return false;
        }
        out[static_cast<std::size_t>(i)] = value;
    }
    return true;
}

// A Tensor of rank 0 holding `value`, in T's dtype: what a full reduction, a dot product of vectors or an index into
// every axis answers (the array API's rank-0 array, where NumPy answers a scalar of its own).
template <typename T>
PyObject* rank0(T value)
{
    return wrap(any_tensor {numerical::tensor<T> {std::vector<std::size_t> {}, numerical::buffer<T>(1, value)}});
}

// The elements `starts[a] + k·steps[a]`, `k < counts[a]`, on every axis `a` of `t`, as a view (tensor::sliced) that
// reads them where they lie: the axes with `keep[a]` are the result's, the others are indexed by one integer and
// dropped; all of them dropped, the element itself.
template <typename T>
PyObject* take_from(const numerical::tensor<T>& t, const std::vector<std::size_t>& starts,
                    const std::vector<std::ptrdiff_t>& steps, const std::vector<std::size_t>& counts,
                    const std::vector<std::size_t>& keep)
{
    return wrap(any_tensor {t.sliced(starts, steps, counts, keep)}); // every axis indexed: a rank-0 view
}

// _take(t, starts, steps, counts, keep) -> Tensor or number: the indexing behind Tensor.__getitem__, whose
// Python side resolves every key to these per-axis ranges (the bounds are its job; the copy is this one's).
PyObject* module_take(PyObject* /*self*/, PyObject* args); // in products.cpp

// _gather(t, groups, shape) -> Tensor: the advanced indexing behind Tensor.__getitem__. Each group is a bytes object of
// int64 element offsets into t (row-major), or a tuple (start, step, count) for start + k step, k < count; and the result, of `shape`, holds at [i0, i1, ...] the element at the sum of
// group 0's i0-th offset, group 1's i1-th, ...: the Python side folds the key's every axis into these groups.
PyObject* module_gather(PyObject* /*self*/, PyObject* args); // in products.cpp

// _true_offsets(mask, strides) -> bytes: the int64 sum of coordinate times stride, axis by axis, of each true element of
// the bool tensor `mask` in C order: its elements' offsets in a tensor of those strides, or (one stride 1, the others 0)
// their coordinates along one axis.
PyObject* module_true_offsets(PyObject* /*self*/, PyObject* args); // in products.cpp

// _bandwidth(a) -> (lower, upper): the farthest diagonals below and above the main one of the matrix `a` (any dtype) that
// hold a nonzero entry (0 where none), as scipy.linalg.bandwidth.
PyObject* module_bandwidth(PyObject* /*self*/, PyObject* obj); // in products.cpp

// _tobytes(t) -> bytes: the elements, row-major, in this machine's byte order (a bool one byte, 0 or 1).
PyObject* module_tobytes(PyObject* /*self*/, PyObject* obj); // in products.cpp
PyObject* module_materialized(PyObject* /*self*/, PyObject* obj); // in products.cpp

// _frombytes(data, shape, dtype, swapped) -> Tensor: the tensor _tobytes gave `data` for, each element's bytes (each
// part's, for a complex one) reversed where `swapped` (written in the other byte order).
PyObject* module_frombytes(PyObject* /*self*/, PyObject* args); // in products.cpp

// _permute(t, order) -> Tensor: the tensor with its axes in `order` (a permutation of them), as numpy.transpose: a copy,
// element by element, of any dtype (einsum, which permutes the others, has no bool arithmetic).
PyObject* module_permute(PyObject* /*self*/, PyObject* args); // in products.cpp

// --- element-wise arithmetic, reductions, reshaping and creation (tensor_ops.hpp) ----------------------
// The Python side promotes the operands to one dtype and resolves negative axes and a -1 extent; these take
// what it hands over and refuse anything else.

// Two tensors of one dtype, or an error set and nullptr.
inline bool same_dtype_pair(PyObject* x, PyObject* y, const any_tensor*& a, const any_tensor*& b)
{
    a = arithmetic_tensor(x);
    b = a == nullptr ? nullptr : arithmetic_tensor(y);
    if (b == nullptr) {
        return false;
    }
    if (a->index() != b->index()) {
        PyErr_SetString(sciforge_module_error(), "element-wise operands must share one dtype");
        return false;
    }
    return true;
}

// NumPy's complex loops as the NumPy beside this process fuses them: its PyPI wheels' until the Python side has
// measured the NumPy it imported (numerical._numpy_loops). Read and written under the GIL.
inline numerical::detail::numpy_loops& numpy_loops_measured_as()
{
    static numerical::detail::numpy_loops loops {numerical::detail::numpy_wheel_loops()};
    return loops;
}

// The loops to compute as: NumPy's beside this process, none fused in the reproducible mode.
inline numerical::detail::numpy_loops numpy_loops_beside()
{
    return numerical::reproducible() ? numerical::detail::numpy_loops {} : numpy_loops_measured_as();
}

// Whether numerical._numpy_loops has measured NumPy's loops (set_numpy_loops called): the Tensor operators in C take a
// product or a quotient only once it has, as the Python ones measure first.
inline std::atomic<bool>& numpy_loops_measured()
{
    static std::atomic<bool> measured {false};
    return measured;
}

// _set_numpy_loops(products, scalar_products, quotients, reductions, late_reductions): which of NumPy's complex loops
// fuse, as measured.
inline void set_numpy_loops(bool products, bool scalar_products, bool quotients, bool reductions, bool late_reductions)
{
    numpy_loops_measured_as() = numerical::detail::numpy_loops {.products        = products,
                                                           .scalar_products = scalar_products,
                                                           .quotients       = quotients,
                                                           .reductions      = reductions,
                                                           .late_reductions = late_reductions};
    numpy_loops_measured().store(true, std::memory_order_release);
}

// NumPy's prod and cumprod: a real type's in order, the library's (IEEE's products); a complex type's each product as
// NumPy's loops compute it (numerical::detail::numpy_prod, numpy_cumprod, fused as `loops`, read under the GIL),
// where std::complex's operator recovers infinities that NumPy's leaves NaN.
template <typename T>
T prod_as_numpy(const numerical::tensor<T>& t, const numerical::detail::numpy_loops& /*loops*/)
{
    return numerical::prod(t);
}

template <numerical::detail::split_complex T>
T prod_as_numpy(const numerical::tensor<T>& t, const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_prod(t, loops);
}

template <typename T>
numerical::tensor<T> prod_as_numpy(const numerical::tensor<T>& t, std::size_t axis,
                                   const numerical::detail::numpy_loops& /*loops*/)
{
    return numerical::prod(t, axis);
}

template <numerical::detail::split_complex T>
numerical::tensor<T> prod_as_numpy(const numerical::tensor<T>& t, std::size_t axis,
                                   const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_prod(t, axis, loops);
}

template <typename T>
numerical::tensor<T> cumprod_as_numpy(const numerical::tensor<T>& t, std::size_t axis,
                                      const numerical::detail::numpy_loops& /*loops*/)
{
    return numerical::cumprod(t, axis);
}

template <numerical::detail::split_complex T>
numerical::tensor<T> cumprod_as_numpy(const numerical::tensor<T>& t, std::size_t axis,
                                      const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_cumprod(t, axis, loops);
}

// `a * b` and `a / b` as NumPy's array loops compute them: a real type's are IEEE's, the same; a complex type's
// NumPy's own (numerical::detail::numpy_multiply, numpy_divide, fused as `loops`), where std::complex's operators recover
// infinities that NumPy's leave NaN, and fuse otherwise.
template <typename T>
numerical::tensor<T> product_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                      const numerical::detail::numpy_loops& /*loops*/)
{
    return a * b;
}

template <numerical::detail::split_complex T>
numerical::tensor<T> product_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                      const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_multiply(a, b, loops);
}

template <typename T>
numerical::tensor<T> quotient_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                       const numerical::detail::numpy_loops& /*loops*/)
{
    return a / b;
}

template <numerical::detail::split_complex T>
numerical::tensor<T> quotient_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                       const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_divide(a, b, loops);
}

// `a ** b` as NumPy's power computes it: a real type's as std::pow (the exponents NumPy takes apart, 2, 0.5 and -1,
// exactly); a complex type's as npymath's npy_cpow (numerical::detail::numpy_power).
template <typename T>
numerical::tensor<T> power_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                    const numerical::detail::numpy_loops& /*loops*/)
{
    return numerical::pow(a, b);
}

template <numerical::detail::split_complex T>
numerical::tensor<T> power_as_numpy(const numerical::tensor<T>& a, const numerical::tensor<T>& b,
                                    const numerical::detail::numpy_loops& loops)
{
    return numerical::detail::numpy_power(a, b, loops);
}

template <typename T>
PyObject* binary_on(char op, const numerical::tensor<T>& a, const numerical::tensor<T>& b)
{
    const numerical::detail::numpy_loops loops {numpy_loops_beside()}; // read while the GIL is held
    std::optional<any_tensor>    result;
    {
        const sb::scoped_gil_release unlocked {releases_gil(std::max(a.size(), b.size()))};
        if constexpr (std::is_integral_v<T>) { // NumPy's integers: wrapped; a true quotient in float64
            switch (op) {
                case '+': result.emplace(a + b); break;
                case '-': result.emplace(a - b); break;
                case '*': result.emplace(a * b); break;
                case '^': result.emplace(numerical::pow(a, b)); break;
                case '|': result.emplace(numerical::floor_divide(a, b)); break;
                case '%': result.emplace(numerical::remainder(a, b)); break;
                default: result.emplace(converted<double>(a) / converted<double>(b)); break;
            }
        }
        else {
        switch (op) {
            case '+': result.emplace(a + b); break;
            case '-': result.emplace(a - b); break;
            case '*': result.emplace(product_as_numpy(a, b, loops)); break;
            case '^': result.emplace(power_as_numpy(a, b, loops)); break;
            case '|':
                if constexpr (!numerical::detail::split_complex<T>) {
                    result.emplace(numerical::floor_divide(a, b));
                }
                break;
            case '%':
                if constexpr (!numerical::detail::split_complex<T>) {
                    result.emplace(numerical::remainder(a, b));
                }
                break;
            default: result.emplace(quotient_as_numpy(a, b, loops)); break;
        }
        }
    }
    if (!result) { // a complex floor division or remainder, which NumPy does not define either
        PyErr_SetString(PyExc_TypeError, "a complex tensor has no floor division or remainder");
        return nullptr;
    }
    return wrap(std::move(*result));
}

// _binary(op, a, b) -> Tensor: a op b element by element, broadcast as NumPy's; op one of "+-*/", "^" for a ** b,
// "|" for a // b and "%" for a % b.
PyObject* module_binary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// A complex tensor to the Python integer 2 or -1, or the float 0.5, as NumPy takes an array there: its square (the
// product's vector loop), its reciprocal, its square root.
template <typename T>
PyObject* power_shortcut_on(char kind, const numerical::tensor<T>& t)
{
    if constexpr (numerical::detail::split_complex<T>) {
        const numerical::detail::numpy_loops loops {numpy_loops_beside()};
        std::optional<any_tensor>    result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(t.size())};
            switch (kind) {
                case '2': result.emplace(numerical::detail::numpy_square(t, loops)); break;
                case 'r': result.emplace(numerical::detail::numpy_reciprocal(t, loops)); break;
                default: result.emplace(numerical::sqrt(t)); break;
            }
        }
        return wrap(std::move(*result));
    }
    else {
        PyErr_SetString(PyExc_TypeError, "_power_shortcut: a complex tensor");
        return nullptr;
    }
}

// _power_shortcut(kind, a) -> Tensor: kind "2" (square), "r" (reciprocal) or "h" (square root) of a complex tensor.
PyObject* module_power_shortcut(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _stack_last(parts) -> Tensor: the tensors of `parts` (a sequence of one shape and one dtype) side by side along a
// new last axis, as numpy.stack(parts, axis=-1): a copy, element by element, where assembling them by products with
// unit vectors multiplied each by zeros (an infinite part made the others NaN).
PyObject* module_stack_last(PyObject* /*self*/, PyObject* args); // in products.cpp
// _concatenate(parts, axis) -> Tensor: one dtype and rank, one shape but along axis, joined along it.
PyObject* module_concatenate(PyObject* /*self*/, PyObject* args); // in products.cpp

// _negate(a) -> Tensor.
PyObject* module_negate(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_extreme_pair(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_axis_op(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_clip(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _arg_extreme(largest, a, axis) -> int or Tensor: numerical::argmax (largest) or argmin of a float or int64 tensor,
// every element (axis -1, a Python int) or along a non-negative axis (an int64 Tensor).
PyObject* module_arg_extreme(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _argsort(a, axis) -> Tensor: numerical::argsort of a float, complex or int64 tensor along a non-negative axis.
PyObject* module_argsort(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_partition(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_vdot(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_argsort_by(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _nonzero(a) -> tuple of Tensors: numerical::nonzero of any tensor, one int64 Tensor per axis.
PyObject* module_nonzero(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _count_nonzero(a, axis) -> int or Tensor: the nonzero elements of any tensor, every one (axis -1) or along an axis.
PyObject* module_count_nonzero(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _take_along_axis(a, indices, axis), _correlate(a, v, first, count) and _complex_from_parts(re, im) -> Tensor.
PyObject* module_take_along_axis(PyObject* /*self*/, PyObject* args);    // in elementwise.cpp
// _take_indices(a, indices, axis, mode) -> Tensor: numpy.take's elements, mode 0 raise, 1 wrap, 2 clip.
PyObject* module_take_indices(PyObject* /*self*/, PyObject* args);       // in elementwise.cpp
PyObject* module_select(PyObject* /*self*/, PyObject* args);             // in elementwise.cpp
// _quantile_linear(a, q, weak) -> Tensor or NotImplemented: _quantiles' linear method, line by line.
PyObject* module_quantile_linear(PyObject* /*self*/, PyObject* args);    // in elementwise.cpp
PyObject* module_correlate(PyObject* /*self*/, PyObject* args);          // in elementwise.cpp
PyObject* module_complex_from_parts(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
// _interp(x, xp, fp, left, right, fused) -> Tensor: numpy.interp's loop.
PyObject* module_interp(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _bincount(x, weights, length) -> Tensor: the counts of an int64 vector's values, or their weights' sums in order.
PyObject* module_bincount(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_inverse_permutation(PyObject* /*self*/, PyObject* arg); // in elementwise.cpp
PyObject* module_histogram_uniform(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _searchsorted(a, v, right) -> Tensor: numerical::searchsorted of a sorted vector and values of one dtype (float,
// complex or int64).
PyObject* module_searchsorted(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_real_unary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_complex_unary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_real_binary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_bitwise(PyObject* /*self*/, PyObject* args);     // in elementwise.cpp
PyObject* module_nan_to_num(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_round(PyObject* /*self*/, PyObject* args);      // in elementwise.cpp

// _equal(a, b) -> bool: whether two tensors of one dtype and one size hold equal elements, in order (a NaN equals
// nothing). The caller checks the shapes and promotes the dtypes.
PyObject* module_equal(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

template <typename T>
PyObject* unary_on(std::string_view name, const numerical::tensor<T>& t)
{
    using numerical::detail::parallel_map;
    if (name != "exp" && name != "log" && name != "sqrt" && name != "sin" && name != "cos" && name != "tan"
        && name != "tanh" && name != "conj" && name != "abs" && name != "real" && name != "imag") {
        PyErr_SetString(PyExc_ValueError, "_unary: name is exp, log, sqrt, sin, cos, tan, tanh, abs, conj, real or imag");
        return nullptr;
    }
    const numerical::detail::numpy_loops loops {numpy_loops_beside()}; // read while the GIL is held
    std::optional<any_tensor>    result;
    {
        const sb::scoped_gil_release unlocked {releases_gil(t.size())};
        if (name == "exp") {
            result.emplace(numerical::exp(t));
        }
        else if (name == "log") {
            result.emplace(numerical::log(t));
        }
        else if (name == "sqrt") { // a complex number's elementary functions as glibc's, NumPy's (numerical/complex_math.hpp)
            result.emplace(numerical::sqrt(t));
        }
        else if (name == "sin") {
            result.emplace(numerical::sin(t));
        }
        else if (name == "cos") {
            result.emplace(numerical::cos(t));
        }
        else if (name == "tan") {
            result.emplace(numerical::tan(t));
        }
        else if (name == "tanh") {
            result.emplace(numerical::tanh(t));
        }
        else if (name == "conj") { // a real tensor's own elements
            if constexpr (complex_scalar<T>) {
                result.emplace(parallel_map(t, [](const T& x) { return std::conj(x); }));
            }
            else {
                result.emplace(t);
            }
        }
        else if (name == "real") { // of the parts' precision; a real tensor's own elements
            result.emplace(parallel_map(t, [](const T& x) { return static_cast<real_of_t<T>>(std::real(x)); }));
        }
        else if (name == "imag") { // a real tensor's zeros
            result.emplace(parallel_map(t, [](const T& x) { return static_cast<real_of_t<T>>(std::imag(x)); }));
        }
        else if constexpr (numerical::detail::split_complex<T>) { // abs: NumPy's absolute, by its vector loop
            result.emplace(numerical::detail::numpy_absolute(t, loops));
        }
        else { // abs: a real result of the same precision, as NumPy's absolute
            result.emplace(parallel_map(t, [](const T& x) { return static_cast<real_of_t<T>>(numerical::detail::libm::abs(x)); }));
        }
    }
    return wrap(std::move(*result));
}

// _unary(name, a) -> Tensor: the function `name` of every element.
PyObject* module_unary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

template <typename T>
PyObject* sum_or_mean(bool mean, const numerical::tensor<T>& t, Py_ssize_t axis)
{
    if (axis < 0) { // + T {}: NumPy's add.reduce starts from +0, so its sum (and mean) of negative zeros is +0
        return rank0<T>((mean ? numerical::mean(t) : numerical::sum(t)) + T {});
    }
    const auto a {static_cast<std::size_t>(axis)};
    return wrap(any_tensor {mean ? numerical::mean(t, a) : numerical::sum(t, a)});
}

template <typename T>
PyObject* extreme_of(bool largest, const numerical::tensor<T>& t, Py_ssize_t axis)
{
    if (axis < 0) {
        return rank0<T>(largest ? numerical::max(t) : numerical::min(t));
    }
    const auto a {static_cast<std::size_t>(axis)};
    return wrap(any_tensor {largest ? numerical::max(t, a) : numerical::min(t, a)});
}

// The truth of one element, as NumPy's: a mask's own, a number's where nonzero (a NaN true, a complex number where
// either part is nonzero).
template <typename T>
bool truth(const T& x)
{
    if constexpr (std::is_same_v<T, boolean>) {
        return x.value;
    }
    else {
        return x != T {};
    }
}

// The tasks of a walk along an axis (outer × inner, the axis between): each a run of up to elementwise_chunk of one
// outer index's inner indices, whose lines along the axis a task walks row by row, contiguous.
struct line_tasks
{
    std::size_t per_outer; // the runs of one outer index
    std::size_t run;       // the inner indices of a run

    explicit line_tasks(std::size_t inner)
        : per_outer {inner == 0 ? 0 : (inner + numerical::detail::elementwise_chunk - 1) / numerical::detail::elementwise_chunk},
          run {numerical::detail::elementwise_chunk}
    {}
};

// Whether any (`any`) or every element of `t` is true (truth): of all of them (axis -1, a Python bool, the first that
// decides ending the scan), else along `axis` (a bool tensor without it), each line read row by row on the threads.
template <typename T>
PyObject* truth_of(bool any, const numerical::tensor<T>& t, Py_ssize_t axis)
{
    const T* const                  data {t.data().data()};
    const std::vector<std::size_t>& shape {t.shape()};
    if (axis < 0) { // chunks on the threads, each skipped once one has found an element that decides
        std::atomic<bool> found {false};
        {
            const sb::scoped_gil_release unlocked {releases_gil(t.size())};
            const std::size_t            n {t.size()};
            const std::size_t            chunks {(n + numerical::detail::elementwise_chunk - 1) / numerical::detail::elementwise_chunk};
            numerical::detail::parallel_for(chunks, numerical::detail::elementwise_chunk, [&](std::size_t c) {
                if (found.load(std::memory_order_relaxed)) {
                    return;
                }
                const std::size_t first {c * numerical::detail::elementwise_chunk};
                const std::size_t last {std::min(n, first + numerical::detail::elementwise_chunk)};
                unsigned decides {0}; // no exit inside a chunk, a bitwise or: the loop vectorises
                for (std::size_t i = first; i < last; ++i) {
                    decides |= truth(data[i]) == any ? 1U : 0U;
                }
                if (decides != 0) {
                    found.store(true, std::memory_order_relaxed);
                }
            });
        }
        return rank0(boolean {found.load() == any});
    }
    const auto a {static_cast<std::size_t>(axis)};
    if (a >= shape.size()) {
        throw numerical::dimension_error("any/all: the axis is past the tensor's rank");
    }
    const std::size_t        extent {shape[a]};
    const std::size_t        inner {numerical::detail::element_count(shape.begin() + static_cast<std::ptrdiff_t>(a) + 1, shape.end())};
    std::vector<std::size_t> kept {shape};
    kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(a));
    const std::size_t          count {numerical::detail::element_count(kept.begin(), kept.end())};
    numerical::buffer<boolean> out(count, boolean {false}); // whether an element that decides was found, then the answer
    if (count != 0) {
        const sb::scoped_gil_release unlocked {releases_gil(t.size())};
        const line_tasks             tasks {inner};
        numerical::detail::parallel_for(count / inner * tasks.per_outer, tasks.run * extent, [&](std::size_t task) {
            const std::size_t outer {task / tasks.per_outer};
            const std::size_t first {(task % tasks.per_outer) * tasks.run};
            const std::size_t last {std::min(inner, first + tasks.run)};
            boolean* const    to {out.data() + (outer * inner)};
            std::size_t       open {last - first}; // the lines of the run no element has decided yet
            for (std::size_t j = 0; j < extent && open != 0; ++j) {
                const T* const row {data + (((outer * extent) + j) * inner)};
                for (std::size_t w = first; w < last; ++w) {
                    if (!to[w].value && truth(row[w]) == any) {
                        to[w] = boolean {true};
                        --open;
                    }
                }
            }
            for (std::size_t w = first; w < last; ++w) { // any: one true found; all: none false found
                to[w] = boolean {to[w].value == any};
            }
        });
    }
    return wrap(any_tensor {bool_tensor {std::move(kept), std::move(out)}});
}

// The trues of the mask `t` counted, all of them (axis -1, a number) or along `axis` (a float64 Tensor without it), or
// their mean: the sum and the mean of the mask as float64, to the bit (each count exact, divided as numerical::mean
// divides), with no float64 copy of it; the counts on the threads.
inline PyObject* counted_trues(bool mean, const bool_tensor& t, Py_ssize_t axis)
{
    const boolean* const data {t.data().data()};
    if (axis < 0) {
        const std::size_t        n {t.size()};
        const std::size_t        chunks {(n + numerical::detail::elementwise_chunk - 1) / numerical::detail::elementwise_chunk};
        std::vector<std::size_t> partial(chunks, 0);
        {
            const sb::scoped_gil_release unlocked {releases_gil(n)};
            numerical::detail::parallel_for(chunks, numerical::detail::elementwise_chunk, [&](std::size_t c) {
                const std::size_t first {c * numerical::detail::elementwise_chunk};
                const std::size_t last {std::min(n, first + numerical::detail::elementwise_chunk)};
                std::size_t       trues {0};
                for (std::size_t i = first; i < last; ++i) {
                    trues += data[i].value ? 1U : 0U;
                }
                partial[c] = trues;
            });
        }
        const auto total {static_cast<double>(std::accumulate(partial.begin(), partial.end(), std::size_t {0}))};
        return rank0<double>(mean ? numerical::detail::divided_by_count(total, n) : total);
    }
    const auto                     a {static_cast<std::size_t>(axis)};
    const numerical::detail::axis_walk walk {numerical::detail::walk_along(t.shape(), a)};
    numerical::buffer<double>      out(walk.outer * walk.inner, 0.0);
    if (!out.empty()) {
        const sb::scoped_gil_release unlocked {releases_gil(t.size())};
        const line_tasks             tasks {walk.inner};
        numerical::detail::parallel_for(walk.outer * tasks.per_outer, tasks.run * walk.extent, [&](std::size_t task) {
            const std::size_t outer {task / tasks.per_outer};
            const std::size_t first {(task % tasks.per_outer) * tasks.run};
            const std::size_t last {std::min(walk.inner, first + tasks.run)};
            double* const     to {out.data() + (outer * walk.inner)};
            for (std::size_t j = 0; j < walk.extent; ++j) {
                const boolean* const row {data + (((outer * walk.extent) + j) * walk.inner)};
                for (std::size_t w = first; w < last; ++w) {
                    to[w] += row[w].value ? 1.0 : 0.0;
                }
            }
            if (mean) {
                for (std::size_t w = first; w < last; ++w) {
                    to[w] = numerical::detail::divided_by_count(to[w], walk.extent);
                }
            }
        });
    }
    return wrap(any_tensor {real_tensor {numerical::detail::without_axis(t.shape(), a), std::move(out)}});
}

// _reduce(op, a, axis) -> number or Tensor: op one of "sum", "mean", "max", "min" of a float or complex tensor, or
// "any", "all" of a bool one; axis -1 for every element (a number), else a non-negative axis (a Tensor without it).
// max and min take a real tensor only.
PyObject* module_reduce(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// A run of `length` elements from `at` with every operand's step known at compile time, operand k's 1 where bit k of
// Ones is set, else 0: the loop the compiler vectorises. Each element's offsets are computed from the run's start (MSVC
// 14.44's link-time code generation fails, an internal compiler error, on offsets advanced in place).
template <unsigned Ones, typename R, std::size_t N, typename Element>
void run_of_steps(const Element& element, std::array<std::size_t, N> at, R* to, std::size_t length)
{
    for (std::size_t i = 0; i < length; ++i) {
        std::array<std::size_t, N> here {at};
        for (std::size_t k = 0; k < N; ++k) {
            here[k] += ((Ones >> k) & 1U) * i;
        }
        to[i] = element(here);
    }
}

// run_of_steps for the steps `ones` gives at run time, from Ones up.
template <unsigned Ones, typename R, std::size_t N, typename Element>
void stepped_run(unsigned ones, const Element& element, const std::array<std::size_t, N>& at, R* to, std::size_t length)
{
    if constexpr (Ones < (1U << N)) {
        if (ones == Ones) {
            run_of_steps<Ones>(element, at, to, length);
            return;
        }
        stepped_run<Ones + 1>(ones, element, at, to, length);
    }
}

// `element(at)` for every element of the shape `shapes` broadcast to, as NumPy broadcasts them, `at` the offset of
// that element in each operand's row-major elements (an axis of extent 1, or a missing one, repeated): by rows, the
// rows on the threads, each one's offsets set from its index and stepped along it.
template <typename R, std::size_t N, typename Element>
numerical::tensor<R> broadcast_elements(const std::array<std::vector<std::size_t>, N>& shapes, const Element& element)
{
    std::vector<std::size_t> shape {shapes[0]};
    for (std::size_t k = 1; k < N; ++k) {
        shape = numerical::broadcast_shape(shape, shapes[k]);
    }
    const std::size_t                       full_rank {shape.size()};
    std::array<std::vector<std::size_t>, N> full_strides;
    for (std::size_t k = 0; k < N; ++k) {
        full_strides[k] = numerical::detail::broadcast_strides(shapes[k], full_rank);
    }
    const std::size_t    count {numerical::detail::element_count(shape.begin(), shape.end())};
    numerical::buffer<R> out(count);
    if (count == 0) {
        return numerical::tensor<R> {std::move(shape), std::move(out)};
    }
    // Axes of extent 1 left out, and neighbours that every operand steps through as one (its stride along the outer the
    // inner's times the inner's extent, 0 for both where broadcast) merged: a contiguous tensor is one long row.
    std::vector<std::size_t>                dims;
    std::array<std::vector<std::size_t>, N> strides;
    for (std::size_t axis = 0; axis < full_rank; ++axis) {
        if (shape[axis] == 1) {
            continue;
        }
        bool merges {!dims.empty()};
        for (std::size_t k = 0; k < N && merges; ++k) {
            merges = strides[k].back() == full_strides[k][axis] * shape[axis];
        }
        if (merges) {
            dims.back() *= shape[axis];
            for (std::size_t k = 0; k < N; ++k) {
                strides[k].back() = full_strides[k][axis];
            }
            continue;
        }
        dims.push_back(shape[axis]);
        for (std::size_t k = 0; k < N; ++k) {
            strides[k].push_back(full_strides[k][axis]);
        }
    }
    const std::size_t          rank {dims.size()};
    std::array<std::size_t, N> step {};
    unsigned                   ones {0}; // bit k set where operand k steps by 1 along a row, every step 0 or 1 else all set
    bool                       plain {true};
    for (std::size_t k = 0; k < N; ++k) {
        step[k] = rank == 0 ? 0 : strides[k][rank - 1];
        plain   = plain && step[k] <= 1;
        ones   |= step[k] == 1 ? (1U << k) : 0U;
    }
    // Tasks of whole rows where rows are short, of pieces of one row where long (a contiguous tensor is one row).
    const std::size_t inner {rank == 0 ? 1 : dims[rank - 1]};
    const std::size_t rows {count / inner};
    const std::size_t piece {std::min(inner, numerical::detail::elementwise_chunk)};
    const std::size_t pieces {(inner + piece - 1) / piece};
    const std::size_t rows_per_task {pieces > 1 ? 1 : std::max<std::size_t>(1, numerical::detail::elementwise_chunk / inner)};
    const auto run = [&](std::size_t row, std::size_t begin, std::size_t length) {
        std::array<std::size_t, N> at {};
        for (std::size_t axis = rank == 0 ? 0 : rank - 1, rest = row; axis-- > 0;) {
            const std::size_t index {rest % dims[axis]};
            rest /= dims[axis];
            for (std::size_t k = 0; k < N; ++k) {
                at[k] += index * strides[k][axis];
            }
        }
        for (std::size_t k = 0; k < N; ++k) {
            at[k] += begin * step[k];
        }
        R* const to {out.data() + (row * inner) + begin};
        if (!plain) {
            for (std::size_t i = 0; i < length; ++i) {
                to[i] = element(at);
                for (std::size_t k = 0; k < N; ++k) {
                    at[k] += step[k];
                }
            }
            return;
        }
        stepped_run<0>(ones, element, at, to, length);
    };
    if (pieces > 1) { // each piece in runs of 1024 (at arm64, a run of the whole piece took 15 % longer)
        numerical::detail::parallel_for(rows * pieces, piece, [&](std::size_t task) {
            const std::size_t begin {(task % pieces) * piece};
            const std::size_t end {std::min(inner, begin + piece)};
            for (std::size_t from = begin; from < end; from += 1024) {
                run(task / pieces, from, std::min<std::size_t>(1024, end - from));
            }
        });
    }
    else {
        numerical::detail::parallel_for((rows + rows_per_task - 1) / rows_per_task, rows_per_task * inner, [&](std::size_t task) {
            const std::size_t last {std::min(rows, (task + 1) * rows_per_task)};
            for (std::size_t row = task * rows_per_task; row < last; ++row) {
                run(row, 0, inner);
            }
        });
    }
    return numerical::tensor<R> {std::move(shape), std::move(out)};
}

// _compare(op, a, b) -> bool Tensor: a op b element by element, broadcast, op one of < <= == != > >=, two tensors
// of one dtype; a complex one has no order (== and != alone), a NaN compares unequal to everything.
PyObject* module_compare(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _logical(op, a, b) -> bool Tensor: a & b, a | b or a ^ b (op "&", "|", "^") of two bool tensors, broadcast.
PyObject* module_logical(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _invert(a) -> bool Tensor: the negation of every element of a bool tensor.
PyObject* module_invert(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _where(condition, x, y) -> Tensor: x's element where the bool condition holds, else y's, the three broadcast; x and
// y of one dtype, the answer's.
PyObject* module_where(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _classify(name, a) -> bool Tensor: isnan, isinf or isfinite of every element (a complex one's by either part: NaN
// or infinite where one is, finite where both are); every bool is finite.
PyObject* module_classify(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _reshape(a, shape) -> Tensor.
PyObject* module_broadcast_to(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_reshape(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_diagonal(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_triangle(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_diag(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_triangle_indices(PyObject* /*self*/, PyObject* args); // in products.cpp

// The variant index of the dtype named by `name`, or nothing with ValueError set.
inline std::optional<std::size_t> dtype_named(const char* name)
{
    const std::optional<std::size_t> index {dtype_index(name)};
    if (!index) {
        PyErr_SetString(PyExc_ValueError, unknown_dtype);
    }
    return index;
}

// _full(shape, value, dtype) -> Tensor of that dtype.
PyObject* module_full(PyObject* /*self*/, PyObject* args); // in products.cpp

// _eye(n, dtype) -> Tensor of that dtype.
PyObject* module_eye(PyObject* /*self*/, PyObject* args); // in products.cpp

// _arange(start, stop, step) -> Tensor (float64).
PyObject* module_arange(PyObject* /*self*/, PyObject* args); // in products.cpp

// _linspace(start, stop, num) -> Tensor (float64).
PyObject* module_linspace(PyObject* /*self*/, PyObject* args); // in products.cpp
PyObject* module_geomspace_exponents(PyObject* /*self*/, PyObject* args); // in products.cpp

// slogdet(a) -> (sign, logabsdet), as numpy.linalg.slogdet: the sign a float or complex like determinant.
PyObject* module_slogdet(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// The cutoff named by NumPy's tolerances: tol absolute, else rtol relative to the largest singular value, else NumPy's
// default.
inline numerical::rank_cutoff cutoff_named(std::optional<double> rtol, std::optional<double> tol)
{
    if (tol) {
        return numerical::rank_cutoff::absolute(*tol);
    }
    return rtol ? numerical::rank_cutoff::relative(*rtol) : numerical::rank_cutoff {};
}

// The matrix whose lower triangle is a's upper one, conjugated: what a routine reading the lower triangle reads for
// NumPy's UPLO="U".
template <typename T>
numerical::matrix<T> lower_read(numerical::matrix<T> m, bool upper)
{
    if (upper) {
        return numerical::detail::adjoint(m);
    }
    return m; // moved out: a conditional expression would copy it
}

template <typename T>
numerical::matrix<T> lower_read(const numerical::tensor<T>& a, bool upper)
{
    return lower_read(matrix_from(a), upper);
}

template <typename T>
std::size_t do_matrix_rank(const numerical::tensor<T>& a, numerical::rank_cutoff cutoff, bool hermitian)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    return numerical::matrix_rank(matrix_from(a), cutoff, hermitian);
}

// matrix_rank(a, rtol, tol, hermitian) -> int, as numpy.linalg.matrix_rank.
std::size_t matrix_rank(const any_tensor& v, std::optional<double> rtol, std::optional<double> tol, bool hermitian); // in linalg.cpp

// _matrix_ranks(a, rtol, tol, hermitian) -> Tensor: the rank of every matrix of the stack `a` (rank > 2), as float64
// numbers along its leading axes (the Python side makes them integers).
any_tensor matrix_ranks(const any_tensor& v, std::optional<double> rtol, std::optional<double> tol, bool hermitian); // in linalg.cpp

// The pencil (a, b) of eigh and eigvalsh: two square matrices of one dtype, each read in its lower triangle or its upper
// one, as scipy.linalg.eigh(a, b) reads them.
inline void require_pencil(const any_tensor& a, const any_tensor& b, const char* name)
{
    if (shape_of(a).size() != 2 || shape_of(b).size() != 2) {
        throw std::runtime_error(std::string {name} + " with b expects two matrices");
    }
    if (a.index() != b.index()) {
        throw std::runtime_error(std::string {name} + " operands must share one dtype");
    }
}

// eigvalsh_pencil(a, b, upper) -> Tensor: the pencil's values alone, its standard form's without vectors.
template <typename T>
any_tensor do_eigvalsh_pencil(const numerical::tensor<T>& a, const numerical::tensor<T>& b, bool upper)
{
    const sb::scoped_gil_release            unlocked {releases_gil(a.data().size())};
    const numerical::detail::definite_pencil<T> pencil {lower_read(a, upper), lower_read(b, upper)};
    return any_tensor {real_tensor {numerical::symmetric_eigenvalues(pencil.reduced)}};
}

any_tensor eigvalsh_pencil(const any_tensor& a, const any_tensor& b, bool upper); // in eigen.cpp

template <typename T>
any_tensor do_eigvalsh(const numerical::tensor<T>& a, bool upper)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    return any_tensor {real_tensor {numerical::symmetric_eigenvalues(lower_read(a, upper))}};
}

// eigvalsh(a, upper) -> Tensor, as numpy.linalg.eigvalsh: the eigenvalues alone, real and ascending.
// _fft(a, n, axis, norm, inverse) -> Tensor: numpy.fft.fft (or ifft) of n points along axis, norm 0 backward, 1 ortho,
// 2 forward; float64 to complex128, float32 to complex64, complex as itself. The caller (numerical.fft) checks n and
// axis as NumPy does.
any_tensor fft_axis(const any_tensor& v, std::size_t n, std::size_t axis, int norm, bool inverse); // in fft.cpp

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
        throw dtype_not_taken("the operands share one dtype");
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

// The sparse matrices of numerical.sparse, by compressed rows.
PyObject* module_from_bytes(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_splu(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_splu_solve(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_krylov_basis(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_add(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_components(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_subtract(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_clear(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_combine(PyObject* self, PyObject* args); // in krylov.cpp
PyObject* module_krylov_turn(PyObject* self, PyObject* args); // in krylov.cpp

// ODEPACK's lsoda, a step at a time, its state in a capsule the solver alone holds.
PyObject* module_lsoda(PyObject* self, PyObject* args); // in integrate.cpp
PyObject* module_lsoda_step(PyObject* self, PyObject* args); // in integrate.cpp
PyObject* module_lsoda_interpolant(PyObject* self, PyObject* args); // in integrate.cpp
PyObject* module_spilu(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_dia_times(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_dia_product(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_from_dia(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_dia_from_csr(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_blocks(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_bsr_from_csr(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_from_bsr(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_bsr_times(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_solve_sparse_triangular(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_from_coo(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_from_arrays(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_transposed(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_times(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_product(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_combined(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_selected(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_sampled(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_extremes(PyObject* self, PyObject* args); // in sparse.cpp
PyObject* module_csr_dense(PyObject* self, PyObject* args); // in sparse.cpp

// The adaptive quadratures of scipy.integrate.quad (QUADPACK's qagse, qagie, qagpe): (result, abserr, neval, ier, last,
// alist, blist, rlist, elist, iord, pts, level, ndin).
using quadrature_tuple = std::tuple<double, double, int, int, int, std::vector<double>, std::vector<double>, std::vector<double>,
                                    std::vector<double>, std::vector<int>, std::vector<double>, std::vector<int>, std::vector<int>>;
quadrature_tuple quadrature_qagse(PyObject* f, double a, double b, PyObject* args, double epsabs, double epsrel, int limit,
                                  bool fused); // in integrate.cpp
quadrature_tuple quadrature_qagie(PyObject* f, double bound, int inf, PyObject* args, double epsabs, double epsrel, int limit,
                                  bool fused); // in integrate.cpp
quadrature_tuple quadrature_qagpe(PyObject* f, double a, double b, PyObject* points, PyObject* args, double epsabs, double epsrel,
                                  int limit, bool fused); // in integrate.cpp
quadrature_tuple quadrature_qawce(PyObject* f, double a, double b, double c, PyObject* args, double epsabs, double epsrel, int limit,
                                  bool fused); // in integrate.cpp
quadrature_tuple quadrature_qawse(PyObject* f, double a, double b, double alpha, double beta, int integr, PyObject* args, double epsabs,
                                  double epsrel, int limit, bool fused); // in integrate.cpp
// qawoe's (result, abserr, neval, ier, last, alist, blist, rlist, elist, iord, nnlog, momcom, chebmo) and qawfe's
// (result, abserr, neval, ier, lst, rslst, erlst, ierlst).
using oscillatory_tuple = std::tuple<double, double, int, int, int, std::vector<double>, std::vector<double>, std::vector<double>,
                                     std::vector<double>, std::vector<int>, std::vector<int>, int, std::vector<double>>;
using fourier_tuple     = std::tuple<double, double, int, int, int, std::vector<double>, std::vector<double>, std::vector<int>>;
oscillatory_tuple quadrature_qawoe(PyObject* f, double a, double b, double omega, int integr, PyObject* args, double epsabs, double epsrel,
                                   int limit, int maxp1, int icall, int momcom, PyObject* chebmo, bool fused); // in integrate.cpp
fourier_tuple     quadrature_qawfe(PyObject* f, double a, double omega, int integr, PyObject* args, double epsabs, int limlst, int limit,
                                   int maxp1, bool fused); // in integrate.cpp

// _fftshift(a, axes, inverse) -> Tensor: numpy.fft.fftshift (or ifftshift) along each of axes (from 0), in one copy.
PyObject* module_fftshift(PyObject* /*self*/, PyObject* args); // in fft.cpp

// _rfft(a, n, axis, norm, hermitian) -> Tensor: numpy.fft.rfft (or, hermitian, ihfft) of a real tensor along axis.
any_tensor rfft_axis(const any_tensor& v, std::size_t n, std::size_t axis, int norm, bool hermitian); // in fft.cpp

// _trig(a, sine, type, n, axis, norm, orthogonalize, inverse) -> Tensor: scipy.fft's dct, idct, dst or idst along axis
// (from 0), orthogonalize -1 for its default; a complex tensor's real and imaginary parts each transformed, as SciPy's.
any_tensor trig_axis(const any_tensor& v, bool sine, int type, std::size_t n, std::size_t axis, int norm, int orthogonalize, bool inverse); // in fft.cpp

// _irfft(a, n, axis, norm, hermitian) -> Tensor: numpy.fft.irfft (or, hermitian, hfft) of a complex tensor along axis.
any_tensor irfft_axis(const any_tensor& v, std::size_t n, std::size_t axis, int norm, bool hermitian); // in fft.cpp

any_tensor eigvalsh(const any_tensor& v, bool upper); // in eigen.cpp

template <typename T>
any_tensor do_pinv(const numerical::tensor<T>& a, numerical::rank_cutoff cutoff, bool hermitian)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    return any_tensor {numerical::tensor<T> {numerical::pinv(matrix_from(a), cutoff, hermitian)}};
}

// pinv(a, rtol, hermitian) -> Tensor, as numpy.linalg.pinv.
any_tensor pinv(const any_tensor& v, std::optional<double> rtol, bool hermitian); // in linalg.cpp

template <typename T>
any_tensor do_inverse(const numerical::tensor<T>& a)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    return any_tensor {numerical::tensor<T> {numerical::inverse(matrix_from(a))}};
}

// inverse(a) -> Tensor (the matrix inverse).
any_tensor inverse(const any_tensor& v); // in linalg.cpp

// qr_pivoted(a, complete) -> (Q, R, P), as scipy.linalg.qr(a, pivoting=True).
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> qr_pivoted(const any_tensor& a, bool complete); // in linalg.cpp

// ldl(a, lower, hermitian) -> (lu, d, perm, ignored), as scipy.linalg.ldl (ignored: a Hermitian diagonal's imaginary
// parts were set aside).
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>, bool> ldl(const any_tensor& a, bool lower, bool hermitian); // in linalg.cpp

// structured(c, r, kind) -> Tensor: toeplitz (kind 0), hankel (1) or circulant (2), as scipy.linalg's.
any_tensor structured(const any_tensor& c, const any_tensor& r, int kind); // in linalg.cpp

// _block_diag(blocks) -> Tensor, as scipy.linalg.block_diag (matrices of one dtype).
PyObject* module_block_diag(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// solve_banded(ab, b, lower, upper) -> Tensor and solveh_banded(ab, b, lower) -> Tensor, as scipy.linalg's.
any_tensor solve_banded(const any_tensor& ab, const any_tensor& b, std::size_t lower, std::size_t upper); // in linalg.cpp
any_tensor solveh_banded(const any_tensor& ab, const any_tensor& b, bool lower);                         // in linalg.cpp
any_tensor cholesky_banded(const any_tensor& ab, bool lower);                                             // in linalg.cpp
any_tensor cho_solve_banded(const any_tensor& cb, const any_tensor& b, bool lower);                       // in linalg.cpp

// solve_conditioned(a, b) -> (x, rcond), factor_condition(factor, a, kind, lower) -> rcond and
// solve_banded_conditioned(ab, b, lower, upper) -> (x, rcond): scipy.linalg.solve's solutions and reciprocal condition
// numbers (LAPACK's gecon, pocon, trcon, gbcon).
// eigh_subset(a, by_value, low, high, vectors, upper), eigh_pencil_subset(a, b, …) -> (values, vectors) and
// tridiagonal_vectors(d, e, w) -> v: some eigenpairs, as scipy.linalg.eigh(subset_by_index / subset_by_value) and
// eigh_tridiagonal(select) find them.
std::tuple<any_tensor, any_tensor> eigh_subset(const any_tensor& a, bool by_value, double low, double high, bool vectors, bool upper); // in eigen.cpp
std::tuple<any_tensor, any_tensor> eigh_pencil_subset(const any_tensor& a, const any_tensor& b, bool by_value, double low, double high, bool vectors,
                                                      bool upper);                                                               // in eigen.cpp
any_tensor                         tridiagonal_vectors(const any_tensor& d, const any_tensor& e, const any_tensor& w);           // in eigen.cpp

std::tuple<any_tensor, double> solve_conditioned(const any_tensor& a, const any_tensor& b);                                       // in linalg.cpp
double                         factor_condition(const any_tensor& factor, const any_tensor& a, int kind, bool lower);             // in linalg.cpp
std::tuple<any_tensor, double> solve_banded_conditioned(const any_tensor& ab, const any_tensor& b, std::size_t lower, std::size_t upper); // in linalg.cpp

// hessenberg(a, calc_q) -> (H, Q), matrix_balance(a, permute, scale) -> (B, scaling, permutation),
// tridiagonal_eigen(d, e, vectors) -> (w, v) and rsf2csf(T, Z) -> (T, Z), as scipy.linalg's.
std::tuple<any_tensor, any_tensor> hessenberg(const any_tensor& a, bool calc_q);                                                 // in linalg.cpp
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> matrix_balance(const any_tensor& a, bool permute, bool scale);       // in linalg.cpp
std::tuple<any_tensor, any_tensor> tridiagonal_eigen(const any_tensor& d, const any_tensor& e, bool vectors);                    // in linalg.cpp
// band_tridiagonal(lower, basis) -> (d, e, w): a symmetric or Hermitian band's real tridiagonal form and its basis.
std::tuple<any_tensor, any_tensor, any_tensor> band_tridiagonal(const any_tensor& lower, bool basis); // in linalg.cpp
// tridiagonal_select(d, e, by_value, a, b) -> w, the selected eigenvalues alone (indices a … b, or values in (a, b]).
any_tensor tridiagonal_select(const any_tensor& d, const any_tensor& e, bool by_value, double a, double b); // in linalg.cpp
std::tuple<any_tensor, any_tensor> rsf2csf(const any_tensor& t, const any_tensor& z);                                            // in linalg.cpp

// qz(a, b, complex_output, select) -> (S, T, alpha, beta, Q, Z), as scipy.linalg.qz and ordqz.
std::tuple<any_tensor, any_tensor, any_tensor, any_tensor, any_tensor, any_tensor> qz(const any_tensor& a, const any_tensor& b, bool complex_output,
                                                                                      PyObject* select); // in eigen.cpp
any_tensor solve_toeplitz(const any_tensor& c, const any_tensor& r, const any_tensor& b);              // in linalg.cpp
any_tensor solve_circulant(const any_tensor& c, const any_tensor& b, bool least_squares, double tol);     // in linalg.cpp
any_tensor ppoly_call(const any_tensor& c, const any_tensor& x, const any_tensor& points, int nu, int extrapolate, bool fused); // in interpolate.cpp
any_tensor ppoly_derivative(const any_tensor& c, const any_tensor& x, int nu, bool fused);                                       // in interpolate.cpp
any_tensor ppoly_integrate(const any_tensor& c, const any_tensor& x, double a, double b, int extrapolate, bool fused);            // in interpolate.cpp
any_tensor cubic_hermite(const any_tensor& x, const any_tensor& y, const any_tensor& dydx);                              // in interpolate.cpp
any_tensor cubic_spline(const any_tensor& x, const any_tensor& y, int start, const any_tensor& start_value, int end,
                        const any_tensor& end_value);                                                                   // in interpolate.cpp
any_tensor pchip(const any_tensor& x, const any_tensor& y);                                                             // in interpolate.cpp
any_tensor akima(const any_tensor& x, const any_tensor& y, bool modified);                                              // in interpolate.cpp
any_tensor bspline_call(const any_tensor& t, const any_tensor& c, int k, const any_tensor& points, int nu, int extrapolate, bool fused); // in interpolate.cpp
any_tensor bspline_derivative(const any_tensor& t, const any_tensor& c, int k, int nu);                                                   // in interpolate.cpp
any_tensor bspline_integrate(const any_tensor& t, const any_tensor& c, int k, double a, double b, int extrapolate, bool fused);           // in interpolate.cpp
any_tensor bspline_insert(const any_tensor& t, const any_tensor& c, int k, double x, bool periodic, bool knots);                          // in interpolate.cpp
any_tensor bspline_piecewise(const any_tensor& t, const any_tensor& c, int k, bool fused);                                                // in interpolate.cpp
any_tensor bspline_of(const any_tensor& c, const any_tensor& x, const any_tensor& t);                                                     // in interpolate.cpp
any_tensor bspline_basis(const any_tensor& t, int k, const any_tensor& points, bool extrapolate, bool fused);                                         // in interpolate.cpp
any_tensor spline_knots(const any_tensor& x, int k, int kind);                                                                            // in interpolate.cpp
any_tensor spline_interpolate(const any_tensor& x, const any_tensor& y, const any_tensor& t, int k, const any_tensor& left, const any_tensor& left_values,
                              const any_tensor& right, const any_tensor& right_values);                                                   // in interpolate.cpp
any_tensor spline_periodic(const any_tensor& x, const any_tensor& y, int k);                                                              // in interpolate.cpp
any_tensor spline_least_squares(const any_tensor& x, const any_tensor& y, const any_tensor& t, int k, const any_tensor& w, bool normal);  // in interpolate.cpp
any_tensor spline_smoothing(const any_tensor& x, const any_tensor& y, const any_tensor& w, double lam);                                   // in interpolate.cpp

// expm(a) -> Tensor, as scipy.linalg.expm (a stack's matrices each).
any_tensor expm(const any_tensor& v); // in linalg.cpp
// expm_multiply(a, b, t) -> Tensor: e^{tA} B without e^{tA} (numerical::expm_multiply).
any_tensor expm_multiply(const any_tensor& a, const any_tensor& b, double t); // in linalg.cpp

// expm_frechet(a, e, block) -> (expm(a), L(a, e)) and expm_cond(a) -> float, as scipy.linalg's.
std::tuple<any_tensor, any_tensor> expm_frechet(const any_tensor& a, const any_tensor& e, bool block); // in linalg.cpp
double                             expm_cond(const any_tensor& a);                                     // in linalg.cpp

// funm_call(a, evaluate) -> (F, err), as scipy.linalg.funm: f by the Python callable `evaluate`, as often as asked.
std::tuple<any_tensor, double> funm_call(const any_tensor& a, PyObject* evaluate); // in linalg.cpp

// logm(a) -> (F, err, exactly_singular, nearly_singular), as scipy.linalg.logm of one matrix.
std::tuple<any_tensor, double, bool, bool> logm(const any_tensor& a); // in linalg.cpp

// fractional_matrix_power(a, p) -> Tensor, as scipy.linalg.fractional_matrix_power.
any_tensor fractional_matrix_power(const any_tensor& a, double p); // in linalg.cpp

// sqrtm(a) -> Tensor, as scipy.linalg.sqrtm (real where every matrix has a real principal root, else complex).
any_tensor sqrtm(const any_tensor& v); // in linalg.cpp

// solve_sylvester(a, b, q) -> Tensor, as scipy.linalg.solve_sylvester (A X + X B = Q).
any_tensor solve_sylvester(const any_tensor& a, const any_tensor& b, const any_tensor& q); // in linalg.cpp
// solve_continuous_lyapunov(a, q) -> Tensor, as scipy.linalg.solve_continuous_lyapunov (A X + X Aᴴ = Q).
any_tensor solve_continuous_lyapunov(const any_tensor& a, const any_tensor& q); // in linalg.cpp

// riccati(a, b, q, r, e, s, flags) -> Tensor, as scipy.linalg.solve_continuous_are or solve_discrete_are (flags: 1
// discrete, 2 with e, 4 with s, 8 balanced).
any_tensor riccati(const any_tensor& a, const any_tensor& b, const any_tensor& q, const any_tensor& r, const any_tensor& e,
                   const any_tensor& s, std::size_t flags); // in linalg.cpp

// The least-squares solution with what numpy.linalg.lstsq returns beside it: x (rank-1 for a rank-1 b), the residual
// sums of squares (empty unless a is tall and of full column rank), the rank and the singular values.
using lstsq_result = std::tuple<any_tensor, any_tensor, std::size_t, any_tensor>;

template <typename T>
lstsq_result do_lstsq(const numerical::tensor<T>& a, const numerical::tensor<T>& b, numerical::rank_cutoff cutoff)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    const bool                   column {b.shape().size() == 1};
    const numerical::matrix<T>   rhs {column ? numerical::matrix<T> {b.shape()[0], 1, b.data()} : matrix_from(b)};
    numerical::least_squares_solution<T> found {numerical::least_squares(matrix_from(a), rhs, cutoff)};
    const auto as_tensor_of = [](const numerical::vector<double>& values) {
        return any_tensor {real_tensor {{values.size()}, numerical::buffer<double>(values.begin(), values.end())}};
    };
    numerical::tensor<T> x {std::move(found.solution)};
    if (column) {
        x = numerical::tensor<T> {{x.shape()[0]}, x.data()};
    }
    return {any_tensor {std::move(x)}, as_tensor_of(found.residuals), found.rank, as_tensor_of(found.singular_values)};
}

// lstsq(a, b, rtol) -> (x, residuals, rank, s), as numpy.linalg.lstsq (SVD; a rank-2; b rank-1, or rank-2 with one
// right-hand side per column).
lstsq_result lstsq(const any_tensor& a, const any_tensor& b, std::optional<double> rtol); // in linalg.cpp

// The Cholesky factor, `a` the copy of A the reduction reads (lower_read): L, or U = Lᴴ for NumPy's UPLO="U".
template <typename T>
any_tensor cholesky_copied(numerical::matrix<T> a, bool upper)
{
    numerical::matrix<T> lower {numerical::cholesky_decomposition<T> {std::move(a)}.lower()};
    return any_tensor {numerical::tensor<T> {upper ? numerical::detail::adjoint(lower) : std::move(lower)}};
}

template <typename T>
any_tensor do_cholesky(const numerical::tensor<T>& a, bool upper)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size())};
    return cholesky_copied(lower_read(a, upper), upper);
}

// cholesky(a, upper) -> Tensor: the lower factor L of A = L Lᴴ, or with upper the factor U of A = Uᴴ U, from A's upper
// triangle, as numpy.linalg.cholesky(a, upper=True).
any_tensor cholesky(const any_tensor& v, bool upper); // in linalg.cpp

// The triangular operation of SciPy's `trans`: 0 as A lies, 1 transposed, 2 conjugate-transposed.
inline numerical::triangular_op triangular_op_of(int trans)
{
    if (trans < 0 || trans > 2) {
        throw std::invalid_argument("trans must be 0, 1 or 2 ('N', 'T' or 'C')");
    }
    return trans == 0 ? numerical::triangular_op::none : (trans == 1 ? numerical::triangular_op::transpose : numerical::triangular_op::adjoint);
}

// op(A) X = B for the triangle of `a` (a's dtype `b`'s), B a vector or a matrix: numerical::solve_triangular.
template <typename T>
any_tensor do_solve_triangular(const numerical::tensor<T>& a, const numerical::tensor<T>& b, bool lower, numerical::triangular_op op, bool unit)
{
    const sb::scoped_gil_release unlocked {releases_gil(a.data().size() + b.data().size())};
    const std::size_t            n {a.shape()[0]};
    if (b.shape()[0] != n) {
        throw numerical::dimension_error("solve_triangular: right-hand side row count differs from the matrix");
    }
    const std::size_t    k {b.shape().size() == 1 ? 1 : b.shape()[1]};
    numerical::buffer<T> x(b.data().begin(), b.data().end());
    numerical::detail::solve_triangular_in_place(a.data().data(), n, lower, op, unit, x.data(), k); // a read where it lies
    return any_tensor {numerical::tensor<T> {b.shape(), std::move(x)}};
}

// solve_triangular(a, b, lower, trans, unit) -> Tensor, as scipy.linalg.solve_triangular: a square, b a vector or a
// matrix of a's dtype; single precision solved in double and rounded, as the other solves.
any_tensor solve_triangular(const any_tensor& a, const any_tensor& b, bool lower, int trans, bool unit); // in linalg.cpp

// lu_factor(a) -> (lu, piv), as scipy.linalg.lu_factor: L (its unit diagonal not stored) and U in one matrix, and
// LAPACK's interchanges, row i swapped with row piv[i] in turn, from the factorisation's permutation (row i of P A is
// row pivots[i] of A). A singular matrix factorises (a zero on U's diagonal), as SciPy's.
template <typename T>
std::tuple<any_tensor, std::vector<std::size_t>> do_lu_factor(const numerical::tensor<T>& a)
{
    const sb::scoped_gil_release           unlocked {releases_gil(a.data().size())};
    const numerical::lu_decomposition<T>   lu {matrix_from(a)};
    const std::vector<std::size_t>&        pivots {lu.pivots()};
    const std::size_t                      n {pivots.size()};
    std::vector<std::size_t>               at(n);    // the original row at each position, as the swaps leave them
    std::vector<std::size_t>               where(n); // the position of each original row
    std::vector<std::size_t>               swaps(n);
    for (std::size_t i {0}; i < n; ++i) {
        at[i]    = i;
        where[i] = i;
    }
    for (std::size_t i {0}; i < n; ++i) {
        const std::size_t j {where[pivots[i]]};
        swaps[i] = j;
        std::swap(at[i], at[j]);
        where[at[i]] = i;
        where[at[j]] = j;
    }
    return {any_tensor {numerical::tensor<T> {lu.factors()}}, swaps};
}

std::tuple<any_tensor, std::vector<std::size_t>> lu_factor(const any_tensor& a); // in linalg.cpp

// lu_full(a) -> (rows, L, U), numerical::lu_factors of an m × n matrix, as scipy.linalg.lu needs it.
std::tuple<std::vector<std::size_t>, any_tensor, any_tensor> lu_full(const any_tensor& a); // in linalg.cpp

// The rows of `x` (n × k, row-major) swapped as LAPACK's interchanges say, row i with row swaps[i], in turn from the
// first, or from the last where `backward`.
template <typename T>
void interchanged(numerical::buffer<T>& x, std::size_t k, const std::vector<std::size_t>& swaps, bool backward)
{
    const std::size_t n {swaps.size()};
    for (std::size_t step {0}; step < n; ++step) {
        const std::size_t i {backward ? n - 1 - step : step};
        if (swaps[i] != i) {
            std::swap_ranges(x.begin() + static_cast<std::ptrdiff_t>(i * k), x.begin() + static_cast<std::ptrdiff_t>((i + 1) * k),
                             x.begin() + static_cast<std::ptrdiff_t>(swaps[i] * k));
        }
    }
}

// lu_solve on the factor `factors` (n × n, row-major, n the interchanges') and the right-hand sides `b` (of `shape`,
// its rows n), both read where they lie: b copied once, into the answer the two solves overwrite.
template <typename T>
any_tensor lu_solved(const T* factors, const std::vector<std::size_t>& swaps, const T* b, const std::vector<std::size_t>& shape, numerical::triangular_op op)
{
    const std::size_t            n {swaps.size()};
    const std::size_t            k {shape.size() == 1 ? 1 : shape[1]};
    numerical::buffer<T>         x(b, b + (n * k));
    const sb::scoped_gil_release unlocked {releases_gil((n * n) + (n * k))};
    // L's strict lower triangle and U's upper one are the whole factor: checked once, in one vectorised pass, with b;
    // an overflow between the two solves is the result's, as in a solve.
    if (!numerical::detail::elements_finite(factors, n * n)) {
        throw numerical::non_finite_error("lu_solve: the factor holds an infinite or NaN entry");
    }
    if (!numerical::detail::elements_finite(x.data(), x.size())) {
        throw numerical::non_finite_error("lu_solve: the right-hand side holds an infinite or NaN entry");
    }
    if (op == numerical::triangular_op::none) { // P A = L U: x = U⁻¹ L⁻¹ P b
        interchanged(x, k, swaps, false);
        numerical::detail::solve_finite_triangular_in_place(factors, n, true, op, true, x.data(), k);
        numerical::detail::solve_finite_triangular_in_place(factors, n, false, op, false, x.data(), k);
    }
    else { // Aᵀ = Uᵀ Lᵀ P: x = Pᵀ L⁻ᵀ U⁻ᵀ b (conjugated for the adjoint)
        numerical::detail::solve_finite_triangular_in_place(factors, n, false, op, false, x.data(), k);
        numerical::detail::solve_finite_triangular_in_place(factors, n, true, op, true, x.data(), k);
        interchanged(x, k, swaps, true);
    }
    return any_tensor {numerical::tensor<T> {shape, std::move(x)}};
}

// cho_solve on the factor `factor` (n × n, row-major: L in its lower triangle where `lower`, else U in its upper one,
// the other triangle never read) and the right-hand sides `b` (of `shape`, its rows n), both read where they lie: b
// copied once, the triangle and b checked once, as the first of the two solves checks them; an overflow between the
// two solves is the result's, as in lu_solved.
template <typename T>
any_tensor cho_solved(const T* factor, bool lower, const T* b, const std::vector<std::size_t>& shape)
{
    const std::size_t            n {shape[0]};
    const std::size_t            k {shape.size() == 1 ? 1 : shape[1]};
    numerical::buffer<T>         x(b, b + (n * k));
    const sb::scoped_gil_release unlocked {releases_gil((n * n) + (n * k))};
    constexpr auto               none {numerical::triangular_op::none};
    constexpr auto               adjoint {numerical::triangular_op::adjoint};
    numerical::detail::require_finite_triangle(factor, n, lower, x.data(), x.size());
    numerical::detail::solve_finite_triangular_in_place(factor, n, lower, lower ? none : adjoint, false, x.data(), k); // L y = b, Uᴴ y = b
    numerical::detail::solve_finite_triangular_in_place(factor, n, lower, lower ? adjoint : none, false, x.data(), k); // Lᴴ x = y, U x = y
    return any_tensor {numerical::tensor<T> {shape, std::move(x)}};
}

// lu_solve(lu, piv, b, trans) -> Tensor, as scipy.linalg.lu_solve((lu, piv), b, trans): `piv` a sequence of LAPACK's
// interchanges (lu_factor's), each in [0, n); a zero on U's diagonal raises, where SciPy's divides by it.
any_tensor lu_solve(const any_tensor& lu, PyObject* piv, const any_tensor& b, int trans); // in linalg.cpp

// An eigen_method, svd_method or qr_mode by its enumerator's name.
template <typename Method>
Method method_named(std::string_view name, std::initializer_list<std::pair<std::string_view, Method>> methods)
{
    for (const auto& [known, method] : methods) {
        if (name == known) {
            return method;
        }
    }
    throw std::invalid_argument("unknown method '" + std::string {name} + "'");
}

template <typename T>
std::tuple<any_tensor, any_tensor> do_qr(const numerical::tensor<T>& a, numerical::qr_mode mode)
{
    const sb::scoped_gil_release         unlocked {releases_gil(a.data().size())};
    numerical::qr_decomposition<T> factored {matrix_from(a), mode};
    return {any_tensor {numerical::tensor<T> {std::move(factored).q()}}, any_tensor {numerical::tensor<T> {std::move(factored).r()}}};
}

// qr(a, mode) -> (Q, R), mode "reduced" or "complete", through the tuple-caster.
std::tuple<any_tensor, any_tensor> qr(const any_tensor& v, const std::string& name); // in linalg.cpp


// qr_r(a) -> R, k×n, qr's R to the bit with Q never formed (numpy.linalg.qr's mode "r").
any_tensor qr_r(const any_tensor& v); // in linalg.cpp

// eigh(a, method, upper) -> (eigenvalues, eigenvectors) for a real symmetric or a complex Hermitian matrix: the values
// are real; its lower triangle is read, or its upper one.
std::tuple<any_tensor, any_tensor> eigh(const any_tensor& v, const std::string& name, bool upper); // in eigen.cpp

// schur(a, complex_output) -> (T, Z), as scipy.linalg.schur: A = Z T Zᴴ, T quasi-triangular for a real matrix
// (complex_output: the complex Schur form of it, T triangular), triangular for a complex one.
template <typename T>
std::tuple<any_tensor, any_tensor> do_schur(numerical::matrix<T>&& a)
{
    numerical::schur_decomposition<T> s {std::move(a)};
    numerical::matrix<T>              z {std::move(s).z()};
    return {any_tensor {numerical::tensor<T> {std::move(s).t()}}, any_tensor {numerical::tensor<T> {std::move(z)}}};
}

std::tuple<any_tensor, any_tensor> schur(const any_tensor& v, bool complex_output); // in eigen.cpp

// schur_sorted(a, complex_output, kind, callback) -> (T, Z, sdim): schur with the eigenvalues SciPy's sort selects (kind
// 0 to 3 "lhp", "rhp", "iuc", "ouc", 4 the callable) moved to the leading block, as LAPACK's gees.
std::tuple<any_tensor, any_tensor, std::size_t> schur_sorted(const any_tensor& v, bool complex_output, int kind, PyObject* callback); // in eigen.cpp

// eigh_pencil(a, b, method, upper) -> (values, vectors): A x = λ B x, B positive definite, the vectors B-orthonormal.
std::tuple<any_tensor, any_tensor> eigh_pencil(const any_tensor& a, const any_tensor& b, const std::string& name, bool upper); // in eigen.cpp

template <typename T>
std::tuple<any_tensor, any_tensor, any_tensor> do_svd(const numerical::tensor<T>& a, numerical::svd_method method, bool full)
{
    const sb::scoped_gil_release          unlocked {releases_gil(a.data().size())};
    numerical::svd_decomposition<T>       decomposition {matrix_from(a), method, full};
    return {any_tensor {numerical::tensor<T> {std::move(decomposition).u()}},
            any_tensor {real_tensor {decomposition.singular_values()}},
            any_tensor {numerical::tensor<T> {decomposition.vh()}}};
}

// svd(a, method, full) -> (U, singular_values, Vh) for an m×n matrix, as numpy.linalg.svd(a, full_matrices=full).
std::tuple<any_tensor, any_tensor, any_tensor> svd(const any_tensor& v, const std::string& name, bool full); // in eigen.cpp

// _singular_values(a) -> Tensor: the singular values alone, descending, as numpy.linalg.svd(a, compute_uv=False).
any_tensor singular_values(const any_tensor& v); // in eigen.cpp

// The `ord` norm of the magnitudes `values` (all finite or not), as numpy.linalg.vector_norm: 2 and every p > 0 at
// the scale of the largest (a plain sum of squares overflows past 1e154, NumPy's to infinity), p < 0 at the smallest's;
// inf the largest, -inf the smallest, 0 how many are not zero (a NaN counted: it is not zero). A NaN makes every
// other order NaN.
inline double norm_of(const std::vector<double>& values, double ord)
{
    if (values.empty()) { // NumPy's: a sum of no terms, 0, to the power 1 / ord: infinite for a negative order
        return ord < 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
    }
    if (ord == 0.0) { // how many are not zero, a NaN among them (it is not zero), as NumPy's count
        return static_cast<double>(std::count_if(values.begin(), values.end(), [](double value) { return value != 0.0; }));
    }
    double largest {0.0};
    double smallest {std::numeric_limits<double>::infinity()};
    for (const double value : values) {
        if (std::isnan(value)) {
            return value;
        }
        largest  = std::max(largest, value);
        smallest = std::min(smallest, value);
    }
    if (std::isinf(ord)) {
        return ord > 0 ? largest : smallest;
    }
    if (ord == 1.0) { // the plain sum: its partial sums grow to the answer, so none overflows where it is finite
        double sum {0.0};
        for (const double value : values) {
            sum += value;
        }
        return sum;
    }
    const double scale {ord > 0 ? largest : smallest};
    if (scale == 0.0 || std::isinf(scale)) {
        return scale; // a zero (or infinite) largest for p > 0, a zero (or infinite) smallest for p < 0
    }
    double sum {0.0};
    for (const double value : values) {
        const double ratio {value / scale};
        sum += ord == 2.0 ? ratio * ratio : numerical::detail::libm::pow(ratio, ord);
    }
    return scale * (ord == 2.0 ? std::sqrt(sum) : numerical::detail::libm::pow(sum, 1.0 / ord));
}

// The parts whose squares plain_two_norm sums as one block: fixed, so the sum does not depend on the threads; as many
// as a chunk of numerical::detail::chunked_dot, whose weight among the threads they take.
constexpr std::size_t norm_block {numerical::detail::dot_chunk};

// `sum + value²`: on x86-64 the square a statement of its own, so never fused (-ffp-contract=on contracts within an
// expression), as avx2_block_squares rounds it whatever the build's target; elsewhere one expression, which arm64 fuses.
inline void add_square(double& sum, double value)
{
#ifdef NUMERICAL_X86_COMPILED
    const double square {value * value};
    sum += square;
#else
    sum += value * value;
#endif
}

// The sum of the squares of `n` parts from `parts`, in double: each one's square added to the sum of its index modulo
// 8 among the whole groups of 8, those eight summed as a tree, then the tail's squares in order.
template <typename R>
double block_squares(const R* parts, std::size_t n)
{
    std::array<double, 8> partial {};
    std::size_t           i {0};
    for (; i + partial.size() <= n; i += partial.size()) {
        for (std::size_t j = 0; j < partial.size(); ++j) {
            add_square(partial[j], static_cast<double>(parts[i + j]));
        }
    }
    double sum {((partial[0] + partial[1]) + (partial[2] + partial[3])) + ((partial[4] + partial[5]) + (partial[6] + partial[7]))};
    for (; i < n; ++i) {
        add_square(sum, static_cast<double>(parts[i]));
    }
    return sum;
}

#ifdef NUMERICAL_X86_COMPILED
// block_squares on the AVX2 units (the AVX-512 path's too): the same eight partial sums, two registers of four, each
// square its own product then added (the baseline that block_squares is built for fuses nothing), the same tree and
// tail, so its bits, at the vectors' width; a float part widened to double first, as there.
template <typename R>
NUMERICAL_TARGET("avx2") double avx2_block_squares(const R* parts, std::size_t n)
{
    __m256d     low {_mm256_setzero_pd()};
    __m256d     high {_mm256_setzero_pd()};
    std::size_t i {0};
    for (; i + 8 <= n; i += 8) {
        __m256d first;
        __m256d second;
        if constexpr (std::is_same_v<R, float>) {
            first  = _mm256_cvtps_pd(_mm_loadu_ps(parts + i));
            second = _mm256_cvtps_pd(_mm_loadu_ps(parts + i + 4));
        }
        else {
            first  = _mm256_loadu_pd(parts + i);
            second = _mm256_loadu_pd(parts + i + 4);
        }
        low  = _mm256_add_pd(low, _mm256_mul_pd(first, first));
        high = _mm256_add_pd(high, _mm256_mul_pd(second, second));
    }
    alignas(32) std::array<double, 8> partial {};
    _mm256_store_pd(partial.data(), low);
    _mm256_store_pd(partial.data() + 4, high);
    double sum {((partial[0] + partial[1]) + (partial[2] + partial[3])) + ((partial[4] + partial[5]) + (partial[6] + partial[7]))};
    for (; i < n; ++i) {
        add_square(sum, static_cast<double>(parts[i]));
    }
    _mm256_zeroupper(); // the upper halves cleared: code past the kernel may be SSE alone
    return sum;
}
#endif

// block_squares on the vector units the processor has: AVX2's on x86-64 where it runs, the same bits.
template <typename R>
double fast_block_squares(const R* parts, std::size_t n)
{
#ifdef NUMERICAL_X86_COMPILED
    const numerical::gemm_path path {numerical::detail::gemm_path_current()};
    if (path == numerical::gemm_path::avx2 || path == numerical::gemm_path::avx512) {
        return avx2_block_squares(parts, n);
    }
#endif
    return block_squares(parts, n);
}

// The 2-norm from a sum of squares where it neither overflowed nor lost its digits below 2^-900 (a NaN fails the
// first test); no answer elsewhere.
inline std::optional<double> root_of_squares(double sum)
{
    if (!(sum >= 0x1p-900) || std::isinf(sum)) {
        return std::nullopt;
    }
    return std::sqrt(sum);
}

// The 2-norm of `count` elements from `x` as the square root of their squares' sum, in double, in one pass: blocks of
// norm_block parts in parallel, each by block_squares, their sums added in the blocks' order. Where that sum lies
// between 2^-900 and the largest double, no square overflowed and those lost below the smallest double weigh nothing
// beside it. Elsewhere (a NaN, an infinity, a sum past either bound), no answer: norm_of's scaled one decides. A
// complex element's square is its parts' squares, the parts read as the array of two the standard lays out.
template <typename T>
std::optional<double> plain_two_norm(const T* x, std::size_t count)
{
    using R = real_of_t<T>;
    const auto*       parts {reinterpret_cast<const R*>(x)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the layout above
    const std::size_t n {count * (sizeof(T) / sizeof(R))};
    const std::size_t blocks {(n + norm_block - 1) / norm_block};
    if (blocks <= 1) {
        return root_of_squares(fast_block_squares(parts, n));
    }
    std::vector<double> sums(blocks);
    numerical::detail::parallel_for(blocks, numerical::detail::dot_chunk_weight(blocks), [&](std::size_t b) {
        const std::size_t first {b * norm_block};
        sums[b] = fast_block_squares(parts + first, std::min(norm_block, n - first));
    });
    double sum {0.0};
    for (const double block : sums) {
        sum += block;
    }
    return root_of_squares(sum);
}

// plain_two_norm of a `rows` × `cols` matrix whose elements lie column-major (`x` its first column, `rows` long), its
// elements taken row by row as its C-ordered copy lies, so its bits: eight rows at a time copied row-major into a band
// (each column's eight elements together where they lie), a band starting at a multiple of eight parts, so a block's
// boundary (a multiple of norm_block) between two groups of 8; each square added to the sum of its index modulo 8
// among its block's whole groups of 8, a full block's sum taken at its end, and the last block's tail after its
// groups' sum.
template <typename T>
std::optional<double> plain_two_norm_columns(const T* x, std::size_t rows, std::size_t cols)
{
    using R = real_of_t<T>;
    constexpr std::size_t per {sizeof(T) / sizeof(R)};
    constexpr std::size_t band_rows {8};
    const auto*           parts {reinterpret_cast<const R*>(x)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): plain_two_norm's layout
    std::array<double, 8> partial {};
    std::vector<R>        band(band_rows * cols * per);
    double                sum {0.0};
    std::size_t           in_block {0}; // the parts of the current block already summed
    for (std::size_t r0 {0}; r0 < rows; r0 += band_rows) {
        const std::size_t height {std::min(band_rows, rows - r0)};
        for (std::size_t c {0}; c < cols; ++c) {
            const R* const column {parts + (((c * rows) + r0) * per)};
            for (std::size_t i {0}; i < height; ++i) {
                for (std::size_t q {0}; q < per; ++q) {
                    band[(((i * cols) + c) * per) + q] = column[(i * per) + q];
                }
            }
        }
        const std::size_t length {height * cols * per};
        std::size_t       k {0};
        while (k + partial.size() <= length) {
            const std::size_t take {std::min(norm_block - in_block, ((length - k) / partial.size()) * partial.size())};
            for (const std::size_t end {k + take}; k < end; k += partial.size()) {
                for (std::size_t j = 0; j < partial.size(); ++j) {
                    add_square(partial[j], static_cast<double>(band[k + j]));
                }
            }
            in_block += take;
            if (in_block == norm_block) { // a full block: its sum, and the next block's from zero
                sum      += ((partial[0] + partial[1]) + (partial[2] + partial[3])) + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
                partial   = {};
                in_block  = 0;
            }
        }
        if (r0 + height == rows && (in_block > 0 || k < length)) { // the last block: its groups' sum, then its tail
            double last {((partial[0] + partial[1]) + (partial[2] + partial[3])) + ((partial[4] + partial[5]) + (partial[6] + partial[7]))};
            for (; k < length; ++k) {
                add_square(last, static_cast<double>(band[k]));
            }
            sum += last;
        }
    }
    return root_of_squares(sum);
}

// _vector_norm(x, ord, axes, keepdims) -> Tensor or number: the ord norm over the axes `axes` (distinct, non-negative)
// of every other position, as numpy.linalg.vector_norm; real, of x's precision; a number when every axis goes and
// keepdims is false.
PyObject* module_vector_norm(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// The singular value decomposition of the real symmetric or complex Hermitian matrix `v` (its lower triangle read)
// through its eigendecomposition, as numpy.linalg.svd(a, hermitian=True): the magnitudes of the eigenvalues
// descending (ties in the reverse of their ascending order), U their vectors, Vh = (U · sign(λ))ᴴ.
inline std::tuple<any_tensor, any_tensor, any_tensor> svd_hermitian(const any_tensor& v)
{
    const auto [values, vectors] {eigh(v, "divide_and_conquer", false)};
    return visit_numeric([&](const auto& vt) -> std::tuple<any_tensor, any_tensor, any_tensor> {
        using tensor_type = std::decay_t<decltype(vt)>;
        using T           = element_of_t<tensor_type>;
        using R           = real_of_t<T>;
        const auto&       w {std::get<numerical::tensor<R>>(values)};
        const std::size_t n {w.size()};
        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; ++i) {
            order[i] = n - 1 - i;
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
            return numerical::detail::libm::abs(w.data()[x]) > numerical::detail::libm::abs(w.data()[y]);
        });
        numerical::buffer<R> s(n);
        numerical::buffer<R> sign(n);
        for (std::size_t c = 0; c < n; ++c) {
            const R value {w.data()[order[c]]};
            s[c]    = numerical::detail::libm::abs(value);
            sign[c] = value < R {0} ? R {-1} : R {1};
        }
        numerical::buffer<T> u(n * n);
        numerical::buffer<T> vh(n * n);
        // U's rows read V's in the cache, by rows on the threads; Vh, U's columns times their signs and conjugated as
        // rows, by tiles on the threads.
        constexpr std::size_t tile {32};
        numerical::detail::parallel_for(n, numerical::detail::memory_element_weight * n, [&](std::size_t r) {
            for (std::size_t c = 0; c < n; ++c) {
                u[(r * n) + c] = vt.data()[(r * n) + order[c]];
            }
        });
        numerical::detail::parallel_for((n + tile - 1) / tile, numerical::detail::memory_element_weight * tile * n, [&](std::size_t block) {
            const std::size_t c0 {block * tile};
            const std::size_t c1 {std::min(n, c0 + tile)};
            for (std::size_t r0 = 0; r0 < n; r0 += tile) {
                for (std::size_t c = c0; c < c1; ++c) {
                    for (std::size_t r = r0; r < std::min(n, r0 + tile); ++r) {
                        vh[(c * n) + r] = numerical::detail::conj_of(vt.data()[(r * n) + order[c]]) * sign[c];
                    }
                }
            }
        });
        return {tensor_type {{n, n}, std::move(u)}, numerical::tensor<R> {{n}, std::move(s)}, tensor_type {{n, n}, std::move(vh)}};
    }, vectors);
}

// _svd_hermitian(a) -> (U, S, Vh): svd_hermitian of a matrix or of every matrix of a stack.
std::tuple<any_tensor, any_tensor, any_tensor> svd_hermitian_of(const any_tensor& v); // in eigen.cpp

template <typename T>
std::tuple<any_tensor, any_tensor> do_eig(const numerical::tensor<T>& a, bool vectors)
{
    const sb::scoped_gil_release            unlocked {releases_gil(a.data().size())};
    numerical::eigen_decomposition<T>       decomposition {matrix_from(a), vectors};
    return {any_tensor {cplx_tensor {decomposition.values()}},
            any_tensor {vectors ? cplx_tensor {std::move(decomposition).vectors()} : cplx_tensor {{0}, {}}}};
}

// The eigenvalues (and, with `vectors`, the eigenvectors) of the square matrix, or of every matrix of the stack, `v`,
// complex, in double precision.
inline std::tuple<any_tensor, any_tensor> eig_complex(const any_tensor& v, bool vectors)
{
    if (shape_of(v).size() > 2) {
        return over_stack<std::tuple<any_tensor, any_tensor>>(v, [&](const any_tensor& m) { return eig_complex(m, vectors); });
    }
    if (is_complex(v)) {
        return do_eig<std::complex<double>>(std::get<cplx_tensor>(v), vectors);
    }
    return do_eig<double>(std::get<real_tensor>(v), vectors);
}

// eig_of(a, vectors): numpy.linalg.eig's answers (eigvals' alone without `vectors`), complex as NumPy 2.5's whatever
// the eigenvalues, in the input's precision.
inline std::tuple<any_tensor, any_tensor> eig_of(const any_tensor& v, bool vectors)
{
    if (shape_of(v).size() < 2 || shape_of(v).back() != shape_of(v)[shape_of(v).size() - 2]) {
        throw std::runtime_error("eig expects a square matrix or a stack of them");
    }
    if (is_single(v)) {
        return narrowed(eig_complex(widened(v), vectors));
    }
    return eig_complex(v, vectors); // moved out: a const result would be copied, its n × n vectors with it
}

// _eig(a) -> (w, v), as numpy.linalg.eig.
std::tuple<any_tensor, any_tensor> eig(const any_tensor& v); // in eigen.cpp

// _eigvals(a) -> w, as numpy.linalg.eigvals.
any_tensor eigvals(const any_tensor& v); // in eigen.cpp

// _eig_left(a) -> (w, vl, vr) and _geneig(a, b, left, right) -> (alpha, beta, vl, vr), as scipy.linalg.eig's.
std::tuple<any_tensor, any_tensor, any_tensor>             eig_left(const any_tensor& v);                                            // in eigen.cpp
std::tuple<any_tensor, any_tensor, any_tensor, any_tensor> geneig(const any_tensor& a, const any_tensor& b, bool left, bool right); // in eigen.cpp

// asarray(obj, dtype=None): an existing Tensor (returned as-is when its dtype already matches, else converted), or a
// copy built from obj's elements (__array_struct__ or __array_interface__, any strides). The dtype is the requested
// one, else the source's own for float32, complex64 and complex128, else float64: a real source becomes complex with a
// zero imaginary part, either precision becomes the other, bool is a number's truth (nonzero) and 0 or 1 as a number,
// and a complex source asked as a real dtype is refused (it would discard the imaginary part).
// An element type asarray reads from an __array_interface__ typestr: a byte order ('<', '>', '=' native,
// or '|' where order does not apply), a kind (b bool, i signed, u unsigned, f float, c complex) and a size.
struct element_type
{
    char        kind;    // b, i, u, f or c
    std::size_t size;    // bytes per element
    bool        swapped; // stored in the other byte order than this machine's
};

inline std::optional<element_type> parse_typestr(const std::string& typestr)
{
    // At most two digits of size (16 is the largest supported): a longer one is no type this reads, and would
    // overflow the conversion.
    if (typestr.size() < 3 || typestr.size() > 4 || typestr.find_first_not_of("0123456789", 2) != std::string::npos) {
        return std::nullopt;
    }
    const char        order {typestr[0]};
    const char        kind {typestr[1]};
    const std::size_t size {static_cast<std::size_t>(std::stoul(typestr.substr(2)))};
    const bool        known_size {(kind == 'b' && size == 1)
                                  || ((kind == 'i' || kind == 'u') && (size == 1 || size == 2 || size == 4 || size == 8))
                                  || (kind == 'f' && (size == 4 || size == 8))
                                  || (kind == 'c' && (size == 8 || size == 16))};
    const bool        known_order {order == '<' || order == '>' || order == '=' || (order == '|' && size == 1)};
    if (!known_size || !known_order) {
        return std::nullopt;
    }
    return element_type {kind, size, size > 1 && (order == '<' || order == '>') && order != byte_order()};
}

// Reads the scalar of type `bytes`'s element as `T` (a native copy, so any alignment reads).
template <typename T>
T read_scalar(const unsigned char* bytes)
{
    T value {};
    std::memcpy(&value, bytes, sizeof(T));
    return value;
}

// The element at `at`, as a complex number (a zero imaginary part for a real kind).
inline std::complex<double> read_element(const unsigned char* at, const element_type& type)
{
    unsigned char bytes[16];
    std::memcpy(bytes, at, type.size);
    if (type.swapped) { // each component in turn: a complex is two floats
        const std::size_t part {type.kind == 'c' ? type.size / 2 : type.size};
        for (std::size_t start = 0; start < type.size; start += part) {
            std::reverse(bytes + start, bytes + start + part);
        }
    }
    switch (type.kind) {
        case 'b': return {bytes[0] != 0 ? 1.0 : 0.0, 0.0};
        case 'i':
            switch (type.size) {
                case 1:  return {static_cast<double>(read_scalar<std::int8_t>(bytes)), 0.0};
                case 2:  return {static_cast<double>(read_scalar<std::int16_t>(bytes)), 0.0};
                case 4:  return {static_cast<double>(read_scalar<std::int32_t>(bytes)), 0.0};
                default: return {static_cast<double>(read_scalar<std::int64_t>(bytes)), 0.0};
            }
        case 'u':
            switch (type.size) {
                case 1:  return {static_cast<double>(read_scalar<std::uint8_t>(bytes)), 0.0};
                case 2:  return {static_cast<double>(read_scalar<std::uint16_t>(bytes)), 0.0};
                case 4:  return {static_cast<double>(read_scalar<std::uint32_t>(bytes)), 0.0};
                default: return {static_cast<double>(read_scalar<std::uint64_t>(bytes)), 0.0};
            }
        case 'f':
            return {type.size == 4 ? static_cast<double>(read_scalar<float>(bytes)) : read_scalar<double>(bytes), 0.0};
        default: // 'c'
            if (type.size == 8) {
                return {static_cast<double>(read_scalar<float>(bytes)), static_cast<double>(read_scalar<float>(bytes + 4))};
            }
            return {read_scalar<double>(bytes), read_scalar<double>(bytes + 8)};
    }
}

// The byte-swapped element at `at` as an int64, exactly: an integer kind read as itself (an unsigned one past int64
// wrapped, as NumPy's cast), a bool 0 or 1, a real one converted (\ref converted: refused outside int64). A complex one
// never reaches here (refused before).
inline std::int64_t swapped_integer(const unsigned char* at, const element_type& type)
{
    unsigned char bytes[16];
    std::memcpy(bytes, at, type.size);
    std::reverse(bytes, bytes + type.size); // this machine's order now
    switch (type.kind) {
        case 'i':
            switch (type.size) {
                case 2:  return read_scalar<std::int16_t>(bytes);
                case 4:  return read_scalar<std::int32_t>(bytes);
                default: return read_scalar<std::int64_t>(bytes);
            }
        case 'u':
            switch (type.size) {
                case 2:  return read_scalar<std::uint16_t>(bytes);
                case 4:  return read_scalar<std::uint32_t>(bytes);
                default: return static_cast<std::int64_t>(read_scalar<std::uint64_t>(bytes));
            }
        default: // 'f' (a one-byte kind is never swapped; a complex one is refused before)
            return type.size == 4 ? converted<std::int64_t>(read_scalar<float>(bytes)) : converted<std::int64_t>(read_scalar<double>(bytes));
    }
}

// Copies the elements at `base` (byte `strides` per axis) into `out` in C order, each converted from `Src`
// to `Out`: the type is resolved once for the whole copy, and the innermost axis runs as one strided loop.
template <typename Src, typename Out>
void gather_typed(const unsigned char*           base,
                  const std::vector<std::size_t>& shape,
                  const std::vector<Py_ssize_t>&  strides,
                  Out*                            out)
{
    const std::size_t rank {shape.size()};
    if (rank == 0) {
        *out = converted<Out>(read_scalar<Src>(base));
        return;
    }
    const std::size_t        inner  {shape[rank - 1]};
    if (inner == 0) {
        return; // nothing to read, and the address may be null
    }
    const Py_ssize_t         step   {strides[rank - 1]};
    // A matrix whose columns run contiguously (Fortran order, a transpose): copied by tiles, each column of a tile read
    // where it runs and its rows written in the cache, where a row of the output walked a column of the source a
    // stride apart for every element (48 × 275 doubles: 7.1 µs, NumPy's own copy 1).
    constexpr std::size_t tile {32}; // fewer rows than a tile: the rows' loop below reads a few elements a column
    if (rank == 2 && shape[0] >= tile && strides[0] == static_cast<Py_ssize_t>(sizeof(Src)) && step != strides[0]) {
        const std::size_t rows {shape[0]};
        // Bands of a tile's rows on the threads, each element written once: the copy, and the first touch of the
        // output's pages, shared.
        numerical::detail::parallel_for((rows + tile - 1) / tile, numerical::detail::memory_element_weight * tile * inner, [&](std::size_t band) {
            const std::size_t r0 {band * tile};
            for (std::size_t c0 = 0; c0 < inner; c0 += tile) {
                for (std::size_t c = c0; c < std::min(c0 + tile, inner); ++c) {
                    const unsigned char* const column {base + (static_cast<Py_ssize_t>(c) * step)};
                    for (std::size_t r = r0; r < std::min(r0 + tile, rows); ++r) {
                        if constexpr (std::is_same_v<Src, bool>) {
                            out[(r * inner) + c] = converted<Out>(column[r] != 0);
                        }
                        else {
                            out[(r * inner) + c] = converted<Out>(read_scalar<Src>(column + (r * sizeof(Src))));
                        }
                    }
                }
            }
        });
        return;
    }
    std::size_t rows {1};
    for (std::size_t axis = 0; axis + 1 < rank; ++axis) {
        rows *= shape[axis];
    }
    if (rows == 0) {
        return; // an empty extent before the last: nothing to read, and no group to run
    }
    // Groups of rows of about 2^14 elements on the threads, each group's first row's index from its number: each
    // element written once, the copy and the first touch of the output's pages shared (a copy from one thread left
    // them to page faults on it alone).
    constexpr std::size_t group_elements {std::size_t {1} << 14U};
    const std::size_t     group {std::max<std::size_t>(1, group_elements / inner)};
    numerical::detail::parallel_for((rows + group - 1) / group, numerical::detail::memory_element_weight * group * inner, [&](std::size_t g) {
        const std::size_t        first {g * group};
        const std::size_t        last {std::min(rows, first + group)};
        std::vector<std::size_t> index(rank - 1, 0);
        for (std::size_t axis = rank - 1, rest = first; axis-- > 0;) {
            index[axis]  = rest % shape[axis];
            rest        /= shape[axis];
        }
        Out* to {out + (first * inner)};
        for (std::size_t row = first; row < last; ++row) {
            Py_ssize_t offset {0};
            for (std::size_t axis = 0; axis + 1 < rank; ++axis) {
                offset += static_cast<Py_ssize_t>(index[axis]) * strides[axis];
            }
            const unsigned char* at {base + offset};
            if (step == static_cast<Py_ssize_t>(sizeof(Src)) && (std::is_same_v<Src, Out> || (std::is_same_v<Src, bool> && std::is_same_v<Out, boolean>))) {
                std::memcpy(to, at, inner * sizeof(Src)); // a contiguous run of the output's own type
            }
            else {
                for (std::size_t i = 0; i < inner; ++i) {
                    if constexpr (std::is_same_v<Src, bool>) {
                        to[i] = converted<Out>(at[static_cast<Py_ssize_t>(i) * step] != 0);
                    }
                    else {
                        to[i] = converted<Out>(read_scalar<Src>(at + (static_cast<Py_ssize_t>(i) * step)));
                    }
                }
            }
            to += inner;
            for (std::size_t axis = rank - 1; axis-- > 0;) {
                if (++index[axis] < shape[axis]) {
                    break;
                }
                index[axis] = 0;
            }
        }
    });
}

// gather_typed for the element type `type` names; false for a byte-swapped one, which takes read_element.
template <typename Out>
bool gather(const unsigned char*           base,
            const std::vector<std::size_t>& shape,
            const std::vector<Py_ssize_t>&  strides,
            const element_type&             type,
            Out*                            out)
{
    if (type.swapped) {
        return false;
    }
    switch (type.kind) {
        case 'b': gather_typed<bool>(base, shape, strides, out); return true;
        case 'i':
            switch (type.size) {
                case 1:  gather_typed<std::int8_t>(base, shape, strides, out); return true;
                case 2:  gather_typed<std::int16_t>(base, shape, strides, out); return true;
                case 4:  gather_typed<std::int32_t>(base, shape, strides, out); return true;
                default: gather_typed<std::int64_t>(base, shape, strides, out); return true;
            }
        case 'u':
            switch (type.size) {
                case 1:  gather_typed<std::uint8_t>(base, shape, strides, out); return true;
                case 2:  gather_typed<std::uint16_t>(base, shape, strides, out); return true;
                case 4:  gather_typed<std::uint32_t>(base, shape, strides, out); return true;
                default: gather_typed<std::uint64_t>(base, shape, strides, out); return true;
            }
        case 'f':
            if (type.size == 4) {
                gather_typed<float>(base, shape, strides, out);
            }
            else {
                gather_typed<double>(base, shape, strides, out);
            }
            return true;
        default: // 'c': only into a complex or a bool output (a complex source never reaches a real one)
            if constexpr (complex_scalar<Out> || std::is_same_v<Out, boolean>) {
                if (type.size == 8) {
                    gather_typed<std::complex<float>>(base, shape, strides, out);
                }
                else {
                    gather_typed<std::complex<double>>(base, shape, strides, out);
                }
                return true;
            }
            else {
                return false;
            }
    }
}

// The tensor of the `total` elements of type `element` at `base` (byte `strides` per axis, C order), in the dtype
// of variant index `out`: the conversion picked once, the copy without the GIL.
template <typename Out>
any_tensor elements_as(const unsigned char*            base,
                       const std::vector<std::size_t>& shape,
                       const std::vector<Py_ssize_t>&  strides,
                       std::size_t                     total,
                       const element_type&             element)
{
    // Each element written below, left unset until then (a complex one too: buffer's allocator constructs none).
    numerical::buffer<Out> values(total);
    if (!element.swapped) { // the common case: it reads only the buffer
        bool gathered {false};
        {
            const sb::scoped_gil_release unlocked {releases_gil(total)};
            gathered = gather(base, shape, strides, element, values.data());
        }
        if (!gathered) { // a complex source into a real tensor: asarray refuses it before, so never its unset elements
            throw std::invalid_argument("asarray: a complex array cannot become a real tensor");
        }
        return any_tensor {numerical::tensor<Out> {shape, std::move(values)}};
    }
    // A byte-swapped element: each read through read_element, in C order.
    std::vector<std::size_t> index(shape.size(), 0);
    for (std::size_t n = 0; n < total; ++n) {
        Py_ssize_t offset = 0;
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            offset += static_cast<Py_ssize_t>(index[axis]) * strides[axis];
        }
        if constexpr (std::is_same_v<Out, std::int64_t>) {
            values[n] = swapped_integer(base + offset, element);
        }
        else {
            const std::complex<double> value {read_element(base + offset, element)};
            if constexpr (complex_scalar<Out> || std::is_same_v<Out, boolean>) {
                values[n] = converted<Out>(value);
            }
            else {
                values[n] = static_cast<Out>(value.real());
            }
        }
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            if (++index[axis] < shape[axis]) {
                break;
            }
            index[axis] = 0;
        }
    }
    return any_tensor {numerical::tensor<Out> {shape, std::move(values)}};
}

inline PyObject* tensor_from_elements(const unsigned char*            base,
                               const std::vector<std::size_t>& shape,
                               const std::vector<Py_ssize_t>&  strides,
                               std::size_t                     total,
                               const element_type&             element,
                               std::size_t                     out)
{
    try {
        switch (out) {
            case 0: return wrap(elements_as<double>(base, shape, strides, total, element));
            case 1: return wrap(elements_as<std::complex<double>>(base, shape, strides, total, element));
            case 2: return wrap(elements_as<float>(base, shape, strides, total, element));
            case 3: return wrap(elements_as<std::complex<float>>(base, shape, strides, total, element));
            case 4: return wrap(elements_as<boolean>(base, shape, strides, total, element));
            default: return wrap(elements_as<std::int64_t>(base, shape, strides, total, element));
        }
    }
    catch (...) {
        return set_conversion_error();
    }
}

// NumPy's PyArrayInterface (numpy/ndarraytypes.h), which __array_struct__ holds in a capsule: an array's
// elements described without the dict __array_interface__ builds on every access (most of a small asarray).
struct array_struct
{
    int          two;      // 2: the version of the struct
    int          nd;       // the rank
    char         typekind; // b, i, u, f or c, as a typestr's kind
    int          itemsize; // bytes per element
    int          flags;    // NPY_ARRAY_* bits
    Py_intptr_t* shape;    // nd extents
    Py_intptr_t* strides;  // nd byte strides
    void*        data;     // the first element
    PyObject*    descr;    // unused here
};

// NPY_ARRAY_NOTSWAPPED: the elements are in this machine's byte order.
constexpr int array_not_swapped {0x200};

// _array_struct(t) -> PyCapsule: the __array_struct__ of a Tensor (numerical.Tensor.__array_struct__), which NumPy reads
// before __array_interface__ and without the dict that builds on every access: its elements where they lie, read-only,
// along its strides in bytes; the capsule holds the Tensor. An AttributeError for an empty Tensor, which has no address
// to give (NumPy then reads its __array_interface__).
PyObject* module_array_struct(PyObject* /*self*/, PyObject* obj); // in _numerical.cpp

// The element count of `shape`, or false with an error set when it overflows a complex128 buffer.
inline bool element_count(const std::vector<std::size_t>& shape, std::size_t& total)
{
    total = 1;
    for (const std::size_t extent : shape) {
        if (extent != 0 && total > SIZE_MAX / sizeof(std::complex<double>) / extent) {
            PyErr_SetString(sciforge_module_error(), "asarray: the shape's element count overflows");
            return false;
        }
        total *= extent;
    }
    return true;
}

// asarray's output dtype (a variant index) for a source of `element`: the requested one (`wanted`), else the
// source's own when a Tensor has it, else float64; false with an error set for a complex source asked as a real dtype.
inline bool output_dtype(const element_type& element, std::optional<std::size_t> wanted, std::size_t& out)
{
    // An element's own dtype, as NumPy keeps it: complex64 and complex128, float32, bool, int64 for the signed
    // integers and the unsigned ones int64 holds; float64 for the rest (float64 itself, float16, and uint64, which
    // int64 does not hold and which NumPy promotes beside int64 to float64).
    std::size_t own {0};
    if (element.kind == 'c') {
        own = element.size == 8 ? 3 : 1;
    }
    else if (element.kind == 'f' && element.size == 4) {
        own = 2;
    }
    else if (element.kind == 'b') {
        own = 4;
    }
    else if (element.kind == 'i' || (element.kind == 'u' && element.size < 8)) {
        own = int_index;
    }
    out = wanted.value_or(own);
    if (element.kind == 'c' && (out == 0 || out == 2 || out == int_index)) {
        PyErr_SetString(sciforge_module_error(),
                        "asarray: refusing to cast a complex array to a real dtype (discards the imaginary part)");
        return false;
    }
    return true;
}

// The element type of Python numbers read as an array: complex128 where one is complex, bool where all are bools,
// float64 otherwise.
inline element_type number_element(bool complex_in, bool bools)
{
    if (complex_in) {
        return {'c', 16, false};
    }
    if (bools) {
        return {'b', 1, false};
    }
    return {'f', 8, false};
}

// An attribute name made once, interned (immortal): a lookup by it is the type cache's, where PyObject_GetAttrString
// makes a new string each call (0.6 µs, and under free threading the shared cache's lock).
inline constexpr char array_struct_name[] {"__array_struct__"};
inline constexpr char array_interface_name[] {"__array_interface__"};

template <const char* Name>
PyObject* interned_name()
{
    static PyObject* const name {PyUnicode_InternFromString(Name)};
    return name;
}

// obj's elements through its __array_struct__ capsule (NumPy arrays and scalars), into `*result`; false when obj
// has none (or not version 2), with no error set, so the caller reads __array_interface__ instead. An error other
// than the attribute's absence, raised by the attribute itself, is the caller's: true, `*result` null.
inline bool asarray_from_struct(PyObject* obj, std::optional<std::size_t> wanted, PyObject** result)
{
    PyObject* capsule = PyObject_GetAttr(obj, interned_name<array_struct_name>()); // new ref
    if (capsule == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError) == 0) {
            *result = nullptr;
            return true;
        }
        PyErr_Clear();
        return false;
    }
    const auto* view {static_cast<const array_struct*>(PyCapsule_GetPointer(capsule, nullptr))};
    if (view == nullptr || view->two != 2) {
        PyErr_Clear();
        Py_DECREF(capsule);
        return false;
    }
    const char  order {view->itemsize == 1                          ? '|'
                       : (view->flags & array_not_swapped) != 0      ? '='
                       : byte_order() == '<'                         ? '>'
                                                                     : '<'};
    const std::optional<element_type> element {parse_typestr(std::string {order, view->typekind} + std::to_string(view->itemsize))};
    std::size_t                       out {0};
    if (!element) {
        Py_DECREF(capsule);
        PyErr_SetString(sciforge_module_error(),
                        "asarray: unsupported typestr (bool, integers, float32/64 and complex64/128 are read)");
        *result = nullptr;
        return true;
    }
    std::vector<std::size_t> shape;
    std::vector<Py_ssize_t>  strides;
    for (int axis = 0; axis < view->nd; ++axis) {
        shape.push_back(static_cast<std::size_t>(view->shape[axis]));
        strides.push_back(static_cast<Py_ssize_t>(view->strides[axis]));
    }
    std::size_t total {0};
    *result = output_dtype(*element, wanted, out) && element_count(shape, total)
                  ? tensor_from_elements(static_cast<const unsigned char*>(view->data), shape, strides, total, *element, out)
                  : nullptr;
    Py_DECREF(capsule);
    return true;
}

// NPY_ARRAY_C_CONTIGUOUS and NPY_ARRAY_ALIGNED: the elements row-major with no gaps, each at an address of its type's
// alignment.
constexpr int array_c_contiguous {0x1};
// NPY_ARRAY_F_CONTIGUOUS: the elements column-major with no gaps (a transposed C array).
constexpr int array_f_contiguous {0x2};
constexpr int array_aligned {0x100};

// An operand a product reads where it lies: a Tensor's elements, or a NumPy array's (through its buffer or its
// __array_struct__) when they are row-major, contiguous, aligned, in this machine's byte order and of one of the four
// dtypes. `owner` (a new reference: the Tensor, or the capsule, which holds the array) or `buffer` (an exported buffer,
// `buffered`) keeps them alive.
struct borrowed_operand
{
    PyObject*                owner {nullptr};
    Py_buffer                buffer {};
    bool                     buffered {false};
    std::size_t              dtype {0}; // the any_tensor index of the elements' type
    std::vector<std::size_t> shape;
    const void*              data {nullptr};
    bool                     transposed {false}; // a matrix whose elements run column-major (borrow_operand's columns)
    std::size_t              ld {0};             // a matrix's elements between its rows (column-major: its columns)
    std::vector<std::byte>   gathered;           // a small strided array's elements copied in C order, `data` then

    borrowed_operand() = default;
    borrowed_operand(const borrowed_operand&) = delete;
    borrowed_operand& operator=(const borrowed_operand&) = delete;
    ~borrowed_operand()
    {
        if (buffered) {
            PyBuffer_Release(&buffer);
        }
        Py_XDECREF(owner);
    }
};

// An array as borrow_operand reads it, from a NumPy __array_struct__ (Index Py_intptr_t) or a buffer (Py_ssize_t).
template <typename Index>
struct array_view
{
    const void*  data {nullptr};
    int          nd {0};
    const Index* shape {nullptr};   // nd extents
    const Index* strides {nullptr}; // nd byte strides
    int          itemsize {0};
    int          dtype {-1};            // the any_tensor index of the elements' type, -1 for one not read
    bool         plain {false};         // aligned and in this machine's byte order
    bool         c_contiguous {false};  // row-major with no gaps
    bool         f_contiguous {false};  // column-major with no gaps
};

// The most elements of a strided NumPy array borrow_operand copies itself: past them the copy outweighs the converting
// path's calls (a 4 × 31 strided matrix times a strided vector, M1 Pro: 5.1 µs, 3.8 of them asarray and the Python
// around it, where a contiguous pair took 0.7).
constexpr std::size_t gathered_most {std::size_t {1} << 16};

// The elements of `view` (plain, of a dtype it reads) gathered in C order into `out.gathered`, `out.data` pointing
// there; false, nothing copied, past gathered_most elements.
template <typename Index>
bool gather_operand(const array_view<Index>& view, borrowed_operand& out)
{
    const int dtype {view.dtype};
    std::vector<std::size_t> shape;
    std::vector<Py_ssize_t>  strides;
    std::size_t              count {1};
    for (int axis = 0; axis < view.nd; ++axis) {
        shape.push_back(static_cast<std::size_t>(view.shape[axis]));
        strides.push_back(static_cast<Py_ssize_t>(view.strides[axis]));
        count *= shape.back();
    }
    if (count > gathered_most) {
        return false;
    }
    out.gathered.resize(count * static_cast<std::size_t>(view.itemsize));
    const auto* const base {static_cast<const unsigned char*>(view.data)};
    const auto gather_as = [&]<typename T>(std::type_identity<T>) {
        gather_typed<T>(base, shape, strides, reinterpret_cast<T*>(out.gathered.data())); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): bytes from the allocator, aligned for any scalar
    };
    switch (dtype) {
    case 0: gather_as(std::type_identity<double> {}); break;
    case 1: gather_as(std::type_identity<std::complex<double>> {}); break;
    case 2: gather_as(std::type_identity<float> {}); break;
    case static_cast<int>(int_index): gather_as(std::type_identity<std::int64_t> {}); break;
    default: gather_as(std::type_identity<std::complex<float>> {}); break;
    }
    out.data = out.gathered.data();
    return true;
}

// `out` (but its owner) filled from `view` as borrow_operand reads an array: row-major, else with `columns` a
// column-major matrix, else with `rows_apart` a matrix of rows apart, else (up to gathered_most elements) a copy in C
// order; false, `out` holding nothing to release, for one not read.
template <typename Index>
bool borrow_view(const array_view<Index>& view, borrowed_operand& out, bool columns, bool rows_apart)
{
    if (view.dtype < 0 || view.data == nullptr || !view.plain) {
        return false;
    }
    const bool rows_usable {view.c_contiguous};
    const bool columns_usable {columns && !rows_usable && view.nd == 2 && view.f_contiguous};
    const bool apart_usable {rows_apart && !rows_usable && !columns_usable && view.nd == 2 && view.shape[1] > 1
                             && view.strides[1] == view.itemsize && view.strides[0] % view.itemsize == 0
                             && view.strides[0] / view.itemsize >= view.shape[1]};
    const bool gatherable {!rows_usable && !columns_usable && !apart_usable};
    if (gatherable && !gather_operand(view, out)) {
        return false;
    }
    out.dtype      = static_cast<std::size_t>(view.dtype);
    out.data       = gatherable ? out.data : view.data;
    out.transposed = columns_usable;
    out.shape.assign(view.shape, view.shape + view.nd); // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic): view.nd extents
    out.ld = view.nd != 2 ? 0
             : apart_usable ? static_cast<std::size_t>(view.strides[0] / view.itemsize)
             : columns_usable ? out.shape[0]
                              : out.shape[1];
    return true;
}

// numpy.ndarray once NumPy is imported, null before: the one type whose instances borrow_operand reads through the
// buffer protocol. A subclass (a matrix, a masked array) and any other object read through __array_struct__ as before.
// The type is kept (one reference, never released) from the first call that finds NumPy in sys.modules.
inline PyObject* numpy_ndarray()
{
    static std::atomic<PyObject*> known {nullptr};
    PyObject* type {known.load(std::memory_order_acquire)};
    if (type != nullptr) {
        return type;
    }
    PyObject* numpy {imported_numpy()};                                                      // borrowed
    PyObject* found {numpy == nullptr ? nullptr : PyObject_GetAttrString(numpy, "ndarray")}; // new ref
    if (found == nullptr || PyType_Check(found) == 0) {
        PyErr_Clear();
        Py_XDECREF(found);
        return nullptr;
    }
    PyObject* expected {nullptr};
    if (!known.compare_exchange_strong(expected, found, std::memory_order_acq_rel)) { // another thread's first
        Py_DECREF(found);
        return expected;
    }
    return found;
}

// The any_tensor index of the elements of a NumPy buffer whose format names them with no byte-order prefix, -1 for any
// other format. NumPy writes no prefix only for elements aligned and in this machine's byte order ('=d' unaligned,
// '>d' swapped), the conditions __array_struct__'s flags give. int64 is 'l' where a long has 8 bytes, 'q' elsewhere.
inline int buffer_dtype(const char* format, bool integers)
{
    const std::string_view f {format == nullptr ? "B" : format};
    return f == "d" ? 0 : f == "Zd" ? 1 : f == "f" ? 2 : f == "Zf" ? 3
           : integers && (f == "q" || (f == "l" && sizeof(long) == 8)) ? static_cast<int>(int_index) // NOLINT(google-runtime-int): the C type NumPy's format names
                                                                       : -1;
}

enum class borrowed_buffer : std::uint8_t {
    read,     // read where it lies, `out` holding the buffer
    not_read, // of a dtype read but too large to gather: not borrowed, as through __array_struct__
    other,    // no buffer, or a format buffer_dtype does not name: __array_struct__ decides
};

// A NumPy array (exactly numpy.ndarray) read through the buffer protocol, as through its __array_struct__ but without
// the capsule, the PyArrayInterface NumPy allocates for it and the attribute lookup: 39 ns against 74, M1 Pro, NumPy
// 2.4, a 9 × 9 float64 array.
inline borrowed_buffer borrow_buffer(PyObject* obj, borrowed_operand& out, bool columns, bool rows_apart, bool integers)
{
    if (PyObject_GetBuffer(obj, &out.buffer, PyBUF_RECORDS_RO) != 0) {
        PyErr_Clear();
        return borrowed_buffer::other;
    }
    out.buffered = true;
    const int dtype {buffer_dtype(out.buffer.format, integers)};
    if (dtype >= 0) {
        const array_view<Py_ssize_t> described {
            .data         = out.buffer.buf,
            .nd           = out.buffer.ndim,
            .shape        = out.buffer.shape,
            .strides      = out.buffer.strides,
            .itemsize     = static_cast<int>(out.buffer.itemsize),
            .dtype        = dtype,
            .plain        = true,
            .c_contiguous = PyBuffer_IsContiguous(&out.buffer, 'C') != 0,
            .f_contiguous = PyBuffer_IsContiguous(&out.buffer, 'F') != 0,
        };
        if (borrow_view(described, out, columns, rows_apart)) {
            return borrowed_buffer::read;
        }
    }
    PyBuffer_Release(&out.buffer);
    out.buffered = false;
    return dtype >= 0 ? borrowed_buffer::not_read : borrowed_buffer::other;
}

// Whether `obj` is read where it lies, into `out`; false (no error set) when it is not a Tensor or such an array. With
// `columns`, a matrix whose elements run column-major (Fortran order, a transpose) is read too, `out.transposed` set:
// for a caller whose answer does not depend on the order the elements lie in. With `rows_apart`, a matrix of rows of
// two or more elements together but the rows farther apart (every other row of a larger one) is read too, `out.ld`
// their distance. A small strided array (up to gathered_most elements, aligned, in this machine's byte order) is
// copied in C order instead, as the converting path would copy it, without the calls around it. `out.ld` is a
// matrix's distance between its rows (its columns, column-major). With `integers`, an int64 Tensor or NumPy array is
// read too (out.dtype int_index), for a caller that dispatches on it: the others take a dtype past 3 for complex64.
inline bool borrow_operand(PyObject* obj, borrowed_operand& out, bool columns = false, bool rows_apart = false, bool integers = false)
{
    if (PyObject_TypeCheck(obj, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0) {
        const any_tensor* v {reinterpret_cast<sb::wrapper<any_tensor>*>(obj)->held};
        if (v == nullptr || is_bool(*v) || (is_int(*v) && !integers)) { // a bool one, or an int64 one unasked: the converting path's
            return false;
        }
        out.owner = Py_NewRef(obj);
        out.dtype = v->index();
        out.shape = shape_of(*v);
        // A view of a matrix (a transpose, a slice: tensor::transposed, tensor::sliced) of two axes longer than 1 read
        // where it lies, as a NumPy array is: column-major, its columns one after the other (a whole matrix's
        // transpose), by a caller that takes columns (out.transposed); its rows together but apart (a[:, :k], a[::2]),
        // by one that takes rows_apart. Any other view through its row-major copy.
        const auto lies = [&](std::size_t together, std::size_t apart, bool spaced) {
            if (out.shape.size() != 2 || out.shape[0] < 2 || out.shape[1] < 2) { // a matrix's axes only, then read
                return false;
            }
            const auto run {static_cast<std::ptrdiff_t>(out.shape[together])};
            return std::visit([&](const auto& t) {
                return !t.contiguous() && t.strides()[together] == 1 && (spaced ? t.strides()[apart] >= run : t.strides()[apart] == run);
            }, *v);
        };
        const bool in_columns {columns && lies(0, 1, false)};
        const bool in_rows {rows_apart && lies(1, 0, true)};
        if (in_columns || in_rows) {
            out.data       = std::visit([](const auto& t) { return static_cast<const void*>(t.origin()); }, *v);
            out.transposed = in_columns;
            out.ld         = std::visit([&](const auto& t) { return static_cast<std::size_t>(t.strides()[in_columns ? 1 : 0]); }, *v);
            return true;
        }
        out.data       = data_of(*v);
        out.transposed = false;
        out.ld         = out.shape.empty() ? 0 : out.shape.back();
        return true;
    }
    if (Py_IS_TYPE(obj, reinterpret_cast<PyTypeObject*>(numpy_ndarray()))) {
        const borrowed_buffer read {borrow_buffer(obj, out, columns, rows_apart, integers)};
        if (read != borrowed_buffer::other) {
            return read == borrowed_buffer::read;
        }
    }
    PyObject* capsule = PyObject_GetAttr(obj, interned_name<array_struct_name>()); // new ref
    if (capsule == nullptr) {
        PyErr_Clear();
        return false;
    }
    const auto* view {static_cast<const array_struct*>(PyCapsule_GetPointer(capsule, nullptr))};
    if (view == nullptr) {
        PyErr_Clear();
        Py_DECREF(capsule);
        return false;
    }
    const char    kind {view->typekind};
    const int     size {view->itemsize};
    constexpr int needed_plain {array_aligned | array_not_swapped};
    const array_view<Py_intptr_t> described {
        .data         = view->two == 2 ? view->data : nullptr,
        .nd           = view->nd,
        .shape        = view->shape,
        .strides      = view->strides,
        .itemsize     = size,
        .dtype        = kind == 'f' && size == 8 ? 0 : kind == 'c' && size == 16 ? 1 : kind == 'f' && size == 4 ? 2 : kind == 'c' && size == 8 ? 3
                        : integers && kind == 'i' && size == 8 ? static_cast<int>(int_index) : -1,
        .plain        = (view->flags & needed_plain) == needed_plain,
        .c_contiguous = (view->flags & array_c_contiguous) != 0,
        .f_contiguous = (view->flags & array_f_contiguous) != 0,
    };
    if (!borrow_view(described, out, columns, rows_apart)) {
        Py_DECREF(capsule);
        return false;
    }
    out.owner = capsule;
    return true;
}

// _borrowed_einsum(spec, x) -> Tensor or NotImplemented: einsum of one Tensor or contiguous NumPy array read where it
// lies, for a spec that sums a run of its axes into the others in order ("ij->i", "ij->", "ij->j", "ijk->ik":
// numerical::detail::sum_over_run, the bits of einsum's own path); NotImplemented for any other spec or operand, which
// einsum then reads from a copy as before. A NumPy array was copied into a Tensor first: 344 × 961 doubles summed by
// rows, 16 µs of the 217.
PyObject* module_borrowed_einsum(PyObject* /*self*/, PyObject* args); // in products.cpp

// _borrowed_fft(kind, a, n, axis, norm, inverse) -> Tensor or NotImplemented: a one-axis transform of a Tensor or NumPy
// array read where it lies (borrow_operand), kind 0 fft (or, inverse, ifft) of real or complex elements, 1 rfft of
// real ones, 2 irfft of complex ones; the bits of _fft, _rfft and _irfft, which read the elements from a copy.
// NotImplemented for an operand not so read, or rfft of complex elements and irfft of real ones, which the caller
// (numerical.fft) refuses or widens. A NumPy array was copied first: 1000 lines of 1024 complex128, 4.1 ms, M1 Pro, 2.9
// read where they lie.
PyObject* module_borrowed_fft(PyObject* /*self*/, PyObject* args); // in fft.cpp

// _borrowed_trig(a, sine, type, n, axis, norm, orthogonalize, inverse) -> Tensor or NotImplemented: _trig of a Tensor or
// NumPy array of real elements read where it lies (borrow_operand), its bits; NotImplemented for an operand not so
// read, or of complex elements, which the caller converts.
PyObject* module_borrowed_trig(PyObject* /*self*/, PyObject* args); // in fft.cpp

// _borrowed_einsum_pair(spec, a, b) -> Tensor or NotImplemented: einsum of two Tensors or C-ordered NumPy arrays of one
// dtype read where they lie, for an explicit spec whose operands carry each
// label once, none of them its own alone (numerical::detail::einsum_pair, the path einsum takes for such a pair, so its
// bits); NotImplemented for anything else, which einsum then reads from copies (and refuses there, as before). Two
// NumPy arrays were copied into Tensors first: ij,i->ij on 112 × 204, 36 µs where the product takes 14.
PyObject* module_borrowed_einsum_pair(PyObject* /*self*/, PyObject* args); // in products.cpp

// _borrowed_norm(x) -> float or NotImplemented: the 2-norm of every element of a Tensor or of a NumPy array read where it
// lies (borrow_operand; a column-major matrix in its C order, plain_two_norm_columns), its squares summed where
// plain_two_norm takes them; NotImplemented for any other operand and
// for a sum it leaves to the scaled norm, which vector_norm then computes from a copy as before. A float32 or complex64
// operand's norm rounded to single precision, as vector_norm gives it. A NumPy array was copied into a Tensor first:
// six AVX2 cores, 371 × 208 doubles, 39.5 of the 56 µs.
PyObject* module_borrowed_norm(PyObject* /*self*/, PyObject* obj); // in elementwise.cpp

// _borrowed_reduce(op, x) -> number or NotImplemented: sum, mean, max or min of every element of a NumPy array read
// where it lies (borrow_operand: its elements in C order, as its Tensor's), by the functions numerical::sum, mean, max
// and min call on a Tensor's storage, so their bits; NotImplemented for any other operand, and for max or min of a
// complex or an empty one, which the converting path then takes (and refuses, as for a Tensor). The array was copied into a Tensor first, three
// to four times the reduction's own time: 10^6 doubles summed 1.51 ms against 0.35 from a Tensor.
PyObject* module_borrowed_reduce(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _borrowed_unary(name, x) -> Tensor or NotImplemented: exp, log, sqrt, sin, cos, tan, tanh of every element of a NumPy
// array read where it lies (borrow_operand), or abs of a real one, by the element functions numerical::exp and the
// rest map over a Tensor (detail::parallel_map), so its answer to the bit; NotImplemented for any other operand or name
// (abs of a complex array goes through NumPy's loop, conj through its Tensor), which the converting path takes. The
// array was copied into a Tensor first: 10^6 doubles' exp 2.63 ms, 1.06 from a Tensor.
PyObject* module_borrowed_unary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _borrowed_binary(op, x, y) -> Tensor or NotImplemented: x op y for op one of + - * /, of Tensors and NumPy arrays read
// where they lie (borrow_operand) and a weak Python float or int, of one float or complex dtype, the bits of _binary.
PyObject* module_borrowed_binary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _fast_binary(op, x, y) -> Tensor or NotImplemented: x op y of two Tensors of one dtype, or of a float or complex Tensor
// and a weak Python float or int, as _binary computes them (binary_on).
PyObject* module_fast_binary(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _fast_operators(Tensor, fallbacks): Tensor's operators, its comparisons and what reads its one element as methods in C,
// fallbacks the Python methods (numerical._arithmetic's and _comparison's) they call for all but their fast path.
PyObject* module_fast_operators(PyObject* /*self*/, PyObject* args); // in elementwise.cpp
PyObject* module_fast_functions(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _fast_compare(op, x, y) -> bool Tensor or NotImplemented: _compare of a Tensor and a Tensor of its dtype or, of a float
// or complex one, a weak Python float or int.
PyObject* module_fast_compare(PyObject* self, PyObject* args); // in elementwise.cpp

// _borrowed_compare(op, x, y) -> bool Tensor or NotImplemented: x op y of Tensors and NumPy arrays read where they lie
// and a weak Python number, of one float or complex dtype, _compare's relations.
PyObject* module_borrowed_compare(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _isin_table(a, b, invert) -> bool Tensor or NotImplemented: isin of two int64 Tensors by NumPy's table method, within
// its memory bound.
PyObject* module_isin_table(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _isin_sorted(a, b, invert) -> bool Tensor or NotImplemented: isin of two Tensors of one dtype (float64, float32, int64)
// by b's sorted elements, searched.
PyObject* module_isin_sorted(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _gather_index(t, index) -> Tensor or NotImplemented: t[index] for a bool mask over t's leading axes or an integer
// array along its first, read where they lie and gathered in C.
PyObject* module_gather_index(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// _concatenate_fast(parts, axis) -> Tensor or NotImplemented: concatenate of Tensors and NumPy arrays read where they
// lie, of one dtype, rank and shape but along the axis.
PyObject* module_concatenate_fast(PyObject* /*self*/, PyObject* args); // in products.cpp

// _borrowed_where(condition, x, y) -> Tensor or NotImplemented: where of a bool Tensor or NumPy bool array and two
// operands read where they lie (borrow_operand) or a weak Python float or int, of one float or complex dtype.
PyObject* module_borrowed_where(PyObject* /*self*/, PyObject* args); // in elementwise.cpp

// A vector, or a matrix of one row, times a column-major matrix of two columns or more, both read where they lie: the
// vector times the matrix as canonical_product sums it, a column of the matrix at a time (vector_times_transposed), so
// the bits of the product of its C-ordered copy, which was copied first. None for any other pair.
inline std::optional<PyObject*> borrowed_row_times_transposed(const borrowed_operand& left, const borrowed_operand& right)
{
    const bool row {left.shape.size() == 1 || (left.shape.size() == 2 && left.shape[0] == 1)};
    if (!row || left.transposed || !right.transposed || right.shape.size() != 2 || left.shape.back() != right.shape[0]) {
        return std::nullopt;
    }
    const std::size_t inner {right.shape[0]};
    const std::size_t cols {right.shape[1]};
    if (inner == 0 || cols < 2) {
        return std::nullopt;
    }
    std::vector<std::size_t> out_shape {cols};
    if (left.shape.size() == 2) {
        out_shape.insert(out_shape.begin(), 1);
    }
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil(inner * (cols + 1))};
            const auto product = [&]<typename T>(std::type_identity<T>) {
                result.emplace(numerical::tensor<T> {std::move(out_shape),
                                                     numerical::detail::vector_times_transposed(static_cast<const T*>(left.data),
                                                                                                static_cast<const T*>(right.data),
                                                                                                inner, inner, cols)});
            };
            switch (left.dtype) {
            case 0: product(std::type_identity<double> {}); break;
            case 1: product(std::type_identity<std::complex<double>> {}); break;
            case 2: product(std::type_identity<float> {}); break;
            default: product(std::type_identity<std::complex<float>> {}); break;
            }
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// Whether a Gram matrix of order n and depth k has enough work for its triangle to beat the whole product: n²·k from
// 256³ on one thread, 384³ on more, where the whole product shares its threads earlier (M1 Pro, A of order n: one
// thread 256 0.88 of the time, 192 1.02; all of them 384 0.80, 320 1.13, 128 to 256 up to 1.28).
inline bool gram_sized(std::size_t n, std::size_t k)
{
    const std::size_t order {numerical::max_threads() > 1 ? std::size_t {384} : std::size_t {256}};
    return k >= numerical::detail::gemm_min_depth && n * n * k >= order * order * order;
}

// Whether the product of `left` and `right` is a Gram matrix A·Aᵀ or Aᵀ·A (`a @ a.T`, `a.T @ a`) to compute by its
// triangle: one operand the other's transpose, the same elements where they lie, gram_sized.
inline bool gram_product(const borrowed_operand& left, const borrowed_operand& right, std::size_t n, std::size_t k)
{
    return left.data == right.data && left.ld == right.ld && left.transposed != right.transposed && gram_sized(n, k);
}

// C = A·Aᵀ (`transposed` false: `a` the row-major n × k A, `ld` apart) or Aᵀ·A (`transposed`: `a` A's column-major n × k
// transpose) into the zeroed n × n `c`: the lower triangle by the matrix product's tiles (gemm_triangle, each element its
// sum in the product), then mirrored, element (i, j) the same products in the same order as (j, i). Half the
// multiply-adds of the whole product (a @ a.T of 1000 × 1000, M1 Pro: 4.33 → 2.89 ms; 300 × 2000: 1.08 → 0.79).
inline void gram_triangle_mirrored(const double* a, std::size_t ld, bool transposed, std::size_t n, std::size_t k, double* c)
{
    namespace nd = numerical::detail;
    if (transposed) {
        nd::gemm_triangle<nd::a_transposed, nd::b_rows>(n, k, a, ld, a, ld, c, n, true);
    }
    else {
        nd::gemm_triangle<nd::a_rows, nd::b_transposed>(n, k, a, ld, a, ld, c, n, true);
    }
    constexpr std::size_t tile {32};
    const std::size_t     tiles {(n + tile - 1) / tile};
    nd::parallel_for(tiles, tile * n, [&](std::size_t bi) { // block row bi's upper blocks from the lower ones
        const std::size_t i0 {bi * tile};
        for (std::size_t j0 {i0}; j0 < n; j0 += tile) {
            for (std::size_t i {i0}; i < std::min(i0 + tile, n); ++i) {
                for (std::size_t j {std::max(j0, i + 1)}; j < std::min(j0 + tile, n); ++j) {
                    c[(i * n) + j] = c[(j * n) + i];
                }
            }
        }
    });
}

// A column-major matrix (a transpose) times a vector of its dtype, both read where they lie (columns_times_vector):
// each element the bits of its C-ordered copy's product, which was copied first. None for any other pair, or where
// columns_times_vector declines.
inline std::optional<PyObject*> borrowed_transposed_times_vector(const borrowed_operand& left, const borrowed_operand& right)
{
    if (!left.transposed || right.transposed || left.dtype != right.dtype || left.shape.size() != 2 || right.shape.size() != 1
        || left.shape[1] != right.shape[0] || left.shape[0] == 0 || left.shape[1] == 0) {
        return std::nullopt;
    }
    const std::size_t rows {left.shape[0]};
    const std::size_t cols {left.shape[1]};
    const auto product = [&]<typename T>(std::type_identity<T>) -> std::optional<PyObject*> {
        numerical::buffer<T> y(rows);
        bool                 ran {false};
        {
            const sb::scoped_gil_release unlocked {releases_gil(rows * cols)};
            ran = numerical::detail::columns_times_vector(static_cast<const T*>(left.data), left.ld, rows, cols,
                                                          static_cast<const T*>(right.data), y.data());
        }
        if (!ran) {
            return std::nullopt;
        }
        return wrap(any_tensor {numerical::tensor<T> {{rows}, std::move(y)}});
    };
    try {
        switch (left.dtype) {
            case 0: return product(std::type_identity<double> {});
            case 1: return product(std::type_identity<std::complex<double>> {});
            case 2: return product(std::type_identity<float> {});
            default: return product(std::type_identity<std::complex<float>> {});
        }
    }
    catch (...) {
        return set_cpp_error();
    }
}

// The product of two matrices read where they lie, one or both column-major, in any of the four dtypes: packed (or,
// through gemm_split, copied into their parts) from there by gemm's layouts (gemm_at, gemm_bt, gemm_atbt), its tiles
// gemm's and so its bits, where the column-major one was copied first (NumPy passes BLAS the transpose; a 300 × 300
// product of a transposed operand copied 0.7 MB). A vector or a single row times such a matrix is
// borrowed_row_times_transposed's; every other product with such an operand (a single column, a matrix times a vector,
// whose kernels sum in their own order) is left to the converting path: none.
inline std::optional<PyObject*> borrowed_transposed_product(const borrowed_operand& left, const borrowed_operand& right)
{
    if (const std::optional<PyObject*> row {borrowed_row_times_transposed(left, right)}) {
        return row;
    }
    if (const std::optional<PyObject*> column {borrowed_transposed_times_vector(left, right)}) {
        return column;
    }
    if (left.shape.size() != 2 || right.shape.size() != 2 || left.shape[1] != right.shape[0]) {
        return std::nullopt;
    }
    const std::size_t m {left.shape[0]};
    const std::size_t k {left.shape[1]};
    const std::size_t n {right.shape[1]};
    if (m < 2 || n < 2 || k == 0) {
        return std::nullopt;
    }
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil((m * k) + (k * n))};
            const auto product = [&]<typename T>(std::type_identity<T>) {
                numerical::buffer<T> c(m * n);
                const auto* const a {static_cast<const T*>(left.data)};
                const auto* const b {static_cast<const T*>(right.data)};
                if constexpr (std::is_same_v<T, double>) {
                    if (gram_product(left, right, m, k)) {
                        numerical::detail::parallel_zero(c.data(), c.size()); // the triangle's product adds to C
                        gram_triangle_mirrored(a, left.ld, left.transposed, m, k, c.data());
                        result.emplace(numerical::tensor<T> {{m, n}, std::move(c)});
                        return;
                    }
                }
                if (left.transposed && right.transposed) {
                    numerical::detail::gemm_atbt(m, n, k, a, left.ld, b, right.ld, c.data(), n, numerical::detail::c_start::zero); // C written whole, from nothing
                }
                else if (left.transposed) {
                    numerical::detail::gemm_at(m, n, k, a, left.ld, b, right.ld, c.data(), n, numerical::detail::c_start::zero); // C written whole, from nothing
                }
                else {
                    numerical::detail::gemm_bt(m, n, k, a, left.ld, b, right.ld, c.data(), n, numerical::detail::c_start::zero); // C written whole, from nothing
                }
                result.emplace(numerical::tensor<T> {{m, n}, std::move(c)});
            };
            switch (left.dtype) {
            case 0: product(std::type_identity<double> {}); break;
            case 1: product(std::type_identity<std::complex<double>> {}); break;
            case 2: product(std::type_identity<float> {}); break;
            default: product(std::type_identity<std::complex<float>> {}); break;
            }
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

inline std::optional<PyObject*> borrowed_product(PyObject* a, PyObject* b)
{
    borrowed_operand left;
    borrowed_operand right;
    if (!borrow_operand(a, left, true, true) || !borrow_operand(b, right, true, true) || left.dtype != right.dtype) {
        return std::nullopt;
    }
    if (left.transposed || right.transposed) {
        return borrowed_transposed_product(left, right);
    }
    const std::size_t ranks[2] {left.shape.size(), right.shape.size()};
    if (ranks[0] < 1 || ranks[0] > 2 || ranks[1] < 1 || ranks[1] > 2 || left.shape.back() != right.shape.front()) {
        return std::nullopt; // the converting path computes it, or raises its own error
    }
    // As Tensor._matmul's einsum ("ij,jk->ik", "ij,j->i", "i,ij->j", "i,i->") routes a plain product.
    const std::size_t        rows {ranks[0] == 2 ? left.shape[0] : 1};
    const std::size_t        inner {left.shape.back()};
    const std::size_t        cols {ranks[1] == 2 ? right.shape[1] : 1};
    std::vector<std::size_t> out_shape;
    if (ranks[0] == 2) {
        out_shape.push_back(rows);
    }
    if (ranks[1] == 2) {
        out_shape.push_back(cols);
    }
    try {
        std::optional<any_tensor> result;
        {
            const sb::scoped_gil_release unlocked {releases_gil((rows * inner) + (inner * cols))};
            const auto product = [&]<typename T>(std::type_identity<T>) {
                // a vector's elements together, ld then unused: a row's (left), or a column's of one element each (right)
                result.emplace(numerical::detail::canonical_product<T>(static_cast<const T*>(left.data), ranks[0] == 2 ? left.ld : inner,
                                                                       static_cast<const T*>(right.data), ranks[1] == 2 ? right.ld : cols,
                                                                       rows, inner, cols, std::move(out_shape)));
            };
            switch (left.dtype) {
            case 0: product(std::type_identity<double> {}); break;
            case 1: product(std::type_identity<std::complex<double>> {}); break;
            case 2: product(std::type_identity<float> {}); break;
            default: product(std::type_identity<std::complex<float>> {}); break;
            }
        }
        return wrap(std::move(*result));
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_product(a, b) -> Tensor or NotImplemented: numerical.matmul's product of operands read where they
// lie (borrowed_product), NotImplemented when they cannot be, the caller then converting them.
PyObject* module_borrowed_product(PyObject* /*self*/, PyObject* args); // in products.cpp

// The elements of a borrowed operand of `T` (borrow_operand's dtype index 0 or 1) as an owned tensor: asarray's copy.
// A column-major matrix (`transposed`, its columns one after the other: borrow_operand reads no other) transposed by
// tiles on the way.
template <typename T>
numerical::tensor<T> owned_copy(const borrowed_operand& operand)
{
    std::size_t count {1};
    for (const std::size_t extent : operand.shape) {
        count *= extent;
    }
    const T* const first {static_cast<const T*>(operand.data)};
    if (operand.transposed) {
        numerical::buffer<T> values(count);
        numerical::detail::transpose_into(first, operand.shape[1], operand.shape[0], values.data());
        return numerical::tensor<T> {operand.shape, std::move(values)};
    }
    numerical::buffer<T> values(first, first + count);
    return numerical::tensor<T> {operand.shape, std::move(values)};
}

// The `rows × cols` matrix of a borrowed operand of `T`, row-major, its one copy: a column-major one (`transposed`)
// transposed by tiles on the way, where asarray's Tensor of it was a second copy before the one the factorisation takes
// (order 470 on four AVX2 cores: cholesky 1070 µs, 854 from C order).
template <typename T>
numerical::matrix<T> matrix_of_operand(const borrowed_operand& operand,
                                       std::size_t             rows,
                                       std::size_t             cols)
{
    if (!operand.transposed) {
        return matrix_of_elements(static_cast<const T*>(operand.data), rows, cols);
    }
    numerical::buffer<T> values(rows * cols);
    numerical::detail::transpose_into(static_cast<const T*>(operand.data), cols, rows, values.data());
    return numerical::matrix<T> {rows, cols, std::move(values)};
}

// _borrowed_linalg(name, a[, b]) -> the answer, or NotImplemented: qr (b its mode), qr_r and qr_pivoted (b its complete
// flag) of a NumPy matrix of float64, complex128, float32 or complex64 copied into the Tensor of its dtype and given to
// the converting path's native call; cholesky (b its upper flag), solve, determinant, slogdet, inverse or expm of a square
// float64 or complex128 NumPy array read where it lies (borrow_operand), its one copy the one the factorisation takes
// in place, where asarray's Tensor was a copy before it; b, if any, of the same dtype and rank 1 or 2 (a NumPy array
// copied, or a Tensor; its rows are the solve's to check). A float32 or complex64 array is copied into the Tensor of
// its dtype the converting path's native call takes, and given to that call. NotImplemented for anything else (a
// Tensor, a stack, a shape the converting path rejects), the caller then converting: each answer is the converting path's, from the same values, and so is each error.
PyObject* module_borrowed_linalg(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// _borrowed_solve_triangular(a, b, lower, trans, unit) -> Tensor or NotImplemented: solve_triangular of a square
// float64 or complex128 NumPy array read where it lies (borrow_operand), b a Tensor or NumPy array of its dtype, rank 1
// or 2, its rows a's, copied once into the answer the solve overwrites. NotImplemented for anything else (a Tensor a,
// single precision, a shape or dtype the converting path rejects), the caller then converting: the same answer and
// the same errors either way. A NumPy a was copied into a Tensor first: order 4000 with 64 columns, M1 Pro, 14.7 ms
// where the solve takes 9.9.
PyObject* module_borrowed_solve_triangular(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// _borrowed_factor_solve(factor, piv, b, lower, trans) -> Tensor or NotImplemented: lu_solve (piv a sequence of
// interchanges) or cho_solve (piv None) of a float64 or complex128 factor and right-hand sides, each a Tensor or a NumPy
// array read where it lies, b copied once; NotImplemented for anything else, the caller then converting.
PyObject* module_borrowed_factor_solve(PyObject* /*self*/, PyObject* args); // in linalg.cpp

// A Python float, int (bool included) or complex as a rank-0 tensor of the requested dtype, into `*result`;
// false for anything else, with no error set.
inline bool asarray_from_number(PyObject* obj, std::optional<std::size_t> wanted, PyObject** result)
{
    const bool complex_in {PyComplex_CheckExact(obj) != 0};
    if (!complex_in && PyFloat_CheckExact(obj) == 0 && PyLong_Check(obj) == 0) {
        return false;
    }
    // an int read as itself, exactly (a bool alone as a bool), as NumPy reads one: OverflowError past int64
    if (PyLong_Check(obj) != 0 && (wanted == int_index || (!wanted && PyBool_Check(obj) == 0))) {
        const std::int64_t exact {PyLong_AsLongLong(obj)};
        *result = PyErr_Occurred() != nullptr ? nullptr : wrap(any_tensor {int_tensor {{}, numerical::buffer<std::int64_t> {exact}}});
        return true;
    }
    const std::complex<double> value {complex_in ? std::complex<double> {PyComplex_RealAsDouble(obj), PyComplex_ImagAsDouble(obj)}
                                                 : std::complex<double> {PyFloat_AsDouble(obj), 0.0}};
    if (PyErr_Occurred() != nullptr) { // an int too large for a double
        *result = nullptr;
        return true;
    }
    const element_type element {number_element(complex_in, PyBool_Check(obj) != 0)};
    std::size_t        out {0};
    if (!output_dtype(element, wanted, out)) {
        *result = nullptr;
        return true;
    }
    try {
        switch (out) {
            case 0: *result = wrap(any_tensor {real_tensor {{}, numerical::buffer<double> {value.real()}}}); break;
            case 1: *result = wrap(any_tensor {cplx_tensor {{}, numerical::buffer<std::complex<double>> {value}}}); break;
            case 2: *result = wrap(any_tensor {single_tensor {{}, numerical::buffer<float> {static_cast<float>(value.real())}}}); break;
            case 3: *result = wrap(any_tensor {csingle_tensor {{}, numerical::buffer<std::complex<float>> {static_cast<std::complex<float>>(value)}}}); break;
            case 4: *result = wrap(any_tensor {bool_tensor {{}, numerical::buffer<boolean> {converted<boolean>(value)}}}); break;
            default: *result = wrap(any_tensor {int_tensor {{}, numerical::buffer<std::int64_t> {converted<std::int64_t>(value.real())}}}); break;
        }
    }
    catch (...) {
        *result = set_conversion_error();
    }
    return true;
}

// The length of a list or tuple, and its element `i` (borrowed), through the stable ABI's calls.
inline Py_ssize_t sequence_length(PyObject* obj)
{
    return PyList_Check(obj) != 0 ? PyList_Size(obj) : PyTuple_Size(obj);
}

inline PyObject* sequence_item(PyObject* obj, Py_ssize_t i)
{
    return PyList_Check(obj) != 0 ? PyList_GetItem(obj, i) : PyTuple_GetItem(obj, i);
}

constexpr const char* nested_rank_refused {"setting an array element with a sequence. The requested array would exceed "
                                           "the maximum number of dimension of 64."};

// The shape of a nested list or tuple as its first elements say, down to the first that is neither (an empty one
// ends it with a zero); one level past rank_limit at most.
inline std::vector<std::size_t> nested_shape(PyObject* obj)
{
    std::vector<std::size_t> shape;
    while ((PyList_Check(obj) != 0 || PyTuple_Check(obj) != 0) && shape.size() <= rank_limit) {
        const Py_ssize_t length {sequence_length(obj)};
        shape.push_back(static_cast<std::size_t>(length));
        if (length == 0) {
            break;
        }
        obj = sequence_item(obj, 0);
    }
    return shape;
}

// The numbers of `obj`, at `depth` of `shape`, appended to `values` in C order, `complex_in` set by a complex one and
// `all_bool` cleared by one that is not a bool; false at the first thing the Python reading would treat otherwise or
// refuse (a ragged list, a number that is not a float, an int or a complex, an int too large for a double), with no
// error set.
inline bool nested_values(PyObject*                          obj,
                   const std::vector<std::size_t>&    shape,
                   std::size_t                        depth,
                   std::vector<std::complex<double>>& values,
                   bool&                              complex_in,
                   bool&                              all_bool,
                   bool&                              all_integral)
{
    if (depth < shape.size()) {
        if ((PyList_Check(obj) == 0 && PyTuple_Check(obj) == 0) || static_cast<std::size_t>(sequence_length(obj)) != shape[depth]) {
            return false;
        }
        for (std::size_t i {0}; i < shape[depth]; ++i) {
            if (!nested_values(sequence_item(obj, static_cast<Py_ssize_t>(i)), shape, depth + 1, values, complex_in, all_bool,
                               all_integral)) {
                return false;
            }
        }
        return true;
    }
    all_bool     = all_bool && PyBool_Check(obj) != 0;
    all_integral = all_integral && PyLong_Check(obj) != 0;
    if (PyComplex_Check(obj) != 0) {
        complex_in = true;
        values.emplace_back(PyComplex_RealAsDouble(obj), PyComplex_ImagAsDouble(obj));
    }
    else if (PyFloat_Check(obj) != 0 || PyLong_Check(obj) != 0) {
        values.emplace_back(PyFloat_Check(obj) != 0 ? PyFloat_AsDouble(obj) : PyLong_AsDouble(obj), 0.0);
    }
    else {
        return false;
    }
    if (PyErr_Occurred() != nullptr) { // an int too large for a double: the Python reading raises the error
        PyErr_Clear();
        return false;
    }
    return true;
}

// The ints of `obj`, at `depth` of `shape`, appended to `values` in C order, each exactly; false at the first leaf that
// is not an int, is a bool (an index's mask, read by the Python reading) or is past int64, with no error set: the
// Python reading then reads it.
inline bool nested_ints(PyObject*                        obj,
                        const std::vector<std::size_t>&  shape,
                        std::size_t                      depth,
                        numerical::buffer<std::int64_t>& values)
{
    if (depth < shape.size()) {
        if ((PyList_Check(obj) == 0 && PyTuple_Check(obj) == 0) || static_cast<std::size_t>(sequence_length(obj)) != shape[depth]) {
            return false;
        }
        for (std::size_t i {0}; i < shape[depth]; ++i) {
            if (!nested_ints(sequence_item(obj, static_cast<Py_ssize_t>(i)), shape, depth + 1, values)) {
                return false;
            }
        }
        return true;
    }
    if (PyLong_Check(obj) == 0 || PyBool_Check(obj) != 0) {
        return false;
    }
    int             overflow {0};
    const long long value {PyLong_AsLongLongAndOverflow(obj, &overflow)};
    if (overflow != 0 || PyErr_Occurred() != nullptr) {
        PyErr_Clear();
        return false;
    }
    values.push_back(value);
    return true;
}

// _asarray_nested(obj, dtype=None): a nested list or tuple of floats, ints, bools and complex numbers as a Tensor, read
// in one walk (float64, complex128 where one is complex, bool where all are, as NumPy's; int64 where asked, of ints
// alone, no bool, each exact); None for anything that reading treats otherwise, which then reads it (and raises its errors).
inline PyObject* module_asarray_nested(PyObject* /*self*/, PyObject* args, PyObject* kwds)
{
    static const char* keywords[] = {"obj", "dtype", nullptr};
    PyObject*          obj         = nullptr;
    const char*        dtype_str   = nullptr;
    if (PyArg_ParseTupleAndKeywords(args, kwds, "O|z", const_cast<char**>(keywords), &obj, &dtype_str) == 0) {
        return nullptr;
    }
    std::optional<std::size_t> wanted;
    if (dtype_str != nullptr) {
        wanted = dtype_index(dtype_str);
        if (!wanted) {
            PyErr_Format(sciforge_module_error(), "asarray: %s", unknown_dtype);
            return nullptr;
        }
    }
    if (PyList_Check(obj) == 0 && PyTuple_Check(obj) == 0) {
        Py_RETURN_NONE;
    }
    try {
        std::vector<std::size_t> shape {nested_shape(obj)};
        if (shape.size() > rank_limit) {
            PyErr_SetString(PyExc_ValueError, nested_rank_refused);
            return nullptr;
        }
        std::size_t              total {0};
        if (!element_count(shape, total)) {
            Py_RETURN_NONE;
        }
        // int64, asked or by default (Python's ints, a list of them not empty): ints alone read exactly here; asked, any
        // other leaf to the Python reading, by default to the walk below (floats, complex numbers, bools)
        if (wanted == int_index || (!wanted && total > 0)) {
            numerical::buffer<std::int64_t> ints;
            ints.reserve(total);
            if (nested_ints(obj, shape, 0, ints)) {
                return wrap(any_tensor {int_tensor {std::move(shape), std::move(ints)}});
            }
            if (wanted) {
                Py_RETURN_NONE;
            }
        }
        std::vector<std::complex<double>> values;
        values.reserve(total);
        bool complex_in {false};
        bool all_bool {true};
        bool all_integral {true};
        if (!nested_values(obj, shape, 0, values, complex_in, all_bool, all_integral)) {
            Py_RETURN_NONE;
        }
        // Bools alone, at least one, are a bool array, as NumPy's; an empty list float64. Ints with bools among them,
        // or one past int64, are the Python reading's (int64 exactly, or its OverflowError).
        const bool bools {all_bool && !values.empty()};
        if (!wanted && all_integral && !bools && !values.empty()) {
            Py_RETURN_NONE;
        }
        std::size_t out {0};
        if (!output_dtype(number_element(complex_in, bools), wanted, out)) {
            return nullptr;
        }
        const auto filled {[&values](auto element) {
            using T = decltype(element);
            numerical::buffer<T> data(values.size());
            for (std::size_t i {0}; i < values.size(); ++i) {
                if constexpr (complex_scalar<T> || std::is_same_v<T, boolean>) {
                    data[i] = converted<T>(values[i]);
                }
                else {
                    data[i] = static_cast<T>(values[i].real());
                }
            }
            return data;
        }};
        switch (out) {
            case 0: return wrap(any_tensor {real_tensor {std::move(shape), filled(double {})}});
            case 1: return wrap(any_tensor {cplx_tensor {std::move(shape), filled(std::complex<double> {})}});
            case 2: return wrap(any_tensor {single_tensor {std::move(shape), filled(float {})}});
            case 3: return wrap(any_tensor {csingle_tensor {std::move(shape), filled(std::complex<float> {})}});
            default: return wrap(any_tensor {bool_tensor {std::move(shape), filled(boolean {})}}); // int64 read in Python
        }
    }
    catch (...) {
        return set_cpp_error();
    }
}

inline PyObject* module_asarray(PyObject* /*self*/, PyObject* args, PyObject* kwds)
{
    static const char* keywords[] = {"obj", "dtype", nullptr};
    PyObject*          obj         = nullptr;
    const char*        dtype_str   = nullptr;
    if (PyArg_ParseTupleAndKeywords(args, kwds, "O|z", const_cast<char**>(keywords),
                                    &obj, &dtype_str) == 0) {
        return nullptr;
    }

    // Resolve the requested dtype up front (fail fast on an unknown name).
    std::optional<std::size_t> wanted;
    if (dtype_str != nullptr) {
        wanted = dtype_index(dtype_str);
        if (!wanted) {
            PyErr_Format(sciforge_module_error(), "asarray: %s", unknown_dtype);
            return nullptr;
        }
    }

    if (PyObject_TypeCheck(obj, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0) {
        const any_tensor* const h = as_tensor(obj);
        if (h == nullptr) {
            return nullptr;
        }
        if (!wanted || h->index() == *wanted) {
            return Py_NewRef(obj); // already the requested dtype (or none requested)
        }
        if (is_complex(*h) && (*wanted == 0 || *wanted == 2 || *wanted == int_index)) { // complex source, a real dtype requested
            PyErr_SetString(sciforge_module_error(),
                            "asarray: refusing to cast a complex tensor to a real dtype (discards the imaginary part)");
            return nullptr;
        }
        try { // another precision, real to complex with a zero imaginary part, or bool to and from a number
            return wrap(std::visit([&](const auto& t) -> any_tensor {
                                       using T = element_of_t<std::decay_t<decltype(t)>>;
                                       switch (*wanted) {
                                           case 0: if constexpr (!complex_scalar<T>) { return any_tensor {converted<double>(t)}; } break;
                                           case 1: return any_tensor {converted<std::complex<double>>(t)};
                                           case 2: if constexpr (!complex_scalar<T>) { return any_tensor {converted<float>(t)}; } break;
                                           case 3: return any_tensor {converted<std::complex<float>>(t)};
                                           case 4: return any_tensor {converted<boolean>(t)};
                                           default: if constexpr (!complex_scalar<T>) { return any_tensor {converted<std::int64_t>(t)}; } break;
                                       }
                                       return t; // unreachable: a complex source asked as a real dtype is refused above
                                   }, *h));
        }
        catch (...) {
            return set_conversion_error();
        }
    }

    PyObject* fast {nullptr};
    if (asarray_from_number(obj, wanted, &fast) || asarray_from_struct(obj, wanted, &fast)) {
        return fast;
    }

    PyObject* ai = PyObject_GetAttr(obj, interned_name<array_interface_name>()); // new ref
    if (ai == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError) != 0) { // absent; another error is the object's, raised as it is
            PyErr_SetString(sciforge_module_error(), "asarray: object exposes no __array_interface__");
        }
        return nullptr;
    }
    if (PyDict_Check(ai) == 0) {
        Py_DECREF(ai);
        PyErr_SetString(sciforge_module_error(), "asarray: __array_interface__ is not a dict");
        return nullptr;
    }

    PyObject* strides_obj = PyDict_GetItemString(ai, "strides"); // borrowed
    PyObject* typestr_obj = PyDict_GetItemString(ai, "typestr");  // borrowed
    PyObject* shape_obj   = PyDict_GetItemString(ai, "shape");    // borrowed
    PyObject* data_obj    = PyDict_GetItemString(ai, "data");     // borrowed
    if (typestr_obj == nullptr || shape_obj == nullptr || data_obj == nullptr
        || PyTuple_Check(data_obj) == 0 || PyTuple_Size(data_obj) < 1) {
        Py_DECREF(ai);
        PyErr_SetString(sciforge_module_error(), "asarray: malformed __array_interface__");
        return nullptr;
    }

    PyObject* typestr_bytes = PyUnicode_AsUTF8String(typestr_obj); // new ref
    if (typestr_bytes == nullptr) {
        Py_DECREF(ai);
        return nullptr;
    }
    const char*       typestr_chars = PyBytes_AsString(typestr_bytes);
    const std::string typestr {typestr_chars != nullptr ? typestr_chars : ""};
    Py_DECREF(typestr_bytes);

    const std::optional<element_type> element {parse_typestr(typestr)};
    if (!element) {
        Py_DECREF(ai);
        PyErr_SetString(sciforge_module_error(),
                        "asarray: unsupported typestr (bool, integers, float32/64 and complex64/128 are read)");
        return nullptr;
    }
    std::size_t out {0};
    if (!output_dtype(*element, wanted, out)) {
        Py_DECREF(ai);
        return nullptr;
    }

    std::vector<std::size_t> shape;
    if (!read_shape(shape_obj, shape)) {
        Py_DECREF(ai);
        return nullptr;
    }
    std::size_t total = 1;
    for (const std::size_t extent : shape) {
        if (extent != 0 && total > SIZE_MAX / sizeof(std::complex<double>) / extent) {
            Py_DECREF(ai);
            PyErr_SetString(sciforge_module_error(), "asarray: the shape's element count overflows");
            return nullptr;
        }
        total *= extent;
    }

    // Byte strides: the array's own (a transposed, sliced or reversed view has them), else C order.
    std::vector<Py_ssize_t> strides(shape.size());
    if (strides_obj != nullptr && strides_obj != Py_None) {
        if (PySequence_Size(strides_obj) != static_cast<Py_ssize_t>(shape.size())) {
            Py_DECREF(ai);
            PyErr_SetString(sciforge_module_error(), "asarray: strides and shape differ in length");
            return nullptr;
        }
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            PyObject* item = PySequence_GetItem(strides_obj, static_cast<Py_ssize_t>(axis)); // new ref
            strides[axis]  = item != nullptr ? PyLong_AsSsize_t(item) : -1;
            Py_XDECREF(item);
            if (PyErr_Occurred() != nullptr) {
                Py_DECREF(ai);
                return nullptr;
            }
        }
    }
    else {
        auto step = static_cast<Py_ssize_t>(element->size);
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            strides[axis] = step;
            step         *= static_cast<Py_ssize_t>(shape[axis]);
        }
    }

    void* address = PyLong_AsVoidPtr(PyTuple_GetItem(data_obj, 0));
    if (PyErr_Occurred() != nullptr) {
        Py_DECREF(ai);
        return nullptr;
    }
    // A null address holds no element: reading `total` of them from it would crash. An empty array's
    // address is never read.
    if (address == nullptr && total > 0) {
        Py_DECREF(ai);
        PyErr_SetString(sciforge_module_error(), "asarray: __array_interface__ gives a null data address");
        return nullptr;
    }

    PyObject* result {tensor_from_elements(static_cast<const unsigned char*>(address), shape, strides, total, *element, out)};
    Py_DECREF(ai);
    return result;
}


// The typestr of DLPack's dtype (native byte order), as __array_interface__ names it; empty for one not read.
inline std::string dlpack_typestr(const DLDataType& dtype)
{
    if (dtype.lanes != 1) {
        return {};
    }
    const std::size_t bytes {static_cast<std::size_t>(dtype.bits) / 8U};
    char              kind {'\0'};
    switch (dtype.code) {
        case kDLFloat: kind = 'f'; break;
        case kDLComplex: kind = 'c'; break;
        case kDLInt: kind = 'i'; break;
        case kDLUInt: kind = 'u'; break;
        case kDLBool: kind = 'b'; break;
        default: return {};
    }
    if (dtype.bits % 8U != 0U) {
        return {};
    }
    return std::string {bytes == 1 ? '|' : '='} + kind + std::to_string(bytes);
}

// _from_dlpack(capsule) -> Tensor: the elements of a DLPack capsule ("dltensor_versioned" of DLPack 1, or the
// classic "dltensor"), a CPU tensor of a dtype asarray reads, along its strides (in elements; none for C order) from
// its data and byte offset, copied into a Tensor. A capsule refused (another device, dtype or version) is left as it
// is, its producer's to free; one read is renamed "used_…", as the protocol asks of its consumer, and its deleter
// called once its elements are copied.
inline PyObject* module_from_dlpack(PyObject* /*self*/, PyObject* capsule)
{
    const bool versioned {PyCapsule_IsValid(capsule, "dltensor_versioned") != 0};
    if (!versioned && PyCapsule_IsValid(capsule, "dltensor") == 0) {
        PyErr_SetString(PyExc_TypeError, "from_dlpack: __dlpack__ gave no unused DLPack capsule");
        return nullptr;
    }
    auto* const  managed_versioned {versioned ? static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, "dltensor_versioned")) : nullptr};
    auto* const  managed_classic {versioned ? nullptr : static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"))};
    if (versioned && managed_versioned->version.major != 1U) {
        PyErr_SetString(PyExc_BufferError, "from_dlpack: a DLPack capsule of a major version other than 1");
        return nullptr;
    }
    const DLTensor& t {versioned ? managed_versioned->dl_tensor : managed_classic->dl_tensor};
    if (t.device.device_type != kDLCPU) {
        PyErr_SetString(PyExc_BufferError, "from_dlpack: a tensor on a device other than the CPU");
        return nullptr;
    }
    const std::optional<element_type> element {parse_typestr(dlpack_typestr(t.dtype))};
    if (!element) {
        PyErr_SetString(PyExc_TypeError, "from_dlpack: a dtype other than bool, integers, float32/64 and complex64/128");
        return nullptr;
    }
    std::size_t out {0};
    if (t.ndim < 0 || !output_dtype(*element, std::nullopt, out)) {
        if (PyErr_Occurred() == nullptr) {
            PyErr_SetString(PyExc_ValueError, "from_dlpack: a negative rank");
        }
        return nullptr;
    }
    const auto               rank {static_cast<std::size_t>(t.ndim)};
    std::vector<std::size_t> shape(rank);
    std::vector<Py_ssize_t>  strides(rank);
    std::size_t              total {1};
    for (std::size_t axis {0}; axis < rank; ++axis) {
        if (t.shape[axis] < 0) {
            PyErr_SetString(PyExc_ValueError, "from_dlpack: a negative extent");
            return nullptr;
        }
        shape[axis] = static_cast<std::size_t>(t.shape[axis]);
    }
    try {
        total = numerical::detail::element_count(shape.begin(), shape.end());
    }
    catch (...) {
        return set_cpp_error();
    }
    // Bytes apart (DLPack's strides count elements), each checked so that the farthest element read lies within
    // ptrdiff_t of the first: no product overflows. An empty tensor reads nothing: no stride, no address formed
    // (null plus an offset, or an extreme stride over an empty axis, is undefined), a readable byte in its place.
    constexpr auto     most {static_cast<std::uint64_t>(PTRDIFF_MAX)};
    const std::uint64_t size {element->size};
    if (total > most / size) {
        PyErr_SetString(PyExc_BufferError, "from_dlpack: more elements than an address reaches");
        return nullptr;
    }
    std::uint64_t step {size};
    std::uint64_t reach {0}; // the farthest byte an element lies from the first, over every axis
    for (std::size_t axis {rank}; total > 0 && axis-- > 0;) {
        if (t.strides == nullptr || shape[axis] < 2) { // C order, or an axis that never steps
            strides[axis] = shape[axis] < 2 ? 0 : static_cast<Py_ssize_t>(step);
        }
        else {
            const std::int64_t  given {t.strides[axis]};
            const std::uint64_t magnitude {given < 0 ? std::uint64_t {0} - static_cast<std::uint64_t>(given) : static_cast<std::uint64_t>(given)};
            if (magnitude > most / size / (shape[axis] - 1) || magnitude * size * (shape[axis] - 1) > most - reach) {
                PyErr_SetString(PyExc_BufferError, "from_dlpack: a stride past what an address reaches");
                return nullptr;
            }
            reach         += magnitude * size * (shape[axis] - 1);
            strides[axis]  = static_cast<Py_ssize_t>(given) * static_cast<Py_ssize_t>(size);
        }
        step *= shape[axis]; // within total · size, checked above
    }
    if (t.data == nullptr && total > 0) {
        PyErr_SetString(PyExc_BufferError, "from_dlpack: a null data address");
        return nullptr;
    }
    // Ours from here: renamed so that the capsule's destructor leaves it, and freed by its deleter once copied.
    if (PyCapsule_SetName(capsule, versioned ? "used_dltensor_versioned" : "used_dltensor") != 0) {
        return nullptr;
    }
    static const unsigned char nothing {0};
    const auto* const          address {total == 0 ? &nothing : static_cast<const unsigned char*>(t.data) + t.byte_offset};
    PyObject* const   result {tensor_from_elements(address, shape, strides, total, *element, out)};
    if (versioned && managed_versioned->deleter != nullptr) {
        managed_versioned->deleter(managed_versioned);
    }
    else if (!versioned && managed_classic->deleter != nullptr) {
        managed_classic->deleter(managed_classic);
    }
    return result;
}

// release_memory(): numerical::release_memory, the GIL released while it waits for the pool's workers.
inline void release_memory()
{
    const sb::scoped_gil_release unlocked {true};
    numerical::release_memory();
}

// set_num_threads(n): numerical::set_max_threads; a negative count is refused by the size_t conversion.
inline void set_num_threads(std::size_t threads)
{
    numerical::set_max_threads(threads);
}

inline std::size_t get_num_threads()
{
    return numerical::max_threads();
}

// The GEMM path as its code (numerical::gemm_path's value); a code past the last is the last.
inline int limit_gemm_path_code(int code)
{
    const int last {static_cast<int>(numerical::gemm_path::amx)};
    const int most {code < 0 ? 0 : (code > last ? last : code)};
    return static_cast<int>(numerical::limit_gemm_path(static_cast<numerical::gemm_path>(most)));
}

// numerical::set_reproducible and reproducible, whose noexcept types SciForge's dispatch does not take.
inline bool set_reproducible_mode(bool on)
{
    return numerical::set_reproducible(on);
}

inline bool reproducible_mode()
{
    return numerical::reproducible();
}

inline int gemm_path_code()
{
    return static_cast<int>(numerical::gemm_path_in_use());
}

// Whether the AMX's self-test has run in this process (always false where the AMX path is not compiled).
inline bool amx_probed()
{
#ifdef NUMERICAL_AMX_COMPILED
    return numerical::detail::amx_probed().load();
#else
    return false;
#endif
}


} // namespace numerical_binding

// caster<any_tensor> <-> the numerical.Tensor heap type: the m.def functions take and return Tensors through it. Every
// one of them computes, so a bool tensor is refused there (TypeError), as numeric_tensor refuses it for the .raw ones;
// the Tensor's own methods and properties unwrap it themselves, bool included.
namespace sciforge::binding {
template <>
struct caster<numerical_binding::any_tensor>
{
    static numerical_binding::any_tensor& from_python(PyObject* obj)
    {
        numerical_binding::any_tensor& v = class_unwrap<numerical_binding::any_tensor>(obj);
        if (numerical_binding::is_bool(v)) {
            throw cast_error("a bool tensor has no arithmetic: convert it first, as t.astype(\"float64\")");
        }
        if (numerical_binding::is_int(v)) {
            throw cast_error("an int64 tensor is not taken here: convert it first, as t.astype(\"float64\")");
        }
        return v;
    }
    static PyObject* to_python(numerical_binding::any_tensor value)
    {
        return numerical_binding::wrap(std::move(value));
    }
};
} // namespace sciforge::binding

#endif // NUMERICAL_PYTHON_BINDING_HPP
