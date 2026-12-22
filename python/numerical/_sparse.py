"""Sparse arrays: numerical.sparse's coo_array, csr_array and csc_array, and the functions that build them, as
scipy.sparse's, on Tensors. The arrays by compressed rows or columns are canonical: the indices of each line in order, no
position twice."""

import itertools as _itertools
import math as _math
import numbers as _numbers
import operator as _operator
import types as _types
import warnings as _warnings

import numerical as _nl
from numerical import _numerical
from numerical._linear_operator import _dtype_name, _number


class SparseWarning(Warning):
    """A warning of the sparse arrays."""


class SparseEfficiencyWarning(SparseWarning):
    """An operation whose answer is mostly not zero."""


_NAMES = {"csr": "Compressed Sparse Row", "csc": "Compressed Sparse Column", "coo": "COOrdinate"}
_PLUS, _MINUS, _TIMES, _MAXIMUM, _MINIMUM, _UNEQUAL, _LESS, _GREATER = range(8)  # numerical::sparse_operation's


def _integers(values):
    """`values` as an int64 vector."""
    values = _nl.asarray(values)
    if values.dtype != "int64":
        if values.size and not (values.dtype == "bool" or _nl.all(values == _nl.trunc(values))):
            raise ValueError("indices must be integers")
        values = _nl.asarray(values, dtype="int64") if values.dtype == "bool" else values.astype("int64")
    return _nl.reshape(values, (-1,))


def _arithmetic(values):
    """`values` in a dtype that has an arithmetic: a bool vector in int64."""
    return _nl.asarray(values, dtype="int64") if values.dtype == "bool" else values


def _of_dtype(values, dtype):
    """`values` in `dtype`, whether each is not zero for bool; a complex vector's refused for a real dtype, as asarray's."""
    if values.dtype == dtype:
        return values
    if dtype == "bool":
        return values != 0
    return _nl.asarray(values, dtype=dtype) if values.dtype in ("bool", "int64") else values.astype(dtype)


def _is_complex(dtype):
    return dtype in ("complex64", "complex128")


def _ordered(*dtypes):
    """Refuses a complex dtype, whose numbers have no order here."""
    if any(map(_is_complex, dtypes)):
        raise TypeError("a complex sparse array has no order: compare with == or !=, or compare the real parts")


def _native(function, *args):
    """`function` of the extension, its refusals of shapes and indices ValueErrors."""
    try:
        return function(*args)
    except _nl.error as refused:
        raise _nl._ShapeError(*refused.args) from None


def _extents(shape, ranks=(1, 2)):
    """`shape` as a tuple of integers no less than 0, of one of the ranks."""
    if isinstance(shape, _numbers.Integral):
        shape = (shape,)
    extents = tuple(_operator.index(n) for n in shape)
    if len(extents) not in ranks:
        raise ValueError(f"shape must be a {' or '.join(f'{rank}' for rank in ranks)}-tuple of positive integers")
    if any(n < 0 for n in extents):
        raise ValueError("'shape' elements cannot be negative")
    return extents


def _is_shape(value):
    return isinstance(value, tuple) and len(value) in (1, 2) and all(isinstance(n, _numbers.Integral) for n in value)


def issparse(x):
    """Whether `x` is a sparse array of :mod:`numerical.sparse`, as ``scipy.sparse.issparse``.

    Examples:
        >>> from numerical.sparse import csr_array, issparse
        >>> issparse(csr_array([[1.0, 0.0]])), issparse([[1.0, 0.0]])
        (True, False)
    """
    return isinstance(x, sparray)


def _foreign(x):
    """Whether `x` is a sparse array of another library, scipy.sparse's."""
    return hasattr(x, "tocoo") and not isinstance(x, sparray)


def _operand(x):
    """An operand as one of these arrays, a Python number or a Tensor; NotImplemented for what none is read from."""
    if isinstance(x, sparray):
        return x
    if _foreign(x):
        return coo_array(x)
    number = _number(x)
    if number is not None:
        return number
    try:
        return _nl.asarray(x)
    except TypeError:
        return NotImplemented


class sparray:
    """The base class of the sparse arrays, for ``isinstance``, as ``scipy.sparse.sparray``."""

    __array_ufunc__ = None  # NumPy's operators leave their answer to this class's
    __array_priority__ = 10.1
    __class_getitem__ = classmethod(_types.GenericAlias)
    __hash__ = None
    _ranks = (1, 2)
    format = "und"

    def __init__(self, arg1, shape=None, dtype=None, copy=False, *, maxprint=None):
        del copy  # a Tensor is immutable: nothing to protect
        self.maxprint = 50 if maxprint is None else maxprint
        dtype = None if dtype is None else _dtype_name(dtype)
        if type(self) is sparray:
            raise ValueError("This class is not intended to be instantiated directly.")
        if isinstance(arg1, sparray) or _foreign(arg1):
            found = arg1 if isinstance(arg1, sparray) else _from_scipy(arg1)
            if shape is not None and _extents(shape) != found.shape:
                raise ValueError(f"inconsistent shapes: {_extents(shape)} != {found.shape}")
            self._take(found)
        elif _is_shape(arg1):
            self._empty(_extents(arg1, self._ranks), dtype or "float64")
        elif isinstance(arg1, tuple) and len(arg1) in (2, 3):
            self._from_parts(arg1, shape)
        elif _number(arg1) is not None:
            raise ValueError("scipy sparse array classes do not support instantiation from a scalar")
        else:
            dense = _nl.asarray(arg1)
            if len(dense.shape) not in self._ranks:
                raise ValueError(f"{self.format.upper()} arrays don't support {len(dense.shape)}D input. Use 2D")
            if shape is not None and _extents(shape) != dense.shape:
                raise ValueError(f"inconsistent shapes: {_extents(shape)} != {dense.shape}")
            places = _nl.nonzero(dense)
            self._take(coo_array._of(places, dense[places] if dense.size else _nl.zeros(0, dtype=dense.dtype), dense.shape))
        if dtype is not None and self.dtype != dtype:
            self.data = _of_dtype(self.data, dtype)

    # -- what each format defines ------------------------------------------------------------------------------------

    def _empty(self, shape, dtype):
        self._take(coo_array._of(tuple(_nl.zeros(0, dtype="int64") for _ in shape), _nl.zeros(0, dtype=dtype), shape))

    # -- the array itself --------------------------------------------------------------------------------------------

    @property
    def shape(self):
        """The extents."""
        return self._shape

    @property
    def ndim(self):
        """The number of axes, 1 or 2."""
        return len(self._shape)

    @property
    def dtype(self):
        """The dtype of the elements."""
        return self._data.dtype

    @property
    def data(self):
        """The elements stored, a Tensor; another vector of as many may be put in its place."""
        return self._data

    @data.setter
    def data(self, values):
        values = _nl.asarray(values)
        if values.shape != self._data.shape:
            raise ValueError(f"data must be a vector of the {self._data.shape[0]} elements stored, not of shape {values.shape}")
        self._data = values

    @property
    def nnz(self):
        """The number of elements stored, zeros given included."""
        return self._data.shape[0]

    size = nnz

    def count_nonzero(self, axis=None):
        """The elements that are not zero, of the whole array or along `axis`."""
        count = csr_array._like(self, self._data != 0).sum(axis=axis)
        return count.item() if axis is None else count

    def __len__(self):
        raise TypeError("sparse array length is ambiguous; use getnnz() or shape[0]")

    def __bool__(self):
        if self.shape == (1, 1):
            return self.nnz != 0
        raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().")

    def __iter__(self):
        return (self[k] for k in range(self.shape[0]))

    def __repr__(self):
        return (f"<{_NAMES[self.format]} sparse array of dtype '{self.dtype}'\n"
                f"\twith {self.nnz} stored elements and shape {self.shape}>")

    def __str__(self):
        if not self.nnz:
            return repr(self)
        whole = self.tocoo()
        lines = [f"  {place}\t{value}" for place, value in zip(zip(*(c.tolist() for c in whole.coords)), whole.data.tolist())]
        if len(lines) > self.maxprint:
            half = self.maxprint // 2
            lines = [*lines[:half], "  :\t:", *lines[len(lines) - (self.maxprint - half):]]
        return "\n".join([repr(self), "  Coords\tValues", *lines])

    def __setitem__(self, key, value):
        raise TypeError("a sparse array's elements are not assigned one by one: build it from its triplets (coo_array), or combine arrays")

    # -- formats -----------------------------------------------------------------------------------------------------

    def asformat(self, format, copy=False):
        """The array in `format`, ``'csr'``, ``'csc'`` or ``'coo'``; itself for its own or None."""
        if format is None or format == self.format:
            return self.copy() if copy else self
        if format not in _FORMATS:
            raise ValueError(f"Format {format} is unknown.")
        return _FORMATS[format](self)

    def tocsr(self, copy=False):
        """The array by compressed rows."""
        return self.asformat("csr", copy)

    def tocsc(self, copy=False):
        """The array by compressed columns."""
        return self.asformat("csc", copy)

    def tocoo(self, copy=False):
        """The array by the position of each element."""
        return self.asformat("coo", copy)

    def copy(self):
        """Another array of the same elements."""
        return type(self)(self)

    def toarray(self, order=None, out=None):
        """The array in full, a Tensor."""
        del order
        if out is not None:
            raise TypeError("a Tensor is immutable: toarray answers a new one, `out` is not taken")
        a = self.tocsr()
        dense = _numerical._csr_dense(a._minor, *a._numeric())
        return _nl.reshape(_of_dtype(dense, "bool") if self.dtype == "bool" else dense, self.shape)

    todense = toarray

    def astype(self, dtype, casting="unsafe", copy=True):
        """The array in `dtype`."""
        dtype = _dtype_name(dtype)
        if casting != "unsafe" and not _nl.can_cast(self.dtype, dtype, casting):
            raise TypeError(f"Cannot cast array data from {self.dtype} to {dtype} according to the rule '{casting}'")
        return self._with(_of_dtype(self._data, dtype))

    def reshape(self, *shape, order="C", copy=False):
        """The array in another shape, by the position of each element in row-major order (``'F'``: column-major)."""
        del copy
        shape = shape[0] if len(shape) == 1 and not isinstance(shape[0], _numbers.Integral) else shape
        extents = [_operator.index(n) for n in shape]
        count = _math.prod(self.shape)
        if extents.count(-1) > 1:
            raise ValueError("can only specify one unknown dimension")
        if -1 in extents:
            known = -_math.prod(extents)
            if known == 0 or count % known:
                raise ValueError(f"cannot reshape array of size {count} into shape {tuple(extents)}")
            extents[extents.index(-1)] = count // known
        extents = _extents(extents)
        if _math.prod(extents) != count:
            raise ValueError(f"cannot reshape array of size {count} into shape {extents}")
        if order not in ("C", "F"):
            raise ValueError("'order' must be 'C' or 'F'")
        if extents == self.shape:
            return self
        whole = self.tocoo()
        axes = range(self.ndim) if order == "C" else reversed(range(self.ndim))
        flat = _nl.zeros(self.nnz, dtype="int64")
        for axis in axes:
            flat = flat * self.shape[axis] + whole.coords[axis]
        coords = [None] * len(extents)
        for axis in reversed(range(len(extents))) if order == "C" else range(len(extents)):
            extent = max(extents[axis], 1)
            coords[axis] = flat % extent
            flat = flat // extent
        return coo_array._of(tuple(coords), self._data_in_order(whole), extents)

    @staticmethod
    def _data_in_order(whole):
        return whole.data

    def transpose(self, axes=None, copy=False):
        """The transpose; of an array of one axis, itself."""
        del copy
        if axes is not None and tuple(axes) != (1, 0):
            raise ValueError("Sparse arrays do not support an 'axes' parameter because swapping dimensions is the only logical permutation.")
        return self._turned() if self.ndim == 2 else self

    @property
    def T(self):
        """The transpose."""
        return self.transpose()

    @property
    def mT(self):
        """The transpose of an array of two axes."""
        if self.ndim < 2:
            raise ValueError(f"Array must be at least 2-dimensional, but it is {self.ndim}-D")
        return self.transpose()

    def nonzero(self):
        """The positions of the elements that are not zero, row after row, an int64 Tensor for each axis."""
        whole = self.tocoo() if self.format != "csc" else self.tocsr().tocoo()
        kept = whole.data != 0
        return tuple(c[kept] for c in whole.coords)

    # -- arithmetic --------------------------------------------------------------------------------------------------

    def _lines(self):
        """This array by compressed rows, or columns where it is by those."""
        return self if self.format in ("csr", "csc") else self.tocsr()

    def _combined(self, operation, other):
        """`self op other` for two sparse arrays of one shape, in the format of this one."""
        a = self._lines()
        b = other.asformat(a.format)
        logical = operation >= _UNEQUAL
        dtype = _nl.result_type(a.dtype, b.dtype)
        parts = [(m._offsets, m._indices, _arithmetic(_of_dtype(m._data, dtype))) for m in (a, b)]
        offsets, indices, values = _native(_numerical._csr_combined, operation, a._minor, *parts[0], *parts[1])
        return type(a)._canonical(offsets, indices, _of_dtype(values, "bool" if logical else dtype), a.shape)

    def _sum(self, other, operation, reflected=False):
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        verb = "adding a nonzero scalar to" if operation == _PLUS else "subtracting a nonzero scalar from"
        if isinstance(other, _numbers.Number):
            if other == 0:
                return -self if reflected and operation == _MINUS else self.copy()
            if reflected and operation == _MINUS:
                raise NotImplementedError("subtracting a sparse array from a nonzero scalar is not supported")
            raise NotImplementedError(f"{verb} a sparse array is not supported")
        if isinstance(other, sparray):
            if other.shape != self.shape:
                raise ValueError("inconsistent shapes")
            return self._combined(operation, other)
        dense, other = self.toarray(), _nl.broadcast_to(other, self.shape)
        dtype = _nl.result_type(dense.dtype, other.dtype)
        dense, other = _arithmetic(dense), _arithmetic(other)
        return _of_dtype(dense + other if operation == _PLUS else other - dense if reflected else dense - other, dtype)

    def __add__(self, other):
        return self._sum(other, _PLUS)

    __radd__ = __add__

    def __sub__(self, other):
        return self._sum(other, _MINUS)

    def __rsub__(self, other):
        return self._sum(other, _MINUS, reflected=True)

    def __neg__(self):
        if self.dtype == "bool":
            raise NotImplementedError("negating a boolean sparse array is not supported")
        return self._with(-self._data)

    def __pos__(self):
        return self.copy()

    def __abs__(self):
        return self.copy() if self.dtype == "bool" else self._with(_nl.abs(self._data))

    def __round__(self, ndigits=0):
        return self._with(_nl.round(self._data, ndigits))

    def multiply(self, other):
        """The product element by element with a number, a sparse array or a dense one, broadcast."""
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if isinstance(other, _numbers.Number):
            if self.dtype == "bool" and isinstance(other, bool):
                return self._with(self._data & other)
            return self._with(_arithmetic(self._data) * other)
        shape = _nl.broadcast_shapes(self.shape, other.shape)
        if len(shape) > 2:
            raise ValueError("inconsistent shapes: >2D multiply() does not yet support broadcasting")
        a = self._broadcast(shape)
        if isinstance(other, sparray):
            return (a if self.shape == other.shape else a.tocsr())._combined(_TIMES, other._broadcast(shape))
        whole = a.tocoo()
        beside = _nl.broadcast_to(other, shape)[whole.coords] if whole.nnz else _nl.zeros(0, dtype=other.dtype)
        if whole.dtype == beside.dtype == "bool":
            return whole._with(whole.data & beside)
        return whole._with(_arithmetic(whole.data) * _arithmetic(beside))

    def _broadcast(self, shape):
        """This array stretched to `shape`, a line repeated along each axis of extent 1."""
        if self.shape == shape:
            return self
        whole = self.reshape((1,) * (len(shape) - self.ndim) + self.shape).tocoo()
        coords, data = list(whole.coords), whole.data
        for axis, (have, want) in enumerate(zip(whole.shape, shape)):
            if have != want:
                count = data.shape[0]
                coords = [_nl.tile(c, want) for c in coords]
                coords[axis] = _nl.repeat(_nl.arange(want), count)
                data = _nl.tile(data, want)
        return coo_array._of(tuple(coords), data, shape)

    def __mul__(self, other):
        return self.multiply(other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if isinstance(other, _numbers.Number):
            real = self if _is_complex(self.dtype) else self.astype("float64")
            return real._with(real._data * _nl.true_divide(1.0, other).item())
        if isinstance(other, sparray):
            if other.shape != self.shape:
                raise ValueError("inconsistent shapes")
            return _nl.true_divide(_arithmetic(self.toarray()), _arithmetic(other.toarray()))
        return self.multiply(_nl.true_divide(1, _arithmetic(other)))

    def __pow__(self, n):
        return self.power(n)

    def power(self, n, dtype=None):
        """Each element to the power `n`, a number that is not zero."""
        exponent = _number(n)
        if exponent is None:
            raise NotImplementedError("input is not scalar")
        if not exponent:
            raise NotImplementedError("zero power is not supported as it would densify the matrix.\n"
                                      "Use `np.ones(A.shape, dtype=A.dtype)` for this case.")
        a = self if dtype is None else self.astype(dtype)
        return a._with(_arithmetic(a._data) ** exponent)

    def dot(self, other):
        """The product with a number, or the matrix product."""
        return self * other if _number(other) is not None else self @ other

    def __matmul__(self, other):
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if isinstance(other, _numbers.Number):
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        inner = self.shape[-1]
        refusal = f"matmul: dimension mismatch with signature (n,k={inner}),(k={other.shape[0]},m)->(n,m)"
        if other.ndim > 2:
            raise ValueError("could not interpret dimensions")
        if other.shape[0] != inner:
            raise ValueError(refusal)
        dtype = _nl.result_type(self.dtype, other.dtype)
        if isinstance(other, sparray):
            return self._times_sparse(other, dtype)
        a = self._lines()
        values, x = (_arithmetic(_of_dtype(v, dtype)) for v in (a._data, other))
        by_columns = a.format == "csc"
        minor = a._minor
        y = _native(_numerical._csr_times, by_columns, minor, a._offsets, a._indices, values, x)
        y = _of_dtype(y, dtype)
        return y if self.ndim == 2 else y[0]

    def _times_sparse(self, other, dtype):
        """The product with a sparse array, by the lines of this one's format."""
        by_columns = self.format == "csc" and other.ndim == 2
        a, b = self.asformat("csc" if by_columns else "csr"), other
        if b.ndim == 1:
            b = b.reshape((-1, 1))
        b = b.asformat(a.format)
        left, right = (b, a) if by_columns else (a, b)
        parts = [(m._minor, m._offsets, m._indices, _arithmetic(_of_dtype(m._data, dtype))) for m in (left, right)]
        offsets, indices, values = _native(_numerical._csr_product, *parts[0], *parts[1])
        shape = (a._matrix_shape[0], b._matrix_shape[1])
        found = type(a)._canonical(offsets, indices, _of_dtype(values, dtype), shape)
        if self.ndim == other.ndim == 2:
            return found
        extents = self.shape[:-1] + other.shape[1:]
        return found.reshape(extents) if extents else found.toarray()[0, 0]

    def __rmatmul__(self, other):
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if isinstance(other, _numbers.Number):
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        found = self.T @ (other.T if other.ndim < 3 else other)
        return found.T

    # -- comparisons -------------------------------------------------------------------------------------------------

    def _compared(self, other, compare, symbol, operation, reflected=False):
        """`self compare other`: over the elements stored where a zero compared with a zero (or with the number) is False,
        by `operation` between two sparse arrays, `reflected` its operands; in full elsewhere."""
        other = _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if symbol not in ("==", "!="):
            _ordered(self.dtype, _nl.asarray(other).dtype if isinstance(other, _numbers.Number) else other.dtype)
        if isinstance(other, _numbers.Number):
            if other != other and symbol != "!=":
                return type(self)(self.shape, dtype="bool")
            if not compare(0, other):
                a = self._lines()
                return a._with(compare(a._data, other))._pruned()
            _warnings.warn(f"Comparing a sparse matrix with {other} using {symbol} is inefficient. Try using {_OPPOSITE[symbol]} "
                           "instead.", SparseEfficiencyWarning, stacklevel=3)
            return type(self if other != other else self._lines())(compare(self.toarray(), other))
        if isinstance(other, sparray):
            if other.shape != self.shape:
                if symbol in ("==", "!="):
                    return symbol == "!="
                raise ValueError("inconsistent shape")
            if operation is not None:
                return other._combined(operation, self) if reflected else self._combined(operation, other)
            _warnings.warn(f"Comparing two sparse matrices using {symbol} is inefficient. Try using {_OPPOSITE[symbol]} instead.",
                           SparseEfficiencyWarning, stacklevel=3)
            return type(self._lines())(compare(self.toarray(), other.toarray()))
        return compare(self.toarray(), other)

    def __eq__(self, other):
        return self._compared(other, _operator.eq, "==", None)

    def __ne__(self, other):
        return self._compared(other, _operator.ne, "!=", _UNEQUAL)

    def __lt__(self, other):
        return self._compared(other, _operator.lt, "<", _LESS)

    def __gt__(self, other):
        return self._compared(other, _operator.gt, ">", _GREATER)

    def __le__(self, other):
        return self._compared(other, _operator.le, "<=", None)

    def __ge__(self, other):
        return self._compared(other, _operator.ge, ">=", None)

    def _greatest(self, other, function, operation):
        other = _operand(other)
        if other is NotImplemented:
            raise NotImplementedError("maximum or minimum with an unrecognized array type is not supported")
        _ordered(self.dtype, _nl.asarray(other).dtype if isinstance(other, _numbers.Number) else other.dtype)
        if isinstance(other, _numbers.Number):
            if other == 0 or function(0.0, other).item() == 0:
                a = self._lines()
                return a._with(function(_arithmetic(a._data), other))._pruned()
            sign = "positive" if operation == _MAXIMUM else "negative"
            _warnings.warn(f"Taking {function.__name__} with a {sign} number results in a dense matrix.", SparseEfficiencyWarning, stacklevel=3)
            return type(self)(function(_arithmetic(self.toarray()), other))
        if isinstance(other, sparray):
            if self.shape != other.shape:
                raise ValueError(f"inconsistent shapes self.shape={self.shape!r} other.shape={other.shape!r}")
            return self._combined(operation, other)
        return _of_dtype(function(_arithmetic(self.toarray()), _arithmetic(other)), _nl.result_type(self.dtype, other.dtype))

    def maximum(self, other):
        """The greater of each element and `other`'s: a number, a sparse array or a dense one."""
        return self._greatest(other, _nl.maximum, _MAXIMUM)

    def minimum(self, other):
        """The lesser of each element and `other`'s: a number, a sparse array or a dense one."""
        return self._greatest(other, _nl.minimum, _MINIMUM)

    # -- reductions --------------------------------------------------------------------------------------------------

    def _axis(self, axis):
        """`axis` from 0, or None for every one."""
        if axis is None:
            return None
        axes = axis if isinstance(axis, tuple) else (axis,)
        found = set()
        for k in axes:
            k = _operator.index(k)
            if not -self.ndim <= k < self.ndim:
                raise ValueError("axis out of range")
            found.add(k % self.ndim)
        if len(found) != len(axes):
            raise ValueError("duplicate value in 'axis'")
        return None if len(found) == self.ndim else found.pop()

    def sum(self, axis=None, dtype=None, out=None):
        """The sum of every element, or along `axis`, a Tensor; the integers' and bools' in int64."""
        if out is not None:
            raise TypeError("a Tensor is immutable: sum answers a new one, `out` is not taken")
        a = self if dtype is None else self.astype(dtype)
        axis = a._axis(axis)
        values = _arithmetic(a._data)
        if axis is None:
            found = _nl.sum(values)
        else:
            ones = _nl.ones(a.shape[axis], dtype=values.dtype)
            found = a._with(values) @ ones if axis == 1 else a._with(values).T @ ones
        return found if dtype is None else _of_dtype(found, _dtype_name(dtype))

    def mean(self, axis=None, dtype=None, out=None):
        """The mean of every element, or along `axis`, the zeros counted."""
        number = self._axis(axis)
        count = _math.prod(self.shape) if number is None else self.shape[number]
        real = self.astype("float64") if self.dtype in ("bool", "int64") else self
        found = (real * (1.0 / count if count else _math.nan)).sum(axis=axis, out=out)
        return found if dtype is None else _of_dtype(found, _dtype_name(dtype))

    def _extreme(self, axis, out, name, largest, stored_only, skip_nan):
        """The extremes and their places along `axis`, one Tensor each, or of the whole array."""
        place = name.startswith("arg")
        _ordered(self.dtype)
        if out is not None:
            raise ValueError(f"Sparse {name if place else 'min/max'} does not support an 'out' parameter.")
        axis = self._axis(axis)
        if 0 in (self.shape if axis is None else (self.shape[axis],)):
            raise ValueError("zero-size array to reduction operation" if not place else f"Cannot apply {name} to an empty matrix."
                             if axis is None else f"Cannot apply {name} along a zero-sized dimension.")
        if place and stored_only and axis is None and not self.nnz:
            raise ValueError(f"Cannot apply {name} to zero matrix when explicit=True.")
        a = self.reshape((1, -1)).tocsr() if axis is None or self.ndim == 1 else self.tocsc() if axis == 0 else self.tocsr()
        return axis, *_numerical._csr_extremes(largest, stored_only, skip_nan, a._minor, *a._numeric())

    def _extreme_values(self, axis, out, name, largest, explicit, skip_nan=False):
        axis, values, _ = self._extreme(axis, out, name, largest, explicit, skip_nan)
        values = _of_dtype(values, self.dtype)
        return values[0] if axis is None else coo_array(values)

    def max(self, axis=None, out=None, *, explicit=False):
        """The greatest element, or along `axis` a sparse array; with `explicit` of the elements stored only."""
        return self._extreme_values(axis, out, "max", True, explicit)

    def min(self, axis=None, out=None, *, explicit=False):
        """The least element, or along `axis` a sparse array; with `explicit` of the elements stored only."""
        return self._extreme_values(axis, out, "min", False, explicit)

    def nanmax(self, axis=None, out=None, *, explicit=False):
        """:meth:`max`, a NaN passed over beside a number."""
        return self._extreme_values(axis, out, "max", True, explicit, True)

    def nanmin(self, axis=None, out=None, *, explicit=False):
        """:meth:`min`, a NaN passed over beside a number."""
        return self._extreme_values(axis, out, "min", False, explicit, True)

    def _place(self, axis, out, name, largest, explicit):
        axis, _, places = self._extreme(axis, out, name, largest, explicit, False)
        return places[0].item() if axis is None else places

    def argmax(self, axis=None, out=None, *, explicit=False):
        """The place of the first greatest element, in the whole array laid out row after row or along `axis`."""
        return self._place(axis, out, "argmax", True, explicit)

    def argmin(self, axis=None, out=None, *, explicit=False):
        """The place of the first least element, in the whole array laid out row after row or along `axis`."""
        return self._place(axis, out, "argmin", False, explicit)

    def diagonal(self, k=0):
        """The diagonal `k` above the main one, a Tensor."""
        rows, cols = self._matrix_shape
        if k <= -rows or k >= cols:
            return _nl.zeros(0, dtype=self.dtype)
        count = min(rows + min(k, 0), cols - max(k, 0))
        steps = _nl.arange(count)
        return self.tocsr()._sampled(steps + max(-k, 0), steps + max(k, 0))

    def trace(self, offset=0):
        """The sum of the diagonal `offset`."""
        return _nl.sum(_arithmetic(self.diagonal(offset)))

    @property
    def _matrix_shape(self):
        """The shape as a matrix's, a vector's one row."""
        return self._shape if self.ndim == 2 else (1, self._shape[0])

    # -- elements ----------------------------------------------------------------------------------------------------

    def conjugate(self, copy=True):
        """The array of the elements' conjugates."""
        del copy
        return self._with(_nl.conj(self._data))

    conj = conjugate

    @property
    def real(self):
        """The array of the elements' real parts."""
        return self._with(_nl.real(self._data) if _is_complex(self.dtype) else self._data)

    @property
    def imag(self):
        """The array of the elements' imaginary parts."""
        return self._with(_nl.imag(self._data) if _is_complex(self.dtype) else _nl.zeros_like(self._data))

    def eliminate_zeros(self):
        """Take the elements that are zero out of those stored, in place."""
        self._take(self._pruned())

    def setdiag(self, values, k=0):
        """Put `values`, a number or a vector, on the diagonal `k`, in place."""
        rows, cols = self.shape
        if (k > 0 and k >= cols) or (k < 0 and -k >= rows):
            raise ValueError("k exceeds array dimensions")
        count = min(rows + min(k, 0), cols - max(k, 0))
        values = _of_dtype(_nl.asarray(values), self.dtype)
        values = _nl.broadcast_to(values, (count,)) if not values.shape else values[:count]
        steps = _nl.arange(values.shape[0])
        whole = self.tocoo()
        row, col = whole.coords
        kept = (col - row != k) | (_nl.minimum(row, col) >= values.shape[0])
        self._take(coo_array._of((_nl.concat([row[kept], steps + max(-k, 0)]), _nl.concat([col[kept], steps + max(k, 0)])),
                                 _nl.concat([whole.data[kept], values]), self.shape))

    # -- indexing ----------------------------------------------------------------------------------------------------

    def __getitem__(self, key):
        return self.tocsr()._chosen(key, coo_array)


def _of_data(function):
    def method(self):
        return self._with(function(_arithmetic(self._data)))
    method.__name__ = function.__name__
    method.__doc__ = f"``numerical.{function.__name__}`` of each element."
    return method


for _function in (_nl.sin, _nl.tan, _nl.asin, _nl.atan, _nl.sinh, _nl.tanh, _nl.asinh, _nl.atanh, _nl.rint, _nl.sign, _nl.expm1, _nl.log1p,
                  _nl.deg2rad, _nl.rad2deg, _nl.floor, _nl.ceil, _nl.trunc, _nl.sqrt):
    _method = _of_data(_function)
    setattr(sparray, {"asin": "arcsin", "atan": "arctan", "asinh": "arcsinh", "atanh": "arctanh"}.get(_function.__name__, _function.__name__), _method)
del _function, _method

_OPPOSITE = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}


def _from_scipy(x):
    """One of scipy.sparse's arrays or matrices as a coo_array."""
    whole = x.tocoo()
    coords = whole.coords if hasattr(whole, "coords") else (whole.row, whole.col)
    if len(whole.shape) > 2:
        raise ValueError(f"arrays of {len(whole.shape)} axes are not supported: 1 or 2")
    return coo_array._of(tuple(_integers(c) for c in coords), _nl.asarray(whole.data, dtype=_dtype_name(whole.dtype)), tuple(whole.shape))


class coo_array(sparray):
    """A sparse array by the position of each element, as ``scipy.sparse.coo_array``, of one or two axes: positions may
    repeat, their elements then summed by the conversions.

    Args:
        arg1: ``(data, (row, col))``, the elements and their positions (``(data, (index,))`` for one axis); a shape, for an
            array of zeros; a dense array; or another sparse array, scipy.sparse's too.
        shape: The extents; by default one more than the greatest indices.
        dtype: The elements' dtype; by default their own.
        copy: Accepted for SciPy's signature; ignored.
        maxprint: The most elements ``str`` shows.

    `coords` holds the index of each element along each axis, a tuple of int64 Tensors.

    Examples:
        >>> from numerical.sparse import coo_array
        >>> a = coo_array(([1.0, 2.0, 3.0], ([0, 1, 1], [2, 0, 0])), shape=(2, 3))
        >>> a.nnz, a.toarray()
        (3, numerical.Tensor([[0.0, 0.0, 1.0],
                             [5.0, 0.0, 0.0]], dtype=float64))
    """

    format = "coo"

    @classmethod
    def _of(cls, coords, data, shape):
        """The array of these int64 vectors and elements, trusted."""
        self = cls.__new__(cls)
        self.maxprint = 50
        self.coords, self._data, self._shape = coords, data, shape
        return self

    def _take(self, other):
        whole = other if other.format == "coo" else other._by_position()
        self.coords, self._data, self._shape = whole.coords, whole._data, whole._shape

    def _with(self, data):
        return coo_array._of(self.coords, data, self._shape)

    def _from_parts(self, parts, shape):
        try:
            data, coords = parts
            coords = tuple(_integers(c) for c in coords)
        except (TypeError, ValueError) as refused:
            raise TypeError("invalid input format") from refused
        data = _nl.reshape(_nl.asarray(data), (-1,))
        if len(coords) not in self._ranks:
            raise ValueError(f"arrays of {len(coords)} axes are not supported: 1 or 2")
        if shape is None:
            if not data.shape[0]:
                raise ValueError("cannot infer dimensions from zero sized index arrays")
            shape = tuple(_nl.max(c).item() + 1 for c in coords)
        shape = _extents(shape)
        if len(shape) != len(coords):
            raise ValueError(f"mismatching number of index arrays for shape; got {len(coords)}, expected {len(shape)}")
        for axis, (indices, extent) in enumerate(zip(coords, shape)):
            if indices.shape != data.shape:
                raise ValueError("all index and data arrays must have the same length")
            if data.shape[0]:
                if _nl.max(indices).item() >= extent:
                    raise ValueError(f"axis {axis} index {_nl.max(indices).item()} exceeds matrix dimension {extent}")
                if _nl.min(indices).item() < 0:
                    raise ValueError(f"negative axis {axis} index: {_nl.min(indices).item()}")
        self.coords, self._data, self._shape = coords, data, shape

    @property
    def row(self):
        """The row of each element (0 in an array of one axis)."""
        return self.coords[0] if self.ndim == 2 else _nl.zeros_like(self.coords[0])

    @property
    def col(self):
        """The column of each element."""
        return self.coords[-1]

    @property
    def has_canonical_format(self):
        """Whether the positions are in row-major order, none twice."""
        flat = self.row * self._matrix_shape[1] + self.col
        return bool(_nl.all(flat[1:] > flat[:-1]))

    def sum_duplicates(self):
        """Put the elements in row-major order, those of one position summed, in place."""
        self._take(self.tocsr())

    def _pruned(self):
        kept = self._data != 0
        return coo_array._of(tuple(c[kept] for c in self.coords), self._data[kept], self._shape)

    def _turned(self):
        return coo_array._of(self.coords[::-1], self._data, self._shape[::-1])


class _Compressed(sparray):
    """The arrays by compressed lines: `_offsets`, `_indices` and `_data`, canonical."""

    @classmethod
    def _canonical(cls, offsets, indices, data, shape):
        """The array of these canonical parts, trusted."""
        self = cls.__new__(cls)
        self.maxprint = 50
        self._offsets, self._indices, self._data, self._shape = offsets, indices, data, shape
        return self

    def _with(self, data):
        return type(self)._canonical(self._offsets, self._indices, data, self._shape)

    def _numeric(self):
        """The three parts as the extension takes them."""
        return self._offsets, self._indices, _arithmetic(self._data)

    def _take(self, other):
        if other.format != self.format:
            other = other._compressed(type(self)) if other.format == "coo" else other._other()
        self._offsets, self._indices, self._data, self._shape = other._offsets, other._indices, other._data, other._shape

    def _from_parts(self, parts, shape):
        if len(parts) == 2:
            self._take(coo_array(parts, shape))
            return
        data, indices, offsets = parts
        data = _nl.reshape(_nl.asarray(data), (-1,))
        indices, offsets = _integers(indices), _integers(offsets)
        if shape is None:
            minor = _nl.max(indices).item() + 1 if indices.shape[0] else 0
            shape = self._swapped((offsets.shape[0] - 1, minor))
        shape = _extents(shape, self._ranks)
        major, minor = self._swapped(shape if len(shape) == 2 else (1, *shape))
        if offsets.shape[0] != major + 1:
            raise ValueError(f"index pointer size {offsets.shape[0]} should be {major + 1}")
        offsets, indices, values = _native(_numerical._csr_from_arrays, minor, offsets, indices, _arithmetic(data))
        self._offsets, self._indices, self._data, self._shape = offsets, indices, _of_dtype(values, data.dtype), shape

    @property
    def _minor(self):
        """The extent of the axis the indices are of."""
        return self._swapped(self._matrix_shape)[1]

    @property
    def indptr(self):
        """Where each line starts among the elements, and the last one ends, an int64 Tensor."""
        return self._offsets

    @property
    def indices(self):
        """The index of each element in its line, an int64 Tensor."""
        return self._indices

    has_sorted_indices = True
    has_canonical_format = True

    def sort_indices(self):
        """Nothing to do: the indices are in order."""

    def sum_duplicates(self):
        """Nothing to do: no position is stored twice."""

    def sorted_indices(self):
        """The array itself: its indices are in order."""
        return self

    def _majors(self):
        """The line of each element."""
        return _nl.repeat(_nl.arange(self._offsets.shape[0] - 1), _nl.diff(self._offsets))

    def _by_position(self):
        coords = self._swapped((self._majors(), self._indices)) if self.ndim == 2 else (self._indices,)
        return coo_array._of(coords, self._data, self._shape)

    def _other(self):
        """The array by the other axis's lines."""
        offsets, indices, values = _native(_numerical._csr_transposed, self._minor, *self._numeric())
        if self.ndim == 1:
            raise ValueError("Cannot convert a 1d sparse array to csc format")
        return _FORMATS["csc" if self.format == "csr" else "csr"]._canonical(offsets, indices, _of_dtype(values, self.dtype), self._shape)

    def _pruned(self):
        kept = self._data != 0
        if _nl.all(kept):
            return self
        before = _nl.concat([_nl.zeros(1, dtype="int64"), _nl.cumsum(_nl.asarray(kept, dtype="int64"))])
        return type(self)._canonical(before[self._offsets], self._indices[kept], self._data[kept], self._shape)

    def _turned(self):
        return _FORMATS["csc" if self.format == "csr" else "csr"]._canonical(self._offsets, self._indices, self._data, self._shape[::-1])

    def _sampled(self, row, col):
        """The elements at these positions of the matrix, a vector."""
        major, minor = self._swapped((row, col))
        return _of_dtype(_native(_numerical._csr_sampled, self._minor, *self._numeric(), major, minor), self.dtype)

    def _selected(self, lines):
        """The array of these lines, a matrix."""
        offsets, indices, values = _native(_numerical._csr_selected, self._minor, *self._numeric(), lines)
        return type(self)._canonical(offsets, indices, _of_dtype(values, self.dtype), self._swapped((lines.shape[0], self._minor)))

    def _indexed(self, row, col):
        """The matrix of the rows `row` and the columns `col`, int64 vectors, or None for every one."""
        major, minor = self._swapped((row, col))
        found = self._canonical(self._offsets, self._indices, self._data, self._matrix_shape)
        if major is not None:
            found = found._selected(major)
        return found if minor is None else found._other()._selected(minor)._other()

    def __getitem__(self, key):
        return self._chosen(key, type(self))

    def _chosen(self, key, kind):
        """The elements at `key`, integers, slices, arrays of integers or bools: a Tensor of rank 0 for one, a Tensor for as many
        positions as arrays along both axes give (a coo_array of one's), a sparse array of `kind` elsewhere."""
        entries, news = _index_entries(key, self.shape)
        if self.ndim == 1:
            entries = [0, *entries]
        row, col = entries
        kinds = [_kind(entry) for entry in entries]
        extents = self._matrix_shape
        if kinds == ["integer", "integer"]:
            found = self._sampled(_nl.asarray([row]), _nl.asarray([col]))[0]
            return coo_array(_nl.reshape(found, (1,) * news.count(None))) if news else found
        if kinds == ["array", "array"] or (self.ndim == 2 and "slice" not in kinds):
            row, col = _nl.broadcast_arrays(_nl.asarray(row), _nl.asarray(col))
            found = _nl.reshape(self._sampled(_nl.reshape(row, (-1,)), _nl.reshape(col, (-1,))), row.shape)
            if len(row.shape) > 1:
                return kind(found)
            return found if kinds == ["array", "array"] and kind is not coo_array else coo_array(found)
        picked, shape = [], []
        for entry, sort, extent in zip(entries, kinds, extents):
            if sort == "slice":
                steps = range(*entry.indices(extent))
                picked.append(None if len(steps) == extent and steps.step == 1 else _nl.arange(steps.start, steps.start + len(steps) * steps.step, steps.step))
                shape.append(len(steps))
            elif sort == "integer":
                picked.append(_nl.asarray([entry]))
            else:
                picked.append(_nl.reshape(entry, (-1,)))
                shape += entry.shape
        found = self._indexed(*picked)
        for place, new in enumerate(news):
            if new is None:
                shape.insert(place, 1)
        if len(shape) > 2:
            raise IndexError(f"Indexing that leads to >2D is not supported by {self.format} format. Try converting to COO format")
        if tuple(shape) != found.shape:
            found = found.reshape(tuple(shape))
        return found.asformat(kind.format if self.ndim == 2 and len(shape) == 2 else "coo" if self.ndim == 2 or news else "csr")


def _kind(entry):
    return "integer" if isinstance(entry, int) else "slice" if isinstance(entry, slice) else "array"


def _index_entries(key, shape):
    """The entries of `key`, one for each axis of `shape`: an integer from 0, a slice, or an int64 Tensor of indices from 0; and
    the whole key with None for each new axis, empty where it has none."""
    if isinstance(key, sparray):
        if key.dtype != "bool" or key.shape != shape:
            raise IndexError("Indexing with sparse matrices is not supported except boolean indexing where matrix and index are "
                             "equal shapes.")
        key = key.nonzero()
    given = list(key) if isinstance(key, tuple) else [key]
    read = []
    for entry in given:
        if entry is None or entry is Ellipsis or isinstance(entry, slice):
            read.append(entry)
            continue
        number = _number(entry)
        if isinstance(number, _numbers.Integral) and not isinstance(number, bool):
            read.append(int(number))
            continue
        if number is not None or isinstance(entry, str):
            raise IndexError(f"invalid index: {entry!r}")
        values = _nl.asarray(entry)
        if values.dtype == "bool":
            place = sum(e is not None and e is not Ellipsis for e in read)
            if values.shape != shape[place:place + len(values.shape)]:
                raise IndexError(f"bool index {place} has shape {shape[place:place + len(values.shape)]} instead of {values.shape}")
            read += _nl.nonzero(values)
        elif values.dtype == "int64" or not values.size:
            read.append(_nl.asarray(values, dtype="int64") if values.dtype == "int64" else _nl.zeros(values.shape, dtype="int64"))
        else:
            raise IndexError("invalid index")
    used = sum(e is not None and e is not Ellipsis for e in read)
    if used > len(shape):
        raise IndexError(f"Too many indices for array or tuple index out of range. Key {key} needs {used}D. Array is {len(shape)}D")
    if sum(e is Ellipsis for e in read) > 1:
        raise IndexError("an index can only have a single ellipsis")
    place = next((k for k, e in enumerate(read) if e is Ellipsis), len(read))
    read[place:place + 1] = [slice(None)] * (len(shape) - used)
    entries = []
    for entry in (e for e in read if e is not None):
        extent = shape[len(entries)]
        if isinstance(entry, int):
            if not -extent <= entry < extent:
                raise IndexError(f"index ({entry}) out of range")
            entry %= extent
        elif not isinstance(entry, slice):
            if entry.size:
                low, high = _nl.min(entry).item(), _nl.max(entry).item()
                if high >= extent:
                    raise IndexError(f"index ({high}) out of range")
                if low < -extent:
                    raise IndexError(f"index ({low}) out of range")
            entry = _nl.where(entry < 0, entry + extent, entry)
        entries.append(entry)
    if None not in read:
        return entries, []
    kept = [e for e in read if not isinstance(e, int)]
    return entries, [None if e is None else e for e in kept]


_COMPRESSED = """

    Args:
        arg1: ``(data, indices, indptr)``, the elements of each {line}, their {other}s and where each {line} starts; ``(data,
            (row, col))``, the elements and their positions, those of one position summed; a shape, for an array of zeros; a
            dense array; or another sparse array, scipy.sparse's too.
        shape: The extents; by default one more than the greatest indices.
        dtype: The elements' dtype; by default their own.
        copy: Accepted for SciPy's signature; ignored.
        maxprint: The most elements ``str`` shows.

    The indices are always in order and no position is stored twice, where SciPy's leaves either to ``sort_indices`` and
    ``sum_duplicates``. The elements are not assigned one by one.

    Examples:
        >>> from numerical.sparse import {name}
        >>> a = {name}([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
        >>> a.indptr.tolist(), a.indices.tolist(), a.data.tolist()
        {parts}
        >>> a @ [1.0, 1.0, 1.0]
        numerical.Tensor([3.0, 3.0], dtype=float64)
        >>> (a @ a.T).toarray()
        numerical.Tensor([[5.0, 6.0],
                          [6.0, 9.0]], dtype=float64)
    """


class csr_array(_Compressed):
    __doc__ = ("A sparse array by compressed rows, as ``scipy.sparse.csr_array``, of one or two axes: products with vectors and "
               "matrices, and rows, are quick." + _COMPRESSED.format(name="csr_array", line="row", other="column", parts="([0, 2, 3], [0, 2, 2], [1.0, 2.0, 3.0])"))
    format = "csr"

    @staticmethod
    def _swapped(pair):
        return pair

    @classmethod
    def _like(cls, other, data):
        """`other` with `data` for its elements, by compressed rows."""
        return other._with(data).asformat("csr") if other.format != "csc" or other.ndim == 2 else other


class csc_array(_Compressed):
    __doc__ = ("A sparse array by compressed columns, as ``scipy.sparse.csc_array``, of two axes: columns are quick."
               + _COMPRESSED.format(name="csc_array", line="column", other="row", parts="([0, 1, 1, 3], [0, 0, 1], [1.0, 2.0, 3.0])"))
    format = "csc"
    _ranks = (2,)

    @staticmethod
    def _swapped(pair):
        return pair[::-1]


_FORMATS = {"csr": csr_array, "csc": csc_array, "coo": coo_array}


def _compressed(self, kind):
    """This coo_array as a `kind`, the elements of one position summed."""
    if self.ndim == 1 and kind is csc_array:
        raise ValueError("Cannot convert a 1d sparse array to csc format")
    major, minor = kind._swapped((self.row, self.col))
    rows, cols = kind._swapped(self._matrix_shape)
    offsets, indices, values = _native(_numerical._csr_from_coo, rows, cols, major, minor, _arithmetic(self._data))
    return kind._canonical(offsets, indices, _of_dtype(values, self.dtype), self._shape)


coo_array._compressed = _compressed


# -- building ----------------------------------------------------------------------------------------------------------


def _as_sparse(x):
    return x if isinstance(x, sparray) else coo_array(_nl.atleast_2d(x) if _number(x) is not None or isinstance(x, list) else x)


def eye_array(m, n=None, *, k=0, dtype=float, format=None):
    """Ones on the diagonal `k` of an ``m × n`` array, as ``scipy.sparse.eye_array``, by compressed rows by default.

    Examples:
        >>> from numerical.sparse import eye_array
        >>> eye_array(2, 3, k=1).toarray()
        numerical.Tensor([[0.0, 1.0, 0.0],
                          [0.0, 0.0, 1.0]], dtype=float64)
    """
    m = _operator.index(m)
    n = m if n is None else _operator.index(n)
    shape = _extents((m, n), (2,))
    count = min(m + min(k, 0), n - max(k, 0))
    if count < 0:
        raise ValueError(f"Offset {k} (index 0) out of bounds")
    steps = _nl.arange(count)
    return coo_array._of((steps + max(-k, 0), steps + max(k, 0)), _nl.ones(count, dtype=_dtype_name(dtype)), shape).asformat(format or "csr")


def diags_array(diagonals, /, *, offsets=0, shape=None, format=None, dtype=None):
    """The array of these diagonals, as ``scipy.sparse.diags_array``, by compressed rows by default (SciPy's by diagonals).

    Args:
        diagonals: One vector, or a list of them beside a list of `offsets`; a single element fills its diagonal.
        offsets: The diagonal of each, 0 the main one, above it positive.
        shape: The extents; by default the square the first diagonal fits.
        format: ``'csr'``, ``'csc'`` or ``'coo'``.
        dtype: The elements' dtype; by default the diagonals' (at least float64 where SciPy warns that it casts integers).

    Examples:
        >>> from numerical.sparse import diags_array
        >>> diags_array([[1.0, 2.0], [-1.0]], offsets=[0, 1]).toarray()
        numerical.Tensor([[1.0, -1.0],
                          [0.0, 2.0]], dtype=float64)
    """
    if _number(offsets) is not None:
        if len(diagonals) and _number(diagonals[0]) is None:
            raise ValueError("Different number of diagonals and offsets.")
        diagonals, offsets = [diagonals], [offsets]
    diagonals = [_nl.atleast_1d(_nl.asarray(d)) for d in diagonals]
    offsets = [_operator.index(_number(k)) for k in (offsets.tolist() if hasattr(offsets, "tolist") else offsets)]
    if len(diagonals) != len(offsets):
        raise ValueError("Different number of diagonals and offsets.")
    if len(set(offsets)) != len(offsets):
        raise ValueError("offset array contains duplicate values")
    if shape is None:
        side = diagonals[0].shape[0] + abs(offsets[0])
        shape = (side, side)
    m, n = _extents(shape, (2,))
    dtype = _nl.result_type(*(d.dtype for d in diagonals)) if dtype is None else _dtype_name(dtype)
    rows, cols, data = [], [], []
    for place, (diagonal, k) in enumerate(zip(diagonals, offsets)):
        count = min(m + min(k, 0), n - max(k, 0))
        if count < 0:
            raise ValueError(f"Offset {k} (index {place}) out of bounds")
        if diagonal.shape[0] < count and diagonal.shape[0] != 1:
            raise ValueError(f"Diagonal length (index {place}: {diagonal.shape[0]} at offset {k}) does not agree with array size ({m}, {n}).")
        steps = _nl.arange(count)
        rows.append(steps + max(-k, 0))
        cols.append(steps + max(k, 0))
        data.append(_of_dtype(_nl.broadcast_to(diagonal, (count,)) if diagonal.shape[0] == 1 else diagonal[:count], dtype))
    return coo_array._of((_nl.concat(rows), _nl.concat(cols)), _nl.concat(data), (m, n)).asformat(format or "csr")


def block_array(blocks, *, format=None, dtype=None):
    """The array of a grid of blocks, None for one of zeros, as ``scipy.sparse.block_array``.

    Args:
        blocks: The rows of blocks, sparse or dense, as many in each.
        format: ``'csr'``, ``'csc'`` or ``'coo'``; by default the blocks' own where they share one, else ``'coo'``.
        dtype: The elements' dtype; by default the one the blocks' promote to.

    Examples:
        >>> from numerical.sparse import block_array, eye_array
        >>> block_array([[eye_array(2), None], [None, [[5.0]]]]).toarray()
        numerical.Tensor([[1.0, 0.0, 0.0],
                          [0.0, 1.0, 0.0],
                          [0.0, 0.0, 5.0]], dtype=float64)
    """
    grid = [[None if b is None else _as_sparse(b) for b in line] for line in blocks]
    if not grid or not grid[0] or len({len(line) for line in grid}) != 1:
        raise ValueError("blocks must be 2-D, and some must be sparse")
    heights, widths = [None] * len(grid), [None] * len(grid[0])
    for i, line in enumerate(grid):
        for j, block in enumerate(line):
            if block is None:
                continue
            rows, cols = block._matrix_shape
            if heights[i] not in (None, rows):
                raise ValueError(f"blocks[{i},:] has incompatible row dimensions. Got blocks[{i},{j}].shape[0] == {rows}, expected {heights[i]}.")
            if widths[j] not in (None, cols):
                raise ValueError(f"blocks[:,{j}] has incompatible column dimensions. Got blocks[{i},{j}].shape[1] == {cols}, expected {widths[j]}.")
            heights[i], widths[j] = rows, cols
    tops = list(_itertools.accumulate((h or 0 for h in heights), initial=0))
    lefts = list(_itertools.accumulate((w or 0 for w in widths), initial=0))
    placed = [(b.tocoo(), tops[i], lefts[j]) for i, line in enumerate(grid) for j, b in enumerate(line) if b is not None]
    shape = (tops[-1], lefts[-1])
    if not placed:
        return coo_array(shape, dtype=dtype).asformat(format)
    dtype = _nl.result_type(*(b.dtype for b, _, _ in placed)) if dtype is None else _dtype_name(dtype)
    shared = {None if b is None else b.format for line in blocks for b in line if b is None or isinstance(b, sparray)}
    whole = all(isinstance(b, sparray) for line in blocks for b in line)
    if format is None and whole and len(shared) == 1:
        format = shared.pop()
    return coo_array._of((_nl.concat([b.row + top for b, top, _ in placed]), _nl.concat([b.col + left for b, _, left in placed])),
                         _nl.concat([_of_dtype(b.data, dtype) for b, _, _ in placed]), shape).asformat(format)


def hstack(blocks, format=None, dtype=None):
    """The arrays side by side, as ``scipy.sparse.hstack``; `format` and `dtype` as :func:`block_array`'s.

    Examples:
        >>> from numerical.sparse import eye_array, hstack
        >>> hstack([eye_array(2), eye_array(2)]).toarray()
        numerical.Tensor([[1.0, 0.0, 1.0, 0.0],
                          [0.0, 1.0, 0.0, 1.0]], dtype=float64)
    """
    return block_array([list(blocks)], format=format, dtype=dtype)


def vstack(blocks, format=None, dtype=None):
    """The arrays one under the other, as ``scipy.sparse.vstack``; `format` and `dtype` as :func:`block_array`'s.

    Examples:
        >>> from numerical.sparse import eye_array, vstack
        >>> vstack([eye_array(1, 2), eye_array(1, 2, k=1)]).toarray()
        numerical.Tensor([[1.0, 0.0],
                          [0.0, 1.0]], dtype=float64)
    """
    return block_array([[block] for block in blocks], format=format, dtype=dtype)


def block_diag(mats, format=None, dtype=None):
    """The arrays down the diagonal of one, as ``scipy.sparse.block_diag``.

    Examples:
        >>> from numerical.sparse import block_diag
        >>> block_diag([[[1.0, 2.0]], [[3.0]]]).toarray()
        numerical.Tensor([[1.0, 2.0, 0.0],
                          [0.0, 0.0, 3.0]], dtype=float64)
    """
    mats = list(mats)
    if not mats:
        raise ValueError("need at least one array to concatenate")
    return block_array([[m if i == j else None for j in range(len(mats))] for i, m in enumerate(mats)], format=format or "coo", dtype=dtype)


def kron(A, B, format=None):
    """The Kronecker product, as ``scipy.sparse.kron``, by the position of each element by default.

    Examples:
        >>> from numerical.sparse import eye_array, kron
        >>> kron(eye_array(2), [[1.0, 2.0]]).toarray()
        numerical.Tensor([[1.0, 2.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 2.0]], dtype=float64)
    """
    a, b = _as_sparse(A).tocoo(), _as_sparse(B).tocoo()
    rank = max(a.ndim, b.ndim)
    a, b = (m.reshape((1,) * (rank - m.ndim) + m.shape) for m in (a, b))
    coords = tuple(_nl.repeat(p, b.nnz) * extent + _nl.tile(q, a.nnz) for p, q, extent in zip(a.coords, b.coords, b.shape))
    data = _arithmetic(_nl.repeat(a.data, b.nnz)) * _arithmetic(_nl.tile(b.data, a.nnz))
    return coo_array._of(coords, _of_dtype(data, _nl.result_type(a.dtype, b.dtype)), tuple(m * n for m, n in zip(a.shape, b.shape))).asformat(format)


def kronsum(A, B, format=None):
    """The Kronecker sum of two square arrays, ``kron(I, A) + kron(B, I)``, as ``scipy.sparse.kronsum``.

    Examples:
        >>> from numerical.sparse import kronsum
        >>> kronsum([[1.0]], [[0.0, 2.0], [3.0, 0.0]]).toarray()
        numerical.Tensor([[1.0, 2.0],
                          [3.0, 1.0]], dtype=float64)
    """
    a, b = _as_sparse(A), _as_sparse(B)
    for name, m in (("A", a), ("B", b)):
        if m.ndim != 2:
            raise ValueError(f"kronsum requires 2D inputs. `{name}` is {m.ndim}D.")
        if m.shape[0] != m.shape[1]:
            raise ValueError(f"{name} is not square")
    dtype = _nl.result_type(a.dtype, b.dtype)
    return (kron(eye_array(b.shape[0], dtype=dtype), a) + kron(b, eye_array(a.shape[0], dtype=dtype))).asformat(format)


def find(A):
    """The rows, the columns and the values of the elements that are not zero, as ``scipy.sparse.find``, row after row.

    Examples:
        >>> from numerical.sparse import find
        >>> [part.tolist() for part in find([[0.0, 7.0], [8.0, 0.0]])]
        [[0, 1], [1, 0], [7.0, 8.0]]
    """
    whole = csr_array(_as_sparse(A)).tocoo()._pruned()
    return whole.row, whole.col, whole.data


def _triangle(A, format, kept):
    whole = _as_sparse(A).tocoo()
    chosen = kept(whole.col - whole.row)
    return coo_array._of(tuple(c[chosen] for c in whole.coords), whole.data[chosen], whole.shape).asformat(format)


def tril(A, k=0, format=None):
    """The elements on and below the diagonal `k`, as ``scipy.sparse.tril``, by the position of each by default.

    Examples:
        >>> from numerical.sparse import tril
        >>> tril([[1.0, 2.0], [3.0, 4.0]]).toarray()
        numerical.Tensor([[1.0, 0.0],
                          [3.0, 4.0]], dtype=float64)
    """
    return _triangle(A, format, lambda above: above <= k)


def triu(A, k=0, format=None):
    """The elements on and above the diagonal `k`, as ``scipy.sparse.triu``, by the position of each by default.

    Examples:
        >>> from numerical.sparse import triu
        >>> triu([[1.0, 2.0], [3.0, 4.0]]).toarray()
        numerical.Tensor([[1.0, 2.0],
                          [0.0, 4.0]], dtype=float64)
    """
    return _triangle(A, format, lambda above: above >= k)
