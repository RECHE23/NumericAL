"""Sparse arrays: numerical.sparse's coo_array, csr_array, csc_array, bsr_array, dia_array, lil_array and dok_array, and the functions that
build them, as scipy.sparse's, on Tensors. The arrays by compressed rows, columns or rows of blocks are canonical: the indices of each
line in order, no position twice. A lil_array and a dok_array hold Python's numbers in lists and a dict of their own, and alone change."""

import bisect as _bisect
import functools as _functools
import itertools as _itertools
import math as _math
import numbers as _numbers
import operator as _operator
import random as _random
import types as _types
import warnings as _warnings

import numerical as _nl
from numerical import _numerical
from numerical._linear_operator import _dtype_name, _number


class SparseWarning(Warning):
    """A warning of the sparse arrays."""


class SparseEfficiencyWarning(SparseWarning):
    """An operation whose answer is mostly not zero."""


_NAMES = {"csr": "Compressed Sparse Row", "csc": "Compressed Sparse Column", "coo": "COOrdinate", "bsr": "Block Sparse Row",
          "dia": "DIAgonal", "lil": "List of Lists", "dok": "Dictionary Of Keys"}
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


_MOST = 2**63 - 1  # an extent, or a position in an array: the indices are int64


def _held(shape):
    """`shape`, or OverflowError where an extent passes the indices' range."""
    if any(n > _MOST for n in shape):
        raise OverflowError(f"an array of shape {tuple(shape)} is past the range of its int64 indices")
    return tuple(shape)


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
            self._cast(dtype)

    # -- what each format defines ------------------------------------------------------------------------------------

    def _empty(self, shape, dtype):
        self._take(coo_array._of(tuple(_nl.zeros(0, dtype="int64") for _ in shape), _nl.zeros(0, dtype=dtype), shape))

    def _cast(self, dtype):
        """Put the elements in `dtype`, in place."""
        self._data = _of_dtype(self._data, dtype)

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
            raise ValueError(f"data must be of the shape of the elements stored, {self._data.shape}, not {values.shape}")
        self._data = values

    @property
    def nnz(self):
        """The number of elements stored, zeros given included."""
        return self._data.shape[0]

    size = nnz

    def count_nonzero(self, axis=None):
        """The elements that are not zero, of the whole array or along `axis`."""
        a = self._summed()._one_by_one()
        count = csr_array._like(a, a._data != 0).sum(axis=axis)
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
                f"\twith {self.nnz} stored elements{self._layout()} and shape {self.shape}>")

    def _layout(self):
        """What the format says of itself beside the number of elements."""
        return ""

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
        raise TypeError(f"a {self.format}_array's elements are not assigned one by one: assign a lil_array's or a dok_array's, or build it from its "
                        "triplets (coo_array)")

    # -- formats -----------------------------------------------------------------------------------------------------

    def asformat(self, format, copy=False):
        """The array in `format`, ``'csr'``, ``'csc'``, ``'coo'``, ``'bsr'``, ``'dia'``, ``'lil'`` or ``'dok'``; itself for its own or
        None."""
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

    def todia(self, copy=False):
        """The array by diagonals."""
        return self.asformat("dia", copy)

    def tobsr(self, blocksize=None, copy=False):
        """The array by compressed rows of blocks of `blocksize`, by default one the elements fill well."""
        return self.asformat("bsr", copy) if blocksize is None else bsr_array(self, blocksize=blocksize)

    def tolil(self, copy=False):
        """The array by a list for each row, whose elements can be assigned."""
        return self.asformat("lil", copy)

    def todok(self, copy=False):
        """The array by a dictionary of its elements, which can be assigned."""
        return self.asformat("dok", copy)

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
        if self.dtype == dtype:
            return self.copy()
        a = self._summed()
        return a._with(_of_dtype(a._data, dtype))

    def reshape(self, *shape, order="C", copy=False):
        """The array in another shape, by the position of each element in row-major order (``'F'``: column-major). In its own shape
        it is itself, or with `copy` another."""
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
            return self.copy() if copy else self
        if count > _MOST:
            raise OverflowError(f"cannot reshape an array of shape {self.shape}: its positions pass the range of int64")
        whole = self.tocoo()
        axes = range(self.ndim) if order == "C" else reversed(range(self.ndim))
        flat = _nl.zeros(whole.nnz, dtype="int64")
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
        """The transpose; of an array of one axis, itself, or with `copy` another."""
        if axes is not None and tuple(axes) != (1, 0):
            raise ValueError("Sparse arrays do not support an 'axes' parameter because swapping dimensions is the only logical permutation.")
        return self._turned() if self.ndim == 2 else self.copy() if copy else self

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
        whole = self._summed().tocoo() if self.format != "csc" else self.tocsr().tocoo()
        kept = whole.data != 0
        return tuple(c[kept] for c in whole.coords)

    # -- arithmetic --------------------------------------------------------------------------------------------------

    def _lines(self):
        """This array by compressed rows, or columns where it is by those."""
        return self if self.format in ("csr", "csc") else self.tocsr()

    def _multiplier(self):
        """This array, or one by compressed rows where its format has no product of its own."""
        return self

    def _one_by_one(self):
        """This array, or one by compressed rows where its data hold more than its elements, a vector."""
        return self

    def _summed(self):
        """This array, each position given once: what a function of the elements, that of a sum not the sum of theirs, is taken of."""
        return self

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
            return other._combined(operation, self) if reflected else self._combined(operation, other)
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
        a = self._summed()
        return a.copy() if a.dtype == "bool" else a._with(_nl.abs(a._data))

    def __round__(self, ndigits=0):
        a = self._summed()
        return a._with(_nl.round(a._data, ndigits))

    def multiply(self, other):
        """The product element by element with a number, a sparse array or a dense one, broadcast."""
        given, other = other, _operand(other)
        if other is NotImplemented:
            return NotImplemented
        if isinstance(other, _numbers.Number):
            if self.dtype == "bool" and isinstance(other, bool):
                return self._with(self._data & other)
            values = _arithmetic(self._data)
            if hasattr(given, "dtype"):  # a number of a dtype, NumPy's or a Tensor, counts by it; Python's is weak
                values = _of_dtype(values, _nl.result_type(values.dtype, _nl.asarray(given).dtype))
            return self._with(values * other)
        shape = _nl.broadcast_shapes(self.shape, other.shape)
        if len(shape) > 2:
            raise ValueError("inconsistent shapes: >2D multiply() does not yet support broadcasting")
        a = self._broadcast(shape)
        if isinstance(other, sparray):
            return (a if self.shape == other.shape else a.tocsr())._combined(_TIMES, other._broadcast(shape))
        whole = a.tocoo()
        beside = _nl.broadcast_to(other, shape)[whole.coords] if whole.nnz else _nl.zeros(0, dtype=other.dtype)
        dtype = _nl.result_type(whole.dtype, beside.dtype)
        if dtype == "bool":
            return whole._with(whole.data & beside)
        return whole._with(_of_dtype(whole.data, dtype) * _of_dtype(beside, dtype))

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
        a = (self if dtype is None else self.astype(dtype))._summed()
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
        a = self._multiplier()
        y = _of_dtype(a._times(*(_arithmetic(_of_dtype(v, dtype)) for v in (a._data, other))), dtype)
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
        if not axes:
            raise ValueError("a sparse array takes no empty axis (): use toarray() for a dense one, or copy()")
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
        a = (self if dtype is None else self.astype(dtype))._one_by_one()
        a = a._summed() if a.dtype == "bool" else a  # a position given twice is one true
        axis = a._axis(axis)
        values = _arithmetic(a._data)

        def lines(part):
            ones = _nl.ones(a.shape[axis], dtype=part.dtype)
            return a._with(part) @ ones if axis == 1 else a._with(part).T @ ones
        if axis is None:
            found = _nl.sum(values)
        elif _is_complex(values.dtype):  # part by part: an infinite part times a complex one makes the other NaN
            found = _nl._from_parts(lines(_nl.real(values)), lines(_nl.imag(values)))
        else:
            found = lines(values)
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
        a = self._one_by_one().reshape((1, -1)).tocsr() if axis is None or self.ndim == 1 else self.tocsc() if axis == 0 else self.tocsr()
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

    def _diagonal_places(self, values, k):
        """The rows and the columns of the diagonal `k` that `values`, a number or a vector, are put on, and those values."""
        rows, cols = self.shape
        if (k > 0 and k >= cols) or (k < 0 and -k >= rows):
            raise ValueError("k exceeds array dimensions")
        count = min(rows + min(k, 0), cols - max(k, 0))
        values = _nl.asarray(values)
        # As SciPy's: a vector on an array by coordinates may widen its dtype, the other formats keep theirs.
        values = _of_dtype(values, _nl.result_type(values.dtype, self.dtype) if values.shape and self.format == "coo" else self.dtype)
        values = _nl.broadcast_to(values, (count,)) if not values.shape else values[:count]
        steps = _nl.arange(values.shape[0])
        return steps + max(-k, 0), steps + max(k, 0), values

    def setdiag(self, values, k=0):
        """Put `values`, a number or a vector, on the diagonal `k`, in place."""
        down, across, values = self._diagonal_places(values, k)
        whole = self.tocoo()
        row, col = whole.coords
        kept = (col - row != k) | (_nl.minimum(row, col) >= values.shape[0])
        data = _of_dtype(whole.data[kept], values.dtype)
        self._take(coo_array._of((_nl.concat([row[kept], down]), _nl.concat([col[kept], across])), _nl.concat([data, values]), self.shape))

    def resize(self, *shape):
        """Give the array another shape in place: the elements outside it are dropped, the lines added are zeros."""
        shape = tuple(_operator.index(n) for n in (shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape))
        if len(shape) != self.ndim:
            raise ValueError("resize keeps the number of dimensions")
        if min(shape, default=0) < 0:
            raise ValueError("a shape is not negative")
        whole = self.tocoo()
        kept = _nl.ones(whole.data.shape[0], dtype="bool")
        for place, extent in zip(whole.coords, shape):
            kept = kept & (place < extent)
        self._take(coo_array._of(tuple(place[kept] for place in whole.coords), whole.data[kept], shape))

    # -- indexing ----------------------------------------------------------------------------------------------------

    def __getitem__(self, key):
        return self.tocsr()._chosen(key, coo_array)


def _of_data(function):
    def method(self):
        a = self._summed()
        return a._with(function(_arithmetic(a._data)))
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
    """One of scipy.sparse's arrays or matrices as an array by blocks or by diagonals where it is, else as a coo_array."""
    form = getattr(x, "format", None)
    if form in ("bsr", "dia") and hasattr(x, "data"):
        data = _nl.asarray(x.data, dtype=_dtype_name(x.dtype))
        return dia_array((data, x.offsets), shape=x.shape) if form == "dia" else bsr_array((data, x.indices, x.indptr), shape=x.shape)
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

    def _multiplier(self):
        return self.tocsr()

    def _summed(self):
        return self if self.has_canonical_format else coo_array(self.tocsr())

    def sum_duplicates(self):
        """Put the elements in row-major order, those of one position summed, in place."""
        self._take(self.tocsr())

    def _pruned(self):
        kept = self._data != 0
        return coo_array._of(tuple(c[kept] for c in self.coords), self._data[kept], self._shape)

    def _turned(self):
        return coo_array._of(self.coords[::-1], self._data, self._shape[::-1])


class _Indexed(sparray):
    """The arrays by lines, of elements or of blocks: `_offsets`, `_indices` and `_data`, canonical."""

    @classmethod
    def _canonical(cls, offsets, indices, data, shape):
        """The array of these canonical parts, trusted."""
        self = cls.__new__(cls)
        self.maxprint = 50
        self._offsets, self._indices, self._data, self._shape = offsets, indices, data, shape
        return self

    def _with(self, data):
        return type(self)._canonical(self._offsets, self._indices, data, self._shape)

    def prune(self):
        """Nothing: no spare room is kept after the elements. For code written for SciPy's."""

    def check_format(self, full_check=True):
        """Nothing: the parts are checked where the array is made and cannot be changed after. For code written for SciPy's."""

    @property
    def indptr(self):
        """Where each line starts among the elements (or the blocks), and the last one ends, an int64 Tensor."""
        return self._offsets

    @property
    def indices(self):
        """The index of each element (or block) in its line, an int64 Tensor."""
        return self._indices

    has_sorted_indices = True
    has_canonical_format = True

    def sort_indices(self):
        """Nothing to do: the indices are in order."""

    def sum_duplicates(self):
        """Nothing to do: no position is stored twice."""

    def sorted_indices(self):
        """A copy: the indices are in order."""
        return self.copy()


class _Compressed(_Indexed):
    """The arrays by compressed lines of elements."""

    def _times(self, values, x):
        """The product of the matrix of `values` in the places of this one's elements with `x`."""
        return _native(_numerical._csr_times, self.format == "csc", self._minor, self._offsets, self._indices, values, x)

    def _numeric(self):
        """The three parts as the extension takes them."""
        return self._offsets, self._indices, _arithmetic(self._data)

    def _take(self, other):
        if other.format in ("bsr", "dia", "lil", "dok"):
            other = other._by_rows()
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
        entries, layout = _index_entries(key, self.shape)
        news = [e for e in layout if not isinstance(e, int)]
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
            if news:  # the arrays' axes stand where they do, or first where a new axis parts them, as NumPy's
                places = [p for p, e in enumerate(layout) if e is not None]
                before = places[0] if places[1] == places[0] + 1 else 0
                found = _nl.reshape(found, (1,) * before + row.shape + (1,) * (news.count(None) - before))
                if len(found.shape) > 2:
                    raise IndexError(f"Indexing that leads to >2D is not supported by {self.format} format. Try converting to COO format")
                return kind(found)
            if len(row.shape) > 1:
                return kind(found)
            return found if kinds == ["array", "array"] and kind in (csr_array, csc_array) else coo_array(found)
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
        return found.asformat(kind.format if self.ndim == 2 and len(shape) == 2 else "coo" if self.ndim == 2 or news
                              else "dok" if kind is dok_array else "csr")


def _kind(entry):
    return "integer" if isinstance(entry, int) else "slice" if isinstance(entry, slice) else "array"


def _is_mask(entry):
    return isinstance(entry, _nl.Tensor) and entry.dtype == "bool"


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
            read.append(values)
        elif values.dtype == "int64" or not values.size:
            read.append(_nl.asarray(values, dtype="int64") if values.dtype == "int64" else _nl.zeros(values.shape, dtype="int64"))
        else:
            raise IndexError("invalid index")
    taken = [0 if e is None or e is Ellipsis else len(e.shape) if _is_mask(e) else 1 for e in read]
    used = sum(taken)
    if used > len(shape):
        raise IndexError(f"Too many indices for array or tuple index out of range. Key {key} needs {used}D. Array is {len(shape)}D")
    if sum(e is Ellipsis for e in read) > 1:
        raise IndexError("an index can only have a single ellipsis")
    place = next((k for k, e in enumerate(read) if e is Ellipsis), len(read))
    read[place:place + 1] = [slice(None)] * (len(shape) - used)
    taken[place:place + 1] = [1] * (len(shape) - used)
    given, read, axis = read, [], 0
    for entry, axes in zip(given, taken):
        if _is_mask(entry):  # read once the axes before it are counted, an ellipsis's among them
            if entry.shape != shape[axis:axis + axes]:
                raise IndexError(f"bool index {axis} has shape {shape[axis:axis + axes]} instead of {entry.shape}")
            read += _nl.nonzero(entry)
        else:
            read.append(entry)
        axis += axes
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
    return entries, read if None in read else []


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
    ``sum_duplicates``. The elements are not assigned one by one: a lil_array's and a dok_array's are.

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


def _matrix_of(other, name):
    """`other`, for the conversion to a format of matrices only, by compressed rows."""
    if other.ndim != 2:
        raise ValueError(f"Cannot convert a {other.ndim}d sparse array to {name} format")
    return other.tocsr()


def _block_size(a):
    """The block of greatest size, up to 6 × 6, that the elements of `a`, by compressed rows, fill well, by scipy.sparse's rule."""
    def filled(side):
        if any(n % side for n in a.shape):
            return 0.0
        return a.nnz / (side * side * _numerical._csr_blocks(side, side, a._minor, *a._numeric()))

    if not a.nnz:
        return 1, 1
    two, three = filled(2), filled(3)
    if two > 0.85 and three > 0.85:
        side = 6 if filled(6) > 0.7 else 3
    else:
        side = 4 if filled(4) > 0.7 else 3 if three > 0.7 else 2 if two > 0.7 else 1
    return side, side


class bsr_array(_Indexed):
    """A sparse array by compressed rows of dense blocks, as ``scipy.sparse.bsr_array``, of two axes: quick products where the elements
    come in blocks of one size.

    Args:
        arg1: ``(data, indices, indptr)``, the blocks (a Tensor of three axes), the column of blocks of each and where each row of
            blocks starts; ``(data, (row, col))``, the elements and their positions; a shape, for an array of zeros; a dense array; or
            another sparse array, scipy.sparse's too.
        shape: The extents, multiples of the block's.
        dtype: The elements' dtype; by default their own.
        copy: Accepted for SciPy's signature; ignored.
        blocksize: The extents of a block; by default the data's, or one the elements fill well.
        maxprint: The most elements ``str`` shows.

    The blocks of a row are always in order, none twice. A slice or an element is taken as of a csr_array.

    Examples:
        >>> from numerical.sparse import bsr_array
        >>> a = bsr_array([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]])
        >>> a.blocksize, a.indices.tolist(), a.data[1].tolist()
        ((2, 2), [0, 1], [[5.0, 6.0], [7.0, 8.0]])
        >>> a @ [1.0, 1.0, 1.0, 1.0]
        numerical.Tensor([3.0, 7.0, 11.0, 15.0], dtype=float64)
    """

    format = "bsr"
    _ranks = (2,)

    def __init__(self, arg1, shape=None, dtype=None, copy=False, blocksize=None, *, maxprint=None):
        if blocksize is not None:
            try:
                sides = tuple(_operator.index(n) for n in blocksize)
            except TypeError:
                sides = ()
            if len(sides) != 2 or min(sides) < 1:
                raise ValueError(f"invalid blocksize {blocksize}")
            blocksize = sides
        self._sides = blocksize
        super().__init__(arg1, shape, dtype, copy, maxprint=maxprint)

    @classmethod
    def _canonical(cls, offsets, indices, data, shape):
        self = super()._canonical(offsets, indices, data, shape)
        self._sides = data.shape[1:]
        return self

    @property
    def blocksize(self):
        """The extents of a block."""
        return self._data.shape[1:]

    @property
    def nnz(self):
        """The number of elements stored, the zeros of the blocks included."""
        return self._data.size

    size = nnz

    def _layout(self):
        return " (blocksize={}x{})".format(*self.blocksize)

    def _empty(self, shape, dtype):
        high, wide = self._sides or (1, 1)
        if shape[0] % high or shape[1] % wide:
            raise ValueError("shape must be multiple of blocksize")
        self._offsets, self._indices = _nl.zeros(shape[0] // high + 1, dtype="int64"), _nl.zeros(0, dtype="int64")
        self._data, self._shape, self._sides = _nl.zeros((0, high, wide), dtype=dtype), shape, (high, wide)

    def _from_parts(self, parts, shape):
        if len(parts) == 2:
            self._take(coo_array(parts, shape))
            return
        data, indices, offsets = parts
        data, indices, offsets = _nl.asarray(data), _integers(indices), _integers(offsets)
        if data.ndim != 3:
            raise ValueError(f"BSR data must be 3-dimensional, got shape={data.shape}")
        high, wide = data.shape[1:]
        if self._sides not in (None, (high, wide)):
            raise ValueError(f"mismatching blocksize={self._sides} vs {(high, wide)}")
        if not high or not wide:
            raise ValueError(f"invalid blocksize {(high, wide)}")
        if shape is None:
            shape = ((offsets.shape[0] - 1) * high, (_nl.max(indices).item() + 1 if indices.shape[0] else 0) * wide)
        shape = _extents(shape, self._ranks)
        if shape[0] % high or shape[1] % wide:
            raise ValueError("shape must be multiple of blocksize")
        if offsets.shape[0] != shape[0] // high + 1:
            raise ValueError(f"index pointer size ({offsets.shape[0]}) should be ({shape[0] // high + 1})")
        if indices.shape[0] != data.shape[0]:
            raise ValueError("indices and data should have the same size")
        places = _nl.arange(data.shape[0])
        starts, columns, order = _native(_numerical._csr_from_arrays, shape[1] // wide, offsets, indices, places)
        self._sides = (high, wide)
        if columns.shape[0] == indices.shape[0]:
            self._offsets, self._indices, self._data, self._shape = starts, columns, data[order], shape
            return
        # Blocks given twice are summed, element by element.
        lines = _nl.repeat(_nl.arange(offsets.shape[0] - 1), _nl.diff(offsets))
        row = _nl.reshape(lines, (-1, 1, 1)) * high + _nl.reshape(_nl.arange(high), (1, -1, 1))
        col = _nl.reshape(indices, (-1, 1, 1)) * wide + _nl.reshape(_nl.arange(wide), (1, 1, -1))
        coords = tuple(_nl.reshape(_nl.broadcast_to(c, data.shape), (-1,)) for c in (row, col))
        self._take(coo_array._of(coords, _nl.reshape(data, (-1,)), shape))

    def _take(self, other):
        if other.format != "bsr" or self._sides not in (None, other.blocksize):
            a = _matrix_of(other, "bsr")
            high, wide = self._sides or _block_size(a)
            if a.shape[0] % high or a.shape[1] % wide:
                raise ValueError(f"invalid blocksize {(high, wide)}")
            offsets, indices, values = _native(_numerical._bsr_from_csr, high, wide, a._minor, *a._numeric())
            other = bsr_array._canonical(offsets, indices, _of_dtype(_nl.reshape(values, (-1, high, wide)), a.dtype), a.shape)
        self._offsets, self._indices, self._data, self._shape = other._offsets, other._indices, other._data, other._shape
        self._sides = other._sides

    def _by_rows(self):
        offsets, indices, values = _native(_numerical._csr_from_bsr, self._offsets, self._indices, _arithmetic(self._data))
        return csr_array._canonical(offsets, indices, _of_dtype(values, self.dtype), self._shape)

    _one_by_one = _by_rows

    def _by_position(self):
        return self._by_rows()._by_position()

    def _pruned(self):
        kept = _nl.any(self._data != 0, axis=(1, 2))
        before = _nl.concat([_nl.zeros(1, dtype="int64"), _nl.cumsum(_nl.asarray(kept, dtype="int64"))])
        return bsr_array._canonical(before[self._offsets], self._indices[kept], self._data[kept], self._shape)

    def _turned(self):
        places = _nl.arange(self._indices.shape[0])
        offsets, indices, order = _native(_numerical._csr_transposed, self._shape[1] // self.blocksize[1], self._offsets, self._indices, places)
        return bsr_array._canonical(offsets, indices, _nl.permute_dims(self._data[order], (0, 2, 1)), self._shape[::-1])

    def _combined(self, operation, other):
        found = super()._combined(operation, other)
        return found.tobsr(self.blocksize) if operation <= _TIMES else found

    def _times(self, values, x):
        return _native(_numerical._bsr_times, self._shape[1], self._offsets, self._indices, values, x)

    def _times_sparse(self, other, dtype):
        found = self._by_rows()._times_sparse(other, dtype)
        return found.tobsr((self.blocksize[0], other.blocksize[1] if other.format == "bsr" else 1)) if other.ndim == 2 else found


class dia_array(sparray):
    """A sparse array by diagonals, as ``scipy.sparse.dia_array``, of two axes: the least memory and the quickest products where the elements
    lie on a few diagonals.

    Args:
        arg1: ``(data, offsets)``, a row of `data` for each diagonal and the place of each (0 the main one, above it positive): the
            element of column ``j`` on diagonal ``offsets[d]`` is ``data[d, j]``; a shape, for an array of zeros; a dense array; or
            another sparse array, scipy.sparse's too.
        shape: The extents, asked beside ``(data, offsets)``.
        dtype: The elements' dtype; by default their own.
        copy: Accepted for SciPy's signature; ignored.
        maxprint: The most elements ``str`` shows.

    A slice or an element is taken as of a csr_array.

    Examples:
        >>> from numerical.sparse import dia_array
        >>> a = dia_array(([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0]], [0, 1]), shape=(3, 3))
        >>> a.toarray()
        numerical.Tensor([[1.0, 4.0, 0.0],
                          [0.0, 2.0, 5.0],
                          [0.0, 0.0, 3.0]], dtype=float64)
        >>> a @ [1.0, 1.0, 1.0]
        numerical.Tensor([5.0, 7.0, 3.0], dtype=float64)
    """

    format = "dia"
    _ranks = (2,)

    @classmethod
    def _of(cls, offsets, data, shape):
        """The array of these int64 offsets and rows of diagonals, trusted."""
        self = cls.__new__(cls)
        self.maxprint = 50
        self._offsets, self._data, self._shape = offsets, data, shape
        return self

    @property
    def offsets(self):
        """The place of each diagonal, an int64 Tensor."""
        return self._offsets

    @property
    def nnz(self):
        """The number of elements stored inside the matrix, zeros included."""
        rows, cols = self._shape
        offsets, width = self._offsets[(self._offsets > -rows) & (self._offsets < cols)], min(self._data.shape[1], cols)
        last = _nl.minimum(offsets, width - rows) + rows  # no sum past the range
        return _nl.sum(_nl.maximum(last - _nl.maximum(offsets, 0), 0)).item()

    size = nnz

    def _layout(self):
        return f" ({self._data.shape[0]} diagonals)"

    def _with(self, data):
        return dia_array._of(self._offsets, data, self._shape)

    def _empty(self, shape, dtype):
        self._offsets, self._data, self._shape = _nl.zeros(0, dtype="int64"), _nl.zeros((0, 0), dtype=dtype), shape

    def _from_parts(self, parts, shape):
        if len(parts) != 2:
            raise ValueError("unrecognized form for dia_array constructor")
        if shape is None:
            raise ValueError("expected a shape argument")
        data, offsets = (_nl.asarray(part) for part in parts)
        data = _nl.reshape(data, (1, -1)) if data.ndim < 2 else data
        if offsets.ndim > 1:
            raise ValueError("offsets array must have rank 1")
        if data.ndim != 2:
            raise ValueError("data array must have rank 2")
        offsets = _integers(offsets)
        if data.shape[0] != offsets.shape[0]:
            raise ValueError(f"number of diagonals ({data.shape[0]}) does not match the number of offsets ({offsets.shape[0]})")
        if len(set(offsets.tolist())) != offsets.shape[0]:
            raise ValueError("offset array contains duplicate values")
        if _nl.any((offsets < -(2**62)) | (offsets > 2**62)):
            raise ValueError("an offset is past the range of the indices")
        self._offsets, self._data, self._shape = offsets, data, _extents(shape, self._ranks)

    def _take(self, other):
        if other.format != "dia":
            a = _matrix_of(other, "dia")
            offsets, data = _native(_numerical._dia_from_csr, a._minor, *a._numeric())
            if offsets.shape[0] > 100:
                _warnings.warn(f"Constructing a DIA matrix with {offsets.shape[0]} diagonals is inefficient", SparseEfficiencyWarning, stacklevel=5)
            other = dia_array._of(offsets, _of_dtype(data, a.dtype), a.shape)
        self._offsets, self._data, self._shape = other._offsets, other._data, other._shape

    def _by_rows(self):
        offsets, indices, values = _native(_numerical._csr_from_dia, *self._shape, self._offsets, _arithmetic(self._data))
        return csr_array._canonical(offsets, indices, _of_dtype(values, self.dtype), self._shape)

    _one_by_one = _by_rows

    def _by_position(self):
        return self._by_rows()._by_position()

    def _pruned(self):
        return self._by_rows().todia()

    def _turned(self):
        rows, cols = self._shape
        data = self._wide(max(rows, cols, self._data.shape[1]))
        width = data.shape[1]
        columns = _nl.arange(rows) + _nl.reshape(self._offsets, (-1, 1))
        inside = (columns >= 0) & (columns < cols)
        found = _nl.take_along_axis(data, _nl.where(inside, columns, 0), axis=1) if width else data
        return dia_array._of(-self._offsets, _nl.where(inside, found, _nl.zeros((), dtype=self.dtype)), (cols, rows))

    def _wide(self, width):
        """The diagonals cut to `width` columns, or stretched with zeros."""
        have = self._data.shape[1]
        if have >= width:
            return self._data[:, :width]
        return _nl.concat([self._data, _nl.zeros((self._data.shape[0], width - have), dtype=self.dtype)], axis=1)

    def _spread(self, offsets, width):
        """The diagonals `offsets`, in increasing order, of `width` columns each, zero where this array has none."""
        data = _nl.concat([self._wide(width), _nl.zeros((1, width), dtype=self.dtype)])
        place = {k: d for d, k in enumerate(self._offsets.tolist())}
        return data[_nl.asarray([place.get(k, data.shape[0] - 1) for k in offsets], dtype="int64")]

    def _combined(self, operation, other):
        if other.format in ("bsr", "csc") and operation == _PLUS:
            return other._combined(operation, self)
        if other.format != "dia" or operation > _TIMES:
            return super()._combined(operation, other)
        mine, theirs = set(self._offsets.tolist()), set(other._offsets.tolist())
        dtype = _nl.result_type(self.dtype, other.dtype)
        a, b = self.astype(dtype), other.astype(dtype)
        if operation == _TIMES:
            offsets, width = sorted(mine & theirs), min(self._data.shape[1], other._data.shape[1])
        elif self._offsets.tolist() == other._offsets.tolist() and self._data.shape == other._data.shape:
            offsets, width = None, None
        else:
            offsets = sorted(mine | theirs)
            width = max(self._data.shape[1], other._data.shape[1])
        x, y = (_arithmetic(m._data if offsets is None else m._spread(offsets, width)) for m in (a, b))
        data = x + y if operation == _PLUS else x - y if operation == _MINUS else x * y
        offsets = self._offsets if offsets is None else _nl.asarray(offsets, dtype="int64")
        return dia_array._of(offsets, _of_dtype(data, dtype), self._shape)

    def multiply(self, other):
        """The product element by element with a number, a sparse array or a dense one, broadcast."""
        found = super().multiply(other)
        dense = found is not NotImplemented and _number(other) is None and not isinstance(other, sparray) and not _foreign(other)
        return found.todia() if dense and found.shape == self._shape else found

    def _times(self, values, x):
        return _native(_numerical._dia_times, *self._shape, self._offsets, values, x)

    def _times_sparse(self, other, dtype):
        if other.format != "dia":
            return super()._times_sparse(other, dtype)
        parts = (_arithmetic(_of_dtype(m._data, dtype)) for m in (self, other))
        shape = (self._shape[0], other._shape[1])
        offsets, data = _native(_numerical._dia_product, self._shape[0], *other._shape, self._offsets, next(parts), other._offsets, next(parts))
        return dia_array._of(offsets, _of_dtype(data, dtype), shape)

    def diagonal(self, k=0):
        """The diagonal `k` above the main one, a Tensor."""
        rows, cols = self._shape
        if k <= -rows or k >= cols:
            return _nl.zeros(0, dtype=self.dtype)
        first, last = max(k, 0), min(rows + k, cols)
        return self._spread([k], max(last, self._data.shape[1]))[0][first:last]


class _Editable(sparray):
    """The arrays whose elements are assigned: Python's numbers in lists or a dict, which no Tensor shares; what is computed is computed
    by compressed rows."""

    # -- what each of the two formats defines: `_put` one element, `_merge` some of a row's, `_clear` a block, a zero taking out ----

    @property
    def dtype(self):
        """The dtype of the elements."""
        return self._dtype

    def _from_parts(self, parts, shape):
        raise TypeError(f"unrecognized {self.format}_array constructor usage: a coo_array is built from triplets, then .to{self.format}()")

    def _cast(self, dtype):
        self._take(self.tocsr().astype(dtype))

    def _by_position(self):
        return self._by_rows()._by_position()

    def _pruned(self):
        return self.tocsr()._pruned()

    def _turned(self):
        return self.tocsr()._turned().asformat(self.format)

    def _multiplier(self):
        return self.tocsr()

    _summed = _one_by_one = _multiplier

    # -- answers by compressed rows ----------------------------------------------------------------------------------

    def __neg__(self):
        return -self.tocsr()

    @property
    def real(self):
        """The array of the elements' real parts."""
        return self.tocsr().real

    @property
    def imag(self):
        """The array of the elements' imaginary parts."""
        return self.tocsr().imag

    def sum(self, axis=None, dtype=None, out=None):
        """The sum of every element, or along `axis`, a Tensor; the integers' and bools' in int64."""
        return self.tocsr().sum(axis, dtype, out)

    def mean(self, axis=None, dtype=None, out=None):
        """The mean of every element, or along `axis`, the zeros counted."""
        return self.tocsr().mean(axis, dtype, out)

    # -- answers in this format --------------------------------------------------------------------------------------

    def __copy__(self):
        return self.copy()

    def astype(self, dtype, casting="unsafe", copy=True):
        """The array in `dtype`."""
        return self.tocsr().astype(dtype, casting, copy).asformat(self.format)

    def conjugate(self, copy=True):
        """The array of the elements' conjugates."""
        return self.tocsr().conjugate(copy).asformat(self.format)

    conj = conjugate

    def transpose(self, axes=None, copy=False):
        """The transpose; of an array of one axis, a copy."""
        found = super().transpose(axes, copy)
        return self.copy() if found is self else found

    def reshape(self, *shape, order="C", copy=False):
        """The array in another shape, by the position of each element in row-major order (``'F'``: column-major)."""
        found = super().reshape(*shape, order=order)
        if found is self:
            return self.copy() if copy else self
        return found.tolil() if self.format == "lil" else found

    def multiply(self, other):
        """The product element by element with a number, a sparse array or a dense one, broadcast."""
        found = self.tocsr().multiply(other)
        return found if _number(other) is None else found.asformat(self.format)

    def __truediv__(self, other):
        found = self.tocsr() / other
        return found if _number(other) is None else found.asformat(self.format)

    # -- changes in place --------------------------------------------------------------------------------------------

    def __iadd__(self, other):
        self[...] = self + other
        return self

    def __isub__(self, other):
        self[...] = self - other
        return self

    def __imul__(self, other):
        if _number(other) is None:
            return NotImplemented
        self[...] = self * other
        return self

    def __itruediv__(self, other):
        if _number(other) is None:
            return NotImplemented
        self[...] = self / other
        return self

    def setdiag(self, values, k=0):
        """Put `values`, a number or a vector, on the diagonal `k`, in place."""
        down, across, values = self._diagonal_places(values, k)
        self[down, across] = values

    def _element(self, x):
        """`x`, one number, as Python's of this array's dtype."""
        if self._dtype == "float64" and isinstance(x, (float, int)):
            return float(x)
        if isinstance(x, _nl.Tensor) and x.dtype == "float64" == self._dtype and not x.shape:
            return float(x)
        x = x.toarray() if isinstance(x, sparray) or _foreign(x) else x
        x = _of_dtype(_nl.asarray(x), self._dtype)
        if x.size != 1:
            raise ValueError("Trying to assign a sequence to an item")
        return _nl.reshape(x, ()).item()

    def _position(self, key):
        """`key` as a row and a column from 0 where it is two integers inside the array, else None."""
        if type(key) is not tuple or len(key) != 2 or len(self._shape) != 2:
            return None
        (row, col), (rows, cols) = key, self._shape
        if type(row) is not int or type(col) is not int:
            if not all(isinstance(k, _numbers.Integral) and not isinstance(k, bool) for k in key):
                return None
            row, col = int(row), int(col)
        return (row % rows, col % cols) if -rows <= row < rows and -cols <= col < cols else None

    def __setitem__(self, key, value):
        """Assign the elements at `key`, integers, slices, arrays of integers or a mask, from a number, or a dense or sparse array of their
        shape or broadcast to it; one assigned zero is no longer stored, and of a position given twice the last is kept."""
        place = self._position(key)
        if place is None:
            entries, _ = _index_entries(key, self._shape)
            row, col = entries if self.ndim == 2 else (0, *entries)
            if isinstance(row, slice) or isinstance(col, slice):
                self._assign_block(row, col, value)
                return
            if not (isinstance(row, int) and isinstance(col, int)):
                self._assign_places(row, col, value)
                return
            place = row, col
        self._put(*place, self._element(value))

    def _assign_places(self, row, col, value):
        """Assign the elements at each pair of the arrays `row` and `col`, broadcast."""
        row, col = _nl.broadcast_arrays(_nl.asarray(row), _nl.asarray(col))
        value = _operand(value)
        if isinstance(value, sparray):
            have, want = value._matrix_shape, row.shape if len(row.shape) == 2 else (1, row.size)
            if any(m not in (1, n) for m, n in zip(have, want)):
                raise ValueError("shape mismatch in assignment")
            value = _nl.reshape(_nl.broadcast_to(_nl.reshape(value.toarray(), have), want), row.shape)
        value = _fitted(_of_dtype(_nl.asarray(value), self._dtype), row.shape)
        lines = {}
        for i, j, x in zip(*(_nl.reshape(part, (-1,)).tolist() for part in (row, col, value))):
            lines.setdefault(i, {})[j] = x
        for i, new in lines.items():
            self._merge(i, new)

    def _assign_block(self, row, col, value):
        """Assign the elements at every row of `row` by every column of `col`, one of them a slice."""
        rows, cols = (_steps(entry, extent) for entry, extent in zip((row, col), self._matrix_shape))
        shape = (len(rows), len(cols))
        value = _operand(value)
        if isinstance(value, sparray):
            have = value._matrix_shape
            if any(m not in (1, n) for m, n in zip(have, shape)):
                raise ValueError("shape mismatch in assignment")
            self._assign_sparse(rows, cols, value.tocsr(), have[1])
            return
        value = _of_dtype(_nl.asarray(value), self._dtype)
        if not value.shape:
            value = value.item()
            if not value:
                self._clear(_held_once(rows), _held_once(cols))
                return
            new = dict.fromkeys(cols, value)
            for i in dict.fromkeys(rows):
                self._merge(i, new)
            return
        lines = _fitted(value, shape).tolist()
        for i, k in zip(rows, range(shape[0])) if isinstance(rows, range) else dict(zip(rows, range(shape[0]))).items():
            self._merge(i, dict(zip(cols, lines[k])))

    def _assign_sparse(self, rows, cols, value, width):
        """:meth:`_assign_block` of a csr_array of `width` columns, its elements alone gone through."""
        starts, places, values = value.indptr.tolist(), value.indices.tolist(), _of_dtype(value.data, self._dtype).tolist()
        self._clear(_held_once(rows), _held_once(cols))
        last = None if isinstance(cols, range) else dict(zip(cols, range(len(cols))))
        for i, k in zip(rows, range(len(rows))) if isinstance(rows, range) else dict(zip(rows, range(len(rows)))).items():
            first, end = starts[k:k + 2] if len(starts) > 2 else starts
            if first == end:
                continue
            if width != len(cols):
                self._merge(i, dict.fromkeys(cols, values[first]))
                continue
            self._merge(i, {cols[j]: x for j, x in zip(places[first:end], values[first:end]) if last is None or last[cols[j]] == j})

    # -- elements read -----------------------------------------------------------------------------------------------

    def __getitem__(self, key):
        place = self._position(key)
        if place is not None:
            return _numerical.asarray(self._get(*place), self._dtype)
        entries, news = _index_entries(key, self._shape)
        row, col = entries if self.ndim == 2 else (0, *entries)
        if news:
            return self.tocsr()._chosen(key, type(self))
        if isinstance(row, slice) or isinstance(col, slice) or (self.ndim == 1 and not isinstance(col, int)):
            return self._part(row, col)
        if isinstance(row, int) and isinstance(col, int):
            return _numerical.asarray(self._get(row, col), self._dtype)
        row, col = _nl.broadcast_arrays(_nl.asarray(row), _nl.asarray(col))
        found = self._gathered(*(_nl.reshape(part, (-1,)).tolist() for part in (row, col)))
        if len(row.shape) != 2:
            return coo_array(_nl.reshape(_nl.asarray(found, dtype=self._dtype), row.shape))
        answer = type(self)(row.shape, dtype=self._dtype)
        for k, value in enumerate(found):
            if value:
                answer._put(*divmod(k, row.shape[1]), value)
        return answer

    def _gathered(self, rows, cols):
        """The elements at these positions, two lists, a list."""
        return list(map(self._get, rows, cols))

    def _part(self, row, col):
        """The elements at the rows `row` and the columns `col`, one of them a slice, or at the vector `col` of an array of one axis."""
        return self.tocsr()._chosen((row, col) if self.ndim == 2 else col, type(self))


def _steps(entry, extent):
    """The indices an integer, a slice or a vector stands for along an axis of `extent`, a range or a list."""
    if isinstance(entry, slice):
        return range(*entry.indices(extent))
    if isinstance(entry, int):
        return range(entry, entry + 1)
    if len(entry.shape) != 1:
        raise IndexError("an array of indices beside a slice must have one axis")
    return entry.tolist()


def _held_once(indices):
    """`indices`, a range or a list, as a collection quick to look in, each once."""
    return indices if isinstance(indices, range) else set(indices)


def _fitted(values, shape):
    """`values` in `shape`: the axes of extent 1 aside where they agree, else broadcast."""
    if [n for n in values.shape if n != 1] == [n for n in shape if n != 1]:
        return _nl.reshape(values, shape)
    return _nl.broadcast_to(values, shape)


class lil_array(_Editable):
    """A sparse array by a list for each row, as ``scipy.sparse.lil_array``, of two axes: its elements are assigned, ``a[i, j] = x``, and its
    rows read, quickly. Fill it, then convert it, by ``tocsr``, to compute.

    Args:
        arg1: A shape, for an array of zeros; a dense array; or another sparse array, scipy.sparse's too, copied.
        shape: The extents, those of `arg1`.
        dtype: The elements' dtype; by default their own, float64 for a shape.
        copy: Accepted for SciPy's signature; the array never shares its lists.
        maxprint: The most elements ``str`` shows.

    `rows` holds the list of each row's columns, in order, and `data` that of its elements, Python's numbers.

    Examples:
        >>> from numerical.sparse import lil_array
        >>> a = lil_array((3, 4))
        >>> a[0, 1] = 5.0
        >>> a[1:, 2] = [6.0, 7.0]
        >>> a[2, 2] += 1.0
        >>> a.rows, a.data
        ([[1], [2], [2]], [[5.0], [6.0], [8.0]])
        >>> a.tocsr() @ [1.0, 1.0, 1.0, 1.0]
        numerical.Tensor([5.0, 6.0, 8.0], dtype=float64)
    """

    format = "lil"
    _ranks = (2,)

    @classmethod
    def _of(cls, rows, data, shape, dtype):
        """The array of these lists, trusted."""
        self = cls.__new__(cls)
        self.maxprint = 50
        self._rows, self._data, self._shape, self._dtype = rows, data, shape, dtype
        return self

    def _empty(self, shape, dtype):
        self._rows, self._data = [[] for _ in range(shape[0])], [[] for _ in range(shape[0])]
        self._shape, self._dtype = shape, dtype

    def _take(self, other):
        if other.format == "lil":
            self._rows, self._data = [row[:] for row in other._rows], [line[:] for line in other._data]
        else:
            other = _matrix_of(other, "lil")
            starts, places, values = (part.tolist() for part in (other.indptr, other.indices, other.data))
            self._rows, self._data = ([part[p:q] for p, q in _itertools.pairwise(starts)] for part in (places, values))
        self._shape, self._dtype = other.shape, other.dtype

    def _by_rows(self):
        starts = list(_itertools.accumulate(map(len, self._rows), initial=0))
        places, values = (list(_itertools.chain.from_iterable(part)) for part in (self._rows, self._data))
        return csr_array((_nl.asarray(values, dtype=self._dtype), _nl.asarray(places, dtype="int64"), starts), shape=self._shape)

    @property
    def rows(self):
        """The columns of each row's elements, in order, a list of lists."""
        return self._rows

    @property
    def data(self):
        """The elements of each row, a list of lists."""
        return self._data

    @property
    def nnz(self):
        """The number of elements stored."""
        return sum(map(len, self._rows))

    size = nnz

    def _get(self, row, col):
        places = self._rows[row]
        k = _bisect.bisect_left(places, col)
        return self._data[row][k] if k < len(places) and places[k] == col else 0

    def _put(self, row, col, value):
        places, values = self._rows[row], self._data[row]
        k = _bisect.bisect_left(places, col)
        if k < len(places) and places[k] == col:
            if value:
                values[k] = value
            else:
                del places[k], values[k]
        elif value:
            places.insert(k, col)
            values.insert(k, value)

    def _merge(self, row, new):
        if len(new) < 8:
            for col, value in new.items():
                self._put(row, col, value)
            return
        places, values = self._rows[row], self._data[row]
        held = dict(zip(places, values))
        held.update(new)
        for col, value in new.items():
            if not value:
                del held[col]
        places[:] = sorted(held)
        values[:] = map(held.__getitem__, places)

    def _clear(self, rows, cols):
        for i in rows:
            places, values = self._rows[i], self._data[i]
            kept = [k for k, col in enumerate(places) if col not in cols] if len(cols) < self._shape[1] else []
            if len(kept) < len(places):
                places[:], values[:] = [places[k] for k in kept], [values[k] for k in kept]

    def _part(self, row, col):
        lines = _steps(row, self._shape[0])
        part = lil_array._of([self._rows[i] for i in lines], [self._data[i] for i in lines], (len(lines), self._shape[1]), self._dtype)
        return part.tocsr()._chosen((0 if isinstance(row, int) else slice(None), col), lil_array)

    def getrow(self, i):
        """The row `i`, a lil_array of one row, of its own elements."""
        return self.getrowview(i).copy()

    def getrowview(self, i):
        """The row `i`, a lil_array of one row that shares its lists with this one: assigned, this one changes."""
        i = range(self._shape[0])[i]
        return lil_array._of([self._rows[i]], [self._data[i]], (1, self._shape[1]), self._dtype)

    def resize(self, *shape):
        """Change the shape in place: the elements outside the new one are lost, and what it adds is zero."""
        shape = _extents(shape[0] if len(shape) == 1 else shape, self._ranks)
        more = range(shape[0] - self._shape[0])
        for part in (self._rows, self._data):
            del part[shape[0]:]
            part += [[] for _ in more]
        for places, values in zip(self._rows, self._data):
            k = _bisect.bisect_left(places, shape[1])
            del places[k:], values[k:]
        self._shape = shape


_NOT_GIVEN = object()


class dok_array(_Editable):
    """A sparse array by a dictionary of its elements, as ``scipy.sparse.dok_array``, of one or two axes: its elements are assigned and read,
    ``a[i, j] += x``, in a time that does not grow with their number. Fill it, then convert it, by ``tocsr``, to compute.

    Args:
        arg1: A shape, for an array of zeros; a dense array; or another sparse array, scipy.sparse's too, copied.
        shape: The extents, those of `arg1`.
        dtype: The elements' dtype; by default their own, float64 for a shape.
        copy: Accepted for SciPy's signature; the array never shares its dictionary.
        maxprint: The most elements ``str`` shows.

    The methods of a dictionary, of positions (an integer in an array of one axis) and Python's numbers, are here: ``len``, ``in``, ``del``,
    `items`, `keys`, `values`, `get`, `setdefault`, `update`, `pop`, `popitem`, `clear`; a loop over the array is over its rows.

    Examples:
        >>> from numerical.sparse import dok_array
        >>> a = dok_array((2, 3))
        >>> a[1, 2] = 4.0
        >>> a[0, 0] += 1.5
        >>> dict(a.items()), (0, 1) in a
        ({(1, 2): 4.0, (0, 0): 1.5}, False)
        >>> a.toarray()
        numerical.Tensor([[1.5, 0.0, 0.0],
                          [0.0, 0.0, 4.0]], dtype=float64)
    """

    format = "dok"
    __reversed__ = None

    def _empty(self, shape, dtype):
        self._held, self._shape, self._dtype = {}, shape, dtype

    def _take(self, other):
        if other.format == "dok":
            self._held = other._held.copy()
        else:
            other = other.tocsr()
            places = [part.tolist() for part in other._by_position().coords]
            self._held = dict(zip(zip(*places) if other.ndim == 2 else places[0], other.data.tolist()))
        self._shape, self._dtype = other.shape, other.dtype

    def _by_position(self):
        places = list(self._held) if self.ndim == 1 else list(_itertools.chain.from_iterable(self._held))
        places = _nl.reshape(_nl.asarray(places, dtype="int64"), (-1, self.ndim))
        return coo_array._of(tuple(places[:, axis] for axis in range(self.ndim)), _nl.asarray(list(self._held.values()), dtype=self._dtype), self._shape)

    def _by_rows(self):
        return csr_array(self._by_position())

    @property
    def nnz(self):
        """The number of elements stored."""
        return len(self._held)

    size = nnz

    def _get(self, row, col):
        return self._held.get((row, col) if len(self._shape) == 2 else col, 0)

    def _gathered(self, rows, cols):
        get = self._held.get
        return [get(key, 0) for key in (zip(rows, cols) if self.ndim == 2 else cols)]

    def _put(self, row, col, value):
        key = (row, col) if len(self._shape) == 2 else col
        if value:
            self._held[key] = value
        else:
            self._held.pop(key, None)

    def _merge(self, row, new):
        both, held = self.ndim == 2, self._held
        for col, value in new.items():
            key = (row, col) if both else col
            if value:
                held[key] = value
            else:
                held.pop(key, None)

    def _clear(self, rows, cols):
        both = self.ndim == 2
        if len(rows) * len(cols) < len(self._held):
            for key in _itertools.product(rows, cols) if both else cols:
                self._held.pop(key, None)
            return
        for key in [key for key in self._held if (key[0] in rows and key[1] in cols if both else key in cols)]:
            del self._held[key]

    # -- answers in this format --------------------------------------------------------------------------------------

    def __neg__(self):
        return (-self.tocsr()).todok()

    def _sum(self, other, operation, reflected=False):
        number = _number(other)
        if operation == _PLUS and number:
            return dok_array(_arithmetic(self.toarray()) + number)
        return super()._sum(other, operation, reflected)

    def _combined(self, operation, other):
        found = super()._combined(operation, other)
        return found.todok() if operation == _PLUS else found

    def resize(self, *shape):
        """Change the shape in place, of as many axes: the elements outside the new one are lost, and what it adds is zero."""
        shape = _extents(shape[0] if len(shape) == 1 else shape)
        if len(shape) != self.ndim:
            raise NotImplementedError("resize keeps the number of axes: reshape answers another array")
        for key in [key for key in self._held if any(k >= n for k, n in zip(key if self.ndim == 2 else (key,), shape))]:
            del self._held[key]
        self._shape = shape

    # -- a dictionary ------------------------------------------------------------------------------------------------

    def _key(self, key, below=0):
        """`key`, one integer for each axis, as the dictionary's; those from ``-below`` times the extent are taken."""
        given = key if isinstance(key, tuple) else (key,)
        if len(given) != self.ndim:
            raise IndexError(f"Index {key} length needs to match self.shape")
        found = []
        for k, extent in zip(given, self._shape):
            k = _number(k)
            if not isinstance(k, _numbers.Integral) or isinstance(k, bool):
                raise IndexError(f"integer keys required. Got {key}")
            if not -below * extent <= k < extent:
                raise IndexError(f"index {key} is out of bounds for the shape {self._shape}")
            found.append(int(k) % extent)
        return tuple(found) if self.ndim == 2 else found[0]

    def __len__(self):
        return len(self._held)

    def __contains__(self, key):
        return key in self._held

    def __delitem__(self, key):
        del self._held[key]

    def items(self):
        """The positions and the elements stored, a view."""
        return self._held.items()

    def keys(self):
        """The positions stored, a view."""
        return self._held.keys()

    def values(self):
        """The elements stored, a view."""
        return self._held.values()

    def get(self, key, default=0.0):
        """The element stored at `key`, else `default`; an index below 0 counts from the end."""
        return self._held.get(self._key(key, below=1), default)

    def setdefault(self, key, default=None, /):
        """The element stored at `key`; where there is none, `default`, stored unless None."""
        key = self._key(key)
        if key not in self._held and default is not None:
            self._held[key] = self._element(default)
        return self._held.get(key)

    def update(self, val):
        """Store the elements of `val`, a dictionary, a dok_array, or pairs of a position from 0 and an element, zeros too."""
        pairs = val.items() if hasattr(val, "items") else val
        self._held.update([(self._key(key), self._element(value)) for key, value in pairs])

    def pop(self, key, default=_NOT_GIVEN, /):
        """Take the element at `key` out and answer it; where there is none, `default`, or KeyError."""
        return self._held.pop(key) if default is _NOT_GIVEN else self._held.pop(key, default)

    def popitem(self):
        """Take out the position and the element stored last, and answer them."""
        return self._held.popitem()

    def clear(self):
        """Take every element out."""
        self._held.clear()

    @classmethod
    def fromkeys(cls, iterable, value=1, /):
        """The array of `value` at each of these positions, of the least shape that holds them."""
        keys = list(iterable)
        if not keys:
            raise ValueError("cannot infer dimensions from no position")
        places = [key if isinstance(key, tuple) else (key,) for key in keys]
        found = cls(tuple(max(line) + 1 for line in zip(*places)), dtype=_nl.asarray(value).dtype)
        found.update(dict.fromkeys(keys, value))
        return found


_FORMATS = {"csr": csr_array, "csc": csc_array, "coo": coo_array, "bsr": bsr_array, "dia": dia_array, "lil": lil_array, "dok": dok_array}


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
    """Ones on the diagonal `k` of an ``m × n`` array, as ``scipy.sparse.eye_array``, by diagonals by default.

    Examples:
        >>> from numerical.sparse import eye_array
        >>> eye_array(2, 3, k=1).toarray()
        numerical.Tensor([[0.0, 1.0, 0.0],
                          [0.0, 0.0, 1.0]], dtype=float64)
    """
    m = _operator.index(m)
    n = m if n is None else _operator.index(n)
    return diags_array(_nl.ones(1, dtype=_dtype_name(dtype)), offsets=[k], shape=(m, n), format=format)


def diags_array(diagonals, /, *, offsets=0, shape=None, format=None, dtype=None):
    """The array of these diagonals, as ``scipy.sparse.diags_array``, by diagonals by default.

    Args:
        diagonals: One vector, or a list of them beside a list of `offsets`; a single element fills its diagonal.
        offsets: The diagonal of each, 0 the main one, above it positive.
        shape: The extents; by default the square the first diagonal fits.
        format: As :meth:`sparray.asformat`'s.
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
    elif len(offsets) == 1 and len(diagonals) and _number(diagonals[0]) is not None:
        diagonals = [diagonals]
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
    counts = [min(m + min(k, 0), n - max(k, 0)) for k in offsets]
    width = max([0, *(count + max(k, 0) for count, k in zip(counts, offsets))])
    lines = []
    for place, (diagonal, k, count) in enumerate(zip(diagonals, offsets, counts)):
        if count < 0:
            raise ValueError(f"Offset {k} (index {place}) out of bounds")
        if diagonal.shape[0] < count and diagonal.shape[0] != 1:
            raise ValueError(f"Diagonal length (index {place}: {diagonal.shape[0]} at offset {k}) does not agree with array size ({m}, {n}).")
        diagonal = _of_dtype(_nl.broadcast_to(diagonal, (count,)) if diagonal.shape[0] == 1 else diagonal[:count], dtype)
        first = max(k, 0)
        lines.append(_nl.concat([_nl.zeros(first, dtype=dtype), diagonal, _nl.zeros(width - first - count, dtype=dtype)]))
    return dia_array._of(_nl.asarray(offsets, dtype="int64"), _nl.stack(lines), (m, n)).asformat(format)


def random_array(shape, *, density=0.01, format="coo", dtype=None, rng=None, data_sampler=None):
    """An array of drawn elements at drawn positions, as ``scipy.sparse.random_array``: of one or two axes.

    Args:
        shape: The extents.
        density: The part of the elements stored, from 0 to 1.
        format: As :meth:`sparray.asformat`'s.
        dtype: The elements' dtype, float64 by default.
        rng: A ``numpy.random.Generator``, or a seed: SciPy's array then, element for element. Without NumPy, a ``random.Random`` or its
            seed. None draws another array at each call.
        data_sampler: A function ``f(size=n)`` that answers the elements; by default they are uniform in [0, 1), over the unit square
            for a complex dtype, over every integer for int64.

    Examples:
        >>> from numerical.sparse import random_array
        >>> a = random_array((100, 50), density=0.1, rng=7, format="csr")
        >>> a.shape, a.nnz
        ((100, 50), 500)
    """
    if not 0 <= density <= 1:
        raise ValueError("density expected to be 0 <= density <= 1")
    shape = _extents(shape)
    dtype = "float64" if dtype is None else _dtype_name(dtype)
    count = _math.prod(shape)
    size = round(density * count)
    draw = _drawer(rng)
    places = draw.places(count, size)
    if data_sampler is None:
        values = draw.integers(size) if dtype == "int64" else draw.uniform(size)
        if _is_complex(dtype):
            values = values + draw.uniform(size) * 1j
    else:
        values = _nl.asarray(data_sampler(size=size))
    coords = (places,) if len(shape) == 1 else (places % max(shape[0], 1), places // max(shape[0], 1))
    return coo_array._of(coords, _of_dtype(values, dtype), shape).asformat(format)


_LEAST, _GREATEST = -(1 << 63), (1 << 63) - 1  # int64's


class _NumPyDraw:
    """Positions and elements by one of NumPy's generators, drawn as scipy.sparse draws them."""

    def __init__(self, rng):
        self._rng = rng

    def places(self, count, size):
        return _nl.asarray(self._rng.choice(count, size=size, replace=False), dtype="int64")

    def uniform(self, size):
        return _nl.asarray(self._rng.uniform(size=size))

    def integers(self, size):
        return _nl.asarray(self._rng.integers(_LEAST, _GREATEST, size, dtype="int64"))


class _PythonDraw:
    """The same by Python's generator."""

    def __init__(self, rng):
        self._rng = rng

    def places(self, count, size):
        return _nl.asarray(self._rng.sample(range(count), size), dtype="int64")

    def uniform(self, size):
        return _nl.asarray([self._rng.random() for _ in range(size)], dtype="float64")

    def integers(self, size):
        return _nl.asarray([self._rng.randrange(_LEAST, _GREATEST) for _ in range(size)], dtype="int64")


def _drawer(rng):
    if not isinstance(rng, _random.Random):
        try:
            from numpy.random import default_rng
        except ImportError:
            rng = _random.Random(rng)
        else:
            return _NumPyDraw(default_rng(rng))  # a Generator itself
    return _PythonDraw(rng)


def block_array(blocks, *, format=None, dtype=None):
    """The array of a grid of blocks, None for one of zeros, as ``scipy.sparse.block_array``.

    Args:
        blocks: The rows of blocks, sparse or dense, as many in each.
        format: As :meth:`sparray.asformat`'s; by default the blocks' own where they share one, else ``'coo'``.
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
    shape = _held((tops[-1], lefts[-1]))
    if not placed:
        return coo_array(shape, dtype=dtype).asformat(format)
    dtype = _nl.result_type(*(b.dtype for b, _, _ in placed)) if dtype is None else _dtype_name(dtype)
    shared = {None if b is None else b.format for line in blocks for b in line if b is None or isinstance(b, sparray)}
    whole = all(isinstance(b, sparray) for line in blocks for b in line)
    if format is None and whole and shared in ({"csr"}, {"csc"}):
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
    """The Kronecker product, as ``scipy.sparse.kron``: by default by blocks where half of `B`'s elements are not zero, else by the
    position of each.

    Examples:
        >>> from numerical.sparse import eye_array, kron
        >>> kron(eye_array(2), [[1.0, 2.0]]).toarray()
        numerical.Tensor([[1.0, 2.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 2.0]], dtype=float64)
    """
    a, b = _as_sparse(A).tocoo(), _as_sparse(B).tocoo()
    _held(tuple(m * n for m, n in zip(a.shape[::-1], b.shape[::-1]))[::-1])
    if format in (None, "bsr") and a.ndim == b.ndim == 2 and a.nnz and b.nnz and 2 * b.nnz >= _math.prod(b.shape):
        a, dtype = a.tocsr(), _nl.result_type(a.dtype, b.dtype)
        blocks = _nl.reshape(_arithmetic(a.data), (-1, 1, 1)) * _arithmetic(b.toarray())
        return bsr_array._canonical(a.indptr, a.indices, _of_dtype(blocks, dtype), (a.shape[0] * b.shape[0], a.shape[1] * b.shape[1]))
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
    return (kron(eye_array(b.shape[0], dtype=dtype), a, "coo") + kron(b, eye_array(a.shape[0], dtype=dtype), "coo")).asformat(format)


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
