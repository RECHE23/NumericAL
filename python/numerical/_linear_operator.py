"""Matrices known by their products: :class:`numerical.sparse.linalg.LinearOperator`, in the steps of
scipy.sparse.linalg's, on Tensors."""

import numbers as _numbers
import types as _types
import warnings as _warnings

import numerical as _nl


_CODES = {"d": "float64", "f8": "float64", "f": "float32", "f4": "float32", "D": "complex128", "c16": "complex128",
          "F": "complex64", "c8": "complex64", "l": "int64", "q": "int64", "i": "int64", "i8": "int64", "i4": "int64"}


def _dtype_name(dtype):
    """The Tensor dtype for `dtype`, NumPy's codes (``'d'``, ``'f8'``) taken: its own, or for one Tensors do not offer the
    one its values are read in."""
    if isinstance(dtype, str):
        dtype = _CODES.get(dtype.lstrip("<=>"), dtype)
    try:
        return _nl.zeros(0, dtype=dtype).dtype
    except TypeError:
        kind = getattr(dtype, "kind", None)
        if kind not in ("i", "u", "f", "c"):
            raise
        if kind == "u" and getattr(dtype, "itemsize", 0) == 8:  # past int64's range
            return "float64"
        return {"f": "float64", "c": "complex128"}.get(kind, "int64")


def _number(x):
    """`x` as a Python number where it is one (a NumPy scalar, a rank-0 Tensor or array), else None."""
    if isinstance(x, _numbers.Number):
        return x.item() if hasattr(x, "item") else x
    if getattr(x, "shape", None) == () and not isinstance(x, LinearOperator):
        return _nl.asarray(x).item()
    return None


def _swapped(shape):
    return (*shape[:-2], shape[-1], shape[-2])


class LinearOperator:
    """A matrix known by its products with vectors, as ``scipy.sparse.linalg.LinearOperator``: ``op @ x``, ``op * x``,
    ``op(x)``, ``x @ op``, sums, products, powers and scalar multiples of operators, `H` and `T`.

    A subclass defines ``_matvec(x)`` or ``_matmat(X)``, ``_rmatvec`` or ``_adjoint`` for the adjoint's products, and
    calls ``super().__init__(dtype, shape)``.

    Args:
        shape: The shape ``(M, N)``; leading axes make a stack of operators.
        matvec: The product with a vector of `N` elements, called with a Tensor and answering an array-like.
        rmatvec: The adjoint's product with a vector of `M` elements.
        matmat: The product with a matrix of `N` rows; by default `matvec` of each column.
        dtype: The operator's dtype; by default the one `matvec` answers to integers.
        rmatmat: The adjoint's product with a matrix of `M` rows; by default `rmatvec` of each column.

    Raises:
        ValueError: for a shape that is not of two or more axes.

    Examples:
        >>> import numerical
        >>> from numerical.sparse.linalg import LinearOperator
        >>> op = LinearOperator((2, 2), matvec=lambda v: numerical.stack([2 * v[0], 3 * v[1]]), dtype="float64")
        >>> op @ [1.0, 1.0]
        numerical.Tensor([2.0, 3.0], dtype=float64)
        >>> (2 * op + op) @ numerical.eye(2)
        numerical.Tensor([[6.0, 0.0],
                          [0.0, 9.0]], dtype=float64)
    """

    __array_ufunc__ = None  # NumPy's operators leave their product to this one's
    __class_getitem__ = classmethod(_types.GenericAlias)

    def __new__(cls, *args, **kwargs):
        if cls is LinearOperator:
            return super().__new__(_FunctionOperator)
        if cls._matvec is LinearOperator._matvec and cls._matmat is LinearOperator._matmat:
            _warnings.warn("LinearOperator subclass should implement at least one of _matvec and _matmat.",
                           category=RuntimeWarning, stacklevel=2)
        return super().__new__(cls)

    def __init__(self, dtype, shape):
        try:
            extents = tuple(shape)
        except TypeError:
            extents = ()
        if len(extents) < 2:
            raise ValueError(f"invalid shape {shape!r} (must be at least 2-d)")
        if not all(isinstance(n, _numbers.Integral) and n >= 0 for n in extents):
            raise ValueError(f"invalid shape {extents!r}")
        self.dtype = None if dtype is None else _dtype_name(dtype)
        self.shape = tuple(int(n) for n in extents)
        self.ndim = len(extents)

    def _init_dtype(self):
        """The dtype of the product with integers, where none is given."""
        if self.dtype is None:
            try:
                self.dtype = self.matvec(_nl.zeros(self.shape[-1], dtype="int64")).dtype
            except (OverflowError, TypeError, RuntimeError):
                self.dtype = "int64"

    def _matmat(self, X):
        return _nl.stack([_nl.asarray(self._matvec(X[..., :, k])) for k in range(X.shape[-1])], axis=-1)

    def _matvec(self, x):
        return _nl.asarray(self._matmat(x[..., None]))[..., 0]

    def _rmatvec(self, x):
        if type(self)._adjoint is not LinearOperator._adjoint:
            return self.H._matvec(x)
        if type(self)._rmatmat is not LinearOperator._rmatmat:
            return _nl.asarray(self._rmatmat(x[..., None]))[..., 0]
        raise NotImplementedError("rmatvec is not defined")

    def _rmatmat(self, X):
        if type(self)._adjoint is not LinearOperator._adjoint:
            return self.H._matmat(X)
        return _nl.stack([_nl.asarray(self._rmatvec(X[..., :, k])) for k in range(X.shape[-1])], axis=-1)

    def _of_vector(self, x, adjoint):
        x = _nl.asarray(x)
        inner, outer = self.shape[-2:] if adjoint else self.shape[:-3:-1]
        column = x.shape == (inner, 1)
        if column:
            this, other = ("`rmatvec`", "`rmatmat`") if adjoint else ("`matvec`", "`matmat`")
            _warnings.warn(f"Calling {this} on 'column vectors' of shape `({inner}, 1)` was deprecated in SciPy 1.18.0 and "
                           f"will no longer be possible in SciPy 1.20.0. Please call {other} instead for identical behaviour.",
                           FutureWarning, stacklevel=3)
            x = _nl.reshape(x, (inner,))
        elif not x.shape or x.shape[-1] != inner:
            raise ValueError(f"Dimension mismatch: `x` must have a shape ending in `({inner},)`, or shape `({inner}, 1)`. "
                             f"Given shape: {x.shape}")
        y = _nl.asarray(self._rmatvec(x) if adjoint else self._matvec(x))
        stacked = _nl.broadcast_shapes(self.shape[:-2], x.shape[:-1])
        return _nl.reshape(y, (*stacked, outer, 1) if column else (*stacked, outer))

    def _of_matrix(self, X, adjoint):
        X = _nl.asarray(X)
        if len(X.shape) < 2:
            raise ValueError(f"Expected at least 2-d ndarray or matrix, not {len(X.shape)}-d")
        if X.shape[-2] != self.shape[-2 if adjoint else -1]:
            raise ValueError(f"Dimension mismatch: {self.shape}, {X.shape}")
        return _nl.asarray(self._rmatmat(X) if adjoint else self._matmat(X))

    def matvec(self, x):
        """The product with the vector `x`, or with each of a stack of them (along the last axis)."""
        return self._of_vector(x, False)

    def rmatvec(self, x):
        """The adjoint's product with the vector `x`, or with each of a stack of them (along the last axis)."""
        return self._of_vector(x, True)

    def matmat(self, X):
        """The product with the matrix `X`."""
        return self._of_matrix(X, False)

    def rmatmat(self, X):
        """The adjoint's product with the matrix `X`."""
        return self._of_matrix(X, True)

    def dot(self, x):
        """The product with `x`: a vector, a matrix, another operator, or a number."""
        if isinstance(x, LinearOperator):
            return _Product(self, x)
        number = _number(x)
        if number is not None:
            return _Scaled(self, number)
        x = _nl.asarray(x)
        n = self.shape[-1]
        if x.shape == (n,):
            return self.matvec(x)
        if len(x.shape) >= 2 and x.shape[-2] == n:
            return self.matmat(x)
        raise ValueError(f"Dimension mismatch: array input `x` must have shape `({n},)` or a shape ending in `({n}, K)` for "
                         f"some integer `K`. Given shape: {x.shape}")

    def rdot(self, x):
        """The product of `x` with this operator: `x` a vector, a matrix, another operator, or a number."""
        if isinstance(x, LinearOperator):
            return _Product(x, self)
        number = _number(x)
        if number is not None:
            return _Scaled(self, number)
        x = _nl.asarray(x)
        m = self.shape[-2]
        if x.shape == (m,):
            return self.T.matvec(x)
        if len(x.shape) >= 2 and x.shape[-1] == m:
            return _nl.swapaxes(self.T.matmat(_nl.swapaxes(x, -1, -2)), -1, -2)
        raise ValueError(f"Dimension mismatch: `x` must have shape `({m},)` or a shape ending in `(K, {m})` for some integer "
                         f"`K`. Given shape: {x.shape}.")

    def __call__(self, x):
        return self @ x

    def __mul__(self, x):
        return self.dot(x)

    def __rmul__(self, x):
        return self.rdot(x)

    def __matmul__(self, other):
        if _number(other) is not None:
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self.dot(other)

    def __rmatmul__(self, other):
        if _number(other) is not None:
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self.rdot(other)

    def __truediv__(self, other):
        number = _number(other)
        if number is None:
            raise ValueError("Can only divide a linear operator by a scalar.")
        return _Scaled(self, 1.0 / number)

    def __pow__(self, p):
        number = _number(p)
        return NotImplemented if number is None else _Power(self, number)

    def __add__(self, x):
        return _Sum(self, x) if isinstance(x, LinearOperator) else NotImplemented

    def __neg__(self):
        return _Scaled(self, -1)

    def __sub__(self, x):
        return self + (-x)

    def __repr__(self):
        dtype = "unspecified dtype" if self.dtype is None else f"dtype={self.dtype}"
        return f"<{'x'.join(map(str, self.shape))} {type(self).__name__} with {dtype}>"

    def adjoint(self):
        """The conjugate transpose, an operator."""
        return self._adjoint()

    @property
    def H(self):
        """The conjugate transpose, an operator."""
        return self.adjoint()

    def transpose(self):
        """The transpose, an operator."""
        return self._transpose()

    @property
    def T(self):
        """The transpose, an operator."""
        return self.transpose()

    def _adjoint(self):
        return _Adjoint(self)

    def _transpose(self):
        return _Transposed(self)


class _FunctionOperator(LinearOperator):
    """The operator of four functions, those not given None."""

    def __init__(self, shape, matvec, rmatvec=None, matmat=None, dtype=None, rmatmat=None):
        super().__init__(dtype, shape)
        self.args = ()
        self._functions = (matvec, rmatvec, matmat, rmatmat)
        self._init_dtype()

    def _matvec(self, x):
        if self._functions[0] is None:
            raise NotImplementedError("matvec is not defined")
        return self._functions[0](x)

    def _rmatvec(self, x):
        if self._functions[1] is None:
            raise NotImplementedError("rmatvec is not defined")
        return self._functions[1](x)

    def _matmat(self, X):
        return super()._matmat(X) if self._functions[2] is None else self._functions[2](X)

    def _rmatmat(self, X):
        if self._functions[3] is not None:
            return self._functions[3](X)
        return _nl.stack([_nl.asarray(self._rmatvec(X[..., :, k])) for k in range(X.shape[-1])], axis=-1)

    def _adjoint(self):
        matvec, rmatvec, matmat, rmatmat = self._functions
        return _FunctionOperator(_swapped(self.shape), rmatvec, matvec, rmatmat, self.dtype, matmat)


class _Adjoint(LinearOperator):
    """The conjugate transpose of an operator, by its adjoint's products."""

    def __init__(self, A):
        super().__init__(A.dtype, _swapped(A.shape))
        self.args = (A,)

    def _matvec(self, x):
        return self.args[0]._rmatvec(x)

    def _rmatvec(self, x):
        return self.args[0]._matvec(x)

    def _matmat(self, X):
        return self.args[0]._rmatmat(X)

    def _rmatmat(self, X):
        return self.args[0]._matmat(X)


class _Transposed(_Adjoint):
    """The transpose of an operator: the conjugate of its adjoint's products with conjugates."""

    def _matvec(self, x):
        return _nl.conj(super()._matvec(_nl.conj(x)))

    def _rmatvec(self, x):
        return _nl.conj(super()._rmatvec(_nl.conj(x)))

    def _matmat(self, X):
        return _nl.conj(super()._matmat(_nl.conj(X)))

    def _rmatmat(self, X):
        return _nl.conj(super()._rmatmat(_nl.conj(X)))


def _common_dtype(operators, *numbers):
    return _nl.result_type(*(A.dtype for A in operators if A.dtype is not None), *numbers)


class _Sum(LinearOperator):
    """The sum of two operators."""

    def __init__(self, A, B):
        if A.shape[-2:] != B.shape[-2:]:
            raise ValueError(f"cannot add {A} and {B}: shape mismatch")
        super().__init__(_common_dtype((A, B)), (*_nl.broadcast_shapes(A.shape[:-2], B.shape[:-2]), *A.shape[-2:]))
        self.args = (A, B)

    def _matvec(self, x):
        return self.args[0].matvec(x) + self.args[1].matvec(x)

    def _rmatvec(self, x):
        return self.args[0].rmatvec(x) + self.args[1].rmatvec(x)

    def _matmat(self, X):
        return self.args[0].matmat(X) + self.args[1].matmat(X)

    def _rmatmat(self, X):
        return self.args[0].rmatmat(X) + self.args[1].rmatmat(X)

    def _adjoint(self):
        A, B = self.args
        return A.H + B.H


class _Product(LinearOperator):
    """The product of two operators."""

    def __init__(self, A, B):
        if A.shape[-1] != B.shape[-2]:
            raise ValueError(f"cannot multiply {A} and {B}: shape mismatch")
        super().__init__(_common_dtype((A, B)),
                         (*_nl.broadcast_shapes(A.shape[:-2], B.shape[:-2]), A.shape[-2], B.shape[-1]))
        self.args = (A, B)

    def _matvec(self, x):
        return self.args[0].matvec(self.args[1].matvec(x))

    def _rmatvec(self, x):
        return self.args[1].rmatvec(self.args[0].rmatvec(x))

    def _matmat(self, X):
        return self.args[0].matmat(self.args[1].matmat(X))

    def _rmatmat(self, X):
        return self.args[1].rmatmat(self.args[0].rmatmat(X))

    def _adjoint(self):
        A, B = self.args
        return B.H @ A.H


class _Scaled(LinearOperator):
    """An operator times a number."""

    def __init__(self, A, alpha):
        if isinstance(A, _Scaled):
            A, before = A.args
            alpha = alpha * before
        super().__init__(_common_dtype((A,), alpha), A.shape)
        self.args = (A, alpha)

    def _matvec(self, x):
        return self.args[1] * self.args[0].matvec(x)

    def _rmatvec(self, x):
        return self.args[1].conjugate() * self.args[0].rmatvec(x)

    def _matmat(self, X):
        return self.args[1] * self.args[0].matmat(X)

    def _rmatmat(self, X):
        return self.args[1].conjugate() * self.args[0].rmatmat(X)

    def _adjoint(self):
        A, alpha = self.args
        return A.H * alpha.conjugate()


class _Power(LinearOperator):
    """An operator applied a number of times."""

    def __init__(self, A, p):
        if A.shape[-2] != A.shape[-1]:
            raise ValueError(f"square core-dimensions of LinearOperator expected, got {A!r}")
        if isinstance(p, complex) or int(p) != p or p < 0:
            raise ValueError("non-negative integer expected as p")
        super().__init__(A.dtype, A.shape)
        self.args = (A, int(p))

    def _applied(self, product, x):
        for _ in range(self.args[1]):
            x = product(x)
        return x

    def _matvec(self, x):
        return self._applied(self.args[0].matvec, x)

    def _rmatvec(self, x):
        return self._applied(self.args[0].rmatvec, x)

    def _matmat(self, X):
        return self._applied(self.args[0].matmat, X)

    def _rmatmat(self, X):
        return self._applied(self.args[0].rmatmat, X)

    def _adjoint(self):
        A, p = self.args
        return A.H ** p


class MatrixLinearOperator(LinearOperator):
    """The operator of a matrix `A`: a Tensor, or one of scipy.sparse's."""

    def __init__(self, A):
        super().__init__(A.dtype, A.shape)
        self.A = A
        self.args = (A,)
        self._conjugate_transpose = None

    def _matvec(self, x):
        if len(self.shape) > 2:
            return super()._matvec(x)
        return self.A @ x if len(x.shape) == 1 else _nl.swapaxes(_nl.asarray(self.A @ _nl.swapaxes(x, -1, -2)), -1, -2)

    def _matmat(self, X):
        return self.A @ X

    def _adjoint(self):
        if self._conjugate_transpose is None:
            turned = _nl.swapaxes(self.A, -1, -2) if isinstance(self.A, _nl.Tensor) else self.A.T
            self._conjugate_transpose = MatrixLinearOperator(turned.conj())
        return self._conjugate_transpose


class IdentityOperator(LinearOperator):
    """The operator that answers its operand."""

    def _matvec(self, x):
        return x

    _rmatvec = _matmat = _rmatmat = _matvec

    def _adjoint(self):
        return self


def aslinearoperator(A):
    """`A` as a :class:`LinearOperator`, as ``scipy.sparse.linalg.aslinearoperator``.

    Args:
        A: A LinearOperator (answered as it is), a matrix (a Tensor or an array-like, a vector read as one row, or one of
            scipy.sparse's, whose products stay its own), or an object with a `shape` and a method `matvec` (`rmatvec`,
            `rmatmat` and `dtype` where it has them).

    Raises:
        TypeError: for anything else.

    Examples:
        >>> from numerical.sparse.linalg import aslinearoperator
        >>> aslinearoperator([[1.0, 2.0], [3.0, 4.0]])
        <2x2 MatrixLinearOperator with dtype=float64>
    """
    if isinstance(A, LinearOperator):
        return A
    if hasattr(A, "tocsr") and hasattr(A, "shape"):
        # A format of elements to assign converts itself at each product: once here.
        return MatrixLinearOperator(A.tocsr() if getattr(A, "format", None) in ("lil", "dok") else A)
    if hasattr(A, "shape") and hasattr(A, "matvec"):
        return LinearOperator(A.shape, A.matvec, rmatvec=getattr(A, "rmatvec", None), rmatmat=getattr(A, "rmatmat", None),
                              dtype=getattr(A, "dtype", None))
    A = _nl.asarray(A)
    return MatrixLinearOperator(A if len(A.shape) >= 2 else _nl.reshape(A, (1, -1)))
