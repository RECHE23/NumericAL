"""Sparse linear systems: numerical.sparse.linalg's direct solvers and norms, with scipy.sparse.linalg's names, arguments, answers
and refusals."""

import math as _math
import operator as _operator
import warnings as _warnings

import numerical as _nl
from numerical import _numerical
from numerical._sparse import SparseEfficiencyWarning, _foreign, _is_complex, _of_dtype, coo_array, csc_array, csr_array, eye_array, sparray


class MatrixRankWarning(UserWarning):
    """A system whose matrix is exactly singular."""


def _read(A):
    """`A` as one of numerical.sparse's arrays, scipy.sparse's in its own format where there is one; None for a dense one."""
    if isinstance(A, sparray):
        return A
    if not _foreign(A):
        return None
    form = getattr(A, "format", None)
    return coo_array(A).asformat(form if form in ("csr", "csc") else "coo")


def _inexact(A):
    return A if A.dtype not in ("bool", "int64") else A.astype("float64")


def _by_lines(A, message, formats=("csc", "csr"), level=3):
    """`A` in one of `formats`, by columns with a warning where it is in none."""
    found = _read(A)
    if found is not None and found.format in formats:
        return found
    _warnings.warn(message, SparseEfficiencyWarning, stacklevel=level)
    return csc_array(A if found is None else found)


def _square(A, message):
    if A.shape[0] != A.shape[1]:
        raise ValueError(message)
    return A


class SuperLU:
    """The LU factorisation of a sparse matrix, :func:`splu`'s answer, as ``scipy.sparse.linalg.SuperLU``: ``Pr @ A @ Pc = L @ U``.

    `shape` and `nnz`, the elements of the two factors; `L` and `U`, csc_arrays, the first of unit diagonal; `perm_r` and `perm_c`,
    the row of `L` each row of `A` became and the column of `U` each column became.
    """

    def __init__(self, lower, upper, perm_r, perm_c):
        self._lower, self._upper = lower, upper
        self.perm_r, self.perm_c = perm_r, perm_c
        self.shape = (perm_r.shape[0], perm_c.shape[0])
        self.nnz = lower[2].shape[0] + upper[2].shape[0]

    @property
    def L(self):
        """The lower factor, of unit diagonal, a csc_array."""
        return csc_array._canonical(*self._lower, self.shape)

    @property
    def U(self):
        """The upper factor, a csc_array."""
        return csc_array._canonical(*self._upper, self.shape)

    def solve(self, rhs, trans="N"):
        """The solution of ``A x = rhs``, `rhs` a vector or a matrix; of ``A.T x = rhs`` with `trans` ``'T'``, ``A.H x = rhs`` with
        ``'H'``.

        Raises:
            ValueError: for a right-hand side that does not fit, or another `trans`.
            TypeError: for a complex right-hand side of a real matrix.
        """
        if trans not in ("N", "T", "H"):
            raise ValueError("trans must be N, T, or H")
        b = _nl.asarray(rhs)
        dtype = self._lower[2].dtype
        if _is_complex(b.dtype) and not _is_complex(dtype):
            raise TypeError(f"Cannot cast array data from dtype('{b.dtype}') to dtype('{dtype}') according to the rule 'safe'")
        if len(b.shape) not in (1, 2) or b.shape[0] != self.shape[0]:
            raise ValueError("b is of incompatible size")
        return _numerical._splu_solve("NTH".index(trans), *self._lower, *self._upper, self.perm_r, self.perm_c, _of_dtype(b, dtype))


_ORDERS = (None, "COLAMD", "MMD_ATA", "MMD_AT_PLUS_A", "NATURAL")


def _factorised(A, permc_spec, threshold, rules=None):
    """The SuperLU of a square matrix whose compressed lines are taken as columns; an incomplete one's by `rules`, the arguments of
    ``_spilu`` about its threshold."""
    if permc_spec not in _ORDERS:
        raise ValueError("invalid value for 'ColPerm' parameter")
    natural = permc_spec == "NATURAL"
    try:
        if rules is None:
            found = _numerical._splu(natural, 1.0 if threshold is None else float(threshold), *A._numeric())
        else:
            tolerance, fill, *kinds = rules
            found = _numerical._spilu(natural, tolerance, fill, 0.1 if threshold is None else float(threshold), *kinds, *A._numeric())
    except _nl.error as singular:
        raise RuntimeError("Factor is exactly singular") from singular
    return SuperLU(*found)


def splu(A, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None):
    """The LU factorisation of a square sparse matrix, to solve systems with, as ``scipy.sparse.linalg.splu``.

    Gilbert and Peierls's factorisation, by blocks of columns of one pattern, with partial pivoting; its columns are first put in an
    order of minimum degree, which keeps the factors sparse. The factors and the permutations are this order's, not SuperLU's.

    Args:
        A: The matrix, by compressed columns (another format is converted, with a warning).
        permc_spec: ``'NATURAL'`` keeps the columns' order; ``'COLAMD'`` (the default), ``'MMD_ATA'`` and ``'MMD_AT_PLUS_A'`` all
            take the order of minimum degree.
        diag_pivot_thresh: The diagonal element is the pivot where its magnitude is at least this part of its column's
            greatest, 1 by default.
        relax: Accepted for SciPy's signature; ignored.
        panel_size: Accepted for SciPy's signature; ignored.
        options: The same by SuperLU's names: `ColPerm` and `DiagPivotThresh`; the others are ignored.

    Returns:
        SuperLU: `L`, `U`, `perm_r`, `perm_c`, `shape`, `nnz` and the method ``solve(rhs, trans='N')``.

    Raises:
        ValueError: if `A` is not square.
        RuntimeError: if it is exactly singular.

    Examples:
        >>> from numerical.sparse import csc_array
        >>> from numerical.sparse.linalg import splu
        >>> lu = splu(csc_array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]]))
        >>> [round(v, 6) for v in lu.solve([6.0, 7.0, 4.0]).tolist()]
        [1.0, 2.0, 2.0]
    """
    A = _inexact(_square(_by_lines(A, "splu converted its input to CSC format", ("csc",)), "can only factor square matrices"))
    given = {"ColPerm": permc_spec, "DiagPivotThresh": diag_pivot_thresh, **(options or {})}
    return _factorised(A, given["ColPerm"], given["DiagPivotThresh"])


_DROP_RULES = ("basic", "prows", "column", "area", "secondary", "dynamic", "interp")


def _drop_rules(given):
    """The names in `given`, a string of them between commas or a sequence."""
    if given is None:
        return {"basic", "area"}
    names = given.split(",") if isinstance(given, str) else given
    try:
        names = {name.strip().lower() for name in names}
    except (AttributeError, TypeError):
        names = {None}
    if not names <= set(_DROP_RULES):
        raise ValueError("invalid value for 'ILU_DropRule' parameter")
    return names


def spilu(A, drop_tol=None, fill_factor=None, drop_rule=None, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None,
          options=None):
    """An incomplete LU factorisation of a square sparse matrix, as ``scipy.sparse.linalg.spilu``: a preconditioner of the iterative
    solvers, quicker to make and to apply than :func:`splu`'s.

    :func:`splu`'s elimination, column by column, the small elements left out as they come (Saad's ILUTP). What is left out is this
    method's, not SuperLU's: the factors differ.

    Args:
        A: The matrix, by compressed columns (another format is converted, with a warning).
        drop_tol: The tolerance, 1e-4 by default: an element of `U` under this part of its column's greatest in `A` is left out, and one
            of `L` (whose diagonal is one) under it.
        fill_factor: The elements the factors may hold for one of `A`'s, 10 by default; more than 0.
        drop_rule: The rules, between commas: ``'basic'``, the tolerance; ``'area'``, the fill bounds the factors up to each column, its
            least elements left out past it; ``'column'`` or ``'prows'``, it bounds each column on its own; ``'secondary'``, both;
            ``'dynamic'``, the tolerance doubles while the factors exceed the fill; ``'interp'``, accepted, without effect. By default
            ``'basic,area'``.
        permc_spec: The columns' order, as :func:`splu`'s.
        diag_pivot_thresh: The diagonal element is the pivot where its magnitude is at least this part of its column's greatest, 0.1
            by default.
        relax: Accepted for SciPy's signature; ignored.
        panel_size: Accepted for SciPy's signature; ignored.
        options: The same by SuperLU's names: `ILU_DropTol`, `ILU_FillFactor`, `ILU_DropRule`, `ColPerm` and `DiagPivotThresh`; the
            others are ignored.

    Returns:
        SuperLU: as :func:`splu`'s, its `solve` near the inverse of `A`.

    Raises:
        ValueError: if `A` is not square, or for an argument out of its range.
        RuntimeError: if it is exactly singular, where the elements left out do not hide it.

    Examples:
        >>> from numerical.sparse import diags_array
        >>> from numerical.sparse.linalg import LinearOperator, gmres, spilu
        >>> a = diags_array([[4.0], [-1.0], [-1.0], [-1.0]], offsets=[0, 1, -1, 10], shape=(100, 100), format="csc")
        >>> ilu = spilu(a, drop_tol=1e-3)
        >>> x, info = gmres(a, a @ ([100.0] * 100), M=LinearOperator(a.shape, matvec=ilu.solve))
        >>> info, round(float(x[50]), 4)
        (0, 100.0)
    """
    del relax, panel_size
    A = _inexact(_square(_by_lines(A, "spilu converted its input to CSC format", ("csc",)), "can only factor square matrices"))
    given = {"ColPerm": permc_spec, "DiagPivotThresh": diag_pivot_thresh, "ILU_DropTol": drop_tol, "ILU_FillFactor": fill_factor,
             "ILU_DropRule": drop_rule, **(options or {})}
    rules = _drop_rules(given["ILU_DropRule"])
    tolerance = 1e-4 if given["ILU_DropTol"] is None else _operator.pos(given["ILU_DropTol"])
    fill = 10.0 if given["ILU_FillFactor"] is None else _operator.pos(given["ILU_FillFactor"])
    if not tolerance >= 0:
        raise ValueError(f"drop_tol must not be negative, drop_tol={tolerance}")
    if not fill > 0:
        raise ValueError(f"fill_factor must be greater than 0, fill_factor={fill}")
    return _factorised(A, given["ColPerm"], given["DiagPivotThresh"],
                       (tolerance if "basic" in rules else 0.0, fill, not rules.isdisjoint({"area", "secondary"}),
                        not rules.isdisjoint({"column", "prows", "secondary"}), "dynamic" in rules))


def factorized(A):
    """A function that solves ``A x = b`` for each `b` by one factorisation, as ``scipy.sparse.linalg.factorized``.

    Examples:
        >>> from numerical.sparse import csc_array
        >>> from numerical.sparse.linalg import factorized
        >>> solve = factorized(csc_array([[2.0, 0.0], [0.0, 4.0]]))
        >>> solve([2.0, 4.0])
        numerical.Tensor([1.0, 1.0], dtype=float64)
    """
    A = _inexact(_square(_by_lines(A, "splu converted its input to CSC format", ("csc",)), "can only factor square matrices"))
    return _factorised(A, None, None).solve


def spsolve(A, b, permc_spec=None, use_umfpack=True):
    """The solution of ``A x = b`` for a square sparse matrix, by :func:`splu`'s factorisation, as ``scipy.sparse.linalg.spsolve``.

    Args:
        A: The matrix, by compressed rows or columns (another format is converted, with a warning).
        b: The right-hand side: a vector, a matrix, or a sparse array.
        permc_spec: The columns' order, as :func:`splu`'s.
        use_umfpack: Accepted for SciPy's signature; ignored.

    Returns:
        The solution: a Tensor, a vector where `b` has one column; a sparse array of `A`'s format for a sparse `b` of several. All NaN,
        with a :class:`MatrixRankWarning`, where `A` is exactly singular.

    Raises:
        ValueError: for shapes that do not fit.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import spsolve
        >>> spsolve(csr_array([[2.0, 0.0], [1.0, 4.0]]), [2.0, 9.0])
        numerical.Tensor([1.0, 2.0], dtype=float64)
    """
    del use_umfpack
    A = _inexact(_by_lines(A, "spsolve requires A be CSC or CSR matrix format"))
    beside = _read(b)
    right = _nl.asarray(b) if beside is None else beside
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square (has shape {A.shape})")
    if len(right.shape) not in (1, 2) or right.shape[0] != A.shape[0]:
        raise ValueError(f"matrix - rhs dimension mismatch ({A.shape} - {right.shape[0] if right.shape else ()})")
    dtype = _nl.result_type(A.dtype, right.dtype)
    A = A.astype(dtype)
    several = len(right.shape) == 2 and right.shape[1] != 1
    dense = _of_dtype(right if beside is None else right.toarray(), dtype)
    if not several:
        dense = _nl.reshape(dense, (-1,))
    try:  # the rows of a matrix by rows are factorised as columns: its transpose
        found = _factorised(A, permc_spec, None)
    except RuntimeError:
        if beside is not None and several:
            raise
        _warnings.warn("Matrix is exactly singular", MatrixRankWarning, stacklevel=2)
        return _nl.full(dense.shape, _math.nan, dtype=dtype)
    x = found.solve(dense, "N" if A.format == "csc" else "T")
    return type(A)(x) if beside is not None and several else x


def spsolve_triangular(A, b, lower=True, overwrite_A=False, overwrite_b=False, unit_diagonal=False):
    """The solution of ``A x = b`` for a sparse triangular matrix, as ``scipy.sparse.linalg.spsolve_triangular``.

    Args:
        A: The matrix, by compressed rows or columns (another format is converted, with a warning).
        b: The right-hand side, a vector or a matrix.
        lower: Whether `A` is lower triangular, or upper: the elements of the other side are not read.
        overwrite_A: Accepted for SciPy's signature; ignored.
        overwrite_b: Accepted for SciPy's signature; ignored.
        unit_diagonal: Whether the diagonal is one, whatever `A` holds there.

    Raises:
        LinAlgError: for a zero on the diagonal.
        ValueError: for shapes that do not fit.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import spsolve_triangular
        >>> spsolve_triangular(csr_array([[2.0, 0.0], [1.0, 4.0]]), [2.0, 9.0])
        numerical.Tensor([1.0, 2.0], dtype=float64)
    """
    del overwrite_A, overwrite_b
    A = _inexact(_by_lines(A, "CSC or CSR matrix format is required. Converting to CSC matrix."))
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square matrix but its shape is {A.shape}.")
    b = _nl.asarray(b)
    if len(b.shape) not in (1, 2):
        raise ValueError(f"b must have 1 or 2 dims but its shape is {b.shape}.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("The size of the dimensions of A must be equal to the size of the first dimension of b but the shape of A is "
                         f"{A.shape} and the shape of b is {b.shape}.")
    dtype = _nl.result_type(A.dtype, b.dtype)
    by_columns = A.format == "csc"
    try:
        return _numerical._solve_sparse_triangular(bool(lower) != by_columns, by_columns, bool(unit_diagonal), *A.astype(dtype)._numeric(),
                                                   _of_dtype(b, dtype))
    except _nl.error:
        raise _nl.LinAlgError("A is singular: zero entry on diagonal.") from None


def inv(A):
    """The inverse of a sparse matrix, a sparse array of its format, as ``scipy.sparse.linalg.inv``: seldom sparse itself.

    Examples:
        >>> from numerical.sparse import csc_array
        >>> from numerical.sparse.linalg import inv
        >>> inv(csc_array([[2.0, 0.0], [1.0, 4.0]])).toarray()
        numerical.Tensor([[0.5, 0.0],
                          [-0.125, 0.25]], dtype=float64)
    """
    found = _read(A)
    if found is None:
        raise TypeError("Input must be a sparse arrays")
    found = found if found.format in ("csr", "csc") else found.tocsr()
    _square(found, f"matrix must be square (has shape {found.shape})")
    x = spsolve(found, eye_array(found.shape[0], format="csc"))
    return type(found)(_nl.reshape(x, found.shape)) if isinstance(x, _nl.Tensor) else x


def matrix_power(A, power):
    """The product of `power` copies of a square sparse matrix, as ``scipy.sparse.linalg.matrix_power``.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import matrix_power
        >>> matrix_power(csr_array([[1, 1], [0, 1]]), 5).toarray()
        numerical.Tensor([[1, 5],
                          [0, 1]], dtype=int64)
    """
    base = _read(A)
    if base is None:
        raise TypeError("input is not sparse. use numerical.linalg.matrix_power")
    if base.ndim != 2 or base.shape[0] != base.shape[1]:
        raise TypeError("sparse matrix is not square")
    count = _operator.index(power)
    if count < 0:
        raise ValueError("exponent must be >= 0")
    if count == 0:
        return eye_array(base.shape[0], dtype=base.dtype, format=base.format)
    found = None
    while count:
        if count % 2:
            found = base if found is None else found @ base
        count //= 2
        if count:
            base = base @ base
    return found


def is_sptriangular(A):
    """Whether a sparse array is lower triangular, and whether it is upper triangular, as ``scipy.sparse.linalg.is_sptriangular``.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import is_sptriangular
        >>> is_sptriangular(csr_array([[1.0, 0.0], [2.0, 3.0]]))
        (True, False)
    """
    below, above = spbandwidth(A)
    return above == 0, below == 0


def spbandwidth(A):
    """The diagonals below the main one and above it that a sparse array's elements reach, as ``scipy.sparse.linalg.spbandwidth``.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import spbandwidth
        >>> spbandwidth(csr_array([[1.0, 0.0, 5.0], [2.0, 3.0, 0.0]]))
        (1, 2)
    """
    found = _read(A)
    whole = csr_array(A).tocoo() if found is None else found.tocoo()
    if not whole.nnz:
        return 0, 0
    above = whole.col - whole.row
    return max(-_nl.min(above).item(), 0), max(_nl.max(above).item(), 0)


def norm(x, ord=None, axis=None):
    """The norm of a sparse array, as ``scipy.sparse.linalg.norm``.

    Args:
        x: The sparse array.
        ord: For a matrix, None or ``'fro'`` (Frobenius), 2 (the greatest singular value, by :func:`svds`), 1 and -1 (the greatest and least sums of a column's magnitudes), ``inf`` and
            ``-inf`` (of a row's); for vectors, None or 2, 0 (the elements that are not zero), ``inf``, ``-inf`` or another order.
        axis: None for the whole array, an axis for the norm of each vector along it, or a pair for the matrix's.

    Returns:
        Tensor: The norm, of rank 0 for a whole array.

    Raises:
        NotImplementedError: for a matrix's order -2, its least singular value.
        ValueError: for another order, or axes out of range.
        TypeError: if `x` is not sparse.

    Examples:
        >>> import numerical
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import norm
        >>> a = csr_array([[3.0, 0.0], [4.0, 1.0]])
        >>> norm(a, 1).item(), norm(a, axis=0).tolist()
        (7.0, [5.0, 1.0])
    """
    a = _read(x)
    if a is None:
        raise TypeError("input is not sparse. use numpy.linalg.norm")
    a = _inexact(a if a.format != "coo" else a.tocsr())
    if axis is None and ord in (None, "fro", "f"):
        return _nl.linalg.norm(a.data)
    if axis is None:
        axes = tuple(range(a.ndim))
    elif isinstance(axis, tuple):
        axes = axis
    else:
        try:
            axes = (_operator.index(axis),)
        except TypeError as refused:
            raise TypeError("'axis' must be None, an integer or a tuple of integers") from refused
    if len(axes) not in (1, 2):
        raise ValueError("Improper number of dimensions to norm.")
    if not all(-a.ndim <= k < a.ndim for k in axes):
        raise ValueError(f"Invalid axis {axis!r} for an array with shape {x.shape!r}")
    sizes = abs(a)
    if len(axes) == 2:
        row, col = (k % a.ndim for k in axes)
        if row == col:
            raise ValueError("Duplicate axes given.")
        if ord in (None, "fro", "f"):
            return _nl.linalg.norm(a.data)
        if ord == 2:
            if 1 in a.shape:
                return _nl.linalg.norm(a.data)
            from numerical._sparse_eigen import svds  # which imports this module
            return svds(a, k=1, return_singular_vectors=False)[0]
        if ord == -2:
            raise NotImplementedError("the least singular value of a sparse matrix is left to svds(which='SM')")
        if ord in (1, -1, _math.inf, -_math.inf):
            sums = sizes.sum(axis=row if abs(ord) == 1 else col)
            return _nl.max(sums) if ord > 0 else _nl.min(sums)
        raise ValueError("Invalid norm order for matrices.")
    along = axes[0]
    if ord == 0:
        return a.count_nonzero(axis=along) if a.ndim == 2 else _nl.asarray(a.count_nonzero())
    if ord in (_math.inf, -_math.inf):
        found = sizes.max(axis=along) if ord > 0 else sizes.min(axis=along)
        return found.toarray() if isinstance(found, sparray) else found
    if ord == 1:
        return sizes.sum(axis=along)
    if ord in (None, 2):
        return _nl.sqrt(sizes.power(2).sum(axis=along))
    if isinstance(ord, str) or not isinstance(ord, (int, float)):
        raise ValueError("Invalid norm order for vectors.")
    return sizes.power(ord).sum(axis=along) ** (1 / ord)
