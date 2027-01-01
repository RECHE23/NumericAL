"""Some eigenvalues and singular values of large matrices known by their products: numerical.sparse.linalg's eigsh, eigs and svds, with
scipy.sparse.linalg's names, arguments, answers and refusals, by the Lanczos process restarted thickly (Wu and Simon) and Arnoldi's by
Krylov and Schur's (Stewart), which draw the same subspaces as ARPACK's implicit restarts."""

import math as _math
import operator as _operator
import random as _random
import sys as _sys
import warnings as _warnings
from array import array as _array

import numerical as _nl
from numerical import _numerical
from numerical._krylov import gmres, lsmr
from numerical._linear_operator import LinearOperator, _dtype_name, aslinearoperator
from numerical._sparse import _arithmetic, _foreign, _is_complex, _native, _of_dtype, csc_array, eye_array, sparray
from numerical._sparse_solve import splu


class ArpackError(RuntimeError):
    """A failure of :func:`eigsh` or :func:`eigs`, by the number and the words of ARPACK's."""

    def __init__(self, info, infodict=None):
        super().__init__(f"ARPACK error {info}: {(infodict or {}).get(info, 'Unknown error')}")


class ArpackNoConvergence(ArpackError):
    """The iterations ended before every eigenvalue asked was found: `eigenvalues` and `eigenvectors` hold those that were."""

    def __init__(self, msg, eigenvalues, eigenvectors):
        super().__init__(-1, {-1: msg})
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors


_WHICH = ("LM", "SM", "LA", "SA", "BE")


def _chosen(values, count, which):
    """The places of the `count` of `values`, in increasing order, that `which` asks for, the most wanted first."""
    places = list(range(len(values)))
    if which == "BE":  # from each end in turn, the high one first
        ends = [p for pair in zip(reversed(places), places) for p in pair]
        return ends[:count]
    key = {"LM": lambda p: -abs(values[p]), "SM": lambda p: abs(values[p]), "LA": lambda p: -values[p], "SA": lambda p: values[p]}[which]
    return sorted(places, key=key)[:count]


class _Start:
    """Vectors of numbers in [-1, 1]: `rng`'s, or the same at each call."""

    def __init__(self, rng, n, dtype):
        self._rng = rng if hasattr(rng, "uniform") else _random.Random(0 if rng is None else rng)
        self._n, self._dtype = n, dtype

    def __call__(self):
        if isinstance(self._rng, _random.Random):  # 64 bits a number, whatever the order of bytes here
            values = _array("q", self._rng.randbytes(8 * self._n))
            if _sys.byteorder == "big":
                values.byteswap()
            return _of_dtype(_nl.asarray(values).astype("float64") * 2.0**-63, self._dtype)
        return _of_dtype(_nl.asarray(self._rng.uniform(low=-1.0, high=1.0, size=self._n)), self._dtype)


class _Lanczos:
    """The eigenvalues of `apply`, self-adjoint for the inner product of `weigh` (None for the plain one), asked by `which`."""

    def __init__(self, apply, weigh, dtype, k, ncv, which, tol, scale=1.0, inverse=False):
        self._apply, self._weigh, self._dtype, self._inverse = apply, weigh, dtype, inverse
        self.dtype, self.scale = dtype, scale
        self._k, self._ncv, self._which = k, ncv, which
        self._eps = _nl.finfo(dtype).eps
        self._tol = tol if tol > 0 else self._eps
        self._floor = self._eps ** (2 / 3) * min(scale, 1.0)  # ARPACK's, under which a tolerance is no more relative, of `apply` unscaled
        self._basis = self._weighed = None  # the vectors, and the inner product's matrix times each: the same without one
        self._count, self._last = 0, None  # how many there are, and the last
        self._projected = []  # the matrix in the basis, real and symmetric: the rows of its lower triangle
        self._couplings = []  # the next row's elements before the diagonal
        self._found_before = set()  # the places in the basis of the eigenvectors found before the last restart
        self.converged = 0
        self._rounding = 0.0  # of the greatest eigenvalue
        self._products = 0
        self._near = 0  # the solutions in a row whose estimates were all within the matrix's rounding
        self.surveyed = True  # whether the first eigenvalue not asked is told apart, and none before it is still to come
        self.values, self._coordinates = [], None

    def _inner(self, x, weighed):
        return _nl.vdot(x, weighed).item()

    def _pair(self, x):
        return x, x if self._weigh is None else self._weigh(x)

    def _cleared(self, x):
        """`x` less its components along the basis, taken twice; it weighed; the sum of the two; and its norm before and after. It is
        weighed again after each pass: brought up to date with `x`, the rounding would grow from one step to the next."""
        if self._weigh is None:
            x, found, before, after = _native(_numerical._krylov_clear, self._basis, x)
            return x, x, found.tolist(), before, after
        weighed = self._weigh(x)
        before, found = self._length(x, weighed), 0.0
        for _ in range(2):
            c = _native(_numerical._krylov_components, self._weighed, x)
            found = found + c
            x, weighed = self._pair(_native(_numerical._krylov_subtract, self._basis, c, x))
        return x, weighed, found.tolist(), before, self._length(x, weighed)

    def _length(self, x, weighed):
        return _math.sqrt(max(self._inner(x, weighed).real, 0.0))

    def _add(self, x, weighed, size):
        self._last = _native(_numerical._krylov_add, self._basis, x, 1.0 / size)
        if self._weigh is not None:
            _native(_numerical._krylov_add, self._weighed, weighed, 1.0 / size)
        self._count += 1

    def _emptied(self, x):
        """No vector yet, of the length of `x`."""
        self._basis = _native(_numerical._krylov_basis, self._ncv + 1, x)
        self._weighed = self._basis if self._weigh is None else _native(_numerical._krylov_basis, self._ncv + 1, x)
        self._count = 0

    def _turned(self, by):
        """The combinations of the vectors by the rows of `by`, in their place, and the one after those, the last, after them."""
        by = _of_dtype(by, self._dtype)
        for basis in (self._basis,) if self._weigh is None else (self._basis, self._weighed):
            _native(_numerical._krylov_turn, basis, by)
        self._count = by.shape[0] + (1 if self._count > by.shape[1] else 0)

    def start(self, x):
        """Begin with the vector `x`. ``ArpackError`` for zero."""
        x, weighed = self._pair(x)
        size = self._length(x, weighed)
        if size == 0:
            raise ArpackError(-9, {-9: "Starting vector is zero."})
        self._emptied(x)
        self._add(x, weighed, size)

    def _another(self, fresh):
        """A vector orthogonal to the basis, once it spans an invariant subspace."""
        for _ in range(5):
            x, weighed, _, whole, size = self._cleared(fresh())
            if size > 1e3 * self._eps * whole:
                x, weighed, _, _, size = self._cleared(1.0 / size * x)
                if self._inverse:  # into its range: what it takes to nothing beside the others would stay in the eigenvectors
                    image, beside, _, _, length = self._cleared(self._apply(1.0 / size * x))
                    if length > 0:
                        x, weighed, _, _, size = self._cleared(1.0 / length * image)
                return x, weighed, size
        raise ArpackError(-9999, {-9999: "Could not build an Arnoldi factorization."})

    def extend(self, fresh, n):
        """Bring the basis to `ncv` vectors, and one more; the last one's coupling to it, 0 where the basis is invariant."""
        rows = self._projected
        coupling = 0.0
        for step in range(len(rows), self._ncv):
            x, weighed, components, whole, size = self._cleared(self._apply(self._last))
            self._products += 1
            rows.append([*self._couplings, self._diagonal(components[step])])  # the couplings to the steps before, real as the diagonal is
            coupling = size if size > self._eps * whole * 10 else 0.0
            self._couplings = [0.0] * step + [coupling]
            if self._count == n:
                return 0.0
            if coupling == 0.0:
                x, weighed, size = self._another(fresh)
            self._add(x, weighed, size)
        return coupling

    def _diagonal(self, c):
        """The real number an element of the diagonal is, to rounding: of an inverse at an eigenvalue, whose pivot is a rounding of any phase,
        that of its magnitude."""
        rounding = self._inverse and abs(c.imag) > 1e-3 * abs(c.real)
        return _math.copysign(abs(c), c.real) if rounding else c.real

    def solve(self, coupling):
        """The eigenvalues in the basis, and how many of those asked have converged."""
        size = len(self._projected)
        whole = _nl.asarray([row + [0.0] * (size - len(row)) for row in self._projected])
        # An eigenvector found is kept apart: among equal eigenvalues it would be mixed again with those not found yet.
        apart = [i for i in range(size) if i in self._found_before]
        rest = [i for i in range(size) if i not in self._found_before]
        values, vectors = _nl.linalg.eigh(whole[_nl.asarray(rest)][:, _nl.asarray(rest)])  # of the lower triangle
        joined = [*(self._projected[i][i] for i in apart), *values.tolist()]
        if apart:
            columns = _nl.concat([_nl.eye(size)[:, _nl.asarray(apart)], _nl.eye(size)[:, _nl.asarray(rest)] @ vectors], axis=1)
            order = sorted(range(size), key=joined.__getitem__)
            joined, vectors = [joined[p] for p in order], columns[:, _nl.asarray(order)]
        # Each estimate is held to its own eigenvalue: near a `sigma` that is one, the greatest is 1e15 times those beside it.
        top = max(map(abs, joined))
        self._rounding = rounding = self._eps * top
        self.values, self._coordinates = self._parted(joined, vectors, 100 * self._eps)
        last = [abs(coupling * c) for c in self._coordinates[-1].tolist()]
        wanted = _chosen(self.values, self._k, self._which)
        own = [top if self._nothing(v) else abs(v) for v in self.values]  # a zero, to rounding, has no other measure than the greatest
        self.found = [p for p in wanted if last[p] <= max(self._eps * own[p], self._tol * max(self._floor, abs(self.values[p])))]
        self._near = self._near + 1 if all(last[p] <= 100 * self._eps * own[p] for p in wanted) else 0
        if self._near > 5:  # they fall no further
            self.found = wanted
        self.converged = len(self.found)
        beyond = _chosen(self.values, self._k + 1, self._which)[self._k:]
        self.surveyed = all(last[p] <= max(1e-3 * min(abs(self.values[p] - self.values[q]) for q in (wanted[0], wanted[-1])), 1e6 * rounding) for p in beyond)
        return self.converged

    def _nothing(self, value):
        """Whether an eigenvalue is zero, to the rounding of the matrix; of an inverse, one beside a greater is still its own."""
        return not self._inverse and abs(value) <= 10 * self._rounding

    def alike(self, value, other):
        """Whether two answers for an eigenvalue agree."""
        return abs(value - other) <= 1e-6 * max(abs(value), abs(other)) or (self._nothing(value) and self._nothing(other))

    @staticmethod
    def _parted(values, vectors, spread):
        """The eigenvectors, those of eigenvalues equal within `spread` of them turned among themselves so that one alone holds what all of them have
        of the last vector, the last of them: the others are found, whatever copies of that eigenvalue are still to come."""
        values, turned, first = list(values), [], 0
        while first < len(values):
            end = first + 1
            while end < len(values) and values[end] - values[first] <= spread * max(abs(values[first]), abs(values[end])):
                end += 1
            part = vectors[:, first:end]
            tail = part[-1].tolist()
            size = _math.hypot(*tail)
            if end - first > 1 and size > 0:
                tail = [c / size for c in tail]
                tail[-1] += _math.copysign(1.0, tail[-1])
                mirror = _nl.asarray(tail, dtype=part.dtype)
                part = part - (part @ mirror)[:, None] * (2.0 / float(_nl.vdot(mirror, mirror)) * mirror)
                values[first:end] = [sum(values[first:end]) / (end - first)] * (end - first)
            turned.append(part)
            first = end
        return values, _nl.concat(turned, axis=1)

    def _factors(self, places):
        """The eigenvectors at `places` in the basis, a row for each."""
        return _nl.transpose(self._coordinates[:, _nl.asarray(places)])

    def restart(self, coupling):
        """Keep the wanted eigenvectors, and some more as they converge, with the last vector after them."""
        size = len(self._projected)
        kept = min(self._k + max((size - self._k) // 4, min(self.converged, (size - self._k) // 2), 1), size - 1)
        places = _chosen(self.values, kept, self._which)
        self._turned(self._factors(places))
        tail = self._coordinates[-1].tolist()
        self._projected = [[0.0] * i + [self.values[p]] for i, p in enumerate(places)]
        self._found_before = {i for i, p in enumerate(places) if p in self.found}
        self._couplings = [0.0 if i in self._found_before else coupling * tail[p] for i, p in enumerate(places)]

    @staticmethod
    def measure(value):
        """What two answers are compared by: of eigenvalues wanted as much, any will do."""
        return value

    def rounds(self):
        """The restarts of ARPACK's that take as many products, what `maxiter` counts: these keep more vectors, and take fewer each."""
        return (self._products - self._k) // (self._ncv - self._k)

    def renew(self, fresh):
        """Keep the eigenvectors found, and go on from a drawn vector orthogonal to them."""
        factors = self._factors(self.found)
        if self._count > factors.shape[1]:  # without the vector after them
            factors = _nl.concat([factors, _nl.zeros((len(self.found), self._count - factors.shape[1]), dtype=factors.dtype)], axis=1)
        self._turned(factors)
        self._projected = [[0.0] * i + [self.values[p]] for i, p in enumerate(self.found)]
        self._couplings, self._found_before = [0.0] * len(self.found), set(range(len(self.found)))
        self._add(*self._another(fresh))

    def eigenvectors(self, places):
        """The eigenvectors at `places`, a column for each."""
        return _nl.transpose(self._combined(self._factors(places)))

    def _combined(self, by):
        return _native(_numerical._krylov_combine, self._basis, _of_dtype(by, self._dtype))


def _matrix(A):
    """`A` as it is held: one of numerical.sparse's arrays, a LinearOperator, or a Tensor."""
    if isinstance(A, (sparray, LinearOperator)):
        return A
    if _foreign(A):
        return csc_array(A)
    return aslinearoperator(A) if hasattr(A, "matvec") else _nl.asarray(A)


def _products(A, dtype):
    """The function ``x -> A x`` in `dtype`."""
    if isinstance(A, sparray) and _nl.result_type(A.dtype, dtype) == dtype:
        lines = A._multiplier()
        values = _arithmetic(_of_dtype(lines._data, dtype))
        return lambda x: lines._times(values, x)
    apply = aslinearoperator(A).matvec
    return lambda x: _of_dtype(apply(x), dtype)


def _solves(A, dtype, tol):
    """The function ``b -> x``, ``A x = b``: by one factorisation of a matrix, by :func:`gmres` for an operator."""
    if isinstance(A, LinearOperator):
        rtol = tol if tol > 0 else 2 * _nl.finfo(dtype).eps

        def solve(b):
            x, info = gmres(A, b, rtol=rtol, atol=0.0)
            if info != 0:
                raise ValueError(f"Error in inverting M: function gmres did not converge (info = {info}).")
            return _of_dtype(x, dtype)
        return solve
    if isinstance(A, sparray):
        return splu(A.tocsc().astype(dtype)).solve
    factor = _nl.lu_factor(_of_dtype(A, dtype))
    return lambda b: _nl.lu_solve(factor, b)


def _shifted(A, M, sigma):
    """``A - sigma M``, of the kind of `A` and `M`."""
    if sigma == 0:
        return A
    n = A.shape[0]
    if isinstance(A, LinearOperator) or isinstance(M, LinearOperator):
        beside = aslinearoperator(eye_array(n) if M is None else M)
        return aslinearoperator(A) - sigma * beside
    if M is None:
        M = eye_array(n) if isinstance(A, sparray) else _nl.eye(n)
    if isinstance(A, sparray) and not isinstance(M, sparray):
        M = csc_array(M)
    return A - sigma * M


def _operators(A, M, sigma, mode, Minv, OPinv, dtype, tol):
    """The operator whose eigenvalues are found, the matrix of its inner product (None for the plain one), and the function from
    its eigenvalues to those of `A`."""
    weigh = None if M is None else _products(M, dtype)
    if sigma is None:
        if OPinv is not None:
            raise ValueError("OPinv should not be specified with sigma = None.")
        apply = _products(A, dtype)
        if M is None:
            if Minv is not None:
                raise ValueError("Minv should not be specified with M = None.")
            return apply, None, lambda v: v
        invert = _solves(M, dtype, tol) if Minv is None else _products(Minv, dtype)
        return lambda x: invert(apply(x)), weigh, lambda v: v
    if Minv is not None:
        raise ValueError("Minv should not be specified when sigma is specified.")
    if mode not in ("normal", "buckling", "cayley"):
        raise ValueError(f"unrecognized mode '{mode}'")
    if mode != "normal" and sigma == 0:  # the transformation is then the same number for every eigenvalue
        raise ValueError(f"mode '{mode}' needs a sigma other than 0")
    solve = _solves(_shifted(A, M, sigma), dtype, tol) if OPinv is None else _products(OPinv, dtype)
    if mode == "normal":
        return (solve if weigh is None else lambda x: solve(weigh(x))), weigh, lambda v: 1 / v + sigma
    apply = _products(A, dtype)
    if mode == "buckling":
        return lambda x: solve(apply(x)), apply, lambda v: sigma * v / (v - 1)
    return (lambda x: solve(apply(x) + sigma * (x if weigh is None else weigh(x)))), weigh, lambda v: sigma * (v + 1) / (v - 1)


def eigsh(A, k=6, M=None, sigma=None, which='LM', v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True, Minv=None,
          OPinv=None, mode='normal', rng=None):
    """`k` eigenvalues and eigenvectors of a symmetric (Hermitian) matrix, as ``scipy.sparse.linalg.eigsh``: ``A x = w x``, or
    ``A x = w M x``.

    The Lanczos process, restarted from the eigenvectors it approaches. Finding the eigenvalues of least magnitude, or some inside
    the spectrum, is much quicker near a `sigma` than by `which`.

    Args:
        A: The matrix: a sparse array, scipy.sparse's too, a dense one, or a :class:`LinearOperator`.
        k: The number of eigenvalues, less than the order.
        M: The matrix of a generalised problem, symmetric positive definite.
        sigma: A number near which the eigenvalues are sought, by the systems ``(A - sigma M) x = b``: `which` then speaks of
            ``1 / (w - sigma)``, ``'LM'`` asking those nearest to `sigma`: of two as near to rounding, either.
        which: ``'LM'`` the greatest magnitudes, ``'SM'`` the least, ``'LA'`` the greatest values, ``'SA'`` the least, ``'BE'`` from both
            ends (real matrices).
        v0: The first vector; by default the same drawn one at each call.
        ncv: The vectors kept, more than `k`; ``max(2 k + 1, 20)`` by default, ``max(4 k + 2, 50)`` for ``'SM'``.
        maxiter: The most restarts, each of ``ncv - k`` products as SciPy's, ten times the order by default.
        tol: The relative accuracy, 0 for the machine's.
        return_eigenvectors: Whether to give the eigenvectors too.
        Minv: The operator ``M⁻¹``, in place of a factorisation of `M`, without `sigma`.
        OPinv: The operator ``(A - sigma M)⁻¹``, in place of a factorisation, with `sigma`.
        mode: With `sigma`, the transformation: ``'normal'``, ``'buckling'`` (``A`` positive definite, `M` indefinite) or
            ``'cayley'``.
        rng: The seed, or the generator with a method `uniform`, of the vectors drawn.

    Returns:
        The eigenvalues, in increasing order, and a matrix of a unit eigenvector a column; or the eigenvalues alone. With a `sigma`
        nearly equal to an eigenvalue, above all a repeated one, the other eigenvalues are as accurate but their vectors may be less so:
        ``A v - w v`` is held under the square root of the precision times the norms of the matrix and of `v` (1.5e-8 of them in double
        precision), and ``A v - w M v`` under the same times ``|A| + |w| |M|``: where the masses span many orders of magnitude, the
        greatest eigenvalues keep fewer digits, by the ratio of the masses, as the matrices themselves define them.

    Raises:
        ArpackNoConvergence: where `maxiter` restarts do not find them all, or a `sigma` at an eigenvalue hides one past that bound; it
            holds those found.
        ValueError: for shapes or arguments that do not fit.

    Examples:
        >>> from numerical.sparse import diags_array
        >>> from numerical.sparse.linalg import eigsh
        >>> a = diags_array([[2.0], [-1.0], [-1.0]], offsets=[0, 1, -1], shape=(100, 100))
        >>> [round(w, 6) for w in eigsh(a, 2, return_eigenvectors=False).tolist()]
        [3.996131, 3.999033]
        >>> [round(w, 6) for w in eigsh(a, 2, sigma=0.0, return_eigenvectors=False).tolist()]
        [0.000967, 0.003869]
    """
    A = _matrix(A)
    if len(A.shape) != 2:
        raise ValueError(f"{len(A.shape)}-dimensional `A` is unsupported, expected 2-D.")
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square matrix (shape={A.shape})")
    dtype = A.dtype if A.dtype in ("float32", "float64", "complex64", "complex128") else "float64"
    if _is_complex(dtype):
        if mode != "normal":
            raise ValueError(f"mode={mode} cannot be used with complex matrix A")
        if which == "BE":
            raise ValueError("which='BE' cannot be used with complex matrix A")
    if M is not None:
        M = _matrix(M)
        if M.shape != A.shape:
            raise ValueError(f"wrong M dimensions {M.shape}, should be {A.shape}")
        if M.dtype != A.dtype:
            _warnings.warn("M does not have the same type precision as A. This may adversely affect ARPACK convergence", stacklevel=2)
            dtype = _nl.result_type(dtype, M.dtype)
    n, k = A.shape[0], _operator.index(k)
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if k >= n:
        _warnings.warn("k >= N for N * N square matrix. Attempting to use scipy.linalg.eigh instead.", RuntimeWarning, stacklevel=2)
        for name, matrix in (("A", A), ("M", M)):
            if isinstance(matrix, LinearOperator):
                raise TypeError(f"Cannot use scipy.linalg.eigh for LinearOperator {name} with k >= N.")
        if isinstance(A, sparray):
            raise TypeError("Cannot use scipy.linalg.eigh for sparse A with k >= N. Use scipy.linalg.eigh(A.toarray()) or reduce k.")
        return _nl.linalg.eigh(A, b=M.toarray() if isinstance(M, sparray) else M, eigvals_only=not return_eigenvectors)
    tol = float(tol)
    apply, weigh, back = _operators(A, M, sigma, mode, Minv, OPinv, dtype, tol)
    if which not in _WHICH:
        raise ValueError(f"which must be one of {' '.join(_WHICH)}")
    maxiter = 10 * n if maxiter is None else maxiter
    if maxiter <= 0:
        raise ValueError(f"maxiter must be positive, maxiter={maxiter}")
    ncv = min(_kept(k, which) if ncv is None else _operator.index(ncv), n)
    if ncv <= k:
        raise ValueError(f"ncv must be k<ncv<=n, ncv={ncv}")
    movable = sigma is not None and mode == "normal" and OPinv is None and which == "LM"
    asked, shift = k, sigma
    for attempt in range(8):
        fresh = _Start(rng, n, dtype)
        first, apply, scale = _scaled(apply, _first(v0, n, dtype, fresh), sigma is not None, fresh)
        process = _Lanczos(apply, weigh, dtype, asked, min(max(ncv, 2 * asked + 1), n) if asked > k else ncv, which, tol, scale, sigma is not None)
        process.start(first)
        restarts = _iterated(process, fresh, n, asked, maxiter, which)
        beside = _beside_shift(process, asked, sigma) if movable and attempt < 4 else None
        if beside is None:
            if shift == sigma or not _tied(process, scale, back, k, sigma, shift) or asked >= min(k + 16, n - 1):
                break
            asked = min(2 * asked + 1, k + 16, n - 1)  # one nearer to `sigma` may stand past the farthest found from the moved shift
            continue
        try:
            apply, weigh, back = _operators(A, M, beside, mode, Minv, OPinv, dtype, tol)
        except (RuntimeError, _nl.LinAlgError):  # singular there too: what was found stands
            break
        shift, asked = beside, min(k + 1, n - 1)
    values = {p: back(process.values[p] / scale) for p in process.found}
    places = sorted(values, key=values.__getitem__)
    real = "float32" if dtype in ("float32", "complex64") else "float64"
    values = [values[p] for p in places]
    vectors = None
    if return_eigenvectors or len(places) < k or sigma is not None:
        vectors = process.eigenvectors(places) if places else _nl.zeros((n, 0), dtype=dtype)
        if sigma is not None and places:
            before = values
            values, vectors, places = _polished(vectors, values, _products(A, dtype), apply, weigh if mode != "buckling" else _products(M, dtype) if M is not None else None)
            if asked > k:  # the nearest to `sigma`; one that is no answer, but nearer than some, leaves its place empty
                refused = [abs(before[p] - sigma) for p in range(len(before)) if p not in places]
                nearest = sorted(range(len(values)), key=lambda j: abs(values[j] - sigma))[:k]
                nearest = sorted(j for at, j in enumerate(nearest) if at + sum(d < abs(values[j] - sigma) for d in refused) < k)
                values, places = [values[j] for j in nearest], [places[j] for j in nearest]
                vectors = vectors[:, _nl.asarray(nearest, dtype="int64")]
    values = _nl.asarray(values, dtype=real) if values else _nl.zeros(0, dtype=real)
    if len(places) < k:
        raise ArpackNoConvergence(f"No convergence ({restarts} iterations, {len(places)}/{k} eigenvectors converged)", values, vectors)
    return (values, vectors) if return_eigenvectors else values


def _beside_shift(process, k, sigma):
    """A shift to find the eigenvalues again from, or None: `sigma` is so near one of them that its transformed value, 1e11 times the
    others, leaves theirs in its rounding. Beside it by far less than the farthest found lies, the same are the nearest."""
    sizes = [abs(process.values[p]) for p in process.found]
    near = _nl.finfo(process.dtype).eps ** 0.4
    if len(sizes) < k or not min(sizes) or max(sizes) * near <= min(sizes):
        return None
    shift = sigma + 2 * near * process.scale / min(sizes)
    return shift if shift != sigma and _math.isfinite(shift) else None


def _tied(process, scale, back, k, sigma, shift):
    """Whether an eigenvalue not found may be nearer to `sigma` than the `k`-th nearest found: all those nearer to `shift` than the farthest
    found are, and the two shifts lie apart."""
    values = [back(process.values[p] / scale) for p in process.found]
    if len(values) < k:
        return False
    return sorted(abs(v - sigma) for v in values)[k - 1] > max(abs(v - shift) for v in values) - abs(shift - sigma)


def _polished(vectors, values, times, apply, weigh):
    """The eigenvalues and eigenvectors of an inverse, those whose residual in the matrix itself (`times`) is more than a rounding made
    better where they can be: the eigenvalue by its vector's Rayleigh quotient, and the vector taken by the inverse once more (Ericsson and
    Ruhe), as it may hold of eigenvectors the inverse takes to nearly nothing, which no estimate sees. In increasing order, with the places
    of those that are eigenvalues indeed."""
    columns, eps = [vectors[:, j] for j in range(vectors.shape[1])], _nl.finfo(vectors.dtype).eps
    duals = [x if weigh is None else weigh(x) for x in columns]

    def quotient(x, dual, value=None):
        """The eigenvalue for `x`, `value` where it is given, the length of its residual, and of the image of `x`."""
        image = times(x)
        if value is None:
            value = (_nl.vdot(x, image).item() / _nl.vdot(x, dual).item()).real
        return value, _nl.linalg.norm(image - value * dual).item(), _nl.linalg.norm(image).item()

    drawn = _Start(None, vectors.shape[0], vectors.dtype)()
    size = _nl.linalg.norm(times(1.0 / _nl.linalg.norm(drawn).item() * drawn)).item()
    values = list(values)
    for j, value in enumerate(values):
        _, left, own = quotient(columns[j], duals[j], value)
        for _ in range(3):
            if left <= 100 * eps * max(size, own):
                break
            better, less, _ = quotient(columns[j], duals[j])
            if less < left:
                values[j], left = better, less
            image = apply(columns[j])
            length = _nl.max(_nl.abs(image)).item()
            if not 0 < length < _math.inf:
                break
            x, whole = 1.0 / length * image, 1.0
            for _ in range(2):
                for i, y in enumerate(columns):
                    x = x if i == j else x - _nl.vdot(duals[i], x).item() * y
                dual = x if weigh is None else weigh(x)
                whole = _nl.vdot(x, dual).item().real
                if whole <= 0:
                    break
                x, dual = (_of_dtype(1.0 / _math.sqrt(whole) * v, vectors.dtype) for v in (x, dual))
            if whole <= 0:
                break
            better, less, _ = quotient(x, dual)
            if less >= left:
                break
            values[j], left, columns[j], duals[j] = better, less, x, dual
    # One left far from an eigenvector is not an answer: a mixture of some, which the eigenvalue at the shift hid. Within the rounding's
    # square root of one, the eigenvalue is right to the rounding: its error is the residual's square. A vector is of unit length by the
    # mass matrix, of any by itself, and its residual grows with that; the rounding of `w M v` passes the matrix's own where `w` is great.
    heavy = 0.0 if weigh is None else _nl.linalg.norm(weigh(1.0 / _nl.linalg.norm(drawn).item() * drawn)).item()
    held = [_math.sqrt(eps) * (size + abs(w) * heavy) * _nl.linalg.norm(x).item() for x, w in zip(columns, values)]
    order = sorted((j for j in range(len(values)) if quotient(columns[j], duals[j], values[j])[1] <= held[j]), key=values.__getitem__)
    if not order:
        return [], vectors[:, :0], order
    return [values[j] for j in order], _nl.stack([columns[j] for j in order], axis=1), order


_WHICH_OF_ANY = ("LM", "SM", "LR", "SR", "LI", "SI")


def _wants(which, real):
    """The function from an eigenvalue to how much `which` wants it, two numbers to compare in turn, a conjugate pair's of a `real`
    matrix the same."""
    sign = 1.0 if which[0] == "L" else -1.0
    if which[1] == "M":
        return lambda v: (sign * abs(v), sign * v.real)
    if which[1] == "R":
        return lambda v: (sign * v.real, sign * abs(v))
    return lambda v: (sign * (abs(v.imag) if real else v.imag), sign * abs(v))


class _Arnoldi(_Lanczos):
    """The eigenvalues of `apply` asked by `which`, Arnoldi's process restarted from the leading part of a Schur form."""

    def __init__(self, apply, dtype, k, ncv, which, tol, scale=1.0):
        super().__init__(apply, None, dtype, k, ncv, which, tol, scale)
        self.real = not _is_complex(dtype)
        self._wanted = _wants(which, self.real)
        self._columns = []  # of the matrix in the basis, the rows after those held zero

    def extend(self, fresh, n):
        """Bring the basis to `ncv` vectors, and one more; the last one's coupling to it, 0 where the basis is invariant."""
        coupling = 0.0
        for step in range(len(self._columns), self._ncv):
            x, _, components, whole, size = self._cleared(self._apply(self._last))
            self._products += 1
            coupling = size if size > self._eps * whole * 10 else 0.0
            self._columns.append([*components, coupling])
            if self._count == n:
                return 0.0
            if coupling == 0.0:
                x, _, size = self._another(fresh)
            self._add(x, x, size)
        return coupling

    def solve(self, coupling):
        """The eigenvalues in the basis, and how many of those asked have converged."""
        size = len(self._columns)
        rows = [[c[i] if i < len(c) else 0.0 for c in self._columns] for i in range(size)]
        self._small = _nl.asarray(rows, dtype="complex128" if _is_complex(self._dtype) else "float64")
        values, self._coordinates = _nl.eig(self._small)
        self.values = values.tolist()
        self._ranked = sorted(range(size), key=lambda p: (*self._wanted(self.values[p]), self.values[p].imag), reverse=True)
        last = [abs(coupling * c) for c in self._coordinates[-1].tolist()]
        self._rounding = self._eps * max(map(abs, self.values))
        rounding = 10 * self._rounding
        asked = self._ranked[:self._k]
        ready = [p for p in self._ranked if last[p] <= self._tol * max(self._floor, abs(self.values[p]))]
        # In the place of those wanted as much as the last asked, any others of them will do: of the real eigenvalues, every one has the
        # least imaginary part.
        least = self._wanted(self.values[asked[-1]])[0]
        above = [p for p in asked if self._wanted(self.values[p])[0] > least]
        level = [p for p in ready if self._wanted(self.values[p])[0] == least]
        self.found = [p for p in above if p in ready] + level[:self._k - len(above)]
        self._near = self._near + 1 if all(last[p] <= rounding for p in asked) else 0
        if self._near > 5:  # they fall no further
            self.found = asked
        self.converged = len(self.found)
        return self.converged

    def measure(self, value):
        return self._wanted(value)[0]

    def _cut(self):
        """How much an eigenvalue must be wanted for the restart to keep it: those asked and half as many of the others as there is
        room for, or the nearest number that parts no conjugate pair; None where all are wanted as much."""
        size = len(self._ranked)
        wants = [self._wanted(self.values[p]) for p in self._ranked]
        kept = min(self._k + max((size - self._k) // 2, 1), size - 1)
        for count in (*range(kept, self._k - 1, -1), *range(kept + 1, size), *range(self._k - 1, 0, -1)):
            (a, b), (c, d) = wants[count - 1], wants[count]
            if a != c:
                return (a + c) / 2, -_math.inf
            if b != d:
                return a, (b + d) / 2
        return None

    def restart(self, coupling):
        """Keep the invariant subspace of the wanted eigenvalues, and some more as they converge, with the last vector after it."""
        size, cut, kept = len(self._columns), self._cut(), 0
        if cut is not None:
            form = "complex" if _is_complex(self._dtype) else "real"
            schur, turn, kept = _nl.schur(self._small, output=form, sort=lambda *v: self._wanted(complex(*v)) > cut)
        if not 0 < kept < size:  # nothing parts them: begin again from what the wanted ones add up to
            mixed = _nl.sum(self._coordinates[:, _nl.asarray(self._ranked[:self._k])], axis=1)
            mixed = mixed if _is_complex(self._dtype) else _nl.real(mixed) + _nl.imag(mixed)
            self._columns = []
            self.start(self._combined(mixed[None])[0])
            return
        self._turned(_nl.transpose(turn[:, :kept]))
        tail = turn[-1].tolist()
        self._columns = [[*column[:kept], coupling * tail[j]] for j, column in enumerate(_nl.transpose(schur[:, :kept]).tolist())]

    def eigenvectors(self, places):
        """The eigenvectors at `places`, a column for each, complex."""
        factors = self._factors(places)
        if _is_complex(self._dtype):
            return super().eigenvectors(places)
        found = self._combined(_nl.real(factors)) + 1j * self._combined(_nl.imag(factors))
        return _nl.transpose(_of_dtype(found, "complex64" if self._dtype == "float32" else "complex128"))


def eigs(A, k=6, M=None, sigma=None, which='LM', v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True, Minv=None,
         OPinv=None, OPpart=None, rng=None):
    """`k` eigenvalues and eigenvectors of any square matrix, as ``scipy.sparse.linalg.eigs``: ``A x = w x``, or ``A x = w M x``.

    Arnoldi's process, restarted from the leading part of a Schur form (Stewart). :func:`eigsh` is quicker for a symmetric or
    Hermitian matrix.

    Args:
        A: The matrix: a sparse array, scipy.sparse's too, a dense one, or a :class:`LinearOperator`.
        k: The number of eigenvalues, less than the order minus one.
        M: The matrix of a generalised problem, symmetric positive definite.
        sigma: A number near which the eigenvalues are sought, by the systems ``(A - sigma M) x = b``: `which` then speaks of
            ``v = 1 / (w - sigma)``, ``'LM'`` asking those nearest to `sigma`. For a real `A` and a complex `sigma`, of `OPpart` of it.
        which: ``'LM'`` the greatest magnitudes, ``'SM'`` the least, ``'LR'`` the greatest real parts, ``'SR'`` the least, ``'LI'`` the greatest
            imaginary parts, ``'SI'`` the least, in magnitude for a real matrix. ``'SM'`` and ``'SI'`` without `sigma` seek inside the spectrum,
            where the process may end without an answer, or on eigenvalues that are not the least: ``sigma=0`` finds the least surely.
        v0: The first vector; by default the same drawn one at each call.
        ncv: The vectors kept, more than ``k + 1``; ``max(2 k + 1, 20)`` by default, ``max(4 k + 2, 50)`` for ``'SM'`` and ``'SI'``.
        maxiter: The most restarts, each of ``ncv - k`` products as SciPy's, ten times the order by default.
        tol: The relative accuracy, 0 for the machine's.
        return_eigenvectors: Whether to give the eigenvectors too.
        Minv: The operator ``M⁻¹``, in place of a factorisation of `M`, without `sigma`.
        OPinv: The operator ``(A - sigma M)⁻¹``, in place of a factorisation, with `sigma`.
        OPpart: For a real `A` and a complex `sigma`, ``'r'`` (the default) or ``'i'``: `which` speaks of ``(v + v') / 2`` or of
            ``(v - v') / 2i``, ``v' = 1 / (w - conj(sigma))``. The eigenvalues nearest to `sigma` are those of `A` made complex.
        rng: The seed, or the generator with a method `uniform`, of the vectors drawn.

    Returns:
        The eigenvalues, complex, the most wanted first, and a matrix of an eigenvector a column, of norm one (``xᴴ M x = 1`` with `M`);
        or the eigenvalues alone. Of a conjugate pair the last place parts, the one above the real axis.

    Raises:
        ArpackNoConvergence: where `maxiter` restarts do not find them all; it holds those found.
        ValueError: for shapes or arguments that do not fit.

    Examples:
        >>> from numerical.sparse import diags_array
        >>> from numerical.sparse.linalg import eigs
        >>> a = diags_array([[2.0], [-1.0], [-0.9]], offsets=[0, 1, -1], shape=(30, 30))
        >>> [round(w.real, 6) for w in eigs(a, 2, which="LR", return_eigenvectors=False).tolist()]
        [3.887632, 3.858527]
        >>> [round(w.real, 6) for w in eigs(a, 2, sigma=0.0, return_eigenvectors=False).tolist()]
        [0.112368, 0.141473]
    """
    A = _matrix(A)
    if len(A.shape) != 2:
        raise ValueError(f"{len(A.shape)}-dimensional `A` is unsupported, expected 2-D.")
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square matrix (shape={A.shape})")
    dtype = A.dtype if A.dtype in ("float32", "float64", "complex64", "complex128") else "float64"
    if M is not None:
        M = _matrix(M)
        if M.shape != A.shape:
            raise ValueError(f"wrong M dimensions {M.shape}, should be {A.shape}")
        if M.dtype != A.dtype:
            _warnings.warn("M does not have the same type precision as A. This may adversely affect ARPACK convergence", stacklevel=2)
            dtype = _nl.result_type(dtype, M.dtype)
    n, k = A.shape[0], _operator.index(k)
    if k <= 0:
        raise ValueError(f"k={k} must be greater than 0.")
    if k >= n - 1:
        _warnings.warn("k >= N - 1 for N * N square matrix. Attempting to use scipy.linalg.eig instead.", RuntimeWarning, stacklevel=2)
        if isinstance(A, sparray):
            raise TypeError("Cannot use scipy.linalg.eig for sparse A with k >= N - 1. Use scipy.linalg.eig(A.toarray()) or reduce k.")
        for name, matrix in (("A", A), ("M", M)):
            if isinstance(matrix, LinearOperator):
                raise TypeError(f"Cannot use scipy.linalg.eig for LinearOperator {name} with k >= N - 1.")
        return _nl.eig(A, b=M.toarray() if isinstance(M, sparray) else M, right=return_eigenvectors)
    tol, complex_a = float(tol), _is_complex(dtype)
    if OPpart is not None:
        if sigma is None or complex_a:
            raise ValueError("OPpart should not be specified with sigma = None or complex A")
        OPpart = str(OPpart).lower()
        if OPpart not in ("r", "i"):
            raise ValueError("OPpart must be one of ('r','i')")
        if OPpart == "i" and complex(sigma).imag == 0:
            raise ValueError("OPpart cannot be 'i' if sigma is real")
    aside = sigma is not None and not complex_a and complex(sigma).imag != 0  # a real operator from a complex shift
    if aside:
        wide = "complex64" if dtype == "float32" else "complex128"
        solve, weigh, _ = _operators(A, M, sigma, "normal", Minv, OPinv, wide, tol)
        part = _nl.imag if OPpart == "i" else _nl.real

        def apply(x):
            return part(solve(_of_dtype(x, wide)))
    else:
        if sigma is not None and not complex_a:
            sigma = complex(sigma).real
        apply, weigh, back = _operators(A, M, sigma, "normal", Minv, OPinv, dtype, tol)
    if which not in _WHICH_OF_ANY:
        raise ValueError(f"Parameter which must be one of {' '.join(_WHICH_OF_ANY)}")
    maxiter = 10 * n if maxiter is None else maxiter
    if maxiter <= 0:
        raise ValueError(f"maxiter must be positive, maxiter={maxiter}")
    ncv = min(_kept(k, which) if ncv is None else _operator.index(ncv), n)
    if ncv <= k + 1:
        raise ValueError(f"ncv must be k+1<ncv<=n, ncv={ncv}")
    fresh = _Start(rng, n, dtype)
    first, apply, scale = _scaled(apply, _first(v0, n, dtype, fresh), sigma is not None, fresh)
    process = _Arnoldi(apply, dtype, k, ncv, which, tol, scale)
    process.start(first)
    restarts = _iterated(process, fresh, n, k, maxiter, which)
    places = process.found
    vectors = process.eigenvectors(places) if places else _nl.zeros((n, 0), dtype=_nl.result_type(dtype, "complex64"))
    if aside and places:
        values, vectors = _of_span(A, M, vectors)
        near, far = (lambda w: 1 / (w - sigma)), (lambda w: 1 / (w - complex(sigma).conjugate()))
        seen = (lambda w: (near(w) - far(w)) / 2j) if OPpart == "i" else (lambda w: (near(w) + far(w)) / 2)
        wanted = _wants(which, True)
        order = sorted(range(len(values)), key=lambda p: (*wanted(seen(values[p])), values[p].imag), reverse=True)
        values, vectors = [values[p] for p in order], vectors[:, _nl.asarray(order)]
    else:
        values = [back(process.values[p] / scale) for p in places]
        if weigh is not None and places:
            sizes = _nl.sum(_nl.real(_nl.conj(vectors) * aslinearoperator(M).matmat(vectors)), axis=0)
            vectors = _of_dtype(vectors / _nl.sqrt(sizes), vectors.dtype)
    values = _nl.asarray(values, dtype=vectors.dtype) if places else _nl.zeros(0, dtype=vectors.dtype)
    if len(places) < k:
        raise ArpackNoConvergence(f"No convergence ({restarts} iterations, {len(places)}/{k} eigenvectors converged)", values, vectors)
    return (values, vectors) if return_eigenvectors else values


def _of_span(A, M, vectors):
    """The eigenvalues of `A` and `M` in the span of `vectors`, invariant, and their eigenvectors, of norm one for `M`: those of a
    transformation may each mix two of `A`'s it takes to one number."""
    images = aslinearoperator(A).matmat(vectors)
    beside = vectors if M is None else aslinearoperator(M).matmat(vectors)
    turned = vectors.conj().T
    gram = turned @ beside
    lengths = _nl.sqrt(_nl.real(_nl.diagonal(gram)))
    least = _nl.linalg.eigvalsh(gram / lengths[:, None] / lengths)[0].item()
    if least <= _math.sqrt(_nl.finfo(vectors.dtype).eps):  # copies of a repeated eigenvalue, near one another: their span is less than k
        values = _nl.sum(_nl.conj(vectors) * images, axis=0) / lengths**2
        return values.tolist(), _of_dtype(vectors / lengths, vectors.dtype)
    values, mixes = _nl.eig(turned @ images, b=gram)
    found, beside = vectors @ _of_dtype(mixes, vectors.dtype), beside @ _of_dtype(mixes, vectors.dtype)
    sizes = _nl.sqrt(_nl.sum(_nl.real(_nl.conj(found) * beside), axis=0))
    return values.tolist(), _of_dtype(found / sizes, vectors.dtype)


def _kept(k, which):
    """The vectors kept by default: more inside the spectrum, where few part the eigenvalues ill."""
    return max(4 * k + 2, 50) if which in ("SM", "SI") else max(2 * k + 1, 20)


def _first(v0, n, dtype, fresh):
    """The first vector: `v0`, or a drawn one."""
    if v0 is None:
        return fresh()
    first = _nl.asarray(v0)
    if first.shape != (n,):
        raise ValueError(f"v0 must be a vector of {n} elements, not of shape {first.shape}")
    return _of_dtype(first, dtype)


def _scale(length, dtype):
    """The power of two that brings `length`, of a product by a unit vector, to about 1: 1 for one whose square, and a tolerance of
    it, the dtype holds with room to spare."""
    single = dtype in ("float32", "complex64")
    if not 0 < length < _math.inf or (2.0**-14 if single else 2.0**-30) <= length <= (2.0**24 if single else 2.0**200):
        return 1.0
    limit = 120 if single else 1000
    return 2.0 ** min(max(-_math.frexp(length)[1], -limit), limit)


def _length_of(apply, x, fresh):
    """`apply` of `x` made a unit vector, and the greatest magnitude in it; of a drawn one where that is zero."""
    image = apply(1.0 / _nl.linalg.norm(x).item() * x)
    length = _nl.max(_nl.abs(image)).item()
    if length == 0:
        x = fresh()
        length = _nl.max(_nl.abs(apply(1.0 / _nl.linalg.norm(x).item() * x))).item()
    return image, length


def _scaled(apply, first, inverse, fresh):
    """The vector to begin with, `apply` times a power of two that keeps the squares of its products' lengths in range, and that power.
    An `inverse` may be of a norm far over its eigenvalues: a vector already in its range does not meet it, nor leaves its rounding."""
    if not _nl.any(first != 0):
        return first, apply, 1.0
    image, length = _length_of(apply, first, fresh)
    scale = _scale(length, first.dtype)
    begin = image if inverse else first
    return (begin, apply, 1.0) if scale == 1 else (scale * begin if inverse else begin, lambda x: scale * apply(x), scale)


def _iterated(process, fresh, n, k, maxiter, which):
    """Restart `process` until it has found the `k` eigenvalues asked, `maxiter` times at most; how many times. They are taken once found
    again: by Lanczos's process from a vector drawn anew, which has a part along the copies of a repeated eigenvalue the first had not,
    once the next eigenvalue is told apart; by Arnoldi's, inside the spectrum alone, where estimates come and go, by a few restarts in a
    row."""
    lanczos = type(process) is _Lanczos
    again = 4 if not lanczos and which in ("SM", "SI") else 0
    seen, same, waited = None, 0, 0
    while True:
        coupling = process.extend(fresh, n)
        done = process.solve(coupling) == k
        if done:
            values = sorted(process.measure(process.values[p]) for p in process.found)
            alike = seen is not None and all(map(process.alike, values, seen))
            least = which == "SI" and not lanczos and process.real and not any(values)  # no imaginary part is less than none
            same = same + 1 if alike else 0
            renewed = lanczos and not alike
            if len(process.values) == n or least or (alike and (process.surveyed or waited > 20) if lanczos else same >= again):
                return process.rounds()
            seen, waited = values, waited + 1 if alike else 0
        elif not lanczos:
            seen, same = None, 0
        if process.rounds() >= maxiter:
            return process.rounds()
        if done and renewed:
            process.renew(fresh)
        else:
            process.restart(coupling)


def _of_null_space(tall, u, s, vh, fresh):
    """The left vectors `u` of `tall`, those of a singular value of zero, to rounding, made anew where they came out as the rounding of a
    zero product. Each is what a drawn vector has outside the range of `tall`, orthogonal to the others."""
    back = tall.rmatmat(u)
    apart = _nl.linalg.norm(back - vh.conj().T * s, axis=0).tolist()
    first = fresh()
    size = _nl.linalg.norm(tall.rmatvec(first)).item() / _nl.linalg.norm(first).item()
    eps, size = _nl.finfo(u.dtype).eps, max(size, *s.tolist())
    zero = 10 * max(tall.shape) * eps * size
    wrong = [j for j, r in enumerate(apart) if r > _math.sqrt(eps) * size and s[j].item() <= zero]
    if not wrong:
        return u
    columns = [u[:, j] for j in range(u.shape[1]) if j not in wrong]
    made = {}

    def cleared(x):
        for y in columns:
            x = x - _nl.vdot(y, x).item() * y
        return x
    for j in wrong:
        x = fresh()
        for _ in range(2):
            x = cleared(x)
            x = x - tall.matvec(lsmr(tall, x, atol=eps, btol=eps, conlim=1 / eps, maxiter=10 * min(tall.shape))[0])
            x = _of_dtype(x / _nl.linalg.norm(x).item(), u.dtype)
        x = cleared(cleared(x))  # last: what the least-squares solution leaves is not orthogonal to them
        x = _of_dtype(x / _nl.linalg.norm(x).item(), u.dtype)
        columns.append(x)
        made[j] = x
    return _nl.stack([made.get(j, u[:, j]) for j in range(u.shape[1])], axis=1)


def _whole_number(x):
    try:
        return int(x) == x
    except (TypeError, ValueError):
        return False


def svds(A, k=6, ncv=None, tol=0, which='LM', v0=None, maxiter=None, return_singular_vectors=True, solver='arpack', rng=None,
         options=None):
    """`k` singular values and vectors of a matrix, as ``scipy.sparse.linalg.svds``.

    They are those of the eigenvectors :func:`eigsh` finds of ``Aᴴ A`` (or ``A Aᴴ``, the smaller of the two), so that a singular value
    under a few times the square root of the precision times the greatest (1.5e-8 of it in double precision, 3.5e-4 in single) is not told
    from zero, nor from another such: ``which='SM'`` of a matrix that has some is right to that much. :func:`numerical.svd` tells them apart.

    Args:
        A: The matrix: a sparse array, scipy.sparse's too, a dense one, or a :class:`LinearOperator` with `rmatvec`.
        k: The number of singular values, less than both extents (or equal to the lesser with ``solver='propack'``).
        ncv: The vectors kept, more than `k`, less than both extents.
        tol: The relative accuracy, 0 for the machine's.
        which: ``'LM'`` the greatest, ``'SM'`` the least.
        v0: The first vector, of as many elements as the lesser extent (the rows' with ``solver='propack'``).
        maxiter: The most restarts.
        return_singular_vectors: True for both, ``'u'`` or ``'vh'`` for one (the other None), False for the values alone.
        solver: ``'arpack'``, ``'propack'`` or ``'lobpcg'``: the same method here, by the conditions each has in SciPy.
        rng: As :func:`eigsh`'s.
        options: Accepted for SciPy's signature; ignored.

    Returns:
        ``(u, s, vh)``, the singular values `s` in increasing order; or `s` alone.

    Raises:
        ArpackNoConvergence: where `maxiter` restarts do not find them all.
        ValueError: for arguments that do not fit.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import svds
        >>> u, s, vh = svds(csr_array([[3.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 1.0, 0.0]]), k=2)
        >>> [round(v, 6) for v in s.tolist()]
        [2.0, 3.0]
    """
    del options
    solver = str(solver).lower()
    if solver not in ("arpack", "lobpcg", "propack"):
        raise ValueError("solver must be one of {'arpack', 'lobpcg', 'propack'}.")
    operator = aslinearoperator(_matrix(A))
    if 0 in operator.shape:
        raise ValueError("`A` must not be empty.")
    if operator.ndim != 2:
        raise ValueError("Only 2-D input is supported for `A` (a single matrix)")
    least = min(operator.shape)
    if not _whole_number(k) or not 0 < k <= least - (solver != "propack"):
        raise ValueError("`k` must be an integer satisfying `0 < k < min(A.shape)`.")
    if ncv is not None and solver == "arpack" and (not _whole_number(ncv) or not k < ncv < least):
        raise ValueError("`ncv` must be an integer satisfying `k < ncv < min(A.shape)`.")
    if not 0 <= tol < _math.inf:
        raise ValueError("`tol` must be a non-negative floating point value.")
    which = str(which).upper()
    if which not in ("LM", "SM"):
        raise ValueError("`which` must be in {'LM', 'SM'}.")
    if v0 is not None:
        v0 = _nl.atleast_1d(_nl.asarray(v0))
        if v0.dtype in ("bool", "int64"):
            raise ValueError("`v0` must be of floating or complex floating data type.")
        shape = (operator.shape[0] if solver == "propack" else least,)
        if v0.shape != shape:
            raise ValueError(f"`v0` must have shape {shape}.")
    if maxiter is not None and (not _whole_number(maxiter) or maxiter <= 0):
        raise ValueError("`maxiter` must be a positive integer.")
    if return_singular_vectors not in (True, False, "vh", "u"):
        raise ValueError("`return_singular_vectors` must be in {False, True, 'u', 'vh'}.")
    k = int(k)
    tall = operator if operator.shape[0] >= operator.shape[1] else operator.H
    dtype = operator.dtype if operator.dtype not in ("bool", "int64", None) else "float64"
    fresh = _Start(rng, least, dtype)
    scale = _scale(_length_of(lambda x: _of_dtype(tall.matvec(x), dtype), _Start(0, least, dtype)(), fresh)[1], dtype)
    if scale != 1:  # the products of the products are squares of it
        tall = scale * tall
    if k == least:
        found = _nl.eye(least, dtype=dtype)
    else:
        if v0 is not None and v0.shape != (least,):
            v0 = tall.rmatvec(v0)  # propack's, of the rows' space
        squares = LinearOperator((least, least), matvec=lambda x: tall.rmatvec(tall.matvec(x)), dtype=dtype)
        _, found = eigsh(squares, k, tol=float(tol) ** 2, maxiter=None if maxiter is None else int(maxiter), ncv=None if ncv is None else int(ncv),
                         which="SA" if which == "SM" else which, v0=v0, rng=rng)  # of no negative eigenvalue: the least lie at an end
        found = _nl.linalg.qr(found)[0]
    u, s, vh = _nl.linalg.svd(_of_dtype(tall.matmat(found), dtype), full_matrices=False)
    if return_singular_vectors is False:
        return _of_dtype(s[::-1] / scale, s.dtype)
    u = _of_null_space(tall, u, s, vh @ found.conj().T, _Start(rng, tall.shape[0], dtype))
    u, s, vh = u[:, ::-1], _of_dtype(s[::-1] / scale, s.dtype), vh[::-1] @ found.conj().T
    if operator.shape[0] < operator.shape[1]:
        u, vh = vh.conj().T, u.conj().T
    return (None if return_singular_vectors == "vh" else u), s, (None if return_singular_vectors == "u" else vh)
