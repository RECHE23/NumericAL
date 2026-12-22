"""Some eigenvalues and singular values of large matrices known by their products: numerical.sparse.linalg's eigsh, eigs and svds, with
scipy.sparse.linalg's names, arguments, answers and refusals, by the Lanczos process restarted thickly (Wu and Simon) and Arnoldi's by
Krylov and Schur's (Stewart), which draw the same subspaces as ARPACK's implicit restarts."""

import math as _math
import operator as _operator
import random as _random
import warnings as _warnings

import numerical as _nl
from numerical._krylov import gmres
from numerical._linear_operator import LinearOperator, _dtype_name, aslinearoperator
from numerical._sparse import _foreign, _is_complex, _of_dtype, csc_array, eye_array, sparray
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
        if isinstance(self._rng, _random.Random):
            values = [self._rng.uniform(-1.0, 1.0) for _ in range(self._n)]
        else:
            values = self._rng.uniform(low=-1.0, high=1.0, size=self._n)
        return _of_dtype(_nl.asarray(values), self._dtype)


class _Lanczos:
    """The eigenvalues of `apply`, self-adjoint for the inner product of `weigh` (None for the plain one), asked by `which`."""

    def __init__(self, apply, weigh, dtype, k, ncv, which, tol):
        self._apply, self._weigh, self._dtype = apply, weigh, dtype
        self._k, self._ncv, self._which = k, ncv, which
        self._eps = _nl.finfo(dtype).eps
        self._tol = tol if tol > 0 else self._eps
        self._basis, self._weighed = [], []  # the vectors, and the inner product's matrix times each
        self._projected = []  # the matrix in the basis, real and symmetric: the rows of its lower triangle
        self._couplings = []  # the next row's elements before the diagonal
        self.converged = 0
        self.values, self._coordinates = [], None

    def _inner(self, x, weighed):
        return _nl.vdot(x, weighed).item()

    def _pair(self, x):
        return x, x if self._weigh is None else self._weigh(x)

    def _cleared(self, x, weighed):
        """`x` less its components along the basis, taken twice, with their sum; and its norm. The weighed vector is made again
        after each pass: brought up to date with `x`, its rounding would grow from one step to the next."""
        found = [0.0] * len(self._basis)
        for _ in range(2):
            for place, (v, w) in enumerate(zip(self._basis, self._weighed)):
                c = self._inner(w, x)
                found[place] += c
                x = x - c * v
            x, weighed = self._pair(x)
        return x, weighed, found, _math.sqrt(max(self._inner(x, weighed).real, 0.0))

    def _add(self, x, weighed, size):
        self._basis.append(1.0 / size * x)
        self._weighed.append(self._basis[-1] if self._weigh is None else 1.0 / size * weighed)

    def start(self, x):
        """Begin with the vector `x`. ``ArpackError`` for zero."""
        x, weighed = self._pair(x)
        size = _math.sqrt(max(self._inner(x, weighed).real, 0.0))
        if size == 0:
            raise ArpackError(-9, {-9: "Starting vector is zero."})
        self._add(x, weighed, size)

    def _another(self, fresh):
        """A vector orthogonal to the basis, once it spans an invariant subspace."""
        for _ in range(5):
            x, weighed, _, size = self._cleared(*self._pair(fresh()))
            whole = _math.sqrt(x.shape[0])
            if size > 1e3 * self._eps * whole:
                x, weighed, _, size = self._cleared(1.0 / size * x, 1.0 / size * weighed)
                return x, weighed, size
        raise ArpackError(-9999, {-9999: "Could not build an Arnoldi factorization."})

    def extend(self, fresh, n):
        """Bring the basis to `ncv` vectors, and one more; the last one's coupling to it, 0 where the basis is invariant."""
        rows = self._projected
        coupling = 0.0
        for step in range(len(rows), self._ncv):
            x, weighed = self._pair(self._apply(self._basis[step]))
            whole = _math.sqrt(max(self._inner(x, weighed).real, 0.0))
            x, weighed, components, size = self._cleared(x, weighed)
            rows.append([*self._couplings, components[step].real])  # the couplings to the steps before, real as the diagonal is
            coupling = size if size > self._eps * whole * 10 else 0.0
            self._couplings = [0.0] * step + [coupling]
            if len(self._basis) == n:
                return 0.0
            if coupling == 0.0:
                x, weighed, size = self._another(fresh)
            self._add(x, weighed, size)
        return coupling

    def solve(self, coupling):
        """The eigenvalues in the basis, and how many of those asked have converged."""
        size = len(self._projected)
        whole = [row + [0.0] * (size - len(row)) for row in self._projected]
        values, vectors = _nl.linalg.eigh(_nl.asarray(whole))  # of the lower triangle
        self.values = values.tolist()
        self._coordinates = vectors
        last = [abs(coupling * c) for c in vectors[-1].tolist()]
        floor = self._eps ** (2 / 3)
        rounding = self._eps * max(map(abs, self.values))  # the residuals' own: no estimate falls surely below it
        wanted = _chosen(self.values, self._k, self._which)
        self.found = [p for p in wanted if last[p] <= max(rounding, self._tol * max(floor, abs(self.values[p])))]
        self.converged = len(self.found)
        return self.converged

    def _combined(self, places):
        """The combinations of the basis by the eigenvectors at `places`, a row for each, and the same of the weighed one."""
        turned = _of_dtype(_nl.transpose(self._coordinates[:, _nl.asarray(places)]), self._dtype)
        count = self._coordinates.shape[0]
        vectors = turned @ _nl.stack(self._basis[:count])
        return vectors, vectors if self._weigh is None else turned @ _nl.stack(self._weighed[:count])

    def restart(self, coupling):
        """Keep the wanted eigenvectors, and some more as they converge, with the last vector after them."""
        size = len(self._projected)
        kept = min(self._k + max(min(self.converged, (size - self._k) // 2), 1), size - 1)
        places = _chosen(self.values, kept, self._which)
        vectors, weighed = self._combined(places)
        tail = self._coordinates[-1].tolist()
        self._basis = [vectors[i] for i in range(kept)] + [self._basis[size]]
        self._weighed = [weighed[i] for i in range(kept)] + [self._weighed[size]]
        self._projected = [[0.0] * i + [self.values[p]] for i, p in enumerate(places)]
        self._couplings = [coupling * tail[p] for p in places]

    def eigenvectors(self, places):
        """The eigenvectors at `places`, a column for each."""
        return _nl.transpose(self._combined(places)[0])


def _matrix(A):
    """`A` as it is held: one of numerical.sparse's arrays, a LinearOperator, or a Tensor."""
    if isinstance(A, (sparray, LinearOperator)):
        return A
    if _foreign(A):
        return csc_array(A)
    return aslinearoperator(A) if hasattr(A, "matvec") else _nl.asarray(A)


def _products(A, dtype):
    """The function ``x -> A x`` in `dtype`."""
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
            ``1 / (w - sigma)``, ``'LM'`` asking those nearest to `sigma`.
        which: ``'LM'`` the greatest magnitudes, ``'SM'`` the least, ``'LA'`` the greatest values, ``'SA'`` the least, ``'BE'`` from both
            ends (real matrices).
        v0: The first vector; by default the same drawn one at each call.
        ncv: The vectors kept, more than `k`; ``max(2 k + 1, 20)`` by default.
        maxiter: The most restarts, ten times the order by default.
        tol: The relative accuracy, 0 for the machine's.
        return_eigenvectors: Whether to give the eigenvectors too.
        Minv: The operator ``M⁻¹``, in place of a factorisation of `M`, without `sigma`.
        OPinv: The operator ``(A - sigma M)⁻¹``, in place of a factorisation, with `sigma`.
        mode: With `sigma`, the transformation: ``'normal'``, ``'buckling'`` (``A`` positive definite, `M` indefinite) or
            ``'cayley'``.
        rng: The seed, or the generator with a method `uniform`, of the vectors drawn.

    Returns:
        The eigenvalues, in increasing order, and a matrix of a unit eigenvector a column; or the eigenvalues alone.

    Raises:
        ArpackNoConvergence: where `maxiter` restarts do not find them all; it holds those found.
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
    ncv = min(max(2 * k + 1, 20) if ncv is None else _operator.index(ncv), n)
    if ncv <= k:
        raise ValueError(f"ncv must be k<ncv<=n, ncv={ncv}")
    fresh = _Start(rng, n, dtype)
    process = _Lanczos(apply, weigh, dtype, k, ncv, which, tol)
    process.start(_first(v0, n, dtype, fresh))
    restarts = _iterated(process, fresh, n, k, maxiter)
    values = [back(process.values[p]) for p in process.found]
    order = sorted(range(len(values)), key=values.__getitem__)
    places = [process.found[p] for p in order]
    real = "float32" if dtype in ("float32", "complex64") else "float64"
    values = _nl.asarray([values[p] for p in order], dtype=real) if order else _nl.zeros(0, dtype=real)
    vectors = None
    if return_eigenvectors or len(places) < k:
        vectors = process.eigenvectors(places) if places else _nl.zeros((n, 0), dtype=dtype)
    if len(places) < k:
        raise ArpackNoConvergence(f"No convergence ({restarts} iterations, {len(places)}/{k} eigenvectors converged)", values, vectors)
    return (values, vectors) if return_eigenvectors else values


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

    def __init__(self, apply, dtype, k, ncv, which, tol):
        super().__init__(apply, None, dtype, k, ncv, which, tol)
        self._wanted = _wants(which, not _is_complex(dtype))
        self._columns = []  # of the matrix in the basis, the rows after those held zero
        self._near = 0  # the solutions in a row whose estimates were all within the eigenvalues' rounding

    def extend(self, fresh, n):
        """Bring the basis to `ncv` vectors, and one more; the last one's coupling to it, 0 where the basis is invariant."""
        coupling = 0.0
        for step in range(len(self._columns), self._ncv):
            x = self._apply(self._basis[step])
            whole = _math.sqrt(self._inner(x, x).real)
            x, _, components, size = self._cleared(x, x)
            coupling = size if size > self._eps * whole * 10 else 0.0
            self._columns.append([*components, coupling])
            if len(self._basis) == n:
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
        floor = self._eps ** (2 / 3)
        rounding = 10 * self._eps * max(map(abs, self.values))
        asked = self._ranked[:self._k]
        ready = [p for p in self._ranked if last[p] <= self._tol * max(floor, abs(self.values[p]))]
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
        rows = _nl.stack(self._basis[:size])
        if cut is not None:
            form = "complex" if _is_complex(self._dtype) else "real"
            schur, turn, kept = _nl.schur(self._small, output=form, sort=lambda *v: self._wanted(complex(*v)) > cut)
        if not 0 < kept < size:  # nothing parts them: begin again from what the wanted ones add up to
            mixed = _nl.sum(self._coordinates[:, _nl.asarray(self._ranked[:self._k])], axis=1)
            mixed = mixed if _is_complex(self._dtype) else _nl.real(mixed) + _nl.imag(mixed)
            self._basis, self._weighed, self._columns = [], [], []
            self.start(_of_dtype(mixed, self._dtype) @ rows)
            return
        found = _of_dtype(_nl.transpose(turn[:, :kept]), self._dtype) @ rows
        self._basis = [found[i] for i in range(kept)] + [self._basis[size]]
        self._weighed = list(self._basis)
        tail = turn[-1].tolist()
        self._columns = [[*column[:kept], coupling * tail[j]] for j, column in enumerate(_nl.transpose(schur[:, :kept]).tolist())]

    def _combined(self, places):
        """The combinations of the basis by the eigenvectors at `places`, a row for each."""
        wide = "complex64" if self._dtype in ("float32", "complex64") else "complex128"
        turned = _of_dtype(_nl.transpose(self._coordinates[:, _nl.asarray(places)]), wide)
        found = turned @ _of_dtype(_nl.stack(self._basis[:len(self._columns)]), wide)
        return found, found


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
            imaginary parts, ``'SI'`` the least, in magnitude for a real matrix.
        v0: The first vector; by default the same drawn one at each call.
        ncv: The vectors kept, more than ``k + 1``; ``max(2 k + 1, 20)`` by default.
        maxiter: The most restarts, ten times the order by default.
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
    ncv = min(max(2 * k + 1, 20) if ncv is None else _operator.index(ncv), n)
    if ncv <= k + 1:
        raise ValueError(f"ncv must be k+1<ncv<=n, ncv={ncv}")
    fresh = _Start(rng, n, dtype)
    process = _Arnoldi(apply, dtype, k, ncv, which, tol)
    first = _first(v0, n, dtype, fresh)
    # An inverse may be of a norm far over its eigenvalues: a vector already in its range does not meet it, nor leaves its rounding.
    process.start(first if sigma is None or not _nl.any(first != 0) else apply(1.0 / _nl.linalg.norm(first).item() * first))
    restarts = _iterated(process, fresh, n, k, maxiter)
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
        values = [back(process.values[p]) for p in places]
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
    values, mixes = _nl.eig(turned @ images, b=turned @ beside)
    found, beside = vectors @ _of_dtype(mixes, vectors.dtype), beside @ _of_dtype(mixes, vectors.dtype)
    sizes = _nl.sqrt(_nl.sum(_nl.real(_nl.conj(found) * beside), axis=0))
    return values.tolist(), _of_dtype(found / sizes, vectors.dtype)


def _first(v0, n, dtype, fresh):
    """The first vector: `v0`, or a drawn one."""
    if v0 is None:
        return fresh()
    first = _nl.asarray(v0)
    if first.shape != (n,):
        raise ValueError(f"v0 must be a vector of {n} elements, not of shape {first.shape}")
    return _of_dtype(first, dtype)


def _iterated(process, fresh, n, k, maxiter):
    """Restart `process` until it has found the `k` eigenvalues asked, `maxiter` times at most; how many times."""
    restarts = 0
    while True:
        coupling = process.extend(fresh, n)
        if process.solve(coupling) == k:
            return restarts
        restarts += 1
        if restarts >= maxiter:
            return restarts
        process.restart(coupling)


def _whole_number(x):
    try:
        return int(x) == x
    except (TypeError, ValueError):
        return False


def svds(A, k=6, ncv=None, tol=0, which='LM', v0=None, maxiter=None, return_singular_vectors=True, solver='arpack', rng=None,
         options=None):
    """`k` singular values and vectors of a matrix, as ``scipy.sparse.linalg.svds``.

    They are those of the eigenvectors :func:`eigsh` finds of ``Aᴴ A`` (or ``A Aᴴ``, the smaller of the two).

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
    if k == least:
        found = _nl.eye(least, dtype=dtype)
    else:
        if v0 is not None and v0.shape != (least,):
            v0 = tall.rmatvec(v0)  # propack's, of the rows' space
        squares = LinearOperator((least, least), matvec=lambda x: tall.rmatvec(tall.matvec(x)), dtype=dtype)
        _, found = eigsh(squares, k, tol=float(tol) ** 2, maxiter=None if maxiter is None else int(maxiter), ncv=None if ncv is None else int(ncv),
                         which=which, v0=v0, rng=rng)
        found = _nl.linalg.qr(found)[0]
    u, s, vh = _nl.linalg.svd(_of_dtype(tall.matmat(found), dtype), full_matrices=False)
    if return_singular_vectors is False:
        return s[::-1]
    u, s, vh = u[:, ::-1], s[::-1], vh[::-1] @ found.conj().T
    if tall is not operator:
        u, vh = vh.conj().T, u.conj().T
    return (None if return_singular_vectors == "vh" else u), s, (None if return_singular_vectors == "u" else vh)
