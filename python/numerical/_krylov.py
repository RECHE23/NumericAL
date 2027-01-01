"""Iterative solvers of linear systems and least-squares problems: numerical.sparse.linalg's, in the steps of
scipy.sparse.linalg's, on Tensors (vectors) and Python numbers (their scalars, in double precision for a system in single
precision too)."""

import math as _math
import warnings as _warnings

import numerical as _nl
from numerical._linear_operator import IdentityOperator, LinearOperator, aslinearoperator


def _dot(x, y):
    """The inner product of `x`, conjugated, and `y`, a Python number."""
    return _nl.vdot(x, y).item()


def _norm(x):
    return float(_nl.linalg.norm(x))


def _largest(x):
    """The largest magnitude in `x`, its elements not squared."""
    return float(_nl.abs(x).max()) if x.size else 0.0


def _square(x):
    """`x` squared: an infinity past the largest number, where ``**`` raises."""
    return x * x


def _over(a, b):
    """``a / b`` of two Python numbers, infinite or NaN over zero as C's."""
    try:
        return a / b
    except ZeroDivisionError:
        if isinstance(a, complex) or isinstance(b, complex) or a == 0 or a != a:
            return _math.nan
        return _math.copysign(_math.inf, a) * _math.copysign(1.0, b)


def _combination(coefficients, vectors):
    """The sum of `vectors`, each times its coefficient, one after the other."""
    total = coefficients[0] * vectors[0]
    for c, v in zip(coefficients[1:], vectors[1:]):
        total = total + c * v
    return total


def _identity(x):
    return x


class _System:
    """``A x = b`` as the solvers take it: `A` and `M` (the preconditioner) operators, `b` and the first `x` vectors of one
    floating dtype, `matvec` and `psolve` their products in it."""

    def __init__(self, A, M, x0, b):
        given = A
        A = aslinearoperator(A)
        if A.ndim > 2:
            raise ValueError(f"{A.ndim}-dimensional `A` is unsupported, expected 2-D.")
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"expected square matrix, but got shape={(A.shape,)}")
        n = A.shape[0]
        b = _nl.asarray(b)
        if b.shape not in ((n, 1), (n,)):
            raise ValueError(f"shapes of A {A.shape} and b {b.shape} are incompatible")
        floating = [t if t in ("float32", "float64", "complex64", "complex128") else "float64" for t in (A.dtype, b.dtype)]
        self.dtype = _nl.result_type(*floating)
        self.n = n
        self.A = A
        self.b = self.vector(b)
        if M is not None:
            M = aslinearoperator(M)
            if A.shape != M.shape:
                raise ValueError("matrix and preconditioner have different shapes")
        elif hasattr(given, "psolve") or hasattr(given, "rpsolve"):
            M = LinearOperator(A.shape, matvec=getattr(given, "psolve", _identity), rmatvec=getattr(given, "rpsolve", _identity),
                               dtype=A.dtype)
        else:
            M = IdentityOperator(A.dtype, A.shape)
        self.M = M
        if x0 is None:
            self.x = _nl.zeros(n, dtype=self.dtype)
        elif isinstance(x0, str):
            if x0 != "Mb":
                raise ValueError(f"x0 must be a vector or 'Mb', not {x0!r}")
            self.x = self.psolve(self.b)
        else:
            x0 = _nl.asarray(x0)
            if x0.shape not in ((n, 1), (n,)):
                raise ValueError(f"shapes of A {A.shape} and x0 {x0.shape} are incompatible")
            self.x = self.vector(x0)
        self.eps = _nl.finfo(self.dtype).eps

    def vector(self, x):
        """`x` as a vector of the system's dtype."""
        return _nl.reshape(_nl.asarray(x, dtype=self.dtype), (-1,))

    def matvec(self, x):
        return _nl.asarray(self.A.matvec(x), dtype=self.dtype)

    def rmatvec(self, x):
        return _nl.asarray(self.A.rmatvec(x), dtype=self.dtype)

    def psolve(self, x):
        return x if isinstance(self.M, IdentityOperator) else _nl.asarray(self.M.matvec(x), dtype=self.dtype)

    def rpsolve(self, x):
        return x if isinstance(self.M, IdentityOperator) else _nl.asarray(self.M.rmatvec(x), dtype=self.dtype)

    def residual(self, x):
        """``b - A x``, without the product for a zero `x`."""
        return self.b - self.matvec(x) if _nl.any(x != 0) else self.b

    def limit(self, maxiter):
        return self.n * 10 if maxiter is None else maxiter


def _tolerance(name, scale, atol, rtol):
    """The residual's norm at which a solver stops: ``max(atol, rtol * scale)``."""
    if atol is None or atol == "legacy" or atol < 0:
        raise ValueError(f"'scipy.sparse.linalg.{name}' called with invalid `atol`={atol}; if set, `atol` must be a real, "
                         "non-negative number.")
    return max(float(atol), float(rtol) * scale)


def bicg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """The solution of ``A x = b`` by biconjugate gradients, as ``scipy.sparse.linalg.bicg``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`
            that defines `rmatvec`, the adjoint's product.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most iterations, ten times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not, a negative number for
        a breakdown (an inner product or a coefficient lost in rounding).

    Examples:
        >>> from numerical.sparse.linalg import bicg
        >>> x, info = bicg([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("bicg", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    r = shadow = s.residual(x)
    before = p = q = None
    maxiter = s.limit(maxiter)
    for iteration in range(maxiter):
        if _norm(r) < atol:
            return x, 0
        z = s.psolve(r)
        z_shadow = s.rpsolve(shadow)
        rho = _dot(shadow, z)
        if abs(rho) < s.eps ** 2:
            return x, -10
        if iteration:
            beta = _over(rho, before)
            p = beta * p + z
            q = beta.conjugate() * q + z_shadow
        else:
            p, q = z, z_shadow
        Ap = s.matvec(p)
        Aq = s.rmatvec(q)
        curvature = _dot(q, Ap)
        if curvature == 0:
            return x, -11
        alpha = rho / curvature
        x = x + alpha * p
        r = r - alpha * Ap
        shadow = shadow - alpha.conjugate() * Aq
        before = rho
        if callback:
            callback(x)
    return x, maxiter


def bicgstab(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """The solution of ``A x = b`` by stabilised biconjugate gradients, as ``scipy.sparse.linalg.bicgstab``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most iterations, ten times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not, a negative number for
        a breakdown (an inner product or a coefficient lost in rounding).

    Examples:
        >>> from numerical.sparse.linalg import bicgstab
        >>> x, info = bicgstab([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("bicgstab", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    r = shadow = s.residual(x)
    before = omega = alpha = p = v = None
    maxiter = s.limit(maxiter)
    for iteration in range(maxiter):
        if _norm(r) < atol:
            return x, 0
        rho = _dot(shadow, r)
        if abs(rho) < s.eps ** 2:
            return x, -10
        if iteration:
            if abs(omega) < s.eps ** 2:
                return x, -11
            beta = _over(rho, before) * _over(alpha, omega)
            p = beta * (p - omega * v) + r
        else:
            p = r
        p_solved = s.psolve(p)
        v = s.matvec(p_solved)
        curvature = _dot(shadow, v)
        if curvature == 0:
            return x, -11
        alpha = rho / curvature
        r = r - alpha * v
        if _norm(r) < atol:
            return x + alpha * p_solved, 0
        r_solved = s.psolve(r)
        t = s.matvec(r_solved)
        omega = _over(_dot(t, r), _dot(t, t))
        x = x + alpha * p_solved + omega * r_solved
        r = r - omega * t
        before = rho
        if callback:
            callback(x)
    return x, maxiter


def cg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """The solution of ``A x = b`` by conjugate gradients, for a symmetric (Hermitian) positive definite `A`, as
    ``scipy.sparse.linalg.cg``. A residual of exactly zero ends the iterations, whatever the tolerances (SciPy's go on, to NaN).

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most iterations, ten times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not.

    Examples:
        >>> from numerical.sparse.linalg import cg
        >>> x, info = cg([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("cg", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    r = s.residual(x)
    before = p = None
    maxiter = s.limit(maxiter)
    for iteration in range(maxiter):
        size = _norm(r)
        if size < atol or size == 0:
            return x, 0
        z = s.psolve(r)
        rho = _dot(r, z)
        p = _over(rho, before) * p + z if iteration else z
        q = s.matvec(p)
        alpha = _over(rho, _dot(p, q))
        x = x + alpha * p
        r = r - alpha * q
        before = rho
        if callback:
            callback(x)
    return x, maxiter


def cgs(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """The solution of ``A x = b`` by conjugate gradients squared, as ``scipy.sparse.linalg.cgs``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most iterations, ten times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not, a negative number for
        a breakdown (an inner product or a coefficient lost in rounding).

    Examples:
        >>> from numerical.sparse.linalg import cgs
        >>> x, info = cgs([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("cgs", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    r = shadow = s.residual(x)
    before = p = u = q = None
    maxiter = s.limit(maxiter)
    for iteration in range(maxiter):
        if _norm(r) < atol:
            return x, 0
        rho = _dot(shadow, r)
        if abs(rho) < s.eps ** 2:
            return x, -10
        if iteration:
            beta = _over(rho, before)
            u = r + beta * q
            p = beta * (beta * p + q) + u
        else:
            p = u = r
        v = s.matvec(s.psolve(p))
        curvature = _dot(shadow, v)
        if curvature == 0:
            return x, -11
        alpha = rho / curvature
        q = u - alpha * v
        x = x + alpha * s.psolve(u + q)
        r = s.b - s.matvec(x)  # the true residual, which the recurrence loses
        before = rho
        if callback:
            callback(x)
    return x, maxiter


def _rotation(f, g):
    """The rotation that takes ``(f, g)`` to ``(r, 0)``, LAPACK's `lartg`: its cosine, real and no less than 0, its sine and
    `r`."""
    if g == 0:
        return 1.0, 0.0, f
    if f == 0:
        return 0.0, g.conjugate() / abs(g), abs(g)
    length = _math.hypot(abs(f), abs(g))
    phase = f / abs(f)
    return abs(f) / length, phase * g.conjugate() / length, phase * length


def _rotated(rotation, column, k):
    """Apply `rotation` to the elements `k` and ``k + 1`` of `column`, in place."""
    c, s = rotation
    a, b = column[k], column[k + 1]
    column[k], column[k + 1] = c * a + s * b, c * b - s.conjugate() * a


def gmres(A, b, x0=None, *, rtol=1e-5, atol=0., restart=None, maxiter=None, M=None, callback=None, callback_type=None):
    """The solution of ``A x = b`` by generalised minimal residuals, restarted, as ``scipy.sparse.linalg.gmres``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        restart: The iterations between two restarts, 20 by default: more converge faster, and keep as many vectors.
        maxiter: The most cycles of `restart` iterations, ten times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called after each iteration, by `callback_type`.
        callback_type: ``'x'``, `callback` called with `x` after each cycle; ``'pr_norm'``, with the preconditioned residual's norm
            relative to `b`'s at each inner iteration; ``'legacy'`` (the default, which warns), as ``'pr_norm'``, `maxiter` then the
            most inner iterations.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not.

    Examples:
        >>> from numerical.sparse.linalg import gmres
        >>> x, info = gmres([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    if callback is not None and callback_type is None:
        _warnings.warn("scipy.sparse.linalg.gmres called without specifying `callback_type`. The default value will be changed "
                       "in a future release. For compatibility, specify a value for `callback_type` explicitly, e.g., "
                       "``gmres(..., callback_type='pr_norm')``, or to retain the old behavior "
                       "``gmres(..., callback_type='legacy')``", category=DeprecationWarning, stacklevel=2)
    if callback_type not in (None, "x", "pr_norm", "legacy"):
        raise ValueError(f"Unknown callback_type: {callback_type!r}")
    kind = None if callback is None else callback_type or "legacy"
    s = _System(A, M, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("gmres", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    maxiter = s.limit(maxiter)
    restart = min(20 if restart is None else restart, s.n)
    factor = 1.0
    target = _norm(s.psolve(s.b)) * min(factor, atol / scale)  # the preconditioned residual's
    r = s.residual(x)
    if maxiter > 0 and _norm(r) < atol:
        return x, 0
    size = 0.0
    inner = 0
    for _ in range(maxiter):
        v = s.psolve(r)
        length = _norm(v)
        basis = [_over(1.0, length) * v]
        rhs = [length]
        columns = []
        rotations = []
        breakdown = False
        for j in range(restart):
            w = s.psolve(s.matvec(basis[j]))
            whole = _norm(w)
            column = []
            for v in basis:
                h = _dot(v, w)
                column.append(h)
                w = w - h * v
            left = _norm(w)
            breakdown = left <= s.eps * whole
            column.append(0.0 if breakdown else left)
            basis.append(w if breakdown else 1 / left * w)
            for k, rotation in enumerate(rotations):
                _rotated(rotation, column, k)
            c, sine, column[j] = _rotation(column[j], column[j + 1])
            rotations.append((c, sine))
            columns.append(column)
            rhs.append(-sine.conjugate() * rhs[j])
            rhs[j] = c * rhs[j]
            size = abs(rhs[-1])
            inner += 1
            if kind in ("legacy", "pr_norm"):
                callback(size / scale)
            if (kind == "legacy" and inner == maxiter) or size <= target or breakdown:
                break
        y = rhs[:-1]
        if columns[-1][len(y) - 1] == 0:
            y[-1] = 0.0
        for k in range(len(y) - 1, -1, -1):  # back substitution, a zero left as it is
            if y[k] != 0:
                y[k] = _over(y[k], columns[k][k])
                for i in range(k):
                    y[i] -= y[k] * columns[k][i]
        x = x + _combination(y, basis)
        r = s.b - s.matvec(x)
        left = _norm(r)
        if kind == "legacy" and inner == maxiter:
            return x, 0 if left <= atol else maxiter
        if kind == "x":
            callback(x)
        if left <= atol:
            return x, 0
        if breakdown:
            break
        # the inner target follows how the two residuals compared
        factor = max(s.eps, 0.25 * factor) if size <= target else min(1.0, 1.5 * factor)
        target = size * min(factor, atol / left)
    return x, maxiter


def qmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M1=None, M2=None, callback=None):
    """The solution of ``A x = b`` by quasi-minimal residuals, as ``scipy.sparse.linalg.qmr``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`
            that defines `rmatvec`, the adjoint's product.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most iterations, ten times the matrix's order by default.
        M1: The left preconditioner, and
        M2: the right one: the method solves with ``M1 A M2``.
        callback: Called ``callback(x)`` after each iteration.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not, a negative number for
        a breakdown (an inner product or a coefficient lost in rounding).

    Examples:
        >>> from numerical.sparse.linalg import qmr
        >>> x, info = qmr([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, None, x0, b)
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("qmr", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    if M1 is None and M2 is None and hasattr(A, "psolve"):
        M1, M2 = (LinearOperator(s.A.shape, matvec=lambda v, side=side: A.psolve(v, side),
                                 rmatvec=lambda v, side=side: A.rpsolve(v, side), dtype=s.dtype) for side in ("left", "right"))

    def product(M, name):
        if M is None:
            return _identity
        apply = getattr(aslinearoperator(M), name)
        return lambda v: _nl.asarray(apply(v), dtype=s.dtype)

    left, left_adjoint = product(M1, "matvec"), product(M1, "rmatvec")
    right, right_adjoint = product(M2, "matvec"), product(M2, "rmatvec")
    r = v = w = s.residual(x)
    y, z = left(v), right_adjoint(w)
    rho, xi = _norm(y), _norm(z)
    gamma, eta, theta = 1.0, -1.0, 0.0
    epsilon = p = q = d = e = None
    maxiter = s.limit(maxiter)
    for iteration in range(maxiter):
        if _norm(r) < atol:
            return x, 0
        if abs(rho) < s.eps:
            return x, -10
        if abs(xi) < s.eps:
            return x, -15
        v, y = 1 / rho * v, 1 / rho * y
        w, z = 1 / xi * w, 1 / xi * z
        delta = _dot(z, y)
        if abs(delta) < s.eps:
            return x, -13
        y_solved, z_solved = right(y), left_adjoint(z)
        if iteration:
            p = y_solved - xi * delta / epsilon * p
            q = z_solved - rho * (delta / epsilon).conjugate() * q
        else:
            p, q = y_solved, z_solved
        Ap = s.matvec(p)
        epsilon = _dot(q, Ap)
        if abs(epsilon) < s.eps:
            return x, -14
        beta = epsilon / delta
        if abs(beta) < s.eps:
            return x, -11
        v = Ap - beta * v
        y = left(v)
        rho_before, rho = rho, _norm(y)
        w = s.rmatvec(q) - beta.conjugate() * w
        z = right_adjoint(w)
        xi = _norm(z)
        gamma_before, theta_before = gamma, theta
        theta = rho / (gamma_before * abs(beta))
        gamma = 1 / _math.sqrt(1 + _square(theta))
        if abs(gamma) < s.eps:
            return x, -12
        eta *= -(rho_before / beta) * _square(gamma / gamma_before)
        kept = _square(theta_before * gamma)
        d = kept * d + eta * p if iteration else eta * p
        e = kept * e + eta * Ap if iteration else eta * Ap
        x = x + d
        r = r - e
        if callback:
            callback(x)
    return x, maxiter


def tfqmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None, show=False):
    """The solution of ``A x = b`` by the transpose-free quasi-minimal residuals, as ``scipy.sparse.linalg.tfqmr``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most half-iterations, ten times the matrix's order by default, 10000 at most.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.
        show: Whether to print how the iterations ended.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not, -1 for a breakdown.

    Examples:
        >>> from numerical.sparse.linalg import tfqmr
        >>> x, info = tfqmr([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x = s.x
    if _norm(s.b) == 0:
        return s.b, 0
    if maxiter is None:
        maxiter = min(10000, s.n * 10)
    r = u = w = s.b if x0 is None else s.b - s.matvec(x)
    v = Au = s.psolve(s.matvec(r))
    d = theta = eta = 0.0
    rho = before = _dot(r, r).real
    tau = _math.sqrt(rho)
    if tau == 0:
        return x, 0
    atol = _tolerance("tfqmr", tau, atol, rtol)
    alpha = following = None
    for iteration in range(maxiter):
        even = iteration % 2 == 0
        if even:
            curvature = _dot(r, v)
            if curvature == 0:
                return x, -1
            alpha = _over(rho, curvature)
            following = u - alpha * v
        w = w - alpha * Au
        d = u + _over(_square(theta), alpha) * eta * d
        theta = _over(_norm(w), tau)
        c = _math.sqrt(1.0 / (1 + _square(theta)))
        tau *= theta * c
        eta = _square(c) * alpha
        x = x + eta * s.psolve(d)
        if callback is not None:
            callback(x)
        if tau * _math.sqrt(iteration + 1) < atol:
            if show:
                print(f"TFQMR: Linear solve converged due to reach TOL iterations {iteration + 1}")
            return x, 0
        if even:
            u = following
            Au = s.psolve(s.matvec(u))
            before = rho
        else:
            rho = _dot(r, w)
            beta = _over(rho, before)
            u = w + beta * u
            v = beta * Au + _square(beta) * v
            Au = s.psolve(s.matvec(u))
            v = v + Au
    if show:
        print(f"TFQMR: Linear solve not converged due to reach MAXIT iterations {maxiter}")
    return x, maxiter


def _flexible_arnoldi(s, matvec, v0, m, atol, rpsolve=_identity, against=(), outer=(), outer_first=False):
    """The flexible Arnoldi process of LGMRES and GCROT(m,k) from the unit vector `v0`, at most `m` steps beside those of
    `outer`'s pairs ``(z, A z or None)``: ``(H, R, B, vs, zs, y)``, the columns of the Hessenberg matrix and of its
    triangular factor, those of the products with `against`, the basis, the vectors multiplied, and the least-squares
    coefficients; the residual's norm last. ``LinAlgError`` for a last column that is not finite."""
    vs, zs, H, R, B, rotations = [v0], [], [], [], [], []
    rhs = [1.0]
    m += len(outer)
    for j in range(m):
        place = j if outer_first else j - (m - len(outer))
        if 0 <= place < len(outer):
            z, w = outer[place]
        else:
            z, w = rpsolve(v0 if outer_first and j == len(outer) else vs[-1]), None
        if w is None:
            w = matvec(z)
        whole = _norm(w)
        products = []
        for c in against:
            products.append(_dot(c, w))
            w = w - products[-1] * c
        column = []
        for v in vs:
            column.append(_dot(v, w))
            w = w - column[-1] * v
        left = _norm(w)
        column.append(left)
        inverse = _over(1.0, left)
        if _math.isfinite(inverse):
            w = inverse * w
        vs.append(w)
        zs.append(z)
        B.append(products)
        H.append(column)
        column = list(column)
        for k, rotation in enumerate(rotations):
            _rotated(rotation, column, k)
        c, sine, column[j] = _rotation(column[j], column[j + 1])
        rotations.append((c, sine))
        R.append(column[:j + 1])
        rhs.append(-sine.conjugate() * rhs[j])
        rhs[j] = c * rhs[j]
        if abs(rhs[-1]) < atol or not left > s.eps * whole:  # small enough, or a breakdown
            break
    n = len(R)
    if not _nl.isfinite(_nl.asarray(R[-1][-1])):
        raise _nl.LinAlgError("the Krylov basis is not finite")
    triangle = _nl.asarray([[R[j][i] if i <= j else 0.0 for j in range(n)] for i in range(n)])
    y = _nl.lstsq(triangle, _nl.asarray(rhs[:-1]))[0].tolist()
    return H, triangle, B, vs, zs, y, abs(rhs[-1])


def _hessenberg_times(H, y):
    """The product of the Hessenberg matrix of columns `H` with `y`."""
    return [sum((H[j][i] * y[j] for j in range(max(i - 1, 0), len(H))), 0.0) for i in range(len(H) + 1)]


def _finite_rhs(s):
    if not _nl.all(_nl.isfinite(s.b)):
        raise ValueError("RHS must contain only finite numbers")


def lgmres(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, inner_m=30, outer_k=3, outer_v=None,
           store_outer_Av=True, prepend_outer_v=False):
    """The solution of ``A x = b`` by LGMRES, restarted residuals that keep the last cycles' corrections, as
    ``scipy.sparse.linalg.lgmres``: often fewer products than :func:`gmres`.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most cycles.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.
        inner_m: The inner iterations of a cycle.
        outer_k: The corrections kept from one cycle to the next.
        outer_v: The list of those kept, pairs ``(v, A v)`` or ``(v, None)``, changed in place: for a sequence of close systems.
        store_outer_Av: Whether to keep the products too.
        prepend_outer_v: Whether a cycle starts with them.

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not.

    Examples:
        >>> from numerical.sparse.linalg import lgmres
        >>> x, info = lgmres([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    _finite_rhs(s)
    if outer_v is None:
        outer_v = []
    x, scale = s.x, _norm(s.b)
    atol = _tolerance("lgmres", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    factor = 1.0
    for outer in range(maxiter):
        r = s.matvec(x) - s.b
        if callback is not None:
            callback(x)
        size = _norm(r)
        if size <= atol:
            return x, 0
        v0 = -s.psolve(r)
        length = _norm(v0)
        if length == 0:
            raise RuntimeError(f"Preconditioner returned a zero vector; |v| ~ {size:.1g}, |M v| = 0")
        target = min(factor, atol / size)
        try:
            H, _, _, vs, zs, y, left = _flexible_arnoldi(s, lambda z: s.psolve(s.matvec(z)), 1.0 / length * v0, inner_m, target,
                                                         outer=[(s.vector(z), None if w is None else s.vector(w)) for z, w in outer_v],
                                                         outer_first=prepend_outer_v)
        except _nl.LinAlgError:
            return x, outer + 1
        y = [length * c for c in y]
        if not _nl.all(_nl.isfinite(_nl.asarray(y))):
            return x, outer + 1
        factor = min(1.0, 1.5 * factor) if left > target else max(1e-16, 0.25 * factor)
        dx = _combination(y, zs)
        size = _norm(dx)
        if size > 0:
            product = _combination(_hessenberg_times(H, y), vs) / size if store_outer_Av else None
            outer_v.append((dx / size, product))
        while len(outer_v) > outer_k:
            del outer_v[0]
        x = x + dx
    return x, maxiter


def _recycled(s, CU):
    """The pairs of `CU` as GCROT(m,k) takes them: ``c = A u``, the `c` orthonormal, the last given first."""
    CU = sorted(CU, key=lambda pair: pair[0] is not None)
    us = [s.vector(u) for _, u in CU]
    cs = [s.matvec(u) if c is None else s.vector(c) for (c, _), u in zip(CU, us)]
    Q, R, P = _nl.qr(_nl.stack(cs, axis=1), mode="economic", pivoting=True)
    R = R.tolist()
    found = []
    for j in range(len(R)):
        u = us[P[j]]
        for i in range(j):
            u = u - R[i][j] * found[i][1]
        if abs(R[j][j]) < 1e-12 * abs(R[0][0]):
            break
        found.append((Q[:, j], 1.0 / R[j][j] * u))
    return found[::-1]


def _truncated(CU, triangle, B, k):
    """The ``k - 1`` pairs of `CU`'s span to keep, by the products `B` the last cycle took out of it."""
    D = _nl.solve(triangle.T, _nl.asarray(B)).T
    W = _nl.svd(D)[0].T.tolist()
    kept = []
    for weights in W[:k - 1]:
        c = _combination(weights, [c for c, _ in CU])
        u = _combination(weights, [u for _, u in CU])
        for cp, up in kept:
            alpha = _dot(cp, c)
            c, u = c - alpha * cp, u - alpha * up
        inverse = 1.0 / _norm(c)
        kept.append((inverse * c, inverse * u))
    return kept


def gcrotmk(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, m=20, k=None, CU=None, discard_C=False,
            truncate='oldest'):
    """The solution of ``A x = b`` by GCROT(m,k), flexible residuals that keep a subspace between cycles, as
    ``scipy.sparse.linalg.gcrotmk``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance.
        atol: The absolute one: the iterations end once ``norm(b - A x) <= max(rtol * norm(b), atol)``.
        maxiter: The most cycles.
        M: The preconditioner, an approximate inverse of `A`: a matrix or an operator.
        callback: Called ``callback(x)`` after each iteration.
        m: The inner iterations of a cycle.
        k: The pairs of vectors kept from one cycle to the next, `m` by default.
        CU: The list of those kept, pairs ``(c, u)`` or ``(None, u)`` with ``c = A u``, changed in place: for a sequence of close
            systems.
        discard_C: Whether to leave out the `c` of the list at the end, for another matrix.
        truncate: The pairs dropped, ``'oldest'`` or ``'smallest'`` (those that served least).

    Returns:
        tuple: `x`, and 0 where it converged, the number of iterations where it did not.

    Examples:
        >>> from numerical.sparse.linalg import gcrotmk
        >>> x, info = gcrotmk([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    _finite_rhs(s)
    if truncate not in ("oldest", "smallest"):
        raise ValueError(f"Invalid value for 'truncate': {truncate!r}")
    if CU is None:
        CU = []
    if k is None:
        k = m
    x, scale = s.x, _norm(s.b)
    r = s.b if x0 is None else s.b - s.matvec(x)
    atol = _tolerance("gcrotmk", scale, atol, rtol)
    if scale == 0:
        return s.b, 0
    if discard_C:
        CU[:] = [(None, u) for _, u in CU]
    if CU:
        CU[:] = _recycled(s, CU)
    for c, u in CU:
        gamma = _dot(c, r)
        x = x + gamma * u
        r = r - gamma * c
    info = maxiter
    for outer in range(maxiter):
        if callback is not None:
            callback(x)
        size = _norm(r)
        if size <= atol and (outer or CU):
            r = s.b - s.matvec(x)
            size = _norm(r)
        if size <= atol:
            info = 0
            break
        try:
            H, triangle, B, vs, zs, y, _ = _flexible_arnoldi(s, s.matvec, r / size, m + max(k - len(CU), 0), atol / size,
                                                             rpsolve=s.psolve, against=[c for c, _ in CU])
        except _nl.LinAlgError:
            info = outer + 1
            break
        y = [size * v for v in y]
        u = _combination(y, zs)
        for i, (_, before) in enumerate(CU):
            u = u - sum((B[j][i] * y[j] for j in range(len(y))), 0.0) * before
        c = _combination(_hessenberg_times(H, y), vs)
        inverse = _over(1.0, _norm(c))
        if not _math.isfinite(inverse):
            continue
        c, u = inverse * c, inverse * u
        gamma = _dot(c, r)
        r = r - gamma * c
        x = x + gamma * u
        if truncate == "oldest":
            while len(CU) >= k and CU:
                del CU[0]
        elif len(CU) >= k and CU:
            CU[:] = _truncated(CU, triangle, B, k)
        CU.append((c, u))
    CU.append((None, x))
    if discard_C:
        CU[:] = [(None, u) for _, u in CU]
    return x, info


def minres(A, b, x0=None, *, rtol=1e-5, shift=0.0, maxiter=None, M=None, callback=None, show=False, check=False):
    """The solution of ``(A - shift I) x = b`` by minimal residuals, for a symmetric (Hermitian) `A`, indefinite or singular too,
    as ``scipy.sparse.linalg.minres``.

    Args:
        A: The matrix, square: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator`.
        b: The right-hand side, a vector (or one column).
        x0: The first guess, zero by default; ``'Mb'`` for the preconditioner's answer to `b`.
        rtol: The relative tolerance, of the residual or, for a singular system, of its product with `A`.
        shift: The multiple of the identity taken from `A`.
        maxiter: The most iterations, five times the matrix's order by default.
        M: The preconditioner, an approximate inverse of `A`: symmetric and positive definite.
        callback: Called ``callback(x)`` after each iteration.
        show: Whether to print the iterations.
        check: Whether to check that `A` and `M` are symmetric (``ValueError`` where they are not).

    Returns:
        tuple: `x`, and 0 where it converged, `maxiter` where it did not: after that many iterations, or as soon as the squares
        of the matrix's elements leave the numbers' range (elements past about 1e154, or all below 1e-154), which leaves no norm
        to hold the residual to.

    Examples:
        >>> from numerical.sparse.linalg import minres
        >>> x, info = minres([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], rtol=1e-10)
        >>> [round(v, 6) for v in x.tolist()], info
        ([0.090909, 0.636364], 0)
    """
    s = _System(A, M, x0, b)
    x, eps, n = s.x, s.eps, s.n
    if maxiter is None:
        maxiter = 5 * n
    if show:
        print("Enter minres.   Solution of symmetric Ax = b")
        print(f"Enter minres.   n      =  {n:3g}     shift  =  {shift:23.14e}")
        print(f"Enter minres.   itnlim =  {maxiter:3g}     rtol   =  {rtol:11.2e}\n")
    r1 = s.b if x0 is None else s.b - s.matvec(x)
    y = s.psolve(r1)
    beta1 = _dot(r1, y).real
    if beta1 < 0:
        raise ValueError("indefinite preconditioner")
    if beta1 == 0:  # of a residual that is not zero, its squares lost below the smallest number
        return x, maxiter if _largest(r1) > 0 and _largest(y) > 0 else 0
    if _norm(s.b) == 0:
        return s.b, 0
    beta1 = _math.sqrt(beta1)
    if check:
        def symmetric(name, a, b, c, d):
            square = _dot(a, b).real
            if abs(square - _dot(c, d)) > (square + eps) * eps ** (1.0 / 3.0):
                raise ValueError(f"non-symmetric {name}")

        w = s.matvec(y)
        symmetric("matrix", w, w, y, s.matvec(w))
        symmetric("preconditioner", y, y, r1, s.psolve(y))
    if show:
        print("\n\n   Itn     x(1)     Compatible    LS       norm(A)  cond(A) gbar/|A|")
    stop = 0
    oldb, beta, phibar, rhs1 = 0.0, beta1, beta1, beta1
    dbar = epsln = rhs2 = tnorm2 = gmax = sn = 0.0
    a_norm = a_cond = r_norm = ar_norm = y_norm = 0.0
    gmin = _nl.finfo(s.dtype).max
    least = _math.sqrt(_nl.finfo(s.dtype).tiny)
    cs = -1.0
    w = w2 = _nl.zeros(n, dtype=s.dtype)
    r2 = r1
    iteration = 0
    while iteration < maxiter:
        iteration += 1
        # the next Lanczos vector
        v = _over(1.0, beta) * y
        y = s.matvec(v) - shift * v
        if iteration == 1:
            unseen = 0 < _largest(y) < least  # its squares vanish, and the matrix passes for zero
        else:
            y = y - beta / oldb * r1
        alfa = _dot(v, y).real
        y = y - _over(alfa, beta) * r2
        r1, r2 = r2, y
        y = s.psolve(r2)
        oldb, beta = beta, _dot(r2, y).real
        if beta < 0:
            raise ValueError("non-symmetric matrix")
        beta = _math.sqrt(beta)
        tnorm2 += _square(alfa) + _square(oldb) + _square(beta)
        if unseen or not _math.isfinite(tnorm2):  # no norm to hold a residual to: x as it was, and not converged
            stop = 7
            break
        if iteration == 1 and beta / beta1 <= 10 * eps:
            stop = -1  # b is an eigenvector
        # the last rotation, then the next
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        root = _math.nan if gbar != gbar or dbar != dbar else _math.hypot(gbar, dbar)  # hypot(inf, nan) is infinite
        ar_norm = phibar * root
        gamma = _math.nan if gbar != gbar or beta != beta else max(_math.hypot(gbar, beta), eps)
        cs = gbar / gamma
        sn = beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        w1, w2 = w2, w
        w = 1.0 / gamma * (v - oldeps * w1 - delta * w2)
        x = x + phi * w
        gmax = max(gmax, gamma)
        gmin = min(gmin, gamma)
        z = rhs1 / gamma
        rhs1 = rhs2 - delta * z
        rhs2 = -epsln * z
        # the norms' estimates and the tests
        a_norm = _math.sqrt(tnorm2)
        y_norm = _norm(x)
        epsx = a_norm * y_norm * eps
        r_norm = phibar
        test1 = _math.inf if y_norm == 0 or a_norm == 0 else r_norm / (a_norm * y_norm)
        test2 = _math.inf if a_norm == 0 else root / a_norm
        a_cond = gmax / gmin
        if stop == 0:
            for reached, reason in ((1 + test2 <= 1, 2), (1 + test1 <= 1, 1), (iteration >= maxiter, 6), (a_cond >= 0.1 / eps, 4),
                                    (epsx >= beta1, 3), (test2 <= rtol, 2), (test1 <= rtol, 1)):
                stop = reason if reached else stop
        if show and (n <= 40 or iteration <= 10 or iteration >= maxiter - 10 or iteration % 10 == 0 or r_norm <= 10 * epsx
                     or r_norm <= 10 * a_norm * y_norm * rtol or a_cond <= 0.01 / eps or stop):
            print(f"{iteration:6g} {_first(x):12.5e} {test1:10.3e} {test2:10.3e} {a_norm:8.1e} {a_cond:8.1e} "
                  f"{_over(gbar, a_norm):8.1e}")
            if iteration % 10 == 0:
                print()
        if callback is not None:
            callback(x)
        if stop:
            break
    if show:
        print(f"\nExit  minres.    istop   =  {stop:3g}               itn   ={iteration:5g}")
        print(f"Exit  minres.    Anorm   =  {a_norm:12.4e}      Acond =  {a_cond:12.4e}")
        print(f"Exit  minres.    rnorm   =  {r_norm:12.4e}      ynorm =  {y_norm:12.4e}")
        print(f"Exit  minres.    Arnorm  =  {ar_norm:12.4e}")
        print("Exit  minres.   " + _MINRES_REASONS[stop + 1])
    return x, maxiter if stop >= 6 else 0


_MINRES_REASONS = (
    " beta2 = 0.  If M = I, b and x are eigenvectors    ", " beta1 = 0.  The exact solution is x0          ",
    " A solution to Ax = b was found, given rtol        ", " A least-squares solution was found, given rtol    ",
    " Reasonable accuracy achieved, given eps           ", " x has converged to an eigenvector                 ",
    " acond has exceeded 0.1/eps                        ", " The iteration limit was reached                   ",
    " The norm of A has no estimate: squares out of range")

_REASONS = (
    "Ax - b is small enough, given atol, btol                  ", "The least-squares solution is good enough, given atol     ",
    "The estimate of cond(Abar) has exceeded conlim            ", "Ax - b is small enough for this machine                   ",
    "The least-squares solution is good enough for this machine", "Cond(Abar) seems to be too large for this machine         ",
    "The iteration limit has been reached                      ")
_LSQR_REASONS = ("The exact solution is  x = 0                              ", *_REASONS)
_LSMR_REASONS = ("The exact solution is x = 0, or x = x0, if x0 was given  ", *_REASONS)


def _first(x):
    """The first element of `x`, as the solvers print it."""
    return x[0].item()


def _least_squares(A, b):
    """`A` as an operator and `b` as a vector."""
    A = aslinearoperator(A)
    if A.ndim > 2:
        raise ValueError(f"{A.ndim}-dimensional `A` is unsupported, expected 2-D.")
    b = _nl.asarray(b)
    b = _nl.reshape(b, (1,)) if not b.shape else _nl.squeeze(b) if len(b.shape) > 1 else b
    return A, b


def _rotation_of_reals(a, b):
    """The rotation that takes ``(a, b)`` to ``(r, 0)``: its cosine, its sine and `r`, no less than 0."""
    if b == 0:
        return _sign(a), 0.0, abs(a)
    if a == 0:
        return 0.0, _sign(b), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = _sign(b) / _math.sqrt(1 + tau * tau)
        return s * tau, s, b / s
    tau = b / a
    c = _sign(a) / _math.sqrt(1 + tau * tau)
    return c, c * tau, a / c


def _sign(x):
    return x if x != x else float((x > 0) - (x < 0))


def _reason(ended, a_norm, tests):
    """The reason of the last of `ended` and `tests`, ``(reached, reason)`` each, that is reached, or 0; of `ended` alone where the
    matrix's norm overflows, beside which every residual counts as nothing."""
    return next((reason for reached, reason in reversed((ended, *(tests if a_norm < _math.inf else ()))) if reached), 0)


def lsqr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=None, show=False, calc_var=False, x0=None):
    """The least-squares solution of ``A x = b`` by LSQR (Paige and Saunders), as ``scipy.sparse.linalg.lsqr``.

    Args:
        A: The matrix, ``m × n``: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator` with `rmatvec`.
        b: The right-hand side, a vector.
        damp: The damping: ``norm(b - A x)² + damp² norm(x)²`` is minimised.
        atol: The tolerance on `A`, and
        btol: on `b`: about as many digits of `x` agree as their data's.
        conlim: The estimate of the condition number past which the iterations end.
        iter_lim: The most iterations, ``2 n`` by default.
        show: Whether to print the iterations.
        calc_var: Whether to estimate the diagonal of ``inv(AᵀA + damp² I)``.
        x0: The first guess, zero by default.

    Returns:
        tuple: `x`; the reason of the end (1 a solution, 2 a least-squares one, 3 `conlim` reached, 4 to 6 the same at the
        machine's precision, 7 `iter_lim` reached, 0 for a zero solution); the iterations; the norm of the residual, then with the
        damping's; the estimates of `A`'s norm and condition number, of the norm of ``Aᵀ r`` and of `x`; the diagonal asked by
        `calc_var`, or zeros.

    Examples:
        >>> from numerical.sparse.linalg import lsqr
        >>> x, reason, iterations = lsqr([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [1.0, 0.0, -1.0])[:3]
        >>> [round(v, 6) for v in x.tolist()], reason, iterations
        ([1.0, -1.0], 1, 1)
    """
    A, b = _least_squares(A, b)
    eps = 2.0 ** -52
    m, n = A.shape
    if iter_lim is None:
        iter_lim = 2 * n
    var = _nl.zeros(n)
    if show:
        print(f" \nLSQR            Least-squares solution of  Ax = b\nThe matrix A has {m} rows and {n} columns")
        print(f"damp = {damp:20.14e}   calc_var = {calc_var:8g}")
        print(f"atol = {atol:8.2e}                 conlim = {conlim:8.2e}")
        print(f"btol = {btol:8.2e}               iter_lim = {iter_lim:8g}")
    iteration = stop = 0
    ctol = 1 / conlim if conlim > 0 else 0
    a_norm = a_cond = x_norm = 0.0
    b_norm = _norm(b)
    u = b
    if x0 is None:
        x = _nl.zeros(n)
        beta = b_norm
    else:
        x = _nl.asarray(x0)
        u = u - A.matvec(x)
        beta = _norm(u)
    v = x
    alfa = 0.0
    if beta > 0:
        u = 1 / beta * u
        v = A.rmatvec(u)
        alfa = _norm(v)
    if alfa > 0:
        v = 1 / alfa * v
    w = v
    rhobar, phibar = alfa, beta
    r1_norm = r2_norm = beta
    ar_norm = alfa * beta
    if ar_norm == 0:
        if show:
            print(_LSQR_REASONS[0])
        return x, stop, iteration, r1_norm, r2_norm, a_norm, a_cond, ar_norm, x_norm, var
    if show:
        print(" \n   Itn      x[0]       r1norm     r2norm   Compatible    LS      Norm A   Cond A")
        print(f"{iteration:6g} {_first(x):12.5e}  {r1_norm:10.3e} {r2_norm:10.3e}   {1:8.1e} {alfa / beta:8.1e}")
    ddnorm = res2 = xxnorm = z = sn2 = 0.0
    cs2 = -1.0
    while iteration < iter_lim:
        iteration += 1
        # the next vectors of the bidiagonalisation
        u = A.matvec(v) - alfa * u
        beta = _norm(u)
        if beta > 0:
            u = 1 / beta * u
            a_norm = _math.sqrt(_square(a_norm) + _square(alfa) + _square(beta) + _square(damp))
            v = A.rmatvec(u) - beta * v
            alfa = _norm(v)
            if alfa > 0:
                v = 1 / alfa * v
        # the damping's rotation, then the one of the subdiagonal
        rhobar1, psi = rhobar, 0.0
        if damp > 0:
            rhobar1 = _math.sqrt(_square(rhobar) + _square(damp))
            psi = damp / rhobar1 * phibar
            phibar = rhobar / rhobar1 * phibar
        cs, sn, rho = _rotation_of_reals(rhobar1, beta)
        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi
        dk = _over(1, rho) * w
        x = x + _over(phi, rho) * w
        w = v + _over(-theta, rho) * w
        ddnorm += _square(_norm(dk))
        if calc_var:
            var = var + dk ** 2
        # the norm of x, by a rotation on the right
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs = phi - delta * z
        x_norm = _math.sqrt(xxnorm + _square(_over(rhs, gambar)))
        gamma = _math.sqrt(_square(gambar) + _square(theta))
        cs2, sn2, z = _over(gambar, gamma), _over(theta, gamma), _over(rhs, gamma)
        xxnorm += _square(z)
        # the estimates and the tests
        a_cond = a_norm * _math.sqrt(ddnorm)
        res2 += _square(psi)
        r2_norm = r1_norm = _math.sqrt(_square(phibar) + res2)
        ar_norm = alfa * abs(tau)
        if damp > 0:
            square = _square(r2_norm) - _square(damp) * xxnorm
            r1_norm = -_math.sqrt(-square) if square < 0 else _math.sqrt(square)
        test1 = _over(r2_norm, b_norm)
        test2 = ar_norm / (a_norm * r2_norm + eps)
        test3 = 1 / (a_cond + eps)
        grown = _over(a_norm * x_norm, b_norm)
        rtol = btol + atol * a_norm * _over(x_norm, b_norm)
        stop = _reason((iteration >= iter_lim, 7), a_norm, ((1 + test3 <= 1, 6), (1 + test2 <= 1, 5), (1 + test1 / (1 + grown) <= 1, 4),
                        (test3 <= ctol, 3), (test2 <= atol, 2), (test1 <= rtol, 1)))
        if show and (n <= 40 or iteration <= 10 or iteration >= iter_lim - 10 or test3 <= 2 * ctol or test2 <= 10 * atol
                     or test1 <= 10 * rtol or stop):
            print(f"{iteration:6g} {_first(x):12.5e}  {r1_norm:10.3e} {r2_norm:10.3e}   {test1:8.1e} {test2:8.1e}  "
                  f"{a_norm:8.1e} {a_cond:8.1e}")
        if stop:
            break
    if show:
        print(f" \nLSQR finished\n{_LSQR_REASONS[stop]}\n ")
        print(f"istop ={stop:8g}   r1norm ={r1_norm:8.1e}   anorm ={a_norm:8.1e}   arnorm ={ar_norm:8.1e}")
        print(f"itn   ={iteration:8g}   r2norm ={r2_norm:8.1e}   acond ={a_cond:8.1e}   xnorm  ={x_norm:8.1e}\n ")
    return x, stop, iteration, r1_norm, r2_norm, a_norm, a_cond, ar_norm, x_norm, var


def lsmr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, maxiter=None, show=False, x0=None):
    """The least-squares solution of ``A x = b`` by LSMR (Fong and Saunders), as ``scipy.sparse.linalg.lsmr``: the norm of ``Aᵀ r``
    falls at each iteration, so that ending early is safer than with :func:`lsqr`.

    Args:
        A: The matrix, ``m × n``: a Tensor, an array-like, one of scipy.sparse's, or a :class:`LinearOperator` with `rmatvec`.
        b: The right-hand side, a vector.
        damp: The damping: ``norm(b - A x)² + damp² norm(x - x0)²`` is minimised.
        atol: The tolerance on `A`, and
        btol: on `b`: about as many digits of `x` agree as their data's.
        conlim: The estimate of the condition number past which the iterations end.
        maxiter: The most iterations, ``min(m, n)`` by default.
        show: Whether to print the iterations.
        x0: The first guess, zero by default.

    Returns:
        tuple: `x`; the reason of the end, as :func:`lsqr`'s; the iterations; the norms of the residual and of ``Aᵀ r``; the
        estimates of `A`'s norm and condition number; the norm of `x`.

    Examples:
        >>> from numerical.sparse.linalg import lsmr
        >>> x, reason, iterations = lsmr([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [1.0, 0.0, -1.0])[:3]
        >>> [round(v, 6) for v in x.tolist()], reason, iterations
        ([1.0, -1.0], 1, 1)
    """
    A, b = _least_squares(A, b)
    m, n = A.shape
    if maxiter is None:
        maxiter = min(m, n)
    if show:
        print(f" \nLSMR            Least-squares solution of  Ax = b\n\nThe matrix A has {m} rows and {n} columns")
        print(f"damp = {damp:20.14e}\n")
        print(f"atol = {atol:8.2e}                 conlim = {conlim:8.2e}\n")
        print(f"btol = {btol:8.2e}             maxiter = {maxiter:8g}\n")
    b_norm = _norm(b)
    u = b
    if x0 is None:
        x = _nl.zeros(n, dtype=_nl.result_type(A.dtype, b.dtype, "float64"))
        beta = b_norm
    else:
        x = _nl.asarray(x0)
        x = _nl.reshape(x, (1,)) if not x.shape else x
        u = u - A.matvec(x)
        beta = _norm(u)
    v = _nl.zeros(n, dtype=x.dtype)
    alpha = 0.0
    if beta > 0:
        u = 1 / beta * u
        v = A.rmatvec(u)
        alpha = _norm(v)
    if alpha > 0:
        v = 1 / alpha * v
    iteration = stop = 0
    ctol = 1 / conlim if conlim > 0 else 0
    zetabar = ar_norm = alpha * beta
    alphabar = alpha
    rho = rhobar = cbar = 1.0
    sbar = 0.0
    h = v
    hbar = _nl.zeros(n, dtype=x.dtype)
    # the estimate of the residual's norm
    betadd, rhodold = beta, 1.0
    betad = tautildeold = thetatilde = zeta = d = 0.0
    # those of A's norm and condition number
    square = alpha * alpha
    largest, smallest = 0.0, 1e100
    a_norm, a_cond, x_norm, r_norm = alpha, 1.0, 0.0, beta
    if ar_norm == 0 or b_norm == 0:
        if show and ar_norm == 0:
            print(_LSMR_REASONS[0])
        return x if ar_norm == 0 else _nl.zeros_like(x), stop, iteration, r_norm, ar_norm, a_norm, a_cond, x_norm
    header = "   itn      x(1)       norm r    norm Ar  compatible   LS      norm A   cond A"
    printed = 0
    if show:
        print(f" \n{header}\n{iteration:6g} {_first(x):12.5e} {r_norm:10.3e} {ar_norm:10.3e}  {1:8.1e} {alpha / beta:8.1e}")
    test1, test2 = 1.0, alpha / beta
    while iteration < maxiter:
        iteration += 1
        # the next vectors of the bidiagonalisation
        u = A.matvec(v) - alpha * u
        beta = _norm(u)
        if beta > 0:
            u = 1 / beta * u
            v = A.rmatvec(u) - beta * v
            alpha = _norm(v)
            if alpha > 0:
                v = 1 / alpha * v
        # the damping's rotation and the two that make the matrix bidiagonal again
        chat, shat, alphahat = _rotation_of_reals(alphabar, damp)
        rhoold = rho
        c, s, rho = _rotation_of_reals(alphahat, beta)
        thetanew = s * alpha
        alphabar = c * alpha
        rhobarold, zetaold = rhobar, zeta
        thetabar = sbar * rho
        rhotemp = cbar * rho
        cbar, sbar, rhobar = _rotation_of_reals(rhotemp, thetanew)
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar
        hbar = h - _over(thetabar * rho, rhoold * rhobarold) * hbar
        x = x + _over(zeta, rho * rhobar) * hbar
        h = v - _over(thetanew, rho) * h
        # the residual's norm
        betaacute = chat * betadd
        betacheck = -shat * betadd
        betahat = c * betaacute
        betadd = -s * betaacute
        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = _rotation_of_reals(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat
        tautildeold = _over(zetaold - thetatildeold * tautildeold, rhotildeold)
        taud = _over(zeta - thetatilde * tautildeold, rhodold)
        d += betacheck * betacheck
        r_norm = _math.sqrt(d + _square(betad - taud) + betadd * betadd)
        square += beta * beta
        a_norm = _math.sqrt(square)
        square += alpha * alpha
        largest = max(largest, rhobarold)
        if iteration > 1:
            smallest = min(smallest, rhobarold)
        a_cond = _over(max(largest, rhotemp), min(smallest, rhotemp))
        ar_norm = abs(zetabar)
        x_norm = _norm(x)
        # the tests
        test1 = r_norm / b_norm
        test2 = ar_norm / (a_norm * r_norm) if a_norm * r_norm != 0 else _math.inf
        test3 = _over(1, a_cond)
        rtol = btol + atol * a_norm * x_norm / b_norm
        stop = _reason((iteration >= maxiter, 7), a_norm, ((1 + test3 <= 1, 6), (1 + test2 <= 1, 5),
                        (1 + test1 / (1 + a_norm * x_norm / b_norm) <= 1, 4), (test3 <= ctol, 3), (test2 <= atol, 2), (test1 <= rtol, 1)))
        if show and (n <= 40 or iteration <= 10 or iteration >= maxiter - 10 or iteration % 10 == 0 or test3 <= 1.1 * ctol
                     or test2 <= 1.1 * atol or test1 <= 1.1 * rtol or stop):
            if printed >= 20:
                printed = 0
                print(f" \n{header}")
            printed += 1
            print(f"{iteration:6g} {_first(x):12.5e} {r_norm:10.3e} {ar_norm:10.3e}  {test1:8.1e} {test2:8.1e} {a_norm:8.1e} "
                  f"{a_cond:8.1e}")
        if stop:
            break
    if show:
        print(f" \nLSMR finished\n{_LSMR_REASONS[stop]}\nistop ={stop:8g}    normr ={r_norm:8.1e}")
        print(f"    normA ={a_norm:8.1e}    normAr ={ar_norm:8.1e}\nitn   ={iteration:8g}    condA ={a_cond:8.1e}")
        print(f"    normx ={x_norm:8.1e}\n{iteration:6g} {_first(x):12.5e}  {r_norm:10.3e} {ar_norm:10.3e}")
        print(f"  {test1:8.1e} {test2:8.1e}  {a_norm:8.1e} {a_cond:8.1e}")
    return x, stop, iteration, r_norm, ar_norm, a_norm, a_cond, x_norm
