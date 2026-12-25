"""The action of a matrix exponential, and the 1-norm of a matrix known by its products: numerical.sparse.linalg's expm_multiply (Al-Mohy
and Higham's algorithm, SIAM J. Sci. Comput. 33) and onenormest (Higham and Tisseur's), with scipy.sparse.linalg's names, arguments
and refusals."""

import math as _math
import random as _random
import warnings as _warnings

import numerical as _nl
from numerical._complex import number_of
from numerical._linear_operator import IdentityOperator, LinearOperator, aslinearoperator
from numerical._sparse import _foreign, _is_complex, _of_dtype, csr_array, eye_array, sparray


def _signs(n, generator):
    """A vector of `n` drawn 1 and -1."""
    bits = generator.getrandbits(n) if n else 0
    return _nl.asarray([1.0 if bits >> i & 1 else -1.0 for i in range(n)], dtype="float64")


def _unit(n, i):
    return _nl.asarray(_nl.arange(n) == i, dtype="float64")


def _sign_rounded_up(x):
    """Each element over its magnitude, 1 for zero."""
    x = _nl.where(x == 0, _nl.ones((), dtype=x.dtype), x)
    return x / _nl.abs(x)


def onenormest(A, t=2, itmax=5, compute_v=False, compute_w=False):
    """A lower bound, seldom far, of the 1-norm of a square matrix known by its products, as ``scipy.sparse.linalg.onenormest``.

    Args:
        A: The matrix, or a :class:`LinearOperator` with `rmatmat`.
        t: The vectors tried at a time: more give a nearer bound.
        itmax: The most products by `A`, two at least.
        compute_v: Whether to give the vector `v` of 1-norm one the bound is of: ``‖A v‖₁``.
        compute_w: Whether to give ``w = A v``.

    Returns:
        The bound, or a tuple of it with `v`, `w`, or both.

    Examples:
        >>> from numerical.sparse import csr_array
        >>> from numerical.sparse.linalg import onenormest
        >>> onenormest(csr_array([[1.0, 0.0, 0.0], [5.0, 8.0, 2.0], [0.0, -1.0, 0.0]]))
        9.0
    """
    A = aslinearoperator(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError("expected the operator to act like a square matrix")
    n = A.shape[1]
    if t >= n:
        whole = A.matmat(_nl.eye(n))
        sizes = _nl.sum(_nl.abs(whole), axis=0)
        best = int(_nl.argmax(sizes))
        bound, v, w = sizes[best].item(), _unit(n, best), whole[:, best]
    else:
        bound, v, w = _bounded(A, t, itmax)
    found = (bound, *([v] if compute_v else []), *([w] if compute_w else []))
    return found if len(found) > 1 else bound


def _bounded(A, t, itmax):
    """(bound, v, w) by Higham and Tisseur's algorithm 2.4, on fewer vectors than the order."""
    if itmax < 2:
        raise ValueError("at least two iterations are required")
    if t < 1:
        raise ValueError("at least one column is required")
    n, turned = A.shape[0], A.H
    generator = _random.Random(0)

    def parallel(x, others):
        return any(abs(abs(_nl.vdot(y, x).item()) - n) < 0.5 for y in others)

    def renewed(columns, before):
        """`columns` of signs, each parallel to one before it, or in `before`, drawn again."""
        found = []
        for x in columns:
            for _ in range(100):  # few vectors of signs exist for a small order
                if not parallel(x, (*found, *before)):
                    break
                x = _signs(n, generator)
            found.append(x)
        return found

    columns = [x / n for x in renewed([_nl.ones(n), *(_signs(n, generator) for _ in range(t - 1))], ())]
    places, seen, signs, bound = [None] * t, [], [], 0.0
    v = w = best = None
    for step in range(1, itmax + 2):
        images = A.matmat(_nl.stack(columns, axis=1))
        sizes = _nl.sum(_nl.abs(images), axis=0)
        leading = int(_nl.argmax(sizes))
        size = sizes[leading].item()
        if v is None or not size <= bound:
            bound, v, w, best = size, columns[leading], images[:, leading], places[leading]
        elif step > 2:
            break
        if step > itmax:
            break
        before, signs = signs, [_sign_rounded_up(images[:, j]) for j in range(images.shape[1])]
        if before and all(parallel(x, before) for x in signs):
            break
        if t > 1 and not _is_complex(images.dtype):
            signs = renewed(signs, before)
        sizes = _nl.max(_nl.abs(turned.matmat(_nl.stack(signs, axis=1))), axis=1)
        if best is not None and _nl.max(sizes).item() == sizes[best].item():
            break
        ranked = _nl.argsort(sizes)[::-1].tolist()[:t + len(seen)]
        if t > 1 and all(p in seen for p in ranked[:t]):
            break
        places = [*(p for p in ranked if p not in seen), *(p for p in ranked if p in seen)][:t]
        columns = [_unit(n, p) for p in places]
        seen += [p for p in places if p not in seen]
    return bound, v, w


# θ_m: the greatest 1-norm for which m terms of Taylor's series are accurate to 2^-53 (Al-Mohy and Higham, table A.3).
_THETA = {1: 2.29e-16, 2: 2.58e-8, 3: 1.39e-5, 4: 3.40e-4, 5: 2.40e-3, 6: 9.07e-3, 7: 2.38e-2, 8: 5.00e-2, 9: 8.96e-2, 10: 1.44e-1, 11: 2.14e-1,
          12: 3.00e-1, 13: 4.00e-1, 14: 5.14e-1, 15: 6.41e-1, 16: 7.81e-1, 17: 9.31e-1, 18: 1.09, 19: 1.26, 20: 1.44, 21: 1.62, 22: 1.82,
          23: 2.01, 24: 2.22, 25: 2.43, 26: 2.64, 27: 2.86, 28: 3.08, 29: 3.31, 30: 3.54, 35: 4.7, 40: 6.0, 45: 7.2, 50: 8.5, 55: 9.9}
_MOST_TERMS = 55
_POWERS = 8  # the greatest p of p (p - 1) <= _MOST_TERMS + 1
_UNIT = 2.0 ** -53


class _Steps:
    """How to go a time `t` with the exponential of `A`: the terms of the series and the steps, by the norms of `A`'s powers."""

    def __init__(self, A, columns):
        self._matrix, self._columns = A, columns
        self._norm = onenormest(A) if isinstance(A, LinearOperator) else _norm(A, 1)
        self._roots = {}  # ‖A^p‖^(1/p), estimated

    def _root(self, p):
        if p not in self._roots:
            self._roots[p] = _nl._libm("pow", onenormest(aslinearoperator(self._matrix) ** p), 1.0 / p)
        return self._roots[p]

    def __call__(self, t):
        """(terms, steps) for the time `t`, whatever its sign."""
        size = abs(t) * self._norm
        if size == 0:
            return 0, 1
        if not size < _math.inf:
            raise ValueError("the matrix, or its product with the time, has elements that are not finite")
        if size <= 4 * _POWERS * (_POWERS + 3) * _THETA[_MOST_TERMS] / (max(self._columns, 1) * _MOST_TERMS):
            costs = [(m * _math.ceil(size / theta), m, _math.ceil(size / theta)) for m, theta in _THETA.items()]
        else:
            costs = []
            for p in range(2, _POWERS + 1):
                reach = abs(t) * max(self._root(p), self._root(p + 1))
                costs += [(m * max(_math.ceil(reach / theta), 1), m, max(_math.ceil(reach / theta), 1)) for m, theta in _THETA.items() if m >= p * (p - 1) - 1]
        _, terms, steps = min(costs, key=lambda cost: cost[0])
        return terms, steps


def _norm(x, order):
    """The 1-norm of a matrix, or the ∞-norm of a matrix or a vector (`order` inf)."""
    if isinstance(x, sparray):
        sizes = abs(x).sum(axis=0 if order == 1 else 1)
    else:
        sizes = _nl.abs(x) if x.ndim == 1 else _nl.sum(_nl.abs(x), axis=0 if order == 1 else 1)
    return _nl.max(sizes).item() if sizes.size else 0.0


def _moved(A, B, t, mean, terms, steps):
    """``exp(t (A + mean I)) B``."""
    scale = _exp(t * mean / steps)
    for _ in range(steps):
        total, before = B, _norm(B, _math.inf)
        for j in range(terms):
            B = (A @ B) * (t / (steps * (j + 1)))
            size = _norm(B, _math.inf)
            total = total + B
            if before + size <= _UNIT * _norm(total, _math.inf):
                break
            before = size
        B = total * scale
    return B


def _exp(x):
    return _nl._libm("exp", x)


def _trace(A, vectors):
    """The trace of `A`; of an operator an estimate by its products, on `vectors` drawn ones twice (Meyer and others' Hutch++)."""
    if not isinstance(A, LinearOperator):
        return number_of((A.trace() if isinstance(A, sparray) else _nl.trace(A)).item())
    _warnings.warn("Trace of LinearOperator not available, it will be estimated. Provide `traceA` to ensure performance.", stacklevel=3)
    n, generator = A.shape[0], _random.Random(0)

    def drawn():
        return _nl.stack([_signs(n, generator) for _ in range(min(vectors, n))], axis=1)

    basis = _nl.linalg.qr(A.matmat(drawn()))[0]
    found = number_of(_nl.vdot(basis, A.matmat(basis)).item())
    rest = drawn()
    rest = rest - basis @ (basis.conj().T @ rest)
    return found + number_of(_nl.vdot(rest, A.matmat(rest)).item()) / rest.shape[1]


def _operand(x):
    """A matrix as a sparse array, an operator or a Tensor, in floating point."""
    if isinstance(x, LinearOperator):
        return x
    if _foreign(x):
        x = csr_array(x)
    elif not isinstance(x, sparray):
        x = aslinearoperator(x) if hasattr(x, "matvec") else _nl.asarray(x)
    return x if isinstance(x, LinearOperator) or x.dtype not in ("bool", "int64") else x.astype("float64")


def expm_multiply(A, B, start=None, stop=None, num=None, endpoint=None, traceA=None):
    """``exp(A) B`` without the exponential, or ``exp(t A) B`` for each `t` of an interval, as ``scipy.sparse.linalg.expm_multiply``.

    Al-Mohy and Higham's truncated Taylor series, by products of `A` alone. Its terms and steps are chosen for each time it goes,
    and so an interval may begin anywhere, or run backwards. Each time of an interval is reached from one before: where the action shrinks
    by orders of magnitude along it, the last ones keep fewer digits. A dense `A` is :func:`numerical.expm_multiply`'s.

    Args:
        A: The square matrix: a sparse array, scipy.sparse's too, a dense one, or a :class:`LinearOperator`.
        B: The vector or the matrix it acts on.
        start: The first time.
        stop: The last time, or the end of the interval without `endpoint`.
        num: The number of times, evenly spaced, two at least; 50 by default.
        endpoint: Whether `stop` is one of them, True by default.
        traceA: The trace of `A`; an operator's is estimated without it, with a warning.

    Returns:
        ``exp(A) B``, of `B`'s shape, sparse for sparse arrays both; with an interval, a Tensor of those of each time, the first axis theirs.

    Raises:
        ValueError: for shapes that do not fit, or fewer than two times.

    Examples:
        >>> from numerical.sparse import diags_array
        >>> from numerical.sparse.linalg import expm_multiply
        >>> a = diags_array([-1.0, -2.0])
        >>> [round(v, 6) for v in expm_multiply(a, [1.0, 1.0]).tolist()]
        [0.367879, 0.135335]
        >>> [[round(v, 6) for v in row] for row in expm_multiply(a, [1.0, 1.0], start=0, stop=1, num=3).tolist()]
        [[1.0, 1.0], [0.606531, 0.367879], [0.367879, 0.135335]]
    """
    A, B = _operand(A), _operand(B)
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("expected A to be like a square matrix")
    if not B.shape or A.shape[1] != B.shape[0]:
        raise ValueError(f"shapes of matrices A {A.shape} and B {B.shape} are incompatible")
    if len(B.shape) > 2:
        raise ValueError("expected B to be like a matrix or a vector")
    if not isinstance(A, (LinearOperator, sparray)) and not isinstance(B, sparray):
        return _nl.expm_multiply(A, B, start=start, stop=stop, num=num, endpoint=endpoint)
    n, columns = A.shape[0], 1 if len(B.shape) == 1 else B.shape[1]
    single = start is None and stop is None and num is None and endpoint is None
    if single:
        times = None
    else:
        if start is None or stop is None:
            raise TypeError("an interval is asked by its `start` and its `stop`")
        times = _nl.linspace(float(start), float(stop), 50 if num is None else num, endpoint=endpoint is None or bool(endpoint)).tolist()
        if len(times) < 2:
            raise ValueError("at least two time points are required")
    trace = _trace(A, 1 if single else 5) if traceA is None else number_of(_nl.asarray(traceA).item())
    mean = trace / n if n else 0.0
    if mean:
        if isinstance(A, LinearOperator):
            A = A - mean * IdentityOperator(A.dtype, A.shape)
        else:
            A = A - mean * (eye_array(n, dtype=A.dtype, format=A.format) if isinstance(A, sparray) else _nl.eye(n, dtype=A.dtype))
    steps = _Steps(A, columns)
    if single:
        return _moved(A, B, 1.0, mean, *steps(1.0))
    dtype = _nl.result_type(A.dtype, B.dtype, "float64")
    B = _of_dtype(B.toarray() if isinstance(B, sparray) else B, dtype)
    found = [_moved(A, B, times[0], mean, *steps(times[0]))]
    last = len(times) - 1
    step = (times[last] - times[0]) / last
    terms, parts = steps(times[last] - times[0])
    if last <= parts:
        plan = steps(step)
        for _ in range(last):
            found.append(_moved(A, found[-1], step, mean, *plan))
        return _nl.stack([_of_dtype(x, dtype) for x in found])
    reach = last // parts  # how many times one series serves
    for first in range(0, last, reach):
        powers = [found[first]]  # step^p A^p x / p!
        for k in range(1, min(reach, last - first) + 1):
            total, before = powers[0], _norm(powers[0], _math.inf)
            for p in range(1, terms + 1):
                if p == len(powers):
                    powers.append((A @ powers[p - 1]) * (step / p))
                factor = _nl._libm("pow", float(k), p)
                total = total + powers[p] * factor
                size = factor * _norm(powers[p], _math.inf)
                if before + size <= _UNIT * _norm(total, _math.inf):
                    break
                before = size
            found.append(total * _exp(k * step * mean))
    return _nl.stack([_of_dtype(x, dtype) for x in found])
