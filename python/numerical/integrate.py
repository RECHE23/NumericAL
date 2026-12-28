"""Integration, as :mod:`scipy.integrate`: the same names, arguments, results, warnings and refusals.

:func:`quad` integrates a function by QUADPACK's adaptive rules (``qagse`` over a finite interval, ``qagie`` over a
half-line or the line, ``qagpe`` with break points), in SciPy's steps and so to its bits (each ``s + w · f`` of the rules
one fused multiply-add where SciPy's build contracts it: its arm64 builds).

Each rule takes SciPy's steps in its order, on NumPy's arithmetic (its sums, its cumulative sums, its promotions), and
so its bits: :func:`trapezoid` (summed in the dtype of `y` and a float, as SciPy's), :func:`cumulative_trapezoid`, :func:`simpson` (Cartwright's correction of
the last interval for an even number of samples), :func:`cumulative_simpson` and :func:`romb` (Richardson's
extrapolation over ``2**k + 1`` samples).

:func:`solve_ivp` solves initial value problems by SciPy's solvers (RK23, RK45, DOP853, Radau, BDF, LSODA), step
for step.
"""

import builtins as _builtins
import functools as _functools
import math as _math
import numbers as _numbers
import operator as _operator
import sys as _sys
import warnings as _warnings

import numerical as _nl
from numerical import _numerical
from numerical._ivp import (BDF, DOP853, LSODA, RK23, RK45, DenseOutput, OdeSolution, OdeSolver, Radau, solve_ivp)


__all__ = ["quad", "dblquad", "tplquad", "nquad", "IntegrationWarning", "trapezoid", "cumulative_trapezoid", "simpson", "cumulative_simpson", "romb",
           "solve_ivp", "OdeSolver", "DenseOutput", "OdeSolution", "RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]


def _set(key, axis, index):
    """`key` with `index` at `axis` (negative ones from the end), every other entry kept (SciPy's tupleset)."""
    entries = list(key)
    entries[axis] = index
    return tuple(entries)


def _divide_where(condition, numerator, denominator):
    """``numerator / denominator`` where `condition` holds, 0 elsewhere (SciPy's apply_where with xp.divide): the
    quotients of the others are never taken."""
    safe = _nl.where(condition, denominator, 1.0)
    return _nl.where(condition, numerator / safe, 0.0)


def trapezoid(y, x=None, dx=1.0, axis=-1):
    """The integral of `y` along `axis` by the trapezoidal rule, as ``scipy.integrate.trapezoid``: over the sample
    points `x` (a vector along the axis, or broadcast to `y`'s shape) or at the spacing `dx`; summed in the dtype of `y`
    beside a float (a ``float32`` `y` in ``float32`` whatever `x`'s dtype, where ``numpy.trapezoid`` keeps the wider).

    Examples:
        >>> from numerical import integrate
        >>> integrate.trapezoid([1.0, 2.0, 3.0])
        numerical.Tensor(4.0, dtype=float64)
    """
    y = _nl.asarray(y)
    dtype = _nl.result_type(y, 1.0)
    rank = len(y.shape)
    later = [slice(None)] * rank
    earlier = [slice(None)] * rank
    later[axis] = slice(1, None)
    earlier[axis] = slice(None, -1)
    if x is None:
        d = dx
    else:
        x = _nl.asarray(x)
        if len(x.shape) == 1:
            spread = [None] * rank
            spread[axis] = slice(None)
            d = (x[1:] - x[:-1])[tuple(spread)]
        else:
            x = _nl.broadcast_to(x, y.shape)
            d = x[tuple(later)] - x[tuple(earlier)]
    return _nl.sum(d * (y[tuple(later)] + y[tuple(earlier)]) / 2.0, axis=axis, dtype=dtype)


def cumulative_trapezoid(y, x=None, dx=1.0, axis=-1, initial=None):
    """The running integral of `y` along `axis` by the trapezoidal rule, as ``scipy.integrate.cumulative_trapezoid``:
    over the sample points `x` (a vector along the axis, or of `y`'s rank) or at the spacing `dx`; one value fewer
    than `y` along the axis, or as many with ``initial=0`` first.

    Examples:
        >>> from numerical import integrate
        >>> integrate.cumulative_trapezoid([1.0, 2.0, 3.0], initial=0)
        numerical.Tensor([0.0, 1.5, 4.0], dtype=float64)
    """
    y = _nl.asarray(y)
    if y.shape[axis] == 0:
        raise ValueError("At least one point is required along `axis`.")
    rank = len(y.shape)
    axis = _operator.index(axis) % rank
    if x is None:
        d = dx
    else:
        x = _nl.asarray(x)
        if len(x.shape) == 1:
            d = _nl.reshape(_nl.diff(x), tuple(-1 if k == axis else 1 for k in range(rank)))
        elif len(x.shape) != rank:
            raise ValueError("If given, shape of x must be 1-D or the same as y.")
        else:
            d = _nl.diff(x, axis=axis)
        if d.shape[axis] != y.shape[axis] - 1:
            raise ValueError("If given, length of x along axis must be the same as y.")
    full = (slice(None),) * rank
    result = _nl.cumulative_sum(d * (y[_set(full, axis, slice(1, None))] + y[_set(full, axis, slice(None, -1))]) / 2.0,
                                axis=axis)
    if initial is not None:
        if initial != 0:
            raise ValueError("`initial` must be `None` or `0`.")
        if not _isscalar(initial):
            raise ValueError("`initial` parameter should be a scalar.")
        shape = list(result.shape)
        shape[axis] = 1
        result = _nl.concatenate((_nl.full(tuple(shape), initial, dtype=result.dtype), result), axis=axis)
    return result


def _isscalar(value):
    """Whether `value` is a scalar as ``numpy.isscalar`` reads one: a number, a string or bytes, a NumPy scalar; never
    an array or a Tensor, whatever its rank."""
    return isinstance(value, (_numbers.Number, str, bytes)) or _builtins.any(
        kind.__module__ == "numpy" and kind.__name__ == "generic" for kind in type(value).__mro__)


def _promote(y, x, dx):
    """`y`, `x` and `dx` in their common dtype, as SciPy's xp_promote: a Python number weak beside a Tensor."""
    arrays = [operand if operand is None or _isscalar(operand) else _nl.asarray(operand) for operand in (y, x, dx)]
    dtype = _nl.result_type(*(operand for operand in arrays if operand is not None))
    return tuple(None if operand is None else _nl.asarray(operand, dtype) for operand in arrays)


def _basic_simpson(y, start, stop, x, dx, axis):
    """Simpson's rule over the pairs of intervals from `start` to `stop` (SciPy's _basic_simpson)."""
    full = (slice(None),) * len(y.shape)
    first = y[_set(full, axis, slice(start, stop, 2))]
    middle = y[_set(full, axis, slice(start + 1, stop + 1, 2))]
    last = y[_set(full, axis, slice(start + 2, stop + 2, 2))]
    if x is None:
        return dx / 3.0 * _nl.sum(first + 4.0 * middle + last, axis=axis)
    h = _nl.diff(x, axis=axis)
    h0 = h[_set(full, axis, slice(start, stop, 2))] if h.size else h
    h1 = h[_set(full, axis, slice(start + 1, stop + 1, 2))] if h.size else h
    hsum = h0 + h1
    hprod = h0 * h1
    h0divh1 = _divide_where(h1 != 0, h0, h1)
    terms = hsum / 6.0 * (first * (2.0 - _divide_where(h0divh1 != 0, _nl.ones_like(h0divh1), h0divh1))
                          + middle * (hsum * _divide_where(hprod != 0, hsum, hprod))
                          + (last if y.size > 1 else y[0:0, ...]) * (2.0 - h0divh1))
    return _nl.sum(terms, axis=axis)


def simpson(y, x=None, *, dx=1.0, axis=-1):
    """The integral of `y` along `axis` by the composite Simpson's rule, as ``scipy.integrate.simpson``: over the
    sample points `x` (a vector along the axis, or of `y`'s rank) or at the spacing `dx`; for an even number of
    samples, the last interval by Cartwright's correction (two samples: the trapezoid).

    Examples:
        >>> from numerical import integrate
        >>> integrate.simpson([0.0, 1.0, 4.0, 9.0, 16.0])
        numerical.Tensor(21.333333333333332, dtype=float64)
    """
    y, x, dx = _promote(y, x, dx)
    rank = len(y.shape)
    count = y.shape[axis]
    axis = _operator.index(axis) % rank
    last_dx = dx
    if x is not None:
        if len(x.shape) == 1:
            x = _nl.reshape(x, tuple(x.shape[0] if k == axis else 1 for k in range(rank)))
        elif len(x.shape) != rank:
            raise ValueError("If given, shape of x must be 1-D or the same as y.")
        if x.shape[axis] != count:
            raise ValueError("If given, length of x along axis must be the same as y.")
    if count % 2:
        return _basic_simpson(y, 0, count - 2, x, dx, axis)
    full = (slice(None),) * rank
    last = _set(full, axis, -1)
    before = _set(full, axis, -2)
    if count == 2:
        if x is not None:
            last_dx = x[last] - x[before]
        return 0.0 + 0.5 * last_dx * (y[last] + y[before])
    result = _basic_simpson(y, 0, count - 3, x, dx, axis)
    if x is None:
        h0 = h1 = dx
    else:
        differences = _nl.diff(x, axis=axis)
        h0 = _nl.squeeze(differences[_set(full, axis, slice(-2, -1, 1))], axis=axis)
        h1 = _nl.squeeze(differences[_set(full, axis, slice(-1, None, 1))], axis=axis)
    alpha = _divide_where(6 * (h1 + h0) != 0, 2 * h1 ** 2 + 3 * h0 * h1, 6 * (h1 + h0))
    beta = _divide_where(6 * h0 != 0, h1 ** 2 + 3.0 * h0 * h1, 6 * h0)
    eta = _divide_where(6 * h0 * (h0 + h1) != 0, 1 * h1 ** 3, 6 * h0 * (h0 + h1))
    return result + (alpha * y[last] + beta * y[before] - eta * y[_set(full, axis, -3)]) + 0.0


def _equal_intervals(y, dx):
    """The integrals over each first interval of three samples at the spacings `dx` (SciPy's
    _cumulative_simpson_equal_intervals: eq. (10) of Cartwright's reference)."""
    return dx[..., :-1] / 3 * (5 * y[..., :-2] / 4 + 2 * y[..., 1:-1] - y[..., 2:] / 4)


def _unequal_intervals(y, dx):
    """The integrals over each first interval of three samples at the spacings `dx` (SciPy's
    _cumulative_simpson_unequal_intervals: eq. (8))."""
    x21 = dx[..., :-1]
    x32 = dx[..., 1:]
    x31 = x21 + x32
    x21_x31 = x21 / x31
    x21_x32 = x21 / x32
    x21x21_x31x32 = x21_x31 * x21_x32
    return x21 / 6 * ((3 - x21_x31) * y[..., :-2] + (3 + x21x21_x31x32 + x21_x31) * y[..., 1:-1]
                      + (-x21x21_x31x32) * y[..., 2:])


def _cumulative_simpson_sum(y, dx, integrals):
    """The running sum of the intervals' integrals along the last axis: the first of each pair of intervals from the
    forward rule, the second from the rule run backward, the last interval from the backward rule alone."""
    forward = integrals(y, dx)
    backward = _nl.flip(integrals(_nl.flip(y, axis=-1), _nl.flip(dx, axis=-1)), axis=-1)
    count = forward.shape[-1] + 1
    firsts = forward[..., ::2]
    seconds = backward[..., ::2][..., :(count - 1) // 2]
    paired = min(firsts.shape[-1], seconds.shape[-1])
    lead = y.shape[:-1]
    pieces = [_nl.reshape(_nl.stack((firsts[..., :paired], seconds[..., :paired]), axis=-1), lead + (2 * paired,))]
    if firsts.shape[-1] > paired:
        pieces.append(firsts[..., paired:])
    pieces.append(backward[..., -1:])
    return _nl.cumulative_sum(_nl.concatenate(pieces, axis=-1), axis=-1)


def _floating(value):
    """`value` as a Tensor of a floating dtype: integers and booleans in float64 (SciPy's force_floating)."""
    tensor = _nl.asarray(value)
    if tensor.dtype in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        return _nl.asarray(tensor, "float64")
    return tensor


def cumulative_simpson(y, *, x=None, dx=1.0, axis=-1, initial=None):
    """The running integral of `y` along `axis` by the composite Simpson's rule, as
    ``scipy.integrate.cumulative_simpson``: each interval's integral from the quadratic through it and a neighbour,
    over the sample points `x` (strictly increasing; a vector along the axis, or of `y`'s shape) or at the spacing `dx`
    (a number, or of `y`'s shape with one point along the axis); fewer than three samples, the trapezoids. With
    `initial`, the integral starts there and comes first.

    Examples:
        >>> from numerical import integrate
        >>> integrate.cumulative_simpson([0.0, 1.0, 4.0, 9.0], initial=0)
        numerical.Tensor([0.0, 0.3333333333333333, 2.6666666666666665, 9.0], dtype=float64)
    """
    y = _floating(y)
    original_shape = y.shape
    rank = len(original_shape)
    if not -rank <= _operator.index(axis) < rank:
        raise ValueError(f"`axis={axis}` is not valid for `y` with `y.ndim={rank}`.")
    original_y = y
    y = _nl.swapaxes(y, axis, -1)
    if y.shape[-1] < 3:
        result = _nl.swapaxes(cumulative_trapezoid(original_y, x, dx=dx, axis=axis, initial=None), axis, -1)
    elif x is not None:
        x = _floating(x)
        if not (x.shape == original_shape or (len(x.shape) == 1 and x.shape[0] == original_shape[axis])):
            raise ValueError("If given, shape of `x` must be the same as `y` or 1-D with the same length as `y` along "
                             "`axis`.")
        x = _nl.broadcast_to(x, y.shape) if len(x.shape) == 1 else _nl.swapaxes(x, axis, -1)
        dx = _nl.diff(x, axis=-1)
        if bool(_nl.any(dx <= 0)):
            raise ValueError("Input x must be strictly increasing.")
        result = _cumulative_simpson_sum(y, dx, _unequal_intervals)
    else:
        dx = _floating(dx)
        final_dx_shape = _set(original_shape, axis, original_shape[axis] - 1)
        if not (len(dx.shape) == 0 or dx.shape == _set(original_shape, axis, 1)):
            raise ValueError("If provided, `dx` must either be a scalar or have the same shape as `y` but with only 1 "
                             "point along `axis`.")
        dx = _nl.swapaxes(_nl.broadcast_to(dx, final_dx_shape), axis, -1)
        result = _cumulative_simpson_sum(y, dx, _equal_intervals)
    if initial is not None:
        initial = _floating(initial)
        alone = _set(original_shape, axis, 1)
        if not (len(initial.shape) == 0 or initial.shape == alone):
            raise ValueError("If provided, `initial` must either be a scalar or have the same shape as `y` but with "
                             "only 1 point along `axis`.")
        initial = _nl.swapaxes(_nl.broadcast_to(initial, alone), axis, -1)
        wide = _nl.result_type(result, initial)
        if _nl.isdtype(wide, "complex floating") and not _nl.isdtype(result.dtype, "complex floating"):
            raise TypeError(f"Cannot cast ufunc 'add' output from dtype('{wide}') to dtype('{result.dtype}') with "
                            "casting rule 'same_kind'")
        result = _nl.concatenate((initial, _nl.asarray(result + initial, result.dtype)), axis=-1)  # SciPy's +=
    return _nl.swapaxes(result, -1, axis)


def romb(y, dx=1.0, axis=-1, show=False):
    """The integral of `y` along `axis` by Romberg's method, as ``scipy.integrate.romb``: Richardson's extrapolation of
    the trapezoids over ``2**k + 1`` samples at the spacing `dx`. With `show`, the table printed (a single integral's;
    a pair ``(precision, width)`` sets its format, 5 and 8 by default).

    Examples:
        >>> from numerical import integrate
        >>> integrate.romb([0.0, 1.0, 4.0, 9.0, 16.0])
        numerical.Tensor(21.333333333333332, dtype=float64)
    """
    y = _nl.asarray(y)
    rank = len(y.shape)
    intervals = y.shape[axis] - 1
    n = 1
    k = 0
    while n < intervals:
        n <<= 1
        k += 1
    if n != intervals:
        raise ValueError("Number of samples must be one plus a non-negative power of 2.")
    axis = _operator.index(axis) % rank
    full = (slice(None),) * rank
    table = {}
    h = intervals * _nl.asarray(dx, "float64")
    table[(0, 0)] = (y[_set(full, axis, 0)] + y[_set(full, axis, -1)]) / 2.0 * h
    start = stop = step = intervals
    for i in range(1, k + 1):
        start >>= 1
        samples = _set(full, axis, slice(start, stop, step))
        step >>= 1
        table[(i, 0)] = 0.5 * (table[(i - 1, 0)] + h * _nl.sum(y[samples], axis=axis))
        for j in range(1, i + 1):
            previous = table[(i, j - 1)]
            table[(i, j)] = previous + (previous - table[(i - 1, j - 1)]) / ((1 << (2 * j)) - 1)
        h /= 2.0
    if show:
        if len(table[(0, 0)].shape):
            print("*** Printing table only supported for integrals of a single data set.")
        else:
            try:
                precision = show[0]
            except (TypeError, IndexError):
                precision = 5
            try:
                width = show[1]
            except (TypeError, IndexError):
                width = 8
            form = f"%{width}.{precision}f"
            title = "Richardson Extrapolation Table for Romberg Integration"
            print(title, "=" * len(title), sep="\n", end="\n")
            for i in range(k + 1):
                for j in range(i + 1):
                    print(form % float(table[(i, j)]), end=" ")
                print()
            print("=" * len(title))
    return table[(k, k)]


class IntegrationWarning(UserWarning):
    """Warning on issues during integration, as ``scipy.integrate.IntegrationWarning``. Where SciPy's is loaded, the warning issued is
    also one of its class, so that a filter set on that takes it."""


def _integration_warning():
    theirs = getattr(_sys.modules.get("scipy.integrate"), "IntegrationWarning", None)
    return _nl._beside(IntegrationWarning, theirs) if isinstance(theirs, type) else IntegrationWarning


_scipy_quad_fused = None


def _fuses():
    """Whether SciPy's QUADPACK adds each weighted value as one multiply-add: as SciPy computes beside this process,
    else as its wheels for this platform do (their arm64 compilers contract ``s + w · f``; the x86-64 ones have no
    multiply-add to contract it to)."""
    global _scipy_quad_fused
    if _nl.reproducible():
        return False
    if _scipy_quad_fused is None:
        scipy_quad = getattr(_sys.modules.get("scipy.integrate"), "quad", None)
        if scipy_quad is None:  # not there, or still being imported by another thread
            return _sys.platform in ("darwin", "linux") and _nl._platform_machine() in ("arm64", "aarch64")
        # ∫₀¹ 1 / (1 + x²) dx's 21 points: their rounded sums end one unit above the fused ones
        unfused = float.fromhex("0x1.921fb54442d19p-1")
        _scipy_quad_fused = scipy_quad(lambda x: 1.0 / (1.0 + x * x), 0.0, 1.0)[0] != unfused
    return _scipy_quad_fused


def _filled(values, limit, dtype):
    """One of an infodict's lists: `limit` elements, zero past the last subinterval's."""
    return _nl.asarray(values + [0] * (limit - len(values)), dtype)


def _infodict(outcome, breaks, limit):
    """SciPy's infodict of a QUADPACK run: its evaluations, its subintervals and their order (and the break points,
    their levels and first estimates' flags for ``qagpe``), `limit` elements each, zero past the last subinterval."""
    info = {"neval": outcome[2], "last": outcome[4], "iord": _filled(outcome[9], limit, "int64"),
            "alist": _filled(outcome[5], limit, "float64"), "blist": _filled(outcome[6], limit, "float64"),
            "rlist": _filled(outcome[7], limit, "float64"), "elist": _filled(outcome[8], limit, "float64")}
    if breaks:
        info.update({"pts": _nl.asarray(outcome[10], "float64"), "level": _filled(outcome[11], limit, "int64"),
                     "ndin": _nl.asarray(outcome[12], "int64")})
    return info


def _quadpack(func, a, b, args, full_output, epsabs, epsrel, limit, points):
    """SciPy's _quad: the routine for the bounds (and the break points), its ``(result, abserr[, infodict], ier)``."""
    if b != _math.inf and a != -_math.inf:
        infbounds = 0
    elif b == _math.inf and a != -_math.inf:
        infbounds, bound = 1, a
    elif b == _math.inf and a == -_math.inf:
        infbounds, bound = 2, 0
    else:  # b finite, a = −∞
        infbounds, bound = -1, b
    fused = _fuses()
    if points is None:
        if infbounds == 0:
            outcome = _numerical._qagse(func, float(a), float(b), args, float(epsabs), float(epsrel), _operator.index(limit), fused)
        else:
            outcome = _numerical._qagie(func, float(bound), infbounds, args, float(epsabs), float(epsrel), _operator.index(limit), fused)
    else:
        if infbounds != 0:
            raise ValueError("Infinity inputs cannot be used with break points.")
        the_points = [float(p) for p in _nl.unique(_nl.asarray(points, "float64")).tolist()]
        the_points = [p for p in the_points if a < p and p < b]
        outcome = _numerical._qagpe(func, float(a), float(b), the_points, args, float(epsabs), float(epsrel), _operator.index(limit), fused)
    if limit < 1:
        return outcome[0], outcome[1], outcome[3]
    if full_output:
        return outcome[0], outcome[1], _infodict(outcome, points is not None, limit), outcome[3]
    return outcome[0], outcome[1], outcome[3]


class error(Exception):
    """QUADPACK's refusal of its arguments' shapes, as ``scipy.integrate._quadpack.error``."""


def _pair(wvar):
    """The weights' exponents (alpha, beta) as SciPy's argument parser reads a pair ``(dd)``, in this CPython's words:
    from 3.14 a tuple's length named as a tuple's, a string or a non-sequence refused as not a 2-item tuple; before,
    any sequence's length named as a sequence's, a string of two characters read as two numbers."""
    modern = _sys.version_info >= (3, 14)
    textual = isinstance(wvar, (str, bytes, bytearray))
    if not (hasattr(wvar, "__len__") and hasattr(wvar, "__getitem__")) or (modern and textual):
        name = "None" if wvar is None else type(wvar).__name__
        raise TypeError(f"argument 4 must be 2-item {'tuple' if modern else 'sequence'}, not {name}")
    if len(wvar) != 2:
        kind = "tuple" if modern and isinstance(wvar, tuple) else "sequence"
        raise TypeError(f"argument 4 must be {kind} of length 2, not {len(wvar)}")
    return _real(wvar[0]), _real(wvar[1])


def _real(value):
    """`value` as the parser's ``d`` reads it (PyFloat_AsDouble): through ``__float__`` or ``__index__``, a string
    refused."""
    if not (hasattr(type(value), "__float__") or hasattr(type(value), "__index__")):
        raise TypeError(f"must be real number, not {type(value).__name__}")
    return float(value)


def _weighted(func, a, b, args, full_output, epsabs, epsrel, limlst, limit, maxp1, weight, wvar, wopts):
    """SciPy's _quad_weight: the weighted routine for `weight` and the bounds, its ``(result, abserr[, infodict],
    ier)``."""
    if weight not in ['cos', 'sin', 'alg', 'alg-loga', 'alg-logb', 'alg-log', 'cauchy']:
        raise ValueError(f"{weight} not a recognized weighting function.")
    strdict = {'cos': 1, 'sin': 2, 'alg': 1, 'alg-loga': 2, 'alg-logb': 3, 'alg-log': 4}
    fused = _fuses()
    limit = _operator.index(limit)
    if weight in ['cos', 'sin']:
        if _operator.index(maxp1) < 1:
            raise ValueError("Chebyshev moment limit maxp1 must be >=1.")
        integr = strdict[weight]
        if b != _math.inf and a != -_math.inf:
            if wopts is None:
                outcome = _numerical._qawoe(func, float(a), float(b), float(wvar), integr, args, float(epsabs),
                                            float(epsrel), limit, _operator.index(maxp1), 1, 0, None, fused)
            else:
                chebmo = _nl.asarray(wopts[1], "float64")
                if chebmo.shape != (25, maxp1):
                    raise error("Chebyshev moment array has the wrong size.")
                outcome = _numerical._qawoe(func, float(a), float(b), float(wvar), integr, args, float(epsabs),
                                            float(epsrel), limit, _operator.index(maxp1), 2, _operator.index(wopts[0]),
                                            chebmo.reshape(-1).tolist(), fused)
            if limit < 1:
                return outcome[0], outcome[1], outcome[3]
            if full_output:
                info = _infodict(outcome, False, limit)
                info.update({"nnlog": _filled(outcome[10], limit, "int64"), "momcom": outcome[11],
                             "chebmo": _nl.reshape(_nl.asarray(outcome[12], "float64"), (25, maxp1))})
                return outcome[0], outcome[1], info, outcome[3]
            return outcome[0], outcome[1], outcome[3]
        if b == _math.inf and a != -_math.inf:
            bound, function, extra = a, func, args
        elif b != _math.inf and a == -_math.inf:
            if weight == 'cos':
                def function(x, *myargs):
                    return myargs[0](*((-x,) + myargs[1:]))
            else:
                def function(x, *myargs):
                    return -myargs[0](*((-x,) + myargs[1:]))
            bound, extra = -b, (func,) + args
        else:
            raise ValueError("Cannot integrate with this weight from -Inf to +Inf.")
        outcome = _numerical._qawfe(function, float(bound), float(wvar), integr, extra, float(epsabs),
                                    _operator.index(limlst), limit, _operator.index(maxp1), fused)
        if limit < 1:
            return outcome[0], outcome[1], outcome[3]
        if full_output:
            info = {"neval": outcome[2], "lst": outcome[4], "rslst": _nl.asarray(outcome[5], "float64"),
                    "erlst": _nl.asarray(outcome[6], "float64"), "ierlst": _nl.asarray(outcome[7], "int64")}
            return outcome[0], outcome[1], info, outcome[3]
        return outcome[0], outcome[1], outcome[3]
    if a in [-_math.inf, _math.inf] or b in [-_math.inf, _math.inf]:
        raise ValueError("Cannot integrate with this weight over an infinite interval.")
    if weight.startswith('alg'):
        alpha, beta = _pair(wvar)
        outcome = _numerical._qawse(func, float(a), float(b), float(alpha), float(beta), strdict[weight], args,
                                    float(epsabs), float(epsrel), limit, fused)
    else:
        outcome = _numerical._qawce(func, float(a), float(b), float(wvar), args, float(epsabs), float(epsrel), limit,
                                    fused)
    if limit < 1:
        return outcome[0], outcome[1], outcome[3]
    if full_output:
        return outcome[0], outcome[1], _infodict(outcome, False, limit), outcome[3]
    return outcome[0], outcome[1], outcome[3]


_MESSAGES = {
    80: "A Python error occurred possibly while calling the function.",
    2: "The occurrence of roundoff error is detected, which prevents \n  the requested tolerance from being achieved.  "
       "The error may be \n  underestimated.",
    3: "Extremely bad integrand behavior occurs at some points of the\n  integration interval.",
    4: "The algorithm does not converge.  Roundoff error is detected\n  in the extrapolation table.  It is assumed that "
       "the requested tolerance\n  cannot be achieved, and that the returned result (if full_output = 1) is \n  the "
       "best which can be obtained.",
    5: "The integral is probably divergent, or slowly convergent.",
    6: "The input is invalid.",
    7: "Abnormal termination of the routine.  The estimates for result\n  and error are less reliable.  It is assumed "
       "that the requested accuracy\n  has not been achieved.",
}


def quad(func, a, b, args=(), full_output=0, epsabs=1.49e-8, epsrel=1.49e-8, limit=50, points=None, weight=None,
         wvar=None, wopts=None, maxp1=50, limlst=50, complex_func=False):
    """The definite integral of ``func(x, *args)`` from `a` to `b` (either infinite), as ``scipy.integrate.quad``:
    QUADPACK's 21-point Gauss–Kronrod rule bisected where its error is largest and Wynn's ε-algorithm (``qagse``),
    the 15-point rule on the range mapped onto (0, 1] for an infinite one (``qagie``), the break points `points` taken
    first (``qagpe``). Returns ``(y, abserr)``, with SciPy's ``infodict`` (its arrays Tensors) and message where
    `full_output`; a diagnosis as SciPy's :class:`IntegrationWarning`, invalid input as its ValueError. A complex
    `func` with ``complex_func=True``: its real and imaginary parts integrated apart, `a` > `b` negating both (where
    SciPy 1.18 forgets the sign). A limit that is NaN makes the integral NaN (SciPy 1.18 answers 0 for a NaN `b`). With `weight`: ``'cos'`` or ``'sin'`` of ``wvar · x`` (``qawoe`` over a finite
    interval, its moments reused from `wopts`; ``qawfe`` over a half-line, `limlst` cycles), ``'alg'``,
    ``'alg-loga'``, ``'alg-logb'``, ``'alg-log'`` (``(x − a)^α (b − x)^β`` and their logarithms, ``wvar = (α, β)``:
    ``qawse``) or ``'cauchy'`` (the principal value of ``f(x) / (x − wvar)``: ``qawce``); the zero frequency over a
    half-line from `a` (SciPy's since its #26809; 1.18 started at 0).

    Examples:
        >>> from numerical import integrate
        >>> integrate.quad(lambda x: x * x * x, 0.0, 2.0)
        (4.0, 4.440892098500626e-14)
    """
    if not isinstance(args, tuple):
        args = (args,)
    if a == b:
        if full_output == 0:
            return (0., 0.)
        infodict = {"neval": 0, "last": 0, "alist": _nl.full(limit, _math.nan), "blist": _nl.full(limit, _math.nan),
                    "rlist": _nl.zeros(limit), "elist": _nl.zeros(limit), "iord": _nl.zeros(limit, dtype="int64")}
        if complex_func:
            return (0. + 0.j, 0. + 0.j, {"real": infodict, "imag": infodict})
        return (0., 0., infodict)
    if a != a or b != b:  # min and max may lose a NaN
        a = b = _math.nan
    flip, a, b = b < a, min(a, b), max(a, b)
    if complex_func:
        def imfunc(x, *args):
            return func(x, *args).imag

        def refunc(x, *args):
            return func(x, *args).real

        re_retval = quad(refunc, a, b, args, full_output, epsabs, epsrel, limit, points, weight, wvar, wopts, maxp1,
                         limlst, complex_func=False)
        im_retval = quad(imfunc, a, b, args, full_output, epsabs, epsrel, limit, points, weight, wvar, wopts, maxp1,
                         limlst, complex_func=False)
        integral = re_retval[0] + 1j * im_retval[0]
        retval = (-integral if flip else integral), re_retval[1] + 1j * im_retval[1]
        if full_output:
            retval = retval + ({"real": re_retval[2:], "imag": im_retval[2:]},)
        return retval
    if weight is None:
        retval = _quadpack(func, a, b, args, full_output, epsabs, epsrel, limit, points)
    else:
        if points is not None:
            msg = ("Break points cannot be specified when using weighted integrand.\n"
                   "Continuing, ignoring specified points.")
            _warnings.warn(msg, _integration_warning(), stacklevel=2)
        retval = _weighted(func, a, b, args, full_output, epsabs, epsrel, limlst, limit, maxp1, weight, wvar, wopts)
    if flip:
        retval = (-retval[0],) + retval[1:]
    ier = retval[-1]
    if ier == 0:
        return retval[:-1]
    messages = dict(_MESSAGES)
    messages[1] = (f"The maximum number of subdivisions ({limit}) has been achieved.\n  If increasing the limit yields "
                   f"no improvement it is advised to analyze \n  the integrand in order to determine the difficulties.  "
                   f"If the position of a \n  local difficulty can be determined (singularity, discontinuity) one will "
                   f"\n  probably gain from splitting up the interval and calling the integrator \n  on the subranges.  "
                   f"Perhaps a special-purpose integrator should be used.")
    cycles = weight in ['cos', 'sin'] and (b == _math.inf or a == -_math.inf)
    if cycles:
        messages[1] = ("The maximum number of cycles allowed has been achieved., e.e.\n  of subintervals (a+(k-1)c, "
                       "a+kc) where c = (2*int(abs(omega)+1))\n  *pi/abs(omega), for k = 1, 2, ..., lst.  One can allow "
                       "more cycles by increasing the value of limlst.  Look at info['ierlst'] with full_output=1.")
        messages[4] = ("The extrapolation table constructed for convergence acceleration\n  of the series formed by the "
                       "integral contributions over the cycles, \n  does not converge to within the requested accuracy.  "
                       "Look at \n  info['ierlst'] with full_output=1.")
        messages[7] = ("Bad integrand behavior occurs within one or more of the cycles.\n  Location and type of the "
                       "difficulty involved can be determined from \n  the vector info['ierlist'] obtained with "
                       "full_output=1.")
        explain = {1: "The maximum number of subdivisions (= limit) has been \n  achieved on this cycle.",
                   2: "The occurrence of roundoff error is detected and prevents\n  the tolerance imposed on this cycle "
                      "from being achieved.",
                   3: "Extremely bad integrand behavior occurs at some points of\n  this cycle.",
                   4: "The integral over this cycle does not converge (to within the required accuracy) due to roundoff "
                      "in the extrapolation procedure invoked on this cycle.  It is assumed that the result on this "
                      "interval is the best which can be obtained.",
                   5: "The integral over this cycle is probably divergent or slowly convergent."}
    msg = messages.get(ier)
    if ier in (1, 2, 3, 4, 5, 7):
        if full_output:
            return retval[:-1] + ((msg, explain) if cycles else (msg,))
        _warnings.warn(msg, _integration_warning(), stacklevel=2)
        return retval[:-1]
    # ier 6, the input refused: SciPy's diagnosis of it
    if epsabs <= 0:
        if epsrel < max(50 * _sys.float_info.epsilon, 5e-29):
            msg = "If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon)."
        elif weight in ['sin', 'cos'] and (abs(a) + abs(b) == _math.inf):
            msg = "Sine or cosine weighted integrals with infinite domain must have 'epsabs'>0."
    elif weight is None:
        if points is None:
            msg = "Invalid 'limit' argument. There must be at least one subinterval"
        elif not (min(a, b) <= min(points) <= max(points) <= max(a, b)):
            msg = "All break points in 'points' must lie within the integration limits."
        else:  # the points within the bounds, too many for the limit
            msg = f"Number of break points ({len(points):d}) must be less than subinterval limit ({limit:d})"
    else:
        if maxp1 < 1:
            msg = "Chebyshev moment limit maxp1 must be >=1."
        elif weight in ('cos', 'sin') and abs(a + b) == _math.inf:
            msg = "Cycle limit limlst must be >=3."
        elif weight.startswith('alg'):  # a < b here, the bounds sorted
            if min(wvar) < -1:
                msg = "wvar parameters (alpha, beta) must both be >= -1."
        elif weight == 'cauchy' and wvar in (a, b):
            msg = "Parameter 'wvar' must not equal integration limits 'a' or 'b'."
    raise ValueError(msg)


def dblquad(func, a, b, gfun, hfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """The double integral of ``func(y, x, *args)`` for x from `a` to `b` and y from ``gfun(x)`` to ``hfun(x)`` (each a
    callable or a number), as ``scipy.integrate.dblquad``: :func:`quad` inside :func:`quad`, by :func:`nquad`.

    Examples:
        >>> from numerical import integrate
        >>> integrate.dblquad(lambda y, x: x + y, 0.0, 2.0, 0.0, 1.0)
        (3.0, 3.3306690738754696e-14)
    """
    def temp_ranges(*args):
        return [gfun(args[0]) if callable(gfun) else gfun, hfun(args[0]) if callable(hfun) else hfun]

    return nquad(func, [temp_ranges, [a, b]], args=args, opts={"epsabs": epsabs, "epsrel": epsrel})


def tplquad(func, a, b, gfun, hfun, qfun, rfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """The triple integral of ``func(z, y, x, *args)`` for x from `a` to `b`, y from ``gfun(x)`` to ``hfun(x)`` and z
    from ``qfun(x, y)`` to ``rfun(x, y)``, as ``scipy.integrate.tplquad``: :func:`nquad` over the three.

    Examples:
        >>> from numerical import integrate
        >>> integrate.tplquad(lambda z, y, x: 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0)[0]
        6.0
    """
    def ranges0(*args):
        return [qfun(args[1], args[0]) if callable(qfun) else qfun, rfun(args[1], args[0]) if callable(rfun) else rfun]

    def ranges1(*args):
        return [gfun(args[0]) if callable(gfun) else gfun, hfun(args[0]) if callable(hfun) else hfun]

    return nquad(func, [ranges0, ranges1, [a, b]], args=args, opts={"epsabs": epsabs, "epsrel": epsrel})


def nquad(func, ranges, args=None, opts=None, full_output=False):
    """The integral of ``func(x0, x1, …, *args)`` over the ranges (the first variable's first; each a pair or a callable
    of the outer variables and `args` answering one), as ``scipy.integrate.nquad``: :func:`quad` at each depth with its
    options from `opts` (one dict for all, or one per depth, each a dict or a callable); the largest of the depths'
    error estimates; with `full_output`, the innermost evaluations counted (``neval``).

    Examples:
        >>> from numerical import integrate
        >>> integrate.nquad(lambda x, y: x + y, [[0.0, 1.0], [0.0, 2.0]])[0]
        3.0
    """
    depth = len(ranges)
    ranges = [rng if callable(rng) else _RangeFunc(rng) for rng in ranges]
    if args is None:
        args = ()
    if opts is None:
        opts = [dict([])] * depth
    if isinstance(opts, dict):
        opts = [_OptFunc(opts)] * depth
    else:
        opts = [opt if callable(opt) else _OptFunc(opt) for opt in opts]
    return _NQuad(func, ranges, opts, full_output).integrate(*args)


class _RangeFunc:
    """A fixed range, called with any arguments."""

    def __init__(self, range_):
        self.range_ = range_

    def __call__(self, *args):
        return self.range_


class _OptFunc:
    """Fixed options, called with any arguments."""

    def __init__(self, opt):
        self.opt = opt

    def __call__(self, *args):
        return self.opt


class _NQuad:
    """nquad's recursion: :func:`quad` over the depth's range, the deeper integral as its integrand."""

    def __init__(self, func, ranges, opts, full_output):
        self.abserr = 0
        self.func = func
        self.ranges = ranges
        self.opts = opts
        self.maxdepth = len(ranges)
        self.full_output = full_output
        if self.full_output:
            self.out_dict = {'neval': 0}

    def integrate(self, *args, **kwargs):
        depth = kwargs.pop('depth', 0)
        if kwargs:
            raise ValueError('unexpected kwargs')
        ind = -(depth + 1)
        low, high = self.ranges[ind](*args)
        opt = dict(self.opts[ind](*args))
        if 'points' in opt:
            opt['points'] = [x for x in opt['points'] if low <= x <= high]
        f = self.func if depth + 1 == self.maxdepth else _functools.partial(self.integrate, depth=depth + 1)
        quad_r = quad(f, low, high, args=args, full_output=self.full_output, **opt)
        value = quad_r[0]
        abserr = quad_r[1]
        if self.full_output and depth + 1 == self.maxdepth:
            self.out_dict['neval'] += quad_r[2]['neval']
        self.abserr = max(self.abserr, abserr)
        if depth > 0:
            return value
        if self.full_output:
            return value, self.abserr, self.out_dict
        return value, self.abserr
