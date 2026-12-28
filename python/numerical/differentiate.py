"""Numerical differentiation of a function, as :mod:`scipy.differentiate`: the same names, arguments, results and
refusals.

:func:`derivative` differentiates an elementwise function by finite differences of even order, its step reduced until
two estimates agree; :func:`jacobian` and :func:`hessian` stand on it. The abscissae are SciPy's to the bit. The formula's
weights are the exact rational ones of its abscissae, each rounded once, where SciPy solves a Vandermonde system for
them: up to an order of 8 the derivatives agree to the rounding of the function's differences, and past it SciPy's
central ones keep the system's errors (2e-9 of the derivative at an order of 16, 8e-6 at 20, twice the derivative at
30, each reported converged), which these do not.
"""

import functools as _functools
import math as _math
import numbers as _numbers
import warnings as _warnings

import numerical as _nl


__all__ = ["derivative", "jacobian", "hessian"]

_CONVERGED = 0
_IN_PROGRESS = 1
_ERROR_INCREASED = -1
_NOT_CONVERGED = -2
_NOT_FINITE = -3
_HALTED = -4


class _RichResult(dict):
    """A result whose entries are attributes too, shown one to a line, as SciPy's."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as missing:
            raise AttributeError(name) from missing

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __repr__(self):
        width = max((len(name) for name in self), default=0) + 1
        return "\n".join(f"{name:>{width}}: " + repr(value).replace("\n", "\n" + " " * (width + 2))
                         for name, value in self.items()) or "_RichResult()"

    def __dir__(self):
        return list(self)


def _number(value):
    """`value` as a float, or None where it is not one non-negative real number."""
    if not isinstance(value, _numbers.Real):
        if getattr(value, "shape", None) != ():
            return None
        value = value.item()
        if not isinstance(value, _numbers.Real):
            return None
    return float(value) if value >= 0 else None  # a NaN is not


def _positive_integer(value, name):
    integer = int(value)
    if value != integer or value <= 0:
        raise ValueError(f"`{name}` must be a positive integer.")
    return integer


def _floating(x):
    """`x` as a Tensor of its own floating dtype, or of ``float64`` where it holds integers or booleans."""
    x = _nl.asarray(x)
    return x if _nl.isdtype(x.dtype, ("real floating", "complex floating")) else _nl.asarray(x, dtype="float64")


def _node_weights(nodes):
    """The weights whose sum with a polynomial's values at 0 and at the distinct finite `nodes` is its derivative at 0,
    exact up to the degree ``len(nodes)``, each the double nearest it: the weight at 0, then the nodes'."""
    ratios = [node.as_integer_ratio() for node in nodes]
    scale = max(denominator for _, denominator in ratios)  # powers of two: every node is an integer over it
    points = [numerator * (scale // denominator) for numerator, denominator in ratios]
    at_zero = (0, 1)
    weights = []
    for j, point in enumerate(points):  # the derivative at 0 of Lagrange's polynomial of the point
        others = points[:j] + points[j + 1:]
        numerator = scale * _math.prod(-other for other in others)
        denominator = point * _math.prod(point - other for other in others)
        weights.append(numerator / denominator)
        divisor = _math.gcd(at_zero[1], denominator)
        at_zero = (at_zero[0] * (denominator // divisor) - numerator * (at_zero[1] // divisor),
                   at_zero[1] // divisor * denominator)
    return [at_zero[0] / at_zero[1], *weights]


def _node(ratio, k):
    """``1 / ratio**k``: 0 where the power overflows, infinite where it vanishes."""
    try:
        return 1.0 / _nl._libm("pow", ratio, k)
    except OverflowError:
        return 0.0
    except ZeroDivisionError:
        return _math.inf


@_functools.lru_cache(maxsize=64)
def _derivative_weights(factor, n):
    """The weights of the central formula, at ``-1/factor**(n-1) … -1, 0, 1 … 1/factor**(n-1)``, and of the one-sided
    one, at ``0, 1, 1/d, … 1/d**(2n-1)`` for ``d = sqrt(factor)``, in units of the step. NaN where a node is infinite.
    Raises LinAlgError where two nodes meet, as SciPy's solve does."""
    central = [_node(factor, k) for k in range(n)]
    right = [_node(_math.sqrt(factor), k) for k in range(2 * n)]
    if _math.inf in central + right:
        return (_math.nan,) * (2 * n + 1), (_math.nan,) * (2 * n + 1)
    if len({0.0, *central}) != n + 1 or len({0.0, *right}) != 2 * n + 1:
        raise _nl.linalg.LinAlgError("Singular matrix")
    half = _node_weights(central + [-node for node in central])[1:n + 1]
    return tuple([-weight for weight in reversed(half)] + [0.0] + half), tuple(_node_weights(right))


def derivative(f, x, *, args=(), kwargs=None, tolerances=None, maxiter=10, order=8, initial_step=0.5, step_factor=2.0,
               step_direction=0, preserve_shape=False, callback=None):
    """The derivative of the elementwise real function `f` at each element of `x`, as ``scipy.differentiate.derivative``:
    finite differences of `order` (rounded up to an even one) at steps from `initial_step` down, each iteration dividing
    them by `step_factor` and evaluating `f` at two new points, until the last change of the estimate (`error`) is under
    ``atol + rtol * abs(df)`` (`tolerances`: a dict of either; the smallest normal number and the square root of the
    precision by default).

    `f` takes a Tensor and `args` and `kwargs` broadcast with `x`, and answers as many values; `step_direction` is 0 for
    central differences, positive or negative for steps on that side only. ``preserve_shape=True`` calls `f` with `x`'s
    broadcast shape, or that shape and one axis more, whatever the shape it answers. `callback` is called with the
    current result before the first iteration and after each, and ends them by raising ``StopIteration``.

    The result's attributes, of the broadcast shape: `success`; `status` (0 converged, -1 the error estimate grew, -2
    `maxiter` reached, -3 a value not finite, -4 ended by `callback`, 1 in progress, seen by `callback`); `df`; `error`;
    `nit` and `nfev`, the iterations and the evaluations; `x`.

    Examples:
        >>> import numerical
        >>> from numerical.differentiate import derivative
        >>> res = derivative(numerical.exp, [0.0, 1.0])
        >>> res.success
        numerical.Tensor([True, True], dtype=bool)
        >>> bool(numerical.allclose(res.df, numerical.exp([0.0, 1.0]), rtol=1e-12))
        True
    """
    if not callable(f):
        raise ValueError("`f` must be callable.")
    try:
        args = tuple(args)
    except TypeError:  # one argument, or a tensor of rank 0
        args = (args,)
    tolerances = {} if tolerances is None else tolerances
    atol, rtol = tolerances.get("atol"), tolerances.get("rtol")
    atol, rtol, factor = (None if value is None and optional else _number(value)
                          for value, optional in ((atol, True), (rtol, True), (step_factor, False)))
    if factor is None or (atol is None and tolerances.get("atol") is not None) \
            or (rtol is None and tolerances.get("rtol") is not None):
        raise ValueError("Tolerances and step parameters must be non-negative scalars.")
    maxiter = _positive_integer(maxiter, "maxiter")
    order = _positive_integer(order, "order")
    x, direction, step = _nl.broadcast_arrays(_floating(x), _nl.asarray(step_direction), _nl.asarray(initial_step))
    if preserve_shape not in (True, False):
        raise ValueError("`preserve_shape` must be True or False.")
    if callback is not None and not callable(callback):
        raise ValueError("`callback` must be callable.")

    names = () if kwargs is None else tuple(kwargs)
    positional = len(args)
    x, *args = _nl.broadcast_arrays(x, *args, *(() if kwargs is None else kwargs.values()))

    def evaluate(points, arguments):
        return _nl.asarray(f(points, *arguments[:positional], **dict(zip(names, arguments[positional:]))))

    value = evaluate(x, args)
    shape, reduced = x.shape, ()
    if preserve_shape:
        reduced = (0,) * (len(value.shape) - len(shape))  # the axes f adds, one point of which it is given
        shape = _nl.broadcast_shapes(value.shape, shape)
    if value.shape != shape:
        raise ValueError("When `preserve_shape=False`, the shape of the array returned by `func` must be the same as "
                         "the broadcasted shape of `x` and all other `args`.")
    dtype = _nl.result_type(value, x)
    if not _nl.isdtype(dtype, "real floating"):
        raise ValueError("Abscissae and function output must be real numbers.")
    atol = _nl.finfo(dtype).smallest_normal if atol is None else atol
    rtol = _math.sqrt(_nl.finfo(dtype).eps) if rtol is None else rtol

    def flat(values, kind=dtype):
        return _nl.reshape(_nl.asarray(_nl.broadcast_to(values, shape), dtype=kind), (-1,))

    x, values = flat(x), flat(value)[:, None]  # a row of values for each point, in the order of the weights
    if not preserve_shape:
        args = [_nl.reshape(argument, (-1, 1)) for argument in args]
    else:  # beside points of x's shape and one axis more
        args = [argument[..., None] for argument in args]
    step = flat(step)
    direction = flat(_nl.sign(direction))
    step = _nl.where((step > 0.0) & (direction == direction), step, _nl.nan)  # a NaN of either fails, SciPy's status -3
    central, left = direction == 0.0, direction < 0.0
    has_central, has_sided = bool(_nl.any(central)), not bool(_nl.all(central))
    n = (order + 1) // 2
    size = x.shape[0]
    active = _nl.ones(size, dtype="bool")
    current = {"status": _nl.full(size, _IN_PROGRESS), "df": _nl.full(size, _nl.nan, dtype=dtype),
               "error": _nl.full(size, _nl.nan, dtype=dtype), "nit": _nl.zeros(size, dtype="int64"),
               "nfev": _nl.ones(size, dtype="int64"), "x": x}
    result = current

    def report(status=None):
        """The result so far: each point's at the iteration it stopped, the others' the current one's."""
        entries = {name: _nl.where(active, current[name], result[name]) for name in current}
        if status is not None:
            entries["status"] = _nl.where(active, status, result["status"])
        entries = {"success": entries["status"] == _CONVERGED, **entries}
        return _RichResult({name: _nl.reshape(entry, shape) for name, entry in entries.items()})

    def halts():
        if callback is not None:
            try:
                callback(report())
            except StopIteration:
                return True
        return False

    halted = halts()
    iteration = 0
    while iteration < maxiter and not halted and bool(_nl.any(active)):
        first = iteration == 0
        # the first iteration's `order` steps, then the two that continue them
        spread = step[:, None]
        root = _math.sqrt(factor)
        if first:
            inward = spread / factor ** _nl.arange(n, dtype=dtype)
            two_sided = _nl.concat((-_nl.flip(inward, axis=-1), inward), axis=-1)
            one_sided = spread / root ** _nl.arange(2 * n, dtype=dtype)
        else:
            two_sided = _nl.concat((-spread, spread), axis=-1) / _nl._libm("pow", factor, n - 1)
            one_sided = _nl.concat((spread, spread / root), axis=-1) / _nl._libm("pow", factor, n - 1)
        steps = _nl.where(central[:, None], two_sided, _nl.where(left[:, None], -one_sided, one_sided))
        points = x[:, None] + steps
        added = points.shape[1]

        if preserve_shape:
            found = evaluate(_nl.reshape(points, (*shape, added))[reduced], args)
            found = _nl.reshape(_nl.asarray(found, dtype=dtype), points.shape)
        elif bool(_nl.all(active)):
            found = _nl.asarray(evaluate(points, args), dtype=dtype)
        else:  # the points in progress only, each row then back at its place
            found = _nl.asarray(evaluate(points[active], [argument[active] for argument in args]), dtype=dtype)
            found = found[_nl.maximum(_nl.cumulative_sum(_nl.asarray(active, dtype="int64")) - 1, 0)]

        half = added // 2
        around = _nl.concat((found[:, :half], values, found[:, half:]), axis=-1)
        after = _nl.concat((values, found), axis=-1)
        middle = around.shape[1] // 2
        central_weights, right_weights = _derivative_weights(factor, n)
        estimate = _nl.zeros(size, dtype=dtype)
        if has_sided:
            used = after if first else _nl.concat((after[:, :1], after[:, -2 * n:]), axis=-1)
            estimate = _nl.matmul(used, _nl.asarray(right_weights, dtype=dtype)) / step
            estimate = _nl.where(left, -estimate, estimate)
        if has_central:
            used = around if first else _nl.concat((around[:, :n], around[:, middle:middle + 1], around[:, -n:]), axis=-1)
            estimate = _nl.where(central, _nl.matmul(used, _nl.asarray(central_weights, dtype=dtype)) / step, estimate)
        values = _nl.where(central[:, None], around, after)
        step = step / factor
        iteration += 1

        error = _nl.abs(estimate - current["df"])
        converged = error < atol + rtol * _nl.abs(estimate)
        broken = ~(converged | (_nl.isfinite(x) & _nl.isfinite(estimate)))
        grown = (error > current["error"] * 10) & ~(converged | broken)
        status = _nl.where(converged, _CONVERGED, _nl.where(broken, _NOT_FINITE,
                                                            _nl.where(grown, _ERROR_INCREASED, _IN_PROGRESS)))
        current = {"status": status, "df": _nl.where(broken, _nl.nan, estimate), "error": error,
                   "nit": _nl.full(size, iteration), "nfev": current["nfev"] + added, "x": x}
        result = {name: _nl.where(active, current[name], result[name]) for name in current}
        active = active & (status == _IN_PROGRESS)
        halted = halts()
    return report(_HALTED if halted else _NOT_CONVERGED)


def jacobian(f, x, *, tolerances=None, maxiter=10, order=8, initial_step=0.5, step_factor=2.0, step_direction=0):
    """The Jacobian of the function `f` from ℝᵐ to ℝⁿ at `x`, as ``scipy.differentiate.jacobian``: `df` of shape
    ``(n, m)`` for an `x` of shape ``(m,)``, ``(n, m, k)`` for the `k` points of one of shape ``(m, k)``, by
    :func:`derivative` along each coordinate, with its options.

    `f` takes a Tensor of shape ``(m, ...)`` and answers one of shape ``(n, ...)`` (or a sequence of `n` of them), or of
    shape ``(...)`` for the gradient of a real function. The result is :func:`derivative`'s without `x`.

    Examples:
        >>> import numerical
        >>> from numerical.differentiate import jacobian
        >>> res = jacobian(lambda x: [x[0] * x[1], x[1] ** 2], [2.0, 3.0])
        >>> numerical.round(res.df, 10)
        numerical.Tensor([[3.0, 2.0],
                          [0.0, 6.0]], dtype=float64)
    """
    origin = _floating(x)
    if len(origin.shape) < 1:
        raise ValueError("Argument `x` must be at least 1-D.")
    m = origin.shape[0]

    def along_coordinates(moved):
        """`f` at `origin` with the coordinate j of each point j replaced by `moved`'s."""
        extra = len(moved.shape) - len(origin.shape)  # the axis of the abscissae
        still = origin[(slice(None), None) + (slice(None),) * (len(origin.shape) - 1) + (None,) * extra]
        diagonal = _nl.reshape(_nl.eye(m, dtype="bool"), (m, m) + (1,) * (len(moved.shape) - 1))
        return f(_nl.where(diagonal, moved[:, None], still))

    res = derivative(along_coordinates, origin, tolerances=tolerances, maxiter=maxiter, order=order,
                     initial_step=initial_step, step_factor=step_factor, preserve_shape=True,
                     step_direction=step_direction)
    del res.x  # broadcast to the Jacobian's shape, it says nothing
    return res


def hessian(f, x, *, tolerances=None, maxiter=10, order=8, initial_step=0.5, step_factor=2.0):
    """The Hessian of the real function `f` of ℝᵐ at `x`, as ``scipy.differentiate.hessian``: `ddf` of shape ``(m, m)``
    for an `x` of shape ``(m,)``, ``(m, m, k)`` for the `k` points of one of shape ``(m, k)``, the :func:`jacobian` of the
    :func:`jacobian`, the inner one held to an `rtol` a hundred times smaller.

    `f` takes a Tensor of shape ``(m, ...)`` and answers one of shape ``(...)``. The result's attributes: `success`,
    `status`, `ddf`, `error` and `nfev`. A ``RuntimeWarning`` says that an `rtol` under a hundred times the precision is
    raised to that for the inner Jacobian.

    Examples:
        >>> import numerical
        >>> from numerical.differentiate import hessian
        >>> res = hessian(lambda x: x[0] ** 2 * x[1], [1.0, 2.0])
        >>> bool(numerical.allclose(res.ddf, [[4.0, 2.0], [2.0, 0.0]], atol=1e-10))
        True
    """
    options = {"maxiter": maxiter, "order": order, "initial_step": initial_step, "step_factor": step_factor}
    tolerances = {} if tolerances is None else tolerances
    atol, rtol = tolerances.get("atol"), tolerances.get("rtol")
    origin = _floating(x)
    precision = _nl.finfo(origin.dtype).eps
    rtol = _math.sqrt(precision) if rtol is None else rtol
    least = precision * 100
    if 0 < rtol < least:
        _warnings.warn(f"The specified `{rtol=}`, but error estimates are likely to be unreliable when `rtol < {least}`.",
                       RuntimeWarning, stacklevel=2)
        rtol = least
    evaluations = []

    def gradient(points):
        inner = jacobian(f, points, tolerances={"rtol": rtol / 100, "atol": atol}, **options)
        evaluations.append(_nl.sum(inner.nfev, axis=-1) if evaluations else inner.nfev)
        return inner.df

    res = jacobian(gradient, origin, tolerances=tolerances, **options)
    totals = _nl.cumulative_sum(_nl.stack(evaluations), axis=0)
    res.nfev = _nl.take_along_axis(totals, res.nit[None], axis=0)[0]
    entries = {"ddf" if name == "df" else name: value for name, value in res.items() if name != "nit"}
    return _RichResult(entries)
