"""Interpolation, as :mod:`scipy.interpolate`: piecewise polynomials (:class:`PPoly`) and the cubic interpolants built
on them, with SciPy's names, arguments and results.

A piecewise polynomial is evaluated, differentiated, integrated as SciPy's ``_ppoly`` does it, to the bit: each
interval's local power basis summed term by term, each real term added as one multiply-add where SciPy's build for
this platform contracts it (its arm64 wheels), as a product and a sum elsewhere. The points are split among the
threads; each point's value is its own, on any number of them.
"""

import operator as _operator
import sys as _sys

import numerical as _root

from numerical import _numerical, Tensor, asarray

__all__ = ["PPoly", "CubicHermiteSpline", "CubicSpline", "PchipInterpolator", "pchip_interpolate",
           "Akima1DInterpolator"]

_EXTRAPOLATE = {False: 0, True: 1, "periodic": 2}

_scipy_ppoly_fused = None


def _fuses():
    """Whether SciPy's piecewise polynomials add each real term as one multiply-add: as SciPy computes them beside this
    process, else as its wheels for this platform do (their arm64 compilers contract ``res + c · z · factor``, clang on
    macOS and GCC on Linux; the x86-64 ones have no multiply-add to contract it to)."""
    global _scipy_ppoly_fused
    if _scipy_ppoly_fused is None:
        scipy_ppoly = getattr(_sys.modules.get("scipy.interpolate"), "PPoly", None)
        if scipy_ppoly is None:  # not there, or still being imported by another thread
            return _sys.platform in ("darwin", "linux") and _root._platform_machine() in ("arm64", "aarch64")
        # a cubic's derivative whose terms, each a product and a sum, differ from their fused rounding (by its last bit)
        c = [[-0.12853466294403426], [1.3664634705496859], [-0.6651946734866135], [0.3515100700930197]]
        rounded = float.fromhex("0x1.e9eab119db6bcp-1")
        _scipy_ppoly_fused = float(scipy_ppoly(c, [0.0, 1.0])(0.6538466003331285, 1)) != rounded
    return _scipy_ppoly_fused


def _coefficients(build, *args):
    """`build(*args)`, the interpolant's coefficients, its refusal (derivatives that overflow, as SciPy refuses them) a
    ValueError."""
    try:
        return build(*args)
    except _root.error as refused:
        raise ValueError(*refused.args) from None


def _extrapolation(extrapolate):
    """SciPy's `extrapolate`, None not taken: 'periodic', else its truth."""
    return extrapolate if isinstance(extrapolate, str) and extrapolate == "periodic" else bool(extrapolate)


def _order(nu):
    """An order of derivative, as an integer."""
    return _operator.index(nu)


class PPoly:
    """A piecewise polynomial in the local power basis, as ``scipy.interpolate.PPoly``: between ``x[i]`` and
    ``x[i + 1]``, ``sum(c[m, i] * (xp - x[i]) ** (k - m) for m in range(k + 1))``, `k` its degree.

    Args:
        c: The coefficients, ``(k + 1, m, ...)``: degree `k`, `m` intervals, highest degree first; float64 or
            complex128 (other dtypes converted).
        x: The ``m + 1`` breakpoints, increasing or decreasing.
        extrapolate: True (the default) to extend the end intervals' polynomials past the breakpoints, False for NaN
            there, ``'periodic'`` to repeat the breakpoints' span.
        axis: The interpolation axis of the values: the axes of `c` past the first two go there in the result.

    Raises:
        ValueError: if `c` has fewer than 2 axes or none along the first, `x` is not 1-D, has fewer than 2 points or
            not one more than the intervals, or neither rises nor falls throughout; or `axis` is out of range.

    Examples:
        >>> import numerical
        >>> from numerical.interpolate import PPoly
        >>> p = PPoly([[1.0, 2.0], [0.0, 1.0]], [0.0, 1.0, 2.0])
        >>> p([0.5, 1.5]).tolist()
        [0.5, 2.0]
        >>> p.integrate(0.0, 2.0).tolist()
        2.5
    """

    def __init__(self, c, x, extrapolate=None, axis=0):
        c = c if isinstance(c, Tensor) else asarray(c)
        x = asarray(x, "float64")
        self.extrapolate = True if extrapolate is None else _extrapolation(extrapolate)
        if c.ndim < 2:
            raise ValueError("Coefficients array must be at least 2-dimensional.")
        axis = _operator.index(axis)
        if not 0 <= axis < c.ndim - 1:
            raise ValueError(f"axis={axis} must be between 0 and {c.ndim - 1}")
        self.axis = axis
        if axis != 0:
            c = _root.moveaxis(c, axis + 1, 0)
            c = _root.moveaxis(c, axis + 1, 0)
        if x.ndim != 1:
            raise ValueError("x must be 1-dimensional")
        if x.size < 2:
            raise ValueError("at least 2 breakpoints are needed")
        if c.shape[0] == 0:
            raise ValueError("polynomial must be at least of order 0")
        if c.shape[1] != x.size - 1:
            raise ValueError("number of coefficients != len(x)-1")
        steps = _root.diff(x)
        if not (bool(_root.all(steps >= 0)) or bool(_root.all(steps <= 0))):
            raise ValueError("`x` must be strictly increasing or decreasing.")
        self.c = asarray(c, "complex128" if c.dtype.startswith("complex") else "float64")
        self.x = x

    @classmethod
    def construct_fast(cls, c, x, extrapolate=None, axis=0):
        """The piecewise polynomial of `c` and `x` as they are, unchecked, as SciPy's: `c` float64 or complex128,
        ``(k, m, ...)`` with its interpolation axes first, `x` float64."""
        self = object.__new__(cls)
        self.c = c
        self.x = x
        self.axis = axis
        self.extrapolate = True if extrapolate is None else extrapolate
        return self

    def __call__(self, x, nu=0, extrapolate=None):
        """The `nu`-th derivative at the points `x`, each interval's polynomial differentiated alone (intervals closed
        on the left, the last also on the right), as SciPy's: of the shape of `c` with its first two axes replaced by
        `x`'s, at `axis`. A NaN point, or one past the breakpoints without extrapolation, is NaN.

        Raises:
            ValueError: if `nu` is negative.
        """
        nu = _order(nu)
        if nu < 0:
            raise ValueError("Order of derivative cannot be negative")
        extrapolate = self.extrapolate if extrapolate is None else _extrapolation(extrapolate)
        points = asarray(x if isinstance(x, Tensor) else asarray(x), "float64")
        out = _numerical._ppoly_call(self.c, self.x, points, nu, _EXTRAPOLATE[extrapolate], _fuses())
        if self.axis != 0:
            ndim = points.ndim
            order = list(range(out.ndim))
            out = _root.transpose(out, order[ndim:ndim + self.axis] + order[:ndim] + order[ndim + self.axis:])
        return out

    def derivative(self, nu=1):
        """The piecewise polynomial of the `nu`-th derivative (the antiderivative for a negative `nu`), as SciPy's: the
        coefficients of degree below `nu` dropped, the others times the falling factorial of their degree."""
        c = _numerical._ppoly_derivative(self.c, self.x, _order(nu), _fuses())
        extrapolate = self.extrapolate if _order(nu) >= 0 or self.extrapolate != "periodic" else False
        return type(self).construct_fast(c, self.x, extrapolate, self.axis)

    def antiderivative(self, nu=1):
        """The piecewise polynomial of the `nu`-th antiderivative (the derivative for a negative `nu`), as SciPy's:
        continuous with its derivatives below `nu`, zero at the first breakpoint; a periodic polynomial's does not
        extrapolate."""
        return self.derivative(-_order(nu))

    def integrate(self, a, b, extrapolate=None):
        """The definite integral from `a` to `b` (negative for ``b < a``), as SciPy's: of the shape of `c` past its
        first two axes; NaN past the breakpoints without extrapolation; a periodic polynomial's taken over whole
        periods and the rest.

        Raises:
            ValueError: if `a` or `b` is a NaN.
        """
        extrapolate = self.extrapolate if extrapolate is None else _extrapolation(extrapolate)
        a, b = float(a), float(b)
        if a != a or b != b:
            raise ValueError("Integral bounds not in order")
        return _numerical._ppoly_integrate(self.c, self.x, a, b, _EXTRAPOLATE[extrapolate], _fuses())


def _prepare_input(x, y, axis, dydx=None):
    """SciPy's ``prepare_input``: `x` float64, `y` (and `dydx`) float64 or complex128, the interpolation axis moved
    first; the shapes, finiteness and increase of `x` checked, as SciPy refuses them."""
    x = x if isinstance(x, Tensor) else asarray(x)
    y = y if isinstance(y, Tensor) else asarray(y)
    if x.dtype.startswith("complex"):
        raise ValueError("`x` must contain real values.")
    x = asarray(x, "float64")
    dtype = "complex128" if y.dtype.startswith("complex") else "float64"
    if dydx is not None:
        dydx = dydx if isinstance(dydx, Tensor) else asarray(dydx)
        if y.shape != dydx.shape:
            raise ValueError("The shapes of `y` and `dydx` must be identical.")
        if dydx.dtype.startswith("complex"):
            dtype = "complex128"
        dydx = asarray(dydx, dtype)
    y = asarray(y, dtype)
    if y.ndim == 0:
        raise ValueError("`y` must have at least one dimension.")  # SciPy's `axis % y.ndim` divides by zero
    axis = _operator.index(axis) % y.ndim
    if x.ndim != 1:
        raise ValueError("`x` must be 1-dimensional.")
    if x.shape[0] < 2:
        raise ValueError("`x` must contain at least 2 elements.")
    if x.shape[0] != y.shape[axis]:
        raise ValueError(f"The length of `y` along `axis`={axis} doesn't match the length of `x`")
    if not bool(_root.all(_root.isfinite(x))):
        raise ValueError("`x` must contain only finite values.")
    if not bool(_root.all(_root.isfinite(y))):
        raise ValueError("`y` must contain only finite values.")
    if dydx is not None and not bool(_root.all(_root.isfinite(dydx))):
        raise ValueError("`dydx` must contain only finite values.")
    if bool(_root.any(_root.diff(x) <= 0)):
        raise ValueError("`x` must be strictly increasing sequence.")
    y = _root.moveaxis(y, axis, 0)
    if dydx is not None:
        dydx = _root.moveaxis(dydx, axis, 0)
    return x, y, axis, dydx


class CubicHermiteSpline(PPoly):
    """The piecewise cubic through the values `y` with the derivatives `dydx` at the points `x`, as
    ``scipy.interpolate.CubicHermiteSpline``: continuously differentiable, each interval's cubic from its ends' values
    and derivatives.

    Args:
        x: The points, finite and strictly increasing, 2 or more.
        y: The values, of `x`'s length along `axis`.
        dydx: The derivatives, of `y`'s shape.
        axis: The axis of `y` along `x`.
        extrapolate: As :class:`PPoly`'s.

    Raises:
        ValueError: as SciPy's: `x` complex, not 1-D, shorter than 2, not finite or not strictly increasing; `y` or
            `dydx` not finite, of another length along `axis`, or of other shapes.
    """

    def __init__(self, x, y, dydx, axis=0, extrapolate=None):
        x, y, axis, dydx = _prepare_input(x, y, axis, dydx)
        self._build(_coefficients(_numerical._cubic_hermite, x, y, dydx), x, True if extrapolate is None else extrapolate, axis)

    def _build(self, c, x, extrapolate, axis):
        """The piecewise polynomial of the coefficients `c` (their interpolation axes first) over `x`."""
        self.c = c
        self.x = x
        self.extrapolate = _extrapolation(extrapolate)
        self.axis = axis


class PchipInterpolator(CubicHermiteSpline):
    """The monotone piecewise cubic through the real values `y` at the points `x`, as
    ``scipy.interpolate.PchipInterpolator`` (Fritsch and Butland's derivatives): no overshoot where the data are
    monotone; a derivative zero where the slopes on either side differ in sign.

    Args:
        x: The points, finite and strictly increasing, 2 or more.
        y: The real values, of `x`'s length along `axis`.
        axis: The axis of `y` along `x`.
        extrapolate: As :class:`PPoly`'s.

    Raises:
        ValueError: as :class:`CubicHermiteSpline`, or for complex `y`.
    """

    def __init__(self, x, y, axis=0, extrapolate=None):
        x, y, axis, _ = _prepare_input(x, y, axis)
        if y.dtype.startswith("complex"):
            raise ValueError("`PchipInterpolator` only works with real values for `y`. If you are trying to use the "
                             "real components of the passed array, use `np.real` on the array before passing to "
                             "`PchipInterpolator`.")
        self._build(_coefficients(_numerical._pchip, x, y), x, True if extrapolate is None else extrapolate, axis)


def pchip_interpolate(xi, yi, x, der=0, axis=0):
    """:class:`PchipInterpolator` of `xi` and `yi` at `x`, as ``scipy.interpolate.pchip_interpolate``: its `der`-th
    derivative, or a list of them for a sequence `der`."""
    p = PchipInterpolator(xi, yi, axis=axis)
    if isinstance(der, (list, tuple)) or (isinstance(der, Tensor) and der.ndim > 0):
        return [p.derivative(nu)(x) for nu in (der.tolist() if isinstance(der, Tensor) else der)]
    return p(x) if der == 0 else p.derivative(der)(x)


class Akima1DInterpolator(CubicHermiteSpline):
    """Akima's piecewise cubic through the real values `y` at the points `x`, as
    ``scipy.interpolate.Akima1DInterpolator``: each derivative from the slopes nearby, weighted to follow the data's
    local trend without overshoot; ``method='makima'`` weights by the slopes' sums too (modified Akima).

    Args:
        x: The points, finite and strictly increasing, 2 or more.
        y: The real values, of `x`'s length along `axis`.
        axis: The axis of `y` along `x`.
        method: ``'akima'`` or ``'makima'``.
        extrapolate: As :class:`PPoly`'s; False by default, as SciPy's.

    Raises:
        NotImplementedError: for another `method`.
        ValueError: as :class:`CubicHermiteSpline`, or for complex `y`.
    """

    def __init__(self, x, y, axis=0, *, method="akima", extrapolate=None):
        if method not in {"akima", "makima"}:
            raise NotImplementedError(f"`method`={method} is unsupported.")
        x, y, axis, _ = _prepare_input(x, y, axis)
        if y.dtype.startswith("complex"):
            raise ValueError("`Akima1DInterpolator` only works with real values for `y`. If you are trying to use the "
                             "real components of the passed array, use `np.real` on the array before passing to "
                             "`Akima1DInterpolator`.")
        self._build(_coefficients(_numerical._akima, x, y, method == "makima"), x, False if extrapolate is None else extrapolate, axis)

    def extend(self, c, x, right=True):
        """Refused, as SciPy refuses it."""
        raise NotImplementedError("Extending a 1-D Akima interpolator is not yet implemented")


_SPLINE_ENDS = {"not-a-knot": 0, "periodic": 1}


class CubicSpline(CubicHermiteSpline):
    """The cubic spline through the values `y` at the points `x`, twice continuously differentiable, as
    ``scipy.interpolate.CubicSpline``: its derivatives at the points by SciPy's tridiagonal system (LAPACK's ``gtsv``,
    as SciPy's ``solve_banded``), to the bit.

    Args:
        x: The points, finite and strictly increasing, 2 or more.
        y: The values, of `x`'s length along `axis`.
        axis: The axis of `y` along `x`.
        bc_type: ``'not-a-knot'`` (the default), ``'periodic'`` (`y`'s ends equal), ``'clamped'`` (first derivative
            zero), ``'natural'`` (second derivative zero), or a pair of conditions for the start and the end, each one
            of those names but ``'periodic'`` or ``(order, value)``: the first or second derivative, `value` of `y`'s
            shape without `axis`.
        extrapolate: As :class:`PPoly`'s; ``'periodic'`` by default for a periodic spline, else True.

    Raises:
        ValueError: as :class:`CubicHermiteSpline`, or for a condition SciPy refuses.
    """

    def __init__(self, x, y, axis=0, bc_type="not-a-knot", extrapolate=None):
        x, y, axis, _ = _prepare_input(x, y, axis)
        ends, y = self._validate_bc(bc_type, y, tuple(y.shape[1:]), axis)
        if extrapolate is None:
            extrapolate = "periodic" if ends[0][0] == 1 else True
        columns = 1
        for extent in y.shape[1:]:
            columns *= extent
        values = [asarray(v, y.dtype).reshape((columns,)) if v is not None else _root.zeros((columns,), y.dtype)
                  for _, v in ends]
        c = _coefficients(_numerical._cubic_spline, x, y, ends[0][0], values[0], ends[1][0], values[1])
        self._build(c, x, extrapolate, axis)

    @staticmethod
    def _validate_bc(bc_type, y, expected_deriv_shape, axis):
        """SciPy's ``_validate_bc``: the two ends' conditions as (code, value or None), and `y`, made complex for a
        complex derivative."""
        if isinstance(bc_type, str):
            if bc_type == "periodic":
                if not bool(_root.allclose(y[0], y[-1], rtol=1e-15, atol=1e-15)):
                    raise ValueError(f"The first and last `y` point along axis {axis} must be identical (within machine "
                                     "precision) when bc_type='periodic'.")
            bc_type = (bc_type, bc_type)
        else:
            if len(bc_type) != 2:
                raise ValueError("`bc_type` must contain 2 elements to specify start and end conditions.")
            if "periodic" in [bc for bc in bc_type if isinstance(bc, str)]:
                raise ValueError("'periodic' `bc_type` is defined for both curve ends and cannot be used with other "
                                 "boundary conditions.")
        validated = []
        for bc in bc_type:
            if isinstance(bc, str):
                if bc == "clamped":
                    validated.append((2, None))
                elif bc == "natural":
                    validated.append((3, None))
                elif bc in _SPLINE_ENDS:
                    validated.append((_SPLINE_ENDS[bc], None))
                else:
                    raise ValueError(f"bc_type={bc} is not allowed.")
            else:
                try:
                    deriv_order, deriv_value = bc
                except Exception as e:
                    raise ValueError("A specified derivative value must be given in the form (order, value).") from e
                if deriv_order not in [1, 2]:
                    raise ValueError("The specified derivative order must be 1 or 2.")
                deriv_value = deriv_value if isinstance(deriv_value, Tensor) else asarray(deriv_value)
                if tuple(deriv_value.shape) != expected_deriv_shape:
                    raise ValueError(f"`deriv_value` shape {tuple(deriv_value.shape)} is not the expected one "
                                     f"{expected_deriv_shape}.")
                if deriv_value.dtype.startswith("complex"):
                    y = asarray(y, "complex128")
                validated.append((deriv_order + 1, deriv_value))
        return validated, y
