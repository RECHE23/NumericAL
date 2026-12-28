"""Interpolation, as :mod:`scipy.interpolate`: piecewise polynomials (:class:`PPoly`), the cubic interpolants built on
them, and splines of any degree in the B-spline basis (:class:`BSpline`), through points, nearest them or smoothing them,
with SciPy's names, arguments and results.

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
           "Akima1DInterpolator", "BSpline", "make_interp_spline", "make_lsq_spline", "make_smoothing_spline"]

_EXTRAPOLATE = {False: 0, True: 1, "periodic": 2}

_scipy_ppoly_fused = None


def _fuses():
    """Whether SciPy's piecewise polynomials add each real term as one multiply-add: as SciPy computes them beside this
    process, else as its wheels for this platform do (their arm64 compilers contract ``res + c · z · factor``, clang on
    macOS and GCC on Linux; the x86-64 ones have no multiply-add to contract it to)."""
    global _scipy_ppoly_fused
    if _root.reproducible():
        return False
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


def _solved(build, *args):
    """`build(*args)`, a spline's coefficients, a system without an answer a :class:`numerical.LinAlgError`."""
    try:
        return build(*args)
    except _root.error as refused:
        raise _root.LinAlgError(*refused.args) from None


def _extrapolation(extrapolate):
    """SciPy's `extrapolate`, None not taken: 'periodic', else its truth."""
    return extrapolate if isinstance(extrapolate, str) and extrapolate == "periodic" else bool(extrapolate)


def _order(nu):
    """An order of derivative, as an integer."""
    return _operator.index(nu)


class _Curve:
    """What a piecewise polynomial and a spline share: their C++ form, checked and copied once, at the first call."""

    _prepared = None

    def _held(self, make, first, second, *rest):
        """``make(first, second, *rest)``, that of the last call where the two Tensors are the same objects and the rest is equal."""
        held = self._prepared
        if held is None or held[0] is not first or held[1] is not second or held[2] != rest:
            self._prepared = held = first, second, rest, make(first, second, *rest)
        return held[3]

    def __getstate__(self):
        return {name: value for name, value in self.__dict__.items() if name != "_prepared"}  # not for a copy or a pickle


class PPoly(_Curve):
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

    @classmethod
    def from_spline(cls, tck, extrapolate=None):
        """The piecewise polynomial of a spline over all its knots, as SciPy's: `tck` a :class:`BSpline`, whose
        `extrapolate` is kept by default, or its knots, coefficients and degree; coefficients of any trailing axes."""
        if not isinstance(tck, BSpline):
            tck = BSpline(*tck)
        elif extrapolate is None:
            extrapolate = tck.extrapolate
        c = _numerical._bspline_piecewise(tck.t, tck.c, tck.k, _fuses())
        return cls.construct_fast(c, tck.t, extrapolate, tck.axis)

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
        out = _numerical._curve_call(self._held(_numerical._ppoly, self.c, self.x, _fuses()), points, nu, _EXTRAPOLATE[extrapolate])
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
        return _numerical._curve_integrate(self._held(_numerical._ppoly, self.c, self.x, _fuses()), a, b, _EXTRAPOLATE[extrapolate])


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
                validated.append((int(deriv_order) + 1, deriv_value))
        return validated, y


def _spline_axis(axis, ndim):
    """`axis` counted from 0, refused out of an array's `ndim`."""
    given = _operator.index(axis)
    if not -ndim <= given < ndim:
        raise _root.AxisError(f"axis {given} is out of bounds for array of dimension {ndim}")
    return given % ndim


def _doubles(x, check_finite=False):
    """`x` as SciPy's ``_as_float_array``: float64, or complex128 for a complex one."""
    x = x if isinstance(x, Tensor) else asarray(x)
    x = asarray(x, "complex128" if x.dtype.startswith("complex") else "float64")
    if check_finite and not bool(_root.all(_root.isfinite(x))):
        raise ValueError("Array must not contain infs or nans.")
    return x


class BSpline(_Curve):
    """A spline in the B-spline basis, as ``scipy.interpolate.BSpline``: ``sum(c[j] * B[j](x) for j in range(n))``, the
    ``B[j]`` the B-splines of degree `k` over the knots `t`, ``n = len(t) - k - 1``, on the base interval
    ``t[k] .. t[n]``.

    Args:
        t: The knots, finite and sorted, ``2 * k + 2`` or more.
        c: The coefficients, `n` or more of them along `axis`; float64 or complex128 (other dtypes converted).
        k: The degree.
        extrapolate: True (the default) to extend the first and last polynomials past the base interval, False for NaN
            there, ``'periodic'`` to repeat the base interval.
        axis: The interpolation axis of `c`; the values' axes at a point go there in the result.

    Raises:
        ValueError: as SciPy's: a negative degree; knots not 1-D, too few, not sorted, not finite, or all alike within;
            too few coefficients.

    Examples:
        >>> from numerical.interpolate import BSpline
        >>> s = BSpline([0, 0, 0, 1, 2, 2, 2], [1.0, 2.0, 0.0, 4.0], 2)
        >>> s([0.0, 0.5, 2.0]).tolist()
        [1.0, 1.5, 4.0]
        >>> s.derivative()(0.5).tolist()
        0.0
        >>> round(s.integrate(0, 2).item(), 12)
        3.0
    """

    def __init__(self, t, c, k, extrapolate=True, axis=0):
        self.k = _operator.index(k)
        c = c if isinstance(c, Tensor) else asarray(c)
        t = asarray(t if isinstance(t, Tensor) else asarray(t), "float64")
        self.extrapolate = _extrapolation(extrapolate)
        self.axis = _spline_axis(axis, c.ndim)
        if self.axis != 0:
            c = _root.moveaxis(c, self.axis, 0)
        k = self.k
        if k < 0:
            raise ValueError("Spline order cannot be negative.")
        if t.ndim != 1:
            raise ValueError("Knot vector must be one-dimensional.")
        n = t.size - k - 1
        if n < k + 1:
            raise ValueError(f"Need at least {2 * k + 2} knots for degree {k}")
        if bool(_root.any(_root.diff(t) < 0)):
            raise ValueError("Knots must be in a non-decreasing order.")
        if bool(t[k] == t[n]):
            raise ValueError("Need at least two internal knots.")
        if not bool(_root.all(_root.isfinite(t))):
            raise ValueError("Knots should not have nans or infs.")
        if c.shape[0] < n:
            raise ValueError("Knots, coefficients and degree are inconsistent.")
        self.t = t
        self.c = _doubles(c)

    @classmethod
    def construct_fast(cls, t, c, k, extrapolate=True, axis=0):
        """The spline of `t`, `c` and `k` as they are, unchecked, as SciPy's: `t` float64, `c` float64 or complex128 with
        its interpolation axis first."""
        self = object.__new__(cls)
        self.t, self.c, self.k = t, c, k
        self.extrapolate, self.axis = extrapolate, axis
        return self

    @property
    def tck(self):
        """The knots, the coefficients and the degree."""
        return self.t, self.c, self.k

    @classmethod
    def basis_element(cls, t, extrapolate=True):
        """The B-spline whose knots are `t`, of degree ``len(t) - 2``, as SciPy's: `t` followed and preceded by the knots
        a spline of that degree needs.

        Raises:
            ValueError: for fewer than 2 knots.
        """
        t = asarray(t if isinstance(t, Tensor) else asarray(t), "float64")
        k = t.size - 2
        if k < 0:
            raise ValueError("BSpline.basis_element requires at least 2 knots")
        inner = t.tolist()
        knots = [inner[0] - 1.0] * k + inner + [inner[-1] + 1.0] * k
        c = [0.0] * len(knots)
        c[k] = 1.0
        return cls.construct_fast(asarray(knots), asarray(c), k, _extrapolation(extrapolate))

    @classmethod
    def design_matrix(cls, x, t, k, extrapolate=False):
        """The matrix whose row `i` holds the B-splines of the knots `t` at ``x[i]``, as SciPy's, a
        :class:`numerical.sparse.csr_array`: times the coefficients, the spline at `x`.

        Raises:
            ValueError: for a negative degree, knots not sorted or fewer than ``2 * k + 2``, values not finite, or a point
                out of the base interval where `extrapolate` is False.
        """
        from numerical.sparse import csr_array
        x, t = _doubles(x, True), _doubles(t, True)
        k = _operator.index(k)
        if k < 0:
            raise ValueError("Spline order cannot be negative.")
        if t.ndim != 1 or bool(_root.any(_root.diff(t) < 0)):
            raise ValueError(f"Expect t to be a 1-D sorted array_like, but got t={t}.")
        if t.size < 2 * k + 2:
            raise ValueError(f"Length t is not enough for k={k}.")
        n = t.size - k - 1
        extrapolate = _extrapolation(extrapolate)
        first, last = t[k].item(), t[n].item()
        if extrapolate == "periodic":
            x = first + (x - first) % (last - first)
        elif not extrapolate and x.size and (_root.min(x).item() < first or _root.max(x).item() > last):
            raise ValueError(f"Out of bounds w/ x = {x}.")
        data = _numerical._bspline_basis(t, k, x, True, _fuses())
        offsets = _root.searchsorted(t[k + 1:n], x, side="right")
        if k > 0:  # the last interval of the base that is not empty
            offsets = _root.minimum(offsets, _root.searchsorted(t[k:n], last, side="left").item() - 1)
        indices = (offsets[:, None] + _root.arange(k + 1)).reshape(-1)
        return csr_array._canonical(_root.arange(x.size + 1) * (k + 1), indices, data.reshape(-1), (x.size, n))

    def __call__(self, x, nu=0, extrapolate=None):
        """The `nu`-th derivative at the points `x` (intervals closed on the left, the last also on the right), as SciPy's:
        of the shape of `c` with its interpolation axis replaced by `x`'s. A NaN point, or one past the base interval
        without extrapolation, is NaN.

        Raises:
            NotImplementedError: if `nu` is negative.
        """
        nu = _order(nu)
        if nu < 0:
            raise NotImplementedError(f"Cannot do derivative order nu= {nu}")
        extrapolate = self.extrapolate if extrapolate is None else _extrapolation(extrapolate)
        points = asarray(x if isinstance(x, Tensor) else asarray(x), "float64")
        out = _numerical._curve_call(self._held(_numerical._bspline, self.t, self.c, self.k, _fuses()), points, nu, _EXTRAPOLATE[extrapolate])
        if self.axis != 0:
            ndim = points.ndim
            order = list(range(out.ndim))
            out = _root.transpose(out, order[ndim:ndim + self.axis] + order[:ndim] + order[ndim + self.axis:])
        return out

    def derivative(self, nu=1):
        """The spline of the `nu`-th derivative (the antiderivative for a negative `nu`), as SciPy's.

        Raises:
            ValueError: if `nu` is past the degree, or a repeated knot makes a derivative jump.
        """
        nu = _order(nu)
        t = self.t
        if nu >= 0:
            c = _coefficients(_numerical._bspline_derivative, t, self.c, self.k, nu)
            return self.construct_fast(t[nu:t.size - nu], c, self.k - nu, self.extrapolate, self.axis)
        c = _coefficients(_numerical._bspline_derivative, t, self.c, self.k, nu)
        t = _root.concatenate([_root.full(-nu, t[0].item()), t, _root.full(-nu, t[-1].item())])
        return self.construct_fast(t, c, self.k - nu, False if self.extrapolate == "periodic" else self.extrapolate, self.axis)

    def antiderivative(self, nu=1):
        """The spline of the `nu`-th antiderivative (the derivative for a negative `nu`), as SciPy's: zero at the first
        knot; a periodic spline's does not extrapolate."""
        return self.derivative(-_order(nu))

    def integrate(self, a, b, extrapolate=None):
        """The definite integral from `a` to `b` (negative for ``b < a``), as SciPy's: of the shape of `c` past its
        interpolation axis; the spline zero past the base interval without extrapolation; a periodic spline's taken over
        whole periods and the rest."""
        extrapolate = self.extrapolate if extrapolate is None else _extrapolation(extrapolate)
        return _numerical._curve_integrate(self._held(_numerical._bspline, self.t, self.c, self.k, _fuses()), float(a), float(b), _EXTRAPOLATE[extrapolate])

    @classmethod
    def from_power_basis(cls, pp, bc_type="not-a-knot"):
        """The spline of a :class:`CubicSpline` made with the ends `bc_type` (``'not-a-knot'``, ``'natural'``,
        ``'clamped'`` or ``'periodic'``), as SciPy's; values of any trailing axes.

        Raises:
            NotImplementedError: if `pp` is not a :class:`CubicSpline`.
            TypeError: for another `bc_type`.
        """
        if not isinstance(pp, CubicSpline):
            raise NotImplementedError(f"Only CubicSpline objects are accepted for now. Got {type(pp)} instead.")
        kinds = {"not-a-knot": 0, "natural": 1, "clamped": 1, "periodic": 2}
        if bc_type not in kinds:
            raise TypeError(f"Unknown boundary condition: {bc_type}")
        t = _numerical._spline_knots(pp.x, 3, kinds[bc_type])
        return cls.construct_fast(t, _numerical._bspline_of(pp.c, pp.x, t), 3, pp.extrapolate, pp.axis)

    def insert_knot(self, x, m=1):
        """The same spline with the knot `x` `m` times more, as SciPy's (Boehm's algorithm).

        Raises:
            ValueError: if `x` is out of the base interval, `m` is not positive, or a periodic spline has too few knots.
        """
        x = float(x)
        if not self.t[self.k].item() <= x <= self.t[-self.k - 1].item():
            raise ValueError(f"Cannot insert a knot at {x}.")
        if m <= 0:
            raise ValueError(f"`m` must be positive, got {m = }.")
        t, c = self.t, self.c
        periodic = self.extrapolate == "periodic"
        for _ in range(m):
            t, c = (_coefficients(_numerical._bspline_insert, t, c, self.k, x, periodic, knots) for knots in (True, False))
        return self.construct_fast(t, c, self.k, self.extrapolate, self.axis)


def _end_derivatives(given, trailing):
    """The derivatives given at an end, SciPy's pairs ``(order, value)`` or their name, as their orders and values."""
    if isinstance(given, str):
        if given not in ("clamped", "natural"):
            raise ValueError(f"Unknown boundary condition : {given}")
        given = [(1 if given == "clamped" else 2, _root.zeros(trailing))]
    try:
        pairs = [(_operator.index(order), _doubles(value)) for order, value in (given if given is not None else ())]
    except TypeError as e:
        raise ValueError("Derivatives, `bc_type`, should be specified as a pair of iterables of pairs of (order, value).") from e
    if any(value.shape != trailing for _, value in pairs):
        raise ValueError(f"A derivative's value must have the shape {trailing} of a value of `y`.")
    return [order for order, _ in pairs], [value for _, value in pairs]


def make_interp_spline(x, y, k=3, t=None, bc_type=None, axis=0, check_finite=True):
    """The spline of degree `k` through the values `y` at the points `x`, as ``scipy.interpolate.make_interp_spline``.

    Args:
        x: The points, strictly increasing.
        y: The values, of `x`'s length along `axis`, real or complex.
        k: The degree.
        t: The knots; by default those of the ends `bc_type` (not-a-knot's, or every point where derivatives are given).
        bc_type: None or ``'not-a-knot'``, ``'clamped'`` (first derivative zero), ``'natural'`` (second derivative zero),
            ``'periodic'`` (`y`'s ends equal), or a pair, for the first point and the last, each one of the middle two, None
            or a list of ``(order, value)``: as many in all as the coefficients exceed the values.
        axis: The axis of `y` along `x`.
        check_finite: True to refuse a value that is not finite; one is refused without it too, by another message.

    Returns:
        BSpline: the spline, `axis` its own; periodic beyond the points where `bc_type` is.

    Raises:
        ValueError: as SciPy's: points not increasing, of another number than the values, or out of the knots; knots too
            few or not sorted; derivatives of another number than needed, or past the degree.
        numerical.LinAlgError: if the points leave a coefficient undetermined.

    Examples:
        >>> from numerical.interpolate import make_interp_spline
        >>> s = make_interp_spline([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0], k=2)
        >>> round(s(2.5).item(), 12)
        6.25
    """
    if bc_type is None or (isinstance(bc_type, str) and bc_type in ("not-a-knot", "periodic")):
        left, right = None, None
    elif isinstance(bc_type, str):
        left, right = bc_type, bc_type
    else:
        try:
            left, right = bc_type
        except TypeError as e:
            raise ValueError(f"Unknown boundary condition: {bc_type}") from e
    periodic = isinstance(bc_type, str) and bc_type == "periodic"
    x, y = _doubles(x, check_finite), _doubles(y, check_finite)
    axis = _spline_axis(axis, y.ndim)
    y = _root.moveaxis(y, axis, 0)
    if x.ndim != 1:
        raise ValueError("Expect x to be a 1D strictly increasing sequence.")
    if x.size != y.shape[0]:
        raise ValueError(f"Shapes of x {x.shape} and y {y.shape} are incompatible")
    if x.dtype != "float64":
        raise ValueError("Expect x to be real.")
    if x.size == 0:
        raise ValueError("Expect one point or more.")
    if periodic and not bool(_root.allclose(y[0], y[-1], atol=1e-15)):
        raise ValueError("First and last points does not match while periodic case expected")
    steps = _root.diff(x)
    if bool(_root.any(steps == 0)):
        raise ValueError("Expect x to not have duplicates")
    if bool(_root.any(steps < 0)):
        raise ValueError("Expect x to be a 1D strictly increasing sequence.")
    k = _operator.index(k)
    if k < 0:
        raise ValueError("Expect non-negative k.")
    if x.size < 2 and k > 0:
        raise ValueError("Expect two points or more for a degree of 1 or more.")
    ends = x[:1], x[-1:]
    if k == 0:
        if not (t is None and left is None and right is None):
            raise ValueError("Too much info for k=0: t and bc_type can only be None.")
        return BSpline.construct_fast(_root.concatenate([x, ends[1]]), y, k, axis=axis)
    if k == 1 and t is None:
        if not (left is None and right is None):
            raise ValueError("Too much info for k=1: bc_type can only be None.")
        return BSpline.construct_fast(_root.concatenate([ends[0], x, ends[1]]), y, k, axis=axis)
    if periodic:
        if t is not None:
            raise NotImplementedError("For periodic case t is constructed automatically and can not be passed manually")
        c = _solved(_numerical._spline_periodic, x, y, k)
        return BSpline.construct_fast(_numerical._spline_knots(x, k, 2), c, k, extrapolate="periodic", axis=axis)
    if t is None:
        t = _numerical._spline_knots(x, k, 0 if left is None and right is None else 1)
    t = _doubles(t, check_finite)
    if t.ndim != 1 or bool(_root.any(_root.diff(t) < 0)):
        raise ValueError("Expect t to be a 1-D sorted array_like.")
    if t.size < x.size + k + 1:
        raise ValueError(f"Got {t.size} knots, need at least {x.size + k + 1}.")
    if x[0].item() < t[k].item() or x[-1].item() > t[-k - 1].item():
        raise ValueError(f"Out of bounds w/ x = {x}.")
    trailing = tuple(y.shape[1:])
    left_orders, left_values = _end_derivatives(left, trailing)
    right_orders, right_values = _end_derivatives(right, trailing)
    for orders, at in ((left_orders, x[0]), (right_orders, x[-1])):
        if not all(0 <= order <= k for order in orders):
            raise ValueError(f"Bad boundary conditions at {at.item()}.")
    n = t.size - k - 1
    if n - x.size != len(left_orders) + len(right_orders):
        raise ValueError("The number of derivatives at boundaries does not match: expected "
                         f"{n - x.size}, got {len(left_orders)}+{len(right_orders)}")
    if y.size == 0:
        return BSpline.construct_fast(t, _root.zeros((n,) + trailing), k, axis=axis)
    if any(value.dtype == "complex128" for value in left_values + right_values):
        y = asarray(y, "complex128")
    given = [asarray(orders, "float64") for orders in (left_orders, right_orders)]
    values = [_root.stack([asarray(value, y.dtype) for value in end]) if end else _root.zeros((0,) + trailing, y.dtype)
              for end in (left_values, right_values)]
    c = _solved(_numerical._spline_interpolate, x, y, t, k, given[0], values[0], given[1], values[1])
    return BSpline.construct_fast(t, c, k, axis=axis)


def make_lsq_spline(x, y, t, k=3, w=None, axis=0, check_finite=True, *, method="qr"):
    """The spline of degree `k` and knots `t` nearest the values `y` at the points `x`, the sum of the squares of
    ``w * (s(x) - y)`` the least, as ``scipy.interpolate.make_lsq_spline``.

    Args:
        x: The points, sorted, as many as the coefficients or more; strictly increasing for ``method='norm-eq'``.
        y: The values, of `x`'s length along `axis`, real or complex.
        t: The knots.
        k: The degree.
        w: The weights, ones by default.
        axis: The axis of `y` along `x`.
        check_finite: True to refuse a value that is not finite; one is refused without it too, by another message.
        method: ``'qr'`` (the default), by rotations, as FITPACK; ``'norm-eq'``, by the normal equations, quicker but of half
            the digits.

    Returns:
        BSpline: the spline, `axis` its own.

    Raises:
        ValueError: as SciPy's: points or knots not sorted, too few points, points out of the knots, other lengths, or
            another method.
        numerical.LinAlgError: if the points leave a coefficient undetermined.
    """
    x, y, t = _doubles(x, check_finite), _doubles(y, check_finite), _doubles(t, check_finite)
    w = _doubles(w, check_finite) if w is not None else _root.ones_like(x)
    k = _operator.index(k)
    axis = _spline_axis(axis, y.ndim)
    y = _root.moveaxis(y, axis, 0)
    if x.ndim != 1:
        raise ValueError("Expect x to be a 1-D sequence.")
    if k < 0:
        raise ValueError("Expect non-negative k.")
    if x.size < k + 1:
        raise ValueError("Need more x points.")
    if t.ndim != 1 or bool(_root.any(_root.diff(t) < 0)):
        raise ValueError("Expect t to be a 1D strictly increasing sequence.")
    if x.size != y.shape[0]:
        raise ValueError(f"Shapes of x {x.shape} and y {y.shape} are incompatible")
    n = t.size - k - 1
    if n < k + 1:
        raise ValueError(f"Need at least {2 * k + 2} knots for degree {k}")
    if _root.min(x).item() < t[k].item() or _root.max(x).item() > t[n].item():
        raise ValueError(f"Out of bounds w/ x = {x}.")
    if w.shape != x.shape:
        raise ValueError(f"Shapes of x {x.shape} and w {w.shape} are incompatible")
    if method not in ("qr", "norm-eq"):
        raise ValueError(f"Unknown {method =}.")
    steps = _root.diff(x)
    if method == "norm-eq" and bool(_root.any(steps <= 0)):
        raise ValueError("Expect x to be a 1D strictly increasing sequence.")
    if bool(_root.any(steps < 0)):
        raise ValueError("Expect x to be a 1D non-decreasing sequence.")
    if x.size < n:
        raise ValueError(f"nc = {n} > m = {x.size}")
    c = _solved(_numerical._spline_least_squares, x, y, t, k, w, method == "norm-eq")
    return BSpline.construct_fast(t, c, k, axis=axis)


def make_smoothing_spline(x, y, w=None, lam=None, *, axis=0):
    """The cubic spline that smooths the real values `y` at the points `x`, as ``scipy.interpolate.make_smoothing_spline``:
    the least of ``sum(w * (y - f(x))**2) + lam * integral(f''**2)``, straight past the points.

    Args:
        x: The points, 5 or more, strictly increasing.
        y: The real values, of `x`'s length along `axis`.
        w: The weights, positive, ones by default.
        lam: The penalty on the curvature, 0 (the spline through the values) or more; by default, for each column, the
            least of the generalised cross-validation between 0 and ``len(x)``, to 1e-5, as SciPy finds it: give one where
            the points are so close that the best is far smaller.
        axis: The axis of `y` along `x`.

    Returns:
        BSpline: the spline, `axis` its own.

    Raises:
        ValueError: as SciPy's: points not increasing, fewer than 5 or of another number than the values; a weight not
            positive; `lam` negative; complex values; or no `lam` found.

    Examples:
        >>> from numerical.interpolate import make_smoothing_spline
        >>> s = make_smoothing_spline([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0], lam=1.0)
        >>> round(s(2.5).item(), 12)
        2.5
    """
    x, y = _doubles(x), _doubles(y)
    if x.dtype != "float64" or y.dtype != "float64":
        raise ValueError("`make_smoothing_spline` only works with real values.")
    axis = _spline_axis(axis, y.ndim)
    if x.ndim != 1 or x.shape[0] != y.shape[axis]:
        raise ValueError(f"``x`` should be 1D and {x.shape = } == {y.shape = }")
    if bool(_root.any(_root.diff(x) <= 0)):
        raise ValueError("``x`` should be an ascending array")
    w = _root.ones(x.size) if w is None else _doubles(w)
    if w.dtype != "float64" or w.shape != x.shape or not bool(_root.all(w > 0)):
        raise ValueError("Invalid vector of weights")
    if x.size <= 4:
        raise ValueError("``x`` and ``y`` length must be at least 5")
    if lam is not None and not 0 <= lam < float("inf"):
        raise ValueError("Regularization parameter should be non-negative")
    y = _root.moveaxis(y, axis, 0)
    c = _solved(_numerical._spline_smoothing, x, y, w, float("nan") if lam is None else float(lam))
    return BSpline.construct_fast(_numerical._spline_knots(x, 3, 1), c, 3, axis=axis)
