"""Initial value problems: :func:`numerical.integrate.solve_ivp` and its solvers, in the steps of scipy.integrate's
(RK23, RK45, DOP853, Radau, BDF and LSODA), on Tensors."""

import itertools as _itertools
import math as _math
import warnings as _warnings

import numerical as _nl
from numerical.differentiate import _RichResult


_EPS = 2.0 ** -52
_TIMES = "`t` must be a float or a 1-D array."


def _is_complex(x):
    return _nl.isdtype(x.dtype, "complex floating")


def _is_scalar(t):
    return not getattr(t, "shape", ()) and not isinstance(t, (list, tuple))


def _norm(x):
    """The root mean square of `x`, a float."""
    return float(_nl.linalg.norm(x)) / _math.sqrt(_math.prod(x.shape))


def _power(x, exponent):
    """``x ** exponent`` of a float, infinite where it overflows and for a zero `x` to a negative one."""
    try:
        return _nl._libm("pow", x, exponent)
    except (OverflowError, ZeroDivisionError):
        return _math.inf


def _combination(coefficients, rows):
    """The sum of `rows`, a list of Tensors of one shape, each times its coefficient (a matrix of them: a row for each
    of its own)."""
    return _nl.matmul(coefficients, _nl.stack(rows))


def _dense(matrix, dtype):
    """`matrix` as a Tensor of `dtype`, one of scipy.sparse's written out."""
    return _nl.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=dtype)


class OdeSolver:
    """The base class of the solvers of :func:`solve_ivp`, as ``scipy.integrate.OdeSolver``: a subclass defines
    ``_step_impl()``, which takes one step (it sets `t` and `y`) and answers ``(success, message)``, and
    ``_dense_output_impl()``, the :class:`DenseOutput` of the last step.

    The attributes: `n`, the number of equations; `status`, ``'running'``, ``'finished'`` or ``'failed'``; `t_bound`,
    `direction`, `t`, `y`, `t_old` and `step_size`; `nfev`, `njev` and `nlu`, the evaluations of `fun` and of the
    Jacobian and the LU factorisations. ``fun(t, y)`` counts its evaluations, ``fun_single(t, y)`` and
    ``fun_vectorized(t, y)`` do not.
    """

    TOO_SMALL_STEP = "Required step size is less than spacing between numbers."

    def __init__(self, fun, t0, y0, t_bound, vectorized, support_complex=False):
        if t0 != t0 or t_bound != t_bound:  # no step would reach it
            raise ValueError("The first and the last time must not be NaN.")
        y0 = _nl.asarray(y0)
        if _is_complex(y0) and not support_complex:
            raise ValueError("`y0` is complex, but the chosen solver does not support integration in a complex domain.")
        dtype = "complex128" if _is_complex(y0) else "float64"
        y0 = _nl.asarray(y0, dtype=dtype)
        if len(y0.shape) != 1:
            raise ValueError("`y0` must be 1-dimensional.")
        if not _nl.all(_nl.isfinite(y0)):
            raise ValueError("All components of the initial state `y0` must be finite.")

        def of_shape(t, y):
            value = _nl.asarray(fun(t, y), dtype=dtype)
            return value if value.shape == y.shape else _nl.broadcast_to(value, y.shape)

        def single(t, y):
            return of_shape(t, y[:, None])[:, 0]

        def columns(t, y):
            return _nl.stack([of_shape(t, y[:, k]) for k in range(y.shape[1])], axis=1)

        self.t_old = None
        self.t = t0
        self.y = y0
        self.t_bound = t_bound
        self.vectorized = vectorized
        self.fun_single = single if vectorized else of_shape
        self.fun_vectorized = of_shape if vectorized else columns
        self.direction = -1.0 if t_bound < t0 else 1.0
        self.n = y0.shape[0]
        self.status = "running"
        self.nfev = 0
        self.njev = 0
        self.nlu = 0

    def fun(self, t, y):
        """The right-hand side at `t` and `y`, counted."""
        self.nfev += 1
        return self.fun_single(t, y)

    @property
    def step_size(self):
        """The size of the last step, None before the first."""
        return None if self.t_old is None else abs(self.t - self.t_old)

    def step(self):
        """Take one step; the message of a failure, or None."""
        if self.status != "running":
            raise RuntimeError("Attempt to step on a failed or finished solver.")
        if self.n == 0 or self.t == self.t_bound:
            self.t_old = self.t
            self.t = self.t_bound
            self.status = "finished"
            return None
        t = self.t
        success, message = self._step_impl()
        if not success:
            self.status = "failed"
        else:
            self.t_old = t
            if self.direction * (self.t - self.t_bound) >= 0:
                self.status = "finished"
        return message

    def dense_output(self):
        """The :class:`DenseOutput` of the last step."""
        if self.t_old is None:
            raise RuntimeError("Dense output is available after a successful step was made.")
        if self.n == 0 or self.t == self.t_old:
            return ConstantDenseOutput(self.t_old, self.t, self.y)
        return self._dense_output_impl()

    def _step_impl(self):
        raise NotImplementedError

    def _dense_output_impl(self):
        raise NotImplementedError

    def _controls(self, max_step, rtol, atol):
        """Keep the step's bound and the tolerances, once checked."""
        if max_step <= 0:
            raise ValueError("`max_step` must be positive.")
        self.max_step = max_step
        if _nl.any(_nl.asarray(rtol) < 100 * _EPS):
            _warnings.warn(f"At least one element of `rtol` is too small. Setting `rtol = np.maximum(rtol, {100 * _EPS})`.",
                           stacklevel=3)
            rtol = _nl.maximum(rtol, 100 * _EPS)
        self.rtol = float(rtol) if _is_scalar(rtol) else _nl.asarray(rtol)
        atol = _nl.asarray(atol)
        if atol.shape not in ((), (self.n,)):
            raise ValueError("`atol` has wrong shape.")
        if _nl.any(atol < 0):
            raise ValueError("`atol` must be positive.")
        self.atol = atol if atol.shape else float(atol)

    def _first_step(self, first_step, f0, order):
        """`first_step` once checked, or a first step size by Hairer, Nørsett and Wanner's rule (I, II.4) for an error
        estimator of `order`."""
        length = abs(self.t_bound - self.t)
        if first_step is not None:
            if first_step <= 0:
                raise ValueError("`first_step` must be positive.")
            if first_step > length:
                raise ValueError("`first_step` exceeds bounds.")
            return first_step
        if self.n == 0:
            return _math.inf
        if length == 0.0:
            return 0.0
        scale = self.atol + _nl.abs(self.y) * self.rtol
        d0 = _norm(self.y / scale)
        d1 = _norm(f0 / scale)
        h0 = min(1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1, length)
        if not h0 > 0.0:  # a derivative that is infinite or NaN: the least step, which fails
            return self._least_step()
        signed = h0 * self.direction
        d2 = _norm((self.fun(self.t + signed, self.y + signed * f0) - f0) / scale) / h0
        if d1 <= 1e-15 and d2 <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = _nl._libm("pow", 0.01 / max(d1, d2), 1 / (order + 1))
        return min(100 * h0, h1, length, self.max_step)

    def _least_step(self):
        return 10 * abs(_math.nextafter(self.t, self.direction * _math.inf) - self.t)

    def _bounded(self, least):
        """The size of the step to try: the last one's prediction, within `max_step` or no less than `least`."""
        if self.h_abs > self.max_step:
            return self.max_step
        return least if self.h_abs < least else self.h_abs

    def _target(self, h_abs):
        """The time a step of `h_abs` ends at, not past `t_bound`."""
        t_new = self.t + h_abs * self.direction
        return self.t_bound if self.direction * (t_new - self.t_bound) > 0 else t_new


class DenseOutput:
    """The interpolant of one step of a solver, as ``scipy.integrate.DenseOutput``, called with a time or a vector of
    them: `t_old` and `t`, the step's ends, `t_min` and `t_max` in order."""

    def __init__(self, t_old, t):
        self.t_old = t_old
        self.t = t
        self.t_min = min(t, t_old)
        self.t_max = max(t, t_old)

    def __call__(self, t):
        t = _nl.asarray(t)
        if len(t.shape) > 1:
            raise ValueError(_TIMES)
        return self._call_impl(t if t.shape else float(t))

    def _call_impl(self, t):
        raise NotImplementedError


class ConstantDenseOutput(DenseOutput):
    """The interpolant of a step of no length, or of no equation: a constant."""

    def __init__(self, t_old, t, value):
        super().__init__(t_old, t)
        self.value = value

    def _call_impl(self, t):
        if _is_scalar(t):
            return self.value
        return _nl.broadcast_to(self.value[:, None], (*self.value.shape, *t.shape))


class _PolynomialDenseOutput(DenseOutput):
    """``y_old + scale * Q @ (x, x², …)``, x the fraction of the step."""

    def __init__(self, t_old, t, y_old, Q, scale):
        super().__init__(t_old, t)
        self.y_old = y_old
        self.Q = Q
        self.scale = scale

    def _call_impl(self, t):
        x = (t - self.t_old) / (self.t - self.t_old)
        return self.scale * _products(self.Q, [x] * self.Q.shape[1]) + _beside(self.y_old, t)


def _products(coefficients, factors):
    """`coefficients`, a column for each of `factors` (floats, or vectors), times their cumulative products."""
    products = list(_itertools.accumulate(factors, lambda a, b: a * b))
    return _nl.matmul(coefficients, _nl.asarray(products) if _is_scalar(products[0]) else _nl.stack(products))


def _beside(y, t):
    """The state `y` as it broadcasts beside the values at `t`."""
    return y if _is_scalar(t) else y[:, None]


class OdeSolution:
    """The solution over many steps, as ``scipy.integrate.OdeSolution``: `interpolants[k]` between ``ts[k]`` and
    ``ts[k + 1]``, called with a time or a vector of them. At one of `ts` the interpolant of the lower index answers,
    or the other one with `alt_segment`.
    """

    def __init__(self, ts, interpolants, alt_segment=False):
        ts = _nl.asarray(ts)
        steps = _nl.diff(ts)
        if not ((ts.shape == (2,) and ts[0] == ts[-1]) or _nl.all(steps > 0) or _nl.all(steps < 0)):
            raise ValueError("`ts` must be strictly increasing or decreasing.")
        self.n_segments = len(interpolants)
        if ts.shape != (self.n_segments + 1,):
            raise ValueError("Numbers of time stamps and interpolants don't match.")
        self.ts = ts
        self.interpolants = interpolants
        self.ascending = bool(ts[-1] >= ts[0])
        self.ts_sorted = ts if self.ascending else ts[::-1]
        self.t_min = float(self.ts_sorted[0])
        self.t_max = float(self.ts_sorted[-1])
        self.side = "right" if self.ascending == bool(alt_segment) else "left"

    def __call__(self, t):
        t = _nl.asarray(t)
        if len(t.shape) > 1:
            raise ValueError(_TIMES)
        times = _nl.reshape(t, (-1,))
        order = _nl.argsort(times, stable=True)
        times = times[order]
        found = _nl.clip(_nl.searchsorted(self.ts_sorted, times, side=self.side) - 1, 0, self.n_segments - 1).tolist()
        values = []
        first = 0
        for segment, group in _itertools.groupby(found):
            last = first + len(list(group))
            values.append(self.interpolants[segment if self.ascending else self.n_segments - 1 - segment](times[first:last]))
            first = last
        values = _nl.concat(values, axis=1)[:, _nl.argsort(order)]
        return values if t.shape else values[:, 0]


class _RungeKutta(OdeSolver):
    """An explicit Runge-Kutta pair: `A`, `B` and `C` its tableau, `E` its error's weights, `P` its interpolant's."""

    def __init__(self, fun, t0, y0, t_bound, max_step=_math.inf, rtol=1e-3, atol=1e-6, vectorized=False, first_step=None,
                 **extraneous):
        _warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized, support_complex=True)
        self.y_old = None
        self._controls(max_step, rtol, atol)
        self.f = self.fun(self.t, self.y)
        self.h_abs = self._first_step(first_step, self.f, self.error_estimator_order)
        self.error_exponent = -1 / (self.error_estimator_order + 1)
        self.K = None
        self.h_previous = None

    def _error_norm(self, h, scale):
        return _norm(_combination(self.E, self.K) * h / scale)

    def _step_impl(self):
        t, y = self.t, self.y
        least = self._least_step()
        h_abs = self._bounded(least)
        rejected = False
        while True:
            if not h_abs >= least:
                return False, self.TOO_SMALL_STEP
            t_new = self._target(h_abs)
            h = t_new - t
            h_abs = abs(h)
            self.K = [self.f]
            for a, c in zip(self.A, self.C):
                self.K.append(self.fun(t + c * h, y + _combination(a, self.K) * h))
            y_new = y + h * _combination(self.B, self.K)
            self.K.append(self.fun(t + h, y_new))
            scale = self.atol + _nl.maximum(_nl.abs(y), _nl.abs(y_new)) * self.rtol
            error_norm = self._error_norm(h, scale)
            if error_norm < 1:
                factor = min(10, 0.9 * _power(error_norm, self.error_exponent))
                h_abs *= min(1, factor) if rejected else factor
                break
            h_abs *= max(0.2, 0.9 * _power(error_norm, self.error_exponent))
            rejected = True
        self.h_previous = h
        self.y_old = y
        self.t = t_new
        self.y = y_new
        self.h_abs = h_abs
        self.f = self.K[-1]
        return True, None

    def _dense_output_impl(self):
        return _PolynomialDenseOutput(self.t_old, self.t, self.y_old, _nl.transpose(_combination(self.P, self.K)),
                                      self.t - self.t_old)


def _warn_extraneous(extraneous):
    if extraneous:
        _warnings.warn("The following arguments have no effect for a chosen solver: "
                       f"{', '.join(f'`{name}`' for name in extraneous)}.", stacklevel=3)


class RK23(_RungeKutta):
    """The explicit Runge-Kutta pair of orders 3 and 2 of Bogacki and Shampine, a cubic Hermite interpolant, as
    ``scipy.integrate.RK23``."""

    order = 3
    error_estimator_order = 2
    n_stages = 3
    C = (1 / 2, 3 / 4)
    A = tuple(map(_nl.asarray, ([1 / 2], [0, 3 / 4])))
    B = _nl.asarray([2 / 9, 1 / 3, 4 / 9])
    E = _nl.asarray([5 / 72, -1 / 12, -1 / 9, 1 / 8])
    P = _nl.asarray([[1.0, 0.0, 0.0, 0.0], [-4 / 3, 1.0, 4 / 3, -1.0], [5 / 9, -2 / 3, -8 / 9, 1.0]])


class RK45(_RungeKutta):
    """The explicit Runge-Kutta pair of orders 5 and 4 of Dormand and Prince, Shampine's quartic interpolant, as
    ``scipy.integrate.RK45``."""

    order = 5
    error_estimator_order = 4
    n_stages = 6
    C = (1 / 5, 3 / 10, 4 / 5, 8 / 9, 1)
    A = tuple(map(_nl.asarray, ([1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9],
                                [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
                                [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656])))
    B = _nl.asarray([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
    E = _nl.asarray([-71 / 57600, 0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40])
    P = _nl.asarray([
        [1, 0, 0, 0, 0, 0, 0],
        [-8048581381 / 2820520608, 0, 131558114200 / 32700410799, -1754552775 / 470086768, 127303824393 / 49829197408,
         -282668133 / 205662961, 40617522 / 29380423],
        [8663915743 / 2820520608, 0, -68118460800 / 10900136933, 14199869525 / 1410260304, -318862633887 / 49829197408,
         2019193451 / 616988883, -110615467 / 29380423],
        [-12715105075 / 11282082432, 0, 87487479700 / 32700410799, -10690763975 / 1880347072,
         701980252875 / 199316789632, -1453857185 / 822651844, 69997945 / 29380423]])


class DOP853(_RungeKutta):
    """The explicit Runge-Kutta method of order 8 of Dormand and Prince, its error by formulas of orders 5 and 3, an
    interpolant of order 7 (three evaluations more a step), Hairer's DOP853, as ``scipy.integrate.DOP853``: for high
    precision."""

    order = 8
    error_estimator_order = 7
    n_stages = 12
    C = (0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726, 0.3333333333333333, 0.25,
         0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571, 1.0)
    A = tuple(map(_nl.asarray, (
        [0.05260015195876773],
        [0.0197250569845379, 0.0591751709536137],
        [0.02958758547680685, 0, 0.08876275643042054],
        [0.2413651341592667, 0, -0.8845494793282861, 0.924834003261792],
        [0.037037037037037035, 0, 0, 0.17082860872947386, 0.12546768756682242],
        [0.037109375, 0, 0, 0.17025221101954405, 0.06021653898045596, -0.017578125],
        [0.03709200011850479, 0, 0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402,
         0.008273789163814023],
        [0.6241109587160757, 0, 0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894,
         -43.48988418106996],
        [0.47766253643826434, 0, 0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423,
         -33.28821096898486, -0.020331201708508627],
        [-0.9371424300859873, 0, 0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696,
         22.739487099350505, 2.4936055526796523, -3.0467644718982196],
        [2.273310147516538, 0, 0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996,
         -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636])))
    B = _nl.asarray([0.054293734116568765, 0, 0, 0, 0, 4.450312892752409, 1.8915178993145003, -5.801203960010585,
                     0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259])
    # the weights of the errors of orders 5 and 3
    E = _nl.asarray([
        [0.01312004499419488, 0, 0, 0, 0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864,
         -0.35032884874997366, 0.3341791187130175, 0.08192320648511571, -0.022355307863886294, 0],
        [-0.18980075407240762, 0, 0, 0, 0, 4.450312892752409, 1.8915178993145003, -5.801203960010585,
         -0.4226823213237919, -0.1521609496625161, 0.20136540080403034, 0.02265179219836082, 0]])
    # the interpolant's stages and its last four coefficients
    _C_EXTRA = (0.1, 0.2, 0.7777777777777778)
    _A_EXTRA = tuple(map(_nl.asarray, (
        [0.056167502283047954, 0, 0, 0, 0, 0, 0.25350021021662483, -0.2462390374708025, -0.12419142326381637,
         0.15329179827876568, 0.00820105229563469, 0.007567897660545699, -0.008298],
        [0.03183464816350214, 0, 0, 0, 0, 0.028300909672366776, 0.053541988307438566, -0.05492374857139099, 0, 0,
         -0.00010834732869724932, 0.0003825710908356584, -0.00034046500868740456, 0.1413124436746325],
        [-0.42889630158379194, 0, 0, 0, 0, -4.697621415361164, 7.683421196062599, 4.06898981839711, 0.3567271874552811,
         0, 0, 0, -0.0013990241651590145, 2.9475147891527724, -9.15095847217987])))
    _D = _nl.asarray([
        [-8.428938276109013, 0, 0, 0, 0, 0.5667149535193777, -3.0689499459498917, 2.38466765651207, 2.117034582445028,
         -0.871391583777973, 2.2404374302607883, 0.6315787787694688, -0.08899033645133331, 18.148505520854727,
         -9.194632392478356, -4.436036387594894],
        [10.427508642579134, 0, 0, 0, 0, 242.28349177525817, 165.20045171727028, -374.5467547226902,
         -22.113666853125306, 7.733432668472264, -30.674084731089398, -9.332130526430229, 15.697238121770845,
         -31.139403219565178, -9.35292435884448, 35.81684148639408],
        [19.985053242002433, 0, 0, 0, 0, -387.0373087493518, -189.17813819516758, 527.8081592054236, -11.57390253995963,
         6.8812326946963, -1.0006050966910838, 0.7777137798053443, -2.778205752353508, -60.19669523126412,
         84.32040550667716, 11.99229113618279],
        [-25.69393346270375, 0, 0, 0, 0, -154.18974869023643, -231.5293791760455, 357.6391179106141, 93.40532418362432,
         -37.45832313645163, 104.0996495089623, 29.8402934266605, -43.53345659001114, 96.32455395918828,
         -39.17726167561544, -149.72683625798564]])

    def _error_norm(self, h, scale):
        errors = _combination(self.E, self.K) / scale
        fifth, third = (_nl._squared(float(_nl.linalg.norm(errors[k]))) for k in range(2))
        if fifth == 0 and third == 0:
            return 0.0
        return abs(h) * fifth / _math.sqrt((fifth + 0.01 * third) * self.n)

    def _dense_output_impl(self):
        h = self.h_previous
        K = list(self.K)
        for a, c in zip(self._A_EXTRA, self._C_EXTRA):
            K.append(self.fun(self.t_old + c * h, self.y_old + _combination(a, K) * h))
        change = self.y - self.y_old
        last = h * _combination(self._D, K)
        F = [change, h * K[0] - change, 2 * change - h * (self.f + K[0]), *(last[k] for k in range(4))]
        return _Dop853DenseOutput(self.t_old, self.t, self.y_old, F)


class _Dop853DenseOutput(DenseOutput):
    """``y_old + x (F0 + (1 - x) (F1 + x (F2 + …)))``, x the fraction of the step."""

    def __init__(self, t_old, t, y_old, F):
        super().__init__(t_old, t)
        self.y_old = y_old
        self.F = F

    def _call_impl(self, t):
        x = (t - self.t_old) / (self.t - self.t_old)
        y = 0.0
        for k, f in enumerate(reversed(self.F)):
            y = (y + _beside(f, t)) * (1 - x if k % 2 else x)
        return y + _beside(self.y_old, t)


class _Implicit(OdeSolver):
    """What Radau and BDF share: the Jacobian, given or by finite differences, and the systems it enters."""

    def _prepare(self, jac, sparsity):
        self.newton_tol = max(10 * _EPS / self.rtol, min(0.03, _math.sqrt(self.rtol)))
        self.identity = _nl.eye(self.n, dtype=self.y.dtype)
        self.factor = None
        if jac is None:
            self.groups = None
            if sparsity is not None:
                self.structure = _dense(sparsity, "float64") != 0.0
                if self.structure.shape != (self.n, self.n):
                    raise ValueError(f"`jac_sparsity` is expected to have shape {(self.n, self.n)}, "
                                     f"but actually has {self.structure.shape}.")
                self.groups = _column_groups(self.structure)
            self.jac = self._differences
        elif callable(jac):
            def evaluated(t, y, f=None):
                self.njev += 1
                return _dense(jac(t, y), self.y.dtype)
            self.jac = evaluated
        else:
            self.jac = None
        self.J = _dense(jac, self.y.dtype) if self.jac is None else self.jac(self.t, self.y, getattr(self, "f", None))
        if self.J.shape != (self.n, self.n):
            raise ValueError(f"`jac` is expected to have shape {(self.n, self.n)}, but actually has {self.J.shape}.")

    def lu(self, matrix):
        """The LU factorisation of `matrix`, counted; None for a singular one."""
        self.nlu += 1
        factor = _nl.lu_factor(matrix)
        return factor if _nl.all(_nl.diagonal(factor[0]) != 0.0) else None

    @staticmethod
    def solve_lu(factor, b):
        """The solution for `b`, infinite for a singular matrix: the step is then taken shorter."""
        return _nl.full_like(b, _math.inf) if factor is None else _nl.lu_solve(factor, b)

    def _moved(self, t, y, h, columns):
        """The right-hand side with each of the coordinates `columns` of `y` moved by its `h`, a column for each; those
        of one group moved together."""
        if self.groups is None:
            return self.fun_vectorized(t, y[:, None] + _nl.diag(h)[:, columns])
        groups = [self.groups[column] for column in columns]
        used = sorted(set(groups))
        steps = [[step if group == wanted and moves else 0.0 for step, group, moves in
                  zip(h.tolist(), self.groups, self._among(columns))] for wanted in used]
        found = self.fun_vectorized(t, y[:, None] + _nl.transpose(_nl.asarray(steps, dtype=h.dtype)))
        return found[:, [used.index(group) for group in groups]]

    def _among(self, columns):
        chosen = set(columns)
        return [k in chosen for k in range(self.n)]

    def _changes(self, t, y, f, h, columns):
        """The change of `fun` for each of `columns`' steps, its largest magnitude and the scale it stands beside."""
        moved = self._moved(t, y, h, columns)
        change = moved - f[:, None]
        if self.groups is not None:
            change = _nl.where(self.structure[:, columns], change, 0.0)
        largest = _nl.argmax(_nl.abs(change), axis=0)[None]
        scale = _nl.maximum(_nl.abs(f)[largest[0]], _nl.abs(_nl.take_along_axis(moved, largest, axis=0))[0])
        return change, _nl.abs(_nl.take_along_axis(change, largest, axis=0))[0], scale

    def _differences(self, t, y, f=None):
        """The Jacobian by forward differences, each coordinate's step a `factor` of its magnitude kept from one call to
        the next: tenfold where the change was lost in rounding, a tenth where it was large."""
        self.njev += 1
        f = self.fun_single(t, y) if f is None else f
        if self.n == 0:
            return _nl.zeros((0, 0))
        factor = _nl.full(self.n, _EPS ** 0.5) if self.factor is None else self.factor
        size = _nl.where(_nl.real(f) >= 0, 1.0, -1.0) * _nl.maximum(self.atol, _nl.abs(y))
        h = (y + factor * size) - y
        while _nl.any(h == 0):
            factor = _nl.where(h == 0, factor * 10, factor)
            h = (y + factor * size) - y
        change, largest, scale = self._changes(t, y, f, h, list(range(self.n)))
        lost = _nl.nonzero(largest < _nl._libm("pow", _EPS, 0.875) * scale)[0].tolist()
        if lost:  # those again with a longer step, kept where the change stands out more
            longer = factor * 10
            h_longer = (y + longer * size) - y
            places = _nl.asarray([lost.index(k) if k in lost else 0 for k in range(self.n)])
            again = [part[..., places] for part in self._changes(t, y, f, h_longer, lost)]
            better = _nl.asarray(self._among(lost)) & (largest * again[2] < again[1] * scale)
            factor, h = _nl.where(better, longer, factor), _nl.where(better, h_longer, h)
            change, largest, scale = (_nl.where(better, new, old) for new, old in zip(again, (change, largest, scale)))
        factor = _nl.where(largest < _EPS ** 0.75 * scale, factor * 10, factor)
        factor = _nl.where(largest > _EPS ** 0.25 * scale, factor * 0.1, factor)
        self.factor = _nl.maximum(factor, 1e3 * _EPS)
        return change / h


def _column_groups(structure):
    """A group for each column of `structure`, those of one group without a row in common (Curtis, Powell and Reid)."""
    groups = []
    taken = []
    for column in _nl.transpose(structure).tolist():
        rows = {row for row, holds in enumerate(column) if holds}
        group = next((k for k, others in enumerate(taken) if not rows & others), len(taken))
        if group == len(taken):
            taken.append(set())
        taken[group] |= rows
        groups.append(group)
    return groups


_ROOT6 = _math.sqrt(6)


class Radau(_Implicit):
    """The implicit Runge-Kutta method of order 5 of the Radau IIA family, its error by an embedded formula of order 3,
    a cubic interpolant, as ``scipy.integrate.Radau``: for stiff problems. `jac` and `jac_sparsity` as
    :func:`solve_ivp` has them."""

    _C = ((4 - _ROOT6) / 10, (4 + _ROOT6) / 10, 1)
    _E = _nl.asarray([(-13 - 7 * _ROOT6) / 3, (-13 + 7 * _ROOT6) / 3, -1 / 3])
    # the eigenvalues of the tableau's inverse, and the matrix that diagonalises it by blocks with its inverse
    # (from the doubles nearest 3^(1/3), 3^(2/3), 3^(5/6) and 3^(7/6), which a C library's pow may miss)
    _REAL = 3 + 2.080083823051904 - 1.4422495703074083
    _COMPLEX = 3 + 0.5 * (1.4422495703074083 - 2.080083823051904) - 0.5j * (2.498049532966813 + 3.6028108655280087)
    _T = _nl.asarray([[0.09443876248897524, -0.14125529502095421, 0.03002919410514742],
                      [0.25021312296533332, 0.20412935229379994, -0.38294211275726192],
                      [1, 1, 0]])
    _TI = _nl.asarray([[4.17871859155190428, 0.32768282076106237, 0.52337644549944951],
                       [-4.17871859155190428, -0.32768282076106237, 0.47662355450055044],
                       [0.50287263494578682, -2.57192694985560522, 0.59603920482822492]])
    _P = _nl.asarray([[13 / 3 + 7 * _ROOT6 / 3, 13 / 3 - 7 * _ROOT6 / 3, 1 / 3],
                      [-23 / 3 - 22 * _ROOT6 / 3, -23 / 3 + 22 * _ROOT6 / 3, -8 / 3],
                      [10 / 3 + 5 * _ROOT6, 10 / 3 - 5 * _ROOT6, 10 / 3]])
    _ITERATIONS = 6

    def __init__(self, fun, t0, y0, t_bound, max_step=_math.inf, rtol=1e-3, atol=1e-6, jac=None, jac_sparsity=None,
                 vectorized=False, first_step=None, **extraneous):
        _warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized)
        self.y_old = None
        self._controls(max_step, rtol, atol)
        self.f = self.fun(self.t, self.y)
        self.h_abs = self._first_step(first_step, self.f, 3)
        self.h_abs_old = None
        self.error_norm_old = None
        self.sol = None
        self._prepare(jac, jac_sparsity)
        self.current_jac = True
        self.factors = None  # of the real system and of the complex one

    def _collocate(self, t, h, Z, scale):
        """Newton's iterations for the stages' increments from `Z`, three rows: whether they converged, their number, the
        increments and the last rate of convergence (None after one)."""
        real, pair = self._REAL / h, self._COMPLEX / h
        W = _nl.matmul(self._TI, Z)
        old = rate = None
        for k in range(self._ITERATIONS):
            F = _nl.stack([self.fun(t + c * h, self.y + Z[i]) for i, c in enumerate(self._C)])
            if not _nl.all(_nl.isfinite(F)):
                return False, k + 1, Z, rate
            F = _nl.matmul(self._TI, F)
            first = self.solve_lu(self.factors[0], F[0] - real * W[0])
            others = self.solve_lu(self.factors[1], F[1] + 1j * F[2] - pair * (W[1] + 1j * W[2]))
            change = _nl.stack([first, _nl.real(others), _nl.imag(others)])
            size = _norm(change / scale)
            if old is not None:
                rate = size / old
                if rate >= 1 or _nl._libm("pow", rate, self._ITERATIONS - k) / (1 - rate) * size > self.newton_tol:
                    return False, k + 1, Z, rate
            W = W + change
            Z = _nl.matmul(self._T, W)
            if size == 0 or (rate is not None and rate / (1 - rate) * size < self.newton_tol):
                return True, k + 1, Z, rate
            old = size
        return False, self._ITERATIONS, Z, rate

    @staticmethod
    def _predicted(h_abs, h_abs_old, error_norm, error_norm_old):
        """The factor of the next step, from the last two errors where there are two (Hairer and Wanner, II, IV.8)."""
        multiplier = 1
        if error_norm_old is not None and h_abs_old is not None and error_norm != 0:
            multiplier = h_abs / h_abs_old * _nl._libm("pow", error_norm_old / error_norm, 0.25)
        return min(1, multiplier) * _power(error_norm, -0.25)

    def _step_impl(self):
        t, y = self.t, self.y
        least = self._least_step()
        h_abs = self._bounded(least)
        h_abs_old, error_norm_old = (self.h_abs_old, self.error_norm_old) if h_abs == self.h_abs else (None, None)
        rejected = False
        while True:
            if not h_abs >= least:
                return False, self.TOO_SMALL_STEP
            t_new = self._target(h_abs)
            h = t_new - t
            h_abs = abs(h)
            if self.sol is None:
                start = _nl.zeros((3, self.n))
            else:
                start = _nl.transpose(self.sol(_nl.asarray([t + h * c for c in self._C]))) - y
            scale = self.atol + _nl.abs(y) * self.rtol
            while True:
                if self.factors is None:
                    self.factors = self.lu(self._REAL / h * self.identity - self.J), self.lu(self._COMPLEX / h * self.identity - self.J)
                converged, iterations, Z, rate = self._collocate(t, h, start, scale)
                if converged or self.current_jac:
                    break
                self.J = self.jac(t, y, self.f)
                self.current_jac = True
                self.factors = None
            if not converged:
                h_abs *= 0.5
                self.factors = None
                continue
            y_new = y + Z[-1]
            slope = _nl.matmul(self._E, Z) / h
            error = self.solve_lu(self.factors[0], self.f + slope)
            scale = self.atol + _nl.maximum(_nl.abs(y), _nl.abs(y_new)) * self.rtol
            error_norm = _norm(error / scale)
            safety = 0.9 * (2 * self._ITERATIONS + 1) / (2 * self._ITERATIONS + iterations)
            if rejected and error_norm > 1:
                error = self.solve_lu(self.factors[0], self.fun(t, y + error) + slope)
                error_norm = _norm(error / scale)
            factor = safety * self._predicted(h_abs, h_abs_old, error_norm, error_norm_old)
            if not error_norm > 1:
                break
            h_abs *= max(0.2, factor)
            self.factors = None
            rejected = True

        anew = self.jac is not None and iterations > 2 and rate > 1e-3
        factor = min(10, factor)
        if not anew and factor < 1.2:
            factor = 1
        else:
            self.factors = None
        f_new = self.fun(t_new, y_new)
        if anew:
            self.J = self.jac(t_new, y_new, f_new)
            self.current_jac = True
        elif self.jac is not None:
            self.current_jac = False
        self.h_abs_old = self.h_abs
        self.error_norm_old = error_norm
        self.h_abs = h_abs * factor
        self.y_old = y
        self.t = t_new
        self.y = y_new
        self.f = f_new
        self.sol = _PolynomialDenseOutput(t, t_new, y, _nl.transpose(_nl.matmul(self._P, Z)), 1.0)
        return True, None

    def _dense_output_impl(self):
        return self.sol


def _rescaling(order, factor):
    """The matrix that takes a step's differences to those of a step `factor` times as long."""
    rows = [[1.0] * (order + 1)]
    for i in range(1, order + 1):
        rows.append([0.0] + [rows[-1][j] * ((i - 1 - factor * j) / i) for j in range(1, order + 1)])
    return _nl.asarray(rows)


class BDF(_Implicit):
    """The backward differentiation formulas of orders 1 to 5, a variable step and Shampine and Reichelt's modification
    (NDF), as ``scipy.integrate.BDF``: for stiff problems, complex ones too. `jac` and `jac_sparsity` as
    :func:`solve_ivp` has them."""

    _ITERATIONS = 4
    _ORDERS = 5
    _KAPPA = (0, -0.1850, -1 / 9, -0.0823, -0.0415, 0)
    _GAMMA = tuple(_itertools.accumulate(1 / k for k in range(1, 6)))
    _GAMMA = (0.0, *_GAMMA)
    _ALPHA = tuple(map(lambda kappa, gamma: (1 - kappa) * gamma, _KAPPA, _GAMMA))
    _ERROR = tuple(map(lambda kappa, gamma, k: kappa * gamma + 1 / k, _KAPPA, _GAMMA, range(1, 7)))

    def __init__(self, fun, t0, y0, t_bound, max_step=_math.inf, rtol=1e-3, atol=1e-6, jac=None, jac_sparsity=None,
                 vectorized=False, first_step=None, **extraneous):
        _warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized, support_complex=True)
        self._controls(max_step, rtol, atol)
        f = self.fun(self.t, self.y)
        self.h_abs = self._first_step(first_step, f, 1)
        self._prepare(jac, jac_sparsity)
        none = _nl.zeros_like(self.y)
        self.D = [self.y, f * (self.h_abs * self.direction) if self.n else none] + [none] * (self._ORDERS + 1)
        self.order = 1
        self.n_equal_steps = 0
        self.factors = None

    def _rescale(self, factor):
        """Take the differences to a step `factor` times as long."""
        order = self.order
        change = _nl.matmul(_rescaling(order, factor), _rescaling(order, 1))
        D = _combination(_nl.transpose(change), self.D[:order + 1])
        self.D[:order + 1] = [D[k] for k in range(order + 1)]
        self.n_equal_steps = 0

    def _solve(self, t_new, predicted, c, psi, scale):
        """Newton's iterations for the formula's state from the `predicted` one: whether they converged, their number, the
        state and its difference from the predicted one."""
        d = _nl.zeros_like(predicted)
        y = predicted
        old = rate = None
        for k in range(self._ITERATIONS):
            f = self.fun(t_new, y)
            if not _nl.all(_nl.isfinite(f)):
                return False, k + 1, y, d
            change = self.solve_lu(self.factors, c * f - psi - d)
            size = _norm(change / scale)
            if old is not None:
                rate = size / old
                if rate >= 1 or _nl._libm("pow", rate, self._ITERATIONS - k) / (1 - rate) * size > self.newton_tol:
                    return False, k + 1, y, d
            y = y + change
            d = d + change
            if size == 0 or (rate is not None and rate / (1 - rate) * size < self.newton_tol):
                return True, k + 1, y, d
            old = size
        return False, self._ITERATIONS, y, d

    def _step_impl(self):
        t = self.t
        least = self._least_step()
        h_abs = self._bounded(least)
        if h_abs != self.h_abs:
            self._rescale(h_abs / self.h_abs)
        order = self.order
        current_jac = self.jac is None
        while True:
            if not h_abs >= least:
                return False, self.TOO_SMALL_STEP
            t_new = self._target(h_abs)
            if t_new != t + h_abs * self.direction:
                self._rescale(abs(t_new - t) / h_abs)
                self.factors = None
            h = t_new - t
            h_abs = abs(h)
            predicted = _nl.sum(_nl.stack(self.D[:order + 1]), axis=0)
            scale = self.atol + self.rtol * _nl.abs(predicted)
            psi = _combination(_nl.asarray(self._GAMMA[1:order + 1]), self.D[1:order + 1]) / self._ALPHA[order]
            c = h / self._ALPHA[order]
            while True:
                if self.factors is None:
                    self.factors = self.lu(self.identity - c * self.J)
                converged, iterations, y_new, d = self._solve(t_new, predicted, c, psi, scale)
                if converged or current_jac:
                    break
                self.J = self.jac(t_new, predicted)
                self.factors = None
                current_jac = True
            if not converged:
                h_abs *= 0.5
                self._rescale(0.5)
                self.factors = None
                continue
            safety = 0.9 * (2 * self._ITERATIONS + 1) / (2 * self._ITERATIONS + iterations)
            scale = self.atol + self.rtol * _nl.abs(y_new)
            error_norm = _norm(self._ERROR[order] * d / scale)
            if not error_norm > 1:
                break
            factor = max(0.2, safety * _nl._libm("pow", error_norm, -1 / (order + 1)))
            h_abs *= factor
            self._rescale(factor)

        self.n_equal_steps += 1
        self.t = t_new
        self.y = y_new
        self.h_abs = h_abs
        D = self.D
        D[order + 2] = d - D[order + 1]
        D[order + 1] = d
        for k in reversed(range(order + 1)):
            D[k] = D[k] + D[k + 1]
        if self.n_equal_steps < order + 1:
            return True, None

        # the order, one less or one more by the longest step each allows
        lower = _norm(self._ERROR[order - 1] * D[order] / scale) if order > 1 else _math.inf
        higher = _norm(self._ERROR[order + 1] * D[order + 2] / scale) if order < self._ORDERS else _math.inf
        factors = [_power(norm, -1 / k) for k, norm in enumerate((lower, error_norm, higher), order)]
        self.order = order + factors.index(max(factors)) - 1
        factor = min(10, safety * max(factors))
        self.h_abs *= factor
        self._rescale(factor)
        self.factors = None
        return True, None

    def _dense_output_impl(self):
        return _BdfDenseOutput(self.t_old, self.t, self.h_abs * self.direction, self.D[:self.order + 1])


class _BdfDenseOutput(DenseOutput):
    """The polynomial through the last states, by their backward differences `D` for the step `h`."""

    def __init__(self, t_old, t, h, D):
        super().__init__(t_old, t)
        self.h = h
        self.D = D

    def _call_impl(self, t):
        factors = [(t - (self.t - self.h * k)) / (self.h * (1 + k)) for k in range(len(self.D) - 1)]
        return _products(_nl.stack(self.D[1:], axis=1), factors) + _beside(self.D[0], t)


class LSODA(OdeSolver):
    """ODEPACK's ``lsoda``, as ``scipy.integrate.LSODA``: the implicit Adams methods of orders 1 to 12 where the problem is
    not stiff, the backward differentiation formulas of orders 1 to 5 where it is, one or the other chosen along the way.
    `jac` as :func:`solve_ivp` has it. `lband` and `uband`, where given, are the bandwidths of the Jacobian, `jac` then
    answering its diagonals by rows, ``jac[uband + i - j, j]`` the derivative of `fun_i` by `y_j`; without `jac` fewer
    evaluations are made.

    A step fails with ODEPACK's message, where SciPy's solver warns of it. Unlike SciPy 1.18's, it keeps to `min_step`, takes
    a step shorter where the right-hand side gives NaN, and fails once 500 steps in a row do not move the time."""

    _MESSAGES = (None,
                 OdeSolver.TOO_SMALL_STEP,
                 "Excess accuracy requested (tolerances too small).",
                 "Repeated error test failures (internal error).",
                 "Repeated convergence failures (perhaps bad Jacobian or tolerances).",
                 "Error weight became zero during problem.")

    def __init__(self, fun, t0, y0, t_bound, first_step=None, min_step=0.0, max_step=_math.inf, rtol=1e-3, atol=1e-6,
                 jac=None, lband=None, uband=None, vectorized=False, **extraneous):
        _warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized)
        if first_step is not None and not first_step > 0:
            raise ValueError("`first_step` must be positive.")
        first_step = 0.0 if first_step is None else self._first_step(first_step, None, None)
        self._controls(max_step, rtol, atol)
        if min_step < 0:
            raise ValueError("`min_step` must be nonnegative.")
        lower, upper = (-1, -1) if lband is None and uband is None else (lband or 0, uband or 0)
        if self.n and not (lower == upper == -1 or (0 <= lower < self.n and 0 <= upper < self.n)):
            raise ValueError(f"`lband` and `uband` must be at least 0 and less than {self.n}.")
        self._right = self.fun_single if vectorized else fun
        self._jacobian = None if jac is None else self._of_shape(jac, (self.n if lower < 0 else lower + upper + 1, self.n))
        self._evaluations = 0
        self._solver = None
        if self.n and t0 != t_bound:
            tolerances = [_nl.reshape(_nl.asarray(tolerance, dtype="float64"), (-1,)) for tolerance in (self.rtol, self.atol)]
            self._solver = _nl._numerical._lsoda(t0, self.y, t_bound, *tolerances, first_step, min_step, max_step, lower, upper)

    @staticmethod
    def _of_shape(jac, shape):
        """`jac`, a matrix or a function, as a function that answers a Tensor of `shape`."""
        def checked(matrix):
            matrix = _dense(matrix, "float64")
            if matrix.shape != shape:
                raise ValueError(f"`jac` is expected to have shape {shape}, but actually has {matrix.shape}.")
            return matrix
        if callable(jac):
            return lambda t, y: checked(jac(t, y))
        constant = checked(jac)
        return lambda t, y: constant

    def _read(self, value):
        """An answer of the right-hand side as a vector."""
        value = _nl.asarray(value, dtype="float64")
        return value if value.shape == (self.n,) else _nl.broadcast_to(value, (self.n,))

    def _step_impl(self):
        status, t, y, evaluations, self.njev = _nl._numerical._lsoda_step(self._solver, self._right, self._read, self._jacobian)
        self.nlu = self.njev
        self.nfev += evaluations - self._evaluations
        self._evaluations = evaluations
        if status:
            return False, self._MESSAGES[status]
        self.t = t
        self.y = y
        return True, None

    def _dense_output_impl(self):
        return _LsodaDenseOutput(self.t_old, self.t, *_nl._numerical._lsoda_interpolant(self._solver))


class _LsodaDenseOutput(DenseOutput):
    """The polynomial ``yh @ (1, x, x², …)``, x the time from the step's end over `h`."""

    def __init__(self, t_old, t, h, yh):
        super().__init__(t_old, t)
        self.h = h
        self.yh = yh

    def _call_impl(self, t):
        return _products(self.yh[:, 1:], [(t - self.t) / self.h] * (self.yh.shape[1] - 1)) + _beside(self.yh[:, 0], t)


class OdeResult(_RichResult):
    """The answer of :func:`solve_ivp`."""


_METHODS = {"RK23": RK23, "RK45": RK45, "DOP853": DOP853, "Radau": Radau, "BDF": BDF,
            "LSODA": LSODA}
_MESSAGES = {0: "The solver successfully reached the end of the integration interval.", 1: "A termination event occurred."}


def _root(f, a, b):
    """The zero of `f` between `a` and `b` by Brent's method, in the steps of ``scipy.optimize.brentq``, to 4 units of the
    precision."""
    tolerance = 4 * _EPS
    before, now = a, b
    f_before, f_now = f(a), f(b)
    if f_before == 0:
        return before
    if f_now == 0:
        return now
    if _math.isnan(f_before) or _math.isnan(f_now) or (f_before < 0) == (f_now < 0):
        raise ValueError("f(a) and f(b) must have different signs")
    other = f_other = step_before = step = 0.0
    for _ in range(100):
        if f_now != 0 and (f_before < 0) != (f_now < 0):  # the zero lies between the last two
            other, f_other = before, f_before
            step_before = step = now - before
        if abs(f_other) < abs(f_now):
            before, now, other = now, other, now
            f_before, f_now, f_other = f_now, f_other, f_now
        delta = (tolerance + tolerance * abs(now)) / 2
        half = (other - now) / 2
        if f_now == 0 or abs(half) < delta:
            return now
        trial = _math.inf
        if abs(step_before) > delta and abs(f_now) < abs(f_before):
            try:
                if before == other:  # the secant
                    trial = -f_now * (now - before) / (f_now - f_before)
                else:  # the inverse quadratic
                    to_before = (f_before - f_now) / (before - now)
                    to_other = (f_other - f_now) / (other - now)
                    trial = -f_now * (f_other * to_other - f_before * to_before) / (to_other * to_before * (f_other - f_before))
            except ZeroDivisionError:
                pass
        if 2 * abs(trial) < min(abs(step_before), 3 * abs(half) - delta):
            step_before, step = step, trial
        else:
            step_before = step = half
        before, f_before = now, f_now
        now += step if abs(step) > delta else _math.copysign(delta, half)
        f_now = f(now)
    raise RuntimeError(f"Failed to converge after 100 iterations, value is {now}.")


class _Event:
    """One of `events`: its function, the crossings it counts and those it allows."""

    def __init__(self, function, args):
        terminal = getattr(function, "terminal", None)
        if terminal is None or terminal == 0:
            self.allowed = _math.inf
        elif int(terminal) == terminal and terminal > 0:
            self.allowed = terminal
        else:
            raise ValueError("The `terminal` attribute of each event must be a boolean or positive integer.")
        self.direction = getattr(function, "direction", 0)
        self.function = function
        self.args = args
        self.count = 0
        self.times = []
        self.states = []
        self.last = None

    def __call__(self, t, y):
        return float(self.function(t, y, *self.args))

    def crosses(self, t, y):
        """Whether the event occurs between the last call and this one, in its direction; counted."""
        last, self.last = self.last, self(t, y)
        up = last <= 0 <= self.last and self.direction >= 0
        down = last >= 0 >= self.last and self.direction <= 0
        self.count += up or down
        return up or down


def solve_ivp(fun, t_span, y0, method='RK45', t_eval=None, dense_output=False, events=None, vectorized=False, args=None,
              **options):
    """The solution of ``dy/dt = fun(t, y)``, ``y(t0) = y0``, over `t_span`, ``(t0, tf)``, as
    ``scipy.integrate.solve_ivp``: `y0` a vector of `n` values, real or complex, `fun` called with a float and a Tensor of
    `n` values and answering as many.

    Args:
        fun: The right-hand side, called ``fun(t, y, *args)``.
        t_span: The first and the last time, the last before the first to go back.
        y0: The state at the first time.
        method: ``'RK45'`` (the default), ``'RK23'`` or ``'DOP853'`` (high precision), explicit Runge-Kutta methods;
            ``'Radau'`` or ``'BDF'`` for stiff problems; ``'LSODA'``, which finds out whether the problem is stiff; or a
            subclass of :class:`OdeSolver`.
        t_eval: The times at which to give the solution, in order; those of the steps by default.
        dense_output: Whether to give `sol`, the solution as a function of time.
        events: A function ``event(t, y, *args)``, or a list of them, whose zeros are found along the solution. Its
            attribute `terminal`, ``True`` or a number of zeros, ends the integration there; `direction`, positive or
            negative, keeps only the zeros crossed upwards or downwards.
        vectorized: Whether `fun` takes a matrix of states, a column each (used by the Jacobian's differences).
        args: More arguments of `fun`, `jac` and `events`.
        **options: The solver's: `first_step`, `max_step`, `rtol` (1e-3) and `atol` (1e-6, one for all or one for each
            component); for ``'Radau'``, ``'BDF'`` and ``'LSODA'`` `jac`, the Jacobian ``∂fun_i/∂y_j``, a matrix or a
            function ``jac(t, y, *args)`` (by finite differences by default); for the first two `jac_sparsity`, a matrix whose
            zeros are the Jacobian's, for fewer evaluations; for ``'LSODA'`` `lband` and `uband`, its bandwidths, and
            `min_step`. scipy.sparse's matrices are taken for either, written out.

    Returns:
        OdeResult: `t` and `y`, the times and the states, a column each; `sol`, an :class:`OdeSolution` or None;
        `t_events` and `y_events`, for each event its times and the states there, or None; `nfev`, `njev` and `nlu`, the
        evaluations of `fun` and of the Jacobian and the LU factorisations; `status` (0 the end reached, 1 ended by an
        event, -1 a step failed), `message` and `success`.

    Examples:
        >>> from numerical.integrate import solve_ivp
        >>> res = solve_ivp(lambda t, y: -0.5 * y, (0, 10), [2.0, 4.0], t_eval=[0.0, 1.0, 10.0], rtol=1e-8, atol=1e-10)
        >>> res.y.shape, res.success
        ((2, 3), True)
        >>> round(float(res.y[0, 1]), 6)  # 2 exp(-1/2)
        1.213061
    """
    if isinstance(method, str) and method in _METHODS:
        method = _METHODS[method]
    elif not (isinstance(method, type) and issubclass(method, OdeSolver)):
        raise ValueError(f"`method` must be one of {list(_METHODS)} or OdeSolver class.")
    t0, tf = map(float, t_span)
    if args is None:
        args = ()
    else:
        try:
            args = tuple(args)
        except TypeError as refused:
            raise TypeError(f"Supplied 'args' cannot be unpacked. Please supply `args` as a tuple (e.g. `args=({args},)`)"
                            ) from refused
        jac = options.get("jac")
        if callable(jac):
            options["jac"] = lambda t, y: jac(t, y, *args)
    if t_eval is not None:
        t_eval = _nl.asarray(t_eval)
        if len(t_eval.shape) != 1:
            raise ValueError("`t_eval` must be 1-dimensional.")
        t_eval = _nl.asarray(t_eval, dtype="float64").tolist()
        if any(t < min(t0, tf) or t > max(t0, tf) for t in t_eval):
            raise ValueError("Values in `t_eval` are not within `t_span`.")
        if (tf > t0 and any(a >= b for a, b in zip(t_eval, t_eval[1:]))) \
                or (tf < t0 and any(a <= b for a, b in zip(t_eval, t_eval[1:]))):
            raise ValueError("Values in `t_eval` are not properly sorted.")

    solver = method(lambda t, y: fun(t, y, *args), t0, y0, tf, vectorized=vectorized, **options)
    asked = 0  # of t_eval, those given
    times, states = ([t0], [solver.y]) if t_eval is None else ([], [])
    ends, interpolants = [t0], []
    if events is not None:
        events = [_Event(event, args) for event in ((events,) if callable(events) else events)]
        for event in events:
            event.last = event(t0, solver.y)

    status = None
    while status is None:
        message = solver.step()
        if solver.status == "finished":
            status = 0
        elif solver.status == "failed":
            status = -1
            break
        t_old, t, y = solver.t_old, solver.t, solver.y
        sol = solver.dense_output() if dense_output else None
        crossed = [event for event in events or () if event.crosses(t, y)]
        if crossed:
            sol = sol or solver.dense_output()
            roots = [(_root(lambda s, event=event: event(s, sol(s)), t_old, t), event) for event in crossed]
            if any(event.count >= event.allowed for event in crossed):
                roots.sort(key=lambda root: root[0], reverse=t < t_old)
                last = next(k for k, (_, event) in enumerate(roots) if event.count >= event.allowed)
                roots = roots[:last + 1]
                status = 1
            for root, event in roots:
                event.times.append(root)
                event.states.append(sol(root))
            if status == 1:
                t = roots[-1][0]
                y = sol(t)
        repeated = dense_output and len(ends) > 1 and ends[-1] == t  # ended where it stood
        if dense_output and not repeated:
            interpolants.append(sol)
            ends.append(t)
        if t_eval is None:
            if not repeated:
                times.append(t)
                states.append(y)
        else:
            reached = asked
            while reached < len(t_eval) and solver.direction * (t_eval[reached] - t) <= 0:
                reached += 1
            if reached > asked:
                sol = sol or solver.dense_output()
                times += t_eval[asked:reached]
                states.append(sol(_nl.asarray(t_eval[asked:reached])))
                asked = reached

    if t_eval is None:
        times, states = _nl.asarray(times), _nl.stack(states, axis=1)
    elif times:
        times, states = _nl.asarray(times), _nl.concat(states, axis=1)
    return OdeResult(
        message=_MESSAGES.get(status, message), success=status >= 0, status=status, t=times, y=states,
        sol=OdeSolution(ends, interpolants, alt_segment=method in (BDF, LSODA)) if dense_output else None,
        t_events=None if events is None else [_nl.asarray(event.times) for event in events],
        y_events=None if events is None else [_nl.stack(event.states) if event.states else _nl.asarray([]) for event in events],
        nfev=solver.nfev, njev=solver.njev, nlu=solver.nlu)
