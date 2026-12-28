"""numerical.interpolate against scipy.interpolate where SciPy is installed: PPoly's values, derivatives,
antiderivatives and integrals, CubicHermiteSpline, PchipInterpolator and Akima1DInterpolator to the bit (SciPy's
multiply-adds fused where its build fuses them); CubicSpline to the bit where SciPy's LAPACK is OpenBLAS's on x86-64
(the tridiagonal solve LAPACK's gtsv) but for three points not-a-knot at both ends (SciPy's dense solve), within
rounding elsewhere; SciPy's refusals, their types and messages."""

import copy
import math
import pickle
import platform
import unittest

import numerical
import numerical.interpolate as ni

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy
    import scipy.interpolate as si
except ImportError:  # pragma: no cover
    si = None


def _same(test, want, got, label):
    """`got` (a Tensor) holds `want`'s shape, dtype and bytes."""
    got = np.asarray(got)
    want = np.asarray(want)
    test.assertEqual((got.shape, got.dtype), (want.shape, want.dtype), label)
    test.assertEqual(got.tobytes(), want.tobytes(), label)


def _scipy_gtsv_is_reference():
    """Whether SciPy's LAPACK solves a tridiagonal system as the reference gtsv, unfused: OpenBLAS's on x86-64."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        lapack = scipy.show_config(mode="dicts")["Build Dependencies"]["lapack"]["name"]
    except Exception:  # pragma: no cover
        return False
    return "openblas" in lapack.lower()


@unittest.skipIf(np is None or si is None, "NumPy and SciPy are not installed")
class TestAgainstSciPy(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(20261221)

    def _points(self, x):
        return self.rng.uniform(x.min() - 1, x.max() + 1, (3, 4))

    def test_ppoly_is_scipys_to_the_bit(self):
        rng = self.rng
        for trial in range(120):
            k, m = int(rng.integers(1, 7)), int(rng.integers(1, 9))
            extra = tuple(int(e) for e in rng.integers(1, 3, rng.integers(0, 3)))
            x = np.sort(rng.uniform(-3, 3, m + 1))
            if trial % 3 == 0:
                x = x[::-1].copy()
            c = rng.standard_normal((k, m) + extra)
            if trial % 4 == 0:
                c = c + 1j * rng.standard_normal(c.shape)
            extrapolate = [True, False, "periodic"][trial % 3]
            axis = int(rng.integers(0, len(extra) + 1)) if extra else 0
            if axis:  # the interpolation axes at axis and axis + 1, as SciPy's moves take them back to the front
                c = np.moveaxis(np.moveaxis(c, 0, axis + 1), 0, axis + 1)
            want, got = si.PPoly(c, x, extrapolate=extrapolate, axis=axis), ni.PPoly(c, x, extrapolate=extrapolate, axis=axis)
            points = self._points(x)
            for nu in (0, 1, 2):
                _same(self, want(points, nu), got(points, nu), f"call {trial} nu={nu}")
            for nu in (1, -1, 2, -2):
                _same(self, want.derivative(nu).c, got.derivative(nu).c, f"derivative {trial} nu={nu}")
                _same(self, want.derivative(nu)(points), got.derivative(nu)(points), f"derivative call {trial} nu={nu}")
            a, b = rng.uniform(-8, 8, 2)
            _same(self, want.integrate(a, b), got.integrate(a, b), f"integrate {trial}")
            _same(self, want(points, 0, extrapolate=False), got(points, 0, extrapolate=False), f"no extrapolation {trial}")

    def test_hermite_pchip_and_akima_are_scipys_to_the_bit(self):
        rng = self.rng
        for trial in range(80):
            n = int(rng.choice([2, 3, 4, 7, 20]))
            extra = tuple(int(e) for e in rng.integers(1, 3, rng.integers(0, 2)))
            x = np.cumsum(rng.uniform(0.1, 2, n)) - 3
            y = rng.standard_normal((n,) + extra)
            axis = int(rng.integers(0, y.ndim))
            ym = np.moveaxis(y, 0, axis)
            dydx = np.moveaxis(rng.standard_normal(y.shape), 0, axis)
            points = self._points(x)
            pairs = [(si.CubicHermiteSpline(x, ym, dydx, axis=axis), ni.CubicHermiteSpline(x, ym, dydx, axis=axis)),
                     (si.CubicHermiteSpline(x, ym + 1j * ym, dydx, axis=axis), ni.CubicHermiteSpline(x, ym + 1j * ym, dydx, axis=axis)),
                     (si.PchipInterpolator(x, ym, axis=axis), ni.PchipInterpolator(x, ym, axis=axis)),
                     (si.Akima1DInterpolator(x, ym, axis=axis), ni.Akima1DInterpolator(x, ym, axis=axis)),
                     (si.Akima1DInterpolator(x, ym, axis=axis, method="makima"), ni.Akima1DInterpolator(x, ym, axis=axis, method="makima"))]
            for want, got in pairs:
                label = f"{type(got).__name__} {trial} n={n}"
                _same(self, want.c, got.c, label)
                _same(self, want(points), got(points), label)
                _same(self, want(points, 1), got(points, 1), label)
                self.assertIs(type(got.derivative()), type(got))
            _same(self, si.pchip_interpolate(x, ym, points, axis=axis), ni.pchip_interpolate(x, ym, points, axis=axis), "pchip_interpolate")
            for want, got in zip(si.pchip_interpolate(x, ym, points, der=[0, 1], axis=axis), ni.pchip_interpolate(x, ym, points, der=[0, 1], axis=axis)):
                _same(self, want, got, "pchip_interpolate der")

    def test_cubic_spline_is_scipys(self):
        rng = self.rng
        exact = _scipy_gtsv_is_reference()
        for trial in range(60):
            n = int(rng.choice([2, 3, 4, 5, 9, 30]))
            extra = tuple(int(e) for e in rng.integers(1, 3, rng.integers(0, 2)))
            x = np.cumsum(rng.uniform(0.1, 2, n)) - 3
            y = rng.standard_normal((n,) + extra)
            if trial % 4 == 0:
                y = y + 1j * rng.standard_normal(y.shape)
            shape = y.shape[1:]
            periodic = y.copy()
            periodic[-1] = periodic[0]
            for bc in ["not-a-knot", "clamped", "natural", ((1, rng.standard_normal(shape)), (2, rng.standard_normal(shape))),
                       ("natural", "not-a-knot"), ((2, rng.standard_normal(shape)), "clamped"), "periodic"]:
                values = periodic if bc == "periodic" else y
                want, got = si.CubicSpline(x, values, bc_type=bc), ni.CubicSpline(x, values, bc_type=bc)
                points = self._points(x)
                label = f"{trial} n={n} bc={bc if isinstance(bc, str) else 'pair'}"
                dense = n == 3 and bc == "not-a-knot"
                if exact and not dense:
                    _same(self, want.c, got.c, label)
                    _same(self, want(points), got(points), label)
                else:
                    np.testing.assert_allclose(np.asarray(got(points)), want(points), rtol=1e-12, atol=1e-12, err_msg=label)
                self.assertEqual(got.extrapolate, want.extrapolate, label)

    def test_refusals_are_scipys(self):
        cases = [
            (lambda m: m.PPoly([1.0, 2.0], [0.0, 1.0]), ValueError),
            (lambda m: m.PPoly([[1.0], [2.0]], [0.0, 1.0, 2.0]), ValueError),
            (lambda m: m.PPoly([[1.0, 2.0]], [0.0, 2.0, 1.0]), ValueError),
            (lambda m: m.PPoly([[1.0]], [0.0, 1.0], axis=1), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 1.0], [1.0, 2.0, 3.0]), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, np.inf], [1.0, 2.0, 3.0]), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, np.nan, 3.0]), ValueError),
            (lambda m: m.CubicSpline([0.0], [1.0]), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0]), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], bc_type="periodic"), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], bc_type=("periodic", "natural")), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], bc_type=((3, 0.0), "natural")), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], bc_type="sideways"), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], bc_type=("natural",)), ValueError),
            (lambda m: m.CubicSpline([0.0, 1.0, 2.0], [[1.0, 2.0], [2.0, 1.0], [1.0, 0.0]], bc_type=((1, [0.0]), "natural")), ValueError),
            (lambda m: m.PchipInterpolator([0.0, 1.0, 2.0], [1.0, 2.0j, 1.0]), ValueError),
            (lambda m: m.Akima1DInterpolator([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], method="spline"), NotImplementedError),
            (lambda m: m.Akima1DInterpolator([0.0, 1.0, 2.0, 3.0], [1.5e308, -1.5e308, 1.5e308, -1.5e308]), ValueError),
            (lambda m: m.CubicHermiteSpline([0.0, 1.0], [1.0, 2.0], [0.0]), ValueError),
            (lambda m: m.PPoly([[1.0]], [0.0, 1.0])(0.5, -1), ValueError),
            (lambda m: m.PPoly([[1.0]], [0.0, 1.0]).integrate(np.nan, 1.0), ValueError),
        ]
        for i, (case, kind) in enumerate(cases):
            with self.assertRaises(kind) as want, np.errstate(all="ignore"):  # SciPy's overflow warns on its way
                case(si)
            with self.assertRaises(kind) as got:
                case(ni)
            self.assertEqual(str(got.exception), str(want.exception), f"case {i}")


class TestWithoutSciPy(unittest.TestCase):

    def test_a_spline_through_a_cubic_is_the_cubic(self):
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [v ** 3 for v in x]
        spline = ni.CubicSpline(x, y)  # not-a-knot reproduces a cubic, to rounding
        for got, want in zip(spline([0.5, 2.5]).tolist(), [0.125, 15.625]):
            self.assertTrue(math.isclose(got, want, rel_tol=1e-14), (got, want))
        self.assertTrue(math.isclose(spline.integrate(0.0, 4.0).tolist(), 64.0, rel_tol=1e-14))
        self.assertTrue(math.isclose(spline.derivative()(2.0).tolist(), 12.0, rel_tol=1e-14))
        self.assertEqual(spline([1.0, 3.0]).tolist(), [1.0, 27.0])  # at the points, their values exactly
        self.assertIsInstance(spline, ni.PPoly)
        self.assertEqual(spline.c.shape, (4, 4))

    def test_akima_does_not_extrapolate_by_default(self):
        p = ni.Akima1DInterpolator([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        self.assertTrue(np is None or bool(np.isnan(np.asarray(p([3.0]))).all()))
        self.assertEqual(p.extrapolate, False)



class PeriodicEnds(unittest.TestCase):
    def test_no_finite_point_is_nan(self):
        for scale in (1e-3, 0.7, 13.0):
            for shift in range(40):
                x = [scale * (v + 0.1 * shift) for v in (0.0, 0.3, 1.1, 1.7)]
                p = ni.PPoly([[1.0, 2.0, 3.0]], x, "periodic")
                below = math.nextafter(x[0], -math.inf)
                for point in (below, x[0] - 1e-17, x[-1], math.nextafter(x[-1], math.inf)):
                    self.assertFalse(math.isnan(p(point).item()), (scale, shift, point))
                    self.assertFalse(math.isnan(p.integrate(point, point + scale).item()), (scale, shift, point))

    def test_falling_breakpoints(self):
        rising = ni.PPoly([[3.0, 1.0]], [0.0, 1.0, 2.0], "periodic")
        falling = ni.PPoly([[1.0, 3.0]], [2.0, 1.0, 0.0], "periodic")
        for a, b in ((0, 2), (0.5, 1.5), (-3.25, 7.5), (1.5, 0.5)):
            self.assertAlmostEqual(abs(falling.integrate(a, b).item()), abs(rising.integrate(a, b).item()), places=12)
        self.assertEqual(falling([0.5, 1.5, 2.5, -0.5]).tolist(), rising([0.5, 1.5, 2.5, -0.5]).tolist())


class OneCheckForManyCalls(unittest.TestCase):
    """A curve is checked and copied at its first call alone, and again where its parts are others."""

    def curves(self):
        x = numerical.linspace(0.0, 1.0, 9)
        return (numerical.interpolate.CubicSpline(x, numerical.sin(x)), numerical.interpolate.make_interp_spline(x, numerical.sin(x)),
                numerical.interpolate.PPoly(numerical.ones((2, 8)) * (1 + 2j), x))

    def test_other_parts_are_seen(self):
        for curve in self.curves():
            before, whole = curve(0.3).item(), curve.integrate(0.0, 1.0).item()
            curve.c = curve.c * 2.0
            self.assertEqual(curve(0.3).item(), 2.0 * before)
            self.assertEqual(curve.integrate(0.0, 1.0).item(), 2.0 * whole)

    def test_a_copy_and_a_pickle(self):
        for curve in self.curves():
            here = curve([0.1, 0.9]).tolist()
            for other in (copy.copy(curve), copy.deepcopy(curve), pickle.loads(pickle.dumps(curve))):
                self.assertEqual(other([0.1, 0.9]).tolist(), here)

    def test_the_parts_are_not_read_again(self):
        x = numerical.arange(400001.0)
        curve = numerical.interpolate.PPoly(numerical.ones((4, 400000)), x)
        curve(0.5)
        made = curve._prepared[3]
        curve(1.5, 1)
        curve.integrate(0.0, 2.0)
        self.assertIs(curve._prepared[3], made)

    def test_what_the_extension_refuses(self):
        curve = numerical._numerical._ppoly(numerical.ones((2, 1)), numerical.asarray([0.0, 1.0]), False)
        point = numerical.asarray([0.5])
        call, integrate = numerical._numerical._curve_call, numerical._numerical._curve_integrate
        self.assertRaises(ValueError, call, curve, point, -1, 1)
        self.assertRaises(ValueError, call, curve, point, 0, 3)
        self.assertRaises(ValueError, integrate, curve, 0.0, 1.0, -1)
        self.assertRaises(ValueError, call, object(), point, 0, 1)


if __name__ == "__main__":
    unittest.main()
