"""numerical.interpolate's splines in the B-spline basis: BSpline's values, derivatives, antiderivatives, inserted knots and design
matrices to SciPy's bits where it is installed (the sums fused where its build fuses them), the interpolating, periodic, least-squares
and smoothing splines within rounding; without it, against what defines them; what SciPy refuses, or answers wrongly."""

import pickle
import unittest

import numerical
import numerical.interpolate as ni

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy.interpolate as si
except ImportError:  # pragma: no cover
    si = None


def _near(test, got, want, within=1e-10, label=""):
    """`got` holds `want`'s values within `within` of the largest, and its shape."""
    got, want = numerical.asarray(got), numerical.asarray(want)
    test.assertEqual(got.shape, want.shape, label)
    if want.size:
        scale = max(1.0, numerical.max(numerical.abs(want)).item())
        test.assertLessEqual(numerical.max(numerical.abs(got - want)).item(), within * scale, label)


class TestSplines(unittest.TestCase):

    def test_a_polynomial_back(self):
        x = numerical.asarray([0.0, 0.5, 1.5, 2.0, 3.0, 4.0, 4.5])
        at = numerical.asarray([0.25, 1.0, 3.7])
        for k in range(1, 6):
            s = ni.make_interp_spline(x, x**k, k)
            _near(self, s(at), at**k, label=k)
            _near(self, s(at, 1), k * at**(k - 1), label=k)
            _near(self, s.derivative()(at), k * at**(k - 1), label=k)
            _near(self, s.antiderivative()(at), at**(k + 1) / (k + 1), label=k)
            _near(self, s.integrate(0.5, 4), (4.0**(k + 1) - 0.5**(k + 1)) / (k + 1), label=k)
            _near(self, ni.make_lsq_spline(x, x**k, s.t, k)(at), at**k, label=k)
            _near(self, ni.PPoly.from_spline(s)(at), at**k, label=k)
        self.assertEqual(ni.make_interp_spline([0.0, 1.0, 2.0], [3, 4, 5], 0)([0.0, 0.5, 1.0, 2.0]).tolist(), [3.0, 3.0, 4.0, 5.0])
        self.assertEqual(ni.make_interp_spline([1.0], [3.0], 0)(1.0).item(), 3.0)

    def test_ends(self):
        x, y = [0.0, 1.0, 2.0, 4.0, 5.0], [0.0, 1.0, 0.0, 2.0, 1.0]
        for bc, order in (("clamped", 1), ("natural", 2)):
            s = ni.make_interp_spline(x, y, bc_type=bc)
            _near(self, s([0.0, 5.0], order), [0.0, 0.0])
            _near(self, s([0.5, 3.0]), ni.CubicSpline(x, y, bc_type=bc)([0.5, 3.0]))
            _near(self, ni.make_interp_spline(x, y, bc_type=(bc, bc))(3.0), s(3.0))
        s = ni.make_interp_spline(x, y, bc_type=([(1, 2.0)], [(2, 1j)]))
        self.assertEqual(s.c.dtype, "complex128")
        _near(self, s(0.0, 1), 2.0 + 0j)
        _near(self, s(5.0, 2), 1j)
        s = ni.make_interp_spline(x, y, bc_type=([(2, 0.0), (1, 0.5)], None))
        _near(self, s(0.0, 1), 0.5)

    def test_periodic(self):
        x = numerical.linspace(0, 1, 9)
        y = numerical.exp(2j * numerical.pi * x)
        for k in (2, 3, 4, 5):
            s = ni.make_interp_spline(x, numerical.stack([y, 2 * y], axis=1), k, bc_type="periodic")
            _near(self, s(x)[:, 0], y)
            _near(self, s(x + 3)[:, 1], 2 * y)
            self.assertEqual((s.extrapolate, s.antiderivative().extrapolate, s.derivative().extrapolate, s.derivative(-1).extrapolate), ("periodic", False, "periodic", False))
            _near(self, s.integrate(0.25, 2.25), [0j, 0j])
            _near(self, s.insert_knot(0.3, 2)(x + 0.1), s(x + 0.1))

    def test_least_squares_and_smoothing(self):
        x = numerical.linspace(0, 6, 40)
        y = numerical.sin(x)
        noise = numerical.asarray([0.1, -0.1] * 20)
        t = [0.0] * 4 + [2.0, 4.0] + [6.0] * 4
        for method in ("qr", "norm-eq"):
            s = ni.make_lsq_spline(x, y + noise, t, method=method)
            left = (s(x) - y - noise) @ ni.BSpline.design_matrix(x, t, 3).toarray()
            _near(self, left, numerical.zeros(6))
            _near(self, ni.make_lsq_spline(x, (y + noise) * 1j, t, method=method)(x), s(x) * 1j)
        _near(self, ni.make_smoothing_spline(x, y, lam=0)(x), y)
        smooth = ni.make_smoothing_spline(x, y + noise)
        self.assertLess(numerical.linalg.norm(smooth(x) - y).item(), 0.5 * numerical.linalg.norm(noise).item())
        both = ni.make_smoothing_spline(x, numerical.stack([y + noise, 2 * (y + noise)]), axis=1)
        _near(self, both(1.0), [smooth(1.0).item(), 2 * smooth(1.0).item()], 1e-6)

    def test_the_object(self):
        s = ni.BSpline([0, 0, 1, 2, 2], numerical.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), 1, axis=1)
        self.assertEqual((s.c.shape, s.axis, s.k, s.extrapolate), ((3, 2), 1, 1, True))
        self.assertEqual(s([[0.0, 1.0, 2.0]]).shape, (2, 1, 3))
        self.assertEqual(s(1.0).tolist(), [2.0, 5.0])
        t, c, k = s.tck
        self.assertEqual((t.tolist(), c.shape, k), ([0.0, 0.0, 1.0, 2.0, 2.0], (3, 2), 1))
        self.assertEqual(pickle.loads(pickle.dumps(s))(1.5).tolist(), s(1.5).tolist())
        self.assertEqual(ni.PPoly.from_spline(s)([0.5, 1.5]).tolist(), s([0.5, 1.5]).tolist())
        self.assertEqual(ni.PPoly.from_spline(s, False).extrapolate, False)
        self.assertEqual(ni.PPoly.from_spline((t, c, k))(1.5).tolist(), s(1.5).tolist())
        element = ni.BSpline.basis_element([0, 1, 2])
        self.assertEqual(element([0.0, 0.5, 1.0, 1.5]).tolist(), [0.0, 0.5, 1.0, 0.5])
        m = ni.BSpline.design_matrix([0.5, 2.0], [0, 0, 1, 2, 2], 1)
        self.assertEqual((m.format, m.toarray().tolist()), ("csr", [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))
        self.assertEqual(ni.BSpline.design_matrix([2.5], [0, 0, 1, 2, 2], 1, "periodic").toarray().tolist(), [[0.5, 0.5, 0.0]])
        self.assertEqual(ni.BSpline.design_matrix([], [0, 0, 1, 2, 2], 1).shape, (0, 3))

    def test_what_scipy_answers_wrongly(self):
        s = ni.BSpline([0, 0, 0, 1, 2, 2, 2], numerical.asarray([1.0, 2.0, 3.0, 4.0]) * (1 + 2j), 2)
        _near(self, s.integrate(0, 2), (5 + 0j) * (1 + 2j))
        self.assertEqual(ni.BSpline([0, 0, 1, 1], [[1.0], [2.0]], 1).integrate(5, 6, extrapolate=False).tolist(), [0.0])
        x = numerical.arange(6.0)
        with self.assertRaises(numerical.LinAlgError):
            ni.make_lsq_spline(x, x, [0, 0, 0, 0.1, 0.2, 5, 5, 5], 2)

    def test_refusals(self):
        x, y = [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, 1.0, 0.0]
        t = [0, 0, 1, 1]
        b = ni.BSpline
        nan = float("nan")
        cases = [
            (lambda: b(t, [1.0, 2.0], -1), "cannot be negative"),
            (lambda: b([t], [1.0, 2.0], 1), "one-dimensional"),
            (lambda: b(t, [1.0, 2.0], 2), "Need at least 6 knots"),
            (lambda: b([0, 1, 0, 1], [1.0, 2.0], 1), "non-decreasing"),
            (lambda: b([0, 1, 1, 2], [1.0, 2.0], 1), "two internal knots"),
            (lambda: b([0, 0, 1, nan], [1.0, 2.0], 1), "nans or infs"),
            (lambda: b(t, [1.0], 1), "inconsistent"),
            (lambda: b(t, 1.0, 1), "out of bounds"),
            (lambda: b(t, [1.0, 2.0], 1, axis=1), "out of bounds"),
            (lambda: b(t, [1.0, 2.0], 1).derivative(2), "Order of derivative"),
            (lambda: b(t, [1.0, 2.0], 1).insert_knot(3), "Cannot insert a knot"),
            (lambda: b(t, [1.0, 2.0], 1).insert_knot(0.5, 0), "must be positive"),
            (lambda: b([0, 1, 2, 3, 4, 5], [1.0, 2.0, 1.0], 2, "periodic").insert_knot(2.5), "internal knots"),
            (lambda: b.basis_element([1.0]), "at least 2 knots"),
            (lambda: b.design_matrix([0.5], t, -1), "cannot be negative"),
            (lambda: b.design_matrix([0.5], [0, 1, 0, 1], 1), "sorted"),
            (lambda: b.design_matrix([0.5], t, 2), "not enough"),
            (lambda: b.design_matrix([2.0], t, 1), "Out of bounds"),
            (lambda: b.design_matrix([nan], t, 1), "infs or nans"),
            (lambda: ni.make_interp_spline(x, y, bc_type="odd"), "Unknown boundary"),
            (lambda: ni.make_interp_spline(x, y, bc_type=5), "Unknown boundary"),
            (lambda: ni.make_interp_spline(x, y, bc_type=([1], [2])), "pairs of"),
            (lambda: ni.make_interp_spline(x, y, bc_type=([(1, [0.0, 1.0])], [(1, 0.0)])), "the shape"),
            (lambda: ni.make_interp_spline(x, y, bc_type=([(4, 0.0)], [(1, 0.0)])), "Bad boundary"),
            (lambda: ni.make_interp_spline(x, y, bc_type=([(1, 0.0)], None)), "number of derivatives"),
            (lambda: ni.make_interp_spline(x, y, 0, bc_type="natural"), "k=0"),
            (lambda: ni.make_interp_spline(x, y, 1, bc_type="natural"), "k=1"),
            (lambda: ni.make_interp_spline(x, y, -1), "non-negative"),
            (lambda: ni.make_interp_spline([x], y), "1D"),
            (lambda: ni.make_interp_spline([1j, 2], [0, 1], 1), "real"),
            (lambda: ni.make_interp_spline([], []), "one point"),
            (lambda: ni.make_interp_spline([1.0], [1.0]), "two points"),
            (lambda: ni.make_interp_spline(x, y[:3]), "incompatible"),
            (lambda: ni.make_interp_spline([0, 1, 1, 2, 3], y), "duplicates"),
            (lambda: ni.make_interp_spline(x[::-1], y), "increasing"),
            (lambda: ni.make_interp_spline(x, [0, 1, 2, 3, nan]), "infs or nans"),
            (lambda: ni.make_interp_spline(x, [0, 1, 2, 3, nan], check_finite=False), "finite"),
            (lambda: ni.make_interp_spline(x, [0, 1, 2, 3, 4], bc_type="periodic"), "First and last"),
            (lambda: ni.make_interp_spline(x, y, 1, [0, 0, 2, 1, 3, 4, 4]), "sorted"),
            (lambda: ni.make_interp_spline(x, y, 1, [0, 0, 4, 4]), "need at least"),
            (lambda: ni.make_interp_spline(x, y, 1, [1, 1, 2, 3, 3.5, 4, 4]), "Out of bounds"),
            (lambda: ni.make_interp_spline(x, y, 1, [0, 0, 0.1, 0.2, 0.3, 4, 4]), "undetermined"),
            (lambda: ni.make_lsq_spline([x], y, t, 1), "1-D"),
            (lambda: ni.make_lsq_spline(x, y, t, -1), "non-negative"),
            (lambda: ni.make_lsq_spline([0.0], [0.0], t, 1), "more x points"),
            (lambda: ni.make_lsq_spline(x, y, [0, 1, 0, 1], 1), "increasing"),
            (lambda: ni.make_lsq_spline(x, y[:2], t, 1), "incompatible"),
            (lambda: ni.make_lsq_spline(x, y, [0, 4, 4], 1), "Need at least"),
            (lambda: ni.make_lsq_spline(x, y, t, 1), "Out of bounds"),
            (lambda: ni.make_lsq_spline(x, y, [0, 0, 4, 4], 1, [1.0]), "incompatible"),
            (lambda: ni.make_lsq_spline(x, y, [0, 0, 4, 4], 1, method="svd"), "Unknown method"),
            (lambda: ni.make_lsq_spline([0, 1, 1, 2, 4], y, [0, 0, 4, 4], 1, method="norm-eq"), "strictly increasing"),
            (lambda: ni.make_lsq_spline([0, 2, 1, 2, 4], y, [0, 0, 4, 4], 1), "non-decreasing"),
            (lambda: ni.make_lsq_spline(x, y, [0, 0, 1, 2, 2.5, 3, 4, 4], 1), "nc = 6 > m = 5"),
            (lambda: ni.make_smoothing_spline(x, [1j] * 5), "real"),
            (lambda: ni.make_smoothing_spline(x, y[:4]), "should be 1D"),
            (lambda: ni.make_smoothing_spline([0, 1, 1, 2, 3], y), "ascending"),
            (lambda: ni.make_smoothing_spline(x, y, [1, 1, 0, 1, 1]), "weights"),
            (lambda: ni.make_smoothing_spline(x[:4], y[:4]), "at least 5"),
            (lambda: ni.make_smoothing_spline(x, y, lam=-1), "non-negative"),
        ]
        for index, (call, message) in enumerate(cases):
            with self.subTest(index), self.assertRaisesRegex(ValueError, message):
                call()
        with self.assertRaises(NotImplementedError):
            b(t, [1.0, 2.0], 1)(0.5, -1)
        with self.assertRaises(NotImplementedError):
            ni.make_interp_spline(x, y, t=[0] * 4 + [2] + [4] * 4, bc_type="periodic")
        with self.assertRaises(NotImplementedError):
            b.from_power_basis(ni.PchipInterpolator(x, y))
        with self.assertRaises(TypeError):
            b.from_power_basis(ni.CubicSpline(x, y), "odd")
        self.assertEqual(ni.make_interp_spline(x, numerical.zeros((5, 0))).c.shape, (5, 0))

    def test_from_power_basis(self):
        x = [0.0, 1.0, 2.5, 3.0, 5.0]
        y = numerical.asarray([[1.0, 3.0, 2.0, 4.0, 1.0], [0.0, 2j, 5.0, 1.0, 0.0]])
        at = numerical.asarray([0.5, 2.5, 4.0, 5.0])
        for bc in ("not-a-knot", "natural", "clamped", "periodic"):
            p = ni.CubicSpline(x, y, axis=1, bc_type=bc)
            _near(self, ni.BSpline.from_power_basis(p, bc)(at), p(at), label=bc)


@unittest.skipIf(np is None or si is None, "NumPy and SciPy are not installed")
class TestAgainstSciPy(unittest.TestCase):

    def _same(self, got, want, label):
        got, want = np.asarray(got), np.asarray(want)
        self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype), label)
        self.assertTrue(np.array_equal(got, want, equal_nan=True), label)

    def _continues(self, spline, t, k, n):
        """A repeated end: the values and the integral there are the last interval's that is not empty."""
        before = t[t < t[n]][-1]
        inside = np.linspace(before, t[n], k + 2)[:-1]
        c = np.asarray(spline(inside)).reshape(k + 1, -1)
        want = np.stack([np.polyval(np.polyfit(inside - before, column, k), t[n] - before) for column in c.T])
        if spline.extrapolate != "periodic":
            _near(self, np.asarray(spline(t[n])).reshape(-1), want, 1e-6)

    def test_a_repeated_end(self):
        element = ni.BSpline.basis_element([0.0, 1.0, 2.0, 2.0])
        self.assertAlmostEqual(element.integrate(0, 2).item(), 2 / 3, places=14)
        one = ni.BSpline([0, 0, 0, 1, 2, 2, 2, 2], [1.0] * 5, 2)
        self.assertEqual(one([1.999, 2.0]).tolist(), [1.0, 1.0])
        self.assertEqual(np.asarray(ni.BSpline.design_matrix([1.0, 2.0], one.t, 2).toarray()).sum(axis=1).tolist(), [1.0, 1.0])
        s = ni.BSpline([0, 0, 0, 1, 2, 2, 2], [1.0, 2.0, 3.0, 4.0], 2)
        for more in (1, 2):
            self.assertAlmostEqual(s.insert_knot(2.0, more).integrate(0, 2).item(), s.integrate(0, 2).item(), places=13)
        with self.assertRaises(ValueError):
            ni.make_smoothing_spline(np.arange(6.0), np.arange(6.0) ** 2, lam=np.inf)

    def test_to_the_bit(self):
        rng = np.random.default_rng(20261223)
        for case in range(300):
            k, extra = int(rng.integers(0, 7)), int(rng.integers(1, 9))
            n = k + extra
            t = np.sort(rng.random(n + k + 1) * 5) if case % 2 else np.sort(rng.integers(0, 6, n + k + 1)).astype(float)
            c = rng.standard_normal((n, 2)) if case % 3 else rng.standard_normal(n) + 1j * rng.standard_normal(n)
            past = [True, False, "periodic"][case % 3]
            if t[k] == t[n]:
                continue
            ours, theirs = ni.BSpline(t, c, k, past), si.BSpline(t, c, k, past)
            x = np.concatenate([rng.uniform(t[0] - 1, t[-1] + 1, 9), t, [np.nan]])
            if k and t[n - 1] == t[n]:  # at the end and past it, SciPy's take the polynomial of an empty interval: zero
                self._continues(ours, t, k, n)
                x = np.where(x >= t[n], np.nan, x) if past != "periodic" else rng.uniform(t[k], t[n], 9)
            for nu in range(k + 1):
                self._same(ours(x, nu), theirs(x, nu), (case, nu))
            if np.unique(t).size == t.size:
                nu = int(rng.integers(0, k + 1))
                self._same(ours.derivative(nu)(x), theirs.derivative(nu)(x), (case, nu))
            self._same(ours.antiderivative().c, theirs.antiderivative().c, case)
            if past != "periodic":
                at = float(rng.uniform(t[k], t[n]))
                self._same(ours.insert_knot(at).c, theirs.insert_knot(at).c, case)
            inside = rng.uniform(t[k], t[n], 5)
            self._same(ni.BSpline.design_matrix(inside, t, k).toarray(), si.BSpline.design_matrix(inside, t, k).toarray(), case)

    def test_the_splines_through_data(self):
        rng = np.random.default_rng(7)
        for case in range(60):
            n = int(rng.integers(8, 30))
            x = np.cumsum(rng.uniform(0.3, 1.0, n))
            y = rng.standard_normal((n, 2))
            y[-1] = y[0]
            for k, bc in ((2, None), (3, None), (3, "natural"), (3, "clamped"), (5, None), (2, "periodic"), (3, "periodic"), (4, "periodic")):
                ours, theirs = ni.make_interp_spline(x, y, k, bc_type=bc), si.make_interp_spline(x, y, k, bc_type=bc)
                self._same(ours.t, theirs.t, (k, bc))
                _near(self, ours.c, theirs.c, 1e-9, (case, k, bc))
            t = np.r_[[x[0]] * 4, x[3:-3:3], [x[-1]] * 4]
            w = rng.uniform(0.5, 2, n)
            _near(self, ni.make_lsq_spline(x, y, t, w=w).c, si.make_lsq_spline(x, y, t, w=w).c, 1e-9, case)
            lam = float(10 ** rng.uniform(-2, 2))
            _near(self, ni.make_smoothing_spline(x, y[:, 0], w, lam).c, si.make_smoothing_spline(x, y[:, 0], w, lam).c, 1e-8, case)
            if case < 5:
                _near(self, ni.make_smoothing_spline(x, y[:, 0], w).c, si.make_smoothing_spline(x, y[:, 0], w).c, 1e-3, case)


if __name__ == "__main__":
    unittest.main()
