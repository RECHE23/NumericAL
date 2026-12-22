"""numerical.differentiate against scipy.differentiate where SciPy is installed: statuses, iterations, evaluations and
abscissae alike, derivatives to the rounding of the differences, refusals and messages; without it, against the true
derivatives. Its weights against the moments that define them, in rationals."""

import fractions
import inspect
import math
import unittest
import warnings

import numerical
import numerical.differentiate as nd

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy
    import scipy.differentiate as sd
    _SCIPY_118 = tuple(int(part) for part in scipy.__version__.split(".")[:2]) >= (1, 18)
except ImportError:  # pragma: no cover  (none, or one before 1.15)
    sd = None
    _SCIPY_118 = False


def _rosenbrock(m):
    return lambda x: m.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2, axis=0)


class Weights(unittest.TestCase):

    def test_the_weights_differentiate_every_polynomial_of_their_degree(self):
        for factor in (2.0, 1.5, 3.0, 0.5):
            for n in (1, 2, 3, 4, 8, 12):
                central, right = nd._derivative_weights(factor, n)
                steps = [1.0 / factor ** k for k in range(n)]
                sided = [0.0] + [1.0 / math.sqrt(factor) ** k for k in range(2 * n)]
                for nodes, weights in (([-h for h in reversed(steps)] + [0.0] + steps, central), (sided, right)):
                    nodes, weights = ([fractions.Fraction(v) for v in values] for values in (nodes, weights))
                    for degree in range(2 * n + 1):
                        terms = [w * node ** degree for w, node in zip(weights, nodes)]
                        self.assertLessEqual(abs(sum(terms) - (degree == 1)), sum(map(abs, terms)) * fractions.Fraction(1, 2 ** 53),
                                             (factor, n, degree))
                self.assertEqual(central[n], 0.0)
                self.assertEqual(central, tuple(-weight for weight in reversed(central)))

    def test_the_known_formulas(self):
        self.assertEqual(nd._derivative_weights(2.0, 1)[0], (-0.5, 0.0, 0.5))
        self.assertEqual(nd._derivative_weights(4.0, 1)[1], (-3.0, -1.0, 4.0))  # at 0, 1 and 1/2

    def test_factors_that_leave_no_formula(self):
        for factor in (1.0, 1e200, math.inf):
            with self.assertRaisesRegex(numerical.linalg.LinAlgError, "Singular matrix"):
                nd.derivative(numerical.exp, 1.0, step_factor=factor)
        for factor in (0.0, 1e-200):
            res = nd.derivative(numerical.exp, 1.0, step_factor=factor)
            self.assertEqual((res.status, res.success, math.isnan(res.df)), (-3, False, True))


class Derivatives(unittest.TestCase):

    def test_high_orders_keep_their_digits(self):
        x = numerical.linspace(1.5, 3.0, 50)
        for order in (2, 8, 16, 20, 30):
            for direction in (0, 1, -1):
                res = nd.derivative(numerical.exp, x, order=order, step_direction=direction)
                if 2 < order < 30:
                    self.assertTrue(bool(numerical.all(res.success)), (order, direction))
                self.assertTrue(bool(numerical.allclose(res.df, numerical.exp(x), rtol=1e-3 if order == 2 else 1e-6)))
            central = nd.derivative(numerical.exp, x, order=order)
            self.assertTrue(bool(numerical.allclose(central.df, numerical.exp(x), rtol=1e-6 if order == 2 else 1e-9)), order)

    def test_a_scalar_answers_tensors_of_rank_0(self):
        res = nd.derivative(numerical.sin, 0)
        self.assertEqual(res.df.shape, ())
        self.assertEqual((res.success, res.status, res.nfev, res.x), (True, 0, 9 + 2 * (res.nit - 1), 0.0))
        self.assertAlmostEqual(res.df, 1.0, places=12)
        self.assertEqual(list(res), ["success", "status", "df", "error", "nit", "nfev", "x"])
        self.assertEqual(dir(res), sorted(res))
        self.assertIn("\n  status: numerical.Tensor(0, dtype=int64)\n", repr(res))
        self.assertEqual(repr(nd._RichResult()), "_RichResult()")
        with self.assertRaises(AttributeError):
            res.message

    def test_the_points_done_are_not_evaluated_again(self):
        shapes = []

        def f(x, a):
            self.assertEqual(a.shape, x.shape[:1] + (1,) * (len(x.shape) - 1))
            shapes.append(x.shape)
            return numerical.exp(a * x)

        res = nd.derivative(f, [0.1, 3.0, 0.1], args=([1.0, 9.0, 2.0],), order=4)
        self.assertEqual(shapes[:2], [(3,), (3, 4)])
        self.assertEqual(sorted(shapes[2:], reverse=True), shapes[2:])
        self.assertEqual(shapes[-1], (1, 2))
        expected = [math.exp(0.1), 9.0 * math.exp(27.0), 2.0 * math.exp(0.2)]
        self.assertTrue(bool(numerical.allclose(res.df, expected, rtol=1e-7)))

    def test_arguments_beside_a_preserved_shape(self):
        x = numerical.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        a = numerical.asarray([1.0, 2.0, 3.0])
        res = nd.derivative(lambda t, a: numerical.stack([a * numerical.sin(t), t ** 2]), x, args=a[None], preserve_shape=True)
        self.assertEqual(res.df.shape, (2, 2, 3))
        self.assertTrue(bool(numerical.allclose(res.df, numerical.stack([a * numerical.cos(x), 2.0 * x]), rtol=1e-10)))

    def test_every_status(self):
        log = nd.derivative(numerical.log, [0.2, 5.0])
        self.assertEqual(numerical.asarray(log.status).tolist(), [-3, 0])
        self.assertEqual(nd.derivative(numerical.exp, 1.0, maxiter=1).status, -2)
        self.assertEqual(nd.derivative(numerical.exp, 1.0, order=4, maxiter=40, tolerances={"atol": 0, "rtol": 0}).status, -1)
        seen = []

        def halt(res):
            seen.append(res.status)
            if len(seen) == 3:
                raise StopIteration

        res = nd.derivative(numerical.exp, 1.0, order=2, callback=halt)
        self.assertEqual((seen, res.status, res.success, res.nit), ([1, 1, 1], -4, False, 2))

    def test_the_iterations_end_where_the_error_grows_tenfold(self):
        def f(t):  # smooth to the step at which a bump on one side comes in
            return numerical.exp(t) + numerical.where((t > 1.0) & (t < 1.01), 1e-3, 0.0)

        errors = []
        res = nd.derivative(f, 1.0, order=2, callback=lambda res: errors.append(float(res.error)))
        self.assertEqual((res.status, res.nit), (-1, len(errors) - 1))
        self.assertGreater(errors[-2], 0.0)
        self.assertGreater(errors[-1], 10.0 * errors[-2])
        self.assertLess(errors[-2], errors[-3])

    def test_an_infinite_estimate_is_nan(self):
        res = nd.derivative(lambda t: numerical.where(t > 1.0, math.inf, 0.0), 1.0, order=2)
        self.assertEqual((res.status, math.isnan(res.df)), (-3, True))

    def test_steps_that_are_no_steps(self):
        res = nd.derivative(numerical.exp, [1.0, 2.0, 3.0], initial_step=[0.1, 0.0, -1.0])
        self.assertEqual(res.status.tolist(), [0, -3, -3])

    def test_single_precision_stays_single(self):
        x = numerical.asarray([1.5, 2.5], dtype="float32")
        res = nd.derivative(lambda t: t ** 2, x)
        self.assertEqual((str(res.df.dtype), str(res.error.dtype), str(res.x.dtype)), ("float32",) * 3)
        self.assertTrue(bool(numerical.allclose(res.df, 2.0 * x, rtol=1e-4)))
        self.assertEqual(str(nd.derivative(lambda t: numerical.asarray(t, dtype="float64") ** 2, x).df.dtype), "float64")

    def test_empty_inputs(self):
        for shape in ((0,), (0, 3)):
            self.assertEqual(nd.derivative(numerical.exp, numerical.zeros(shape)).df.shape, shape)


class Matrices(unittest.TestCase):

    def test_the_jacobian(self):
        def f(x):
            return [x[0], 5.0 * x[2], 4.0 * x[1] ** 2 - 2.0 * x[2], x[2] * numerical.sin(x[0])]

        x = numerical.asarray([[0.3, 1.0], [0.4, 2.0], [0.5, 3.0]])
        res = nd.jacobian(f, x)
        self.assertEqual(res.df.shape, (4, 3, 2))
        for k in range(2):
            a, b, c = x[:, k].tolist()
            expected = [[1, 0, 0], [0, 0, 5], [0, 8 * b, -2], [c * math.cos(a), 0, math.sin(a)]]
            self.assertTrue(bool(numerical.allclose(res.df[:, :, k], expected, atol=1e-9)))
            self.assertTrue(bool(numerical.allclose(nd.jacobian(f, x[:, k]).df, expected, atol=1e-9)))
        self.assertNotIn("x", res)
        with self.assertRaisesRegex(ValueError, "Argument `x` must be at least 1-D."):
            nd.jacobian(f, 1.0)

    def test_the_hessian(self):
        def f(x):
            return x[0] ** 2 * x[1] + x[1] ** 3

        x = numerical.asarray([[1.0, 2.0, 0.5], [2.0, 1.0, 3.0]])
        res = nd.hessian(f, x)
        expected = numerical.asarray([[2.0 * x[1], 2.0 * x[0]], [2.0 * x[0], 6.0 * x[1]]])
        self.assertTrue(bool(numerical.allclose(res.ddf, expected, atol=1e-8)))
        self.assertEqual(list(res), ["success", "status", "ddf", "error", "nfev"])

    def test_the_hessian_warns_of_a_tolerance_it_cannot_hold(self):
        with self.assertWarnsRegex(RuntimeWarning, "The specified `rtol=1e-15`, but error estimates are likely to be unreliable"):
            nd.hessian(lambda x: x[0] ** 2, [1.0], tolerances={"rtol": 1e-15})


class Refusals(unittest.TestCase):

    def test_the_refusals(self):
        exp = numerical.exp
        scalars = "Tolerances and step parameters must be non-negative scalars."
        for options, message in (
                ({"tolerances": {"atol": -1}}, scalars), ({"tolerances": {"rtol": math.nan}}, scalars),
                ({"tolerances": {"rtol": "a"}}, scalars), ({"tolerances": {"rtol": [1.0]}}, scalars),
                ({"tolerances": {"rtol": numerical.asarray(1j)}}, scalars),
                ({"step_factor": None}, scalars), ({"step_factor": -1}, scalars),
                ({"maxiter": 0}, "`maxiter` must be a positive integer."), ({"maxiter": 1.5}, "`maxiter` must be a positive integer."),
                ({"order": 0}, "`order` must be a positive integer."), ({"order": 1.5}, "`order` must be a positive integer."),
                ({"preserve_shape": 2}, "`preserve_shape` must be True or False."), ({"callback": 3}, "`callback` must be callable.")):
            with self.subTest(options=options), self.assertRaises(ValueError) as refused:
                nd.derivative(exp, 1.0, **options)
            self.assertEqual(str(refused.exception), message)
        for f, x, message in ((3, 1.0, "`f` must be callable."), (exp, 1j, "Abscissae and function output must be real numbers."),
                              (lambda t: 1j * t, 1.0, "Abscissae and function output must be real numbers."),
                              (numerical.sum, [1.0, 2.0], "When `preserve_shape=False`, the shape of the array returned by `func` "
                               "must be the same as the broadcasted shape of `x` and all other `args`.")):
            with self.subTest(message=message), self.assertRaises(ValueError) as refused:
                nd.derivative(f, x)
            self.assertEqual(str(refused.exception), message)
        self.assertEqual(nd.derivative(exp, 1.0, tolerances={"rtol": numerical.asarray(0.1)}, maxiter=5.0).status, 0)


@unittest.skipIf(sd is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def assertAlike(self, call, exact=("success", "status", "nit", "nfev", "x"), tolerance=1e-9):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got, want = call(nd, numerical), call(sd, np)
        self.assertEqual(set(got), set(want) - {"_order_keys"})
        for name in got:
            ours, theirs = np.asarray(got[name]), np.asarray(want[name])
            self.assertEqual(ours.shape, theirs.shape, name)
            if name in exact:
                np.testing.assert_array_equal(ours, theirs, name)
            elif name in ("df", "ddf"):
                np.testing.assert_allclose(ours, theirs, rtol=tolerance, atol=tolerance)
                self.assertEqual(ours.dtype, theirs.dtype)

    def test_derivatives(self):
        rng = np.random.default_rng(20261221)
        functions = (lambda m: m.exp, lambda m: m.sin, lambda m: m.log, lambda m: lambda x: 1.0 / (1.0 + x * x))
        for make in functions:
            for order in (1, 2, 4, 7, 8):
                for factor in (2.0, 3.0):
                    x = rng.uniform(1.5, 3.0, (2, 3))
                    direction = rng.integers(-1, 2, 3)
                    options = {"order": order, "step_factor": factor, "step_direction": direction, "initial_step": 0.4}
                    with self.subTest(order=order, factor=factor):
                        self.assertAlike(lambda M, m: M.derivative(make(m), x, **options), tolerance=1e-8)

    def test_arguments_callbacks_and_shapes(self):
        x = np.asarray([1.0, 2.0])
        cases = (lambda M, m: M.derivative(lambda t, a: a * m.sin(t), 1.0, args=2.0),
                 lambda M, m: M.derivative(lambda t: m.stack([t, m.sin(t), t ** 3]), x, preserve_shape=True),
                 lambda M, m: M.derivative(m.log, [0.2, 1.0, 5.0, 0.0]),
                 lambda M, m: M.derivative(m.exp, [math.inf, math.nan, 1.0]),
                 lambda M, m: M.derivative(m.exp, x, maxiter=1), lambda M, m: M.derivative(m.exp, np.zeros((0, 3))),
                 lambda M, m: M.derivative(m.exp, x, initial_step=[[0.1], [0.2]], step_direction=[-3, 2]))
        if _SCIPY_118:  # whose derivative first takes kwargs
            cases += (lambda M, m: M.derivative(lambda t, a, b=1: a * t ** b, x, args=(3.0,),
                                                kwargs={"b": np.asarray([[2.0], [3.0]])}),)
        for number, case in enumerate(cases):
            with self.subTest(case=number):
                self.assertAlike(case)

    def test_jacobians_and_hessians(self):
        x = np.random.default_rng(4).random((3, 2, 2)) + 0.5
        self.assertAlike(lambda M, m: M.jacobian(_rosenbrock(m), x))
        self.assertAlike(lambda M, m: M.jacobian(_rosenbrock(m), x[:, 0, 0], step_direction=[1, 0, -1], initial_step=[0.1, 0.2, 0.3]))
        self.assertAlike(lambda M, m: M.hessian(_rosenbrock(m), x[:2, 0]), exact=(), tolerance=1e-7)
        self.assertAlike(lambda M, m: M.hessian(_rosenbrock(m), x[:2, 0, 0], maxiter=2, order=4), exact=("nfev",), tolerance=1e-7)

    def test_the_inner_jacobian_of_a_hessian_is_held_tighter(self):
        self.assertAlike(lambda M, m: M.hessian(lambda x: m.exp(x[0]) * m.sin(x[1]), [0.5, 0.7], order=2, tolerances={"rtol": 1e-4}),
                         exact=("success", "status", "nfev"), tolerance=1e-4)

    @unittest.skipUnless(_SCIPY_118, "SciPy 1.18's signatures")
    def test_the_signatures(self):
        for name in nd.__all__:
            self.assertEqual(str(inspect.signature(getattr(nd, name))), str(inspect.signature(getattr(sd, name))), name)

    @unittest.skipUnless(_SCIPY_118, "SciPy 1.18's messages")
    def test_the_messages(self):
        for options in ({"tolerances": {"atol": -1}}, {"maxiter": 0}, {"order": 1.5}, {"preserve_shape": 2}, {"callback": 3},
                        {"step_factor": 1}, {"step_factor": 1e200}):
            refusals = []
            for M, m in ((nd, numerical), (sd, np)):
                with np.errstate(over="ignore"), self.assertRaises(ValueError) as refused:
                    M.derivative(m.exp, 1.0, **options)
                refusals.append(str(refused.exception))
            self.assertEqual(*refusals)


if __name__ == "__main__":
    unittest.main()
