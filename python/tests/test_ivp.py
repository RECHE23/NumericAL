"""numerical.integrate.solve_ivp and its solvers against exact solutions, and beside scipy.integrate's where SciPy is
installed: the same steps, evaluations, events and refusals, the states to the rounding a problem amplifies."""

import inspect
import math
import unittest
import warnings

import numerical
import numerical.integrate as ni
from numerical._ivp import _column_groups, _root

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy.integrate as si
except ImportError:  # pragma: no cover
    si = None

METHODS = ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA")
IMPLICIT = ("Radau", "BDF")


def oscillator(t, y):
    return [y[1], -y[0]]


def height(terminal=None, direction=None):
    def event(t, y):
        return y[0]
    if terminal is not None:
        event.terminal = terminal
    if direction is not None:
        event.direction = direction
    return event


def heat(m, n=10):
    """The heat equation's right-hand side at `n` points, and its Jacobian as lists."""
    matrix = [[-100.0 if i == j else 50.0 if abs(i - j) == 1 else 0.0 for j in range(n)] for i in range(n)]
    return (lambda t, y: m.matmul(m.asarray(matrix), y)), matrix


class ExactSolutions(unittest.TestCase):

    def test_every_method_forwards_and_backwards(self):
        for method in METHODS:
            for span in ((0.0, 6.0), (6.0, 0.0)):
                with self.subTest(method=method, span=span):
                    start = [math.cos(span[0]), -math.sin(span[0])]
                    res = ni.solve_ivp(oscillator, span, start, method=method, rtol=1e-7, atol=1e-9, dense_output=True)
                    self.assertEqual((res.success, res.status, float(res.t[-1])), (True, 0, span[1]))
                    self.assertEqual(res.message, "The solver successfully reached the end of the integration interval.")
                    exact = lambda t: numerical.stack([numerical.cos(t), -numerical.sin(t)])  # noqa: E731
                    self.assertLess(float(numerical.max(numerical.abs(res.y - exact(res.t)))), 2e-5)
                    t = numerical.linspace(6.0, 0.0, 41)
                    self.assertLess(float(numerical.max(numerical.abs(res.sol(t) - exact(t)))), 2e-5)
                    shuffled = t[numerical.asarray([7, 3, 40, 3, 0])]
                    self.assertTrue(bool(numerical.allclose(res.sol(shuffled), exact(shuffled), atol=2e-5)))
                    self.assertEqual(res.sol(1.0).shape, (2,))
                    self.assertAlmostEqual(float(res.sol(1.0)[0]), math.cos(1.0), places=4)

    def test_complex_states(self):
        for method in ("RK23", "RK45", "DOP853", "BDF"):
            res = ni.solve_ivp(lambda t, y: (1j - 0.1) * y, (0, 3), [1.0 + 0j, 2j], method=method, rtol=1e-7, atol=1e-9)
            want = numerical.exp(numerical.asarray((1j - 0.1) * 3.0)) * numerical.asarray([1.0, 2j])
            self.assertTrue(bool(numerical.allclose(res.y[:, -1], want, rtol=1e-4)), method)
        with self.assertRaisesRegex(ValueError, "`y0` is complex, but the chosen solver does not support"):
            ni.solve_ivp(oscillator, (0, 1), [1j, 0], method="Radau")

    def test_a_stiff_problem(self):
        def robertson(t, y):
            a, b, c = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
            return [b - a, a - b - c, c]

        for method in IMPLICIT:
            res = ni.solve_ivp(robertson, (0, 40), [1.0, 0.0, 0.0], method=method, rtol=1e-8, atol=1e-12)
            self.assertTrue(bool(numerical.allclose(res.y[:, -1], [0.7158270688, 9.185534765e-6, 0.2841637457], rtol=1e-6)))
            self.assertLess(res.nfev, 4000)
            self.assertGreater(res.nlu, res.njev)

    def test_the_jacobian_given_constant_sparse_or_by_differences(self):
        fun, matrix = heat(numerical)
        start = numerical.sin(numerical.linspace(0.1, 3.0, 10))
        want = numerical.matmul(numerical.linalg.expm(numerical.asarray(matrix) * 0.05)
                                if hasattr(numerical.linalg, "expm") else numerical.expm(numerical.asarray(matrix) * 0.05), start)
        for method in IMPLICIT:
            calls = {}
            for name, options in (("none", {}), ("constant", {"jac": matrix}), ("function", {"jac": lambda t, y: matrix}),
                                  ("vectorized", {"vectorized": True}), ("sparse", {"jac_sparsity": matrix}),
                                  ("both", {"vectorized": True, "jac_sparsity": matrix})):
                count = [0]

                def counted(t, y):
                    count[0] += 1
                    return fun(t, y)

                res = ni.solve_ivp(counted, (0, 0.05), start, method=method, rtol=1e-8, atol=1e-10, **options)
                self.assertTrue(bool(numerical.allclose(res.y[:, -1], want, rtol=1e-5)), (method, name))
                calls[name] = count[0] - res.nfev
                self.assertEqual(res.njev > 0, name != "constant")
            self.assertEqual((calls["constant"], calls["function"]), (0, 0))
            self.assertGreaterEqual(calls["none"], calls["sparse"] + 7)  # 10 columns in 3 groups
            self.assertGreater(calls["sparse"], calls["both"])
            for options in ({"jac": [[1.0]]}, {"jac": lambda t, y: [[1.0]]}):
                with self.assertRaisesRegex(ValueError, r"`jac` is expected to have shape \(10, 10\), but actually has \(1, 1\)."):
                    ni.solve_ivp(fun, (0, 1), start, method=method, **options)
            with self.assertRaisesRegex(ValueError, "`jac_sparsity` is expected to have shape"):
                ni.solve_ivp(fun, (0, 1), start, method=method, jac_sparsity=[[1.0]])

    def test_the_steps_bounds(self):
        for method in METHODS:
            res = ni.solve_ivp(lambda t, y: -0.5 * y, (0, 5), [2.0], method=method, max_step=0.25, first_step=0.01)
            steps = numerical.diff(res.t)
            self.assertAlmostEqual(float(steps[0]), 0.01)
            self.assertLessEqual(float(numerical.max(steps)), 0.25 + 1e-12)

    def test_right_hand_sides_of_other_shapes(self):
        self.assertAlmostEqual(float(ni.solve_ivp(lambda t, y: 3 * t ** 2, (0, 2), [1.0]).y[0, -1]), 9.0, places=6)
        res = ni.solve_ivp(lambda t, y: 3 * t ** 2, (0, 2), [1.0, 2.0], dense_output=True)
        self.assertTrue(bool(numerical.allclose(res.sol(2.0), [9.0, 10.0])))
        with self.assertRaises(ValueError):
            ni.solve_ivp(lambda t, y: [1.0, 2.0, 3.0], (0, 1), [1.0, 2.0])

    def test_nothing_to_integrate(self):
        for method in METHODS:
            for span, y0 in (((1, 1), [1.0, 2.0]), ((0, 2), [])):
                res = ni.solve_ivp(lambda t, y: y, span, y0, method=method, dense_output=True)
                self.assertEqual((res.status, res.t.tolist(), res.y.shape), (0, list(map(float, span)), (len(y0), 2)))
                self.assertEqual(res.sol(1.0).tolist(), y0)
                self.assertEqual(res.sol([1.0, 1.0]).shape, (len(y0), 2))


class Failures(unittest.TestCase):

    def test_a_step_too_small(self):
        for method in METHODS:
            for fun, end in ((lambda t, y: y ** 2, 1.0), (lambda t, y: y * (math.nan if t > 0.5 else 1.0), 0.5)):
                if method == "BDF" and end == 0.5:  # the Jacobian there is NaN
                    with self.assertRaises(ValueError):
                        ni.solve_ivp(fun, (0, 2), [1.0], method=method)
                    continue
                res = ni.solve_ivp(fun, (0, 2), [1.0], method=method)
                self.assertEqual((res.status, res.success), (-1, False))
                self.assertEqual(res.message, "Required step size is less than spacing between numbers.")
                self.assertAlmostEqual(float(res.t[-1]), end, places=1)

    def test_a_derivative_of_nan_or_infinity_ends(self):
        for value in (math.nan, math.inf):
            for method in ("RK23", "RK45", "DOP853"):
                self.assertEqual(ni.solve_ivp(lambda t, y: y * value, (0, 1), [1.0], method=method).status, -1)
        for method in METHODS[:-1]:
            self.assertEqual(ni.solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=method, first_step=math.nan).status, -1)
        for method in IMPLICIT:
            with self.assertRaises(ValueError):
                ni.solve_ivp(lambda t, y: y * math.nan, (0, 1), [1.0], method=method)
            with self.assertRaises(ValueError):
                ni.solve_ivp(lambda t, y: -y, (0, 1), [0.0, 1.0], method=method, atol=0.0)

    def test_the_refusals(self):
        decay = lambda t, y: -0.5 * y  # noqa: E731
        for options, message in (
                ({"method": "LSODE"}, "`method` must be one of"), ({"method": dict}, "`method` must be one of"),
                ({"y0": [[1.0]]}, "`y0` must be 1-dimensional."), ({"y0": [math.inf]}, "All components of the initial state"),
                ({"atol": [1.0, 2.0]}, "`atol` has wrong shape."), ({"atol": -1.0}, "`atol` must be positive."),
                ({"max_step": 0}, "`max_step` must be positive."), ({"first_step": 0}, "`first_step` must be positive."),
                ({"first_step": 2}, "`first_step` exceeds bounds."), ({"t_eval": [[1.0]]}, "`t_eval` must be 1-dimensional."),
                ({"t_eval": [2.0]}, "Values in `t_eval` are not within `t_span`."),
                ({"t_eval": [-1.0]}, "Values in `t_eval` are not within `t_span`."),
                ({"t_eval": [0.5, 0.5]}, "Values in `t_eval` are not properly sorted."),
                ({"t_span": (1, 0), "t_eval": [0.2, 0.5]}, "Values in `t_eval` are not properly sorted."),
                ({"events": height(-1)}, "The `terminal` attribute of each event must be a boolean or positive integer."),
                ({"events": height(1.5)}, "The `terminal` attribute of each event must be a boolean or positive integer.")):
            with self.subTest(options=options), self.assertRaises(ValueError) as refused:
                ni.solve_ivp(decay, **{"t_span": (0, 1), "y0": [1.0], **options})
            self.assertIn(message, str(refused.exception))
        for method in METHODS:  # no step would reach it
            for span in ((0.0, math.nan), (math.nan, 1.0), (math.nan, math.nan)):
                with self.assertRaisesRegex(ValueError, "The first and the last time must not be NaN."):
                    ni.solve_ivp(decay, span, [1.0], method=method)
        with self.assertRaisesRegex(TypeError, r"Supplied 'args' cannot be unpacked.*\(e.g. `args=\(2.0,\)`\)"):
            ni.solve_ivp(decay, (0, 1), [1.0], args=2.0)

    def test_the_warnings(self):
        with self.assertWarnsRegex(UserWarning, "no effect for a chosen solver: `jac`, `foo`."):
            ni.solve_ivp(lambda t, y: -y, (0, 1), [1.0], jac=None, foo=3)
        with self.assertWarnsRegex(UserWarning, "At least one element of `rtol` is too small."):
            ni.solve_ivp(lambda t, y: -y, (0, 0.01), [1.0, 1.0], rtol=[1e-20, 1e-3])
        for method in (ni.RK45, ni.Radau, ni.BDF, ni.LSODA):  # of a class called by hand, this file's line
            for options in ({"foo": 3}, {"rtol": 1e-20}):
                with warnings.catch_warnings(record=True) as by_hand:
                    warnings.simplefilter("always")
                    method(lambda t, y: -y, 0.0, [1.0], 1.0, **options)
                self.assertEqual([warning.filename for warning in by_hand], [__file__])


class Events(unittest.TestCase):

    def test_the_zeros_and_the_states_there(self):
        for method in METHODS:
            res = ni.solve_ivp(oscillator, (0, 10), [1.0, 0.0], method=method, rtol=1e-8, atol=1e-10,
                               events=[height(), height(direction=1), height(direction=-1), lambda t, y: 1.0])
            zeros = [(k + 0.5) * math.pi for k in range(3)]
            self.assertTrue(bool(numerical.allclose(res.t_events[0], zeros, atol=1e-5)), method)
            self.assertTrue(bool(numerical.allclose(res.t_events[1], zeros[1:2], atol=1e-5)))
            self.assertTrue(bool(numerical.allclose(res.t_events[2], zeros[::2], atol=1e-5)))
            self.assertTrue(bool(numerical.allclose(res.y_events[0][:, 1], [-1.0, 1.0, -1.0], atol=1e-5)))
            self.assertEqual((res.t_events[3].shape, res.y_events[3].shape, res.status), ((0,), (0,), 0))

    def test_a_terminal_event(self):
        for span, zeros in (((0, 10), (0.5, 1.5)), ((10, 0), (2.5, 1.5))):
            start = [math.cos(span[0]), -math.sin(span[0])]
            for dense in (False, True):
                res = ni.solve_ivp(oscillator, span, start, rtol=1e-8, atol=1e-10, events=[height(2), lambda t, y: y[1]], dense_output=dense)
                self.assertEqual((res.status, res.success, res.message), (1, True, "A termination event occurred."))
                self.assertTrue(bool(numerical.allclose(res.t_events[0], [k * math.pi for k in zeros], atol=1e-6)))
                self.assertEqual(float(res.t[-1]), float(res.t_events[0][-1]))
                self.assertEqual(res.y[:, -1].tolist(), res.y_events[0][-1].tolist())
        self.assertEqual(ni.solve_ivp(oscillator, (0, 10), [1.0, 0.0], events=height(False)).status, 0)

    def test_a_zero_past_the_end_is_left_out(self):
        res = ni.solve_ivp(lambda t, y: [1.0], (0, 10), [0.0], first_step=10.0, max_step=10.0, dense_output=True,
                           events=[lambda t, y: y[0] - 7.0, height_at(4.0, True), lambda t, y: y[0] - 2.0])
        self.assertEqual([len(times) for times in res.t_events], [0, 1, 1])
        self.assertAlmostEqual(float(res.t[-1]), 4.0)
        res = ni.solve_ivp(lambda t, y: [1.0], (10, 0), [10.0], first_step=10.0, max_step=10.0,
                           events=[lambda t, y: y[0] - 7.0, height_at(4.0, True), lambda t, y: y[0] - 2.0])
        self.assertEqual([len(times) for times in res.t_events], [1, 1, 0])

    def test_an_event_at_the_end_of_a_step_is_met_twice(self):
        def at_one(t, y):
            return t - 1.0
        at_one.terminal = 2
        for asked in (None, [0.5, 1.0]):
            res = ni.solve_ivp(lambda t, y: [1.0], (0, 5), [0.0], first_step=1.0, max_step=1.0, events=at_one, dense_output=True, t_eval=asked)
            self.assertEqual((res.status, res.t.tolist(), res.t_events[0].tolist()), (1, asked or [0.0, 1.0], [1.0, 1.0]))
            self.assertEqual((res.sol.n_segments, res.sol.t_max), (1, 1.0))

    def test_the_root_of_a_step(self):
        for f, a, b, want in ((lambda x: x ** 3 - 2, 0.0, 2.0, 2 ** (1 / 3)), (lambda x: math.cos(x) - x, 1.0, 0.0, 0.7390851332151607),
                              (lambda x: x, 0.0, 1.0, 0.0), (lambda x: x - 1, 0.0, 1.0, 1.0),
                              (lambda x: math.copysign(1.0, x - 0.3), 0.0, 1.0, 0.3), (lambda x: math.expm1(50 * (x - 0.9)), 0.0, 1.0, 0.9)):
            self.assertAlmostEqual(_root(f, a, b), want, places=14)
        for f in (lambda x: 1.0, lambda x: math.nan):
            with self.assertRaisesRegex(ValueError, r"f\(a\) and f\(b\) must have different signs"):
                _root(f, 0.0, 1.0)
        with self.assertRaisesRegex(RuntimeError, "Failed to converge after 100 iterations"):
            _root(lambda x: -1.0 if x < 1e-300 else 1.0, -1e300, 1e300)


def height_at(level, terminal):
    def event(t, y):
        return y[0] - level
    event.terminal = terminal
    return event


class Times(unittest.TestCase):

    def test_the_times_asked_for(self):
        for method in METHODS:
            for span in ((0.0, 5.0), (5.0, 0.0)):
                asked = [span[0]] + [0.7 * k if span[1] else 5.0 - 0.7 * k for k in range(1, 7)] + [span[1]]
                start = [math.cos(span[0]), -math.sin(span[0])]
                for dense in (False, True):
                    res = ni.solve_ivp(oscillator, span, start, method=method, t_eval=asked, rtol=1e-7, atol=1e-9, dense_output=dense)
                    self.assertEqual(res.t.tolist(), asked)
                    self.assertTrue(bool(numerical.allclose(res.y[0], numerical.cos(res.t), atol=2e-5)))
        res = ni.solve_ivp(oscillator, (0, 5), [1.0, 0.0], t_eval=[4.0], events=height(True))
        self.assertEqual((res.t, res.y, res.status), ([], [], 1))
        self.assertEqual(ni.solve_ivp(oscillator, (0, 5), [1.0, 0.0], t_eval=[1, 2]).t.tolist(), [1.0, 2.0])


class Classes(unittest.TestCase):

    def test_a_solver_step_by_step(self):
        solver = ni.RK45(lambda t, y: -0.5 * y, 0, [2.0], 1.0)
        self.assertEqual((solver.status, solver.step_size, solver.n), ("running", None, 1))
        with self.assertRaisesRegex(RuntimeError, "Dense output is available after a successful step was made."):
            solver.dense_output()
        while solver.status == "running":
            self.assertIsNone(solver.step())
        self.assertEqual((solver.status, solver.t), ("finished", 1.0))
        self.assertAlmostEqual(solver.step_size, solver.t - solver.t_old)
        piece = solver.dense_output()
        self.assertEqual((piece.t_min, piece.t_max), (solver.t_old, solver.t))
        self.assertAlmostEqual(float(piece(1.0)[0]), 2 * math.exp(-0.5), places=3)
        with self.assertRaisesRegex(ValueError, "`t` must be a float or a 1-D array."):
            piece([[1.0]])
        with self.assertRaisesRegex(RuntimeError, "Attempt to step on a failed or finished solver."):
            solver.step()

    def test_a_solver_of_one_s_own(self):
        class Euler(ni.OdeSolver):
            def __init__(self, fun, t0, y0, t_bound, vectorized, h=0.001):
                super().__init__(fun, t0, y0, t_bound, vectorized)
                self.h = h

            def _step_impl(self):
                h = min(self.h, self.t_bound - self.t)
                self.y = self.y + h * self.fun(self.t, self.y)
                self.t = self.t + h
                return True, None

        res = ni.solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=Euler)
        self.assertAlmostEqual(float(res.y[0, -1]), math.exp(-1), places=3)
        self.assertGreaterEqual(res.nfev, 1000)
        with self.assertRaises(NotImplementedError):
            ni.solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=Euler, dense_output=True)
        with self.assertRaises(NotImplementedError):
            ni.OdeSolver(lambda t, y: y, 0, [1.0], 1, False).step()
        with self.assertRaises(NotImplementedError):
            ni.DenseOutput(0.0, 1.0)(0.5)

    def test_a_solution_s_pieces(self):
        class Constant(ni.DenseOutput):
            def __init__(self, t_old, t, value):
                super().__init__(t_old, t)
                self.value = value

            def _call_impl(self, t):
                return numerical.full((1, *getattr(t, "shape", ())), self.value)

        for ts, alternative, want in (([0.0, 1.0, 2.0], False, [1, 1, 2]), ([0.0, 1.0, 2.0], True, [1, 2, 2]),
                                      ([2.0, 1.0, 0.0], False, [2, 1, 1]), ([2.0, 1.0, 0.0], True, [2, 2, 1])):
            pieces = [Constant(a, b, k) for k, (a, b) in enumerate(zip(ts, ts[1:]), 1)]
            solution = ni.OdeSolution(ts, pieces, alt_segment=alternative)
            self.assertEqual(solution([0.0, 1.0, 2.0])[0].tolist(), want)
            self.assertEqual([int(solution(t)[0]) for t in (0.0, 1.0, 2.0)], want)
            self.assertEqual(solution([-1.0, 3.0])[0].tolist(), [want[0], want[2]])
            self.assertEqual((solution.t_min, solution.t_max), (0.0, 2.0))
        with self.assertRaisesRegex(ValueError, "`ts` must be strictly increasing or decreasing."):
            ni.OdeSolution([0.0, 1.0, 1.0], pieces)
        with self.assertRaisesRegex(ValueError, "Numbers of time stamps and interpolants don't match."):
            ni.OdeSolution([0.0, 1.0], pieces)
        with self.assertRaisesRegex(ValueError, "`t` must be a float or a 1-D array."):
            solution([[1.0]])

    def test_the_interpolant_at_a_step_s_end(self):
        for method in METHODS:  # BDF's and LSODA's are the next step's, which passes through it
            res = ni.solve_ivp(oscillator, (0, 5), [1.0, 0.0], method=method, dense_output=True)
            self.assertEqual(res.sol.side, "right" if method in ("BDF", "LSODA") else "left")
            self.assertTrue(bool(numerical.allclose(res.sol(res.t), res.y, atol=1e-12)), method)

    def test_a_singular_system_is_solved_by_infinities(self):
        solver = ni.Radau(oscillator, 0.0, [1.0, 0.0], 1.0)
        factor = solver.lu(numerical.zeros((2, 2)))
        self.assertEqual((factor, solver.nlu), (None, 1))
        self.assertEqual(solver.solve_lu(factor, numerical.ones(2)).tolist(), [math.inf, math.inf])
        for method in IMPLICIT:  # met on the first step, which is then halved
            rate = {"Radau": ni.Radau._REAL, "BDF": ni.BDF._ALPHA[1]}[method] / 0.5
            res = ni.solve_ivp(lambda t, y: rate * y, (0, 1), [1.0], method=method, jac=[[rate]], first_step=0.5)
            self.assertEqual(res.status, 0)
            self.assertLess(float(res.t[1]), 0.5)

    def test_a_coordinate_too_small_to_move_by_its_part(self):
        self.assertEqual(ni.BDF(lambda t, y: y, 0.0, [5e-324], 1.0, atol=0.0).J.tolist(), [[1.0]])

    def test_the_tableaus(self):
        for solver in (ni.RK23, ni.RK45, ni.DOP853):
            for row, c in zip(solver.A, solver.C):
                self.assertAlmostEqual(float(numerical.sum(row)), c, places=14)
            self.assertAlmostEqual(float(numerical.sum(solver.B)), 1.0, places=14)
        for row, c in zip(ni.DOP853._A_EXTRA, ni.DOP853._C_EXTRA):
            self.assertAlmostEqual(float(numerical.sum(row)), c, places=14)


class Lsoda(unittest.TestCase):

    def test_a_right_hand_side_s_answers(self):
        def solved(fun, **options):
            res = ni.solve_ivp(fun, (0, 3), [1.0, 0.0], method="LSODA", rtol=1e-8, atol=1e-10, **options)
            self.assertAlmostEqual(float(res.y[0, -1]), math.cos(3.0), places=6)
            return res.nfev
        counts = {solved(fun) for fun in (oscillator, lambda t, y: (y[1], -y[0]), lambda t, y: [float(y[1]), float(-y[0])],
                                          lambda t, y: [float(y[1]), -y[0]], lambda t, y: numerical.stack([y[1], -y[0]]),
                                          lambda t, y: numerical.asarray([[0.0, 1.0], [-1.0, 0.0]]) @ y)}
        counts.add(solved(lambda t, y: numerical.stack([y[1], -y[0]]), vectorized=True))
        self.assertEqual(len(counts), 1)
        res = ni.solve_ivp(lambda t, y: 2, (0, 3), [1.0, 0.0], method="LSODA")  # an int for all the components
        self.assertAlmostEqual(float(res.y[1, -1]), 6.0)
        for answer in ([1.0, 2.0, 3.0], numerical.ones(3), [1.0, "x"], None):
            with self.assertRaises((ValueError, TypeError)):
                ni.solve_ivp(lambda t, y: answer, (0, 3), [1.0, 0.0], method="LSODA")

    def test_the_states_given_are_kept(self):
        kept = []
        ni.solve_ivp(lambda t, y: (kept.append((y, y.tolist())), [-y[0]])[1], (0, 1), [1.0], method="LSODA")
        self.assertTrue(all(y.tolist() == values for y, values in kept))
        self.assertGreater(len({values[0] for _, values in kept}), 3)

    def test_the_jacobian_s_forms(self):
        fun, matrix = heat(numerical)
        diagonals = [[0.0] + [50.0] * 9, [-100.0] * 10, [50.0] * 9 + [0.0]]
        start = [math.sin(k / 3) for k in range(10)]
        ends, counts = [], []
        for options in ({}, {"jac": matrix}, {"jac": lambda t, y: matrix}, {"jac": lambda t, y, *args: numerical.asarray(matrix)},
                        {"lband": 1, "uband": 1}, {"lband": 1, "uband": 1, "jac": diagonals}, {"lband": 1, "uband": 1, "jac": lambda t, y: diagonals},
                        {"lband": 9, "uband": 9}):
            res = ni.solve_ivp(fun, (0, 2), start, method="LSODA", rtol=1e-6, atol=1e-8, **options)
            self.assertTrue(res.success)
            self.assertEqual(res.njev, res.nlu)
            self.assertGreater(res.njev, 0)
            ends.append(res.y[:, -1])
            counts.append(res.nfev)
        for end in ends:
            self.assertLess(float(numerical.max(numerical.abs(end - ends[0]))), 1e-6)
        self.assertLess(counts[1], counts[4])
        self.assertLess(counts[4], counts[0])
        # a matrix that is not symmetric, by one side alone of its band
        lower = [[-300.0 if i == j else 200.0 if i == j + 1 else 0.0 for j in range(10)] for i in range(10)]
        pair = [ni.solve_ivp(lambda t, y: numerical.matmul(numerical.asarray(lower), y), (0, 1), start, method="LSODA", **options).y[:, -1]
                for options in ({"jac": lower}, {"lband": 1}, {"lband": 1, "jac": [[-300.0] * 10, [200.0] * 9 + [0.0]]})]
        for end in pair:
            self.assertLess(float(numerical.max(numerical.abs(end - pair[0]))), 1e-6)

    def test_the_refusals(self):
        for options, message in (({"lband": 0, "uband": 0, "jac": [[1.0], [2.0]]}, r"`jac` is expected to have shape \(1, 1\)"), ({"min_step": -1}, "`min_step` must be nonnegative."),
                                 ({"lband": 1}, "`lband` and `uband` must be at least 0 and less than 1."), ({"uband": -1}, "`lband` and `uband`"),
                                 ({"jac": lambda t, y: [[1.0, 2.0]]}, r"`jac` is expected to have shape \(1, 1\)"),
                                 ({"first_step": math.nan}, "`first_step` must be positive."), ({"first_step": 5}, "`first_step` exceeds bounds."),
                                 ({"max_step": 0}, "`max_step` must be positive.")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                ni.solve_ivp(lambda t, y: -1e4 * y, (0, 4), [1.0], method="LSODA", **options)  # a Jacobian's where it turns stiff

    def test_an_exception_goes_through(self):
        def fun(t, y):
            if t > 0.5:
                raise KeyError("past")
            return -y
        with self.assertRaises(KeyError):
            ni.solve_ivp(fun, (0, 1), [1.0], method="LSODA")

    def test_a_step_from_within_a_step(self):
        def fun(t, y):
            if solver is not None:
                solver.step()
            return -y
        solver = None
        solver = ni.LSODA(fun, 0.0, [1.0], 1.0)
        with self.assertRaisesRegex(RuntimeError, "a step of this solver is being taken"):
            solver.step()

    def test_the_interpolant_from_within_a_step(self):
        def fun(t, y):
            if solver is not None and solver.t > 0:
                solver.dense_output()
            return -y
        solver = None
        solver = ni.LSODA(fun, 0.0, [1.0], 1.0)
        solver.step()
        self.assertAlmostEqual(solver.dense_output()(solver.t)[0], solver.y[0], places=12)
        with self.assertRaisesRegex(RuntimeError, "a step of this solver is being taken"):
            solver.step()

    def test_the_least_step(self):
        fun = lambda t, y: [y[1], 1000 * (1 - y[0] ** 2) * y[1] - y[0]]  # noqa: E731
        res = ni.solve_ivp(fun, (0, 900), [2.0, 0.0], method="LSODA", min_step=0.1)
        self.assertEqual((res.status, res.message.split()[0]), (-1, "Repeated"))
        steps = numerical.diff(ni.solve_ivp(oscillator, (0, 9), [1.0, 0.0], method="LSODA", min_step=0.05, first_step=0.05, rtol=0.1, atol=0.1).t)
        self.assertGreater(float(numerical.min(steps[:-1])), 0.0499)

    def test_failures_name_their_cause(self):
        for fun, y0, options, message in (
                (lambda t, y: -y, [0.0], {"atol": 0.0}, "Error weight became zero during problem."),
                (lambda t, y: y * math.nan, [1.0], {}, "Repeated convergence failures (perhaps bad Jacobian or tolerances)."),
                (lambda t, y: [1e40 if t > 0 else 0.0], [1.0], {}, "Repeated error test failures (internal error).")):
            res = ni.solve_ivp(fun, (0, 1), y0, method="LSODA", **options)
            self.assertEqual((res.status, res.message), (-1, message))


@unittest.skipIf(si is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def assertAlike(self, call, tolerance=1e-6):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got, want = call(ni, numerical), call(si, np)
        for name in ("status", "message", "success", "nfev", "njev", "nlu"):
            self.assertEqual(got[name], want[name], name)
        for name in ("t", "y"):
            np.testing.assert_allclose(np.asarray(got[name]), want[name], rtol=tolerance, atol=tolerance)
        for name in ("t_events", "y_events"):
            self.assertEqual(got[name] is None, want[name] is None)
            for ours, theirs in zip(got[name] or (), want[name] or ()):
                self.assertEqual(ours.shape, theirs.shape)
                np.testing.assert_allclose(np.asarray(ours), theirs, rtol=tolerance, atol=tolerance)
        if want.sol is not None:
            t = np.linspace(want.sol.t_min, want.sol.t_max, 23)
            np.testing.assert_allclose(np.asarray(got.sol(t)), want.sol(t), rtol=tolerance, atol=tolerance)

    def test_the_same_steps(self):
        def lotka(t, y):
            return [1.5 * y[0] - y[0] * y[1], -3 * y[1] + y[0] * y[1]]

        def van_der_pol(t, y):
            return [y[1], 5 * (1 - y[0] ** 2) * y[1] - y[0]]

        def relaxation(t, y):
            return [y[1], 40 * (1 - y[0] ** 2) * y[1] - y[0]]

        def robertson(t, y):
            return [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2]

        for method in METHODS:
            for number, (fun, span, y0) in enumerate(((lotka, (0, 8), [10.0, 5.0]), (van_der_pol, (0, 9), [2.0, 0.0]),
                                                      (van_der_pol, (2, 0), [2.0, 0.0]), (robertson, (0, 100), [1.0, 0.0, 0.0]),
                                                      (relaxation, (0, 60), [2.0, 0.0]))):
                if number >= 3 and method not in (*IMPLICIT, "LSODA"):
                    continue
                for options in ({}, {"rtol": 1e-5, "atol": 1e-7, "dense_output": True}, {"max_step": 0.5 if number < 3 else 10},
                                {"first_step": 0.5}):
                    with self.subTest(method=method, problem=number, options=options):
                        if number < (3 if method == "LSODA" else 4):
                            self.assertAlike(lambda M, m: M.solve_ivp(fun, span, y0, method=method, **options))
                            continue
                        got, want = (M.solve_ivp(fun, span, y0, method=method, **options) for M in (ni, si))  # rounding moves its steps
                        for name in ("nfev", "njev", "nlu"):
                            self.assertAlmostEqual(got[name], want[name], delta=2 + (0.1 if method == "LSODA" else 0.02) * want[name], msg=name)

    def test_events_times_and_arguments(self):
        start, asked = [1.0, 0.5], np.linspace(0, 9, 20)
        cases = (lambda M, m: M.solve_ivp(oscillator, (0, 30), start, events=[height(3, 1), lambda t, y: y[1]], dense_output=True),
                 lambda M, m: M.solve_ivp(oscillator, (20, 0), start, events=[height(2), lambda t, y: y[1]], dense_output=True),
                 lambda M, m: M.solve_ivp(oscillator, (0, 9), start, t_eval=asked, events=height(True), dense_output=True),
                 lambda M, m: M.solve_ivp(oscillator, (9, 0), start, t_eval=asked[::-1], method="BDF"),
                 lambda M, m: M.solve_ivp(lambda t, y, a, b: a * y + b, (0, 1), [1.0], args=(2.0, 3.0), events=lambda t, y, a, b: y[0] - b),
                 lambda M, m: M.solve_ivp(lambda t, y, a: a * y, (0, 1), [1.0], args=(-2.0,), method="BDF", jac=lambda t, y, a: [[a]]),
                 lambda M, m: M.solve_ivp(lambda t, y: -y, (0, 1), [1.0, 2.0], rtol=np.asarray([1e-3, 1e-5]), atol=[1e-3, 1e-5]))
        for number, case in enumerate(cases):
            with self.subTest(case=number):
                self.assertAlike(case)

    def test_the_jacobian_s_forms(self):
        import scipy.sparse
        start = np.sin(np.linspace(0, 3, 10))
        matrix = np.asarray(heat(np)[1])
        for method in IMPLICIT:
            for options in ({"jac": matrix}, {"jac": lambda t, y: matrix}, {"jac": scipy.sparse.csc_matrix(matrix)}, {},
                            {"jac_sparsity": matrix != 0}, {"jac_sparsity": scipy.sparse.csc_matrix(matrix), "vectorized": True}):
                with self.subTest(method=method, options=list(options)):
                    self.assertAlike(lambda M, m: M.solve_ivp(heat(m)[0], (0, 0.3), start, method=method, **options), tolerance=1e-3)

    def test_an_end_the_times_are_too_coarse_for(self):
        for start, end in ((1e14, 1e14 + 2), (1e14 + 2, 1e14), (1e16, 1e16 + 2), (1e16, 1e16 + 8), (1e16 + 2, 1e16)):
            found = ni.solve_ivp(lambda t, y: -y, (start, end), [1.0], method="LSODA")
            self.assertFalse(found.success)
            self.assertIn("step size", found.message)
        found = ni.solve_ivp(lambda t, y: -y, (1e10, 1e10 + 2), [1.0], method="LSODA")
        self.assertTrue(found.success)
        self.assertLess(abs(found.y[0, -1].item() - math.exp(-2)), 1e-3)

    def test_lsoda_s_bands(self):
        start = np.sin(np.linspace(0, 3, 10))
        diagonals = np.asarray([[0.0] + [50.0] * 9, [-100.0] * 10, [50.0] * 9 + [0.0]])
        for options in ({}, {"lband": 1, "uband": 1}, {"lband": 1, "uband": 1, "jac": lambda t, y: diagonals}, {"lband": 2, "uband": 3},
                        {"jac": lambda t, y: np.asarray(heat(np)[1])}):
            with self.subTest(options=list(options)):
                got, want = (M.solve_ivp(heat(m)[0], (0, 3), start, method="LSODA", dense_output=True, **options) for M, m in ((ni, numerical), (si, np)))
                self.assertGreater(got.njev, 0)
                for name in ("nfev", "njev", "nlu"):
                    self.assertAlmostEqual(got[name], want[name], delta=3 + 0.15 * want[name], msg=name)
                t = np.linspace(0, 3, 23)
                np.testing.assert_allclose(np.asarray(got.sol(t)), want.sol(t), atol=2e-3)

    def test_the_differences_steps(self):
        """Coordinates of scales far apart, one whose change is lost in rounding: the same Jacobian and factors."""
        from scipy.integrate._ivp.common import num_jac

        def far_apart(t, y):  # of columns; the last coordinate's change is all of its value
            return [1e9 + 1e-3 * y[0], y[1] ** 3 + 1e-12 * y[2], 1e8 * y[2] - y[0], y[3] - 2.0]

        def nearly_lost(t, y):  # the first change is lost, and stands out more than the second's with a longer step
            return [1e6 + y[0], 1e6 + 2.0 * y[1]]

        pattern = np.asarray([[1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0], [0, 0, 0, 1]])
        for fun, y, sparsity in ((far_apart, [1.0, 1e-7, 3e4, 2.0], None), (far_apart, [1.0, 1e-7, 3e4, 2.0], pattern),
                                 (nearly_lost, [1.0, 1.0], None), (nearly_lost, [1.0, 1.0], np.eye(2))):
            y = np.asarray(y)
            solver = ni.BDF(fun, 0.0, y, 1.0, vectorized=True, atol=1e-6, jac_sparsity=sparsity)
            f = np.asarray(fun(0.0, y))
            pair = None if sparsity is None else (scipy_sparse(sparsity), np.asarray(_column_groups(numerical.asarray(sparsity) != 0)))
            ours, factor = solver.J, None
            for _ in range(3):
                theirs, factor = num_jac(lambda t, y: np.asarray(fun(t, y)), 0.0, y, f, 1e-6, factor, pair)
                np.testing.assert_allclose(np.asarray(ours), theirs if pair is None else theirs.toarray(), rtol=1e-12)
                np.testing.assert_allclose(np.asarray(solver.factor), factor, rtol=1e-14)
                ours = solver.jac(0.0, solver.y)

    def test_the_roots_take_brentq_s_steps(self):
        from scipy.optimize import brentq
        for f, a, b in ((lambda x: x ** 3 - 2, 0.0, 2.0), (lambda x: math.cos(x) - x, 1.0, 0.0), (lambda x: math.expm1(9 * (x - 0.9)), 0.0, 1.0),
                        (lambda x: math.copysign(1.0, x - 0.3), 0.0, 1.0), (lambda x: x ** 5 + 0.01 * x, -1.0, 1.5), (lambda x: math.atan(9 * x - 2), -3.0, 2.0)):
            called = ([], [])
            roots = [_root(lambda x: called[0].append(x) or f(x), a, b),
                     brentq(lambda x: called[1].append(x) or f(x), a, b, xtol=2 ** -50, rtol=2 ** -50)]
            self.assertAlmostEqual(*roots, delta=2 ** -49)
            self.assertEqual(*map(len, called))  # each trial but for the products SciPy's arm64 builds fuse
            np.testing.assert_allclose(*called, rtol=1e-6, atol=1e-14)

    def test_the_signatures(self):
        for name in ("solve_ivp", "RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA", "OdeSolution", "DenseOutput", "OdeSolver"):
            self.assertEqual(str(inspect.signature(getattr(ni, name))), str(inspect.signature(getattr(si, name))), name)


def scipy_sparse(matrix):
    import scipy.sparse
    return scipy.sparse.csc_array(matrix)


if __name__ == "__main__":
    unittest.main()
