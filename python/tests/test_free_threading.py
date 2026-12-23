"""On a free-threaded CPython (3.14t, 3.15t): importing numerical leaves the GIL disabled, and Python threads calling
its functions at once get the answers one thread gets, byte for byte. Skipped elsewhere."""

import math
import sys
import sysconfig
import threading
import unittest

import numerical
from numerical import differentiate, integrate, interpolate, sparse
import numerical.sparse.linalg

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@unittest.skipUnless(FREE_THREADED, "not a free-threaded CPython")
class FreeThreading(unittest.TestCase):
    def test_the_gil_stays_disabled(self):
        self.assertFalse(sys._is_gil_enabled())  # pylint: disable=protected-access

    def assert_threads_alike(self, calls, rounds):
        """Eight threads at once, `rounds` times each of `calls`: every answer, a tuple of arrays, as one thread's, to the bit."""
        def answer(call):
            return [np.asarray(part).tobytes() for part in call()]

        expected = [answer(call) for call in calls]
        mismatches = []
        begin = threading.Barrier(8)

        def worker():
            try:
                begin.wait()
                for _ in range(rounds):
                    for k, call in enumerate(calls):
                        if answer(call) != expected[k]:
                            mismatches.append(k)
            except Exception as raised:  # a thread's own would be printed, and the test pass
                mismatches.append(repr(raised))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(mismatches, [])

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_threads_get_one_threads_answers(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal((60, 60))
        s = a + a.T
        self.assert_threads_alike([lambda: numerical.eigh(s)[:1], lambda: (numerical.solve(a, s),), lambda: (numerical.expm(a / 60),),
                                   lambda: (numerical.fft.fft(a),), lambda: numerical.qr(a)[1:], lambda: (a @ numerical.asarray(a),)], 50)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_threads_share_a_sparse_array_and_its_factors(self):
        n, rng = 400, np.random.default_rng(4)
        a = (sparse.diags_array([-1.0, 4.0, -1.0], offsets=[-1, 0, 1], shape=(n, n)) + sparse.eye_array(n, k=20)).tocsc()
        b, factors = numerical.asarray(rng.standard_normal(n)), sparse.linalg.splu(a)
        rows, symmetric = a.tocsr(), (a + a.T).tocsr()
        operator = sparse.linalg.aslinearoperator(rows)
        self.assert_threads_alike([lambda: (rows @ b,), lambda: ((rows @ rows).data,), lambda: (a.tocoo().row, a.T.tocsr().indices),
                                   lambda: (rows[3:90, 5:].data, rows.toarray()), lambda: (factors.solve(b), factors.solve(b, "T")),
                                   lambda: (sparse.linalg.splu(a).solve(b),), lambda: sparse.linalg.gmres(operator, b)[:1],
                                   lambda: sparse.linalg.eigsh(symmetric, 3), lambda: (sparse.linalg.expm_multiply(rows, b),)], 6)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_threads_integrate_and_interpolate(self):
        x = numerical.linspace(0.0, 6.0, 50)
        curve = interpolate.CubicSpline(x, numerical.sin(x))

        def solved(method):
            res = integrate.solve_ivp(lambda t, y: [y[1], 5.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]], (0.0, 3.0), [2.0, 0.0], method=method, dense_output=True)
            return res.t, res.y, res.sol(x[:9])

        self.assert_threads_alike([lambda: solved("RK45"), lambda: solved("BDF"), lambda: solved("Radau"), lambda: solved("LSODA"),
                                   lambda: integrate.quad(lambda u: math.exp(-u * u), 0.0, math.inf), lambda: integrate.quad(math.sqrt, 0.0, 2.0, weight="cos", wvar=9.0),
                                   lambda: integrate.dblquad(lambda v, u: u * v * v, 0.0, 1.0, 0.0, 2.0), lambda: (curve(x + 0.05), curve.derivative()(x), curve.integrate(0.5, 5.0)),
                                   lambda: (interpolate.PchipInterpolator(x, numerical.cos(x))(x[1:] - 0.03),),
                                   lambda: (differentiate.derivative(numerical.exp, x[:5]).df,)], 4)

    def test_threads_step_one_lsoda(self):
        def begun():
            return integrate.LSODA(lambda t, y: [y[1], -y[0]], 0.0, [1.0, 0.0], 1e6)

        def stepped(solver):
            return numerical._numerical._lsoda_step(solver._solver, solver._right, solver._read, None)  # pylint: disable=protected-access

        shared, alone = begun(), begun()
        taken, others = [], []
        begin = threading.Barrier(8)

        def worker():
            begin.wait()
            for _ in range(400):
                try:
                    _, t, y, *_ = stepped(shared)
                    taken.append((t, y.tolist()))
                except RuntimeError as raised:
                    others.append(str(raised))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(taken) + len(others), 3200)
        self.assertEqual(set(others) - {"a step of this solver is being taken"}, set())
        expected = [(t, y.tolist()) for _, t, y, *_ in (stepped(alone) for _ in taken)]
        self.assertEqual(sorted(taken), expected)


if __name__ == "__main__":
    unittest.main()
