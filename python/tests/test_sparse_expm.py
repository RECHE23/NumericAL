"""numerical.sparse.linalg's expm_multiply and onenormest against the dense exponential and the exact norm, over times forward, backward and
far from zero, every kind of matrix, and beside scipy.sparse.linalg's where SciPy is installed."""

import inspect
import math
import random
import unittest
import warnings

import numerical
import numerical.sparse as ns
import numerical.sparse.linalg as nsl

try:
    import numpy as np
    import scipy.sparse as ss
    import scipy.sparse.linalg as sl
except ImportError:  # pragma: no cover
    ss = None


def drawn(shape, seed=1, dtype="float64"):
    """Numbers in [-1, 1], the same on every machine."""
    generator = random.Random(seed)
    values = [generator.uniform(-1, 1) for _ in range(math.prod(shape))]
    if dtype.startswith("complex"):
        values = [complex(v, generator.uniform(-1, 1)) for v in values]
    return numerical.reshape(numerical.asarray(values, dtype=dtype), shape)


class Exponential(unittest.TestCase):

    def assertNear(self, found, a, t, b, close=1e-13):
        whole = numerical.expm(t * a)
        scale = float(numerical.max(numerical.abs(whole))) * float(numerical.max(numerical.abs(b))) * a.shape[0]
        self.assertEqual(found.shape, b.shape)
        self.assertLess(float(numerical.max(numerical.abs(found - whole @ b))), close * scale)

    def test_once(self):
        for dtype, close in (("float64", 1e-14), ("complex128", 1e-14), ("float32", 1e-6)):
            for size in (0.01, 1.0, 12.0):  # few terms, many, and more than one step
                a = drawn((12, 12), 3, dtype) * size
                for shape in ((12,), (12, 1), (12, 5)):
                    b = drawn(shape, 4, dtype)
                    for held in (a, ns.csr_array(a), ns.dia_array(a)):
                        x = nsl.expm_multiply(held, b)
                        self.assertEqual(x.dtype, dtype)
                        self.assertNear(x, a, 1.0, b, close * (1 + 10 * size))
                    self.assertNear(nsl.expm_multiply(nsl.aslinearoperator(a), b, traceA=numerical.trace(a)), a, 1.0, b, close * (1 + 10 * size))
        a = ns.csr_array([[0, 1], [0, 0]])
        self.assertTrue(bool(numerical.allclose(nsl.expm_multiply(a, [1, 2]), [3.0, 2.0])))
        together = nsl.expm_multiply(a, ns.eye_array(2, format="csr"))
        self.assertEqual((together.format, together.toarray().tolist()), ("csr", [[1.0, 1.0], [0.0, 1.0]]))
        self.assertEqual(nsl.expm_multiply(numerical.zeros((3, 3)), [1, 2, 3]).tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(nsl.expm_multiply(numerical.zeros((0, 0)), numerical.zeros((0, 2))).shape, (0, 2))

    def test_an_interval_anywhere(self):
        a, b = drawn((9, 9), 3) * 2, drawn((9,), 4)
        for start, stop in ((0, 1), (0.0, 3.0), (1, 0), (-1, 1), (2.0, 2.01), (-3, -2.5), (4, 1), (1, 1)):
            for num in (2, 3, 7, 50, 200):  # as many steps as times or more, and fewer, a divisor of them or not
                x = nsl.expm_multiply(ns.csr_array(a), b, start=start, stop=stop, num=num)
                self.assertEqual((x.shape, x.dtype), ((num, 9), "float64"))
                for i in {0, 1, num // 2, num - 1}:
                    with self.subTest(start=start, stop=stop, num=num, i=i):
                        t, far = start + (stop - start) * i / (num - 1), float(numerical.max(numerical.abs(numerical.expm(start * a))))
                        close = 1e-12 * max(1.0, far * float(numerical.max(numerical.abs(numerical.expm((t - start) * a)))) / float(numerical.max(numerical.abs(numerical.expm(t * a)))))
                        self.assertNear(x[i], a, t, b, close)
        self.assertTrue(numerical.array_equal(nsl.expm_multiply(a, b, start=1, stop=2, num=3), numerical.expm_multiply(a, b, start=1, stop=2, num=3)))
        open_ended = nsl.expm_multiply(ns.csr_array(a), b, start=0, stop=1, num=4, endpoint=False)
        self.assertNear(open_ended[3], a, 0.75, b)
        self.assertEqual(nsl.expm_multiply(a, b, start=0, stop=1).shape, (50, 9))
        wide = nsl.expm_multiply(ns.csr_array(a), ns.csr_array(b[:, None]), start=0, stop=1, num=3)
        self.assertEqual(wide.shape, (3, 9, 1))
        z = drawn((6, 6), 5, "complex64")
        self.assertEqual(nsl.expm_multiply(ns.csr_array(z), drawn((6, 2), 6, "float32"), start=0, stop=1, num=5).dtype, "complex128")

    def test_operators(self):
        a, b = drawn((30, 30), 3) - 2 * numerical.eye(30), drawn((30,), 4)
        with self.assertWarnsRegex(UserWarning, "Trace of LinearOperator not available") as told:
            self.assertNear(nsl.expm_multiply(nsl.aslinearoperator(a), b), a, 1.0, b, 1e-11)
        self.assertEqual(told.filename, __file__)
        with self.assertWarns(UserWarning):
            x = nsl.expm_multiply(nsl.aslinearoperator(a), b, start=0, stop=1, num=3)
        self.assertNear(x[2], a, 1.0, b, 1e-11)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nsl.expm_multiply(nsl.aslinearoperator(a), b, traceA=-60.0)

    def test_refusals(self):
        a, b = drawn((4, 4)), numerical.ones(4)
        sparse = ns.csr_array(a)
        for call, kind, message in ((lambda: nsl.expm_multiply(sparse, b, start=0, stop=1, num=1), ValueError, "at least two time points"), (lambda: nsl.expm_multiply(a[:2], b), ValueError, "like a square matrix"), (lambda: nsl.expm_multiply(a, b[:3]), ValueError, "are incompatible"),
                                    (lambda: nsl.expm_multiply(a, 2.0), ValueError, "are incompatible"), (lambda: nsl.expm_multiply(a, numerical.ones((4, 2, 2))), ValueError, "a matrix or a vector"),
                                    (lambda: nsl.expm_multiply(a, b, start=0, stop=1, num=1), ValueError, "at least two time points"), (lambda: nsl.expm_multiply(sparse, b, stop=1), TypeError, "`start` and its `stop`"),
                                    (lambda: nsl.expm_multiply(ns.csr_array([[0.0, math.inf], [0.0, 0.0]]), [1.0, 1.0]), ValueError, "not finite"), (lambda: nsl.expm_multiply(sparse, b, num=5), TypeError, "`start` and its `stop`")):
            with self.assertRaisesRegex(kind, message):
                call()


class OneNorm(unittest.TestCase):

    def test_bounds(self):
        exact = 0
        for dtype in ("float64", "complex128"):
            for n in (1, 2, 3, 5, 30, 60):
                for seed in range(8):
                    a = drawn((n, n), seed, dtype) ** 3
                    want = float(numerical.max(numerical.sum(numerical.abs(a), axis=0)))
                    for t in (1, 2, 4):
                        bound, v, w = nsl.onenormest(ns.csr_array(a), t=t, compute_v=True, compute_w=True)
                        self.assertTrue(want / 3 <= bound <= want * (1 + 1e-14), (n, t, bound, want))
                        self.assertTrue(bool(numerical.allclose(numerical.asarray(a @ v), w)))
                        self.assertAlmostEqual(float(numerical.sum(numerical.abs(w))), bound, places=12)
                        exact += bound >= want * (1 - 1e-14)
        self.assertGreater(exact, 0.7 * 2 * 6 * 8 * 3)
        holed = drawn((30, 30)) * (numerical.arange(30) % 3 == 0)[:, None]  # the sign of a zero is one
        self.assertGreater(nsl.onenormest(holed, t=1), 0.9 * float(numerical.linalg.norm(holed, 1)))
        a = drawn((30, 30))
        self.assertEqual(len(nsl.onenormest(a, compute_w=True)), 2)
        self.assertEqual(nsl.onenormest(numerical.zeros((20, 20))), 0.0)
        self.assertLessEqual(nsl.onenormest(nsl.aslinearoperator(a) ** 2), float(numerical.linalg.norm(a @ a, 1)) * (1 + 1e-14))

    def test_refusals(self):
        for options, message in (({"itmax": 1}, "at least two iterations"), ({"t": 0}, "at least one column")):
            with self.assertRaisesRegex(ValueError, message):
                nsl.onenormest(numerical.eye(9), **options)
        with self.assertRaisesRegex(ValueError, "like a square matrix"):
            nsl.onenormest(numerical.ones((2, 3)))


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def test_the_same_answers(self):
        a = np.asarray(drawn((12, 12), 3)) * 2
        for b in (np.ones(12), np.arange(24.0).reshape(12, 2)):
            for held in (a, ss.csr_array(a), ss.dia_array(a)):
                for options in ({}, {"start": 0, "stop": 1, "num": 5}, {"start": 0, "stop": 2, "num": 90}, {"start": 0, "stop": 1, "num": 4, "endpoint": False}):
                    np.testing.assert_allclose(np.asarray(nsl.expm_multiply(held, b, **options)), sl.expm_multiply(held, b, **options), rtol=1e-10, atol=1e-10)

    def test_the_signatures(self):
        for name in ("expm_multiply", "onenormest"):
            self.assertEqual(str(inspect.signature(getattr(nsl, name))), str(inspect.signature(getattr(sl, name))))


if __name__ == "__main__":
    unittest.main()
