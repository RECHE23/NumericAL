"""Element-wise arithmetic, reductions, reshaping and creation of Tensors against NumPy's own, over every pair
of a set of shapes that broadcast (and the pairs that do not), both dtypes, every axis. Deterministic; skipped
when NumPy is not importable (CI installs it)."""
import itertools
import math
import operator
import unittest

import numerical

try:
    import numpy as np
except ImportError:
    np = None

SHAPES = [(), (1,), (3,), (2, 1), (1, 3), (2, 3), (4, 1, 3), (1, 2, 1), (0,), (2, 0)]
OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]


@unittest.skipIf(np is None, "NumPy not installed")
class Arithmetic(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261012)

    def array(self, shape, cplx=False):
        a = self.rng.uniform(0.5, 2.0, shape)
        return a + 1j * self.rng.uniform(0.5, 2.0, shape) if cplx else a

    def test_every_pair_of_shapes_broadcasts_as_numpy(self):
        for (sa, sb), op, (ca, cb) in itertools.product(itertools.product(SHAPES, SHAPES), OPERATORS,
                                                       [(False, False), (False, True), (True, True)]):
            a, b = self.array(sa, ca), self.array(sb, cb)
            with self.subTest(a=sa, b=sb, op=op.__name__, complex=(ca, cb)):
                try:
                    want = op(a, b)
                except ValueError:
                    with self.assertRaises(ValueError):
                        op(numerical.asarray(a), numerical.asarray(b))
                    continue
                got = op(numerical.asarray(a), numerical.asarray(b))
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.dtype, str(want.dtype))
                if cb and op in (operator.mul, operator.truediv):
                    # A complex product or quotient is the C++ library's (C's Annex G scaling), NumPy's its own
                    # formula (Smith's for the quotient): they agree to a few units in the last place.
                    np.testing.assert_allclose(np.asarray(got), want, rtol=4 * np.finfo(float).eps, atol=0)
                else:
                    np.testing.assert_array_equal(np.asarray(got), want)

    def test_numbers_lists_and_reflected_operators(self):
        t = numerical.asarray([[1.0, 2.0], [3.0, 4.0]])
        a = np.asarray(t)
        for got, want in [(t + 1, a + 1), (1 + t, 1 + a), (2 - t, 2 - a), (t * [10, 0], a * [10, 0]),
                          ([1.0, 2.0] / t, [1.0, 2.0] / a), (t * 1j, a * 1j), (-t, -a), (+t, +a)]:
            np.testing.assert_array_equal(np.asarray(got), want)

    def test_an_unreadable_operand_is_not_implemented(self):
        with self.assertRaises(TypeError):
            numerical.asarray([1.0]) + "text"
        with self.assertRaises(TypeError):
            "text" - numerical.asarray([1.0])

    def test_a_broadcast_failure_is_a_value_error_and_a_numerical_error(self):
        with self.assertRaises(numerical.error):
            numerical.ones((2, 3)) + numerical.ones(4)


@unittest.skipIf(np is None, "NumPy not installed")
class Reductions(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_every_axis_as_numpy(self):
        for shape in [(5,), (3, 4), (2, 3, 4), (1, 5, 1)]:
            for cplx in (False, True):
                a = self.rng.standard_normal(shape) + (1j * self.rng.standard_normal(shape) if cplx else 0)
                t = numerical.asarray(a)
                for axis in [None] + list(range(-len(shape), len(shape))):
                    names = ["sum", "mean"] + ([] if cplx else ["max", "min"])
                    for name in names:
                        with self.subTest(shape=shape, axis=axis, op=name, complex=cplx):
                            got = getattr(numerical, name)(t, axis)
                            want = getattr(np, name)(a, axis=axis)
                            np.testing.assert_allclose(np.asarray(got), want, rtol=1e-13, atol=1e-13)
                            method = getattr(t, name)(axis=axis)  # the method is the function
                            np.testing.assert_array_equal(np.asarray(method), np.asarray(got))

    def test_a_long_sum_is_pairwise(self):
        # A million times 0.1 (the double nearest 0.1): summed in order the error is about 1e-6; pairwise it
        # stays within a few units of 1e-11, as NumPy's. (NumPy's vector builds group the terms their own way,
        # so the last bits are not portable: equal on one platform, a few ulp apart on another.)
        exact = 100000.0000000000055511151231257827
        tenths = numerical.full(10 ** 6, 0.1)
        self.assertLess(abs(numerical.sum(tenths) - exact), 1e-9)
        self.assertLess(abs(numerical.sum(tenths) - np.sum(np.full(10 ** 6, 0.1))), 1e-9)

    def test_nan_wins_and_empty_extremes_are_refused(self):
        t = numerical.asarray([1.0, float("nan"), 3.0])
        self.assertTrue(math.isnan(numerical.max(t)) and math.isnan(numerical.min(t)))
        with self.assertRaises(ValueError):
            numerical.max(numerical.zeros(0))
        with self.assertRaises(ValueError):
            numerical.sum(numerical.ones((2, 3)), axis=2)
        with self.assertRaises(TypeError):
            numerical.max(numerical.ones(2, dtype="complex128"))


@unittest.skipIf(np is None, "NumPy not installed")
class ShapesAndCreation(unittest.TestCase):
    def test_reshape_as_numpy(self):
        a = np.arange(24.0)
        t = numerical.asarray(a)
        for shape in [(24,), (2, 12), (2, 3, 4), (4, -1), (-1, 2, 3), (1, 24, 1)]:
            with self.subTest(shape=shape):
                np.testing.assert_array_equal(np.asarray(numerical.reshape(t, shape)), a.reshape(shape))
                np.testing.assert_array_equal(np.asarray(t.reshape(*shape)), a.reshape(shape))
        self.assertEqual(t.reshape(24).shape, (24,))
        for bad in [(5,), (5, -1), (-1, -1), (0, -1)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                numerical.reshape(t, bad)

    def test_creation_as_numpy(self):
        cases = [(numerical.zeros((2, 3)), np.zeros((2, 3))), (numerical.ones(4), np.ones(4)),
                 (numerical.zeros(2, dtype="complex128"), np.zeros(2, dtype=complex)),
                 (numerical.full((2,), 2.5), np.full((2,), 2.5)), (numerical.full(3, 1j), np.full(3, 1j)),
                 # an array-like value broadcast to the shape, its dtype taken (a SystemError before)
                 (numerical.full((2, 2), [1.0, 2.0]), np.full((2, 2), [1.0, 2.0])),
                 (numerical.full((2, 3), numerical.asarray([[1.0], [2.0]])), np.full((2, 3), [[1.0], [2.0]])),
                 (numerical.full((2,), [1j, 2.0]), np.full((2,), [1j, 2.0])),
                 (numerical.full((2, 2), [1.0, 2.0], dtype="float32"), np.full((2, 2), [1.0, 2.0], dtype=np.float32)),
                 # integers int64 as ours, where NumPy's default (intp) is int32 on a 32-bit Python
                 (numerical.eye(3), np.eye(3)), (numerical.arange(5), np.arange(5, dtype=np.int64)),
                 (numerical.arange(1, 2, 0.25), np.arange(1, 2, 0.25)),
                 (numerical.arange(3, 0, -1), np.arange(3, 0, -1, dtype=np.int64)),
                 (numerical.linspace(0, 1, 7), np.linspace(0, 1, 7)), (numerical.linspace(-2, 5), np.linspace(-2, 5)),
                 (numerical.linspace(0, 1, 1), np.linspace(0, 1, 1)), (numerical.linspace(0, 1, 0), np.linspace(0, 1, 0))]
        for got, want in cases:
            with self.subTest(want=want):
                self.assertEqual(got.dtype, str(want.dtype))
                np.testing.assert_array_equal(np.asarray(got), want)

    def test_arange_in_a_dtype_as_numpy_fills_it(self):
        # the first two values start and start + step in the dtype, then first + i (second − first) computed in it
        for args in ((4,), (0, 5, 1), (1, 2, 0.25), (0, 1, 0.1), (10, 0, -1.5), (0.5, 3, 1), (0, 1e5, 0.37), (1, 1, 1)):
            for dtype in ("float32", "int64", "complex128", "complex64", "float64"):
                with self.subTest(args=args, dtype=dtype):
                    got, want = numerical.arange(*args, dtype=dtype), np.arange(*args, dtype=dtype)
                    self.assertEqual(got.dtype, str(want.dtype))
                    np.testing.assert_array_equal(np.asarray(got), want)

    def test_full_refuses_a_value_that_does_not_broadcast(self):
        with self.assertRaises(ValueError):
            numerical.full((2, 3), [1.0, 2.0])

    def test_asarray_takes_numpy_types_and_dtypes(self):
        for dtype in (np.float64, np.float32, np.complex128, np.complex64, np.bool_):
            for given in (dtype, np.dtype(dtype)):
                with self.subTest(dtype=given):
                    want = np.asarray([1.0, 0.0], dtype=given)
                    for obj in ([1.0, 0.0], np.array([1.0, 0.0]), numerical.asarray([1.0, 0.0])):
                        got = numerical.asarray(obj, dtype=given)
                        self.assertEqual(got.dtype, str(want.dtype))
                        np.testing.assert_array_equal(np.asarray(got), want)
        tensor = numerical.asarray([1.0, 2.0])
        for given in (np.dtype("float64"), np.dtype("complex128")):  # equal to the type: a rank-0 Tensor of it
            with self.subTest(reduction_dtype=given):
                self.assertEqual(tensor.sum(dtype=given), 3.0)
                self.assertEqual((tensor.sum(dtype=given).dtype, tensor.sum(dtype=given).shape), (given.name, ()))
        for given in (np.int32, np.dtype("float16"), np.dtype("U3")):
            with self.subTest(dtype=given), self.assertRaises(TypeError):
                numerical.asarray([1.0], dtype=given)

    def test_creation_refuses_what_numpy_refuses(self):
        for call in [lambda: numerical.zeros(-1), lambda: numerical.eye(-2), lambda: numerical.arange(0, 1, 0),
                     lambda: numerical.linspace(0, 1, -1), lambda: numerical.zeros(2, dtype="int32")]:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        # A count past what memory can hold is a Python exception, not an abort of the interpreter; on a 32-bit
        # interpreter the count does not fit an index at all, and Python refuses it first (OverflowError).
        with self.assertRaises((numerical.error, MemoryError, OverflowError)):
            numerical.linspace(0, 1, 2**62)


@unittest.skipIf(np is None, "NumPy not installed")
class PythonProtocol(unittest.TestCase):
    """What a ported NumPy script asks of an array without naming a function: its truth value, a scalar
    conversion, an index. Each answers as NumPy's or raises where NumPy raises; none answers otherwise."""

    def test_truth_value_as_numpy(self):
        for values in [[0.0], [2.0], [[0.0]], [0j], [1j]]:
            with self.subTest(values=values):
                self.assertEqual(bool(numerical.asarray(values)), bool(np.asarray(values)))
        for shape in [(0,), (3,), (2, 2)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    bool(np.zeros(shape))
                with self.assertRaises(ValueError):
                    bool(numerical.zeros(shape))

    def test_only_rank_zero_converts_to_a_scalar(self):
        self.assertEqual(float(numerical.asarray(2.5)), 2.5)
        self.assertEqual(int(numerical.asarray(3.9)), 3)
        self.assertEqual(complex(numerical.asarray(1 + 2j)), 1 + 2j)
        self.assertEqual(float(numerical.sum(numerical.ones((2, 2)), 0)[0]), 2.0)
        for convert in (float, int, complex):
            with self.subTest(convert=convert.__name__), self.assertRaisesRegex(TypeError, "rank-0"):
                convert(numerical.ones(1))

    def test_a_tensor_is_unhashable(self):  # equality is element-wise, as a NumPy array's
        with self.assertRaises(TypeError):
            hash(numerical.ones(2))

    def test_array_equal_as_numpy(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        nan = [1.0, float("nan")]
        for x, y in [(a, a), (a, [[1, 2], [3, 4]]), (a, [[1.0, 2.0]]), ([1.0, 2.0], [1.0, 2.5]), (nan, nan),
                     ([1j], [1j]), ([], []), ([1.0, 2.0], [1.0 + 0j, 2.0]), ([1.0, 2.0], [1.0 + 1j, 2.0]),
                     ([0.0], [-0.0]), ([[1.0, 2.0]], [[1.0], [2.0]])]:
            with self.subTest(x=x, y=y):
                self.assertEqual(numerical.array_equal(numerical.asarray(x), y), np.array_equal(x, y))
        big = np.arange(10_000.0).reshape(100, 100)
        changed = big.copy()
        changed[99, 99] = -1.0
        self.assertTrue(numerical.array_equal(big, big.copy()))
        self.assertFalse(numerical.array_equal(big, changed))  # the last element differs

    def test_the_native_comparison_refuses_tensors_of_another_dtype_or_size(self):
        with self.assertRaises(numerical.error):
            numerical._numerical._equal(numerical.asarray([1.0]), numerical.asarray([1j]))
        with self.assertRaises(numerical.error):
            numerical._numerical._equal(numerical.asarray([1.0]), numerical.asarray([1.0, 2.0]))
        with self.assertRaises(numerical.error):
            numerical._numerical._equal(numerical.asarray([1.0]), [1.0])


@unittest.skipIf(np is None, "NumPy not installed")
class ElementwiseFunctions(unittest.TestCase):
    """The C++ library's functions against NumPy's own implementations: equal to a few units in the last
    place, not to the bit (NumPy computes some of them with its own vector code)."""

    def test_functions_and_power_as_numpy(self):
        rng = np.random.default_rng(11)
        real = rng.uniform(0.1, 3.0, (4, 5))
        cplx = real + 1j * rng.uniform(-2.0, 2.0, (4, 5))
        for a in (real, cplx):
            t = numerical.asarray(a)
            for name, reference in [("exp", np.exp), ("log", np.log), ("sqrt", np.sqrt), ("sin", np.sin),
                                    ("cos", np.cos), ("tan", np.tan), ("tanh", np.tanh),
                                    ("absolute", np.abs)]:
                with self.subTest(function=name, dtype=a.dtype):
                    got = getattr(numerical, name)(t)
                    want = reference(a)
                    self.assertEqual(got.dtype, str(want.dtype))
                    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-14, atol=1e-15)
            with self.subTest(power=a.dtype):
                np.testing.assert_allclose(np.asarray(t ** 2.5), a ** 2.5, rtol=1e-14)
                np.testing.assert_allclose(np.asarray(1.5 ** t), 1.5 ** a, rtol=1e-14)
                np.testing.assert_allclose(np.asarray(numerical.power(t, t)), np.power(a, a), rtol=1e-14)
                np.testing.assert_allclose(np.asarray(abs(t)), np.abs(a), rtol=1e-15)

    def test_outside_the_real_domain_is_nan_as_numpy(self):
        t = numerical.asarray([-1.0, 0.0])
        self.assertTrue(math.isnan(numerical.sqrt(t)[0]) and math.isnan(numerical.log(t)[0]))
        self.assertEqual(numerical.log(t)[1], -math.inf)


if __name__ == "__main__":
    unittest.main()
