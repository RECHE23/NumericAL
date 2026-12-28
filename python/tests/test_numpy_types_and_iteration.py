"""promote_types, common_type, asarray_chkfinite, iterable, mask_indices, ndindex, ndenumerate, apply_over_axes,
piecewise, mgrid, ogrid, binary_repr, base_repr and euler_gamma, as NumPy's: values and dtypes against NumPy's answers,
to the bit, with NumPy's errors. Deterministic; the comparisons skipped without NumPy."""
import unittest

import numerical

try:
    import numpy as np
except ImportError:
    np = None
_NUMPY_2_6 = np is not None and tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 6)

DTYPES = ("bool", "int64", "float32", "float64", "complex64", "complex128")


class WithoutNumPy(unittest.TestCase):
    def test_types(self):
        self.assertEqual(numerical.promote_types("int64", "float32"), "float64")
        self.assertEqual(numerical.promote_types(numerical.float32, "complex64"), "complex64")
        self.assertEqual(numerical.common_type(numerical.ones(2, "float32")), "float32")
        self.assertEqual(numerical.common_type(numerical.ones(2, "int64"), numerical.ones(1, "complex64")), "complex128")
        self.assertEqual(numerical.common_type(), "float32")
        with self.assertRaises(TypeError):
            numerical.common_type(numerical.ones(2, "bool"))
        self.assertEqual(numerical.euler_gamma, 0.5772156649015329)

    def test_checks(self):
        self.assertEqual(numerical.asarray_chkfinite([1, 2]).tolist(), [1, 2])
        self.assertEqual(numerical.asarray_chkfinite([1.0, 2.0], "float32").dtype, "float32")
        for bad in ([1.0, float("inf")], [float("nan")], [complex(0.0, float("nan"))]):
            with self.assertRaises(ValueError):
                numerical.asarray_chkfinite(bad)
        self.assertTrue(numerical.iterable([1]) and numerical.iterable(numerical.ones(2)) and numerical.iterable("ab"))
        self.assertFalse(numerical.iterable(1) or numerical.iterable(numerical.asarray(1.0)))

    def test_indices(self):
        rows, cols = numerical.mask_indices(3, numerical.tril, -1)
        self.assertEqual((rows.tolist(), cols.tolist()), ([1, 2, 2], [0, 0, 1]))
        self.assertEqual(list(numerical.ndindex((2, 1))), [(0, 0), (1, 0)])
        self.assertEqual(list(numerical.ndindex()), [()])
        self.assertEqual(list(numerical.ndindex(0, 3)), [])
        for shape in ((-1,), (2, -1), ((0, -3),)):
            with self.assertRaisesRegex(ValueError, "negative dimensions are not allowed"):
                numerical.ndindex(*shape)
        pairs = [(index, value.tolist()) for index, value in numerical.ndenumerate([[1, 2], [3, 4]])]
        self.assertEqual(pairs, [((0, 0), 1), ((0, 1), 2), ((1, 0), 3), ((1, 1), 4)])
        self.assertEqual([index for index, _ in numerical.ndenumerate(5.0)], [()])

    def test_apply_over_axes(self):
        cube = numerical.reshape(numerical.arange(24.0), (2, 3, 4))
        self.assertEqual(numerical.apply_over_axes(numerical.sum, cube, [0, -1]).tolist(), [[[60.0], [92.0], [124.0]]])
        self.assertEqual(numerical.apply_over_axes(numerical.cumsum, cube, 1).shape, (2, 3, 4))
        with self.assertRaises(ValueError):
            numerical.apply_over_axes(lambda a, axis: numerical.sum(a), cube, [0])

    def test_piecewise(self):
        x = numerical.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
        self.assertEqual(numerical.piecewise(x, [x < 0, x > 0], [-1.0, 1.0]).tolist(), [-1.0, -1.0, 0.0, 1.0, 1.0])
        self.assertEqual(numerical.piecewise(x, [x < 0], [lambda v: v * 2, lambda v: v + 0.5]).tolist(),
                         [-4.0, -2.0, 0.5, 1.5, 2.5])
        self.assertEqual(numerical.piecewise(x, x > 1, [lambda v, k: v * k], 3.0).tolist(), [0.0, 0.0, 0.0, 0.0, 6.0])
        self.assertEqual(numerical.piecewise(x, [x > 9], [lambda v: 1 / v]).tolist(), [0.0] * 5)  # never called
        integers = numerical.asarray([-2, 3], "int64")
        kept = numerical.piecewise(integers, [integers < 0], [lambda v: v * 2.5, 7])
        self.assertEqual((kept.dtype, kept.tolist()), ("int64", [-5, 7]))
        scalar = numerical.piecewise(numerical.asarray(2.0), [True], [lambda v: v * 3])
        self.assertEqual((scalar.shape, scalar.tolist()), ((), 6.0))
        self.assertEqual(numerical.piecewise(numerical.asarray(2.0), [False], [1.0, -1.0]).tolist(), -1.0)
        with self.assertRaises(ValueError):
            numerical.piecewise(x, [x < 0, x > 0], [1.0])

    def test_grids(self):
        self.assertEqual(numerical.mgrid[0:3].tolist(), [0, 1, 2])
        dense = numerical.mgrid[0:2, 0:3]
        self.assertEqual((dense.dtype, dense.tolist()), ("int64", [[[0, 0, 0], [1, 1, 1]], [[0, 1, 2], [0, 1, 2]]]))
        self.assertEqual(numerical.mgrid[0:1:3j].tolist(), [0.0, 0.5, 1.0])
        rows, cols = numerical.ogrid[0:2, 1:4:1.5]
        self.assertEqual((rows.shape, cols.shape, cols.dtype), ((2, 1), (1, 2), "float64"))
        self.assertEqual(numerical.ogrid[:3].tolist(), [0, 1, 2])
        self.assertEqual(numerical.mgrid[-3.82:0.77:0.64, 0:1][0, 6, 0], 6 * 0.64 - 3.82)  # k step + start, not a sum of steps
        self.assertEqual([len(axis) for axis in (numerical.ogrid[1:0, 0:2][0], numerical.ogrid[0:2, 0:0][1][0])], [0, 0])
        with self.assertRaisesRegex(ValueError, "negative dimensions are not allowed"):
            numerical.mgrid[1:0, 0:2]
        with self.assertRaises(TypeError):
            numerical.mgrid[1]

    def test_reprs(self):
        self.assertEqual([numerical.binary_repr(n) for n in (0, 5, -5)], ["0", "101", "-101"])
        self.assertEqual([numerical.binary_repr(n, 8) for n in (5, -1, -128, 0)],
                         ["00000101", "11111111", "10000000", "00000000"])
        with self.assertRaises(ValueError):
            numerical.binary_repr(-129, 8)
        self.assertEqual([numerical.base_repr(n, 16) for n in (0, 255, -255)], ["0", "FF", "-FF"])
        self.assertEqual(numerical.base_repr(5, 2, padding=3), "000101")
        for base in (1, 37):
            with self.assertRaises(ValueError):
                numerical.base_repr(5, base)


@unittest.skipIf(np is None, "NumPy is not installed")
class AgainstNumPy(unittest.TestCase):
    def assertSame(self, ours, theirs, label):
        try:
            want = theirs()
        except (TypeError, ValueError) as error:
            with self.assertRaises(type(error), msg=label):
                ours()
            return
        got = ours()
        if isinstance(want, tuple):
            self.assertEqual(len(got), len(want), label)
            for part, wanted in zip(got, want):
                self.assertSame(lambda part=part: part, lambda wanted=wanted: wanted, label)
            return
        want = np.asarray(want)
        if want.dtype.kind in "iu":  # NumPy's indices are intp (int32 on a 32-bit Windows)
            want = want.astype(np.int64)
        got = np.asarray(got)
        self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype), label)
        self.assertEqual(got.tobytes(), want.tobytes(), label)

    def test_types(self):
        for first in DTYPES:
            for second in DTYPES:
                self.assertEqual(numerical.promote_types(first, second), str(np.promote_types(first, second)))
        for group in (["int64"], ["float32"], ["float32", "int64"], ["complex64"], ["complex64", "float64"],
                      ["float32", "complex64"], ["int64", "int64"]):
            arrays = [np.ones(2, dtype) for dtype in group]
            self.assertEqual(numerical.common_type(*[numerical.asarray(a) for a in arrays]),
                             np.dtype(np.common_type(*arrays)).name, group)
        self.assertEqual(numerical.euler_gamma, np.euler_gamma)

    def test_values(self):
        for values in ([1.0, 2.0], [1, 2], [True], [1.0, np.inf], [np.nan, 1.0], [1j, 2.0]):
            self.assertSame(lambda: numerical.asarray_chkfinite(values), lambda: np.asarray_chkfinite(values), values)
        for k in (-2, 0, 1):
            for ours, theirs in ((numerical.triu, np.triu), (numerical.tril, np.tril)):
                self.assertSame(lambda: numerical.mask_indices(4, ours, k), lambda: np.mask_indices(4, theirs, k), k)
        for shape in ((2, 3), (1,), (), (2, 0, 2)):
            self.assertEqual(list(numerical.ndindex(*shape)), list(np.ndindex(*shape)))
        grid = np.arange(6.0).reshape(2, 3)
        self.assertEqual([(i, v.tolist()) for i, v in numerical.ndenumerate(grid)],
                         [(i, v.item()) for i, v in np.ndenumerate(grid)])
        cube = np.arange(24.0).reshape(2, 3, 4)
        for function, theirs in ((numerical.sum, np.sum), (numerical.mean, np.mean), (numerical.cumsum, np.cumsum)):
            for axes in ([0, 2], 1, [-1], (0, 1, 2)):
                self.assertSame(lambda: numerical.apply_over_axes(function, cube, axes),
                                lambda: np.apply_over_axes(theirs, cube, axes), (function, axes))

    def test_piecewise(self):
        x = np.linspace(-2.5, 2.5, 11)
        cases = [([x < 0, x >= 0], [-1, 1]), ([x < 0, x > 0], [lambda v: -v, lambda v: v * 2]),
                 ([x < -1, x > 1], [0, lambda v: v ** 2, 7.5]), ([x < 0], [lambda v: v + 1, lambda v: v - 1]),
                 ([x > 9], [lambda v: 1 / v]), (x > 1, [lambda v: v + 1]), ([x < 0, x > 0], [1.0])]
        for conditions, functions in cases:
            ours = [numerical.asarray(c) for c in conditions] if isinstance(conditions, list) else conditions
            self.assertSame(lambda: numerical.piecewise(numerical.asarray(x), ours, functions),
                            lambda: np.piecewise(x, conditions, functions), functions)
        integers = np.arange(-3, 4)
        self.assertSame(lambda: numerical.piecewise(integers, [integers < 0], [lambda v: v * 2.7, 5]),
                        lambda: np.piecewise(integers, [integers < 0], [lambda v: v * 2.7, 5]), "int64")
        matrix = np.arange(12.0).reshape(3, 4)
        self.assertSame(lambda: numerical.piecewise(matrix, [matrix > 5], [numerical.sqrt, -1.0]),
                        lambda: np.piecewise(matrix, [matrix > 5], [np.sqrt, -1.0]), "matrix")
        for value, conditions in ((2.0, [True]), (-2.0, [False]), (1.0, True)):
            self.assertSame(lambda: numerical.piecewise(numerical.asarray(value), conditions, [lambda v: v * 3, 4.0]),
                            lambda: np.piecewise(np.asarray(value), conditions, [lambda v: v * 3, 4.0]), value)

    def test_grids(self):
        for key in (slice(0, 5), (slice(0, 5), slice(0, 3)), slice(-1, 1, 5j), (slice(0, 1, 3j), slice(2, 8, 2)),
                    slice(0.5, 3), slice(5), (slice(1, 10, 3), slice(None, 2)), (slice(0, 2), slice(0, 2), slice(0, 3))):
            self.assertSame(lambda: numerical.mgrid[key], lambda: np.mgrid[key], key)
            self.assertSame(lambda: numerical.ogrid[key], lambda: tuple(np.ogrid[key]) if isinstance(key, tuple)
                            else np.ogrid[key], key)
        rng = np.random.default_rng(20261222)
        for _ in range(400):  # steps that no binary fraction holds
            start, length, step = (round(float(v), 2) for v in rng.uniform((-5, 0.1, 0.05), (5, 6, 1.3)))
            stop, count = start + length, int(rng.integers(1, 30)) * 1j
            for key in (slice(start, stop, step), slice(start, stop, count), (slice(start, stop, step), slice(0, 3)),
                        (slice(start, stop, count), slice(stop, start, -step))):
                self.assertSame(lambda: numerical.mgrid[key], lambda: np.mgrid[key], key)
        single = np.float32
        for key in (slice(single(0), 1, single(0.25)), (slice(single(0), 1, single(0.25)), slice(0, 2)), slice(single(0), single(1), 3j),
                    (slice(0, 1, np.complex64(3j)), slice(0, 2)), slice(0, 3, np.int64(2)), (slice(0, 0.3, 0.1), slice(np.int64(2)))):
            self.assertSame(lambda: numerical.mgrid[key], lambda: np.mgrid[key], key)
        self.assertEqual(numerical.mgrid[np.int32(0):np.int32(3), 0:2].dtype, "int64")

    def test_reprs(self):
        for number in (0, 1, 5, -1, -2, -3, -4, -5, -8, 7, 255, -128, -129):
            for width in (None, 1, 3, 8, 16):
                self.assertSame(lambda: numerical.binary_repr(number, width), lambda: np.binary_repr(number, width),
                                (number, width))
        for number in (0, 5, -5, 255, 3.7, -36):
            for base in (1, 2, 8, 16, 36, 37):
                for padding in (0, 3) if number != 0 or _NUMPY_2_6 else (0,):  # a zero is a digit from NumPy 2.6 on
                    self.assertSame(lambda: numerical.base_repr(number, base, padding),
                                    lambda: np.base_repr(number, base, padding), (number, base, padding))


if __name__ == "__main__":
    unittest.main()
