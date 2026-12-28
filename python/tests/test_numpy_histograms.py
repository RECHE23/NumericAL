"""trapezoid, gradient, diagflat, indices, ix_, ravel_multi_index, unravel_index, correlate, convolve, bincount,
histogram (both on the threads too), histogram_bin_edges and fft.next_fast_len against NumPy's and SciPy's answers: to the bit, but for a
trapezoid along an axis that is not the last (its sum pairwise per column, NumPy's row after row) and the
correlations (each lag's sum in its terms' order, NumPy's in its BLAS's), within a few ulps there; with their errors.
Deterministic; the comparisons skipped without NumPy."""
import math
import unittest
import warnings

import numerical
import numerical.fft

try:
    import numpy as np
except ImportError:
    np = None

_NUMPY_2_3 = np is not None and tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 3)
_NUMPY_2_5 = np is not None and tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 5)

try:
    import scipy.fft as scipy_fft
except ImportError:
    scipy_fft = None


class WithoutNumPy(unittest.TestCase):
    def test_values(self):
        inf, nan = math.inf, math.nan  # as NumPy 2.6
        self.assertEqual(numerical.linspace(inf, inf, 3).tolist(), [inf] * 3)
        self.assertEqual(numerical.linspace([inf, 1.0], [inf, 3.0], 3).tolist(), [[inf, 1.0], [inf, 2.0], [inf, 3.0]])
        self.assertEqual(numerical.i0([inf, -inf]).tolist(), [inf, inf])
        self.assertTrue(6.7e307 < numerical.i0(713.0) < 6.8e307)
        self.assertEqual([numerical.base_repr(0, 2, k) for k in (0, 2)], ["0", "000"])
        for bins in ([nan, 1.0], [1.0, nan], [1.0, 2.0, 1.0]):
            with self.assertRaises(ValueError):
                numerical.digitize([0.5], bins)
        with self.assertRaises(TypeError):
            numerical.digitize([0.5], [1j, 2.0])
        for outside in ([-4, 0], [0, 4]):
            with self.assertRaises(IndexError):
                numerical.insert([1, 2, 3], outside, 9)
        self.assertEqual(math.copysign(1, numerical.quantile([-0.0, 0.0], 0.0, method="weibull")), 1.0)
        self.assertEqual(numerical.trapezoid([1.0, 2.0, 3.0]), 4.0)
        self.assertEqual(numerical.trapezoid([1.0, 2.0], x=[0.0, 2.0]), 3.0)
        self.assertEqual(numerical.gradient([1.0, 2.0, 4.0, 7.0]).tolist(), [1.0, 1.5, 2.5, 3.0])
        self.assertEqual(numerical.gradient([1.0, 4.0, 9.0], edge_order=2).tolist(), [2.0, 4.0, 6.0])
        self.assertEqual(len(numerical.gradient([[1.0, 2.0], [3.0, 5.0]])), 2)
        self.assertEqual(numerical.gradient([0.0, 3.0], numerical.asarray([-2**62, 2**62 + 2**61], "int64")).tolist(),
                         [3.0 / (2.0**63 + 2.0**61)] * 2)  # a step past int64's range
        self.assertEqual(numerical.gradient([0.0, 1.0], numerical.asarray([2**60, 2**60 + 1], "int64")).tolist(), [1.0, 1.0])
        self.assertEqual(numerical.diagflat(numerical.asarray([1, 2], "int64"), -1).tolist(),
                         [[0, 0, 0], [1, 0, 0], [0, 2, 0]])
        self.assertEqual(numerical.diag(numerical.asarray([3], "int64")).dtype, "int64")
        self.assertEqual(numerical.indices((2, 2)).tolist(), [[[0, 0], [1, 1]], [[0, 1], [0, 1]]])
        self.assertEqual([t.shape for t in numerical.indices((2, 3), sparse=True)], [(2, 1), (1, 3)])
        self.assertEqual([t.tolist() for t in numerical.ix_([True, False, True], [2])], [[[0], [2]], [[2]]])
        self.assertEqual(numerical.ravel_multi_index(([1, 2], [0, 3]), (3, 4)).tolist(), [4, 11])
        self.assertEqual(numerical.ravel_multi_index((1, 5), (3, 4), mode="clip"), 7)
        self.assertEqual([c.tolist() for c in numerical.unravel_index([4, 11], (3, 4))], [[1, 2], [0, 3]])
        self.assertEqual(numerical.unravel_index(5, (3, 4), order="F"), (2, 1))
        self.assertEqual(numerical.correlate([1.0, 2.0, 3.0], [0.0, 1.0, 0.5]).tolist(), [3.5])
        self.assertEqual(numerical.convolve([1.0, 2.0, 3.0], [0.0, 1.0, 0.5]).tolist(), [0.0, 1.0, 2.5, 4.0, 1.5])
        self.assertEqual(numerical.correlate([1j], [1j]).tolist(), [1 + 0j])
        self.assertEqual([numerical.fft.next_fast_len(n) for n in (0, 7, 13, 97)], [0, 7, 14, 98])
        self.assertEqual(numerical.fft.next_fast_len(13, real=True), 15)
        self.assertEqual(numerical.bincount([0, 2, 2]).tolist(), [1, 0, 2])
        self.assertEqual(numerical.bincount([1], weights=[0.5], minlength=3).tolist(), [0.0, 0.5, 0.0])
        counts, edges = numerical.histogram([1.0, 2.0, 2.0, 4.0], bins=3)
        self.assertEqual((counts.tolist(), edges.tolist()), ([1, 2, 1], [1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(numerical.histogram([1.0, 2.0], bins=[0.0, 1.5, 3.0], weights=[2.0, 3.0])[0].tolist(),
                         [2.0, 3.0])
        self.assertEqual(numerical.histogram_bin_edges([0.0, 1.0], bins=2).tolist(), [0.0, 0.5, 1.0])

    def test_errors(self):
        cases = [
            (IndexError, lambda: numerical.trapezoid([1.0, 2.0], axis=1)),
            (ValueError, lambda: numerical.gradient([1.0])),
            (ValueError, lambda: numerical.gradient([1.0, 2.0], edge_order=3)),
            (ValueError, lambda: numerical.gradient([1.0, 2.0], [1.0])),
            (ValueError, lambda: numerical.gradient([1.0, 2.0], [[1.0, 2.0]])),
            (TypeError, lambda: numerical.gradient([1.0, 2.0], 1.0, 2.0)),
            (ValueError, lambda: numerical.ix_([[1]])),
            (ValueError, lambda: numerical.ravel_multi_index(([3], [0]), (3, 4))),
            (ValueError, lambda: numerical.ravel_multi_index(([1],), (3, 4))),
            (ValueError, lambda: numerical.ravel_multi_index(([1], [1]), (3, 4), mode="bounce")),
            (ValueError, lambda: numerical.ravel_multi_index(([1], [1]), (3, 4), order="K")),
            (TypeError, lambda: numerical.ravel_multi_index(([1.5], [1]), (3, 4))),
            (ValueError, lambda: numerical.unravel_index(12, (3, 4))),
            (TypeError, lambda: numerical.unravel_index([1.5], (3,))),
            (ValueError, lambda: numerical.correlate([1.0], [1.0], "middle")),
            (ValueError, lambda: numerical.correlate([], [1.0])),
            (ValueError, lambda: numerical.convolve([1.0], [])),
            (ValueError, lambda: numerical.correlate([[1.0]], [1.0])),
            (ValueError, lambda: numerical.fft.next_fast_len(-1)),
            (ValueError, lambda: numerical.bincount([-1])),
            (TypeError, lambda: numerical.bincount([1.5])),
            (ValueError, lambda: numerical.histogram([1.0], bins=0)),
            (ValueError, lambda: numerical.histogram([1.0], bins="best")),
            (TypeError, lambda: numerical.histogram([1.0], bins="auto", weights=[1.0])),
            (ValueError, lambda: numerical.histogram([1.0], bins=[2.0, 1.0])),
            (ValueError, lambda: numerical.histogram([1.0], range=(2.0, 1.0))),
            (ValueError, lambda: numerical.histogram([math.inf])),
            (ValueError, lambda: numerical.histogram([1.0], weights=[1.0, 2.0])),
            (TypeError, lambda: numerical.fft.next_fast_len(2.0)),
        ]
        for error, call in cases:
            with self.assertRaises(error):
                call()


def _tensor(x):
    if isinstance(x, np.ndarray):
        return numerical.asarray(x, "int64") if x.dtype.kind == "i" else numerical.asarray(x)
    return x


@unittest.skipIf(np is None, "NumPy is not installed")
class AgainstNumPy(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)

    def assertSame(self, ours, theirs, label, close=False):
        try:
            want = theirs()
        except (IndexError, TypeError, ValueError) as error:
            with self.assertRaises(ValueError if type(error).__name__ == "AxisError" else type(error), msg=label):
                ours()
            return
        got = ours()
        if isinstance(want, tuple):
            self.assertIsInstance(got, tuple, label)
            self.assertEqual(len(got), len(want), label)
            for g, w in zip(got, want):
                self.assertSame(lambda g=g: g, lambda w=w: w, label, close)
            return
        want = np.asarray(want)
        if want.dtype.kind in "iu":  # NumPy's indices are intp (int32 on a 32-bit Windows)
            want = want.astype(np.int64)
        if isinstance(got, (int, float, complex)) and not isinstance(got, bool):  # NumPy's scalar: a number here
            self.assertEqual(want.shape, (), label)
            got = np.asarray(got, want.dtype)
        got = np.asarray(got)
        self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype), label)
        if close:
            np.testing.assert_allclose(got, want, rtol=1e-5 if want.dtype in (np.float32, np.complex64) else 1e-13,
                                       atol=1e-5 if want.dtype in (np.float32, np.complex64) else 1e-12,
                                       err_msg=label)
            return
        nan = np.isnan(want) if want.dtype.kind in "fc" else np.zeros(want.shape, bool)
        self.assertTrue(np.array_equal(np.isnan(got) if got.dtype.kind in "fc" else nan, nan), label)
        self.assertEqual(np.where(nan, 0, got).tobytes(), np.where(nan, 0, want).tobytes(), label)

    def drawn(self, rng, kind, shape):
        if kind == "int64":
            return rng.integers(-5, 5, size=shape, dtype=np.int64)
        x = rng.normal(size=shape)
        return (x + 1j * rng.normal(size=shape)).astype(kind) if kind.startswith("complex") else x.astype(kind)

    def test_trapezoid_and_gradient(self):
        rng = np.random.default_rng(11)
        for kind in ("float64", "float32", "int64", "complex128"):
            for shape in ((7,), (3, 4), (2, 3, 5), (2,)):
                y = self.drawn(rng, kind, shape)
                t = _tensor(y)
                for axis in range(-1, len(shape)):
                    close = axis not in (-1, len(shape) - 1)  # see the module's docstring
                    for x in (None, np.sort(rng.normal(size=shape[axis])), np.sort(rng.normal(size=shape), axis=axis)):
                        self.assertSame(lambda: numerical.trapezoid(t, _tensor(x), axis=axis),
                                        lambda: np.trapezoid(y, x, axis=axis), f"trapezoid {kind} {shape} {axis}",
                                        close)
                    self.assertSame(lambda: numerical.trapezoid(t, dx=0.5, axis=axis),
                                    lambda: np.trapezoid(y, dx=0.5, axis=axis), f"trapezoid dx {kind} {shape}", close)
                for edge_order in (1, 2, 3):
                    for axis in (None, 0, -1, (0, -1)):
                        axes = tuple(range(len(shape))) if axis is None else (axis,) if isinstance(axis, int) else axis
                        points = tuple(np.cumsum(rng.random(shape[a]) + 0.1) for a in axes)
                        for spacing in ((), (0.5,), points, tuple(np.arange(shape[a]) * 2 for a in axes)):
                            self.assertSame(lambda: numerical.gradient(t, *map(_tensor, spacing), axis=axis,
                                                                       edge_order=edge_order),
                                            lambda: np.gradient(y, *spacing, axis=axis, edge_order=edge_order),
                                            f"gradient {kind} {shape} {axis} {edge_order} {len(spacing)}")

    def test_indices_and_correlations(self):
        rng = np.random.default_rng(12)
        for v, k in (([1, 2, 3], 0), ([1.5, 2.0], 2), ([[1, 2], [3, 4]], -1), ([], 1), ([1j, 2], -3)):
            self.assertSame(lambda: numerical.diagflat(v, k), lambda: np.diagflat(v, k), f"diagflat {v} {k}")
        for dimensions in ((2, 3), (4,), (), (0, 2), (2, 1, 3)):
            for dtype in (int, float):
                for sparse in (False, True):
                    self.assertSame(lambda: numerical.indices(dimensions, dtype, sparse),
                                    lambda: np.indices(dimensions, dtype, sparse), f"indices {dimensions}")
        for args in (([0, 1], [2, 4]), ([True, False, True], [3]), ([], [1, 2]), ([[1]],)):
            self.assertSame(lambda: numerical.ix_(*args), lambda: np.ix_(*args), f"ix_ {args}")
        for coordinates, dims, mode, order in ((([3, 6, 6], [4, 5, 1]), (7, 6), "raise", "C"),
                                               (([3, 6, 6], [4, 5, 1]), (7, 6), "raise", "F"),
                                               (([3, 7], [4, 5]), (7, 6), "raise", "C"),
                                               (([3, 7], [-1, 5]), (7, 6), ("clip", "wrap"), "C"),
                                               (([3, 7], [-1, 5]), (7, 6), "wrap", "F"), ((2, 3), (4, 5), "raise", "C"),
                                               (([1], [2], [3]), (2, 3, 4), "raise", "C")):
            self.assertSame(lambda: numerical.ravel_multi_index(coordinates, dims, mode, order),
                            lambda: np.ravel_multi_index(coordinates, dims, mode, order), f"ravel {coordinates}")
        for flat, shape, order in (([22, 41, 37], (7, 6), "C"), ([22, 41, 37], (7, 6), "F"), (42, (7, 6), "C"),
                                   (5, 6, "C"), ([[1, 2], [3, 4]], (2, 3), "C")):
            self.assertSame(lambda: numerical.unravel_index(flat, shape, order),
                            lambda: np.unravel_index(flat, shape, order), f"unravel {flat} {shape} {order}")
        for la in (1, 2, 3, 5, 8, 40):  # 40: lags in blocks of 16 where v lies within a, one by one at the ends
            for lv in (1, 2, 3, 5, 8):
                for kind in ("float64", "complex128", "int64", "float32"):
                    a, v = self.drawn(rng, kind, (la,)), self.drawn(rng, kind, (lv,))
                    for mode in ("valid", "same", "full"):
                        self.assertSame(lambda: numerical.correlate(_tensor(a), _tensor(v), mode),
                                        lambda: np.correlate(a, v, mode), f"correlate {la} {lv} {kind} {mode}",
                                        kind != "int64")
                        self.assertSame(lambda: numerical.convolve(_tensor(a), _tensor(v), mode),
                                        lambda: np.convolve(a, v, mode), f"convolve {la} {lv} {kind} {mode}",
                                        kind != "int64")

    def test_bincount_and_histogram(self):
        rng = np.random.default_rng(14)
        for x, options in (([0, 2, 2, 5], {}), ([0, 2], {"weights": [0.5, 1.5], "minlength": 4}), ([], {}),
                           ([], {"minlength": 3}), ([True, False, True], {}), ([-1], {}), ([[1]], {}),
                           ([1], {"minlength": -1}), ([1, 2], {"weights": [1.0]}), ([1], {"weights": [1j]}),
                           (np.arange(10) % 3, {"weights": rng.normal(size=10)}),
                           (np.array([3, 1]), {"weights": np.array([1, 2])})) + ((([1.5], {}),) if _NUMPY_2_5 else ()):
            # a float list: a TypeError from NumPy 2.5 on, a warning before
            self.assertSame(lambda: numerical.bincount(_tensor(x), **{k: _tensor(v) for k, v in options.items()}),
                            lambda: np.bincount(x, **options), f"bincount {x} {options}")
        for kind in ("float64", "float32", "int64"):
            for size in (0, 1, 7, 1000, 70000):
                a = rng.normal(size=size) * 3
                a = np.round(a).astype(np.int64) if kind == "int64" else a.astype(kind)
                w = rng.random(size)
                for bins in (10, 1, 3, "auto", "fd", "doane", "rice", "scott", "sqrt", "sturges", "stone",
                             np.array([-3.0, -1.0, 0.0, 0.5, 4.0]), [0, 1, 2], np.array([5.0, 1.0])):
                    if isinstance(bins, str) and (bins == "stone" and size > 5000 or bins == "auto" and not _NUMPY_2_3):
                        continue  # "auto" corrected by "sqrt" from NumPy 2.3 on
                    edges = not isinstance(bins, (int, str))
                    for limits in (None, (-1, 2), (0.0, 0.0), (2, 1)):
                        for weights in (None, w, w.astype(np.float32), w + 1j * w):
                            if weights is not None and edges and kind == "int64":
                                continue  # equal values: their weights summed in another order (see differences.md)
                            for density in (None, True):
                                self.assertSame(
                                    lambda: numerical.histogram(_tensor(a), _tensor(bins), limits, density,
                                                                _tensor(weights)),
                                    lambda: np.histogram(a, bins, limits, density, weights),
                                    f"histogram {kind} {size} {bins} {limits} {density}")
                    if isinstance(bins, str) and bins == "auto" and not _NUMPY_2_3:
                        continue
                    self.assertSame(lambda: numerical.histogram_bin_edges(_tensor(a), _tensor(bins)),
                                    lambda: np.histogram_bin_edges(a, bins), f"histogram_bin_edges {kind} {size}")

    def test_bincount_and_histogram_on_the_threads(self):
        # enough elements for their counts split over the threads (each part its own bins), and too many bins for that
        rng = np.random.default_rng(15)
        for size in (300000, 2000001):
            for top in (1, 7, 5000, 3 * size):
                x = rng.integers(0, top, size)
                self.assertSame(lambda: numerical.bincount(_tensor(x)), lambda: np.bincount(x), f"bincount {size} {top}")
            for kind in ("float64", "float32"):
                a = (rng.normal(size=size) * 2).astype(kind)
                a[::13] = np.nan
                for bins in (1, 10, 1000, size):
                    self.assertSame(lambda: numerical.histogram(_tensor(a), bins, (-3.0, 2.5)),
                                    lambda: np.histogram(a, bins, (-3.0, 2.5)), f"histogram {size} {kind} {bins}")

    @unittest.skipIf(scipy_fft is None, "SciPy is not installed")
    def test_next_fast_len(self):
        rng = np.random.default_rng(13)
        bound = (2 ** 64 - 1) // 11 + 1  # SciPy's largest target
        for target in list(range(0, 3000)) + [int(rng.integers(0, bound)) for _ in range(200)] + [bound]:
            for real in (False, True):
                self.assertEqual(numerical.fft.next_fast_len(target, real), scipy_fft.next_fast_len(target, real),
                                 f"{target} {real}")
        for target, error in ((bound + 1, ValueError), (2 ** 63, OverflowError)):
            with self.assertRaises(error):
                scipy_fft.next_fast_len(target)
            with self.assertRaises(error):
                numerical.fft.next_fast_len(target)


if __name__ == "__main__":
    unittest.main()
