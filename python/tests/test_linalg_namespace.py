"""numerical.linalg against numpy.linalg: the same names, the root's functions, and cross and outer as
numpy.linalg's (3-vectors along one axis, vectors) where the root's take numpy.cross's and numpy.outer's arguments,
every bit of the products as NumPy's (zeros' signs, infinities), and the decompositions' results named as NumPy 2's
(and the unique results'), which pickle. Deterministic; the NumPy comparisons skipped without NumPy."""
import pickle
import unittest
import warnings

import numerical

try:
    import numpy as np
except ImportError:
    np = None

_NUMPY_2_5 = np is not None and tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 5)


class WithoutNumPy(unittest.TestCase):
    def test_names(self):
        for name in numerical.linalg.__all__:
            if name not in ("cross", "outer", "diagonal", "trace"):  # the root's take NumPy's root's operands
                self.assertIs(getattr(numerical.linalg, name), getattr(numerical, name), name)
        self.assertIs(numerical.linalg.LinAlgError, numerical.LinAlgError)

    def test_cross_and_outer(self):
        self.assertEqual(numerical.linalg.cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).tolist(), [0.0, 0.0, 1.0])
        self.assertEqual(numerical.linalg.outer([1.0, 2.0], [3.0]).tolist(), [[3.0], [6.0]])
        self.assertEqual(numerical.cross([[1.0], [0.0], [0.0]], [[0.0, 1.0, 0.0]], axisa=0).tolist(),
                         [[0.0, 0.0, 1.0]])
        self.assertEqual(numerical.outer([[1.0, 2.0]], [[3.0], [4.0]]).tolist(), [[3.0, 4.0], [6.0, 8.0]])
        cases = [
            (ValueError, lambda: numerical.linalg.cross([1.0, 2.0], [3.0, 4.0])),
            (ValueError, lambda: numerical.linalg.cross([1.0, 2.0, 3.0], 1.0)),
            (TypeError, lambda: numerical.linalg.cross([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], axis=(0,))),
            (ValueError, lambda: numerical.linalg.outer([[1.0]], [1.0])),
            (ValueError, lambda: numerical.cross([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0])),
            (ValueError, lambda: numerical.cross([1.0, 2.0], [1.0, 2.0, 3.0])),
            (ValueError, lambda: numerical.cross(1.0, [1.0, 2.0, 3.0])),
            (ValueError, lambda: numerical.cross([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], axisc=1)),
            (TypeError, lambda: numerical.outer([1.0], [1.0], out=numerical.zeros((1, 1)))),
        ]
        for error, call in cases:
            with self.assertRaises(error):
                call()

    def test_named_results(self):
        symmetric = [[2.0, 1.0], [1.0, 3.0]]
        general = [[1.0, 2.0], [3.0, 4.0]]
        named = [
            (numerical.slogdet(general), "SlogdetResult", ("sign", "logabsdet")),
            (numerical.eig(general), "EigResult", ("eigenvalues", "eigenvectors")),
            (numerical.eig(general, numerical.eye(2)), "EigResult", ("eigenvalues", "eigenvectors")),
            (numerical.eigh(symmetric), "EighResult", ("eigenvalues", "eigenvectors")),
            (numerical.eigh(symmetric, b=numerical.eye(2)), "EighResult", ("eigenvalues", "eigenvectors")),
            (numerical.eigh(symmetric, b=numerical.eye(2), type=2), "EighResult", ("eigenvalues", "eigenvectors")),
            (numerical.eigh(symmetric, subset_by_index=[0, 0]), "EighResult", ("eigenvalues", "eigenvectors")),
            (numerical.svd(general), "SVDResult", ("U", "S", "Vh")),
            (numerical.svd(symmetric, hermitian=True), "SVDResult", ("U", "S", "Vh")),
            (numerical.qr(general), "QRResult", ("Q", "R")),
            (numerical.qr(general, mode="complete"), "QRResult", ("Q", "R")),
            (numerical.unique_counts([2.0, 1.0, 2.0]), "UniqueCountsResult", ("values", "counts")),
            (numerical.unique_inverse([2.0, 1.0, 2.0]), "UniqueInverseResult", ("values", "inverse_indices")),
            (numerical.unique_all([2.0, 1.0, 2.0]), "UniqueAllResult", ("values", "indices", "inverse_indices",
                                                                           "counts")),
        ]
        for result, name, fields in named:
            self.assertIsInstance(result, tuple)
            self.assertEqual((type(result).__name__, result._fields), (name, fields))
            self.assertTrue(repr(result).startswith(name + "("), repr(result))
            for field, part in zip(fields, result):
                self.assertIs(getattr(result, field), part)
            again = pickle.loads(pickle.dumps(result))
            self.assertIs(type(again), type(result))
            self.assertEqual([part.tolist() for part in again], [part.tolist() for part in result], name)
        self.assertEqual(numerical.slogdet(general).logabsdet.tolist(), numerical.slogdet(general)[1].tolist())
        # SciPy's other shapes keep a plain tuple: no NumPy name fits them
        for result in (numerical.eig(general, left=True), numerical.eig(general, left=True, right=False),
                       numerical.qr(general, pivoting=True), numerical.qr(general, mode="r", pivoting=True)):
            self.assertIs(type(result), tuple)
        self.assertFalse(hasattr(numerical, "EigResult"))  # no name joins the root that NumPy's has not

    def test_tensor_operands(self):
        """One or two Tensors of one dtype go straight to the native solver: the answer of the same operands as lists,
        int64 still read as float64, two dtypes still promoted, and a failure still a LinAlgError."""
        a, b = [[4.0, 1.0], [2.0, 3.0]], [[1.0], [2.0]]
        calls = [(numerical.inv, (a,)), (numerical.det, (a,)), (numerical.expm, (a,)), (numerical.solve, (a, b)),
                 (numerical.solve_triangular, (a, b)), (numerical.eigvals, (a,))]
        for call, operands in calls:
            for dtype in ("float64", "complex128"):  # lists read as these dtypes
                tensors = [numerical.asarray(operand, dtype) for operand in operands]
                plain, listed = call(*tensors), call(*[tensor.tolist() for tensor in tensors])
                self.assertEqual((plain.dtype, plain.tolist()), (listed.dtype, listed.tolist()), (call, dtype))
            for dtype, kept in (("float32", ("float32", "complex64")), ("complex64", ("complex64",))):
                self.assertIn(call(*[numerical.asarray(operand, dtype) for operand in operands]).dtype, kept, call)
            integers = [numerical.asarray([[4, 1], [2, 3]], "int64")] + [numerical.asarray(b, "int64")][:len(operands) - 1]
            widened = call(*integers)
            self.assertEqual((widened.dtype, widened.tolist()), (call(*operands).dtype, call(*operands).tolist()), call)
        mixed = numerical.solve(numerical.asarray(a, "float32"), numerical.asarray(b, "complex64"))
        self.assertEqual(mixed.dtype, "complex64")
        mixed = numerical.solve(numerical.asarray(a, "float32"), numerical.asarray(b, "float64"))
        self.assertEqual(mixed.dtype, "float64")
        singular = numerical.asarray([[1.0, 2.0], [2.0, 4.0]])
        for call, operands in ((numerical.inv, (singular,)), (numerical.solve, (singular, numerical.asarray(b)))):
            with self.assertRaises(numerical.LinAlgError):
                call(*operands)
        with self.assertRaises(numerical.LinAlgError):
            numerical.expm(numerical.asarray([[float("nan")]]))


@unittest.skipIf(np is None, "NumPy is not installed")
class AgainstNumPy(unittest.TestCase):
    def test_names(self):
        self.assertEqual(sorted(numerical.linalg.__all__), sorted(np.linalg.__all__))

    def test_named_results_as_numpys(self):
        general = np.array([[1.0, 2.0], [3.0, 4.0]])
        symmetric = general + general.T
        for name, a in (("slogdet", general), ("eig", general), ("eigh", symmetric), ("svd", general),
                        ("qr", general)):
            want, got = getattr(np.linalg, name)(a), getattr(numerical.linalg, name)(numerical.asarray(a))
            self.assertEqual((type(got).__name__, got._fields), (type(want).__name__, want._fields), name)
        for name in ("unique_counts", "unique_inverse", "unique_all"):
            want, got = getattr(np, name)(general), getattr(numerical, name)(numerical.asarray(general))
            self.assertEqual((type(got).__name__, got._fields), (type(want).__name__, want._fields), name)

    def test_cross_and_outer_bits(self):
        rng = np.random.default_rng(4)

        def drawn(shape, kind):
            if kind == "int64":
                return rng.integers(-5, 5, size=shape, dtype=np.int64)
            x = rng.normal(size=shape)
            x[rng.random(shape) < 0.15] = 0.0
            x[rng.random(shape) < 0.1] = -0.0
            x[rng.random(shape) < 0.05] = np.inf
            if kind == "complex128":
                return x + 1j * rng.normal(size=shape)
            return x.astype(kind)

        def outcome(call):
            try:
                return call()
            except (IndexError, TypeError, ValueError) as error:
                return ValueError if type(error).__name__ == "AxisError" else type(error)

        shapes = ((3,), (2,), (4, 3), (4, 2), (3, 4), (2, 4), (5, 1, 3), (1, 6, 2), (3, 3), (2, 2), (4,), (), (2, 3, 2))
        arguments = ({}, {"axis": 0}, {"axisa": 0}, {"axisb": 0, "axisc": 0}, {"axisc": -2}, {"axis": 1},
                     {"axisa": -2, "axisb": 0, "axisc": 1})
        with warnings.catch_warnings(), np.errstate(all="ignore"):  # NumPy warns of its infinities times zeros
            warnings.simplefilter("ignore", DeprecationWarning)
            for kind in ("float64", "float32", "complex128", "int64"):
                for first in shapes:
                    for second in shapes:
                        if not _NUMPY_2_5 and 2 in (first[-1:] + second[-1:] + first[:1] + second[:1]):
                            continue  # 2-vectors: NumPy before 2.5 crossed them (deprecated), 2.5 refuses them
                        x, y = drawn(first, kind), drawn(second, kind)
                        t, u = (numerical.asarray(v, "int64" if kind == "int64" else None) for v in (x, y))
                        pairs = [(lambda kw=kw: numerical.cross(t, u, **kw), lambda kw=kw: np.cross(x, y, **kw),
                                  f"cross {kw}") for kw in arguments]
                        if _NUMPY_2_5 or (first and second):  # a rank 0: IndexError before NumPy 2.5
                            pairs.append((lambda: numerical.linalg.cross(t, u), lambda: np.linalg.cross(x, y),
                                          "linalg.cross"))
                        pairs += [(lambda: numerical.outer(t, u), lambda: np.outer(x, y), "outer"),
                                  (lambda: numerical.linalg.outer(t, u), lambda: np.linalg.outer(x, y), "linalg.outer")]
                        for ours, theirs, name in pairs:
                            label = f"{name} {kind} {first} {second}"
                            want, got = outcome(theirs), outcome(ours)
                            if isinstance(want, type):
                                self.assertTrue(isinstance(got, type) and issubclass(got, want), label)
                                continue
                            got = np.asarray(got)
                            self.assertEqual((got.dtype, got.shape, got.tobytes()),
                                             (want.dtype, want.shape, want.tobytes()), label)


if __name__ == "__main__":
    unittest.main()
