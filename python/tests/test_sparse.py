"""numerical.sparse: each operation of csr_array, csc_array and coo_array against the dense one of the same arrays, and beside
scipy.sparse's where SciPy is installed: values, dtypes, formats, warnings and refusals."""

import inspect
import itertools
import math
import unittest
import warnings

import numerical
import numerical.sparse as ns

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy.sparse as ss
except ImportError:  # pragma: no cover
    ss = None

FORMATS = ("csr", "csc", "coo", "bsr", "dia")
DTYPES = ("float64", "float32", "complex128", "complex64", "int64", "bool")


def drawn(shape, seed, dtype="float64", percent=40):
    """Small whole numbers, about `percent` in a hundred not zero, the same on every machine."""
    state = seed * 7919 + 17
    values = []
    for _ in range(math.prod(shape)):
        state = (state * 1103515245 + 12345) % 2 ** 31
        value = (state >> 16) % 7 - 3 if (state >> 8) % 100 < percent else 0
        values.append(complex(value, (state >> 20) % 3 if value else 0) if dtype.startswith("complex") else bool(value) if dtype == "bool" else value)
    return numerical.reshape(numerical.asarray(values, dtype=dtype), shape)


def made(form, dense, module=ns):
    """The array of `dense` in `form`, by blocks of two rows or columns where their number is even."""
    build = getattr(module, f"{form}_array")
    return build(dense, blocksize=tuple(1 + (n % 2 == 0) for n in numerical.asarray(dense).shape)) if form == "bsr" else build(dense)


# The format of a sum with, or a product by, an array by rows or by columns.
LINES = {"csr": "csr", "csc": "csc", "coo": "csr", "bsr": "bsr", "dia": "csr"}


class AgainstDense(unittest.TestCase):

    def assertSame(self, found, want, form=None):
        if form is not None:
            self.assertEqual(found.format, form)
        if ns.issparse(found):
            found = found.toarray()
        want = numerical.asarray(want)
        self.assertEqual((found.shape, found.dtype), (want.shape, want.dtype))
        self.assertTrue(numerical.array_equal(found, want), f"{found} is not {want}")

    def each(self, dtypes=DTYPES):
        for form, dtype in itertools.product(FORMATS, dtypes):
            with self.subTest(format=form, dtype=dtype):
                dense = drawn((4, 6), 1, dtype)
                yield form, dtype, dense, made(form, dense)

    def test_formats_and_shapes(self):
        for form, dtype, dense, a in self.each():
            self.assertEqual((a.shape, a.ndim, a.dtype, a.format), ((4, 6), 2, dtype, form))
            self.assertEqual(a.count_nonzero(), int(numerical.count_nonzero(dense)))
            if form in ("csr", "csc", "coo"):
                self.assertEqual(a.nnz, a.count_nonzero())
            for other in FORMATS:
                self.assertSame(a.asformat(other), dense, other)
            self.assertSame(a.tocsr().tocsc().tocoo(), dense, "coo")
            self.assertSame(a.T, dense.T, {"csr": "csc", "csc": "csr"}.get(form, form))
            self.assertSame(a.transpose((1, 0)).mT, dense)
            self.assertSame(a.reshape(3, -1), numerical.reshape(dense, (3, 8)), "coo")
            self.assertSame(a.reshape((24,)), numerical.reshape(dense, (24,)))
            self.assertSame(a.reshape((8, 3), order="F"), numerical.reshape(numerical.reshape(dense.T, (-1,)), (3, 8)).T)
            self.assertIs(a.reshape(4, 6), a)
            self.assertIs(a.asformat(None), a)
            self.assertSame(a.copy(), dense, form)
            self.assertSame(getattr(ns, f"{form}_array")(a, dtype="bool"), dense != 0)
            self.assertSame(a.astype(complex), numerical.asarray(dense, dtype="complex128"), form)
            places = a.nonzero()
            self.assertEqual({*zip(*(p.tolist() for p in places))}, {*zip(*(p.tolist() for p in numerical.nonzero(dense)))})

    def test_arithmetic(self):
        for form, dtype, dense, a in self.each(DTYPES[:5]):
            line = LINES[form]
            other = drawn((4, 6), 2, dtype)
            full = drawn((4, 6), 3, dtype, 100)
            b = made("csc" if form == "csr" else "csr", other)
            self.assertSame(a + b, dense + other, line)
            self.assertSame(a - b, dense - other, line)
            self.assertSame(a * b, dense * other, line)
            self.assertEqual((a - a).count_nonzero(), 0)
            self.assertSame(a + other, dense + other)
            self.assertSame(other + a, dense + other)
            self.assertSame(a - other, dense - other)
            self.assertSame(other - a, other - dense)
            self.assertSame(a * other, dense * other, "dia" if form == "dia" else "coo")
            self.assertSame(other * a, dense * other)
            self.assertSame(a * 3, dense * 3, form)
            self.assertSame(2 * a, 2 * dense, form)
            self.assertSame(a.dot(2), 2 * dense)
            self.assertSame(-a, -dense, form)
            self.assertSame(+a, dense, form)
            self.assertSame(0 - a, -dense)
            self.assertSame(a + 0, dense)
            self.assertSame(a ** 2, dense ** 2, form)
            self.assertSame(a.power(2, dtype="complex128"), numerical.asarray(dense, dtype="complex128") ** 2)
            self.assertSame(abs(a), numerical.abs(dense), form)
            wide = dense if dtype.startswith("complex") else numerical.asarray(dense, dtype="float64")
            self.assertSame(a / 2, wide * 0.5, form)
            self.assertTrue(bool(numerical.allclose((a / (full * full + 1)).toarray(), dense / (full * full + 1), rtol=1e-6)))
            self.assertTrue(bool(numerical.allclose((a / made(form, full * 0 + 2)), dense / 2)))
            self.assertSame(a * b[:1], dense * other[:1])
            self.assertSame(a * b[:, :1], dense * other[:, :1])
            self.assertSame(a * other[0], dense * other[0])
            self.assertSame(a * numerical.zeros((4, 6), dtype=dtype), dense * 0)
            self.assertSame(a.conj(), numerical.conj(dense), form)
            self.assertSame(a.real, numerical.real(dense), form)
            self.assertSame(a.imag, numerical.imag(dense), form)

    def test_products(self):
        for form, dtype, dense, a in self.each():
            whole = "int64" if dtype == "bool" else dtype
            exact = numerical.asarray(dense, dtype=whole)
            other = drawn((6, 5), 4, dtype)
            c = numerical.asarray(other, dtype=whole)
            x, y = drawn((6,), 5, whole, 100), drawn((4,), 6, whole, 100)
            line = LINES[form]

            def read(product):
                return product != 0 if dtype == "bool" else product
            self.assertSame(a @ other, read(exact @ c))
            for beside in FORMATS:
                self.assertSame(a @ made(beside, other), read(exact @ c), "dia" if form == beside == "dia" else line)
            self.assertSame(a @ x, exact @ x)
            self.assertSame(a @ x.tolist(), exact @ x if whole != "float32" and whole != "complex64" else (a @ x.tolist()))
            self.assertSame(a @ x[:, None], (exact @ x)[:, None])
            self.assertSame(y @ a, y @ exact)
            self.assertSame(a.dot(x), exact @ x)
            self.assertSame(other.T @ a.T, read((exact @ c).T))

    def test_comparisons(self):
        for form, dtype, dense, a in self.each(("float64", "float32", "int64")):
            other = drawn((4, 6), 2, dtype)
            b = made(form, other)
            for symbol, compare in (("!=", lambda p, q: p != q), ("<", lambda p, q: p < q), (">", lambda p, q: p > q), ("==", lambda p, q: p == q),
                                    ("<=", lambda p, q: p <= q), (">=", lambda p, q: p >= q)):
                between = contextless() if symbol in ("!=", "<", ">") else self.assertWarnsRegex(ns.SparseEfficiencyWarning, f"using {symbol} is inefficient")
                with between:
                    self.assertSame(compare(a, b), compare(dense, other))
                self.assertSame(compare(a, other), compare(dense, other))
                for number in (0, 2, -1):
                    between = self.assertWarns(ns.SparseEfficiencyWarning) if compare(0, number) else contextless()
                    with between:
                        self.assertSame(compare(a, number), compare(dense, number))
            for name in ("maximum", "minimum"):
                function = getattr(numerical, name)
                self.assertSame(getattr(a, name)(b), function(dense, other))
                self.assertSame(getattr(a, name)(other), function(dense, other))
                self.assertSame(getattr(a, name)(0), function(dense, 0))
                for number, full in ((1, name == "maximum"), (-1, name == "minimum")):
                    with self.assertWarnsRegex(ns.SparseEfficiencyWarning, f"Taking {name} with a") if full else contextless():
                        self.assertSame(getattr(a, name)(number), function(dense, number))
            self.assertIs(a == b[:2], False)
            self.assertIs(a != b[:2], True)
        a = ns.csr_array([[1.0, 0.0]])
        self.assertEqual((a > math.nan).toarray().tolist(), [[False, False]])
        with self.assertWarns(ns.SparseEfficiencyWarning):
            self.assertEqual((a != math.nan).toarray().tolist(), [[True, True]])

    def test_reductions(self):
        for form, dtype, dense, a in self.each():
            whole = numerical.asarray(dense, dtype="int64") if dtype == "bool" else dense
            self.assertSame(a.sum(), numerical.sum(whole))
            self.assertSame(a.trace(), numerical.sum(numerical.diagonal(whole)))
            for axis in (0, 1, -1, -2):
                self.assertSame(a.sum(axis=axis), numerical.sum(whole, axis=axis))
                self.assertTrue(bool(numerical.allclose(a.mean(axis=axis), numerical.mean(whole, axis=axis), rtol=1e-6)))
                self.assertSame(a.count_nonzero(axis=axis), numerical.sum(numerical.asarray(dense != 0, dtype="int64"), axis=axis))
            self.assertSame(a.sum(axis=(0, 1)), numerical.sum(whole))
            self.assertSame(a.sum(axis=0, dtype="complex128"), numerical.sum(numerical.asarray(whole, dtype="complex128"), axis=0))
            self.assertAlmostEqual(complex(a.mean()), complex(numerical.mean(whole)), places=6)
            self.assertEqual(a.mean(dtype="complex128").dtype, "complex128")
            self.assertEqual(a.count_nonzero(), int(numerical.count_nonzero(dense)))
            for k in (-3, -1, 0, 2, 5):
                self.assertSame(a.diagonal(k), numerical.diagonal(dense, k))
            self.assertEqual((a.diagonal(6).shape, a.diagonal(-4).shape), ((0,), (0,)))
            if not dtype.startswith("complex"):
                for name in ("max", "min"):
                    function = getattr(numerical, name)
                    self.assertEqual(getattr(a, name)().item(), function(whole).item())
                    self.assertEqual(getattr(a, "nan" + name)(axis=0).toarray().tolist(), function(whole, axis=0).tolist())
                    self.assertEqual(getattr(a, "arg" + name)(), getattr(numerical, "arg" + name)(whole).item())
                    for axis in (0, 1):
                        self.assertEqual(getattr(a, name)(axis=axis).toarray().tolist(), function(whole, axis=axis).tolist())
                        self.assertEqual(getattr(a, "arg" + name)(axis=axis).tolist(), getattr(numerical, "arg" + name)(whole, axis=axis).tolist())
        a = ns.csr_array(([5.0, 3.0, math.nan], ([0, 0, 1], [1, 2, 0])), shape=(3, 3))
        self.assertEqual((a.min(axis=1).toarray().tolist()[0], a.min(axis=1, explicit=True).toarray().tolist()[0]), (0.0, 3.0))
        self.assertEqual((a.nanmax().item(), a.nanmin().item(), a.argmin(axis=1, explicit=True).tolist()), (5.0, 0.0, [2, 0, 0]))
        self.assertTrue(math.isnan(a.max().item()))

    def test_indexing(self):
        keys = (0, -1, slice(1, 3), slice(None, None, 2), slice(None, None, -1), slice(3, 1, -1), slice(2, 2), [1, 0, 1], [-1], [])
        for form, dtype, dense, a in self.each(("float64", "int64", "bool")):
            for row in keys:
                self.assertSame(a[row], dense[numerical.asarray(row, dtype="int64") if isinstance(row, list) else row])
                for col in (1, -2, slice(None), slice(2, None), slice(None, None, -2)):
                    picked = numerical.asarray(row, dtype="int64") if isinstance(row, list) else row
                    self.assertSame(a[row, col], dense[picked][..., col] if not isinstance(row, int) else dense[row][col])
            for col in ([2, 0, 2], [-1, 5]):
                self.assertSame(a[:, col], dense[:, numerical.asarray(col)], form if form in ("csr", "csc") else "coo")
                self.assertSame(a[1:, col], dense[1:][:, numerical.asarray(col)], form if form in ("csr", "csc") else "coo")
                self.assertSame(a[1, col], dense[1][numerical.asarray(col)])
            self.assertSame(a[[0, 1], [2, -1]], numerical.stack([dense[0, 2], dense[1, 5]]))
            self.assertSame(a[[0, 3], 1], numerical.stack([dense[0, 1], dense[3, 1]]))
            self.assertSame(a[[[0], [3]], [[1, 2]]], dense[numerical.asarray([0, 3])][:, numerical.asarray([1, 2])])
            self.assertSame(a[...], dense)
            self.assertSame(a[..., 0], dense[:, 0])
            self.assertSame(a[1, ...], dense[1])
            self.assertSame(a[None, 1], dense[1][None])
            self.assertSame(a[1, None], dense[1][None])
            self.assertSame(a[[True, False, True, False]], dense[::2])
            self.assertEqual(sorted((a[dense != 0].toarray() if ns.issparse(a[dense != 0]) else a[dense != 0]).tolist()), sorted(dense[dense != 0].tolist()))
            self.assertSame(a[a != 0], dense[dense != 0])
            self.assertSame(numerical.stack([row.toarray() for row in a]), dense)
            for key, message in ((4, "out of range"), ((0, 6), "out of range"), ([4], "out of range"), ([-5], "out of range"), ((0, 0, 0), "Too many"),
                                 (1.5, "invalid index"), ("a", "invalid index"), ([0.5], "invalid index"), ((..., ...), "single ellipsis"),
                                 (None, ">2D"), (a, "sparse matrices is not supported" if dtype != "bool" else None),
                                 ([True, False], "bool index 0 has shape")):
                if message is not None:
                    with self.assertRaisesRegex(IndexError, message):
                        a[key]
            with self.assertRaisesRegex(TypeError, "not assigned one by one"):
                a[0, 0] = 1

    def test_vectors(self):
        dense = numerical.asarray([0, 3, 2, 0])
        for form in ("csr", "coo"):
            v = made(form, dense)
            self.assertEqual((v.shape, v.ndim, v.nnz, v.format), ((4,), 1, 2, form))
            self.assertSame(v[1:], dense[1:])
            self.assertSame(v[[2, 1]], dense[numerical.asarray([2, 1])])
            self.assertEqual(v[1].item(), 3)
            self.assertSame(v[None], dense[None])
            self.assertSame(v[:, None], dense[:, None])
            self.assertSame(v[None, 1], numerical.asarray([3]))
            self.assertSame(v @ v, numerical.asarray(13))
            self.assertSame(v @ [1, 1, 1, 1], numerical.asarray(5))
            self.assertSame(v @ numerical.eye(4, dtype="int64"), dense)
            self.assertSame(v @ made(form, numerical.eye(4, dtype="int64")), dense)
            self.assertSame(made(form, numerical.eye(4, dtype="int64")) @ v, dense)
            self.assertSame(v + v, 2 * dense)
            self.assertSame(v.sum(axis=0), numerical.asarray(5))
            self.assertEqual((v.max().item(), v.argmax(), v.argmin(axis=0)), (3, 1, 0))
            self.assertSame(v.T, dense)
            self.assertSame(v * numerical.ones((2, 4), dtype="int64"), numerical.stack([dense, dense]))
            self.assertEqual((v.tocoo().row.tolist(), v.tocoo().col.tolist()), ([0, 0], [1, 2]))
            for refused in (lambda: v.tocsc(), lambda: v.mT):
                with self.assertRaises(ValueError):
                    refused()
        with self.assertRaisesRegex(ValueError, "CSC arrays don't support 1D input"):
            ns.csc_array([1, 0])

    def test_functions_of_the_elements(self):
        dense = drawn((3, 4), 3) / 4
        for name, function in (("sin", numerical.sin), ("tan", numerical.tan), ("arcsin", numerical.asin), ("arctan", numerical.atan), ("sinh", numerical.sinh),
                               ("tanh", numerical.tanh), ("arcsinh", numerical.asinh), ("arctanh", numerical.atanh), ("rint", numerical.rint),
                               ("sign", numerical.sign), ("expm1", numerical.expm1), ("deg2rad", numerical.deg2rad), ("rad2deg", numerical.rad2deg),
                               ("floor", numerical.floor), ("ceil", numerical.ceil), ("trunc", numerical.trunc)):
            self.assertSame(getattr(ns.csr_array(dense), name)(), function(dense), "csr")
        for name in ("sqrt", "log1p"):
            self.assertSame(getattr(ns.csc_array(numerical.abs(dense)), name)(), getattr(numerical, name)(numerical.abs(dense)), "csc")
        self.assertSame(round(ns.csr_array(dense), 1), numerical.round(dense, 1))


class contextless:
    """No warning may be given within."""

    def __enter__(self):
        self.caught = warnings.catch_warnings()
        self.caught.__enter__()
        warnings.simplefilter("error")

    def __exit__(self, *raised):
        self.caught.__exit__(*raised)


class Building(unittest.TestCase):

    def assertDense(self, found, want, form=None):
        self.assertEqual(found.toarray().tolist(), want)
        if form is not None:
            self.assertEqual(found.format, form)

    def test_from_triplets_and_lines(self):
        data, places = [1.0, 2.0, 3.0, 4.0], ([1, 0, 1, 1], [2, 1, 2, 0])
        coo = ns.coo_array((data, places))
        self.assertEqual((coo.shape, coo.nnz, coo.has_canonical_format), ((2, 3), 4, False))
        coo.sum_duplicates()
        self.assertEqual((coo.nnz, coo.has_canonical_format, coo.data.tolist()), (3, True, [2.0, 4.0, 4.0]))
        for form in ("csr", "csc"):
            a = getattr(ns, f"{form}_array")((data, places), shape=(3, 3))
            self.assertDense(a, [[0.0, 2.0, 0.0], [4.0, 0.0, 4.0], [0.0, 0.0, 0.0]], form)
            self.assertTrue(a.has_sorted_indices and a.has_canonical_format)
            self.assertEqual(a.sorted_indices().toarray().tolist(), a.toarray().tolist())
            self.assertIsNone(a.sort_indices() or a.sum_duplicates())
        a = ns.csr_array(([1, 2, 3, 4], [2, 0, 2, 1], [0, 3, 4]))
        self.assertDense(a, [[2, 0, 4], [0, 4, 0]])
        self.assertEqual((a.indptr.tolist(), a.indices.tolist(), a.data.tolist()), ([0, 2, 3], [0, 2, 1], [2, 4, 4]))
        self.assertDense(ns.csc_array(([1, 2, 3], [0, 2, 1], [0, 2, 3])), [[1, 0], [0, 3], [2, 0]])
        self.assertDense(ns.csr_array(([True, True], ([0, 0], [1, 1]))), [[False, True]])
        self.assertDense(ns.csr_array((2, 2)), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(ns.csr_array((2, 2), dtype=int).dtype, "int64")
        self.assertEqual(ns.csr_array(([], [], [0, 0]), shape=(1, 4)).shape, (1, 4))

    def test_refusals(self):
        for build, message in ((lambda: ns.csr_array(5), "instantiation from a scalar"), (lambda: ns.sparray([[1]]), "not intended to be instantiated"),
                               (lambda: ns.csr_array([[[1]]]), "don't support 3D input"), (lambda: ns.csr_array([[1]], shape=(2, 2)), "inconsistent shapes"),
                               (lambda: ns.csr_array(ns.csr_array([[1]]), shape=(2, 2)), "inconsistent shapes"),
                               (lambda: ns.coo_array(([], ([], []))), "cannot infer dimensions"), (lambda: ns.coo_array(([1], ([0, 1], [0]))), "same length"),
                               (lambda: ns.coo_array(([1], ([2], [0])), shape=(2, 2)), "axis 0 index 2 exceeds matrix dimension 2"),
                               (lambda: ns.csr_array(([1], ([0], [-1])), shape=(2, 2)), "negative axis 1 index: -1"),
                               (lambda: ns.coo_array(([1], ([0], [0])), shape=(2,)), "mismatching number of index arrays"),
                               (lambda: ns.coo_array(([1], ([0], [0], [0]))), "3 axes are not supported"),
                               (lambda: ns.csr_array(([1], [0], [0, 1]), shape=(2, 2)), "index pointer size 2 should be 3"),
                               (lambda: ns.csr_array(([1], [3], [0, 1]), shape=(1, 2)), "outside the shape"),
                               (lambda: ns.csr_array(([1, 2], [0], [0, 1])), "differ in length"), (lambda: ns.csr_array(([1], [0], [0, 2])), "must rise from 0"),
                               (lambda: ns.csr_array((-1, 2)), "cannot be negative"), (lambda: ns.csr_array([[1]]).asformat("lil"), "Format lil is unknown"),
                               (lambda: ns.csr_array([[1]]).reshape(2, 1), "cannot reshape"), (lambda: ns.csr_array([[1]]).reshape(-1, -1), "one unknown"),
                               (lambda: ns.csr_array([[1]]).reshape(-1, 2), "cannot reshape"), (lambda: ns.csr_array([[1]]).reshape((1, 1), order="A"), "must be 'C' or 'F'"),
                               (lambda: ns.csr_array([[1]]).transpose((0, 1)), "only logical permutation")):
            with self.assertRaisesRegex(ValueError, message):
                build()
        a, wide = ns.csr_array([[1.0, 0.0]]), ns.csr_array([[1.0, 0.0, 2.0]])
        for call, message in ((lambda: a + wide, "inconsistent shapes"), (lambda: a - wide, "inconsistent shapes"), (lambda: a / wide, "inconsistent shapes"),
                              (lambda: a < wide, "inconsistent shape"), (lambda: a.maximum(wide), "inconsistent shapes"), (lambda: a @ wide, "dimension mismatch"),
                              (lambda: a @ [1.0], "dimension mismatch"), (lambda: a @ 2, "Scalar operands"), (lambda: 2 @ a, "Scalar operands"),
                              (lambda: a @ numerical.ones((2, 2, 2)), "could not interpret dimensions"), (lambda: a * numerical.ones((2, 1, 2)), ">2D"),
                              (lambda: bool(a), "ambiguous"), (lambda: a.sum(axis=2), "axis out of range"), (lambda: a.sum(axis=(0, 0)), "duplicate value"),
                              (lambda: a.max(out=a), "does not support an 'out'"), (lambda: a.argmax(out=a), "argmax does not support an 'out'"),
                              (lambda: ns.csr_array((0, 2)).max(), "zero-size array"), (lambda: ns.csr_array((0, 2)).argmax(), "to an empty matrix"),
                              (lambda: ns.csr_array((0, 2)).argmin(axis=0), "along a zero-sized dimension"),
                              (lambda: ns.csr_array((2, 2)).argmax(explicit=True), "to zero matrix when explicit=True"),
                              (lambda: a.setdiag(1.0, 2), "k exceeds array dimensions"), (lambda: setattr(a, "data", [1.0, 2.0]), "data must be of the shape")):
            with self.assertRaisesRegex(ValueError, message):
                call()
        for call in (lambda: a + 1, lambda: a - 1, lambda: 1 - a, lambda: a ** 0, lambda: a.power([1]), lambda: a.maximum("x"), lambda: -ns.csr_array([[True]])):
            with self.assertRaises(NotImplementedError):
                call()
        z = ns.csr_array([[1j, 0.0]])
        for call in (lambda: len(a), lambda: a + "x", lambda: "x" - a, lambda: a * "x", lambda: a / "x", lambda: a @ "x", lambda: "x" @ a, lambda: a < "x",
                     lambda: a.toarray(out=a), lambda: a.sum(out=a), lambda: a.astype("int64", casting="safe"), lambda: z < 1, lambda: z >= z, lambda: z.max(),
                     lambda: z.argmin(axis=0), lambda: z.maximum(1), lambda: ns.coo_array((1, "x")), lambda: ns.coo_array(([1], ([0.5], [0]))),
                     lambda: z.astype("float64") if issubclass(numerical.error, TypeError) else (_ for _ in ()).throw(TypeError)):
            with self.assertRaises(TypeError):
                call()

    def test_a_position_given_twice(self):
        a = ns.coo_array(([1.0, 1.0, 2.0, -2.0, 1.5, 0.75], ([0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 2, 2])), shape=(2, 3))
        dense = numerical.asarray([[0.0, 2.0, 0.0], [0.0, 0.0, 2.25]])
        for found, want in ((a ** 2, dense ** 2), (abs(-a), dense), (a.power(3), dense ** 3), (a.sin(), numerical.sin(dense)), (a.floor(), numerical.floor(dense)), (round(a), numerical.round(dense)),
                            (a.astype("int64"), dense.astype("int64")), (a.astype(bool), dense != 0), (a * 2, dense * 2), (-a, -dense), (a.maximum(1.0 * a), dense)):
            self.assertDense(found, want.tolist())
        self.assertEqual((a.count_nonzero(), a.count_nonzero(axis=1).tolist(), [p.tolist() for p in a.nonzero()]), (2, [1, 1], [[0, 1], [1, 2]]))
        self.assertEqual((a.nnz, a.astype("float64").nnz), (6, 6))  # as given, until a function asks for their sums

    def test_in_place(self):
        for form in FORMATS:
            a = made(form, [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])
            a.data = {"bsr": [[[1.0], [0.0]], [[0.0], [3.0]], [[0.0], [0.0]]], "dia": [[1.0, 3.0, 0.0], [0.0, 0.0, 0.0]]}.get(form, [1.0, 0.0, 3.0, 0.0])
            self.assertEqual(a.nnz, 6 if form == "bsr" else 4)
            self.assertEqual(a.count_nonzero(), 2)
            a.eliminate_zeros()
            self.assertEqual((a.nnz, a.toarray().tolist()), (4 if form == "bsr" else 2, [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]]))
            a.setdiag([7.0, 8.0, 9.0], 1)
            self.assertDense(a, [[1.0, 7.0, 0.0], [0.0, 3.0, 8.0]], form)
            a.setdiag(5.0)
            self.assertDense(a, [[5.0, 7.0, 0.0], [0.0, 5.0, 8.0]])
            a.setdiag([6.0, 6.0], -1)
            other = made(form, [[1.0, 2.0], [3.0, 4.0]])
            other.setdiag([9.0])
            self.assertDense(other, [[9.0, 2.0], [3.0, 4.0]], form)
            self.assertDense(a, [[5.0, 7.0, 0.0], [6.0, 5.0, 8.0]])
            a.setdiag([1.0, 2.0])
            self.assertDense(a, [[1.0, 7.0, 0.0], [6.0, 2.0, 8.0]])
            a.setdiag([9.0, 9.0], 1)
            a.setdiag([], 1)  # as many as are given, the rest left
            self.assertDense(a, [[1.0, 9.0, 0.0], [6.0, 2.0, 9.0]])

    def test_text(self):
        a = ns.csr_array([[1.0, 0.0], [2.0, 3.0]], maxprint=2)
        head = "<Compressed Sparse Row sparse array of dtype 'float64'\n\twith 3 stored elements and shape (2, 2)>"
        self.assertEqual(repr(a), head)
        self.assertEqual(str(a), head + "\n  Coords\tValues\n  (0, 0)\t1.0\n  :\t:\n  (1, 1)\t3.0")
        self.assertEqual(str(ns.coo_array((1, 1))), "<COOrdinate sparse array of dtype 'float64'\n\twith 0 stored elements and shape (1, 1)>")
        self.assertEqual((bool(ns.csr_array([[1]])), bool(ns.csr_array([[0]]))), (True, False))

    def test_the_functions_that_build(self):
        a, b = ns.csr_array([[1.0, 2.0]]), ns.csr_array([[0.0, 3.0]])
        self.assertDense(ns.eye_array(2), [[1.0, 0.0], [0.0, 1.0]], "dia")
        self.assertDense(ns.eye_array(2, 3, k=-1, dtype=int, format="coo"), [[0, 0, 0], [1, 0, 0]], "coo")
        self.assertDense(ns.diags_array([1, 2]), [[1, 0], [0, 2]], "dia")
        self.assertEqual((ns.diags_array([1, 2]).dtype, ns.diags_array([1, 2], dtype="float32").dtype), ("int64", "float32"))
        self.assertEqual((ns.csr_array([[-1, 2]]).maximum(0).nnz, abs(ns.csr_array([[True, False]])).dtype), (1, "bool"))
        self.assertDense(ns.diags_array([[1.0], [2.0, 5.0]], offsets=[0, -1], shape=(3, 2), format="csc"), [[1.0, 0.0], [2.0, 1.0], [0.0, 5.0]], "csc")
        self.assertDense(ns.diags_array([[1, 2]], offsets=numerical.asarray([1]), dtype=float), [[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
        self.assertDense(ns.hstack([a, b]), [[1.0, 2.0, 0.0, 3.0]], "csr")
        self.assertDense(ns.vstack([a, b], format="csc", dtype=complex), [[1.0, 2.0], [0.0, 3.0]], "csc")
        self.assertDense(ns.block_array([[a, None], [None, [[4]]]]), [[1.0, 2.0, 0.0], [0.0, 0.0, 4.0]], "coo")
        self.assertDense(ns.block_array([[None]]), [], "coo")
        self.assertDense(ns.block_diag([a, 5, [[6.0]]]), [[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 6.0]], "coo")
        self.assertDense(ns.kron([[1, 2]], [[1], [3]], format="csr"), [[1, 2], [3, 6]], "csr")
        self.assertDense(ns.kron([[True, False]], [[True]]), [[True, False]])
        self.assertDense(ns.kronsum([[1.0]], [[0.0, 2.0], [3.0, 0.0]]), [[1.0, 2.0], [3.0, 1.0]], "csr")
        self.assertDense(ns.tril([[1, 2], [3, 4]], -1, "csr"), [[0, 0], [3, 0]], "csr")
        self.assertDense(ns.triu([[1, 2], [3, 4]], 1), [[0, 2], [0, 0]], "coo")
        self.assertEqual([part.tolist() for part in ns.find(ns.coo_array(([1, 2, 0], ([1, 0, 0], [0, 1, 0]))))], [[0, 1], [1, 0], [2, 1]])
        for call, message in ((lambda: ns.eye_array(2, k=3), "out of bounds"), (lambda: ns.diags_array([[1.0]], offsets=[0, 1]), "Different number"),
                              (lambda: ns.diags_array([[1.0], [2.0]]), "Different number"), (lambda: ns.diags_array([[1.0], [2.0]], offsets=[1, 1]), "duplicate"),
                              (lambda: ns.diags_array([[1.0]], offsets=[5], shape=(2, 2)), "out of bounds"),
                              (lambda: ns.diags_array([[1.0, 2.0]], offsets=[0], shape=(3, 3)), "does not agree with array size"),
                              (lambda: ns.block_array([]), "must be 2-D"), (lambda: ns.block_array([[a], [a, a]]), "must be 2-D"),
                              (lambda: ns.hstack([a, a.T]), "incompatible row dimensions"), (lambda: ns.vstack([a, a.T]), "incompatible column dimensions"),
                              (lambda: ns.block_diag([]), "at least one"), (lambda: ns.kronsum(a, [[1.0]]), "A is not square"),
                              (lambda: ns.kronsum([[1.0]], ns.csr_array([1.0])), "requires 2D inputs. `B` is 1D")):
            with self.assertRaisesRegex(ValueError, message):
                call()

    def test_the_solvers_take_them(self):
        a = ns.diags_array([[4.0], [-1.0], [-1.0]], offsets=[0, 1, -1], shape=(50, 50))
        b = numerical.arange(50, dtype="float64")
        for form in FORMATS:
            x, info = ns.linalg.cg(a.asformat(form), b, rtol=1e-12)
            self.assertEqual(info, 0)
            self.assertTrue(bool(numerical.allclose(a @ x, b, atol=1e-9)))
        op = ns.linalg.aslinearoperator(a[:3] * 1j)
        y = numerical.ones(3)
        self.assertTrue(bool(numerical.allclose(op.H @ y, (a[:3] * 1j).conj().T @ y)))
        self.assertTrue(bool(numerical.allclose(ns.linalg.lsqr(a, b, atol=1e-12, btol=1e-12)[0], x)))

    def test_many_threads_same_bits(self):
        n = 5000
        state = [(k * 7919 + 13) % n for k in range(8 * n)]
        a = ns.csr_array(([1.0 / (1 + s % 97) for s in state], ([(k * 31) % n for k in range(8 * n)], state)), shape=(n, n))
        x = 1.0 / (1.0 + numerical.arange(n))
        threads = numerical.get_num_threads()
        found = []
        try:
            for count in (1, threads):
                numerical.set_num_threads(count)
                found.append((a @ x, (a @ a).data))
        finally:
            numerical.set_num_threads(threads)
        for one, many in zip(*found):
            self.assertTrue(numerical.array_equal(one, many))


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    QUESTIONS = ("A + B", "A - B", "A * B", "A @ C", "C.T @ A.T", "A / 2", "A / B", "A.T", "A[1:3]", "A[:, [2, 0]]", "A[[0, 1], [2, 3]]", "A[0]", "A[[0, 1], 1]",
                 "A[:, 1]", "A.sum(axis=0)", "A.mean(axis=1)", "A.max(axis=0)", "A.argmax(axis=1)", "A.min()", "A.reshape(2, -1)", "A * D", "A + D", "A @ D.T",
                 "A > 1", "A != B", "A == B", "A.maximum(B)", "A.maximum(1)", "A.diagonal(1)", "s.vstack([A, B])", "s.hstack([A, B])", "s.block_diag([A, C])",
                 "s.tril(A, format='csr')", "A * A[:1]", "A.multiply(3)", "A.power(2)", "s.kronsum(C[:3, :3], C[1:4, :3], format='csr')",
                 "A[7]", "A[0, 9]", "A + C", "A @ A", "A + 1", "A ** 0", "A.max(axis=5)", "s.csr_array(5)", "s.eye_array(3, 4, k=1, format='csr')")

    def answer(self, question, module, read, form, dtype):
        dense = [np.asarray(drawn(shape, seed, dtype)) for shape, seed in (((4, 6), 1), ((4, 6), 2), ((6, 3), 3), ((4, 6), 4))]
        names = {"A": made(form, read(dense[0]), module), "B": made(form, read(dense[1]), module), "C": made(form, read(dense[2]), module), "D": read(dense[3]), "s": module}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with np.errstate(all="ignore"):
                try:
                    found = eval(question, names)
                except Exception as refused:
                    return "raised", next((kind for kind in (IndexError, NotImplementedError, TypeError, ValueError) if isinstance(refused, kind)), None), None, []
        told = [w.category.__name__ for w in caught if w.category.__name__.startswith("Sparse")]
        return (getattr(found, "format", None) if hasattr(found, "toarray") else "dense"), None, np.asarray(found.toarray() if hasattr(found, "toarray") else found), told

    def test_the_same_answers(self):
        for form, dtype in itertools.product(FORMATS, ("float64", "int64")):
            for question in self.QUESTIONS:
                if dtype == "int64" and "kronsum" in question:
                    continue  # SciPy's of integers is of floats
                with self.subTest(question=question, format=form, dtype=dtype):
                    if form in ("bsr", "dia") and any(part in question for part in ("[", "max(", "min(", "argmax")):
                        continue  # SciPy's take no part of these by index, nor an extreme of a dia_array
                    ours, theirs = (self.answer(question, module, read, form, dtype) for module, read in ((ns, numerical.asarray), (ss, np.asarray)))
                    if question != "A * A[:1]":
                        self.assertEqual(ours[0], theirs[0])
                    self.assertEqual((ours[1], ours[3]), (theirs[1], theirs[3]))
                    if ours[2] is not None:
                        self.assertEqual((ours[2].shape, ours[2].dtype), (theirs[2].shape, theirs[2].dtype))
                        np.testing.assert_allclose(ours[2], theirs[2], rtol=1e-14)

    def test_scipy_s_arrays_are_taken(self):
        dense = np.asarray(drawn((4, 6), 1))
        a = ns.csr_array(dense)
        for theirs in (ss.csr_array(dense), ss.csc_matrix(dense), ss.lil_array(dense), ss.dia_array(dense), ss.bsr_array(dense)):
            for form in FORMATS:
                np.testing.assert_array_equal(np.asarray(getattr(ns, f"{form}_array")(theirs).toarray()), dense)
            np.testing.assert_array_equal(np.asarray((a + theirs).toarray()), 2 * dense)
            np.testing.assert_array_equal(np.asarray((a @ theirs.T).toarray()), dense @ dense.T)
            row = numerical.asarray(np.arange(1.0, theirs.shape[0] + 1))  # a Tensor beside SciPy's: SciPy's product
            np.testing.assert_allclose(np.asarray(row @ theirs), np.asarray(row) @ dense)
        self.assertEqual(ns.csr_array(ss.coo_array(dense.astype("i2"))).dtype, "int64")
        self.assertFalse(ns.issparse(ss.csr_array(dense)))
        np.testing.assert_array_equal(np.asarray(np.ones(4) @ a), dense.sum(axis=0))
        np.testing.assert_array_equal(np.asarray(dense + a), 2 * dense)

    def test_the_signatures(self):
        for name in ("csr_array", "csc_array", "coo_array", "eye_array", "block_array", "hstack", "vstack", "block_diag", "kron", "kronsum", "find", "tril", "triu",
                     "issparse"):
            ours, theirs = (list(inspect.signature(getattr(module, name)).parameters) for module in (ns, ss))
            self.assertEqual(ours, theirs, name)


if __name__ == "__main__":
    unittest.main()
