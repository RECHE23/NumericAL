"""numerical.sparse.linalg's direct solvers and norms: the factors against their matrix and the solutions against the dense ones,
and beside scipy.sparse.linalg's where SciPy is installed."""

import inspect
import math
import unittest
import warnings

import numerical
import numerical.sparse as ns
import numerical.sparse.linalg as nsl

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy.sparse as ss
    import scipy.sparse.linalg as sl
except ImportError:  # pragma: no cover
    ss = None


def drawn(shape, seed=1, dtype="float64", percent=100):
    """Numbers in [-1, 1], about `percent` in a hundred not zero, the same on every machine."""
    state = seed * 7919 + 17
    values = []
    for _ in range(math.prod(shape)):
        state = (state * 1103515245 + 12345) % 2 ** 31
        value = state / 2 ** 30 - 1.0 if (state >> 8) % 100 < percent else 0.0
        values.append(complex(value, value / 3 - value ** 2) if dtype.startswith("complex") else value)
    return numerical.reshape(numerical.asarray(values, dtype=dtype), shape)


def matrix(n=30, dtype="float64", percent=12):
    """A square matrix with zeros on its diagonal, well conditioned."""
    a = drawn((n, n), n, dtype, percent)
    return a + 3 * numerical.roll(numerical.eye(n, dtype=dtype), 1, axis=1)


class Systems(unittest.TestCase):

    def assertClose(self, found, want, tolerance=1e-9):
        self.assertEqual(found.shape, want.shape)
        self.assertTrue(bool(numerical.allclose(found, want, rtol=tolerance, atol=tolerance)))

    def test_the_factorisation(self):
        for dtype, close in (("float64", 1e-12), ("complex128", 1e-12), ("float32", 1e-5), ("complex64", 1e-5)):
            for spec in (None, "COLAMD", "MMD_ATA", "MMD_AT_PLUS_A", "NATURAL"):
                a = matrix(dtype=dtype)
                lu = nsl.splu(ns.csc_array(a), permc_spec=spec, relax=1, panel_size=2)
                self.assertEqual((lu.shape, lu.L.format, lu.U.format, lu.L.dtype, lu.nnz), ((30, 30), "csc", "csc", dtype, lu.L.nnz + lu.U.nnz))
                self.assertEqual(sorted(lu.perm_r.tolist()), list(range(30)))
                if spec == "NATURAL":
                    self.assertEqual(lu.perm_c.tolist(), list(range(30)))
                rows, cols = numerical.argsort(lu.perm_r), numerical.argsort(lu.perm_c)
                self.assertClose((lu.L @ lu.U).toarray(), a[rows][:, cols], close)
                self.assertEqual((nsl.is_sptriangular(lu.L)[0], nsl.is_sptriangular(lu.U)[1]), (True, True))
                self.assertEqual(lu.L.diagonal().tolist(), [1.0] * 30)
                x = drawn((30, 2), 5, dtype)
                for trans, system in (("N", a), ("T", a.T), ("H", a.conj().T)):
                    self.assertClose(lu.solve(system @ x, trans), x, 1e3 * close)
                    self.assertClose(lu.solve(system @ x[:, 0], trans), x[:, 0], 1e3 * close)
        lu = nsl.splu(ns.csc_array([[1.0, 1.0], [2.0, 1.0]]), diag_pivot_thresh=0.1)
        self.assertEqual(lu.perm_r.tolist(), [0, 1])
        self.assertEqual(nsl.splu(ns.csc_array([[1.0, 1.0], [2.0, 1.0]]), options={"DiagPivotThresh": 0.1, "ColPerm": "NATURAL"}).perm_r.tolist(), [0, 1])
        self.assertClose(nsl.splu(ns.csc_array([[2, 0], [0, 4]])).solve([2, 4]), numerical.ones(2))
        self.assertClose(nsl.factorized(ns.csc_array(matrix()))(matrix() @ numerical.ones(30)), numerical.ones(30))

    def test_spsolve(self):
        for dtype in ("float64", "complex128"):
            a, x = matrix(dtype=dtype), drawn((30, 3), 5, dtype)
            for form in ("csr", "csc"):
                held = getattr(ns, f"{form}_array")(a)
                self.assertClose(nsl.spsolve(held, a @ x), x)
                self.assertClose(nsl.spsolve(held, a @ x[:, 0], permc_spec="NATURAL"), x[:, 0])
                self.assertClose(nsl.spsolve(held, (a @ x)[:, :1]), x[:, 0])
                found = nsl.spsolve(held, ns.coo_array(a @ x))
                self.assertEqual(found.format, form)
                self.assertClose(found.toarray(), x)
                self.assertClose(nsl.spsolve(held, ns.csc_array((a @ x)[:, :1])), x[:, 0])
        self.assertEqual(nsl.spsolve(ns.csr_array(matrix(dtype="float32")), numerical.ones(30, dtype="float32")).dtype, "float32")
        self.assertEqual(nsl.spsolve(ns.csr_array(matrix()), 1j * numerical.ones(30)).dtype, "complex128")
        for dense in (matrix(), ns.coo_array(matrix())):
            with self.assertWarnsRegex(ns.SparseEfficiencyWarning, "spsolve requires A be CSC or CSR") as warned:
                self.assertClose(nsl.spsolve(dense, matrix() @ numerical.ones(30)), numerical.ones(30))
            self.assertEqual(warned.filename, __file__)
        singular = ns.csc_array([[1.0, 0.0], [0.0, 0.0]])
        for b in ([1.0, 2.0], [[1.0, 2.0], [3.0, 4.0]]):
            with self.assertWarnsRegex(nsl.MatrixRankWarning, "Matrix is exactly singular"):
                self.assertTrue(bool(numerical.all(numerical.isnan(nsl.spsolve(singular, b)))))

    def test_triangular_systems(self):
        for dtype in ("float64", "complex128"):
            a = matrix(dtype=dtype) + 8 * numerical.eye(30)
            x = drawn((30, 2), 5, dtype)
            for lower, part in ((True, numerical.tril), (False, numerical.triu)):
                triangle = part(a)
                strict = triangle - numerical.diag(numerical.diagonal(triangle))
                for form in ("csr", "csc"):
                    make = getattr(ns, f"{form}_array")
                    self.assertClose(nsl.spsolve_triangular(make(triangle), triangle @ x, lower=lower), x)
                    self.assertClose(nsl.spsolve_triangular(make(a), triangle @ x[:, 0], lower=lower), x[:, 0])  # the other side is not read
                    unit = strict / 8 + numerical.eye(30)
                    self.assertClose(nsl.spsolve_triangular(make(strict / 8), unit @ x, lower=lower, unit_diagonal=True), x)
        with self.assertWarnsRegex(ns.SparseEfficiencyWarning, "Converting to CSC matrix"):
            self.assertClose(nsl.spsolve_triangular(numerical.eye(2), [1, 2]), numerical.asarray([1.0, 2.0]))
        with self.assertRaisesRegex(numerical.LinAlgError, "zero entry on diagonal"):
            nsl.spsolve_triangular(ns.csr_array([[1.0, 0.0], [1.0, 0.0]]), [1.0, 2.0])

    def test_refusals(self):
        a, wide = ns.csc_array(matrix(4)), ns.csc_array(numerical.ones((2, 3)))
        lu = nsl.splu(a)
        for call, kind, message in (
                (lambda: nsl.splu(wide), ValueError, "can only factor square matrices"), (lambda: nsl.factorized(wide), ValueError, "can only factor square"),
                (lambda: nsl.splu(a, permc_spec="x"), ValueError, "invalid value for 'ColPerm' parameter"),
                (lambda: nsl.splu(ns.csc_array((2, 2))), RuntimeError, "Factor is exactly singular"),
                (lambda: lu.solve([1.0]), ValueError, "b is of incompatible size"), (lambda: lu.solve(numerical.ones((4, 1, 1))), ValueError, "incompatible"),
                (lambda: lu.solve([1.0] * 4, "x"), ValueError, "trans must be N, T, or H"), (lambda: lu.solve([1j] * 4), TypeError, "Cannot cast array data"),
                (lambda: nsl.spsolve(wide, [1.0, 2.0]), ValueError, r"matrix must be square \(has shape \(2, 3\)\)"),
                (lambda: nsl.spsolve(a, [1.0]), ValueError, "matrix - rhs dimension mismatch"), (lambda: nsl.spsolve(a, 1.0), ValueError, "mismatch"),
                (lambda: nsl.spsolve(ns.csc_array((2, 2)), ns.csc_array([[1.0, 0.0], [0.0, 1.0]])), RuntimeError, "exactly singular"),
                (lambda: nsl.spsolve_triangular(wide, [1.0]), ValueError, "must be a square matrix"),
                (lambda: nsl.spsolve_triangular(a, 1.0), ValueError, "must have 1 or 2 dims"),
                (lambda: nsl.spsolve_triangular(a, [1.0]), ValueError, "size of the first dimension of b"),
                (lambda: nsl.inv(numerical.eye(2)), TypeError, "must be a sparse"), (lambda: nsl.inv(wide), ValueError, "must be square"),
                (lambda: nsl.matrix_power(wide, 2), TypeError, "not square"), (lambda: nsl.matrix_power(numerical.eye(2), 2), TypeError, "not sparse"),
                (lambda: nsl.matrix_power(a, -1), ValueError, "must be >= 0"), (lambda: nsl.matrix_power(a, 1.5), TypeError, "integer"),
                (lambda: nsl.norm(numerical.eye(2)), TypeError, "input is not sparse"), (lambda: nsl.norm(a, 5), ValueError, "Invalid norm order for matrices"),
                (lambda: nsl.norm(a, -2), NotImplementedError, "singular value"), (lambda: nsl.norm(a, "x", axis=0), ValueError, "order for vectors"),
                (lambda: nsl.norm(a, axis=3), ValueError, "Invalid axis 3"), (lambda: nsl.norm(a, axis=(0, 0)), ValueError, "Duplicate axes"),
                (lambda: nsl.norm(a, axis=(0, 1, 2)), ValueError, "Improper number"), (lambda: nsl.norm(a, axis=0.5), TypeError, "'axis' must be")):
            with self.assertRaisesRegex(kind, message):
                call()

    def test_the_other_functions(self):
        a = matrix(8, percent=30)
        for form in ("csr", "csc", "coo"):
            held = getattr(ns, f"{form}_array")(a)
            found = nsl.inv(held)
            self.assertClose(found.toarray() @ a, numerical.eye(8))
            self.assertEqual(found.format, "csr" if form == "coo" else form)
            for power in (0, 1, 2, 5):
                self.assertClose(nsl.matrix_power(held, power).toarray(), numerical.linalg.matrix_power(a, power), 1e-8)
            size = numerical.abs(a)
            self.assertClose(nsl.norm(held), numerical.linalg.norm(a))
            for order in (1, -1, math.inf, -math.inf, "fro"):
                self.assertClose(nsl.norm(held, order), numerical.linalg.norm(a, order))
            self.assertClose(nsl.norm(held, 1, axis=(1, 0)), numerical.max(numerical.sum(size, axis=1)))
            for axis in (0, 1, -1):
                for order in (None, 1, 2, 3, math.inf, -math.inf):
                    self.assertClose(nsl.norm(held, order, axis=axis), numerical.linalg.norm(a, order, axis=axis))
                self.assertEqual(nsl.norm(held, 0, axis=axis).tolist(), numerical.count_nonzero(a, axis=axis).tolist())
        self.assertClose(nsl.inv(ns.csr_array([[4.0]])).toarray(), numerical.asarray([[0.25]]))
        self.assertEqual(nsl.norm(ns.csr_array([3, 0, -4])).item(), 5.0)
        self.assertEqual((nsl.norm(ns.csr_array([3, 0, -4]), 0).item(), nsl.norm(ns.csr_array([3, 0, -4]), math.inf).item()), (2, 4.0))
        self.assertEqual((nsl.spbandwidth(ns.csr_array((3, 3))), nsl.spbandwidth([[0, 1], [0, 0]]), nsl.is_sptriangular([[1, 0], [1, 1]])),
                         ((0, 0), (0, 1), (True, False)))


class Incomplete(unittest.TestCase):

    def grid(self, side=20, dtype="float64"):
        line = ns.diags_array([[2.0], [-1.2], [-0.8]], offsets=[0, 1, -1], shape=(side, side))
        eye = ns.eye_array(side)
        return (ns.kron(line, eye) + ns.kron(eye, line)).tocsc().astype(dtype)

    def product(self, lu):
        """The matrix the factors are of: ``Prᵀ L U Pcᵀ``."""
        return (lu.L @ lu.U).toarray()[lu.perm_r][:, lu.perm_c]

    def test_nothing_left_out(self):
        for dtype, close in (("float64", 1e-12), ("float32", 1e-4), ("complex128", 1e-12), ("complex64", 1e-4)):
            for a in (self.grid(8, dtype), ns.csc_array(matrix(dtype=dtype))):
                for order in (None, "NATURAL"):
                    lu = nsl.spilu(a, drop_tol=0, drop_rule="basic", permc_spec=order)
                    self.assertTrue(bool(numerical.allclose(self.product(lu), a.toarray(), atol=close * float(numerical.max(numerical.abs(a.data))))))
                    self.assertEqual((lu.L.dtype, lu.nnz), (dtype, lu.L.nnz + lu.U.nnz))
                    b = drawn((a.shape[0], 2), 3, dtype)
                    for trans, m in (("N", a), ("T", a.T), ("H", a.conj().T)):
                        self.assertTrue(bool(numerical.allclose(m @ lu.solve(b, trans), b, atol=100 * close)))

    def test_what_is_left_out(self):
        a = self.grid()
        whole = nsl.splu(a).nnz
        stored = [nsl.spilu(a, drop_tol=tol).nnz for tol in (0, 1e-3, 1e-2, 1e-1)]
        self.assertEqual(stored, sorted(stored, reverse=True))
        self.assertLess(stored[2], 0.6 * whole)
        near = [float(numerical.max(numerical.abs(self.product(nsl.spilu(a, drop_tol=tol)) - a.toarray()))) for tol in (1e-1, 1e-2, 1e-4)]
        self.assertLess(near[2], near[1])
        self.assertLess(near[1], near[0])
        for fill in (1, 2, 3.5):
            for rule in (None, "area", "basic,secondary", ["basic", "area"], "BASIC, area,interp"):
                self.assertLessEqual(nsl.spilu(a, drop_tol=0, fill_factor=fill, drop_rule=rule).nnz, fill * a.nnz)
        for rule in ("column", "prows"):  # each column on its own, with its two diagonals
            lu = nsl.spilu(a, drop_tol=0, fill_factor=1, drop_rule=rule, permc_spec="NATURAL")
            counts = numerical.diff(lu.L.indptr) + numerical.diff(lu.U.indptr)
            self.assertTrue(bool(numerical.all(counts <= numerical.diff(a.indptr) + 2)))
        self.assertEqual(nsl.spilu(a, drop_tol=0.5, drop_rule="area").nnz, nsl.spilu(a, drop_tol=0).nnz)  # the tolerance is "basic"'s
        free = nsl.spilu(a, drop_tol=1e-6, drop_rule="basic", fill_factor=2).nnz
        self.assertLess(nsl.spilu(a, drop_tol=1e-6, drop_rule="basic,dynamic", fill_factor=2).nnz, free)
        self.assertLess(nsl.spilu(a, drop_tol=0, drop_rule="dynamic", fill_factor=2).nnz, free)
        self.assertEqual(nsl.spilu(a, options={"ILU_DropTol": 1e-1, "ILU_FillFactor": 3, "ILU_DropRule": "basic", "Equil": True}).nnz, nsl.spilu(a, 1e-1, 3, "basic").nnz)
        entries = nsl.spilu(a, drop_tol=1e-2).L.data
        self.assertGreaterEqual(float(numerical.min(numerical.abs(entries))), 1e-2)

    def test_a_preconditioner(self):
        a, seen = self.grid(40), []
        b = numerical.ones(a.shape[0])
        for options in (None, {"drop_tol": 1e-2}, {}):
            steps = []
            m = None if options is None else nsl.LinearOperator(a.shape, matvec=nsl.spilu(a, **options).solve)
            x, info = nsl.gmres(a, b, M=m, rtol=1e-8, callback=steps.append, callback_type="pr_norm")
            self.assertEqual(info, 0)
            self.assertTrue(bool(numerical.allclose(a @ x, b, atol=1e-5)))
            seen.append(len(steps))
        self.assertLess(seen[1], seen[0] // 3)
        self.assertLess(seen[2], seen[1])

    def test_a_pivot_lost_is_replaced(self):
        n = 60
        shift = numerical.asarray([[1.0 if (7 * j + 3) % n == i else 0.0 for j in range(n)] for i in range(n)])
        a = ns.csc_array(0.3 * shift + drawn((n, n), 5, percent=20))
        lu = nsl.spilu(a, fill_factor=1)  # none of its columns is singular, though its factors are cut to a few elements
        self.assertLessEqual(lu.nnz, a.nnz)
        self.assertTrue(bool(numerical.all(numerical.abs(lu.U.diagonal()) > 0)))
        self.assertTrue(bool(numerical.all(numerical.isfinite(lu.solve(numerical.ones(n))))))

    def test_pivots(self):
        a = ns.csc_array([[1.0, 2.0], [5.0, 1.0]])
        self.assertEqual([nsl.spilu(a, permc_spec="NATURAL", diag_pivot_thresh=part).perm_r.tolist() for part in (None, 0.5, 0.0)], [[0, 1], [1, 0], [0, 1]])
        self.assertEqual(nsl.spilu(ns.csc_array([[1.0, 0.0, 0.0], [5.0, 0.0, 2.0], [0.0, -1.0, 0.0]])).solve([1.0, 2.0, 3.0]).tolist(), [1.0, -3.0, -1.5])

    def test_refusals(self):
        a = ns.csc_array([[2.0, 0.0], [0.0, 2.0]])
        for call, kind, message in ((lambda: nsl.spilu(ns.csc_array([[1.0, 2.0]])), ValueError, "only factor square"), (lambda: nsl.spilu(a, drop_rule="foo"), ValueError, "ILU_DropRule"),
                                    (lambda: nsl.spilu(a, drop_rule=3), ValueError, "ILU_DropRule"), (lambda: nsl.spilu(a, drop_rule=[1]), ValueError, "ILU_DropRule"),
                                    (lambda: nsl.spilu(a, permc_spec="x"), ValueError, "ColPerm"), (lambda: nsl.spilu(a, drop_tol="x"), TypeError, ""), (lambda: nsl.spilu(a, drop_tol=-1), ValueError, "drop_tol"),
                                    (lambda: nsl.spilu(a, fill_factor=0), ValueError, "fill_factor must be greater than 0"), (lambda: nsl.spilu(a, fill_factor=math.nan), ValueError, "fill_factor"),
                                    (lambda: nsl.spilu(ns.csc_array([[1.0, 1.0], [1.0, 1.0]])), RuntimeError, "exactly singular"), (lambda: nsl.spilu(ns.csc_array((3, 3))), RuntimeError, "exactly singular")):
            with self.assertRaisesRegex(kind, message):
                call()
        with self.assertWarnsRegex(ns.SparseEfficiencyWarning, "spilu converted its input") as told:
            nsl.spilu(a.tocsr())
        self.assertEqual(told.filename, __file__)
        self.assertEqual((nsl.spilu(ns.csc_array((0, 0))).nnz, nsl.spilu(ns.csc_array([[3]])).solve([6]).tolist()), (0, [2.0]))
        lost = nsl.spilu(ns.csc_array([[math.nan, 1.0], [1.0, 1.0]]))
        self.assertTrue(math.isnan(float(lost.solve([1.0, 1.0])[0])))


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    QUESTIONS = ("l.spsolve(A, b)", "l.spsolve(A.tocsr(), B)", "l.spsolve(A, b[:, None])", "l.spsolve(A, s.csc_array(B))", "l.splu(A).solve(B, 'T')",
                 "l.factorized(A)(b)", "l.spsolve(Z, b[:2])", "l.spsolve(A, b * 1j)", "l.spsolve_triangular(s.tril(A + E, format='csr'), b)",
                 "l.spsolve_triangular(s.triu(A + E, format='csc'), B, lower=False)", "l.inv(A)", "l.matrix_power(A, 3)", "l.is_sptriangular(A)",
                 "l.spbandwidth(A)", "l.norm(A)", "l.norm(A, 1)", "l.norm(A, axis=1)", "l.norm(A, 3, axis=0)", "l.splu(A[:2])", "l.splu(Z)",
                 "l.spsolve(A, b[:2])", "l.splu(A).solve(b[:2])", "l.splu(A.tocsr()).solve(b)")

    def answer(self, question, module, solvers, read):
        a = matrix(7, percent=30)
        names = {"s": module, "l": solvers, "A": module.csc_array(read(a)), "Z": module.csc_array(read(numerical.asarray([[1.0, 0.0], [0.0, 0.0]]))),
                 "b": read(drawn((7,), 2)), "B": read(drawn((7, 2), 3)), "E": module.eye_array(7, format="csc")}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                found = eval(question, names)
            except Exception as refused:
                return "raised", next(kind for kind in (ValueError, RuntimeError, TypeError) if isinstance(refused, kind)), None
        told = [w.category.__name__ for w in caught]
        return getattr(found, "format", None), told, np.asarray(found.toarray() if hasattr(found, "toarray") else found)

    def test_the_same_answers(self):
        for question in self.QUESTIONS:
            with self.subTest(question=question):
                ours, theirs = self.answer(question, ns, nsl, numerical.asarray), self.answer(question, ss, sl, np.asarray)
                self.assertEqual(ours[:2], theirs[:2])
                if ours[2] is not None:
                    self.assertEqual(ours[2].shape, theirs[2].shape)
                    np.testing.assert_allclose(ours[2], theirs[2], rtol=1e-9, atol=1e-12)

    def test_scipy_s_matrices_are_taken(self):
        a = np.asarray(matrix())
        for theirs in (ss.csr_array(a), ss.csc_matrix(a)):
            np.testing.assert_allclose(np.asarray(nsl.spsolve(theirs, a @ np.ones(30))), np.ones(30))
            np.testing.assert_allclose(np.asarray(nsl.splu(ss.csc_array(theirs)).solve(a @ np.ones(30))), np.ones(30))

    def test_the_signatures(self):
        for name in ("splu", "spilu", "spsolve", "factorized", "spsolve_triangular", "inv", "matrix_power", "norm", "spbandwidth", "is_sptriangular"):
            self.assertEqual(str(inspect.signature(getattr(nsl, name))), str(inspect.signature(getattr(sl, name))), name)


if __name__ == "__main__":
    unittest.main()
