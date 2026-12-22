"""numerical.sparse.linalg: the operators against the products of their matrices and the solvers against the direct
solution, and beside scipy.sparse.linalg's where SciPy is installed: the same iterates, codes, printed lines, warnings and
refusals."""

import contextlib
import inspect
import io
import math
import re
import unittest
import warnings

import numerical
import numerical.sparse.linalg as ns

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy
    import scipy.sparse
    import scipy.sparse.linalg as sl
except ImportError:  # pragma: no cover
    sl = None

RECENT = sl is not None and tuple(map(int, scipy.__version__.split(".")[:2])) >= (1, 18)
SQUARE = ("cg", "bicg", "bicgstab", "cgs", "gmres", "lgmres", "gcrotmk", "minres", "qmr", "tfqmr")


def drawn(shape, seed=1, dtype="float64"):
    """A matrix or vector of numbers in [-1, 1] by a small linear congruential generator, the same everywhere."""
    state = seed * 7919 + 17
    values = []
    for _ in range(math.prod(shape) * 2):
        state = (state * 1103515245 + 12345) % 2 ** 31
        values.append(state / 2 ** 30 - 1.0)
    half = len(values) // 2
    if dtype.startswith("complex"):
        values = [complex(a, b) for a, b in zip(values[:half], values[half:])]
    return numerical.reshape(numerical.asarray(values[:half], dtype=dtype), shape)


def system(name, n=20, dtype="float64"):
    """A matrix `name` solves, well conditioned, and a right-hand side."""
    a = drawn((n, n), n, dtype) / math.sqrt(n)
    if name == "cg":
        a = a @ a.conj().T + numerical.eye(n)
    elif name == "minres":
        a = a + a.conj().T + numerical.diag(numerical.asarray([3.0 if k % 2 else -3.0 for k in range(n)]))
    else:
        a = a + 3 * numerical.eye(n)
    return numerical.asarray(a, dtype=dtype), drawn((n,), n + 1, dtype)


class Solvers(unittest.TestCase):

    def assertSolves(self, a, x, b, tolerance):
        self.assertLessEqual(float(numerical.linalg.norm(b - a @ x)), tolerance * float(numerical.linalg.norm(b)))

    def test_every_solver_every_dtype(self):
        for name in SQUARE:
            for dtype, rtol in (("float64", 1e-10), ("complex128", 1e-10), ("float32", 1e-4), ("complex64", 1e-4)):
                with self.subTest(name=name, dtype=dtype):
                    a, b = system(name, dtype=dtype)
                    seen = []
                    options = {"callback_type": "x"} if name == "gmres" else {}
                    x, info = getattr(ns, name)(a, b, rtol=rtol, callback=seen.append, **options)
                    self.assertEqual((info, x.dtype, x.shape), (0, dtype, b.shape))
                    self.assertSolves(a, x, b, 20 * rtol)
                    self.assertEqual(seen[-1].shape, b.shape)
                    # from the solution, no more to do; from elsewhere, as a column and as an array-like
                    again, info = getattr(ns, name)(a, b, x, rtol=30 * rtol)
                    self.assertEqual(info, 0)
                    self.assertTrue(bool(numerical.allclose(again, x, rtol=60 * rtol, atol=60 * rtol)))
                    other, info = getattr(ns, name)(a.tolist(), b[:, None], numerical.ones((20, 1)), rtol=rtol)
                    self.assertEqual((info, other.shape), (0, b.shape))

    def test_preconditioners(self):
        for name in SQUARE:
            a, b = system(name)
            inverse = numerical.linalg.inv(a)
            if name == "minres":
                inverse = numerical.linalg.inv(a @ a + numerical.eye(20)) + 0.1 * numerical.eye(20)
            counts = []
            for m in (None, inverse):
                seen = []
                options = {"callback_type": "pr_norm"} if name == "gmres" else {}
                options |= {} if m is None else {"M1": m} if name == "qmr" else {"M": m}
                x, info = getattr(ns, name)(a, b, rtol=1e-9, callback=seen.append, **options)
                self.assertEqual(info, 0, name)
                self.assertSolves(a, x, b, 1e-7)
                counts.append(len(seen))
            if name != "minres":
                self.assertLessEqual(counts[1], min(counts[0], 3), name)
            if name != "qmr":
                self.assertEqual(getattr(ns, name)(a, b, "Mb", M=inverse, rtol=1e-6)[1], 0)
                with self.assertRaisesRegex(ValueError, "x0 must be a vector or 'Mb', not 'b'"):
                    getattr(ns, name)(a, b, "b")

    def test_a_matrix_s_own_preconditioners(self):
        a, b = system("bicg")
        inverse = numerical.linalg.inv(a)
        calls = []

        class Preconditioned:
            shape = a.shape
            dtype = a.dtype

            def matvec(self, x):
                return a @ x

            def rmatvec(self, x):
                return a.T @ x

            def psolve(self, x, side=None):
                calls.append(side)
                return x if side == "right" else inverse @ x

            def rpsolve(self, x, side=None):
                calls.append(side)
                return x if side == "right" else inverse.T @ x

        for name, sides in (("bicg", {None}), ("qmr", {"left", "right"})):
            calls.clear()
            x, info = getattr(ns, name)(Preconditioned(), b, rtol=1e-10, maxiter=4)
            self.assertEqual((info, set(calls)), (0, sides))
            self.assertSolves(a, x, b, 1e-9)

    def test_the_limits(self):
        for name in SQUARE:
            a, b = system(name, 40)
            options = {"restart": 2} if name == "gmres" else {"inner_m": 2, "outer_k": 0} if name == "lgmres" else \
                {"m": 2, "k": 0} if name == "gcrotmk" else {}
            self.assertEqual(getattr(ns, name)(a, b, rtol=1e-14, maxiter=2, **options)[1], 2, name)
            x, info = getattr(ns, name)(a, b, maxiter=0)
            self.assertEqual((x.tolist(), info), ([0.0] * 40, 0), name)
            x, info = getattr(ns, name)(a, 0 * b)
            self.assertEqual((x.tolist(), info), ([0.0] * 40, 0), name)
            self.assertEqual(getattr(ns, name)(a, [1] * 40)[0].dtype, "float64")
            if name != "minres":
                if name != "tfqmr":  # which iterates once first
                    self.assertEqual(getattr(ns, name)(a, b, atol=100.0, rtol=0.0)[0].tolist(), [0.0] * 40, name)
                for atol in (None, -1.0, "legacy"):
                    with self.assertRaisesRegex(ValueError, f"'scipy.sparse.linalg.{name}' called with invalid `atol`"):
                        getattr(ns, name)(a, b, atol=atol)
            for matrix, right, guess, message in ((a[:3], b, None, "expected square matrix"), (a, b[:3], None, "and b .* are incompatible"),
                                                  (a, b, b[:3], "and x0 .* are incompatible"),
                                                  (numerical.ones((2, 3, 3)), b, None, "3-dimensional `A` is unsupported")):
                with self.assertRaisesRegex(ValueError, message):
                    getattr(ns, name)(matrix, right, guess)
            with self.assertRaisesRegex(ValueError, "matrix and preconditioner have different shapes"):
                getattr(ns, name)(a, b, M=numerical.eye(3)) if name != "qmr" else ns.cg(a, b, M=numerical.eye(3))

    def test_breakdowns(self):
        zero, b = numerical.zeros((3, 3)), numerical.asarray([1.0, 2.0, 3.0])
        swap = numerical.asarray([[0.0, 1.0], [1.0, 0.0]])
        for name, info in (("bicg", -11), ("bicgstab", -11), ("cgs", -11), ("qmr", -14), ("tfqmr", -1), ("lgmres", 5), ("gcrotmk", 5)):
            self.assertEqual(getattr(ns, name)(zero, b, maxiter=5)[1], info, name)
        self.assertTrue(bool(numerical.all(numerical.isnan(ns.cg(zero, b, maxiter=3)[0]))))
        self.assertEqual(ns.gmres(zero, b, maxiter=3)[1], 3)
        self.assertEqual(ns.bicg(swap, [1.0, 0.0])[1], -11)
        x, info = ns.cg(numerical.eye(3), b, rtol=0.0)  # a residual of exactly zero
        self.assertEqual((x.tolist(), info), (b.tolist(), 0))
        for name in ("lgmres", "gcrotmk"):
            with self.assertRaisesRegex(ValueError, "RHS must contain only finite numbers"):
                getattr(ns, name)(numerical.eye(3), [1.0, math.inf, 0.0])
        with self.assertRaisesRegex(RuntimeError, r"Preconditioner returned a zero vector; \|v\| ~ 4, \|M v\| = 0"):
            ns.lgmres(numerical.eye(3), b, M=zero)
        with self.assertRaisesRegex(ValueError, "Invalid value for 'truncate': 'z'"):
            ns.gcrotmk(numerical.eye(3), b, truncate="z")

    def test_gmres_s_callbacks_and_restarts(self):
        a, b = system("gmres", 30)
        cycles, inner = [], []
        self.assertEqual(ns.gmres(a, b, rtol=1e-9, restart=4, callback=cycles.append, callback_type="x")[1], 0)
        self.assertEqual(ns.gmres(a, b, rtol=1e-9, restart=4, callback=inner.append, callback_type="pr_norm")[1], 0)
        self.assertEqual(len(cycles), -(-len(inner) // 4))
        self.assertTrue(all(isinstance(norm, float) for norm in inner))
        self.assertLess(inner[-1], 1e-8)
        with self.assertWarnsRegex(DeprecationWarning, "called without specifying `callback_type`") as warned:
            legacy = []
            self.assertEqual(ns.gmres(a, b, rtol=1e-9, maxiter=6, callback=legacy.append)[1], 6)
        self.assertEqual((len(legacy), warned.filename), (6, __file__))
        self.assertEqual(ns.gmres(a, b, rtol=0.9, maxiter=1, callback=legacy.append, callback_type="legacy")[1], 0)
        with self.assertRaisesRegex(ValueError, "Unknown callback_type: 'y'"):
            ns.gmres(a, b, callback_type="y")

    def test_what_is_kept_between_systems(self):
        a, b = system("gmres", 40)
        a = a + numerical.diag(numerical.linspace(-2.5, 30.0, 40))
        for name, kept, small in (("lgmres", "outer_v", {"inner_m": 6, "outer_k": 3}), ("gcrotmk", "CU", {"m": 6, "k": 4})):
            for more in ({}, {"store_outer_Av": False} if name == "lgmres" else {"discard_C": True},
                         {"prepend_outer_v": True} if name == "lgmres" else {"truncate": "smallest"}):
                counts, keep = [], []
                for right in (b, b + 1e-3 * drawn((40,), 5)):
                    seen = []
                    x, info = getattr(ns, name)(a, right, rtol=1e-8, callback=seen.append, **{kept: keep}, **small, **more)
                    self.assertEqual(info, 0)
                    self.assertSolves(a, x, right, 2e-8)
                    counts.append(len(seen))
                self.assertLessEqual(counts[1], counts[0] - (name == "gcrotmk"), (name, more))
                self.assertEqual(all(pair[1 if name == "lgmres" else 0] is None for pair in keep), "store_outer_Av" in more or "discard_C" in more)
        dependent = [(None, b), (None, 2 * b)]  # one direction twice
        self.assertEqual(ns.gcrotmk(a, b, CU=dependent, m=6, k=4)[1], 0)

    def test_minres(self):
        a, b = system("minres")
        shifted = a - 0.5 * numerical.eye(20)
        x, info = ns.minres(a, b, shift=0.5, rtol=1e-10)
        self.assertEqual(info, 0)
        self.assertSolves(shifted, x, b, 1e-8)
        x, info = ns.minres(a, b + 1j * b[::-1], rtol=1e-10)  # a real matrix, a complex right-hand side
        self.assertEqual((info, x.dtype), (0, "complex128"))
        self.assertSolves(a, x, b + 1j * b[::-1], 1e-8)
        x, info = ns.minres(numerical.diag(numerical.asarray([1.0, 2.0, 0.0])), [1.0, 1.0, 0.0], rtol=1e-8)  # singular
        self.assertTrue(info == 0 and bool(numerical.allclose(x, [1.0, 0.5, 0.0])))
        skew = numerical.asarray([[1.0, 2.0], [0.0, 1.0]])
        for matrix, options, message in ((a, {"M": -numerical.eye(20)}, "indefinite preconditioner"),
                                         (skew, {"check": True}, "non-symmetric matrix"),
                                         (numerical.eye(2), {"M": skew, "check": True}, "non-symmetric preconditioner"),
                                         (numerical.asarray([[0.0, 1.0], [1.0, 0.0]]), {"M": numerical.diag(numerical.asarray([1.0, -0.5]))},
                                          "non-symmetric matrix")):
            with self.assertRaisesRegex(ValueError, message):
                ns.minres(matrix, b[:matrix.shape[0]] if matrix is not skew else [1.0, 3.0], **options)
        self.assertEqual(ns.minres(a, b, check=True, M=numerical.eye(20))[1], 0)

    def test_least_squares(self):
        for dtype in ("float64", "complex128"):
            for shape in ((30, 8), (8, 30), (9, 9)):
                a, b = drawn(shape, 3, dtype), drawn((shape[0],), 4, dtype)
                want = numerical.linalg.lstsq(a, b)[0]
                for solve in (ns.lsqr, ns.lsmr):
                    limit = {"iter_lim": 200} if solve is ns.lsqr else {"maxiter": 200}
                    found = solve(a, b, atol=1e-13, btol=1e-13, conlim=0, **limit)
                    self.assertTrue(bool(numerical.allclose(found[0], want, rtol=1e-6, atol=1e-6)), (dtype, shape))
                    self.assertIn(found[1], (1, 2, 4, 5))
                    residual = float(numerical.linalg.norm(b - a @ found[0]))
                    self.assertAlmostEqual(found[3], residual, places=6)
                    self.assertAlmostEqual(found[8 if solve is ns.lsqr else 7], float(numerical.linalg.norm(found[0])), places=5)
                    damped = solve(a, b, damp=0.7, atol=1e-13, btol=1e-13, **limit)[0]
                    normal = a.conj().T @ a + 0.49 * numerical.eye(shape[1])
                    self.assertTrue(bool(numerical.allclose(damped, numerical.solve(normal, a.conj().T @ b), atol=1e-8)))
        a, b = drawn((30, 8), 3), drawn((30,), 4)
        variance = ns.lsqr(a, b, atol=0, btol=0, conlim=0, iter_lim=8, calc_var=True)[9]
        self.assertTrue(bool(numerical.allclose(variance, numerical.diagonal(numerical.linalg.inv(a.T @ a)), rtol=1e-6)))
        for solve, limit in ((ns.lsqr, "iter_lim"), (ns.lsmr, "maxiter")):
            self.assertEqual(solve(a, b, **{limit: 2})[1:3], (7, 2))
            self.assertEqual(solve(a, b, conlim=1.5)[1], 3)
            self.assertEqual((solve(a, 0 * b)[0].tolist(), solve(a, 0 * b)[1]), ([0.0] * 8, 0))
            self.assertEqual(solve([[2.0]], 3.0)[0].tolist(), [1.5])
            self.assertTrue(bool(numerical.allclose(solve(a, b[:, None], x0=numerical.ones(8))[0], solve(a, b)[0], atol=1e-4)))
            with self.assertRaisesRegex(ValueError, "3-dimensional `A` is unsupported"):
                solve(numerical.ones((2, 3, 3)), b)
        self.assertEqual(ns.lsmr(a, 0 * b, x0=numerical.ones(8))[0].tolist(), [0.0] * 8)


class Operators(unittest.TestCase):

    def assertClose(self, found, want):
        self.assertEqual(found.shape, want.shape)
        self.assertTrue(bool(numerical.allclose(found, want)))

    def test_products(self):
        a = drawn((3, 4), 1, "complex128")
        q = drawn((3, 3), 2)
        v, w = drawn((4,), 3), drawn((3,), 4)
        x, y = drawn((4, 2), 5), drawn((3, 5), 6)
        functions = ns.LinearOperator((3, 4), matvec=lambda u: a @ u, rmatvec=lambda u: a.conj().T @ u, dtype=complex)
        whole = ns.LinearOperator((3, 4), matvec=lambda u: a @ u, rmatvec=lambda u: a.conj().T @ u, matmat=lambda u: a @ u,
                                  rmatmat=lambda u: a.conj().T @ u, dtype="D")
        for op in (ns.aslinearoperator(a), functions, whole, functions.H.H, whole.T.T):
            for vector, matrix, turned, turned_matrix in ((v, x, w, y),):
                for found in (op @ vector, op * vector, op(vector), op.dot(vector), op.matvec(vector)):
                    self.assertClose(found, a @ v)
                self.assertClose(op @ matrix, a @ x)
                self.assertClose(op.H @ turned, a.conj().T @ w)
                self.assertClose(op.rmatvec(turned), a.conj().T @ w)
                self.assertClose(op.H @ turned_matrix, a.conj().T @ y)
                self.assertClose(op.rmatmat(turned_matrix), a.conj().T @ y)
                self.assertClose(op.T @ turned, a.T @ w)
                self.assertClose(op.T @ turned_matrix, a.T @ y)
                self.assertClose(op.T.rmatvec(vector), a.conj() @ v)
                self.assertClose(op.T.rmatmat(matrix), a.conj() @ x)
                self.assertClose(turned @ op, w @ a)
                self.assertClose(turned_matrix.T @ op, y.T @ a)
        self.assertEqual((functions.H.dtype, functions.H.shape), ("complex128", (4, 3)))
        g = drawn((3, 3), 7)
        p, f = ns.aslinearoperator(q), ns.LinearOperator((3, 3), matvec=lambda u: g @ u, rmatvec=lambda u: g.T @ u)
        for op, matrix in ((2 * p, 2 * q), (p * 2j, 2j * q), (3 * (2j * p), 6j * q), (p / 4, q / 4), (-p, -q), (p + f, q + g), (p - 3 * f, q - 3 * g),
                           (p @ f, q @ g), (p * f, q @ g), (p ** 3, q @ q @ q), (p ** 0, numerical.eye(3)),
                           (numerical.asarray(2.0) * p, 2 * q), (p * numerical.asarray(2.0), 2 * q)):
            self.assertClose(op @ w, matrix @ w)
            self.assertClose(op @ y, matrix @ y)
            self.assertClose(op.H @ w, matrix.conj().T @ w)
            self.assertClose(op.rmatvec(w), matrix.conj().T @ w)
            self.assertClose(op.rmatmat(y), matrix.conj().T @ y)
            self.assertClose(op.T @ y, matrix.T @ y)
        self.assertEqual((3 * (2 * p)).args[1], 6)

    def test_stacks(self):
        stack, one = drawn((2, 3, 3), 1), drawn((3, 3), 2)
        v, y = drawn((3,), 3), drawn((3, 4), 4)
        op = ns.aslinearoperator(stack)
        self.assertClose(op @ v, stack @ v)
        self.assertClose(op.H @ v, numerical.swapaxes(stack, -1, -2) @ v)
        self.assertClose(op @ y, stack @ y)
        self.assertClose(op.matvec(y.T[:2]), numerical.stack([stack[k] @ y.T[k] for k in range(2)]))
        self.assertClose((op @ ns.aslinearoperator(one)) @ y, stack @ one @ y)
        self.assertClose((op + ns.aslinearoperator(one)).H @ y, numerical.swapaxes(stack + one, -1, -2) @ y)
        self.assertClose(ns.aslinearoperator(one).matvec(stack), stack @ one.T)
        self.assertClose(y.T @ op, y.T @ stack)

    def test_subclasses(self):
        a = drawn((3, 2), 1)
        v, w = drawn((2,), 2), drawn((3,), 3)

        class ByMatrices(ns.LinearOperator):
            def __init__(self):
                super().__init__("float64", (3, 2))

            def _matmat(self, x):
                return a @ x

            def _rmatmat(self, x):
                return a.T @ x

        class ByVectors(ns.LinearOperator):
            def __init__(self):
                super().__init__(None, (3, 2))
                self._init_dtype()

            def _matvec(self, x):
                return (a @ x).tolist()

            def _adjoint(self):
                return ns.aslinearoperator(a.T)

        class Forward(ns.LinearOperator):
            def _matvec(self, x):
                return a @ x

        for op in (ByMatrices(), ByVectors()):
            self.assertEqual((op.dtype, op.ndim), ("float64", 2))
            self.assertClose(op @ v, a @ v)
            self.assertClose(op.H @ w, a.T @ w)
            self.assertClose(op.rmatvec(w), a.T @ w)
            self.assertClose(op @ numerical.eye(2), a)
            self.assertClose(op.rmatmat(numerical.eye(3)), a.T)
        for product in (lambda: Forward("float64", (3, 2)).rmatvec(w), lambda: Forward("float64", (3, 2)).H @ w,
                        lambda: ns.LinearOperator((3, 2), matvec=lambda x: a @ x).H @ w,
                        lambda: ns.LinearOperator((3, 2), matvec=lambda x: a @ x).rmatmat(a),
                        lambda: ns.LinearOperator((3, 2), matvec=None, dtype=float) @ v):
            with self.assertRaises(NotImplementedError):
                product()
        with self.assertWarnsRegex(RuntimeWarning, "should implement at least one of _matvec and _matmat"):
            type("Empty", (ns.LinearOperator,), {})("float64", (2, 2))

    def test_the_dtypes(self):
        for dtype, want in ((None, "int64"), ("d", "float64"), ("<f4", "float32"), ("i", "int64"), (float, "float64"), ("complex64", "complex64")):
            self.assertEqual(ns.LinearOperator((2, 2), matvec=lambda x: x, dtype=dtype).dtype, want)
        self.assertEqual(ns.LinearOperator((2, 2), matvec=lambda x: 2.5 * x).dtype, "float64")

        def refused(x):
            raise RuntimeError
        self.assertEqual(ns.LinearOperator((2, 2), matvec=refused).dtype, "int64")
        with self.assertRaises(TypeError):
            ns.LinearOperator((2, 2), matvec=lambda x: x, dtype="z")
        self.assertEqual(repr(ns.aslinearoperator([1.0, 2.0])), "<1x2 MatrixLinearOperator with dtype=float64>")

        class Untyped(ns.LinearOperator):
            def _matvec(self, x):
                return x
        self.assertEqual(repr(Untyped(None, (2, 2))), "<2x2 Untyped with unspecified dtype>")

    def test_the_refusals(self):
        op, wide = ns.aslinearoperator(drawn((3, 3), 1)), ns.aslinearoperator(drawn((3, 4), 1))
        two = numerical.ones(2)
        for call, message in ((lambda: ns.LinearOperator((3,), matvec=None), r"invalid shape \(3,\) \(must be at least 2-d\)"),
                              (lambda: ns.LinearOperator(3, matvec=None), r"invalid shape 3 \(must be at least 2-d\)"),
                              (lambda: ns.LinearOperator((3, 1.5), matvec=None), "invalid shape"),
                              (lambda: ns.LinearOperator((3, -1), matvec=None), "invalid shape"),
                              (lambda: op @ two, "Dimension mismatch: array input"), (lambda: two @ op, "Dimension mismatch: `x` must have"),
                              (lambda: op.matvec(two), r"Dimension mismatch: `x` must have a shape ending in `\(3,\)`"),
                              (lambda: op.matvec(1.0), "Dimension mismatch"), (lambda: op.matmat(two), "Expected at least 2-d"),
                              (lambda: op.matmat(numerical.ones((2, 2))), "Dimension mismatch"),
                              (lambda: wide.rmatmat(numerical.ones((4, 2))), "Dimension mismatch"),
                              (lambda: op @ 2, "Scalar operands are not allowed"), (lambda: 2 @ op, "Scalar operands are not allowed"),
                              (lambda: op / two, "Can only divide a linear operator by a scalar"), (lambda: op + wide, "cannot add"),
                              (lambda: wide @ op, "cannot multiply"), (lambda: wide ** 2, "square core-dimensions"),
                              (lambda: op ** -1, "non-negative integer"), (lambda: op ** 1.5, "non-negative integer"),
                              (lambda: op ** 1j, "non-negative integer")):
            with self.assertRaisesRegex(ValueError, message):
                call()
        for call in (lambda: op + 1, lambda: op ** two, lambda: ns.aslinearoperator("x"), lambda: numerical.ones(3) @ object()):
            with self.assertRaises(TypeError):
                call()
        for product in (op.matvec, op.rmatvec):
            with self.assertWarnsRegex(FutureWarning, "on 'column vectors' of shape") as warned:
                self.assertEqual(product(numerical.ones((3, 1))).shape, (3, 1))
            self.assertEqual(warned.filename, __file__)


@unittest.skipIf(sl is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def assertAlike(self, name, a, b, tolerance=1e-7, **options):
        answers = []
        for module, read in ((ns, numerical.asarray), (sl, np.asarray)):
            seen = []
            given = {key: read(value) if isinstance(value, np.ndarray) else value for key, value in options.items()}
            if name == "gmres":
                given.setdefault("callback_type", "x")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x, info = getattr(module, name)(read(a), read(b), callback=lambda value, seen=seen: seen.append(np.array(value)), **given)
            answers.append((np.asarray(x), info, seen))
        (x, info, seen), (want, expected, theirs) = answers
        self.assertEqual((info, x.dtype, len(seen)), (expected, want.dtype, len(theirs)))
        for ours, other in zip([*seen, x], [*theirs, want]):
            np.testing.assert_allclose(ours, other, rtol=0, atol=tolerance * max(1.0, np.max(np.abs(other))))

    def test_the_same_iterates(self):
        for name in SQUARE:
            for dtype in ("float64", "complex128", "float32"):
                if (name, dtype) == ("cgs", "float32") or (name == "minres" and dtype != "float64" and not RECENT):
                    continue  # rounding moves the first's end, and SciPy's minres had one dtype before 1.18
                a, b = map(np.asarray, system(name, 25, dtype))
                close = 2e-3 if dtype == "float32" else 1e-7
                scaled = np.diag(1 / np.abs(np.diag(a))).astype(a.dtype)
                cases = [{}, {"maxiter": 3}, {"x0": np.ones(25, a.dtype)}, {"x0": "Mb"}] + ([{"M": scaled}] if name != "qmr" else [])
                if dtype != "float32":
                    cases += [{"rtol": 1e-10}]
                    cases += {"gmres": [{"restart": 5, "rtol": 1e-9}, {"restart": 5, "callback_type": "pr_norm"},
                                        {"callback_type": "legacy", "maxiter": 4}],
                              "lgmres": [{"inner_m": 4, "rtol": 1e-9, **more} for more in ({}, {"prepend_outer_v": True}, {"store_outer_Av": False})],
                              "gcrotmk": [{"m": 4, "k": 3, "rtol": 1e-9, **more} for more in ({}, {"truncate": "smallest"})]}.get(name, [])
                for options in cases:
                    with self.subTest(name=name, dtype=dtype, options=list(options)):
                        self.assertAlike(name, a, b, close, **options)

    def test_the_same_iterates_on_harder_matrices(self):
        """Many restarts, whose inner tolerances follow the residuals; and a space that a few vectors span."""
        a, b = np.asarray(drawn((60, 60), 9)), np.asarray(drawn((60,), 10))
        hard = np.eye(60) + a / np.sqrt(60) * 0.8 + np.diag(np.linspace(0, 2, 60))
        scaled = np.diag(np.linspace(0.05, 4.0, 60))
        for options in ({}, {"restart": 6}, {"restart": 6, "M": scaled}, {"restart": 9, "M": scaled, "callback_type": "pr_norm"}):
            self.assertAlike("gmres", hard, b, 1e-6, rtol=1e-7, **options)
        for options in ({"inner_m": 5}, {"inner_m": 5, "M": scaled}, {"inner_m": 8, "outer_k": 1, "M": scaled}):
            self.assertAlike("lgmres", hard, b, 1e-6, rtol=1e-7, **options)
        for options in ({"m": 5, "k": 2}, {"m": 5, "k": 3, "M": scaled}, {"m": 4, "k": 4, "truncate": "smallest"}):
            self.assertAlike("gcrotmk", hard, b, 1e-6, rtol=1e-7, **options)
        for options in ({}, {"restart": 12}):  # cycles that end early, the inner tolerance then lowered
            self.assertAlike("gmres", hard, b, 1e-5, rtol=1e-8, M=scaled, callback_type="pr_norm", **options)
        self.assertAlike("lgmres", np.eye(60) + a / np.sqrt(60) * 1.6 + np.diag(np.linspace(0, 2, 60)), b, 1e-5, rtol=1e-8, inner_m=12, M=scaled)
        few = np.diag([1.0, 1.0, 3.0, 3.0, 3.0, 1.0])
        for name in SQUARE:
            if name not in ("bicg", "bicgstab", "cgs", "qmr"):  # these end on a residual of rounding alone
                self.assertAlike(name, few, b[:6], rtol=1e-12, maxiter=3)

    def test_the_vectors_given_to_gcrotmk(self):
        a, b = map(np.asarray, system("gmres", 40))
        a = a + np.diag(np.linspace(-2.5, 30.0, 40))
        others = np.asarray(drawn((40, 4), 12))
        for pairs in ([b, 2 * b], [others[:, 0], others[:, 1], others[:, 0] - others[:, 1]], list(others.T)):
            seen, kept = ([], []), []
            for module, found in ((ns, seen[0]), (sl, seen[1])):
                kept.append([(None, u.copy()) for u in pairs])
                module.gcrotmk(a, b, CU=kept[-1], m=5, k=4, rtol=1e-9, callback=lambda x, found=found: found.append(np.array(x)))
            self.assertEqual(len(seen[0]), len(seen[1]))
            for ours, theirs in zip(*seen):
                np.testing.assert_allclose(ours, theirs, atol=1e-7)

    def test_the_same_iterates_over_a_sequence_of_systems(self):
        a, b = map(np.asarray, system("gmres", 40))
        a = a + np.diag(np.linspace(-2.5, 30.0, 40))
        for name, kept, options in (("lgmres", "outer_v", {"inner_m": 6}), ("lgmres", "outer_v", {"inner_m": 6, "store_outer_Av": False}),
                                    ("lgmres", "outer_v", {"inner_m": 6, "prepend_outer_v": True}), ("gcrotmk", "CU", {"m": 6, "k": 4}),
                                    ("gcrotmk", "CU", {"m": 6, "k": 4, "discard_C": True}),
                                    ("gcrotmk", "CU", {"m": 6, "k": 4, "truncate": "smallest"})):
            ours, theirs = [], []
            for right in (b, b + 1e-3 * np.asarray(drawn((40,), 5)), b[::-1]):
                with self.subTest(name=name, options=list(options)):
                    seen = ([], [])
                    x, info = getattr(ns, name)(a, right, rtol=1e-8, callback=seen[0].append, **{kept: ours}, **options)
                    want, expected = getattr(sl, name)(a, right, rtol=1e-8, callback=seen[1].append, **{kept: theirs}, **options)
                    self.assertEqual((info, len(seen[0]), len(ours)), (expected, len(seen[1]), len(theirs)))
                    np.testing.assert_allclose(np.asarray(x), want, atol=1e-8)

    def test_scipy_s_matrices_and_operators(self):
        a, b = map(np.asarray, system("cg"))
        for matrix in (scipy.sparse.csr_array(a), scipy.sparse.csc_matrix(a), sl.aslinearoperator(a)):
            x, info = ns.cg(matrix, b, rtol=1e-10)
            self.assertEqual((info, type(x)), (0, numerical.Tensor))
            np.testing.assert_allclose(np.asarray(x), np.linalg.solve(a, b), rtol=1e-8)
        turned = scipy.sparse.csr_array(np.asarray(drawn((3, 4), 1, "complex128")))
        op = ns.aslinearoperator(turned)
        np.testing.assert_allclose(np.asarray(op.H @ np.ones(3)), turned.conj().T @ np.ones(3))
        np.testing.assert_allclose(np.asarray(np.ones((2, 3)) @ op), np.ones((2, 3)) @ turned)
        np.testing.assert_allclose(np.asarray(op.matvec(np.ones((2, 4)))), (turned @ np.ones((4, 2))).T)
        for dtype, want in (("i4", "int64"), ("f4", "float32"), ("u1", "int64"), ("?", "bool")):
            self.assertEqual(ns.aslinearoperator(scipy.sparse.csr_array(np.eye(2, dtype=dtype))).dtype, want)

    def test_least_squares_and_the_lines_printed(self):
        numbers = re.compile(r"[-+]?\d+\.\d+(e[-+]\d+)?")
        for shape in ((30, 8), (8, 30), (60, 24)):
            a, b = np.asarray(drawn(shape, 3)), np.asarray(drawn((shape[0],), 4))
            for name in ("lsqr", "lsmr"):
                limit = "iter_lim" if name == "lsqr" else "maxiter"
                for options in ({}, {"damp": 0.5}, {"conlim": 2.0}, {limit: 3}, {"x0": np.ones(shape[1])}):
                    with self.subTest(name=name, shape=shape, options=list(options)):
                        answers, texts = [], []
                        for module in (ns, sl):
                            with contextlib.redirect_stdout(io.StringIO()) as printed:
                                answers.append(getattr(module, name)(a, b, show=True, **options))
                            texts.append(numbers.sub("#", printed.getvalue()))
                        self.assertEqual(answers[0][1:3], answers[1][1:3])
                        for ours, theirs in zip(*answers):
                            np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-3, atol=1e-6)
                        self.assertEqual(*texts)
        a, b = np.asarray(drawn((90, 45), 3)) * np.geomspace(1, 1e-3, 45), np.asarray(drawn((90,), 4))
        texts = []
        for module in (ns, sl):  # more lines than one header stands for
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                module.lsmr(a, b, atol=0.0, btol=0.0, conlim=0.0, maxiter=30, show=True)
            texts.append(numbers.sub("#", printed.getvalue()))
        self.assertEqual(*texts)
        for name in ("minres", "tfqmr"):
            a, b = map(np.asarray, system(name, 60))
            sharp = np.diag(np.geomspace(1.0, 1e-17, 60))
            cases = [(a, b, {}), (a, b, {"maxiter": 2})]
            if name == "minres":  # b an eigenvector, a condition number past the precision, a solution past it
                cases += [(np.eye(60), b, {}), (sharp, b, {"rtol": 0.0}), (np.diag([1.0, 1e-9, 1e-15] * 20), b, {"rtol": 0.0}),
                          (np.diag([1.0, 1e-16] * 30), b, {"rtol": 0.0})]
            for a, b, options in cases:
                texts = []
                for module in (ns, sl):
                    with contextlib.redirect_stdout(io.StringIO()) as printed:
                        getattr(module, name)(a, b, show=True, **options)
                    text = numbers.sub("#", printed.getvalue())
                    texts.append(re.sub(" +", " ", text) if "rtol" in options else text)  # the sign of a rounding's width
                self.assertEqual(*texts)

    def test_the_signatures(self):
        for name in ns.__all__:
            if inspect.isclass(getattr(ns, name)) and name != "LinearOperator" or name in ("eigs", "eigsh", "expm_multiply", "onenormest", "svds"):  # not called, or theirs to test
                continue
            self.assertEqual(str(inspect.signature(getattr(ns, name))), str(inspect.signature(getattr(sl, name))), name)


if __name__ == "__main__":
    unittest.main()
