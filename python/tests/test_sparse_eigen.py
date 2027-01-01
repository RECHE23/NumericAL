"""numerical.sparse.linalg's eigsh, eigs and svds against the dense decompositions, over every `which`, mode, dtype and kind of matrix, and
beside scipy.sparse.linalg's where SciPy is installed."""

import inspect
import itertools
import math
import random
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


def drawn(shape, seed=1, dtype="float64"):
    """Numbers in [-1, 1], the same on every machine."""
    generator = random.Random(seed)
    values = [generator.uniform(-1, 1) for _ in range(math.prod(shape))]
    if dtype.startswith("complex"):
        values = [complex(v, generator.uniform(-1, 1)) for v in values]
    return numerical.reshape(numerical.asarray(values, dtype=dtype), shape)


def symmetric(n=50, dtype="float64", seed=3):
    a = drawn((n, n), seed, dtype)
    return a + a.conj().T


def positive(n=50, dtype="float64"):
    c = drawn((n, n), 9, dtype) / math.sqrt(n)
    return c @ c.conj().T + numerical.eye(n, dtype=dtype)


def asked(values, k, which):
    """Those of `values`, in increasing order, that `which` asks for."""
    values = sorted(values)
    if which == "BE":
        return values[:k // 2] + values[len(values) - (k - k // 2):]
    key = {"LM": lambda v: -abs(v), "SM": abs, "LA": lambda v: -v, "SA": lambda v: v}[which]
    return sorted(sorted(values, key=key)[:k])


class Eigenvalues(unittest.TestCase):

    def assertFound(self, found, want, a, m=None, close=1e-9):
        """The values `want`, in order, and unit eigenvectors of ``a x = w m x``, orthogonal for `m`."""
        values, vectors = found
        self.assertEqual((values.shape, vectors.shape, vectors.dtype), ((len(want),), (a.shape[0], len(want)), a.dtype))
        self.assertTrue(bool(numerical.allclose(values, want, rtol=close, atol=close)), f"{values.tolist()} != {want}")
        beside = vectors if m is None else m @ vectors
        scale = max(1.0, float(numerical.max(numerical.abs(a @ vectors))))
        self.assertLess(float(numerical.max(numerical.abs(a @ vectors - beside * values))), 1e3 * close * scale)
        self.assertTrue(bool(numerical.allclose(vectors.conj().T @ beside, numerical.eye(len(want)), atol=1e3 * close)))

    def test_every_order_dtype_and_kind(self):
        for dtype, close in (("float64", 1e-9), ("complex128", 1e-9), ("float32", 1e-4), ("complex64", 1e-4)):
            a = symmetric(dtype=dtype)
            whole = numerical.linalg.eigh(a)[0].tolist()
            kinds = (a, ns.csr_array(a), ns.coo_array(a), nsl.aslinearoperator(a), nsl.LinearOperator(a.shape, matvec=lambda x, a=a: a @ x, dtype=dtype))
            for which in ("LM", "LA", "SA") + (() if dtype.startswith("complex") else ("BE",)):
                for k in (1, 2, 5):
                    for held in kinds if k == 2 else kinds[:2]:
                        with self.subTest(dtype=dtype, which=which, k=k, held=type(held).__name__):
                            self.assertFound(nsl.eigsh(held, k, which=which), asked(whole, k, which), a, close=close)
            self.assertFound(nsl.eigsh(a, 3, which="SM"), asked(whole, 3, "SM"), a, close=close)
        self.assertEqual(nsl.eigsh(ns.csr_array(numerical.eye(9, dtype="int64") * 3), 2)[0].tolist(), [3.0, 3.0])

    def test_near_a_number(self):
        for dtype in ("float64", "complex128"):
            a, m = symmetric(dtype=dtype), positive(dtype=dtype)
            for beside in (None, m):
                whole = numerical.linalg.eigh(a, b=beside)[0].tolist()
                for sigma in (0.0, 0.4):
                    for which in ("LM", "LA", "SA", "SM") + (() if dtype.startswith("complex") else ("BE",)):
                        near = asked([1 / (w - sigma) for w in whole], 4, which)
                        want = sorted(1 / v + sigma for v in near)
                        for held in (lambda x: x, ns.csc_array, ns.csr_array):
                            m_held = None if beside is None else held(beside)
                            with self.subTest(dtype=dtype, sigma=sigma, which=which, generalised=beside is not None):
                                self.assertFound(nsl.eigsh(held(a), 4, M=m_held, sigma=sigma, which=which), want, a, beside)

    def test_generalised_problems(self):
        a, m = symmetric(), positive()
        whole = numerical.linalg.eigh(a, b=m)[0].tolist()
        inverse = numerical.linalg.inv(m)
        for options in ({}, {"Minv": inverse}, {"Minv": nsl.aslinearoperator(inverse)}):
            for held in (a, ns.csr_array(a), nsl.aslinearoperator(a)):
                for beside in (m, ns.csc_array(m), nsl.aslinearoperator(m)):
                    self.assertFound(nsl.eigsh(held, 3, M=beside, **options), asked(whole, 3, "LM"), a, m, 1e-8)
        near = sorted(whole, key=lambda w: abs(w - 0.3))[:3]
        shifted = numerical.linalg.inv(a - 0.3 * m)
        for held, beside in ((a, ns.csc_array(m)), (ns.csc_array(a), m), (nsl.aslinearoperator(a), m)):
            self.assertFound(nsl.eigsh(held, 3, M=beside, sigma=0.3, OPinv=shifted), sorted(near), a, m, 1e-8)
        self.assertFound(nsl.eigsh(a, 3, M=ns.csc_array(m), sigma=0.3), sorted(near), a, m, 1e-8)
        self.assertFound(nsl.eigsh(ns.csc_array(a), 3, M=m, sigma=0.3), sorted(near), a, m, 1e-8)

    def test_the_other_transformations(self):
        a, m = positive() * 3, symmetric()
        whole = numerical.linalg.eigh(m, b=a)[0].tolist()  # m x = (1 / w) a x
        near = sorted((1 / v for v in whole), key=lambda w: -abs(w / (w - 2.0)))[:3]
        for options in ({}, {"OPinv": numerical.linalg.inv(a - 2.0 * m)}):
            values, vectors = nsl.eigsh(ns.csc_array(a), 3, M=ns.csc_array(m), sigma=2.0, mode="buckling", **options)
            self.assertTrue(bool(numerical.allclose(values, sorted(near), rtol=1e-8)))
            self.assertTrue(bool(numerical.allclose(a @ vectors, m @ vectors * values, atol=1e-7)))
            self.assertTrue(bool(numerical.allclose(vectors.T @ a @ vectors, numerical.eye(3), atol=1e-8)))  # orthogonal for A
        a, m = symmetric(), positive()
        for beside in (None, m):
            whole = numerical.linalg.eigh(a, b=beside)[0].tolist()
            near = sorted(sorted(whole, key=lambda w: -abs((w + 0.7) / (w - 0.7)))[:3])
            self.assertFound(nsl.eigsh(a, 3, M=beside, sigma=0.7, mode="cayley"), near, a, beside, 1e-8)

    def test_systems_by_products_alone(self):
        a = positive(30)
        op = nsl.aslinearoperator(a)
        whole = numerical.linalg.eigh(a)[0].tolist()
        self.assertFound(nsl.eigsh(op, 2, sigma=0.5, tol=1e-10), whole[:2], a, close=1e-7)
        self.assertFound(nsl.eigsh(op, 2, sigma=0, tol=1e-10), whole[:2], a, close=1e-7)
        swap = nsl.LinearOperator((30, 30), matvec=lambda x: x * 0.0, dtype="float64")
        with self.assertRaisesRegex(ValueError, "gmres did not converge"):
            nsl.eigsh(swap, 2, sigma=0)

    def test_repeated_and_degenerate(self):
        for a, want in ((numerical.eye(20), [1.0] * 3), (numerical.zeros((20, 20)), [0.0] * 3),
                        (numerical.diag(numerical.asarray([5.0] * 4 + [1.0] * 16)), [5.0] * 3), (2.0 * numerical.eye(4), [2.0] * 3)):
            self.assertFound(nsl.eigsh(a, 3), want, a)
        first = numerical.zeros(20) + numerical.eye(20)[0]  # an eigenvector to begin with
        ramp = numerical.diag(numerical.arange(1.0, 21.0))
        self.assertFound(nsl.eigsh(ramp, 3, v0=first), [18.0, 19.0, 20.0], ramp)

    def test_equal_eigenvalues_whose_estimates_vanish(self):
        from numerical._sparse_eigen import _Lanczos
        for tail in ([1e-200, 2e-200, -1e-200], [0.0, 0.0, 0.0], [3e-310, 1e-310, 0.0], [0.1, -0.2, 0.3]):
            vectors = numerical.stack([numerical.asarray([0.6, 0.8, 0.0]), numerical.asarray(tail)])
            values, turned = _Lanczos._parted([1.0, 1.0, 1.0 + 1e-16], vectors, 1e-15)
            self.assertEqual(len(set(values)), 1)
            self.assertTrue(bool(numerical.all(numerical.isfinite(turned))))
            self.assertLessEqual(float(numerical.max(numerical.abs(turned[1, :2]))), 1e-15 * math.hypot(*tail) + 1e-320)

    def test_every_copy_of_a_repeated_one(self):
        q = numerical.linalg.qr(drawn((40, 40), 6))[0]
        for values in ([3.0] * 5 + [1.0] * 30 + [-2.0] * 5, [0.0] * 38 + [1.0, 2.0], [2.0] * 3 + [2.0 - 1e-3] * 3 + [0.5] * 34):
            a = (q * numerical.asarray(values)) @ q.T
            a = (a + a.T) / 2
            for m in (None, positive(40)):
                whole = numerical.linalg.eigh(a, b=m)[0].tolist()
                for k in (1, 4, 7):
                    for options, want in (({"which": "LA"}, asked(whole, k, "LA")), ({"which": "SA"}, asked(whole, k, "SA")), ({"which": "SM"}, asked(whole, k, "SM"))):
                        for seed in range(3):
                            with self.subTest(values=values[:6], k=k, options=options, seed=seed, generalised=m is not None):
                                self.assertFound(nsl.eigsh(a, k, M=m, rng=seed, **options), want, a, m, 1e-7)

    def test_arguments(self):
        a = symmetric()
        whole = numerical.linalg.eigh(a)[0].tolist()
        for options in ({"ncv": 6}, {"ncv": 90}, {"v0": numerical.ones(50)}, {"rng": 5}, {"v0": [1] * 50}, {"tol": 1e-12}):
            self.assertFound(nsl.eigsh(a, 3, **options), asked(whole, 3, "LM"), a)
        self.assertTrue(numerical.array_equal(nsl.eigsh(a, 3)[1], nsl.eigsh(a, 3)[1]))  # the same draw at each call
        values = nsl.eigsh(a, 3, return_eigenvectors=False)
        self.assertTrue(bool(numerical.allclose(values, asked(whole, 3, "LM"))))
        counts = []
        for tol in (0, 1e-3):  # a looser tolerance takes fewer products
            seen = []
            op = nsl.LinearOperator(a.shape, matvec=lambda x, seen=seen: (seen.append(1), a @ x)[1], dtype="float64")
            self.assertTrue(bool(numerical.allclose(nsl.eigsh(op, 3, tol=tol)[0], asked(whole, 3, "LM"), rtol=1e-3)))
            counts.append(len(seen))
        self.assertLess(counts[1], counts[0])
        grid = ns.diags_array([[2.0], [-1.0], [-1.0]], offsets=[0, 1, -1], shape=(400, 400))
        with self.assertRaisesRegex(nsl.ArpackNoConvergence, r"ARPACK error -1: No convergence \(3 iterations, 0/4 eigenvectors converged\)") as ended:
            nsl.eigsh(grid, 4, which="SA", maxiter=3)
        self.assertEqual((ended.exception.eigenvalues.shape, ended.exception.eigenvectors.shape), ((0,), (400, 0)))
        wide = numerical.diag(numerical.concat([numerical.linspace(0.0, 1.0, 398), numerical.asarray([1.0005, 50.0])]))
        with self.assertRaises(nsl.ArpackNoConvergence) as ended:
            nsl.eigsh(wide, 3, which="LA", maxiter=2, return_eigenvectors=False)
        self.assertTrue(bool(numerical.allclose(ended.exception.eigenvalues, [50.0])))
        self.assertEqual(ended.exception.eigenvectors.shape, (400, 1))
        self.assertTrue(issubclass(nsl.ArpackNoConvergence, nsl.ArpackError) and issubclass(nsl.ArpackError, RuntimeError))
        self.assertEqual(str(nsl.ArpackError(7)), "ARPACK error 7: Unknown error")

    def test_as_many_as_the_order(self):
        a, m = symmetric(4), positive(4)
        with self.assertWarnsRegex(RuntimeWarning, "k >= N"):
            self.assertTrue(bool(numerical.allclose(nsl.eigsh(a, 4)[0], numerical.linalg.eigh(a)[0])))
        with self.assertWarnsRegex(RuntimeWarning, "k >= N"):
            self.assertTrue(bool(numerical.allclose(nsl.eigsh(a, 9, M=ns.csc_array(m), return_eigenvectors=False), numerical.linalg.eigh(a, b=m)[0])))
        for held, beside, name in ((ns.csr_array(a), None, "sparse A"), (nsl.aslinearoperator(a), None, "LinearOperator A"),
                                   (a, nsl.aslinearoperator(m), "LinearOperator M")):
            with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(TypeError, f"Cannot use scipy.linalg.eigh for {name}"):
                nsl.eigsh(held, 4, M=beside)

    def test_refusals(self):
        a, z = symmetric(12), symmetric(12, "complex128")
        for call, kind, message in (
                (lambda: nsl.eigsh(a[:3], 2), ValueError, r"expected square matrix \(shape=\(3, 12\)\)"), (lambda: nsl.eigsh(a[None], 2), ValueError, "3-dimensional"),
                (lambda: nsl.eigsh(a, 0), ValueError, "k must be greater than 0"), (lambda: nsl.eigsh(a, 2.0), TypeError, "integer"),
                (lambda: nsl.eigsh(a, 2, which="lm"), ValueError, "which must be one of LM SM LA SA BE"),
                (lambda: nsl.eigsh(z, 2, which="BE"), ValueError, "which='BE' cannot be used with complex"),
                (lambda: nsl.eigsh(z, 2, sigma=1.0, mode="cayley"), ValueError, "mode=cayley cannot be used with complex"),
                (lambda: nsl.eigsh(a, 2, sigma=1.0, mode="x"), ValueError, "unrecognized mode 'x'"),
                (lambda: nsl.eigsh(a, 2, M=a[:2]), ValueError, "wrong M dimensions"), (lambda: nsl.eigsh(a, 2, Minv=a), ValueError, "Minv should not be specified with M"),
                (lambda: nsl.eigsh(a, 2, OPinv=a), ValueError, "OPinv should not be specified"),
                (lambda: nsl.eigsh(a, 2, M=a, Minv=a, sigma=1.0), ValueError, "Minv should not be specified when sigma"),
                (lambda: nsl.eigsh(a, 2, maxiter=0), ValueError, "maxiter must be positive"), (lambda: nsl.eigsh(a, 2, ncv=2), ValueError, "ncv must be k<ncv<=n"),
                (lambda: nsl.eigsh(a, 2, v0=[1.0, 2.0]), ValueError, "v0 must be a vector of 12 elements"),
                (lambda: nsl.eigsh(a, 2, v0=numerical.zeros(12)), nsl.ArpackError, "ARPACK error -9: Starting vector is zero.")):
            with self.assertRaisesRegex(kind, message):
                call()
        with self.assertWarnsRegex(UserWarning, "M does not have the same type precision as A") as warned:
            self.assertEqual(nsl.eigsh(numerical.asarray(a, dtype="float32"), 2, M=positive(12))[0].dtype, "float64")
        self.assertEqual(warned.filename, __file__)


def general(n=40, dtype="float64", seed=3):
    """A matrix of eigenvalues apart from one another, some of them conjugate pairs."""
    return drawn((n, n), seed, dtype) + numerical.diag(numerical.asarray(numerical.arange(n) / 4.0, dtype=dtype))


def ranked(values, k, which, real, seen=lambda w: w):
    """The `k` of `values` that `which` wants most, those of `seen` of them, as sorted keys."""
    sign = -1.0 if which[0] == "L" else 1.0
    size = {"M": abs, "R": lambda v: v.real, "I": lambda v: abs(v.imag) if real else v.imag}[which[1]]
    return sorted(sign * size(seen(v)) for v in values)[:k]


class EigenvaluesOfAny(unittest.TestCase):

    def assertFound(self, found, whole, which, a, k, m=None, close=1e-8, seen=lambda w: w):
        """As many eigenvalues as asked, those `which` wants most first, with eigenvectors ``a x = w m x`` of norm one."""
        values, vectors = found
        real = not a.dtype.startswith("complex")
        self.assertEqual((values.shape, vectors.shape, vectors.dtype), ((k,), (a.shape[0], k), numerical.result_type(a.dtype, "complex64")))
        want = ranked(whole, k, which, real, seen)
        self.assertTrue(bool(numerical.allclose(ranked(values.tolist(), k, which, real, seen), want, rtol=close, atol=close)), f"{values.tolist()}: {want}")
        first = [ranked([v], 1, which, real, seen)[0] for v in values.tolist()]
        self.assertTrue(all(p <= q + close * (1 + abs(q)) for p, q in zip(first, first[1:])))
        a = numerical.asarray(a, dtype=vectors.dtype)
        beside = vectors if m is None else numerical.asarray(m, dtype=vectors.dtype) @ vectors
        self.assertLess(float(numerical.max(numerical.abs(a @ vectors - beside * values))), 1e3 * close)
        self.assertTrue(bool(numerical.allclose(numerical.sum(numerical.real(numerical.conj(vectors) * beside), axis=0), 1.0, atol=1e2 * close)))

    def test_every_order_dtype_and_kind(self):
        for dtype, close in (("float64", 1e-8), ("complex128", 1e-8), ("float32", 1e-3), ("complex64", 1e-3)):
            a = general(dtype=dtype)
            whole = numerical.eig(a)[0].tolist()
            kinds = (a, ns.csr_array(a), ns.dia_array(a), nsl.aslinearoperator(a), nsl.LinearOperator(a.shape, matvec=lambda x, a=a: a @ x, dtype=dtype))
            for which in ("LM", "LR", "SR", "LI"):
                for k in (1, 2, 5):
                    for held in kinds if k == 2 else kinds[:2]:
                        with self.subTest(dtype=dtype, which=which, k=k, held=type(held).__name__):
                            self.assertFound(nsl.eigs(held, k, which=which), whole, which, a, k, close=close)
        a = general()
        whole = numerical.eig(a)[0].tolist()
        for which, seeds in (("SM", 3), ("SI", 12)):
            for seed in range(seeds):
                self.assertFound(nsl.eigs(a, 3, which=which, rng=seed), whole, which, a, 3)
        for value in nsl.eigs(ns.csr_array(numerical.eye(9, dtype="int64") * 3), 2)[0].tolist():
            self.assertLess(abs(value - 3.0), 1e-14)

    def test_near_a_number(self):
        m = positive(40)
        for dtype in ("float64", "complex128"):
            a = general(dtype=dtype)
            for beside in (None, m if dtype == "float64" else numerical.asarray(m, dtype=dtype)):
                whole = numerical.eig(a, b=beside)[0].tolist()
                for sigma in (0.0, 3.1, *(() if dtype == "float64" else (3.1 + 0.5j,))):
                    for which in ("LM", "LR", "SR", "LI"):
                        for held in (lambda x: x, ns.csc_array):
                            with self.subTest(dtype=dtype, sigma=sigma, which=which, generalised=beside is not None):
                                found = nsl.eigs(held(a), 4, M=None if beside is None else held(beside), sigma=sigma, which=which)
                                self.assertFound(found, whole, which, a, 4, beside, seen=lambda w, sigma=sigma: 1 / (w - sigma))
        inverse = numerical.linalg.inv(a - 3.1 * numerical.eye(40))
        whole = numerical.eig(a)[0].tolist()
        self.assertFound(nsl.eigs(a, 3, sigma=3.1, OPinv=inverse), whole, "LM", a, 3, seen=lambda w: 1 / (w - 3.1))

    def test_any_real_eigenvalue_has_the_least_imaginary_part(self):
        m = positive(40)
        for seed in range(6):
            a = general(seed=seed)
            real = sum(w.imag == 0 for w in numerical.eig(a)[0].tolist())
            for options in ({"sigma": 1.4}, {"sigma": 1.4, "M": m}):
                values, vectors = nsl.eigs(a, min(3, real), which="SI", **options)
                self.assertTrue(bool(numerical.all(numerical.abs(numerical.imag(values)) < 1e-9)))
                beside = vectors if "M" not in options else m @ numerical.real(vectors)
                self.assertTrue(bool(numerical.allclose(numerical.real(a @ numerical.real(vectors)), numerical.real(beside * values), atol=1e-6)))

    def test_a_real_matrix_near_a_complex_number(self):
        a, m, sigma = general(), positive(40), 3.0 + 0.8j

        def near(w):
            return 1 / (w - sigma), 1 / (w - sigma.conjugate())
        for beside in (None, m):
            whole = numerical.eig(a, b=beside)[0].tolist()
            for part, seen in ((None, lambda w: sum(near(w)) / 2), ("r", lambda w: sum(near(w)) / 2), ("I", lambda w: (near(w)[0] - near(w)[1]) / 2j)):
                for k in (1, 4):
                    with self.subTest(part=part, k=k, generalised=beside is not None):
                        found = nsl.eigs(ns.csc_array(a), k, M=beside, sigma=sigma, OPpart=part)
                        self.assertFound(found, whole, "LM", a, k, beside, seen=seen)
        self.assertEqual(nsl.eigs(numerical.asarray(a, dtype="float32"), 2, sigma=sigma)[0].dtype, "complex64")
        same = nsl.eigs(a, 2, sigma=3.1 + 0j)
        self.assertTrue(numerical.array_equal(same[0], nsl.eigs(a, 2, sigma=3.1)[0]))

    def test_generalised_problems(self):
        a, m = general(), positive(40)
        whole = numerical.eig(a, b=m)[0].tolist()
        for options in ({}, {"Minv": numerical.linalg.inv(m)}):
            for held, beside in ((a, m), (ns.csr_array(a), ns.csc_array(m)), (nsl.aslinearoperator(a), nsl.aslinearoperator(m))):
                self.assertFound(nsl.eigs(held, 3, M=beside, **options), whole, "LM", a, 3, m)

    def test_degenerate(self):
        n = 20
        for a, want in ((numerical.eye(n), [1.0] * 3), (numerical.zeros((n, n)), [0.0] * 3)):
            values, vectors = nsl.eigs(a, 3)
            self.assertTrue(bool(numerical.allclose(values, want)))
            self.assertTrue(bool(numerical.allclose(a @ numerical.real(vectors), numerical.real(vectors) * want[0])))
        turn = numerical.roll(numerical.eye(n), 1, axis=0)  # every eigenvalue of magnitude one: nothing parts them
        for options in ({"ncv": 8, "maxiter": 5}, {"ncv": 20}):
            try:
                values = nsl.eigs(turn, 3, **options)[0]
            except nsl.ArpackNoConvergence as ended:
                values = ended.eigenvalues
            self.assertTrue(bool(numerical.allclose(values ** n, 1.0)))
        self.assertTrue(bool(numerical.allclose(numerical.abs(nsl.eigs(numerical.asarray(turn, dtype="complex128"), 3, ncv=20)[0]), 1.0)))
        first = numerical.asarray(numerical.arange(n) == 0, dtype="float64")  # an eigenvector to begin with
        self.assertTrue(bool(numerical.allclose(nsl.eigs(numerical.diag(numerical.arange(1.0, 21.0)), 3, v0=first)[0], [20.0, 19.0, 18.0])))

    def test_an_inverse_far_over_its_eigenvalues(self):
        a = numerical.triu(drawn((60, 60), 5)) * 2
        values, vectors = nsl.eigs(a, 4, sigma=0.5)
        self.assertLess(float(numerical.max(numerical.abs(a @ numerical.real(vectors) - numerical.real(vectors * values)))), 1e-9)

    def test_arguments(self):
        a = general()
        whole = numerical.eig(a)[0].tolist()
        for options in ({"ncv": 7}, {"ncv": 90}, {"v0": numerical.ones(40)}, {"rng": 5}, {"tol": 1e-12}):
            self.assertFound(nsl.eigs(a, 3, **options), whole, "LM", a, 3)
        self.assertTrue(numerical.array_equal(nsl.eigs(a, 3)[1], nsl.eigs(a, 3)[1]))
        self.assertTrue(numerical.array_equal(nsl.eigs(a, 3, return_eigenvectors=False), nsl.eigs(a, 3)[0]))
        with self.assertRaisesRegex(nsl.ArpackNoConvergence, r"No convergence \(2 iterations, 0/4 eigenvectors converged\)") as ended:
            nsl.eigs(ns.diags_array([[2.0], [-1.0], [-0.9]], offsets=[0, 1, -1], shape=(400, 400)), 4, which="SR", maxiter=2)
        self.assertEqual((ended.exception.eigenvalues.shape, ended.exception.eigenvectors.shape), ((0,), (400, 0)))

    def test_as_many_as_the_order(self):
        a, m = general(5), positive(5)
        with self.assertWarnsRegex(RuntimeWarning, "k >= N - 1"):
            self.assertTrue(bool(numerical.allclose(nsl.eigs(a, 4)[0], numerical.eig(a)[0])))
        with self.assertWarnsRegex(RuntimeWarning, "k >= N - 1"):
            self.assertTrue(bool(numerical.allclose(nsl.eigs(a, 5, M=ns.csc_array(m), return_eigenvectors=False), numerical.eig(a, b=m)[0])))
        for held, beside, name in ((ns.csr_array(a), None, "sparse A"), (nsl.aslinearoperator(a), None, "LinearOperator A"), (a, nsl.aslinearoperator(m), "LinearOperator M")):
            with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(TypeError, f"Cannot use scipy.linalg.eig for {name}"):
                nsl.eigs(held, 4, M=beside)

    def test_refusals(self):
        a, z = general(12), general(12, "complex128")
        for call, kind, message in (
                (lambda: nsl.eigs(a[:3], 2), ValueError, r"expected square matrix \(shape=\(3, 12\)\)"), (lambda: nsl.eigs(a[None], 2), ValueError, "3-dimensional"),
                (lambda: nsl.eigs(a, 0), ValueError, "k=0 must be greater than 0"), (lambda: nsl.eigs(a, 2.0), TypeError, "integer"),
                (lambda: nsl.eigs(a, 2, which="LA"), ValueError, "which must be one of LM SM LR SR LI SI"), (lambda: nsl.eigs(a, 2, M=a[:2]), ValueError, "wrong M dimensions"),
                (lambda: nsl.eigs(a, 2, Minv=a), ValueError, "Minv should not be specified with M"), (lambda: nsl.eigs(a, 2, OPinv=a), ValueError, "OPinv should not be specified"),
                (lambda: nsl.eigs(a, 2, sigma=1.0, Minv=a), ValueError, "Minv should not be specified when sigma"), (lambda: nsl.eigs(a, 2, OPpart="r"), ValueError, "OPpart should not be"),
                (lambda: nsl.eigs(z, 2, sigma=1j, OPpart="r"), ValueError, "OPpart should not be"), (lambda: nsl.eigs(a, 2, sigma=1j, OPpart="z"), ValueError, "OPpart must be one of"),
                (lambda: nsl.eigs(a, 2, sigma=1.0, OPpart="i"), ValueError, "OPpart cannot be 'i'"), (lambda: nsl.eigs(a, 2, maxiter=0), ValueError, "maxiter must be positive"),
                (lambda: nsl.eigs(a, 2, ncv=3), ValueError, "ncv must be"), (lambda: nsl.eigs(a, 2, v0=[1.0]), ValueError, "v0 must be a vector of 12"),
                (lambda: nsl.eigs(a, 2, v0=numerical.zeros(12)), nsl.ArpackError, "Starting vector is zero"),
                (lambda: nsl.eigs(a, 2, sigma=1.0, v0=numerical.zeros(12)), nsl.ArpackError, "Starting vector is zero")):
            with self.assertRaisesRegex(kind, message):
                call()
        with self.assertWarnsRegex(UserWarning, "M does not have the same type precision as A") as warned:
            self.assertEqual(nsl.eigs(numerical.asarray(a, dtype="float32"), 2, M=positive(12))[0].dtype, "complex128")
        self.assertEqual(warned.filename, __file__)


class SingularValues(unittest.TestCase):

    def test_values_and_vectors(self):
        for dtype, close in (("float64", 1e-9), ("complex128", 1e-9), ("float32", 1e-3)):
            for shape in ((40, 15), (15, 40), (12, 12)):
                a = drawn(shape, 5, dtype)
                whole = sorted(numerical.linalg.svd(a, compute_uv=False).tolist())
                for held in (a, ns.csr_array(a), ns.csc_array(a), nsl.aslinearoperator(a)):
                    for which, want in (("LM", whole[-3:]), ("SM", whole[:3])):
                        u, s, vh = nsl.svds(held, 3, which=which)
                        with self.subTest(dtype=dtype, shape=shape, which=which):
                            self.assertEqual((u.shape, s.shape, vh.shape, u.dtype), ((shape[0], 3), (3,), (3, shape[1]), dtype))
                            self.assertTrue(bool(numerical.allclose(s, want, rtol=close, atol=close)))
                            self.assertTrue(bool(numerical.allclose(a @ vh.conj().T, u * s, atol=20 * close)))
                            self.assertTrue(bool(numerical.allclose(u.conj().T @ u, numerical.eye(3), atol=20 * close)))
                            self.assertTrue(bool(numerical.allclose(vh @ vh.conj().T, numerical.eye(3), atol=20 * close)))

    def test_the_vectors_of_a_zero(self):
        for dtype in ("float64", "complex128"):
            for shape in ((9, 6), (6, 9), (7, 7)):
                a = drawn((shape[0], 4), 5, dtype) @ drawn((4, shape[1]), 6, dtype)  # of rank 4
                for which, k in (("SM", 2), ("SM", 3), ("LM", 5)):
                    u, s, vh = nsl.svds(a, k, which=which)
                    with self.subTest(dtype=dtype, shape=shape, which=which, k=k):
                        self.assertTrue(bool(numerical.allclose(a @ vh.conj().T, u * s, atol=1e-7)))
                        self.assertTrue(bool(numerical.allclose(a.conj().T @ u, vh.conj().T * s, atol=1e-7)))
                        for q in (u.conj().T @ u, vh @ vh.conj().T):
                            self.assertTrue(bool(numerical.allclose(q, numerical.eye(k), atol=1e-10)))

    def test_arguments(self):
        a = drawn((30, 12), 6)
        for held in (a, a.T):
            u, s, vh = nsl.svds(held, 2)
            self.assertTrue(numerical.array_equal(nsl.svds(held, 2, return_singular_vectors=False), s) or bool(
                numerical.allclose(nsl.svds(held, 2, return_singular_vectors=False), s, rtol=1e-14)))
            left, _, none = nsl.svds(held, 2, return_singular_vectors="u")
            self.assertTrue(numerical.array_equal(left, u) and none is None)
            none, _, right = nsl.svds(held, 2, return_singular_vectors="vh")
            self.assertTrue(numerical.array_equal(right, vh) and none is None)
            for options in ({"ncv": 6}, {"v0": numerical.ones(12)}, {"solver": "lobpcg"}, {"solver": "propack", "v0": numerical.ones(held.shape[0])}, {"maxiter": 50},
                            {"tol": 1e-10}):
                self.assertTrue(bool(numerical.allclose(nsl.svds(held, 2, **options)[1], s)))
        whole = sorted(numerical.linalg.svd(a, compute_uv=False).tolist())
        self.assertTrue(bool(numerical.allclose(nsl.svds(a, 12, solver="propack")[1], whole)))
        self.assertTrue(bool(numerical.allclose(nsl.svds(numerical.asarray([[3, 0], [0, 4], [0, 0]]), 1)[1], [4.0])))
        self.assertTrue(bool(numerical.allclose(nsl.norm(ns.csr_array(a), 2), whole[-1])))
        self.assertEqual(nsl.norm(ns.csr_array([[3.0, 4.0]]), 2).item(), 5.0)
        for options, message in (({"k": 12}, "`k` must be"), ({"k": 0}, "`k` must be"), ({"k": 2.5}, "`k` must be"), ({"k": "x"}, "`k` must be"),
                                 ({"ncv": 2}, "`ncv` must be"), ({"ncv": 12}, "`ncv` must be"), ({"tol": -1}, "`tol` must be"), ({"tol": math.inf}, "`tol` must be"),
                                 ({"which": "LA"}, "`which` must be"), ({"v0": numerical.ones(3)}, r"`v0` must have shape \(12,\)"),
                                 ({"v0": [1] * 12}, "`v0` must be of floating"), ({"maxiter": 0}, "`maxiter` must be"),
                                 ({"return_singular_vectors": "x"}, "`return_singular_vectors` must be"), ({"solver": "x"}, "solver must be one of")):
            with self.assertRaisesRegex(ValueError, message):
                nsl.svds(a, **{"k": 2, **options})
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            nsl.svds(ns.csr_array((0, 4)), 1)
        with self.assertRaisesRegex(ValueError, "Only 2-D input"):
            nsl.svds(nsl.aslinearoperator(numerical.ones((2, 3, 3))), 1)


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    QUESTIONS = ("l.eigsh(A)", "l.eigsh(A, 3, which='SM')", "l.eigsh(A, 3, which='BE')", "l.eigsh(A, 4, which='BE')", "l.eigsh(A, 3, sigma=5.2)",
                 "l.eigsh(A, 3, sigma=5.2, which='LA')", "l.eigsh(A, 3, sigma=5.2, which='BE')", "l.eigsh(A, 3, sigma=5.2, which='SM')", "l.eigsh(A, 3, M=M)",
                 "l.eigsh(A, 3, M=M, sigma=2.0)", "l.eigsh(A, 3, M=M, sigma=2.0, mode='buckling')", "l.eigsh(A, 3, M=M, sigma=2.0, mode='cayley')",
                 "l.eigsh(A, 3, return_eigenvectors=False)", "l.eigsh(A, 40)", "l.eigsh(A, 0)", "l.eigsh(A, 3, which='xx')", "l.eigsh(A, 3, ncv=3)",
                 "l.eigsh(A, 3, maxiter=1)", "l.eigsh(A, 3, Minv=M)", "l.svds(S, 3)", "l.svds(S, 3, which='SM')", "l.svds(S.T, 3)",
                 "l.svds(S, 3, return_singular_vectors='u')", "l.svds(S, 3, return_singular_vectors=False)", "l.svds(S, 12)", "l.svds(S, 3, ncv=2)")

    def answer(self, question, module, solvers, read):
        a = numerical.diag(numerical.arange(1.0, 41.0)) - numerical.eye(40, k=1) - numerical.eye(40, k=-1)
        names = {"l": solvers, "A": module.csr_array(read(a)), "S": module.csr_array(read(drawn((30, 12), 5))),
                 "M": module.csc_array(read(numerical.diag(numerical.linspace(1.0, 2.0, 40))))}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                found = eval(question, names)
            except Exception as refused:
                return next(kind for kind in (ValueError, TypeError, RuntimeError) if isinstance(refused, kind)), [w.category for w in caught]
        return [None if x is None else np.asarray(x) for x in (found if isinstance(found, tuple) else (found,))], [w.category for w in caught]

    def test_the_same_answers(self):
        for question in self.QUESTIONS:
            with self.subTest(question=question):
                (ours, told), (theirs, said) = self.answer(question, ns, nsl, numerical.asarray), self.answer(question, ss, sl, np.asarray)
                self.assertEqual(told, said)
                if isinstance(theirs, type):
                    self.assertIs(ours, theirs)
                    continue
                self.assertEqual(len(ours), len(theirs))
                for x, y in zip(ours, theirs):  # the vectors but for their signs
                    self.assertEqual(x is None, y is None)
                    if x is not None:
                        self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
                        np.testing.assert_allclose(np.abs(x), np.abs(y), atol=1e-7)

    def test_the_same_eigenvalues_of_any(self):
        a, m = np.asarray(general()), np.asarray(positive(40))
        z = a + 1j * np.asarray(drawn((40, 40), 8))
        for held, options in itertools.product((a, z), ({}, {"which": "LR"}, {"which": "LI"}, {"sigma": 2.0}, {"M": m}, {"M": m, "sigma": 2.0}, {"sigma": 2.0 + 1.0j})):
            options = {**options, **({"M": m.astype(held.dtype)} if "M" in options else {})}
            ours, theirs = nsl.eigs(ss.csr_array(held), 4, **options), sl.eigs(ss.csr_array(held), 4, **options)
            for x, y in zip(ours, theirs):
                self.assertEqual((np.asarray(x).shape, x.dtype), (y.shape, y.dtype.name))
            for x, y in ((ours[0].tolist(), theirs[0].tolist()), (theirs[0].tolist(), ours[0].tolist())):  # one of a pair may stand for the other
                for value in x:
                    self.assertLess(min(min(abs(value - w), abs(value - w.conjugate()) if held is a else math.inf) for w in y), 1e-8, options)

    def test_scipy_s_matrices_and_numpy_s_generators(self):
        a = np.asarray(symmetric())
        want = np.sort(sorted(np.linalg.eigvalsh(a), key=lambda w: -abs(w))[:3])
        for held in (ss.csr_array(a), ss.csc_matrix(a), sl.aslinearoperator(a), a):
            np.testing.assert_allclose(np.asarray(nsl.eigsh(held, 3, rng=np.random.default_rng(3))[0]), want)
        np.testing.assert_allclose(np.asarray(nsl.svds(ss.csr_array(a), 3)[1]), np.sort(np.linalg.svd(a)[1])[-3:])

    def test_the_signatures(self):
        for name in ("eigsh", "eigs", "svds"):
            self.assertEqual(list(inspect.signature(getattr(nsl, name)).parameters)[:8], list(inspect.signature(getattr(sl, name)).parameters)[:8], name)


if __name__ == "__main__":
    unittest.main()
