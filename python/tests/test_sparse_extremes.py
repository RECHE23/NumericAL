"""numerical.sparse where a sum, a square or a threshold leaves its range: diagonals and shapes at the ends of int64, matrices of every
scale, shifts at an eigenvalue, and what a change to one array must not do to another."""

import io
import itertools
import math
import operator
import subprocess
import sys
import textwrap
import unittest

import numerical as nl
from numerical.sparse import coo_array, csr_array, dia_array, kron, load_npz, save_npz
from numerical.sparse.linalg import ArpackNoConvergence, eigs, eigsh, norm, svds

try:
    import numpy as np
except ImportError:
    np = None
try:
    import scipy.sparse as scipy_sparse
    import scipy.special as scipy_special
except ImportError:
    scipy_sparse = scipy_special = None

FORMATS = ("csr", "csc", "coo", "bsr", "dia")


def ours(x, form):
    return getattr(sys.modules["numerical.sparse"], form + "_array")(x)


def drawn(rows, cols, seed):
    """Numbers in [-1, 1), the same at each call."""
    state, values = seed + 1, []
    for _ in range(rows * cols):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        values.append((state >> 11) * 2.0**-52 - 1.0)
    return nl.reshape(nl.asarray(values), (rows, cols))


def laplacian(n, seed):
    """Of a weighted graph, connected: singular, its least eigenvalue 0."""
    w = nl.abs(drawn(n, n, seed)) * (nl.abs(drawn(n, n, seed + 1)) < 0.15)
    w = nl.triu(w, 1) + nl.diag(nl.abs(drawn(1, n - 1, seed + 2))[0] + 0.1, 1)
    w = w + w.T
    return nl.diag(nl.sum(w, axis=0)) - w


def close(a, b, atol):
    return a.shape == b.shape and nl.max(nl.abs(a - b)).item() <= atol


class Diagonals(unittest.TestCase):
    def test_offsets_at_and_past_the_matrix(self):
        for m, n in ((3, 3), (2, 5), (5, 2)):
            for k in (-2**62, -m - 1, -m, 1 - m, 0, n - 1, n, n + 1, 2**62):
                with self.subTest(shape=(m, n), offset=k):
                    a = dia_array(([[2.0, 3.0, 4.0, 5.0, 6.0]], [k]), shape=(m, n))
                    dense = [[2.0 + j if j - i == k else 0.0 for j in range(n)] for i in range(m)]
                    self.assertEqual(a.toarray().tolist(), dense)
                    self.assertEqual(a.T.toarray().tolist(), nl.transpose(nl.asarray(dense)).tolist())
                    self.assertEqual(a.nnz, sum(v != 0 for row in dense for v in row))
                    x = nl.arange(1.0, n + 1)
                    self.assertEqual((a @ x).tolist(), (nl.asarray(dense) @ x).tolist())
                    self.assertEqual((a @ dia_array(nl.eye(n))).toarray().tolist(), dense)
                    self.assertEqual((dia_array(nl.eye(m)) @ a).toarray().tolist(), dense)
                    file = io.BytesIO()
                    save_npz(file, a)
                    file.seek(0)
                    self.assertEqual(load_npz(file).toarray().tolist(), dense)

    def test_an_offset_past_the_range_is_refused(self):
        for k in (-2**63, 1 - 2**63, 2**63 - 1):
            with self.assertRaises(ValueError):
                dia_array(([[1.0]], [k]), shape=(5000, 1))


class Ranges(unittest.TestCase):
    def test_positions_past_int64_are_refused(self):
        k = 10**10
        a = coo_array(([1.0], ([k - 1], [k - 1])), shape=(k, k))
        self.assertRaises(OverflowError, a.reshape, (k // 2, 2 * k))
        self.assertRaises(OverflowError, kron, a, a)
        with self.assertRaisesRegex(OverflowError, rf"shape \({2**63}, 1\)"):
            kron(coo_array((2**62, 1)), [[1.0], [1.0]])
        self.assertEqual(kron(coo_array((2**62, 1)), [[1.0]]).shape, (2**62, 1))

    @unittest.skipIf(scipy_sparse is None, "SciPy is not installed")
    def test_uint64_is_read_as_a_dense_array_s(self):
        x = np.array([[2**64 - 1, 0], [0, 1]], np.uint64)
        for form in FORMATS:
            for a in (ours(x, form), ours(getattr(scipy_sparse, form + "_array")(x), form)):
                self.assertEqual((a.dtype, a.toarray().tolist()), ("float64", [[2.0**64, 0.0], [0.0, 1.0]]))


class Apart(unittest.TestCase):
    def test_a_copy_does_not_change_the_original(self):
        for form in FORMATS:
            a = ours([[3.0, 0.0], [0.0, 3.0]], form)
            copies = [a.reshape((2, 2), copy=True), a.transpose(copy=True), a.copy()]
            copies += [a.sorted_indices()] if hasattr(a, "sorted_indices") else []
            for b in copies:
                self.assertIsNot(b, a)
                b.setdiag(9.0)
                self.assertEqual(a.toarray().tolist(), [[3.0, 0.0], [0.0, 3.0]], form)
        line = coo_array([1.0, 0.0])
        self.assertIsNot(line.transpose(copy=True), line)
        self.assertIsNot(line.reshape(2, copy=True), line)


@unittest.skipIf(np is None, "NumPy is not installed")
class Indexing(unittest.TestCase):
    def test_masks_ellipses_and_new_axes_as_numpy(self):
        dense = np.arange(1.0, 11).reshape(2, 5)
        wide, tall = np.array([1, 0, 1, 0, 1], bool), np.array([1, 0], bool)
        keys = [(..., wide), (..., tall), (tall, ...), (tall,), (tall, wide), (slice(None), wide), (tall, slice(1, 3)), (dense > 3,), (..., dense > 3),
                (dense > 3, ...), ([0, 1], [0, 1], None), (None, [0, 1], [0, 1]), ([0, 1], None, [0, 1]), (..., [0, 1], [0, 1]), (None, dense > 3),
                ([1], [2, 3]), ([[0], [1]], [1, 2]), (0, None, ...), (..., None, 0), (None, 1, [0, 2]), (1, None, [0, 2]), (..., wide, None),
                (None, [[0, 1]], [[0, 1]])]

        def read(x, key):
            try:
                found = x[key]
            except IndexError:
                return None
            return np.asarray(found.toarray() if hasattr(found, "toarray") else found)
        for form, key in itertools.product(("csr", "csc", "coo"), keys):
            with self.subTest(form=form, key=key):
                want, got = read(dense, key), read(ours(dense, form), key)
                if want is None or want.ndim > 2:
                    self.assertIsNone(got)
                else:
                    self.assertEqual((got.shape, got.tolist()), (want.shape, want.tolist()))


@unittest.skipIf(scipy_sparse is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):
    def test_every_operator_on_either_side(self):
        p, q = np.array([[5.0, 0.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [2.0, 0.0]])
        operators = [operator.add, operator.sub, operator.mul, operator.matmul, operator.eq, operator.ne, operator.lt, operator.gt, operator.le,
                     operator.ge]
        for f, g, op in itertools.product(FORMATS, FORMATS, operators):
            a, b = getattr(scipy_sparse, f + "_array")(p), ours(q, g)
            with self.subTest(scipy=f, ours=g, op=op.__name__):
                self.assertEqual(np.asarray(op(a, b).toarray()).tolist(), op(p, q).tolist())
                self.assertEqual(np.asarray(op(b, a).toarray()).tolist(), op(q, p).tolist())

    def test_a_ufunc_that_is_not_numpy_s_keeps_its_own_answer(self):
        t = nl.asarray([0.1, 1.0, 2.0, 3.3])
        for name in ("cbrt", "exp2", "expm1", "i0", "log1p", "round"):
            ufunc = getattr(scipy_special, name)
            self.assertEqual(ufunc(t).tolist(), ufunc(np.asarray(t)).tolist(), name)
        other = np.frompyfunc(lambda x: 7.0 * x, 1, 1)
        self.assertEqual([float(x) for x in other(t)], [float(x) for x in other(np.asarray(t))])

    def test_scipy_half_imported_by_another_thread(self):
        code = """
            import math, sys, types
            for name in ("scipy", "scipy.integrate", "scipy.interpolate"):
                sys.modules[name] = types.ModuleType(name)
            from numerical.integrate import quad
            from numerical.interpolate import PPoly
            assert abs(quad(math.sin, 0, 1)[0] - 0.4596976941318602) < 1e-12
            assert float(PPoly([[1.0, 2.0]], [0.0, 1.0, 2.0])(0.5)) == 1.0
        """
        done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": ":".join(sys.path)})
        self.assertEqual(done.returncode, 0, done.stderr)


class NearAnEigenvalue(unittest.TestCase):
    """The transformed eigenvalue of one at `sigma` is 1e15 times the others: each is held to itself."""

    def pairs(self, a, k, sigma, atol, **given):
        whole = nl.linalg.eigvalsh(a if "M" not in given else nl.linalg.solve(nl.linalg.cholesky(given["M"]), nl.linalg.solve(nl.linalg.cholesky(given["M"]), a).T))
        want = sorted(sorted(whole.tolist(), key=lambda v: abs(v - sigma))[:k])
        values, vectors = eigsh(csr_array(a), k, sigma=sigma, **{n: csr_array(m) for n, m in given.items()})
        far = [nl.asarray(sorted(abs(v - sigma) for v in side)) for side in (values.tolist(), want)]  # as near: of two on either side, any will do
        self.assertTrue(close(*far, atol), (values, want))
        beside = vectors if "M" not in given else given["M"] @ vectors
        self.assertLessEqual(nl.max(nl.abs(a @ vectors - beside * values)).item(), atol)

    def test_a_singular_laplacian(self):
        for seed in range(12):
            a = laplacian(60, seed)
            for sigma in (0.0, -1e-12):
                with self.subTest(seed=seed, sigma=sigma):
                    try:
                        self.pairs(a, 4, sigma, 1e-9)
                    except RuntimeError as error:  # a last pivot that comes to exactly zero is refused, as SciPy's
                        self.assertTrue(sigma == 0 and "singular" in str(error), error)

    def test_a_shift_at_a_computed_eigenvalue(self):
        for seed in range(6):
            a = laplacian(40, seed)
            try:
                self.pairs(a, 3, nl.linalg.eigvalsh(a)[7].item(), 1e-8)
            except RuntimeError as error:
                self.assertIn("singular", str(error))
        self.pairs(nl.diag(nl.arange(1.0, 9.0)), 2, 3.000000000000001 + 1e-9, 1e-8)

    def test_beside_a_repeated_eigenvalue(self):
        for seed in range(40):
            n = 20 + seed
            q = nl.linalg.qr(drawn(n, n, seed))[0]
            each = nl.round(3.0 * drawn(1, n, seed + 9)[0])
            a = (q * each) @ q.T
            a = (a + a.T) / 2
            for off in (3e-12, -1e-12, 1e-9):
                try:
                    self.pairs(a, 6, each[4].item() + off, 1e-6)
                except (RuntimeError, ArpackNoConvergence) as error:
                    self.assertTrue("singular" in str(error) or isinstance(error, ArpackNoConvergence), error)

    def test_single_precision_and_a_mass_matrix(self):
        a = laplacian(40, 3)
        self.pairs(a.astype("float32"), 3, -1e-6, 2e-3)
        self.pairs(a, 3, -1e-12, 1e-8, M=nl.diag(nl.arange(1.0, 41.0) / 20))


class EveryScale(unittest.TestCase):
    """The lengths are square roots of sums of squares: past the range of those too, the answer is the same but for the scale."""

    SCALES = {"float32": (1e-30, 1e-18, 1e-12, 1e9, 1e15, 1e30), "float64": (1e-250, 1e-160, 1e-80, 1e80, 1e160, 1e250)}

    def test_singular_values_and_norm(self):
        g = drawn(60, 45, 5)
        want = nl.linalg.svdvals(g)
        for dtype, scales in self.SCALES.items():
            for scale in scales:
                with self.subTest(dtype=dtype, scale=scale):
                    a = csr_array((g * scale).astype(dtype))
                    self.assertAlmostEqual(norm(a, 2).item() / scale / want[0].item(), 1.0, places=4)
                    u, s, vh = svds(a, 2)
                    self.assertTrue(close(s.astype("float64") / scale, want[:2][::-1], 1e-4))
                    self.assertTrue(close((u.astype("float64") * (s.astype("float64") / scale)) @ vh.astype("float64") @ vh.astype("float64").T, g @ vh.astype("float64").T, 1e-3))

    def test_eigenvalues(self):
        g = drawn(50, 50, 6)
        g = g + g.T
        want = nl.asarray(sorted(sorted(nl.linalg.eigvalsh(g).tolist(), key=abs)[-2:]))
        for dtype, scales in self.SCALES.items():
            for scale in scales:
                with self.subTest(dtype=dtype, scale=scale):
                    a = csr_array((g * scale).astype(dtype))
                    self.assertTrue(close(eigsh(a, 2, return_eigenvectors=False).astype("float64") / scale, want, 1e-4))
                    found = nl.sort(nl.real(eigs(a, 2, return_eigenvectors=False)).astype("float64") / scale)
                    self.assertTrue(close(found, want, 1e-4))

    def test_a_start_the_matrix_takes_to_zero(self):
        a = nl.diag(nl.asarray([0.0, *(1e200 * v for v in range(1, 30))]))
        self.assertTrue(close(eigsh(csr_array(a), 2, v0=nl.eye(30)[0], return_eigenvectors=False) / 1e200, nl.asarray([28.0, 29.0]), 1e-8))


class LeastSingularValues(unittest.TestCase):
    def spread(self, rows, cols, condition, seed, dtype):
        u, v = nl.linalg.qr(drawn(rows, cols, seed))[0], nl.linalg.qr(drawn(cols, cols, seed + 1))[0]
        return ((u * nl.geomspace(1.0 / condition, 1.0, cols)) @ v.T).astype(dtype)

    def test_the_left_vectors_are_orthonormal(self):
        for dtype, condition in (("float32", 1e3), ("float32", 1e5), ("float64", 1e3), ("float64", 1e10)):
            for seed in range(20):
                a = self.spread(30, 15, condition, seed, dtype)
                try:
                    u, _, _ = svds(csr_array(a), 3, which="SM")
                except ArpackNoConvergence:
                    continue
                self.assertTrue(close(u.T @ u, nl.eye(3, dtype=dtype), 200 * nl.finfo(dtype).eps), (dtype, condition, seed))

    def test_values_right_or_refused(self):
        a = 100.0 * self.spread(120, 60, 1e3, 4, "float64")
        want = nl.linalg.svdvals(a)[-3:][::-1]
        try:
            found = svds(csr_array(a.astype("float32")), 3, which="SM", return_singular_vectors=False)
        except ArpackNoConvergence:
            return
        self.assertTrue(close(found.astype("float64"), want, math.sqrt(nl.finfo("float32").eps) * 100))


class ARepeatedEigenvalue(unittest.TestCase):
    def test_a_shift_beside_a_repeated_eigenvalue_keeps_its_bound(self):
        for dtype, bound, away in (("float64", 2.0**-26, 6e-13), ("float32", 2.0**-11.5, 1e-7)):
            for n in (12, 41, 50):
                q = nl.qr(drawn(n, n, 7 * n))[0]
                spectrum = nl.asarray([float(i // 3 % 7 - 3) for i in range(n)])
                a = ((q * spectrum) @ q.T).astype(dtype)
                a = (a + a.T) / 2
                for sigma in (-3.0, 1.0):
                    w, v = eigsh(a, 4, sigma=sigma * (1 + away))
                    left = a.astype("float64") @ v.astype("float64") - v.astype("float64") * w.astype("float64")
                    self.assertLessEqual(max(nl.linalg.norm(left[:, j]).item() for j in range(4)), 1.01 * 3 * bound)
                    self.assertLess(max(min(abs(x - s) for s in spectrum.tolist()) for x in w.tolist()), 1e-12 if dtype == "float64" else 1e-4)

    def test_the_nearest_are_the_caller_s(self):
        """A shift moved off an eigenvalue: those kept are the nearest to the one given, copies of one past it too."""
        for dtype, away, off in (("float32", 3e-3, 1e-6), ("float64", 1e-6, 1e-14)):
            for above in ([3 + away], [3 + away] * 4, [3 + away] * 9):
                for flip in (1.0, -1.0):
                    spectrum = [flip * v for v in [1.0, 2.0, *above, *(10.0 * (i + 1) for i in range(8))]]
                    a = csr_array(nl.diag(spectrum).astype(dtype))
                    w, v = eigsh(a, 2, sigma=flip * (2.0 + off))
                    self.assertEqual([round(abs(x), 4) for x in sorted(w.tolist(), key=abs)], [1.0, 2.0])
                    self.assertTrue(close(v.T @ v, nl.eye(2), 1e-5))

    def test_a_mass_matrix_of_any_scale(self):
        n = 60
        beside = nl.eye(n, k=1) + nl.eye(n, k=-1)
        stiffness, mass = 2 * nl.eye(n) - beside, (4 * nl.eye(n) + beside) / 6
        # The matrices share their vectors, sines: the eigenvalues are quotients of theirs.
        cosines = [math.cos(math.pi * j / (n + 1)) for j in range(1, 5)]
        want = [6 * (1 - c) / (2 + c) for c in cosines]
        for dtype, near, scales in (("float64", 1e-10, (1.0, 1e-12, 1e-16, 1e-20, 1e16)), ("float32", 1e-4, (1.0, 1e-7, 1e-10, 1e6))):
            for scale in scales:
                w, v = eigsh(csr_array(stiffness.astype(dtype)), 4, M=csr_array((mass * scale).astype(dtype)), sigma=0.0)
                for got, exact in zip(w.tolist(), want):
                    self.assertLess(abs(got * scale / exact - 1), near, (dtype, scale))
                self.assertTrue(close(v.T @ ((mass * scale).astype(dtype) @ v), nl.eye(4), 1e-3))

    def test_masses_of_many_orders_of_magnitude(self):
        for dtype, most, near in (("float64", 12.0, 1e-8), ("float32", 6.5, 1e-3)):
            for seed in range(20):
                n = 15 + seed
                a = drawn(n, n, seed)
                a = (a + a.T).astype(dtype)
                masses = nl.asarray([10.0 ** (-most * ((7 * i) % n) / (n - 1)) for i in range(n)]).astype(dtype)
                by = 1 / nl.sqrt(masses.astype("float64"))  # D⁻¹ᐟ² A D⁻¹ᐟ² has the same eigenvalues
                whole = nl.linalg.eigvalsh(a.astype("float64") * by * by.reshape(n, 1)).tolist()
                sigma = 1.01 * whole[-1]
                w, _ = eigsh(csr_array(a), 2, M=csr_array(nl.diag(masses)), sigma=sigma)
                for got, exact in zip(w.tolist(), sorted(sorted(whole, key=lambda x: abs(x - sigma))[:2])):
                    self.assertLess(abs(got - exact), near * whole[-1], (dtype, seed))

    def test_a_complex_shift_in_single_precision(self):
        for seed in range(60):
            n = 5 + seed % 4
            q = nl.linalg.qr(drawn(n, n, seed))[0]
            kept = nl.diag((drawn(1, n, seed + 7)[0] > 0).astype("float64"))
            a = (q @ kept @ q.T).astype("float32")
            found = eigs(csr_array(a), 2, sigma=0.3 + 0.4j, return_eigenvectors=False).tolist()
            for v in found:
                self.assertTrue(math.isfinite(abs(v)) and min(abs(v), abs(v - 1)) < 1e-2, (seed, found))



class DamagedFiles(unittest.TestCase):
    def test_a_changed_bit_raises_what_the_docstring_names(self):
        file = io.BytesIO()
        save_npz(file, csr_array(nl.arange(30.0).reshape(5, 6)))
        whole, state, refused = file.getvalue(), 7, 0
        for _ in range(1500):
            state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
            damaged = bytearray(whole)
            damaged[(state >> 20) % len(whole)] ^= 1 << ((state >> 60) % 8)
            try:
                load_npz(io.BytesIO(bytes(damaged)))
            except (OSError, ValueError):
                refused += 1
        self.assertGreater(refused, 500)

    def test_an_offset_no_system_addresses(self):
        class Far(io.BytesIO):  # as a 32-bit system's, past the directory
            def seek(self, offset, whence=0):
                if offset == 0 and whence == 0 and self.armed:
                    raise OverflowError("Python int too large to convert to C ssize_t")
                return super().seek(offset, whence)

        file = Far()
        file.armed = False
        save_npz(file, csr_array(nl.eye(3)))
        file.armed = True
        with self.assertRaisesRegex(ValueError, "does not contain a sparse array"):
            load_npz(file)


class AFullColumn(unittest.TestCase):
    def test_it_is_eliminated_last(self):
        n = 3000
        a = nl.sparse.diags_array([nl.arange(1.0, n + 1)], offsets=[0], shape=(n, n)) + csr_array(
            (nl.ones(n), (nl.arange(n), nl.full(n, 700))), shape=(n, n))
        for whole in (a.tocsc(), (a + a.T).tocsc()):
            factors = nl.sparse.linalg.splu(whole)
            self.assertLessEqual(factors.nnz, whole.nnz + n)  # no fill
            self.assertEqual(factors.perm_c.tolist()[700], n - 1)
            x = drawn(1, n, 3)[0]
            self.assertTrue(close(factors.solve(whole @ x), x, 1e-9))

    def test_a_transformation_that_tells_nothing_apart_is_refused(self):
        for mode in ("cayley", "buckling"):
            self.assertRaises(ValueError, eigsh, csr_array(nl.eye(8)), 2, sigma=0, mode=mode)


class SmallDifferences(unittest.TestCase):
    """What SciPy answers and these arrays did not."""

    def test_sums(self):
        twice = coo_array((nl.asarray([True, True]), (nl.asarray([0, 0]), nl.asarray([0, 0]))), shape=(1, 1))
        self.assertEqual(twice.sum(), 1)
        self.assertEqual(twice.sum(axis=0).tolist(), [1])
        endless = csr_array([[complex(math.inf, 0), 1], [complex(0, math.inf), 1]])
        self.assertEqual(endless.sum(axis=1).tolist(), [complex(math.inf, 0), complex(1, math.inf)])
        self.assertRaises(ValueError, endless.sum, axis=())

    def test_dtypes(self):
        a = csr_array(nl.eye(2, dtype="float32"))
        self.assertEqual((a * nl.ones((2, 2), dtype="bool")).dtype, "float32")
        self.assertEqual((csr_array(nl.eye(2, dtype="bool")) * nl.ones((2, 2), dtype="float32")).dtype, "float32")
        self.assertEqual((a * nl.asarray(2.0)).dtype, "float64")
        self.assertEqual((a * 2.0).dtype, "float32")

    def test_setdiag(self):
        for make, dtype, held in ((coo_array, "float64", [[1.5, 0], [0, 2.5]]), (csr_array, "int64", [[1, 0], [0, 2]])):
            a = make([[1, 0], [0, 1]])
            a.setdiag([1.5, 2.5])
            self.assertEqual((a.dtype, a.toarray().tolist()), (dtype, held))
            a = make([[1, 0], [0, 1]])
            a.setdiag(2.5)
            self.assertEqual((a.dtype, a.toarray().tolist()), ("int64", [[2, 0], [0, 2]]))

    def test_spare_room_is_left_out(self):
        a = csr_array(([1.0, 2.0, 9.0], [0, 1, 7], [0, 1, 2]), shape=(2, 2))
        self.assertEqual((a.nnz, a.toarray().tolist()), (2, [[1.0, 0.0], [0.0, 2.0]]))
        self.assertRaises(ValueError, csr_array, ([1.0], [0], [0, 1, 2]), (2, 2))

    def test_resize_prune_and_check_format(self):
        for form in ("coo", "csr", "csc", "dia", "bsr"):
            a = csr_array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]).asformat(form)
            a.resize(3, 2)
            self.assertEqual((a.format, a.shape, a.toarray().tolist()), (form, (3, 2), [[0.0, 1.0], [3.0, 4.0], [0.0, 0.0]]))
            a.resize((1, 4))
            self.assertEqual(a.toarray().tolist(), [[0.0, 1.0, 0.0, 0.0]])
            for wrong in ((3,), (-1, 2)):
                self.assertRaises(ValueError, a.resize, wrong)
        for a in (csr_array(nl.eye(2)), csr_array(nl.eye(2)).tocsc(), csr_array(nl.eye(2)).asformat("bsr")):
            a.prune()
            a.check_format()
            self.assertEqual(a.nnz, 2)

    def test_the_solvers_tell_what_they_cannot_judge(self):
        b = [1.0] * 4
        endless, vast = (nl.diag([1.0, 2.0, 3.0, 4.0]) + value * (nl.eye(4, k=1) + nl.eye(4, k=-1)) for value in (0.0, 1e200))
        broken = csr_array(([1.0, math.inf, math.inf, 2.0, 3.0, 4.0], [0, 1, 0, 1, 2, 3], [0, 2, 4, 5, 6]), shape=(4, 4))
        solvers = nl.sparse.linalg
        self.assertEqual(solvers.minres(broken, b)[1], 20)
        self.assertEqual(solvers.minres(endless, b)[1], 0)
        for solve in (solvers.minres, solvers.tfqmr):
            solve(vast, b)  # no OverflowError
        self.assertEqual(solvers.minres(vast, b)[1], 20)
        for solve in (solvers.lsqr, solvers.lsmr):
            self.assertEqual(solve(vast, b)[1], 7)
            self.assertIn(solve(endless, b)[1], (1, 2))

    def test_minres_calls_no_solution_what_it_cannot_judge(self):
        # the squares of the matrix's elements infinite, or lost below the smallest number: no estimate of its norm is left
        # to hold a residual to, and x = 0 passed for the solution
        minres = nl.sparse.linalg.minres
        for dtype, lost, kept in ((nl.float64, (1e-300, 1e-200, 1e-160, 1e155, 1e200, 1e300), (1.0, 1e100, 1e150)),
                                  (nl.float32, (1e-37, 1e-30, 1e-22, 1e20, 1e37), (1.0, 1e10, 1e18))):
            b = nl.array([1.0, 1.0], dtype=dtype)
            for scale in lost:
                a = csr_array(nl.array([[scale, 0.0], [0.0, 2 * scale]], dtype=dtype))
                with self.subTest(dtype=str(dtype), scale=scale):
                    x, info = minres(a, b, maxiter=9)
                    self.assertEqual(info, 9)
                    self.assertEqual(x.tolist(), [0.0, 0.0])
                    start = nl.array([3.0, 4.0], dtype=dtype)
                    if scale > 1:
                        self.assertEqual(minres(a, b, x0=start, maxiter=9)[1], 9)
            for scale in kept:
                a = csr_array(nl.array([[scale, 0.0], [0.0, 2 * scale]], dtype=dtype))
                with self.subTest(dtype=str(dtype), scale=scale):
                    x, info = minres(a, b)
                    self.assertEqual(info, 0)
                    self.assertTrue(nl.allclose(x * nl.array(scale, dtype=dtype), nl.array([1.0, 0.5], dtype=dtype), rtol=1e-4))
        # a matrix of zeros is judged: no x leaves a smaller residual
        x, info = minres(csr_array(nl.zeros((2, 2))), nl.array([1.0, 1.0]))
        self.assertEqual((x.tolist(), info), ([0.0, 0.0], 0))


if __name__ == "__main__":
    unittest.main()
