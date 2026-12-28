"""numerical.sparse's bsr_array and dia_array beyond what every format shares (test_sparse.py): how their data lie, the block chosen, the
formats of their sums and products, the refusals; and random_array, scipy.sparse's element for element where NumPy is installed."""

import inspect
import itertools
import random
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

BLOCKS = [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]], [[8.0, 9.0], [10.0, 11.0]]]


class Diagonals(unittest.TestCase):

    def test_how_the_data_lie(self):
        a = ns.dia_array(([[1.0, 2.0, 3.0, 9.0], [4.0, 5.0, 6.0, 9.0], [7.0, 8.0, 9.0, 9.0]], [0, 1, -2]), shape=(3, 3))
        self.assertEqual(a.toarray().tolist(), [[1.0, 5.0, 0.0], [0.0, 2.0, 6.0], [7.0, 0.0, 3.0]])  # the columns beyond are not read
        self.assertEqual((a.nnz, a.size, a.count_nonzero(), a.offsets.tolist(), a.sum().item()), (6, 6, 6, [0, 1, -2], 24.0))
        self.assertEqual(repr(a), "<DIAgonal sparse array of dtype 'float64'\n\twith 6 stored elements (3 diagonals) and shape (3, 3)>")
        self.assertEqual(a.T.toarray().tolist(), a.toarray().T.tolist())
        self.assertEqual((a.diagonal().tolist(), a.diagonal(1).tolist(), a.diagonal(-1).tolist(), a.diagonal(3).shape), ([1.0, 2.0, 3.0], [5.0, 6.0], [0.0, 0.0], (0,)))
        narrow = ns.dia_array(([[1, 2]], [1]), shape=(5, 5))  # and those missing are zero
        self.assertEqual((narrow.nnz, narrow.dtype, narrow.diagonal(1).tolist(), narrow.sum().item()), (1, "int64", [2, 0, 0, 0], 2))
        self.assertEqual((narrow @ numerical.ones(5)).tolist(), [2.0, 0.0, 0.0, 0.0, 0.0])
        outside = ns.dia_array(([[1.0, 2.0]], [7]), shape=(2, 2))
        self.assertEqual((outside.nnz, outside.toarray().tolist(), outside.T.offsets.tolist()), (0, [[0.0, 0.0], [0.0, 0.0]], [-7]))
        self.assertEqual(ns.dia_array(([1.0, 2.0], 0), shape=(2, 2)).toarray().tolist(), [[1.0, 0.0], [0.0, 2.0]])
        self.assertEqual((ns.dia_array((3, 4)).nnz, (ns.dia_array((3, 4)) @ numerical.ones(4)).tolist(), ns.dia_array((0, 3)).T.shape), (0, [0.0] * 3, (3, 0)))
        read = ns.dia_array([[0.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertEqual((read.offsets.tolist(), read.data.tolist()), ([-1, 1], [[2.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(ns.dia_array(([[0.0, 2.0]], [0]), shape=(2, 2)).tocsr().nnz, 1)  # a zero is not carried to the other formats

    def test_sums_and_products(self):
        a = ns.dia_array(([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0, 1]), shape=(3, 3))
        b = ns.dia_array(([[1.0, 1.0], [2.0, 2.0]], [-1, 1]), shape=(3, 3))
        x, y = a.toarray(), b.toarray()
        for found, want, offsets in ((a + b, x + y, [-1, 0, 1]), (b - a, y - x, [-1, 0, 1]), (a + a, 2 * x, [0, 1]), (a * b, x * y, [1]), (a @ b, x @ y, [-1, 0, 1]),
                                     (a.multiply(y), x * y, [0, 1])):
            self.assertEqual((found.format, found.offsets.tolist(), found.toarray().tolist()), ("dia", offsets, want.tolist()))
        self.assertEqual((a @ b.astype("complex64")).dtype, "complex128")
        self.assertEqual((a * ns.eye_array(3, k=2)).nnz, 0)
        self.assertEqual([(a + b.asformat(form)).format for form in ("csr", "csc", "coo", "bsr")], ["csr", "csc", "csr", "bsr"])
        self.assertEqual([(a @ b.asformat(form)).format for form in ("csr", "csc", "coo", "bsr")], ["csr"] * 4)
        apart = ns.eye_array(3, k=2) @ ns.eye_array(3, k=2)  # no diagonal of theirs meets another in the matrix
        self.assertEqual((apart.format, apart.nnz, apart.toarray().tolist()), ("dia", 0, [[0.0] * 3] * 3))
        self.assertEqual((ns.eye_array(2, 5) @ ns.eye_array(5, 4, k=1)).toarray().tolist(), [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])

    def test_the_same_bits_on_any_number_of_threads(self):
        n = 60000
        a = ns.diags_array([numerical.sin(numerical.arange(float(n - abs(k)))) for k in (0, 1, -1, 300, -300)], offsets=[0, 1, -1, 300, -300])
        x = numerical.cos(numerical.arange(float(n)))
        wide = numerical.stack([x, 2 * x, x * x], axis=1)
        blocks = a.tobsr((3, 2))
        threads, found = numerical.get_num_threads(), []
        try:
            for count in (1, 4):
                numerical.set_num_threads(count)
                found.append([m @ v for m in (a, blocks) for v in (x, wide)])
        finally:
            numerical.set_num_threads(threads)
        for one, many in zip(*found):
            self.assertTrue(numerical.array_equal(one, many))
        self.assertTrue(bool(numerical.allclose(found[0][0], a.tocsr() @ x, rtol=1e-13, atol=1e-13)))
        self.assertTrue(numerical.array_equal(found[0][2], a.tocsr() @ x))  # a row's sum in the order of its elements, as csr_array's
        self.assertTrue(numerical.array_equal(found[0][3][:, 0], found[0][2]))

    def test_refusals(self):
        with self.assertWarnsRegex(ns.SparseEfficiencyWarning, "with 101 diagonals is inefficient") as told:
            ns.csr_array(numerical.ones((51, 51))).todia()
        self.assertEqual(told.filename, __file__)
        for build, message in ((lambda: ns.dia_array(([[1.0]], [0])), "expected a shape"), (lambda: ns.dia_array(([1.0], [0], [1]), shape=(1, 1)), "unrecognized form"),
                               (lambda: ns.dia_array(([[1.0], [2.0]], [0, 0]), shape=(1, 1)), "duplicate values"), (lambda: ns.dia_array(([[1.0]], [0, 1]), shape=(1, 1)), "does not match"),
                               (lambda: ns.dia_array(([[[1.0]]], [0]), shape=(1, 1)), "data array must have rank 2"), (lambda: ns.dia_array(([[1.0]], [[0]]), shape=(1, 1)), "offsets array must have rank 1"),
                               (lambda: ns.dia_array([1.0]), "don't support 1D input"), (lambda: ns.csr_array([1.0]).todia(), "Cannot convert a 1d"),
                               (lambda: ns.dia_array(([[1.0]], [0]), shape=(1,)), "must be a 2-tuple"), (lambda: setattr(ns.eye_array(2), "data", [1.0]), "of the shape of the elements stored")):
            with self.assertRaisesRegex(ValueError, message):
                build()


class Blocks(unittest.TestCase):

    def test_how_the_blocks_lie(self):
        a = ns.bsr_array((BLOCKS, [0, 2, 1], [0, 2, 3]), shape=(4, 6))
        dense = [[0.0, 1.0, 0.0, 0.0, 4.0, 5.0], [2.0, 3.0, 0.0, 0.0, 6.0, 7.0], [0.0, 0.0, 8.0, 9.0, 0.0, 0.0], [0.0, 0.0, 10.0, 11.0, 0.0, 0.0]]
        self.assertEqual((a.toarray().tolist(), a.blocksize, a.nnz, a.size, a.count_nonzero()), (dense, (2, 2), 12, 12, 11))
        self.assertEqual(repr(a), "<Block Sparse Row sparse array of dtype 'float64'\n\twith 12 stored elements (blocksize=2x2) and shape (4, 6)>")
        self.assertEqual(ns.bsr_array((BLOCKS, [0, 2, 1], [0, 2, 3])).shape, (4, 6))
        self.assertTrue(a.has_canonical_format and a.has_sorted_indices and a.sorted_indices() is not a)
        scrambled = ns.bsr_array((BLOCKS, [2, 0, 1], [0, 2, 3]), shape=(4, 6))  # put in order
        self.assertEqual((scrambled.indices.tolist(), scrambled.data[0].tolist()), ([0, 2, 1], BLOCKS[1]))
        twice = ns.bsr_array((BLOCKS, [2, 2, 1], [0, 2, 3]), shape=(4, 6))  # and summed
        self.assertEqual((twice.indptr.tolist(), twice.indices.tolist(), twice.data[0].tolist()), ([0, 1, 2], [2, 1], [[4.0, 6.0], [8.0, 10.0]]))
        turned = a.T
        self.assertEqual((turned.format, turned.blocksize, turned.indices.tolist(), turned.toarray().tolist()), ("bsr", (2, 2), [0, 1, 0], a.toarray().T.tolist()))
        self.assertEqual((ns.bsr_array(a).blocksize, ns.bsr_array(a, blocksize=(1, 3)).blocksize, a.copy().blocksize, a.tobsr((4, 6)).data.shape), ((2, 2), (1, 3), (2, 2), (1, 4, 6)))
        self.assertEqual((a.astype("float32").dtype, ns.bsr_array(a, dtype=bool).dtype), ("float32", "bool"))
        read = ns.bsr_array(([1.0, 2.0, 3.0], ([0, 1, 1], [2, 0, 0])), shape=(2, 4), blocksize=(1, 2))
        self.assertEqual((read.indices.tolist(), read.data.tolist()), ([1, 0], [[[1.0, 0.0]], [[5.0, 0.0]]]))
        empty = ns.bsr_array((6, 4), blocksize=(3, 2))
        self.assertEqual((empty.blocksize, empty.indptr.tolist(), empty.T.blocksize, (empty @ numerical.ones(4)).tolist()), ((3, 2), [0, 0, 0], (2, 3), [0.0] * 6))
        self.assertEqual(ns.bsr_array((6, 4)).blocksize, (1, 1))
        a.setdiag(1.0)
        self.assertEqual(a.blocksize, (2, 2))

    def test_the_block_chosen(self):
        for side, want in ((2, 2), (3, 3), (4, 4), (5, 1), (6, 6), (8, 4), (12, 6)):
            self.assertEqual(ns.bsr_array(numerical.ones((side, side))).blocksize, (want, want))
        for side in (2, 3, 4, 6):
            pattern = numerical.asarray([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
            self.assertEqual(ns.csr_array(numerical.kron(pattern, numerical.ones((side, side)))).tobsr().blocksize, (side, side))
        three = numerical.kron(numerical.asarray([[1.0, 0.0], [0.0, 0.0]]), numerical.ones((3, 3)))
        self.assertEqual((ns.csc_array(three).tobsr().blocksize, ns.csr_array((4, 4)).tobsr().blocksize), ((3, 3), (1, 1)))
        self.assertEqual(ns.eye_array(4).tobsr().blocksize, (1, 1))

    def test_formats_of_the_answers(self):
        a, eye = ns.bsr_array((BLOCKS, [0, 1, 1], [0, 2, 3]), shape=(4, 4)), ns.eye_array(4)
        for other in (eye, eye.tocsr(), eye.tocsc(), eye.tocoo(), eye.tobsr()):
            self.assertEqual([(f.format, f.blocksize) for f in (a + other, a - other, a * other)], [("bsr", (2, 2))] * 3)
            self.assertEqual(((a @ other).format, (a @ other).blocksize), ("bsr", (2, 1)))
            self.assertEqual((a @ other).toarray().tolist(), a.toarray().tolist())
        self.assertEqual(((a @ a).blocksize, (a.tocsr() @ a).format, (a != eye).format), ((2, 2), "csr", "csr"))
        self.assertEqual((a @ ns.coo_array([1.0, 0.0, 0.0, 1.0])).toarray().tolist(), (a @ [1.0, 0.0, 0.0, 1.0]).tolist())
        self.assertEqual([ns.kron(eye, [[1.0, 2.0]], form).format for form in (None, "bsr", "csr")], ["bsr", "bsr", "csr"])
        self.assertEqual(ns.kron(eye, [[1.0, 2.0]]).toarray().tolist(), numerical.kron(numerical.eye(4), numerical.asarray([[1.0, 2.0]])).tolist())
        self.assertEqual((ns.kron(eye, [[1.0, 0.0, 0.0]]).format, ns.kron(eye, [[0.0]]).format, ns.kron(eye, [[1.0, 0.0]]).format), ("coo", "coo", "bsr"))
        self.assertEqual([ns.hstack([m, m]).format for m in (a, eye, eye.tocsr())], ["coo", "coo", "csr"])

    def test_refusals(self):
        for build, message in ((lambda: ns.bsr_array((6, 4), blocksize=(4, 2)), "multiple of blocksize"), (lambda: ns.eye_array(6).tobsr((4, 2)), r"invalid blocksize \(4, 2\)"),
                               (lambda: ns.bsr_array((6, 4), blocksize=(0, 2)), "invalid blocksize"), (lambda: ns.bsr_array((6, 4), blocksize=3), "invalid blocksize 3"),
                               (lambda: ns.bsr_array((6, 4), blocksize=(1, 2, 3)), "invalid blocksize"), (lambda: ns.bsr_array([1.0, 2.0]), "don't support 1D input"),
                               (lambda: ns.csr_array([1.0]).tobsr(), "Cannot convert a 1d"), (lambda: ns.bsr_array((BLOCKS, [0, 2, 1], [0, 2, 3]), shape=(6, 6)), r"size \(3\) should be \(4\)"),
                               (lambda: ns.bsr_array((BLOCKS, [0, 2, 1], [0, 2, 3]), shape=(4, 5)), "multiple of blocksize"), (lambda: ns.bsr_array((BLOCKS, [0, 2, 1], [1, 2, 3]), shape=(4, 6)), "rise from 0"),
                               (lambda: ns.bsr_array((BLOCKS, [0, 3, 1], [0, 2, 3]), shape=(4, 6)), "outside the shape"), (lambda: ns.bsr_array((BLOCKS, [0, 2], [0, 2, 3]), shape=(4, 6)), "the same size"),
                               (lambda: ns.bsr_array((BLOCKS, [0, 2, 1], [0, 2, 3]), blocksize=(1, 2)), r"mismatching blocksize=\(1, 2\) vs \(2, 2\)"),
                               (lambda: ns.bsr_array((BLOCKS[0], [0, 1], [0, 2])), "must be 3-dimensional"), (lambda: ns.bsr_array((numerical.ones((1, 0, 2)), [0], [0, 1])), "invalid blocksize")):
            with self.assertRaisesRegex(ValueError, message):
                build()


class Drawn(unittest.TestCase):

    def test_what_is_drawn(self):
        for rng in (random.Random(1), 5, None):
            a = ns.random_array((30, 40), density=0.1, rng=rng)
            self.assertEqual((a.format, a.shape, a.nnz, a.dtype, a.tocsr().nnz), ("coo", (30, 40), 120, "float64", 120))
            self.assertTrue(bool(numerical.all((a.data >= 0) & (a.data < 1))))
        for dtype in ("float32", "complex128", "int64"):
            a = ns.random_array((9,), density=0.5, rng=random.Random(2), dtype=dtype)
            self.assertEqual((a.nnz, a.dtype, a.shape), (4, dtype, (9,)))
        self.assertTrue(numerical.any(numerical.imag(ns.random_array((9, 9), density=0.5, rng=random.Random(2), dtype="complex128").data) != 0))
        self.assertTrue(numerical.array_equal(*(ns.random_array((20, 20), density=0.2, rng=3, format="csr").toarray() for _ in range(2))))
        ones = ns.random_array((5, 5), density=1, data_sampler=lambda size: numerical.ones(size), format="dia", dtype="float32")
        self.assertEqual((ones.format, ones.dtype, ones.toarray().tolist()), ("dia", "float32", [[1.0] * 5] * 5))
        self.assertEqual(ns.random_array((0, 3), density=1).shape, (0, 3))
        for density in (-0.1, 1.5):
            with self.assertRaisesRegex(ValueError, "density expected"):
                ns.random_array((2, 2), density=density)

    @unittest.skipIf(ss is None or np is None, "SciPy is not installed")
    def test_scipy_s_element_for_element(self):
        for shape, density, dtype in itertools.product(((30, 40), (7,), (1, 1), (0, 3)), (0, 0.01, 0.3, 1), ("float64", "float32", "complex128", "int64")):
            for rng in (lambda: 3, lambda: np.random.default_rng(5)):
                ours, theirs = (m.random_array(shape, density=density, dtype=dtype, rng=rng()) for m in (ns, ss))
                np.testing.assert_array_equal(np.asarray(ours.toarray()), theirs.toarray())


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def test_scipy_s_blocks_and_diagonals_are_taken_as_they_are(self):
        theirs = ss.bsr_array((np.asarray(BLOCKS), [0, 2, 1], [0, 2, 3]), shape=(4, 6))
        ours = ns.bsr_array(theirs)
        self.assertEqual((ours.blocksize, ours.indices.tolist(), ours.data.tolist()), ((2, 2), [0, 2, 1], BLOCKS))
        diagonal = ss.dia_array(([[1.0, 2.0, 3.0]], [1]), shape=(3, 3))
        self.assertEqual((ns.dia_array(diagonal).data.tolist(), ns.csr_array(diagonal).nnz, (ns.eye_array(3) + diagonal).nnz), ([[1.0, 2.0, 3.0]], 2, 5))

    def test_the_parts_are_the_same(self):
        dense = np.zeros((6, 6))
        dense[[0, 0, 1, 2, 3, 4, 5, 5], [0, 4, 1, 2, 3, 4, 1, 4]] = np.arange(1.0, 9.0)
        for make in (lambda m: m.dia_array(dense), lambda m: m.dia_array(dense).T, lambda m: m.diags_array([[1.0, 2.0, 4.0], [3.0]], offsets=[1, -2], shape=(3, 4)),
                     lambda m: m.eye_array(3, 4, k=1), lambda m: m.dia_array(dense) + m.eye_array(6, k=5)):
            ours, theirs = make(ns), make(ss)
            np.testing.assert_array_equal(np.asarray(ours.offsets), theirs.offsets)
            np.testing.assert_array_equal(np.asarray(ours.data), theirs.data)
        for size in ((1, 1), (2, 2), (3, 2), (6, 6), None):
            ours, theirs = (m.csr_array(dense).tobsr(size) for m in (ns, ss))
            theirs.sort_indices()
            self.assertEqual(ours.blocksize, theirs.blocksize)
            np.testing.assert_array_equal(np.asarray(ours.data), theirs.data)
            np.testing.assert_array_equal(np.asarray(ours.indices), theirs.indices)

    def test_the_signatures(self):
        for name in ("bsr_array", "dia_array"):
            self.assertEqual(list(inspect.signature(getattr(ns, name)).parameters), [p for p in inspect.signature(getattr(ss, name)).parameters if p != "self"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(list(inspect.signature(ns.random_array).parameters), ["shape", "density", "format", "dtype", "rng", "data_sampler"])


if __name__ == "__main__":
    unittest.main()
