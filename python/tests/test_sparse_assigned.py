"""numerical.sparse's lil_array and dok_array, whose elements are assigned: each assignment and each reading held to a dense twin's, the
lists and the dictionary they keep, the formats of the answers, the changes in place, the refusals; and scipy.sparse's where installed."""

import copy
import inspect
import pickle
import random
import unittest

import numerical
import numerical.sparse as ns
import numerical.sparse.linalg as nsl

try:
    import numpy as np
    import scipy.sparse as ss
except ImportError:  # pragma: no cover
    np = ss = None

KINDS = (ns.lil_array, ns.dok_array)
DENSE = [[1.0, 0.0, 2.0, 0.0], [0.0, 0.0, 3.0, 0.0], [4.0, 5.0, 0.0, 0.0]]


def positions(key, extent):
    """The indices `key` stands for."""
    if isinstance(key, slice):
        return list(range(*key.indices(extent)))
    if isinstance(key, int):
        return [key % extent]
    if key and isinstance(key[0], bool):
        return [k for k, chosen in enumerate(key) if chosen]
    return [k % extent for k in key]


class Assigned(unittest.TestCase):

    def assertHolds(self, a, rows):
        self.assertEqual(a.toarray().tolist(), rows)
        self.assertEqual(a.nnz, sum(value != 0 for row in rows for value in row))
        if a.format == "lil":
            for places, values in zip(a.rows, a.data, strict=True):
                self.assertEqual((places, len(places)), (sorted(set(places)), len(values)))

    def test_one_element(self):
        for kind in KINDS:
            a = kind((3, 4))
            self.assertEqual((a.format, a.shape, a.dtype, a.nnz, a.size, a.ndim), (kind.format, (3, 4), "float64", 0, 0, 2))
            a[0, 1] = 5
            a[-1, -1] = numerical.asarray(2.5)
            a[0, 0] = [7.0]
            a[1, 1] = ns.csr_array([[4.0]])
            a[1, 1] += 1.0
            a[0, 1] = 6.0
            self.assertHolds(a, [[7.0, 6.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.5]])
            a[0, 0] = 0  # taken out, and what is not there may be
            a[2, 0] = -0.0
            a[1, 3] = float("nan")
            self.assertEqual((a.nnz, a[0, 0].item(), a[2, 3].item(), a[0, 0].dtype), (4, 0.0, 2.5, "float64"))
            self.assertNotEqual(a[1, 3].item(), a[1, 3].item())
            for dtype, given, held in (("int64", 2.7, 2), ("int64", 2**62 + 1, 2**62 + 1), ("bool", 3, True), ("float32", 0.1, numerical.asarray(0.1, dtype="float32").item()),
                                       ("complex64", 1 + 2j, 1 + 2j), ("complex128", 3, 3 + 0j)):
                a = kind((2, 2), dtype=dtype)
                a[1, 0] = given
                self.assertEqual((a.dtype, a[1, 0].item(), a[1, 0].dtype, a[0, 0].item(), a.tocsr().data.tolist(), a.tocsr().dtype), (dtype, held, dtype, 0, [held], dtype))

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_s_integers_and_numbers(self):
        for kind in KINDS:
            a = kind((3, 4))
            for i, j in np.argwhere(np.eye(3, 4) > 0):
                a[i, j] = np.float32(1.5)
            a[np.ix_([0, 2], [1, 3])] += np.ones((2, 2))
            self.assertHolds(a, [[1.5, 1.0, 0.0, 1.0], [0.0, 1.5, 0.0, 0.0], [0.0, 1.0, 1.5, 1.0]])
            self.assertEqual(a[np.int64(-1), np.int32(2)].item(), 1.5)

    def test_as_a_dense_array(self):
        draw = random.Random(27)

        def key(extent):
            return draw.choice([draw.randrange(-extent, extent), slice(None), slice(draw.randrange(-extent, extent), None, draw.choice([-2, -1, 1, 2])),
                                [draw.randrange(-extent, extent) for _ in range(draw.randrange(14))], [draw.random() < 0.5 for _ in range(extent)]])

        for turn in range(1500):
            kind, (m, n) = KINDS[turn % 2], (draw.choice([1, 2, 5]), draw.choice([1, 3, 12]))
            rows = [[draw.choice([0, 0, 1, 2, 3]) for _ in range(n)] for _ in range(m)]
            a = kind(rows)
            for _ in range(3):
                row, col = key(m), key(n)
                ups, across = positions(row, m), positions(col, n)
                paired = not isinstance(row, slice) and not isinstance(col, slice)
                if paired:
                    if len(ups) != len(across) and 1 not in (len(ups), len(across)):
                        continue
                    count = max(len(ups), len(across)) if len(ups) and len(across) else 0
                    ups, across = (line if len(line) == count else line[:1] * count for line in (ups, across))
                    pairs = list(zip(ups, across))
                    shape = (count,)
                else:
                    pairs, shape = [(i, j) for i in ups for j in across], (len(ups), len(across))
                both_integers = isinstance(row, int) and isinstance(col, int)
                read = a[row, col]
                read = read.tolist() if both_integers else read.toarray()
                self.assertEqual([read] if both_integers else numerical.reshape(read, (-1,)).tolist(), [rows[i][j] for i, j in pairs])
                values = [draw.choice([0, 0, 4, 5, 6]) for _ in pairs]
                way = draw.randrange(4)
                if both_integers or way == 0:
                    values = values[:1] * len(pairs)
                    given = values[0] if values else 7
                else:
                    given = numerical.reshape(numerical.asarray(values, dtype="int64"), shape)
                    if way > 1 and values and len(shape) == 2:
                        given = (ns.csr_array if way == 2 else ns.coo_array)(given)
                a[row, col] = given
                for (i, j), value in zip(pairs, values):
                    rows[i][j] = value
                self.assertHolds(a, rows)

    def test_broadcast_and_whole(self):
        for kind in KINDS:
            for key, value, want in (
                    (0, [1, 2, 3, 4], [[1, 2, 3, 4], DENSE[1], DENSE[2]]), ((slice(None), 0), [7, 8, 9], [[7, 0, 2, 0], [8, 0, 3, 0], [9, 5, 0, 0]]),
                    ((slice(None), 0), [[7], [8], [9]], [[7, 0, 2, 0], [8, 0, 3, 0], [9, 5, 0, 0]]), (([0, 1], slice(None)), ns.csr_array([[0, 2, 0, 4]]), [[0, 2, 0, 4], [0, 2, 0, 4], DENSE[2]]),
                    ((slice(None), slice(1, 3)), ns.csr_array([[1], [0], [3]]), [[1, 1, 1, 0], [0, 0, 0, 0], [4, 3, 3, 0]]), (0, ns.coo_array([0, 1, 0, 1]), [[0, 1, 0, 1], DENSE[1], DENSE[2]]),
                    (([0, 0], slice(None)), ns.csr_array([[1, 1, 1, 1], [0, 0, 7, 0]]), [[0, 0, 7, 0], DENSE[1], DENSE[2]]),
                    ((slice(None), [1, 1]), ns.csr_array([[1, 0], [0, 2], [3, 4]]), [[1, 0, 2, 0], [0, 2, 3, 0], [4, 4, 0, 0]]),
                    (..., 0, [[0] * 4] * 3), (..., 1, [[1] * 4] * 3), ((None, 0), 1, [[1] * 4, DENSE[1], DENSE[2]]), (slice(0, 0), 5, DENSE), (([], slice(None)), 5, DENSE),
                    (([0, 1], [0, 1]), ns.csr_array([[8, 9]]), [[8, 0, 2, 0], [0, 9, 3, 0], DENSE[2]]), (([[0], [1]], [[0, 1]]), [[1, 2], [3, 4]], [[1, 2, 2, 0], [3, 4, 3, 0], DENSE[2]]),
                    (([[0], [1]], [[0, 1]]), ns.csr_array([[6]]), [[6, 6, 2, 0], [6, 6, 3, 0], DENSE[2]])):
                a = kind(DENSE)
                a[key] = value
                self.assertHolds(a, want)
            a = kind(DENSE)
            a[a > 2] = 0
            self.assertHolds(a, [[1, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
            a[numerical.asarray(DENSE) > 2] = [7, 8, 9]
            self.assertHolds(a, [[1, 0, 2, 0], [0, 0, 7, 0], [8, 9, 0, 0]])
            a[:] = a * 2  # of itself
            a[1] = a[2]
            self.assertHolds(a, [[2, 0, 4, 0], [16, 18, 0, 0], [16, 18, 0, 0]])

    def test_refusals_change_nothing(self):
        for kind in KINDS:
            a = kind(DENSE)
            for key, value, refusal in (((0, 0), [1, 2], ValueError), (0, [1, 2, 3], ValueError), ((3, 0), 1, IndexError), ((0, -5), 1, IndexError), ((-4, 0), 1, IndexError), ((0, 4), 1, IndexError), ((0, 0, 0), 1, IndexError), ((0, 0), "x", TypeError),
                                        ((0, 0), None, TypeError), ((True, 0), 1, IndexError), ((slice(None), 0), ns.coo_array([1.0, 2.0, 3.0]), ValueError),
                                        (([0, 1], [0, 1, 2]), 1, ValueError), (([0, 1], [0, 1]), ns.csr_array([[1, 2, 3]]), ValueError), (([[0, 1]], slice(None)), 1, IndexError),
                                        ((0, 0), 1j, numerical.error)):
                with self.assertRaises(refusal):
                    a[key] = value
                self.assertHolds(a, DENSE)
            with self.assertRaisesRegex(TypeError, "constructor usage"):
                kind(([1.0], ([0], [0])))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                a.setdiag(1.0, k=4)
            with self.assertRaisesRegex(NotImplementedError, "nonzero scalar"):
                a -= 1
            for key in (([[0, 1]], slice(None)), (0, -5), (0, 4), (-4, 0), (3, 0)):
                with self.assertRaises(IndexError):
                    a[key]
        for build in (lambda: ns.lil_array([1.0]), lambda: ns.lil_array((2,)), lambda: ns.csr_array([1.0]).tolil(), lambda: ns.lil_array((2, 2)).resize(3), lambda: ns.lil_array((2, 2)).reshape(4)):
            with self.assertRaises(ValueError):
                build()
        with self.assertRaisesRegex(TypeError, "a csr_array's elements are not assigned one by one: assign a lil_array's"):
            ns.csr_array(DENSE)[0, 0] = 1

    def test_nothing_is_shared(self):
        for kind in KINDS:
            a = kind(DENSE)
            others = [kind(a), a.copy(), copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a)), a.T.T, a.reshape(3, 4, copy=True), a.tocsr(), a[:], kind(a, dtype="float64")]
            self.assertIs(a.asformat(a.format), a)
            self.assertIs(a.reshape(3, 4), a)
            a[...] = 9
            for other in others:
                self.assertEqual(other.toarray().tolist(), DENSE)
        v = ns.dok_array([1.0, 0.0])
        turned = v.T
        v[0] = 5.0
        self.assertEqual(turned.toarray().tolist(), [1.0, 0.0])

    def test_changes_in_place(self):
        dense = numerical.asarray(DENSE)
        for kind in KINDS:
            a = same = kind(DENSE)
            a += a
            a -= dense
            a += ns.csr_array(DENSE)
            a *= 3
            a /= 2
            self.assertIs(a, same)
            self.assertHolds(a, (dense * 3).tolist())
            a *= ns.csr_array(DENSE)  # no longer in place, as for SciPy's
            self.assertEqual((a is same, a.format, a.toarray().tolist()), (False, "csr", (dense * dense * 3).tolist()))
            a = kind(DENSE)
            a /= numerical.ones((3, 4))
            self.assertEqual((a.format, a.toarray().tolist()), ("coo", DENSE))
            a = kind([[3, 5]])
            a *= 0.5  # in the dtype it has
            self.assertEqual((a.dtype, a.toarray().tolist()), ("int64", [[1, 2]]))
            a = kind(DENSE)
            a.setdiag([7.0, 0.0], k=1)
            a.setdiag(6.0)
            self.assertHolds(a, [[6.0, 7.0, 2.0, 0.0], [0.0, 6.0, 0.0, 0.0], [4.0, 5.0, 6.0, 0.0]])
            a.resize(2, 6)
            self.assertHolds(a, [[6.0, 7.0, 2.0, 0.0, 0.0, 0.0], [0.0, 6.0, 0.0, 0.0, 0.0, 0.0]])
            a.resize((4, 2))
            a[3, 1] = 1.0
            self.assertHolds(a, [[6.0, 7.0], [0.0, 6.0], [0.0, 0.0], [0.0, 1.0]])
            stored = kind(ns.coo_array(([0.0, 1.0], ([0, 1], [0, 1]))))
            self.assertEqual(stored.nnz, 2)
            stored.eliminate_zeros()
            self.assertEqual((stored.nnz, stored.format), (1, kind.format))

    def test_formats_of_the_answers(self):
        dense = numerical.asarray(DENSE)
        for kind in KINDS:
            a, own = kind(DENSE), kind.format
            with self.assertWarns(ns.SparseEfficiencyWarning) as told:
                greatest = a.maximum(1)
            self.assertEqual(told.filename, __file__)
            sums = own if own == "dok" else "csr"
            for found, want, form in (
                    (a * 2, dense * 2, own), (2 * a, dense * 2, own), (a / 2, dense / 2, own), (a.T, dense.T, own), (a.conj(), dense, own), (a + 0, dense, own), (0 - a, -dense, sums), (-a, -dense, sums),
                    (a + a, dense * 2, sums), (a - a, dense - dense, "csr"), (a * a, dense * dense, "csr"), (a * dense, dense * dense, "coo"), (abs(a), dense, "csr"), (a**2, dense**2, "csr"),
                    (a.real, dense, "csr"), (a.imag, dense * 0, "csr"), (a.astype("float32"), dense, own), (greatest, numerical.maximum(dense, 1), own), (a.maximum(a), dense, "csr"), (a > 1, dense > 1, "csr"),
                    (a @ a.T, dense @ dense.T, "csr"), (a.sin(), numerical.sin(dense), "csr"), (a[1:], dense[1:], own), (a[[0, 2]], dense[numerical.asarray([0, 2])], own), (a[0], dense[0], "coo"), (a[:, 1], dense[:, 1], "coo"),
                    (a[None, 0], dense[:1], own), (a[[0, 1], [0, 2]], numerical.asarray([1.0, 3.0]), "coo"), (a[[[0], [2]], [[0, 1]]], numerical.asarray([[1.0, 0.0], [4.0, 5.0]]), own),
                    (a.tocsc(), dense, "csc"), (a.todia(), dense, "dia"), (a.tobsr(), dense, "bsr"), (a.tolil(), dense, "lil"), (a.todok(), dense, "dok"), (a.astype("float64"), dense, own),
                    (ns.hstack([a, a]), numerical.concat([dense, dense], axis=1), "coo"), (ns.tril(a), numerical.tril(dense), "coo"), (ns.eye_array(2, format=own), numerical.eye(2), own)):
                self.assertEqual((found.format, found.toarray().tolist()), (form, want.tolist()))
            for found, want in ((a + dense, dense * 2), (dense - a, dense * 0), (a @ dense.T, dense @ dense.T), (dense.T @ a, dense.T @ dense), (a.sum(axis=0), dense.sum(axis=0)),
                                (a.sum(), dense.sum()), (a.mean(axis=1), dense.mean(axis=1)), (a.diagonal(), numerical.diagonal(dense)), (a.max(), dense.max())):
                self.assertTrue(numerical.array_equal(found, want))
            self.assertEqual((a.count_nonzero(), a.argmax(), [p.tolist() for p in a.nonzero()], [r.toarray().tolist() for r in a]), (5, 9, [[0, 0, 1, 2, 2], [0, 2, 2, 0, 1]], DENSE))
            self.assertEqual(kind(DENSE, dtype=int).toarray().tolist(), [[int(x) for x in row] for row in DENSE])
        self.assertEqual((ns.dok_array(DENSE) + 1).toarray().tolist(), (dense + 1).tolist())
        self.assertEqual((ns.dok_array([[True, False]]) + 1).toarray().tolist(), [[2, 1]])
        self.assertEqual(ns.dok_array(DENSE).reshape(2, 6).format, "coo")

    def test_solvers_take_them(self):
        for kind in KINDS:
            a = kind(ns.diags_array([[4.0], [-1.0], [-1.0]], offsets=[0, 1, -1], shape=(20, 20)))
            b = a @ numerical.ones(20)
            self.assertTrue(numerical.allclose(nsl.cg(a, b, rtol=1e-12)[0], 1.0))
            self.assertTrue(numerical.allclose(nsl.spsolve(a.tocsc(), b), 1.0))
            self.assertAlmostEqual(nsl.norm(a).item(), numerical.linalg.norm(a.toarray()).item(), places=12)
            self.assertTrue(numerical.allclose(nsl.eigsh(a, 2)[0], numerical.linalg.eigvalsh(a.toarray())[-2:]))


class Lists(unittest.TestCase):

    def test_the_lists(self):
        a = ns.lil_array(DENSE)
        self.assertEqual((a.rows, a.data), ([[0, 2], [2], [0, 1]], [[1.0, 2.0], [3.0], [4.0, 5.0]]))
        self.assertEqual(repr(a), "<List of Lists sparse array of dtype 'float64'\n\twith 5 stored elements and shape (3, 4)>")
        with self.assertRaises(AttributeError):
            a.data = []
        a.rows[1].append(3)  # the caller's own to change, and read again with care
        a.data[1].append(8.0)
        self.assertEqual(a[1].toarray().tolist(), [0.0, 0.0, 3.0, 8.0])
        a.rows[1][1] = 9
        with self.assertRaises(ValueError):
            a.tocsr()

    def test_a_row(self):
        a = ns.lil_array(DENSE)
        view, own = a.getrowview(-1), a.getrow(2)
        view[0, 3] = 7.0
        view[:, 0:2] = 0
        view[0] = numerical.arange(4) + view.toarray()[0]
        self.assertEqual((a[2].toarray().tolist(), own.toarray().tolist()), ([0.0, 1.0, 2.0, 10.0], [[4.0, 5.0, 0.0, 0.0]]))
        with self.assertRaises(IndexError):
            a.getrow(3)

    def test_reshape(self):
        a, dense = ns.lil_array(DENSE), numerical.asarray(DENSE)
        self.assertEqual((a.reshape(2, -1).format, a.reshape(2, -1).toarray().tolist()), ("lil", dense.reshape(2, 6).tolist()))
        self.assertEqual(a.reshape(4, 3, order="F").toarray().tolist(), numerical.reshape(dense.T, (3, 4)).T.tolist())
        self.assertEqual([ns.lil_array(shape).tocsr().shape for shape in ((0, 3), (3, 0))], [(0, 3), (3, 0)])


class Dictionary(unittest.TestCase):

    def test_the_dictionary(self):
        a = ns.dok_array((3, 4))
        a[1, 2], a[0, 0] = 4.0, 1.0
        self.assertEqual((len(a), (1, 2) in a, (0, 1) in a, list(a.keys()), list(a.values()), list(a.items())),
                         (2, True, False, [(1, 2), (0, 0)], [4.0, 1.0], [((1, 2), 4.0), ((0, 0), 1.0)]))
        self.assertIn("Dictionary Of Keys", repr(a))
        self.assertEqual((a.get((1, 2)), a.get((-2, -2)), a.get((2, 2)), a.get((2, 2), 5)), (4.0, 4.0, 0.0, 5))
        self.assertEqual((a.setdefault((1, 2), 9), a.setdefault((2, 3), 9), a.setdefault((2, 2)), len(a)), (4.0, 9.0, None, 3))
        self.assertEqual((a.pop((2, 3)), a.pop((2, 3), None), a.popitem()), (9.0, None, ((0, 0), 1.0)))
        a.update({(0, 1): 2, (0, 2): 0})
        a.update([((2, 2), 3)])
        a.update(ns.dok_array(([[7.0]])))
        self.assertEqual(dict(a.items()), {(1, 2): 4.0, (0, 1): 2.0, (0, 2): 0.0, (2, 2): 3.0, (0, 0): 7.0})
        del a[0, 2]
        self.assertEqual(a.nnz, 4)
        with self.assertRaises(KeyError):
            del a[0, 2]
        with self.assertRaises(KeyError):
            a.pop((0, 2))
        for key in ((0, 4), (0, -1), (0,), (0, 0.5), (0, True), 1):
            with self.assertRaises(IndexError):
                a.update({(0, 3): 1.0, key: 1.0})
        with self.assertRaises(IndexError):
            a.get((3, 0))
        self.assertNotIn((0, 3), a)
        with self.assertRaises(TypeError):
            reversed(a)
        a.clear()
        self.assertEqual((a.nnz, a.toarray().tolist()), (0, [[0.0] * 4] * 3))

    def test_from_keys(self):
        self.assertEqual(ns.dok_array.fromkeys([(0, 1), (1, 0)], 3.0).toarray().tolist(), [[0.0, 3.0], [3.0, 0.0]])
        ones = ns.dok_array.fromkeys(iter([1, 3]))
        self.assertEqual((ones.dtype, ones.toarray().tolist()), ("int64", [0, 1, 0, 1]))
        with self.assertRaisesRegex(ValueError, "no position"):
            ns.dok_array.fromkeys([])

    def test_one_axis(self):
        v = ns.dok_array([1.0, 0.0, 2.0])
        self.assertEqual((v.shape, list(v.items()), v[2].item(), v[-3].item(), v[1].item(), v.T.format), ((3,), [(0, 1.0), (2, 2.0)], 2.0, 1.0, 0.0, "dok"))
        v[1] = 5
        v[[0, 0]] = [7, 8]
        v[2:] = 0
        self.assertEqual((v.toarray().tolist(), v.nnz, v[:2].format, v[:2].toarray().tolist(), v[[1, 1]].toarray().tolist()), ([8.0, 5.0, 0.0], 2, "dok", [8.0, 5.0], [5.0, 5.0]))
        v[:] = ns.coo_array([1.0, 0.0, 3.0])
        self.assertEqual((v[[[0, 1], [1, 2]]].toarray().tolist(), v[None].shape, (v @ v).item(), (v + v).format, v.tocoo().shape), ([[1.0, 0.0], [0.0, 3.0]], (1, 3), 10.0, "dok", (3,)))
        v[v.toarray() > 1] = 4
        v += [1.0, 1.0, 1.0]
        self.assertEqual(v.toarray().tolist(), [2.0, 1.0, 5.0])
        v[...] = 0
        self.assertEqual(v.nnz, 0)
        v.update({2: 3})
        self.assertEqual((v.get(2), 2 in v, v.pop(2)), (3.0, True, 3.0))
        v[1] = 1
        v.resize(1)
        self.assertEqual((v.shape, v.nnz), ((1,), 0))
        with self.assertRaises(NotImplementedError):
            v.resize(1, 1)


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def test_theirs_are_taken(self):
        for name in ("lil_array", "dok_array", "lil_matrix"):
            theirs = getattr(ss, name)(np.asarray(DENSE))
            for kind in KINDS:
                a = kind(theirs)
                a[1] = theirs[2]
                self.assertEqual(a.toarray().tolist(), [DENSE[0], DENSE[2], DENSE[2]])
            self.assertEqual((nsl.aslinearoperator(theirs) @ np.ones(4)).tolist(), [3.0, 3.0, 9.0])

    def test_the_signatures(self):
        for name in ("lil_array", "dok_array"):
            ours, theirs = getattr(ns, name), getattr(ss, name)
            self.assertEqual(list(inspect.signature(ours).parameters), [p for p in inspect.signature(theirs).parameters if p != "self"])
            own = {n for n in vars(theirs.__mro__[1]) if not n.startswith("_") and callable(getattr(theirs, n))}
            self.assertEqual({n for n in own if not hasattr(ours, n)}, set())


if __name__ == "__main__":
    unittest.main()
