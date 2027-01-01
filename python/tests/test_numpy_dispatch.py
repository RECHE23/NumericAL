"""NumPy's ufuncs on a Tensor (NEP 13): np.exp(t), np.add(a, t) and the operators of a NumPy array beside a Tensor
answer NumericAL's function of the ufunc's name, a Tensor with its bits; a call NumericAL does not take (out=, where=,
a dtype it does not hold or refuses, a method it has no function for) answers NumPy's, a Tensor where its dtype is one;
another array type of its own __array_ufunc__ is given its turn. Deterministic; skipped when NumPy is not importable
(CI installs it)."""
import operator
import unittest

import numerical

try:
    import numpy as np
except ImportError:
    np = None

try:
    import scipy.optimize
    import scipy.sparse
except ImportError:
    scipy = None

DTYPES = ("bool", "int64", "float32", "float64", "complex64", "complex128")


def same(test, got, expected):
    """`got` is a Tensor of `expected`'s dtype, shape and bits (NaNs where it has them)."""
    test.assertIsInstance(got, numerical.Tensor)
    expected = np.asarray(expected)
    test.assertEqual(got.dtype, expected.dtype.name)
    test.assertEqual(got.shape, expected.shape)
    test.assertEqual(np.asarray(got).tobytes(), np.ascontiguousarray(expected).tobytes())


def outcome(call, *args):
    """``call(*args)`` as a Tensor's dtype, shape and bytes, a tuple of them, or the type of what it raised."""
    try:
        with np.errstate(all="ignore"):
            result = call(*args)
    except Exception as caught:  # noqa: BLE001 (compared, not handled)
        return type(caught)
    items = result if isinstance(result, tuple) else (result,)
    return tuple((type(x).__name__, str(np.asarray(x).dtype), np.asarray(x).shape, np.asarray(x).tobytes())
                 for x in items)


def values(dtype):
    x = np.array([[0.5, -2.0, 0.0], [3.0, np.inf, -0.0]])
    if dtype == "bool":
        return x > 0
    if dtype == "int64":
        return np.array([[1, -2, 0], [3, 7, -5]])
    if dtype.startswith("complex"):  # part by part: x + 1j * y would make inf's real part 0 · inf, a NaN
        z = np.empty(x.shape, np.complex128)
        z.real, z.imag = x, x[::-1]
        return z.astype(dtype)
    return x.astype(dtype)


@unittest.skipIf(np is None, "NumPy not installed")
class UfuncsCallNumericAL(unittest.TestCase):
    def test_every_ufunc_of_a_tensor_answers_numericals_function(self):
        # np.f(t) and np.f(t, u) are numerical.f(t) and numerical.f(t, u), bit for bit, wherever NumericAL answers;
        # where it refuses the dtype with a TypeError, NumPy's answer, as a Tensor.
        names = [name for name in dir(np) if isinstance(getattr(np, name), np.ufunc) and hasattr(numerical, name)]
        self.assertGreater(len(names), 100)
        for name in names:
            ufunc = getattr(np, name)
            for dtype in DTYPES:
                t = numerical.asarray(values(dtype))
                args = (t,) * ufunc.nin
                with self.subTest(name=name, dtype=dtype):
                    direct = outcome(getattr(numerical, name), *args)
                    dispatched = outcome(ufunc, *args)
                    if direct is TypeError:
                        numpy_answer = outcome(ufunc, *(np.asarray(x) for x in args))
                        if isinstance(numpy_answer, tuple):  # a Tensor where NumPy's dtype is one
                            numpy_answer = tuple(("Tensor" if item[1] in DTYPES else item[0],) + item[1:]
                                                 for item in numpy_answer)
                        self.assertEqual(dispatched, numpy_answer)
                    else:
                        self.assertEqual(dispatched, direct)

    def test_a_numpy_arrays_operators_beside_a_tensor_answer_tensors(self):
        operators = (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod,
                     operator.pow, operator.eq, operator.ne, operator.lt, operator.ge)
        for dtype in ("int64", "float32", "float64", "complex128"):
            a = values(dtype)
            t = numerical.asarray(values(dtype)[::-1].copy())
            for op in operators:
                if dtype.startswith("complex") and op in (operator.floordiv, operator.mod, operator.lt, operator.ge):
                    continue
                with self.subTest(dtype=dtype, op=op.__name__):
                    function = getattr(numerical, {"truediv": "divide", "sub": "subtract", "mul": "multiply",
                                                   "floordiv": "floor_divide", "mod": "remainder", "pow": "power",
                                                   "eq": "equal", "ne": "not_equal", "lt": "less",
                                                   "ge": "greater_equal"}.get(op.__name__, op.__name__))
                    got, want = outcome(op, a, t), outcome(function, a, t)
                    if isinstance(got, type):  # an int64 to a negative power, a ValueError of NumPy's or of numerical's
                        self.assertTrue(isinstance(want, type) and issubclass(got, ValueError) and issubclass(want, ValueError))
                        continue
                    self.assertEqual(got, want)
                    self.assertTrue(isinstance(got, type) and issubclass(got, ValueError) or got[0][0] == "Tensor")
        m = np.arange(6.0).reshape(2, 3)
        same(self, m @ numerical.asarray(m.T.copy()), np.asarray(numerical.matmul(m, m.T.copy())))
        mask = np.array([True, False, True])
        same(self, mask & numerical.asarray([True, True, False]), mask & np.array([True, True, False]))

    def test_reductions_and_accumulations_are_numericals(self):
        x = values("float64")[:, :2]
        t = numerical.asarray(x)
        for axis in (0, 1, None):
            for keepdims in (False, True):
                with self.subTest(axis=axis, keepdims=keepdims):
                    for ufunc, function in ((np.add, numerical.sum), (np.multiply, numerical.prod),
                                            (np.maximum, numerical.max), (np.minimum, numerical.min)):
                        got = ufunc.reduce(t, axis=axis, keepdims=keepdims)
                        expected = function(t, axis=axis, keepdims=keepdims)
                        self.assertEqual(outcome(lambda: got), outcome(lambda: expected))
        b = numerical.asarray(values("bool"))
        self.assertEqual(np.logical_or.reduce(b, axis=1).tolist(), numerical.any(b, axis=1).tolist())
        self.assertEqual(np.logical_and.reduce(b).tolist(), numerical.all(b, axis=0).tolist())
        same(self, np.add.reduce(t), np.asarray(numerical.sum(t, axis=0)))  # NumPy's default axis, 0
        same(self, np.add.reduce(t, dtype="float32"), np.asarray(numerical.sum(t, axis=0, dtype="float32")))
        same(self, np.add.accumulate(t, axis=1), np.asarray(numerical.cumsum(t, axis=1)))
        same(self, np.multiply.accumulate(t), np.asarray(numerical.cumprod(t, axis=0)))


@unittest.skipIf(np is None, "NumPy not installed")
class WhatNumericALDoesNotTakeIsNumPys(unittest.TestCase):
    def test_keywords_and_methods_numerical_has_none_for(self):
        x = np.array([[1.5, -2.0], [0.25, 4.0]])
        t = numerical.asarray(x)
        mask = np.array([[True, False], [False, True]])
        cases = ((lambda f: np.add(f(x), f(x), where=mask, out=np.zeros((2, 2))), False),
                 (lambda f: np.add.reduce(f(x), axis=0, initial=10.0), True),
                 (lambda f: np.add.outer(f(x)[0], f(x)[1]), True),
                 (lambda f: np.subtract.reduce(f(x), axis=1), True),
                 (lambda f: np.maximum.accumulate(f(x), axis=0), True),
                 (lambda f: np.add(f(x), np.int8(3)), True),
                 (lambda f: np.add(f(x), x.astype(np.float16)), True),
                 (lambda f: np.multiply(f(x), f(x), dtype="float32"), True),
                 (lambda f: np.add(f(x > 0), f(x > 1)), True),  # a bool's arithmetic: NumPy's logical or
                 (lambda f: np.rint(f(x) * (1.5 + 0.5j)), True))  # a complex rint: NumericAL's takes reals
        for i, (case, a_tensor) in enumerate(cases):
            with self.subTest(i=i):
                expected = case(lambda v: v)
                got = case(lambda v: numerical.asarray(v) if isinstance(v, np.ndarray) else v)
                if a_tensor:
                    same(self, got, expected)
                else:
                    self.assertIs(type(got), np.ndarray)
                    self.assertEqual(got.tobytes(), expected.tobytes())

    def test_out_writes_into_a_numpy_array_and_refuses_a_tensor(self):
        a = np.array([1.0, 2.0, 3.0])
        t = numerical.asarray([10.0, 20.0, 30.0])
        before = a
        a += t
        self.assertIs(a, before)
        self.assertEqual(a.tolist(), [11.0, 22.0, 33.0])
        self.assertEqual(t.tolist(), [10.0, 20.0, 30.0])
        with self.assertRaises(ValueError):
            np.add(a, a, out=t)
        with self.assertRaises(ValueError):
            np.add.at(t, [0], 1.0)
        self.assertEqual(t.tolist(), [10.0, 20.0, 30.0])

    def test_another_array_type_takes_its_turn(self):
        class Other:
            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                return "other's"

        t = numerical.asarray([1.0, 2.0])
        self.assertEqual(np.add(t, Other()), "other's")
        self.assertEqual(np.add(Other(), t), "other's")


@unittest.skipIf(np is None, "NumPy not installed")
class FunctionsCallNumericAL(unittest.TestCase):
    def test_numpys_functions_of_a_tensor_answer_numericals(self):
        rng = np.random.default_rng(20261110)
        x = rng.standard_normal((4, 4))
        a = x @ x.T + 4 * np.eye(4)
        t, s = numerical.asarray(x), numerical.asarray(a)
        calls = (("sort", (t,), {}), ("sort", (t,), {"axis": 0}), ("concatenate", ([t, x],), {}),
                 ("stack", ([t, t],), {"axis": 1}), ("where", (t > 0, t, 0.0), {}), ("reshape", (t, (2, 8)), {}),
                 ("round", (t, 2), {}), ("clip", (t, -0.5, 0.5), {}), ("dot", (t, x), {}), ("transpose", (t,), {}),
                 ("mean", (t,), {"axis": 1}), ("cumsum", (t,), {"axis": 0}), ("unique", (t > 0,), {}),
                 ("einsum", ("ij,jk->ik", t, x), {}), ("argsort", (t,), {}), ("diff", (t,), {}),
                 ("linalg.solve", (s, x), {}), ("linalg.inv", (s,), {}), ("linalg.det", (s,), {}),
                 ("linalg.eigvalsh", (s,), {}), ("linalg.norm", (t,), {"axis": 0}), ("fft.fft", (t,), {}),
                 ("fft.rfft", (t,), {"axis": 0}))
        for name, args, kwargs in calls:
            with self.subTest(name=name):
                *path, last = name.split(".")
                numpy_function = getattr(getattr(np, path[0]) if path else np, last)
                numerical_function = getattr(getattr(numerical, path[0]) if path else numerical, last)
                expected = outcome(lambda: numerical_function(*args, **kwargs))
                self.assertEqual(outcome(lambda: numpy_function(*args, **kwargs)), expected)
                self.assertNotIsInstance(numpy_function(*args, **kwargs), np.ndarray)

    def test_a_dtype_is_numpys(self):
        # np.result_type answers a numpy.dtype, as of an ndarray, where numerical.result_type answers its name.
        t = numerical.asarray([1.0, 2.0], "float32")
        for args in ((t,), (t, 2.0), (t, np.ones(2)), (numerical.asarray([1, 2], "int64"), np.float32(1.0))):
            with self.subTest(args=len(args)):
                got = np.result_type(*args)
                self.assertIs(type(got), type(np.dtype(got)))
                self.assertEqual(got, np.result_type(*(np.asarray(a) if isinstance(a, numerical.Tensor) else a
                                                       for a in args)))
        self.assertEqual(np.result_type(t).kind, "f")

    def test_what_numerical_has_not_is_numpys_as_tensors(self):
        x = np.arange(12.0).reshape(3, 4)
        t = numerical.asarray(x)
        same(self, np.lib.stride_tricks.sliding_window_view(t, (2, 2)),
             np.lib.stride_tricks.sliding_window_view(x, (2, 2)))
        same(self, np.apply_along_axis(lambda v: v[::-1], 1, t), np.apply_along_axis(lambda v: v[::-1], 1, x))
        total = np.zeros(4)
        self.assertIs(np.sum(t, axis=0, out=total), total)
        self.assertEqual(total.tolist(), x.sum(axis=0).tolist())
        for function in (np.isneginf, np.isposinf):  # `out` by place: the same array, as NumPy's
            signed = numerical.asarray([1.0, -np.inf, np.inf])
            found = np.zeros(3, bool)
            self.assertIs(function(signed, found), found)
            self.assertEqual(found.tolist(), function(np.asarray(signed)).tolist())

    def test_like_and_asarray(self):
        t = numerical.asarray([1.0, 2.0])
        same(self, np.zeros(3, like=t), np.zeros(3))
        same(self, np.asarray([1.0, 2.0], like=t), np.array([1.0, 2.0]))
        self.assertIs(type(np.asarray(t)), np.ndarray)  # no dispatch: NumPy's array of it, as before
        self.assertIs(type(np.array(t)), np.ndarray)

    def test_what_makes_an_array_stays_numpy_s(self):
        for t in (numerical.asarray([[1.0, 2.0]]), numerical.asarray(3), numerical.asarray([True, False])):
            for function in (np.ravel, np.atleast_1d, np.atleast_2d, np.atleast_3d):
                found, want = function(t), function(np.asarray(t))
                self.assertIs(type(found), np.ndarray, function.__name__)
                self.assertEqual((found.dtype, found.shape, found.tolist()), (want.dtype, want.shape, want.tolist()))
        both = np.atleast_1d(numerical.asarray(1.0), 2.0)
        self.assertEqual([(type(x), x.tolist()) for x in both], [(np.ndarray, [1.0]), (np.ndarray, [2.0])])
        self.assertEqual(np.ravel(numerical.asarray([[1.0, 2.0], [3.0, 4.0]]), order="F").tolist(), [1.0, 3.0, 2.0, 4.0])

    @unittest.skipIf(scipy is None, "SciPy is not installed")
    def test_scipy_takes_a_tensor(self):
        dense = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 5.0]])
        v = numerical.asarray([1.0, 2.0, 3.0])
        for kind in ("csr", "csc", "coo", "dia", "bsr", "lil", "dok"):
            matrix = getattr(scipy.sparse, kind + "_array")(dense)
            for found in (matrix @ v, matrix.dot(v)):
                self.assertEqual(np.asarray(found).tolist(), (dense @ np.asarray(v)).tolist(), kind)
        found = scipy.optimize.least_squares(lambda x: np.asarray(x) - 1.0, v).x
        np.testing.assert_allclose(np.asarray(found), np.ones(3))

    def test_another_array_type_takes_its_turn(self):
        class Other:
            def __array_function__(self, func, types, args, kwargs):
                return "other's"

        t = numerical.asarray([1.0, 2.0])
        self.assertEqual(np.concatenate([t, Other()]), "other's")


if __name__ == "__main__":
    unittest.main()
