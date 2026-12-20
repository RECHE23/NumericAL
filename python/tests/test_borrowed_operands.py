"""Products of NumPy arrays read where they lie (no copy into a Tensor): the same bits as the Tensors' product, and the
converting path for any array that cannot be read so."""

import math
import unittest

import numerical

try:
    import numpy as np
except ImportError:  # pragma: no cover - the CI images install NumPy
    np = None


if np is not None:
    class _Subclass(np.ndarray):
        """An ndarray subclass: read through __array_struct__, where an ndarray itself is read through its buffer."""


class Unbooled:
    """An object whose truth raises: a flag the natives must refuse, its error kept."""

    def __bool__(self):
        raise TypeError("no truth")


@unittest.skipIf(np is None, "NumPy is not installed")
class BufferAndArrayStruct(unittest.TestCase):
    """An ndarray is read through the buffer protocol, any other array (a subclass) through __array_struct__: the two
    readings give one answer, to the bit, whatever the layout, dtype and reader, and the buffer is released."""

    def arrays(self):
        rng = np.random.default_rng(8)
        base = rng.standard_normal((6, 8))
        unaligned = np.zeros(6 * 8 * 8 + 1, np.uint8)[1:].view(np.float64).reshape(6, 8)
        unaligned[...] = base
        layouts = {"C": base, "Fortran": base.T, "rows apart": base[::2], "columns apart": base[:, ::2],
                   "reversed": base[::-1, ::-1], "0-d": np.array(2.5), "empty": np.zeros((0, 3)),
                   "swapped": base.astype(">f8"), "unaligned": unaligned, "longdouble": base.astype(np.longdouble)}
        yield from layouts.items()
        for dtype in (np.complex128, np.float32, np.complex64, np.int64, np.int32, np.bool_):
            kind = np.dtype(dtype).kind
            values = base * 3 if kind in "iub" else base + 1j * base[::-1] if kind == "c" else base
            yield np.dtype(dtype).name, values.astype(dtype)

    @staticmethod
    def answers(x):
        readers = {
            "add": lambda v: numerical.add(v, v), "less": lambda v: numerical.less(v, 0.5),
            "sum": numerical.sum, "exp": numerical.exp, "norm": numerical.linalg.vector_norm,
            "matmul": lambda v: numerical.matmul(v, v.T) if v.ndim == 2 else None,
            "einsum": lambda v: numerical.einsum("ij->i", v) if v.ndim == 2 else None,
            "fft": lambda v: numerical.fft.fft(v) if v.ndim >= 1 and v.shape[-1] else None,
        }
        out = {}
        for name, read in readers.items():
            try:
                answer = read(x)
            except Exception as caught:  # the same refusal for both readings
                answer = (type(caught), str(caught))
            out[name] = answer if answer is None or isinstance(answer, tuple) else np.asarray(answer)
        return out

    def test_an_ndarray_and_a_subclass_of_it_give_one_answer(self):
        for name, x in self.arrays():
            with self.subTest(layout=name):
                plain, sub = self.answers(x), self.answers(x.view(_Subclass))
                for reader, want in sub.items():
                    got = plain[reader]
                    if isinstance(want, np.ndarray):
                        self.assertIsInstance(got, np.ndarray, reader)
                        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), reader)
                        self.assertEqual(got.tobytes(), want.tobytes(), reader)
                    else:
                        self.assertEqual(got, want, reader)

    def test_the_buffer_is_released(self):
        import sys
        x = np.random.default_rng(9).standard_normal((9, 9))
        before = sys.getrefcount(x)
        for _ in range(1000):
            numerical.add(x, x)
            numerical.matmul(x, x)
        self.assertEqual(sys.getrefcount(x), before)  # an exported buffer holds a reference to its array


@unittest.skipIf(np is None, "NumPy is not installed")
class BorrowedOperands(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def operand(self, shape, dtype):
        values = self.rng.standard_normal(shape)
        if np.dtype(dtype).kind == "c":
            values = values + 1j * self.rng.standard_normal(shape)
        return values.astype(dtype)

    def assert_same(self, got, want):
        if isinstance(want, numerical.Tensor):
            self.assertIsInstance(got, numerical.Tensor)
            self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        self.assertTrue(np.array_equal(np.asarray(got), np.asarray(want)))

    def test_every_dtype_and_rank_gives_the_tensors_bits(self):
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for m, k, n in ((1, 1, 1), (3, 4, 5), (100, 37, 1), (1, 37, 100), (129, 200, 3), (5, 0, 4)):
                for left, right in (((m, k), (k, n)), ((m, k), (k,)), ((k,), (k, n)), ((k,), (k,))):
                    with self.subTest(dtype=np.dtype(dtype).name, left=left, right=right):
                        a, b = self.operand(left, dtype), self.operand(right, dtype)
                        want = numerical.asarray(a) @ numerical.asarray(b)
                        self.assert_same(numerical.matmul(a, b), want)
                        self.assert_same(numerical.matmul(numerical.asarray(a), b), want)
                        self.assert_same(numerical.matmul(a, numerical.asarray(b)), want)
                        self.assert_same(numerical.asarray(a) @ b, want)

    def test_arrays_that_cannot_be_read_in_place_are_converted(self):
        a, b = self.operand((6, 8), np.float64), self.operand((8, 6), np.float64)
        strided = a[:, ::2]
        swapped = a.astype(">f8")
        raw = np.zeros(6 * 8 * 8 + 1, np.uint8)[1:].view(np.float64).reshape(6, 8)  # one byte off a double's alignment
        raw[...] = a
        self.assertFalse(raw.flags.aligned)
        for left, right, want in ((strided, b[::2], a[:, ::2] @ b[::2]), (swapped, b, a @ b), (raw, b, a @ b),
                                  (a.astype(np.float32), b, a.astype(np.float32).astype(np.float64) @ b)):
            with self.subTest(left=left.dtype.str, contiguous=left.flags.c_contiguous, aligned=left.flags.aligned):
                np.testing.assert_allclose(np.asarray(numerical.matmul(left, right)), want, rtol=1e-12)
        with self.assertRaises(numerical.LinAlgError):
            numerical.matmul(a, a)

    def test_strided_arrays_give_their_contiguous_copies_bits(self):
        # A small strided array is copied in C order where it is read, a large one by the converting path: either way
        # the answers of its contiguous copy, to the bit, for every reader of borrowed operands.
        for rows, cols in ((4, 31), (80, 80), (400, 400)):  # the last past the elements copied in place
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                with self.subTest(rows=rows, cols=cols, dtype=np.dtype(dtype).name):
                    whole = self.operand((2 * rows, 2 * cols), dtype)
                    strided = whole[::2, ::-2]
                    copy = np.ascontiguousarray(strided)
                    vector = self.operand((2 * cols,), dtype)[::2]
                    self.assert_same(numerical.matmul(strided, vector), numerical.matmul(copy, np.ascontiguousarray(vector)))
                    self.assert_same(numerical.matmul(vector, strided.T), numerical.matmul(np.ascontiguousarray(vector),
                                                                                           np.ascontiguousarray(copy.T)))
                    self.assertEqual(numerical.vector_norm(strided), numerical.vector_norm(copy))
                    self.assert_same(numerical.einsum("ij->j", strided), numerical.einsum("ij->j", copy))
                    if dtype in (np.float64, np.complex128) and rows == cols:
                        spread = np.zeros((2 * rows, 2 * rows), dtype)
                        spread[::2, ::2] = copy + rows * np.eye(rows)
                        square = spread[::2, ::2]  # strided, well conditioned
                        self.assert_same(numerical.solve(square, vector[:rows]),
                                         numerical.solve(np.ascontiguousarray(square), np.ascontiguousarray(vector[:rows])))

    def test_a_whole_reduction_reads_the_array_and_gives_the_tensors_bits(self):
        # sum, mean, max and min of every element of a NumPy array, read where it lies: the Tensor's answer to the bit,
        # of its type, for each dtype, from one element to a million (the sum's threads), strided (copied in place
        # where small, through a Tensor where large); max and min of a complex array and of an empty one still refuse.
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shape in ((1,), (7, 3), (1000, 1000), (3, 0)):
                x = self.operand(shape, dtype)
                for view in (x, x[::2, ::-1] if len(shape) == 2 else x):
                    tensor = numerical.asarray(np.ascontiguousarray(view))
                    for op in ("sum", "mean", "max", "min"):
                        with self.subTest(dtype=np.dtype(dtype).name, shape=view.shape, op=op):
                            f = getattr(numerical, op)
                            if op in ("max", "min") and (np.dtype(dtype).kind == "c" or view.size == 0):
                                with self.assertRaises(Exception) as from_tensor:
                                    f(tensor)
                                with self.assertRaises(type(from_tensor.exception)):
                                    f(view)
                                continue
                            got, want = f(view), f(tensor)
                            self.assertEqual(type(got), type(want))
                            self.assertTrue(got == want or (got != got and want != want))
        self.assertIs(numerical._numerical._borrowed_reduce("prod", np.ones(3)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_reduce("sum", [1.0, 2.0]), NotImplemented)

    def test_a_sum_or_mean_along_an_axis_reads_the_array_and_gives_the_tensors_bits(self):
        # sum and mean of a NumPy array along each axis (negative counted from the end), read where it lies: the
        # Tensor's answer to the bit, its type and shape, for each dtype, rows past the threads' runs of columns; an
        # array in Fortran order or strided (copied in C order where small, through a Tensor where large), an axis
        # outside the rank, past a long long, a bool, or a tuple of axes, as before.
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shape in ((7,), (5, 3), (160, 709), (3, 4, 600), (2, 0, 3)):
                x = self.operand(shape, dtype)
                for view in (x, np.asfortranarray(x), x[::-1] if x.ndim > 1 else x[::2]):
                    tensor = numerical.asarray(np.ascontiguousarray(view))
                    for op in ("sum", "mean"):
                        for axis in range(-view.ndim, view.ndim):
                            with self.subTest(dtype=np.dtype(dtype).name, shape=view.shape, op=op, axis=axis,
                                              strides=view.strides):
                                f = getattr(numerical, op)
                                got, want = f(view, axis=axis), f(tensor, axis=axis)
                                self.assertEqual(type(got), type(want))
                                if isinstance(want, numerical.Tensor):
                                    self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                                    self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())
                                else:
                                    self.assertTrue(got == want or (got != got and want != want))
        x = self.operand((4, 5), np.float64)
        fast = numerical._numerical._borrowed_reduce
        for axis in (2, -3, 2 ** 70, True):
            self.assertIs(fast("sum", x, axis), NotImplemented)
        self.assertIs(fast("max", x, 0), NotImplemented)
        with self.assertRaises(numerical.AxisError):
            numerical.sum(x, axis=2)
        tensor = numerical.asarray(x)
        for axis in (True, (0, 1), (1,)):
            with self.subTest(axis=axis):
                got, want = numerical.sum(x, axis=axis), numerical.sum(tensor, axis=axis)
                self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())

    def test_an_elementwise_function_reads_the_array_and_gives_the_tensors_bits(self):
        # exp, log, sqrt, sin, cos, tan, tanh and absolute of a NumPy array, read where it lies: the Tensor's result to
        # the byte, of its dtype and shape, for each dtype, empty to a million elements, strided
        # views small and large; complex magnitudes keep NumPy's loop through a Tensor, the same answer.
        names = ("exp", "log", "sqrt", "sin", "cos", "tan", "tanh", "absolute")
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shape in ((1,), (7, 3), (1000, 1000), (3, 0)):
                x = self.operand(shape, dtype)
                for view in (x, x[::2, ::-1] if len(shape) == 2 else x):
                    tensor = numerical.asarray(np.ascontiguousarray(view))
                    for name in names:
                        with self.subTest(dtype=np.dtype(dtype).name, shape=view.shape, name=name):
                            f = getattr(numerical, name)
                            got, want = f(view), f(tensor)
                            self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                            self.assert_bytes_located(got, want, view, tensor)
        self.assertIs(numerical._numerical._borrowed_unary("conj", np.ones(3)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_unary("absolute", np.ones(3)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_unary("abs", np.ones(3, np.complex128)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_unary("exp", [1.0]), NotImplemented)

    def assert_bytes_located(self, got, want, operand, tensor):
        # The same bytes; where not, the first element that differs, both answers, its operand there and whether the
        # Tensor operand still holds it (an answer that a NaN once replaced on one CI run, never reproduced).
        got, want = np.asarray(got), np.asarray(want)
        if got.tobytes() == want.tobytes():
            return
        flat_got, flat_want = got.reshape(-1), want.reshape(-1)
        bits = (lambda x: x.view(np.uint8).reshape(x.size, -1))
        index = int(np.flatnonzero((bits(flat_got) != bits(flat_want)).any(axis=1))[0])
        source = np.ascontiguousarray(operand).reshape(-1)
        held = np.asarray(tensor).reshape(-1)
        self.fail(f"element {index} of {flat_got.size}: borrowed {flat_got[index]!r}, Tensor {flat_want[index]!r}, operand "
                  f"{source[index]!r}, Tensor operand {held[index]!r} ({int((bits(flat_got) != bits(flat_want)).any(axis=1).sum())} elements differ)")

    def special(self, shape, dtype):
        # An operand whose first elements are infinities, NaNs, signed zeros and the largest magnitudes, where
        # NumPy's complex loops and std::complex part ways.
        x = np.array(self.operand(shape, dtype))
        flat = x.reshape(-1)
        values = ([complex(np.inf, 1), complex(1, np.nan), complex(-np.inf, np.inf), complex(-0.0, 0.0), complex(1e38, -1e38)]
                  if np.dtype(dtype).kind == "c" else [np.inf, np.nan, -0.0, 0.0, -1e38])
        flat[:len(values)] = values[:flat.size]
        return x

    def assert_same_bits(self, got, want):
        # The same dtype, shape and bytes, but for a NaN's sign and payload: an x86 processor gives the first operand's
        # NaN where two meet, and a compiler may order a product's operands either way in two vectorised loops.
        got, want = np.asarray(got), np.asarray(want)
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        parts = (lambda x: x.reshape(-1).view(x.real.dtype)) if want.dtype.kind == "c" else (lambda x: x.reshape(-1))
        a, b = parts(got), parts(want)
        self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
        self.assertEqual(a[~np.isnan(a)].tobytes(), b[~np.isnan(b)].tobytes())

    def test_arithmetic_reads_the_arrays_where_they_lie_and_gives_the_tensors_bits(self):
        # + - * / with a NumPy array operand, read where it lies, beside another, a Tensor or a Python float or int of
        # its dtype: the Tensors' result to the byte, of their dtype and shape, for each dtype, broadcast every way
        # (rank 0 included), empty, a million elements (the threads), strided and Fortran-ordered (copied where small,
        # through a Tensor where large), by the functions, the operators and the reflected operators.
        functions = {"+": numerical.add, "-": numerical.subtract, "*": numerical.multiply, "/": numerical.divide}
        reflected = {"+": "__radd__", "-": "__rsub__", "*": "__rmul__", "/": "__rtruediv__"}
        pairs = (((7,), (7,)), ((3, 4), (4,)), ((3, 1), (1, 5)), ((1,), (6,)), ((6,), (1,)), ((), (5,)), ((2, 3), ()),
                 ((1, 1), (3,)), ((3,), (1, 1)), ((0, 2), (2,)), ((1000, 1000), (1000, 1000)), ((1000, 1000), (1000,)))
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for left, right in pairs:
                a, b = self.special(left, dtype), self.special(right, dtype)
                ta, tb = numerical.asarray(a), numerical.asarray(b)
                for op, f in functions.items():
                    with self.subTest(dtype=np.dtype(dtype).name, left=left, right=right, op=op):
                        want = np.asarray(f(ta, tb))
                        for got in (f(a, b), f(ta, b), f(a, tb), {"+": ta + b, "-": ta - b, "*": ta * b, "/": ta / b}[op],
                                    getattr(tb, reflected[op])(a)):
                            self.assertIsInstance(got, numerical.Tensor)
                            self.assert_same_bits(got, want)
                        for number in (2.5, -3, 1e300, 2**60 + 1):
                            for args, tensors in (((a, number), (ta, number)), ((number, a), (number, ta))):
                                self.assert_same_bits(f(*args), f(*tensors))
            x = self.special((6, 40), dtype)
            for view in (x[:, ::3], x[::-1], np.asfortranarray(x), self.special((900, 300), dtype)[:, ::2]):
                tensor = numerical.asarray(np.ascontiguousarray(view))
                for op, f in functions.items():
                    with self.subTest(dtype=np.dtype(dtype).name, strides=view.strides, op=op):
                        self.assert_same_bits(f(view, view), f(tensor, tensor))

    def test_where_reads_the_arrays_where_they_lie_and_chooses_as_the_tensors(self):
        # where with a NumPy bool condition and NumPy array operands, read where they lie, beside Tensors or a Python
        # float or int of their dtype: the Tensors' result to the byte, for each dtype, broadcast every way (rank 0
        # included), empty, a million elements (the threads), strided and Fortran-ordered operands (copied where small,
        # through a Tensor where large) and conditions (through a Tensor), and a condition byte other than 0 or 1.
        triples = (((7,), (7,), (7,)), ((3, 4), (4,), (3, 1)), ((), (5,), (5,)), ((2, 3), (), ()), ((1, 1), (3,), (1,)),
                   ((4,), (1, 4), ()), ((0, 2), (2,), (2,)), ((1000, 1000), (1000, 1000), (1000,)), ((1,), (1,), (1,)))
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shapes in triples:
                c = self.rng.standard_normal(shapes[0]) > 0
                x, y = self.special(shapes[1], dtype), self.special(shapes[2], dtype)
                tc, tx, ty = numerical.asarray(c), numerical.asarray(x), numerical.asarray(y)
                with self.subTest(dtype=np.dtype(dtype).name, shapes=shapes):
                    want = np.asarray(numerical.where(tc, tx, ty))
                    for args in ((c, x, y), (tc, x, y), (c, tx, ty), (c, x, ty), (tc, tx, y)):
                        got = numerical.where(*args)
                        self.assertIsInstance(got, numerical.Tensor)
                        self.assertEqual((got.dtype, got.shape), (str(want.dtype), want.shape))
                        self.assertEqual(np.asarray(got).tobytes(), want.tobytes())
                    for number in (2.5, -3, 2**60 + 1):
                        for args, tensors in (((c, x, number), (tc, tx, number)), ((c, number, y), (tc, number, ty))):
                            got, want_number = numerical.where(*args), np.asarray(numerical.where(*tensors))
                            self.assertEqual((got.dtype, got.shape), (str(want_number.dtype), want_number.shape))
                            self.assertEqual(np.asarray(got).tobytes(), want_number.tobytes())
            x = self.special((6, 40), dtype)
            c = self.rng.standard_normal((6, 40)) > 0
            for view, mask in ((x[:, ::3], c[:, ::3]), (x[::-1], c[::-1]), (np.asfortranarray(x), np.asfortranarray(c)),
                               (self.special((900, 300), dtype)[:, ::2], self.rng.standard_normal((900, 150)) > 0)):
                tensor, held = numerical.asarray(np.ascontiguousarray(view)), numerical.asarray(np.ascontiguousarray(mask))
                with self.subTest(dtype=np.dtype(dtype).name, strides=view.strides):
                    want = np.asarray(numerical.where(held, tensor, 0.0)).tobytes()
                    self.assertEqual(np.asarray(numerical.where(mask, view, 0.0)).tobytes(), want)
                    self.assertEqual(np.asarray(numerical.where(np.ascontiguousarray(mask), view, 0.0)).tobytes(), want)
        bytes_ = np.array([0, 1, 2, 255], np.uint8).view(np.bool_)  # nonzero holds, as asarray reads a bool array
        self.assert_same(numerical.where(bytes_, np.ones(4), np.zeros(4)), numerical.asarray([0.0, 1.0, 1.0, 1.0]))
        # Not read in place: a condition of another dtype (true where nonzero), two dtypes (promoted), integers, bools
        # and two numbers, through the converting path; shapes that do not broadcast refused alike.
        x = self.special((5, 6), np.float64)
        for args in ((x, x, x), (x > 0, x.astype(np.float32), x), (x > 0, np.arange(30).reshape(5, 6), x), (x > 0, x > 1, x),
                     (x > 0, 1.0, 2.0), ([True, False], np.ones(2), np.zeros(2))):
            with self.subTest(args=[getattr(a, "dtype", type(a).__name__) for a in args]):
                as_tensors = [numerical.asarray(a) if isinstance(a, np.ndarray) else a for a in args]
                got, want = numerical.where(*args), numerical.where(*as_tensors)
                self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())
        self.assertIs(numerical._numerical._borrowed_where(x, x, x), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_where(x > 0, 1.0, 2.0), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_where(x > 0, x, x.astype(np.float32)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_where(numerical.asarray(x), x, x), NotImplemented)
        with self.assertRaises(ValueError):
            numerical.where(np.ones(3, bool), np.ones(4), 0.0)

    def test_fortran_ordered_pairs_are_computed_as_they_lie(self):
        # Column-major matrices of one shape (Fortran order, a Tensor's transpose), or one beside a number, are computed
        # on their elements as they lie and answer in that order, as NumPy's; a column-major matrix beside a row-major
        # array is read in C order. The Tensors' bits (NaNs' places), small and large, arithmetic and comparisons.
        functions = {"+": numerical.add, "-": numerical.subtract, "*": numerical.multiply, "/": numerical.divide}
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shape in ((7, 5), (400, 300)):
                x, y = self.special(shape, dtype), self.special(shape, dtype)
                fx, fy = np.asfortranarray(x), np.asfortranarray(y)
                tx, ty = numerical.asarray(x), numerical.asarray(y)
                for op, f in functions.items():
                    with self.subTest(dtype=np.dtype(dtype).name, shape=shape, op=op):
                        want = f(tx, ty)
                        for got in (f(fx, fy), f(numerical.asarray(np.ascontiguousarray(x.T)).T, fy), f(fx, y), f(x, fy)):
                            self.assert_same_bits(got, want)
                        self.assert_same_bits(f(fx, 2.5), f(tx, 2.5))
                        self.assert_same_bits(f(2.5, fx), f(2.5, tx))
                        if shape == (400, 300):
                            self.assertTrue(np.asarray(f(fx, fy)).flags.f_contiguous)  # NumPy's order
                for name in ("less", "equal", "not_equal", "greater_equal"):
                    if np.dtype(dtype).kind == "c" and name not in ("equal", "not_equal"):
                        continue
                    with self.subTest(dtype=np.dtype(dtype).name, shape=shape, compare=name):
                        f = getattr(numerical, name)
                        want = np.asarray(f(tx, ty))
                        np.testing.assert_array_equal(np.asarray(f(fx, fy)), want)
                        np.testing.assert_array_equal(np.asarray(f(fx, y)), want)
                        np.testing.assert_array_equal(np.asarray(f(fx, 0.5)), np.asarray(f(tx, 0.5)))

    def test_arithmetic_on_arrays_not_read_in_place_answers_as_the_tensors(self):
        # Two dtypes (promoted), bools, integers, a complex or bool Python number, an int past a double, shapes that do
        # not broadcast: the converting path's answer or error, unchanged.
        x = self.special((5, 6), np.float64)
        integers = np.arange(-15, 15).reshape(5, 6)
        cases = ((x.astype(np.float32), x), (x > 0, x), (integers, x), (x, integers), (x, 2j),
                 (x, True), (x.astype(np.float32), 10**400), (np.ones(3), np.ones(4)), (np.ones(3, np.float32), 2.5))
        for left, right in cases:
            for name in ("add", "subtract", "multiply", "divide"):
                with self.subTest(left=left.dtype.name, right=type(right).__name__, function=name):
                    f = getattr(numerical, name)
                    as_tensor = (numerical.asarray(left), numerical.asarray(right) if isinstance(right, np.ndarray) else right)
                    try:
                        want = f(*as_tensor)
                    except Exception as caught:  # noqa: BLE001 - the same error either way
                        with self.assertRaises(type(caught)):
                            f(left, right)
                        continue
                    self.assert_same_bits(f(left, right), want)
        borrowed = numerical._numerical._borrowed_binary
        for args in (("%", x, x), ("**", x, x), ("+", [1.0], x), ("+", 1.0, 2.0), ("+", x, "1"), ("+", x, x.astype(np.float32))):
            self.assertIs(borrowed(*args), NotImplemented)
        with self.assertRaises(ValueError):  # a broadcast refused as the Tensors refuse it
            numerical.add(np.ones(3), np.ones(4))

    def integers(self, shape):
        # An int64 operand whose first elements are the extremes, -1, 0 and 1: sums and products that wrap, quotients
        # by zero.
        x = self.rng.integers(-2**63, 2**63 - 1, shape, dtype=np.int64, endpoint=True)
        flat = x.reshape(-1)
        values = [2**63 - 1, -2**63, 0, -1, 1]
        flat[:len(values)] = values[:flat.size]
        return x

    def test_int64_arrays_are_read_where_they_lie_and_answer_as_the_tensors(self):
        # + - * / and the comparisons of int64 NumPy arrays, read where they lie, beside another, an int64 Tensor or a
        # Python int an int64 holds: the Tensors' result to the byte (wrapped; the quotient in float64, inf and nan by
        # zero), broadcast every way, empty, a million elements, strided and Fortran-ordered (copied where small,
        # through a Tensor where large), by the functions, the operators and the reflected operators; where alike. A
        # Python float or an int past int64 beside them, or int32 arrays, through the converting path, unchanged.
        borrowed, compare, where = (numerical._numerical._borrowed_binary, numerical._numerical._borrowed_compare,
                                    numerical._numerical._borrowed_where)
        functions = {"+": numerical.add, "-": numerical.subtract, "*": numerical.multiply, "/": numerical.divide}
        reflected = {"+": "__radd__", "-": "__rsub__", "*": "__rmul__", "/": "__rtruediv__"}
        relations = {"<": numerical.less, "<=": numerical.less_equal, "==": numerical.equal, "!=": numerical.not_equal,
                     ">": numerical.greater, ">=": numerical.greater_equal}
        pairs = (((7,), (7,)), ((3, 4), (4,)), ((3, 1), (1, 5)), ((), (5,)), ((2, 3), ()), ((0, 2), (2,)),
                 ((1000, 1000), (1000,)))
        for left, right in pairs:
            a, b = self.integers(left), self.integers(right)
            ta, tb = numerical.asarray(a), numerical.asarray(b)
            for op, f in functions.items():
                with self.subTest(left=left, right=right, op=op):
                    want = np.asarray(f(ta, tb))
                    self.assertEqual(want.dtype, np.float64 if op == "/" else np.int64)
                    self.assertIsInstance(borrowed(op, a, b), numerical.Tensor)
                    for got in (borrowed(op, a, b), f(a, b), f(ta, b), f(a, tb), {"+": ta + b, "-": ta - b, "*": ta * b, "/": ta / b}[op],
                                getattr(tb, reflected[op])(a)):
                        self.assert_same_bits(got, want)
                    for number in (-3, 2**62 + 1, -2**63, 2**63 - 1):
                        self.assert_same_bits(borrowed(op, a, number), f(ta, number))
                        self.assert_same_bits(borrowed(op, number, a), f(number, ta))
                    for number in (2.5, 2**63, -2**63 - 1):
                        self.assertIs(borrowed(op, a, number), NotImplemented)
                        try:
                            want_number = f(ta, number)
                        except Exception as caught:  # noqa: BLE001 - the same error either way
                            with self.assertRaises(type(caught)):
                                f(a, number)
                            continue
                        self.assert_same_bits(f(a, number), want_number)
            for op, f in relations.items():
                with self.subTest(left=left, right=right, relation=op):
                    want = np.asarray(f(ta, tb))
                    for got in (compare(op, a, b), f(a, b), f(ta, b), compare(op, ta, b)):
                        self.assertEqual(np.asarray(got).tobytes(), want.tobytes())
                    self.assertEqual(np.asarray(compare(op, a, -2**63)).tobytes(), np.asarray(f(ta, -2**63)).tobytes())
                    self.assertIs(compare(op, a, 0.5), NotImplemented)
                    self.assertIs(compare(op, a, 2**63), NotImplemented)
                    self.assertEqual(np.asarray(f(a, 0.5)).tobytes(), np.asarray(f(ta, 0.5)).tobytes())
            c = self.rng.standard_normal(left) > 0
            with self.subTest(left=left, right=right, function="where"):
                want = np.asarray(numerical.where(numerical.asarray(c), ta, tb)).tobytes()
                self.assertEqual(np.asarray(where(c, a, b)).tobytes(), want)
                self.assertEqual(np.asarray(numerical.where(c, a, -7)).tobytes(), np.asarray(numerical.where(numerical.asarray(c), ta, -7)).tobytes())
                self.assertIs(where(c, a, 7.5), NotImplemented)
                self.assertIs(where(c, a, 2**63), NotImplemented)
                got, want_float = numerical.where(c, a, 7.5), numerical.where(numerical.asarray(c), ta, 7.5)
                self.assertEqual((got.dtype, np.asarray(got).tobytes()), (want_float.dtype, np.asarray(want_float).tobytes()))
        x = self.integers((6, 40))
        for view in (x[:, ::3], x[::-1], np.asfortranarray(x), self.integers((900, 300))[:, ::2]):
            tensor = numerical.asarray(np.ascontiguousarray(view))
            for op, f in functions.items():
                with self.subTest(strides=view.strides, op=op):
                    self.assert_same_bits(f(view, view), f(tensor, tensor))
                    self.assert_same_bits(f(view, 3), f(tensor, 3))
            with self.subTest(strides=view.strides, relation="<"):
                self.assertEqual(np.asarray(numerical.less(view, 0)).tobytes(), np.asarray(numerical.less(tensor, 0)).tobytes())
                mask = np.asarray(numerical.less(tensor, 0))
                self.assertEqual(np.asarray(numerical.where(mask, view, 0)).tobytes(), np.asarray(numerical.where(mask, tensor, 0)).tobytes())
        narrow = x.astype(np.int32)
        for op in "+-*/":
            self.assertIs(borrowed(op, narrow, narrow), NotImplemented)
            self.assert_same_bits(functions[op](narrow, narrow), functions[op](numerical.asarray(narrow), numerical.asarray(narrow)))
        self.assertIs(borrowed("+", x, x.astype(np.float64)), NotImplemented)

    def test_a_transposed_matrix_times_a_vector_gives_its_copys_bits(self):
        # A column-major matrix (a transpose) times a vector, read where it lies: the product of its C-ordered copy,
        # byte for byte, in the four dtypes, about the kernels' partial sums, a complex row's slots and the blocks of
        # rows.
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for rows, cols in ((1, 1), (3, 17), (37, 32), (48, 275), (259, 65), (129, 7), (17, 16), (300, 47)):
                with self.subTest(dtype=np.dtype(dtype).name, rows=rows, cols=cols):
                    a = self.operand((cols, rows), dtype).T
                    x = self.operand((cols,), dtype)
                    got = numerical.matmul(a, x)
                    want = numerical.matmul(np.ascontiguousarray(a), x)
                    self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())

    def test_a_transposed_matrix_norm_gives_its_contiguous_copys_bits(self):
        # A column-major matrix (a transpose) is read where it lies, its elements in its C order: the norm of its
        # C-ordered copy to the bit, by bands of eight rows, the whole blocks of eight parts and the tail after them,
        # real and complex, single and double; values whose squares overflow or underflow leave it to the scaled norm.
        for rows, cols in ((2, 3), (3, 5), (8, 8), (7, 9), (252, 175), (31, 2)):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                for scale in (1.0, 1e200, 1e-200):
                    if scale != 1.0 and dtype in (np.float32, np.complex64):
                        continue  # past single precision's range
                    with self.subTest(rows=rows, cols=cols, dtype=np.dtype(dtype).name, scale=scale):
                        a = (self.operand((cols, rows), dtype) * scale).astype(dtype).T
                        self.assertTrue(a.flags.f_contiguous and not a.flags.c_contiguous)
                        copy = np.ascontiguousarray(a)
                        got, want = numerical.norm(a), numerical.norm(copy)
                        self.assertEqual(got, want)
                        read = numerical._numerical._borrowed_norm(a)  # where it lies, unless the scaled norm decides
                        self.assertEqual(read is NotImplemented, scale != 1.0)
                        self.assertEqual(type(got), type(want))

    def test_a_permutation_of_axes_reads_the_array_where_it_lies(self):
        # einsum of one operand that keeps each label in another order (or the same): the elements in the output's
        # order, as from a Tensor and as NumPy's einsum; a column-major matrix read with its labels reversed (a.T to
        # "ij->ji" a copy); empty and higher-rank operands alike.
        for shape, spec in (((40, 30), "ij->ji"), ((339, 24), "ij->ji"), ((3, 4, 5), "ijk->kij"), ((3, 4, 5), "ijk->ijk"),
                            ((0, 3), "ij->ji"), ((2, 3, 4, 5), "ijkl->ljik"), ((7, 9), "ij->ij")):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                a = self.operand(shape, dtype)
                for x in ((a, np.asfortranarray(a), a.T) if a.ndim == 2 else (a,)):
                    with self.subTest(shape=x.shape, spec=spec, dtype=np.dtype(dtype).name, fortran=x.flags.f_contiguous):
                        got = numerical.einsum(spec, x)
                        self.assert_same(got, numerical.einsum(spec, numerical.asarray(np.ascontiguousarray(x))))
                        self.assertTrue(np.array_equal(np.asarray(got), np.einsum(spec, x)))
                        self.assertIsNot(numerical._numerical._borrowed_einsum(spec, x), NotImplemented)

    def test_a_permutation_of_a_matrix_of_rows_apart_reads_it_where_it_lies(self):
        # Every other row of a wider array, small and past what a strided operand is gathered for: transposed and kept,
        # the elements of its contiguous copy's einsum, read in place.
        for shape in ((40, 30), (310, 260), (1, 5)):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                wide = np.zeros((2 * shape[0], shape[1] + 3), dtype=dtype)
                wide[::2, : shape[1]] = self.operand(shape, dtype)
                x = wide[::2, : shape[1]]
                for spec in ("ij->ji", "ij->ij"):
                    with self.subTest(shape=shape, spec=spec, dtype=np.dtype(dtype).name):
                        got = numerical.einsum(spec, x)
                        self.assert_same(got, numerical.einsum(spec, numerical.asarray(np.ascontiguousarray(x))))
                        self.assertTrue(np.array_equal(np.asarray(got), np.einsum(spec, x)))
                        self.assertIsNot(numerical._numerical._borrowed_einsum(spec, x), NotImplemented)

    def test_a_sum_of_a_matrix_of_rows_apart_reads_it_where_it_lies(self):
        # Every other row of a wider array, small, past what a strided operand is gathered for, and past the subtrees
        # a whole sum shares among the threads: summed along its rows, down its columns and whole, the bits of its
        # contiguous copy's einsum, read in place.
        for shape in ((40, 30), (310, 260), (1, 5), (600, 230)):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                wide = np.zeros((2 * shape[0], shape[1] + 3), dtype=dtype)
                wide[::2, : shape[1]] = self.operand(shape, dtype)
                x = wide[::2, : shape[1]]
                for spec in ("ij->i", "ij->j", "ij->"):
                    with self.subTest(shape=shape, spec=spec, dtype=np.dtype(dtype).name):
                        got = numerical.einsum(spec, x)
                        want = numerical.einsum(spec, numerical.asarray(np.ascontiguousarray(x)))
                        self.assert_same(got, want)
                        self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())
                        self.assertIsNot(numerical._numerical._borrowed_einsum(spec, x), NotImplemented)

    def test_a_pair_of_arrays_reads_both_where_they_lie(self):
        # einsum of two NumPy arrays of one dtype, each label once and none an operand's own: the Tensors' result to the
        # bit, read in place (products, broadcasts, batches, a dot, empty extents); a column-major matrix is copied,
        # its reversed labels a route of other bits (ij,j->i no canonical product), the same answer; own labels,
        # repeated labels, mismatched extents and implicit specs left to the converting path.
        cases = (("i,j->ij", (30,), (40,)), ("ij,j->ij", (112, 204), (204,)), ("ij,i->ij", (112, 204), (112,)),
                 ("ij,ij->ij", (50, 60), (50, 60)), ("ij,jk->ik", (37, 41), (41, 23)), ("ij,kj->ik", (37, 41), (23, 41)),
                 ("ij,j->i", (400, 200), (200,)), ("i,i->", (1000,), (1000,)), ("bij,bjk->bik", (4, 9, 11), (4, 11, 6)),
                 ("ij,jk->ki", (13, 17), (17, 19)), ("ij,ji->", (20, 30), (30, 20)), ("ij,jk->ik", (0, 4), (4, 3)),
                 (",i->i", (), (5,)))
        for spec, a_shape, b_shape in cases:
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                a, b = self.operand(a_shape, dtype), self.operand(b_shape, dtype)
                layouts = [(a, b, True)]
                if a.ndim == 2 and a.size > 1 << 16:
                    layouts.append((np.asfortranarray(a), b, False))
                for x, y, in_place in layouts:
                    with self.subTest(spec=spec, dtype=np.dtype(dtype).name, fortran=x.flags.f_contiguous):
                        want = numerical.einsum(spec, numerical.asarray(np.array(x, order="C")),
                                                numerical.asarray(np.array(y, order="C")))
                        self.assert_same(numerical.einsum(spec, x, y), want)
                        read = numerical._numerical._borrowed_einsum_pair(spec, x, y)
                        self.assertEqual(read is not NotImplemented, in_place)
        for spec, a_shape, b_shape in (("ijk,jl->il", (3, 4, 5), (4, 6)), ("ii,i->i", (3, 3), (3,)),
                                       ("ij,jk->ik", (3, 4), (5, 6)), ("ij,jk", (3, 4), (4, 5))):
            with self.subTest(spec=spec):
                a, b = self.operand(a_shape, np.float64), self.operand(b_shape, np.float64)
                self.assertIs(numerical._numerical._borrowed_einsum_pair(spec, a, b), NotImplemented)

    def test_a_norm_sums_fixed_blocks_of_parts(self):
        # The squares are summed by blocks of 2^14 parts, whatever the threads, each block's sum taken alone and the
        # blocks' sums added in order: 1 then 2^14 squares of 2^-60 is 1 + 2^-46 exactly, where one pass added a
        # quarter of those squares to the 1 and lost them. The same blocks in a column-major array's C order.
        values = np.zeros(2 * 16384)
        values[0] = 1.0
        values[16384:] = 2.0**-30
        want = math.sqrt(1.0 + 2.0**-46)
        for operand in (values, values.reshape(2, 16384), np.asfortranarray(values.reshape(2, 16384)),
                        np.asfortranarray(values.reshape(256, 128))):
            with self.subTest(shape=operand.shape, fortran=operand.flags.f_contiguous):
                self.assertEqual(numerical.norm(operand), want)
        self.assertEqual(numerical.norm(values.view(np.complex128)), want)  # the same parts, as complex pairs

    def test_matrices_of_rows_apart_give_their_contiguous_copies_bits(self):
        # Every other row of a larger array, each row's elements together: read where it lies at any size (its rows'
        # distance the kernels' leading dimension), beside a contiguous, a column-major or another such operand, the
        # product of the contiguous copies to the bit; a single column of them is copied first, the same.
        for m, k, n in ((169, 579, 2), (300, 300, 300), (473, 38, 1), (1, 40, 30), (3, 247, 803), (9, 4, 1)):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                a, b = self.operand((m, k), dtype), self.operand((k, n), dtype)
                apart_a, apart_b = np.zeros((2 * m, k), dtype), np.zeros((3 * k, n), dtype)
                apart_a[::2], apart_b[::3] = a, b
                want = np.asarray(numerical.matmul(a, b))
                for left, right in ((apart_a[::2], b), (a, apart_b[::3]), (apart_a[::2], apart_b[::3]),
                                    (apart_a[::2], np.asfortranarray(b)), (np.asfortranarray(a), apart_b[::3])):
                    with self.subTest(shape=(m, k, n), dtype=np.dtype(dtype).name, left=left.flags.c_contiguous,
                                      right=right.flags.c_contiguous):
                        self.assertTrue(np.array_equal(np.asarray(numerical.matmul(left, right)), want))
                vector = self.operand((k,), dtype)
                self.assert_same(numerical.matmul(apart_a[::2], vector), numerical.matmul(a, vector))

    def test_a_gram_product_gives_the_products_bits(self):
        # a @ a.T and a.T @ a of float64, a NumPy array read where it lies: one triangle by the product's tiles, mirrored,
        # the product of a and a contiguous copy of its transpose to the bit; small ones, and other dtypes, keep their route.
        for m, k in ((300, 50), (64, 700), (129, 257), (9, 3), (200, 8)):
            for dtype in (np.float64, np.float32, np.complex128):
                with self.subTest(m=m, k=k, dtype=np.dtype(dtype).name):
                    a = self.operand((m, k), dtype)
                    self.assertTrue(np.array_equal(np.asarray(numerical.matmul(a, a.T)),
                                                   np.asarray(numerical.matmul(a, np.ascontiguousarray(a.T)))))
                    self.assertTrue(np.array_equal(np.asarray(numerical.matmul(a.T, a)),
                                                   np.asarray(numerical.matmul(np.ascontiguousarray(a.T), a))))

    def test_a_fortran_ordered_array_converts_element_for_element(self):
        # Its columns running contiguously: by tiles from 32 rows, a row at a time below; every dtype asarray reads,
        # converted as from the same array in C order.
        for shape in ((70, 45), (33, 1), (31, 50), (1, 9)):
            base = self.rng.standard_normal(shape)
            for values in (base, base + 1j * base, base.astype(np.float32), (base * 10).astype(np.int32), base > 0):
                fortran = np.asfortranarray(values)
                self.assertTrue(np.array_equal(np.asarray(numerical.asarray(fortran)),
                                               np.asarray(numerical.asarray(np.ascontiguousarray(values)))), (shape, values.dtype))

    def test_a_large_array_converts_by_groups_of_rows_element_for_element(self):
        # Past 2^14 elements the copy runs by groups of rows (or bands of a transpose's tiles) on the threads: every
        # element in its place, C-ordered, strided, reversed, of rank 3 with rows of one or of many, column-major, and
        # for each dtype the conversion reads; the same values as NumPy's own copy.
        base = self.rng.standard_normal((300, 200))
        cube = self.rng.standard_normal((40, 30, 50))
        layouts = (base, base[::2, ::3], base[::-1], np.asfortranarray(base), cube, cube[:, ::-1, 1::2],
                   self.rng.standard_normal((70000, 1)), self.rng.standard_normal((1, 70000)), cube.transpose(2, 0, 1))
        for values in layouts:
            for converted in (values, values + 1j * values, values.astype(np.float32), (values * 10).astype(np.int16),
                              values > 0):
                with self.subTest(shape=converted.shape, dtype=converted.dtype.name, strides=converted.strides):
                    got = np.asarray(numerical.asarray(converted))
                    self.assertTrue(np.array_equal(got, np.ascontiguousarray(converted).astype(got.dtype)))
        for shape in ((0, 4), (0, 3, 4), (3, 0, 4), (5, 0), (0,)):  # empty: no group of rows, no element to write
            for dtype in (np.float64, np.complex128, np.float32, np.complex64, np.int16):
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    self.assertEqual(np.asarray(numerical.asarray(np.zeros(shape, dtype))).shape, shape)

    def test_a_product_of_fortran_ordered_matrices_gives_the_c_ordered_bits(self):
        # Matrices of each dtype read where they lie, either or both column-major, packed (or copied into their
        # parts) from there, and a vector or a single row times such a matrix a column at a time: the product of their
        # C-ordered copies to the bit; a single column takes the converting path, the same.
        for m, k, n in ((7, 5, 3), (64, 64, 64), (129, 40, 75), (2, 300, 2), (3, 803, 247), (1, 9, 4), (9, 4, 1)):
            real_a = self.rng.standard_normal((m, k))
            real_b = self.rng.standard_normal((k, n))
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                a = (real_a + 1j * real_a[::-1] if np.iscomplexobj(dtype(0)) else real_a).astype(dtype)
                b = (real_b - 1j * real_b[::-1] if np.iscomplexobj(dtype(0)) else real_b).astype(dtype)
                want = np.asarray(numerical.matmul(np.ascontiguousarray(a), np.ascontiguousarray(b)))
                for left in (a, np.asfortranarray(a)):
                    for right in (b, np.asfortranarray(b)):
                        self.assertTrue(np.array_equal(np.asarray(numerical.matmul(left, right)), want),
                                        (m, k, n, np.dtype(dtype).name))
                vector = np.ascontiguousarray(a[0])  # a vector times the matrix: the bits of its C-ordered copy
                self.assertTrue(np.array_equal(np.asarray(numerical.matmul(vector, np.asfortranarray(b))),
                                               np.asarray(numerical.matmul(vector, np.ascontiguousarray(b)))),
                                (k, n, np.dtype(dtype).name))

    def test_a_vector_times_a_narrow_matrix_gives_the_bits_of_its_rows_added_in_order(self):
        # A vector times a matrix of a few columns sums each column's products in registers; a matrix of forty adds its
        # rows in order. Each element of the product depends on its column alone: the narrow product is the leading
        # columns of the wide one to the bit, on the wheels' flags, for every width under the narrow route's.
        for k in (1, 7, 300):
            real_a = self.rng.standard_normal(k)
            real_b = self.rng.standard_normal((k, 40))
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                a = (real_a + 1j * real_a[::-1] if np.iscomplexobj(dtype(0)) else real_a).astype(dtype)
                b = (real_b - 1j * real_b[::-1] if np.iscomplexobj(dtype(0)) else real_b).astype(dtype)
                wide = np.asarray(numerical.matmul(a, b))
                for n in range(2, 17):
                    narrow = np.ascontiguousarray(b[:, :n])
                    self.assertTrue(np.array_equal(np.asarray(numerical.matmul(a, narrow)), wide[:n]),
                                    (k, n, np.dtype(dtype).name))
                    self.assertTrue(np.array_equal(np.asarray(numerical.matmul(a, np.asfortranarray(narrow))), wide[:n]),
                                    (k, n, np.dtype(dtype).name))

    def test_an_einsum_of_one_operand_summing_a_run_reads_it_where_it_lies(self):
        # A contiguous array summed over a run of its axes: read in place, the bits of the same einsum of its Tensor;
        # another spec, a strided array or a wrong one take the converting path, the same answers and refusals.
        base = self.rng.standard_normal((6, 5, 4))
        for values in (base, base + 1j * base, base.astype(np.float32), (base + 2j).astype(np.complex64)):
            as_tensor = numerical.asarray(values)
            for spec in ("ijk->ik", "ijk->i", "ijk->", "ijk->ij", "ijk->jk", "ijk->ki", "ijk->j", "i j k -> i k"):
                got = numerical.einsum(spec, values)
                want = numerical.einsum(spec, as_tensor)
                self.assertEqual(got.shape, want.shape, spec)
                self.assertTrue(np.array_equal(np.asarray(got), np.asarray(want)), spec)
        strided = base[:, ::2]
        self.assertTrue(np.array_equal(np.asarray(numerical.einsum("ijk->i", strided)),
                                       np.asarray(numerical.einsum("ijk->i", numerical.asarray(np.ascontiguousarray(strided))))))
        for bad in ("ij->i", "ijk->l", "iik->i", "ijk->ii"):
            with self.assertRaises(ValueError):
                numerical.einsum(bad, base)

    def test_an_einsum_of_a_fortran_ordered_matrix_over_one_axis_gives_the_c_ordered_bits(self):
        # A column-major matrix summed over one axis is read where it lies, its transpose row-major: each sum the
        # pairwise sum of the C-ordered copy's, to the bit; a whole sum takes the C-ordered path, the same.
        for rows, cols in ((5, 9), (130, 70), (564, 774)):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                with self.subTest(rows=rows, cols=cols, dtype=np.dtype(dtype).name):
                    copy = self.operand((rows, cols), dtype)
                    fortran = np.asfortranarray(copy)
                    for spec in ("ij->i", "ij->j", "ij->", "ji->j", "ji->i"):
                        self.assert_same(numerical.einsum(spec, fortran), numerical.einsum(spec, copy))

    def test_the_product_owns_its_elements(self):
        a, b = self.operand((4, 4), np.float64), self.operand((4, 4), np.float64)
        product = numerical.matmul(a, b)
        before = np.asarray(product).copy()
        a[...] = 0.0
        b[...] = 0.0
        self.assertTrue(np.array_equal(np.asarray(product), before))

    def same(self, got, want):
        if isinstance(want, tuple):
            self.assertEqual(len(got), len(want))
            for g, w in zip(got, want):
                self.same(g, w)
        elif isinstance(want, numerical.Tensor):
            self.assert_same(got, want)
        else:
            self.assertIs(type(got), type(want))
            self.assertEqual(got, want)

    def test_solve_det_slogdet_inverse_and_expm_give_the_tensors_answers(self):
        # C order and Fortran order (read where it lies, transposed into the one copy the factorisation takes), small
        # and past the elements a strided array is copied in place: the Tensor's answers to the bit.
        native = numerical._numerical._borrowed_linalg
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for n in (1, 2, 7, 64, 300):
                a = self.operand((n, n), dtype)
                tensor = numerical.asarray(a)
                for view in (a, np.asfortranarray(a)):
                    with self.subTest(dtype=np.dtype(dtype).name, n=n, fortran=not view.flags.c_contiguous):
                        self.assertIsNot(native("determinant", view), NotImplemented)
                        for f in (numerical.det, numerical.slogdet, numerical.inv, numerical.expm):
                            self.same(f(view), f(tensor))
                        for rhs in ((n,), (n, 3)):
                            b = self.operand(rhs, dtype)
                            self.same(numerical.solve(view, b), numerical.solve(tensor, numerical.asarray(b)))
                            self.same(numerical.solve(view, numerical.asarray(b)), numerical.solve(tensor, numerical.asarray(b)))

    def test_qr_gives_the_tensors_factors_in_every_mode(self):
        modes = ({}, {"mode": "complete"}, {"mode": "r"}, {"mode": "economic"}, {"pivoting": True},
                 {"pivoting": True, "mode": "complete"}, {"pivoting": True, "mode": "r"})
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for shape in ((1, 1), (290, 1), (1, 7), (5, 3), (3, 5), (40, 33)):
                a = self.operand(shape, dtype)
                for view in (a, np.asfortranarray(a), np.repeat(a, 2, axis=1)[:, ::2]):
                    tensor = numerical.asarray(np.ascontiguousarray(view))
                    for kw in modes:
                        with self.subTest(dtype=np.dtype(dtype).name, shape=shape, strides=view.strides, kw=kw):
                            self.same(numerical.qr(view, **kw), numerical.qr(tensor, **kw))
        # Converted, not read in place: integers (in float64), a stack, an empty matrix.
        for a in (np.arange(6).reshape(3, 2), self.operand((2, 4, 3), np.float64), np.ones((0, 3))):
            for kw in modes[:3] + (modes[4:5] if a.ndim == 2 else ()):  # pivoting takes a matrix only
                with self.subTest(shape=a.shape, dtype=a.dtype.name, kw=kw):
                    self.same(numerical.qr(a, **kw), numerical.qr(numerical.asarray(a), **kw))
        holed = np.eye(3)
        holed[1, 2] = np.inf
        for dtype in (np.float64, np.complex64):
            for kw in modes:
                with self.subTest(dtype=np.dtype(dtype).name, kw=kw):
                    with self.assertRaises(numerical.LinAlgError) as borrowed:
                        numerical.qr(holed.astype(dtype), **kw)
                    with self.assertRaises(numerical.LinAlgError) as converted:
                        numerical.qr(numerical.asarray(holed.astype(dtype)), **kw)
                    self.assertEqual(str(borrowed.exception), str(converted.exception))
        native = numerical._numerical._borrowed_linalg
        self.assertIs(native("qr", np.eye(2), 1), NotImplemented)  # a mode that is not a string: converted
        self.assertIs(native("qr", numerical.asarray(np.eye(2)), "reduced"), NotImplemented)
        with self.assertRaises(TypeError):
            native("qr_pivoted", np.eye(2), Unbooled())
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):  # a name no branch takes
            self.assertIs(native("nonsense", np.eye(2, dtype=dtype)), NotImplemented)

    def test_cholesky_gives_the_tensors_factor_either_triangle(self):
        # C order and Fortran order, small and past the elements copied in place; a complex one in Fortran order is not
        # its conjugate's (the triangle read is the matrix's own, not the transposed memory's).
        native = numerical._numerical._borrowed_linalg
        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            for n in (1, 2, 7, 64, 300):
                m = self.operand((n, n), dtype)
                spd = (m @ m.conj().T + n * np.eye(n)).astype(dtype)
                spd[np.triu_indices(n, 1)] = 0  # the upper triangle unread by the lower factor's
                tensor = numerical.asarray(spd)
                for view in (spd, np.asfortranarray(spd)):
                    with self.subTest(dtype=np.dtype(dtype).name, n=n, fortran=not view.flags.c_contiguous):
                        self.assertIsNot(native("cholesky", view, False), NotImplemented)
                        self.same(numerical.cholesky(view), numerical.cholesky(tensor))
                        upper = np.ascontiguousarray(spd.conj().T) if view.flags.c_contiguous else np.asfortranarray(spd.conj().T)
                        self.same(numerical.cholesky(upper, upper=True), numerical.cholesky(numerical.asarray(upper), upper=True))
        indefinite = -np.eye(3)
        def failure(x):
            try:
                numerical.cholesky(x)
            except numerical.LinAlgError as caught:
                return str(caught)
            return None
        self.assertIsNotNone(failure(numerical.asarray(indefinite)))
        self.assertEqual(failure(indefinite), failure(numerical.asarray(indefinite)))
        spd = np.eye(6) * 4
        np.testing.assert_allclose(np.asarray(numerical.cholesky(spd[::2, ::2])), np.eye(3) * 2)

    def test_decompositions_of_unreadable_or_wrong_operands_answer_as_the_tensors(self):
        def failure(f, *args):
            try:
                f(*args)
            except numerical.LinAlgError as caught:
                return str(caught)
            return None

        a = self.operand((5, 5), np.float64)
        singular, holed = np.ones((4, 4)), np.eye(3)
        holed[1, 1] = np.nan
        for f, args in ((numerical.inv, (singular,)), (numerical.det, (holed,)), (numerical.slogdet, (holed,)),
                        (numerical.expm, (holed,)), (numerical.expm, (np.ones((3, 4)),)),
                        (numerical.inv, (np.ones((3, 4)),)), (numerical.solve, (a, np.ones(4))),
                        (numerical.solve, (singular, np.ones(4)))):
            with self.subTest(function=f.__name__, shape=args[0].shape):
                want = failure(f, *(numerical.asarray(x) for x in args))
                self.assertIsNotNone(want)
                self.assertEqual(failure(f, *args), want)
        for dtype in (np.float32, np.complex64):  # single precision: the converting path's native calls, read in place
            small = a.astype(dtype)
            for f, args in ((numerical.inv, (singular.astype(dtype),)), (numerical.expm, (holed.astype(dtype),)),
                            (numerical.det, (holed.astype(dtype),)), (numerical.slogdet, (holed.astype(dtype),)),
                            (numerical.solve, (small, np.ones(4, dtype))), (numerical.solve, (singular.astype(dtype), np.ones(4, dtype))),
                            (numerical.cholesky, (-np.eye(3, dtype=dtype),))):
                with self.subTest(function=f.__name__, dtype=np.dtype(dtype).name, shape=args[0].shape):
                    want = failure(f, *(numerical.asarray(x) for x in args))
                    self.assertIsNotNone(want)
                    self.assertEqual(failure(f, *args), want)
            self.same(numerical.solve(small, np.ones(5)), numerical.solve(numerical.asarray(small), numerical.asarray(np.ones(5))))
        strided = np.eye(6)[::2, ::2] * 2
        np.testing.assert_allclose(np.asarray(numerical.inv(strided)), np.eye(3) / 2)
        self.same(numerical.inv(strided.astype(np.float32)), numerical.inv(numerical.asarray(np.eye(3, dtype=np.float32) * 2)))
        self.assertEqual(numerical.inv(np.stack([np.eye(3)] * 2)).shape, (2, 3, 3))
        stacked = self.operand((2, 5, 3), np.float64)  # a stack of right-hand sides, broadcast against one matrix
        self.same(numerical.solve(a, stacked), numerical.solve(numerical.asarray(a), numerical.asarray(stacked)))


    def test_a_transform_reads_the_array_where_it_lies_and_gives_the_tensors_bits(self):
        import numerical.fft as nfft

        for dtype in (np.float64, np.complex128, np.float32, np.complex64):
            a = self.operand((6, 20), dtype)
            for view in (a, a[:, ::3], np.asfortranarray(a)):
                tensor = numerical.asarray(np.ascontiguousarray(view))
                functions = [nfft.fft, nfft.ifft, nfft.irfft if np.dtype(dtype).kind == "c" else nfft.rfft]
                for f in functions:
                    for axis, n, norm in ((-1, None, None), (0, 5, "ortho"), (1, 31, "forward")):
                        with self.subTest(dtype=np.dtype(dtype).name, strides=view.strides, function=f.__name__,
                                          axis=axis, n=n, norm=norm):
                            self.assert_same(f(view, n=n, axis=axis, norm=norm), f(tensor, n=n, axis=axis, norm=norm))
        # Not read in place: integers (transformed as float64), a complex rfft (refused), a real irfft (widened).
        self.assert_same(nfft.fft(np.arange(8)), nfft.fft(numerical.asarray(np.arange(8.0))))
        with self.assertRaises(TypeError):
            nfft.rfft(np.ones(4, np.complex128))
        self.assert_same(nfft.irfft(np.ones(5)), nfft.irfft(numerical.asarray(np.ones(5, np.complex128))))
        with self.assertRaises(ValueError):
            nfft.fft(np.ones(4), n=0)
        with self.assertRaises(IndexError):
            nfft.fft(np.ones(4), axis=1)

    def test_an_n_dimensional_transform_reads_the_array_where_it_lies_and_gives_the_tensors_bits(self):
        import numerical.fft as nfft

        for dtype in (np.float64, np.complex128, np.float32, np.complex64, np.int64):
            a = self.operand((4, 6, 10), dtype) if np.dtype(dtype).kind != "i" else np.arange(240).reshape(4, 6, 10)
            tensor = numerical.asarray(a if np.dtype(dtype).kind != "i" else a.astype(np.float64))
            cases = [(nfft.fftn, {}), (nfft.ifft2, {}), (nfft.fftn, {"axes": [0, 2], "s": [5, 7]}), (nfft.fftn, {"axes": []})]
            if np.dtype(dtype).kind == "f":
                cases += [(nfft.rfftn, {}), (nfft.rfft2, {"s": [5, 9]})]
            if np.dtype(dtype).kind == "c":
                cases += [(nfft.irfftn, {}), (nfft.irfft2, {})]
            for f, kw in cases:
                with self.subTest(dtype=np.dtype(dtype).name, function=f.__name__, kw=kw):
                    self.assert_same(f(a, **kw), f(tensor, **kw))

    def test_a_trigonometric_transform_reads_the_array_where_it_lies_and_gives_the_tensors_bits(self):
        import numerical.fft as nfft

        functions = (nfft.dct, nfft.idct, nfft.dst, nfft.idst)
        for dtype in (np.float64, np.float32, np.complex128, np.int64):
            a = self.operand((6, 20), dtype) if np.dtype(dtype).kind != "i" else np.arange(120).reshape(6, 20)
            for view in (a, a[:, ::3], np.asfortranarray(a)):
                tensor = numerical.asarray(np.ascontiguousarray(view) if np.dtype(dtype).kind != "i" else view.astype(np.float64))
                for f in functions:
                    for type, axis, n, norm, orthogonalize in ((2, -1, None, None, None), (1, 0, 5, "ortho", None),
                                                               (3, 1, 31, "forward", True), (4, 1, 7, None, False)):
                        with self.subTest(dtype=np.dtype(dtype).name, strides=view.strides, function=f.__name__, type=type,
                                          axis=axis, n=n, norm=norm):
                            self.assert_same(f(view, type=type, n=n, axis=axis, norm=norm, orthogonalize=orthogonalize),
                                             f(tensor, type=type, n=n, axis=axis, norm=norm, orthogonalize=orthogonalize))
            for f, kw in ((nfft.dctn, {}), (nfft.idstn, {"axes": [0], "s": [9]}), (nfft.dctn, {"axes": []})):
                with self.subTest(dtype=np.dtype(dtype).name, function=f.__name__, kw=kw):
                    tensor = numerical.asarray(a if np.dtype(dtype).kind != "i" else a.astype(np.float64))
                    self.assert_same(f(a, **kw), f(tensor, **kw))
        with self.assertRaises(ValueError):
            nfft.dct(np.ones(4), type=5)
        with self.assertRaises(ValueError):
            nfft.dct(np.ones(1), type=1)
        with self.assertRaises(IndexError):
            nfft.dst(np.ones(4), axis=1)

if __name__ == "__main__":
    unittest.main()
