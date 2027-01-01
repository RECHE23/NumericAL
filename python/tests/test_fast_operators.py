"""The Tensor operators' short path (numerical._numerical._fast_binary and _fast_compare): two Tensors of one dtype,
or a float or complex Tensor and a weak Python number, computed in C as the promoting path computes them; NumPy's
answers, and the promoting path's for every operand the short path leaves to it."""

import contextlib
import itertools
import math
import operator
import sys
import unittest
import warnings

import numerical

try:
    import numpy as np
except ImportError:  # pragma: no cover - the CI images install NumPy
    np = None

ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "**": operator.pow,
              "//": operator.floordiv, "%": operator.mod}
COMPARISONS = {"<": operator.lt, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">": operator.gt,
               ">=": operator.ge}


@unittest.skipIf(np is None, "NumPy is not installed")
class FastOperators(unittest.TestCase):
    def assert_like_numpy(self, got, want):
        want = np.asarray(want)
        self.assertIsInstance(got, numerical.Tensor)
        self.assertEqual((got.dtype, got.shape), (str(want.dtype), want.shape))
        np.testing.assert_array_equal(np.asarray(got), want)  # NaNs where NumPy's are

    def test_a_weak_number_keeps_the_tensors_dtype_on_either_side(self):
        # float32 beside 0.1 compares and computes 0.1 rounded to float32; a complex Tensor takes a real number as its
        # real part; an int is read as a float of the dtype; reflected operators put the number first.
        values = np.array([-2.5, -0.0, 0.0, 0.1, 1.0, 3.0, np.inf, np.nan])
        with np.errstate(all="ignore"):
            for dtype in (np.float64, np.float32, np.complex128, np.complex64):
                a = values.astype(dtype) if np.dtype(dtype).kind == "f" else (values + 1j * values[::-1]).astype(dtype)
                t = numerical.asarray(a)
                for number in (0.1, 2, -3, 2.5, 2**60 + 1):
                    for name, f in ARITHMETIC.items():
                        if np.dtype(dtype).kind == "c" and name in ("//", "%"):
                            continue
                        with self.subTest(dtype=np.dtype(dtype).name, number=number, op=name):
                            if name == "**":
                                # the power of the number as a rank-0 Tensor of the dtype: NumPy's own real power
                                # differs by a unit in the last place from one processor to another (0.1 ** -3 is
                                # 999.9999999999998 on a GitHub runner, 1000.0 on an AVX2 core, the C library's
                                # 999.9999999999999), and test_a_complex_power_is_numpys holds the complex one
                                as_tensor = numerical.asarray(number, t.dtype)
                                if np.dtype(dtype).kind == "c" and number in (2, -1, 0.5):  # NumPy's shortcuts
                                    self.assert_like_numpy(t ** number, a ** number)
                                else:
                                    self.assertEqual(np.asarray(t ** number).tobytes(), np.asarray(t ** as_tensor).tobytes())
                                self.assertEqual(np.asarray(number ** t).tobytes(), np.asarray(as_tensor ** t).tobytes())
                                continue
                            self.assert_like_numpy(f(t, number), f(a, number))
                            self.assert_like_numpy(f(number, t), f(number, a))
                    for name, f in COMPARISONS.items():
                        if np.dtype(dtype).kind == "c" and name not in ("==", "!="):
                            continue
                        with self.subTest(dtype=np.dtype(dtype).name, number=number, op=name):
                            self.assert_like_numpy(f(t, number), f(a, number))
                            self.assert_like_numpy(f(number, t), f(number, a))

    def test_a_complex_power_is_numpys(self):
        # A complex power that is not by products (an exponent not a small integer) is the C library's cpow, which
        # NumPy calls: its bits under macOS (where libc++'s std::pow strayed from it for half the bases) and glibc;
        # MSVC's std::pow is its own, within 100 epsilons times the exponent's size.
        rng = np.random.default_rng(9)
        for dtype in (np.complex128, np.complex64):
            bases = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)).astype(dtype)
            t = numerical.asarray(bases)
            for exponent in (2.5, 0.1, -1.7, 1j, 0.3 + 0.2j, 150.0):
                with self.subTest(dtype=np.dtype(dtype).name, exponent=exponent):
                    with np.errstate(all="ignore"):
                        want = bases ** np.asarray(exponent, dtype)
                    got = np.asarray(t ** numerical.asarray(np.asarray(exponent, dtype)))
                    if sys.platform == "win32":  # an error relative to the exponent's size: 1.1e-13 to the 150th
                        limits = np.finfo(np.complex64 if dtype == np.complex64 else np.complex128)
                        finite = np.isfinite(got) & np.isfinite(want)
                        # relative to the exponent's size, absolute below the smallest normal number (a subnormal
                        # result keeps a few bits: one apart is a large fraction of it)
                        np.testing.assert_allclose(got[finite], want[finite], atol=limits.smallest_normal,
                                                   rtol=100 * limits.eps * max(1.0, abs(exponent)))
                        # one side past the largest number where the other is near it: a rounding apart
                        edge = np.where(np.isfinite(got), got, want)[~finite & (np.isfinite(got) | np.isfinite(want))]
                        self.assertTrue(np.all(np.maximum(abs(edge.real), abs(edge.imag)) > limits.max / 2))
                    else:
                        np.testing.assert_array_equal(got, want)

    def test_a_numpy_scalar_first_gives_a_tensor_of_numpys_dtype(self):
        # A NumPy scalar is of its own dtype (NumPy 2's strong scalars): first beside a Tensor it is read as a rank-0
        # Tensor and promoted, where its own operator answered a NumPy array.
        for scalar in (np.float64(2.5), np.float32(2.5), np.int64(3), np.complex128(1 - 2j), np.bool_(True)):
            for values in (np.array([1.0, -2.0, 4.0]), np.array([1.0, -2.0, 4.0], np.float32)):
                t = numerical.asarray(values)
                for name in ("add", "subtract", "multiply", "divide", "maximum", "minimum", "greater", "equal"):
                    if name in ("maximum", "minimum", "greater") and isinstance(scalar, np.complexfloating):
                        continue
                    with self.subTest(scalar=repr(scalar), dtype=t.dtype, function=name):
                        got, want = getattr(numerical, name)(scalar, t), getattr(np, name)(scalar, values)
                        self.assertIsInstance(got, numerical.Tensor)
                        self.assertEqual(got.dtype, str(want.dtype))
                        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-6)

    def test_a_comparison_reads_numpy_arrays_where_they_lie(self):
        # A comparison with a NumPy array operand, by the functions and a Tensor's operators: the Tensors' answer, for
        # each dtype (a complex one by == and != alone), broadcast, beside a Python number, NaNs included; a complex
        # order refused and shapes that do not broadcast as before.
        functions = {"<": numerical.less, "<=": numerical.less_equal, "==": numerical.equal,
                     "!=": numerical.not_equal, ">": numerical.greater, ">=": numerical.greater_equal}
        rng = np.random.default_rng(14)
        for dtype in (np.float64, np.float32, np.complex128, np.complex64):
            for left, right in (((3, 4), (3, 4)), ((3, 4), (4,)), ((1,), (5,)), ((), (6,)), ((2, 3), ())):
                a = np.round(rng.standard_normal(left) * 2).astype(dtype)
                b = np.round(rng.standard_normal(right) * 2).astype(dtype)
                if a.size:
                    a.reshape(-1)[0] = np.nan
                ta, tb = numerical.asarray(a), numerical.asarray(b)
                for name, f in functions.items():
                    if np.dtype(dtype).kind == "c" and name not in ("==", "!="):
                        with self.assertRaises(TypeError):
                            f(a, b)
                        continue
                    with self.subTest(dtype=np.dtype(dtype).name, left=left, right=right, op=name):
                        want = np.asarray(f(ta, tb))
                        for got in (f(a, b), f(ta, b), f(a, tb), COMPARISONS[name](ta, b)):
                            self.assertIsInstance(got, numerical.Tensor)
                            self.assertEqual(got.dtype, "bool")
                            np.testing.assert_array_equal(np.asarray(got), want)
                        for number in (0.5, 1, -2):
                            np.testing.assert_array_equal(np.asarray(f(a, number)), np.asarray(f(ta, number)))
                            np.testing.assert_array_equal(np.asarray(f(number, a)), np.asarray(f(number, ta)))
        with self.assertRaises(ValueError):
            numerical.less(np.ones(3), np.ones(4))
        self.assertIs(numerical._numerical._borrowed_compare("<", np.ones(2), np.ones(2, np.float32)), NotImplemented)
        self.assertIs(numerical._numerical._borrowed_compare("<>", np.ones(2), np.ones(2)), NotImplemented)

    def test_two_tensors_of_one_dtype_broadcast_as_numpy(self):
        rng = np.random.default_rng(8)
        for dtype in (np.float64, np.float32, np.complex128, np.int64):
            a = (rng.standard_normal((3, 1)) * 4).astype(dtype)
            b = (rng.standard_normal((1, 4)) * 4 + 5).astype(dtype)
            ta, tb = numerical.asarray(a), numerical.asarray(b)
            if np.dtype(dtype).kind == "i" and ta.dtype != "int64":  # a release without int64 arrays reads them as floats
                continue
            for name in ("+", "-", "*", "/"):
                with self.subTest(dtype=np.dtype(dtype).name, op=name):
                    self.assert_like_numpy(ARITHMETIC[name](ta, tb), ARITHMETIC[name](a, b))
            for name in ("==", "!="):
                with self.subTest(dtype=np.dtype(dtype).name, op=name):
                    self.assert_like_numpy(COMPARISONS[name](ta, tb), COMPARISONS[name](a, b))
        with self.assertRaises(ValueError):
            numerical.ones(3) + numerical.ones(4)
        with self.assertRaises(ValueError):
            numerical.ones(3) < numerical.ones(4)

    def test_the_arithmetic_functions_answer_as_the_operators(self):
        # add, subtract, multiply and divide of Tensors and Python numbers (the short path first, as the operators
        # take them): the operator's dtype, shape and bytes, or its error, for every dtype beside every other, bools,
        # ints and floats on either side, rank 0, shapes that broadcast and shapes that do not.
        functions = {"+": numerical.add, "-": numerical.subtract, "*": numerical.multiply, "/": numerical.divide}
        tensors = [numerical.asarray(np.arange(1, 7, dtype=dtype).reshape(2, 3)) for dtype in
                   (np.float64, np.float32, np.complex128, np.complex64)]
        tensors += [numerical.asarray([[1, 2, 3], [4, 5, 6]], "int64"), numerical.asarray([[True, False, True]] * 2),
                    numerical.asarray(2.5), numerical.asarray(np.ones((3, 1))), numerical.asarray(np.ones(4))]
        numbers = [2, -3, 2.5, True, 1j, 2**70]
        for op, f in functions.items():
            for x in tensors + numbers:
                for y in tensors + numbers:
                    if not isinstance(x, numerical.Tensor) and not isinstance(y, numerical.Tensor):
                        continue
                    with self.subTest(op=op, x=getattr(x, "dtype", x), y=getattr(y, "dtype", y),
                                      shapes=(getattr(x, "shape", ()), getattr(y, "shape", ()))):
                        try:
                            want = ARITHMETIC[op](x, y)
                        except Exception as caught:  # noqa: BLE001 - the same error either way
                            with self.assertRaises(type(caught)):
                                f(x, y)
                            continue
                        got = f(x, y)
                        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                        self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes())

    def test_clip_between_two_python_numbers_answers_as_their_tensors(self):
        # clip of a float64 or float32 Tensor between two Python floats or ints, read in C as numbers: the answer of
        # the path through their tensors (asarray(number, dtype)), its dtype and bytes, or its error, for NaNs,
        # infinities and signed zeros among the elements and as bounds, bounds no float32 holds, bounds crossed, past float32 and an int no
        # double holds; int64 and complex Tensors and other bounds through the tensors as before.
        def through_tensors(*args):
            numerical._WEAK_BOUNDS = ()
            try:
                return numerical.clip(*args)
            finally:
                numerical._WEAK_BOUNDS = (float, int)
        bounds = [(-0.5, 0.5), (0.1, 0.7), (-0.7, -0.1), (0, 1), (1e300, -1e300), (2**70, 3), (0.5, -0.5), (-0.0, 0.0), (0.0, -0.0),
                  (float("nan"), 1.0), (1, float("inf")), (10**400, 1), (-3, 2**1000), (True, 2.0), (1j, 2.0)]
        values = np.array([np.nan, -np.inf, -1, -0.0, 0.0, 0.3, 2, np.inf, 3e38])
        for dtype in ("float64", "float32", "int64", "complex128"):
            x = numerical.asarray(values if dtype != "int64" else np.arange(-4, 5), dtype)
            for low, high in bounds:
                with self.subTest(dtype=dtype, low=low, high=high):
                    try:
                        want = through_tensors(x, low, high)
                    except Exception as caught:  # noqa: BLE001 - the same error either way
                        with self.assertRaises(type(caught)):
                            numerical.clip(x, low, high)
                        continue
                    got = numerical.clip(x, low, high)
                    self.assertEqual((got.dtype, np.asarray(got).tobytes()), (want.dtype, np.asarray(want).tobytes()))
        self.assertIs(numerical._numerical._clip(numerical.asarray([1, 2], "int64"), 0, 1), NotImplemented)
        self.assertIs(numerical._numerical._clip(numerical.asarray([1.0]), 10**400, 1), NotImplemented)

    def test_the_operands_the_short_path_leaves_answer_as_before(self):
        # Two dtypes promote; a bool Tensor and an int64 one beside a number take the promoting path (an int there is
        # exact, past int64 compared as NumPy 2 compares it); a complex number promotes; a complex Tensor has no order,
        # floor division or remainder; an int no double holds overflows; anything else is NotImplemented.
        fast_binary, fast_compare = numerical._numerical._fast_binary, numerical._numerical._fast_compare
        t, single = numerical.asarray([1.0, 2.0]), numerical.asarray(np.array([1.0, 2.0], np.float32))
        mask = numerical.asarray([True, False])
        self.assertEqual((t + single).dtype, "float64")
        self.assertEqual((single + 2j).dtype, "complex64")
        self.assertEqual((mask + 1.5).dtype, "float64")
        np.testing.assert_array_equal(np.asarray(mask < 0.5), [False, True])
        with self.assertRaises(OverflowError):
            t + 10**400
        z = numerical.asarray([1 + 1j])
        with self.assertRaises(TypeError):
            z < 1.0
        with self.assertRaises(TypeError):
            z // 2.0
        for args in (("+", t, single), ("+", mask, mask), ("+", mask, 1.0), ("+", 1.0, 2.0), ("+", t, 2j), ("+", t, True),
                     ("+", t, [1.0]), ("@", t, t), ("+", [1.0], t)):
            self.assertIs(fast_binary(*args), NotImplemented)
        for args in (("<", t, single), ("<", mask, 1.0), ("<", 1.0, t), ("<", t, 2j), ("<", t, True), ("<", t, [1.0])):
            self.assertIs(fast_compare(*args), NotImplemented)
        if numerical.asarray(np.arange(2)).dtype == "int64":
            ints = numerical.asarray(np.array([2**60, -(2**60)]))
            np.testing.assert_array_equal(np.asarray(ints + 1), [2**60 + 1, -(2**60) + 1])
            np.testing.assert_array_equal(np.asarray(ints < 2**70), [True, True])


class OperatorsInC(unittest.TestCase):
    """Tensor's operators, their reflections and its comparisons are methods in C (numerical._numerical._fast_operators)
    that keep the Python methods (numerical._arithmetic's and _comparison's) for all but their short path: for every
    operand, the Python method's answer, to the bit, or its exception."""

    METHODS = {"__add__": ("+", False), "__radd__": ("+", True), "__sub__": ("-", False), "__rsub__": ("-", True),
               "__mul__": ("*", False), "__rmul__": ("*", True), "__truediv__": ("/", False),
               "__rtruediv__": ("/", True), "__lt__": ("<", None), "__le__": ("<=", None), "__eq__": ("==", None),
               "__ne__": ("!=", None), "__gt__": (">", None), "__ge__": (">=", None),
               "__pow__": ("^", False), "__rpow__": ("^", True), "__floordiv__": ("|", False), "__rfloordiv__": ("|", True),
               "__mod__": ("%", False), "__rmod__": ("%", True)}

    @staticmethod
    def python_method(op, reflected):
        return numerical._comparison(op) if reflected is None else numerical._arithmetic(op, reflected=reflected)

    @staticmethod
    def outcome(call):
        try:
            answer = call()
        except Exception as caught:
            return type(caught), str(caught)
        if isinstance(answer, numerical.Tensor):
            return answer.dtype, answer.shape, answer.tobytes()
        return answer

    def operands(self):
        tensors = [numerical.asarray([[1.5, -2.0, 0.0], [3.0, 0.25, -0.0]]), numerical.asarray([2.0, -1.0, 0.5]),
                   numerical.asarray([[1 + 2j, -3j, 0.5]]), numerical.asarray([1.5, 2.5, -0.5], "float32"),
                   numerical.asarray([1j, 2.0, -1.0], "complex64"), numerical.asarray([[3, -4, 0]]),
                   numerical.asarray([True, False, True]), numerical.asarray(2.5), numerical.zeros((0, 3)),
                   numerical.ones(4)]
        others = [2.0, 3, -0.0, 0, 2 ** 70, 1e308, float("nan"), True, 1 + 2j, [1.0, 2.0, 3.0], (1, 2, 3), "x", None]
        if np is not None:
            others += [np.float64(2.0), np.arange(3.0), np.ones((2, 3), np.float32), np.int64(4)]
        return tensors, others

    def test_each_method_gives_the_python_methods_answer(self):
        tensors, others = self.operands()
        for name, (op, reflected) in self.METHODS.items():
            python_method = self.python_method(op, reflected)
            self.assertNotEqual(type(numerical.Tensor.__dict__[name]).__name__, "function", name)
            for self_operand in tensors:
                for other in tensors + others:
                    with self.subTest(method=name, operand=(self_operand.dtype, self_operand.shape), other=repr(other)[:40]):
                        got = self.outcome(lambda: getattr(self_operand, name)(other))
                        want = self.outcome(lambda: python_method(self_operand, other))
                        self.assertEqual(got, want)
                        self.assertEqual(self.outcome(lambda: getattr(self_operand, name)(other=other)), want)

    def test_the_operators_take_the_c_methods(self):
        t, u = numerical.asarray([1.0, 2.0]), numerical.asarray([3.0, 5.0])
        for op, want in ((t + u, [4.0, 7.0]), (t - u, [-2.0, -3.0]), (t * u, [3.0, 10.0]), (t / u, [1 / 3, 0.4]),
                         (2.0 - t, [1.0, 0.0]), (2 / u, [2 / 3, 0.4]), (3 * t, [3.0, 6.0]), (1 + t, [2.0, 3.0]),
                         (t < u, [True, True]), (t >= 2, [False, True]), (t == 1.0, [True, False]),
                         (2 > t, [True, False]), (t != u, [True, True])):
            self.assertEqual(op.tolist(), want)
        with self.assertRaises(TypeError):
            numerical.Tensor.__add__(t)  # one operand: the Python method's error
        with self.assertRaises(RuntimeError):
            numerical._numerical._fast_operators(numerical.Tensor, {name: numerical._comparison("<") for name in self.METHODS})



class FunctionsInC(unittest.TestCase):
    """add, subtract, multiply, divide and the six comparisons are functions in C (numerical._numerical._fast_functions)
    that keep the Python functions for all but Tensors, weak numbers and NumPy arrays: for every pair of operands, the
    Python function's answer, to the bit, or its exception."""

    ARITHMETIC = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
    RELATIONS = {"less": "<", "less_equal": "<=", "equal": "==", "not_equal": "!=", "greater": ">",
                 "greater_equal": ">="}

    @staticmethod
    def python_function(name):
        """The Python function numerical/__init__.py defines for `name`, built again from the same steps."""
        if name in FunctionsInC.RELATIONS:
            return numerical._compared(FunctionsInC.RELATIONS[name], name)
        op = FunctionsInC.ARITHMETIC[name]

        def function(x1, x2, /):
            result = numerical._borrowed_arithmetic(op, x1, x2)
            if result is not NotImplemented:
                return result
            return ARITHMETIC[op](*numerical._binary_operands(x1, x2))

        return function

    @staticmethod
    def outcome(call):
        """OperatorsInC.outcome, a NumPy array's answer by its dtype, shape and bytes."""
        answer = OperatorsInC.outcome(call)
        if np is not None and isinstance(answer, np.ndarray):
            return type(answer), answer.dtype, answer.shape, answer.tobytes()
        return answer

    def test_each_function_gives_the_python_functions_answer(self):
        tensors, others = OperatorsInC().operands()
        if np is not None:
            class Sub(np.ndarray):
                pass

            others += [np.arange(3.0).view(Sub), np.array([[1 + 1j, 2, 3]]), np.array([True, False, True]),
                       np.arange(3), np.ones(4)]
        operands = tensors + others
        for name in list(self.ARITHMETIC) + list(self.RELATIONS):
            ours, python_function = getattr(numerical, name), self.python_function(name)
            self.assertEqual(type(ours).__name__, "builtin_function_or_method", name)
            for x in operands:
                for y in operands:
                    with self.subTest(function=name, x=repr(x)[:40], y=repr(y)[:40]):
                        with np.errstate(all="ignore") if np else contextlib.nullcontext():  # the operands' zeros, on purpose
                            want = self.outcome(lambda: python_function(x, y))
                            self.assertEqual(self.outcome(lambda: ours(x, y)), want)
            t = numerical.asarray([1.0, 2.0])
            for args, keywords in (((t,), {}), ((t, t, t), {}), ((), {"x1": t, "x2": t}), ((t,), {"x2": t})):
                with self.subTest(function=name, arguments=len(args), keywords=sorted(keywords)):
                    with self.assertRaises(TypeError):  # the Python function's: x1 and x2 positional, two of them
                        ours(*args, **keywords)

    def test_the_functions_read_as_numericals(self):
        import inspect
        import pickle
        for name in list(self.ARITHMETIC) + list(self.RELATIONS):
            function = getattr(numerical, name)
            self.assertEqual((function.__name__, function.__module__), (name, "numerical"))
            self.assertEqual(str(inspect.signature(function)), "(x1, x2, /)")
            op = self.ARITHMETIC.get(name) or self.RELATIONS[name]
            self.assertTrue(function.__doc__.startswith(f"``x1 {op} x2`` element") and f"``numpy.{name}``" in function.__doc__)
            self.assertIs(pickle.loads(pickle.dumps(function)), function)
        self.assertIs(numerical.true_divide, numerical.divide)
        with self.assertRaises(RuntimeError):
            numerical._numerical._fast_functions({name: print for name in list(self.ARITHMETIC) + list(self.RELATIONS)})


class ElementsAsVectors(unittest.TestCase):
    """What tensors of rank 0 answer in C without the loops: the bits, dtypes and refusals of the same tensors of rank 1."""

    VALUES = {"float64": [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e308, -1e-310, 0.1, 7.3, math.inf, -math.inf, math.nan],
              "int64": [0, 1, -1, 2, 3, -7, 2 ** 31, 2 ** 62, 2 ** 63 - 1, -2 ** 63], "bool": [False, True],
              "complex128": [0j, 1 + 0j, 1 - 2j, complex(-0.0, 0.0), complex(math.inf, 1.0), complex(math.nan, 0.5), 2 + 0j]}
    VALUES["float32"] = VALUES["float64"]
    VALUES["complex64"] = VALUES["complex128"]
    OPERATORS = (operator.add, operator.sub, operator.mul, operator.truediv, operator.pow, operator.floordiv, operator.mod, operator.lt,
                 operator.le, operator.eq, operator.ne, operator.gt, operator.ge)

    @staticmethod
    def answer(function, *operands):
        try:
            result = function(*operands)
        except (ValueError, TypeError, ArithmeticError) as refused:
            return type(refused), str(refused)
        return result.dtype, result.tobytes()

    def assertAsVectors(self, function, x, y, dtype, other):
        """Both of rank 0 as both of rank 1; a Python number for `y`, and for `x`, too."""
        a, b = numerical.asarray(x, dtype), numerical.asarray(y, other)
        self.assertEqual(self.answer(function, a, b), self.answer(function, a.reshape(1), b.reshape(1)), (function, x, y, dtype, other))
        if type(y) in (int, float):
            self.assertEqual(self.answer(function, a, y), self.answer(function, a.reshape(1), y), (function, x, y, dtype))
            left = numerical.asarray([y], dtype) if function is operator.pow and dtype != "bool" and (dtype != "int64" or type(y) is int) else y
            # (an exponent alone, no longer in rank than the base, is taken by its own rule: 0.5 a square root)
            self.assertEqual(self.answer(function, y, a), self.answer(function, left, a.reshape(1)), (function, y, x, dtype))

    def test_the_operators(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for dtype, values in self.VALUES.items():
                for function in self.OPERATORS:
                    for x, y in itertools.product(values, values):
                        self.assertAsVectors(function, x, y, dtype, dtype)
            for dtype, other in itertools.permutations(self.VALUES, 2):
                for function in self.OPERATORS:
                    for x, y in itertools.product(self.VALUES[dtype][1:5], self.VALUES[other][1:5]):
                        self.assertAsVectors(function, x, y, dtype, other)

    def test_a_sign_and_a_magnitude(self):
        for dtype, values in self.VALUES.items():
            for value in values:
                for function in (operator.neg, abs):
                    t = numerical.asarray(value, dtype)
                    self.assertEqual(self.answer(function, t), self.answer(function, t.reshape(1)), (function, value, dtype))
                    self.assertIs(type(t), numerical.Tensor)

    def test_an_element_as_a_number(self):
        for dtype, values in self.VALUES.items():
            for value in values:
                t = numerical.asarray(value, dtype)
                kept = t.tolist()
                for of_one in (t, t.reshape(1), t.reshape(1, 1)):
                    self.assertEqual((type(of_one.item()), repr(of_one.item())), (type(kept), repr(kept)))
                    self.assertIs(bool(of_one), bool(kept))
                for convert in (float, int):
                    try:
                        expected = repr(convert(kept))
                    except (TypeError, ValueError, OverflowError) as refused:
                        with self.assertRaises(type(refused)) as raised:
                            convert(t)
                        self.assertEqual(str(raised.exception), str(refused))
                    else:
                        self.assertEqual(repr(convert(t)), expected)
        several = numerical.arange(6.0).reshape(2, 3)
        self.assertEqual((several.item(4), several.item(1, 2), several.item((0, 1)), several.item(-1)), (4.0, 5.0, 1.0, 5.0))
        for refused, message in ((lambda: several.item(), "can only convert an array of size 1"), (lambda: several.item(6), "out of bounds"),
                                 (lambda: bool(several), "ambiguous"), (lambda: float(several[0]), "rank-0"), (lambda: int(several[0, :1]), "rank-0")):
            with self.assertRaisesRegex((ValueError, IndexError, TypeError), message):
                refused()

    def test_an_element_read(self):
        base = numerical.arange(24.0).reshape(2, 3, 4)
        for t in (base, numerical.permute_dims(base, (2, 0, 1)), base[:, ::-1, 1:], base.astype("int64"), base.astype("complex64") * 1j, base > 7):
            flat, extents = t.ravel().tolist(), t.shape
            for place, index in enumerate(itertools.product(*map(range, extents))):
                for key in (index, tuple(i - n for i, n in zip(index, extents))):
                    self.assertEqual((t[key].shape, t[key].dtype, t[key].tolist()), ((), t.dtype, flat[place]))
        line = base[1, 2]
        self.assertEqual([line[k].tolist() for k in (0, -1, 1)], [20.0, 23.0, 21.0])
        self.assertEqual([x.tolist() for x in line], line.tolist())
        self.assertEqual([x.shape for x in base], [(3, 4)] * 2)
        for key in (4, -5, 2 ** 70, (0, 0), (0,) * 5):
            with self.assertRaises(IndexError):
                line[key]
        for key in ((0, 0, 4), (2, 0, 0), (0, -4, 0), (0, 0, 2 ** 70), (0, 0, 0, 0)):
            with self.assertRaises(IndexError):
                base[key]
        self.assertEqual(line[True].shape, (1, 4))  # a bool is a mask
        self.assertEqual(base[1, 2, None].shape, (1, 4))
        self.assertEqual(numerical.asarray(3.0)[()].tolist(), 3.0)

    def test_a_key_read_within_a_key(self):
        t = numerical.arange(60.0).reshape(3, 4, 5)

        class Bound:
            def __index__(self):
                return int(t[1:3, 2:4, ::2].tolist()[0][0][0]) - 29  # 1

        self.assertEqual(t[Bound():, :2, 3].tolist(), t[1:, :2, 3].tolist())
        self.assertEqual(t[0:2, Bound():3, Bound():].tolist(), t[0:2, 1:3, 1:].tolist())


if __name__ == "__main__":
    unittest.main()
