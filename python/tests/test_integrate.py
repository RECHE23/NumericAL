"""numerical.integrate against scipy.integrate where SciPy is installed: quad (every routine and weight: values, error
estimates, infodicts, warnings and refusals) to the bit, its multiply-adds fused where SciPy's build fuses them; trapezoid, cumulative_trapezoid, simpson,
cumulative_simpson and romb to the bit along a line laid contiguously (numerical sums any line by pairwise halving,
where NumPy adds the lines of another axis one after the other), but for a NaN's sign and payload (where two NaNs meet,
x86 gives the first operand's, and the compilers order the operands their own ways); SciPy's refusals, their types and
messages. Without SciPy, the rules' exact values."""

import contextlib
import io
import math
import unittest
import warnings

import numerical
import numerical.integrate as ni

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy
    import scipy.integrate as si
except ImportError:  # pragma: no cover
    si = None

# the rules over samples as SciPy 1.18 takes them (simpson's steps and refusals changed with it)
_SCIPY_118 = si is not None and tuple(int(part) for part in scipy.__version__.split(".")[:2]) >= (1, 18)


def _outcome(call):
    """What `call` answers: its value's dtype, shape and bytes, or its exception's type and message; and what it
    printed."""
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            value = np.asarray(call())
    except Exception as error:  # noqa: BLE001  (SciPy's refusals, whatever their type)
        kind = next(base.__name__ for base in (ValueError, TypeError, IndexError, Exception) if isinstance(error, base))
        return ("raise", kind, str(error)), printed.getvalue()
    return ("value", str(value.dtype), value.shape, value.tobytes()), printed.getvalue()


def _bits_but_nans(outcome):
    """`outcome` with a floating value's NaNs set apart: their places, and the bytes of every other part."""
    if outcome[0][0] != "value" or outcome[0][1][0] not in "fc":
        return outcome
    value = np.frombuffer(outcome[0][3], outcome[0][1])
    parts = value.view(value.real.dtype) if value.dtype.kind == "c" else value
    nans = np.isnan(parts)
    return (outcome[0][:3] + (nans.tobytes(), parts[~nans].tobytes())), outcome[1]


@unittest.skipIf(not _SCIPY_118, "SciPy 1.18 or later is not installed")
class AgainstSciPy(unittest.TestCase):
    """Random samples of every rule, rank 1 to 3, every axis, real, single, complex and integer, some with a NaN or an
    infinity, against SciPy's answers."""

    def same(self, name, args, kwargs):
        want = _outcome(lambda: getattr(si, name)(*args, **kwargs))
        got = _outcome(lambda: getattr(ni, name)(*[numerical.asarray(a) for a in args],
                                                **{k: numerical.asarray(v) if isinstance(v, np.ndarray) else v
                                                   for k, v in kwargs.items()}))
        self.assertEqual(_bits_but_nans(want), _bits_but_nans(got), f"{name} {[a.shape for a in args]} {kwargs}")

    def test_random_samples(self):
        rng = np.random.default_rng(2026)
        for trial in range(300):
            n = int(rng.integers(0, 12)) if trial % 3 else int(rng.choice([1, 2, 3, 4, 5, 9, 17, 33]))
            dtype = str(rng.choice(["float64", "float32", "complex128", "int64"]))
            if dtype == "int64":
                y = rng.integers(-9, 10, size=n)
            else:
                y = (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)).astype(dtype)
                if dtype == "complex128":
                    y = y + 1j * rng.standard_normal(n)
                if trial % 5 == 0 and n:
                    y[rng.integers(0, n)] = rng.choice([np.nan, np.inf, -np.inf, -0.0])
            rank = int(rng.integers(1, 4))
            axis = int(rng.integers(-rank, rank))
            shape = [int(rng.integers(1, 4)) for _ in range(rank)]
            shape[axis] = n
            # every line the same samples, laid along the last axis then moved: each line's sums NumPy's pairwise ones
            lines = np.broadcast_to(y, tuple(shape[:axis % rank] + shape[axis % rank + 1:]) + (n,)).copy()
            y_nd = np.moveaxis(lines, -1, axis)
            x = np.cumsum(rng.choice([0.0, 0.5, 1.25, 0.1], n)) if trial % 4 else rng.integers(-5, 30, n) * 1.0
            dx = float(rng.choice([1.0, 0.5, 3.0, -0.25]))
            last = np.ascontiguousarray(np.moveaxis(y_nd, axis, -1))
            for args, kwargs in (((last,), {"dx": dx}), ((last, x), {})):
                self.same("trapezoid", args, kwargs)
                self.same("simpson", args[:1], dict(kwargs, x=args[1]) if len(args) > 1 else kwargs)
                for initial in (None, 0):
                    self.same("cumulative_trapezoid", args, dict(kwargs, initial=initial))
            if n and (n - 1) & (n - 2) == 0 or n in (1, 2):
                self.same("romb", (last,), {"dx": dx})
            rising = np.cumsum(rng.uniform(0.05, 2.0, n))
            self.same("simpson", (last,), {"x": rising})  # spacings rounded: x ** 3 is not x * x * x
            for kwargs in ({"dx": dx}, {"x": rising}, {"x": rising, "initial": 2.5}, {"dx": dx, "initial": 0.0}):
                self.same("cumulative_simpson", (y_nd,), dict(kwargs, axis=axis))

    def test_another_axis(self):
        rng = np.random.default_rng(16)
        for n in (2, 3, 4, 5, 8):  # sums of fewer than eight terms: sequential in NumPy's pairwise sum too
            y = rng.standard_normal((n, 3))
            x = np.cumsum(rng.uniform(0.1, 1.0, n))
            # the elementwise steps along axis 0, the sums of short lines alike in both orders
            self.same("simpson", (y,), {"x": x, "axis": 0})
            self.same("cumulative_trapezoid", (y, x), {"axis": 0, "initial": 0})
            self.same("cumulative_simpson", (y,), {"x": np.broadcast_to(x[:, None], (n, 3)).copy(), "axis": 0})
            self.same("cumulative_simpson", (y,), {"dx": rng.uniform(0.1, 1.0, (1, 3)), "axis": 0, "initial":
                                                   rng.standard_normal((1, 3))})
            self.same("trapezoid", (y, np.broadcast_to(x[:, None], (n, 3)).copy()), {"axis": 0})
            self.same("simpson", (y,), {"x": np.broadcast_to(x[:, None], (n, 3)).copy(), "axis": 0})

    def test_signed_zeros(self):
        for n in range(1, 6):
            for signs in range(1 << n):
                y = np.array([-0.0 if signs >> k & 1 else 0.0 for k in range(n)])
                for dx in (1.0, -1.0):
                    self.same("trapezoid", (y,), {"dx": dx})
                    self.same("simpson", (y,), {"dx": dx})
                    self.same("simpson", (y,), {"x": np.arange(n) * dx})
                    self.same("cumulative_trapezoid", (y,), {"dx": dx})
                    self.same("cumulative_simpson", (y,), {"dx": dx})
                    if n in (2, 3, 5):
                        self.same("romb", (y,), {"dx": dx})

    def test_points_of_a_lower_rank(self):
        rng = np.random.default_rng(3)
        y = rng.standard_normal((2, 3, 5))
        x = np.cumsum(rng.uniform(0.1, 1.0, (3, 5)), axis=-1)
        self.same("trapezoid", (y, x), {})

    def test_refusals(self):
        cases = [
            ("cumulative_trapezoid", (np.zeros(0),), {}),
            ("cumulative_trapezoid", (np.zeros((2, 3)), np.zeros((2, 3, 1))), {}),
            ("cumulative_trapezoid", (np.zeros(3), np.zeros(4)), {}),
            ("cumulative_trapezoid", (np.zeros(3),), {"initial": 1.0}),
            ("cumulative_trapezoid", (np.zeros(3),), {"initial": np.zeros(1)}),
            ("simpson", (np.zeros((2, 3)), np.zeros((2, 3, 1))), {}),
            ("simpson", (np.zeros(3), np.zeros(4)), {}),
            ("simpson", (np.zeros(0),), {}),
            ("simpson", (np.zeros((1, 0)), np.zeros(0)), {}),
            ("cumulative_simpson", (np.zeros(4),), {"axis": 1}),
            ("cumulative_simpson", (np.zeros(4),), {"x": np.zeros(3)}),
            ("cumulative_simpson", (np.zeros(4),), {"x": np.array([0.0, 1.0, 1.0, 2.0])}),
            ("cumulative_simpson", (np.zeros((2, 4)),), {"dx": np.ones(3)}),
            ("cumulative_simpson", (np.zeros((2, 4)),), {"initial": np.ones(3)}),
            ("cumulative_simpson", (np.zeros(4, np.float32),), {"initial": 1j}),
            ("romb", (np.zeros(4),), {}),
            ("romb", (np.zeros(0),), {}),
        ]
        for name, args, kwargs in cases:
            want = _outcome(lambda: getattr(si, name)(*args, **kwargs))
            self.assertEqual(want[0][0], "raise", f"{name} {kwargs}")
            self.same(name, args, kwargs)

    def test_romb_prints_its_table(self):
        for y in (np.arange(9.0), np.array([1.0, 2.0]), np.zeros((2, 3))):
            for show in (True, (3, 12), (2,)):
                self.same("romb", (y,), {"show": show})


def _quad_outcome(quad, *args, **kwargs):
    """What `quad` answers: its floats by their bits, an infodict's arrays by their meaningful entries (the first `last`,
    `iord`'s first ones), its warnings; or its refusal."""

    def norm(value, last=None):
        if isinstance(value, dict):
            last = value.get("last", value.get("lst", last))
            meaningful = {"iord": min(last or 0, 2), "ndin": len(value["pts"]) - 1 if "pts" in value else 0}
            return {key: (norm(item, last) if key not in meaningful else (key, np.asarray(item)[:meaningful[key]].tolist()))
                    for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(norm(item, last) for item in value)
        if isinstance(value, float):
            return ("float", value.hex())
        if isinstance(value, complex):
            return ("complex", value.real.hex(), value.imag.hex())
        if hasattr(value, "shape"):
            array = np.asarray(value)
            return ("array", array.dtype.kind, array.reshape(-1)[:last].tolist() if last is not None and array.ndim == 1
                    else array.shape)
        return value

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = quad(*args, **kwargs)
        except Exception as error:  # noqa: BLE001  (SciPy's refusals, whatever their type)
            kind = next(base.__name__ for base in (ValueError, TypeError, Exception) if isinstance(error, base))
            return ("raise", kind, str(error)), [str(w.message) for w in caught]
    return ("value", norm(value)), [(type(w.message).__name__, str(w.message)) for w in caught]


@unittest.skipIf(si is None, "SciPy is not installed")
class QuadAgainstSciPy(unittest.TestCase):
    """quad and SciPy's on integrands of exactly rounded operations, then of the platform's functions, every routine."""

    def same(self, *args, **kwargs):
        self.assertEqual(_quad_outcome(si.quad, *args, **kwargs), _quad_outcome(ni.quad, *args, **kwargs),
                         f"{args[1:]} {kwargs}")

    def test_finite_infinite_and_break_points(self):
        functions = (lambda x: x * x * x - 2.0 * x, lambda x: 1.0 / (1.0 + x * x), lambda x: 1.0 / math.sqrt(x) if x > 0 else 0.0,
                     lambda x: 1.0 if x > 0.3 else 0.0, lambda x: 1.0 / x if x > 0 else 0.0, math.sin, math.exp,
                     lambda x: math.sin(1.0 / x) if x else 0.0, lambda x: 0.0)
        for f in functions:
            for a, b in ((0.0, 1.0), (1.0, 0.0), (-1.0, 2.0), (0.0, 10.0)):
                for kwargs in ({}, {"full_output": 1}, {"limit": 3}, {"limit": 0}, {"epsabs": 0.0, "epsrel": 1e-13},
                               {"epsabs": 0.0, "epsrel": 1e-30}, {"points": [0.3, 0.5]}, {"points": [0.5], "full_output": 1},
                               {"points": [5.0]}, {"points": [0.1] * 60}):
                    self.same(f, a, b, **kwargs)
        for f in (lambda x: math.exp(-abs(x)), lambda x: 1.0 / (1.0 + x * x), lambda x: 1.0 / (1.0 + abs(x))):
            for a, b in ((0.0, math.inf), (-math.inf, 0.5), (-math.inf, math.inf), (math.inf, 0.0)):
                for kwargs in ({}, {"full_output": 1}, {"limit": 3}, {"points": [1.0]}):
                    self.same(f, a, b, **kwargs)
        self.same(lambda x, p, q: p * x + q, 0.0, 2.0, args=(3.0, 1.0))
        self.same(lambda x, p: p * x, 0.0, 2.0, args=3.0)
        self.same(lambda x: x, 2.0, 2.0, full_output=1)
        self.same(lambda x: x, math.inf, math.inf)

    def test_weights(self):
        cases = [
            (lambda x: 1 / (1 + x * x), 0, 2, {"weight": "cauchy", "wvar": 0.5}),
            (lambda x: 1 / (1 + x * x), 0, 1, {"weight": "cauchy", "wvar": 0.5, "full_output": 1, "limit": 3}),
            (lambda x: 1.0, 0, 1, {"weight": "alg", "wvar": (-0.5, 0)}), (lambda x: x, 0, 1, {"weight": "alg-log", "wvar": [0.3, 0.2]}),
            (lambda x: x, 1, 0, {"weight": "alg-loga", "wvar": (0.3, 0.2)}), (lambda x: x, 0, 1, {"weight": "alg-logb", "wvar": (-0.9, -0.9)}),
            (lambda x: math.exp(-x), 0, math.inf, {"weight": "cos", "wvar": 1.0}),
            (lambda x: math.exp(x), -math.inf, 0, {"weight": "sin", "wvar": 1.0}),
            (lambda x: math.exp(x), -math.inf, 0, {"weight": "cos", "wvar": 2.0}), (lambda x: x, 0, 10, {"weight": "sin", "wvar": 30.0}),
            (lambda x: x, 0, 10, {"weight": "cos", "wvar": -30.0, "full_output": 1}),
            (lambda x: 1 / (1 + x), 0, math.inf, {"weight": "sin", "wvar": 5.0, "full_output": 1}),
            (lambda x: 1 / (1 + x), 0, math.inf, {"weight": "cos", "wvar": 0.1, "limlst": 3}),
            (lambda x: math.exp(-x), 0, math.inf, {"weight": "cos", "wvar": 0.0}),
            (lambda x: x, 0, 1, {"weight": "cauchy", "wvar": 0}), (lambda x: x, 0, 1, {"weight": "alg", "wvar": (-2, 0)}),
            (lambda x: x, 0, 1, {"weight": "cos", "wvar": 1, "maxp1": 0}), (lambda x: x, 0, 1, {"weight": "foo", "wvar": 1}),
            (lambda x: x, 0, 1, {"weight": "alg", "wvar": (1, 2, 3)}), (lambda x: x, 0, 1, {"weight": "alg", "wvar": [1, 2, 3]}),
            (lambda x: x, 0, 1, {"weight": "alg", "wvar": 5}), (lambda x: x, 0, 1, {"weight": "alg", "wvar": "ab"}),
            (lambda x: x, 0, 1, {"weight": "alg", "wvar": None}), (lambda x: x, 0, 1, {"weight": "alg", "wvar": (None, 1.0)}), (lambda x: x, -math.inf, math.inf, {"weight": "cos", "wvar": 1}),
            (lambda x: x, 0, math.inf, {"weight": "cauchy", "wvar": 1}), (lambda x: x, 0, 1, {"weight": "cauchy", "wvar": 0.5, "points": [0.2]}),
            (lambda x: x, 0, math.inf, {"weight": "cos", "wvar": 1, "epsabs": 0}), (lambda x: x, 0, math.inf, {"weight": "cos", "wvar": 1, "limlst": 2}),
            (lambda x: x, 0, 1, {"weight": "cos", "wvar": 3, "limit": 0}), (lambda x: x, 0, math.inf, {"weight": "sin", "wvar": 3, "limit": 0}),
            (lambda x: x, 0, 1, {"weight": "cauchy", "wvar": 0.5, "limit": 0}), (lambda x: x, 0, 1, {"weight": "alg", "wvar": (0, 0), "limit": 0}),
            (lambda x: x, 0, 1, {"weight": "alg", "wvar": (0, 0), "limit": 1}), (lambda x: x, 0, 1, {"points": [2.0], "limit": 0}),
            (lambda x: x, 0, 1, {"points": [0.5], "limit": 0}), (lambda x: x, 0, 1, {"points": [0.5], "limit": 1}),
            (lambda x: x, 0, 1, {"epsabs": 0, "limit": 0}), (lambda x: x, 0, 1, {"weight": "cos", "wvar": 3, "limit": 0, "full_output": 1}),
            (lambda x: 1.0 / math.sqrt(x) if x > 0 else 0.0, 0, 1, {"limit": 2}),
        ]
        for f, a, b, kwargs in cases:
            self.same(f, a, b, **kwargs)
        # the moments of a first call serve a second (wopts)
        first = si.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, full_output=1)[2]
        mine = ni.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, full_output=1)[2]
        self.assertEqual(mine["momcom"], first["momcom"])
        self.assertEqual(ni.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, wopts=(mine["momcom"], mine["chebmo"])),
                         si.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, wopts=(first["momcom"], first["chebmo"])))
        with self.assertRaisesRegex(ni.error, "Chebyshev moment array has the wrong size."):
            ni.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, wopts=(1, [[1.0]]))
        with self.assertRaisesRegex(ValueError, "The input is invalid."):  # a count of levels past the table
            ni.quad(lambda x: x, 0, 10, weight="cos", wvar=25.0, wopts=(1000, mine["chebmo"]))

    def test_complex_functions(self):
        f = lambda x: complex(x, 2.0 * x)  # noqa: E731
        self.same(f, 0.0, 1.0, complex_func=True)
        self.same(f, 0.0, 1.0, complex_func=True, full_output=1)
        self.same(f, 3.0, 3.0, complex_func=True, full_output=1)
        # a reversed interval negates the integral, where SciPy 1.18 returns the forward one
        forward = ni.quad(f, 0.0, 1.0, complex_func=True)
        self.assertEqual(ni.quad(f, 1.0, 0.0, complex_func=True), (-forward[0], forward[1]))

    def test_multiple_integrals(self):
        for name, args, kwargs in (
                ("dblquad", (lambda y, x: x * y, 0.0, 2.0, 0.0, 1.0), {}),
                ("dblquad", (lambda y, x: math.sin(x * y), 0, 1, lambda x: x, lambda x: 2 * x), {}),
                ("dblquad", (lambda y, x, c: c * x + y, 0, 1, 0, 1), {"args": (3.0,), "epsabs": 1e-12}),
                ("tplquad", (lambda z, y, x: x * y * z, 0, 1, 0, lambda x: x, lambda x, y: x, lambda x, y: x + y), {}),
                ("nquad", (lambda x, y: x + y, [[0, 1], [0, 2]]), {"full_output": True}),
                ("nquad", (lambda x, y, c: x * y * c, [lambda y, c: [0, y], [0, 1]]), {"args": (2.0,), "opts": [{"points": [0.5]}, {}]}),
                ("nquad", (lambda x, y: 1.0 / math.sqrt(x) if x > 0 else 0.0, [[0, 1], [0, 1]]), {"opts": {"limit": 5}})):
            self.assertEqual(_quad_outcome(getattr(si, name), *args, **kwargs), _quad_outcome(getattr(ni, name), *args, **kwargs),
                             f"{name} {kwargs}")
        with self.assertRaisesRegex(ValueError, "unexpected kwargs"):
            ni._NQuad(lambda x: x, [ni._RangeFunc([0, 1])], [ni._OptFunc({})], False).integrate(other=1)

    def test_a_python_error_ends_the_integration(self):
        def failing(x):
            if x > 0.5:
                raise ZeroDivisionError("from the integrand")
            return x

        with self.assertRaisesRegex(ZeroDivisionError, "from the integrand"):
            ni.quad(failing, 0.0, 1.0)
        with self.assertRaisesRegex(TypeError, "must be real number, not complex"):
            ni.quad(lambda x: 1j, 0.0, 1.0)
        self.same(lambda x: 1j, 0.0, 1.0)


class QuadExactValues(unittest.TestCase):
    """quad's answers where they are exact, SciPy or not."""

    def test_a_limit_that_is_nan(self):
        nan, inf = math.nan, math.inf
        for a, b in ((0.0, nan), (nan, 0.0), (nan, nan), (-inf, nan), (nan, inf), (inf, nan), (0, numerical.asarray(nan))):
            for options in ({}, {"weight": "cos", "wvar": 3.0}, {"weight": "cauchy", "wvar": 0.5}, {"points": [0.5]}):
                with self.subTest(a=a, b=b, options=options), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        value = ni.quad(math.cos, a, b, **options)[0]
                    except ValueError:  # break points that lie within no limits
                        self.assertIn("points", options)
                    else:
                        self.assertTrue(math.isnan(value))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = ni.quad(lambda x: complex(x, 1.0), 0.0, nan, complex_func=True)[0]
            self.assertTrue(math.isnan(value.real) and math.isnan(value.imag))
            self.assertTrue(math.isnan(ni.quad(math.cos, 0.0, nan, full_output=1)[0]))
            self.assertTrue(math.isnan(ni.dblquad(lambda y, x: 1.0, 0.0, nan, 0.0, 1.0)[0]))
            self.assertTrue(math.isnan(ni.dblquad(lambda y, x: 1.0, 0.0, 1.0, 0.0, nan)[0]))

    def test_without_scipy_the_platform_decides_the_fused_rule(self):
        import platform
        import sys
        saved, held = ni._scipy_quad_fused, sys.modules.pop("scipy.integrate", None)
        try:
            ni._scipy_quad_fused = None
            arm64 = sys.platform in ("darwin", "linux") and platform.machine().lower() in ("arm64", "aarch64")
            self.assertEqual(ni._fuses(), arm64)
        finally:
            ni._scipy_quad_fused = saved
            if held is not None:
                sys.modules["scipy.integrate"] = held

    def test_values(self):
        self.assertEqual(ni.quad(lambda x: x * x * x, 0.0, 2.0), (4.0, 4.440892098500626e-14))
        self.assertEqual(ni.quad(lambda x: 2.0, 0.0, 1.0)[0], 2.0)
        self.assertEqual(ni.quad(lambda x: x, 2.0, 2.0), (0.0, 0.0))
        value, error, info = ni.quad(lambda x: 1.0 / math.sqrt(x) if x > 0 else 0.0, 0.0, 1.0, full_output=1)
        self.assertAlmostEqual(value, 2.0, places=12)
        self.assertEqual(sorted(info), ["alist", "blist", "elist", "iord", "last", "neval", "rlist"])
        self.assertEqual(info["neval"], 42 * info["last"] - 21)
        value, error, info = ni.quad(lambda x: x, 0.0, 1.0, points=[0.5], full_output=1)
        self.assertEqual(sorted(info), ["alist", "blist", "elist", "iord", "last", "level", "ndin", "neval", "pts", "rlist"])
        self.assertAlmostEqual(ni.quad(lambda x: math.exp(-x * x), -math.inf, math.inf)[0], math.sqrt(math.pi), places=12)
        self.assertAlmostEqual(ni.quad(lambda x: 1.0, 0.0, 1.0, weight="alg", wvar=(-0.5, 0.0))[0], 2.0, places=12)
        self.assertAlmostEqual(ni.quad(lambda x: math.exp(-x), 0.0, math.inf, weight="cos", wvar=1.0)[0], 0.5, places=12)
        self.assertAlmostEqual(ni.quad(lambda x: math.exp(-x), 1.0, math.inf, weight="cos", wvar=0.0)[0], math.exp(-1.0), places=12)

    def test_warnings_and_refusals(self):
        with self.assertWarnsRegex(ni.IntegrationWarning, r"The maximum number of subdivisions \(3\) has been achieved"):
            ni.quad(lambda x: 1.0 / math.sqrt(x) if x > 0 else 0.0, 0.0, 1.0, limit=3)
        self.assertTrue(issubclass(ni.IntegrationWarning, UserWarning))
        with self.assertRaisesRegex(ValueError, "Invalid 'limit' argument"):
            ni.quad(lambda x: x, 0.0, 1.0, limit=0)
        with self.assertRaisesRegex(ValueError, "Infinity inputs cannot be used with break points."):
            ni.quad(lambda x: x, 0.0, math.inf, points=[1.0])
        with self.assertRaisesRegex(ValueError, "Cannot integrate with this weight from -Inf to \\+Inf."):
            ni.quad(lambda x: x, -math.inf, math.inf, weight="cos", wvar=1.0)


class ExactValues(unittest.TestCase):
    """What the rules give exactly, SciPy or not."""

    def test_trapezoid(self):
        self.assertEqual(float(ni.trapezoid([1.0, 2.0, 3.0])), 4.0)
        self.assertEqual(float(ni.trapezoid([1.0, 2.0, 3.0], x=[0.0, 1.0, 3.0])), 6.5)
        self.assertEqual(float(ni.trapezoid([1, 2, 3], dx=0.5)), 2.0)
        self.assertEqual(ni.trapezoid(numerical.asarray([1.0, 2.0], "float32"), x=[0.0, 1.0]).dtype, "float32")
        self.assertEqual(ni.trapezoid([[1.0, 2.0], [3.0, 5.0]], x=[[0.0, 1.0], [0.0, 2.0]]).tolist(), [1.5, 8.0])
        self.assertIs(ni.trapezoid, ni.__dict__["trapezoid"])
        self.assertIsNot(ni.trapezoid, numerical.trapezoid)

    def test_cumulative_trapezoid(self):
        self.assertEqual(ni.cumulative_trapezoid([1.0, 2.0, 3.0]).tolist(), [1.5, 4.0])
        self.assertEqual(ni.cumulative_trapezoid([1.0, 2.0, 3.0], initial=0).tolist(), [0.0, 1.5, 4.0])
        self.assertEqual(ni.cumulative_trapezoid([[1.0, 3.0], [2.0, 4.0]], x=[0.0, 2.0], axis=0).tolist(), [[3.0, 7.0]])
        self.assertEqual(ni.cumulative_trapezoid([[1.0, 3.0]], x=[[0.0, 1.0]], initial=0.0).tolist(), [[0.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "`initial` must be `None` or `0`."):
            ni.cumulative_trapezoid([1.0, 2.0], initial=1)
        with self.assertRaisesRegex(ValueError, "`initial` parameter should be a scalar."):
            ni.cumulative_trapezoid([1.0, 2.0], initial=numerical.asarray([0.0]))
        with self.assertRaisesRegex(ValueError, "At least one point is required along `axis`."):
            ni.cumulative_trapezoid([])
        with self.assertRaisesRegex(ValueError, "shape of x must be 1-D or the same as y"):
            ni.cumulative_trapezoid([[1.0, 2.0]], x=[[[0.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "length of x along axis must be the same as y"):
            ni.cumulative_trapezoid([1.0, 2.0], x=[0.0, 1.0, 2.0])

    def test_simpson_is_exact_for_cubics(self):
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        self.assertEqual(float(ni.simpson([v ** 3 for v in x], x=x)), 64.0)
        self.assertEqual(float(ni.simpson([v ** 2 for v in x])), 21.333333333333332)
        self.assertEqual(float(ni.simpson([v ** 2 for v in x[:4]], dx=1.0)), 9.0)  # Cartwright's last interval
        self.assertEqual(float(ni.simpson([v ** 2 for v in x[:4]], x=x[:4])), 9.0)
        self.assertEqual(float(ni.simpson([1.0, 3.0], x=[0.0, 2.0])), 4.0)
        self.assertEqual(ni.simpson([[0.0, 1.0, 4.0, 9.0]], x=[[0.0, 1.0, 2.0, 3.0]]).tolist(), [9.0])
        self.assertEqual(float(ni.simpson([1.0, 3.0])), 2.0)
        self.assertEqual(float(ni.simpson([2.0, 2.0, 2.0], x=[1.0, 1.0, 2.0])), 1.3333333333333333)  # zero width: 0
        self.assertEqual(float(ni.simpson([5.0])), 0.0)
        self.assertEqual(ni.simpson([[5.0]], x=[1.0]).shape, (0,))  # SciPy's y[0:0, ...] for a single sample
        with self.assertRaisesRegex(ValueError, "^cannot select an axis to squeeze out"):
            ni.simpson(numerical.zeros((1, 0)), x=numerical.zeros(0))
        with self.assertRaisesRegex(ValueError, "shape of x must be 1-D or the same as y"):
            ni.simpson([[1.0, 2.0]], x=[[[0.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "length of x along axis must be the same as y"):
            ni.simpson([1.0, 2.0, 3.0], x=[0.0, 1.0])

    def test_cumulative_simpson(self):
        self.assertEqual(ni.cumulative_simpson([0.0, 1.0, 4.0, 9.0], initial=0).tolist(),
                         [0.0, 0.3333333333333333, 2.6666666666666665, 9.0])
        self.assertEqual(ni.cumulative_simpson([0.0, 1.0, 4.0, 9.0, 16.0], x=[0.0, 1.0, 2.0, 3.0, 4.0]).tolist(),
                         [0.3333333333333333, 2.6666666666666665, 9.0, 21.333333333333332])
        self.assertEqual(ni.cumulative_simpson([1.0, 3.0]).tolist(), [2.0])  # the trapezoids below three samples
        self.assertEqual(ni.cumulative_simpson([[1.0], [3.0]], axis=0, initial=1.0).tolist(), [[1.0], [3.0]])
        self.assertEqual(ni.cumulative_simpson([1, 2, 3]).dtype, "float64")
        single = ni.cumulative_simpson(numerical.asarray([0.0, 1.0, 4.0], "float32"), initial=0.5)
        self.assertEqual(single.dtype, "float64")  # the spacing's float64 dx
        self.assertEqual(single.tolist(), [0.5, 0.8333333333333333, 3.1666666666666665])
        single = ni.cumulative_simpson(numerical.asarray([0.0, 1.0, 4.0], "float32"),
                                       x=numerical.asarray([0.0, 1.0, 2.0], "float32"), initial=0.1)
        self.assertEqual(single.dtype, "float64")  # SciPy adds the float64 initial in place, in float32, then joins
        self.assertEqual(single.tolist()[1:], [0.4333333373069763, 2.7666666507720947])
        with self.assertRaisesRegex(ValueError, r"`axis=2` is not valid for `y` with `y.ndim=1`."):
            ni.cumulative_simpson([1.0, 2.0, 3.0], axis=2)
        with self.assertRaisesRegex(ValueError, "Input x must be strictly increasing."):
            ni.cumulative_simpson([1.0, 2.0, 3.0], x=[0.0, 0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "If given, shape of `x` must be the same as `y`"):
            ni.cumulative_simpson([1.0, 2.0, 3.0], x=[0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "If provided, `dx` must either be a scalar"):
            ni.cumulative_simpson([1.0, 2.0, 3.0], dx=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "If provided, `initial` must either be a scalar"):
            ni.cumulative_simpson([1.0, 2.0, 3.0], initial=[1.0, 1.0])
        with self.assertRaisesRegex(TypeError, "Cannot cast ufunc 'add' output from dtype\\('complex128'\\)"):
            ni.cumulative_simpson(numerical.asarray([1.0, 2.0, 3.0]), initial=1j)

    def test_romb(self):
        self.assertEqual(float(ni.romb([0.0, 1.0, 4.0, 9.0, 16.0])), 21.333333333333332)
        self.assertEqual(float(ni.romb([1.0, 3.0], dx=2.0)), 4.0)
        with self.assertRaisesRegex(ValueError, "Number of samples must be one plus a non-negative power of 2."):
            ni.romb([7.0])
        self.assertEqual(ni.romb([[0.0, 1.0, 4.0], [1.0, 1.0, 1.0]]).tolist(), [2.6666666666666665, 2.0])
        with self.assertRaisesRegex(ValueError, "Number of samples must be one plus a non-negative power of 2."):
            ni.romb([1.0, 2.0, 3.0, 4.0])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            ni.romb([0.0, 1.0, 4.0], show=(2, 6))
        self.assertEqual(printed.getvalue().splitlines()[2:5], ["  4.00 ", "  3.00   2.67 ",
                                                                 "======================================================"])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            ni.romb([[0.0, 1.0, 4.0]], show=True)
        self.assertEqual(printed.getvalue(), "*** Printing table only supported for integrals of a single data set.\n")



class ArgumentsAndWarnings(unittest.TestCase):
    def test_no_moment_is_refused(self):
        for bounds in ((0.0, 1.0), (0.0, math.inf)):
            for maxp1 in (0, -1):
                self.assertRaises(ValueError, ni.quad, math.exp, *bounds, weight="cos", wvar=1.0, maxp1=maxp1, full_output=1)

    def test_the_lists_hold_limit_elements(self):
        info = ni.quad(lambda x: abs(x - 0.3) ** 0.5, 0, 1, limit=60, full_output=1)[2]
        for name in ("alist", "blist", "rlist", "elist", "iord"):
            self.assertEqual(info[name].shape, (60,))
            self.assertEqual(info[name].tolist()[info["last"]:], [0] * (60 - info["last"]))

    @unittest.skipIf(np is None or scipy is None, "SciPy is not installed")
    def test_a_filter_on_scipys_warning_takes_ours(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            warnings.simplefilter("ignore", si.IntegrationWarning)
            ni.quad(lambda x: 1.0 / x if x else 0.0, 0, 1)
        self.assertEqual(seen, [])
        with self.assertWarns(ni.IntegrationWarning):
            ni.quad(lambda x: 1.0 / x if x else 0.0, 0, 1)


if __name__ == "__main__":
    unittest.main()
