"""The reproducible mode: the bits recorded in reproducible.json, the same on every system CI runs. Record them anew, where a
change of the mode's bits is meant, by ``python python/tests/test_reproducible.py --record``."""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import unittest

import numerical as nl
from numerical import differentiate, integrate, interpolate, sparse
from numerical.sparse import linalg as solvers

RECORDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reproducible.json")
N = 24


def drawn(count, seed, scale=1.0):
    """`count` numbers in (−scale, scale), exact products of integers and a power of two."""
    state, out = seed * 7919 + 1, []
    for _ in range(count):
        state = (state * 69069 + 12345) % 2**32
        out.append((state - 2**31) * 2.0**-31 * scale)
    return nl.asarray(out)


def matrix(rows, columns, seed):
    return drawn(rows * columns, seed).reshape(rows, columns)


def digest(answer):
    """A digest of the shapes and the elements' bits of an answer: numbers, Tensors, sparse arrays, or tuples of them."""
    if isinstance(answer, (tuple, list)):
        return hashlib.sha256("".join(map(digest, answer)).encode()).hexdigest()[:16]
    if sparse.issparse(answer):
        answer = answer.toarray()
    x = nl.asarray(answer)
    flat = x.reshape(-1).tolist()
    parts = [part for value in flat for part in ((value.real, value.imag) if isinstance(value, complex) else (float(value),))]
    whole = struct.pack(f"<{len(parts)}d", *(math.nan if part != part else part for part in parts))
    return hashlib.sha256(f"{x.dtype}{x.shape}".encode() + whole).hexdigest()[:16]


def elementwise():
    unit, wide, far, positive = drawn(400, 1), drawn(400, 2, 700.0), drawn(400, 3, 1e18), abs(drawn(400, 4, 30.0)) + 0.001
    edges = nl.asarray([0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, 5e-324, 1e-310, 2.2e-308, 1.7e308, 1e-9, 0.5])
    small, other = drawn(400, 5, 1e-3), drawn(400, 6, 4.0)
    z = other + 1j * drawn(400, 7, 4.0)
    ranges = {"exp": wide, "exp2": wide, "expm1": wide, "log": positive, "log2": positive, "log10": positive, "log1p": positive,
              "sin": far, "cos": far, "tan": far, "arcsin": unit, "arccos": unit, "arctan": wide, "sinh": wide, "cosh": wide,
              "tanh": other, "arcsinh": wide, "arccosh": positive + 1.0, "arctanh": unit, "cbrt": wide, "sqrt": positive, "i0": other,
              "sinc": other, "reciprocal": positive, "deg2rad": wide, "rad2deg": wide}
    for name, x in ranges.items():
        function = getattr(nl, name)
        for tag, values in (("range", x), ("small", small), ("other", other), ("edges", edges)):
            yield f"{name}.{tag}", lambda f=function, v=values: f(v)
            yield f"{name}.{tag}.float32", lambda f=function, v=values: f(v.astype("float32"))
    for name in ("exp", "expm1", "log", "log2", "log10", "log1p", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "arcsin", "arccos",
                 "arctan", "arcsinh", "arccosh", "arctanh", "abs", "angle", "sign", "square", "reciprocal"):
        for dtype in ("complex128", "complex64"):
            yield f"{name}.{dtype}", lambda f=getattr(nl, name), t=dtype: f(z.astype(t))
    for name in ("power", "arctan2", "hypot", "logaddexp", "logaddexp2", "multiply", "divide", "remainder", "fmod", "floor_divide"):
        for dtype in ("float64", "float32"):
            yield f"{name}.{dtype}", lambda f=getattr(nl, name), t=dtype: f(positive.astype(t), other.astype(t))
            yield f"{name}.edges.{dtype}", lambda f=getattr(nl, name), t=dtype: f(edges[:, None].astype(t), edges.astype(t))
    for dtype, least in (("float64", -1090), ("float32", -160)):
        yield f"ldexp.{dtype}", lambda t=dtype, k=least: [nl.ldexp(other.astype(t), k + j) for j in range(60)]
    for name in ("multiply", "divide", "power"):
        for dtype in ("complex128", "complex64"):
            yield f"{name}.{dtype}", lambda f=getattr(nl, name), t=dtype: f(z.astype(t), z[::-1].astype(t))
    yield "power.complex.integers", lambda: [z**k for k in (-3, 2, 3, 7, 150)] + [z**0.3]


def reductions():
    x, z = drawn(5000, 8), matrix(60, 50, 9) + 1j * matrix(60, 50, 10)
    a = matrix(60, 50, 9)
    for name in ("sum", "mean", "std", "var", "cumsum", "median", "ptp"):
        yield f"{name}.whole", lambda f=getattr(nl, name): f(x)
        yield f"{name}.float32", lambda f=getattr(nl, name): f(x.astype("float32"))
        yield f"{name}.axis", lambda f=getattr(nl, name): (f(a, axis=0), f(a, axis=1))
    for name in ("sum", "mean", "std", "prod", "cumprod", "cumsum"):
        yield f"{name}.complex", lambda f=getattr(nl, name): (f(z, axis=0), f(z, axis=1))
    yield "prod", lambda: (nl.prod(x[:200]), nl.cumprod(x[:200]))
    yield "average", lambda: nl.average(a, axis=0, weights=abs(a) + 1)
    yield "cov", lambda: (nl.cov(a), nl.corrcoef(a))
    yield "quantile", lambda: nl.quantile(x, [0.1, 0.33, 0.9])
    yield "histogram", lambda: [nl.histogram(x, bins=b) for b in ("auto", "fd", "scott", "doane", "sturges", "rice", "stone")]
    yield "interp", lambda: nl.interp(drawn(300, 11), nl.linspace(-1.0, 1.0, 40), x[:40])
    yield "ranges", lambda: (nl.arange(-3.5, 7.2, 0.3), nl.linspace(0.1, 7.7, 91), nl.logspace(-3, 4, 41), nl.geomspace(0.3, 77.0, 41))
    yield "windows", lambda: [getattr(nl, w)(51) for w in ("hanning", "hamming", "blackman", "bartlett")] + [nl.kaiser(51, 8.6)]
    yield "convolve", lambda: (nl.convolve(x[:300], x[300:390]), nl.correlate(x[:300], x[300:390]))
    yield "polynomials", lambda: (nl.polyfit(nl.linspace(0, 1, 40), x[:40], 5), nl.roots(x[:9]), nl.polyval(x[:9], x[:40]))
    yield "gradient", lambda: (nl.gradient(x), nl.trapezoid(x), nl.unwrap(x * 9.0))


def algebra():
    for n in (1, 5, 17, N, 70, 260):
        a, b = matrix(n, n, 12), matrix(n, 3, 13)
        c = a + 1j * matrix(n, n, 14)
        s, h, tall = a + a.T, c + c.conj().T, matrix(n + n // 2 + 1, n, 15)
        eye = nl.eye(n)
        p, q = s + 4 * n * eye, h + 4 * n * eye
        for kind, (m, r, sym, pos, t) in {"float64": (a, b, s, p, tall), "complex128": (c, b, h, q, tall + 0.5j * tall[::-1])}.items():
            if n > 70 and kind != "float64":
                continue
            for dtype in (kind, "float32" if kind == "float64" else "complex64"):
                m, r, sym, pos, t = (v.astype(dtype if v.dtype == kind else ("float32" if dtype in ("float32", "complex64") else v.dtype)) for v in (m, r, sym, pos, t))
                cases = {
                    "matmul": lambda m=m, s=sym: m @ s, "gram": lambda m=m: m.conj().T @ m, "matvec": lambda m=m, r=r: (m @ r[:, 0], r[:, 0] @ m),
                    "vdot": lambda m=m: nl.vdot(m, m), "einsum": lambda m=m, s=sym: nl.einsum("ij,jk,kl->il", m, s, m), "norm": lambda m=m: [nl.linalg.norm(m, k) for k in (None, 1, 2, -2, "nuc", math.inf)],
                    "solve": lambda m=m, r=r: nl.solve(m, r), "inv": lambda m=m: nl.inv(m), "slogdet": lambda m=m: nl.slogdet(m), "cholesky": lambda p=pos: nl.cholesky(p), "qr": lambda t=t: nl.qr(t),
                    "lstsq": lambda t=t: nl.lstsq(t, nl.ones(t.shape[0], dtype=t.dtype))[0], "eigh": lambda s=sym: nl.eigh(s), "eigvalsh": lambda s=sym: nl.eigvalsh(s), "svd": lambda t=t: nl.svd(t), "svdvals": lambda t=t: nl.svdvals(t),
                    "pinv": lambda t=t: nl.pinv(t), "eig": lambda m=m: nl.eig(m), "lu": lambda m=m: nl.lu(m), "ldl": lambda s=sym: nl.ldl(s)[:2],
                }
                for name, case in cases.items():
                    yield f"{name}.{dtype}.{n}", case
        if n <= 70:
            yield f"functions.{n}", lambda a=a, p=p, c=c: (nl.expm(a), nl.expm(c), nl.logm(p), nl.sqrtm(p), nl.fractional_matrix_power(p, 0.3), nl.funm(p, nl.log), nl.cosm(a), nl.sinhm(a), nl.signm(p))
            yield f"schur.{n}", lambda a=a, p=p: (nl.schur(a), nl.schur(a, output="complex"), nl.qz(a, p), nl.hessenberg(a), nl.polar(a))
            yield f"equations.{n}", lambda a=a, p=p, e=eye: (nl.solve_sylvester(p, p, a), nl.solve_continuous_are(a, e, p, e), nl.solve_continuous_lyapunov(a, p))
            yield f"pencil.{n}", lambda s=s, p=p, a=a: (nl.eigh(s, p), nl.eig(a, p), nl.cond(a), nl.expm_frechet(a, p))

    for n in (17, 24, 40, 70):  # equal values, whose vectors stand in the order they came
        eye, block = nl.eye(n), nl.asarray([[2.0, 1.0], [1.0, 2.0]])
        halves = nl.concat([nl.ones(n // 2), nl.zeros(n - n // 2)]) * eye
        for name, x in (("identity", eye), ("projection", halves), ("blocks", nl.kron(nl.eye(n // 2), block))):
            yield f"repeated.{name}.{n}", lambda x=x: (nl.eigh(x), nl.svd(x), nl.eigh(x.astype("float32")), nl.svd(x + 0j), nl.eigh(x + 0j))
    turns = drawn(24, 40, 3.0)
    circle = nl.diag(nl.cos(turns) + 1j * nl.sin(turns)) + nl.triu(matrix(24, 24, 41), 1)  # eigenvalues of modulus 1, to rounding
    for sort in ("lhp", "rhp", "iuc", "ouc"):
        yield f"ordqz.{sort}", lambda k=sort: nl.ordqz(circle, nl.eye(24) + 0j, sort=k, output="complex")
        yield f"ordqz.real.{sort}", lambda k=sort: nl.ordqz(matrix(24, 24, 42), matrix(24, 24, 43), sort=k)


def transforms():
    for n in (1, 7, 64, 97, 360, 1000, 1024):
        x = drawn(n, 16)
        z = x + 1j * drawn(n, 17)
        for tag, v in (("float64", x), ("float32", x.astype("float32")), ("complex128", z), ("complex64", z.astype("complex64"))):
            yield f"fft.{tag}.{n}", lambda v=v: (nl.fft.fft(v), nl.fft.ifft(v))
        yield f"real.{n}", lambda x=x, n=n: (nl.fft.rfft(x), nl.fft.irfft(nl.fft.rfft(x), n), nl.fft.hfft(x, n))
        if n > 1:
            yield f"cosines.{n}", lambda x=x: [f(x, type=k) for f in (nl.fft.dct, nl.fft.dst) for k in (1, 2, 3, 4)]
    yield "fftn", lambda: (nl.fft.fft2(matrix(30, 42, 18)), nl.fft.rfftn(drawn(720, 19).reshape(8, 9, 10)))


def sparse_solvers():
    dense = matrix(60, 60, 20)
    kept = nl.where(abs(dense) > 0.85, dense, 0.0)
    a, s = sparse.csr_array(kept + 4 * nl.eye(60)), sparse.csr_array(kept + kept.T + 5 * nl.eye(60))
    c = sparse.csr_array(kept * (1 + 0.5j) + (4 + 1j) * nl.eye(60))
    b, z = drawn(60, 21), drawn(60, 21) + 1j * drawn(60, 22)
    yield "products", lambda: (a @ b, a @ a, c @ z, a.T @ b, a + s, a.multiply(s))
    yield "direct", lambda: (solvers.spsolve(a.tocsc(), b), solvers.splu(c.tocsc()).solve(z), solvers.spilu(a.tocsc()).solve(b), solvers.inv(a.tocsc()))
    for name in ("cg", "minres"):
        yield name, lambda f=getattr(solvers, name): f(s, b)[0]
    for name in ("gmres", "bicg", "bicgstab", "cgs", "lgmres", "gcrotmk", "tfqmr", "qmr", "lsqr", "lsmr"):
        yield name, lambda f=getattr(solvers, name): f(a, b)[0]
    for name in ("gmres", "bicg", "bicgstab", "cgs", "lgmres", "gcrotmk", "tfqmr", "qmr"):
        yield f"{name}.complex", lambda f=getattr(solvers, name): f(c, z)[0]
    yield "eigsh", lambda: (solvers.eigsh(s, 4), solvers.eigsh(s, 3, sigma=5.0), solvers.eigsh(s, 4, which="SA"))
    yield "eigs", lambda: (solvers.eigs(a, 4), solvers.eigs(c, 3), solvers.svds(a, 4))
    yield "eigs.shift", lambda: (solvers.eigs(a, 3, sigma=3.5 + 0.5j), solvers.eigs(a, 3, sigma=3.5 + 0.5j, OPpart="i"), solvers.eigs(c, 3, sigma=4.0))
    yield "expm.dense", lambda: (nl.expm_multiply(dense, b, start=0.0, stop=2.0, num=9), nl.expm_multiply(dense + 0.5j * dense.T, z, start=0.0, stop=2.0, num=9))
    yield "expm", lambda: (solvers.expm_multiply(a, b), solvers.expm_multiply(c, z, start=0.0, stop=1.0, num=5), solvers.onenormest(a), solvers.norm(a, 2))


def calculus():
    for tag, f in (("rational", lambda x: 1 / (1 + x * x)), ("root", lambda x: math.sqrt(x + 0.1))):
        yield f"quad.{tag}", lambda f=f: (integrate.quad(f, 0, 2), integrate.quad(f, 0, 2, points=[0.7]), integrate.dblquad(lambda y, x, f=f: f(x) * y, 0, 1, 0, 2))
        for weight, extra in (("alg", (0.3, -0.4)), ("alg-loga", (0.3, 0.2)), ("alg-logb", (0.1, 0.2)), ("alg-log", (0.3, 0.2)), ("cos", 3.0), ("sin", 30.0), ("cauchy", 0.4)):
            yield f"quad.{tag}.{weight}", lambda f=f, w=weight, e=extra: integrate.quad(f, 0, 2, weight=w, wvar=e)
    yield "quad.infinite", lambda: (integrate.quad(lambda x: 1 / (1 + x * x), 0, math.inf), integrate.quad(lambda x: 1 / (1 + x * x), 0, math.inf, weight="cos", wvar=2.0))
    x, y = nl.linspace(0.0, 6.0, 25), drawn(25, 23)
    yield "samples", lambda: (integrate.trapezoid(y, x), integrate.simpson(y, x), integrate.cumulative_simpson(y, x=x), integrate.cumulative_trapezoid(y, x), integrate.romb(y[:17]))
    equations = {
        "oscillator": (lambda t, u: [u[1], 5 * (1 - u[0] * u[0]) * u[1] - u[0]], [2.0, 0.0]),
        "forced": (lambda t, u: nl.stack([nl.sin(u[0] + t), -u[1] * nl.exp(-u[0])]), [0.4, 1.1]),
        "complex": (lambda t, u: nl.multiply(-1 + 2j, u), [1 + 1j, 0.5j]),
    }
    for method in ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"):
        for tag, (f, start) in equations.items():
            if tag != "complex" or method not in ("Radau", "LSODA"):
                yield f"{method}.{tag}", lambda f=f, u=start, m=method: (lambda r: (r.t, r.y, r.sol(x[:9] / 2)))(integrate.solve_ivp(f, (0, 4), u, method=m, dense_output=True))
    knots = nl.linspace(0.0, 6.0, 25) + 0.01 * drawn(25, 24)
    for name in ("CubicSpline", "PchipInterpolator", "Akima1DInterpolator", "make_interp_spline", "make_smoothing_spline"):
        for tag, values in (("real", y), ("complex", y + 1j * y[::-1])):
            if tag == "real" or name in ("CubicSpline", "make_interp_spline"):
                yield f"{name}.{tag}", lambda f=getattr(interpolate, name), v=values: (lambda s: (s(x[1:-1]), s.derivative()(x[1:-1]), s.antiderivative()(x[1:-1])))(f(knots, v))
    yield "least squares", lambda: interpolate.make_lsq_spline(knots, y, nl.concatenate([[knots[0]] * 4, [1.7, 3.1, 4.4], [knots[-1]] * 4]))(x[1:-1])
    yield "derivatives", lambda: (differentiate.derivative(nl.exp, x[:5]).df, differentiate.derivative(nl.sin, x[:5], step_factor=3.0, order=6).df,
                                  differentiate.jacobian(lambda v: nl.stack([v[0] * v[1], nl.sin(v[1])]), [2.0, 3.0]).df)


FAMILIES = {f.__name__: f for f in (elementwise, reductions, algebra, transforms, sparse_solvers, calculus)}


def answers(family):
    """The digest of each of a family's cases in the reproducible mode."""
    before = nl.set_reproducible(True)
    try:
        return {name: digest(case()) for name, case in FAMILIES[family]()}
    finally:
        nl.set_reproducible(before)


class Reproducible(unittest.TestCase):
    def hold(self, family):
        with open(RECORDED, encoding="utf-8") as file:
            recorded = json.load(file)[family]
        got = answers(family)
        self.assertEqual(got.keys(), recorded.keys())
        self.assertEqual({name for name, value in got.items() if value != recorded[name]}, set())

    def test_elementwise(self):
        self.hold("elementwise")

    def test_reductions(self):
        self.hold("reductions")

    def test_algebra(self):
        self.hold("algebra")

    def test_transforms(self):
        self.hold("transforms")

    def test_sparse_solvers(self):
        self.hold("sparse_solvers")

    def test_calculus(self):
        self.hold("calculus")

    def test_any_number_of_threads(self):
        threads = nl.get_num_threads()
        try:
            nl.set_num_threads(1)
            self.hold("algebra")
            nl.set_num_threads(3)
            self.hold("algebra")
        finally:
            nl.set_num_threads(threads)

    def test_the_switch(self):
        before, path = nl.set_reproducible(False), nl.gemm_path()
        try:
            self.assertFalse(nl.reproducible())
            self.assertIs(nl.set_reproducible(True), False)
            self.assertEqual((nl.reproducible(), nl.gemm_path()), (True, "portable"))
            self.assertEqual(nl.get_config()["reproducible"], True)
            self.assertEqual(nl.limit_gemm_path(path), "portable")  # the mode wins, and the limit is kept for after
            self.assertIs(nl.set_reproducible(False), True)
            self.assertEqual(nl.gemm_path(), path)
        finally:
            nl.set_reproducible(before)

    def test_the_environment(self):
        for value, expected in (("1", "True"), (" On ", "True"), ("0", "False"), ("", "False"), ("maybe", "False")):
            environment = {**os.environ, "NUMERICAL_REPRODUCIBLE": value}
            done = subprocess.run([sys.executable, "-c", "import numerical; print(numerical.reproducible())"], env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(done.stdout.strip(), expected)
            self.assertEqual("NUMERICAL_REPRODUCIBLE" in done.stderr, value == "maybe")


if __name__ == "__main__":
    if "--record" in sys.argv:
        with open(sys.argv[2] if len(sys.argv) > 2 else RECORDED, "w", encoding="utf-8") as output:
            json.dump({family: answers(family) for family in FAMILIES}, output, indent=1)
            output.write("\n")
    else:
        unittest.main()
