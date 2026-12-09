"""Matrices at extreme scales, and each fast path held to its general one: D1 A D2 with diagonal scalings drawn to
10^±150 (A random, real or complex, orders 1 to 16), and strongly non-normal triangular pencils. Every call must end
(a watchdog ends the run with every thread's traceback past WATCHDOG seconds); then

- det is NumPy's to 1e-10 wherever NumPy's is finite and not 0 (its pivots' product passed the doubles midway), or,
  where they differ, the exact determinant's to 1e-10 or a subnormal's last place: below the normals a
  rounding is absolute, and NumPy's product of the pivots misses a correctly rounded 5e-324 by one;
- the eigenvalues sum to the trace (eig's balancing swept forever near the subnormals);
- solve, inv and lstsq have a backward error within n·1e3·ε, or within 100 times NumPy's;
- svd's and eigh's factors (and, with SciPy, the complex schur's and the vectors of eig(a, b) with b scaled alike)
  are finite and within n·1e3·ε of the matrix, or within 100 times NumPy's or SciPy's, wherever theirs answer: the
  bidiagonal QR's rotation of two underflowed entries made NaNs and ran out of steps, and eig(a, b)'s β B passed the
  doubles; a pencil's residual is |β A v − α B v| / ((|β| ‖A‖ + |α| ‖B‖) ‖v‖), from A, B and (α, β) scaled by powers
  of 2 so that the measure does not overflow;
- eig(a, b)'s vectors are finite and solve the pencil where SciPy's are finite (its back substitution overflowed);
- a structured matrix (diagonal, upper triangular, Hermitian, Hermitian positive definite) and the same matrix with
  one zero entry nudged to 1e-300 of its largest (the structure gone, the problem the same to rounding) give expm,
  sqrtm, logm and inv within 1e-8 of each other wherever the problem is well conditioned and no eigenvalue lies on
  the negative real axis (on the cut a nudge may choose the other branch).

Usage: python fuzz/scaled.py [--seed S] [--cases N]
"""
import argparse
import faulthandler
import sys
import time
import warnings
from fractions import Fraction

import numpy as np

import numerical as nm

try:
    import scipy.linalg as sl
except ImportError:  # the factors' checks that need SciPy are skipped
    sl = None

EPS = np.finfo(float).eps
WATCHDOG = 120


def scaled(rng, n, cplx, spread):
    """D1 A D2, the scalings drawn to 10^±spread."""
    a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    return (10.0 ** rng.uniform(-spread, spread, n))[:, None] * a * (10.0 ** rng.uniform(-spread, spread, n))[None, :]


def exact_det(a):
    """The determinant of `a`, exactly: each double times 2^1074 is an integer, so 2^1074·a is a matrix of Gaussian
    integers, whose determinant Bareiss's elimination keeps in them (each division exact); then 2^-1074n of it, as
    two Fractions. (mpmath's det at 300 digits answers 0 for a matrix of entries 1e-300 to 1e300: its LU takes
    pivots that small beside the largest for zero.)"""
    n = len(a)
    if n == 0:
        return Fraction(1), Fraction(0)
    rows = [[(int(Fraction(complex(x).real) * 2**1074), int(Fraction(complex(x).imag) * 2**1074)) for x in row]
            for row in np.asarray(a).tolist()]

    def times(p, q):
        return p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]

    def over(p, q):  # exact in Bareiss's elimination
        size = q[0] * q[0] + q[1] * q[1]
        re, im = p[0] * q[0] + p[1] * q[1], p[1] * q[0] - p[0] * q[1]
        assert re % size == 0 and im % size == 0
        return re // size, im // size

    sign, previous = 1, (1, 0)
    for k in range(n - 1):
        pivot = next((i for i in range(k, n) if rows[i][k] != (0, 0)), None)
        if pivot is None:
            return Fraction(0), Fraction(0)
        if pivot != k:
            rows[k], rows[pivot], sign = rows[pivot], rows[k], -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                lead, cross = times(rows[k][k], rows[i][j]), times(rows[i][k], rows[k][j])
                rows[i][j] = over((lead[0] - cross[0], lead[1] - cross[1]), previous)
        previous = rows[k][k]
    scale = Fraction(1, 2 ** (1074 * n))
    return sign * rows[n - 1][n - 1][0] * scale, sign * rows[n - 1][n - 1][1] * scale


def det_misses(a, ours, theirs):
    """Whether `ours` misses the exact determinant of `a` by more than 1e-10 of it, the subnormals' spacing (twice
    2^-1074, half a place in each part) and 100 times NumPy's own miss, `theirs`'s: a determinant ill-conditioned
    enough that no elimination comes within 1e-10 of it (7 × 7 at 1e±75, singular in doubles, exact 1.68e-63: NumPy's
    1.05e-10 off, ours 4.4e-11 under clang and past 1e-10 under arm64 GCC) is judged as the backward errors are."""
    re, im = exact_det(a)

    def miss(value):
        return (Fraction(value.real) - re) ** 2 + (Fraction(value.imag) - im) ** 2

    return not miss(ours) <= max(Fraction(1, 10**20) * (re * re + im * im), 4 * Fraction(1, 2**2148),
                                 10**4 * miss(theirs))


def log_norm(v):
    """The logarithm of `v`'s 2-norm (Frobenius for a matrix), its elements scaled by the largest first: a residual of
    10^155 has a square past the doubles (np.linalg.norm answers inf), and the norms' products pass them sooner
    (‖a‖²·‖x‖ near 10^420). Infinite for a non-finite element, -inf for zeros."""
    v = np.abs(np.asarray(v)).ravel()
    if not np.isfinite(v).all():
        return np.inf
    largest = v.max(initial=0.0)
    return float(np.log(largest) + np.log(np.linalg.norm(v / largest))) if largest > 0 else -np.inf


def backward(name, a, solver):
    """The backward error of `solver`'s answer to problem `name` on `a`, from the norms' logarithms: infinite for an
    exception or a non-finite answer."""
    try:
        if name == "solve":
            b = np.ones(len(a))
            x = np.asarray(solver(a, b))
            if not np.isfinite(x).all():
                return np.inf
            return float(np.exp(log_norm(a @ x - b) - np.logaddexp(log_norm(a) + log_norm(x), log_norm(b))))
        if name == "inv":
            x = np.asarray(solver(a))
            if not np.isfinite(x).all():
                return np.inf
            residual = min(log_norm(a @ x - np.eye(len(a))), log_norm(x @ a - np.eye(len(a))))
            return float(np.exp(residual - (log_norm(a) + log_norm(x))))
        b = np.ones(len(a))
        x = np.asarray(solver(a, b))
        if not np.isfinite(x).all():
            return np.inf
        scale = log_norm(a) + np.logaddexp(log_norm(a) + log_norm(x), log_norm(b))  # ‖a‖²‖x‖ + ‖a‖‖b‖
        return float(np.exp(log_norm(a.conj().T @ (a @ x - b)) - scale))
    except Exception:  # noqa: BLE001 - judged against NumPy's answer
        return np.inf


SOLVERS = {
    "solve": (lambda a, b: nm.linalg.solve(a, b), np.linalg.solve),
    "inv": (nm.linalg.inv, np.linalg.inv),
    "lstsq": (lambda a, b: nm.linalg.lstsq(a, b, rcond=None)[0], lambda a, b: np.linalg.lstsq(a, b, rcond=None)[0]),
}


def largest(m):
    return max(float(np.abs(m).max(initial=0.0)), np.finfo(float).tiny)


def factors_error(name, a, decompose):
    """How far `decompose`'s factors of `a` are from it, against its largest entry, and from orthonormal: infinite
    for an exception or a non-finite factor."""
    n = len(a)
    try:
        if name == "svd":
            u, s, vt = (np.asarray(x) for x in decompose(a))
            parts, rebuilt, basis = (u, s, vt), (u * s) @ vt, u
        elif name == "eigh":
            h = (a + a.conj().T) / 2
            w, v = (np.asarray(x) for x in decompose(h))
            parts, rebuilt, basis, a = (w, v), (v * w) @ v.conj().T, v, h
        else:
            t, q = (np.asarray(x) for x in decompose(a))
            parts, rebuilt, basis = (t, q), q @ t @ q.conj().T, q
    except Exception:  # noqa: BLE001 - judged against the reference's answer
        return np.inf
    if not all(np.isfinite(part).all() for part in parts) or not np.isfinite(rebuilt).all():
        return np.inf
    return max(float(np.abs(rebuilt - a).max()) / largest(a), float(np.abs(basis.conj().T @ basis - np.eye(n)).max()))


def pencil_error(a, b, decompose):
    """The largest |β A v − α B v| / ((|β| ‖A‖ + |α| ‖B‖) ‖v‖) over `decompose`'s eigenvectors of (a, b), from A and B
    divided by powers of 2 near their largest entries and (α, β) scaled with them: infinite for an exception or a
    non-finite answer. A pair whose α and β are both below the smallest normal number beside ‖A‖ and ‖B‖ is a singular
    pencil's (ztgevc's SAFMIN test, of a pencil scaled near 1): 0 for any vector, as SciPy's (0, 0) measures."""
    try:
        (alpha, beta), v = (np.asarray(x) for x in decompose(a, b))
    except Exception:  # noqa: BLE001
        return np.inf
    if not (np.isfinite(v).all() and np.isfinite(alpha).all() and np.isfinite(beta).all()):
        return np.inf
    ea, eb = np.frexp(largest(a))[1], np.frexp(largest(b))[1]
    an, bn = np.ldexp(a.real, -ea) + 1j * np.ldexp(a.imag, -ea), np.ldexp(b.real, -eb) + 1j * np.ldexp(b.imag, -eb)
    worst = 0.0
    for k in range(v.shape[1]):
        x = v[:, k] / max(np.abs(v[:, k]).max(), np.finfo(float).tiny)
        p, q = complex(beta[k]), complex(alpha[k])
        if (q == 0 or np.frexp(abs(q))[1] - ea < -1022) and (p == 0 or np.frexp(abs(p))[1] - eb < -1022):
            continue  # α and β negligible beside ‖A‖ and ‖B‖: a singular pencil, as ztgevc reads one, any vector its own
        shift = max(ea + np.frexp(abs(p))[1] if p else -10**6, eb + np.frexp(abs(q))[1] if q else -10**6)
        ps = complex(np.ldexp(p.real, ea - shift), np.ldexp(p.imag, ea - shift))
        qs = complex(np.ldexp(q.real, eb - shift), np.ldexp(q.imag, eb - shift))
        scale = max(abs(ps) * float(np.abs(an).max()) + abs(qs) * float(np.abs(bn).max()), np.finfo(float).tiny)
        worst = max(worst, float(np.abs(ps * (an @ x) - qs * (bn @ x)).max()) / scale)
    return worst


FACTORS = {
    "svd": (lambda m: nm.linalg.svd(m), lambda m: np.linalg.svd(m)),
    "eigh": (lambda m: nm.linalg.eigh(m), lambda m: np.linalg.eigh(m)),
}
if sl is not None:
    FACTORS["schur"] = (lambda m: nm.schur(m, output="complex"), lambda m: sl.schur(m, output="complex"))


def scaled_checks(rng, failures, label):
    n = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]))
    cplx = bool(rng.random() < 0.4)
    spread = float(rng.choice([0, 20, 75, 150]))
    a = scaled(rng, n, cplx, spread)
    where = f"{label}: {'complex ' if cplx else ''}{n}×{n} scaled to 1e±{spread:g}"
    their_det = complex(np.linalg.det(a))
    ours_det = complex(nm.linalg.det(a))
    if their_det != 0 and np.isfinite(their_det) and not abs(ours_det - their_det) <= 1e-10 * abs(their_det) \
            and det_misses(a, ours_det, their_det):
        failures.append(f"{where}: det {ours_det:.6e}, NumPy's {their_det:.6e}")
    values = np.asarray(nm.linalg.eigvals(a))
    if not abs(values.sum() - np.trace(a)) <= 1e-6 * n * np.abs(a).max():
        failures.append(f"{where}: eigenvalues summing to {values.sum():.6e}, the trace {np.trace(a):.6e}")
    for name, (ours, theirs) in SOLVERS.items():
        ours_error, their_error = backward(name, a, ours), backward(name, a, theirs)
        if ours_error > n * 1e3 * EPS and ours_error > 100 * their_error:
            failures.append(f"{where}: {name} backward error {ours_error:.2e}, NumPy's {their_error:.2e}")
    for name, (ours, theirs) in FACTORS.items():
        ours_error, their_error = factors_error(name, a, ours), factors_error(name, a, theirs)
        if np.isfinite(their_error) and ours_error > n * 1e3 * EPS and ours_error > 100 * their_error:
            failures.append(f"{where}: {name} factors {ours_error:.2e} off, the reference's {their_error:.2e}")
    if sl is not None:
        b = scaled(rng, n, cplx, spread)
        ours_error = pencil_error(a, b, lambda x, y: nm.eig(x, y, homogeneous_eigvals=True))
        their_error = pencil_error(a, b, lambda x, y: sl.eig(x, y, homogeneous_eigvals=True))
        if np.isfinite(their_error) and ours_error > n * 1e3 * EPS and ours_error > 100 * their_error:
            failures.append(f"{where}: eig(a, b) residual {ours_error:.2e}, SciPy's {their_error:.2e}")


def pencil_checks(rng, failures, label):
    n = int(rng.choice([20, 50, 80]))
    strict = float(10.0 ** rng.uniform(3, 8))
    t = np.triu(rng.standard_normal((n, n)), 1) * strict + np.diag(np.arange(1.0, n + 1))
    b = np.triu(rng.standard_normal((n, n)), 1) * 0.1 + np.eye(n)
    for left in (False, True):
        w, v = (np.asarray(part) for part in nm.eig(t, b, left=left, right=not left))
        if not np.isfinite(v).all():
            failures.append(f"{label}: eig(a, b) of a non-normal pencil (order {n}, strict part {strict:.1e}), "
                            f"{'left' if left else 'right'} vectors not finite")
            continue
        residual = t.conj().T @ v - (b.conj().T @ v) * np.conj(w) if left else t @ v - (b @ v) * w
        if not np.abs(residual).max() <= 1e-8 * np.abs(t).max():
            failures.append(f"{label}: eig(a, b) residual {np.abs(residual).max() / np.abs(t).max():.2e}")


def structured(rng, kind, n, cplx):
    g = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    if kind == "diagonal":
        return np.diag(np.diag(g))
    if kind == "upper":
        return np.triu(g)
    q = np.linalg.qr(g)[0]
    values = rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2)
    if kind == "hermitian-positive":
        values = np.abs(values) + 1e-2
    h = (q * values) @ q.conj().T
    return (h + h.conj().T) / 2


def nudged(a):
    """`a` with its entry (n−1, 0) moved by 1e-300 of its largest: no longer triangular, diagonal nor Hermitian."""
    b = a.copy()
    b[len(b) - 1, 0] += np.abs(a).max() * 1e-300 if b[len(b) - 1, 0] == 0 else b[len(b) - 1, 0] * 1e-15
    return b


FUNCTIONS = {"expm": nm.expm, "sqrtm": nm.sqrtm, "logm": lambda a: nm.logm(a), "inv": nm.linalg.inv}
BRANCHED = {"sqrtm", "logm"}


def fast_path_checks(rng, failures, label):
    n = int(rng.choice([2, 3, 5, 8]))
    kind = str(rng.choice(["diagonal", "upper", "hermitian", "hermitian-positive"]))
    cplx = bool(rng.random() < 0.4)
    a = structured(rng, kind, n, cplx)
    if np.linalg.cond(a) >= 1e6:
        return
    eig = np.linalg.eigvals(a)
    on_cut = bool(np.any((np.abs(eig.imag) <= 1e-12 * np.abs(eig).max()) & (eig.real < 0)))
    for name, f in FUNCTIONS.items():
        if on_cut and name in BRANCHED:
            continue
        fast, general = np.asarray(f(a), dtype=complex), np.asarray(f(nudged(a)), dtype=complex)
        if not (np.isfinite(fast).all() and np.isfinite(general).all()):
            continue
        gap = np.abs(fast - general).max() / max(np.abs(general).max(), 1e-300)
        if gap > 1e-8:
            failures.append(f"{label}: {name} of a {'complex ' if cplx else ''}{kind} {n}×{n}: fast and general paths "
                            f"{gap:.2e} apart")


def run_case(seed, index):
    """The failures of case `index` from `seed`, a label each."""
    rng = np.random.default_rng([seed, index, 0x5ca1ed])
    failures = []
    label = f"seed {seed} case {index}"
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        family = int(rng.integers(3))
        (scaled_checks, pencil_checks, fast_path_checks)[family](rng, failures, label)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cases", type=int, default=300)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else int(time.time())
    start = time.time()
    failures = []
    for index in range(args.cases):
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)  # a call that never ends ends the run, traced
        failures += run_case(seed, index)
        faulthandler.cancel_dump_traceback_later()
    for failure in failures:
        print(failure)
    print(f"{args.cases} cases, seed {seed}, {len(failures)} failure(s), {time.time() - start:.0f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
