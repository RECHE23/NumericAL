"""Differential fuzzing of numerical.sparse, sparse.linalg, integrate, interpolate and differentiate.

Each case draws a family, then an input from those that break weak code: empty extents, elements given twice or stored as zero,
graded and near singular matrices, repeated eigenvalues, narrow peaks, breakpoints a rounding apart. An answer is judged by what
defines it wherever something does: the dense matrix of the same small integers (to the bit), a system's or an eigenpair's
residual, a dense eigenvalue, an exact derivative. SciPy is the reference for the rest: the steps taken, the statuses, the
refusals, and whether a method that failed could have answered.

A failure prints the seed and the case, which reproduce it alone:

    python3 fuzz/scipy_modules.py --seed S --case C

`--family NAME` draws from one family. SciPy's own wrong answers and crashes (a float `k` of eigsh, expm_multiply far from zero…) are
kept out of its calls.
"""
import argparse
import io
import math
import operator
import sys
import time
import warnings

import numpy as np

import numerical
import numerical.differentiate as nd
import numerical.integrate as ni
import numerical.interpolate as np_i
import numerical.sparse as ns
import numerical.sparse.linalg as nsl

try:
    import scipy.differentiate as sd
    import scipy.integrate as si
    import scipy.interpolate as sp_i
    import scipy.linalg as sl
    import scipy.sparse as ss
    import scipy.sparse.linalg as ssl
except ImportError:  # pragma: no cover - a manual tool
    print("SciPy 1.15 or later is required for this campaign: pip install scipy")
    sys.exit(0)

EPS = np.finfo(float).eps
FORMATS = ("csr", "csc", "coo", "bsr", "dia", "lil", "dok")
FILED = FORMATS[:5]  # those of a file
FAMILIES = {}


class Failure(Exception):
    pass


def family(weight):
    """Registers a function of a generator, drawn as often as `weight` says, that raises Failure and answers a label."""
    def held(function):
        FAMILIES[function.__name__] = (function, weight)
        return function
    return held


def check(condition, message):
    if not condition:
        raise Failure(message)


def arr(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x)


def outcome(function):
    """(the answer, None), or (None, the exception)."""
    try:
        return function(), None
    except Exception as caught:  # noqa: BLE001 - compared with the other side's
        return None, caught


KINDS = (IndexError, NotImplementedError, OverflowError, ZeroDivisionError, ValueError, TypeError, RuntimeError)


def kind_of(caught):
    return next((kind for kind in KINDS if isinstance(caught, kind)), type(caught))


def both(ours, theirs, what):
    """The two answers, or None where both refuse alike."""
    (a, refused), (b, declined) = outcome(ours), outcome(theirs)
    if refused is not None or declined is not None:
        check(refused is not None, f"{what}: answers {str(a)[:80]!r}, SciPy raises {declined!r}")
        check(declined is not None, f"{what}: raises {refused!r}, SciPy answers {str(b)[:80]!r}")
        check(kind_of(refused) is kind_of(declined), f"{what}: raises {refused!r}, SciPy {declined!r}")
        return None
    return a, b


def close(a, b, rtol, atol, what):
    a, b = arr(a), arr(b)
    check(a.shape == b.shape, f"{what}: shape {a.shape}, not {b.shape}")
    if not a.size:
        return
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(all="ignore"):
        far = np.abs(a - b) - (atol + rtol * np.abs(b))
    wrong = ~same & ~(far <= 0)
    check(not wrong.any(), f"{what}: {a[wrong][:3]} for {b[wrong][:3]}, {np.count_nonzero(wrong)} of {a.size} past rtol {rtol:g}")


# -- sparse arrays: small integers, every answer exact, against the dense arrays -----------------------------------------


def dense_of(rng, shape, dtype):
    values = rng.integers(-3, 4, shape) * (rng.random(shape) < rng.choice([0.0, 0.1, 0.4, 1.0]))
    if dtype.startswith("complex"):
        values = values + 1j * rng.integers(-2, 3, shape) * (values != 0)
    return values.astype(dtype)


def sparse_of(rng, dense, form=None):
    """`dense` in a drawn format, by a drawn way there: straight, from positions given in several parts, with zeros stored."""
    form = form or str(rng.choice(FORMATS))
    way = rng.integers(3)
    if way == 0 or dense.dtype == bool:
        a = getattr(ns, form + "_array")(dense)
    else:
        rows, cols = np.nonzero(dense) if way == 1 else np.indices(dense.shape).reshape(2, -1)
        order = rng.permutation(len(rows))
        rows, cols = rows[order], cols[order]
        extra = rng.integers(0, len(rows) + 1) if len(rows) else 0  # some given in two parts
        more = np.ones(extra, dtype=dense.dtype)
        values = dense[rows, cols].copy()
        values[:extra] -= more
        a = ns.coo_array((np.concatenate([values, more]), (np.concatenate([rows, rows[:extra]]), np.concatenate([cols, cols[:extra]]))),
                         shape=dense.shape).asformat(form)
    if form == "bsr":
        sides = [int(rng.choice([d for d in range(1, max(n, 1) + 1) if max(n, 1) % d == 0])) for n in dense.shape]
        a = a.tobsr(tuple(sides))
    return a


def sound(a, what):
    """The invariants of the array `a`, beside its values."""
    if a.format in ("csr", "csc", "bsr"):
        starts, places = arr(a.indptr), arr(a.indices)
        high, wide = a.blocksize if a.format == "bsr" else (1, 1)
        shape = a.shape if a.ndim == 2 else (1, *a.shape)
        lines, extent = (shape[0] // high, shape[1] // wide) if a.format != "csc" else shape[::-1]
        check(len(starts) == lines + 1 and starts[0] == 0 and starts[-1] == len(places) and (np.diff(starts) >= 0).all(), f"{what}: offsets {starts}")
        check(not len(places) or (places.min() >= 0 and places.max() < extent), f"{what}: indices {places} past {extent}")
        for p, q in zip(starts, starts[1:]):
            check((np.diff(places[p:q]) > 0).all(), f"{what}: a line's indices {places[p:q]}")
        check(len(arr(a.data)) == len(places), f"{what}: {len(arr(a.data))} elements at {len(places)} places")
    if a.format == "lil":
        check(len(a.rows) == len(a.data) == a.shape[0], f"{what}: {len(a.rows)} lists")
        for places, values in zip(a.rows, a.data):
            check(len(places) == len(values) and all(p < q for p, q in zip(places, places[1:])), f"{what}: a row's columns {places}")
            check(not places or (places[0] >= 0 and places[-1] < a.shape[1]), f"{what}: columns {places}")


def equal(a, b, what):
    if hasattr(a, "toarray"):
        sound(a, what)
    a, b = arr(a), np.asarray(b)
    check(a.shape == b.shape, f"{what}: shape {a.shape}, not {b.shape}")
    check(np.array_equal(a, b), f"{what}: {a.tolist()} for {b.tolist()}"[:400])


def key_of(rng, extent):
    pick = rng.integers(5)
    if pick == 0 and extent:
        return int(rng.integers(-extent, extent))
    if pick == 1:
        return slice(*(None if rng.random() < 0.4 else int(rng.integers(-extent - 2, extent + 3)) for _ in range(2)), int(rng.choice([-3, -2, -1, 1, 2, 3])))
    if pick == 2 and extent:
        return rng.integers(-extent, extent, rng.integers(0, 5)).tolist()
    if pick == 3:
        return (rng.random(extent) < 0.5).tolist() if extent else slice(None)
    return slice(None)


@family(6)
def sparse_expressions(rng):
    """A chain of operations on a sparse array and on its dense twin."""
    dtype = str(rng.choice(["float64", "float32", "int64", "complex128", "complex64"]))
    shape = tuple(int(n) for n in rng.choice([0, 1, 2, 3, 4, 6, 9, 12], 2))
    d = dense_of(rng, shape, dtype)
    a = sparse_of(rng, d)
    steps = [f"{a.format}{shape} {dtype}"]
    for _ in range(int(rng.integers(1, 6))):
        rows, cols = d.shape
        what = str(rng.choice(["add", "sub", "times", "matmul", "vector", "left", "T", "scale", "dense", "index", "format", "reshape", "sum", "extreme", "compare", "greatest",
                               "stack", "kron", "triangle", "diagonal", "setdiag", "prune", "abs", "conj", "power", "row"]))
        steps.append(what)
        label = " → ".join(steps)
        other = dense_of(rng, d.shape, d.dtype.name)
        ordered = d.dtype.kind != "c"
        if np.abs(d).max(initial=0) > 1e3 and what in ("matmul", "power", "kron", "times"):
            continue  # exact in float32 no longer
        if what in ("add", "sub", "times"):
            apply = {"add": operator.add, "sub": operator.sub, "times": operator.mul}[what]
            if what == "times" and rng.random() < 0.3:
                other = other[:1] if rng.random() < 0.5 else other[:, :1]
            if what == "times" or rng.random() < 0.8:
                b = sparse_of(rng, other) if what != "times" or rng.random() < 0.8 else other
                a, d = apply(a, b), apply(d, other)
            else:
                equal(apply(a, other), apply(d, other), label)
        elif what == "matmul":
            other = dense_of(rng, (cols, int(rng.integers(0, 7))), d.dtype.name)
            a, d = a @ sparse_of(rng, other), d @ other
        elif what in ("vector", "left"):
            x = dense_of(rng, (cols if what == "vector" else rows, *rng.integers(0, 5, rng.integers(0, 2))), d.dtype.name)
            equal(a @ x if what == "vector" else x.T @ a, d @ x if what == "vector" else x.T @ d, label)
        elif what == "T":
            a, d = a.T, d.T
        elif what == "scale":
            a, d = a * 2, d * 2
        elif what == "dense":
            equal(a + other, d + other, label)
        elif what == "index":
            row, col = key_of(rng, rows), key_of(rng, cols)
            lists = isinstance(row, list), isinstance(col, list)
            if all(lists) or (isinstance(row, int) and isinstance(col, int)):
                continue
            as_index = [np.asarray(k, dtype=bool if k and isinstance(k[0], bool) else np.int64) if isinstance(k, list) else k for k in (row, col)]
            want = d[as_index[0]][..., as_index[1]] if not isinstance(row, int) else d[row][as_index[1]]
            found = a[row, col]
            equal(found, want, f"{label} [{row}, {col}]")
            if np.ndim(want) == 2:
                a, d = found, want
        elif what == "format":
            form = str(rng.choice(FORMATS))
            steps[-1] = "to" + form
            a = a.asformat(form)
        elif what == "reshape":
            count = rows * cols
            if count:
                height = int(rng.choice([n for n in range(1, count + 1) if count % n == 0]))
                order = str(rng.choice(["C", "F"]))
                a, d = a.reshape((height, -1), order=order), d.reshape((height, -1), order=order)
        elif what == "sum":
            axis = [None, 0, 1, -1][rng.integers(4)]
            equal(a.sum(axis=axis), d.sum(axis=axis), label)
            equal(a.count_nonzero(axis=axis), np.count_nonzero(d, axis=axis), label + " count")
            check(int(a.nnz) >= np.count_nonzero(d), f"{label}: nnz {a.nnz}")
        elif what == "extreme" and ordered and rows and cols:
            axis = [None, 0, 1][rng.integers(3)]
            for name in ("max", "min", "argmax", "argmin"):
                equal(getattr(a, name)(axis=axis), getattr(d, name)(axis=axis), f"{label} {name} axis {axis}")
        elif what == "compare":
            b = sparse_of(rng, other) if rng.random() < 0.5 else int(rng.integers(-2, 3))
            twin = other if hasattr(b, "format") else b
            for apply in (operator.ne, operator.eq, *((operator.lt, operator.gt, operator.le, operator.ge) if ordered else ())):
                equal(apply(a, b), apply(d, twin), f"{label} {apply.__name__}")
        elif what == "greatest" and ordered:
            a, d = a.maximum(sparse_of(rng, other)), np.maximum(d, other)
        elif what == "stack":
            pair = [a, sparse_of(rng, other)]
            if rng.random() < 0.5:
                a, d = ns.hstack(pair), np.hstack([d, other])
            else:
                a, d = ns.vstack(pair), np.vstack([d, other])
        elif what == "kron" and max(d.shape) < 13:
            small = dense_of(rng, tuple(rng.integers(1, 4, 2)), d.dtype.name)
            a, d = ns.kron(a, sparse_of(rng, small)), np.kron(d, small)
        elif what == "triangle":
            k = int(rng.integers(-3, 4))
            a, d = (ns.tril(a, k), np.tril(d, k)) if rng.random() < 0.5 else (ns.triu(a, k), np.triu(d, k))
        elif what == "diagonal" and rows and cols:
            k = int(rng.integers(-rows, cols + 1))
            equal(a.diagonal(k), np.diagonal(d, k) if -rows < k < cols else np.zeros(0, d.dtype), f"{label} {k}")
        elif what == "setdiag" and rows and cols:
            k = int(rng.integers(1 - rows, cols))
            a, d, i = a.copy(), d.copy(), np.arange(min(rows + min(k, 0), cols - max(k, 0)))
            a.setdiag(7, k)
            d[i + max(-k, 0), i + max(k, 0)] = 7
        elif what == "prune":
            a = a.copy()
            a.eliminate_zeros()
        elif what == "abs" and ordered:
            a, d = abs(a), abs(d)
        elif what == "conj":
            a, d = a.conj(), d.conj()
        elif what == "power":
            a, d = a ** 2, d * d
        elif what == "row" and rows:
            i = int(rng.integers(rows))
            equal(a[i], d[i], f"{label} {i}")
        equal(a, d, " → ".join(steps))
        check(a.dtype == d.dtype.name, f"{label}: dtype {a.dtype}, not {d.dtype}")
    return "chains"


@family(4)
def sparse_assigned(rng):
    """Assignments to a lil_array or a dok_array, each beside the same on its dense twin."""
    dtype = str(rng.choice(["float64", "float32", "int64", "complex128", "complex64", "bool"]))
    form = str(rng.choice(["lil", "dok"]))
    shape = tuple(int(n) for n in rng.choice([0, 1, 2, 3, 5, 9, 20], 1 if form == "dok" and rng.random() < 0.3 else 2))
    d = dense_of(rng, shape, dtype)
    a, steps = getattr(ns, form + "_array")(d), [f"{form}{shape} {dtype}"]
    for _ in range(int(rng.integers(1, 9))):
        if rng.random() < 0.1:
            key = rng.random(shape) < rng.choice([0.1, 0.5])
            cells = np.nonzero(key)
        else:
            key = tuple(np.asarray(k, dtype=bool if k and isinstance(k[0], bool) else np.int64) if isinstance(k, list) else k for k in (key_of(rng, n) for n in shape))
            taken = [np.arange(n)[k] for k, n in zip(key, shape)]
            if any(isinstance(k, slice) for k in key):
                cells = np.ix_(*(np.atleast_1d(t) for t in taken))
            elif len(key) == 2 and 1 not in (np.size(taken[0]), np.size(taken[1])) and np.size(taken[0]) != np.size(taken[1]):
                refused = outcome(lambda: operator.setitem(a, key, 1))[1]
                check(isinstance(refused, (IndexError, ValueError)), f"{' → '.join(steps)} [{key}]: {refused!r}")
                equal(a, d, f"{' → '.join(steps)} [{key}] refused")
                continue
            else:
                cells = tuple(np.broadcast_arrays(*taken))
        extents = np.broadcast_shapes(*(c.shape for c in cells))
        steps.append(f"[{key}]")
        found, want = arr(a[key]), d[cells]
        check(np.array_equal(found.ravel(), want.ravel()), f"{' → '.join(steps)}: reads {found.tolist()} for {want.tolist()}")
        way = int(rng.integers(5))
        if way == 0 or not extents:
            value = given = dense_of(rng, (), dtype)[()]
        else:
            value = dense_of(rng, extents if way < 4 or len(extents) < 2 else (1, extents[1]) if rng.random() < 0.5 else (extents[0], 1), dtype)
            given = value if way == 1 or value.ndim < 2 else sparse_of(rng, value)
        steps[-1] += f" = {arr(given).tolist()}"
        if way == 3 and value.ndim == 2 and form == "lil" and given is not value and value.shape == extents:
            given = getattr(ss, given.format + "_array")(value)
        # NumPy leaves open which of a position's values stays: the last, one by one.
        for place, x in zip(zip(*(np.broadcast_to(c, extents).ravel().tolist() for c in cells)), np.broadcast_to(value, extents).ravel()):
            d[place] = x
        a[key] = given
        equal(a, d, " → ".join(steps))
        check(a.nnz == np.count_nonzero(d), f"{' → '.join(steps)}: {a.nnz} elements stored for {np.count_nonzero(d)}")
        equal(a.tocsr(), d, " → ".join(steps))
    return form


@family(1)
def sparse_files(rng):
    dtype = str(rng.choice(["float64", "float32", "int64", "complex128", "complex64", "bool"]))
    d = dense_of(rng, tuple(rng.integers(0, 9, 2)), dtype)
    a, file = sparse_of(rng, d), io.BytesIO()
    ns.save_npz(file, a, compressed=bool(rng.integers(2)))
    for name, load in (("load_npz", ns.load_npz), ("SciPy's load_npz", ss.load_npz)):
        file.seek(0)
        back = load(file)
        check(back.format == (a.format if a.format in FILED else "coo"), f"{name}: {back.format} for {a.format}")
        check(np.array_equal(arr(back), d), f"{name}: other elements of {a.format} {d.shape} {dtype}")
    if min(d.shape) and a.format in FILED:
        theirs, file = getattr(ss, a.format + "_array")(d), io.BytesIO()
        ss.save_npz(file, theirs)
        file.seek(0)
        equal(ns.load_npz(file), d, "load_npz of SciPy's")
    return dtype


@family(1)
def sparse_drawn(rng):
    seed, density = int(rng.integers(1 << 30)), float(rng.choice([0, 0.02, 0.3, 1]))
    shape = tuple(int(n) for n in rng.integers(1, 30, rng.integers(1, 3)))
    dtype = str(rng.choice(["float64", "float32", "complex128", "int64"]))
    ours, theirs = (m.random_array(shape, density=density, dtype=dtype, rng=np.random.default_rng(seed)) for m in (ns, ss))
    check(np.array_equal(arr(ours), theirs.toarray()), f"random_array({shape}, {density}, {dtype}, {seed})")
    return dtype


# -- systems -----------------------------------------------------------------------------------------------------------


def system_of(rng, n, structure, cplx=False):
    """A square matrix of one of the structures that try a factorisation."""
    def noise(shape):
        return rng.standard_normal(shape) + (1j * rng.standard_normal(shape) if cplx else 0)
    a = noise((n, n)) * (rng.random((n, n)) < min(1.0, rng.choice([2.0, 4.0, 10.0]) / n))
    if structure == "band":
        a = sum(np.diag(noise(max(n - abs(k), 0)), k) for k in range(-2, 3) if abs(k) < n) + 0 * a
    elif structure == "arrow":
        a = np.diag(noise(n))
        a[0], a[:, 0] = noise(n), noise(n)
    elif structure == "graded":
        a = a * np.logspace(-6, 6, n)[rng.permutation(n)][:, None]
    elif structure == "blocks":
        side = int(rng.choice([2, 3]))
        a = np.kron(a[: max(n // side, 1), : max(n // side, 1)], np.ones((side, side))) * noise((side * max(n // side, 1),) * 2)
        n = len(a)
    if structure != "bare":  # an element on a scrambled diagonal, so that none is singular by its pattern
        a[np.arange(n), rng.permutation(n)] += noise(n) + 0.5
    return a


STRUCTURES = ("scattered", "band", "arrow", "graded", "blocks", "bare")


def residual(a, x, b):
    """The backward error of ``a x = b``."""
    with np.errstate(all="ignore"):
        size = np.abs(a).sum(axis=1).max(initial=0) * np.abs(x).max(initial=0) + np.abs(b).max(initial=0)
        return float(np.abs(a @ x - b).max(initial=0) / size) if size else 0.0


@family(4)
def direct_solvers(rng):
    n, structure, cplx = int(rng.integers(1, 60)), str(rng.choice(STRUCTURES)), rng.random() < 0.3
    a = system_of(rng, n, structure, cplx)
    n = len(a)
    b = rng.standard_normal((n, *rng.integers(1, 4, rng.integers(0, 2))))
    b = b + 1j * b[::-1] if cplx else b
    label = f"{structure} n={n}{' complex' if cplx else ''}"
    order = [None, "NATURAL"][rng.integers(2)]
    singular = np.linalg.matrix_rank(a) < n  # SciPy's splu of one may end the process (1.18, a complex matrix with a row of zeros)
    lu, refused = outcome(lambda: nsl.splu(ns.csc_array(a), permc_spec=order))
    their, declined = (None, RuntimeError("not asked")) if singular else outcome(lambda: ssl.splu(ss.csc_array(a), permc_spec=order))
    if refused is not None:
        check(isinstance(refused, RuntimeError) and (singular or declined is not None), f"splu {label}: {refused!r} of a matrix of rank {np.linalg.matrix_rank(a)}")
        return "refused"
    whole = arr((lu.L @ lu.U))[arr(lu.perm_r)][:, arr(lu.perm_c)]
    size = (np.abs(arr(lu.L)) @ np.abs(arr(lu.U))).max(initial=0)
    check(np.abs(whole - a).max(initial=0) <= 10 * n * EPS * size, f"splu {label}: |PAQ - LU| {np.abs(whole - a).max():.1e} of {size:.1e}")
    if singular:
        return "singular"
    for trans, m in (("N", a), ("T", a.T), ("H", a.conj().T)):
        found = residual(m, arr(lu.solve(b, trans)), b)
        reference = residual(m, their.solve(b, trans), b) if declined is None else 0.0
        check(found <= max(50 * n * EPS, 10 * reference), f"splu.solve {trans} {label}: backward error {found:.1e}, SciPy's {reference:.1e}")
    form = str(rng.choice(["csr", "csc"]))
    x = arr(nsl.spsolve(getattr(ns, form + "_array")(a), b))
    found, reference = residual(a, x.reshape(b.shape), b), residual(a, ssl.spsolve(getattr(ss, form + "_array")(a), b).reshape(b.shape), b)
    check(found <= max(50 * n * EPS, 10 * reference), f"spsolve {form} {label}: backward error {found:.1e}, SciPy's {reference:.1e}")
    lower = bool(rng.integers(2))
    t = (np.tril if lower else np.triu)(a, -1 if lower else 1) + np.diag(np.where(np.diag(a) == 0, 1, np.diag(a)))
    x = arr(nsl.spsolve_triangular(getattr(ns, form + "_array")(t), b, lower=lower))
    if np.isfinite(x).all():
        check(residual(t, x, b) <= 50 * n * EPS, f"spsolve_triangular {form} {label}: backward error {residual(t, x, b):.1e}")
    ilu = nsl.spilu(ns.csc_array(a), drop_tol=0, drop_rule="basic", permc_spec=order)
    found = residual(a, arr(ilu.solve(b)), b)
    check(found <= 1e-6 or found <= 100 * reference, f"spilu, nothing left out, {label}: backward error {found:.1e}")
    fill = float(rng.choice([1, 2, 5]))
    ilu = nsl.spilu(ns.csc_array(a), drop_tol=float(10.0 ** rng.integers(-6, 0)), fill_factor=fill)
    check(ilu.nnz <= fill * np.count_nonzero(a) + 2 * n, f"spilu {label}: {ilu.nnz} elements for {fill} × {np.count_nonzero(a)}")
    check(np.isfinite(arr(ilu.L)).all() and (np.diag(arr(ilu.U)) != 0).all(), f"spilu {label}: factors not finite, or a zero pivot")
    return structure


GENERAL = ("bicg", "bicgstab", "cgs", "gmres", "lgmres", "gcrotmk", "qmr", "tfqmr")


@family(4)
def iterative_solvers(rng):
    n = int(rng.integers(1, 40))
    symmetric = rng.random() < 0.4
    cplx = rng.random() < 0.25
    a = system_of(rng, n, "scattered", cplx)
    n = len(a)
    if symmetric:
        a = a @ a.conj().T + 0.1 * np.eye(n)
    else:
        a = a + (1 + np.abs(a).sum(axis=1).max()) * np.eye(n) * rng.choice([0.3, 1.0])
    name = str(rng.choice(("cg", "minres") if symmetric else GENERAL))
    if name == "minres" and cplx:
        name = "cg"
    b = rng.standard_normal(n) + (1j * rng.standard_normal(n) if cplx else 0)
    options = {"rtol": float(10.0 ** rng.integers(-11, -2)), "maxiter": int(rng.choice([5, 200]))}
    if rng.random() < 0.3:
        options["x0"] = rng.standard_normal(n)
    if name in ("gmres",) and rng.random() < 0.5:
        options["restart"] = int(rng.integers(1, n + 1))
    if name != "qmr" and rng.random() < 0.3:
        options["M"] = np.diag(1 / np.diag(a)).real if not cplx else np.diag(1 / np.diag(a))
    form = str(rng.choice(FORMATS))
    label = f"{name} n={n}{' complex' if cplx else ''} {form} { {k: v for k, v in options.items() if k in ('rtol', 'maxiter', 'restart')} }"
    held = getattr(ns, form + "_array")(a)
    x, info = getattr(nsl, name)(held, b, **options)
    y, their_info = getattr(ssl, name)(getattr(ss, form + "_array")(a), b, **options)
    x = arr(x)
    check(np.isfinite(x).all() or not np.isfinite(y).all(), f"{label}: not finite")
    found, reference = np.linalg.norm(b - a @ x) / np.linalg.norm(b), np.linalg.norm(b - a @ y) / np.linalg.norm(b)
    rounding = 100 * n * EPS * np.linalg.cond(a)
    if info == 0 and "M" not in options and name != "minres":
        check(found <= max(5 * options["rtol"], rounding, 2 * reference), f"{label}: residual {found:.1e}, SciPy's {reference:.1e}")
    if their_info == 0 and info != 0:
        check(found <= max(5 * reference, 5 * options["rtol"], rounding), f"{label}: info {info} at a residual of {found:.1e}, SciPy converged to {reference:.1e}")
    return name


@family(2)
def least_squares(rng):
    m, n = (int(k) for k in rng.integers(1, 40, 2))
    a = rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.5)
    b, name = rng.standard_normal(m), str(rng.choice(["lsqr", "lsmr"]))
    options = {"damp": float(rng.choice([0, 0.3])), "atol": 1e-10, "btol": 1e-10}
    ours, theirs = getattr(nsl, name)(ns.csr_array(a), b, **options), getattr(ssl, name)(ss.csr_array(a), b, **options)
    check(ours[1] == theirs[1] or abs(ours[2] - theirs[2]) <= 2, f"{name} {m}×{n} {options}: istop {ours[1]}, SciPy's {theirs[1]}")
    if 7 in (ours[1], theirs[1]):
        return "iterations spent"
    whole = np.vstack([a, options["damp"] * np.eye(n)]) if options["damp"] else a
    right = np.concatenate([b, np.zeros(n)]) if options["damp"] else b
    gradient, reference = (np.linalg.norm(whole.T @ (right - whole @ arr(x[0]))) for x in (ours, theirs))
    check(gradient <= max(1e-7 * np.linalg.norm(whole) * np.linalg.norm(right), 10 * reference), f"{name} {m}×{n} {options}: gradient {gradient:.1e}, SciPy's {reference:.1e}")
    return name


# -- eigenvalues -------------------------------------------------------------------------------------------------------


def hermitian_of(rng, n, cplx):
    a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    a = (a + a.conj().T) / 2
    shape = rng.integers(4)
    if shape == 1:  # repeated eigenvalues
        q, _ = np.linalg.qr(a)
        a = (q * np.repeat(rng.integers(-3, 4, n), 3)[:n]) @ q.conj().T
        a = (a + a.conj().T) / 2
    elif shape == 2:  # graded
        s = np.logspace(-3, 3, n)
        a = a * s[:, None] * s
    elif shape == 3:  # of low rank
        a = a[:, :2] @ a[:, :2].conj().T
    return a


def positive_of(rng, n, cplx):
    c = (rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)) * 0.3 / math.sqrt(n)
    return c @ c.conj().T + np.eye(n)


def wanted(values, k, size):
    return np.sort([size(v) for v in values])[:k]


def eigen_case(rng, function, theirs, a, k, options, size, label, m):
    """The `k` eigenpairs `function` finds of `a`: those of least `size` among the dense ones, their residuals; one first vector that
    does not converge is not held against it, three are where SciPy answers."""
    n = len(a)
    options = {**options, "maxiter": 200 if len(a) < 60 else 60}  # a case without an answer ends in seconds
    whole = sl.eigvals(a, m) if function is nsl.eigs else sl.eigvalsh(a, m)
    kinds = (lambda x: x, ns.csr_array, ns.csc_array)
    take = kinds[rng.integers(3)]
    found = None
    for attempt in range(3):
        try:
            found = function(take(a), k, M=None if m is None else take(m), rng=attempt, **{**options, "maxiter": 2 * options["maxiter"]})  # neither is the quicker of all
            break
        except nsl.ArpackNoConvergence as ended:
            check(arr(ended.eigenvalues).shape[0] < k, f"{label}: no convergence with {k} eigenvalues")
    if found is None:
        want, right = wanted(whole, k, size), 0
        for attempt in range(5):
            v0 = np.random.default_rng(attempt).standard_normal(n).astype(a.dtype)
            answered, _ = outcome(lambda v0=v0: theirs(a, k, M=m, v0=v0, **options))
            if answered is None or len(answered[0]) != k or not np.allclose(wanted(answered[0], k, size), want, rtol=1e-6, atol=1e-6 * (1 + np.abs(want).max())):
                break
            right += 1
        check(right < 5, f"{label}: no convergence from three first vectors, SciPy right from each of five")
        return "no convergence"
    values, vectors = arr(found[0]), arr(found[1])
    check(values.shape == (k,) and vectors.shape == (n, k), f"{label}: shapes {values.shape}, {vectors.shape}")
    beside = vectors if m is None else m @ vectors
    norm = max(np.linalg.norm(a, 2), 1e-300)
    defect = np.abs(a @ vectors - beside * values).max() / norm
    return values, vectors, beside, defect, whole


def passed_over(function, theirs, a, k, m, options, size, label, values, whole):
    """Whether eigenvalues truly wanted were passed over, as a Krylov method may inside the spectrum or among repeated ones; Failure
    where three first vectors all pass over them and SciPy's three do not."""
    want = wanted(whole, k, size)
    slack = 1e-6 * (1 + np.abs(want).max())

    def right(found):
        return found.shape == (k,) and np.allclose(wanted(found, k, size), want, rtol=1e-6, atol=slack)
    if right(values):
        return False
    options = {**options, "maxiter": 200 if len(a) < 60 else 60}
    starts = [np.random.default_rng(s).standard_normal(len(a)).astype(a.dtype) for s in range(3)]
    ours, scipys = ([right(arr(answer)) for v in starts if (answer := outcome(lambda v=v: f(a, k, M=m, v0=v, return_eigenvectors=False, **options))[0]) is not None] for f in (function, theirs))
    check(any(ours) or not (len(scipys) == 3 and all(scipys)), f"{label}: {wanted(values, k, size)} for {want}, from every first vector, SciPy right from each")
    return True


@family(3)
def symmetric_eigenvalues(rng):
    n = int(rng.integers(2, 60 if rng.random() < 0.7 else 160))
    k, cplx = int(rng.integers(1, min(n, 9))), rng.random() < 0.3
    a = hermitian_of(rng, n, cplx)
    m = positive_of(rng, n, cplx) if rng.random() < 0.3 else None
    options, back = {"which": str(rng.choice(["LM", "LA", "SA", "SM", *([] if cplx else ["BE"])]))}, None
    which = options["which"]
    scale = max(np.abs(a).max(), 1e-300)
    if rng.random() < 0.4:
        options["sigma"] = float(rng.normal() * scale)
        if np.linalg.cond(a - options["sigma"] * (np.eye(n) if m is None else m)) > 1e10:
            return "shift on an eigenvalue"
    sigma = options.get("sigma")
    back = (lambda w: w) if sigma is None else (lambda w: 1 / (w - sigma))
    size = {"LM": lambda w: -abs(back(w)), "SM": lambda w: abs(back(w)), "LA": lambda w: -back(w), "SA": back, "BE": back}[which]
    label = f"eigsh n={n} k={k} {options}{' complex' if cplx else ''}{' M' if m is not None else ''}"
    found = eigen_case(rng, nsl.eigsh, ssl.eigsh, a, k, options, size, label, m)
    if isinstance(found, str):
        return found
    values, vectors, beside, defect, whole = found
    check((np.diff(values) >= 0).all(), f"{label}: values out of order {values}")
    check(defect <= 1e-7, f"{label}: residual {defect:.1e}")
    check(np.abs(vectors.conj().T @ beside - np.eye(k)).max() <= 1e-6, f"{label}: vectors not orthonormal by {np.abs(vectors.conj().T @ beside - np.eye(k)).max():.1e}")
    if which == "BE":
        order = np.sort([back(w) for w in whole])
        want, have = np.concatenate([order[:k // 2], order[n - (k - k // 2):]]), np.sort([back(w) for w in values])
        close(have, want, 1e-6, 1e-6 * np.abs(order).max(), label)
    elif passed_over(nsl.eigsh, ssl.eigsh, a, k, m, options, size, label, values, whole):
        return "passed over"
    return which


@family(3)
def general_eigenvalues(rng):
    n = int(rng.integers(5, 60 if rng.random() < 0.7 else 160))
    k, cplx = int(rng.integers(1, min(n - 1, 8))), rng.random() < 0.4
    a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0) + np.diag(rng.normal(size=n) * rng.choice([0, 3]))
    m = positive_of(rng, n, cplx) if rng.random() < 0.3 else None
    which = str(rng.choice(["LM", "LR", "SR", "LI", "SM", "SI"]))
    options = {"which": which}
    if rng.random() < 0.5:
        options["sigma"] = float(rng.normal()) if not cplx or rng.random() < 0.5 else complex(rng.normal(), rng.normal())
    sigma = options.get("sigma")
    back = (lambda w: w) if sigma is None else (lambda w: 1 / (w - sigma))
    sign = -1 if which[0] == "L" else 1
    size = {"M": lambda w: sign * abs(back(w)), "R": lambda w: sign * back(w).real, "I": lambda w: sign * (back(w).imag if cplx else abs(back(w).imag))}[which[1]]
    label = f"eigs n={n} k={k} {options}{' complex' if cplx else ''}{' M' if m is not None else ''}"
    found = eigen_case(rng, nsl.eigs, ssl.eigs, a, k, options, size, label, m)
    if isinstance(found, str):
        return found
    values, vectors, beside, defect, whole = found
    check(defect <= 1e-6, f"{label}: residual {defect:.1e}")
    norms = np.abs(np.sum(vectors.conj() * beside, axis=0) - 1).max()
    check(norms <= 1e-6, f"{label}: norms off by {norms:.1e}")
    reach = np.abs(whole[:, None] - values).min(axis=0).max() / max(np.abs(whole).max(), 1)
    check(reach <= 1e-6, f"{label}: no eigenvalue within {reach:.1e} of one found")
    if passed_over(nsl.eigs, ssl.eigs, a, k, m, options, size, label, values, whole):
        return "passed over"
    return which


@family(2)
def singular_values(rng):
    m, n = (int(v) for v in rng.integers(2, 50, 2))
    cplx, which = rng.random() < 0.3, str(rng.choice(["LM", "SM"]))
    a = (rng.standard_normal((m, n)) + (1j * rng.standard_normal((m, n)) if cplx else 0)) * (rng.random((m, n)) < 0.6)
    if rng.random() < 0.2:  # of low rank: singular values of zero
        rank = int(rng.integers(1, min(m, n) + 1))
        a = a[:, :rank] @ rng.standard_normal((rank, n))
    k = int(rng.integers(1, min(m, n)))
    label = f"svds {m}×{n} k={k} {which}{' complex' if cplx else ''}"
    whole = np.linalg.svd(a, compute_uv=False)
    found, ended = outcome(lambda: nsl.svds(getattr(ns, rng.choice(["csr", "csc"]) + "_array")(a), k, which=which))
    if ended is not None:
        check(isinstance(ended, nsl.ArpackNoConvergence) and outcome(lambda: ssl.svds(a, k, which=which))[1] is not None, f"{label}: {ended!r}, SciPy answers")
        return "no convergence"
    u, s, vh = map(arr, found)
    want, top = np.sort(whole)[-k:] if which == "LM" else np.sort(whole)[:k], whole.max(initial=0)
    close(s, want, 1e-7, 1e-7 * top, label)
    check((np.diff(s) >= 0).all(), f"{label}: values out of order")
    check(np.abs(a @ vh.conj().T - u * s).max() <= 1e-7 * max(top, 1e-300), f"{label}: residual {np.abs(a @ vh.conj().T - u * s).max():.1e}")
    for q in (u.conj().T @ u, vh @ vh.conj().T):
        check(np.abs(q - np.eye(k)).max() <= 1e-9, f"{label}: vectors not orthonormal")
    return which


@family(3)
def shift_at_an_eigenvalue(rng):
    """`sigma` at an eigenvalue, to rounding or beside it: one transformed eigenvalue is 1e15 times the others."""
    n = int(rng.integers(6, 80))
    k = int(rng.integers(1, min(n - 1, 7)))
    kind = rng.random()
    if kind < 0.3:  # each eigenvalue several times
        q = np.linalg.qr(rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if rng.random() < 0.3 else 0))[0]
        a = (q * rng.integers(-3, 4, n)) @ q.conj().T
        a = (a + a.conj().T) / 2
    elif kind < 0.6:  # a graph's Laplacian, singular
        w = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.1), 1) + np.diag(rng.random(n - 1) + 0.05, 1)
        a = np.diag((w + w.T).sum(0)) - w - w.T
    else:
        a = hermitian_of(rng, n, rng.random() < 0.3)
    whole = np.linalg.eigvalsh(a)
    top = max(np.abs(whole).max(), 1e-300)
    sigma = float(whole[rng.integers(n)]) + float(rng.choice([0, 1e-15, -1e-12, 1e-9])) * top
    label = f"eigsh n={n} k={k} sigma at an eigenvalue, {sigma!r}"
    found, ended = outcome(lambda: nsl.eigsh(ns.csc_array(a), k, sigma=sigma))
    if ended is not None:
        check("singular" in str(ended) or isinstance(ended, nsl.ArpackError), f"{label}: {ended!r}")
        return "refused"
    values, vectors = map(arr, found)
    want = np.sort(np.abs(whole - sigma))[:k]
    close(np.sort(np.abs(values - sigma)), want, 1e-7, 1e-7 * top, label)
    # The vectors of copies beside the shift keep a part of the others now and then, SciPy's oftener: under the bound eigsh documents.
    check(np.linalg.norm(a @ vectors - vectors * values, axis=0).max() <= 2 * np.sqrt(EPS) * top, f"{label}: residual")
    return "beside"


@family(2)
def ties_about_the_shift(rng):
    """`sigma` at an eigenvalue, or by a rounding beside it, and others at nearly one distance on either side: the nearest to `sigma`."""
    n, k, single = int(rng.integers(8, 45)), int(rng.integers(1, 6)), rng.random() < 0.5
    dtype, eps = (np.float32, 1.2e-7) if single else (np.float64, 2.3e-16)
    middle = float(rng.integers(-3, 4))
    spectrum = [middle] * int(rng.integers(1, 3))
    while len(spectrum) < n:
        away, copies = float(rng.uniform(0.1, 40)), int(rng.integers(1, 4))
        unequal = away * (1 + float(rng.choice([-1, 1])) * 10.0 ** float(rng.uniform(0.8 * np.log10(eps), -1)))
        spectrum += [middle - away] * copies + [middle + unequal] * copies
    q = np.linalg.qr(rng.standard_normal((n, n)))[0] if rng.random() < 0.5 else np.eye(n)
    a = (q * np.array(spectrum[:n])) @ q.T
    a = ((a + a.T) / 2).astype(dtype)
    sigma = middle * (1 + float(rng.choice([0, 1, -1, 30])) * eps) + float(rng.choice([0, 1])) * eps
    label = f"eigsh n={n} k={k} {dtype.__name__} sigma={sigma!r}"
    found, ended = outcome(lambda: nsl.eigsh(ns.csc_array(a), k, sigma=sigma))
    if ended is not None:
        check(isinstance(ended, (nsl.ArpackError, RuntimeError)), f"{label}: {ended!r}")
        return "refused"
    distances = np.sort(np.abs(np.linalg.eigvalsh(a.astype(float)) - sigma))[:k]
    close(np.sort(np.abs(arr(found[0]).astype(float) - sigma)), distances, 0, 2e-2 if single else 1e-6, label)
    return "found"


@family(2)
def mass_of_every_scale(rng):
    """``A x = w M x`` with `A` and `M` each times a number of its own: the eigenvalues times their quotient, the vectors as `M` measures."""
    n, single = int(rng.integers(12, 50)), rng.random() < 0.5
    k, dtype = int(rng.integers(1, 4)), np.float32 if single else np.float64
    a, m = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    a, m = a + a.T, m @ m.T / n + np.eye(n)
    most = 10 if single else 100
    first, second = (10.0 ** float(rng.uniform(-most, most)) for _ in range(2))
    whole = np.sort(sl.eigvalsh(a, m))
    options, wanted = {}, np.abs(whole)
    if rng.random() < 0.6:
        sigma = float(rng.uniform(whole[0], whole[-1]))
        options, wanted = {"sigma": sigma * (first / second)}, -np.abs(whole - sigma)
    label = f"eigsh n={n} k={k} {dtype.__name__} A times {first:.1e}, M times {second:.1e}, {options}"
    found, ended = outcome(lambda: nsl.eigsh(ns.csc_array((a * first).astype(dtype)), k, M=ns.csc_array((m * second).astype(dtype)), **options))
    check(ended is None, f"{label}: {ended!r}")
    values, vectors = arr(found[0]).astype(float) / (first / second), arr(found[1]).astype(float)
    order = np.argsort(wanted)[::-1]
    if len(order) > k and abs(wanted[order[k - 1]] - wanted[order[k]]) > 1e-2 * np.abs(whole).max():  # else either may be asked
        close(np.sort(values), np.sort(whole[order[:k]]), 0, (2e-3 if single else 1e-8) * np.abs(whole).max(), label)
    close(vectors.T @ (m * second) @ vectors, np.eye(k), 0, 1e-2 if single else 1e-6, label)
    return "sigma" if options else "greatest"


@family(2)
def masses_of_many_sizes(rng):
    """``A x = w M x`` with lumped masses over many orders of magnitude and `sigma` by the greatest eigenvalues: the nearest to it."""
    n, single = int(rng.integers(12, 50)), rng.random() < 0.5
    k, dtype, eps = int(rng.integers(1, 5)), np.float32 if single else np.float64, 1.2e-7 if single else 2.3e-16
    a = rng.standard_normal((n, n)) if rng.random() < 0.5 else 2 * np.eye(n) - 2 * np.eye(n, k=1)
    a = (a + a.T).astype(dtype)
    masses = (10.0 ** (-float(rng.uniform(1, 7 if single else 13)) * rng.permutation(np.linspace(0, 1, n)))).astype(dtype)
    by = 1 / np.sqrt(masses.astype(float))
    whole = np.linalg.eigvalsh(a.astype(float) * by * by[:, None])
    sigma = float(whole[rng.integers(n - 3, n)] * (1 + rng.choice([-1e-2, 1e-3, 1e-2, 0.1])))
    label = f"eigsh n={n} k={k} {dtype.__name__} masses from {masses.min():.1e} to 1, sigma={sigma!r}"
    found, ended = outcome(lambda: nsl.eigsh(ns.csc_array(a), k, M=ns.csc_array(np.diag(masses)), sigma=sigma))
    if ended is not None:
        check(isinstance(ended, nsl.ArpackNoConvergence), f"{label}: {ended!r}")
        return "refused"
    values, distances = arr(found[0]).astype(float), np.sort(np.abs(whole - sigma))
    close(np.sort(np.abs(values - sigma)), distances[:k], 0, (2e-3 if single else 1e-7) * np.abs(whole).max(), label)
    return "found"


@family(3)
def every_scale(rng):
    """A matrix times a number near either end of its dtype's range: the same eigenvalues and singular values, times it."""
    n, single = int(rng.integers(12, 50)), rng.random() < 0.5
    k, dtype = int(rng.integers(1, 4)), np.float32 if single else np.float64
    a = rng.standard_normal((n, n))
    call = str(rng.choice(["eigsh", "eigs", "svds", "norm"]))
    a = a + a.T if call[0] == "e" else a
    scale = 10.0 ** float(rng.uniform(-30, 30) if single else rng.uniform(-280, 280))
    held, label = ns.csr_array((a * scale).astype(dtype)), f"{call} n={n} k={k} {dtype.__name__} times {scale:.1e}"
    if call == "norm":
        close(float(nsl.norm(held, 2)) / scale, np.linalg.norm(a, 2), 1e-4, 0, label)
        return call
    options = {"return_singular_vectors": False} if call == "svds" else {"return_eigenvectors": False}
    found = np.abs(arr(getattr(nsl, call)(held, k, **options)).astype(complex) / scale)
    whole = np.sort(np.linalg.svd(a, compute_uv=False) if call == "svds" else np.abs(np.linalg.eigvalsh(a)))
    close(np.sort(found), whole[-k:], 1e-4, 1e-4 * whole[-1], label)
    return call


@family(2)
def least_singular_values(rng):
    """The least singular values of an ill-conditioned matrix: right to the square root of the rounding, or refused."""
    cols = int(rng.integers(5, 30))
    rows, k = cols + int(rng.integers(0, 40)), int(rng.integers(1, 4))
    dtype, condition = (np.float32, 10.0 ** rng.uniform(0, 6)) if rng.random() < 0.5 else (np.float64, 10.0 ** rng.uniform(0, 12))
    u, v = np.linalg.qr(rng.standard_normal((rows, cols)))[0], np.linalg.qr(rng.standard_normal((cols, cols)))[0]
    a = ((u * np.geomspace(1 / condition, 1, cols)) @ v.T).astype(dtype)
    label, eps = f"svds {rows}×{cols} k={k} {dtype.__name__} condition {condition:.0e}", np.finfo(dtype).eps
    found, ended = outcome(lambda: nsl.svds(ns.csr_array(a), k, which="SM"))
    if ended is not None:
        check(isinstance(ended, nsl.ArpackNoConvergence), f"{label}: {ended!r}")
        return "no convergence"
    left, s, right = map(arr, found)
    close(s, np.sort(np.linalg.svd(a.astype(float), compute_uv=False))[:k], 0, 10 * np.sqrt(eps), label)
    for q in (left.T @ left, right @ right.T):
        check(np.abs(q - np.eye(k)).max() <= 300 * eps, f"{label}: vectors not orthonormal by {np.abs(q - np.eye(k)).max():.1e}")
    return dtype.__name__


@family(3)
def beside_scipys_arrays(rng):
    """One of SciPy's arrays on either side of an operator."""
    m, n = (int(v) for v in rng.integers(1, 9, 2))
    a, b = ((rng.integers(-3, 4, (m, n)) * (rng.random((m, n)) < 0.6)).astype(float) for _ in range(2))
    f, g = (str(rng.choice(["csr", "csc", "coo", "bsr", "dia"])) for _ in range(2))
    name = str(rng.choice(["add", "sub", "mul", "eq", "ne", "lt", "gt", "le", "ge", "matmul"]))
    b = b.T if name == "matmul" else b
    x, y, call = getattr(ss, f + "_array")(a), getattr(ns, g + "_array")(b), getattr(operator, name)
    for left, right, want in ((x, y, call(a, b)), (y, x, call(b, a))):
        got = call(left, right)
        check(np.array_equal(arr(got.toarray()), want), f"{name} of SciPy's {f} and {g}, {m}×{n}")
    return name


@family(2)
def exponential_action(rng):
    n, cplx = int(rng.integers(1, 30)), rng.random() < 0.3
    a = (rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)) * (rng.random((n, n)) < 0.5) * 10.0 ** rng.uniform(-3, 0.5)
    b = rng.standard_normal((n, *rng.integers(1, 4, rng.integers(0, 2))))
    held = getattr(ns, str(rng.choice(FORMATS)) + "_array")(a)
    big = np.abs(b).max() * n
    if rng.random() < 0.5:
        close(nsl.expm_multiply(held, b), sl.expm(a) @ b, 0, 1e-12 * big * np.abs(sl.expm(a)).max(), f"expm_multiply n={n} |A| {np.abs(a).sum(0).max():.1e}")
        return "once"
    start, stop, num = float(rng.normal() * 2), float(rng.normal() * 2), int(rng.integers(2, 40))
    x = arr(nsl.expm_multiply(held, b, start=start, stop=stop, num=num))
    first = np.abs(sl.expm(start * a)).max()
    for i in {0, num // 2, num - 1}:
        t = start + (stop - start) * i / (num - 1)
        size = big * max(np.abs(sl.expm(t * a)).max(), first * np.abs(sl.expm((t - start) * a)).max() * n)
        close(x[i], sl.expm(t * a) @ b, 0, 1e-12 * size, f"expm_multiply n={n} from {start:g} to {stop:g} by {num}, time {i}")
    bound, exact = nsl.onenormest(held), np.abs(a).sum(axis=0).max()
    check(exact / 10 <= bound <= exact * (1 + 1e-12), f"onenormest n={n}: {bound} for {exact}")
    return "interval"


# -- integrals ---------------------------------------------------------------------------------------------------------


def integrand_of(rng):
    """A function of a drawn shape, and its name."""
    p, q, r = rng.uniform(-3, 3), 10.0 ** rng.uniform(-1, 2), rng.uniform(0.1, 3)
    return {
        "smooth": lambda x: math.exp(-r * abs(x)) * math.cos(p * x), "peak": lambda x: 1 / (1 + (q * (x - p)) ** 2), "step": lambda x: 1.0 if x > p else 0.25,
        "kink": lambda x: abs(x - p) * math.exp(-x * x), "root": lambda x: math.sqrt(abs(x - p)) / (1 + x * x), "wave": lambda x: math.sin(q * x) / (1 + x * x),
        "singular": lambda x: 1 / math.sqrt(abs(x - p)) / (1 + x * x) if x != p else 0.0, "zero": lambda x: 0.0, "gauss": lambda x: math.exp(-((x - p) * r) ** 2)}, p


def warned(function):
    """The answer, and whether an integration warning came with it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        answer = function()
    return answer, any("IntegrationWarning" in w.category.__name__ for w in caught)


@family(4)
def quadrature(rng):
    shapes, p = integrand_of(rng)
    shape = str(rng.choice(list(shapes)))
    f = shapes[shape]
    a, b = float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4))
    if rng.random() < 0.3:
        a, b = [(a, math.inf), (-math.inf, b), (-math.inf, math.inf), (math.inf, a)][rng.integers(4)]
    options = {"limit": int(rng.choice([1, 5, 50, 200])), "epsabs": float(rng.choice([0, 1e-10, 1.49e-8, 1e-3])), "epsrel": float(rng.choice([1e-12, 1.49e-8, 1e-3]))}
    finite = math.isfinite(a) and math.isfinite(b)
    if finite and rng.random() < 0.4:
        kind = rng.integers(4)
        if kind == 0:
            options["points"] = sorted(rng.uniform(min(a, b), max(a, b), rng.integers(1, 4)).tolist())
        elif kind == 1:
            options.update(weight=str(rng.choice(["cos", "sin"])), wvar=float(rng.choice([0.0, 0.5, 7.0, 200.0])))
        elif kind == 2:
            options.update(weight=str(rng.choice(["alg", "alg-loga", "alg-logb", "alg-log"])), wvar=tuple(rng.uniform(-0.9, 2, 2).tolist()))
        else:
            options.update(weight="cauchy", wvar=float(rng.uniform(-4, 4)))
    elif math.isfinite(a) and b == math.inf and rng.random() < 0.4:
        options.update(weight=str(rng.choice(["cos", "sin"])), wvar=float(rng.choice([0.7, 7.0])))
    label = f"quad {shape} p={p:.4g} [{a:.4g}, {b:.4g}] {options}"
    pair = both(lambda: warned(lambda: ni.quad(f, a, b, full_output=0, **options)), lambda: warned(lambda: si.quad(f, a, b, full_output=0, **options)), label)
    if pair is None:
        return "refused"
    ((value, error), told), ((their_value, their_error), their_told) = pair
    slack = 1e-9 * max(abs(their_value), 1e-3) + 1e-14
    check(abs(value - their_value) <= max(slack, min(error, their_error)) or (value != value and their_value != their_value), f"{label}: {value!r} ± {error:.1e}, SciPy {their_value!r} ± {their_error:.1e}")
    check(told == their_told or abs(error - their_error) <= 1e-2 * max(error, their_error), f"{label}: warned {told}, SciPy {their_told}")
    return options.get("weight", "points" if "points" in options else "plain")


@family(2)
def sampled_rules(rng):
    shape = tuple(int(n) for n in rng.choice([1, 2, 3, 4, 5, 9, 17], rng.integers(1, 4)))
    axis = int(rng.integers(-len(shape), len(shape)))
    y, n = rng.standard_normal(shape), shape[axis]
    if rng.random() < 0.2:
        y = y + 1j * rng.standard_normal(shape)
    name = str(rng.choice(["trapezoid", "simpson", "cumulative_trapezoid", "cumulative_simpson", "romb"]))
    options = {"axis": axis}
    if name != "romb" and rng.random() < 0.5 and (name != "simpson" or n > 1):  # SciPy 1.17 and 1.18 differ in the shape of one point's
        options["x"] = np.cumsum(rng.uniform(0.01, 1, n))
        if rng.random() < 0.2:
            options["x"][n // 2:] = options["x"][n // 2]  # points at one place
    else:
        options["dx"] = float(rng.uniform(0.1, 2))
    if name.startswith("cumulative") and rng.random() < 0.5:
        options["initial"] = 0
    label = f"{name} {shape} { {k: v for k, v in options.items() if k != 'x'} }{' x' if 'x' in options else ''}"
    if name == "cumulative_simpson" and np.iscomplexobj(y):
        y = y.real
    with np.errstate(all="ignore"):
        pair = both(lambda: getattr(ni, name)(y, **options), lambda: getattr(si, name)(y, **options), label)
    if pair is None:
        return "refused"
    close(pair[0], pair[1], 1e-10, 1e-11 * np.abs(y).max() * max(np.abs(options.get("x", options.get("dx"))).max(), 1), label)
    return name


class TooMany(Exception):
    pass


@family(3)
def initial_values(rng):
    n = int(rng.integers(1, 5))
    method = str(rng.choice(["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA", "LSODA"]))
    a = rng.standard_normal((n, n)) * 0.5 - float(rng.choice([2, 5])) * np.eye(n)
    bend, count = float(rng.choice([0, 0.5])), [0]

    def f(t, y):
        count[0] += 1
        if count[0] > 60000:
            raise TooMany
        y = np.asarray(y)
        return forward * (a @ y - bend * y ** 3) + math.sin(t)
    t0, t1 = float(rng.uniform(-1, 1)), float(rng.uniform(-3, 5))
    forward = 1.0 if t1 >= t0 else -1.0  # the way it damps
    options = {"method": method, "rtol": float(10.0 ** rng.integers(-9, -2)), "atol": float(10.0 ** rng.integers(-11, -4))}
    if rng.random() < 0.4:
        options["t_eval"] = np.linspace(t0, t1, int(rng.integers(1, 12)))
    dense = bool(rng.random() < 0.4)
    options["dense_output"] = dense
    if rng.random() < 0.4:
        def event(t, y):
            return float(y[0]) - 0.3
        event.terminal = bool(rng.integers(2))
        event.direction = float(rng.integers(-1, 2))
        options["events"] = event
    y0 = rng.uniform(-1, 1, n)
    label = f"solve_ivp {method} n={n} [{t0:.4g}, {t1:.4g}] rtol {options['rtol']:g} atol {options['atol']:g}{' t_eval' if 't_eval' in options else ''}{' event' if 'events' in options else ''}"

    def solved(module):
        count[0] = 0
        return module.solve_ivp(f, (t0, t1), y0, **options)
    pair = both(lambda: solved(ni), lambda: solved(si), label)
    if pair is None:
        return "refused"
    ours, theirs = pair
    if np.abs(theirs.y).max(initial=0) > 100:  # it grows without bound: rounding decides of its steps
        return "unstable"
    check(ours.status == theirs.status, f"{label}: status {ours.status}, SciPy's {theirs.status}")
    count[0] = -10 ** 6
    size = max(np.abs(theirs.y).max(initial=0), 1)
    if "t_eval" not in options and arr(ours.t).shape != theirs.t.shape:  # rounding may add a step to a thousand
        check(abs(len(arr(ours.t)) - len(theirs.t)) <= 2 + 0.01 * len(theirs.t), f"{label}: {arr(ours.t).shape} times, SciPy {theirs.t.shape}")
        close(ours.y[:, -1], theirs.y[:, -1], 0, max(1e-7, 100 * options["rtol"]) * size, label + " end")
        return method
    check(arr(ours.t).shape == theirs.t.shape and arr(ours.y).shape == theirs.y.shape, f"{label}: {arr(ours.t).shape} times, SciPy {theirs.t.shape}")
    check(abs(ours.nfev - theirs.nfev) <= max(10, 0.02 * theirs.nfev), f"{label}: {ours.nfev} evaluations, SciPy {theirs.nfev}")
    apart = np.abs(arr(ours.t) - theirs.t).max(initial=0)  # steps a rounding apart grow apart: each answers at its own times
    check(apart <= 1e-2 * (1 + abs(t1 - t0)), f"{label}: times {apart:.1e} apart")
    slope = max((np.abs(np.asarray(f(t, y))).max() for t, y in zip(theirs.t, theirs.y.T)), default=0)
    close(ours.y, theirs.y, 0, max(1e-7, 10 * options["rtol"]) * size + 2 * apart * slope, label)
    if "events" in options:
        check(len(ours.t_events[0]) == len(theirs.t_events[0]), f"{label}: {len(ours.t_events[0])} events, SciPy {len(theirs.t_events[0])}")
        close(ours.t_events[0], theirs.t_events[0], 0, max(1e-6, 100 * options["rtol"]) * size, f"{label} events")
    if dense and theirs.sol is not None:
        t = np.linspace(t0, theirs.sol.ts[-1], 7)
        close(ours.sol(t), theirs.sol(t), 0, max(1e-7, 100 * options["rtol"]) * size, f"{label} dense output")
    return method


# -- interpolants and derivatives ----------------------------------------------------------------------------------------


@family(4)
def interpolants(rng):
    n = int(rng.choice([1, 2, 3, 4, 5, 8, 20]))
    x = np.cumsum(10.0 ** rng.uniform(-3 if rng.random() < 0.2 else -1, 0.5, n)) - 2
    if rng.random() < 0.05 and n > 2:
        x[1] = x[0]  # refused
    trailing = tuple(int(k) for k in rng.integers(1, 4, rng.integers(0, 3)))
    axis = int(rng.integers(0, len(trailing) + 1))
    y = np.moveaxis(rng.standard_normal((n, *trailing)) if rng.random() < 0.7 else rng.integers(-2, 3, (n, *trailing)).astype(float), 0, axis)
    name = str(rng.choice(["CubicSpline", "PchipInterpolator", "Akima1DInterpolator", "CubicHermiteSpline"]))
    options, args = {"axis": axis}, (x, y)
    if name == "CubicSpline":
        bc = [None, "not-a-knot", "clamped", "natural", "periodic", ((1, 0.5), (2, -1.0))][rng.integers(6)]
        if isinstance(bc, tuple):
            bc = tuple((order, np.full(trailing, value)) for order, value in bc)
        if bc == "periodic" and n > 1:
            y = np.moveaxis(y, axis, 0).copy()
            y[-1] = y[0]
            y = np.moveaxis(y, 0, axis)
            args = (x, y)
        if bc is not None:
            options["bc_type"] = bc
    elif name == "Akima1DInterpolator" and rng.random() < 0.5:
        options["method"] = "makima"
    elif name == "CubicHermiteSpline":
        args = (x, y, rng.standard_normal(y.shape))
    options["extrapolate"] = [None, True, False, "periodic"][rng.integers(4)]
    label = f"{name} n={n} y {y.shape} { {k: v if not isinstance(v, tuple) else 'given' for k, v in options.items()} }"
    pair = both(lambda: getattr(np_i, name)(*args, **options), lambda: getattr(sp_i, name)(*args, **options), label)
    if pair is None:
        return "refused"
    ours, theirs = pair
    points = np.concatenate([x, rng.uniform(x[0] - 1, x[-1] + 1, 9), [np.nextafter(x[0], -9), np.nextafter(x[-1], 99)]])
    periodic = theirs.extrapolate == "periodic"  # by `extrapolate`, or by `bc_type` where it is None
    step = np.diff(x).min()
    size, wild = np.abs(y).max() + 1e-300, (np.diff(x).max() / step) ** 2 + ((x[-1] - x[0] + 1) / step) ** 3
    for order in range(4):
        pair = both(lambda: ours(points, order), lambda: theirs(points, order), f"{label} derivative {order}")
        if pair is not None:
            close(*kept_finite(pair, periodic, points, label), 1e-9, 1e-13 * size * wild / step ** order, f"{label} derivative {order}")
    lo, hi = (float(v) for v in rng.uniform(x[0] - 1, x[-1] + 1, 2))
    for what, call in (("integrate", lambda p: p.integrate(lo, hi)), ("derivative", lambda p: p.derivative()(points)), ("antiderivative", lambda p: p.antiderivative()(points))):
        pair = both(lambda: call(ours), lambda: call(theirs), f"{label} {what}")
        if pair is not None:
            kept = kept_finite(pair, periodic, points, label) if what == "derivative" else pair  # an antiderivative ends
            close(*kept, 1e-9, 1e-13 * size * wild * max(1 / step, (x[-1] - x[0] + 1)), f"{label} {what}")
    return name


def kept_finite(pair, periodic, points, label):
    """Both answers, without the points SciPy makes NaN of a periodic interpolant by a rounding of its bounds: ours never are."""
    ours, theirs = map(arr, pair)
    if not periodic or not np.isfinite(points).all():
        return ours, theirs
    check(np.isfinite(ours).all(), f"{label}: a finite point of a periodic interpolant is NaN")
    return np.where(np.isnan(theirs), 0, ours), np.where(np.isnan(theirs), 0, theirs)


@family(4)
def splines(rng):
    k = int(rng.integers(0, 8))
    n = k + int(rng.integers(1, 12))
    t = np.sort(rng.random(n + k + 1) * 5) if rng.random() < 0.5 else np.sort(rng.integers(0, 6, n + k + 1)).astype(float)
    if rng.random() < 0.5:
        t[:k + 1], t[n:] = t[k], t[n]
    trailing = tuple(int(e) for e in rng.integers(1, 4, rng.integers(0, 3)))
    c = rng.standard_normal((n + int(rng.integers(0, 2)), *trailing))
    if rng.random() < 0.3:
        c = c + 1j * rng.standard_normal(c.shape)
    axis = int(rng.integers(0, c.ndim))
    past = [True, False, "periodic"][rng.integers(3)]
    label = f"BSpline k={k} t={t.tolist()} c {c.shape} axis={axis} {past}"
    given = np.moveaxis(c, 0, axis)
    pair = both(lambda: np_i.BSpline(t, given, k, past, axis), lambda: sp_i.BSpline(t, given, k, past, axis), label)
    if pair is None:
        return "refused"
    ours, theirs = pair
    x = np.concatenate([rng.uniform(t[0] - 1, t[-1] + 1, 9), t, [np.nan]])
    first, last = t[k], t[n]
    if k > 0 and t[n - 1] == last:  # SciPy's take the polynomial of an empty interval from the last base knot on, 0: the last that is not empty is right
        wide = np.flatnonzero(t < last)[-1]
        width, whole = last - t[wide], np_i.BSpline(t, c, k, True)
        nodes = np.cos(np.pi * (np.arange(k + 1) + 0.5) / (k + 1)) / 2 + 0.5  # in the last interval, its polynomial through them
        lagrange = np.array([np.prod([(1 - b) / (a - b) for b in nodes if b != a]) for a in nodes])
        inner = arr(whole(t[wide] + width * nodes))
        close(whole(last), np.tensordot(lagrange, inner, 1), 1e-7, 1e-7 * (np.abs(inner).max() + 1e-300), f"{label} at its repeated end")
        x = np.concatenate([rng.uniform(first, last, 9), t[(t >= first) & (t < last)], [np.nan]])
    for nu in range(k + 1):
        close(ours(x, nu), theirs(x, nu), 0, 0, f"{label} derivative {nu}")
    inside = np.sort(rng.uniform(first, last, 8))
    values = arr(np_i.BSpline(t, given, k, True, axis)(inside))
    scale = np.abs(c).max() + 1e-300
    close(np_i.PPoly.from_spline(np_i.BSpline(t, given, k, True, axis))(inside), values, 1e-7, 1e-7 * scale, f"{label} as a PPoly")
    at = float(rng.uniform(first, last))
    if past != "periodic":
        close(ours.insert_knot(at)(inside), values, 1e-9, 1e-9 * scale, f"{label} with the knot {at}")
    lo, hi = sorted(float(v) for v in rng.uniform(first, last, 2))
    nodes, weights = np.polynomial.legendre.leggauss(6)
    edges = np.unique(np.clip(np.concatenate([[lo, hi], t]), lo, hi))
    half = np.diff(edges) / 2
    sampled = arr(np_i.BSpline(t, c, k)(((edges[1:] + edges[:-1]) / 2)[:, None] + half[:, None] * nodes))
    close(ours.integrate(lo, hi), np.einsum("i,j,ij...->...", half, weights, sampled), 1e-9, 1e-9 * scale, f"{label} integral {lo} {hi}")
    return f"BSpline {k}"


@family(4)
def fitted_splines(rng):
    k = int(rng.integers(0, 7))
    kind = str(rng.choice(["ends", "knots", "periodic", "least squares", "smoothing"]))
    n = int(rng.integers(2 if kind == "periodic" else 5 if kind == "smoothing" else k + 1, 40))
    x = np.cumsum(10.0 ** rng.uniform(-1, 0.5, n)) - 2
    trailing = tuple(int(e) for e in rng.integers(1, 4, rng.integers(0, 3)))
    y = rng.standard_normal((n, *trailing))
    if rng.random() < 0.3 and kind != "smoothing":
        y = y + 1j * rng.standard_normal(y.shape)
    label = f"{kind} k={k} n={n} y {y.shape} {y.dtype}"
    size = np.abs(y).max()

    def determined(points, t, count):  # Schoenberg and Whitney's condition, drawn off the library
        rows, j = sp_i.BSpline.design_matrix(points, t, k).toarray() != 0, 0
        for row in rows:
            j += bool(j < count and row[j])
        return j == count

    if kind == "periodic":
        k = max(k, 2)
        y[-1] = y[0]
        s = np_i.make_interp_spline(x, y, k, bc_type="periodic")
        big = np.abs(arr(s.c)).max()
        close(s(x), y, 1e-9, 1e-11 * big, f"{label} through its points")
        for nu in range(1, k):
            ends = arr(s(x[[0, -1]], nu, extrapolate=True))
            close(ends[0], ends[1], 1e-8, 1e-9 * big * (k / np.diff(x).min()) ** nu, f"{label} derivative {nu} at its ends")
    elif kind == "ends":
        bc = [None, "clamped", "natural", "not-a-knot"][rng.integers(4)]
        pair = both(lambda: np_i.make_interp_spline(x, y, k, bc_type=bc), lambda: sp_i.make_interp_spline(x, y, k, bc_type=bc), f"{label} {bc}")
        if pair is None:
            return "refused"
        close(pair[0].t, pair[1].t, 0, 0, f"{label} {bc} knots")
        close(pair[0](x), y, 1e-9, 1e-11 * np.abs(arr(pair[0].c)).max(), f"{label} {bc} through its points")
    elif kind == "knots":
        t = np.concatenate([[x[0]] * (k + 1), np.sort(rng.uniform(x[0], x[-1], n - k - 1)), [x[-1]] * (k + 1)])
        if t[k] == t[n]:
            return "refused"
        good = determined(x, t, n)
        ours = outcome(lambda: np_i.make_interp_spline(x, y, k, t))
        check(not k or (ours[1] is None) == good, f"{label} t={t.tolist()}: {ours} where the points determine it: {good}")
        if k and good:
            close(ours[0](x), y, 1e-9, 1e-11 * np.abs(arr(ours[0].c)).max(), f"{label} through its points")
    elif kind == "least squares":
        t = np.concatenate([[x[0]] * (k + 1), np.sort(rng.uniform(x[0], x[-1], int(rng.integers(0, max(1, n - k))))), [x[-1]] * (k + 1)])
        count = t.size - k - 1
        w = rng.uniform(0.5, 2, n) if rng.random() < 0.5 else np.ones(n)
        ours = outcome(lambda: np_i.make_lsq_spline(x, y, t, k, w))
        good = (t[k] < t[count] or k == 0) and count <= n and determined(x, t, count)
        check((ours[1] is None) == good, f"{label} t={t.tolist()}: {ours} where the points determine it: {good}")
        if good:
            rows = sp_i.BSpline.design_matrix(x, t, k).toarray() * w[:, None]
            left = (arr(ours[0](x)) - y).reshape(n, -1) * w[:, None]
            close(rows.T @ left, np.zeros((count, left.shape[1])), 0, 1e-12 * n * (size + np.abs(arr(ours[0].c)).max()), f"{label} residual")
    else:
        w = rng.uniform(0.5, 2, n) if rng.random() < 0.5 else np.ones(n)
        lam = float(10 ** rng.uniform(-3, 4))
        ours = np_i.make_smoothing_spline(x, y, w, lam)

        def cost(s):  # the penalty by Gauss's rule, exact for a cubic's squared second derivative
            middle, half = (x[1:] + x[:-1]) / 2, np.diff(x) / 2
            nodes, weights = np.polynomial.legendre.leggauss(3)
            bend = arr(s(middle[:, None] + half[:, None] * nodes, 2)) ** 2
            return np.einsum("i,i...->...", w, (y - arr(s(x))) ** 2) + lam * np.einsum("i,j,ij...->...", half, weights, bend)

        least = cost(ours)
        for _ in range(3):  # no natural cubic spline near it costs less
            step = 1e-3 * rng.standard_normal(y.shape)
            other = np_i.make_interp_spline(x, arr(ours(x)) + step, 3, bc_type="natural")
            check((cost(other) >= least * (1 - 1e-7) - 1e-9).all(), f"{label} lam={lam}: {cost(other)} below {least}")
        close(np_i.make_smoothing_spline(x, y, w)(x).shape, y.shape, 0, 0, f"{label} by cross-validation")
    return kind


FUNCTIONS = (("exp", lambda xp, x: xp.exp(x), np.exp), ("sin", lambda xp, x: xp.sin(3 * x), lambda x: 3 * np.cos(3 * x)), ("rational", lambda xp, x: 1 / (1 + x * x), lambda x: -2 * x / (1 + x * x) ** 2),
             ("cubic", lambda xp, x: x ** 3 - x, lambda x: 3 * x ** 2 - 1), ("log", lambda xp, x: xp.log(x * x + 1), lambda x: 2 * x / (x * x + 1)))


@family(2)
def derivatives(rng):
    name, f, exact = FUNCTIONS[rng.integers(len(FUNCTIONS))]
    x = rng.uniform(-2, 2, tuple(int(n) for n in rng.integers(0, 4, rng.integers(0, 3))))
    options = {"order": int(rng.choice([2, 4, 8, 12])), "initial_step": float(rng.choice([0.5, 0.05, 2.0])), "step_factor": float(rng.choice([2.0, 1.5, 3.0])),
               "step_direction": rng.integers(-1, 2, x.shape) if rng.random() < 0.3 else int(rng.integers(-1, 2)), "maxiter": int(rng.choice([1, 3, 10]))}
    label = f"derivative {name} x {x.shape} { {k: v for k, v in options.items() if not hasattr(v, 'shape')} }"
    ours, theirs = nd.derivative(lambda t: f(numerical, t), x, **options), sd.derivative(lambda t: f(np, t), x, **options)
    success, error, value = arr(ours.success), arr(ours.error), arr(ours.df)
    check(value.shape == x.shape, f"{label}: shape {value.shape}")
    with np.errstate(all="ignore"):
        far = np.abs(value - exact(x)) > 1e-6 * (1 + np.abs(exact(x))) + 100 * error
    check(not (far & success).any(), f"{label}: {value[far & success][:2]} said right for {exact(x)[far & success][:2]}")
    lost = np.asarray(theirs.success) & ~success
    check(not (lost & (np.abs(value - exact(x)) > 1e-6 * (1 + np.abs(exact(x))))).any(), f"{label}: no convergence where SciPy's does")
    if x.size and rng.random() < 0.3:
        m = rng.standard_normal((2, 3))
        point = rng.uniform(-1, 1, 3)
        jacobian = arr(nd.jacobian(lambda t: numerical.stack([m[i, 0] * numerical.sin(t[0]) + m[i, 1] * t[1] * t[2] + m[i, 2] * t[2] ** 2 for i in range(2)]), point).df)
        want = np.array([[row[0] * math.cos(point[0]), row[1] * point[2], row[1] * point[1] + 2 * row[2] * point[2]] for row in m])
        close(jacobian, want, 1e-8, 1e-8, "jacobian")
        hessian = arr(nd.hessian(lambda t: numerical.sin(t[0]) * t[1] + t[2] ** 2 * t[1], point).ddf)
        s, c = math.sin(point[0]), math.cos(point[0])
        close(hessian, np.array([[-s * point[1], c, 0], [c, 0, 2 * point[2]], [0, 2 * point[2], 2 * point[1]]]), 1e-6, 1e-6, "hessian")
    return name


# -- the campaign --------------------------------------------------------------------------------------------------------


def run_case(seed, index, chosen, tally):
    rng = np.random.default_rng([seed, index])
    names = [chosen] if chosen else list(FAMILIES)
    weights = np.array([FAMILIES[name][1] for name in names], dtype=float)
    name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
    failure, kind = None, "failed"
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            kind = FAMILIES[name][0](rng)
        except Failure as wrong:
            failure = str(wrong)
        except Exception as caught:  # noqa: BLE001 - a refusal of what every side should answer
            line = caught.__traceback__
            while line.tb_next is not None:
                line = line.tb_next
            failure = f"{caught!r} at {line.tb_frame.f_code.co_filename.rsplit('/', 1)[-1]}:{line.tb_lineno}"
    counts = tally.setdefault(name, {})
    counts[kind] = counts.get(kind, 0) + 1
    return name, failure


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=int(time.time()))
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--case", type=int, help="run this one case only")
    parser.add_argument("--family", choices=sorted(FAMILIES), help="draw from this family only")
    args = parser.parse_args()
    indices = [args.case] if args.case is not None else range(args.cases)
    only = f" --family {args.family}" if args.family else ""
    print(f"seed {args.seed}, {len(indices)} cases{only}", flush=True)
    failed, started, tally = 0, time.time(), {}
    for index in indices:
        name, failure = run_case(args.seed, index, args.family, tally)
        if failure:
            failed += 1
            print(f"FAIL case {index} ({name}) {failure[:700]}\n     repro: python3 fuzz/scipy_modules.py --seed {args.seed} --case {index}{only}", flush=True)
    for name in sorted(tally):
        print(f"  {name:<22} " + ", ".join(f"{kind} {count}" for kind, count in sorted(tally[name].items(), key=lambda item: str(item[0]))), flush=True)
    print(f"{failed} failure(s) in {time.time() - started:.0f} s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
