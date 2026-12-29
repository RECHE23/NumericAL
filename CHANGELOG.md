# Changelog

All notable changes to NumericAL. Versions are calendar-based (`YYYY.M.PATCH`, the patch resetting each
month; PEP 440 drops leading zeros). The project holds SciForge's quality bar (its `CONVENTIONS.md`): 100%-4D coverage of
`include/`, clang and GCC, sanitizers, MISRA, and a NumPy differential.
A change that can break code is listed under **Breaking** and held for a month's first release (see
`RELEASING.md`).

## Unreleased

SciPy's sparse arrays and solvers, quadrature, initial value problems, interpolants, splines and finite differences, under SciPy's names:
the guide's page on [SciPy's modules](https://reche23.github.io/NumericAL/guide/scipy.html). They are loaded once one is asked: `import
numerical` takes the time it did.

### Breaking

- **NumPy 2.6's answers, where it corrects older ones** (without a month's notice, as `RELEASING.md` says of what NumPy corrects): `insert` refuses every index out of bounds; `digitize` refuses a NaN among several
  bins, and complex bins; `base_repr(0, 2, padding=2)` is `'000'`; `i0` is right up to 713 and infinite at the infinities (it overflowed or
  was NaN); `reciprocal` and `** -1` of a complex zero have an infinite real part, not two NaNs; `linspace` between equal infinities is that infinity;
  `quantile` gives a zero another sign under `weibull`, `median_unbiased` and `hazen`; `gradient` takes the steps between int64 points
  exactly.
- **NumPy's functions and ufuncs given a `Tensor` call NumericAL's of the same name** (NEP 13 and NEP 18), and so do a NumPy array's
  operators beside a `Tensor`: `np.sort(t)`, `np.exp(t)`, `np.ones(2) + t` answer a `Tensor` with NumericAL's bits, where they
  answered a NumPy array with NumPy's. A call NumericAL does not take stays NumPy's, its answer a `Tensor` where a `Tensor` holds its
  dtype. `np.asarray(t)` and `np.array(t)` stay NumPy arrays: call one of them first to keep NumPy's answer; so do
  `np.ravel(t)` and `np.atleast_1d(t)` (`2d`, `3d`), by which SciPy reads what it is given. A `Tensor` is never
  written into: `out=t` and `np.add.at(t, ...)` raise `ValueError`. Of 634 common calls of NumPy, SciPy, pandas, scikit-learn, matplotlib,
  statsmodels and xarray given Tensors, those that no longer answer write into the result (`np.sort(t)[0] = 1`) or read what an
  `ndarray` alone has (`flags`, `flat`, `view`): take `np.array` of the answer. A reduction (`np.mean(t)`) answers a Tensor of
  rank 0, not NumPy's scalar: pass `float(x)` to `json`, `statistics`, or to a list pandas makes a column of. `str` of an answer is a Tensor's, and pandas takes a
  mask, a key of `groupby` and `unique`'s operand as NumPy arrays only: `df[np.asarray(t > 0)]`.
- **`np.linalg.inv`, `det`, `solve` and the other functions of a matrix raise `LinAlgError` for a `Tensor` that holds a NaN or an infinity**,
  as `numerical`'s own of those names do, where NumPy's answered NaN; one such matrix refuses its whole stack. `np.asarray(t)` keeps
  NumPy's answer.
- **`numerical.fft.fftshift` and `ifftshift` keep an int64 or bool Tensor's dtype**, as NumPy's: they answered float64, which holds no
  integer past 2^53 exactly.
- **In C++, `/` and `pow` of complex tensors take the same algorithm under every C++ standard library**: the quotient
  by Smith's method (`float` in `double`), scaled near the ends of the range, with C's Annex G for the infinities and
  zeros, and the power as glibc's `cpow`, `exp(b log a)` by the library's own complex exponential and logarithm; both
  were `std::complex`'s, each library's own. An infinite quotient, and one of parts near the ends of the range, may
  change beyond its last bits: from a NaN or an infinity into the right value, in the changes seen.
  The quotients' bits are now the same under Clang and GCC, on arm64 and
  x86-64; the powers still follow the C library's real functions. On x86-64 Linux both keep their bits, but for `double`
  quotients whose parts are past 2^960, under 2^−900 or infinite; on macOS four quotients in five of random numbers in
  [−1, 1] change in their last bits. One M1 Pro core, 4096 `complex<double>` quotients: 15.4 → 6.2 ns each; one AVX2 core
  under GCC, 4.0 → 9.
  Python's operators, which are NumPy's loops, are not concerned.

### Added

- **`conjugate_gradient` in C++** (`numerical/iterative.hpp`), for a sparse symmetric positive definite `csr_matrix<T>` (`float` or
  `double`): without a preconditioner, with `jacobi_preconditioner` (the diagonal) or `incomplete_cholesky_preconditioner` (IC(0) on the
  lower triangle's pattern, the diagonal shifted by `α · diag(A)` where a pivot is not positive, `shift()` giving `α`), or any type
  with `apply(r, z)`. It stops at `|b − A x| < max(rtol · |b|, atol)` (`iteration_rules`), the residual computed anew, never the one the
  recurrence carries, and answers `iterative_solution`: `x`, the status (`converged`, `limit_reached`, `not_symmetric`,
  `not_positive_definite`, `broken_down`), the iterations and that residual. A matrix is symmetric to 64 roundings of
  `max(√|a_ii a_jj|, |a_ij|, |a_ji|)`, so that an assembly summing `a_ij` and `a_ji` in two orders passes. A `b` whose squares underflow
  is solved scaled by a power of two, with the same bits; an infinite `|b|` ends `broken_down`. Only wrong sizes (a preconditioner's
  included) and tolerances below 0 throw. The same bits on any number of threads; nothing allocated during the iterations. On a
  Laplacian of 12³, IC(0) takes 23 iterations where none takes 60.
- **A reproducible mode: `numerical.set_reproducible(True)`, or `NUMERICAL_REPRODUCIBLE=1`**, under which the same operands give the same bits
  on arm64 and x86-64, under Linux, macOS and Windows, whatever the compiler and the number of threads: the portable kernel, NumericAL's own
  elementary functions (`own_math.hpp`) and nothing rounded as a library beside it. Off at first, and the usual mode's bits are as before; in C++,
  `numerical::set_reproducible` (`reproducible.hpp`). See the guide's page on
  [reproducibility](https://reche23.github.io/NumericAL/guide/reproducibility.html) for its cost and what it leaves out.
- **`numerical.integrate.LSODA`, and `solve_ivp(..., method="LSODA")`**, ODEPACK's solver as `scipy.integrate`'s: Adams methods up to order 12,
  the backward differentiation formulas where the problem is stiff, the change made along the way, a full or a band Jacobian (`lband`, `uband`)
  given or by differences; in C++, `ode.hpp`'s `lsoda`. Where the problem is not stiff the steps and states have the bits of SciPy's x86-64 build.
  `min_step` is kept to, which SciPy 1.18 leaves out, and a right-hand side that gives NaN is a step to take shorter. One M1 Pro, against
  SciPy 1.18.1: the heat equation at 10 000 points, tridiagonal, 57 ms for 74; Van der Pol's oscillator at mu = 1000, two components, 4.9 ms
  for 3.1, most of it in the arithmetic of the right-hand side's scalars.
- **A Tensor's `dtype` has the attributes of NumPy's**: still the string of its name, equal to `"float64"` as before, it is a
  `numerical.DType`, with `kind`, `itemsize`, `name`, `type` and the rest, and equals `numpy.float64` and `float` too. SciPy's `minimize` and `differential_evolution` read `type` of what
  an objective answers, and raised `AttributeError` for a Tensor (`lambda v: numerical.sum((v - b)**2)`); xarray and networkx read `kind`.
- **A Tensor has `__array__`**, by which pandas and scikit-learn know an array: `pandas.Series(t)` and a column of a `DataFrame` hold float64,
  where they held objects, and `pandas.Index(t)`, `pandas.cut(t, 3)`, `accuracy_score(t, u)`, which refused a Tensor, take it. NumPy reads a
  Tensor as before, without a call.
- **`numerical.interpolate.BSpline`, `make_interp_spline`, `make_lsq_spline` and `make_smoothing_spline`**, splines of any degree in the
  B-spline basis, as `scipy.interpolate`'s, with `PPoly.from_spline`; in C++, `bspline.hpp`. Values, derivatives, inserted knots and design
  matrices have SciPy's bits. Points that leave a coefficient undetermined raise `LinAlgError`, where SciPy 1.18 may answer with what
  rounding left; complex values may be periodic, and integrated. One M1 Pro, against SciPy 1.17: a smoothing spline of 1000 points with
  its penalty found 3.7 ms for 269, least squares of 100 000 points by 5004 coefficients 10 ms for 6.6 s, 100 000 points of a spline 1.2 ms for
  4.3; the derivative of 100 000 coefficients is SciPy's quicker, 0.4 ms for 0.15.
- **`numerical.sparse.lil_array` and `dok_array`**, whose elements are assigned: `a[i, j] = x`, and by slices, arrays and masks, from
  numbers, dense or sparse arrays, `+=` and its kin in place, with `rows`, `data`, `getrow`, `getrowview` and `resize`, the methods of a dictionary
  (`items`, `get`, `update`, `pop`…), `tolil` and `todok`. The other sparse arrays, and every `Tensor`, stay as they were made. One M1 Pro,
  against SciPy 1.18.1: 30 000 elements assigned one by one 18 ms for 26 (`lil`), 16 for 126 (`dok`); by arrays of positions, SciPy's are
  up to four times quicker. A value is always held in the array's dtype.
- **`numerical.sparse.linalg.eigs`: some eigenvalues and eigenvectors of any square matrix**, as `scipy.sparse.linalg`'s: `which`, `sigma` with
  its `OPpart`, generalised problems, operators. By Arnoldi's process restarted from a Schur form (Stewart), which draws the subspaces of
  ARPACK's implicit restarts: of 390 drawn problems, plain and generalised, it finds the eigenvalues asked in 379, ARPACK in 322; the
  others lie inside the spectrum. The most wanted eigenvalue comes first for a complex matrix too.
  Inside the spectrum (`'SM'`, `'SI'`) more vectors are kept by default: of 110 matrices of order 60 to 160 `'SI'` answers right for 102,
  SciPy's for 20.
- **`numerical.sparse.linalg.expm_multiply`, the action of a matrix exponential, and `onenormest`**, as `scipy.sparse.linalg`'s, by Al-Mohy
  and Higham's algorithm. An interval may begin anywhere and run backwards: its terms are chosen for each time, where SciPy 1.18 chooses
  them for the length of the interval alone, and answers wrong for a `start` far from zero or after `stop`. A vector of 22 500 elements
  moved over 40 times on one M1 Pro: 45 ms, SciPy 146.
- **`numerical.sparse.save_npz` and `load_npz`**, in `scipy.sparse`'s files, each reading the other's, without NumPy and without pickle.
- **`numerical.sparse.bsr_array` and `dia_array`**, the arrays by blocks of compressed rows and by diagonals, as `scipy.sparse`'s, with
  `tobsr`, `todia` and `blocksize`, and **`random_array`**, whose array for one of NumPy's generators, or a seed, is SciPy's element for
  element. `eye_array` and `diags_array` answer by diagonals by default, `kron` by blocks for a second operand half full, as SciPy's.
  On one M1 Pro, against SciPy 1.18.1: the product of 120 000 rows by 3 × 3 blocks with a vector 436 µs for 1756, five diagonals of
  200 000 with four columns 0.86 ms for 3.7, the conversion to diagonals 1.8 ms for 21.6. The blocks of a row are always in order, an
  element or a slice is taken of either format, and a product whose diagonals never meet answers zeros, where SciPy raises.
- **`numerical.sparse.linalg.spilu`**, an incomplete LU factorisation to precondition the iterative solvers with (Saad's ILUTP), and in C++
  `sparse_lu_decomposition`'s constructor of `incomplete_lu_rules`: SciPy's arguments and rules, the elements left out this method's own. On
  the five-point operator of a 60 × 60 grid, by default, `gmres` to 1e-10 takes 6 steps where SuperLU's factors, a little larger, take 59.
  The factorisation itself takes one to three times SuperLU's time. A `fill_factor` of 0, on which SciPy 1.18 does not end, is refused.
- **`numerical.sparse.linalg.eigsh` and `svds`: some eigenvalues of a symmetric (Hermitian) matrix, some singular values of any**, as
  `scipy.sparse.linalg`'s: `which`, `sigma` and its three modes, generalised problems, operators, `ArpackNoConvergence`. By the Lanczos
  process restarted thickly, which draws the subspaces of ARPACK's implicit restarts: the values and vectors agree to the tolerance,
  the signs aside, in one to two times SciPy's. The eigenvalues come in increasing order for a complex matrix too, the
  same first vector is drawn at each call, the zero matrix has an answer, and a `k` that is no integer or a `v0` of another length is
  refused, on which SciPy 1.18 may end the process. `norm(a, 2)` of a sparse array is the greatest of `svds`. An eigenvalue
  repeated is given as often as it is: the answer is sought again from a drawn vector before it is taken; and the vectors of a singular
  value of zero are of the null space, where SciPy 1.18's may be a rounding's.
- **Sparse linear systems: `numerical.sparse.linalg`'s `splu`, `spsolve`, `factorized`, `spsolve_triangular`, `inv`, `matrix_power`,
  `norm`, `spbandwidth` and `is_sptriangular`**, as `scipy.sparse.linalg`'s. The factorisation is Gilbert and Peierls's by blocks of
  columns of one pattern, with partial pivoting, the columns first in an order of minimum degree: its factors and permutations are
  not SuperLU's, the solutions agree to rounding. One M1 Pro: 0.65 to 0.9 of SuperLU's elements on grids and random matrices, in about
  twice its time (a 300 × 300 grid: 521 ms against 261).
- **In C++, `numerical::sparse_lu_decomposition`** (`sparse_lu.hpp`), of a `csr_matrix`: `solve` for a vector or a matrix.
- **`numerical.sparse`: `scipy.sparse`'s `csr_array`, `csc_array` and `coo_array`**, of one or two axes: conversions, sums, products
  (with vectors, matrices and one another, shared among the threads by rows, the same bits on any number of them), comparisons,
  reductions, indexing by integers, slices, arrays and masks, and the functions that build them (`eye_array`, `diags_array`,
  `block_array`, `hstack`, `vstack`, `block_diag`, `kron`, `kronsum`, `tril`, `triu`, `find`). The answers, formats, warnings and
  refusals are SciPy's, but: the arrays by compressed lines are always in order and without duplicates, the indices are int64, the
  elements are not assigned one by one, complex numbers have no order, and the formats `lil` and `dok` are not there
  (scipy.sparse's arrays of any format are taken). One M1 Pro, 200 000 rows of 8: a product with a vector 0.34 of SciPy's
  time, with 8 vectors 0.27, with itself 0.62; at 100 rows a product with a vector takes 1.7 times SciPy's (12 µs against 7).
- **In C++, `numerical::csr_matrix`** (`sparse.hpp`): a sparse matrix by compressed rows, from triplets, arrays or a dense
  matrix, its transpose, its products, its sums and other element-by-element operations (`sparse_operation`), its rows.
- **`numerical.sparse.linalg`: `scipy.sparse.linalg`'s linear operators and iterative solvers.** `LinearOperator`, a matrix
  known by its products (sums, products, powers, scalar multiples, `H`, `T`, stacks, subclasses), and `aslinearoperator`; the
  solvers `cg`, `bicg`, `bicgstab`, `cgs`, `gmres`, `lgmres`, `gcrotmk`, `minres`, `qmr` and `tfqmr` of `A x = b`, and `lsqr` and
  `lsmr` of least-squares problems, in SciPy's steps, preconditioners, callbacks and stopping codes included. `A` is a Tensor, an
  array-like, an operator, or one of scipy.sparse's matrices, whose own products are taken. `cg` ends on a residual of exactly
  zero, where SciPy's goes on to NaN, and `minres` solves a real symmetric system of complex right-hand side, on which SciPy's
  divides by zero.
- **`make fuzz-modules`** (`fuzz/scipy_modules.py`), a campaign on these modules, part of `make check-release` and of the weekly long fuzzing:
  each answer held to what defines it, a dense matrix, a residual, an exact derivative, and to SciPy where nothing does.
- **`tensor @ x` leaves the product to `x`** where no Tensor is read from it and it defines `__rmatmul__`, as NumPy's arrays do:
  it raised `TypeError`.
- **`numerical.integrate.solve_ivp`: `scipy.integrate`'s initial value problems**, by its solvers `RK23`, `RK45`, `DOP853`,
  `Radau` and `BDF` in their steps (`LSODA`, ODEPACK's, is not there): `t_eval`, `dense_output`, events (`terminal`,
  `direction`), `args`, tolerances for each component, complex states, and for the implicit ones a Jacobian given, constant
  or by finite differences, with `jac_sparsity` (scipy.sparse's matrices are taken, written out). The classes too, with
  `OdeSolver`, `DenseOutput` and `OdeSolution`. The states agree with SciPy's to the rounding a problem amplifies, the
  counts of evaluations being the same on all but the stiffest. A right-hand side that gives NaN from the start fails (status
  -1), where SciPy 1.18 never returns. A `t_span` that holds NaN is refused, for the same reason.
- **`numerical.differentiate`: `scipy.differentiate`'s `derivative`, `jacobian` and `hessian`**, finite differences of any
  even order, central or on one side, their step reduced until two estimates agree, with SciPy's names, arguments,
  statuses, refusals and messages (`status`, `nit` and `nfev` in `int64`). The formula's weights are the exact ones of
  its abscissae, each rounded once, where SciPy solves a Vandermonde system: at the default order of 8 the derivatives
  agree to rounding, and past it the central ones keep their digits (relative error of 1e-13 at an order of 20, where
  SciPy's, reported converged too, have 8e-6; on one side, at orders of 16 and more, SciPy's are the closer ones, by up
  to 200 times). `args` beside `preserve_shape=True` are taken for an `x` of any rank, where SciPy refuses them past
  one axis.
- **`numerical.integrate.quad`: `scipy.integrate.quad`'s adaptive quadrature**, QUADPACK in C++ (`quadrature.hpp`:
  `quadrature_finite`, `quadrature_infinite`, `quadrature_breakpoints`, `quadrature_oscillatory`,
  `quadrature_fourier`, `quadrature_algebraic`, `quadrature_cauchy`), in the steps of SciPy's C translation and so to
  its bits: values, error estimates, evaluations, statuses and `infodict` (its arrays Tensors), each `s + w · f`
  one fused multiply-add where SciPy's build contracts it (its arm64 builds). Finite and infinite bounds, break
  points, `complex_func`, and every weight: `'cos'`/`'sin'` (with `wopts`' moments, over a half-line by cycles),
  `'alg'`, `'alg-loga'`, `'alg-logb'`, `'alg-log'` and `'cauchy'`; SciPy's warnings (`IntegrationWarning`), messages
  and refusals. Three answers differ from SciPy 1.18's: a reversed interval with `complex_func=True` is negated (1.18
  returns the forward integral), a limit that is NaN makes the integral NaN (1.18 answers 0 for the second), and the zero frequency over a half-line starts at `a` (as SciPy since its #26809).
  The weights' moments call the platform's cos, sin, log and pow, as SciPy's do.
  A Fourier integral whose integrand gives NaN stops at its `limlst` cycles (SciPy 1.18 crashes past 50), and moments
  in `wopts` that do not fit their table are refused.
- **`numerical.integrate`: `scipy.integrate`'s rules over sampled functions**, with SciPy's names, arguments, refusals
  and messages: `trapezoid` (SciPy's: summed in the dtype of `y` beside a float, `x` broadcast to `y`),
  `cumulative_trapezoid`, `simpson` (Cartwright's correction of the last interval for an even number of samples),
  `cumulative_simpson` (`x`, a `dx` per line, an `initial` per line) and `romb` (its table printed with `show`).
  SciPy's steps on NumPy's arithmetic, and so SciPy's bits along a line laid contiguously, a NaN's sign aside;
  numerical sums a line of any axis by pairwise halving, where NumPy adds the lines of another axis one after the
  other.
- **`numerical.interpolate`: `scipy.interpolate`'s piecewise polynomials and cubic interpolants**, with SciPy's
  names, arguments, refusals and messages: `PPoly` (values and derivatives at points, `derivative`,
  `antiderivative`, `integrate`; extrapolation extended, refused or periodic; breakpoints rising or falling; any
  `axis`), `CubicHermiteSpline`, `CubicSpline` (not-a-knot, clamped, natural, a first or second derivative given,
  periodic), `PchipInterpolator` and `pchip_interpolate`, `Akima1DInterpolator` (`method="makima"` too). SciPy's
  bits: `PPoly`'s evaluation as its `_ppoly` (each real term one multiply-add where SciPy's build fuses it: its arm64
  wheels), the interpolants' derivatives in NumPy's order of operations, `CubicSpline`'s system by LAPACK's `gtsv`
  (SciPy's bits where its LAPACK is OpenBLAS's on x86-64, but for three points not-a-knot at both ends, its dense
  solve). In C++ `numerical::piecewise_polynomial`, `cubic_hermite_spline`, `cubic_spline`, `pchip`, `akima`. The
  points are split among the threads, each point's value its own on any number of them.

### Changed

- **The vectors of equal eigenvalues and of equal singular values stand in the order the algorithm found them** (`eigh`, `svd`), under
  every C++ library: past order 16 it was that of its `std::sort`, so that `eigh(eye(17))` was one permutation or another.
- **Dot products, norms and matrix-vector products add in one order under every compiler**: on Windows, whose compiler has no vector type, they
  ran one after the other, and a build for AVX kept vectors twice as wide. Their last bits change there, to those of the other wheels' portable kernel.
- **`take` with an array of booleans warns** (`DeprecationWarning`): over the first axis it selects where they are true, where a list of
  them, another axis and NumPy read them as the positions 1 and 0; from 2027.2.0 it does too. `a[mask]` selects, on every version.
- **A value of an interpolant no longer costs its breakpoints**: a `PPoly`, a `BSpline` and the cubic interpolants are checked and copied at
  their first call alone.
- **`splu`, `spsolve` and `sparse_lu_decomposition` are up to ten times as fast**: columns are eliminated sixteen at a time, by matrix
  products, those of nearly one pattern together, and the search of what each reaches skips what a later column tells (Eisenstat and
  Liu). The last bits of the factors change, and an element that comes to exactly zero is no longer stored. One M1 Pro, against SciPy
  1.18.1: a 300 × 300 grid 252 ms (it was 510; SciPy 268), a 25 × 25 × 25 grid 459 (1845; 1179), a random matrix of order 2000 44 (452;
  134), a complex 20 × 20 × 20 grid 251 (SciPy 806). A band of 11 diagonals or a 100 × 100 grid still takes 1.1 to 1.4 times SciPy's
  time. One right-hand side is solved in half the time it took, and `eigsh` with `sigma` on a 100 × 100 grid in 63 ms for 97.
- **`splu` and `spsolve` put a column nearly full last**, as SciPy's: a diagonal and one full column of order 20 000 take 2.4 ms for 690 on
  one M1 Pro, and `quad`'s time follows its `limit` no more.
- **`eigsh`, `eigs` and `svds` take about half the time**: the vectors kept lie in one array, orthogonalised against and turned in place, where
  each step gathered them anew. One M1 Pro, against SciPy 1.18.1, six eigenvalues of a 100 × 100 grid: `eigsh` 211 ms (it was 498; SciPy
  393), `eigs` 118 (313; 392); of a 30 × 30 one, 10.8 (25.1; 12.3) and 11.9 (25.1; 22.5). With `sigma`, `eigsh` still takes 1.1 to 1.4
  times SciPy's time, most of it in the factorisation and its solutions. The last bits change, and the first vector drawn by default.

### Fixed

- **`ldexp` rounds a subnormal result once on macOS too**, whose C library rounds it twice: 1 in 4000 of them was off by its last bit.
- **The reproducible mode reaches `ordqz(sort="iuc")` and `"ouc"`**, which took the C library's `hypot`.
- **The headers compile under GCC with `NUMERICAL_NO_NATIVE_VECTORS`.**
- **Complex sums of products keep their last bits when the C++ headers are compiled by GCC 14 or 16 at `-O3` for a processor with ARMv8.3's
  complex instructions** (`-mcpu=apple-m1`): in `y += f · x` the elements past the vectors had a product fused into its sum, so that an
  element's last bit followed its place in the row. The Python wheels and Clang's builds were not affected.
- **`fft.rfftn` with no axis to transform**, as of an array of rank 0, gives its argument back, and `irfftn` says that it needs one, as in
  NumPy 2.6: both ended in a bare `IndexError`.
- **`eigsh` with a `sigma` at an eigenvalue keeps the nearest to that `sigma`**: moved off the eigenvalue to see the others, it could take the
  farther of two at nearly one distance on either side.
- **Sparse arrays as SciPy's in small things**: a bool given twice counts once in `sum`; the sum of a complex line with an infinite part is
  not NaN in the other; `float32` times a dense bool array stays `float32`, times a `float64` number of NumPy's is `float64`; `setdiag` of
  a vector widens a `coo_array`; arrays with spare room after the last element are taken; `resize`, `prune` and `check_format` are there.
- **`solve_ivp`'s LSODA fails where the times are too coarse for its steps**: from 1e14 to 1e14 + 2 it took one step for the whole and
  reported a success, wrong by a factor of 7.
- **`minres`, `tfqmr` and `lsqr` raise no OverflowError for a matrix with elements near 1e200**; `minres` reports a matrix with an infinity
  as not converged, and `lsqr` and `lsmr` no longer call a solution what they cannot judge.
- **`load_npz` raises `ValueError` for a damaged file** whatever the damage; a few let `zlib.error` or `NotImplementedError` through.
- **A finite point of a periodic `PPoly` or cubic interpolant is never NaN**, nor is an integral over it, falling breakpoints included.
- **`quad` refuses `maxp1` under 1**; its `IntegrationWarning` is SciPy's too where that is loaded; `CubicSpline`'s `bc_type` takes NumPy's
  integers; `derivative` reports a NaN `step_direction` as failed; `eigsh` refuses `mode='cayley'` or `'buckling'` with a `sigma` of 0, and
  `make_smoothing_spline` an infinite `lam`.

## 2026.12.16 — 2026-12-26

### Changed

- **The site has a home page of its own**, a guide for those who come from NumPy, a page of timings and one on how the library works; the
  Python reference is split by subject.
- **An element read and the arithmetic of rank-0 Tensors take a third to a half of the time**, their answers the same to the bit: `t[0]` 110 ns for
  223, `a + 1.0` 119 for 186, `a ** 2` 131 for 386, `float(t[0])` 141 for 305, `a.item()` 18 for 1079, on one M1 Pro. What reads a Tensor
  element by element in Python gains by it: an integrand, an objective.

### Fixed

- **Complex products by a conjugate are right when the C++ headers are compiled by GCC 14 at `-O3` for a processor with ARMv8.3's
  complex instructions** (`-mcpu=apple-m1`, GCC's default on a Mac; Neoverse V1): GCC vectorised `y += conj(x) · f` with the conjugate of
  the wrong factor. The rows of a Hermitian matrix's product on the portable kernel (`limit_gemm_path`) came out wrong, and other loops
  of the complex eigenvalue routines and the element-wise ones were open to it. The Python wheels, built for any
  arm64 processor, and Clang's builds were not affected.

## 2026.12.15 — 2026-12-22

### Fixed

- **`mgrid` and `ogrid` place each point at ``k * step + start``, as NumPy's**, where they summed as `arange` and `linspace`
  do: the last bits differed in more than half of the grids of several slices with a fractional step, and in one of 25 of
  a complex step. A NumPy `float32` bound or step no longer makes an integer grid (`mgrid[np.float32(0):1:np.float32(.25)]`
  was four zeros), a `complex64` step counts points, and `mgrid` of a slice of negative length beside another is refused.
- **`ndindex` refuses a negative dimension** (`ValueError`, as NumPy's), where it gave no index.
- **`make uninstall` removes `numeric-al`**, the package's name, where it asked pip for `numerical`.
- **In C++, `detail::columns_times_vector` of few complex columns on x86-64 reads them `lda` apart**, where it took them
  together (no caller in the library had them apart), and an AMX product's edge tile no longer reads a result that holds
  nothing yet.
- **The messages of shapes that do not broadcast name them as NumPy's**: `(2,3) (4,) `, no space within a shape and
  one after each, for the operators (`numerical::dimension_error`'s text in C++ too) and advanced indexing;
  `broadcast_to` and `pad`'s requested shapes as NumPy's `[original->remapped]` message, and a shape of higher rank
  than the requested one refused with NumPy's `input operand has more dimensions than allowed by the axis remapping`;
  `squeeze` of an axis of another extent without its `squeeze: ` prefix.

## 2026.12.14 — 2026-12-21

### Fixed

- **A complex division takes the same bits under every C++ standard library**: LAPACK's (Smith's method, as gfortran
  compiles it), or each part over a real divisor, where `std::complex`'s division was each library's own (libc++
  scales the divisor by a power of two and rounds `(a·c + b·d) / (c² + d²)`: seven quotients in ten differed in their
  last bits from libstdc++'s). Complex solves, inverses and determinants (`solve`, `inv`, `lu`) and band, tridiagonal
  and Toeplitz systems (`solve_banded`, `solve_toeplitz`) took other bits under Clang on macOS than under GCC on
  Linux, and under GCC on arm64 others again; they now take the same, a complex tridiagonal system LAPACK's `zgtsv`
  bits. The triangular solves, `ldl` and the eigenvalue, Schur, QZ, SVD and matrix-function routines divide alike.
  Linux on x86-64 keeps its bits (libstdc++ divided by Smith's method there, short of the extremes).

- **The complex eigenvalues, Schur forms, QZ and matrix square roots take the same bits under every C++ standard
  library**: their Wilkinson shift's square roots are glibc's `csqrt` (`complex_sqrt`, which gfortran's `SQRT`
  calls), and `sinh` of a complex number in the matrix exponential's 2 × 2 blocks glibc's `csinh`, where
  `std::sqrt` and `std::sinh` were each library's own (libc++'s square root goes through the polar form: `√−4` had a
  real part of 1.2·10⁻¹⁶; seven complex square roots in ten differed from libstdc++'s). Clang and GCC on one machine
  now agree on every complex routine. GCC on Apple Silicon (`-mcpu=apple-m1`, Homebrew's default) still fuses some
  complex products into `FCMLA` under `-ffp-contract=off`, a GCC bug fixed for its next releases (PR 125431).

### Changed

- **On the AMX a product into a C that holds nothing yet (`matmul`, `a @ b`) starts its accumulators from zero**,
  each from a row of zeros of its own, where C was zeroed first and then read into them. The same bits. One M1 Pro
  core, from Python against NumPy (Accelerate): `float32` 73 × 20 by 20 × 446 10.9 → 8.3 µs (6.9), 182 × 22 by 22 × 195
  14.3 → 11.3 (8.8); `double` 55 × 67 by 67 × 846 41.8 → 30.7 (25.4), 10 × 155 by 155 × 282 9.9 → 8.8 (5.6).

- **On x86-64 (AVX2 and AVX-512) `rfft` and `irfft` of lines along the last axis transform a register of lines at
  a time**, as `fft` does, each line's points placed and its frequencies recombined as alone, where each line took its
  own complex transform. The same bits (a register holding an infinity or a NaN: each line alone). Not on arm64, where a
  line alone was faster. One AVX2 core, from Python, 512 lines, ns a line against NumPy's: `rfft` of 7 points 91 → 49
  (56), 8 49 → 37 (50), 16 74 → 45 (55), 30 120 → 71 (101), 64 141 → 111 (151); `irfft` alike (7: 91 → 51, NumPy 61).

- **`einsum` summing a NumPy array of rows apart (every other row, `a[::2]`) whole (`"ij->"`) reads it in place**,
  where it was first copied (and past 65 536 elements converted whole): the sum's tree taken over the rows in turn,
  each block of it within a row read where it lies, one reaching a row's end gathered first. The same bits. One AVX2
  core, every other row of doubles: 509 × 435 116 → 63 µs (NumPy 51), 200 × 300 40.5 → 18.5, 1000 × 64 47.5 → 27.5;
  eight threads 509 × 435 59 → 26 (NumPy 45).

- **On x86-64 (AVX2 and AVX-512) a real column-major matrix times a vector (a Fortran-order NumPy array, `a.T @ x`)
  keeps each partial sum in a register over its columns**, sixteen rows (thirty-two of `float`) at a time, where a
  column at a time loaded and stored every row's partial sums at each. The same bits. One AVX2 core, from Python:
  `double` 200 × 274 16.5 → 11.4 µs (NumPy 8.3), 500 × 500 78 → 56 (NumPy 34), 131 × 67 4.2 → 2.8 (NumPy 2.1).

## 2026.12.13 — 2026-12-19

### Changed

- **`einsum` summing a NumPy array of rows apart (every other row, `a[::2]`) along one axis (`"ij->i"`, `"ij->j"`)
  reads it in place**, the rows' distance passed to the sum, where it was first copied (and past 65 536 elements
  converted whole). The same bits. M1 Pro, 409 × 142 doubles, every other row: `"ij->j"` 41.9 → 13.1 µs (NumPy 20.1),
  `"ij->i"` 48.6 → 17.2.

- **A transform of short lines along an axis whose lines lie apart (`fft`, `rfft`, `irfft` along a first axis of many
  columns) takes the lines by blocks of neighbours**, each row of a block read and written as its neighbours lie,
  where it gathered and scattered one line at a time. The same bits. M1 Pro, one core: 148 lines of one point 4.7 →
  1.9 µs, 490 of two 16.8 → 5.7, 330 of three 13.3 → 6.1, 512 of 128 352 → 188; long lines unchanged.

- **A product by an operand given transposed (a Fortran-order NumPy array, `A @ B.T`) that runs by rows copies it
  row-major by tiles, on the threads**, where it was copied by pieces on one thread. The same bits. x86-64 (AVX2,
  eight threads): 30 × 145 by 145 × 668 with B transposed 231 → 70 µs, 100 × 300 by 300 × 50 45 → 28, 8 × 3 by
  3 × 546 3.5 → 1.7; the products the tiles run unchanged.

- **On the x86-64 AVX paths, a complex column-major matrix of fewer than eight columns times a vector (a
  Fortran-order NumPy array `a.T @ x`) runs on its copy's rows**, where it read each row's few elements a column
  apart. The same bits. One AVX2 core, from Python: complex128 243 × 5 5.6 → 3.7 µs, 831 × 6 14.9 → 10.9.

## 2026.12.12 — 2026-12-18

### Changed

- **Complex factorisations count a complex multiply-add as four real ones when they share their work among
  threads**: LU (its inverse's and solve's slices too), Cholesky, QR and the pencil's reduction weighed a complex
  multiply-add as one real one, and so kept to fewer threads than the work paid for; pivoted QR's per-column bands as
  well, its updates of the trailing columns left as they were (weighed so, more threads took them than they paid
  for). The same bits: each result hashed alike before and after, on one thread and several. `complex128`, four AVX2
  cores, order 158: `lu` and `solve` 740 → 658 µs, `inv` 1023 → 955, `cholesky` 955 → 880, `qr` 2445 → 2255; order
  300: `lu` 2440 → 2270, `inv` 3750 → 3480, pivoted QR 16.9 → 14.8 ms. Four arm64 cores, order 158: `lu` 558 → 485,
  `inv` 798 → 727, `qr` 1440 → 1205; pivoted QR of order 300 9.3 → 8.6 ms; Cholesky, `eigh(a, b)` and the SVD
  unchanged.

- **Pivoted QR's steps past its blocks update the columns right of the pivot on the threads**: those steps (all of
  them under 128 rows or columns, as LAPACK's `geqp3`) took each column's product with the reflector, update and norm
  on one thread; now one band of columns for each thread the work pays for, each column's the same whatever its band
  (the same bits on one thread as on all: a test, wide, tall and square, real and complex). Four AVX2 cores,
  `complex128`: 75 × 615 5.32 → 3.53 ms, 615 × 75 4.06 → 3.33; from Python 5.45 → 3.64 ms and 4.31 → 3.46. Eight arm64
  cores: 75 × 615 2.22 → 2.02 ms, 615 × 75 2.50 → 2.39. Real ones the same or faster (one thread, the products of a
  step in one call as before).

- **A NumPy matrix in Fortran order (a transpose, `np.asfortranarray`) costs `cholesky`, `solve`, `det`, `slogdet`,
  `inv`, `expm` and `qr` no more than one in C order**: it was copied into C order by a Tensor, then again into the
  matrix the factorisation takes (past 65536 elements through the converting path); now it is read where it lies and
  transposed into that one copy. And on arm64 the transposition goes by `4 × 4` blocks in the vector registers,
  where a tile's column was read across its rows one element at a time (doubles, order 1000: 185 → 96 µs; order
  2000 985 → 672; clang and GCC alike), as QR, the SVD and the banded solvers transpose too. The same bits: the
  Tensor's answers, C order and Fortran order, small and past 65536 elements, in the tests. Four AVX2 cores, order
  470, Fortran order against C order: `cholesky` +361 → +16 µs, `inv` +489 → +51, `det` +210 → +17; order 213
  +53…+64 → +1…+7. M1 Pro, order 213: `cholesky` +17 → +5, `det` +23 → +6.

- **On arm64 under Clang, a real product of 9 to 15 columns runs by rows on the threads where they pay for three or
  more**: narrower than the AMX's tile, the packed product shared out little of its work. The same bits (both round
  each term as the tile does). M1 Pro, eight threads: 200 × 526 by 526 × 10 35 → 15 µs, 776 × 1148 by 1148 × 10
  278 → 113, 472 × 690 by 690 × 14 89 → 43; on 270 drawn products of 9 to 15 columns, those it moves 0.85 times as
  long on the AMX path, 0.75 on NEON's, none longer; one thread unchanged.

- **On the AMX path, a `double` product within one AMX tile (fewer than 32 rows and 16 columns) runs on the AMX
  where it takes the NEON tile five slivers of 4 × 12 or more, 128 deep or more**: the AMX computes its whole tile at
  each step, the NEON tile sliver after sliver. The same bits. M1 Pro, one core: 20 × 526 by 526 × 13 18.7 → 8.7 µs,
  20 × 526 by 526 × 10 10.4 → 8.4, 23 × 215 by 215 × 12 6.1 → 3.4; on three draws of 300 products within one tile,
  those it moves 0.73 to 0.79 times as long, none longer than the timer's noise.

- **`einsum` permuting a NumPy array's axes (`"ij->ji"`, `"ijk->kij"`) copies the elements as they lie and returns a
  view in the output's order**, as it already did for a Tensor: the copy in the output's order is made only when an
  operation needs it. M1 Pro, 310 × 260 doubles: every other row 32.8 → 13.9 µs, contiguous 32.9 → 11.6; followed by
  a sum over either axis 50 → 30 µs.

- **On the AMX path, a `double` product shallower than 64 whose columns are no multiple of eight leaves its last
  `n % 8` columns to the rows' product**: each AMX tile the last column cut went through a copy the core wrote and the
  AMX read, a wait a shallow tile did not hide. The same bits. M1 Pro, one core: 261 × 26 by 26 × 49 23.0 → 10.0 µs,
  × 33 21.2 → 7.4, 171 × 9 by 9 × 346 30.7 → 24.9; on two draws of 300 such products, those it moves 0.85 to 0.88
  times as long, none longer than the timer's noise.

### Fixed

- **Built as C++23 or later with libc++ (Apple clang among them), the containers no longer corrupt the heap**: the
  buffers' allocator derived from `std::allocator`, whose C++23 `allocate_at_least` libc++'s `std::vector` calls where
  an allocator has one; a buffer of 128 KiB or more then took `std::allocator`'s storage and was freed as a kept block,
  from a header that was not there (`malloc: pointer being freed was not allocated` from an LU of order 158). The
  allocator no longer derives from it, and `make test-cxx23`, in the push tier, runs the suite built as C++23: Apple
  clang 16's ran aborted on the first buffer freed, and passes in full with the allocator so built. C++20 builds, the
  Python wheels among them, were not affected.

## 2026.12.11 — 2026-12-17

### Changed

- **A product of depth 1 and up to 16 columns runs by blocks of rows on the x86-64 units**: each row of `C += a bᵀ`
  was a call of its own, which also cleared the vector registers' upper halves; now the rows run in one call, each
  element the same fused multiply-add (the same bits: products of depth 1 hashed alike under GCC 14 and clang, on one
  thread and four, and the QR's). One AVX2 core, 10000 rows: one column 77 → 7 µs, four 86 → 28, sixteen 108 → 91;
  from 17 columns, as before.
- **A complex product by a B of up to eight columns (four apart) runs in place on the x86-64 units**: the complex
  tiles computed four columns at a time whatever B's, after packing A and B; now each element's four chains of fused
  multiply-adds run in the lanes of one register, A and B read where they lie, three columns of C at a time (the same
  bits: the products against the packed tiles' in a test, and complex QR, pivoted QR, SVD, `pinv`, `eigh`, `cholesky`
  and `solve` hashed alike against 2026.12.9). One AVX2 core, `complex128`: 290 × 290 by 290 × 5 225 → 110 µs, 539 × 68
  by 68 × 6 100 → 57, 1000 × 1000 by 1000 × 5 3.94 → 2.54 ms; from Python, `@` of 290 × 290 by 290 × 5 250 → 102 µs,
  of 430 × 607 by 607 × 6 271 → 187, a QR of 290 × 5 53 → 43, of 1000 × 5 160 → 127, a pivoted one of 290 × 5 60 → 49.

## 2026.12.10 — 2026-12-17

### Added

- **`promote_types`, `common_type`, `asarray_chkfinite`, `iterable`, `mask_indices`, `ndindex`, `ndenumerate`,
  `apply_over_axes`, `piecewise`, `mgrid`, `ogrid`, `binary_repr`, `base_repr` and `euler_gamma`**, as NumPy's: the
  dtypes `numpy.promote_types` and `numpy.common_type` give (as names, as `result_type`'s), `piecewise`'s functions
  called on the elements their condition holds for alone and its result of `x`'s dtype, the grids' complex step a
  count of points, two's complement in `binary_repr` where a width is given. Tested against NumPy 2.5 to the bit,
  with its errors.

### Changed

- **One or two Tensors of one dtype reach the linear-algebra solvers without the operand steps**: `inv`, `det`,
  `solve`, `solve_triangular`, `expm`, `eigvals`, `lstsq` and the other functions on Tensors read, widened and
  promoted their operands in Python on every call, when Tensors of one float or complex dtype need none of it. They
  now go straight to the solver; int64 operands, two dtypes and array-likes take the steps as before. The same
  results. M1 Pro, 3×3 operands: `inv` 1.46 → 0.96 µs, `solve` 1.67 → 0.96, `solve_triangular` 1.62 → 0.87,
  `expm` of a 1×1 Tensor 1.17 → 0.62 (SciPy's 0.71).
- **The QR of a tall matrix of one or a few columns forms its `Q` without the per-row and per-call costs**: a column
  times a number in the matrix product took each row through the loop of unknown width (now by blocks of rows, each
  element its one term as before); a block of one reflector computed a Gram product its `T` never reads, and copied
  `V` row by row through a loop of one column; the x86-64 units' reflector updates allocated their three workspaces
  anew on each call, which glibc mapped and faulted in page by page (now buffers, whose pages are kept); a transpose
  of a row or a column went through the tiles. The same bits: `Q`, `R`, `qr_r` and `solve` of real and complex
  matrices of 18 shapes (1 to 4000 rows, 1 to 100 columns, reduced and complete) hashed alike under clang and GCC 14
  on arm64 and x86-64 (AVX2), on one thread and several, and on the portable path. One thread, M1 Pro under clang:
  10000×1 110 → 40 µs, 100000×1 1159 → 427, 10000×4 258 → 248 (GCC 14: 10000×1 108 → 62); x86-64 AVX2 under GCC 14:
  10000×1 206 → 86, 100000×1 2350 → 1060, 10000×4 750 → 571. Orders of 64 to 512 columns unchanged.
- **A complex QR rotates `R`'s rows and `Q`'s columns, and scales each reflector, by products in line**: under libc++
  each `*=` of a complex number was a call to its operator, on every element of `Q`. Now its own statements in line
  (`operator_times`, the operator's rounding), the same bits (complex `Q`, `R` and `qr_r` hashed alike under clang and
  GCC 14). M1 Pro, one thread: complex128 1000×4 82 → 63 µs, 10000×1 151 → 143; square orders unchanged.

## 2026.12.9 — 2026-12-16

### Added

- **`poly`**, as `numpy.poly`: the monic polynomial of given roots, or a square matrix's characteristic polynomial
  (its `eigvals`), by NumPy's steps (`convolve` with `[1, -root]` in turn): NumPy's bits for real roots, the last bits
  of `correlate` for complex ones; real where the roots come in conjugate pairs, float32 and complex64 kept.
  `numpy.poly` of a Tensor is not handed to NumericAL, as `numpy.roots`; `numerical.poly(t)` is its call.

### Fixed

- **The decompositions' results are named as NumPy 2's, and the unique results pickle**: `eig`, `eigh`, `svd`, `qr`
  and `slogdet` gave plain tuples where `numpy.linalg`'s (and the array API's) are named (`EigResult`, `EighResult`,
  `SVDResult`, `QRResult`, `SlogdetResult`), so `numerical.linalg.eigh(a).eigenvalues` raised `AttributeError`; they
  are now those named tuples, unpacked as before. SciPy's other shapes (`eig` with `left`, `qr` with `pivoting`) stay
  plain tuples. `unique_counts`, `unique_inverse` and `unique_all`'s named tuples raised `PicklingError`; theirs and
  the new ones pickle, and no name joins the root that NumPy's has not.

## 2026.12.8 — 2026-12-15

### Changed

- **The blocked bidiagonalisation takes several rows' products together and keeps its workspaces**: from order 128,
  each step's products with the reflectors (the trailing rows' with the right one, the panel's earlier reflectors'
  and moved vectors' with each new one) took one row at a time; real ones now take up to sixteen together
  (`row_dots`, each the row's `dot_product` to the bit, the loads of the reflector shared). The step's six workspaces
  are allocated once for the reduction, each written in full before it is read, where every step allocated and zeroed
  them. The same bits: singular values and SVD of 24 random real and complex matrices of orders 128 to 327 hashed
  alike on arm64 under clang, GCC 14 and the portable path, and on x86-64 under GCC 14, clang and the portable path.
  One thread, measured in turn with the previous: M1 Pro, real `svdvals` of order 128 950 → 834 µs, 256 5.20 → 4.62
  ms (the reduction of order 128 630 → 512 µs, Accelerate's `dgebrd` 467), complex 1.90 → 1.83 ms at 128; AVX2 core,
  real 128 1.35 → 0.95 ms, 200 3.52 → 2.57 ms, 256 6.68 → 5.4 ms.

### Fixed

- **2026.12.7's part-by-part scaling of complex matrices did not keep every bit under libc++**: libc++ (the macOS
  wheels, clang) divided by the scale made complex through the product of each part with its zero imaginary part,
  which turns a negative zero part positive; dividing each part keeps its sign, as libstdc++'s division already did.
  So under libc++, complex `eigvalsh`, `svdvals` and `svd` may differ from 2026.12.6 in the sign of a zero; every
  other bit is as before (12 kinds of matrices, scaled to 2^±1000, graded, rank-deficient, subnormal, of orders 1
  to 200, hashed against 2026.12.6 under clang, GCC 14 and the portable path on arm64, GCC and clang on x86-64).

## 2026.12.7 — 2026-12-14

### Changed

- **The complex conjugate dot product takes AVX2 registers on x86-64**: `conjugate_dot_product` of complex double (the
  QR's and pivoted QR's reflections, the Hermitian reduction's corrections) ran on the baseline build's SSE2 vectors;
  on AVX2 and AVX-512 processors it now holds two of their lanes to a register, the same products and sums in the
  same order, so the same bits (6000 dot products against the template, and complex QR and pivoted QR of 60
  matrices hashed alike under GCC and clang). AVX2 core, one thread: complex QR of 140 × 43 393 → 376 µs, 593 × 64
  2.63 → 2.54 ms, complex `eigvalsh` of order 64 318 → 306 µs.
- **A real reflection from the right takes sixteen rows' products together**: the unblocked bidiagonalisation's right
  reflections took each row's product with the reflector alone; sixteen rows now take theirs together (`row_dots`,
  each the row's `dot_product` to the bit, the loads of the reflector shared), each row's update as before: the same
  bits (the hashes above). M1 Pro, one thread, measured in turn with the previous: order 64 69 → 65 µs, 128 (the
  unblocked path) 484 → 430 µs.
- **A real Householder reflection from the left sums its row of weights in registers**: `reflect_rows` (the unblocked
  QR's and bidiagonalisation's left reflections) added each row's term to the weights through memory, one row after
  another; a real one now sums them as the fused row updates do, through `subtract_products` over the negated
  reflector, the same fused multiply-adds in the same order, so the same bits (SVD, singular values and QR of 150
  random matrices hashed alike on arm64 under clang, GCC 14 and the portable path, and on x86-64 AVX2 and portable).
  M1 Pro, one thread, the unblocked bidiagonalisation measured in turn with the previous: order 32 15.1 → 13.3 µs, 64
  78 → 70 µs (Accelerate's `dgebrd` 55), 96 247 → 215 µs.
- **The dqds transform keeps the test of a zero shift off its chain of quotients**: one loop for a zero shift and
  one for any other, as LAPACK's `dlasq5` has them, where every step tested the shift on the chain of `d`s it carries
  from step to step; the same operations, so the same bits (3000 bidiagonals, graded, tiny, split and with zero
  entries among them, hashed alike under clang and GCC 14). On an M1 Pro, the singular values of a random matrix's
  bidiagonal: order 128 335 → 277 µs (Accelerate's `dlasq1` 239), 256 1.40 → 0.99 ms (0.84); `svdvals` of order 64
  182 → 160 µs, 128 one thread 840 → 785 µs.
- **The complex `eigvalsh`, `svdvals` and `svd` scale their matrix part by part**: each entry was divided by the power
  of two of the largest magnitude made complex, the C library's scaled division for every element (a twelfth of a
  complex `eigvalsh` of order 64); each part is now divided by it, the same quotients (hashed alike on 120 matrices
  scaled from 2^-300 to 2^300, signed zeros among them). On an M1 Pro, complex order 64: `eigvalsh` 277 → 215 µs
  (`scipy.linalg.eigvalsh`'s 248), `eigh(a, b, eigvals_only=True)` 393 → 328 µs (316).

## 2026.12.6 — 2026-12-12

### Changed

- **`funm` is about twice as fast where eigenvalues gather, its last bits changed**: `exp` of a matrix near the
  identity (eigenvalues within about 1 of 1, one cluster) of order 256, 92 → 45 ms from Python on an M1 Pro
  (`scipy.linalg.funm`'s, Parlett's recurrence alone, 36), float32 of order 142 24 → 11.8 ms (8.8); in C++ on an AVX2
  core, order 256 376 → 227 ms. Each point of Cauchy's integral took its resolvent `(zI − T)⁻¹` by a triangular solve
  against the identity, the whole square; it now takes it by back substitution down each column, the triangle alone,
  32 points at a time, their real and imaginary parts apart, through the fused row updates of the decompositions (one
  thread, 64 points at order 256: 146 → 53 ms on the M1, 267 → 80 ms on the AVX2 core). The terms are added in the
  points' order as before: the same bits on any number of threads. Of 126 matrices of orders 2 to 160 (eigenvalues
  close, apart, and spread), the error against `expm` is 0.83 to 1.03 times the previous one, the worst unchanged at
  8.2e-14.

- **Complex row updates fuse on arm64 as on x86-64**: `subtract_products` and `subtract_product` of complex double
  (the triangular solves' rows, the LU's and Cholesky's updates) took the generic complex product on arm64, the C
  library's with its NaN recovery, 17 times the real products' time; they now take a NEON kernel, each part of each
  term two fused multiply-adds in the AVX2 and AVX-512 kernels' order, so arm64 gives their bits (hashed alike on
  clang and GCC, arm64 and x86-64). Last bits of complex results change on arm64. On an M1 Pro, complex double,
  from Python: `solve_triangular` of order 64 113 → 35 µs (`scipy.linalg.solve_triangular`'s 130), `solve` 233 →
  124 µs (347), `inv` 217 → 111 µs (201), `lu_factor` 82 → 59 µs (85), 256: `solve` 3.1 → 2.2 ms, `inv` 2.7 → 1.8 ms.
- **A triangular solve divides by a real diagonal entry part by part**: the rows of a complex triangle whose
  diagonal entry is real (a Cholesky factor's, a QR's `R`) are each part divided by it, one rounding each, as the
  Cholesky solves divide, where the complex division called the C library's scaled one for every element (several
  roundings, other bits under another library). Last bits change there. With the fused rows above, the generalized
  `eigh(a, b)` of complex order 64 548 → 393 µs (eigenvalues alone), 886 → 662 µs with the vectors (SciPy's 808).
- **`sqrtm` of a real matrix with a real eigenvalue below 0 computes its Schur form once**: the real root was tried
  on the real Schur form, refused by an exception, and the complex root then factored the matrix again; the complex
  root now goes on from the same form (or eigensystem), without the exception, the bits the same (665 answers and
  errors hashed alike). On an M1 Pro, a standard normal matrix: 2 × 2 9.2 → 2.1 µs (`scipy.linalg.sqrtm`'s 3.3),
  32 × 32 273 → 153 µs (190), 128 × 128 8.5 → 4.8 ms (9.2).
- **`t[:, index]` with an integer array or list past whole axes is gathered in C**, as `t[index]` already was: the
  key went through the general advanced-indexing path, about 13 µs of Python on a small tensor (bounds checked by
  several tensor operations). On an M1 Pro `eye(8)[:, rows]` 13.1 → 1.2 µs, `m[:, [1, 5]]` of a 100 × 50 1.3 µs;
  `lu` (whose `P` is gathered so) of 8 × 8 16.7 → 4.9 µs (`scipy.linalg.lu`'s 7.1), 64 × 64 38.9 µs (SciPy's
  46.1). The answers and the errors are NumPy's (1760 keys compared, a mask, an integer or a slice there as before).
- **`qr` of a NumPy matrix skips the conversion's Python steps**, in every mode and with `pivoting`, about 2 to 3 µs a
  call: the matrix (float64, complex128, float32 or complex64, any strides) is copied into the Tensor of its dtype and
  given to the same native call, the factors the same to the bit (672 drawn cases). 290 × 1 float64, one thread: on
  an M1 Pro `qr(a, pivoting=True)` 6.95 → 4.78 µs, `qr(a)` 6.68 → 4.58, `mode="r"` 3.63 → 1.57; on an AVX2 core
  9.7 → 6.4 µs (`scipy.linalg.qr(a, pivoting=True, mode="economic")` 6.8) and 8.4 → 5.5 (SciPy's 6.4).
- **`solve`, `inv`, `expm`, `cholesky`, `det` and `slogdet` of a float32 or complex64 NumPy array skip the
  conversion's Python steps**, about 1.2 to 1.6 µs a call: the array is copied into the Tensor of its dtype and given
  to the same native call the conversion made, the answers and errors the same to the bit (420 drawn cases, 774 for
  `det` and `slogdet`). On an M1 Pro, `expm` of a 1 × 1 float32 2.5 → 0.92 µs (`scipy.linalg.expm`'s 0.75), `inv` of
  8 × 8 complex64 5.0 → 3.4 µs, `det` of 2 × 2 float32 2.0 → 0.77 µs.

## 2026.12.5 — 2026-12-11

### Fixed

- **`eig` and `eigvals` keep a matrix's small eigenvalues where its entries span many orders of magnitude**: of a
  3 × 3 with entries from 1e-26 to 3e14, the eigenvalue 5.28e-25 came out 0, where NumPy's (LAPACK's `dgeev`) is
  exact, and the eigenvectors lost digits with it. A 2 × 2 block of the Schur form is told to have real eigenvalues
  apart, or nearly equal ones, by a quantity of the block's own size against the roundoff, as LAPACK's `dlanv2` does:
  a block of tiny entries (1.2e-19 beside 1.5e-39), which eig's scaling to the largest entry brings about, was taken
  for nearly equal and its smaller eigenvalue lost. The test is now relative to the block, the same at any scale.
  Of 900 drawn matrices scaled to 1e±20, those where NumPy's eigenvectors are exact to 1e-10 and ours off by more
  than 1e-8 in some component went from 23 to 3.

- **`solve_continuous_are` reaches the rounding on badly scaled equations, and no longer returns a solution that does
  not stabilise**: of 3000 drawn equations of orders 2 to 6 with a graded `A` (up to 1e9) and `B`, `Q`, `R` scaled
  from 1e-8 to 1e10, 133 were answered at more than 1e-12 of their terms, the worst at 0.54 (SciPy's at up to 0.5 on
  the same); now the worst is at 9.4e-16. Newton's refinement after the Schur method took one step, which a graded
  equation's Schur answer may need several of; it now steps until the residual, relative to the equation's terms,
  reaches the rounding or stops falling. Each step's closed loop is checked stable by the Schur form the step already
  computes: from an answer that does not stabilise, Newton converges to another solution of the equation, and such an
  answer is now refused (`LinAlgError`), as SciPy refuses it, where it was returned at 0.17 of its terms. The step
  solves its Lyapunov equation from one Schur form where it computed two; the time is unchanged at orders 8 to 200.

### Changed

- **`qr(a, pivoting=True)` is faster, with the same answers to the bit**: of 512 × 512, 16.8 → 12.0 ms on an M1 Pro
  (SciPy's, through Accelerate, 12.0), 20.9 → 17.3 ms on an AVX2 core (SciPy's, through OpenBLAS, 19.9); 128 × 128
  449 → 372 µs and 844 → 778 µs. Each step takes the reflector's products with the columns four at a time, sharing
  each load, and the pivot row's and the block's sums over every column at once, where each was a chain of
  dependent additions; the matrix goes to columns, and `Q` takes `R`'s phases, without reading across the rows.

- **`expm` is faster, with the same answers to the bit**: of order 64, 176 → 104 µs on an M1 Pro (SciPy's 103), 303 →
  150 µs on an AVX2 core (SciPy's 247); of 256, 3.48 → 2.30 ms (SciPy's 2.93) and 6.0 → 5.3 ms (4.4); of 16, 12.8 →
  6.9 µs. The norms that choose the squarings keep their sums in registers and go on from the rows already formed
  between the degrees tried, the Padé approximant's sums take one pass over the matrix, and the scaling no longer
  calls `ldexp` for each entry (`expm_frechet`'s neither). Of 512, 12.5 → 10.8 ms on an M1 Pro (SciPy's 9.7) and
  26.9 → 24.1 ms on an AVX2 core; of 256 on the M1, 2.30 → 2.12 ms: the norms of the powers (`logm`'s and
  `expm_multiply`'s too) sum each column's moduli without writing a matrix of them, and the approximant's sums and
  scaling make fewer passes over the matrices, split across the threads.

- **`expm` of order 400 or more estimates the norms of `A⁸` and `A¹⁰`, as SciPy's**, by products with vectors (LAPACK's
  `dlacn2` method), where it formed `A⁸` and `A⁴ A⁶` to take their norms exactly: two products of matrices fewer,
  `A⁸` still formed where the degree 9 is chosen, which reads it. On an M1 Pro, of 512 10.7 → 10.4 ms, 768 35.4 →
  33.7 ms; of 512 at 30 times the scale, where `A¹⁰`'s norm is asked too, 14.6 → 14.2 ms, 768 47.2 → 44.0 ms. The
  norms only choose the degree and the squarings, and on 720 drawn matrices (orders 64 and 400, normal, far from
  normal, graded, nearly Jordan, positive, sparse) the estimates chose as the exact norms did for all but one, a
  matrix far from normal given one squaring fewer: elsewhere the answers are the same to the bit.

- **`solve_banded` and `solveh_banded` are faster on wide bands, their last bits changed**: from Python on an M1 Pro,
  668 × 668 with 30 diagonals each side, `solve_banded` float64 315 → 199 µs (SciPy's 196), complex128 1.30 → 0.83 ms
  (SciPy's 0.59); `solveh_banded` float64 254 → 136 µs (SciPy's 123), complex128 873 → 444 µs (SciPy's 243); 8
  diagonals, `solve_banded` float64 62 → 39 µs. On an AVX2 core (GCC 13, from C++), 30 diagonals, `solve_banded`
  570 → 231 µs and 1.77 → 0.63 ms complex, `solveh_banded` 391 → 177 µs and 1.06 → 0.43 ms. The band's LU and Cholesky factorisations now take the dense ones'
  arithmetic: the update of each column by the pivot's row is the decompositions' row update, fused into one
  multiply-add on the NEON, AVX2 and AVX-512 paths (eight columns a call where the band is that wide), a complex
  multiplier is the product by the pivot's reciprocal, as LAPACK's `zgbtf2`, and a complex entry over a Cholesky
  diagonal is each part over it, where each was the C library's complex division. One right-hand side is solved down
  the factors' columns, each term a multiply-add as before, in one call where each term was one. On 800 drawn systems
  (orders 2 to 300, up to 11 diagonals each side) the worst residual is unchanged, 0.32 and 0.39 of the unit roundoff,
  and 0.42 → 0.35 for the complex Cholesky.

- **`solve_toeplitz` is about twice as fast**: of order 500, 386 → 224 µs on an M1 Pro (SciPy's 552) and 462 → 228 µs
  on an AVX2 core (SciPy's 424); three right-hand sides 1.40 → 0.33 ms; complex 1.27 → 0.96 ms and 1.99 → 0.97 ms.
  Each sum of Levinson's step is a vectorised dot product of contiguous vectors, and each right-hand side's solution
  is computed down a column of its own. The sums' order changes the last bits: of 600 drawn systems, the median
  residual 10^-15.25 before and 10^-15.31 now, none worse by ten times.

- **`ldl` of a complex matrix is about twice as fast from order 200**: complex128 Hermitian on an M1 Pro, of order 300
  6.26 → 2.99 ms (SciPy's 3.25), 500 20.0 → 9.0 ms (11.2), 1000 85.9 → 43.0 ms (53.2). Its products are computed in
  line, where each was a call, and it goes by panels from order 128, where it did from 384. Between 128 and 383 the
  last bits change: of 120 drawn matrices, the residual's mean 10^-13.55 before and 10^-13.56 now.

- **Buffers of 128 KiB to 1 MiB keep their memory for the next call**: eight such blocks are kept when freed, at most
  8 MiB, where the system allocator handed fresh pages back each time, every one faulted in and zeroed again. On an
  AVX2 core (glibc), one thread: `inv` of order 256 21 % faster, `qr` of 128 to 350 12–16 %, `eigh` and `svd` from
  180 5–8 %; `ldl` of a complex matrix of order 200 2.20 → 1.61 ms. Unchanged on macOS.

- **`expm` of a small NumPy array is faster, and of order 1 is `exp` of its entry, as SciPy's**: on an M1 Pro, 1 × 1
  2.27 → 0.46 µs (SciPy's 0.58), 2 × 2 3.4 → 1.2 µs, 4 × 4 3.5 → 1.6 µs. A float64 or complex128 array is read where
  it lies, as `det` and `inv` read it; a 1 × 1 matrix's exponential was the Padé approximant's, up to 4.5 ulp from
  `exp`, and is now `exp` of the entry (larger matrices' answers are the same to the bit).

- **Thin complex QR is faster, and `qr(a, pivoting=True)` breaks exact ties as SciPy does**: on an AVX2 core, complex
  1000 × 4 124 → 75 µs, with pivoting 235 → 83 µs; 200 × 20 with pivoting 310 → 156 µs; real 1000 × 4 with pivoting
  43 → 33 µs; on an M1 Pro, complex 1000 × 4 77 → 52 µs, 1000 × 8 179 → 153 µs, where the complex products by a few
  columns now take several rows at a time (the same answers to the bit). A reflector no longer takes each entry's
  modulus to find tiny entries (the same answers to the bit), and
  the pivots' column norms are plain sums of squares where those neither overflow nor underflow, as LAPACK's: two
  columns of exactly equal norms, `(51, 60, 32)` and `(0, 0, 85)`, now pivot on the first, as SciPy does, where the
  first was rounded to 84.99999999999999.

## 2026.12.4 — 2026-12-09

### Fixed

- **`svd` and `lstsq` no longer fail on a matrix whose entries span the doubles**: a 12 × 12 of entries from 1e-240
  to 1e263 raised "the bidiagonal QR iteration did not converge" (`LinAlgError`), where NumPy answers. A rotation of
  two entries that had both underflowed to zero divided by their zero length, and the NaNs ran the iteration out of
  steps; it is now the identity, as LAPACK's `dlartg` makes it. The singular values agree with LAPACK's `dbdsqr`, and
  `lstsq`'s backward error there is 1.1e-19 (NumPy's 3.2e-19). Any other matrix gets the same bits.
- **`eig(a, b)`'s eigenvectors are right for a pencil whose entries span the doubles**: of a 2 × 2 with entries from
  1e-192 to 1e226, the second eigenvector came out NaN, where SciPy answers; drawn pencils scaled to 1e±150 gave a
  vector not finite one time in five. Each entry `β B − α A` passed the doubles; `(α, β)` is now scaled by a power of
  2 first, as LAPACK's `ztgevc` scales it, up as well as down, and the vectors are SciPy's to their last digits. Below
  the doubles, the same products came out zero: an infinite eigenvalue's vector beside a `B` of entries near 1e-184
  was the unit vector of its place, 2.8e-5 off `B`'s kernel. A pencil whose products stayed in range gets the same
  bits. A singular pencil (`α` and `β` both negligible) is now one beside `‖S‖` and `‖T‖`, as `ztgevc` reads its
  pencil scaled near 1, not below the smallest normal number outright: of `S = [[1, 1], [0, 0]]` beside
  `T = diag(1e-300, 1e-310)`, the eigenvalue 0's vector was `(0, 1)` where SciPy's is `(−1, 1)/√2`.
- **`solve_continuous_are` answers where its fast path refused**: with `R` well-conditioned, the Hamiltonian's Schur
  form is tried first, and its refusal ("eigenvalues too close to the imaginary axis", "failed to find a finite
  solution") was final, where the extended pencil (SciPy's algorithm) answers: a 2 × 2 with `B` of 9e6, `R` of 3e2
  and `Q` of 3e7 raised, now answered at 3e-17 of its terms (SciPy's 2e-16). The pencil decides now; where its basis
  fails its test in turn, the Hamiltonian's answer if within 64 m ε of its terms counted with `X`'s rounding; and a
  real equation that both real Schur forms refuse is tried again in complex arithmetic (a 3 × 3 so answered at 3e-14
  of its terms, SciPy's 1e-13). Of 3204 drawn equations with `B`, `Q` and `R` each scaled by 10⁻⁸ to 10¹⁰, 189 were refused where
  SciPy answered within 50 n ε, now 2, each with a closed loop spanning more than 1/(n ε), where reference LAPACK's
  `dgges` refuses such a pencil too. An equation answered before gets the same bits.

### Changed

- **`add`, `subtract`, `multiply`, `divide` and the six comparison functions are functions in C**: of Tensors, Python
  floats and ints, and NumPy arrays, they compute without the Python function's frames; any other operand (a list, an
  `ndarray` subclass, a NumPy scalar) goes to the Python function as before. Of 9 × 9 float64 operands (M1 Pro):
  `add(t, t)` 378 → 229 ns (the operator's 225), `multiply(t, 2.0)` 441 → 273, `less(t, t)` 483 → 194,
  `equal(t, 1)` 736 → 302, `add(a, t)` of a NumPy array and a Tensor 536 → 356, `less(a, t)` 449 → 319. A list
  operand pays the detour, 1.48 → 1.51 µs. The same answers and errors.

### Development

- **The SciPy fuzzer measures the continuous Riccati equation by what `X`'s rounding moves**: its quadratic term
  counted as `2 ‖X‖ ‖B R⁻¹ Bᴴ X‖`, not `‖X B‖² / ‖R‖`, which collapses where `X B` cancels (two answers a few
  hundred units in the last place apart measured 0.23 and 0.003, the arithmetic of the two methods); the old measure
  also took SciPy's good answers for bad ones and so hid the refusals above. A refusal of an equation whose closed
  loop spans more than 1/(n ε) is counted apart. `expm_frechet` is measured relative to `max(1, ‖A‖)`, the
  exponential's condition (a 1 × 1 of 3.9: ours and SciPy's 6.6e-15 and 6.2e-15 from the exact `e^a e`, the block
  reference SciPy's own bits). The scaled fuzzer counts a pencil's pair whose `α` and `β` are both negligible beside
  `‖A‖` and `‖B‖` as singular, as `ztgevc` does.

## 2026.12.3 — 2026-12-04

### Changed

- **A NumPy array is read through its buffer**: the functions that read an array where it lies (`+ - * /`, the
  comparisons, `matmul`, `einsum`, the reductions, the element functions, the transforms, `vector_norm`) take a
  `numpy.ndarray`'s elements by the buffer protocol, which Python 3.11's limited API opened, rather than its
  `__array_struct__` capsule: 39 ns an operand where the capsule, its attribute lookup and the structure NumPy
  allocates for it took 74 (M1 Pro, NumPy 2.4). `add` of two 9 × 9 float64 arrays 656 → 585 ns with a lighter check
  of their types (NumPy 285). A subclass (a matrix, a masked array) is read through `__array_struct__` as before. The
  same bits.
- **A Tensor's `+ - * /` and comparisons are methods in C**: two Tensors of one dtype, or a Tensor and a Python
  float or int, are computed without the Python method's frame and argument tuple, which took a third of the time;
  any other operand goes to the Python method as before. Of 9 × 9 float64 Tensors (M1 Pro): `t + t` 370 → 225 ns
  (NumPy's `a + a` 285), `t * 2.0` 441 → 274, `2.0 - t` 400 → 281, `t / t` 342 → 225, `t < t` 307 → 190 (NumPy
  285), `t > 0.5` 376 → 294 (NumPy 430). The same answers and errors.

## 2026.12.2 — 2026-12-03

2026.12.1 was tagged but never published: its 32-bit Windows wheel failed two tests of the same kind, which compared a
shape converted by NumPy (its `intp`, int32 there) with NumPy's read as int64. This release carries all of 2026.12.0
and 2026.12.1.

## 2026.12.1 — 2026-12-03

2026.12.0 was tagged but never published: its 32-bit Windows wheel failed 35 tests, which compared NumPy's default
integer (`intp`, int32 there) with NumericAL's (int64 everywhere). This release carries all of it.

### Development
- **The tests compare NumPy's default integer as ours on a 32-bit Python**: where a dtype is compared, NumPy's `intp` is
  read as int64, and an integer oracle computed by NumPy is made in int64 (NumPy's `prod` of an int32 `arange` wrapped
  where ours did not). Nothing changes on a 64-bit Python.
- **The Linux wheels are built in a job per libc** (manylinux and musllinux side by side): the six wheels of one
  runner were built in turn, up to 45 minutes, and the 2026.11.24 job was cancelled at its ceiling; now 12 to 22
  minutes each.

## 2026.12.0 — 2026-12-03

### Breaking

- **`arange` and `full` of integers are int64**, as NumPy's: `arange(5)`, `arange(1, 7, 2)` (every bound and the step
  an integer) and `full(shape, 7)`, where they were float64; a float among them, or `dtype=`, as before. `arange`'s
  int64 values are exact past 2⁵³, filled as NumPy's (`first + i (second − first)`).
- **A number is a rank-0 Tensor**: a full reduction (`sum`, `mean`, `max`, `any`, `count_nonzero`, the norms,
  `det`, `trace`, `matrix_rank`…), a dot product of two vectors (`dot`, `vdot`, `@`) and an index into every axis
  (`t[0, 1]`) answer a Tensor of shape `()` in the computation's dtype, as the array API's arrays, where they answered
  a Python float, int, complex or bool (NumPy's a scalar of its own). It converts and prints as its number (`float`,
  `int`, `complex`, an index, `str`, `format`, `round`, `is_integer`), hashes as it, and `item()` gives the number.
  It is no Python float, where NumPy's float64 derives from one: `isinstance(x, float)` and `isinstance(x,
  numbers.Real)` are false, and `json.dumps`, `statistics`, `decimal.Decimal` and `fractions.Fraction` refuse it; pass
  them `float(x)` or `x.item()`. A list of them reads as a Tensor (`asarray([t[0], t[1]])`, their dtypes promoted). `matrix_rank`
  of a stack is an int64 Tensor, where it was a nested list. The array API's conformance suite passed 84–86 % before.
  An integer one is an index, as NumPy's integer scalars: a count or an `argmax` serves as a shape, reps, shifts or
  axes (`zeros(n)`, `tile(x, n)`) and repeats a list, a tuple or a string (`[0] * n` is `[0, 0]` for 2); beside a
  list it computes, as a NumPy scalar does (`[1, 2] + n` is a Tensor). A comparison answers a bool Tensor, which
  `if` and `bool()` read. This break comes a month before the one announced in 2026.11.15 (a rank-0 Tensor for
  float32, complex64 and int64 alone, in 2027.1.0), which it replaces: every dtype at once, as the array API wants.
- **Integers as integers**: NumPy's integer arrays (int8 to int64, and the unsigned ones but uint64, read as
  float64) and Python's ints, alone or in a list, are read as int64, as NumPy reads them, where they were float64
  (`asarray([1, 2])` was `[1.0, 2.0]`); a bool Tensor beside a Python int computes in int64, as NumPy's
  (`asarray([True, False]) * 3` is `[3, 0]`). They compute as NumPy's integers: `+ - * // % **`, the sums and products,
  `@`, `matmul`, `dot`, `einsum`, `tensordot`, `vecdot` and `matrix_power` in int64, wrapped modulo 2⁶⁴; `/`, `mean`,
  `var`, `std`, the elementary functions, the linear algebra, the norms and the transforms in float64, as before. A
  Python int past int64 raises OverflowError; `take_along_axis` refuses float indices, as NumPy's.
- **`floor`, `ceil` and `trunc` of a bool are bools**, the bools themselves, as NumPy's (2.2 and later), where they
  were float64; `rint`, `round` and the rest compute them in float64 as before (NumPy's float16).
- **A bool's sum and product are int64**, as NumPy's (`sum`, `prod`, `cumsum`, `cumprod`, their `nan` and
  `cumulative_` forms, `trace`), where they were float64; a list of bools computed on is read as int64.
- **`eye(N, M=None, k=0, dtype=float)`**, NumPy's signature: the second positional argument is the columns, where it
  was the dtype (`eye(3, "float32")` raises TypeError; `eye(3, dtype="float32")` as before).
- **`diagonal` and `trace` at the root are NumPy's root ones**: the axes `axis1=0` and `axis2=1`, where they took the
  last two (`numpy.linalg`'s). `numerical.linalg.diagonal` and `numerical.linalg.trace` keep the last two axes, as
  `numpy.linalg`'s; a matrix's are the same.
- **NumPy's argument order and names**, for a call written for NumPy: `sum`, `mean` and `prod` take `a, axis, dtype,
  out, keepdims`; `max`, `min`, `any`, `all` and `ptp` take `a, axis, out, keepdims` (`initial` fifth for `max` and
  `min`); `var` and `std` take `out` fourth, before `ddof`; `argmax` and `argmin` `out` third, `keepdims` by name;
  `take` `out` before `mode`; the `*_like` functions `order` and `subok` before `shape`; `asarray`, `zeros`, `ones`,
  `empty` and `full` take `order` (and `like`, None) as NumPy's. `out` is None alone, a Tensor never written into.
  The Tensor methods follow, `any` and `all` in the order NumPy documents (its methods take `dtype` second, an
  accident it deprecates from NumPy 2.6). `sum(a, 0, True)` read `True` as `keepdims` and now as the dtype, which raises: pass
  `keepdims=True`. NumPy's names: `full(shape, fill_value)`, `array_equal(a1, a2)`, `empty_like(prototype)`,
  `asarray(a)`, `real(val)`, `imag(val)`, `tensordot(a, b, axes)` (its `axes` positional too).
- **Python 3.11 or newer**: the wheels are cp311-abi3 (3.10 reached its end of life in October 2026).
- **The same bits whatever compiler builds NumericAL**: the extension, and CMake's GCC and Clang consumers, build
  with `-ffp-contract=off`, so that no multiply-add is fused that the code does not write. A wheel (GCC 14) and a
  build from the sdist (GCC 13) differed on some results in the last bits. Clang on arm64 no longer wants
  `-mllvm -force-ordered-reductions=false`: its sums of products round alike, vectorised or not.

### Changed

- **NumPy int64 arrays are read where they lie** by `+ - * /`, the comparisons and `where`, as the float and complex
  ones: beside another, an int64 Tensor or a Python int an int64 holds, the Tensors' answer to the byte (wrapped, the
  quotient in float64), without their copy into a Tensor. M1 Pro, `add` of 10⁵ elements 109 → 20 µs (NumPy 20),
  `where` 88 → 57 µs (NumPy 57), `greater` of a 9 × 9 array and 0 3.8 → 0.7 µs (NumPy 0.6). A Python float beside them,
  an int past int64, or another integer dtype, through the converting path as before.

### Added

- **`asarray` reads what NumPy reads**: a `range`, a buffer (`array.array`, a `memoryview`, a `bytearray`, its integers as
  int64), an object with `__array__` (pandas, xarray, torch on the CPU) and a list of NumPy arrays, stacked as a list
  of Tensors is; each was refused (found by an audit).

### Fixed

- **`nanmax` and `nanmin` of a NumPy bool array** answer bools, and the other NaN reductions NumPy's dtypes, where the
  array was read as numbers first (int64 extremes).

### Announced for 2027.1.0

- **A reduction to a number answers a rank-0 Tensor for float32, complex64 and int64** (the dtypes Python's numbers do
  not hold: a float32 variance, an int64 sum past 2⁶³), as the array API's and NumPy's scalars keep their dtype; a
  float64, complex128 or bool one stays a Python number.
- **NumPy's functions on a Tensor answer a Tensor** (NEP 13 and NEP 18): `np.exp(t)`, `np.add(a, t)`, `np.sort(t)`,
  `np.concatenate([t, t])` and the operators of a NumPy array beside a Tensor (`a + t`, `a == t`, `a @ t`) call
  NumericAL's function of the same name, where they answer an ndarray today. A call NumericAL does not take (`out=`
  an ndarray, `where=`, a dtype it does not hold) stays NumPy's; `out=` a Tensor raises ValueError, as for a
  read-only array. Code that wants an ndarray converts first: `np.asarray(t)`.

## 2026.11.24 — 2026-11-24

### Changed

- **A small operation on NumPy arrays allocates less**: `+ - * /` and the comparisons of arrays read where they lie keep
  their two operands beside the answer rather than on the heap, and read a Fortran-ordered pair's shapes without copying
  them: two 9 × 9 float64 arrays added 709 → 643 ns in the extension, compared 667 → 582 ns (M1 Pro; NumPy 373). The
  same bits.

## 2026.11.23 — 2026-11-24

### Changed

- **`sum` and `mean` of a NumPy array along an axis** read it where it lies, as of every element already, where it
  was copied into a Tensor first: 160 × 709 doubles along the first axis 53.7 → 17.8 µs (NumPy 19.3). The same bits.
- **Complex sums and means along an axis add their rows as reals**: each partial sum the same additions, which only
  `double`'s loop vectorised: 160 × 709 complex128 along the first axis 50.9 → 34.4 µs (NumPy 35.9), 689 × 230
  88.9 → 54.0 µs (NumPy 54.1). The same bits.
- **A product of a B narrower than a tile packs its rows without a call per row**: each row of a partial sliver was
  copied and padded by the C library's `memmove` and `memset`, a few elements each, 40 % of a thin product; a row is
  now read whole and its padding masked (C++, one M1 Pro core, 20 × 526 by 526 × 10 doubles: 9.5 → 8.0 µs on the NEON
  tile, 9.9 → 7.5 on the AMX). The same bits.
- **`take` of the flattened tensor, and `t[index]` of integer indices along the first axis**, read each index and
  copy its element or row in one pass, where they listed the rows first and copied each through a call: take of
  `m·n / 2` random indices of a 167 × 68 Tensor 26.5 → 4.0 µs (NumPy 13.1), 753 × 798 1.52 → 0.27 ms (NumPy 0.75). The
  same elements and errors.

## 2026.11.22 — 2026-11-22

### Changed

- **`add`, `subtract`, `multiply` and `divide` of Tensors take the operators' short path**: two Tensors, or a Tensor
  beside a Python float or int, go to the C step `x1 + x2` takes first, the same answer and errors: two small Tensors
  added 0.71 → 0.35 µs (NumPy 0.27).
- **`clip` of a float Tensor between two Python numbers** reads them in C, as `asarray` would round them to its
  dtype: 75 doubles 2.95 → 0.45 µs (NumPy 1.34). The same answers and errors.
- **`take` of NumPy integer indices along an axis** reads them where they lie, without their Tensor: 7 indices along
  the second axis of a 5 × 51 matrix 1.66 → 0.98 µs (NumPy 0.75).
- **`concatenate` of matrices in Fortran order** (a transposed array, a Tensor's `.T`) joins their transposes along
  the other axis and answers that join's transpose, a view, as NumPy answers in Fortran order, where it copied each in
  C order first: two transposed 38 × 68 float32 matrices 3.4 → 1.3 µs (NumPy 1.4). **Along the last axis, parts of
  fewer than 8 elements a row** are copied one after the other by blocks of rows, where each row took a turn through
  the parts: two 859 × 1 Tensors 5.0 → 0.9 µs (NumPy 1.3). The same elements.
- **`argsort` of lines shorter than 256 elements sorts their keys beside their indices**, where each comparison read
  two elements through their indices and asked for NaNs: 100 doubles 3.3 → 1.9 µs, 255 8.5 → 3.0 µs (NumPy's stable
  argsort 1.5 and 3.5). The same indices.
- **`quantile`, `percentile` and `median` select by a partition without branches**, every position a call asks at
  once (the parts around each pivot holding none left alone), the NaNs set apart first, where `std::nth_element` at
  each position mispredicted a branch on half the elements: M1 Pro, 10⁵ doubles, one quantile 1.75 → 0.32 ms (NumPy
  1.3), three 3.3 → 0.59 ms (NumPy 1.8), the median 0.36 ms (NumPy 1.1); 10⁶, three quantiles 5.6 ms (NumPy 21). The
  same elements, the stable sort's.
- **The linear quantiles of float64 and float32 lines are computed in C** (`method="linear"`, float64 `q`), each
  operation rounded as the tensor operations rounded it, the bits unchanged: some 150 tensor operations of one element
  before, 100 doubles 45 → 9.5 µs (NumPy 25), 100 × 100 along an axis, three quantiles 551 → 73 µs (NumPy 232).

## 2026.11.21 — 2026-11-22

### Changed

- **Shallow products on the AMX run by rows on the cores** (depth 8 to 16, where the rows take three threads or
  more): the AMX shares none of a shallow product's work among the cores, where the rows' blocks run on all of them; on
  180 drawn products of that depth, an M1 Pro on eight threads, 0.36 times as long (none longer than 0.89), 1000 × 16
  by 16 × 1000 305 → 195 µs (NumPy 453), 1000 × 8 by 8 × 100 61 → 24 µs (NumPy 32). The same bits. The NEON path and one
  thread keep their products.
- **`+`, `-`, `*` and `/` read a NumPy array where it lies**, beside another, a Tensor or a Python float or int, where
  they copied it into a Tensor first (`add`, `subtract`, `multiply`, `divide` and the Tensor operators): for float32,
  float64, complex64 and complex128 operands of one dtype, broadcast or not, an M1 Pro 10⁵ doubles added 93 → 25 µs,
  16 of them 2.0 → 0.7 µs, the time of two Tensors. The same bits (but for a NaN's sign, which an x86
  processor takes from whichever operand comes first), and the same errors.
- **The Tensor operators take a Tensor of their dtype or a Python number in C**, where Python read the number
  through `asarray` and checked the dtypes: on 16 doubles, an M1 Pro, `t * 2.0` 1.01 → 0.36 µs (NumPy 0.38), `t > 0.5`
  1.28 → 0.45 µs, `t + t` 0.48 → 0.32 µs. The same answers and errors; an int64 or bool Tensor beside a number, two
  dtypes and a complex number take the promoting path as before.
- **`t[mask]`, `t[indices]` and `take` gather in C**: a bool mask over a Tensor's leading axes and an integer array
  (a list, a NumPy array, an int64 Tensor) along its first axis, alone in the key, and `take` of the flattened tensor
  or along the first axis, where Python walked NumPy's general rules: an M1 Pro, `t[mask]` of 3 elements 5.7 → 0.5 µs,
  `t[rows]` 7.8 → 0.6 µs (200 × 300: 21.8 → 5.2 µs, NumPy 7.6), `take` 2.6 → 0.7 µs. Any other key, and an index out of
  the axis, as before (its errors in NumPy's words).
- **`concatenate` joins Tensors and NumPy arrays of one dtype in C**, the arrays read where they lie, where Python
  converted and checked every part, and **writes each row of the result in turn**, where it wrote part by part (a join
  along the last axis hopped between rows): an M1 Pro, two 3 × 4 parts 1.3 → 0.5 µs (NumPy 0.5), NumPy arrays
  2.5 → 0.8 µs, two 1000 × 1000 along the columns 592 → 311 µs (NumPy 396), two 859 × 1 along the last axis
  5.6 → 3.0 µs (runs of a few elements copied one by one). Two dtypes, `dtype=`, `axis=None` and anything else as
  before.
- **Fortran-ordered pairs are computed as they lie**: `+ - * /` and the comparisons of two column-major matrices of one
  shape (NumPy's Fortran order, a Tensor's transpose), or of one beside a number, read their elements in that order and
  answer in it, as NumPy's, where they were copied to row-major first: an M1 Pro, `divide` 413 × 95 51.9 → 10.7 µs
  (NumPy 10.3), 1000 × 1000 138 µs (NumPy 637). The same bits.
- **`isin` of int64 values takes NumPy's table method** where the test values' range is within its memory bound (6
  times the two counts), a flag for each value, where it sorted: an M1 Pro, 10⁵ elements among 10⁴, 2.5 → 0.10 ms
  (NumPy 0.31). The same answers; a wider range, other dtypes and `kind="sort"` sort as before. Of floats (or of
  int64 past the table's bound) of one dtype, b is sorted and searched in C, where Python took 14 µs on a handful of
  elements (NumPy 2.2): 3.8 µs, 10³ among 10² 36.6 → 14.0 µs (NumPy 31.6).
- **Comparisons read NumPy arrays where they lie** (`less`, `greater`, `equal`… and a Tensor's operators beside an
  array), for float and complex operands of one dtype or a Python number beside one, where the array was copied into a
  Tensor: an M1 Pro, `greater` of a 9 × 9 array and 0 1.40 → 0.47 µs (NumPy 0.50). The same answers and errors.
- **Telling a NumPy array from a number takes a dictionary lookup**, its type's answer kept, where
  `isinstance(x, numbers.Number)` walked the ABC machinery each call (0.23 µs, half a small `add`'s overhead): an M1 Pro,
  `add` of two 9 × 9 arrays 0.85 → 0.67 µs, `where` 1.47 → 1.30 µs.
- **`where` reads NumPy arrays where they lie**, a bool condition and operands of one float or complex dtype (or a
  Python float or int beside one), where it copied each into a Tensor first, and **chooses each element by a mask of
  its bits**, where a branch mispredicted half the time on a condition of no pattern: an M1 Pro, 10⁵ doubles, NumPy
  arrays 224 → 29 µs (NumPy 43), Tensors 94 → 29, 16 elements 3.6 → 0.8 µs. The same elements chosen.
- **`np.asarray(t)` reads a Tensor through `__array_struct__`**, a capsule of its elements where they lie (read-only,
  as before), where NumPy built the `__array_interface__` dict on every conversion, and so does every NumPy function
  given a Tensor: 0.70 → 0.39 µs a conversion.

### Added

- **Development**: `make bench-fuzz FAMILY=array` draws NumPy's array operations against NumPy (element-wise
  arithmetic and functions, comparisons and `where`, the reductions and `cumsum`, `sort`, `argsort`, `unique`, `isin`,
  `intersect1d`, `quantile`, `take`, boolean and integer indexing, `concatenate`; float64, float32, int64 and
  complex128), apart from the NumPy figures BENCHMARKS.md follows, and every case of every family has a time limit
  (`TIMEOUT=`, 30 s a side by default) past which it is reported and left out, where one slow case held a run for hours.

### Fixed

- **A NumPy scalar first beside a Tensor gives a Tensor**: `numerical.multiply(np.float64(2), t)` (and `add`,
  `subtract`, `divide`, `floor_divide`, `remainder`) answered a NumPy array, the scalar's own operator having
  computed it; the scalar is read as a rank-0 Tensor of its dtype and promoted as NumPy's are.
- **Complex numbers with a NaN sort as NumPy's**: those with none first, then a NaN imaginary part alone by the real
  parts, a NaN real part alone by the imaginary parts, both NaN last (`sort`, `argsort`, `searchsorted`), where a NaN
  imaginary part only went after the same real part (`-inf + nanj` sorted before `1 + 0j`).
- **`var` and `std` past the elements (`ddof ≥ n`) are infinite**, NumPy's quotient by 0 (a NaN where the squares sum
  to 0), where they were NaN.
- **A complex power on macOS is NumPy's**: an exponent other than a small integer took libc++'s `std::pow`, which
  computes `exp(b log a)` itself and strayed from the C library's `cpow`, NumPy's, for about half the bases (to
  1.8e-15 relative); it calls `cpow` and `cpowf` there now. Under glibc it was the same already.

- **C++: a view that repeats elements is read as it is**: a slice with a step of 0 (a row or a column repeated) that
  starts at the first element and counts as many elements as its buffer was taken for a transpose of the whole, so
  `+` and the other operations on two such views, `einsum` (`ij->j`, `ij->i`, `ij->ji`), the sums along an axis, the
  transforms and, past 2¹⁴ elements, `data()` and `materialized()` read the buffer in place of the view (rows 0 and 0
  of a 2 × 300 matrix, `s + s` at (1, 5): 22 where 10). A view is now laid out as a transpose only where its strides
  are a transpose's. Python's indexing takes no step of 0 (NumPy's rule) and was not reached. Found by an audit
- **`count_nonzero` over axes out of order** (`axis=(1, 0)`) counts them all, where it raised AxisError past the first,
  and so do `nanmean`, `nanvar` and `nanstd` of an array with NaNs, which count through it. Found by an audit

## 2026.11.20 — 2026-11-20

### Changed

- **`sin` and `cos` of float64 are NumericAL's own**, by a table of sin(jπ/32) and cos(jπ/32) (`tools/sine_table.py`)
  and short series, the reduction by π/32 in three parts carried as a pair: within 0.502 ulp of the exact value on
  80 000 points to 2^20 (macOS's C library 0.86), the same bits on every processor with fused multiply-add and under
  GCC and Clang alike, and faster: 10⁶ values on one core, an M1 Pro 7.0 → 4.4 ms, an AVX2 core 10.9 → 8.0
  (16.2 → 8.0 to ±10⁴). Past 2^20, for an infinity or a NaN, and where `exp` takes the C library's, the library's.
- **Small `float32` products run by rows where `float64`'s do** (shallow, or a few rows a little deep), where they
  packed their operands for the tiles: on random products of that region, an M1 Pro 0.51 of the time (one core and
  eight), eight AVX2 cores 0.68 to 0.88. The same bits.
- **C++'s `einsum` reads a transposed matrix where it lies** to sum it over one axis, take its diagonal or permute
  it, where it copied it out first (one AVX2 core, `ij->j` of order 256 84 → 16 µs, 1024 2.4 → 0.22 ms); the
  binding's borrowed paths read it so already. The same bits.

### Fixed

- **`from_dlpack` forms no address an empty tensor would not reach, and checks a capsule's strides**: an empty
  tensor at a null address took its offset anyway (undefined), and a stride, over an empty axis or summed over the
  axes, could overflow its byte count; an empty tensor now reads nothing, and a stride past what an address reaches
  raises `BufferError`. An axis of one takes any stride.
- **A fork during the thread pool's first start waits for it**: a child forked while another thread started the
  pool inherited a static's guard or a lock held by a thread it has not, and its first parallel run waited for ever.
  The pool is made and started under a lock that a `pthread_atfork` handler takes before each fork (POSIX).

## 2026.11.19 — 2026-11-20

### Fixed

- **`from_dlpack` reads a DLPack capsule**: a producer of capsules alone (PyTorch's and JAX's tensors, any object
  whose only protocol is `__dlpack__`) was refused for want of NumPy's `__array_interface__`. DLPack 1's versioned
  capsule is asked first, the classic one of a producer that takes no `max_version` after; a CPU tensor of any dtype
  `asarray` reads, along its strides, copied into a Tensor, and the capsule consumed (renamed and freed by its
  deleter, as the protocol asks). Another device raises `BufferError`, another dtype (float16 among them) `TypeError`.
- **A view's element count is checked**: `tensor::sliced` with a step of 0 (an index repeated) and the view
  constructor multiplied the extents unchecked, so that a count past `std::size_t` wrapped into an inconsistent
  tensor (the binding's `_take` among them); they now raise `dimension_error`.

### Documentation

- **The float32 regimes, the long double SVD and the FFT's rounding** said as the code does: from order 500, `solve`,
  `inv`, `det`, `slogdet`, `cholesky`, `lu_factor` and `lu_solve` factorise a float32 matrix in single precision (the
  accuracy table and the Differences page described the double regime alone, the C++ guide the binding's narrowing
  alone); a float32 FFT computes in single precision; an SVD of a `long double` matrix refuses a singular value
  outside `double`'s normal numbers (x86-64); `limit_gemm_path` also rounds the FFT's butterflies, fused past the
  portable kernel; `eigvalsh`'s small values of a graded matrix to their relative accuracy.
- **A copy of a view holds its own elements** (`copy`, `Tensor.copy`, `copy.copy`, `asarray(…, copy=True)`, `astype`
  in the same dtype, `from_dlpack(…, copy=True)`), as `ndarray.copy`'s: a transpose's or a slice's copy no longer
  keeps the array it reads alive (a copy of half the rows of a 4000 × 4000 array held 61 MB, with the 122 MB array
  behind it). A Tensor holding its own elements row-major is still its own copy: it is never written into. `copy=True`
  gave the view itself, against the array API's contract.
- **The small eigenvalues of a graded symmetric matrix keep their relative accuracy**, as LAPACK's: the tridiagonal
  QL iteration (`eigvalsh` and `eigvalsh_tridiagonal` at every order, `eigh` up to order 25 and with
  `method="tridiagonal_ql"`) is LAPACK's: `dsterf`'s root-free iteration for the eigenvalues alone, `dsteqr`'s
  rotations with the eigenvectors. Each block scaled into a safe range, iterated by QL or by QR from its smaller end,
  an off-diagonal entry dropped against its neighbours' diagonal entries, no shift subtracted from the whole
  diagonal. EISPACK's `tql2`, before, tested against the largest entry seen and moved every diagonal entry
  by the accumulated shift: on a tridiagonal `dᵢ = 0.01ⁱ`, `eᵢ` near `√(dᵢ dᵢ₊₁)`, the smallest eigenvalues (1e-18 of
  the largest) lost every digit, where NumPy and SciPy keep them to 3e-16; now SciPy's own errors (`eigvalsh`, 3e-16
  to 2e-15) and 2e-16 to 6e-15 with the eigenvectors, against 60-digit references (orders 6 to 60), at the speed of
  before (`eigvalsh_tridiagonal` of order 2000: 55 ms, SciPy's 60). Backward stable before and after; other bits of
  the eigenvalues and eigenvectors these paths give.
- **A range of `tensor::sliced` (and the binding's `_take`) is checked without overflow**: `(count − 1) · step` was
  formed in `std::ptrdiff_t` before the bounds test, undefined for a step of `PTRDIFF_MIN` or `PTRDIFF_MAX` and a
  count past one, and the test could then pass. A range of one index takes any step. Python's slices were bounded
  before the call and are unchanged. `numerical::blas`'s strided vectors take an increment of `PTRDIFF_MIN` (its
  negation was undefined, even for one element).
- **An error raised by an object's `__array_struct__` or `__array_interface__`** reaches the caller as it is
  (`asarray`, `from_dlpack`), where it was cleared and replaced by "exposes no `__array_interface__`"; only the
  attribute's absence reads as "not an array".
- **The thread pool, if the system refuses a thread part way through starting it**, keeps the workers it started and
  starts the rest at the next call, where each call made a new pool and left the started workers orphaned.
- **CMake refuses `NUMERICAL_SANITIZE` with `NUMERICAL_TSAN`**, whose instrumentations exclude each other, where the
  compiler failed on both at once.

### Changed

- **`float` products of a few rows on the AMX** (1 and 5 to 15 rows), from 2^16 multiply-adds and 32 columns,
  where they ran by rows on NEON: 12 × 333 by 333 × 165 17.4 → 6.2 µs, 6 × 200 by 200 × 400 14.5 → 6.6 (on one core
  and on eight alike); on 259 random such products, one core 0.66 of the time, eight threads 0.86. `double` ones stay
  by rows, which outran the AMX on four threads and more. The same bits.
- **Thin products on the AMX** (Apple M1 to M4): B's last partial sliver is read where it lies, its last row alone
  packed, and the AMX takes a product from 2^11 multiply-adds (a `float` one unless it has fewer than 8 rows and 24
  columns, a `double` one unless C lies within one tile), where the rule tuned before the packing by rows sent thin
  products to the vector tile. One M1 Pro core, `float32` 21 × 639 by 639 × 105 16 → 11 µs, 3 × 309 by 309 × 185
  8.3 → 5.4 µs, `float64` 21 × 639 by 639 × 105 25 → 20 µs; on 400 random shapes, one core, `float32` 0.95 of the time,
  `float64` level, eight cores 0.93 and 0.99. `make bench-fuzz`, `matmul` against Accelerate 1.12 → 1.20, its worst
  case 0.15 → 0.38. The same bits.
- **Products whose width is not a whole number of tiles, or with fewer rows than one**, pack their operands by rows:
  B's last sliver row by row, where each element was tested against its width (0.48 ns an element, most of a thin
  product on the AMX), and A's last sliver of the AMX's tiles by blocks of 4 × 4 (`float`) or 4 × 2 (`double`), past
  the L1 from the whole slivers' size, where it was read element by element down its columns. On an M1 Pro, one core,
  `float32` 21 × 639 by 639 × 105 39 → 16 µs and order 100 14 → 9 µs, `float64` 21 × 639 by 639 × 105 30 → 25 µs;
  on one AVX2 core, `float32` 21 × 639 by 639 × 639 295 → 224 µs. A partial tile's edge rows are copied without a
  call to the library: `float32` products of order 100 to 200 on the AMX 4 to 5 % faster. The same bits.
- **The einsum products that sum nothing** (`ij,j->ij`, `ij,ij->ij`, `ijk,ik->ijk`) are vectorized on x86-64, where
  each element's test of a zero operand stayed a branch under GCC (the Linux wheels): `ij,j->ij` of 30 × 134,
  9.8 → 5.5 µs on eight AVX2 cores. The same bits.

## 2026.11.18 — 2026-11-19

### Changed

- **`diagonal` is a view** (as `numpy.linalg.diagonal`'s), its elements read where they lie: of a
  transpose or a slice no longer copied whole first. On an M1, `diagonal(m.T)` of 2000 × 2000 2.6 ms → 2.7 µs, and
  `trace(m.T)` with it.
- **A transpose's sums, means, maxima, minima, `any` and `all` along an axis read its elements where they lie**: the
  matching axis of the elements as laid out, the same lines in the same order (the same bits), none copied; the result's
  axes put back in the transpose's order. `clip`, and `maximum` and `minimum` of a number, read a view where it lies
  too.

- **The functions by a table read a view where it lies** (`exp`, `expm1`, `exp2`, `log1p`, `atan`, `sinh`, `cosh`,
  `tanh`, float `sin` and `cos`): row by row, a row stepping over elements gathered by pieces of 512, in place of a
  contiguous copy first; a view whose rows lie far apart (a transpose) is still copied. The same bits. On an M1, `exp`
  of `a[::2]` (200 000 doubles) 207 → 148 µs, of `m[:, 1:]` 218 → 173 µs; `tanh` 358 → 317 µs. The comparisons and the
  logical operations read both operands where they lie too: `a[::2] < a[1::2]` 182 → 73 µs (NumPy 78).

- **More operations read a view where it lies.** The real functions of Python's `_real_unary` (`expm1`, `log1p`,
  `arctan`, `sinh`, `cosh`, `exp2`, `floor`, `ceil`, `trunc`, `rint`, `sign`, `cbrt`, `deg2rad`, `rad2deg`),
  `nan_to_num` and `bitwise_count` no longer copy a slice first (`floor(a[::2])` 108 → 37 µs). A transpose
  (`m.T`, any permutation of the axes) is read as its elements lie: an element-wise function maps them and returns
  the result transposed back (`exp(m.T)` of 2000 × 2000 2.2 → 1.2 ms, `clip(m.T)` 1.6 → 0.63 ms); along an axis,
  `cumsum`, `cumprod`, `sort`, `argsort`, `partition`, `argpartition`, `argmax`, `argmin` and `count_nonzero` take
  the matching axis of those elements (`argmax(m.T, axis=0)` 2.3 → 0.29 ms, NumPy 5.3; `cumsum` 2.7 → 0.72 ms;
  `sort` 13.4 → 7.2 ms), but the scans, sorts and partitions along the transpose's last axis, whose lines its
  elements hold as columns, copy them out as rows first, which is faster; over every element, the reductions whose answer no order changes (`max`, `min`, `any`,
  `all`, `count_nonzero`, a mask's `sum` and `mean`, an `int64` `sum`) read them in memory order. The same bits; a
  float's `sum` and `mean` over every element keep the view's order (their rounding).
- **Operations of two tensors, the library's reductions, the triangles and the transforms read a transpose where it
  lies.** A tensor and a number (one element of as many axes or fewer) map the tensor's elements as the element-wise
  functions do: on an M1, `m.T + 2` of 2000 × 2000 1.40 → 0.48 ms, `m.T < 0` 1.17 → 0.27 ms; two transposes alike pair
  their elements as they lie, `m.T + n.T` 2.66 → 0.70 ms. The C++ `sum`, `mean`, `max`, `min` and `prod` along an
  axis, and `max`, `min` and an integer `sum` of every element, read a transpose as Python's did. `triu` and `tril` of a
  transpose take the other triangle of its elements (`triu(m.T)` 1.38 → 0.37 ms). `fft`, `ifft`, `rfft`, `irfft`,
  `hfft`, `ihfft`, `dct`, `dst` and their inverses along a transpose's axes but its last (`fft(z.T, axis=0)` of 1024 ×
  1024 complex 2.27 → 0.74 ms, `rfft(m.T, axis=0)` 5.2 → 1.6 ms), and `fftshift` (1.6 → 0.4 ms). The same bits.
- **A transpose times a vector on the AMX path reads the transpose where it lies** (`m.T @ x` in float64 of 2^15 to
  2^18 elements, Apple's processors): the AMX's eight lanes per row summed a column at a time over the rows, its bits,
  in place of a copy of the transpose for the AMX. On an M1, 400 × 400 68 → 22 µs, 500 × 500 96 → 28 µs; the same bits.
- **A reshape of a view is a view wherever NumPy's is**: axes of extent 1 put in or taken out, an axis split, axes
  whose elements lie one stride from the next joined, read where the elements lie in place of the view's copy. On an
  M1, `expand_dims(m.T, 0)` of 2000 × 2000 1.33 ms → 3 µs, and `squeeze`, `atleast_2d`, `atleast_3d` and a
  reduction's `keepdims` with it. A complex `prod` and `cumprod` along a transpose's axis read its elements where they
  lie, as a real one's do, each product NumPy's loop for the transpose's shape (`prod(z.T, axis=0)` of 1000 × 1000
  1.49 → 0.81 ms, `cumprod` 1.72 → 1.20 ms). The same bits.
- **`where` without broadcasting's walk where it has none to do**: each operand one element or of the one shape, all
  contiguous or all a transpose of the same order (read where it lies). On an M1, of 2000 × 2000, `where(c, m, 0)`
  1.89 → 0.76 ms, `where(m.T > 0, m.T, 0)` 4.24 → 1.06 ms. The NaN-ignoring reductions skip `where` when nothing is
  NaN: `nansum(m, axis=0)` 3.7 → 1.5 ms, `nansum(m.T, axis=0)` 5.2 → 0.92 ms. `array_equal` of two transposes alike
  compares them where they lie (4.6 → 1.4 ms).
- **A complex NumPy array converted into a Tensor is copied once, on the threads**, as a real one is, where its
  elements were zeroed first and copied on one thread: on an M1, `asarray` of 1000 × 1000 complex128 0.46 → 0.17 ms,
  of 3000 × 3000 complex64 9.2 → 3.2 ms.
- **A negative fractional power of a Hermitian matrix five to ten times faster** (`fractional_matrix_power`): the
  Schur form by the Hermitian eigensolver, `T` the upper triangle of `Vᴴ A V` (its rounding kept, as a Schur form keeps
  it) and `T^t` to first order in that rounding in place of the Padé steps; the condition that chooses `⌊p⌋` or `⌈p⌉`
  from the same eigenvalues in place of a singular value decomposition; a real symmetric matrix's products real, and
  `T^t` too where its eigenvalues are positive. The same errors against 50 digits (the eigenvalues alone erred two to
  five times more). On an M1, order 200 35 → 3.7 ms real, 54 → 10.6 ms complex.

## 2026.11.17 — 2026-11-17

### Added

- **`fuzz/scaled.py`** (`make fuzz-scaled`, and a tenth of the weekly long fuzzing): matrices scaled to 10^±150 and each
  fast path against its general one, the probes that found `det` overflowing, `eig`'s endless balancing and `eig(a,
  b)`'s non-finite vectors; every call watched (a call that never ends ends the run with its traceback). On the build
  before those fixes it reports 44 failures in 300 cases.

- **`eigh` and `eigvalsh` of the pencils of types 2 (`a b x = λ x`) and 3 (`b a x = λ x`)**, as `scipy.linalg.eigh`'s
  `type`: `b = L Lᴴ`, the eigenpairs of `Lᴴ a L`, the vectors `L⁻ᴴ y` (`Xᴴ b X = I`) or `L y` (`Xᴴ b⁻¹ X = I`), as LAPACK's
  `xsygv`; subsets too. They raised.

- **The array API's index and keywords**: a rank-0 integer or bool Tensor is an index (`Tensor.__index__`:
  `range(t)`, `seq[t]`), as NumPy's, a float one or a vector refused; `fft.fftfreq` and `fft.rfftfreq` take `dtype`;
  `empty(shape, dtype=None)` is float64. Found by the array API's conformance suite (array-api-tests), which this
  namespace passes at 84–86 % today, the rest chiefly its Python scalars where the standard wants rank-0 arrays (for
  2026.12.0).

- **`arange(..., dtype=...)`**, as NumPy's: the values filled in that dtype (float32, int64, the complex ones) its
  way, the first two `start` and `start + step`, each next `first + i (second − first)`; float64 by default as before
  (NumPy's int64 for integer bounds is a change to come with the integer dtypes).

- **`numerical::double_field`** (`double` or `std::complex<double>`): `eigen_decomposition`, `schur_decomposition`,
  `pivoted_qr_decomposition` and `ldl_decomposition` take it and refuse another scalar by that name, where a `long double`
  or `float` matrix failed deep in their templates (eight errors for `eig`, none naming the cause). The concept `field`
  says what each decomposition carries in its own precision (LU, Cholesky and QR in the scalar itself; the SVD in
  `double`), as does the C++ guide's new section on scalar types.

### Fixed

- **A transform's `n` past the largest index** (`sys.maxsize`), and `fftfreq`'s and `rfftfreq`'s, raises NumPy's
  `ValueError`, where a 32-bit build (the Windows wheel) raised `TypeError: int out of range` from its native call; the tests of past-memory arguments read
  NumPy's integers as int64 there, as `fuzz/npdiff.py` does. `fuzz/npdiff.py` takes either zero sign where a quantile
  or a percentile lands among equal zeros (NumPy's introselect leaves their order), and where `maximum` or `minimum`
  meets an int 0 beside `-0.0` on x86-64.

- **`eig(a, b)` of a strongly non-normal pencil** gave whole eigenvectors of ∞ and NaN, silently (an upper triangular
  `a` with a strict part of 10⁶ and order 80, `b = I`: 9 of 80; 43 of 200 at 10⁴), where `eig(a)`, `qz` and SciPy are
  finite (found by an audit): the back substitution grew past the doubles. As LAPACK's `ztgevc`, the components found
  so far are brought near 1 by a power of 2 once one passes 2²⁵⁶, exactly, and the unit norm takes it back out: the
  same bits wherever nothing passed it.

- **`solve(..., assume_a="diagonal")`** answered past an infinite or NaN entry (`diag(1, ∞, 3)` gave `[1, 0, 1/3]`), and
  **`sinhm`** gave NaN for a matrix holding one, where every other route refuses it with `LinAlgError`; they refuse
  it too.

- **`eig` and `eigvals` of a matrix whose entries span 10±150 never returned** (2 of 1 000 drawn; NumPy answers): the
  matrix divided by its largest power of 2 put a row near the subnormals, whose balancing doubled `f` and halved it back
  to 1 while its sums fell to 0, read that as a gain, and swept again forever. A step back at `f = 1` counts as none;
  `matrix_balance` alike. 1 600 such matrices then end, their eigenvalues summing to the trace.

- **`det` whose pivots pass the doubles midway** (a matrix scaled by `D₁ A D₂` with entries to 10±150) answered ±∞ or
  NaN where its determinant was representable, even 10⁻⁸⁵: the product of the pivots, in order, overflowed first
  (27 of 600 drawn matrices; found by a probe of the small orders). It is now kept near 1 by powers of 2, exactly, the
  power applied once at the end: the same bits wherever the plain product stays normal, NumPy's value (its `slogdet`
  route) elsewhere. A Cholesky factor's determinant likewise, each diagonal entry multiplied twice, not its square.
  Each factor is brought near 1 too, and each part's larger magnitude measured, not their sum: a subnormal pivot
  (`det(diag(1e-310, 1e300))`) gave ∞, and parts near the largest double overflowed their sum (found by an audit);
  that determinant is now exact, `1e-10` to the last digit, where NumPy's is off by 2·10⁻¹⁴.

- **`solve_continuous_are` without `e`** took the Schur form of the Hamiltonian unbalanced, whatever `balanced` said: the
  double integrator with `Q = 10¹⁰ I` was wrong at 1.9·10⁻³, and 110 of 200 random equations with `Q` scaled by 10⁵ to
  10¹⁰ failed (SciPy's 2; found by an audit). The Hamiltonian is now balanced symplectically (`T = diag(D, D⁻¹)`,
  powers of 2), and where its answer's residual passes 64 m ε of the equation's terms (its `G = B R⁻¹ Bᴴ` formed, a
  `B` of rank one beside a large `Q`) the balanced pencil, SciPy's, answers: the double integrator exact, none of the
  200 failing. `fuzz/scipy_linalg.py` draws equations with `Q`, `R` and `B` scaled apart.

- **`fractional_matrix_power` of a Hermitian matrix with negative eigenvalues, to a negative power**, left the
  principal branch (0.6 relative error at `−0.5`): its Schur form's diagonal, real in exact arithmetic, came out a
  hair below the axis and `log` took the other side of the cut. It is taken real.

- **The norms of an empty matrix** (`ord` 1, 2, `inf`, `nuc`) are 0, as NumPy 2.5's, where `ord` 1 and 2 raised; the
  negative orders over an empty axis still raise, as there.

- **`cond` of a float32 or complex64 stack** answers float32, as NumPy's, where it answered float64.

- **Arguments past memory or past any length are refused at once**, as NumPy and SciPy refuse them, where each held on
  for minutes or took gigabytes first (found by `fuzz/hostile.py` on an audit's seeds): `invpascal(2**64)`, `pascal`
  and `invhilbert` built their entries in Python before the matrix's size was checked, and gave a vector for a negative
  order (now SciPy's `ValueError`); `fft.rfftfreq(10**30)` and `fftfreq` listed their frequencies one by one (now by
  `arange`, NumPy's bits); `repeat(x, (2**62, 2**62))` listed every index (now NumPy's "array is too big", and its
  `OverflowError` for a count past int64; the index built natively, 20 → 13 ms for 10 000 counts); `hadamard(2**64)`
  doubled its matrix towards it; every transform of `numerical.fft` built its plan (tables growing with the points)
  before its result, so `fft(x, n=2**63 - 1)` filled 2.5 GB before failing (now refused in 0.1 s, a `ValueError` as
  NumPy's). `diff` and `polyder` stop once nothing is left (`diff(x, 10**6)` took 1.5 s, NumPy's 0.3 s).

- **`asarray(x, "int64")` of an int below −2⁶³** in a nested list raises `OverflowError`, as NumPy's and as an int from
  2⁶³ did, where −2⁶³ − 1 was read through float64, rounded to −2⁶³ and kept.

- **`diff` of bools** is NumPy's `not_equal` of neighbours, where it raised (a bool Tensor has no subtraction); a list of
  bools stays bool, as NumPy reads it.

- **`clip` of int64 with a Python int past int64** on the side that removes nothing (`a_min` below −2⁶³, `a_max` from
  2⁶³) bounds nothing, as NumPy's, where it raised `OverflowError`; a bound past int64 on the other side still raises.

- **`partition` of an empty array** checks no position (any `kth`, as NumPy's); an empty list or tuple of positions is
  NumPy's `TypeError`, where it answered.

- **`fuzz/hostile.py`** fails a call still running after 20 s (Python code interrupted there, a native call ending the
  run with every thread's traceback past 40 s), and draws `2**63 - 1` in place of `2**31`, whose shapes allocated 16 GB.

- **`nanquantile` along an axis whose first slice holds NaNs alone** answers in the dtype of the others (float64 for a
  float32 array at a list of `q`), as NumPy 2.5.5 now does, where 2026.11.16 rounded every slice to the array's dtype
  as older NumPy's `apply_along_axis` did.

- **`tanhm` far from normality**: the quotient of exponentials `coshm(A)⁻¹ sinhm(A)` (SciPy's) loses as their
  conditioning grows (`V D V⁻¹`, `V` unit triangular with entries to ±7, `D` in [−30, 30]: relative errors of 5 and
  past, 150 at 60; a random matrix of norm 8: 5·10⁻⁹). A finite non-Hermitian matrix past `‖A‖₁ = 1` now takes `funm` of
  tanh, the Schur–Parlett algorithm: 10⁻¹¹ there and below 10⁻¹⁴ with eigenvalues within 10⁻³ of tanh's poles `iπ(k +
  ½)`, against a 60-digit reference; below norm 1 the quotient stays, the more exact. `fuzz/matfuncs.py` draws such
  matrices and judges the answers near the poles, not only their finiteness.

- **`svd_decomposition<long double>` past double's range** (x86-64's 80-bit `long double`): its scale was read as a
  double, 0 or ∞ for entries past it, and the matrix went into the double computation unscaled: an answer of zeros
  for entries near 2⁻⁸¹⁹⁰. The scale is now taken in `long double` (the factors right at any scale), and a singular value
  the double it is held in cannot represent is refused (`argument_error`) rather than answered 0 or ∞.

- **`equal`, `less` and the other comparison functions with a Python int first** (`less(2**60 + 1, t)`) read it as
  a float64 beside an int64 tensor, where the operators and the int second had been made exact: now the same, mirrored
  (`less(k, t)` is `t > k`).

### Changed

- **`sin` and `cos` of a float32 array** are the double's by a reduction by π/2 in three multiply-adds and fdlibm's
  polynomials, in vectors, rounded once to float32 (the C library's past 2²⁰): within half an ulp and 2⁻²⁸ of the exact
  value, the bits of the double `sin` rounded on 1.45 million values drawn to 10³⁰; 100 000 values on one thread 769 → 271 µs (x86-64, NumPy's 214). The C++ functions of a
  `tensor<float>` likewise.

- **`clip` between two numbers** (`a_min` and `a_max` both given, of `a`'s float64, float32 or int64) takes one pass,
  without a branch, where `maximum` then `minimum` took two and an array between: the same bits, a NaN kept, the
  zeros ordered as those two order them (`numerical::clip(a, low, high)` in C++). 100 000 elements on one thread, in one
  process: float64 144 → 107 µs, float32 104 → 56, int64 134 → 76 (x86-64).

- **`argmin` and `argmax` of a float64 or float32 array** (flat, or along a contiguous axis) take two passes without a
  branch, the extreme by `min`'s vectors then the first element that is it, where one pass compared each element to
  the best so far: 100 000 doubles on one thread 89 → 28 µs (x86-64, NumPy's 29 µs), float32 13 µs (NumPy's 14). The
  same index, the first NaN where there is one, the first of equal zeros whatever their signs.

- **A nested list of ints read as int64** (`asarray(x, "int64")`, and every function's integer arguments read so:
  `repeat`'s counts, `partition`'s positions, `take`'s indices…) is walked natively, each int exact, where Python
  listed them first: 10 000 ints 10.9 → 0.16 ms (NumPy's `asarray` 0.33 ms), `repeat` of 10 000 counts 22.7 → 1.9 ms
  (x86-64). A list holding anything else takes the Python reading as before. With 2026.12.0's
  int64 for Python's ints by default, every list of ints will take this walk.

- **`expm1` and `tanh` built by GCC 13** (Ubuntu 24.04's, an install from the sources there): a clamp GCC 13 made a
  branch left their loops scalar, 6.1 and 2.8 times the time of GCC 14's or Clang's (x86-64, 10⁶ doubles: 20.3 and
  12.5 ms); by a mask, 3.3 and 4.4 ms, the same bits. The wheels, built by GCC 14, had the vectors already.

- **`arctan`, `sinh`, `cosh`, `expm1`, `log1p` and `tanh` of a float32 array** are the float64 functions' (the
  tables', in vectors) rounded once to float32: within half an ulp and 2⁻²⁸ of the exact value, where the C library's
  float functions are within one or two, and faster than those scalar calls (x86-64 with GCC 13, one thread, 10⁶
  values, `tanh` and `expm1` with the masks above: `sinh` 22 → 5.3 ms, `tanh` 19.8 → 4.7, `expm1` 13.5 → 3.6, `log1p` 12.9 → 5.0, `arctan` 12 → 3.9, `cosh` 8.5
  → 5.1; Apple M1: `expm1` 7.0 → 3.2, `arctan` 5.5 → 3.9, `cosh` 6.3 → 4.9, `sinh` 5.6 → 5.1, the others as before).
  The C++ functions of a `tensor<float>` likewise.

- **`partition` and `argpartition` select** (`std::nth_element` between neighbouring positions, in NumPy's order:
  NaNs last, a complex number by its parts in turn) where they sorted each line: linear in the extent (x86-64, one
  thread, 10⁶ doubles at one position: 19 → 10.9 ms, NumPy's SIMD introselect 2.6; at two positions 20 → 14.9, NumPy's
  13.5). The others in each line are in no order specified, as NumPy's; `numerical::partition` and
  `numerical::argpartition` in C++.

- **`vdot` of two float or complex arrays of one dtype** natively, the conjugate taken in the sums of
  `numerical::detail::conjugate_dot_product` (BLAS's `zdotc`) rather than in a copy of the first, by the chunks of a
  dot product among the threads (the same answer on any number of them): complex, 100 elements 7.4 → 0.8 µs (NumPy's
  0.8), 10⁶ 2.6 → 1.8 ms (one thread); `numerical::vdot` in C++.

## 2026.11.16 — 2026-11-15

### Added

- **`numerical::error`, what every exception the C++ library throws is**: `catch (const numerical::error&)` catches
  each of them, beside the standard base each keeps (`dimension_error` a `std::runtime_error`, `non_finite_error` a
  `std::domain_error`, …), so the handlers already written catch what they caught. The standard exceptions thrown
  bare have a type of their own, of the same standard base: `argument_error` (`std::invalid_argument`), `index_error`
  (`std::out_of_range`), `no_real_root_error` (`std::domain_error`: `sqrtm` of a real matrix with a real eigenvalue
  below 0) and `negative_power_error` (`std::domain_error`: an integer to a negative integer power). `std::bad_alloc`
  and `std::system_error` stay the allocator's and the system's.

### Changed

- **A slice is a view**: `t[1:500]`, `t[:, ::2]`, `t[::-1, 2]` and their compositions with a transpose read the
  elements where they lie, as NumPy's views do, where each copied them; an operation that needs them in order copies
  them once, by rows on the threads. A product reads a slice's rows apart where they lie (`t[:, :k] @ b`, `t[::2] @
  x`), NumPy (`np.asarray`) any slice along its strides; DLPack copies a reversed one. A slice of 512 elements or fewer
  is copied at once, as before. One M1 Pro thread, 1000 × 1000 float64: `t[1:500]` 75 → 0.28 µs, `t[::-1]` 304 →
  0.29 µs, `t[::2] @ x` 214 → 59 µs, `t[:, :500] @ b` (500 × 300) 1.34 → 1.12 ms, `np.asarray(t[::3])` 163 → 1.1 µs;
  `t[2, 3]` 0.16 → 0.12 µs; `t[1:3] + 1` of 8 × 8 as before. The same bits. In C++, `tensor::sliced` gives the view,
  `tensor::origin()` its first element, and `strides()` (signed) the steps from it.

- **An element-wise operation reads a slice where it lies**: `t[::2] + 1`, `t[::2] * t[1::2]`, `t[::-1] - row`
  and the functions mapped element by element step through a slice's elements in place where each first copied them
  out; a transpose (its elements a row apart) is still copied out by blocks first. An operand against a scalar or a
  long row now shares that row out among the threads, where its axes run as one row took one thread. M1 Pro,
  1000 × 1000 rows of a 2000 × 1000 float64: one thread `t[::2] + 1` 551 → 258 µs, `t[::2] * t[1::2]` 1047 → 395 µs,
  `abs(t[::-1])` 1263 → 581 µs; eight threads `t[::2] + 1` 345 → 118 µs, a whole 1000 × 1000 `a + 1` 226 → 85 µs.
  8 × 8 as before. The same bits.

- **A narrow complex product on arm64** (`n·k` up to 1024: a tall matrix times a few columns) shares its rows out
  among the threads, each block its own split into real products, where neither that real product nor the copies of
  the parts took a thread. M1 Pro, eight threads: 4000 × 4 by 4 × 8 complex128 65 → 36 µs, 2000 × 16 by 16 × 16 72 →
  33 µs, 4000 × 16 by 16 × 1 88 → 49 µs; one thread as before. The same bits on any number of threads.
- **A tall product of a few columns on arm64** (by rows, up to 8 columns) takes threads from half the work it took:
  M1 Pro, eight threads, 4000 × 16 by 16 × 8 28 → 13 µs, 4000 × 64 by 64 × 2 58 → 26 µs, 200 × 200 by 200 × 8 14 →
  10 µs; GCC 14 alike. The same bits.
- **A product with a transpose reads it where it lies**: `a @ b.T`, `a.T @ b`, `a.T @ a`, `x @ a.T`, `a.T @ x` of
  Tensors run the kernels a column-major NumPy array takes, without copying the view. M1 Pro, one thread: `a @ b.T` of
  order 64 6.8 → 4.6 µs (float32 6.0 → 3.3), 4 × 1000 by 1000 × 1000 864 → 381 µs; `a.T @ b` of order 64 6.4 → 4.6 µs;
  `x @ a.T` of order 1000 373 → 57 µs; `a.T @ x` 223 → 69 µs; `a.T @ a` of order 512 616 → 362 µs. The same bits.
- **A product by a transpose read in place** (`dgemm_` and kin with `transb`, a Fortran-ordered NumPy right operand,
  `a @ b.T`): its slivers packed two rows of the transpose at a time, by 2 × 2 blocks of doubles; C written by the
  route itself rather than zeroed first, which cost a pass over C as long as a shallow product; one or two complex
  rows on arm64 by the rows of a copy, as a plain product runs them; and the transposing copies by square pieces,
  where rows a power of two of bytes apart evicted one another. One core, float64 of order 128: M1 Pro 31.0 → 25.7 µs,
  x86-64 AVX-512 61.1 → 51.7; float32 order 128 18.7 → 12.3 µs (M1 Pro); two complex128 rows by order 256 on arm64
  196 → 116 µs. Where a product runs gemm's plain loop, so does its transposed form (`by_rows` too), the same bits under
  GCC's default `-ffp-contract=fast` as well.
- **`np.asarray` and `np.from_dlpack` of a transpose** read it in the Tensor's buffer along its strides, read-only,
  where they copied it: 1000 × 1000 140 → 1.3 µs.
- **A Gram product `a @ a.T` or `a.T @ a`** of a column-major NumPy array (or a transpose) runs by its triangle from
  n²·k = 384³ on several threads (256³ on one), where any packed product did: from 128 to 320 the triangle, on one
  thread, cost up to 1.28 times the whole product on all of them. The same bits.
- **A permutation of a tensor's axes is a view**: `.T`, `.mT`, `transpose`, `swapaxes`, `moveaxis`,
  `matrix_transpose` and an `einsum` that only permutes (`"ijk->kij"`) read the elements where they lie, as NumPy's
  views do, where each copied them. The elements are copied out in the new order once, the first time an operation
  needs them so, and that copy is shared with the view's copies. M1 Pro: `.T` of 1000 × 1000 148 → 0.5 µs,
  `einsum("ijk->kij")` of 4 × 1000 × 30 26 → 0.5 µs, `t.T.T + 1` 546 → 125 µs. An operation on a view costs what it did
  on the copy, a few tenths of a µs more about 100 × 100 (`t.T + 1` 7.1 → 7.4 µs), until the operations read views
  where they lie. A transpose past 52 axes, refused before (an einsum spec's labels), is one too. The same bits.
  In C++, `tensor::transposed(axes)` (and `transposed()`, the axes reversed) gives the view, `tensor::contiguous()`
  says whether `data()` copies; `data()` is no longer `noexcept`, as a view's first call allocates its copy (a
  `std::bad_alloc`, `MemoryError` in Python, where it would have terminated the program).

### Fixed

- **`eig`, `eigvals`, `schur` and `hessenberg` of a real matrix whose reduction meets subnormal numbers**: the
  reflectors of the Hessenberg reduction and of the QR sweeps divided by `α − β` without scaling a tiny vector up
  first, as LAPACK's `dlarfg` does, and the inverse overflowed. A skew-symmetric tridiagonal matrix (central
  differences: zero diagonal, ±1 beside it) did not converge at 67 of 234 orders from 2 to 695 (the first, 23), and in
  6 more the eigenvalues came back NaN without an error; `hessenberg` of a matrix of scale 1e-310 came back NaN. Each
  converges now, and the bits of every other input are as before (the scale is an exact power of two, taken only
  below 2⁻⁵⁰⁰).
- **`svd(method="jacobi")` of a matrix of low rank or near the identity**: a column of rounding noise along an
  earlier one was normalised into `U` as it was (`ones((10, 7))`: `UᴴU` off the identity by 1); subnormal columns,
  whose cosine stops near their own spacing, kept the sweeps turning (`ones((25, 28))`), and so did inner products
  rounded past a bound of `ε` alone (`I` plus `1e-9` above the diagonal, order 200 and up), each to a `LinAlgError`.
  The bound is `√n ε`, as LAPACK's `dgesvj`, or the precision a subnormal column holds; a left vector off its
  predecessors is made orthogonal to them. 1 000 integer matrices of rank 1 and up: `U` and `V` orthonormal to
  `10⁻¹³`; 200 graded ones: the same singular values, to the bit.
- **`eigh(method="jacobi")` to rounding**: its sweeps stopped once the off-diagonal fell below `10⁻¹²` of the
  norm, four digits short (`min(i, j) + 1` of order 7: a residual of 3589 `ε ‖A‖`, the default method's 7). A pair now
  turns while its element passes `ε √|a_pp a_qq|`, Demmel and Veselić's bound: 3.4 `ε ‖A‖` there, each eigenvalue of
  a graded positive definite matrix to a few `ε` of itself.
- **`funm` of eigenvalues decades apart**: eigenvalues within a tenth of the largest modulus gathered under one
  circle of Cauchy's integral, which lost all to cancellation where they lay far apart in their own terms (`exp` of
  eigenvalues 0, −30 and −500: an error of 10¹⁰, SciPy's exact; `sqrt` of 1, 300 and 10⁵: 7 %). The attempts are now
  weighed by the recurrence's own estimate, not by SciPy's floor (which reads 1 wherever `T(0, 0)` is 0), and where
  clusters still leave it past the threshold, Parlett's recurrence with every eigenvalue apart is tried too: both
  exact. Its cost falls on those matrices alone.
- **`tanhm` of a Hermitian matrix** takes `V tanh(Λ) Vᴴ` from `eigh`: SciPy's quotient of exponentials lost all past a
  norm of 40 or so (a positive definite matrix of norm 76: a relative error of 3.6, SciPy's 21); now 2·10⁻¹⁵.
- **`quantile`, `nanquantile` and the percentiles of a float32 array at a float32 `q`** answer in float32, their indexes
  and interpolation in float32, as NumPy's (they were float64); `nanquantile` along an axis whose first slice holds NaNs
  alone answers in the array's dtype, every slice rounded to it, as NumPy's `apply_along_axis` does.
- **`expm` of a triangular matrix whose neighbouring diagonal entries lie far apart**: its exact superdiagonal,
  `e^{(a + c)/2} sinch((a − c)/2)`, overflowed `sinh` while the exponential underflowed past a gap of about 1420
  (`[[0, 1], [0, −1500]]`, `[[−10⁴, 10⁴], [0, 0]]`: NaN; `[[709, 1], [0, −745]]`: ∞), where SciPy's is exact. Past a half
  gap of 64 it is now `(e^a − e^c)/(a − c)`, each exponential divided by the gap first where that overflows: the three
  exact, and an answer past the largest double alone infinite.
- **An int64 tensor beside a Python int past 2⁵³**: the int was read as a float64, then as the tensor's int64, so
  `t == 2**60 + 1` held for the element `2**60`, and `maximum`, `minimum`, `clip`, `equal` and the comparisons
  answered in float64 (`clip(t, 0, 2**60 − 1)` gave `2**60`); `isin` read a list of Python ints as float64 too. Each is
  now read as int64, exactly, as NumPy's. An int past int64 compares as NumPy 2's does, the same answer for every
  element (`t == 2**70` false), where it raised `OverflowError`; arithmetic with one still raises it.
- **`eig(a, b)` with `a` or `b` zero**: its eigenvectors came back NaN without an error (SciPy's finite): the bound
  under which a pivot of `β S − α T` is raised (`ztgevc`'s `SMIN`) was 0 there, and each zero pivot divided 0 by 0. It
  is now at least the smallest normal number, as LAPACK's: unit vectors, `a v = 0` exactly where `a` is zero.
- **`full(shape, value)` with an array-like value** broadcasts it to `shape`, its dtype the Tensor's by default, as
  NumPy's (`full((2, 2), [1, 2])`), where it raised `SystemError`: the binding asked a second conversion of the value
  while the first's error was set.
- **`sinhm` and `tanhm` of a matrix of small norm**: `(e^A − e^{−A})/2` cancels, and a norm of 10⁻⁹ lost 8 digits
  (SciPy's formula, and its error). Where `‖A‖₁ ≤ 1` the sine is now its series `A + A³/3! + …`: 10⁻¹⁵ there.
- **`percentile` and `nanpercentile` at a float32 `q`** divide it by 100 in float32, as NumPy's `true_divide`, and so
  answer as `quantile` does (in float32 for a float32 array; NumPy's bits for a float64 one), where the division in
  float64 gave float64 and, beside a float64 array, other last bits.
- **`tanhm` of a matrix Hermitian to rounding** (`Q Λ Qᵀ` computed in floating point, its entries within `8 n ε
  max|A|` of their transposes') takes its Hermitian part by its eigenvalues too, where the exponentials' quotient lost
  all (norm 76: 0.36): 2·10⁻¹⁵. A Hermitian path to the bit alone had missed it.
- **`svd(method="jacobi")` of a matrix of rank 1 from order 160, and in float32**: its columns lie along each other
  to rounding, and what a rotation left of one was that rounding, along the other again, which the sweeps took a few
  digits at a time (`ones((200, 200))`: past 60 sweeps, a `LinAlgError`); a column a rotation leaves with nothing past
  `64 √n ε` of its norm is now set to 0. The zero columns' left vectors are completed in `n³` (they cost `n⁴`: order
  256, 3.9 → 0.12 s), and so are the left vectors off their predecessors past `64 √n ε` (made orthogonal to them
  before: what is left of such a column is rounding), and a float32 matrix's thresholds are float32's
  (`ones((10, 7))` did not converge).
  `ones((256, 256))` and `(400, 300)` in 0.12 and 0.19 s; graded matrices' singular values the same to the bit.
- **`funm` of a tight pair beside an eigenvalue 30 away, the largest past 5000** (`exp` of eigenvalues 0, −10⁻¹², −30,
  −5000): neither relative bound parted −30 from the pair, and Parlett's recurrence divided by 10⁻¹² (2·10⁻⁶, as SciPy's).
  Where those attempts leave the estimate past its threshold, Davies and Higham's own bound of 0.1 is tried too:
  10⁻¹⁷.
- **`release_memory` under a sanitizer**: its workers trim glibc's allocator at once, and where nothing had used that
  allocator yet (AddressSanitizer replaces `malloc`) the first trim set its arenas up on several threads together; one
  read them half set and crashed (196 runs of 300 under ASan). The calling thread trims first: none of 300.

## 2026.11.15 — 2026-11-14

### Changed

- **A matrix of short rows times a vector**: the rows' remainders past the vectors' blocks summed four rows side by
  side, each in its order, and no empty block reduced. One M1 Pro core: 1000 × 4 float64 2.42 → 1.15 µs (NumPy 1.13),
  191 × 13 float32 1.67 → 0.84 µs (NumPy 0.70), 749 × 11 float64 2.06 → 1.67 µs. The same bits.
- **A float64 vector times a matrix on arm64**: a block of the result held in registers through every row of the
  matrix, where each row read and wrote the whole result. M1 Pro, one core: 406 × 583 50.5 → 35.9 µs, 1000 × 1000 215
  → 167 µs, 64 × 2000 24.3 → 16.2 µs; eight threads, 1000 × 1000 133 → 90 µs (NumPy 112). The same bits.
- **A float64 product of few rows the AMX declines** runs the plain loop the NEON tile chooses, where the AMX path
  packed it for that tile: one M1 Pro core, 8 to 15 rows at a depth of 8 to 64, 0.34 to 0.74 of the time (8 × 8 by 8
  × 1000 2.9× faster). The same bits.
- **The singular values of a matrix under 1.25 times as tall as wide** (or wide as tall), of an order under 128,
  from its own bidiagonal, where a QR factorisation came first, as LAPACK's dgesdd does near the square. One M1 Pro
  core: 39 × 40 80.5 → 57.3 µs (NumPy 51), complex 221 → 150 µs; 50 × 60 136 → 109 µs; 120 × 127 913 → 794 µs. Within
  a few ulps of the values through the QR factorisation.
- **A complex product of one or two rows on arm64**, each row by `gemm_split`'s chains read where the operands lie,
  where their parts were copied into four real products. M1 Pro, one core: 2 × 610 by 610 × 2 7.97 → 3.35 µs, by 610 ×
  300 95 → 77 µs; eight cores, 2 × 2000 by 2000 × 2000 6.3 → 2.1 ms; `lstsq` of a complex 610 × 2 50.8 → 43.2 µs. The
  same bits.

### Fixed

- **`log1p` of a complex zero** is that zero, its signs kept (`-0 + 0j` gives `-0 + 0j`), as `log1p` of a real −0,
  where the real part was +0; and **of a complex number whose `|1 + z|` passes the largest finite value** is finite,
  `log(1 + z)` scaled as `log` scales (`1.5e308 + 1.5e308j`: 709.95 + 0.785j), where it was infinite, as NumPy's.

## 2026.11.14 — 2026-11-13

### Changed

- **`exp`, `expm1`, `tanh` and `arctan` of float64 in vectors on x86-64 with GCC** (the Linux wheels), where GCC kept
  each loop of them scalar: a choice between a computed value and the argument is a mask of their bits, which GCC
  does not turn into a branch around the computation, and `arctan` reads its table's point without a conversion AVX2
  lacks. 10^6 values in [-5, 5] on one core (AVX2 and FMA): `exp` 8.3 → 4.4 ms, `expm1` 12.3 → 5.8 ms, `tanh` 18.7 →
  6.6 ms, `arctan` 16.3 → 5.4 ms; with Clang (the macOS x86-64 wheels), `tanh` 18.4 → 6.7 ms and `arctan` 19.3 → 5.4
  ms. The same bits.

- **`tril`, `triu`, `tri`, `diag` of a vector, `tril_indices` and `triu_indices` in C++** (`numerical::triangle`,
  `numerical::triangle_indices` and `numerical::diag`, new): each row's kept part copied and the rest zeroed, on the
  threads, where a matrix of each element's diagonal and a mask of its size were built first. On M1 Pro, `tril` of
  2000 × 2000 2.5 → 0.36 ms, `diag` of 2000 values 3.4 → 0.16 ms, `tril_indices(2000)` 2.4 → 0.25 ms. The same values.
- **`count_nonzero` without an axis on the threads** (C++ `numerical::count_nonzero(t)`, new): 10^6 float64 0.16 →
  0.045 ms. **`bincount` and `histogram` without weights** count on the threads, each part into bins of its own, where
  the elements outnumber the bins: 10^6 values, `histogram` of 100 bins 2.4 → 0.95 ms, `bincount` of 1000 0.93 → 0.71
  ms. The same counts.
- **`lexsort` and `unique` along an axis** sort the order by each key where the key lies (C++ `numerical::argsort_by`,
  new: an order's lines sorted stably by a key's elements they index, by the bits for reals and int64), where each key
  was gathered into the order, argsorted, and the order gathered again. On M1 Pro, `lexsort` of three keys of 10^6
  int64 16.3 → 12.4 ms (NumPy 392 ms), of three 2000 × 500 along the first axis 11.3 → 7.2 ms; `unique` of 200000
  rows of 4 along the first axis 11.7 → 8.2 ms (NumPy 171 ms). The same indices.
- **`sinh`, `cosh` and `exp2` of float64 in vectors** (C++ `numerical::sinh`, `numerical::cosh` and `numerical::exp2`,
  new, and NumPy's on a Tensor), on `exp`'s table: sinh = (d − u)/2 and cosh = (d + u)/2 of d = expm1(|x|) + 1 and u =
  1/d as pairs, exact where d − u cancels near 0 and finite up to their own overflow past 710.47 (where e^x alone
  overflows from 709.78); 2^x reduced exactly, and exact at every integer. Within 0.503, 0.501 and 0.506 ulp of the
  exact value (Apple's libm 0.526, 0.521 and 0.512); the same bits on every processor with FMA. 10^6 values on one
  core, x86-64 (AVX2 and FMA, GCC): `sinh` 17.9 → 6.1 ms, `cosh` 6.7 → 6.0 ms, `exp2` 3.5 → 2.9 ms; M1 Pro: `exp2`
  2.37 → 1.80 ms, while `sinh` and `cosh` cost 8 to 11 % more there than Apple's libm on one core (4.2 → 4.7 ms) and
  the same on all of them (0.9 ms).
- **`log1p` of float64 in vectors** (C++ `numerical::log1p`, new, and NumPy's on a Tensor), by a table of ln(k/128):
  1 + x as a pair, so that near 0 its rounding error enters r exactly, and the sum of e ln 2, the table's entry and r −
  r²/2 kept exact. Within 0.5001 ulp of the exact value (Apple's libm 0.666 near 0), x itself under 2^-54; the same
  bits on every processor with FMA. 10^6 values in [-0.9, 5] on one core, x86-64 (AVX2 and FMA): GCC 11.3 → 6.3 ms,
  Clang 11.6 → 5.5 ms; M1 Pro the same as Apple's libm (4.8 → 4.95 ms). `log` keeps the C library's, faster on M1.
- **`interp` on the threads where `xp` is non-decreasing and holds no NaN**: NumPy's search starts from the previous
  point's interval, and finds the same one from any start only there, so past 4096 points each part searches from the
  first; elsewhere one pass, NumPy's indices. On M1 Pro, 10^6 points over 1000 knots 47.2 → 7.3 ms (NumPy 51.7 ms),
  10^6 sorted points 3.46 → 0.78 ms. The same values.
- **`correlate` and `convolve` by blocks of 16 lags**: where `v` lies within `a`, the block's sums go through `v`'s
  terms together, in vectors, each lag's sum still in `v`'s order; the lags at the ends one by one. On M1 Pro, 10^6 ×
  200 (`valid`) 21.5 → 3.1 ms (NumPy 28.2 ms), 10^5 × 50 (`full`) 0.47 → 0.10 ms (NumPy 0.99 ms); x86-64 (AVX2 and
  FMA, GCC), 10^6 × 200 18.0 → 1.4 ms. The same bits.
- **int64 through `@`, `matmul`, `dot`, `inner`, `vdot`, `tensordot` and `einsum`**, as NumPy's integers: an int64
  result, each sum and product wrapped modulo 2^64, where these raised `TypeError` (convert first). An int64 operand
  beside a float64 one is promoted, as before. `conj` of int64 is its own elements, as NumPy's. Their tile in vectors
  and the conversion to the unsigned type on the threads: on M1 Pro, `dot` of 10^6 0.33 ms (NumPy 0.35), `@` of order
  64 0.054 ms (NumPy 0.09), of order 300 1.07 ms (NumPy 9.5).
- **The complex elementary functions NumPy has and this module lacked**: `arcsin`, `arccos`, `arctan`, `arcsinh`,
  `arccosh`, `arctanh`, `sinh`, `cosh`, `log2`, `log10`, `exp2`, `expm1` and `log1p` of complex128 and complex64,
  where they raised `TypeError`. The inverse ones are glibc's (`casin`, `cacos`, `catan`, `casinh`, `cacosh`,
  `catanh`), the same bits as glibc 2.41 over 200,000 drawn and special values, NumPy's on Linux; `log2`, `log10`,
  `exp2` and `expm1` are NumPy's formulas over glibc's `clog` and `cexp`, the same bits too (`expm1`'s sine and
  cosine called apart, as NumPy's: the `sincosf` a compiler fuses them into strays by an ulp under glibc 2.28, the
  manylinux wheels', at 29 of 200,000 values), but `expm1` past exp's overflow `exp(z) − 1`, where NumPy's is NaN at +inf + 0i and infinite at 710.2 + 0.1i. `log1p` keeps a small
  number's digits and those about the circle |1 + z| = 1 (|1 + z|² − 1 in double-double), within 3.4 ulp, where
  NumPy's `log(hypot(1 + re, im))` is 0 below ε and loses millions of ulp there. C++
  `numerical::detail::complex_asin`, `complex_acos`, `complex_atan`, `complex_asinh`, `complex_acosh`,
  `complex_log1p`, `complex_log2`, `complex_log10`, `complex_exp2`, `complex_expm1` (new). `sign` of a complex number
  in one pass (11.5 → 0.75 ms over 10^6, NumPy 2.6 ms), and every one of them reads a complex NumPy array where it
  lies.

### Fixed

- **C++ `numerical::matmul` and `numerical::einsum` of a signed integer type** wrap an overflow modulo 2ⁿ, computed
  in the unsigned type, where the signed products and sums were undefined behaviour (UBSan traps them).
- **`tri`, `tril_indices` and `triu_indices` of a negative extent** are empty, as NumPy's, where they raised.

## 2026.11.13 — 2026-11-11

### Fixed

- **`lexsort` of a 1-D array** (numbers as keys) is the number 0 along the axis -1 or 0, and of an empty one a
  `TypeError`, as NumPy's, where both raised; an axis that is not an integer (None) raises `TypeError`, as NumPy's,
  where `lexsort` sorted every element. **`argsort` of a number** is `[0]`, as NumPy's, where it raised `AxisError`.

### Changed

- **`expm1` of float64 in vectors** (C++ `numerical::expm1`, new, and NumPy's `expm1` on a Tensor): `exp`'s table of
  2^(j/128), its leading sums exact, within 0.503 ulp of the exact value (the C library's 0.6 or so), the same bits
  on every processor with FMA; 10^6 values in [-5, 5] 1.33 → 0.56 ms on all cores, 7.3 → 2.9 ms on one (NumPy's
  7.8 ms; M1 Pro). The last bit differs from NumPy's in some 0.2 % of the values (see the differences from NumPy).
- **`tanh` of float64 in vectors** (C++ `numerical::tanh` of a double tensor, and NumPy's `tanh` on a Tensor):
  t/(t + 2) of t = `expm1`(2|x|) in two parts, its sum and quotient corrected exactly, within 0.502 ulp of the exact
  value (NumPy's 1.1 ulp, the C library's 0.59), the same bits on every processor with FMA; 10^6 values in [-5, 5]
  7.5 → 4.0 ms on one core, 1.34 → 0.73 ms on all (NumPy's 3.7 ms; M1 Pro).
- **`arctan` of float64 in vectors** (C++ `numerical::atan`, new, and NumPy's `arctan` on a Tensor): a table of
  atan(k/64), the remainder's series to t^11 and the leading sums exact, within 0.501 ulp of the exact value (macOS's
  C library 0.86), the same bits on every processor with FMA; 10^6 values in [-5, 5] 2.05 → 0.66 ms on all cores,
  11.8 → 3.6 ms on one (NumPy's 12.1 ms; M1 Pro).

## 2026.11.12 — 2026-11-11

### Added

- **`initial=` for `sum` and `prod`, and for the `sum`, `prod`, `max` and `min` methods** (which `numpy.sum(t,
  initial=…)` calls), as NumPy's: cast to the reduction's dtype, alone over no element; `prod`'s first factor, to
  NumPy's bits; `sum`'s start, to NumPy's bits where the reduced axes are the last ones and along another axis below
  8 terms, each longer column summed pairwise from it (see the differences from NumPy).

### Fixed

- **`initial=None` is no `initial`** for `max` and `min`, as NumPy's, where it was refused; a complex `initial` for a
  real reduction raises `TypeError`, as NumPy's, where it raised `numerical.error`.

### Changed

- **A reduction of every element of a Tensor** goes to the native one at once, where it resolved its axes first:
  `sum`, `mean`, `any` and `all` of 8 float64 elements 0.66 → 0.31 µs, `max` and `min` 0.76 → 0.33 µs, `prod` 0.44 →
  0.36 µs, the methods alike (`t.sum()` 0.70 → 0.37 µs; NumPy's `a.sum()` 0.91 µs), the same answers (M1 Pro).

## 2026.11.11 — 2026-11-11

### Fixed

- **`polyval` of coefficients of rank 2 and more**, as NumPy's: a polynomial per element along the first axis,
  broadcast against `x`, where it raised for anything but a vector of coefficients.
- **A NumPy bool array or a list of bools beside a float32 or complex64 Tensor keeps single precision**, as NumPy's:
  `t + mask`, `add`, `divide`, `maximum`, `hypot`, `arctan2`, `remainder`, `matmul` and the other binary functions
  read it as float64 first and answered float64 or complex128. Beside a bool it is still read as float64.
- **`column_stack` of numbers**, as NumPy's: a number is a column of one, where it raised `IndexError`.

### Changed

- **A Tensor operator beside a NumPy array or a list of the same dtype** reads it and computes, where it went through
  the promotion of two dtypes first: `t + a` of 8 float64 elements 2.2 → 1.1 µs (M1 Pro), the same bits.
- **The joins of Tensors of one dtype**: the promotion of a single dtype at once, the stacking functions' reshapes
  native and their promotion done once: two 2 × 3 float64 Tensors `concatenate` 2.0 → 1.3 µs, `stack` 3.9 → 1.8 µs,
  `dstack` 6.0 → 2.5 µs, two vectors of 3 `vstack` and `column_stack` 5.2 → 1.9 µs, `hstack` 3.4 → 1.4 µs, `atleast_2d`
  1.2 → 0.6 µs (M1 Pro).

## 2026.11.10 — 2026-11-10

### Announced for 2026.12.0

- **NumPy's argument order and names**: `sum`, `mean` and `prod` will take `a, axis, dtype, out, keepdims` (where the
  third argument is `keepdims` today: pass `keepdims` by name); `max`, `min`, `any`, `all` and `ptp` `a, axis, out,
  keepdims`; `var` and `std` `out` before `ddof`; `take` `out` before `mode`; the `*_like` functions `order` and
  `subok` before `shape`. NumPy's names: `full(shape, fill_value)`, `array_equal(a1, a2)`, `empty_like(prototype)`,
  `asarray(a)`, `real(val)`, `imag(val)`, `tensordot(a, b, axes)`.

### Changed

- **`exp` of float64 in vectors**: NumericAL's own, a table of 2^(j/128) and a polynomial in fused multiply-adds,
  within 0.506 ulp of the exact value and the same bits on every processor with FMA (C++ `numerical::exp` and the
  binding). 10⁶ values on one arm64 core 6.1 → 1.8 ms (NumPy's: 6.1), on all of them 0.31 ms. Its last bit differs
  from the C library's, which NumPy's is, in some 0.2 % of the values; a subnormal or zero result is the C library's,
  as is every one on an x86-64 processor without FMA and in a build by MSVC.

### Added

- **`make python-sanitize`**, run by CI on Linux: the binding's suite, and a few cases of the NumPy and edge fuzzers,
  under AddressSanitizer and UndefinedBehaviorSanitizer (GCC), where the C++ suite alone ran under them.

## 2026.11.9 — 2026-11-09

### Added

- **`reshape(copy=)`**, NumPy 2.1's and the array API's keyword: the elements shared whatever it asks, as a Tensor
  is never written into.
- **NumPy's keywords a call for it passes**: `einsum(optimize=)` (taken, not followed: the order here is chosen by
  the extents), `diff(prepend=, append=)`, `initial=` for `max`, `min`, `nanmax` and `nanmin` (cast to the
  reduction's dtype, alone over no element), `dtype=` for `concatenate`, `stack`, `cumsum` and `cumprod`, and
  `correction=` for `nanvar` and `nanstd`, each to NumPy's bits. `sum` and `prod` take no `initial` yet: NumPy starts
  each block of its pairwise sum from it, which a sum and an addition after would not round as it does.

### Fixed

- **A Tensor's rank is at most 64, as NumPy's** (`ValueError` past it, from nested lists, shapes and reshapes;
  `__array_namespace_info__` says so): a nested list of some thousands of levels overflowed the stack of its
  reading and killed the process (4 000 on a thread of 256 KiB, 100 000 on the main one), a list that holds itself
  was walked forever, and `tolist` and `repr` of a Tensor of such a rank overflowed too.
- **Each C++ header compiles alone, and clean under `-Wsign-conversion` and `-Wdouble-promotion`**: `tensor.hpp`
  (and `tensor_ops.hpp`, `fft.hpp`, `fft_kernels.hpp` through it) took a constant from a header it does not include,
  and compiled only behind `numerical.hpp`; five implicit conversions warned in a consumer's strict build, which
  `-Werror` stopped. The commit gate now compiles each header alone with Clang and GCC.
- **A call in NumPy's argument order raises where it answered wrong in silence**: `sum(a, 0, np.float32)` (and
  `mean`, `prod`, `max`…) took the dtype for `keepdims`, keeping the axis and leaving the dtype; a dtype there is now
  a `TypeError` that names `dtype=`, and `var(a, 0, None, None, 1)` (NumPy's `out` fourth, here `ddof`) one that
  names `ddof=`.
- **An axis out of range raises `numerical.AxisError`**, a `ValueError` and an `IndexError` as NumPy's
  `numpy.exceptions.AxisError`, which it also is where NumPy is loaded. It was a private `ValueError` subclass in
  some 50 functions (a plain `ValueError` in `concatenate`, `stack` and `append`), which `except IndexError` or
  `except np.exceptions.AxisError` let through. A zero step of `arange` is also a `ZeroDivisionError`, as NumPy's.

## 2026.11.8 — 2026-11-07

### Added

- **The array API standard's keywords**, with `__array_api_version__` (2024.12): `device` on `asarray`, `astype`
  and the creation functions (`zeros`, `ones`, `full`, `eye`, `arange` and the `*_like` ones), the CPU's alone;
  `copy` on `asarray` (`False` refused where the elements must be copied) and `astype`; `dtype` on `sum`, `mean`
  and `prod` (the elements converted to it first, as on `max`, `min`, `any` and `all` now); `correction` on `var`
  and `std`; `descending` on `sort` and `argsort` (equal elements in their order, NaNs first); `min` and `max` on
  `clip`, which with neither bound now gives the elements as NumPy 2.1's does. NumPy 2 shares `correction`, `min`,
  `max` and the creation functions' `device`. SciPy in array API mode answers a Tensor in 11 of 21 of its functions
  tried, from 8; the rest write into their input or want a 0-d result.
- **`sign` of a complex number**, `z / |z|`, as NumPy 2's and the standard's, to NumPy's bits.
- **`Tensor.argpartition`, `choose`, `compress`, `repeat` and `take`**, NumPy's methods of those names (their
  arguments in NumPy's order: `compress`'s condition first, `take`'s `out` before `mode`).

### Changed

- **`take` reads each index once, natively**: its bounds, its mode (raise, wrap, clip) and its copies in one kernel
  on the threads, where the indexing it went through took five passes. 10⁶ float64 at 10⁶ indices: 3.4 → 2.2 ms on
  arm64 (NumPy's: 4.1).
- **`sort` and `argsort` of a long line run each pass of their radix sort among the threads** (float64, float32,
  int64): each thread counts and moves its part of the keys, its part's places after the earlier parts', so the
  bits are the one-thread sort's, where the threads sorted pieces and merged them in rounds, the last on one
  thread. Each byte's counts come in the read that makes the keys. 10⁶ float64: `sort` 12 → 5.7 ms on arm64
  (NumPy's: 37) and 20 → 11 ms on four x86-64 threads; `argsort` 39 → 9.5 ms (NumPy's stable one: 101) and 39 →
  22 ms.

### Fixed

- **`cbrt` within half an ulp**: C's cube root, up to 3 ulps off in glibc's (0.73 in macOS's), then one Newton step
  on a residual that two fused products give to the bit; no draw of 360 000 over every binade, the subnormals
  included, misrounded.
- **A dtype given to `Tensor.sum` or `Tensor.mean` (as `numpy.sum(t, dtype=…)` passes it) is the one the elements
  accumulate in**, as NumPy's: a float32 tensor's sum in float64 added the float32 sum's rounding, which was only
  converted.
- **`__dlpack__` exports DLPack 1.0, read-only**: for a consumer's `max_version` (1, 0) or later, a versioned
  capsule of the tensor's buffer whose read-only flag is set (a private, writable copy for `copy=True`); for an
  earlier consumer, which that flag cannot reach, a private copy (`copy=False` raises `BufferError`). The capsule
  was always a legacy one of the buffer, which a consumer such as PyTorch could write through to the tensor and to
  every copy and reshape sharing its elements. `dl_device` other than the CPU raises `BufferError`.
- **`geomspace` within 3 ulps of the exact values**, where it took NumPy's `10 ** y` between the `log10` of its ends,
  whose roundings grow with them: up to 1500 ulps over 10^±300. Element k is now `start^s · stop^t`, s and t the
  exponents `(d − k)/d` and `k/d`, times what their roundings left out; its values leave NumPy's bits wherever
  NumPy's are that far.

## 2026.11.7 — 2026-11-06

### Announced for 2026.12.0

Beside the changes announced already (integers read as int64, Python 3.11, `-ffp-contract=off`), December's first
release brings:
- **A bool's sum and product as int64**, as NumPy's (`sum`, `prod`, `cumsum`, `cumprod` and their `nan` and
  `cumulative_` forms, `trace`), where they are float64.
- **`eye(N, M=None, k=0, dtype=float)`**, NumPy's signature: its second positional argument the columns, where it is
  the dtype today (`eye(3, dtype="float32")` works either way).
- **`diagonal` and `trace` at the root as NumPy's root ones**, of the axes 0 and 1 where they take the last two
  (`numpy.linalg`'s, which `numerical.linalg.diagonal` and `numerical.linalg.trace` keep).

### Changed

- **Tensors share their elements**, immutable once built: a copy and a reshape hold the one buffer (C++
  `tensor::reshaped`, which `reshape` returns), where each copied it. `reshape` of 10⁶ elements 196 → 0.8 µs, and the
  functions built on it (`ravel`, the reductions over several axes, the quantiles' moved axes) without that copy.
- **`argsort` of float64, float32 and int64** orders a line of 256 elements or more by its bits (the keys and their
  indices together, a byte at a time; the NaNs set apart first and both zeros one key, so that equal elements keep
  their indices' order): the stable sort's indices. 10⁶ float64 55 → 39 ms (NumPy's stable sort: 100). `unique`'s
  inverse inverts its permutation in one pass where it sorted it again: 10⁶ int64 79 → 43 ms (NumPy: 52).
- **`histogram` over equal bins counts natively** (its loop over blocks of 65,536 values in one pass: the same bins
  and NumPy's order of the weights' sums, in the dtypes its arithmetic gives), where it ran some thirty operations a
  block: 10⁶ values in 50 bins 24 → 2.1 ms (NumPy: 6.5), with weights 2.3 ms (NumPy: 6.8).
- **`broadcast_to` copies natively** (C++ `broadcast_to`: each row copied or filled with its one element, on the
  threads), where it selected through a mask: 1000 × 1000 from a row 0.43 → 0.077 ms (NumPy's copy of its view:
  0.64); `repeat` 2.96 → 0.54 ms (NumPy: 0.78) and `tile` 0.30 → 0.21 ms, which broadcast.
- **Indexing by integers, slices and an ellipsis runs natively** (`Tensor.__getitem__`), the other keys through the
  Python indexing as before: `t[1:]` of a small tensor 1.4 → 0.23 µs, `t[1]` 1.3 → 0.16 µs, `m[..., 1]` 3.6 →
  0.25 µs.

### Fixed

- **A key of no index type** (`t[0.5]`, `t["a"]`) raises NumPy's IndexError, where it raised TypeError.

## 2026.11.6 — 2026-11-05

### Fixed

- **`var` and `std` of float32** divide and take the root in float32, as NumPy's: a full reduction did its last step
  in double precision (`var` of 1,001 float32 values: 971801.1908… where NumPy answers 971801.1875).
- **`ptp` of int64** wraps modulo 2⁶⁴ as NumPy's (`ptp([INT64_MIN, INT64_MAX])` is −1); without an axis it answered
  the exact difference, past int64.
- **`corrcoef` of a constant variable** is NaN, as NumPy's; it raised ZeroDivisionError.
- **`nanquantile` and `nanpercentile` of nothing** answer NumPy's `nanmean` of it (NaN, whatever `q`); they raised
  IndexError. **`quantile` of no float** raises IndexError whatever `q`, as NumPy's.
- **`setdiff1d` of int64 against floats** keeps INT64_MIN beside INT64_MIN + 1: the two met in float64, where the
  sort of both arrays together took one for the other.
- **`polymul`** drops its operands' leading zeros, as NumPy's `poly1d`; **`roots`** answers real roots in a real
  dtype where all are real and the polynomial is, as NumPy's.
- **`arange`** starts at its very start (`arange(-0.0, 3, 0.5)[0]` is −0.0) and holds `start + step` second, as
  NumPy's; its other elements are fused or rounded as NumPy's wheel beside computes them (fused on macOS arm64
  alone), which the binding measures.
- **`take`** checks its indices as NumPy's: none where the other axes are empty, all of them otherwise; "wrap" from an
  empty axis raises IndexError, where NumPy's loop never ends (numpy/numpy#11677). `compress` follows it.
- **`tril` and `triu` of int64** stay int64; **`isclose` of int64** compares in float64, as NumPy's (a difference
  wrapped: `isclose(-INT64_MAX, INT64_MAX)` was True); **`bincount` of nothing** is int64 with weights too, and
  `polydiv` of an empty polynomial raises IndexError, as NumPy's; **`correlate` and `convolve` of bools** answer
  bools, as NumPy's, where they raised.

### Added

- **`array_equal(…, equal_nan=True)`**, as NumPy's.
- **The array API's namespace**: a Tensor's `__array_namespace__()` is `numerical` (so `array_api_compat` and the
  array API support of SciPy and scikit-learn find it), with `isdtype`, `result_type`, `can_cast`, `empty`,
  `from_dlpack` and `__array_namespace_info__()`, as the standard's 2024.12 revision and NumPy's.
- **The integers' bit operations**: `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert` (`bitwise_not`,
  `bitwise_invert`), `left_shift` and `right_shift` (with their array API names), `gcd`, `lcm` and
  `bitwise_count`, and a Tensor's `&`, `|`, `^`, `~`, `<<` and `>>` on int64, as NumPy's: shifts by 64 places or
  more give 0 (−1 to the right of a negative number), INT64_MIN's magnitude wraps.
- **More of NumPy's root**: `array` (`ndmin`), `asanyarray`, `ascontiguousarray`, `exp2`, `ldexp`, `frexp`, `modf`,
  `spacing`, `fix`, `sinc`, `lexsort`, `partition` and `argpartition` (a sort, one of the arrangements NumPy allows),
  `apply_along_axis`, `fromfunction`, `fromiter`, `rollaxis`, `real_if_close`, `sort_complex`, `array_equiv` and
  `resize`, as NumPy's.

### Changed

- **`median`, `nanmedian` and the quantiles select** their elements (`std::nth_element`, then the zero or the NaN of
  the same rank in the line's order, which a stable sort would have put there: the same bits) where they sorted each
  line: `median` of 10⁶ 104 → 11 ms (NumPy: 10), of 1,000 lines of 1,000 3 ms (NumPy: 10, `nanmedian` 18). More
  than eight positions a line are still read from a sort.
- **`lstsq` of float32 and complex64** keeps its QR solution where the bound on R's smallest singular value is too
  loose for single precision's coarse cutoff: R's own singular values (computed for the answer anyway) decide the
  rank, the decomposition answering where one of them comes within the margin. float32 1,000 × 500 to 2,000 × 1,000
  as fast as float64 (2,000 × 1,000: 284 → 166 ms), as accurate (rounded to float32, NumPy's in these tests).
- **`sort` of float64, float32 and int64** sorts a line of 256 elements or more by its bits, a byte at a time (a
  stable counting sort each), the NaNs set apart first and the zeros' signs then rewritten in their order: the same
  bits as the stable sort. 10⁶ float64 on one thread of an x86-64 processor 77 → 24 ms (NumPy: 11), on four 27 →
  18 ms; `unique`, `isin` and the set functions, which sort, follow.
- **`nonzero`** writes its indices without a branch and without a division by element (each chunk walks them as an
  odometer): 10⁶ elements, half of them zeros, on one thread of an x86-64 processor 10.5 → 3.8 ms (NumPy: 6.6), of a
  1,000 × 1,000 matrix 17 → 5.3 ms (NumPy: 9.1).
- **`take` and indexing by an int64 Tensor** run natively: `take` of 10⁶ indices 947 → 4.4 ms (NumPy: 5.5), `t[i]`
  83 → 3.2 ms; `isin` and `histogram`, which index so, follow.

### Development

- **`fuzz/npdiff.py`** (`make fuzz-numpy`): NumPy's functions composed in Python against NumPy on drawn values, shapes
  and options, 25 families; a fixed seed before each push, a fresh one before each release and every week. The
  weekly long fuzz takes 3.5 hours at most per architecture, so that its five campaigns fit the job's limit.

## 2026.11.5 — 2026-11-04

### Fixed

- **A sum of complex numbers** (`sum`, `mean` and those built on them) has NumPy's bits from four terms on: NumPy
  sums their parts side by side, four partial sums and blocks of 64 where a real's are eight and 128; the sums took
  the real tree.
- **`diag` of an int64 vector** is int64, as NumPy's; it was float64.
- **`prod` and `cumprod` of complex numbers** multiply as NumPy's loops do, with no infinity recovered from a NaN
  (`(inf − inf·j) · 3` is NaN, where C's Annex G kept the infinities) and each product's multiply-adds fused as
  NumPy's loop for it fuses them, which the binding measures beside the NumPy it imports: its reduction loop along an
  axis nothing follows and for a running product past two elements (rounded on Linux, fused on macOS, fused on its
  other product of the imaginary part on Windows from NumPy 2.5), its vector loop between slices.

### Added

- **`insert` and `delete`**, as NumPy's: a slice, an index, indices or a mask along an axis (of the flattened array
  by default), the values cast to the array's dtype, NumPy's errors; `insert` before a list of bools inserts before
  its true positions, where NumPy 2.4 raises AttributeError.
- **Weighted quantiles**: `quantile`, `percentile`, `nanquantile` and `nanpercentile` take `weights` for the method
  "inverted_cdf", as NumPy 2.4 (its errors for negative, NaN, infinite or all-zero weights); `nanquantile` takes
  weights of the axis's shape, where NumPy raises IndexError (numpy/numpy#29709).
- **`numerical.linalg`**: `numpy.linalg`'s names (the array API's `xp.linalg`), the root's functions; its `cross`
  and `outer` take `numpy.linalg`'s operands alone.
- **`cross` and `outer` at the root as NumPy's root ones**: `cross` takes `axisa`, `axisb` and `axisc` (3-vectors
  alone, as NumPy 2.5's); `outer` flattens its operands, where it raised before.
- **More of NumPy's root**: `add`, `subtract`, `multiply`, `reciprocal` (a complex one by NumPy's steps), `fabs`,
  `signbit`, `isposinf`, `isneginf`, `iscomplex`, `isreal`, `iscomplexobj`, `isrealobj`, `isscalar`, `shape`,
  `ndim`, `size`, `tri`, `tril_indices`, `triu_indices` (and `…_from`), `diag_indices` (and `…_from`), `meshgrid`,
  and the array API's names `acos`, `asin`, `atan`, `acosh`, `asinh`, `atanh`, `pow`, `permute_dims`, with
  `amax` and `amin`.
- **`linspace` as NumPy's in full**: `endpoint`, `retstep`, `dtype`, `axis`, and tensors of starts and stops, by
  NumPy's steps; `logspace` and `geomspace` (real), `identity`, `vander`.
- **Sets and bins**: `unique` (its index, inverse and counts, `equal_nan`, `axis`), `unique_values`,
  `unique_counts`, `unique_inverse`, `unique_all`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `isin` and
  `digitize`, as NumPy's.
- **More array functions**: `cumulative_sum` and `cumulative_prod` (`include_initial`), `unstack`, `matvec`,
  `vecmat`, `ediff1d`, `trim_zeros` and `select`.
- **The array API's names**: `pi`, `e`, `inf`, `nan`, `newaxis`, the dtype names (`numerical.float64 ==
  "float64"`, a Tensor's dtype), `finfo` and `iinfo`, as NumPy's.
- **Calculus, grids and signals**: `trapezoid`, `gradient` (second-order inside, first- or second-order ends,
  spacings by axis), `diagflat`, `indices`, `ix_`, `ravel_multi_index`, `unravel_index`, `correlate` and `convolve`,
  as NumPy's; `fft.next_fast_len`, as SciPy's.
- **Interpolation, polynomials, windows and selections**: `interp` (NumPy's loop, its search and its fused or rounded
  line as NumPy's wheel computes it beside), `polyval`, `polyfit`, `polyder`, `polyint`, `polyadd`, `polysub`,
  `polymul`, `polydiv`, `roots`, the windows `hamming`, `hanning`, `blackman`, `bartlett` and `kaiser` with `i0`,
  `histogramdd` and `histogram2d`, `compress`, `extract` and `choose`, as NumPy's.
- **`bincount`, `histogram` and `histogram_bin_edges`**, as NumPy's by its steps: equal bins (a count, or one of
  its eight estimators) or given edges, weights (their sums in NumPy's order), densities.

### Changed

- **Faster, the same answers**: a complex `reciprocal` in one native pass (NumPy's loop, fused as NumPy's, to the
  bit); `unique` without indices sorts the values themselves, `isin` looks each element up among the sorted test
  elements (5× and 4× on a million); the weighted quantiles search each slice, where they compared every quantile
  with every element; `eig_banded` and `eigvals_banded` of a real tridiagonal band go through `eigh_tridiagonal` (n²,
  not n³); `count_nonzero` along an axis counts in place (no int64 copy of the operand), and it, `prod`, `cumsum`
  and `cumprod` along an axis something follows walk bands of 256 columns row by row (each line's operations in
  the same order: the same bits).
- **Native kernels, the same answers**: `take_along_axis` reads its elements directly (40× on a sorted
  2000 × 2000, which `median` and the quantiles take); `correlate` and `convolve` compute the lags their mode asks
  alone, on the threads (4.7× on 10⁵ against 10³); `argmax` and `argmin` along an axis something follows walk bands
  of columns row by row (2.5×); a complex tensor from its parts in one pass. `argmax`, `argmin`, `nonzero`,
  `count_nonzero`, `bincount`, `searchsorted`, `isnan`, `isinf` and `isfinite` let other Python threads run while
  they compute.
- **`eig_banded` and `eigvals_banded` reduce a narrow band themselves** for the eigenvalues alone: plane rotations
  down to real tridiagonal form, as LAPACK's `sbtrd` and `hbtrd` (`n² u` operations; order 3000 and two diagonals
  each side, 170 ms where the dense path took 760).

## 2026.11.4 — 2026-11-03

### Fixed
- **`sort` keeps equal reals in their order under libc++ 22**: its `std::stable_sort` of 1024 doubles or more
  ordered by `std::less` sorts them by their bits, −0 before +0; NumericAL's sort now compares through a lambda of
  its own (the macOS x86_64 wheel of 2026.11.3 failed its test there, and 2026.11.3 was not published).
- **A test of int64 reductions** compared a Python integer's dtype through `numpy.asarray`, int32 on a 32-bit
  Windows; it compares its kind and value.
- **A sum (or a mean) of every element starts from +0, as NumPy's**: nine negative zeros or more summed to −0.
- **`prod` over several axes** multiplies the elements in NumPy's order (row-major over the reduced axes), where it
  reduced one axis after another.
- **A reduction over no axis (`axis=()`)**: `any` and `all` answer bools, `mean` of an int64 tensor float64, and
  `sum` and `mean` add +0, as NumPy's; `mean` of an int64 tensor with `keepdims` is float64 too.

### Added
- **NumPy's real binary functions**: `hypot`, `arctan2` (`atan2`), `copysign`, `nextafter`, `fmod` (of the
  dividend's sign; int64 stays, by zero 0), `logaddexp` and `logaddexp2` (NumPy's formulas, without overflow),
  `fmax` and `fmin` (a NaN loses to a number; int64 stays) and `heaviside`, broadcast and promoted as NumPy 2's
  (a Python float beside a float32 keeps float32; integers in float64): `copysign`, `nextafter`, `fmod`, `fmax`,
  `fmin` and `heaviside` to NumPy's bits on the edge values (signed zeros, infinities, NaN, subnormals; but for
  `fmax` and `fmin` of two zeros, ordered as `maximum` orders them), the others through C's library within two ulps
  of NumPy's (its own kernels on x86-64), and to its bits on arm64; also `float_power`, `angle` (`deg`), `unwrap` (`discont`, `period`, NumPy's
  formula and bits) and `nan_to_num` (`nan`, `posinf`, `neginf`; a complex element's parts apart).
- **NumPy's array manipulation**: `tile`, `repeat` (one count or one per element), `roll` (several axes),
  `rot90`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit`, `dstack`, `append`, `block`, `take` (`mode`
  "raise", "wrap", "clip"), `take_along_axis`, `broadcast_to`, `broadcast_arrays`, `broadcast_shapes` and `pad`
  (every mode of NumPy's but a function, by its steps and to its bits), with NumPy's errors.
- **NumPy's statistics**: `median`, `quantile` and `percentile` (NumPy's 13 methods, its interpolation and its
  promotion: a Python `q` keeps a float32 one), their NaN-ignoring `nanmedian`, `nanquantile` and `nanpercentile`,
  `nansum`, `nanprod`, `nancumsum`, `nancumprod`, `nanmax`, `nanmin`, `nanargmax`, `nanargmin`, `nanmean`, `nanvar`
  and `nanstd` (NumPy's steps and warnings), `average` (weights, `returned`) and `cov` (`fweights`, `aweights`,
  `ddof`, `bias`, `rowvar`, `y`) and `corrcoef`; over several axes where NumPy's take them; to NumPy's bits, but for
  sums along a leading axis (see the differences page).
- **SciPy's `eig_banded`, `eigvals_banded` and `matmul_toeplitz`**: the eigenpairs of a symmetric or Hermitian
  band matrix (either band form; `select` all, by value or by index) through `eigh` of the matrix it describes, and
  a Toeplitz product (rectangular too) through the FFT of its circulant embedding, by SciPy's steps.

## 2026.11.3 — 2026-11-03

### Added
- **The index functions, in int64**: `argmax` and `argmin` (flat, a Python int, or along an axis, with `keepdims`; the
  first of equal ones, the first NaN where there is one), `argsort` (stable, NaNs last; a long line sorted among the
  threads), `nonzero`, `flatnonzero`, `argwhere`, `count_nonzero` (along one axis or several) and `searchsorted`
  (either side, `sorter`), as NumPy's, and the Tensor methods `argmax`, `argmin`, `argsort`, `nonzero` and
  `searchsorted`; in C++ `numerical::argmax`, `argmin`, `argsort`, `nonzero`, `count_nonzero` and `searchsorted`.
  An int64 Tensor indexes (`t[numerical.argsort(t)]`). 10⁶ doubles, M1 Pro: `argsort` 56 ms (NumPy 84, its stable
  sort 100), flat `argmax` 0.60 ms (0.67); 10⁵ values placed in 10⁶ by `searchsorted` 31 ms (54).
- **An int64 dtype**, asked by `dtype="int64"` (or `int`, `numpy.int64`): Python integers, nested lists and NumPy's
  integer arrays (either byte order, any strides) read exactly, past 2⁵³ too; `astype`, `zeros`, `ones`, `full`,
  `eye` and `Tensor(..., dtype="int64")`; exported through `__array_interface__`, DLPack and pickle, as Python
  integers by `tolist` and indexing. It compares, selects (`where`), moves (indexing, reshape, transpose,
  concatenate) and finds its `max` and `min`; beside a float or complex operand it promotes as NumPy 2's (float64,
  complex128). A real converted to int64 is truncated toward zero; NaN or an infinity raises `ValueError`, a value
  outside int64's range `OverflowError` (NumPy's answer depends on the processor). Its arithmetic is NumPy's
  integers': `+`, `-`, `*`, `//`, `%`, `**` (exact by squaring; a negative exponent a `ValueError`), negation,
  `abs`, `square`, `maximum`, `minimum` and `clip` stay int64 and wrap modulo 2⁶⁴ (by zero `//` and `%` give 0); `/`
  and the transcendental functions answer in float64; `floor`, `ceil`, `trunc` and `round` to places return it,
  `sign` an int64, and `round` to tens or hundreds is exact (NumPy's goes through float64 and is not past 2⁵³).
  Its reductions are NumPy's: `sum`, `prod`, `cumsum`, `cumprod`, `trace`, `max`, `min`, `ptp` and `sort` in int64
  (wrapped), `mean`, `var` and `std` in float64, `any` and `all` of its nonzero elements, and `t.sum(dtype=...)`
  accumulates in the dtype asked. Integers are still read as float64 by default (until 2026.12.0), and `@`,
  `einsum` and the linear algebra refuse an int64 tensor (`TypeError`): convert it first.
- **`numerical::round(t, decimals)`** in C++ (real and complex tensors), which `numerical.round` now calls.
- **Floor division and remainder**: `t // u`, `t % u`, `divmod(t, u)` and `numerical.floor_divide`, `remainder`
  (`mod`) and `divmod`, as NumPy's for real dtypes (its `divmod`: the quotient floored, the remainder of the
  divisor's sign, a zero of the right sign, by zero ±inf or NaN), to NumPy's bits; in C++ `numerical::floor_divide`
  and `numerical::remainder`, signed integers too (Python's rules; by zero 0, as NumPy).

### Changed
- **`sort` of a long line among the threads**: pieces sorted apart, then merged in pairs, to the bits of one stable
  sort; a real line's NaNs set apart first, so the rest compares by `<` alone; a line along the last axis sorted where
  it lies in the result. 10^6 doubles 91 → 20 ms (NumPy 36), 1000 × 1000 along either axis 7.1 → 5.3 ms (NumPy 19–20).
- **`floor`, `ceil`, `trunc`, `rint`, `sign`, `deg2rad` and `rad2deg` inlined and vectorised** (each through a loop of
  its own, where a pointer called them once an element): 10^5 doubles 96 → 17 µs, NumPy's speed or better at every
  size. The real functions read a NumPy array where it lies, without a copy into a Tensor first.
- **A dtype a Tensor does not offer raises `TypeError`**, as NumPy raises for a dtype it does not understand, from
  `asarray`, `astype`, the creation functions (`zeros`, `ones`, `full`, `eye`, the `*_like` ones) and the
  reductions' `dtype`. The error is also a `numerical.error` (as `asarray` raised) and a `ValueError` (as the
  creation functions raised), so code that caught either still catches it.

### Fixed
- **`round` of a complex tensor** rounds the real and imaginary parts apart, as NumPy's; it raised `TypeError`.
- **`round` to many places is exact**: a value whose ulp is coarser than the places is its own rounding and is kept,
  where the product by 10ᵈ (NumPy's way, which `round` followed) rounded off a last bit (`round(x, 15)` of a value
  near 10: one in a hundred moved) or overflowed (`round(1e307, 2)`: inf). A finite value rounds to 0 where 10⁻ᵈ
  overflows (it raised `OverflowError`; NumPy's answers NaN), and a float32 past 10³⁸ places rounds through float64
  (NaN before).
- **`sort` of a bool tensor or array**, False before True, as NumPy's; it raised `TypeError`.
- **C++: a signed integer tensor's `+`, `-`, `*`, negation, `sum`, `prod`, `cumsum` and `cumprod` wrap** modulo 2ⁿ,
  as NumPy's integers, through the unsigned type: an overflow was undefined behaviour. An integer tensor sorts
  (`numerical::sort` took real and complex ones alone).
- **A dtype given as a Python or NumPy type**: `asarray(x, dtype=numpy.float32)`, `dtype=float` and
  `dtype=numpy.dtype("complex64")` raised `TypeError` (the binding took a name alone); they read as that dtype, as
  every other function's `dtype` already did. `t.sum(dtype=numpy.dtype("float64"))` raised `KeyError`: a NumPy dtype
  compares equal to the Python type it stands for, so it was looked up as `float` in a table keyed by the types.

## 2026.11.2 — 2026-11-02

### Announced for 2026.12.0
These changes can break code or change bits; they arrive with December's first release:
- **Python 3.11 or newer** (3.10 reached its end of life in October 2026), which opens the buffer protocol
  (`memoryview(t)`) in the limited API.
- **The same bits whatever compiler builds NumericAL**: built with `-ffp-contract=off`, so that GCC and Clang fuse
  no product into a sum the code does not write. A wheel (GCC 14) and an install from the sdist (GCC 13) differ
  today on some results in the last bits.
- **Integers as integers**: NumPy's integer arrays read as an int64 dtype where they are read as float64 today, and
  the index functions (`argmax`, `argmin` along an axis, `argsort`, `nonzero`, `searchsorted`) that answer in it.
- **Breaking changes announced a month ahead** from then on: a new behaviour arrives under a new name or flag with a
  `DeprecationWarning` on the old one, and replaces it at the next month's first release.

### Added
- **A documentation site** (<https://reche23.github.io/NumericAL/>, Sphinx with pydata-sphinx-theme, as REAL's and
  SciLex's): getting started, guides to tensors and dtypes, the linear algebra, reproducibility and threads,
  accuracy and the BLAS ABI, a page of differences from NumPy and SciPy, and the Python and C++ references; the
  Doxygen reference moves under `api/`. `make docs-site-gate` (in `check-push`) fails on any Sphinx warning, on a
  public name the reference leaves out, and on a shown example whose result differs.
- **Google-style docstrings** (`Args`, `Returns`, `Raises`, `Examples`) for the 53 most used functions, from
  `asarray`, `solve` and `eigh` to `einsum` and the reductions; their 189 examples run as doctests in the Python
  suite. `solve`, `det`, `inv`, `slogdet` and `einsum` show their own documentation, where they showed the native
  functions' one-line summaries (`solve`'s without its stacks and SciPy's `assume_a`).
- **NumPy's root functions, a second set**: `prod` (C++ `numerical::prod`, in order, as NumPy multiplies), `cumsum`,
  `cumprod` (C++ `cumsum`, `cumprod`: each line in order, on the threads), `sort` (C++ `sort`: ascending, NaNs last,
  complex numbers by real then imaginary part, equal elements kept in order), `diff`, `round` (`around`: NumPy's
  `rint(a · 10ᵈ) / 10ᵈ`), and the real elementary functions `floor`, `ceil`, `trunc`, `rint`, `sign`, `arcsin`,
  `arccos`, `arctan`, `sinh`, `cosh`, `arcsinh`, `arccosh`, `arctanh`, `log2`, `log10`, `log1p`, `expm1`, `cbrt`,
  `deg2rad` (`radians`) and `rad2deg` (`degrees`), C's functions on float64 and float32 (within an ulp or two of
  NumPy's, which differ by platform); `Tensor.prod`, `cumsum`, `cumprod` and `round`.
- **NumPy's and SciPy's classes for NumericAL's errors and warnings**: where NumPy is loaded, a `LinAlgError` is
  also a `numpy.linalg.LinAlgError` (SciPy's is the same class), so `except np.linalg.LinAlgError` catches it; where
  `scipy.linalg` is loaded, the ill-conditioning warning is also a `scipy.linalg.LinAlgWarning`, so a filter set on
  it takes NumericAL's. NumericAL imports neither; its own classes keep working, and a pickled error comes back as
  one.

### Fixed
- **`lstsq` called SciPy's way** (`cond` or `lapack_driver` given) returns a vector `b`'s residue as SciPy does, a
  number, where it gave NumPy's one-element tensor. NumPy's call is unchanged.
- **`det`'s stub** names its answer `float | complex | Tensor`, as it is.

### Changed
- **`signm` by Newton's iteration**, scaled by `|det S|^(-1/n)` until its steps shrink, 12 to 20 inverses: as
  accurate as the sign's conditioning allows (a sign of norm 6·10⁷ to 5·10⁻¹⁵, SciPy's 2·10⁻¹⁴), where SciPy's
  algorithm, kept for a matrix the iteration does not converge on (an eigenvalue on or near the imaginary axis), runs
  the Schur–Parlett `funm` first. Random matrices on arm64: 64 3.4 → 1.0 ms, 256 43 → 14 ms, 512 905 → 78 ms, 1024
  369 ms (SciPy 2.7, 47, 1320 ms).
- **`maximum`, `minimum` and `clip` in one pass**: `numerical::maximum` and `minimum` (C++), broadcast, a NaN
  winning and the zeros ordered as IEEE 754-2019, a number mapped over the tensor; Python's composed ten temporaries
  of `where` and comparisons. 10⁶ float64 on arm64: `maximum` 0.20 ms (NumPy 0.91), `clip` 0.39 ms (1.46).
- **`einsum`'s diagonals**: `…ii->…i` gathers each matrix's diagonal and `…ii->…` sums it pairwise, as `sum` adds,
  so `einsum("ii->", a)` gives `trace(a)`'s bits, where the general loop added the terms one after another.

## 2026.11.1 — 2026-11-02

### Added
- **NumPy's root functions, a first set**: `abs`, `negative`, `positive`, `square`, `divide` (`true_divide`),
  `zeros_like`, `ones_like`, `empty_like`, `full_like`, `copy`, `ravel`, `expand_dims`, `atleast_1d`, `atleast_2d`,
  `atleast_3d`, `flip`, `flipud`, `fliplr`, `swapaxes`, `moveaxis`, `column_stack`, `maximum`, `minimum`, `clip`,
  `isclose`, `allclose`, `dot`, `inner`, `vdot`, `ptp`, `var` and `std` (and `Tensor.clip`, `ptp`, `var`, `std`),
  each as NumPy's and composed of the natives (broadcast arithmetic, `where`, slicing, `einsum`, the reductions).
  `maximum` and `minimum` keep a NaN and order the zeros as IEEE 754-2019 (as `max` and NumPy on arm64); complex
  numbers are not ordered here (NumPy orders them by real, then imaginary part).
- **`scipy.linalg`'s arguments where its names are NumPy's too**: `eigh(a, b)` and `eigvalsh(a, b)` with SciPy's `b`
  in NumPy's `UPLO` place (a string there stays `UPLO`), `lower`, `eigvals_only`, `driver` (`"ev"` the implicit QL,
  `"evd"` and the others divide and conquer), `type` 1, and the `overwrite_*` and `check_finite` flags;
  `cholesky(a, lower=…)`; `qr`'s `"economic"` and `"full"` modes; `svd`'s `lapack_driver` (`"gesdd"`, `"gesvd"`);
  `lstsq`'s `cond` and `lapack_driver`; `pinv`'s `atol` and `return_rank`; `inv` and `det`'s flags. NumPy's
  defaults stay where the two disagree (`cholesky`'s lower factor, `qr`'s reduced form). A ported SciPy call that
  raised `TypeError` or "truth value of an array is ambiguous" (`eigh(a, b)`) now answers as SciPy's.

### Changed
- **`det` and `slogdet` of a float32 matrix of order 500 or more in single precision**, as `solve`, `inv` and
  `lu_factor` do from that order (NumPy's `sgetrf`): they computed in double and rounded, slower than float64. Order
  1000 on arm64: 4.4 ms (float64 6.5, NumPy's float32 6.7).
- **`solve_continuous_lyapunov` from one Schur form**: `A = U R Uᴴ` gives `Aᴴ = U Rᴴ Uᴴ` too, where `solve_sylvester`
  with `b = Aᴴ` formed a second form; `R Y + Y Rᴴ = Uᴴ Q U` is solved by blocks with the order reversed (`J Rᴴ J` is
  upper triangular), as LAPACK's `trsyl` with `'C'` (C++: `numerical::solve_continuous_lyapunov`). The bilinear
  `solve_discrete_lyapunov` factors `A + I` once (`(Aᴴ + I)⁻¹` is its inverse's adjoint) where it inverted `A + I`
  and `Aᴴ + I`. On arm64 (SciPy 1.17 in brackets): continuous 48 746 → 446 µs (756), 256 44 → 26 ms (52); discrete
  48 671 → 422 µs (696), 256 36 → 22 ms (42); residuals alike.
- **`svd` of a few columns**: a bidiagonal leaf without an extra column multiplied its right vectors by the identity
  (`n³` products); it takes them as they are. 48 × 32 on arm64 191 → 139 µs (NumPy 141).
- **`numerical_blas` capped by the environment**: at load it reads `NUMERICAL_NUM_THREADS`, else `OMP_NUM_THREADS`'s
  first count, as the Python package and OpenBLAS read them (`numerical::environment_threads`); preloaded in place
  of OpenBLAS under a joblib worker or with `OMP_NUM_THREADS=1`, it ran on every core.

### Fixed
- **The same bits on any number of threads where the compiler's baseline has FMA**: GCC fuses a scalar `y − f·x`
  where its target has the instruction (x86-64-v3, the default of Ubuntu 26.04's GCC on GitHub's runners; arm64)
  and none of its vector-extension expressions, so the scalar blocks beside the vectors of the portable
  `subtract_products` and `subtract_rows` rounded otherwise than the vectors, split by the count each call gets: an
  inverse of order 129 changed 2700 of its entries between one thread and two (the column slices), `lu_factor` of
  order 200 11 528. Under GCC their products are statements of their own, rounded as the vectors round them.
- **Complex `tan`, `tanh` and `log` as glibc's where its build fuses**: glibc 2.43 computes `cos² + sinh²` as one
  fused multiply-add on an AMD EPYC 7763 and as two products on an Intel Core i5-8500, the same library, and NumPy's
  complex functions are glibc's: 26 of 496 values of `tan` were a unit off. Whether the C library fuses is read once,
  from its `ctan` of a number the two roundings tell apart, and the sums of products follow it (arm64 fuses always).
- `funm`'s tests ask its estimate to follow the error within four times, an estimate's measure: it models the
  roundings in directions of their own and leaves out the Schur form's error grown by `f`'s condition, as SciPy's
  does; measured from 0.66 to 8.6 times the error on two processors and two libms.
- **`trace` and `diagonal` in time of the diagonal**: both copied the matrices' block before reading its diagonal, in
  time of n² (order 2048 on arm64: `trace` 1.28 ms against NumPy's 2.7 µs; 100 matrices of 32: 26 µs against 4).
  `numerical::diagonal(t, offset)` (C++) reads each matrix's `offset` diagonal where it lies, and Python's
  `diagonal`, `trace` and `Tensor.diagonal`/`trace` take it: 5.5 µs and 5.7 µs.
- **`max` and `min` on the threads, and by arm64's `FMAX`/`FMIN`**: a contiguous reduction past four runs of 2¹⁵
  elements takes each run on a thread, then their extremes (exact, the same answer on any number of threads); on
  arm64 `FMAX`/`FMIN` keep a met NaN and order the zeros as NumPy's, where a blend of compared lanes and a NaN flag
  took twice NumPy's time. Order 256 18 → 7.8 µs (NumPy 7.9), 1024 288 → 41 µs (129), 2048 1.14 → 0.30 ms (0.71).
- **`expm_multiply` over a sequence of times keeps its digits**: each time a step from the one before, as SciPy's,
  carries the earlier action's rounding grown by `e^{hA}`, which far from normality or from a negative time is orders
  above the action (from t = −0.2 on matrices of order 60 and 120, ‖A‖ near 30√n: 8·10⁻¹⁰ against `expm(t A) @ B`,
  SciPy's 7·10⁻¹⁰). The error the steps carry is now bounded with `‖e^{hA}‖₁` estimated once (as `onenormest`),
  and a time whose bound passes 2⁻⁴⁰ of its action is computed from `B` again: 3.5·10⁻¹⁴. A well-conditioned
  sequence pays the estimate (order 200, 50 times, 10.5 → 14.3 ms; SciPy 25), the hard one its recomputed times
  (18.5 → 39 ms).
- `release_memory`'s test reads the calling thread's packing after a product on it alone, where it took the
  workers' from a run on the threads, which a loaded machine could run on the caller alone (a coverage shard among
  six).
- Tests no longer pin SciPy 1.17's answers: `bandwidth` of a tall matrix against the definition (SciPy 1.18 fixed
  its own), an eigenvalue subset's bound between two eigenvalues for every order (at order 4 it fell on the largest),
  and `expm_multiply`'s times against `expm(t A) @ B` rather than against SciPy's error.
- **`funm`'s estimate follows its error far from normality**: Parlett's recurrence (and its block form between
  clusters) divides by separations that fall far below the eigenvalues' gaps where `T`'s blocks are far from normal,
  growing its roundings and the clusters' integrals' errors by their inverse; SciPy's estimate, `ε ‖strict upper T‖₁`
  over the smallest gap, misses it. The estimate is now the recurrence run again on those errors (each integral's two
  rules' difference and its sum's rounding, each product's rounding), never below SciPy's: eight clusters of 32 at
  order 256 (spread 0.02, upper triangle of deviation 0.3), an error of 10⁻⁴ estimated 2·10⁻⁴ (7·10⁻¹³ before);
  eigenvalues 0.27 apart at order 16 with entries of deviation 5, 2·10⁻¹¹ estimated 5·10⁻¹¹ (6·10⁻¹⁴, SciPy's
  too). A dishonest estimate also chose between the two shares of clusters: `sin` of the order-256 matrix came back
  wrong by 10⁻² estimated 7·10⁻¹³, and is now right to 7·10⁻⁵, as estimated. Each integral's estimate counts its
  sum's rounding (`ε` times its terms' moduli), which cancels where the resolvents dwarf the integral. The
  recurrence's products of blocks of 8 × 8 and more by `gemm`: order 512 in eight clusters 290 → 250 ms; a random
  matrix 0.99 → 1.07 s (128: 10.6 → 12.7 ms), the estimate's own cost.

## 2026.11.0 — 2026-11-01

### Added
- **`release_memory()`, as oneMKL's `mkl_free_buffers`**: the workspaces NumericAL keeps between calls given back —
  the calling thread's, each pool worker's (emptied on its own thread between two runs, never inside one; a pool never
  started left alone), the blocks kept for reuse, then the allocator's free pages (`malloc_trim`, on each worker's
  arena too; `malloc_zone_pressure_relief`; `_heapmin`). A session of nine operations of order 1500 under glibc: on
  one thread 148 → 2 MB, on eight 210 → 34 MB (3 MB with `MALLOC_ARENA_MAX=1`). Each thread's workspaces register
  their emptying when the thread first makes them, so none is missed and no thread touches another's.
- **NumericAL among other libraries' threads**: `OMP_NUM_THREADS` is read at import when `NUMERICAL_NUM_THREADS` is
  absent (its first count, as OpenBLAS reads it), so joblib's workers, which set it, cap NumericAL too; and NumericAL is
  a threadpoolctl library (`user_api="blas"`, `internal_api="numerical"`): `threadpool_limits` (scikit-learn, joblib)
  caps it and `threadpool_info` lists it, registered when threadpoolctl is imported, before or after NumericAL, which
  never imports it itself (9 ms, twice its own import).
- **`solve` takes `scipy.linalg.solve`'s arguments**: `assume_a` (`"diagonal"`, `"tridiagonal"`, `"banded"`, `"upper
  triangular"`, `"lower triangular"`, `"sym"`, `"her"`, `"pos"`, `"gen"`, and their long names), `lower` (the triangle
  `"sym"`, `"her"` and `"pos"` read), `transposed`, and the `overwrite_*` and `check_finite` flags; stacks with a
  shared or a per-system `b`. Without them, NumPy's `solve` as before. Order 2000, four right-hand sides (SciPy 1.17's
  in brackets): `"pos"` by Cholesky's 29 ms (50), `"sym"` 48 ms (103, the LU outrunning the symmetric indefinite
  factorisation here), `"tridiagonal"` 2.4 ms (12), `"banded"` 2.9 ms (3.3), `"diagonal"` 1.0 ms (12). A Hermitian
  matrix's diagonal is taken real at every order, where SciPy's 1 × 1 case divides by the complex entry.
- **`expm_multiply`, as `scipy.sparse.linalg.expm_multiply`**: `e^{tA} B` without forming `e^{tA}`, at one time or
  along `linspace`'s times (each a step from the one before, as SciPy's), by Al-Mohy and Higham's algorithm 3.2: `A`
  less its trace's share, then `s` steps of at most `m` Taylor terms, each a product by `B`'s block, `m` and `s` the
  fewest products for the unit roundoff, the norms of `A`'s powers estimated through products with vectors. Order
  2000, `‖A‖₁` near 2 and 8, one and 16 columns: 65–295 ms on one thread against SciPy's 99–396, 31–141 on four
  against 88–370, and 5 to 23 times `expm(A) @ B`. In C++: `expm_multiply`.
- **`eigh` and `eigvalsh` take `subset_by_index` and `subset_by_value`, as `scipy.linalg.eigh`'s**: some eigenpairs
  of a matrix (or a pencil, with `b`) from its tridiagonal form, the eigenvalues by bisection and the eigenvectors by
  inverse iteration (LAPACK's `dstebz` and `dstein`: `n` operations a solve, a cluster's vectors orthogonalised
  together), taken back through the reflections for those columns alone; a cluster past 64 eigenvalues, or an
  iterate that does not converge, takes the whole spectrum's vectors. Ten eigenpairs of order 2000: 502 ms on one
  thread against `eigh`'s 904 (SciPy's subset 687), 276 ms on four against 505 (SciPy's 1369); the values alone cost
  `eigvalsh`'s. `eigh_tridiagonal`'s selection takes its vectors by inverse iteration too, where it computed every
  one. In C++: `hermitian_eigen_subset`, `hermitian_eigen_subset_by_value` and `tridiagonal_eigenvectors`.
- **`solve` with `assume_a` warns of an ill-conditioned system, as SciPy's**: the reciprocal condition number
  `1 / (‖A‖₁ ‖A⁻¹‖₁)`, the inverse's norm estimated from the factorisation already made (Hager's method, LAPACK's
  `dlacn2`: `gecon` from the LU, `pocon` from Cholesky's, `trcon` of a triangle, `gbcon` from the band LU; a diagonal's
  exact), under half the machine epsilon gives `LinAlgWarning` at the caller's line; 0 included, which warns and
  answers as SciPy 1.17's does. `hilbert(14)` warned nowhere, its answer wrong by 100 %. The estimate is LAPACK's to
  rounding; from order 2000 the mixed-precision solve estimates from its single-precision factors. Order 3000, one
  right-hand side: 139 ms against `solve`'s 126 (SciPy's 160). Without `assume_a`, NumPy's `solve` warns of nothing,
  as NumPy's. In C++: `lu_decomposition::reciprocal_condition`, `cholesky_decomposition::reciprocal_condition`,
  `triangular_reciprocal_condition` and `solve_banded_conditioned`.

### Changed
- **`expm`, `cosm`, `sinm`, `expm_frechet` and `fractional_matrix_power` map fewer fresh pages**: each product writes
  its result on the threads that compute it, whatever the storage held (`c_start::zero`), where a zeroed buffer was
  filled on the calling thread first; the squarings alternate between two buffers; the Padé approximant of degree 13
  holds three working matrices where it held five, and each matrix is freed once read for the last time, so the blocks
  kept for reuse serve the same call. The same bits. `expm` of order 1024 under glibc: 18 450 page faults per call →
  11 570. Six x86-64 cores, eight threads: `expm` of order 256 −22 %, `cosm` −18 %, order 1024 `expm` −6 %,
  `expm_frechet` −17 %; one thread −2 to −11 %. M-series: within the noise to −10 %.
- **The same bits on every x86-64 processor with AVX2, with or without AVX-512**: the AVX2 kernels sum in AVX-512's
  order, eight registers of four for its four of eight, the same blocks (32 `double`s, 64 `float`s), and each block
  of lanes, on either unit, by one written tree, `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`
  (`_mm512_reduce_add_pd` ordered its additions as the compiler pleased): dot products, matrix–vector products,
  symmetric and Hermitian rows, column-major products' partial sums. One build gave the same bits from both units
  for 15 of 41 functions; now for all 41 (`matmul`, `solve`, `lu`, `cholesky`, `qr`, `eigh`, `svd`, `eig`,
  `eig(a, b)`, `qz`, `hessenberg`, `schur`, `expm`, `logm`, `sqrtm`, `pinv`…), at the same speed (six AVX-512 cores,
  order 500, within the noise both ways).
- **`funm` decides its clusters' share before reordering the Schur form**: whether each cluster within 0.1 of the
  largest modulus keeps the other eigenvalues out of its circle depends on the eigenvalues alone, so a random matrix's
  chained clusters go to the finer share at once, where the form was reordered for the coarser one, then again: order
  256 41 → 28 ms (SciPy 1.17 43 ms), the same answers' accuracy.
- **`~m` on the bytes, `asarray` and the products of a NumPy array by interned attribute names**: `~` of 10⁷ bools
  0.17 ms (NumPy 1.0); an array's `__array_struct__` and `__array_interface__` are looked up by names made once, where
  each call made a new string (the type cache's lock under free threading).
- **`funm`'s Cauchy integrals on the threads, the same bits**: each circle's points' inverses `(z I − T_b)⁻¹` in
  batches on the threads, their terms then added in the points' order, the upper triangles alone: 64 eigenvalues
  spread evenly 17.6 → 4.8 ms, 128 59 → 19 ms, eight clusters of 32 at order 256 187 → 111 ms (eight threads, arm64).
- **`bandwidth` scans each row from its edges to its first nonzero entry, on the threads**, where it built three
  `n × n` temporaries: order 2000 6.4 → 0.9 ms (SciPy 2.7 ms). It counts a tall matrix's entry in its last column below
  the diagonal, which SciPy 1.17's misses (a 4 × 3 matrix with one at (3, 2): (1, 0), SciPy (0, 0)).
- **Masks and comparisons faster, the same answers** (a 1000 × 1000 matrix, eight threads, arm64; NumPy 2.4's in
  brackets): `m & n`, `|` and `^` 0.22 → 0.02 ms (0.04) on the bytes, by the loops `+` and `*` take
  (`detail::broadcast_into`, now of any result type), as the comparisons (`x < column` 0.13 → 0.06 ms); `where` of a
  contiguous condition one row on the threads (a vector of 10⁶: 1.0 → 0.27 ms); `sum` and `mean` of a mask count its
  trues, with no float64 copy (10⁷: 3.9 → 0.18 ms, 2.3); `any` and `all` of numbers read them in place, the first
  that decides ending the scan (`all` of 10⁷: 1.04 → 0.78 ms, 3.8), along an axis row by row on the threads;
  `vector_norm` and `matrix_norm` along axes on the threads without a copy of the magnitudes, along an axis that is
  not the last row by row over bands of columns, the order 1 a plain sum (no division by the largest, which only
  rounded): `vector_norm(ord=1, axis=0)` 14.8 → 0.34 ms (1.0), `ord=2` 0.44 ms (1.0), `matrix_norm(ord=1)` 0.36 ms
  (1.0).
- **`lu` of a wide or a tall matrix by blocks**: a wide matrix's `U` columns past its square part by the blocked
  triangular solve, where a row-by-row loop ran on one thread (500 × 2000: 40 → 6.4 ms, SciPy 1.17 9.2 ms); a matrix
  more than twice as tall as wide by `dgetrf2`'s recursion over its columns, a product for each half's update (5000 ×
  200: 84 → 7.8 ms, SciPy 10.7 ms; 100 000 × 20 at SciPy's 15 ms), where past four times as tall it went column by
  column, and from twice to four times as tall it factorised the square beside zero columns (`m³ / 3`: 1500 × 250
  21 → 3.6 ms). P SciPy's and L within 10⁻¹³ of it over the shapes.
- **`eig(a, b)` and `eigvals(a, b)` of a real pencil by the real QZ**, as SciPy's `dggev`, where both went by the
  complex one: `eigvals` order 300 319 → 77 ms (SciPy 1.17 82 ms), `eig` 461 → 89 ms (161 ms), with the left vectors
  too 100 ms (234 ms); `eig`'s values and `eigvals`' the same bits. C++: `generalized_eigenvectors` of a
  `real_generalized_schur`: each 2 × 2 block of `S` and `T` made triangular by two unitary rotations carried through
  `Q` and `Z`, then the complex back substitution. Every pencil's back substitutions run on the threads and the basis
  meets them in one product: complex `eig(a, b)` order 300 348 ms (SciPy 732 ms). Against SciPy over 400 real pencils
  (orders 1 to 40, `B` singular, entries scaled by 10¹⁵⁰ and 10⁻¹⁵⁰): the values matched, the residuals within
  2·10⁻¹⁵ of the operands.
- **`lu` builds `P` and `P L` by indexing**, `eye(m)[:, rows]` and `L[where]`, where it built `P` from m² Python
  floats and `P L` by stacking m rows: order 1000 52 → 13 ms (`permute_l` 19 → 13 ms; SciPy 10 ms), the same answers.
- **`eigvalsh_tridiagonal(select=…)` bisects on the threads, the same bits**: each eigenvalue's bisection runs on its
  own, and bisection keeps the selection up to `n p / 32` eigenvalues on `p` threads (`n / 32` before), past which
  the QL iteration's whole spectrum takes it. Ten of order 16000 53 → 10 ms, 500 2.68 → 0.41 s, 2000 of them by the
  QL 3.1 → 1.6 s (SciPy 1.17: 56 ms, 2.53 s, 9.7 s; eight threads, arm64).

### Fixed
- **`vector_norm` of an empty run of a negative order is infinite**, as NumPy's (a sum of no terms, 0, to the power
  1 / ord), where it answered 0; `ord=-inf` over no element still raises, as NumPy's.
- **`qz` and `eig(a, b)`'s eigenvalues under MSVC**: the size read before the values were moved (MSVC evaluates a
  braced list's elements out of order), where `qz` raised "data size does not match the shape" in the Windows wheels;
  and MSVC 14.44, whose link-time code generation stopped on an internal error in the broadcast comparisons, builds the
  sdist again.

## 2026.10.45 — 2026-10-31

### Added
- **A Tensor takes NumPy's advanced indexing**: integer lists and arrays (`t[[2, 0]]`, `t[:, idx]`, `t[rows, cols]`)
  and bool masks of any rank (a list, a NumPy array, a bool Tensor, a lone bool: `t[t > 0]`), mixed with integers,
  slices, `...` and `None`; the indices' shapes broadcast together and their axes stand where they stand together, at
  the front otherwise, as NumPy's; NumPy's errors as `IndexError` (a bound checked unless the advanced indices broadcast to
  no element, a mask without elements held to no extent, as NumPy's since 2.3). A copy, in the tensor's dtype, by one native gather of every
  sum of per-axis offsets on the threads: 0.7 times NumPy's time for a million indices, 0.1 to 0.2 times for a
  thousand rows or columns from NumPy arrays, a mask over a 1000 × 1000 matrix at NumPy's (arm64). Tested against
  NumPy 2.4 over 4000 random keys and every dtype, besides 160 000 in a sweep, and the suite on a 32-bit CPython
  (Windows x86, NumPy 2.2).

### Breaking
- **`asarray` keeps bools bool, as NumPy's**: a NumPy bool array (or a bool scalar of NumPy's), a Python `bool`, and a
  nested list of bools alone become a `bool` Tensor where they became float64 (`asarray(np.array([True]))` was
  `[1.0]`). A function that computes still reads such an array-like as float64, as NumPy's arithmetic and linear
  algebra do (`inv(np.eye(2, dtype=bool))`, `exp`, `sum`, `fft`, `solve` as before); one that moves elements
  (`concatenate`, `stack`, `tril`, `triu`, `diag`, `diagonal`, `transpose`, `reshape`, `squeeze`, `real`, `imag`,
  `conj`) keeps it bool, as NumPy's, and `trace` counts its trues. A bool Tensor given to a function that computes is refused as before.
- **The factorisations and solvers require a floating-point field** (`numerical::field`, `concepts.hpp`: `float`,
  `double`, `long double` or a `std::complex` of one): `lu_decomposition`, `cholesky_decomposition`, `qr_decomposition`,
  `pivoted_qr_decomposition`, `svd_decomposition`, `eigen_decomposition`, `schur_decomposition`, and `solve`,
  `determinant`, `inverse`, `solve_triangular`, `cholesky`, `lstsq`, `pinv`, `matrix_rank`, `singular_values`,
  `symmetric_eigenvalues` and `eigenvalues`. An integer matrix compiled and was factorised in integer division
  (`determinant(matrix<int> {{2, 1}, {1, 2}})` was 4, `solve` of it 0, its Cholesky factor's √2 was 1); it is now
  refused at compile time, by the concept's name. Integer matrices still add and multiply.
- **NumPy's loops over tensors leave the public namespace**: `numpy_loops`, `numpy_wheel_loops`, `numpy_multiply`,
  `numpy_divide`, `numpy_power`, `numpy_square`, `numpy_reciprocal` and `numpy_absolute`, deprecated since
  2026.10.36, are now in `numerical::detail` alone.
- **A complex band LU pivots as LAPACK's `gbtf2` does**, on the entry of largest `|Re| + |Im|` (`izamax`), where the
  modulus chose: `solve_banded` of complex bands of two or more sub- or superdiagonals interchanges the rows SciPy's
  `gbsv` does, as the dense LU now does. A column whose largest entries differ in that order factorises on another
  row: results different beyond their last bits. Real bands, and the tridiagonal ones (`gtsv`, already so), are
  unchanged.
- **A complex LU pivots as LAPACK's does**, on the entry of largest `|Re| + |Im|` (`izamax`), where the modulus
  chose: `lu_decomposition`, `solve`, `inv`, `det`, `lu_factor` and the `zgetrf`/`cgetrf` of `numerical_blas` now
  interchange the rows `zgetrf` does, so `lu_factor`'s `piv` is SciPy's for complex matrices too. A column whose two
  largest entries differ in that order (3 and 2 + 2i) factorises on another row: other factors, and results
  different beyond their last bits. Real matrices are unchanged. With no square root in the search (the modulus
  was a `hypot` per entry), ten AVX-512 cores: `lu_factor` of complex128 of order 531 8.66 → 6.67 ms, 1000 31.9 →
  24.3 ms.
- **`schur` isolates eigenvalues by permutations first**, as `dgees` and `zgees` do (`dgebal('P')`: rows and columns
  with no off-diagonal entry in the active block moved to its ends, a similarity by an orthogonal matrix): the QR
  iterations run on the block left, so a triangular or block-triangular matrix, permuted or not, takes few or none,
  and its isolated eigenvalues come out on `T`'s diagonal exactly. Other `T` and `Z` than before (the eigenvalues'
  order on the diagonal may change), SciPy's on such matrices. M1 Pro, order 500: triangular 22.0 → 1.7 ms, a
  permuted block-triangular matrix with a dense block of 100 56 → 7.8 ms; a dense one as before.

## 2026.10.44 — 2026-10-31

### Added
- **`lu`, as `scipy.linalg.lu`**: `a = P @ L @ U` of an m × n matrix, `L` m × k unit lower trapezoidal and `U` k × n
  (`k = min(m, n)`), with `permute_l` and `p_indices`; P, L and U SciPy's for a real matrix (a complex one pivots by
  modulus, LAPACK's `izamax` by |re| + |im|). C++: `numerical::lu_factors(a)`: a wide matrix's square part by the
  blocked LU and U's other columns by L⁻¹, a tall one beside zero columns (up to four times as tall as wide) or by
  columns (`getf2`). Tested against SciPy 1.17 over seven shapes, real and complex, singular and empty matrices.
- **`eig` and `eigvals` take `scipy.linalg`'s arguments**: `left` (the left eigenvectors from the same Schur form, as
  `geev`'s), `right`, `b` (the generalized problem `a v = w b v` by the complex QZ, `w = α / β` with ∞ and NaN where
  SciPy puts them, each vector of unit 2-norm as SciPy normalises `ggev`'s), `homogeneous_eigvals`, and the
  `overwrite_*` and `check_finite` flags; NumPy's `eig(a)` unchanged. The vectors are complex always (SciPy's are real
  for a real matrix with real eigenvalues). C++: `numerical::generalized_eigenvectors(d, left)` (`ztgevc`'s back
  substitution). Tested against SciPy 1.17 at orders 1 to 30, real and complex, a singular B (∞) and a singular
  pencil (NaN).
- **Python: NumPy's `concatenate` (and the Array API's `concat`), `stack`, `vstack`, `hstack`, `tril`, `triu`, `diag`
  and `kron`**: the arrays in the dtype they all fit (NumPy's promotion), a bool tensor kept bool; `concatenate` native,
  one copy of each part. Tested against NumPy 2.5 over shapes, axes, offsets and every pair of dtypes (370 cases),
  and the refusals.

### Fixed
- **`funm` exact where eigenvalues lie 0.01 to 0.1 apart, or spread evenly**: Parlett's recurrence divided by their gaps
  and lost 10⁶ to 10¹³ ε there (gaps of 0.03 at order 8: 4·10⁶ ε; 64 eigenvalues on [0.05, 1]: 10¹³ ε), its estimate
  saying 10⁻¹³. Eigenvalues within 0.1 of the largest modulus now gather (Davies and Higham's bound, relative), each
  cluster's Cauchy integral taking more points on its circle while its own estimate asks and halves (up to 4096, only
  the new ones evaluated), and where no circle keeps another cluster's eigenvalues out, or the estimate stays past
  10³ ε, the clusters within 0.01 instead. Against references to 40 digits over 36 matrices (gaps 10⁻⁴ to 0.1, spectra
  in a disk, on a line and wide, random orders 96 and 128; exp and sin): every one within 60 ε, its estimate at most
  10⁻¹³. A random matrix: order 128 5 → 16 ms, 256 28 → 43 ms (SciPy 1.17 12 and 48 ms). Python's `funm` calls `func`
  as often as asked, the C++ calling back. C++: `finish_funm` refuses images fewer than the eigenvalues (it read past
  them); `funm_plan` carries its clusters' share and circles' counts, `funm_points` and `regathered` remake its points.

## 2026.10.43 — 2026-10-31

### Added
- **`qz` and `ordqz`, as `scipy.linalg`'s, and the real QZ algorithm.** C++: `numerical::real_generalized_schur`, LAPACK's
  `dgges`: the operands scaled into range, `dgghrd`, `dhgeqz`'s double-shift iteration (2 × 2 blocks for conjugate pairs,
  `T` diagonal and positive there, infinite eigenvalues where `B` is singular), and its reordering (`dtgsen` by
  `dtgexc`/`dtgex2`'s exchanges of 1 × 1 and 2 × 2 blocks, refused as LAPACK refuses them); the eigenvalues
  `(αr + i αi) / β` as `dgges` gives them. Python: `qz(A, B, output)` and `ordqz(A, B, sort, output)` with SciPy's four
  sorts and a callable given the arrays `alpha` and `beta`, real and complex forms, single precision. Tested against SciPy
  1.17 (orders 1 to 40, real, complex and float32, both outputs, the five selections) and, in C++, every branch of the
  iteration, the 2 × 2 helpers and the exchanges (pencils found by searches at scales 10±³⁰⁰).

- **Python: nine more of `scipy.linalg`'s decompositions**: `hessenberg` (Householder, `gehrd`), `matrix_balance`
  (`gebal`, with or without the permutation and the scaling; SciPy's answer to the bit), `eigh_tridiagonal` and
  `eigvalsh_tridiagonal` (divide and conquer, `stevd`, SciPy's default, by value or index ranges), `cholesky_banded`
  and `cho_solve_banded` (`pbtrf`, `pbtrs`), `rsf2csf`, `rq` (from the QR factorisation of the reversed adjoint) and
  `cdf2rdf`. C++: `numerical::tridiagonal_eigenvalues`, `tridiagonal_eigen`, `matrix_balance`, `cholesky_banded` and
  `cho_solve_banded`. Tested against SciPy 1.17 by the defining identities and, where the factor is unique (up to the
  phases a Hessenberg form or an RQ factorisation leaves), entry by entry.
- **Python: 30 more of `scipy.linalg`'s names**: the special matrices `hilbert`, `invhilbert`, `pascal`, `invpascal`,
  `hadamard`, `helmert`, `leslie`, `companion`, `fiedler`, `fiedler_companion`, `convolution_matrix`, `dft`,
  `khatri_rao` and `diagsvd`; `bandwidth`, `issymmetric` and `ishermitian`; `null_space`, `orth`, `subspace_angles`,
  `orthogonal_procrustes` and `pinvh`; `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm` and `signm`; and
  `LinAlgWarning`. SciPy's algorithms over NumericAL's decompositions; where SciPy's exact matrices are integers
  (`invhilbert`, `pascal`, `invpascal`, `hadamard`) these are float64, each entry computed exactly and rounded once.
  Tested against SciPy 1.17: the special matrices to the bit, the subspaces by their projectors, the rest within
  1e-11 (float32 1e-4).
- **Python: a Tensor's ndarray methods.** A Tensor pickles (its elements' bytes, every bit kept, read back in the
  other byte order too) and copies (itself: it is never written into); `transpose(*axes)`, `swapaxes`, `mT`,
  `squeeze`, `ravel`, `flatten`, `real`, `imag`, `conj`, `diagonal` and `trace` along any two axes, `dot`, `item`,
  `tobytes`, `x in t`, `itemsize`, `nbytes`, `device` and `to_device("cpu")`, as NumPy's; and the functions `real`,
  `imag`, `transpose` and `squeeze`. Tested against NumPy 2.5 over the five dtypes, every pickle protocol.
- **Python: a `bool` dtype.** The comparisons of two tensors, or of a tensor and a number or an array, give a bool
  Tensor element by element, broadcast as NumPy's (they raised `TypeError`); `&`, `|`, `^`, `~`, `where`, `isnan`,
  `isinf`, `isfinite`, `any`, `all`, `astype`, and NumPy's `equal`, `less`, `logical_and` and their kin. A mask beside a
  number takes the number's dtype, its `sum` and `mean` count its trues and its `max` and `min` are `any` and `all`, as
  NumPy's; two masks have no arithmetic and the linear algebra takes no mask (`TypeError`), as the array API leaves
  them. A mask is one byte an element, NumPy's: `np.asarray`, `__dlpack__` and `asarray(…, dtype="bool")` exchange it
  without a conversion. `asarray` of a NumPy bool array without a `dtype` is still float64. Tested against NumPy 2.5:
  every pair of nine shapes and six comparisons over NaN, ±0 and ±∞, every triple for `where`, every axis and
  `keepdims` for `any` and `all`; the other calls' time unchanged (a 4 × 4 `sum` 492 ns, `+` 857).

### Changed
- **`eigvalsh_tridiagonal` with a selection of a few eigenvalues by bisection**, as LAPACK's `dstebz` (SciPy's driver
  there): Sturm's counts on Gershgorin's interval, `n k` a step where the QL iteration took `n²` for the whole spectrum.
  Ten of order 4000 217 → 13 ms (SciPy 15 ms), of order 16000 3.0 s → 53 ms; past n / 32 of them, the QL as before.
  C++: `tridiagonal_eigenvalues(d, e, first, last)` and `tridiagonal_eigenvalue_range(d, e, low, high)`.
- **`solve` of a triangular matrix by substitution**, as SciPy's `solve` detects one: order 2000 45 → 5 ms (upper or
  lower), 500 2.1 → 0.4 ms; a general matrix's scan stops at its first entry off the triangles, its answer the same
  bits. A zero on the diagonal is refused as singular, where the factorisation of a lower triangle could pivot past it.
  **A NumPy array takes the Tensor's path**: from order 2000 its float64 system is solved in mixed precision too (it
  was factorised directly, 147 against 116 ms at order 3000, and its answer differed from the Tensor's).
- **The pivoted QR's block updates on the threads, the same bits**: each column's share of a block's reflections and
  its dot product with each new reflector go by bands of 16 columns on the threads, where one thread ran them all
  (order 1024 real 190 → 145 ms, order 513 complex 85 → 57 ms; arm64).
- **The float32 Cholesky factorisation on x86-64 updates its trailing block on the float tiles**: the triangle's
  product (`gemm_triangle`) took doubles only, and a float matrix's update ran on the blocks' narrow kernel, near the
  double's time. Order 2000 14.9 → 9.8 ms on AVX-512, 13.0 → 9.8 ms on AVX2 (1000: 3.4 → 2.8 and 2.65 → 2.03 ms); the
  residuals as before. arm64 keeps the blocks, faster there.
- **`fractional_matrix_power` of a symmetric or Hermitian matrix with p > 0 by one eigendecomposition**, `V Λᵖ Vᴴ`,
  where it took a singular value decomposition, a Schur form and a Padé approximant: order 200 43 → 3.5 ms, 500
  296 → 23 ms (arm64). Against references to 50 digits (96 matrices of orders 2 to 30: definite, indefinite, condition
  10⁸, complex Hermitian; p from −1.6 to 2.5), median error 2.1·10⁻¹⁵ → 1.8·10⁻¹⁵, the worst unchanged. A negative p
  keeps the Schur–Padé path: an eigenvalue's absolute error grows by the condition under it (60 times the error seen).
- **`solve_discrete_are`, and `solve_continuous_are` with `e` (or an `r` too ill-conditioned for the Hamiltonian),
  in real arithmetic for real operands**: the extended pencil's real QZ (`dgges`, as SciPy's) where the complex one
  ran: m = 256 2.70 → 1.59 s discrete, 3.13 → 1.82 s continuous with `e` (Clang; GCC 2.69 → 1.41 s, 3.20 → 1.65 s).
  The answers' errors against references to 50 digits as before (184 discrete and 202 continuous equations: medians
  3.7·10⁻¹⁵ → 3.3·10⁻¹⁵ and 2.5·10⁻¹⁶ → 2.6·10⁻¹⁶). A pencil whose stable half holds other than m eigenvalues is
  refused (`LinAlgError`, eigenvalues too close to the boundary): a real pencil's conjugate pair on the unit circle
  moves whole, and the symmetry test alone would pass it (SciPy answers 1 + √2 there for a 1 × 1 equation).
- **The QZ algorithm twice as fast, the same bits**: `Q` and `Z` are kept transposed through the reduction, the
  iteration and the reordering, so that each rotation and reflection runs along contiguous memory where it strode
  across rows. Real (`qz`, `ordqz`, `real_generalized_schur`): order 256 369 → 188 ms, 512 3.73 → 1.77 s (SciPy
  1.17's `dgges` 2.05 s); complex: order 128 63 → 29 ms, 256 678 → 309 ms (arm64, Clang; GCC alike).
- **`tanm`, `tanhm` and `eigh_tridiagonal(select=…)` faster, the same bits**: `tanm` and `tanhm` compute the
  exponentials `cosm` and `sinm` (`coshm` and `sinhm`) both take once (order 200, real 15.9 → 7.8 ms, complex
  33.4 → 17.3 ms); `eigh_tridiagonal` keeps the selected eigenvalues and vectors by one slice, the selection being
  contiguous in ascending order, where it rebuilt them through Python lists (order 2000, 1401 of them: 110 → 12 ms).
  `logm` and `fractional_matrix_power` reuse their buffers across quadrature nodes and Padé steps. Every answer as
  before to the bit (155 comparisons over real, complex and float32 operands of orders 1 to 50).
- **`ldl` by panels from order 384, as LAPACK's `sytrf` and `hetrf`**: 64 columns at a time with their updates
  deferred (`lasyf`, `lahef`), then the trailing block's update as one matrix product, where every step updated it
  whole. Order 1000 37 → 18 ms, 2000 297 → 86 ms (SciPy's 81 ms; arm64, real); the same pivots as the unblocked steps
  and the factors within rounding of them. Tested: the panels against the unblocked steps at orders 70 to 141, real,
  complex Hermitian and complex symmetric, both triangles' tie orders, a matrix of ties with zero columns at the
  panel's edge, and an overflow; against SciPy 1.17 over 90 matrices of orders 383 to 513, the structure (pivots and
  blocks) as before.

### Fixed
- **`funm` gathers eigenvalues within 10⁻² of the largest modulus (10⁻³ before)**: Parlett's recurrence divided by
  gaps of 0.003 to 0.01 and lost 10¹¹ to 10¹³ ε there (order 8, against references to 40 digits), its estimate
  saying 10⁻¹³; such clusters now go by Cauchy's integral, within 4 ε. Wider gaps still lose (0.03: 4·10⁶ ε), and an
  evenly spread spectrum too (64 eigenvalues on [0.05, 1]); Davies and Higham's 0.1 would gather those but a random
  matrix's whole spectrum with them, whose single integral loses as much.
- **`subspace_angles` takes the small angles by their sines**: its mask, built as SciPy builds it over the cosines in
  the other order, sent them through the arccosine (an angle of 10⁻⁸ answered 0, two shared directions' angles 3·10⁻⁸
  where they are 0); now within 10⁻¹⁵ there.
- **A bool tensor's `diagonal`, `trace` and `conj`** answer (a bool diagonal, the trues counted as a float64, itself)
  where they raised `TypeError`.
- **A free-threaded build needs SciForge 2026.10.7**: `sciforge-build>=2026.10.7` (2026.10.3 before), and the module
  fails to compile against an older one, which let CPython 3.14t re-enable the GIL at import with a warning alone.
- **The complex generalized Schur decomposition scales its operands into range, as `zgges`**: a `B` past 10¹⁵⁴ (the
  square root of the range) overflowed the norms' squares and left `Q T Zᴴ` 45 % from `B`; now within rounding from
  10⁻³⁰⁸ to 10³⁰⁷, as the real one.

## 2026.10.42 — 2026-10-30

### Changed
- **Python: a stack of small matrices costs what its computation costs.** `inv`, `solve`, `det`, `slogdet`,
  `cholesky` and `eigh` of a stack write each matrix's answer straight into the output, where each built a tensor,
  a variant and a copy (a 2 × 2 inverse's 170 ns of computing came to 580): the same calls, the same bits. Six AVX2
  cores, one thread, a stack of 100 000, against NumPy 2.5: order 2 `inv` 581 → 293 ns (NumPy 225), `solve` 685 →
  278 (156), `det` 320 → 158 (128), `cholesky` 357 → 100 (89), `eigh` 1880 → 1020 (442); from order 3 or 4 at
  NumPy's level or below, but `eigh` (1.3 times at 4).

### Added
- **Free-threaded CPython (3.14t, 3.15t)**: wheels of their own (no stable ABI there), the module running without
  the GIL (SciForge's binding declares it), so Python threads call NumericAL in parallel: `eigh` of order 50 on four
  threads 3.5 times one thread's work in the time. CI tests 3.14t and 3.15 beside 3.10 and 3.14; the classifiers say
  3.15 and free threading (beta). Tested: CPython 3.14.6t, the GIL still disabled after the import, the 290 tests,
  and eight threads calling 27 functions 300 times each with byte-identical answers.

### Added
- **`fractional_matrix_power`, as `scipy.linalg.fractional_matrix_power`**: `A` to a real power, a whole one by
  repeated squaring, else `A^a A^b` (`a` the floor or the ceiling as `A`'s condition chooses it, as SciPy's) with `A^b`
  by Higham and Lin's Schur–Padé algorithm (2013) on the Schur form; the diagonal and superdiagonal written exactly
  after each squaring, as the paper's algorithm 5.1 (SciPy writes them before the first squaring only). A singular `A`
  falls back to `funm` for a positive power, as SciPy's; a negative power of it raises (SciPy answers NaN). Real where
  `A` is and every imaginary part is 0. In C++, `numerical::fractional_matrix_power`.

### Changed
- **`solve` of a float64 system of order 2000 or more as LAPACK's `dsgesv`**, with at most one right-hand side for 64
  rows: the LU factorisation in float32, the answer corrected in float64 by its residual until every column meets
  `dsgesv`'s bound (`‖r‖∞ ≤ ‖x‖∞ ‖A‖∞ ε √n`), its residuals at float64's level, the answer the direct solve's to
  rounding. Each operand goes to float32 scaled by a power of two, so none overflows where `dsgesv` falls back; a
  correction must divide the residual by 8, so a matrix too ill-conditioned for float32 falls back to the float64
  factorisation after a few (where `dsgesv` would run 30). Order 2000, four right-hand sides: 1.2 times faster on every
  thread of an M-series Mac or of six x86-64 cores, 1.3 to 1.4 times on one core; order 3000 1.3 to 1.6 times. In C++,
  `numerical::detail::mixed_precision_solve`. A float32 solve of a few right-hand sides takes the rows' path the
  float64 one takes (order 3000, four columns, one arm64 core: 5.9 → 2.1 ms).
- **float32 factorisations in single precision from order 500**: `solve`, `inv`, `cholesky`, `lu_factor` and
  `lu_solve` of a float32 matrix of order 500 or more factorise in float32, as NumPy's and SciPy's LAPACK does, where
  they computed in double and rounded; below 500, and every other function, as before (the double answer rounded).
  Backward stable at float32's precision. One core of an M-series Mac, order 2000: solve 51 → 24 ms, inv 139 → 58 ms,
  cholesky 27 → 16 ms, lu_factor 51 → 22 ms; order 500 1.6 → 1.2, 3.5 → 2.1, 0.8 → 0.7, 1.6 → 1.1 ms.
- **`logm` keeps real arithmetic** where `A` is real and its real Schur form triangular with no eigenvalue below 0 (an
  upper triangular `A` with no negative diagonal entry, or every eigenvalue real and at least 0), as SciPy's, where it
  made the form complex; the error estimate exponentiates the real `F` as SciPy's does. The powers whose norms choose
  the square roots are formed once each (`‖(T − I)ᵖ‖₁` for `p` = 2 to 5 took up to ten products a root), and the
  triangular square roots of `logm` and of the complex `sqrtm` go by blocks of 64 past order 64 (Deadman, Higham and
  Ralha's, as SciPy's `_sqrtm_triu`): each diagonal block entry by entry, the rest by products and triangular Sylvester
  equations, where every entry was a dot product in turn. One core of an M-series Mac, order 512 against SciPy 1.18:
  triangular 368 → 67 ms (SciPy 59), real eigenvalues 681 → 188 ms (242), complex pairs 437 → 287 ms (471); order 64
  1.9 → 0.4 ms (1.3). The logarithm agrees with the complex path's within 1e-12 and its imaginary parts are exactly 0.
- **`ldl` updates the trailing matrix row by row**, the rows being contiguous, where it went down the columns: the same
  operations on each entry in the same order, so the same bits. Order 1024 on one AVX-512 core, GCC: real 588 → 77 ms,
  complex 716 → 232 ms; order 256 5.4 → 1.8 ms; order 64 as before.
- **`expm` forms `A¹⁰` only where it can change the number of squarings** (Al-Mohy and Higham's `η₅ = min(η₃,
  max(d₈, d₁₀))` is `η₃` where `η₃ ≤ θ₁₃` or `d₈ ≥ d₆`): one product of order `n` fewer in most cases of degree 13, the
  same bits. Order 400 on one AVX-512 core 25.0 → 23.0 ms.
- **`solve_banded` of one sub- and one superdiagonal, and `solveh_banded` of one off-diagonal, take LAPACK's `gtsv`
  and `ptsv`, as SciPy does** (Gaussian elimination with partial pivoting on the three diagonals; `L D Lᴴ` without
  square roots), where the general band LU and band Cholesky made one call per entry: SciPy 1.18's answers byte for
  byte on 600 random systems, real and complex (other last bits than before). Order 10 000 on the M1 Pro:
  `solve_banded` 233 → 164 µs, `solveh_banded` 318 → 154 µs.
- **`solve_continuous_are` without `e` and with a well-conditioned `r` (condition below `1/√ε`) takes the Schur form of
  the Hamiltonian `[[Ã, −G], [−Q̃, −Ãᴴ]]`** (Laub, 1979; `G = B R⁻¹ Bᴴ`, the cross term `s` folded into `Ã` and `Q̃`),
  in real arithmetic for real operands, where the extended pencil of order `2m + n` went through the complex QZ; then
  Newton's step as before. Six AVX2 cores, GCC, `m = 256`, `n = 64`: 6.4 s → 0.39 s; `m = 64` 99 → 17 ms; residuals
  alike (graded `A` too). With `e`, or an ill-conditioned `r`, the pencil as SciPy. Other last bits.
- **`qr(a, pivoting=True)` as LAPACK's `geqp3`**: a copy stored by columns, where every step went down the columns of a
  row-major matrix; from 128 columns before the last, blocks of 32 as `laqps` (the reflections kept aside, each step's
  pivot column and row brought up to date alone, the rest by one product, a column whose norm downdate lost too much
  ending the block); the sums vectorised; `Q` formed by blocks of reflectors, as the QR's. The pivots are the same but
  past the numerical rank; other last bits. Order 1024 on one AVX2 core, GCC: 4.92 s → 0.20 s; 300 41 → 12 ms.
- **`logm`, `sqrtm`, `funm` and `expm` of a Hermitian matrix** (symmetric, if real, to the bit) take `V f(Λ) Vᴴ` from
  one eigendecomposition (`eigh`), as Armadillo's `expmat_sym`, `logmat_sympd` and `sqrtmat_sympd`, where the Schur
  form, square roots, Padé approximants or Parlett's recurrence ran; the result Hermitian where `f(Λ)` is real.
  `funm` is then right whatever the eigenvalues (a Hermitian matrix is always diagonalisable), its estimate `ε`.
  `expm` from order 64 (below, its Padé path is faster); `logm` keeps its general path where an eigenvalue is below
  10⁻²⁰ (SciPy's singular cases). Six AVX2 cores, positive definite, order 512: `logm` 418 → 30 ms, `sqrtm` 153 → 21
  ms, `expm` 45 → 26 ms; order 128: 13.2 → 1.7, 7.8 → 1.4, 2.4 → 1.4 ms. Other last bits for Hermitian inputs.
- **The generalized Schur form (`generalized_schur`, `solve_continuous_are`, `solve_discrete_are`) forms `Qᴴ A` and
  the Riccati pencil's deflation `Q₂ᴴ [H J]` by the matrix product**, where scalar loops went down columns: order 204
  12.0 → 0.5 ms for `Qᴴ A`. M1 Pro, `solve_continuous_are` with `m = 100`, `n = 4`: 151 → 123 ms; `m = 32` 6.5 → 5.6
  ms. Other last bits.
- **`solve_toeplitz` takes the five sums of each step of Levinson's recursion in one pass, in locals**, where two
  passes summed into a buffer the compiler stored and reloaded at each term: the same bits. Order 500, one right-hand
  side, M1 Pro: 775 → 333 µs (Clang), 695 → 251 µs (GCC 14); SciPy 1.18 445 µs.
- **Python: the decompositions release the GIL by their work**, from about 47 × 47 (`n³` past 10⁵), where a count of
  4096 elements held it to 64 × 64: four Python threads calling `eigh` of order 50 ran 1.0 times as fast as one, now
  4.0 times (`solve` 1.25 → 3.6; six AVX2 cores). `eigh`, `eigvalsh`, `eig`, `schur`, `svdvals`, `solve`, `inv`,
  `det`, `slogdet`, `cholesky` and the pencils.
- **`sqrtm`, `logm` and `funm` read their triangular recurrences' columns contiguously** (a copy of the column being
  solved), where they went down a row-major matrix: the same sums in the same order. Order 384: `logm` 220 → 202 ms,
  `funm` 133 → 126 ms. The same bits under Clang; under GCC, which fused the square root's multiply-subtract in one
  loop and not the other, the real `sqrtm` now fuses it as Clang always did (other last bits there).

### Fixed
- **`funm` of a matrix whose eigenvalues gather** (a Jordan block, eigenvalues 10⁻⁸ apart) was wrong, as SciPy's is,
  Parlett's recurrence dividing by their differences (an estimate of 1 said so): `funm(cos)` of a Jordan block of
  order 8 was off by 0.9 (SciPy's too), `exp` of three eigenvalues 10⁻⁸ apart by 10⁻² relatively. Where eigenvalues
  lie within 10⁻³ of the largest modulus (or of 1), Davies and Higham's Schur–Parlett algorithm now runs: the Schur
  form reordered by clusters, each cluster's block by Cauchy's integral on a circle about it (64 trapezoidal points,
  Hale, Higham and Trefethen's evaluation, which needs no derivative of `f`), the blocks above by the block recurrence;
  those cases now within 1 to 12 ε. `f` is then also called on the circles' points, after the eigenvalues, and must be
  analytic on their disks: a singularity there (log about 0) makes the circle's diagonal disagree with `f` at the
  eigenvalues, and the estimate 1. Well-separated eigenvalues keep Parlett's recurrence, SciPy's bits. The Python
  `funm` takes this path, and the Hermitian one, through `plan_funm` and `finish_funm`.
- **`solve_continuous_are` of a badly scaled equation** (a graded `A`, eigenvalues from 10⁻⁶ to 10⁶) lost up to 470
  times more precision than SciPy in some 3 % of such equations, the generalized Schur form of the complex pencil
  losing digits that SciPy's real one keeps (`make fuzz-scipy` failed on about one seed in three). The answer now takes
  one step of Newton's method (Kleinman, 1968: a Lyapunov equation in the closed loop, far cheaper than the pencil's
  QZ), kept only where it lowers the residual: an equation with eigenvalues near −2.6·10⁸ and −6.2·10⁸, residual
  1.3·10⁻⁷ of its terms (SciPy's 9.8·10⁻⁹), now 4·10⁻¹⁷. Other last bits for every continuous equation; the discrete
  one is unchanged. A numerically singular `r` is refused, as SciPy refuses it (the equation is in `R⁻¹`), where the
  pencil reported eigenvalues near the imaginary axis.

## 2026.10.41 — 2026-10-29

### Added
- **`logm`, as `scipy.linalg.logm`**: the principal logarithm by Al-Mohy and Higham's inverse scaling and squaring
  (2012) on the Schur form (an upper triangular matrix directly), as SciPy's `_logm_triu`: square roots until the
  Padé approximant of degree 1 to 7 suffices, its partial fractions by Gauss–Legendre quadrature, the diagonal and the
  superdiagonal written exactly; the norms of `(T − I)ᵖ` exact where SciPy estimates them; real where `A` is and the
  imaginary parts are negligible; stacks; SciPy 1.18's warnings (`LogmExactlySingularWarning`,
  `LogmNearlySingularWarning`, and a `RuntimeWarning` where `expm` does not give `A` back). In C++, `numerical::logm`.
- **`funm`, as `scipy.linalg.funm`**: a function of a matrix by its Schur form (a real matrix's made complex) and
  Parlett's recurrence, the callable called once with the eigenvalues, SciPy's error estimate (`disp`). In C++,
  `numerical::funm` (a `std::function` of the eigenvalues) and `funm_from_schur`.
- **`expm_frechet` and `expm_cond`, as `scipy.linalg`'s**: the Fréchet derivative of the exponential by Al-Mohy and
  Higham's algorithm 6.4 (2009) as SciPy's (`"SPS"`), or by the exponential of `[[A, E], [0, A]]` (`"blockEnlarge"`);
  the exponential's relative condition number from the derivative's Kronecker form. In C++, `numerical::expm_frechet`
  (`frechet_method`) and `numerical::expm_cond`.
- **C++: `detail::complex_atanh`**, `atanh` of a complex number as glibc's `catanh` (libc++'s loses digits for a small
  argument, which `logm`'s superdiagonal of two close eigenvalues meets).
- **`ldl`, as `scipy.linalg.ldl`**: the symmetric indefinite factorisation of a real symmetric, complex Hermitian or
  complex symmetric matrix (`hermitian=False`), `A = L D Lᴴ` (`L D Lᵀ`), by Bunch and Kaufman's diagonal pivoting as
  LAPACK's `sytf2` and `hetf2` (the pivots SciPy's up to order 64, where its `sytrf` is `sytf2`; its blocked panels
  beyond choose the same pivots but for ties of rounding), from the lower or the upper triangle; `(lu, d, perm)` as
  SciPy forms them, `perm` a tuple; a Hermitian diagonal's imaginary parts ignored with SciPy's `ComplexWarning`. In
  C++, `numerical::ldl_decomposition` (`ldl.hpp`).
- **`solve_continuous_are` and `solve_discrete_are`, as `scipy.linalg`'s**: the stabilising solutions of the
  continuous and discrete algebraic Riccati equations, with `e` and `s` as SciPy takes them, by SciPy's method (the
  extended Hamiltonian or symplectic pencil, balanced unless `balanced=False`, deflated, its stable deflating subspace
  from the generalized Schur form sorted with the left half-plane or the inside of the unit circle first; `R` never
  inverted), complex where an operand is. With `e` and balancing, SciPy 1.18 forms the solution with the unscaled `e`
  and answers a wrong one or raises (scipy/scipy#26555); here `e` is scaled as the pencil is. A discrete equation
  whose pencil has its eigenvalues on the unit circle is refused also for `m = 1`, where SciPy's symmetry check, in
  real arithmetic, cannot fail. In C++, `numerical::solve_continuous_are` and `solve_discrete_are` (`generalized.hpp`).
- **C++: `numerical::generalized_schur`**, the generalized Schur decomposition of a complex pencil as
  `scipy.linalg.qz(…, output="complex")` (LAPACK's `zgges`: Hessenberg-triangular reduction, single-shift QZ
  iterations with exceptional shifts, infinite eigenvalues split off), and its reordering as `ordqz` (`ztgsen`, an
  exchange refused as `ztgex2` refuses it).
- **`qr(a, mode, pivoting=True)`, as `scipy.linalg.qr`'s**: the QR factorisation with column pivoting (LAPACK's
  `geqp3`), `a[:, P] = Q @ R`, the column of largest remaining norm first so that `R`'s diagonal reveals the numerical
  rank, the norms downdated as LAPACK's; `(Q, R, P)` or `(R, P)`, `P` a tuple, SciPy's permutation, `R`'s diagonal
  real and non-negative as `qr`'s. In C++, `numerical::pivoted_qr_decomposition`.
- **`toeplitz`, `hankel`, `circulant` and `block_diag`, as `scipy.linalg`'s**: the structured matrices, of vectors (or
  matrices) promoted to one dtype as NumPy does, integers as `float64`; SciPy's batches of them are not taken. In
  C++, `numerical::toeplitz`, `hankel`, `circulant` and `block_diag` (`banded.hpp`).
- **`solve_toeplitz` and `solve_circulant`, as `scipy.linalg`'s**: a Toeplitz system by Levinson's recursion (SciPy's,
  real ones to the bit), `O(n²)` a right-hand side, given its first column and row (or the column alone, Hermitian);
  a circulant one by the Fourier transform, `O(n log n)`, refusing a near-singular circulant or, with
  `singular="lstsq"`, leaving its null eigenvalues out. In C++, `numerical::solve_toeplitz` and
  `numerical::solve_circulant` (`banded.hpp`).
- **`solve_banded` and `solveh_banded`, as `scipy.linalg`'s**: a banded system given in LAPACK's diagonal-ordered
  form, by the band's LU factorisation with partial pivoting (`gbsv`: `O(n l (l + u))` operations where a dense
  solve takes `n³ / 3`), and a Hermitian positive-definite one, from its upper or lower form, by the band's Cholesky
  factor (`pbsv`); a vector or a matrix of right-hand sides. Within rounding of SciPy's (which fails on a complex
  `1 × 1` band with a real `b`). In C++, `numerical::solve_banded` and `numerical::solveh_banded` (`banded.hpp`).
- **`polar`, as `scipy.linalg.polar`**: `a = u p` (or `p u`, `side="left"`) from the singular value decomposition, as
  SciPy forms it.
- **`sqrtm`, as `scipy.linalg.sqrtm`**: the principal square root of a square matrix or of each of a stack's, by the
  Schur method: in real arithmetic for a real matrix (Higham, 1987; a complex pair's 2 × 2 block by its own real
  root), real unless the matrix has a real eigenvalue below 0, then complex from its real Schur form made complex
  (SciPy's `rsf2csf`), so that root is `+i √|λ|` as SciPy's (a whole stack complex where one matrix needs it);
  where there is no root (a zero in a Jordan block) the entries that need one infinite, as SciPy's. Within 3e-14 of
  SciPy's values, its dtypes. In C++, `numerical::sqrtm` (real, refusing a real eigenvalue below 0, or complex) and
  `numerical::complex_sqrtm` of a real matrix.
- **`solve_sylvester`, `solve_continuous_lyapunov` (and `solve_lyapunov`) and `solve_discrete_lyapunov`, as
  `scipy.linalg`'s**: `A X + X B = Q` by Bartels and Stewart's method, the Schur forms of `A` and `B` and the
  triangular equation between them solved by blocks as LAPACK's `trsyl` (a pivot perturbed where `A` and `−B` share
  an eigenvalue, as LAPACK's); `A X + X Aᴴ = Q` through it; `A X Aᴴ − X + Q = 0` directly by its Kronecker system
  below order 10 and through the bilinear transformation from it, as SciPy's. Real throughout for real operands,
  complex where one is; single precision computed in double. SciPy's `solve_sylvester` of a complex `a` and a real
  `b` answers off by the size of the solution (it pairs `b`'s quasi-triangular form with the complex solver); ours
  solves it. In C++, `numerical::solve_sylvester`.
- **`expm`, as `scipy.linalg.expm`**: the matrix exponential of a square matrix or of each of a stack's, by scaling
  and squaring of a Padé approximant of degree 3 to 13 as Al-Mohy and Higham's algorithm (2009), SciPy's: the degree
  and the squarings from the exact norms of `A²` to `A¹⁰` and the approximant's backward error bound (squarings added
  for a matrix far from normal), an upper triangular matrix's diagonal and superdiagonal exact at each squaring.
  Within rounding of SciPy's values; single precision computed in double (SciPy's single overflows to NaN where the
  double does not); an infinite or NaN entry raises, where SciPy returns NaNs. In C++, `numerical::expm`.
- **`schur(a, sort=...)`, as `scipy.linalg.schur`'s**: the eigenvalues a selection holds moved to the leading block
  of `T`, `(T, Z, sdim)` returned, `sdim` their count; `"lhp"`, `"rhp"`, `"iuc"`, `"ouc"` or a callable (the real
  and imaginary parts of each eigenvalue for a real `T`, the eigenvalue for a complex one), a real pair moved, and
  counted twice, where either of its two is selected; LAPACK's `gees` and `trsen` (MATLAB's `ordschur`). In C++,
  `schur_decomposition`'s constructor taking a predicate, `sort`, `reorder` (a choice per eigenvalue) and `values`.
  `schur` also takes SciPy's `lwork`, `overwrite_a` and `check_finite`, which it does not need.

### Changed
- **A product of mismatched operands names both shapes** (`matmul: a is 2 × 3 and b is 2 × 3: a's 3 columns do not
  match b's 2 rows`), from `@` and `numerical.matmul`, where it said `einsum: inconsistent extent for a repeated
  label`; **writing into a `Tensor`** (`t[0] = 1`) raises a `TypeError` that says it is immutable and how to build a
  changed one, where it was an `AttributeError`.
- **`expm` of a complex matrix** forms the moduli of `A` once for the backward error bound of every degree it tries
  (each `|aᵢⱼ|` a `hypot`, recomputed for each of up to 79 steps): order 131 on six AVX2 cores 12.6 → 5.3 ms. The norms
  may move by a unit in the last place.
- **CMake: the `numerical` target gives GCC consumers `-ffp-contract=on`**, the flag the headers want for the wheels'
  bits (a consumer that wants no fusion sets the target property `NUMERICAL_FP_CONTRACT_OFF`). PyPI: links to the
  documentation and the release notes, a classifier per Python version, `Typing :: Typed`.
- **Development**: `make check-push` builds and runs the tests as CI's linux-arm job does (`make ci-arm-gcc`, Ubuntu
  24.04's g++ 13 on arm64 in a container); `make bench-fuzz FAMILY=scipy` draws the scipy.linalg functions against
  SciPy, and `make bench-python` adds a SciPy section, both apart from the NumPy figures BENCHMARKS.md follows;
  `make fuzz-scipy` (in `make check-release` and the weekly long run) judges 18 scipy.linalg functions by their
  backward error against SciPy's, and the matrix functions, `schur`, `polar`, `ldl`, `qr` with pivoting, Sylvester and
  Lyapunov at scales 1e200 and 1e-200.
- **`eigh(a, b)` and `eigvalsh(a, b)` of order 2048 and more (3072 complex) reduce the pencil to standard form by
  blocks, as LAPACK's `sygst`**: `L⁻¹ A L⁻ᴴ` in some `n³` operations on its lower triangle, where two whole triangular
  solves took `2 n³`. Other last bits there; below, the two solves as before, faster on many threads. The reduction
  at order 3072: six AVX2 cores 683 → 335 ms (complex 1749 → 884), ten AVX-512 cores 423 → 224 ms (complex 900 →
  528), M1 Pro 204 → 161 ms (complex 724 → 684).
- **A triangular solve of several right-hand sides takes each row's terms in one pass** (`solve_triangular`,
  `lu_solve`, `cho_solve`, the factorisations' solves): the rows of a block up to 32 subtract their terms from the
  unknowns held in registers, where each term was its own pass over the row. The same bits in `double` and complex;
  in `float`, compiled with `-ffp-contract=on`, the last bits of some elements. Order 200, 16 right-hand sides: six
  AVX2 cores 46 → 31 µs, complex 139 → 113 µs; ten AVX-512 cores, complex 117 → 84 µs; M1 Pro 34 → 22 µs; order 50,
  four right-hand sides, M1 Pro 3.1 → 1.3 µs.
- **`eigh`, `eigvalsh` and their complex forms run each step's product with the reduced matrix longest rows first**:
  its tasks of 32 rows, of 528 terms for the first and some `32 m` for the last, went to the threads in that order,
  and the last left one thread working alone. The same bits. Ten AVX-512 cores, order 2000: `eigvalsh` 193 → 182 ms,
  `eigh` 352 → 335 ms, complex 871 → 822 ms; M1 Pro, eight threads: `eigvalsh` 254 → 235 ms, complex 719 → 673 ms.
- **The LU of orders up to some 1000 on several threads synchronises its threads once a panel where it did twice**:
  each block of the trailing update beside the next panel solves its own rows of `U₁₂` before taking its product,
  where all of them were solved first in a parallel loop of their own (from 512 trailing columns, and on one thread,
  as before). The same bits. Ten AVX-512 cores, order 531: 2.24 → 2.09 ms, complex 7.01 → 6.89 ms; four, complex 300
  1.88 → 1.70 ms; six AVX2 cores, complex 200 1.00 → 0.87 ms; M1 Pro, four threads, 300 0.48 → 0.42 ms, complex 531
  8.56 → 7.59 ms.
- **`lu_solve` and `cho_solve` read their operands where they lie and copy the right-hand side once**: the factor and
  `b` as Tensors or NumPy arrays (strided ones too), the interchanges of a tuple or list read directly, in one call
  from Python where `cho_solve` took two `solve_triangular`s, each a conversion, a copy and a check of the triangle;
  `cho_solve` now checks the triangle and `b` once, and an overflow between its two solves is the result's, as
  `lu_solve`'s and SciPy's. The same bits. M1 Pro, NumPy right-hand sides: `cho_solve` of order 8 2.7 → 0.6 µs (SciPy
  5.7), 200 26 → 19 µs (SciPy 22), 1000 316 → 260 µs (SciPy 391); `lu_solve` of order 8 1.1 → 0.7 µs (SciPy 5.3).
- **`dct`, `idct`, `dst` and `idst` read a real NumPy array where it lies** (and `dctn` and the others, along their
  first axis), as the Fourier transforms do, where it was copied into a Tensor first. The same bits. M1 Pro, DCT-II
  of 1000 lines of 64 points 72 → 49 µs, of 1024 points 0.70 → 0.61 ms (SciPy 2.6).
- **On x86-64, `dct`, `idct`, `dst` and `idst` run each line where `std::fma` is an instruction**: a function built
  for AVX2 and FMA (`with_fma_instruction`), taken where the processor has them and the path's products are fused,
  where the wheels' code, built for the base x86-64, called the C library's `fma` for each of the products around the
  Fourier transform. The same bits (a fused multiply-add is rounded once either way). Ten AVX-512 cores, one thread:
  DCT-II of 1024 points 6.9 → 5.5 µs, of 4096 24.7 → 19.4 µs; DCT-IV of 1024 7.6 → 4.8 µs, of 4096 25.6 → 16.0 µs.
- **`dct`, `idct`, `dst` and `idst` keep each length's tables, formed as the Fourier transforms form theirs**: the
  roots `e^{−iπa/d}` from one table of `8n` roots in double-double arithmetic (`unit_roots`), on the threads, where
  each call formed them anew with the system's `cos` and `sin` (which differ between glibc, macOS and Windows); and
  their complex products as the path's kernels form them (fused on the vector paths), where `std::complex`'s left it
  to the compiler. Other bits than before, the same on every platform for a path. M1 Pro: DCT-II of 1024 points 6.5
  → 4.0 µs (SciPy 6.2), of 100 000 736 → 467 µs (SciPy 483); DCT-IV of 1024 9.7 → 3.5 µs (SciPy 6.4), of 100 000
  1045 → 340 µs (SciPy 527); DCT-II of 1000 lines of 1024 0.69 → 0.63 ms (SciPy 2.6).
- **A DCT-IV or DST-IV of an odd length takes one Fourier transform of its own length**, where it took one of twice
  its length, half of it zeros: as `n` is odd, the `8n`-th roots split into eighth roots, two signs on the points and
  one on the values (the characters of `2j + 1` and `2k + 1` modulo 8), times `n`-th roots, a permutation of the
  points and of the frequencies. Other bits than before. M1 Pro, 1023 points 20.9 → 11.5 µs (SciPy 8.3).
- **`solve_triangular` and `lu_solve` check their operands in one vectorised pass**, where every entry of the
  triangle was tested one at a time, and `lu_solve` checks its factor once rather than in each of its two solves: the
  whole matrix at once, then the triangle entry by entry only where that finds an infinity or a NaN (the other
  triangle may hold anything, as before). M1 Pro: `lu_solve` of order 500 152 → 82 µs (SciPy 72), 2000 2.62 → 1.62
  ms (SciPy 1.50); `solve_triangular` 500 73 → 45 µs (SciPy 70), 2000 1.38 → 0.81 ms (SciPy 1.89). An overflow between
  `lu_solve`'s two solves is now the result's (`inf`, and NaN where `0 · ∞`), as SciPy's, where it raised that the
  right-hand side held an infinite entry. A matrix both singular and holding a NaN raises the NaN's error.
- **A complex vector times a Fortran-ordered matrix (`x @ B`) runs at the vector speed of a C-ordered one on x86-64**
  (each register's complex numbers loaded from as many columns, where one column at a time was summed by scalar
  multiply-adds), and **a complex vector times any matrix takes as many threads as its work pays for** (a complex term
  counted as the four real multiply-adds it is: a product of 406 × 583 ran on three). The same bits. Ten AVX-512
  cores, one row of complex64 by 406 × 583 in Fortran order 84 → 16 µs, complex128 91 → 26 µs (NumPy 8 and 11);
  C-ordered complex64 30 → 17 µs.

### Fixed
- **`logm` and `sqrtm` of a matrix with entries past √DBL_MAX ≈ 1.3e154**: `logm` never returned (a finite input
  hung the caller) and the complex `sqrtm` was NaN. A real Schur form's 2 × 2 blocks are now scaled by a power of two
  before their eigenvalue is taken (`b·c` overflowed, the rotation came out NaN); the same bits wherever nothing
  overflowed. Both are right from 1e-300 to 1e300, and `logm` refuses (`LinAlgError`) a triangular form whose square
  roots are not finite rather than iterate for ever.
- **`solve_continuous_are` and `solve_discrete_are` of `complex64` operands** checked `q` and `r` Hermitian at
  double precision's spacing, and refused a `q` formed as `B Bᴴ` in single precision that SciPy accepts: they are
  checked at their own precision, as SciPy's.
- **GCC 13 builds with `-Werror`** (Ubuntu 24.04 on arm64, at `-O3`) stopped on a `-Warray-bounds` in `ldl.hpp` on a
  path that cannot run.
- **The singular values of an exactly rank-deficient matrix keep the exact zeros LAPACK keeps**: `svdvals` of
  `[[0, 0], [1, 1]]` was `[√2, 1.3e-16]` (LAPACK `[√2, 0]`), so Julia's `cond(·, 2)` through `numerical_blas` came out
  finite. The bidiagonal reduction's reflectors are now LAPACK's (`dlarfg`'s `I − τ w wᴴ`, `w₀ = 1`), as the QR's are
  since 2026.10.21, where unit reflectors rounded `1/√2` on exact inputs: since 2026.10.39 the singular values alone
  come from dqds, which keeps every relative digit of the bidiagonal, the rounding's too. `svd` and `svdvals` change in
  their last bits; on these matrices they are LAPACK's to the bit.
## 2026.10.40 — 2026-10-28

### Added
- **`solve_triangular`, and factorisations kept to solve with again** (`scipy.linalg`'s names and signatures):
  `numerical::solve_triangular(a, b, lower, op, unit_diagonal)` in C++, `numerical.solve_triangular(a, b, trans,
  lower, unit_diagonal)` in Python, for `A`, `Aᵀ` or `Aᴴ`, the other triangle never read; `lu_factor` → `LUFactor`
  (the pair `(lu, piv)` with LAPACK's interchanges, SciPy's to the index) and `lu_solve`, `cho_factor` →
  `CholeskyFactor` (`(c, lower)`) and `cho_solve`, each factor also an object with `.solve(b)`. M1 Pro, 50 solves
  with one matrix of order 500: 88 ms by `solve`, 8.3 ms by `lu_factor` and `lu_solve` (SciPy 3.8 ms); a triangular
  system of order 2000 with one right-hand side 1.95 ms (SciPy 2.16 ms, `solve` 37 ms). Many right-hand sides by halves,
  as a recursive `trsm` (one matrix product as deep as each half), the columns by blocks of 64 on the threads, the
  transpose read in place, and a NumPy `a` (float64 or complex128, C order) where it lies: order 1000 with 1000
  columns 3.8 ms (SciPy 4.4 ms), transposed 4.6 ms (SciPy 4.1 ms), order 4000 with 64 columns 9.7 ms (SciPy 8.8 ms).
- **The symmetric-definite pencil `A x = λ B x`** (`scipy.linalg.eigh(a, b)`, LAPACK's `sygvd`):
  `symmetric_eigen(a, b, method)` and `hermitian_eigen(a, b, method)` in C++, `eigh(a, UPLO, b=b, method=...)` and
  `eigvalsh(a, UPLO, b=b)` in Python (`b` keyword-only, `UPLO` holding NumPy's place). `B = L Lᴴ`, `L⁻¹ A L⁻ᴴ`
  diagonalised by the method asked, its vectors `y` the pencil's `L⁻ᴴ y`, `B`-orthonormal; each matrix read in its
  lower triangle (or upper, `UPLO="U"`), of the diagonal its real part. M1 Pro, order 1000: 91 ms (SciPy 137 ms), the
  values alone 97 ms (SciPy 1.29 s); order 400 12.5 ms (SciPy 12.9 ms).
- **The Schur decomposition** `A = Z T Zᴴ` (`scipy.linalg.schur`, LAPACK's `dgees`/`zgees`): `schur_decomposition<T>`
  in C++ (`t()`, `z()`), `schur(a, output="real")` → `(T, Z)` in Python, `"complex"` (`"c"`) giving a real matrix's
  triangular form; the reduction and the iterations of `eig` (multishift with aggressive early deflation past order 200
  real, 100 complex), not balanced, as `dgees` scales none. SciPy's `sort` is not taken. M1 Pro, order 1000: real
  305 ms (SciPy 410 ms), complex 1.02 s (SciPy 2.39 s); order 100 1.96 ms (SciPy 4.46 ms).
- **The cosine and sine transforms of `scipy.fft`**: `dct`, `idct`, `dst`, `idst` (`fft.hpp`, and `numerical.fft` with
  `dctn`, `idctn`, `dstn`, `idstn`), types 1 to 4, `n`, `axis`, `norm` and `orthogonalize` as SciPy's (a complex input its
  real and imaginary parts each; `overwrite_x` and `workers` taken and not needed). DCT-I and DST-I by the real transform
  of the even or odd extension, DCT-II by Makhoul's reordering and one real transform of `n` points, DCT-III its inverse,
  DCT-IV by a complex transform of `n/2` points (`2n` for an odd `n`), the sines from the cosines (points reversed or of
  alternate signs). M1 Pro against SciPy on every core: 1000 lines of 1024 at parity (0.85–1.2×), type 1 of 100 000
  points 4–5× as fast; one line of 100 000 points 1.5–1.9× SciPy's time and type 4 of 1023 points 3.7×: open targets.

### Changed
- **`einsum` permuting the axes of a NumPy matrix whose rows lie apart reads it where it lies** (every other row of
  a wider array: `detail::permuted` takes the rows' distance), where one past 65 536 elements was copied first: M1 Pro,
  `"ij->ji"` of every other row of 620 × 260 52.6 → 32.6 µs.
- **A complex result is no longer zeroed before it is written** (`buffer<std::complex<R>>(n)` and `resize(n)` leave
  the elements as their memory holds them, as for `double`; `buffer(n, T {})` still zeroes): std::complex's default
  constructor zeroed every element of every complex result first. Ten AVX-512 cores, `matmul` of `complex128`
  914 × 2 by 2 × 337 404 → 102 µs, 200 × 50 by 50 × 300 129 → 61 µs, 964 × 184 by 184 × 61 292 → 221 µs. Built
  without NDEBUG, such an element holds NaN parts, so that code relying on zeros fails its tests.
- **A product of NumPy arrays in Fortran order writes C fresh** (`gemm_at`, `gemm_bt`, `gemm_atbt` take `c_start`; the
  complex tiles write a C that holds nothing without reading it), where C was zeroed first: ten AVX-512 cores,
  914 × 2 by 2 × 337 `complex128` in Fortran order 592 → 520 µs. The same bits.
- **Complex products of a few rows on x86-64 stream B's rows, by chunks of columns on the threads**
  (`few_rows_complex_x86`: one or two rows always, three or four past 65 536 elements of B), where the packed tiles read
  B down slivers of columns and kept a product of under 70³ multiply-adds on one thread. Ten AVX-512 cores, one row of
  `complex128` by 583 × 406 155 → 136 µs on one thread, 257 → 53 µs on all; of `complex64` 111 → 25 µs on all; by
  2000 × 2000 14.6 → 6.8 ms and 2.15 → 1.37 ms; two rows by 583 × 406 161 → 65 µs, four 189 → 91 µs on all. The
  same bits: each panel's sums as the complex tile forms them.
- **Shallow `double` and `float` products on x86-64 hold each element's sum in a register over the whole depth**
  (`plain_row_x86`, the plain loop by rows: four vectors of columns at a time, from C or from zero), where each step
  of the depth read and wrote the row of C again after it was zeroed: ten AVX-512 cores, one thread, 469 × 3 by 3 × 84
  26 → 13 µs, 42 × 7 by 7 × 453 23.5 → 9.4 µs, 1000 × 5 by 5 × 1000 1085 → 477 µs. The same bits.
- **A product into a C that holds nothing writes its first panel's tiles fresh on x86-64** (`writes_fresh`: sums
  from zero, C neither zeroed first nor read), where C was zeroed in a pass of its own, then read back by every tile:
  ten AVX-512 cores, 914 × 2 by 2 × 337 `complex128` 519 → 405 µs on one thread, 227 → 142 µs on all. The same bits.
- **A complex product of one sliver of columns reads A where it lies on x86-64** (`tile_a_in_place`, B at most eight
  `complex128` columns on the AVX-512 path, four on the AVX2 one, twice as many `complex64`), where A was packed for
  tiles that read each of its elements once: ten AVX-512 cores, 430 × 607 by 607 × 6 `complex128` 495 → 257 µs on one
  thread, 283 → 117 µs on all. The same bits.
- **A product's last tile short of rows computes those rows alone on x86-64** (`through_rows`, each tile templated on
  its rows), where it computed a whole tile into a copy (six rows of complex products, twelve of real ones): one row
  of `complex128` by 583 × 406 497 → 157 µs, of `complex64` 188 → 80 µs (ten AVX-512 cores, one thread); two rows
  503 → 180 µs. The same bits.
- **`svdvals` and the QR's `R` alone skip the last block of reflectors** (`householder_reflect`'s `reflectors`): a
  tall or square matrix's last block, which no update reads, is no longer gathered, nor the only block of one of 32
  columns or fewer. M1 Pro, `svdvals` of 484 × 31 213 → 172 µs, 206 × 20 63 → 48 µs, 23 × 103 55 → 42 µs; ten
  AVX-512 cores 484 × 31 288 → 205 µs. The same bits.
- **A non-square `svd`'s `U` is taken through the QR's reflectors** (`detail::apply_q`, as LAPACK's `dormqr`), where
  `Q` was formed and then multiplied in: a matrix product and a matrix fewer. Six AVX2 cores, one thread: 1000 × 100
  6.1 → 4.6 ms, 500 × 50 1.3 → 1.1 ms, 2000 × 200 28.1 → 25.4 ms; every thread 1000 × 100 4.7 → 3.9 ms; M1 Pro
  about the same; Linux, the peak of a 20 000 × 200 `svd` 4.7 → 4.0 times the matrix. The last bits of `U` change.
- **Products of a few rows on arm64 read B where it lies, by blocks of columns on the threads** (`few_rows`, the
  x86-64 path's, now shared): `double` up to four rows, `float` one row or five to fifteen (below the AMX's sixteen),
  where the NEON tile packed the whole of B. M1 Pro, every thread: `float` 6 × 200 by 200 × 400 30.9 → 10.9 µs,
  15 × 300 by 300 × 300 53.0 → 18.4 µs; `double` 4 × 1000 by 1000 × 512 72.2 → 40.4 µs, one row by 400 × 600
  31.1 → 18.8 µs. On x86-64 a block now weighs four rows' work whatever the rows, so fewer than four take more
  threads (ten AVX-512 cores, 1 × 400 by 400 × 600 27.4 → 18.1 µs). The same bits.
- **`fft` and `ifft` of a contiguous line load and finish it vectorised** (`fft_load_line`, `fft_finish_line`): the
  copy into the passes' input, the conjugation of an inverse and the scaling, where each element was copied alone, its
  bounds and flags reloaded at every element. The same bits. One thread, M1 Pro: 1024 `complex64` points 2.14 →
  1.56 µs, 4096 `complex128` 15.2 → 13.8 µs; ten AVX-512 cores: 1024 `complex64` 2.38 → 1.44 µs, 4096
  `complex128` 18.9 → 14.7 µs (FFTW 10.4).
- **`rfft` of an even length checks its input's finiteness in one vectorised pass** (`detail::all_finite`, now for
  `float` as for `double`, moved to `simd.hpp`) and copies it as one block, where each pair of values was checked
  and copied alone. The same bits. One thread, ten AVX-512 cores: 4096 `float32` points 6.2 → 5.2 µs under Clang,
  7.7 → 5.7 µs under GCC; M1 Pro 5.75 → 4.94 µs.
- **Small complex products on x86-64 stay on the calling thread** (below 70³ multiply-adds of `complex128` and 84³ of
  `complex64` on the AVX-512 path, 52³ on the AVX2 path), where the threads cost more than they shared: ten AVX-512
  cores, all threads, order 48 `complex128` 19.9 → 12.1 µs, `complex64` 9.7 → 6.0 µs, order 64 `complex64` 16.0 →
  14.3 µs; six AVX2 cores, order 48 21.9 → 19.5 µs. The same bits (a product's bits do not depend on its threads).
- **`asarray` of a nested list or tuple of floats, ints and complex numbers reads it in one walk in C**
  (`_asarray_nested`), where Python gathered its values and shape first: M1 Pro, 1000 × 64 floats 53 → 1.4 ms (NumPy
  2.3 ms), 2 × 2 8.4 → 0.44 µs. The same values; anything else (another kind of number, a ragged list, an int past a
  double's range) is read as before, with the same errors.
- **`svd_decomposition`, `symmetric_eigen` and `eigen_decomposition` of an expiring matrix scale it in its own
  storage** (`matrix&&` constructors, as LU, Cholesky and QR had), where they copied it first: one matrix less at the
  peak of `eigh` and `eig` (from Python: `eigh` of order 3000 9.4 → 8.5 times a matrix's size, `eig` of order 2000
  12.1 → 11.3), and one pass less over the matrix; a wide `svd` takes its adjoint the same way. The peak of `svd`
  falls later, unchanged. The same bits.
- **The symmetric divide and conquer (`eigh`, `eigvalsh`'s vectors) solves blocks of up to 25 rows by QL**, LAPACK's
  `dstedc` size, where it took them up to 32: their QL's error, which grows with the block, weighed on the whole. On
  Wilkinson's W61 the residual `‖T V − V Λ‖` falls from 0.22 to 0.10 `n ε ‖T‖` (LAPACK's `dstevd` 0.098), on a
  random tridiagonal of order 60 from 0.30 to 0.19; ten AVX-512 cores, orders 40 to 1000, the same time. The last
  bits of `eigh` change.
- **`svd` holds six matrices less at its peak**: the divide and conquer's merge reorders its bases in place, row by
  row (each row of the result reads only that row of the old basis), where it built a sorted copy of each; it writes
  its arrow's vectors in the storage of the gaps the secular equation left (their product formed once in place); and
  the factored matrix and the bidiagonalisation's bases are freed as soon as they are read no more. Linux, peak rise
  of a square `svd`: order 1000 19.1 → 12.0 times a matrix's size, 2000 18.0 → 11.5, 3000 14.5 → 9.0; the time the
  same (ten AVX-512 cores, order 1000 on every thread 172 → 164 ms). The same bits.
- **The QR factorisation looks ahead from three threads**: one task updates the next panel and factorises it while
  the others update the columns past it, a slice each, where every panel waited for the whole update and the update
  for every panel. Ten AVX-512 cores, the reflections of order 1024: four threads 22.1 → 16.7 ms, eight 19.8 →
  14.2 ms; order 512 on four 4.75 → 3.37 ms, 256 1.18 → 0.98 ms. M1 Pro, order 1024: three threads 19.1 → 14.5 ms,
  eight 18.3 → 16.7 ms. One and two threads as before. The same bits.

## 2026.10.39 — 2026-10-27

### Added
- **The fast Fourier transform, as `numpy.fft`** (`fft.hpp`; `numerical.fft` in Python): `fft`, `ifft`, `rfft`,
  `irfft`, `hfft`, `ihfft` and `fftshift` along an axis, in C++; `numerical.fft`'s `fft`, `ifft`, `fft2`, `ifft2`,
  `fftn`, `ifftn`, `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq`,
  `fftshift` and `ifftshift` with NumPy's points, axes, scalings (`norm`) and errors; `float32` and `complex64` in
  single precision. Any length: Stockham passes of radices 2, 3, 4, 5, 8 and 16, every other prime to 61 by its own
  sum, Bluestein's convolution past them; twiddle factors computed in double-double (each the correctly rounded root);
  a real transform of even length by the complex one of half its length. Within a fraction of ε·log₂ n of the exact
  transform (RMS). Two sets of bits only, each the same on every machine and compiler: the portable path's, its
  products rounded apart, and the vector paths' (NEON, AMX, AVX2, AVX-512), one fused complex product; a line has the
  same bits alone, in a batch and on any threads. Plans kept per length and type (the 32 most recent). Six AVX2 cores,
  one line: 1000 complex points in 4.3 µs, 1.2–2.0× FFTW's time for complex transforms, rfft 1.7–1.9× faster than fft.
  Lines of a batch transformed a register of them at a time on the vector paths, each line's bits its own: M1 Pro,
  `complex64` lines 2.1–2.9× faster than one at a time, 64 lines of 64 points 16 → 9 µs; six AVX2 cores, 1024 lines
  of 16 points 82 → 43 µs, along the first axis of 64 × 1024 346 → 222 µs. A line of 4 MiB and more in four steps
  that the threads share, its rows written down the output's columns as they are transformed (M1 Pro, `complex128`
  2²⁰ points 21.8 → 11.6 ms on one thread, 5.2 ms on all; NumPy 19.1; 2¹⁸ points 3.6 → 2.1 ms on one thread; ten
  AVX-512 cores, 10⁶ points 26.0 → 19.7 ms on one thread, 9.2 → 4.6 ms on all);
  AVX-512's registers on its path (ten AVX-512 cores, `complex128` 4096 points 14.0 → 9.3 µs, FFTW 10.0); NEON's on
  arm64 (M1 Pro, one line of `complex64` 2.0–2.4× faster, 2²⁰ points 17.9 → 8.3 ms; `complex128` 1.1–1.3×), its
  passes of radix 3, 5 and 8 too (`complex64` 1000 points 4.1 → 2.4 µs, 5⁶ 96 → 62 µs). A real input's `fft` and
  `ifft` by its real transform and the Hermitian symmetry (M1 Pro, 1000 points 5.0 → 3.0 µs, 65536 640 → 354 µs); a
  NumPy array of one of the four dtypes read where it lies, not copied first (1000 lines of 1024 `complex128`
  4.1 → 2.9 ms). Bluestein's convolution over a length of factors 2, 3 and 5 where the power of two would
  nearly double it (ten AVX-512 cores, 65537 points 7.3 → 4.3 ms, 16411 1.24 → 0.66 ms), and, for a length with a
  prime factor `p` past 61 at least 16 times `p`, over `p` points alone, in two steps (1009·64 points 2.8 → 1.5 ms,
  67·2¹⁴ 112 → 47 ms). The passes of the odd radices from 7 to 61 in the vector units' registers too (ten AVX-512
  cores, one thread: 44 100 points 1.18 → 0.62 ms, 30 030 1.05 → 0.62 ms, 61·256 0.62 → 0.21 ms, `complex64` 4.8×;
  M1 Pro 1.5–2.0×, `complex128` with radix 31 or 61 even). A transform's plan built with no lock held (a transform
  of another length no longer waits on it), its roots of unity computed on the threads (M1 Pro, 2²² points 61 → 27 ms,
  10⁶ 14.5 → 6.4 ms; the same roots); `fftshift` and `ifftshift` of several axes in one copy that the threads
  share (`numerical::fftshift(a, axes)`; M1 Pro, two axes of 2048² `complex128` 31.3 → 6.8 ms, 256² 308 → 34 µs).

- **`cholesky_decomposition::solve` and `qr_decomposition::solve` of a matrix** of right-hand sides, every column at
  once (C++): Cholesky's row by row over the columns, the threads sharing them, each column the vector solve's bits;
  QR's `Qᴴ B` through the matrix product kernel, then `R`'s back substitution over the columns.

### Changed

- **Products of a few rows on arm64 read B where it lies, by blocks of columns on the threads** (`few_rows`, the
  x86-64 path's, now shared): `double` up to four rows, `float` one row or five to fifteen (below the AMX's sixteen),
  where the NEON tile packed the whole of B. M1 Pro, every thread: `float` 6 × 200 by 200 × 400 30.9 → 10.9 µs,
  15 × 300 by 300 × 300 53.0 → 18.4 µs; `double` 4 × 1000 by 1000 × 512 72.2 → 40.4 µs, one row by 400 × 600
  31.1 → 18.8 µs. On x86-64 a block now weighs four rows' work whatever the rows, so fewer than four take more
  threads (ten AVX-512 cores, 1 × 400 by 400 × 600 27.4 → 18.1 µs). The same bits.

- **The eigenvectors of `eig` on the threads**: each vector's triangular solve, its normalisation and the final
  transpose (the same bits on any number of threads; M1 Pro, order 800: real 284 → 215 ms, complex 968 → 715 ms).
  `svd`'s `vh()`, the conjugate transpose of a wide matrix, by blocks on the threads; `svdvals` and `eigvalsh` find
  their scale and copy the matrix by bands on the threads (a wide one by blocks); a complex matrix's finiteness check
  on the threads, as a real one's. The same bits.

- **`svd`, `svdvals`, `eigh` and `eigvalsh` scale the matrix by a power of two** (its largest entry's), as `eig`
  already did, where they divided it by its largest entry: the scaling and its undoing are now exact (a diagonal
  matrix of 7, 14 and 25 gives exactly 7, 14 and 25, where 7/25·25 and 14/25·25 missed); their last bits change.
- **`dgeev`'s left eigenvectors from the same Schur form as the right ones** (`eigen_decomposition`'s new
  `left_vectors()`, as LAPACK's `dtrevc` side L: `S = J Tᴴ J` solved as the right vectors are), where a second
  decomposition of `Aᵀ` was matched to the eigenvalues by distance: each left vector now belongs to its eigenvalue
  by construction, a cluster or a multiple eigenvalue included, and `jobvl = 'V'` takes one decomposition, not two.
  Their last bits change.
- **A rank-deficient `lstsq` through the matrix product kernel**: its coefficients `Uᴴ B` and its solution `V·(Σ⁺Uᴴ B)`
  (ten AVX-512 cores, order 512, 64 right-hand sides: 212 → 84 ms); its last bits change.

- **`dgetrs` and `dpotrs` of eight right-hand sides and more by two triangular solves of blocks** (`dtrsm`'s, as
  LAPACK's), where each column was substituted alone (M1 Pro, order 512, 512 columns: `dgetrs` 36 → 6.3 ms, with
  `T` 143 → 7.8 ms, `dpotrs` 177 → 4.2 ms; ten AVX-512 cores 35 → 4.4, 118 → 6.1, 154 → 3.2 ms); fewer columns as
  before. Their last bits change.

- **Buffers from 1 MiB keep their blocks when freed** (four at most, each under 16 MiB on Linux, where huge pages take
  over, and under 32 MiB elsewhere): the next buffer one fits takes it back, its pages already in place, where the
  system allocator handed back fresh ones, each faulted in and zeroed at its first write (M1 Pro: FFT of 4096 lines
  of 64 points 380 → 182 µs, rfft of 2²⁰ points 3.5 → 2.3 ms, a sum of two vectors of 2²⁰ doubles 375 → 150 µs, the
  decompositions of order 512 5–10 % faster under Clang; Linux, glibc reusing blocks of one size already, 2–6 %).
  At most 128 MiB is kept on macOS.

### Fixed

- **The determinant of a singular matrix whose other pivots overflow** is 0, as documented, not NaN (∞·0): a finite
  product is kept as it was, signed zero included.
- **A complex LU with a subnormal pivot** (below the smallest normal number) divides by it, as LAPACK's `zgetf2` does,
  where its reciprocal overflowed to infinity and the factorisation and solves gave NaN; every other pivot keeps its
  bits.
- **The SVD of a matrix graded up** (its bidiagonal small at the top, large at the bottom, as a diagonal from 2⁻⁴¹⁶
  to 1 in steps of 2²⁶) converges: the bidiagonal QR iteration chases each block's bulge from its larger end, as
  LAPACK's `dbdsqr` does, where from the top alone it never converged and `svd_decomposition` (divide and conquer,
  whose small blocks it decomposes, and `bidiagonal_qr`) threw `convergence_error`. The last bits of a decomposition
  whose block is larger at its bottom change.
- **The singular values alone** (`singular_values`, `svdvals`, `svd(compute_uv=False)`, and those `lstsq` reports
  beside a QR solution) by the dqds algorithm on the bidiagonal (LAPACK's `dlasq1`, which NumPy's `dgesdd` takes for
  them), where the implicit-shift QR iteration found them to absolute accuracy only: a bidiagonal's small values to
  high relative accuracy, as NumPy gives them, where QR took one of 5·10⁻³³ of the largest for zero (the bidiagonal
  with diagonal 1, superdiagonal 2 and a last entry of 2⁻¹⁰⁰). Where a shifted transform's numbers are not finite
  (entries 10²⁹⁰ apart), it is retried unshifted and then guarded against overflow, as LAPACK means to: LAPACK's own
  test of that case never fires, and it returns NaN (so does NumPy on such bidiagonals). The
  last bits of every singular value change. QR in its place if dqds does not converge within 100 steps per value (not
  observed).

## 2026.10.38 — 2026-10-25

### Changed
- **A complex vector times a matrix (`x @ B`, `einsum("j,jk->k")`) has the bits of its row in a product of a matrix by
  B** past the portable path, as on it already for finite parts: its terms rounded as the path's complex product rounds
  them (the x86-64 complex tiles' panels, `Re x · B` and `Im x · B` from zero and then crossed; arm64's real kernel's
  blocks, `Re x · Re B` before `−Im x · Im B`), where each row of B was added by the compiler's complex arithmetic. B
  row-major or column-major (a Fortran-ordered NumPy matrix, read where it lies). Faster as well: M1 Pro, `complex128`
  500 × 500 93 → 47 µs, 4096 × 64 170 → 67 µs, `complex64` 2000 × 2000 1.07 → 0.75 ms; ten AVX-512 cores, `complex64`
  1000 × 1000 294 → 56 µs, `complex128` 500 × 500 158 → 66 µs; slower in two corners: under GCC 14 on arm64, `complex64`
  300 × 100 and 64 × 4096 by 4–8 % (B's rows read twice, its real parts' terms first), and on six AVX2 cores
  `complex128` 2000 × 2000 2.13 → 2.33 ms. Complex `x @ B`'s last bits move on the NEON, AMX, AVX2 and AVX-512 paths.
- **A real vector times a matrix has the bits of its row in a product of a matrix by it as well, and a complex one on the
  portable path where an operand is infinite**: each term rounded as `gemm` rounds it on the path (one fused
  multiply-add on the AVX, NEON and AMX paths, `float` included; on the portable path as its plain loop rounds `sum +
  a·b`, a complex product's infinities recovered by the library). `float` differed on every vector path, and under Clang
  the portable path's `double` and `float`, where a row's vectors were fused and its last elements not; a complex
  product of infinities read NaN. As fast or faster: M1 Pro, `float` 4096 × 64 37 → 26 µs under GCC 14, `double` 4096 ×
  64 50 → 40 µs. The last bits of a real `x @ B` move on those paths.

## 2026.10.37 — 2026-10-25

### Changed
- **A transposed complex NumPy matrix times a vector (`a.T @ x`) is read where it lies**, as a real one is, with its
  C-ordered copy's bits on every path (the slots its row kernel keeps, kept a column at a time over rows): M1 Pro,
  `complex64` 500 × 500 195 → 18 µs (NumPy 27), `complex128` 1000 × 500 815 → 71–94 µs (NumPy 121–153); the kernel
  from C++ on ten AVX-512 cores, `complex64` 500 × 500 18–20 µs.
- **A complex `einsum` product that sums nothing (`ij,j->ij`, `ijk,ik->ijk`) runs element by element**, as a real one
  does, where it went one matrix product of depth one per element of its batch: each element rounded as the path's
  complex product rounds it (the x86-64 complex tiles' parts from zero, arm64's real kernel's fused second term), so
  the same bits. M1 Pro, `complex64` 363 × 183 times a row 517 → 36 µs (NumPy 163–208), `complex128` 1000 × 1000
  9.8 → 0.33 ms (NumPy 2.5–3.5).
- **A sum of products rounds the same wherever its loop is compiled, under Clang on arm64** (the macOS wheels):
  Clang vectorised some such loops in order, their products rounded apart where the same loop elsewhere fused them,
  as its callers' inlining decided. A row of a `complex128` matrix times a vector now has the bits of that row times
  the vector alone, where 732 of 1680 shapes from 2 × 2 differed in their last bits. The wheels build with
  `-mllvm -force-ordered-reductions=false` where the compiler takes it; 300 drawn cases on an M1 Pro run as fast
  (1.002). Some results on macOS arm64 move in their last bits.
- **On arm64 a `double` row update fuses every multiply-add explicitly** (the NEON and AMX paths), its vectors' and its
  scalar tail's alike, as the AVX2 and AVX-512 kernels do, where the compiler's contraction decided: Clang fused the
  vectors and not the tail, GCC neither, so an LU's bits moved with its panel width and the macOS and Linux aarch64
  wheels' factors differed. Now they are the same at any panel width and under both compilers, and arm64 takes the LU
  panels of 128 columns from order 3072 too: order 4096 on eight cores 316 → 251 ms; under GCC 14 the LU, `inv`, `solve`
  and `qr` 5–26 % faster. arm64's last bits move.
- **A transposed NumPy matrix times a vector (`a.T @ x`) is read where it lies on arm64 too**, `float64` and
  `float32`, with its C-ordered copy's bits (the portable vectors' partial sums kept a vector of rows at a time),
  except where the row-major product takes the AMX: M1 Pro, 129 × 7 2.13 → 0.66 µs (NumPy 0.69), 1000 × 500
  `float64` 235 → 43 (NumPy 63), `float32` 207 × 119 12.6 → 2.9.
- **A transposed matrix times a vector takes its rows by blocks of 128**, where 256 left a matrix of a few hundred rows
  to two threads: six AVX2 cores, 500 × 500 `float64` 33 → 19.6 µs. The same bits.
- **`norm` sums its squares on the AVX2 units of x86-64** (the AVX-512 path's too), the same eight partial sums
  and the same bits: six AVX2 cores, 1000 × 1000 `float64` 90 → 57 µs (one thread 429 → 239), `float32` 73 → 30,
  101 × 901 `float32` 8.6 → 5.5.
- **A complex SVD reduces its matrix to bidiagonal form by panels** past order 128, as a real one did (`zgebrd`,
  `zlabrd`): the trailing block updated by complex matrix products after each panel of 32 reflections, where each
  reflection went over the whole of it; the bidiagonal is turned real by the same unit phases. Six AVX2 cores:
  `svdvals` of a complex 328 × 328 40.1 → 18.4 ms, 200 × 200 11.6 → 7.3. Real matrices keep their bits.
- **`float` dot products and matrix-vector products run on the AVX2 and AVX-512 units** of x86-64, as `double`'s
  do (four accumulators of 8 or 16, fused multiply-adds), where the baseline's SSE2 vectors ran: their last bits change
  on those units. A transposed `float32` NumPy matrix times a vector (`W.T @ x`) is read where it lies, as `float64`'s
  was, the bits of its C-ordered copy's product: six AVX2 cores, 1000 × 500 491 → 28 µs, 207 × 119 29 → 7.7.
- **A NumPy array converted into a Tensor is copied once, by groups of rows on the threads**: a real tensor's elements
  are no longer zeroed first, and the copy (with the first touch of its pages) is shared among the threads. M1 Pro,
  500 × 1000: `float64` 240–273 → 157–165 µs (NumPy's own copy 305), `float32` 102–123 → 82–92, a transposed
  `float32` 249–252 → 109–111; 48 × 275 `float64` 4.5 → 3.5. A complex one, zeroed by its own constructor, keeps its
  copy on one thread, which there is faster.

## 2026.10.36 — 2026-10-25

### Changed
- **`einsum` of two NumPy arrays reads both where they lie** when each label appears once and none is an operand's
  own (products, broadcasts, batches): `detail::einsum_pair`, the route a pair of Tensors takes, so the same bits.
  M1 Pro: `ij,j->ij` on 1000 × 1000 1127 → 333 µs (NumPy 864), `ij,i->ij` on 112 × 204 15.7 → 9.5, a 64 × 64
  product 9.0 → 4.1, 16 products of 32 × 32 34.5 → 18.9. A column-major matrix is still copied.
- **`einsum` that permutes a NumPy array's axes reads it where it lies** (`ij->ji`, `ijk->kij`), a column-major one
  with its labels reversed, where the array was copied into a Tensor first: M1 Pro, 1000 × 1000 1797 → 698 µs
  (NumPy's copy of `a.T` 798), 339 × 24 12.2 → 3.7 µs. NumPy answers with a view, which NumericAL does not make.
- **A dot product of three chunks or more shares them among the threads from 49 152 elements**, where one weight an
  element kept it on one thread to 131 072: the same chunks, so the same bits. M1 Pro, 10⁵ elements: 19.6 → 13.7 µs
  (NumPy 19.6); `norm`'s blocks likewise, 15.6 → 11.0 µs.
- **`einsum` of two operands sums each one's own labels first** (A-02), as three or more did: `ijk,jl->il` is
  `ijk->ij` then a matrix product, I·J·K + I·J·L terms where one loop over every label ran I·J·K·L. 64⁴ on an M1 Pro:
  21.6 ms → 63 µs. Each element's sum takes another order, so its last bits; fewer terms in each sum.
- **`norm` with no axis sums its squares by fixed blocks of 2¹⁴ parts on the threads**, each block's eight partial
  sums and tail as the one pass took them, the blocks' sums added in order: the same on any number of threads, and an
  array of one block keeps its bits; a larger one's change. A column-major array takes the same blocks in its C
  order. M1 Pro, 10⁶ elements: `float64` 158 → 40 µs (NumPy 160), `float32` 156 → 41 (NumPy 30); 3000 × 3000
  1444 → 645 µs.
- **A complex Cholesky divides by its diagonal as the real number it is**: each part over it, one rounding each, in
  the factor and in both triangular solves, where a complex division took the C library's scaled one (several
  roundings under libc++, other bits under another library). M1 Pro: order 48 27.5 → 16.6 µs, 128 247 → 162, 500
  3240 → 2750. Real Cholesky keeps its bits.
- **A product of one to four rows on x86-64 runs by blocks of columns on the threads** (`x @ W` with `x` a vector or a
  few rows): each block keeps its sums in registers over the whole depth with B read where it lies, where the packed
  kernel copied the whole of B for those few rows and a product by rows of four took one thread. The same bits. All
  threads: 1 × 1000 by 1000 × 512 on six AVX2 cores 173 → 33 µs, on ten AVX-512 cores 131 → 34; 4 × 300 by 300 × 300
  26 → 10 µs; one thread 1.3 to 3 times as fast.
- **`einsum("ij,ij->ij")` runs element by element**, as the batches of products that sum nothing do: the same bits. M1
  Pro, 1000 × 1000: 527 → 343 µs, the time of `a * b`.
- **`sum`, `mean`, `max` and `min` of every element of a NumPy array read it where it lies**, where it was copied into a
  Tensor first: the Tensor's answer to the bit. M1 Pro, 10^6 doubles: `sum` 791 → 52 µs, `mean` 811 → 44, `max` and
  `min` 700–796 → 237.
- **`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `tanh` of a NumPy array, and `absolute` of a real one, read it where it
  lies**: the Tensor's result to the byte. M1 Pro, 10^6 doubles: `exp` 1581 → 644 µs, `log` 1889 → 1106, `sqrt` 1080 →
  309, `sin` 2009 → 1121.
- **`asarray` hands a NumPy array or a Tensor to the extension at once**, before the slower tests for numbers: every
  function converting its operands pays less. M1 Pro, `einsum("ij,j->ij")` of an 11 × 3 array and a row: 4.44 → 2.84
  µs.
- **A matrix times a vector on x86-64 shares its rows among more threads**: each element is read once, so the
  memory, not the arithmetic, sets the time, and the rows went to too few threads. The same bits (each row its own dot
  product). Six AVX2 cores: a `double` matrix of 1000 × 100 19.1 → 6.6 µs, 256 × 256 10.6 → 5.2, complex 671 × 36
  16.4 → 6.1, 539 × 68 14.3 → 9.8.
- **A transposed NumPy matrix times a vector (`a.T @ x`) runs without a copy on x86-64** (`double`): each row's sum
  the kernel's for its C-ordered copy, from the same partial sums updated a column at a time. The same bits. Six AVX2
  cores: 500 × 500 266 → 38 µs (NumPy 32), 1000 × 100 105 → 12.3 µs (NumPy 16.2).

### Deprecated
- **NumPy's loops over tensors move to `numerical::detail`**: `numpy_loops`, `numpy_wheel_loops`, `numpy_multiply`,
  `numpy_divide`, `numpy_power`, `numpy_square`, `numpy_reciprocal` and `numpy_absolute`. They follow the loops of the
  NumPy beside the binding, which changed between NumPy 2.2 and 2.3, and no part of the library's own algebra uses
  them: the operators and `pow` keep C's Annex G. Their names in `numerical` remain, each forwarding to its
  `detail` form under `[[deprecated]]`, until 2026.11.0 removes them.

### Fixed
- **A `long double` QR or Cholesky answers to `long double`'s precision**: the norms, reflector lengths and
  Cholesky's diagonal of a `long double` scalar, real or complex, are carried in `long double` (`detail::carried_t`),
  where `double` cut them, and with them `Q`, `R`, `L` and every solve built on them, to `double`'s precision. On
  x86-64 (80-bit `long double`): QR of order 12, `‖QR − A‖` 1419 ε → under 768 ε as `float` and `double` are held,
  `Q`'s orthogonality 5397 ε → likewise; of order 100, 2496 and 13 302 ε. LU already answered to it. `float` and
  `double` keep the same bits: the same type, the same code. Singular values stay carried in `double` whatever the
  scalar.

## 2026.10.35 — 2026-10-24

### Changed
- **A product of up to 24 columns runs by rows** (8 under Clang on arm64), where the packed kernel's tile of 16 or more
  columns left most of its width idle: the same bits, each term rounded as the tile rounds it. On 200 random products of
  1 to 24 columns, 0.42 to 0.64 times as long on x86-64 (ten AVX-512 cores, six AVX2 cores), 0.44 to 0.54 on arm64
  under GCC, 0.60 under Clang; 169 × 579 by 579 × 2 on one AVX-512 core 82 → 24 µs (OpenBLAS 13).
- **A small product runs by rows too, on the threads** (up to 2^20 multiply-adds from 4 rows, on x86-64 and under GCC
  on arm64; Clang's AMX tiles on arm64 keep it ahead already): the same bits. On 200 random products of 1 to 256 in
  each dimension, 0.78 times as long in all on six AVX2 cores and on arm64 under GCC; order 64 on six AVX2 cores
  14.5 → 7.2 µs, 96 24.5 → 12.7.
- **`max` and `min` of contiguous `double` and `float` run on AVX2 where the processor has it**, where the x86-64
  wheels' baseline build compared two `double` at a time: the same answer (each lane its own best, a NaN flagged apart,
  a zero's sign settled after). Six AVX2 cores, one thread: 4096 elements 0.36 → 0.09 ns each, 262 144 0.41 → 0.20.
- **A matrix product no longer zeroes its result on the calling thread first** (`a * b`, `matmul`, `@` and `einsum`'s
  products; `detail::c_start::zero` in C++): the blocks by rows start their sums at zero, and on the threads each
  packed task zeroes its own block of the result before its first panel, where the threads then took the result's
  cache lines from the caller's cache. The same bits. Six AVX2 cores, all threads: order 64 7.1 → 5.2 µs, 96 12.7 →
  9.4, 128 32.7 → 28.8, 256 152 → 143; one thread, order 24 to 96 5 to 9 % faster.
- **A product on threads runs by rows up to 2^19 multiply-adds a thread** where its blocks of rows give at least half
  the threads one each (x86-64, and arm64 under GCC): the packed product's pass of packing and its tasks scaled less
  well there. The same bits. Order 128 on six AVX2 cores 31 → 24 µs, on ten AVX-512 cores 32 → 21, on eight arm64 cores
  under GCC 72 → 30; of 150 drawn products of 2^18 to 2^23 multiply-adds, those it moves take 0.64, 0.58 and 0.38 times
  as long. One thread keeps the packed product.
- **`matmul` reads a NumPy matrix whose rows lie apart where it lies** (every other row of a larger array, each row's
  elements together), its rows' distance the kernels' leading dimension, where one of more than 65 536 elements went
  through `asarray`'s copy: the same bits, on every route (a matrix times a vector, a vector times a matrix, the
  product, beside a column-major operand). One M1 Pro: 169 × 579 by 579 × 2 67 → 31 µs, order 300 241 → 171 µs, the
  contiguous product's times.
- **A matrix times a vector on x86-64 runs its rows four at a time**: each row's blocks as its dot product sums them, then
  the four rows' remainders added in order together, their chains interleaved; the instruction set read once a product,
  where each row paid a call and a load of the path. Each row the bits of its own dot product. Six AVX2 cores, one
  thread: 925 × 3 8.2 → 1.7 µs, 152 × 59 2.7 → 1.9; ten AVX-512 cores: 925 × 3 13.3 → 2.5, 498 × 19 14.2 → 3.8; complex
  `double` 652 × 3 7.4 → 3.3.
- **A stack of matrix products shares its threads with its products**: fewer products than threads run one after
  another, each on all of them, where the stack's products in parallel held each to one (`matmul` and `einsum`'s
  batches); and a stack whose second operand is shared runs as one product of all the first's rows, that operand
  packed once. The same bits. Ten AVX-512 cores: two products of order 1000 28.0 → 7.5 ms, three of 600 6.5 → 2.8 ms;
  16 × 32 × 512 by 512 × 512 1013 → 509 µs, 1000 × 3 × 64 by 64 × 64 165 → 87 µs.
- **`sum` of many elements runs on the threads, to the bit**: the pairwise tree's subtrees of up to 2^15 elements summed
  in parallel, each as before, then added in the tree's order, the subtrees set by the count alone (the whole tensor's
  sum, and an axis's of single-element rows). M1 Pro: 2^20 doubles 181 → 45 µs, 2^24 2.97 → 1.17 ms; ten AVX-512 cores
  2^20 247 → 44 µs, 2^24 12.5 → 2.2 ms.
- **Complex `double` products by rows run on AVX2 on x86-64** (the panels' products of the complex LU and Cholesky
  factorisations), where they ran scalar: each term the library's product `(ac − bd, ad + bc)`, its products rounded
  apart, added to its sum, two columns a vector; a block with a NaN part among its products (the library rescues a
  product of infinities) is left to the scalar loop. The same bits. Six AVX2 cores, one thread: complex `cholesky` of
  order 286 2.66 → 1.87 ms, 512 10.6 → 7.9 ms; `det` of order 512 16.0 → 13.1 ms; ten AVX-512 cores, all threads:
  `cholesky` of order 512 4.1 → 3.4 ms, `det` 10.3 → 7.0 ms.
- **A transpose whose rows lie a multiple of 1 KiB apart (x86-64) or 8 KiB (arm64) copies its tiles by pieces of 8 ×
  8** (`einsum("ij->ji")`, `transpose` of a matrix, the BLAS interface's copies between column-major arguments and
  row-major storage): a tile's 32 rows that far apart fell in a few sets of the L1 cache and evicted one another. Four
  AVX2 cores, from Python: 256 × 256 doubles 163 → 52 µs, 1024 × 1024 2.65 → 2.45 ms; ten AVX-512 cores 256 × 256
  142 → 51 µs; M1 Pro 1024 × 1024 1.39 → 1.05 ms; other orders unchanged.
- **`norm` of a transposed NumPy matrix reads it where it lies** (a column-major array, as `a.T` hands it), eight rows
  at a time copied into a band in their C order, where the whole matrix was copied into a Tensor first: the same bits
  as its contiguous copy's. One M1 Pro: 252 × 175 26.5 → 17.3 µs, 371 × 208 47.1 → 30.4 µs, 1000 × 1000 1.23 → 0.58 ms.
- **A large buffer freed on Linux is kept for the next that fits** (two blocks at most, each under 64 MiB, the newest
  kept), where each buffer of 16 MiB or more took fresh huge pages, each faulted in and zeroed by the system at its
  first write: a sum of two vectors of 2^21 to 2^22 doubles 1.9–1.4 → 0.7–0.8 ns an element on six AVX2 cores,
  1.25–0.95 → 0.23–0.33 on ten AVX-512 cores (the time of a block glibc reuses below 32 MiB); a Cholesky factorization
  of order 1800 on ten AVX-512 cores 15.0 → 12.2 ms, products of order 1800 to 2400 1 to 14 % faster there; the
  decompositions on six AVX2 cores the same within noise. A program holds up to 128 MiB of such blocks after freeing them.
- **Broadcasting merges the axes both operands step through as one, and runs short rows repeated over a matrix as one
  loop**: `(1000, 4, 3) + (1, 4, 3)` runs as rows of 12; a row of under 32 elements repeated over a matrix's rows (`(n,
  3) + (3,)`) runs the matrix's rows as one loop against that row repeated, where each row of three turned the loop over
  the axes. Every element the same operation on the same operands. Six AVX2 cores, one thread: 10^6 rows of 3 plus a row
  7.1 → 3.0 ms (the time of a plain addition of as many elements); all threads: (1000, 4, 3) + (1, 4, 3) 23.7 → 5.6 µs,
  (4, 1000, 1000) + (1000, 1000) 6.2 → 4.3 ms. A column against a matrix of rows under 32 (`(n, 3) + (n, 1)`) spreads
  its elements over a run of rows, one loop against them: all six AVX2 cores, 10^6 rows of 2 4.1 → 1.9 ms, of 3 5.9 →
  4.4 ms; M1 Pro 1.09 → 0.40 and 1.83 → 1.25 ms.
- **An `einsum` batch of products that sum nothing runs element by element** (`ij,j->ij`, `ijk,ik->ijk`; an outer
  product, `i,j->ij`, stays one matrix product of depth one), each
  element its operands' product added to 0 as the matrix product rounds its first term, where it went one matrix
  product of depth one per element of the batch: the same bits, a zero's sign included (real types; complex ones keep
  their route). Six AVX2 cores: 1000 × 1000 times a row of 1000 19.7 → 0.55 ms (the time of `x * v`).
- **The thread pool runs no more threads than a CPU quota allows** (a container started with `--cpus=2`, a
  `CPUQuota=`, on Linux: cgroup v2's `cpu.max` of the process's group and those above it, or cgroup v1's
  `cpu.cfs_quota_us`), where a thread a core exhausted the quota and then waited it out. Six AVX2 cores under a quota
  of two processors: products of order 128 100 → 62 µs, 256 460 → 357 µs.
- **`a @ a.T` and `a.T @ a` of a float64 NumPy array compute one triangle and mirror it**: the matrix product's tiles
  on the lower triangle (as `syrk` does), each element the same products in the same order as its mirror, so the same
  bits as the whole product, with half its multiply-adds. 1000 × 1000: M1 Pro 4.33 → 2.89 ms (NumPy's 2.71), six AVX2
  cores 8.0 → 5.6 ms (NumPy's 5.8); 300 × 2000 on the M1 Pro 1.08 → 0.79 ms.
- **A vector times a narrow matrix holds each column's sum in registers** (fewer than 16 columns on arm64, 9 on
  x86-64), where it added the matrix's rows through memory: the same bits, each column's products added in the same
  order by the same arithmetic. One M1 Pro, from Python: a float64 vector of 764 times a 764 × 2 matrix 4.6 → 1.1 µs,
  4096 × 3 26.5 → 4.3 µs; a complex128 4096 × 3 28.7 → 8.0 µs (NumPy's 14.6).
- **A deep `double` product whose result lies within one AMX tile runs on the vector tile** (fewer than 32 rows and
  16 columns, on Apple's AMX): the AMX computed its whole tile at every step of the depth; both tiles sum each element
  by the same chain of fused multiply-adds, so the same bits. One M1 Pro: 8 × 1024 by 1024 × 8 24.3 → 7.9 µs,
  4 × 4096 by 4096 × 15 101.5 → 28.8 µs, a symmetric rank update of order 8, 4096 deep, 56 → 32 µs.
- **`qr(a, mode="r")` no longer forms `Q`**: `R` alone (`numerical::qr_r` in C++), the reduced decomposition's to the
  bit. One M1 Pro, order 1000: 34.8 → 20.6 ms (NumPy's `mode="r"` 19.6).
- **A stack of small matrices goes to the threads**: each matrix counts its copy and its answer's tensor beside its
  arithmetic, where a stack of 1000 matrices of order 4 stayed on one thread. `inv` and `det` of 256 to 1000 matrices
  of order 2 to 6 take 0.4 to 0.6 times as long; a stack of 16 or fewer the same. Each matrix's answer is the same.
- **The LU of order 3072 and more takes panels of 128 columns on x86-64**, where 64: each trailing update rereads the
  whole trailing block, and there its memory traffic sets the time. The same factors to the bit. Order 4096 on ten
  AVX-512 cores 322 → 279 ms, on six AVX2 cores 416 → 330; order 3072 10 and 12 % faster. arm64 keeps 64 columns.
- `eig` returns its eigenvectors without copying them, and `solve` with several right-hand sides solves them in their
  own storage, where both copied a matrix more.

## 2026.10.34 — 2026-10-23

### Fixed
- **`pow` of a complex tensor to a single 2 or −1 is the operators' square and reciprocal** (C's Annex G, as `*` and
  `/`), where the square took the school formula with each product rounded, neither the library's `*` nor NumPy's:
  `pow(1e308 + 1e308j, 2)` is now `z * z`; NumPy's loops stay `numpy_square`, `numpy_reciprocal` and `numpy_power`,
  which the binding takes. Its documentation said NumPy's.
- **`numpy.sum(t)`, `numpy.mean`, `numpy.max` and `numpy.min` of a Tensor answer**: NumPy calls the object's method
  with `out` (and `dtype` for a mean), which the Tensor methods refused with a `TypeError`; they now take `dtype` (the
  result converted) and an `out` of None (a Tensor is never written into).

### Added
- **`diagonal`, `matrix_transpose`, `tensorsolve` and `tensorinv`**, as `numpy.linalg`'s: the rest of its functions.
  **`sum`, `mean`, `max` and `min` take several axes and `keepdims`**, as NumPy's (`axis=(0, 2)`, `()` for none, a
  repeated axis a `ValueError`): the axes are moved last and reduced together, one pass, so a mean divides by their
  whole count and a sum adds by pairwise halving over them. **A `Tensor` indexes with `...` and `None`**, as NumPy's
  basic indexing: an `...` stands for the whole axes the other indices leave, a `None` adds an axis of extent 1.

### Changed
- **The element-wise functions share a large tensor among the threads** (`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`,
  `tanh`, negation, `pow`'s single exponents, the `numpy_` forms), by the chunks the element-wise arithmetic takes,
  each element as before; from Python they release the GIL as the arithmetic does. One M1 Pro, a complex128 `tan` of
  4M elements: 41 → 10 ms. `map` itself stays sequential: its function may hold state. A complex function's sine and
  cosine are the system's `__sincos` on macOS, where GCC fused a `sin` and a `cos` into it in one inlining context and
  not in another: the same element took bits a unit apart.

### Development
- **`decomposition.hpp` gathers two headers**: `factorizations.hpp` (LU, Cholesky, QR, the symmetric and Hermitian
  eigen-decompositions) and `svd.hpp` (the singular value decomposition, least squares, the pseudo-inverse, the rank),
  the same declarations.

## 2026.10.33 — 2026-10-22

### Fixed
- **A complex number's `exp`, `log`, `sin`, `cos`, `tan` and `tanh` are computed as the GNU C library computes them**
  (`numerical/complex_math.hpp`), where they were `std::`'s, libc++'s on macOS and MSVC's on Windows, which lose a part
  glibc's keeps: `tan(1e308 + 0j)` was NaN for −0.509, `sin(1e308j)` had a NaN real part for 0, `log(1 + 1e-20j)` a
  real part of 0 for 5e-41. Annex G's infinities and NaNs, the parts scaled against overflow, the logarithm near the
  unit circle from an almost exact `x² + y² − 1`, the sums of products fused where glibc's arm64 build fuses them:
  NumPy's on Linux to the bit, x86-64 and arm64, glibc 2.28 (the manylinux wheels') to 2.41, both complex types, the
  sine and cosine of a part taken together by glibc's `sincos` as its own functions take them. `numerical::exp`,
  `log`, `sin`, `cos`, `tan` and `tanh` of a tensor take them. **A complex magnitude from Python is NumPy's** (`numpy_absolute`: the larger part times
  `sqrt(ratio² + 1)`, fused as its vector loop), where `std::abs` differed from it by two units in the last place.

### Development
- **The wheels are built and tested every Sunday without publishing** (the release workflow on a schedule; publishing
  takes a tag): the 32-bit Windows and musllinux wheels, which no push builds, met their first test at a tag.

## 2026.10.32 — 2026-10-22

2026.10.31 was tagged but never published: its musllinux and 32-bit Windows wheels failed two tests (a square root
compared with NumPy's to the bit outside glibc, an extent past a 32-bit `Py_ssize_t`). This release carries all of it.

### Development
- **The test suite builds under GCC 15**, which took a vector set element by element in the complex dot products and
  scaled adds for maybe used uninitialised: the swapped parts are built in an array and loaded as the operands are, the
  same code under clang and in GCC 14's loops.

## 2026.10.31 — 2026-10-22

### Fixed
- **`mean` of `float32` and `complex64` divides by an exact count**, in double precision and back, as NumPy's:
  the count was rounded to a `float`, so 2**24 + 1 ones averaged to 1 where NumPy gives 0.99999994.
- **`max` gives +0 and `min` −0 wherever both zeros are among the elements**, whatever their order — IEEE
  754-2019's maximum and minimum, and NumPy's on arm64 — where the first zero met kept its sign; a NaN still wins.
  NumPy on x86-64 keeps the sign of a zero as its vector loops meet them.
- **Complex `*` and `/` from Python give NumPy's bits, its infinities and NaNs included**: NumPy's own loops — the
  product's four part products and the quotient by Smith's algorithm, each fused as the NumPy beside them fuses it,
  measured once NumPy is imported (its wheel's build decides, not the processor alone: the scalar loop that takes one
  element from an operand of rank above 0 broadcast to a higher rank is fused by clang and recent MSVC builds, not by
  GCC's) — where `std::complex`'s operators recover infinities as C's Annex G does: `1j * (inf + inf j)` gave
  `-inf + inf j` where NumPy gives `nan + nan j`, and complex64 products differed in their last bit where NumPy fuses.
  The C++ operators keep Annex G; `numpy_multiply` and `numpy_divide` are NumPy's (`numpy_loops` says which fuse).
  **A complex `mean` divides by its count as NumPy divides**, by `n + 0j`: a NaN part makes both parts NaN.
- **`svd` of a 0 × 0 matrix gives empty factors**, as NumPy's, where it read the largest of no band of rows (an access
  at address 0 under AddressSanitizer), in C++ and from Python; `cond` of an empty matrix raises `LinAlgError`, as
  NumPy's, where a bare `ValueError` did.
- **A complex square root is computed as glibc's `csqrt`**: `sqrt`, and `** 0.5`, took `std::sqrt`, whose libc++
  form goes through the polar one — `sqrt(-1e20 + 1j)` in single precision had a real part of 755 for 5e-11, and
  `sqrt(-1 + 0j)` a real part of 6e-17 for 0. Now exact on the axes, Annex G's infinities and NaNs, scaled near
  overflow and among subnormal parts: NumPy's on Linux to the bit. **A complex `** 2`, `** -1` and `** n` from Python
  are NumPy's**: the square by its product's vector loop, `** -1` by its own reciprocal (`1 / (inf + inf j)` is
  NaN there, where `std::complex`'s division gave `0 − 0j`), an integer exponent below 100 by products and a
  quotient of 1 as `npy_cpow`, each fused as the NumPy beside them fuses it (`numpy_square`, `numpy_reciprocal`,
  `numpy_power`): `(1e308 + 1e308j) ** 2` was `nan + inf j` where NumPy gives `-inf + inf j`.
- **`einsum`'s general loop starts each product from its first factor**, where it multiplied a 1 by it: a complex 1
  times an infinity gave a NaN (0 · inf) and −0 came out +0, so a complex `trace` or sum of infinities or signed zeros
  went wrong. **`vector_norm` with `ord=0` counts a NaN** (it is not zero), as NumPy's, where it gave the NaN; with
  `ord=-inf` over no element it raises `ValueError`, as NumPy's smallest of nothing, where it gave inf. **The cross
  product of two 3-vectors is computed in their dtype**, where its components came from Python numbers, in double and
  by Python's complex product.
- **`outer` keeps each product's sign**, as NumPy's: computed through an einsum, a −0 product was added to a zero and
  came out +0. **A mean of an integer tensor over no element refuses** (`dimension_error`), where the division by
  a count of 0 was undefined (an integer has no NaN to give).
- **`cross` keeps each component apart**: the components were assembled by products with unit vectors, so an
  infinite one, or one overflowing from finite operands, turned the others NaN (`[1e308, 1e308, 0] × [1e308, -1e308, 0]`
  gave NaNs where NumPy gives `[0, 0, -inf]`).
- **A reduction keeping axes whose extents multiply past `std::size_t` refuses** (`dimension_error`), where a
  tensor holding no element along another axis — `(2**32, 0, 2**32)` — made `sum` and `mean` along that axis, an
  `einsum` such as `ijk->ik` and a norm over it allocate a buffer of the wrapped size and write past it. One keeping
  an empty axis is empty, whatever its other extents; a product or broadcast past `std::size_t` refuses before
  writing; `arange` refuses a length past `std::size_t`, or an infinite span, where the conversion was undefined.
- **Specs built in Python take the 52 labels einsum has**: `Tensor.T` past 26 axes, `tensordot` past 26 axes in
  all, and a stack's matrices labelled apart from its batch, where `matrix_power` of a stack of rank 25 refused and
  `trace` of one of rank 28 read a diagonal of its batch, silently wrong. Past 52 axes, a `ValueError` that says so.
  `cross` takes one integer axis, a `TypeError` otherwise, as NumPy's; a shape's extents are read as `Py_ssize_t`,
  where Windows' 32-bit `long` refused one past 2**31 − 1.

### Changed
- **Element-wise arithmetic shares a large tensor among the threads** (a same-shape pair by chunks, a broadcast one by
  rows, each task's odometer set from its first row), with the GIL released from Python, and **`transpose` copies by
  blocks of 32 among the threads**, where a row of the result walked a column of the source: each element computed or
  copied as before. One M1 Pro, 2000 × 2000 doubles: `a + b` 3.1 → 1.4 ms, `a + row` 2.8 → 1.2 ms, `transpose` 6.1
  → 1.7 ms. **BLAS's `cdotu`, `cdotc`, `zdotu` and `zdotc` of contiguous vectors run on vectors of their parts**, as
  the library's complex dot products, where they summed term by term: their last bits move. BLAS's `dgemv` works in `y`
  itself where it is contiguous, and reads `x` where it lies for `Aᵀ x` with α 1: the same values, without the copies.
- **`einsum` of a Fortran-ordered (transposed) NumPy matrix over one of its axes reads it where it lies** (`ij->i`,
  `ij->j`), its transpose row-major with the labels reversed: each sum the pairwise sum of the same elements, the bits
  of its C-ordered copy, where the matrix was copied first. 564 × 774 doubles by columns, one M1 Pro: 567 → 88 µs
  (NumPy 45).
- **The Hermitian reduction of complex `eigh` and `eigvalsh` runs on vectors**: its conjugate dot products over
  vectors of the parts (the dot product's four sums, combined as the conjugate's), its panel corrections spelled out
  as the complex product's statements, a reflector divided by its real norm part by part, and on arm64 each row of
  the Hermitian product read once for both of its uses (NEON, as AVX2's and AVX-512's rows). The last bits of complex
  `eigh`, `eigvalsh` and of the complex blocked QR move; they stay the same on any number of threads. One M1 Pro,
  complex128 `eigvalsh`: order 64 430 → 277 µs (NumPy 162), order 152 3.02 → 1.75 ms (1.54); complex64 order 321
  19.7 → 10.9 ms (14.7).

### Development
- **`make fuzz-edges`, a differential fuzz of the element-wise operations and reductions against NumPy** on the
  values and shapes that break them — zeros of either sign, infinities, NaNs, values near overflow, subnormal ones,
  empty axes, extents past a vector's or a task's width — to the bit where both compute the same expression, the NaNs
  and infinities exact elsewhere. Its fixed seeds run with the Python suite, a campaign in `check-release` and every
  week in `fuzz-long.yml`, with the shapes too large for a push (a float32 mean of 2^24 + 1 elements, sums keeping
  extents whose product overflows). Where NumPy's own answer depends on the processor or on its BLAS — a zero
  extreme's sign on x86-64, a NaN part of a complex dot product with an infinite term — it accepts either; NumPy on Windows
  halves the imaginary part of a complex square root it scaled against overflow (npymath rescales the real part
  alone), which it undoes before comparing. It found the complex arithmetic, mean, `einsum`, norm and cross fixes above.

## 2026.10.30 — 2026-10-21

### Changed
- **A complex `y += f · x` runs on AVX2 vectors on the x86-64 units** (a vector times a matrix, and the complex
  factorizations' updates), where the extension's baseline build ran SSE or scalar code: the same arithmetic, each
  part product rounded apart and no multiply-add fused, so the same bits. Six AVX2 cores (GCC 13), one pass of
  complex64 rows of 583 over 406 rows 182 → 69 µs; a complex64 vector of 406 times a 406 × 583 matrix 112 → 75 µs.
- **A small strided NumPy array is copied in C order where a product, a norm, an `einsum` reduction or a solve reads
  it** (up to 65 536 elements, aligned, in this machine's byte order), as the converting path copied it but without
  the Python calls around the copy: the same answers. A 4 × 31 strided matrix times a strided vector: one M1 Pro
  5.1 → 1.1 µs (NumPy 0.8); six AVX2 cores 6.7 → 1.2 µs (NumPy 1.1).
- **A vector, or a matrix of one row, times a Fortran-ordered (transposed) NumPy matrix reads it where it lies**, a
  column at a time, eight columns' sums at once, each element summed as a vector times a row-major matrix sums it
  (its terms in order, the same arithmetic: fused on the x86-64 units for float64, as there): the same bits, where the
  matrix was copied first. 1 × 406 by 406 × 583, one M1 Pro: complex64 382 → 66 µs (NumPy 55), float64 25.7 µs
  (NumPy 22); six AVX2 cores: complex64 331 → 102 µs, float64 23.7 µs.
- **A product of matrices in any dtype reads a Fortran-ordered (transposed) NumPy operand where it lies**, as
  float64's did: packed from there for the tiles, or copied into its parts from there for a complex product through
  the real kernel, the bits of the product of its C-ordered copy. One M1 Pro, B Fortran-ordered: complex64 3 × 803
  by 803 × 247 453 → 263 µs (C-ordered 221), complex128 712 → 341 µs (310), float32 300 × 300 × 300 172 → 109 µs.
- **Complex64 products on the x86-64 units run on complex tiles of their own** (AVX2 and AVX-512, as complex128's:
  each row accumulates `Re a · b` and `Im a · b` apart, by fused multiply-adds, and forms their sum once), where they
  went through the real kernel, copying B's parts for every product. The last bits of complex64 products on x86-64
  move; they stay the same on any number of threads and whatever the shape of the product. Six AVX2 cores (GCC 13):
  1 × 406 by 406 × 583 411 → 30 µs, 3 × 803 by 803 × 247 574 → 47, 16 × 512 by 512 × 512 389 → 128, order 128
  119 → 41, order 512 2.71 → 2.00 ms.
- **A complex product of a few rows of A runs four real products of each block's parts** (`Re C += Re A·Re B`, then
  `−Im A·Im B`; `Im C += Re A·Im B`, then `Im A·Re B`), where one real product of its expanded operands needed a copy
  of B four times its size, built for every product: the same chains, the same bits. On the AMX path up to 64 rows,
  elsewhere up to one row of the real tile, past which the expanded product stays. And a product whose A is one row of
  tiles reads B where it lies on the NEON and x86-64 tiles too, as the AMX's did for a block of rows, packing only a
  partial sliver (a group of slivers ending in one was packed whole). One M1 Pro, complex64 3 × 803 by 803 × 247
  376 → 133 µs, complex128 16 × 512 by 512 × 512 582 → 257 µs, float32 3 × 803 by 803 × 247 62 → 27 µs; six AVX2
  cores (GCC 13), complex64 572 → 380 µs, complex128 1 × 406 by 406 × 583 180 → 113 µs, float64 3 × 803 by 803 × 247
  114 → 90 µs; no other shape slower beyond noise.
- **`einsum` of one contiguous NumPy array summed over a run of its axes (`ij->i`, `ij->`, `ij->j`, `ijk->ik`) reads
  it where it lies**, where it was copied into a Tensor first: the same pairwise sums, the same bits. 344 × 961
  doubles by rows, one M1 Pro: 217 → 57 µs (NumPy 34).

## 2026.10.29 — 2026-10-21

### Changed
- **`einsum` sums one operand over a run of its axes (`ij->`, `ij->i`, `ij->j`, `ijk->ik`) by pairwise halving**, as
  `sum` adds, where its general loop added the terms one after another: the bits of `sum()` and `sum(axis)`. Order 256,
  one M1 Pro: `ij->` and `ij->i` 97 → 16 µs (NumPy's `einsum` 11.7, its `sum` 16.7), `ij->j` 56 → 16 µs (NumPy 22.7).
- **A complex `y += f · x` (a vector times a matrix, its rows added in order) spells out its part products**, each
  rounded apart as libc++'s operator rounds them, which Clang then vectorises, and GCC runs over vectors of the parts;
  every element the same arithmetic, the bits libc++'s. One M1 Pro, a complex64 vector of 406 times a 406 × 583
  matrix: 121 → 39 µs (NumPy 47); complex128 131 → 83 µs (NumPy 67).
- **A complex dot product sums over vectors of the parts**, its real and imaginary sums apart (`re·re`, `im·im`,
  `re·im`, `im·re`), where a running complex sum waited on each addition and tested each product for NaN; on the x86-64
  units with AVX2 their fused multiply-adds. A complex matrix times a vector shares its rows among the threads by
  their weight (a complex multiply-add four real ones), in groups of fewer rows where there are few. The last bits
  of complex dot products move. A complex128 matrix of 632 × 351 times a vector, one M1 Pro: 32 µs (NumPy 87); six
  AVX2 cores, each library timed in a process of its own: 25 µs (NumPy 16), and 189 × 206 12 µs (5.3).
- **Converting a NumPy array asks for its `__array_struct__` before its `__array_interface__`**, a capsule where the
  other is a dictionary built anew at every access, and `@` of two Tensors past the conversions calls the extension
  itself: a 4 × 31 strided matrix times a strided vector, six AVX2 cores, 11.7 → 6.7 µs.
- **A product of float64 matrices reads a Fortran-ordered (transposed) NumPy operand where it lies**, packed from there
  as gemm packs it, so with the bits of the C-ordered product, where it was copied first; and a Fortran-ordered matrix
  of 32 rows or more converts by tiles where it is copied (256 × 256 doubles 49.7 → 32.3 µs, NumPy's copy 43).
- **The 2-norm (`norm`, `vector_norm`, `matrix_norm`'s Frobenius) sums the squares in one pass**, in double, where
  their sum lies between 2^-900 and the largest double; outside (a NaN, an infinity, a sum past either bound) the
  scaled sum as before, so no overflow and no underflow still. Each element was copied, divided by the largest and
  indexed through every axis: a 371 × 208 float64 norm 361 → 13 µs (NumPy 13), complex128 100 × 100 4.1 µs (NumPy 7.7).
  The last bits move (a division fewer per element). A contiguous NumPy array is read where it lies, where it was
  copied into a Tensor first (six AVX2 cores, 371 × 208 doubles: 39.5 of the 56 µs).
- **A product whose A is one block of rows reads B in place whatever its stride** on the AMX, where a B more than
  512 doubles wide was packed for every call, a pass the product then made again; and a partial AMX tile takes the
  products of the accumulators its rows and columns fill, where it took all of them. The same bits. One M1 Pro, A of
  2 to 24 rows by a B of 700 × 800 doubles: 308 → 63 to 97 µs (NumPy 27 to 79).
- **A complex LU divides by each pivot once, as LAPACK's `zgetf2`**, its reciprocal multiplying the column and the
  solves' rows, where every element went through the C library's robust complex division (a quarter of a complex LU
  of order 48); the factors' and solutions' last bits move. Under libc++ the complex products of the LU, its solves
  and the small products run in line, the operator's own statements and its rescue of a product whose parts are both
  NaN copied (`detail::operator_times`, the same bits), where a translation unit as large as the Python extension left
  them a call (45 % of a complex LU of order 48). One M1 Pro, against NumPy (Accelerate), complex `solve` of order
  48 0.71× → 0.88×, `det` 0.75× → 0.97×, `inv` 0.95× → 1.29×; order 128 `solve` 0.66× → 0.81×, `inv` 1.58× → 1.86×.
- **`sum` and `mean` along an axis other than the last add whole rows**, each column's pairwise sum the same to the
  bit as when it was walked down alone: `sum(axis=0)` of order 256 55 → 14.5 µs (NumPy 16.2).

### Added
- **The Linux wheels carry `numerical_blas`** (experimental), the BLAS and LAPACK routines under their Fortran names —
  `?gemm_`, `?gesv_`, `?getrf_`, `?getrs_`, `?potrf_` and `?potrs_` in the four precisions, `ddot_`, `dsyrk_`,
  `dgemv_`, `dtrsm_`, `dsyevd_`, `dgesdd_`, `dgeqrf_`, `dorgqr_`, `dgelsd_` and `dgeev_` — and
  `numerical.blas_library()` gives its path, for `LD_PRELOAD` under a program linked against the system's BLAS and
  LAPACK (a NumPy or SciPy from the system's packages, R, Octave) or a switch such as FlexiBLAS; the import never loads
  it. It exports those routines alone (CMake's build of it too), so a process holding another build of NumericAL binds
  none of its code to the library's. The wheel grows by about 0.6 MB.
- **`numerical_blas` under the ILP64 names too**, its routines again with 64-bit integers as OpenBLAS's `64_` build
  names them (`dgemm_64_`), and with `sdot_`, `cdotu_`, `cdotc_`, `zdotu_` and `zdotc_` (a complex result returned by
  value, as gfortran returns it; `numerical::blas::complex_dot` and a `float` `dot` in C++): 78 routines, which Julia's
  libblastrampoline takes (`BLAS.lbt_forward(path; clear=false, suffix_hint="64_")`). Under it, twelve groups of
  Julia 1.11's LinearAlgebra tests (blas, matmul, dense, lapack, cholesky, lu, qr, svd, eigen, symmetriceigen, pinv,
  generic) pass but for two comparisons of `svd`'s vectors with `gesvd`'s, which are equal up to the signs of their
  columns, as LAPACK leaves them. The routines are declared once (`blas/numerical_blas.hpp`), each definition checked
  against its declaration: the 64-bit names of the complex and `float` routines had taken 32-bit integers.

### Fixed
- **`numerical_blas` takes a NaN or an infinity as the reference LAPACK (3.12) does**, where it reported the matrix as
  an illegal argument: `getrf` and `gesv` carry it through (`dgetf2`'s column by column factors, `getrs` after), as
  `geqrf` and `orgqr` do; `potrf` factorises column by column as `dpotf2` and reports the order it stops at (the
  reference's `INFO` on the same matrices, NaN, ∞ and −∞ on and off the diagonal); `syevd` gives NaN eigenvalues and
  `INFO` `n`. Julia's `lu` of a matrix of NaN, under `numerical_blas`, raised. `gesdd`, `geev` and `gelsd` still
  report it (`INFO` `-4`), as the reference's `gesdd` and `geev` report a NaN.
- **The sdist builds with setuptools 77 or later**, the first to read the SPDX `license` and `license-files` the
  project declares, where `pyproject.toml` asked for 68.

### Development
- **`make bench-fuzz`**: drawn cases against NumPy (an operation of seventeen, every dimension on a log scale up to
  `LARGEST`, the four dtypes, the operands contiguous, transposed, strided or already a Tensor), each library timed in
  a process of its own, twice in turn; every answer checked first. It reports the ratios' distribution by operation,
  size, dtype and layout, and the worst cases with their seed: where the fixed benchmarks, at hand-picked and
  power-of-two orders, put NumericAL at 1.45× NumPy on this Mac, 600 drawn cases put it at 0.94× (0.89× on six AVX2
  cores against OpenBLAS), and found the norm, the narrow products and the complex ones above; after them, 1.07× on
  both [1.00-1.14].
- `make bench-python` reports SciForge's verdict on the ratios, where it said "slower" whatever they were.
- The test binary runs the tests whose name holds its first argument (all without one).
- The AVX-512 workflow logs its host's processor and may take two hours: the emulator's speed is the host's (10
  minutes on one runner, 55 on another).
- Julia's LinearAlgebra tests run on `numerical_blas` (`julia.yml`: on a change to the BLAS interface, weekly, on
  demand), twelve groups under libblastrampoline, through `blas/julia_check.sh`: a failure fails the run unless the
  script lists it as a known divergence, and a listed one that stops failing fails it too.
- The AVX-512 emulator's run is a workflow of its own (`avx512.yml`): on a push that touches the x86-64 kernels,
  weekly, on demand, and required on the commit a release tags (`RELEASE_CI`), where every push waited on its sixteen
  minutes; the C++ suite runs once under the emulator, instrumented for `coverage-x86`, where it ran twice.

## 2026.10.28 — 2026-10-20

### Changed
- **The reductions behind `eigh`, `eigvalsh`, `svd` and `svdvals` share their steps' serial work with the threads**:
  each step of a panel computes its coefficients among the threads' matrix-vector products, then takes its
  corrections, and the next column's terms of the earlier steps, by bands of rows in one pass, where they ran on the
  caller between two products; every element the same operations in the same order, so the same bits. Six x86-64
  AVX2 cores: the tridiagonal reduction of order 1024 34.8 → 29.9 ms (`eigh` −5 to −8 % at 512–1024), the bidiagonal
  reduction 108.9 → 95.5 ms; an M1 Pro on eight cores, `eigh` of order 768–1024 −2 to −11 %. From 256 rows on
  x86-64, 512 on arm64 for the tridiagonal step; the bidiagonal step on x86-64 alone, where it gains.
- **`cholesky` reads a square float64 or complex128 NumPy array where it lies**, as `solve`, `det`, `slogdet` and `inv`
  do: its one copy is the one the factorisation takes, where the converted Tensor was a copy before it; the same
  factor and the same errors. From NumPy arrays, one M1 Pro: order 64 13 → 9 µs, 1024 4.42 → 3.15 ms, 2048 20.7 →
  16.5 ms (NumPy 11.3 and 72 ms).

### Development
- The linear-algebra fuzzer's `borrowed` section hands NumPy arrays of every layout (contiguous, Fortran order,
  strided, byte-swapped, misaligned, a block of rows of a larger array) to the products, `solve`, `det`, `slogdet`
  and `inv`, and requires the answer or the error the same values give in a Tensor, to the bit.

## 2026.10.27 — 2026-10-20

### Changed
- **A `float32` product runs on the AVX2 and AVX-512 tiles on x86-64**, where it ran on the portable path (the wheels'
  baseline SSE2, no fused multiply-add): tiles of 6 × 16 and 12 × 32 with each term fused in ascending order, and the
  plain loop of small and narrow `float32` products fused too, so that an element is the same whatever the shape of
  its product. Six x86-64 AVX2 cores: order 1024 17 → 4.0 ms, `matmul` of `float32` arrays from 3.7–4.9 to
  1.12–1.23 times OpenBLAS's time; one core 24 → 106 GFLOP/s. Their last bits change on those paths (fused now).

## 2026.10.26 — 2026-10-20

### Development
- `NOTICE` credits LAPACK, whose routines several algorithms follow closely, with its BSD license; the wheels and the
  sdist carry it beside `LICENSE`.
- `make bench-linalg` times `eig`, `eigvalsh`, `slogdet`, `svdvals`, `cond`, a `float32` product and a stack of inverses
  too, each answer checked before it is timed.
- **The API reference is published** at <https://reche23.github.io/NumericAL/> (`docs.yml`: Doxygen on every push to
  `main` that touches the headers or the pages it reads, every warning fatal under Ubuntu 24.04's Doxygen 1.9.8, whose
  stricter resolution of six references the headers now meet).

### Changed
- **`matmul` and `@` read NumPy arrays where they lie**, with no copy into a Tensor, when each is row-major, contiguous,
  aligned, in native byte order and of one of the four dtypes, both of one dtype, a vector or a matrix: the same
  kernels and bits as the product of two Tensors. M1 Pro, from NumPy arrays: a matrix of order 512 times a vector
  231 → 18 µs (NumPy 14), order 64 7.2 → 0.9 µs; a matrix product of order 1024 at NumPy's time.
- **`solve`, `det`, `slogdet` and `inv` read a square float64 or complex128 NumPy array where it lies**: its one copy is
  the one the factorisation takes in place, where the converted Tensor was a copy before it; the same answers and
  errors. From NumPy arrays of order 1024: `solve` 9.07 → 6.82 ms, `slogdet` 7.66 → 6.90 ms (NumPy 7.4), `inv`
  15.6 → 14.2 ms.
- `numerical.matmul(a, b)` goes through the same native method as `a @ b`, where it ran the Python fallback for
  every call: two tensors of order 8 2.3 → 0.5 µs.
- **The NaN and infinity check before a decomposition runs on vectors** under GCC and Clang (eight values a step), where
  GCC at the arm64 wheels' -O2 did not vectorise it at all: GCC 14 on one arm64 core, Cholesky of order 24 to 100 −11
  to −17 % (order 33 2.58 → 2.18 µs, below 2026.10.25's 2.40); x86-64 GCC 13 -O3, the check itself −40 %.
- **A `float` product runs on Apple's AMX** where the chip offers it, as a `double` one already did: tiles of 32 × 32
  in four 16 × 16 accumulators of fused multiply-adds, each element's terms in ascending order (the bits of the NEON
  tile, on one thread as on all). A narrow product with partial tiles stays on the NEON tile (`amx_suits_f32`); the
  AMX's self-test checks the `float` arithmetic too before it is used. M1 Pro: products of order 64 −80 % (12.3 → 2.5
  µs), 128 −89 % (59 → 6.3 µs), 512 −81 %, 1024 −77 % (6.0 → 1.39 ms).
- **A `double` product too narrow or too shallow to pay for packing runs in the plain loop** (which rounds as the tiles
  do: the same bits): on the NEON tile, a depth of 16 or less, or of 64 or less for 64 rows or fewer; on the AVX2 and
  AVX-512 tiles, 16 rows or fewer to a depth of 64, or 32 to 32, at least 64 columns wide. GCC 14 on one arm64 core
  (the NEON path the aarch64 wheels take): products of order 24 to 64 −32 to −50 %, Cholesky of order 48 to 512 −10
  to −31 %, QR −5 to −21 %, `eigh` −3 to −12 %, `inv` −3 to −11 %; x86-64 AVX2, a QR of order 96 −3 %.
- **The LU factorisation's panels update their right half through the product's plain loop**, which rounds as the
  tiles do (the same bits), where the packed product packed a sliver of the panel's whole height for every few
  columns. Six x86-64 AVX2 cores: order 300 607 → 577 µs, 1000 6.86 → 6.36 ms; one core, order 100 62 → 59 µs. One
  arm64 core: order 128 −5 % (Clang and GCC), 512 −4 % under GCC.
- **The Cholesky factorisation's rows below each panel solve faster**: their products by the earlier columns go through
  the product's plain loop, which rounds as the tiles do (the same bits), where the packed product packed slivers too
  small to pay for it; and on x86-64 the factor's rows and `−L₂₁ᴴ`'s columns are written one after the other, each
  along. One x86-64 AVX2 core, order 1000: that pass 2.82 → 1.97 ms, the factorisation 11.06 → 10.19 ms; six cores
  3.43 → 3.23 ms. arm64, one core: order 256 −5 % under GCC 14, −2 to −8 % under Clang from order 192.
- **The check for NaN and infinities before a decomposition reads a quarter faster**: an exponent of all ones is the
  one that one more carries into the sign bit, so the pass ANDs, adds and ORs, where it compared every value. One M1
  Pro core, a matrix of order 100 1.56 → 1.17 µs, 300 14.0 → 10.5 µs; x86-64 under GCC 13 % faster, under Clang 40 %.
  The BLAS ABI's `geqrf_` uses the same pass, where it kept a copy of its own.
- **On the AMX, a product whose rows are not a multiple of 32 ends in place**: its last tile of eight rows or fewer
  went through a copy the core wrote and the AMX read, a microsecond each. One M1 Pro core: products of order 33 3.7
  → 2.5 µs, 100 19.2 → 15.9 µs, 129 32.9 → 28.8 µs, 200 70.9 → 64.6 µs; an SVD and a QR of order 33 −16 %, order 8
  level. The same operations in the same order: the same bits.
- **`einsum`, `solve`, `det` (`determinant`), `slogdet` and `inv` (`inverse`) have their signatures**, positional as
  NumPy's: `einsum(subscripts, /, *operands)`, `solve(a, b, /)` and `(a, /)` for the others, in the stubs and at run
  time (`inspect.signature`), where both took `*args`. A type checker now refuses `solve(a)` or `einsum(a, a)`, and
  `stubtest` holds the stubs to the functions. Each call goes through one more Python frame, 22 ns on a 2 × 2
  `solve` of 830 ns.

## 2026.10.25 — 2026-10-19

### Fixed
- **A product's elements are the same whatever its shape, under GCC too, so a real inverse is the same to the bit on
  one thread as on all.** The plain loop of the small products rounded each term as the compiler does, and GCC under
  -ffp-contract=on (the wheels' flag) left its products unfused where the AVX and NEON tiles fuse every one: an LU
  inverse, which splits its columns by the threads, moved by up to an ulp on the Linux wheels (order 97 to 257, x86-64
  and aarch64). The plain loop now rounds as the tile of the path in use does: one fused multiply-add on the AVX2,
  AVX-512, NEON and AMX paths (on x86-64 in code built for AVX2 with FMA, so no call in a wheel built for any
  x86-64), and on the portable path as the vector tile rounds. One x86-64 AVX2 core, GCC 13: products of order 8 0.78
  → 0.67 µs, `qr` 3.93 → 3.52 µs, the rest level; one arm64 core: an order-4 product 10.6 → 11.5 ns, the rest level.
- **A complex inverse is the same to the bit on one thread as on all.** Past the portable path a complex product ran
  in the plain loop when small and through the real kernel when large, which round its terms differently, and the
  LU solve splits its right-hand sides' columns by the threads: at order 131 or 257 on arm64, `inv` of a complex
  matrix moved by up to an ulp of its largest entries between one thread and eight. Every complex product there now
  runs on the one kernel whatever its shape (the real kernel on arm64, the complex tiles on x86-64). Small complex
  decompositions got faster with it: one arm64 core, `qr` of order 8 6.5 → 4.8 µs, 16 32.4 → 23.3 µs, `eigh` of 16
  68 → 57 µs.

### Development
- A weekly long fuzzing campaign (`fuzz-long.yml`): an hour of the differential fuzzer on x86-64 and on arm64, built
  by GCC as the Linux wheels are, a fresh seed every hundred cases. `RELEASING.md` names the stable surface (C++
  `numerical`, Python `__all__`), what is tuning (the kernel paths), experimental (`numerical_blas`) or internal, and
  keeps the correctness record whose six quiet weeks make the library mature.
- `make tsan`, in `make check-push`: the suite under ThreadSanitizer (the pool's workers, nested parallel loops, the
  buffers each thread keeps), after a race planted in a parallel loop is reported, so that a runtime unable to watch
  the threads cannot pass for a clean run. The suite has no race under it.
- `SECURITY.md` (the threat model: values, shapes, the BLAS ABI, threads) and `CONTRIBUTING.md`.
- The differential fuzzer covers the rest of the NumPy surface and two contracts: `svdvals`, `cond` (below κ = 10⁶,
  its error growing as n·ε·κ²), `multi_dot`, `trace`, `outer`, `cross`, `tensordot` and `vecdot` against NumPy's
  within the bound of the sums they form; a NaN or an infinity in what a decomposition reads raising `LinAlgError`;
  and the same bits on one thread as on every one, factors and all. Each arm fails alone when its function is made
  to answer otherwise.

## 2026.10.24 — 2026-10-19

### Changed
- On the x86-64 units the Cholesky factorisation's trailing update runs on the triangle's tiles alone
  (`detail::gemm_triangle`), where its blocks computed the part of each diagonal block past the diagonal; each
  element's sum is the same, so the factor's bits. Six x86-64 AVX2 cores, `dpotrf_`: order 300 363 → 332 µs, 500 787 →
  721 µs, 1000 4.10 → 3.82 ms; one core, 500 2.04 → 1.89 ms. On arm64, where the AMX takes `−L₂₁` packed once for every
  block, the blocks stay (the triangle there: order 500 on every core 0.85 → 1.03 ms).
- Small steps cost less: the instruction set the next product takes is kept with the cap it was found under (one
  load), where each small update walked the paths down through their probes' guards; `dgetrf_` checks a square matrix
  for NaN and infinities once, in the decomposition, where it also checked it entry by entry across its columns. One
  x86-64 AVX2 core: `dgetrf_` order 100 88 → 79 µs, 300 0.99 → 0.93 ms; `dgesv_`, `dsyevd_`, `dgesdd_` of order 100
  2 to 4 % faster.
- The AVX2 tile unrolls its depth loop by four (it was by two) and fetches its slivers of A and B 512 bytes ahead, as
  OpenBLAS's Haswell kernel does: the same operations in the same order, so the same bits. One x86-64 AVX2 core,
  against OpenBLAS 0.3.26 and MKL 2024.2: `dgemm_` order 1000 41.8 → 38.0 ms (35.2, 34.9), 300 1.12 → 1.07 ms; `dsyrk_`
  1000 22.4 → 21.1 ms; six cores, `dgemm_` 1000 8.89 → 8.56 ms (8.39, 7.58).
- The LU, Cholesky and QR decompositions of a `const matrix&` copy it on the threads, its pages faulted in by
  several, where the matrix's copy faulted every one on the caller's: on every core of an M1 Pro, `cholesky` of order
  1000 3.58 → 3.22 ms, 2000 15.0 → 13.3 ms, `lu` 1000 5.42 → 5.14 ms, 2000 30.0 → 27.7 ms; six x86-64 AVX2 cores,
  `cholesky` 500 733 → 676 µs, 1000 3.55 → 3.29 ms. From 16 MiB on Linux, where a buffer takes 2 MiB pages, the
  threads' zeroing and copies take a page each: by eight 4 KiB pages a thread they waited on one another's fault
  (six x86-64 cores, 32 MiB zeroed into fresh memory 3.6 → 2.5 ms, a product of order 2000 −2 %; the copy before a
  decomposition of order 2000 was 2 to 4 % slower than one thread's, now level with it).

## 2026.10.23 — 2026-10-19

### Changed
- The SVD scales and copies its input, and turns its bases' rows into columns, by bands of rows on the threads, the
  transposition by tiles (`detail::transpose_into`, which the QR's copies share), where each ran on one thread and the
  transposition read its source a row apart. Six x86-64 AVX2 cores, `svd` of order 1000: 218 → 199 ms (OpenBLAS
  `dgesdd` 188); the transpositions 9.5 → 2.1 ms on six cores, 2.4 on one.
- The bidiagonal reduction of the SVD (past order 128) gathers each panel's columns once, row by row, where each step
  read its column across rows `n` apart, and takes a step's terms of the panel's earlier ones a family at a time in one
  update through their rows (`detail::subtract_products`; the reflectors and what they move interleaved), in the same
  order. The bits are the same on x86-64 and under Clang on arm64; under GCC on arm64 those terms are now fused. Six
  x86-64 AVX2 cores, `svd`: order 300 12.7 → 12.2 ms, 1000 210 → 203 ms (OpenBLAS `dgesdd` 11.3 and 188).
- The thread pool rings each worker it wants for a run, asleep, on a bell of its own, where every run woke them all:
  on Linux the worker pinned to the caller's core, which sits the run out, was woken on that core every time, held
  the caller off it, and slept again — about 4 µs a run. Six x86-64 AVX2 cores: an empty run 5.3 → 1.1–2.6 µs;
  `eigvalsh` order 300 4.05 → 3.73 ms, `dgetrf_` 300 625 → 590 µs, `dpotrf_` 300 398 → 371 µs. macOS, whose workers
  are not pinned and sit nothing out, is unchanged.
- The Cholesky factorisation's trailing update reads `L₂₁` where the factor holds it and takes the sign on its right
  operand (`L₂₁ (−L₂₁ᴴ)`, the same products exactly), where the rows below each panel were also written negated into a
  copy; that operand's storage is kept from panel to panel. The factor is the same to the bit. One x86-64 AVX2 core,
  `dpotrf_`: order 100 48 → 45 µs, 300 608 → 587 µs, 1000 12.5 → 12.2 ms; six cores 1000 4.31 → 4.16 ms; arm64, one
  core, 100 35 → 31 µs, 300 331 → 310 µs, 1000 5.1–5.4 → 4.6–5.0 ms.
- The passes bound by the memory around a factorisation run on the threads: the check for NaN and infinities of a
  `double` matrix past two chunks of 32 768 elements (`detail::all_finite_shared`: LU, Cholesky, QR, SVD, the
  eigensolvers), the zeroing of a Cholesky factor's upper triangle, and `dpotrf_`'s copies of its triangle. Six x86-64
  AVX2 cores, `dpotrf_`: order 300 426 → 399 µs, 500 1.02 → 0.82 ms, 1000 5.02 → 4.29 ms; `dgetrf_` 1000 7.0 → 6.7
  ms; one core unchanged. arm64, every core, `dpotrf_` 1000 4.1–4.6 → 3.7–3.9 ms; one core order 300 +5 %, a placement
  of the code (at `-falign-functions=128` or 256, +1 %; no inlining lost).
- The Cholesky factorisation's diagonal blocks go four rows at a time over the columns before them, which depend on
  the rows above alone: four chains of sums where row by row each term waited on the last (`cholesky_diagonal_rows`).
  Each element takes the same terms in the same order: on x86-64, and for complex matrices, the factor is the same to
  the bit; on arm64 Clang fuses other terms of a real one's sums, which move by rounding. One x86-64 AVX2 core,
  `dpotrf_`: order 300 701 → 635 µs (the diagonal blocks 128 → 65), 500 2.28 → 2.16 ms, 1000 13.4 → 13.1 ms; six
  cores, 300 504 → 440 µs; arm64, one core, 300 354 → 318 µs, 500 1.00 → 0.95 ms. The rows' loops are unrolled
  (GCC kept their sums in memory) and a block narrower than 16 goes row by row: arm64 under GCC 14, order 17 0.95 →
  0.79 µs, 33 4.6 → 2.8 µs; under Clang 17 0.80 → 0.62 µs.
- The Hermitian tridiagonal reduction (`eigvalsh`, `eigh`, `dsyevd_`) gathers each panel's columns once, row by row,
  where each step read its column across rows `n` apart, and takes a step's terms of the panel's earlier ones in one
  update through their rows (`detail::subtract_products`, the vectors and their products interleaved), in the same
  order; its trailing update runs on the triangle's tiles alone (`detail::gemm_triangle`) where bands of rows computed
  what the reduction never reads. The bits are the same on x86-64 and under Clang on arm64; under GCC on arm64 (the
  aarch64 Linux wheels) the panel's terms are now fused, and a real reduction moves by rounding. `eigvalsh` against OpenBLAS 0.3.26 on six
  x86-64 AVX2 cores: one core, order 100 0.47 → 0.42 ms (0.37), 300 4.61 → 4.06 ms (3.48), 1000 88 → 77 ms (67); six,
  300 4.38 → 4.04 ms (3.01), 1000 53 → 48 ms (36.6). arm64, order 300 3.16 → 2.93 ms, 1000 59 → 56 ms.
- `dgesv_` with `B` the identity to the bit (NumPy's `inv`) solves through the LU's inverse of the rows in their
  pivoted order (`lu_decomposition::pivoted_inverse`), whose forward pass leaves out the identity's zeros: the same
  terms otherwise, so the same bits, a test holding it at orders 9 to 301. Its columns go to the interchanged places as
  they are copied out. The inverse (`lu_decomposition::inverse`, `numerical::inverse`) writes its identity and applies
  the interchanges in place, by bands of rows on the threads, where a fresh `n × n` was faulted in and filled on one
  thread; its column slices weigh alike (`n² + (n − c)²` a column) where the first did twice the last's work;
  `inverse(buffer)` takes the result's storage. `inverse` on six x86-64 AVX2 cores: order 300 970 → 430 µs, 1000 15.3
  → 9.1 ms. NumPy's `inv`, against OpenBLAS 0.3.26: order 100 201 → 173 µs (81), 300 1.30 → 1.12 ms (0.74), 1000 24.0
  → 20.1 ms (17.7); arm64 100 123 → 110 µs, 300 980 → 935 µs, 1000 17.3 → 12.3 ms.
- The BLAS routines' transposing copies of their column-major arguments run in parallel by bands of tiles past a few
  hundred thousand elements (`dgesv_`, `dgetrf_`, `dpotrf_`, `dsyrk_`'s and `dgemm_`'s copies, …): NumPy's `inv` on six
  x86-64 AVX2 cores, order 300 1.50 → 1.29 ms, 1000 24.4 → 24.0 ms; arm64 300 1.23 → 1.15 ms, 1000 19.3 → 18.3 ms.
- The Cholesky factorisation's rows below a diagonal block take each column's terms of its sub-block with the column
  held in registers (`detail::subtract_products`), where each term read and wrote it again; the same multiply-adds in
  the same order, so without fusion the factor is still the unblocked algorithm's to the bit. One x86-64 AVX2 core:
  order 300 696 → 659 µs, 500 2.26 → 2.12 ms; arm64 300 350 → 332 µs, 1000 4.67 → 4.36 ms. The bits are the same on
  x86-64; on arm64 a few elements of large orders move by rounding where the column's last elements were fused
  otherwise.
- `dsyrk_` takes its triangle in one pass (`detail::gemm_triangle`): both operands packed once a panel of depth, the
  tiles outside the triangle skipped, a tile across the diagonal run on a copy of its block, where products by halves
  packed them again for every block and ran the diagonal blocks one after another. Each element's sum is the product's;
  with `β = 0` (NumPy's `a @ a.T`) the bits are the same, with another `β` the diagonal blocks' elements move by
  rounding (`β C` now starts their sums, as it does the others'). Six x86-64 AVX2 cores, against OpenBLAS 0.3.26: order
  200 110 → 61 µs (63), 300 386 → 181 µs (179), 400 594 → 335 µs (350), 500 949 → 667 µs (671), 700 2.46 → 1.66 ms
  (1.66), 1000 6.4 → 5.2 ms (4.7), 1500 19.8 → 17.3 ms (15.7); arm64 order 300 320 → 185 µs, 1000 4.6 → 2.3 ms.
- The matrix product takes either operand given as its transpose (`detail::gemm_at`, `gemm_atbt`, `double`): A packed
  from the transpose's rows, as B already is (`gemm_bt`), the bits those of the product by copies. `dgemm_` with a
  transposed `B` and `α = 1` (NumPy's `a.T @ b`), whether or not `A` is transposed too, and `dsyrk_` with `N` and
  `α = 1` copy no operand any more: the same bits. Six x86-64 AVX2 cores, against OpenBLAS 0.3.26: `dgemm_` `N`, `T`
  order 100 34.5 → 23.3 µs (OpenBLAS 15.4), 300 376 → 291 µs (234), 1000 10.1 → 8.75 ms (8.16); `T`, `T` 100 45.0 →
  24.4 µs (15.2), 300 977 → 295 µs (234), 1000 17.3 → 8.55 ms (8.16).

- The matrix product takes its right operand given as its transpose (`detail::gemm_bt`, `double`): B is packed from
  the transpose's rows, the tiles and so the bits are the product's by a copy of it. `dsyrk_` with `T` and `α = 1`
  (NumPy's `a @ a.T`) reads both operands from `A` in place, and `dgemm_` with a transposed `A` (NumPy's `a @ b.T`)
  copies it no more: the same bits. Six x86-64 AVX2 cores, against OpenBLAS 0.3.26: `dsyrk_` order 100 33.7 → 27.2 µs
  (OpenBLAS 14.1), 300 421 → 386 µs (179), 1000 8.62 → 6.33 ms (4.71), 1500 24.8 → 20.0 ms (15.7); `dgemm_` `T`, `N`
  order 100 32.7 → 25.6 µs (27.7), 300 376 → 293 µs (231), 1000 10.2 → 8.64 ms (8.11).

### Fixed
- The SVD by one-sided Jacobi (`svd_method::jacobi`) converges on a matrix whose rows or columns are of scales far apart
  (past a ratio of about 1e150), where it threw `convergence_error`: divided by its largest magnitude, the small rows'
  squares underflowed, so a pair of columns was judged on sums of squares of 0 and never found orthogonal, and past
  1e150 the rotation's tangent overflowed to no rotation at all. Such a pair is judged on the columns over their norms
  (their cosine, and the rotation from the ratio of the norms), a tangent past `|ζ| = 1e150` is `1 / (2|ζ|)`, and a
  rotation below the smallest double is skipped. To a ratio of 1e250 the factors stay orthonormal to rounding, each row
  reconstructed to its own scale (1e-13); at 1e300 the small rows reach the subnormals and `U` is orthonormal to about
  1e-5. Other matrices take the same rotations, to the bit.

## 2026.10.22 — 2026-10-18

### Changed
- On the AVX2 units a matrix product's task covers at most 36 rows over a panel of depth up to 128, 72 deeper: its block
  of A then stays in the L1 cache beside its slivers of B. Six AVX2 cores, 936 × 936 by 64 (an LU's trailing update):
  one core 44.7 → 47.9 GFLOP/s, six 235 → 255; by 32, 11 and 14 % faster; by 192 and more, unchanged. The tiles, and so
  the bits, are the same.
- On the AVX2 units a matrix product prefetches the next row of tiles' block of C while a tile computes: within a row
  the tiles walk one page's lines, which the processor follows, the next row lands on other pages. Six AVX2 cores, order
  1000: one core 49.2 → 50.0 GFLOP/s, six 228 → 232; 936 × 936 by 32 to 256, 1 to 5 %.
- The Cholesky factorisation solves the rows below each diagonal block by sub-blocks of 16 columns, the terms of the
  sub-blocks before one through the matrix product kernel (that solve took 37 % of the time for a tenth of the work),
  and packs −L₂₁ once for the tiles of the trailing update where a block of its rows serves several (past 512 rows); the
  factor is the unblocked algorithm's to the bit still. One AVX2 core: order 300 0.76 → 0.67 ms, 1000 13.9 → 12.7 ms,
  2000 86 → 76 ms; six cores 3 to 5 % faster; arm64, order 512, 16 %.
- On the x86-64 units the QR factorisation runs on the matrix column-major, as LAPACK's `dgeqrf`: each panel is
  factorised in place (it was copied out and back), and the columns right of it take its block of reflectors through
  products whose rows are those columns, where the row-major form's first product had the block's 32; `Q` is formed the
  same way. On arm64 the row-major form stays, faster there (the AMX tile reads the projection's right operand in
  place). `dgeqrf_` and `dorgqr_` copy their matrix in and out of that layout in storage the thread keeps (they
  transposed it into fresh storage, column by column), test it for NaN on vectors, and `dorgqr_` gathers its blocks'
  `T` through the matrix product kernel and forms `Q` as `qr()` does, so that its `Q` of `dgeqrf_`'s factors is
  `qr()`'s to the bit. Against OpenBLAS 0.3.26 on six x86-64 AVX2 cores, `dgeqrf_` one core 1.89 → 1.27× its time at
  order 300, 1.54 → 1.21× at 1000, 1.32 → 1.13× at 2000, six cores 1.47 → 1.24×, 1.6 → 1.24×, 1.16 → 1.01×;
  `dorgqr_` one core 1.78 → 1.14×, 1.62 → 1.17×, 1.39 → 1.10×, six cores 1.64 → 1.04×, 1.83 → 1.06×, 1.26 → 0.93×.
  One arm64 core, order 512: `dgeqrf_` 3.8 → 3.3 ms, `dorgqr_` 4.4 → 2.4 ms. On x86-64, real and complex factors move
  by rounding (the products run in other kernels), as accurate as before; on arm64 they are the same, and only
  `dorgqr_`'s `Q` moves, to `qr()`'s.
- `dgemv_` shares its work out in tasks of 64 rows (or columns), weighed as the memory-bound product it is (a quarter
  of a compute-bound product's multiply-adds), so that an order of a few hundred runs on several cores; `A x` holds each
  task's rows of `y` in registers through every column (the multiply-adds of a column at a time, in the same order:
  the same bits, but for arm64 under GCC, where they are now fused). Six x86-64 AVX2 cores against OpenBLAS 0.3.26:
  `Aᵀ x` (NumPy's `a @ v`) order 300 17.2 → 7.5 µs (OpenBLAS 3.0), 1000 73 → 61 µs (54); `A x` order 100 2.1 → 1.0 µs
  (1.7), 300 24 → 5.5 µs (6.8), 1000 135 → 99 µs (64). arm64, every core: `Aᵀ x` order 300 10.4 → 5.1 µs, `A x`
  300 13.4 → 5.4 µs, 1000 85 → 36 µs.
- `dpotrf_` copies `A`'s triangle into storage the thread keeps (a fresh zeroed one was faulted in page by page on
  every call), the lower one by tiles, and the factor back the same way (a row read across columns `lda` apart missed
  on every element). One x86-64 AVX2 core: order 200 370 → 255 µs, 300 980 → 710 µs, 500 3.06 → 2.35 ms.

### Fixed
- A program built with GCC 14 under `-Werror` (`-Wall`, glibc's fortified `memcpy`) no longer fails on a false
  `-Warray-bounds` in the buffers' release of huge pages, where a small buffer of a size known at compile time was
  inlined (a QR of constant 70 × 40 complex columns): that release is out of line.

## 2026.10.21 — 2026-10-17

### Added
- **An optional BLAS/LAPACK library, `numerical_blas`** (CMake `-DNUMERICAL_BUILD_BLAS=ON`): `ddot_`, `dgemm_` (and
  `sgemm_`, `cgemm_`, `zgemm_`, the conjugate transposes conjugated), `dsyrk_`, `dgemv_`, `dtrsm_`, `dgesv_`, `dgetrf_`,
  `dgetrs_` (and their `s`, `c` and `z` routines, `C` solving with `Aᴴ`), `dpotrf_`, `dpotrs_` (and their `s`, `c` and
  `z` routines, a complex matrix Hermitian, its upper triangle `Uᴴ U`), `dsyevd_`, `dgesdd_`, `dgeqrf_`, `dorgqr_`,
  `dgelsd_` and `dgeev_` with the Fortran calling convention (32-bit integers, hidden lengths of character arguments),
  over NumericAL's kernels, so that a program linked against BLAS and LAPACK, or a switch such as FlexiBLAS, runs on
  them. Their column-major semantics are `numerical/blas.hpp`'s, as the reference routines define them: arguments
  checked in the reference's order (an illegal one reported as `XERBLA` reports it, and in `INFO`), `β = 0` not reading
  `C`, `dsyrk` writing one triangle, `dgemv`'s negative increments, every side, triangle and transposition of `dtrsm`,
  `dgesv`'s factors and interchanges as `dgetrf` leaves them (a rectangular matrix too), `dpotrf`'s `INFO` the failing
  minor's order, `dsyevd`'s and `dgesdd`'s workspace queries (`LWORK = -1`) and minimums, every `JOBZ` of `dgesdd`,
  `dgeqrf`'s reflectors in the form `dorgqr` and `dormqr` read (and `dorgqr` forming `Q` from any implementation's),
  `dgelsd`'s rank (its cutoff relative to LAPACK's precision, 2⁻⁵³), singular values and, below the solution, the
  residual NumPy's `lstsq` reads, `dgeev`'s packed conjugate pairs and left eigenvectors. A matrix holding a NaN or an
  infinity, which NumericAL's decompositions refuse, is reported as an illegal value of that argument. Preloaded under
  Ubuntu's NumPy 1.26, which calls the reference BLAS and LAPACK, on six x86-64 cores at order 300: `solve` 5.3 → 1.6
  ms, `cholesky` 3.2 → 1.4 ms, `a @ a` 14.4 → 0.3 ms, `a @ a.T` (NumPy's `dsyrk`) 12.7 → 0.5 ms, `a @ v` at order 1000
  1.02 → 0.08 ms, `v @ w` of 100 000 elements 102 → 25 µs, `eigh` 41.9 → 8.1 ms, `eigvalsh` 11.0 → 4.5 ms, `svd` 84.1 →
  15.7 ms, `qr` 27.5 → 4.0 ms, `lstsq` (300 × 200) 17.6 → 6.2 ms, `eig` 182.6 → 42.6 ms, SciPy's `solve_triangular`
  (1000 × 200) 98.9 → 3.9 ms, `a @ a` of order 500 in `float32` 64.9 → 1.9 ms, `complex64` 225 → 8.5 ms, `complex128`
  190 → 3.9 ms, `solve` and `inv` of order 500 in `float32` 25.0 → 4.6 and 75.9 → 6.7 ms, `complex64` 71.7 → 12.6 and
  223 → 24.4 ms, `complex128` 69.0 → 9.6 and 217 → 24.0 ms, `cholesky` of order 500 in `float32` 15.0 → 2.5 ms,
  `complex128` 36.7 → 8.8 ms, the same answers to rounding; at order 1000, `inv` 577 → 29 ms, `det` 182 → 11.8 ms, `a @
  a.T` 508 → 9.1 ms. The reference LAPACK, linked against the BLAS, then runs on these kernels too: NumPy's and SciPy's
  linear algebra test suites (`numpy.linalg`, `scipy.linalg`, 4007 tests) pass with the library preloaded, in CI.
- `lu_decomposition::factors()`, `pivots()` and `singular()`; `not_positive_definite_error::order()`, the order of the
  first leading minor found not positive definite.
- `lu_decomposition::solve(matrix&&)`, which solves in the right-hand sides' own storage (their rows permuted in place,
  no copy), and `factors() &&`, which moves the factors out of an expiring decomposition.

### Changed
- The LU factorisation packs −L₂₁ once per panel for the matrix product's tile and shares it with every block of the
  trailing update, which packed it again each (the tiles, and so the factors, are the same to the bit); every panel is
  factorised in one storage, allocated once. Six x86-64 cores (AVX2), order 1000: 7.75 → 6.94 ms; on arm64 the LU and
  solves of order 128 to 256 are 5 to 8 % faster.
- On the x86-64 units the LU takes panels of 32 columns up to order 384 (not 256), where the panel is its critical path
  (order 300: 0.70 → 0.64 ms), and an LU solve gives each thread 48 right-hand sides or more (not 64), so that 300 of
  them use six threads rather than four (0.62 → 0.54 ms); arm64 keeps both, which it measured slower.

### Fixed
- QR (and the SVD and least squares built on it) forms its Householder reflectors as LAPACK's `dlarfg` does, `w₀ = 1`
  and `τ`, the identity where nothing lies below the diagonal: a unit Householder vector rounded exact inputs, so the
  columns of an identity came out as `1 − 2⁻⁵²` and `R`'s signs differed from the reference's. QR of order 8 to 24 is
  4 to 7 % faster for it; no other order changes.

## 2026.10.20 — 2026-10-17

### Changed
- **Arithmetic between tensors of one dtype, or with a Python `float` or `int`, skips the promotion**: the operands
  went through NumPy's promotion rules and `asarray` each call. A 4 × 4 `a + b` 1.71 → 0.37 µs (NumPy 0.29),
  `a * 2.0` 1.67 → 0.71 (NumPy 0.42); every other operand takes the rules as before.
- **The Cholesky factorisation's trailing update runs as tiles shared in one parallel loop**, of 64 columns by 256
  rows, each one product on one thread, where a parallel product for each block of columns started and joined the
  threads some thirty times a panel; each element's terms in the order of one product, the same bits. All threads:
  six x86-64 AVX2 cores, order 512 −18 %, 2048 −17 %; eight arm64 cores, order 2048 −45 % (Clang) and −40 % (GCC 14),
  1024 −10 to −30 % (Clang) and −44 % (GCC 14); one thread 1 to 4 % slower, each tile packing its columns again.
- **The Cholesky factorisation writes its trailing update's operands where it computes them**: the rows below a panel,
  factorised in parallel chunks, now each write their share of `−L₂₁` and `L₂₁ᴴ`, which a copy on one thread made
  afterwards (15 to 20 % of the factorisation on six cores). Six x86-64 AVX2 cores: order 512 −12 %, 1024 −14 %,
  2048 −13 %; eight arm64 cores, GCC 14, −6 to −9 %; the same bits.
- **Buffers of 16 MiB or more ask Linux for huge pages** (`madvise(MADV_HUGEPAGE)`; most distributions leave
  transparent huge pages to the program), each at another offset past its 2 MiB boundary so that they do not fall on
  the same cache sets: fewer address translations for the decompositions' strided passes. Six x86-64 AVX2 cores, order
  2048: `inverse` −23 %, `solve` −19 %, `cholesky` −23 %, LU −18 %, a product −5 %; order 3072 −14 to −20 %; below
  16 MiB unchanged, where a fresh result's huge pages, each zeroed on one thread, made a product slower.
- **A `float64` matrix of 2^15 to 2^18 elements times a vector runs on the Apple AMX**, eight rows at a time, each
  row's elements on eight lanes of fused multiply-adds (`fma64` in vector mode), the lanes added in order; the AMX's
  self-test now checks that mode too, to the bit against `std::fma`, and a failure keeps the AMX off. One M1 Pro
  core, from Python: order 192 6.5 → 5.2 µs, 256 11.1 → 7.6, 384 17 → 13.9 (Accelerate: 4.0 at 256). Smaller
  matrices sit in the L1 cache, where the NEON rows are faster; larger ones stay on the NEON rows' threads. Their
  last bits change on the AMX path (the lanes' order).

## 2026.10.19 — 2026-10-17

### Changed
- **The workers poll 500 µs, not 100, before they sleep**: a factorisation's steps last about that long at order 256,
  so the workers one step had left out slept through to the next, whose caller paid about 10 µs to wake each. LU of
  order 192 to 512 on six x86-64 AVX2 cores 5 to 13 % faster (256: 560 → 500 µs), `solve` 256 8 %; on eight arm64
  cores LU 256 and 512 7 to 10 %.
- **One copy of the operand, its pages faulted in on threads, before a decomposition from Python**: the routines that
  read one triangle (`cholesky`, `eigh`, `eigvalsh`) copied the matrix twice, and every copy into fresh memory took its
  page faults on one thread (a 2 MiB copy: 0.85 ms on one x86-64 core in a container, a third of a Cholesky
  factorisation of order 512). Six x86-64 AVX2 cores, against NumPy's OpenBLAS: `cholesky` of order 512 1.86 ms (2.02;
  was 4.5), 1024 8.9 ms (10.9; was 15.2); on eight arm64 cores, 3 to 14 % less from order 512.
- **`float32` products on arm64 run on a NEON tile of their own**, each multiply-add fused by lane, on the NEON path
  and on the AMX path (whose coprocessor takes `float64` alone), where they ran the portable tile, which GCC fuses
  nothing on: the Linux arm64 wheels ran them at half speed. One arm64 thread, GCC 14: order 128 27 → 47 GFLOP/s, 512
  33 → 65 (Clang 67). Their last bits change on Linux arm64, now fused; not under the macOS wheels' Clang, which fused
  them already.

## 2026.10.18 — 2026-10-16

### Added
- **`a @ b` and `matmul` of stacks of matrices**, as NumPy's: the leading axes broadcast against each other (an extent
  of 1 repeated, read where it is, not copied), a vector first a row and second a column, mixed dtypes promoted; one
  product per matrix of the stack through the packed kernel, the products in parallel. `@` took ranks 1 and 2 alone.
  Eight arm64 cores, against NumPy: 1000 products of order 4 0.019 ms (0.045), of order 8 0.050 ms (0.092), of order
  16 0.14 ms (0.27); 64 of order 128 0.91 ms (1.32); 100 of order 64 by one matrix 0.22 ms (0.30); behind on 8 of
  order 512, 5.4 ms (4.5).
- **An ellipsis in `einsum`**, as NumPy reads it: `...` stands for an operand's axes its letters leave, aligned from the
  right across the operands and broadcast; with no `->`, the output is the broadcast axes then the letters that appear
  once. An output without `...` where an operand has such axes is refused, as NumPy refuses it.

### Changed
- **Small products by blocks of rows held in registers**: below 2^13 multiply-adds on arm64 and 2^11 on x86-64 (it
  was 512), a product runs the plain loop four rows of C by eight columns at a time, each sum in a register over the
  whole depth, where it ran the packed kernel or the plain loop of unknown width: the same sums in the same order. One
  arm64 thread against 10.17: a product of order 8 0.11 times as long (Clang; GCC 0.28), 17 0.30 (GCC 0.22); `qr` of
  order 8 and 17 0.42 to 0.73, `eigh` 0.78 to 0.83, `svd` 0.75 to 0.94; one x86-64 thread, order 8 0.73. Where a
  product moves from the AVX2, AVX-512 or AMX kernel, which fuses each multiply-add, to the plain loop, which rounds
  as the compiler does, its last bits can differ from 10.17's: on x86-64 from 512 to 2047 multiply-adds, on Linux
  arm64 from 512 to 8191; not under the macOS wheels' Clang, which fuses both.
- **A NEON path for `double` products on arm64** (`gemm_path()` answers `"neon"` where the AMX is not in use): the
  vector tile with each multiply-add fused, by A's element in its lane. GCC fuses no arithmetic on vector extensions,
  even under the wheels' `-ffp-contract=on`, so on the portable path its tile ran a product and a sum per term, its
  accumulators spilled: the Linux arm64 wheels ran every matrix product at half speed. One arm64 thread, GCC 14,
  against the portable path: a product of order 128 0.55 times as long, 512 0.52; `lu`, `solve`, `inv`, `cholesky`,
  `qr`, `eigh` and `svd` of order 512 0.64 to 0.73 times; a complex product of order 192 0.23 times, through the real
  kernel where it ran the scalar complex tile. Their last bits change there, now fused as on the AMX and AVX paths.
  Paths from the most portable: `portable`, `neon`, `avx2`, `avx512`, `amx` (the C++ enumerators after `portable`
  are one higher); a cap at `avx2` or `avx512` on arm64, or `NUMERICAL_AMX=0`, keeps the NEON tile.
- **The AMX runs only the products it suits**: 16 rows and 16 columns at least, or 2^16 multiply-adds. A product of a
  few rows or columns computed whole tiles of 32 × 16 on it, and ran up to 5.5 times slower than on the vector tile
  (8 × 166 by 166 × 8: 7.0 µs, 1.3 on the vector tile); it now runs on the NEON tile, which rounds as the AMX does.
- **Complex `double` products on x86-64 run on complex tiles of their own** (AVX2 3 × 4, AVX-512 6 × 8), where they went
  through four real products (`gemm_split`): each row of a tile accumulates `Re a · b` and `Im a · b` apart, combined
  once. Six AVX2 cores, against NumPy's OpenBLAS: a complex product of order 512 4.9 ms (3.7; was 7.6), 1024 37 ms
  (30; was 52); complex `eig` of order 512 422 ms (499; was 491), 1024 1.80 s (1.95; was 2.19).

## 2026.10.17 — 2026-10-16

### Added
- **`eig` and `eigvals` of a general square matrix**, real or complex, and of stacks, as `numpy.linalg`'s, by LAPACK's
  method (`dgeev`, `zgeev`): balancing by permutations and powers of two; Householder reduction to Hessenberg form, by
  panels whose update is a matrix product past order 128 (`dgehrd`); the Schur form by the multishift QR algorithm with
  aggressive early deflation (`dlaqr0`, `dlaqr3`, `dlaqr5`) from order 200 for a real matrix and 100 for a complex one,
  below them Francis's double shift (`dlahqr`) or Wilkinson's single shift (`zlahqr`), each where it measured the
  faster; the eigenvectors by back-substitution in the Schur form (its sums vectorised), carried back by a matrix
  product. A real matrix's
  complex eigenvalues come in conjugate pairs, their vectors conjugate to the bit; `eigvals` gives `eig`'s eigenvalues
  to the bit. Complex answers whatever the eigenvalues, as NumPy 2.5's (NumPy before 2.5 made them real where they all
  were); each vector of unit norm with its largest component real. As accurate as LAPACK's on the differential fuzzer
  (each pair's residual within the backward-error bound of the balanced matrix `D⁻¹ A D`, each of NumPy's
  well-conditioned eigenvalues near one of ours). Eight arm64 cores, against NumPy: `eig` of order 64 0.7 ms (1.2),
  128 3.8 ms (9.5), 512 117 ms (247), 1024 569 ms (985); `eigvals` of order 1024 433 ms (770); a complex `eig` of
  order 512 329 ms (694); a stack of 1000 of order 16 7.4 ms (67). Six x86-64 AVX2 cores, against NumPy's OpenBLAS:
  `eig` of order 512 174 ms (233), 1024 647 ms (832); a complex `eig` stays behind past order 256 (1024: 2.2 s,
  NumPy 1.9).
- **The rest of `numpy.linalg`, as NumPy 2 answers it, stacks included**: `norm`, `vector_norm` and `matrix_norm` on
  every order, axis and `keepdims`; `cond` (infinite for a singular matrix, as NumPy's); `svdvals`; `matrix_power`
  (negative powers through the inverse); `multi_dot`, multiplying the chain in its cheapest order; `trace`, `outer`,
  `cross`, `tensordot` and `vecdot`; `conj` (`conjugate`). The norms keep a float32 or complex64 input's precision.
- `svd(..., hermitian=True)`, from the eigendecomposition: the singular values are the eigenvalues' magnitudes in
  descending order, `Vh` the eigenvectors signed by the eigenvalues.
- A 2-norm is scaled by the largest magnitude, so it neither overflows nor underflows: `vector_norm([1e200, 1e200])` is 1.414e200, where NumPy's is infinite.

## 2026.10.16 — 2026-10-16

### Fixed
- **The same operands give the same bits from one call to the next, under GCC too**: the wheels and the sdist are
  built with `-ffp-contract=on` (Clang's default), where GCC's default, `fast`, fused multiply-adds across statements as
  its passes found them, so a loop's vectorised and scalar versions, the one or the other run as the operands'
  addresses fell, rounded an element differently. Seen as an `eigvalsh` (or any decomposition through its symmetric
  product) changing its last bits with what ran before, on AVX-512 under GCC -O3: the Linux x86-64 wheels since the
  AVX-512 kernels. Compiling the headers with GCC, pass `-ffp-contract=on` (GCC before 14 takes it as off).
- **The complete `qr`'s `Q`, and the full `svd`'s `U`, extend the reduced ones to the bit under any fusion of
  multiply-adds**: their first columns are formed as the reduced `Q`'s, the complement apart, where formed together
  the products' tiles differed and GCC 14 on aarch64 rounded some columns otherwise.

### Added
- **Stacks of matrices, `(..., m, n)`, in every decomposition and solver but `lstsq`** (2-D in NumPy too): `solve`,
  `inv`, `det`, `slogdet`, `cholesky`, `qr`, `eigh`, `eigvalsh`, `svd`, `pinv` and `matrix_rank`, each matrix
  answering as it does alone, to the bit, the answers stacked along the leading axes (`det` and `slogdet` give
  tensors; a stack's `matrix_rank`, integers nested as its leading axes). `solve` broadcasts the leading axes of `a`
  and `b` as NumPy 2 does, `b` a vector only when it is 1-D. Matrices of order 128 or less, or as many as threads, go
  to the threads one each (the GIL released once for the stack); larger ones one at a time, each with the threads.
  Eight arm64 cores, against NumPy: 10 000 inverses of order 4 2.0 ms (4.4), 2 000 `eigvalsh` of order 16 4.1 ms
  (17.3), 1 000 `svd` of order 32 25 ms (119), 16 inverses of order 400 12.6 ms (24.8).
- `det` and `slogdet` of a float32 or complex64 matrix are rounded to its precision, as its decompositions' answers.
- **float32 and complex64**, kept as they are, as NumPy keeps them: `asarray` keeps a float32, complex64 or complex128
  array's dtype (and takes any of the four as `dtype`), `Tensor`, `zeros`, `ones`, `full` and `eye` make them, and
  `__array_interface__` and DLPack export them without a copy. Arithmetic, functions, reductions, indexing, products
  and `einsum` compute in single precision, as NumPy's (`+ - * /` and `sqrt` to its bits). The decompositions compute
  in double and round their answers to the input's precision: as accurate as single precision holds, where NumPy's
  LAPACK computes in it; their default tolerances (`matrix_rank`, `pinv`, `lstsq`) are float32's epsilon, as NumPy's.
- **NumPy 2's type promotion**: complex where one operand is, single precision only where both are; a Python number
  keeps the tensor's precision (`float32 + 2.0` is float32, `float32 + 1j` complex64).

### Breaking
- **`asarray` keeps float32 and complex64** where it widened them to float64 and complex128: code that relied on a
  float64 result from a float32 array asks for it with `dtype="float64"`. Bool and integer arrays still read as
  float64.

## 2026.10.15 — 2026-10-16

### Breaking
- **`eigh(a, UPLO="L", *, method=...)`**: the second argument is NumPy's `UPLO`, and the method goes by keyword; a
  method's name in second place raises `TypeError` naming `method=`.
- **`svd(a)` returns NumPy's default, the full factors**: `svd(a, full_matrices=True, compute_uv=True)`, `U` `m × m`
  and `Vh` `n × n`, the thin ones extended by an orthonormal basis of the complement, where it returned the thin
  factors of `full_matrices=False`. Code that relied on `(U * S) @ Vh` being `a` passes `full_matrices=False`;
  `compute_uv=False` returns the singular values alone. The algorithm is now `method=`, by keyword: a string in
  second place raises `TypeError` naming it. C++: `svd_decomposition(a, method, full)`.

### Added
- **NumPy's keywords on the decompositions**: `eigh(a, UPLO)` and `eigvalsh(a, UPLO)` (`"U"` reads the upper
  triangle), `cholesky(a, upper=True)` (`U` with `a = Uᴴ U`, from the upper triangle), `lstsq(a, b, rcond)` (a negative
  `rcond` is machine epsilon, as LAPACK's), `pinv(a, rcond, hermitian, *, rtol)` and
  `matrix_rank(A, tol, hermitian, *, rtol)`; `hermitian=True` takes the eigendecomposition, cheaper, and reads the
  lower triangle alone. `matrix_rank` of a vector or a number is NumPy's (1 unless all zero). `det` and `inv` name
  `determinant` and `inverse`. C++: `rank_cutoff` (NumPy's default, `relative`, `absolute`) for `lstsq`,
  `least_squares`, `pinv` and `matrix_rank`, which take `hermitian` too. A negative or NaN tolerance raises, where
  NumPy returns infinities or a rank of 0.
- **`qr(a, mode)`** takes NumPy's `"reduced"` (the default), `"complete"` (`Q` `m × m`, `R` `m × n`, the reduced
  factors extended) and `"r"` (`R` alone); `"raw"` raises `ValueError`. C++: `qr_decomposition(a, qr_mode::complete)`.
- The differential fuzzer holds the full factors orthonormal and the thin ones their first columns, and the
  complete QR an extension of the reduced one, bit for bit.

### Fixed
- **C++: the singular value decomposition of a `float` or `std::complex<float>` matrix converges**: a zero in its
  bidiagonal took a NaN phase (the factor that rescues a tiny magnitude was a `double`'s, infinite in `float`), and
  one-sided Jacobi sought an orthogonality to `double`'s epsilon that `float` columns do not hold; both ran out of
  steps and threw. The Python binding, in `float64` and `complex128`, was not touched.
- **`cholesky` reads its lower triangle alone, NaN and infinities included**, as it reads the values: a NaN above the
  diagonal raised, where NumPy ignores it. One vectorised pass over the whole matrix still comes first, the triangle
  entry by entry only behind a NaN or an infinity; GCC 14 on arm64 pays about 20 ns at order 8 (0.205 → 0.224 µs,
  the one cell `make bench-diff` flags), Clang nothing.

### Changed
- **An LU solve of up to sixteen right-hand sides goes backward by groups of eight rows too**: a group's terms in the
  blocks past its own go together, in the order each row took them, its own block's after, row by row. The same bits.
  One thread, four right-hand sides on a factor built once: arm64, order 128 −36 %, 256 −51 %, 1024 −59 % (Clang;
  GCC −36 to −50 %); six AVX2 cores, order 128 −31 %, 512 −45 %, 1024 −46 %. `solve` with its factorisation: 2–8 %.
- **A complex matrix product keeps its real operands from one product to the next, on each thread**, where each
  product mapped them anew, page by page; past 2 MiB an operand is let go after its product. The same bits. Six AVX2
  cores, one thread: order 64 0.12 → 0.07 ms, 128 0.76 → 0.44, 256 4.6 → 3.1; all threads, order 128 0.52 → 0.17 ms;
  arm64, order 256 15–22 % faster, smaller orders unchanged.
- **`svd` keeps the buffers of its divide and conquer's joins from one call to the next, on each thread**, as `eigh`
  does, the sorted bases swapped with the old ones so that their storage serves the next join; past 2 MiB a buffer is
  let go after the call. The same bits. Six AVX2 cores, one thread and all: orders 64 to 1024 5–12 % faster.
- **An LU solve of up to sixteen right-hand sides goes forward by groups of eight rows**: their terms before the
  group are independent and go together, each value of the solution read once for all eight, where each row's
  multiply-adds waited on its last one. The same bits. One thread, four right-hand sides on a factor built once: six
  AVX2 cores, order 128 −22 %, 512 −33 %, 1024 −30 % (Clang; GCC alike); arm64, order 128 −21 %, and past 192, where
  the blocked passes took over, the rows by groups now beat them (order 256 −35 % under Clang, −55 % under GCC; order
  1024 on every thread −9 % and −38 %). `solve` with its factorisation: 2–4 %.
- **`eigh` keeps the buffers of its divide and conquer from one call to the next, on each thread**, where every call
  mapped them anew, page by page; a buffer past 2 MiB (an order past about 512) is let go after the call, so a thread
  keeps at most 8 MiB. The same bits. Six AVX2 cores, all threads: order 256 6.2 → 5.5 ms, 512 21.3 → 20.0 ms; one
  thread, order 512 38.8 → 36.0 ms; arm64 1–3 % (its pages cost less to map).

## 2026.10.14 — 2026-10-15

### Changed
- **`eigh` and `svd` share their divide and conquer among the threads**: the leaves of its tree and the joins of one
  level are independent, and go to the threads together, each block depth-first on one thread below the depth that
  gives every thread one, where one block after another had run alone and the leaves and the lower joins did not
  scale at all. On one thread the order is the recursion's. The same bits on any number of threads (a new test holds
  it). All threads, order 128 to 512: `eigh` up to 18 % faster (six AVX2 cores 256: 6.5 → 5.9 ms; ten AVX-512 cores 7.5
  → 6.5; eight arm64 cores 3.3 → 2.9), `svd` 5–16 % (six AVX2 cores 128: 3.29 → 2.90 ms; eight arm64 cores 512: 38.7
  → 34.7 ms).
- **On Linux, a worker joins a parallel run by its core's rank rather than by arrival**: a run of few threads takes the
  same cores from one run to the next, their caches still warm, where the first workers to wake took it, on other
  cores each time. Ten AVX-512 cores, an LU of order 1024 on two threads 21.5 → 14.6 ms (one thread took 18), on four
  18 → 11.4 ms; six AVX2 cores unchanged; the regions sized for a few threads gain at the default count too (LU of
  order 512 on all ten: 3.2 → 2.8 ms).
- **The LU's row swaps reach the columns left of each panel at the end, in parallel**, where each swap held up the
  panel the other threads wait for, and on x86-64 a panel of 256 rows or more is copied by tiles of rows. The same
  bits. Six AVX2 cores: order 384 1.33 → 1.25 ms, 768 5.02 → 4.65 ms; arm64 and one thread unchanged.

## 2026.10.13 — 2026-10-15

### Changed
- **C++: `vector`, `matrix` and `tensor` store their elements in `numerical::buffer<T>`** (`buffer.hpp`), a `std::vector`
  whose elements constructed without a value are left uninitialised, so that a result written in full need not be
  zeroed first, on one thread, before the threads that compute it write it (the next entries use it). `tensor::data()`
  and `matrix::elements()` return a `buffer<T>`, and the iterators are `buffer<T>::const_iterator`; code that used
  `auto` is unchanged. The constructors still take a `std::vector<T>` (copied in; a `buffer<T>` moves in), and a
  braced list of elements; a `buffer<T>` compares equal to a `std::vector<T>` holding the same elements. Nothing is
  computed differently: every result is the same to the bit.
- **An LU solve of many right-hand sides, and so the inverse, gives each thread its own columns** (slices of 64 or
  more), each through every block of rows, where every block joined the threads for products too small to share
  them. The same bits. Inverse, eight arm64 threads: order 256 698 → 503 µs, 512 4.26 → 2.97 ms, 768 9.75 → 6.16 ms
  (GCC 14 without the AMX, the Linux wheels': 256 2.23 → 1.44 ms); six AVX2 cores, up to order 384 where the threads'
  rereads of the factor still pay: 192 980 → 825 µs, 256 1.87 → 1.60 ms. `solve` with 128 right-hand sides, arm64,
  order 512: 643 → 475 µs.
- **A product's result is zeroed by the threads that will compute it** (`detail::parallel_zero`), where it was zeroed on
  one before the product started: a fresh result's pages are first touched across the threads. The C++ `matrix *
  matrix`, `A @ B` and `einsum`'s products; the element-wise operations, transposes, reductions, `arange` and
  `linspace`, which write every element, no longer zero first. M1 Pro, eight threads, `matrix * matrix`: order 512
  680 → 580 µs, 1024 4.46 → 4.13 ms; ten AVX-512 cores, 728 → 647 µs and 4.36 → 3.99 ms; one thread unchanged. The
  same bits.
- **The C++ `matrix * vector` goes the way `A @ v` goes** (`detail::matrix_times_vector`, shared by both): each element
  its row's dot product, four rows at a time, the rows on every core, where a scalar loop summed each row in order.
  M1 Pro: order 64 1.5 → 0.37 µs, 256 34.7 → 8.0, 1024 873 → 45. Its last bits can move, as `A @ v`'s did.
- **A matrix times a vector, a vector times a matrix and a transpose take paths of their own**, where `einsum` packed
  the whole matrix for one product per element, or wrote a transpose a row apart at every element. Each row of
  `A @ v` is its dot product with `v`, as `einsum("i,i->")` sums it (four rows at a time off the x86-64 units), so its
  last bits can move; `v @ A` adds `A`'s rows in order, as before; a transpose copies by tiles, and `.T` calls the
  extension directly. Against NumPy, from orders 64 to 1024: `A @ v` 3.7–7.8× → 0.96–2.0× (M1 Pro), 1.7–4.9× →
  0.48–1.14× (six AVX2 cores), 2.6–13.4× → 0.74–2.25× (ten AVX-512 cores); the transpose, against a contiguous
  copy of NumPy's view, 2.7–5.8× → 0.62–1.35×, 3.1–6.5× → 0.38–1.6×, 2.4–6.7× → 0.60–2.6×.
- **The NumPy comparison (`benchmarks/linalg_bench.py`) times `A @ v` and the transpose**, and takes `--threads N`
  for both libraries: on a host with hyperthreads or other users, one thread per core under `taskset`, where
  OpenBLAS's threads on every hyperthread had swung its times by up to 40×.
- **`make bench-diff` compiles both trees with every function on a 64-byte boundary**: where the linker put a kernel
  moved a product of order 24 by 8 % between 2026.10.11 and 2026.10.12, whose product code was byte for byte the
  same, and stopped the release (two batches of the same binaries confirm a placement as surely as a change).
  Aligned, that cell reads 0.99, and the decompositions' real gains still show.

## 2026.10.12 — 2026-10-14

### Added
- **`numerical.eigvalsh(a)` and `numerical::symmetric_eigenvalues(a)`**: the eigenvalues alone of a real symmetric or
  complex Hermitian matrix, ascending, as `numpy.linalg.eigvalsh` (the lower triangle read): the tridiagonal form
  without its basis, then the implicit QL iteration without rotations kept. M1 Pro, eight threads: 1.4–1.7× faster
  than `eigh`'s values (order 256 2.2 ms against 3.4). In the NumPy differential beside `eigh`.

### Changed
- **The secular equation of `eigh` and `svd` sums each side of its poles in a loop of its own**, where each term chose
  its sum by a branch: M1 Pro, one core, `eigh` 13–21 % faster from
  order 33 (128: 1.02 → 0.82 ms, 512: 21.1 → 17.6), `svd` 7–11 % (128: 1.87 → 1.68 ms); GCC 14 as fast as before.
  The terms round differently, so under either compiler the values and vectors can move in their last bits; the
  reconstruction and orthogonality errors are unchanged, and the NumPy differential passes (1 500 cases).
- **The bidiagonalisation behind `svd`, `singular_values` and `lstsq` holds each chunk of `Bᵀ v` through its terms**,
  where each row's term stored it back: singular values of order 512 on one x86-64 core 46 → 42 ms, `svd` on an M1
  Pro 2–6 % from order 128. The same additions in the same order: unchanged to the bit.
- **On x86-64, those two matrix-vector products are shared between threads from a quarter of the work they took**:
  six cores, singular values of order 256 8.1 → 7.3 ms, 512 35 → 30, `svd` 4–8 %. Each column and each row is still
  computed whole by one thread: unchanged to the bit. On arm64 the threshold stays (sharing them slowed order 256).
- **On x86-64, an LU's trailing update weighs its work as the AVX tiles run it**, where it counted the AMX tile's
  speed and so shared fewer threads: six cores, order 256 690 → 622 µs, 384 to 1024 4 % faster. The factors are
  unchanged to the bit.
- **The singular values alone record no rotation**: the iteration on the bidiagonal kept every rotation for bases it
  did not form. `lstsq` 20 % faster on x86-64 (six cores, order 256 17.6 → 13.7 ms, 512 71.6 → 58.3), 7–14 % on an
  M1 Pro; `singular_values` and `matrix_rank` likewise. The values are unchanged to the bit.

## 2026.10.11 — 2026-10-14

### Added
- **`make bench-diff`**, run first by `make release`: the last release against the working tree, with each compiler
  the host has, at small orders too; a decomposition slower by 5 % in two batches stops the release. The two
  regressions 2026.10.10 fixed (Cholesky of order 17 to 47, an x86-64 LU solve of order 8 to 64) each came from a
  change measured only at the orders it aimed at. On a Mac it times Apple clang and GCC 14; the x86-64 wheel's
  compiler is timed by running it on an x86-64 host.
- **`numerical::singular_values(a)`**: the singular values without the singular vectors, as
  `numpy.linalg.svd(a, compute_uv=False)` (neither basis is formed, nor rotated through the iteration).
- **`einsum` takes a spec without `->`**, as NumPy does: the output is every label that appears once, in ASCII order
  (`"ij,jk"` is `"ij,jk->ik"`, `"ii"` the trace, `"ba"` the transpose), in C++ and Python alike. It was refused.
- **`numerical::least_squares(a, b)`**: `lstsq`'s solution with the residual sums of squares, the rank and the
  singular values beside it (`least_squares_solution`).

### Changed
- **Breaking: `numerical.lstsq(a, b)` returns `(x, residuals, rank, s)`, as `numpy.linalg.lstsq` does**, where it
  returned `x` alone. Write `x = numerical.lstsq(a, b)[0]` where only the solution is wanted. The old form was a trap
  for code ported from NumPy: `x, residuals, rank, s = lstsq(a, b)` unpacked the solution itself when it held four
  values, and failed otherwise. The residuals are given, as NumPy gives them, for a tall matrix of full column rank;
  the singular values come from the QR the solution already took when it took one, so the four cost what NumPy's
  four cost or less (M1 Pro, all cores, 2n × n: 0.88–0.95× NumPy from n = 64 to 512). The C++ `lstsq` is unchanged.
- **`matrix_rank` computes the singular values alone**, without the vectors it discarded: order 512 52 → 31 ms
  (NumPy 31 ms), 256 9.6 → 6.1 ms, 128 1.9 → 1.1 ms (M1 Pro, all cores).
- **A product whose order is no multiple of 16, on the AMX, computes its edge tiles in C itself** where it copied each
  one out and back: the copy, written by the core and read by the coprocessor, waited on its lines' write-back.
  M1 Pro, one core: order 24 2.0 → 1.2 µs, 33 4.7 → 3.3, 48 4.2 → 2.8, 65 10.3 → 7.7, 100 21.5 → 17.3; a tile
  whose last column cuts its second half row keeps the copy, which measured faster there (31, 47, 63), and so does
  one of eight rows or fewer, whose rows the core has just written (a QR or an SVD of order 8).
- **The LU's pivot search goes by native vectors**, each lane keeping its first largest magnitude: the same pivot
  as the element-by-element search, so the same factors to the bit. One core, order 256: M1 Pro 341 → 306 µs
  (clang), 389 → 366 (GCC 14); order 128 83 → 74 µs (clang); x86-64 (GCC 13) 2–4 % from order 64.
- **An LU's trailing update cuts its columns by the threads its work pays for**, not the threads the machine has:
  each cut packs L₂₁ again, and a product too small to share ran one cut a thread one after another. Eight M1 Pro
  threads: order 256 329 → 311 µs, 512 1.72 → 1.64 ms, 768 3.99 → 3.79; six x86-64 threads: 256 −9 %. One thread
  is unchanged, and so are the factors.
- **`a @ b` of two tensors runs in the extension**, with no Python frame: 2 × 2 1.29 → 0.40 µs (NumPy 0.59),
  16 × 16 2.19 → 1.07, 64 × 64 4.76 → 3.64 (M1 Pro). Any other operand (a list, a NumPy array, a rank past 2)
  takes the conversions and refusals it took.
- **A solve with a few right-hand sides takes their columns together**: under eight, each column waited on its
  own previous term, one column after another. The solution is the same to the bit. M1 Pro, one core, four
  columns: the solve from the factors 2.0–2.3× faster from order 48 to 192 (clang and GCC 14), `solve` of order
  128 112 → 92 µs.
- **A Cholesky factorisation updates its trailing block by products at least 64 columns wide**, where each
  panel's 16 or 32 columns packed every row below them again: on the AMX the packing outweighed the products. M1 Pro,
  one core: order 64 13.7 → 12.7 µs, 96 31.5 → 28.8, 128 61 → 53; GCC 14 and x86-64 neutral to 9 % faster. Real
  factors are unchanged to the bit; a complex one can move in its last bits (its products round as the complex
  kernel or the plain loop does, by their shape).
- **The row combinations of the LU's solves hold 32 elements through their terms**, where 8 held four chains of
  multiply-adds each waiting on its last: the inverse 6–11 % faster from order 33 (M1 Pro, clang; order 128 151 →
  137 µs), LU and `solve` up to 6 % at 512. The same arithmetic in the same order: the results are unchanged to the
  bit. GCC takes its own vector path there and is unchanged.
- **A product on the AMX packs A's slivers two columns at a time**, each pair of a row read whole and its lanes
  swapped, where each element was read alone: the packing took a third of a product of order 128. M1 Pro, one
  core: order 32 1.05 → 0.92 µs, 64 3.14 → 2.76, 96 8.5 → 7.7, 128 18.4 → 16.6, 256 −4 %. The same elements in the
  same places: the products are unchanged to the bit.

## 2026.10.10 — 2026-10-14

2026.10.9 was tagged but never published: its 32-bit Windows wheel failed a test. This release carries all of it.

### Fixed
- **The test suite on a 32-bit interpreter**: a `linspace` count no index of that width holds is refused by Python
  itself, as an `OverflowError`, before NumericAL sees it; the test now accepts that refusal as well.

## 2026.10.9 — 2026-10-14

### Added
- **The package is typed** (PEP 561): `py.typed` and stubs for `numerical` and its extension ship in the wheel and
  the sdist, so a type checker reads `Tensor`'s properties and operators and each function's signature. `make
  python-stubtest` and the CI hold the stubs to the runtime (`mypy.stubtest`).

### Fixed
- **`asarray` of an object it cannot read raised a bare `numerical.error`**: it raises a `TypeError`, as NumPy
  does, which is still a `numerical.error`. The module no longer exports `os`.
- **`eigh` of a graded matrix returned NaN, or its divide and conquer did not converge** (2026.10.7 and 2026.10.8):
  a rotation's length was taken as the plain root of its squares at every magnitude, but a QL shift's ratio on a
  matrix spanning 1e-200 to 1 reaches 5e199, whose square overflows. Past `2^500`, as below `2^-500`, the length is
  `std::hypot`'s again. `[[1e-200, 1e-200], [1e-200, 1]]` gives `[1e-200, 1]`, as NumPy and 2026.10.6 do.
- **A product whose result is empty crashed** (2026.10.6 to 2026.10.8): `a @ b` with `b` of shape `(3, 0)`, and an
  `einsum` contraction with no output element, read past an empty operand. It is an empty tensor of its shape.
- **`linspace` with a count past what memory holds aborted the interpreter**, and so could negation and the
  element-wise functions on a refused allocation: each raises a Python exception.
- **`eigh` of a Hermitian matrix scaled by the imaginary parts of its diagonal**, which it otherwise ignores (as
  NumPy's does): an infinite one made every value NaN, a huge one wrong. The scale is the real part's.
- **GCC 15 refused to build the tests** (`-Werror=array-bounds` on `core_of`, a subscript it read before its check).
- **The row-by-row LU solve's equality to the blocked solve, to the bit, was stated too broadly**: it holds where
  the blocked passes' products run the matrix kernel; a product small enough for the plain loop rounds each term
  apart on x86-64, where the rows fuse it, so a column's last bits may differ with the number of right-hand sides.
- **Cholesky of a small order took up to 85 % longer than in 2026.10.6** (2026.10.7 and 2026.10.8): its panels of
  16 columns, which win from order 48 on arm64 and 40 on x86-64, brought below that a trailing product whose
  packing the few panels do not repay. Below those orders the factorisation is one panel again. One thread,
  order 17: 1.23 → 0.80 µs on an M1 Pro (Clang), 2.45 → 1.31 µs on an i5-8500 (GCC 13 `-O3`); the factor is
  2026.10.6's, to the bit.
- **On x86-64, solving with a reused LU factor of a small order took up to 33 % longer than in 2026.10.6**: each
  row found its panel by an integer division, the panel width being chosen at run time since 2026.10.7. The width
  is a power of two, and a mask finds it. One thread, i5-8500, four right-hand sides: order 8 0.34 → 0.25 µs,
  17 0.80 → 0.62 µs, 64 5.7 → 5.1 µs (2026.10.6: 0.25, 0.62, 5.0).

### Changed
- **`pinv` forms `V Σ⁺ Uᴴ` through the matrix product kernel**, where it summed it term by term: M1 Pro, all cores,
  order 512 279 → 48 ms (NumPy 52 ms), 256 28 → 9.3 ms (9.2), 128 3.4 → 2.0 ms (1.5).
- **`array_equal` compares the elements natively**, where it compared Python lists: order 1000, 269 → 0.34 ms
  (NumPy 1.1 ms).
- **Every decomposition checks a `double` or complex input for infinities and NaNs in one vectorised pass** over
  the exponent bits, where it tested each entry and stopped at the first: a tenth of an LU of order 128. M1 Pro,
  orders 64 to 256: LU −3 to −5 %, Cholesky −5 to −9 %, `solve` −3 to −8 %.
- **On the AMX path, A's packed slivers are written past the core's L1** (non-temporal pair stores) once a block
  holds 2 048 elements: the AMX reads its operands from the L2, and the lines ordinary stores left dirty in the L1
  held each product's first tiles back while they were written back. M1 Pro, all cores, `matmul` of order 64,
  128 and 256: −22 %, −10 % and −11 % (3.98 → 3.1 µs at 64); a smaller block keeps ordinary stores, which a
  product as shallow as Cholesky's small panels wants (64 × 16 by 16 × 64: +17 % streamed). The products are the
  same to the bit.
- **The product packs a whole sliver of A without testing each element for padding**: Clang vectorises the copy
  then. M1 Pro, all cores, `matmul` of order 32 to 512: −5 to −8 % (order 64: 4.32 → 3.98 µs). x86-64 and GCC on
  arm64 move within ±3 %.

## 2026.10.8 — 2026-10-13

### Fixed
- **Built by GCC on arm64 (the Linux aarch64 wheels), 2026.10.7's LU and inverse ran up to 70 % longer than
  2026.10.6's**: the row combinations it moved them to (an LU solve's rows, the panel's rows of U) hold eight
  elements through their terms, which GCC at `-O2` left unvectorised. Under GCC they now go by blocks of native
  vectors, each element the same statement in the same order, so the same value. GCC 14, arm64, all cores,
  orders 64, 128 and 512: `inverse` 135 → 43 µs, 522 → 176 µs, 8.1 → 5.2 ms (2026.10.6: 78 µs, 305 µs,
  5.2 ms); the LU factorisation 35 → 23 µs, 157 → 92 µs, 2.9 → 2.1 ms; `solve` 196 → 130 µs at 128,
  3.4 → 2.5 ms at 512. Clang, which vectorised them, is unchanged.

### Changed
- **`asarray` reads a NumPy array through its `__array_struct__`, and a Python number directly**, where it read
  the `__array_interface__` dict NumPy builds on every access (twice) and passed a number through a nested
  list: what every operation with a number or an array of another library pays first. M1 Pro: `asarray` of a
  one-element array 2.0 → 0.61 µs, of `2.0` 2.1 → 0.23 µs; `x ** 2` and `x * 2.0` of one element 2.3 → 0.64
  µs and 2.5 → 0.66 µs. An object with an `__array_interface__` alone is read as before.
- **The x86-64 wheels are built at `-O3`**: GCC's unrolling and vectorising take 7–18 % off the decompositions
  of order 64 to 512 (six x86-64 cores, GCC 13, the baseline x86-64 build: `cholesky` −12 to −18 %, `qr`
  −9 to −14 %, `solve` −9 to −13 %, `eigh` −6 to −16 %, `inverse` −8 to −13 %). On arm64 it moved some
  operations up and some down, so `-O2` stays there.

## 2026.10.7 — 2026-10-13

### Changed
- **The AMX path reads B's rows in place**, where it packed them, when they are at most 512 elements long: its X
  registers load a row's 16 elements as they lie, and packing them took a fifth of a small product. Partial
  slivers are still packed, and the products are the same to the bit. M1 Pro, all cores: `matmul` of order 64,
  128 and 256 −23 %, −17 % and −17 % (5.5 → 4.3 µs, 26 → 22 µs, 130 → 104 µs), `qr` of order 256 and 512
  −11 % and −13 %; rows further apart stay packed (in place, order 1024 took 8 % longer and 2048 35 %). The
  x86-64 kernels keep packing: read in place, AVX2's product of order 256 took twice as long.
- **Off the x86-64 units, an LU solve with at most 16 right-hand sides goes row by row up to order 192**, as it does
  on x86-64 at any order, and the row combinations it is made of hold eight elements in registers through their
  terms, where each term was a call through the whole row. The solution is the blocked solve's to the bit. M1 Pro,
  four right-hand sides, the solve after the factorisation: 6.3 → 2.0 µs at order 32, 18 → 8.5 µs at 64,
  49 → 37 µs at 128; the factorisations gain with the row combinations (LU of order 64 and 128 −10 % and −8 %,
  `inverse` −17 % and −15 %). Past order 192 the blocked products stay (row by row was 10 % slower at 256).
- **Cholesky takes panels of 16 columns up to order 128 and of 32 up to 256**, where it took 64: there the
  panels, row by row on one thread, are most of the time. The widths stay powers of two, which the product
  kernels' tiles divide (24, 40 or 56 columns left the AMX's tiles part empty: order 320 took 20 % longer).
  The factor keeps its bits' rule. All cores, orders 64, 128, 192 and 256: six x86-64 cores (i5-8500)
  30 → 20 µs, 124 → 88 µs, 289 → 231 µs, 486 → 461 µs; M1 Pro 20 → 15 µs, 78 → 66 µs, 195 → 141 µs,
  298 → 278 µs.
- **Up to order 256, the LU takes panels of 32 columns** where it took 64: there the panels, factorised a column at
  a time on one thread, are most of the time, and narrower ones halve their work. The factors keep their
  bits' rule: each element receives its updates in ascending order of the pivot. All cores, `solve` with four
  right-hand sides at orders 128, 192 and 256: six x86-64 cores (i5-8500) 182 → 136 µs, 426 → 336 µs,
  802 → 743 µs; M1 Pro 181 → 150 µs, 722 → 611 µs at 256. `inverse` at orders 64 and 128: six x86-64 cores
  68 → 52 µs, 501 → 363 µs; M1 Pro 58 → 50 µs, 255 → 196 µs. From order 320 the panels of 64 stay (32 was
  7–13 % slower there on x86-64).
- **On the AMX path, a product under 2²⁴ multiply-adds runs on the calling thread alone**: a cluster of cores
  shares one AMX unit, so threads beside the caller pay only once the product spans clusters. M1 Pro, all cores,
  `matmul` of order 128 and 192: 36 → 26 µs and 84 → 70 µs; from order 256 the threads stay and pay (149 µs on
  one, 129 on them). The decompositions' panel products gain with it: `qr` of order 384 −17 %, `eigh` of order
  256 and 384 −10 %, `svd` of order 128 to 512 −4 to −6 %. Cholesky and `solve` are unchanged.
- **The QR and QL iterations of `svd` and `eigh` take a rotation's length as the plain root of its sum of
  squares**, as LAPACK's `dlartg` does, where `std::hypot` rescaled both values every time; it remains where the
  larger is below 2⁻⁵⁰⁰, so no square underflows (the matrices are scaled to their largest entry, so none
  overflows).
- **Below order 64, the SVD forms its bidiagonal bases a reflector at a time**, as LAPACK's `dorgbr` falls
  back to `dorg2r`, where blocks of 32 reflectors went through the matrix product kernel.
  With the item above, all cores, orders 24, 32, 48, 64 and 128: `svd` on six x86-64 cores (i5-8500)
  105 → 75 µs, 174 → 141 µs, 351 → 320 µs, 681 → 678 µs, 3.27 → 3.20 ms, and on M1 Pro 92 → 65 µs,
  129 → 99 µs, 276 → 234 µs, 446 → 416 µs, 2.00 → 1.94 ms; `eigh` on six x86-64 cores 56 → 47 µs,
  109 → 89 µs, 220 → 198 µs, 373 → 339 µs, 1.61 → 1.53 ms, and on M1 Pro 49 → 43 µs, 77 → 67 µs,
  178 → 168 µs, 279 → 260 µs, 0.98 → 0.94 ms.
- **Below order 128, the real SVD reduces to bidiagonal form one reflection at a time**, as LAPACK's `dgebrd`
  falls back to `dgebd2`: the blocked reduction's panels and trailing products cost more than they save on a
  small matrix. The bidiagonal reduction alone, orders 32, 64 and 96: six x86-64 cores (i5-8500) 116 → 63 µs,
  355 → 238 µs, 756 → 613 µs; M1 Pro 153 → 130 µs, 508 → 470 µs, 1127 → 1057 µs. From order 128 on the
  blocked reduction stays: one reflection at a time is 30 % slower at order 160 on arm64.
- **The SVD's divide and conquer multiplies each half of its bases apart**, as LAPACK's `dlasd3` does: the rows of
  a half take only the columns that reach them, half the operations of the whole product (the others are zeros
  there; the results are the same to the bit). Six x86-64 cores, order 1024: 314 → 306 ms.
- **The SVD's divide and conquer joins its halves on every core**: the Löwner weights by blocks of poles, the
  singular vectors by rows of the poles, their lengths by rows, and the sorted vectors row by row, where a
  single core read each of them a column at a time. The results are the same to the bit. All cores, order 1024:
  M1 Pro 268 → 240 ms, six x86-64 cores (i5-8500) 361 → 334 ms.
- **The SVD of a square matrix reduces it to bidiagonal form as it is**, as LAPACK's `dgesdd` does short of a tall
  matrix, where it first took a QR, formed its Q and multiplied it in at the end. All cores, orders 256, 512 and
  1024: M1 Pro 11.8 → 10.0 ms, 60 → 49 ms, 300 → 265 ms; six x86-64 cores (i5-8500) 19.1 → 15.8 ms, 79 → 71 ms,
  422 → 361 ms. A tall matrix keeps its QR first.
- **On x86-64, an LU solve with at most 16 right-hand sides goes row by row**, each row of the solution held in
  registers through its terms, where blocks of the factor were negated, packed and multiplied for a few columns;
  each element takes its terms in the blocked passes' order, so the solution is the same to the bit. Six x86-64
  cores, four right-hand sides: the solve after the factorisation 112 → 72 µs at order 256, 477 → 279 µs at 512.
  On arm64 the product kernel stays faster (row by row there was 2.5 times as long).
- **`eigh` copies less around its decomposition**: it copies the lower triangle alone (the reduction reads
  nothing above it), builds no identity it does not use, and lays the eigenvectors out as columns by
  ascending value in one copy by tiles on every core, where it transposed them element by element and then
  permuted every column, each write a row apart. The results are the same to the bit. All cores, order 512
  and 1024: six x86-64 cores (i5-8500) 26.5 → 23.2 ms and 121 → 102 ms; M1 Pro 22.2 → 19.5 ms and
  105 → 91 ms.

## 2026.10.6 — 2026-10-13

### Changed
- **`eigh`'s divide and conquer maps its buffers once and touches them on every core**: a page costs about a
  microsecond on Linux the first time it is written, and the joins waited on some 30 MB of them one thread at a
  time. All cores, `eigh` of order 1024: i9-9900K 123 → 115 ms, i9-10900X 126 → 112 ms; M1 Pro unchanged. The
  results are the same to the bit.
- **On Linux, the thread pool pins a worker to each physical core, and the caller's core sits each run out**:
  free to move, two of its threads at times shared one core's hyperthreads, and a product of order 1024 on eight
  AVX2 cores took 10.4 ms in most processes, 8.1 in the others; it now takes 8.1 ms in seven of eight (NumPy with
  OpenBLAS: 7.6). The caller's own thread is left where it runs; the worker that sits a run out sleeps rather than
  polls beside it (polling, it slowed `eigh` of order 1024 by a fifth); a worker the system refuses to pin stays free.
- **A Householder vector's norm is one vectorised pass** for `double` and `std::complex<double>`: the plain sum of
  squares where it can neither overflow nor underflow (between 2⁻⁹⁰⁰ and 2⁹⁰⁰), summed at the scale of the largest
  element only outside, where it took two passes and a division per element everywhere; nor is the column copied
  for its norm. The tridiagonal reduction's trailing update packs its factors into two buffers for the whole
  reduction, row by row. All cores, `eigh`: M1 Pro order 512 23.5 → 22.3 ms, 1024 110 → 104 ms; i9-9900K 256
  7.9 → 7.1 ms, 1024 129 → 121 ms; i9-10900X 1024 137 → 127 ms.
- **`eigh` applies its reduction's reflectors to the eigenvectors**, as LAPACK's `dormtr`, where it formed the
  reduction's unitary factor and multiplied by it: 2 n³ operations where there were 3⅓ n³, and two `n × n` buffers
  fewer. Divide and conquer works in one matrix, each half in its own diagonal block (as `dlaed0`), its joins'
  buffers kept from one to the next; the eigenvectors' Löwner weights go by blocks of poles, in place of the gaps
  to the roots. The results of divide and conquer are the same to the bit. All cores, `eigh`: M1 Pro order 512
  26 → 23.5 ms, 1024 126 → 112 ms; i9-9900K 512 32.2 → 28.4 ms, 1024 145 → 130 ms; i9-10900X 1024 155 → 134 ms.
- **`eigh`'s symmetric matrix-vector product takes four rows at once**: the vector and the partial product are read
  once for the four rows, where each row read them again (AVX-512, AVX2, and the compiler's vectors). One core,
  the product of order 1024: i9-9900K 110 → 84 µs (OpenBLAS's `dsymv`: 74), M1 Pro 137 → 94 µs. All cores, `eigh`:
  M1 Pro order 512 28.2 → 25.7 ms, 1024 141 → 125 ms; i9-9900K 512 33.5 → 32.2 ms, 1024 148 → 142 ms.
- **`eigh`'s reduction to tridiagonal form uses more threads on x86-64**: its symmetric matrix-vector product,
  paced there by each core's loads, is weighed four times its multiply-adds on AVX2 and AVX-512 (arm64 keeps its
  weight: there it gained nothing). All cores, `eigh` of order 512: i9-9900K 36 → 33 ms, i9-10900X 43.6 → 40.6 ms;
  256 and 1024 unchanged.
- **Cholesky solves the rows below each panel along columns**: chunks of 64 rows in parallel, each in a
  column-major copy where every column takes its terms for all the chunk's rows at once (on AVX-512 or AVX2 one
  fused multiply-add each), where each row's sums waited on their last addition. Each element's arithmetic is the
  unblocked step's, in its order. All cores, i9-9900K: order 256 0.70 → 0.55 ms, 512 3.2 → 2.15 ms, 1024 12.2 →
  10.1 ms, 2048 62 → 56 ms; M1 Pro: order 256 0.42 → 0.33 ms, 512 2.03 → 1.52 ms, 2048 54 → 49.5 ms.
- **Decompositions take over an expiring matrix and hand their factors over without copies**: `matrix::elements()
  &&`, `tensor(matrix&&)`, constructors of LU, Cholesky and QR from a `matrix&&`, and `lower()`, `q()`, `r()`,
  `vectors()`, `u()` on an expiring decomposition move their storage; `solve`, `inverse`, `determinant` and
  `cholesky` take their matrix by value. The Python package copies each operand once and each result not at all,
  where it copied each of them twice or thrice (each copy a fresh buffer of 8 MB at order 1024, its pages faulted
  in). i9-9900K, from Python at order 1024: the inverse 32.5 → 22.1 ms (NumPy with OpenBLAS: 35.6), `solve` 20.7 →
  13.6 ms, Cholesky 15.6 → 12.3 ms, QR 57.7 → 50.2 ms, `svd` 394 → 380 ms.
- **The AVX2 and AVX-512 tiles pay for more threads**: each kernel weighs its work by a speedup of its own, a
  quarter of the others' for AVX2 and AVX-512 (on physical cores, threads pay sooner; on the AMX, fewer threads
  stayed faster). i9-9900K: a product of order 128 73 → 39 µs, of order 192 107 → 90 µs; from Python at order
  1024, Cholesky 20 → 16 ms, `lstsq` 148 → 131 ms, `svd` 415 → 406 ms. Its packing is weighed the same way, so a small product packs in
  parallel too: order 128 39 → 30 µs (NumPy with OpenBLAS: 23), 192 90 → 62 µs (67). i9-10900X (AVX-512, ten
  cores): order 128 90 → 51 µs, 192 155 → 94 µs, 384 580 → 450 µs, 512 940 → 860 µs.
- **The thread pool runs one thread per physical core** where the system tells them (Linux: the distinct cores of
  the processors in the process's affinity, so `taskset` and cgroups count; macOS: `hw.physicalcpu`), not one per
  hyperthread: two threads on one core's hyperthreads share its multiply-add units. i9-9900K (eight cores, sixteen
  hyperthreads): a product of order 128 140 → 71 µs, of order 256 193 → 137 µs (NumPy with OpenBLAS: 130), the
  same at order 2048; from Python at order 1024, QR 80 → 66 ms (NumPy: 66), `eigh` 185 → 150 ms, `svd` 534 →
  426 ms, `lstsq` 173 → 145 ms, `solve` 26 → 21 ms. `get_num_threads()` reports the physical cores.
- **`einsum` of three operands or more contracts them in the cheapest order** (as `opt_einsum` chooses it):
  every order up to four operands, the cheapest in multiply-adds and then the smaller largest intermediate; past
  four, the cheapest pair sharing a label at each step. Each pair runs as the matrix products below, and an operand
  with nothing of its own to sum is no longer copied first. The order depends on the shapes alone, so a result is
  the same on any number of threads; it differs from the left-to-right order in the last bits where the order
  changes. M1 Pro: `"ij,jk,kl->il"` (200 × 10, 10 × 200, 200 × 200) 0.30 → 0.047 ms (NumPy's
  `einsum(optimize=True)`: 0.037), `"i,ij,j->"` (500) 0.85 → 0.10 ms (0.08), five 30 × 30 matrices 0.018 ms
  (0.050).
- **Every two-operand `einsum` contraction runs as matrix products** (as `opt_einsum` maps a pair to BLAS):
  each operand's axes are regrouped, labels shared with the output as batches, labels of one operand and the
  output as rows or columns, summed labels in ascending order as the depth, and the result laid out in the
  output's order. Each element takes the same terms in the same order as the canonical layout, so the bits are
  those of the canonical product; a dot product per batch sums as `"i,i->"` does. Only a label summed by one
  operand alone, or repeated within one, keeps the general loop. M1 Pro, 256 × 256: `"ij,kj->ik"` 29 → 0.18 ms
  (NumPy's `einsum(optimize=True)`: 0.12), `"ji,jk->ik"` 34 → 0.19 ms; `"bij,bjk->bik"` (32 × 64²) 15 → 0.08 ms
  (0.08); `"ijk,jkl->il"` (40³) 4.5 → 0.13 ms; `"bi,bi->b"` (1000 × 100) 0.34 → 0.021 ms (0.024).
- **A dot product (`einsum("i,i->")`) runs on vectors and every core**: chunks of 16 384 elements in parallel,
  each by several vector accumulators (AVX-512 or AVX2 for `float64` on x86-64), their sums added in the chunks'
  order: the same on any number of threads, no longer the ascending sum in the last bits. M1 Pro, from Python
  on Tensors: 100 000 elements 168 → 20 µs (NumPy's `dot`: 20, `einsum`: 63), 1 000 000 elements 1.68 ms →
  65 µs (NumPy's `dot`: 244). NumPy arrays passed in are copied into Tensors first (some 0.5 ms a million
  elements), as before.

### Fixed
- **The x86-64 kernels align the buffers they store whole registers into.** GCC 14, in C++20 under the address
  sanitizer, stored a register into an 8-byte-aligned buffer as if 64-byte-aligned: complex `eigh` crashed on an
  AVX-512 processor in such a build. Builds without the sanitizer, the published wheels among them, placed the
  buffer aligned and were not affected.

## 2026.10.5 — 2026-10-12

Faster dense linear algebra throughout (see BENCHMARKS.md for the tables against NumPy's BLAS/LAPACK).
Results that differ from 2026.10.4 in the last bits, each still the same on any number of threads: on x86-64
with AVX2 or AVX-512, the decompositions' row updates (now fused multiply-adds), real and complex; the
inverse and `solve` (a block's terms in ascending order); `lstsq` (a QR where the rank is surely full); and
complex products and decompositions past the portable path. `limit_gemm_path("portable")` keeps the classical
sums of the matrix product and of the row updates.

### Changed
- **`eigh` reduces to tridiagonal form faster**: each row of the trailing block is read once for both halves of
  its symmetric product (as `dsymv` reads it), on AVX-512 or AVX2 with FMA where the matrix product's kernel
  runs there (`gemm_path`), and the trailing update after each panel touches the lower triangle alone, the only
  one the reduction reads (as `dsyr2k`), in one product of twice the depth. Each step's partial sums no longer
  map their buffer anew. i9-10900X (AVX-512), order 1024: the reduction 243 → 170 ms on one thread, 153 → 125
  ms on twenty; `eigh` 275 → 237 ms. M1 Pro: the reduction 125 → 100 ms on one core.
- **`eigh`'s divide and conquer joins its halves on every core**: Löwner's weights and the eigenvectors'
  lengths are computed per pole and per vector in parallel, and the eigenvectors are put in ascending order row
  by row (they were gathered and written column by column, a stride of the whole order each). The same
  operations in the same order: the results are the same to the bit. Order 1024: i9-10900X 88 → 62 ms (137 →
  113 on one thread), M1 Pro 64 → 42 ms. Each join's matrix product then skips the zeros of the halves'
  block-diagonal eigenvectors, a product per half on the columns that reach it, as `dlaed3` multiplies them:
  i9-10900X 123 → 105 ms on one thread.
- **`eigh` and `svd` form their bases transposed**, as they return them: each block of reflectors is applied
  from the right to `Qᵀ` (or `Uᵀ`, `Vᵀ`), so that all three of its products have as many rows as the basis,
  where the block's few rows (32) made the first a product the kernel runs poorly; and no transposition is
  left at the end. i9-10900X, order 1024: the tridiagonal reduction 128 → 120 ms.
- **The decompositions' row updates and dot products run on AVX-512 or AVX2 with FMA** on x86-64, where
  the matrix product's kernel runs there (`gemm_path`; `limit_gemm_path("portable")` keeps them portable): a
  wheel is built for the baseline x86-64, two `double` per vector and no fused multiply-add. Each element is
  then one fused multiply-add, so LU, Cholesky, QR, the inverse, `eigh` and `svd` differ in the last bits from
  2026.10.4 on such processors. i9-10900X (a shared machine): `solve` of order 1024 about 30 → 25 ms, the
  inverse 63 → 57 ms, `svd` of order 512 about 165 → 134 ms; `eigh` 3–5 % faster.
- **Complex row updates run on AVX-512 or AVX2 with FMA** on x86-64, where the matrix product's kernel runs
  there: the triangular solves' row updates (`y −= Σ f·x`, each term `Re f · x` then `Im f` times the swapped
  parts, a fused multiply-add per part, the row held in registers through the terms), the single-term updates of
  the decompositions, and each row of `eigh`'s Hermitian product in one pass (`out += conj(row) · vᵢ` and
  `Σ row · v`). Complex results there differ in the last bits; the portable path and arm64 keep the template's
  complex products. i9-10900X, `complex128`: the inverse of order 256 13 → 6.8 ms (NumPy with OpenBLAS: 2.1),
  of order 1024 202 → 154 ms (64); `eigh` of order 512 145–188 → 112–125 ms (63), of order 1024 756–947 → 510 ms
  (335).
- **The matrix product keeps each A sliver in the L1 cache across its task's B slivers**, as BLIS orders its
  loops (the B sliver, 32 KiB on AVX-512, filled the L1 when it was the outer one). The same results to the bit.
  One core: i9-10900X (AVX-512) 72 → 77 GFLOP/s at order 2048, i5-8500 (AVX2) 47 → 49, M1 Pro (AMX) 205 → 214;
  all cores: i5-8500 207 → 222, M1 Pro 510 → 570 at order 1024.
- **LU looks one panel ahead** where the trailing block is at most 1024 columns wide: the next panel's columns
  are updated first, then the panel is factorised on the calling thread while the workers update the rest; its row
  swaps reach those columns once both are done. The same arithmetic in the same order: the factors are the same
  to the bit. M1 Pro: LU of order 512 2.33 → 2.05 ms, 1024 10.4 → 8.6 ms; x86-64 within noise.
- **`lstsq` answers by one QR factorisation where the rank is surely full**: `R⁻¹` gives a bound on the
  condition number, `‖R‖_F ‖R⁻¹‖_F`, and where it stays a hundred times under the reciprocal of NumPy's rank
  tolerance, `X = R⁻¹ Qᴴ B` (or `Q R⁻ᴴ B`, from a QR of `Aᴴ`, for a wide `A`) is the singular value
  decomposition's solution to rounding; elsewhere the decomposition decides, as before. `Q` is never formed: its
  blocks of reflectors are applied to `B`. The solution differs from 2026.10.4 in the last bits. M1 Pro:
  256 × 256 12.7 → 2.0 ms (NumPy with Accelerate: 7.1), 2000 × 1000 353 → 87 ms (208), 500 × 1000 87 → 20 ms
  (42), 4000 × 200 48 → 27 ms (23). i9-10900X: 256 × 256 21 → 4.8 ms (NumPy with OpenBLAS: 11.6), 2000 × 1000
  667 → 167 ms (239), 500 × 1000 121 → 31 ms (68), 4000 × 200 69 → 38 ms (33).
- **QR reflects each panel in a column-major copy**, where a reflector meets each column at unit stride (row by
  row, each row's part of the 32-column panel was a call of its own): QR 8–12 % faster on M1 Pro.
- **Complex products run on the real kernel** past the portable path (AVX2, AVX-512, AMX): one real product
  of twice the order, `[Re A | −Im A]·[[Re B, Im B], [Im B, −Re B]]`, by blocks of 512 columns and 256 of depth,
  where the complex tile was scalar and single-threaded in effect. Each element sums the products of A's real
  parts, then of its imaginary parts, in a fixed order on any number of threads: complex products, and the
  complex decompositions through them, differ in the last bits; `limit_gemm_path("portable")` keeps the classical
  sums. M1 Pro, `complex128`: a product of order 1024 188 → 23 ms (Accelerate: 30), the inverse 260 → 117 ms,
  `eigh` 642 → 418 ms. i9-10900X: the product 118 → 25–34 ms (OpenBLAS: 18), the inverse of order 512 84 → 49
  ms, `eigh` 298 → 170 ms.
- **Every matrix product and parallel loop asks the system for its thread count once**: glibc reads a file
  for it on each call, three system calls per product, which a container's file system (LXC's lxcfs) serves
  slowly. i5-8500 (six AVX2 cores) in a container: a product of order 128 by 64 290 → 52 µs, the inverse of
  order 128 1.8 → 0.41 ms and of order 1024 64 → 33 ms. Outside one, i9-10900X: the inverse of order 64 0.12 →
  0.06 ms.
- **The inverse, `solve` and LU solve their triangles a block at a time, in parallel**: within each block of
  64 rows, every chunk of columns runs the whole block's substitution at once (its columns depend on no other's),
  each row taking all its terms in registers on AVX-512 or AVX2 (a call per term, and a 16-row leaf through the
  matrix product, before). The inverse also leaves out the products with the zeros of `L⁻¹`'s upper triangle
  (as `dgetri`), and permutes its columns at the end. Each element still takes its terms in a fixed order, the
  same on any number of threads; the backward pass takes a block's in ascending order, so the inverse and `solve`
  differ in the last bits. i9-10900X (a shared machine), twenty threads: the inverse of order 1024 54 → 41 ms,
  of order 2048 235 → 180 ms (NumPy with OpenBLAS: 31, 219 ms); `solve` with 1024 right-hand sides 48 → 33 ms,
  with 16 of order 128 0.46 → 0.24 ms. M1 Pro: the inverse of order 2048 165 → 128 ms.
- **The matrix product zeroes no tile it computes in place**: a partial tile still goes through a zeroed copy,
  but whole tiles (nearly all of a large product) took the zeroing too, 1.5 KiB per AVX-512 tile (4 KiB on the
  AMX), a twelfth of an x86-64 inverse's samples. The same results to the bit.
- **`eigh` no longer zeroes buffers it writes whole** (each join's root gaps and eigenvector weights, megabytes
  at the top join; the panel's and the reflector blocks' copies): 3.4 % fewer instructions at order 512
  (callgrind), the same results to the bit.

### Fixed
- `make bench-linalg` without `SIZES` measured order 64 alone: the default list's commas split the arguments of
  the `$(or …)` it sat in.

## 2026.10.4 — 2026-10-12

### Changed
- **`eigh` and `svd` default to divide and conquer** (see Added), as LAPACK's `dsyevd`/`zheevd` and `dgesdd`, and
  matrix products run on a kernel chosen at run time (AVX-512, AVX2 or the Apple AMX, each element a chain of
  fused multiply-adds). Results differ from 2026.10.3 in the last bits, and within a repeated eigenvalue or
  singular value the basis may differ (both are orthonormal to working precision); `lstsq`, `pinv` and
  `matrix_rank` go through `svd`. The previous methods remain: `eigh(a, "tridiagonal_ql")` and
  `svd(a, "bidiagonal_qr")` (C++: `eigen_method::tridiagonal_ql`, `svd_method::bidiagonal_qr`); the new
  enumerators come last, so existing values keep their meaning.
  `limit_gemm_path("portable")` (or `NUMERICAL_GEMM=portable`) keeps products off the run-time kernels.
- **A matrix product no longer maps its packing storage anew each time**: the calling thread keeps it for the
  next product (up to 32 MiB). Fresh megabytes were faulted in page by page on every product: order 512 on 20
  x86-64 threads took 2.9 ms instead of 0.89. The packed operands start a cache line, so no vector load of
  them straddles two.
- **`asarray` is 10–20× faster** on a NumPy array (1e6 float64: 11 → 0.8 ms; arm64, Apple clang 16, `-O2`): the
  element type is resolved once per copy rather than per element, the innermost axis is one strided loop (a
  contiguous run of the output's type one `memcpy`), and the GIL is released during the copy.
- **Element-wise arithmetic, powers and extremes at NumPy's pace** (1e6 float64, NumPy's time in brackets):
  `x * 2.0` 3.4 → 0.80 ms (0.63), `M + row` 3.4 → 0.84 (0.80), `x ** 2` 18 → 0.80 (0.69), `z ** 2` (complex)
  80 → 0.68 (0.52), `max` 2.5 → 0.24 (0.14), `min` along axis 0 2.4 → 0.34 (0.23). Broadcasting runs the
  innermost axis as one loop; a single exponent of 2, 0.5 or −1 is `x·x`, `sqrt(x)` or `1/x`, as NumPy computes
  them (so `(1+1j) ** 2` is exactly `2j`); `max`/`min` compare over native vectors.

- **The kernels share a pool of threads started once**, rather than starting threads on every call: each
  run hands its chunks out as threads free up (a slower core takes fewer), a run nested in another or started
  while the pool is busy runs on its caller, and results are the same to the bit for any thread count. Matrix
  product of order 128–256: 5.4–6.1× → 4.2–5.0× and 3.0× → 2.4× NumPy's time (arm64, Apple clang 16, `-O2`).

- **Matrix products use more of the cores**: both operands are packed in parallel (one thread packed them
  while the others waited) into buffers no longer zeroed first. M1 Pro, 8 threads, float64: order 512
  153 → 178 GFLOPS, 1024 195 → 207 (one core: 41, about 80 % of its vector peak).

- **Medium matrix products wait less for their threads**: an idle thread polls for 0.1 ms before it sleeps, so
  the passes of a product (packing, then computing, panel after panel) find it awake, and a product too small
  to give each thread four tasks of whole blocks is cut into tasks of fewer whole tiles. Twenty x86-64 threads,
  float64: order 192 131 → 107 µs, 256 279 → 105, 384 490 → 349. M1 Pro: order 128 47 → 28 µs, 256 124 → 96;
  inverse, Cholesky and QR of order 128–384 5–17 % faster.

- **LU solves, inverses and QR faster when built by GCC** (the Linux wheels): the row updates of the
  factorisation, of the triangular solves and of the Householder reflections run over native vectors, where
  GCC's `-O2` left them scalar (Clang vectorises them itself, and keeps its loops). Each element is computed as
  before. x86-64, float64: `solve` of order 128–512 1.2–1.4× faster, `inverse` of order 256–512 1.2–1.3×.

- **The inverse sends more of its triangular solves through the matrix product kernel**: each block of 64
  rows is solved by leaves of 16, from a leaf to the rest of its block by a product. x86-64 (twenty threads,
  float64): order 128 1.1 → 0.55 ms, 192 2.7 → 1.6, 384 13 → 8.5, 512 20 → 16; arm64 unchanged.

- **LU factorisation solves its rows of U by leaves**, a product between them, factorises a tall panel
  recursively as LAPACK's dgetrf2 (its bottom updated by products, in parallel), and its panel's column updates
  run over native vectors under GCC. float64 `solve`: x86-64 (twenty threads) order 192 0.96 → 0.43 ms, 256
  1.85 → 1.03, 512 8.2 → 4.3–5.4; M1 Pro order 128–1024 5–15 % faster. The factors are unchanged where no product
  is fused.

- **Cholesky solves the rows below each panel by leaves**, a product for each leaf's terms from the panel's
  earlier columns. x86-64 float64 (twenty threads): order 128 0.25 → 0.16 ms, 256 0.93 → 0.72, 384 3.3 → 2.8;
  arm64 and orders of 512 and more unchanged. The factor is unchanged where no product is fused.

- **`eigh` reduces to tridiagonal form by blocks and forms its vectors by blocks**, as LAPACK's `dsytrd` and
  `dorgtr`: each panel of 32 reflections updates the trailing block at once through the matrix product kernel,
  the product `A v` of each reflection reads the lower triangle alone, each row once for its two uses (as
  `dsymv`), on every core, and the accumulated reflections go through the kernel by blocks. The rotations of a QL
  or QR sweep reach the vectors as LAPACK's `dlasr` applies them, each row read and written once per sweep. M1
  Pro, float64: order 256 13.8 → 9.1 ms, 512 107 → 54 (Accelerate 26); the reduction alone at order 1024 on
  twenty x86-64 threads 218 → 123 ms.

- **`svd` bidiagonalises on every core**: each reflection's columns (from the left) or rows (from the right)
  run in parallel, and a right reflection's products sum over native vectors. M1 Pro, float64, order 256 21.7 →
  18.3 ms, 512 146 → 114 (Accelerate 49).

### Added
- **`eigh` diagonalises the tridiagonal by divide and conquer**, as LAPACK's `dsyevd` and `zheevd`: the
  halves are joined by a rank-one update (Gu and Eisenstat's deflation, the secular equation solved from its
  nearer pole, Löwner's formula for orthogonal vectors), most of the work in matrix products. The default for
  `symmetric_eigen` (`eigen_method::divide_and_conquer`; implicit QL stays as `tridiagonal_ql`) and for
  `hermitian_eigen`; up to order 32, QL alone, as before. M1 Pro, float64, order 512: 54 → 40 ms (Accelerate
  26), the tridiagonal step 30 → 7.5 ms.
- **`svd` reduces a real matrix to bidiagonal form by panels**, as LAPACK's `dgebrd`: each panel of 32
  reflections from each side updates the trailing block at once through the matrix product kernel, and the
  block reflectors' Gram matrix (QR, `eigh` and `svd` form their bases from it) is one product too. M1 Pro,
  float64, order 512: `svd` 88 → 67 ms (Accelerate 49), `eigh` 40 → 37.
- **`svd` decomposes the bidiagonal by divide and conquer**, as LAPACK's `dgesdd`: a bidiagonal splits at a
  row into two with an extra column each side, whose null vectors rotate into one, and the arrow left in the
  middle is decomposed through its secular equation (solved in the squares from the nearer pole, so that both
  `d − σ` and `d + σ` are accurate) and Löwner's formula. The default (`svd_method::divide_and_conquer`;
  implicit-shift QR stays as `bidiagonal_qr`). M1 Pro, float64, order 512: 108 → 88 ms (Accelerate 49), the
  bidiagonal step 45 → 9. A zero arrow, which has no weight on its zero pole and so no root, is its own
  decomposition.
- **`make fuzz-linalg`**: every decomposition against NumPy on adversarial matrices (clustered, repeated and
  graded spectra, decoupled blocks, rank deficiency, extreme scales, complex) past the block and leaf
  boundaries, on every matrix-product kernel the processor runs, each answer held to a backward-error bound; a
  short fixed campaign runs with the Python tests. **`make bench-linalg`**: NumericAL against NumPy's
  BLAS/LAPACK, each library alone in its process (the tables in BENCHMARKS.md).
- **`float64` matrix products on the Apple AMX** (M1 to M4), the matrix coprocessor Accelerate uses. M1 Pro,
  8 threads, GFLOPS against Accelerate's, the product alone timed in C++: order 2048 423 (383), 1024 395
  (388), 512 277 (431), 256 209 (282); the vector units gave 204, 207, 178 and 145. One core: 160–180 (was
  41). Apple documents no instruction for it, so the path is guarded: compiled only for arm64 macOS (not at
  all under `NUMERICAL_NO_AMX`), used only on a CPU family of the M1 to M4 line, and only once a product
  computed on it equals, to the bit, the same product by `std::fma` in ascending order. On the AMX each element
  of a product is a chain of fused multiply-adds in ascending order of the depth, the same on any number of
  threads; it differs from the vector path in the last bits, as any fused product does. LU, Cholesky, QR, the
  inverse, `eigh` and `svd` take it through their matrix products.
- **`float64` matrix products on AVX-512 and AVX2 with FMA** (x86-64), chosen at run time: a wheel built for
  the baseline x86-64 compiles each tile for its instruction set and uses it only once `cpuid` reports the
  instructions and `xgetbv` the system saving their registers. Each element is a chain of fused multiply-adds
  in ascending order of the depth, the same on any number of threads. GFLOPS against OpenBLAS 0.3.34's
  (NumPy's), float64, the product alone timed in C++, each library alone in its process (`make bench-linalg`
  times it through Python, with its conversions: BENCHMARKS.md):
  i9-10900X (AVX-512, 10 cores), order 1024 540 (720), 2048 420 (590); one core 66–79 (82–99), was 11.
  i9-9900K (AVX2, 8 cores), order 1024 271 (353), 2048 213 (304); one core 54–58 (69).
- **`eigh(a, method)` and `svd(a, method)`** choose the algorithm, as the C++ classes did: `"divide_and_conquer"`
  (the default), `"tridiagonal_ql"` or `"jacobi"` for `eigh`, `"bidiagonal_qr"` or `"jacobi"` for `svd`; a name
  neither knows is a `ValueError`. `hermitian_eigen` takes an `eigen_method` too (divide and conquer or implicit
  QL; the Jacobi method, real only, is refused with `std::invalid_argument`).
- **`numerical.gemm_path()` and `limit_gemm_path(name)`** (C++: `numerical::gemm_path_in_use`,
  `limit_gemm_path`) report and cap the kernel float64 products run on, `"portable"`, `"avx2"`, `"avx512"` or
  `"amx"`: a cap takes the most capable path at or below it that runs here; `"portable"` is the vectors the
  compiler makes of `c + a·b`, fused or not as it compiles them. `NUMERICAL_GEMM` sets the cap at import,
  `NUMERICAL_AMX=0` keeps products off the AMX alone, and `get_config()["gemm_path"]` reports it.
- **`numerical.set_num_threads(n)` and `get_num_threads()`** (C++: `numerical::set_max_threads`,
  `max_threads`), and `NUMERICAL_NUM_THREADS` read at import, as `OMP_NUM_THREADS` caps BLAS: a process per core
  can keep the kernels to one thread each.

### Fixed
- **`linspace` equals NumPy's to the bit on arm64 Linux too.** The aarch64 wheel (GCC) fused each `i · step`
  into the addition after it, as GCC does across statements wherever a fused multiply-add exists: 19 of
  `linspace(-2, 5)`'s 50 values differed in the last bit. The product is now computed rounded, by
  `fma(i, step, -0)`, which no compiler can fuse. A CI leg runs the Python suite on arm64 Linux, built by GCC
  as the wheels are.
- **The thread cap holds**: under `set_num_threads(n)` (`set_max_threads`) a run takes the caller and at most
  `n − 1` workers (every worker joined every run, whatever the cap); at 1, and to answer `get_num_threads`, no
  thread is started. A process forked while the pool exists runs its kernels alone, rather than on workers it
  does not have (a child could hang on the parent's lock).
- **Below the AMX, the AMX is never probed**: `limit_gemm_path` under it, `NUMERICAL_AMX=0` or
  `NUMERICAL_GEMM=portable` keep even its self-test from running (a cap probed it first), and it is not used in a
  virtual machine, whose host decides what the processor offers. `NUMERICAL_AMX` also reads false, no and off, the
  more portable of it and `NUMERICAL_GEMM` wins, and a value neither reads, like an invalid
  `NUMERICAL_NUM_THREADS`, is ignored with a warning; `set_num_threads` refuses a negative count or a boolean
  with `ValueError`.
- **Subnormal entries no longer cost the bases their orthogonality** (in 2026.10.3 too): a Householder vector or a
  phase computed among subnormal numbers missed unit length by the coarse grid's error, which the input scaling
  does not remove when one column alone is tiny (`eigh` of a matrix with a column of 1e-320: ‖VᵀV − I‖ 1e-3;
  `qr` of a 1e-318 matrix: 6e-6; a Hermitian tridiagonal with 1e-321 couplings: 0.3). Each is now scaled up by an
  exact power of two first, as LAPACK's `dlarfg` rescales; nothing changes for normal numbers.
- **`asarray` of an `__array_interface__` whose type names an absurd size aborted the interpreter** (since
  2026.10.1); it is refused as an unknown type. A source with rows of no elements at a null address no longer
  reaches `memcpy` with it.
- **`eigh` reads only what it uses**: the lower triangle and the diagonal's real part, as `numpy.linalg.eigh`. A
  NaN in the upper triangle (or in the diagonal's imaginary part) raised; the lower triangle's are refused as before.
- **`max`/`min` along an empty axis raise**, as NumPy's, even when the result would be empty too
  (`min(zeros((3, 0, 0)), axis=1)` returned an empty tensor).

## 2026.10.3 — 2026-10-11

### Fixed
- **The sdist builds.** It carried no `include/` (no `MANIFEST.in`), so `pip install` on a platform without a
  wheel (free-threaded CPython, ppc64le, s390x, BSD…) failed on a missing header. CI now builds the sdist,
  installs it from source in a clean venv and runs the tests.
- **`lu_decomposition<long double>` compiles** (and `solve`, `determinant`, `inverse` with it): the pivot
  search held its magnitudes in a `double`, a narrowing for `long double` and `std::complex<long double>`.
  A test now instantiates every decomposition for `float`, `double`, `long double` and their complex forms,
  which compile cleanly under MSVC `/WX` and on x86-64, where `long double` is wider: every magnitude the
  library carries in `double` is converted to it explicitly, and a `complex<float>` is built from a `float`.
- **A boolean is not an index**: `t[True]` read row 1 and `t[False]` row 0 (`numpy.True_` too, before NumPy
  2.5), where NumPy reads a boolean as a mask. It raises `IndexError` now.
- **A Tensor's truth value and comparisons no longer answer wrongly**: `bool(t)` was `len(t) > 0`, and `a == b`
  compared identity. As NumPy's, `bool` gives the value of a one-element tensor and raises `ValueError` for
  any other size; `==`, `!=`, `<`, `<=`, `>`, `>=` raise `TypeError` until comparisons are element-wise, and a
  Tensor is unhashable. `numerical.array_equal(a, b)` compares two tensors whole, as NumPy's.
- **`arange` steps by the step its first two elements hold**, `(start + step) − start`, as NumPy's, and rounds
  each element once. The previous release said it equalled NumPy's to the bit; it differed by up to 1 280 units
  in the last place (`arange(1e16, 1e16 + 100, 1.0)`). It now equals NumPy's on arm64, where NumPy fuses the
  multiply-add; a NumPy build without fusion rounds twice and can differ in the last bits.

### Added
- **`repr(t)` shows the values**, one row per line, as NumPy's: `numerical.Tensor([[1.0, 2.0],` / `[3.0, 4.0]],
  dtype=float64)`; past 1000 elements each long axis keeps its first and last three entries around `...`.
- **`float(t)`, `int(t)`, `complex(t)` of a rank-0 tensor** (a full reduction along an axis of a vector, say),
  as NumPy's; any other rank raises `TypeError`.

### Changed
- **The extension is compiled without debug information** (the Linux wheel's was 7.8 MB with it).

## 2026.10.2 — 2026-10-11

### Fixed
- **An object that only claims to be a `Tensor` no longer crashes the interpreter.** `determinant`,
  `slogdet` and `asarray` trusted `isinstance`, which a mock with `spec=Tensor` passes, and read a tensor
  out of it (a segmentation fault). The object's real type is checked now; the impostor is refused.

### Added
- **A `Tensor` computes as a NumPy array**: `+ - * /` element by element with NumPy's broadcasting (numbers,
  lists and the reflected forms too; a real operand meeting a complex one is widened), `-t`, `t.sum()`,
  `t.mean()`, `t.max()`, `t.min()` of every element or along an `axis` (also as module functions),
  `t.reshape(…)` with one `-1`, and `numerical.zeros`, `ones`, `full`, `eye`, `arange`, `linspace`. Real
  arithmetic and creation equal NumPy's to the bit; sums follow NumPy's pairwise algorithm (its vector builds
  group terms their own way, so a long sum can differ in the last bits); a complex product or quotient agrees to
  a few units in the last place. `max` and `min` refuse complex128. C++: `tensor_ops.hpp`.
- **Element-wise functions**: `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `tanh`, `absolute` (`abs(t)`, float64 for
  either dtype), and `power` (`t ** p`, `p ** t`), as NumPy's to a few units in the last place. C++:
  `numerical::map` and `numerical::pow`.
- **Every function takes array-likes, as NumPy's do**: a NumPy array, a nested list or a number goes through
  `asarray` (zero-copy where it can); `nm.solve(np_array, [1.0, 2.0])` raised `TypeError: expected a
  numerical.Tensor`.
- **A matrix right-hand side for `solve` and `lstsq`** (`b` of shape `n × k`, one system per column), as
  NumPy's: one factorisation, then every column. C++: `solve(matrix, matrix)` and `lstsq(matrix, matrix)`.
- **`qr` of a wide matrix** (`m < n`), as NumPy's reduced `qr`: `Q` is `m × m`, `R` is `m × n` upper
  trapezoidal; `solve` of a wide `qr_decomposition` refuses its underdetermined system (`lstsq` solves it).
- **A real operand meets a complex one**: the real ones are widened to `complex128`, as NumPy promotes them
  (`einsum`, `solve` and `lstsq` refused operands of two dtypes).
- **A `Tensor` indexes, iterates, transposes and multiplies as a NumPy array**: `t[i]`, `t[i, j]`,
  `t[1:5:2, ::-1]` (basic indexing, negative indices and steps; all integers give a number), `len(t)`,
  `for row in t`, `t.T`, `a @ b` for vectors and matrices (two vectors give a number), `t[()]` for a rank-0
  tensor's number. A Tensor is never written through, so its indexed copies read as NumPy's views.
- **`eigh` of a complex Hermitian matrix**, as `numpy.linalg.eigh` takes it: real eigenvalues, complex
  eigenvectors (C++: `hermitian_eigen`). It refused anything but `float64`.
- **`LinAlgError`**, raised by every linear-algebra function where it cannot compute its answer (singular, not
  positive definite, non-finite, no convergence, wrong shape). It is a `ValueError`, as
  `numpy.linalg.LinAlgError` is, and a `numerical.error`, so existing `except numerical.error` keeps working.

### Changed
- **The matrix product is 1.3 to 3.2 times faster** (`a * b`, `einsum("ij,jk->ik", …)`, and the Python `@`
  and `einsum` over them): a packed, register-tiled kernel in the loop structure of BLIS (`gemm.hpp`), the tile
  held in native vectors for `float` and `double` under GCC and Clang. `double`, best of N: arm64 with 8 cores,
  Apple clang 16, `-O2`, 1.3× at 128 to 3.2× at 2048 (121 ms, 142 GFLOP/s); x86-64 AVX2 with 2 cores, GCC 14
  `-O2` without `-march`, 1.7× at 128 to 3.0× at 2048. Against BLAS (`np.matmul`) the gap goes from about 10×
  to about 3×. Every element is still summed in ascending order of the inner index, the order of the loop it
  replaces, on any number of threads; `a * b` and `einsum` now run the same code and agree to the bit. Products below
  8³ multiply-adds or shallower than 8 keep the plain loop.
- **The LU factorisation is 4.9 times faster at order 1024** (80.8 → 16.6 ms; 1.8× at 256, 3.0× at 512), and
  with it `determinant`, `slogdet`, `solve` and `inverse`: blocked as LAPACK's `dgetrf`, panels of 64 columns
  factorised in a column-major copy and the trailing block updated by the matrix product kernel. It regroups
  the unblocked algorithm's updates without reordering any, so without multiply-add fusion the factors are the
  same to the bit. Against LAPACK the gap goes from 6–13× to 2.4–3.5× (arm64 with 8 cores, Apple clang 16,
  `-O2`).
- **`inverse` is 5.2 times faster at order 1024** (241 → 46 ms; 3.3× at 512), and `solve` with a matrix
  right-hand side with it: every column is solved at once on the factors, block of rows by block of rows,
  through the matrix product kernel. A column agrees with the vector `solve` to rounding (the backward pass
  takes the farther blocks' terms first). Against LAPACK the gap goes from 11× to 2.2×. C++:
  `lu_decomposition::solve(matrix)`.
- **`svd` is 1.7 times faster again at order 1024** (1.67 → 1.01 s) and **`eigh` 1.2 times** (0.98 → 0.80 s):
  the singular vectors are formed from the bidiagonal reduction's reflectors by blocks through the matrix product
  kernel, and the rotations of the QR and QL iterations are recorded and applied once, in parallel by columns,
  each element receiving them in the same order. What remains of the gap to LAPACK (about 4× for both) is the
  unblocked bidiagonal and tridiagonal reductions.
- **`qr` is 3.9 times faster at order 1024** (393 → 101 ms; 2.7× at 512): blocked as LAPACK's `dgeqrf`, the
  reflectors of a panel of 32 columns applied to the rest at once as `I − V T Vᴴ` through the matrix product
  kernel, and `Q` formed the same way. Against LAPACK the gap goes from 6.3× to 1.7×.
- **`cholesky` is 6.2 times faster at order 1024** (139 → 22.5 ms; 1.9× at 256, 3.5× at 512): blocked on the
  same kernel, each panel's rows below its diagonal block in parallel; without multiply-add fusion the factor is
  the unblocked one to the bit. Against LAPACK the gap goes from about 12× to 1.8× at 1024.
- **`svd` is 48 times faster** (512 × 512: 11.2 → 0.24 s; 256 × 256: 1.0 → 0.031 s; arm64, Apple clang 16,
  `-O2`): after the Householder QR, `R` is reduced to bidiagonal form and diagonalised by implicit-shift QR,
  the method of LAPACK's `dgesvd`; the reconstruction error of a 512 × 512 falls from 6e-13 to 5e-14. One-sided
  Jacobi, which gives every singular value to high relative accuracy, stays on request and is itself 6.6 times
  faster (its sweeps rotate contiguous rows). C++: `svd_decomposition` takes the method as a second parameter
  (`svd_method::bidiagonal_qr`, the default, or `svd_method::jacobi`). `lstsq`, `pinv` and `matrix_rank` go
  through the default.
- **`eigh` is 100 times faster and more accurate** (512 × 512: 14.6 s → 0.12 s; 256 × 256: 785 → 14 ms; arm64,
  Apple clang 16, `-O2`): the matrix is reduced to tridiagonal form by Householder reflections, then diagonalised
  by implicit QL, the method of LAPACK's `dsyev`. Cyclic Jacobi took O(n³) per sweep and stopped at 1e-12 of the
  matrix norm; the residual `|AV − VΛ|` of a 256 × 256 falls from 4e-13 to 5e-14. C++: `symmetric_eigen`'s
  second parameter is now the method (`eigen_method::tridiagonal_ql`, the default, or `eigen_method::jacobi`);
  it was a sweep bound.
- **QR is 9 to 14 times faster** (512 × 512: 630 → 44 ms; 256 × 256: 48 → 5.6 ms; arm64, Apple clang 16, `-O2`):
  each Householder reflection walked the row-major matrix column by column; it now walks it row by row, on
  contiguous memory. `qr`, `lstsq`, `pinv`, `matrix_rank` and `svd` (which starts with a QR) all use it.

## 2026.10.1 — 2026-10-11

### Added
- **`asarray` reads what NumPy users pass it**: bool, integer, float32 and complex64 arrays (as
  float64 or complex128), in either byte order, at any strides (`a.T`, `a[::-1, ::2]`, Fortran order),
  nested lists and tuples of numbers, and plain numbers. It refused everything but C-contiguous float64
  and complex128.
- **`einsum(spec, operands)` over a `std::vector` of operands** counted at run time, for a caller that
  holds them in a container (SciLang's interpreter called `detail::einsum_impl` for this).
- **`slogdet`, `pinv` and `matrix_rank`**, as `numpy.linalg` gives them (C++: `lu_decomposition::
  log_determinant`, `pinv`, `matrix_rank`). `determinant` of `1e-2·I` of order 200 underflows to 0.0;
  its `slogdet` is `(1.0, -921.03)`.

### Changed
- **SciForge v2026.10.2**: CI pins and the `sciforge-build` floor (was 2026.6.x), so an isolated wheel
  build compiles against the hardened binding headers.
- **`svd` returns `(U, S, Vh)`, as NumPy's `svd(a, full_matrices=False)` does** (Python; C++ adds
  `svd_decomposition::vh()`). The third factor was `V`, so NumPy's idiom `(U * S) @ Vh` reconstructed a
  wrong matrix without an error. Code that transposed the third factor itself must stop doing so.
- **The SVD takes any shape and a complex matrix, and keeps its small singular values.** It was
  the eigendecomposition of `Aᵀ A`, which squares the condition number: true singular values
  `[1, 1e-4, 1e-8, 1e-12]` came back as `[…, 9.7e-9, 0]`, and `U` lost its orthonormality where
  `A` was rank-deficient. It is now a Householder QR then one-sided Jacobi on `R`, which gives each
  singular value to high relative accuracy; `U` (`m × k`) and `V` (`n × k`), `k = min(m, n)`, stay
  orthonormal at any rank. `svd_decomposition` is a class template (`svd_decomposition<T>`, deduced
  from its argument).
- **QR is computed by Householder reflections.** Modified Gram–Schmidt lost orthogonality on an
  ill-conditioned matrix (Hilbert-10: `|QᵀQ − I|` 2.2e-4) and refused Hilbert-12 as "linearly
  dependent", which now factorises with `|QᵀQ − I|` 1.8e-15. A rank-deficient matrix factorises too
  (with a zero on `R`'s diagonal); `qr(a).solve(b)` refuses it, and `lstsq` solves it.
- **`lstsq` gives NumPy's minimum-norm least-squares solution, for any shape and rank**, from the
  SVD. Through QR it lost accuracy on a polynomial fit (Vandermonde of degree 11: a coefficient off
  by 0.60; the test's degree-11 fit now recovers each within 1e-9) and refused a rank-deficient or
  wide system.
- **`eigh` reads the lower triangle, as `numpy.linalg.eigh` does by default**; it read the upper one
  of a matrix that is not symmetric.
- **A large computation releases the GIL** (from 64 × 64 elements): `solve`, `inverse`, `lstsq`,
  `cholesky`, `qr`, `eigh`, `svd`, `determinant` and `einsum` run in parallel from several Python
  threads.
- **`einsum` over three operands or more contracts them two at a time**, after summing each over the
  labels only it carries: `ij,jk,kl->il` of order 60 takes 0.11 ms instead of 29 (arm64, Apple clang 16,
  `-O3`), as it ran one loop over every label. `i,j,k,l,m->` over five vectors of 65 536 ones gives 2⁸⁰
  exactly, where it raised a loop-count overflow.
- **A parallel loop starts as many threads as its work pays for.** It started one per hardware thread
  as soon as it had 16 or 64 indices, whatever their work: a 16 × 16 `inverse` took 177 µs instead of
  8, a 64 × 64 matrix product 95 µs instead of 35.

### Fixed
- **Every decomposition refuses an infinite or NaN entry** (`non_finite_error`), named after the
  decomposition asked for. `eigh` of `[[1, nan], [nan, 2]]` returned `[1, 2]`.
- **An exception in a parallel worker reaches the caller** once every worker has joined; it called
  `std::terminate`.
- **`asarray` refuses an `__array_interface__` whose data address is null** while the shape has
  elements, and one whose `data` tuple is empty; both crashed the interpreter.
- **`einsum` no longer wraps its count of terms**: five summed labels of 65 536 wrapped it to 0 and
  returned 0.0 (the count is checked, and such a spec now sums each operand alone first).
- **The Jacobi methods bound their sweeps** (`convergence_error`) instead of looping without end.

## 2026.10.0 — 2026-10-10

First release under the name NumericAL (formerly SciNum): dense vectors, matrices and tensors with
`einsum`, LU, Cholesky, QR, symmetric eigen and SVD decompositions, and a zero-copy Python binding
(`pip install numeric-al`, `import numerical`).
