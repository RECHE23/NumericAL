# SciPy's modules

Five of SciPy's modules have their namesakes, with SciPy's names, arguments, answers and refusals, on Tensors:

| Module | SciPy's | What it holds |
| --- | --- | --- |
| {mod}`numerical.sparse` | `scipy.sparse` | `csr_array`, `csc_array`, `coo_array`, `bsr_array`, `dia_array`, `lil_array`, `dok_array`, the functions that build them, `.npz` files |
| {mod}`numerical.sparse.linalg` | `scipy.sparse.linalg` | iterative and direct solvers, operators, eigenvalues, singular values, norms |
| {mod}`numerical.integrate` | `scipy.integrate` | `quad` and its kin, the rules over samples, `solve_ivp` |
| {mod}`numerical.interpolate` | `scipy.interpolate` | piecewise polynomials, cubic splines, PCHIP, Akima; B-splines, through points, nearest them, smoothing them |
| {mod}`numerical.differentiate` | `scipy.differentiate` | `derivative`, `jacobian`, `hessian` |

They are loaded once one is asked: `import numerical` alone does not pay for them. SciPy need not be installed; its sparse
arrays, matrices and operators are taken where it is.

## Sparse matrices

```pycon
>>> from numerical.sparse import csr_array, diags_array
>>> a = diags_array([[4.0], [-1.0], [-1.0]], offsets=[0, 1, -1], shape=(1000, 1000), format="csr")
>>> a.nnz, a.format
(2998, 'csr')
>>> (a @ ([1.0] * 1000))[:3]
numerical.Tensor([3.0, 2.0, 2.0], dtype=float64)
>>> (a + csr_array((1000, 1000))).shape
(1000, 1000)
```

A product is shared among the threads by rows, with the same bits on any number of them. The arrays by compressed lines are always
in order and without duplicates, where SciPy's leave either to `sort_indices` and `sum_duplicates`.

A Tensor never changes, nor do the elements of these arrays. Two formats are there to be filled, `lil_array`, by rows, and `dok_array`, in
any order; convert the array once it is full, for the products and the solvers:

```pycon
>>> from numerical.sparse import dok_array
>>> k = dok_array((4, 4))
>>> for e in range(3):
...     k[e:e + 2, e:e + 2] += [[1.0, -1.0], [-1.0, 1.0]]
>>> k[0, 0] = 5.0
>>> k.tocsr().toarray()
numerical.Tensor([[5.0, -1.0, 0.0, 0.0],
                  [-1.0, 2.0, -1.0, 0.0],
                  [0.0, -1.0, 2.0, -1.0],
                  [0.0, 0.0, -1.0, 1.0]], dtype=float64)
```

Choose the format by what is done with it: `csr_array` for products and rows, `csc_array` for columns and factorisations,
`dia_array` where a few diagonals hold everything, `bsr_array` where the elements come in blocks of one size, `coo_array` to build from triplets,
`lil_array` or `dok_array` to assign.

## Systems

`cg` for a symmetric positive definite matrix, `gmres` for any, `splu` or `spsolve` where the factors stay sparse:

```pycon
>>> from numerical.sparse.linalg import LinearOperator, cg, gmres, spilu, splu
>>> b = a @ ([1.0] * 1000)
>>> x, info = cg(a, b, rtol=1e-10)
>>> info, round(float(x[500]), 8)
(0, 1.0)
>>> lu = splu(a.tocsc())
>>> round(float(lu.solve(b)[500]), 12)
1.0
```

An incomplete factorisation preconditions the iterations where they are many:

```pycon
>>> ilu = spilu(a.tocsc(), drop_tol=1e-3)
>>> x, info = gmres(a, b, M=LinearOperator(a.shape, matvec=ilu.solve), rtol=1e-10)
>>> info, round(float(x[0]), 8)
(0, 1.0)
```

## Eigenvalues

`eigsh` for a symmetric or Hermitian matrix, `eigs` for any, `svds` for singular values. The least eigenvalues are found
soonest near a `sigma`, by one factorisation:

```pycon
>>> from numerical.sparse.linalg import eigsh
>>> [round(w, 6) for w in eigsh(a, 2, sigma=0.0, return_eigenvectors=False).tolist()]
[2.00001, 2.000039]
```

Two limits to know. A `sigma` that is nearly an eigenvalue leaves the vectors beside it less accurate than the values: `A v - w v` is held
under the square root of the precision (1.5e-8 of the matrix's norm in double precision), and past it `eigsh` raises `ArpackNoConvergence`.
And `svds` works on `Aᴴ A`: singular values under a few times that same share of the greatest are not told from zero. For those of a matrix that
fits in memory, use `numerical.svd`.

## Integrals, differential equations, interpolants, derivatives

```pycon
>>> import math
>>> from numerical.integrate import quad, solve_ivp
>>> value, error = quad(lambda x: math.exp(-x * x), 0, math.inf)
>>> round(value, 12)
0.886226925453
>>> solution = solve_ivp(lambda t, y: -y, (0, 1), [1.0], rtol=1e-9, atol=1e-12)
>>> round(float(solution.y[0, -1]), 7)
0.3678794
>>> from numerical.interpolate import CubicSpline
>>> round(float(CubicSpline([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 8.0, 27.0])(1.5)), 12)
3.375
>>> from numerical.interpolate import make_interp_spline
>>> spline = make_interp_spline([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 32.0, 243.0, 1024.0, 3125.0], k=5)
>>> round(float(spline(1.5)), 9)
7.59375
>>> import numerical
>>> from numerical.differentiate import derivative
>>> round(float(derivative(numerical.exp, 0.0).df), 12)
1.0
```

## How they are held

`make fuzz-modules`, and `fuzz-long.yml` every week, draws matrices, systems, integrands and data that break weak code, and holds each
answer to what defines it: the dense matrix to the bit, a residual, a dense eigenvalue, an exact derivative; SciPy's where nothing does.

## Where the answers differ

`quad`, the rules over samples and the interpolants give SciPy's bits where its build computes as this one; the iterative
solvers and `solve_ivp` take SciPy's steps, and agree to the rounding a problem amplifies. These differ on purpose:

- **`splu`, `spilu`**: the factors and permutations are this library's, not SuperLU's; the solutions agree to rounding, and `spilu` leaves
  out other elements.
- **`eigsh`** looks again from a drawn vector once it has its eigenvalues, so that no copy of a repeated one is missed; the vectors `svds`
  gives for a singular value of zero are of the null space, where SciPy 1.18's may be a rounding's.
- **`eigsh`, `eigs`, `svds`**: the first vector is drawn the same at each call where `rng` is not given; the eigenvalues always come in
  one order, a complex matrix's too. The signs, or phases, of the vectors are not SciPy's.
- **`expm_multiply` over an interval** is accurate for any `start` and `stop`, where SciPy 1.18's answers are wrong for a `start` far from
  zero or after `stop`.
- **Splines**: `make_lsq_spline` and `make_interp_spline` raise `LinAlgError` where the points leave a coefficient undetermined (Schoenberg
  and Whitney's condition), where SciPy 1.18 may answer with numbers rounding made. A periodic spline of complex values keeps their imaginary
  parts, which SciPy's loses, and `BSpline.integrate` takes complex coefficients.
- **`BSpline` whose last base knot is repeated** takes at that knot, and past it, the last interval that is not empty: its integral and its
  value there are the spline's, where SciPy 1.18's are 0.
- **`quad`** takes no `scipy.LowLevelCallable`: give it a function.
- **`solve_ivp` by `LSODA`** keeps to `min_step`, which SciPy 1.18 reads and leaves out; takes a step again, shorter, where the right-hand
  side gives NaN, where SciPy's takes the step; and fails once 500 steps in a row do not move the time, where SciPy's goes on from a state
  that may have grown past any use. Its message tells the cause of a failure, which SciPy's leaves to a warning.
- **`quad` of a reversed interval with `complex_func=True`** is negated, as a real one's; a limit that is NaN makes the integral NaN, where
  SciPy 1.18 answers 0 for the second one.
- **`solve_ivp`** refuses a `t_span` that holds NaN, which SciPy 1.18's explicit solvers never leave.
- **`lil_array`, `dok_array`** hold Python's numbers, always of the array's dtype, and never share them with the array they are made from;
  `+=` and `*=` change a `dok_array` in place too, in the dtype it has. SciPy 1.18's `dok_array` raises `KeyError` where a position is
  given twice and assigned zero.
- **NumPy's ufuncs do not take a sparse array**: `np.sqrt(a)`, `np.abs(a)` raise `TypeError`, where SciPy's arrays answer. Use the array's own
  methods, `a.sqrt()` and `abs(a)`.
- **Indices are int64**; an array, a `kron` or a `reshape` whose positions pass them raises `OverflowError`; complex numbers have no order, and `max` or `<` of a complex sparse array is refused.

## What is not there

- **`scipy.sparse`**: the arrays' `resize`, `prune` and `check_format`; the older matrices (`csr_matrix` and its kin, whose `*` is a matrix product) and the functions that make them (`diags`,
  `eye`, `rand`): use the arrays and `diags_array`, `eye_array`, `random_array`.
- **`scipy.sparse.linalg`**: `lobpcg`, `funm_multiply_krylov`, `LaplacianNd`.
- **`scipy.integrate`**: the older `odeint` and `ode`; `solve_bvp`; `quad_vec`, `cubature`, `tanhsinh`, `nsum`, `fixed_quad`,
  `newton_cotes`, `lebedev_rule` and `qmc_quad`.
- **`scipy.interpolate`**: the older FITPACK functions (`splrep`, `UnivariateSpline`), which `BSpline` and its makers replace; `interp1d`,
  `BPoly`, the barycentric, Krogh, Padé, `AAA` and Floater–Hormann interpolants, and everything of several variables; of `PPoly` and the
  cubic interpolants, `roots`, `solve` and `extend`.
