# Differences from NumPy and SciPy

NumericAL answers as NumPy 2 and SciPy do wherever it carries their names. This page lists where a program written
for them meets something else: a default chosen between the two, a refusal where they compute, a dtype or an
operation that is not there yet. The differential fuzzers (`make fuzz-linalg`, `make fuzz-scipy`, `make fuzz-edges`)
hold everything else to NumPy's and SciPy's answers.

## Names that NumPy and SciPy both use

One namespace carries both libraries' names. Where they disagree on a default, NumericAL takes NumPy's and accepts
SciPy's arguments:

| Function | NumericAL, as NumPy | SciPy's default | The SciPy call |
| --- | --- | --- | --- |
| `cholesky(a)` | the lower factor `L` | the upper factor `U` | `cholesky(a, lower=False)` |
| `qr(a)` | the reduced factors | the full factors | `qr(a, mode="full")`, `mode="economic"` |
| `eigh(a, b)` | — | the pencil `a x = λ b x` | the same: a matrix in NumPy's `UPLO` place is SciPy's `b` |
| `lstsq(a, b)` | `rcond` as NumPy's, the residue of a vector `b` a one-element tensor | `cond`, the residue a number | `lstsq(a, b, cond=…)` answers as SciPy's |
| `svd(a)` | the full factors, as both | — | `lapack_driver="gesvd"` takes `gesvd`'s algorithm |

A port from SciPy that relies on `cholesky`'s or `qr`'s default changes its answer without a word: pass the argument
explicitly.

## Refusals where NumPy and SciPy compute

- **A NaN or an infinity** in a matrix a decomposition reads (in the triangle read, where only one is) raises
  {class}`numerical.LinAlgError`, where NumPy returns NaN factors or raises depending on the routine.
- **A negative or NaN tolerance** raises, where NumPy's `pinv` and `matrix_rank` return infinities or a rank of 0.
- **`lu_solve` with a zero on `U`'s diagonal** raises, where SciPy's divides by it.
- **A singular system** raises in `solve` and `inv`, as NumPy's; an ill-conditioned one warns with
  {class}`numerical.LinAlgWarning`, as SciPy's.

A `LinAlgError` is a `ValueError`, as NumPy's is, and a `numerical.error`. Where NumPy is loaded, it is also a
`numpy.linalg.LinAlgError` (SciPy's is the same class), so
`except np.linalg.LinAlgError` catches it, and an axis out of range, a {class}`numerical.AxisError` (a `ValueError`
and an `IndexError`), is also a `numpy.exceptions.AxisError`; where `scipy.linalg` is loaded, the warning is also a
`scipy.linalg.LinAlgWarning`.

## Answers that differ on purpose

- **A number is a rank-0 Tensor**: a full reduction (`sum(t)`, `t.max()`, `norm(v)`, `det(a)`), a dot product of two
  vectors and an index into every axis (`t[0, 1]`) answer a Tensor of shape `()` in the dtype NumPy's scalar would
  have, as the array API's arrays do, where NumPy answers a scalar of its own (`numpy.float64`, itself a Python
  float). It converts as a number does (`float(x)`, `int(x)`, `complex(x)`, an index), prints as its number (`str`,
  `f"{x:.3f}"`), rounds (`round(x)`) and hashes as it, so that it stands for the number in a set or a dict; `x.item()`
  is the Python number. `isinstance(x, float)` is false, as is `type(x) is int`.
- **2-norms never overflow or underflow** where their value is in range: `vector_norm([1e200, 1e200])` is
  1.414e200, where NumPy's is infinite.
- **`maximum`, `minimum`, `fmax`, `fmin`, `max` and `min` order the zeros** as IEEE 754-2019: +0 above −0,
  whatever the order they come in. NumPy on arm64 agrees; NumPy on x86-64 keeps the sign its loops meet first.
- **A complex times a real multiplies each part by the real** (`x * y`, `outer`, `kron`): `(a + bi) c` is
  `ac + bci`, as NumPy's `x * y`. NumPy's `outer` and `kron` promote the real to a complex first on some processors,
  `(a + bi)(c + 0i)`, whose real part `ac − b·0` turns a −0 into +0 (NumPy 2.5.5 on x86-64: `outer` of
  `-2.2e-308 - 0.1j` and `5.6e-309` has a real part of +0, `x * y` of −0).
- **`power` of float64 on an x86-64 processor with AVX-512** is the C library's, as NumPy's on other processors;
  NumPy's there is its own vector kernel, whose last bit differs from it in some 5 % of the powers.
- **`exp` of float64** is NumericAL's own, in vectors (a table of 2^(j/128) and a polynomial): within 0.506 ulp of the
  exact value, the same bits on every processor with fused multiply-add, three times faster than the C
  library's on one core. NumPy's is the C library's (its own vector kernel on x86-64 with AVX-512): the last bit differs in some
  0.2 % of the values. A subnormal or zero result is the C library's; an x86-64 processor without FMA, and a build by
  MSVC, take the C library's throughout.
- **`expm1` of float64** is NumericAL's own too, on `exp`'s table, its leading sums exact: within 0.503 ulp of the
  exact value (the C library's, NumPy's, 0.6 or so), the same bits on every processor with fused multiply-add. The
  last bit differs from NumPy's in some 0.2 % of the values; ±0, the values below 2^-54 (themselves) and those below
  −40 (−1) are the library's. Where `exp` takes the C library's, so does `expm1`.
- **`tanh` of float64** is NumericAL's own as well, t/(t + 2) of t = expm1(2|x|) carried in two parts: within 0.502
  ulp of the exact value, the same bits on every processor with fused multiply-add. NumPy's is its own vector kernel
  (within 1.1 ulp or so on arm64) or the C library's: the last bit differs from it in some 20 % of the values on
  arm64. ±0, the values below 2^-27 (themselves) and those past 22 (±1) are the library's. Where `exp` takes the C
  library's, so does `tanh`.
- **`arctan` of float64** is NumericAL's own too, by a table of atan(k/64) and the series of the remainder: within
  0.501 ulp of the exact value (macOS's C library, NumPy's there, 0.86), the same bits on every processor with fused
  multiply-add. The last bit differs from NumPy's in some 9 % of the values on macOS. ±0, the
  values below 2^-27 (themselves), those past 2^54 (±π/2) and NaN are the library's. Where `exp` takes the C
  library's, so does `arctan`.
- **`sin` and `cos` of float64** are NumericAL's own, by a table of sin(jπ/32) and cos(jπ/32) and short series,
  the reduction by π/32 in three parts: within 0.502 ulp of the exact value (macOS's C library, NumPy's there, 0.86),
  the same bits on every processor with fused multiply-add, under every compiler. The last bit differs from NumPy's in
  some 4 % of the values on macOS. The values below 2^-27 (themselves, and 1) are exact; past 2^20, and for an
  infinity or a NaN, the C library's. Where `exp` takes the C library's, so do `sin` and `cos`.
- **`eig` and `eigvals` answer in complex numbers** whatever the eigenvalues, as NumPy 2.5's and SciPy's; NumPy
  before 2.5 made them real where it could.
- **A float32 or complex64 decomposition** is computed in double precision and rounded to single, below order 500
  (see {doc}`linalg`): the double answer of the same values, rounded once, where NumPy's LAPACK computes in single.
  From order 500, `solve`, `inv`, `det`, `slogdet`, `cholesky`, `lu_factor` and `lu_solve` factorise in single
  precision, as NumPy's LAPACK does, and differ from it in the last bits; the other decompositions stay in double.
  A float32 or complex64 FFT computes in single precision at every length, as NumPy's pocketfft, its last bits
  NumPy's or not.
- **A float32 sum of more than a thousand elements on 32-bit Windows**: NumPy's build there ends on other last bits
  than its other builds, whose bits NumericAL's are everywhere.
- **A sum along an axis that is not the last** (`sum(a, axis=0)` of a matrix, and the `mean`, `var` and `std` over
  it) adds each column pairwise, as NumPy adds along the last axis; NumPy adds such an axis row after row, in order.
  The last bits differ where the terms are of very different sizes, ours nearer the exact sum. With `initial=`, each
  column starts with it, the first term of its pairwise sum, where NumPy's rows add to it in order: the same bits
  below 8 terms (4 complex ones), where a pairwise sum is in order.
- **A sum in another dtype** (`sum(a, dtype="float64")` of a float32 `a`) converts every element and adds them
  pairwise, as a sum of that dtype; NumPy converts 8192 elements at a time, adds each block pairwise and the blocks in
  order. The last bits differ past 8192 elements.
- **`round` to many places, and an integer's to tens or hundreds, is exact**: NumPy's scales by 10ᵈ in floating point,
  which moves a last bit (`round(x, 15)` near 10) or overflows (`round(1e307, 2)`: inf), and rounds an integer
  through float64 (not exact past 2⁵³).
- **`sort`** keeps equal elements in their order whatever `kind`; NumPy's default sort may order them otherwise, which
  only a zero's sign or a NaN's payload shows.
  A `histogram` with weights between given edges sums the weights of equal values in their order too; NumPy's, in
  its sort's, which can move a last bit.
- **`median`, `nanmedian` and the quantiles of the largest values** answer them exactly: NumPy averages a middle
  value with itself (or interpolates between two equal ones), which overflows past half the largest float, so
  `nanmedian([1.7976931348623157e308])` is infinite there.
- **`geomspace` is within 3 ulps of the exact values**: NumPy's takes `10 ** y` between the `log10` of its ends,
  whose roundings carry into each value up to some 2·(|ln start| + |ln stop|) ulps (1500 over 10^±300); ours give
  their exponents' roundings back. The last bits differ where NumPy's are that far.
- **`take` with `mode="wrap"` from an empty axis** raises IndexError, as NumPy does for a result with elements; for
  one without, NumPy's loop never ends (numpy/numpy#11677).
- **`partition` and `argpartition`** select as NumPy's do (the element at each `kth` the sorted one, none larger
  before it, none smaller after), the rest in no order specified, which is not NumPy's own arrangement: compare the
  elements at the `kth` positions, not the whole lines.
- **`bitwise_count` answers int64**, NumPy's uint8 (NumericAL has no unsigned dtype). An int64 shifted by 64 places
  or more (or a negative count) is 0, or −1 to the right of a negative number, as NumPy defines it; its 32-bit Windows
  build shifts as the processor does, the count taken modulo 64.
- **`frexp`'s exponents are int64**, NumPy's int32, and 0 for an infinity or a NaN, where NumPy's are its C
  library's (0 from glibc and macOS, −1 from MSVC); `empty` gives zeros (no element of a Tensor is ever unset).
- **Floating-point warnings.** An invalid operation, a division by zero or an overflow answers IEEE 754's NaN or
  infinity without NumPy's `RuntimeWarning` ("invalid value encountered…"); there is no `errstate`.
- **`take` with an array of booleans over the first axis** selects where they are true, with a `DeprecationWarning`; NumPy reads
  them as the positions 1 and 0, and so will NumericAL from 2027.2.0. `a[mask]` selects in both.
- **`insert` before a list of bools** inserts before each true position, as NumPy does for a bool array; NumPy 2.4
  raises AttributeError for a list (it asks the list for its rank).
- **`nanquantile` and `nanpercentile` with weights of the axis's shape** answer as with those weights broadcast to
  the array's; NumPy raises IndexError there (numpy/numpy#29709).
- **The special matrices** (`hilbert`, `pascal`, `invpascal`…) are float64 where SciPy's exact ones are integers:
  each entry computed exactly, then rounded once.
- **The complex elementary functions** (`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `tanh`, `sinh`, `cosh` and the
  inverse ones, `arcsin`, `arccos`, `arctan`, `arcsinh`, `arccosh`, `arctanh`, of a complex number) are glibc's, NumPy's
  on Linux; macOS's and Windows' libraries, NumPy's there, differ among infinities and NaNs and past their last bits.
  `log2`, `log10`, `exp2` and `expm1` are NumPy's formulas, `expm1` past exp's overflow `exp(z) − 1` (NumPy's is NaN
  at `+∞ + 0i` and infinite at `710.2 + 0.1i`); `log1p` keeps a small number's digits and a zero's signs, where NumPy's
  `log(hypot(1 + re, im))` is 0 below ε, and stays finite where `|1 + z|` passes the largest double (NumPy's is
  infinite).

## What is not there yet

- **Integer dtypes.** int64 alone: NumPy's int8, int16 and int32 read as int64, its unsigned integers too but
  uint64, read as float64 (int64 does not hold it). An int64 tensor compares, selects, moves, computes, reduces and
  multiplies (`@`, `einsum`, `dot`, `tensordot`) as NumPy's integers, wrapped past 2^63, and the index functions
  answer in it. A real converted to int64 that it cannot hold (NaN, an infinity, a value out of range) raises, as
  Python's `int()`; NumPy's answer depends on the processor.
- **Bool arithmetic and the small dtypes.** `+`, `-`, `*` (and `add`, `multiply`…) refuse two bool tensors, where
  NumPy's are a logical or and a logical and; there is no float16 nor int8, NumPy's dtype for `fabs`, `arcsin`… or
  `reciprocal` of a bool, which raise here.
- **Views and assignment.** A `Tensor` is immutable: `t[i] = x` raises `TypeError`, so a view never writes through to
  its base, where a NumPy view does. A permutation of its axes (`t.T`, `transpose`…) and a slice (`t[1:3]`,
  `t[::-1, 2]`) are views, as NumPy's, except a slice of 512 elements or fewer, which is copied at once (and so keeps no
  larger tensor alive); a reshape of a view is a view where NumPy's is (its axes join or split without a copy), a
  copy otherwise, and a NumPy array passed in is a copy.
- **NumPy's file input and output, printing and datetimes.** No `load`, `save`, `loadtxt` or `genfromtxt` (a sparse array has `save_npz` and `load_npz`), no
  `set_printoptions`, no datetime functions; and none of the functions that write into an array (`put`,
  `copyto`, `fill_diagonal`, `place`…), which an immutable `Tensor` has no place for.
- **Complex ordering.** `max`, `min`, `maximum`, `minimum` and `clip` take real dtypes only; NumPy orders complex
  numbers by real, then imaginary part (`sort` does too).
- **Namespaces.** NumPy's names and `scipy.linalg`'s live at the root, with `numpy.fft`'s in `numerical.fft` and `numpy.linalg`'s in
  `numerical.linalg`, and SciPy's other modules under their own names; the root is also a Tensor's array API namespace (`__array_namespace__`), with the standard's
  keywords (`device`, `copy`, `correction`, `descending`…) beside NumPy's.
- **Domains.** No `random`, `optimize`, `stats`, `signal` or `special`: they are outside NumericAL's scope, for libraries built on it.
  Of `scipy.sparse`, `integrate`, `interpolate` and `differentiate`, {doc}`scipy` says what is there and what differs.
