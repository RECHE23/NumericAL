# Reproducibility and threads

## What is guaranteed

- **The same bits on any number of threads.** Every sum runs in one written order, whether one thread or all of them
  compute it; the pool only schedules the pieces.
- **The same bits on every x86-64 processor with AVX2 or AVX-512**, for one build: the AVX2 and AVX-512 kernels sum
  each block of lanes by one written tree (41 functions checked byte for byte, from `matmul` and `solve` to `eigh`,
  `svd`, `eig`, `qz` and `logm`).
- **The same bits everywhere, in the reproducible mode**: on arm64 and x86-64, under Linux, macOS and Windows, whatever the
  compiler ([below](#the-reproducible-mode)).
- **Not guaranteed outside that mode:** the same bits between kernels (the portable one, NEON, AVX, the AMX coprocessor), between
  processor families, or between two compilers' builds; they differ in the last bits. NumericAL builds with
  `-ffp-contract=off`, so that neither compiler fuses a multiply-add the code does not write.

## The reproducible mode

`numerical.set_reproducible(True)`, or `NUMERICAL_REPRODUCIBLE=1` read at import (C++: `numerical::set_reproducible`), makes the same
operands give the same bits on every processor, operating system and compiler:

```python
>>> import numerical
>>> before = numerical.set_reproducible(True)
>>> numerical.log(numerical.asarray([2.0, 10.0])).tolist()
[0.6931471805599453, 2.302585092994046]
>>> before = numerical.set_reproducible(before)

```

It is off at first, and holds for the whole process. On:

- products and decompositions round as the `"portable"` kernel does, whatever `limit_gemm_path` allows, with one block size on every
  processor (on AVX2, the products in registers twice as wide, the same bits);
- `log`, `sin`, `power` and the other elementary functions are NumericAL's own, by tables and IEEE 754's operations, where the C library's
  are each system's. Of millions of points drawn, none was further than the double next to the correctly rounded one;
- nothing is rounded as the NumPy, the SciPy or the C library beside the process rounds it: NumPy's bits are then not always given.

Some 900 answers (elementary functions, reductions, linear algebra, FFT, sparse solvers, integrals, initial value problems, splines) are recorded
in `python/tests/reproducible.json`, and every system CI runs must give them, on one thread and several.

**What it costs**, as the time over the usual mode's (the Core i7 on one core):

| | M1 Pro | Core i7-9700T |
| --- | ---: | ---: |
| `matmul`, order 1000 | 4.4 | 1.8 |
| `solve`, order 1000 | 2.3 | 1.7 |
| `eigh`, order 1000 | 1.5 | 1.5 |
| `exp`, `tanh`, `sum` | 1.0 | 1.0 |
| `log` | 1.4 | 0.8 |
| `log2`, `log10` | 1.5 to 1.7 | 0.5 to 1.0 |
| `sin` | 1.3 | 1.3 |
| `tan`, `power`, `hypot` | 1.5 to 2.3 | 0.7 to 2.0 |
| `arcsin`, `arcsinh` | 1.3 to 1.5 | 0.7 to 1.4 |
| `cbrt` | 1.3 | 0.8 |

**What it leaves out:** the order `partition` and `argpartition` leave on either side of the chosen places, which is the C++ library's
(the chosen places' elements are the same); what your own functions compute, those given to `quad` or `solve_ivp` among them (`math.sin` is the C library's:
use `numerical.sin`); NumPy's and SciPy's own calls; `numerical_blas`; the bits of a NaN; another version of NumericAL, whose bits may
change with a month's first release. C++ headers must be compiled with `-ffp-contract=off`, without `-ffast-math`.

## Threads and kernels

The kernels share a pool of threads, started the first time a kernel's work pays for more than one: one per
physical core the process may run on, where the system tells them (Linux, macOS; elsewhere one per hardware
thread), since two threads on one core's hyperthreads share its multiply-add units.
`numerical.set_num_threads(n)` (C++: `numerical::set_max_threads`), or `NUMERICAL_NUM_THREADS` read at import,
caps the threads a kernel uses, the caller's included, as `OMP_NUM_THREADS` caps BLAS; at 1 no thread is
started. A process forked while the pool exists runs its kernels alone. Each library that embeds NumericAL's
headers has a pool and a cap of its own.

`float64` and `complex128` matrix products, and the decompositions through them, run on a kernel chosen at run time, which
`numerical.gemm_path()` (C++: `gemm_path_in_use`) reports:

- `"portable"` — the compiler's own vectors, on any processor;
- `"neon"` — on arm64, its vectors with each multiply-add fused, whatever the compiler would contract (`float32`
  products too, there and on the AMX path, whose coprocessor takes `float64` alone);
- `"avx2"`, `"avx512"` — on x86-64, where `cpuid` reports the instructions and the system saves their registers
  (the wheels are built for the baseline x86-64 and carry these tiles beside it);
- `"amx"` — on Apple M1 to M4, the matrix coprocessor Apple's Accelerate uses, which Apple does not document; a
  product of few rows or columns, which it would compute as whole tiles of 32 × 16, runs on the NEON tile.
  It is used only on a known chip family, outside a virtual machine, and once a product computed on it equals
  `std::fma` in order to the bit; `NUMERICAL_AMX=0`, read by the Python package at import, keeps it off (its
  self-test included). C++ reads no environment: `limit_gemm_path` below `amx` before the first product does the
  same, and compiling with `NUMERICAL_NO_AMX` removes it.

Each thread keeps the workspaces its kernels last needed, and freed blocks of a few megabytes are kept for the next
buffer that fits one, so a repeated call faults no fresh page in. `numerical.release_memory()` (C++:
`release_memory`) gives that memory back, as oneMKL's `mkl_free_buffers`: the calling thread's workspaces, each pool
worker's (emptied on its own thread between two runs), the kept blocks, then the allocator's free pages (a session of
order 1500 on one thread: 148 MB kept, 2 MB after it). `OMP_NUM_THREADS` caps the pool where `NUMERICAL_NUM_THREADS`
is unset, and threadpoolctl's `threadpool_limits` caps it as a BLAS library.

`numerical.limit_gemm_path(name)` (C++: `limit_gemm_path`), or `NUMERICAL_GEMM` at import, caps the kernel at
`name` or a more portable one. Every element of a product is summed in ascending order of the depth on any
number of threads, so a result is the same, to the bit, whatever the thread count. The AVX2 and AVX-512 kernels
also sum in one order (the dot products, the symmetric and Hermitian rows and the products' tiles alike, each block
of lanes by one written tree), so one binary, built by one compiler, gives the same bits on every x86-64 processor
with AVX2, whether it has AVX-512 or not, on any number of threads (41 functions checked byte for byte, from
`matmul` and `solve` to `eigh`, `svd`, `eig`, `qz` and `logm`); two compilers' builds, and the portable kernel, may
differ in the last bits.
The same cap rounds the FFT: its butterflies fuse their products and sums past the portable kernel and round them
apart on it, so `limit_gemm_path("portable")` changes a transform's last bits as it changes a product's.
Across other kernels a result differs in the last bits, since the NEON, AVX and AMX kernels fuse each multiply-add
and the portable one fuses none (`-ffp-contract=off`: `c + a·b` rounds twice under either compiler). Past the
portable kernel, a complex product runs as one real product of twice the order, `[Re A | −Im A]`
times `[[Re B, Im B], [Im B, −Re B]]` (by blocks), on that kernel and its threads: each element then sums the
products of A's real parts, then those of its imaginary parts, where the portable kernel sums whole complex
products in order.

## Compiler settings

The headers want `-ffp-contract=off` (the wheels, the sdist and the CMake target set it), so that no multiply-add is
fused that the code does not write (`std::fma`). GCC's default, `fast`, fuses across statements as its passes find
them, so a loop's vectorised and scalar versions, one or the other chosen at run time by the operands' addresses, can
round an element differently and the same operands give other last bits from one call to the next. Under `on`, Clang's
default, a multiply-add within one expression is fused where the function is built for FMA, as GCC 14 does and
GCC 13 does not, and on arm64 Clang rounds a sum of products otherwise when it vectorises the loop than when it does
not, as the callers' inlining decides.

