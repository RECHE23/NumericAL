# How it works

NumericAL is a set of C++20 headers. The Python package is a thin extension over them, built once for every CPython from 3.11 on through
the stable ABI. There is no BLAS and no Fortran underneath: the products, the decompositions and the transforms are the headers' own.

## From a call to its answer

1. **The operand is read.** A NumPy array or another library's tensor is borrowed or copied, a list converted; a function of the linear
   algebra refuses a NaN or an infinity here.
2. **The kernel is chosen once**, at the first product: the processor is asked what it has, and one of the portable, NEON, AVX2, AVX-512 or
   AMX kernels is kept. The wheels are built for a plain x86-64 and carry the others beside.
3. **The work is cut into pieces** whose bounds depend on the shapes alone. The pool hands the pieces to the threads; which one takes which
   changes nothing in the answer. A computation too small to pay for a thread runs where it was called.
4. **The answer is a new Tensor.** Tensors never change, so a slice or a transpose can share its base's memory without risk.

## One product under everything

LU, Cholesky, QR, the reductions of the eigenproblems and of the singular values work by blocks: a narrow panel is factorised, then the rest
is updated by a matrix product. Most of their time is that product, packed into tiles for the cache as BLIS does. A faster kernel makes
them all faster.

## Why the bits hold

A floating-point sum depends on its order. Here the order is written: each element of a product takes its terms from the first to the last,
whatever the tile, the block or the thread, and a long sum is cut into the same pieces for one thread as for sixteen. The compiler is kept
from fusing a product and a sum the code does not fuse (`-ffp-contract=off`). {doc}`../guide/reproducibility` says what follows, and what does
not.

## Where to read

| Headers | What they hold |
| --- | --- |
| `tensor.hpp`, `matrix.hpp`, `vector.hpp`, `tensor_ops.hpp` | The containers, `einsum`, the element-wise functions and the reductions |
| `gemm.hpp`, `x86.hpp`, `amx.hpp`, `simd.hpp`, `parallel.hpp` | The product's kernels and the pool of threads |
| `factorizations.hpp`, `svd.hpp`, `eigen.hpp`, `generalized.hpp`, `banded.hpp`, `ldl.hpp` | The dense decompositions |
| `sparse.hpp`, `sparse_formats.hpp`, `sparse_lu.hpp` | The sparse arrays and their factorisation |
| `quadrature.hpp`, `interpolate.hpp`, `matrix_functions.hpp`, `fft.hpp` | The integrals, interpolants, matrix functions and transforms |

`python/src` binds them, and `python/numerical` gives them NumPy's and SciPy's signatures.
