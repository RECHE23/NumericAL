# Guides

New to the library? {doc}`../getting-started` installs it and solves a first system. These pages go further, each on one subject.

## Coming from another library

| If you use | Read |
| --- | --- |
| NumPy | {doc}`from-numpy`: change the import, and what to look at in your code |
| SciPy | {doc}`scipy`: the sparse arrays, solvers, integrals and interpolants, module by module |
| Eigen, or LAPACK from C++ | {doc}`cpp`: the classes, and the algorithm behind each |
| A program linked against BLAS | {doc}`blas`: preload the library without recompiling |

{doc}`differences` lists every default, refusal and dtype that is not NumPy's or SciPy's.

## Working with it

| Subject | Page |
| --- | --- |
| Tensors, views, dtypes, and passing to NumPy, PyTorch and JAX | {doc}`tensors` |
| Systems, decompositions, matrix functions | {doc}`linalg` |
| The same bits on any number of threads, and the choice of a kernel | {doc}`reproducibility` |
| The error bound each function is held to | {doc}`accuracy` |

```{toctree}
:hidden:
:maxdepth: 1

Coming from NumPy <from-numpy>
SciPy's modules <scipy>
Differences from NumPy and SciPy <differences>
Tensors and dtypes <tensors>
Linear algebra <linalg>
Reproducibility and threads <reproducibility>
Accuracy <accuracy>
BLAS and LAPACK <blas>
The C++ library <cpp>
```
