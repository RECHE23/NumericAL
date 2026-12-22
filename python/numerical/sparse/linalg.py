"""Linear operators and iterative solvers, as :mod:`scipy.sparse.linalg`: the same names, arguments, results and
refusals, on Tensors.

:class:`LinearOperator` is a matrix known by its products, :func:`aslinearoperator` one from a matrix (a Tensor, an
array-like or one of scipy.sparse's).

The solvers of ``A x = b`` take such an operator or a matrix, in SciPy's steps: :func:`cg` and :func:`minres` for a
symmetric (Hermitian) matrix, positive definite for the first; :func:`gmres`, :func:`lgmres`, :func:`gcrotmk`,
:func:`bicg`, :func:`bicgstab`, :func:`cgs`, :func:`qmr` and :func:`tfqmr` for any square one; :func:`lsqr` and
:func:`lsmr` solve least-squares problems.
"""

from numerical._krylov import bicg, bicgstab, cg, cgs, gcrotmk, gmres, lgmres, lsmr, lsqr, minres, qmr, tfqmr
from numerical._linear_operator import LinearOperator, aslinearoperator


__all__ = ["LinearOperator", "aslinearoperator", "bicg", "bicgstab", "cg", "cgs", "gcrotmk", "gmres", "lgmres", "lsmr",
           "lsqr", "minres", "qmr", "tfqmr"]
