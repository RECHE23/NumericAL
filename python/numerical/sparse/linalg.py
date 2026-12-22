"""Linear operators and iterative solvers, as :mod:`scipy.sparse.linalg`: the same names, arguments, results and
refusals, on Tensors.

:class:`LinearOperator` is a matrix known by its products, :func:`aslinearoperator` one from a matrix (a Tensor, an
array-like or one of scipy.sparse's).

The solvers of ``A x = b`` take such an operator or a matrix, in SciPy's steps: :func:`cg` and :func:`minres` for a
symmetric (Hermitian) matrix, positive definite for the first; :func:`gmres`, :func:`lgmres`, :func:`gcrotmk`,
:func:`bicg`, :func:`bicgstab`, :func:`cgs`, :func:`qmr` and :func:`tfqmr` for any square one; :func:`lsqr` and
:func:`lsmr` solve least-squares problems.

:func:`splu` factorises a sparse matrix, :func:`spilu` incompletely, for a preconditioner, :func:`spsolve` solves a system with one, :func:`spsolve_triangular` a triangular one;
:func:`eigsh` and :func:`svds` find some eigenvalues of a symmetric matrix and some singular values of any;
:func:`norm`, :func:`inv`, :func:`matrix_power`, :func:`spbandwidth` and :func:`is_sptriangular` are of sparse arrays too.
"""

from numerical._krylov import bicg, bicgstab, cg, cgs, gcrotmk, gmres, lgmres, lsmr, lsqr, minres, qmr, tfqmr
from numerical._linear_operator import LinearOperator, aslinearoperator
from numerical._sparse_eigen import ArpackError, ArpackNoConvergence, eigsh, svds
from numerical._sparse_solve import (MatrixRankWarning, SuperLU, factorized, inv, is_sptriangular, matrix_power, norm, spbandwidth, spilu,
                                     splu, spsolve, spsolve_triangular)


__all__ = ["ArpackError", "ArpackNoConvergence", "LinearOperator", "MatrixRankWarning", "SuperLU", "aslinearoperator",
           "bicg", "bicgstab", "cg", "cgs", "eigsh", "factorized", "gcrotmk", "gmres", "inv", "is_sptriangular",
           "lgmres", "lsmr", "lsqr", "matrix_power", "minres", "norm", "qmr", "spbandwidth", "spilu", "splu", "spsolve",
           "spsolve_triangular", "svds", "tfqmr"]
