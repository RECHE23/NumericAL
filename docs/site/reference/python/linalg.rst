Dense linear algebra
====================

.. currentmodule:: numerical

The names of ``numpy.linalg`` and of ``scipy.linalg``, each importable from ``numerical``.

numpy.linalg
------------

The names and signatures of NumPy 2's ``numpy.linalg``; those SciPy shares take its arguments too.

.. autofunction:: numerical.solve
.. autofunction:: numerical.determinant
.. autofunction:: numerical.det
.. autofunction:: numerical.slogdet
.. autofunction:: numerical.inverse
.. autofunction:: numerical.inv
.. autofunction:: numerical.lstsq
.. autofunction:: numerical.pinv
.. autofunction:: numerical.matrix_rank
.. autofunction:: numerical.cholesky
.. autofunction:: numerical.qr
.. autofunction:: numerical.eig
.. autofunction:: numerical.eigvals
.. autofunction:: numerical.eigh
.. autofunction:: numerical.eigvalsh
.. autofunction:: numerical.svd
.. autofunction:: numerical.svdvals
.. autofunction:: numerical.norm
.. autofunction:: numerical.vector_norm
.. autofunction:: numerical.matrix_norm
.. autofunction:: numerical.cond
.. autofunction:: numerical.matrix_power
.. autofunction:: numerical.tensorsolve
.. autofunction:: numerical.tensorinv

scipy.linalg: solvers and factors
---------------------------------

.. autofunction:: numerical.solve_triangular
.. autofunction:: numerical.solve_banded
.. autofunction:: numerical.solveh_banded
.. autofunction:: numerical.solve_toeplitz
.. autofunction:: numerical.matmul_toeplitz
.. autofunction:: numerical.solve_circulant
.. autofunction:: numerical.lu
.. autofunction:: numerical.lu_factor
.. autofunction:: numerical.lu_solve
.. autoclass:: numerical.LUFactor
   :members:

.. autofunction:: numerical.cho_factor
.. autofunction:: numerical.cho_solve
.. autoclass:: numerical.CholeskyFactor
   :members:

.. autofunction:: numerical.cholesky_banded
.. autofunction:: numerical.cho_solve_banded
.. autofunction:: numerical.ldl

scipy.linalg: decompositions
----------------------------

.. autofunction:: numerical.schur
.. autofunction:: numerical.rsf2csf
.. autofunction:: numerical.qz
.. autofunction:: numerical.ordqz
.. autofunction:: numerical.hessenberg
.. autofunction:: numerical.rq
.. autofunction:: numerical.polar
.. autofunction:: numerical.cdf2rdf
.. autofunction:: numerical.matrix_balance
.. autofunction:: numerical.eigh_tridiagonal
.. autofunction:: numerical.eigvalsh_tridiagonal
.. autofunction:: numerical.eig_banded
.. autofunction:: numerical.eigvals_banded

scipy.linalg: matrix functions
------------------------------

.. autofunction:: numerical.expm
.. autofunction:: numerical.expm_multiply
.. autofunction:: numerical.expm_frechet
.. autofunction:: numerical.expm_cond
.. autofunction:: numerical.logm
.. autofunction:: numerical.sqrtm
.. autofunction:: numerical.fractional_matrix_power
.. autofunction:: numerical.funm
.. autofunction:: numerical.cosm
.. autofunction:: numerical.sinm
.. autofunction:: numerical.tanm
.. autofunction:: numerical.coshm
.. autofunction:: numerical.sinhm
.. autofunction:: numerical.tanhm
.. autofunction:: numerical.signm

scipy.linalg: matrix equations
------------------------------

.. autofunction:: numerical.solve_sylvester
.. autofunction:: numerical.solve_continuous_lyapunov
.. autofunction:: numerical.solve_lyapunov
.. autofunction:: numerical.solve_discrete_lyapunov
.. autofunction:: numerical.solve_continuous_are
.. autofunction:: numerical.solve_discrete_are

scipy.linalg: special matrices
------------------------------

.. autofunction:: numerical.toeplitz
.. autofunction:: numerical.hankel
.. autofunction:: numerical.circulant
.. autofunction:: numerical.block_diag
.. autofunction:: numerical.hilbert
.. autofunction:: numerical.invhilbert
.. autofunction:: numerical.pascal
.. autofunction:: numerical.invpascal
.. autofunction:: numerical.hadamard
.. autofunction:: numerical.helmert
.. autofunction:: numerical.leslie
.. autofunction:: numerical.companion
.. autofunction:: numerical.fiedler
.. autofunction:: numerical.fiedler_companion
.. autofunction:: numerical.convolution_matrix
.. autofunction:: numerical.dft
.. autofunction:: numerical.khatri_rao
.. autofunction:: numerical.diagsvd

scipy.linalg: subspaces and tests
---------------------------------

.. autofunction:: numerical.null_space
.. autofunction:: numerical.orth
.. autofunction:: numerical.subspace_angles
.. autofunction:: numerical.orthogonal_procrustes
.. autofunction:: numerical.pinvh
.. autofunction:: numerical.bandwidth
.. autofunction:: numerical.issymmetric
.. autofunction:: numerical.ishermitian

numerical.linalg
----------------

``numpy.linalg``'s names, each the function of that name at the root (the same object), but for ``cross`` and
``outer``, which take ``numpy.linalg``'s operands alone (3-vectors, and vectors), and ``diagonal`` and ``trace``,
which take the last two axes where the root's take the first two.

.. module:: numerical.linalg

.. autofunction:: numerical.linalg.cross
.. autofunction:: numerical.linalg.outer
.. autofunction:: numerical.linalg.diagonal
.. autofunction:: numerical.linalg.trace
