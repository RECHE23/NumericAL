Sparse arrays and solvers
=========================

.. currentmodule:: numerical

The names of ``scipy.sparse`` and ``scipy.sparse.linalg``.

numerical.sparse
----------------

``scipy.sparse``'s arrays by compressed rows, by compressed columns, by positions, by blocks and by diagonals, and the functions that build them.

.. module:: numerical.sparse

.. autoclass:: numerical.sparse.csr_array
   :inherited-members:
   :members: shape, ndim, dtype, format, nnz, data, indices, indptr, tocsr, tocsc, tocoo, asformat, toarray, astype, copy, reshape, transpose, T, conj, real, imag, multiply, power, dot, maximum, minimum, sum, mean, max, min, nanmax, nanmin, argmax, argmin, diagonal, trace, nonzero, count_nonzero, eliminate_zeros, setdiag
.. autoclass:: numerical.sparse.csc_array
.. autoclass:: numerical.sparse.coo_array
   :members: row, col, has_canonical_format, sum_duplicates
.. autoclass:: numerical.sparse.bsr_array
   :members: blocksize
.. autoclass:: numerical.sparse.dia_array
   :members: offsets
.. autoclass:: numerical.sparse.lil_array
   :members: rows, data, getrow, getrowview, resize
.. autoclass:: numerical.sparse.dok_array
   :members: items, keys, values, get, setdefault, update, pop, popitem, clear, fromkeys, resize
.. autoclass:: numerical.sparse.sparray
.. autofunction:: numerical.sparse.eye_array
.. autofunction:: numerical.sparse.diags_array
.. autofunction:: numerical.sparse.random_array
.. autofunction:: numerical.sparse.block_array
.. autofunction:: numerical.sparse.block_diag
.. autofunction:: numerical.sparse.hstack
.. autofunction:: numerical.sparse.vstack
.. autofunction:: numerical.sparse.kron
.. autofunction:: numerical.sparse.kronsum
.. autofunction:: numerical.sparse.find
.. autofunction:: numerical.sparse.tril
.. autofunction:: numerical.sparse.triu
.. autofunction:: numerical.sparse.issparse
.. autofunction:: numerical.sparse.save_npz
.. autofunction:: numerical.sparse.load_npz
.. autoexception:: numerical.sparse.SparseWarning
.. autoexception:: numerical.sparse.SparseEfficiencyWarning

numerical.sparse.linalg
-----------------------

``scipy.sparse.linalg``'s linear operators and iterative solvers.

.. module:: numerical.sparse.linalg

.. autoclass:: numerical.sparse.linalg.LinearOperator
   :members: matvec, rmatvec, matmat, rmatmat, dot, rdot, adjoint, transpose, H, T
.. autofunction:: numerical.sparse.linalg.aslinearoperator
.. autofunction:: numerical.sparse.linalg.splu
.. autofunction:: numerical.sparse.linalg.spilu
.. autofunction:: numerical.sparse.linalg.factorized
.. autofunction:: numerical.sparse.linalg.spsolve
.. autofunction:: numerical.sparse.linalg.spsolve_triangular
.. autofunction:: numerical.sparse.linalg.inv
.. autofunction:: numerical.sparse.linalg.matrix_power
.. autofunction:: numerical.sparse.linalg.norm
.. autofunction:: numerical.sparse.linalg.spbandwidth
.. autofunction:: numerical.sparse.linalg.is_sptriangular
.. autoclass:: numerical.sparse.linalg.SuperLU
   :members: L, U, solve
.. autoexception:: numerical.sparse.linalg.MatrixRankWarning
.. autofunction:: numerical.sparse.linalg.eigsh
.. autofunction:: numerical.sparse.linalg.eigs
.. autofunction:: numerical.sparse.linalg.svds
.. autofunction:: numerical.sparse.linalg.expm_multiply
.. autofunction:: numerical.sparse.linalg.onenormest
.. autoexception:: numerical.sparse.linalg.ArpackError
.. autoexception:: numerical.sparse.linalg.ArpackNoConvergence
.. autofunction:: numerical.sparse.linalg.cg
.. autofunction:: numerical.sparse.linalg.bicg
.. autofunction:: numerical.sparse.linalg.bicgstab
.. autofunction:: numerical.sparse.linalg.cgs
.. autofunction:: numerical.sparse.linalg.gmres
.. autofunction:: numerical.sparse.linalg.lgmres
.. autofunction:: numerical.sparse.linalg.gcrotmk
.. autofunction:: numerical.sparse.linalg.minres
.. autofunction:: numerical.sparse.linalg.qmr
.. autofunction:: numerical.sparse.linalg.tfqmr
.. autofunction:: numerical.sparse.linalg.lsqr
.. autofunction:: numerical.sparse.linalg.lsmr
