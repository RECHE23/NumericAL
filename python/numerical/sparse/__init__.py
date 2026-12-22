"""Sparse arrays, as :mod:`scipy.sparse`: :class:`csr_array`, :class:`csc_array` and :class:`coo_array`, the functions that
build them, and :mod:`numerical.sparse.linalg`, the linear operators and the iterative solvers of ``scipy.sparse.linalg``.

The names, arguments, answers and refusals are SciPy's, on Tensors; the indices are int64. The products are shared among the
threads, by rows, and take the same bits on any number of them. An array's elements are not assigned one by one, and the
formats meant for it (``lil_array``, ``dok_array``) are not here, nor ``bsr_array`` and ``dia_array``. scipy.sparse's arrays and
matrices are taken wherever a sparse array is.
"""

from numerical._sparse import (SparseEfficiencyWarning, SparseWarning, block_array, block_diag, coo_array, csc_array, csr_array,
                               diags_array, eye_array, find, hstack, issparse, kron, kronsum, sparray, tril, triu, vstack)
from numerical.sparse import linalg


__all__ = ["SparseEfficiencyWarning", "SparseWarning", "block_array", "block_diag", "coo_array", "csc_array", "csr_array",
           "diags_array", "eye_array", "find", "hstack", "issparse", "kron", "kronsum", "linalg", "sparray", "tril", "triu", "vstack"]
