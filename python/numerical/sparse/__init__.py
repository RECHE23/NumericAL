"""Sparse arrays, as :mod:`scipy.sparse`: :class:`csr_array`, :class:`csc_array`, :class:`coo_array`, :class:`bsr_array`,
:class:`dia_array`, :class:`lil_array` and :class:`dok_array`, the functions that build them, and :mod:`numerical.sparse.linalg`, the linear
operators and the solvers of ``scipy.sparse.linalg``.

The names, arguments, answers and refusals are SciPy's, on Tensors; the indices are int64. The products are shared among the
threads, by rows, and take the same bits on any number of them. Elements are assigned, ``a[i, j] = x``, in a
``lil_array`` or a ``dok_array`` alone, to be converted once filled. scipy.sparse's arrays and matrices are taken wherever a sparse
array is.
"""

from numerical._sparse import (SparseEfficiencyWarning, SparseWarning, block_array, block_diag, bsr_array, coo_array, csc_array,
                               csr_array, dia_array, diags_array, dok_array, eye_array, find, hstack, issparse, kron, kronsum, lil_array,
                               random_array, sparray, tril, triu, vstack)
from numerical._sparse_io import load_npz, save_npz
from numerical.sparse import linalg


__all__ = ["SparseEfficiencyWarning", "SparseWarning", "block_array", "block_diag", "bsr_array", "coo_array",
           "csc_array", "csr_array", "dia_array", "diags_array", "dok_array", "eye_array", "find", "hstack", "issparse", "kron",
           "kronsum", "lil_array", "linalg", "load_npz", "random_array", "save_npz", "sparray", "tril", "triu", "vstack"]
