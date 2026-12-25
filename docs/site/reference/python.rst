Python
======

.. module:: numerical

Everything is importable from ``numerical``; the FFT lives in ``numerical.fft``, ``numpy.linalg``'s names in
``numerical.linalg`` too, ``scipy.interpolate``'s piecewise polynomials, cubic interpolants and B-splines in
``numerical.interpolate``, ``scipy.integrate``'s ``quad``, ``solve_ivp`` and rules over samples in ``numerical.integrate``,
``scipy.differentiate``'s functions in ``numerical.differentiate``, and ``scipy.sparse``'s arrays and solvers in ``numerical.sparse``.

Tensors
-------

.. autoclass:: numerical.Tensor
   :members:

.. autoclass:: numerical.DType
   :members: name, kind, itemsize

.. autofunction:: numerical.asarray
.. autofunction:: numerical.array
.. autofunction:: numerical.asanyarray
.. autofunction:: numerical.ascontiguousarray
.. autofunction:: numerical.from_dlpack
.. autofunction:: numerical.fromfunction
.. autofunction:: numerical.fromiter
.. autofunction:: numerical.zeros
.. autofunction:: numerical.empty
.. autofunction:: numerical.ones
.. autofunction:: numerical.full
.. autofunction:: numerical.eye
.. autofunction:: numerical.tri
.. autofunction:: numerical.diagflat
.. autofunction:: numerical.meshgrid
.. autofunction:: numerical.arange
.. autofunction:: numerical.linspace
.. autofunction:: numerical.logspace
.. autofunction:: numerical.geomspace
.. autofunction:: numerical.identity
.. autofunction:: numerical.vander
.. autofunction:: numerical.zeros_like
.. autofunction:: numerical.ones_like
.. autofunction:: numerical.empty_like
.. autofunction:: numerical.full_like
.. autofunction:: numerical.copy
.. autofunction:: numerical.astype
.. autofunction:: numerical.isdtype
.. autofunction:: numerical.result_type
.. autofunction:: numerical.can_cast
.. autofunction:: numerical.promote_types
.. autofunction:: numerical.common_type
.. autofunction:: numerical.asarray_chkfinite
.. autofunction:: numerical.iterable
.. autofunction:: numerical.__array_namespace_info__
.. autoclass:: numerical.finfo
.. autoclass:: numerical.iinfo
.. autodata:: numerical.pi
.. autodata:: numerical.e
.. autodata:: numerical.euler_gamma
.. autodata:: numerical.inf
.. autodata:: numerical.nan
.. autodata:: numerical.newaxis

Shapes and joins
----------------

.. autofunction:: numerical.reshape
.. autofunction:: numerical.ravel
.. autofunction:: numerical.transpose
.. autofunction:: numerical.permute_dims
.. autofunction:: numerical.matrix_transpose
.. autofunction:: numerical.squeeze
.. autofunction:: numerical.expand_dims
.. autofunction:: numerical.atleast_1d
.. autofunction:: numerical.atleast_2d
.. autofunction:: numerical.atleast_3d
.. autofunction:: numerical.shape
.. autofunction:: numerical.ndim
.. autofunction:: numerical.size
.. autofunction:: numerical.flip
.. autofunction:: numerical.flipud
.. autofunction:: numerical.fliplr
.. autofunction:: numerical.swapaxes
.. autofunction:: numerical.moveaxis
.. autofunction:: numerical.concatenate
.. autofunction:: numerical.concat
.. autofunction:: numerical.stack
.. autofunction:: numerical.vstack
.. autofunction:: numerical.hstack
.. autofunction:: numerical.column_stack
.. autofunction:: numerical.dstack
.. autofunction:: numerical.block
.. autofunction:: numerical.pad
.. autofunction:: numerical.trim_zeros
.. autofunction:: numerical.append
.. autofunction:: numerical.insert
.. autofunction:: numerical.delete
.. autofunction:: numerical.split
.. autofunction:: numerical.array_split
.. autofunction:: numerical.hsplit
.. autofunction:: numerical.vsplit
.. autofunction:: numerical.dsplit
.. autofunction:: numerical.unstack
.. autofunction:: numerical.tile
.. autofunction:: numerical.repeat
.. autofunction:: numerical.roll
.. autofunction:: numerical.rot90
.. autofunction:: numerical.take
.. autofunction:: numerical.take_along_axis
.. autofunction:: numerical.compress
.. autofunction:: numerical.extract
.. autofunction:: numerical.choose
.. autofunction:: numerical.rollaxis
.. autofunction:: numerical.resize
.. autofunction:: numerical.apply_along_axis
.. autofunction:: numerical.apply_over_axes
.. autofunction:: numerical.piecewise
.. autofunction:: numerical.broadcast_to
.. autofunction:: numerical.broadcast_arrays
.. autofunction:: numerical.broadcast_shapes
.. autofunction:: numerical.tril
.. autofunction:: numerical.triu
.. autofunction:: numerical.diag
.. autofunction:: numerical.diagonal

Element-wise arithmetic
-----------------------

.. autofunction:: numerical.abs
.. autofunction:: numerical.absolute
.. autofunction:: numerical.negative
.. autofunction:: numerical.positive
.. autofunction:: numerical.square
.. autofunction:: numerical.add
.. autofunction:: numerical.subtract
.. autofunction:: numerical.multiply
.. autofunction:: numerical.reciprocal
.. autofunction:: numerical.fabs
.. autofunction:: numerical.divide
.. autofunction:: numerical.true_divide
.. autofunction:: numerical.floor_divide
.. autofunction:: numerical.remainder
.. autofunction:: numerical.mod
.. autofunction:: numerical.divmod
.. autofunction:: numerical.power
.. autofunction:: numerical.maximum
.. autofunction:: numerical.minimum
.. autofunction:: numerical.fmax
.. autofunction:: numerical.fmin
.. autofunction:: numerical.fmod
.. autofunction:: numerical.float_power
.. autofunction:: numerical.copysign
.. autofunction:: numerical.bitwise_and
.. autofunction:: numerical.bitwise_or
.. autofunction:: numerical.bitwise_xor
.. autofunction:: numerical.left_shift
.. autofunction:: numerical.right_shift
.. autofunction:: numerical.bitwise_left_shift
.. autofunction:: numerical.bitwise_right_shift
.. autofunction:: numerical.gcd
.. autofunction:: numerical.lcm
.. autofunction:: numerical.invert
.. autofunction:: numerical.bitwise_not
.. autofunction:: numerical.bitwise_invert
.. autofunction:: numerical.bitwise_count
.. autofunction:: numerical.nextafter
.. autofunction:: numerical.clip
.. autofunction:: numerical.real
.. autofunction:: numerical.imag
.. autofunction:: numerical.conj
.. autofunction:: numerical.conjugate
.. autofunction:: numerical.angle
.. autofunction:: numerical.sign
.. autofunction:: numerical.round
.. autofunction:: numerical.around
.. autofunction:: numerical.floor
.. autofunction:: numerical.ceil
.. autofunction:: numerical.trunc
.. autofunction:: numerical.rint

Element-wise functions
----------------------

.. autofunction:: numerical.exp
.. autofunction:: numerical.log
.. autofunction:: numerical.sqrt
.. autofunction:: numerical.sin
.. autofunction:: numerical.cos
.. autofunction:: numerical.tan
.. autofunction:: numerical.tanh
.. autofunction:: numerical.arcsin
.. autofunction:: numerical.arccos
.. autofunction:: numerical.arctan
.. autofunction:: numerical.sinh
.. autofunction:: numerical.cosh
.. autofunction:: numerical.arcsinh
.. autofunction:: numerical.arccosh
.. autofunction:: numerical.arctanh
.. autofunction:: numerical.acos
.. autofunction:: numerical.asin
.. autofunction:: numerical.atan
.. autofunction:: numerical.acosh
.. autofunction:: numerical.asinh
.. autofunction:: numerical.atanh
.. autofunction:: numerical.pow
.. autofunction:: numerical.log2
.. autofunction:: numerical.log10
.. autofunction:: numerical.log1p
.. autofunction:: numerical.expm1
.. autofunction:: numerical.exp2
.. autofunction:: numerical.ldexp
.. autofunction:: numerical.frexp
.. autofunction:: numerical.modf
.. autofunction:: numerical.spacing
.. autofunction:: numerical.fix
.. autofunction:: numerical.sinc
.. autofunction:: numerical.real_if_close
.. autofunction:: numerical.cbrt
.. autofunction:: numerical.deg2rad
.. autofunction:: numerical.rad2deg
.. autofunction:: numerical.radians
.. autofunction:: numerical.degrees
.. autofunction:: numerical.hypot
.. autofunction:: numerical.arctan2
.. autofunction:: numerical.atan2
.. autofunction:: numerical.logaddexp
.. autofunction:: numerical.logaddexp2
.. autofunction:: numerical.heaviside
.. autofunction:: numerical.unwrap
.. autofunction:: numerical.nan_to_num

Comparisons and logic
---------------------

.. autofunction:: numerical.equal
.. autofunction:: numerical.not_equal
.. autofunction:: numerical.less
.. autofunction:: numerical.less_equal
.. autofunction:: numerical.greater
.. autofunction:: numerical.greater_equal
.. autofunction:: numerical.logical_and
.. autofunction:: numerical.logical_or
.. autofunction:: numerical.logical_xor
.. autofunction:: numerical.logical_not
.. autofunction:: numerical.isnan
.. autofunction:: numerical.isinf
.. autofunction:: numerical.isfinite
.. autofunction:: numerical.isposinf
.. autofunction:: numerical.isneginf
.. autofunction:: numerical.signbit
.. autofunction:: numerical.iscomplex
.. autofunction:: numerical.isreal
.. autofunction:: numerical.iscomplexobj
.. autofunction:: numerical.isrealobj
.. autofunction:: numerical.isscalar
.. autofunction:: numerical.binary_repr
.. autofunction:: numerical.base_repr
.. autofunction:: numerical.isclose
.. autofunction:: numerical.allclose
.. autofunction:: numerical.array_equal
.. autofunction:: numerical.array_equiv
.. autofunction:: numerical.where
.. autofunction:: numerical.select
.. autofunction:: numerical.any
.. autofunction:: numerical.all

Reductions, scans and sorting
-----------------------------

.. autofunction:: numerical.sum
.. autofunction:: numerical.mean
.. autofunction:: numerical.max
.. autofunction:: numerical.min
.. autofunction:: numerical.amax
.. autofunction:: numerical.amin
.. autofunction:: numerical.prod
.. autofunction:: numerical.cumsum
.. autofunction:: numerical.cumprod
.. autofunction:: numerical.cumulative_sum
.. autofunction:: numerical.cumulative_prod
.. autofunction:: numerical.ediff1d
.. autofunction:: numerical.ptp
.. autofunction:: numerical.var
.. autofunction:: numerical.std
.. autofunction:: numerical.nansum
.. autofunction:: numerical.nanprod
.. autofunction:: numerical.nancumsum
.. autofunction:: numerical.nancumprod
.. autofunction:: numerical.nanmax
.. autofunction:: numerical.nanmin
.. autofunction:: numerical.nanargmax
.. autofunction:: numerical.nanargmin
.. autofunction:: numerical.nanmean
.. autofunction:: numerical.nanvar
.. autofunction:: numerical.nanstd
.. autofunction:: numerical.median
.. autofunction:: numerical.nanmedian
.. autofunction:: numerical.quantile
.. autofunction:: numerical.percentile
.. autofunction:: numerical.nanquantile
.. autofunction:: numerical.nanpercentile
.. autofunction:: numerical.average
.. autofunction:: numerical.cov
.. autofunction:: numerical.corrcoef
.. autofunction:: numerical.sort
.. autofunction:: numerical.unique
.. autofunction:: numerical.unique_values
.. autofunction:: numerical.unique_counts
.. autofunction:: numerical.unique_inverse
.. autofunction:: numerical.unique_all
.. autofunction:: numerical.intersect1d
.. autofunction:: numerical.union1d
.. autofunction:: numerical.setdiff1d
.. autofunction:: numerical.setxor1d
.. autofunction:: numerical.isin
.. autofunction:: numerical.digitize
.. autofunction:: numerical.bincount
.. autofunction:: numerical.histogram
.. autofunction:: numerical.histogram_bin_edges
.. autofunction:: numerical.histogram2d
.. autofunction:: numerical.histogramdd
.. autofunction:: numerical.diff
.. autofunction:: numerical.gradient
.. autofunction:: numerical.trapezoid
.. autofunction:: numerical.correlate
.. autofunction:: numerical.convolve
.. autofunction:: numerical.interp
.. autofunction:: numerical.polyval
.. autofunction:: numerical.polyfit
.. autofunction:: numerical.polyder
.. autofunction:: numerical.polyint
.. autofunction:: numerical.polyadd
.. autofunction:: numerical.polysub
.. autofunction:: numerical.polymul
.. autofunction:: numerical.polydiv
.. autofunction:: numerical.roots
.. autofunction:: numerical.poly
.. autofunction:: numerical.hamming
.. autofunction:: numerical.hanning
.. autofunction:: numerical.blackman
.. autofunction:: numerical.bartlett
.. autofunction:: numerical.kaiser
.. autofunction:: numerical.i0
.. autofunction:: numerical.argmax
.. autofunction:: numerical.argmin
.. autofunction:: numerical.argsort
.. autofunction:: numerical.lexsort
.. autofunction:: numerical.partition
.. autofunction:: numerical.argpartition
.. autofunction:: numerical.sort_complex
.. autofunction:: numerical.nonzero
.. autofunction:: numerical.tril_indices
.. autofunction:: numerical.triu_indices
.. autofunction:: numerical.tril_indices_from
.. autofunction:: numerical.triu_indices_from
.. autofunction:: numerical.diag_indices
.. autofunction:: numerical.diag_indices_from
.. autofunction:: numerical.mask_indices
.. autoclass:: numerical.ndindex
.. autoclass:: numerical.ndenumerate
.. autodata:: numerical.mgrid
.. autodata:: numerical.ogrid
.. autofunction:: numerical.indices
.. autofunction:: numerical.ix_
.. autofunction:: numerical.ravel_multi_index
.. autofunction:: numerical.unravel_index
.. autofunction:: numerical.flatnonzero
.. autofunction:: numerical.argwhere
.. autofunction:: numerical.count_nonzero
.. autofunction:: numerical.searchsorted
.. autofunction:: numerical.trace

Products
--------

.. autofunction:: numerical.matmul
.. autofunction:: numerical.matvec
.. autofunction:: numerical.vecmat
.. autofunction:: numerical.dot
.. autofunction:: numerical.inner
.. autofunction:: numerical.vdot
.. autofunction:: numerical.outer
.. autofunction:: numerical.vecdot
.. autofunction:: numerical.tensordot
.. autofunction:: numerical.einsum
.. autofunction:: numerical.multi_dot
.. autofunction:: numerical.cross
.. autofunction:: numerical.kron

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

Errors and warnings
-------------------

.. autoexception:: numerical.error

.. autoexception:: numerical.LinAlgError

.. autoexception:: numerical.AxisError

.. autoexception:: numerical.LinAlgWarning

.. autoexception:: numerical.LogmRankWarning

.. autoexception:: numerical.LogmExactlySingularWarning

.. autoexception:: numerical.LogmNearlySingularWarning


Threads, kernels and memory
---------------------------

.. autofunction:: numerical.set_num_threads
.. autofunction:: numerical.get_num_threads
.. autofunction:: numerical.gemm_path
.. autofunction:: numerical.limit_gemm_path
.. autofunction:: numerical.set_reproducible
.. autofunction:: numerical.reproducible
.. autofunction:: numerical.release_memory
.. autofunction:: numerical.get_include
.. autofunction:: numerical.get_config
.. autofunction:: numerical.blas_library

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

numerical.fft
-------------

``numpy.fft``'s names, and ``scipy.fft``'s discrete cosine and sine transforms.

.. module:: numerical.fft

.. autofunction:: numerical.fft.fft
.. autofunction:: numerical.fft.ifft
.. autofunction:: numerical.fft.fft2
.. autofunction:: numerical.fft.ifft2
.. autofunction:: numerical.fft.fftn
.. autofunction:: numerical.fft.ifftn
.. autofunction:: numerical.fft.rfft
.. autofunction:: numerical.fft.irfft
.. autofunction:: numerical.fft.rfft2
.. autofunction:: numerical.fft.irfft2
.. autofunction:: numerical.fft.rfftn
.. autofunction:: numerical.fft.irfftn
.. autofunction:: numerical.fft.hfft
.. autofunction:: numerical.fft.ihfft
.. autofunction:: numerical.fft.fftfreq
.. autofunction:: numerical.fft.rfftfreq
.. autofunction:: numerical.fft.fftshift
.. autofunction:: numerical.fft.ifftshift
.. autofunction:: numerical.fft.dct
.. autofunction:: numerical.fft.idct
.. autofunction:: numerical.fft.dctn
.. autofunction:: numerical.fft.idctn
.. autofunction:: numerical.fft.dst
.. autofunction:: numerical.fft.idst
.. autofunction:: numerical.fft.dstn
.. autofunction:: numerical.fft.idstn
.. autofunction:: numerical.fft.next_fast_len

numerical.interpolate
---------------------

``scipy.interpolate``'s piecewise polynomials and the cubic interpolants built on them, to SciPy's bits, and its splines in the
B-spline basis.

.. module:: numerical.interpolate

.. autoclass:: numerical.interpolate.PPoly
   :members: __call__, derivative, antiderivative, integrate, construct_fast, from_spline
.. autoclass:: numerical.interpolate.CubicHermiteSpline
.. autoclass:: numerical.interpolate.CubicSpline
.. autoclass:: numerical.interpolate.PchipInterpolator
.. autofunction:: numerical.interpolate.pchip_interpolate
.. autoclass:: numerical.interpolate.Akima1DInterpolator
.. autoclass:: numerical.interpolate.BSpline
   :members: __call__, derivative, antiderivative, integrate, insert_knot, design_matrix, basis_element, from_power_basis, construct_fast, tck
.. autofunction:: numerical.interpolate.make_interp_spline
.. autofunction:: numerical.interpolate.make_lsq_spline
.. autofunction:: numerical.interpolate.make_smoothing_spline

numerical.integrate
-------------------

``scipy.integrate``'s adaptive quadrature (QUADPACK) and rules over sampled functions, in SciPy's steps and so to its
bits.

.. module:: numerical.integrate

.. autofunction:: numerical.integrate.quad
.. autofunction:: numerical.integrate.dblquad
.. autofunction:: numerical.integrate.tplquad
.. autofunction:: numerical.integrate.nquad
.. autoclass:: numerical.integrate.IntegrationWarning
.. autofunction:: numerical.integrate.trapezoid
.. autofunction:: numerical.integrate.cumulative_trapezoid
.. autofunction:: numerical.integrate.simpson
.. autofunction:: numerical.integrate.cumulative_simpson
.. autofunction:: numerical.integrate.romb

Initial value problems, as ``scipy.integrate``'s:

.. autofunction:: numerical.integrate.solve_ivp
.. autoclass:: numerical.integrate.RK23
.. autoclass:: numerical.integrate.RK45
.. autoclass:: numerical.integrate.DOP853
.. autoclass:: numerical.integrate.Radau
.. autoclass:: numerical.integrate.BDF
.. autoclass:: numerical.integrate.LSODA
.. autoclass:: numerical.integrate.OdeSolver
   :members: step, dense_output, fun, step_size
.. autoclass:: numerical.integrate.DenseOutput
.. autoclass:: numerical.integrate.OdeSolution

numerical.differentiate
-----------------------

``scipy.differentiate``'s derivatives of a function by finite differences.

.. module:: numerical.differentiate

.. autofunction:: numerical.differentiate.derivative
.. autofunction:: numerical.differentiate.jacobian
.. autofunction:: numerical.differentiate.hessian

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
