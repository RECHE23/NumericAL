Tensors and shapes
==================

.. currentmodule:: numerical

The ``Tensor`` class, the functions that build one, and those that give it another shape or join it with others.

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
