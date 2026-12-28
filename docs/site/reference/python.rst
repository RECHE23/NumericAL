Python
======

.. module:: numerical

Every public function and class of the package, by what it does. Those of NumPy and of ``scipy.linalg`` are importable from
``numerical`` itself; the others are in a module named as SciPy's or NumPy's: ``numerical.linalg``, ``numerical.fft``,
``numerical.sparse``, ``numerical.interpolate``, ``numerical.integrate`` and ``numerical.differentiate``.

.. list-table::
   :widths: 34 66

   * - :doc:`Tensors and shapes <python/tensors>`
     - The ``Tensor`` class, the functions that build one, and those that give it another shape or join it with others.
   * - :doc:`Element by element <python/elementwise>`
     - Arithmetic, elementary functions, comparisons and logic, broadcast as NumPy's.
   * - :doc:`Reductions and products <python/reductions>`
     - Sums, extremes, sorts and statistics along the axes; matrix products and ``einsum``.
   * - :doc:`Dense linear algebra <python/linalg>`
     - The names of ``numpy.linalg`` and of ``scipy.linalg``, each importable from ``numerical``.
   * - :doc:`Fourier transforms <python/fft>`
     - The names of ``numpy.fft``, and the cosine and sine transforms of ``scipy.fft``.
   * - :doc:`Sparse arrays and solvers <python/sparse>`
     - The names of ``scipy.sparse`` and ``scipy.sparse.linalg``.
   * - :doc:`Interpolation, integration, differentiation <python/calculus>`
     - The names of ``scipy.interpolate``, ``scipy.integrate`` and ``scipy.differentiate``.
   * - :doc:`Errors, threads and kernels <python/runtime>`
     - What is raised and warned of, and how to cap the threads, choose a kernel and give memory back.

.. toctree::
   :hidden:

   python/tensors
   python/elementwise
   python/reductions
   python/linalg
   python/fft
   python/sparse
   python/calculus
   python/runtime
