Errors, threads and kernels
===========================

.. currentmodule:: numerical

What is raised and warned of, and how to cap the threads, choose a kernel and give memory back.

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
