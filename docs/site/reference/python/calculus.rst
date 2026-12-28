Interpolation, integration, differentiation
===========================================

.. currentmodule:: numerical

The names of ``scipy.interpolate``, ``scipy.integrate`` and ``scipy.differentiate``.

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
