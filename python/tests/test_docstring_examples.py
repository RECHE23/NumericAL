"""The examples of the docstrings run as written: every ``>>>`` line of numerical's, numerical.fft's, numerical.interpolate's,
numerical.integrate's and numerical.differentiate's documentation gives the output shown under it, so that a page rendered from them shows what a
call answers."""

import doctest
import unittest

import numerical
import numerical._sparse_expm
import numerical._ivp
import numerical._krylov
import numerical._linear_operator
import numerical._sparse
import numerical._sparse_eigen
import numerical._sparse_io
import numerical._sparse_solve
import numerical.differentiate
import numerical.fft
import numerical.interpolate
import numerical.integrate

_FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS


class DocstringExamples(unittest.TestCase):

    def test_numerical_examples_hold(self):
        failed, attempted = doctest.testmod(numerical, optionflags=_FLAGS, report=True)
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical's docstrings failed (shown above)")
        self.assertGreaterEqual(attempted, 50, "the examples were not found: too few ran to hold the documentation")

    def test_fft_examples_hold(self):
        failed, attempted = doctest.testmod(numerical.fft, optionflags=_FLAGS, report=True)
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.fft's docstrings failed")

    def test_interpolate_examples_hold(self):
        failed, attempted = doctest.testmod(numerical.interpolate, optionflags=_FLAGS, report=True)
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.interpolate's docstrings failed")
        self.assertGreaterEqual(attempted, 3, "the examples were not found")

    def test_integrate_examples_hold(self):
        failed, attempted = map(sum, zip(*(doctest.testmod(module, optionflags=_FLAGS, report=True)
                                           for module in (numerical.integrate, numerical._ivp))))
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.integrate's docstrings failed")
        self.assertGreaterEqual(attempted, 5, "the examples were not found")

    def test_sparse_linalg_examples_hold(self):
        failed, attempted = map(sum, zip(*(doctest.testmod(module, optionflags=_FLAGS, report=True)
                                           for module in (numerical._krylov, numerical._linear_operator, numerical._sparse_solve,
                                                          numerical._sparse_eigen, numerical._sparse_expm))))
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.sparse.linalg's docstrings failed")
        self.assertGreaterEqual(attempted, 30, "the examples were not found")

    def test_sparse_examples_hold(self):
        failed, attempted = map(sum, zip(*(doctest.testmod(module, optionflags=_FLAGS, report=True) for module in (numerical._sparse, numerical._sparse_io))))
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.sparse's docstrings failed")
        self.assertGreaterEqual(attempted, 30, "the examples were not found")

    def test_differentiate_examples_hold(self):
        failed, attempted = doctest.testmod(numerical.differentiate, optionflags=_FLAGS, report=True)
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.differentiate's docstrings failed")
        self.assertGreaterEqual(attempted, 5, "the examples were not found")


if __name__ == "__main__":
    unittest.main()
