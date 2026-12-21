"""The examples of the docstrings run as written: every ``>>>`` line of numerical's, numerical.fft's and
numerical.interpolate's and numerical.integrate's documentation gives the output shown under it, so that a page rendered from them shows what a
call answers."""

import doctest
import unittest

import numerical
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
        failed, attempted = doctest.testmod(numerical.integrate, optionflags=_FLAGS, report=True)
        self.assertEqual(failed, 0, f"{failed} of {attempted} examples of numerical.integrate's docstrings failed")
        self.assertGreaterEqual(attempted, 5, "the examples were not found")


if __name__ == "__main__":
    unittest.main()
