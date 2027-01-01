"""Results of 2**32 elements or more where a size has 32 bits: refused with the library's error, as a size past memory
is elsewhere. Operands of a few hundred kilobytes ask for each, and a product of sizes that wrapped would leave a
short array to write past."""

import sys
import unittest

import numerical
import numerical.fft
import numerical.interpolate
import numerical.sparse

NARROW = sys.maxsize < 2 ** 32


@unittest.skipUnless(NARROW, "a size has 64 bits here: these results are only past memory")
class NarrowSizes(unittest.TestCase):
    # 2**16 by 2**16 wraps to no element at all; one more on each side, to 2**17 + 1 of them.
    EXTENTS = (2 ** 16, 2 ** 16 + 1)

    def refuses(self, ask):
        for n in self.EXTENTS:
            with self.subTest(n=n), self.assertRaises((numerical.error, MemoryError, ValueError)):
                ask(n)

    def test_products(self):
        ones = numerical.ones
        self.refuses(lambda n: numerical.matmul(ones((n, 1)), ones((1, n))))
        self.refuses(lambda n: numerical.matmul(ones((n, 2)), ones((2, n))))
        self.refuses(lambda n: numerical.matmul(ones((n, 1), dtype="float32"), ones((1, n), dtype="float32")))
        self.refuses(lambda n: numerical.matmul(ones((n, 1), dtype="complex128"), ones((1, n), dtype="complex128")))
        self.refuses(lambda n: numerical.matmul(ones((n, 1), dtype="int64"), ones((1, n), dtype="int64")))
        self.refuses(lambda n: numerical.matmul(ones((2, n, 1)), ones((1, n))))
        self.refuses(lambda n: numerical.dot(ones((n, 1)), ones((1, n))))
        self.refuses(lambda n: numerical.matmul(ones((1, n)).T, ones((1, n))))
        self.refuses(lambda n: numerical.matmul(ones((n, 1)), ones((n, 1)).T))
        self.refuses(lambda n: numerical.outer(ones(n), ones(n)))
        self.refuses(lambda n: numerical.kron(ones((n, 1)), ones((1, n))))
        self.refuses(lambda n: numerical.einsum("i,j->ij", ones(n), ones(n)))
        self.refuses(lambda n: numerical.einsum("ik,jk->ij", ones((n, 2)), ones((n, 2))))
        self.refuses(lambda n: numerical.tensordot(ones(n), ones(n), axes=0))

    def test_products_of_arrays_read_where_they_lie(self):
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - the CI images install NumPy
            self.skipTest("NumPy is not installed")
        for order in ("C", "F"):
            for dtype in ("float64", "float32", "complex128", "int64"):
                self.refuses(lambda n: numerical.matmul(np.ones((n, 2), dtype, order), np.ones((2, n), dtype, order)))
                self.refuses(lambda n: numerical.matmul(np.ones((2, n), dtype, order).T, np.ones((n, 2), dtype, order).T))

    def test_elements(self):
        ones = numerical.ones
        self.refuses(lambda n: ones((n, 1)) + ones((1, n)))
        self.refuses(lambda n: ones((n, 1)) < ones((1, n)))
        self.refuses(lambda n: numerical.where(ones((n, 1)) > 0, ones((1, n)), 0.0))
        self.refuses(lambda n: numerical.broadcast_to(ones(1), (n, n)).copy())
        self.refuses(lambda n: numerical.tile(ones(n), n))
        self.refuses(lambda n: numerical.repeat(ones(n), n))
        self.refuses(lambda n: numerical.take(ones((2, n)), numerical.zeros(n, dtype="int64"), axis=0))
        self.refuses(lambda n: ones((2, n))[numerical.zeros(n, dtype="int64")])
        self.refuses(lambda n: ones((n, 2))[:, numerical.zeros(n, dtype="int64")])
        self.refuses(lambda n: numerical.quantile(ones((n, 1)), numerical.full(n, 0.5), axis=1))
        self.refuses(lambda n: numerical.fft.fft(ones((n, 1)), n, axis=1))
        for make in (numerical.zeros, numerical.ones, numerical.empty):
            self.refuses(lambda n: make((n, n)))
        self.refuses(numerical.eye)
        self.refuses(numerical.identity)
        self.refuses(numerical.tri)
        self.refuses(lambda n: numerical.tril_indices(n, n))

    def test_matrices_from_a_few_lines(self):
        ones = numerical.ones
        self.refuses(lambda n: numerical.toeplitz(ones(n)))
        self.refuses(lambda n: numerical.hankel(ones(n)))
        self.refuses(lambda n: numerical.circulant(ones(n)))
        self.refuses(lambda n: numerical.block_diag(ones((n, 1)), ones((1, n))))
        self.refuses(lambda n: numerical.diag(ones(n)))
        self.refuses(lambda n: numerical.vander(ones(n), n))
        self.refuses(numerical.hilbert)

    def test_factors(self):
        ones = numerical.ones
        self.refuses(lambda n: numerical.qr(ones((n, 1)), mode="complete"))
        self.refuses(lambda n: numerical.qr(ones((n, 1)), mode="complete", pivoting=True))
        self.refuses(lambda n: numerical.svd(ones((n, 1)), full_matrices=True))
        self.refuses(lambda n: numerical.svd(ones((1, n)), full_matrices=True))
        self.refuses(lambda n: numerical.lstsq(ones((1, n)), ones((1, n))))
        self.refuses(lambda n: numerical.eigh_tridiagonal(ones(n), ones(n - 1)))

    def test_interpolants(self):
        points = numerical.full
        self.refuses(lambda n: numerical.interpolate.PPoly(numerical.ones((1, 1, n)), [0.0, 1.0])(points(n, 0.5)))
        self.refuses(lambda n: numerical.interpolate.BSpline([0.0, 1.0], numerical.ones((1, n)), 0)(points(n, 0.5)))

    def test_sparse_products(self):
        def column(n):
            return numerical.sparse.csr_array(([1.0], ([0], [0])), shape=(n, 1))
        self.refuses(lambda n: column(n) @ numerical.ones((1, n)))
        self.refuses(lambda n: numerical.sparse.csr_array((n, n)).toarray())


if __name__ == "__main__":
    unittest.main()
