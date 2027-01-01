"""numerical.fft against numpy.fft: the same names, arguments, shapes, dtypes and errors, the values within a few units
in the last place of NumPy's (both are within a few of the exact transform; their bits differ), the frequencies and
shifts to the bit."""

import unittest

import numerical
import numerical.fft as nfft

try:
    import numpy as np
except ImportError:  # pragma: no cover - the CI images install NumPy
    np = None


@unittest.skipIf(np is None, "NumPy is not installed")
class FourierTransforms(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def operand(self, shape, dtype):
        values = self.rng.standard_normal(shape)
        if np.dtype(dtype).kind == "c":
            values = values + 1j * self.rng.standard_normal(shape)
        return values.astype(dtype)

    def assert_close(self, got, want, single=False):
        got = np.asarray(got)
        self.assertEqual(got.shape, want.shape)
        self.assertEqual(got.dtype, want.dtype)
        scale = max(1.0, float(np.max(np.abs(want)))) if want.size else 1.0
        np.testing.assert_allclose(got, want, rtol=0, atol=(2e-5 if single else 1e-12) * scale)

    def test_fft_and_ifft_match_numpy_on_every_kind_of_length(self):
        # Powers of two, mixed radices (2, 3, 5, 7), a large prime (Bluestein's), in the four dtypes.
        for n in (1, 2, 8, 16, 64, 1024, 6, 12, 100, 360, 1000, 2187, 4800, 7, 67, 1009, 2018):
            for dtype in (np.float64, np.complex128, np.float32, np.complex64):
                x = self.operand(n, dtype)
                single = np.dtype(dtype) in (np.float32, np.complex64)
                self.assert_close(nfft.fft(x), np.fft.fft(x), single)
                self.assert_close(nfft.ifft(x), np.fft.ifft(x), single)

    def test_points_axes_and_norms_are_numpys(self):
        x = self.operand((4, 6, 5), np.complex128)
        for axis in (0, 1, 2, -1, -3):
            for n in (None, 3, 8):
                for norm in (None, "backward", "ortho", "forward"):
                    self.assert_close(nfft.fft(x, n, axis, norm), np.fft.fft(x, n, axis, norm))
                    self.assert_close(nfft.ifft(x, n, axis, norm), np.fft.ifft(x, n, axis, norm))
        self.assert_close(nfft.fft(numerical.asarray(x)), np.fft.fft(x))  # a Tensor as well as an array
        self.assert_close(nfft.fft([1, 2, 3, 4]), np.fft.fft([1, 2, 3, 4]))  # integers as complex128

    def test_n_dimensional_transforms_are_numpys(self):
        x = self.operand((6, 8, 5), np.complex128)
        self.assert_close(nfft.fftn(x), np.fft.fftn(x))
        self.assert_close(nfft.ifftn(x), np.fft.ifftn(x))
        self.assert_close(nfft.fftn(x, s=(4, 10), axes=(1, 2)), np.fft.fftn(x, s=(4, 10), axes=(1, 2)))
        self.assert_close(nfft.fftn(x, axes=(0, 2), norm="ortho"), np.fft.fftn(x, axes=(0, 2), norm="ortho"))
        self.assert_close(nfft.fft2(x), np.fft.fft2(x))
        self.assert_close(nfft.ifft2(x, s=(3, 3), axes=(-2, -1)), np.fft.ifft2(x, s=(3, 3), axes=(-2, -1)))
        with self.assertRaises(ValueError):
            nfft.fftn(x, s=(4, 10), axes=(0,))

    def test_frequencies_and_shifts_are_numpys_to_the_bit(self):
        for n in (1, 2, 7, 8, 1000):
            for d in (1.0, 0.1, 3.0):
                self.assertEqual(np.asarray(nfft.fftfreq(n, d)).tobytes(), np.fft.fftfreq(n, d).tobytes())
                self.assertEqual(np.asarray(nfft.rfftfreq(n, d)).tobytes(), np.fft.rfftfreq(n, d).tobytes())
        x = self.operand((5, 6, 7), np.complex128)
        for axes in (None, 0, 1, -1, (0, 2)):
            self.assertTrue(np.array_equal(np.asarray(nfft.fftshift(x, axes)), np.fft.fftshift(x, axes)))
            self.assertTrue(np.array_equal(np.asarray(nfft.ifftshift(x, axes)), np.fft.ifftshift(x, axes)))

    def test_real_transforms_are_numpys(self):
        # rfft and ihfft of real input, irfft and hfft back, on every kind of length, both precisions, every norm.
        for n in (1, 2, 3, 8, 15, 16, 100, 360, 1000, 1009, 2018):
            for dtype in (np.float64, np.float32):
                single = dtype == np.float32
                x = self.operand(n, dtype)
                spectrum = np.fft.rfft(x).astype(np.complex64 if single else np.complex128)
                for norm in (None, "ortho", "forward"):
                    self.assert_close(nfft.rfft(x, norm=norm), np.fft.rfft(x, norm=norm), single)
                    self.assert_close(nfft.ihfft(x, norm=norm), np.fft.ihfft(x, norm=norm), single)
                    self.assert_close(nfft.irfft(spectrum, n, norm=norm), np.fft.irfft(spectrum, n, norm=norm), single)
                    self.assert_close(nfft.hfft(spectrum, n, norm=norm), np.fft.hfft(spectrum, n, norm=norm), single)
        x = self.operand((5, 6), np.float64)
        self.assert_close(nfft.rfft(x, 9, 0), np.fft.rfft(x, 9, 0))
        self.assert_close(nfft.irfft(np.fft.rfft(x)), np.fft.irfft(np.fft.rfft(x)))  # 2·(m − 1) points
        self.assert_close(nfft.irfft([1.0, 2.0, 3.0]), np.fft.irfft([1.0, 2.0, 3.0]))  # a real input read as complex

    def test_n_dimensional_real_transforms_are_numpys(self):
        x = self.operand((6, 8, 5), np.float64)
        self.assert_close(nfft.rfftn(x), np.fft.rfftn(x))
        self.assert_close(nfft.rfftn(x, s=(4, 9), axes=(0, 2)), np.fft.rfftn(x, s=(4, 9), axes=(0, 2)))
        self.assert_close(nfft.rfft2(x, norm="ortho"), np.fft.rfft2(x, norm="ortho"))
        spectrum = np.fft.rfftn(x)
        self.assert_close(nfft.irfftn(spectrum), np.fft.irfftn(spectrum))
        self.assert_close(nfft.irfftn(spectrum, s=(6, 8, 5), axes=(0, 1, 2)), np.fft.irfftn(spectrum, s=(6, 8, 5), axes=(0, 1, 2)))
        self.assert_close(nfft.irfft2(spectrum, s=(8, -1), axes=(1, 2)), np.fft.irfft2(spectrum, s=(8, -1), axes=(1, 2)))

    def test_errors_are_numpys(self):
        x = self.operand((3, 4), np.float64)
        with self.assertRaisesRegex(ValueError, "Invalid norm value spam"):
            nfft.fft(x, norm="spam")
        with self.assertRaisesRegex(ValueError, r"Invalid number of FFT data points \(0\) specified."):
            nfft.ifft(x, 0)
        with self.assertRaisesRegex(ValueError, r"Invalid number of FFT data points \(0\) specified."):
            nfft.fft([])
        with self.assertRaises(IndexError):
            nfft.fft(x, axis=2)
        with self.assertRaises(IndexError):
            nfft.fftshift(x, -3)
        with self.assertRaises(TypeError):
            nfft.fft(x, out=np.empty(4, complex))
        with self.assertRaises(TypeError):
            nfft.rfft(np.array([1 + 1j, 2]))
        with self.assertRaisesRegex(ValueError, r"Invalid number of FFT data points \(0\) specified."):
            nfft.irfft([1.0])
        with self.assertRaisesRegex(ValueError, r"Invalid number of FFT data points \(0\) specified."):
            nfft.rfft(x, 0)
        with self.assertRaises(ZeroDivisionError):
            nfft.fftfreq(0)
        with self.assertRaises(ValueError):
            nfft.fftfreq(4, device="gpu")
        with self.assertRaises(ValueError):
            nfft.rfftfreq(4, device="gpu")
        self.assertIs(numerical.fft, nfft)



class NoAxisToTransform(unittest.TestCase):
    def test_the_real_transforms(self):
        for x in (numerical.asarray(2.5), numerical.asarray(2.5, "float32"), numerical.asarray(2 + 1j)):
            y = numerical.fft.rfftn(x)
            self.assertEqual((y.dtype, y.shape, y.item()), (x.dtype, (), x.item()))
            with self.assertRaisesRegex(ValueError, "at least one axis"):
                numerical.fft.irfftn(x)
        table = numerical.asarray([[1.0, 2.0], [3.0, 5.0]])
        self.assertEqual(numerical.fft.rfftn(table, axes=()).tolist(), table.tolist())
        with self.assertRaisesRegex(ValueError, "at least one axis"):
            numerical.fft.irfftn(table, axes=())


class ShiftsKeepTheDtype(unittest.TestCase):
    def test_integers_past_2_to_the_53_and_bools(self):
        for extent in range(1, 6):
            x = [2**53 + 1 + k for k in range(extent)]
            half = extent // 2
            moved = numerical.fft.fftshift(numerical.asarray(x))
            self.assertEqual((moved.dtype, moved.tolist()), ("int64", x[-half:] + x[:-half] if half else x))
            back = numerical.fft.ifftshift(moved)
            self.assertEqual((back.dtype, back.tolist()), ("int64", x))
        table = numerical.asarray([[True, False, False], [False, False, True]])
        self.assertEqual(numerical.fft.fftshift(table).tolist(), [[True, False, False], [False, True, False]])
        self.assertEqual(numerical.fft.ifftshift(numerical.fft.fftshift(table)).tolist(), table.tolist())


if __name__ == "__main__":
    unittest.main()
