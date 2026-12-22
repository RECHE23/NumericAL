"""numerical.sparse's save_npz and load_npz: every format and dtype there and back, the arrays NumPy may write (their order of bytes and of
elements), files that hold something else, and beside scipy.sparse's where SciPy is installed."""

import inspect
import io
import math
import os
import pathlib
import struct
import tempfile
import unittest
import zipfile

import numerical
import numerical.sparse as ns

try:
    import numpy as np
    import scipy.sparse as ss
except ImportError:  # pragma: no cover
    ss = None

FORMATS = ("csr", "csc", "coo", "bsr", "dia")
DTYPES = ("float64", "float32", "complex128", "complex64", "int64", "bool")
DENSE = [[0.0, 1.5, 0.0, 0.0], [2.0, 0.0, 0.0, -3.0]]


def npy(descr, shape, data, by_columns=False, version=1):
    """A ``.npy`` file's bytes."""
    header = f"{{'descr': {descr!r}, 'fortran_order': {by_columns}, 'shape': {shape!r}, }}\n".encode()
    return b"\x93NUMPY" + bytes([version, 0]) + struct.pack("<H" if version == 1 else "<I", len(header)) + header + data


def archive(**parts):
    """A ``.npz`` file of these parts, those of a csr_array of two elements by default."""
    held = {"format": npy("|S3", (), b"csr"), "shape": npy("<i8", (2,), struct.pack("<2q", 2, 3)), "data": npy("<f8", (2,), struct.pack("<2d", 1.5, -2.0)),
            "indices": npy("<i4", (2,), struct.pack("<2i", 2, 0)), "indptr": npy("<i4", (3,), struct.pack("<3i", 0, 1, 2)), **parts}
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as written:
        for name, content in held.items():
            if content is not None:
                written.writestr(name + ".npy", content)
    return file


class Files(unittest.TestCase):

    def test_there_and_back(self):
        for form in FORMATS:
            for dtype in DTYPES:
                a = getattr(ns, form + "_array")(numerical.asarray(DENSE) if dtype != "bool" else numerical.asarray(DENSE) != 0).astype(dtype)
                sizes = []
                for compressed in (True, False):
                    file = io.BytesIO()
                    ns.save_npz(file, a, compressed=compressed)
                    b = ns.load_npz(file)
                    self.assertEqual((b.format, b.shape, b.dtype, b.nnz), (form, (2, 4), dtype, a.nnz))
                    self.assertTrue(numerical.array_equal(b.toarray(), a.toarray()))
                    with zipfile.ZipFile(file) as held:
                        sizes.append({entry.compress_type for entry in held.infolist()})
                self.assertEqual(sizes, [{zipfile.ZIP_DEFLATED}, {zipfile.ZIP_STORED}])
        blocks = ns.bsr_array(numerical.ones((4, 4)), blocksize=(2, 4))
        line, empty = ns.coo_array([0.0, 3.0]), ns.csr_array((3, 0))
        for a in (blocks, line, empty, ns.dia_array((2, 2))):
            file = io.BytesIO()
            ns.save_npz(file, a)
            b = ns.load_npz(file)
            self.assertEqual((b.format, b.shape, b.data.shape, b.toarray().tolist()), (a.format, a.shape, a.data.shape, a.toarray().tolist()))
        special = ns.coo_array(([complex(-0.0, math.inf), complex(math.nan, -0.0)], ([0, 1], [0, 1])))
        file = io.BytesIO()
        ns.save_npz(file, special)
        self.assertEqual(ns.load_npz(file).data.tobytes(), special.data.tobytes())

    def test_names(self):
        a = ns.csr_array(DENSE)
        with tempfile.TemporaryDirectory() as folder:
            ns.save_npz(os.path.join(folder, "a"), a)
            ns.save_npz(pathlib.Path(folder) / "b.npz", a)
            self.assertEqual(sorted(os.listdir(folder)), ["a.npz", "b.npz"])
            contents = [pathlib.Path(folder, name).read_bytes() for name in ("a.npz", "b.npz")]
            self.assertEqual(*contents)  # one array, one file
            self.assertEqual(ns.load_npz(pathlib.Path(folder) / "a.npz").toarray().tolist(), DENSE)
            with self.assertRaises(FileNotFoundError):
                ns.load_npz(os.path.join(folder, "c.npz"))

    def test_the_arrays_numpy_writes(self):
        want = [[0.0, 0.0, 1.5], [-2.0, 0.0, 0.0]]
        self.assertEqual(ns.load_npz(archive()).toarray().tolist(), want)
        for name in ("csr", "csr\0"):
            self.assertEqual(ns.load_npz(archive(format=npy(f"<U{len(name)}", (), name.encode("utf-32-le")))).toarray().tolist(), want)
        self.assertEqual(ns.load_npz(archive(format=npy(">U3", (), "csr".encode("utf-32-be")))).toarray().tolist(), want)
        for descr, letters, dtype in ((">f8", ">2d", "float64"), ("<f2", "<2e", "float32"), (">f2", ">2e", "float32"), ("=f4", "=2f", "float32")):
            a = ns.load_npz(archive(data=npy(descr, (2,), struct.pack(letters, 1.5, -2.0))))
            self.assertEqual((a.dtype, a.toarray().tolist()), (dtype, want))
        for descr, letters, values in (("|i1", "2b", (1, -2)), ("|u1", "2B", (1, 200)), ("<i2", "<2h", (1, -2)), (">u2", ">2H", (1, 65535)), ("<u4", "<2I", (1, 4294967295)),
                                       (">i8", ">2q", (1, -2)), ("<u8", "<2Q", (1, 2)), ("|b1", "2?", (True, False))):
            a = ns.load_npz(archive(data=npy(descr, (2,), struct.pack(letters, *values))))
            self.assertEqual((a.dtype, a.data.tolist()), ("bool" if descr == "|b1" else "int64", list(values)))
        for data in (b"", bytes(3)):
            with self.assertRaisesRegex(ValueError, "bytes for 2 elements"):
                ns.load_npz(archive(data=npy("<i2", (2,), data)))
        with self.assertRaises(OverflowError):
            ns.load_npz(archive(data=npy("<u8", (2,), bytes([255] * 16))))
        self.assertEqual(ns.load_npz(archive(data=npy(">c16", (2,), struct.pack(">4d", 1, 2, 3, 4)))).data.tolist(), [1 + 2j, 3 + 4j])
        for version in (2, 3):
            self.assertEqual(ns.load_npz(archive(data=npy("<f8", (2,), struct.pack("<2d", 1.5, -2.0), version=version))).toarray().tolist(), want)
        block = struct.pack("<8d", *range(8))
        a = ns.load_npz(archive(format=npy("|S3", (), b"bsr"), data=npy("<f8", (2, 2, 2), block, by_columns=True), shape=npy("<i8", (2,), struct.pack("<2q", 4, 6))))
        self.assertEqual(a.data.tolist(), [[[0.0, 4.0], [2.0, 6.0]], [[1.0, 5.0], [3.0, 7.0]]])

    def test_files_of_something_else(self):
        nothing = "does not contain a sparse array or matrix"
        for file, message in ((io.BytesIO(b"not an archive"), nothing), (archive(format=None), nothing), (archive(data=None), nothing), (archive(shape=None), nothing),
                              (archive(indptr=None), "it has no indptr"), (archive(format=npy("|S3", (), b"xyz")), 'Unknown format "xyz"'), (archive(data=b"short"), "not an array of numbers"),
                              (archive(data=npy("|O", (1,), b"cos\nsystem\n")), "not an array of numbers"), (archive(data=npy("<M8", (2,), bytes(16))), "its dtype is <M8"),
                              (archive(data=npy([("a", "<f8")], (2,), bytes(16))), "not an array of numbers"), (archive(data=npy("<f8", (3,), bytes(16))), "holds 16 bytes for 3 elements"),
                              (archive(data=npy("<f8", (-2,), bytes(16))), "not an array of numbers"), (archive(data=npy("<f8", (2,), bytes(16)).replace(b"'shape'", b"'shope'")), "not an array of numbers"),
                              (archive(data=npy("<f8", (2,), bytes(16)).replace(b"False", b"f()  ")), "not an array of numbers"),
                              (archive(indices=npy("<i4", (2,), struct.pack("<2i", 9, 0))), "outside the shape")):
            with self.assertRaisesRegex(ValueError, message):
                ns.load_npz(file)
        with self.assertRaisesRegex(TypeError, "writes a sparse array, not list"):
            ns.save_npz(io.BytesIO(), DENSE)


@unittest.skipIf(ss is None, "SciPy is not installed")
class BesideScipy(unittest.TestCase):

    def test_each_reads_the_other_s(self):
        for form in FORMATS:
            for dtype in (*DTYPES, "int8", "uint16"):
                theirs = getattr(ss, form + "_array")(np.asarray(DENSE).astype(dtype))
                for compressed in (True, False):
                    file = io.BytesIO()
                    ss.save_npz(file, theirs, compressed=compressed)
                    file.seek(0)
                    ours = ns.load_npz(file)
                    self.assertEqual((ours.format, ours.shape), (form, theirs.shape))
                    np.testing.assert_array_equal(np.asarray(ours.toarray()), theirs.toarray())
                    file = io.BytesIO()
                    ns.save_npz(file, ours, compressed=compressed)
                    file.seek(0)
                    back = ss.load_npz(file)
                    self.assertEqual((type(back), back.dtype.name), (type(theirs), ours.dtype))
                    np.testing.assert_array_equal(back.toarray(), theirs.toarray())
        file = io.BytesIO()
        ss.save_npz(file, ss.csc_matrix(DENSE))
        self.assertIsInstance(ns.load_npz(file), ns.csc_array)
        file = io.BytesIO()
        ns.save_npz(file, ss.bsr_array(np.ones((4, 4)), blocksize=(2, 2)))
        file.seek(0)
        self.assertEqual(ss.load_npz(file).blocksize, (2, 2))

    def test_the_signatures(self):
        for name in ("save_npz", "load_npz"):
            self.assertEqual(str(inspect.signature(getattr(ns, name))), str(inspect.signature(getattr(ss, name))))


if __name__ == "__main__":
    unittest.main()
