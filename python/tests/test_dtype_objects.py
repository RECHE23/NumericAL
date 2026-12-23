"""What other libraries know an array by: a Tensor's dtype, a string with the attributes of NumPy's, which SciPy's optimizers read, and
its method __array__, which pandas looks for."""

import copy
import json
import pickle
import subprocess
import sys
import unittest

import numerical

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
try:
    import scipy.optimize as so
except ImportError:  # pragma: no cover
    so = None

KINDS = {"float64": ("f", 8), "complex128": ("c", 16), "float32": ("f", 4), "complex64": ("c", 8), "bool": ("b", 1), "int64": ("i", 8)}


class Dtypes(unittest.TestCase):

    def test_a_string(self):
        for name, (kind, size) in KINDS.items():
            dtype = numerical.ones(2, name).dtype
            self.assertIsInstance(dtype, str)
            self.assertIs(type(dtype), numerical.DType)
            self.assertEqual((dtype, repr(dtype), str(dtype), f"{dtype}", hash(dtype), dtype.name, dtype.kind, dtype.itemsize), (name, repr(name), name, name, hash(name), name, kind, size))
            self.assertIs(type(dtype.name), str)
            self.assertEqual(({name: 1}[dtype], json.dumps({"dtype": dtype}), numerical.zeros(2, dtype=dtype).dtype), (1, json.dumps({"dtype": name}), name))
            self.assertIs(dtype, numerical.zeros(3, name).dtype)
            self.assertIs(copy.copy(dtype), dtype)
            self.assertIs(copy.deepcopy([dtype])[0], dtype)
            self.assertIs(type(pickle.loads(pickle.dumps(dtype))), str)
            self.assertEqual(pickle.loads(pickle.dumps(dtype)), name)
            with self.assertRaisesRegex(AttributeError, "no attribute 'types'"):
                dtype.types
        with self.assertRaises(TypeError):
            numerical._numerical._set_dtype_objects(("float64",))

    def test_without_numpy(self):
        code = ("import sys; sys.modules['numpy'] = None; import numerical; d = numerical.ones(1).dtype; "
                "print(d.kind, d.itemsize, d.name, hasattr(d, 'type'))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split(), ["f", "8", "float64", "False"])

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_s_attributes(self):
        for name in KINDS:
            dtype, theirs = numerical.ones(2, name).dtype, np.dtype(name)
            self.assertEqual((np.dtype(dtype), theirs), (theirs, dtype))
            self.assertIs(dtype.type, theirs.type)
            for attribute in dir(theirs):
                if not attribute.startswith("_"):
                    ours, want = getattr(dtype, attribute), getattr(theirs, attribute)
                    if not callable(want):
                        self.assertEqual(ours, want, attribute)
            self.assertEqual(np.issubdtype(dtype, np.floating), theirs.kind == "f")
            for other in (float, int, bool, complex, str, np.bool_, np.int32, np.int64, np.float32, np.float64, np.complex64, np.complex128, theirs, np.dtype("i4"), None, 3, "float64", "f8"):
                if other is int:  # int64 here on every platform, NumPy's the size of a pointer (int32 on a 32-bit one)
                    want = name == numerical.zeros(2, dtype=int).dtype == "int64"
                else:
                    want = other == name if isinstance(other, str) else theirs == other if other is not None else False
                self.assertEqual((dtype == other, dtype != other, other == dtype), (want, not want, want), other)
            self.assertEqual(dtype in (np.float64, np.int64), theirs in (np.float64, np.int64))
            self.assertEqual((dtype < "e", dtype >= "e"), (name < "e", name >= "e"))
            with self.assertRaises(TypeError):
                dtype < np.float64

    @unittest.skipIf(so is None, "SciPy is not installed")
    def test_an_objective_that_answers_a_tensor(self):
        b = numerical.asarray([1.0, -2.0, 0.5])
        for objective in (lambda v: np.sum((v - b)**2), lambda v: numerical.sum((numerical.asarray(v) - b)**2), lambda v: ((v - b)**2).sum()):
            for method in ("BFGS", "Nelder-Mead", "Powell", "CG", "L-BFGS-B", "TNC", "SLSQP", "trust-constr"):
                np.testing.assert_allclose(so.minimize(objective, np.zeros(3), method=method).x, b, atol=2e-2, err_msg=method)
        found = so.differential_evolution(lambda v: np.sum((v - b[:2])**2), [(-3, 3)] * 2, seed=1)
        np.testing.assert_allclose(found.x, b[:2], atol=1e-6)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_the_array(self):
        for name in KINDS:
            t = numerical.ones((2, 3), name)
            array = t.__array__()
            self.assertEqual((type(array), array.dtype.name, array.tolist()), (np.ndarray, name, t.tolist()))
        t = numerical.asarray([1.5, 2.5])
        self.assertEqual((t.__array__(np.float32).dtype.name, t.__array__(copy=True).flags.writeable), ("float32", True))
        kept = numerical.Tensor.__array__
        try:
            del numerical.Tensor.__array__
            without = np.asarray(t).__array_interface__["data"], np.array([t, t]).tolist()
        finally:
            numerical.Tensor.__array__ = kept
        self.assertEqual((np.asarray(t).__array_interface__["data"], np.array([t, t]).tolist()), without)

    def test_pandas(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas is not installed")
        t = numerical.asarray([1.0, 2.0, 3.0])
        for held in (pd.Series(t), pd.Series(np.exp(t)), pd.DataFrame({"a": np.sort(t)})["a"], pd.Index(t), np.exp(pd.Series(t))):
            self.assertEqual(held.dtype, np.dtype("float64"))
        self.assertEqual(pd.cut(t, 3).codes.tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
