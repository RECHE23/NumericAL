"""What ``import numerical`` loads: SciPy's modules only once one is asked, by any of the ways to ask."""

import subprocess
import sys
import unittest


def told(code):
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return done.stdout.split()


class Import(unittest.TestCase):

    def test_scipy_s_modules_wait(self):
        names = "('sparse', 'integrate', 'interpolate', 'differentiate')"
        loaded = f"print(*(n for n in {names} if 'numerical.' + n in sys.modules))"
        self.assertEqual(told(f"import sys, numerical; {loaded}; print('zipfile' in sys.modules)"), ["False"])
        for name in ("sparse", "integrate", "interpolate", "differentiate"):
            for ask in (f"import numerical; numerical.{name}", f"from numerical import {name}", f"import numerical.{name}"):
                self.assertIn(name, told(f"import sys; {ask}; {loaded}"), ask)
        self.assertEqual(told(f"import numerical; print(all(n in dir(numerical) and hasattr(numerical, n) for n in {names}))"), ["True"])
        self.assertEqual(told("import numerical; print(numerical.sparse.linalg.cg is numerical.sparse.linalg.cg, hasattr(numerical, 'nothing'))"), ["True", "False"])


if __name__ == "__main__":
    unittest.main()
