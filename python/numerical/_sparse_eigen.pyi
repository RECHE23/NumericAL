from collections.abc import Mapping
from typing import Any

from numerical._numerical import Tensor

class ArpackError(RuntimeError):
    def __init__(self, info: int, infodict: Mapping[int, str] | None = None) -> None: ...

class ArpackNoConvergence(ArpackError):
    eigenvalues: Tensor
    eigenvectors: Tensor
    def __init__(self, msg: str, eigenvalues: Tensor, eigenvectors: Tensor) -> None: ...

def eigsh(A: Any, k: int = 6, M: Any = None, sigma: float | None = None, which: str = "LM", v0: Any = None, ncv: int | None = None,
          maxiter: int | None = None, tol: float = 0, return_eigenvectors: bool = True, Minv: Any = None, OPinv: Any = None,
          mode: str = "normal", rng: Any = None) -> Any: ...
def eigs(A: Any, k: int = 6, M: Any = None, sigma: complex | None = None, which: str = "LM", v0: Any = None, ncv: int | None = None,
         maxiter: int | None = None, tol: float = 0, return_eigenvectors: bool = True, Minv: Any = None, OPinv: Any = None,
         OPpart: str | None = None, rng: Any = None) -> Any: ...
def svds(A: Any, k: int = 6, ncv: int | None = None, tol: float = 0, which: str = "LM", v0: Any = None, maxiter: int | None = None,
         return_singular_vectors: bool | str = True, solver: str = "arpack", rng: Any = None, options: Any = None) -> Any: ...
