from collections.abc import Callable
from typing import Any

from numerical._numerical import Tensor

def bicg(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
         M: Any = None, callback: Callable[[Any], object] | None = None) -> tuple[Tensor, int]: ...

def bicgstab(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
             M: Any = None, callback: Callable[[Any], object] | None = None) -> tuple[Tensor, int]: ...

def cg(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
       M: Any = None, callback: Callable[[Any], object] | None = None) -> tuple[Tensor, int]: ...

def cgs(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
        M: Any = None, callback: Callable[[Any], object] | None = None) -> tuple[Tensor, int]: ...

def gmres(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., restart: int | None = None,
          maxiter: int | None = None, M: Any = None, callback: Callable[[Any], object] | None = None,
          callback_type: str | None = None) -> tuple[Tensor, int]: ...

def qmr(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
        M1: Any = None, M2: Any = None, callback: Callable[[Any], object] | None = None) -> tuple[Tensor, int]: ...

def tfqmr(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int | None = None,
          M: Any = None, callback: Callable[[Any], object] | None = None,
          show: bool = False) -> tuple[Tensor, int]: ...

def lgmres(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int = 1000,
           M: Any = None, callback: Callable[[Any], object] | None = None, inner_m: int = 30, outer_k: int = 3,
           outer_v: list[Any] | None = None, store_outer_Av: bool = True,
           prepend_outer_v: bool = False) -> tuple[Tensor, int]: ...

def gcrotmk(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0., maxiter: int = 1000,
            M: Any = None, callback: Callable[[Any], object] | None = None, m: int = 20, k: int | None = None,
            CU: list[Any] | None = None, discard_C: bool = False, truncate: str = "oldest") -> tuple[Tensor, int]: ...

def minres(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, shift: float = 0.0, maxiter: int | None = None,
           M: Any = None, callback: Callable[[Any], object] | None = None, show: bool = False,
           check: bool = False) -> tuple[Tensor, int]: ...

def lsqr(A: Any, b: Any, damp: float = 0.0, atol: float = 1e-6, btol: float = 1e-6, conlim: float = 1e8,
         iter_lim: int | None = None, show: bool = False, calc_var: bool = False,
         x0: Any = None) -> tuple[Any, ...]: ...

def lsmr(A: Any, b: Any, damp: float = 0.0, atol: float = 1e-6, btol: float = 1e-6, conlim: float = 1e8,
         maxiter: int | None = None, show: bool = False, x0: Any = None) -> tuple[Any, ...]: ...
