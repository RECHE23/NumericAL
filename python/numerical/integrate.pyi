from collections.abc import Callable, Sequence
from typing import Any

from numerical._ivp import BDF as BDF
from numerical._ivp import DOP853 as DOP853
from numerical._ivp import LSODA as LSODA
from numerical._ivp import RK23 as RK23
from numerical._ivp import RK45 as RK45
from numerical._ivp import DenseOutput as DenseOutput
from numerical._ivp import OdeSolution as OdeSolution
from numerical._ivp import OdeSolver as OdeSolver
from numerical._ivp import Radau as Radau
from numerical._ivp import solve_ivp as solve_ivp
from numerical._numerical import Tensor

__all__ = ["quad", "dblquad", "tplquad", "nquad", "IntegrationWarning", "trapezoid", "cumulative_trapezoid", "simpson", "cumulative_simpson", "romb",
           "solve_ivp", "OdeSolver", "DenseOutput", "OdeSolution", "RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]

class IntegrationWarning(UserWarning): ...
class error(Exception): ...

def quad(func: Callable[..., Any], a: float, b: float, args: Any = (), full_output: int = 0, epsabs: float = 1.49e-8,
         epsrel: float = 1.49e-8, limit: int = 50, points: Sequence[float] | None = None, weight: str | None = None,
         wvar: Any = None, wopts: Any = None, maxp1: int = 50, limlst: int = 50,
         complex_func: bool = False) -> tuple[Any, ...]: ...

def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> Tensor: ...
def cumulative_trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1, initial: float | None = None) -> Tensor: ...
def simpson(y: Any, x: Any = None, *, dx: Any = 1.0, axis: int = -1) -> Tensor: ...
def cumulative_simpson(y: Any, *, x: Any = None, dx: Any = 1.0, axis: int = -1, initial: Any = None) -> Tensor: ...
def romb(y: Any, dx: Any = 1.0, axis: int = -1, show: bool | tuple[int, int] = False) -> Tensor: ...
def dblquad(func: Callable[..., Any], a: float, b: float, gfun: Any, hfun: Any, args: Any = (), epsabs: float = 1.49e-8,
            epsrel: float = 1.49e-8) -> tuple[float, float]: ...
def tplquad(func: Callable[..., Any], a: float, b: float, gfun: Any, hfun: Any, qfun: Any, rfun: Any, args: Any = (),
            epsabs: float = 1.49e-8, epsrel: float = 1.49e-8) -> tuple[float, float]: ...
def nquad(func: Callable[..., Any], ranges: Sequence[Any], args: Any = None, opts: Any = None,
          full_output: bool = False) -> tuple[Any, ...]: ...
