from collections.abc import Callable, Sequence
from typing import Any

from numerical._numerical import Tensor
from numerical.differentiate import _RichResult

class OdeSolver:
    TOO_SMALL_STEP: str
    n: int
    status: str
    t_bound: float
    direction: float
    t: float
    y: Tensor
    t_old: float | None
    vectorized: bool
    nfev: int
    njev: int
    nlu: int
    fun_single: Callable[[float, Tensor], Tensor]
    fun_vectorized: Callable[[float, Tensor], Tensor]
    def __init__(self, fun: Callable[..., Any], t0: float, y0: Any, t_bound: float, vectorized: bool,
                 support_complex: bool = False) -> None: ...
    def fun(self, t: float, y: Tensor) -> Tensor: ...
    @property
    def step_size(self) -> float | None: ...
    def step(self) -> str | None: ...
    def dense_output(self) -> DenseOutput: ...

class DenseOutput:
    t_old: float
    t: float
    t_min: float
    t_max: float
    def __init__(self, t_old: float, t: float) -> None: ...
    def __call__(self, t: Any) -> Tensor: ...

class ConstantDenseOutput(DenseOutput):
    value: Tensor
    def __init__(self, t_old: float, t: float, value: Tensor) -> None: ...

class OdeSolution:
    n_segments: int
    ts: Tensor
    interpolants: Sequence[DenseOutput]
    ascending: bool
    ts_sorted: Tensor
    t_min: float
    t_max: float
    side: str
    def __init__(self, ts: Any, interpolants: Sequence[DenseOutput], alt_segment: bool = False) -> None: ...
    def __call__(self, t: Any) -> Tensor: ...

class _RungeKutta(OdeSolver):
    order: int
    error_estimator_order: int
    n_stages: int
    A: tuple[Tensor, ...]
    B: Tensor
    C: tuple[float, ...]
    E: Tensor
    P: Tensor
    def __init__(self, fun: Callable[..., Any], t0: float, y0: Any, t_bound: float, max_step: float = ..., rtol: Any = 1e-3,
                 atol: Any = 1e-6, vectorized: bool = False, first_step: float | None = None, **extraneous: Any) -> None: ...

class RK23(_RungeKutta): ...
class RK45(_RungeKutta): ...
class DOP853(_RungeKutta): ...

class _Implicit(OdeSolver):
    def lu(self, matrix: Tensor) -> Any: ...
    @staticmethod
    def solve_lu(factor: Any, b: Tensor) -> Tensor: ...

class Radau(_Implicit):
    def __init__(self, fun: Callable[..., Any], t0: float, y0: Any, t_bound: float, max_step: float = ..., rtol: Any = 1e-3,
                 atol: Any = 1e-6, jac: Any = None, jac_sparsity: Any = None, vectorized: bool = False,
                 first_step: float | None = None, **extraneous: Any) -> None: ...

class BDF(_Implicit):
    def __init__(self, fun: Callable[..., Any], t0: float, y0: Any, t_bound: float, max_step: float = ..., rtol: Any = 1e-3,
                 atol: Any = 1e-6, jac: Any = None, jac_sparsity: Any = None, vectorized: bool = False,
                 first_step: float | None = None, **extraneous: Any) -> None: ...

class LSODA(OdeSolver):
    def __init__(self, fun: Callable[..., Any], t0: float, y0: Any, t_bound: float, first_step: float | None = None,
                 min_step: float = 0.0, max_step: float = ..., rtol: Any = 1e-3, atol: Any = 1e-6, jac: Any = None,
                 lband: int | None = None, uband: int | None = None, vectorized: bool = False, **extraneous: Any) -> None: ...

class OdeResult(_RichResult): ...

def solve_ivp(fun: Callable[..., Any], t_span: Any, y0: Any, method: str | type[OdeSolver] = "RK45", t_eval: Any = None,
              dense_output: bool = False, events: Any = None, vectorized: bool = False, args: Any = None,
              **options: Any) -> OdeResult: ...
