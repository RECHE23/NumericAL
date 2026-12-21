from collections.abc import Sequence
from typing import Any, Literal

from numerical._numerical import Tensor

__all__ = ["PPoly", "CubicHermiteSpline", "CubicSpline", "PchipInterpolator", "pchip_interpolate", "Akima1DInterpolator"]

_Extrapolate = bool | Literal["periodic"] | None

class PPoly:
    c: Tensor
    x: Tensor
    axis: int
    extrapolate: bool | Literal["periodic"]
    def __init__(self, c: Any, x: Any, extrapolate: _Extrapolate = None, axis: int = 0) -> None: ...
    @classmethod
    def construct_fast(cls, c: Tensor, x: Tensor, extrapolate: _Extrapolate = None, axis: int = 0) -> PPoly: ...
    def __call__(self, x: Any, nu: int = 0, extrapolate: _Extrapolate = None) -> Tensor: ...
    def derivative(self, nu: int = 1) -> PPoly: ...
    def antiderivative(self, nu: int = 1) -> PPoly: ...
    def integrate(self, a: float, b: float, extrapolate: _Extrapolate = None) -> Tensor: ...

class CubicHermiteSpline(PPoly):
    def __init__(self, x: Any, y: Any, dydx: Any, axis: int = 0, extrapolate: _Extrapolate = None) -> None: ...

class PchipInterpolator(CubicHermiteSpline):
    def __init__(self, x: Any, y: Any, axis: int = 0, extrapolate: _Extrapolate = None) -> None: ...  # type: ignore[override]

class Akima1DInterpolator(CubicHermiteSpline):
    def __init__(self, x: Any, y: Any, axis: int = 0, *, method: Literal["akima", "makima"] = "akima",  # type: ignore[override]
                 extrapolate: _Extrapolate = None) -> None: ...
    def extend(self, c: Any, x: Any, right: bool = True) -> None: ...

class CubicSpline(CubicHermiteSpline):
    def __init__(self, x: Any, y: Any, axis: int = 0, bc_type: Any = "not-a-knot",  # type: ignore[override]
                 extrapolate: _Extrapolate = None) -> None: ...

def pchip_interpolate(xi: Any, yi: Any, x: Any, der: int | Sequence[int] = 0, axis: int = 0) -> Tensor | list[Tensor]: ...
