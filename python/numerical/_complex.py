"""Python's own arithmetic where it is not the same everywhere: a complex number whose operations round each product and sum
apart, where Python's are its C compiler's, which fuses a product and a sum on some processors, and differ between its versions
where one operand is real; and a sum of floats, which Python compensates since 3.12."""

import numerical as _nl


class Complex(complex):
    """`complex`, each part of each result by floats' operations; a result is a :class:`Complex` too."""

    __slots__ = ()

    def __add__(self, other):
        if not isinstance(other, (int, float, complex)):
            return NotImplemented
        return Complex(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __sub__(self, other):
        if not isinstance(other, (int, float, complex)):
            return NotImplemented
        return Complex(self.real - other.real, self.imag - other.imag)

    def __rsub__(self, other):
        return -self + other

    def __neg__(self):
        return Complex(-self.real, -self.imag)

    def conjugate(self):
        return Complex(self.real, -self.imag)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Complex(self.real * other, self.imag * other)
        if not isinstance(other, complex):
            return NotImplemented
        a, b, c, d = self.real, self.imag, other.real, other.imag
        return Complex(a * c - b * d, a * d + b * c)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return Complex(self.real / other, self.imag / other)
        if not isinstance(other, complex):
            return NotImplemented
        return _quotient(self, other)

    def __rtruediv__(self, other):
        return _quotient(other, self) if isinstance(other, (int, float, complex)) else NotImplemented

    def __abs__(self):
        return _nl.hypot(self.real, self.imag).item()


def _quotient(a, b):
    """``a / b`` by Smith's method, as Python's."""
    if abs(b.real) >= abs(b.imag):
        ratio = b.imag / b.real
        denominator = b.real + b.imag * ratio
        return Complex((a.real + a.imag * ratio) / denominator, (a.imag - a.real * ratio) / denominator)
    ratio = b.real / b.imag
    denominator = b.real * ratio + b.imag
    return Complex((a.real * ratio + a.imag) / denominator, (a.imag * ratio - a.real) / denominator)


def number_of(x):
    """`x`, a :class:`Complex` where it is complex and the reproducible mode is on; the numbers of a nested list likewise."""
    if not _nl.reproducible():
        return x
    if isinstance(x, list):
        return [number_of(value) for value in x]
    return Complex(x) if isinstance(x, complex) else x


def total_of(values):
    """The sum of numbers from 0.0, one after the other in the reproducible mode, else as this Python's ``sum``."""
    if not _nl.reproducible():
        return sum(values, 0.0)
    total = 0.0
    for value in values:
        total = total + value
    return total
