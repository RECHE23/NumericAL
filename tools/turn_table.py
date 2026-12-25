"""The digits of include/numerical/own_math.hpp's turn_digits: a 0, then 1/(2π) after its point, 32 bits an element, from π by
Machin's formula in integers, printed as the header holds them."""

BITS = 32 * 40
GUARD = 64


def inverse_arctangent(n):
    """atan(1/`n`) in units of 2^−(BITS + GUARD)."""
    term = (1 << (BITS + GUARD)) // n
    total, k = term, 1
    while term:
        term //= n * n
        k += 2
        total += -(term // k) if k % 4 == 3 else term // k
    return total


def main():
    pi = 4 * (4 * inverse_arctangent(5) - inverse_arctangent(239))
    turn = (1 << (2 * (BITS + GUARD))) // (2 * pi) >> GUARD
    digits = [0] + [(turn >> (BITS - 32 * (k + 1))) & 0xFFFFFFFF for k in range(40)]
    for first in range(1, 41, 8):
        print(", ".join(f"0x{digit:08x}U" for digit in digits[first:first + 8]) + ",")


if __name__ == "__main__":
    main()
