# Versions and stability

Versions follow the calendar: `2027.1.0` is the first release of January 2027, `2027.1.1` the second.

- **The first release of a month** may change behaviour your code relies on. Each such change is listed under *Breaking* in the
  [changelog](https://github.com/RECHE23/NumericAL/blob/main/CHANGELOG.md) and, since December 2026, announced a month ahead by a warning
  wherever one can be given. An answer that NumPy or SciPy has itself corrected is taken from them without that month.
- **The others** add, fix and speed up.

To keep a program on compatible versions, bound it by the month: `numeric-al>=2027.1,<2027.2`.

## What is stable

| | Stable | Not stable |
| --- | --- | --- |
| Python | the names in `numerical.__all__` and in its modules' | the kernels' names (`gemm_path`, `limit_gemm_path`, `get_config`) |
| C++ | the names of `numerical` that `<numerical/numerical.hpp>` brings in | `numerical::detail`, the `NUMERICAL_*` macros, the list of the headers |
| BLAS | | `numerical_blas`, still experimental |

## What about the last bits?

With one version, the same input gives the same bits on any number of threads. From one version to the next they may move, where a kernel
becomes faster or a function more accurate; the changelog says so under *Changed*. To keep results to the bit over time, pin the exact
version.

The full policy is in [RELEASING.md](https://github.com/RECHE23/NumericAL/blob/main/RELEASING.md).
