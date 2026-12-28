# Performance

NumericAL is timed against the BLAS and LAPACK that NumPy ships. Each library runs alone in its process with all its threads, every answer
is checked before it is timed, and the figures are medians over several processes. Below 1, NumericAL is the faster.

## On an Apple processor, against Accelerate

```{bench-table} Apple M1 Pro
```

## On an Intel processor, against OpenBLAS

```{bench-table} Intel i5-8500
```

## Reading the tables

- **Decompositions gain with the order.** They run in blocks on the library's own matrix product; from order 512 most take less time than
  LAPACK's on an Apple processor, and about the same on Intel.
- **Small products lose to Accelerate**, whose coprocessor starts at little cost. `solve` on Intel is behind OpenBLAS from order 128.
- **At small orders the call itself is a sizable part of the time**, in NumPy as here. A stack of small matrices given in one call avoids it.
- **The same bits cost something.** Each element of a product is summed in one order whatever the kernel; a faster order that would move the
  last bits is not taken.

## Against your own code

Time it on your matrices: the ratio depends on the processor, the order and the dtype. To repeat these tables, from a checkout:

```sh
make bench-linalg     # the tables above, each library alone
make bench-fuzz       # drawn cases: the spread of the ratios instead of a few chosen ones
```

The machines, the versions, the method, `float32`, Eigen from C++ and the history are in
[BENCHMARKS.md](https://github.com/RECHE23/NumericAL/blob/main/BENCHMARKS.md).
