# Coming from NumPy

Change the import and most of a numerical program runs as it is: the names, the arguments, the broadcasting and the promotion of dtypes
are NumPy's.

```pycon
>>> import numerical as np
>>> x = np.linspace(0.0, 1.0, 5)
>>> np.sum(x**2)
numerical.Tensor(1.875, dtype=float64)
>>> a = np.asarray([[2.0, 1.0], [1.0, 3.0]])
>>> np.round(np.linalg.solve(a, [3.0, 5.0]), 12)
numerical.Tensor([0.8, 1.4], dtype=float64)
```

You need not change everything at once. Every function takes NumPy's arrays, and NumPy reads a `Tensor` where it lies:

```pycon
>>> import numpy
>>> values = np.eigh(numpy.array([[2.0, 1.0], [1.0, 2.0]]))[0]
>>> bool(numpy.allclose(numpy.asarray(values), [1.0, 3.0]))
True
```

## What to look at in your code

**Assignments.** A `Tensor` cannot be changed: `t[i] = x` raises, and `t += x` makes a new one. Build the
result instead, with `where`, `concatenate` or an expression. Code that fills an array element by element is better left in NumPy, its
array then given to a function here.

**Numbers.** A full reduction or an index into every axis answers a `Tensor` of shape `()`, not a `numpy.float64`. It adds, compares, prints
and formats as its number; `isinstance(x, float)` is false, and `x.item()` is the Python number.

**Dtypes.** `bool`, `int64`, `float32`, `float64`, `complex64` and `complex128`. A smaller integer is read as `int64`; `float16`, strings,
dates and object arrays are refused, and stay NumPy's.

**Errors.** A matrix that holds a NaN or an infinity raises `LinAlgError` instead of giving NaN factors. It is NumPy's `LinAlgError` too
where NumPy is loaded, so an `except` you have catches it.

**Random numbers and files.** There is no `random` module and no `save` or `load`: draw and read with NumPy, compute here.

The full list is in {doc}`differences`.

## Is it worth the change?

It is where you want one of these: the same bits whatever the number of threads; an environment without a BLAS to choose or to ship;
SciPy's linear algebra without its size; Python without the GIL; or the time that {doc}`../performance` shows on decompositions. For
elementwise work on small arrays, NumPy is as good a choice.
