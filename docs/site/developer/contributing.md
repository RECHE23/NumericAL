# Contributing

## Report a wrong answer

A wrong answer is the most useful report there is. Give the input, what you expected and where that expectation comes from (NumPy, SciPy, a
formula), in [an issue](https://github.com/RECHE23/NumericAL/issues). For a vulnerability, follow
[SECURITY.md](https://github.com/RECHE23/NumericAL/blob/main/SECURITY.md) instead.

## Build it

The library needs a C++20 compiler and nothing else. The tests and the tools need
[SciForge](https://github.com/RECHE23/sciforge) checked out beside it:

```sh
git clone https://github.com/RECHE23/NumericAL
git clone https://github.com/RECHE23/sciforge
cd NumericAL
make test           # the C++ suite
make python-test    # the Python package, built in place, against NumPy
```

## What a change must pass

| Before | Run | What it checks |
| --- | --- | --- |
| a commit | `make check-commit` | the format, and the suite at 100 % coverage |
| a push | `make check-push` | the above, GCC and Clang, the sanitizers, the lint, the documentation, the Python suite and its stubs |
| a release | `make check-release` | the above, the timings against the last release, and the fuzzers against NumPy and SciPy |

Two rules shape most reviews. An element is summed in one order, and a faster order that moves the bits is not taken. And a check is shown to
fail once, on purpose, before its green counts.

The conventions are in [CONTRIBUTING.md](https://github.com/RECHE23/NumericAL/blob/main/CONTRIBUTING.md).

## Work on this site

```sh
make docs-site         # build/site/html/index.html
make docs-site-gate    # what CI runs: every warning fatal, every public name documented, every example run
```

The pages are in `docs/site`. The home page takes its examples from `snippets`, which the gate runs, its timings from `BENCHMARKS.md`, and its
menu from `contents.md`.
