/*!
 * \file tensor_ops.hpp
 * \brief Element-wise arithmetic with NumPy's broadcasting, reductions, reshaping and creation of tensors.
 *
 * Two shapes broadcast as NumPy's do: aligned on their last axes, each pair of extents equal or one of them
 * 1 (a missing leading axis counts as 1), the result taking the larger. A sum adds by pairwise halving, as
 * NumPy's reference algorithm does (NumPy's vector builds group the terms their own way, so the last bits
 * can differ by platform): its rounding error grows with the logarithm of the count instead of the count. A maximum or
 * a minimum is defined for an ordered scalar only, and an empty reduction without an identity throws.
 */
#ifndef NUMERICAL_TENSOR_OPS_HPP
#define NUMERICAL_TENSOR_OPS_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "complex_math.hpp"
#include "elementary.hpp"
#include "simd.hpp"
#include "tensor.hpp"

namespace numerical {

  namespace detail {


    //! \brief The extents and strides that walk a tensor of \p shape with axis \p axis taken out: `outer`
    //!        positions before it, `inner` after it, the axis itself `extent` long at stride `inner`.
    struct axis_walk
    {
      std::size_t outer;  //!< The product of the extents before the axis.
      std::size_t extent; //!< The axis' extent.
      std::size_t inner;  //!< The product of the extents after the axis.
    };

    //! \brief \ref axis_walk of \p shape along \p axis; `outer` and `inner` 0 where the result is empty.
    //!        \throws dimension_error If \p axis is not an axis, or the result's elements overflow.
    [[nodiscard]] inline axis_walk walk_along(const std::vector<std::size_t>& shape,
                                              std::size_t                     axis)
    {
      if (axis >= shape.size()) {
        throw dimension_error("axis " + std::to_string(axis) + " is out of bounds for a tensor of rank "
                              + std::to_string(shape.size()));
      }
      const auto before {shape.begin() + static_cast<std::ptrdiff_t>(axis)};
      axis_walk  walk   {.outer = 1, .extent = shape[axis], .inner = 1};
      // The result's elements, the axis taken out: none (and no line walked) where a kept extent is 0, whatever
      // the others; else their product, checked, which the outer and inner parts then divide.
      if (std::find(shape.begin(), before, std::size_t {0}) != before || std::find(before + 1, shape.end(), std::size_t {0}) != shape.end()) {
        walk.outer = 0;
        walk.inner = 0;
        return walk;
      }
      walk.outer = detail::element_count(shape.begin(), before);
      walk.inner = detail::element_count(before + 1, shape.end());
      static_cast<void>(detail::checked_mul(walk.outer, walk.inner));
      return walk;
    }

    //! \brief `x · y + z`: one fused multiply-add where \p fused, else the product rounded first (statements apart, so
    //!        no compiler contracts them).
    template <std::floating_point R>
    [[nodiscard]] R numpy_muladd(R    x,
                                 R    y,
                                 R    z,
                                 bool fused)
    {
      if (fused) {
        return std::fma(x, y, z);
      }
      const R product {x * y};
      return product + z;
    }

    /*!
     * \brief `a · b` of complex numbers as NumPy's array loop computes it: `ai·bi` and `ai·br` rounded, then
     *        `ar·br − ai·bi` and `ar·bi + ai·br`, each by a fused multiply-add where \p fused (NumPy's vectors on arm64
     *        and on x86-64 with FMA), else each product rounded first. No recovery of an infinity from a NaN, as
     *        `std::complex`'s (C Annex G) makes: `1j · (inf + inf·j)` is NaN, `(1e308 + 1e308j) · (1e308 − 1e308j)`
     *        `inf + inf·j` when fused.
     */
    template <split_complex C>
    [[nodiscard]] C numpy_multiply(const C& a,
                                   const C& b,
                                   bool     fused)
    {
      using R = typename C::value_type;
      const R ii {rounded_alone(a.imag() * b.imag())};
      const R ir {rounded_alone(a.imag() * b.real())};
      return C {numpy_muladd(a.real(), b.real(), -ii, fused), numpy_muladd(a.real(), b.imag(), ir, fused)};
    }

    //! \brief `a · b` of complex numbers as NumPy's reduction loop computes it where MSVC contracts it (its Windows
    //!        wheels from 2.5): `ai·bi` and `ar·bi` rounded, then `ar·br − ai·bi` and `ai·br + ar·bi` each one fused
    //!        multiply-add (the imaginary part's other product fused than in \ref numpy_multiply).
    template <split_complex C>
    [[nodiscard]] C numpy_multiply_late(const C& a,
                                        const C& b)
    {
      using R = typename C::value_type;
      const R ii {a.imag() * b.imag()};
      const R ri {a.real() * b.imag()};
      return C {std::fma(a.real(), b.real(), -ii), std::fma(a.imag(), b.real(), ri)};
    }

    //! \brief \p x divided by +0, as IEEE divides it, spelled out: a NaN for a zero or a NaN, else an infinity of
    //!        \p x's sign (a division by a zero the compiler sees is MSVC's C4723 under /WX).
    template <std::floating_point R>
    [[nodiscard]] R divided_by_zero(R x) noexcept
    {
      if (x == R {0} || std::isnan(x)) {
        return std::numeric_limits<R>::quiet_NaN();
      }
      return std::copysign(std::numeric_limits<R>::infinity(), x);
    }

    /*!
     * \brief `a / b` of complex numbers as NumPy's array loop computes it: Smith's division by the larger part of
     *        \p b (an exact zero divided part by part, to an infinity or a NaN), each `x + y·z` of it one fused
     *        multiply-add where \p fused (NumPy's build contracts them on arm64, not on x86-64).
     */
    template <split_complex C>
    [[nodiscard]] C numpy_divide(const C& a,
                                 const C& b,
                                 bool     fused)
    {
      using R = typename C::value_type;
      const R real_part      {detail::libm::abs(b.real())};
      const R imaginary_part {detail::libm::abs(b.imag())};
      if (real_part >= imaginary_part) {
        if (real_part == R {0}) { // the imaginary part's magnitude no larger: a zero too
          return C {divided_by_zero(a.real()), divided_by_zero(a.imag())};
        }
        const R ratio {b.imag() / b.real()};
        const R scale {R {1} / numpy_muladd(b.imag(), ratio, b.real(), fused)};
        return C {numpy_muladd(a.imag(), ratio, a.real(), fused) * scale, numpy_muladd(-a.real(), ratio, a.imag(), fused) * scale};
      }
      const R ratio {b.real() / b.imag()};
      const R scale {R {1} / numpy_muladd(b.real(), ratio, b.imag(), fused)};
      return C {numpy_muladd(a.real(), ratio, a.imag(), fused) * scale, numpy_muladd(a.imag(), ratio, -a.real(), fused) * scale};
    }

    /*!
     * \brief NumPy's complex reciprocal `1 / x` (its `reciprocal`, the loop `x ** -1` takes): the ratio of the smaller
     *        part to the larger, `d` the larger plus the smaller times it (one fused multiply-add where \p fused), then
     *        `1 / d` and `−ratio / d` — not \ref numpy_divide's quotient of 1. Of a zero, an infinity and a NaN, as NumPy 2.6's
     *        (two NaNs before it).
     */
    template <split_complex C>
    [[nodiscard]] C numpy_reciprocal(const C& x,
                                     bool     fused)
    {
      using R = typename C::value_type;
      if (detail::libm::abs(x.imag()) <= detail::libm::abs(x.real())) {
        if (x.real() == R {0}) {
          return C {std::numeric_limits<R>::infinity(), std::numeric_limits<R>::quiet_NaN()};
        }
        const R ratio {x.imag() / x.real()};
        const R d     {numpy_muladd(x.imag(), ratio, x.real(), fused)};
        return C {R {1} / d, -ratio / d};
      }
      const R ratio {x.real() / x.imag()};
      const R d     {numpy_muladd(x.real(), ratio, x.imag(), fused)};
      return C {ratio / d, R {-1} / d};
    }

#if defined(__APPLE__)
    //! \brief A C `double _Complex` as the Apple ABIs pass it (arm64's and x86-64's): two doubles, as this struct.
    struct c_complex_double {
      double re; //!< The real part.
      double im; //!< The imaginary part.
    };

    //! \brief A C `float _Complex` likewise.
    struct c_complex_float {
      float re; //!< The real part.
      float im; //!< The imaginary part.
    };

    // The C library's `cpow` and `cpowf` under names of their own (C++ has no `_Complex`), their symbols bound by label.
    extern "C" c_complex_double c_library_cpow(c_complex_double base,
                                               c_complex_double exponent) __asm__ ("_cpow");
    extern "C" c_complex_float  c_library_cpowf(c_complex_float base,
                                                c_complex_float exponent) __asm__ ("_cpowf");

    //! \brief `a ** b` by the C library's `cpow`, which NumPy calls, where libc++'s `std::pow` computes `exp(b log a)`
    //!        itself and strays from it by a few units in the last place (half of random bases, to 1.8e-15).
    [[nodiscard]] inline std::complex<double> library_power(const std::complex<double>& a,
                                                            const std::complex<double>& b) noexcept
    {
      const c_complex_double z {c_library_cpow({a.real(), a.imag()}, {b.real(), b.imag()})};
      return {z.re, z.im};
    }

    //! \brief \ref library_power of `float`s, by `cpowf`.
    [[nodiscard]] inline std::complex<float> library_power(const std::complex<float>& a,
                                                           const std::complex<float>& b) noexcept
    {
      const c_complex_float z {c_library_cpowf({a.real(), a.imag()}, {b.real(), b.imag()})};
      return {z.re, z.im};
    }

#else
    //! \brief `a ** b` by `std::pow`: libstdc++'s calls the C library's `cpow`, which NumPy calls (the same bits under
    //!        glibc); MSVC's is its own.
    template <split_complex C>
    [[nodiscard]] C library_power(const C& a,
                                  const C& b)
    {
      return std::pow(a, b);
    }

#endif

    /*!
     * \brief NumPy's complex power `a ** b` (npymath's `npy_cpow`): 1 for a zero exponent, 0 or NaN for a zero base;
     *        an integer exponent below 100 in magnitude by products (\ref numpy_multiply, from 1 past the cubes) and,
     *        when negative, the quotient of 1 by them (\ref numpy_divide), each fused where \p fused; any other by the
     *        C library's `cpow`, as NumPy (\ref library_power).
     */
    template <split_complex C>
    [[nodiscard]] C numpy_power(const C& a,
                                const C& b,
                                bool     fused)
    {
      using R = typename C::value_type;
      if (b.real() == R {0} && b.imag() == R {0}) {
        return C {R {1}, R {0}};
      }
      if (a.real() == R {0} && a.imag() == R {0}) {
        if (b.real() > R {0}) {
          return C {R {0}, R {0}};
        }
        return C {std::numeric_limits<R>::quiet_NaN(), std::numeric_limits<R>::quiet_NaN()};
      }
      if (b.imag() != R {0} || !(b.real() > R {-100} && b.real() < R {100}) || std::trunc(b.real()) != b.real()) {
        return reproducible() ? tensor_power(a, b) : library_power(a, b);
      }
      const auto n {static_cast<int>(b.real())};
      if (n == 1) {
        return a;
      }
      if (n == 2) {
        return numpy_multiply(a, a, fused);
      }
      if (n == 3) {
        return numpy_multiply(a, numpy_multiply(a, a, fused), fused);
      }
      const auto magnitude {static_cast<unsigned>(n < 0 ? -n : n)};
      C          product   {R {1}, R {0}};
      C          power     {a};
      for (unsigned bit {1U};; bit <<= 1U) { // the binary powers of a, those of the exponent's bits multiplied in
        if ((magnitude & bit) != 0U) {
          product = numpy_multiply(product, power, fused);
        }
        if (magnitude < (bit << 1U)) {
          break;
        }
        power = numpy_multiply(power, power, fused);
      }
      if (n < 0) {
        return numpy_divide(C {R {1}, R {0}}, product, fused);
      }
      return product;
    }

    //! \brief `x / y` of two elements: `std::divides`.
    template <typename T>
    struct element_quotient : std::divides<T>
    {};

    //! \brief `x / y` of two complex numbers of `float` or `double`: \ref tensor_quotient.
    template <split_complex T>
    struct element_quotient<T>
    {
      //! \brief `x / y`.
      [[nodiscard]] T operator()(const T& x,
                                 const T& y) const
      {
        return tensor_quotient(x, y);
      }
    };

    //! \brief `x ** y` of two elements, as `std::pow` gives it.
    template <typename T>
    [[nodiscard]] T element_power(const T& x,
                                  const T& y)
    {
      return static_cast<T>(detail::libm::pow(x, y));
    }

    //! \brief `x ** y` of two complex numbers of `float` or `double`: \ref tensor_power.
    template <split_complex T>
    [[nodiscard]] T element_power(const T& x,
                                  const T& y)
    {
      return tensor_power(x, y);
    }

    //! \brief The square root of a scalar, as `std::sqrt` gives it.
    template <typename T>
    [[nodiscard]] T root(const T& x)
    {
      return static_cast<T>(std::sqrt(x));
    }

    //! \brief The square root of a complex number of `float` or `double`: \ref complex_sqrt.
    template <split_complex T>
    [[nodiscard]] T root(const T& x)
    {
      return complex_sqrt(x);
    }

    /*!
     * \brief The function \p into (one of the `*_into` of doubles) of every one of the row-major floats at \p data, of
     *        shape \p shape: each piece of 512 converted to doubles on the stack, \p into of them, each rounded back
     *        once. The double within 0.51 of its ulp, the float is within half of its own and 2⁻²⁸ more, where the C
     *        library's float functions are within one or two; and the doubles' vectors are faster than its scalar
     *        calls (glibc's `sinhf` 4.4 times the doubles' `sinh`, `atanf` 3.5, `log1pf` 2.9).
     */
    template <typename Into>
    [[nodiscard]] tensor<float> through_doubles(const float*                    data,
                                                const std::vector<std::size_t>& shape,
                                                Into                            into)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<float>     out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     constexpr std::size_t   piece {512};
                     std::array<double, piece> wide {};
                     std::array<double, piece> image {};
                     const std::size_t       last {std::min(count, (c + 1) * elementwise_chunk)};
                     for (std::size_t first {c * elementwise_chunk}; first < last; first += piece) {
                       const std::size_t size {std::min(piece, last - first)};
                       std::copy_n(data + first, size, wide.begin());
                       into(wide.data(), image.data(), size);
                       std::transform(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(size), out.data() + first,
                                      [](double y) { return static_cast<float>(y); });
                     }
                   });
      return tensor<float> {shape, std::move(out)};
    }

    //! \brief `exp` of a scalar, as `std::exp` gives it.
    template <typename T>
    [[nodiscard]] T elementary_exp(const T& x)
    {
      return static_cast<T>(detail::libm::exp(x));
    }

#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
    /*!
     * \brief Whether `exp` of a `double` takes \ref table_exp where it might not: on an x86-64 processor with FMA alone
     *        (without, `std::fma` is a call to the C library's, which made it a hundred times slower than `std::exp`),
     *        and never under MSVC, whose `std::fma` is a call; on any in the reproducible
     *        mode. Elsewhere `std::fma` is an instruction.
     */
    [[nodiscard]] inline bool exp_by_table() noexcept
    {
      if (reproducible()) {
        return true;
      }
#  if defined(_MSC_VER) && !defined(__clang__)
      return false;
#  else
      return cpu_features().avx2_fma;
#  endif
    }

#endif

    //! \brief `exp` of a `double`, as \ref exp_into gives it: \ref table_exp, or `std::exp` below
    //!        \ref exp_normal_bound (and throughout where `exp_by_table` says no).
    [[nodiscard]] inline double elementary_exp(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::exp(x);
      }
#endif
      return x < exp_normal_bound ? detail::libm::exp(x) : table_exp(x);
    }

    /*!
     * \brief `exp` of the \p count doubles at \p in into \p out, each \ref elementary_exp's: \ref table_exp in vectors
     *        (with the FMA instructions on an x86-64 processor, \ref run_fused), then `std::exp` where the result is
     *        subnormal or zero, below \ref exp_normal_bound, which the table's two scalings would round twice;
     *        `std::exp` throughout where `exp_by_table` says no.
     */
    inline void exp_into(const double* in,
                         double*       out,
                         std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::exp(x); });
        return;
      }
#endif
      // std::exp only where a value is below the bound, behind a branch: where it sets no errno (macOS), a compiler
      // may else evaluate it on every element and keep the few it needs (Apple's Clang 16: 10⁶ values 1.9 → 7.6 ms)
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        const float64x2_t x {vld1q_f64(in + i)};
        vst1q_f64(out + i, table_exp(x));
        if (vminnmvq_f64(x) < exp_normal_bound) { // the lesser number, past a NaN
          for (std::size_t k {i}; k < i + 2; ++k) {
            if (in[k] < exp_normal_bound) {
              out[k] = detail::libm::exp(in[k]);
            }
          }
        }
      }
      if (i < count) {
        out[i] = elementary_exp(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_exp(in[i]);
        }
      });
#  if defined(__clang__)
#    pragma clang loop vectorize(disable)
#  endif
      for (std::size_t i {0}; i < count; ++i) {
        if (in[i] < exp_normal_bound) {
          out[i] = detail::libm::exp(in[i]);
        }
      }
#endif
    }

    //! \brief `expm1` of a scalar, as `std::expm1` gives it.
    template <typename T>
    [[nodiscard]] T elementary_expm1(const T& x)
    {
      return static_cast<T>(detail::libm::expm1(x));
    }

    //! \brief `expm1` of a `double`, as \ref expm1_into gives it: \ref table_expm1, or `std::expm1` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_expm1(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::expm1(x);
      }
#endif
      return table_expm1(x);
    }

    //! \brief `expm1` of the \p count doubles at \p in into \p out, each \ref elementary_expm1's: \ref table_expm1 in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::expm1` throughout where
    //!        `exp_by_table` says no.
    inline void expm1_into(const double* in,
                           double*       out,
                           std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::expm1(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_expm1(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_expm1(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_expm1(in[i]);
        }
      });
#endif
    }

    //! \brief `expm1` of every one of the row-major scalars at \p data, of shape \p shape: `std::expm1` of each.
    template <typename T>
    [[nodiscard]] tensor<T> expm1_of(const T*                        data,
                                     const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_expm1(x); });
    }

    //! \brief `expm1` of every one of the row-major doubles at \p data, of shape \p shape: \ref expm1_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> expm1_of(const double*                   data,
                                                 const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     expm1_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `expm1` of a `float`, as \ref expm1_of gives it: \ref elementary_expm1 of the `double`, rounded once.
    [[nodiscard]] inline float elementary_expm1(float x)
    {
      return static_cast<float>(elementary_expm1(static_cast<double>(x)));
    }

    //! \brief `expm1` of every one of the row-major floats at \p data, of shape \p shape: \ref expm1_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> expm1_of(const float*                    data,
                                                const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &expm1_into);
    }

    //! \brief `atan` of a scalar, as `std::atan` gives it.
    template <typename T>
    [[nodiscard]] T elementary_atan(const T& x)
    {
      return static_cast<T>(detail::libm::atan(x));
    }

    //! \brief `atan` of a `double`, as \ref atan_into gives it: \ref table_atan, or `std::atan` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_atan(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::atan(x);
      }
#endif
      return table_atan(x);
    }

    //! \brief `atan` of the \p count doubles at \p in into \p out, each \ref elementary_atan's: \ref table_atan in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::atan` throughout where
    //!        `exp_by_table` says no.
    inline void atan_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::atan(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_atan(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_atan(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_atan(in[i]);
        }
      });
#endif
    }

    //! \brief `atan` of every one of the row-major scalars at \p data, of shape \p shape: `std::atan` of each.
    template <typename T>
    [[nodiscard]] tensor<T> atan_of(const T*                        data,
                                    const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_atan(x); });
    }

    //! \brief `atan` of every one of the row-major doubles at \p data, of shape \p shape: \ref atan_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> atan_of(const double*                   data,
                                                const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     atan_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `atan` of a `float`, as \ref atan_of gives it: \ref elementary_atan of the `double`, rounded once.
    [[nodiscard]] inline float elementary_atan(float x)
    {
      return static_cast<float>(elementary_atan(static_cast<double>(x)));
    }

    //! \brief `atan` of every one of the row-major floats at \p data, of shape \p shape: \ref atan_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> atan_of(const float*                    data,
                                               const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &atan_into);
    }

    //! \brief `sinh` of a scalar, as `std::sinh` gives it.
    template <typename T>
    [[nodiscard]] T elementary_sinh(const T& x)
    {
      return static_cast<T>(detail::libm::sinh(x));
    }

    //! \brief `sinh` of a `double`, as \ref sinh_into gives it: \ref table_sinh, or `std::sinh` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_sinh(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::sinh(x);
      }
#endif
      return table_sinh(x);
    }

    //! \brief `sinh` of the \p count doubles at \p in into \p out, each \ref elementary_sinh's: \ref table_sinh in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::sinh` throughout where
    //!        `exp_by_table` says no.
    inline void sinh_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::sinh(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_sinh(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_sinh(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_sinh(in[i]);
        }
      });
#endif
    }

    //! \brief `sinh` of every one of the row-major scalars at \p data, of shape \p shape: `std::sinh` of each.
    template <typename T>
    [[nodiscard]] tensor<T> sinh_of(const T*                        data,
                                    const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_sinh(x); });
    }

    //! \brief `sinh` of every one of the row-major doubles at \p data, of shape \p shape: \ref sinh_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> sinh_of(const double*                   data,
                                                const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     sinh_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `sinh` of a `float`, as \ref sinh_of gives it: \ref elementary_sinh of the `double`, rounded once.
    [[nodiscard]] inline float elementary_sinh(float x)
    {
      return static_cast<float>(elementary_sinh(static_cast<double>(x)));
    }

    //! \brief `sinh` of every one of the row-major floats at \p data, of shape \p shape: \ref sinh_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> sinh_of(const float*                    data,
                                               const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &sinh_into);
    }

    //! \brief `cosh` of a scalar, as `std::cosh` gives it.
    template <typename T>
    [[nodiscard]] T elementary_cosh(const T& x)
    {
      return static_cast<T>(detail::libm::cosh(x));
    }

    //! \brief `cosh` of a `double`, as \ref cosh_into gives it: \ref table_cosh, or `std::cosh` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_cosh(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::cosh(x);
      }
#endif
      return table_cosh(x);
    }

    //! \brief `cosh` of the \p count doubles at \p in into \p out, each \ref elementary_cosh's: \ref table_cosh in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::cosh` throughout where
    //!        `exp_by_table` says no.
    inline void cosh_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::cosh(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_cosh(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_cosh(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_cosh(in[i]);
        }
      });
#endif
    }

    //! \brief `cosh` of every one of the row-major scalars at \p data, of shape \p shape: `std::cosh` of each.
    template <typename T>
    [[nodiscard]] tensor<T> cosh_of(const T*                        data,
                                    const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_cosh(x); });
    }

    //! \brief `cosh` of every one of the row-major doubles at \p data, of shape \p shape: \ref cosh_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> cosh_of(const double*                   data,
                                                const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     cosh_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `cosh` of a `float`, as \ref cosh_of gives it: \ref elementary_cosh of the `double`, rounded once.
    [[nodiscard]] inline float elementary_cosh(float x)
    {
      return static_cast<float>(elementary_cosh(static_cast<double>(x)));
    }

    //! \brief `cosh` of every one of the row-major floats at \p data, of shape \p shape: \ref cosh_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> cosh_of(const float*                    data,
                                               const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &cosh_into);
    }

    //! \brief 2^x below which `exp2` is subnormal, where \ref table_exp2's two scalings would round twice.
    inline constexpr double exp2_normal_bound {-1022.0};

    //! \brief `exp2` of a scalar, as `std::exp2` gives it.
    template <typename T>
    [[nodiscard]] T elementary_exp2(const T& x)
    {
      return static_cast<T>(detail::libm::exp2(x));
    }

    //! \brief `exp2` of a `double`, as \ref exp2_into gives it: \ref table_exp2, or `std::exp2` below
    //!        \ref exp2_normal_bound (and throughout where `exp_by_table` says no).
    [[nodiscard]] inline double elementary_exp2(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::exp2(x);
      }
#endif
      return x < exp2_normal_bound ? detail::libm::exp2(x) : table_exp2(x);
    }

    /*!
     * \brief `exp2` of the \p count doubles at \p in into \p out, each \ref elementary_exp2's: \ref table_exp2 in
     *        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), then `std::exp2` below
     *        \ref exp2_normal_bound, as \ref exp_into; `std::exp2` throughout where `exp_by_table` says no.
     */
    inline void exp2_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::exp2(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        const float64x2_t x {vld1q_f64(in + i)};
        vst1q_f64(out + i, table_exp2(x));
        if (vminnmvq_f64(x) < exp2_normal_bound) { // the lesser number, past a NaN
          for (std::size_t k {i}; k < i + 2; ++k) {
            if (in[k] < exp2_normal_bound) {
              out[k] = detail::libm::exp2(in[k]);
            }
          }
        }
      }
      if (i < count) {
        out[i] = elementary_exp2(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_exp2(in[i]);
        }
      });
#  if defined(__clang__)
#    pragma clang loop vectorize(disable)
#  endif
      for (std::size_t i {0}; i < count; ++i) {
        if (in[i] < exp2_normal_bound) {
          out[i] = detail::libm::exp2(in[i]);
        }
      }
#endif
    }

    //! \brief `exp2` of every one of the row-major scalars at \p data, of shape \p shape: `std::exp2` of each.
    template <typename T>
    [[nodiscard]] tensor<T> exp2_of(const T*                        data,
                                    const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_exp2(x); });
    }

    //! \brief `exp2` of every one of the row-major doubles at \p data, of shape \p shape: \ref exp2_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> exp2_of(const double*                   data,
                                                const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     exp2_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `exp` of a complex number of `float` or `double`: \ref complex_exp.
    template <split_complex T>
    [[nodiscard]] T elementary_exp(const T& x)
    {
      return complex_exp(x);
    }

    //! \brief `log` of a scalar, as `std::log` gives it.
    template <typename T>
    [[nodiscard]] T elementary_log(const T& x)
    {
      return static_cast<T>(detail::libm::log(x));
    }

    //! \brief `log` of a complex number of `float` or `double`: \ref complex_log.
    template <split_complex T>
    [[nodiscard]] T elementary_log(const T& x)
    {
      return complex_log(x);
    }

    //! \brief \ref own_log of the \p count doubles at \p in into \p out, in vectors (with the FMA instructions on an x86-64
    //!        processor, \ref run_fused).
    inline void own_log_into(const double* in,
                             double*       out,
                             std::size_t   count)
    {
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA { own_run(in, out, count, log_kernel {natural_scale {}}); });
    }

    //! \brief \ref own_log2 of the \p count doubles at \p in into \p out, as \ref own_log_into.
    inline void own_log2_into(const double* in,
                              double*       out,
                              std::size_t   count)
    {
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA { own_run(in, out, count, log_kernel {log2_scale}); });
    }

    //! \brief \ref own_log10 of the \p count doubles at \p in into \p out, as \ref own_log_into.
    inline void own_log10_into(const double* in,
                               double*       out,
                               std::size_t   count)
    {
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA { own_run(in, out, count, log_kernel {log10_scale}); });
    }

    //! \brief \ref own_asin of the \p count doubles at \p in into \p out, as \ref own_log_into.
    inline void own_asin_into(const double* in,
                              double*       out,
                              std::size_t   count)
    {
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA { own_run(in, out, count, asin_kernel {}); });
    }

    //! \brief \ref own_asinh of the \p count doubles at \p in into \p out, as \ref own_log_into.
    inline void own_asinh_into(const double* in,
                               double*       out,
                               std::size_t   count)
    {
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA { own_run(in, out, count, asinh_kernel {}); });
    }

    //! \brief \p into, which takes doubles, over every one of the row-major reals at \p data, of shape \p shape: by chunks of
    //!        \ref elementwise_chunk among the threads, a `float`'s through doubles (\ref through_doubles).
    template <std::floating_point T,
              typename Into>
    [[nodiscard]] tensor<T> mapped_in_runs(const T*                        data,
                                           const std::vector<std::size_t>& shape,
                                           Into                            into)
    {
      if constexpr (std::is_same_v<T, float>) {
        return through_doubles(data, shape, into);
      }
      else {
        const std::size_t count  {element_count(shape.begin(), shape.end())};
        buffer<T>         out(count);
        const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
        parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                       const std::size_t first {c * elementwise_chunk};
                       into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                     });
        return tensor<T> {shape, std::move(out)};
      }
    }

    //! \brief `log1p` of a scalar, as `std::log1p` gives it.
    template <typename T>
    [[nodiscard]] T elementary_log1p(const T& x)
    {
      return static_cast<T>(detail::libm::log1p(x));
    }

    //! \brief `log1p` of a `double`, as \ref log1p_into gives it: \ref table_log1p, or `std::log1p` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_log1p(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::log1p(x);
      }
#endif
      return table_log1p(x);
    }

    //! \brief `log1p` of the \p count doubles at \p in into \p out, each \ref elementary_log1p's: \ref table_log1p in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::log1p` throughout where
    //!        `exp_by_table` says no.
    inline void log1p_into(const double* in,
                           double*       out,
                           std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::log1p(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_log1p(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_log1p(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_log1p(in[i]);
        }
      });
#endif
    }

    //! \brief `log1p` of every one of the row-major scalars at \p data, of shape \p shape: `std::log1p` of each.
    template <typename T>
    [[nodiscard]] tensor<T> log1p_of(const T*                        data,
                                     const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_log1p(x); });
    }

    //! \brief `log1p` of every one of the row-major doubles at \p data, of shape \p shape: \ref log1p_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> log1p_of(const double*                   data,
                                                 const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     log1p_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `log1p` of a `float`, as \ref log1p_of gives it: \ref elementary_log1p of the `double`, rounded once.
    [[nodiscard]] inline float elementary_log1p(float x)
    {
      return static_cast<float>(elementary_log1p(static_cast<double>(x)));
    }

    //! \brief `log1p` of every one of the row-major floats at \p data, of shape \p shape: \ref log1p_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> log1p_of(const float*                    data,
                                                const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &log1p_into);
    }

    //! \brief `sin` of a scalar, as `std::sin` gives it.
    template <typename T>
    [[nodiscard]] T elementary_sin(const T& x)
    {
      return static_cast<T>(detail::libm::sin(x));
    }

    //! \brief `sin` of a complex number of `float` or `double`: \ref complex_sin.
    template <split_complex T>
    [[nodiscard]] T elementary_sin(const T& x)
    {
      return complex_sin(x);
    }

    //! \brief `cos` of a scalar, as `std::cos` gives it.
    template <typename T>
    [[nodiscard]] T elementary_cos(const T& x)
    {
      return static_cast<T>(detail::libm::cos(x));
    }

    //! \brief `cos` of a complex number of `float` or `double`: \ref complex_cos.
    template <split_complex T>
    [[nodiscard]] T elementary_cos(const T& x)
    {
      return complex_cos(x);
    }

    //! \brief The C library's sin (\p Cosine false) or cos, `call(x)`: one class each, so that each is covered whole.
    template <bool Cosine>
    struct library_sine;

    //! \brief \ref library_sine's sin.
    template <>
    struct library_sine<false>
    {
      //! \brief `std::sin(x)`.
      [[nodiscard]] static double call(double x)
      {
        return std::sin(x);
      }
    };

    //! \brief \ref library_sine's cos.
    template <>
    struct library_sine<true>
    {
      //! \brief `std::cos(x)`.
      [[nodiscard]] static double call(double x)
      {
        return std::cos(x);
      }
    };

    //! \brief \ref library_sine, or \ref own_sine in the reproducible mode: past \ref sine_reduction_bound.
    template <bool Cosine>
    [[nodiscard]] double far_sine(double x)
    {
      return reproducible() ? libm::own<&own_sine<Cosine>>(x) : library_sine<Cosine>::call(x);
    }

    //! \brief sin (\p Cosine false) or cos of a `double` that a float holds: \ref reduced_sine to \ref
    //!        sine_reduction_bound, the C library's past it (and for an infinity or a NaN).
    template <bool Cosine>
    [[nodiscard]] double float_sine(double x)
    {
      if (std::fabs(x) <= sine_reduction_bound) {
        return reduced_sine<Cosine>(x);
      }
      return far_sine<Cosine>(x);
    }

    /*!
     * \brief sin (\p Cosine false) or cos of the \p count doubles at \p in, each a float's, into \p out, each \ref
     *        float_sine's: \ref reduced_sine in vectors (with the FMA instructions on an x86-64 processor, \ref
     *        run_fused), then the C library's past \ref sine_reduction_bound, behind a branch; the C library's
     *        throughout where `exp_by_table` says no.
     */
    template <bool Cosine>
    void float_sines_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return library_sine<Cosine>::call(x); });
        return;
      }
#endif
      unsigned far {0};
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = reduced_sine<Cosine>(in[i]);
          far   |= static_cast<unsigned>(!(std::fabs(in[i]) <= sine_reduction_bound));
        }
      });
      if (far != 0U) {
        for (std::size_t i {0}; i < count; ++i) {
          if (!(std::fabs(in[i]) <= sine_reduction_bound)) {
            out[i] = far_sine<Cosine>(in[i]);
          }
        }
      }
    }

    //! \brief sin (\p Cosine false) or cos of a `double`, as \ref double_sines_into gives it: \ref table_sine to \ref
    //!        sine_reduction_bound, the C library's past it (and for an infinity or a NaN) and where `exp_by_table` says
    //!        no.
    template <bool Cosine>
    [[nodiscard]] double double_sine(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return library_sine<Cosine>::call(x);
      }
#endif
      if (std::fabs(x) <= sine_reduction_bound) {
        return table_sine<Cosine>(x);
      }
      return far_sine<Cosine>(x);
    }

    /*!
     * \brief sin (\p Cosine false) or cos of the \p count doubles at \p in into \p out, each \ref double_sine's:
     *        \ref table_sine to \ref sine_reduction_bound (with the FMA instructions on an x86-64 processor,
     *        \ref run_fused), the C library's past it, element by element (the table's then the library's over every
     *        element past it took 1.4 times the library's alone: 10⁶ values to ±10⁷, 12 → 17 ms); the C library's
     *        throughout where `exp_by_table` says no.
     */
    template <bool Cosine>
    void double_sines_into(const double* in,
                           double*       out,
                           std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return library_sine<Cosine>::call(x); });
        return;
      }
#endif
      if (reproducible()) {
        std::transform(in, in + count, out, [](double x) { return libm::own<&own_sine<Cosine>>(x); });
        return;
      }
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = std::fabs(in[i]) <= sine_reduction_bound ? table_sine<Cosine>(in[i]) : library_sine<Cosine>::call(in[i]);
        }
      });
    }

    //! \brief `sin` of a `double`, as \ref double_sines_into gives it (\ref double_sine).
    [[nodiscard]] inline double elementary_sin(double x)
    {
      return double_sine<false>(x);
    }

    //! \brief `cos` of a `double`, as \ref double_sines_into gives it (\ref double_sine).
    [[nodiscard]] inline double elementary_cos(double x)
    {
      return double_sine<true>(x);
    }

    //! \brief `sin` of a `float`, as \ref float_sines_into gives it: \ref float_sine of the `double`, rounded once.
    [[nodiscard]] inline float elementary_sin(float x)
    {
      return static_cast<float>(float_sine<false>(static_cast<double>(x)));
    }

    //! \brief `cos` of a `float`, as \ref float_sines_into gives it: \ref float_sine of the `double`, rounded once.
    [[nodiscard]] inline float elementary_cos(float x)
    {
      return static_cast<float>(float_sine<true>(static_cast<double>(x)));
    }

    //! \brief `sin` of every one of the row-major scalars at \p data, of shape \p shape: `std::sin` of each.
    template <typename T>
    [[nodiscard]] tensor<T> sin_of(const T*                        data,
                                   const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_sin(x); });
    }

    //! \brief `sin` of every one of the row-major floats at \p data, of shape \p shape: \ref float_sines_into of them
    //!        as doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> sin_of(const float*                    data,
                                              const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &float_sines_into<false>);
    }

    //! \brief `sin` of every one of the row-major doubles at \p data, of shape \p shape: \ref double_sines_into by chunks
    //!        of \ref elementwise_chunk on the threads.
    [[nodiscard]] inline tensor<double> sin_of(const double*                   data,
                                               const std::vector<std::size_t>& shape)
    {
      const std::size_t count {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      parallel_for((count + elementwise_chunk - 1) / elementwise_chunk, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     double_sines_into<false>(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `cos` of every one of the row-major scalars at \p data, of shape \p shape: `std::cos` of each.
    template <typename T>
    [[nodiscard]] tensor<T> cos_of(const T*                        data,
                                   const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_cos(x); });
    }

    //! \brief `cos` of every one of the row-major doubles at \p data, of shape \p shape: \ref double_sines_into by chunks
    //!        of \ref elementwise_chunk on the threads.
    [[nodiscard]] inline tensor<double> cos_of(const double*                   data,
                                               const std::vector<std::size_t>& shape)
    {
      const std::size_t count {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      parallel_for((count + elementwise_chunk - 1) / elementwise_chunk, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     double_sines_into<true>(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `cos` of every one of the row-major floats at \p data, of shape \p shape: \ref float_sines_into of them
    //!        as doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> cos_of(const float*                    data,
                                              const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &float_sines_into<true>);
    }

    //! \brief `tan` of a scalar, as `std::tan` gives it.
    template <typename T>
    [[nodiscard]] T elementary_tan(const T& x)
    {
      return static_cast<T>(detail::libm::tan(x));
    }

    //! \brief `tan` of a complex number of `float` or `double`: \ref complex_tan.
    template <split_complex T>
    [[nodiscard]] T elementary_tan(const T& x)
    {
      return complex_tan(x);
    }

    //! \brief `tanh` of a scalar, as `std::tanh` gives it.
    template <typename T>
    [[nodiscard]] T elementary_tanh(const T& x)
    {
      return static_cast<T>(detail::libm::tanh(x));
    }

    //! \brief `tanh` of a complex number of `float` or `double`: \ref complex_tanh.
    template <split_complex T>
    [[nodiscard]] T elementary_tanh(const T& x)
    {
      return complex_tanh(x);
    }

    //! \brief `tanh` of a `double`, as \ref tanh_into gives it: \ref table_tanh, or `std::tanh` where `exp_by_table`
    //!        says no.
    [[nodiscard]] inline double elementary_tanh(double x)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        return detail::libm::tanh(x);
      }
#endif
      return table_tanh(x);
    }

    //! \brief `tanh` of the \p count doubles at \p in into \p out, each \ref elementary_tanh's: \ref table_tanh in
    //!        vectors (with the FMA instructions on an x86-64 processor, \ref run_fused), `std::tanh` throughout where
    //!        `exp_by_table` says no.
    inline void tanh_into(const double* in,
                          double*       out,
                          std::size_t   count)
    {
#if defined(NUMERICAL_X86_COMPILED) || (defined(_MSC_VER) && !defined(__clang__))
      if (!exp_by_table()) {
        std::transform(in, in + count, out, [](double x) { return detail::libm::tanh(x); });
        return;
      }
#endif
#ifdef NUMERICAL_EXP_NEON
      std::size_t i {0};
      for (; i + 2 <= count; i += 2) {
        vst1q_f64(out + i, table_tanh(vld1q_f64(in + i)));
      }
      if (i < count) {
        out[i] = table_tanh(in[i]);
      }
#else
      run_fused([&](std::size_t) NUMERICAL_INLINE_LAMBDA {
        for (std::size_t i {0}; i < count; ++i) {
          out[i] = table_tanh(in[i]);
        }
      });
#endif
    }

    //! \brief `tanh` of every one of the row-major scalars at \p data, of shape \p shape: \ref elementary_tanh of each.
    template <typename T>
    [[nodiscard]] tensor<T> tanh_of(const T*                        data,
                                    const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_tanh(x); });
    }

    //! \brief `tanh` of every one of the row-major doubles at \p data, of shape \p shape: \ref tanh_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> tanh_of(const double*                   data,
                                                const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     tanh_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief `tanh` of a `float`, as \ref tanh_of gives it: \ref elementary_tanh of the `double`, rounded once.
    [[nodiscard]] inline float elementary_tanh(float x)
    {
      return static_cast<float>(elementary_tanh(static_cast<double>(x)));
    }

    //! \brief `tanh` of every one of the row-major floats at \p data, of shape \p shape: \ref tanh_into of them as
    //!        doubles (\ref through_doubles).
    [[nodiscard]] inline tensor<float> tanh_of(const float*                    data,
                                               const std::vector<std::size_t>& shape)
    {
      return through_doubles(data, shape, &tanh_into);
    }

    /*!
     * \brief NumPy's complex magnitude (its `absolute`'s vector loop): the parts' magnitudes, an infinite one making
     *        both infinite and then a NaN both NaN, then the larger times `sqrt(ratio² + 1)` for the ratio of the
     *        smaller to it (0 where the larger is 0 or the smaller infinite), `ratio² + 1` one fused multiply-add
     *        where \p fused.
     */
    template <split_complex C>
    [[nodiscard]] typename C::value_type numpy_absolute(const C& x,
                                                        bool     fused)
    {
      using R = typename C::value_type;
      constexpr R inf         {std::numeric_limits<R>::infinity()};
      constexpr R nan         {std::numeric_limits<R>::quiet_NaN()};
      R           re          {detail::libm::abs(x.real())};
      R           im          {detail::libm::abs(x.imag())};
      const bool  re_infinite {re == inf};
      const bool  im_infinite {im == inf};
      if (re_infinite) {
        im = inf;
      }
      if (im_infinite) {
        re = inf;
      }
      const bool re_nan {std::isnan(re)};
      const bool im_nan {std::isnan(im)};
      if (re_nan) {
        im = nan;
      }
      if (im_nan) {
        re = nan;
      }
      const R larger  {std::max(re, im)};
      const R smaller {std::min(im, re)};
      R       ratio   {0};
      if (larger != R {0} && smaller != inf) {
        ratio = smaller / larger;
      }
      return std::sqrt(numpy_muladd(ratio, ratio, R {1}, fused)) * larger;
    }

    //! \brief Whether NumPy's complex product fuses its multiply-adds on this processor: on arm64, and on x86-64
    //!        where its AVX2 loop runs (FMA with it); elsewhere its loop rounds each product.
    [[nodiscard]] inline bool numpy_fuses_products() noexcept
    {
      if (reproducible()) {
        return false;
      }
#if defined(__aarch64__) || defined(_M_ARM64)
      return true;
#elif defined(NUMERICAL_X86_COMPILED)
      return cpu_features().avx2_fma;
#else
      return false;
#endif
    }

    //! \brief Whether NumPy's complex product fuses its multiply-adds in its scalar loop (where \ref
    //!        numpy_loop_is_scalar holds), as its PyPI wheels are built: that loop sits beside the vector one, and
    //!        clang (macOS) and MSVC (Windows) contract it where the vector loop has FMA; GCC (Linux, ISO C) does not.
    [[nodiscard]] inline bool numpy_fuses_scalar_products() noexcept
    {
      if (reproducible()) {
        return false;
      }
#if defined(__APPLE__) || defined(_WIN32)
      return numpy_fuses_products();
#else
      return false;
#endif
    }

    //! \brief Whether NumPy's complex product fuses its multiply-adds in its reduction loop (the product's loop whose
    //!        output is its own first operand: `numpy.prod` along an axis nothing follows, `numpy.cumprod` past two
    //!        elements), as its PyPI wheels are built: a scalar loop, contracted as \ref numpy_fuses_scalar_products
    //!        says (GCC's on Linux rounds each product, though its vector loop fuses).
    [[nodiscard]] inline bool numpy_fuses_reductions() noexcept
    {
      return numpy_fuses_scalar_products();
    }

    //! \brief Whether NumPy's complex quotient fuses its multiply-adds, as its PyPI wheels are built: on macOS arm64,
    //!        whose clang contracts them (FMA is arm64's baseline); not on Linux, whose GCC does not, nor on x86-64,
    //!        whose baseline has no FMA.
    [[nodiscard]] inline bool numpy_fuses_quotients() noexcept
    {
      if (reproducible()) {
        return false;
      }
#if defined(__APPLE__) && defined(__aarch64__)
      return true;
#else
      return false;
#endif
    }

    /*!
     * \brief Whether NumPy multiplies an operand of shape \p a_shape by one of \p b_shape in its scalar loop rather than
     *        its vector one: when the result is
     *        one element and an operand of rank above 0 is broadcast to a higher rank, NumPy's iterator hands its loop
     *        an output step of 0, which the vector loop refuses.
     */
    [[nodiscard]] inline bool numpy_loop_is_scalar(const std::vector<std::size_t>& a_shape,
                                                   const std::vector<std::size_t>& b_shape) noexcept
    {
      const auto        ones {[](const std::vector<std::size_t>& shape) { return std::ranges::all_of(shape, [](std::size_t e) { return e == 1; }); }};
      const std::size_t rank {std::max(a_shape.size(), b_shape.size())};
      const auto        broadcast {[rank](const std::vector<std::size_t>& shape) { return !shape.empty() && shape.size() != rank; }};
      if (!ones(a_shape) || !ones(b_shape)) {
        return false;
      }
      return broadcast(a_shape) || broadcast(b_shape);
    }

    //! \brief \ref numpy_loop_is_scalar of the shapes of \p a and \p b.
    template <typename T>
    [[nodiscard]] bool numpy_loop_is_scalar(const tensor<T>& a,
                                            const tensor<T>& b) noexcept
    {
      return numpy_loop_is_scalar(a.shape(), b.shape());
    }

    /*!
     * \brief A mean: \p value divided by the count \p n, in the wider of `T` and `double` and back to `T`, the count
     *        exact (to 2^53), as NumPy divides by its integer count; a `float`'s count rounded to a `float` past 2^24
     *        (2^24 + 1 ones averaged to 1, NumPy's 0.99999994).
     */
    template <std::floating_point T>
    [[nodiscard]] T divided_by_count(T           value,
                                     std::size_t n)
    {
      using wide = std::common_type_t<T, double>;
      return static_cast<T>(static_cast<wide>(value) / static_cast<wide>(n));
    }

    /*!
     * \brief \ref divided_by_count of a complex number of `float` or `double`, as NumPy's mean divides it: by the
     *        complex count `n + 0j`, in complex `double`, by its division (\ref numpy_divide), so a NaN part makes
     *        both NaN and each part is multiplied by the reciprocal of the count.
     */
    template <split_complex T>
    [[nodiscard]] T divided_by_count(T           value,
                                     std::size_t n)
    {
      using R = typename T::value_type;
      const std::complex<double> wide {static_cast<double>(value.real()), static_cast<double>(value.imag())};
      // Smith's division by n + 0j: a ratio of 0 and a scale of 1 / n, each product with that 0 exact, fused or not.
      const double scale              {1.0 / static_cast<double>(n)};
      const double zero               {0.0};
      return T {static_cast<R>((wide.real() + (wide.imag() * zero)) * scale), static_cast<R>((wide.imag() - (wide.real() * zero)) * scale)};
    }

    //! \brief \ref divided_by_count of any other scalar: divided by the count as a `T`.
    //!        \throws dimension_error If the count is 0: an integer has no NaN for the mean of nothing.
    template <typename T>
    [[nodiscard]] T divided_by_count(T           value,
                                     std::size_t n)
    {
      if (n == 0) {
        throw dimension_error("a mean over no element has no value in an integer type");
      }
      return value / static_cast<T>(n);
    }

    /*!
     * \brief The extreme \p value of \p count elements \p stride apart from \p first, its zero's sign settled as
     *        IEEE 754-2019's maximum and minimum settle it, and NumPy's on arm64: no zero is larger than the other, so
     *        the first met stayed; `max` gives +0 where one is among them, `min` −0, whatever their order. A NaN, or
     *        any other value, as it is.
     */
    template <std::floating_point T,
              typename Order>
    [[nodiscard]] T settled_zero(T            value,
                                 const T*     first,
                                 std::size_t  count,
                                 std::size_t  stride,
                                 const Order& larger)
    {
      if (value != T {0}) {
        return value;
      }
      const bool maximum {larger(T {1}, T {0})};
      for (std::size_t i {0}; i < count; ++i) {
        const T x {first[i * stride]};
        if (x == T {0} && std::signbit(x) != maximum) {
          return x;
        }
      }
      return value;
    }

    //! \brief \ref settled_zero of a type with one zero: \p value.
    template <typename T,
              typename Order>
    [[nodiscard]] T settled_zero(T value,
                                 const T* /*first*/,
                                 std::size_t /*count*/,
                                 std::size_t /*stride*/,
                                 const Order& /*larger*/)
    {
      return value;
    }

    //! \brief The shape with axis \p axis removed.
    [[nodiscard]] inline std::vector<std::size_t> without_axis(std::vector<std::size_t> shape,
                                                               std::size_t              axis)
    {
      shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(axis));
      return shape;
    }

    /*!
     * \brief Reduces each line of \p t along \p axis by \p reduce, which takes the line's first element,
     *        its length and its stride.
     */
    template <typename T,
              typename Reduce>
    [[nodiscard]] tensor<T> reduce_along(const tensor<T>& t,
                                         std::size_t      axis,
                                         const Reduce&    reduce)
    {
      const axis_walk walk {walk_along(t.shape(), axis)};
      buffer<T>       out(walk.outer * walk.inner);
      parallel_for(walk.outer * walk.inner, walk.extent, [&](std::size_t at) { // each line its own, on whichever thread
                     const std::size_t o {at / walk.inner};
                     const std::size_t i {at % walk.inner};
                     out[at] = reduce(t.data().data() + (o * walk.extent * walk.inner) + i, walk.extent, walk.inner);
                   });
      return tensor<T> {without_axis(t.shape(), axis), std::move(out)};
    }

    //! \brief The columns of a band that one task of \ref fold_along and \ref scan_along walks row by row.
    inline constexpr std::size_t band_columns {256};

    /*!
     * \brief Folds each line of \p t along \p axis in order, `step(running, x)` from \p init: a tensor of the result
     *        type `R`, the axis taken out. Where the lines are columns (something follows the axis), each task takes a
     *        band of up to \ref band_columns of them and walks it row by row, contiguously; each line's steps are the
     *        same, in the same order, either way.
     */
    template <typename R,
              typename T,
              typename Step>
    [[nodiscard]] tensor<R> fold_along(const tensor<T>& t,
                                       std::size_t      axis,
                                       const R&         init,
                                       const Step&      step)
    {
      const axis_walk walk {walk_along(t.shape(), axis)};
      buffer<R>       out(walk.outer * walk.inner);
      const T* const  in   {t.data().data()};
      if (walk.inner == 1) {
        parallel_for(walk.outer, walk.extent, [&](std::size_t o) {
                       R running {init};
                       for (std::size_t k {0}; k < walk.extent; ++k) {
                         running = step(running, in[(o * walk.extent) + k]);
                       }
                       out[o] = running;
                     });
        return tensor<R> {without_axis(t.shape(), axis), std::move(out)};
      }
      const std::size_t bands {(walk.inner + band_columns - 1) / band_columns};
      parallel_for(walk.outer * bands, walk.extent * band_columns, [&](std::size_t at) {
                     const std::size_t o     {at / bands};
                     const std::size_t first {(at % bands) * band_columns};
                     const std::size_t width {std::min(band_columns, walk.inner - first)};
                     const std::size_t row   {(o * walk.inner) + first}; // indexed: a buffer of bools has no data()
                     for (std::size_t w {0}; w < width; ++w) {
                       out[row + w] = init;
                     }
                     for (std::size_t k {0}; k < walk.extent; ++k) {
                       const T* const x {in + (((o * walk.extent) + k) * walk.inner) + first};
                       for (std::size_t w {0}; w < width; ++w) {
                         out[row + w] = step(out[row + w], x[w]);
                       }
                     }
                   });
      return tensor<R> {without_axis(t.shape(), axis), std::move(out)};
    }

    //! \brief `x · x`, by the type's own product (a complex one's C Annex G, as the library's `*`).
    template <typename T>
    [[nodiscard]] T square(const T& x)
    {
      return static_cast<T>(x * x);
    }

    //! \brief A NaN? Never for a scalar without one.
    template <typename T>
    [[nodiscard]] bool is_nan(const T& /*x*/)
    {
      return false;
    }

    //! \brief A NaN?
    [[nodiscard]] inline bool is_nan(double x)
    {
      return std::isnan(x);
    }

#if defined(__GNUC__)
    //! \brief The lanes where \p x is greater than \p best (all ones there, zeros elsewhere).
    template <typename V,
              typename T>
    [[nodiscard]] auto better(const V& x,
                              const V& best,
                              const std::greater<T>& /*larger*/)
    {
      return x > best;
    }

    //! \brief The lanes where \p x is less than \p best.
    template <typename V,
              typename T>
    [[nodiscard]] auto better(const V& x,
                              const V& best,
                              const std::less<T>& /*smaller*/)
    {
      return x < best;
    }

    //! \brief A lane differs from another only when unordered: \p a against itself flags the NaN lanes.
    template <typename V>
    [[nodiscard]] auto unordered(const V& a,
                                 const V& b)
    {
      return a != b;
    }

#endif

#ifdef NUMERICAL_NEON_COMPILED
    //! \brief arm64's lane-wise `FMAX`: a NaN where one is met, +0 over −0.
    [[nodiscard]] inline float64x2_t lane_extreme(float64x2_t x,
                                                  float64x2_t y,
                                                  const std::greater<double>& /*larger*/) noexcept
    {
      return vmaxq_f64(x, y);
    }

    //! \brief arm64's lane-wise `FMIN`: a NaN where one is met, −0 under +0.
    [[nodiscard]] inline float64x2_t lane_extreme(float64x2_t x,
                                                  float64x2_t y,
                                                  const std::less<double>& /*smaller*/) noexcept
    {
      return vminq_f64(x, y);
    }

    //! \brief \ref lane_extreme for `float`'s lanes.
    [[nodiscard]] inline float32x4_t lane_extreme(float32x4_t x,
                                                  float32x4_t y,
                                                  const std::greater<float>& /*larger*/) noexcept
    {
      return vmaxq_f32(x, y);
    }

    //! \brief \ref lane_extreme for `float`'s lanes.
    [[nodiscard]] inline float32x4_t lane_extreme(float32x4_t x,
                                                  float32x4_t y,
                                                  const std::less<float>& /*smaller*/) noexcept
    {
      return vminq_f32(x, y);
    }

    //! \brief The extreme across a vector's lanes (`FMAXV`, a NaN where one is).
    [[nodiscard]] inline double across_lanes(float64x2_t x,
                                             const std::greater<double>& /*larger*/) noexcept
    {
      return vmaxvq_f64(x);
    }

    //! \brief The extreme across a vector's lanes (`FMINV`).
    [[nodiscard]] inline double across_lanes(float64x2_t x,
                                             const std::less<double>& /*smaller*/) noexcept
    {
      return vminvq_f64(x);
    }

    //! \brief \ref across_lanes for `float`'s lanes.
    [[nodiscard]] inline float across_lanes(float32x4_t x,
                                            const std::greater<float>& /*larger*/) noexcept
    {
      return vmaxvq_f32(x);
    }

    //! \brief \ref across_lanes for `float`'s lanes.
    [[nodiscard]] inline float across_lanes(float32x4_t x,
                                            const std::less<float>& /*smaller*/) noexcept
    {
      return vminvq_f32(x);
    }

    /*!
     * \brief The largest (\p larger is `std::greater`) or smallest of the whole blocks of four registers of \p count
     *        elements from \p first, into \p result and \p nan (set: whether a NaN was met), by arm64's `FMAX` and
     *        `FMIN`: they take a NaN where one is met and order the zeros as IEEE 754-2019's maximum and minimum, so
     *        the NaN needs no comparison of its own (a blend of compared lanes took twice NumPy's time).
     *        \return The elements done.
     */
    template <typename T,
              typename Order>
    [[nodiscard]] std::size_t neon_extreme(const T*     first,
                                           std::size_t  count,
                                           T&           result,
                                           bool&        nan,
                                           const Order& larger) noexcept
    {
      constexpr std::size_t width {16 / sizeof(T)}; // a register's lanes
      constexpr std::size_t block {4 * width};
      const std::size_t     done  {count - (count % block)};
      if (done == 0) {
        return 0;
      }
      auto b0 {neon_load(first)};
      auto b1 {neon_load(first + width)};
      auto b2 {neon_load(first + (2 * width))};
      auto b3 {neon_load(first + (3 * width))};
      for (std::size_t i {block}; i < done; i += block) {
        b0 = lane_extreme(b0, neon_load(first + i), larger);
        b1 = lane_extreme(b1, neon_load(first + i + width), larger);
        b2 = lane_extreme(b2, neon_load(first + i + (2 * width)), larger);
        b3 = lane_extreme(b3, neon_load(first + i + (3 * width)), larger);
      }
      const T value {across_lanes(lane_extreme(lane_extreme(b0, b1, larger), lane_extreme(b2, b3, larger), larger), larger)};
      nan    = std::isnan(value);
      result = larger(value, result) ? value : result;
      return done;
    }

#endif

    /*!
     * \brief The largest (\p larger is `std::greater`) or smallest of \p count contiguous elements, or a NaN if
     *        one is among them, as NumPy's: the comparisons run without a branch over native vectors (or eight
     *        scalar lanes), each lane its own running best, and the NaN is tracked apart.
     */
    template <typename T,
              typename Order>
    [[nodiscard]] T contiguous_extreme(const T*     first,
                                       std::size_t  count,
                                       const Order& larger)
    {
      T              result   {first[0]};
      bool           nan      {false};
      std::size_t    done     {0};
#if defined(NUMERICAL_NEON_COMPILED)
      done = neon_extreme(first, count, result, nan, larger);
#else
#  ifdef NUMERICAL_X86_COMPILED
      bool           wide     {false}; // the leading elements done by AVX2's wider vectors
      if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        // The processor's AVX2, where the baseline build's vectors hold half as many: the same answer, whatever the
        // width (each lane its own best, a NaN flagged apart, a zero's sign settled after).
        if (const gemm_path path {gemm_path_current()}; path == gemm_path::avx2 || path == gemm_path::avx512) {
          done = avx2_extreme<std::is_same_v<Order, std::greater<T>>>(first, count, result, nan);
          wide = true;
        }
      }
#  endif
#  if defined(NUMERICAL_NATIVE_VECTORS)
      using lane = typename native_vector<T>::type;
      constexpr std::size_t width {native_vector_bytes / sizeof(T)};
      constexpr std::size_t lanes {4}; // independent vectors, so no comparison waits on the one before it
#    ifdef NUMERICAL_X86_COMPILED
      if (!wide && count >= width * lanes) {
#    else
      if (count >= width * lanes) {
#    endif
        using mask = decltype(lane {} > lane {}); // all ones in a lane where a comparison holds
        std::array<lane, lanes> best {};
        std::array<mask, lanes> nans {};
        for (std::size_t l {0}; l < lanes; ++l) {
          std::memcpy(&best[l], first + (l * width), sizeof(lane));
        }
        done = count - (count % (width * lanes));
        for (std::size_t i {0}; i < done; i += width * lanes) {
#  pragma GCC unroll 4 // the lanes in registers: GCC keeps a rolled array of vectors in memory
          for (std::size_t l {0}; l < lanes; ++l) {
            lane x;
            std::memcpy(&x, first + i + (l * width), sizeof(lane));
            // Blended through the comparison's all-ones / all-zeros mask: both compilers keep it in vector
            // registers (GCC's `?:` on vectors does not).
            const mask take {better(x, best[l], larger)};
            best[l]  = std::bit_cast<lane>((std::bit_cast<mask>(x) & take) | (std::bit_cast<mask>(best[l]) & ~take));
            nans[l] |= unordered(x, x);
          }
        }
        for (std::size_t l {0}; l < lanes; ++l) {
          for (std::size_t k {0}; k < width; ++k) {
            nan    = nan || nans[l][k] != 0;
            result = larger(best[l][k], result) ? best[l][k] : result;
          }
        }
      }
#  endif
#endif
      std::array<T, 8>        best {};
      std::array<unsigned, 8> nans {};
      best.fill(result);
      for (std::size_t i {done}; i < count; ++i) {
        const T x {first[i]};
        nans[i % 8] |= static_cast<unsigned>(std::isnan(x));
        best[i % 8]  = larger(x, best[i % 8]) ? x : best[i % 8];
      }
      for (std::size_t l {0}; l < 8; ++l) {
        nan    = nan || nans[l] != 0U;
        result = larger(best[l], result) ? best[l] : result;
      }
      return nan ? std::numeric_limits<T>::quiet_NaN() : result;
    }

    /*!
     * \brief \ref contiguous_extreme of \p count elements on the threads: runs of \ref pairwise_leaf each its own,
     *        then their extremes'. Exact whatever the runs (a maximum rounds nothing), so the same answer on any
     *        number of threads. Four runs or fewer: on the caller, as \ref parallel_pairwise_sum.
     */
    template <typename T,
              typename Order>
    [[nodiscard]] T parallel_extreme(const T*     first,
                                     std::size_t  count,
                                     const Order& larger)
    {
      if (count <= 4 * pairwise_leaf) {
        return contiguous_extreme(first, count, larger);
      }
      const std::size_t runs {(count + pairwise_leaf - 1) / pairwise_leaf};
      buffer<T>         each(runs);
      parallel_for(runs, pairwise_leaf, [&](std::size_t r) {
                     const std::size_t start {r * pairwise_leaf};
                     each[r] = contiguous_extreme(first + start, std::min(pairwise_leaf, count - start), larger);
                   });
      return contiguous_extreme(each.data(), runs, larger);
    }

    //! \brief \ref extreme of a line walked element by element: a NaN wins, as in NumPy (every comparison with it is
    //!        false, so a NaN candidate is taken apart, and once taken nothing compares larger than it).
    template <typename T,
              typename Order>
    [[nodiscard]] T walked_extreme(const T*     first,
                                   std::size_t  count,
                                   std::size_t  stride,
                                   const Order& larger)
    {
      T best {first[0]};
      for (std::size_t i {1}; i < count; ++i) {
        const T& candidate {first[i * stride]};
        if (is_nan(candidate) || larger(candidate, best)) {
          best = candidate;
        }
      }
      return settled_zero(best, first, count, stride, larger);
    }

    //! \brief The largest (\p larger is `std::greater`) or smallest element of a line of reals: a contiguous one by the
    //!        comparison without a branch (so it vectorises) and the NaN tracked apart, a NaN anywhere the answer, as
    //!        NumPy's; a strided one walked (\ref walked_extreme).
    template <std::floating_point T,
              typename Order>
    [[nodiscard]] T extreme(const T*     first,
                            std::size_t  count,
                            std::size_t  stride,
                            const Order& larger)
    {
      if (count == 0) {
        throw dimension_error("a zero-size reduction to a maximum or a minimum has no identity");
      }
      if (stride == 1) {
        return settled_zero(parallel_extreme(first, count, larger), first, count, 1, larger);
      }
      return walked_extreme(first, count, stride, larger);
    }

    //! \brief The largest (\p larger is `std::greater`) or smallest element of a line of another type (\ref
    //!        walked_extreme).
    template <typename T,
              typename Order>
    requires(!std::floating_point<T>)
    [[nodiscard]] T extreme(const T*     first,
                            std::size_t  count,
                            std::size_t  stride,
                            const Order& larger)
    {
      if (count == 0) {
        throw dimension_error("a zero-size reduction to a maximum or a minimum has no identity");
      }
      return walked_extreme(first, count, stride, larger);
    }

    //! \brief Whether \ref extremes_along takes the reduction's path: an exact type, or an axis of single elements. A
    //!        function, where the test written in the condition joined a constant to the axis's, which MSVC 19.44
    //!        (Visual Studio 2022's) rejects (C4127, an error under /WX).
    template <typename T>
    [[nodiscard]] constexpr bool by_reduction(std::size_t inner) noexcept
    {
      return !std::is_floating_point_v<T> || inner == 1;
    }

    /*!
     * \brief The largest (\p larger is `std::greater`) or smallest elements along \p axis. Along an inner axis
     *        each line is contiguous (\ref extreme); along an outer one the slabs are compared element by element,
     *        so the loop runs over contiguous memory rather than down a column.
     */
    template <typename T,
              typename Order>
    [[nodiscard]] tensor<T> extremes_along(const tensor<T>& t,
                                           std::size_t      axis,
                                           const Order&     larger)
    {
      const axis_walk walk {walk_along(t.shape(), axis)};
      // An empty axis has no maximum even when the result is empty too (NumPy refuses both).
      if (walk.extent == 0) {
        throw dimension_error("a zero-size reduction to a maximum or a minimum has no identity");
      }
      if (by_reduction<T>(walk.inner)) {
        return reduce_along(t, axis, [&larger](const T* first, std::size_t count, std::size_t stride) {
                              return extreme(first, count, stride, larger);
                            });
      }
      // Each slab's runs of extreme_columns columns shared among the threads: each element compared alike by whichever.
      // Each slab a task, compared row by row along its whole width (a strip of its columns at a time read each row in
      // pieces, 2.6 times as long on one arm64 thread): each element compared alike by whichever thread.
      buffer<T>         out(walk.outer * walk.inner);
      const std::size_t inner  {walk.inner};
      const std::size_t extent {walk.extent};
      const T* const    data   {t.data().data()};
      T* const          into   {out.data()};
      parallel_for(walk.outer, extent * inner, [ =, &larger](std::size_t o) {
                     const T* const        slab {data + (o * extent * inner)};
                     T* const              best {into + (o * inner)};
                     std::vector<unsigned> nan(inner, 0U);
                     std::copy(slab, slab + inner, best);
                     for (std::size_t e {0}; e < extent; ++e) {
                       const T* const row {slab + (e * inner)};
                       for (std::size_t i {0}; i < inner; ++i) {
                         const T x {row[i]};
                         nan[i]  |= static_cast<unsigned>(std::isnan(x));
                         best[i]  = larger(x, best[i]) ? x : best[i];
                       }
                     }
                     for (std::size_t i {0}; i < inner; ++i) {
                       best[i] = settled_zero(best[i], slab + i, extent, inner, larger);
                       if (nan[i] != 0U) {
                         best[i] = std::numeric_limits<T>::quiet_NaN();
                       }
                     }
                   });
      return tensor<T> {without_axis(t.shape(), axis), std::move(out)};
    }
  } // namespace detail

  namespace detail {

    //! \brief The axes that put the elements of a tensor laid out in \p order (\ref tensor::laid_out, its view's axes in
    //!        the order they lie) back in the view's order: the permutation to transpose a result of the same axes by.
    [[nodiscard]] inline std::vector<std::size_t> view_axes(const std::vector<std::size_t>& order)
    {
      std::vector<std::size_t> back(order.size());
      for (std::size_t k {0}; k < order.size(); ++k) {
        back[order[k]] = k;
      }
      return back;
    }

    //! \brief The axes that put a result along \p axis of a tensor laid out in \p order (\ref view_axes), that axis taken
    //!        out, back in the view's order.
    [[nodiscard]] inline std::vector<std::size_t> reduced_axes(const std::vector<std::size_t>& order,
                                                               std::size_t                     axis)
    {
      std::vector<std::size_t> rest;
      for (const std::size_t view_axis : order) {
        if (view_axis != axis) {
          rest.push_back(view_axis > axis ? view_axis - 1 : view_axis);
        }
      }
      return view_axes(rest);
    }

    //! \brief A transpose laid out (\ref tensor::laid_out) and the axis matching one of its view's.
    template <typename T>
    struct laid_axis
    {
      tensor<T>                elements;  //!< Its elements row-major as they lie.
      std::vector<std::size_t> order;     //!< Its view's axes in the order they lie.
      std::size_t              along {0}; //!< The axis of \ref elements matching the view's.
    };

    //! \brief \p t laid out and the axis matching \p axis: nothing for any tensor but a transpose, or an axis past
    //!        the rank (the operation's own to refuse).
    template <typename T>
    [[nodiscard]] std::optional<laid_axis<T>> laid_along(const tensor<T>& t,
                                                         std::size_t      axis)
    {
      auto laid {t.laid_out()};
      if (!laid || axis >= t.rank()) {
        return std::nullopt;
      }
      const auto along {static_cast<std::size_t>(std::ranges::find(laid->second, axis) - laid->second.begin())};
      return laid_axis<T> {std::move(laid->first), std::move(laid->second), along};
    }

    /*!
     * \brief Along \p axis of a transpose (\ref laid_along): \p f (`f(elements, axis)`) of its elements as they lie
     *        along the matching axis, none copied, the result (of the same axes) put back in the view's order. Each
     *        line the same elements in the same order: what is computed line by line, the same. Nothing for any other
     *        tensor, an axis past the rank, or the view's last axis where its elements lie apart (a transpose's
     *        columns): copied out as rows, those lines are sorted, scanned and transformed faster than in place as
     *        columns (2000 of 2000 reals sorted, 8.0 ms against 12.4, M1 Pro), where along any other axis they are
     *        columns either way.
     */
    template <typename T,
              typename F>
    [[nodiscard]] auto as_laid_along(const tensor<T>& t,
                                     std::size_t      axis,
                                     const F&         f) -> std::optional<decltype(f(t, axis))>
    {
      const auto laid {laid_along(t, axis)};
      if (!laid || (axis + 1 == t.rank() && laid->along + 1 != t.rank())) {
        return std::nullopt;
      }
      return f(laid->elements, laid->along).transposed(view_axes(laid->order));
    }

    //! \brief \ref as_laid_along of an \p f whose result takes the axis out, along any axis: a reduction of columns runs
    //!        across them as fast as along rows (2000 sums of 2000, 0.74 ms against 1.19 copied out first, M1 Pro).
    template <typename T,
              typename F>
    [[nodiscard]] auto as_laid_reduced(const tensor<T>& t,
                                       std::size_t      axis,
                                       const F&         f) -> std::optional<decltype(f(t, axis))>
    {
      const auto laid {laid_along(t, axis)};
      if (!laid) {
        return std::nullopt;
      }
      return f(laid->elements, laid->along).transposed(reduced_axes(laid->order, axis));
    }

    /*!
     * \brief Whether an element-wise operation reads the view \p t's elements where they lie: stepping within a
     *        cache line along its last axis (a slice). \pre \p t is a view (not \ref tensor::contiguous). A view stepping farther (a transpose's last axis,
     *        its elements a row apart) is copied out row-major first, by blocks: read in place, each element would
     *        load its own line.
     */
    template <typename T>
    [[nodiscard]] bool lies_close(const tensor<T>& t) noexcept
    {
      const std::size_t    rank {t.shape().size()}; // a view has an axis: a rank-0 tensor's one element lies row-major
      const std::ptrdiff_t step {t.strides()[rank - 1]};
      const auto           span {static_cast<std::size_t>(step < 0 ? -step : step) * sizeof(T)};
      return t.shape()[rank - 1] < 2 ? rank == 1 : span <= 64;
    }

    /*!
     * \brief `f(x)` for every one of the row-major elements at \p data, of shape \p shape (another array's storage, read
     *        where it lies).
     */
    template <typename T,
              typename F>
    [[nodiscard]] auto parallel_map(const T*                        data,
                                    const std::vector<std::size_t>& shape,
                                    const F&                        f) -> tensor<std::decay_t<decltype(f(std::declval<const T&>()))>>
    {
      using R = std::decay_t<decltype(f(std::declval<const T&>()))>;
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<R>         out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     const std::size_t last {std::min(first + elementwise_chunk, count)};
                     std::transform(data + first, data + last, out.begin() + static_cast<std::ptrdiff_t>(first), f);
                   });
      return tensor<R> {shape, std::move(out)};
    }

    /*!
     * \brief `f(x)` for every element of \p t, by chunks of \ref elementwise_chunk among the threads (as
     *        \ref broadcast_apply's same-shape pairs): for a stateless \p f, the library's element-wise functions.
     */
    template <typename T,
              typename F>
    [[nodiscard]] auto parallel_map(const tensor<T>& t,
                                    const F&         f) -> tensor<std::decay_t<decltype(f(std::declval<const T&>()))>>
    {
      if (t.contiguous()) { // an empty view holds a buffer of its own, row-major
        return parallel_map(t.data().data(), t.shape(), f);
      }
      if (!lies_close(t)) {
        if (const auto laid {t.laid_out()}) { // a transpose: its elements as they lie, the result's axes put back
          return parallel_map(laid->first.data().data(), laid->first.shape(), f).transposed(view_axes(laid->second));
        }
        return parallel_map(t.data().data(), t.shape(), f);
      }
      using R = std::decay_t<decltype(f(std::declval<const T&>()))>;
      const std::vector<std::size_t>&    shape   {t.shape()};
      const std::vector<std::ptrdiff_t>& strides {t.strides()};
      const std::size_t                  rank    {shape.size()};
      const std::size_t                  count   {t.size()};
      const std::size_t                  inner   {shape[rank - 1]};
      const std::ptrdiff_t               step    {strides[rank - 1]};
      const T* const                     origin  {t.origin()};
      buffer<R>                          out(count);
      const std::size_t                  chunks  {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t        first {c * elementwise_chunk};
                     const std::size_t        last {std::min(first + elementwise_chunk, count)};
                     std::vector<std::size_t> index(rank, 0);
                     std::ptrdiff_t           at {0};
                     std::size_t              column {first % inner};
                     for (std::size_t axis {rank - 1}, rest {first / inner}; axis-- > 0;) { // the first row's position
                       index[axis]  = rest % shape[axis];
                       rest        /= shape[axis];
                       at          += static_cast<std::ptrdiff_t>(index[axis]) * strides[axis];
                     }
                     for (std::size_t done {first}; done < last;) {
                       const std::size_t n {std::min(inner - column, last - done)};
                       const T* const    p {origin + at + (static_cast<std::ptrdiff_t>(column) * step)};
                       R* const          o {out.data() + done};
                       if (step == 1) {
                         std::transform(p, p + n, o, f);
                       }
                       else {
                         for (std::size_t i {0}; i < n; ++i) {
                           o[i] = f(p[static_cast<std::ptrdiff_t>(i) * step]);
                         }
                       }
                       done   += n;
                       column  = 0;
                       for (std::size_t axis {rank - 1}; axis-- > 0;) { // odometer over the outer axes: carry on wrap
                         ++index[axis];
                         at += strides[axis];
                         if (index[axis] < shape[axis]) {
                           break;
                         }
                         at          -= strides[axis] * static_cast<std::ptrdiff_t>(shape[axis]);
                         index[axis]  = 0;
                       }
                     }
                   });
      return tensor<R> {shape, std::move(out)};
    }

    /*!
     * \brief `op(a, b)` element by element of the row-major \p a (\p a_shape) and \p b (\p b_shape), broadcast against
     *        each other, in `op`'s result type: \ref broadcast_apply's paths for two contiguous tensors, so their
     *        bits, for elements no tensor holds (the binding's NumPy arrays). One element against as many axes or
     *        more is a number.
     * \throws dimension_error If the shapes do not broadcast.
     */
    template <typename T,
              typename Op>
    [[nodiscard]] auto broadcast_rows(const T*                        a,
                                      const std::vector<std::size_t>& a_shape,
                                      const T*                        b,
                                      const std::vector<std::size_t>& b_shape,
                                      const Op&                       op)
    {
      if (a_shape == b_shape) {
        return pairs_into(a, b, a_shape, op);
      }
      if (element_count(b_shape.begin(), b_shape.end()) == 1 && b_shape.size() <= a_shape.size()) {
        return parallel_map(a, a_shape, [&op, y = *b](const T& x) { return op(x, y); });
      }
      if (element_count(a_shape.begin(), a_shape.end()) == 1 && a_shape.size() <= b_shape.size()) {
        return parallel_map(b, b_shape, [&op, x = *a](const T& y) { return op(x, y); });
      }
      return broadcast_into(a, a_shape, b, b_shape, op);
    }
  } // namespace detail

  /*!
   * \brief `op(a, b)` element by element, the operands broadcast against each other, in `op`'s result type (a
   *        comparison's bools): a view read where it lies close (a slice), copied otherwise. One element against a
   *        tensor of as many axes or more is a number, the other read as \ref detail::parallel_map reads it (a
   *        transpose's elements as they lie); two transposes alike, their elements paired as they lie.
   * \throws dimension_error If the shapes do not broadcast.
   */
  template <typename T,
            typename Op>
  [[nodiscard]] auto broadcast_apply(const tensor<T>& a,
                                     const tensor<T>& b,
                                     const Op&        op)
  {
    if (a.contiguous() && b.contiguous()) {      // the common case, straight through
      return detail::broadcast_rows(a.origin(), a.shape(), b.origin(), b.shape(), op);
    }
    if (b.size() == 1 && b.rank() <= a.rank()) { // the result of a's shape
      return detail::parallel_map(a, [&op, y = *b.origin()](const T& x) { return op(x, y); });
    }
    if (a.size() == 1 && a.rank() <= b.rank()) {
      return detail::parallel_map(b, [&op, x = *a.origin()](const T& y) { return op(x, y); });
    }
    if (a.shape() == b.shape()) { // the same permutation's elements, the same element of each at the same place
      const auto a_laid {a.laid_out()};
      const auto b_laid {b.laid_out()};
      if (a_laid && b_laid && a_laid->second == b_laid->second) {
        return detail::pairs_into(a_laid->first.origin(), b_laid->first.origin(), a_laid->first.shape(), op)
               .transposed(detail::view_axes(a_laid->second));
      }
    }
    const bool a_close {a.contiguous() || detail::lies_close(a)};
    const bool b_close {b.contiguous() || detail::lies_close(b)};
    if (a_close && b_close) { // a row-major tensor's strides are its own: nothing to build
      return detail::broadcast_into(a.origin(), a.shape(), a.strides(), b.origin(), b.shape(), b.strides(), op);
    }
    return detail::broadcast_into(a_close ? a.origin() : a.data().data(), a.shape(),
                                  a_close ? a.strides() : detail::row_major_strides(a.shape()),
                                  b_close ? b.origin() : b.data().data(), b.shape(),
                                  b_close ? b.strides() : detail::row_major_strides(b.shape()), op);
  }

  namespace detail {
    // NumPy's loops over tensors, for the binding beside a NumPy: no part of the library's own algebra, which keeps
    // C's Annex G (the operators, pow).

    //! \brief Which of NumPy's complex loops fuse their multiply-adds: its product's vector loop, its product's scalar
    //!        loop (\ref detail::numpy_loop_is_scalar), its quotient's and its product's reduction loop. They follow how
    //!        its wheels were built, not only the processor, so the binding measures them on the NumPy it runs beside.
    struct numpy_loops {
      bool products;        //!< The product's vector loop.
      bool scalar_products; //!< The product's scalar loop.
      bool quotients;       //!< The quotient (Smith's algorithm, a scalar loop).
      bool reductions;      //!< The product's reduction loop (\ref detail::numpy_fuses_reductions).
      bool late_reductions; //!< Where it fuses, as \ref detail::numpy_multiply_late does (MSVC's contraction).
    };

    //! \brief `a · b` as NumPy's reduction loop computes it, fused as \p loops says.
    template <split_complex C>
    [[nodiscard]] C numpy_reduction_multiply(const C&           a,
                                             const C&           b,
                                             const numpy_loops& loops)
    {
      return loops.reductions && loops.late_reductions ? numpy_multiply_late(a, b)
                                                       : numpy_multiply(a, b, loops.reductions);
    }

    //! \brief NumPy's loops as its current PyPI wheels build them on this processor (\ref detail::numpy_fuses_products,
    //!        \ref detail::numpy_fuses_scalar_products, \ref detail::numpy_fuses_quotients).
    [[nodiscard]] inline numpy_loops numpy_wheel_loops() noexcept
    {
      return numpy_loops {.products        = detail::numpy_fuses_products(),
                          .scalar_products = detail::numpy_fuses_scalar_products(),
                          .quotients       = detail::numpy_fuses_quotients(),
                          .reductions      = detail::numpy_fuses_reductions(),
                          .late_reductions = false};
    }

    /*!
     * \brief `a · b` of complex tensors, broadcast, each product as NumPy's array loop computes it
     *        (\ref detail::numpy_multiply, fused as \p loops says): the binding's `*`, where `std::complex`'s operator
     *        (this library's `*`) recovers infinities NumPy's makes NaN.
     */
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_multiply(const tensor<C>&   a,
                                           const tensor<C>&   b,
                                           const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {detail::numpy_loop_is_scalar(a, b) ? loops.scalar_products : loops.products};
      return broadcast_apply(a, b, [fused](const C& x, const C& y) { return detail::numpy_multiply(x, y, fused); });
    }

    //! \brief `a / b` of complex tensors, broadcast, each quotient as NumPy's array loop computes it
    //!        (\ref detail::numpy_divide, fused as \p loops says): the binding's `/`.
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_divide(const tensor<C>&   a,
                                         const tensor<C>&   b,
                                         const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {loops.quotients};
      return broadcast_apply(a, b, [fused](const C& x, const C& y) { return detail::numpy_divide(x, y, fused); });
    }

    /*!
     * \brief The products of a complex \p t along \p axis, each line in order from 1 (NumPy's identity, which turns
     *        an infinite element alone into a NaN part), each product as NumPy's loops compute it (\ref detail::numpy_multiply): its reduction loop's where
     *        nothing follows the axis, its vector loop's (between whole slices) where something does; fused as \p loops
     *        says. The binding's `prod`, where `std::complex`'s operator (\ref prod) recovers infinities NumPy's makes
     *        NaN. \throws dimension_error If \p axis is not an axis.
     */
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_prod(const tensor<C>&   t,
                                       std::size_t        axis,
                                       const numpy_loops& loops = numpy_wheel_loops())
    {
      // The loop the shape asks for, whichever axis of a transpose's elements the line lies along.
      const bool reduction {walk_along(t.shape(), axis).inner == 1};
      const auto multiply {[reduction, &loops](const C& product, const C& x) {
                             return reduction ? numpy_reduction_multiply(product, x, loops) : numpy_multiply(product, x, loops.products);
                           }};
      if (auto laid {as_laid_reduced(t, axis, [&multiply](const tensor<C>& elements, std::size_t along) {
                                       return fold_along(elements, along, C {1}, multiply);
                                     })}) {
        return std::move(*laid);
      }
      return fold_along(t, axis, C {1}, multiply);
    }

    //! \brief The product of every element of a complex \p t, in order from 1 (NumPy's identity), as NumPy's
    //!        reduction loop computes it (\ref detail::numpy_multiply, fused as \p loops says).
    template <detail::split_complex C>
    [[nodiscard]] C numpy_prod(const tensor<C>&   t,
                               const numpy_loops& loops = numpy_wheel_loops())
    {
      C product {1};
      for (const C& x : t.data()) {
        product = numpy_reduction_multiply(product, x, loops);
      }
      return product;
    }

    //! \brief `|x|` of every element of a complex tensor as NumPy's `absolute` computes it
    //!        (\ref detail::numpy_absolute), fused as \p loops says of its vector loops.
    template <detail::split_complex C>
    [[nodiscard]] tensor<typename C::value_type> numpy_absolute(const tensor<C>&   a,
                                                                const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {loops.products};
      return detail::parallel_map(a, [fused](const C& x) { return detail::numpy_absolute(x, fused); });
    }

    //! \brief `x ** 2` of a complex tensor as NumPy's `square` computes it (the loop of an array to the Python integer
    //!        2): its product's vector loop, fused as \p loops says of it.
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_square(const tensor<C>&   a,
                                         const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {loops.products};
      return detail::parallel_map(a, [fused](const C& x) { return detail::numpy_multiply(x, x, fused); });
    }

    //! \brief `x ** -1` of a complex tensor as NumPy's `reciprocal` computes it (the loop of an array to the Python
    //!        integer -1, \ref detail::numpy_reciprocal), fused as \p loops says of its scalar loops.
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_reciprocal(const tensor<C>&   a,
                                             const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {loops.quotients};
      return detail::parallel_map(a, [fused](const C& x) { return detail::numpy_reciprocal(x, fused); });
    }

    //! \brief `a ** b` of complex tensors, broadcast, as NumPy's `power` computes each (\ref detail::numpy_power), fused
    //!        as \p loops says of its scalar loops.
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_power(const tensor<C>&   a,
                                        const tensor<C>&   b,
                                        const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool fused {loops.quotients};
      return broadcast_apply(a, b, [fused](const C& x, const C& y) { return detail::numpy_power(x, y, fused); });
    }
  } // namespace detail

  namespace detail {
    //! \brief `exp` of every one of the row-major elements at \p data, of shape \p shape: \ref elementary_exp of each.
    template <typename T>
    [[nodiscard]] tensor<T> exp_of(const T*                        data,
                                   const std::vector<std::size_t>& shape)
    {
      return parallel_map(data, shape, [](const T& x) { return elementary_exp(x); });
    }

    //! \brief `exp` of every one of the row-major doubles at \p data, of shape \p shape: \ref exp_into by chunks of
    //!        \ref elementwise_chunk among the threads.
    [[nodiscard]] inline tensor<double> exp_of(const double*                   data,
                                               const std::vector<std::size_t>& shape)
    {
      const std::size_t count  {element_count(shape.begin(), shape.end())};
      buffer<double>    out(count);
      const std::size_t chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t first {c * elementwise_chunk};
                     exp_into(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                   });
      return tensor<double> {shape, std::move(out)};
    }

    //! \brief A function of `count` contiguous doubles into as many (the `*_into` kernels).
    using doubles_into = void (*)(const double*, double*, std::size_t);

    //! \brief A `*_into` kernel of doubles as a kernel of floats: each piece of 512 converted to doubles on the stack,
    //!        the kernel of them, each rounded back once (\ref through_doubles's, piece by piece).
    struct through_doubles_piece
    {
      doubles_into into; //!< The kernel of doubles.

      //! \brief The kernel of the \p count floats at \p in into \p out.
      void operator()(const float* in,
                      float*       out,
                      std::size_t  count) const
      {
        constexpr std::size_t     piece {512};
        std::array<double, piece> wide  {};
        std::array<double, piece> image {};
        for (std::size_t first {0}; first < count; first += piece) {
          const std::size_t size {std::min(piece, count - first)};
          std::copy_n(in + first, size, wide.begin());
          into(wide.data(), image.data(), size);
          std::transform(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(size), out + first, [](double y) { return static_cast<float>(y); });
        }
      }
    };

    /*!
     * \brief \p kernel (`kernel(in, out, count)`, of contiguous elements) of every element of \p t: a contiguous tensor
     *        at once by chunks of \ref elementwise_chunk among the threads; a view lying close (\ref lies_close; a
     *        slice, its rows apart) read where it lies, each run of its last axis passed where it is contiguous and
     *        gathered by pieces of 512 on the stack where its elements are apart; any other copied first. Each element
     *        alone: the bits of the same elements laid row-major (a slice of 200 000 doubles' `exp` copied first took a
     *        third more time).
     */
    template <typename T,
              typename Kernel>
    [[nodiscard]] tensor<T> runs_into(const tensor<T>& t,
                                      const Kernel&    kernel)
    {
      const std::vector<std::size_t>& shape  {t.shape()};
      const std::size_t               count  {t.size()};
      buffer<T>                       out(count);
      const std::size_t               chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      const bool                      far    {!t.contiguous() && !lies_close(t)};
      if (far) {
        if (const auto laid {t.laid_out()}) { // a transpose: its elements as they lie, the result's axes put back
          return runs_into(laid->first, kernel).transposed(view_axes(laid->second));
        }
      }
      if (t.contiguous() || far) {
        const T* const data {t.contiguous() ? t.origin() : t.data().data()};
        parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                       const std::size_t first {c * elementwise_chunk};
                       kernel(data + first, out.data() + first, std::min(elementwise_chunk, count - first));
                     });
        return tensor<T> {shape, std::move(out)};
      }
      const std::vector<std::ptrdiff_t>& strides {t.strides()};
      const std::size_t                  rank    {shape.size()};
      const std::size_t                  inner   {shape[rank - 1]};
      const std::ptrdiff_t               step    {strides[rank - 1]};
      const T* const                     origin  {t.origin()};
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     constexpr std::size_t    piece {512};
                     std::array<T, piece>     gathered {};
                     const std::size_t        first {c * elementwise_chunk};
                     const std::size_t        last {std::min(first + elementwise_chunk, count)};
                     std::vector<std::size_t> index(rank, 0);
                     std::ptrdiff_t           at {0};
                     std::size_t              column {first % inner};
                     for (std::size_t axis {rank - 1}, rest {first / inner}; axis-- > 0;) { // the first row's position
                       index[axis]  = rest % shape[axis];
                       rest        /= shape[axis];
                       at          += static_cast<std::ptrdiff_t>(index[axis]) * strides[axis];
                     }
                     for (std::size_t done {first}; done < last;) {
                       const std::size_t n {std::min(inner - column, last - done)};
                       const T* const    p {origin + at + (static_cast<std::ptrdiff_t>(column) * step)};
                       if (step == 1) {
                         kernel(p, out.data() + done, n);
                       }
                       else {
                         for (std::size_t k {0}; k < n; k += piece) {
                           const std::size_t size {std::min(piece, n - k)};
                           for (std::size_t i {0}; i < size; ++i) {
                             gathered[i] = p[static_cast<std::ptrdiff_t>(k + i) * step];
                           }
                           kernel(gathered.data(), out.data() + done + k, size);
                         }
                       }
                       done   += n;
                       column  = 0;
                       for (std::size_t axis {rank - 1}; axis-- > 0;) { // odometer over the outer axes: carry on wrap
                         ++index[axis];
                         at += strides[axis];
                         if (index[axis] < shape[axis]) {
                           break;
                         }
                         at          -= strides[axis] * static_cast<std::ptrdiff_t>(shape[axis]);
                         index[axis]  = 0;
                       }
                     }
                   });
      return tensor<T> {shape, std::move(out)};
    }

    //! \brief A function of every element of \p a, its kernel of doubles (\ref runs_into).
    [[nodiscard]] inline tensor<double> by_runs(const tensor<double>& a,
                                                doubles_into          into)
    {
      return runs_into(a, into);
    }

    //! \brief A function of every element of \p a, its kernel of doubles through doubles (\ref through_doubles_piece).
    [[nodiscard]] inline tensor<float> by_runs(const tensor<float>& a,
                                               doubles_into         into)
    {
      return runs_into(a, through_doubles_piece {into});
    }

    //! \brief \p into, which takes doubles, over every real of \p a, a view read where it lies (\ref by_runs).
    template <std::floating_point T>
    [[nodiscard]] tensor<T> mapped_in_runs(const tensor<T>& a,
                                           doubles_into     into)
    {
      return by_runs(a, into);
    }

    //! \brief `exp` of every element of \p a: of a contiguous copy (\ref exp_of).
    template <typename T>
    [[nodiscard]] tensor<T> exp_viewed(const tensor<T>& a)
    {
      return exp_of(a.data().data(), a.shape());
    }

    //! \brief `exp` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> exp_viewed(const tensor<double>& a)
    {
      return by_runs(a, &exp_into);
    }

    //! \brief `expm1` of every element of \p a: of a contiguous copy (\ref expm1_of).
    template <typename T>
    [[nodiscard]] tensor<T> expm1_viewed(const tensor<T>& a)
    {
      return expm1_of(a.data().data(), a.shape());
    }

    //! \brief `expm1` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> expm1_viewed(const tensor<double>& a)
    {
      return by_runs(a, &expm1_into);
    }

    //! \brief `expm1` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> expm1_viewed(const tensor<float>& a)
    {
      return by_runs(a, &expm1_into);
    }

    //! \brief `atan` of every element of \p a: of a contiguous copy (\ref atan_of).
    template <typename T>
    [[nodiscard]] tensor<T> atan_viewed(const tensor<T>& a)
    {
      return atan_of(a.data().data(), a.shape());
    }

    //! \brief `atan` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> atan_viewed(const tensor<double>& a)
    {
      return by_runs(a, &atan_into);
    }

    //! \brief `atan` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> atan_viewed(const tensor<float>& a)
    {
      return by_runs(a, &atan_into);
    }

    //! \brief `sinh` of every element of \p a: of a contiguous copy (\ref sinh_of).
    template <typename T>
    [[nodiscard]] tensor<T> sinh_viewed(const tensor<T>& a)
    {
      return sinh_of(a.data().data(), a.shape());
    }

    //! \brief `sinh` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> sinh_viewed(const tensor<double>& a)
    {
      return by_runs(a, &sinh_into);
    }

    //! \brief `sinh` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> sinh_viewed(const tensor<float>& a)
    {
      return by_runs(a, &sinh_into);
    }

    //! \brief `cosh` of every element of \p a: of a contiguous copy (\ref cosh_of).
    template <typename T>
    [[nodiscard]] tensor<T> cosh_viewed(const tensor<T>& a)
    {
      return cosh_of(a.data().data(), a.shape());
    }

    //! \brief `cosh` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> cosh_viewed(const tensor<double>& a)
    {
      return by_runs(a, &cosh_into);
    }

    //! \brief `cosh` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> cosh_viewed(const tensor<float>& a)
    {
      return by_runs(a, &cosh_into);
    }

    //! \brief `exp2` of every element of \p a: of a contiguous copy (\ref exp2_of).
    template <typename T>
    [[nodiscard]] tensor<T> exp2_viewed(const tensor<T>& a)
    {
      return exp2_of(a.data().data(), a.shape());
    }

    //! \brief `exp2` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> exp2_viewed(const tensor<double>& a)
    {
      return by_runs(a, &exp2_into);
    }

    //! \brief `log1p` of every element of \p a: of a contiguous copy (\ref log1p_of).
    template <typename T>
    [[nodiscard]] tensor<T> log1p_viewed(const tensor<T>& a)
    {
      return log1p_of(a.data().data(), a.shape());
    }

    //! \brief `log1p` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> log1p_viewed(const tensor<double>& a)
    {
      return by_runs(a, &log1p_into);
    }

    //! \brief `log1p` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> log1p_viewed(const tensor<float>& a)
    {
      return by_runs(a, &log1p_into);
    }

    //! \brief `sin` of every element of \p a: of a contiguous copy (\ref sin_of).
    template <typename T>
    [[nodiscard]] tensor<T> sin_viewed(const tensor<T>& a)
    {
      return sin_of(a.data().data(), a.shape());
    }

    //! \brief `sin` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> sin_viewed(const tensor<double>& a)
    {
      return by_runs(a, &double_sines_into<false>);
    }

    //! \brief `sin` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> sin_viewed(const tensor<float>& a)
    {
      return by_runs(a, &float_sines_into<false>);
    }

    //! \brief `cos` of every element of \p a: of a contiguous copy (\ref cos_of).
    template <typename T>
    [[nodiscard]] tensor<T> cos_viewed(const tensor<T>& a)
    {
      return cos_of(a.data().data(), a.shape());
    }

    //! \brief `cos` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> cos_viewed(const tensor<double>& a)
    {
      return by_runs(a, &double_sines_into<true>);
    }

    //! \brief `cos` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> cos_viewed(const tensor<float>& a)
    {
      return by_runs(a, &float_sines_into<true>);
    }

    //! \brief `tanh` of every element of \p a: of a contiguous copy (\ref tanh_of).
    template <typename T>
    [[nodiscard]] tensor<T> tanh_viewed(const tensor<T>& a)
    {
      return tanh_of(a.data().data(), a.shape());
    }

    //! \brief `tanh` of every `double` of \p a, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<double> tanh_viewed(const tensor<double>& a)
    {
      return by_runs(a, &tanh_into);
    }

    //! \brief `tanh` of every `float` of \p a through doubles, a view read where it lies (\ref by_runs).
    [[nodiscard]] inline tensor<float> tanh_viewed(const tensor<float>& a)
    {
      return by_runs(a, &tanh_into);
    }
  } // namespace detail

  /*!
   * \brief `exp` of every element: \ref detail::exp_into of a `double` one (within 0.506 ulp of the exact value),
   *        `std::exp` of a `float` one, \ref detail::complex_exp of a complex one.
   */
  template <typename T>
  [[nodiscard]] tensor<T> exp(const tensor<T>& a)
  {
    return detail::exp_viewed(a);
  }

  /*!
   * \brief `exp(x) − 1` of every real element, exact near 0: \ref detail::expm1_into of a `double` one (within 0.503
   *        ulp of the exact value), the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸).
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> expm1(const tensor<T>& a)
  {
    return detail::expm1_viewed(a);
  }

  /*!
   * \brief `atan` of every real element: \ref detail::atan_into of a `double` one (within 0.501 ulp of the exact
   *        value), the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸).
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> atan(const tensor<T>& a)
  {
    return detail::atan_viewed(a);
  }

  /*!
   * \brief `sinh` of every real element: \ref detail::sinh_into of a `double` one (within 0.503 ulp of the exact
   *        value, finite up to the overflow past 710.47), the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸).
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> sinh(const tensor<T>& a)
  {
    return detail::sinh_viewed(a);
  }

  /*!
   * \brief `cosh` of every real element: \ref detail::cosh_into of a `double` one (within 0.501 ulp of the exact
   *        value, finite up to the overflow past 710.47), the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸).
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> cosh(const tensor<T>& a)
  {
    return detail::cosh_viewed(a);
  }

  /*!
   * \brief `2^x` of every real element: \ref detail::exp2_into of a `double` one (within 0.506 ulp of the exact value
   *        where it is normal, exact at every integer), `std::exp2` of a `float` one.
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> exp2(const tensor<T>& a)
  {
    return detail::exp2_viewed(a);
  }

  //! \brief `log` of every element: `std::log` of a real one, \ref detail::complex_log of a complex one.
  template <typename T>
  [[nodiscard]] tensor<T> log(const tensor<T>& a)
  {
    if constexpr (detail::native_scalar<T>) {
      if (!reproducible()) { // asked once, not at every element
        return detail::parallel_map(a, [](const T& x) { return std::log(x); });
      }
      return detail::mapped_in_runs(a, &detail::own_log_into);
    }
    else {
      return detail::parallel_map(a, [](const T& x) { return detail::elementary_log(x); });
    }
  }

  /*!
   * \brief `log(1 + x)` of every real element, exact near 0: \ref detail::log1p_into of a `double` one (within 0.501
   *        ulp of the exact value), the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸).
   */
  template <std::floating_point T>
  [[nodiscard]] tensor<T> log1p(const tensor<T>& a)
  {
    return detail::log1p_viewed(a);
  }

  //! \brief `sin` of every element: `std::sin` of a real one (a `float` the `double`'s, \ref detail::sin_of), \ref
  //!        detail::complex_sin of a complex one.
  template <typename T>
  [[nodiscard]] tensor<T> sin(const tensor<T>& a)
  {
    return detail::sin_viewed(a);
  }

  //! \brief `cos` of every element: `std::cos` of a real one (a `float` the `double`'s, \ref detail::cos_of), \ref
  //!        detail::complex_cos of a complex one.
  template <typename T>
  [[nodiscard]] tensor<T> cos(const tensor<T>& a)
  {
    return detail::cos_viewed(a);
  }

  //! \brief `tan` of every element: `std::tan` of a real one, \ref detail::complex_tan of a complex one.
  template <typename T>
  [[nodiscard]] tensor<T> tan(const tensor<T>& a)
  {
    return detail::parallel_map(a, [](const T& x) { return detail::elementary_tan(x); });
  }

  /*!
   * \brief `tanh` of every element: \ref detail::tanh_into of a `double` one (within 0.502 ulp of the exact value),
   *        the `double`'s rounded once of a `float` one (\ref detail::through_doubles, within half an ulp and 2⁻²⁸), \ref detail::complex_tanh of a complex one.
   */
  template <typename T>
  [[nodiscard]] tensor<T> tanh(const tensor<T>& a)
  {
    return detail::tanh_viewed(a);
  }

  //! \brief The square root of every element: `std::sqrt` of a real one, \ref detail::complex_sqrt of a complex one.
  template <typename T>
  [[nodiscard]] tensor<T> sqrt(const tensor<T>& a)
  {
    return detail::parallel_map(a, [](const T& x) { return detail::root(x); });
  }

  namespace detail {
    //! \brief The element operations of \p T the tensor operators apply: the standard ones.
    template <typename T>
    struct arithmetic {
      using plus       = std::plus<T>;       //!< `a + b`.
      using minus      = std::minus<T>;      //!< `a - b`.
      using multiplies = std::multiplies<T>; //!< `a · b`.
      using negate     = std::negate<T>;     //!< `-a`.
    };

    //! \brief A signed integer's operations through its unsigned type, so that an overflow wraps modulo 2ⁿ as
    //!        NumPy's integers do (two's complement) where the signed operation is undefined.
    template <std::signed_integral T>
    struct arithmetic<T> {
      using unsigned_type = std::make_unsigned_t<decltype(T {} + 0U)>; //!< Wide enough that no promotion is signed.

      //! \brief `a + b`, wrapped.
      struct plus {
        [[nodiscard]] T operator()(T a,
                                   T b) const noexcept
        {
          return static_cast<T>(static_cast<unsigned_type>(a) + static_cast<unsigned_type>(b));
        }
      };

      //! \brief `a - b`, wrapped.
      struct minus {
        [[nodiscard]] T operator()(T a,
                                   T b) const noexcept
        {
          return static_cast<T>(static_cast<unsigned_type>(a) - static_cast<unsigned_type>(b));
        }
      };

      //! \brief `a · b`, wrapped.
      struct multiplies {
        [[nodiscard]] T operator()(T a,
                                   T b) const noexcept
        {
          return static_cast<T>(static_cast<unsigned_type>(a) * static_cast<unsigned_type>(b));
        }
      };

      //! \brief `-a`, wrapped (the most negative value its own negation).
      struct negate {
        [[nodiscard]] T operator()(T a) const noexcept
        {
          return static_cast<T>(unsigned_type {0} - static_cast<unsigned_type>(a));
        }
      };
    };
  } // namespace detail

  //! \brief Element-wise sum, broadcast (a signed integer's wrapped, \ref detail::arithmetic). \throws dimension_error
  //!        If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> operator+(const tensor<T>& a,
                                    const tensor<T>& b)
  {
    return broadcast_apply(a, b, typename detail::arithmetic<T>::plus {});
  }

  namespace detail {

    //! \brief The larger of \p a and \p b as IEEE 754-2019's maximum orders them: a NaN wins (\p a's where both are),
    //!        and +0 is over −0 whatever their order (`a + b` of two zeros: −0 only where both are).
    template <std::floating_point T>
    [[nodiscard]] T ieee_maximum(T a,
                                 T b) noexcept
    {
      if (std::isnan(a) || std::isnan(b)) {
        return std::isnan(a) ? a : b;
      }
      if (a == b) {
        return a == T {0} ? a + b : a;
      }
      return a > b ? a : b;
    }

    //! \brief The smaller of \p a and \p b as IEEE 754-2019's minimum orders them: a NaN wins (\p a's where both
    //!        are), and −0 is under +0 whatever their order (`−(−a − b)` of two zeros: +0 only where both are).
    template <std::floating_point T>
    [[nodiscard]] T ieee_minimum(T a,
                                 T b) noexcept
    {
      if (std::isnan(a) || std::isnan(b)) {
        return std::isnan(a) ? a : b;
      }
      if (a == b) {
        return a == T {0} ? -(-a - b) : a;
      }
      return a < b ? a : b;
    }

    //! \brief \p if_true where \p condition holds, else \p if_false, by a mask of their bits: no branch, so a loop of it
    //!        vectorises (GCC 13 makes a `?:` of reals a branch).
    template <std::floating_point T>
    [[nodiscard]] T masked_select(bool condition,
                                  T    if_true,
                                  T    if_false) noexcept
    {
      using bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
      static_assert(sizeof(T) == sizeof(bits), "a float or a double");
      const bits mask {bits {0} - static_cast<bits>(condition)};
      return std::bit_cast<T>((std::bit_cast<bits>(if_true) & mask) | (std::bit_cast<bits>(if_false) & ~mask));
    }

    //! \brief \ref ieee_minimum of \ref ieee_maximum of \p x and \p low, and \p high, the bounds no NaN: the same bits
    //!        (a NaN \p x kept, zeros of the two signs ordered alike), by selections, so that `clip`'s loop vectorises.
    template <std::floating_point T>
    [[nodiscard]] T clipped(T x,
                            T low,
                            T high) noexcept
    {
      const T up {masked_select((static_cast<unsigned>(x == low) & static_cast<unsigned>(x == T {0})) != 0U, x + low, masked_select(x < low, low, x))};
      return masked_select((static_cast<unsigned>(up == high) & static_cast<unsigned>(up == T {0})) != 0U, -(-up - high), masked_select(up > high, high, up));
    }
  } // namespace detail

  //! \brief The larger element of \p a and \p b, broadcast, as `numpy.maximum` (\ref detail::ieee_maximum; a NaN
  //!        wins, +0 over −0). \throws dimension_error If the shapes do not broadcast.
  template <std::floating_point T>
  [[nodiscard]] tensor<T> maximum(const tensor<T>& a,
                                  const tensor<T>& b)
  {
    if (b.shape().empty()) { // a number (clip's bound): a map over a, where broadcasting walks both
      const T bound {b.data()[0]};
      return detail::parallel_map(a, [bound](T x) { return detail::ieee_maximum(x, bound); });
    }
    return broadcast_apply(a, b, [](T x, T y) { return detail::ieee_maximum(x, y); });
  }

  //! \brief The smaller element of \p a and \p b, broadcast, as `numpy.minimum` (\ref detail::ieee_minimum; a NaN
  //!        wins, −0 under +0). \throws dimension_error If the shapes do not broadcast.
  template <std::floating_point T>
  [[nodiscard]] tensor<T> minimum(const tensor<T>& a,
                                  const tensor<T>& b)
  {
    if (b.shape().empty()) { // a number (clip's bound): a map over a, where broadcasting walks both
      const T bound {b.data()[0]};
      return detail::parallel_map(a, [bound](T x) { return detail::ieee_minimum(x, bound); });
    }
    return broadcast_apply(a, b, [](T x, T y) { return detail::ieee_minimum(x, y); });
  }

  namespace detail {
    /*!
     * \brief A real of type \p R rounded to \p decimals places, half to even, as `numpy.round`: `nearbyint(x · 10ᵈ) / 10ᵈ`
     *        (`nearbyint(x / 10⁻ᵈ) · 10⁻ᵈ` for a negative `d`), computed in \p C.
     *
     * An `x` of magnitude 2ᵖ · 10⁻ᵈ or more (p the digits of \p R's significand) has an ulp coarser than the places:
     * its decimal rounding lies within half a place of it, nearer than any other value, so it is kept. Its product by
     * 10ᵈ, which NumPy's computes, can round off its last bit or overflow (`round(1e307, 2)`); below, the product is
     * under 2ᵖ. A finite `x` rounds to ±0 where 10⁻ᵈ overflows \p C.
     */
    template <std::floating_point R,
              std::floating_point C>
    struct decimal_rounding {
      int decimals;   //!< The places; fewer than none round to tens, hundreds and so on.
      C   scale;      //!< 10 to the magnitude of \ref decimals, in \p C.
      C   exact_from; //!< The magnitude from which a value is its own rounding (\ref decimals above 0).

      explicit decimal_rounding(int places) noexcept
        : decimals {places}
          , scale {detail::libm::pow(C {10}, static_cast<C>(places < 0 ? -places : places))}
          , exact_from {std::ldexp(C {1}, std::numeric_limits<R>::digits) / scale}
      {}

      [[nodiscard]] R operator()(R x) const noexcept
      {
        const C wide {static_cast<C>(x)};
        if (decimals > 0) {
          return std::fabs(wide) < exact_from ? static_cast<R>(std::nearbyint(wide * scale) / scale) : x;
        }
        if (std::isinf(scale)) {
          return std::isfinite(x) ? std::copysign(R {0}, x) : x;
        }
        return static_cast<R>(std::nearbyint(wide / scale) * scale);
      }
    };

    //! \brief `f(rounding)` with the \ref decimal_rounding of \p R to \p decimals places: in \p R, as NumPy's, but in
    //!        double for a float whose 10ᵈ overflows it (a float under 2²⁴ · 10⁻ᵈ still has places to round there).
    template <std::floating_point R,
              typename F>
    requires(!std::same_as<R, float>)
    [[nodiscard]] auto with_decimal_rounding(int      decimals,
                                             const F& f)
    {
      return f(decimal_rounding<R, R> {decimals});
    }

    //! \brief \ref with_decimal_rounding of a float: in double where its 10ᵈ overflows a float.
    template <std::same_as<float> R,
              typename F>
    [[nodiscard]] auto with_decimal_rounding(int      decimals,
                                             const F& f)
    {
      if (decimals > std::numeric_limits<float>::max_exponent10) {
        return f(decimal_rounding<float, double> {decimals});
      }
      return f(decimal_rounding<float, float> {decimals});
    }
  } // namespace detail

  //! \brief Every element rounded to \p decimals places (tens, hundreds for a negative one), half to even, as
  //!        `numpy.round`; a value already exact to those places is kept (\ref detail::decimal_rounding).
  template <std::floating_point T>
  [[nodiscard]] tensor<T> round(const tensor<T>& a,
                                int              decimals = 0)
  {
    return detail::with_decimal_rounding<T>(decimals, [&a](const auto& rounding) { return detail::parallel_map(a, rounding); });
  }

  //! \brief Every element's real and imaginary parts rounded to \p decimals places apart, as `numpy.round` of a
  //!        complex array.
  template <detail::split_complex C>
  [[nodiscard]] tensor<C> round(const tensor<C>& a,
                                int              decimals = 0)
  {
    return detail::with_decimal_rounding<typename C::value_type>(decimals, [&a](const auto& rounding) {
                                                                   return detail::parallel_map(a, [&rounding](const C& z) { return C {rounding(z.real()), rounding(z.imag())}; });
                                                                 });
  }

  //! \brief \p a limited to [\p low, \p high] element by element, as `numpy.clip` of two numbers: `minimum(maximum(a,
  //!        low), high)` in one pass, the same bits as the two (\ref detail::ieee_maximum, then \ref
  //!        detail::ieee_minimum; a NaN wins, a NaN bound's too), by \ref detail::clipped where no bound is a NaN.
  template <std::floating_point T>
  [[nodiscard]] tensor<T> clip(const tensor<T>& a,
                               T                low,
                               T                high)
  {
    if (std::isnan(low) || std::isnan(high)) {
      return detail::parallel_map(a, [low, high](T x) { return detail::ieee_minimum(detail::ieee_maximum(x, low), high); });
    }
    return detail::parallel_map(a, [low, high](T x) { return detail::clipped(x, low, high); });
  }

  //! \brief \p a limited to [\p low, \p high] element by element, as `numpy.clip` of two integers: `minimum(maximum(a,
  //!        low), high)` in one pass (\p high where \p low passes it, as NumPy's).
  template <std::integral T>
  [[nodiscard]] tensor<T> clip(const tensor<T>& a,
                               T                low,
                               T                high)
  {
    return detail::parallel_map(a, [low, high](T x) { return std::min(std::max(x, low), high); });
  }

  //! \brief The larger element of integer tensors \p a and \p b, broadcast, as `numpy.maximum`. \throws dimension_error
  //!        If the shapes do not broadcast.
  template <std::integral T>
  [[nodiscard]] tensor<T> maximum(const tensor<T>& a,
                                  const tensor<T>& b)
  {
    return broadcast_apply(a, b, [](T x, T y) { return std::max(x, y); });
  }

  //! \brief The smaller element of integer tensors \p a and \p b, broadcast, as `numpy.minimum`. \throws dimension_error
  //!        If the shapes do not broadcast.
  template <std::integral T>
  [[nodiscard]] tensor<T> minimum(const tensor<T>& a,
                                  const tensor<T>& b)
  {
    return broadcast_apply(a, b, [](T x, T y) { return std::min(x, y); });
  }

  //! \brief Element-wise difference, broadcast. \throws dimension_error If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> operator-(const tensor<T>& a,
                                    const tensor<T>& b)
  {
    return broadcast_apply(a, b, typename detail::arithmetic<T>::minus {});
  }

  //! \brief Element-wise product, broadcast. \throws dimension_error If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> operator*(const tensor<T>& a,
                                    const tensor<T>& b)
  {
    return broadcast_apply(a, b, typename detail::arithmetic<T>::multiplies {});
  }

  //! \brief Element-wise quotient, broadcast; a complex one \ref detail::tensor_quotient (C's Annex G, the same bits
  //!        under every C++ standard library). \throws dimension_error If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> operator/(const tensor<T>& a,
                                    const tensor<T>& b)
  {
    return broadcast_apply(a, b, detail::element_quotient<T> {});
  }

  namespace detail {
    /*!
     * \brief `a // b` and `a % b` of reals as NumPy's `divmod` computes them (Python's: the quotient floored, the
     *        remainder of \p b's sign): `fmod` first, the quotient `(a − mod) / b` adjusted by the remainder's sign and
     *        snapped to the nearest integer, a zero of the right sign. \p b zero: `a / b` and `fmod(a, b)`.
     */
    template <std::floating_point T>
    [[nodiscard]] std::pair<T, T> floor_divmod(T a,
                                               T b) noexcept
    {
      T mod {std::fmod(a, b)};
      if (b == T {0}) {
        return {a / b, mod};
      }
      T quotient {(a - mod) / b};
      if (mod != T {0}) {
        if ((b < T {0}) != (mod < T {0})) {
          mod      += b;
          quotient -= T {1};
        }
      }
      else {
        mod = std::copysign(T {0}, b);
      }
      if (quotient == T {0}) {
        return {std::copysign(T {0}, a / b), mod};
      }
      T floored {std::floor(quotient)};
      if (quotient - floored > T {0.5}) {
        floored += T {1};
      }
      return {floored, mod};
    }

    /*!
     * \brief `a // b` and `a % b` of signed integers as NumPy's: the quotient floored, the remainder of \p b's sign; by
     *        zero both 0 (NumPy's answer, beside its warning), and the most negative value by −1 its own negation (0
     *        remainder), wrapped where C++'s would be undefined.
     */
    template <std::signed_integral T>
    [[nodiscard]] std::pair<T, T> floor_divmod(T a,
                                               T b) noexcept
    {
      if (b == T {0}) {
        return {T {0}, T {0}};
      }
      if (b == T {-1}) {
        return {typename arithmetic<T>::negate {}(a), T {0}};
      }
      T quotient {static_cast<T>(a / b)};
      T mod      {static_cast<T>(a % b)};
      if (mod != T {0} && ((mod < T {0}) != (b < T {0}))) {
        quotient = static_cast<T>(quotient - T {1});
        mod      = static_cast<T>(mod + b);
      }
      return {quotient, mod};
    }
  } // namespace detail

  //! \brief `a // b` element by element, broadcast, as `numpy.floor_divide` (\ref detail::floor_divmod).
  //!        \throws dimension_error If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> floor_divide(const tensor<T>& a,
                                       const tensor<T>& b)
  {
    return broadcast_apply(a, b, [](T x, T y) { return detail::floor_divmod(x, y).first; });
  }

  //! \brief `a % b` element by element, broadcast, as `numpy.remainder` (Python's: of \p b's sign; a real by zero
  //!        `fmod`'s NaN, \ref detail::floor_divmod). \throws dimension_error If the shapes do not broadcast.
  template <typename T>
  [[nodiscard]] tensor<T> remainder(const tensor<T>& a,
                                    const tensor<T>& b)
  {
    return broadcast_apply(a, b, [](T x, T y) { return detail::floor_divmod(x, y).second; });
  }

  //! \brief Element-wise negation.
  template <typename T>
  [[nodiscard]] tensor<T> operator-(const tensor<T>& a)
  {
    return detail::parallel_map(a, typename detail::arithmetic<T>::negate {});
  }

  //! \brief `f(x)` for every element, in a tensor of the same shape and of `f`'s result type.
  template <typename T,
            typename F>
  [[nodiscard]] auto map(const tensor<T>& t,
                         const F&         f) -> tensor<std::decay_t<decltype(f(std::declval<const T&>()))>>
  {
    using R = std::decay_t<decltype(f(std::declval<const T&>()))>;
    buffer<R> out(t.size());
    std::transform(t.data().begin(), t.data().end(), out.begin(), f);
    return tensor<R> {t.shape(), std::move(out)};
  }

  /*!
   * \brief `a` to the power `b` element by element, broadcast, as `std::pow` (a complex one as \ref
   *        detail::tensor_power, the same under every C++ standard library); a single exponent of 2, 0.5 or -1 as the
   *        library's own `x * x`, square root (\ref detail::complex_sqrt for a complex one) and `1 / x` (\ref
   *        detail::tensor_quotient for a complex one), exact where `pow` rounds: a complex square has no stray real
   *        part. A complex one keeps C's Annex G, as the operators do: NumPy's loops are \ref detail::numpy_square,
   *        \ref detail::numpy_reciprocal and \ref detail::numpy_power.
   */
  template <typename T>
  [[nodiscard]] tensor<T> pow(const tensor<T>& a,
                              const tensor<T>& b)
  {
    if constexpr (!std::is_integral_v<T>) {
      if (b.size() == 1 && b.shape().size() <= a.shape().size()) {
        const T y {b.data()[0]};
        if (y == T(2)) {
          return detail::parallel_map(a, [](const T& x) { return detail::square(x); });
        }
        if (y == T(0.5)) {
          return detail::parallel_map(a, [](const T& x) { return detail::root(x); });
        }
        if (y == T(-1)) {
          return detail::parallel_map(a, [](const T& x) { return detail::element_quotient<T> {}(T(1), x); });
        }
      }
    }
    return broadcast_apply(a, b, [](const T& x, const T& y) { return detail::element_power(x, y); });
  }

  namespace detail {
    //! \brief \p base to the power \p exponent (not negative) by repeated squaring, each product wrapped modulo 2ⁿ as
    //!        NumPy's integer power (\ref arithmetic).
    template <std::signed_integral T>
    [[nodiscard]] T integer_power(T base,
                                  T exponent) noexcept
    {
      const typename arithmetic<T>::multiplies times  {};
      T                                        result {1};
      while (exponent != 0) {
        if ((exponent & 1) != 0) {
          result = times(result, base);
        }
        base       = times(base, base);
        exponent >>= 1;
      }
      return result;
    }
  } // namespace detail

  //! \brief Thrown when an integer is raised to a negative integer power, as NumPy refuses it: no integer is the answer.
  class negative_power_error : public detail::tagged<std::domain_error>
  {
  public:

    //! \brief Builds the error. \param[in] message Human-readable cause.
    explicit negative_power_error(const std::string& message)
      : tagged(message)
    {}
  };

  /*!
   * \brief `a` to the power `b` of signed integers element by element, broadcast, as NumPy's: exactly, by repeated
   *        squaring, wrapped modulo 2ⁿ. \throws negative_power_error If an exponent is negative (NumPy's refusal: no
   *        integer is the answer). \throws dimension_error If the shapes do not broadcast.
   */
  template <std::signed_integral T>
  [[nodiscard]] tensor<T> pow(const tensor<T>& a,
                              const tensor<T>& b)
  {
    if (std::ranges::any_of(b.data(), [](T exponent) { return exponent < 0; })) {
      throw negative_power_error("Integers to negative integer powers are not allowed.");
    }
    return broadcast_apply(a, b, [](T x, T y) { return detail::integer_power(x, y); });
  }

  //! \brief The sum of every element, by pairwise halving (0 for an empty tensor), on the threads where they are many
  //!        (\ref detail::parallel_pairwise_sum): the same bits.
  template <typename T>
  [[nodiscard]] T sum(const tensor<T>& t)
  {
    return detail::parallel_pairwise_sum(t.data().data(), t.size());
  }

  //! \brief The sums along \p axis, by pairwise halving; a transpose's where its elements lie
  //!        (\ref detail::as_laid_reduced; each line's sum the same). \throws dimension_error If \p axis is not an axis.
  template <typename T>
  [[nodiscard]] tensor<T> sum(const tensor<T>& t,
                              std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return sum(elements, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk walk {detail::walk_along(t.shape(), axis)};
    buffer<T>               out(walk.outer * walk.inner);
    detail::pairwise_sums(t.data().data(), walk.outer, walk.extent, walk.inner, out.data());
    return tensor<T> {detail::without_axis(t.shape(), axis), std::move(out)};
  }

  //! \brief The sum of every element of a signed integer tensor, wrapped modulo 2ⁿ as NumPy's (in any order the same
  //!        bits: the unsigned sum is associative, so a transpose's elements are summed as they lie), by chunks on the
  //!        threads where they are many.
  template <std::signed_integral T>
  [[nodiscard]] T sum(const tensor<T>& t)
  {
    if (const auto laid {t.laid_out()}) {
      return sum(laid->first);
    }
    using unsigned_type = typename detail::arithmetic<T>::unsigned_type;
    const T* const             data   {t.data().data()};
    const std::size_t          count  {t.size()};
    const std::size_t          chunks {(count + detail::elementwise_chunk - 1) / detail::elementwise_chunk};
    std::vector<unsigned_type> partial(chunks, 0);
    detail::parallel_for(chunks, detail::elementwise_chunk, [&](std::size_t c) {
                           const std::size_t last {std::min((c + 1) * detail::elementwise_chunk, count)};
                           unsigned_type     total {0};
                           for (std::size_t i {c * detail::elementwise_chunk}; i < last; ++i) {
                             total += static_cast<unsigned_type>(data[i]);
                           }
                           partial[c] = total;
                         });
    unsigned_type total {0};
    for (const unsigned_type part : partial) {
      total += part;
    }
    return static_cast<T>(total);
  }

  //! \brief The sums along \p axis of a signed integer tensor, wrapped modulo 2ⁿ as NumPy's; a transpose's where its
  //!        elements lie (\ref detail::as_laid_reduced). \throws dimension_error If \p axis is not an axis.
  template <std::signed_integral T>
  [[nodiscard]] tensor<T> sum(const tensor<T>& t,
                              std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return sum(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::reduce_along(t, axis, [](const T* first, std::size_t count, std::size_t stride) {
                                  const typename detail::arithmetic<T>::plus plus {};
                                  T                                          total {0};
                                  for (std::size_t i {0}; i < count; ++i) {
                                    total = plus(total, first[i * stride]);
                                  }
                                  return total;
                                });
  }

  /*!
   * \brief The mean of every element. An empty tensor's mean is NaN, as NumPy's (which also warns).
   */
  template <typename T>
  [[nodiscard]] T mean(const tensor<T>& t)
  {
    return detail::divided_by_count(sum(t), t.size());
  }

  //! \brief The means along \p axis; a transpose's where its elements lie (\ref detail::as_laid_reduced).
  //!        \throws dimension_error If \p axis is not an axis.
  template <typename T>
  [[nodiscard]] tensor<T> mean(const tensor<T>& t,
                               std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return mean(elements, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk walk  {detail::walk_along(t.shape(), axis)};
    buffer<T>               out(walk.outer * walk.inner);
    detail::pairwise_sums(t.data().data(), walk.outer, walk.extent, walk.inner, out.data());
    for (T& x : out) {
      x = detail::divided_by_count(x, walk.extent);
    }
    return tensor<T> {detail::without_axis(t.shape(), axis), std::move(out)};
  }

  //! \brief The largest element (a NaN, if there is one), of a transpose's elements as they lie (in any order the
  //!        same). \throws dimension_error If \p t is empty.
  template <std::totally_ordered T>
  [[nodiscard]] T max(const tensor<T>& t)
  {
    if (const auto laid {t.laid_out()}) {
      return max(laid->first);
    }
    return detail::extreme(t.data().data(), t.size(), 1, std::greater<T> {});
  }

  //! \brief The smallest element (a NaN, if there is one), of a transpose's elements as they lie (in any order the
  //!        same). \throws dimension_error If \p t is empty.
  template <std::totally_ordered T>
  [[nodiscard]] T min(const tensor<T>& t)
  {
    if (const auto laid {t.laid_out()}) {
      return min(laid->first);
    }
    return detail::extreme(t.data().data(), t.size(), 1, std::less<T> {});
  }

  /*!
   * \brief The product of every element, in order (`numpy.prod`'s, whose multiplications are sequential: only its sums
   *        pair). An empty tensor's is 1.
   */
  template <typename T>
  [[nodiscard]] T prod(const tensor<T>& t)
  {
    const typename detail::arithmetic<T>::multiplies times   {};
    T                                                product {1};
    for (const T& x : t.data()) {
      product = times(product, x);
    }
    return product;
  }

  //! \brief The products along \p axis, each line in order; a transpose's where its elements lie
  //!        (\ref detail::as_laid_reduced). \throws dimension_error If \p axis is not an axis.
  template <typename T>
  [[nodiscard]] tensor<T> prod(const tensor<T>& t,
                               std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return prod(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::fold_along(t, axis, T {1}, typename detail::arithmetic<T>::multiplies {});
  }

  namespace detail {

    //! \brief Each line of \p t along \p axis replaced by its running \p step (`x₀`, `step(x₀, x₁)`, …), in order.
    template <typename T,
              typename Step>
    [[nodiscard]] tensor<T> scan_along(const tensor<T>& t,
                                       std::size_t      axis,
                                       const Step&      step)
    {
      const axis_walk walk {walk_along(t.shape(), axis)};
      buffer<T>       out(t.size());
      const T* const  in   {t.data().data()};
      if (walk.inner == 1) {
        parallel_for(walk.outer, walk.extent, [&](std::size_t o) { // each line its own, contiguous
                       const std::size_t first {o * walk.extent};
                       for (std::size_t k {0}; k < walk.extent; ++k) {
                         out[first + k] = k == 0 ? in[first] : step(out[first + k - 1], in[first + k]);
                       }
                     });
        return tensor<T> {t.shape(), std::move(out)};
      }
      // the lines are columns: a band of them per task, row after row (each line's steps in the same order)
      const std::size_t bands {(walk.inner + band_columns - 1) / band_columns};
      parallel_for(walk.outer * bands, walk.extent * band_columns, [&](std::size_t at) {
                     const std::size_t o     {at / bands};
                     const std::size_t first {(at % bands) * band_columns};
                     const std::size_t width {std::min(band_columns, walk.inner - first)};
                     const std::size_t base  {(o * walk.extent * walk.inner) + first};
                     for (std::size_t k {0}; k < walk.extent; ++k) {
                       const std::size_t row {base + (k * walk.inner)};
                       for (std::size_t w {0}; w < width; ++w) {
                         out[row + w] = k == 0 ? in[row + w] : step(out[row - walk.inner + w], in[row + w]);
                       }
                     }
                   });
      return tensor<T> {t.shape(), std::move(out)};
    }

    /*!
     * \brief The running products of a complex \p t along \p axis, in order, each as NumPy's loops compute it
     *        (\ref detail::numpy_multiply): its vector loop's for a line of two (one product), its reduction loop's
     *        past it; fused as \p loops says. The binding's `cumprod`. \throws dimension_error If \p axis is not an
     *        axis.
     */
    template <detail::split_complex C>
    [[nodiscard]] tensor<C> numpy_cumprod(const tensor<C>&   t,
                                          std::size_t        axis,
                                          const numpy_loops& loops = numpy_wheel_loops())
    {
      const bool vector {walk_along(t.shape(), axis).extent == 2};
      const auto multiply {[vector, &loops](const C& running, const C& x) {
                             return vector ? numpy_multiply(running, x, loops.products) : numpy_reduction_multiply(running, x, loops);
                           }};
      if (auto laid {as_laid_along(t, axis, [&multiply](const tensor<C>& elements, std::size_t along) {
                                     return scan_along(elements, along, multiply);
                                   })}) {
        return std::move(*laid);
      }
      return scan_along(t, axis, multiply);
    }

    //! \brief Whether \p a sorts before \p b as NumPy sorts reals: ascending, NaNs last.
    template <std::floating_point T>
    [[nodiscard]] bool sorts_before(T a,
                                    T b) noexcept
    {
      return std::isnan(b) ? !std::isnan(a) : a < b;
    }

    //! \brief Whether \p a sorts before \p b as integers sort: ascending.
    template <std::integral T>
    [[nodiscard]] bool sorts_before(T a,
                                    T b) noexcept
    {
      return a < b;
    }

    /*!
     * \brief Whether \p a sorts before \p b as NumPy sorts complex numbers (npysort's `CLT`): those with no NaN by the
     *        real parts then the imaginary parts, then those with a NaN imaginary part alone by the real parts, then a
     *        NaN real part alone by the imaginary parts, then both NaN (`R + Rj < R + nanj < nan + Rj < nan + nanj`).
     */
    template <split_complex C>
    [[nodiscard]] bool sorts_before(const C& a,
                                    const C& b) noexcept
    {
      const bool a_imaginary_nan {std::isnan(a.imag())};
      const bool b_imaginary_nan {std::isnan(b.imag())};
      if (a.real() < b.real()) {
        return !a_imaginary_nan || b_imaginary_nan;
      }
      if (a.real() > b.real()) {
        return b_imaginary_nan && !a_imaginary_nan;
      }
      if (a.real() == b.real() || (std::isnan(a.real()) && std::isnan(b.real()))) {
        return a.imag() < b.imag() || (b_imaginary_nan && !a_imaginary_nan);
      }
      return std::isnan(b.real());
    }
  } // namespace detail

  //! \brief The running sums along \p axis, in order, as `numpy.cumsum`. \throws dimension_error If \p axis is not an
  //!        axis.
  template <typename T>
  [[nodiscard]] tensor<T> cumsum(const tensor<T>& t,
                                 std::size_t      axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [](const tensor<T>& elements, std::size_t along) { return cumsum(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::scan_along(t, axis, typename detail::arithmetic<T>::plus {});
  }

  //! \brief The running products along \p axis, in order, as `numpy.cumprod`. \throws dimension_error If \p axis is
  //!        not an axis.
  template <typename T>
  [[nodiscard]] tensor<T> cumprod(const tensor<T>& t,
                                  std::size_t      axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [](const tensor<T>& elements, std::size_t along) { return cumprod(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::scan_along(t, axis, typename detail::arithmetic<T>::multiplies {});
  }

  namespace detail {
    //! \brief Runs this long or longer are sorted by their bits (\ref radix_sort); shorter ones by comparisons.
    inline constexpr std::size_t radix_sort_least {256};

    //! \brief The unsigned integer of \p T's width, whose order \ref order_key maps \p T's onto.
    template <typename T>
    using order_key_t = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;

    //! \brief The highest bit of \p U, a real's or an integer's sign.
    template <typename U>
    inline constexpr U sign_bit {U {1} << ((sizeof(U) * 8) - 1)};

    //! \brief \p x's bits as an unsigned integer ordered as \p x is by `<`: the sign bit set for a positive real,
    //!        every bit flipped for a negative one. A NaN and the zeros' signs are the caller's: −0 orders below +0.
    template <std::floating_point T>
    [[nodiscard]] order_key_t<T> order_key(T x) noexcept
    {
      using U = order_key_t<T>;
      const auto bits {std::bit_cast<U>(x)};
      return (bits & sign_bit<U>) != 0 ? static_cast<U>(~bits) : static_cast<U>(bits | sign_bit<U>);
    }

    //! \brief An integer's bits ordered as it is: its sign bit flipped.
    template <std::integral T>
    [[nodiscard]] order_key_t<T> order_key(T x) noexcept
    {
      using U = order_key_t<T>;
      return static_cast<U>(std::bit_cast<U>(x) ^ sign_bit<U>);
    }

    //! \brief The real whose \ref order_key is \p key.
    template <std::floating_point T>
    [[nodiscard]] T from_order_key(order_key_t<T> key) noexcept
    {
      using U = order_key_t<T>;
      return std::bit_cast<T>((key & sign_bit<U>) != 0 ? static_cast<U>(key & ~sign_bit<U>) : static_cast<U>(~key));
    }

    //! \brief The integer whose \ref order_key is \p key.
    template <std::integral T>
    [[nodiscard]] T from_order_key(order_key_t<T> key) noexcept
    {
      return std::bit_cast<T>(static_cast<order_key_t<T>>(key ^ sign_bit<order_key_t<T>>));
    }

    //! \brief How many keys of \p U hold each value of each byte: the byte at bit `8·b` counted in `[b]`.
    template <typename U>
    using byte_counts = std::array<std::array<std::size_t, 256>, sizeof(U)>;

    //! \brief Counts \p key's bytes in \p counts. Every byte is counted in the one read that makes the keys, where
    //!        a read per byte cost a fifth of the sort (10⁶ float64: 22.8 → 18.5 ms on x86-64, 12.1 → 9.5 on arm64).
    template <typename U>
    void count_bytes(byte_counts<U>& counts,
                     U               key) noexcept
    {
      for (std::size_t b {0}; b < sizeof(U); ++b) {
        ++counts[b][(key >> (8 * b)) & 0xffU];
      }
    }

    //! \brief Where part \p p of \p parts sharing \p count elements begins: the first `count % parts` one longer.
    [[nodiscard]] inline std::size_t part_begin(std::size_t count,
                                                std::size_t parts,
                                                std::size_t p) noexcept
    {
      return (count / parts * p) + std::min(p, count % parts);
    }

    /*!
     * \brief Sorts the \p count keys at \p keys stably by their bytes from the least significant, the indices at
     *        \p indices with them unless null, in `counts.size()` parts among the threads. Each pass places a part's
     *        keys of one byte value after the earlier parts' and moves each part's in its order, so equal keys keep
     *        their order whatever the parts: the bits of one counting sort. \p counts holds each part's counts of
     *        every byte of the keys as they lie, counted again for a part once a pass has moved them (one part's
     *        are the whole's, whatever their order); a byte that every key shares is skipped.
     *        \returns Whether the sorted keys and indices lie in \p key_spare and \p index_spare.
     */
    template <typename U>
    [[nodiscard]] bool radix_passes(U*                           keys,
                                    U*                           key_spare,
                                    std::int64_t*                indices,
                                    std::int64_t*                index_spare,
                                    std::size_t                  count,
                                    std::vector<byte_counts<U>>& counts)
    {
      const std::size_t parts      {counts.size()};
      const std::size_t work       {count / parts * 16};
      U*                key_from   {keys};
      U*                key_to     {key_spare};
      std::int64_t*     index_from {indices};
      std::int64_t*     index_to   {index_spare};
      bool              moved      {false};
      for (std::size_t b {0}; b < sizeof(U); ++b) {
        const std::size_t            shift {8 * b};
        std::array<std::size_t, 256> total {};
        for (const byte_counts<U>& part : counts) {
          std::transform(total.begin(), total.end(), part[b].begin(), total.begin(), std::plus {});
        }
        if (std::ranges::find(total, count) != total.end()) { // one byte value alone: in order already
          continue;
        }
        if (moved && parts > 1) {
          parallel_for(parts, work, [&](std::size_t p) {
                         std::array<std::size_t, 256> part {}; // a local array, which no store to a key can alias
                         const std::size_t            end {part_begin(count, parts, p + 1)};
                         for (std::size_t i {part_begin(count, parts, p)}; i < end; ++i) {
                           ++part[(key_from[i] >> shift) & 0xffU];
                         }
                         counts[p][b] = part;
                       });
        }
        std::size_t place {0};
        for (std::size_t v {0}; v < 256; ++v) {
          for (byte_counts<U>& part : counts) {
            const std::size_t held {part[b][v]};
            part[b][v] = place;
            place     += held;
          }
        }
        parallel_for(parts, work, [&](std::size_t p) {
                       // a local copy: a store to a key (std::uint64_t, std::size_t's type on LP64 Linux) may alias
                       // the counts where they lie, and each would be read again after it (10⁶ float64 on x86-64
                       // GCC: 22 → 27 ms)
                       std::array<std::size_t, 256> at {counts[p][b]};
                       const std::size_t            end {part_begin(count, parts, p + 1)};
                       if (index_from == nullptr) {
                         for (std::size_t i {part_begin(count, parts, p)}; i < end; ++i) {
                           key_to[at[(key_from[i] >> shift) & 0xffU]++] = key_from[i];
                         }
                         return;
                       }
                       for (std::size_t i {part_begin(count, parts, p)}; i < end; ++i) {
                         const std::size_t k {at[(key_from[i] >> shift) & 0xffU]++};
                         key_to[k]   = key_from[i];
                         index_to[k] = index_from[i];
                       }
                     });
        std::swap(key_from, key_to);
        std::swap(index_from, index_to);
        moved = true;
      }
      return key_from != keys;
    }

    /*!
     * \brief Sorts `[first, last)` by \ref order_key, a byte at a time from the least significant (by \ref radix_passes,
     *        a stable counting sort each, so equal keys keep their order; a byte that every key shares skipped), in
     *        \p parts among the threads.
     */
    template <typename T>
    void radix_sort(T*          first,
                    T*          last,
                    std::size_t parts = 1)
    {
      using U = order_key_t<T>;
      const auto                  count  {static_cast<std::size_t>(last - first)};
      const std::size_t           shares {std::clamp<std::size_t>(parts, 1, std::max<std::size_t>(count, 1))};
      buffer<U>                   keys(count);
      buffer<U>                   spare(count);
      std::vector<byte_counts<U>> counts(shares);
      parallel_for(shares, count / shares * 16, [&](std::size_t p) {
                     byte_counts<U>    part {}; // a local array, which no store to a key can alias
                     const std::size_t end {part_begin(count, shares, p + 1)};
                     for (std::size_t i {part_begin(count, shares, p)}; i < end; ++i) {
                       keys[i] = order_key(first[i]);
                       count_bytes(part, keys[i]);
                     }
                     counts[p] = part;
                   });
      const U* const sorted {radix_passes(keys.data(), spare.data(), nullptr, nullptr, count, counts) ? spare.data() : keys.data()};
      parallel_for(shares, count / shares * 16, [&](std::size_t p) {
                     for (std::size_t i {part_begin(count, shares, p)}; i < part_begin(count, shares, p + 1); ++i) {
                       first[i] = from_order_key<T>(sorted[i]);
                     }
                   });
    }

    /*!
     * \brief Sorts `[first, last)` stably as \ref sorts_before orders reals: the NaNs moved behind the rest in their
     *        order first, the rest by `<`, which tests for no NaN. A long run by \ref radix_sort, its zeros then
     *        rewritten with their signs in their order (the bits order −0 below +0, where `<` holds them equal); a
     *        short one by `std::stable_sort` with a lambda of its own, not the default `std::less`, which libc++ 22
     *        sorts by the bits from 1024 doubles on, −0 first. The radix sort in \p parts among the threads.
     */
    template <std::floating_point T>
    void sort_run(T*          first,
                  T*          last,
                  std::size_t parts = 1)
    {
      T* const numbers_end {std::stable_partition(first, last, [](T x) { return !std::isnan(x); })};
      if (static_cast<std::size_t>(numbers_end - first) < radix_sort_least) {
        std::stable_sort(first, numbers_end, [](T a, T b) { return a < b; });
        return;
      }
      std::vector<bool> negative_zeros; // each zero's sign, in their order
      for (const T* x {first}; x != numbers_end; ++x) {
        if (*x == T {0}) {
          negative_zeros.push_back(std::signbit(*x));
        }
      }
      radix_sort(first, numbers_end, parts);
      T* zero {std::lower_bound(first, numbers_end, T {0}, [](T a, T b) { return a < b; })};
      for (const bool negative : negative_zeros) {
        *zero++ = negative ? -T {0} : T {0};
      }
    }

    //! \brief The types whose indices `order_run` sorts by the elements' bits.
    template <typename T>
    concept radix_orderable = std::same_as<T, double> || std::same_as<T, float> || std::same_as<T, std::int64_t>;

    //! \brief A real's \ref order_key for an argsort: both zeros the same key, as `<` holds them equal (their indices
    //!        then order them).
    template <std::floating_point T>
    [[nodiscard]] order_key_t<T> argsort_key(T x) noexcept
    {
      return order_key(x == T {0} ? T {0} : x);
    }

    //! \brief An integer's \ref order_key for an argsort.
    [[nodiscard]] inline order_key_t<std::int64_t> argsort_key(std::int64_t x) noexcept
    {
      return order_key(x);
    }

    //! \brief Where a real's NaNs begin among the indices `[first, last)`, moved behind the rest in their order.
    template <std::floating_point T>
    [[nodiscard]] std::int64_t* numbers_end(std::int64_t* first,
                                            std::int64_t* last,
                                            const T*      values,
                                            std::size_t   stride)
    {
      return std::stable_partition(first, last, [&](std::int64_t k) { return !std::isnan(values[static_cast<std::size_t>(k) * stride]); });
    }

    //! \brief An integer has no NaN: every index is a number's.
    [[nodiscard]] inline std::int64_t* numbers_end(std::int64_t* /*first*/,
                                                   std::int64_t*       last,
                                                   const std::int64_t* /*values*/,
                                                   std::size_t /*stride*/)
    {
      return last;
    }

    /*!
     * \brief Sorts the indices `[first, last)` stably by their elements (`values[k · stride]`), as \ref sorts_before
     *        orders them: a run shorter than \ref radix_sort_least by `std::stable_sort` of each element's \ref
     *        argsort_key beside its index (a NaN's the largest key, past every number's), else the NaNs set apart in
     *        their order and the rest by \ref argsort_key, a byte at a time (\ref radix_passes, in \p parts among
     *        the threads: a stable counting sort of the keys and their indices together; a byte that every key shares
     *        skipped): equal elements by index either way. The keys side by side, where a comparison read two
     *        elements through their indices and asked for NaNs: 100 doubles, M1 Pro, 1.4 µs where it took 3.0.
     */
    template <radix_orderable T,
              typename Less>
    void order_run(std::int64_t* first,
                   std::int64_t* last,
                   const T*      values,
                   std::size_t   stride,
                   const Less& /*less*/,
                   std::size_t   parts = 1)
    {
      using U = order_key_t<T>;
      if (const auto n {static_cast<std::size_t>(last - first)}; n < radix_sort_least) {
        struct keyed {
          U            key;
          std::int64_t index;
        };
        std::array<keyed, radix_sort_least> run; // NOLINT(cppcoreguidelines-pro-type-member-init): the n written below are read
        for (std::size_t i {0}; i < n; ++i) {
          const T value {values[static_cast<std::size_t>(first[i]) * stride]};
          if constexpr (std::floating_point<T>) {
            run[i] = {std::isnan(value) ? std::numeric_limits<U>::max() : argsort_key(value), first[i]};
          }
          else {
            run[i] = {argsort_key(value), first[i]};
          }
        }
        std::stable_sort(run.begin(), run.begin() + static_cast<std::ptrdiff_t>(n), [](const keyed& a, const keyed& b) { return a.key < b.key; });
        for (std::size_t i {0}; i < n; ++i) {
          first[i] = run[i].index;
        }
        return;
      }
      std::int64_t* const         numbers_last {numbers_end(first, last, values, stride)};
      const auto                  count        {static_cast<std::size_t>(numbers_last - first)};
      const std::size_t           shares       {std::clamp<std::size_t>(parts, 1, std::max<std::size_t>(count, 1))};
      buffer<U>                   keys(count);
      buffer<U>                   key_spare(count);
      buffer<std::int64_t>        index_spare(count);
      std::vector<byte_counts<U>> counts(shares);
      parallel_for(shares, count / shares * 16, [&](std::size_t p) {
                     byte_counts<U>    part {}; // a local array, which no store to a key can alias
                     const std::size_t end {part_begin(count, shares, p + 1)};
                     for (std::size_t i {part_begin(count, shares, p)}; i < end; ++i) {
                       keys[i] = argsort_key(values[static_cast<std::size_t>(first[i]) * stride]);
                       count_bytes(part, keys[i]);
                     }
                     counts[p] = part;
                   });
      if (radix_passes(keys.data(), key_spare.data(), first, index_spare.data(), count, counts)) {
        std::copy_n(index_spare.data(), count, first);
      }
    }

    //! \brief Sorts the indices `[first, last)` stably by their elements, by comparisons (any other type), on the
    //!        caller's thread.
    template <typename T,
              typename Less>
    void order_run(std::int64_t* first,
                   std::int64_t* last,
                   const T* /*values*/,
                   std::size_t /*stride*/,
                   const Less&   less,
                   std::size_t /*parts*/ = 1)
    {
      std::stable_sort(first, last, less);
    }

    //! \brief Sorts `[first, last)` stably as integers sort.
    template <std::integral T>
    void sort_run(T* first,
                  T* last)
    {
      std::stable_sort(first, last);
    }

    //! \brief Sorts `[first, last)` as int64 sort: a long run by \ref radix_sort in \p parts among the threads (equal
    //!        integers are the same bits, so any order of them is the stable one).
    inline void sort_run(std::int64_t* first,
                         std::int64_t* last,
                         std::size_t   parts = 1)
    {
      if (static_cast<std::size_t>(last - first) < radix_sort_least) {
        std::stable_sort(first, last);
        return;
      }
      radix_sort(first, last, parts);
    }

    //! \brief Sorts `[first, last)` stably as \ref sorts_before orders complex numbers.
    template <split_complex C>
    void sort_run(C* first,
                  C* last)
    {
      std::stable_sort(first, last, [](const C& a, const C& b) { return sorts_before(a, b); });
    }

    //! \brief The pieces \ref parallel_sort_run sorts a line in for \p threads: the least power of four that many.
    [[nodiscard]] inline std::size_t merged_pieces(std::size_t threads) noexcept
    {
      std::size_t pieces {4};
      while (pieces < threads) {
        pieces *= 4;
      }
      return pieces;
    }

    /*!
     * \brief Sorts the \p count elements at \p data stably in \p pieces, a power of four, among the threads: each piece
     *        sorted apart by \p sort_piece, then the pieces merged in pairs by \p less (the order \p sort_piece sorts
     *        by), round after round, between \p data and a scratch buffer
     *        (`std::merge` takes the first piece's element of two equal ones, so the merge keeps their order). The
     *        rounds are even in number, so the last writes \p data.
     */
    template <typename T,
              typename SortRun,
              typename Less>
    void parallel_sort_run(T*             data,
                           std::size_t    count,
                           std::size_t    pieces,
                           const SortRun& sort_piece,
                           const Less&    less)
    {
      std::vector<std::size_t> bounds(pieces + 1);
      for (std::size_t k {0}; k <= pieces; ++k) {
        bounds[k] = part_begin(count, pieces, k);
      }
      parallel_for(pieces, count / pieces * 16, [&](std::size_t k) { sort_piece(data + bounds[k], data + bounds[k + 1]); });
      buffer<T> scratch(count);
      T*        from {data};
      T*        to   {scratch.data()};
      for (std::size_t width {1}; width < pieces; width *= 2) {
        const std::size_t pairs {(pieces + (2 * width) - 1) / (2 * width)};
        parallel_for(pairs, count / pairs, [&](std::size_t pair) {
                       const std::size_t first  {bounds[pair * 2 * width]};
                       const std::size_t middle {bounds[std::min((pair * 2 * width) + width, pieces)]};
                       const std::size_t last   {bounds[std::min((pair + 1) * 2 * width, pieces)]};
                       std::merge(from + first, from + middle, from + middle, from + last, to + first, less);
                     });
        std::swap(from, to);
      }
    }

    //! \brief Sorts one long line of \p count elements at \p run among \p threads: each pass of its radix sort shared
    //!        out (\ref radix_passes), the one-thread sort's bits with no merge.
    template <radix_orderable T>
    void sort_shared(T*          run,
                     std::size_t count,
                     std::size_t threads)
    {
      sort_run(run, run + count, threads);
    }

    //! \brief Sorts one long line of any other type among \p threads: in pieces, a power of four, then merged
    //!        (\ref parallel_sort_run).
    template <typename T>
    void sort_shared(T*          run,
                     std::size_t count,
                     std::size_t threads)
    {
      parallel_sort_run(run, count, merged_pieces(threads), [](T* first, T* last) { sort_run(first, last); },
                        [](const T& a, const T& b) { return sorts_before(a, b); });
    }

    //! \brief Sorts the indices of one long line among \p threads: each pass of its radix sort shared out.
    template <radix_orderable T,
              typename Less>
    void order_shared(std::int64_t* order,
                      std::size_t   count,
                      const T*      values,
                      std::size_t   stride,
                      const Less&   less,
                      std::size_t   threads)
    {
      order_run(order, order + count, values, stride, less, threads);
    }

    //! \brief Sorts the indices of one long line of any other type among \p threads: in pieces, then merged.
    template <typename T,
              typename Less>
    void order_shared(std::int64_t* order,
                      std::size_t   count,
                      const T*      values,
                      std::size_t   stride,
                      const Less&   less,
                      std::size_t   threads)
    {
      parallel_sort_run(order, count, merged_pieces(threads),
                        [&](std::int64_t* first, std::int64_t* last) { order_run(first, last, values, stride, less); }, less);
    }
  } // namespace detail

  /*!
   * \brief The elements sorted along \p axis, as `numpy.sort`: ascending, NaNs last, equal elements in their order
   *        (NumPy's `kind="stable"`; its default sort may order equal ones otherwise, which only a sign of zero shows).
   *
   * Lines enough for the threads are sorted one to a task; fewer, each is sorted in turn among the threads
   * (\ref detail::parallel_sort_run). A line along the last axis is sorted where it lies in the result.
   * \throws dimension_error If \p axis is not an axis.
   */
  template <typename T>
  [[nodiscard]] tensor<T> sort(const tensor<T>& t,
                               std::size_t      axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [](const tensor<T>& elements, std::size_t along) { return sort(elements, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk walk {detail::walk_along(t.shape(), axis)};
    const std::size_t       lines {walk.outer * walk.inner};
    buffer<T>               out(t.size());
    const T* const          in   {t.data().data()};
    const auto              gather {[&](std::size_t line, T* into) {
                                      const std::size_t first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                                      for (std::size_t k {0}; k < walk.extent; ++k) {
                                        into[k] = in[first + (k * walk.inner)];
                                      }
                                    }};
    const auto              scatter {[&](std::size_t line, const T* from) {
                                       const std::size_t first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                                       for (std::size_t k {0}; k < walk.extent; ++k) {
                                         out[first + (k * walk.inner)] = from[k];
                                       }
                                     }};
    const std::size_t       threads {detail::parallel_threads(walk.extent, 16)};
    if (threads >= 2 && detail::parallel_threads(lines, walk.extent * 16) * 2 <= threads) {
      buffer<T> line_buffer(walk.inner == 1 ? 0 : walk.extent);
      for (std::size_t line {0}; line < lines; ++line) {
        T* const run {walk.inner == 1 ? out.data() + (line * walk.extent) : line_buffer.data()};
        gather(line, run);
        detail::sort_shared(run, walk.extent, threads);
        if (walk.inner != 1) {
          scatter(line, run);
        }
      }
      return tensor<T> {t.shape(), std::move(out)};
    }
    detail::parallel_for(lines, walk.extent * 16, [&](std::size_t line) {
                           if (walk.inner == 1) {
                             T* const run {out.data() + (line * walk.extent)};
                             gather(line, run);
                             detail::sort_run(run, run + walk.extent);
                             return;
                           }
                           buffer<T> run(walk.extent);
                           gather(line, run.data());
                           detail::sort_run(run.data(), run.data() + walk.extent);
                           scatter(line, run.data());
                         });
    return tensor<T> {t.shape(), std::move(out)};
  }

  /*!
   * \brief The indices that sort the elements along \p axis, as `numpy.argsort` (its `kind="stable"`): of each line,
   *        in the order \ref sort puts its elements, equal ones by index. A long line is sorted among the threads
   *        (\ref detail::parallel_sort_run). \throws dimension_error If \p axis is not an axis.
   */
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> argsort(const tensor<T>& t,
                                             std::size_t      axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [](const tensor<T>& elements, std::size_t along) { return argsort(elements, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk walk {detail::walk_along(t.shape(), axis)};
    const std::size_t       lines {walk.outer * walk.inner};
    buffer<std::int64_t>    out(t.size());
    const T* const          in {t.data().data()};
    const std::size_t       threads {detail::parallel_threads(walk.extent, 16)};
    const bool              shared {threads >= 2 && detail::parallel_threads(lines, walk.extent * 16) * 2 <= threads};
    const auto              order_line {[&](std::size_t line, bool among_threads) {
                                          const std::size_t first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                                          const auto        value {[&](std::int64_t k) -> const T& {
                                                                     return in[first + (static_cast<std::size_t>(k) * walk.inner)];
                                                                   }};
                                          const auto        less {[&](std::int64_t a, std::int64_t b) { return detail::sorts_before(value(a), value(b)); }};
                                          buffer<std::int64_t> order(walk.extent);
                                          std::iota(order.begin(), order.end(), std::int64_t {0});
                                          const T* const line_values {in + first};
                                          if (among_threads) {
                                            detail::order_shared(order.data(), walk.extent, line_values, walk.inner, less, threads);
                                          }
                                          else {
                                            detail::order_run(order.data(), order.data() + walk.extent, line_values, walk.inner, less);
                                          }
                                          for (std::size_t k {0}; k < walk.extent; ++k) {
                                            out[first + (k * walk.inner)] = order[k];
                                          }
                                        }};
    if (shared) {
      for (std::size_t line {0}; line < lines; ++line) {
        order_line(line, true);
      }
    }
    else {
      detail::parallel_for(lines, walk.extent * 16, [&](std::size_t line) { order_line(line, false); });
    }
    return tensor<std::int64_t> {t.shape(), std::move(out)};
  }

  namespace detail {
    //! \brief \p kths ascending and each once, every one checked against \p extent.
    //! \throws index_error If a position is not below \p extent.
    [[nodiscard]] inline std::vector<std::size_t> partition_positions(std::vector<std::size_t> kths,
                                                                      std::size_t              extent)
    {
      std::sort(kths.begin(), kths.end());
      kths.erase(std::unique(kths.begin(), kths.end()), kths.end());
      if (!kths.empty() && kths.back() >= extent) {
        throw index_error("partition position " + std::to_string(kths.back()) + " is out of bounds for an extent of "
                          + std::to_string(extent));
      }
      return kths;
    }

    //! \brief Rearranges [\p first, \p first + \p count) by \p less so that each of the ascending \p kths holds
    //!        the element a sort puts there: `std::nth_element` over what lies past the previous one.
    template <typename It,
              typename Less>
    void select_positions(It                              first,
                          std::size_t                     count,
                          const std::vector<std::size_t>& kths,
                          const Less&                     less)
    {
      std::size_t from {0};
      for (const std::size_t k : kths) {
        std::nth_element(first + static_cast<std::ptrdiff_t>(from), first + static_cast<std::ptrdiff_t>(k),
                         first + static_cast<std::ptrdiff_t>(count), less);
        from = k + 1;
      }
    }
  } // namespace detail

  /*!
   * \brief The elements of each line along \p axis rearranged as `numpy.partition`: at each of \p kths the element
   *        \ref sort puts there (NaNs last, a complex number by its real part then its imaginary part), none before it
   *        that sorts after it, none after it that sorts before; the others in no order specified. By selection,
   *        `std::nth_element` between neighbouring positions, linear in the extent where \ref sort is not.
   * \throws dimension_error If \p axis is not an axis. \throws index_error If a position is past the extent.
   */
  template <typename T>
  [[nodiscard]] tensor<T> partition(const tensor<T>&                t,
                                    const std::vector<std::size_t>& kths,
                                    std::size_t                     axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [&kths](const tensor<T>& elements, std::size_t along) { return partition(elements, kths, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk        walk      {detail::walk_along(t.shape(), axis)};
    const std::vector<std::size_t> positions {detail::partition_positions(kths, walk.extent)};
    buffer<T>                      out(t.size());
    const T* const                 in        {t.data().data()};
    detail::parallel_for(walk.outer * walk.inner, walk.extent * 4, [&](std::size_t line) {
                           const std::size_t first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                           buffer<T>         run(walk.extent);
                           for (std::size_t k {0}; k < walk.extent; ++k) {
                             run[k] = in[first + (k * walk.inner)];
                           }
                           detail::select_positions(run.begin(), walk.extent, positions,
                                                    [](const T& a, const T& b) { return detail::sorts_before(a, b); });
                           for (std::size_t k {0}; k < walk.extent; ++k) {
                             out[first + (k * walk.inner)] = run[k];
                           }
                         });
    return tensor<T> {t.shape(), std::move(out)};
  }

  /*!
   * \brief The indices that partition each line along \p axis, as `numpy.argpartition`: of the elements \ref partition
   *        would put at each of \p kths and around it, by selection; equal elements in no order specified.
   * \throws dimension_error If \p axis is not an axis. \throws index_error If a position is past the extent.
   */
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> argpartition(const tensor<T>&                t,
                                                  const std::vector<std::size_t>& kths,
                                                  std::size_t                     axis)
  {
    if (auto laid {detail::as_laid_along(t, axis, [&kths](const tensor<T>& elements, std::size_t along) { return argpartition(elements, kths, along); })}) {
      return std::move(*laid);
    }
    const detail::axis_walk        walk      {detail::walk_along(t.shape(), axis)};
    const std::vector<std::size_t> positions {detail::partition_positions(kths, walk.extent)};
    buffer<std::int64_t>           out(t.size());
    const T* const                 in        {t.data().data()};
    detail::parallel_for(walk.outer * walk.inner, walk.extent * 4, [&](std::size_t line) {
                           const std::size_t    first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                           buffer<std::int64_t> order(walk.extent);
                           std::iota(order.begin(), order.end(), std::int64_t {0});
                           const auto value {[&](std::int64_t k) -> const T& {
                                               return in[first + (static_cast<std::size_t>(k) * walk.inner)];
                                             }};
                           detail::select_positions(order.begin(), walk.extent, positions, [&](std::int64_t a, std::int64_t b) {
                                                      return detail::sorts_before(value(a), value(b));
                                                    });
                           for (std::size_t k {0}; k < walk.extent; ++k) {
                             out[first + (k * walk.inner)] = order[k];
                           }
                         });
    return tensor<std::int64_t> {t.shape(), std::move(out)};
  }

  namespace detail {
    //! \brief `Σ a[i] · b[i]` of reals, their own conjugates: \ref chunked_dot.
    template <typename T>
    [[nodiscard]] T conjugated_chunks(const T*    a,
                                      const T*    b,
                                      std::size_t count)
    {
      return chunked_dot(a, b, count);
    }

    //! \brief `Σ conj(a[i]) · b[i]` of complex numbers: \ref chunked_conjugate_dot.
    template <split_complex C>
    [[nodiscard]] C conjugated_chunks(const C*    a,
                                      const C*    b,
                                      std::size_t count)
    {
      return chunked_conjugate_dot(a, b, count);
    }
  } // namespace detail

  /*!
   * \brief `Σ conj(a[i]) · b[i]` over every element of \p a and \p b in their row-major order, as `numpy.vdot`: the
   *        plain sum of products for reals, the conjugated one for complex numbers without a conjugated copy of \p a
   *        (\ref detail::chunked_conjugate_dot, BLAS's `zdotc`), both by chunks among the threads, the same on any
   *        number of them. \throws dimension_error If the two hold different counts of elements.
   */
  template <typename T>
  [[nodiscard]] T vdot(const tensor<T>& a,
                       const tensor<T>& b)
  {
    if (a.size() != b.size()) {
      throw dimension_error("vdot of " + std::to_string(a.size()) + " and " + std::to_string(b.size()) + " elements");
    }
    return detail::conjugated_chunks(a.data().data(), b.data().data(), a.size());
  }

  /*!
   * \brief \p order, indices along \p axis into \p key of its shape, each line's sorted stably by the elements of \p key
   *        they index, as `numpy.argsort` sorts (NaNs last): equal elements keep their places in \p order. A sort by
   *        the keys of `numpy.lexsort` in turn, from its least significant, each reading the key where it lies (no
   *        gather of the key into the order before its sort). The lines on the threads, or one long line among them.
   * \throws dimension_error If the shapes differ, \p axis is not an axis, or an index is out of the axis's range.
   */
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> argsort_by(const tensor<std::int64_t>& order,
                                                const tensor<T>&            key,
                                                std::size_t                 axis)
  {
    if (order.shape() != key.shape()) {
      throw dimension_error("argsort_by: the order and the key of one shape");
    }
    const detail::axis_walk   walk   {detail::walk_along(key.shape(), axis)};
    const auto                extent {static_cast<std::int64_t>(walk.extent)};
    const std::int64_t* const from   {order.data().data()};
    if (std::any_of(from, from + order.size(), [extent](std::int64_t k) { return k < 0 || k >= extent; })) {
      throw dimension_error("argsort_by: an index out of the axis's range");
    }
    const std::size_t    lines {walk.outer * walk.inner};
    buffer<std::int64_t> out(order.size());
    const T* const       in {key.data().data()};
    const std::size_t    threads {detail::parallel_threads(walk.extent, 16)};
    const bool           shared {threads >= 2 && detail::parallel_threads(lines, walk.extent * 16) * 2 <= threads};
    const auto           order_line {[&](std::size_t line, bool among_threads) {
                                       const std::size_t first {((line / walk.inner) * walk.extent * walk.inner) + (line % walk.inner)};
                                       const auto        value {[&](std::int64_t k) -> const T& {
                                                                  return in[first + (static_cast<std::size_t>(k) * walk.inner)];
                                                                }};
                                       const auto        less {[&](std::int64_t a, std::int64_t b) { return detail::sorts_before(value(a), value(b)); }};
                                       buffer<std::int64_t> run(walk.extent);
                                       for (std::size_t k {0}; k < walk.extent; ++k) {
                                         run[k] = from[first + (k * walk.inner)];
                                       }
                                       if (among_threads) {
                                         detail::order_shared(run.data(), walk.extent, in + first, walk.inner, less, threads);
                                       }
                                       else {
                                         detail::order_run(run.data(), run.data() + walk.extent, in + first, walk.inner, less);
                                       }
                                       for (std::size_t k {0}; k < walk.extent; ++k) {
                                         out[first + (k * walk.inner)] = run[k];
                                       }
                                     }};
    if (shared) {
      for (std::size_t line {0}; line < lines; ++line) {
        order_line(line, true);
      }
    }
    else {
      detail::parallel_for(lines, walk.extent * 16, [&](std::size_t line) { order_line(line, false); });
    }
    return tensor<std::int64_t> {key.shape(), std::move(out)};
  }

  namespace detail {
    //! \brief A real's NaN, which wins `numpy.argmax` and `numpy.argmin`.
    template <std::floating_point T>
    [[nodiscard]] bool wins_any_order(T x) noexcept
    {
      return std::isnan(x);
    }

    //! \brief An integer's: none.
    template <std::integral T>
    [[nodiscard]] bool wins_any_order(T /*x*/) noexcept
    {
      return false;
    }

    //! \brief Whether one of the \p count contiguous elements at \p first passes \p match: tested without a branch,
    //!        so the loop vectorises.
    template <typename T,
              typename Match>
    [[nodiscard]] bool holds(const T*     first,
                             std::size_t  count,
                             const Match& match) noexcept
    {
      unsigned hit {0};
      for (std::size_t i {0}; i < count; ++i) {
        hit |= static_cast<unsigned>(match(first[i]));
      }
      return hit != 0U;
    }

    //! \brief The index of the first of the contiguous elements at \p first that passes \p match, which one of them
    //!        does: blocks of 64 tested by \ref holds, then the block that holds it walked.
    template <typename T,
              typename Match>
    [[nodiscard]] std::size_t first_held(const T*     first,
                                         std::size_t  count,
                                         const Match& match) noexcept
    {
      constexpr std::size_t block {64};
      std::size_t           start {0};
      while (!holds(first + start, std::min(block, count - start), match)) {
        start += block;
      }
      std::size_t at {start};
      while (!match(first[at])) {
        ++at;
      }
      return at;
    }

    //! \brief The index of the first largest (\p larger `std::greater`) or smallest of \p count contiguous elements, as
    //!        NumPy's: the first NaN where there is one. Reals in two passes without a branch each, as fast as NumPy's
    //!        vectors: their extreme (\ref contiguous_extreme, a NaN where there is one), then the first element that
    //!        is it (zeros of both signs equal, so the first of either, as NumPy's).
    template <std::floating_point T,
              typename Order>
    [[nodiscard]] std::int64_t extreme_index(const T*     first,
                                             std::size_t  count,
                                             const Order& larger)
    {
      const T value {contiguous_extreme(first, count, larger)};
      if (std::isnan(value)) {
        return static_cast<std::int64_t>(first_held(first, count, [](T x) { return std::isnan(x); }));
      }
      return static_cast<std::int64_t>(first_held(first, count, [value](T x) { return x == value; }));
    }

    //! \brief \ref extreme_index of integers: the first that none after it passes.
    template <std::integral T,
              typename Order>
    [[nodiscard]] std::int64_t extreme_index(const T*     first,
                                             std::size_t  count,
                                             const Order& larger)
    {
      std::size_t best {0};
      for (std::size_t i {1}; i < count; ++i) {
        if (larger(first[i], first[best])) {
          best = i;
        }
      }
      return static_cast<std::int64_t>(best);
    }

    //! \brief \ref argmax or \ref argmin along \p axis by \p larger.
    template <typename T,
              typename Order>
    [[nodiscard]] tensor<std::int64_t> extreme_indices(const tensor<T>& t,
                                                       std::size_t      axis,
                                                       const Order&     larger)
    {
      const axis_walk walk {walk_along(t.shape(), axis)};
      if (walk.extent == 0) {
        throw dimension_error("attempt to get argmax or argmin of an empty sequence");
      }
      buffer<std::int64_t> out(walk.outer * walk.inner);
      const T* const       in {t.data().data()};
      if (walk.inner == 1) {
        parallel_for(walk.outer, walk.extent, [&](std::size_t line) {
                       out[line] = extreme_index(in + (line * walk.extent), walk.extent, larger);
                     });
        return tensor<std::int64_t> {without_axis(t.shape(), axis), std::move(out)};
      }
      // the lines are columns: a band of them per task, row after row, each column's first winner kept as its own
      // line's walk keeps it (a NaN's at once, else the first of equals)
      const std::size_t bands {(walk.inner + band_columns - 1) / band_columns};
      parallel_for(walk.outer * bands, walk.extent * band_columns, [&](std::size_t at) {
                     const std::size_t                     o     {at / bands};
                     const std::size_t                     first {(at % bands) * band_columns};
                     const std::size_t                     width {std::min(band_columns, walk.inner - first)};
                     const T* const                        base  {in + (o * walk.extent * walk.inner) + first};
                     std::array<std::size_t, band_columns> best {};
                     std::array<bool, band_columns>        won {};
                     for (std::size_t w {0}; w < width; ++w) {
                       won[w] = wins_any_order(base[w]); // the first element itself a NaN
                     }
                     for (std::size_t k {1}; k < walk.extent; ++k) {
                       const T* const row {base + (k * walk.inner)};
                       for (std::size_t w {0}; w < width; ++w) {
                         if (won[w]) {
                           continue;
                         }
                         if (wins_any_order(row[w])) {
                           best[w] = k;
                           won[w]  = true;
                         }
                         else if (larger(row[w], base[(best[w] * walk.inner) + w])) {
                           best[w] = k;
                         }
                       }
                     }
                     for (std::size_t w {0}; w < width; ++w) {
                       out[(o * walk.inner) + first + w] = static_cast<std::int64_t>(best[w]);
                     }
                   });
      return tensor<std::int64_t> {without_axis(t.shape(), axis), std::move(out)};
    }

    //! \brief \ref extreme_index of the \p count contiguous elements at \p first, by chunks on the threads: each chunk's
    //!        own, then the first of the chunks' (a NaN's chunk wins at once, the earliest of equal ones otherwise).
    template <typename T,
              typename Order>
    [[nodiscard]] std::int64_t parallel_extreme_index(const T*     first,
                                                      std::size_t  count,
                                                      const Order& larger)
    {
      const std::size_t         chunks {(count + elementwise_chunk - 1) / elementwise_chunk};
      std::vector<std::int64_t> best(chunks);
      parallel_for(chunks, elementwise_chunk, [&](std::size_t c) {
                     const std::size_t start {c * elementwise_chunk};
                     best[c] = static_cast<std::int64_t>(start) + extreme_index(first + start, std::min(elementwise_chunk, count - start), larger);
                   });
      std::int64_t winner {best[0]};
      for (const std::int64_t candidate : best) {
        const T& x {first[candidate]};
        if (wins_any_order(x)) {
          return candidate; // the earliest chunk's NaN: chunks are in order
        }
        if (larger(x, first[winner])) {
          winner = candidate;
        }
      }
      return winner;
    }
  } // namespace detail

  //! \brief The flat index of the first largest element, as `numpy.argmax` (the first NaN where there is one).
  //!        \throws dimension_error If \p t is empty.
  template <typename T>
  [[nodiscard]] std::int64_t argmax(const tensor<T>& t)
  {
    if (t.size() == 0) {
      throw dimension_error("attempt to get argmax of an empty sequence");
    }
    return detail::parallel_extreme_index(t.data().data(), t.size(), std::greater<T> {});
  }

  //! \brief The flat index of the first smallest element, as `numpy.argmin` (the first NaN where there is one).
  //!        \throws dimension_error If \p t is empty.
  template <typename T>
  [[nodiscard]] std::int64_t argmin(const tensor<T>& t)
  {
    if (t.size() == 0) {
      throw dimension_error("attempt to get argmin of an empty sequence");
    }
    return detail::parallel_extreme_index(t.data().data(), t.size(), std::less<T> {});
  }

  //! \brief The index of the first largest element of every line along \p axis, as `numpy.argmax`. \throws
  //!        dimension_error If \p axis is not an axis, or is empty.
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> argmax(const tensor<T>& t,
                                            std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return argmax(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::extreme_indices(t, axis, std::greater<T> {});
  }

  //! \brief The index of the first smallest element of every line along \p axis, as `numpy.argmin`. \throws
  //!        dimension_error If \p axis is not an axis, or is empty.
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> argmin(const tensor<T>& t,
                                            std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return argmin(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::extreme_indices(t, axis, std::less<T> {});
  }

  /*!
   * \brief The indices of the nonzero elements (`x != T {}`: a NaN is one), one tensor per axis, in C order, as
   *        `numpy.nonzero`: by chunks on the threads, each chunk's counted, then its indices written at its offset.
   *        A chunk walks its elements' indices as an odometer (one division per axis at its start, none after) and
   *        writes every element's, the place advancing by one where it is nonzero, without a branch; into a buffer of
   *        its own, whose last write may run one past its part.
   */
  template <typename T>
  [[nodiscard]] std::vector<tensor<std::int64_t>> nonzero(const tensor<T>& t)
  {
    const std::vector<std::size_t>& shape  {t.shape()};
    const T* const                  data   {t.data().data()};
    const std::size_t               count  {t.size()};
    const std::size_t               rank   {shape.size()};
    const std::size_t               chunk  {detail::elementwise_chunk};
    const std::size_t               chunks {(count + chunk - 1) / chunk};
    std::vector<std::size_t>        offsets(chunks + 1, 0);
    detail::parallel_for(chunks, chunk, [&](std::size_t c) {
                           const std::size_t last {std::min((c + 1) * chunk, count)};
                           offsets[c + 1] = static_cast<std::size_t>(std::count_if(data + (c * chunk), data + last, [](const T& x) { return x != T {}; }));
                         });
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    const std::size_t                 found {offsets.back()};
    std::vector<buffer<std::int64_t>> out(rank);
    for (buffer<std::int64_t>& axis_out : out) {
      axis_out = buffer<std::int64_t>(found);
    }
    detail::parallel_for(chunks, chunk * rank, [&](std::size_t c) {
                           const std::size_t        first {c * chunk};
                           const std::size_t        last  {std::min(first + chunk, count)};
                           const std::size_t        span  {last - first + 1}; // one past the part: the last write's
                           buffer<std::int64_t>     scratch(span * rank);
                           std::vector<std::size_t> coordinate(rank);
                           std::size_t              rest  {first};
                           for (std::size_t a {rank}; a-- > 0;) {
                             coordinate[a] = rest % shape[a];
                             rest         /= shape[a];
                           }
                           std::size_t at {0};
                           for (std::size_t k {first}; k < last; ++k) {
                             for (std::size_t a {0}; a < rank; ++a) {
                               scratch[(a * span) + at] = static_cast<std::int64_t>(coordinate[a]);
                             }
                             at += static_cast<std::size_t>(data[k] != T {});
                             for (std::size_t a {rank}; a-- > 0;) { // the next element's indices
                               if (++coordinate[a] < shape[a]) {
                                 break;
                               }
                               coordinate[a] = 0;
                             }
                           }
                           for (std::size_t a {0}; a < rank; ++a) {
                             std::copy_n(scratch.data() + (a * span), at, out[a].data() + offsets[c]);
                           }
                         });
    std::vector<tensor<std::int64_t>> indices;
    indices.reserve(rank);
    for (buffer<std::int64_t>& axis_out : out) {
      indices.emplace_back(std::vector<std::size_t> {found}, std::move(axis_out));
    }
    return indices;
  }

  //! \brief The number of nonzero elements (`x != T {}`: a NaN is one), as `numpy.count_nonzero` without an axis: by
  //!        chunks on the threads, each chunk's counted without a branch, then the counts summed; a transpose's as its
  //!        elements lie (\ref tensor::laid_out), none copied.
  template <typename T>
  [[nodiscard]] std::size_t count_nonzero(const tensor<T>& t)
  {
    if (const auto laid {t.laid_out()}) {
      return count_nonzero(laid->first);
    }
    const auto&              values {t.data()}; // indexed: a buffer of bools has no data()
    const std::size_t        count  {t.size()};
    const std::size_t        chunk  {detail::elementwise_chunk};
    const std::size_t        chunks {(count + chunk - 1) / chunk};
    std::vector<std::size_t> found(chunks, 0);
    detail::parallel_for(chunks, chunk, [&](std::size_t c) {
                           const std::size_t last  {std::min((c + 1) * chunk, count)};
                           std::size_t       total {0};
                           for (std::size_t k {c * chunk}; k < last; ++k) {
                             total += static_cast<std::size_t>(values[k] != T {});
                           }
                           found[c] = total;
                         });
    return std::accumulate(found.begin(), found.end(), std::size_t {0});
  }

  //! \brief The number of nonzero elements (`x != T {}`) along \p axis, as `numpy.count_nonzero`. \throws
  //!        dimension_error If \p axis is not an axis.
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> count_nonzero(const tensor<T>& t,
                                                   std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return count_nonzero(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::fold_along(t, axis, std::int64_t {0},
                              [](std::int64_t total, const T& x) { return total + static_cast<std::int64_t>(x != T {}); });
  }

  /*!
   * \brief The elements of \p t at \p indices along \p axis, the other axes matched, as `numpy.take_along_axis`:
   *        \p indices of \p t's rank and shape but along the axis (any extent there), each in `[0, extent)`; read
   *        directly, on the threads.
   * \throws dimension_error If the shapes do not match so, or an index is out of its range.
   */
  template <typename T>
  [[nodiscard]] tensor<T> take_along_axis(const tensor<T>&            t,
                                          const tensor<std::int64_t>& indices,
                                          std::size_t                 axis)
  {
    const detail::axis_walk walk    {detail::walk_along(t.shape(), axis)};
    bool                    matched {indices.rank() == t.rank()};
    for (std::size_t k {0}; matched && k < t.rank(); ++k) {
      matched = k == axis || indices.shape()[k] == t.shape()[k];
    }
    if (!matched) {
      throw dimension_error("take_along_axis: the indices' shape is the tensor's but along the axis");
    }
    const auto extent {static_cast<std::int64_t>(t.shape()[axis])};
    if (std::ranges::any_of(indices.data(), [extent](std::int64_t i) { return i < 0 || i >= extent; })) {
      throw dimension_error("take_along_axis: an index out of the axis's range");
    }
    const std::size_t   count {indices.shape()[axis]};
    const std::size_t   inner {walk.inner};
    buffer<T>           out(indices.size());
    const T* const      in    {t.data().data()};
    const std::int64_t* at    {indices.data().data()};
    detail::parallel_for(indices.size() / std::max<std::size_t>(inner, 1), inner, [&](std::size_t row) {
                           const std::size_t o {row / std::max<std::size_t>(count, 1)};
                           for (std::size_t i {0}; i < inner; ++i) {
                             const auto index {static_cast<std::size_t>(at[(row * inner) + i])};
                             out[(row * inner) + i] = in[(((o * walk.extent) + index) * inner) + i];
                           }
                         });
    return tensor<T> {indices.shape(), std::move(out)};
  }

  //! \brief What `take` does with an index outside its axis, as `numpy.take`'s `mode`: refuse it, take it modulo
  //!        the extent, or take the nearer end.
  enum class take_mode : unsigned char
  {
    raise,
    wrap,
    clip,
  };

  /*!
   * \brief The elements of \p t at \p indices along \p axis, as `numpy.take`: the result's shape \p t's with the axis
   *        replaced by \p indices' shape. Under take_mode::raise a negative index counts from the axis's end; under
   *        wrap an index is taken modulo the extent; under clip, at the nearer end. Each index read once, then the
   *        elements copied on the threads.
   * \throws index_error Under take_mode::raise, for the first index outside the axis, in NumPy's words, unless
   *         the axes before \p axis hold no element (NumPy then checks none); under any mode, from an empty axis
   *         where the result has elements, or under wrap with any index.
   * \throws dimension_error If \p axis is not an axis, or the result's elements overflow.
   */
  template <typename T>
  [[nodiscard]] tensor<T> take(const tensor<T>&            t,
                               const tensor<std::int64_t>& indices,
                               std::size_t                 axis,
                               take_mode                   mode)
  {
    if (axis >= t.rank()) {
      throw dimension_error("take: axis " + std::to_string(axis) + " is out of bounds for a tensor of rank "
                            + std::to_string(t.rank()));
    }
    const std::vector<std::size_t>& shape {t.shape()};
    const auto                      at    {shape.begin() + static_cast<std::ptrdiff_t>(axis)};
    std::vector<std::size_t>        out_shape(shape.begin(), at);
    out_shape.insert(out_shape.end(), indices.shape().begin(), indices.shape().end());
    out_shape.insert(out_shape.end(), at + 1, shape.end());
    const std::size_t outer  {detail::element_count(shape.begin(), at)};
    const std::size_t inner  {detail::element_count(at + 1, shape.end())};
    const std::size_t count  {indices.size()};
    const std::size_t total  {detail::element_count(out_shape.begin(), out_shape.end())};
    const std::size_t extent {shape[axis]};
    if (extent == 0 && (total != 0 || (mode == take_mode::wrap && count != 0))) {
      throw index_error("cannot do a non-empty take from an empty axes.");
    }
    const auto                  signed_extent {static_cast<std::int64_t>(extent)};
    const buffer<std::int64_t>& index         {indices.data()};
    const auto                  outside       {[&](std::int64_t value) {
                                                 return index_error("index " + std::to_string(value) + " is out of bounds for axis " + std::to_string(axis)
                                                                    + " with size " + std::to_string(extent));
                                               }};
    if (total == 0) {
      for (std::size_t k {0}; mode == take_mode::raise && outer != 0 && k < count; ++k) {
        if (index[k] < -signed_extent || index[k] >= signed_extent) {
          throw outside(index[k]);
        }
      }
      return tensor<T> {std::move(out_shape), buffer<T>(0)};
    }
    std::vector<std::size_t> offsets(count);
    for (std::size_t k {0}; k < count; ++k) {
      std::int64_t i {index[k]};
      if (mode == take_mode::wrap) {
        i %= signed_extent;
        i += i < 0 ? signed_extent : 0;
      }
      else if (mode == take_mode::clip) {
        i = std::clamp<std::int64_t>(i, 0, signed_extent - 1);
      }
      else if (i < -signed_extent || i >= signed_extent) {
        throw outside(i);
      }
      else {
        i += i < 0 ? signed_extent : 0;
      }
      offsets[k] = static_cast<std::size_t>(i);
    }
    buffer<T>      out(total);
    const T* const in {t.data().data()};
    detail::parallel_for(outer * count, inner, [&](std::size_t row) {
                           const std::size_t o {row / count};
                           const T* const    from {in + (((o * extent) + offsets[row % count]) * inner)};
                           for (std::size_t i {0}; i < inner; ++i) {
                             out[(row * inner) + i] = from[i];
                           }
                         });
    return tensor<T> {std::move(out_shape), std::move(out)};
  }

  namespace detail {
    //! \brief A line with more positions than these is sorted whole rather than selected position by position.
    inline constexpr std::size_t select_positions_sorted {8};

    /*!
     * \brief Of the \p count elements at \p row, the one a stable sort (\ref sort_run) puts at \p k, from the one
     *        \p chosen that a selection put there, equal to it under \ref sorts_before. A zero (either sign) or a
     *        NaN (any payload) is not alone in its class, and the class's member of the same rank in \p row's
     *        order is the stable sort's.
     */
    template <std::floating_point T>
    [[nodiscard]] T stable_choice(const T*    row,
                                  std::size_t count,
                                  std::size_t k,
                                  T           chosen)
    {
      const bool nan {std::isnan(chosen)};
      if (!nan && chosen != T {0}) {
        return chosen;
      }
      std::size_t first {0}; // the class's first rank: the elements below a zero, or every one that is no NaN
      for (std::size_t i {0}; i < count; ++i) {
        first += static_cast<std::size_t>(nan ? !std::isnan(row[i]) : row[i] < T {0});
      }
      std::size_t rank {k - first};
      std::size_t i    {0};
      for (;; ++i) { // the class holds rank k: its member of that rank is met before the row ends
        if (nan ? std::isnan(row[i]) : row[i] == T {0}) {
          if (rank == 0) {
            break;
          }
          --rank;
        }
      }
      return row[i];
    }

    //! \brief An integer's class under `<` is itself alone.
    template <std::integral T>
    [[nodiscard]] T stable_choice(const T* /*row*/,
                                  std::size_t /*count*/,
                                  std::size_t /*k*/,
                                  T chosen)
    {
      return chosen;
    }

    //! \brief A part of a line this short or shorter is left to `std::nth_element`, position by position.
    inline constexpr std::size_t select_keys_short {32};

    /*!
     * \brief `[first, first + i)` the elements of `[first, last)` for which \p below holds, the others after them:
     *        Lomuto's partition without a branch, each element swapped into place and the boundary moved by the
     *        predicate's answer, where a branch on it, taken at random, mispredicts on half of them.
     * \returns The boundary, `first + i`.
     */
    template <typename T,
              typename Below>
    [[nodiscard]] T* partition_without_branches(T*           first,
                                                T*           last,
                                                const Below& below) noexcept
    {
      T* boundary {first};
      for (T* at {first}; at != last; ++at) {
        const T value {*at};
        *at       = *boundary;
        *boundary = value;
        boundary += static_cast<std::ptrdiff_t>(below(value));
      }
      return boundary;
    }

    /*!
     * \brief The elements `[line + lo, line + hi)` (no NaN among them) put in place at the \p m positions \p keys
     *        (ascending, distinct, each in `[lo, hi)`) as a sort of them by `<` would: partitioned around the median
     *        of three (by \ref partition_without_branches, those below it, then, none being below it, those equal), the
     *        keys on either side selected there, the smaller side by a call, the larger by the loop; past \p depth
     *        partitions, or in a part of \ref select_keys_short elements or fewer, `std::nth_element` at each key
     *        over the part above the one before. 10^5 doubles, M1 Pro: one quantile's two positions 0.19 ms, where
     *        `std::nth_element` at each took 1.15, three quantiles' six 0.33 ms (2.1).
     */
    template <typename T>
    void select_keys(T*                 line,
                     std::size_t        lo,
                     std::size_t        hi,
                     const std::size_t* keys,
                     std::size_t        m,
                     std::size_t        depth)
    {
      while (m > 0) {
        if (depth == 0 || hi - lo <= select_keys_short) {
          std::size_t from {lo};
          for (std::size_t j {0}; j < m; ++j) {
            std::nth_element(line + from, line + keys[j], line + hi);
            from = keys[j] + 1;
          }
          return;
        }
        --depth;
        const T           a        {line[lo]};
        const T           b        {line[lo + ((hi - lo) / 2)]};
        const T           c        {line[hi - 1]};
        const T           pivot    {std::max(std::min(a, b), std::min(std::max(a, b), c))};
        const std::size_t below    {static_cast<std::size_t>(partition_without_branches(line + lo, line + hi, [pivot](T x) { return x < pivot; }) - line)};
        const std::size_t equal    {below != lo ? below
                                             : static_cast<std::size_t>(partition_without_branches(line + lo, line + hi, [pivot](T x) { return !(pivot < x); }) - line)};
        std::size_t       in_below {0};
        while (in_below < m && keys[in_below] < below) {
          ++in_below;
        }
        std::size_t past_equal {in_below}; // a key among the pivot's equals is in place
        while (past_equal < m && keys[past_equal] < equal) {
          ++past_equal;
        }
        if (below - lo < hi - equal) {     // the part below by a call, the part above by the loop
          select_keys(line, lo, below, keys, in_below, depth);
          lo    = equal;
          keys += past_equal;
          m    -= past_equal;
        }
        else {
          select_keys(line, equal, hi, keys + past_equal, m - past_equal, depth);
          hi = below;
          m  = in_below;
        }
      }
    }

    /*!
     * \brief Into \p out, the elements of the \p count at \p row that a stable sort puts at the \p m positions
     *        \p at, \p work holding \p count elements of scratch: the row's NaNs copied to the end of \p work, past
     *        every other element as \ref sorts_before puts them, then \ref select_keys at the distinct positions
     *        among the others (a position among the NaNs one of them), then \ref stable_choice; more positions than
     *        \ref select_positions_sorted, the row sorted whole. `<` orders the elements but NaNs as \ref
     *        sorts_before does.
     */
    template <typename T>
    requires std::floating_point<T> || std::integral<T>
    void select_row(const T*            row,
                    std::size_t         count,
                    const std::int64_t* at,
                    std::size_t         m,
                    T*                  work,
                    T*                  out)
    {
      if (m > select_positions_sorted) {
        std::copy(row, row + count, work);
        sort_run(work, work + count);
        for (std::size_t j {0}; j < m; ++j) {
          out[j] = work[static_cast<std::size_t>(at[j])];
        }
        return;
      }
      std::size_t valid {count}; // the elements no NaN, at the front of work
      if constexpr (std::floating_point<T>) {
        std::size_t front {0};
        std::size_t back  {count};
        for (std::size_t i {0}; i < count; ++i) {
          if (std::isnan(row[i])) {
            work[--back] = row[i];
          }
          else {
            work[front++] = row[i];
          }
        }
        valid = front;
      }
      else {
        std::copy(row, row + count, work);
      }
      std::array<std::size_t, select_positions_sorted> order {};
      for (std::size_t j {0}; j < m; ++j) { // sorted by insertion: eight at most
        const auto  k {static_cast<std::size_t>(at[j])};
        std::size_t i {j};
        for (; i > 0 && order[i - 1] > k; --i) {
          order[i] = order[i - 1];
        }
        order[i] = k;
      }
      std::size_t keys {0}; // the distinct positions among those no NaN, in order
      for (std::size_t j {0}; j < m; ++j) {
        if (order[j] < valid && (keys == 0 || order[keys - 1] != order[j])) {
          order[keys++] = order[j];
        }
      }
      select_keys(work, 0, valid, order.data(), keys, 2 * static_cast<std::size_t>(std::bit_width(valid)));
      for (std::size_t j {0}; j < m; ++j) {
        const auto k {static_cast<std::size_t>(at[j])};
        out[j] = stable_choice(row, count, k, work[k]);
      }
    }

    //! \brief A complex row is sorted whole: its classes under \ref sorts_before are zeros and NaNs in either part.
    template <split_complex C>
    void select_row(const C*            row,
                    std::size_t         count,
                    const std::int64_t* at,
                    std::size_t         m,
                    C*                  work,
                    C*                  out)
    {
      std::copy(row, row + count, work);
      sort_run(work, work + count);
      for (std::size_t j {0}; j < m; ++j) {
        out[j] = work[static_cast<std::size_t>(at[j])];
      }
    }
  } // namespace detail

  /*!
   * \brief Of each line along the last axis of \p t, the elements its stable sort (\ref sort) puts at the
   *        positions \p positions names, as `sort(t)[..., positions]` reads them, without the sort: each line's
   *        positions found by selection (\ref detail::select_row), the lines on the threads. \p positions has shape
   *        `(m,)`, the same for every line, or the lines' shape and `m`; the result, the lines' shape and `m`.
   * \throws dimension_error If \p t has no axis, \p positions has neither shape, or a position is not in a line.
   */
  template <typename T>
  [[nodiscard]] tensor<T> select_along_last(const tensor<T>&            t,
                                            const tensor<std::int64_t>& positions)
  {
    if (t.rank() == 0 || positions.rank() == 0) {
      throw dimension_error("select_along_last: a tensor and positions of rank 1 or more");
    }
    const std::vector<std::size_t> lead(t.shape().begin(), t.shape().end() - 1);
    const std::size_t              count {t.shape().back()};
    const std::size_t              m     {positions.shape().back()};
    const bool                     every {positions.rank() == 1};
    if (!every && !std::equal(lead.begin(), lead.end(), positions.shape().begin(), positions.shape().end() - 1)) {
      throw dimension_error("select_along_last: positions of shape (m,) or the lines' shape and m");
    }
    const auto extent {static_cast<std::int64_t>(count)};
    if (std::ranges::any_of(positions.data(), [extent](std::int64_t k) { return k < 0 || k >= extent; })) {
      throw dimension_error("select_along_last: a position out of the lines");
    }
    std::vector<std::size_t> shape {lead};
    shape.push_back(m);
    const std::size_t   lines      {std::accumulate(lead.begin(), lead.end(), std::size_t {1}, std::multiplies {})};
    buffer<T>           out(lines * m);
    const T* const      in         {t.data().data()};
    const std::int64_t* at         {positions.data().data()};
    const std::size_t   block      {std::max<std::size_t>(1, 4096 / std::max<std::size_t>(count, 1))}; // rows a task takes
    const std::size_t   blocks     {(lines + block - 1) / block};
    detail::parallel_for(blocks, block * count * 16, [&](std::size_t b) {
                           buffer<T> work(count);
                           for (std::size_t line {b * block}; line < std::min(lines, (b + 1) * block); ++line) {
                             detail::select_row(in + (line * count), count, at + (every ? 0 : line * m), m, work.data(),
                                                out.data() + (line * m));
                           }
                         });
    return tensor<T> {std::move(shape), std::move(out)};
  }

  namespace detail {
    //! \brief The lags \ref numerical::correlate sums together: a block's sums held in registers (four AVX2 vectors
    //!        of doubles) through the terms of `v`.
    inline constexpr std::size_t correlation_block {16};

    //! \brief `sum + x · y` of a real or an integer (wrapped) correlation's terms.
    template <typename T>
    [[nodiscard]] T correlation_step(const T& sum,
                                     const T& x,
                                     const T& y)
    {
      return typename arithmetic<T>::plus {}(sum, typename arithmetic<T>::multiplies {}(x, y));
    }

    //! \brief `sum + x · conj(y)` of a complex correlation's terms, NumPy's product rounded.
    template <split_complex C>
    [[nodiscard]] C correlation_step(const C& sum,
                                     const C& x,
                                     const C& y)
    {
      return sum + numpy_multiply(x, std::conj(y), false);
    }
  } // namespace detail

  /*!
   * \brief The cross-correlation `c[k] = Σₙ a[n + k] · conj(v[n])` of two vectors over the lags \p first …
   *        `first + count − 1` (from `−(len v − 1)`, the full range's first, to `len a − 1`), as `numpy.correlate`'s:
   *        each lag's sum in the order of `v`'s terms, a complex product NumPy's rounded one (no infinity recovered),
   *        an integer's wrapped; the lags on the threads, by blocks (\ref detail::correlation_block lags), those of a
   *        block where `v` lies within `a` summed together, a term of each per term of `v` (in vectors, each lag's sum still
   *        its own), the others one by one.
   */
  template <typename T>
  [[nodiscard]] tensor<T> correlate(const tensor<T>& a,
                                    const tensor<T>& v,
                                    std::ptrdiff_t   first,
                                    std::size_t      count)
  {
    constexpr std::size_t    block {detail::correlation_block};
    const auto               n     {static_cast<std::ptrdiff_t>(a.size())};
    const auto               m     {static_cast<std::ptrdiff_t>(v.size())};
    const T* const           x     {a.data().data()};
    const T* const           y     {v.data().data()};
    buffer<T>                out(count);
    detail::parallel_for((count + block - 1) / block, block * static_cast<std::size_t>(m), [&](std::size_t b) {
                           const std::size_t    lags {std::min(block, count - (b * block))};
                           const std::ptrdiff_t k    {first + static_cast<std::ptrdiff_t>(b * block)};
                           if (lags == block && k >= 0 && k + static_cast<std::ptrdiff_t>(block) + m <= n + 1) {
                             std::array<T, block> sum {};
                             for (std::ptrdiff_t j {0}; j < m; ++j) {
                               for (std::size_t l {0}; l < block; ++l) {
                                 sum[l] = detail::correlation_step(sum[l], x[j + k + static_cast<std::ptrdiff_t>(l)], y[j]);
                               }
                             }
                             std::copy(sum.begin(), sum.end(), out.data() + (b * block));
                             return;
                           }
                           for (std::size_t l {0}; l < lags; ++l) {
                             const std::ptrdiff_t lag {k + static_cast<std::ptrdiff_t>(l)};
                             T                    sum {};
                             for (std::ptrdiff_t j {std::max<std::ptrdiff_t>(0, -lag)}; j < std::min(m, n - lag); ++j) {
                               sum = detail::correlation_step(sum, x[j + lag], y[j]);
                             }
                             out[(b * block) + l] = sum;
                           }
                         });
    return tensor<T> {{count}, std::move(out)};
  }

  /*!
   * \brief Where each element of \p v would go in the sorted line \p a to keep it sorted, as `numpy.searchsorted`: the
   *        first such place (\p right false) or the last, in \ref detail::sorts_before's order (NaNs last).
   *        \throws dimension_error If \p a is not a vector.
   */
  template <typename T>
  [[nodiscard]] tensor<std::int64_t> searchsorted(const tensor<T>& a,
                                                  const tensor<T>& v,
                                                  bool             right = false)
  {
    if (a.rank() != 1) {
      throw dimension_error("searchsorted: a sorted vector");
    }
    const T* const first {a.data().data()};
    const T* const last {first + a.size()};
    const auto     less {[](const T& x, const T& y) { return detail::sorts_before(x, y); }};
    return detail::parallel_map(v, [&](const T& x) {
                                  const T* const at {right ? std::upper_bound(first, last, x, less) : std::lower_bound(first, last, x, less)};
                                  return static_cast<std::int64_t>(at - first);
                                });
  }

  //! \brief The largest elements along \p axis; a transpose's where its elements lie (\ref detail::as_laid_reduced).
  //!        \throws dimension_error If \p axis is not an axis or is empty.
  template <std::totally_ordered T>
  [[nodiscard]] tensor<T> max(const tensor<T>& t,
                              std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return max(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::extremes_along(t, axis, std::greater<T> {});
  }

  //! \brief The smallest elements along \p axis; a transpose's where its elements lie (\ref detail::as_laid_reduced).
  //!        \throws dimension_error If \p axis is not an axis or is empty.
  template <std::totally_ordered T>
  [[nodiscard]] tensor<T> min(const tensor<T>& t,
                              std::size_t      axis)
  {
    if (auto laid {detail::as_laid_reduced(t, axis, [](const tensor<T>& elements, std::size_t along) { return min(elements, along); })}) {
      return std::move(*laid);
    }
    return detail::extremes_along(t, axis, std::less<T> {});
  }

  /*!
   * \brief \p t repeated along its axes of extent 1 and new leading ones to \p shape, as `numpy.broadcast_to` (a copy:
   *        a tensor's elements are contiguous): each row of the result copied from its row of \p t, or filled with
   *        its one element where the last axis broadcasts, the rows on the threads.
   * \throws dimension_error If \p t's shape does not broadcast to \p shape.
   */
  template <typename T>
  [[nodiscard]] tensor<T> broadcast_to(const tensor<T>&         t,
                                       std::vector<std::size_t> shape)
  {
    const std::vector<std::size_t>& from {t.shape()};
    bool                            fits {from.size() <= shape.size()};
    for (std::size_t i {0}; fits && i < from.size(); ++i) {
      const std::size_t have {from[from.size() - 1 - i]};
      fits = have == 1 || have == shape[shape.size() - 1 - i];
    }
    if (!fits) {
      throw dimension_error("broadcast_to: the shape " + detail::shape_text(from) + " does not broadcast to "
                            + detail::shape_text(shape));
    }
    const std::size_t total {detail::element_count(shape.begin(), shape.end())};
    buffer<T>         out(total);
    if (total == 0) {
      return tensor<T> {std::move(shape), std::move(out)};
    }
    const std::vector<std::size_t> strides {detail::broadcast_strides(from, shape.size())};
    const std::size_t              inner   {shape.empty() ? 1 : shape.back()};
    const bool                     spread  {!shape.empty() && strides.back() == 0}; // the last axis repeats one element
    const T* const                 in      {t.data().data()};
    detail::parallel_for(total / inner, inner, [&](std::size_t row) {
                           std::size_t rest {row};
                           std::size_t at {0};
                           for (std::size_t axis {shape.size() - (shape.empty() ? 0 : 1)}; axis-- > 0;) {
                             at   += (rest % shape[axis]) * strides[axis];
                             rest /= shape[axis];
                           }
                           T* const into {out.data() + (row * inner)};
                           if (spread) {
                             std::fill_n(into, inner, in[at]);
                           }
                           else {
                             std::copy_n(in + at, inner, into);
                           }
                         });
    return tensor<T> {std::move(shape), std::move(out)};
  }

  /*!
   * \brief The same elements in the same order under another shape, shared with \p t (no copy).
   * \throws dimension_error If the shapes hold different counts of elements.
   */
  template <typename T>
  [[nodiscard]] tensor<T> reshape(const tensor<T>&         t,
                                  std::vector<std::size_t> shape)
  {
    std::size_t count {1};
    for (const std::size_t extent : shape) {
      count = detail::checked_mul(count, extent);
    }
    if (count != t.size()) {
      throw dimension_error("cannot reshape a tensor of size " + std::to_string(t.size()) + " into shape "
                            + detail::shape_text(shape));
    }
    return t.reshaped(std::move(shape)); // the same elements, shared: no copy
  }

  /*!
   * \brief The \p offset diagonal of each matrix of \p t (its last two axes), as `numpy.linalg.diagonal`: above the
   *        main diagonal for a positive \p offset, below for a negative one: a view (\ref tensor::diagonal_view), no element
   *        copied but a few; the batch's shape, then the diagonal's length (0 where \p offset passes the matrix).
   * \throws dimension_error If \p t has fewer than two axes.
   */
  template <typename T>
  [[nodiscard]] tensor<T> diagonal(const tensor<T>& t,
                                   std::ptrdiff_t   offset)
  {
    const std::vector<std::size_t>& shape {t.shape()};
    if (shape.size() < 2) {
      throw dimension_error("diagonal: a matrix or a stack of matrices (rank >= 2)");
    }
    const std::size_t rows      {shape[shape.size() - 2]};
    const std::size_t cols      {shape[shape.size() - 1]};
    const std::size_t magnitude {offset < 0 ? std::size_t {0} - static_cast<std::size_t>(offset) : static_cast<std::size_t>(offset)};
    const std::size_t r0        {offset < 0 ? magnitude : 0};
    const std::size_t c0        {offset < 0 ? 0 : magnitude};
    const std::size_t length    {r0 < rows && c0 < cols ? std::min(rows - r0, cols - c0) : 0};
    return t.diagonal_view(r0, c0, length);
  }

  namespace detail {
    //! \brief The first column of row \p i past the part to and below its \p k diagonal (\p lower), or the first column
    //!        of the part to and above it (else), within `[0, cols]`; \p k clamped first, so `i + k` cannot overflow.
    [[nodiscard]] inline std::size_t triangle_split(std::size_t    i,
                                                    std::size_t    rows,
                                                    std::size_t    cols,
                                                    std::ptrdiff_t k,
                                                    bool           lower)
    {
      const auto     r    {static_cast<std::ptrdiff_t>(rows)};
      const auto     c    {static_cast<std::ptrdiff_t>(cols)};
      const auto     band {std::clamp<std::ptrdiff_t>(k, -r - 1, c + 1)};
      const auto     edge {static_cast<std::ptrdiff_t>(i) + band + static_cast<std::ptrdiff_t>(lower)};
      return static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(edge, 0, c));
    }
  } // namespace detail

  /*!
   * \brief The matrices of \p t (its last two axes) zero above their \p k diagonal (\p lower) or below it (else), as
   *        `numpy.tril` and `numpy.triu`: each row's kept part copied and the rest zeroed, by rows on the threads.
   * \throws dimension_error If \p t has fewer than two axes.
   */
  template <typename T>
  [[nodiscard]] tensor<T> triangle(const tensor<T>& t,
                                   std::ptrdiff_t   k,
                                   bool             lower)
  {
    const std::vector<std::size_t>& shape {t.shape()};
    if (shape.size() < 2) {
      throw dimension_error("triangle: a matrix or a stack of matrices (rank >= 2)");
    }
    if (const auto laid {t.laid_out()}) { // its matrices' axes the last two as its elements lie: zeroed there
      const std::vector<std::size_t>& order {laid->second};
      const std::size_t               rank  {order.size()};
      const bool                      kept  {order[rank - 2] == rank - 2 && order[rank - 1] == rank - 1};
      if (kept || (order[rank - 2] == rank - 1 && order[rank - 1] == rank - 2)) {                     // a matrix's transpose: the other side of −k
        const auto           reach  {static_cast<std::ptrdiff_t>(shape[rank - 2] + shape[rank - 1])}; // −k defined, the same split
        const std::ptrdiff_t within {std::clamp(k, -reach, reach)};
        return triangle(laid->first, kept ? within : -within, kept == lower).transposed(detail::view_axes(order));
      }
    }
    const std::size_t rows  {shape[shape.size() - 2]};
    const std::size_t cols  {shape[shape.size() - 1]};
    const std::size_t count {t.size()};
    buffer<T>         out(count);
    if (count == 0) {
      return tensor<T> {shape, std::move(out)};
    }
    const T* const in {t.data().data()};
    detail::parallel_for(count / cols, cols * detail::memory_element_weight, [&](std::size_t line) {
                           const std::size_t split {detail::triangle_split(line % rows, rows, cols, k, lower)};
                           const std::size_t first {lower ? 0 : split};          // the kept columns: [first, last)
                           const std::size_t last  {lower ? split : cols};
                           T* const          row   {out.data() + (line * cols)};
                           std::fill_n(row, first, T {});
                           std::copy_n(in + (line * cols) + first, last - first, row + first);
                           std::fill_n(row + last, cols - last, T {});
                         });
    return tensor<T> {shape, std::move(out)};
  }

  /*!
   * \brief The row and the column indices of the \p rows × \p cols matrix's part to and below its \p k diagonal
   *        (\p lower) or to and above it (else), in row-major order, as `numpy.tril_indices` and
   *        `numpy.triu_indices`: each row's count, their offsets, then the rows written on the threads.
   */
  [[nodiscard]] inline std::array<tensor<std::int64_t>, 2> triangle_indices(std::size_t    rows,
                                                                            std::size_t    cols,
                                                                            std::ptrdiff_t k,
                                                                            bool           lower)
  {
    std::vector<std::size_t> offsets(rows + 1, 0);
    for (std::size_t i {0}; i < rows; ++i) {
      const std::size_t split {detail::triangle_split(i, rows, cols, k, lower)};
      offsets[i + 1] = offsets[i] + (lower ? split : cols - split);
    }
    const std::size_t     found {offsets.back()};
    buffer<std::int64_t>  row_of(found);
    buffer<std::int64_t>  col_of(found);
    detail::parallel_for(rows, cols * detail::memory_element_weight, [&](std::size_t i) {
                           const std::size_t split {detail::triangle_split(i, rows, cols, k, lower)};
                           const std::size_t at     {offsets[i]};
                           auto              column {static_cast<std::int64_t>(lower ? 0 : split)};
                           for (std::size_t j {at}; j < offsets[i + 1]; ++j) {
                             row_of[j] = static_cast<std::int64_t>(i);
                             col_of[j] = column++;
                           }
                         });
    return {tensor<std::int64_t> {{found}, std::move(row_of)}, tensor<std::int64_t> {{found}, std::move(col_of)}};
  }

  //! \brief A tensor of \p shape with every element \p value.
  template <typename T>
  [[nodiscard]] tensor<T> full(std::vector<std::size_t> shape,
                               const T&                 value)
  {
    std::size_t count {1};
    for (const std::size_t extent : shape) {
      count = detail::checked_mul(count, extent);
    }
    buffer<T> values(count); // its pages first touched by the threads that fill them
    detail::parallel_fill(values.data(), count, value);
    return tensor<T> {std::move(shape), std::move(values)};
  }

  //! \brief A tensor of \p shape full of zeros (each thread's share zeroed as the C library zeroes).
  template <typename T>
  [[nodiscard]] tensor<T> zeros(std::vector<std::size_t> shape)
  {
    std::size_t count {1};
    for (const std::size_t extent : shape) {
      count = detail::checked_mul(count, extent);
    }
    buffer<T> values(count);
    detail::parallel_zero(values.data(), count);
    return tensor<T> {std::move(shape), std::move(values)};
  }

  /*!
   * \brief The square matrix with the vector \p v on its \p k diagonal (above the main one for a positive \p k) and
   *        zeros elsewhere, as `numpy.diag` of a vector: of order `len v + |k|`.
   * \throws dimension_error If \p v is not a vector, or the square's size overflows.
   */
  template <typename T>
  [[nodiscard]] tensor<T> diag(const tensor<T>& v,
                               std::ptrdiff_t   k)
  {
    if (v.rank() != 1) {
      throw dimension_error("diag: a vector");
    }
    const std::size_t length    {v.size()};
    const std::size_t magnitude {k < 0 ? std::size_t {0} - static_cast<std::size_t>(k) : static_cast<std::size_t>(k)};
    const std::size_t n         {length + magnitude}; // within range: |k| ≤ 2⁶³, a vector's length below it
    const std::size_t count     {detail::checked_mul(n, n)};
    buffer<T>         values(count);
    detail::parallel_zero(values.data(), count);
    const std::size_t r0   {k < 0 ? magnitude : 0};
    const std::size_t c0   {k < 0 ? 0 : magnitude};
    const T* const    from {v.data().data()};
    for (std::size_t i {0}; i < length; ++i) {
      values[((r0 + i) * n) + c0 + i] = from[i];
    }
    return tensor<T> {{n, n}, std::move(values)};
  }

  //! \brief A tensor of \p shape full of ones.
  template <typename T>
  [[nodiscard]] tensor<T> ones(std::vector<std::size_t> shape)
  {
    return full<T>(std::move(shape), static_cast<T>(1));
  }

  //! \brief The `n × n` identity.
  template <typename T>
  [[nodiscard]] tensor<T> eye(std::size_t n)
  {
    buffer<T> out(detail::checked_mul(n, n), T {});
    for (std::size_t i {0}; i < n; ++i) {
      out[(i * n) + i] = static_cast<T>(1);
    }
    return tensor<T> {{n, n}, std::move(out)};
  }

  /*!
   * \brief `start, start + step, …` below \p stop (above it for a negative step), as NumPy's `arange`: its
   *        length is `ceil((stop − start) / step)`, its first two elements \p start itself (a zero's sign
   *        kept) and `start + step`, and element `i` after them `start + i·delta` with
   *        `delta = (start + step) − start`, the step as the first two elements hold it: rounded once where
   *        \p fused (a fused multiply-add, as NumPy's macOS arm64 wheels compute it), else the product rounded
   *        first (NumPy's other wheels), which can differ in the last bits.
   * \throws dimension_error If \p step is zero or not finite.
   */
  [[nodiscard]] inline tensor<double> arange(double start,
                                             double stop,
                                             double step,
                                             bool   fused = true)
  {
    if (step == 0.0 || !std::isfinite(step) || !std::isfinite(start) || !std::isfinite(stop)) {
      throw dimension_error("arange needs finite bounds and a finite, non-zero step");
    }
    const double        length            {std::ceil((stop - start) / step)};
    if (!(length < 0x1p64)) { // past std::size_t, or an infinite span: no conversion holds it
      throw dimension_error("arange: the length does not fit in std::size_t");
    }
    const std::size_t   count             {length > 0.0 ? static_cast<std::size_t>(length) : 0};
    buffer<double>      out(count);
    const double        second            {start + step};
    const double        delta             {second - start};
    if (count > 0) {
      out[0] = start;
    }
    if (count > 1) {
      out[1] = second;
    }
    if (fused) {
      for (std::size_t i {2}; i < count; ++i) {
        out[i] = std::fma(static_cast<double>(i), delta, start);
      }
    }
    else {
      for (std::size_t i {2}; i < count; ++i) {
        // the product rounded by itself, `i · delta − 0`, so that no compiler fuses it into the sum
        out[i] = start + std::fma(static_cast<double>(i), delta, -0.0);
      }
    }
    return tensor<double> {{count}, std::move(out)};
  }

  /*!
   * \brief \p count values evenly spaced from \p start to \p stop, both included, as NumPy's `linspace`:
   *        element `i` is `start + i·step` with `step = (stop − start) / (count − 1)`, and the last is
   *        \p stop exactly. Equal ends, infinite ones too, are every element.
   */
  [[nodiscard]] inline tensor<double> linspace(double      start,
                                               double      stop,
                                               std::size_t count)
  {
    buffer<double>      out(count);
    const double        step              {count > 1 && start != stop ? (stop - start) / static_cast<double>(count - 1) : 0.0};
    for (std::size_t i {0}; i < count; ++i) {
      // The product rounded before the sum, as NumPy's linspace computes it in two operations. A compiler
      // may fuse `i * step` into the addition after it (GCC does, across statements, wherever there is a
      // fused multiply-add); a product computed by fma, `i * step - 0`, is exactly the rounded one, signed
      // zero included, and no multiplication is left to fuse.
      const double offset {std::fma(static_cast<double>(i), step, -0.0)};
      out[i] = start + offset;
    }
    if (count > 1) {
      out[count - 1] = stop;
    }
    return tensor<double> {{count}, std::move(out)};
  }
} // namespace numerical

#endif // NUMERICAL_TENSOR_OPS_HPP
