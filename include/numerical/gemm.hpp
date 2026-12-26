/*!
 * \file gemm.hpp
 * \brief The matrix product kernel behind `matrix * matrix` and the einsum matmul path.
 *
 * `C += A·B` over row-major buffers, in the loop structure of BLIS (Van Zee and van de Geijn, 2015):
 * the depth is cut into panels of \ref numerical::detail::gemm_kc, each operand's panel is copied once
 * into a contiguous layout the inner loop reads at unit stride (A in slivers of \ref
 * numerical::detail::gemm_mr rows, B in slivers of \ref numerical::detail::gemm_nr columns), and a
 * register tile of `gemm_mr × gemm_nr` elements of C accumulates a whole panel's depth before it is
 * written back. Each element of C is read into the tile at the start of a panel and written back at its
 * end, so every element is summed in ascending order of the depth, exactly as the plain i-k-j loop
 * does, on any number of threads: with the compiler's multiply-add contraction off, the two agree to
 * the bit.
 *
 * For `float` and `double` under GCC and Clang the tile is held in vectors of the target's native width
 * (16 bytes, 32 with AVX), which both compilers keep in registers; elsewhere it is a plain array.
 */
#ifndef NUMERICAL_GEMM_HPP
#define NUMERICAL_GEMM_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <atomic>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GNUC__) && defined(__aarch64__)
#  include <arm_neon.h>
#  define NUMERICAL_NEON_COMPILED // the arm64 fused tile is compiled in (tested with #ifdef only)
#endif

#include "reproducible.hpp"
#include "parallel.hpp"
#include "amx.hpp"
#include "buffer.hpp"
#include "simd.hpp"
#include "x86.hpp"

// A function kept out of its callers: inlined, it spent GCC's growth budget for the whole translation unit, and the
// products, the Cholesky factorisation and the LU solve lost their own inlining (one arm64 thread, GCC 14: a product of
// order 8 0.29 → 0.33 µs, a Cholesky factorisation of order 17 0.77 → 0.87 µs, a solve of order 512 0.47 → 0.54 ms).
#if !defined(NUMERICAL_OUT_OF_LINE)
#  if defined(_MSC_VER) && !defined(__clang__)
#    define NUMERICAL_OUT_OF_LINE __declspec(noinline)
#  else
#    define NUMERICAL_OUT_OF_LINE [[gnu::noinline]] // NOLINT(cppcoreguidelines-macro-usage): an attribute, which no function can stand for
#  endif
#endif

#if defined(__clang__)
// A block's depth loop kept scalar: vectorised, Clang sums its terms in order but splits each multiply-add (which
// -ffp-contract=on lets it fuse, not makes it) into a product and a sum, the last terms fused: one element rounded
// two ways, where the packed kernels fuse every term.
#  define NUMERICAL_SCALAR_DEPTH _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#  define NUMERICAL_SCALAR_DEPTH
#endif

#if defined(__GNUC__)
// A block's loops unrolled whole, so that each of its sums stays in a register: GCC at -O2 does not unroll them,
// and kept the sums in memory (a product of order 17 on one arm64 core: 2.0 µs, against 0.31 under Clang).
#  define NUMERICAL_UNROLL_BLOCK _Pragma("GCC unroll 32")
#else
#  define NUMERICAL_UNROLL_BLOCK
#endif

namespace numerical {

  /*!
   * \brief The kernels a `double` matrix product can run on (a `float` one too on arm64), from the most portable. Each is used only where the
   *        processor has it: NEON on every arm64 chip, the AVX ones where `cpuid` reports them, the Apple AMX on an
   *        M1 to M4 chip whose self-test passes (see x86.hpp and amx.hpp).
   */
  enum class gemm_path : std::uint8_t
  {
    portable = 0, //!< The compiler's vectors (16 bytes on x86-64 wheels), as the compiler rounds `c + a·b` (see gemm).
    neon     = 1, //!< arm64's vectors with fused multiply-adds, for `double` and `float`.
    avx2     = 2, //!< AVX2 with fused multiply-adds.
    avx512   = 3, //!< AVX-512 with fused multiply-adds.
    amx      = 4, //!< The Apple AMX coprocessor, fused multiply-adds; the products it does not suit on the NEON path's tile.
  };
} // namespace numerical

namespace numerical::detail {

  //! \brief Whether the NEON path's tile is compiled in: on every arm64 target GCC or Clang builds.
#ifdef NUMERICAL_NEON_COMPILED
  inline constexpr bool neon_compiled {true};
#else
  inline constexpr bool neon_compiled {false};
#endif

  //! \brief Whether \p path can run here.
  [[nodiscard]] inline bool gemm_path_usable(gemm_path path) noexcept
  {
    switch (path) {
#ifdef NUMERICAL_X86_COMPILED
      case gemm_path::avx2:   return cpu_features().avx2_fma;
      case gemm_path::avx512: return cpu_features().avx512f;
#endif
      case gemm_path::neon:   return neon_compiled;
      case gemm_path::amx:    return amx_usable();
      default:                return path == gemm_path::portable;
    }
  }

  //! \brief The most capable path that can run here, \p most at the highest.
  [[nodiscard]] inline gemm_path best_gemm_path(gemm_path most) noexcept
  {
    for (auto p {static_cast<int>(most)}; p > 0; --p) {
      if (gemm_path_usable(static_cast<gemm_path>(p))) {
        return static_cast<gemm_path>(p);
      }
    }
    return gemm_path::portable;
  }

  //! \brief The most capable path products may take, as \ref numerical::limit_gemm_path set it: none is probed until a
  //!        product (or a question) reaches it, so a cap below the AMX keeps its instructions from ever running.
  [[nodiscard]] inline std::atomic<gemm_path>& gemm_path_cap() noexcept
  {
    static std::atomic<gemm_path> cap {gemm_path::amx};
    return cap;
  }

  //! \brief The path \ref gemm_path_current found last, packed with the cap it was found under (`cap · 8 + path`); 0xFF
  //!        before any.
  [[nodiscard]] inline std::atomic<std::uint8_t>& gemm_path_found() noexcept
  {
    static std::atomic<std::uint8_t> found {0xFF};
    return found;
  }

  /*!
   * \brief The path the next `double` product takes: the portable one in the reproducible mode, else the most capable one
   *        under the cap that runs here (each path's probe is made once). Kept with its cap, one load, where each call
   *        walked the paths down from the cap through their probes' guards: every small step of a decomposition asks (an
   *        LU of order 100 through `dgetrf_` on one AVX2 core spent 5 % of its time here). A race stores the same value
   *        twice.
   */
  [[nodiscard]] inline gemm_path gemm_path_current() noexcept
  {
    if (reproducible()) {
      return gemm_path::portable;
    }
    const unsigned cap   {static_cast<unsigned>(gemm_path_cap().load(std::memory_order_relaxed))};
    const unsigned found {gemm_path_found().load(std::memory_order_relaxed)};
    if (found >> 3U == cap) {
      return static_cast<gemm_path>(found & 7U);
    }
    const gemm_path path {best_gemm_path(static_cast<gemm_path>(cap))};
    gemm_path_found().store(static_cast<std::uint8_t>((cap << 3U) | static_cast<unsigned>(path)), std::memory_order_relaxed);
    return path;
  }

  /*!
   * \brief Whether the tile a `double` or `float` product past the plain loop runs on fuses each term (\ref
   *        gemm_rows rounds its own so): `double` on arm64's NEON and AMX paths, `float` on the NEON tile there. The x86-64
   *        tiles' `double` takes \c term_rounding::x86_fused; the vector tile, and so the portable path, rounds as
   *        the compiler does, as the plain loop then does. On arm64 every cap but the portable one runs the NEON or the
   *        AMX path, so the cap alone answers: one load, where the path in use took an order-4 product on one arm64
   *        core from 10.6 to 13.3 ns (the cap, 11.5).
   */
  [[nodiscard]] inline bool rows_fuse() noexcept
  {
#ifdef NUMERICAL_NEON_COMPILED
    return !reproducible() && gemm_path_cap().load(std::memory_order_relaxed) != gemm_path::portable;
#else
    return false;
#endif
  }

#ifdef NUMERICAL_NEON_COMPILED
  //! \brief `y[i] += f · x[i]` for \p count elements on arm64, each one fused multiply-add, the tail's as the vectors':
  //!        as the NEON and AMX tiles round every term, whatever the compiler contracts (a subtraction passes `−f`,
  //!        whose negation is exact).
  inline void neon_scaled_add(double*       y,
                              const double* x,
                              double        f,
                              std::size_t   count) noexcept
  {
    const float64x2_t splat {vdupq_n_f64(f)};
    std::size_t       i     {0};
    for (; i + 8 <= count; i += 8) { // four independent vectors a step: one chain each would wait on its own load
      vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), splat, vld1q_f64(x + i)));
      vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), splat, vld1q_f64(x + i + 2)));
      vst1q_f64(y + i + 4, vfmaq_f64(vld1q_f64(y + i + 4), splat, vld1q_f64(x + i + 4)));
      vst1q_f64(y + i + 6, vfmaq_f64(vld1q_f64(y + i + 6), splat, vld1q_f64(x + i + 6)));
    }
    for (; i + 2 <= count; i += 2) {
      vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), splat, vld1q_f64(x + i)));
    }
    for (; i < count; ++i) {
      y[i] = std::fma(f, x[i], y[i]);
    }
  }

  //! \brief `neon_scaled_add` for `float`, as the NEON tile rounds its terms. Under Clang the loop of `std::fma`, which
  //!        it vectorises with a check that \p y and \p x do not overlap, then free to interleave the vectors' loads and
  //!        stores (under GCC, which leaves that loop scalar, the vectors by hand).
  inline void neon_scaled_add(float*       y,
                              const float* x,
                              float        f,
                              std::size_t  count) noexcept
  {
    std::size_t i           {0};
#  if !defined(__clang__)
    const float32x4_t splat {vdupq_n_f32(f)};
    for (; i + 16 <= count; i += 16) { // four independent vectors a step
      vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), splat, vld1q_f32(x + i)));
      vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), splat, vld1q_f32(x + i + 4)));
      vst1q_f32(y + i + 8, vfmaq_f32(vld1q_f32(y + i + 8), splat, vld1q_f32(x + i + 8)));
      vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(y + i + 12), splat, vld1q_f32(x + i + 12)));
    }
    for (; i + 4 <= count; i += 4) {
      vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), splat, vld1q_f32(x + i)));
    }
#  endif
    for (; i < count; ++i) {
      y[i] = std::fma(f, x[i], y[i]);
    }
  }

  //! \brief `y[i] −= Σₜ f[t] · x[(t · ldx) + i]` for \p count elements on arm64, each element a chain of fused
  //!        multiply-adds through the terms in ascending order (`neon_scaled_add` with `−f[t]`, term after term),
  //!        eight elements held in registers.
  inline void neon_subtract_products(double*       y,
                                     const double* f,
                                     const double* x,
                                     std::size_t   ldx,
                                     std::size_t   terms,
                                     std::size_t   count) noexcept
  {
    // Named registers, not an array: GCC kept an array of vectors in memory, three to five times slower.
    std::size_t i {0};
    for (; i + 32 <= count; i += 32) {
      float64x2_t z0  {vld1q_f64(y + i + 0)};
      float64x2_t z1  {vld1q_f64(y + i + 2)};
      float64x2_t z2  {vld1q_f64(y + i + 4)};
      float64x2_t z3  {vld1q_f64(y + i + 6)};
      float64x2_t z4  {vld1q_f64(y + i + 8)};
      float64x2_t z5  {vld1q_f64(y + i + 10)};
      float64x2_t z6  {vld1q_f64(y + i + 12)};
      float64x2_t z7  {vld1q_f64(y + i + 14)};
      float64x2_t z8  {vld1q_f64(y + i + 16)};
      float64x2_t z9  {vld1q_f64(y + i + 18)};
      float64x2_t z10 {vld1q_f64(y + i + 20)};
      float64x2_t z11 {vld1q_f64(y + i + 22)};
      float64x2_t z12 {vld1q_f64(y + i + 24)};
      float64x2_t z13 {vld1q_f64(y + i + 26)};
      float64x2_t z14 {vld1q_f64(y + i + 28)};
      float64x2_t z15 {vld1q_f64(y + i + 30)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   minus {vdupq_n_f64(-f[t])};
        const double* const row   {x + (t * ldx) + i};
        z0  = vfmaq_f64(z0, minus, vld1q_f64(row + 0));
        z1  = vfmaq_f64(z1, minus, vld1q_f64(row + 2));
        z2  = vfmaq_f64(z2, minus, vld1q_f64(row + 4));
        z3  = vfmaq_f64(z3, minus, vld1q_f64(row + 6));
        z4  = vfmaq_f64(z4, minus, vld1q_f64(row + 8));
        z5  = vfmaq_f64(z5, minus, vld1q_f64(row + 10));
        z6  = vfmaq_f64(z6, minus, vld1q_f64(row + 12));
        z7  = vfmaq_f64(z7, minus, vld1q_f64(row + 14));
        z8  = vfmaq_f64(z8, minus, vld1q_f64(row + 16));
        z9  = vfmaq_f64(z9, minus, vld1q_f64(row + 18));
        z10 = vfmaq_f64(z10, minus, vld1q_f64(row + 20));
        z11 = vfmaq_f64(z11, minus, vld1q_f64(row + 22));
        z12 = vfmaq_f64(z12, minus, vld1q_f64(row + 24));
        z13 = vfmaq_f64(z13, minus, vld1q_f64(row + 26));
        z14 = vfmaq_f64(z14, minus, vld1q_f64(row + 28));
        z15 = vfmaq_f64(z15, minus, vld1q_f64(row + 30));
      }
      vst1q_f64(y + i + 0, z0);
      vst1q_f64(y + i + 2, z1);
      vst1q_f64(y + i + 4, z2);
      vst1q_f64(y + i + 6, z3);
      vst1q_f64(y + i + 8, z4);
      vst1q_f64(y + i + 10, z5);
      vst1q_f64(y + i + 12, z6);
      vst1q_f64(y + i + 14, z7);
      vst1q_f64(y + i + 16, z8);
      vst1q_f64(y + i + 18, z9);
      vst1q_f64(y + i + 20, z10);
      vst1q_f64(y + i + 22, z11);
      vst1q_f64(y + i + 24, z12);
      vst1q_f64(y + i + 26, z13);
      vst1q_f64(y + i + 28, z14);
      vst1q_f64(y + i + 30, z15);
    }
    for (; i + 16 <= count; i += 16) {
      float64x2_t y0 {vld1q_f64(y + i + 0)};
      float64x2_t y1 {vld1q_f64(y + i + 2)};
      float64x2_t y2 {vld1q_f64(y + i + 4)};
      float64x2_t y3 {vld1q_f64(y + i + 6)};
      float64x2_t y4 {vld1q_f64(y + i + 8)};
      float64x2_t y5 {vld1q_f64(y + i + 10)};
      float64x2_t y6 {vld1q_f64(y + i + 12)};
      float64x2_t y7 {vld1q_f64(y + i + 14)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   minus {vdupq_n_f64(-f[t])};
        const double* const row   {x + (t * ldx) + i};
        y0 = vfmaq_f64(y0, minus, vld1q_f64(row + 0));
        y1 = vfmaq_f64(y1, minus, vld1q_f64(row + 2));
        y2 = vfmaq_f64(y2, minus, vld1q_f64(row + 4));
        y3 = vfmaq_f64(y3, minus, vld1q_f64(row + 6));
        y4 = vfmaq_f64(y4, minus, vld1q_f64(row + 8));
        y5 = vfmaq_f64(y5, minus, vld1q_f64(row + 10));
        y6 = vfmaq_f64(y6, minus, vld1q_f64(row + 12));
        y7 = vfmaq_f64(y7, minus, vld1q_f64(row + 14));
      }
      vst1q_f64(y + i + 0, y0);
      vst1q_f64(y + i + 2, y1);
      vst1q_f64(y + i + 4, y2);
      vst1q_f64(y + i + 6, y3);
      vst1q_f64(y + i + 8, y4);
      vst1q_f64(y + i + 10, y5);
      vst1q_f64(y + i + 12, y6);
      vst1q_f64(y + i + 14, y7);
    }
    for (; i + 8 <= count; i += 8) {
      float64x2_t y0 {vld1q_f64(y + i)};
      float64x2_t y1 {vld1q_f64(y + i + 2)};
      float64x2_t y2 {vld1q_f64(y + i + 4)};
      float64x2_t y3 {vld1q_f64(y + i + 6)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   minus {vdupq_n_f64(-f[t])};
        const double* const row   {x + (t * ldx) + i};
        y0 = vfmaq_f64(y0, minus, vld1q_f64(row));
        y1 = vfmaq_f64(y1, minus, vld1q_f64(row + 2));
        y2 = vfmaq_f64(y2, minus, vld1q_f64(row + 4));
        y3 = vfmaq_f64(y3, minus, vld1q_f64(row + 6));
      }
      vst1q_f64(y + i, y0);
      vst1q_f64(y + i + 2, y1);
      vst1q_f64(y + i + 4, y2);
      vst1q_f64(y + i + 6, y3);
    }
    for (; i + 4 <= count; i += 4) { // two chains interleaved, each waiting on its own last multiply-add
      float64x2_t y0 {vld1q_f64(y + i)};
      float64x2_t y1 {vld1q_f64(y + i + 2)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   minus {vdupq_n_f64(-f[t])};
        const double* const row   {x + (t * ldx) + i};
        y0 = vfmaq_f64(y0, minus, vld1q_f64(row));
        y1 = vfmaq_f64(y1, minus, vld1q_f64(row + 2));
      }
      vst1q_f64(y + i, y0);
      vst1q_f64(y + i + 2, y1);
    }
    for (; i + 2 <= count; i += 2) {
      float64x2_t y0 {vld1q_f64(y + i)};
      for (std::size_t t {0}; t < terms; ++t) {
        y0 = vfmaq_f64(y0, vdupq_n_f64(-f[t]), vld1q_f64(x + (t * ldx) + i));
      }
      vst1q_f64(y + i, y0);
    }
    for (; i < count; ++i) {
      double sum {y[i]};
      for (std::size_t t {0}; t < terms; ++t) {
        sum = std::fma(-f[t], x[(t * ldx) + i], sum);
      }
      y[i] = sum;
    }
  }

  /*!
   * \brief `y[i] −= Σₜ f[t] · x[(t · ldx) + i]` for \p count complex numbers on arm64, given as their parts (each
   *        complex number two doubles): each part of each term two fused multiply-adds, `Re f · x` then `Im f` times
   *        the swapped parts, through the terms in ascending order, as \ref avx512_subtract_complex_products and
   *        \ref avx2_subtract_complex_products take them: the same bits on every path that fuses. Sixteen complex
   *        numbers held in registers, then four, then one.
   */
  inline void neon_subtract_complex_products(double*       y,
                                             const double* f,
                                             const double* x,
                                             std::size_t   ldx,
                                             std::size_t   terms,
                                             std::size_t   count) noexcept
  {
    const float64x2_t sign {vcombine_f64(vdup_n_f64(1.0), vdup_n_f64(-1.0))}; // Im f · (Im x, −Re x) added
    const auto        swapped = [](float64x2_t value) { return vextq_f64(value, value, 1); };
    std::size_t       i {0};
    for (; i + 16 <= count; i += 16) {
      float64x2_t z0  {vld1q_f64(y + (2 * i) + 0)};
      float64x2_t z1  {vld1q_f64(y + (2 * i) + 2)};
      float64x2_t z2  {vld1q_f64(y + (2 * i) + 4)};
      float64x2_t z3  {vld1q_f64(y + (2 * i) + 6)};
      float64x2_t z4  {vld1q_f64(y + (2 * i) + 8)};
      float64x2_t z5  {vld1q_f64(y + (2 * i) + 10)};
      float64x2_t z6  {vld1q_f64(y + (2 * i) + 12)};
      float64x2_t z7  {vld1q_f64(y + (2 * i) + 14)};
      float64x2_t z8  {vld1q_f64(y + (2 * i) + 16)};
      float64x2_t z9  {vld1q_f64(y + (2 * i) + 18)};
      float64x2_t z10 {vld1q_f64(y + (2 * i) + 20)};
      float64x2_t z11 {vld1q_f64(y + (2 * i) + 22)};
      float64x2_t z12 {vld1q_f64(y + (2 * i) + 24)};
      float64x2_t z13 {vld1q_f64(y + (2 * i) + 26)};
      float64x2_t z14 {vld1q_f64(y + (2 * i) + 28)};
      float64x2_t z15 {vld1q_f64(y + (2 * i) + 30)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   real {vdupq_n_f64(-f[2 * t])};
        const float64x2_t   imag {vmulq_f64(vdupq_n_f64(f[(2 * t) + 1]), sign)};
        const double* const row  {x + (2 * ((t * ldx) + i))};
        const auto          step = [&](float64x2_t& z, std::size_t at) {
                                     const float64x2_t value {vld1q_f64(row + at)};
                                     z = vfmaq_f64(z, real, value);
                                     z = vfmaq_f64(z, imag, swapped(value));
                                   };
        step(z0, 0);
        step(z1, 2);
        step(z2, 4);
        step(z3, 6);
        step(z4, 8);
        step(z5, 10);
        step(z6, 12);
        step(z7, 14);
        step(z8, 16);
        step(z9, 18);
        step(z10, 20);
        step(z11, 22);
        step(z12, 24);
        step(z13, 26);
        step(z14, 28);
        step(z15, 30);
      }
      vst1q_f64(y + (2 * i) + 0, z0);
      vst1q_f64(y + (2 * i) + 2, z1);
      vst1q_f64(y + (2 * i) + 4, z2);
      vst1q_f64(y + (2 * i) + 6, z3);
      vst1q_f64(y + (2 * i) + 8, z4);
      vst1q_f64(y + (2 * i) + 10, z5);
      vst1q_f64(y + (2 * i) + 12, z6);
      vst1q_f64(y + (2 * i) + 14, z7);
      vst1q_f64(y + (2 * i) + 16, z8);
      vst1q_f64(y + (2 * i) + 18, z9);
      vst1q_f64(y + (2 * i) + 20, z10);
      vst1q_f64(y + (2 * i) + 22, z11);
      vst1q_f64(y + (2 * i) + 24, z12);
      vst1q_f64(y + (2 * i) + 26, z13);
      vst1q_f64(y + (2 * i) + 28, z14);
      vst1q_f64(y + (2 * i) + 30, z15);
    }
    for (; i + 4 <= count; i += 4) {
      float64x2_t z0 {vld1q_f64(y + (2 * i) + 0)};
      float64x2_t z1 {vld1q_f64(y + (2 * i) + 2)};
      float64x2_t z2 {vld1q_f64(y + (2 * i) + 4)};
      float64x2_t z3 {vld1q_f64(y + (2 * i) + 6)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t   real {vdupq_n_f64(-f[2 * t])};
        const float64x2_t   imag {vmulq_f64(vdupq_n_f64(f[(2 * t) + 1]), sign)};
        const double* const row  {x + (2 * ((t * ldx) + i))};
        const auto          step = [&](float64x2_t& z, std::size_t at) {
                                     const float64x2_t value {vld1q_f64(row + at)};
                                     z = vfmaq_f64(z, real, value);
                                     z = vfmaq_f64(z, imag, swapped(value));
                                   };
        step(z0, 0);
        step(z1, 2);
        step(z2, 4);
        step(z3, 6);
      }
      vst1q_f64(y + (2 * i) + 0, z0);
      vst1q_f64(y + (2 * i) + 2, z1);
      vst1q_f64(y + (2 * i) + 4, z2);
      vst1q_f64(y + (2 * i) + 6, z3);
    }
    for (; i < count; ++i) {
      float64x2_t z {vld1q_f64(y + (2 * i))};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t value {vld1q_f64(x + (2 * ((t * ldx) + i)))};
        z = vfmaq_f64(z, vdupq_n_f64(-f[2 * t]), value);
        z = vfmaq_f64(z, vmulq_f64(vdupq_n_f64(f[(2 * t) + 1]), sign), swapped(value));
      }
      vst1q_f64(y + (2 * i), z);
    }
  }

  //! \brief \ref neon_subtract_products for \ref product_rows rows of \p y (\p ldy apart), each row's terms \p f a row
  //!        of \p ldf: four columns of the eight rows held in registers through the terms, each element the chain
  //!        neon_subtract_products gives it.
  inline void neon_subtract_rows(double*       y,
                                 std::size_t   ldy,
                                 const double* f,
                                 std::size_t   ldf,
                                 const double* x,
                                 std::size_t   ldx,
                                 std::size_t   terms,
                                 std::size_t   count) noexcept
  {
    static_assert(product_rows == 8, "eight rows, sixteen named registers");
    std::size_t i {0};
    for (; i + 4 <= count; i += 4) {
      float64x2_t r0a {vld1q_f64(y + (0 * ldy) + i)};
      float64x2_t r0b {vld1q_f64(y + (0 * ldy) + i + 2)};
      float64x2_t r1a {vld1q_f64(y + (1 * ldy) + i)};
      float64x2_t r1b {vld1q_f64(y + (1 * ldy) + i + 2)};
      float64x2_t r2a {vld1q_f64(y + (2 * ldy) + i)};
      float64x2_t r2b {vld1q_f64(y + (2 * ldy) + i + 2)};
      float64x2_t r3a {vld1q_f64(y + (3 * ldy) + i)};
      float64x2_t r3b {vld1q_f64(y + (3 * ldy) + i + 2)};
      float64x2_t r4a {vld1q_f64(y + (4 * ldy) + i)};
      float64x2_t r4b {vld1q_f64(y + (4 * ldy) + i + 2)};
      float64x2_t r5a {vld1q_f64(y + (5 * ldy) + i)};
      float64x2_t r5b {vld1q_f64(y + (5 * ldy) + i + 2)};
      float64x2_t r6a {vld1q_f64(y + (6 * ldy) + i)};
      float64x2_t r6b {vld1q_f64(y + (6 * ldy) + i + 2)};
      float64x2_t r7a {vld1q_f64(y + (7 * ldy) + i)};
      float64x2_t r7b {vld1q_f64(y + (7 * ldy) + i + 2)};
      for (std::size_t t {0}; t < terms; ++t) {
        const float64x2_t low  {vld1q_f64(x + (t * ldx) + i)};
        const float64x2_t high {vld1q_f64(x + (t * ldx) + i + 2)};
        const float64x2_t m0   {vdupq_n_f64(-f[(0 * ldf) + t])};
        r0a = vfmaq_f64(r0a, m0, low);
        r0b = vfmaq_f64(r0b, m0, high);
        const float64x2_t m1 {vdupq_n_f64(-f[(1 * ldf) + t])};
        r1a = vfmaq_f64(r1a, m1, low);
        r1b = vfmaq_f64(r1b, m1, high);
        const float64x2_t m2 {vdupq_n_f64(-f[(2 * ldf) + t])};
        r2a = vfmaq_f64(r2a, m2, low);
        r2b = vfmaq_f64(r2b, m2, high);
        const float64x2_t m3 {vdupq_n_f64(-f[(3 * ldf) + t])};
        r3a = vfmaq_f64(r3a, m3, low);
        r3b = vfmaq_f64(r3b, m3, high);
        const float64x2_t m4 {vdupq_n_f64(-f[(4 * ldf) + t])};
        r4a = vfmaq_f64(r4a, m4, low);
        r4b = vfmaq_f64(r4b, m4, high);
        const float64x2_t m5 {vdupq_n_f64(-f[(5 * ldf) + t])};
        r5a = vfmaq_f64(r5a, m5, low);
        r5b = vfmaq_f64(r5b, m5, high);
        const float64x2_t m6 {vdupq_n_f64(-f[(6 * ldf) + t])};
        r6a = vfmaq_f64(r6a, m6, low);
        r6b = vfmaq_f64(r6b, m6, high);
        const float64x2_t m7 {vdupq_n_f64(-f[(7 * ldf) + t])};
        r7a = vfmaq_f64(r7a, m7, low);
        r7b = vfmaq_f64(r7b, m7, high);
      }
      vst1q_f64(y + (0 * ldy) + i, r0a);
      vst1q_f64(y + (0 * ldy) + i + 2, r0b);
      vst1q_f64(y + (1 * ldy) + i, r1a);
      vst1q_f64(y + (1 * ldy) + i + 2, r1b);
      vst1q_f64(y + (2 * ldy) + i, r2a);
      vst1q_f64(y + (2 * ldy) + i + 2, r2b);
      vst1q_f64(y + (3 * ldy) + i, r3a);
      vst1q_f64(y + (3 * ldy) + i + 2, r3b);
      vst1q_f64(y + (4 * ldy) + i, r4a);
      vst1q_f64(y + (4 * ldy) + i + 2, r4b);
      vst1q_f64(y + (5 * ldy) + i, r5a);
      vst1q_f64(y + (5 * ldy) + i + 2, r5b);
      vst1q_f64(y + (6 * ldy) + i, r6a);
      vst1q_f64(y + (6 * ldy) + i + 2, r6b);
      vst1q_f64(y + (7 * ldy) + i, r7a);
      vst1q_f64(y + (7 * ldy) + i + 2, r7b);
    }
    for (; i < count; ++i) { // the last columns one at a time, the eight rows' chains interleaved
      double s0 {y[(0 * ldy) + i]};
      double s1 {y[(1 * ldy) + i]};
      double s2 {y[(2 * ldy) + i]};
      double s3 {y[(3 * ldy) + i]};
      double s4 {y[(4 * ldy) + i]};
      double s5 {y[(5 * ldy) + i]};
      double s6 {y[(6 * ldy) + i]};
      double s7 {y[(7 * ldy) + i]};
      for (std::size_t t {0}; t < terms; ++t) {
        const double v {x[(t * ldx) + i]};
        s0 = std::fma(-f[(0 * ldf) + t], v, s0);
        s1 = std::fma(-f[(1 * ldf) + t], v, s1);
        s2 = std::fma(-f[(2 * ldf) + t], v, s2);
        s3 = std::fma(-f[(3 * ldf) + t], v, s3);
        s4 = std::fma(-f[(4 * ldf) + t], v, s4);
        s5 = std::fma(-f[(5 * ldf) + t], v, s5);
        s6 = std::fma(-f[(6 * ldf) + t], v, s6);
        s7 = std::fma(-f[(7 * ldf) + t], v, s7);
      }
      y[(0 * ldy) + i] = s0;
      y[(1 * ldy) + i] = s1;
      y[(2 * ldy) + i] = s2;
      y[(3 * ldy) + i] = s3;
      y[(4 * ldy) + i] = s4;
      y[(5 * ldy) + i] = s5;
      y[(6 * ldy) + i] = s6;
      y[(7 * ldy) + i] = s7;
    }
  }

#endif

  /*!
   * \brief `y[i] −= f · x[i]` for `double` on the widest x86-64 units the matrix product's kernel may use
   *        (\ref gemm_path_current), each element one fused multiply-add there; elsewhere \ref subtract_product's
   *        template. The decompositions' row updates take it: a wheel built for the baseline x86-64 holds two
   *        `double` per vector and fuses none.
   */
  inline void subtract_product(double*       y,
                               const double& f,
                               const double* x,
                               std::size_t   count)
  {
    const double factor  {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      avx512_scaled_add(y, x, -factor, count);
      return;
    }
    if (path == gemm_path::avx2) {
      avx2_scaled_add(y, x, -factor, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) { // the NEON or the AMX path: the cap alone answers, one load
      neon_scaled_add(y, x, -factor, count);
      return;
    }
#endif
    subtract_product<double>(y, factor, x, count);
  }

  //! \brief `y[i] −= x[i] · f` for `double`, as the other (a real product is the same either way round).
  inline void subtract_product(double*       y,
                               const double* x,
                               const double& f,
                               std::size_t   count)
  {
    subtract_product(y, f, x, count);
  }

  //! \brief `y[i] -= Σₜ f[t] · x[(t · ldx) + i]` for `double`, the units chosen as \ref subtract_product chooses them,
  //!        the elements held in registers through the terms there.
  inline void subtract_products(double*       y,
                                const double* f,
                                const double* x,
                                std::size_t   ldx,
                                std::size_t   terms,
                                std::size_t   count)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      avx512_subtract_products(y, f, x, ldx, terms, count);
      return;
    }
    if (path == gemm_path::avx2) {
      avx2_subtract_products(y, f, x, ldx, terms, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) { // the NEON or the AMX path: the cap alone answers, one load
      neon_subtract_products(y, f, x, ldx, terms, count);
      return;
    }
#endif
    subtract_products<double>(y, f, x, ldx, terms, count);
  }

  //! \brief \ref subtract_rows for `double`, the units chosen as \ref subtract_products chooses them: each element the
  //!        value \ref subtract_products gives it.
  inline void subtract_rows(double*       y,
                            std::size_t   ldy,
                            const double* f,
                            std::size_t   ldf,
                            const double* x,
                            std::size_t   ldx,
                            std::size_t   terms,
                            std::size_t   count)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      avx512_subtract_rows(y, ldy, f, ldf, x, ldx, terms, count);
      return;
    }
    if (path == gemm_path::avx2) {
      avx2_subtract_rows(y, ldy, f, ldf, x, ldx, terms, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) { // the NEON or the AMX path: the cap alone answers, one load
      neon_subtract_rows(y, ldy, f, ldf, x, ldx, terms, count);
      return;
    }
#endif
    subtract_rows<double>(y, ldy, f, ldf, x, ldx, terms, count);
  }

  /*!
   * \brief \ref subtract_products for `std::complex<double>`: on AVX-512 or AVX2 with FMA where the matrix product's
   *        kernel runs there, and on arm64 where the real products fuse (`neon_subtract_complex_products`), each
   *        part of each term one fused multiply-add (`Re f · x`, then `Im f` times the swapped parts), the elements
   *        in registers through the terms, the same bits on each; elsewhere the template, whole complex products as
   *        the compiler rounds them (on arm64 the C library's, its NaN recovery per product: 17 times the real
   *        products' time, where the fused kernel takes 4).
   */
  inline void subtract_products(std::complex<double>*       y,
                                const std::complex<double>* f,
                                const std::complex<double>* x,
                                std::size_t                 ldx,
                                std::size_t                 terms,
                                std::size_t                 count)
  {
#ifdef NUMERICAL_X86_COMPILED
    // A complex number's parts are an array of two (the standard's layout guarantee): addressed as doubles.
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512 || path == gemm_path::avx2) {
      auto* const       into   {reinterpret_cast<double*>(y)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the layout guarantee above
      const auto* const scales {reinterpret_cast<const double*>(f)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the layout guarantee above
      const auto* const rows   {reinterpret_cast<const double*>(x)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the layout guarantee above
      if (path == gemm_path::avx512) {
        avx512_subtract_complex_products(into, scales, rows, ldx, terms, count);
      }
      else {
        avx2_subtract_complex_products(into, scales, rows, ldx, terms, count);
      }
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) {                                                                                 // as the real products: the NEON or the AMX path
      neon_subtract_complex_products(reinterpret_cast<double*>(y), reinterpret_cast<const double*>(f), // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number's parts are an array of two
                                     reinterpret_cast<const double*>(x), ldx, terms, count);           // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
      return;
    }
#endif
    subtract_products<std::complex<double>>(y, f, x, ldx, terms, count);
  }

  //! \brief `y[i] −= f · x[i]` for `std::complex<double>`: one term of \ref subtract_products where it fuses (AVX-512,
  //!        AVX2, arm64), else the template.
  inline void subtract_product(std::complex<double>*       y,
                               const std::complex<double>& f,
                               const std::complex<double>* x,
                               std::size_t                 count)
  {
    const std::complex<double> factor {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path              {gemm_path_current()};
    if (path == gemm_path::avx512 || path == gemm_path::avx2) {
      subtract_products(y, &factor, x, 0, 1, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) {
      subtract_products(y, &factor, x, 0, 1, count);
      return;
    }
#endif
    subtract_product<std::complex<double>>(y, factor, x, count);
  }

  //! \brief `y[i] −= x[i] · f` for `std::complex<double>`, as the other (the template keeps the expression's order).
  inline void subtract_product(std::complex<double>*       y,
                               const std::complex<double>* x,
                               const std::complex<double>& f,
                               std::size_t                 count)
  {
    const std::complex<double> factor {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path              {gemm_path_current()};
    if (path == gemm_path::avx512 || path == gemm_path::avx2) {
      subtract_products(y, &factor, x, 0, 1, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) {
      subtract_products(y, &factor, x, 0, 1, count);
      return;
    }
#endif
    subtract_product<std::complex<double>>(y, x, factor, count);
  }

  //! \brief `y[i] += f · x[i]` for `double`, as \ref subtract_product.
  inline void add_product(double*       y,
                          const double& f,
                          const double* x,
                          std::size_t   count)
  {
    const double factor  {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      avx512_scaled_add(y, x, factor, count);
      return;
    }
    if (path == gemm_path::avx2) {
      avx2_scaled_add(y, x, factor, count);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (rows_fuse()) { // the NEON or the AMX path: the cap alone answers, one load
      neon_scaled_add(y, x, factor, count);
      return;
    }
#endif
    add_product<double>(y, factor, x, count);
  }

  //! \brief `y[i] += f · x[i]` for complex `float`: on the x86-64 paths by AVX2 vectors of its arithmetic
  //!        (`avx2_scaled_add_c32`), the same bits as \ref add_product's template, which runs elsewhere.
  inline void add_product(std::complex<float>*       y,
                          const std::complex<float>& f,
                          const std::complex<float>* x,
                          std::size_t                count)
  {
    const std::complex<float> factor {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path             {gemm_path_current()};
    if (path == gemm_path::avx512 || path == gemm_path::avx2) {
      for (std::size_t i {avx2_scaled_add_c32(y, x, factor, count)}; i < count; ++i) {
        complex_scaled_add(y[i], factor, x[i]);
      }
      return;
    }
#endif
    add_product<std::complex<float>>(y, factor, x, count);
  }

  //! \brief \ref add_product for complex `double` (`avx2_scaled_add_c64` on the x86-64 paths).
  inline void add_product(std::complex<double>*       y,
                          const std::complex<double>& f,
                          const std::complex<double>* x,
                          std::size_t                 count)
  {
    const std::complex<double> factor {f}; // read once: it may be an element of y's array
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path              {gemm_path_current()};
    if (path == gemm_path::avx512 || path == gemm_path::avx2) {
      for (std::size_t i {avx2_scaled_add_c64(y, x, factor, count)}; i < count; ++i) {
        complex_scaled_add(y[i], factor, x[i]);
      }
      return;
    }
#endif
    add_product<std::complex<double>>(y, factor, x, count);
  }

  //! \brief `Σ x[i] · y[i]` for `double`, as \ref subtract_product chooses its units (in another order of
  //!        summation there, as fixed).
  [[nodiscard]] inline double dot_product(const double* x,
                                          const double* y,
                                          std::size_t   count)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      return avx512_dot(x, y, count);
    }
    if (path == gemm_path::avx2) {
      return avx2_dot(x, y, count);
    }
#endif
    return dot_product<double>(x, y, count);
  }

  //! \brief `Σ x[i] · y[i]` for `float`, on the x86-64 units with AVX2 or AVX-512 (`avx2_dot`, `avx512_dot` of `float`),
  //!        elsewhere the portable vectors' (in another order of summation there, as fixed).
  [[nodiscard]] inline float dot_product(const float* x,
                                         const float* y,
                                         std::size_t  count)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      return avx512_dot(x, y, count);
    }
    if (path == gemm_path::avx2) {
      return avx2_dot(x, y, count);
    }
#endif
    return dot_product<float>(x, y, count);
  }

  //! \brief `Σ x[i] · y[i]` of complex numbers: on the x86-64 units with AVX2 (the AVX-512 path too) their fused
  //!        chains (`avx2_complex_dot`), elsewhere the native vectors' (in another order of summation there, as
  //!        fixed).
  template <split_complex C>
  [[nodiscard]] C complex_dot_product(const C*    x,
                                      const C*    y,
                                      std::size_t count)
  {
#ifdef NUMERICAL_X86_COMPILED
    if (gemm_path_current() != gemm_path::portable) {
      return avx2_complex_dot(x, y, count);
    }
#endif
    return dot_product<C>(x, y, count); // the native vectors' (the overloads below come here)
  }

  /*!
   * \brief \ref conjugate_dot_product for `std::complex<double>`: on the x86-64 units by `avx2_conjugate_dot`, the same sums
   *        two lanes to a register, so the same bits; elsewhere the template.
   */
  [[nodiscard]] inline std::complex<double> conjugate_dot_product(const std::complex<double>* x,
                                                                  const std::complex<double>* y,
                                                                  std::size_t                 count)
  {
#if defined(NUMERICAL_X86_COMPILED)
    if (gemm_path_current() != gemm_path::portable) {
      return avx2_conjugate_dot(x, y, count);
    }
#endif
    return conjugate_dot_product<std::complex<double>>(x, y, count);
  }

  //! \brief \ref dot_product for `std::complex<double>`, through \ref complex_dot_product.
  [[nodiscard]] inline std::complex<double> dot_product(const std::complex<double>* x,
                                                        const std::complex<double>* y,
                                                        std::size_t                 count)
  {
    return complex_dot_product(x, y, count);
  }

  //! \brief \ref dot_product for `std::complex<float>`, through \ref complex_dot_product.
  [[nodiscard]] inline std::complex<float> dot_product(const std::complex<float>* x,
                                                       const std::complex<float>* y,
                                                       std::size_t                count)
  {
    return complex_dot_product(x, y, count);
  }

  //! \brief \ref row_dots of complex numbers: each row by \ref complex_dot_product, as \ref chunked_dot sums a row.
  template <split_complex C>
  void complex_row_dots(const C*    m,
                        std::size_t ld,
                        std::size_t rows,
                        const C*    x,
                        std::size_t count,
                        C*          out)
  {
#ifdef NUMERICAL_X86_COMPILED
    if (gemm_path_current() != gemm_path::portable) {
      avx2_complex_row_dots(m, ld, rows, x, count, out);
      return;
    }
#endif
    for (std::size_t r {0}; r < rows; ++r) {
      out[r] = complex_dot_product(m + (r * ld), x, count);
    }
  }

  //! \brief \ref row_dots for `std::complex<double>`, through \ref complex_row_dots.
  inline void row_dots(const std::complex<double>* m,
                       std::size_t                 ld,
                       std::size_t                 rows,
                       const std::complex<double>* x,
                       std::size_t                 count,
                       std::complex<double>*       out)
  {
    complex_row_dots(m, ld, rows, x, count, out);
  }

  //! \brief \ref row_dots for `std::complex<float>`, through \ref complex_row_dots.
  inline void row_dots(const std::complex<float>* m,
                       std::size_t                ld,
                       std::size_t                rows,
                       const std::complex<float>* x,
                       std::size_t                count,
                       std::complex<float>*       out)
  {
    complex_row_dots(m, ld, rows, x, count, out);
  }

  //! \brief \ref row_dots for `double`: on the x86-64 units each row by their \ref dot_product (wider than four rows
  //!        of the portable vectors), elsewhere four rows at a time.
  inline void row_dots(const double* m,
                       std::size_t   ld,
                       std::size_t   rows,
                       const double* x,
                       std::size_t   count,
                       double*       out)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      interleaved_row_dots<double, 32, avx512_dot_blocks>(m, ld, rows, x, count, out);
      return;
    }
    if (path == gemm_path::avx2) {
      interleaved_row_dots<double, 32, avx2_dot_blocks>(m, ld, rows, x, count, out);
      return;
    }
#endif
    row_dots<double>(m, ld, rows, x, count, out);
  }

  //! \brief \ref row_dots for `float`: on the x86-64 units each row by their `float` dot product (\ref dot_product),
  //!        elsewhere the portable vectors'.
  inline void row_dots(const float* m,
                       std::size_t  ld,
                       std::size_t  rows,
                       const float* x,
                       std::size_t  count,
                       float*       out)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      interleaved_row_dots<float, 64, avx512_dot_blocks>(m, ld, rows, x, count, out);
      return;
    }
    if (path == gemm_path::avx2) {
      interleaved_row_dots<float, 64, avx2_dot_blocks>(m, ld, rows, x, count, out);
      return;
    }
#endif
    row_dots<float>(m, ld, rows, x, count, out);
  }

  //! \brief The rows of C one register tile covers.
  inline constexpr std::size_t gemm_mr {4};

  //! \brief The columns of C one register tile covers: 96 bytes of elements (12 `double`, 24 `float`),
  //!        which with \ref gemm_mr rows fills the vector registers of both arm64 and x86-64 with AVX.
  template <typename T>
  inline constexpr std::size_t gemm_nr {sizeof(T) >= 16 ? std::size_t {6} : std::size_t {96} / sizeof(T)};

  //! \brief The depth of one panel: a B sliver (`gemm_kc × gemm_nr`) stays in the L1 cache.
  inline constexpr std::size_t gemm_kc {256};

  //! \brief The rows of one task: an A block (`gemm_mc × gemm_kc`) stays in the L2 cache.
  inline constexpr std::size_t gemm_mc {64};

  //! \brief The B slivers of one task.
  inline constexpr std::size_t gemm_slivers_per_task {4};

  //! \brief The tasks a product's compute pass hands each thread at least, while its rows allow: a slower core
  //!        then holds back no one.
  inline constexpr std::size_t tasks_per_thread {4};

  //! \brief The multiply-adds the register tile does in the time of one in \ref work_per_thread's dependent
  //!        chain (about 20 G/s on one arm64 or x86-64 AVX2 core): a task weighs its work by it, so a product
  //!        of 0.1 ms does not start eight threads.
  inline constexpr std::size_t gemm_kernel_speedup {16};

  //! \brief The columns of B packed at once, a whole number of slivers.
  template <typename T>
  inline constexpr std::size_t gemm_nc {gemm_nr<T> * 128};

  //! \brief Below this many multiply-adds the plain loop (\ref gemm_rows, by blocks of rows held in registers) runs
  //!        instead of the packed kernel, both summing in the same order. Against the packed kernel on 400 random
  //!        shapes from 512 multiply-adds, the plain loop took 0.25 to 0.41 times as long below 2^13 on arm64 (M1 Pro,
  //!        geometric means by octave, the slowest shape 0.91); above, it lost up to 2.5 times on shapes the AMX
  //!        suits. On x86-64 the plain loop has the baseline's vectors and the packed one the AVX2 or AVX-512 units:
  //!        there it took 0.43 to 0.55 times as long below 2^11, 0.86 above with shapes up to 2 times slower (six
  //!        AVX2 cores, GCC 13).
#ifdef NUMERICAL_X86_COMPILED
  inline constexpr std::size_t gemm_packed_threshold {std::size_t {1} << 11U};
#else
  inline constexpr std::size_t gemm_packed_threshold {std::size_t {1} << 13U};
#endif

  //! \brief Below this depth the plain loop runs too: each panel reads and writes its tiles of C once,
  //!        which a shallow product does not amortise (1000×1000×1 ran six times slower packed, ×4 still
  //!        lost 10 %).
  inline constexpr std::size_t gemm_min_depth {8};

  template <typename T>
  using gemm_tile = std::array<T, gemm_mr * gemm_nr<T>>;

  /*!
   * \brief `tile += Aₚ·Bₚ` over one panel, for any scalar.
   * \param[in]     kc   The panel depth.
   * \param[in]     ap   The A sliver, `kc` columns of \ref gemm_mr elements.
   * \param[in]     bp   The B sliver, `kc` rows of \ref gemm_nr elements.
   * \param[in]     ldb  The distance between its rows.
   * \param[in,out] tile The accumulators, row-major.
   */
  template <typename T>
  void gemm_kernel(std::size_t   kc,
                   const T*      ap,
                   const T*      bp,
                   std::size_t   ldb,
                   gemm_tile<T>& tile)
  {
    constexpr std::size_t nr {gemm_nr<T>};
    for (std::size_t p {0}; p < kc; ++p) {
      for (std::size_t i {0}; i < gemm_mr; ++i) {
        const T ai {ap[(p * gemm_mr) + i]};
        for (std::size_t j {0}; j < nr; ++j) {
          tile[(i * nr) + j] += ai * bp[(p * ldb) + j];
        }
      }
    }
  }

#if defined(NUMERICAL_NATIVE_VECTORS)
  /*!
   * \brief \ref gemm_kernel for `float`, `double` and `std::uint64_t` (the integers' products, signed ones through it),
   *        the tile held in native vectors. Each lane sums its element in the same order as the scalar kernel. No
   *        64-bit integer multiply is a vector instruction of NEON or AVX2, yet the compiler's of the lanes halved an
   *        int64 product (order 300: M1 Pro 2.0 → 1.0 ms, x86-64 Clang 1.9 → 0.86; GCC the same).
   */
  template <typename T>
  requires std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, std::uint64_t>
  void gemm_kernel(std::size_t   kc,
                   const T*      ap,
                   const T*      bp,
                   std::size_t   ldb,
                   gemm_tile<T>& tile)
  {
    using lane                 = typename native_vector<T>::type;
    constexpr std::size_t             nr    {gemm_nr<T>};
    constexpr std::size_t             lanes {nr * sizeof(T) / native_vector_bytes};
    // The tile moves in and out one vector at a time: a single copy of the whole array would leave it in
    // memory under GCC, which then keeps no accumulator in a register (7.4 GFLOP/s instead of 11.8 on one
    // x86-64 core).
    std::array<lane, gemm_mr * lanes> acc {};
#  pragma GCC unroll 32
    for (std::size_t q {0}; q < acc.size(); ++q) {
      lane v;
      std::memcpy(&v, tile.data() + (q * (native_vector_bytes / sizeof(T))), sizeof(v));
      acc[q] = v;
    }
    // Unrolled, so that every accumulator has a fixed index and stays in a register: GCC at -O2 does not
    // unroll on its own, and then reads and writes the tile through memory.
    for (std::size_t p {0}; p < kc; ++p) {
      std::array<lane, lanes> b {};
      std::memcpy(b.data(), bp + (p * ldb), sizeof(b));
#  pragma GCC unroll 8
      for (std::size_t i {0}; i < gemm_mr; ++i) {
        const T ai {ap[(p * gemm_mr) + i]};
#  pragma GCC unroll 8
        for (std::size_t j {0}; j < lanes; ++j) {
          acc[(i * lanes) + j] += ai * b[j];
        }
      }
    }
#  pragma GCC unroll 32
    for (std::size_t q {0}; q < acc.size(); ++q) {
      const lane v {acc[q]};
      std::memcpy(tile.data() + (q * (native_vector_bytes / sizeof(T))), &v, sizeof(v));
    }
  }

#endif

#ifdef NUMERICAL_NEON_COMPILED
  /*!
   * \brief \ref gemm_kernel for `double` on the NEON path: the tile in 24 vectors of two, each multiply-add fused, by
   *        A's element in its lane (A's column in two vectors). GCC fuses no product of vector extensions into its
   *        sum, even under -ffp-contract=on: the portable tile ran at half speed there, its accumulators spilled
   *        (one M1 core, a product of order 512: 23 GFLOP/s; fused, 46). Each element is the AMX's chain of
   *        multiply-adds, in the same order as the scalar kernel.
   */
  inline void neon_kernel(std::size_t        kc,
                          const double*      ap,
                          const double*      bp,
                          std::size_t        ldb,
                          gemm_tile<double>& tile) noexcept
  {
    static_assert(gemm_mr == 4 && gemm_nr<double> == 12, "two rows of A a vector, twelve columns six vectors");
    constexpr std::size_t              lanes {6};
    std::array<float64x2_t, 4 * lanes> acc   {};
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t q {0}; q < acc.size(); ++q) {
      acc[q] = vld1q_f64(tile.data() + (2 * q));
    }
    for (std::size_t p {0}; p < kc; ++p) {
      const float64x2_t top    {vld1q_f64(ap + (p * gemm_mr))};
      const float64x2_t bottom {vld1q_f64(ap + (p * gemm_mr) + 2)};
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t j {0}; j < lanes; ++j) {
        const float64x2_t b {vld1q_f64(bp + (p * ldb) + (2 * j))};
        acc[j]               = vfmaq_laneq_f64(acc[j], b, top, 0);
        acc[lanes + j]       = vfmaq_laneq_f64(acc[lanes + j], b, top, 1);
        acc[(2 * lanes) + j] = vfmaq_laneq_f64(acc[(2 * lanes) + j], b, bottom, 0);
        acc[(3 * lanes) + j] = vfmaq_laneq_f64(acc[(3 * lanes) + j], b, bottom, 1);
      }
    }
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t q {0}; q < acc.size(); ++q) {
      vst1q_f64(tile.data() + (2 * q), acc[q]);
    }
  }

  //! \brief \ref neon_kernel for `float`: the tile in 24 vectors of four, A's column one vector (GCC's portable
  //!        tile, unfused: 33 GFLOP/s on one M1 core at order 512, Clang's fused 65).
  inline void neon_kernel(std::size_t       kc,
                          const float*      ap,
                          const float*      bp,
                          std::size_t       ldb,
                          gemm_tile<float>& tile) noexcept
  {
    static_assert(gemm_mr == 4 && gemm_nr<float> == 24, "four rows of A a vector, 24 columns six vectors");
    constexpr std::size_t              lanes {6};
    std::array<float32x4_t, 4 * lanes> acc   {};
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t q {0}; q < acc.size(); ++q) {
      acc[q] = vld1q_f32(tile.data() + (4 * q));
    }
    for (std::size_t p {0}; p < kc; ++p) {
      const float32x4_t column {vld1q_f32(ap + (p * gemm_mr))};
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t j {0}; j < lanes; ++j) {
        const float32x4_t b {vld1q_f32(bp + (p * ldb) + (4 * j))};
        acc[j]               = vfmaq_laneq_f32(acc[j], b, column, 0);
        acc[lanes + j]       = vfmaq_laneq_f32(acc[lanes + j], b, column, 1);
        acc[(2 * lanes) + j] = vfmaq_laneq_f32(acc[(2 * lanes) + j], b, column, 2);
        acc[(3 * lanes) + j] = vfmaq_laneq_f32(acc[(3 * lanes) + j], b, column, 3);
      }
    }
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t q {0}; q < acc.size(); ++q) {
      vst1q_f32(tile.data() + (4 * q), acc[q]);
    }
  }

#endif

  /*!
   * \brief Copies `rows × kc` of A (from row-major, leading dimension \p lda) into slivers of \p Mr rows, each
   *        stored column by column; a last partial sliver is padded with zeros.
   */
  template <std::size_t Mr,
            typename T>
  void gemm_pack_a(const T*    a,
                   std::size_t lda,
                   std::size_t rows,
                   std::size_t kc,
                   T*          out)
  {
    for (std::size_t ir {0}; ir < rows; ir += Mr) {
      const std::size_t mr     {std::min(Mr, rows - ir)};
      T*                sliver {out + (ir * kc)};
      if (mr == Mr) { // a whole sliver, its loop free of the padding's test (M1 Pro, order 64 for the AMX: 1.21 → 0.96 µs)
        for (std::size_t p {0}; p < kc; ++p) {
          for (std::size_t i {0}; i < Mr; ++i) {
            sliver[(p * Mr) + i] = a[((ir + i) * lda) + p];
          }
        }
        continue;
      }
      for (std::size_t p {0}; p < kc; ++p) {
        for (std::size_t i {0}; i < Mr; ++i) {
          sliver[(p * Mr) + i] = i < mr ? a[((ir + i) * lda) + p] : T {};
        }
      }
    }
  }

  /*!
   * \brief Copies `kc × cols` of B (from row-major, leading dimension \p ldb) into slivers of \p Nr columns,
   *        each stored row by row; a last partial sliver is padded with zeros.
   */
  template <std::size_t Nr,
            typename T>
  void gemm_pack_b(const T*    b,
                   std::size_t ldb,
                   std::size_t kc,
                   std::size_t cols,
                   T*          out)
  {
    // A sliver's row copied whole, then its padding: element by element under a test of the width, the loop took 0.48 ns
    // an element (one M1 Pro core, 512 × 32 floats: 7.9 µs, most of a thin product on the AMX). A row of a known width
    // is copied by a copy of that size, which the compiler makes its loads and stores: a call to the C library's
    // memmove and memset a row, a few elements each, was 40 % of a thin product (20 × 526 by 526 × 10 doubles on the
    // AMX, B 10 columns wide and packed: 9.9 → 7.5 µs). A partial sliver's row is read whole too, past its width into
    // B's next row, and its padding's bytes masked to zero (an element's zero is all zero bits), where that read stays
    // inside the block (from its first element to its last row's last); its last rows element by element.
    for (std::size_t jr {0}; jr < cols; jr += Nr) {
      const std::size_t width  {std::min(Nr, cols - jr)};
      T*                sliver {out + (jr * kc)};
      std::size_t       p      {0};
      if (width == Nr) {
        for (; p < kc; ++p) {
          std::memcpy(sliver + (p * Nr), b + (p * ldb) + jr, Nr * sizeof(T));
        }
        continue;
      }
      // The block's elements from b + jr on, and a mask of all ones over the sliver's columns, zero past them.
      const std::size_t readable             {((kc - 1) * ldb) + width};
      static_assert(std::is_trivially_copyable_v<T>, "a row read and masked as bytes");
      constexpr std::size_t            bytes {Nr * sizeof(T)};
      std::array<unsigned char, bytes> keep  {};
      std::fill_n(keep.begin(), width * sizeof(T), static_cast<unsigned char>(0xFFU));
      // Never the last row (kc ≥ 1, each panel's depth): its read of Nr elements passes its width, the block's end.
      for (; (p * ldb) + Nr <= readable; ++p) {
        std::array<unsigned char, bytes> row {};
        std::memcpy(row.data(), b + (p * ldb) + jr, bytes);
        for (std::size_t j {0}; j < bytes; ++j) {
          row[j] = static_cast<unsigned char>(row[j] & keep[j]);
        }
        std::memcpy(sliver + (p * Nr), row.data(), bytes);
      }
      for (; p < kc; ++p) {
        T* const row {sliver + (p * Nr)};
        std::copy_n(b + (p * ldb) + jr, width, row);
        std::fill(row + width, row + Nr, T {});
      }
    }
  }

  /*!
   * \brief \ref gemm_pack_b of `B = Bᵀᵀ`, from the row-major \p bt (`cols × kc`, leading dimension \p ldbt): each
   *        column of a sliver is a row of \p bt, read along it; a last partial sliver is padded with zeros.
   */
  template <std::size_t Nr,
            typename T>
  void gemm_pack_bt(const T*    bt,
                    std::size_t ldbt,
                    std::size_t kc,
                    std::size_t cols,
                    T*          out)
  {
    static_assert(Nr % 2 == 0, "a sliver's columns go by pairs");
    for (std::size_t jr {0}; jr < cols; jr += Nr) {
      const std::size_t width  {std::min(Nr, cols - jr)};
      T*                sliver {out + (jr * kc)};
      if (width == Nr) {
        // Two rows of Bᵀ at once, each step two neighbours of a sliver's row: one column at a time wrote one element
        // per line of the sliver (order 112, twelve columns: 7.7 µs, by pairs of rows 4.8, by 2 × 2 blocks of doubles 3.9).
        for (std::size_t j {0}; j < Nr; j += 2) {
          const T* const first  {bt + ((jr + j) * ldbt)};
          const T* const second {first + ldbt};
          std::size_t    p      {0};
          if constexpr (std::same_as<T, double>) {
#if defined(NUMERICAL_NEON_COMPILED)
            for (; p + 2 <= kc; p += 2) {
              const float64x2_t x {vld1q_f64(first + p)};
              const float64x2_t y {vld1q_f64(second + p)};
              vst1q_f64(sliver + (p * Nr) + j, vzip1q_f64(x, y));
              vst1q_f64(sliver + ((p + 1) * Nr) + j, vzip2q_f64(x, y));
            }
#elif defined(NUMERICAL_X86_COMPILED)
            for (; p + 2 <= kc; p += 2) {
              const __m128d x {_mm_loadu_pd(first + p)};
              const __m128d y {_mm_loadu_pd(second + p)};
              _mm_storeu_pd(sliver + (p * Nr) + j, _mm_unpacklo_pd(x, y));
              _mm_storeu_pd(sliver + ((p + 1) * Nr) + j, _mm_unpackhi_pd(x, y));
            }
#endif
          }
          for (; p < kc; ++p) {
            sliver[(p * Nr) + j]     = first[p];
            sliver[(p * Nr) + j + 1] = second[p];
          }
        }
        continue;
      }
      for (std::size_t j {0}; j < Nr; ++j) {
        const T* const row {bt + ((jr + j) * ldbt)};
        for (std::size_t p {0}; p < kc; ++p) {
          sliver[(p * Nr) + j] = j < width ? row[p] : T {};
        }
      }
    }
  }

  //! \brief A row-major `rows × cols` operand for the plain loop, \p x itself (\p ld apart).
  template <typename T>
  [[nodiscard]] const T* rows_in_place(const T*     x,
                                       std::size_t  ld,
                                       std::size_t& ld_out) noexcept
  {
    ld_out = ld;
    return x;
  }

  //! \brief The side of the tiles in which \ref transpose_into transposes: a tile's rows and columns both
  //!        stay in the cache, where a whole column read across rows misses on every element.
  inline constexpr std::size_t qr_transpose_tile {32};

#if defined(NUMERICAL_NEON_COMPILED)
  /*!
   * \brief The `4 × 4` doubles at \p from (rows \p cols apart) into \p to (rows \p rows apart) as their transpose, by
   *        `2 × 2` blocks in the vector registers: two runs of two read, two written. On arm64 a tile's column read
   *        across its rows, one element a row, took 1.7 times as long (order 1000: 187 µs, 96 so; order 2000 1050,
   *        685), under clang and GCC alike.
   */
  inline void transpose_four(const double* from,
                             std::size_t   cols,
                             double*       to,
                             std::size_t   rows) noexcept
  {
    for (std::size_t r {0}; r < 4; r += 2) {
      for (std::size_t c {0}; c < 4; c += 2) {
        const float64x2_t upper {vld1q_f64(from + (r * cols) + c)};
        const float64x2_t lower {vld1q_f64(from + ((r + 1) * cols) + c)};
        vst1q_f64(to + (c * rows) + r, vzip1q_f64(upper, lower));
        vst1q_f64(to + ((c + 1) * rows) + r, vzip2q_f64(upper, lower));
      }
    }
  }

#endif

  //! \brief The rows \p i0 to \p i1 and columns \p j0 to \p j1 of a tile of \ref transpose_into, four rows at a time by
  //!        `4 × 4` blocks of doubles on arm64 (`transpose_four`, compiled there alone). \return The first row left
  //!        to the plain loop: \p i0 for any other type or processor.
  template <typename T>
  [[nodiscard]] std::size_t transpose_by_fours([[maybe_unused]] const T   * from,
                                               [[maybe_unused]] std::size_t rows,
                                               [[maybe_unused]] std::size_t cols,
                                               [[maybe_unused]] T*          to,
                                               std::size_t                  i0,
                                               [[maybe_unused]] std::size_t i1,
                                               [[maybe_unused]] std::size_t j0,
                                               [[maybe_unused]] std::size_t j1) noexcept
  {
#if defined(NUMERICAL_NEON_COMPILED)
    if constexpr (std::is_same_v<T, double>) {
      std::size_t i {i0};
      for (; i + 4 <= i1; i += 4) {
        std::size_t j {j0};
        for (; j + 4 <= j1; j += 4) {
          transpose_four(from + (i * cols) + j, cols, to + (j * rows) + i, rows);
        }
        for (; j < j1; ++j) {
          for (std::size_t r {i}; r < i + 4; ++r) {
            to[(j * rows) + r] = from[(r * cols) + j];
          }
        }
      }
      return i;
    }
    else {
      return i0;
    }
#else
    return i0;
#endif
  }

  //! \brief The row-major `rows × cols` \p from into \p to as its transpose, `cols × rows` row-major, by tiles,
  //!        bands of them on the threads (a pass bound by the memory, its bounds captured by value); on arm64, doubles
  //!        by `4 × 4` blocks within a tile (\ref transpose_by_fours).
  template <typename T>
  void transpose_into(const T*    from,
                      std::size_t rows,
                      std::size_t cols,
                      T*          to)
  {
    if (rows == 1 || cols == 1) { // a row or a column: the same elements in the same order
      std::copy_n(from, rows * cols, to);
      return;
    }
    parallel_for((rows + qr_transpose_tile - 1) / qr_transpose_tile, memory_element_weight * qr_transpose_tile * cols, [from, rows, cols, to](std::size_t band) {
                   const std::size_t i0 {band * qr_transpose_tile};
                   const std::size_t i1 {std::min(i0 + qr_transpose_tile, rows)};
                   for (std::size_t j0 {0}; j0 < cols; j0 += qr_transpose_tile) {
                     const std::size_t j1 {std::min(j0 + qr_transpose_tile, cols)};
                     const std::size_t i  {transpose_by_fours(from, rows, cols, to, i0, i1, j0, j1)};
                     for (std::size_t j {j0}; j < j1; ++j) {
                       for (std::size_t r {i}; r < i1; ++r) {
                         to[(j * rows) + r] = from[(r * cols) + j];
                       }
                     }
                   }
                 });
  }

  //! \brief A row-major `rows × cols` operand for the plain loop, copied into \p scratch from its transpose \p x
  //!        (`cols × rows`, \p ld apart).
  template <typename T>
  [[nodiscard]] const T* rows_from_transpose(const T*     x,
                                             std::size_t  ld,
                                             std::size_t  rows,
                                             std::size_t  cols,
                                             buffer<T>&   scratch,
                                             std::size_t& ld_out)
  {
    scratch.resize(rows * cols);
    T* const out {scratch.data()};
    ld_out = cols;
    // x's rows together: by tiles, bands of them on the threads (\ref transpose_into), where the pieces below took one
    // thread (145 × 668 doubles, eight x86-64 threads: 62 µs, 16 by tiles; one arm64 core 43, 27).
    if (ld == rows) {
      transpose_into(x, cols, rows, out);
      return out;
    }
    // By pieces (transpose_walk): along the rows of x, a power of two of bytes apart, the copy's rows evicted one
    // another (one arm64 core: 256 × 256 doubles 171 → 25 µs, 128 × 128 complex128 35 → 7.7; x86-64, GCC, 128 × 128
    // doubles 33 → 7.9, 64 × 64 complex128 9.1 → 3.2).
    transpose_walk(0, rows, 0, cols, transpose_piece(ld * sizeof(T), cols * sizeof(T)), [out, x, ld, cols](std::size_t i, std::size_t j) {
                     out[(i * cols) + j] = x[(j * ld) + i];
                   });
    return out;
  }

  //! \brief B as \ref gemm_packed reads it by default: row-major, `k × n`, its rows `ldb` apart.
  struct b_rows
  {
    //! \brief The `kc × cols` block of B from row \p p0 and column \p j0 into slivers of \p Nr columns.
    template <std::size_t Nr,
              typename T>
    static void pack(const T*    b,
                     std::size_t ldb,
                     std::size_t p0,
                     std::size_t j0,
                     std::size_t kc,
                     std::size_t cols,
                     T*          out)
    {
      gemm_pack_b<Nr>(b + (p0 * ldb) + j0, ldb, kc, cols, out);
    }

    //! \brief Whether \p Kernel reads B's whole slivers in place.
    template <typename Kernel>
    [[nodiscard]] static constexpr bool in_place(std::size_t ldb) noexcept
    {
      return Kernel::reads_b_in_place(ldb);
    }

    //! \brief The `rows × cols` operand row-major for the plain loop: \p x itself, \p ld apart.
    template <typename T>
    [[nodiscard]] static const T* rows_of(const T*     x,
                                          std::size_t  ld,
                                          std::size_t  /*rows*/,
                                          std::size_t  /*cols*/,
                                          buffer<T>&   /*scratch*/,
                                          std::size_t& ld_out)
    {
      return rows_in_place(x, ld, ld_out);
    }

    //! \brief B's element in row \p p and column \p j.
    template <typename T>
    [[nodiscard]] static const T& at(const T*    b,
                                     std::size_t ldb,
                                     std::size_t p,
                                     std::size_t j) noexcept
    {
      return b[(p * ldb) + j];
    }
  };

  //! \brief B given as `Bᵀ`: row-major, `n × k`, its rows `ldb` apart (C = A·Bᵀᵀ, no copy of the transpose).
  struct b_transposed
  {
    //! \brief The `kc × cols` block of B from row \p p0 and column \p j0 (Bᵀ's rows from \p j0, its columns from
    //!        \p p0) into slivers of \p Nr columns.
    template <std::size_t Nr,
              typename T>
    static void pack(const T*    bt,
                     std::size_t ldbt,
                     std::size_t p0,
                     std::size_t j0,
                     std::size_t kc,
                     std::size_t cols,
                     T*          out)
    {
      gemm_pack_bt<Nr>(bt + (j0 * ldbt) + p0, ldbt, kc, cols, out);
    }

    //! \brief Never in place: a sliver's columns lie apart.
    template <typename Kernel>
    [[nodiscard]] static constexpr bool in_place(std::size_t /*ldbt*/) noexcept
    {
      return false;
    }

    //! \brief The `rows × cols` operand row-major for the plain loop, copied from its transpose \p x (\p ld apart)
    //!        into \p scratch.
    template <typename T>
    [[nodiscard]] static const T* rows_of(const T*     x,
                                          std::size_t  ld,
                                          std::size_t  rows,
                                          std::size_t  cols,
                                          buffer<T>&   scratch,
                                          std::size_t& ld_out)
    {
      return rows_from_transpose(x, ld, rows, cols, scratch, ld_out);
    }

    //! \brief B's element in row \p p and column \p j: `Bᵀ`'s in row \p j and column \p p.
    template <typename T>
    [[nodiscard]] static const T& at(const T*    bt,
                                     std::size_t ldbt,
                                     std::size_t p,
                                     std::size_t j) noexcept
    {
      return bt[(j * ldbt) + p];
    }
  };

  /*!
   * \brief The slivers of \p Mr rows of A (`rows × kc`), column by column, from its transpose \p at (`kc × rows`
   *        row-major, \p ldat apart): each column of a sliver is a run of a row of \p at; a last partial sliver is
   *        padded with zeros, as \ref gemm_pack_a lays them out.
   */
  template <std::size_t Mr,
            typename T>
  void gemm_pack_at(const T*    at,
                    std::size_t ldat,
                    std::size_t rows,
                    std::size_t kc,
                    T*          out)
  {
    for (std::size_t ir {0}; ir < rows; ir += Mr) {
      const std::size_t mr     {std::min(Mr, rows - ir)};
      T*                sliver {out + (ir * kc)};
      for (std::size_t p {0}; p < kc; ++p) {
        const T* const column {at + (p * ldat) + ir};
        for (std::size_t i {0}; i < Mr; ++i) {
          sliver[(p * Mr) + i] = i < mr ? column[i] : T {};
        }
      }
    }
  }

  //! \brief A as \ref gemm_packed reads it by default: row-major, `m × k`, its rows `lda` apart, packed by the tile.
  struct a_rows
  {
    //! \brief The rows from \p i0 of A, `rows × kc` from column \p p0, packed for \p Kernel.
    template <typename Kernel,
              typename T>
    static void pack(const T*    a,
                     std::size_t lda,
                     std::size_t i0,
                     std::size_t p0,
                     std::size_t rows,
                     std::size_t kc,
                     T*          out)
    {
      Kernel::pack_a(a + (i0 * lda) + p0, lda, rows, kc, out);
    }

#ifdef NUMERICAL_X86_COMPILED // the complex tiles that read A in place
    //! \brief Element `(i, p)` of A where it lies, and the elements between one step of the depth and the next, and
    //!        between one row and the next (\ref gemm_packed's A read in place).
    template <typename T>
    [[nodiscard]] static const T* element(const T*    a,
                                          std::size_t lda,
                                          std::size_t i,
                                          std::size_t p) noexcept
    {
      return a + (i * lda) + p;
    }

    //! \brief \ref element's elements between one step of the depth and the next.
    [[nodiscard]] static constexpr std::size_t step(std::size_t /*lda*/) noexcept
    {
      return 1;
    }

    //! \brief \ref element's elements between one row and the next.
    [[nodiscard]] static constexpr std::size_t across(std::size_t lda) noexcept
    {
      return lda;
    }

#endif

    //! \brief A row-major for the plain loop: itself.
    template <typename T>
    [[nodiscard]] static const T* rows_of(const T*     a,
                                          std::size_t  lda,
                                          std::size_t  /*rows*/,
                                          std::size_t  /*cols*/,
                                          buffer<T>&   /*scratch*/,
                                          std::size_t& ld_out)
    {
      return rows_in_place(a, lda, ld_out);
    }

    //! \brief A's element in row \p i and column \p p.
    template <typename T>
    [[nodiscard]] static const T& at(const T*    a,
                                     std::size_t lda,
                                     std::size_t i,
                                     std::size_t p) noexcept
    {
      return a[(i * lda) + p];
    }
  };

  //! \brief A given as `Aᵀ`: row-major, `k × m`, its rows `lda` apart (C = Aᵀᵀ·B, no copy of the transpose).
  struct a_transposed
  {
    //! \brief The rows from \p i0 of A, `rows × kc` from column \p p0, packed as \p Kernel lays them out
    //!        (\ref gemm_pack_at).
    template <typename Kernel,
              typename T>
    static void pack(const T*    at,
                     std::size_t ldat,
                     std::size_t i0,
                     std::size_t p0,
                     std::size_t rows,
                     std::size_t kc,
                     T*          out)
    {
      gemm_pack_at<Kernel::mr>(at + (p0 * ldat) + i0, ldat, rows, kc, out);
    }

#ifdef NUMERICAL_X86_COMPILED // the complex tiles that read A in place
    //! \brief Element `(i, p)` of A where it lies, in its transpose \p at (\ref a_rows::element).
    template <typename T>
    [[nodiscard]] static const T* element(const T*    at,
                                          std::size_t ldat,
                                          std::size_t i,
                                          std::size_t p) noexcept
    {
      return at + (p * ldat) + i;
    }

    //! \brief \ref element's elements between one step of the depth and the next.
    [[nodiscard]] static constexpr std::size_t step(std::size_t ldat) noexcept
    {
      return ldat;
    }

    //! \brief \ref element's elements between one row and the next.
    [[nodiscard]] static constexpr std::size_t across(std::size_t /*ldat*/) noexcept
    {
      return 1;
    }

#endif

    //! \brief A row-major for the plain loop, copied from \p at into \p scratch.
    template <typename T>
    [[nodiscard]] static const T* rows_of(const T*     at,
                                          std::size_t  ldat,
                                          std::size_t  rows,
                                          std::size_t  cols,
                                          buffer<T>&   scratch,
                                          std::size_t& ld_out)
    {
      return rows_from_transpose(at, ldat, rows, cols, scratch, ld_out);
    }

    //! \brief A's element in row \p i and column \p p: `Aᵀ`'s in row \p p and column \p i.
    template <typename T>
    [[nodiscard]] static const T& at(const T*    at_,
                                     std::size_t ldat,
                                     std::size_t i,
                                     std::size_t p) noexcept
    {
      return at_[(p * ldat) + i];
    }
  };

  /*!
   * \brief The vector path's tile: \ref gemm_mr × \ref gemm_nr elements of C in registers (\ref gemm_kernel),
   *        each product rounded before its sum unless the compiler contracts `c + a·b` into a fused multiply-add.
   */
  template <typename T>
  struct vector_tile_kernel
  {
    static constexpr std::size_t mr           {gemm_mr};             //!< The tile's rows.
    static constexpr std::size_t nr           {gemm_nr<T>};          //!< The tile's columns.
    static constexpr std::size_t depth        {gemm_kc};             //!< The panel depth.
    static constexpr std::size_t block_rows   {gemm_mc};             //!< The rows of one task, a whole number of tiles.
    //! \brief The most rows of A for which \ref gemm_packed reads B in place at any distance between its rows (where
    //!        \ref reads_b_in_place does at all): one row of tiles, each of B's slivers read once. Six AVX2 cores, B of
    //!        300 to 800 square: 1 to 8 rows 22 to 40 % faster, 16 to 72 up to 2.5 times slower, B read again for each
    //!        row of tiles.
    static constexpr std::size_t b_in_place_rows {mr};
    static constexpr std::size_t speedup         {gemm_kernel_speedup}; //!< The weight of its work (\ref gemm_kernel_speedup).
    static constexpr std::size_t serial_below    {1};                   //!< Every product with work shares it (\ref gemm_shares).

    //! \brief Nothing to turn on around a task.
    struct session
    {};

    //! \brief Whether B's rows \p ldb apart are read in place: no farther apart than a packed sliver's (and a B
    //!        that one block of rows of A reads once, wherever its rows are: \ref gemm_packed).
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    //! \brief A's slivers for this tile (\ref gemm_pack_a).
    static void pack_a(const T*    a,
                       std::size_t lda,
                       std::size_t rows,
                       std::size_t kc,
                       T*          out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t kc,
                     const T*    ap,
                     const T*    bp,
                     std::size_t ldb,
                     T*          c,
                     std::size_t ldc,
                     std::size_t rows,
                     std::size_t cols)
    {
      gemm_tile<T> accumulators;
      accumulators.fill(T {});
      for (std::size_t i {0}; i < rows; ++i) {
        std::copy_n(c + (i * ldc), cols, accumulators.data() + (i * nr));
      }
      gemm_kernel(kc, ap, bp, ldb, accumulators);
      for (std::size_t i {0}; i < rows; ++i) {
        std::copy_n(accumulators.data() + (i * nr), cols, c + (i * ldc));
      }
    }
  };

#ifdef NUMERICAL_NEON_COMPILED
  //! \brief The NEON path's tile (\ref neon_kernel): the vector tile's shape, packing and panels, each multiply-add fused.
  template <typename T>
  struct neon_tile_kernel : vector_tile_kernel<T>
  {
    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart;
    //!        always inlined: once \ref gemm_packed could read B in place, GCC 14 stopped inlining it into the task
    //!        loop, and a Cholesky of order 17 to 33 on the NEON tile ran 10–17 % slower.
    NUMERICAL_ALWAYS_INLINE static void tile(std::size_t kc,
                                             const T*    ap,
                                             const T*    bp,
                                             std::size_t ldb,
                                             T*          c,
                                             std::size_t ldc,
                                             std::size_t rows,
                                             std::size_t cols) noexcept
    {
      constexpr std::size_t nr           {vector_tile_kernel<T>::nr};
      gemm_tile<T>          accumulators {};
      for (std::size_t i {0}; i < rows; ++i) {
        std::copy_n(c + (i * ldc), cols, accumulators.data() + (i * nr));
      }
      neon_kernel(kc, ap, bp, ldb, accumulators);
      for (std::size_t i {0}; i < rows; ++i) {
        std::copy_n(accumulators.data() + (i * nr), cols, c + (i * ldc));
      }
    }
  };
#endif

#ifdef NUMERICAL_AMX_COMPILED
  //! \brief The AMX path's tile (\ref amx_tile_f64): \ref amx_mr × \ref amx_nr elements of C in the Z registers,
  //!        each element a chain of fused multiply-adds.
  struct amx_tile_kernel
  {
    static constexpr std::size_t mr {amx_mr}; //!< The tile's rows.
    static constexpr std::size_t nr {amx_nr}; //!< The tile's columns.
    //! \brief The panel depth: the AMX reads its operands from the L2 cache, where a deeper panel still fits, and
    //!        each panel loads and stores its tiles of C once.
    static constexpr std::size_t depth      {512};
    static constexpr std::size_t block_rows {gemm_mc};             //!< The rows of one task, a whole number of tiles.
    //! \brief One block of rows reads B in place: packing it was a pass over it the product then made again (6 rows
    //!        of A by a B of 700 × 800 doubles: 61 % of the time).
    static constexpr std::size_t b_in_place_rows {block_rows};
    static constexpr std::size_t speedup         {gemm_kernel_speedup}; //!< The weight of its work (\ref gemm_kernel_speedup):
                                                                        //!< fewer threads paid AMX more (QR of order 256: 2.34 ms, 2.62 at a quarter).
    //! \brief The multiply-adds below which the product runs on the caller alone: a cluster of cores shares one
    //!        AMX, so threads beside the caller pay only when the product spans clusters (M1 Pro, order 192:
    //!        70 µs on one thread, 84 on its threads; order 248: 151 against 174; order 256: 149 against 129).
    static constexpr std::size_t serial_below {std::size_t {1} << 24};
    using session = amx_session; //!< The AMX on for a task.

    //! \brief Whether B's rows \p ldb apart are read in place: up to \ref amx_in_place_stride.
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= amx_in_place_stride;
    }

    //! \brief B's last partial sliver read in place (\ref reads_partial_b_in_place): a tile stores only its columns.
    static constexpr bool partial_b_in_place {true};

    //! \brief A's slivers for this tile, written past the L1 (\ref amx_pack_a).
    static void pack_a(const double* a,
                       std::size_t   lda,
                       std::size_t   rows,
                       std::size_t   kc,
                       double*       out) noexcept
    {
      amx_pack_a(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t   kc,
                     const double* ap,
                     const double* bp,
                     std::size_t   ldb,
                     double*       c,
                     std::size_t   ldc,
                     std::size_t   rows,
                     std::size_t   cols) noexcept
    {
      amx_tile_f64(kc, ap, bp, ldb, c, ldc, rows, cols);
    }

    //! \brief \ref tile where C holds nothing yet (\p fresh): the accumulators from zero (\ref writes_fresh).
    static void tile(std::size_t   kc,
                     const double* ap,
                     const double* bp,
                     std::size_t   ldb,
                     double*       c,
                     std::size_t   ldc,
                     std::size_t   rows,
                     std::size_t   cols,
                     bool          fresh) noexcept
    {
      amx_tile_f64(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief \ref amx_tile_kernel for `float`: 32 × 32 tiles of four 16 × 16 accumulators.
  struct amx_tile_kernel_f32
  {
    static constexpr std::size_t mr              {amx_f32_side};
    static constexpr std::size_t nr              {amx_f32_side};
    static constexpr std::size_t depth           {512};
    static constexpr std::size_t block_rows      {gemm_mc};
    static constexpr std::size_t b_in_place_rows {block_rows};
    static constexpr std::size_t speedup         {gemm_kernel_speedup};
    static constexpr std::size_t serial_below    {std::size_t {1} << 24};
    using session = amx_session;

    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= 2 * amx_in_place_stride;
    }

    //! \brief B's last partial sliver read in place (\ref reads_partial_b_in_place): a tile stores only its columns.
    static constexpr bool partial_b_in_place {true};

    static void pack_a(const float* a,
                       std::size_t  lda,
                       std::size_t  rows,
                       std::size_t  kc,
                       float*       out) noexcept
    {
      amx_pack_a_f32(a, lda, rows, kc, out);
    }

    static void tile(std::size_t  kc,
                     const float* ap,
                     const float* bp,
                     std::size_t  ldb,
                     float*       c,
                     std::size_t  ldc,
                     std::size_t  rows,
                     std::size_t  cols) noexcept
    {
      amx_tile_f32(kc, ap, bp, ldb, c, ldc, rows, cols);
    }

    //! \brief \ref tile where C holds nothing yet (\p fresh): the accumulators from zero (\ref writes_fresh).
    static void tile(std::size_t  kc,
                     const float* ap,
                     const float* bp,
                     std::size_t  ldb,
                     float*       c,
                     std::size_t  ldc,
                     std::size_t  rows,
                     std::size_t  cols,
                     bool         fresh) noexcept
    {
      amx_tile_f32(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };
#endif

  //! \brief The least depth at which rows of C wider than one block (\ref narrow_columns) run by blocks in
  //!        \ref gemm_rows; one block or narrower takes any depth past 1. Against the plain loop of unknown width, on
  //!        500 random shapes below the packed kernel, the blocks took 0.11 to 0.63 times as long from a depth of 2
  //!        on arm64 (M1 Pro, geometric means by width); on x86-64, where the loop has the baseline's vectors, 0.35 to
  //!        0.90 from a depth of 8 but 1.08 to 1.31 below it past one block (six AVX2 cores, GCC 13).
#ifdef NUMERICAL_X86_COMPILED
  inline constexpr std::size_t narrow_least_depth {8};
#else
  inline constexpr std::size_t narrow_least_depth {2};
#endif

  //! \brief The columns of C one block of \ref gemm_rows keeps in registers over the whole depth.
  inline constexpr std::size_t narrow_columns {8};

  /*!
   * \brief The most columns of C for which \ref gemm runs any product by \ref gemm_rows, whose
   *        blocks keep C's rows in registers over the whole depth: the packed kernel's tile spans 16 or more columns,
   *        so a narrower C left most of it idle (x86-64, 169 × 579 by 579 × 2: 82 µs, OpenBLAS 13). Both round each
   *        term as the path's tile does, so the same bits. Against the packed kernel on 200 random products of 1 to 24
   *        columns: x86-64 0.42 to 0.64 times as long by width (ten AVX-512 cores, six AVX2 cores, GCC); arm64 under
   *        GCC 0.44 to 0.54; under Clang 0.60 up to 8 columns, while from 9 its packed tile kept pace and some
   *        products took twice as long by rows (M1 Pro).
   */
#if defined(NUMERICAL_X86_COMPILED) || !defined(__clang__)
  inline constexpr std::size_t gemm_rows_columns {24};
#else
  inline constexpr std::size_t gemm_rows_columns {8};
#endif

  /*!
   * \brief The most multiply-adds of a product \ref gemm runs by rows (\ref gemm_rows) whatever its width: up to there
   *        its rows' blocks, on the threads (\ref gemm_rows_weight), finished before the packed kernel had packed and
   *        shared its work. Six AVX2 cores: order 64 14.5 → 7.2 µs, 80 20.3 → 8.9, 96 24.5 → 12.7, 40 × 60 by 60 ×
   *        100 14.2 → 7.5; arm64 under GCC order 80 32 → 15, 96 49 → 18. Under Clang on arm64 the packed tiles (the
   *        AMX's) kept small products ahead, order 64 3.3 µs against 12 by rows: none there (\ref by_rows). Fewer
   *        rows than one of gemm_rows' blocks (\ref narrow_group) stay packed, B then read in place (arm64 under GCC,
   *        3 × 137 by 137 × 138: 1.48 times as long by rows). The same bits.
   */
  inline constexpr std::size_t gemm_rows_work {std::size_t {1} << 20U};

  /*!
   * \brief The divisor of a block of \ref gemm_rows' rows' multiply-adds as its threads are weighed: on x86-64 its
   *        work itself, so a product of order 64 takes the threads (six AVX2 cores: 11.5 → 7.4 µs; 1000 × 64 by 64 × 5
   *        28.3 → 10.8); on arm64 half of it, where weighing the whole slowed narrow products a fifth (M1 Pro,
   *        300 × 300 by 300 × 8 under Clang, 128 × 128 by 128 × 8 5.9 → 7.3 µs) and a quarter kept tall ones on one
   *        thread (eight threads: 4000 × 16 by 16 × 8 28 → 13 µs, 4000 × 64 by 64 × 2 58 → 26, 200 × 200 by 200 × 8
   *        14 → 10; GCC 14 alike).
   */
#ifdef NUMERICAL_X86_COMPILED
  inline constexpr std::size_t gemm_rows_weight {1};
#else
  inline constexpr std::size_t gemm_rows_weight {2};
#endif

  /*!
   * \brief `sum + a·b` as the vector tile rounds it (\ref vector_tile_kernel), so that the plain loop's elements are its
   *        own: under Clang's -ffp-contract=on one expression, fused in both; under GCC's, whose vector extensions fuse
   *        nothing while a scalar statement's multiply-add fuses, the product apart, a statement of its own.
   */
  template <typename T>
  [[nodiscard]] inline T rounded_apart_add(T sum,
                                           T a,
                                           T b) noexcept
  {
#if defined(__GNUC__) && !defined(__clang__)
    const T product {a * b};
    return sum + product;
#else
    return sum + (a * b);
#endif
  }

  //! \brief \ref rounded_apart_add of complex numbers: the product in line (\ref operator_times, the operator's own
  //!        rounding, unfused), where it was a call that took a sixth of a complex LU.
  template <typename R>
  [[nodiscard]] inline std::complex<R> rounded_apart_add(std::complex<R> sum,
                                                         std::complex<R> a,
                                                         std::complex<R> b) noexcept
  {
    return sum + operator_times(a, b);
  }

  //! \brief The rows of C one block of \ref gemm_rows takes together: each element a chain of multiply-adds that
  //!         waits on its last, four rows give the units four times the chains (M1 Pro, order 8 to 24: 1.6 to 1.9
  //!         times as fast as one row; two rows on six x86-64 AVX2 cores, the fastest there, were within 7 %).
  inline constexpr std::size_t narrow_group {4};

  //! \brief The multiply-adds by rows a thread takes at most past \ref gemm_rows_work, the blocks of rows shared out:
  //!        the packed product's pass of packing and its tasks scale less well there (all threads, order 128: six AVX2
  //!        cores 31 → 24 µs, ten AVX-512 cores 32 → 21, eight arm64 cores under GCC 72 → 30; of 150 drawn products, those
  //!        it moves 0.64, 0.58 and 0.38 times as long). On one thread the packed product stays, 2.3 times as fast at
  //!        order 128 on AVX-512.
  inline constexpr std::size_t gemm_rows_share {std::size_t {1} << 19U};

#if !defined(NUMERICAL_X86_COMPILED) && defined(__clang__) // by_rows' rule for Clang on arm64 (GCC's is x86-64's)
  /*!
   * \brief The most columns, past \ref gemm_rows_columns, for which \ref gemm runs a product by rows where its blocks of
   *        rows take \ref rows_threaded_least threads or more: narrower than the AMX's tile, the packed products of 9 to
   *        15 columns shared out little of their work (200 × 526 by 526 × 10, eight threads: 41 µs packed, 35 on one
   *        thread). On 270 drawn products of 9 to 15 columns on eight threads (M1 Pro), those it moves took 0.85 times as
   *        long on the AMX path and 0.75 on NEON's (geometric means), none longer; on one thread none moves, where the
   *        packed tiles kept the larger ones ahead (472 × 690 by 690 × 14: 118 µs, 215 by rows).
   */
  inline constexpr std::size_t rows_threaded_columns {15};

  //! \brief The threads \ref gemm_rows' blocks must take for \ref rows_threaded_columns' products to run by rows: on
  //!        fewer, the packed tiles kept them ahead (64 × 196 by 196 × 15 on eight threads, one block's worth of
  //!        threads: 4.2 µs packed, 8.4 by rows).
  inline constexpr std::size_t rows_threaded_least {3};
#endif

#if defined(NUMERICAL_AMX_COMPILED) && defined(__clang__) // by_rows' rule for Clang on arm64 (GCC's is x86-64's)
  /*!
   * \brief The deepest product the AMX path leaves to \ref gemm_rows where its rows take \ref amx_shallow_threads
   *        threads or more: the AMX shares out none of a shallow product's work among the cores (1000 × 16 by 16 × 1000,
   *        M1 Pro, 305 µs on one thread and on eight), where the rows' blocks run on all of them (184 µs on eight). On
   *        180 drawn products of depth 8 to 16 on eight threads, those it moves took 0.36 times as long (geometric mean),
   *        none longer than 0.89; past it, depth 32 had products 1.7 times as long by rows. NEON's packed tiles share the
   *        work themselves: the same products on the NEON path took 1.01 times as long by rows, so it keeps them.
   */
  inline constexpr std::size_t amx_shallow_depth {16};

  //! \brief The threads \ref gemm_rows' blocks must take for \ref amx_shallow_depth's products to run by rows: on fewer,
  //!        the AMX's single unit kept them ahead (145 × 11 by 11 × 160 on one thread by rows, 2.2 times as long).
  inline constexpr std::size_t amx_shallow_threads {3};
#endif

  /*!
   * \brief Whether \ref gemm runs an `m × k` by `k × n` product by rows (\ref gemm_rows): \ref gemm_rows_columns columns
   *        or fewer; or, from \ref narrow_group rows, \ref gemm_rows_work multiply-adds or fewer, or \ref gemm_rows_share
   *        a thread where its blocks of rows give at least half the threads one each (fewer, and the packed product's
   *        tasks, which split the columns too, are faster: 12 × 302 by 302 × 389 on ten AVX-512 cores, 1.6 times). Where
   *        the target's packed tiles do not keep a small product ahead; there (Clang on arm64), on the AMX path, a
   *        product of `amx_shallow_depth` or less whose rows take `amx_shallow_threads` threads or more (where the AMX
   *        path is compiled).
   */
  [[nodiscard]] inline bool by_rows([[maybe_unused]] std::size_t m,
                                    std::size_t                  n,
                                    [[maybe_unused]] std::size_t k)
  {
#if defined(NUMERICAL_X86_COMPILED) || !defined(__clang__)
    if (n <= gemm_rows_columns || (m >= narrow_group && m * n * k <= gemm_rows_work)) {
      return true;
    }
    // The threads read only past the cheaper tests; a block of rows each at most.
    const std::size_t all     {max_threads()};
    const std::size_t threads {std::min(all, m / narrow_group)};
    return m >= narrow_group && 2 * threads >= all && m * n * k <= gemm_rows_share * threads;
#else
    if (n <= gemm_rows_columns) {
      return true;
    }
    if (n <= rows_threaded_columns && m >= narrow_group) { // gemm_rows' blocks, as it shares them out
      return parallel_threads((m + narrow_group - 1) / narrow_group, narrow_group * k * n / gemm_rows_weight) >= rows_threaded_least;
    }
#  if defined(NUMERICAL_AMX_COMPILED)
    if (k <= amx_shallow_depth && gemm_path_current() == gemm_path::amx) { // gemm_rows' blocks, as it shares them out
      return parallel_threads((m + narrow_group - 1) / narrow_group, narrow_group * k * n / gemm_rows_weight) >= amx_shallow_threads;
    }
#  endif
    return false; // Clang on arm64: the AMX's and NEON's packed tiles kept small products ahead
#endif
  }

  //! \brief How \ref numerical::detail::gemm_rows rounds each term `sum + a·b`, as the tile of the path in use does: as the compiler
  //!        rounds it (the vector tile's way), one fused multiply-add (arm64's NEON and AMX tiles), or one fused
  //!        multiply-add of AVX2's unit (the x86-64 tiles), in code built for any x86-64 processor.
  enum class term_rounding : unsigned char
  {
    compiler,  //!< As the compiler rounds `sum + a·b` (\ref rounded_apart_add).
    fused,     //!< `std::fma`, where every target has the instruction.
    x86_fused, //!< `std::fma` in functions built for AVX2 with FMA.
  };

  //! \brief The rounding mode \p Mode as a type, which picks \ref rounded_term's overload.
  template <term_rounding Mode>
  using rounding_is = std::integral_constant<term_rounding, Mode>;

  //! \brief `sum + a·b` as the compiler rounds it (\ref rounded_apart_add).
  template <typename T>
  [[nodiscard]] inline T rounded_term(rounding_is<term_rounding::compiler> /*mode*/,
                                      T sum,
                                      T a,
                                      T b) noexcept
  {
    return rounded_apart_add(sum, a, b);
  }

  //! \brief `sum + a·b` as one fused multiply-add.
  template <typename T>
  [[nodiscard]] inline T rounded_term(rounding_is<term_rounding::fused> /*mode*/,
                                      T sum,
                                      T a,
                                      T b) noexcept
  {
    return std::fma(a, b, sum);
  }

  //! \brief What a product finds in C: the sums it adds to (`C += A·B`), or nothing it reads (`C = A·B`). Then the
  //!        blocks by rows start their sums at zero and the packed tasks zero their block of C before its first panel, on
  //!        the thread that computes it, where the caller's zeroing had the threads take C's lines from its cache (six
  //!        AVX2 cores, all threads: order 64 7.1 → 5.2 µs, 96 12.7 → 9.4, 128 32.7 → 28.8; one: 32 1.62 → 1.47).
  enum class c_start : bool
  {
    kept, //!< `C += A·B`.
    zero  //!< `C = A·B`: C's elements before the product are not read.
  };

#ifdef NUMERICAL_X86_COMPILED
  //! \brief \ref narrow_block's \c term_rounding::x86_fused block, built for AVX2 with FMA: there `std::fma` is the
  //!        instruction (in code built for any x86-64, a call), the block's sums as narrow_block keeps them.
  template <std::size_t R, std::size_t N, typename T>
  NUMERICAL_OUT_OF_LINE NUMERICAL_TARGET("avx2,fma") void narrow_block_x86(std::size_t k,
                                                                           const T*    a,
                                                                           std::size_t lda,
                                                                           const T*    b,
                                                                           std::size_t ldb,
                                                                           T*          c,
                                                                           std::size_t ldc,
                                                                           c_start     start) noexcept
  {
    std::array<T, R * N> sums {}; // from zero where C holds nothing
    if (start == c_start::kept) {
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t e {0}; e < R * N; ++e) {
        sums[e] = c[((e / N) * ldc) + (e % N)];
      }
    }
    for (std::size_t p {0}; p < k; ++p) {
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t r {0}; r < R; ++r) {
        const T ap {a[(r * lda) + p]};
        NUMERICAL_UNROLL_BLOCK
        for (std::size_t j {0}; j < N; ++j) {
          sums[(r * N) + j] = std::fma(ap, b[(p * ldb) + j], sums[(r * N) + j]);
        }
      }
    }
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t e {0}; e < R * N; ++e) {
      c[((e / N) * ldc) + (e % N)] = sums[e];
    }
  }

  /*!
   * \brief The plain loop's row of \ref gemm_rows in \c term_rounding::x86_fused, built for AVX2 with FMA: each element's
   *        sum, from C or from zero as \p start says, held in a register over the whole depth (four vectors of columns
   *        at a time), where each step of the depth read and wrote the row again; the same fused chain for each element.
   */
  NUMERICAL_TARGET("avx2,fma") inline void plain_row_x86(std::size_t    n,
                                                         std::size_t    k,
                                                         const double*  a,
                                                         const double*  b,
                                                         std::size_t    ldb,
                                                         double*        c,
                                                         c_start        start) noexcept
  {
    constexpr std::size_t width {4};
    const bool            kept  {start == c_start::kept};
    // A zero depth leaves C as it is: none of its elements read or written.
    if (k == 0 && kept) {
      return;
    }
    std::size_t           j     {0};
    for (; j + (4 * width) <= n; j += 4 * width) { // four vectors of columns at a time
      __m256d s0 {kept ? _mm256_loadu_pd(c + j) : _mm256_setzero_pd()};
      __m256d s1 {kept ? _mm256_loadu_pd(c + j + width) : _mm256_setzero_pd()};
      __m256d s2 {kept ? _mm256_loadu_pd(c + j + (2 * width)) : _mm256_setzero_pd()};
      __m256d s3 {kept ? _mm256_loadu_pd(c + j + (3 * width)) : _mm256_setzero_pd()};
      for (std::size_t p {0}; p < k; ++p) {
        const __m256d  ap  {_mm256_set1_pd(a[p])};
        const double * row {b + (p * ldb) + j};
        s0 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(row), s0);
        s1 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(row + width), s1);
        s2 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(row + (2 * width)), s2);
        s3 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(row + (3 * width)), s3);
      }
      _mm256_storeu_pd(c + j, s0);
      _mm256_storeu_pd(c + j + width, s1);
      _mm256_storeu_pd(c + j + (2 * width), s2);
      _mm256_storeu_pd(c + j + (3 * width), s3);
    }
    for (; j + width <= n; j += width) {
      __m256d sum {kept ? _mm256_loadu_pd(c + j) : _mm256_setzero_pd()};
      for (std::size_t p {0}; p < k; ++p) {
        sum = _mm256_fmadd_pd(_mm256_set1_pd(a[p]), _mm256_loadu_pd(b + (p * ldb) + j), sum);
      }
      _mm256_storeu_pd(c + j, sum);
    }
    for (; j < n; ++j) {
      double sum {kept ? c[j] : double {}};
      for (std::size_t p {0}; p < k; ++p) {
        sum = std::fma(a[p], b[(p * ldb) + j], sum);
      }
      c[j] = sum;
    }
    _mm256_zeroupper(); // the upper halves cleared: code past the row may be SSE alone
  }

  //! \brief \ref plain_row_x86 of `float`.
  NUMERICAL_TARGET("avx2,fma") inline void plain_row_x86(std::size_t   n,
                                                         std::size_t   k,
                                                         const float*  a,
                                                         const float*  b,
                                                         std::size_t   ldb,
                                                         float*        c,
                                                         c_start       start) noexcept
  {
    constexpr std::size_t width {8};
    const bool            kept  {start == c_start::kept};
    // A zero depth leaves C as it is: none of its elements read or written.
    if (k == 0 && kept) {
      return;
    }
    std::size_t           j     {0};
    for (; j + (4 * width) <= n; j += 4 * width) { // four vectors of columns at a time
      __m256 s0 {kept ? _mm256_loadu_ps(c + j) : _mm256_setzero_ps()};
      __m256 s1 {kept ? _mm256_loadu_ps(c + j + width) : _mm256_setzero_ps()};
      __m256 s2 {kept ? _mm256_loadu_ps(c + j + (2 * width)) : _mm256_setzero_ps()};
      __m256 s3 {kept ? _mm256_loadu_ps(c + j + (3 * width)) : _mm256_setzero_ps()};
      for (std::size_t p {0}; p < k; ++p) {
        const __m256  ap  {_mm256_set1_ps(a[p])};
        const float * row {b + (p * ldb) + j};
        s0 = _mm256_fmadd_ps(ap, _mm256_loadu_ps(row), s0);
        s1 = _mm256_fmadd_ps(ap, _mm256_loadu_ps(row + width), s1);
        s2 = _mm256_fmadd_ps(ap, _mm256_loadu_ps(row + (2 * width)), s2);
        s3 = _mm256_fmadd_ps(ap, _mm256_loadu_ps(row + (3 * width)), s3);
      }
      _mm256_storeu_ps(c + j, s0);
      _mm256_storeu_ps(c + j + width, s1);
      _mm256_storeu_ps(c + j + (2 * width), s2);
      _mm256_storeu_ps(c + j + (3 * width), s3);
    }
    for (; j + width <= n; j += width) {
      __m256 sum {kept ? _mm256_loadu_ps(c + j) : _mm256_setzero_ps()};
      for (std::size_t p {0}; p < k; ++p) {
        sum = _mm256_fmadd_ps(_mm256_set1_ps(a[p]), _mm256_loadu_ps(b + (p * ldb) + j), sum);
      }
      _mm256_storeu_ps(c + j, sum);
    }
    for (; j < n; ++j) {
      float sum {kept ? c[j] : float {}};
      for (std::size_t p {0}; p < k; ++p) {
        sum = std::fma(a[p], b[(p * ldb) + j], sum);
      }
      c[j] = sum;
    }
    _mm256_zeroupper(); // the upper halves cleared: code past the row may be SSE alone
  }

#endif

#ifdef NUMERICAL_X86_COMPILED
  /*!
   * \brief \ref narrow_block's \c term_rounding::compiler block of complex `double`s on AVX2, \p V vectors of two of
   *        its columns: each term `sum + a·b` with the product as the standard library's, `(ac − bd, ad + bc)` each
   *        part's products rounded apart (the two products of a vector, then their difference and sum together), added
   *        to its sum in ascending order of the depth. False, nothing written, where a product has a NaN part: the
   *        caller's scalar loop then takes the block, the library's handling of a product of infinities with it.
   */
  template <std::size_t R, std::size_t V>
  NUMERICAL_TARGET("avx2") bool narrow_columns_complex_x86(std::size_t                 k,
                                                           const std::complex<double>* a,
                                                           std::size_t                 lda,
                                                           const std::complex<double>* b,
                                                           std::size_t                 ldb,
                                                           std::complex<double>*       c,
                                                           std::size_t                 ldc,
                                                           c_start                     start) noexcept
  {
    static_assert(V == 1 || V == 2, "two or four complex columns, two to a vector");
    std::array<ymm_register, R * V> sums {};
    __m256d                         nan  {_mm256_setzero_pd()};
    auto* const                     cs   {reinterpret_cast<double*>(c)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is the array of its two parts
    const auto* const               as   {reinterpret_cast<const double*>(a)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    const auto* const               bs   {reinterpret_cast<const double*>(b)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t r {0}; r < R; ++r) {
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t v {0}; v < V; ++v) {
        sums[(r * V) + v].v = start == c_start::kept ? _mm256_loadu_pd(cs + (2 * ((r * ldc) + (2 * v)))) : _mm256_setzero_pd();
      }
    }
    for (std::size_t p {0}; p < k; ++p) {
      const double* const         row {bs + (2 * p * ldb)};
      std::array<ymm_register, V> bw  {};
      std::array<ymm_register, V> bx  {};
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t v {0}; v < V; ++v) {
        bw[v].v = _mm256_loadu_pd(row + (4 * v));
        bx[v].v = _mm256_permute_pd(bw[v].v, 0b0101); // each number's parts swapped
      }
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t r {0}; r < R; ++r) {
        const double* const ap {as + (2 * ((r * lda) + p))};
        const __m256d       re {_mm256_set1_pd(ap[0])};
        const __m256d       im {_mm256_set1_pd(ap[1])};
        NUMERICAL_UNROLL_BLOCK
        for (std::size_t v {0}; v < V; ++v) {
          const __m256d product {_mm256_addsub_pd(_mm256_mul_pd(re, bw[v].v), _mm256_mul_pd(im, bx[v].v))};
          nan                 = _mm256_or_pd(nan, _mm256_cmp_pd(product, product, _CMP_UNORD_Q));
          sums[(r * V) + v].v = _mm256_add_pd(sums[(r * V) + v].v, product);
        }
      }
    }
    const bool declined {_mm256_movemask_pd(nan) != 0};
    if (!declined) {
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t r {0}; r < R; ++r) {
        NUMERICAL_UNROLL_BLOCK
        for (std::size_t v {0}; v < V; ++v) {
          _mm256_storeu_pd(cs + (2 * ((r * ldc) + (2 * v))), sums[(r * V) + v].v);
        }
      }
    }
    _mm256_zeroupper(); // the upper halves cleared: code past the kernel may be SSE alone
    return !declined;
  }

  //! \brief \ref narrow_columns_complex_x86 for one column of the block, in a 128-bit vector.
  template <std::size_t R>
  NUMERICAL_TARGET("avx2") bool narrow_column_complex_x86(std::size_t                 k,
                                                          const std::complex<double>* a,
                                                          std::size_t                 lda,
                                                          const std::complex<double>* b,
                                                          std::size_t                 ldb,
                                                          std::complex<double>*       c,
                                                          std::size_t                 ldc,
                                                          c_start                     start) noexcept
  {
    std::array<xmm_register, R> sums {};
    __m128d                     nan  {_mm_setzero_pd()};
    auto* const                 cs   {reinterpret_cast<double*>(c)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is the array of its two parts
    const auto* const           as   {reinterpret_cast<const double*>(a)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    const auto* const           bs   {reinterpret_cast<const double*>(b)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    NUMERICAL_UNROLL_BLOCK
    for (std::size_t r {0}; r < R; ++r) {
      sums[r].v = start == c_start::kept ? _mm_loadu_pd(cs + (2 * r * ldc)) : _mm_setzero_pd();
    }
    for (std::size_t p {0}; p < k; ++p) {
      const __m128d bh  {_mm_loadu_pd(bs + (2 * p * ldb))};
      const __m128d bhx {_mm_permute_pd(bh, 0b01)}; // the parts swapped
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t r {0}; r < R; ++r) {
        const double* const ap      {as + (2 * ((r * lda) + p))};
        const __m128d       product {_mm_addsub_pd(_mm_mul_pd(_mm_set1_pd(ap[0]), bh), _mm_mul_pd(_mm_set1_pd(ap[1]), bhx))};
        nan       = _mm_or_pd(nan, _mm_cmp_pd(product, product, _CMP_UNORD_Q));
        sums[r].v = _mm_add_pd(sums[r].v, product);
      }
    }
    const bool declined {_mm_movemask_pd(nan) != 0};
    if (!declined) {
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t r {0}; r < R; ++r) {
        _mm_storeu_pd(cs + (2 * r * ldc), sums[r].v);
      }
    }
    return !declined;
  }

  /*!
   * \brief The \p N columns of a block by \ref narrow_columns_complex_x86 and \ref narrow_column_complex_x86: four
   *        at a time, then two, then one; false, nothing written, where any part declines (each part but the last
   *        into a copy of its columns first, copied to C once the rest held).
   */
  template <std::size_t R, std::size_t N>
  bool narrow_block_complex_x86(std::size_t                 k,
                                const std::complex<double>* a,
                                std::size_t                 lda,
                                const std::complex<double>* b,
                                std::size_t                 ldb,
                                std::complex<double>*       c,
                                std::size_t                 ldc,
                                c_start                     start) noexcept
  {
    if constexpr (N == 1) {
      return narrow_column_complex_x86<R>(k, a, lda, b, ldb, c, ldc, start);
    }
    else if constexpr (N == 2 || N == 4) {
      return narrow_columns_complex_x86<R, N / 2>(k, a, lda, b, ldb, c, ldc, start);
    }
    else {
      constexpr std::size_t                   w     {N > 4 ? 4 : 2};
      std::array<std::complex<double>, R * w> first {};
      if (start == c_start::kept) {
        for (std::size_t e {0}; e < R * w; ++e) {
          first[e] = c[((e / w) * ldc) + (e % w)];
        }
      }
      if (!narrow_columns_complex_x86<R, w / 2>(k, a, lda, b, ldb, first.data(), w, start)
          || !narrow_block_complex_x86<R, N - w>(k, a, lda, b + w, ldb, c + w, ldc, start)) {
        return false;
      }
      for (std::size_t e {0}; e < R * w; ++e) {
        c[((e / w) * ldc) + (e % w)] = first[e];
      }
      return true;
    }
  }

#endif

  //! \brief `C += A·B` for \p R rows and \p N columns of C (`C = A·B` as \p start says), each sum in ascending order of
  //!        the depth, as the plain loop's: the block held in registers, of a size the compiler knows; each term rounded
  //!        as \p Mode says. Out
  //!        of line: its unrolled sizes, inlined, spent GCC's growth budget, and the LU factorisation, which runs none
  //!        of them, lost 3 to 8 % at every order (one arm64 thread, GCC 14).
  template <std::size_t R, std::size_t N, term_rounding Mode, typename T>
  NUMERICAL_OUT_OF_LINE void narrow_block(std::size_t k,
                                          const T*    a,
                                          std::size_t lda,
                                          const T*    b,
                                          std::size_t ldb,
                                          T*          c,
                                          std::size_t ldc,
                                          c_start     start) noexcept
  {
#ifdef NUMERICAL_X86_COMPILED
    if constexpr (Mode == term_rounding::x86_fused) {
      narrow_block_x86<R, N>(k, a, lda, b, ldb, c, ldc, start);
    }
    else
#endif
    {
#ifdef NUMERICAL_X86_COMPILED
      if constexpr (Mode == term_rounding::compiler && std::is_same_v<T, std::complex<double>>) {
        if (const gemm_path path {gemm_path_current()};
            (path == gemm_path::avx2 || path == gemm_path::avx512) && narrow_block_complex_x86<R, N>(k, a, lda, b, ldb, c, ldc, start)) {
          return;
        }
      }
#endif
      std::array<T, R * N> sums {}; // from zero where C holds nothing
      if (start == c_start::kept) {
        NUMERICAL_UNROLL_BLOCK
        for (std::size_t e {0}; e < R * N; ++e) {
          sums[e] = c[((e / N) * ldc) + (e % N)];
        }
      }
      NUMERICAL_SCALAR_DEPTH
      for (std::size_t p {0}; p < k; ++p) {
        NUMERICAL_UNROLL_BLOCK
        for (std::size_t r {0}; r < R; ++r) {
          const T ap {a[(r * lda) + p]};
          NUMERICAL_UNROLL_BLOCK
          for (std::size_t j {0}; j < N; ++j) {
            sums[(r * N) + j] = rounded_term(rounding_is<Mode> {}, sums[(r * N) + j], ap, b[(p * ldb) + j]);
          }
        }
      }
      NUMERICAL_UNROLL_BLOCK
      for (std::size_t e {0}; e < R * N; ++e) {
        c[((e / N) * ldc) + (e % N)] = sums[e];
      }
    }
  }

  //! \brief `C += A·B` for \p R whole rows of C of \p n columns (`C = A·B` as \p start says): blocks of
  //!        \ref narrow_columns, the last narrower.
  template <std::size_t R, term_rounding Mode, typename T>
  void narrow_rows(std::size_t n,
                   std::size_t k,
                   const T*    a,
                   std::size_t lda,
                   const T*    b,
                   std::size_t ldb,
                   T*          c,
                   std::size_t ldc,
                   c_start     start) noexcept
  {
    static_assert(narrow_columns == 8, "the switch below names each narrower last block");
    std::size_t j {0};
    for (; j + narrow_columns <= n; j += narrow_columns) {
      narrow_block<R, narrow_columns, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start);
    }
    switch (n - j) {
      case 1: narrow_block<R, 1, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 2: narrow_block<R, 2, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 3: narrow_block<R, 3, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 4: narrow_block<R, 4, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 5: narrow_block<R, 5, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 6: narrow_block<R, 6, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      case 7: narrow_block<R, 7, Mode>(k, a, lda, b + j, ldb, c + j, ldc, start); break;
      default: break; // a whole number of blocks
    }
  }

  //! \brief Zeroes rows \p first to \p last (excluded) of C, columns \p from to \p to (excluded), its rows \p ldc apart.
  template <typename T>
  void zero_block(T*          c,
                  std::size_t ldc,
                  std::size_t first,
                  std::size_t last,
                  std::size_t from,
                  std::size_t to) noexcept
  {
    if (to - from == ldc) { // whole rows: one run
      std::fill(c + (first * ldc), c + (last * ldc), T {});
      return;
    }
    for (std::size_t i {first}; i < last; ++i) {
      std::fill(c + (i * ldc) + from, c + (i * ldc) + to, T {});
    }
  }

  //! \brief Zeroes C's `m × n` elements, its rows \p ldc apart: on the threads where they lie together and are many
  //!        (\ref parallel_zero), a fresh C's pages then faulted in by several.
  template <typename T>
  void zero_c(T*          c,
              std::size_t ldc,
              std::size_t m,
              std::size_t n)
  {
    if (ldc == n) {
      parallel_zero(c, m * n);
      return;
    }
    zero_block(c, ldc, 0, m, 0, n);
  }

  //! \brief The rows of a column \ref gemm_rows_rounded scales by a number on one thread at a time.
  inline constexpr std::size_t rank_one_block {256};

  //! \brief The most columns of a product of depth 1 that \ref gemm_rows_rounded takes by blocks of rows on the x86-64
  //!        units: past them a row's vectors (plain_row_x86) are the faster (one AVX2 core, 1000 × 64: 21 against 36 µs).
  inline constexpr std::size_t rank_one_columns_x86 {16};

#ifdef NUMERICAL_X86_COMPILED
  /*!
   * \brief Rows `first…end-1` of a product of depth 1, `C[i][j] = fma(A[i], B[j], C[i][j])` (from zero where \p start
   *        says), built for AVX2 with FMA: \ref plain_row_x86's term for each element (its vectors' lanes are these
   *        instructions), the rows in one call where each took its own and cleared the registers' upper halves.
   */
  template <typename T>
  NUMERICAL_TARGET("avx2,fma") void rank_one_rows_x86(std::size_t first,
                                                      std::size_t end,
                                                      std::size_t n,
                                                      const T*    a,
                                                      std::size_t lda,
                                                      const T*    b,
                                                      T*          c,
                                                      std::size_t ldc,
                                                      c_start     start) noexcept
  {
    if (n == 1) { // a column: down the rows, the start chosen once
      const T b0 {b[0]};
      if (start == c_start::zero) {
        for (std::size_t i {first}; i < end; ++i) {
          c[i * ldc] = std::fma(a[i * lda], b0, T {});
        }
      }
      else {
        for (std::size_t i {first}; i < end; ++i) {
          c[i * ldc] = std::fma(a[i * lda], b0, c[i * ldc]);
        }
      }
    }
    else {
      for (std::size_t i {first}; i < end; ++i) {
        const T  ai  {a[i * lda]};
        T* const row {c + (i * ldc)};
        if (start == c_start::zero) {
          for (std::size_t j {0}; j < n; ++j) {
            row[j] = std::fma(ai, b[j], T {});
          }
        }
        else {
          for (std::size_t j {0}; j < n; ++j) {
            row[j] = std::fma(ai, b[j], row[j]);
          }
        }
      }
    }
    _mm256_zeroupper(); // as plain_row_x86: code past the rows may be SSE alone
  }

#endif

  /*!
   * \brief `C += A·B` by the plain i-k-j loop, parallel over the rows of C. Past a depth of 1 (\ref
   *        narrow_least_depth), the rows run \ref narrow_group at a time by blocks (\ref narrow_rows), the last rows
   *        one by one: the same sums, six to ten times as fast from order 4 to 16 (M1 Pro) as the loop of unknown
   *        width, whose sums the compiler cannot keep in registers. A depth of 1 streams as fast through that loop.
   * \param[in]     m,n,k       The shapes: A is `m×k`, B `k×n`, C `m×n`, all row-major.
   * \param[in]     a,lda,b,ldb The operands and the distance between their rows.
   * \param[in,out] c,ldc       The result and the distance between its rows.
   * \param[in]     start       What C holds (\ref c_start): by blocks, their sums from zero; one by one, each row
   *                             zeroed by the thread that computes it.
   * Each term rounded as \p Mode says (\ref term_rounding).
   */
  template <term_rounding Mode, typename T>
  void gemm_rows_rounded(std::size_t m,
                         std::size_t n,
                         std::size_t k,
                         const T*    a,
                         std::size_t lda,
                         const T*    b,
                         std::size_t ldb,
                         T*          c,
                         std::size_t ldc,
                         c_start     start = c_start::kept)
  {
    if (k >= (n <= narrow_columns ? std::size_t {2} : narrow_least_depth)) {
      parallel_for((m + narrow_group - 1) / narrow_group, narrow_group * k * n / gemm_rows_weight, [&](std::size_t g) {
                     const std::size_t first {g * narrow_group};
                     if (first + narrow_group <= m) {
                       narrow_rows<narrow_group, Mode>(n, k, a + (first * lda), lda, b, ldb, c + (first * ldc), ldc, start);
                       return;
                     }
                     for (std::size_t i {first}; i < m; ++i) {
                       narrow_rows<1, Mode>(n, k, a + (i * lda), lda, b, ldb, c + (i * ldc), ldc, start);
                     }
                   });
      return;
    }
#ifdef NUMERICAL_X86_COMPILED
    if constexpr (Mode == term_rounding::x86_fused) {
      if (k == 1 && n <= rank_one_columns_x86) { // depth 1, by blocks of rows: each element plain_row_x86's term, where
        // each row was a call of its own (one AVX2 core, 10000 rows: one column 77 → 7 µs, four 86 → 28, sixteen 108 → 91)
        parallel_for((m + rank_one_block - 1) / rank_one_block, rank_one_block * n / vector_speedup, [&](std::size_t g) {
                       rank_one_rows_x86(g * rank_one_block, std::min(m, (g + 1) * rank_one_block), n, a, lda, b, c, ldc, start);
                     });
        return;
      }
    }
#endif
    if constexpr (Mode != term_rounding::x86_fused) {
      if (k == 1 && n == 1) { // a column times a number: each element its one term as below, by blocks of rows, where
        // the loop of unknown width took each row apart (M1 Pro, 10000 rows: 35 → 2.8 µs)
        parallel_for((m + rank_one_block - 1) / rank_one_block, rank_one_block / vector_speedup, [&](std::size_t g) {
                       const std::size_t end {std::min(m, (g + 1) * rank_one_block)};
                       const T           b0  {b[0]};
                       for (std::size_t i {g * rank_one_block}; i < end; ++i) {
                         c[i * ldc] = rounded_term(rounding_is<Mode> {}, start == c_start::zero ? T {} : c[i * ldc], a[i * lda], b0);
                       }
                     });
        return;
      }
    }
    parallel_for(m, k * n / vector_speedup, [&](std::size_t i) {
#ifdef NUMERICAL_X86_COMPILED
                   if constexpr (Mode == term_rounding::x86_fused) {
                     plain_row_x86(n, k, a + (i * lda), b, ldb, c + (i * ldc), start); // C zeroed in its sums
                   }
                   else
#endif
                   {
                     if (start == c_start::zero) {
                       zero_block(c, ldc, i, i + 1, 0, n);
                     }
                     for (std::size_t p {0}; p < k; ++p) {
                       const T aip {a[(i * lda) + p]};
                       for (std::size_t j {0}; j < n; ++j) {
                         c[(i * ldc) + j] = rounded_term(rounding_is<Mode> {}, c[(i * ldc) + j], aip, b[(p * ldb) + j]);
                       }
                     }
                   }
                 });
  }

  /*!
   * \brief Whether \ref gemm_rows rounds each term `c + a·b` as one fused multiply-add on the path in use, as its choice
   *        of \ref term_rounding below makes it (the x86-64 AVX paths' `double` and `float`, arm64's fused paths' floating
   *        types): the first term of a product that sums nothing (`0 + a·b`) rounded as gemm_rows rounds it elsewhere.
   */
  template <std::floating_point T>
  [[nodiscard]] bool rows_terms_fuse() noexcept
  {
#ifdef NUMERICAL_X86_COMPILED
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
      const gemm_path path {gemm_path_current()};
      if (path == gemm_path::avx512 || path == gemm_path::avx2) {
        return true;
      }
    }
#endif
    return rows_fuse();
  }

  //! \brief How a complex product rounds a term that sums nothing (`0 + a·b`) on the path in use, as
  //!        `gemm_large_complex` runs it.
  enum class complex_term : std::uint8_t
  {
    compiler, //!< The vector tile's and the plain loop's: `0 + a·b` as the compiler rounds it (\ref rounded_apart_add).
    tiles,    //!< The x86-64 complex tiles': each part's product from zero, `re·re − im·im` and `re·im + im·re`, then added to 0.
    split,    //!< arm64's real kernel's (`gemm_split`): `Re a·Re b` from zero, `−Im a·Im b` fused into it; `Re a·Im b`, `Im a·Re b`.
  };

  //! \brief The \ref complex_term of the path in use.
  [[nodiscard]] inline complex_term complex_terms() noexcept
  {
    if (gemm_path_current() == gemm_path::portable) {
      return complex_term::compiler;
    }
#ifdef NUMERICAL_X86_COMPILED
    return complex_term::tiles; // the AVX2 and AVX-512 paths, both on a complex tile
#else
    return complex_term::split;
#endif
  }

  /*!
   * \brief `C += A·B` by the plain i-k-j loop (\ref gemm_rows_rounded), each element rounded as the tile of the path
   *        in use rounds it, so that it is the same whatever the shape of the product it falls in: a caller that splits
   *        its columns by the threads (an LU inverse) then has the same bits on any number of them.
   */
  template <typename T>
  void gemm_rows(std::size_t m,
                 std::size_t n,
                 std::size_t k,
                 const T*    a,
                 std::size_t lda,
                 const T*    b,
                 std::size_t ldb,
                 T*          c,
                 std::size_t ldc,
                 c_start     start = c_start::kept)
  {
#ifdef NUMERICAL_X86_COMPILED
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
      const gemm_path path {gemm_path_current()};
      if (path == gemm_path::avx512 || path == gemm_path::avx2) {
        gemm_rows_rounded<term_rounding::x86_fused>(m, n, k, a, lda, b, ldb, c, ldc, start);
        return;
      }
    }
#endif
    if constexpr (std::is_floating_point_v<T>) {
      if (rows_fuse()) {
        gemm_rows_rounded<term_rounding::fused>(m, n, k, a, lda, b, ldb, c, ldc, start);
        return;
      }
    }
    gemm_rows_rounded<term_rounding::compiler>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  //! \brief The cache line a packed operand starts.
  inline constexpr std::size_t packed_line {64};

  //! \brief The first element of \p at's run that starts a cache line (or \p at's nearest element towards one, for
  //!        an element whose size does not divide the allocator's alignment).
  template <typename T>
  [[nodiscard]] T* line_aligned(T* at) noexcept
  {
    const std::size_t miss {static_cast<std::size_t>(std::bit_cast<std::uintptr_t>(at) % packed_line)};
    return at + (((packed_line - miss) % packed_line) / sizeof(T));
  }

  /*!
   * \brief The storage of a product's packed operands, kept by the calling thread from one product to the next.
   *
   * A fresh allocation of megabytes is mapped anew and faulted in page by page on every product (at order 512 on
   * twenty x86-64 threads, a product took 3.6 times as long). Each operand starts a cache line, so a vector load
   * of a packed row never straddles two (one in two did, which cost an AVX-512 product a fifth of its speed).
   * The storage leaves the thread's keeping while a product uses it: a product nested in another on the same
   * thread (a scalar whose arithmetic multiplies matrices) finds none kept and takes its own. Storage past
   * \ref kept_limit is released, so one huge product holds no memory afterwards.
   */
  template <typename T>
  class packing_storage
  {
  public:

    //! \brief The most elements a thread keeps between products (32 MiB).
    static constexpr std::size_t kept_limit {(std::size_t {32} << 20U) / sizeof(T)};

    //! \brief Room for \p a_count packed elements of A and \p b_count of B.
    packing_storage(std::size_t a_count,
                    std::size_t b_count)
      : storage_ {grown(std::exchange(kept(), buffer<T> {}), a_count + padding + b_count + padding)},
        a_ {aligned(storage_.data())},
        b_ {aligned(storage_.data() + a_count + padding)}
    {}

    packing_storage(const packing_storage&)            = delete;
    packing_storage& operator=(const packing_storage&) = delete;
    packing_storage(packing_storage&&)                 = delete;
    packing_storage& operator=(packing_storage&&)      = delete;

    ~packing_storage()
    {
      kept() = storage_.size() <= kept_limit ? std::move(storage_) : buffer<T> {};
    }

    //! \brief A's packed elements.
    [[nodiscard]] T* a() const noexcept
    {
      return a_;
    }

    //! \brief B's packed elements.
    [[nodiscard]] T* b() const noexcept
    {
      return b_;
    }

    //! \brief The storage this thread keeps between products.
    [[nodiscard]] static buffer<T>& kept() noexcept
    {
      thread_local buffer<T>                   storage;
      [[maybe_unused]] thread_local const bool registered {on_release([] { storage = buffer<T> {}; })};
      return storage;
    }

  private:

    static constexpr std::size_t padding {(packed_line / sizeof(T)) + 1}; //!< Elements enough to reach a line.

    //! \brief \p storage with at least \p count elements (it only grows, so a reuse writes nothing).
    [[nodiscard]] static buffer<T> grown(buffer<T>      storage,
                                         std::size_t    count)
    {
      storage.resize(std::max(storage.size(), count), T {});
      return storage;
    }

    //! \brief \ref line_aligned.
    [[nodiscard]] static T* aligned(T* at) noexcept
    {
      return line_aligned(at);
    }

    buffer<T>      storage_;
    T*             a_;
    T*             b_;
  };

  //! \brief Whether the product's threads pay: below \p Kernel's `serial_below` multiply-adds, the product runs on the
  //!        caller alone.
  template <typename Kernel>
  [[nodiscard]] constexpr bool gemm_shares(std::size_t m,
                                           std::size_t n,
                                           std::size_t k) noexcept
  {
    return m * n * k >= Kernel::serial_below;
  }

  //! \brief Whether \p Kernel has the C tile of the next row of tiles prefetched while a tile computes
  //!        (\c Kernel::prefetch_rows): the tiles within a row walk one page's lines, which the processor's own
  //!        prefetch follows, while the next row lands on other pages.
  template <typename Kernel>
  inline constexpr bool prefetches_next_row_of_c {requires(const double* c, std::size_t ldc) {
                                                    Kernel::prefetch_rows(c, ldc);
                                                  }};

  //! \brief Nothing, for a tile that prefetches no C (\ref prefetches_next_row_of_c).
  template <typename Kernel,
            typename T>
  void prefetch_next_row(const T* /*c*/,
                         std::size_t /*ldc*/) noexcept
  {
  }

  //! \brief The C tile at \p c prefetched by \p Kernel's \c prefetch_rows.
  template <typename Kernel,
            typename T>
  requires prefetches_next_row_of_c<Kernel>
  void prefetch_next_row(const T*    c,
                         std::size_t ldc) noexcept
  {
    Kernel::prefetch_rows(c, ldc);
  }

  //! \brief Whether \p Kernel's tiles write C as it holds nothing, their sums from zero (\c Kernel::tile's `fresh`):
  //!        C then not zeroed first.
  template <typename Kernel,
            typename T>
  inline constexpr bool writes_fresh {requires(const T * x, T * y, std::size_t z) {
                                        Kernel::tile(z, x, x, z, y, z, z, z, true);
                                      }};

  //! \brief Whether \p Kernel reads A where it lies (\c Kernel::tile_a_in_place).
  template <typename Kernel,
            typename T>
  inline constexpr bool reads_a_in_place {requires(const T * x, T * y, std::size_t z) {
                                            Kernel::tile_a_in_place(z, x, z, z, x, z, y, z, z, z);
                                          }};

  //! \brief Whether \p Kernel reads B's last partial sliver in place (\c Kernel::partial_b_in_place): a tile that stores
  //!        only its columns inside C, its loads past them landing in accumulators it never stores (the AMX's).
  template <typename Kernel>
  inline constexpr bool reads_partial_b_in_place {requires { requires Kernel::partial_b_in_place; }};

  //! \brief Whether \ref gemm_packed packs A for \p Kernel: unless given packed (\p a_packed).
  template <typename Kernel,
            typename T>
  requires (!reads_a_in_place<Kernel, T>)
  [[nodiscard]] constexpr bool packs_a(const T* a_packed,
                                       std::size_t /*n*/) noexcept
  {
    return a_packed == nullptr;
  }

  //! \brief \ref packs_a for a kernel that reads A in place: nor where B is one sliver of columns (\p n), which reads
  //!        each element of A once.
  template <typename Kernel,
            typename T>
  requires reads_a_in_place<Kernel, T>
  [[nodiscard]] constexpr bool packs_a(const T*    a_packed,
                                       std::size_t n) noexcept
  {
    return a_packed == nullptr && n > Kernel::nr;
  }

  //! \brief Whether \p Kernel's tiles of a panel write C fresh: where they write it so (\ref writes_fresh), when C holds
  //!        nothing yet (\p empty).
  template <typename Kernel,
            typename T>
  requires writes_fresh<Kernel, T>
  [[nodiscard]] constexpr bool fresh_c(bool empty) noexcept
  {
    return empty;
  }

  //! \brief \ref fresh_c for tiles that add to C: never.
  template <typename Kernel,
            typename T>
  requires (!writes_fresh<Kernel, T>)
  [[nodiscard]] constexpr bool fresh_c(bool /*empty*/) noexcept
  {
    return false;
  }

  /*!
   * \brief C zeroed for \p Kernel's tiles to add to where it holds nothing (\p empty), columns \p jc to `jc + nc` of its
   *        \p m rows: here, at once, unless the tasks on threads zero it (\p parallel), each its block.
   *        \return Whether the tasks zero it.
   */
  template <typename Kernel,
            typename T>
  requires (!writes_fresh<Kernel, T>)
  bool zero_c_first(T*          c,
                    std::size_t ldc,
                    std::size_t m,
                    std::size_t jc,
                    std::size_t nc,
                    bool        empty,
                    bool        parallel)
  {
    const bool tasks {empty && parallel};
    if (empty && !tasks) {
      zero_block(c, ldc, 0, m, jc, jc + nc);
    }
    return tasks;
  }

  //! \brief \ref zero_c_first for tiles that write C fresh: nothing zeroed.
  template <typename Kernel,
            typename T>
  requires writes_fresh<Kernel, T>
  constexpr bool zero_c_first(T* /*c*/,
                              std::size_t /*ldc*/,
                              std::size_t /*m*/,
                              std::size_t /*jc*/,
                              std::size_t /*nc*/,
                              bool /*empty*/,
                              bool /*parallel*/) noexcept
  {
    return false;
  }

  //! \brief A task's block of C, rows \p first to \p last and columns \p from to \p to, zeroed where the tasks zero C
  //!        (\p tasks, \ref zero_c_first).
  template <typename Kernel,
            typename T>
  requires (!writes_fresh<Kernel, T>)
  void zero_task_block(bool        tasks,
                       T*          c,
                       std::size_t ldc,
                       std::size_t first,
                       std::size_t last,
                       std::size_t from,
                       std::size_t to)
  {
    if (tasks) {
      zero_block(c, ldc, first, last, from, to);
    }
  }

  //! \brief \ref zero_task_block for tiles that write C fresh: nothing zeroed.
  template <typename Kernel,
            typename T>
  requires writes_fresh<Kernel, T>
  constexpr void zero_task_block(bool /*tasks*/,
                                 T* /*c*/,
                                 std::size_t /*ldc*/,
                                 std::size_t /*first*/,
                                 std::size_t /*last*/,
                                 std::size_t /*from*/,
                                 std::size_t /*to*/) noexcept
  {
  }

  //! \brief \p Kernel's tile in \ref gemm_packed, told whether C holds nothing yet (\p fresh) where it writes C fresh.
  template <typename Kernel,
            typename T>
  requires writes_fresh<Kernel, T>
  void packed_tile(std::size_t kc,
                   const T*    ap,
                   const T*    bp,
                   std::size_t ldb,
                   T*          c,
                   std::size_t ldc,
                   std::size_t rows,
                   std::size_t cols,
                   bool        fresh)
  {
    Kernel::tile(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
  }

  //! \brief \ref packed_tile for tiles that add to C, zeroed for them where it held nothing (\ref zero_c_first).
  template <typename Kernel,
            typename T>
  requires (!writes_fresh<Kernel, T>)
  void packed_tile(std::size_t kc,
                   const T*    ap,
                   const T*    bp,
                   std::size_t ldb,
                   T*          c,
                   std::size_t ldc,
                   std::size_t rows,
                   std::size_t cols,
                   bool /*fresh*/)
  {
    Kernel::tile(kc, ap, bp, ldb, c, ldc, rows, cols);
  }

  //! \brief The most rows of a task of \p Kernel over a panel of depth \p kc: its block of rows.
  template <typename Kernel>
  [[nodiscard]] constexpr std::size_t task_rows_cap(std::size_t /*kc*/) noexcept
  {
    return Kernel::block_rows;
  }

  //! \brief \ref task_rows_cap for a tile whose task rows depend on the panel's depth (\c Kernel::task_rows_for).
  template <typename Kernel>
  requires requires(std::size_t kc)
  {
    Kernel::task_rows_for(kc);
  }

  [[nodiscard]] constexpr std::size_t task_rows_cap(std::size_t kc) noexcept
  {
    return Kernel::task_rows_for(kc);
  }

  /*!
   * \brief The packed product with the tile \p Kernel computes: for each block of B's columns and each panel of
   *        the depth, both operands are packed (in parallel, by the blocks the product takes), then tasks of
   *        \ref gemm_mc rows by \ref gemm_slivers_per_task slivers of columns run in parallel, each writing a
   *        disjoint block of C, one tile at a time. Given \p a_packed (A as \ref pack_left packs it for \p Kernel, a
   *        depth of one panel), A is read from there and only B is packed: the same tiles, the same bits. \p B is
   *        B's layout (\ref b_rows, \ref b_transposed), \p A A's (\ref a_rows, \ref a_transposed): the packing alone
   *        differs, so the bits do not. \p start says what C holds (\ref c_start), \p k then not zero.
   */
  template <typename Kernel,
            typename T,
            typename B = b_rows,
            typename A = a_rows>
  void gemm_packed(std::size_t m,
                   std::size_t n,
                   std::size_t k,
                   const T*    a,
                   std::size_t lda,
                   const T*    b,
                   std::size_t ldb,
                   T*          c,
                   std::size_t ldc,
                   const T*    a_packed = nullptr,
                   c_start     start    = c_start::kept)
  {
    constexpr std::size_t    mr     {Kernel::mr};
    constexpr std::size_t    nr     {Kernel::nr};
    constexpr std::size_t    nc_max {nr * 128};
    // A read where it lies by a product of one sliver of columns, which reads each of its elements once: packing it
    // cost more than the tiles (430 × 607 by 607 × 6 complex128, half the time).
    const bool               a_own      {packs_a<Kernel, T>(a_packed, n)}; // A packed here
#ifdef NUMERICAL_X86_COMPILED                                              // the complex tiles, the only ones that read A in place
    const bool               a_in_place {a_packed == nullptr && !a_own};
#endif
    const std::size_t        a_rows     {((m + mr) - 1) / mr * mr};
    const std::size_t        b_cols     {((std::min(nc_max, n) + nr) - 1) / nr * nr};
    const packing_storage<T> packed     {a_own ? a_rows * std::min(Kernel::depth, k) : 0, b_cols * std::min(Kernel::depth, k)};
    const std::size_t        a_blocks   {a_own ? ((m + Kernel::block_rows) - 1) / Kernel::block_rows : 0};
    const T* const           a_tiles    {a_packed != nullptr ? a_packed : packed.a()};
    const std::size_t        shared     {gemm_shares<Kernel>(m, n, k) ? 1U : 0U}; // a weight of zero starts no thread
    // B's whole slivers unpacked: rows close enough, or few enough rows of A whatever B's stride
    // (Kernel::b_in_place_rows), where the kernel reads B in place at all.
    const bool               in_place {B::template in_place<Kernel>(ldb) || (m <= Kernel::b_in_place_rows && B::template in_place<Kernel>(1))};
    // B's last partial sliver in place too, where the kernel reads it so (\ref reads_partial_b_in_place): a row's load
    // of \p nr elements runs past the sliver's last column into B's next row (its rows \p nr apart at least), inside
    // B, but from B's last row, which alone is packed. Packing the sliver whole took most of a thin product on the AMX
    // (one M1 Pro core, 21 × 639 by 639 × 104 floats: 12.3 µs, 5.8 for 96 columns).
    const bool               partial_in_place {in_place && reads_partial_b_in_place<Kernel> && ldb >= nr};
    for (std::size_t jc {0}; jc < n; jc += nc_max) {
      const std::size_t nc      {std::min(nc_max, n - jc)};
      const std::size_t slivers {((nc + nr) - 1) / nr};
      for (std::size_t pc {0}; pc < k; pc += Kernel::depth) {
        const std::size_t kc         {std::min(Kernel::depth, k - pc)};
        const std::size_t groups     {((slivers + gemm_slivers_per_task) - 1) / gemm_slivers_per_task};
        // A task covers task_rows rows: a whole block, or fewer whole tiles when blocks would leave a thread fewer
        // than tasks_per_thread tasks (order 256 on twenty x86-64 threads: twelve tasks took 116 µs, 44 took 104).
        const std::size_t tiles      {((m + mr) - 1) / mr};
        const std::size_t row_tasks  {(((tasks_per_thread * max_threads()) + groups) - 1) / groups};
        const std::size_t task_rows  {std::clamp(((tiles + row_tasks) - 1) / row_tasks, std::size_t {1}, task_rows_cap<Kernel>(kc) / mr) * mr};
        const std::size_t task_count {((m + task_rows) - 1) / task_rows};
        const std::size_t task_work  {shared * task_rows * gemm_slivers_per_task * nr * kc / Kernel::speedup};
        // C holding nothing: zeroed by the tasks on threads, each its block before its first panel; else here, at
        // once and before the packing, which its lines would then evict (one AVX-512 thread, order 256: 434 → 428 µs).
        // A tile written fresh by the first panel needs C zeroed by no one: one pass over C fewer, and none read.
        const bool        empty      {start == c_start::zero && pc == 0}; // C holds nothing before this panel's tiles
        const bool        fresh      {fresh_c<Kernel, T>(empty)};         // the tiles that write C fresh (x86-64's, the AMX's)
        const bool        zero_tasks {zero_c_first<Kernel>(c, ldc, m, jc, nc, empty, parallel_threads(task_count * groups, task_work) > 1)};
        // One pass packs both: B's groups of slivers first, then A's row blocks.
        // The packing weighed as the tile's work is (\p Kernel's speedup): a small product then packs in parallel too
        // (eight AVX2 cores: order 128 40 → 30 µs, 192 92 → 62).
        parallel_for(groups + a_blocks, shared * Kernel::block_rows * kc * gemm_kernel_speedup / Kernel::speedup, [&](std::size_t piece) {
                       if (piece < groups) {
                         const std::size_t jr    {piece * gemm_slivers_per_task * nr};
                         const std::size_t width {std::min(gemm_slivers_per_task * nr, nc - jr)};
                         const std::size_t whole {in_place ? width - (width % nr) : 0}; // read in place
                         if (whole < width && !partial_in_place) { // a partial sliver is packed even so: its outside zero
                           B::template pack<nr>(b, ldb, pc, jc + jr + whole, kc, width - whole, packed.b() + ((jr + whole) * kc));
                         }
                         else if (whole < width && pc + kc == k) { // B's last row alone
                           B::template pack<nr>(b, ldb, k - 1, jc + jr + whole, 1, width - whole, packed.b() + ((jr + whole) * kc));
                         }
                       }
                       else {
                         const std::size_t ic {(piece - groups) * Kernel::block_rows};
                         A::template pack<Kernel>(a, lda, ic, pc, std::min(Kernel::block_rows, m - ic), kc, packed.a() + (ic * kc));
                       }
                     });
        parallel_for(task_count * groups, task_work, [&](std::size_t task) {
                       const std::size_t                   ic     {(task / groups) * task_rows};
                       const std::size_t                   first  {(task % groups) * gemm_slivers_per_task};
                       const std::size_t                   last   {std::min(first + gemm_slivers_per_task, slivers)};
                       const std::size_t                   ic_end {std::min(ic + task_rows, m)};
                       zero_task_block<Kernel>(zero_tasks, c, ldc, ic, ic_end, jc + (first * nr), jc + std::min(last * nr, nc));
                       [[maybe_unused]] const typename Kernel::session on {};
                       // A sliver (the operand each step broadcasts) stays in the L1 cache across the task's B slivers,
                       // which stream from the L2, as BLIS orders its loops: B sliver outer, its 32 KiB filled the L1
                       // (a product of order 2048 on one AVX-512 core: 72 GFLOP/s, 77 in this order; AVX2 and AMX gain too).
                       for (std::size_t ir {ic}; ir < ic_end; ir += mr) {
                         for (std::size_t s {first}; s < last; ++s) {
                           const std::size_t jr {s * nr};
                           const bool direct {in_place && jr + nr <= nc};
                           if (ir + mr < ic_end) { // the next row's tile of C, while this one computes
                             prefetch_next_row<Kernel>(c + ((ir + mr) * ldc) + jc + jr, ldc);
                           }
                           if constexpr (reads_partial_b_in_place<Kernel>) {
                             if (partial_in_place && !direct) { // B's last row, if in this panel, after the others
                               const std::size_t ahead {pc + kc == k ? kc - 1 : kc};
                               T* const          tile  {c + (ir * ldc) + jc + jr};
                               packed_tile<Kernel>(ahead, a_tiles + (ir * kc), b + (pc * ldb) + jc + jr, ldb, tile, ldc, std::min(mr, m - ir),
                                                   nc - jr, fresh);
                               if (ahead < kc) { // its accumulators stored and loaded again: each sum goes on from its value
                                 Kernel::tile(1, a_tiles + (ir * kc) + (ahead * mr), packed.b() + (jr * kc), nr, tile, ldc,
                                              std::min(mr, m - ir), nc - jr);
                               }
                               continue;
                             }
                           }
                           const T* const    b_tile {direct ? b + (pc * ldb) + jc + jr : packed.b() + (jr * kc)};
                           const std::size_t b_ld {direct ? ldb : nr};
#ifdef NUMERICAL_X86_COMPILED
                           if constexpr (reads_a_in_place<Kernel, T>) {
                             if (a_in_place) {
                               Kernel::tile_a_in_place(kc, A::element(a, lda, ir, pc), A::step(lda), A::across(lda), b_tile, b_ld,
                                                       c + (ir * ldc) + jc + jr, ldc, std::min(mr, m - ir), std::min(nr, nc - jr), fresh);
                               continue;
                             }
                           }
#endif
                           packed_tile<Kernel>(kc, a_tiles + (ir * kc), b_tile, b_ld, c + (ir * ldc) + jc + jr, ldc, std::min(mr, m - ir),
                                               std::min(nr, nc - jr), fresh);
                         }
                       }
                     });
      }
    }
  }

  /*!
   * \brief \ref gemm_packed restricted to a triangle of the square `C = A·B` (`n × n`): its lower one (`j ≤ i`) where
   *        \p lower, else its upper one (`j ≥ i`); the other is neither written nor depended on. The same packing (A's
   *        row blocks with no tile in the triangle left out) and the same tiles, so each element's sum is the
   *        product's; a tile across the diagonal runs on a copy of its block of C, the triangle's part copied back.
   *        A `syrk` takes the triangle in one pass, its operands packed once a panel, where products by halves packed
   *        them again for every block.
   */
  template <typename Kernel,
            typename T,
            typename B = b_rows,
            typename A = a_rows>
  void gemm_packed_triangle(std::size_t n,
                            std::size_t k,
                            const T*    a,
                            std::size_t lda,
                            const T*    b,
                            std::size_t ldb,
                            T*          c,
                            std::size_t ldc,
                            bool        lower)
  {
    constexpr std::size_t    mr       {Kernel::mr};
    constexpr std::size_t    nr       {Kernel::nr};
    constexpr std::size_t    nc_max   {nr * 128};
    const std::size_t        a_rows   {((n + mr) - 1) / mr * mr};
    const std::size_t        b_cols   {((std::min(nc_max, n) + nr) - 1) / nr * nr};
    const packing_storage<T> packed   {a_rows * std::min(Kernel::depth, k), b_cols * std::min(Kernel::depth, k)};
    const std::size_t        a_blocks {((n + Kernel::block_rows) - 1) / Kernel::block_rows};
    const std::size_t        shared   {gemm_shares<Kernel>(n, n / 2, k) ? 1U : 0U};
    const bool               in_place {B::template in_place<Kernel>(ldb)};
    // Whether rows [r0, r1) and columns [j0, j1) of C meet the triangle, and whether they lie wholly in it.
    const auto meets  = [lower](std::size_t r0, std::size_t r1, std::size_t j0, std::size_t j1) { return lower ? j0 < r1 : r0 < j1; };
    const auto inside = [lower](std::size_t r0, std::size_t r1, std::size_t j0, std::size_t j1) { return lower ? j1 <= r0 + 1 : r1 <= j0 + 1; };
    for (std::size_t jc {0}; jc < n; jc += nc_max) {
      const std::size_t nc      {std::min(nc_max, n - jc)};
      const std::size_t slivers {((nc + nr) - 1) / nr};
      for (std::size_t pc {0}; pc < k; pc += Kernel::depth) {
        const std::size_t kc     {std::min(Kernel::depth, k - pc)};
        const std::size_t groups {((slivers + gemm_slivers_per_task) - 1) / gemm_slivers_per_task};
        parallel_for(groups + a_blocks, shared * Kernel::block_rows * kc * gemm_kernel_speedup / Kernel::speedup, [&](std::size_t piece) {
                       if (piece < groups) {
                         const std::size_t jr    {piece * gemm_slivers_per_task * nr};
                         const std::size_t width {std::min(gemm_slivers_per_task * nr, nc - jr)};
                         const std::size_t whole {in_place ? width - (width % nr) : 0}; // read in place
                         if (whole < width) { // a partial sliver is packed even so: its outside zero
                           B::template pack<nr>(b, ldb, pc, jc + jr + whole, kc, width - whole, packed.b() + ((jr + whole) * kc));
                         }
                         return;
                       }
                       const std::size_t ic   {(piece - groups) * Kernel::block_rows};
                       const std::size_t rows {std::min(Kernel::block_rows, n - ic)};
                       if (meets(ic, ic + rows, jc, jc + nc)) {
                         A::template pack<Kernel>(a, lda, ic, pc, rows, kc, packed.a() + (ic * kc));
                       }
                     });
        const std::size_t tiles      {((n + mr) - 1) / mr};
        const std::size_t row_tasks  {(((tasks_per_thread * max_threads()) + groups) - 1) / groups};
        const std::size_t task_rows  {std::clamp(((tiles + row_tasks) - 1) / row_tasks, std::size_t {1}, task_rows_cap<Kernel>(kc) / mr) * mr};
        const std::size_t task_count {((n + task_rows) - 1) / task_rows};
        parallel_for(task_count * groups, shared * task_rows * gemm_slivers_per_task * nr * kc / (2 * Kernel::speedup), [&](std::size_t task) {
                       const std::size_t                   ic     {(task / groups) * task_rows};
                       const std::size_t                   first  {(task % groups) * gemm_slivers_per_task};
                       const std::size_t                   last   {std::min(first + gemm_slivers_per_task, slivers)};
                       const std::size_t                   ic_end {std::min(ic + task_rows, n)};
                       [[maybe_unused]] const typename Kernel::session on {};
                       for (std::size_t ir {ic}; ir < ic_end; ir += mr) {
                         const std::size_t rows {std::min(mr, n - ir)};
                         for (std::size_t s {first}; s < last; ++s) {
                           const std::size_t jr   {s * nr};
                           const std::size_t j0   {jc + jr};
                           const std::size_t cols {std::min(nr, nc - jr)};
                           if (!meets(ir, ir + rows, j0, j0 + cols)) {
                             continue;
                           }
                           const bool     direct {in_place && jr + nr <= nc};
                           const T* const bp     {direct ? b + (pc * ldb) + j0 : packed.b() + (jr * kc)};
                           const std::size_t ldbp {direct ? ldb : nr};
                           T* const       block  {c + (ir * ldc) + j0};
                           if (inside(ir, ir + rows, j0, j0 + cols)) {
                             Kernel::tile(kc, packed.a() + (ir * kc), bp, ldbp, block, ldc, rows, cols);
                             continue;
                           }
                           std::array<T, mr * nr> copy {};
                           for (std::size_t i {0}; i < rows; ++i) {
                             std::copy_n(block + (i * ldc), cols, copy.data() + (i * nr));
                           }
                           Kernel::tile(kc, packed.a() + (ir * kc), bp, ldbp, copy.data(), nr, rows, cols);
                           for (std::size_t i {0}; i < rows; ++i) {
                             for (std::size_t j {0}; j < cols; ++j) {
                               if (lower ? j0 + j <= ir + i : j0 + j >= ir + i) {
                                 block[(i * ldc) + j] = copy[(i * nr) + j];
                               }
                             }
                           }
                         }
                       }
                     });
      }
    }
  }

#ifdef NUMERICAL_X86_COMPILED
  //! \brief The AVX-512 tile (\ref avx512_tile_f64): \ref avx512_mr × \ref avx512_nr elements of C in 24 registers.
  struct avx512_tile_kernel
  {
    static constexpr std::size_t mr              {avx512_mr}; //!< The tile's rows.
    static constexpr std::size_t nr              {avx512_nr}; //!< The tile's columns.
    static constexpr std::size_t depth           {gemm_kc};   //!< The panel depth.
    static constexpr std::size_t block_rows      {96};        //!< The rows of one task, a whole number of tiles.
    static constexpr std::size_t b_in_place_rows {mr};        //!< One row of tiles, as the vector tile's.
    //! \brief The weight of its work, a quarter of \ref gemm_kernel_speedup, as AVX2's (ten AVX-512 cores: order 128
    //!        90 → 51 µs, 192 155 → 94, 384 580 → 450, 512 940 → 860; an eighth slowed order 64 15 → 24 µs).
    static constexpr std::size_t speedup      {gemm_kernel_speedup / 4};
    static constexpr std::size_t serial_below {1}; //!< Every product with work shares it (\ref gemm_shares).

    //! \brief Nothing to turn on around a task.
    struct session
    {};

    //! \brief Whether B's rows \p ldb apart are read in place: no farther apart than a packed sliver's (and a B
    //!        that one block of rows of A reads once, wherever its rows are: \ref gemm_packed).
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    //! \brief A's slivers for this tile (\ref gemm_pack_a).
    static void pack_a(const double* a,
                       std::size_t   lda,
                       std::size_t   rows,
                       std::size_t   kc,
                       double*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t   kc,
                     const double* ap,
                     const double* bp,
                     std::size_t   ldb,
                     double*       c,
                     std::size_t   ldc,
                     std::size_t   rows,
                     std::size_t   cols,
                     bool          fresh = false) noexcept
    {
      avx512_tile_f64(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief The AVX2 tile (\ref avx2_tile_f64): \ref avx2_mr × \ref avx2_nr elements of C in 12 registers.
  struct avx2_tile_kernel
  {
    static constexpr std::size_t mr              {avx2_mr}; //!< The tile's rows.
    static constexpr std::size_t nr              {avx2_nr}; //!< The tile's columns.
    static constexpr std::size_t depth           {gemm_kc}; //!< The panel depth.
    static constexpr std::size_t block_rows      {72};      //!< The rows of one task, a whole number of tiles.
    static constexpr std::size_t b_in_place_rows {mr};      //!< One row of tiles, as the vector tile's.

    /*!
     * \brief The most rows of a task over a panel of depth \p kc: up to 128 deep, 36, so that the task's A block
     *        stays in the L1 cache beside its B slivers (six AVX2 cores, 936 × 936 by 64: one core 33 → 41 GFLOP/s,
     *        six 119 → 176); deeper, \ref block_rows, the block in the L2 (by 256, 36 rows fell 244 → 150 on six).
     */
    [[nodiscard]] static constexpr std::size_t task_rows_for(std::size_t kc) noexcept
    {
      return kc <= 128 ? 36 : block_rows;
    }

    /*!
     * \brief Prefetches the tile of C at \p c (\ref mr rows \p ldc apart) into the L1 cache: the next row's, while
     *        this one computes (six AVX2 cores, order 1000: one core 49.2 → 50.0 GFLOP/s, six 228 → 232; 936 × 936
     *        by 32 to 256, 1 to 3 %).
     */
    static void prefetch_rows(const double* c,
                              std::size_t   ldc) noexcept
    {
      for (std::size_t r {0}; r < mr; ++r) {
        _mm_prefetch(reinterpret_cast<const char*>(c + (r * ldc)), _MM_HINT_T0); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the intrinsic takes a byte address
      }
    }

    //! \brief The weight of its work, a quarter of \ref gemm_kernel_speedup: more threads paid on physical cores (eight
    //!        AVX2 cores: order 128 73 → 39 µs, 192 107 → 90; Cholesky of order 1024 20 → 16 ms).
    static constexpr std::size_t speedup      {gemm_kernel_speedup / 4};
    static constexpr std::size_t serial_below {1}; //!< Every product with work shares it (\ref gemm_shares).

    //! \brief Nothing to turn on around a task.
    struct session
    {};

    //! \brief Whether B's rows \p ldb apart are read in place: no farther apart than a packed sliver's (and a B
    //!        that one block of rows of A reads once, wherever its rows are: \ref gemm_packed).
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    //! \brief A's slivers for this tile (\ref gemm_pack_a).
    static void pack_a(const double* a,
                       std::size_t   lda,
                       std::size_t   rows,
                       std::size_t   kc,
                       double*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t   kc,
                     const double* ap,
                     const double* bp,
                     std::size_t   ldb,
                     double*       c,
                     std::size_t   ldc,
                     std::size_t   rows,
                     std::size_t   cols,
                     bool          fresh = false) noexcept
    {
      avx2_tile_f64(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };
  //! \brief \ref avx512_tile_kernel for `float` (\ref avx512_tile_f32).
  struct avx512_tile_kernel_f32
  {
    static constexpr std::size_t mr              {avx512_mr};
    static constexpr std::size_t nr              {avx512_nr_f32};
    static constexpr std::size_t depth           {gemm_kc};
    static constexpr std::size_t block_rows      {96};
    static constexpr std::size_t b_in_place_rows {mr};
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 4};
    static constexpr std::size_t serial_below    {1};

    struct session
    {};

    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    static void pack_a(const float* a,
                       std::size_t  lda,
                       std::size_t  rows,
                       std::size_t  kc,
                       float*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    static void tile(std::size_t  kc,
                     const float* ap,
                     const float* bp,
                     std::size_t  ldb,
                     float*       c,
                     std::size_t  ldc,
                     std::size_t  rows,
                     std::size_t  cols,
                     bool         fresh = false) noexcept
    {
      avx512_tile_f32(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief \ref avx2_tile_kernel for `float` (\ref avx2_tile_f32).
  struct avx2_tile_kernel_f32
  {
    static constexpr std::size_t mr              {avx2_mr};
    static constexpr std::size_t nr              {avx2_nr_f32};
    static constexpr std::size_t depth           {gemm_kc};
    static constexpr std::size_t block_rows      {72};
    static constexpr std::size_t b_in_place_rows {mr};
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 4};
    static constexpr std::size_t serial_below    {1};

    [[nodiscard]] static constexpr std::size_t task_rows_for(std::size_t kc) noexcept
    {
      return kc <= 128 ? 36 : block_rows;
    }

    struct session
    {};

    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    static void pack_a(const float* a,
                       std::size_t  lda,
                       std::size_t  rows,
                       std::size_t  kc,
                       float*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    static void tile(std::size_t  kc,
                     const float* ap,
                     const float* bp,
                     std::size_t  ldb,
                     float*       c,
                     std::size_t  ldc,
                     std::size_t  rows,
                     std::size_t  cols,
                     bool         fresh = false) noexcept
    {
      avx2_tile_f32(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief \ref avx2_tile_kernel, or the `float` one, with each product rounded before its sum (\ref avx2_rounded_tile): the
  //!        vector tile's bits.
  template <typename T>
  struct avx2_rounded_kernel : std::conditional_t<std::is_same_v<T, double>, avx2_tile_kernel, avx2_tile_kernel_f32>
  {
    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t kc,
                     const T*    ap,
                     const T*    bp,
                     std::size_t ldb,
                     T*          c,
                     std::size_t ldc,
                     std::size_t rows,
                     std::size_t cols,
                     bool        fresh = false) noexcept
    {
      avx2_rounded_tile(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief Whether \ref avx2_rounded_kernel takes the vector tile's place: in the reproducible mode, on AVX2.
  [[nodiscard]] inline bool rounds_on_avx2() noexcept
  {
    return reproducible() && cpu_features().avx2_fma;
  }

  //! \brief The AVX-512 complex tile (\ref avx512_full_tile_c64).
  struct avx512_complex_tile_kernel
  {
    static constexpr std::size_t mr              {avx512_complex_mr};        //!< The tile's rows.
    static constexpr std::size_t nr              {avx512_complex_nr};        //!< The tile's columns.
    static constexpr std::size_t depth           {gemm_kc / 2};              //!< The panel depth: an element is two `double`.
    static constexpr std::size_t block_rows      {96};                       //!< The rows of one task, a whole number of tiles.
    static constexpr std::size_t b_in_place_rows {mr};                       //!< One row of tiles, as the vector tile's.
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 16}; //!< A complex multiply-add is four real ones.
    //! Below 70³ multiply-adds, on the caller alone: the threads cost more than they share there, a product taking
    //! some 25 µs on one thread where they first pay (ten AVX-512 cores, order 48 12.1 µs on one thread, 19.5 on
    //! two; 64 27.6 and 26.6 on all; 72 36.7 and 32.4).
    static constexpr std::size_t serial_below    {std::size_t {343000}};

    //! \brief Nothing to turn on around a task.
    struct session
    {};

    //! \brief Whether B's rows \p ldb apart are read in place: no farther apart than a packed sliver's (and a B
    //!        that one block of rows of A reads once, wherever its rows are: \ref gemm_packed).
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    //! \brief A's slivers for this tile (\ref gemm_pack_a).
    static void pack_a(const std::complex<double>* a,
                       std::size_t                 lda,
                       std::size_t                 rows,
                       std::size_t                 kc,
                       std::complex<double>*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t                 kc,
                     const std::complex<double>* ap,
                     const std::complex<double>* bp,
                     std::size_t                 ldb,
                     std::complex<double>*       c,
                     std::size_t                 ldc,
                     std::size_t                 rows,
                     std::size_t                 cols,
                     bool                        fresh = false) noexcept
    {
      avx512_tile_c64(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }

    //! \brief \ref tile with A read where it lies (\ref gemm_packed for a product of one sliver of columns): element
    //!        `(i, p)` of the tile's rows at `a[(p · a_step) + (i · a_row)]`.
    static void tile_a_in_place(std::size_t                 kc,
                                const std::complex<double>* a,
                                std::size_t                 a_step,
                                std::size_t                 a_row,
                                const std::complex<double>* bp,
                                std::size_t                 ldb,
                                std::complex<double>      * c,
                                std::size_t                 ldc,
                                std::size_t                 rows,
                                std::size_t                 cols,
                                bool                        fresh = false) noexcept
    {
      avx512_tile_c64_a_in_place(kc, a, a_step, a_row, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief The AVX2 complex tile (\ref avx2_full_tile_c64).
  struct avx2_complex_tile_kernel
  {
    static constexpr std::size_t mr              {avx2_complex_mr};          //!< The tile's rows.
    static constexpr std::size_t nr              {avx2_complex_nr};          //!< The tile's columns.
    static constexpr std::size_t depth           {gemm_kc / 2};              //!< The panel depth: an element is two `double`.
    static constexpr std::size_t block_rows      {72};                       //!< The rows of one task, a whole number of tiles.
    static constexpr std::size_t b_in_place_rows {mr};                       //!< One row of tiles, as the vector tile's.
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 16}; //!< A complex multiply-add is four real ones.
    //! Below 52³ multiply-adds, on the caller alone, for the reason \ref avx512_complex_tile_kernel's bound gives
    //! (six AVX2 cores, order 48 18.6 µs on one thread, 21.9 on all; 56 30.1 and 20.8).
    static constexpr std::size_t serial_below    {std::size_t {140608}};

    //! \brief Nothing to turn on around a task.
    struct session
    {};

    //! \brief Whether B's rows \p ldb apart are read in place: no farther apart than a packed sliver's (and a B
    //!        that one block of rows of A reads once, wherever its rows are: \ref gemm_packed).
    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    //! \brief A's slivers for this tile (\ref gemm_pack_a).
    static void pack_a(const std::complex<double>* a,
                       std::size_t                 lda,
                       std::size_t                 rows,
                       std::size_t                 kc,
                       std::complex<double>*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    //! \brief `C += Aₚ·Bₚ` for one tile of C (\p rows × \p cols) over a panel of depth \p kc, B's rows \p ldb apart.
    static void tile(std::size_t                 kc,
                     const std::complex<double>* ap,
                     const std::complex<double>* bp,
                     std::size_t                 ldb,
                     std::complex<double>*       c,
                     std::size_t                 ldc,
                     std::size_t                 rows,
                     std::size_t                 cols,
                     bool                        fresh = false) noexcept
    {
      avx2_tile_c64(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }

    //! \brief \ref tile with A read where it lies (\ref gemm_packed for a product of one sliver of columns): element
    //!        `(i, p)` of the tile's rows at `a[(p · a_step) + (i · a_row)]`.
    static void tile_a_in_place(std::size_t                 kc,
                                const std::complex<double>* a,
                                std::size_t                 a_step,
                                std::size_t                 a_row,
                                const std::complex<double>* bp,
                                std::size_t                 ldb,
                                std::complex<double>      * c,
                                std::size_t                 ldc,
                                std::size_t                 rows,
                                std::size_t                 cols,
                                bool                        fresh = false) noexcept
    {
      avx2_tile_c64_a_in_place(kc, a, a_step, a_row, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };
  //! \brief \ref avx512_complex_tile_kernel for complex `float` (\ref avx512_full_tile_c32).
  struct avx512_complex_tile_kernel_f32
  {
    static constexpr std::size_t mr              {avx512_complex_mr};
    static constexpr std::size_t nr              {avx512_complex_nr_f32};
    static constexpr std::size_t depth           {gemm_kc}; // an element is two `float`, the size of a `double`
    static constexpr std::size_t block_rows      {96};
    static constexpr std::size_t b_in_place_rows {mr};
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 16};
    //! Below 84³ multiply-adds, on the caller alone, for the reason \ref avx512_complex_tile_kernel's bound gives
    //! (ten AVX-512 cores, order 64 14.3 µs on one thread, 16.0 on all; 80 27.0 and 27.1; 88 36.7 and 30.7).
    static constexpr std::size_t serial_below    {std::size_t {592704}};

    struct session
    {};

    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    static void pack_a(const std::complex<float>* a,
                       std::size_t                lda,
                       std::size_t                rows,
                       std::size_t                kc,
                       std::complex<float>*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    static void tile(std::size_t                kc,
                     const std::complex<float>* ap,
                     const std::complex<float>* bp,
                     std::size_t                ldb,
                     std::complex<float>*       c,
                     std::size_t                ldc,
                     std::size_t                rows,
                     std::size_t                cols,
                     bool                       fresh = false) noexcept
    {
      avx512_tile_c32(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }

    //! \brief \ref tile with A read where it lies (\ref gemm_packed for a product of one sliver of columns): element
    //!        `(i, p)` of the tile's rows at `a[(p · a_step) + (i · a_row)]`.
    static void tile_a_in_place(std::size_t                kc,
                                const std::complex<float>* a,
                                std::size_t                a_step,
                                std::size_t                a_row,
                                const std::complex<float>* bp,
                                std::size_t                ldb,
                                std::complex<float>      * c,
                                std::size_t                ldc,
                                std::size_t                rows,
                                std::size_t                cols,
                                bool                       fresh = false) noexcept
    {
      avx512_tile_c32_a_in_place(kc, a, a_step, a_row, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

  //! \brief \ref avx2_complex_tile_kernel for complex `float` (\ref avx2_full_tile_c32).
  struct avx2_complex_tile_kernel_f32
  {
    static constexpr std::size_t mr              {avx2_complex_mr};
    static constexpr std::size_t nr              {avx2_complex_nr_f32};
    static constexpr std::size_t depth           {gemm_kc}; // an element is two `float`, the size of a `double`
    static constexpr std::size_t block_rows      {72};
    static constexpr std::size_t b_in_place_rows {mr};
    static constexpr std::size_t speedup         {gemm_kernel_speedup / 16};
    //! Below 52³ multiply-adds, on the caller alone, for the reason \ref avx512_complex_tile_kernel's bound gives
    //! (six AVX2 cores, order 48 9.9 µs on one thread, 11.3 on all; 56 15.2 and 12.8).
    static constexpr std::size_t serial_below    {std::size_t {140608}};

    struct session
    {};

    static constexpr bool reads_b_in_place(std::size_t ldb) noexcept
    {
      return ldb <= nr;
    }

    static void pack_a(const std::complex<float>* a,
                       std::size_t                lda,
                       std::size_t                rows,
                       std::size_t                kc,
                       std::complex<float>*       out)
    {
      gemm_pack_a<mr>(a, lda, rows, kc, out);
    }

    static void tile(std::size_t                kc,
                     const std::complex<float>* ap,
                     const std::complex<float>* bp,
                     std::size_t                ldb,
                     std::complex<float>*       c,
                     std::size_t                ldc,
                     std::size_t                rows,
                     std::size_t                cols,
                     bool                       fresh = false) noexcept
    {
      avx2_tile_c32(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
    }

    //! \brief \ref tile with A read where it lies (\ref gemm_packed for a product of one sliver of columns): element
    //!        `(i, p)` of the tile's rows at `a[(p · a_step) + (i · a_row)]`.
    static void tile_a_in_place(std::size_t                kc,
                                const std::complex<float>* a,
                                std::size_t                a_step,
                                std::size_t                a_row,
                                const std::complex<float>* bp,
                                std::size_t                ldb,
                                std::complex<float>      * c,
                                std::size_t                ldc,
                                std::size_t                rows,
                                std::size_t                cols,
                                bool                       fresh = false) noexcept
    {
      avx2_tile_c32_a_in_place(kc, a, a_step, a_row, bp, ldb, c, ldc, rows, cols, fresh);
    }
  };

#endif

  //! \brief A product a faster path than the vector one takes, if any: none for this scalar.
  template <typename T>
  [[nodiscard]] bool gemm_elsewhere(std::size_t m,
                                    std::size_t n,
                                    std::size_t k,
                                    const T*    a,
                                    std::size_t lda,
                                    const T*    b,
                                    std::size_t ldb,
                                    T*          c,
                                    std::size_t ldc,
                                    c_start     start = c_start::kept)
  {
    (void)m, (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)c, (void)ldc, (void)start;
    return false;
  }

  //! \brief A `double` product on the path in use (\ref numerical::gemm_path_in_use), unless it is the portable one,
  //!        B and A laid out as \p B and \p A say (\ref b_rows, \ref a_rows and their transposes). \return Whether
  //!        it ran there.
  template <typename B,
            typename A = a_rows>
  [[nodiscard]] bool gemm_double_elsewhere(std::size_t   m,
                                           std::size_t   n,
                                           std::size_t   k,
                                           const double* a,
                                           std::size_t   lda,
                                           const double* b,
                                           std::size_t   ldb,
                                           double*       c,
                                           std::size_t   ldc,
                                           c_start       start = c_start::kept)
  {
    const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_AMX_COMPILED
    if (path == gemm_path::amx && amx_suits(m, n, k)) { // else the NEON tile
      if constexpr (std::is_same_v<std::pair<B, A>, std::pair<b_rows, a_rows>>) { // one condition: a && is a region of its own
        // Shallower than amx_edge_depth, the last n % 8 columns by rows (gemm_rows, the same bits), the AMX's tiles
        // then each cut at a multiple of eight columns, in C itself.
        const std::size_t edge {n % 8};
        if (edge != 0 && n > 8 && k < amx_edge_depth) {
          gemm_packed<amx_tile_kernel, double, B, A>(m, n - edge, k, a, lda, b, ldb, c, ldc, nullptr, start);
          gemm_rows(m, edge, k, a, lda, b + (n - edge), ldb, c + (n - edge), ldc, start);
          return true;
        }
      }
      gemm_packed<amx_tile_kernel, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (path == gemm_path::neon || path == gemm_path::amx) {
      gemm_packed<neon_tile_kernel<double>, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (path == gemm_path::avx512) {
      gemm_packed<avx512_tile_kernel, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
    if (path == gemm_path::avx2) {
      gemm_packed<avx2_tile_kernel, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
    if (rounds_on_avx2()) {
      gemm_packed<avx2_rounded_kernel<double>, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#endif
    (void)path;
    (void)m, (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)c, (void)ldc, (void)start;
    return false;
  }

  /*!
   * \brief The triangle of the `double` product `C = A·B` (\ref gemm_packed_triangle) on the tile of the path in use,
   *        A and B laid out as \p A and \p B say.
   */
  template <typename A,
            typename B>
  void gemm_triangle(std::size_t   n,
                     std::size_t   k,
                     const double* a,
                     std::size_t   lda,
                     const double* b,
                     std::size_t   ldb,
                     double*       c,
                     std::size_t   ldc,
                     bool          lower)
  {
    const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_AMX_COMPILED
    if (path == gemm_path::amx && amx_suits(n, n, k)) {
      gemm_packed_triangle<amx_tile_kernel, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (path == gemm_path::neon || path == gemm_path::amx) {
      gemm_packed_triangle<neon_tile_kernel<double>, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (path == gemm_path::avx512) {
      gemm_packed_triangle<avx512_tile_kernel, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
    if (path == gemm_path::avx2) {
      gemm_packed_triangle<avx2_tile_kernel, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
    if (rounds_on_avx2()) {
      gemm_packed_triangle<avx2_rounded_kernel<double>, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
#endif
    (void)path;
    gemm_packed_triangle<vector_tile_kernel<double>, double, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
  }

  /*!
   * \brief The triangle of the `float` product `C = A·B` (\ref gemm_packed_triangle) on the float tile of the path in
   *        use, A and B laid out as \p A and \p B say: the single-precision factorisations' trailing updates.
   */
  template <typename A,
            typename B>
  void gemm_triangle(std::size_t  n,
                     std::size_t  k,
                     const float* a,
                     std::size_t  lda,
                     const float* b,
                     std::size_t  ldb,
                     float*       c,
                     std::size_t  ldc,
                     bool         lower)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::avx512) {
      gemm_packed_triangle<avx512_tile_kernel_f32, float, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
    if (path == gemm_path::avx2) {
      gemm_packed_triangle<avx2_tile_kernel_f32, float, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
    if (rounds_on_avx2()) {
      gemm_packed_triangle<avx2_rounded_kernel<float>, float, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
      return;
    }
#endif
    gemm_packed_triangle<vector_tile_kernel<float>, float, B, A>(n, k, a, lda, b, ldb, c, ldc, lower);
  }

  //! \brief \ref gemm_double_elsewhere of a row-major B.
  [[nodiscard]] inline bool gemm_elsewhere(std::size_t   m,
                                           std::size_t   n,
                                           std::size_t   k,
                                           const double* a,
                                           std::size_t   lda,
                                           const double* b,
                                           std::size_t   ldb,
                                           double*       c,
                                           std::size_t   ldc,
                                           c_start       start = c_start::kept)
  {
    return gemm_double_elsewhere<b_rows>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  //! \brief A `float` product on the AMX where it suits the product, on the NEON tile on arm64's fused paths, on the
  //!        x86-64 tiles there; elsewhere the vector tile. B and A laid out as \p B and \p A say. \return Whether it
  //!        ran on a tile of its path.
  template <typename B,
            typename A = a_rows>
  [[nodiscard]] bool gemm_float_elsewhere(std::size_t  m,
                                          std::size_t  n,
                                          std::size_t  k,
                                          const float* a,
                                          std::size_t  lda,
                                          const float* b,
                                          std::size_t  ldb,
                                          float*       c,
                                          std::size_t  ldc,
                                          c_start      start = c_start::kept)
  {
#ifdef NUMERICAL_NEON_COMPILED
    const gemm_path path {gemm_path_current()};
#  ifdef NUMERICAL_AMX_COMPILED
    if (path == gemm_path::amx && amx_suits_f32(m, n, k)) {
      gemm_packed<amx_tile_kernel_f32, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#  endif
    if (path == gemm_path::neon || path == gemm_path::amx) {
      gemm_packed<neon_tile_kernel<float>, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path x86_path {gemm_path_current()};
    if (x86_path == gemm_path::avx512) {
      gemm_packed<avx512_tile_kernel_f32, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
    if (x86_path == gemm_path::avx2) {
      gemm_packed<avx2_tile_kernel_f32, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
    if (rounds_on_avx2()) {
      gemm_packed<avx2_rounded_kernel<float>, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return true;
    }
#endif
    (void)m, (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)c, (void)ldc, (void)start;
    return false;
  }

  //! \brief \ref gemm_float_elsewhere of row-major operands.
  [[nodiscard]] inline bool gemm_elsewhere(std::size_t  m,
                                           std::size_t  n,
                                           std::size_t  k,
                                           const float* a,
                                           std::size_t  lda,
                                           const float* b,
                                           std::size_t  ldb,
                                           float*       c,
                                           std::size_t  ldc,
                                           c_start      start = c_start::kept)
  {
    return gemm_float_elsewhere<b_rows>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  template <typename T>
  void gemm(std::size_t m,
            std::size_t n,
            std::size_t k,
            const T*    a,
            std::size_t lda,
            const T*    b,
            std::size_t ldb,
            T*          c,
            std::size_t ldc,
            c_start     start = c_start::kept);

  /*!
   * \brief `C += A·B` (`C = A·B` as \p start says) for \p m rows of A, by groups of at most \ref narrow_group rows and
   *        blocks of \p Width columns of C, each block its sums in registers over the whole depth with B read where it
   *        lies (\ref narrow_block), the blocks of every group shared among the threads; the last columns by \ref
   *        narrow_rows. Each element the fused chain of the tile, rounded as \p Mode says, so its bits.
   */
  template <std::size_t Width, term_rounding Mode, typename T>
  void few_rows(std::size_t m,
                std::size_t n,
                std::size_t k,
                const T*    a,
                std::size_t lda,
                const T*    b,
                std::size_t ldb,
                T*          c,
                std::size_t ldc,
                c_start     start)
  {
    static_assert(narrow_group == 4, "the switches below name each count of rows up to narrow_group");
    const std::size_t groups {(m + narrow_group - 1) / narrow_group};
    const std::size_t blocks {n / Width};
    const auto        block_of {[&](std::size_t first, std::size_t j) {
                                  const T* const    rows {a + (first * lda)};
                                  T* const          out {c + (first * ldc) + j};
                                  switch (std::min(narrow_group, m - first)) {
                                    case 1: narrow_block<1, Width, Mode>(k, rows, lda, b + j, ldb, out, ldc, start); break;
                                    case 2: narrow_block<2, Width, Mode>(k, rows, lda, b + j, ldb, out, ldc, start); break;
                                    case 3: narrow_block<3, Width, Mode>(k, rows, lda, b + j, ldb, out, ldc, start); break;
                                    default: narrow_block<4, Width, Mode>(k, rows, lda, b + j, ldb, out, ldc, start); break;
                                  }
                                }};
    parallel_for(groups * blocks, narrow_group * Width * k, [&](std::size_t task) {
                   block_of((task / blocks) * narrow_group, (task % blocks) * Width);
                 });
    if (n % Width != 0) {
      const std::size_t j {blocks * Width};
      for (std::size_t first {0}; first < m; first += narrow_group) {
        const T* const rows {a + (first * lda)};
        T* const       out  {c + (first * ldc) + j};
        switch (std::min(narrow_group, m - first)) {
          case 1: narrow_rows<1, Mode>(n % Width, k, rows, lda, b + j, ldb, out, ldc, start); break;
          case 2: narrow_rows<2, Mode>(n % Width, k, rows, lda, b + j, ldb, out, ldc, start); break;
          case 3: narrow_rows<3, Mode>(n % Width, k, rows, lda, b + j, ldb, out, ldc, start); break;
          default: narrow_rows<4, Mode>(n % Width, k, rows, lda, b + j, ldb, out, ldc, start); break;
        }
      }
    }
  }

#ifdef NUMERICAL_X86_COMPILED
  /*!
   * \brief The columns of C one block of \ref few_rows_x86 keeps in registers for \p R rows of A, about a dozen vector
   *        registers of sums whatever the rows (narrow_columns's 8 for four).
   */
  template <std::size_t R>
  inline constexpr std::size_t few_rows_columns {R == 1 ? 32 : (R == 2 ? 16 : (R == 3 ? 12 : 8))};

  /*!
   * \brief \ref few_rows for \p R rows of A, at most \ref narrow_group, on the x86-64 units (\ref narrow_block_x86's
   *        fused chain), \ref few_rows_columns columns a block. The packed kernel copied the whole of B for these few
   *        rows, and a product by rows of that few took one thread: 1 × 1000 by 1000 × 512 on six AVX2 cores 173 → 33 µs,
   *        on ten AVX-512 cores 131 → 34; 4 × 300 by 300 × 300 26 → 10 and 30 → 10; one thread 1.3 to 3 times as fast.
   */
  template <std::size_t R, typename T>
  void few_rows_x86(std::size_t n,
                    std::size_t k,
                    const T*    a,
                    std::size_t lda,
                    const T*    b,
                    std::size_t ldb,
                    T*          c,
                    std::size_t ldc,
                    c_start     start)
  {
    few_rows<few_rows_columns<R>, term_rounding::x86_fused>(R, n, k, a, lda, b, ldb, c, ldc, start);
  }

  /*!
   * \brief The fewest elements of B for which \ref few_rows_complex_x86 takes three or four rows of A (one or two it
   *        takes always): below, B in the caches, the tiles' sums in registers beat sums that each row reads and writes
   *        back (ten AVX-512 cores, four rows of `complex128` by 16 × 1000 8.9 µs by the tiles, 14.6 streamed; by
   *        583 × 406 189 and 91 µs on every thread).
   */
  inline constexpr std::size_t few_rows_complex_least {std::size_t {1} << 16};

  //! \brief The most columns of C one task of \ref few_rows_complex_x86 takes for \p R rows: its sums 16 KiB of `double`.
  template <std::size_t R>
  inline constexpr std::size_t few_rows_complex_columns {R <= 2 ? 256 : 128};

  /*!
   * \brief \p R rows of C, \p w columns from the first of \p c, `+= A·B` in panels of \p depth as the complex tile of
   *        \p Isa sums them (\ref avx2_full_tile_c64): each element's `Re a · b` and `Im a · b` from zero by fused
   *        multiply-adds in ascending order of the depth, then `C + (Re a · b + i Im a · b)`, C read only past the first
   *        panel where \p start says it holds nothing. The sums lie in \p sums (`2 R` arrays of `2 w` parts) while B's
   *        rows stream through, two steps of the depth at a time, where a tile read B's rows 128 bytes at a time.
   */
  template <typename Isa,
            std::size_t R,
            typename Z>
  NUMERICAL_ALWAYS_INLINE void few_rows_complex_chunk(std::size_t                    depth,
                                                      std::size_t                    w,
                                                      std::size_t                    k,
                                                      const Z*                       a,
                                                      std::size_t                    lda,
                                                      const Z*                       b,
                                                      std::size_t                    ldb,
                                                      Z*                             c,
                                                      std::size_t                    ldc,
                                                      c_start                        start,
                                                      typename Z::value_type*        sums) noexcept
  {
    using P   = typename Z::value_type;
    using vec = fft_reg<Isa, P>;
    constexpr Isa         isa   {};
    constexpr std::size_t width {sizeof(vec) / sizeof(P)};       // parts in a register
    const std::size_t     parts {2 * w};
    const std::size_t     whole {parts - (parts % width)};
    const auto* const     bs    {reinterpret_cast<const P*>(b)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is the array of its two parts ([complex.numbers])
    const auto* const     as    {reinterpret_cast<const P*>(a)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
    auto* const           cs    {reinterpret_cast<P*>(c)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
    const auto            real_sums {[&](std::size_t r) noexcept { return sums + (2 * r * parts); }};
    const auto            imaginary_sums {[&](std::size_t r) noexcept { return sums + (((2 * r) + 1) * parts); }};
    for (std::size_t pc {0}; pc < k; pc += depth) {
      const std::size_t kc {std::min(depth, k - pc)};
      std::fill(sums, sums + (2 * R * parts), P {});
      std::size_t p        {0};
      for (; p + 2 <= kc; p += 2) { // two steps of the depth to each pass over the sums
        const P* const row0 {bs + (2 * (pc + p) * ldb)};
        const P* const row1 {row0 + (2 * ldb)};
        for (std::size_t r {0}; r < R; ++r) {
          const P* const ar  {as + (2 * ((r * lda) + pc + p))};
          const vec      re0 {fft_splat(isa, ar[0])};
          const vec      im0 {fft_splat(isa, ar[1])};
          const vec      re1 {fft_splat(isa, ar[2])};
          const vec      im1 {fft_splat(isa, ar[3])};
          P* const       rs  {real_sums(r)};
          P* const       is  {imaginary_sums(r)};
          for (std::size_t j {0}; j < whole; j += width) {
            const vec v0 {fft_load(isa, row0 + j)};
            const vec v1 {fft_load(isa, row1 + j)};
            fft_store(rs + j, fft_fused(re1, v1, fft_fused(re0, v0, fft_load(isa, rs + j))));
            fft_store(is + j, fft_fused(im1, v1, fft_fused(im0, v0, fft_load(isa, is + j))));
          }
          for (std::size_t j {whole}; j < parts; ++j) {
            rs[j] = std::fma(ar[2], row1[j], std::fma(ar[0], row0[j], rs[j]));
            is[j] = std::fma(ar[3], row1[j], std::fma(ar[1], row0[j], is[j]));
          }
        }
      }
      if (p < kc) { // the panel's last step
        const P* const row0 {bs + (2 * (pc + p) * ldb)};
        for (std::size_t r {0}; r < R; ++r) {
          const P* const ar  {as + (2 * ((r * lda) + pc + p))};
          const vec      re0 {fft_splat(isa, ar[0])};
          const vec      im0 {fft_splat(isa, ar[1])};
          P* const       rs  {real_sums(r)};
          P* const       is  {imaginary_sums(r)};
          for (std::size_t j {0}; j < whole; j += width) {
            const vec v0 {fft_load(isa, row0 + j)};
            fft_store(rs + j, fft_fused(re0, v0, fft_load(isa, rs + j)));
            fft_store(is + j, fft_fused(im0, v0, fft_load(isa, is + j)));
          }
          for (std::size_t j {whole}; j < parts; ++j) {
            rs[j] = std::fma(ar[0], row0[j], rs[j]);
            is[j] = std::fma(ar[1], row0[j], is[j]);
          }
        }
      }
      const bool fresh {start == c_start::zero && pc == 0}; // C holds nothing yet: 0 + the sum, as the tile stores it
      const vec  zero  {fft_splat(isa, P {})};
      for (std::size_t r {0}; r < R; ++r) {
        const P* const rs  {real_sums(r)};
        const P* const is  {imaginary_sums(r)};
        P* const       out {cs + (2 * r * ldc)};
        for (std::size_t j {0}; j < whole; j += width) {
          const vec sum {fft_add(fft_load(isa, rs + j), fft_times_i(fft_load(isa, is + j)))};
          fft_store(out + j, fft_add(fresh ? zero : fft_load(isa, out + j), sum));
        }
        for (std::size_t j {whole}; j < parts; j += 2) {
          const P real_part      {rs[j] - is[j + 1]};
          const P imaginary_part {rs[j + 1] + is[j]};
          out[j]     = (fresh ? P {} : out[j]) + real_part;
          out[j + 1] = (fresh ? P {} : out[j + 1]) + imaginary_part;
        }
      }
    }
  }

  //! \brief \ref few_rows_complex_chunk built for AVX2 with FMA, its sums on the stack.
  template <std::size_t R,
            typename Z>
  NUMERICAL_TARGET("avx2,fma") void few_rows_complex_avx2(std::size_t depth,
                                                          std::size_t w,
                                                          std::size_t k,
                                                          const Z*    a,
                                                          std::size_t lda,
                                                          const Z*    b,
                                                          std::size_t ldb,
                                                          Z*          c,
                                                          std::size_t ldc,
                                                          c_start     start) noexcept
  {
    alignas(64) std::array<typename Z::value_type, 4 * R * few_rows_complex_columns<R>> sums; // NOLINT(cppcoreguidelines-pro-type-member-init,hicpp-member-init): each panel zeroes the parts it sums
    few_rows_complex_chunk<fft_avx2, R>(depth, w, k, a, lda, b, ldb, c, ldc, start, sums.data());
    _mm256_zeroupper();                                                                       // the upper halves cleared: code past the chunk may be SSE alone
  }

  //! \brief \ref few_rows_complex_chunk built for AVX-512, its sums on the stack.
  template <std::size_t R,
            typename Z>
  NUMERICAL_TARGET("avx512f,avx2,fma") void few_rows_complex_avx512(std::size_t depth,
                                                                    std::size_t w,
                                                                    std::size_t k,
                                                                    const Z*    a,
                                                                    std::size_t lda,
                                                                    const Z*    b,
                                                                    std::size_t ldb,
                                                                    Z*          c,
                                                                    std::size_t ldc,
                                                                    c_start     start) noexcept
  {
    alignas(64) std::array<typename Z::value_type, 4 * R * few_rows_complex_columns<R>> sums; // NOLINT(cppcoreguidelines-pro-type-member-init,hicpp-member-init): each panel zeroes the parts it sums
    few_rows_complex_chunk<fft_avx512, R>(depth, w, k, a, lda, b, ldb, c, ldc, start, sums.data());
    _mm256_zeroupper();                                                                       // the upper halves cleared: code past the chunk may be SSE alone
  }

  /*!
   * \brief A complex product of \p R rows of A, at most \ref narrow_group, on the x86-64 units, the complex tile's sums
   *        in its panels (\ref few_rows_complex_chunk, so its bits): the columns of C by chunks on the threads, each
   *        streaming B's rows, where the packed tiles read B down slivers of columns and kept a product this small on one
   *        thread. Ten AVX-512 cores, one row of `complex128` by 583 × 406: 137 µs on one thread whatever the threads,
   *        now 98 on one and 43 on all; by 2000 × 2000 11.5 and 1.9 ms, now 6.2 and 1.05.
   */
  template <std::size_t R,
            split_complex Z>
  void few_rows_complex_x86(std::size_t n,
                            std::size_t k,
                            const Z*    a,
                            std::size_t lda,
                            const Z*    b,
                            std::size_t ldb,
                            Z*          c,
                            std::size_t ldc,
                            c_start     start)
  {
    constexpr bool        doubles {std::is_same_v<Z, std::complex<double>>};
    const bool            wide    {gemm_path_current() == gemm_path::avx512};
    const std::size_t     depth   {doubles ? avx512_complex_tile_kernel::depth : avx512_complex_tile_kernel_f32::depth};
    // A chunk a thread at least, of whole registers' columns, and at most what the stack holds of sums.
    const std::size_t     share   {(n + max_threads() - 1) / max_threads()};
    const std::size_t     width   {std::clamp((share + 15) / 16 * 16, std::size_t {64}, few_rows_complex_columns<R>)};
    const std::size_t     chunks  {(n + width - 1) / width};
    parallel_for(chunks, 4 * R * width * k, [&](std::size_t t) {
                   const std::size_t j {t * width};
                   const std::size_t w {std::min(width, n - j)};
                   if (wide) {
                     few_rows_complex_avx512<R>(depth, w, k, a, lda, b + j, ldb, c + j, ldc, start);
                   }
                   else {
                     few_rows_complex_avx2<R>(depth, w, k, a, lda, b + j, ldb, c + j, ldc, start);
                   }
                 });
  }

  /*!
   * \brief The most columns of C \ref narrow_complex_x86 takes, four apart: there the complex tile's columns fill, and
   *        past eight a product read A more times than its tiles gained (one AVX2 core, `complex128` 1000 × 1000 by
   *        1000 × n: four 1.56 → 2.23 ms, five 3.94 → 2.54, eight 3.95 → 3.46).
   */
  inline constexpr std::size_t narrow_complex_columns {8};

  //! \brief Whether \ref gemm runs a complex product of \p n columns by \ref narrow_complex_x86.
  [[nodiscard]] inline bool narrow_complex_suits(std::size_t n) noexcept
  {
    return n <= narrow_complex_columns && n != avx2_complex_nr;
  }

  //! \brief The rows of C one call of \ref avx2_narrow_c64 or \ref avx2_narrow_c32 takes for \p Cols columns: eight
  //!        chains in flight for one column, eight or twelve for two or three, B's spread beside them in the sixteen registers.
  template <std::size_t Cols>
  inline constexpr std::size_t narrow_complex_group {Cols == 1 ? 8 : 4};

  //! \brief The rows of C one task of \ref narrow_complex_x86 takes.
  inline constexpr std::size_t narrow_complex_task {64};

  /*!
   * \brief \p m rows of C by \p Cols columns `+= A·B` over one panel of depth \p kc (\ref avx2_narrow_c64,
   *        \ref avx2_narrow_c32): by groups of \ref narrow_complex_group rows, then four, two and one.
   */
  template <std::size_t Cols,
            split_complex Z>
  void narrow_complex_panel(std::size_t m,
                            std::size_t kc,
                            const Z*    a,
                            std::size_t lda,
                            const Z*    b,
                            std::size_t ldb,
                            Z*          c,
                            std::size_t ldc,
                            bool        fresh) noexcept
  {
    constexpr std::size_t group {narrow_complex_group<Cols>};
    const auto            run   {[&]<std::size_t Rows>(std::size_t first) noexcept { // the Rows rows from row first
                                   if constexpr (std::is_same_v<Z, std::complex<double>>) {
                                     avx2_narrow_c64<Rows, Cols>(kc, a + (first * lda), lda, b, ldb, c + (first * ldc), ldc, fresh);
                                   }
                                   else {
                                     avx2_narrow_c32<Rows, Cols>(kc, a + (first * lda), lda, b, ldb, c + (first * ldc), ldc, fresh);
                                   }
                                 }};
    std::size_t i {0};
    for (; m - i >= group; i += group) {
      run.template operator()<group>(i);
    }
    if constexpr (group > 4) {
      if (m - i >= 4) {
        run.template operator()<4>(i);
        i += 4;
      }
    }
    if (m - i >= 2) {
      run.template operator()<2>(i);
      i += 2;
    }
    if (m - i == 1) {
      run.template operator()<1>(i);
    }
  }

  /*!
   * \brief A complex product by a B of a few columns (\ref narrow_complex_suits) on the x86-64 units, A, B and C read
   *        where they lie: each element by the complex tile's four chains in one register's lanes, in its panels of
   *        depth (\ref avx2_narrow_c64, so the tile's bits), three columns of C at a time, C's rows by tasks of \ref
   *        narrow_complex_task on the threads, where the tiles computed four columns at a time whatever B's and packed
   *        A and B first. One AVX2 core, `complex128`: 539 × 68 by 68 × 1 35 → 14 µs, 64 × 64 by 64 × 1 4.2 → 1.2,
   *        290 × 5 by 5 × 1 5.5 → 0.7, by 5 × 3 5.8 → 2.0, by 5 × 5 9.4 → 3.4; 539 × 68 by 68 × 6 100 → 57; 1000 ×
   *        1000 by 1000 × 1 1.60 → 1.17 ms, there bounded by reading A.
   */
  template <split_complex Z>
  void narrow_complex_x86(std::size_t m,
                          std::size_t n,
                          std::size_t k,
                          const Z*    a,
                          std::size_t lda,
                          const Z*    b,
                          std::size_t ldb,
                          Z*          c,
                          std::size_t ldc,
                          c_start     start)
  {
    constexpr bool    doubles {std::is_same_v<Z, std::complex<double>>};
    const std::size_t depth   {doubles ? avx512_complex_tile_kernel::depth : avx512_complex_tile_kernel_f32::depth};
    parallel_for((m + narrow_complex_task - 1) / narrow_complex_task, 4 * narrow_complex_task * n * k, [&](std::size_t t) {
                   const std::size_t first {t * narrow_complex_task};
                   const std::size_t rows {std::min(narrow_complex_task, m - first)};
                   for (std::size_t pc {0}; pc < k; pc += depth) {
                     const std::size_t kc {std::min(depth, k - pc)};
                     const bool        fresh {start == c_start::zero && pc == 0}; // C holds nothing yet: 0 + the sum, as the tile stores it
                     const Z* const    at {a + (first * lda) + pc};
                     const Z* const    bt {b + (pc * ldb)};
                     Z* const          ct {c + (first * ldc)};
                     for (std::size_t j {0}; j < n;) { // three columns at a time, then two or one
                       switch (std::min<std::size_t>(n - j, 3)) {
                         case 1: narrow_complex_panel<1>(rows, kc, at, lda, bt + j, ldb, ct + j, ldc, fresh); j  += 1; break;
                         case 2: narrow_complex_panel<2>(rows, kc, at, lda, bt + j, ldb, ct + j, ldc, fresh); j  += 2; break;
                         default: narrow_complex_panel<3>(rows, kc, at, lda, bt + j, ldb, ct + j, ldc, fresh); j += 3; break;
                       }
                     }
                   }
                 });
  }

#endif

#ifdef NUMERICAL_NEON_COMPILED
  /*!
   * \brief Whether the NEON and AMX paths run an `m`-row product by \ref few_rows, B read where it lies: `double` up to
   *        \ref narrow_group rows, `float` one row or more than \ref narrow_group short of the AMX's sixteen, where the
   *        NEON tile packed the whole of B for a few of its rows. M1 Pro, every thread, against the packed tiles: `double`
   *        1 × 400 by 400 × 600 1.65 times as fast, 4 × 1000 by 1000 × 512 1.8, 4 × 300 by 300 × 300 1.03; `float` one
   *        row 1.5, 6 × 200 by 200 × 400 2.8, 15 × 300 by 300 × 300 2.9. `float` of two to four rows, which the NEON tile
   *        reads in place, and `double` past four, which it runs well, stay on the tiles (0.8 and 0.6–0.9 times as fast
   *        here).
   */
  template <typename T>
  requires std::same_as<T, float>
  [[nodiscard]] constexpr bool few_rows_on_arm64(std::size_t m) noexcept
  {
    return m == 1 || (m > narrow_group && m < 16);
  }

  //! \brief \ref few_rows_on_arm64 of `double`: up to \ref narrow_group rows.
  template <typename T>
  requires std::same_as<T, double>
  [[nodiscard]] constexpr bool few_rows_on_arm64(std::size_t m) noexcept
  {
    return m <= narrow_group;
  }

  //! \brief The element types \ref few_rows_on_arm64 decides for.
  template <typename T>
  concept few_rows_real = std::same_as<T, float> || std::same_as<T, double>;

  //! \brief The columns of C a block of \ref few_rows keeps in registers on arm64: four NEON registers of each type a row.
  template <typename T>
  inline constexpr std::size_t few_rows_neon_columns {std::is_same_v<T, float> ? 16 : 8};

  /*!
   * \brief Whether the AMX path leaves a `float` product of \ref few_rows_on_arm64's rows to the AMX: from 2^16
   *        multiply-adds and 32 columns. Since its operands' last slivers are packed by rows and B's read in place, the
   *        AMX outran the NEON rows there (M1 Pro, 259 random products of 1 and 5 to 15 rows: one core 0.66 of the
   *        time, eight threads 0.86); below 2^16, up to five times as long on the AMX, and narrower, one partial tile
   *        deep, up to 3.5 times (5 × 935 by 935 × 15: 4.8 µs by rows, 16.8 on the AMX).
   */
  template <typename T>
  requires std::same_as<T, float>
  [[nodiscard]] constexpr bool few_rows_left_to_amx(std::size_t m,
                                                    std::size_t n,
                                                    std::size_t k) noexcept
  {
    return n >= 32 && m * n * k >= (std::size_t {1} << 16U);
  }

  //! \brief \ref few_rows_left_to_amx of `double`: never. The AMX runs these products on the calling thread alone, and
  //!        the NEON rows on every thread outran it from four threads (1.5 to 2.3 times as fast), on one 0.86 as fast.
  template <typename T>
  requires std::same_as<T, double>
  [[nodiscard]] constexpr bool few_rows_left_to_amx(std::size_t /*m*/,
                                                    std::size_t /*n*/,
                                                    std::size_t /*k*/) noexcept
  {
    return false;
  }

  //! \brief \ref few_rows of a product the NEON and AMX paths take so (\ref few_rows_on_arm64). \return Whether it ran.
  template <few_rows_real T>
  [[nodiscard]] bool gemm_few_rows_arm64(std::size_t m,
                                         std::size_t n,
                                         std::size_t k,
                                         const T*    a,
                                         std::size_t lda,
                                         const T*    b,
                                         std::size_t ldb,
                                         T*          c,
                                         std::size_t ldc,
                                         c_start     start)
  {
    const gemm_path path {gemm_path_current()};
    if (n <= gemm_rows_columns || (path != gemm_path::neon && path != gemm_path::amx) || !few_rows_on_arm64<T>(m)
        || (path == gemm_path::amx && few_rows_left_to_amx<T>(m, n, k))) {
      return false;
    }
    few_rows<few_rows_neon_columns<T>, term_rounding::fused>(m, n, k, a, lda, b, ldb, c, ldc, start);
    return true;
  }

  //! \brief \ref gemm_few_rows_arm64 of the other element types: never.
  template <typename T>
  [[nodiscard]] constexpr bool gemm_few_rows_arm64(std::size_t /*m*/,
                                                   std::size_t /*n*/,
                                                   std::size_t /*k*/,
                                                   const T* /*a*/,
                                                   std::size_t /*lda*/,
                                                   const T* /*b*/,
                                                   std::size_t /*ldb*/,
                                                   T* /*c*/,
                                                   std::size_t /*ldc*/,
                                                   c_start /*start*/) noexcept
  {
    return false;
  }

#endif

  //! \brief The columns of B and C, and the depth, of one real product of `gemm_split`: its real operands
  //!         stay a few megabytes whatever the shapes.
  inline constexpr std::size_t split_columns {512};

  //! \brief The depth of one real product of `gemm_split` (\ref split_columns).
  inline constexpr std::size_t split_depth {256};

#ifndef NUMERICAL_X86_COMPILED
  //! \brief The columns \ref split_row_columns holds at once: a block of B's rows read twice stays in the caches.
  inline constexpr std::size_t split_row_width {32};

  /*!
   * \brief Columns \p first to \p last of the complex vector \p a (\p inner) times B (`B[k][j]` at
   *        `b[(k · row_step) + (j · column_step)]`) into \p y, each element summed as `gemm_split` sums it (\c
   *        complex_term::split): by blocks of \ref split_depth of the depth, `Re a · Re B` then `−Im a · Im B` into
   *        its real part, `Re a · Im B` then `Im a · Re B` into its imaginary part, each one chain of fused
   *        multiply-adds from +0 through the blocks, or from \p y's own where \p kept (`y += a · B`, as `gemm_split`
   *        starts from C).
   */
  template <split_complex C>
  void split_row_columns(const C*    a,
                         const C*    b,
                         std::size_t row_step,
                         std::size_t column_step,
                         std::size_t inner,
                         std::size_t first,
                         std::size_t last,
                         C*          y,
                         bool        kept = false)
  {
    using R = typename C::value_type;
    const std::size_t step {2 * column_step}; // between the parts of a row's columns
    for (std::size_t j {first}; j < last; j += split_row_width) {
      const std::size_t                  count {std::min(split_row_width, last - j)};
      std::array<R, 2 * split_row_width> sums  {}; // the columns' parts, interleaved
      for (std::size_t c {0}; kept && c < count; ++c) {
        sums[2 * c]       = y[j + c].real();
        sums[(2 * c) + 1] = y[j + c].imag();
      }
      for (std::size_t pc {0}; pc < inner; pc += split_depth) {
        const std::size_t end {std::min(pc + split_depth, inner)};
        for (std::size_t k {pc}; k < end; ++k) {
          const R        f   {a[k].real()};
          const R* const row {reinterpret_cast<const R*>(b + (k * row_step) + (j * column_step))}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
          for (std::size_t c {0}; c < count; ++c) {
            sums[2 * c]       = std::fma(f, row[c * step], sums[2 * c]);
            sums[(2 * c) + 1] = std::fma(f, row[(c * step) + 1], sums[(2 * c) + 1]);
          }
        }
        for (std::size_t k {pc}; k < end; ++k) {
          const R        g   {a[k].imag()};
          const R* const row {reinterpret_cast<const R*>(b + (k * row_step) + (j * column_step))}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
          for (std::size_t c {0}; c < count; ++c) {
            sums[2 * c]       = std::fma(-g, row[(c * step) + 1], sums[2 * c]);
            sums[(2 * c) + 1] = std::fma(g, row[c * step], sums[(2 * c) + 1]);
          }
        }
      }
      for (std::size_t c {0}; c < count; ++c) {
        y[j + c] = {sums[2 * c], sums[(2 * c) + 1]};
      }
    }
  }

#endif

#ifdef NUMERICAL_NEON_COMPILED
  //! \brief A NEON register of \p v in each lane.
  inline float64x2_t neon_splat(double v) noexcept
  {
    return vdupq_n_f64(v);
  }

  //! \brief \ref neon_splat of `float`.
  inline float32x4_t neon_splat(float v) noexcept
  {
    return vdupq_n_f32(v);
  }

  //! \brief `−g, g` across a register: `Im a`'s factors of a complex number's parts exchanged.
  inline float64x2_t neon_crossed(double g) noexcept
  {
    return vsetq_lane_f64(-g, vdupq_n_f64(g), 0);
  }

  //! \brief \ref neon_crossed of `float`, for two complex numbers.
  inline float32x4_t neon_crossed(float g) noexcept
  {
    return vtrn1q_f32(vdupq_n_f32(-g), vdupq_n_f32(g));
  }

  //! \brief The complex numbers of \p v, their parts exchanged.
  inline float64x2_t neon_exchanged(float64x2_t v) noexcept
  {
    return vextq_f64(v, v, 1);
  }

  //! \brief \ref neon_exchanged of `float`.
  inline float32x4_t neon_exchanged(float32x4_t v) noexcept
  {
    return vrev64q_f32(v);
  }

  //! \brief A register of `double` from \p p.
  inline float64x2_t neon_load(const double* p) noexcept
  {
    return vld1q_f64(p);
  }

  //! \brief \ref neon_load of `float`.
  inline float32x4_t neon_load(const float* p) noexcept
  {
    return vld1q_f32(p);
  }

  //! \brief \p v stored at \p p.
  inline void neon_store(double*     p,
                         float64x2_t v) noexcept
  {
    vst1q_f64(p, v);
  }

  //! \brief \ref neon_store of `float`.
  inline void neon_store(float*      p,
                         float32x4_t v) noexcept
  {
    vst1q_f32(p, v);
  }

  //! \brief `s + f · v`, one fused multiply-add a lane.
  inline float64x2_t neon_fused(float64x2_t s,
                                float64x2_t f,
                                float64x2_t v) noexcept
  {
    return vfmaq_f64(s, f, v);
  }

  //! \brief \ref neon_fused of `float`.
  inline float32x4_t neon_fused(float32x4_t s,
                                float32x4_t f,
                                float32x4_t v) noexcept
  {
    return vfmaq_f32(s, f, v);
  }

  /*!
   * \brief One block of \ref split_row_columns' depth, \p pc to \p end, for `Registers` NEON registers of parts at
   *        once, the parts \p p to `p + Registers · lanes` of B's rows (their columns together, \p row_step parts
   *        apart) into \p y, which holds the earlier blocks' sums unless \p first: the same terms in the same order,
   *        each part's sum held in a register through the block.
   */
  template <std::size_t Registers,
            typename R>
  void neon_split_row_parts(const std::complex<R>* a,
                            const R*               b,
                            std::size_t            row_step,
                            std::size_t            pc,
                            std::size_t            end,
                            bool                   first,
                            std::size_t            p,
                            R*                     y) noexcept
  {
    using vec = decltype(neon_load(b));
    constexpr std::size_t      lanes {16 / sizeof(R)};
    std::array<vec, Registers> sums  {};
    if (!first) {
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        sums[t] = neon_load(y + p + (t * lanes));
      }
    }
    for (std::size_t k {pc}; k < end; ++k) {
      const vec      f   {neon_splat(a[k].real())};
      const R* const row {b + (k * row_step) + p};
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        sums[t] = neon_fused(sums[t], f, neon_load(row + (t * lanes)));
      }
    }
    for (std::size_t k {pc}; k < end; ++k) {
      const vec      g   {neon_crossed(a[k].imag())};
      const R* const row {b + (k * row_step) + p};
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        sums[t] = neon_fused(sums[t], g, neon_exchanged(neon_load(row + (t * lanes))));
      }
    }
#  pragma GCC unroll 16
    for (std::size_t t {0}; t < Registers; ++t) {
      neon_store(y + p + (t * lanes), sums[t]);
    }
  }

  //! \brief \ref split_row_columns of B's rows whose columns lie together, a block of the depth at a time (B's rows
  //!        read once each): by \ref neon_split_row_parts sixteen registers at a time, then four, then those left
  //!        together; a last complex `float` by split_row_columns. From \p y's own sums where \p kept.
  template <split_complex C>
  void neon_split_row_columns(const C*    a,
                              const C*    b,
                              std::size_t row_step,
                              std::size_t inner,
                              std::size_t first,
                              std::size_t last,
                              C*          y,
                              bool        kept = false) noexcept
  {
    using R = typename C::value_type;
    constexpr std::size_t lanes {16 / sizeof(R)};
    const R* const        parts {reinterpret_cast<const R*>(b + first)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
    R* const              out   {reinterpret_cast<R*>(y + first)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
    const std::size_t     count {2 * (last - first)};
    const std::size_t     whole {(count / lanes) * lanes};               // the parts in whole registers
    for (std::size_t pc {0}; pc < inner; pc += split_depth) {
      const std::size_t end      {std::min(pc + split_depth, inner)};
      const bool        starting {pc == 0 && !kept};
      std::size_t       p        {0};
      for (; p + (16 * lanes) <= count; p += 16 * lanes) {
        neon_split_row_parts<16>(a, parts, 2 * row_step, pc, end, starting, p, out);
      }
      for (; p + (4 * lanes) <= count; p += 4 * lanes) {
        neon_split_row_parts<4>(a, parts, 2 * row_step, pc, end, starting, p, out);
      }
      switch ((whole - p) / lanes) { // the registers left, their chains side by side
        case 3: neon_split_row_parts<3>(a, parts, 2 * row_step, pc, end, starting, p, out); break;
        case 2: neon_split_row_parts<2>(a, parts, 2 * row_step, pc, end, starting, p, out); break;
        case 1: neon_split_row_parts<1>(a, parts, 2 * row_step, pc, end, starting, p, out); break;
        default: break; // none
      }
    }
    split_row_columns(a, b, row_step, 1, inner, first + (whole / 2), last, y, kept);
  }

  /*!
   * \brief \ref neon_split_row_parts of `Rows` rows of A at once (\p lda apart), into as many rows of \p y (\p ldy parts
   *        apart), from their sums: `Registers` registers of B's parts from \p p, each loaded once for the rows, and
   *        where `Half` a last complex `float` past them in half a register, in the same loops. Each element's chains
   *        as that function sums them.
   */
  template <std::size_t Rows,
            std::size_t Registers,
            bool        Half,
            typename R>
  void neon_split_rows_parts(const std::complex<R>* a,
                             std::size_t            lda,
                             const R*               b,
                             std::size_t            row_step,
                             std::size_t            pc,
                             std::size_t            end,
                             std::size_t            p,
                             R*                     y,
                             std::size_t            ldy) noexcept
  {
    static_assert(!Half || std::is_same_v<R, float>, "half a register holds a complex float");
    using vec = decltype(neon_load(b));
    constexpr std::size_t                        lanes  {16 / sizeof(R)};
    constexpr std::size_t                        tail   {Registers * lanes};                     // the half register's parts past p
    std::array<std::array<vec, Registers>, Rows> sums   {};
    constexpr std::size_t                        held   {Rows * static_cast<std::size_t>(Half)}; // the half registers, one a row where Half
    std::array<float32x2_t, held>                halves {};                                      // NOLINT(misc-const-correctness): written where Half, empty where not
#  pragma GCC unroll 16
    for (std::size_t r {0}; r < Rows; ++r) {
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        sums[r][t] = neon_load(y + (r * ldy) + p + (t * lanes));
      }
      if constexpr (Half) {
        halves[r] = vld1_f32(y + (r * ldy) + p + tail);
      }
    }
    for (std::size_t k {pc}; k < end; ++k) {
      const R* const             row {b + (k * row_step) + p};
      std::array<vec, Registers> v   {};
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        v[t] = neon_load(row + (t * lanes));
      }
#  pragma GCC unroll 16
      for (std::size_t r {0}; r < Rows; ++r) {
        const R f {a[(r * lda) + k].real()};
#  pragma GCC unroll 16
        for (std::size_t t {0}; t < Registers; ++t) {
          sums[r][t] = neon_fused(sums[r][t], neon_splat(f), v[t]);
        }
        if constexpr (Half) {
          halves[r] = vfma_f32(halves[r], vdup_n_f32(f), vld1_f32(row + tail));
        }
      }
    }
    for (std::size_t k {pc}; k < end; ++k) {
      const R* const             row {b + (k * row_step) + p};
      std::array<vec, Registers> v   {};
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        v[t] = neon_exchanged(neon_load(row + (t * lanes)));
      }
#  pragma GCC unroll 16
      for (std::size_t r {0}; r < Rows; ++r) {
        const R g {a[(r * lda) + k].imag()};
#  pragma GCC unroll 16
        for (std::size_t t {0}; t < Registers; ++t) {
          sums[r][t] = neon_fused(sums[r][t], neon_crossed(g), v[t]);
        }
        if constexpr (Half) {
          halves[r] = vfma_f32(halves[r], vset_lane_f32(-g, vdup_n_f32(g), 0), vrev64_f32(vld1_f32(row + tail)));
        }
      }
    }
#  pragma GCC unroll 16
    for (std::size_t r {0}; r < Rows; ++r) {
#  pragma GCC unroll 16
      for (std::size_t t {0}; t < Registers; ++t) {
        neon_store(y + (r * ldy) + p + (t * lanes), sums[r][t]);
      }
      if constexpr (Half) {
        vst1_f32(y + (r * ldy) + p + tail, halves[r]);
      }
    }
  }

  //! \brief \ref neon_split_rows_parts of the last \p registers registers (fewer than four), and of half a register
  //!        past them where \p half.
  template <std::size_t Rows,
            typename R>
  void neon_split_rows_last(std::size_t            registers,
                            bool                   half,
                            const std::complex<R>* a,
                            std::size_t            lda,
                            const R*               b,
                            std::size_t            row_step,
                            std::size_t            pc,
                            std::size_t            end,
                            std::size_t            p,
                            R*                     y,
                            std::size_t            ldy) noexcept
  {
    if constexpr (std::is_same_v<R, float>) {
      if (half) {
        switch (registers) {
          case 3: neon_split_rows_parts<Rows, 3, true>(a, lda, b, row_step, pc, end, p, y, ldy); return;
          case 2: neon_split_rows_parts<Rows, 2, true>(a, lda, b, row_step, pc, end, p, y, ldy); return;
          case 1: neon_split_rows_parts<Rows, 1, true>(a, lda, b, row_step, pc, end, p, y, ldy); return;
          default: neon_split_rows_parts<Rows, 0, true>(a, lda, b, row_step, pc, end, p, y, ldy); return;
        }
      }
    }
    switch (registers) {
      case 3: neon_split_rows_parts<Rows, 3, false>(a, lda, b, row_step, pc, end, p, y, ldy); return;
      case 2: neon_split_rows_parts<Rows, 2, false>(a, lda, b, row_step, pc, end, p, y, ldy); return;
      case 1: neon_split_rows_parts<Rows, 1, false>(a, lda, b, row_step, pc, end, p, y, ldy); return;
      default: return; // none
    }
  }

  /*!
   * \brief \ref neon_split_row_columns of `Rows` rows of A at once (\ref neon_split_rows_parts), from C's own sums: B's
   *        columns \p first to \p last, four registers of parts at a time, then those left with a last complex `float`.
   */
  template <std::size_t Rows,
            split_complex C>
  void neon_split_rows_columns(const C*    a,
                               std::size_t lda,
                               const C*    b,
                               std::size_t row_step,
                               std::size_t inner,
                               std::size_t first,
                               std::size_t last,
                               C*          y,
                               std::size_t ldy) noexcept
  {
    using R = typename C::value_type;
    constexpr std::size_t lanes {16 / sizeof(R)};
    const R* const        parts {reinterpret_cast<const R*>(b + first)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is its two parts ([complex.numbers])
    R* const              out   {reinterpret_cast<R*>(y + first)};       // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the same
    const std::size_t     count {2 * (last - first)};
    const std::size_t     whole {(count / lanes) * lanes};
    for (std::size_t pc {0}; pc < inner; pc += split_depth) {
      const std::size_t end {std::min(pc + split_depth, inner)};
      std::size_t       p   {0};
      for (; p + (4 * lanes) <= whole; p += 4 * lanes) {
        neon_split_rows_parts<Rows, 4, false>(a, lda, parts, 2 * row_step, pc, end, p, out, 2 * ldy);
      }
      neon_split_rows_last<Rows>((whole - p) / lanes, whole < count, a, lda, parts, 2 * row_step, pc, end, p, out, 2 * ldy);
    }
  }

  //! \brief \ref neon_split_rows_columns of \p rows rows of A, at most `Most`, over B's \p n columns.
  template <std::size_t Most,
            split_complex Z>
  void neon_split_some_rows(std::size_t rows,
                            const Z*    a,
                            std::size_t lda,
                            const Z*    b,
                            std::size_t ldb,
                            std::size_t k,
                            std::size_t n,
                            Z*          c,
                            std::size_t ldc) noexcept
  {
    if constexpr (Most > 0) {
      if (rows == Most) {
        neon_split_rows_columns<Most>(a, lda, b, ldb, k, 0, n, c, ldc);
      }
      else {
        neon_split_some_rows<Most - 1>(rows, a, lda, b, ldb, k, n, c, ldc);
      }
    }
  }

  //! \brief \ref narrow_complex_neon by groups of `Group` rows of A, the groups on the threads (weighed as
  //!        `gemm_large_complex` weighs a narrow product's rows).
  template <std::size_t Group,
            split_complex Z>
  void narrow_complex_neon_by(std::size_t m,
                              std::size_t n,
                              std::size_t k,
                              const Z*    a,
                              std::size_t lda,
                              const Z*    b,
                              std::size_t ldb,
                              Z*          c,
                              std::size_t ldc,
                              c_start     start)
  {
    const std::size_t groups {(m + Group - 1) / Group};
    parallel_for(groups, Group * (((4 * n * k) / vector_speedup) + (memory_element_weight * 2 * (n + k))), [&](std::size_t g) {
                   const std::size_t i0   {g * Group};
                   const std::size_t rows {std::min(Group, m - i0)};
                   if (start == c_start::zero) {
                     for (std::size_t i {i0}; i < i0 + rows; ++i) {
                       std::fill(c + (i * ldc), c + (i * ldc) + n, Z {});
                     }
                   }
                   neon_split_some_rows<Group>(rows, a + (i0 * lda), lda, b, ldb, k, n, c + (i0 * ldc), ldc);
                 });
  }

  /*!
   * \brief `C += A·B` (or `C = A·B`, \p start) of a complex B of a few columns on arm64, several rows of A at a time
   *        (\ref neon_split_rows_columns): each element `gemm_split`'s chains, so its bits, where the parts were copied
   *        into four real products of a few rows (or one of the expanded parts) whose setup outweighed their work. Each
   *        of B's registers serves the rows' chains side by side, four rows at a time, eight where B's row is one
   *        register or less (a chain then waited on the last one's multiply-add: 1000 × 64 by 64 × 1, 42 → 33 µs).
   */
  template <split_complex Z>
  void narrow_complex_neon(std::size_t m,
                           std::size_t n,
                           std::size_t k,
                           const Z*    a,
                           std::size_t lda,
                           const Z*    b,
                           std::size_t ldb,
                           Z*          c,
                           std::size_t ldc,
                           c_start     start)
  {
    if (n * sizeof(Z) <= 16) {
      narrow_complex_neon_by<8>(m, n, k, a, lda, b, ldb, c, ldc, start);
    }
    else {
      narrow_complex_neon_by<4>(m, n, k, a, lda, b, ldb, c, ldc, start);
    }
  }

  //! \brief The columns of C one task of \ref few_rows_complex_neon takes: B's rows read by the threads apart.
  inline constexpr std::size_t few_rows_complex_neon_columns {256};

  /*!
   * \brief `C += A·B` (or `C = A·B`, \p start) of a complex A of one or two rows on arm64, each row of C by \ref
   *        neon_split_row_columns from its own elements: each element the chains `gemm_split` computes, from C, by
   *        its blocks of the depth, the real parts' products then the imaginary parts'; so its bits, where the
   *        parts were copied into four real products. M1 Pro, one core, 2 × 610 by 610 × 2 7.97 → 3.35 µs, by 610
   *        × 300 95 → 77 µs; eight cores, 2 × 2000 by 2000 × 2000 6.3 → 2.1 ms. Three and four rows lost on one core
   *        (four of 300 × 300 by 300 × 300: 103 → 150 µs).
   */
  template <split_complex Z>
  void few_rows_complex_neon(std::size_t m,
                             std::size_t n,
                             std::size_t k,
                             const Z*    a,
                             std::size_t lda,
                             const Z*    b,
                             std::size_t ldb,
                             Z*          c,
                             std::size_t ldc,
                             c_start     start)
  {
    const std::size_t chunks {(n + few_rows_complex_neon_columns - 1) / few_rows_complex_neon_columns};
    parallel_for(chunks, 4 * m * k * few_rows_complex_neon_columns, [&](std::size_t chunk) {
                   const std::size_t first {chunk * few_rows_complex_neon_columns};
                   const std::size_t last {std::min(n, first + few_rows_complex_neon_columns)};
                   for (std::size_t i {0}; i < m; ++i) {
                     Z* const row {c + (i * ldc)};
                     if (start == c_start::zero) {
                       std::fill(row + first, row + last, Z {});
                     }
                     neon_split_row_columns(a + (i * lda), b, ldb, k, first, last, row, true);
                   }
                 });
  }

#endif

  //! \brief The most elements an operand of `gemm_split` keeps from one product to the next on a thread: 2 MiB of
  //!        `double`, every operand of a product of order 512; a larger one is let go after its product.
  inline constexpr std::size_t split_kept {std::size_t {1} << 18};

  //! \brief The most rows of A for which `gemm_split` runs four real products of a block's parts on the AMX path
  //!        (\ref split_by_parts). M1 Pro, all threads, A of 16 to 64 rows by B of 256 to 1024: complex `float` 1.1 to 2.4
  //!        times faster, complex `double` 0.97 to 1.6; 96 to 128 rows by 512, complex `double` 1.2 to 1.4 times slower,
  //!        where one wide product suited the AMX.
  inline constexpr std::size_t split_parts_rows {64};

  /*!
   * \brief Whether `gemm_split` runs a product of \p m rows of A by four real products of each block's parts
   *        (\ref split_parts_block), else by one of its expanded operands (\ref split_expanded_block): the same bits,
   *        the parts' products faster where they read B's parts in place (\ref gemm_packed). On the AMX path up to
   *        \ref split_parts_rows; elsewhere (the NEON path) up to one row of the NEON tile, its `b_in_place_rows`:
   *        M1 Pro, all threads, by 400 × 500, 1 to 4 rows 2 to 18 % faster, 6 to 32 rows 5 to 52 % slower.
   */
  [[nodiscard]] inline bool split_by_parts(std::size_t m) noexcept
  {
    [[maybe_unused]] const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_AMX_COMPILED
    if (path == gemm_path::amx) {
      return m <= split_parts_rows;
    }
#endif
    return m <= gemm_mr;
  }

  /*!
   * \brief The largest `n·k` of a complex product `gemm_split` shares out by blocks of rows: the real product of its
   *        expanded parts then cannot share its own threads. Past it, a product of depth 64 by 64 columns, which that
   *        product shares, ran slower so on eight GCC threads (300 rows: 86 → 124 µs).
   */
  inline constexpr std::size_t split_narrow_area {1024};

  //! \brief The real operands of `gemm_split`, kept by each thread from one product to the next (\ref split_storage):
  //!        mapping their pages anew took a third to a half of a complex product of order 64 to 256 on one x86-64 core
  //!        (six AVX2 cores, all threads: order 128 0.52 → 0.17 ms), 15–20 % of one of order 256 on arm64.
  template <typename R>
  struct split_operands
  {
    buffer<R> a {}; //!< A's parts for a block of depth: `[Re A | −Im A | Im A]`, or `[Re A | −Im A]`.
    buffer<R> b {}; //!< B's parts for a block of columns and of depth: `[Re B | Im B]`, or `[[Re B, Im B], [Im B, −Re B]]`.
    buffer<R> c {}; //!< `[Re C | Im C]`, a block of columns.
  };

  /*!
   * \brief The calling thread's \ref split_operands. A product uses them whole on one thread, and the real product it
   *        runs on them nests no complex one.
   */
  template <typename R>
  [[nodiscard]] split_operands<R>& split_storage()
  {
    thread_local split_operands<R>           kept;
    [[maybe_unused]] thread_local const bool registered {on_release([] { kept = split_operands<R> {}; })};
    return kept;
  }

  /*!
   * \brief One block of `gemm_split` (`[Re C | Im C]` at \p cr, \p m × \p nb each, += A·B, A \p m × \p kb and B
   *        \p kb × \p nb) by four real products of its parts: `Re C += Re A·Re B`, then `−Im A·Im B`; `Im C += Re A·Im B`,
   *        then `Im A·Re B`, each continuing its elements' chains (`(−x)·(−y)` is `x·y` exactly: the bits of
   *        `−Im A·−Re B`). B's parts are a copy of its size, which a product of a few rows of A reads in place. The
   *        block is A's columns and B's rows from \p pc, B's columns from \p jc, A and B laid out as \p A and \p B say.
   */
  template <split_complex Z,
            typename B = b_rows,
            typename A = a_rows>
  void split_parts_block(std::size_t                 m,
                         std::size_t                 nb,
                         std::size_t                 kb,
                         std::size_t                 pc,
                         std::size_t                 jc,
                         const Z*                    a,
                         std::size_t                 lda,
                         const Z*                    b,
                         std::size_t                 ldb,
                         typename Z::value_type*     ar,
                         typename Z::value_type*     br,
                         typename Z::value_type*     cr)
  {
    using R = typename Z::value_type;
    parallel_for(m, kb, [&](std::size_t i) {
                   R* const row {ar + (i * 3 * kb)};
                   for (std::size_t p {0}; p < kb; ++p) {
                     const Z value {A::at(a, lda, i, pc + p)};
                     row[p]            = value.real();
                     row[kb + p]       = -value.imag();
                     row[(2 * kb) + p] = value.imag();
                   }
                 });
    parallel_for(kb, nb, [&](std::size_t p) {
                   R* const row {br + (p * 2 * nb)};
                   for (std::size_t j {0}; j < nb; ++j) {
                     const Z value {B::at(b, ldb, pc + p, jc + j)};
                     row[j]      = value.real();
                     row[nb + j] = value.imag();
                   }
                 });
    gemm(m, nb, kb, ar, 3 * kb, br, 2 * nb, cr, 2 * nb);                 // Re C += Re A·Re B
    gemm(m, nb, kb, ar + kb, 3 * kb, br + nb, 2 * nb, cr, 2 * nb);       // Re C += −Im A·Im B
    gemm(m, nb, kb, ar, 3 * kb, br + nb, 2 * nb, cr + nb, 2 * nb);       // Im C += Re A·Im B
    gemm(m, nb, kb, ar + (2 * kb), 3 * kb, br, 2 * nb, cr + nb, 2 * nb); // Im C += Im A·Re B
  }

  /*!
   * \brief One block of `gemm_split` (\ref split_parts_block's) by one real product of its expanded operands,
   *        `[Re C | Im C] += [Re A | −Im A] · [[Re B, Im B], [Im B, −Re B]]`: the same chains, B copied four times its
   *        size, the product as wide and as deep as the block's two.
   */
  template <split_complex Z,
            typename B = b_rows,
            typename A = a_rows>
  void split_expanded_block(std::size_t                 m,
                            std::size_t                 nb,
                            std::size_t                 kb,
                            std::size_t                 pc,
                            std::size_t                 jc,
                            const Z*                    a,
                            std::size_t                 lda,
                            const Z*                    b,
                            std::size_t                 ldb,
                            typename Z::value_type*     ar,
                            typename Z::value_type*     br,
                            typename Z::value_type*     cr)
  {
    using R = typename Z::value_type;
    parallel_for(m, kb, [&](std::size_t i) {
                   for (std::size_t p {0}; p < kb; ++p) {
                     const Z value {A::at(a, lda, i, pc + p)};
                     ar[(i * 2 * kb) + p]      = value.real();
                     ar[(i * 2 * kb) + kb + p] = -value.imag();
                   }
                 });
    parallel_for(kb, 2 * nb, [&](std::size_t p) {
                   R* const top {br + (p * 2 * nb)};
                   R* const bottom {br + ((kb + p) * 2 * nb)};
                   for (std::size_t j {0}; j < nb; ++j) {
                     const Z value {B::at(b, ldb, pc + p, jc + j)};
                     top[j]         = value.real();
                     top[nb + j]    = value.imag();
                     bottom[j]      = value.imag();
                     bottom[nb + j] = -value.real();
                   }
                 });
    gemm(m, 2 * nb, 2 * kb, ar, 2 * kb, br, 2 * nb, cr, 2 * nb);
  }

  /*!
   * \brief `C += A·B` for complex numbers through the real kernel, by blocks of \ref split_columns columns and
   *        \ref split_depth of depth, on the real path's units and threads (a scalar complex tile has none). Within a
   *        block, each element of C takes the products of the real parts of A in ascending order of the depth, then
   *        those of the imaginary parts: by four real products of the block's parts (\ref split_parts_block) or one of
   *        its expanded operands (\ref split_expanded_block), as \ref split_by_parts chooses, the same bits either way.
   *        A and B laid out as \p A and \p B say, read where they lie as the parts are copied.
   */
  template <split_complex Z,
            typename B = b_rows,
            typename A = a_rows>
  void gemm_split(std::size_t m,
                  std::size_t n,
                  std::size_t k,
                  const Z*    a,
                  std::size_t lda,
                  const Z*    b,
                  std::size_t ldb,
                  Z*          c,
                  std::size_t ldc)
  {
    using R = typename Z::value_type;
    const bool                  parts   {split_by_parts(m)};
    const std::size_t           widest  {std::min(n, split_columns)};
    const std::size_t           deepest {std::min(k, split_depth)};
    split_operands<R>&          kept    {split_storage<R>()};
    kept.a.resize(std::max(kept.a.size(), m * (parts ? 3 : 2) * deepest)); // grown only, written before they are read
    kept.b.resize(std::max(kept.b.size(), (parts ? 2 : 4) * deepest * widest));
    kept.c.resize(std::max(kept.c.size(), m * 2 * widest));
    R* const                    ar      {kept.a.data()};
    R* const                    br      {kept.b.data()};
    R* const                    cr      {kept.c.data()};
    for (std::size_t jc {0}; jc < n; jc += split_columns) {
      const std::size_t nb {std::min(split_columns, n - jc)};
      parallel_for(m, nb, [&](std::size_t i) {
                     for (std::size_t j {0}; j < nb; ++j) {
                       cr[(i * 2 * nb) + j]      = c[(i * ldc) + jc + j].real();
                       cr[(i * 2 * nb) + nb + j] = c[(i * ldc) + jc + j].imag();
                     }
                   });
      for (std::size_t pc {0}; pc < k; pc += split_depth) {
        const std::size_t kb {std::min(split_depth, k - pc)};
        if (parts) {
          split_parts_block<Z, B, A>(m, nb, kb, pc, jc, a, lda, b, ldb, ar, br, cr);
        }
        else {
          split_expanded_block<Z, B, A>(m, nb, kb, pc, jc, a, lda, b, ldb, ar, br, cr);
        }
      }
      parallel_for(m, nb, [&](std::size_t i) {
                     for (std::size_t j {0}; j < nb; ++j) {
                       c[(i * ldc) + jc + j] = Z {cr[(i * 2 * nb) + j], cr[(i * 2 * nb) + nb + j]};
                     }
                   });
    }
    for (buffer<R>* operand : {&kept.a, &kept.b, &kept.c}) {
      if (operand->size() > split_kept) {
        *operand = buffer<R> {};
      }
    }
  }

  //! \brief The fewest columns of a product \ref plain_loop_pays sends to the plain loop on the x86-64 tiles: there an
  //!        order-24 SVD, whose two products of 24 × 24 × 24 it took, ran 9 % slower (GCC 13, the same bits), though such
  //!        a product alone ran faster in the plain loop. On the NEON tile the small square products gain most (GCC 14,
  //!        one core: a product of order 24 to 64 −32 to −50 %, a QR −5 to −21 %).
  inline constexpr std::size_t plain_loop_least_width {64};

  /*!
   * \brief Whether a `double` product of \p m rows, \p n columns and depth \p k, past \ref gemm_rows's threshold,
   *        still runs faster in the plain loop than packed on the path in use: packing B's slivers for so few rows of A, or so short a depth,
   *        did not pay. One core, the plain loop's time over the packed product's: the NEON tile at a depth of 16 or
   *        less whatever the shape (0.5 to 0.6 up to 2000 × 2000), at 64 or less for 64 rows or fewer (0.4 to 0.9; the
   *        same under GCC 14 and on eight threads); the AVX2 tile for 16 rows or fewer to a depth of 64, or 32 rows to
   *        32 (0.2 to 0.8, six cores too), as wide as \ref plain_loop_least_width. The AMX's packing pays from 16
   *        rows; a product below that (`amx_outruns_plain_loop`) runs the NEON tile's rule, where it went packed on that tile
   *        (one M1 Pro core, 8 to 15 rows to a depth of 8 to 64: 0.34 to 0.74 of the time).
   */
  [[nodiscard]] inline bool plain_loop_pays(std::size_t m,
                                            std::size_t n,
                                            std::size_t k) noexcept
  {
    [[maybe_unused]] const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_NEON_COMPILED
    bool neon_tile                        {path == gemm_path::neon};
#  ifdef NUMERICAL_AMX_COMPILED
    neon_tile = neon_tile || (path == gemm_path::amx && !amx_outruns_plain_loop(m, n, k)); // the NEON tile's rule below
#  endif
    if (neon_tile) {
      return k <= 16 || (m <= 64 && k <= 64);
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (path == gemm_path::avx2 || path == gemm_path::avx512) {
      return n >= plain_loop_least_width && ((m <= 16 && k <= 64) || (m <= 32 && k <= 32));
    }
#endif
    (void)m, (void)n, (void)k;
    return false;
  }

  //! \brief \ref plain_loop_pays for a product of \p T: `double`'s and `float`'s, those it was measured for.
  template <typename T>
  [[nodiscard]] bool plain_loop_suits(std::size_t /*m*/,
                                      std::size_t /*n*/,
                                      std::size_t /*k*/) noexcept
  {
    return false;
  }

  //! \brief \ref plain_loop_pays for `double`.
  template <>
  [[nodiscard]] inline bool plain_loop_suits<double>(std::size_t m,
                                                     std::size_t n,
                                                     std::size_t k) noexcept
  {
    return plain_loop_pays(m, n, k);
  }

  /*!
   * \brief \ref plain_loop_pays for `float`: `double`'s rule, where the plain loop outran the packed tiles as for
   *        `double` (random products of its region: 140 on one M1 Pro core, 0.51 of the time, 0.52 on eight threads;
   *        89 on eight AVX2 cores, 0.75 and 0.68 under GCC, 0.88 and 0.80 under Clang, one thread then eight). The
   *        same bits.
   */
  template <>
  [[nodiscard]] inline bool plain_loop_suits<float>(std::size_t m,
                                                    std::size_t n,
                                                    std::size_t k) noexcept
  {
    return plain_loop_pays(m, n, k);
  }

  //! \brief A product past the plain loop: on the AMX or x86-64 tiles where \ref gemm_elsewhere takes it, else on
  //!        the vector tile.
  template <typename T>
  void gemm_large(std::size_t m,
                  std::size_t n,
                  std::size_t k,
                  const T*    a,
                  std::size_t lda,
                  const T*    b,
                  std::size_t ldb,
                  T*          c,
                  std::size_t ldc,
                  c_start     start = c_start::kept)
  {
    if (plain_loop_suits<T>(m, n, k)) { // the plain loop rounds as the tiles do: the same bits either way
      gemm_rows(m, n, k, a, lda, b, ldb, c, ldc, start);
      return;
    }
#ifdef NUMERICAL_NEON_COMPILED
    if (gemm_few_rows_arm64(m, n, k, a, lda, b, ldb, c, ldc, start)) { // the same bits
      return;
    }
#endif
    if (!gemm_elsewhere(m, n, k, a, lda, b, ldb, c, ldc, start)) {
      gemm_packed<vector_tile_kernel<T>, T>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
    }
  }

#ifdef NUMERICAL_X86_COMPILED
  //! \brief The x86-64 complex tile for \p Z: \p Double for complex `double`, \p Float for complex `float`.
  template <split_complex Z,
            typename Double,
            typename Float>
  using x86_complex_kernel = std::conditional_t<std::is_same_v<Z, std::complex<double>>, Double, Float>;
#endif

  //! \brief A complex product past the plain loop: on the vector tile on the portable path, whole complex products
  //!        summed in order; on the x86-64 complex tiles there; else (arm64) through the real kernel (`gemm_split`).
  //!        B and A laid out as \p B and \p A say; \p start what C holds (\ref c_start), the packed paths' to
  //!        settle, the split's C zeroed first.
  template <typename B,
            typename A,
            split_complex T>
  void gemm_large_complex(std::size_t m,
                          std::size_t n,
                          std::size_t k,
                          const T*    a,
                          std::size_t lda,
                          const T*    b,
                          std::size_t ldb,
                          T*          c,
                          std::size_t ldc,
                          c_start     start = c_start::kept)
  {
    const gemm_path path {gemm_path_current()};
    if (path == gemm_path::portable) {
      gemm_packed<vector_tile_kernel<T>, T, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return;
    }
#ifdef NUMERICAL_X86_COMPILED
    if (path == gemm_path::avx512) { // a complex tile of its own on the x86-64 units
      gemm_packed<x86_complex_kernel<T, avx512_complex_tile_kernel, avx512_complex_tile_kernel_f32>, T, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return;
    }
    if (path == gemm_path::avx2) {
      gemm_packed<x86_complex_kernel<T, avx2_complex_tile_kernel, avx2_complex_tile_kernel_f32>, T, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
      return;
    }
#endif
    if (start == c_start::zero) { // the split adds to C
      zero_c(c, ldc, m, n);
    }
    if (n * k <= split_narrow_area) {
      // A narrow product by blocks of rows on the threads, each block its own split: the real product of the
      // expanded parts, as narrow, weighed too little to take threads, and the copies of the parts took none (one
      // M1 Pro, eight threads: 4000 × 4 by 4 × 8 65 → 36 µs, 2000 × 16 by 16 × 16 72 → 33; GCC 14 115 → 61). Each
      // element the same: a product cut by its rows is (gemm's guarantee).
      const std::size_t row_work {((4 * n * k) / vector_speedup) + (memory_element_weight * 2 * (n + k))};
      const std::size_t threads  {parallel_threads(m, row_work)};
      if (threads > 1) {
        const std::size_t rows   {((((m + threads) - 1) / threads) + (narrow_group - 1)) / narrow_group * narrow_group};
        const std::size_t blocks {((m + rows) - 1) / rows};
        parallel_for(blocks, work_per_thread, [&](std::size_t block) {
                       const std::size_t r0 {block * rows};
                       gemm_split<T, B, A>(std::min(rows, m - r0), n, k, &A::at(a, lda, r0, 0), lda, b, ldb, c + (r0 * ldc), ldc);
                     });
        return;
      }
    }
    gemm_split<T, B, A>(m, n, k, a, lda, b, ldb, c, ldc);
  }

  //! \brief \ref gemm_large_complex of row-major operands.
  template <split_complex T>
  void gemm_large(std::size_t m,
                  std::size_t n,
                  std::size_t k,
                  const T*    a,
                  std::size_t lda,
                  const T*    b,
                  std::size_t ldb,
                  T*          c,
                  std::size_t ldc,
                  c_start     start = c_start::kept)
  {
    gemm_large_complex<b_rows, a_rows>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  /*!
   * \brief Whether \ref gemm runs a complex product of \p m rows, B `k × n`, a few rows at a time with B read by rows
   *        (`few_rows_complex_x86`, `few_rows_complex_neon`), on a path past the portable one.
   */
  [[nodiscard]] inline bool few_complex_rows([[maybe_unused]] std::size_t m,
                                             [[maybe_unused]] std::size_t n,
                                             [[maybe_unused]] std::size_t k) noexcept
  {
    if (m == 0 || n == 0 || k == 0) {
      return false;
    }
#if defined(NUMERICAL_X86_COMPILED)
    const gemm_path path {gemm_path_current()};
    return (m <= 2 || (m <= narrow_group && k * n >= few_rows_complex_least)) && (path == gemm_path::avx2 || path == gemm_path::avx512);
#elif defined(NUMERICAL_NEON_COMPILED)
    return m <= 2;
#else
    return false;
#endif
  }

#ifdef NUMERICAL_NEON_COMPILED
  /*!
   * \brief Whether \ref gemm runs a complex product of \p m rows (three or more) by \p n columns by \ref
   *        narrow_complex_neon: up to eight columns, and past \ref split_parts_rows rows on the AMX path up to four, where
   *        `gemm_split`'s one product of the expanded parts runs well on the AMX. M1 Pro, one core, against `gemm_split`
   *        (complex `double` and `float`, 3 to 1000 rows by 1 to 8 columns, a depth of 4 to 1000): up to 64 rows 0.2 to
   *        0.9 of the time (4 × 1000 by 1000 × 4 11.9 → 4.9 µs on the AMX path, 8.8 → 3.7 on the NEON path), past them
   *        0.5 to 1.0 on the NEON path and to four columns on the AMX path (1000 × 4 by 4 × 4 11.2 → 7.5 µs), where the
   *        AMX path's products of eight columns took 1.1 to 1.8 times as long; eight threads alike.
   */
  [[nodiscard]] inline bool narrow_complex_neon_suits(std::size_t m,
                                                      std::size_t n) noexcept
  {
#  ifdef NUMERICAL_AMX_COMPILED
    if (m > split_parts_rows && gemm_path_current() == gemm_path::amx) {
      return n <= 4;
    }
#  endif
    (void)m;
    return n <= 8;
  }

#endif

  /*!
   * \brief `C += A·B`, every element of C summed in ascending order of the depth.
   *
   * Products of fewer than \ref gemm_packed_threshold multiply-adds, or shallower than \ref gemm_min_depth, run
   * \ref gemm_rows. The rest run packed (\ref gemm_packed). A `double` product runs on the AMX where it is in use
   * and suits the product (`amx_suits`), else on the NEON or AVX tiles: each element a chain of fused
   * multiply-adds; a `float` one on the NEON tile on arm64's NEON and AMX paths. On the portable path either runs on the vector tile, which rounds `c + a·b` as the compiler does:
   * each product before its sum with contraction off, as the plain loop then does; fused under Clang's
   * -ffp-contract=on, as the plain loop then is; under GCC's, apart, where the plain loop's scalar statement is
   * fused. Every element is summed in ascending order of the depth on any number of threads. Complex numbers on the x86-64
   * paths run on their complex tiles (`avx2_full_tile_c64`, `avx512_full_tile_c64` and their `_c32` for `float`), a B
   * of a few columns by their chains in place (`narrow_complex_x86`), a few rows of A by them streaming B
   * (`few_rows_complex_x86`);
   * past the portable path on arm64, through the real kernel (`gemm_split`), one or two rows of A by its chains row
   * by row (`few_rows_complex_neon`), a B of a few columns by them several rows at a time (`narrow_complex_neon`).
   * Either is the same on
   * any number of threads too, but no longer the plain loop's to the bit: so past the portable path a complex
   * product of any shape runs there, and each element of C is the same whatever the shape of the product it falls
   * in. A caller that splits its columns by the threads (an LU inverse's slices) then has the same bits on any
   * number of them, where a slice narrow enough for the plain loop rounded its complex products otherwise.
   *
   * \param[in]     m,n,k       The shapes: A is `m×k`, B `k×n`, C `m×n`, all row-major.
   * \param[in]     a,lda,b,ldb The operands and the distance between their rows.
   * \param[in,out] c,ldc       The result and the distance between its rows (C may be a block of a
   *                             larger matrix that A and B do not overlap).
   * \param[in]     start       What C holds (\ref c_start): with \c c_start::zero, `C = A·B`, the same bits as C
   *                             zeroed then this product, each part of C zeroed by the thread that computes it.
   * A zero `m` or `n` leaves C as it is; a zero `k` too, or zeroes it with \c c_start::zero.
   */
  template <typename T>
  void gemm(std::size_t m,
            std::size_t n,
            std::size_t k,
            const T*    a,
            std::size_t lda,
            const T*    b,
            std::size_t ldb,
            T*          c,
            std::size_t ldc,
            c_start     start)
  {
    if constexpr (split_complex<T>) {
      if (gemm_path_current() != gemm_path::portable) {
#ifdef NUMERICAL_X86_COMPILED
        if (const gemm_path path {gemm_path_current()};
            m != 0 && k != 0 && n != 0 && narrow_complex_suits(n) && (path == gemm_path::avx2 || path == gemm_path::avx512)) {
          narrow_complex_x86(m, n, k, a, lda, b, ldb, c, ldc, start); // a few columns of C by the tile's chains, in place
          return;
        }
        if (few_complex_rows(m, n, k)) {
          static_assert(narrow_group == 4, "the switch below names each count of rows up to narrow_group");
          switch (m) { // a few rows, B's rows streamed by chunks of columns on the threads: the tile's bits
            case 1: few_rows_complex_x86<1>(n, k, a, lda, b, ldb, c, ldc, start); return;
            case 2: few_rows_complex_x86<2>(n, k, a, lda, b, ldb, c, ldc, start); return;
            case 3: few_rows_complex_x86<3>(n, k, a, lda, b, ldb, c, ldc, start); return;
            default: few_rows_complex_x86<4>(n, k, a, lda, b, ldb, c, ldc, start); return;
          }
        }
#endif
#ifdef NUMERICAL_NEON_COMPILED
        if (few_complex_rows(m, n, k)) { // one or two rows, each by gemm_split's chains: its bits
          few_rows_complex_neon(m, n, k, a, lda, b, ldb, c, ldc, start);
          return;
        }
        if (m != 0 && k != 0 && n != 0 && narrow_complex_neon_suits(m, n)) { // gemm_split's chains, several rows at once
          narrow_complex_neon(m, n, k, a, lda, b, ldb, c, ldc, start);
          return;
        }
#endif
        if (m != 0 && n != 0 && k != 0) {
          gemm_large(m, n, k, a, lda, b, ldb, c, ldc, start);
        }
        else if (start == c_start::zero) {
          zero_c(c, ldc, m, n);
        }
        return;
      }
    }
#ifdef NUMERICAL_X86_COMPILED
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
      if (const gemm_path path {gemm_path_current()};
          m != 0 && m <= narrow_group && n > gemm_rows_columns && k != 0 && (path == gemm_path::avx2 || path == gemm_path::avx512)) {
        static_assert(narrow_group == 4, "the switch below names each count of rows up to narrow_group");
        switch (m) { // a few rows, by blocks of columns on the threads: the same bits
          case 1: few_rows_x86<1>(n, k, a, lda, b, ldb, c, ldc, start); return;
          case 2: few_rows_x86<2>(n, k, a, lda, b, ldb, c, ldc, start); return;
          case 3: few_rows_x86<3>(n, k, a, lda, b, ldb, c, ldc, start); return;
          default: few_rows_x86<4>(n, k, a, lda, b, ldb, c, ldc, start); return;
        }
      }
    }
#endif
    if (by_rows(m, n, k)) { // narrow, or small: by rows, the same bits
      gemm_rows(m, n, k, a, lda, b, ldb, c, ldc, start);
      return;
    }
    if (k < gemm_min_depth || m * n < ((gemm_packed_threshold + k) - 1) / k) {
      gemm_rows(m, n, k, a, lda, b, ldb, c, ldc, start);
      return;
    }
    gemm_large(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  //! \brief A `double` product past the plain loop, B and A laid out as \p B and \p A say (\ref gemm_layouts).
  template <typename B,
            typename A>
  void gemm_large_layouts(std::size_t   m,
                          std::size_t   n,
                          std::size_t   k,
                          const double* a,
                          std::size_t   lda,
                          const double* b,
                          std::size_t   ldb,
                          double*       c,
                          std::size_t   ldc,
                          c_start       start)
  {
    if (!gemm_double_elsewhere<B, A>(m, n, k, a, lda, b, ldb, c, ldc, start)) {
      gemm_packed<vector_tile_kernel<double>, double, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
    }
  }

  //! \brief A `float` product past the plain loop, B and A laid out as \p B and \p A say (\ref gemm_layouts).
  template <typename B,
            typename A>
  void gemm_large_layouts(std::size_t  m,
                          std::size_t  n,
                          std::size_t  k,
                          const float* a,
                          std::size_t  lda,
                          const float* b,
                          std::size_t  ldb,
                          float*       c,
                          std::size_t  ldc,
                          c_start      start)
  {
    if (!gemm_float_elsewhere<B, A>(m, n, k, a, lda, b, ldb, c, ldc, start)) {
      gemm_packed<vector_tile_kernel<float>, float, B, A>(m, n, k, a, lda, b, ldb, c, ldc, nullptr, start);
    }
  }

  //! \brief A complex product past the plain loop, B and A laid out as \p B and \p A say (\ref gemm_layouts).
  template <typename B,
            typename A,
            split_complex T>
  void gemm_large_layouts(std::size_t m,
                          std::size_t n,
                          std::size_t k,
                          const T*    a,
                          std::size_t lda,
                          const T*    b,
                          std::size_t ldb,
                          T*          c,
                          std::size_t ldc,
                          c_start     start)
  {
    gemm_large_complex<B, A>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  /*!
   * \brief \ref gemm with either operand given as its transpose (\p A: \ref a_rows or \ref a_transposed, \p B:
   *        \ref b_rows or \ref b_transposed), so that a product by a transpose (a `syrk`'s `P Pᵀ`, BLAS's `transa` and
   *        `transb`, a NumPy array in Fortran order) needs no copy of it. The tiles are \ref gemm's, the operands
   *        packed (or, through `gemm_split`, copied into their parts) from where they lie, and so are the bits; a
   *        product \ref gemm runs in the plain loop copies a transposed operand row-major and runs there, small as it
   *        is. \p start says what C holds (\ref c_start), passed on to the route as \ref gemm passes it: C zeroed
   *        apart first cost a pass over it, as long as the product's own at a shallow depth (1000 × 1000 by depth 4,
   *        one arm64 thread: 307 µs copying the transpose for \ref gemm, 402 read in place).
   */
  template <typename A,
            typename B,
            typename T>
  void gemm_layouts(std::size_t m,
                    std::size_t n,
                    std::size_t k,
                    const T*    a,
                    std::size_t lda,
                    const T*    b,
                    std::size_t ldb,
                    T*          c,
                    std::size_t ldc,
                    c_start     start = c_start::kept)
  {
    if constexpr (split_complex<T>) {
      if (gemm_path_current() != gemm_path::portable) {
#ifdef NUMERICAL_NEON_COMPILED
        if (few_complex_rows(m, n, k)) {
          // gemm's route, which reads B by rows, on copies: two rows of complex128 by a transpose of order 256 took
          // 196 µs read in place, 116 copied (one arm64 core). The x86-64 tiles read it in place faster than it is
          // copied (one AVX-512 core, the same product 84 against 153 µs).
          buffer<T>      a_rows_copy;
          buffer<T>      b_rows_copy;
          std::size_t    a_ld  {};
          std::size_t    b_ld  {};
          const T* const left  {A::rows_of(a, lda, m, k, a_rows_copy, a_ld)};
          const T* const right {B::rows_of(b, ldb, k, n, b_rows_copy, b_ld)};
          gemm(m, n, k, left, a_ld, right, b_ld, c, ldc, start);
          return;
        }
#endif
        if (m != 0 && n != 0 && k != 0) {
          gemm_large_complex<B, A>(m, n, k, a, lda, b, ldb, c, ldc, start);
        }
        else if (start == c_start::zero) {
          zero_c(c, ldc, m, n);
        }
        return;
      }
    }
    // The plain loop where gemm runs it (by_rows too), the same route whatever the contraction: under GCC's default
    // -ffp-contract=fast the portable path's vector tile and the plain loop round apart, and four rows of complex128
    // by a transpose had other bits than by its copy.
    if (by_rows(m, n, k) || k < gemm_min_depth || m * n < ((gemm_packed_threshold + k) - 1) / k) {
      buffer<T>      a_rows_copy;
      buffer<T>      b_rows_copy;
      std::size_t    a_ld  {};
      std::size_t    b_ld  {};
      const T* const left  {A::rows_of(a, lda, m, k, a_rows_copy, a_ld)};
      const T* const right {B::rows_of(b, ldb, k, n, b_rows_copy, b_ld)};
      gemm_rows(m, n, k, left, a_ld, right, b_ld, c, ldc, start);
      return;
    }
    gemm_large_layouts<B, A>(m, n, k, a, lda, b, ldb, c, ldc, start);
  }

  //! \brief \ref gemm_layouts with B given as `Bᵀ` (\p bt, `n × k`, \p ldbt apart).
  template <typename T>
  void gemm_bt(std::size_t m,
               std::size_t n,
               std::size_t k,
               const T*    a,
               std::size_t lda,
               const T*    bt,
               std::size_t ldbt,
               T*          c,
               std::size_t ldc,
               c_start     start = c_start::kept)
  {
    gemm_layouts<a_rows, b_transposed>(m, n, k, a, lda, bt, ldbt, c, ldc, start);
  }

  //! \brief \ref gemm_layouts with A given as `Aᵀ` (\p at, `k × m`, \p ldat apart).
  template <typename T>
  void gemm_at(std::size_t m,
               std::size_t n,
               std::size_t k,
               const T*    at,
               std::size_t ldat,
               const T*    b,
               std::size_t ldb,
               T*          c,
               std::size_t ldc,
               c_start     start = c_start::kept)
  {
    gemm_layouts<a_transposed, b_rows>(m, n, k, at, ldat, b, ldb, c, ldc, start);
  }

  //! \brief \ref gemm_layouts with both operands given as their transposes.
  template <typename T>
  void gemm_atbt(std::size_t m,
                 std::size_t n,
                 std::size_t k,
                 const T*    at,
                 std::size_t ldat,
                 const T*    bt,
                 std::size_t ldbt,
                 T*          c,
                 std::size_t ldc,
                 c_start     start = c_start::kept)
  {
    gemm_layouts<a_transposed, b_transposed>(m, n, k, at, ldat, bt, ldbt, c, ldc, start);
  }

  //! \brief The tile a product's left operand is packed for (\ref numerical::detail::pack_left): \c plain where it is not packed.
  enum class left_kernel : unsigned char
  {
    plain,  //!< \ref gemm_rows, or a scalar whose products are not shared: A is read in place.
    vector, //!< The portable path's vector tile.
    neon,   //!< The NEON tile.
    amx,    //!< The AMX tile.
    avx512, //!< The AVX-512 tile.
    avx2,   //!< The AVX2 tile.
    rounded //!< The AVX2 tile of the reproducible mode.
  };

  //! \brief A left operand packed once for several products by it (an LU's −L₂₁ against blocks of its U₁₂): the tile
  //!        chosen and A packed for it (\ref gemm_packed's layout of one panel), or A to read in place (\c plain).
  template <typename T>
  struct packed_left
  {
    left_kernel kernel;  //!< The tile.
    std::size_t m;       //!< A's rows.
    std::size_t k;       //!< A's columns, the depth.
    const T*    a;       //!< A, row-major.
    std::size_t lda;     //!< A's row distance.
    const T*    packed;  //!< A packed for the tile (null where \c plain).
    std::size_t granule; //!< The rows of the tile's slivers: a block of rows from a multiple of it reads the packing.
  };

  //! \brief The `m × k` \p a read in place by \ref gemm_with, unpacked: each product packs it as \ref gemm does.
  template <typename T>
  [[nodiscard]] packed_left<T> read_in_place(std::size_t m,
                                             std::size_t k,
                                             const T*    a,
                                             std::size_t lda) noexcept
  {
    return packed_left<T> {.kernel = left_kernel::plain, .m = m, .k = k, .a = a, .lda = lda, .packed = nullptr, .granule = 1};
  }

  /*!
   * \brief The rows `[r0, r0 + rows)` of \p left, \p r0 a multiple of `left.granule`: their slivers in its packing, or
   *        their rows of A in place.
   */
  template <typename T>
  [[nodiscard]] packed_left<T> left_rows(const packed_left<T>& left,
                                         std::size_t           r0,
                                         std::size_t           rows) noexcept
  {
    packed_left<T> part {left};
    part.m      = rows;
    part.a      = left.a + (r0 * left.lda);
    part.packed = left.packed == nullptr ? nullptr : left.packed + (r0 * left.k);
    return part;
  }

  //! \brief The tile \ref gemm runs a product of \p m × \p n by depth \p k on, for a left operand packed once for many
  //!        products: \c plain for a scalar other than `double` (written as an overload per scalar, as `conj_of`).
  template <typename T>
  [[nodiscard]] left_kernel left_kernel_for(std::size_t /*m*/,
                                            std::size_t /*n*/,
                                            std::size_t /*k*/) noexcept
  {
    return left_kernel::plain;
  }

  //! \brief \ref left_kernel_for a `double` product: past \ref gemm_rows, as \ref gemm_elsewhere chooses, of a depth
  //!        of one panel; \c plain otherwise.
  template <>
  [[nodiscard]] inline left_kernel left_kernel_for<double>(std::size_t m,
                                                           std::size_t n,
                                                           std::size_t k) noexcept
  {
    if (k < gemm_min_depth || m * n < ((gemm_packed_threshold + k) - 1) / k || k > gemm_kc) {
      return left_kernel::plain;
    }
    const gemm_path path {gemm_path_current()};
#ifdef NUMERICAL_AMX_COMPILED
    if (path == gemm_path::amx && amx_suits(m, n, k)) {
      return left_kernel::amx;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (path == gemm_path::neon || path == gemm_path::amx) {
      return left_kernel::neon;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (path == gemm_path::avx512) {
      return left_kernel::avx512;
    }
    if (path == gemm_path::avx2) {
      return left_kernel::avx2;
    }
    if (rounds_on_avx2()) {
      return left_kernel::rounded;
    }
#endif
    (void)path;
    return left_kernel::vector;
  }

  //! \brief A packed for \p Kernel into \p storage, in parallel by its blocks of rows, as \ref gemm_packed packs it.
  template <typename Kernel,
            typename T>
  [[nodiscard]] const T* pack_left_for(std::size_t m,
                                       std::size_t k,
                                       const T*    a,
                                       std::size_t lda,
                                       buffer<T>&  storage)
  {
    const std::size_t a_rows {((m + Kernel::mr) - 1) / Kernel::mr * Kernel::mr};
    storage.resize(std::max(storage.size(), (a_rows * k) + (packed_line / sizeof(T)) + 1));
    T* const          out    {line_aligned(storage.data())};
    const std::size_t blocks {((m + Kernel::block_rows) - 1) / Kernel::block_rows};
    parallel_for(blocks, Kernel::block_rows * k * gemm_kernel_speedup / Kernel::speedup, [&](std::size_t block) {
                   const std::size_t ic {block * Kernel::block_rows};
                   Kernel::pack_a(a + (ic * lda), lda, std::min(Kernel::block_rows, m - ic), k, out + (ic * k));
                 });
    return out;
  }

  /*!
   * \brief The `m × k` \p a packed once for products with it of about \p n columns each (\ref gemm_with), in
   *        \p storage (grown as needed, kept by the caller from one call to the next): on the tile \ref gemm would
   *        choose for `m × n × k`. A scalar other than `double` (here), a depth of more than one panel, or a product
   *        \ref gemm_rows takes, leaves A to be read in place.
   */
  template <typename T>
  [[nodiscard]] packed_left<T> pack_left(std::size_t m,
                                         std::size_t /*n*/,
                                         std::size_t k,
                                         const T*    a,
                                         std::size_t lda,
                                         buffer<T>&  /*storage*/)
  {
    return read_in_place(m, k, a, lda);
  }

  //! \brief \ref pack_left for `double`, on the tile \ref left_kernel_for chooses.
  template <>
  [[nodiscard]] inline packed_left<double> pack_left<double>(std::size_t       m,
                                                             std::size_t       n,
                                                             std::size_t       k,
                                                             const double*     a,
                                                             std::size_t       lda,
                                                             buffer<double>&   storage)
  {
    packed_left<double> left {.kernel = left_kernel_for<double>(m, n, k), .m = m, .k = k, .a = a, .lda = lda, .packed = nullptr, .granule = 1};
#ifdef NUMERICAL_AMX_COMPILED
    if (left.kernel == left_kernel::amx) {
      left.packed  = pack_left_for<amx_tile_kernel>(m, k, a, lda, storage);
      left.granule = amx_tile_kernel::mr;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (left.kernel == left_kernel::neon) {
      left.packed  = pack_left_for<neon_tile_kernel<double>>(m, k, a, lda, storage);
      left.granule = neon_tile_kernel<double>::mr;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (left.kernel == left_kernel::avx512) {
      left.packed  = pack_left_for<avx512_tile_kernel>(m, k, a, lda, storage);
      left.granule = avx512_tile_kernel::mr;
    }
    if (left.kernel == left_kernel::avx2) {
      left.packed  = pack_left_for<avx2_tile_kernel>(m, k, a, lda, storage);
      left.granule = avx2_tile_kernel::mr;
    }
    if (left.kernel == left_kernel::rounded) {
      left.packed  = pack_left_for<avx2_rounded_kernel<double>>(m, k, a, lda, storage);
      left.granule = avx2_rounded_kernel<double>::mr;
    }
#endif
    if (left.kernel == left_kernel::vector) {
      left.packed  = pack_left_for<vector_tile_kernel<double>>(m, k, a, lda, storage);
      left.granule = vector_tile_kernel<double>::mr;
    }
    return left;
  }

  /*!
   * \brief `C += A·B` for the packed \p left (\ref pack_left) and the `k × n` \p b, as \ref gemm computes it, A read
   *        in place here, for a scalar other than `double`.
   */
  template <typename T>
  void gemm_with(const packed_left<T>& left,
                 std::size_t           n,
                 const T*              b,
                 std::size_t           ldb,
                 T*                    c,
                 std::size_t           ldc)
  {
    gemm(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc);
  }

  /*!
   * \brief \ref gemm_with for `double`: on the tile A was packed for, A read from its packing, where \ref gemm would
   *        choose that tile for this \p n; else as \ref gemm. Either way \ref gemm's tiles and order of summation,
   *        its bits.
   */
  template <>
  inline void gemm_with<double>(const packed_left<double>& left,
                                std::size_t                n,
                                const double*              b,
                                std::size_t                ldb,
                                double*                    c,
                                std::size_t                ldc)
  {
    if (left.kernel == left_kernel::plain || left_kernel_for<double>(left.m, n, left.k) != left.kernel) {
      gemm(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc);
      return;
    }
#ifdef NUMERICAL_AMX_COMPILED
    if (left.kernel == left_kernel::amx) {
      gemm_packed<amx_tile_kernel>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
      return;
    }
#endif
#ifdef NUMERICAL_NEON_COMPILED
    if (left.kernel == left_kernel::neon) {
      gemm_packed<neon_tile_kernel<double>>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
      return;
    }
#endif
#ifdef NUMERICAL_X86_COMPILED
    if (left.kernel == left_kernel::avx512) {
      gemm_packed<avx512_tile_kernel>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
      return;
    }
    if (left.kernel == left_kernel::avx2) {
      gemm_packed<avx2_tile_kernel>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
      return;
    }
    if (left.kernel == left_kernel::rounded) {
      gemm_packed<avx2_rounded_kernel<double>>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
      return;
    }
#endif
    gemm_packed<vector_tile_kernel<double>>(left.m, n, left.k, left.a, left.lda, b, ldb, c, ldc, left.packed);
  }

  //! \brief The elements of one partial sum of `chunked_dot`: fixed, so the sum does not depend on the threads.
  inline constexpr std::size_t dot_chunk {std::size_t {1} << 14U};

  /*!
   * \brief The work \ref chunked_dot weighs one of its \p chunks chunks, in multiply-adds for `parallel_for`'s split:
   *        four an element, each a read of memory's pace, where one kept the product on one thread to 131 072 elements
   *        (M1 Pro, 10⁵ elements: 19.6 → 13.2 µs); one an element under three chunks, whose split cost more than it saved
   *        (20 000 elements: 4.5 → 5.6 µs).
   */
  [[nodiscard]] constexpr std::size_t dot_chunk_weight(std::size_t chunks) noexcept
  {
    return chunks > 2 ? 4 * dot_chunk : dot_chunk;
  }

  /*!
   * \brief `Σ a[i] · b[i]` for a plain dot product: chunks of \ref dot_chunk elements in parallel, each by \p dot,
   *        \ref dot_product below (several vector accumulators, on the widest x86-64 units for `double`), their sums
   *        added in the chunks' order. The same on any number of threads; in the last bits, not the ascending
   *        sum, which waits on each addition before the next (ten times slower at 100 000 elements).
   */
  template <typename T,
            typename Dot>
  [[nodiscard]] T chunked_dot(const T*    a,
                              const T*    b,
                              std::size_t count,
                              const Dot&  dot)
  {
    const std::size_t chunks {(count + dot_chunk - 1) / dot_chunk};
    if (chunks <= 1) {
      return dot(a, b, count);
    }
    buffer<T> partial(chunks);
    parallel_for(chunks, dot_chunk_weight(chunks), [&](std::size_t c) {
                   const std::size_t first {c * dot_chunk};
                   partial[c] = dot(a + first, b + first, std::min(dot_chunk, count - first));
                 });
    T total {};
    for (const T& sum : partial) {
      total += sum;
    }
    return total;
  }

  //! \brief `Σ a[i] · b[i]`: \ref chunked_dot of each chunk by \ref dot_product.
  template <typename T>
  [[nodiscard]] T chunked_dot(const T*    a,
                              const T*    b,
                              std::size_t count)
  {
    return chunked_dot(a, b, count, [](const T* x, const T* y, std::size_t n) { return dot_product(x, y, n); });
  }

  //! \brief `Σ conj(a[i]) · b[i]` (`zdotc`): \ref chunked_dot of each chunk by \ref conjugate_dot_product, without a
  //!        conjugated copy of \p a.
  template <typename T>
  [[nodiscard]] T chunked_conjugate_dot(const T*    a,
                                        const T*    b,
                                        std::size_t count)
  {
    return chunked_dot(a, b, count, [](const T* x, const T* y, std::size_t n) { return conjugate_dot_product(x, y, n); });
  }

  //! \brief The real multiply-adds one multiply-add of `T` weighs: 1 for a real number.
  template <typename T>
  inline constexpr std::size_t multiply_add_weight {1};

  //! \brief \ref multiply_add_weight of `std::complex<double>`: four real multiply-adds.
  template <>
  inline constexpr std::size_t multiply_add_weight<std::complex<double>> {4};

  //! \brief \ref multiply_add_weight of `std::complex<float>`: four real multiply-adds.
  template <>
  inline constexpr std::size_t multiply_add_weight<std::complex<float>> {4};

  //! \brief The rows a thread takes of a matrix times a vector (\ref matrix_times_vector).
  inline constexpr std::size_t row_group {64};

  /*!
   * \brief The weight of a matrix element in \ref matrix_times_vector's share of the threads, beside its multiply-add:
   *        each element read once, the product the memory's, so more threads read it. On x86-64, 4: six AVX2 cores,
   *        a `double` matrix of 1000 × 100 times a vector 19.1 → 6.6 µs, 256 × 256 10.6 → 5.2, a complex one of 671 × 36
   *        16.4 → 6.1, 539 × 68 14.3 → 9.8, the smallest the same. On arm64, 1: the M1 Pro's complex products took
   *        longer on more threads (100 × 100 3.1 → 7.0 µs), its `double` ones the same.
   */
#ifdef NUMERICAL_X86_COMPILED
  inline constexpr std::size_t matrix_vector_weight {4};
#else
  inline constexpr std::size_t matrix_vector_weight {1};
#endif

#ifdef NUMERICAL_AMX_COMPILED
  //! \brief The fewest elements of a `double` matrix the AMX multiplies by a vector: below, the matrix sits in the L1
  //!        cache and the NEON rows are faster (one M1 core, order 128: 1.4 µs, on the AMX 2.2; order 192: 4.7, 3.7).
  inline constexpr std::size_t amx_dot_least {std::size_t {1} << 15U};

  //! \brief The elements of a `double` matrix past which the AMX no longer multiplies it by a vector: the NEON rows
  //!        on several threads take it there (M1 Pro, from Python, order 512: 20 µs either way; order 1024 on four
  //!        threads' AMX, two a cluster, 53 to 61 µs, on the NEON rows 45).
  inline constexpr std::size_t amx_dot_most {std::size_t {1} << 18U};
#endif

  /*!
   * \brief `y = A x` for the row-major `rows × cols` \p a, its rows \p lda apart: each element the dot product of its row with \p x, as
   *        \ref chunked_dot sums it (a row of a chunk or less is one \ref dot_product), the rows in parallel by
   *        groups (\ref row_dots, which share each load of \p x). The same on any number of threads. A `double`
   *        matrix of `amx_dot_least` elements to fewer than `amx_dot_most`, on the AMX path, runs on the AMX
   *        (`amx_dot_rows_f64`): each element then its eight lanes of fused multiply-adds, added in order.
   */
  template <typename T>
  void matrix_times_vector(const T*    a,
                           std::size_t lda,
                           std::size_t rows,
                           std::size_t cols,
                           const T*    x,
                           T*          y)
  {
#ifdef NUMERICAL_AMX_COMPILED
    if constexpr (std::is_same_v<T, double>) {
      const std::size_t elements {rows * cols};
      if (cols <= dot_chunk && elements >= amx_dot_least && elements < amx_dot_most && gemm_path_current() == gemm_path::amx) {
        const amx_session on {}; // on the caller alone
        amx_dot_rows_f64(a, lda, rows, x, cols, y);
        return;
      }
    }
#endif
    if (cols > dot_chunk) {   // rows longer than a chunk: chunked_dot's partial sums
      parallel_for(rows, cols, [&](std::size_t r) { y[r] = chunked_dot(a + (r * lda), x, cols); });
      return;
    }
    // A complex multiply-add weighs four real ones. Groups of fewer rows where the matrix has too few for each thread
    // to take some (189 rows of 64 were three groups: six AVX2 cores' L3 read by one, a complex matrix of 189 × 206
    // times a vector 24 µs); each row its own dot product whatever the grouping, so the same bits.
    constexpr std::size_t weight {multiply_add_weight<T> * matrix_vector_weight};
    const std::size_t     group  {std::clamp<std::size_t>(rows / (4 * max_threads()), 8, row_group)};
    parallel_for((rows + group - 1) / group, group * cols * weight, [&](std::size_t g) {
                   const std::size_t first {g * group};
                   row_dots(a + (first * lda), lda, std::min(group, rows - first), x, cols, y + first);
                 });
  }

  //! \brief The rows of a column-major matrix \ref columns_times_vector takes at once: their partial sums (32 KB on any
  //!        path) stay in the L1 cache, and a matrix of a few hundred rows still makes a block for each core (six AVX2
  //!        cores, 500 × 500 by a vector: 33 µs in two blocks of 256 rows, 19.6 in four of 128).
  inline constexpr std::size_t column_rows {128};

#ifdef NUMERICAL_X86_COMPILED
  //! \brief The fewest columns the complex \ref columns_times_vector reads in place on the x86-64 AVX paths: fewer,
  //!        each row's few elements a stride apart cost more than a copy of the transpose by tiles and its rows'
  //!        product, the same bits (one AVX2 core, complex128 243 × 5: 3.95 µs in place, 2.19 copied; 831 × 6 12.5,
  //!        8.1; from Python 5.6 → 3.7 and 14.9 → 10.9). From eight the columns in place were faster (complex128
  //!        500 × 16: 10.8, 11.5). Real matrices gained nothing from Python (`double` 243 × 5: 2.0 µs, 2.3 copied).
  inline constexpr std::size_t columns_least {8};
#endif

  /*!
   * \brief `amx_dot_rows_f64`'s sums of the \p rows rows of the column-major \p a (column `j` at `a + j · lda`)
   *        without the AMX: lane `j mod 8` of each row its fused multiply-adds in ascending order of `j`, a column at a
   *        time over the rows together, then its lanes added from 0 to 7. The same bits, from a transpose where it
   *        lies.
   */
  inline void columns_amx_lanes(const double* a,
                                std::size_t   lda,
                                std::size_t   rows,
                                std::size_t   cols,
                                const double* x,
                                double*       y)
  {
    constexpr std::size_t lanes {8}; // a Z row's
    buffer<double>        sums(lanes * rows, 0.0);
    for (std::size_t j {0}; j < cols; ++j) {
      double* const       lane   {sums.data() + ((j % lanes) * rows)};
      const double* const column {a + (j * lda)};
      const double        factor {x[j]};
      for (std::size_t r {0}; r < rows; ++r) {
        lane[r] = std::fma(column[r], factor, lane[r]);
      }
    }
    for (std::size_t r {0}; r < rows; ++r) {
      double sum {sums[r]};
      for (std::size_t l {1}; l < lanes; ++l) {
        sum += sums[(l * rows) + r];
      }
      y[r] = sum;
    }
  }

  /*!
   * \brief `y = A x` for the column-major `rows × cols` \p a (column `j` at `a + j · lda`; NumPy's `a.T`, a transposed
   *        operand) on the x86-64 units: each element the bits \ref matrix_times_vector gives its C-ordered copy
   *        (`avx2_dot`'s or `avx512_dot`'s sum of its row), from the partial sums those kernels keep, updated a column
   *        at a time over the rows together (`avx2_column_partials`), then finished as the kernels finish a row; blocks
   *        of \ref column_rows rows among the threads. The copy NumPy made of the transpose first cost more than the
   *        product (500 × 500: 170 µs of 213). `float` likewise, from the partial sums of its own kernels (32 on AVX2,
   *        64 on AVX-512). Elsewhere (GCC and Clang) from the portable vectors' partials (`columns_row_dots`), as
   *        their row_dots sums a row; where the row-major product takes the AMX, from its lanes
   *        (\ref columns_amx_lanes), in place of a copy of the transpose (400 × 400: 22 µs against 68, M1 Pro).
   *        \return False, nothing written, on x86-64's portable path, under another compiler, or for rows longer than a chunk
   *        (\ref chunked_dot sums them otherwise).
   */
  template <typename T>
  requires std::is_same_v<T, double> || std::is_same_v<T, float>
  [[nodiscard]] bool columns_times_vector(const T*    a,
                                          std::size_t lda,
                                          std::size_t rows,
                                          std::size_t cols,
                                          const T*    x,
                                          T*          y)
  {
#ifdef NUMERICAL_X86_COMPILED
    const gemm_path path {gemm_path_current()};
    if ((path != gemm_path::avx2 && path != gemm_path::avx512) || cols > dot_chunk) {
      return false;
    }
    constexpr std::size_t partials {256 / sizeof(T)}; // both kernels' partial sums: four AVX-512 registers' worth
    const std::size_t     done     {cols - (cols % partials)};
    parallel_for((rows + column_rows - 1) / column_rows, column_rows * cols * matrix_vector_weight, [&](std::size_t block) {
                   const std::size_t first  {block * column_rows};
                   const std::size_t height {std::min(column_rows, rows - first)};
                   buffer<T>         sums(partials * height); // written whole
                   const T* const    part {a + first};
                   avx2_column_partials<partials>(part, lda, height, done, x, sums.data());
                   columns_finish(part, lda, height, done, cols, x, sums.data(), y + first);
                 });
    return true;
#elif defined(NUMERICAL_NATIVE_VECTORS)
    // Elsewhere the portable vectors' row_dots (columns_row_dots, its partials), or the AMX's lanes where the row-major
    // product takes the AMX (amx_dot_rows_f64), except for rows longer than a chunk.
    if (cols > dot_chunk) {
      return false;
    }
#  ifdef NUMERICAL_AMX_COMPILED
    if constexpr (std::is_same_v<T, double>) {
      const std::size_t elements {rows * cols};
      if (elements >= amx_dot_least && elements < amx_dot_most && gemm_path_current() == gemm_path::amx) {
        parallel_for((rows + column_rows - 1) / column_rows, column_rows * cols * matrix_vector_weight, [&](std::size_t block) {
                       const std::size_t first {block * column_rows};
                       columns_amx_lanes(a + first, lda, std::min(column_rows, rows - first), cols, x, y + first);
                     });
        return true;
      }
    }
#  endif
    parallel_for((rows + column_rows - 1) / column_rows, column_rows * cols * matrix_vector_weight, [&](std::size_t block) {
                   const std::size_t first {block * column_rows};
                   columns_row_dots(a + first, lda, std::min(column_rows, rows - first), cols, x, y + first);
                 });
    return true;
#else
    (void)a, (void)lda, (void)rows, (void)cols, (void)x, (void)y;
    return false;
#endif
  }

  /*!
   * \brief \ref columns_times_vector of complex numbers: each element the bits of its C-ordered copy's product, from
   *        the slots the portable vectors' `complex_dot_sums` keep for a row (`columns_complex_row_dots`), blocks
   *        of \ref column_rows rows among the threads (GCC and Clang); on the x86-64 AVX paths from the slots their kernel
   *        keeps (`avx2_complex_column_slots`). \return False, nothing written, under another compiler, or for rows
   *        longer than a chunk.
   */
  template <split_complex C>
  [[nodiscard]] bool columns_times_vector(const C*    a,
                                          std::size_t lda,
                                          std::size_t rows,
                                          std::size_t cols,
                                          const C*    x,
                                          C*          y)
  {
#if defined(NUMERICAL_NATIVE_VECTORS)
    if (cols > dot_chunk) {
      return false;
    }
    constexpr std::size_t weight {multiply_add_weight<C> * matrix_vector_weight};
    // Blocks small enough that each thread takes some: each row's sums its own whatever the block, so the same bits
    // (ten AVX-512 cores, complex64 500 × 500: 85 µs in four blocks of 128 rows).
    const std::size_t     height {std::clamp<std::size_t>((((rows / (2 * max_threads())) + 15) / 16) * 16, 16, column_rows)};
#  ifdef NUMERICAL_X86_COMPILED
    if (gemm_path_current() != gemm_path::portable) { // avx2_complex_dot's slots, on the AVX-512 path too
      if (cols < columns_least) { // few columns: their copy's rows, the same bits
        buffer<C>      copy;
        std::size_t    ld      {};
        const C* const in_rows {rows_from_transpose(a, lda, rows, cols, copy, ld)};
        matrix_times_vector(in_rows, ld, rows, cols, x, y);
        return true;
      }
      using R = typename C::value_type;
      constexpr std::size_t slots {std::is_same_v<R, double> ? 8 : 16};
      const std::size_t     done  {cols - (cols % slots)};
      const auto* const     parts {reinterpret_cast<const R*>(a)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is an array of its two parts
      const auto* const     xs    {reinterpret_cast<const R*>(x)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
      parallel_for((rows + height - 1) / height, height * cols * weight, [&](std::size_t block) {
                     const std::size_t first {block * height};
                     const std::size_t count {std::min(height, rows - first)};
                     buffer<R>         sums(2 * slots * 2 * count, R {});
                     avx2_complex_column_slots<slots>(parts + (2 * first), lda, count, done, xs, sums.data());
                     avx2_complex_columns_finish<slots>(parts + (2 * first), lda, count, done, cols, xs, sums.data(), y + first);
                   });
      return true;
    }
#  endif
    parallel_for((rows + height - 1) / height, height * cols * weight, [&](std::size_t block) {
                   const std::size_t first {block * height};
                   columns_complex_row_dots(a + first, lda, std::min(height, rows - first), cols, x, y + first);
                 });
    return true;
#else
    (void)a, (void)lda, (void)rows, (void)cols, (void)x, (void)y;
    return false;
#endif
  }
} // namespace numerical::detail

namespace numerical {

  /*!
   * \brief Keeps `double` matrix products on \p most or a more portable path: the most capable path at or below
   *        it that can run here. `gemm_path::amx` restores the best one; `gemm_path::portable` keeps them on the
   *        compiler's own vectors, with no instruction chosen at run time. Paths below the cap are not probed.
   * \return The path now in use.
   */
  inline gemm_path limit_gemm_path(gemm_path most) noexcept
  {
    detail::gemm_path_cap().store(most, std::memory_order_relaxed);
    return detail::gemm_path_current(); // probes only the paths at or below the cap
  }

  //! \brief The path `double` matrix products take.
  [[nodiscard]] inline gemm_path gemm_path_in_use() noexcept
  {
    return detail::gemm_path_current();
  }
} // namespace numerical

#endif // NUMERICAL_GEMM_HPP
