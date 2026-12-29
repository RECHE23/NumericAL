/*!
 * \file simd.hpp
 * \brief The native vector of `float` and `double` the kernels hold their lanes in (GNU vector extensions,
 *        under GCC and clang; a kernel keeps a scalar form beside it for other compilers).
 */
#ifndef NUMERICAL_SIMD_HPP
#define NUMERICAL_SIMD_HPP

#include "core/floating_point.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// A function inlined wherever it is called, past the compiler's budget: a call there costs more than its body.
#if defined(_MSC_VER) && !defined(__clang__)
#  define NUMERICAL_ALWAYS_INLINE __forceinline
#else
#  define NUMERICAL_ALWAYS_INLINE [[gnu::always_inline]] inline // NOLINT(cppcoreguidelines-macro-usage): an attribute, which no function can stand for
#endif

// A lambda inlined into its caller (written after its parameters): a loop's body taken whole into a function built for
// other instructions (\ref detail::with_fma_instruction).
#if defined(_MSC_VER) && !defined(__clang__)
#  define NUMERICAL_INLINE_LAMBDA
#else
#  define NUMERICAL_INLINE_LAMBDA __attribute__((always_inline)) // NOLINT(cppcoreguidelines-macro-usage): an attribute, which no function can stand for
#endif

// Whether the compiler has GNU's vector types (tested with #ifdef only); defined NUMERICAL_NO_NATIVE_VECTORS, as one that has
// not: MSVC's paths, tried under another.
#if defined(__GNUC__) && !defined(NUMERICAL_NO_NATIVE_VECTORS)
#  define NUMERICAL_NATIVE_VECTORS
#endif

// A loop over a block's vectors unrolled, its sums in registers: GCC keeps a rolled array of vectors in memory.
#if defined(__GNUC__)
#  define NUMERICAL_UNROLL_LANES _Pragma("GCC unroll 4")     // NOLINT(cppcoreguidelines-macro-usage): a pragma, which no function can stand for
#  define NUMERICAL_UNROLL_PARTIALS _Pragma("GCC unroll 16") // NOLINT(cppcoreguidelines-macro-usage): as above
#else
#  define NUMERICAL_UNROLL_LANES
#  define NUMERICAL_UNROLL_PARTIALS
#endif

namespace numerical::detail {

  //! \brief \p x, held in a register as its rounded value: GCC on arm64 with the complex-arithmetic unit (ARMv8.3's FCMLA:
  //!        `-mcpu=apple-m1`, Neoverse V1) recognizes `a·b − c·d, a·d + c·b` as a complex product and fuses one product into
  //!        the other's sum whatever `-ffp-contract` says, and GCC 14 takes the conjugate of the wrong factor in a sum of
  //!        such products; elsewhere \p x as it is.
  template <typename R>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE R rounded_alone(R x) noexcept
  {
#if defined(__GNUC__) && !defined(__clang__) && defined(__ARM_FEATURE_COMPLEX)
    __asm__ ("" : "+w" (x)); // NOLINT(hicpp-no-assembler): no builtin keeps a value from GCC's complex patterns
#endif
    return x;
  }

  //! \brief `p · q` of complex numbers, each product rounded apart from the sum it enters (statements of their own,
  //!        \ref rounded_alone).
  template <std::floating_point R>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::complex<R> rounded_product(const std::complex<R>& p,
                                                                        const std::complex<R>& q) noexcept
  {
    const R rr {p.real() * q.real()};
    const R ii {rounded_alone(p.imag() * q.imag())};
    const R ri {p.real() * q.imag()};
    const R ir {rounded_alone(p.imag() * q.real())};
    return {rr - ii, ri + ir};
  }

  /*!
   * \brief Copies \p bytes bytes, 4 to 128, from \p from to \p to (apart): by two or four copies of one fixed size
   *        that overlap where the count is not a multiple of it, the last ending at the last byte. A few elements
   *        copied by a loop went to the library's `memmove`, a call a row of a tile's edge (one M1 Pro core, `float`
   *        products of order 100 to 200 on the AMX: 4 to 5 % of their time).
   */
  NUMERICAL_ALWAYS_INLINE void copy_few_bytes(const unsigned char* from,
                                              std::size_t          bytes,
                                              unsigned char*       to) noexcept
  {
    if (bytes >= 64) {
      std::memcpy(to, from, 32);
      std::memcpy(to + 32, from + 32, 32);
      std::memcpy(to + bytes - 64, from + bytes - 64, 32);
      std::memcpy(to + bytes - 32, from + bytes - 32, 32);
    }
    else if (bytes >= 32) {
      std::memcpy(to, from, 32);
      std::memcpy(to + bytes - 32, from + bytes - 32, 32);
    }
    else if (bytes >= 16) {
      std::memcpy(to, from, 16);
      std::memcpy(to + bytes - 16, from + bytes - 16, 16);
    }
    else if (bytes >= 8) {
      std::memcpy(to, from, 8);
      std::memcpy(to + bytes - 8, from + bytes - 8, 8);
    }
    else { // 4 to 7 bytes; the last copy's offset kept at 0 or more: for elements of 8 bytes, where this branch is
           // never taken, GCC 13 and 14 under the sanitizers followed it with no byte and saw an offset of -4
           // (-Warray-bounds, an error in the tests' build)
      const std::size_t last {std::max<std::size_t>(bytes, 4) - 4};
      std::memcpy(to, from, 4);
      std::memcpy(to + last, from + last, 4);
    }
  }

  //! \brief \ref copy_few_bytes of \p count elements of \p T, one at least and at most 128 bytes.
  template <typename T>
  NUMERICAL_ALWAYS_INLINE void copy_few(const T*    from,
                                        std::size_t count,
                                        T*          to) noexcept
  {
    static_assert(sizeof(T) >= 4, "an element of four bytes at least");
    copy_few_bytes(reinterpret_cast<const unsigned char*>(from), count * sizeof(T), reinterpret_cast<unsigned char*>(to)); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the elements' bytes, as memcpy reads them
  }

  //! \brief The side of the tiles a transposing copy goes by (an `einsum` permutation of two axes, the eigenvectors'
  //!        columns): a tile read and a tile written fit the L1 cache, where element by element each write, a row
  //!        apart, missed it (order 1024 on arm64: 4.7 → 1.5 ms; the eigenvectors of order 1024, a tenth of an `eigh`
  //!        on six x86-64 cores).
  inline constexpr std::size_t transpose_tile {32};

  /*!
   * \brief The side of the square pieces a transposing copy walks a tile by, from the bytes between rows of its source
   *        and of its result: a tile's 32 rows a multiple of a power of two of bytes apart fall in a few of the L1
   *        cache's sets and evict one another, where 8 rows fit them. Pieces of 8 where either stride is a multiple of
   *        1 KiB on x86-64 (sets every 4 KiB: four AVX2 cores, 256 × 256 doubles 165 → 51 µs, 128 × 128 15.8 →
   *        10.3, 2048 × 2048 15.4 → 9.2 ms; ten AVX-512 cores 256 × 256 142 → 51 µs), of 8 KiB on arm64 (M1 Pro,
   *        1024 × 1024 3.8 → 0.95 ms, 2048 × 2048 19.7 → 7.2); elsewhere the whole tile, which pieces slowed (100 ×
   *        100 on the AVX2 cores 10.5 → 11.6 µs, most orders on the M1 Pro 10 to 40 %).
   */
  [[nodiscard]] inline std::size_t transpose_piece(std::size_t from_bytes,
                                                   std::size_t to_bytes) noexcept
  {
#if defined(__x86_64__) || defined(_M_X64)
    constexpr std::size_t aliased {std::size_t {1} << 10U};
#else
    constexpr std::size_t aliased {std::size_t {1} << 13U};
#endif
    return from_bytes % aliased == 0 || to_bytes % aliased == 0 ? 8 : transpose_tile;
  }

  /*!
   * \brief `copy(i, j)` for every `i` in `[i0, i1)` and `j` in `[j0, j1)`, by square pieces of side \p Piece, `j` the
   *        faster within a piece.
   */
  template <std::size_t Piece,
            typename Copy>
  void transpose_pieces(std::size_t i0,
                        std::size_t i1,
                        std::size_t j0,
                        std::size_t j1,
                        const Copy& copy)
  {
    for (std::size_t pi {i0}; pi < i1; pi += Piece) {
      const std::size_t pi1 {std::min(pi + Piece, i1)};
      for (std::size_t pj {j0}; pj < j1; pj += Piece) {
        const std::size_t pj1 {std::min(pj + Piece, j1)};
        for (std::size_t i {pi}; i < pi1; ++i) {
          for (std::size_t j {pj}; j < pj1; ++j) {
            copy(i, j);
          }
        }
      }
    }
  }

  /*!
   * \brief \ref transpose_pieces of side \p piece (\ref transpose_piece's 8 or the whole tile), each side its own
   *        instance: a side known only at run time slowed the whole tile's copy (100 × 100 doubles, four AVX2 cores,
   *        10.4 → 11.2 µs).
   */
  template <typename Copy>
  void transpose_walk(std::size_t i0,
                      std::size_t i1,
                      std::size_t j0,
                      std::size_t j1,
                      std::size_t piece,
                      const Copy& copy)
  {
    if (piece == 8) {
      transpose_pieces<8>(i0, i1, j0, j1, copy);
    }
    else {
      transpose_pieces<transpose_tile>(i0, i1, j0, j1, copy);
    }
  }

  //! \brief The rows of a lower triangle \ref symmetric_rows takes at once.
  inline constexpr std::size_t symmetric_row_group {4};

  /*!
   * \brief The columns `done…i+r` of \ref symmetric_rows, one by one: for each row `r` in order, `out[k] += row_r[k]
   *        · v[i+r]` for `done ≤ k < i + r` and `row_r[k] · v[k]` added to `sums[r]`, its diagonal term last.
   */
  template <typename T>
  [[nodiscard]] std::array<T, symmetric_row_group> symmetric_rows_tail(const T *                          rows,
                                                                       std::size_t                        n,
                                                                       const T *                          v,
                                                                       T *                                out,
                                                                       std::size_t                        i,
                                                                       std::size_t                        done,
                                                                       std::array<T, symmetric_row_group> sums)
  {
    for (std::size_t r {0}; r < symmetric_row_group; ++r) {
      const T*  row    {rows + (r * n)};
      const T   factor {v[i + r]};
      for (std::size_t k {done}; k < i + r; ++k) {
        sums[r] += row[k] * v[k];
        out[k]  += row[k] * factor;
      }
      sums[r] += row[i + r] * factor;
    }
    return sums;
  }

  //! \brief A complex number of `float` or `double`, which `gemm_split` multiplies through the real kernel and the
  //!        kernels take apart into its real and imaginary parts.
  template <typename T>
  concept split_complex = std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

  //! \brief The width of the vectors the ordered sums keep, in bytes: one on every processor and under every compiler, since
  //!        their lanes are summed apart (a build for AVX, whose vectors are wider, keeps two of them to a register).
  inline constexpr std::size_t summing_vector_bytes {16};

  //! \brief A vector of `T` of \ref summing_vector_bytes.
  template <typename T>
  struct summing_vector;

#if defined(NUMERICAL_NATIVE_VECTORS)
  //! \brief The native vector width, in bytes.
#  if defined(__AVX__)
  inline constexpr std::size_t native_vector_bytes {32};
#  else
  inline constexpr std::size_t native_vector_bytes {16};
#  endif

  //! \brief A native vector of `T`, for the types the kernels hold in vectors.
  template <typename T>
  struct native_vector;

  //! \brief A native vector of `float`.
  template <>
  struct native_vector<float>
  {
    using type = float __attribute__((vector_size(native_vector_bytes))); //!< The vector.
  };

  //! \brief A native vector of `double`.
  template <>
  struct native_vector<double>
  {
    using type = double __attribute__((vector_size(native_vector_bytes))); //!< The vector.
  };

  //! \brief A native vector of `std::uint64_t`: the integer products' tile (\ref gemm_kernel), its sums and products
  //!        modulo 2⁶⁴ in any order, a signed integer's through it.
  template <>
  struct native_vector<std::uint64_t>
  {
    using type = std::uint64_t __attribute__((vector_size(native_vector_bytes))); //!< The vector.
  };

  //! \brief The ordered sums' vector of `float`.
  template <>
  struct summing_vector<float>
  {
    using type = float __attribute__((vector_size(summing_vector_bytes))); //!< The vector.
  };

  //! \brief The ordered sums' vector of `double`.
  template <>
  struct summing_vector<double>
  {
    using type = double __attribute__((vector_size(summing_vector_bytes))); //!< The vector.
  };

#else
  /*!
   * \brief The lanes of `summing_vector` where the compiler has no vector type (MSVC), with the operations the sums
   *        below take: they then add in the order every compiler's do, to the same bits.
   */
  template <typename T>
  struct lane_array
  {
    std::array<T, summing_vector_bytes / sizeof(T)> elements; //!< The lanes.

    //! \brief The lane \p k.
    [[nodiscard]] T operator[](std::size_t k) const noexcept
    {
      return elements[k];
    }

    //! \brief Adds \p other lane by lane.
    lane_array& operator+=(const lane_array& other) noexcept
    {
      for (std::size_t k {0}; k < elements.size(); ++k) {
        elements[k] += other.elements[k];
      }
      return *this;
    }

    //! \brief The product, lane by lane.
    [[nodiscard]] friend lane_array operator*(const lane_array& a,
                                              const lane_array& b) noexcept
    {
      lane_array out;
      for (std::size_t k {0}; k < a.elements.size(); ++k) {
        out.elements[k] = a.elements[k] * b.elements[k];
      }
      return out;
    }

    //! \brief \p a less each lane.
    [[nodiscard]] friend lane_array operator-(T                 a,
                                              const lane_array& b) noexcept
    {
      lane_array out;
      for (std::size_t k {0}; k < b.elements.size(); ++k) {
        out.elements[k] = a - b.elements[k];
      }
      return out;
    }
  };

  //! \brief The lanes of `float`s or `double`s.
  template <typename T>
  struct summing_vector
  {
    using type = lane_array<T>; //!< The lanes.
  };

#endif

  //! \brief Whether `T` is held in `native_vector` and `summing_vector`.
  template <typename T>
  concept native_scalar = std::is_same_v<T, float> || std::is_same_v<T, double>;

  /*!
   * \brief `Σ x[i] · y[i]` over vectors of `summing_vector_bytes`: four of them accumulate independently, lane by lane, then
   *        their lanes and the remainder are summed in a fixed order. A single running sum waits on each
   *        addition before the next; this sum is as deterministic, in another order.
   */
  template <native_scalar T>
  [[nodiscard]] T dot_product(const T*    x,
                              const T*    y,
                              std::size_t count)
  {
    using lane = typename summing_vector<T>::type;
    constexpr std::size_t   width {summing_vector_bytes / sizeof(T)};
    constexpr std::size_t   lanes {4};
    std::array<lane, lanes> sum   {};
    const std::size_t       done  {count - (count % (width * lanes))};
    for (std::size_t i {0}; i < done; i += width * lanes) {
      NUMERICAL_UNROLL_LANES // the sums in registers: GCC keeps a rolled array of vectors in memory
      for (std::size_t l {0}; l < lanes; ++l) {
        lane xv;
        lane yv;
        std::memcpy(&xv, x + i + (l * width), sizeof(lane));
        std::memcpy(&yv, y + i + (l * width), sizeof(lane));
        sum[l] += xv * yv;
      }
    }
    T total {};
    for (std::size_t l {0}; done != 0 && l < lanes; ++l) { // no block read: the lanes' +0s leave +0
      for (std::size_t k {0}; k < width; ++k) {
        total += sum[l][k];
      }
    }
    for (std::size_t i {done}; i < count; ++i) {
      total += x[i] * y[i];
    }
    return total;
  }

  /*!
   * \brief The sums of `Σ x[i] · y[i]` of complex numbers over native vectors of their parts, `{re·re, im·im, re·im,
   *        im·re}`: four vectors accumulate `x · y` part by part
   *        (`re·re` in the even lanes, `im·im` in the odd), four `x` times `y` with its parts swapped (`re·im`,
   *        `im·re`); their lanes, then the remainder's products, summed in a fixed order, the real part their first
   *        two sums' difference, the imaginary part the other two's sum. Where a running complex sum waited on each
   *        addition, and each product tested its parts for NaN (C Annex G): six AVX2 cores, a 189 × 206 complex
   *        matrix times a vector, 58 µs (NumPy 3.5).
   */
  template <split_complex C>
  [[nodiscard]] std::array<typename C::value_type, 4> complex_dot_sums(const C*    x,
                                                                       const C*    y,
                                                                       std::size_t count)
  {
    using R    = typename C::value_type;
    using lane = typename summing_vector<R>::type;
    constexpr std::size_t   width {summing_vector_bytes / sizeof(R)}; // parts in a vector: an even count
    constexpr std::size_t   lanes {4};
    const auto* const       a     {reinterpret_cast<const R*>(x)};    // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is an array of its two parts
    const auto* const       b     {reinterpret_cast<const R*>(y)};    // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    const std::size_t       parts {2 * count};
    std::array<lane, lanes> same  {};
    std::array<lane, lanes> cross {};
    const std::size_t       done  {parts - (parts % (width * lanes))};
    for (std::size_t i {0}; i < done; i += width * lanes) {
      NUMERICAL_UNROLL_LANES // the sums in registers
      for (std::size_t l {0}; l < lanes; ++l) {
        lane av;
        lane bv;
        std::memcpy(&av, a + i + (l * width), sizeof(lane));
        std::memcpy(&bv, b + i + (l * width), sizeof(lane));
        std::array<R, width> pairs_swapped {}; // each pair's parts swapped, then loaded: GCC 15 takes a lane set element by element for uninitialised
        for (std::size_t k {0}; k < width; ++k) {
          pairs_swapped[k] = bv[k ^ 1U];
        }
        lane swapped;
        std::memcpy(&swapped, pairs_swapped.data(), sizeof(lane));
        same[l]  += av * bv;
        cross[l] += av * swapped;
      }
    }
    R rr {};
    R ii {};
    R ri {};
    R ir {};
    for (std::size_t l {0}; l < lanes; ++l) {
      for (std::size_t k {0}; k < width; k += 2) {
        rr += same[l][k];
        ii += same[l][k + 1];
        ri += cross[l][k];
        ir += cross[l][k + 1];
      }
    }
    for (std::size_t i {done}; i < parts; i += 2) {
      rr += a[i] * b[i];
      ii += a[i + 1] * b[i + 1];
      ri += a[i] * b[i + 1];
      ir += a[i + 1] * b[i];
    }
    return {rr, ii, ri, ir};
  }

  //! \brief `Σ x[i] · y[i]` of complex numbers: \ref complex_dot_sums' `re·re − im·im` and `re·im + im·re`.
  template <split_complex C>
  [[nodiscard]] C dot_product(const C*    x,
                              const C*    y,
                              std::size_t count)
  {
    const auto [rr, ii, ri, ir] {complex_dot_sums(x, y, count)};
    return C {rr - ii, ri + ir};
  }

  //! \brief `Σ conj(x[i]) · y[i]` of complex numbers: the same sums, \ref complex_dot_sums', as `re·re + im·im` and
  //!        `re·im − im·re`, where a running complex sum waited on each addition and each product's rescue.
  template <split_complex C>
  [[nodiscard]] C conjugate_dot_product(const C*    x,
                                        const C*    y,
                                        std::size_t count)
  {
    const auto [rr, ii, ri, ir] {complex_dot_sums(x, y, count)};
    return C {rr + ii, ri - ir};
  }

  /*!
   * \brief \ref dot_product of each of \p rows rows of \p m (\p ld apart) with \p x, into \p out: four rows at a time,
   *        each summed exactly as \ref dot_product sums it (its lanes, their reduction, its remainder), so each is
   *        that dot product to the bit; the four share each load of \p x, and their sixteen chains keep the units
   *        busy where one row's four waited on their last addition (a matrix of order 256 times a vector on one
   *        arm64 core: 10.8 → 8.2 µs); their remainders too, side by side.
   */
  template <native_scalar T>
  void row_dots(const T*    m,
                std::size_t ld,
                std::size_t rows,
                const T*    x,
                std::size_t count,
                T*          out)
  {
    using lane = typename summing_vector<T>::type;
    constexpr std::size_t width {summing_vector_bytes / sizeof(T)};
    constexpr std::size_t lanes {4};
    constexpr std::size_t group {4};
    const std::size_t     done  {count - (count % (width * lanes))};
    std::size_t           r0    {0};
    for (; r0 + group <= rows; r0 += group) {
      std::array<std::array<lane, lanes>, group> sum {};
      for (std::size_t i {0}; i < done; i += width * lanes) {
        NUMERICAL_UNROLL_LANES // the sums in registers: GCC keeps a rolled array of vectors in memory
        for (std::size_t l {0}; l < lanes; ++l) {
          lane xv;
          std::memcpy(&xv, x + i + (l * width), sizeof(lane));
          NUMERICAL_UNROLL_LANES
          for (std::size_t r {0}; r < group; ++r) {
            lane mv;
            std::memcpy(&mv, m + ((r0 + r) * ld) + i + (l * width), sizeof(lane));
            sum[r][l] += mv * xv;
          }
        }
      }
      std::array<T, group> total {};
      for (std::size_t l {0}; done != 0 && l < lanes; ++l) { // as dot_product's, the four rows side by side
        for (std::size_t k {0}; k < width; ++k) {
          NUMERICAL_UNROLL_LANES
          for (std::size_t r {0}; r < group; ++r) {
            total[r] += sum[r][l][k];
          }
        }
      }
      for (std::size_t i {done}; i < count; ++i) { // the remainders' four chains side by side, each in its order
        NUMERICAL_UNROLL_LANES
        for (std::size_t r {0}; r < group; ++r) {
          total[r] += m[((r0 + r) * ld) + i] * x[i];
        }
      }
      for (std::size_t r {0}; r < group; ++r) {
        out[r0 + r] = total[r];
      }
    }
    for (; r0 < rows; ++r0) {
      out[r0] = dot_product(m + (r0 * ld), x, count);
    }
  }

  /*!
   * \brief \ref row_dots of the column-major `rows × cols` \p a (column `j` at `a + j · lda`) with \p x, into \p y: each
   *        row the bits of its row-major copy's \ref dot_product, from the partial sums its lanes keep (element `j`
   *        into partial `j mod (lanes · width)`), updated a column at a time by the same vector expression: a vector
   *        of rows keeps its partials in registers over every column, the rows past whole vectors through a vector
   *        too; then each row's partials summed in their order from +0 and its remainder added as \ref row_dots adds
   *        it.
   */
  template <native_scalar T>
  void columns_row_dots(const T*    a,
                        std::size_t lda,
                        std::size_t rows,
                        std::size_t cols,
                        const T*    x,
                        T*          y)
  {
    using lane = typename summing_vector<T>::type;
    constexpr std::size_t      width    {summing_vector_bytes / sizeof(T)};
    constexpr std::size_t      partials {4 * width};
    const std::size_t          done     {cols - (cols % partials)};
    std::array<lane, partials> sum {};
    std::array<T, width>       part {};
    const auto                 finish {[&](std::size_t r0, std::size_t count) { // rows r0… of the vector, from sum
                                         for (std::size_t r {0}; r < count; ++r) {
                                           T total {};
                                           for (std::size_t p {0}; done != 0 && p < partials; ++p) {
                                             total += sum[p][r];
                                           }
                                           y[r0 + r] = total;
                                         }
                                       }};
    std::size_t r0 {0};
    for (; r0 + width <= rows; r0 += width) {
      sum = {};
      for (std::size_t j {0}; j < done; j += partials) {
        NUMERICAL_UNROLL_PARTIALS // the sums in registers
        for (std::size_t p {0}; p < partials; ++p) {
          lane mv;
          std::memcpy(&mv, a + ((j + p) * lda) + r0, sizeof(lane));
          lane xv {};
          xv     += x[j + p];
          sum[p] += mv * xv;
        }
      }
      finish(r0, width);
    }
    if (r0 < rows) { // the last rows, short of a vector: through one all the same, the same expression rounding them
      sum = {};
      for (std::size_t j {0}; j < done; j += partials) {
        for (std::size_t p {0}; p < partials; ++p) {
          std::fill(part.begin(), part.end(), T {});
          std::copy(a + ((j + p) * lda) + r0, a + ((j + p) * lda) + rows, part.begin());
          lane mv;
          std::memcpy(&mv, part.data(), sizeof(lane));
          lane xv {};
          xv     += x[j + p];
          sum[p] += mv * xv;
        }
      }
      finish(r0, rows - r0);
    }
    for (std::size_t j {done}; j < cols; ++j) {
      const T* const col {a + (j * lda)};
      for (std::size_t r {0}; r < rows; ++r) {
        y[r] += col[r] * x[j];
      }
    }
  }

  /*!
   * \brief \ref row_dots of complex numbers for the column-major `rows × cols` \p a (column `j` at `a + j · lda`) with
   *        \p x, into \p y: each row the bits of its row-major copy's \ref complex_dot_sums. A vector of a column holds
   *        whole rows, each its two parts: times `x[j]`'s parts it is the row kernel's `x · y` lanes, times them
   *        swapped its crossed ones, so element `j` of a row goes into its slot `j mod 2 · width` by the same vector
   *        expression; the rows past whole vectors through a vector too. Then each row's slots summed in their order
   *        from +0, the columns past them added by the kernel's statements, and the parts' difference and sum.
   */
  template <split_complex C>
  void columns_complex_row_dots(const C*    a,
                                std::size_t lda,
                                std::size_t rows,
                                std::size_t cols,
                                const C*    x,
                                C*          y)
  {
    using R    = typename C::value_type;
    using lane = typename summing_vector<R>::type;
    constexpr std::size_t   width {summing_vector_bytes / sizeof(R)}; // parts in a vector: an even count
    constexpr std::size_t   per   {width / 2};                        // rows in a vector
    constexpr std::size_t   slots {2 * width};                        // the elements of a row the kernel takes a step
    const std::size_t       done  {cols - (cols % slots)};
    const auto* const       parts {reinterpret_cast<const R*>(a)};    // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is an array of its two parts
    std::vector<R>          ahead (2 * width * done);                 // x[j]'s parts in a vector, then swapped
    for (std::size_t j {0}; j < done; ++j) {
      for (std::size_t k {0}; k < width; ++k) {
        ahead[(2 * j * width) + k]         = (k % 2 == 0) ? x[j].real() : x[j].imag();
        ahead[(((2 * j) + 1) * width) + k] = (k % 2 == 0) ? x[j].imag() : x[j].real();
      }
    }
    std::vector<R>          sums (4 * rows);                         // each row's rr, ii, ri and ir
    std::array<lane, slots> same  {};
    std::array<lane, slots> cross {};
    std::array<R, width>    part  {};
    const auto              step {[&](std::size_t j, std::size_t q, const R* column) { // element j + q of the vector's rows
                                    lane mv;
                                    lane xs;
                                    lane xc;
                                    std::memcpy(&mv, column, sizeof(lane));
                                    std::memcpy(&xs, ahead.data() + (2 * (j + q) * width), sizeof(lane));
                                    std::memcpy(&xc, ahead.data() + (((2 * (j + q)) + 1) * width), sizeof(lane));
                                    same[q]  += mv * xs;
                                    cross[q] += mv * xc;
                                  }};
    for (std::size_t r0 {0}; r0 < rows; r0 += per) {
      const std::size_t count {std::min(per, rows - r0)};
      same  = {};
      cross = {};
      if (count == per) {
        for (std::size_t j {0}; j < done; j += slots) {
          NUMERICAL_UNROLL_PARTIALS // the slots in registers
          for (std::size_t q {0}; q < slots; ++q) {
            step(j, q, parts + (2 * (((j + q) * lda) + r0)));
          }
        }
      }
      else { // the last rows, short of a vector: through one all the same, the same expression rounding them
        for (std::size_t j {0}; j < done; j += slots) {
          for (std::size_t q {0}; q < slots; ++q) {
            std::fill(part.begin(), part.end(), R {});
            std::copy(parts + (2 * (((j + q) * lda) + r0)), parts + (2 * (((j + q) * lda) + r0 + count)), part.begin());
            step(j, q, part.data());
          }
        }
      }
      for (std::size_t v {0}; v < count; ++v) {
        R rr {};
        R ii {};
        R ri {};
        R ir {};
        for (std::size_t q {0}; q < slots; ++q) {
          rr += same[q][2 * v];
          ii += same[q][(2 * v) + 1];
          ri += cross[q][2 * v];
          ir += cross[q][(2 * v) + 1];
        }
        sums[r0 + v]              = rr;
        sums[rows + r0 + v]       = ii;
        sums[(2 * rows) + r0 + v] = ri;
        sums[(3 * rows) + r0 + v] = ir;
      }
    }
    for (std::size_t j {done}; j < cols; ++j) {
      const R* const col {parts + (2 * j * lda)};
      const R        xr  {x[j].real()};
      const R        xi  {x[j].imag()};
      for (std::size_t r {0}; r < rows; ++r) {
        sums[r]              += col[2 * r] * xr;
        sums[rows + r]       += col[(2 * r) + 1] * xi;
        sums[(2 * rows) + r] += col[2 * r] * xi;
        sums[(3 * rows) + r] += col[(2 * r) + 1] * xr;
      }
    }
    for (std::size_t r {0}; r < rows; ++r) {
      y[r] = C {sums[r] - sums[rows + r], sums[(2 * rows) + r] + sums[(3 * rows) + r]};
    }
  }

  /*!
   * \brief `Σ row[i] · v[i]`, and `out[i] += row[i] · f`, for \p count elements, in one pass over \p row: a
   *        symmetric matrix-vector product takes both from each row of its lower triangle, which two passes
   *        would read twice. The sum is accumulated as \ref dot_product accumulates it.
   */
  template <native_scalar T>
  [[nodiscard]] T symmetric_row(const T*    row,
                                const T*    v,
                                const T&    f,
                                T*          out,
                                std::size_t count)
  {
    using lane = typename summing_vector<T>::type;
    constexpr std::size_t   width                  {summing_vector_bytes / sizeof(T)};
    constexpr std::size_t   lanes                  {4};
    const T                 factor                 {f}; // read once: it may be an element of v
    const lane              splat  = factor - lane {};  // factor in every lane
    std::array<lane, lanes> sum                    {};
    const std::size_t       done                   {count - (count % (width * lanes))};
    for (std::size_t i {0}; i < done; i += width * lanes) {
      NUMERICAL_UNROLL_LANES // the sums in registers: GCC keeps a rolled array of vectors in memory
      for (std::size_t l {0}; l < lanes; ++l) {
        lane rv;
        lane vv;
        lane ov;
        std::memcpy(&rv, row + i + (l * width), sizeof(lane));
        std::memcpy(&vv, v + i + (l * width), sizeof(lane));
        std::memcpy(&ov, out + i + (l * width), sizeof(lane));
        sum[l] += rv * vv;
        ov     += rv * splat;
        std::memcpy(out + i + (l * width), &ov, sizeof(lane));
      }
    }
    T total {};
    for (std::size_t l {0}; done != 0 && l < lanes; ++l) { // as dot_product's
      for (std::size_t k {0}; k < width; ++k) {
        total += sum[l][k];
      }
    }
    for (std::size_t i {done}; i < count; ++i) {
      total  += row[i] * v[i];
      out[i] += row[i] * factor;
    }
    return total;
  }

  /*!
   * \brief \ref symmetric_row for the \ref symmetric_row_group rows `i…i+3` of a lower triangle at once, row `r` at
   *        `rows + r · n`: `out[j] += row_r[j] · v[i+r]` for `j < i + r`, the rows in order, and the sums `Σⱼ≤ᵢ₊ᵣ
   *        row_r[j] v[j]` returned. Their shared columns `j < i` go by native vectors, `v` and `out` read once for
   *        the group where each row would read them again; the rest by \ref symmetric_rows_tail.
   */
  template <native_scalar T>
  [[nodiscard]] std::array<T, symmetric_row_group> symmetric_rows(const T*    rows,
                                                                  std::size_t n,
                                                                  const T*    v,
                                                                  T*          out,
                                                                  std::size_t i)
  {
    using lane = typename summing_vector<T>::type;
    constexpr std::size_t                 width {summing_vector_bytes / sizeof(T)};
    std::array<lane, symmetric_row_group> sum   {};
    std::array<lane, symmetric_row_group> splat {};
    for (std::size_t r {0}; r < symmetric_row_group; ++r) {
      splat[r] = v[i + r] - lane {}; // v[i + r] in every lane
    }
    const std::size_t done {i - (i % width)};
    for (std::size_t j {0}; j < done; j += width) {
      lane vv;
      lane ov;
      std::memcpy(&vv, v + j, sizeof(lane));
      std::memcpy(&ov, out + j, sizeof(lane));
      NUMERICAL_UNROLL_LANES // the sums in registers: GCC keeps a rolled array of vectors in memory
      for (std::size_t r {0}; r < symmetric_row_group; ++r) {
        lane rv;
        std::memcpy(&rv, rows + (r * n) + j, sizeof(lane));
        sum[r] += rv * vv;
        ov     += rv * splat[r];
      }
      std::memcpy(out + j, &ov, sizeof(lane));
    }
    std::array<T, symmetric_row_group> sums {};
    for (std::size_t r {0}; r < symmetric_row_group; ++r) {
      for (std::size_t k {0}; k < width; ++k) {
        sums[r] += sum[r][k];
      }
    }
    return symmetric_rows_tail(rows, n, v, out, i, done, sums);
  }

#if defined(NUMERICAL_NATIVE_VECTORS)
  /*!
   * \brief The first largest magnitude of `x[0…count)` over native vectors, as the scalar search finds it: \p best
   *        and \p at come in as `|x[0]|` and 0, and leave as the largest of the elements this did and the first
   *        index holding it; returns how many leading elements it did (only `x[0]` under four vectors). Each lane of
   *        four independent chains keeps its own first strictly larger element, so the lane holding the largest at
   *        the smallest index is the scalar search's; a NaN is never larger, as there. The scalar search, a compare
   *        and a branch per element, was a fifth of an LU of order 256, and one chain waits a compare and a select
   *        per vector (one core, order 256: arm64 clang 341 → 306 µs, GCC 14 389 → 366; x86-64 GCC 13 −3 %).
   * \param[in]     x     The elements, at least one.
   * \param[in]     count Their number.
   * \param[in,out] best  The largest magnitude found.
   * \param[in,out] at    Its first index.
   * \return The leading elements searched.
   */
  template <native_scalar T>
  std::size_t largest_magnitude_vectors(const T*     x,
                                        std::size_t  count,
                                        T&           best,
                                        std::size_t& at)
  {
    using lane  = typename native_vector<T>::type;
    using mask  = decltype(lane {} > lane {});
    using index = std::remove_cvref_t<decltype(mask {}[0])>;
    constexpr std::size_t width {native_vector_bytes / sizeof(T)};
    constexpr std::size_t ways  {4}; // independent chains: one waits a compare and a select per vector
    if (count < 1 + (ways * width)) {
      return 1;
    }
    const mask                magnitude {~std::bit_cast<mask>(T {-0.0} - lane {})}; // every bit but the sign's
    std::array<lane, ways>    top       {};
    std::array<mask, ways>    where     {};                                         // index 0 in every lane
    std::array<mask, ways>    next      {};                                         // each chain's next indices
    for (std::size_t w {0}; w < ways; ++w) {
      top[w] = best - lane {}; // best in every lane
      for (std::size_t k {0}; k < width; ++k) {
        next[w][k] = static_cast<index>(1 + (w * width) + k);
      }
    }
    std::size_t i {1};
    for (; i + (ways * width) <= count; i += ways * width) { // selects by masks: each lane takes its own side
#  pragma GCC unroll 4                                       // the chains in registers: GCC keeps a rolled array of vectors in memory
      for (std::size_t w {0}; w < ways; ++w) {
        lane v;
        std::memcpy(&v, x + i + (w * width), sizeof(lane));
        const lane v_abs  {std::bit_cast<lane>(std::bit_cast<mask>(v) & magnitude)};
        const mask larger {v_abs > top[w]};
        top[w]    = std::bit_cast<lane>((std::bit_cast<mask>(v_abs) & larger) | (std::bit_cast<mask>(top[w]) & ~larger));
        where[w]  = (next[w] & larger) | (where[w] & ~larger);
        next[w]  += static_cast<index>(ways * width);
      }
    }
    for (std::size_t w {0}; w < ways; ++w) { // each lane holds its subsequence's first largest
      for (std::size_t k {0}; k < width; ++k) {
        const auto lane_at {static_cast<std::size_t>(where[w][k])};
        if (top[w][k] > best || (top[w][k] == best && lane_at < at)) {
          best = top[w][k];
          at   = lane_at;
        }
      }
    }
    return i;
  }

#endif

  //! \brief The rows of `y` \ref subtract_rows takes at once.
  inline constexpr std::size_t product_rows {8};

#if defined(NUMERICAL_NATIVE_VECTORS) && !defined(__clang__)

  //! \brief The leading elements of `y[i] -= f · x[i]`, a whole number of native vectors: how many it did.
  template <native_scalar T>
  std::size_t subtract_scaled_vectors(T*          y,
                                      const T*    x,
                                      const T&    f,
                                      std::size_t count)
  {
    using lane = typename native_vector<T>::type;
    constexpr std::size_t width {native_vector_bytes / sizeof(T)};
    const std::size_t     done  {count - (count % width)};
    for (std::size_t i {0}; i < done; i += width) {
      lane yv;
      lane xv;
      std::memcpy(&yv, y + i, sizeof(lane));
      std::memcpy(&xv, x + i, sizeof(lane));
      yv -= f * xv;
      std::memcpy(y + i, &yv, sizeof(lane));
    }
    return done;
  }

  /*!
   * \brief The leading elements of `y[i] -= Σₜ f[t] · x[(t · ldx) + i]`, a whole number of blocks of four native
   *        vectors held through the terms: how many it did. Each element takes its terms in ascending order, a
   *        product then a difference: GCC fuses no multiply-add of its vectors, though under `-ffp-contract=on` it
   *        fuses the scalar statement of the elements past them (arm64), so a row's elements may be rounded two ways,
   *        the split set by the count alone (the same bits on any number of threads). GCC leaves the scalar block of
   *        \ref subtract_products unvectorised; each lane moves in and out alone, as \ref gemm_kernel's do.
   */
  template <native_scalar T>
  std::size_t subtract_combined_vectors(T*          y,
                                        const T*    f,
                                        const T*    x,
                                        std::size_t ldx,
                                        std::size_t terms,
                                        std::size_t count)
  {
    using lane = typename native_vector<T>::type;
    constexpr std::size_t lanes {4};
    constexpr std::size_t width {native_vector_bytes / sizeof(T)};
    const std::size_t     done  {count - (count % (lanes * width))};
    for (std::size_t i {0}; i < done; i += lanes * width) {
      std::array<lane, lanes> held {};
#  pragma GCC unroll 4
      for (std::size_t u {0}; u < lanes; ++u) {
        std::memcpy(&held[u], y + i + (u * width), sizeof(lane));
      }
      for (std::size_t t {0}; t < terms; ++t) {
        const T factor {f[t]};
#  pragma GCC unroll 4
        for (std::size_t u {0}; u < lanes; ++u) {
          lane row;
          std::memcpy(&row, x + (t * ldx) + i + (u * width), sizeof(lane));
          held[u] -= factor * row;
        }
      }
#  pragma GCC unroll 4
      for (std::size_t u {0}; u < lanes; ++u) {
        std::memcpy(y + i + (u * width), &held[u], sizeof(lane));
      }
    }
    return done;
  }

  /*!
   * \brief The leading columns of \ref subtract_rows, a whole number of native vectors, one per row held through the
   *        terms: how many it did. Each element takes its terms in ascending order and is rounded as
   *        \ref subtract_combined_vectors's are. GCC keeps the scalar block's rows in memory.
   */
  template <native_scalar T>
  std::size_t subtract_rows_vectors(T*          y,
                                    std::size_t ldy,
                                    const T*    f,
                                    std::size_t ldf,
                                    const T*    x,
                                    std::size_t ldx,
                                    std::size_t terms,
                                    std::size_t count)
  {
    using lane = typename native_vector<T>::type;
    constexpr std::size_t width {native_vector_bytes / sizeof(T)};
    const std::size_t     done  {count - (count % width)};
    for (std::size_t i {0}; i < done; i += width) {
      std::array<lane, product_rows> held {};
#  pragma GCC unroll 8
      for (std::size_t r {0}; r < product_rows; ++r) {
        std::memcpy(&held[r], y + (r * ldy) + i, sizeof(lane));
      }
      for (std::size_t t {0}; t < terms; ++t) {
        lane row;
        std::memcpy(&row, x + (t * ldx) + i, sizeof(lane));
#  pragma GCC unroll 8
        for (std::size_t r {0}; r < product_rows; ++r) {
          const T factor {f[(r * ldf) + t]};
          held[r] -= factor * row;
        }
      }
#  pragma GCC unroll 8
      for (std::size_t r {0}; r < product_rows; ++r) {
        std::memcpy(y + (r * ldy) + i, &held[r], sizeof(lane));
      }
    }
    return done;
  }

  //! \brief The leading elements of `y[i] += f · x[i]`, a whole number of native vectors: how many it did.
  template <native_scalar T>
  std::size_t add_scaled_vectors(T*          y,
                                 const T*    x,
                                 const T&    f,
                                 std::size_t count)
  {
    using lane = typename native_vector<T>::type;
    constexpr std::size_t width {native_vector_bytes / sizeof(T)};
    const std::size_t     done  {count - (count % width)};
    for (std::size_t i {0}; i < done; i += width) {
      lane yv;
      lane xv;
      std::memcpy(&yv, y + i, sizeof(lane));
      std::memcpy(&xv, x + i, sizeof(lane));
      yv += f * xv;
      std::memcpy(y + i, &yv, sizeof(lane));
    }
    return done;
  }

  /*!
   * \brief The leading elements of `y[i] += f · x[i]` of complex numbers, a whole number of native vectors of their
   *        parts: how many it did. Each product's four part products rounded apart, then `re·re − im·im` and
   *        `re·im + im·re`, then added to `y` (\ref complex_scaled_add's arithmetic): its statements apart, so no
   *        multiply-add is fused, and the swapped parts' sign a multiplication by ±1, exact.
   */
  template <split_complex C>
  std::size_t add_scaled_vectors(C*          y,
                                 const C*    x,
                                 const C&    f,
                                 std::size_t count)
  {
    using R    = C::value_type;
    using lane = typename native_vector<R>::type;
    constexpr std::size_t width {native_vector_bytes / sizeof(R)}; // parts in a vector: an even count
    auto* const           out   {reinterpret_cast<R*>(y)};         // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a complex number is an array of its two parts
    const auto* const     in    {reinterpret_cast<const R*>(x)};   // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): as above
    lane                  real_part;
    lane                  imaginary_part;
    lane                  sign;
    for (std::size_t k {0}; k < width; ++k) {
      real_part[k]      = f.real();
      imaginary_part[k] = f.imag();
      sign[k]           = (k % 2 == 0) ? R {-1} : R {1};
    }
    const std::size_t parts {2 * count};
    const std::size_t done  {parts - (parts % width)};
    for (std::size_t i {0}; i < done; i += width) {
      lane yv;
      lane xv;
      std::memcpy(&yv, out + i, sizeof(lane));
      std::memcpy(&xv, in + i, sizeof(lane));
      std::array<R, width> pairs_swapped {}; // as complex_dot_sums's
      for (std::size_t k {0}; k < width; ++k) {
        pairs_swapped[k] = xv[k ^ 1U];
      }
      lane swapped;
      std::memcpy(&swapped, pairs_swapped.data(), sizeof(lane));
      const lane straight       {real_part * xv};            // re·re, re·im
      const lane crossed        {imaginary_part * swapped};  // im·im, im·re
      const lane signed_crossed {sign * crossed};            // −im·im, +im·re
      const lane product        {straight + signed_crossed}; // re·re − im·im, re·im + im·re
      yv = yv + product;
      std::memcpy(out + i, &yv, sizeof(lane));
    }
    return done / 2;
  }

#endif

  /*!
   * \brief One tile of a matrix product kernel, \p rows × \p cols of C (at most \p Rows × \p Cols, leading dimension
   *        \p ldc), through \p full, which computes a whole tile in place given its first element and leading
   *        dimension: a whole tile in C itself, a partial one in a copy whose outside is zero. Only that copy is
   *        zeroed: zeroing it for every tile, whole ones included, took a twelfth of an x86-64 product's time.
   *        With \p fresh, C holds nothing yet: it is not read.
   */
  template <std::size_t Rows,
            std::size_t Cols,
            typename T,
            typename Full>
  void through_edge(T*          c,
                    std::size_t ldc,
                    std::size_t rows,
                    std::size_t cols,
                    Full        full,
                    bool        fresh = false) noexcept
  {
    if (rows == Rows && cols == Cols) {
      full(c, ldc);
      return;
    }
    std::array<T, Rows * Cols> edge {};
    for (std::size_t i {0}; !fresh && i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        edge[(i * Cols) + j] = c[(i * ldc) + j];
      }
    }
    full(edge.data(), Cols);
    for (std::size_t i {0}; i < rows; ++i) {
      for (std::size_t j {0}; j < cols; ++j) {
        c[(i * ldc) + j] = edge[(i * Cols) + j];
      }
    }
  }

  //! \brief \p full's tile of its first \p R rows, or of \p rows of them where fewer (\ref through_rows).
  template <std::size_t R,
            typename T,
            typename Full>
  void rows_of_tile(std::size_t rows,
                    T*          c,
                    std::size_t ldc,
                    Full&       full) noexcept
  {
    if constexpr (R > 1) {
      if (rows < R) {
        rows_of_tile<R - 1>(rows, c, ldc, full);
        return;
      }
    }
    full.template operator()<R>(c, ldc);
  }

  /*!
   * \brief \ref through_edge for a tile \p full computes for any count of its rows up to \p Rows, its template
   *        argument: a tile of its whole \p Cols columns and fewer rows computed in C itself, those rows alone (one
   *        row of complex products had six rows' multiply-adds computed through a whole tile); any other through a
   *        copy, as through_edge, its rows alone computed there too. Each element of C has the same operations
   *        either way.
   */
  template <std::size_t Rows,
            std::size_t Cols,
            typename T,
            typename Full>
  void through_rows(T*          c,
                    std::size_t ldc,
                    std::size_t rows,
                    std::size_t cols,
                    Full        full) noexcept
  {
    if (cols == Cols) {
      rows_of_tile<Rows>(rows, c, ldc, full);
      return;
    }
    through_edge<Rows, Cols>(c, ldc, rows, cols, [&](T* tile, std::size_t ld) noexcept { rows_of_tile<Rows>(rows, tile, ld, full); });
  }

  //! \brief No leading elements in vectors, for a type no native vector holds.
  template <typename T>
  std::size_t subtract_scaled_vectors(T* /*y*/,
                                      const T* /*x*/,
                                      const T& /*f*/,
                                      std::size_t /*count*/)
  {
    return 0;
  }

  //! \brief Only `x[0]`, the one \p best and \p at come in with, for a type no native vector holds.
  template <typename T,
            typename Magnitude>
  std::size_t largest_magnitude_vectors(const T* /*x*/,
                                        std::size_t /*count*/,
                                        Magnitude& /*best*/,
                                        std::size_t& /*at*/)
  {
    return 1;
  }

  //! \brief No leading blocks in vectors, for a type no native vector holds or a compiler that vectorises the
  //!        scalar block itself (Clang).
  template <typename T>
  std::size_t subtract_combined_vectors(T* /*y*/,
                                        const T* /*f*/,
                                        const T* /*x*/,
                                        std::size_t /*ldx*/,
                                        std::size_t /*terms*/,
                                        std::size_t /*count*/)
  {
    return 0;
  }

  //! \brief No leading columns in vectors, for a type no native vector holds or a compiler that vectorises the
  //!        scalar block itself (Clang).
  template <typename T>
  std::size_t subtract_rows_vectors(T* /*y*/,
                                    std::size_t /*ldy*/,
                                    const T* /*f*/,
                                    std::size_t /*ldf*/,
                                    const T* /*x*/,
                                    std::size_t /*ldx*/,
                                    std::size_t /*terms*/,
                                    std::size_t /*count*/)
  {
    return 0;
  }

  //! \brief No leading elements in vectors, for a type no native vector holds.
  template <typename T>
  std::size_t add_scaled_vectors(T* /*y*/,
                                 const T* /*x*/,
                                 const T& /*f*/,
                                 std::size_t /*count*/)
  {
    return 0;
  }

  //! \brief `Σ row[i] · v[i]` and `out[i] += row[i] · f`, in order, for a type no native vector holds.
  template <typename T>
  [[nodiscard]] T symmetric_row(const T*    row,
                                const T*    v,
                                const T&    f,
                                T*          out,
                                std::size_t count)
  {
    const T factor {f}; // read once: it may be an element of v
    T       total  {};
    for (std::size_t i {0}; i < count; ++i) {
      total  += row[i] * v[i];
      out[i] += row[i] * factor;
    }
    return total;
  }

  //! \brief \ref symmetric_rows one column at a time, for a type no native vector holds.
  template <typename T>
  [[nodiscard]] std::array<T, symmetric_row_group> symmetric_rows(const T*    rows,
                                                                  std::size_t n,
                                                                  const T*    v,
                                                                  T*          out,
                                                                  std::size_t i)
  {
    return symmetric_rows_tail(rows, n, v, out, i, 0, {});
  }

  //! \brief `Σ x[i] · y[i]`, in order, for a type no native vector holds.
  template <typename T>
  [[nodiscard]] T dot_product(const T*    x,
                              const T*    y,
                              std::size_t count)
  {
    T total {};
    for (std::size_t i {0}; i < count; ++i) {
      total += x[i] * y[i];
    }
    return total;
  }

  //! \brief `Σ conj(x[i]) · y[i]`, in order, where no native vector holds the parts.
  template <typename T>
  [[nodiscard]] T conjugate_dot_product(const T*    x,
                                        const T*    y,
                                        std::size_t count)
  {
    T total {};
    for (std::size_t i {0}; i < count; ++i) {
      total += std::conj(x[i]) * y[i];
    }
    return total;
  }

  //! \brief \ref dot_product of each row of \p m with \p x, for a type no native vector holds.
  template <typename T>
  void row_dots(const T*    m,
                std::size_t ld,
                std::size_t rows,
                const T*    x,
                std::size_t count,
                T*          out)
  {
    for (std::size_t r {0}; r < rows; ++r) {
      out[r] = dot_product(m + (r * ld), x, count);
    }
  }

  /*!
   * \brief `a · b`, as `std::operator*` computes it, in line. libc++'s complex product (the four products and their
   *        sums as statements of their own, so unfused) is copied here, its rescue of a product whose parts are both
   *        NaN left to it: where it was a call, out of line in a translation unit as large as the Python extension,
   *        it took 45 % of a complex LU of order 48. Elsewhere (libstdc++, whose product the compiler expands) and for
   *        a real `T`, the operator itself.
   */
  template <typename T>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE T operator_times(const T& a,
                                                         const T& b)
  {
    return a * b;
  }

#if defined(_LIBCPP_VERSION)
  //! \brief \ref operator_times of two complex numbers under libc++: its product's statements, its rescue its own.
  template <typename R>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE std::complex<R> operator_times(const std::complex<R>& a,
                                                                       const std::complex<R>& b)
  {
    const R ac {a.real() * b.real()};
    const R bd {a.imag() * b.imag()};
    const R ad {a.real() * b.imag()};
    const R bc {a.imag() * b.real()};
    const R x  {ac - bd};
    const R y  {ad + bc};
    if (std::isnan(x) && std::isnan(y)) [[unlikely]] {
      return a * b;
    }
    return {x, y};
  }

#endif

  /*!
   * \brief `y[i] -= f · x[i]` for \p count elements of \p y and \p x, which do not overlap. Each element is
   *        computed exactly as that scalar statement computes it (its product rounded before its difference, or
   *        fused with it where the compiler contracts the statement); the arguments follow the expression, since
   *        a compiler may contract `f · x` and `x · f` of complex numbers differently. Under GCC, over native
   *        vectors where `T` has them: at `-O2` GCC leaves the scalar loop scalar, unable to rule out an overlap
   *        without a check it will not add. Clang vectorises the scalar loop itself, with that check, and better
   *        than these vectors (an LU solve of order 128 on arm64 took 19 % longer through them). For `double`,
   *        gemm.hpp's overload chooses the x86-64 units at run time, a fused multiply-add per element there.
   */
  template <typename T>
  void subtract_product(T*          y,
                        const T&    f,
                        const T*    x,
                        std::size_t count)
  {
    const T factor {f}; // read once, as a scalar loop would: it may be an element of y's array
    for (std::size_t i {subtract_scaled_vectors(y, x, factor, count)}; i < count; ++i) {
      y[i] -= operator_times(factor, x[i]);
    }
  }

  /*!
   * \brief `held − factor · x` for the scalar blocks beside GCC's vectors, rounded as those vectors round it: under GCC
   *        the product a statement of its own, since GCC fuses no multiply-add of its vectors but contracts a scalar
   *        expression where its target has the instruction (an x86-64-v3 baseline, the default of Ubuntu 26.04's GCC
   *        on GitHub's runners, or arm64), and a row would then be rounded two ways, split by the count each call
   *        gets (an inverse of order 129 by column slices on two threads: 2700 of its entries changed). Elsewhere the
   *        expression as written, as the compiler rounds it (Clang vectorises these blocks itself, with no vectors of
   *        ours beside them).
   */
  template <typename T>
  [[nodiscard]] NUMERICAL_ALWAYS_INLINE T less_product(T        held,
                                                       const T& factor,
                                                       const T& x)
  {
#if defined(__GNUC__) && !defined(__clang__)
    const T product {factor * x};
    return held - product;
#else
    return held - (factor * x);
#endif
  }

  /*!
   * \brief `y[i] -= Σₜ f[t] · x[(t · ldx) + i]` for \p count elements of \p y, \p terms rows of \p x apart by \p ldx:
   *        \ref subtract_product for each term in ascending order, so each element is computed as that sequence of
   *        calls computes it. For `double`, gemm.hpp's overload holds the elements in registers through the terms.
   */
  template <typename T>
  void subtract_products(T*          y,
                         const T*    f,
                         const T*    x,
                         std::size_t ldx,
                         std::size_t terms,
                         std::size_t count)
  {
    for (std::size_t t {0}; t < terms; ++t) {
      subtract_product(y, f[t], x + (t * ldx), count);
    }
  }

  /*!
   * \brief \ref subtract_products for a real `T`: eight elements of \p y held in a local array through the terms,
   *        which the compiler keeps in registers, where each term was a call through the whole row. Each element
   *        takes its terms in the same order as a sequence of \ref subtract_product gives them (an LU solve of order
   *        64 and four columns on arm64: 18 → 8.5 µs), and the same value under Clang, and under GCC on x86-64, which
   *        fuses neither; under GCC on arm64 the vectors of \ref subtract_combined_vectors and
   *        \ref subtract_scaled_vectors round apart and the scalar statements fused, and their splits differ.
   */
  template <typename T>
  requires std::is_floating_point_v<T>
  void subtract_products(T*          y,
                         const T*    f,
                         const T*    x,
                         std::size_t ldx,
                         std::size_t terms,
                         std::size_t count)
  {
    std::size_t i {subtract_combined_vectors(y, f, x, ldx, terms, count)};
    // Blocks of 32, then of 8, 4, 2 and 1, each element a chain of its own through the terms: four multiply-adds a
    // cycle wait on their last one, and 8 elements held four chains (arm64, an inverse of order 128: 151 → 137 µs);
    // a narrower rest still takes the terms across its elements at once, where element by element each waited on
    // the last term (four columns of an LU solve of order 128 on arm64: 112 → 92 µs, the factorisation 75).
    const auto blocks = [&]<std::size_t Width>(std::integral_constant<std::size_t, Width>) {
                          for (; i + Width <= count; i += Width) {
                            std::array<T, Width> held {};
                            std::copy_n(y + i, Width, held.begin());
                            for (std::size_t t {0}; t < terms; ++t) {
                              const T        factor {f[t]};
                              const T* const row    {x + (t * ldx) + i};
                              for (std::size_t u {0}; u < Width; ++u) {
                                held[u] = less_product(held[u], factor, row[u]);
                              }
                            }
                            std::copy_n(held.begin(), Width, y + i);
                          }
                        };
    blocks(std::integral_constant<std::size_t, 32> {});
    blocks(std::integral_constant<std::size_t, 8> {});
    blocks(std::integral_constant<std::size_t, 4> {});
    blocks(std::integral_constant<std::size_t, 2> {});
    blocks(std::integral_constant<std::size_t, 1> {});
  }

  /*!
   * \brief \ref subtract_products for \ref product_rows rows of `y` at once, \p ldy apart, each with its own factors
   *        (\p ldf apart in \p f) on the same rows of \p x: `y_r[i] -= Σₜ f_r[t] · x[(t · ldx) + i]`. Each element takes
   *        the statement of \ref subtract_products, a term at a time in ascending order, so the same value; each element
   *        of `x` read serves every row, and the rows' chains of multiply-adds advance together, where a row alone
   *        waits on its last one through each term.
   */
  template <typename T>
  requires std::is_floating_point_v<T>
  void subtract_rows(T*          y,
                     std::size_t ldy,
                     const T*    f,
                     std::size_t ldf,
                     const T*    x,
                     std::size_t ldx,
                     std::size_t terms,
                     std::size_t count)
  {
    constexpr std::size_t width {4}; // four columns of eight rows: 32 values, which arm64's registers hold
    std::size_t           i     {subtract_rows_vectors(y, ldy, f, ldf, x, ldx, terms, count)};
    const auto            columns = [&]<std::size_t Width>(std::integral_constant<std::size_t, Width>) {
                                      for (; i + Width <= count; i += Width) {
                                        std::array<std::array<T, Width>, product_rows> held {};
                                        for (std::size_t r {0}; r < product_rows; ++r) {
                                          std::copy_n(y + (r * ldy) + i, Width, held[r].begin());
                                        }
                                        for (std::size_t t {0}; t < terms; ++t) {
                                          const T* const row {x + (t * ldx) + i};
                                          for (std::size_t r {0}; r < product_rows; ++r) {
                                            const T factor {f[(r * ldf) + t]};
                                            for (std::size_t u {0}; u < Width; ++u) {
                                              held[r][u] = less_product(held[r][u], factor, row[u]);
                                            }
                                          }
                                        }
                                        for (std::size_t r {0}; r < product_rows; ++r) {
                                          std::copy_n(held[r].begin(), Width, y + (r * ldy) + i);
                                        }
                                      }
                                    };
    columns(std::integral_constant<std::size_t, width> {});
    columns(std::integral_constant<std::size_t, 1> {});
  }

  //! \brief `y[i] -= x[i] · f`, as the other \ref subtract_product (a real product is the same either way round).
  template <typename T>
  void subtract_product(T*          y,
                        const T*    x,
                        const T&    f,
                        std::size_t count)
  {
    const T factor {f}; // read once, as a scalar loop would: it may be an element of y's array
    for (std::size_t i {subtract_scaled_vectors(y, x, factor, count)}; i < count; ++i) {
      y[i] -= operator_times(x[i], factor);
    }
  }

  //! \brief `y += f · x` of one complex number, its part products rounded apart as libc++'s operator computes them
  //!        (\ref add_scaled_vectors's arithmetic, for the elements past its vectors).
  template <split_complex C>
  void complex_scaled_add(C&       y,
                          const C& f,
                          const C& x)
  {
    using R = C::value_type;
    const R ac {f.real() * x.real()};
    const R bd {rounded_alone(f.imag() * x.imag())};
    const R ad {f.real() * x.imag()};
    const R bc {rounded_alone(f.imag() * x.real())};
    const R re {ac - bd};
    const R im {ad + bc};
    y = C {y.real() + re, y.imag() + im};
  }

  //! \brief \ref add_product of complex numbers: vectors of their parts, then \ref complex_scaled_add, every element
  //!        the same arithmetic.
  template <split_complex C>
  void add_product(C*          y,
                   const C&    f,
                   const C*    x,
                   std::size_t count)
  {
    const C factor {f}; // read once, as a scalar loop would: it may be an element of y's array
    for (std::size_t i {add_scaled_vectors(y, x, factor, count)}; i < count; ++i) {
      complex_scaled_add(y[i], factor, x[i]);
    }
  }

  //! \brief `y += f · x` of one element, as \ref add_product computes each of its elements.
  template <typename T>
  void add_one_product(T&       y,
                       const T& f,
                       const T& x)
  {
    y += operator_times(f, x);
  }

  //! \brief \ref add_one_product of complex numbers: \ref complex_scaled_add, as \ref add_product computes them.
  template <split_complex C>
  void add_one_product(C&       y,
                       const C& f,
                       const C& x)
  {
    complex_scaled_add(y, f, x);
  }

  //! \brief `y[i] += f · x[i]`, as \ref subtract_product.
  template <typename T>
  void add_product(T*          y,
                   const T&    f,
                   const T*    x,
                   std::size_t count)
  {
    const T factor {f}; // read once, as a scalar loop would: it may be an element of y's array
    for (std::size_t i {add_scaled_vectors(y, x, factor, count)}; i < count; ++i) {
      y[i] += operator_times(factor, x[i]);
    }
  }

#if defined(__GNUC__)
  //! \brief The 16 bytes of `double` and of `float` bits \ref all_finite checks at once (GCC sets no vector size on a
  //!        type that depends on a template parameter).
  using finite_lanes_64 = std::uint64_t __attribute__((vector_size(16)));
  //! \brief See \ref finite_lanes_64.
  using finite_lanes_32 = std::uint32_t __attribute__((vector_size(16)));
#endif

  /*!
   * \brief Whether the \p count values at \p x are all finite: a NaN or an infinity has every exponent bit set, the
   *        one exponent that one more carries into the sign bit. One pass with no early exit and no comparison, an
   *        integer AND, add and OR (a check per element and an exit at the first was a tenth of an LU of order 128;
   *        the comparison per element, one M1 Pro core: 6.4 → 8.5 values a nanosecond). Under GCC and Clang four
   *        vectors of 16 bytes a step, whatever the compiler would vectorise: GCC at -O2 (the arm64 wheels')
   *        vectorised the plain loop not at all, at -O3 by one vector (1089 doubles, one arm64 core: GCC -O2
   *        541 → 132 ns, -O3 299 → 132, Clang level at 132; one x86-64 core, GCC 13 -O3 271 → 163 ns, Clang 18
   *        level); a Cholesky factorisation of order 33 lost a fifth of its time to the plain loop under GCC -O2.
   */
  template <typename R>
  requires std::is_same_v<R, double> || std::is_same_v<R, float>
  [[nodiscard]] bool all_finite(const R*    x,
                                std::size_t count) noexcept
  {
    using bits_t = std::conditional_t<sizeof(R) == 8, std::uint64_t, std::uint32_t>;
    constexpr unsigned fraction {static_cast<unsigned>(std::numeric_limits<R>::digits - 1)}; // the fraction's bits, below the exponent's
    constexpr bits_t   carry    {bits_t {1} << fraction};
    constexpr bits_t   exponent {((bits_t {1} << ((8U * sizeof(R)) - fraction - 1U)) - 1U) << fraction};
    constexpr unsigned sign     {(8U * sizeof(R)) - 1U};
    bits_t             flagged  {0};
    std::size_t        i        {0};
#if defined(__GNUC__)
    using lanes = std::conditional_t<sizeof(R) == 8, finite_lanes_64, finite_lanes_32>;
    constexpr std::size_t width     {16 / sizeof(R)};
    constexpr lanes       exponents {lanes {} + exponent};
    constexpr lanes       carries   {lanes {} + carry};
    lanes                 first     {};
    lanes                 second    {};
    lanes                 third     {};
    lanes                 fourth    {};
    for (; i + (4 * width) <= count; i += 4 * width) {
      std::array<lanes, 4> bits {};
      std::memcpy(bits.data(), x + i, sizeof(bits));
      first  |= (bits[0] & exponents) + carries;
      second |= (bits[1] & exponents) + carries;
      third  |= (bits[2] & exponents) + carries;
      fourth |= (bits[3] & exponents) + carries;
    }
    const lanes all {first | second | third | fourth};
    for (std::size_t lane {0}; lane < width; ++lane) {
      flagged |= all[lane];
    }
#endif
    for (; i < count; ++i) {
      bits_t bits {};
      std::memcpy(&bits, x + i, sizeof(bits));
      flagged |= (bits & exponent) + carry;
    }
    return (flagged >> sign) == 0;
  }
} // namespace numerical::detail

#endif // NUMERICAL_SIMD_HPP
