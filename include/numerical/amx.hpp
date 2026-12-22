/*!
 * \file amx.hpp
 * \brief The matrix coprocessor of Apple's M-series chips (AMX), for the `double` matrix product.
 *
 * Apple documents no instruction for it; the encodings used here are the ones the AMX has kept from the M1
 * to the M4 for loads, stores and the 64-bit fused multiply-add. Each core reaches it through instructions
 * the assembler emits as raw words, so no compiler support is needed and the library stays header-only.
 *
 * Because the instructions are not documented, the path is used only where it is known to work:
 * - it is compiled only for arm64 macOS, and not at all under `NUMERICAL_NO_AMX`;
 * - it is used only on a chip whose CPU family is one of the M1 to M4 families (which the A14 and A15 share), so
 *   no other chip can meet an instruction it lacks, and not in a virtual machine;
 * - on first use a product computed through it must equal, to the bit, the same product computed by
 *   `std::fma` in ascending order of the depth; else the path stays off for the process;
 * - \ref numerical::limit_gemm_path keeps products off it at run time, and the Python package reads
 *   `NUMERICAL_AMX=0`: under such a cap, not even the self-test runs.
 *
 * Every element of C is a chain of fused multiply-adds in ascending order of the depth, so a product through
 * the AMX is the same on any number of threads; it differs from the vector path's separately rounded products
 * in the last bits, as any fused product does.
 */
#ifndef NUMERICAL_AMX_HPP
#define NUMERICAL_AMX_HPP

#include <algorithm>
#include <array>
#include <cstring>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "simd.hpp"

#if defined(__APPLE__)
#  include <TargetConditionals.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX && !defined(NUMERICAL_NO_AMX)
#  define NUMERICAL_AMX_COMPILED // the AMX path is compiled in (tested with #ifdef only)
#  include <sys/sysctl.h>
#endif

namespace numerical::detail {

#ifdef NUMERICAL_AMX_COMPILED
  //! \brief The AMX instruction numbers this file emits.
  enum class amx_op : unsigned
  {
    ldx   = 0,  //!< Load 64 bytes into an X register.
    ldy   = 1,  //!< Load 64 bytes into a Y register.
    ldz   = 4,  //!< Load 64 bytes into a Z row.
    stz   = 5,  //!< Store a Z row's 64 bytes.
    fma64 = 10, //!< `double` fused multiply-add, as an outer product in matrix mode, or lane by lane in vector mode.
    fma32 = 12, //!< `float` fused multiply-add, as an outer product in matrix mode.
  };

  /*!
   * \brief Emits AMX instruction \p Op with \p operand in a general register. The instruction word carries the
   *        register's number: `0%1` reads the assembler's `xN` as the literal `0xN`, which the arithmetic turns
   *        back into N (`0x1N` is 16 + N, less 6).
   */
  template <amx_op Op>
  inline void amx(std::uint64_t operand) noexcept
  {
    __asm__ volatile (".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" // NOLINT(hicpp-no-assembler): no compiler emits the AMX
                      :
                      : "i" (static_cast<unsigned>(Op)), "r" (operand)
                      : "memory");
  }

  /*!
   * \brief Turns the AMX on for this thread (\p Off false) or off (true): its registers exist only between the
   *        two, and the system saves them with the thread's state.
   */
  template <bool Off>
  inline void amx_switch() noexcept
  {
    __asm__ volatile ("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + %0)" // NOLINT(hicpp-no-assembler): no compiler emits the AMX
                      :
                      : "i" (static_cast<unsigned>(Off))
                      : "memory");
  }

  //! \brief The AMX on for a scope of one thread.
  class amx_session
  {
  public:

    amx_session() noexcept
    {
      amx_switch<false>();
    }

    amx_session(const amx_session&)            = delete;
    amx_session& operator=(const amx_session&) = delete;
    amx_session(amx_session&&)                 = delete;
    amx_session& operator=(amx_session&&)      = delete;

    ~amx_session()
    {
      amx_switch<true>();
    }
  };

  //! \brief The operand of a load or store: the address in the low 56 bits, the register or row above.
  [[nodiscard]] inline std::uint64_t amx_address(const void  * at,
                                                 std::uint64_t index) noexcept
  {
    return (index << 56U) | reinterpret_cast<std::uintptr_t>(at); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the instruction takes the address as an integer
  }

  //! \brief The rows of one group of \ref amx_dot_rows_f64: one Z row each.
  inline constexpr std::size_t amx_dot_group {8};

  /*!
   * \brief `out[i] = Σⱼ m[i·ld + j] · x[j]` for \p rows rows of \p count elements, on the AMX of the calling thread
   *        (inside an \ref amx_session), eight rows at a time: each row's Z row takes, lane by lane, one fused
   *        multiply-add per eight elements (`fma64` in vector mode), x loaded once for the eight rows. Lane `l` of a
   *        row sums its elements `j ≡ l (mod 8)` in ascending order of `j`, as a chain of fused multiply-adds (the
   *        last ones, past a multiple of eight, by `std::fma`), and the row's sum is its lanes added from 0 to 7.
   *        From the L2 cache, a row's 64 bytes a load: one M1 core, order 256, 5.7 µs, eight rows of NEON 8.1.
   */
  inline void amx_dot_rows_f64(const double* m,
                               std::size_t   ld,
                               std::size_t   rows,
                               const double* x,
                               std::size_t   count,
                               double*       out) noexcept
  {
    alignas(64) static constexpr std::array<double, 8> zero            {};
    alignas(64) std::array<std::array<double, 8>, amx_dot_group> lanes {};
    const std::size_t whole                                            {count - (count % 8)};
    for (std::size_t r0 {0}; r0 < rows; r0 += amx_dot_group) {
      const std::size_t group {std::min(amx_dot_group, rows - r0)};
      for (std::size_t r {0}; r < group; ++r) {
        amx<amx_op::ldz>(amx_address(zero.data(), r));
      }
      for (std::size_t j {0}; j < whole; j += 8) {
        amx<amx_op::ldx>(amx_address(x + j, 0));
        for (std::size_t r {0}; r < group; ++r) {
          amx<amx_op::ldy>(amx_address(m + ((r0 + r) * ld) + j, r));
          amx<amx_op::fma64>((std::uint64_t {1} << 63U) | (std::uint64_t {r} << 20U) | (std::uint64_t {r} *64U)); // vector mode: Z row r += X0 ∘ Y r
        }
      }
      for (std::size_t r {0}; r < group; ++r) { // every row stored before any is read: a read right behind its store waited on it
        amx<amx_op::stz>(amx_address(lanes[r].data(), r));
      }
      for (std::size_t r {0}; r < group; ++r) {
        for (std::size_t j {whole}; j < count; ++j) {
          lanes[r][j % 8] = std::fma(m[((r0 + r) * ld) + j], x[j], lanes[r][j % 8]);
        }
        double sum {lanes[r][0]};
        for (std::size_t l {1}; l < 8; ++l) {
          sum += lanes[r][l];
        }
        out[r0 + r] = sum;
      }
    }
  }

  //! \brief The rows of C one AMX tile covers: four Y registers of eight `double`.
  inline constexpr std::size_t amx_mr {32};

  //! \brief The columns of C one AMX tile covers: two X registers of eight `double`.
  inline constexpr std::size_t amx_nr {16};

  //! \brief The multiply-adds from which the AMX runs a product (\ref amx_suits, \ref amx_suits_f32). Since its
  //!        operands' last partial slivers are packed by rows and B's read in place, a product of 2^11 multiply-adds
  //!        and more ran faster there than on the vector tile but for the shapes those rules leave out; the rule tuned
  //!        before (16 rows and columns, or 2^16 multiply-adds) sent the thin ones to the vector tile, up to 5.7 times
  //!        as long (one M1 Pro core, 15 × 653 by 653 × 132 floats: 46.8 µs on the vector tile, 9.4 on the AMX).
  inline constexpr std::size_t amx_least_work {std::size_t {1} << 11U};

  //! \brief The vector tile's slivers (4 rows by 12 columns of C) from which the AMX runs a `double` product within one
  //!        of its own tiles, \ref amx_one_tile_depth deep or more (\ref amx_suits): the AMX computes its whole tile at
  //!        each step of the depth, the vector tile one sliver after another (one M1 Pro core, 20 × 526 by 526 × 13: 18.7
  //!        µs on the vector tile, two slivers per four rows; 8.7 on the AMX).
  inline constexpr std::size_t amx_one_tile_slivers {5};

  //! \brief The depth from which a product within one AMX tile of \ref amx_one_tile_slivers runs there: shallower,
  //!        packing A for the AMX took longer than the vector tile's product (one M1 Pro core, 12 × 67 by 67 × 13: 1.6
  //!        times as long).
  inline constexpr std::size_t amx_one_tile_depth {128};

  /*!
   * \brief Whether the AMX runs a `double` product of \p m × \p k by \p k × \p n: \ref amx_least_work multiply-adds,
   *        a C within one tile's rows and columns (\ref amx_mr × \ref amx_nr) excepted unless it takes the vector tile
   *        \ref amx_one_tile_slivers slivers of 4 × 12 or more, \ref amx_one_tile_depth deep or more. The vector tile
   *        computes the same chains of fused multiply-adds, the same bits. One M1 Pro core, on 281 random shapes of 2^10
   *        to 2^23 multiply-adds: 1.046 times the faster of the two in all, the slowest 2.5; by the rule tuned before,
   *        1.15 and 3.4. Within one tile, on three draws of 300 random products (seeds 13, 17 and 19), one core and
   *        eight threads: those the slivers move 0.73 to 0.79 times as long (geometric means), none longer than the
   *        timer's noise; the whole tile only, the shallow and the narrow up to 2.5 times as long.
   */
  [[nodiscard]] constexpr bool amx_suits(std::size_t m,
                                         std::size_t n,
                                         std::size_t k) noexcept
  {
    const std::size_t slivers         {((m + 3) / 4) * ((n + 11) / 12)};
    const bool        within_one_tile {m < amx_mr && n < amx_nr && (slivers < amx_one_tile_slivers || k < amx_one_tile_depth)};
    return m * n * k >= amx_least_work && !within_one_tile;
  }

  //! \brief The rows and columns of one `float` tile of \ref amx_full_tile_f32: four 16 × 16 accumulators.
  inline constexpr std::size_t amx_f32_side {32};

  /*!
   * \brief Whether the AMX runs a `float` product of \p m × \p k by \p k × \p n: \ref amx_least_work multiply-adds,
   *        fewer than 8 rows and 24 columns excepted (the vector tile up to 1.6 times as fast). One M1 Pro core, on
   *        281 random shapes: 1.033 times the faster of the AMX and the vector tile in all, the slowest 1.9; by the
   *        rule tuned before (a width of whole tiles, or 16 rows, 28 columns and 2^16 multiply-adds, or 64 rows to a
   *        depth of 64), 1.38 and 5.7.
   */
  [[nodiscard]] constexpr bool amx_suits_f32(std::size_t m,
                                             std::size_t n,
                                             std::size_t k) noexcept
  {
    return m * n * k >= amx_least_work && (m >= 8 || n >= 24);
  }

  /*!
   * \brief Whether the AMX's packing outruns the plain loop for a `double` product of \p m × \p k by \p k × \p n
   *        (\ref plain_loop_pays): 16 rows and columns, or 2^16 multiply-adds outside one tile. Below, a shallow
   *        product took up to three times as long packed on the AMX as in the plain loop (one M1 Pro core, 280 × 14
   *        by 14 × 11: 2.5 µs in the plain loop, 7.8 packed).
   */
  [[nodiscard]] constexpr bool amx_outruns_plain_loop(std::size_t m,
                                                      std::size_t n,
                                                      std::size_t k) noexcept
  {
    const bool within_one_tile {m < amx_mr && n < amx_nr};
    return (m >= 16 && n >= 16) || (m * n * k >= (std::size_t {1} << 16U) && !within_one_tile);
  }

  //! \brief The longest rows of B the AMX reads in place, unpacked: X loads a row's 16 elements as they lie, and
  //!        packing them took a fifth of a small product (M1 Pro, order 64: 5.5 → 4.3 µs, 256: 130 → 104 µs); rows
  //!        further apart cost more in translations than packing (order 1024: +8 %, 2048: +35 %).
  inline constexpr std::size_t amx_in_place_stride {512};

  /*!
   * \brief The depth loop of a tile: for each step, A's 32 elements into Y and B's 16 into X, and one fused outer
   *        product per accumulator of Z (see \ref amx_full_tile_f64), the one loop of the whole and the partial
   *        tiles. Out of line and aligned, so the loop, a few instructions past the entry, spans two fetch blocks of
   *        64 bytes wherever the linker puts it: inline, it fell where its caller fell, three blocks in one binary.
   * \param[in] kc  The panel depth.
   * \param[in] ap  The A sliver: \p kc columns of \ref amx_mr elements.
   * \param[in] bp  The B sliver: \p kc rows of \ref amx_nr elements.
   * \param[in] ldb The distance between the sliver's rows.
   */
  [[gnu::noinline, gnu::aligned(64)]] inline void amx_depth_f64(std::size_t   kc,
                                                                const double* ap,
                                                                const double* bp,
                                                                std::size_t   ldb) noexcept
  {
    for (std::size_t p {0}; p < kc; ++p) {
      const double* const a {ap + (p * amx_mr)};
      const double* const b {bp + (p * ldb)};
      for (std::uint64_t ya {0}; ya < 4; ++ya) {
        amx<amx_op::ldy>(amx_address(a + (ya * 8), ya));
      }
      amx<amx_op::ldx>(amx_address(b, 0));
      amx<amx_op::ldx>(amx_address(b + 8, 1));
      for (std::uint64_t ya {0}; ya < 4; ++ya) {
        for (std::uint64_t xb {0}; xb < 2; ++xb) {
          // Matrix mode: Z row (2·ya + xb), X register xb (64 bytes each), Y register ya.
          amx<amx_op::fma64>((((ya * 2) + xb) << 20U) | ((xb * 64) << 10U) | (ya * 64));
        }
      }
    }
  }

  //! \brief Zeros for each of the 64 Z rows: the accumulators of a tile that C does not hold yet (`fresh`) loaded from
  //!        them, where C zeroed first was written once and read once more. Each row its own 64 bytes: loaded from one
  //!        row, the loads waited on each other (one M1 Pro core, floats: 73 × 20 by 20 × 446 12.2 µs zeroed, 11.8 from
  //!        one row, 8.9 from each its own; order 256 33.6, 42.5, 31.8; order 64 1.42, 1.92, 1.21).
  inline constexpr std::size_t amx_zero_count                                   {512}; //!< \ref amx_zero_rows' doubles: 64 Z rows of eight.
  alignas(64) inline constexpr std::array<double, amx_zero_count> amx_zero_rows {};

  //! \brief The zeros \ref amx_zero_rows holds for Z row \p z.
  [[nodiscard]] inline const double* amx_zeros(std::uint64_t z) noexcept
  {
    return amx_zero_rows.data() + (8 * z);
  }

  /*!
   * \brief `C += Aₚ·Bₚ` for one whole tile of C (\ref amx_mr × \ref amx_nr) over a panel of depth \p kc,
   *        on the AMX of the calling thread (inside an \ref amx_session).
   *
   * The eight 8×8 accumulators of the Z registers hold the tile: accumulator `2·ya + xb` holds rows
   * `8·ya …` and columns `8·xb …`, its row `j` in Z row `8·j + 2·ya + xb`. Each step of the depth loads A's
   * 32 elements into Y and B's 16 into X, and one fused outer product per accumulator adds them in.
   * \param[in]     kc   The panel depth.
   * \param[in]     ap   The A sliver: \p kc columns of \ref amx_mr elements.
   * \param[in]     bp   The B sliver: \p kc rows of \ref amx_nr elements.
   * \param[in]     ldb  The distance between the sliver's rows: \ref amx_nr packed, B's own read in place.
   * \param[in,out] tile The tile's first element, in a row-major C.
   * \param[in]     ld   The distance between C's rows.
   */
  inline void amx_full_tile_f64(std::size_t   kc,
                                const double* ap,
                                const double* bp,
                                std::size_t   ldb,
                                double*       tile,
                                std::size_t   ld,
                                bool          fresh = false) noexcept
  {
    for (std::uint64_t ya {0}; ya < 4; ++ya) {
      for (std::uint64_t xb {0}; xb < 2; ++xb) {
        for (std::uint64_t j {0}; j < 8; ++j) {
          const double* const from {fresh ? amx_zeros((j * 8) + (ya * 2) + xb) : tile + (((ya * 8) + j) * ld) + (xb * 8)};
          amx<amx_op::ldz>(amx_address(from, (j * 8) + (ya * 2) + xb));
        }
      }
    }
    amx_depth_f64(kc, ap, bp, ldb);
    for (std::uint64_t ya {0}; ya < 4; ++ya) {
      for (std::uint64_t xb {0}; xb < 2; ++xb) {
        for (std::uint64_t j {0}; j < 8; ++j) {
          amx<amx_op::stz>(amx_address(tile + (((ya * 8) + j) * ld) + (xb * 8), (j * 8) + (ya * 2) + xb));
        }
      }
    }
  }

  //! \brief \ref amx_depth_f64 for `float`: each step A's 32 elements into two Y registers and B's 32 into two X
  //!        registers, one fused outer product per accumulator (`fma32`, 16 × 16).
  [[gnu::noinline, gnu::aligned(64)]] inline void amx_depth_f32(std::size_t  kc,
                                                                const float* ap,
                                                                const float* bp,
                                                                std::size_t  ldb) noexcept
  {
    for (std::size_t p {0}; p < kc; ++p) {
      const float* const a {ap + (p * amx_f32_side)};
      const float* const b {bp + (p * ldb)};
      amx<amx_op::ldy>(amx_address(a, 0));
      amx<amx_op::ldy>(amx_address(a + 16, 1));
      amx<amx_op::ldx>(amx_address(b, 0));
      amx<amx_op::ldx>(amx_address(b + 16, 1));
      for (std::uint64_t ya {0}; ya < 2; ++ya) {
        for (std::uint64_t xb {0}; xb < 2; ++xb) {
          amx<amx_op::fma32>((((ya * 2) + xb) << 20U) | ((xb * 64) << 10U) | (ya * 64));
        }
      }
    }
  }

  //! \brief The depth loop of a tile of `double` (\ref amx_depth_f64), by its operands' type.
  inline void amx_depth(std::size_t   kc,
                        const double* ap,
                        const double* bp,
                        std::size_t   ldb) noexcept
  {
    amx_depth_f64(kc, ap, bp, ldb);
  }

  //! \brief The depth loop of a tile of `float` (\ref amx_depth_f32), by its operands' type.
  inline void amx_depth(std::size_t  kc,
                        const float* ap,
                        const float* bp,
                        std::size_t  ldb) noexcept
  {
    amx_depth_f32(kc, ap, bp, ldb);
  }

  //! \brief The matrix-mode multiply-add of the scalar \p T: `fma32` for `float`.
  template <typename T>
  inline constexpr amx_op amx_multiply_add {amx_op::fma32};

  //! \brief \ref amx_multiply_add of `double`: `fma64`.
  template <>
  inline constexpr amx_op amx_multiply_add<double> {amx_op::fma64};

  /*!
   * \brief \ref amx_depth for a tile whose rows fill \p bands of its accumulators down and whose columns fill \p halves
   *        of them across: those accumulators' operands alone loaded and their products alone taken. The others' Z rows
   *        lie outside C and are never read; each element inside C takes the same products in the same order as in
   *        the whole tile, so the same bits. A product of 6 rows took all four bands of a `double` tile, 26 rows of it
   *        sums of zeros.
   */
  template <typename T,
            std::uint64_t Bands,
            std::uint64_t Halves>
  [[gnu::noinline, gnu::aligned(64)]] void amx_depth_part(std::size_t kc,
                                                          const T*    ap,
                                                          const T*    bp,
                                                          std::size_t ldb) noexcept
  {
    constexpr std::size_t lanes        {64 / sizeof(T)}; // a register's elements
    for (std::size_t p {0}; p < kc; ++p) {
      const T* const a {ap + (p * amx_mr)};
      const T* const b {bp + (p * ldb)};
      for (std::uint64_t ya {0}; ya < Bands; ++ya) {
        amx<amx_op::ldy>(amx_address(a + (ya * lanes), ya));
      }
      for (std::uint64_t xb {0}; xb < Halves; ++xb) {
        amx<amx_op::ldx>(amx_address(b + (xb * lanes), xb));
      }
      for (std::uint64_t ya {0}; ya < Bands; ++ya) {
        for (std::uint64_t xb {0}; xb < Halves; ++xb) {
          amx<amx_multiply_add<T>>((((ya * 2) + xb) << 20U) | ((xb * 64) << 10U) | (ya * 64));
        }
      }
    }
  }

  //! \brief \ref amx_depth_part of \p Bands bands for \p halves known at run time.
  template <typename T,
            std::uint64_t Bands>
  void amx_depth_part_halves(std::size_t   kc,
                             const T*      ap,
                             const T*      bp,
                             std::size_t   ldb,
                             std::uint64_t halves) noexcept
  {
    if (halves == 1) {
      amx_depth_part<T, Bands, 1>(kc, ap, bp, ldb);
    }
    else {
      amx_depth_part<T, Bands, 2>(kc, ap, bp, ldb);
    }
  }

  //! \brief \ref amx_depth_part of a `double` tile (four bands) for \p bands and \p halves known at run time: each
  //!        pair its own loop, unrolled.
  inline void amx_depth_part(std::size_t   kc,
                             const double* ap,
                             const double* bp,
                             std::size_t   ldb,
                             std::uint64_t bands,
                             std::uint64_t halves) noexcept
  {
    if (bands == 1) {
      amx_depth_part_halves<double, 1>(kc, ap, bp, ldb, halves);
    }
    else if (bands == 2) {
      amx_depth_part_halves<double, 2>(kc, ap, bp, ldb, halves);
    }
    else if (bands == 3) {
      amx_depth_part_halves<double, 3>(kc, ap, bp, ldb, halves);
    }
    else { // every band: a partial tile, so one half (the whole tile goes to amx_depth)
      amx_depth_part<double, 4, 1>(kc, ap, bp, ldb);
    }
  }

  //! \brief \ref amx_depth_part of a `float` tile (two bands).
  inline void amx_depth_part(std::size_t   kc,
                             const float*  ap,
                             const float*  bp,
                             std::size_t   ldb,
                             std::uint64_t bands,
                             std::uint64_t halves) noexcept
  {
    if (bands == 1) {
      amx_depth_part_halves<float, 1>(kc, ap, bp, ldb, halves);
    }
    else { // every band: a partial tile, so one half (the whole tile goes to amx_depth)
      amx_depth_part<float, 2, 1>(kc, ap, bp, ldb);
    }
  }

  /*!
   * \brief \ref amx_full_tile_f64 or \ref amx_full_tile_f32 for a partial tile of \p rows × \p cols, in C itself:
   *        each half row (a Z row's 64 bytes) inside C is loaded and stored in place, one the last column cuts
   *        through a buffer, and those outside are neither (their Z rows sum the zeros beyond A's and B's slivers,
   *        and are never read).
   * \tparam        T    `double` or `float`.
   * \param[in]     kc   The panel depth.
   * \param[in]     ap   The A sliver: \p kc columns of \ref amx_mr elements.
   * \param[in]     bp   The B sliver: \p kc rows of a tile's columns.
   * \param[in]     ldb  The distance between the sliver's rows.
   * \param[in,out] c    The tile's first element, in a row-major C.
   * \param[in]     ldc  The distance between C's rows.
   * \param[in]     rows The tile's rows inside C.
   * \param[in]     cols The tile's columns inside C.
   * \param[in]     fresh C holds nothing yet: the accumulators from zero, C neither read nor zeroed first.
   */
  template <typename T>
  void amx_partial_tile(std::size_t kc,
                        const T*    ap,
                        const T*    bp,
                        std::size_t ldb,
                        T*          c,
                        std::size_t ldc,
                        std::size_t rows,
                        std::size_t cols,
                        bool        fresh = false) noexcept
  {
    static_assert(amx_f32_side == amx_mr, "both tiles have amx_mr rows");
    constexpr std::size_t           lanes {64 / sizeof(T)};                // a half row: one Z row
    constexpr std::uint64_t         bands {amx_mr / lanes};                // accumulators down the tile
    alignas(64) std::array<T, amx_mr * lanes> cut {};                      // the half row the last column cuts, per row
    const std::uint64_t             whole_halves {cols / lanes};           // halves wholly inside C
    const std::size_t               cut_width {cols % lanes};              // the cut half's elements inside C
    const auto                      each_half = [&](auto&& at) {
                                                  for (std::uint64_t ya {0}; ya < bands; ++ya) {
                                                    for (std::uint64_t j {0}; j < lanes; ++j) {
                                                      const std::size_t row {(ya * lanes) + j};
                                                      if (row >= rows) {
                                                        continue;
                                                      }
                                                      for (std::uint64_t xb {0}; xb < 2; ++xb) {
                                                        const std::uint64_t z {(j * 2 * bands) + (ya * 2) + xb};
                                                        if (xb < whole_halves) {
                                                          at(c + (row * ldc) + (xb * lanes), z);
                                                        }
                                                        else if (xb == whole_halves && cut_width != 0) {
                                                          at(cut.data() + (row * lanes), z);
                                                        }
                                                      }
                                                    }
                                                  }
                                                };
    if (cut_width != 0 && !fresh) { // each row's elements by copies of fixed sizes (copy_few), where a loop was a call to memmove
      for (std::size_t row {0}; row < rows; ++row) {
        copy_few(c + (row * ldc) + (whole_halves * lanes), cut_width, cut.data() + (row * lanes));
      }
    }
    each_half([fresh](T* half, std::uint64_t z) { amx<amx_op::ldz>(amx_address(fresh ? static_cast<const void*>(amx_zeros(z)) : half, z)); });
    const std::uint64_t used_bands  {(rows + lanes - 1) / lanes};                          // the accumulators C's rows fill
    const std::uint64_t used_halves {std::min<std::uint64_t>(2, (cols + lanes - 1) / lanes)};
    if (used_bands == bands && used_halves == 2) {
      amx_depth(kc, ap, bp, ldb);
    }
    else {
      amx_depth_part(kc, ap, bp, ldb, used_bands, used_halves);
    }
    each_half([](T* half, std::uint64_t z) { amx<amx_op::stz>(amx_address(half, z)); });
    if (cut_width != 0) {
      for (std::size_t row {0}; row < rows; ++row) {
        copy_few(cut.data() + (row * lanes), cut_width, c + (row * ldc) + (whole_halves * lanes));
      }
    }
  }

  //! \brief `C += Aₚ·Bₚ` for one whole 32 × 32 `float` tile: accumulator `2·ya + xb` holds rows `16·ya …` and
  //!        columns `16·xb …`, its row `j` in Z row `4·j + 2·ya + xb`.
  inline void amx_full_tile_f32(std::size_t  kc,
                                const float* ap,
                                const float* bp,
                                std::size_t  ldb,
                                float*       tile,
                                std::size_t  ld,
                                bool         fresh = false) noexcept
  {
    for (std::uint64_t ya {0}; ya < 2; ++ya) {
      for (std::uint64_t xb {0}; xb < 2; ++xb) {
        for (std::uint64_t j {0}; j < 16; ++j) {
          const void* const from {fresh ? static_cast<const void*>(amx_zeros((j * 4) + (ya * 2) + xb)) : tile + (((ya * 16) + j) * ld) + (xb * 16)};
          amx<amx_op::ldz>(amx_address(from, (j * 4) + (ya * 2) + xb));
        }
      }
    }
    amx_depth_f32(kc, ap, bp, ldb);
    for (std::uint64_t ya {0}; ya < 2; ++ya) {
      for (std::uint64_t xb {0}; xb < 2; ++xb) {
        for (std::uint64_t j {0}; j < 16; ++j) {
          amx<amx_op::stz>(amx_address(tile + (((ya * 16) + j) * ld) + (xb * 16), (j * 4) + (ya * 2) + xb));
        }
      }
    }
  }

  /*!
   * \brief \ref amx_full_tile_f32 for a tile of \p rows × \p cols (at most \ref amx_f32_side each): a whole tile and a
   *        partial one in place (\ref amx_partial_tile), whatever column cuts it. Unlike `double`'s, a partial tile
   *        through a copy (\ref through_edge) was slower for every cut (one M1 Pro core, products of order 24: 1.6 →
   *        2.0–2.9 times the NEON tile's time; 56: 0.6–0.9 → 1.0; 120: 0.4 → 0.55).
   */
  inline void amx_tile_f32(std::size_t  kc,
                           const float* ap,
                           const float* bp,
                           std::size_t  ldb,
                           float*       c,
                           std::size_t  ldc,
                           std::size_t  rows,
                           std::size_t  cols,
                           bool         fresh = false) noexcept
  {
    if (rows == amx_f32_side && cols == amx_f32_side) {
      amx_full_tile_f32(kc, ap, bp, ldb, c, ldc, fresh);
      return;
    }
    amx_partial_tile(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
  }

  /*!
   * \brief \ref amx_full_tile_f64 for a tile of \p rows × \p cols (at most \ref amx_mr × \ref amx_nr); the slivers
   *        beyond it are zero. A whole tile is computed in place; a partial one in place too (\ref amx_partial_tile)
   *        unless its last column cuts its second half row, then through a whole one whose outside is zero
   *        (\ref through_edge). A copy of the tile, written by the core and read by the AMX, then the other way, held
   *        each partial tile behind its lines' write-back to the L2 the AMX reads (M1 Pro, a product of order 48: 4.2
   *        → 2.8 µs, 65: 10.3 → 7.8); a second half cut in place, its first half stored by the AMX and its second
   *        by the core, was slower still than the copy (order 31: 2.7 → 3.2 µs). A tile of eight rows or fewer, the
   *        last of a product whose rows are not a multiple of \ref amx_mr, runs in place too: through the copy, each
   *        such tile cost a microsecond (one M1 Pro core, products of order 100 19.2 → 15.9 µs, 129 32.9 → 28.8, 33
   *        3.7 → 2.5; an SVD or a QR of order 33 −16 %, of order 8 level).
   */
  inline void amx_tile_f64(std::size_t   kc,
                           const double* ap,
                           const double* bp,
                           std::size_t   ldb,
                           double*       c,
                           std::size_t   ldc,
                           std::size_t   rows,
                           std::size_t   cols,
                           bool          fresh = false) noexcept
  {
    if ((rows < amx_mr || cols < amx_nr) && (cols < 8 || cols % 8 == 0)) {
      amx_partial_tile(kc, ap, bp, ldb, c, ldc, rows, cols, fresh);
      return;
    }
    through_edge<amx_mr, amx_nr>(c, ldc, rows, cols, [&](double* tile, std::size_t ld) noexcept { amx_full_tile_f64(kc, ap, bp, ldb, tile, ld, fresh); }, fresh);
  }

  /*!
   * \brief The depth below which \ref gemm_double_elsewhere leaves a `double` product's last `n % 8` columns to the rows'
   *        product (`gemm_rows`, the same bits) and gives the AMX the others: each tile the last column of C cuts
   *        through a half row went through a copy written by the core and read by the AMX (\ref amx_tile_f64), whose
   *        wait a shallow tile does not hide (one M1 Pro core, 261 × 26 by 26 × 48: 4.9 µs; × 49: 23.3, split 10.0).
   *        Deeper, the rows' product of the last columns cost more than the copies it spared (92 × 109 by 109 × 14:
   *        1.3 times as long). On two draws of 300 random products whose columns are no multiple of eight (seeds 19
   *        and 23), one core and eight threads: those it moves 0.85 to 0.88 times as long (geometric means), none
   *        longer than the timer's noise on a second timing.
   */
  inline constexpr std::size_t amx_edge_depth {64};

  //! \brief The fewest elements of A one packing writes past the L1 (\ref amx_pack_a): below, a block of a few
  //!        kilobytes, the round trip to beyond the L2 costs more than the dirty lines it spares (M1 Pro, a product of
  //!        64 × 16 by 16 × 64: +17 % streamed; 64 × 32 by 32 × 64: −21 %).
  inline constexpr std::size_t amx_stream_least {2048};

  /*!
   * \brief A's slivers for \ref amx_full_tile_f64 (\ref amx_mr rows each, stored column by column). From
   *        \ref amx_stream_least elements, the whole slivers are written by non-temporal pair stores: the AMX reads
   *        its operands from the L2 cache, and A's lines left dirty in the core's L1 by ordinary stores held each
   *        product's first tiles back while they were written back (M1 Pro, a product of order 64: 3.78 → 2.88 µs).
   *        A smaller block's slivers, and a last partial one, are written by ordinary stores, the partial one padded
   *        with zeros.
   */
  inline void amx_pack_a(const double* a,
                         std::size_t   lda,
                         std::size_t   rows,
                         std::size_t   kc,
                         double*       out) noexcept
  {
    using pair = double __attribute__((vector_size(16)));
    std::size_t ir {0};
    for (; rows * kc >= amx_stream_least && ir + amx_mr <= rows; ir += amx_mr) {
      double* const sliver {out + (ir * kc)};
      std::size_t   p      {0};
      for (; p + 2 <= kc; p += 2) { // two columns of four rows a step: the rows' pairs read whole, their lanes swapped
        for (std::size_t i {0}; i < amx_mr; i += 4) {
          std::array<pair, 4> row {};
          for (std::size_t r {0}; r < 4; ++r) {
            std::memcpy(&row.at(r), a + ((ir + i + r) * lda) + p, sizeof(pair));
          }
          const pair here_low  {__builtin_shufflevector(row[0], row[1], 0, 2)};
          const pair here_high {__builtin_shufflevector(row[2], row[3], 0, 2)};
          const pair next_low  {__builtin_shufflevector(row[0], row[1], 1, 3)};
          const pair next_high {__builtin_shufflevector(row[2], row[3], 1, 3)};
          __asm__ volatile ("stnp %q0, %q1, [%2]" // NOLINT(hicpp-no-assembler): as below, four elements at once
                            :
                            : "w" (here_low), "w" (here_high), "r" (sliver + (p * amx_mr) + i)
                            : "memory");
          __asm__ volatile ("stnp %q0, %q1, [%2]" // NOLINT(hicpp-no-assembler): as below, four elements at once
                            :
                            : "w" (next_low), "w" (next_high), "r" (sliver + ((p + 1) * amx_mr) + i)
                            : "memory");
        }
      }
      for (; p < kc; ++p) {
        for (std::size_t i {0}; i < amx_mr; i += 2) {
          const double first  {a[((ir + i) * lda) + p]};
          const double second {a[((ir + i + 1) * lda) + p]};
          __asm__ volatile ("stnp %d0, %d1, [%2]" // NOLINT(hicpp-no-assembler): no builtin emits a pair past the L1 under both compilers
                            :
                            : "w" (first), "w" (second), "r" (sliver + (p * amx_mr) + i)
                            : "memory");
        }
      }
    }
    for (; ir + amx_mr <= rows; ir += amx_mr) { // whole slivers below the threshold, the loop free of the padding's test
      double* const sliver {out + (ir * kc)};
      std::size_t   p      {0};
      for (; p + 2 <= kc; p += 2) { // as above, by ordinary stores
        for (std::size_t i {0}; i < amx_mr; i += 2) {
          pair first;
          pair second;
          std::memcpy(&first, a + ((ir + i) * lda) + p, sizeof(pair));
          std::memcpy(&second, a + ((ir + i + 1) * lda) + p, sizeof(pair));
          const pair here {__builtin_shufflevector(first, second, 0, 2)};
          const pair next {__builtin_shufflevector(first, second, 1, 3)};
          std::memcpy(sliver + (p * amx_mr) + i, &here, sizeof(pair));
          std::memcpy(sliver + ((p + 1) * amx_mr) + i, &next, sizeof(pair));
        }
      }
      for (; p < kc; ++p) {
        for (std::size_t i {0}; i < amx_mr; ++i) {
          sliver[(p * amx_mr) + i] = a[((ir + i) * lda) + p];
        }
      }
    }
    // The partial sliver as the whole ones, past the L1 from the same size, the rows past A zeros: element by element
    // down the columns, it took a fifth of a thin product (M1 Pro, one core, 21 × 639 by 639 × 105: 28.4 → 23.1 µs).
    if (ir < rows) {
      double* const sliver {out + (ir * kc)};
      const bool    stream {rows * kc >= amx_stream_least};
      std::size_t   p      {0};
      for (; p + 2 <= kc; p += 2) {
        for (std::size_t i {0}; i < amx_mr; i += 4) {
          std::array<pair, 4> row {};
          for (std::size_t r {0}; r < 4 && ir + i + r < rows; ++r) {
            std::memcpy(&row.at(r), a + ((ir + i + r) * lda) + p, sizeof(pair));
          }
          const pair here_low  {__builtin_shufflevector(row[0], row[1], 0, 2)};
          const pair here_high {__builtin_shufflevector(row[2], row[3], 0, 2)};
          const pair next_low  {__builtin_shufflevector(row[0], row[1], 1, 3)};
          const pair next_high {__builtin_shufflevector(row[2], row[3], 1, 3)};
          if (stream) {
            __asm__ volatile ("stnp %q0, %q1, [%2]" // NOLINT(hicpp-no-assembler): as above, four elements at once
                              :
                              : "w" (here_low), "w" (here_high), "r" (sliver + (p * amx_mr) + i)
                              : "memory");
            __asm__ volatile ("stnp %q0, %q1, [%2]" // NOLINT(hicpp-no-assembler): as above, four elements at once
                              :
                              : "w" (next_low), "w" (next_high), "r" (sliver + ((p + 1) * amx_mr) + i)
                              : "memory");
          }
          else {
            std::memcpy(sliver + (p * amx_mr) + i, &here_low, sizeof(pair));
            std::memcpy(sliver + (p * amx_mr) + i + 2, &here_high, sizeof(pair));
            std::memcpy(sliver + ((p + 1) * amx_mr) + i, &next_low, sizeof(pair));
            std::memcpy(sliver + ((p + 1) * amx_mr) + i + 2, &next_high, sizeof(pair));
          }
        }
      }
      for (; p < kc; ++p) {
        for (std::size_t i {0}; i < amx_mr; ++i) {
          sliver[(p * amx_mr) + i] = ir + i < rows ? a[((ir + i) * lda) + p] : 0.0;
        }
      }
    }
  }

  /*!
   * \brief A's slivers for \ref amx_full_tile_f32 (\ref amx_f32_side rows each, stored column by column), as
   *        \ref amx_pack_a does for `double`: from as many bytes as \ref amx_stream_least elements of `double`, the
   *        whole slivers by non-temporal pair stores, so the AMX does not wait on A's lines dirty in the core's L1; a
   *        smaller block's slivers, and a last partial one, by ordinary stores, the partial one padded with zeros.
   */
  inline void amx_pack_a_f32(const float* a,
                             std::size_t  lda,
                             std::size_t  rows,
                             std::size_t  kc,
                             float*       out) noexcept
  {
    using quad = float __attribute__((vector_size(16)));
    constexpr std::size_t stream_least {amx_stream_least * (sizeof(double) / sizeof(float))};
    // Four rows' four elements as four columns.
    const auto transposed = [](const quad& r0, const quad& r1, const quad& r2, const quad& r3) noexcept {
                              const quad low01  {__builtin_shufflevector(r0, r1, 0, 4, 1, 5)};
                              const quad high01 {__builtin_shufflevector(r0, r1, 2, 6, 3, 7)};
                              const quad low23  {__builtin_shufflevector(r2, r3, 0, 4, 1, 5)};
                              const quad high23 {__builtin_shufflevector(r2, r3, 2, 6, 3, 7)};
                              return std::array<quad, 4> {__builtin_shufflevector(low01, low23, 0, 1, 4, 5), __builtin_shufflevector(low01, low23, 2, 3, 6, 7),
                                                          __builtin_shufflevector(high01, high23, 0, 1, 4, 5), __builtin_shufflevector(high01, high23, 2, 3, 6, 7)};
                            };
    // A column's eight rows, past the L1.
    const auto store = [](const quad& upper, const quad& lower, float* at) noexcept {
                         __asm__ volatile ("stnp %q0, %q1, [%2]" // NOLINT(hicpp-no-assembler): as amx_pack_a, eight elements at once
                                           :
                                           : "w" (upper), "w" (lower), "r" (at)
                                           : "memory");
                       };
    std::size_t           ir           {0};
    for (; rows * kc >= stream_least && ir + amx_f32_side <= rows; ir += amx_f32_side) {
      float* const sliver {out + (ir * kc)};
      std::size_t  p      {0};
      for (; p + 4 <= kc; p += 4) { // four columns of eight rows a step: two blocks of 4 × 4 transposed
        for (std::size_t i {0}; i < amx_f32_side; i += 8) {
          std::array<quad, 8> row {};
          for (std::size_t r {0}; r < 8; ++r) {
            std::memcpy(&row.at(r), a + ((ir + i + r) * lda) + p, sizeof(quad));
          }
          const std::array<quad, 4> upper {transposed(row[0], row[1], row[2], row[3])};
          const std::array<quad, 4> lower {transposed(row[4], row[5], row[6], row[7])};
          float* const              at    {sliver + (p * amx_f32_side) + i};
          store(upper[0], lower[0], at);
          store(upper[1], lower[1], at + amx_f32_side);
          store(upper[2], lower[2], at + (2 * amx_f32_side));
          store(upper[3], lower[3], at + (3 * amx_f32_side));
        }
      }
      for (; p < kc; ++p) {
        for (std::size_t i {0}; i < amx_f32_side; i += 2) {
          const float first  {a[((ir + i) * lda) + p]};
          const float second {a[((ir + i + 1) * lda) + p]};
          __asm__ volatile ("stnp %s0, %s1, [%2]" // NOLINT(hicpp-no-assembler): as amx_pack_a, a pair past the L1
                            :
                            : "w" (first), "w" (second), "r" (sliver + (p * amx_f32_side) + i)
                            : "memory");
        }
      }
    }
    // The rest four columns of eight rows a step as above, the rows past A zeros, a partial sliver past the L1 from the
    // same size: a row of A read along its length, where element by element down the columns took half a thin product
    // (M1 Pro, one core, 21 × 639 by 639 × 105: 28.7 → 19.6 µs).
    for (; ir < rows; ir += amx_f32_side) {
      float* const      sliver {out + (ir * kc)};
      const std::size_t height {std::min(amx_f32_side, rows - ir)};
      const bool        stream {rows * kc >= stream_least}; // only a partial sliver gets here from that size
      std::size_t       p      {0};
      for (; p + 4 <= kc; p += 4) {
        for (std::size_t i {0}; i < amx_f32_side; i += 8) {
          std::array<quad, 8> row {};
          for (std::size_t r {0}; r < 8 && i + r < height; ++r) {
            std::memcpy(&row.at(r), a + ((ir + i + r) * lda) + p, sizeof(quad));
          }
          const std::array<quad, 4> upper {transposed(row[0], row[1], row[2], row[3])};
          const std::array<quad, 4> lower {transposed(row[4], row[5], row[6], row[7])};
          float* const              at    {sliver + (p * amx_f32_side) + i};
          for (std::size_t c {0}; c < 4; ++c) {
            if (stream) {
              store(upper.at(c), lower.at(c), at + (c * amx_f32_side));
            }
            else {
              std::memcpy(at + (c * amx_f32_side), &upper.at(c), sizeof(quad));
              std::memcpy(at + (c * amx_f32_side) + 4, &lower.at(c), sizeof(quad));
            }
          }
        }
      }
      for (; p < kc; ++p) {
        for (std::size_t i {0}; i < amx_f32_side; ++i) {
          sliver[(p * amx_f32_side) + i] = i < height ? a[((ir + i) * lda) + p] : 0.0F;
        }
      }
    }
  }

  //! \brief Whether \p family (Apple's CPUFAMILY_ARM_* values) is one of the M1 to M4 families.
  [[nodiscard]] constexpr bool amx_family_known(std::uint32_t family) noexcept
  {
    switch (family) {
      case 0x1b588bb3U: // FIRESTORM_ICESTORM: M1, M1 Pro, Max, Ultra
      case 0xda33d83dU: // BLIZZARD_AVALANCHE: M2 family
      case 0xfa33415eU: // IBIZA: M3
      case 0x5f4dea93U: // LOBOS: M3 Pro
      case 0x72015832U: // PALMA: M3 Max
      case 0x6f5129acU: // DONAN: M4
      case 0x17d5b93aU: // BRAVA: M4 Pro, Max
        return true;
      default:
        return false;
    }
  }

  //! \brief This chip's CPU family, or 0 (no known family) when the system does not say.
  [[nodiscard]] inline std::uint32_t cpu_family() noexcept
  {
    std::uint32_t family {0};
    std::size_t   size   {sizeof family};
    (void)sysctlbyname("hw.cpufamily", &family, &size, nullptr, 0); // on failure family stays 0
    return family;
  }

  /*!
   * \brief Rows' dot products through the AMX (\ref amx_dot_rows_f64) equal, to the bit, the same lanes summed by
   *        `std::fma`: a whole group of rows and a partial one, a tail past a multiple of eight.
   */
  [[nodiscard]] inline bool amx_dot_self_test() noexcept
  {
    constexpr std::size_t                    rows  {11};
    constexpr std::size_t                    count {21};
    std::array<double, rows * count>         m     {};
    std::array<double, count>                x     {};
    std::array<double, rows>                 got   {};
    std::array<double, rows>                 want  {};
    for (std::size_t i {0}; i < m.size(); ++i) {
      m[i] = std::ldexp(static_cast<double>((i * 37) % 101) - 50.0, -static_cast<int>(i % 9));
    }
    for (std::size_t j {0}; j < count; ++j) {
      x[j] = 1.0 / static_cast<double>((j % 13) + 3);
    }
    for (std::size_t r {0}; r < rows; ++r) {
      std::array<double, 8> lane {};
      for (std::size_t j {0}; j < count; ++j) {
        lane[j % 8] = std::fma(m[(r * count) + j], x[j], lane[j % 8]);
      }
      double sum {lane[0]};
      for (std::size_t l {1}; l < 8; ++l) {
        sum += lane[l];
      }
      want[r] = sum;
    }
    {
      const amx_session on {};
      amx_dot_rows_f64(m.data(), count, rows, x.data(), count, got.data());
    }
    return got == want;
  }

  //! \brief \ref amx_tile_f32 equals, to the bit, the same product by `std::fma` on `float` in ascending order of the
  //!        depth: a full tile and a partial one, all four accumulators, signs and magnitudes mixed.
  [[nodiscard]] inline bool amx_f32_self_test() noexcept
  {
    constexpr std::size_t                          depth {7};
    constexpr std::size_t                          side  {amx_f32_side};
    std::array<float, depth * side>                a     {};
    std::array<float, depth * side>                b     {};
    std::array<float, side * side>                 c     {};
    std::array<float, side * side>                 want  {};
    for (std::size_t i {0}; i < depth * side; ++i) {
      a[i] = std::ldexp(static_cast<float>((i * 37) % 101) - 50.0F, -static_cast<int>(i % 9));
      b[i] = 1.0F / static_cast<float>((i % 13) + 3);
    }
    for (std::size_t i {0}; i < side * side; ++i) {
      c[i]    = static_cast<float>(i % 17) * 0.1F;
      want[i] = c[i];
    }
    for (const std::size_t rows : {side, std::size_t {19}}) {
      const std::size_t cols {rows == side ? side : std::size_t {11}};
      for (std::size_t i {0}; i < rows; ++i) {
        for (std::size_t j {0}; j < cols; ++j) {
          for (std::size_t p {0}; p < depth; ++p) {
            want[(i * side) + j] = std::fma(a[(p * side) + i], b[(p * side) + j], want[(i * side) + j]);
          }
        }
      }
      {
        const amx_session on {};
        amx_tile_f32(depth, a.data(), b.data(), side, c.data(), side, rows, cols);
      }
    }
    return c == want;
  }

  /*!
   * \brief A product through the AMX equals, to the bit, the same product by `std::fma` in ascending order of
   *        the depth: a full tile and a partial one, every accumulator, signs and magnitudes mixed, in `double`
   *        and in `float` (\ref amx_f32_self_test); and the rows' dot products their lanes by `std::fma`
   *        (\ref amx_dot_self_test).
   */
  [[nodiscard]] inline bool amx_self_test() noexcept
  {
    constexpr std::size_t               depth                 {7};
    std::array<double, depth * amx_mr>  a                     {};
    std::array<double, depth * amx_nr>  b                     {};
    std::array<double, amx_mr * amx_nr> c                     {};
    std::array<double, amx_mr * amx_nr> want                  {};
    for (std::size_t i {0}; i < depth * amx_mr; ++i) {
      a[i] = std::ldexp(static_cast<double>((i * 37) % 101) - 50.0, -static_cast<int>(i % 9));
    }
    for (std::size_t i {0}; i < depth * amx_nr; ++i) {
      b[i] = 1.0 / static_cast<double>((i % 13) + 3);
    }
    for (std::size_t i {0}; i < amx_mr * amx_nr; ++i) {
      c[i]    = static_cast<double>(i % 17) * 0.1;
      want[i] = c[i];
    }
    for (const std::size_t rows : {amx_mr, std::size_t {19}}) {
      const std::size_t cols {rows == amx_mr ? amx_nr : std::size_t {11}};
      for (std::size_t i {0}; i < rows; ++i) {
        for (std::size_t j {0}; j < cols; ++j) {
          for (std::size_t p {0}; p < depth; ++p) {
            want[(i * amx_nr) + j] = std::fma(a[(p * amx_mr) + i], b[(p * amx_nr) + j], want[(i * amx_nr) + j]);
          }
        }
      }
      {
        const amx_session on {};
        amx_tile_f64(depth, a.data(), b.data(), amx_nr, c.data(), amx_nr, rows, cols);
      }
    }
    const std::array<bool, 3> passed {c == want, amx_f32_self_test(), amx_dot_self_test()};
    return std::count(passed.begin(), passed.end(), true) == 3; // no branch on a check that only a fault fails
  }

  //! \brief Whether this system runs in a virtual machine, whose host decides what the guest's processor offers.
  [[nodiscard]] inline bool running_virtualised() noexcept
  {
    int         present {0};
    std::size_t size    {sizeof present};
    (void)sysctlbyname("kern.hv_vmm_present", &present, &size, nullptr, 0); // on failure present stays 0
    return present != 0;
  }

  //! \brief Whether the AMX's self-test has run in this process: a cap below the AMX keeps it from running.
  [[nodiscard]] inline std::atomic<bool>& amx_probed() noexcept
  {
    static std::atomic<bool> probed {false};
    return probed;
  }

  //! \brief Whether the AMX of a chip of \p family can be used: a known family, outside a virtual machine, then a
  //!        passing self-test (never run elsewhere: another chip, or a host, may not provide the instructions).
  [[nodiscard]] inline bool amx_usable_on(std::uint32_t family,
                                          bool          virtualised) noexcept
  {
    if (!amx_family_known(family) || virtualised) {
      return false;
    }
    amx_probed().store(true);
    return amx_self_test();
  }

#endif

  //! \brief Whether this chip's AMX can be used: known family and a passing self-test, decided once.
  [[nodiscard]] inline bool amx_usable() noexcept
  {
#ifdef NUMERICAL_AMX_COMPILED
    static const bool usable {amx_usable_on(cpu_family(), running_virtualised())};
    return usable;
#else
    return false;
#endif
  }
} // namespace numerical::detail

#endif // NUMERICAL_AMX_HPP
