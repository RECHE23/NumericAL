/*!
 * \file reproducible.hpp
 * \brief The reproducible mode: the same bits on every processor, operating system and compiler, on any number of threads.
 */
#ifndef NUMERICAL_REPRODUCIBLE_HPP
#define NUMERICAL_REPRODUCIBLE_HPP

#include <atomic>

namespace numerical {
  namespace detail {
    //! \brief Whether the reproducible mode is on: \ref numerical::reproducible reads it, \ref numerical::set_reproducible sets it.
    [[nodiscard]] inline std::atomic<bool>& reproducible_flag() noexcept
    {
      static std::atomic<bool> on {false};
      return on;
    }
  } // namespace detail

  //! \brief Whether the reproducible mode is on (\ref set_reproducible).
  [[nodiscard]] inline bool reproducible() noexcept
  {
    return detail::reproducible_flag().load(std::memory_order_relaxed);
  }

  /*!
   * \brief Turns the reproducible mode on or off, off at first: on, the same operands give the same bits on every processor,
   *        operating system and compiler. Products are those of `gemm_path::portable` whatever \ref limit_gemm_path allows (on
   *        AVX2 by registers twice as wide, the same bits), the elementary functions are this library's own, and none is rounded as
   *        a NumPy, a SciPy or a C library beside it would. The headers must be compiled with `-ffp-contract=off`. A call under
   *        way on another thread may end half in one mode, half in the other.
   * \return Whether it was on.
   */
  inline bool set_reproducible(bool on) noexcept
  {
    return detail::reproducible_flag().exchange(on, std::memory_order_relaxed);
  }
} // namespace numerical

#endif // NUMERICAL_REPRODUCIBLE_HPP
