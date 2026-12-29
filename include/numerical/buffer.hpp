/*!
 * \file buffer.hpp
 * \brief \ref numerical::buffer, the storage of the library's vectors, matrices and tensors: a std::vector whose
 *        elements constructed with no value are left uninitialised.
 */
#ifndef NUMERICAL_BUFFER_HPP
#define NUMERICAL_BUFFER_HPP

#include "core/floating_point.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <mutex>

// A function kept out of its callers, in the spelling each compiler takes.
#if !defined(NUMERICAL_OUT_OF_LINE)
#  if defined(_MSC_VER) && !defined(__clang__)
#    define NUMERICAL_OUT_OF_LINE __declspec(noinline)
#  else
#    define NUMERICAL_OUT_OF_LINE [[gnu::noinline]] // NOLINT(cppcoreguidelines-macro-usage): an attribute, which no function can stand for
#  endif
#endif

#if defined(__linux__)
#  include <sys/mman.h>
#endif

namespace numerical {

  namespace detail {

    //! \brief The most workspaces a thread registers (\ref on_release): one per kind, scalar type and slot, a few dozen
    //!        where every type is used (the C++ tests' thread: 34), so that registering allocates nothing (their
    //!        accessors throw nothing).
    inline constexpr std::size_t thread_release_places {256};

    //! \brief The calling thread's steps that empty the workspaces it keeps between calls, each registered by the
    //!        workspace when the thread first makes it (\ref on_release), and their count.
    struct thread_release_steps
    {
      std::array<void (*)(), thread_release_places> steps {};  //!< The steps, in their order of registration.
      std::size_t                                   count {0}; //!< How many.
    };

    //! \brief The calling thread's \ref thread_release_steps.
    [[nodiscard]] inline thread_release_steps& thread_releases() noexcept
    {
      thread_local thread_release_steps steps;
      return steps;
    }

    //! \brief Registers \p step among the calling thread's \ref thread_releases, while a place is left (a workspace past
    //!        them is not freed by \ref release_thread_memory). \return Whether it was, for a `thread_local`'s
    //!        initialiser beside the workspace it empties.
    inline bool on_release(void (*step)()) noexcept
    {
      thread_release_steps& registered {thread_releases()};
      if (registered.count == thread_release_places) {
        return false;
      }
      registered.steps[registered.count] = step;
      ++registered.count;
      return true;
    }

    //! \brief Empties every workspace the calling thread keeps between calls: its \ref thread_releases, in turn.
    inline void release_thread_memory()
    {
      const thread_release_steps& registered {thread_releases()};
      for (std::size_t i {0}; i < registered.count; ++i) {
        registered.steps[i]();
      }
    }

    /*!
     * \brief Blocks freed and kept for the next buffer that fits one: a fresh block's pages are each faulted in and
     *        zeroed by the system at their first write, on the thread that writes it (glibc hands a large freed block
     *        back to the system unless the next request is of its very size; macOS's allocator likewise), where a kept
     *        block's are already in place. \p Places blocks at most, each under \p Largest bytes, the newest kept: a
     *        block freed while every place is taken frees the one kept longest. The first allocation one fits, with
     *        no more than half of it unused, takes it. Blocks aligned on \p Alignment.
     */
    template <std::size_t Alignment,
              std::size_t Places,
              std::size_t Largest>
    class kept_blocks
    {
    public:

      //! \brief The alignment of a block.
      static constexpr std::size_t alignment {Alignment};

      //! \brief The bytes from which a freed block is freed at once, not kept.
      static constexpr std::size_t largest {Largest};

      //! \brief The process's blocks, never destroyed: a buffer of static storage may be freed after any destructor.
      [[nodiscard]] static kept_blocks& shared()
      {
        static kept_blocks* const blocks {new kept_blocks}; // NOLINT(cppcoreguidelines-owning-memory): lives as long as the process
        return *blocks;
      }

      kept_blocks() = default;

      //! \brief Frees the blocks still kept.
      ~kept_blocks()
      {
        for (const block& b : kept_) {
          if (b.start != nullptr) {
            ::operator delete(b.start, std::align_val_t {alignment});
          }
        }
      }

      kept_blocks(const kept_blocks&)            = delete;
      kept_blocks& operator=(const kept_blocks&) = delete;
      kept_blocks(kept_blocks&&)                 = delete;
      kept_blocks& operator=(kept_blocks&&)      = delete;

      //! \brief A kept block of at least \p bytes and under twice as many, its size in \p got; nullptr if none.
      [[nodiscard]] std::byte* take(std::size_t  bytes,
                                    std::size_t& got) noexcept
      {
        const std::lock_guard<std::mutex> held {lock_};
        block*                            best {nullptr};
        for (block& b : kept_) {
          if (b.start != nullptr && b.bytes >= bytes && b.bytes / 2 < bytes && (best == nullptr || b.bytes < best->bytes)) {
            best = &b;
          }
        }
        if (best == nullptr) {
          return nullptr;
        }
        got = best->bytes;
        return std::exchange(best->start, nullptr);
      }

      /*!
       * \brief Keeps the block at \p start of \p bytes if it is under \ref largest, in place of the block kept
       *        longest when every place is taken (that one freed): the blocks of the sizes in use stay, those of a
       *        size no longer asked for leave. False, the block not kept, if it is too large.
       */
      [[nodiscard]] bool keep(std::byte*  start,
                              std::size_t bytes) noexcept
      {
        if (bytes >= largest) {
          return false;
        }
        std::byte* evicted {nullptr};
        {
          const std::lock_guard<std::mutex> held  {lock_};
          block*                            place {&kept_[0]};
          for (block& b : kept_) {
            if (b.start == nullptr || b.order < place->order) {
              place = &b;
              if (b.start == nullptr) {
                break;
              }
            }
          }
          evicted = place->start;
          *place  = block {start, bytes, ++kept_count_};
        }
        if (evicted != nullptr) {
          ::operator delete(evicted,
                            std::align_val_t {alignment});
        }
        return true;
      }

      //! \brief Frees every block kept (\ref numerical::release_memory).
      void clear() noexcept
      {
        std::array<block, Places> freed {};
        {
          const std::lock_guard<std::mutex> held {lock_};
          freed = std::exchange(kept_, std::array<block, Places> {});
        }
        for (const block& b : freed) {
          if (b.start != nullptr) {
            ::operator delete(b.start, std::align_val_t {alignment});
          }
        }
      }

    private:

      struct block
      {
        std::byte*  start {nullptr}; //!< The block's start, nullptr for a free place.
        std::size_t bytes {0};       //!< Its size.
        std::size_t order {0};       //!< When it was kept, the least the longest.
      };

      std::mutex                lock_;
      std::array<block, Places> kept_       {};
      std::size_t               kept_count_ {0};
    };

#if defined(__linux__)
    //! \brief The huge-page blocks (2 MiB aligned) of \ref default_init_allocator: two, each under 64 MiB.
    using kept_huge_blocks = kept_blocks<std::size_t {1} << 21U, 2, std::size_t {1} << 26U>;

    //! \brief The bytes from which a buffer asks Linux for huge pages (see \ref default_init_allocator).
    inline constexpr std::size_t huge_pages_least {std::size_t {1} << 24U};

    //! \brief The bytes under which a buffer's block is a kept one of 4 KiB pages: \ref huge_pages_least.
    inline constexpr std::size_t kept_pages_largest {huge_pages_least};
#else
    //! \brief The bytes under which a buffer's block is a kept one, no huge pages asked: 32 MiB, four of them at most
    //!        128 MiB kept.
    inline constexpr std::size_t kept_pages_largest {std::size_t {1} << 25U};
#endif

    /*!
     * \brief The blocks of 4 KiB pages of \ref default_init_allocator, from \ref kept_pages_least bytes: four, each under
     *        \ref kept_pages_largest.
     */
    using kept_page_blocks = kept_blocks<std::size_t {4096}, 4, kept_pages_largest>;

    /*!
     * \brief The fewest bytes a buffer takes a kept block of 4 KiB pages for (\ref kept_page_blocks); below it, from
     *        \ref kept_middle_least, a block of \ref kept_middle_blocks.
     */
    inline constexpr std::size_t kept_pages_least {std::size_t {1} << 20U};

    /*!
     * \brief The blocks of 4 KiB pages of \ref default_init_allocator from \ref kept_middle_least bytes and under
     *        \ref kept_pages_least, eight of them, so at most 8 MiB kept, apart from the larger ones, which they would
     *        otherwise evict. A call works with several of these at once (an `ldl` of order 200, complex: its copy, its panels'
     *        workspaces, `L` and `D` of 640 KB each), each fresh from the system allocator faulted in and zeroed again
     *        at its first write (glibc's from 128 KiB, which it maps or trims): of its 2.2 ms on an AVX2 core, 0.4 ms.
     *        macOS's allocator keeps these pages itself. A block is kept under 1 MiB + 8 KiB: past the 1 MiB + 4 KiB
     *        a buffer just under \ref kept_pages_least takes, its pages rounded with the widest offset.
     */
    using kept_middle_blocks = kept_blocks<std::size_t {4096}, 8, kept_pages_least + std::size_t {8192}>;

    /*!
     * \brief The fewest bytes a buffer takes a kept block of \ref kept_middle_blocks for: below, the allocator's own
     *        free lists reuse what is freed.
     */
    inline constexpr std::size_t kept_middle_least {std::size_t {1} << 17U};

    //! \brief Whether \p T is a `std::complex` of a floating-point type.
    template <typename T>
    inline constexpr bool is_complex_number {false};

    //! \brief \ref is_complex_number of `std::complex<R>`.
    template <std::floating_point R>
    inline constexpr bool is_complex_number<std::complex<R>> {true};

    /*!
     * \brief The allocator of \ref numerical::buffer. An element constructed with no value is default-initialised, so a
     *        `double` keeps whatever its memory held, where std::allocator zeroes it; one constructed with a value is
     *        constructed from it. A result written in full is then written once, by the threads that compute it,
     *        not zeroed first on one of them (a product of order 512 on eight arm64 threads spent a fifth of its time
     *        in that zeroing). Not derived from std::allocator: a container allocates through the allocator's
     *        `allocate_at_least` where it has one (C++23's std::allocator has), which would hand it std::allocator's
     *        storage, without the header \ref deallocate reads before a kept block's data.
     */
    template <typename T>
    struct default_init_allocator
    {
      using value_type                             = T;              //!< The element type.
      using propagate_on_container_move_assignment = std::true_type; //!< A container moved into takes the other's storage, as with std::allocator.
      using is_always_equal                        = std::true_type; //!< Stateless: one frees what another gave.

      //! \brief The allocator of another element type, as std::allocator_traits rebinds it.
      template <typename U>
      struct rebind
      {
        using other = default_init_allocator<U>; //!< The rebound allocator.
      };

      default_init_allocator() noexcept = default;

      //! \brief From the allocator of another element type: stateless, as std::allocator.
      template <typename U>
      // NOLINTNEXTLINE(hicpp-explicit-conversions,google-explicit-constructor): the containers rebind an allocator by this conversion
      explicit (false) default_init_allocator(const default_init_allocator<U>& /*other*/) noexcept
      {}

#if defined(__linux__)
      //! \brief The size of a huge page, and the alignment of a buffer that asks for them.
      static constexpr std::size_t huge_page {kept_huge_blocks::alignment};

      //! \brief The bytes from which a buffer asks Linux for huge pages (`MADV_HUGEPAGE`; distributions leave
      //!        transparent huge pages to the program, as `madvise`): fewer translations for the decompositions'
      //!        strided passes (six x86-64 AVX2 cores, order 2048: `inverse` −23 %, `solve` −19 %, `cholesky` −23 %,
      //!        order 3072 −14 to −20 %, order 1448 unchanged). Below it, a fresh result's 2 MiB pages were each faulted
      //!        in, zeroed, on one thread, where the threads that write it share its 4 KiB ones: a product of order 512
      //!        took 1.34 ms, 1.14 without.
      static constexpr std::size_t huge_least {huge_pages_least};

      //! \brief The data's offset past its huge page's start goes round 64 multiples of 4 KiB, plus room for the
      //!        start's address: buffers that all began on a 2 MiB boundary fell on the same cache sets (a product of
      //!        order 512 with every operand so aligned: 1.49 ms, 1.15 apart).
      static constexpr std::size_t huge_colours {64};

      //! \brief Whether \p n elements take huge pages: from \ref huge_least bytes, a count whose bytes overflow left to
      //!        std::allocator, which refuses it.
      [[nodiscard]] static constexpr bool on_huge_pages(std::size_t n) noexcept
      {
        return n <= (static_cast<std::size_t>(-1) - huge_page) / sizeof(T) && n * sizeof(T) >= huge_least;
      }

#endif

      //! \brief The data's offset past a kept block's start goes round 16 multiples of 256 bytes past a cache line that
      //!        holds the block's size and the offset: blocks all page-aligned fall on the same cache sets.
      static constexpr std::size_t page_colours {16};

      //! \brief Whether \p n elements take a block of 4 KiB pages kept when freed (\ref kept_page_blocks): from
      //!        \ref kept_pages_least bytes and under \ref kept_pages_largest (from it, on Linux, huge pages).
      [[nodiscard]] static constexpr bool on_kept_pages(std::size_t n) noexcept
      {
        return n < kept_pages_largest / sizeof(T) && n * sizeof(T) >= kept_pages_least;
      }

      //! \brief Whether \p n elements take a block of \ref kept_middle_blocks, from \ref kept_middle_least bytes and
      //!        under \ref kept_pages_least.
      [[nodiscard]] static constexpr bool on_middle_pages(std::size_t n) noexcept
      {
        return n < kept_pages_least / sizeof(T) && n * sizeof(T) >= kept_middle_least;
      }

      //! \brief `n` elements: on huge pages from their least bytes on Linux, in a kept block of 4 KiB pages from
      //!        \ref kept_pages_least, else std::allocator's; a block's size and the data's distance from its start kept
      //!        before the data.
      [[nodiscard]] T* allocate(std::size_t n)
      {
#if defined(__linux__)
        if (on_huge_pages(n)) {
          static std::atomic<std::size_t> colour {0};
          const std::size_t               offset {((colour.fetch_add(1) % huge_colours) * 4096) + alignof(std::max_align_t) * 4};
          std::size_t                     bytes  {((offset + (n * sizeof(T))) + huge_page - 1) / huge_page * huge_page};
          std::byte*                      start  {kept_huge_blocks::shared().take(bytes, bytes)};
          if (start == nullptr) {
            start = static_cast<std::byte*>(::operator new(bytes, std::align_val_t {huge_page}));
            (void)madvise(start, bytes, MADV_HUGEPAGE);                                        // a hint: the pages stay 4 KiB where the system declines
          }
          return placed(start, offset, bytes);
        }
#endif
        if (on_kept_pages(n)) {
          return allocate_kept<kept_page_blocks>(n);
        }
        if (on_middle_pages(n)) {
          return allocate_kept<kept_middle_blocks>(n);
        }
        return std::allocator<T> {}.allocate(n);
      }

      //! \brief Frees what \ref allocate gave for \p n elements.
      void deallocate(T         * at,
                      std::size_t n) noexcept
      {
#if defined(__linux__)
        if (on_huge_pages(n)) {
          deallocate_kept<kept_huge_blocks>(at);
          return;
        }
#endif
        if (on_kept_pages(n)) {
          deallocate_kept<kept_page_blocks>(at);
          return;
        }
        if (on_middle_pages(n)) {
          deallocate_kept<kept_middle_blocks>(at);
          return;
        }
        std::allocator<T> {}.deallocate(at, n);
      }

      //! \brief `n` elements in a block of 4 KiB pages, one \p Kept keeps if it has one that fits, else a fresh one, at
      //!        one of \ref page_colours offsets past its start.
      template <typename Kept>
      [[nodiscard]] static T* allocate_kept(std::size_t n)
      {
        constexpr std::size_t           page   {Kept::alignment};
        // The block's size from the widest offset, whatever this one's: a count of elements then always asks for one
        // size of block, so a buffer takes the block one of its size freed (sized from its own offset, a colour of 8
        // or more took a page more than one below it, and found no kept block that fitted).
        constexpr std::size_t           widest {64 + ((page_colours - 1) * 256)};
        static std::atomic<std::size_t> colour {0};
        const std::size_t               offset {64 + ((colour.fetch_add(1) % page_colours) * 256)};
        std::size_t                     bytes  {((widest + (n * sizeof(T))) + page - 1) / page * page};
        std::byte*                      start  {Kept::shared().take(bytes, bytes)};
        if (start == nullptr) {
          start = static_cast<std::byte*>(::operator new(bytes, std::align_val_t {page}));
        }
        return placed(start, offset, bytes);
      }

      //! \brief The data at \p offset into the block at \p start of \p bytes, the offset and the size kept before it.
      [[nodiscard]] static T* placed(std::byte*  start,
                                     std::size_t offset,
                                     std::size_t bytes) noexcept
      {
        std::byte* const data {start + offset};
        std::memcpy(data - sizeof(std::size_t), &offset, sizeof(std::size_t));      // the start, as the data's distance from it
        std::memcpy(data - (2 * sizeof(std::size_t)), &bytes, sizeof(std::size_t)); // the block's size
        return reinterpret_cast<T*>(data);                                          // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): storage for T, aligned past max_align_t
      }

      /*!
       * \brief Frees the block \ref allocate gave from \p at, kept by \p Kept where it takes it. Out of line: inlined
       *        where a small buffer's size is known (a QR's columns of 40 complex numbers), GCC 14 took the read before
       *        \p at for one past the buffer's bounds (-Warray-bounds), though a buffer of that size never comes here.
       */
      template <typename Kept>
      NUMERICAL_OUT_OF_LINE static void deallocate_kept(T* at) noexcept
      {
        auto* const data   {reinterpret_cast<std::byte*>(at)}; // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): the storage's bytes
        std::size_t offset {};
        std::size_t bytes  {};
        std::memcpy(&offset, data - sizeof(std::size_t), sizeof(std::size_t));
        std::memcpy(&bytes, data - (2 * sizeof(std::size_t)), sizeof(std::size_t));
        if (!Kept::shared().keep(data - offset, bytes)) {
          ::operator delete(data - offset,
                            std::align_val_t {Kept::alignment});
        }
      }

      //! \brief Default-initialises the element at \p at.
      template <typename U>
      requires (!is_complex_number<U>)
      void construct(U* at) noexcept(std::is_nothrow_default_constructible_v<U>)
      {
        ::new (static_cast<void*>(at)) U;
      }

      //! \brief \ref construct of a complex number, whose default constructor zeroes: left as its memory holds it, as a
      //!        `double` is (an implicit-lifetime type: trivial copies and destructor), so that a complex result written
      //!        in full is written once (a `complex128` product of 914 × 337 spent 172 of its 414 µs zeroing it). Built
      //!        without NDEBUG, it holds NaN parts instead, so that code that relied on zeros fails.
      template <typename U>
      requires is_complex_number<U>
      void construct([[maybe_unused]] U* at) noexcept
      {
#ifndef NDEBUG
        const typename U::value_type                nan   {std::numeric_limits<typename U::value_type>::quiet_NaN()};
        const std::array<typename U::value_type, 2> parts {nan, nan};
        std::memcpy(static_cast<void*>(at), parts.data(), sizeof(parts)); // its two parts ([complex.numbers])
#endif
      }

      //! \brief Constructs the element at \p at from \p args.
      template <typename U,
                typename ... Args>
      void construct(U   *     at,
                     Args&&... args)
      {
        ::new (static_cast<void*>(at)) U(std::forward<Args>(args)...);
      }
    };

    //! \brief Any two of these allocators are equal: stateless, each frees what another gave.
    template <typename T,
              typename U>
    [[nodiscard]] constexpr bool operator==(const default_init_allocator<T>& /*left*/,
                                            const default_init_allocator<U>& /*right*/) noexcept
    {
      return true;
    }

    /*!
     * \brief Element-wise equality of a \ref numerical::buffer and a std::vector, found by argument-dependent lookup
     *        through the allocator: code that compared a tensor's elements with a std::vector keeps doing so.
     */
    template <typename T>
    [[nodiscard]] bool operator==(const std::vector<T, default_init_allocator<T>>& buffer,
                                  const std::vector<T>&                            other)
    {
      return std::equal(buffer.begin(), buffer.end(), other.begin(), other.end());
    }
  } // namespace detail

  /*!
   * \brief The storage of \ref vector, \ref matrix and \ref tensor, namely a std::vector whose `buffer<T>(n)` and `resize(n)`
   *        leave a `double` or a complex number uninitialised, for a result about to be written in full. `buffer<T>(n, T {})` zeroes, as
   *        `std::vector<T>(n)` does.
   */
  template <typename T>
  using buffer = std::vector<T, detail::default_init_allocator<T>>;
} // namespace numerical

#endif // NUMERICAL_BUFFER_HPP
