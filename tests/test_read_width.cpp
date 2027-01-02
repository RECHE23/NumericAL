// A kernel reads and writes the rows and columns it is given, and none beside them. What lies beside them in a row-major
// array may be another task's, being written: read even to be thrown away, it is a data race. The sanitizers hold this
// file: the address sanitizer with the elements beside each operand made unreadable (it sees a vector of any width, where
// the thread sanitizer instruments accesses of 16 bytes at most), and the thread sanitizer with two threads on one array.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#  define WALLED 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define WALLED 1
#  endif
#endif
#if defined(WALLED) && !defined(_MSC_VER)
#  include <sanitizer/asan_interface.h>
#  define CLOSE(from, bytes) ASAN_POISON_MEMORY_REGION(from, bytes)
#  define OPEN(from, bytes) ASAN_UNPOISON_MEMORY_REGION(from, bytes)
#else
#  define CLOSE(from, bytes) (static_cast<void>(from), static_cast<void>(bytes))
#  define OPEN(from, bytes) (static_cast<void>(from), static_cast<void>(bytes))
#endif

#include <sciforge/test/framework.hpp>
#include "numerical/numerical.hpp"

namespace {
  using numerical::gemm_path;
  using numerical::detail::c_start;

  constexpr std::array<gemm_path, 5> every_path {gemm_path::portable, gemm_path::neon, gemm_path::avx2, gemm_path::avx512, gemm_path::amx};

  template <typename T>
  T beside() // what lies beside an operand: a NaN, which an answer that used it would show
  {
    if constexpr (std::is_integral_v<T>) {
      return std::numeric_limits<T>::max();
    }
    else {
      return T(std::numeric_limits<decltype(std::abs(T {}))>::quiet_NaN());
    }
  }

  template <typename T>
  bool is_number(const T& x) // neither a NaN nor, of a complex number, with a part that is one
  {
    if constexpr (std::is_integral_v<T>) {
      return true;
    }
    else {
      return !std::isnan(std::abs(x));
    }
  }

  template <typename T>
  bool is_mark(const T& x,
               const T& mark) // the very bits; of a long double, whose bytes are not all its value's, a NaN still
  {
    if constexpr (std::is_same_v<T, long double> || std::is_same_v<T, std::complex<long double>>) {
      return !is_number(x);
    }
    else {
      return std::ranges::equal(std::as_bytes(std::span<const T, 1>(&x, 1)), std::as_bytes(std::span<const T, 1>(&mark, 1)));
    }
  }

  // `rows × cols` elements, each row between two stretches of others that no kernel may touch.
  template <typename T>
  class walled
  {
  public:

    walled(std::size_t rows,
           std::size_t cols)
      : rows_ {rows}, cols_ {cols}, elements_((rows + 1) * ld_, beside<T>())
    {
      for (std::size_t i {0}; i < rows; ++i) {
        for (std::size_t j {0}; j < cols; ++j) {
          data()[(i * ld_) + j] = T(static_cast<float>((((i * 7) + (j * 3)) % 11) + 1));
        }
      }
      each_wall([](T* from, std::size_t count) { CLOSE(from, count * sizeof(T)); });
    }

    walled(const walled&)            = delete;
    walled& operator=(const walled&) = delete;
    walled(walled&&)                 = delete;
    walled& operator=(walled&&)      = delete;

    ~walled()
    {
      OPEN(elements_.data(), elements_.size() * sizeof(T));
    }

    [[nodiscard]] T* data() noexcept
    {
      return elements_.data() + wall;
    }

    [[nodiscard]] std::size_t ld() const noexcept
    {
      return ld_;
    }

    // Nothing written beside the rows, and no NaN in them.
    [[nodiscard]] bool kept()
    {
      OPEN(elements_.data(), elements_.size() * sizeof(T));
      bool       same {true};
      const T    mark {beside<T>()};
      each_wall([&same, &mark](const T* from, std::size_t count) {
                  for (const T& x : std::span<const T>(from, count)) {
                    same = same && is_mark(x, mark);
                  }
                });
      for (std::size_t i {0}; i < rows_; ++i) {
        for (std::size_t j {0}; j < cols_; ++j) {
          same = same && is_number(data()[(i * ld_) + j]);
        }
      }
      return same;
    }

  private:

    static constexpr std::size_t wall {16}; // two AVX-512 registers of doubles, one of floats

    template <typename F>
    void each_wall(const F& f)
    {
      f(elements_.data(), wall);
      for (std::size_t i {0}; i < rows_; ++i) {
        f(data() + (i * ld_) + cols_, (i + 1 == rows_ ? elements_.size() - wall - (i * ld_) : ld_) - cols_);
      }
    }

    std::size_t    rows_;
    std::size_t    cols_;
    std::size_t    ld_ {cols_ + (2 * wall) + (cols_ % 2)};
    std::vector<T> elements_;
  };

  // One product by each layout of its operands.
  template <typename T>
  bool products_keep_to(std::size_t m,
                        std::size_t n,
                        std::size_t k)
  {
    walled<T> a    {m, k};
    walled<T> at   {k, m};
    walled<T> b    {k, n};
    walled<T> bt   {n, k};
    bool      same {true};
    for (const c_start start : {c_start::kept, c_start::zero}) {
      walled<T> c {m, n};
      numerical::detail::gemm(m, n, k, a.data(), a.ld(), b.data(), b.ld(), c.data(), c.ld(), start);
      if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float> || numerical::detail::split_complex<T>) { // the others' products take their operands as they lie
        numerical::detail::gemm_bt(m, n, k, a.data(), a.ld(), bt.data(), bt.ld(), c.data(), c.ld(), start);
        numerical::detail::gemm_at(m, n, k, at.data(), at.ld(), b.data(), b.ld(), c.data(), c.ld(), start);
        numerical::detail::gemm_atbt(m, n, k, at.data(), at.ld(), bt.data(), bt.ld(), c.data(), c.ld(), start);
      }
      same = c.kept() && same;
    }
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
      for (const bool lower : {true, false}) {
        walled<T> c {n, n};
        numerical::detail::gemm_triangle<numerical::detail::a_rows, numerical::detail::b_rows>(n, k, bt.data(), bt.ld(), b.data(), b.ld(), c.data(), c.ld(), lower);
        same = c.kept() && same;
      }
    }
    return same;
  }

  template <typename T>
  bool every_product_keeps_to()
  {
    bool same {true};
    for (const std::size_t m : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 13U}) {
      for (const std::size_t n : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 11U, 12U, 13U, 15U, 16U, 17U, 23U, 24U, 25U, 33U}) {
        for (const std::size_t k : {1U, 2U, 3U, 5U, 8U, 17U}) {
          same = products_keep_to<T>(m, n, k) && same;
        }
      }
    }
    // Past the sizes of the kernels above, packed: every width of a last partial sliver.
    for (std::size_t n {64}; n <= 88; ++n) {
      same = products_keep_to<T>(37, n, 41) && same;
    }
    return same;
  }

  // A matrix given by its columns (the walled rows) times a vector; refused, nothing is written.
  template <typename T>
  bool columns_keep_to(std::size_t rows,
                       std::size_t cols)
  {
    walled<T> a {cols, rows};
    walled<T> x {1, cols};
    walled<T> y {1, rows};
    static_cast<void>(numerical::detail::columns_times_vector(a.data(), a.ld(), rows, cols, x.data(), y.data()));
    return a.kept() && x.kept() && y.kept();
  }

  // The kernels of rows and of columns, of every length up to a few registers.
  template <typename T>
  bool every_row_kernel_keeps_to()
  {
    bool same {true};
    for (std::size_t n {1}; n <= 70; ++n) {
      for (const std::size_t rows : {1U, 2U, 3U, 4U, 5U, 8U, 9U}) {
        walled<T> a    {rows, n};
        walled<T> x    {1, n};
        walled<T> y    {1, rows};
        walled<T> f    {8, rows};
        walled<T> line {8, n};
        numerical::detail::row_dots(a.data(), a.ld(), rows, x.data(), n, y.data());
        numerical::detail::matrix_times_vector(a.data(), a.ld(), rows, n, x.data(), y.data());
        numerical::detail::subtract_products(line.data(), f.data(), a.data(), a.ld(), rows, n);
        if constexpr (std::is_floating_point_v<T>) {
          numerical::detail::subtract_rows(line.data(), line.ld(), f.data(), f.ld(), a.data(), a.ld(), rows, n);
        }
        numerical::detail::subtract_product(line.data(), T(2), x.data(), n);
        numerical::detail::add_product(line.data(), T(2), x.data(), n);
        const T dot     {numerical::detail::dot_product(x.data(), a.data(), n)};
        T       adjoint {dot};
        if constexpr (!std::is_floating_point_v<T>) {
          adjoint = numerical::detail::conjugate_dot_product(x.data(), a.data(), n);
        }
        same = a.kept() && x.kept() && y.kept() && f.kept() && line.kept() && is_number(dot) && is_number(adjoint) && columns_keep_to<T>(n, rows) && same;
      }
    }
    return same;
  }

  template <typename Check>
  bool on_every_path(const Check& check)
  {
    bool same {true};
    for (const gemm_path path : every_path) {
      if (numerical::limit_gemm_path(path) == path) {
        same = check() && same;
      }
    }
    numerical::limit_gemm_path(gemm_path::amx);
    return same;
  }

  // One thread multiplies by the first columns of an array while another writes the columns after them.
  template <typename T>
  bool products_beside_a_writer()
  {
    bool right {true};
    for (std::size_t n {1}; n <= 28; ++n) {
      constexpr std::size_t m     {40};
      constexpr std::size_t k     {40};
      constexpr std::size_t ld    {64};
      std::vector<T>        a     (m * k, T(1));
      std::vector<T>        b     (k * ld, T(1));
      std::vector<T>        c     (m * ld, T(0));
      std::atomic<int>      ready {0};
      const auto            meet = [&ready] { // both at once, or the one's end would order the two
                                     ready.fetch_add(1, std::memory_order_relaxed);
                                     while (ready.load(std::memory_order_relaxed) < 2) {
                                       std::this_thread::yield();
                                     }
                                   };
      std::thread           writer {[&] {
                                      meet();
                                      for (std::size_t i {0}; i < k; ++i) {
                                        std::fill(b.begin() + static_cast<std::ptrdiff_t>((i * ld) + n), b.begin() + static_cast<std::ptrdiff_t>((i + 1) * ld), T(3));
                                        std::fill(c.begin() + static_cast<std::ptrdiff_t>((i * ld) + n), c.begin() + static_cast<std::ptrdiff_t>((i + 1) * ld), T(3));
                                      }
                                    }};
      meet();
      numerical::detail::gemm(m, n, k, a.data(), k, b.data(), ld, c.data(), ld, c_start::kept);
      writer.join();
      for (std::size_t i {0}; i < m; ++i) {
        right = right && std::all_of(c.begin() + static_cast<std::ptrdiff_t>(i * ld), c.begin() + static_cast<std::ptrdiff_t>((i * ld) + n), [](const T& x) { return x == T(static_cast<float>(k)); });
      }
    }
    return right;
  }
} // namespace

TEST(products_touch_their_operands_alone)
{
  EXPECT(on_every_path(every_product_keeps_to<double>));
  EXPECT(on_every_path(every_product_keeps_to<float>));
  EXPECT(on_every_path(every_product_keeps_to<std::complex<double>>));
  EXPECT(on_every_path(every_product_keeps_to<std::complex<float>>));
  EXPECT(on_every_path(every_product_keeps_to<std::int64_t>));
  EXPECT(on_every_path(every_product_keeps_to<std::int32_t>));
  EXPECT(on_every_path(every_product_keeps_to<long double>));
  EXPECT(on_every_path(every_product_keeps_to<std::complex<long double>>));
}

TEST(row_kernels_touch_their_operands_alone)
{
  EXPECT(on_every_path(every_row_kernel_keeps_to<double>));
  EXPECT(on_every_path(every_row_kernel_keeps_to<float>));
  EXPECT(on_every_path(every_row_kernel_keeps_to<std::complex<double>>));
  EXPECT(on_every_path(every_row_kernel_keeps_to<std::complex<float>>));
}

TEST(a_product_reads_no_column_another_thread_writes)
{
  EXPECT(on_every_path(products_beside_a_writer<double>));
  EXPECT(on_every_path(products_beside_a_writer<float>));
  EXPECT(on_every_path(products_beside_a_writer<std::complex<double>>));
  EXPECT(on_every_path(products_beside_a_writer<std::complex<float>>));
}
