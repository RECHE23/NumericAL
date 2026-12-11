// NumericAL — Python extension module: the linear systems, factorisations, determinants, ranks and pseudo-inverse
// (their helpers in binding.hpp).

#include "binding.hpp"

namespace numerical_binding {

// solve(a, b), sharing a dtype: a a matrix or a stack of them (..., m, m); b a vector (m,), solved against every
// matrix, or matrices (..., m, k), the leading axes broadcast as NumPy 2 broadcasts them.
any_tensor solve(const any_tensor& a, const any_tensor& b)
{
    const std::size_t rank_a {shape_of(a).size()};
    const std::size_t rank_b {shape_of(b).size()};
    if (rank_a < 2 || rank_b < 1) {
        throw std::runtime_error("solve(a, b) needs a matrix or a stack of them, and a vector or matrices b");
    }
    if (a.index() != b.index()) {
        throw std::runtime_error("solve operands must share one dtype");
    }
    if (rank_a > 2 || rank_b > 2) {
        const stack_shape              sa {stack_of(a)};
        const bool                     vector_b {rank_b == 1};
        const std::vector<std::size_t> own_b {vector_b ? std::vector<std::size_t> {} : stack_of(b).batch};
        const std::vector<std::size_t> batch {broadcast_batch(sa.batch, own_b)};
        const std::size_t              count {numerical::detail::element_count(batch.begin(), batch.end())};
        const std::size_t b_rows {vector_b ? 0 : shape_of(b)[rank_b - 2]};
        const std::size_t b_cols {shape_of(b).back()};
        if (is_single(a)) {
            return narrowed(solve(widened(a), widened(b)));
        }
        const std::vector<std::size_t> item {vector_b ? std::vector<std::size_t> {sa.rows} : std::vector<std::size_t> {sa.rows, b_cols}};
        return visit_numeric([&](const auto& ta) -> any_tensor {
                              using tensor_type = std::decay_t<decltype(ta)>;
                              using T           = element_of_t<tensor_type>;
                              const auto& tb {std::get<tensor_type>(b)};
                              return into_batch<T>(batch, count, sa.rows, count_of(a) + count_of(b), item, [&](std::size_t i, T* out) {
                                  const numerical::lu_decomposition<T> factored {matrix_at(ta.data(), sa.rows, sa.cols, broadcast_index(i, batch, sa.batch))};
                                  if (vector_b) {
                                      const numerical::vector<T> x {factored.solve(numerical::vector<T> {tb.data()})};
                                      std::copy(x.begin(), x.end(), out);
                                  }
                                  else {
                                      const numerical::matrix<T> x {factored.solve(matrix_at(tb.data(), b_rows, b_cols, broadcast_index(i, batch, own_b)))};
                                      std::copy(x.begin(), x.end(), out);
                                  }
                              });
                          }, a);
    }
    if (native_single(a)) {
        return do_solve<float>(std::get<single_tensor>(a), std::get<single_tensor>(b));
    }
    if (is_single(a)) {
        return narrowed(solve(widened(a), widened(b)));
    }
    if (is_complex(a)) {
        return do_solve<std::complex<double>>(std::get<cplx_tensor>(a), std::get<cplx_tensor>(b));
    }
    return do_solve_mixed(std::get<real_tensor>(a), std::get<real_tensor>(b));
}

namespace {

// The determinant of the matrix `m` (rank 2) as a scalar of its dtype, a single-precision matrix's rounded to its
// precision as a stack's. The GIL released for the factorisation.
PyObject* determinant_scalar(const any_tensor& m)
{
    std::optional<any_tensor> value;
    {
        const sb::scoped_gil_release unlocked {releases_gil_cubic(count_of(m))};
        value.emplace(determinant_tensor(m));
    }
    return visit_numeric([](const auto& t) { return rank0(t.data()[0]); }, *value);
}

// slogdet of the matrix `m` (rank 2): (sign, logabsdet), the sign a scalar of m's dtype, as determinant_scalar's.
PyObject* slogdet_scalars(const any_tensor& m)
{
    std::optional<std::tuple<any_tensor, any_tensor>> value;
    {
        const sb::scoped_gil_release unlocked {releases_gil_cubic(count_of(m))};
        value.emplace(slogdet_tensors(m));
    }
    PyObject* sign {visit_numeric([](const auto& t) { return rank0(t.data()[0]); }, std::get<0>(*value))}; // new ref
    if (sign == nullptr) {
        return nullptr;
    }
    PyObject* logarithm {visit_numeric([](const auto& t) { return rank0(std::real(t.data()[0])); }, std::get<1>(*value))};
    if (logarithm == nullptr) {
        Py_DECREF(sign);
        return nullptr;
    }
    return Py_BuildValue("(NN)", sign, logarithm); // N: the tuple takes the references
}

} // namespace

// determinant(a) -> float or complex: a dtype-dependent scalar (a variant return no single
// caster covers), so it stays a manual .raw function; a stack's determinants, a Tensor.
PyObject* module_determinant(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj = nullptr;
    if (PyArg_ParseTuple(args, "O", &obj) == 0) {
        return nullptr;
    }
    const any_tensor* h = numeric_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    if (shape_of(*h).size() < 2) {
        PyErr_SetString(sciforge_module_error(), "determinant expects a matrix or a stack of matrices (rank ≥ 2)");
        return nullptr;
    }
    try {
        if (shape_of(*h).size() > 2) {
            return wrap(over_stack_into(*h, {}, [](auto&& m) { return std::array {numerical::determinant(m)}; }));
        }
        return determinant_scalar(*h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// slogdet(a) -> (sign, logabsdet), as numpy.linalg.slogdet: the sign a float or complex like determinant.
PyObject* module_slogdet(PyObject* /*self*/, PyObject* args)
{
    PyObject* obj = nullptr;
    if (PyArg_ParseTuple(args, "O", &obj) == 0) {
        return nullptr;
    }
    const any_tensor* h = numeric_tensor(obj);
    if (h == nullptr) {
        return nullptr;
    }
    if (shape_of(*h).size() < 2) {
        PyErr_SetString(sciforge_module_error(), "slogdet expects a matrix or a stack of matrices (rank ≥ 2)");
        return nullptr;
    }
    try {
        if (shape_of(*h).size() > 2) {
            auto [sign, logarithm] {slogdet_stack(*h)};
            return Py_BuildValue("(NN)", wrap(std::move(sign)), wrap(std::move(logarithm)));
        }
        return slogdet_scalars(*h);
    }
    catch (...) {
        return set_cpp_error();
    }
}

// matrix_rank(a, rtol, tol, hermitian) -> int, as numpy.linalg.matrix_rank.
std::size_t matrix_rank(const any_tensor& v, std::optional<double> rtol, std::optional<double> tol, bool hermitian)
{
    if (shape_of(v).size() != 2) {
        throw std::runtime_error("matrix_rank expects a matrix (rank-2 tensor); a stack goes through _matrix_ranks");
    }
    if (is_single(v)) {
        return matrix_rank(widened(v), single_rtol(v, rtol, tol), tol, hermitian);
    }
    const numerical::rank_cutoff cutoff {cutoff_named(rtol, tol)};
    if (is_complex(v)) {
        return do_matrix_rank<std::complex<double>>(std::get<cplx_tensor>(v), cutoff, hermitian);
    }
    return do_matrix_rank<double>(std::get<real_tensor>(v), cutoff, hermitian);
}

// _matrix_ranks(a, rtol, tol, hermitian) -> Tensor: the rank of every matrix of the stack `a` (rank > 2), as float64
// numbers along its leading axes (the Python side makes them integers).
any_tensor matrix_ranks(const any_tensor& v, std::optional<double> rtol, std::optional<double> tol, bool hermitian)
{
    if (shape_of(v).size() <= 2) {
        throw std::runtime_error("_matrix_ranks expects a stack of matrices (rank > 2)");
    }
    return over_stack<any_tensor>(v, [&](const any_tensor& m) {
        return any_tensor {real_tensor {{}, numerical::buffer<double> {static_cast<double>(matrix_rank(m, rtol, tol, hermitian))}}};
    });
}

// pinv(a, rtol, hermitian) -> Tensor, as numpy.linalg.pinv.
any_tensor pinv(const any_tensor& v, std::optional<double> rtol, bool hermitian)
{
    if (shape_of(v).size() < 2) {
        throw std::runtime_error("pinv expects a matrix or a stack of matrices (rank ≥ 2)");
    }
    if (shape_of(v).size() > 2) {
        return over_stack<any_tensor>(v, [&](const any_tensor& m) { return pinv(m, rtol, hermitian); });
    }
    if (is_single(v)) {
        return narrowed(pinv(widened(v), single_rtol(v, rtol, std::nullopt), hermitian));
    }
    const numerical::rank_cutoff cutoff {cutoff_named(rtol, std::nullopt)};
    if (is_complex(v)) {
        return do_pinv<std::complex<double>>(std::get<cplx_tensor>(v), cutoff, hermitian);
    }
    return do_pinv<double>(std::get<real_tensor>(v), cutoff, hermitian);
}

// inverse(a) -> Tensor (the matrix inverse).
any_tensor inverse(const any_tensor& v)
{
    if (shape_of(v).size() < 2) {
        throw std::runtime_error("inverse expects a matrix or a stack of matrices (rank ≥ 2)");
    }
    if (shape_of(v).size() > 2) {
        const stack_shape s {stack_of(v)};
        return over_stack_into(v, {s.rows, s.cols}, [](auto&& m) { return numerical::inverse(std::move(m)); });
    }
    if (native_single(v)) {
        return do_inverse<float>(std::get<single_tensor>(v));
    }
    if (is_single(v)) {
        return narrowed(inverse(widened(v)));
    }
    if (is_complex(v)) {
        return do_inverse<std::complex<double>>(std::get<cplx_tensor>(v));
    }
    return do_inverse<double>(std::get<real_tensor>(v));
}

// expm(a) -> Tensor, as scipy.linalg.expm: the exponential of a square matrix or of each of a stack's.
any_tensor expm(const any_tensor& v)
{
    if (shape_of(v).size() < 2 || shape_of(v)[shape_of(v).size() - 1] != shape_of(v)[shape_of(v).size() - 2]) {
        throw std::runtime_error("expm expects a square matrix or a stack of them");
    }
    if (shape_of(v).size() > 2) {
        return over_stack<any_tensor>(v, [&](const any_tensor& m) { return expm(m); });
    }
    if (is_single(v)) {
        return narrowed(expm(widened(v)));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(v) * 8)};
    if (is_complex(v)) {
        return any_tensor {cplx_tensor {numerical::expm(matrix_from(std::get<cplx_tensor>(v)))}};
    }
    return any_tensor {real_tensor {numerical::expm(matrix_from(std::get<real_tensor>(v)))}};
}

// expm_frechet(a, e, block) -> (expm(a), L(a, e)), as scipy.linalg.expm_frechet ("SPS", or "blockEnlarge" where
// block): one dtype (the caller promotes), single precision computed in double.
std::tuple<any_tensor, any_tensor> expm_frechet(const any_tensor& a, const any_tensor& e, bool block)
{
    if (shape_of(a).size() != 2 || shape_of(e).size() != 2) {
        throw std::runtime_error("expm_frechet expects matrices (SciPy's batches are not taken)");
    }
    if (a.index() != e.index()) {
        throw std::runtime_error("expm_frechet operands must share one dtype");
    }
    if (is_single(a)) {
        auto [x, l] {expm_frechet(widened(a), widened(e), block)};
        return {narrowed(x), narrowed(l)};
    }
    const numerical::frechet_method method {block ? numerical::frechet_method::block_enlarge : numerical::frechet_method::scaling_pade_squaring};
    const sb::scoped_gil_release    unlocked {releases_gil(count_of(a) * 8)};
    if (is_complex(a)) {
        auto [x, l] {numerical::expm_frechet(matrix_from(std::get<cplx_tensor>(a)), matrix_from(std::get<cplx_tensor>(e)), method)};
        return {any_tensor {cplx_tensor {std::move(x)}}, any_tensor {cplx_tensor {std::move(l)}}};
    }
    auto [x, l] {numerical::expm_frechet(matrix_from(std::get<real_tensor>(a)), matrix_from(std::get<real_tensor>(e)), method)};
    return {any_tensor {real_tensor {std::move(x)}}, any_tensor {real_tensor {std::move(l)}}};
}

// expm_cond(a) -> float, as scipy.linalg.expm_cond: the exponential's relative condition number in the Frobenius norm.
double expm_cond(const any_tensor& a)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("expm_cond expects a matrix (SciPy's batches are not taken)");
    }
    if (is_single(a)) {
        return expm_cond(widened(a));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * count_of(a) * 8)};
    if (is_complex(a)) {
        return numerical::expm_cond(matrix_from(std::get<cplx_tensor>(a)));
    }
    return numerical::expm_cond(matrix_from(std::get<real_tensor>(a)));
}

// funm_call(a, evaluate) -> (F, err): numerical::funm of the matrix a (single precision in double, the caller narrows),
// f evaluated by `evaluate` (a Python callable taking a complex128 Tensor of points and returning one complex128 Tensor
// of values), called with the GIL held, as many times as the circles about gathered eigenvalues ask points of; F real
// where a is and every imaginary part is within 1e6 ε of 0 (SciPy's _maybe_real).
std::tuple<any_tensor, double> funm_call(const any_tensor& a, PyObject* evaluate)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("funm expects a matrix");
    }
    if (is_single(a)) {
        return funm_call(widened(a), evaluate);
    }
    using C = std::complex<double>;
    const auto f = [evaluate](const std::vector<C>& points) -> std::vector<C> {
        if (points.empty()) {
            return {};
        }
        PyObject* const argument {wrap(any_tensor {cplx_tensor {numerical::tensor<C> {{points.size()}, numerical::buffer<C>(points.begin(), points.end())}}})};
        PyObject* const answer {argument == nullptr ? nullptr : PyObject_CallFunctionObjArgs(evaluate, argument, nullptr)};
        Py_XDECREF(argument);
        const any_tensor* const values {answer == nullptr ? nullptr : as_tensor(answer)};
        if (values == nullptr) {
            Py_XDECREF(answer);
            throw sb::error_already_set {};
        }
        if (!std::holds_alternative<cplx_tensor>(*values)) {
            Py_DECREF(answer);
            throw std::runtime_error("funm: the values of f are complex128");
        }
        const auto&    data {std::get<cplx_tensor>(*values).data()};
        std::vector<C> out(data.begin(), data.end());
        Py_DECREF(answer);
        return out;
    };
    const numerical::funm_result r {is_complex(a) ? numerical::funm(matrix_from(std::get<cplx_tensor>(a)), f)
                                                  : numerical::funm(matrix_from(std::get<real_tensor>(a)), f)};
    const double tolerance {1e6 * std::numeric_limits<double>::epsilon()};
    const bool   negligible {std::all_of(r.f.begin(), r.f.end(), [tolerance](const C& x) { return std::abs(x.imag()) <= tolerance; })};
    if (!is_complex(a) && negligible) {
        numerical::buffer<double> parts(r.f.rows() * r.f.cols());
        std::transform(r.f.begin(), r.f.end(), parts.begin(), [](const C& x) { return x.real(); });
        return {any_tensor {real_tensor {numerical::matrix<double> {r.f.rows(), r.f.cols(), std::move(parts)}}}, r.error};
    }
    return {any_tensor {cplx_tensor {numerical::matrix<C> {r.f}}}, r.error};
}

namespace {

    // ‖x‖₁, the largest column sum of moduli.
    template <typename T>
    double matrix_one_norm(const numerical::matrix<T>& x)
    {
        std::vector<double> sums(x.cols(), 0.0);
        for (std::size_t i {0}; i < x.rows(); ++i) {
            for (std::size_t j {0}; j < x.cols(); ++j) {
                sums[j] += std::abs(x(i, j));
            }
        }
        return sums.empty() ? 0.0 : *std::max_element(sums.begin(), sums.end());
    }

    // (F, ‖expm(F) − A‖₁ / ‖A‖₁, singularity) in F's arithmetic, as scipy.linalg.logm forms it.
    template <typename T>
    std::tuple<any_tensor, double, bool, bool> logm_answer(const numerical::matrix<T>& a,
                                                           numerical::matrix<T>        f,
                                                           const numerical::logm_result& r)
    {
        const double error {matrix_one_norm(numerical::expm(f) - a) / matrix_one_norm(a)};
        return {any_tensor {numerical::tensor<T> {std::move(f)}}, error, r.exactly_singular, r.nearly_singular};
    }

    // logm of one complex matrix, as scipy.linalg.logm answers.
    std::tuple<any_tensor, double, bool, bool> logm_of(const numerical::matrix<std::complex<double>>& a)
    {
        numerical::logm_result r {numerical::logm(a)};
        numerical::matrix<std::complex<double>> f {std::move(r.log)};
        return logm_answer(a, std::move(f), r);
    }

    // logm of one real matrix: F real where its imaginary parts are within 1e6 ε of 0 (SciPy's _maybe_real).
    std::tuple<any_tensor, double, bool, bool> logm_of(const numerical::matrix<double>& a)
    {
        numerical::logm_result r {numerical::logm(a)};
        const double tolerance {1e6 * std::numeric_limits<double>::epsilon()};
        if (std::all_of(r.log.begin(), r.log.end(), [tolerance](const std::complex<double>& x) { return std::abs(x.imag()) <= tolerance; })) {
            numerical::buffer<double> parts(r.log.rows() * r.log.cols());
            std::transform(r.log.begin(), r.log.end(), parts.begin(), [](const std::complex<double>& x) { return x.real(); });
            return logm_answer(a, numerical::matrix<double> {r.log.rows(), r.log.cols(), std::move(parts)}, r);
        }
        numerical::matrix<std::complex<double>> f {std::move(r.log)};
        return logm_answer(numerical::matrix<std::complex<double>> {a.rows(), a.cols(), numerical::buffer<std::complex<double>>(a.begin(), a.end())}, std::move(f), r);
    }
} // namespace

// logm(a) -> (F, err, exactly_singular, nearly_singular), as scipy.linalg.logm of one matrix (the caller takes a
// stack's one at a time): single precision computed in double.
std::tuple<any_tensor, double, bool, bool> logm(const any_tensor& a)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("logm expects a matrix");
    }
    if (is_single(a)) {
        auto [f, error, exact, near] {logm(widened(a))};
        return {narrowed(f), error, exact, near};
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    if (is_complex(a)) {
        return logm_of(matrix_from(std::get<cplx_tensor>(a)));
    }
    return logm_of(matrix_from(std::get<real_tensor>(a)));
}

// fractional_matrix_power(a, p) -> Tensor, as scipy.linalg.fractional_matrix_power: complex, or real where a is and
// every imaginary part is 0 (the real Schur path SciPy keeps real); single precision computed in double.
any_tensor fractional_matrix_power(const any_tensor& a, double p)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("fractional_matrix_power expects a matrix");
    }
    if (is_single(a)) {
        return narrowed(fractional_matrix_power(widened(a), p));
    }
    const sb::scoped_gil_release           unlocked {releases_gil(count_of(a) * 8)};
    numerical::matrix<std::complex<double>> power {is_complex(a) ? numerical::fractional_matrix_power(matrix_from(std::get<cplx_tensor>(a)), p)
                                                                 : numerical::fractional_matrix_power(matrix_from(std::get<real_tensor>(a)), p)};
    const bool real {!is_complex(a) && std::all_of(power.begin(), power.end(), [](const std::complex<double>& x) { return x.imag() == 0.0; })};
    if (real) {
        numerical::buffer<double> parts(power.rows() * power.cols());
        std::transform(power.begin(), power.end(), parts.begin(), [](const std::complex<double>& x) { return x.real(); });
        return any_tensor {real_tensor {numerical::matrix<double> {power.rows(), power.cols(), std::move(parts)}}};
    }
    return any_tensor {cplx_tensor {std::move(power)}};
}

// sqrtm(a) -> Tensor, as scipy.linalg.sqrtm: the principal square root of a square matrix or of each of a stack's; a
// real operand's real where every matrix has one, else the whole complex (a real eigenvalue below 0 anywhere).
any_tensor sqrtm(const any_tensor& v)
{
    if (shape_of(v).size() < 2 || shape_of(v)[shape_of(v).size() - 1] != shape_of(v)[shape_of(v).size() - 2]) {
        throw std::runtime_error("sqrtm expects a square matrix or a stack of them");
    }
    if (is_single(v)) {
        return narrowed(sqrtm(widened(v)));
    }
    if (!is_complex(v)) {
        const auto real_root = [](const any_tensor& m) { return any_tensor {real_tensor {numerical::sqrtm(matrix_from(std::get<real_tensor>(m)))}}; };
        const auto complex_root = [](const any_tensor& m) {
            return any_tensor {cplx_tensor {numerical::complex_sqrtm(matrix_from(std::get<real_tensor>(m)))}};
        };
        if (shape_of(v).size() > 2) {
            try {
                return over_stack<any_tensor>(v, real_root);
            }
            catch (const numerical::no_real_root_error&) { // a real eigenvalue below 0: every matrix's complex root, as SciPy's
                return over_stack<any_tensor>(v, complex_root);
            }
        }
        const sb::scoped_gil_release            unlocked {releases_gil(count_of(v) * 8)};
        numerical::matrix<std::complex<double>> complex; // its complex root where it has no real one, the Schur form reused
        std::optional<numerical::matrix<double>> root {numerical::detail::real_matrix_root(matrix_from(std::get<real_tensor>(v)), &complex)};
        return root ? any_tensor {real_tensor {std::move(*root)}} : any_tensor {cplx_tensor {std::move(complex)}};
    }
    if (shape_of(v).size() > 2) {
        return over_stack<any_tensor>(v, [](const any_tensor& m) { return sqrtm(m); });
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(v) * 8)};
    return any_tensor {cplx_tensor {numerical::sqrtm(matrix_from(std::get<cplx_tensor>(v)))}};
}

// solve_sylvester(a, b, q) -> Tensor, as scipy.linalg.solve_sylvester: X of A X + X B = Q, one dtype (the caller
// promotes), single precision computed in double.
any_tensor solve_sylvester(const any_tensor& a, const any_tensor& b, const any_tensor& q)
{
    if (shape_of(a).size() != 2 || shape_of(b).size() != 2 || shape_of(q).size() != 2) {
        throw std::runtime_error("solve_sylvester expects matrices");
    }
    if (a.index() != b.index() || a.index() != q.index()) {
        throw std::runtime_error("solve_sylvester operands must share one dtype");
    }
    if (is_single(a)) {
        return narrowed(solve_sylvester(widened(a), widened(b), widened(q)));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    if (is_complex(a)) {
        return any_tensor {cplx_tensor {numerical::solve_sylvester(matrix_from(std::get<cplx_tensor>(a)), matrix_from(std::get<cplx_tensor>(b)),
                                                                   matrix_from(std::get<cplx_tensor>(q)))}};
    }
    return any_tensor {real_tensor {numerical::solve_sylvester(matrix_from(std::get<real_tensor>(a)), matrix_from(std::get<real_tensor>(b)),
                                                               matrix_from(std::get<real_tensor>(q)))}};
}

// solve_continuous_lyapunov(a, q) -> Tensor, as scipy.linalg.solve_continuous_lyapunov: X of A X + X Aᴴ = Q from one
// Schur form, one dtype (the caller promotes), single precision computed in double.
any_tensor solve_continuous_lyapunov(const any_tensor& a, const any_tensor& q)
{
    if (shape_of(a).size() != 2 || shape_of(q).size() != 2) {
        throw std::runtime_error("solve_continuous_lyapunov expects matrices");
    }
    if (a.index() != q.index()) {
        throw std::runtime_error("solve_continuous_lyapunov operands must share one dtype");
    }
    if (is_single(a)) {
        return narrowed(solve_continuous_lyapunov(widened(a), widened(q)));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    if (is_complex(a)) {
        return any_tensor {cplx_tensor {numerical::solve_continuous_lyapunov(matrix_from(std::get<cplx_tensor>(a)), matrix_from(std::get<cplx_tensor>(q)))}};
    }
    return any_tensor {real_tensor {numerical::solve_continuous_lyapunov(matrix_from(std::get<real_tensor>(a)), matrix_from(std::get<real_tensor>(q)))}};
}

namespace {

    // The Riccati solver \p flags picks, e and s passed on only where their flags are set.
    template <typename T>
    any_tensor riccati_of(const any_tensor& a, const any_tensor& b, const any_tensor& q, const any_tensor& r, const any_tensor& e,
                          const any_tensor& s, std::size_t flags)
    {
        const numerical::matrix<T> ea {matrix_from(std::get<numerical::tensor<T>>(e))};
        const numerical::matrix<T> sa {matrix_from(std::get<numerical::tensor<T>>(s))};
        const numerical::matrix<T>* ep {(flags & 2U) != 0 ? &ea : nullptr};
        const numerical::matrix<T>* sp {(flags & 4U) != 0 ? &sa : nullptr};
        const bool                  balanced {(flags & 8U) != 0};
        const auto                  operand = [](const any_tensor& v) { return matrix_from(std::get<numerical::tensor<T>>(v)); };
        if ((flags & 1U) != 0) {
            return any_tensor {numerical::tensor<T> {numerical::solve_discrete_are(operand(a), operand(b), operand(q), operand(r), ep, sp, balanced)}};
        }
        return any_tensor {numerical::tensor<T> {numerical::solve_continuous_are(operand(a), operand(b), operand(q), operand(r), ep, sp, balanced)}};
    }
} // namespace

// riccati(a, b, q, r, e, s, flags) -> Tensor, as scipy.linalg.solve_continuous_are (flags & 1 clear) or
// solve_discrete_are (set): e taken where flags & 2, s where flags & 4 (the caller passes some matrix of the dtype in
// their place otherwise), the pencil balanced where flags & 8; one dtype (the caller promotes), single precision
// computed in double.
any_tensor riccati(const any_tensor& a, const any_tensor& b, const any_tensor& q, const any_tensor& r, const any_tensor& e,
                   const any_tensor& s, std::size_t flags)
{
    for (const any_tensor* operand : {&a, &b, &q, &r, &e, &s}) {
        if (shape_of(*operand).size() != 2) {
            throw std::runtime_error("solve_continuous_are and solve_discrete_are expect matrices");
        }
        if (operand->index() != a.index()) {
            throw std::runtime_error("solve_continuous_are and solve_discrete_are operands must share one dtype");
        }
    }
    if (is_single(a)) {
        return narrowed(riccati(widened(a), widened(b), widened(q), widened(r), widened(e), widened(s), flags));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 64)};
    if (is_complex(a)) {
        return riccati_of<std::complex<double>>(a, b, q, r, e, s, flags);
    }
    return riccati_of<double>(a, b, q, r, e, s, flags);
}

namespace {

    // b as a matrix of right-hand sides (a vector one column), and back to its rank.
    template <typename T>
    numerical::matrix<T> right_hand_sides(const numerical::tensor<T>& b)
    {
        const std::size_t rows {shape_of(any_tensor {b})[0]};
        const std::size_t cols {b.shape().size() == 1 ? 1 : b.shape()[1]};
        return numerical::matrix<T> {rows, cols, numerical::buffer<T>(b.data().begin(), b.data().end())};
    }

    template <typename T>
    any_tensor shaped_like(numerical::matrix<T>&& x, const any_tensor& b)
    {
        return any_tensor {numerical::tensor<T> {shape_of(b), std::move(x).elements()}};
    }
} // namespace

// solve_banded(ab, b, lower, upper) -> Tensor, as scipy.linalg.solve_banded((lower, upper), ab, b): ab and b of one
// dtype (the caller promotes), b a vector or a matrix of right-hand sides; single precision computed in double.
any_tensor solve_banded(const any_tensor& ab, const any_tensor& b, std::size_t lower, std::size_t upper)
{
    if (shape_of(ab).size() != 2 || shape_of(b).empty() || shape_of(b).size() > 2 || ab.index() != b.index()) {
        throw std::runtime_error("solve_banded expects a band matrix and a vector or matrix of one dtype");
    }
    if (is_single(ab)) {
        return narrowed(solve_banded(widened(ab), widened(b), lower, upper));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(ab) * (lower + 1))};
    if (is_complex(ab)) {
        return shaped_like(numerical::solve_banded(lower, upper, matrix_from(std::get<cplx_tensor>(ab)), right_hand_sides(std::get<cplx_tensor>(b))), b);
    }
    return shaped_like(numerical::solve_banded(lower, upper, matrix_from(std::get<real_tensor>(ab)), right_hand_sides(std::get<real_tensor>(b))), b);
}

// expm_multiply(a, b, t) -> Tensor, as scipy.sparse.linalg.expm_multiply at one time: e^{tA} B for the square a and
// b a vector or a matrix of its rows, of one dtype (the caller promotes); single precision computed in double.
any_tensor expm_multiply(const any_tensor& a, const any_tensor& b, double t)
{
    if (shape_of(a).size() != 2 || shape_of(b).empty() || shape_of(b).size() > 2 || a.index() != b.index()) {
        throw std::runtime_error("expm_multiply expects a square matrix and a vector or matrix of one dtype");
    }
    if (is_single(a)) {
        return narrowed(expm_multiply(widened(a), widened(b), t));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    if (is_complex(a)) {
        return shaped_like(numerical::expm_multiply(matrix_from(std::get<cplx_tensor>(a)), right_hand_sides(std::get<cplx_tensor>(b)), t), b);
    }
    return shaped_like(numerical::expm_multiply(matrix_from(std::get<real_tensor>(a)), right_hand_sides(std::get<real_tensor>(b)), t), b);
}

// solve_toeplitz(c, r, b) -> Tensor, as scipy.linalg.solve_toeplitz((c, r), b): c and r vectors, b a vector or a
// matrix, one dtype (the caller promotes); single precision computed in double.
any_tensor solve_toeplitz(const any_tensor& c, const any_tensor& r, const any_tensor& b)
{
    if (shape_of(c).size() != 1 || shape_of(r).size() != 1 || shape_of(b).empty() || shape_of(b).size() > 2 || c.index() != r.index()
        || c.index() != b.index()) {
        throw std::runtime_error("solve_toeplitz expects vectors c and r and a vector or matrix b of one dtype");
    }
    if (is_single(c)) {
        return narrowed(solve_toeplitz(widened(c), widened(r), widened(b)));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(c) * count_of(b))};
    if (is_complex(c)) {
        return shaped_like(numerical::solve_toeplitz(numerical::vector<std::complex<double>> {std::get<cplx_tensor>(c).data()},
                                                     numerical::vector<std::complex<double>> {std::get<cplx_tensor>(r).data()},
                                                     right_hand_sides(std::get<cplx_tensor>(b))),
                           b);
    }
    return shaped_like(numerical::solve_toeplitz(numerical::vector<double> {std::get<real_tensor>(c).data()}, numerical::vector<double> {std::get<real_tensor>(r).data()},
                                                 right_hand_sides(std::get<real_tensor>(b))),
                       b);
}

// solve_circulant(c, b, least_squares, tol) -> Tensor, as scipy.linalg.solve_circulant(c, b, singular, tol): tol
// negative for its default.
any_tensor solve_circulant(const any_tensor& c, const any_tensor& b, bool least_squares, double tol)
{
    if (shape_of(c).size() != 1 || shape_of(b).empty() || shape_of(b).size() > 2 || c.index() != b.index()) {
        throw std::runtime_error("solve_circulant expects a vector c and a vector or matrix b of one dtype");
    }
    if (is_single(c)) {
        return narrowed(solve_circulant(widened(c), widened(b), least_squares, tol));
    }
    const std::optional<double>  bound {tol < 0.0 ? std::nullopt : std::optional<double> {tol}};
    const sb::scoped_gil_release unlocked {releases_gil(count_of(b) * 8)};
    if (is_complex(c)) {
        return shaped_like(numerical::solve_circulant(numerical::vector<std::complex<double>> {std::get<cplx_tensor>(c).data()}, right_hand_sides(std::get<cplx_tensor>(b)),
                                                      least_squares, bound),
                           b);
    }
    return shaped_like(numerical::solve_circulant(numerical::vector<double> {std::get<real_tensor>(c).data()}, right_hand_sides(std::get<real_tensor>(b)), least_squares, bound),
                       b);
}

// solveh_banded(ab, b, lower) -> Tensor, as scipy.linalg.solveh_banded(ab, b, lower=lower).
any_tensor solveh_banded(const any_tensor& ab, const any_tensor& b, bool lower)
{
    if (shape_of(ab).size() != 2 || shape_of(b).empty() || shape_of(b).size() > 2 || ab.index() != b.index()) {
        throw std::runtime_error("solveh_banded expects a band matrix and a vector or matrix of one dtype");
    }
    if (is_single(ab)) {
        return narrowed(solveh_banded(widened(ab), widened(b), lower));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(ab) * shape_of(ab)[0])};
    if (is_complex(ab)) {
        return shaped_like(numerical::solveh_banded(matrix_from(std::get<cplx_tensor>(ab)), right_hand_sides(std::get<cplx_tensor>(b)), lower), b);
    }
    return shaped_like(numerical::solveh_banded(matrix_from(std::get<real_tensor>(ab)), right_hand_sides(std::get<real_tensor>(b)), lower), b);
}

// cholesky_banded(ab, lower) -> Tensor and cho_solve_banded(cb, b, lower) -> Tensor, as scipy.linalg's: one dtype
// (the caller promotes), single precision computed in double.
any_tensor cholesky_banded(const any_tensor& ab, bool lower)
{
    if (shape_of(ab).size() != 2) {
        throw std::runtime_error("cholesky_banded expects a band matrix");
    }
    if (is_single(ab)) {
        return narrowed(cholesky_banded(widened(ab), lower));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(ab) * shape_of(ab)[0])};
    if (is_complex(ab)) {
        return any_tensor {cplx_tensor {numerical::cholesky_banded(matrix_from(std::get<cplx_tensor>(ab)), lower)}};
    }
    return any_tensor {real_tensor {numerical::cholesky_banded(matrix_from(std::get<real_tensor>(ab)), lower)}};
}

any_tensor cho_solve_banded(const any_tensor& cb, const any_tensor& b, bool lower)
{
    if (shape_of(cb).size() != 2 || shape_of(b).empty() || shape_of(b).size() > 2 || cb.index() != b.index()) {
        throw std::runtime_error("cho_solve_banded expects a band factor and a vector or matrix of one dtype");
    }
    if (is_single(cb)) {
        return narrowed(cho_solve_banded(widened(cb), widened(b), lower));
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(cb) * shape_of(cb)[0])};
    if (is_complex(cb)) {
        return shaped_like(numerical::cho_solve_banded(matrix_from(std::get<cplx_tensor>(cb)), right_hand_sides(std::get<cplx_tensor>(b)), lower), b);
    }
    return shaped_like(numerical::cho_solve_banded(matrix_from(std::get<real_tensor>(cb)), right_hand_sides(std::get<real_tensor>(b)), lower), b);
}

namespace {

    // The 1-norm of the n × n row-major `a`, its largest column sum of moduli; of the Hermitian matrix of its lower
    // triangle (or upper, not `lower`) where `hermitian`.
    template <typename T>
    double one_norm_of(const T* a, std::size_t n, bool hermitian = false, bool lower = true)
    {
        std::vector<double> sums(n, 0.0);
        for (std::size_t i {0}; i < n; ++i) {
            for (std::size_t j {0}; j < n; ++j) {
                const bool read {!hermitian || i == j || (i > j) == lower};
                const T    value {read ? a[(i * n) + j] : a[(j * n) + i]};
                sums[j] += static_cast<double>(std::abs(value));
            }
        }
        return n == 0 ? 0.0 : *std::max_element(sums.begin(), sums.end());
    }

    template <typename T>
    std::tuple<any_tensor, double> solved_conditioned(const numerical::tensor<T>& a, const numerical::tensor<T>& b)
    {
        const sb::scoped_gil_release         unlocked {releases_gil_cubic(a.data().size())};
        const double                         one_norm {one_norm_of(a.data().data(), a.shape()[0])};
        const numerical::lu_decomposition<T> factored {matrix_from(a)};
        any_tensor                           x {solve_for(b, [&factored](const numerical::vector<T>& rhs) { return factored.solve(rhs); },
                                                          [&factored](numerical::matrix<T>&& rhs) { return factored.solve(std::move(rhs)); })};
        return {std::move(x), factored.reciprocal_condition(one_norm)};
    }
} // namespace

// solve_conditioned(a, b) -> (x, rcond), as scipy.linalg.solve(a, b, assume_a="gen") takes them from LAPACK's gesv
// and gecon: the LU factorisation of the square a, b a vector or a matrix of its rows, one dtype (the caller promotes);
// rcond 1 / (‖a‖₁ ‖a⁻¹‖₁), the inverse's norm estimated from the factors. A float32 matrix of native_single_least
// rows and more in float32, a smaller one in double, and a float64 one of mixed_precision_least rows and few right-hand
// sides in mixed precision, as solve.
std::tuple<any_tensor, double> solve_conditioned(const any_tensor& a, const any_tensor& b)
{
    const std::vector<std::size_t>& shape {shape_of(a)};
    if (shape.size() != 2 || shape[0] != shape[1] || shape_of(b).empty() || shape_of(b).size() > 2 || shape_of(b)[0] != shape[0]
        || a.index() != b.index()) {
        throw std::runtime_error("solve: a square matrix and a vector or matrix of its rows, of one dtype");
    }
    if (native_single(a)) {
        return solved_conditioned(std::get<single_tensor>(a), std::get<single_tensor>(b));
    }
    if (is_single(a)) {
        auto [x, rcond] {solve_conditioned(widened(a), widened(b))};
        return {narrowed(x), rcond};
    }
    if (is_complex(a)) {
        return solved_conditioned(std::get<cplx_tensor>(a), std::get<cplx_tensor>(b));
    }
    const auto&       ta {std::get<real_tensor>(a)};
    const auto&       tb {std::get<real_tensor>(b)};
    const std::size_t n {shape[0]};
    const std::size_t k {shape_of(b).size() == 1 ? 1 : shape_of(b)[1]};
    if (n >= mixed_precision_least && k * 64 <= n) { // as solve's: the estimate from the single-precision factors
        const sb::scoped_gil_release              unlocked {releases_gil_cubic(n * n)};
        double                                    rcond {0.0};
        std::optional<numerical::matrix<double>> x {numerical::detail::mixed_precision_solve(matrix_from(ta), numerical::matrix<double> {n, k, numerical::buffer<double>(tb.data().begin(), tb.data().end())}, &rcond)};
        if (x) {
            return {any_tensor {real_tensor {tb.shape(), std::move(*x).elements()}}, rcond};
        }
    }
    return solved_conditioned(ta, tb);
}

// factor_condition(factor, a, kind, lower) -> rcond, the reciprocal condition number 1 / (‖A‖₁ ‖A⁻¹‖₁) of a
// square matrix of one dtype as scipy.linalg.solve estimates it: kind 0, A = L Lᴴ (lower) or Uᴴ U from cho_factor's
// factor, ‖A‖₁ of the Hermitian matrix of a's triangle (LAPACK's pocon); kind 1, the triangle of a itself, factor
// unread (trcon).
double factor_condition(const any_tensor& factor, const any_tensor& a, int kind, bool lower)
{
    const std::vector<std::size_t>& shape {shape_of(a)};
    if (shape.size() != 2 || shape[0] != shape[1] || shape_of(factor) != shape || factor.index() != a.index() || kind < 0 || kind > 1) {
        throw std::runtime_error("factor_condition: a square matrix and its factor, of one dtype");
    }
    if (is_single(a)) {
        return factor_condition(widened(factor), widened(a), kind, lower);
    }
    const std::size_t            n {shape[0]};
    const sb::scoped_gil_release unlocked {releases_gil(n * n)};
    return visit_numeric([&](const auto& ta) -> double {
        const auto* const at {ta.data().data()};
        if (kind == 1) {
            numerical::detail::require_finite_triangle(at, n, lower, at, 0);
            return numerical::detail::triangular_reciprocal_condition(at, n, lower);
        }
        const auto* const factored {std::get<std::decay_t<decltype(ta)>>(factor).data().data()};
        numerical::detail::require_finite_triangle(factored, n, lower, at, 0);
        return numerical::detail::cholesky_reciprocal_condition(factored, n, lower, one_norm_of(at, n, true, lower));
    }, a);
}

// solve_banded_conditioned(ab, b, lower, upper) -> (x, rcond), as scipy.linalg.solve(a, b, assume_a="banded") takes
// them from LAPACK's gbsv and gbcon: solve_banded's operands, rcond 1 / (‖A‖₁ ‖A⁻¹‖₁) estimated from the band's
// factors; single precision computed in double.
std::tuple<any_tensor, double> solve_banded_conditioned(const any_tensor& ab, const any_tensor& b, std::size_t lower, std::size_t upper)
{
    if (shape_of(ab).size() != 2 || shape_of(b).empty() || shape_of(b).size() > 2 || ab.index() != b.index()) {
        throw std::runtime_error("solve_banded expects a band matrix and a vector or matrix of one dtype");
    }
    if (is_single(ab)) {
        auto [x, rcond] {solve_banded_conditioned(widened(ab), widened(b), lower, upper)};
        return {narrowed(x), rcond};
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(ab) * (lower + 1))};
    if (is_complex(ab)) {
        auto [x, rcond] {numerical::solve_banded_conditioned(lower, upper, matrix_from(std::get<cplx_tensor>(ab)), right_hand_sides(std::get<cplx_tensor>(b)))};
        return {shaped_like(std::move(x), b), rcond};
    }
    auto [x, rcond] {numerical::solve_banded_conditioned(lower, upper, matrix_from(std::get<real_tensor>(ab)), right_hand_sides(std::get<real_tensor>(b)))};
    return {shaped_like(std::move(x), b), rcond};
}

namespace {

    template <typename T>
    std::tuple<any_tensor, any_tensor> hessenberg_of(const numerical::tensor<T>& t, bool calc_q)
    {
        const std::size_t    n {t.shape()[0]};
        numerical::matrix<T> m {matrix_from(t)};
        numerical::detail::require_finite(m, "hessenberg");
        numerical::buffer<T> h {std::move(m).elements()};
        numerical::buffer<T> qt;
        {
            const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
            qt = numerical::detail::hessenberg(h, n, 0, n, calc_q);
            for (std::size_t i {2}; i < n; ++i) { // below the subdiagonal: zero, as SciPy's triu(h, -1)
                std::fill(h.begin() + static_cast<std::ptrdiff_t>(i * n), h.begin() + static_cast<std::ptrdiff_t>((i * n) + i - 1), T {});
            }
        }
        numerical::tensor<T> q {{0, 0}, numerical::buffer<T> {}};
        if (calc_q) {
            q = numerical::tensor<T> {numerical::transpose(numerical::matrix<T> {n, n, std::move(qt)})};
        }
        return {any_tensor {numerical::tensor<T> {{n, n}, std::move(h)}}, any_tensor {std::move(q)}};
    }

    template <typename T>
    std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> balance_of(const numerical::tensor<T>& t, bool permute, bool scale)
    {
        numerical::balanced_matrix<T> balanced {numerical::matrix_balance(matrix_from(t), permute, scale)};
        return {any_tensor {numerical::tensor<T> {std::move(balanced.b)}}, any_tensor {real_tensor {balanced.scale}}, std::move(balanced.permutation)};
    }
} // namespace

// hessenberg(a, calc_q) -> (H, Q), as scipy.linalg.hessenberg(a, calc_q=True): A = Q H Qᴴ by Householder reflections
// (LAPACK's gehrd, unbalanced, as SciPy's), H's entries below its subdiagonal zero; Q 0 × 0 without calc_q.
std::tuple<any_tensor, any_tensor> hessenberg(const any_tensor& a, bool calc_q)
{
    const std::vector<std::size_t>& shape {shape_of(a)};
    if (shape.size() != 2 || shape[0] != shape[1]) {
        throw std::runtime_error("hessenberg: expected square matrix");
    }
    if (is_single(a)) {
        return narrowed(hessenberg(widened(a), calc_q));
    }
    if (is_complex(a)) {
        return hessenberg_of(std::get<cplx_tensor>(a), calc_q);
    }
    return hessenberg_of(std::get<real_tensor>(a), calc_q);
}

// matrix_balance(a, permute, scale) -> (B, scaling, permutation), as scipy.linalg.matrix_balance(a, permute, scale,
// separate=True): B = T⁻¹ A T, T = P D, P e_c = e_{permutation[c]}; the scaling float64 whatever the input, as SciPy's.
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> matrix_balance(const any_tensor& a, bool permute, bool scale)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("matrix_balance: The data matrix for balancing should be square.");
    }
    if (is_single(a)) {
        auto [b, scaling, permutation] {matrix_balance(widened(a), permute, scale)};
        return {narrowed(b), std::move(scaling), std::move(permutation)};
    }
    if (is_complex(a)) {
        return balance_of(std::get<cplx_tensor>(a), permute, scale);
    }
    return balance_of(std::get<real_tensor>(a), permute, scale);
}

// tridiagonal_eigen(d, e, vectors) -> (w, v), as scipy.linalg.eigh_tridiagonal (and eigvalsh_tridiagonal without
// vectors, v then 0 × 0): float64 vectors (the caller converts), the eigenvalues ascending.
std::tuple<any_tensor, any_tensor> tridiagonal_eigen(const any_tensor& d, const any_tensor& e, bool vectors)
{
    if (shape_of(d).size() != 1 || shape_of(e).size() != 1 || !std::holds_alternative<real_tensor>(d) || !std::holds_alternative<real_tensor>(e)) {
        throw std::runtime_error("eigh_tridiagonal: d and e are real vectors");
    }
    const numerical::vector<double> diagonal {std::get<real_tensor>(d).data()};
    const numerical::vector<double> off {std::get<real_tensor>(e).data()};
    const sb::scoped_gil_release    unlocked {releases_gil_cubic(diagonal.size() * diagonal.size())};
    if (!vectors) {
        return {any_tensor {real_tensor {numerical::tridiagonal_eigenvalues(diagonal, off)}}, any_tensor {real_tensor {{0, 0}, numerical::buffer<double> {}}}};
    }
    auto [values, basis] {numerical::tridiagonal_eigen(diagonal, off)};
    return {any_tensor {real_tensor {values}}, any_tensor {real_tensor {std::move(basis)}}};
}

// band_tridiagonal(lower, basis) -> (d, e, w): the real symmetric or complex Hermitian band matrix of lower form
// lower ((u + 1) × n, float64 or complex128: the caller converts) reduced to real tridiagonal form by plane rotations,
// as LAPACK's dsbtrd and zhbtrd (numerical::band_tridiagonal); w the basis (0 × 0 without basis), of lower's dtype.
std::tuple<any_tensor, any_tensor, any_tensor> band_tridiagonal(const any_tensor& lower, bool basis)
{
    if (shape_of(lower).size() != 2) {
        throw std::runtime_error("eig_banded: the band is a matrix");
    }
    return std::visit([basis](const auto& t) -> std::tuple<any_tensor, any_tensor, any_tensor> {
                          using T = element_of_t<std::decay_t<decltype(t)>>;
                          if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>) {
                              const numerical::matrix<T>   band {t.shape()[0], t.shape()[1], numerical::buffer<T>(t.data().begin(), t.data().end())};
                              const sb::scoped_gil_release unlocked {releases_gil_cubic(band.cols() * band.rows())};
                              numerical::band_tridiagonal_form<T> form {numerical::band_tridiagonal(band, basis)};
                              any_tensor                          w {numerical::tensor<T> {{0, 0}, numerical::buffer<T> {}}};
                              if (basis) {
                                  w = any_tensor {numerical::tensor<T> {std::move(form.w)}};
                              }
                              return {any_tensor {real_tensor {form.d}}, any_tensor {real_tensor {form.e}}, std::move(w)};
                          }
                          else {
                              throw std::runtime_error("eig_banded: a float64 or complex128 band");
                          }
                      }, lower);
}

// tridiagonal_select(d, e, by_value, a, b) -> w: the eigenvalues of indices a … b, or in (a, b] where by_value, of
// the real symmetric tridiagonal, ascending, as scipy.linalg.eigvalsh_tridiagonal with a selection: bisection on
// Sturm's counts (dstebz) for up to n p / tridiagonal_bisection_share of them on p threads, the QL iteration's whole
// spectrum past: k bisections cost k n per step shared out to the threads, the QL n² for all on one (arm64: the two
// even near k = n / 25 on one thread, n / 4.5 on eight, at orders 1000 to 16000).
constexpr std::size_t tridiagonal_bisection_share {32};

any_tensor tridiagonal_select(const any_tensor& d, const any_tensor& e, bool by_value, double a, double b)
{
    if (shape_of(d).size() != 1 || shape_of(e).size() != 1 || !std::holds_alternative<real_tensor>(d) || !std::holds_alternative<real_tensor>(e)) {
        throw std::runtime_error("eigvalsh_tridiagonal: d and e are real vectors");
    }
    const numerical::vector<double> diagonal {std::get<real_tensor>(d).data()};
    const numerical::vector<double> off {std::get<real_tensor>(e).data()};
    const std::size_t               n {diagonal.size()};
    const sb::scoped_gil_release    unlocked {releases_gil_cubic(n * n)};
    std::ptrdiff_t                  first {static_cast<std::ptrdiff_t>(a)};
    std::ptrdiff_t                  last {static_cast<std::ptrdiff_t>(b)};
    if (by_value) {
        std::tie(first, last) = numerical::tridiagonal_eigenvalue_range(diagonal, off, a, b);
    }
    if (last < first) {
        return any_tensor {real_tensor {{0}, numerical::buffer<double> {}}};
    }
    const auto from {static_cast<std::size_t>(first)};
    const auto to {static_cast<std::size_t>(last)};
    const std::size_t count {to - from + 1};
    if (count * tridiagonal_bisection_share <= n * numerical::detail::parallel_threads(count, numerical::detail::sturm_bisection_work * n)) {
        return any_tensor {real_tensor {numerical::tridiagonal_eigenvalues(diagonal, off, from, to)}};
    }
    const numerical::vector<double> all {numerical::tridiagonal_eigenvalues(diagonal, off)};
    return any_tensor {real_tensor {numerical::vector<double> {numerical::buffer<double>(all.begin() + first, all.begin() + last + 1)}}};
}

// rsf2csf(T, Z) -> (T, Z), as scipy.linalg.rsf2csf: the real Schur form made complex, each 2 × 2 block triangularised
// by a rotation (detail::complex_schur_form), a subdiagonal entry within eps of its neighbours' magnitudes set to 0
// first, as SciPy's; real T and Z of one dtype (the caller promotes), single precision computed in double.
std::tuple<any_tensor, any_tensor> rsf2csf(const any_tensor& t, const any_tensor& z)
{
    const std::vector<std::size_t>& shape {shape_of(t)};
    if (shape.size() != 2 || shape[0] != shape[1] || shape_of(z) != shape || t.index() != z.index() || is_complex(t)) {
        throw std::runtime_error("rsf2csf: T and Z are real square matrices of one shape and dtype");
    }
    if (is_single(t)) {
        auto [tc, zc] {rsf2csf(widened(t), widened(z))};
        return {narrowed(tc), narrowed(zc)};
    }
    const numerical::matrix<double> given {matrix_from(std::get<real_tensor>(t))};
    const numerical::matrix<double> basis {matrix_from(std::get<real_tensor>(z))};
    numerical::detail::require_finite(given, "rsf2csf");
    numerical::detail::require_finite(basis, "rsf2csf");
    const std::size_t         n {shape[0]};
    const double              eps {std::numeric_limits<double>::epsilon()};
    numerical::buffer<double> form(given.begin(), given.end());
    for (std::size_t m {1}; m < n; ++m) {
        if (!(std::abs(form[(m * n) + m - 1]) > eps * (std::abs(form[((m - 1) * n) + m - 1]) + std::abs(form[(m * n) + m])))) {
            form[(m * n) + m - 1] = 0.0;
        }
    }
    auto [tc, zc] {numerical::detail::complex_schur_form(numerical::matrix<double> {n, n, std::move(form)}, basis)};
    return {any_tensor {cplx_tensor {std::move(tc)}}, any_tensor {cplx_tensor {std::move(zc)}}};
}

// toeplitz(c, r), hankel(c, r) and circulant(c) -> Tensor, as scipy.linalg's: vectors of one dtype (the caller
// promotes), any of the four.
any_tensor structured(const any_tensor& c, const any_tensor& r, int kind)
{
    if (shape_of(c).size() != 1 || shape_of(r).size() != 1 || c.index() != r.index()) {
        throw std::runtime_error("toeplitz, hankel and circulant expect vectors of one dtype");
    }
    return visit_numeric([&](const auto& column) -> any_tensor {
                          using tensor_type = std::decay_t<decltype(column)>;
                          using T           = element_of_t<tensor_type>;
                          const numerical::vector<T> first {column.data()};
                          const numerical::vector<T> row {std::get<tensor_type>(r).data()};
                          switch (kind) {
                          case 0: return any_tensor {tensor_type {numerical::toeplitz(first, row)}};
                          case 1: return any_tensor {tensor_type {numerical::hankel(first, row)}};
                          default: return any_tensor {tensor_type {numerical::circulant(first)}};
                          }
                      }, c);
}

// _block_diag(blocks) -> Tensor, as scipy.linalg.block_diag: matrices of one dtype (the caller promotes).
PyObject* module_block_diag(PyObject* /*self*/, PyObject* args)
{
    PyObject* seq = nullptr;
    if (PyArg_ParseTuple(args, "O", &seq) == 0) {
        return nullptr;
    }
    const Py_ssize_t count {PySequence_Size(seq)};
    if (count <= 0) {
        if (count == 0) {
            PyErr_SetString(PyExc_ValueError, "_block_diag: at least one matrix");
        }
        return nullptr;
    }
    std::vector<const any_tensor*> parts;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* item = PySequence_GetItem(seq, i); // new ref; the sequence keeps the tensor alive
        if (item == nullptr) {
            return nullptr;
        }
        const any_tensor* part = numeric_tensor(item);
        Py_DECREF(item);
        if (part == nullptr) {
            return nullptr;
        }
        if (shape_of(*part).size() != 2 || (!parts.empty() && part->index() != parts.front()->index())) {
            PyErr_SetString(sciforge_module_error(), "_block_diag: matrices of one dtype");
            return nullptr;
        }
        parts.push_back(part);
    }
    try {
        return visit_numeric([&](const auto& first) {
            using tensor_type = std::decay_t<decltype(first)>;
            using T           = element_of_t<tensor_type>;
            std::vector<numerical::matrix<T>> blocks;
            blocks.reserve(parts.size());
            for (const any_tensor* part : parts) {
                blocks.push_back(matrix_from(std::get<tensor_type>(*part)));
            }
            return wrap(any_tensor {tensor_type {numerical::block_diag(blocks)}});
        }, *parts.front());
    }
    catch (...) {
        return set_cpp_error();
    }
}

// qr_pivoted(a, complete) -> (Q, R, P), as scipy.linalg.qr(a, pivoting=True): P the columns' origins.
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> qr_pivoted(const any_tensor& a, bool complete)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("qr with pivoting expects a matrix");
    }
    if (is_single(a)) {
        auto [q, r, p] {qr_pivoted(widened(a), complete)};
        return {narrowed(q), narrowed(r), std::move(p)};
    }
    const numerical::qr_mode     mode {complete ? numerical::qr_mode::complete : numerical::qr_mode::reduced};
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    return visit_numeric([&](const auto& t) -> std::tuple<any_tensor, any_tensor, std::vector<std::size_t>> {
                          using tensor_type = std::decay_t<decltype(t)>;
                          using T           = element_of_t<tensor_type>;
                          if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>) {
                              const numerical::pivoted_qr_decomposition<T> f {matrix_from(t), mode};
                              return {any_tensor {tensor_type {f.q()}}, any_tensor {tensor_type {f.r()}}, f.permutation()};
                          }
                          else {
                              throw std::runtime_error("qr with pivoting: single precision is widened first");
                          }
                      }, a);
}

// ldl(a, lower, hermitian) -> (lu, d, perm, ignored), as scipy.linalg.ldl: ignored where a Hermitian complex matrix's
// diagonal has an imaginary part (SciPy's ComplexWarning); single precision computed in double.
std::tuple<any_tensor, any_tensor, std::vector<std::size_t>, bool> ldl(const any_tensor& a, bool lower, bool hermitian)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("ldl expects a matrix");
    }
    if (is_single(a)) {
        auto [l, d, p, ignored] {ldl(widened(a), lower, hermitian)};
        return {narrowed(l), narrowed(d), std::move(p), ignored};
    }
    const sb::scoped_gil_release unlocked {releases_gil(count_of(a) * 8)};
    return visit_numeric([&](const auto& t) -> std::tuple<any_tensor, any_tensor, std::vector<std::size_t>, bool> {
                          using tensor_type = std::decay_t<decltype(t)>;
                          using T           = element_of_t<tensor_type>;
                          if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>) {
                              const numerical::matrix<T>               m {matrix_from(t)};
                              const numerical::ldl_decomposition<T>    f {m, lower, hermitian};
                              bool                                     ignored {false};
                              for (std::size_t i {0}; i < m.rows() && i < m.cols(); ++i) {
                                  ignored = ignored || (hermitian && std::imag(m(i, i)) != 0.0);
                              }
                              return {any_tensor {tensor_type {f.factor()}}, any_tensor {tensor_type {f.d()}}, f.permutation(), ignored};
                          }
                          else {
                              throw std::runtime_error("ldl: single precision is widened first");
                          }
                      }, a);
}

// lstsq(a, b, rtol) -> (x, residuals, rank, s), as numpy.linalg.lstsq (SVD; a rank-2; b rank-1, or rank-2 with one
// right-hand side per column).
lstsq_result lstsq(const any_tensor& a, const any_tensor& b, std::optional<double> rtol)
{
    if (shape_of(a).size() != 2 || (shape_of(b).size() != 1 && shape_of(b).size() != 2)) {
        throw std::runtime_error("lstsq(a, b) needs a rank-2 a and a rank-1 or rank-2 b");
    }
    if (a.index() != b.index()) {
        throw std::runtime_error("lstsq operands must share one dtype");
    }
    if (is_single(a)) {
        return narrowed(lstsq(widened(a), widened(b), single_rtol(a, rtol, std::nullopt)));
    }
    const numerical::rank_cutoff cutoff {cutoff_named(rtol, std::nullopt)};
    if (is_complex(a)) {
        return do_lstsq<std::complex<double>>(std::get<cplx_tensor>(a), std::get<cplx_tensor>(b), cutoff);
    }
    return do_lstsq<double>(std::get<real_tensor>(a), std::get<real_tensor>(b), cutoff);
}

// cholesky(a, upper) -> Tensor: the lower factor L of A = L Lᴴ, or with upper the factor U of A = Uᴴ U, from A's upper
// triangle, as numpy.linalg.cholesky(a, upper=True).
any_tensor cholesky(const any_tensor& v, bool upper)
{
    if (shape_of(v).size() < 2) {
        throw std::runtime_error("cholesky expects a matrix or a stack of matrices (rank ≥ 2)");
    }
    if (shape_of(v).size() > 2) {
        const stack_shape s {stack_of(v)};
        return over_stack_into(v, {s.rows, s.cols}, [upper](auto&& m) {
            using T = std::decay_t<decltype(*m.begin())>;
            auto lower {numerical::cholesky_decomposition<T> {lower_read(std::move(m), upper)}.lower()};
            return upper ? numerical::detail::adjoint(lower) : lower;
        });
    }
    if (native_single(v)) {
        return do_cholesky<float>(std::get<single_tensor>(v), upper);
    }
    if (is_single(v)) {
        return narrowed(cholesky(widened(v), upper));
    }
    if (is_complex(v)) {
        return do_cholesky<std::complex<double>>(std::get<cplx_tensor>(v), upper);
    }
    return do_cholesky<double>(std::get<real_tensor>(v), upper);
}

// solve_triangular(a, b, lower, trans, unit) -> Tensor, as scipy.linalg.solve_triangular: a square, b a vector or a
// matrix of a's dtype; single precision solved in double and rounded.
any_tensor solve_triangular(const any_tensor& a, const any_tensor& b, bool lower, int trans, bool unit)
{
    const numerical::triangular_op op {triangular_op_of(trans)};
    if (shape_of(a).size() != 2 || shape_of(a)[0] != shape_of(a)[1]) {
        throw std::runtime_error("solve_triangular: expected a square matrix");
    }
    if (shape_of(b).empty() || shape_of(b).size() > 2) {
        throw std::runtime_error("solve_triangular: b must be a vector or a matrix");
    }
    if (a.index() != b.index()) {
        throw std::runtime_error("solve_triangular operands must share one dtype");
    }
    if (is_single(a)) {
        return narrowed(solve_triangular(widened(a), widened(b), lower, trans, unit));
    }
    if (is_complex(a)) {
        return do_solve_triangular<std::complex<double>>(std::get<cplx_tensor>(a), std::get<cplx_tensor>(b), lower, op, unit);
    }
    return do_solve_triangular<double>(std::get<real_tensor>(a), std::get<real_tensor>(b), lower, op, unit);
}

// lu_full(a) -> (rows, L, U): numerical::lu_factors of an m × n matrix, as scipy.linalg.lu needs it: row i of L U is
// row rows[i] of a; single precision computed in double and rounded.
std::tuple<std::vector<std::size_t>, any_tensor, any_tensor> lu_full(const any_tensor& a)
{
    if (shape_of(a).size() != 2) {
        throw std::runtime_error("lu: expected a matrix");
    }
    if (is_single(a)) {
        auto [rows, l, u] {lu_full(widened(a))};
        return {std::move(rows), narrowed(std::move(l)), narrowed(std::move(u))};
    }
    const auto factored = [](const auto& t) -> std::tuple<std::vector<std::size_t>, any_tensor, any_tensor> {
        const sb::scoped_gil_release unlocked {releases_gil_cubic(t.data().size())};
        auto                         f {numerical::lu_factors(matrix_from(t))};
        return {std::move(f.rows), any_tensor {std::decay_t<decltype(t)> {std::move(f.l)}}, any_tensor {std::decay_t<decltype(t)> {std::move(f.u)}}};
    };
    return is_complex(a) ? factored(std::get<cplx_tensor>(a)) : factored(std::get<real_tensor>(a));
}

std::tuple<any_tensor, std::vector<std::size_t>> lu_factor(const any_tensor& a)
{
    if (shape_of(a).size() != 2 || shape_of(a)[0] != shape_of(a)[1]) {
        throw std::runtime_error("lu_factor: expected a square matrix");
    }
    if (native_single(a)) {
        return do_lu_factor<float>(std::get<single_tensor>(a));
    }
    if (is_single(a)) {
        auto [lu, swaps] {lu_factor(widened(a))};
        return {narrowed(lu), swaps};
    }
    if (is_complex(a)) {
        return do_lu_factor<std::complex<double>>(std::get<cplx_tensor>(a));
    }
    return do_lu_factor<double>(std::get<real_tensor>(a));
}

// LAPACK's interchanges in `piv` (a tuple or list of ints read directly, any other sequence item by item), n of them,
// each in [0, n), into `swaps`; false, no error set, for anything else.
bool interchanges_of(PyObject* piv, std::size_t n, std::vector<std::size_t>& swaps)
{
    const bool       tuple {PyTuple_Check(piv) != 0};
    const bool       list {PyList_Check(piv) != 0};
    const Py_ssize_t length {tuple ? PyTuple_Size(piv) : list ? PyList_Size(piv) : PySequence_Size(piv)};
    if (length < 0 || static_cast<std::size_t>(length) != n) {
        PyErr_Clear();
        return false;
    }
    swaps.resize(n);
    for (std::size_t i {0}; i < n; ++i) {
        const auto       at {static_cast<Py_ssize_t>(i)};
        PyObject* const  item {tuple  ? Py_XNewRef(PyTuple_GetItem(piv, at))
                               : list ? Py_XNewRef(PyList_GetItem(piv, at))
                                      : PySequence_GetItem(piv, at)}; // new ref
        const Py_ssize_t value {item == nullptr ? -1 : PyLong_Check(item) != 0 ? PyLong_AsSsize_t(item) : PyNumber_AsSsize_t(item, nullptr)};
        Py_XDECREF(item);
        if (PyErr_Occurred() != nullptr || value < 0 || static_cast<std::size_t>(value) >= n) {
            PyErr_Clear();
            return false;
        }
        swaps[i] = static_cast<std::size_t>(value);
    }
    return true;
}

// lu_solve(lu, piv, b, trans) -> Tensor, as scipy.linalg.lu_solve((lu, piv), b, trans): `piv` a sequence of LAPACK's
// interchanges (lu_factor's), each in [0, n); a zero on U's diagonal raises, where SciPy's divides by it.
any_tensor lu_solve(const any_tensor& lu, PyObject* piv, const any_tensor& b, int trans)
{
    const numerical::triangular_op op {triangular_op_of(trans)};
    if (shape_of(lu).size() != 2 || shape_of(lu)[0] != shape_of(lu)[1]) {
        throw std::runtime_error("lu_solve: expected a square lu");
    }
    const std::size_t n {shape_of(lu)[0]};
    if (shape_of(b).empty() || shape_of(b).size() > 2 || shape_of(b)[0] != n) {
        throw std::runtime_error("lu_solve: b must be a vector or a matrix of the factor's row count");
    }
    if (lu.index() != b.index()) {
        throw std::runtime_error("lu_solve operands must share one dtype");
    }
    std::vector<std::size_t> swaps;
    if (!interchanges_of(piv, n, swaps)) {
        throw std::runtime_error("lu_solve: piv must be a sequence of the factor's row count, each interchange in [0, n)");
    }
    if (native_single(lu)) {
        return lu_solved(std::get<single_tensor>(lu).data().data(), swaps, std::get<single_tensor>(b).data().data(), shape_of(b), op);
    }
    if (is_single(lu)) {
        return narrowed(lu_solve(widened(lu), piv, widened(b), trans));
    }
    if (is_complex(lu)) {
        return lu_solved(std::get<cplx_tensor>(lu).data().data(), swaps, std::get<cplx_tensor>(b).data().data(), shape_of(b), op);
    }
    return lu_solved(std::get<real_tensor>(lu).data().data(), swaps, std::get<real_tensor>(b).data().data(), shape_of(b), op);
}

// qr(a, mode) -> (Q, R), mode "reduced" or "complete", through the tuple-caster.
std::tuple<any_tensor, any_tensor> qr(const any_tensor& v, const std::string& name)
{
    using numerical::qr_mode;
    const qr_mode mode {method_named<qr_mode>(name, {{"reduced", qr_mode::reduced}, {"complete", qr_mode::complete}})};
    if (shape_of(v).size() < 2) {
        throw std::runtime_error("qr expects a matrix or a stack of matrices (rank ≥ 2)");
    }
    if (shape_of(v).size() > 2) {
        return over_stack<std::tuple<any_tensor, any_tensor>>(v, [&](const any_tensor& m) { return qr(m, name); });
    }
    if (is_single(v)) {
        return narrowed(qr(widened(v), name));
    }
    if (is_complex(v)) {
        return do_qr<std::complex<double>>(std::get<cplx_tensor>(v), mode);
    }
    return do_qr<double>(std::get<real_tensor>(v), mode);
}

// qr_r(a) -> R, k×n, qr's R to the bit with Q never formed (numpy.linalg.qr's mode "r").
any_tensor qr_r(const any_tensor& v)
{
    if (shape_of(v).size() < 2) {
        throw std::runtime_error("qr expects a matrix or a stack of matrices (rank ≥ 2)");
    }
    if (shape_of(v).size() > 2) {
        return over_stack<any_tensor>(v, [](const any_tensor& m) { return qr_r(m); });
    }
    if (is_single(v)) {
        return narrowed(qr_r(widened(v)));
    }
    if (is_complex(v)) {
        return any_tensor {numerical::tensor<std::complex<double>> {numerical::qr_r(matrix_from(std::get<cplx_tensor>(v)))}};
    }
    return any_tensor {numerical::tensor<double> {numerical::qr_r(matrix_from(std::get<real_tensor>(v)))}};
}

// _borrowed_linalg(name, a[, b]) -> the answer, or NotImplemented: qr (b its mode), qr_r and qr_pivoted (b its complete
// flag) of a NumPy matrix of float64, complex128, float32 or complex64 copied into the Tensor of its dtype and given to
// the converting path's native call; cholesky (b its upper flag), solve, determinant, slogdet, inverse or expm of a square
// float64 or complex128 NumPy array read where it lies (borrow_operand), its one copy the one the factorisation takes
// in place, where asarray's Tensor was a copy before it; b, if any, of the same dtype and rank 1 or 2 (a NumPy array
// copied, or a Tensor; its rows are the solve's to check). A float32 or complex64 array is copied into the Tensor of its
// dtype the converting path's native call takes, and given to that call. NotImplemented for anything else (a Tensor,
// a stack, a shape the converting path rejects), the caller then converting: each answer is the converting path's,
// from the same values, and so is each error.
namespace {

// A float32 or complex64 operand read where it lies (borrow_operand's dtype 2 or 3) as the Tensor asarray gave the
// converting path: its own copy, of its dtype.
any_tensor single_copy(const borrowed_operand& operand)
{
    return operand.dtype == 2 ? any_tensor {owned_copy<float>(operand)} : any_tensor {owned_copy<std::complex<float>>(operand)};
}

// Any operand of borrow_operand's dtypes 0 to 3 as the Tensor asarray gave the converting path: its own copy.
any_tensor operand_copy(const borrowed_operand& operand)
{
    if (operand.dtype > 1) {
        return single_copy(operand);
    }
    return operand.dtype == 0 ? any_tensor {owned_copy<double>(operand)} : any_tensor {owned_copy<std::complex<double>>(operand)};
}

// qr (b its mode), qr_r or qr_pivoted (b its complete flag) of a NumPy matrix, the converting path's native on its
// copy; NotImplemented where that path would be taken (see module_borrowed_linalg).
PyObject* borrowed_qr(const std::string& operation, PyObject* a, PyObject* b)
{
    borrowed_operand matrix;
    const bool       tensor {PyObject_TypeCheck(a, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
    if (tensor || !borrow_operand(a, matrix) || matrix.dtype > 3 || matrix.shape.size() != 2 || matrix.shape[0] == 0
        || matrix.shape[1] == 0 || (operation == "qr_r") != (b == nullptr) || (operation == "qr" && PyUnicode_Check(b) == 0)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    int complete {0};
    if (operation == "qr_pivoted") {
        complete = PyObject_IsTrue(b);
        if (complete < 0) {
            return nullptr;
        }
    }
    const char* mode {operation == "qr" ? PyUnicode_AsUTF8AndSize(b, nullptr) : ""};
    if (mode == nullptr) {
        return nullptr;
    }
    try {
        const any_tensor copy {operand_copy(matrix)};
        if (operation == "qr_r") {
            return wrap(qr_r(copy));
        }
        if (operation == "qr") {
            auto [q, r] {qr(copy, mode)};
            return Py_BuildValue("(NN)", wrap(std::move(q)), wrap(std::move(r)));
        }
        auto [q, r, p] {qr_pivoted(copy, complete != 0)};
        PyObject* columns {PyTuple_New(static_cast<Py_ssize_t>(p.size()))}; // new ref
        if (columns == nullptr) {
            return nullptr;
        }
        for (std::size_t j {0}; j < p.size(); ++j) {
            PyObject* origin {PyLong_FromSize_t(p[j])};
            if (origin == nullptr) {
                Py_DECREF(columns);
                return nullptr;
            }
            PyTuple_SetItem(columns, static_cast<Py_ssize_t>(j), origin); // steals origin
        }
        return Py_BuildValue("(NNN)", wrap(std::move(q)), wrap(std::move(r)), columns);
    }
    catch (...) {
        return set_cpp_error();
    }
}

} // namespace

PyObject* module_borrowed_linalg(PyObject* /*self*/, PyObject* args)
{
    const char* name = nullptr;
    PyObject*   a    = nullptr;
    PyObject*   b    = nullptr;
    if (PyArg_ParseTuple(args, "sO|O", &name, &a, &b) == 0) {
        return nullptr;
    }
    const std::string operation {name};
    if (operation == "qr" || operation == "qr_r" || operation == "qr_pivoted") {
        return borrowed_qr(operation, a, b);
    }
    if (operation == "cholesky") { // the third argument is the upper flag, not a right-hand side
        const int upper {b == nullptr ? 0 : PyObject_IsTrue(b)};
        if (upper < 0) {
            return nullptr;
        }
        borrowed_operand matrix;
        const bool       tensor {PyObject_TypeCheck(a, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
        if (tensor || !borrow_operand(a, matrix) || matrix.dtype > 3 || matrix.shape.size() != 2 || matrix.shape[0] != matrix.shape[1]
            || matrix.shape[0] == 0) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (matrix.dtype > 1) { // single precision: the converting path's own call, without its Python steps
            try {
                return wrap(cholesky(single_copy(matrix), upper != 0));
            }
            catch (...) {
                return set_cpp_error();
            }
        }
        const std::size_t order {matrix.shape[0]};
        const auto factor = [&]<typename T>(std::type_identity<T>) -> PyObject* {
            std::optional<any_tensor> l;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(order * order)};
                l.emplace(cholesky_copied(lower_read(matrix_of_elements(static_cast<const T*>(matrix.data), order, order), upper != 0), upper != 0));
            }
            return wrap(std::move(*l));
        };
        try {
            return matrix.dtype == 0 ? factor(std::type_identity<double> {}) : factor(std::type_identity<std::complex<double>> {});
        }
        catch (...) {
            return set_cpp_error();
        }
    }
    borrowed_operand  left;
    const bool        tensor {PyObject_TypeCheck(a, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
    if (tensor || !borrow_operand(a, left) || left.dtype > 3 || left.shape.size() != 2 || left.shape[0] != left.shape[1]
        || left.shape[0] == 0 || (operation == "solve") != (b != nullptr)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const std::size_t n {left.shape[0]};
    borrowed_operand  right;
    if (b != nullptr && (!borrow_operand(b, right) || right.dtype != left.dtype || right.shape.empty() || right.shape.size() > 2)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    if (left.dtype > 1) { // single precision: the converting path's own calls (each in double, narrowed), without its Python steps
        try {
            const any_tensor matrix {single_copy(left)};
            if (operation == "determinant") {
                return determinant_scalar(matrix);
            }
            if (operation == "slogdet") {
                return slogdet_scalars(matrix);
            }
            if (operation == "solve") {
                const bool rhs_tensor {PyObject_TypeCheck(b, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
                return wrap(solve(matrix, rhs_tensor ? *reinterpret_cast<sb::wrapper<any_tensor>*>(b)->held : single_copy(right)));
            }
            if (operation == "inverse") {
                return wrap(inverse(matrix));
            }
            if (operation == "expm") {
                return wrap(expm(matrix));
            }
            Py_RETURN_NOTIMPLEMENTED;
        }
        catch (...) {
            return set_cpp_error();
        }
    }
    const auto run = [&]<typename T>(std::type_identity<T>) -> PyObject* {
        std::optional<numerical::tensor<T>> rhs;
        if (b != nullptr) {
            const bool rhs_tensor {PyObject_TypeCheck(b, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
            if (rhs_tensor) {
                rhs.emplace(std::get<numerical::tensor<T>>(*reinterpret_cast<sb::wrapper<any_tensor>*>(b)->held));
            }
            else {
                rhs.emplace(owned_copy<T>(right));
            }
        }
        if (operation == "solve") {
            std::optional<any_tensor> x;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
                if constexpr (std::is_same_v<T, double>) { // the Tensor path's: mixed precision from order 2000
                    x.emplace(solve_mixed(static_cast<const double*>(left.data), n, *rhs));
                }
                else {
                    x.emplace(solve_copied(matrix_of_elements(static_cast<const T*>(left.data), n, n), *rhs));
                }
            }
            return wrap(std::move(*x));
        }
        if (operation == "inverse") {
            std::optional<numerical::tensor<T>> inverse;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
                inverse.emplace(numerical::inverse(matrix_of_elements(static_cast<const T*>(left.data), n, n)));
            }
            return wrap(any_tensor {std::move(*inverse)});
        }
        if (operation == "expm") {
            std::optional<numerical::tensor<T>> exponential;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
                exponential.emplace(numerical::expm(matrix_of_elements(static_cast<const T*>(left.data), n, n)));
            }
            return wrap(any_tensor {std::move(*exponential)});
        }
        if (operation == "determinant") {
            std::optional<T> value;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
                value.emplace(numerical::determinant(matrix_of_elements(static_cast<const T*>(left.data), n, n)));
            }
            return rank0(*value);
        }
        if (operation == "slogdet") {
            std::optional<std::pair<T, double>> value;
            {
                const sb::scoped_gil_release unlocked {releases_gil_cubic(n * n)};
                value.emplace(numerical::lu_decomposition<T> {matrix_of_elements(static_cast<const T*>(left.data), n, n)}.log_determinant());
            }
            PyObject* sign {rank0(value->first)}; // new ref
            if (sign == nullptr) {
                return nullptr;
            }
            PyObject* logarithm {rank0(value->second)};
            if (logarithm == nullptr) {
                Py_DECREF(sign);
                return nullptr;
            }
            return Py_BuildValue("(NN)", sign, logarithm);
        }
        Py_RETURN_NOTIMPLEMENTED;
    };
    try {
        return left.dtype == 0 ? run(std::type_identity<double> {}) : run(std::type_identity<std::complex<double>> {});
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_solve_triangular(a, b, lower, trans, unit) -> Tensor or NotImplemented: solve_triangular of a square
// float64 or complex128 NumPy array read where it lies (borrow_operand), b a Tensor or NumPy array of its dtype, rank 1
// or 2, its rows a's, copied once into the answer the solve overwrites. NotImplemented for anything else (a Tensor a,
// single precision, a shape or dtype the converting path rejects), the caller then converting: the same answer and
// the same errors either way. A NumPy a was copied into a Tensor first: order 4000 with 64 columns, M1 Pro, 14.7 ms
// where the solve takes 9.9.
PyObject* module_borrowed_solve_triangular(PyObject* /*self*/, PyObject* args)
{
    PyObject* a     = nullptr;
    PyObject* b     = nullptr;
    int       lower = 0;
    int       trans = 0;
    int       unit  = 0;
    if (PyArg_ParseTuple(args, "OOpip", &a, &b, &lower, &trans, &unit) == 0) {
        return nullptr;
    }
    borrowed_operand matrix;
    const bool       tensor {PyObject_TypeCheck(a, reinterpret_cast<PyTypeObject*>(sb::class_type<any_tensor>())) != 0};
    if (tensor || !borrow_operand(a, matrix) || matrix.dtype > 1 || matrix.shape.size() != 2 || matrix.shape[0] != matrix.shape[1]) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const std::size_t n {matrix.shape[0]};
    borrowed_operand  right;
    if (!borrow_operand(b, right) || right.dtype != matrix.dtype || right.shape.empty() || right.shape.size() > 2 || right.shape[0] != n) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const std::size_t k {right.shape.size() == 1 ? 1 : right.shape[1]};
    const auto solve = [&]<typename T>(std::type_identity<T>) -> PyObject* {
        const numerical::triangular_op op {triangular_op_of(trans)};
        const T* const                 first {static_cast<const T*>(right.data)};
        numerical::buffer<T>           x(first, first + (n * k));
        {
            const sb::scoped_gil_release unlocked {releases_gil((n * n) + (n * k))};
            numerical::detail::solve_triangular_in_place(static_cast<const T*>(matrix.data), n, lower != 0, op, unit != 0, x.data(), k);
        }
        return wrap(any_tensor {numerical::tensor<T> {right.shape, std::move(x)}});
    };
    try {
        return matrix.dtype == 0 ? solve(std::type_identity<double> {}) : solve(std::type_identity<std::complex<double>> {});
    }
    catch (...) {
        return set_cpp_error();
    }
}

// _borrowed_factor_solve(factor, piv, b, lower, trans) -> Tensor or NotImplemented: lu_solve (piv a sequence of
// interchanges) or cho_solve (piv None, `lower` the factor's triangle) of a float64 or complex128 factor and right-hand
// sides, each a Tensor or a NumPy array read where it lies (borrow_operand), b copied once into the answer. NotImplemented
// for anything else (single precision, mixed dtypes, a shape or piv the converting path rejects), the caller then
// converting: the same answer and the same errors either way.
PyObject* module_borrowed_factor_solve(PyObject* /*self*/, PyObject* args)
{
    PyObject* a     = nullptr;
    PyObject* piv   = nullptr;
    PyObject* b     = nullptr;
    int       lower = 0;
    int       trans = 0;
    if (PyArg_ParseTuple(args, "OOOpi", &a, &piv, &b, &lower, &trans) == 0) {
        return nullptr;
    }
    borrowed_operand matrix;
    if (!borrow_operand(a, matrix) || matrix.dtype > 1 || matrix.shape.size() != 2 || matrix.shape[0] != matrix.shape[1]) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const std::size_t n {matrix.shape[0]};
    borrowed_operand  right;
    if (!borrow_operand(b, right) || right.dtype != matrix.dtype || right.shape.empty() || right.shape.size() > 2 || right.shape[0] != n) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    std::vector<std::size_t> swaps;
    if (piv != Py_None && !interchanges_of(piv, n, swaps)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    const auto solve = [&]<typename T>(std::type_identity<T>) -> PyObject* {
        const T* const factor {static_cast<const T*>(matrix.data)};
        const T* const rhs {static_cast<const T*>(right.data)};
        return wrap(piv == Py_None ? cho_solved(factor, lower != 0, rhs, right.shape) : lu_solved(factor, swaps, rhs, right.shape, triangular_op_of(trans)));
    };
    try {
        return matrix.dtype == 0 ? solve(std::type_identity<double> {}) : solve(std::type_identity<std::complex<double>> {});
    }
    catch (...) {
        return set_cpp_error();
    }
}

} // namespace numerical_binding
