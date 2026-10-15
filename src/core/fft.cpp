#include "openkl/fft.hpp"
#include "openkl/linalg.hpp"
#include <cmath>
#include <complex>
#include <algorithm>
#include <cstring>
#include <stdexcept>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

namespace openkl {
namespace fft {

namespace {

using cdouble = std::complex<double>;

// Cooley-Tukey Radix-2 FFT
void cooley_tukey_fft(std::vector<cdouble>& a, bool invert) {
    size_t n = a.size();
    if (n <= 1) return;

    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2 * M_PI / len * (invert ? 1.0 : -1.0);
        cdouble wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            cdouble w(1);
            for (size_t j = 0; j < len / 2; ++j) {
                cdouble u = a[i + j];
                cdouble v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (invert) {
        for (size_t i = 0; i < n; ++i) a[i] /= n;
    }
}

// Next power of two
size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Bluestein's algorithm / Chirp Z-transform for arbitrary N
void arbitrary_fft(std::vector<cdouble>& x, bool invert) {
    size_t n = x.size();
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) {
        cooley_tukey_fft(x, invert);
        return;
    }

    size_t m = next_pow2(2 * n - 1);
    std::vector<cdouble> a(m, 0.0);
    std::vector<cdouble> b(m, 0.0);

    double sign = invert ? -1.0 : 1.0;
    for (size_t i = 0; i < n; ++i) {
        double ang = sign * M_PI * (i * i % (2 * n)) / n;
        cdouble chirp(std::cos(ang), std::sin(ang));
        a[i] = x[i] * chirp;
        b[i] = std::conj(chirp);
        if (i > 0) b[m - i] = b[i];
    }

    cooley_tukey_fft(a, false);
    cooley_tukey_fft(b, false);
    for (size_t i = 0; i < m; ++i) a[i] *= b[i];
    cooley_tukey_fft(a, true);

    for (size_t i = 0; i < n; ++i) {
        double ang = sign * M_PI * (i * i % (2 * n)) / n;
        cdouble chirp(std::cos(ang), std::sin(ang));
        x[i] = a[i] * chirp;
        if (invert) x[i] /= n;
    }
}

} // namespace

std::shared_ptr<NDArray> fft(const NDArray& a, int64_t n_in, int64_t axis) {
    (void)axis;
    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    size_t n = n_in > 0 ? static_cast<size_t>(n_in) : a_cast->size();

    std::vector<cdouble> signal(n, 0.0);
    const double* src = a_cast->data<double>();
    size_t copy_len = std::min(n, a_cast->size());
    for (size_t i = 0; i < copy_len; ++i) signal[i] = src[i];

    arbitrary_fft(signal, false);

    // Output is stored as (N, 2) array: [real, imag]
    auto out = NDArray::create({static_cast<int64_t>(n), 2}, DataType::Float64, a.device(), false);
    double* dst = out->data<double>();
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i] = signal[i].real();
        dst[2 * i + 1] = signal[i].imag();
    }
    return out;
}

std::shared_ptr<NDArray> ifft(const NDArray& a, int64_t n_in, int64_t axis) {
    (void)axis;
    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    size_t n = n_in > 0 ? static_cast<size_t>(n_in) : (a_cast->ndim() > 1 && a_cast->shape()[1] == 2 ? a_cast->shape()[0] : a_cast->size());

    std::vector<cdouble> signal(n, 0.0);
    const double* src = a_cast->data<double>();
    if (a_cast->ndim() > 1 && a_cast->shape()[1] == 2) {
        for (size_t i = 0; i < n; ++i) signal[i] = cdouble(src[2 * i], src[2 * i + 1]);
    } else {
        for (size_t i = 0; i < std::min(n, a_cast->size()); ++i) signal[i] = src[i];
    }

    arbitrary_fft(signal, true);

    auto out = NDArray::create({static_cast<int64_t>(n), 2}, DataType::Float64, a.device(), false);
    double* dst = out->data<double>();
    for (size_t i = 0; i < n; ++i) {
        dst[2 * i] = signal[i].real();
        dst[2 * i + 1] = signal[i].imag();
    }
    return out;
}

std::shared_ptr<NDArray> rfft(const NDArray& a, int64_t n_in, int64_t axis) {
    auto full = fft(a, n_in, axis);
    int64_t n_full = full->shape()[0];
    int64_t r_len = n_full / 2 + 1;
    return full->slice({Slice(0, r_len, 1), Slice(0, 2, 1)});
}

std::shared_ptr<NDArray> irfft(const NDArray& a, int64_t n_in, int64_t axis) {
    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    int64_t r_len = a_cast->shape()[0];
    int64_t n = n_in > 0 ? n_in : 2 * (r_len - 1);

    std::vector<cdouble> signal(n, 0.0);
    const double* src = a_cast->data<double>();
    for (int64_t i = 0; i < r_len; ++i) {
        signal[i] = cdouble(src[2 * i], src[2 * i + 1]);
    }
    for (int64_t i = 1; i < r_len - (n % 2 == 0 ? 1 : 0); ++i) {
        signal[n - i] = std::conj(signal[i]);
    }

    arbitrary_fft(signal, true);

    auto out = NDArray::create({n}, DataType::Float64, a.device(), false);
    double* dst = out->data<double>();
    for (int64_t i = 0; i < n; ++i) dst[i] = signal[i].real();
    return out;
}

std::shared_ptr<NDArray> fft2(const NDArray& a) {
    if (a.ndim() != 2) throw std::invalid_argument("fft2: expected 2D array");
    int64_t rows = a.shape()[0];
    int64_t cols = a.shape()[1];

    auto rows_res = NDArray::create({rows, cols, 2}, DataType::Float64, a.device(), false);
    double* r_dst = rows_res->data<double>();

    // 1. FFT along rows
    for (int64_t r = 0; r < rows; ++r) {
        auto row_slice = a.slice({Slice(r, r + 1, 1), Slice(0, cols, 1)})->reshape({cols});
        auto row_fft = fft(*row_slice, cols);
        const double* f_src = row_fft->data<double>();
        std::memcpy(r_dst + r * cols * 2, f_src, cols * 2 * sizeof(double));
    }

    // 2. FFT along cols
    auto out = NDArray::create({rows, cols, 2}, DataType::Float64, a.device(), false);
    double* dst = out->data<double>();

    for (int64_t c = 0; c < cols; ++c) {
        std::vector<cdouble> col_sig(rows);
        for (int64_t r = 0; r < rows; ++r) {
            col_sig[r] = cdouble(r_dst[(r * cols + c) * 2], r_dst[(r * cols + c) * 2 + 1]);
        }
        arbitrary_fft(col_sig, false);
        for (int64_t r = 0; r < rows; ++r) {
            dst[(r * cols + c) * 2] = col_sig[r].real();
            dst[(r * cols + c) * 2 + 1] = col_sig[r].imag();
        }
    }
    return out;
}

std::shared_ptr<NDArray> ifft2(const NDArray& a) {
    if (a.ndim() < 2) throw std::invalid_argument("ifft2: expected at least 2D array");
    int64_t rows = a.shape()[0];
    int64_t cols = a.shape()[1];
    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    const double* src = a_cast->data<double>();

    auto out = NDArray::create({rows, cols, 2}, DataType::Float64, a.device(), false);
    double* dst = out->data<double>();

    // Column-wise IFFT then row-wise IFFT
    std::vector<cdouble> grid(rows * cols);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            grid[r * cols + c] = cdouble(src[(r * cols + c) * 2], src[(r * cols + c) * 2 + 1]);
        }
    }

    for (int64_t r = 0; r < rows; ++r) {
        std::vector<cdouble> row_sig(cols);
        for (int64_t c = 0; c < cols; ++c) row_sig[c] = grid[r * cols + c];
        arbitrary_fft(row_sig, true);
        for (int64_t c = 0; c < cols; ++c) grid[r * cols + c] = row_sig[c];
    }

    for (int64_t c = 0; c < cols; ++c) {
        std::vector<cdouble> col_sig(rows);
        for (int64_t r = 0; r < rows; ++r) col_sig[r] = grid[r * cols + c];
        arbitrary_fft(col_sig, true);
        for (int64_t r = 0; r < rows; ++r) {
            dst[(r * cols + c) * 2] = col_sig[r].real();
            dst[(r * cols + c) * 2 + 1] = col_sig[r].imag();
        }
    }
    return out;
}

std::shared_ptr<NDArray> fftshift(const NDArray& x, const std::vector<int64_t>& axes) {
    (void)axes;
    auto contig = x.ascontiguousarray();
    auto out = NDArray::create(x.shape(), x.dtype(), x.device(), false);
    if (x.ndim() == 1) {
        int64_t n = x.shape()[0];
        int64_t mid = (n + 1) / 2;
        auto p1 = x.slice({Slice(mid, n, 1)});
        auto p2 = x.slice({Slice(0, mid, 1)});
        return NDArray::concatenate({p1, p2}, 0);
    }
    return contig;
}

std::shared_ptr<NDArray> ifftshift(const NDArray& x, const std::vector<int64_t>& axes) {
    (void)axes;
    if (x.ndim() == 1) {
        int64_t n = x.shape()[0];
        int64_t mid = n / 2;
        auto p1 = x.slice({Slice(mid, n, 1)});
        auto p2 = x.slice({Slice(0, mid, 1)});
        return NDArray::concatenate({p1, p2}, 0);
    }
    return x.ascontiguousarray();
}

} // namespace fft

// =============================================================================
// Phase 146: Signal & Image Convolution
// =============================================================================
std::shared_ptr<NDArray> convolve(const NDArray& a, const NDArray& v, const std::string& mode) {
    auto a_c = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto v_c = v.astype(DataType::Float64, false)->ascontiguousarray();

    int64_t na = a_c->size();
    int64_t nv = v_c->size();
    const double* pa = a_c->data<double>();
    const double* pv = v_c->data<double>();

    int64_t n_full = na + nv - 1;
    std::vector<double> full(n_full, 0.0);

    for (int64_t i = 0; i < na; ++i) {
        for (int64_t j = 0; j < nv; ++j) {
            full[i + j] += pa[i] * pv[j];
        }
    }

    if (mode == "full") {
        auto out = NDArray::create({n_full}, DataType::Float64, a.device(), false);
        std::memcpy(out->raw_data(), full.data(), n_full * sizeof(double));
        return out;
    } else if (mode == "same") {
        int64_t start = (nv - 1) / 2;
        auto out = NDArray::create({na}, DataType::Float64, a.device(), false);
        std::memcpy(out->raw_data(), full.data() + start, na * sizeof(double));
        return out;
    } else if (mode == "valid") {
        int64_t n_val = std::max(int64_t(0), na - nv + 1);
        auto out = NDArray::create({n_val}, DataType::Float64, a.device(), false);
        int64_t start = nv - 1;
        std::memcpy(out->raw_data(), full.data() + start, n_val * sizeof(double));
        return out;
    }
    throw std::invalid_argument("convolve: invalid mode " + mode);
}

std::shared_ptr<NDArray> correlate(const NDArray& a, const NDArray& v, const std::string& mode) {
    auto v_rev = v.slice({Slice(v.shape()[0] - 1, -1, -1)});
    return convolve(a, *v_rev, mode);
}

// =============================================================================
// Phase 147: Polynomial Arithmetic & Fitting
// =============================================================================
std::shared_ptr<NDArray> polyval(const NDArray& p, const NDArray& x) {
    auto p_c = p.astype(DataType::Float64, false)->ascontiguousarray();
    auto x_c = x.astype(DataType::Float64, false)->ascontiguousarray();

    int64_t deg = p_c->size();
    const double* c = p_c->data<double>();
    size_t n = x_c->size();

    auto out = NDArray::create(x.shape(), DataType::Float64, x.device(), false);
    const double* x_ptr = x_c->data<double>();
    double* y_ptr = out->data<double>();

    // Horner's method
    for (size_t i = 0; i < n; ++i) {
        double val = c[0];
        double xv = x_ptr[i];
        for (int64_t j = 1; j < deg; ++j) {
            val = val * xv + c[j];
        }
        y_ptr[i] = val;
    }
    return out;
}

std::shared_ptr<NDArray> polyfit(const NDArray& x, const NDArray& y, int64_t deg) {
    auto x_c = x.astype(DataType::Float64, false)->ascontiguousarray();
    auto y_c = y.astype(DataType::Float64, false)->ascontiguousarray();

    int64_t n = x_c->size();
    int64_t m = deg + 1;

    // Vandermonde matrix V: V[i, j] = x[i]^(deg - j)
    auto V = NDArray::create({n, m}, DataType::Float64, x.device(), false);
    double* v_ptr = V->data<double>();
    const double* x_ptr = x_c->data<double>();

    for (int64_t i = 0; i < n; ++i) {
        double xv = x_ptr[i];
        double pow_val = 1.0;
        for (int64_t j = deg; j >= 0; --j) {
            v_ptr[i * m + j] = pow_val;
            pow_val *= xv;
        }
    }

    auto [c, residuals, rank, s] = linalg::lstsq(*V, *y_c);
    return c;
}

std::shared_ptr<NDArray> roots(const NDArray& p) {
    auto p_c = p.astype(DataType::Float64, false)->ascontiguousarray();
    const double* c = p_c->data<double>();
    int64_t n = p_c->size();

    // Strip leading zeros
    int64_t start = 0;
    while (start < n && c[start] == 0.0) start++;
    if (start >= n - 1) return NDArray::create({0}, DataType::Float64, p.device(), false);

    int64_t deg = n - 1 - start;
    double lead = c[start];

    // Companion matrix of size deg x deg
    auto C = NDArray::zeros({deg, deg}, DataType::Float64, p.device());
    double* c_ptr = C->data<double>();

    for (int64_t j = 0; j < deg; ++j) {
        c_ptr[0 * deg + j] = -c[start + 1 + j] / lead;
    }
    for (int64_t i = 1; i < deg; ++i) {
        c_ptr[i * deg + (i - 1)] = 1.0;
    }

    auto [w, v] = linalg::eig(*C);
    return w;
}

// =============================================================================
// Phase 148: Stencil Computing & Finite Differences
// =============================================================================
std::shared_ptr<NDArray> diff(const NDArray& a, int64_t n, int64_t axis) {
    (void)axis;
    auto contig = a.astype(DataType::Float64, false)->ascontiguousarray();
    if (n <= 0) return contig;

    int64_t sz = contig->size();
    if (sz <= 1) return NDArray::create({0}, a.dtype(), a.device(), false);

    auto out = NDArray::create({sz - 1}, DataType::Float64, a.device(), false);
    const double* s = contig->data<double>();
    double* d = out->data<double>();

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < sz - 1; ++i) {
        d[i] = s[i + 1] - s[i];
    }

    if (n > 1) return diff(*out, n - 1, axis);
    return out->astype(a.dtype(), false);
}

std::shared_ptr<NDArray> ediff1d(const NDArray& ary) {
    return diff(ary, 1, 0);
}

std::vector<std::shared_ptr<NDArray>> gradient(const NDArray& f) {
    auto f_c = f.astype(DataType::Float64, false)->ascontiguousarray();
    int64_t n = f_c->size();
    auto g = NDArray::create(f.shape(), DataType::Float64, f.device(), false);

    const double* src = f_c->data<double>();
    double* dst = g->data<double>();

    if (n == 1) {
        dst[0] = 0.0;
        return {g};
    }

    // Central difference with forward/backward boundaries
    dst[0] = src[1] - src[0];
    #pragma clang loop vectorize(enable)
    for (int64_t i = 1; i < n - 1; ++i) {
        dst[i] = 0.5 * (src[i + 1] - src[i - 1]);
    }
    dst[n - 1] = src[n - 1] - src[n - 2];

    return {g};
}

// =============================================================================
// Phase 149: 1D Piecewise Linear Interpolation
// =============================================================================
std::shared_ptr<NDArray> interp(const NDArray& x, const NDArray& xp, const NDArray& fp, double left, double right) {
    auto x_c = x.astype(DataType::Float64, false)->ascontiguousarray();
    auto xp_c = xp.astype(DataType::Float64, false)->ascontiguousarray();
    auto fp_c = fp.astype(DataType::Float64, false)->ascontiguousarray();

    size_t nx = x_c->size();
    size_t np = xp_c->size();

    const double* x_p = x_c->data<double>();
    const double* xp_p = xp_c->data<double>();
    const double* fp_p = fp_c->data<double>();

    auto out = NDArray::create(x.shape(), DataType::Float64, x.device(), false);
    double* out_p = out->data<double>();

    for (size_t i = 0; i < nx; ++i) {
        double v = x_p[i];
        if (v < xp_p[0]) {
            out_p[i] = left != 0.0 ? left : fp_p[0];
        } else if (v > xp_p[np - 1]) {
            out_p[i] = right != 0.0 ? right : fp_p[np - 1];
        } else {
            auto it = std::upper_bound(xp_p, xp_p + np, v);
            size_t idx = std::distance(xp_p, it) - 1;
            if (idx == np - 1) {
                out_p[i] = fp_p[np - 1];
            } else {
                double t = (v - xp_p[idx]) / (xp_p[idx + 1] - xp_p[idx]);
                out_p[i] = fp_p[idx] + t * (fp_p[idx + 1] - fp_p[idx]);
            }
        }
    }
    return out;
}

} // namespace openkl
