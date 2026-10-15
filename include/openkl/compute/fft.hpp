#pragma once

#include "openkl/ndarray.hpp"
#include <memory>
#include <vector>
#include <complex>

namespace openkl {
namespace fft {

// Phase 144: 1D Fast Fourier Transform
std::shared_ptr<NDArray> fft(const NDArray& a, int64_t n = -1, int64_t axis = -1);
std::shared_ptr<NDArray> ifft(const NDArray& a, int64_t n = -1, int64_t axis = -1);
std::shared_ptr<NDArray> rfft(const NDArray& a, int64_t n = -1, int64_t axis = -1);
std::shared_ptr<NDArray> irfft(const NDArray& a, int64_t n = -1, int64_t axis = -1);

// Phase 145: 2D & N-D Fast Fourier Transform
std::shared_ptr<NDArray> fft2(const NDArray& a);
std::shared_ptr<NDArray> ifft2(const NDArray& a);
std::shared_ptr<NDArray> fftshift(const NDArray& x, const std::vector<int64_t>& axes = {});
std::shared_ptr<NDArray> ifftshift(const NDArray& x, const std::vector<int64_t>& axes = {});

} // namespace fft

// Phase 146: Signal & Image Convolution
std::shared_ptr<NDArray> convolve(const NDArray& a, const NDArray& v, const std::string& mode = "full");
std::shared_ptr<NDArray> correlate(const NDArray& a, const NDArray& v, const std::string& mode = "valid");

// Phase 147: Polynomial Arithmetic & Fitting
std::shared_ptr<NDArray> polyval(const NDArray& p, const NDArray& x);
std::shared_ptr<NDArray> polyfit(const NDArray& x, const NDArray& y, int64_t deg);
std::shared_ptr<NDArray> roots(const NDArray& p);

// Phase 148: Stencil Computing & Finite Differences
std::shared_ptr<NDArray> diff(const NDArray& a, int64_t n = 1, int64_t axis = -1);
std::shared_ptr<NDArray> ediff1d(const NDArray& ary);
std::vector<std::shared_ptr<NDArray>> gradient(const NDArray& f);

// Phase 149: 1D Piecewise Linear Interpolation
std::shared_ptr<NDArray> interp(const NDArray& x, const NDArray& xp, const NDArray& fp, double left = 0.0, double right = 0.0);

} // namespace openkl
