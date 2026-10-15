#pragma once

#include "openkl/ndarray.hpp"
#include <memory>
#include <vector>
#include <random>

namespace openkl {
namespace random {

// Seed generator
void seed(uint64_t s);

// Uniform & Normal distributions
std::shared_ptr<NDArray> uniform(double low = 0.0, double high = 1.0, const std::vector<int64_t>& size = {}, DataType dtype = DataType::Float64);
std::shared_ptr<NDArray> random(const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> randn(const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> normal(double loc = 0.0, double scale = 1.0, const std::vector<int64_t>& size = {});

// Discrete distributions
std::shared_ptr<NDArray> randint(int64_t low, int64_t high, const std::vector<int64_t>& size = {}, DataType dtype = DataType::Int64);
std::shared_ptr<NDArray> poisson(double lam = 1.0, const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> binomial(int64_t n, double p, const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> exponential(double scale = 1.0, const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> gamma(double shape, double scale = 1.0, const std::vector<int64_t>& size = {});
std::shared_ptr<NDArray> geometric(double p, const std::vector<int64_t>& size = {});

// Permutations and sampling
std::shared_ptr<NDArray> permutation(int64_t n);
std::shared_ptr<NDArray> permutation(const NDArray& x);
void shuffle(NDArray& x);
std::shared_ptr<NDArray> choice(const NDArray& a, int64_t size, bool replace = true, const std::shared_ptr<NDArray>& p = nullptr);

} // namespace random
} // namespace openkl
