#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <complex>

namespace openkl {
namespace ts {

// Holt-Winters Additive Triple Exponential Smoothing
class HoltWintersModel {
public:
    HoltWintersModel(double alpha = 0.2, double beta = 0.1, double gamma = 0.3, size_t season_len = 4);
    ~HoltWintersModel() = default;

    void fit(const Column& series);
    std::vector<double> forecast(size_t horizon) const;

    double alpha() const { return alpha_; }
    double beta() const { return beta_; }
    double gamma() const { return gamma_; }
    size_t season_len() const { return season_len_; }

private:
    double alpha_{0.2};
    double beta_{0.1};
    double gamma_{0.3};
    size_t season_len_{4};
    double last_level_{0.0};
    double last_trend_{0.0};
    std::vector<double> seasonal_components_;
};

// Auto-Regressive Integrated Moving Average (ARIMA(p, d, q))
class ARIMAModel {
public:
    ARIMAModel(int p = 1, int d = 0, int q = 0);
    ~ARIMAModel() = default;

    void fit(const Column& series);
    std::vector<double> forecast(size_t horizon) const;

    int p() const { return p_; }
    int d() const { return d_; }
    int q() const { return q_; }
    const std::vector<double>& ar_coefficients() const { return ar_coeffs_; }

private:
    int p_{1};
    int d_{0};
    int q_{0};
    std::vector<double> original_tail_;
    std::vector<double> diff_values_;
    std::vector<double> ar_coeffs_;
    double mean_{0.0};
};

// Time-Series Anomaly Detection (Rolling Z-Score & IQR)
class AnomalyDetector {
public:
    // Compute rolling Z-score anomaly mask (1 = anomaly, 0 = normal)
    static std::shared_ptr<Column> rolling_zscore(const Column& series, size_t window = 5, double threshold = 2.5);

    // Compute Interquartile Range (IQR) anomaly mask
    static std::shared_ptr<Column> iqr_anomaly(const Column& series, double multiplier = 1.5);
};

// Fast Fourier Transform (FFT) Seasonality & Periodicity Engine
struct DecompositionResult {
    std::shared_ptr<Column> trend;
    std::shared_ptr<Column> seasonal;
    std::shared_ptr<Column> residual;
};

class FFTDecomposition {
public:
    // Detect the most dominant frequency/period in the signal using FFT
    static size_t detect_dominant_period(const Column& series, size_t min_period = 2, size_t max_period = 64);

    // Classical additive decomposition: Y = Trend + Seasonal + Residual
    static DecompositionResult decompose(const Column& series, size_t period);
};

} // namespace ts
} // namespace openkl
