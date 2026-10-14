#include "openkl/extensions/timeseries_engine.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace openkl {
namespace ts {

static std::vector<double> extract_doubles(const Column& col) {
    size_t n = col.size();
    std::vector<double> v(n);
    if (col.type() == DataType::Float32) {
        const float* p = col.data<float>();
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<double>(p[i]);
    } else if (col.type() == DataType::Float64) {
        const double* p = col.data<double>();
        for (size_t i = 0; i < n; ++i) v[i] = p[i];
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<double>(p[i]);
    } else if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<double>(p[i]);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Holt-Winters Additive Triple Exponential Smoothing
// -----------------------------------------------------------------------------

HoltWintersModel::HoltWintersModel(double alpha, double beta, double gamma, size_t season_len)
    : alpha_(alpha), beta_(beta), gamma_(gamma), season_len_(std::max<size_t>(2, season_len)) {}

void HoltWintersModel::fit(const Column& series) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    if (n < season_len_ * 2) {
        throw std::invalid_argument("Series length must be at least 2 seasonal periods");
    }

    // Initialize level and trend
    double sum1 = 0.0;
    for (size_t i = 0; i < season_len_; ++i) sum1 += data[i];
    double level = sum1 / season_len_;

    double sum2 = 0.0;
    for (size_t i = season_len_; i < 2 * season_len_; ++i) sum2 += data[i];
    double level2 = sum2 / season_len_;
    double trend = (level2 - level) / season_len_;

    // Initialize seasonal indices
    seasonal_components_.resize(season_len_);
    for (size_t i = 0; i < season_len_; ++i) {
        seasonal_components_[i] = data[i] - level;
    }

    // Forward smoothing loop
    std::vector<double> seasons = seasonal_components_;
    for (size_t i = season_len_; i < n; ++i) {
        size_t s_idx = i % season_len_;
        double val = data[i];
        double prev_level = level;
        double prev_trend = trend;

        level = alpha_ * (val - seasons[s_idx]) + (1.0 - alpha_) * (prev_level + prev_trend);
        trend = beta_ * (level - prev_level) + (1.0 - beta_) * prev_trend;
        seasons[s_idx] = gamma_ * (val - level) + (1.0 - gamma_) * seasons[s_idx];
    }

    last_level_ = level;
    last_trend_ = trend;
    seasonal_components_ = seasons;
}

std::vector<double> HoltWintersModel::forecast(size_t horizon) const {
    std::vector<double> preds(horizon);
    for (size_t h = 1; h <= horizon; ++h) {
        size_t s_idx = (h - 1) % season_len_;
        preds[h - 1] = last_level_ + static_cast<double>(h) * last_trend_ + seasonal_components_[s_idx];
    }
    return preds;
}

// -----------------------------------------------------------------------------
// Auto-Regressive Integrated Moving Average (ARIMA(p, d, q))
// -----------------------------------------------------------------------------

ARIMAModel::ARIMAModel(int p, int d, int q)
    : p_(std::max(0, p)), d_(std::max(0, d)), q_(std::max(0, q)) {}

void ARIMAModel::fit(const Column& series) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    if (n <= static_cast<size_t>(p_ + d_ + 1)) {
        throw std::invalid_argument("Series too short for requested ARIMA orders");
    }

    original_tail_.assign(data.end() - d_, data.end());

    // Apply d-th differencing
    std::vector<double> diff = data;
    for (int step = 0; step < d_; ++step) {
        std::vector<double> next_diff(diff.size() - 1);
        for (size_t i = 1; i < diff.size(); ++i) {
            next_diff[i - 1] = diff[i] - diff[i - 1];
        }
        diff = std::move(next_diff);
    }
    diff_values_ = diff;

    // Calculate mean of differenced series
    double s = 0.0;
    for (double x : diff) s += x;
    mean_ = s / diff.size();

    // Estimate AR coefficients using autocorrelation (Yule-Walker for p <= 2)
    ar_coeffs_.assign(p_, 0.0);
    if (p_ > 0 && diff.size() > 2) {
        // Compute autocovariances r0, r1, r2
        double r0 = 0.0;
        for (double x : diff) {
            double c = x - mean_;
            r0 += c * c;
        }
        r0 /= diff.size();

        if (r0 > 1e-9) {
            double r1 = 0.0;
            for (size_t i = 1; i < diff.size(); ++i) {
                r1 += (diff[i] - mean_) * (diff[i - 1] - mean_);
            }
            r1 /= (diff.size() - 1);

            if (p_ == 1) {
                ar_coeffs_[0] = std::max(-0.99, std::min(0.99, r1 / r0));
            } else if (p_ >= 2) {
                double r2 = 0.0;
                for (size_t i = 2; i < diff.size(); ++i) {
                    r2 += (diff[i] - mean_) * (diff[i - 2] - mean_);
                }
                r2 /= (diff.size() - 2);

                double denom = (r0 * r0 - r1 * r1);
                if (std::abs(denom) > 1e-9) {
                    ar_coeffs_[0] = (r1 * r0 - r1 * r2) / denom;
                    ar_coeffs_[1] = (r0 * r2 - r1 * r1) / denom;
                } else {
                    ar_coeffs_[0] = r1 / r0;
                }
            }
        }
    }
}

std::vector<double> ARIMAModel::forecast(size_t horizon) const {
    std::vector<double> diff_preds(horizon);
    std::vector<double> history = diff_values_;

    for (size_t h = 0; h < horizon; ++h) {
        double pred = mean_;
        for (size_t i = 0; i < ar_coeffs_.size(); ++i) {
            if (history.size() > i) {
                pred += ar_coeffs_[i] * (history[history.size() - 1 - i] - mean_);
            }
        }
        diff_preds[h] = pred;
        history.push_back(pred);
    }

    if (d_ == 0) {
        return diff_preds;
    }

    // Invert differencing
    std::vector<double> res(horizon);
    double last_val = original_tail_.back();
    for (size_t h = 0; h < horizon; ++h) {
        last_val += diff_preds[h];
        res[h] = last_val;
    }
    return res;
}

// -----------------------------------------------------------------------------
// Time-Series Anomaly Detection
// -----------------------------------------------------------------------------

std::shared_ptr<Column> AnomalyDetector::rolling_zscore(const Column& series, size_t window, double threshold) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    std::vector<uint8_t> anomalies(n, 0);

    if (window < 2) window = 2;

    for (size_t i = window; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = i - window; j < i; ++j) {
            sum += data[j];
        }
        double mean = sum / window;

        double sum_sq = 0.0;
        for (size_t j = i - window; j < i; ++j) {
            double diff = data[j] - mean;
            sum_sq += diff * diff;
        }
        double std = std::sqrt(sum_sq / (window - 1));
        if (std > 1e-9) {
            double z = std::abs(data[i] - mean) / std;
            if (z > threshold) {
                anomalies[i] = 1;
            }
        } else if (std::abs(data[i] - mean) > 1e-6) {
            anomalies[i] = 1; // infinite z-score on constant baseline
        }
    }
    return Column::from_vector<uint8_t>(anomalies, DeviceType::CPU, series.name() + "_anomaly");
}

std::shared_ptr<Column> AnomalyDetector::iqr_anomaly(const Column& series, double multiplier) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    std::vector<uint8_t> anomalies(n, 0);

    if (n < 4) {
        return Column::from_vector<uint8_t>(anomalies, DeviceType::CPU, series.name() + "_anomaly");
    }

    auto sorted = data;
    std::sort(sorted.begin(), sorted.end());

    double q1 = sorted[n / 4];
    double q3 = sorted[(3 * n) / 4];
    double iqr = q3 - q1;
    double lower = q1 - multiplier * iqr;
    double upper = q3 + multiplier * iqr;

    for (size_t i = 0; i < n; ++i) {
        if (data[i] < lower || data[i] > upper) {
            anomalies[i] = 1;
        }
    }
    return Column::from_vector<uint8_t>(anomalies, DeviceType::CPU, series.name() + "_anomaly");
}

// -----------------------------------------------------------------------------
// Fast Fourier Transform (FFT) Seasonality & Periodicity Engine
// -----------------------------------------------------------------------------

size_t FFTDecomposition::detect_dominant_period(const Column& series, size_t min_period, size_t max_period) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    if (n < min_period * 2) return min_period;

    // Detrend by subtracting mean
    double mean = std::accumulate(data.begin(), data.end(), 0.0) / n;
    std::vector<double> detrended(n);
    for (size_t i = 0; i < n; ++i) detrended[i] = data[i] - mean;

    // Direct discrete Fourier transform power spectrum for candidate periods
    double max_power = -1.0;
    size_t best_period = min_period;

    size_t max_p = std::min(max_period, n / 2);
    for (size_t p = min_period; p <= max_p; ++p) {
        double freq = 2.0 * M_PI / static_cast<double>(p);
        double re = 0.0, im = 0.0;
        for (size_t t = 0; t < n; ++t) {
            double angle = freq * static_cast<double>(t);
            re += detrended[t] * std::cos(angle);
            im += detrended[t] * std::sin(angle);
        }
        double power = re * re + im * im;
        if (power > max_power) {
            max_power = power;
            best_period = p;
        }
    }
    return best_period;
}

DecompositionResult FFTDecomposition::decompose(const Column& series, size_t period) {
    auto data = extract_doubles(series);
    size_t n = data.size();
    std::vector<double> trend_v(n, 0.0);
    std::vector<double> seasonal_v(n, 0.0);
    std::vector<double> residual_v(n, 0.0);

    if (period < 2) period = 2;

    // 1. Moving average trend
    size_t half_p = period / 2;
    for (size_t i = 0; i < n; ++i) {
        if (i >= half_p && i + half_p < n) {
            double sum = 0.0;
            for (size_t j = i - half_p; j <= i + half_p; ++j) {
                sum += data[j];
            }
            trend_v[i] = sum / (2 * half_p + 1);
        } else {
            trend_v[i] = data[i]; // edge fallback
        }
    }

    // 2. Seasonal component: average detrended value by phase
    std::vector<double> phase_sum(period, 0.0);
    std::vector<size_t> phase_count(period, 0);
    for (size_t i = 0; i < n; ++i) {
        size_t p = i % period;
        phase_sum[p] += (data[i] - trend_v[i]);
        phase_count[p]++;
    }

    for (size_t i = 0; i < n; ++i) {
        size_t p = i % period;
        seasonal_v[i] = phase_count[p] > 0 ? (phase_sum[p] / phase_count[p]) : 0.0;
    }

    // 3. Residual = Y - Trend - Seasonal
    for (size_t i = 0; i < n; ++i) {
        residual_v[i] = data[i] - trend_v[i] - seasonal_v[i];
    }

    DecompositionResult res;
    res.trend = Column::from_vector<double>(trend_v, DeviceType::CPU, series.name() + "_trend");
    res.seasonal = Column::from_vector<double>(seasonal_v, DeviceType::CPU, series.name() + "_seasonal");
    res.residual = Column::from_vector<double>(residual_v, DeviceType::CPU, series.name() + "_residual");
    return res;
}

} // namespace ts
} // namespace openkl
