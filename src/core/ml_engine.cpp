#include "openkl/ai/ml_engine.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <iostream>

namespace openkl {
namespace ml {

// Helper to extract double vector from column
static std::vector<double> extract_doubles(const Column& col) {
    size_t n = col.size();
    std::vector<double> res(n);
    if (col.type() == DataType::Float64) {
        const double* d = col.data<double>();
        std::copy(d, d + n, res.begin());
    } else if (col.type() == DataType::Float32) {
        const float* f = col.data<float>();
        for (size_t i = 0; i < n; ++i) res[i] = static_cast<double>(f[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < n; ++i) res[i] = static_cast<double>(p[i]);
    } else if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        for (size_t i = 0; i < n; ++i) res[i] = static_cast<double>(p[i]);
    } else {
        throw std::invalid_argument("Cannot convert column '" + col.name() + "' to numeric double");
    }
    return res;
}

// ==============================================================================
// StandardScaler Implementation
// ==============================================================================

void StandardScaler::fit(const Column& col) {
    auto vals = extract_doubles(col);
    if (vals.empty()) {
        throw std::invalid_argument("Cannot fit StandardScaler on empty column");
    }

    double sum = 0.0;
    for (double v : vals) sum += v;
    mean_ = sum / vals.size();

    double var_sum = 0.0;
    for (double v : vals) {
        double diff = v - mean_;
        var_sum += diff * diff;
    }
    double var = var_sum / vals.size();
    std_ = (var > 1e-12) ? std::sqrt(var) : 1.0;
    fitted_ = true;
}

std::shared_ptr<Column> StandardScaler::transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler must be fitted before transforming");
    }
    auto vals = extract_doubles(col);
    std::vector<double> out(vals.size());
    double inv_std = 1.0 / std_;

    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = (vals[i] - mean_) * inv_std;
    }
    return Column::from_vector<double>(out, DeviceType::CPU, col.name() + "_scaled");
}

std::shared_ptr<Column> StandardScaler::fit_transform(const Column& col) {
    fit(col);
    return transform(col);
}

std::shared_ptr<Column> StandardScaler::inverse_transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler must be fitted before inverse transform");
    }
    auto vals = extract_doubles(col);
    std::vector<double> out(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = vals[i] * std_ + mean_;
    }
    return Column::from_vector<double>(out, DeviceType::CPU, col.name() + "_orig");
}

// ==============================================================================
// MinMaxScaler Implementation
// ==============================================================================

void MinMaxScaler::fit(const Column& col) {
    auto vals = extract_doubles(col);
    if (vals.empty()) {
        throw std::invalid_argument("Cannot fit MinMaxScaler on empty column");
    }

    data_min_ = *std::min_element(vals.begin(), vals.end());
    data_max_ = *std::max_element(vals.begin(), vals.end());
    fitted_ = true;
}

std::shared_ptr<Column> MinMaxScaler::transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("MinMaxScaler must be fitted before transforming");
    }
    auto vals = extract_doubles(col);
    std::vector<double> out(vals.size());
    double range = data_max_ - data_min_;
    if (std::abs(range) < 1e-12) range = 1.0;

    double scale = (f_max_ - f_min_) / range;
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = (vals[i] - data_min_) * scale + f_min_;
    }
    return Column::from_vector<double>(out, DeviceType::CPU, col.name() + "_minmax");
}

std::shared_ptr<Column> MinMaxScaler::fit_transform(const Column& col) {
    fit(col);
    return transform(col);
}

std::shared_ptr<Column> MinMaxScaler::inverse_transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("MinMaxScaler must be fitted before inverse transform");
    }
    auto vals = extract_doubles(col);
    std::vector<double> out(vals.size());
    double range = data_max_ - data_min_;
    double f_range = f_max_ - f_min_;
    if (std::abs(f_range) < 1e-12) f_range = 1.0;

    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = ((vals[i] - f_min_) / f_range) * range + data_min_;
    }
    return Column::from_vector<double>(out, DeviceType::CPU, col.name() + "_orig");
}

// ==============================================================================
// OneHotEncoder Implementation
// ==============================================================================

void OneHotEncoder::fit(const Column& col) {
    categories_.clear();
    cat_to_idx_.clear();
    size_t n = col.size();

    std::vector<std::string> raw_strings;
    if (col.type() == DataType::String) {
        for (size_t i = 0; i < n; ++i) {
            raw_strings.push_back(std::string(col.get_string(i)));
        }
    } else {
        auto vals = extract_doubles(col);
        for (size_t i = 0; i < n; ++i) {
            raw_strings.push_back(std::to_string(static_cast<int64_t>(vals[i])));
        }
    }

    for (const auto& s : raw_strings) {
        if (cat_to_idx_.find(s) == cat_to_idx_.end()) {
            cat_to_idx_[s] = categories_.size();
            categories_.push_back(s);
        }
    }
    std::sort(categories_.begin(), categories_.end());
    for (size_t i = 0; i < categories_.size(); ++i) {
        cat_to_idx_[categories_[i]] = i;
    }
    fitted_ = true;
}

std::shared_ptr<Table> OneHotEncoder::transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("OneHotEncoder must be fitted before transform");
    }

    size_t n = col.size();
    std::vector<std::shared_ptr<Column>> out_cols;
    size_t num_cats = categories_.size();

    std::vector<std::vector<int32_t>> indicators(num_cats, std::vector<int32_t>(n, 0));

    for (size_t i = 0; i < n; ++i) {
        std::string cat_str;
        if (col.type() == DataType::String) {
            cat_str = std::string(col.get_string(i));
        } else {
            cat_str = std::to_string(static_cast<int64_t>(extract_doubles(col)[i]));
        }

        auto it = cat_to_idx_.find(cat_str);
        if (it != cat_to_idx_.end()) {
            indicators[it->second][i] = 1;
        }
    }

    for (size_t c = 0; c < num_cats; ++c) {
        std::string col_name = col.name() + "_" + categories_[c];
        out_cols.push_back(Column::from_vector<int32_t>(indicators[c], DeviceType::CPU, col_name));
    }

    return Table::create(out_cols);
}

std::shared_ptr<Table> OneHotEncoder::fit_transform(const Column& col) {
    fit(col);
    return transform(col);
}

// ==============================================================================
// QuantileBinner Implementation
// ==============================================================================

void QuantileBinner::fit(const Column& col) {
    auto vals = extract_doubles(col);
    if (vals.empty()) {
        throw std::invalid_argument("Cannot fit QuantileBinner on empty column");
    }
    std::sort(vals.begin(), vals.end());

    bin_edges_.clear();
    for (int b = 1; b < num_bins_; ++b) {
        double q = static_cast<double>(b) / num_bins_;
        size_t idx = static_cast<size_t>(q * (vals.size() - 1));
        bin_edges_.push_back(vals[idx]);
    }
    fitted_ = true;
}

std::shared_ptr<Column> QuantileBinner::transform(const Column& col) const {
    if (!fitted_) {
        throw std::runtime_error("QuantileBinner must be fitted before transform");
    }
    auto vals = extract_doubles(col);
    std::vector<int32_t> binned(vals.size());

    for (size_t i = 0; i < vals.size(); ++i) {
        double v = vals[i];
        int bin_idx = 0;
        while (bin_idx < static_cast<int>(bin_edges_.size()) && v > bin_edges_[bin_idx]) {
            ++bin_idx;
        }
        binned[i] = bin_idx;
    }
    return Column::from_vector<int32_t>(binned, DeviceType::CPU, col.name() + "_bin");
}

std::shared_ptr<Column> QuantileBinner::fit_transform(const Column& col) {
    fit(col);
    return transform(col);
}

// ==============================================================================
// Ridge / Linear Regression Implementation
// ==============================================================================

void RidgeRegression::fit(const Table& X, const Column& y) {
    size_t n = X.num_rows();
    size_t d = X.num_columns();
    if (n == 0 || d == 0) {
        throw std::invalid_argument("Table X must not be empty");
    }
    if (y.size() != n) {
        throw std::invalid_argument("Row count of y must match X");
    }

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }
    auto y_vals = extract_doubles(y);

    weights_.assign(d, 0.0);
    bias_ = 0.0;

    // Gradient descent optimization with L2 regularization
    double inv_n = 1.0 / n;
    for (int iter = 0; iter < max_iter_; ++iter) {
        std::vector<double> grad_w(d, 0.0);
        double grad_b = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double pred = bias_;
            for (size_t j = 0; j < d; ++j) {
                pred += weights_[j] * x_cols[j][i];
            }
            double err = pred - y_vals[i];

            for (size_t j = 0; j < d; ++j) {
                grad_w[j] += err * x_cols[j][i];
            }
            grad_b += err;
        }

        for (size_t j = 0; j < d; ++j) {
            weights_[j] -= lr_ * (grad_w[j] * inv_n + alpha_ * weights_[j]);
        }
        bias_ -= lr_ * (grad_b * inv_n);
    }

    fitted_ = true;
}

std::shared_ptr<Column> RidgeRegression::predict(const Table& X) const {
    if (!fitted_) {
        throw std::runtime_error("RidgeRegression must be fitted before predict");
    }
    size_t n = X.num_rows();
    size_t d = X.num_columns();
    if (d != weights_.size()) {
        throw std::invalid_argument("Feature count of X must match model weights");
    }

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }

    std::vector<double> preds(n, bias_);
    for (size_t j = 0; j < d; ++j) {
        double w = weights_[j];
        for (size_t i = 0; i < n; ++i) {
            preds[i] += w * x_cols[j][i];
        }
    }
    return Column::from_vector<double>(preds, DeviceType::CPU, "prediction");
}

double RidgeRegression::mse(const Table& X, const Column& y) const {
    auto preds = predict(X);
    auto p_vals = extract_doubles(*preds);
    auto y_vals = extract_doubles(y);
    double sum = 0.0;
    for (size_t i = 0; i < y_vals.size(); ++i) {
        double diff = p_vals[i] - y_vals[i];
        sum += diff * diff;
    }
    return sum / y_vals.size();
}

double RidgeRegression::r2_score(const Table& X, const Column& y) const {
    auto preds = predict(X);
    auto p_vals = extract_doubles(*preds);
    auto y_vals = extract_doubles(y);
    double y_mean = 0.0;
    for (double v : y_vals) y_mean += v;
    y_mean /= y_vals.size();

    double ss_tot = 0.0;
    double ss_res = 0.0;
    for (size_t i = 0; i < y_vals.size(); ++i) {
        double d_tot = y_vals[i] - y_mean;
        double d_res = y_vals[i] - p_vals[i];
        ss_tot += d_tot * d_tot;
        ss_res += d_res * d_res;
    }
    return (ss_tot > 1e-12) ? (1.0 - (ss_res / ss_tot)) : 1.0;
}

// ==============================================================================
// Logistic Regression Implementation
// ==============================================================================

static inline double sigmoid(double z) {
    if (z > 40.0) return 1.0;
    if (z < -40.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-z));
}

void LogisticRegression::fit(const Table& X, const Column& y) {
    size_t n = X.num_rows();
    size_t d = X.num_columns();
    if (n == 0 || d == 0) {
        throw std::invalid_argument("Table X must not be empty");
    }

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }
    auto y_vals = extract_doubles(y);

    weights_.assign(d, 0.0);
    bias_ = 0.0;
    double inv_n = 1.0 / n;

    for (int iter = 0; iter < max_iter_; ++iter) {
        std::vector<double> grad_w(d, 0.0);
        double grad_b = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double z = bias_;
            for (size_t j = 0; j < d; ++j) {
                z += weights_[j] * x_cols[j][i];
            }
            double prob = sigmoid(z);
            double err = prob - y_vals[i];

            for (size_t j = 0; j < d; ++j) {
                grad_w[j] += err * x_cols[j][i];
            }
            grad_b += err;
        }

        for (size_t j = 0; j < d; ++j) {
            weights_[j] -= lr_ * (grad_w[j] * inv_n + l2_reg_ * weights_[j]);
        }
        bias_ -= lr_ * (grad_b * inv_n);
    }

    fitted_ = true;
}

std::shared_ptr<Column> LogisticRegression::predict_proba(const Table& X) const {
    if (!fitted_) {
        throw std::runtime_error("LogisticRegression must be fitted before predict");
    }
    size_t n = X.num_rows();
    size_t d = X.num_columns();

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }

    std::vector<double> probs(n);
    for (size_t i = 0; i < n; ++i) {
        double z = bias_;
        for (size_t j = 0; j < d; ++j) {
            z += weights_[j] * x_cols[j][i];
        }
        probs[i] = sigmoid(z);
    }
    return Column::from_vector<double>(probs, DeviceType::CPU, "probability");
}

std::shared_ptr<Column> LogisticRegression::predict(const Table& X, double threshold) const {
    auto prob_col = predict_proba(X);
    const double* probs = prob_col->data<double>();
    size_t n = prob_col->size();
    std::vector<int32_t> labels(n);
    for (size_t i = 0; i < n; ++i) {
        labels[i] = (probs[i] >= threshold) ? 1 : 0;
    }
    return Column::from_vector<int32_t>(labels, DeviceType::CPU, "label");
}

double LogisticRegression::accuracy(const Table& X, const Column& y) const {
    auto preds = predict(X);
    const int32_t* p = preds->data<int32_t>();
    auto y_vals = extract_doubles(y);
    size_t correct = 0;
    for (size_t i = 0; i < y_vals.size(); ++i) {
        int32_t expected = (y_vals[i] >= 0.5) ? 1 : 0;
        if (p[i] == expected) ++correct;
    }
    return static_cast<double>(correct) / y_vals.size();
}

// ==============================================================================
// KMeans Implementation
// ==============================================================================

void KMeans::fit(const Table& X) {
    size_t n = X.num_rows();
    size_t d = X.num_columns();
    if (n == 0 || d == 0) {
        throw std::invalid_argument("Table X must not be empty");
    }
    if (static_cast<size_t>(k_) > n) {
        throw std::invalid_argument("k cannot be larger than number of rows");
    }

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }

    // Initialize centroids evenly spaced
    centroids_.assign(k_, std::vector<double>(d, 0.0));
    for (int c = 0; c < k_; ++c) {
        size_t sample_idx = (c * n) / k_;
        for (size_t j = 0; j < d; ++j) {
            centroids_[c][j] = x_cols[j][sample_idx];
        }
    }

    std::vector<int> assignments(n, 0);

    for (int iter = 0; iter < max_iter_; ++iter) {
        // 1. Assignment step
        inertia_ = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double best_dist = std::numeric_limits<double>::max();
            int best_c = 0;

            for (int c = 0; c < k_; ++c) {
                double dist_sq = 0.0;
                for (size_t j = 0; j < d; ++j) {
                    double diff = x_cols[j][i] - centroids_[c][j];
                    dist_sq += diff * diff;
                }
                if (dist_sq < best_dist) {
                    best_dist = dist_sq;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
            inertia_ += best_dist;
        }

        // 2. Centroid update step
        std::vector<std::vector<double>> new_centroids(k_, std::vector<double>(d, 0.0));
        std::vector<size_t> cluster_counts(k_, 0);

        for (size_t i = 0; i < n; ++i) {
            int c = assignments[i];
            cluster_counts[c]++;
            for (size_t j = 0; j < d; ++j) {
                new_centroids[c][j] += x_cols[j][i];
            }
        }

        double max_shift = 0.0;
        for (int c = 0; c < k_; ++c) {
            if (cluster_counts[c] > 0) {
                double inv_count = 1.0 / cluster_counts[c];
                for (size_t j = 0; j < d; ++j) {
                    new_centroids[c][j] *= inv_count;
                    double shift = std::abs(new_centroids[c][j] - centroids_[c][j]);
                    if (shift > max_shift) max_shift = shift;
                }
                centroids_[c] = new_centroids[c];
            }
        }

        if (max_shift < tol_) {
            break;
        }
    }

    fitted_ = true;
}

std::shared_ptr<Column> KMeans::predict(const Table& X) const {
    if (!fitted_) {
        throw std::runtime_error("KMeans must be fitted before predict");
    }
    size_t n = X.num_rows();
    size_t d = X.num_columns();

    std::vector<std::vector<double>> x_cols(d);
    for (size_t j = 0; j < d; ++j) {
        x_cols[j] = extract_doubles(*X.get_column(j));
    }

    std::vector<int32_t> labels(n, 0);
    for (size_t i = 0; i < n; ++i) {
        double best_dist = std::numeric_limits<double>::max();
        int best_c = 0;

        for (int c = 0; c < k_; ++c) {
            double dist_sq = 0.0;
            for (size_t j = 0; j < d; ++j) {
                double diff = x_cols[j][i] - centroids_[c][j];
                dist_sq += diff * diff;
            }
            if (dist_sq < best_dist) {
                best_dist = dist_sq;
                best_c = c;
            }
        }
        labels[i] = best_c;
    }

    return Column::from_vector<int32_t>(labels, DeviceType::CPU, "cluster");
}

std::shared_ptr<Column> KMeans::fit_predict(const Table& X) {
    fit(X);
    return predict(X);
}

} // namespace ml
} // namespace openkl
