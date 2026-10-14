#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cmath>

namespace openkl {
namespace ml {

// ==============================================================================
// Feature Preprocessing
// ==============================================================================

class StandardScaler {
public:
    StandardScaler() = default;
    ~StandardScaler() = default;

    void fit(const Column& col);
    std::shared_ptr<Column> transform(const Column& col) const;
    std::shared_ptr<Column> fit_transform(const Column& col);
    std::shared_ptr<Column> inverse_transform(const Column& col) const;

    double mean() const { return mean_; }
    double std() const { return std_; }

private:
    double mean_{0.0};
    double std_{1.0};
    bool fitted_{false};
};

class MinMaxScaler {
public:
    MinMaxScaler(double feature_min = 0.0, double feature_max = 1.0)
        : f_min_(feature_min), f_max_(feature_max) {}
    ~MinMaxScaler() = default;

    void fit(const Column& col);
    std::shared_ptr<Column> transform(const Column& col) const;
    std::shared_ptr<Column> fit_transform(const Column& col);
    std::shared_ptr<Column> inverse_transform(const Column& col) const;

    double data_min() const { return data_min_; }
    double data_max() const { return data_max_; }

private:
    double f_min_{0.0};
    double f_max_{1.0};
    double data_min_{0.0};
    double data_max_{1.0};
    bool fitted_{false};
};

class OneHotEncoder {
public:
    OneHotEncoder() = default;
    ~OneHotEncoder() = default;

    void fit(const Column& col);
    std::shared_ptr<Table> transform(const Column& col) const;
    std::shared_ptr<Table> fit_transform(const Column& col);

    const std::vector<std::string>& categories() const { return categories_; }

private:
    std::vector<std::string> categories_;
    std::unordered_map<std::string, size_t> cat_to_idx_;
    bool fitted_{false};
};

class QuantileBinner {
public:
    explicit QuantileBinner(int num_bins = 5) : num_bins_(num_bins) {}
    ~QuantileBinner() = default;

    void fit(const Column& col);
    std::shared_ptr<Column> transform(const Column& col) const;
    std::shared_ptr<Column> fit_transform(const Column& col);

    const std::vector<double>& bin_edges() const { return bin_edges_; }

private:
    int num_bins_{5};
    std::vector<double> bin_edges_;
    bool fitted_{false};
};

// ==============================================================================
// Machine Learning Estimators
// ==============================================================================

class RidgeRegression {
public:
    explicit RidgeRegression(double alpha = 1.0, int max_iter = 1000, double lr = 0.01)
        : alpha_(alpha), max_iter_(max_iter), lr_(lr) {}
    ~RidgeRegression() = default;

    void fit(const Table& X, const Column& y);
    std::shared_ptr<Column> predict(const Table& X) const;

    double r2_score(const Table& X, const Column& y) const;
    double mse(const Table& X, const Column& y) const;

    const std::vector<double>& weights() const { return weights_; }
    double bias() const { return bias_; }

private:
    double alpha_{1.0};
    int max_iter_{1000};
    double lr_{0.01};
    std::vector<double> weights_;
    double bias_{0.0};
    bool fitted_{false};
};

class LogisticRegression {
public:
    explicit LogisticRegression(double lr = 0.1, int max_iter = 500, double l2_reg = 0.01)
        : lr_(lr), max_iter_(max_iter), l2_reg_(l2_reg) {}
    ~LogisticRegression() = default;

    void fit(const Table& X, const Column& y);
    std::shared_ptr<Column> predict_proba(const Table& X) const;
    std::shared_ptr<Column> predict(const Table& X, double threshold = 0.5) const;

    double accuracy(const Table& X, const Column& y) const;

    const std::vector<double>& weights() const { return weights_; }
    double bias() const { return bias_; }

private:
    double lr_{0.1};
    int max_iter_{500};
    double l2_reg_{0.01};
    std::vector<double> weights_;
    double bias_{0.0};
    bool fitted_{false};
};

class KMeans {
public:
    explicit KMeans(int k = 3, int max_iter = 100, double tol = 1e-4)
        : k_(k), max_iter_(max_iter), tol_(tol) {}
    ~KMeans() = default;

    void fit(const Table& X);
    std::shared_ptr<Column> predict(const Table& X) const;
    std::shared_ptr<Column> fit_predict(const Table& X);

    double inertia() const { return inertia_; }
    const std::vector<std::vector<double>>& cluster_centers() const { return centroids_; }

private:
    int k_{3};
    int max_iter_{100};
    double tol_{1e-4};
    double inertia_{0.0};
    std::vector<std::vector<double>> centroids_;
    bool fitted_{false};
};

} // namespace ml
} // namespace openkl
