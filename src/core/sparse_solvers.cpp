#include "openkl/sparse/solvers.hpp"
#include "openkl/sparse/spmm.hpp"
#include <cmath>
#include <vector>
#include <stdexcept>
#include <iostream>

namespace openkl {
namespace sparse {

// Helper: Dot product of two vectors
static double dot_product(const NDArray& u, const NDArray& v) {
    int64_t n = u.size();
    if (u.dtype() == DataType::Float32) {
        const float* u_ptr = u.data<float>();
        const float* v_ptr = v.data<float>();
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(u_ptr[i]) * v_ptr[i];
        return sum;
    } else {
        const double* u_ptr = u.data<double>();
        const double* v_ptr = v.data<double>();
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) sum += u_ptr[i] * v_ptr[i];
        return sum;
    }
}

// Helper: Euclidean L2 norm of vector
static double l2_norm(const NDArray& u) {
    return std::sqrt(dot_product(u, u));
}

// Helper: Extract diagonal inverse of CSRMatrix for Jacobi preconditioning
static std::vector<double> extract_jacobi_inv(const CSRMatrix& A) {
    int64_t n = A.rows();
    std::vector<double> minv(n, 1.0);
    const int64_t* ind = A.indptr()->data<int64_t>();
    const int64_t* idx = A.indices()->data<int64_t>();

    if (A.dtype() == DataType::Float32) {
        const float* vals = A.values()->data<float>();
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                if (idx[k] == i) {
                    float d = vals[k];
                    if (std::abs(d) > 1e-12f) minv[i] = 1.0 / static_cast<double>(d);
                    break;
                }
            }
        }
    } else {
        const double* vals = A.values()->data<double>();
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                if (idx[k] == i) {
                    double d = vals[k];
                    if (std::abs(d) > 1e-12) minv[i] = 1.0 / d;
                    break;
                }
            }
        }
    }
    return minv;
}

// ============================================================================
// Phase 239: Conjugate Gradient Solver
// ============================================================================

SolverResult conjugate_gradient(const CSRMatrix& A,
                                const NDArray& b,
                                const NDArray* x0,
                                double tol,
                                int64_t maxiter,
                                const std::string& precond) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("Conjugate gradient requires a square matrix");
    }
    int64_t n = A.rows();
    if (static_cast<int64_t>(b.size()) != n) {
        throw std::invalid_argument("Dimension mismatch: A.rows() != b.size()");
    }

    DataType dt = A.dtype();
    auto x = NDArray::zeros({n}, dt, DeviceType::CPU);
    if (x0) {
        std::memcpy(x->raw_data(), x0->raw_data(), n * data_type_size(dt));
    }

    // r = b - A * x
    auto Ax = spmv(A, *x);
    auto r = NDArray::zeros({n}, dt, DeviceType::CPU);
    if (dt == DataType::Float32) {
        const float* b_p = b.data<float>();
        const float* ax_p = Ax->data<float>();
        float* r_p = r->data<float>();
        for (int64_t i = 0; i < n; ++i) r_p[i] = b_p[i] - ax_p[i];
    } else {
        const double* b_p = b.data<double>();
        const double* ax_p = Ax->data<double>();
        double* r_p = r->data<double>();
        for (int64_t i = 0; i < n; ++i) r_p[i] = b_p[i] - ax_p[i];
    }

    double res_norm = l2_norm(*r);
    if (res_norm <= tol) {
        return SolverResult{x, 0, res_norm, true};
    }

    bool use_jacobi = (precond == "jacobi");
    std::vector<double> minv;
    if (use_jacobi) {
        minv = extract_jacobi_inv(A);
    }

    // z = M^(-1) * r
    auto z = NDArray::zeros({n}, dt, DeviceType::CPU);
    if (dt == DataType::Float32) {
        const float* r_p = r->data<float>();
        float* z_p = z->data<float>();
        for (int64_t i = 0; i < n; ++i) {
            z_p[i] = use_jacobi ? static_cast<float>(minv[i] * r_p[i]) : r_p[i];
        }
    } else {
        const double* r_p = r->data<double>();
        double* z_p = z->data<double>();
        for (int64_t i = 0; i < n; ++i) {
            z_p[i] = use_jacobi ? (minv[i] * r_p[i]) : r_p[i];
        }
    }

    // p = z
    auto p = NDArray::zeros({n}, dt, DeviceType::CPU);
    std::memcpy(p->raw_data(), z->raw_data(), n * data_type_size(dt));

    double rho = dot_product(*r, *z);

    for (int64_t iter = 0; iter < maxiter; ++iter) {
        auto q = spmv(A, *p);
        double pq = dot_product(*p, *q);
        if (std::abs(pq) < 1e-20) break;

        double alpha = rho / pq;

        if (dt == DataType::Float32) {
            float* x_p = x->data<float>();
            float* r_p = r->data<float>();
            const float* p_p = p->data<float>();
            const float* q_p = q->data<float>();
            float a = static_cast<float>(alpha);
            for (int64_t i = 0; i < n; ++i) {
                x_p[i] += a * p_p[i];
                r_p[i] -= a * q_p[i];
            }
        } else {
            double* x_p = x->data<double>();
            double* r_p = r->data<double>();
            const double* p_p = p->data<double>();
            const double* q_p = q->data<double>();
            for (int64_t i = 0; i < n; ++i) {
                x_p[i] += alpha * p_p[i];
                r_p[i] -= alpha * q_p[i];
            }
        }

        res_norm = l2_norm(*r);
        if (res_norm <= tol) {
            return SolverResult{x, iter + 1, res_norm, true};
        }

        // z = M^(-1) * r
        if (dt == DataType::Float32) {
            const float* r_p = r->data<float>();
            float* z_p = z->data<float>();
            for (int64_t i = 0; i < n; ++i) {
                z_p[i] = use_jacobi ? static_cast<float>(minv[i] * r_p[i]) : r_p[i];
            }
        } else {
            const double* r_p = r->data<double>();
            double* z_p = z->data<double>();
            for (int64_t i = 0; i < n; ++i) {
                z_p[i] = use_jacobi ? (minv[i] * r_p[i]) : r_p[i];
            }
        }

        double rho_new = dot_product(*r, *z);
        double beta = rho_new / rho;
        rho = rho_new;

        if (dt == DataType::Float32) {
            float* p_p = p->data<float>();
            const float* z_p = z->data<float>();
            float b = static_cast<float>(beta);
            for (int64_t i = 0; i < n; ++i) {
                p_p[i] = z_p[i] + b * p_p[i];
            }
        } else {
            double* p_p = p->data<double>();
            const double* z_p = z->data<double>();
            for (int64_t i = 0; i < n; ++i) {
                p_p[i] = z_p[i] + beta * p_p[i];
            }
        }
    }

    return SolverResult{x, maxiter, res_norm, res_norm <= tol};
}

// ============================================================================
// Phase 239: BiCGSTAB Solver
// ============================================================================

SolverResult bicgstab(const CSRMatrix& A,
                      const NDArray& b,
                      const NDArray* x0,
                      double tol,
                      int64_t maxiter,
                      const std::string& precond) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("BiCGSTAB requires a square matrix");
    }
    int64_t n = A.rows();
    if (static_cast<int64_t>(b.size()) != n) {
        throw std::invalid_argument("Dimension mismatch: A.rows() != b.size()");
    }

    DataType dt = A.dtype();
    auto x = NDArray::zeros({n}, dt, DeviceType::CPU);
    if (x0) {
        std::memcpy(x->raw_data(), x0->raw_data(), n * data_type_size(dt));
    }

    auto Ax = spmv(A, *x);
    auto r = NDArray::zeros({n}, dt, DeviceType::CPU);
    auto r_hat = NDArray::zeros({n}, dt, DeviceType::CPU);

    if (dt == DataType::Float32) {
        const float* b_p = b.data<float>();
        const float* ax_p = Ax->data<float>();
        float* r_p = r->data<float>();
        float* rh_p = r_hat->data<float>();
        for (int64_t i = 0; i < n; ++i) {
            r_p[i] = b_p[i] - ax_p[i];
            rh_p[i] = r_p[i];
        }
    } else {
        const double* b_p = b.data<double>();
        const double* ax_p = Ax->data<double>();
        double* r_p = r->data<double>();
        double* rh_p = r_hat->data<double>();
        for (int64_t i = 0; i < n; ++i) {
            r_p[i] = b_p[i] - ax_p[i];
            rh_p[i] = r_p[i];
        }
    }

    double res_norm = l2_norm(*r);
    if (res_norm <= tol) {
        return SolverResult{x, 0, res_norm, true};
    }

    bool use_jacobi = (precond == "jacobi");
    std::vector<double> minv;
    if (use_jacobi) {
        minv = extract_jacobi_inv(A);
    }

    auto p = NDArray::zeros({n}, dt, DeviceType::CPU);
    auto v = NDArray::zeros({n}, dt, DeviceType::CPU);

    double rho_prev = 1.0;
    double alpha = 1.0;
    double omega = 1.0;

    for (int64_t iter = 0; iter < maxiter; ++iter) {
        double rho = dot_product(*r_hat, *r);
        if (std::abs(rho) < 1e-25) {
            break; // Breakdown
        }

        if (iter == 0) {
            std::memcpy(p->raw_data(), r->raw_data(), n * data_type_size(dt));
        } else {
            double beta = (rho / rho_prev) * (alpha / omega);
            if (dt == DataType::Float32) {
                float* p_p = p->data<float>();
                const float* r_p = r->data<float>();
                const float* v_p = v->data<float>();
                float b_val = static_cast<float>(beta);
                float o_val = static_cast<float>(omega);
                for (int64_t i = 0; i < n; ++i) {
                    p_p[i] = r_p[i] + b_val * (p_p[i] - o_val * v_p[i]);
                }
            } else {
                double* p_p = p->data<double>();
                const double* r_p = r->data<double>();
                const double* v_p = v->data<double>();
                for (int64_t i = 0; i < n; ++i) {
                    p_p[i] = r_p[i] + beta * (p_p[i] - omega * v_p[i]);
                }
            }
        }

        // p_hat = M^(-1) * p
        auto p_hat = NDArray::zeros({n}, dt, DeviceType::CPU);
        if (dt == DataType::Float32) {
            const float* p_p = p->data<float>();
            float* ph_p = p_hat->data<float>();
            for (int64_t i = 0; i < n; ++i) ph_p[i] = use_jacobi ? static_cast<float>(minv[i] * p_p[i]) : p_p[i];
        } else {
            const double* p_p = p->data<double>();
            double* ph_p = p_hat->data<double>();
            for (int64_t i = 0; i < n; ++i) ph_p[i] = use_jacobi ? (minv[i] * p_p[i]) : p_p[i];
        }

        v = spmv(A, *p_hat);
        double denom = dot_product(*r_hat, *v);
        if (std::abs(denom) < 1e-25) break;
        alpha = rho / denom;

        // s = r - alpha * v
        auto s = NDArray::zeros({n}, dt, DeviceType::CPU);
        if (dt == DataType::Float32) {
            const float* r_p = r->data<float>();
            const float* v_p = v->data<float>();
            float* s_p = s->data<float>();
            float a = static_cast<float>(alpha);
            for (int64_t i = 0; i < n; ++i) s_p[i] = r_p[i] - a * v_p[i];
        } else {
            const double* r_p = r->data<double>();
            const double* v_p = v->data<double>();
            double* s_p = s->data<double>();
            for (int64_t i = 0; i < n; ++i) s_p[i] = r_p[i] - alpha * v_p[i];
        }

        res_norm = l2_norm(*s);
        if (res_norm <= tol) {
            // x = x + alpha * p_hat
            if (dt == DataType::Float32) {
                float* x_p = x->data<float>();
                const float* ph_p = p_hat->data<float>();
                float a = static_cast<float>(alpha);
                for (int64_t i = 0; i < n; ++i) x_p[i] += a * ph_p[i];
            } else {
                double* x_p = x->data<double>();
                const double* ph_p = p_hat->data<double>();
                for (int64_t i = 0; i < n; ++i) x_p[i] += alpha * ph_p[i];
            }
            return SolverResult{x, iter + 1, res_norm, true};
        }

        // s_hat = M^(-1) * s
        auto s_hat = NDArray::zeros({n}, dt, DeviceType::CPU);
        if (dt == DataType::Float32) {
            const float* s_p = s->data<float>();
            float* sh_p = s_hat->data<float>();
            for (int64_t i = 0; i < n; ++i) sh_p[i] = use_jacobi ? static_cast<float>(minv[i] * s_p[i]) : s_p[i];
        } else {
            const double* s_p = s->data<double>();
            double* sh_p = s_hat->data<double>();
            for (int64_t i = 0; i < n; ++i) sh_p[i] = use_jacobi ? (minv[i] * s_p[i]) : s_p[i];
        }

        auto t = spmv(A, *s_hat);
        double tt = dot_product(*t, *t);
        if (std::abs(tt) < 1e-25) break;
        omega = dot_product(*t, *s) / tt;

        // x = x + alpha * p_hat + omega * s_hat
        // r = s - omega * t
        if (dt == DataType::Float32) {
            float* x_p = x->data<float>();
            float* r_p = r->data<float>();
            const float* ph_p = p_hat->data<float>();
            const float* sh_p = s_hat->data<float>();
            const float* s_p = s->data<float>();
            const float* t_p = t->data<float>();
            float a = static_cast<float>(alpha);
            float o = static_cast<float>(omega);
            for (int64_t i = 0; i < n; ++i) {
                x_p[i] += a * ph_p[i] + o * sh_p[i];
                r_p[i] = s_p[i] - o * t_p[i];
            }
        } else {
            double* x_p = x->data<double>();
            double* r_p = r->data<double>();
            const double* ph_p = p_hat->data<double>();
            const double* sh_p = s_hat->data<double>();
            const double* s_p = s->data<double>();
            const double* t_p = t->data<double>();
            for (int64_t i = 0; i < n; ++i) {
                x_p[i] += alpha * ph_p[i] + omega * sh_p[i];
                r_p[i] = s_p[i] - omega * t_p[i];
            }
        }

        rho_prev = rho;
        res_norm = l2_norm(*r);
        if (res_norm <= tol) {
            return SolverResult{x, iter + 1, res_norm, true};
        }
    }

    return SolverResult{x, maxiter, res_norm, res_norm <= tol};
}

} // namespace sparse
} // namespace openkl
