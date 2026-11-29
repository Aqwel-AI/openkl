#include "openkl/diffusion/flow_matching.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace diffusion {

ODESolverMethod parse_ode_solver_method(const std::string& method) {
    std::string m = method;
    std::transform(m.begin(), m.end(), m.begin(), ::tolower);
    if (m == "euler") return ODESolverMethod::Euler;
    if (m == "midpoint" || m == "rk2") return ODESolverMethod::Midpoint;
    if (m == "heun") return ODESolverMethod::Heun;
    if (m == "rk4") return ODESolverMethod::RK4;
    throw std::invalid_argument("Unknown ODESolverMethod: " + method + " (supported: euler, midpoint, heun, rk4)");
}

std::string ode_solver_method_to_string(ODESolverMethod method) {
    switch (method) {
        case ODESolverMethod::Euler: return "euler";
        case ODESolverMethod::Midpoint: return "midpoint";
        case ODESolverMethod::Heun: return "heun";
        case ODESolverMethod::RK4: return "rk4";
    }
    return "unknown";
}

std::shared_ptr<NDArray> ot_interpolate(const NDArray& x0,
                                        const NDArray& x1,
                                        float t) {
    if (x0.shape() != x1.shape()) {
        throw std::invalid_argument("ot_interpolate: x0 and x1 must have identical shapes");
    }
    auto out = NDArray::create(x0.shape(), DataType::Float32);
    int64_t total = x0.size();
    const float* p0 = static_cast<const float*>(x0.raw_data());
    const float* p1 = static_cast<const float*>(x1.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    float c0 = 1.0f - t;
    float c1 = t;

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pout[i] = c0 * p0[i] + c1 * p1[i];
    }
    return out;
}

std::shared_ptr<NDArray> ot_interpolate_batched(const NDArray& x0,
                                                const NDArray& x1,
                                                const NDArray& t) {
    if (x0.shape() != x1.shape()) {
        throw std::invalid_argument("ot_interpolate_batched: x0 and x1 must have identical shapes");
    }
    if (x0.ndim() < 1) {
        throw std::invalid_argument("ot_interpolate_batched: x0 must have at least 1 dimension");
    }
    int64_t B = x0.shape()[0];
    if (t.size() != B) {
        throw std::invalid_argument("ot_interpolate_batched: t size (" + std::to_string(t.size()) +
                                    ") must match batch size B (" + std::to_string(B) + ")");
    }

    auto out = NDArray::create(x0.shape(), DataType::Float32);
    int64_t total = x0.size();
    int64_t per_batch = total / B;

    const float* p0 = static_cast<const float*>(x0.raw_data());
    const float* p1 = static_cast<const float*>(x1.raw_data());
    const float* pt = static_cast<const float*>(t.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        float tb = pt[b];
        float c0 = 1.0f - tb;
        float c1 = tb;
        int64_t offset = b * per_batch;
        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < per_batch; ++i) {
            pout[offset + i] = c0 * p0[offset + i] + c1 * p1[offset + i];
        }
    }
    return out;
}

std::shared_ptr<NDArray> ot_target_velocity(const NDArray& x0,
                                            const NDArray& x1) {
    if (x0.shape() != x1.shape()) {
        throw std::invalid_argument("ot_target_velocity: x0 and x1 must have identical shapes");
    }
    auto v = NDArray::create(x0.shape(), DataType::Float32);
    int64_t total = x0.size();
    const float* p0 = static_cast<const float*>(x0.raw_data());
    const float* p1 = static_cast<const float*>(x1.raw_data());
    float* pv = static_cast<float*>(v->raw_data());

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pv[i] = p1[i] - p0[i];
    }
    return v;
}

std::shared_ptr<NDArray> flow_step_euler(const NDArray& x,
                                         const NDArray& v,
                                         float dt) {
    if (x.shape() != v.shape()) {
        throw std::invalid_argument("flow_step_euler: x and v must have identical shapes");
    }
    auto out = NDArray::create(x.shape(), DataType::Float32);
    int64_t total = x.size();
    const float* px = static_cast<const float*>(x.raw_data());
    const float* pv = static_cast<const float*>(v.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pout[i] = px[i] + dt * pv[i];
    }
    return out;
}

std::shared_ptr<NDArray> flow_step_midpoint(const NDArray& x,
                                            float t,
                                            float dt,
                                            const VelocityEvaluationFn& model_fn) {
    // 1. Evaluate velocity at (x, t)
    auto k1 = model_fn(x, t);
    // 2. Compute midpoint state: x_mid = x + 0.5 * dt * k1
    int64_t total = x.size();
    auto x_mid = NDArray::create(x.shape(), DataType::Float32);
    const float* px = static_cast<const float*>(x.raw_data());
    const float* pk1 = static_cast<const float*>(k1->raw_data());
    float* pmid = static_cast<float*>(x_mid->raw_data());
    float half_dt = 0.5f * dt;

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pmid[i] = px[i] + half_dt * pk1[i];
    }

    // 3. Evaluate velocity at midpoint: k2 = model_fn(x_mid, t + 0.5 * dt)
    auto k2 = model_fn(*x_mid, t + half_dt);
    const float* pk2 = static_cast<const float*>(k2->raw_data());

    // 4. Update: x_next = x + dt * k2
    auto x_next = NDArray::create(x.shape(), DataType::Float32);
    float* pnext = static_cast<float*>(x_next->raw_data());
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pnext[i] = px[i] + dt * pk2[i];
    }
    return x_next;
}

std::shared_ptr<NDArray> flow_step_heun(const NDArray& x,
                                        float t,
                                        float dt,
                                        const VelocityEvaluationFn& model_fn) {
    // 1. Predictor: k1 = v(x, t)
    auto k1 = model_fn(x, t);
    int64_t total = x.size();
    auto x_tilde = NDArray::create(x.shape(), DataType::Float32);
    const float* px = static_cast<const float*>(x.raw_data());
    const float* pk1 = static_cast<const float*>(k1->raw_data());
    float* ptilde = static_cast<float*>(x_tilde->raw_data());

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        ptilde[i] = px[i] + dt * pk1[i];
    }

    // 2. Corrector: k2 = v(x_tilde, t + dt)
    auto k2 = model_fn(*x_tilde, t + dt);
    const float* pk2 = static_cast<const float*>(k2->raw_data());

    // 3. Update: x_next = x + 0.5 * dt * (k1 + k2)
    auto x_next = NDArray::create(x.shape(), DataType::Float32);
    float* pnext = static_cast<float*>(x_next->raw_data());
    float half_dt = 0.5f * dt;
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pnext[i] = px[i] + half_dt * (pk1[i] + pk2[i]);
    }
    return x_next;
}

std::shared_ptr<NDArray> flow_step_rk4(const NDArray& x,
                                       float t,
                                       float dt,
                                       const VelocityEvaluationFn& model_fn) {
    int64_t total = x.size();
    const float* px = static_cast<const float*>(x.raw_data());
    float half_dt = 0.5f * dt;

    // k1 = v(x, t)
    auto k1 = model_fn(x, t);
    const float* pk1 = static_cast<const float*>(k1->raw_data());

    // x2 = x + 0.5 * dt * k1
    auto x2 = NDArray::create(x.shape(), DataType::Float32);
    float* px2 = static_cast<float*>(x2->raw_data());
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        px2[i] = px[i] + half_dt * pk1[i];
    }

    // k2 = v(x2, t + 0.5 * dt)
    auto k2 = model_fn(*x2, t + half_dt);
    const float* pk2 = static_cast<const float*>(k2->raw_data());

    // x3 = x + 0.5 * dt * k2
    auto x3 = NDArray::create(x.shape(), DataType::Float32);
    float* px3 = static_cast<float*>(x3->raw_data());
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        px3[i] = px[i] + half_dt * pk2[i];
    }

    // k3 = v(x3, t + 0.5 * dt)
    auto k3 = model_fn(*x3, t + half_dt);
    const float* pk3 = static_cast<const float*>(k3->raw_data());

    // x4 = x + dt * k3
    auto x4 = NDArray::create(x.shape(), DataType::Float32);
    float* px4 = static_cast<float*>(x4->raw_data());
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        px4[i] = px[i] + dt * pk3[i];
    }

    // k4 = v(x4, t + dt)
    auto k4 = model_fn(*x4, t + dt);
    const float* pk4 = static_cast<const float*>(k4->raw_data());

    // x_next = x + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
    auto x_next = NDArray::create(x.shape(), DataType::Float32);
    float* pnext = static_cast<float*>(x_next->raw_data());
    float dt6 = dt / 6.0f;
    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pnext[i] = px[i] + dt6 * (pk1[i] + 2.0f * pk2[i] + 2.0f * pk3[i] + pk4[i]);
    }
    return x_next;
}

std::shared_ptr<NDArray> flow_integrate(const NDArray& x_init,
                                        int num_steps,
                                        const VelocityEvaluationFn& model_fn,
                                        ODESolverMethod method,
                                        float t_start,
                                        float t_end,
                                        const FlowStepCallback& callback) {
    if (num_steps <= 0) {
        throw std::invalid_argument("flow_integrate: num_steps must be > 0");
    }

    // Clone initial tensor
    auto current = NDArray::create(x_init.shape(), DataType::Float32);
    std::memcpy(current->raw_data(), x_init.raw_data(), x_init.nbytes());

    float dt = (t_end - t_start) / static_cast<float>(num_steps);

    for (int step = 0; step < num_steps; ++step) {
        float t = t_start + static_cast<float>(step) * dt;

        if (callback) {
            callback(step, t, *current);
        }

        std::shared_ptr<NDArray> next_state;
        switch (method) {
            case ODESolverMethod::Euler: {
                auto v = model_fn(*current, t);
                next_state = flow_step_euler(*current, *v, dt);
                break;
            }
            case ODESolverMethod::Midpoint: {
                next_state = flow_step_midpoint(*current, t, dt, model_fn);
                break;
            }
            case ODESolverMethod::Heun: {
                next_state = flow_step_heun(*current, t, dt, model_fn);
                break;
            }
            case ODESolverMethod::RK4: {
                next_state = flow_step_rk4(*current, t, dt, model_fn);
                break;
            }
        }
        current = next_state;
    }

    if (callback) {
        callback(num_steps, t_end, *current);
    }

    return current;
}

} // namespace diffusion
} // namespace openkl
