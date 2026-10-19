#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace diffusion {

// High-Order ODE Numerical Solver Methods for Continuous Flow Matching
enum class ODESolverMethod {
    Euler,      // 1st order forward Euler: x_{t+dt} = x_t + dt * v
    Midpoint,   // 2nd order explicit midpoint / RK2
    Heun,       // 2nd order trapezoidal / improved Euler
    RK4         // 4th order classical Runge-Kutta
};

ODESolverMethod parse_ode_solver_method(const std::string& method);
std::string ode_solver_method_to_string(ODESolverMethod method);

// ============================================================================
// Phase 266: Optimal Transport (OT) Displacement Interpolants & Flow Solvers
// ============================================================================

// Linear Optimal Transport (OT) displacement interpolant:
// x_t = (1 - t) * x_0 + t * x_1
std::shared_ptr<NDArray> ot_interpolate(const NDArray& x0,
                                        const NDArray& x1,
                                        float t);

// Batched OT displacement interpolant:
// t has shape [B] or [B, 1, ...], interpolating each batch element independently
std::shared_ptr<NDArray> ot_interpolate_batched(const NDArray& x0,
                                                const NDArray& x1,
                                                const NDArray& t);

// Target velocity along the OT linear trajectory:
// v_t = dx_t / dt = x_1 - x_0
std::shared_ptr<NDArray> ot_target_velocity(const NDArray& x0,
                                            const NDArray& x1);

// Single-step forward Euler ODE update:
// x_{t+dt} = x_t + dt * v_t
std::shared_ptr<NDArray> flow_step_euler(const NDArray& x,
                                         const NDArray& v,
                                         float dt);

// Velocity evaluation function signature: v = f(x, t)
using VelocityEvaluationFn = std::function<std::shared_ptr<NDArray>(const NDArray& x, float t)>;

// Single-step Midpoint (RK2) ODE update:
// k1 = v(x_t, t)
// x_mid = x_t + 0.5 * dt * k1
// k2 = v(x_mid, t + 0.5 * dt)
// x_{t+dt} = x_t + dt * k2
std::shared_ptr<NDArray> flow_step_midpoint(const NDArray& x,
                                            float t,
                                            float dt,
                                            const VelocityEvaluationFn& model_fn);

// Single-step Heun (improved Euler) ODE update:
// k1 = v(x_t, t)
// x_tilde = x_t + dt * k1
// k2 = v(x_tilde, t + dt)
// x_{t+dt} = x_t + 0.5 * dt * (k1 + k2)
std::shared_ptr<NDArray> flow_step_heun(const NDArray& x,
                                        float t,
                                        float dt,
                                        const VelocityEvaluationFn& model_fn);

// Single-step Runge-Kutta 4th Order (RK4) ODE update:
// k1 = v(x, t)
// k2 = v(x + 0.5 * dt * k1, t + 0.5 * dt)
// k3 = v(x + 0.5 * dt * k2, t + 0.5 * dt)
// k4 = v(x + dt * k3, t + dt)
// x_{t+dt} = x + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
std::shared_ptr<NDArray> flow_step_rk4(const NDArray& x,
                                       float t,
                                       float dt,
                                       const VelocityEvaluationFn& model_fn);

// Progress callback: (int step, float t, const NDArray& latent)
using FlowStepCallback = std::function<void(int step, float t, const NDArray& latent)>;

// Full trajectory flow integration from t_start to t_end across num_steps
std::shared_ptr<NDArray> flow_integrate(const NDArray& x_init,
                                        int num_steps,
                                        const VelocityEvaluationFn& model_fn,
                                        ODESolverMethod method = ODESolverMethod::Midpoint,
                                        float t_start = 0.0f,
                                        float t_end = 1.0f,
                                        const FlowStepCallback& callback = nullptr);

} // namespace diffusion
} // namespace openkl
