/**
 * CUDA Kernel for Ornstein-Uhlenbeck Process Simulation
 *
 * The OU process is described by the SDE:
 * dX_t = -theta * X_t dt + sigma * dW_t
 *
 * where:
 * - theta: mean reversion speed
 * - sigma: volatility
 * - W_t: Wiener process
 */

#include <curand_kernel.h>
#include "utils.cu"

/**
 * Simulate Ornstein-Uhlenbeck process trajectories
 *
 * @param t Pointer to output array for time points
 * @param x Pointer to output array for particle positions
 * @param start_position Initial position for all particles
 * @param theta Mean reversion speed
 * @param sigma Volatility
 * @param duration Total simulation time
 * @param time_step Time step size for the simulation
 * @param seed Random seed for CURAND
 * @param idx Index of the particle
 */
QUALIFIERS void simulate(
    float *t,
    float *x,
    float start_position,
    float theta,
    float sigma,
    float duration,
    float time_step,
    unsigned long long seed,
    size_t idx)
{
    float current_x = start_position;
    float current_t = 0.0f;

    t[0] = current_t;
    x[0] = current_x;

    float scale = sqrtf(sigma * time_step);
    size_t num_steps = static_cast<size_t>(ceil(duration / time_step));

    curandState state;
    curand_init(seed, idx, 0, &state);

    float mu;
    float xi;

    for (size_t i = 0; i < num_steps - 1; ++i)
    {
        mu = -theta * current_x;
        xi = curand_normal(&state);
        current_x += mu * time_step + scale * xi;
        current_t += time_step;

        t[i + 1] = current_t;
        x[i + 1] = current_x;
    }

    float last_step = duration - current_t;
    xi = curand_normal(&state);
    mu = -theta * current_x;
    current_x += mu * last_step + sqrtf(sigma * last_step) * xi;

    t[num_steps] = duration;
    x[num_steps] = current_x;
}

#include "gaussian_moments.cu"
