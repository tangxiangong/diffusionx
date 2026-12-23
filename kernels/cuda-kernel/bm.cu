/**
 * CUDA Kernel for Brownian Motion (bm.rs)
 *
 * Corresponds to: src/simulation/continuous/bm.rs and src/gpu/bm.rs
 *
 * This file implements various CUDA kernels for computing statistical properties
 * of Brownian motion processes through Monte Carlo simulation.
 */

#include <curand_kernel.h>
#include "utils.cu"

/**
 * @brief Simulates the Brownian motion for a single particle
 *
 * @param t Pointer to output array for time points
 * @param x Pointer to output array for particle positions
 * @param start_position Initial position of the particle
 * @param diffusivity Diffusion coefficient (D) controlling the rate of diffusion
 * @param duration Total simulation time
 * @param time_step Time step size for the simulation
 * @param seed Random seed for CURAND
 * @param idx Index of the particle
 */
QUALIFIERS void simulate(float *t, float *x, float start_position, float diffusivity, float duration, float time_step, unsigned long long seed, size_t idx)
{
    float current_x = start_position;
    float current_t = 0.0f;

    t[0] = current_t;
    x[0] = current_x;

    float sigma = sqrtf(2.0f * diffusivity * time_step);
    size_t num_steps = static_cast<size_t>(ceil(duration / time_step));

    curandState state;
    curand_init(seed, idx, 0, &state);

    float xi;

    for (size_t i = 0; i < num_steps - 1; ++i)
    {
        xi = curand_normal(&state);
        current_x += xi * sigma;
        current_t += time_step;
        t[i + 1] = current_t;
        x[i + 1] = current_x;
    }

    float last_step = duration - current_t;
    xi = curand_normal(&state);
    current_x += xi * sqrtf(2.0f * diffusivity * last_step);

    t[num_steps] = duration;
    x[num_steps] = current_x;
}

#include "gaussian_moments.cu"
