// Brownian motion and Ornstein-Uhlenbeck both use normal terminal distributions.
// The host supplies the mean and standard deviation of the position, or of the
// displacement for MSD. Each particle draws once from that distribution.

QUALIFIERS float normal_sample(float location, float std_dev, unsigned long long seed, size_t idx)
{
    curandState state;
    curand_init(seed, idx, 0, &state);
    return location + std_dev * curand_normal(&state);
}

QUALIFIERS void accumulate_moment(float *out, float value)
{
    __shared__ float warp_sums[32];
    float block_sum = block_reduce_sum(value, warp_sums);
    if (threadIdx.x == 0)
    {
        atomicAdd(out, block_sum);
    }
}

extern "C" __global__ void mean(float *out, float location, float std_dev, size_t particles,
                                unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float value = idx < particles ? normal_sample(location, std_dev, seed, idx) : 0.0f;
    accumulate_moment(out, value);
}

extern "C" __global__ void msd(float *out, float location, float std_dev, size_t particles,
                               unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float delta = idx < particles ? normal_sample(location, std_dev, seed, idx) : 0.0f;
    accumulate_moment(out, delta * delta);
}

extern "C" __global__ void raw_moment(float *out, float location, float std_dev, int order,
                                      size_t particles, unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float value = 0.0f;
    if (idx < particles)
    {
        float position = normal_sample(location, std_dev, seed, idx);
        value = pow(position, order);
    }
    accumulate_moment(out, value);
}

extern "C" __global__ void central_moment(float *out, float mean, int order, float location,
                                          float std_dev, size_t particles, unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float value = 0.0f;
    if (idx < particles)
    {
        float position = normal_sample(location, std_dev, seed, idx);
        value = pow(position - mean, order);
    }
    accumulate_moment(out, value);
}

extern "C" __global__ void frac_raw_moment(float *out, float location, float std_dev, float order,
                                           size_t particles, unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float value = 0.0f;
    if (idx < particles)
    {
        float position = normal_sample(location, std_dev, seed, idx);
        value = powf(fabsf(position), order);
    }
    accumulate_moment(out, value);
}

extern "C" __global__ void frac_central_moment(float *out, float mean, float order, float location,
                                               float std_dev, size_t particles,
                                               unsigned long long seed)
{
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    float value = 0.0f;
    if (idx < particles)
    {
        float position = normal_sample(location, std_dev, seed, idx);
        value = powf(fabsf(position - mean), order);
    }
    accumulate_moment(out, value);
}
