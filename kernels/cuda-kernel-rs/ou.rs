//! CUDA Ornstein–Uhlenbeck moment kernels.

#[macro_use]
#[cfg(not(test))]
mod utils;
#[cfg(not(test))]
mod math;
#[cfg(not(test))]
mod normal;
#[cfg(not(test))]
mod xorwow;
#[cfg(not(test))]
use crate::math::power;
use crate::normal::{Normal, sqrt};
use crate::utils::full_steps;

fn ou(start: f32, theta: f32, sigma: f32, duration: f32, dt: f32, seed: u64, particle: u64) -> f32 {
    let mut rng = Normal::new(seed, particle);
    let mut x = start;
    let scale = sqrt(sigma * dt);
    let steps = full_steps(duration, dt);
    let mut i = 0;
    while i < steps {
        x += -theta * x * dt + scale * rng.normal();
        i += 1;
    }
    let last = duration - steps as f32 * dt;
    x += -theta * x * last + sqrt(sigma * last) * rng.normal();
    x - start
}

moment!(mean(start: f32, theta: f32, sigma: f32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| x);

moment!(msd(start: f32, theta: f32, sigma: f32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| (x - start) * (x - start));

moment!(raw_moment(start: f32, theta: f32, sigma: f32, order: i32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| power(x, order as f32));

moment!(frac_raw_moment(start: f32, theta: f32, sigma: f32, order: f32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| power(x.abs(), order));

moment!(central_moment(mean: f32, order: i32, start: f32, theta: f32, sigma: f32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| power(x - mean, order as f32));

moment!(frac_central_moment(mean: f32, order: f32, start: f32, theta: f32, sigma: f32, duration: f32, dt: f32)
    => ou(start, theta, sigma, duration, dt) |x| power((x - mean).abs(), order));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ou_returns_displacement_after_euler_steps() {
        let mut rng = Normal::new(17, 1);
        let first = 3.0 - 0.5 * 3.0 * 0.25 + 0.5 * rng.normal();
        let expected = first + (-0.5 * first * 0.0625 + 0.25 * rng.normal()) - 3.0;
        assert!((ou(3.0, 0.5, 1.0, 0.3125, 0.25, 17, 1) - expected).abs() < 1e-6);
    }
}
