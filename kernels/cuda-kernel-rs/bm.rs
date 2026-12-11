//! CUDA Brownian motion moment kernels.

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

fn bm(start: f32, diffusion: f32, duration: f32, dt: f32, seed: u64, particle: u64) -> f32 {
    let mut rng = Normal::new(seed, particle);
    let mut x = start;
    let scale = sqrt(2.0 * diffusion * dt);
    let steps = full_steps(duration, dt);
    let mut i = 0;
    while i < steps {
        x += rng.normal() * scale;
        i += 1;
    }
    let last = duration - steps as f32 * dt;
    x + rng.normal() * sqrt(2.0 * diffusion * last)
}

moment!(mean(start: f32, diffusion: f32, duration: f32, dt: f32)
    => bm(start, diffusion, duration, dt) |x| x);

moment!(msd(start: f32, diffusion: f32, duration: f32, dt: f32)
    => bm(0.0, diffusion, duration, dt) |x| (x - start) * (x - start));

moment!(raw_moment(start: f32, diffusion: f32, order: i32, duration: f32, dt: f32)
    => bm(start, diffusion, duration, dt) |x| power(x, order as f32));

moment!(frac_raw_moment(start: f32, diffusion: f32, order: f32, duration: f32, dt: f32)
    => bm(start, diffusion, duration, dt) |x| power(x.abs(), order));

moment!(central_moment(mean: f32, order: i32, start: f32, diffusion: f32, duration: f32, dt: f32)
    => bm(start, diffusion, duration, dt) |x| power(x - mean, order as f32));

moment!(frac_central_moment(mean: f32, order: f32, start: f32, diffusion: f32, duration: f32, dt: f32)
    => bm(start, diffusion, duration, dt) |x| power((x - mean).abs(), order));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brownian_last_increment_and_cached_normal() {
        assert_eq!(full_steps(1.0, 0.25), 3);
        assert_eq!(full_steps(0.25, 0.25), 0);
        let mut rng = crate::xorwow::Xorwow::new(42, 257);
        let radius = (-2.0 * crate::math::uniform(rng.next()).ln()).sqrt();
        let angle = core::f32::consts::TAU * crate::math::uniform(rng.next());
        let expected = 2.0 + 0.5 * radius * angle.sin() + 0.25 * radius * angle.cos();
        assert!((bm(2.0, 0.5, 0.3125, 0.25, 42, 257) - expected).abs() < 1e-6);
    }
}
