use super::{
    math::{ln, sin, uniform},
    xorwow::Xorwow,
};

#[cfg(not(test))]
use cuda_device::float::sqrt_rn_f32 as sqrt;
#[cfg(test)]
fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

pub(super) fn gaussian(location: f32, std_dev: f32, seed: u64, particle: u64) -> f32 {
    let mut rng = Xorwow::new(seed, particle);
    let radius = sqrt(-2.0 * ln(uniform(rng.next())));
    let angle = core::f32::consts::TAU * uniform(rng.next());
    location + std_dev * (radius * sin(angle))
}

#[test]
fn gaussian_draw_uses_the_host_location_and_scale() {
    let mut rng = Xorwow::new(42, 257);
    let radius = (-2.0 * uniform(rng.next()).ln()).sqrt();
    let angle = core::f32::consts::TAU * uniform(rng.next());
    let expected = 2.0 + 0.5 * radius * angle.sin();
    assert!((gaussian(2.0, 0.5, 42, 257) - expected).abs() < 1e-6);
    assert_eq!(gaussian(-3.0, 0.0, 17, 1), -3.0);
}
