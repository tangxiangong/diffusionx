//! CUDA Lévy process moment kernels.

#[macro_use]
#[cfg(not(test))]
mod utils;
#[cfg(not(test))]
mod math;
#[cfg(not(test))]
mod philox;
use crate::math::power;

#[allow(clippy::too_many_arguments)]
fn levy(
    alpha: f32,
    start: f32,
    scale: f32,
    inv_alpha: f32,
    exponent: f32,
    seed: u64,
    particle: u64,
) -> f32 {
    use crate::math::{cos, sin};
    use crate::philox::angle_and_weight;

    let (v, w) = angle_and_weight(seed, particle);
    let cos_v = cos(v);
    let sample = if alpha == 1.0 {
        sin(v) / cos_v
    } else {
        let c1 = sin(alpha * v) / power(cos_v, inv_alpha);
        let c2 = power(cos(v - alpha * v) / w, exponent);
        c1 * c2
    };
    start + scale * sample
}

moment!(mean(alpha: f32, start: f32, scale: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, scale, inv_alpha, exponent) |x| x);

moment!(raw_moment(alpha: f32, start: f32, order: i32, scale: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, scale, inv_alpha, exponent) |x| power(x, order as f32));

moment!(frac_raw_moment(alpha: f32, start: f32, order: f32, scale: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, scale, inv_alpha, exponent) |x| power(x.abs(), order));

moment!(frac_central_moment(mean: f32, order: f32, alpha: f32, start: f32, scale: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, scale, inv_alpha, exponent) |x| power((x - mean).abs(), order));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levy_scales_one_stable_draw_and_adds_the_initial_position() {
        let (v, w) = crate::philox::angle_and_weight(13, 3);
        let expected = 2.0 + 0.375 * v.tan();
        assert!((levy(1.0, 2.0, 0.375, 1.0, 0.0, 13, 3) - expected).abs() < 1e-5);

        let sample =
            (1.5 * v).sin() / v.cos().powf(2.0 / 3.0) * ((v - 1.5 * v).cos() / w).powf(-1.0 / 3.0);
        let scale = 0.375_f32.powf(2.0 / 3.0);
        let expected = 2.0 + scale * sample;
        assert!((levy(1.5, 2.0, scale, 2.0 / 3.0, -1.0 / 3.0, 13, 3) - expected).abs() < 1e-5);
    }
}
