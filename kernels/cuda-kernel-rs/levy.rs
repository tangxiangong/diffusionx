//! CUDA Lévy process moment kernels.

#[macro_use]
#[cfg(not(test))]
mod utils;
#[cfg(not(test))]
mod math;
#[cfg(not(test))]
mod philox;
use crate::math::power;
use crate::utils::full_steps;

#[allow(clippy::too_many_arguments)]
fn levy(
    alpha: f32,
    start: f32,
    duration: f32,
    dt: f32,
    inv_alpha: f32,
    exponent: f32,
    seed: u64,
    particle: u64,
) -> f32 {
    use crate::math::{cos, sin};
    use crate::philox::angle_and_weight;
    use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};

    let steps = full_steps(duration, dt);
    let last = duration - steps as f32 * dt;
    let scale = if alpha == 1.0 {
        dt
    } else {
        power(dt, inv_alpha)
    };
    let mut x = start;
    let mut i = 0;
    loop {
        let (v, w) = angle_and_weight(seed, particle, i);
        let xi = if alpha == 1.0 {
            FRAC_PI_2 * (sin(v) / cos(v)) * FRAC_2_PI
        } else {
            let c1 = sin(alpha * v) / power(cos(v), inv_alpha);
            let c2 = power(cos(v - alpha * v) / w, exponent);
            c1 * c2
        };
        if i == steps {
            let last_scale = if alpha == 1.0 {
                last
            } else {
                power(last, inv_alpha)
            };
            return x + xi * last_scale;
        }
        x += xi * scale;
        i += 1;
    }
}

moment!(mean(alpha: f32, start: f32, duration: f32, dt: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, duration, dt, inv_alpha, exponent) |x| x);

moment!(raw_moment(alpha: f32, start: f32, order: i32, duration: f32, dt: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, duration, dt, inv_alpha, exponent) |x| power(x, order as f32));

moment!(frac_raw_moment(alpha: f32, start: f32, order: f32, duration: f32, dt: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, duration, dt, inv_alpha, exponent) |x| power(x.abs(), order));

moment!(frac_central_moment(mean: f32, order: f32, alpha: f32, start: f32, duration: f32, dt: f32, inv_alpha: f32, exponent: f32)
    => levy(alpha, start, duration, dt, inv_alpha, exponent) |x| power((x - mean).abs(), order));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levy_consumes_both_philox_pairs_and_scales_the_tail() {
        let (a, _, c, _) = crate::philox::philox(13, 3, 0);
        let angle = |bits| {
            crate::math::uniform(bits) * core::f32::consts::PI - core::f32::consts::FRAC_PI_2
        };
        let expected = 2.0 + 0.25 * angle(a).tan() + 0.125 * angle(c).tan();
        assert!((levy(1.0, 2.0, 0.375, 0.25, 1.0, 0.0, 13, 3) - expected).abs() < 1e-5);
        let (v, w) = crate::philox::angle_and_weight(13, 3, 0);
        let increment =
            (1.5 * v).sin() / v.cos().powf(2.0 / 3.0) * ((v - 1.5 * v).cos() / w).powf(-1.0 / 3.0);
        let expected = 2.0 + 0.25_f32.powf(2.0 / 3.0) * increment;
        assert!((levy(1.5, 2.0, 0.25, 0.25, 2.0 / 3.0, -1.0 / 3.0, 13, 3) - expected).abs() < 1e-5);
    }
}
