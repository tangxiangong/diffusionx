//! CUDA exponential and standard stable random samples.

#[cfg(not(test))]
mod math;
#[cfg(not(test))]
mod philox;
#[cfg(not(test))]
mod xorwow;

use crate::math::{cos, ln, power, sin, uniform};
use crate::philox::angle_and_weight;
use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};
#[cfg(not(test))]
use cuda_device::{kernel, thread};

#[allow(clippy::too_many_arguments)]
fn stable(
    alpha: f32,
    beta: f32,
    inv_alpha: f32,
    exponent: f32,
    shift: f32,
    scale: f32,
    v: f32,
    w: f32,
) -> f32 {
    let cos_v = cos(v);
    if (alpha - 1.0).abs() < f32::EPSILON {
        let offset = FRAC_PI_2 + beta * v;
        let c1 = offset * (sin(v) / cos_v);
        let c2 = ln((FRAC_PI_2 * w * cos_v) / offset) * beta;
        return (c1 - c2) * FRAC_2_PI;
    }
    let angle = v + shift;
    let c1 = alpha * sin(angle) / power(cos_v, inv_alpha);
    let c2 = power(cos(v - alpha * angle) / w, exponent);
    scale * c1 * c2
}

#[cfg(not(test))]
#[kernel]
unsafe fn randexp(out: *mut f32, len: u64, seed: u64) {
    let i = thread::index_1d().get();
    if (i as u64) < len {
        let mut rng = crate::xorwow::Xorwow::new(seed, i as u64);
        unsafe { *out.add(i) = -ln(uniform(rng.next())) };
    }
}

#[cfg(not(test))]
#[kernel]
#[allow(clippy::too_many_arguments)]
unsafe fn standard_stable_rand(
    out: *mut f32,
    alpha: f32,
    beta: f32,
    inv_alpha: f32,
    exponent: f32,
    shift: f32,
    scale: f32,
    len: u64,
    seed: u64,
) {
    let i = thread::index_1d().get();
    if (i as u64) < len {
        let (v, w) = angle_and_weight(seed, i as u64, 0);
        unsafe { *out.add(i) = stable(alpha, beta, inv_alpha, exponent, shift, scale, v, w) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::philox;

    #[test]
    fn philox_matches_random123_vectors() {
        assert_eq!(
            philox(0, 0, 0),
            (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
        );
        assert_eq!(
            philox(
                0x299f31d0_a4093822,
                0x03707344_13198a2e,
                0x85a308d3_243f6a88
            ),
            (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)
        );
        assert!(uniform(0) > 0.0 && uniform(u32::MAX) == 1.0);
        let (angle, weight) = angle_and_weight(0, 0, 0);
        assert!((angle - (uniform(0x6627e8d5) * core::f32::consts::PI - FRAC_PI_2)).abs() < 1e-6);
        assert!((weight + uniform(0xe169c58d).ln()).abs() < 1e-6);
    }

    #[test]
    fn stable_branches_match_cpu_sampling() {
        let (v, w) = (0.4_f32, 0.75_f32);
        let offset = FRAC_PI_2 + 0.5 * v;
        let expected =
            (offset * v.tan() - (FRAC_PI_2 * w * v.cos() / offset).ln() * 0.5) * FRAC_2_PI;
        for alpha in [1.0, 1.0 - f32::EPSILON / 2.0] {
            assert!((stable(alpha, 0.5, 0.0, 0.0, 0.0, 0.0, v, w) - expected).abs() < 1e-6);
        }
        for alpha in [1.0 - f32::EPSILON, 1.0 + f32::EPSILON, 1.0005] {
            let inv = 1.0 / alpha;
            let exponent = (1.0 - alpha) * inv;
            let tmp = 0.5 * (alpha * FRAC_PI_2).tan();
            let shift = tmp.atan() * inv;
            let scale = (1.0 + tmp * tmp).powf(0.5 * inv);
            let angle = v + shift;
            let expected = scale
                * (alpha * angle.sin() / v.cos().powf(inv))
                * ((v - alpha * angle).cos() / w).powf(exponent);
            let actual = stable(alpha, 0.5, inv, exponent, shift, scale, v, w);
            assert!(
                (actual - expected).abs() < 1e-6 * expected.abs(),
                "alpha = {alpha}"
            );
        }
        let expected =
            1.5 * v.sin() / v.cos().powf(2.0 / 3.0) * ((v - 1.5 * v).cos() / w).powf(-1.0 / 3.0);
        assert!((stable(1.5, 0.0, 2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0, v, w) - expected).abs() < 1e-6);
    }
}
