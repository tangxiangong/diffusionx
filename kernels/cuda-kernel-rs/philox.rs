use super::math::{ln, uniform};
use core::f32::consts::{FRAC_PI_2, PI};

/// Philox4x32-10 with the particle and four-word block in separate counter halves.
#[inline(always)]
pub(super) fn philox(seed: u64, particle: u64, block: u64) -> (u32, u32, u32, u32) {
    let mut a = block as u32;
    let mut b = (block >> 32) as u32;
    let mut c = particle as u32;
    let mut d = (particle >> 32) as u32;
    let mut key0 = seed as u32;
    let mut key1 = (seed >> 32) as u32;
    let mut round = 0;
    while round < 10 {
        let left = 0xd251_1f53_u64 * a as u64;
        let right = 0xcd9e_8d57_u64 * c as u64;
        a = (right >> 32) as u32 ^ b ^ key0;
        b = right as u32;
        c = (left >> 32) as u32 ^ d ^ key1;
        d = left as u32;
        key0 = key0.wrapping_add(0x9e37_79b9);
        key1 = key1.wrapping_add(0xbb67_ae85);
        round += 1;
    }
    (a, b, c, d)
}

// Each stable draw consumes two consecutive words of the Philox stream.
pub(super) fn angle_and_weight(seed: u64, particle: u64, step: u64) -> (f32, f32) {
    let (a, b, c, d) = philox(seed, particle, step / 2);
    let (u, w) = if step & 1 == 0 { (a, b) } else { (c, d) };
    // Avoid rounded endpoints in the logarithm and fractional powers.
    let half_ulp = 0.5 * f32::EPSILON;
    let angle = uniform(u).clamp(half_ulp, 1.0 - half_ulp) * PI - FRAC_PI_2;
    let weight = -ln(uniform(w).min(1.0 - half_ulp));
    (angle, weight)
}
