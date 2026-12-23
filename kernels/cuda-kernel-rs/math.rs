use core::f32::consts::LN_2;

// These intrinsics lower directly to PTX without an additional libdevice link.
#[cfg(not(test))]
pub(super) use cuda_device::float::{
    cos_approx_f32 as cos, ex2_approx_f32 as exp2, lg2_approx_f32 as log2, sin_approx_f32 as sin,
};
#[cfg(test)]
pub(super) fn cos(x: f32) -> f32 {
    x.cos()
}
#[cfg(test)]
pub(super) fn sin(x: f32) -> f32 {
    x.sin()
}
#[cfg(test)]
fn log2(x: f32) -> f32 {
    x.log2()
}
#[cfg(test)]
fn exp2(x: f32) -> f32 {
    x.exp2()
}

pub(super) fn ln(x: f32) -> f32 {
    LN_2 * log2(x)
}

pub(super) fn power(x: f32, order: f32) -> f32 {
    if order == 0.0 || x == 1.0 {
        return 1.0;
    }
    let magnitude = exp2(order * log2(x.abs()));
    if x < 0.0 {
        if order != (order as i32) as f32 {
            return f32::NAN;
        }
        if order as i32 & 1 != 0 {
            return -magnitude;
        }
    }
    magnitude
}

pub(super) fn uniform(bits: u32) -> f32 {
    (bits as f32 + 0.5) * (1.0 / 4_294_967_296.0)
}

#[test]
fn moment_powers_preserve_sign_and_zero_order() {
    assert_eq!(power(-2.0, 3.0), -8.0);
    assert_eq!(power(-2.0, 2.0), 4.0);
    assert_eq!(power(0.0, 0.0), 1.0);
    assert_eq!(power(4.0, 0.5), 2.0);
}
