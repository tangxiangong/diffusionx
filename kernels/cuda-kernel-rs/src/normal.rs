use super::{
    math::{cos, ln, sin, uniform},
    xorwow::Xorwow,
};

#[cfg(not(test))]
pub(super) use cuda_device::float::sqrt_rn_f32 as sqrt;
#[cfg(test)]
pub(super) fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

pub(super) struct Normal {
    rng: Xorwow,
    cached: f32,
    has_cached: bool,
}

impl Normal {
    pub(super) fn new(seed: u64, particle: u64) -> Self {
        Self {
            rng: Xorwow::new(seed, particle),
            cached: 0.0,
            has_cached: false,
        }
    }

    pub(super) fn normal(&mut self) -> f32 {
        if self.has_cached {
            self.has_cached = false;
            return self.cached;
        }
        let radius = sqrt(-2.0 * ln(uniform(self.rng.next())));
        let angle = core::f32::consts::TAU * uniform(self.rng.next());
        self.cached = radius * cos(angle);
        self.has_cached = true;
        radius * sin(angle)
    }
}
