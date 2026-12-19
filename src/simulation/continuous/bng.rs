//! Brownian yet non-Gaussian process simulation

use crate::{FloatExt, XResult, random::normal, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// Brownian yet non-Gaussian process
///
/// $$dr(t) = \sqrt{2 * D(t)} dW_1(t), \quad r(0) = r0,$$
///
/// $$D(t) = Y(t)^2,$$
///
/// $$dY(t) = -Y(t) dt + dW_2(t), \quad Y(0) = Y0,$$
///
/// where $W_1(t)$ and $W_2(t)$ are two independent Wiener processes.
/// The OU transition is exact. The integrated diffusivity is discretized
/// with the trapezoidal rule on each observation interval.
#[derive(Debug, Clone)]
pub struct BnG<T: FloatExt = f64> {
    /// The starting position.
    start_position: T,
    /// The starting position of the OU process.
    ou_start_position: T,
}

impl<T: FloatExt> BnG<T> {
    /// Create a new `BnG`
    ///
    /// # Arguments
    ///
    /// * `start_position` - The initial position r0 of the process.
    /// * `ou_start_position` - The initial position Y0 of the OU process.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::BnG;
    ///
    /// let bng = BnG::new(0.0, 1.0).unwrap();
    /// ```
    pub fn new(start_position: T, ou_start_position: T) -> XResult<Self> {
        Ok(Self {
            start_position,
            ou_start_position,
        })
    }

    /// Get the starting position
    pub fn get_start_position(&self) -> T {
        self.start_position
    }

    /// Get the starting position of the OU process
    pub fn get_ou_start_position(&self) -> T {
        self.ou_start_position
    }
}

impl<T: FloatExt> ContinuousProcess<T> for BnG<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::AugmentedMarkov
    }

    fn start(&self) -> T {
        self.start_position
    }

    fn stepper(
        &self,
        duration: T,
        time_step: T,
        _domain: (T, T),
    ) -> XResult<Option<Stepper<'_, T>>> {
        let mut rng = rand::rng();
        let mut y = self.ou_start_position;
        grid_stepper(self.start(), duration, time_step, move |x, _, dt| {
            // Exact OU transition. Approximate the conditional variance
            // 2 integral Y(s)^2 ds by the trapezoidal rule.
            let prev = y;
            let two = T::from(2).unwrap();
            let sigma = (-(-two * dt).exp_m1() / two).sqrt();
            y = prev * (-dt).exp() + sigma * normal::standard_rand_with_rng::<T, _>(&mut rng);
            Ok(x + prev.hypot(y) * dt.sqrt() * normal::standard_rand_with_rng::<T, _>(&mut rng))
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_bng(
            self.start_position,
            self.ou_start_position,
            duration,
            time_step,
        )
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        super::displacement(self, duration, time_step)
    }
}

/// Simulate the Brownian yet non-Gaussian process
///
/// # Mathematical Formulation
///
/// $$dr(t) = \sqrt{2 * D(t)} dW_1(t), \quad r(0) = r0,$$
///
/// $$D(t) = Y(t)^2,$$
///
/// $$dY(t) = -Y(t) dt + dW_2(t), \quad Y(0) = Y0,$$
///
/// where $W_1(t)$ and $W_2(t)$ are two independent Wiener processes.
/// The OU transition is exact. The integrated diffusivity is discretized
/// with the trapezoidal rule on each observation interval.
///
/// # Arguments
///
/// * `start_position` - The starting position.
/// * `ou_start_position` - The starting position of the OU process.
/// * `duration` - The duration.
/// * `time_step` - The time step.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::bng::simulate_bng;
///
/// let (t, x) = simulate_bng(0.0, 1.0, 1.0, 0.01).unwrap();
/// ```
pub fn simulate_bng<T: FloatExt>(
    start_position: T,
    ou_start_position: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(
        &BnG::new(start_position, ou_start_position)?,
        duration,
        time_step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simulate_bng() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let (t, x) = bng.simulate(1.0, 0.01).unwrap();
        assert_eq!(t.len(), x.len());
        assert!(t.last().unwrap() <= &1.0);
    }

    #[test]
    fn test_mean() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let _mean = bng.mean(1.0, 1000, 0.01).unwrap();
    }

    #[test]
    fn test_msd() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let msd = bng.msd(1.0, 1000, 0.01).unwrap();
        assert!(msd > 0.0);
    }

    #[test]
    fn test_raw_moment() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let _raw_moment = bng.raw_moment(1.0, 1, 1000, 0.01).unwrap();
        // 由于随机过程的特性，这里不做具体数值断言
    }

    #[test]
    fn test_central_moment() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let central_moment = bng.central_moment(1.0, 2, 1000, 0.01).unwrap();
        assert!(central_moment > 0.0);
    }

    #[test]
    fn test_fpt() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let _fpt = bng.fpt((-1.0, 1.0), 10.0, 0.01).unwrap();
    }

    #[test]
    fn test_occupation_time() {
        let bng = BnG::new(0.0, 1.0).unwrap();
        let occupation_time = bng.occupation_time((-1.0, 1.0), 1.0, 0.01).unwrap();
        assert!((0.0..=1.0).contains(&occupation_time));
    }
}
