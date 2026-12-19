//! Brownian excursion simulation

use crate::{FloatExt, XResult, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// A standard Brownian excursion on `[0, 1]`, observed up to the requested duration.
/// The sampler uses the radius of a three-dimensional Brownian bridge.
#[derive(Debug, Clone)]
pub struct BrownianExcursion<T: FloatExt = f64> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: FloatExt> Default for BrownianExcursion<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FloatExt> BrownianExcursion<T> {
    /// Create a new `BrownianExcursion`
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::BrownianExcursion;
    ///
    /// let be = BrownianExcursion::new();
    /// ```
    pub fn new() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T: FloatExt> ContinuousProcess<T> for BrownianExcursion<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::ConditionedMarkov
    }

    fn start(&self) -> T {
        T::zero()
    }

    fn stepper(&self, duration: T, step: T, _domain: (T, T)) -> XResult<Option<Stepper<'_, T>>> {
        let endpoint = T::zero();
        super::brownian_bridge::radial_bridge(duration, step, endpoint).map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_brownian_excursion(duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        super::displacement(self, duration, time_step)
    }
}

/// Simulate Brownian excursion
///
/// # Arguments
///
/// * `duration` - End of the observed prefix in (0, 1].
/// * `time_step` - The time step of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::brownian_excursion::simulate_brownian_excursion;
///
/// let time_step = 0.1;
/// let duration = 1.0;
/// let (t, x) = simulate_brownian_excursion(duration, time_step).unwrap();
/// ```
pub fn simulate_brownian_excursion<T: FloatExt>(
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(&BrownianExcursion::new(), duration, time_step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::prelude::Moment;

    #[test]
    fn test_simulate_be() {
        let be = BrownianExcursion::new();
        let duration = 1.0;
        let time_step = 0.1;
        let (t, x) = be.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_raw_moment() {
        let be = BrownianExcursion::new();
        let duration = 1.0;
        let time_step = 0.1;
        let traj = be.duration(duration).unwrap();
        let moment = traj.raw_moment(1, 1000, time_step).unwrap();
        println!("moment: {moment:?}");
    }

    #[test]
    fn test_fpt() {
        let be = BrownianExcursion::new();
        let time_step = 0.1;
        let fpt = be.fpt((-1.0, 1.0), 1.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let be = BrownianExcursion::new();
        let time_step = 0.1;
        let ot = be.occupation_time((-1.0, 1.0), 1.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BrownianExcursion>();
    }
}
