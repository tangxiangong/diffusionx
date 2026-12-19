//! Brownian meander simulation

use crate::{FloatExt, XResult, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// A standard Brownian meander on `[0, 1]`, observed up to the requested duration.
/// The sampler uses the radius of a three-dimensional Brownian bridge.
#[derive(Debug, Clone)]
pub struct BrownianMeander<T: FloatExt = f64> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: FloatExt> Default for BrownianMeander<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FloatExt> BrownianMeander<T> {
    /// Create a new `BrownianMeander`
    ///
    ///  # Example
    ///
    ///  ```rust
    /// use diffusionx::simulation::continuous::BrownianMeander;
    ///
    /// let bm = BrownianMeander::new();
    /// ```
    pub fn new() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T: FloatExt> ContinuousProcess<T> for BrownianMeander<T>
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
        let endpoint = crate::random::normal::standard_rand::<T>()
            .hypot(crate::random::normal::standard_rand::<T>());
        super::brownian_bridge::radial_bridge(duration, step, endpoint).map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_brownian_meander(duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        super::displacement(self, duration, time_step)
    }
}

/// Simulate Brownian meander
///
/// # Arguments
///
/// * `duration` - End of the observed prefix in (0, 1].
/// * `time_step` - The time step of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::brownian_meander::simulate_brownian_meander;
///
/// let time_step = 0.1;
/// let duration = 1.0;
/// let (t, x) = simulate_brownian_meander(duration, time_step).unwrap();
/// ```
pub fn simulate_brownian_meander<T: FloatExt>(
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(&BrownianMeander::new(), duration, time_step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::prelude::Moment;

    #[test]
    fn test_simulate_meander() {
        let bm = BrownianMeander::new();
        let duration = 1.0;
        let time_step = 0.1;
        let (t, x) = bm.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_raw_moment() {
        let bm = BrownianMeander::new();
        let duration = 1.0;
        let time_step = 0.1;
        let traj = bm.duration(duration).unwrap();
        let moment = traj.raw_moment(1, 1000, time_step).unwrap();
        println!("moment: {moment:?}");
    }

    #[test]
    fn test_fpt() {
        let bm = BrownianMeander::new();
        let time_step = 0.1;
        let fpt = bm.fpt((-1.0, 1.0), 1.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let bm = BrownianMeander::new();
        let time_step = 0.1;
        let ot = bm.occupation_time((-1.0, 1.0), 1.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BrownianMeander>();
    }
}
