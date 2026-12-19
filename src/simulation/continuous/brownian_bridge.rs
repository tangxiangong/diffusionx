//! Brownian bridge simulation

use crate::{FloatExt, SimulationError, XResult, check_duration_time_step, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// Brownian bridge
#[derive(Debug, Clone)]
pub struct BrownianBridge<T: FloatExt = f64> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: FloatExt> Default for BrownianBridge<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FloatExt> BrownianBridge<T> {
    /// Create a new `BrownianBridge`
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::brownian_bridge::BrownianBridge;
    ///
    /// let bb = BrownianBridge::new();
    /// ```
    pub fn new() -> Self {
        Self {
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T: FloatExt> ContinuousProcess<T> for BrownianBridge<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::ConditionedMarkov
    }

    fn start(&self) -> T {
        T::zero()
    }

    fn stepper(
        &self,
        duration: T,
        time_step: T,
        _domain: (T, T),
    ) -> XResult<Option<Stepper<'_, T>>> {
        let mut rng = rand::rng();
        grid_stepper(self.start(), duration, time_step, move |x, t, dt| {
            let remaining = duration - t;
            let ratio = (remaining - dt).max(T::zero()) / remaining;
            Ok(x * ratio + (dt * ratio).sqrt() * StandardNormal.sample(&mut rng))
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_brownian_bridge(duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;
        Ok(T::zero())
    }
}

// A unit excursion is a BES(3) bridge to zero. Conditional on its
// Rayleigh endpoint, a unit meander is a BES(3) bridge to that endpoint.
// Generate the radius of a three-dimensional Brownian bridge (Pitman, Lemma 15).
pub(super) fn radial_bridge<'a, T: FloatExt + 'a>(
    duration: T,
    step: T,
    endpoint: T,
) -> XResult<Stepper<'a, T>>
where
    StandardNormal: Distribution<T>,
{
    if duration > T::one() {
        return Err(
            SimulationError::InvalidParameters("duration must not exceed one".into()).into(),
        );
    }
    let mut rng = rand::rng();
    let mut coords = [T::zero(); 3];
    grid_stepper(T::zero(), duration, step, move |_, t, dt| {
        let ratio = ((T::one() - t - dt) / (T::one() - t)).max(T::zero());
        let scale = (dt * ratio).sqrt();
        for (x, end) in coords.iter_mut().zip([endpoint, T::zero(), T::zero()]) {
            *x = *x * ratio + end * (T::one() - ratio) + scale * StandardNormal.sample(&mut rng);
        }
        Ok(coords[0].hypot(coords[1]).hypot(coords[2]))
    })
}

/// Simulate Brownian bridge
///
/// # Arguments
///
/// * `duration` - The duration of the trajectory.
/// * `time_step` - The time step of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::brownian_bridge::simulate_brownian_bridge;
///
/// let time_step = 0.1;
/// let duration = 1.0;
/// let (t, x) = simulate_brownian_bridge(duration, time_step).unwrap();
/// ```
pub fn simulate_brownian_bridge<T: FloatExt>(duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(&BrownianBridge::new(), duration, time_step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::prelude::Moment;

    #[test]
    fn test_simulate_bb() {
        let bb = BrownianBridge::new();
        let duration = 1.0;
        let time_step = 0.1;
        let (t, x) = bb.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_raw_moment() {
        let bb = BrownianBridge::new();
        let duration = 1.0;
        let time_step = 0.1;
        let traj = bb.duration(duration).unwrap();
        let moment = traj.raw_moment(1, 1000, time_step).unwrap();
        println!("moment: {moment:?}");
    }

    #[test]
    fn test_fpt() {
        let bb = BrownianBridge::new();
        let time_step = 0.1;
        let fpt = bb.fpt((-1.0, 1.0), 1000.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let bb = BrownianBridge::new();
        let time_step = 0.1;
        let ot = bb.occupation_time((-1.0, 1.0), 10.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BrownianBridge>();
    }
}
