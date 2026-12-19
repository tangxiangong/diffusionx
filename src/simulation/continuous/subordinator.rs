//! Subordinator simulation

use crate::{
    FloatExt, SimulationError, XResult, check_duration_time_step, random::stable,
    simulation::prelude::*,
};
use rand::prelude::*;
use rand_distr::{Exp1, uniform::SampleUniform};

fn clock_steps<'a, T: FloatExt + SampleUniform + 'a>(
    alpha: T,
    duration: T,
    step: T,
) -> XResult<Stepper<'a, T>>
where
    Exp1: Distribution<T>,
{
    let mut rng = rand::rng();
    let law = stable::StandardSkewStable::new(alpha)?;
    grid_stepper(T::zero(), duration, step, move |level, _, dt| {
        let jump = law.increment(dt, &mut rng)?;
        let next = level + jump;
        if !next.is_finite() {
            return Err(SimulationError::InvalidParameters("subordinator overflow".into()).into());
        }
        Ok(next)
    })
}

/// alpha-stable subordinator
///
/// # Mathematical Formulation
///
/// Positive S1 stable increments with unit scale at time 1 and skewness 1.
/// The Laplace transform is `exp(-t * s^alpha / cos(pi * alpha / 2))`.
#[derive(Debug, Clone)]
pub struct Subordinator<T: FloatExt = f64> {
    /// The stability index of the subordinator, whose value must be in the range (0, 1).
    alpha: T,
}

impl<T: FloatExt> Subordinator<T> {
    /// Create a new `Subordinator`
    ///
    /// # Arguments
    ///
    /// * `alpha` - The stability index of the subordinator, whose value must be in the range (0, 1).
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Subordinator;
    ///
    /// let subordinator = Subordinator::new(0.5).unwrap();
    /// ```
    pub fn new(alpha: T) -> XResult<Self> {
        if !alpha.is_finite() || alpha <= T::zero() || alpha >= T::one() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `alpha` must be in the range (0, 1), got {alpha:?}."
            ))
            .into());
        }
        Ok(Self { alpha })
    }

    /// Get the stability index
    pub fn get_alpha(&self) -> T {
        self.alpha
    }
}

impl<T: FloatExt + SampleUniform> ContinuousProcess<T> for Subordinator<T>
where
    Exp1: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::Levy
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
        clock_steps(self.alpha, duration, time_step).map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_subordinator(self.alpha, duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;
        stable::StandardSkewStable::new(self.alpha)?.increment(duration, &mut rand::rng())
    }
}

/// Simulate subordinator
///
/// # Arguments
///
/// * `alpha` - The stability index in the open interval (0, 1).
/// * `duration` - The duration
/// * `time_step` - The time step
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::subordinator::simulate_subordinator;
///
/// let (t, x) = simulate_subordinator(0.5, 1.0, 0.1).unwrap();
/// ```
pub fn simulate_subordinator<T: FloatExt + SampleUniform>(
    alpha: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    Exp1: Distribution<T>,
{
    clock_steps(alpha, duration, time_step)?.collect()
}

/// Inverse of the unit-scale S1 subordinator with `0 < alpha < 1`.
/// Invert one forward path using linear interpolation on the operational grid.
#[derive(Debug, Clone)]
pub struct InvSubordinator<T: FloatExt = f64> {
    /// The stability index
    alpha: T,
}

impl<T: FloatExt> InvSubordinator<T> {
    /// Create a new `InvSubordinator`
    ///
    /// # Arguments
    ///
    /// * `alpha` - The stability index in the open interval (0, 1).
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::InvSubordinator;
    ///
    /// let inv_subordinator = InvSubordinator::new(0.5).unwrap();
    /// ```
    pub fn new(alpha: T) -> XResult<Self> {
        if !alpha.is_finite() || alpha <= T::zero() || alpha >= T::one() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `alpha` must be in the range (0, 1), got {alpha:?}"
            ))
            .into());
        }
        Ok(Self { alpha })
    }

    /// Get the stability index
    pub fn get_alpha(&self) -> T {
        self.alpha
    }
}

impl<T: FloatExt + SampleUniform> ContinuousProcess<T> for InvSubordinator<T>
where
    Exp1: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::AugmentedMarkov
    }

    fn start(&self) -> T {
        T::zero()
    }

    fn stepper(
        &self,
        duration: T,
        time_step: T,
        domain: (T, T),
    ) -> XResult<Option<Stepper<'_, T>>> {
        check_duration_time_step(duration, time_step)?;
        if domain.1 <= T::zero() {
            return Ok(Some(Box::new(std::iter::once(Ok((T::zero(), T::zero()))))));
        }
        let limit = domain.1.min(T::max_value());
        let forward = clock_steps(self.alpha, limit, time_step.min(limit))?;
        inverse_steps(forward, duration, time_step, domain.1).map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_invsubordinator(self.alpha, duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        super::displacement(self, duration, time_step)
    }
}

/// Simulate inverse subordinator
///
/// # Arguments
///
/// * `alpha` - The stability index in the open interval (0, 1).
/// * `duration` - The duration
/// * `time_step` - The time step
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::subordinator::simulate_invsubordinator;
///
/// let (t, x) = simulate_invsubordinator(0.5, 1.0, 0.1).unwrap();
/// ```
pub fn simulate_invsubordinator<T: FloatExt + SampleUniform>(
    alpha: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    Exp1: Distribution<T>,
{
    super::path(&InvSubordinator::new(alpha)?, duration, time_step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simulate_subordinator() {
        let subordinator = Subordinator::new(0.5).unwrap();
        let time_step = 0.1;
        let duration = 1.0;
        let (t, x) = subordinator.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_fpt() {
        let subordinator = Subordinator::new(0.5).unwrap();
        let time_step = 0.1;
        let fpt = subordinator.fpt((-1.0, 1.0), 1000.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let subordinator = Subordinator::new(0.5).unwrap();
        let time_step = 0.1;
        let ot = subordinator
            .occupation_time((-1.0, 1.0), 10.0, time_step)
            .unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Subordinator>();
    }

    #[test]
    fn test_inv_subordinator() {
        let alpha = 0.7;
        let duration = 5.0;
        let time_step = 0.1;

        let (inv_times, inv_path) = simulate_invsubordinator(alpha, duration, time_step).unwrap();
        println!("inv_times: {inv_times:?}");
        println!("inv_path: {inv_path:?}");

        // 验证单调性
        assert!(inv_path.windows(2).all(|w| w[0] <= w[1]));

        // 验证边界条件
        assert_eq!(inv_times[0], 0.0);
        assert_eq!(inv_path[0], 0.0);
        assert!(inv_times.last().unwrap() >= &duration);
    }
}
