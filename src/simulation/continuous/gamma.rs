//! Gamma process simulation

use crate::{
    FloatExt, SimulationError, XResult, check_duration_time_step, random::gamma,
    simulation::prelude::*,
};
use rand_distr::{Distribution, Exp1, Open01, StandardNormal};

/// Gamma process
///
/// # Mathematical Formulation
///
/// A Gamma process is a process that is non-negative and has a non-decreasing sample path with a Gamma distribution.
#[derive(Debug, Clone)]
pub struct Gamma<T: FloatExt = f64> {
    /// The shape parameter
    shape: T,
    /// The rate parameter
    rate: T,
}

impl<T: FloatExt> Gamma<T> {
    /// Create a new `Gamma`
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape parameter.
    /// * `rate` - The rate parameter.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Gamma;
    ///
    /// let gamma = Gamma::new(0.5, 1.0).unwrap();
    /// ```
    pub fn new(shape: T, rate: T) -> XResult<Self> {
        if !shape.is_finite() || shape <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `shape` must be positive, got {shape:?}"
            ))
            .into());
        }
        if !rate.is_finite() || rate <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `rate` must be positive, got {rate:?}"
            ))
            .into());
        }
        Ok(Self { shape, rate })
    }

    /// Get the shape parameter
    pub fn get_shape(&self) -> T {
        self.shape
    }

    /// Get the rate parameter
    pub fn get_rate(&self) -> T {
        self.rate
    }
}

impl<T: FloatExt> ContinuousProcess<T> for Gamma<T>
where
    StandardNormal: Distribution<T>,
    Exp1: Distribution<T>,
    Open01: Distribution<T>,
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
        let scale = T::one() / self.rate;
        let mut rng = rand::rng();
        let law = move |dt| {
            rand_distr::Gamma::new(self.shape * dt, scale)
                .map_err(|e| SimulationError::InvalidParameters(e.to_string()))
        };
        let distribution = law(time_step)?;
        grid_stepper(self.start(), duration, time_step, move |x, _, dt| {
            let jump = if dt == time_step {
                distribution.sample(&mut rng)
            } else {
                law(dt)?.sample(&mut rng)
            };
            Ok(x + jump)
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_gamma(self.shape, self.rate, duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;

        let scale = T::one() / self.rate;
        gamma::rand(self.shape * duration, scale)
    }
}

/// Simulate Gamma process
///
/// # Arguments
///
/// * `shape` - The shape parameter.
/// * `rate` - The rate parameter.
/// * `duration` - The duration of the trajectory.
/// * `time_step` - The time step of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::gamma::simulate_gamma;
///
/// let shape = 0.5;
/// let rate = 1.0;
/// let duration = 1.0;
/// let time_step = 0.1;
/// let (t, x) = simulate_gamma(shape, rate, duration, time_step).unwrap();
/// ```
pub fn simulate_gamma<T: FloatExt>(
    shape: T,
    rate: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
    Exp1: Distribution<T>,
    Open01: Distribution<T>,
{
    super::path(&Gamma::new(shape, rate)?, duration, time_step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simulate_gamma() {
        let gamma = Gamma::new(0.5, 1.0).unwrap();
        let time_step = 0.1;
        let duration = 1.0;
        let (t, x) = gamma.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_displacement_scales_shape_by_elapsed_time() {
        let gamma = Gamma::new(1000.0, 1000.0).unwrap();
        let displacement = gamma.displacement(1.0, 0.1).unwrap();
        assert!(
            displacement < 2.0,
            "displacement should be O(shape / rate * duration), got {displacement}"
        );
    }

    #[test]
    fn test_fpt() {
        let gamma = Gamma::new(0.5, 1.0).unwrap();
        let time_step = 0.1;
        let fpt = gamma.fpt((-1.0, 1.0), 1000.0, time_step).unwrap().unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let gamma = Gamma::new(0.5, 1.0).unwrap();
        let time_step = 0.1;
        let ot = gamma.occupation_time((-1.0, 1.0), 10.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Gamma>();
    }
}
