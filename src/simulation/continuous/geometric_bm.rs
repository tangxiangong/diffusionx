//! Geometric Brownian motion simulation

use crate::{FloatExt, SimulationError, XResult, check_duration_time_step, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// Geometric Brownian motion.
///
/// The process solves
///
/// $$dX(t) = \mu X(t)\,dt + \sigma X(t)\,dW(t),$$
///
/// with explicit solution
///
/// $$X(t) = X(0)\exp\left((\mu-\tfrac{1}{2}\sigma^2)t+\sigma W(t)\right).$$
///
/// Zero is absorbing. For a nonzero start the sampler evolves the log magnitude
/// and returns an error if the position cannot be represented without losing its sign.
#[derive(Debug, Clone)]
pub struct GeometricBm<T: FloatExt = f64> {
    /// The starting position
    start_position: T,
    /// The percentage drift
    mu: T,
    /// The percentage volatility
    sigma: T,
}

impl<T: FloatExt> Default for GeometricBm<T> {
    fn default() -> Self {
        Self {
            start_position: T::zero(),
            mu: T::zero(),
            sigma: T::one(),
        }
    }
}

impl<T: FloatExt> GeometricBm<T> {
    /// Create a new `GeometricBm`
    ///
    /// # Arguments
    ///
    /// * `start_position` - The starting position.
    /// * `mu` - The percentage drift.
    /// * `sigma` - The percentage volatility.
    ///
    /// Returns an error for non-finite inputs or nonpositive volatility.
    pub fn new(start_position: T, mu: T, sigma: T) -> XResult<Self> {
        if !start_position.is_finite() || !mu.is_finite() {
            return Err(SimulationError::InvalidParameters(
                "geometric Brownian motion requires a finite start and drift".into(),
            )
            .into());
        }
        if !sigma.is_finite() || sigma <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The percentage volatility `sigma` must be positive, got {sigma:?}"
            ))
            .into());
        }
        Ok(Self {
            start_position,
            mu,
            sigma,
        })
    }

    /// Get the starting position
    pub fn get_start_position(&self) -> T {
        self.start_position
    }

    /// Get the percentage drift
    pub fn get_mu(&self) -> T {
        self.mu
    }

    /// Get the percentage volatility
    pub fn get_sigma(&self) -> T {
        self.sigma
    }
}

impl<T: FloatExt> ContinuousProcess<T> for GeometricBm<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::Markov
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
        if self.start() == T::zero() {
            return grid_stepper(self.start(), duration, time_step, |x, _, _| Ok(x)).map(Some);
        }
        let mut rng = rand::rng();
        let mut log_abs = self.start().abs().ln();
        let sign = self.start().signum();
        grid_stepper(self.start(), duration, time_step, move |_, _, dt| {
            let sigma = self.sigma * dt.sqrt();
            log_abs += self.mu * dt - sigma * sigma / T::from(2).unwrap()
                + sigma * StandardNormal.sample(&mut rng);
            let magnitude = log_abs.exp();
            if magnitude == T::zero() {
                return Err(SimulationError::InvalidParameters(
                    "geometric Brownian motion underflow".into(),
                )
                .into());
            }
            Ok(sign * magnitude)
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_gbm(
            self.start_position,
            self.mu,
            self.sigma,
            duration,
            time_step,
        )
    }

    fn end(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;
        // The transition is exact at any horizon. Reconstructing a small
        // terminal value from start + displacement could round it to zero.
        let (_, x) = super::steps(self, duration, duration)?
            .nth(1)
            .ok_or(SimulationError::Unknown)??;
        Ok(x)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        Ok(self.end(duration, time_step)? - self.start())
    }
}

/// Simulate geometric Brownian motion.
///
/// The generated path uses the exact representation
///
/// $$X(t) = X(0)\exp\left((\mu-\tfrac{1}{2}\sigma^2)t+\sigma W(t)\right).$$
///
/// # Arguments
///
/// * `start_position` - The starting position.
/// * `mu` - The percentage drift.
/// * `sigma` - The percentage volatility.
/// * `duration` - The duration.
/// * `time_step` - The time step.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::geometric_bm::simulate_gbm;
///
/// let start_position = 10.0;
/// let mu = 1.0;
/// let sigma = 1.0;
/// let time_step = 0.1;
/// let duration = 1.0;
/// let (t, x) = simulate_gbm(start_position, mu, sigma, duration, time_step).unwrap();
/// ```
pub fn simulate_gbm<T: FloatExt>(
    start_position: T,
    mu: T,
    sigma: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(
        &GeometricBm::new(start_position, mu, sigma)?,
        duration,
        time_step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::prelude::Moment;

    #[test]
    fn extreme_drift_preserves_the_sign_or_reports_range_loss() -> XResult<()> {
        let zero = GeometricBm::new(0., 1000., 1e-12)?;
        assert_eq!(zero.fpt((-1., 1.), 1., 1.)?, None);
        let decay = GeometricBm::new(1., -1000., 1e-12)?;
        assert!(decay.end(0.1, 0.1)? > 0.);
        assert!(decay.fpt((0., 2.), 1., 1.).is_err());
        for x in [1e-300_f64, -1e-300] {
            let growth = GeometricBm::new(x, 800., 1e-12)?;
            let expected = (x.abs().ln() + 800.).exp().copysign(x);
            assert!((growth.end(1., 1.)? / expected - 1.).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn test_simulate_gbm() {
        let gbm = GeometricBm::new(10.0, 1.0, 1.0).unwrap();
        let duration = 1.0;
        let time_step = 0.1;
        let (t, x) = gbm.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_raw_moment() {
        let gbm = GeometricBm::new(10.0, 1.0, 1.0).unwrap();
        let duration = 1.0;
        let time_step = 0.1;
        let traj = gbm.duration(duration).unwrap();
        let moment = traj.raw_moment(1, 1000, time_step).unwrap();
        println!("moment: {moment:?}");
    }

    #[test]
    fn test_displacement_is_terminal_change() {
        let gbm = GeometricBm::new(10.0f64, 0.0, 1e-12).unwrap();
        let displacement = gbm.displacement(1.0, 0.1).unwrap();
        assert!(
            displacement.abs() < 1e-6,
            "displacement should be terminal change, got {displacement}"
        );
    }

    #[test]
    fn test_fpt() {
        let gbm = GeometricBm::new(10.0, 1.0, 1.0).unwrap();
        let time_step = 0.1;
        let fpt = gbm.fpt((-1.0, 1.0), 1000.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let gbm = GeometricBm::new(10.0, 1.0, 1.0).unwrap();
        let time_step = 0.1;
        let ot = gbm.occupation_time((-1.0, 1.0), 10.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GeometricBm>();
    }
}
