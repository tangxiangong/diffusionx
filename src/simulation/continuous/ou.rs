//! Ornstein-Uhlenbeck process simulation

use crate::{
    FloatExt, SimulationError, XResult, check_duration_time_step, random::normal,
    simulation::prelude::*,
};
use rand_distr::{Distribution, StandardNormal};

/// Ornstein-Uhlenbeck process.
///
/// $$dX(t) = -\theta X(t)\,dt + \sigma\,dW(t),\qquad X(0)=x_0.$$
///
/// where \(W(t)\) is the Wiener process, also called Brownian motion.
#[derive(Debug, Clone)]
pub struct OrnsteinUhlenbeck<T: FloatExt = f64> {
    /// The parameter controlling the strength of mean reversion.
    theta: T,
    /// The diffusion coefficient controlling the noise intensity.
    sigma: T,
    /// The starting position.
    start_position: T,
}

impl<T: FloatExt> Default for OrnsteinUhlenbeck<T> {
    fn default() -> Self {
        Self {
            theta: T::one(),
            sigma: T::one(),
            start_position: T::zero(),
        }
    }
}

impl<T: FloatExt> OrnsteinUhlenbeck<T> {
    /// Create a new `OrnsteinUhlenbeck`
    ///
    /// # Arguments
    ///
    /// * `theta` - The parameter controlling the strength of mean reversion.
    /// * `sigma` - The diffusion coefficient controlling the noise intensity.
    /// * `start_position` - The initial position x0 of the process.
    ///
    /// Returns an error if any parameter is non-finite.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::ou::OrnsteinUhlenbeck;
    ///
    /// let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
    /// ```
    pub fn new(theta: T, sigma: T, start_position: T) -> XResult<Self> {
        if !theta.is_finite() || !sigma.is_finite() || !start_position.is_finite() {
            return Err(
                SimulationError::InvalidParameters("OU parameters must be finite".into()).into(),
            );
        }
        Ok(Self {
            theta,
            sigma,
            start_position,
        })
    }

    /// Get the starting position
    pub fn get_start_position(&self) -> T {
        self.start_position
    }

    /// Get the parameter controlling the strength of mean reversion
    pub fn get_theta(&self) -> T {
        self.theta
    }

    /// Get the diffusion coefficient
    pub fn get_sigma(&self) -> T {
        self.sigma
    }
}

impl<T: FloatExt> ContinuousProcess<T> for OrnsteinUhlenbeck<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        if self.theta == T::zero() {
            ProcessKind::Levy
        } else {
            ProcessKind::Markov
        }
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
        let params = ou_step_params(self.theta, self.sigma, time_step);
        grid_stepper(self.start(), duration, time_step, move |x, _, dt| {
            let (decay, sigma) = if dt == time_step {
                params
            } else {
                ou_step_params(self.theta, self.sigma, dt)
            };
            Ok(x * decay + sigma * normal::standard_rand_with_rng::<T, _>(&mut rng))
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_ou(
            self.theta,
            self.sigma,
            self.start_position,
            duration,
            time_step,
        )
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;

        let (decay, std_dev) = ou_step_params(self.theta, self.sigma, duration);
        let current_x = self.start_position * decay + std_dev * normal::standard_rand::<T>();
        Ok(current_x - self.start_position)
    }
}

/// Returns the decay factor and noise standard deviation over one interval.
#[inline]
pub(crate) fn ou_step_params<T: FloatExt>(theta: T, sigma: T, dt: T) -> (T, T) {
    let exponent = -theta * dt;
    if exponent == T::zero() {
        return (T::one(), sigma.abs() * dt.sqrt());
    }

    let two = T::from(2).unwrap();
    let decay = exponent.exp();
    // Scale the standard deviation, avoiding overflow in sigma² and 2*theta.
    let variance = -(two * exponent).exp_m1() / theta / two;
    (decay, sigma.abs() * variance.sqrt())
}

/// Simulate the Ornstein-Uhlenbeck process.
///
/// # Mathematical Formulation
///
/// $$dX(t) = -\theta X(t)\,dt + \sigma\,dW(t),\qquad X(0)=x_0.$$
///
/// where \(W(t)\) is the Wiener process, also called Brownian motion.
///
/// # Arguments
///
/// * `theta` - The drift coefficient.
/// * `sigma` - The diffusion coefficient.
/// * `start_position` - The starting position.
/// * `duration` - The duration.
/// * `time_step` - The time step.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::ou::simulate_ou;
///
/// let (t, x) = simulate_ou(1.0, 1.0, 0.0, 1.0, 0.01).unwrap();
/// ```
pub fn simulate_ou<T: FloatExt>(
    theta: T,
    sigma: T,
    start_position: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    super::path(
        &OrnsteinUhlenbeck::new(theta, sigma, start_position)?,
        duration,
        time_step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ou_noise_scale_stays_finite_for_large_coefficients() {
        let (_, scale) = ou_step_params(1e300_f64, 1e200, 1.);
        assert!((scale / 1e50 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
        assert!(OrnsteinUhlenbeck::new(1., f64::NAN, 0.).is_err());
    }

    #[test]
    fn test_simulate_ou() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let (t, x) = ou.simulate(1.0, 0.01).unwrap();
        assert_eq!(t.len(), x.len());
        assert!(t.last().unwrap() <= &1.0);
    }

    #[test]
    fn test_mean() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let _mean = ou.mean(1.0, 1000, 0.01).unwrap();
    }

    #[test]
    fn test_msd() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let msd = ou.msd(1.0, 1000, 0.01).unwrap();
        assert!(msd > 0.0);
    }

    #[test]
    fn test_raw_moment() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let _raw_moment = ou.raw_moment(1.0, 1, 1000, 0.01).unwrap();
    }

    #[test]
    fn test_central_moment() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let central_moment = ou.central_moment(1.0, 2, 1000, 0.01).unwrap();
        assert!(central_moment > 0.0);
    }

    #[test]
    fn test_fpt() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let _fpt = ou.fpt((-1.0, 1.0), 10.0, 0.01).unwrap();
    }

    #[test]
    fn test_occupation_time() {
        let ou = OrnsteinUhlenbeck::new(1.0, 1.0, 0.0).unwrap();
        let occupation_time = ou.occupation_time((-1.0, 1.0), 1.0, 0.01).unwrap();
        assert!((0.0..=1.0).contains(&occupation_time));
    }
}
