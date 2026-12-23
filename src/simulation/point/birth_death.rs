//! Birth-death process simulation

use super::EventProcess;
use crate::{RealExt, SimulationError, XResult, random::exponential, simulation::prelude::*};
use rand::RngExt;
use rand_distr::{Distribution, Exp1};

/// Birth-death process.
///
/// # Mathematical Formulation
///
/// A birth-death process tracks a population whose state increases by one at
/// birth events and decreases by one at death events. At zero, the only
/// possible transition is a birth at rate λ. Above zero the rates are λ and μ.
#[derive(Debug, Clone)]
pub struct BirthDeath<T: FloatExt = f64, X: RealExt = T> {
    /// The rate of birth
    lambda: T,
    /// The rate of death
    mu: T,
    _marker: std::marker::PhantomData<X>,
}

impl<T: FloatExt, X: RealExt> BirthDeath<T, X> {
    /// Create a new `BirthDeath`
    ///
    /// # Arguments
    ///
    /// * `lambda` - The rate of birth.
    /// * `mu` - The rate of death.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::point::BirthDeath;
    ///
    /// let birth_death = BirthDeath::new(1.0, 1.0).unwrap();
    /// ```
    pub fn new(lambda: T, mu: T) -> XResult<Self> {
        if !lambda.is_finite() || lambda <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `lambda` must be greater than 0, got {lambda:?}"
            ))
            .into());
        }
        if !mu.is_finite() || mu <= T::zero() || !(lambda + mu).is_finite() {
            return Err(SimulationError::InvalidParameters(format!(
                "Expected positive mu and finite total rate, got {mu:?}"
            ))
            .into());
        }
        Ok(Self {
            lambda,
            mu,
            _marker: std::marker::PhantomData,
        })
    }

    /// Get the rate of birth
    pub fn get_lambda(&self) -> T {
        self.lambda
    }

    /// Get the rate of death
    pub fn get_mu(&self) -> T {
        self.mu
    }
}

impl<T: FloatExt, X: RealExt + std::ops::Neg<Output = X>> EventProcess<T, X> for BirthDeath<T, X>
where
    Exp1: Distribution<T>,
{
    fn next_event(&self, state: X, rng: &mut rand::rngs::ThreadRng) -> XResult<(T, X)> {
        if state == X::zero() {
            return Ok((
                exponential::standard_rand_with_rng::<T, _>(rng) / self.lambda,
                X::one(),
            ));
        }
        let rate = self.lambda + self.mu;
        let wait = exponential::standard_rand_with_rng::<T, _>(rng) / rate;
        let jump = if rng.random_bool((self.lambda / rate).to_f64().unwrap()) {
            X::one()
        } else {
            -X::one()
        };
        Ok((wait, jump))
    }
}

impl<T: FloatExt, X: RealExt + std::ops::Neg<Output = X>> PointProcess<T, X> for BirthDeath<T, X>
where
    Exp1: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::Markov
    }

    fn start(&self) -> X {
        X::zero()
    }

    fn simulate_with_duration(&self, duration: T) -> XResult<(Vec<T>, Vec<X>)> {
        self.path(duration)
    }

    fn event_stepper(&self, duration: T) -> XResult<Option<Stepper<'_, T, X>>> {
        self.events(duration).map(Some)
    }

    /// Simulate the birth-death process with a given number of events.
    ///
    /// # Arguments
    ///
    /// * `num_step` - The number of birth or death events.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::{point::BirthDeath, prelude::*};
    ///
    /// let birth_death = BirthDeath::new(1.0, 1.0).unwrap();
    /// let (t, x) = birth_death.simulate_with_step(100).unwrap();
    /// ```
    fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<T>, Vec<X>)> {
        simulate_birth_death_with_step(self.lambda, self.mu, num_step)
    }
}

/// Simulate the birth-death process with a given number of events.
///
/// # Arguments
///
/// * `lambda` - The rate of birth.
/// * `mu` - The rate of death.
/// * `num_step` - The number of birth or death events.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::point::birth_death::simulate_birth_death_with_step;
///
/// let (t, x) = simulate_birth_death_with_step(1.0, 1.0, 100).unwrap();
/// ```
pub fn simulate_birth_death_with_step<T: FloatExt, X: RealExt + std::ops::Neg<Output = X>>(
    lambda: T,
    mu: T,
    num_step: usize,
) -> XResult<(Vec<T>, Vec<X>)>
where
    Exp1: Distribution<T>,
{
    if num_step == 0 {
        return Err(SimulationError::InvalidParameters("num_step must be positive".into()).into());
    }
    let process = BirthDeath::new(lambda, mu)?;
    let mut t = T::zero();
    let mut x = X::zero();
    let mut times = vec![t];
    let mut states = vec![x];
    let mut rng = rand::rng();
    for _ in 0..num_step {
        let (wait, jump) = process.next_event(x, &mut rng)?;
        let next = t + wait;
        if !next.is_finite() || next <= t {
            return Err(
                SimulationError::InvalidTimeStep("event time cannot advance".into()).into(),
            );
        }
        t = next;
        x = crate::simulation::basic::add_jump(x, jump)?;
        times.push(t);
        states.push(x);
    }
    Ok((times, states))
}

/// Simulate the birth-death process up to a fixed duration.
///
/// # Arguments
///
/// * `lambda` - The rate of birth.
/// * `mu` - The rate of death.
/// * `duration` - The duration of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::point::birth_death::simulate_birth_death_with_duration;
///
/// let (t, x) = simulate_birth_death_with_duration(1.0, 1.0, 100.0).unwrap();
/// ```
pub fn simulate_birth_death_with_duration<T: FloatExt, X: RealExt + std::ops::Neg<Output = X>>(
    lambda: T,
    mu: T,
    duration: T,
) -> XResult<(Vec<T>, Vec<X>)>
where
    Exp1: Distribution<T>,
{
    BirthDeath::new(lambda, mu)?.simulate_with_duration(duration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn population_can_only_increase_from_zero() {
        let process = BirthDeath::<f64, i32>::new(1., 100.).unwrap();
        assert_eq!(process.process_kind(), ProcessKind::Markov);
        let (_, states) = process.simulate_with_step(1000).unwrap();
        for pair in states.windows(2) {
            assert_eq!((pair[1] - pair[0]).abs(), 1);
            assert!(pair[1] >= 0);
            if pair[0] == 0 {
                assert_eq!(pair[1], 1);
            }
        }
    }

    #[test]
    fn test_fpt() {
        let birth_death = BirthDeath::new(1.0, 1.0).unwrap();
        let fpt = birth_death.fpt((0.0, 1.0), 100.0).unwrap();
        assert!(fpt.is_some());
    }

    #[test]
    fn test_occupation_time() {
        let birth_death = BirthDeath::new(1.0, 1.0).unwrap();
        let ot = birth_death.occupation_time((0.0, 1.0), 100.0).unwrap();
        assert!(ot > 0.0);
    }

    #[test]
    fn test_raw_moment() {
        let birth_death: BirthDeath<_, i32> = BirthDeath::new(1.0, 1.0).unwrap();
        let _moment = birth_death.raw_moment(100.0, 1, 100).unwrap();
        // assert!(moment > 0.0);
    }

    #[test]
    fn test_central_moment() {
        let birth_death: BirthDeath<_, i32> = BirthDeath::new(1.0, 1.0).unwrap();
        let _moment = birth_death.central_moment(100.0, 1, 100).unwrap();
        // assert!(moment > 0.0);
    }

    #[test]
    fn test_simulate_with_step() {
        let birth_death: BirthDeath<_, i32> = BirthDeath::new(1.0, 1.0).unwrap();
        let (t, x) = birth_death.simulate_with_step(100).unwrap();
        assert!(t.len() == 101);
        assert!(x.len() == 101);
    }

    #[test]
    fn test_simulate_with_duration() {
        let birth_death: BirthDeath<_, i32> = BirthDeath::new(1.0, 1.0).unwrap();
        let (t, _) = birth_death.simulate_with_duration(100.0).unwrap();
        assert!(*t.last().unwrap() <= 100.0);
    }
}
