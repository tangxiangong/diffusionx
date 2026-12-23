use crate::{FloatExt, SimulationError, XResult, random::stable, simulation::prelude::*};
use rand::prelude::*;
use rand_distr::{Exp1, uniform::SampleUniform};

/// Lévy walk
///
/// # Mathematical Formulation
///
/// A Lévy walk is a random walk model where the walker moves with a constant velocity
/// between turning points. At each turning point, the walker randomly chooses a new
/// direction and a new flight time \(\tau\) from a heavy-tailed distribution
/// \(\psi(\tau) \sim \tau^{-1-\alpha}\), with \(0 < \alpha < 1\).
/// The flight length is proportional to the flight time,
/// \(l = v\tau\), where \(v\) is the constant velocity.
/// At alpha = 1 the flight time is exponential with unit rate.
#[derive(Clone, Debug)]
pub struct LevyWalk<T: FloatExt = f64> {
    /// The waiting time distribution exponent
    alpha: T,
    /// The velocity
    velocity: T,
    /// The starting position
    start_position: T,
}

impl<T: FloatExt> Default for LevyWalk<T> {
    fn default() -> Self {
        Self {
            alpha: T::one(),
            velocity: T::one(),
            start_position: T::zero(),
        }
    }
}

impl<T: FloatExt> LevyWalk<T> {
    /// Create a new `LevyWalk`
    ///
    /// # Arguments
    ///
    /// * `alpha` - The alpha of the Levy walk.
    /// * `velocity` - The velocity of the Levy walk.
    /// * `start_position` - The starting position of the Levy walk.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::LevyWalk;
    ///
    /// let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
    /// ```
    pub fn new(alpha: T, velocity: T, start_position: T) -> XResult<Self> {
        if !alpha.is_finite() || alpha <= T::zero() || alpha > T::one() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `alpha` must be between 0 and 1, got {alpha:?}"
            ))
            .into());
        }
        if !velocity.is_finite() || velocity <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `velocity` must be positive, got {velocity:?}"
            ))
            .into());
        }
        Ok(Self {
            alpha,
            velocity,
            start_position,
        })
    }

    /// Get the waiting time distribution exponent
    pub fn get_alpha(&self) -> T {
        self.alpha
    }

    /// Get the velocity
    pub fn get_velocity(&self) -> T {
        self.velocity
    }

    /// Get the starting position
    pub fn get_start_position(&self) -> T {
        self.start_position
    }

    /// Return the turn times and positions after `num_step` flights, including
    /// the initial state. Zero steps and unrepresentable flight times return errors.
    ///
    /// # Arguments
    ///
    /// * `num_step` - The number of flights.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::{continuous::LevyWalk, prelude::*};
    ///
    /// let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
    /// let (t, x) = levy_walk.simulate_with_step(10).unwrap();
    /// ```
    pub fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<T>, Vec<T>)>
    where
        T: SampleUniform,
        Exp1: Distribution<T>,
    {
        simulate_levy_walk_with_step(self.alpha, self.velocity, num_step, self.start_position)
    }

    /// Simulate the Lévy walk with duration
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    pub fn simulate_with_duration(&self, duration: T) -> XResult<(Vec<T>, Vec<T>)>
    where
        T: SampleUniform,
        Exp1: Distribution<T>,
    {
        simulate_levy_walk_with_duration(self.alpha, self.velocity, duration, self.start_position)
    }
}

// Flight durations and independent direction choices are sampled once per turn.
fn flights<T: FloatExt + SampleUniform>(
    alpha: T,
    velocity: T,
) -> XResult<impl FnMut() -> XResult<(T, T)>>
where
    Exp1: Distribution<T>,
{
    let waiting = if alpha == T::one() {
        None
    } else {
        Some(stable::StandardSkewStable::new(alpha)?)
    };
    let mut rng = rand::rng();
    Ok(move || {
        let wait = match waiting {
            Some(law) => law.sample(&mut rng),
            None => Exp1.sample(&mut rng),
        };
        if wait.is_nan() || wait <= T::zero() {
            return Err(SimulationError::InvalidTimeStep("nonpositive flight time".into()).into());
        }
        let direction = if rng.random_bool(0.5) {
            velocity
        } else {
            -velocity
        };
        Ok((wait, direction))
    })
}

impl<T: FloatExt + SampleUniform> ContinuousProcess<T> for LevyWalk<T>
where
    Exp1: Distribution<T>,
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
        let mut next = flights(self.alpha, self.velocity)?;
        let mut flight = T::zero();
        let mut velocity = T::zero();
        grid_stepper(self.start(), duration, time_step, move |mut x, _, dt| {
            let mut remaining = dt;
            while remaining > T::zero() {
                if flight <= T::zero() {
                    (flight, velocity) = next()?;
                }
                let span = remaining.min(flight);
                if remaining - span == remaining {
                    return Err(SimulationError::InvalidTimeStep(
                        "flight time cannot advance the observation interval".into(),
                    )
                    .into());
                }
                x += velocity * span;
                remaining = remaining - span;
                flight = flight - span;
            }
            Ok(x)
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        super::path(self, duration, time_step)
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        crate::check_duration_time_step(duration, time_step)?;
        let mut next = flights(self.alpha, self.velocity)?;
        let mut elapsed = T::zero();
        let mut dx = T::zero();
        while elapsed < duration {
            let (wait, v) = next()?;
            let end = (elapsed + wait).min(duration);
            if end <= elapsed {
                return Err(
                    SimulationError::InvalidTimeStep("flight time cannot advance".into()).into(),
                );
            }
            dx += v * (end - elapsed);
            elapsed = end;
        }
        Ok(dx)
    }
}

/// Simulate the Lévy walk with step
///
/// # Arguments
///
/// * `alpha` - The waiting time distribution exponent.
/// * `velocity` - The velocity.
/// * `num_step` - The number of steps.
/// * `start_position` - The starting position.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::levy_walk::simulate_levy_walk_with_step;
///
/// let (t, x) = simulate_levy_walk_with_step(0.5, 1.0, 1000, 0.0).unwrap();
/// ```
pub fn simulate_levy_walk_with_step<T: FloatExt + SampleUniform>(
    alpha: T,
    velocity: T,
    num_step: usize,
    start_position: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    Exp1: Distribution<T>,
{
    LevyWalk::new(alpha, velocity, start_position)?;
    if num_step == 0 {
        return Err(SimulationError::InvalidParameters("num_step must be positive".into()).into());
    }
    let mut next = flights(alpha, velocity)?;
    let mut times = vec![T::zero()];
    let mut positions = vec![start_position];
    let mut t = T::zero();
    let mut x = start_position;
    for _ in 0..num_step {
        let (wait, v) = next()?;
        let end = t + wait;
        if !end.is_finite() || end <= t {
            return Err(
                SimulationError::InvalidTimeStep("flight time cannot advance".into()).into(),
            );
        }
        x += v * wait;
        t = end;
        times.push(t);
        positions.push(x);
    }
    Ok((times, positions))
}

/// Simulate the Lévy walk with duration
///
/// # Arguments
///
/// * `alpha` - The waiting time distribution exponent.
/// * `velocity` - The velocity.
/// * `duration` - The duration.
/// * `start_position` - The starting position.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::levy_walk::simulate_levy_walk_with_duration;
///
/// let (t, x) = simulate_levy_walk_with_duration(0.5, 1.0, 10.0, 0.0).unwrap();
/// ```
pub fn simulate_levy_walk_with_duration<T: FloatExt + SampleUniform>(
    alpha: T,
    velocity: T,
    duration: T,
    start_position: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    Exp1: Distribution<T>,
{
    LevyWalk::new(alpha, velocity, start_position)?;
    check_horizon(duration)?;
    let mut next = flights(alpha, velocity)?;
    let mut times = vec![T::zero()];
    let mut positions = vec![start_position];
    let mut t = T::zero();
    let mut x = start_position;
    while t < duration {
        let (wait, v) = next()?;
        let end = (t + wait).min(duration);
        if end <= t {
            return Err(
                SimulationError::InvalidTimeStep("flight time cannot advance".into()).into(),
            );
        }
        x += v * (end - t);
        t = end;
        times.push(t);
        positions.push(x);
    }
    Ok((times, positions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simulate_levy_walk_with_step() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let (t, x) = levy_walk.simulate_with_step(1000).unwrap();
        assert_eq!(t.len(), 1001);
        assert_eq!(x.len(), 1001);
    }

    #[test]
    fn test_simulate_levy_walk_with_duration() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let (_t, _x) = levy_walk.simulate_with_duration(10.0).unwrap();
    }

    #[test]
    fn test_mean() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let _mean = levy_walk.mean(1.0, 1000, 0.1).unwrap();
    }

    #[test]
    fn test_msd() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let _msd = levy_walk.msd(1.0, 1000, 0.1).unwrap();
    }

    #[test]
    fn test_raw_moment() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let _moment = levy_walk.raw_moment(1.0, 1, 1000, 0.1).unwrap();
    }

    #[test]
    fn test_central_moment() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let _moment = levy_walk.central_moment(1.0, 2, 1000, 0.1).unwrap();
    }

    #[test]
    fn test_fpt() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let _fpt = levy_walk.fpt((-1.0, 1.0), 1000.0, 0.1).unwrap();
    }

    #[test]
    fn test_occupation_time() {
        let levy_walk = LevyWalk::new(0.5, 1.0, 0.0).unwrap();
        let ot = levy_walk.occupation_time((-1.0, 1.0), 1000.0, 0.1).unwrap();
        assert!((0.0..=1000.0).contains(&ot));
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LevyWalk>();
    }
}
