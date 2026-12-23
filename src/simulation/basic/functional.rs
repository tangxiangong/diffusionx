//! Functional distribution of stochastic processes
//!
//! - First passage time [FirstPassageTime]
//! - Occupation time [OccupationTime]

use crate::{
    FloatExt, RealExt, SimulationError, XResult,
    simulation::prelude::{ContinuousProcess, PointProcess, ProcessKind, Stepper, grid_stepper},
};
use rayon::prelude::*;

/// First passage time
#[derive(Debug, Clone)]
pub struct FirstPassageTime<'a, SP, T: RealExt = f64> {
    /// The stochastic process
    sp: &'a SP,
    /// The domain that the first passage time is interested in
    domain: (T, T),
}

impl<'a, SP: Send + Sync, T: RealExt> FirstPassageTime<'a, SP, T> {
    /// Create a new first passage time
    ///
    /// # Arguments
    ///
    /// * `sp` - The stochastic process.
    /// * `domain` - The domain that the first passage time is interested in.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::FirstPassageTime;
    ///
    /// let sp = Bm::default();
    /// let fpt = FirstPassageTime::new(&sp, (0.0, 1.0)).unwrap();
    /// ```
    pub fn new(sp: &'a SP, domain: (T, T)) -> XResult<Self> {
        check_domain(domain)?;
        Ok(Self { sp, domain })
    }
}

impl<'a, SP: ContinuousProcess<T>, T: FloatExt> FirstPassageTime<'a, SP, T> {
    /// Return the first observed exit on one trajectory, including both endpoints.
    ///
    /// A supplied stepper takes priority over the default for the process kind.
    /// Invalid times and sampler failures return errors.
    ///
    /// # Arguments
    ///
    /// * `max_duration` - The maximum duration of the simulation. If the first passage time is not achieved within the maximum duration, the function will return `None`.
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::FirstPassageTime;
    ///
    /// let sp = Bm::default();
    /// let fpt = FirstPassageTime::new(&sp, (0.0, 1.0)).unwrap();
    /// let result = fpt.simulate(1000.0, 0.1).unwrap();
    /// ```
    pub fn simulate(&self, max_duration: T, time_step: T) -> XResult<Option<T>> {
        crate::check_duration_time_step(max_duration, time_step)?;
        let samples =
            continuous_samples(self.sp, self.domain, max_duration, time_step, max_duration)?;
        first_exit(self.domain, max_duration, samples)
    }

    /// Estimate the raw moment of the capped first exit time.
    ///
    /// Each particle contributes its first observed exit time or `max_duration`
    /// if it never exits. A valid sample always returns `Some` (even with no exits).
    /// Invalid parameters, sampling failures and non-finite moment estimates
    /// (including a negative power at zero) return an error.
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `max_duration` - The maximum duration of the simulation.
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::FirstPassageTime;
    ///
    /// let sp = Bm::default();
    /// let fpt = FirstPassageTime::new(&sp, (0.0, 1.0)).unwrap();
    /// let result = fpt.raw_moment(1, 1000, 1000.0, 0.1).unwrap();
    /// ```
    pub fn raw_moment(
        &self,
        order: i32,
        particles: usize,
        max_duration: T,
        time_step: T,
    ) -> XResult<Option<T>> {
        crate::check_duration_time_step(max_duration, time_step)?;
        passage_moment(order, particles, false, || {
            Ok(self
                .simulate(max_duration, time_step)?
                .unwrap_or(max_duration))
        })
    }

    /// Estimate the central moment of the capped first exit time.
    ///
    /// Each particle contributes its first observed exit time or `max_duration`
    /// if it never exits. A valid sample always returns `Some` (even with no exits).
    /// Invalid parameters, sampling failures and non-finite moment estimates
    /// (including a negative power at zero) return an error.
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `max_duration` - The maximum duration of the simulation.
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::FirstPassageTime;
    ///
    /// let sp = Bm::default();
    /// let fpt = FirstPassageTime::new(&sp, (0.0, 1.0)).unwrap();
    /// let result = fpt.central_moment(1, 1000, 1000.0, 0.1).unwrap();
    /// ```
    pub fn central_moment(
        &self,
        order: i32,
        particles: usize,
        max_duration: T,
        time_step: T,
    ) -> XResult<Option<T>> {
        crate::check_duration_time_step(max_duration, time_step)?;
        passage_moment(order, particles, true, || {
            Ok(self
                .simulate(max_duration, time_step)?
                .unwrap_or(max_duration))
        })
    }
}

/// Occupation time
#[derive(Debug, Clone)]
pub struct OccupationTime<'a, SP, T: FloatExt = f64, X: RealExt = T> {
    /// The stochastic process
    sp: &'a SP,
    /// The domain that the occupation time is interested in
    domain: (X, X),
    /// The duration of the simulation
    duration: T,
}

impl<'a, SP: Send + Sync, T: FloatExt, X: RealExt> OccupationTime<'a, SP, T, X> {
    /// Create a new occupation time
    ///
    /// # Arguments
    ///
    /// * `sp` - The stochastic process.
    /// * `domain` - The domain that the occupation time is interested in.
    /// * `duration` - The duration of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::OccupationTime;
    ///
    /// let sp = Bm::default();
    /// let ot = OccupationTime::new(&sp, (0.0, 1.0), 1000.0).unwrap();
    /// ```
    pub fn new(sp: &'a SP, domain: (X, X), duration: T) -> XResult<Self> {
        if domain.0 >= domain.1 {
            return Err(SimulationError::InvalidParameters(format!(
                "The `domain` must be a valid interval, i.e., `domain.0 < domain.1`, got `{domain:?}`"
            ))
            .into());
        }
        if duration <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `duration` must be positive, got `{duration:?}`"
            ))
            .into());
        }
        Ok(Self {
            sp,
            domain,
            duration,
        })
    }
}

impl<'a, SP: ContinuousProcess<T>, T: FloatExt> OccupationTime<'a, SP, T> {
    /// Simulate the occupation time
    ///
    /// # Arguments
    ///
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::OccupationTime;
    ///
    /// let sp = Bm::default();
    /// let ot = OccupationTime::new(&sp, (0.0, 1.0), 1000.0).unwrap();
    /// let result = ot.simulate(0.1).unwrap();
    /// ```
    pub fn simulate(&self, time_step: T) -> XResult<T> {
        if time_step <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `time_step` must be positive, got `{time_step:?}`"
            ))
            .into());
        }
        let (t, x) = self.sp.simulate(self.duration, time_step)?;
        let (a, b) = self.domain;

        let occupation_time = oc(&t, &x, a, b);

        Ok(occupation_time)
    }

    /// Get the raw moment of the occupation time
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::OccupationTime;
    ///
    /// let sp = Bm::default();
    /// let ot = OccupationTime::new(&sp, (0.0, 1.0), 1000.0).unwrap();
    /// let result = ot.raw_moment(1, 1000, 0.1).unwrap();
    /// ```
    pub fn raw_moment(&self, order: i32, particles: usize, time_step: T) -> XResult<T> {
        if particles == 0 {
            return Err(SimulationError::InvalidParameters(format!(
                "The `particles` must be positive, got `{particles}`"
            ))
            .into());
        }
        if order == 0 {
            return Ok(T::one());
        }
        if time_step <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `time_step` must be positive, got `{time_step:?}`"
            ))
            .into());
        }

        let sum = (0..particles)
            .into_par_iter()
            .map(|_| {
                let occupation_time = self.simulate(time_step)?;
                Ok::<T, crate::XError>(occupation_time.powi(order))
            })
            .try_reduce(T::zero, |a, b| Ok::<T, crate::XError>(a + b))?;
        Ok(sum / T::from(particles).unwrap())
    }

    /// Get the central moment of the occupation time
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::Bm;
    /// use diffusionx::simulation::basic::OccupationTime;
    ///
    /// let sp = Bm::default();
    /// let ot = OccupationTime::new(&sp, (0.0, 1.0), 1000.0).unwrap();
    /// let result = ot.central_moment(1, 1000, 0.1).unwrap();
    /// ```
    pub fn central_moment(&self, order: i32, particles: usize, time_step: T) -> XResult<T> {
        if order == 0 {
            return Ok(T::one());
        }
        if time_step <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `time_step` must be positive, got `{time_step:?}`"
            ))
            .into());
        }
        if particles == 0 {
            return Err(SimulationError::InvalidParameters(format!(
                "The `particles` must be positive, got `{particles}`"
            ))
            .into());
        }
        let mean = self.raw_moment(1, particles, time_step)?;
        let sum = (0..particles)
            .into_par_iter()
            .map(|_| {
                let occupation_time = self.simulate(time_step)?;
                Ok::<T, crate::XError>((occupation_time - mean).powi(order))
            })
            .try_reduce(T::zero, |a, b| Ok::<T, crate::XError>(a + b))?;
        Ok(sum / T::from(particles).unwrap())
    }
}

impl<'a, SP, X: RealExt> FirstPassageTime<'a, SP, X> {
    /// Return the first exit event, or `None` if no exit occurs by the horizon.
    ///
    /// A supplied event stepper takes priority over the default for the process
    /// kind. Invalid durations and sampler failures return errors.
    ///
    /// # Arguments
    ///
    /// * `max_duration` - The maximum duration of the simulation.
    pub fn simulate_p<T: FloatExt>(&self, max_duration: T) -> XResult<Option<T>>
    where
        SP: PointProcess<T, X>,
    {
        check_horizon(max_duration)?;
        let samples = if let Some(events) = self.sp.event_stepper(max_duration)? {
            events
        } else {
            match self.sp.process_kind() {
                ProcessKind::Levy | ProcessKind::Renewal => {
                    super::event_transitions(self.sp.start(), max_duration, |_, _| {
                        let (times, states) = self.sp.simulate_with_step(1)?;
                        match (times.as_slice(), states.as_slice()) {
                            ([t0, t1], [x0, x1]) if *t0 == T::zero() && t1.is_finite() => {
                                Ok((*t1, *x0, *x1))
                            }
                            _ => Err(SimulationError::InvalidParameters(
                                "expected one event and its initial state".into(),
                            )
                            .into()),
                        }
                    })?
                }
                ProcessKind::Markov
                | ProcessKind::AugmentedMarkov
                | ProcessKind::ConditionedMarkov
                | ProcessKind::NonMarkov
                | ProcessKind::Unknown => {
                    sampled_path(self.sp.simulate_with_duration(max_duration)?)?
                }
            }
        };
        first_exit(self.domain, max_duration, samples)
    }

    /// Estimate the raw moment of the capped first exit time.
    ///
    /// Each particle contributes its first observed exit time or `max_duration`
    /// if it never exits. A valid sample always returns `Some` (even with no exits).
    /// Invalid parameters, sampling failures and non-finite moment estimates
    /// (including a negative power at zero) return an error.
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `max_duration` - The maximum duration of the simulation.
    pub fn raw_moment_p<T: FloatExt>(
        &self,
        order: i32,
        particles: usize,
        max_duration: T,
    ) -> XResult<Option<f64>>
    where
        SP: PointProcess<T, X>,
    {
        check_horizon(max_duration)?;
        passage_moment(order, particles, false, || {
            Ok(self
                .simulate_p(max_duration)?
                .unwrap_or(max_duration)
                .to_f64()
                .unwrap())
        })
    }

    /// Estimate the central moment of the capped first exit time.
    ///
    /// Each particle contributes its first observed exit time or `max_duration`
    /// if it never exits. A valid sample always returns `Some` (even with no exits).
    /// Invalid parameters, sampling failures and non-finite moment estimates
    /// (including a negative power at zero) return an error.
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `max_duration` - The maximum duration of the simulation.
    pub fn central_moment_p<T: FloatExt>(
        &self,
        order: i32,
        particles: usize,
        max_duration: T,
    ) -> XResult<Option<f64>>
    where
        SP: PointProcess<T, X>,
    {
        check_horizon(max_duration)?;
        passage_moment(order, particles, true, || {
            Ok(self
                .simulate_p(max_duration)?
                .unwrap_or(max_duration)
                .to_f64()
                .unwrap())
        })
    }
}

impl<'a, SP: PointProcess<T, X>, T: FloatExt, X: RealExt> OccupationTime<'a, SP, T, X> {
    /// Simulate the occupation time for a point process.
    ///
    /// The occupation time is the total amount of simulated time spent inside the
    /// configured domain:
    ///
    /// $$A_T = \int_0^T \mathbf{1}_{\{a \le X(t) \le b\}}\,dt.$$
    pub fn simulate_p(&self) -> XResult<T> {
        let (t, x) = self.sp.simulate_with_duration(self.duration)?;
        let (a, b) = self.domain;

        // X is constant on [t_i,t_{i+1}); a jump at the right endpoint
        // cannot change the occupation time already accumulated.
        Ok(t.windows(2)
            .zip(x)
            .filter(|(_, state)| (a..=b).contains(state))
            .map(|(times, _)| times[1] - times[0])
            .sum())
    }

    /// Get the raw moment of the occupation time
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    pub fn raw_moment_p(&self, order: i32, particles: usize) -> XResult<f64> {
        if particles == 0 {
            return Err(SimulationError::InvalidParameters(
                "particles must be positive".to_string(),
            )
            .into());
        }
        if order == 0 {
            return Ok(1.0);
        }

        let sum = (0..particles)
            .into_par_iter()
            .map(|_| {
                let occupation_time = self.simulate_p()?;
                Ok::<f64, crate::XError>(occupation_time.to_f64().unwrap().powi(order))
            })
            .try_reduce(|| 0.0, |a, b| Ok::<f64, crate::XError>(a + b))?;
        Ok(sum / particles as f64)
    }

    /// Get the central moment of the occupation time
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    pub fn central_moment_p(&self, order: i32, particles: usize) -> XResult<f64> {
        if order == 0 {
            return Ok(1.0);
        }
        if particles == 0 {
            return Err(SimulationError::InvalidParameters(
                "particles must be positive".to_string(),
            )
            .into());
        }
        let mean = self.raw_moment_p(1, particles)?;
        let sum = (0..particles)
            .into_par_iter()
            .map(|_| {
                let occupation_time = self.simulate_p()?;
                Ok::<f64, crate::XError>((occupation_time.to_f64().unwrap() - mean).powi(order))
            })
            .try_reduce(|| 0.0, |a, b| Ok::<f64, crate::XError>(a + b))?;
        Ok(sum / particles as f64)
    }
}

fn passage_moment<T: FloatExt>(
    order: i32,
    particles: usize,
    central: bool,
    sample: impl Fn() -> XResult<T> + Sync,
) -> XResult<Option<T>> {
    if particles == 0 {
        return Err(SimulationError::InvalidParameters("particles must be positive".into()).into());
    }
    if order == 0 {
        return Ok(Some(T::one()));
    }
    let draws = (0..particles).into_par_iter().map(|_| sample());
    let estimate = if central {
        // Center the very same observations, including those capped at the horizon.
        let values = draws.collect::<XResult<Vec<_>>>()?;
        let mean = passage_average(values.par_iter().copied().map(Ok))?;
        passage_average(values.into_par_iter().map(|t| Ok((t - mean).powi(order))))?
    } else {
        passage_average(draws.map(|result| result.map(|t| t.powi(order))))?
    };
    if !estimate.is_finite() {
        return Err(SimulationError::InvalidParameters(
            "undefined or overflowing first-passage moment".into(),
        )
        .into());
    }
    Ok(Some(estimate))
}

// Merge means so that a finite estimate (e.g. all particles censored at
// T::max_value()) does not overflow just because there is more than one draw.
fn passage_average<T: FloatExt>(values: impl ParallelIterator<Item = XResult<T>>) -> XResult<T> {
    let (mean, _) = values
        .map(|value| value.map(|v| (v, 1usize)))
        .try_reduce_with(|(a, m), (b, n)| {
            let weight = T::from(n).unwrap() / T::from(m + n).unwrap();
            let delta = b - a;
            let mean = if delta.is_finite() {
                a + delta * weight
            } else {
                // Opposite signs can overflow the difference for odd central moments.
                a * (T::one() - weight) + b * weight
            };
            Ok((mean, m + n))
        })
        .ok_or(SimulationError::Unknown)??;
    Ok(mean)
}

pub(crate) fn check_domain<X: RealExt>(domain: (X, X)) -> XResult<()> {
    if domain.0.partial_cmp(&domain.1) != Some(std::cmp::Ordering::Less) {
        return Err(SimulationError::InvalidParameters(format!(
            "The `domain` must be a valid interval, i.e., `domain.0 < domain.1`, got `{domain:?}`"
        ))
        .into());
    }
    Ok(())
}

pub(crate) fn check_horizon<T: FloatExt>(duration: T) -> XResult<()> {
    if !duration.is_finite() || duration <= T::zero() {
        return Err(SimulationError::InvalidParameters(
            "max_duration must be finite and positive".into(),
        )
        .into());
    }
    Ok(())
}

pub(super) fn continuous_samples<'a, T: FloatExt + 'a, P: ContinuousProcess<T>>(
    process: &'a P,
    domain: (T, T),
    duration: T,
    step: T,
    full_path_duration: T,
) -> XResult<Stepper<'a, T>> {
    if let Some(samples) = process.stepper(duration, step, domain)? {
        return Ok(samples);
    }
    match process.process_kind() {
        ProcessKind::Levy => grid_stepper(process.start(), duration, step, move |x, _, dt| {
            Ok(x + process.displacement(dt, dt)?)
        }),
        ProcessKind::Unknown
        | ProcessKind::Markov
        | ProcessKind::AugmentedMarkov
        | ProcessKind::ConditionedMarkov
        | ProcessKind::Renewal
        | ProcessKind::NonMarkov => sampled_path(process.simulate(full_path_duration, step)?),
    }
}

fn sampled_path<'a, T: FloatExt + 'a, X: RealExt + 'a>(
    (times, positions): (Vec<T>, Vec<X>),
) -> XResult<Stepper<'a, T, X>> {
    if times.is_empty() || times.len() != positions.len() {
        return Err(SimulationError::InvalidParameters(
            "expected aligned nonempty time and state samples".into(),
        )
        .into());
    }
    Ok(Box::new(times.into_iter().zip(positions).map(Ok)))
}

fn first_exit<T: FloatExt, X: RealExt>(
    domain: (X, X),
    duration: T,
    samples: Stepper<'_, T, X>,
) -> XResult<Option<T>> {
    let mut previous = None;
    for sample in samples {
        let (t, x) = sample?;
        if !t.is_finite() || t > duration || previous.map_or(t != T::zero(), |last| t <= last) {
            return Err(SimulationError::InvalidParameters(
                "expected increasing sample times from zero through the horizon".into(),
            )
            .into());
        }
        previous = Some(t);
        if x.partial_cmp(&domain.0).is_none() || x.to_f64().is_some_and(|v| !v.is_finite()) {
            return Err(SimulationError::InvalidParameters(
                "non-finite or unordered process state".into(),
            )
            .into());
        }
        if x <= domain.0 || x >= domain.1 {
            return Ok(Some(t));
        }
        if t == duration {
            return Ok(None);
        }
    }
    Err(SimulationError::InvalidParameters(
        "trajectory ended before the observation horizon".into(),
    )
    .into())
}

fn oc<T: RealExt, V: FloatExt>(t: &[V], x: &[T], a: T, b: T) -> V {
    x.windows(2)
        .zip(t.windows(2))
        .map(|(x_pair, t_pair)| {
            let in_domain = (a..=b).contains(&x_pair[0]) && (a..=b).contains(&x_pair[1]);
            if in_domain {
                t_pair[1] - t_pair[0]
            } else {
                V::zero()
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{basic::ProcessKind, continuous::Bm};

    struct DeterministicExit;

    impl ContinuousProcess<f64> for DeterministicExit {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Markov
        }

        fn simulate(&self, duration: f64, _: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            if duration < 0.5 {
                Ok((vec![0.0, duration], vec![0.0, 0.0]))
            } else {
                Ok((vec![0.0, 0.5, duration], vec![0.0, 2.0, 2.0]))
            }
        }

        fn start(&self) -> f64 {
            0.0
        }
    }

    #[derive(Clone)]
    struct DeterministicPointExit;

    impl PointProcess<f64, f64> for DeterministicPointExit {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Markov
        }

        fn start(&self) -> f64 {
            0.0
        }

        fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<f64>, Vec<f64>)> {
            let t = (0..=num_step).map(|i| i as f64 * 0.5).collect::<Vec<_>>();
            let x = t
                .iter()
                .map(|&time| if time >= 0.5 { 2.0 } else { 0.0 })
                .collect::<Vec<_>>();
            Ok((t, x))
        }

        fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            if duration < 0.5 {
                Ok((vec![0.0, duration], vec![0.0, 0.0]))
            } else {
                Ok((vec![0.0, 0.5, duration], vec![0.0, 2.0, 2.0]))
            }
        }
    }

    struct AlwaysInside;

    impl ContinuousProcess<f64> for AlwaysInside {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Markov
        }

        fn simulate(&self, duration: f64, _: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            Ok((vec![0.0, duration], vec![0.0, 0.0]))
        }

        fn start(&self) -> f64 {
            0.0
        }
    }

    #[derive(Clone)]
    struct AlwaysInsidePoint;

    impl PointProcess<f64, f64> for AlwaysInsidePoint {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Markov
        }

        fn start(&self) -> f64 {
            0.0
        }

        fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<f64>, Vec<f64>)> {
            let t = (0..=num_step).map(|i| i as f64).collect::<Vec<_>>();
            let x = vec![0.0; num_step + 1];
            Ok((t, x))
        }

        fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            Ok((vec![0.0, duration], vec![0.0, 0.0]))
        }
    }

    #[derive(Clone, Default)]
    struct Scripted(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl Scripted {
        fn calls(&self) -> usize {
            self.0.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn path(&self, duration: f64) -> (Vec<f64>, Vec<f64>) {
            assert_eq!(duration, 10.0);
            let trial = self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let x = if trial.is_multiple_of(2) { 1.0 } else { 0.0 };
            (vec![0.0, 9.0, 10.0], vec![0.0, x, 0.0])
        }
    }

    impl ContinuousProcess for Scripted {
        fn start(&self) -> f64 {
            0.0
        }

        fn simulate(&self, duration: f64, _: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            Ok(self.path(duration))
        }
    }

    impl PointProcess for Scripted {
        fn start(&self) -> f64 {
            0.0
        }

        fn simulate_with_step(&self, steps: usize) -> XResult<(Vec<f64>, Vec<f64>)> {
            Ok(self.path(steps as f64))
        }

        fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            Ok(self.path(duration))
        }
    }

    #[test]
    fn process_kind_tracks_parameter_dependent_increments() {
        use crate::simulation::{
            continuous::{FBm, OrnsteinUhlenbeck},
            point::CTRW,
        };
        assert_eq!(FBm::new(0., 0.5).unwrap().process_kind(), ProcessKind::Levy);
        assert_eq!(
            FBm::new(0., 0.75).unwrap().process_kind(),
            ProcessKind::NonMarkov
        );
        assert_eq!(
            OrnsteinUhlenbeck::new(0., 1., 0.).unwrap().process_kind(),
            ProcessKind::Levy
        );
        assert_eq!(
            OrnsteinUhlenbeck::new(1., 1., 0.).unwrap().process_kind(),
            ProcessKind::Markov
        );
        assert_eq!(
            CTRW::new(1., 2., 0.).unwrap().process_kind(),
            ProcessKind::Levy
        );
        assert_eq!(
            CTRW::new(0.5, 2., 0.).unwrap().process_kind(),
            ProcessKind::Renewal
        );
    }

    #[test]
    fn a_short_trajectory_is_not_a_censored_observation() {
        let path = sampled_path((vec![0., 0.5], vec![0., 0.])).unwrap();
        assert!(first_exit((-1., 1.), 1., path).is_err());
    }

    #[test]
    fn invalid_observations_are_neither_censoring_nor_exits() {
        for (time, position) in [(1.5, 0.), (1., f64::INFINITY), (1., f64::NAN)] {
            let path = sampled_path((vec![0., time], vec![0., position])).unwrap();
            assert!(first_exit((-1., 1.), 1., path).is_err());
        }
    }

    #[test]
    fn renewal_rewards_can_decrease_an_unsigned_state() -> XResult<()> {
        struct Countdown;

        impl PointProcess<f64, u8> for Countdown {
            fn process_kind(&self) -> ProcessKind {
                ProcessKind::Renewal
            }
            fn start(&self) -> u8 {
                3
            }
            fn simulate_with_step(&self, n: usize) -> XResult<(Vec<f64>, Vec<u8>)> {
                assert_eq!(n, 1);
                Ok((vec![0., 1.], vec![3, 2]))
            }
            fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<u8>)> {
                assert_eq!(duration, 2.);
                Ok((vec![0., 1., 2.], vec![3, 2, 1]))
            }
        }

        assert_eq!(Countdown.fpt((0, 4), 2.)?, None);
        assert_eq!(Countdown.fpt((0, 4), 3.)?, Some(3.));
        assert_eq!(Countdown.end(2.)?, 1);
        assert!(Countdown.displacement(2.).is_err());
        Ok(())
    }

    #[test]
    fn a_sampling_error_terminates_the_iterator() -> XResult<()> {
        let mut grid = grid_stepper(0., 2., 1., |_, _, _| Err(SimulationError::Unknown.into()))?;
        let mut events = crate::simulation::basic::event_steps(0., 2., |_, _| Ok((0., 1.)))?;
        for iter in [&mut grid, &mut events] {
            assert_eq!(iter.next().unwrap()?, (0., 0.));
            assert!(iter.next().unwrap().is_err());
            assert!(iter.next().is_none());
        }
        Ok(())
    }

    #[test]
    fn one_full_path_per_particle() {
        let sp = Scripted::default();
        assert_eq!(ContinuousProcess::process_kind(&sp), ProcessKind::Unknown);
        assert_eq!(PointProcess::process_kind(&sp), ProcessKind::Unknown);
        let fpt = FirstPassageTime::new(&sp, (-1., 1.)).unwrap();
        assert_eq!(fpt.simulate(10., 1.).unwrap(), Some(9.));
        assert_eq!(sp.calls(), 1);
        assert_eq!(fpt.simulate(10., 1.).unwrap(), None);
        assert_eq!(fpt.simulate_p(10.).unwrap(), Some(9.));
        assert_eq!(fpt.simulate_p(10.).unwrap(), None);
        assert_eq!(sp.calls(), 4);
    }

    #[test]
    fn capped_moments_include_every_particle_once() {
        let sp = Scripted::default();
        let fpt = FirstPassageTime::new(&sp, (-1., 1.)).unwrap();
        assert_eq!(fpt.raw_moment(1, 4, 10., 1.).unwrap(), Some(9.5));
        assert_eq!(fpt.raw_moment_p(2, 4, 10.).unwrap(), Some(90.5));
        assert_eq!(fpt.central_moment(2, 4, 10., 1.).unwrap(), Some(0.25));
        assert_eq!(fpt.central_moment_p(2, 4, 10.).unwrap(), Some(0.25));
        assert_eq!(sp.calls(), 16);
    }

    #[test]
    fn all_censored_samples_have_zero_variance() {
        let fpt = FirstPassageTime::new(&AlwaysInside, (-1., 1.)).unwrap();
        assert_eq!(fpt.raw_moment(2, 4, 3., 1.).unwrap(), Some(9.));
        assert_eq!(fpt.central_moment(2, 4, 3., 1.).unwrap(), Some(0.));
        let point = FirstPassageTime::new(&AlwaysInsidePoint, (-1., 1.)).unwrap();
        assert_eq!(point.raw_moment_p(1, 4, 3.).unwrap(), Some(3.));
        assert_eq!(point.central_moment_p(2, 4, 3.).unwrap(), Some(0.));
        assert_eq!(fpt.raw_moment(1, 3, f64::MAX, 1.).unwrap(), Some(f64::MAX));
        assert_eq!(point.raw_moment_p(1, 3, f64::MAX).unwrap(), Some(f64::MAX));
    }

    #[test]
    fn grid_preserves_time_and_stops_on_exit() {
        use crate::simulation::continuous::Langevin;
        let process = Langevin::new(
            |_, t| {
                assert!(t <= 1.0);
                1.0 + t
            },
            |_, _| 0.0,
            0.0,
        )
        .unwrap();
        let fpt = FirstPassageTime::new(&process, (-1., 1.75)).unwrap();
        assert_eq!(fpt.simulate(1e12, 0.5).unwrap(), Some(1.5));
        assert_eq!(fpt.simulate(1.25, 0.5).unwrap(), Some(1.25));
        assert_eq!(fpt.simulate(1., 0.5).unwrap(), None);
        assert_eq!(process.fpt((0., 1.), 1., 0.5).unwrap(), Some(0.));
        assert!(fpt.simulate(f64::INFINITY, 0.5).is_err());
        assert!(fpt.simulate(1., f64::NAN).is_err());
    }

    #[test]
    fn test_first_passage_time() {
        let sp = Bm::default();
        let fpt = FirstPassageTime::new(&sp, (0.0, 1.0)).unwrap();
        let fpt_result = fpt.simulate(1000.0, 0.1).unwrap();
        assert!(fpt_result.is_some());
    }

    #[test]
    fn test_first_passage_central_moment_uses_mean() {
        let sp = DeterministicExit;
        let fpt = FirstPassageTime::new(&sp, (-1.0, 1.0)).unwrap();
        let moment = fpt.central_moment(2, 4, 2.0, 0.5).unwrap().unwrap();
        assert_eq!(moment, 0.0);
    }

    #[test]
    fn test_point_first_passage_central_moment_uses_mean() {
        let sp = DeterministicPointExit;
        let fpt = FirstPassageTime::new(&sp, (-1.0, 1.0)).unwrap();
        let moment = fpt.central_moment_p(2, 4, 2.0).unwrap().unwrap();
        assert_eq!(moment, 0.0);
    }

    #[test]
    fn occupation_includes_wait_before_the_exit_jump() {
        let ot = OccupationTime::new(&DeterministicPointExit, (-1., 1.), 2.).unwrap();
        assert_eq!(ot.simulate_p().unwrap(), 0.5);
    }

    #[test]
    fn test_occupation_time() {
        let sp = Bm::default();
        let ot = OccupationTime::new(&sp, (0.0, 1.0), 1000.0).unwrap();
        let ot_result = ot.simulate(0.1).unwrap();
        assert!(ot_result > 0.0);
    }

    #[test]
    fn test_occupation_central_moment_uses_mean() {
        let sp = AlwaysInside;
        let ot = OccupationTime::new(&sp, (-1.0, 1.0), 2.0).unwrap();
        let moment = ot.central_moment(2, 4, 1.0).unwrap();
        assert_eq!(moment, 0.0);
    }

    #[test]
    fn test_point_occupation_central_moment_uses_mean() {
        let sp = AlwaysInsidePoint;
        let ot = OccupationTime::new(&sp, (-1.0, 1.0), 2.0).unwrap();
        let moment = ot.central_moment_p(2, 4).unwrap();
        assert_eq!(moment, 0.0);
    }
}
