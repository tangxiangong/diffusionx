use crate::{
    FloatExt, RealExt, SimulationError, XResult,
    simulation::prelude::{Moment, OccupationTime, ProcessKind, Stepper},
};

// Apply the reward "to - from" at x. The reward itself need not fit X,
// e.g. a decrease in an unsigned population or a jump across signed extrema.
fn translate<X: RealExt>(x: X, from: X, to: X) -> XResult<X> {
    let overflow = || SimulationError::InvalidParameters("jump exceeds state range".into());
    // NumCast truncates 0.5 to zero only for integral primitive types.
    if X::from(0.5) != Some(X::zero()) {
        let state = if x == from { to } else { x + (to - from) };
        if state.to_f64().is_some_and(|v| !v.is_finite()) {
            return Err(overflow().into());
        }
        return Ok(state);
    }
    let result = if X::from(-1).is_none() {
        let x = x.to_u128().ok_or_else(overflow)?;
        let a = from.to_u128().ok_or_else(overflow)?;
        let b = to.to_u128().ok_or_else(overflow)?;
        if b >= a {
            x.checked_add(b - a)
        } else {
            x.checked_sub(a - b)
        }
        .and_then(X::from)
    } else {
        let x = x.to_i128().ok_or_else(overflow)?;
        let a = from.to_i128().ok_or_else(overflow)?;
        let b = to.to_i128().ok_or_else(overflow)?;
        let magnitude = a.abs_diff(b);
        if b >= a {
            x.checked_add_unsigned(magnitude)
        } else {
            x.checked_sub_unsigned(magnitude)
        }
        .and_then(X::from)
    };
    result.ok_or_else(|| overflow().into())
}

pub(crate) fn add_jump<X: RealExt>(x: X, jump: X) -> XResult<X> {
    translate(x, X::zero(), jump)
}

/// Build a point trajectory starting at `initial` through `duration`.
/// `advance` receives the current state and time, and returns (waiting time,
/// jump size) or a sampling error. Invalid durations, non-advancing event
/// times and state overflow return errors. The iterator stops on error.
/// The state at the horizon includes a jump exactly there.
pub fn event_steps<'a, T: FloatExt + 'a, X: RealExt + 'a>(
    initial: X,
    duration: T,
    mut advance: impl FnMut(X, T) -> XResult<(T, X)> + 'a,
) -> XResult<Stepper<'a, T, X>> {
    event_transitions(initial, duration, move |x, t| {
        let (wait, jump) = advance(x, t)?;
        Ok((wait, X::zero(), jump))
    })
}

pub(super) fn event_transitions<'a, T: FloatExt + 'a, X: RealExt + 'a>(
    initial: X,
    duration: T,
    mut advance: impl FnMut(X, T) -> XResult<(T, X, X)> + 'a,
) -> XResult<Stepper<'a, T, X>> {
    super::check_horizon(duration)?;
    if initial.to_f64().is_some_and(|v| !v.is_finite()) {
        return Err(SimulationError::InvalidParameters("non-finite initial state".into()).into());
    }
    let first = std::iter::once(Ok((T::zero(), initial)));
    let mut state = Some((T::zero(), initial));
    let rest = std::iter::from_fn(move || {
        let (t, x) = state.take()?;
        if t >= duration {
            return None;
        }
        Some(advance(x, t).and_then(|(wait, from, to)| {
            let next = t + wait;
            if next.is_nan() || next <= t {
                return Err(
                    SimulationError::InvalidParameters("event time must advance".into()).into(),
                );
            }
            let sample = if next <= duration {
                (next, translate(x, from, to)?)
            } else {
                (duration, x)
            };
            state = Some(sample);
            Ok(sample)
        }))
    });
    Ok(Box::new(first.chain(rest)))
}

/// Common interface for point processes.
///
/// `T` is the time type, and `X` is the state type. Point processes are sampled
/// at random event times and can be truncated either by duration or by event count.
pub trait PointProcess<T: FloatExt = f64, X: RealExt = T>: Send + Sync {
    /// Return the mathematical class for this process and its current parameters.
    ///
    /// Defaults to [`ProcessKind::Unknown`]. We recommend overriding this method
    /// when the class is known so [`Self::fpt`] can select an appropriate algorithm
    /// when [`Self::event_stepper`] returns `None`. In that case, `Unknown` scans one
    /// complete trajectory. Classification must not sample or change the state.
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::Unknown
    }

    /// Create a fresh event iterator through `duration` for one trajectory.
    /// Return `None` to select the default for the declared mathematical class.
    /// Initialization and sampling errors propagate. See [event_steps] for jumps.
    fn event_stepper(&self, _duration: T) -> XResult<Option<Stepper<'_, T, X>>> {
        Ok(None)
    }

    /// Get the starting position.
    fn start(&self) -> X;

    /// Return the last state of one path through the positive finite `duration`.
    /// Invalid durations, empty paths and sampling errors return an error.
    fn end(&self, duration: T) -> XResult<X> {
        super::check_horizon(duration)?;
        let (_, x) = self.simulate_with_duration(duration)?;
        x.last()
            .copied()
            .ok_or_else(|| SimulationError::Unknown.into())
    }

    /// Return the final state minus the initial state on one trajectory.
    /// Invalid durations, sampling failures and displacements outside the
    /// range of `X` return an error.
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    fn displacement(&self, duration: T) -> XResult<X> {
        super::check_horizon(duration)?;
        let (_, x) = self.simulate_with_duration(duration)?;
        let end = *x.last().ok_or(SimulationError::Unknown)?;
        translate(X::zero(), x[0], end)
    }

    /// Sample one trajectory through the positive, finite `duration`.
    ///
    /// Return aligned event times and states, including the initial state and
    /// the state at `duration`. Include jumps exactly at the horizon. Continue
    /// the same realization if more events are needed. Return an error for
    /// invalid durations or sampling failures.
    fn simulate_with_duration(&self, duration: T) -> XResult<(Vec<T>, Vec<X>)>;

    /// Get the mean of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `particles` - The number of particles.
    fn mean(&self, duration: T, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.raw_moment(1, particles, 0.1)
    }

    /// Get the mean square displacement of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `particles` - The number of particles.
    fn msd(&self, duration: T, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.msd(particles, 0.1)
    }

    /// Get the raw moment of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    fn raw_moment(&self, duration: T, order: i32, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.raw_moment(order, particles, 0.1)
    }

    /// Get the central moment of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    fn central_moment(&self, duration: T, order: i32, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.central_moment(order, particles, 0.1)
    }

    /// Get the fractional raw moment of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    fn frac_raw_moment(&self, duration: T, order: f64, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.frac_raw_moment(order, particles, 0.1)
    }

    /// Get the fractional central moment of the point process
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    fn frac_central_moment(&self, duration: T, order: f64, particles: usize) -> XResult<f64>
    where
        Self: Sized + Clone + PointTrajectoryTrait<T, X>,
    {
        let traj = self.duration(duration)?;
        traj.frac_central_moment(order, particles, 0.1)
    }

    /// Return the first exit event from the open interval, including both time endpoints.
    ///
    /// A supplied event stepper takes priority. Otherwise Lévy and renewal
    /// processes sample one independent (wait, jump) pair at a time via
    /// `simulate_with_step(1)`. Other processes scan one duration sample.
    /// Invalid bounds, times and sampling failures return errors.
    ///
    /// # Arguments
    ///
    /// * `domain` - The domain which the first passage time is interested in.
    /// * `max_duration` - The maximum duration of the simulation. If the process does not exit the domain by the maximum duration, the function returns None.
    fn fpt(&self, domain: (X, X), max_duration: T) -> XResult<Option<T>>
    where
        Self: Sized,
    {
        super::FirstPassageTime::new(self, domain)?.simulate_p(max_duration)
    }

    /// Get the occupation time of the point process
    ///
    /// # Arguments
    ///
    /// * `domain` - The domain which the occupation time is interested in.
    /// * `duration` - The duration of the simulation.
    fn occupation_time(&self, domain: (X, X), duration: T) -> XResult<T>
    where
        Self: Sized + Clone,
    {
        let ot = OccupationTime::new(self, domain, duration)?;
        ot.simulate_p()
    }

    /// Simulate the point process with a given number of steps
    ///
    /// Include the initial state at time zero and one sample for each of the
    /// `num_step` events. Times must be finite and strictly increasing.
    /// Return an error for invalid counts or failed sampling.
    ///
    /// # Arguments
    ///
    /// * `num_step` - The number of steps of the simulation.
    fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<T>, Vec<X>)>;
}

/// Point process trajectory
#[derive(Debug, Clone)]
pub struct PointTrajectory<SP: PointProcess<T, X> + Clone, T: FloatExt = f64, X: RealExt = T> {
    /// The point process
    pub(crate) sp: SP,
    /// The duration of the trajectory
    pub(crate) duration: Option<T>,
    /// The number of steps of the trajectory
    pub(crate) num_step: Option<usize>,
    _marker: std::marker::PhantomData<X>,
}

/// Extension trait for binding a point process to either a duration or step count.
///
/// This trait is implemented for every cloneable [`PointProcess`]. It provides
/// the ergonomic `process.duration(t)` and `process.step(n)` constructors used by
/// moment estimators.
pub trait PointTrajectoryTrait<T: FloatExt = f64, X: RealExt = T>:
    PointProcess<T, X> + Clone
{
    /// Create a `PointTrajectory` with given duration
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the trajectory
    fn duration(&self, duration: T) -> XResult<PointTrajectory<Self, T, X>> {
        let traj = PointTrajectory::with_duration(self.clone(), duration)?;
        Ok(traj)
    }

    /// Create a `PointTrajectory` with given number of steps
    ///
    /// # Arguments
    ///
    /// * `num_step` - The number of steps of the trajectory
    fn step(&self, num_step: usize) -> XResult<PointTrajectory<Self, T, X>> {
        let traj = PointTrajectory::with_step(self.clone(), num_step)?;
        Ok(traj)
    }
}

impl<SP: PointProcess<T, X> + Sized + Clone, T: FloatExt, X: RealExt> PointTrajectoryTrait<T, X>
    for SP
{
}

impl<SP: PointProcess<T, X> + Clone, T: FloatExt, X: RealExt> PointTrajectory<SP, T, X> {
    /// Get the point process
    pub fn get_process(&self) -> &SP {
        &self.sp
    }

    /// Get the duration of the trajectory
    pub fn get_duration(&self) -> Option<T> {
        self.duration
    }

    /// Get the number of steps of the trajectory
    pub fn get_num_step(&self) -> Option<usize> {
        self.num_step
    }

    /// Create a `PointTrajectory` with duration.
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the trajectory
    pub fn with_duration(sp: SP, duration: T) -> XResult<Self> {
        if duration <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `duration` must be positive, got {duration:?}"
            ))
            .into());
        }
        Ok(Self {
            sp: sp.clone(),
            duration: Some(duration),
            num_step: None,
            _marker: std::marker::PhantomData,
        })
    }

    /// Create a `PointTrajectory` with a fixed number of steps.
    ///
    /// # Arguments
    ///
    /// * `num_step` - The number of steps of the trajectory
    pub fn with_step(sp: SP, num_step: usize) -> XResult<Self> {
        if num_step == 0 {
            return Err(SimulationError::InvalidParameters(format!(
                "The `num_step` must be positive, got {num_step}"
            ))
            .into());
        }
        Ok(Self {
            sp: sp.clone(),
            duration: None,
            num_step: Some(num_step),
            _marker: std::marker::PhantomData,
        })
    }

    /// Simulate the trajectory over its stored duration.
    pub fn simulate_with_duration(&self) -> XResult<(Vec<T>, Vec<X>)> {
        if self.duration.is_none() {
            return Err(SimulationError::InvalidParameters(
                "The `duration` must be provided".to_string(),
            )
            .into());
        }
        let duration = self.duration.unwrap();
        if duration <= T::zero() {
            return Err(SimulationError::InvalidParameters(format!(
                "The `duration` must be positive, got {duration:?}"
            ))
            .into());
        }
        self.sp.simulate_with_duration(duration)
    }

    /// Simulate the trajectory for its stored number of steps.
    pub fn simulate_with_step(&self) -> XResult<(Vec<T>, Vec<X>)> {
        if self.num_step.is_none() {
            return Err(SimulationError::InvalidParameters(
                "num_step must be provided".to_string(),
            )
            .into());
        }
        let num_step = self.num_step.unwrap();
        if num_step == 0 {
            return Err(SimulationError::InvalidParameters(format!(
                "The `num_step` must be positive, got {num_step}"
            ))
            .into());
        }
        self.sp.simulate_with_step(num_step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct UnitPoint;

    impl PointProcess<f64, f64> for UnitPoint {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Markov
        }

        fn start(&self) -> f64 {
            0.0
        }

        fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            super::super::check_horizon(duration)?;
            Ok((vec![0.0, duration], vec![0.0, 0.0]))
        }

        fn simulate_with_step(&self, num_step: usize) -> XResult<(Vec<f64>, Vec<f64>)> {
            let t = (0..=num_step).map(|i| i as f64).collect::<Vec<_>>();
            let x = vec![0.0; num_step + 1];
            Ok((t, x))
        }
    }

    #[test]
    fn test_displacement_rejects_nonpositive_duration() {
        let process = UnitPoint;
        let result = std::panic::catch_unwind(|| process.displacement(-1.0));
        assert!(matches!(result, Ok(Err(_))));
    }

    #[test]
    fn test_simulate_with_duration_rejects_nonpositive_duration() {
        let process = UnitPoint;
        let result = process.simulate_with_duration(0.0);
        assert!(result.is_err());
    }
}
