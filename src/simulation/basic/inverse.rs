use crate::{
    FloatExt, SimulationError, XResult, check_duration_time_step,
    simulation::prelude::{ContinuousProcess, ProcessKind, Stepper, grid_stepper},
};

/// Inverse process of a continuous process
///
/// Samples the generalized inverse of a nondecreasing process, using linear
/// interpolation between consecutive forward samples. An unbounded inverse
/// needs a lazy forward stepper or independent increments if one duration
/// sample cannot cover the requested levels. Insufficient paths return errors.
/// For a negative starting level, `start()` returns NaN if the initial crossing
/// cannot be sampled. Use the fallible trajectory methods to obtain the error.
///
/// $$ Y(t) = \inf \{ s\geqslant 0\ |\ X(s)\geqslant t \} $$
///
///
#[derive(Debug, Clone)]
pub struct InverseProcess<'a, CP: ContinuousProcess<T>, T: FloatExt = f64> {
    /// The process
    process: &'a CP,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, CP: ContinuousProcess<T>, T: FloatExt> InverseProcess<'a, CP, T> {
    /// Create a new inverse process with given process
    ///
    /// # Arguments
    ///
    /// * `process` - The continuous process
    pub fn new(process: &'a CP) -> Self {
        Self {
            process,
            _marker: std::marker::PhantomData,
        }
    }

    /// Get the process
    pub fn get_process(&self) -> &'a CP {
        self.process
    }
}

// Invert one nondecreasing forward path, interpolating on its operational
// clock. Stopping the forward clock at b supplies min(Y(t), b), which has
// exactly the same first exit from (a,b) as Y. Never extrapolate a short path.
pub(crate) fn inverse_steps<'a, T: FloatExt + 'a>(
    mut forward: Stepper<'a, T>,
    duration: T,
    step: T,
    upper: T,
) -> XResult<Stepper<'a, T>> {
    let targets = grid_stepper(T::zero(), duration, step, |_, _, _| Ok(T::zero()))?;
    let mut previous = None;
    let mut current = None;
    Ok(Box::new(targets.map(move |sample| {
        let (target, _) = sample?;
        loop {
            if let Some((s, y)) = current {
                if y >= target {
                    let time = match previous {
                        Some((s0, y0)) if y > target => s0 + (s - s0) * ((target - y0) / (y - y0)),
                        _ => s,
                    };
                    return Ok((target, time));
                }
                if s >= upper {
                    return Ok((target, upper));
                }
            }
            let (time, level) = forward.next().ok_or_else(|| {
                SimulationError::InvalidParameters(
                    "forward path ended before reaching the target; provide a continuing stepper"
                        .into(),
                )
            })??;
            if !time.is_finite()
                || !level.is_finite()
                || current.map_or(time != T::zero(), |(s, y)| time <= s || level < y)
            {
                return Err(SimulationError::InvalidParameters(
                    "inverse sampling requires finite increasing times and nondecreasing levels"
                        .into(),
                )
                .into());
            }
            previous = current;
            current = Some((time, level));
        }
    })))
}

impl<'a, CP: ContinuousProcess<T>, T: FloatExt> ContinuousProcess<T> for InverseProcess<'a, CP, T> {
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::NonMarkov
    }

    fn stepper(&self, duration: T, step: T, domain: (T, T)) -> XResult<Option<Stepper<'_, T>>> {
        check_duration_time_step(duration, step)?;
        let upper = domain.1;
        if upper <= T::zero() {
            return Ok(Some(Box::new(std::iter::once(Ok((T::zero(), T::zero()))))));
        }
        let horizon = upper.min(T::max_value());
        let spacing = step.min(horizon);
        // A non-incremental forward sampler can only promise one finite path.
        let full_path_duration = if upper.is_finite() { upper } else { duration };
        let forward = super::continuous_samples(
            self.process,
            (T::neg_infinity(), duration),
            horizon,
            spacing,
            full_path_duration,
        )?;
        inverse_steps(forward, duration, step, upper).map(Some)
    }

    fn end(&self, duration: T, step: T) -> XResult<T> {
        self.stepper(duration, step, (T::neg_infinity(), T::infinity()))?
            .ok_or(SimulationError::Unknown)?
            .try_fold(T::zero(), |_, sample| sample.map(|(_, t)| t))
    }

    fn start(&self) -> T {
        if self.process.start() >= T::zero() {
            return T::zero();
        }
        // This infallible trait method has no error channel for an unavailable
        // initial crossing. The fallible samplers propagate the actual error.
        self.stepper(
            T::one(),
            T::from(0.01).unwrap(),
            (T::neg_infinity(), T::infinity()),
        )
        .ok()
        .flatten()
        .and_then(|mut s| s.next())
        .and_then(Result::ok)
        .map_or_else(T::nan, |(_, x)| x)
    }

    fn simulate(&self, duration: T, step: T) -> XResult<(Vec<T>, Vec<T>)> {
        self.stepper(duration, step, (T::neg_infinity(), T::infinity()))?
            .ok_or(SimulationError::Unknown)?
            .collect()
    }
}

/// The inverse process trait
pub trait Inverse<T: FloatExt>: ContinuousProcess<T> {
    /// Create a new `InverseProcess`
    fn inverse(&self) -> InverseProcess<'_, Self, T>
    where
        Self: Sized,
    {
        InverseProcess::new(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Drift(ProcessKind);

    impl ContinuousProcess for Drift {
        fn process_kind(&self) -> ProcessKind {
            self.0
        }
        fn start(&self) -> f64 {
            0.0
        }
        fn simulate(&self, duration: f64, step: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
            if self.0 == ProcessKind::Levy {
                assert_eq!(duration, step);
            }
            let n = (duration / step).ceil() as usize;
            let times: Vec<_> = (0..=n).map(|i| (i as f64 * step).min(duration)).collect();
            Ok((times.clone(), times))
        }
    }

    #[test]
    fn levy_increments_stop_at_the_first_exit() {
        let drift = Drift(ProcessKind::Levy);
        assert_eq!(drift.fpt((-1., 2.), 1e12, 1.).unwrap(), Some(2.));
        assert_eq!(drift.fpt((-1., 1.25), 1.25, 1.).unwrap(), Some(1.25));
    }

    #[test]
    fn inverse_interpolates_the_last_partial_interval() {
        for kind in [ProcessKind::Levy, ProcessKind::Markov] {
            let drift = Drift(kind);
            let inverse = InverseProcess::new(&drift);
            assert_eq!(inverse.fpt((-1., 2.), 10., 1.).unwrap(), Some(2.));
            assert_eq!(inverse.fpt((-1., 2.), 1., 1.).unwrap(), None);
            assert_eq!(inverse.fpt((-1., 2.), 1.25, 1.).unwrap(), None);
            assert_eq!(inverse.fpt((-1., 1.25), 1.25, 1.).unwrap(), Some(1.25));
            assert_eq!(inverse.simulate(1.25, 1.).unwrap().1, vec![0., 1., 1.25]);
            assert_eq!(inverse.fpt((0., 2.), 10., 1.).unwrap(), Some(0.));
        }
    }
}
