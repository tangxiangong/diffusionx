//! Point processes
//!
//! - Birth-death process [BirthDeath]
//! - Continuous-time random walk [CTRW]
//! - Poisson process [Poisson]

pub mod birth_death;
pub use birth_death::*;

pub mod ctrw;
pub use ctrw::*;

pub mod poisson;
pub use poisson::*;

use crate::{
    FloatExt, RealExt, XResult,
    simulation::basic::{PointProcess, Stepper, event_steps},
};
use rand::rngs::ThreadRng;

trait EventProcess<T: FloatExt, X: RealExt>: PointProcess<T, X> {
    fn next_event(&self, state: X, rng: &mut ThreadRng) -> XResult<(T, X)>;

    fn events<'a>(&'a self, duration: T) -> XResult<Stepper<'a, T, X>>
    where
        T: 'a,
        X: 'a,
    {
        let mut rng = rand::rng();
        event_steps(self.start(), duration, move |state, _| {
            self.next_event(state, &mut rng)
        })
    }

    fn path(&self, duration: T) -> XResult<(Vec<T>, Vec<X>)> {
        self.events(duration)?.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::basic::ProcessKind;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default, Clone)]
    struct Clock(std::sync::Arc<AtomicUsize>);

    impl PointProcess<f64, i32> for Clock {
        fn process_kind(&self) -> ProcessKind {
            ProcessKind::Renewal
        }
        fn event_stepper(&self, duration: f64) -> XResult<Option<Stepper<'_, f64, i32>>> {
            self.events(duration).map(Some)
        }
        fn start(&self) -> i32 {
            0
        }
        fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<i32>)> {
            self.path(duration)
        }
        fn simulate_with_step(&self, count: usize) -> XResult<(Vec<f64>, Vec<i32>)> {
            Ok((
                (0..=count).map(|i| i as f64).collect(),
                (0..=count as i32).collect(),
            ))
        }
    }

    impl EventProcess<f64, i32> for Clock {
        fn next_event(&self, _: i32, _: &mut ThreadRng) -> XResult<(f64, i32)> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok((1., 1))
        }
    }

    #[test]
    fn events_stop_at_exit_and_include_exact_horizon() {
        let clock = Clock::default();
        assert_eq!(clock.fpt((-1, 2), 1e12).unwrap(), Some(2.));
        assert_eq!(clock.0.load(Ordering::Relaxed), 2);
        assert_eq!(clock.fpt((-1, 2), 2.).unwrap(), Some(2.));
        assert_eq!(clock.fpt((-1, 2), 1.75).unwrap(), None);
        assert_eq!(
            clock.path(1.75).unwrap(),
            (vec![0., 1., 1.75], vec![0, 1, 1])
        );
        assert_eq!(clock.path(2.).unwrap(), (vec![0., 1., 2.], vec![0, 1, 2]));
    }
}
