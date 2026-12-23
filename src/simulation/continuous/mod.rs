//! Continuous processes
//!
//! - Brownian motion [Bm]
//! - Fractional Brownian motion [FBm]
//! - Generalized Langevin equation [GeneralizedLangevin]
//! - Langevin equation [Langevin]
//! - Lévy process [Levy] and [AsymmetricLevy]
//! - Cauchy process [Cauchy] and [AsymmetricCauchy]
//! - Ornstein-Uhlenbeck process [OrnsteinUhlenbeck]
//! - Subordinator [Subordinator]
//! - Inverse subordinator [InvSubordinator]
//! - Brownian bridge [BrownianBridge]
//! - Brownian excursion [BrownianExcursion]
//! - Brownian meander [BrownianMeander]
//! - Gamma process [Gamma]
//! - Geometric Brownian motion [GeometricBm]
//! - Lévy walk [LevyWalk]
//! - Brownian yet non-Gaussian process [BnG]

pub mod bm;
pub use bm::*;

pub mod fbm;
pub use fbm::*;

pub mod generalized_langevin;
pub use generalized_langevin::*;

pub mod langevin;
pub use langevin::*;

pub mod levy;
pub use levy::*;

pub mod ou;
pub use ou::*;

pub mod subordinator;
pub use subordinator::*;

pub mod brownian_bridge;
pub use brownian_bridge::*;

pub mod brownian_excursion;
pub use brownian_excursion::*;

pub mod brownian_meander;
pub use brownian_meander::*;

pub mod cauchy;
pub use cauchy::*;

pub mod gamma;
pub use gamma::*;

pub mod geometric_bm;
pub use geometric_bm::*;

/// Lévy walk process with coupled waiting times and jump lengths.
pub mod levy_walk;
pub use levy_walk::*;

pub mod bng;
pub use bng::*;

use crate::{
    FloatExt, SimulationError, XResult,
    simulation::basic::{ContinuousProcess, Stepper},
};

// These helpers are only for built-ins whose transition kernel is the stepper.
// Do not use the generic full-path fallback here: that would recurse into simulate.
fn steps<T: FloatExt>(
    process: &impl ContinuousProcess<T>,
    duration: T,
    step: T,
) -> XResult<Stepper<'_, T>> {
    process
        .stepper(duration, step, (T::neg_infinity(), T::infinity()))?
        .ok_or_else(|| SimulationError::Unknown.into())
}

fn path<T: FloatExt>(
    process: &impl ContinuousProcess<T>,
    duration: T,
    step: T,
) -> XResult<(Vec<T>, Vec<T>)> {
    steps(process, duration, step)?.collect()
}

fn displacement<T: FloatExt>(
    process: &impl ContinuousProcess<T>,
    duration: T,
    step: T,
) -> XResult<T> {
    let start = process.start();
    let end =
        steps(process, duration, step)?.try_fold(start, |_, sample| sample.map(|(_, x)| x))?;
    Ok(end - start)
}
