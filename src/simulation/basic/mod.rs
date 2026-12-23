//! Traits and structs for stochastic processes
//!
//! ## Traits
//! - Continuous process [ContinuousProcess]
//! - Point process [PointProcess]
//! - Discrete process [DiscreteProcess]
//! - Moment [Moment]
//! - Inverse process [Inverse]
//!
//! ## Structs
//! - ContinuousTrajectory [ContinuousTrajectory]
//! - DiscreteTrajectory [DiscreteTrajectory]
//! - PointTrajectory [PointTrajectory]
//! - TAMSD [TAMSD]

mod continuous;
pub use continuous::*;

mod discrete;
pub use discrete::*;

mod point;
pub use point::*;

mod moment;
pub use moment::*;

mod tamsd;
pub use tamsd::*;

mod inverse;
pub use inverse::*;

mod functional;
pub use functional::*;

/// Mathematical structure relevant to continuing a single trajectory.
///
/// Choose the most specific applicable variant. A specialized sampler can
/// retain extra state or sample a complete path if no transition kernel is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessKind {
    /// No structural assumptions. Use the supplied stepper, or scan one
    /// complete trajectory when the process cannot be classified.
    Unknown,
    /// Stationary independent increments. Add fresh increments step by step
    /// (or event by event for compound Poisson processes), keeping the position.
    Levy,
    /// Markov in the observed state. Step using the current state and absolute
    /// time. Without a transition kernel, scan one complete path.
    Markov,
    /// Markov after state augmentation. Advance step by step while retaining
    /// hidden variables such as velocity, residual flight time or a random clock.
    AugmentedMarkov,
    /// Renewal process with independent, identically distributed (wait, jump)
    /// pairs. Advance at event times. Retain unfinished waits between observations.
    /// For dependent rewards supply an event stepper or select another class.
    Renewal,
    /// Conditioned Markov process. Step with the fixed terminal constraint,
    /// keeping the endpoint and any latent bridge coordinates for the whole path.
    ConditionedMarkov,
    /// History-dependent process. Sample a complete path once unless the
    /// sampler can preserve the required history, as with correlated noise.
    NonMarkov,
}
