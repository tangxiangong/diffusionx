use crate::XResult;

#[cfg(any(feature = "cuda", feature = "cuda-oxide"))]
mod cuda;
#[cfg(any(feature = "cuda", feature = "cuda-oxide"))]
pub use cuda::*;

#[cfg(feature = "metal")]
/// Metal GPU backend.
pub mod metal;
#[cfg(feature = "metal")]
pub use metal::*;

/// Validates the time grid and ensemble size before launching a moment kernel.
pub(crate) fn check_moment_params(duration: f32, particles: usize, time_step: f32) -> XResult<()> {
    crate::error::check_duration_time_step(duration, time_step)?;
    if particles == 0 {
        return Err(crate::error::SimulationError::InvalidParameters(
            "The particle count must be positive".into(),
        )
        .into());
    }
    Ok(())
}

/// GPU-accelerated moment estimators for supported continuous processes.
///
/// Each particle is sampled directly from its terminal distribution. The time
/// step must be finite, positive and at most the duration. It does not control
/// the number of draws. The duration and particle count must be positive.
/// Raw and central moments use terminal positions. MSD uses displacements.
pub trait GPUMoment {
    /// Get the raw moment of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    fn raw_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32>;

    /// Get the central moment of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32>;

    /// Get the mean of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32>;

    /// Get the mean square displacement of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration of the simulation.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32>;

    /// Get the fractional moment of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    /// * `duration` - The duration of the simulation.
    fn frac_raw_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32>;

    /// Get the fractional central moment of the simulation (GPU version)
    ///
    /// # Arguments
    ///
    /// * `order` - The order of the moment.
    /// * `particles` - The number of particles.
    /// * `time_step` - The time step of the simulation.
    /// * `duration` - The duration of the simulation.
    fn frac_central_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32>;
}
