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
/// For a non-Gaussian symmetric Lévy process, positive-order absolute moments
/// require order strictly below the stability index. The mean and positive-order
/// central moments require alpha > 1.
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

#[cfg(test)]
mod tests {
    use super::GPUMoment;
    use crate::{XError, XResult, simulation::continuous::Levy};

    fn assert_nonexistent(result: XResult<f32>) {
        assert!(matches!(result, Err(XError::Other(msg)) if msg == "Not Exist"));
    }

    #[test]
    fn levy_gpu_rejects_nonexistent_moments() {
        let cauchy = Levy::new(0.0_f32, 1.0).unwrap();
        let stable = Levy::new(0.0_f32, 1.5).unwrap();

        // None of these requests should launch a sampling kernel.
        assert_nonexistent(cauchy.mean_gpu(1.0, 1024, 0.1));
        assert_nonexistent(cauchy.raw_moment_gpu(1.0, 1, 1024, 0.1));
        assert_nonexistent(cauchy.frac_raw_moment_gpu(1.0, 1.0, 1024, 0.1));
        assert_nonexistent(cauchy.frac_central_moment_gpu(1.0, 0.25, 1024, 0.1));
        assert_nonexistent(stable.frac_raw_moment_gpu(1.0, 1.5, 1024, 0.1));
        assert_nonexistent(stable.frac_central_moment_gpu(1.0, 1.5, 1024, 0.1));
        assert_nonexistent(stable.frac_central_moment_gpu(1.0, 1.75, 1024, 0.1));
    }

    #[test]
    fn levy_gpu_gaussian_fractional_moment_above_two() {
        let gaussian = Levy::new(0.0_f32, 2.0).unwrap();
        // E |X_1|^3 = 8 / sqrt(pi) for the Gaussian limit with variance 2.
        let expected = 8.0 / std::f32::consts::PI.sqrt();
        let actual = gaussian.frac_raw_moment_gpu(1.0, 3.0, 65_536, 0.1).unwrap();
        assert!((actual - expected).abs() < 0.25, "{actual}");
    }
}
