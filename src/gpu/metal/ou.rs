use crate::{
    FloatExt, XResult,
    gpu::{
        GPUMoment, check_moment_params,
        metal::{MetalLibrary, OU_METALLIB, load_library},
    },
    simulation::continuous::{OrnsteinUhlenbeck as OU, ou_step_params},
};
use objc2::rc::Retained;
use std::sync::LazyLock;

static LIBRARY: LazyLock<XResult<Retained<MetalLibrary>>> =
    LazyLock::new(|| load_library(OU_METALLIB));

subscribe_metal_gpu_function!(LIBRARY, mean, "mean", (start_position: f32, decay: f32, std_dev: f32));

subscribe_metal_gpu_function!(LIBRARY, msd, "msd", (start_position: f32, decay: f32, std_dev: f32));

subscribe_metal_gpu_function!(LIBRARY, raw_moment, "raw_moment", (start_position: f32, decay: f32, std_dev: f32, order: i32));

subscribe_metal_gpu_function!(LIBRARY, frac_raw_moment, "frac_raw_moment", (start_position: f32, decay: f32, std_dev: f32, order: f32));

subscribe_metal_central_moment_gpu_function!(LIBRARY, central_moment, "central_moment", (start_position: f32, decay: f32, std_dev: f32), i32);

subscribe_metal_frac_central_moment_gpu_function!(
    LIBRARY,
    frac_central_moment,
    "frac_central_moment",
    (
        start_position: f32,
        decay: f32,
        std_dev: f32
    ),
    before_order = (),
    after_order = (start_position, decay, std_dev)
);

fn terminal_params<T: FloatExt>(
    process: &OU<T>,
    duration: f32,
    particles: usize,
    time_step: f32,
) -> XResult<(f32, f32)> {
    check_moment_params(duration, particles, time_step)?;
    Ok(ou_step_params(
        process.get_theta().to_f32().unwrap(),
        process.get_sigma().to_f32().unwrap(),
        duration,
    ))
}

impl<T: FloatExt> GPUMoment for OU<T> {
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        central_moment(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            order,
            particles,
        )
    }

    fn raw_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        raw_moment(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            order,
            particles,
        )
    }

    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        mean(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            particles,
        )
    }

    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        msd(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            particles,
        )
    }

    fn frac_central_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        frac_central_moment(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            order,
            particles,
        )
    }

    fn frac_raw_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        let (decay, std_dev) = terminal_params(self, duration, particles, time_step)?;
        frac_raw_moment(
            self.get_start_position().to_f32().unwrap(),
            decay,
            std_dev,
            order,
            particles,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::GPUMoment;
    use crate::simulation::continuous::OrnsteinUhlenbeck;

    #[test]
    fn test_gpu_moment() {
        let ou = OrnsteinUhlenbeck::<f32>::default();
        ou.mean_gpu(1.0, 100, 0.1).unwrap();
        ou.msd_gpu(1.0, 100, 0.1).unwrap();
        ou.raw_moment_gpu(1.0, 2, 100, 0.1).unwrap();
        ou.frac_raw_moment_gpu(1.0, 1.4, 100, 0.1).unwrap();
        ou.central_moment_gpu(1.0, 2, 100, 0.1).unwrap();
        ou.frac_central_moment_gpu(1.0, 1.5, 100, 0.1).unwrap();
    }

    #[test]
    fn gpu_moments_use_exact_transition_and_distinguish_position_from_displacement() {
        let ou = OrnsteinUhlenbeck::new(1.0_f32, 0.0, 3.0).unwrap();
        let terminal = 3.0 * (-1.0_f32).exp();
        let displacement = terminal - 3.0;

        for time_step in [0.9, 0.1] {
            let mean = ou.mean_gpu(1.0, 256, time_step).unwrap();
            let msd = ou.msd_gpu(1.0, 256, time_step).unwrap();
            let raw = ou.raw_moment_gpu(1.0, 2, 256, time_step).unwrap();
            assert!((mean - terminal).abs() < 1.0e-5, "{mean}");
            assert!((msd - displacement.powi(2)).abs() < 1.0e-5, "{msd}");
            assert!((raw - terminal.powi(2)).abs() < 1.0e-5, "{raw}");
        }
    }

    #[test]
    fn gpu_zero_reversion_uses_volatility_squared() {
        let ou = OrnsteinUhlenbeck::new(0.0_f32, -2.0, 5.0).unwrap();
        let msd = ou.msd_gpu(0.5, 65_536, 0.01).unwrap();
        assert!((msd - 2.0).abs() < 0.05, "{msd}");
    }
}
