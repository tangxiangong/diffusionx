use crate::{
    FloatExt, XResult,
    gpu::{
        GPUMoment, check_moment_params,
        metal::{BM_METALLIB, MetalLibrary, load_library},
    },
    simulation::continuous::Bm,
};
use objc2::rc::Retained;
use std::sync::LazyLock;

static LIBRARY: LazyLock<XResult<Retained<MetalLibrary>>> =
    LazyLock::new(|| load_library(BM_METALLIB));

subscribe_metal_gpu_function!(LIBRARY, mean, "mean", (start_position: f32, diffusivity: f32, duration: f32));

subscribe_metal_gpu_function!(LIBRARY, msd, "msd", (diffusivity: f32, duration: f32));

subscribe_metal_gpu_function!(LIBRARY, raw_moment, "raw_moment", (start_position: f32, diffusivity: f32, order: i32, duration: f32));

subscribe_metal_gpu_function!(LIBRARY, frac_raw_moment, "frac_raw_moment", (start_position: f32, diffusivity: f32, order: f32, duration: f32));

subscribe_metal_central_moment_gpu_function!(LIBRARY, central_moment, "central_moment", (start_position: f32, diffusivity: f32, duration: f32), i32);

subscribe_metal_frac_central_moment_gpu_function!(
    LIBRARY,
    frac_central_moment,
    "frac_central_moment",
    (
        start_position: f32,
        diffusivity: f32,
        duration: f32
    ),
    before_order = (),
    after_order = (start_position, diffusivity, duration)
);

impl<T: FloatExt> GPUMoment for Bm<T> {
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        check_moment_params(duration, particles, time_step)?;
        central_moment(
            self.get_start_position().to_f32().unwrap(),
            self.get_diffusion_coefficient().to_f32().unwrap(),
            duration,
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
        check_moment_params(duration, particles, time_step)?;
        raw_moment(
            self.get_start_position().to_f32().unwrap(),
            self.get_diffusion_coefficient().to_f32().unwrap(),
            order,
            duration,
            particles,
        )
    }

    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        check_moment_params(duration, particles, time_step)?;
        mean(
            self.get_start_position().to_f32().unwrap(),
            self.get_diffusion_coefficient().to_f32().unwrap(),
            duration,
            particles,
        )
    }

    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        check_moment_params(duration, particles, time_step)?;
        msd(
            self.get_diffusion_coefficient().to_f32().unwrap(),
            duration,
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
        check_moment_params(duration, particles, time_step)?;
        frac_central_moment(
            self.get_start_position().to_f32().unwrap(),
            self.get_diffusion_coefficient().to_f32().unwrap(),
            duration,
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
        check_moment_params(duration, particles, time_step)?;
        frac_raw_moment(
            self.get_start_position().to_f32().unwrap(),
            self.get_diffusion_coefficient().to_f32().unwrap(),
            order,
            duration,
            particles,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::GPUMoment;
    use crate::simulation::continuous::Bm;

    #[test]
    fn test_gpu_moment() {
        let bm = Bm::<f32>::default();
        bm.mean_gpu(1.0, 100, 0.1).unwrap();
        bm.msd_gpu(1.0, 100, 0.1).unwrap();
        bm.raw_moment_gpu(1.0, 2, 100, 0.1).unwrap();
        bm.frac_raw_moment_gpu(1.0, 1.4, 100, 0.1).unwrap();
        bm.central_moment_gpu(1.0, 2, 100, 0.1).unwrap();
        bm.frac_central_moment_gpu(1.0, 1.5, 100, 0.1).unwrap();
    }

    #[test]
    fn msd_gpu_is_independent_of_start_position() {
        let bm = Bm::new(5.0_f32, 0.75).unwrap();
        let msd = bm.msd_gpu(2.0, 65_536, 0.01).unwrap();
        assert!((msd - 3.0).abs() < 0.06, "{msd}");
    }
}
