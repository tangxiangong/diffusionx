use crate::{
    FloatExt, XResult,
    gpu::{CUDA_CTX, GPUMoment, OU_PTX},
    simulation::continuous::OrnsteinUhlenbeck as OU,
};
use cudarc::{
    driver::{CudaFunction, CudaModule},
    nvrtc::Ptx,
};
use rand::RngExt as _;
use std::sync::{Arc, LazyLock};

static MODULE: LazyLock<XResult<Arc<CudaModule>>> = LazyLock::new(|| {
    let ctx = CUDA_CTX.as_ref()?;
    let module = ctx.load_module(Ptx::from(OU_PTX))?;
    Ok(module)
});

static MEAN_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("mean")?;
    Ok(kernel)
});

static MSD_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("msd")?;
    Ok(kernel)
});

static RAW_MOMENT_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("raw_moment")?;
    Ok(kernel)
});

static FRAC_RAW_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("frac_raw_moment")?;
    Ok(kernel)
});

static CENTRAL_MOMENT_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("central_moment")?;
    Ok(kernel)
});

static FRAC_CENTRAL_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("frac_central_moment")?;
    Ok(kernel)
});

subscribe_gpu_function!(MODULE, mean, MEAN_KERNEL, (location: f32, std_dev: f32));

subscribe_gpu_function!(MODULE, msd, MSD_KERNEL, (location: f32, std_dev: f32));

subscribe_gpu_function!(MODULE, raw_moment, RAW_MOMENT_KERNEL, (location: f32, std_dev: f32, order: i32));

subscribe_gpu_function!(MODULE, frac_raw_moment, FRAC_RAW_KERNEL, (location: f32, std_dev: f32, order: f32));

subscribe_central_moment_gpu_function!(MODULE, central_moment, CENTRAL_MOMENT_KERNEL, (location: f32, std_dev: f32), i32);

subscribe_central_moment_gpu_function!(MODULE, frac_central_moment, FRAC_CENTRAL_KERNEL, (location: f32, std_dev: f32), f32);

fn terminal_params<T: FloatExt>(ou: &OU<T>, duration: f32) -> (f32, f32) {
    let (decay, std_dev) = crate::simulation::continuous::ou_step_params(
        ou.get_theta().to_f32().unwrap(),
        ou.get_sigma().to_f32().unwrap(),
        duration,
    );
    (ou.get_start_position().to_f32().unwrap() * decay, std_dev)
}

impl<T: FloatExt> GPUMoment for OU<T> {
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let (location, std_dev) = terminal_params(self, duration);
        central_moment(location, std_dev, order, particles)
    }

    fn raw_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let (location, std_dev) = terminal_params(self, duration);
        raw_moment(location, std_dev, order, particles)
    }

    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let (location, std_dev) = terminal_params(self, duration);
        mean(location, std_dev, particles)
    }

    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let theta = self.get_theta().to_f32().unwrap();
        let shift = self.get_start_position().to_f32().unwrap() * (-theta * duration).exp_m1();
        let (_, std_dev) = terminal_params(self, duration);
        msd(shift, std_dev, particles)
    }

    fn frac_central_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let (location, std_dev) = terminal_params(self, duration);
        frac_central_moment(location, std_dev, order, particles)
    }

    fn frac_raw_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let (location, std_dev) = terminal_params(self, duration);
        frac_raw_moment(location, std_dev, order, particles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_moments_distinguish_position_from_displacement() {
        let ou = OU::new(std::f32::consts::LN_2, 0.0, 6.0).unwrap();
        for dt in [1.0, 0.0001] {
            let n = 1025;
            let t = 2.0;
            assert!((ou.mean_gpu(t, n, dt).unwrap() - 1.5).abs() < 1e-5);
            assert!((ou.msd_gpu(t, n, dt).unwrap() - 20.25).abs() < 1e-4);
            assert!((ou.raw_moment_gpu(t, 2, n, dt).unwrap() - 2.25).abs() < 1e-5);
            assert!((ou.frac_raw_moment_gpu(t, 0.5, n, dt).unwrap() - 1.5f32.sqrt()).abs() < 1e-5);
            assert!(ou.central_moment_gpu(t, 2, n, dt).unwrap().abs() < 1e-5);
            assert!(ou.frac_central_moment_gpu(t, 1.5, n, dt).unwrap().abs() < 1e-5);
        }
    }

    #[test]
    fn zero_drift_uses_squared_noise_amplitude() {
        let ou = OU::new(0.0f32, -2.0, 5.0).unwrap();
        let msd = ou.msd_gpu(0.5, 65536, 0.5).unwrap();
        assert!((msd - 2.0).abs() < 0.1, "msd={msd}");
    }
}
