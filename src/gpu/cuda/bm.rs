use crate::{
    FloatExt, XResult,
    gpu::{BM_PTX, CUDA_CTX, GPUMoment},
    simulation::continuous::Bm,
};
use cudarc::{
    driver::{CudaFunction, CudaModule},
    nvrtc::Ptx,
};
use rand::RngExt as _;
use std::sync::{Arc, LazyLock};

static MODULE: LazyLock<XResult<Arc<CudaModule>>> = LazyLock::new(|| {
    let ctx = CUDA_CTX.as_ref()?;
    let module = ctx.load_module(Ptx::from(BM_PTX))?;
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

fn std_dev<T: FloatExt>(bm: &Bm<T>, duration: f32) -> f32 {
    (2.0 * bm.get_diffusion_coefficient().to_f32().unwrap() * duration).sqrt()
}

impl<T: FloatExt> GPUMoment for Bm<T> {
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        central_moment(
            self.get_start_position().to_f32().unwrap(),
            std_dev(self, duration),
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
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        raw_moment(
            self.get_start_position().to_f32().unwrap(),
            std_dev(self, duration),
            order,
            particles,
        )
    }

    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        mean(
            self.get_start_position().to_f32().unwrap(),
            std_dev(self, duration),
            particles,
        )
    }

    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        msd(0.0, std_dev(self, duration), particles)
    }

    fn frac_central_moment_gpu(
        &self,
        duration: f32,
        order: f32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        frac_central_moment(
            self.get_start_position().to_f32().unwrap(),
            std_dev(self, duration),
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
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        frac_raw_moment(
            self.get_start_position().to_f32().unwrap(),
            std_dev(self, duration),
            order,
            particles,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::GPUMoment;
    use crate::simulation::continuous::Bm;

    #[test]
    fn msd_is_independent_of_start_and_time_grid() {
        let bm = Bm::new(4.0f32, 1.5).unwrap();
        for dt in [0.5, 0.0001] {
            let msd = bm.msd_gpu(0.5, 65536, dt).unwrap();
            assert!((msd - 1.5).abs() < 0.08, "msd={msd}");
        }
        assert!(bm.msd_gpu(0.5, 0, 0.1).is_err());
        assert!(bm.msd_gpu(0.5, 1, 1.0).is_err());
        assert!(bm.mean_gpu(0.5, 1, f32::NAN).is_err());
    }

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
}
