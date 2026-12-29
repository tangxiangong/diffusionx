use crate::{
    FloatExt, XError, XResult,
    gpu::{CUDA_CTX, GPUMoment, LEVY_PTX},
    simulation::continuous::{Bm, Levy},
};
use cudarc::{
    driver::{CudaFunction, CudaModule},
    nvrtc::Ptx,
};
use rand::RngExt as _;
use std::sync::{Arc, LazyLock};

static MODULE: LazyLock<XResult<Arc<CudaModule>>> = LazyLock::new(|| {
    let ctx = CUDA_CTX.as_ref()?;
    let module = ctx.load_module(Ptx::from(LEVY_PTX))?;
    Ok(module)
});

static MEAN_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("mean")?;
    Ok(kernel)
});

static RAW_MOMENT_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("raw_moment")?;
    Ok(kernel)
});

static FRAC_RAW_MOMENT_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("frac_raw_moment")?;
    Ok(kernel)
});

static FRAC_CENTRAL_MOMENT_KERNEL: LazyLock<XResult<CudaFunction>> = LazyLock::new(|| {
    let module = MODULE.as_ref()?;
    let kernel = module.load_function("frac_central_moment")?;
    Ok(kernel)
});

subscribe_gpu_function!(MODULE, mean, MEAN_KERNEL, (alpha: f32, start_position: f32, scale: f32, inv_alpha: f32, one_minus_alpha_div_alpha: f32));

subscribe_gpu_function!(MODULE, raw_moment, RAW_MOMENT_KERNEL, (alpha: f32, start_position: f32, order: i32, scale: f32, inv_alpha: f32, one_minus_alpha_div_alpha: f32));

subscribe_gpu_function!(MODULE, frac_raw_moment, FRAC_RAW_MOMENT_KERNEL, (alpha: f32, start_position: f32, order: f32, scale: f32, inv_alpha: f32, one_minus_alpha_div_alpha: f32));

subscribe_central_moment_gpu_function!(MODULE, frac_central_moment, FRAC_CENTRAL_MOMENT_KERNEL, (alpha: f32, start_position: f32, scale: f32, inv_alpha: f32, one_minus_alpha_div_alpha: f32), f32);

impl<T: FloatExt> GPUMoment for Levy<T> {
    fn central_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            return bm.central_moment_gpu(duration, order, particles, time_step);
        }
        if alpha <= order as f32 || order < 0 {
            return Err(XError::Other("Not Exist".into()));
        }
        if order == 1 { Ok(0.0) } else { Ok(1.0) }
    }

    fn raw_moment_gpu(
        &self,
        duration: f32,
        order: i32,
        particles: usize,
        time_step: f32,
    ) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            return bm.raw_moment_gpu(duration, order, particles, time_step);
        }

        if alpha <= order as f32 {
            return Err(XError::Other("Not Exist".into()));
        }

        let inv_alpha = 1.0 / alpha;
        let one_minus_alpha_div_alpha = (1.0 - alpha) / alpha;

        if order == 1 {
            mean(
                alpha,
                self.get_start_position().to_f32().unwrap(),
                duration.powf(inv_alpha),
                inv_alpha,
                one_minus_alpha_div_alpha,
                particles,
            )
        } else if order == 0 {
            Ok(1.0)
        } else {
            raw_moment(
                alpha,
                self.get_start_position().to_f32().unwrap(),
                order,
                duration.powf(inv_alpha),
                inv_alpha,
                one_minus_alpha_div_alpha,
                particles,
            )
        }
    }

    fn msd_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            bm.msd_gpu(duration, particles, time_step)
        } else {
            Err(XError::Other("Not Exist".into()))
        }
    }

    fn mean_gpu(&self, duration: f32, particles: usize, time_step: f32) -> XResult<f32> {
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            return bm.mean_gpu(duration, particles, time_step);
        }

        if alpha <= 1.0 {
            return Err(XError::Other("Not Exist".into()));
        }

        let inv_alpha = 1.0 / alpha;
        let one_minus_alpha_div_alpha = (1.0 - alpha) / alpha;
        mean(
            alpha,
            self.get_start_position().to_f32().unwrap(),
            duration.powf(inv_alpha),
            inv_alpha,
            one_minus_alpha_div_alpha,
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
        crate::gpu::check_moment_params(duration, particles, time_step)?;
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            return bm.frac_central_moment_gpu(duration, order, particles, time_step);
        }
        if alpha <= 1.0 || alpha <= order {
            return Err(XError::Other("Not Exist".into()));
        }
        let inv_alpha = 1.0 / alpha;
        let one_minus_alpha_div_alpha = (1.0 - alpha) / alpha;
        frac_central_moment(
            alpha,
            self.get_start_position().to_f32().unwrap(),
            duration.powf(inv_alpha),
            inv_alpha,
            one_minus_alpha_div_alpha,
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
        let alpha = self.get_alpha().to_f32().unwrap();
        if (alpha - 2.0).abs() < f32::EPSILON {
            let bm = Bm::new(self.get_start_position().to_f32().unwrap(), 1.0f32)?;
            return bm.frac_raw_moment_gpu(duration, order, particles, time_step);
        }
        if alpha <= order {
            return Err(XError::Other("Not Exist".into()));
        }
        let inv_alpha = 1.0 / alpha;
        let one_minus_alpha_div_alpha = (1.0 - alpha) / alpha;
        frac_raw_moment(
            alpha,
            self.get_start_position().to_f32().unwrap(),
            order,
            duration.powf(inv_alpha),
            inv_alpha,
            one_minus_alpha_div_alpha,
            particles,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_limit_preserves_location_and_variance() {
        let levy = Levy::new(4f32, 2.0).unwrap();
        assert!((levy.mean_gpu(1.0, 65536, 0.1).unwrap() - 4.0).abs() < 0.05);
        assert!((levy.msd_gpu(1.0, 65536, 0.1).unwrap() - 2.0).abs() < 0.1);
    }

    #[test]
    fn cauchy_fractional_moment_scales_with_duration() {
        let levy = Levy::new(0f32, 1.0).unwrap();
        // E |X_t|^q = t^q / cos(pi q / 2) for a symmetric Cauchy process.
        let expected = 16f32.powf(0.25) / std::f32::consts::FRAC_PI_8.cos();
        let value = levy.frac_raw_moment_gpu(16.0, 0.25, 65536, 0.01).unwrap();
        assert!((value - expected).abs() < 0.06, "value={value}");
    }
}
