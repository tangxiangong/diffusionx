//! CUDA Ornstein–Uhlenbeck moment kernels.

#[macro_use]
#[cfg(not(test))]
mod utils;
#[cfg(not(test))]
mod math;
#[cfg(not(test))]
mod normal;
#[cfg(not(test))]
mod xorwow;
#[cfg(not(test))]
use crate::math::power;
#[cfg(not(test))]
use crate::normal::gaussian;

moment!(mean(location: f32, std_dev: f32)
    => gaussian(location, std_dev) |x| x);

moment!(msd(location: f32, std_dev: f32)
    => gaussian(location, std_dev) |delta| delta * delta);

moment!(raw_moment(location: f32, std_dev: f32, order: i32)
    => gaussian(location, std_dev) |x| power(x, order as f32));

moment!(frac_raw_moment(location: f32, std_dev: f32, order: f32)
    => gaussian(location, std_dev) |x| power(x.abs(), order));

moment!(central_moment(mean: f32, order: i32, location: f32, std_dev: f32)
    => gaussian(location, std_dev) |x| power(x - mean, order as f32));

moment!(frac_central_moment(mean: f32, order: f32, location: f32, std_dev: f32)
    => gaussian(location, std_dev) |x| power((x - mean).abs(), order));
