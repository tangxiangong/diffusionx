//! CPU arithmetic tests for the Rust CUDA kernels.

#[macro_use]
#[path = "../kernels/cuda-kernel-rs/utils.rs"]
mod utils;
#[path = "../kernels/cuda-kernel-rs/math.rs"]
mod math;
#[path = "../kernels/cuda-kernel-rs/normal.rs"]
mod normal;
#[path = "../kernels/cuda-kernel-rs/philox.rs"]
mod philox;
#[path = "../kernels/cuda-kernel-rs/xorwow.rs"]
mod xorwow;

#[path = "../kernels/cuda-kernel-rs/bm.rs"]
mod bm;
#[path = "../kernels/cuda-kernel-rs/levy.rs"]
mod levy;
#[path = "../kernels/cuda-kernel-rs/ou.rs"]
mod ou;
#[path = "../kernels/cuda-kernel-rs/random.rs"]
mod random;
