#[cfg(not(test))]
use cuda_device::{
    SharedArray,
    atomic::{AtomicOrdering, DeviceAtomicF32},
    thread, warp,
};

// Reserve the last increment even when duration is an exact multiple of dt.
pub(super) fn full_steps(duration: f32, dt: f32) -> u64 {
    let ratio = duration / dt;
    let whole = ratio as u64;
    if whole as f32 == ratio && whole > 0 {
        whole - 1
    } else {
        whole
    }
}

// All lanes, including padding lanes, must reach the barrier.
#[cfg(not(test))]
#[inline(always)]
pub(super) unsafe fn accumulate(out: *mut f32, value: f32) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let sum = warp::reduce_sum_f32(value);
    // Each warp owns one slot. Even inactive lanes participate in both reductions.
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    if warp::lane_id() == 0 {
        unsafe { *sums.add((tid / 32) as usize) = sum };
    }
    thread::sync_threads();
    if tid < 32 {
        let partial = if tid < 8 {
            unsafe { *sums.add(tid as usize) }
        } else {
            0.0
        };
        let total = warp::reduce_sum_f32(partial);
        if tid == 0 {
            unsafe { DeviceAtomicF32::from_ptr(out) }.fetch_add(total, AtomicOrdering::Relaxed);
        }
    }
}

// Parameter order is the cudarc launch ABI. The host normalizes the sum.
macro_rules! moment {
    ($name:ident ($($arg:ident: $ty:ty),*) => $process:ident($($param:expr),*) |$x:ident| $value:expr) => {
        #[cfg(not(test))]
        #[cuda_device::kernel]
        #[allow(clippy::too_many_arguments)] // Positional CUDA launch ABI.
        unsafe fn $name(out: *mut f32, $($arg: $ty,)* particles: u64, seed: u64) {
            let particle = cuda_device::thread::index_1d().get() as u64;
            let value = if particle < particles {
                let $x = $process($($param,)* seed, particle);
                $value
            } else {
                0.0
            };
            unsafe { crate::utils::accumulate(out, value) };
        }
    };
}
