<div align=center>
<h1 aligh="center">
DiffusionX
</h1>
<p align="center">
A multi-threaded high-performance Rust library for random number generation and stochastic process simulation, with optional GPU acceleration.
</p>
<p align="center">
English | <a href="README-zh.md">简体中文</a>
</p>
<p align="center">
<a href="https://crates.io/crates/diffusionx"> <img alt="Crates.io Version" src="https://img.shields.io/crates/v/diffusionx?style=for-the-badge"> </a>
<a href="https://docs.rs/diffusionx"> <img alt="docs.rs" src="https://img.shields.io/docsrs/diffusionx?style=for-the-badge"> </a>
<img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/crates/l/diffusionx?style=for-the-badge">
<img alt="Downloads" src="https://img.shields.io/crates/d/diffusionx?style=for-the-badge">
</p>
</div>

## Implemented

### Random Number Generation

> [!NOTE]
> DiffusionX uses the high-quality [Xoshiro256++](https://prng.di.unimi.it/) random number generator as the common entropy source across all distributions.

- Normal distribution
- Uniform distribution
- Exponential distribution
- Poisson distribution
- $\alpha$-stable distribution

### Stochastic Processes Simulation

- Brownian motion
- $\alpha$-stable Lévy process
- Cauchy process
- $\alpha$-stable subordinator
- Inverse $\alpha$-stable subordinator
- Poisson process
- Fractional Brownian motion
- Continuous-time random walk
- Ornstein-Uhlenbeck process
- Langevin equation
- Generalized Langevin equation
- Subordinated Langevin equation
- Lévy walk
- Birth-death process
- Random walk
- Brownian excursion
- Brownian meander
- Gamma process
- Geometric Brownian motion
- Brownian yet non-Gaussian process

### GPU Acceleration (CUDA/Metal)

The acceleration includes moment calculation and random number generation.

- Brownian motion
- $\alpha$-stable Lévy process
- Ornstein-Uhlenbeck process
- $\alpha$-stable distribution

## Usage

### Random Number Generation

```rust
use diffusionx::random::{normal, uniform, stable};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Generate a normal random number with mean 0.0 and std 1.0
    let normal_sample = normal::rand(0.0, 1.0)?;
    // Generate 1000 standard normal random numbers
    let std_normal_samples = normal::standard_rands::<f64>(1000);

    // Generate a uniform random number in range [0, 10)
    let uniform_sample = uniform::range_rand(0..10)?;
    // Generate 1000 uniform random numbers in range [0, 1)
    let std_uniform_samples = uniform::standard_rands(1000);

    // Generate 1000 standard stable random numbers
    let stable_samples = stable::standard_rands(1.5, 0.5, 1000)?;

    Ok(())
}
```

### Stochastic Process Simulation

```rust
use diffusionx::simulation::{prelude::*, continuous::Bm};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create standard Brownian motion object
    let bm = Bm::default();
    // Create trajectory with duration 1.0
    let traj = bm.duration(1.0)?;
    // Simulate Brownian motion trajectory with time step 0.01
    let (times, positions) = traj.simulate(0.01)?;
    println!("times: {:?}", times);
    println!("positions: {:?}", positions);

    // Calculate first-order raw moment with 1000 particles and time step 0.01
    let mean = traj.raw_moment(1, 1000, 0.01)?;
    println!("mean: {mean}");
    // Calculate second-order central moment with 1000 particles and time step 0.01
    let msd = traj.central_moment(2, 1000, 0.01)?;
    println!("MSD: {msd}");
    // Calculate EATAMSD with duration 100.0, delta 1.0, 10000 particles, time step 0.1,
    // and Gauss-Legendre quadrature order 10
    let eatamsd = bm.eatamsd(100.0, 1.0, 10000, 0.1, 10)?;
    println!("EATAMSD: {eatamsd}");
    // Calculate first passage time of Brownian motion with boundaries at -1.0 and 1.0
    let fpt = bm.fpt((-1.0, 1.0), 1000.0, 0.01)?;
    println!("fpt: {fpt:?}");
    Ok(())
}
```

### Visualization

> [!NOTE]
> The visualization requires the `visualize` feature to be enabled.
> ```toml
> # In your Cargo.toml
> [dependencies]
> diffusionx = { version = "*", features = ["visualize"] }
> ```

```rust
use diffusionx::{
    simulation::{continuous::Bm, prelude::*},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create Brownian motion trajectory
    let bm = Bm::default();
    let traj = bm.duration(10.0)?;

    // Configure and create visualization
    let config = PlotConfigBuilder::default()
    .time_step(0.01)
    .output_path("brownian_motion.png")
    .caption("Brownian Motion Trajectory")
    .x_label("t")
    .y_label("B")
    .legend("bm")
    .size((800, 600))
    .backend(PlotterBackend::BitMap)
    .build()?;

    // Generate plot
    traj.plot(&config)?;

    Ok(())
}
```

### GPU Acceleration

> [!NOTE]
> This requires one of the `metal`, `cuda` or `cuda-oxide` features to be enabled.
> ```toml
> # In your Cargo.toml
> [dependencies]
> diffusionx = { version = "*", features = ["cuda"] }
> ```

```rust
use diffusionx::{
    simulation::continuous::Bm,
    gpu::GPUMoment,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bm = Bm::<f32>::default();

    // GPU-accelerated moment calculations
    let mean = bm.mean_gpu(1.0, 100_000, 0.01)?;
    let msd = bm.msd_gpu(1.0, 100_000, 0.01)?;
    let raw_moment = bm.raw_moment_gpu(1.0, 2, 100_000, 0.01)?;
    let central_moment = bm.central_moment_gpu(1.0, 2, 100_000, 0.01)?;

    // Fractional moments are also supported
    let frac_raw = bm.frac_raw_moment_gpu(1.0, 1.5, 100_000, 0.01)?;
    let frac_central = bm.frac_central_moment_gpu(1.0, 1.5, 100_000, 0.01)?;

    println!("Mean: {mean}, MSD: {msd}");
    Ok(())
}
```

#### Rust CUDA kernels

The `diffusionx` package includes the Rust kernel sources. Enabling `cuda-oxide`
builds `bm.ptx`, `ou.ptx`, `levy.ptx` and `random.ptx` in Cargo's output directory.
The host uses the same `cudarc` launches and cuRAND
uniform and normal generators as `cuda`. Install the [cuda-oxide prerequisites](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html)
and run the following from the repository root on a CUDA machine.

```sh
rustup toolchain install 1.99.1 --component rustc-dev,llvm-tools,rust-src
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git --rev 6450374d9b346a46c0de11f283ebd4d8db036622 cargo-oxide
cargo test --features cuda-oxide --lib gpu::cuda
```

Run `cargo test --test cuda_kernels` from the repository root to test the
kernel arithmetic on the CPU without a CUDA installation.

## Architecture and Extensibility

DiffusionX is designed with a trait-based system for high extensibility and performance:

### Core Traits

- `ContinuousProcess`: Base trait for continuous stochastic processes
- `PointProcess`: Base trait for point processes
- `DiscreteProcess`: Base trait for discrete stochastic processes
- `Moment`: Trait for statistical moments calculation, including (fractional) raw and central moments
- `Visualize`: Trait for plotting process trajectories
- `GPUMoment`: Trait for simulating the (fractional) moments in CUDA.

The `GPUMoment` trait provides GPU-accelerated statistical moment calculations. It is implemented for:
- `Bm<T>` - Brownian Motion
- `OrnsteinUhlenbeck<T>` - Ornstein-Uhlenbeck Process
- `Levy<T>` - Lévy Process

| Method | Description |
|--------|-------------|
| `mean_gpu(duration, particles, time_step)` | Calculate mean (first raw moment) |
| `msd_gpu(duration, particles, time_step)` | Calculate mean squared displacement (second central moment) |
| `raw_moment_gpu(duration, order, particles, time_step)` | Calculate raw moment of integer order |
| `central_moment_gpu(duration, order, particles, time_step)` | Calculate central moment of integer order |
| `frac_raw_moment_gpu(duration, order, particles, time_step)` | Calculate raw moment of fractional order |
| `frac_central_moment_gpu(duration, order, particles, time_step)` | Calculate central moment of fractional order |

### Extending with Custom Processes

1. Adding a New Continuous Process:
   ```rust
   use diffusionx::{XResult, simulation::prelude::*};

   #[derive(Debug, Clone)]
   struct UnitDrift;

   impl ContinuousProcess for UnitDrift {
       fn process_kind(&self) -> ProcessKind {
           ProcessKind::Levy
       }

       fn start(&self) -> f64 {
           0.0
       }

       fn simulate(&self, duration: f64, step: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
           grid_stepper(self.start(), duration, step, |x, _, dt| Ok(x + dt))?.collect()
       }
   }
   ```

2. Implementing `ContinuousProcess` trait automatically provides
    - mean `mean`
    - msd `msd`
    - (fractional) raw moment `raw_moment` (`frac_raw_moment`)
    - (fractional) central moment `central_moment` (`frac_central_moment`)
    - first passage time `fpt`
    - occupation time `occupation_time`
    - TAMSD `tamsd`
    - visualization `plot`

The full example implementing the CIR process is [here](./examples/CIR.rs).

### First passage time

For both `ContinuousProcess` and `PointProcess`, `process_kind()` is optional
and defaults to `ProcessKind::Unknown`. **We recommend implementing it when
you know the mathematical class of your process.** Without a stepper, FPT
uses this classification to select an algorithm. `Unknown` scans one complete
trajectory without assuming independent increments.

All built-in processes supply a stepper. Custom processes can use the same
first-exit loop by implementing the optional method below.

| Trait | Optional method | Behavior when it returns `Ok(None)` |
| --- | --- | --- |
| `ContinuousProcess` | `stepper(duration, time_step, domain)` | Lévy processes add independent displacements. Other classes sample one complete path. |
| `PointProcess` | `event_stepper(duration)` | Lévy and renewal processes draw independent (wait, jump) pairs via `simulate_with_step(1)`. Other classes sample one duration path. |

A supplied iterator takes priority for every class. Each iterator owns the
state of one trajectory and yields finite `(time, position)` samples at strictly
increasing times. Include time zero and the exact horizon unless an exit
occurs first. FPT propagates sampling errors and rejects missing endpoints.
Use `grid_stepper`
to supply a transition receiving the current position, absolute time and actual
step length, or `event_steps` to supply a waiting time and a jump. See the
[CIR example](examples/CIR.rs) for a custom transition.

Point processes must implement `simulate_with_duration` with a single path,
including the state at the horizon. Use `Renewal` without a stepper only when
successive waiting-time and jump pairs are independent and identically distributed.
In this case, `simulate_with_step(1)` must return the initial sample at time
zero and one event. FPT and its moments do not require the process to be `Clone`.

For FBM with H ≠ 0.5, the [Hosking recursion](https://prac.im.pwr.wroc.pl/~burnecki/Materials/Dieker2004.pdf#page=19)
generates correlated increments on demand on a uniform grid with spacing
`duration / ceil(duration / time_step)`. Reaching step k takes O(k²) total
work and O(k) memory. Brownian excursions and meanders use
[three-dimensional Bessel bridges](https://statistics.berkeley.edu/sites/default/files/tech-reports/503.pdf#page=15)
with a fixed unit horizon. Call `fpt(domain, 1.0, time_step)` for the entire unit interval.

`fpt` returns the first observed time outside the open interval, including
time zero and the horizon, or `None` if no exit is observed. Grid sampling can
miss crossings between observations. The raw and central moments on
`FirstPassageTime` use `min(exit_time, max_duration)` for every particle.
For example, an exit at 2 and a particle still inside at 10 give a capped
mean of 6 and a second central moment of 16.

### Simulation conventions

- Stable noise follows the [S1 parameterization](https://alfa.im.pwr.edu.pl/~hugo/publ/SFB2005-008_Borak_Haerdle_Weron.pdf#page=10).
  A skew index-one increment over time `h` is
  $h(Z + 2\beta\log(h)/\pi)$ for a standard S1 variate $Z$.
  A symmetric index-two increment has variance $2h$.
- `Subordinator`, `InvSubordinator` and `SubordinatedLangevin` require
  $0 < \alpha < 1$. The positive clock has unit S1 scale at time one and
  $E[\exp(-s S_t)] = \exp(-t s^\alpha / \cos(\pi\alpha/2))$.
  The inverse interpolates one nondecreasing forward path. For a custom
  forward process, provide a lazy stepper if a single path of the requested
  duration may not reach the target. Insufficient coverage returns an error.
- `BirthDeath` starts at zero. At zero only births occur, at rate λ.
  Above zero the rates of birth and death are λ and μ. The process is Markov.
  Point-process occupation time credits each wait to the state before the jump.
- `BnG` evolves the latent OU variable with its own drift. Its OU transition
  is exact and the integrated diffusivity uses trapezoidal quadrature.
  Langevin equations use the coefficients at the beginning of each step.
- `GeometricBm` preserves the sign of a nonzero initial value by advancing
  the log magnitude. Zero is absorbing. Unrepresentable values produce
  a sampling error, including underflow to zero.
- Brownian excursions and meanders use a unit interval. A duration below
  one returns a prefix. Lévy walks retain direction and residual flight time
  between observations. At α = 1, Lévy walks and CTRW use exponential waits.

## Benchmark

Performance benchmark tests compare the Rust, C++, Julia, and Python implementations, which can be found [here](https://github.com/tangxiangong/diffusionx-benches).

## License

Licensed under either of:

 * Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.

---
Dedicated to my brief yet unforgettable years in LZU and to XX.

Once I dreamt that we were dear to each other, I woke to find that we were strangers. Alas, in dreams, I wouldn’t even dare to long for such closeness.
