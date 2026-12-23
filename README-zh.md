<div align=center>
<h1 aligh="center">
DiffusionX
</h1>
<p align="center">
一个多线程高性能的 Rust 随机数生成和随机过程模拟库，支持可选的 GPU 加速</p>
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

## 已实现

### 随机数生成

> [!NOTE]
> DiffusionX 使用高质量的 [Xoshiro256++](https://prng.di.unimi.it/) 随机数生成器作为所有分布的公共熵源。

- 正态分布
- 均匀分布
- 指数分布
- 泊松分布
- $\alpha$-稳定分布

### 随机过程模拟

- 布朗运动
- $\alpha$-稳定 Lévy 过程
- 柯西过程
- $\alpha$-稳定从属过程
- 逆 $\alpha$-稳定从属过程
- 泊松过程
- 分数布朗运动
- 连续时间随机游走
- Ornstein-Uhlenbeck 过程
- Langevin 方程
- 广义 Langevin 方程
- 从属 Langevin 方程
- Lévy 行走
- 生灭过程
- 随机游走
- 布朗桥
- Brownian meander
- Brownian excursion
- 伽马过程
- 几何布朗运动
- 布朗非高斯过程

### GPU 加速 (CUDA/Metal)

- 布朗运动
- $\alpha$-稳定 Lévy 过程
- Ornstein-Uhlenbeck 过程
- $\alpha$-稳定分布随机数生成

## 快速开始

### 随机数生成

```rust
use diffusionx::random::{normal, uniform, stable};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // N(0, 1) 正态分布随机数
    let normal_sample = normal::rand(0.0, 1.0)?;
    // 生成 1000 个标准正态分布随机数
    let std_normal_samples = normal::standard_rands::<f64>(1000);

    // 生成范围在 [0, 10) 的均匀分布随机数
    let uniform_sample = uniform::range_rand(0..10)?;
    // 生成 1000 个范围在 [0, 1) 的均匀分布随机数
    let std_uniform_samples = uniform::standard_rands(1000);

    // 生成 1000 个标准 $\alpha$-稳定分布随机数
    let stable_samples = stable::standard_rands(1.5, 0.5, 1000)?;

    Ok(())
}
```

### 随机过程模拟

```rust
use diffusionx::simulation::{prelude::*, continuous::Bm};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bm = Bm::default();
    // 创建持续时间为 1.0 的轨迹
    let traj = bm.duration(1.0)?;
    // 以时间步长 0.01 模拟布朗运动轨迹
    let (times, positions) = traj.simulate(0.01)?;
    println!("times: {:?}", times);
    println!("positions: {:?}", positions);

    // 计算一阶原始矩，使用 1000 个粒子和时间步长 0.01
    let mean = traj.raw_moment(1, 1000, 0.01)?;
    println!("mean: {mean}");
    // 计算二阶中心矩，使用 1000 个粒子和时间步长 0.01
    let msd = traj.central_moment(2, 1000, 0.01)?;
    println!("MSD: {msd}");
    // 计算持续时间为 100.0，delta 为 1.0，10000 个粒子，时间步长 0.1，
    // 以及 Gauss-Legendre 求积阶数为 10 的 EATAMSD
    let eatamsd = bm.eatamsd(100.0, 1.0, 10000, 0.1, 10)?;
    println!("EATAMSD: {eatamsd}");
    // 计算布朗运动在边界 -1.0 和 1.0 处的首次通过时间
    let fpt = bm.fpt((-1.0, 1.0), 1000.0, 0.01)?;
    println!("fpt: {fpt:?}");
    Ok(())
}
```

### 可视化

> [!NOTE]
> 可视化功能需要启用 `visualize` 特性。
> ```toml
> # 在你的 Cargo.toml 中
> [dependencies]
> diffusionx = { version = "*", features = ["visualize"] }
> ```

```rust
use diffusionx::{
    simulation::{continuous::Bm, prelude::*},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 创建布朗运动轨迹
    let bm = Bm::default();
    let traj = bm.duration(10.0)?;

    // 配置绘图参数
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

    // 生成绘图
    traj.plot(&config)?;

    Ok(())
}
```

### GPU 加速

三个 GPU 后端共用同一套 Rust API。在 `Cargo.toml` 中只能启用其中一个。

- **`cuda`** 使用 `nvcc` 编译 CUDA C++ 内核。请安装 CUDA Toolkit 并将 `nvcc` 加入 `PATH`。
- **`cuda-oxide`** 使用 [NVIDIA CUDA Oxide](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html) 编译 Rust 内核。除 CUDA Toolkit 外，还需安装下方的工具链。
- **`metal`** 面向 macOS 上的 Apple GPU，需具备 Apple Metal 工具链。

按需启用对应特性（可将 `"cuda"` 替换为 `"cuda-oxide"` 或 `"metal"`）。

```toml
[dependencies]
diffusionx = { version = "*", features = ["cuda"] }
```

使用 `cuda-oxide` 时，安装配套的固定版本 Rust 工具链与 `cargo-oxide`。

```sh
rustup toolchain install 1.99.1 --component rustc-dev,llvm-tools,rust-src
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git --rev 42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e cargo-oxide
```

本机构建且未设置 `CUDA_OXIDE_TARGET` 时，`cuda-oxide` 会自动检测第一张可见 GPU 的架构。如需指定其他目标架构或进行交叉编译，可设置 `CUDA_OXIDE_TARGET`，例如为 Tesla T4 构建时运行 `CUDA_OXIDE_TARGET=sm_75 cargo build --release`。

通过 `GPUMoment` trait 调用 GPU 加速方法。

```rust
use diffusionx::{gpu::GPUMoment, simulation::continuous::Bm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bm = Bm::<f32>::default();
    let mean = bm.mean_gpu(1.0, 100_000, 0.01)?;
    let msd = bm.msd_gpu(1.0, 100_000, 0.01)?;
    println!("Mean: {mean}, MSD: {msd}");
    Ok(())
}
```

## 架构与可扩展性

DiffusionX 是基于 trait 的系统设计，具有高度的可扩展性和性能：

### 核心 Trait

- `ContinuousProcess`: 连续随机过程的基础 trait
- `PointProcess`: 点过程的基础 trait
- `DiscreteProcess`: 离散随机过程的基础 trait
- `Moment`: 统计矩计算的 trait，包括（分数阶）原始矩和中心矩
- `Visualize`: 用于绘制过程轨迹的 trait
- `GPUMoment`: 用于在 GPU 上计算整数阶和分数阶矩的 trait。

`GPUMoment` trait 提供了 GPU 加速的统计矩计算。它被实现于：
- `Bm<T>` - 布朗运动
- `OrnsteinUhlenbeck<T>` - Ornstein-Uhlenbeck 过程
- `Levy<T>` - Lévy 过程

| 方法 | 描述 |
|--------|-------------|
| `mean_gpu(duration, particles, time_step)` | 计算均值（第一阶原始矩） |
| `msd_gpu(duration, particles, time_step)` | 计算相对初始位置的均方位移 |
| `raw_moment_gpu(duration, order, particles, time_step)` | 计算整数阶原始矩 |
| `central_moment_gpu(duration, order, particles, time_step)` | 计算整数阶中心矩 |
| `frac_raw_moment_gpu(duration, order, particles, time_step)` | 计算分数阶原始矩 |
| `frac_central_moment_gpu(duration, order, particles, time_step)` | 计算分数阶中心矩 |

### 扩展自定义过程

1. 添加新的连续过程：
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

2. 实现 `ContinuousProcess` trait 会自动提供以下功能：
    - 均值 `mean`
    - 均方位移 `msd`
    - (分数阶) 原始矩 `raw_moment` (`frac_raw_moment`)
    - (分数阶) 中心矩 `central_moment` (`frac_central_moment`)
    - 首次通过时间 `fpt`
    - 占用时间 `occupation_time`
    - TAMSD `tamsd`
    - 可视化 `plot`

完整的 CIR 过程实现示例见 [这里](./examples/CIR.rs)。

### 首次通过时间（FPT）

`ContinuousProcess` 和 `PointProcess` 的 `process_kind()` 均为可选方法，默认返回
`ProcessKind::Unknown`。**如果已知过程的数学类别，建议显式实现 `process_kind()`。**
未提供步进器时，FPT 会根据该分类选择算法。对于 `Unknown`，库只生成并扫描一条完整轨迹，不假设增量相互独立。

所有内置过程都提供步进器。自定义过程也可以实现下表中的可选方法，由库统一判断首次越界并提前停止。

| Trait | 可选方法 | 返回 `Ok(None)` 时的计算方式 |
| --- | --- | --- |
| `ContinuousProcess` | `stepper(duration, time_step, domain)` | Lévy 过程逐步累加独立增量，其他类别扫描一条完整轨迹。 |
| `PointProcess` | `event_stepper(duration)` | Lévy 过程和更新过程通过 `simulate_with_step(1)` 逐次独立采样等待时间和跳跃量，其他类别扫描一条覆盖指定时长的轨迹。 |

无论过程属于哪一类，FPT 都优先使用已提供的步进器。每个步进器保存一条轨迹的状态，从时刻零开始按严格递增的时间顺序返回
`(时间, 位置)`，两者均须为有限值。若未提前越界，轨迹必须包含截止时刻的样本。缺少端点、初始化或采样失败时，FPT 返回错误。

连续过程可使用 `grid_stepper`，根据当前位置、绝对时间和实际步长计算下一位置，具体见 [CIR 示例](./examples/CIR.rs)。
点过程可使用 `event_steps` 提供等待时间和跳跃量。点过程还必须实现 `simulate_with_duration`，沿同一条轨迹模拟至截止时刻，并包含该时刻的状态。
未提供步进器时，只有各次事件的“等待时间与跳跃量”二元组独立同分布，才适合声明为 `ProcessKind::Renewal`。
此时 `simulate_with_step(1)` 须返回零时刻的初始样本和一次事件。计算 FPT 及其矩无需实现 `Clone`。

当 H ≠ 0.5 时，分数布朗运动使用 [Hosking 递推](https://prac.im.pwr.wroc.pl/~burnecki/Materials/Dieker2004.pdf#page=19)
在间距为 `duration / ceil(duration / time_step)` 的均匀网格上按需生成相关增量。
推进到第 k 步的总时间复杂度为 O(k²)，空间复杂度为 O(k)。
布朗游程和布朗蜿蜒使用固定终点时刻为 1 的[三维贝塞尔桥](https://statistics.berkeley.edu/sites/default/files/tech-reports/503.pdf#page=15)。
对整个单位时间区间计算首次通过时间时，调用 `fpt(domain, 1.0, time_step)`。

`fpt` 返回首次观测到位置离开开区间的时刻。触及任一边界即算退出，初始时刻和截止时刻都参与判断。
若未观测到退出，则返回 `None`。离散采样可能漏掉两个采样点之间的越界。

`FirstPassageTime` 的原始矩和中心矩使用所有粒子的截断时间 `min(exit_time, max_duration)`。
例如，一个粒子在时刻 2 退出，另一个到截止时刻 10 仍未退出，两个样本分别按 2 和 10 计入，均值为 6，二阶中心矩为 16。

### 模拟约定

- 稳定噪声采用 [S1 参数化](https://alfa.im.pwr.edu.pl/~hugo/publ/SFB2005-008_Borak_Haerdle_Weron.pdf#page=10)。
  对于偏斜的 1 稳定过程，时长 $h$ 内的增量为 $h(Z + 2\beta\log(h)/\pi)$，其中 $Z$ 为标准 S1 随机变量。
  对称 2 稳定过程的增量方差为 $2h$。
- `Subordinator`、`InvSubordinator` 和 `SubordinatedLangevin` 要求 $0 < \alpha < 1$。
  正稳定从属过程在单位时间的 S1 尺度为 1，拉普拉斯变换为
  $E[\exp(-s S_t)] = \exp(-t s^\alpha / \cos(\pi\alpha/2))$。
  逆过程沿同一条非递减正向轨迹线性插值求逆。若自定义正向过程一次模拟可能无法达到目标值，建议提供按需生成样本的步进器。轨迹覆盖不足会返回错误。
- `BirthDeath` 从 0 开始。在 0 处只能出生，速率为 λ。状态为正时，出生和死亡的速率分别为 λ 和 μ。该过程属于马尔可夫过程。
  点过程的占用时间按跳跃前的状态累计每段等待时间。
- `BnG` 的隐变量按自身的 OU 漂移演化，采用精确 OU 转移并用梯形公式近似积分扩散率。
  Langevin 方程使用每一步起点的系数。
- `GeometricBm` 按位置绝对值的对数推进，保持非零初值的符号。零是吸收态。
  若数值超出浮点表示范围（包括下溢至零），采样会返回错误。
- 布朗游程和布朗蜿蜒定义在单位区间上，模拟时长小于 1 时返回相应的前缀。
  Lévy 行走在观测点之间保留飞行方向和剩余时间。α = 1 时，Lévy 行走和 CTRW 都采用指数等待时间。

## 基准性能测试

性能基准测试比较了 Rust、C++、Julia 和 Python 的实现，测试结果可以在 [这里](https://github.com/tangxiangong/diffusionx-benches) 找到。

## 开源许可证

双重许可，您可以选择以下任一许可证：

 * Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

### 贡献

除非你明确声明，否则你有意提交的任何贡献，
根据 Apache-2.0 许可证的定义，将按照上述双重许可进行授权，
且不附加任何额外条款或条件。
