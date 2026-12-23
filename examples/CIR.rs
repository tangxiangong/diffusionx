#[cfg(feature = "io")]
use diffusionx::utils::write_csv;
use diffusionx::{FloatExt, XError, XResult, simulation::prelude::*};
use rand_distr::{Distribution, StandardNormal};

/// Cox-Ingersoll-Ross (CIR) process
///
/// $$ dX_t = \kappa (\theta - X_t) dt + \sigma \sqrt{X_t} dW_t $$
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone)]
struct CIR<T: FloatExt = f64> {
    /// speed of mean reversion
    kappa: T,
    /// long-term mean
    theta: T,
    /// volatility
    sigma: T,
    /// initial position
    init: T,
}

impl<T: FloatExt> CIR<T> {
    fn advance(&self, x: T, dt: T, noise: T) -> T {
        let drift = self.kappa * (self.theta - x);
        let diffusivity = self.sigma * dt.sqrt() * x.sqrt();
        (x + (drift * dt + diffusivity * noise)).max(T::zero())
    }

    fn new(kappa: T, theta: T, sigma: T, init: T) -> XResult<Self>
    where
        T: std::fmt::Debug,
    {
        if !init.is_finite()
            || init < T::zero()
            || !sigma.is_finite()
            || sigma < T::zero()
            || !theta.is_finite()
            || theta < T::zero()
        {
            return Err(XError::InvalidParameters(
                "CIR requires finite nonnegative initial value, mean and volatility".into(),
            ));
        }
        if !kappa.is_finite() || kappa <= T::zero() {
            return Err(XError::InvalidParameters(format!(
                "The parameter `kappa` must be positive, but got {kappa:?}"
            )));
        }
        Ok(Self {
            kappa,
            theta,
            sigma,
            init,
        })
    }
}

impl<T: FloatExt> ContinuousProcess<T> for CIR<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        ProcessKind::Markov
    }

    fn start(&self) -> T {
        self.init
    }

    fn stepper(&self, duration: T, step: T, _domain: (T, T)) -> XResult<Option<Stepper<'_, T>>> {
        let mut rng = rand::rng();
        grid_stepper(self.init, duration, step, move |x, _, dt| {
            Ok(self.advance(x, dt, StandardNormal.sample(&mut rng)))
        })
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        self.stepper(duration, time_step, (T::zero(), T::infinity()))?
            .ok_or(diffusionx::SimulationError::Unknown)?
            .collect()
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        let end = self
            .stepper(duration, time_step, (T::zero(), T::infinity()))?
            .ok_or(diffusionx::SimulationError::Unknown)?
            .try_fold(self.init, |_, sample| sample.map(|(_, x)| x))?;
        Ok(end - self.init)
    }
}

fn main() -> XResult<()> {
    let duration = 10.0;
    let particles = 10_000;
    let time_step = 0.01;
    let cir = CIR::new(1.0, 1.0, 1.0, 0.5)?;

    #[allow(unused)]
    let (t, x) = cir.simulate(duration, time_step)?;
    #[cfg(feature = "io")]
    write_csv("tmp/CIR.csv", &t, &x)?;
    // mean
    let mean = cir.mean(duration, particles, time_step)?; // or let mean = traj.raw_moment(1, particles, time_step)?;
    println!("mean: {mean}");
    // msd
    let msd = cir.msd(duration, particles, time_step)?; // or let msd = traj.central_moment(2, particles, time_step)?;
    println!("MSD: {msd}");
    // FPT
    let max_duration = 1000.0;
    let fpt = cir
        .fpt((-1.0, 1.0), max_duration, time_step)?
        .unwrap_or(-1.0);
    println!("FPT: {fpt}");
    // occupation time
    let occupation_time = cir.occupation_time((-1.0, 1.0), duration, time_step)?;
    println!("Occupation Time: {occupation_time}");
    // TAMSD
    let slag = 1.0;
    let quad_order = 10;
    let tamsd = TAMSD::new(&cir, duration, slag)?;
    let eatamsd = tamsd.mean(particles, time_step, quad_order)?;
    println!("EATAMSD: {eatamsd}");

    #[cfg(feature = "visualize")]
    {
        let traj = cir.duration(duration)?;
        // Visualization
        let config = PlotConfigBuilder::default()
            .time_step(time_step)
            .output_path("tmp/CIR.svg")
            .caption("CIR")
            .show_grid(false)
            .x_label("t")
            .y_label("r")
            .legend("CIR")
            .backend(PlotterBackend::SVG)
            .build()
            .unwrap();
        traj.plot(&config)?;
    }
    Ok(())
}
