//! Fractional Brownian motion simulation

use crate::{
    FloatExt, SimulationError, XResult, check_duration_time_step,
    simulation::prelude::*,
    utils::{CirculantEmbedding, cumsum},
};
use rand_distr::{Distribution, StandardNormal};
use realfft::FftNum;

/// Fractional Brownian motion
#[derive(Debug, Clone)]
pub struct FBm<T: FloatExt = f64> {
    /// The starting position
    start_position: T,
    /// The Hurst exponent
    hurst_exponent: T,
}

impl<T: FloatExt> FBm<T> {
    /// Create a new `FBm`
    ///
    /// # Arguments
    ///
    /// * `start_position` - The starting position.
    /// * `hurst_exponent` - The Hurst exponent.
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::simulation::continuous::FBm;
    ///
    /// let fbm = FBm::new(10.0, 0.5).unwrap();
    /// ```
    pub fn new(start_position: T, hurst_exponent: T) -> XResult<Self> {
        if !hurst_exponent.is_finite() || hurst_exponent <= T::zero() || hurst_exponent >= T::one()
        {
            return Err(SimulationError::InvalidParameters(format!(
                "The `hurst_exponent` must be in the range (0, 1), got {hurst_exponent:?}"
            ))
            .into());
        }
        Ok(Self {
            start_position,
            hurst_exponent,
        })
    }

    /// Get the starting position
    pub fn get_start_position(&self) -> T {
        self.start_position
    }

    /// Get the Hurst exponent
    pub fn get_hurst_exponent(&self) -> T {
        self.hurst_exponent
    }
}

impl<T: FloatExt + FftNum> ContinuousProcess<T> for FBm<T>
where
    StandardNormal: Distribution<T>,
{
    fn process_kind(&self) -> ProcessKind {
        if self.hurst_exponent == T::from(0.5).unwrap() {
            ProcessKind::Levy
        } else {
            ProcessKind::NonMarkov
        }
    }

    fn start(&self) -> T {
        self.start_position
    }

    fn stepper(&self, duration: T, step: T, _domain: (T, T)) -> XResult<Option<Stepper<'_, T>>> {
        if self.hurst_exponent == T::from(0.5).unwrap() {
            let mut rng = rand::rng();
            return grid_stepper(self.start(), duration, step, move |x, _, dt| {
                Ok(x + dt.sqrt() * StandardNormal.sample(&mut rng))
            })
            .map(Some);
        }
        check_duration_time_step(duration, step)?;
        // A first exit can occur long before the full grid would exceed usize.
        // If the quotient overflows, rounding the count has no effect on dt.
        let n = (duration / step).ceil();
        let dt = if n.is_finite() { duration / n } else { step };
        let scale = dt.powf(self.hurst_exponent);
        let mut rng = rand::rng();
        let mut noise = Hosking::new(self.hurst_exponent.to_f64().unwrap());
        indexed_stepper(
            self.start(),
            duration,
            move |i| if i == n { duration } else { i * dt },
            move |x, _, _| {
                let z: T = StandardNormal.sample(&mut rng);
                Ok(x + scale * T::from(noise.next(z.to_f64().unwrap())?).unwrap())
            },
        )
        .map(Some)
    }

    fn simulate(&self, duration: T, time_step: T) -> XResult<(Vec<T>, Vec<T>)> {
        simulate_fbm(
            self.start_position,
            self.hurst_exponent,
            duration,
            time_step,
        )
    }

    fn displacement(&self, duration: T, time_step: T) -> XResult<T> {
        check_duration_time_step(duration, time_step)?;
        Ok(duration.powf(self.hurst_exponent) * StandardNormal.sample(&mut rand::rng()))
    }
}

/// Simulate FBM
///
/// # Arguments
///
/// * `start_position` - The starting position.
/// * `hurst_exponent` - The Hurst exponent.
/// * `duration` - The duration of the trajectory.
/// * `time_step` - The time step of the simulation.
///
/// # Example
///
/// ```rust
/// use diffusionx::simulation::continuous::fbm::simulate_fbm;
///
/// let start_position = 10.0;
/// let hurst_exponent = 0.5;
/// let duration = 1.0;
/// let time_step = 0.1;
/// let (t, x) = simulate_fbm(start_position, hurst_exponent, duration, time_step).unwrap();
/// ```
pub fn simulate_fbm<T: FloatExt + FftNum>(
    start_position: T,
    hurst_exponent: T,
    duration: T,
    time_step: T,
) -> XResult<(Vec<T>, Vec<T>)>
where
    StandardNormal: Distribution<T>,
{
    check_duration_time_step(duration, time_step)?;
    FBm::new(start_position, hurst_exponent)?;

    if hurst_exponent == T::from(0.5).unwrap() {
        // Delegate to standard Brownian motion with D = 0.5 so Var[B(t)] = t
        return crate::simulation::continuous::bm::simulate_bm(
            start_position,
            T::from(0.5).unwrap(),
            duration,
            time_step,
        );
    }

    // Enforce a uniform time step for H != 0.5
    let num_steps = (duration / time_step)
        .ceil()
        .to_usize()
        .ok_or(crate::SimulationError::Unknown)?;
    let dt = duration / T::from(num_steps).unwrap();

    // Uniform time grid [0, duration] with step dt
    let mut t = Vec::new();
    t.try_reserve_exact(num_steps.checked_add(1).ok_or(SimulationError::Unknown)?)
        .map_err(|_| SimulationError::InvalidParameters("FBM grid is too large".into()))?;
    for i in 0..num_steps {
        t.push(T::from(i).unwrap() * dt);
    }
    t.push(duration);

    // Fractional Gaussian noise with covariance determined by dt and H
    let mut circulant = CirculantEmbedding::new(num_steps, fbm_correlation(hurst_exponent, dt));
    let noise = circulant.generate()?;

    // Calculate the cumulative sum to obtain fBm
    let x = cumsum(start_position, &noise);

    Ok((t, x))
}

// Hosking's recursion for unit-variance fractional Gaussian noise. Keep
// prediction coefficients and past increments in f64 even for f32 paths.
struct Hosking {
    hurst: f64,
    covariance: Vec<f64>,
    coefficients: Vec<f64>,
    history: Vec<f64>,
    variance: f64,
}

impl Hosking {
    fn new(hurst: f64) -> Self {
        Self {
            hurst,
            covariance: vec![1.],
            coefficients: Vec::new(),
            history: Vec::new(),
            variance: 1.,
        }
    }

    fn next(&mut self, innovation: f64) -> XResult<f64> {
        let n = self.history.len();
        let phi = &mut self.coefficients;
        if n > 0 {
            let gamma = fbm_correlation(self.hurst, 1.)(n);
            let prediction = phi
                .iter()
                .zip(self.covariance[1..].iter().rev())
                .map(|(p, c)| p * c)
                .sum::<f64>();
            let reflection = (gamma - prediction) / self.variance;
            self.variance *= 1. - reflection * reflection;
            if !self.variance.is_finite() || self.variance <= 0. {
                return Err(crate::SimulationError::InvalidParameters(
                    "nonpositive conditional noise variance".into(),
                )
                .into());
            }
            // Each symmetric pair must use the coefficients from the previous order.
            for i in 0..phi.len().div_ceil(2) {
                let j = phi.len() - 1 - i;
                let (a, b) = (phi[i], phi[j]);
                phi[i] = a - reflection * b;
                phi[j] = b - reflection * a;
            }
            phi.push(reflection);
            self.covariance.push(gamma);
        }
        let mean = phi
            .iter()
            .zip(self.history.iter().rev())
            .map(|(p, x)| p * x)
            .sum::<f64>();
        let value = mean + self.variance.sqrt() * innovation;
        self.history.push(value);
        Ok(value)
    }
}

/// Fractional Brownian motion correlation function
fn fbm_correlation<T: FloatExt>(hurst: T, time_step: T) -> impl Fn(usize) -> T {
    let exponent = 2.0 * hurst.to_f64().unwrap();
    let variance = time_step.powf(hurst + hurst);
    move |lag| {
        if lag == 0 {
            return variance;
        }
        if lag == 1 {
            return variance * T::from(2_f64.powf(exponent - 1.) - 1.).unwrap();
        }
        // Use the even part of the binomial expansion at large lags to
        // avoid subtracting nearly equal powers (especially for f32).
        let k = lag as f64;
        let rho = if lag < 16 {
            0.5 * ((k + 1.).powf(exponent) - 2. * k.powf(exponent) + (k - 1.).powf(exponent))
        } else {
            let mut term = 0.5 * exponent * (exponent - 1.) * k.powf(exponent - 2.);
            let mut total = term;
            for j in (2..=14).step_by(2) {
                let j = j as f64;
                term *= (exponent - j) * (exponent - j - 1.) / ((j + 1.) * (j + 2.) * k * k);
                total += term;
            }
            total
        };
        variance * T::from(rho).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::prelude::Moment;

    #[test]
    fn early_observations_do_not_require_a_representable_full_grid() -> XResult<()> {
        let process = FBm::new(0_f64, 0.75)?;
        for duration in [1e30, f64::MAX] {
            let samples = process.stepper(duration, 0.25, (-1., 1.))?.unwrap();
            let first = samples
                .take(3)
                .map(|s| s.map(|(t, _)| t))
                .collect::<XResult<Vec<_>>>()?;
            assert_eq!(first, [0., 0.25, 0.5]);
        }
        Ok(())
    }

    #[test]
    fn correlated_paths_use_the_same_uniform_grid() -> XResult<()> {
        for h in [0.2_f64, 0.75, 0.95] {
            let process = FBm::new(2.0, h)?;
            let (times, positions) = process.simulate(1., 0.06)?;
            let samples = process
                .stepper(1., 0.06, (-4., 4.))?
                .unwrap()
                .collect::<XResult<Vec<_>>>()?;
            assert_eq!(times.len(), 18);
            assert_eq!(times, samples.iter().map(|s| s.0).collect::<Vec<_>>());
            assert_eq!(positions[0], 2.);
            assert!(positions.iter().all(|x| x.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn hosking_factor_reproduces_increment_covariance() {
        for h in [0.25, 0.75] {
            let mut factor = [[0.; 8]; 8];
            for j in 0..8 {
                let mut sampler = Hosking::new(h);
                for (i, row) in factor.iter_mut().enumerate() {
                    row[j] = sampler.next(if i == j { 1. } else { 0. }).unwrap();
                }
            }
            for (i, row) in factor.iter().enumerate() {
                for (j, col) in factor.iter().enumerate() {
                    let actual = row.iter().zip(col).map(|(a, b)| a * b).sum::<f64>();
                    assert!((actual - fbm_correlation(h, 1.)(i.abs_diff(j))).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_simulate_fbm() {
        let fbm = FBm::new(10.0, 0.5).unwrap();
        let duration = 1.0;
        let time_step = 0.1;
        let (t, x) = fbm.simulate(duration, time_step).unwrap();
        println!("t: {t:?}");
        println!("x: {x:?}");
    }

    #[test]
    fn test_raw_moment() {
        let fbm = FBm::new(10.0, 0.5).unwrap();
        let duration = 1.0;
        let time_step = 0.1;
        let traj = fbm.duration(duration).unwrap();
        let moment = traj.raw_moment(1, 1000, time_step).unwrap();
        println!("moment: {moment:?}");
    }

    #[test]
    fn test_fpt() {
        let fbm = FBm::new(0.0, 0.5).unwrap();
        let time_step = 0.1;
        let fpt = fbm.fpt((-1.0, 1.0), 1000.0, time_step).unwrap();
        println!("fpt: {fpt:?}");
    }

    #[test]
    fn test_occupation_time() {
        let fbm = FBm::new(0.0, 0.5).unwrap();
        let time_step = 0.1;
        let ot = fbm.occupation_time((-1.0, 1.0), 10.0, time_step).unwrap();
        println!("ot: {ot:?}");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FBm>();
    }
}
