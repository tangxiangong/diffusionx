use crate::{FloatExt, XError, XResult, random::normal};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use realfft::{FftNum, RealFftPlanner};

/// Circulant embedding method for generating stationary Gaussian random fields with given correlation functions
pub struct CirculantEmbedding<F: Fn(usize) -> T, T: FloatExt + FftNum = f64> {
    /// Number of grid points
    size: usize,
    /// Correlation function, takes distance as input and returns correlation
    correlation_fn: F,
    /// embedding size
    embedding_size: usize,
    /// sqrt eigenvalues
    sqrt_eigenvalues: Option<Vec<T>>,
}

impl<F: Fn(usize) -> T + Send + Sync, T: FloatExt + FftNum> CirculantEmbedding<F, T> {
    /// Create a new `CirculantEmbedding`
    ///
    /// # Arguments
    ///
    /// * `size` - Number of grid points per dimension
    /// * `correlation_fn` - Correlation function, takes distance as input and returns correlation
    ///
    /// # Example
    ///
    /// ```rust
    /// use diffusionx::utils::CirculantEmbedding;
    ///
    /// let embedding = CirculantEmbedding::new(100, |r| (-(r as f64) / 10.0).exp());
    /// ```
    pub fn new(size: usize, correlation_fn: F) -> Self {
        CirculantEmbedding {
            size,
            correlation_fn,
            embedding_size: size
                .checked_mul(2)
                .and_then(usize::checked_next_power_of_two)
                .unwrap_or(0),
            sqrt_eigenvalues: None,
        }
    }

    fn embed(&mut self) -> XResult<()> {
        let mut n = self.embedding_size;
        if n == 0 {
            return Err(XError::InvalidParameters("embedding size overflow".into()));
        }
        let mut planner = RealFftPlanner::new();
        // Embed a symmetric row. Increasing the period may resolve a negative
        // eigenvalue, but an invalid covariance must not grow memory forever.
        for attempt in 0..=3 {
            let mut row = (0..n)
                .into_par_iter()
                .map(|i| (self.correlation_fn)(i.min(n - i)))
                .collect::<Vec<_>>();
            let fft = planner.plan_fft_forward(n);
            let mut spectrum = fft.make_output_vec();
            fft.process(&mut row, &mut spectrum)?;
            let mut min = T::zero();
            let mut max = T::zero();
            for v in &spectrum {
                if !v.re.is_finite() {
                    return Err(XError::NotPositiveDefinite(v.re.to_f64().unwrap()));
                }
                min = min.min(v.re);
                max = max.max(v.re);
            }
            let tolerance = T::from(32).unwrap() * T::epsilon() * max;
            if min >= -tolerance {
                self.embedding_size = n;
                self.sqrt_eigenvalues = Some(
                    spectrum
                        .into_iter()
                        .map(|v| v.re.max(T::zero()).sqrt())
                        .collect(),
                );
                return Ok(());
            }
            if attempt == 3 {
                return Err(XError::NotPositiveDefinite(min.to_f64().unwrap()));
            }
            n = n
                .checked_mul(2)
                .ok_or_else(|| XError::InvalidParameters("embedding size overflow".into()))?;
        }
        unreachable!()
    }

    /// Generate a centered Gaussian field with the configured covariance and length.
    ///
    /// Returns an error if the embedding has no nonnegative spectrum after
    /// three doublings or a Fourier transform fails.
    pub fn generate(&mut self) -> XResult<Vec<T>>
    where
        StandardNormal: Distribution<T>,
    {
        if self.size == 0 {
            return Ok(Vec::new());
        }
        if self.sqrt_eigenvalues.is_none() {
            self.embed()?;
        }
        let n = self.embedding_size;
        let mut planner = RealFftPlanner::new();
        let mut white = normal::standard_rands(n);
        self.transform(&mut planner, &mut white)?;
        white.truncate(self.size);
        Ok(white)
    }
    // F^{-1} sqrt(Λ) F applied to real unit-variance white noise has
    // covariance F^{-1} Λ F. The real FFT fixes the DC/Nyquist constraints.
    fn transform(&self, planner: &mut RealFftPlanner<T>, values: &mut [T]) -> XResult<()> {
        let n = self.embedding_size;
        let fft = planner.plan_fft_forward(n);
        let mut spectrum = fft.make_output_vec();
        fft.process(values, &mut spectrum)?;
        let weights = self.sqrt_eigenvalues.as_ref().unwrap();
        for (z, &weight) in spectrum.iter_mut().zip(weights) {
            *z = *z * weight;
        }
        planner.plan_fft_inverse(n).process(&mut spectrum, values)?;
        let scale = T::one() / T::from(n).unwrap();
        values.iter_mut().for_each(|x| *x *= scale);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_preserves_the_covariance_including_dc_and_nyquist() {
        let mut field = CirculantEmbedding::new(5, |k| 0.5_f64.powi(k as i32));
        field.embed().unwrap();
        let n = field.embedding_size;
        let mut planner = RealFftPlanner::new();
        let mut covariance = [0.; 5];
        for i in 0..n {
            let mut column = vec![0.; n];
            column[i] = 1.;
            field.transform(&mut planner, &mut column).unwrap();
            for j in 0..5 {
                covariance[j] += column[0] * column[j];
            }
        }
        for (i, c) in covariance.into_iter().enumerate() {
            assert!((c - 0.5_f64.powi(i as i32)).abs() < 1e-12);
        }
        assert_eq!(field.generate().unwrap().len(), 5);
    }

    #[test]
    fn test_next_power_of_2() {
        assert_eq!(CirculantEmbedding::new(4, |_| 1.0_f64).embedding_size, 8);
        assert_eq!(CirculantEmbedding::new(6, |_| 1.0_f64).embedding_size, 16);
        assert!(
            CirculantEmbedding::new(usize::MAX, |_| 1.0_f64)
                .generate()
                .is_err()
        );
    }
}
