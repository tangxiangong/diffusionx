//! Public first-passage contracts for custom and built-in processes.

use diffusionx::{
    SimulationError, XResult,
    simulation::{
        continuous::*,
        point::{BirthDeath, CTRW, Poisson},
        prelude::*,
    },
};

const KINDS: [ProcessKind; 7] = [
    ProcessKind::Unknown,
    ProcessKind::Levy,
    ProcessKind::Markov,
    ProcessKind::AugmentedMarkov,
    ProcessKind::Renewal,
    ProcessKind::ConditionedMarkov,
    ProcessKind::NonMarkov,
];

#[derive(Clone)]
struct Custom {
    kind: ProcessKind,
    incremental: bool,
}

impl ContinuousProcess for Custom {
    fn process_kind(&self) -> ProcessKind {
        self.kind
    }
    fn start(&self) -> f64 {
        0.
    }
    fn simulate(&self, duration: f64, _: f64) -> XResult<(Vec<f64>, Vec<f64>)> {
        assert!(!self.incremental);
        Ok((vec![0., duration], vec![0., duration]))
    }
    fn stepper(
        &self,
        duration: f64,
        step: f64,
        _domain: (f64, f64),
    ) -> XResult<Option<Stepper<'_, f64>>> {
        if !self.incremental {
            return Ok(None);
        }
        let mut speed = 0.;
        grid_stepper(0., duration, step, move |x, t, dt| {
            if t >= 2. {
                return Err(SimulationError::Unknown.into());
            }
            speed += 1.;
            Ok(x + speed * dt)
        })
        .map(Some)
    }
}

impl PointProcess<f64, i32> for Custom {
    fn process_kind(&self) -> ProcessKind {
        self.kind
    }
    fn start(&self) -> i32 {
        0
    }
    fn simulate_with_step(&self, n: usize) -> XResult<(Vec<f64>, Vec<i32>)> {
        assert!(!self.incremental);
        assert_eq!(n, 1);
        Ok((vec![0., 0.5], vec![0, 1]))
    }
    fn simulate_with_duration(&self, duration: f64) -> XResult<(Vec<f64>, Vec<i32>)> {
        assert!(!self.incremental);
        Ok((vec![0., duration], vec![0, 2]))
    }
    fn event_stepper(&self, duration: f64) -> XResult<Option<Stepper<'_, f64, i32>>> {
        if !self.incremental {
            return Ok(None);
        }
        event_steps(0, duration, |_, time| {
            if time >= 1.5 {
                return Err(SimulationError::Unknown.into());
            }
            Ok((0.75, 1))
        })
        .map(Some)
    }
}

#[test]
fn explicit_steppers_win_for_every_class() {
    for kind in KINDS {
        let process = Custom {
            kind,
            incremental: true,
        };
        assert_eq!(
            ContinuousProcess::fpt(&process, (-1., 3.), 1e12, 1.).unwrap(),
            Some(2.)
        );
        assert_eq!(
            PointProcess::fpt(&process, (-1, 2), 1e12).unwrap(),
            Some(1.5)
        );
        let fpt = FirstPassageTime::new(&process, (-1., 3.)).unwrap();
        assert_eq!(fpt.raw_moment(1, 4, 1e12, 1.).unwrap(), Some(2.));
        assert!(ContinuousProcess::fpt(&process, (-1., 4.), 10., 1.).is_err());
        assert!(PointProcess::fpt(&process, (-1, 3), 10.).is_err());
    }
}

#[test]
fn only_absent_steppers_use_the_default_for_the_class() {
    for kind in KINDS {
        let process = Custom {
            kind,
            incremental: false,
        };
        let expected = if kind == ProcessKind::Levy { 3. } else { 10. };
        assert_eq!(
            ContinuousProcess::fpt(&process, (-1., 3.), 10., 1.).unwrap(),
            Some(expected)
        );
        let expected = if matches!(kind, ProcessKind::Levy | ProcessKind::Renewal) {
            1.
        } else {
            10.
        };
        assert_eq!(
            PointProcess::fpt(&process, (-1, 2), 10.).unwrap(),
            Some(expected)
        );
    }
}

#[test]
fn builtins_provide_steppers() -> XResult<()> {
    fn check(p: impl ContinuousProcess) -> XResult<()> {
        let mut samples = p
            .stepper(1., 0.25, (-10., 10.))?
            .expect("missing continuous stepper");
        assert_eq!(samples.next().unwrap()?.0, 0.);
        assert_eq!(samples.next().unwrap()?.0, 0.25);
        let (times, values) = p.simulate(0.875, 0.25)?;
        assert_eq!(times.len(), values.len());
        assert_eq!(times.last(), Some(&0.875));
        let stepped = p
            .stepper(0.875, 0.25, (-f64::INFINITY, f64::INFINITY))?
            .unwrap()
            .map(|sample| sample.map(|(t, _)| t))
            .collect::<XResult<Vec<_>>>()?;
        assert_eq!(stepped, times);
        Ok(())
    }
    check(Bm::default())?;
    check(FBm::new(0., 0.5)?)?;
    check(FBm::new(0., 0.75)?)?;
    check(BnG::new(0., 1.)?)?;
    check(BrownianBridge::new())?;
    check(BrownianMeander::new())?;
    check(BrownianExcursion::new())?;
    check(Cauchy::new(0.))?;
    check(AsymmetricCauchy::new(0., 0.4)?)?;
    check(Gamma::new(1., 1.)?)?;
    check(GeometricBm::new(1., 0., 1.)?)?;
    check(Levy::new(0., 1.5)?)?;
    check(AsymmetricLevy::new(0., 1.5, 0.4)?)?;
    check(LevyWalk::new(0.5, 1., 0.)?)?;
    check(OrnsteinUhlenbeck::new(1., 1., 0.)?)?;
    check(Langevin::new(|_, _| 0., |_, _| 1., 0.)?)?;
    check(GeneralizedLangevin::new(|_, _| 0., |_, _| 1., 0., 1.5)?)?;
    check(SubordinatedLangevin::new(|_, _| 0., |_, _| 1., 0., 0.5)?)?;
    check(Subordinator::new(0.5)?)?;
    check(InvSubordinator::new(0.5)?)?;
    check(InverseProcess::new(&Subordinator::new(0.5)?))?;
    assert!(Poisson::<f64, i32>::new(1.)?.event_stepper(1.)?.is_some());
    assert!(
        BirthDeath::<f64, i32>::new(1., 1.)?
            .event_stepper(1.)?
            .is_some()
    );
    assert!(CTRW::new(0.5, 1., 0.)?.event_stepper(1.)?.is_some());
    Ok(())
}

// At this sample count Hoeffding's bound for an error of 0.05 is below
// 4e-18 per comparison. The expectations concern observed grid exits.
fn check_probability(
    label: &str,
    expected: f64,
    mut sample: impl FnMut() -> XResult<Option<f64>>,
) -> XResult<()> {
    const N: usize = 8192;
    let mut hits = 0;
    for _ in 0..N {
        if sample()?.is_some() {
            hits += 1;
        }
    }
    let actual = hits as f64 / N as f64;
    assert!(
        (actual - expected).abs() < 0.05,
        "{label}: expected {expected}, got {actual}"
    );
    Ok(())
}

#[test]
fn gaussian_and_conditioned_grid_exit_laws() -> XResult<()> {
    let normal_tail = 0.31731050786291415; // P(|N(0,1)| >= 1)
    let bounds = (-1., 1.);
    let bm = Bm::default();
    check_probability("BM", normal_tail, || bm.fpt(bounds, 1., 1.))?;
    let fbm = FBm::new(0., 0.75)?;
    check_probability("FBM", normal_tail, || fbm.fpt(bounds, 1., 1.))?;
    let gbm = GeometricBm::new(1., 0.5, 1.)?;
    check_probability("GBM", normal_tail, || {
        gbm.fpt(((-1_f64).exp(), 1_f64.exp()), 1., 1.)
    })?;
    let ou = OrnsteinUhlenbeck::new(1., 1., 0.)?;
    let sigma = ((1. - (-2_f64).exp()) / 2.).sqrt();
    check_probability("OU", normal_tail, || ou.fpt((-sigma, sigma), 1., 1.))?;
    // Both bridges return to zero. Their midpoint laws are N(0,1/4)
    // and one half times a chi variate with three degrees of freedom.
    let bridge = BrownianBridge::new();
    check_probability("bridge", 0.0455002638963584, || bridge.fpt(bounds, 1., 0.5))?;
    let excursion = BrownianExcursion::new();
    check_probability("excursion", 0.2614641299491106, || {
        excursion.fpt(bounds, 1., 0.5)
    })?;
    let meander = BrownianMeander::new();
    check_probability("meander", (-0.5_f64).exp(), || meander.fpt(bounds, 1., 1.))?;
    Ok(())
}

#[test]
fn positive_stable_clocks_and_inverse_obey_the_duality_law() -> XResult<()> {
    // At alpha = 1/2, S(1) in S1 unit scale has law 1/Z² for Z~N(0,1).
    let tail = 0.6826894921370859;
    let clock = Subordinator::new(0.5)?;
    let inverse = InvSubordinator::new(0.5)?;
    let generic = InverseProcess::new(&clock);
    let bounds = (-1., 1.);
    check_probability("clock", tail, || clock.fpt(bounds, 1., 1.))?;
    check_probability("inverse", 1. - tail, || inverse.fpt(bounds, 1., 1.))?;
    check_probability("inverse adapter", 1. - tail, || generic.fpt(bounds, 1., 1.))?;
    let equation = SubordinatedLangevin::new(|_, _| 1., |_, _| 0., 0., 0.5)?;
    check_probability("clock drift", tail, || equation.fpt(bounds, 1., 1.))?;
    for a in [0., 1., f64::NAN] {
        assert!(Subordinator::new(a).is_err());
        assert!(InvSubordinator::new(a).is_err());
        assert!(SubordinatedLangevin::new(|_, _| 1., |_, _| 0., 0., a).is_err());
    }
    Ok(())
}

#[test]
fn jump_laws_and_flight_persistence() -> XResult<()> {
    let bounds = (-1., 1.);
    let gamma = Gamma::new(1., 1.)?;
    check_probability("gamma", (-1_f64).exp(), || gamma.fpt(bounds, 1., 1.))?;
    // The gamma path is increasing. Shape 2 per unit time gives shape 1
    // at t=1/2, including the last partial step. The rate stays at 3.
    let gamma = Gamma::new(2., 3.)?;
    check_probability("gamma rate", (-1_f64).exp(), || {
        gamma.fpt((-1., 1. / 3.), 0.5, 0.3)
    })?;
    let levy = AsymmetricLevy::new(0., 0.5, 1.)?;
    check_probability("positive stable increments", 0.6826894921370859, || {
        levy.fpt(bounds, 1., 0.3)
    })?;
    let cauchy = Cauchy::new(0.);
    check_probability("Cauchy", 0.5, || cauchy.fpt(bounds, 1., 1.))?;
    let walk = LevyWalk::new(1., 1., 0.)?;
    // Rate-one turns independently flip the sign with probability 1/2.
    let edge = 1. - 1e-10;
    check_probability("walk", (-0.5_f64).exp(), || walk.fpt((-edge, edge), 1., 1.))?;
    let poisson = Poisson::<f64, i32>::new(1.)?;
    let population = BirthDeath::<f64, i32>::new(1., 100.)?;
    let first_birth = 1. - (-1_f64).exp();
    check_probability("Poisson", first_birth, || poisson.fpt((-1, 1), 1.))?;
    check_probability("birth from zero", first_birth, || {
        population.fpt((-1, 1), 1.)
    })?;
    let ctrw = CTRW::new(1., 2., 0.)?;
    check_probability("CTRW", first_birth, || ctrw.fpt((-1e-10, 1e-10), 1.))?;
    let renewal = CTRW::new(0.5, 2., 0.)?;
    check_probability("stable waiting time", 0.31731050786291415, || {
        renewal.fpt((-1e-10, 1e-10), 1.)
    })?;
    Ok(())
}

#[test]
fn time_dependent_drift_uses_the_same_absolute_clock() -> XResult<()> {
    let p = Langevin::new(|_, t| if t >= 1. { 1. } else { 0. }, |_, _| 0., 0.)?;
    let (t, x) = p.simulate(1.1, 0.1)?;
    assert_eq!(t[10], 1.);
    assert!((x[11] - 0.1_f64).abs() < 1e-14);
    assert_eq!(p.fpt((-1., 0.05), 1.1, 0.1)?, Some(1.1));
    let gaussian = GeneralizedLangevin::new(|_, _| 0., |_, _| 1., 0., 2.)?;
    let s = 2_f64.sqrt();
    check_probability("Gaussian stable limit", 0.31731050786291415, || {
        gaussian.fpt((-s, s), 1., 1.)
    })
}

#[test]
fn bng_latent_ou_is_independent_of_the_initial_position() -> XResult<()> {
    // For Y(0)=0, E[(X(1)-X(0))²] = 2 integral_0^1 E[Y(t)²] dt.
    // A drift of -X in the latent equation gives a large spurious variance here.
    let initial = 20_f64;
    let process = BnG::new(initial, 0.)?;
    let n = 16384;
    let mut second = 0.;
    for _ in 0..n {
        second += process.displacement(1., 0.05)?.powi(2);
    }
    let expected = 1. - 0.5 * (1. - (-2_f64).exp());
    assert!((second / n as f64 - expected).abs() < 0.12);
    Ok(())
}

#[test]
fn failure_and_truncation_are_distinct() -> XResult<()> {
    let mut clock = event_steps(127_i8, 1_f64, |_, _| Ok((0.5, 1)))?;
    assert_eq!(clock.next().unwrap()?, (0., 127));
    assert!(clock.next().unwrap().is_err());
    let process = Bm::<f64>::default();
    let fpt = FirstPassageTime::new(&process, (0., 1.))?;
    assert!(fpt.raw_moment(-1, 1, 1., 0.25).is_err());
    assert_eq!(fpt.raw_moment(1, 1, 1., 0.25)?, Some(0.));
    Ok(())
}

#[test]
fn moment_estimators_propagate_sampling_errors() -> XResult<()> {
    let bad_drift = Langevin::new(|_, _| f64::NAN, |_, _| 0., 0.)?;
    assert!(bad_drift.mean(1., 2, 1.).is_err());
    assert!(bad_drift.msd(1., 2, 1.).is_err());
    assert!(
        FirstPassageTime::new(&bad_drift, (-1., 1.))?
            .raw_moment(1, 2, 1., 1.)
            .is_err()
    );
    let bad_position = CTRW::new(1., 2., f64::NAN)?;
    assert!(bad_position.mean(1., 2).is_err());
    assert!(bad_position.msd(1., 2).is_err());
    assert!(
        FirstPassageTime::new(&bad_position, (-1., 1.))?
            .central_moment_p(2, 2, 1.)
            .is_err()
    );
    Ok(())
}
