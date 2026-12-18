//! STREGO: TREGO with the global phase selecting a batch from the posterior mean and the
//! integrated variance reduction (see `TregoStrategy::strego`)

mod common;

use common::functions::xsinx;
use egobox_doe::{Lhs, SamplingMethod};
use egobox_ego::{EgorBuilder, EgorConfig, HotStartMode, OptimResult, TregoStrategy, XType};
use egobox_gp::ParamTuning;
use ndarray::{Array2, ArrayView2, Zip, array};
use ndarray_rand::rand::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
use serial_test::serial;
use std::f64::consts::PI;

/// Branin function, minimum 0.397887 at (-pi, 12.275), (pi, 2.275) and (9.42478, 2.475)
fn branin(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 1));
    Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
        let (a, b, c) = (1., 5.1 / (4. * PI * PI), 5. / PI);
        let (r, s, t) = (6., 10., 1. / (8. * PI));
        y[0] = a * (x[1] - b * x[0] * x[0] + c * x[0] - r).powi(2) + s * (1. - t) * x[0].cos() + s;
    });
    y
}

const BRANIN_MIN: f64 = 0.397887;

/// xsinx with a deterministic high frequency perturbation playing the role of noise
fn noisy_xsinx(x: &ArrayView2<f64>) -> Array2<f64> {
    xsinx(x) + x.mapv(|v| 0.5 * (1000. * v).sin())
}

fn strego(cfg: EgorConfig) -> EgorConfig {
    cfg.configure_trego(|_| TregoStrategy::strego())
}

fn xsinx_doe(n: usize) -> Array2<f64> {
    Lhs::new(&array![[0., 25.]])
        .with_rng(Xoshiro256Plus::seed_from_u64(42))
        .sample(n)
}

fn run_xsinx(max_iters: usize, seed: u64) -> OptimResult<f64> {
    EgorBuilder::optimize(xsinx)
        .configure(|cfg| strego(cfg.doe(&xsinx_doe(5)).max_iters(max_iters).seed(seed)))
        .min_within(&array![[0., 25.]])
        .expect("Egor configured")
        .run()
        .expect("xsinx optimized")
}

#[test]
#[serial]
fn test_strego_xsinx() {
    let res = run_xsinx(10, 42);
    println!(
        "STREGO xsinx: {} points, best {} at {}",
        res.x_doe.nrows(),
        res.y_opt,
        res.x_opt
    );
    // global steps evaluate a batch of 3 points
    assert!(res.x_doe.nrows() > 5 + 10, "{} points", res.x_doe.nrows());
    assert!(res.y_opt[0] < -15.1, "best {}", res.y_opt);
}

#[test]
#[serial]
fn test_strego_reproducible() {
    assert_eq!(run_xsinx(5, 7).x_doe, run_xsinx(5, 7).x_doe);
}

#[test]
#[serial]
fn test_strego_noisy_xsinx() {
    let res = EgorBuilder::optimize(noisy_xsinx)
        .configure(|cfg| {
            strego(cfg.doe(&xsinx_doe(8)).max_iters(10).seed(42)).configure_gp(|gp| {
                gp.noise_ratio(ParamTuning::Optimized {
                    init: 1e-2,
                    bounds: (1e-10, 10.),
                })
            })
        })
        .min_within(&array![[0., 25.]])
        .expect("Egor configured")
        .run()
        .expect("noisy xsinx optimized");
    let true_best = xsinx(&res.x_opt.view().insert_axis(ndarray::Axis(0)))[[0, 0]];
    println!(
        "STREGO noisy xsinx: {} points, best {} at {} (true value {true_best})",
        res.x_doe.nrows(),
        res.y_opt,
        res.x_opt
    );
    assert!(true_best < -15.0, "true value {true_best} at {}", res.x_opt);
}

#[test]
#[serial]
fn test_strego_branin() {
    let res = EgorBuilder::optimize(branin)
        .configure(|cfg| strego(cfg.n_doe(10).max_iters(20).seed(42)))
        .min_within(&array![[-5., 10.], [0., 15.]])
        .expect("Egor configured")
        .run()
        .expect("Branin optimized");
    println!(
        "STREGO Branin: {} points, best {} at {}",
        res.x_doe.nrows(),
        res.y_opt,
        res.x_opt
    );
    assert!(res.y_opt[0] < BRANIN_MIN + 0.01, "best {}", res.y_opt);
}

/// Branin subject to x1 + x2 >= 10 (c = 10 - x1 - x2 <= 0): the minimum at (pi, 2.275) is
/// infeasible
fn branin_cstr(x: &ArrayView2<f64>) -> Array2<f64> {
    let y = branin(x);
    let c = x.map_axis(ndarray::Axis(1), |x| 10. - x[0] - x[1]);
    ndarray::concatenate![ndarray::Axis(1), y, c.insert_axis(ndarray::Axis(1))]
}

#[test]
#[serial]
fn test_strego_branin_constrained() {
    let res = EgorBuilder::optimize(branin_cstr)
        .configure(|cfg| strego(cfg.n_cstr(1).n_doe(10).max_iters(20).seed(42)))
        .min_within(&array![[-5., 10.], [0., 15.]])
        .expect("Egor configured")
        .run()
        .expect("constrained Branin optimized");
    println!(
        "STREGO constrained Branin: {} points, best {} at {}",
        res.x_doe.nrows(),
        res.y_opt,
        res.x_opt
    );
    assert!(res.y_opt[1] <= 1e-4, "infeasible best {}", res.y_opt);
    // feasible minima: near (-pi, 12.275) and (9.42478, 2.475)
    assert!(res.y_opt[0] < BRANIN_MIN + 0.05, "best {}", res.y_opt);
}

/// Branin subject to staying in the unit disk around its minimum (pi, 2.275)
fn branin_disk(x: &ArrayView2<f64>) -> Array2<f64> {
    let y = branin(x);
    let c = x.map_axis(ndarray::Axis(1), |x| {
        (x[0] - PI).powi(2) + (x[1] - 2.275).powi(2) - 1.
    });
    ndarray::concatenate![ndarray::Axis(1), y, c.insert_axis(ndarray::Axis(1))]
}

#[test]
#[serial]
fn test_strego_infeasible_doe() {
    // no initial point in the disk: the global batch trades the predicted violation off
    // against the integrated variance reduction, hence has more than one point
    let doe = array![
        [-5., 0.],
        [-5., 15.],
        [10., 15.],
        [10., 0.],
        [0., 7.5],
        [6., 10.]
    ];
    let run = |max_iters: usize| {
        EgorBuilder::optimize(branin_disk)
            .configure(|cfg| strego(cfg.n_cstr(1).doe(&doe).max_iters(max_iters).seed(42)))
            .min_within(&array![[-5., 10.], [0., 15.]])
            .expect("Egor configured")
            .run()
            .expect("Branin in a disk optimized")
    };
    assert_eq!(run(1).x_doe.nrows(), doe.nrows() + 3);

    let res = run(20);
    println!(
        "STREGO Branin in a disk: {} points, best {} at {}",
        res.x_doe.nrows(),
        res.y_opt,
        res.x_opt
    );
    assert!(res.y_opt[1] <= 1e-4, "infeasible best {}", res.y_opt);
    assert!(res.y_opt[0] < BRANIN_MIN + 0.05, "best {}", res.y_opt);
}

#[test]
#[serial]
fn test_strego_mixed_integer() {
    // minimum 0 at (0.3, 2)
    let f = |x: &ArrayView2<f64>| {
        x.map_axis(ndarray::Axis(1), |x| {
            (x[0] - 0.3).powi(2) + (x[1] - 2.).powi(2)
        })
        .insert_axis(ndarray::Axis(1))
    };
    let res = EgorBuilder::optimize(f)
        .configure(|cfg| strego(cfg.n_doe(6).max_iters(8).seed(42)))
        .min_within_mixint_space(&[XType::Float(0., 1.), XType::Int(0, 5)])
        .expect("Egor configured")
        .run()
        .expect("mixed-integer optimization");
    for x in res.x_doe.rows() {
        assert_eq!(x[1], x[1].round(), "{x}");
    }
    assert_eq!(res.x_opt[1], 2.);
}

#[test]
#[serial]
fn test_strego_hot_start_continues_like_uninterrupted_run() {
    let outdir = "target/test_strego_hot_start";
    let _ = std::fs::remove_dir_all(outdir);
    let run = |hot_start: HotStartMode, max_iters: usize| {
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                strego(cfg.doe(&xsinx_doe(5)).max_iters(max_iters))
                    .hot_start(hot_start)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&array![[0., 25.]])
            .expect("Egor configured")
            .run()
            .expect("xsinx optimized")
    };
    let _ = run(HotStartMode::Enabled, 3);
    let resumed = run(HotStartMode::ExtendedIters(3), 3);
    let _ = std::fs::remove_dir_all(outdir);
    let straight = run(HotStartMode::Disabled, 6);
    assert_eq!(resumed.x_doe, straight.x_doe);
}

#[test]
fn test_strego_unsupported_configurations() {
    use egobox_moe::NbClusters;
    let xlimits = array![[0., 25.]];
    let config = |f: fn(EgorConfig) -> EgorConfig| {
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| f(strego(cfg)))
            .min_within(&xlimits)
    };
    assert!(config(|cfg| cfg).is_ok());
    assert!(config(|cfg| cfg.configure_gp(|gp| gp.n_clusters(NbClusters::fixed(2)))).is_err());
    assert!(config(|cfg| cfg.configure_qei(|qei| qei.batch(2))).is_err());
    assert!(
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| cfg.configure_trego(|_| {
                TregoStrategy::strego()
                    .mean_ivr(egobox_ego::criteria::MeanIvrGlobal::default().batch(0))
            }))
            .min_within(&xlimits)
            .is_err()
    );
}
