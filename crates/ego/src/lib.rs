//! This library implements Efficient Global Optimization method with
//! various variants and options.
//! It started as a port of the [EGO algorithm](https://smt.readthedocs.io/en/stable/_src_docs/applications/ego.html)
//! implemented as an application example in [SMT](https://smt.readthedocs.io/en/stable).
//!
//! The optimizer is able to deal with inequality constraints.
//! Objective and contraints are expected to computed grouped at the same time
//! hence the given function should return a vector where the first component
//! is the objective value and the remaining ones constraints values intended
//! to be negative in the end. With several objectives (experimental, see below),
//! the first components are the objective values.   
//! The optimizer comes with a set of options to:
//! * specify the initial doe,
//! * parameterize internal optimization,
//! * parameterize mixture of experts,
//! * save intermediate results and allow warm/hot restart,
//! * handling of mixed-integer variables
//! * activation of TREGO algorithm variation
//! * activation of CoEGO algorithm variation
//! * multi-objective optimization (experimental)
//!
//! # Examples
//!
//! ## Continuous optimization
//!
//! ```
//! use ndarray::{array, Array2, ArrayView2};
//! use egobox_ego::EgorBuilder;
//!
//! // A one-dimensional test function, x in [0., 25.] and min xsinx(x) ~ -15.1 at x ~ 18.9
//! fn xsinx(x: &ArrayView2<f64>) -> Array2<f64> {
//!     (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
//! }
//!
//! // We ask for 10 evaluations of the objective function to get the result
//! let res = EgorBuilder::optimize(xsinx)
//!             .configure(|config| config.max_iters(10))
//!             .min_within(&array![[0.0, 25.0]])
//!             .expect("optimizer configured")
//!             .run()
//!             .expect("xsinx minimized");
//! println!("Minimum found f(x) = {:?} at x = {:?}", res.x_opt, res.y_opt);
//! ```
//!
//! The implementation relies on [Mixture of Experts](egobox_moe).
//!
//!
//! ## Mixed-integer optimization
//!
//! While [Egor] optimizer works with continuous data (i.e floats), the optimizer
//! allows to make basic mixed-integer optimization. The configuration of the Optimizer
//! as a mixed_integer optimizer is done though the `EgorBuilder`  
//!
//! As a second example, we define an objective function `mixsinx` taking integer
//! input values from the previous function `xsinx` defined above.
//!  
//! ```
//! use ndarray::{array, Array2, ArrayView2};
//! use linfa::ParamGuard;
//! use linfa_linalg::norm::*;
//! use egobox_ego::{EgorBuilder, InfillStrategy, XType};
//!
//! fn mixsinx(x: &ArrayView2<f64>) -> Array2<f64> {
//!     if (x.mapv(|v| v.round()).norm_l2() - x.norm_l2()).abs() < 1e-6 {
//!         (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
//!     } else {
//!         panic!("Error: mixsinx works only on integer, got {:?}", x)
//!     }
//! }
//!
//! let max_iters = 10;
//! let doe = array![[0.], [7.], [25.]];   // the initial doe
//!
//! // We define input as being integer
//! let xtypes = vec![XType::Int(0, 25)];
//!
//! let res = EgorBuilder::optimize(mixsinx)
//!     .configure(|config|
//!         config.doe(&doe)  // we pass the initial doe
//!               .max_iters(max_iters)
//!               .infill_strategy(InfillStrategy::EI)
//!               .seed(42))     
//!     .min_within_mixint_space(&xtypes)  // We build a mixed-integer optimizer
//!     .expect("optimizer configured")
//!     .run()
//!     .expect("Egor minimization");
//! println!("min f(x)={} at x={}", res.y_opt, res.x_opt);
//! ```  
//!
//! ## Multi-objective optimization (experimental)
//!
//! With `n_obj` objectives (see [`EgorConfig::n_obj`]), the function returns rows
//! `[obj_1, ..., obj_n_obj, cstr_1, ..., cstr_n_cstr]` and [`Egor::run_pareto`] returns an
//! approximation of the (constrained) Pareto front, all objectives being minimized.
//! [`Egor::run`] still works and returns a compromise point of the front.
//!
//! ```
//! use ndarray::{array, Array2, ArrayView2, Axis, concatenate};
//! use egobox_ego::EgorBuilder;
//!
//! // ZDT1 bi-objective test function: the Pareto front is f2 = 1 - sqrt(f1) with x2 = 0
//! fn zdt1(x: &ArrayView2<f64>) -> Array2<f64> {
//!     let f1 = x.column(0).to_owned();
//!     let g = x.column(1).mapv(|v| 1. + 9. * v);
//!     let f2 = &g * (1. - (&f1 / &g).mapv(f64::sqrt));
//!     concatenate![Axis(1), f1.insert_axis(Axis(1)), f2.insert_axis(Axis(1))]
//! }
//!
//! let res = EgorBuilder::optimize(zdt1)
//!     .configure(|config| config.n_obj(2).max_iters(10).seed(42))
//!     .min_within(&array![[0., 1.], [0., 1.]])
//!     .expect("optimizer configured")
//!     .run_pareto()
//!     .expect("ZDT1 optimized");
//! println!("Pareto front approximation: {}", res.y_pareto);
//! ```
//!
//! The multi-objective strategy is set with [`EgorConfig::configure_moo`] (see [`MooConfig`]):
//! * [`MooStrategy::Ehvi`] (default for 2 or 3 objectives): one surrogate per objective and
//!   Expected Hypervolume Improvement infill criterion \[[Emmerich2006](#Emmerich2006)\],
//! * [`MooStrategy::Eim`]: one surrogate per objective and Expected Improvement Matrix infill
//!   criterion \[[Zhan2017](#Zhan2017)\] (Euclidean, maximin or hypervolume aggregation),
//! * [`MooStrategy::ParEgo`] (default beyond 3 objectives): the objectives are scalarized with
//!   random weights at each iteration and the mono-objective machinery applies to a single
//!   surrogate \[[Knowles2006](#Knowles2006)\],
//! * [`MooStrategy::QEhvi`]: for batches of points (see [`EgorConfig::configure_qei`]), EHVI for
//!   the first point of a batch then batch Expected Hypervolume Improvement
//!   \[[Daulton2020](#Daulton2020)\] of each following point given the points already selected,
//!   under the joint posterior of the surrogates (single-cluster surrogates, batches of at most
//!   4 points),
//! * [`MooStrategy::LogEhvi`]: the logarithm of EHVI computed in log space, as LogEI
//!   \[[Ament2025](#Ament2025)\]: unlike EHVI, its value and gradient do not vanish where the
//!   predictions are far dominated by the Pareto front,
//! * [`MooStrategy::Pots`]: for batches of any size, Pareto optimal Thompson sampling
//!   \[[Renganathan2023](#Renganathan2023)\] on a candidate set: the batch points are picked by
//!   sequential maximin among the Pareto set of joint posterior samples of the surrogates
//!   (single-cluster surrogates, no infill criterion optimization).
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, EimAggregation, MooStrategy};
//! # let egor_config = EgorConfig::default();
//!     egor_config.n_obj(3).configure_moo(|moo| {
//!         moo.strategy(MooStrategy::Eim)
//!            .eim_aggregation(EimAggregation::Hypervolume)
//!            // stop when the hypervolume of the front improves by less than 0.1%
//!            // over the last 5 iterations
//!            .hv_stop(1e-3, 5)
//!     });
//! ```
//!
//! Constraints, function constraints, mixed-integer variables, qEI batches, warm/hot start and
//! the ask-and-tell interface work with several objectives (failsafe imputation with EIM,
//! EHVI and qEHVI only); TREGO, CoEGO and `target` are not supported.
//!
//! # Usage
//!
//! The [`EgorBuilder`] class is used to build an initial optimizer setting
//! the objective function, an optional random seed (to get reproducible runs) and
//! a design space specifying the domain and dimensions of the inputs `x`.
//!  
//! The `min_within()` and `min_within_mixint_space()` methods return an [`Egor`] object, the optimizer,
//! which can be further configured.
//! The first one is used for continuous input space (eg floats only), the second one for mixed-integer input
//! space (some variables, components of `x`, may be integer, ordered or categorical).
//!
//! Some of the most useful options are:
//!
//! * Specification of the size of the initial DoE. The default is nx+1 where nx is the dimension of x.
//!   If your objective function is not expensive you can take `3*nx` to help the optimizer
//!   approximating your objective function.
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig};
//! # let egor_config = EgorConfig::default();
//!     egor_config.n_doe(100);
//! ```
//!
//! You can also provide your initial doe though the `egor.doe(your_doe)` method.
//!
//! * Specifications of constraints (expected to be negative at the end of the optimization)
//!   In this example below we specify that 2 constraints will be computed with the objective values meaning
//!   the objective function is expected to return an array '\[nsamples, 1 obj value + 2 const values\]'.
//!
//! ```no_run
//! # let egor_config = egobox_ego::EgorConfig::default();
//!     egor_config.n_cstr(2);
//! ```
//!
//! * If the default infill strategy (WB2, Watson and Barnes 2nd criterion),
//!   you can switch for either EI (Expected Improvement), WB2S (scaled version of WB2)
//!   or TS (Thompson Sampling on a discrete candidate set, see [`criteria::ThompsonSampling`]).
//!   See \[[Priem2019](#Priem2019)\]
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, InfillStrategy};
//! # let egor_config = EgorConfig::default();
//!     egor_config.infill_strategy(InfillStrategy::EI);
//! ```
//!
//! * Constraints modeled with a surrogate can be integrated in the infill criterion
//!   through their probability of feasibility. See \[[Sasena2002](#Sasena2002)\]
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig};
//! # let egor_config = EgorConfig::default();
//!     egor_config.cstr_infill(true);
//! ```
//!
//!   While no feasible point is known, the criterion weighted by the probability of feasibility
//!   is used by default. With `feasibility_first(true)`, only the probability of feasibility drives
//!   the infill until a feasible point is found.
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig};
//! # let egor_config = EgorConfig::default();
//!     egor_config.cstr_infill(true).feasibility_first(true);
//! ```
//!
//! * Constraints modeled with a surrogate can be used with their mean value or their upper trust bound
//!   See \[[Priem2019](#Priem2019)\]
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, ConstraintStrategy};
//! # let egor_config = EgorConfig::default();
//!     egor_config.cstr_strategy(ConstraintStrategy::UpperTrustBound);
//! ```
//!
//! * The default gaussian process surrogate is parameterized with a constant trend and a squared exponential correlation kernel, also
//!   known as Kriging. The optimizer use such surrogates to approximate objective and constraint functions. The kind of surrogate
//!   can be changed using `regression_spec` and `correlation_spec()` methods to specify trend and kernels tested to get the best
//!   approximation (quality tested through cross validation).
//!
//! ```no_run
//! # use egobox_ego::EgorConfig;
//! # use egobox_ego::{GpConfig, RegressionSpec, CorrelationSpec};
//! # let egor_config = EgorConfig::default();
//!     egor_config.configure_gp(|gp_conf| {
//!         gp_conf.regression_spec(RegressionSpec::CONSTANT | RegressionSpec::LINEAR)
//!                .correlation_spec(CorrelationSpec::MATERN32 | CorrelationSpec::MATERN52)
//!     });
//! ```
//! * As the dimension increase the gaussian process surrogate building may take longer or even fail
//!   in this case you can specify a PLS dimension reduction \[[Bartoli2019](#Bartoli2019)\].
//!   Gaussian process will be built using the `ndim` (usually 3 or 4) main components in the PLS projected space.
//!
//! ```no_run
//! # use egobox_ego::EgorConfig;
//! # use egobox_ego::GpConfig;
//! # let egor_config = EgorConfig::default();
//!     egor_config.configure_gp(|gp_conf| {
//!         gp_conf.kpls(3)
//!     });
//! ```
//!
//! In the above example all GP with combinations of regression and correlation will be tested and the best combination for
//! each modeled function will be retained. You can also simply specify `RegressionSpec::ALL` and `CorrelationSpec::ALL` to
//! test all available combinations but remember that the more you test the slower it runs.
//!
//! * When function values are noisy, gaussian processes can smooth them instead of interpolating them
//!   by estimating the noise-to-signal ratio `tau^2 / sigma^2` (noise variance over process variance)
//!   along with the other GP hyperparameters. By default no noise is modeled.
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, ParamTuning};
//! # let egor_config = EgorConfig::default();
//!     egor_config.configure_gp(|gp_conf| {
//!         gp_conf.noise_ratio(ParamTuning::Optimized { init: 1e-2, bounds: (1e-10, 10.) })
//!     });
//! ```
//!
//!   When noise is modeled (mono-objective optimization), the best point is the evaluated point
//!   with the lowest posterior mean of the objective model (taking constraint models posterior means
//!   into account) instead of the lowest observed value, which is likely a lucky noisy draw. Infill criteria
//!   then compare candidates against this estimated best value, and the TREGO algorithm below tests
//!   the sufficient decrease on estimated values with a milder trust region contraction when a failure
//!   may be due to noise \[[Diouane2026](#Diouane2026)\]. The ask-and-tell interface (see [`EgorServiceBuilder`]) follows the same rule
//!   in `suggest()` and `best_index()`.
//!
//! * the TREGO algorithm described in \[[Diouane2023](#Diouane2023)\] activated with
//!   the default gl1-4 configuration from the reference paper
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, RegressionSpec, CorrelationSpec};
//! # let egor_config = EgorConfig::default();
//!     egor_config.trego(true);
//! ```
//!
//! or with a custom configuration, here gl4-1 and beta=0.8
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, TregoStrategy};
//! # let egor_config = EgorConfig::default();
//!    egor_config.configure_trego(|trego| trego.n_gl_steps((4, 1)).beta(0.8));
//! ```
//!
//! or using the strategy directly
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, TregoStrategy};
//! # let egor_config = EgorConfig::default();
//!    egor_config.iteration_strategy(Box::new(TregoStrategy::default().n_gl_steps((4, 1)).beta(0.8)));
//! ```
//!
//!   Local steps can follow the STREGO local phase \[[Diouane2026](#Diouane2026)\]: the objective
//!   is modeled by a GP trained only on the points around the best point (`local_gp`) and/or its
//!   posterior mean is minimized instead of the infill criterion (`local_mean`)
//!
//! ```no_run
//! # use egobox_ego::EgorConfig;
//! # let egor_config = EgorConfig::default();
//!    egor_config.configure_trego(|trego| trego.local_gp(true).local_mean(true));
//! ```
//!
//!   STREGO \[[Diouane2026](#Diouane2026)\] adds its global phase: global steps select a batch
//!   of points from the Pareto set minimizing the posterior mean and maximizing the integrated
//!   variance reduction of the objective surrogate (see [`criteria::MeanIvrGlobal`]), with the
//!   trust region settings of the paper, for noisy as well as noise-free objectives
//!   (single-cluster surrogates)
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, TregoStrategy};
//! # let egor_config = EgorConfig::default();
//!    egor_config.configure_trego(|_| TregoStrategy::strego());
//! ```
//!
//! * Intermediate results can be logged at each iteration when `outdir` directory is specified.
//!   The following files :
//!   * egor_config.json: Egor configuration,
//!   * egor_initial_doe.npy: initial DOE (x, y) as numpy array,
//!   * egor_doe.npy: DOE (x, y) as numpy array,
//!   * egor_history.npy: best (x, y) wrt to iteration number as (n_iters, nx + ny) numpy array   
//!  
//! ```no_run
//! # use egobox_ego::EgorConfig;
//! # let egor_config = EgorConfig::default();
//!     egor_config.outdir("./.output");  
//! ```
//! If warm_start is set to `true`, the algorithm starts from the saved `egor_doe.npy`
//!
//! * Hot start checkpointing can be enabled with `hot_start` option specifying a number of
//!   extra iterations beyond max iters. This mechanism allows to restart after an interruption
//!   from the last saved checkpoint. While warm_start restart from saved doe for another max_iters
//!   iterations, hot start allows to continue from the last saved optimizer state till max_iters
//!   is reached with optinal extra iterations.
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, HotStartMode};
//! # let egor_config = EgorConfig::default();
//!     egor_config.hot_start(HotStartMode::Enabled);
//! ```
//!
//! * When the objective function evaluation fails at a given `x` point (aka hidden constraint), the optimizer
//!   can either reject the point (default), impute the objective value or use a surrogate to model the probability
//!   of feasibility.
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, FailsafeStrategy};
//! # let egor_config = EgorConfig::default();
//!     egor_config.failsafe_strategy(FailsafeStrategy::Imputation);
//! ```
//!
//! * ANother way to handle hidden constraints is to use a feasibility enhanced acquisition function (EFI_FE)
//!   as described in \[[Tfaily2024](#Tfaily2024)\].
//!
//! ```no_run
//! # use egobox_ego::{EgorConfig, FeasibleInfillStrategy};
//! # let egor_config = EgorConfig::default();
//!     egor_config.feasible_infill_strategy(FeasibleInfillStrategy::EfiFe(0.3));
//! ```
//!
//! # Implementation notes
//!
//! * Mixture of experts and PLS dimension reduction is explained in \[[Bartoli2019](#Bartoli2019)\]
//! * Parallel evaluation is available through the selection of a qei strategy. See in \[[Ginsbourger2010](#Ginsbourger2010)\]
//! * Mixed integer approach is implemented using continuous relaxation. See \[[Garrido2018](#Garrido2018)\]
//! * Hierarchical design spaces (decreed variables, value constraints, see `EgorBuilder::min_within_design_space`)
//!   are handled by correcting points to valid ones, searching the infill within each configuration of the meta
//!   variables, and using the algebraic kernel of hierarchical spaces. See \[[Saves2026](#Saves2026)\]
//! * TREGO algorithm is implemented. See \[[Diouane2023](#Diouane2023)\], and its STREGO variant
//!   (local and global phases). See \[[Diouane2026](#Diouane2026)\]
//! * CoEGO approach is implemented with CCBO setting where expensive evaluations are run after context vector update.
//!   See \[[Zhan2024](#Zhan2024)\] and \[[Pretsch2024](#Pretsch2024)\]
//! * Logarithm of Expected Improvement (and of Expected Hypervolume Improvement) is implemented as in \[[Ament2025](#Ament2025)\]
//! * Hidden constraints handling is implemented as in \[[Bussemaker2024](#Bussemaker2024)\] and \[[Tfaily2024](#Tfaily2024)\]
//! * Multi-objective optimization is implemented with ParEGO \[[Knowles2006](#Knowles2006)\], EIM \[[Zhan2017](#Zhan2017)\]
//!   and EHVI \[[Emmerich2006](#Emmerich2006)\] (computed in closed form on a box decomposition of the non-dominated region),
//!   batches of points with qEHVI \[[Daulton2020](#Daulton2020)\] (sequential greedy selection, Monte Carlo estimate)
//!   or qPOTS \[[Renganathan2023](#Renganathan2023)\] (on a finite candidate set)
//!
//! # References
//!
//! \[<a id="Bartoli2019">Bartoli2019</a>\]: Bartoli, Nathalie, et al. [Adaptive modeling strategy for constrained global
//! optimization with application to aerodynamic wing design](https://www.sciencedirect.com/science/article/pii/S1270963818306011)
//!  Aerospace Science and technology 90 (2019): 85-102.
//!
//! Bouhlel, M. A., Bartoli, N., Otsmane, A., & Morlier, J. (2016). [Improving kriging surrogates
//! of high-dimensional design models by partial least squares dimension reduction.](https://doi.org/10.1007/s00158-015-1395-9)
//! Structural and Multidisciplinary Optimization, 53(5), 935–952.
//!
//! Bouhlel, M. A., Hwang, J. T., Bartoli, N., Lafage, R., Morlier, J., & Martins, J. R. R. A.
//! (2019). [A python surrogate modeling framework with derivatives](https://doi.org/10.1016/j.advengsoft.2019.03.005).
//! Advances in Engineering Software, 102662.
//!
//! Dubreuil, S., Bartoli, N., Gogu, C., & Lefebvre, T. (2020). [Towards an efficient global multi-
//! disciplinary design optimization algorithm](https://doi.org/10.1007/s00158-020-02514-6).
//! Structural and Multidisciplinary Optimization, 62(4), 1739–1765.
//!
//! Jones, D. R., Schonlau, M., & Welch, W. J. (1998). [Efficient global optimization of expensive
//! black-box functions](https://www.researchgate.net/publication/235709802_Efficient_Global_Optimization_of_Expensive_Black-Box_Functions).
//! Journal of Global Optimization, 13(4), 455–492.
//!
//! \[<a id="Diouane2023">Diouane(2023)</a>\]: Diouane, Youssef, et al.
//! [TREGO: a trust-region framework for efficient global optimization](https://arxiv.org/pdf/2101.06808)
//! Journal of Global Optimization 86.1 (2023): 1-23.
//!
//! \[<a id="Diouane2026">Diouane(2026)</a>\]: Diouane, Youssef, et al.
//! [STREGO: A Scalable Implementation of a Trust-Region Framework for Noisy Bayesian Optimization](https://doi.org/10.48550/arXiv.2610.14338)
//! arXiv:2610.14338 (2026).
//!
//! \[<a id="Priem2019">Priem2019</a>\]: Priem, Rémy, Nathalie Bartoli, and Youssef Diouane.
//! [On the use of upper trust bounds in constrained Bayesian optimization infill criteria](https://hal.science/hal-02182492v1/file/Priem_24049.pdf).
//! AIAA aviation 2019 forum. 2019.
//!
//! \[<a id="Sasena2002">Sasena2002</a>\]: Sasena M., Papalambros P., Goovaerts P., 2002.
//! [Global optimization of problems with disconnected feasible regions via surrogate modeling](https://deepblue.lib.umich.edu/handle/2027.42/77089). AIAA Paper.
//!
//! \[<a id="Ginsbourger2010">Ginsbourger2010</a>\]: Ginsbourger, D., Le Riche, R., & Carraro, L. (2010).
//! [Kriging is well-suited to parallelize optimization](https://www.researchgate.net/publication/226716412_Kriging_Is_Well-Suited_to_Parallelize_Optimization).
//!
//! \[<a id="Garrido2018">Garrido2018</a>\]: E.C. Garrido-Merchan and D. Hernandez-Lobato.
//! [Dealing with categorical and integer-valued variables in Bayesian Optimization with Gaussian processes](https://arxiv.org/pdf/1805.03463).
//!
//! \[<a id="Zhan2024">Zhan2024</a>\]: Zhan, Dawei, et al.
//! [A cooperative approach to efficient global optimization](https://link.springer.com/article/10.1007/s10898-023-01316-6).
//! Journal of Global Optimization 88.2 (2024): 327-357
//!
//! \[<a id="Pretsch2024">Pretsch2024</a>\]: Lisa Pretsch et al.
//! [Bayesian optimization of cooperative components for multi-stage aero-structural compressor blade design](https://www.researchgate.net/publication/391492598_Bayesian_optimization_of_cooperative_components_for_multi-stage_aero-structural_compressor_blade_design).
//! Struct Multidisc Optim 68, 84 (2025)
//!
//! \[<a id="Ament2025">Ament2025</a>\]: S Ament, S Daulton, D Eriksson, M Balandat, E Bakshy,
//! [Unexpected improvements to expected improvement for bayesian optimization](https://arxiv.org/pdf/2310.20708),
//! Advances in Neural Information Processing Systems, 2023
//!
//! \[<a id="Bussemaker2024">Bussemaker2024</a>\]: Bussemaker, Jasper H., et al. (2024)
//! [Surrogate-based optimization of system architectures subject to hidden constraints.](https://hal.science/hal-04462408v2/file/DTIS2024-018-DTIS2024-018%20posprint-Accept%C3%A9e.pdf)
//! AIAA AVIATION FORUM AND ASCEND 2024.
//!
//!
//! \[<a id="Tfaily2024">Tfaily2024</a>\]: Tfaily, Ali, et al. (2024)
//! [Bayesian optimization with hidden constraints for aircraft design.](https://hal.science/hal-04673615/)
//! Structural and Multidisciplinary Optimization 67.7 (2024): 123.
//!
//! \[<a id="Knowles2006">Knowles2006</a>\]: Knowles, J. (2006).
//! [ParEGO: a hybrid algorithm with on-line landscape approximation for expensive multiobjective optimization problems](https://doi.org/10.1109/TEVC.2005.851274).
//! IEEE Transactions on Evolutionary Computation, 10(1), 50–66.
//!
//! \[<a id="Zhan2017">Zhan2017</a>\]: Zhan, D., Cheng, Y., & Liu, J. (2017).
//! [Expected improvement matrix-based infill criteria for expensive multiobjective optimization](https://doi.org/10.1109/TEVC.2017.2697503).
//! IEEE Transactions on Evolutionary Computation, 21(6), 956–975.
//!
//! \[<a id="Daulton2020">Daulton2020</a>\]: Daulton, S., Balandat, M., & Bakshy, E. (2020).
//! [Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization](https://arxiv.org/abs/2006.05078).
//! Advances in Neural Information Processing Systems 33 (NeurIPS 2020), 9851–9864.
//!
//! \[<a id="Renganathan2023">Renganathan2023</a>\]: Renganathan, S. A., & Carlson, K. E. (2023).
//! [qPOTS: Efficient batch multiobjective Bayesian optimization via Pareto optimal Thompson sampling](https://arxiv.org/abs/2310.15788).
//! arXiv:2310.15788.
//!
//! \[<a id="Emmerich2006">Emmerich2006</a>\]: Emmerich, M. T. M., Giannakoglou, K. C., & Naujoks, B. (2006).
//! [Single- and multiobjective evolutionary optimization assisted by Gaussian random field metamodels](https://doi.org/10.1109/TEVC.2005.859463).
//! IEEE Transactions on Evolutionary Computation, 10(4), 421–439.
//!
//! \[<a id="Saves2026">Saves2026</a>\]: Saves, P., Hallé-Hannan, E., Bussemaker, J., Diouane, Y., & Bartoli, N. (2026).
//! [Modeling hierarchical spaces: a review and unified framework for surrogate-based architecture design](https://doi.org/10.1007/s00158-026-04249-2).
//! Structural and Multidisciplinary Optimization, 69, 65.
//!
//! smtorg. (2018). Surrogate modeling toolbox. In [GitHub repository](https://github.com/SMTOrg/smt)
//!
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

pub mod criteria;

mod egor;
mod errors;
mod executor;
mod signals;
mod solver;
mod types;

// Optimizer builders and optimizers
pub use crate::egor::{Egor, EgorBuilder, EgorFactory};
pub use crate::solver::{
    EgorServiceApi, EgorServiceBuilder, EgorServiceFactory, EgorSolver, to_xtypes,
};
// Configuration
pub use crate::moo::{EimAggregation, MooConfig, MooStrategy};
pub use crate::solver::{
    CoegoStatus, EGO_DEFAULT_MAX_ITERS, EGO_DEFAULT_N_START, EGO_GP_OPTIM_MAX_EVAL,
    EGO_GP_OPTIM_N_START, EgorConfig, GpConfig, QEiConfig, RuntimeFlags, ValidEgorConfig,
};
pub use crate::types::{
    ConstraintStrategy, CstrSpec, FailsafeStrategy, FeasibleInfillStrategy, InfillOptimizer,
    InfillStrategy, QEiStrategy, transform_constraints, transform_constraints_at,
};
pub use crate::utils::{EGOBOX_LOG, EGOR_USE_GP_VAR_PORTFOLIO, HotStartMode};
// Iteration and activity strategies
pub use crate::solver::{
    ActivityStrategy, CooperativeActivity, FullActivity, IterationMode, IterationStrategy,
    LocalStepConfig, StandardEgoStrategy, TregoStrategy, activity_strategy, iteration_strategy,
};
// Objective and constraint functions
pub use crate::types::{Constraints, Cstr, CstrFn, InfillObjData, ObjFn, ObjFnResponse, UserFn};
// Results, state and errors
pub use crate::errors::{EgoError, Result};
pub use crate::moo::{ParetoResult, PredictedFront, PredictedFrontConfig};
pub use crate::solver::{
    CoegoState, DEFAULT_CSTR_TOL, DoeState, EgorState, GP_TRAINING_ERROR, OBJECTIVE_FUNCTION_ERROR,
    PendingUpdate, SurrogateState, TerminationReason, TerminationStatus, TregoState, TsRegionState,
};
pub use crate::types::OptimResult;
pub use crate::utils::{
    find_best_result_index, find_compromise_index, find_pareto_front_indices, load_gp_models,
};
// Output files
pub use crate::outputs::{
    CHECKPOINT_FILE, CONFIG_FILE, DOE_FILE, DOE_INITIAL_FILE, EGOR_GP_FILENAME,
    EGOR_INITIAL_GP_FILENAME, FAILED_POINTS_FILE, HISTORY_FILE, STATE_FILE_PREFIX,
};
// Surrogate models settings used by the configuration
pub use egobox_moe::{
    CorrelationSpec, DesignSpace, NbClusters, ParamTuning, Recombination, RegressionSpec,
    SurrogateBuilder, ThetaOptimizer, ThetaTuning, XType,
};

mod moo;
mod optimizers;
mod outputs;
#[cfg(test)]
mod test_utils;
mod utils;
