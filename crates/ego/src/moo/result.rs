//! Multi-objective optimization result

use crate::EgorState;
use crate::errors::{EgoError, Result};
use crate::moo::nsga2::{BatchFn, Nsga2, Nsga2Problem};
use crate::utils::to_user_space;
use egobox_moe::{DesignSpace, MixtureGpSurrogate, XType};
use linfa::Float;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s, stack};
use ndarray_rand::rand::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
use rayon::prelude::*;

/// Multi-objective optimization result returned by [`crate::Egor::run_pareto`]
///
/// `y_pareto`, `y_opt` and `y_doe` hold the objectives and the raw constraint values as returned
/// by the objective function, i.e. `n_obj + n_cstr` columns, like [`crate::OptimResult`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ParetoResult<F: Float> {
    /// Pareto set: x values of the points of the (constrained) Pareto front,
    /// in evaluation order. When no point is feasible, the point with the smallest
    /// constraint violation.
    pub x_pareto: Array2<F>,
    /// Pareto front: y values of the points of the Pareto set
    pub y_pareto: Array2<F>,
    /// Compromise point of the Pareto set (as returned by [`crate::Egor::run`]): the point of the
    /// front minimizing the uniform-weight augmented Tchebycheff function of the objectives
    /// normalized with the front bounds
    pub x_opt: Array1<F>,
    /// y value of the compromise point
    pub y_opt: Array1<F>,
    /// History of successive x values
    pub x_doe: Array2<F>,
    /// History of successive y values (e.g f(x_doe))
    pub y_doe: Array2<F>,
    /// EgorSolver final state
    pub state: EgorState<F>,
    /// Settings of the run needed by [`ParetoResult::predicted_front`]
    pub(crate) front_context: Option<FrontContext>,
}

/// Settings of the run, beyond its state, needed to predict the Pareto front
#[derive(Clone, Debug)]
pub(crate) struct FrontContext {
    /// Number of objectives
    pub(crate) n_obj: usize,
    /// Number of constraints modeled by surrogates, in their internal `<= 0` form
    pub(crate) n_cstr: usize,
    /// Whether the objectives are scalarized (ParEGO): no surrogate per objective
    pub(crate) scalarized: bool,
    /// Variable types
    pub(crate) xtypes: Vec<XType>,
    /// Hierarchical design space
    pub(crate) design_space: Option<DesignSpace>,
    /// Pareto set in the internal space of the surrogates
    pub(crate) x_pareto: Array2<f64>,
}

/// Relative size of the boxes of the box dominance of the predicted front
/// (see [`crate::moo::nsga2::Nsga2::eps`])
const PREDICTED_FRONT_EPS: f64 = 1e-3;

/// Settings of [`ParetoResult::predicted_front`]
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PredictedFrontConfig {
    /// Number of points of the NSGA-II population, an upper bound of the number of points of
    /// the predicted front
    pub pop_size: usize,
    /// Number of NSGA-II generations
    pub n_gen: usize,
    /// Random generator seed. When `None`, the generator of the final state is used, so that a
    /// seeded optimization gives a reproducible predicted front.
    pub seed: Option<u64>,
}

impl Default for PredictedFrontConfig {
    fn default() -> Self {
        PredictedFrontConfig {
            pop_size: 100,
            n_gen: 100,
            seed: None,
        }
    }
}

impl PredictedFrontConfig {
    /// Sets the population size
    pub fn pop_size(mut self, pop_size: usize) -> Self {
        self.pop_size = pop_size;
        self
    }

    /// Sets the number of generations
    pub fn n_gen(mut self, n_gen: usize) -> Self {
        self.n_gen = n_gen;
        self
    }

    /// Sets the random generator seed
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

/// Pareto front predicted by the surrogates (see [`ParetoResult::predicted_front`]), its points
/// sorted by increasing value of the first objective
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PredictedFront {
    /// x values of the points, as given to the objective function
    pub x: Array2<f64>,
    /// Predicted values of the objectives (surrogate means), one column per objective
    pub y: Array2<f64>,
    /// Predicted standard deviations of the objectives (surrogate standard deviations), which
    /// tell how reliable each part of the front is
    pub y_std: Array2<f64>,
    /// Whether the points satisfy the constraints as predicted by the surrogate means. When no
    /// point is predicted feasible, the front holds the points of smallest predicted violation.
    pub feasible: bool,
}

impl ParetoResult<f64> {
    /// Pareto front predicted by the surrogates of the final state: NSGA-II minimizes the means
    /// of the objective surrogates, subject to the means of the constraint surrogates being below
    /// their tolerance. Its population starts from the Pareto set and Latin hypercube points.
    ///
    /// The predicted front is denser than the evaluated one (`y_pareto`), but only as accurate as
    /// the surrogates: `y_std` tells where it can be trusted.
    ///
    /// Points whose objectives differ by less than 0.1 % of their ranges are compared as equal
    /// (box dominance), so that the front does not extend along surrogate noise.
    ///
    /// Function constraints ([`crate::CstrFn`]) are not applied: they are not available from
    /// the result.
    ///
    /// Fails after an optimization with [`crate::MooStrategy::ParEgo`], which does not model
    /// each objective with a surrogate, or when no surrogate was trained.
    pub fn predicted_front(&self, config: &PredictedFrontConfig) -> Result<PredictedFront> {
        let ctx = self.front_context.as_ref().ok_or_else(|| {
            EgoError::InvalidConfigError(
                "the predicted front needs a result of Egor::run_pareto".to_string(),
            )
        })?;
        if ctx.scalarized {
            return Err(EgoError::InvalidConfigError(
                "the predicted front needs one surrogate per objective, not available with \
                 MooStrategy::ParEgo: use MooStrategy::Ehvi, LogEhvi, Eim, QEhvi or Pots"
                    .to_string(),
            ));
        }
        if config.pop_size == 0 {
            return Err(EgoError::InvalidConfigError(
                "the population size of the predicted front should be positive".to_string(),
            ));
        }
        let models = &self.state.surrogate.models;
        if models.len() != ctx.n_obj + ctx.n_cstr {
            return Err(EgoError::InvalidConfigError(format!(
                "the predicted front needs the {} trained surrogates of the objectives and \
                 constraints, the final state has {}",
                ctx.n_obj + ctx.n_cstr,
                models.len()
            )));
        }
        let (obj_models, cstr_models) = models.split_at(ctx.n_obj);
        let objectives = |x: &ArrayView2<f64>| predictions(obj_models, x, Prediction::Mean);
        let constraints = |x: &ArrayView2<f64>| predictions(cstr_models, x, Prediction::Mean);
        let problem = Nsga2Problem {
            objectives: &objectives,
            constraints: (ctx.n_cstr > 0).then_some(&constraints as BatchFn),
            cstr_tol: self.state.doe.cstr_tol.slice(s![..ctx.n_cstr]).to_owned(),
            xtypes: &ctx.xtypes,
            design_space: ctx.design_space.as_ref(),
            jacobian: None,
        };
        let mut rng = match config.seed {
            Some(seed) => Xoshiro256Plus::seed_from_u64(seed),
            None => self
                .state
                .rng
                .clone()
                .unwrap_or_else(|| Xoshiro256Plus::seed_from_u64(0)),
        };
        let nsga2 = Nsga2 {
            pop_size: config.pop_size,
            n_gen: config.n_gen,
            // differences below 0.1 % of the objective ranges are taken as surrogate noise
            eps: Some(PREDICTED_FRONT_EPS),
            ..Nsga2::default()
        };
        let front = nsga2.minimize(&problem, Some(&ctx.x_pareto.view()), &mut rng);

        let first_obj: ArrayView1<f64> = front.y.column(0);
        let mut order: Vec<usize> = (0..first_obj.len()).collect();
        order.sort_by(|&a, &b| first_obj[a].total_cmp(&first_obj[b]).then(a.cmp(&b)));
        let x = front.x.select(Axis(0), &order);
        let y_std =
            predictions(obj_models, &x.view(), Prediction::Variance).mapv(|v| v.max(0.).sqrt());
        Ok(PredictedFront {
            x: to_user_space(&ctx.xtypes, ctx.design_space.as_ref(), &x),
            y: front.y.select(Axis(0), &order),
            y_std,
            feasible: front.violations.iter().all(|&v| v == 0.),
        })
    }
}

#[derive(Clone, Copy)]
enum Prediction {
    Mean,
    Variance,
}

/// Predictions of the `models` at the points `x`, one column per model, the models being
/// predicted in parallel. A failed prediction gives NaN values.
fn predictions(
    models: &[Box<dyn MixtureGpSurrogate>],
    x: &ArrayView2<f64>,
    prediction: Prediction,
) -> Array2<f64> {
    let columns: Vec<Array1<f64>> = models
        .par_iter()
        .map(|model| {
            match prediction {
                Prediction::Mean => model.predict(x),
                Prediction::Variance => model.predict_var(x),
            }
            .unwrap_or_else(|_| Array1::from_elem(x.nrows(), f64::NAN))
        })
        .collect();
    if columns.is_empty() {
        return Array2::zeros((x.nrows(), 0));
    }
    let views: Vec<ArrayView1<f64>> = columns.iter().map(|c| c.view()).collect();
    stack(Axis(1), &views).expect("predictions have one value per point")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moo::hypervolume::hypervolume;
    use crate::{EgorBuilder, MooStrategy};
    use approx::assert_abs_diff_eq;
    use ndarray::{Array2, ArrayView2, Zip, array, concatenate};

    /// ZDT1 of 3 variables in [0, 1], with the constraint `0.3 - x0 <= 0` when `constrained`
    fn zdt1(x: &ArrayView2<f64>, constrained: bool) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 2 + constrained as usize));
        Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
            let g = 1. + 9. * (x[1] + x[2]) / 2.;
            y[0] = x[0];
            y[1] = g * (1. - (x[0] / g).sqrt());
            if constrained {
                y[2] = 0.3 - x[0];
            }
        });
        y
    }

    fn run(constrained: bool, strategy: MooStrategy) -> ParetoResult<f64> {
        EgorBuilder::optimize(move |x: &ArrayView2<f64>| zdt1(x, constrained))
            .configure(|config| {
                config
                    .n_obj(2)
                    .n_cstr(constrained as usize)
                    .n_doe(10)
                    .max_iters(10)
                    .seed(42)
                    .configure_moo(|moo| moo.strategy(strategy))
            })
            .min_within(&array![[0., 1.], [0., 1.], [0., 1.]])
            .expect("optimizer configured")
            .run_pareto()
            .expect("ZDT1 optimized")
    }

    fn assert_consistent(res: &ParetoResult<f64>, front: &PredictedFront, n_obj: usize) {
        let n = front.x.nrows();
        assert_eq!(front.y.dim(), (n, n_obj));
        assert_eq!(front.y_std.dim(), (n, n_obj));
        assert!(front.x.iter().all(|v| (0. ..=1.).contains(v)));
        assert!(
            front
                .y
                .column(0)
                .windows(2)
                .into_iter()
                .all(|w| w[0] <= w[1])
        );
        assert!(front.y_std.iter().all(|v| *v >= 0.));
        for (k, model) in res.state.surrogate.models.iter().take(n_obj).enumerate() {
            // the means are predicted on batches of other sizes, which BLAS may round differently
            let mean = model.predict(&front.x.view()).unwrap();
            assert_abs_diff_eq!(front.y.column(k), mean.view(), epsilon = 1e-9);
        }
    }

    #[test]
    fn test_predicted_front_zdt1() {
        let res = run(false, MooStrategy::Ehvi);
        let config = PredictedFrontConfig::default().pop_size(50).n_gen(50);
        let front = res.predicted_front(&config).unwrap();
        assert!(front.feasible);
        assert_consistent(&res, &front, 2);
        assert!(
            front.x.nrows() > 2 * res.x_pareto.nrows(),
            "predicted front of {} points, evaluated one of {}",
            front.x.nrows(),
            res.x_pareto.nrows()
        );
        // where the surrogates are accurate, the true values of the predicted front dominate or
        // match the evaluated front, and approach the true front f2 = 1 - sqrt(f1), whose
        // hypervolume wrt (1.1, 1.1) is 1.21 - 1/3
        let ref_point = array![1.1, 1.1];
        let true_hv = hypervolume(&zdt1(&front.x.view(), false), &ref_point);
        let evaluated_hv = hypervolume(&res.y_pareto, &ref_point);
        assert!(
            true_hv >= evaluated_hv && true_hv > 0.75 * (1.21 - 1. / 3.),
            "hypervolume {true_hv} of the predicted front, {evaluated_hv} of the evaluated one"
        );
        // reproducible: the default seed comes from the final state
        let again = res.predicted_front(&config).unwrap();
        assert_eq!(front.x, again.x);
    }

    #[test]
    fn test_predicted_front_constrained() {
        let res = run(true, MooStrategy::Ehvi);
        let config = PredictedFrontConfig::default()
            .pop_size(50)
            .n_gen(50)
            .seed(0);
        let front = res.predicted_front(&config).unwrap();
        assert!(front.feasible);
        assert_consistent(&res, &front, 2);
        // the constraint surrogate mean is below its tolerance
        let cstr_mean = res.state.surrogate.models[2]
            .predict(&front.x.view())
            .unwrap();
        let tol = res.state.doe.cstr_tol[0];
        assert!(cstr_mean.iter().all(|&c| c <= tol), "{cstr_mean}");
    }

    #[test]
    fn test_predicted_front_mixed_integer() {
        // x1 integer in [0, 4] scaled to [0, 1]: the front has x1 = 0
        let xtypes = [XType::Float(0., 1.), XType::Int(0, 4), XType::Float(0., 1.)];
        let res = EgorBuilder::optimize(|x: &ArrayView2<f64>| {
            let x = concatenate![
                Axis(1),
                x.slice(s![.., 0..1]),
                x.slice(s![.., 1..2]).mapv(|v| v / 4.),
                x.slice(s![.., 2..3])
            ];
            zdt1(&x.view(), false)
        })
        .configure(|config| config.n_obj(2).n_doe(10).max_iters(5).seed(42))
        .min_within_mixint_space(&xtypes)
        .expect("optimizer configured")
        .run_pareto()
        .expect("ZDT1 optimized");
        let front = res
            .predicted_front(&PredictedFrontConfig::default().pop_size(30).n_gen(30))
            .unwrap();
        assert!(front.x.nrows() > 0);
        for x in front.x.rows() {
            assert!(x[1] == x[1].round() && (0. ..=4.).contains(&x[1]), "x {x}");
        }
    }

    #[test]
    fn test_predicted_front_parego() {
        let res = run(false, MooStrategy::ParEgo);
        let err = res.predicted_front(&PredictedFrontConfig::default());
        assert!(matches!(err, Err(EgoError::InvalidConfigError(_))));
    }
}
