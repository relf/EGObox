//! Infill criterion optimizer: a facade configured once (objective, constraints, bounds,
//! starting point, tolerances) that runs the [Basin](https://basin.rs) pure Rust
//! implementation of the selected [`InfillOptimizer`]. It is used internally by
//! [`EgorSolver`](crate::EgorSolver) to optimize the infill criterion at each iteration.

use crate::{InfillObjData, InfillOptimizer};
use egobox_gp::Cancellation;
use ndarray::{Array1, Array2, ArrayView1, arr1};

use crate::types::UserFn;
pub(crate) trait OptFn<U>: UserFn<U> + Sync {}
impl<T, U> OptFn<U> for T where T: UserFn<U> + Sync {}

pub const INFILL_MAX_EVAL_DEFAULT: usize = 2000;

/// Facade for various optimization algorithms
pub(crate) struct Optimizer<'a> {
    algo: InfillOptimizer,
    fun: &'a dyn OptFn<InfillObjData<f64>>,
    cons: Vec<&'a dyn OptFn<InfillObjData<f64>>>,
    bounds: Array2<f64>,
    user_data: &'a InfillObjData<f64>,
    max_eval: usize,
    xinit: Array1<f64>,
    ftol_abs: f64,
    ftol_rel: f64,
    cancellation: Cancellation,
}

impl<'a> Optimizer<'a> {
    pub fn new(
        algo: InfillOptimizer,
        fun: &'a dyn OptFn<InfillObjData<f64>>,
        cons: &[&'a dyn OptFn<InfillObjData<f64>>],
        user_data: &'a InfillObjData<f64>,
        bounds: &Array2<f64>,
        xinit: &ArrayView1<f64>,
    ) -> Self {
        Optimizer {
            algo,
            fun,
            cons: cons.to_vec(),
            bounds: bounds.clone(),
            user_data,
            max_eval: INFILL_MAX_EVAL_DEFAULT,
            xinit: xinit.to_owned(),
            ftol_abs: 0.,
            ftol_rel: 0.,
            cancellation: Cancellation::default(),
        }
    }

    /// Stop the optimization early once cancelled
    pub fn cancellation(&mut self, cancellation: &Cancellation) -> &mut Self {
        self.cancellation = cancellation.clone();
        self
    }

    pub fn ftol_abs(&mut self, ftol_abs: f64) -> &mut Self {
        self.ftol_abs = ftol_abs;
        self
    }

    pub fn ftol_rel(&mut self, ftol_rel: f64) -> &mut Self {
        self.ftol_rel = ftol_rel;
        self
    }

    pub fn max_eval(&mut self, max_eval: usize) -> &mut Self {
        self.max_eval = max_eval;
        self
    }

    /// Minimize the objective function subject to constraints with the selected algorithm
    pub fn minimize(&self) -> (f64, Array1<f64>) {
        use egobox_gp::basin_optimizer::{Algorithm, Settings, minimize};
        use std::cell::RefCell;
        let user_data = RefCell::new(self.user_data.clone());
        let bounds: Vec<_> = self.bounds.outer_iter().map(|r| (r[0], r[1])).collect();
        let xinit = self.xinit.to_vec();
        let objective =
            |x: &[f64], g: Option<&mut [f64]>| (self.fun)(x, g, &mut user_data.borrow_mut());
        let constraint = |i: usize, x: &[f64], g: Option<&mut [f64]>| {
            (self.cons[i])(x, g, &mut user_data.borrow_mut())
        };
        let algorithm = match self.algo {
            InfillOptimizer::Cobyla => Algorithm::Cobyla,
            InfillOptimizer::Slsqp => Algorithm::Slsqp,
            InfillOptimizer::Lbfgsb => {
                assert!(
                    self.cons.is_empty(),
                    "L-BFGS-B infill optimizer handles bound constraints only"
                );
                Algorithm::Lbfgsb
            }
        };
        let (value, point) = minimize(
            algorithm,
            &objective,
            &constraint,
            Settings {
                xinit: &xinit,
                bounds: &bounds,
                n_constraints: self.cons.len(),
                max_evals: self.max_eval,
                ftol_abs: self.ftol_abs,
                ftol_rel: self.ftol_rel,
                initial_radius: 0.5,
                max_step: None,
                bounded_evaluations: true,
                cancellation: self.cancellation.clone(),
            },
        );
        (value, arr1(&point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn constrained_minimization() {
        let data = InfillObjData::default();
        let objective = |x: &[f64], g: Option<&mut [f64]>, _: &mut InfillObjData<f64>| {
            if let Some(g) = g {
                g[0] = -1.;
            }
            -x[0]
        };
        // x <= 1
        let constraint = |x: &[f64], g: Option<&mut [f64]>, _: &mut InfillObjData<f64>| {
            if let Some(g) = g {
                g[0] = 1.;
            }
            x[0] - 1.
        };
        for algorithm in [InfillOptimizer::Cobyla, InfillOptimizer::Slsqp] {
            let (value, point) = Optimizer::new(
                algorithm.clone(),
                &objective,
                &[&constraint],
                &data,
                &array![[0., 2.]],
                &array![0.].view(),
            )
            .ftol_abs(1e-10)
            .ftol_rel(1e-10)
            .minimize();
            assert!((point[0] - 1.).abs() < 1e-5, "{algorithm:?}: {point}");
            assert!((value + 1.).abs() < 1e-5);
        }
    }

    #[test]
    fn lbfgsb_minimizes_within_bounds() {
        let data = InfillObjData::default();
        let objective = |x: &[f64], g: Option<&mut [f64]>, _: &mut InfillObjData<f64>| {
            if let Some(g) = g {
                g[0] = 2. * (x[0] - 3.);
                g[1] = 4. * (x[1] + 0.5);
            }
            (x[0] - 3.).powi(2) + 2. * (x[1] + 0.5).powi(2)
        };
        let (value, point) = Optimizer::new(
            InfillOptimizer::Lbfgsb,
            &objective,
            &[],
            &data,
            &array![[-1., 2.], [-1., 1.]],
            &array![0., 0.5].view(),
        )
        .ftol_abs(1e-10)
        .ftol_rel(1e-10)
        .minimize();
        // x[0] optimum is out of the box: stopped at the upper bound
        assert!((point[0] - 2.).abs() < 1e-6, "{point}");
        assert!((point[1] + 0.5).abs() < 1e-5, "{point}");
        assert!((value - 1.).abs() < 1e-8, "{value}");
    }
}
