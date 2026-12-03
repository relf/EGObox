//! Mixture of Gaussian processes on a hierarchical design space, with the
//! algebraic kernel

use super::DesignSpace;
use super::embedding::Embedding;
use crate::errors::{MoeError, Result};
use crate::mixint::space::{check_enum_indices, fold_gradients, unfold_with_enum_mask};
use crate::persistence::{read_model, write_model};
use crate::{
    Clustered, Clustering, CorrelationSpec, FullGpSurrogate, GpFileFormat, GpMetrics, GpMixture,
    GpMixtureParams, GpQualityAssurance, GpSurrogate, GpSurrogateExt, GpType, IaeAlphaPlotData,
    MixtureGpSurrogate, NbClusters, Recombination,
};
use egobox_gp::ThetaTuning;
use linfa::traits::Fit;
use linfa::{DatasetBase, ParamGuard};
use ndarray::{
    Array1, Array2, ArrayBase, ArrayView1, ArrayView2, Axis, Data, Ix1, Ix2, concatenate,
};
use serde::{Deserialize, Serialize};

/// GP options which prevent the algebraic kernel of [`HierarchicalGpMixture`],
/// if any.
///
/// The algebraic kernel requires full GP experts and a single cluster. Every
/// correlation model and PLS dimension reduction (over the variables, see
/// [`GpParams::theta_groups`](egobox_gp::GpParams::theta_groups)) are
/// supported: the `_correlation_spec` and `_kpls_dim` arguments are kept for
/// compatibility and ignored.
pub fn algebraic_kernel_unsupported_option(
    _correlation_spec: CorrelationSpec,
    n_clusters: &NbClusters,
    _kpls_dim: Option<usize>,
    gp_type: &GpType<f64>,
) -> Option<String> {
    if !n_clusters.is_mono() {
        Some(format!("{n_clusters:?} clusters instead of one"))
    } else if !matches!(gp_type, GpType::FullGp) {
        Some("sparse GP experts".to_string())
    } else {
        None
    }
}

/// Checked parameters of [`HierarchicalGpMixture`]
#[derive(Clone, Serialize, Deserialize)]
pub struct HierarchicalGpMixtureValidParams {
    /// Parameters of the mixture trained on the embedding
    gpmix_params: GpMixtureParams<f64>,
    /// The hierarchical design space
    design_space: DesignSpace,
    /// Whether points are given in folded space (one column per variable,
    /// Enum variables given by their level index) or in the relaxed space
    /// (one column per Enum level)
    work_in_folded_space: bool,
}

/// Parameters of [`HierarchicalGpMixture`]
#[derive(Clone, Serialize, Deserialize)]
pub struct HierarchicalGpMixtureParams(HierarchicalGpMixtureValidParams);

impl HierarchicalGpMixtureParams {
    /// Parameters of a mixture on `design_space` trained with the given mixture
    /// parameters, working in the relaxed space.
    ///
    /// The mixture parameters must allow the algebraic kernel (see
    /// [`algebraic_kernel_unsupported_option`]).
    pub fn new(design_space: &DesignSpace, gpmix_params: &GpMixtureParams<f64>) -> Self {
        HierarchicalGpMixtureParams(HierarchicalGpMixtureValidParams {
            gpmix_params: gpmix_params.clone(),
            design_space: design_space.clone(),
            work_in_folded_space: false,
        })
    }

    /// Sets whether points are given in folded space (one column per variable,
    /// Enum variables given by their level index) or in the relaxed space (one
    /// column per Enum level, the default)
    pub fn work_in_folded_space(mut self, work_in_folded_space: bool) -> Self {
        self.0.work_in_folded_space = work_in_folded_space;
        self
    }
}

impl HierarchicalGpMixtureValidParams {
    /// The hierarchical design space
    pub fn design_space(&self) -> &DesignSpace {
        &self.design_space
    }

    /// Whether points are given in folded space
    pub fn work_in_folded_space(&self) -> bool {
        self.work_in_folded_space
    }

    /// Points in the relaxed space, corrected, with the variables they include
    fn corrected(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<(Array2<f64>, Array2<bool>)> {
        if self.work_in_folded_space {
            check_enum_indices(self.design_space.xtypes(), x)?;
            let xunfold = unfold_with_enum_mask(self.design_space.xtypes(), x);
            self.design_space.correct_get_included_unfolded(&xunfold)
        } else {
            self.design_space.correct_get_included_unfolded(x)
        }
    }

    /// Mixture parameters for training on the embedding: the columns of each
    /// variable form a theta group. Without PLS, one theta per variable, and
    /// initial thetas and bounds given per column of the relaxed space reduced
    /// to their first column of each variable. With PLS, one theta per PLS
    /// component (tunings kept as given), the PLS rotation being reduced to one
    /// row per variable; PLS with as many components as variables or more is
    /// dropped, there being nothing to reduce. The options are already checked
    /// to allow the algebraic kernel.
    fn embedding_gpmix_params(&self, embedding: &Embedding) -> Result<GpMixtureParams<f64>> {
        let gpmix = self.gpmix_params.check_ref()?;
        let n_vars = self.design_space.xtypes().len();
        let kpls_dim = gpmix.kpls_dim().filter(|&d| {
            let reduces = d < n_vars;
            if !reduces {
                log::info!(
                    "PLS dimension reduction (kpls_dim = {d}) dropped: \
                     the hierarchical design space has {n_vars} variables"
                );
            }
            reduces
        });
        let tunings: Vec<_> = if kpls_dim.is_some() {
            gpmix.theta_tunings().to_vec()
        } else {
            gpmix
                .theta_tunings()
                .iter()
                .map(|tuning| per_variable(tuning, embedding))
                .collect()
        };
        // A single cluster, whose prediction is the expert's: hard recombination
        // gives the same predictions as a smooth one, whose gradients go through
        // the gaussian mixture density, which can underflow in the embedding
        // space (0/0 away from the training points)
        Ok(self
            .gpmix_params
            .clone()
            .recombination(Recombination::Hard)
            .kpls_dim(kpls_dim)
            .theta_tunings(&tunings)
            .theta_groups(Some(embedding.theta_groups()))
            .unscaled_columns(&embedding.unscaled_columns()))
    }

    /// Train the mixture on the given points (`xt`, `yt`)
    pub fn train(
        &self,
        xt: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        yt: &ArrayBase<impl Data<Elem = f64>, Ix1>,
    ) -> Result<HierarchicalGpMixture> {
        self.train_with(xt, yt, None)
    }

    fn train_with(
        &self,
        xt: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        yt: &ArrayBase<impl Data<Elem = f64>, Ix1>,
        clustering: Option<&Clustering>,
    ) -> Result<HierarchicalGpMixture> {
        let embedding = Embedding::new(&self.design_space);
        let (xc, included) = self.corrected(xt)?;
        let xemb = embedding.embed(&xc, &included);
        let gpmix_params = self.embedding_gpmix_params(&embedding)?;
        let moe = match clustering {
            None => gpmix_params.check()?.train(&xemb, &yt.to_owned())?,
            Some(clustering) => {
                gpmix_params
                    .check()?
                    .train_on_clusters(&xemb, &yt.to_owned(), clustering)?
            }
        };
        Ok(HierarchicalGpMixture {
            moe,
            embedding,
            training_data: (xt.to_owned(), yt.to_owned()),
            params: self.clone(),
        })
    }

    /// Train the mixture on the given clustering (of the embedded points)
    pub fn train_on_clusters(
        &self,
        xt: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        yt: &ArrayBase<impl Data<Elem = f64>, Ix1>,
        clustering: &Clustering,
    ) -> Result<HierarchicalGpMixture> {
        self.train_with(xt, yt, Some(clustering))
    }
}

/// Theta tuning given per column of the relaxed space reduced to one value per
/// theta group, that of its first column. Tunings given with one value or one
/// value per group are kept.
fn per_variable(tuning: &ThetaTuning<f64>, embedding: &Embedding) -> ThetaTuning<f64> {
    let groups = embedding.input_groups();
    let n_groups = groups.last().map_or(0, |g| g + 1);
    let per_column = |n: usize| n == embedding.n_input() && n != n_groups;
    let first = |g: usize| groups.iter().position(|&h| h == g).unwrap();
    let reduce = |a: &Array1<f64>| {
        if per_column(a.len()) {
            Array1::from_iter((0..n_groups).map(|g| a[first(g)]))
        } else {
            a.to_owned()
        }
    };
    let reduce_bounds = |b: &Array1<(f64, f64)>| {
        if per_column(b.len()) {
            Array1::from_iter((0..n_groups).map(|g| b[first(g)]))
        } else {
            b.to_owned()
        }
    };
    match tuning {
        ThetaTuning::Fixed(init) => ThetaTuning::Fixed(reduce(init)),
        ThetaTuning::Full { init, bounds } => ThetaTuning::Full {
            init: reduce(init),
            bounds: reduce_bounds(bounds),
        },
        ThetaTuning::Partial {
            init,
            bounds,
            active,
        } => {
            let active = if per_column(init.len()) {
                let mut active: Vec<usize> = active.iter().map(|&c| groups[c]).collect();
                active.dedup();
                active
            } else {
                active.clone()
            };
            ThetaTuning::Partial {
                init: reduce(init),
                bounds: reduce_bounds(bounds),
                active,
            }
        }
    }
}

impl<D: Data<Elem = f64>> Fit<ArrayBase<D, Ix2>, ArrayBase<D, Ix1>, MoeError>
    for HierarchicalGpMixtureValidParams
{
    type Object = HierarchicalGpMixture;

    fn fit(
        &self,
        dataset: &DatasetBase<ArrayBase<D, Ix2>, ArrayBase<D, Ix1>>,
    ) -> Result<Self::Object> {
        self.train_with(dataset.records(), dataset.targets(), None)
    }
}

impl ParamGuard for HierarchicalGpMixtureParams {
    type Checked = HierarchicalGpMixtureValidParams;
    type Error = MoeError;

    fn check_ref(&self) -> Result<&Self::Checked> {
        let gpmix = self.0.gpmix_params.check_ref()?;
        if let Some(option) = algebraic_kernel_unsupported_option(
            gpmix.correlation_spec(),
            &gpmix.n_clusters(),
            gpmix.kpls_dim(),
            gpmix.gp_type(),
        ) {
            return Err(MoeError::InvalidValueError(format!(
                "The algebraic kernel of a hierarchical design space doesn't support {option}"
            )));
        }
        if self.0.design_space.xtypes().is_empty() {
            return Err(MoeError::InvalidValueError(
                "The design space has no variable".to_string(),
            ));
        }
        Ok(&self.0)
    }

    fn check(self) -> Result<Self::Checked> {
        self.check_ref()?;
        Ok(self.0)
    }
}

impl From<HierarchicalGpMixtureValidParams> for HierarchicalGpMixtureParams {
    fn from(item: HierarchicalGpMixtureValidParams) -> Self {
        HierarchicalGpMixtureParams(item)
    }
}

/// Mixture of Gaussian processes on a hierarchical design space, with the
/// algebraic kernel (Saves et al. 2026, Eqs. 6–8).
///
/// Points are corrected (see [`DesignSpace::correct_get_included`]), then
/// embedded so that the correlation model of the experts (any of them), applied
/// to the Euclidean norm of the differences of the columns of each variable with
/// one theta per variable, is the algebraic kernel: a decreed Float, Int or Ord
/// variable takes two columns, the point of the unit circle at angle `2·atan(u)`
/// when included (`u` being its value scaled to [0, 1] by its bounds) or
/// `[0, 0]` when excluded; an Enum variable keeps its one-hot columns, all zeros
/// when excluded; other variables keep their column.
///
/// Unlike [`MixintGpMixture`](crate::MixintGpMixture) trained on corrected
/// points, which can't tell an excluded variable from an included one at its
/// default value, an excluded variable is at the same distance from all the
/// values of the variable.
#[derive(Clone, Serialize, Deserialize)]
pub struct HierarchicalGpMixture {
    /// The mixture trained on the embedding
    moe: GpMixture,
    /// The embedding of the design space points
    embedding: Embedding,
    /// Training inputs (as given) and outputs
    training_data: (Array2<f64>, Array1<f64>),
    /// Parameters used to train this model
    params: HierarchicalGpMixtureValidParams,
}

impl std::fmt::Display for HierarchicalGpMixture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hierarchical{}", self.moe)
    }
}

impl HierarchicalGpMixture {
    /// Parameters of a mixture on `design_space` with default mixture
    /// parameters (see [`GpMixtureParams::new`])
    pub fn params(design_space: &DesignSpace) -> HierarchicalGpMixtureParams {
        HierarchicalGpMixtureParams::new(design_space, &GpMixtureParams::new())
    }

    /// The hierarchical design space
    pub fn design_space(&self) -> &DesignSpace {
        &self.params.design_space
    }

    /// Load a model from the given file
    pub fn load(path: &str, format: GpFileFormat) -> Result<Box<HierarchicalGpMixture>> {
        read_model(path, format).map(Box::new)
    }

    /// Embedded points of the corrected `x`, with the corrected points (relaxed
    /// space) and the variables they include
    fn embedded(&self, x: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>, Array2<bool>)> {
        let (xc, included) = self.params.corrected(x)?;
        let xemb = self.embedding.embed(&xc, &included);
        Ok((xemb, xc, included))
    }

    /// Gradients wrt the given inputs from gradients wrt the embedding, at
    /// corrected points `xc` including the `included` variables: in folded
    /// space, one column per variable (NaN for Enum variables)
    fn to_input_gradients(
        &self,
        xc: &Array2<f64>,
        included: &Array2<bool>,
        grads: &Array2<f64>,
    ) -> Array2<f64> {
        let grads = self.embedding.input_gradients(xc, included, grads);
        if self.params.work_in_folded_space {
            fold_gradients(self.params.design_space.xtypes(), &grads)
        } else {
            grads
        }
    }

    /// Update the mixture with new data points, keeping the hyperparameters
    /// (see [`GpMixture::update`])
    pub fn update(
        self,
        x_new: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_new: &ArrayBase<impl Data<Elem = f64>, Ix1>,
    ) -> Result<HierarchicalGpMixture> {
        let (xemb, _, _) = self.embedded(&x_new.view())?;
        let moe = self.moe.update(&xemb, y_new)?;
        let concat_err = |e: ndarray::ShapeError| {
            MoeError::GpError(egobox_gp::GpError::InvalidValueError(e.to_string()))
        };
        let xt = concatenate(Axis(0), &[self.training_data.0.view(), x_new.view()])
            .map_err(concat_err)?;
        let yt = concatenate(Axis(0), &[self.training_data.1.view(), y_new.view()])
            .map_err(concat_err)?;
        Ok(HierarchicalGpMixture {
            moe,
            embedding: self.embedding,
            training_data: (xt, yt),
            params: self.params,
        })
    }
}

impl Clustered for HierarchicalGpMixture {
    fn n_clusters(&self) -> usize {
        self.moe.n_clusters()
    }

    fn recombination(&self) -> Recombination<f64> {
        self.moe.recombination()
    }

    /// Clustering of the embedded points
    fn to_clustering(&self) -> Clustering {
        Clustering::new(self.moe.gmx().clone(), self.moe.recombination())
    }
}

#[typetag::serde]
impl GpSurrogate for HierarchicalGpMixture {
    /// Input and output dimensions: one input per variable in folded space,
    /// one per column of the relaxed space otherwise
    fn dims(&self) -> (usize, usize) {
        let ny = self.moe.dims().1;
        if self.params.work_in_folded_space {
            (self.params.design_space.xtypes().len(), ny)
        } else {
            (self.embedding.n_input(), ny)
        }
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<Array1<f64>> {
        let (xemb, _, _) = self.embedded(x)?;
        self.moe.predict(&xemb)
    }

    fn predict_var(&self, x: &ArrayView2<f64>) -> Result<Array1<f64>> {
        let (xemb, _, _) = self.embedded(x)?;
        self.moe.predict_var(&xemb)
    }

    fn predict_valvar(&self, x: &ArrayView2<f64>) -> Result<(Array1<f64>, Array1<f64>)> {
        let (xemb, _, _) = self.embedded(x)?;
        self.moe.predict_valvar(&xemb)
    }

    fn save(&self, path: &str, format: GpFileFormat) -> Result<()> {
        write_model(path, self, format)
    }
}

#[typetag::serde]
impl GpSurrogateExt for HierarchicalGpMixture {
    fn predict_gradients(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let (xemb, xc, included) = self.embedded(x)?;
        let grads = self.moe.predict_gradients(&xemb)?;
        Ok(self.to_input_gradients(&xc, &included, &grads))
    }

    fn predict_var_gradients(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let (xemb, xc, included) = self.embedded(x)?;
        let grads = self.moe.predict_var_gradients(&xemb)?;
        Ok(self.to_input_gradients(&xc, &included, &grads))
    }

    fn predict_valvar_gradients(&self, x: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>)> {
        let (xemb, xc, included) = self.embedded(x)?;
        let (val_grads, var_grads) = self.moe.predict_valvar_gradients(&xemb)?;
        Ok((
            self.to_input_gradients(&xc, &included, &val_grads),
            self.to_input_gradients(&xc, &included, &var_grads),
        ))
    }

    fn predict_valvar_with_gradients(
        &self,
        x: &ArrayView2<f64>,
    ) -> Result<(Array1<f64>, Array1<f64>, Array2<f64>, Array2<f64>)> {
        let (xemb, xc, included) = self.embedded(x)?;
        let (val, var, val_grads, var_grads) = self.moe.predict_valvar_with_gradients(&xemb)?;
        Ok((
            val,
            var,
            self.to_input_gradients(&xc, &included, &val_grads),
            self.to_input_gradients(&xc, &included, &var_grads),
        ))
    }

    fn sample(&self, x: &ArrayView2<f64>, n_traj: usize) -> Result<Array2<f64>> {
        let (xemb, _, _) = self.embedded(x)?;
        self.moe.sample(&xemb, n_traj)
    }

    fn predict_covariance(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>> {
        let (xemb, _, _) = self.embedded(x)?;
        self.moe.predict_covariance(&xemb.view())
    }
}

impl GpMetrics<MoeError, HierarchicalGpMixtureParams, Self> for HierarchicalGpMixture {
    fn params(&self) -> HierarchicalGpMixtureParams {
        self.params.clone().into()
    }

    fn training_data(&self) -> &(Array2<f64>, Array1<f64>) {
        &self.training_data
    }
}

#[typetag::serde]
impl GpQualityAssurance for HierarchicalGpMixture {
    fn training_data(&self) -> &(Array2<f64>, Array1<f64>) {
        (self as &dyn GpMetrics<_, _, _>).training_data()
    }

    fn q2_k(&self, kfold: usize) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).q2_k_score(kfold)
    }
    fn q2(&self) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).q2_score()
    }

    fn pva_k(&self, kfold: usize) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).pva_k_score(kfold)
    }
    fn pva(&self) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).pva_score()
    }

    fn iae_alpha_k(&self, kfold: usize) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).iae_alpha_k_score(kfold, None)
    }
    fn iae_alpha_k_score_with_plot(&self, kfold: usize, plot_data: &mut IaeAlphaPlotData) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).iae_alpha_k_score(kfold, Some(plot_data))
    }
    fn iae_alpha(&self) -> f64 {
        (self as &dyn GpMetrics<_, _, _>).iae_alpha_score(None)
    }
}

#[typetag::serde]
impl MixtureGpSurrogate for HierarchicalGpMixture {
    fn experts(&self) -> &Vec<Box<dyn FullGpSurrogate>> {
        self.moe.experts()
    }

    fn update(
        &self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView1<f64>,
    ) -> Result<Box<dyn MixtureGpSurrogate>> {
        Ok(Box::new(HierarchicalGpMixture::update(
            self.clone(),
            x_new,
            y_new,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MixintGpMixtureParams, SurrogateBuilder, XType};
    use approx::assert_abs_diff_eq;
    use ndarray::{Array, array};
    use ndarray_rand::rand::SeedableRng;
    use rand_xoshiro::Xoshiro256Plus;

    /// x0 meta Enum(2) decreeing x1 Float(0, 2) and x2 Enum(3) when at level 1
    fn design_space() -> DesignSpace {
        let mut ds = DesignSpace::new(&[XType::Enum(2), XType::Float(0., 2.), XType::Enum(3)]);
        ds.decreed_var(1, 0, &[1.]).unwrap();
        ds.decreed_var(2, 0, &[1.]).unwrap();
        ds
    }

    /// Points in folded space: both configurations, several levels
    fn xfolded() -> Array2<f64> {
        array![
            [0., 0., 0.],
            [1., 0.1, 0.],
            [1., 0.7, 1.],
            [1., 1.2, 2.],
            [1., 1.9, 0.],
            [1., 0.4, 2.],
            [1., 1.5, 1.],
            [1., 1.0, 0.],
        ]
    }

    fn f(x: &Array2<f64>) -> Array1<f64> {
        x.rows()
            .into_iter()
            .map(|r| {
                if r[0] == 0. {
                    1.
                } else {
                    (3. * r[1]).sin() + 0.5 * r[2]
                }
            })
            .collect()
    }

    fn relaxed(ds: &DesignSpace, x: &Array2<f64>) -> Array2<f64> {
        crate::to_continuous_space(ds.xtypes(), x)
    }

    /// One-dimensional correlation `k(θ, d)` of egobox correlation models at a
    /// distance `d`
    fn corr_1d(spec: CorrelationSpec) -> fn(f64, f64) -> f64 {
        match spec {
            CorrelationSpec::SQUAREDEXPONENTIAL => |t, d| (-0.5 * t * t * d * d).exp(),
            CorrelationSpec::ABSOLUTEEXPONENTIAL => |t, d| (-t * d).exp(),
            CorrelationSpec::MATERN32 => |t, d| {
                let a = 3f64.sqrt() * t * d;
                (1. + a) * (-a).exp()
            },
            CorrelationSpec::MATERN52 => |t, d| {
                let a = 5f64.sqrt() * t * d;
                (1. + a + a * a / 3.) * (-a).exp()
            },
            _ => unreachable!("a single correlation model"),
        }
    }

    /// Kernel of Eqs. 6–8 between two corrected points of folded space, with
    /// the algebraic distance of App. C (Case 3): the product over the variables
    /// of the one-dimensional correlation `k` at their distances
    fn kernel(
        ds: &DesignSpace,
        k: fn(f64, f64) -> f64,
        theta: &[f64],
        a: &[f64],
        b: &[f64],
    ) -> f64 {
        let (_, inc) = ds
            .correct_get_included(&Array::from_shape_vec((2, 3), [a, b].concat()).unwrap())
            .unwrap();
        // one-hot levels are √2 apart
        let level = |x: f64, y: f64| if x == y { 0. } else { 2f64.sqrt() };
        let algebraic = |x: f64, y: f64| {
            let (u, v) = (x / 2., y / 2.);
            2. * (u - v).abs() / ((1. + u * u).sqrt() * (1. + v * v).sqrt())
        };
        let hier = |i: usize, d: f64| match (inc[[0, i]], inc[[1, i]]) {
            (true, true) => d,
            (false, false) => 0.,
            _ => 1.,
        };
        let d = [
            level(a[0], b[0]),
            hier(1, algebraic(a[1], b[1])),
            hier(2, level(a[2], b[2])),
        ];
        (0..3).map(|i| k(theta[i], d[i])).product()
    }

    /// Solve `m x = b` (Gaussian elimination with partial pivoting)
    fn solve(mut m: Array2<f64>, mut b: Array1<f64>) -> Array1<f64> {
        let n = b.len();
        for k in 0..n {
            let p = (k..n)
                .max_by(|&i, &j| m[[i, k]].abs().total_cmp(&m[[j, k]].abs()))
                .unwrap();
            for j in 0..n {
                m.swap([k, j], [p, j]);
            }
            b.swap(k, p);
            for i in k + 1..n {
                let c = m[[i, k]] / m[[k, k]];
                for j in k..n {
                    m[[i, j]] -= c * m[[k, j]];
                }
                b[i] -= c * b[k];
            }
        }
        let mut x = Array1::zeros(n);
        for k in (0..n).rev() {
            x[k] = (b[k] - (k + 1..n).map(|j| m[[k, j]] * x[j]).sum::<f64>()) / m[[k, k]];
        }
        x
    }

    #[test]
    fn test_kernel_matches_algebraic_kriging() {
        let ds = design_space();
        let theta = [0.8, 1.3, 0.6];
        let xt = xfolded();
        let yt = f(&xt);
        for spec in [
            CorrelationSpec::SQUAREDEXPONENTIAL,
            CorrelationSpec::ABSOLUTEEXPONENTIAL,
            CorrelationSpec::MATERN32,
            CorrelationSpec::MATERN52,
        ] {
            let gpmix =
                GpMixtureParams::new_with_rng(GpType::FullGp, Xoshiro256Plus::seed_from_u64(0))
                    .correlation_spec(spec)
                    .theta_tunings(&[ThetaTuning::Fixed(Array1::from(theta.to_vec()))]);
            let model = HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .work_in_folded_space(true)
                .check()
                .unwrap()
                .train(&xt, &yt)
                .unwrap();
            assert_eq!(model.experts()[0].theta().to_vec(), theta.to_vec());

            // Kriging with a constant trend and the kernel of Eqs. 6–8
            let k = corr_1d(spec);
            let n = xt.nrows();
            let rows: Vec<Vec<f64>> = xt.rows().into_iter().map(|r| r.to_vec()).collect();
            let r =
                Array2::from_shape_fn((n, n), |(i, j)| kernel(&ds, k, &theta, &rows[i], &rows[j]));
            let ones = Array1::ones(n);
            let rinv_y = solve(r.clone(), yt.clone());
            let rinv_1 = solve(r.clone(), ones.clone());
            let mu = ones.dot(&rinv_y) / ones.dot(&rinv_1);
            let gamma = solve(r, &yt - mu);

            let xtest = array![[1., 0.3, 1.], [1., 1.7, 2.], [0., 0., 0.], [1., 0.9, 0.]];
            let expected: Array1<f64> = xtest
                .rows()
                .into_iter()
                .map(|x| {
                    let rx: Array1<f64> = rows
                        .iter()
                        .map(|t| kernel(&ds, k, &theta, &x.to_vec(), t))
                        .collect();
                    mu + rx.dot(&gamma)
                })
                .collect();
            let pred = model.predict(&xtest.view()).unwrap();
            assert_abs_diff_eq!(pred, expected, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_interpolation_and_excluded_values() {
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        let model = HierarchicalGpMixture::params(&ds)
            .check()
            .unwrap()
            .train(&xt, &yt)
            .unwrap();
        assert_eq!(model.dims(), (6, 1));
        assert_eq!(model.experts()[0].theta().len(), 3); // one theta per variable
        // the correlation matrix mixes both configurations and stays positive
        // definite: the model interpolates
        assert_abs_diff_eq!(model.predict(&xt.view()).unwrap(), yt, epsilon = 1e-6);

        // values of excluded variables don't matter
        let x = relaxed(&ds, &array![[0., 0.3, 1.], [0., 1.8, 2.]]);
        let pred = model.predict(&x.view()).unwrap();
        assert_abs_diff_eq!(pred[0], pred[1], epsilon = 1e-12);
        assert_abs_diff_eq!(pred[0], 1., epsilon = 1e-6);
    }

    #[test]
    fn test_gradients() {
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        for spec in [
            CorrelationSpec::SQUAREDEXPONENTIAL,
            CorrelationSpec::MATERN52,
        ] {
            let gpmix = GpMixtureParams::new().correlation_spec(spec);
            let model = HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .unwrap()
                .train(&xt, &yt)
                .unwrap();

            let x = relaxed(&ds, &array![[1., 0.55, 1.], [0., 0.5, 0.]]);
            let grads = model.predict_gradients(&x.view()).unwrap();
            let var_grads = model.predict_var_gradients(&x.view()).unwrap();
            let h = 1e-6;
            let fd = |pred: &dyn Fn(&Array2<f64>) -> Array1<f64>| {
                let (mut xp, mut xm) = (x.clone(), x.clone());
                xp[[0, 2]] += h;
                xm[[0, 2]] -= h;
                (pred(&xp)[0] - pred(&xm)[0]) / (2. * h)
            };
            // x1 included in the first point
            let val = |x: &Array2<f64>| model.predict(&x.view()).unwrap();
            let var = |x: &Array2<f64>| model.predict_var(&x.view()).unwrap();
            assert_abs_diff_eq!(grads[[0, 2]], fd(&val), epsilon = 1e-5);
            assert_abs_diff_eq!(var_grads[[0, 2]], fd(&var), epsilon = 1e-5);
            // x1 and x2 excluded in the second point
            assert_eq!(grads.row(1).slice(ndarray::s![2..]).to_vec(), vec![0.; 4]);

            let (val_grads, var_grads2) = model.predict_valvar_gradients(&x.view()).unwrap();
            assert_abs_diff_eq!(val_grads, grads, epsilon = 1e-12);
            assert_abs_diff_eq!(var_grads2, var_grads, epsilon = 1e-12);
        }

        // finite away from the training points, including out of bounds, even
        // with fewer training points than embedding columns (default smooth
        // recombination of `GpMixtureParams::new()`)
        let model = HierarchicalGpMixture::params(&ds)
            .check()
            .unwrap()
            .train(&xt.slice(ndarray::s![..5, ..]), &yt.slice(ndarray::s![..5]))
            .unwrap();
        let x = Array2::from_shape_fn((40, 3), |(i, j)| match j {
            0 => 1.,
            1 => -2. + 0.15 * i as f64,
            _ => (i % 3) as f64,
        });
        let x = relaxed(&ds, &x);
        let (_, _, grads, var_grads) = model.predict_valvar_with_gradients(&x.view()).unwrap();
        assert!(grads.iter().chain(var_grads.iter()).all(|g| g.is_finite()));
    }

    #[test]
    fn test_folded_space() {
        let ds = design_space();
        let (xf, yt) = (xfolded(), f(&xfolded()));
        let rng = || Xoshiro256Plus::seed_from_u64(42);
        let gpmix = GpMixtureParams::new_with_rng(GpType::FullGp, rng());
        let folded = HierarchicalGpMixtureParams::new(&ds, &gpmix)
            .work_in_folded_space(true)
            .check()
            .unwrap()
            .train(&xf, &yt)
            .unwrap();
        let gpmix = GpMixtureParams::new_with_rng(GpType::FullGp, rng());
        let unfolded = HierarchicalGpMixtureParams::new(&ds, &gpmix)
            .check()
            .unwrap()
            .train(&relaxed(&ds, &xf), &yt)
            .unwrap();
        assert_eq!(folded.dims(), (3, 1));
        let x = array![[1., 0.3, 1.], [0., 0., 0.]];
        assert_abs_diff_eq!(
            folded.predict(&x.view()).unwrap(),
            unfolded.predict(&relaxed(&ds, &x).view()).unwrap(),
            epsilon = 1e-9
        );
        let grads = folded.predict_gradients(&x.view()).unwrap();
        assert_eq!(grads.dim(), (2, 3));
        assert!(grads[[0, 0]].is_nan() && grads[[0, 2]].is_nan());
        assert!(grads[[0, 1]].is_finite());
        assert!(folded.predict(&array![[2., 0.5, 0.]].view()).is_err());
    }

    #[test]
    fn test_update() {
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        let model = HierarchicalGpMixture::params(&ds)
            .check()
            .unwrap()
            .train(&xt, &yt)
            .unwrap();
        let xnew = relaxed(&ds, &array![[1., 0.85, 2.]]);
        let ynew = f(&array![[1., 0.85, 2.]]);
        let updated = model.update(&xnew, &ynew).unwrap();
        assert_eq!(updated.training_data.0.nrows(), 9);
        assert_abs_diff_eq!(updated.predict(&xnew.view()).unwrap(), ynew, epsilon = 1e-6);
    }

    #[test]
    fn test_save_load() {
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        let x = relaxed(&ds, &array![[1., 0.3, 1.], [0., 0., 0.]]);
        let test_dir = "target/tests";
        std::fs::create_dir_all(test_dir).ok();
        for (spec, tag) in [
            (CorrelationSpec::MATERN52, "_matern52"),
            (CorrelationSpec::SQUAREDEXPONENTIAL, ""),
        ] {
            let gpmix = GpMixtureParams::new().correlation_spec(spec);
            let model = HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .unwrap()
                .train(&xt, &yt)
                .unwrap();
            let expected = model.predict(&x.view()).unwrap();
            for (ext, format) in [("json", GpFileFormat::Json), ("bin", GpFileFormat::Binary)] {
                let path = format!("{test_dir}/hierarchical_moe{tag}.{ext}");
                model.save(&path, format).unwrap();
                let loaded = crate::load_models(&path).unwrap();
                // JSON doesn't round-trip floats exactly: compare the model type
                // and the predictions within a tolerance
                assert!(loaded[0].to_string().starts_with("HierarchicalMixture"));
                assert_abs_diff_eq!(
                    loaded[0].predict(&x.view()).unwrap(),
                    expected,
                    epsilon = 1e-8
                );
            }
        }
        let path = format!("{test_dir}/hierarchical_moe.json");
        let loaded = HierarchicalGpMixture::load(&path, GpFileFormat::Json).unwrap();
        assert_eq!(loaded.design_space().names(), ds.names());
        assert_eq!(loaded.design_space().condition(2), ds.condition(2));
    }

    #[test]
    fn test_unsupported_options() {
        let ds = design_space();
        // Every correlation model is supported, all of them together too
        for spec in [CorrelationSpec::MATERN52, CorrelationSpec::ALL] {
            let gpmix = GpMixtureParams::new().correlation_spec(spec);
            assert!(
                HierarchicalGpMixtureParams::new(&ds, &gpmix)
                    .check()
                    .is_ok()
            );
        }
        // PLS too
        let gpmix = GpMixtureParams::new().kpls_dim(Some(1));
        assert!(
            HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .is_ok()
        );
        let gpmix = GpMixtureParams::new().n_clusters(NbClusters::fixed(2));
        let err = HierarchicalGpMixtureParams::new(&ds, &gpmix)
            .check()
            .err()
            .unwrap();
        assert!(err.to_string().contains("clusters"), "{err}");
        let gpmix = GpMixtureParams::new_with_rng(
            GpType::SparseGp {
                sparse_method: crate::SparseMethod::Fitc,
                inducings: crate::Inducings::Randomized(4),
            },
            Xoshiro256Plus::seed_from_u64(0),
        );
        assert!(
            HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .is_err()
        );
        assert!(
            algebraic_kernel_unsupported_option(
                CorrelationSpec::SQUAREDEXPONENTIAL,
                &NbClusters::fixed(1),
                None,
                &GpType::FullGp
            )
            .is_none()
        );
    }

    #[test]
    fn test_mixint_builder_with_design_space() {
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        let mut builder = MixintGpMixtureParams::new_with_xtypes(ds.xtypes());
        builder.set_design_space(Some(ds.clone()));
        // initial thetas given per column of the relaxed space
        builder.set_theta_tunings(&[ThetaTuning::Full {
            init: Array1::from_elem(6, 0.1),
            bounds: array![(1e-6, 20.)],
        }]);
        let model = builder.train(xt.view(), yt.view()).unwrap();
        assert!(model.to_string().starts_with("Hierarchical"), "{model}");
        assert_eq!(model.experts()[0].theta().len(), 3);

        // any correlation model
        builder.set_correlation_spec(CorrelationSpec::MATERN52);
        let model = builder.train(xt.view(), yt.view()).unwrap();
        assert!(model.to_string().starts_with("Hierarchical"), "{model}");

        // PLS over the variables (initial thetas per PLS component)
        builder.set_theta_tunings(&[ThetaTuning::default()]);
        builder.set_kpls_dim(Some(1));
        let model = builder.train(xt.view(), yt.view()).unwrap();
        assert!(model.to_string().starts_with("Hierarchical"), "{model}");
        assert_eq!(model.experts()[0].theta().len(), 1);

        // fallback to imputation when the options don't allow the algebraic kernel
        builder.set_kpls_dim(None);
        builder.set_n_clusters(NbClusters::fixed(2));
        let model = builder.train(xt.view(), yt.view()).unwrap();
        assert!(model.to_string().starts_with("MixInt"), "{model}");
    }

    #[test]
    fn test_kpls() {
        // PLS over the variables: one theta per PLS component, each variable
        // keeping its Euclidean distance
        let ds = design_space();
        let xt = relaxed(&ds, &xfolded());
        let yt = f(&xfolded());
        for spec in [
            CorrelationSpec::SQUAREDEXPONENTIAL,
            CorrelationSpec::MATERN52,
        ] {
            let gpmix = GpMixtureParams::new()
                .correlation_spec(spec)
                .kpls_dim(Some(2));
            let model = HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .unwrap()
                .train(&xt, &yt)
                .unwrap();
            assert_eq!(model.experts()[0].theta().len(), 2);
            assert_abs_diff_eq!(model.predict(&xt.view()).unwrap(), yt, epsilon = 1e-6);
            // values of excluded variables don't matter
            let x = relaxed(&ds, &array![[0., 0.3, 1.], [0., 1.8, 2.]]);
            let pred = model.predict(&x.view()).unwrap();
            assert_abs_diff_eq!(pred[0], pred[1], epsilon = 1e-12);
            // gradients
            let x = relaxed(&ds, &array![[1., 0.55, 1.], [0., 0.5, 0.]]);
            let grads = model.predict_gradients(&x.view()).unwrap();
            let h = 1e-6;
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[[0, 2]] += h;
            xm[[0, 2]] -= h;
            let fd = (model.predict(&xp.view()).unwrap()[0]
                - model.predict(&xm.view()).unwrap()[0])
                / (2. * h);
            assert_abs_diff_eq!(grads[[0, 2]], fd, epsilon = 1e-5);
            assert_eq!(grads.row(1).slice(ndarray::s![2..]).to_vec(), vec![0.; 4]);
        }

        // as many PLS components as variables or more: no reduction
        for kpls_dim in [3, 10] {
            let gpmix = GpMixtureParams::new().kpls_dim(Some(kpls_dim));
            let model = HierarchicalGpMixtureParams::new(&ds, &gpmix)
                .check()
                .unwrap()
                .train(&xt, &yt)
                .unwrap();
            assert_eq!(model.experts()[0].theta().len(), 3);
        }
    }

    #[test]
    fn test_mixint_builder_without_decreed_variables() {
        // value constraints only: every variable is always included
        let mut ds = DesignSpace::new(&[XType::Enum(3), XType::Int(0, 2), XType::Float(0., 1.)]);
        ds.forbid(0, &[2.], 1, &[2.]).unwrap();
        let xf = array![
            [0., 0., 0.1],
            [1., 1., 0.5],
            [2., 0., 0.9],
            [0., 2., 0.3],
            [1., 2., 0.7],
            [2., 1., 0.2]
        ];
        let (xf, _) = ds.correct_get_included(&xf).unwrap();
        let xt = relaxed(&ds, &xf);
        let yt = xf.column(0).to_owned() + xf.column(1) + xf.column(2);
        let mut builder = MixintGpMixtureParams::new_with_xtypes(ds.xtypes());
        builder.set_design_space(Some(ds));
        let model = builder.train(xt.view(), yt.view()).unwrap();
        assert!(model.to_string().starts_with("MixInt"), "{model}");
        // one theta per enum level, as without design space
        assert_eq!(model.experts()[0].theta().len(), 5);
    }

    #[test]
    fn test_per_variable_theta_tuning() {
        let emb = Embedding::new(&design_space()); // 6 relaxed columns, 3 variables
        let tuning = ThetaTuning::Partial {
            init: array![1., 2., 3., 4., 5., 6.],
            bounds: array![(0., 1.)],
            active: vec![0, 1, 2, 4],
        };
        assert_eq!(
            per_variable(&tuning, &emb),
            ThetaTuning::Partial {
                init: array![1., 3., 4.],
                bounds: array![(0., 1.)],
                active: vec![0, 1, 2],
            }
        );
        let tuning = ThetaTuning::Fixed(array![0.5, 1., 2.]);
        assert_eq!(per_variable(&tuning, &emb), tuning);
    }
}
