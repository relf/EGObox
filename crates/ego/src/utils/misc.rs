use egobox_moe::{
    DesignSpace, MixtureGpSurrogate, XType, discrete, to_continuous_space, to_discrete_space,
};
use libm::erfc;
use linfa::Float;
use ndarray::{Array1, Array2, ArrayBase, ArrayView2, Axis, Data, Ix1, Ix2, Zip};
use ndarray_stats::{DeviationExt, QuantileExt};
use rayon::prelude::*;
const SQRT_2PI: f64 = 2.5066282746310007;

/// Points of the internal continuous (unfolded) space projected on valid
/// values, in that same space: discrete values of `xtypes` cast and, with a
/// `design_space` (whose types are `xtypes`), excluded variables at their
/// default value and value constraints satisfied. Unchanged for continuous
/// problems.
pub(crate) fn projected(
    xtypes: &[XType],
    design_space: Option<&DesignSpace>,
    x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
) -> Array2<f64> {
    match design_space {
        Some(ds) => {
            ds.correct_get_included_unfolded(x)
                .expect("points of the internal space are corrected")
                .0
        }
        None if discrete(xtypes) => to_continuous_space(xtypes, &to_discrete_space(xtypes, x)),
        None => x.to_owned(),
    }
}

/// Points of the internal continuous (unfolded) space as the objective and
/// constraint functions expect them: projected (see [`projected`]), then
/// folded, with one column per variable
pub(crate) fn to_user_space(
    xtypes: &[XType],
    design_space: Option<&DesignSpace>,
    x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
) -> Array2<f64> {
    match design_space {
        Some(_) => to_discrete_space(xtypes, &projected(xtypes, design_space, x)),
        None if discrete(xtypes) => to_discrete_space(xtypes, x),
        None => x.to_owned(),
    }
}

/// Computes scaling factors used to scale constraint functions values.
pub fn compute_cstr_scales(
    x: &ArrayView2<f64>,
    cstr_models: &[Box<dyn MixtureGpSurrogate>],
) -> Array1<f64> {
    let scales: Vec<f64> = cstr_models
        .par_iter()
        .map(|cstr_model| {
            let preds: Array1<f64> = cstr_model
                .predict(x)
                .unwrap()
                .into_iter()
                .filter(|v| !v.is_infinite()) // filter out infinite values
                .map(|v| v.abs())
                .collect();
            *preds.max().unwrap_or(&1.0)
        })
        .collect();
    Array1::from_shape_vec(cstr_models.len(), scales).unwrap()
}

/// Index of the first minimum value of the `(index, value)` pairs, `None` when there is none
pub(crate) fn first_argmin(pairs: impl IntoIterator<Item = (usize, f64)>) -> Option<usize> {
    pairs
        .into_iter()
        .fold(None, |best: Option<(usize, f64)>, (i, v)| match best {
            Some((_, bv)) if bv <= v => best,
            _ => Some((i, v)),
        })
        .map(|(i, _)| i)
}

/// Point `x` as a one-row matrix, as expected by surrogate predictions
pub(crate) fn as_row(x: &[f64]) -> ArrayView2<'_, f64> {
    ArrayView2::from_shape((1, x.len()), x).unwrap()
}

/// Cumulative distribution function of Standard Normal at x
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Probability density function of Standard Normal at x
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / SQRT_2PI
}

// DOE handling functions
///////////////////////////////////////////////////////////////////////////////

const MIN_DISTANCE: f64 = 1e-10;

/// Check if new point is not too close to previous ones `x_data`
pub fn is_update_ok<F: Float>(
    x_data: &ArrayBase<impl Data<Elem = F>, Ix2>,
    x_new: &ArrayBase<impl Data<Elem = F>, Ix1>,
) -> bool {
    for row in x_data.rows() {
        if row.l1_dist(x_new).unwrap() < F::cast(MIN_DISTANCE) {
            log::info!("Point {} too close to existing data point {}", x_new, row);
            return false;
        }
    }
    true
}

/// Returns the ind of usable points in `x_new` not too close to `x_data` points
/// nor to a previous usable point of `x_new`
pub fn usable_data(
    x_data: &Array2<f64>,
    x_new: &ArrayBase<impl Data<Elem = f64>, Ix2>,
) -> Vec<usize> {
    let mut appended: Vec<usize> = vec![];
    Zip::indexed(x_new.rows()).for_each(|idx, x| {
        if is_update_ok(x_data, &x) && is_update_ok(&x_new.select(Axis(0), &appended), &x) {
            appended.push(idx);
        }
    });
    appended
}

/// Returns the indices of the rows of `x_data` located at failed points (`x_fail`).
/// Only meaningful with the failsafe imputation strategy, where failed points are stored in the
/// data with imputed output values (see `ValidEgorConfig::imputed_rows`).
pub(crate) fn failed_rows(
    x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    x_fail: Option<&Array2<f64>>,
) -> Vec<usize> {
    match x_fail {
        Some(x_fail) if x_fail.nrows() > 0 => (0..x_data.nrows())
            .filter(|&i| {
                x_fail
                    .rows()
                    .into_iter()
                    .any(|xf| xf.l1_dist(&x_data.row(i)).unwrap() < MIN_DISTANCE)
            })
            .collect(),
        _ => vec![],
    }
}

/// Returns the indices of valid (not containing NaN) and invalid rows in `ydata`
pub fn filter_nans(ydata: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> (Vec<usize>, Vec<usize>) {
    let mut valid_idxs = vec![];
    let mut invalid_idxs = vec![];
    for (i, yrow) in ydata.rows().into_iter().enumerate() {
        if yrow.iter().all(|v| !v.is_nan()) {
            valid_idxs.push(i);
        } else {
            invalid_idxs.push(i);
        }
    }
    (valid_idxs, invalid_idxs)
}

/// Append `x_new` (resp. `y_new`, `c_new`) to `x_data` (resp. y_data, resp. c_data)
/// if `y_new` and `c_new` do not contain NaN values.
/// When `y_penalized` is given, failed points are appended with their penalized values
/// *before* the valid points, hence the valid added points are the last ones.
/// Returns the number of added points, the number of valid added points
/// and the failed points (if any)
pub fn update_data(
    x_data: &mut Array2<f64>,
    y_data: &mut Array2<f64>,
    c_data: &mut Array2<f64>,
    x_new: &Array2<f64>,
    y_new: &Array2<f64>,
    c_new: &Array2<f64>,
    y_penalized: Option<&Array2<f64>>,
) -> (usize, usize, Option<Array2<f64>>) {
    let (valid_idx, invalid_idx) = filter_nans(y_new);

    let mut add_count = 0;
    let x_fail_points = if !invalid_idx.is_empty() {
        if let Some(y_pen) = y_penalized {
            // Use penalized values for failed points
            invalid_idx.iter().for_each(|&i| {
                add_count += 1;
                x_data.push_row(x_new.row(i)).unwrap();
                y_data.push_row(y_pen.row(i)).unwrap();
                c_data.push_row(c_new.row(i)).unwrap();
            });
        }
        Some(x_new.select(Axis(0), &invalid_idx).to_owned())
    } else {
        None
    };

    let x_eval_valid = x_new.select(Axis(0), &valid_idx);
    let y_eval_valid = y_new.select(Axis(0), &valid_idx);
    let c_eval_valid = c_new.select(Axis(0), &valid_idx);
    Zip::from(x_eval_valid.rows()).for_each(|x_row| {
        x_data.push_row(x_row.view()).unwrap();
    });
    Zip::from(y_eval_valid.rows()).for_each(|y_row| {
        y_data.push_row(y_row.view()).unwrap();
    });
    Zip::from(c_eval_valid.rows()).for_each(|c_row| {
        c_data.push_row(c_row.view()).unwrap();
    });

    add_count += valid_idx.len();

    (add_count, valid_idx.len(), x_fail_points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_first_argmin() {
        assert_eq!(first_argmin([(3, 2.), (5, 1.), (7, 1.), (9, 4.)]), Some(5));
        assert_eq!(first_argmin([(3, 2.)]), Some(3));
        assert_eq!(first_argmin(std::iter::empty()), None);
    }

    #[test]
    fn test_is_update_ok() {
        let data = array![[0., 1.], [2., 3.]];
        assert!(is_update_ok(&data, &array![3., 4.]));
        assert!(!is_update_ok(&data, &array![1e-15, 1.]));
    }

    #[test]
    fn test_usable_data() {
        let xdata = array![[0., 1.], [2., 3.]];
        assert_eq!(usable_data(&xdata, &array![[3., 4.], [1e-15, 1.]],), &[0]);
        // a point repeated in the batch is used once
        assert_eq!(
            usable_data(&xdata, &array![[3., 4.], [5., 6.], [3., 4.]]),
            &[0, 1]
        );
    }

    #[test]
    fn test_failed_rows() {
        let xdata = array![[0., 1.], [2., 3.], [4., 5.]];
        assert!(failed_rows(&xdata, None).is_empty());
        assert_eq!(
            failed_rows(&xdata, Some(&array![[4., 5.], [7., 7.]])),
            vec![2]
        );
    }

    #[test]
    fn test_update_data() {
        let mut xdata = array![[0., 1.], [2., 3.]];
        let mut ydata = array![[3.], [4.]];
        let mut cdata = array![[5.], [6.]];
        assert_eq!(
            update_data(
                &mut xdata,
                &mut ydata,
                &mut cdata,
                &array![[3., 4.], [1e-15, 1.]],
                &array![[6.], [f64::NAN]],
                &array![[8.], [9.]],
                None
            ),
            (1, 1, Some(array![[1e-15, 1.]]))
        );
        assert_eq!(&array![[0., 1.], [2., 3.], [3., 4.]], xdata);
        assert_eq!(&array![[3.], [4.], [6.]], ydata);
        assert_eq!(&array![[5.], [6.], [8.]], cdata);
    }

    #[test]
    fn test_update_data_with_penalized_values() {
        let mut xdata = array![[0., 1.], [2., 3.]];
        let mut ydata = array![[3.], [4.]];
        let mut cdata = array![[5.], [6.]];
        assert_eq!(
            update_data(
                &mut xdata,
                &mut ydata,
                &mut cdata,
                &array![[3., 4.], [1e-15, 1.]],
                &array![[6.], [f64::NAN]],
                &array![[8.], [9.]],
                Some(&array![[7.], [4.]])
            ),
            (2, 1, Some(array![[1e-15, 1.]]))
        );
        // failed point is appended first with its penalized value
        assert_eq!(&array![[0., 1.], [2., 3.], [1e-15, 1.], [3., 4.]], xdata);
        assert_eq!(&array![[3.], [4.], [4.], [6.]], ydata);
        assert_eq!(&array![[5.], [6.], [9.], [8.]], cdata);
    }
}
