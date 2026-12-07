//! Test functions shared by the integration tests.
//!
//! The snapshot fixtures are recorded with these exact definitions: changing them,
//! even in a way equivalent in exact arithmetic, may change the recorded points.

use ndarray::{Array2, ArrayView1, ArrayView2, Axis, Zip, array};

/// xsinx: one global minimum y = -15.125 at x = 18.935 within [0, 25]
pub fn xsinx(x: &ArrayView2<f64>) -> Array2<f64> {
    (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
}

/// G24 objective: one global optimum y_opt = -5.5080 at x_opt = (2.3295, 3.1785)
/// within [0, 3] x [0, 4], subject to [`g24_c1`] <= 0 and [`g24_c2`] <= 0
pub fn g24(x: &ArrayView1<f64>) -> f64 {
    -x[0] - x[1]
}

/// First G24 constraint (<= 0)
pub fn g24_c1(x: &ArrayView1<f64>) -> f64 {
    -2.0 * x[0].powf(4.0) + 8.0 * x[0].powf(3.0) - 8.0 * x[0].powf(2.0) + x[1] - 2.0
}

/// Second G24 constraint (<= 0)
pub fn g24_c2(x: &ArrayView1<f64>) -> f64 {
    -4.0 * x[0].powf(4.0) + 32.0 * x[0].powf(3.0) - 88.0 * x[0].powf(2.0) + 96.0 * x[0] + x[1]
        - 36.0
}

/// G24 objective and constraints (<= 0)
pub fn f_g24(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 3));
    Zip::from(y.rows_mut())
        .and(x.rows())
        .for_each(|mut yi, xi| yi.assign(&array![g24(&xi), g24_c1(&xi), g24_c2(&xi)]));
    y
}

/// G24 objective only (constraints given as function constraints)
pub fn f_g24_bare(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 1));
    Zip::from(y.rows_mut())
        .and(x.rows())
        .for_each(|mut yi, xi| yi.assign(&array![g24(&xi)]));
    y
}

/// Sphere function: sum of squares
pub fn sphere(x: &ArrayView2<f64>) -> Array2<f64> {
    (x * x).sum_axis(Axis(1)).insert_axis(Axis(1))
}

/// xsinx, used with an integer variable
pub fn mixsinx(x: &ArrayView2<f64>) -> Array2<f64> {
    (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
}

/// Branin-like function failing (NaN) in the lower left corner
pub fn branin_with_nans(x: &ArrayView2<f64>) -> Array2<f64> {
    x.map_axis(Axis(1), |xi| {
        if xi[0] * xi[1] >= 0.2 {
            let (x0, x1) = (15. * xi[0] - 5., 15. * xi[1]);
            let a = x1 - 5.1 / (4. * std::f64::consts::PI.powi(2)) * x0 * x0
                + 5. / std::f64::consts::PI * x0
                - 6.;
            a * a + 10. * (1. - 1. / (8. * std::f64::consts::PI)) * x0.cos() + 10.
        } else {
            f64::NAN
        }
    })
    .insert_axis(Axis(1))
}
