//! Test functions and helpers shared by the unit tests of the crate.

use ndarray::{Array1, Array2, ArrayBase, ArrayView1, ArrayView2, Axis, Data, Ix1, Zip, array};
use std::path::PathBuf;

/// xsinx: one global minimum y = -15.125 at x = 18.935 within [0, 25]
pub(crate) fn xsinx(x: &ArrayView2<f64>) -> Array2<f64> {
    (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
}

/// xsinx defined on integer values only (panics otherwise)
pub(crate) fn mixsinx(x: &ArrayView2<f64>) -> Array2<f64> {
    use linfa_linalg::norm::Norm;
    if (x.mapv(|v| v.round()).norm_l2() - x.norm_l2()).abs() < 1e-6 {
        xsinx(x)
    } else {
        panic!("Error: mixsinx works only on integer, got {x:?}")
    }
}

/// Sphere function: sum of squares
pub(crate) fn sphere(x: &ArrayView2<f64>) -> Array2<f64> {
    (x * x).sum_axis(Axis(1)).insert_axis(Axis(1))
}

/// G24 objective: one global optimum y_opt = -5.5080 at x_opt = (2.3295, 3.1785)
/// within [0, 3] x [0, 4], subject to [`g24_c1`] <= 0 and [`g24_c2`] <= 0
pub(crate) fn g24(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
    -x[0] - x[1]
}

/// First G24 constraint (<= 0)
pub(crate) fn g24_c1(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
    -2.0 * x[0].powf(4.0) + 8.0 * x[0].powf(3.0) - 8.0 * x[0].powf(2.0) + x[1] - 2.0
}

/// Gradient of [`g24_c1`]
pub(crate) fn grad_g24_c1(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> Array1<f64> {
    array![
        -8.0 * x[0].powf(3.0) + 24.0 * x[0].powf(2.0) - 16.0 * x[0],
        1.0
    ]
}

/// Second G24 constraint (<= 0)
pub(crate) fn g24_c2(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
    -4.0 * x[0].powf(4.0) + 32.0 * x[0].powf(3.0) - 88.0 * x[0].powf(2.0) + 96.0 * x[0] + x[1]
        - 36.0
}

/// Gradient of [`g24_c2`]
pub(crate) fn grad_g24_c2(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> Array1<f64> {
    array![
        -16.0 * x[0].powf(3.0) + 96.0 * x[0].powf(2.0) - 176.0 * x[0] + 96.0,
        1.0
    ]
}

/// G24 domain
pub(crate) fn g24_xlimits() -> Array2<f64> {
    array![[0., 3.], [0., 4.]]
}

/// G24 optimum
pub(crate) fn g24_x_opt() -> Array1<f64> {
    array![2.3295, 3.1785]
}

/// G24 objective and constraints (<= 0)
pub(crate) fn f_g24(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 3));
    Zip::from(y.rows_mut())
        .and(x.rows())
        .for_each(|mut yi, xi| {
            yi.assign(&array![g24(&xi), g24_c1(&xi), g24_c2(&xi)]);
        });
    y
}

/// G24 objective and constraints as >= 0 constraints
pub(crate) fn f_g24_geq(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 3));
    Zip::from(y.rows_mut())
        .and(x.rows())
        .for_each(|mut yi, xi| {
            yi.assign(&array![g24(&xi), -g24_c1(&xi), -g24_c2(&xi)]);
        });
    y
}

/// G24 objective only (constraints given as function constraints)
pub(crate) fn f_g24_bare(x: &ArrayView2<f64>) -> Array2<f64> {
    let mut y = Array2::zeros((x.nrows(), 1));
    Zip::from(y.rows_mut())
        .and(x.rows())
        .for_each(|mut yi, xi| {
            yi.assign(&array![g24(&xi)]);
        });
    y
}

/// Branin function rescaled on [0, 1]^2 (Forrester et al.)
fn branin_forrester(x: ArrayView1<f64>) -> f64 {
    let x1 = x[0] * 15.0 - 5.0;
    let x2 = x[1] * 15.0;
    (x2 - (5.1 / (4.0 * std::f64::consts::PI * std::f64::consts::PI)) * x1 * x1
        + (5.0 / std::f64::consts::PI) * x1
        - 6.0)
        .powi(2)
        + 10.0 * (1.0 - 1.0 / (8.0 * std::f64::consts::PI)) * (x1).cos()
        + 10.0
}

/// Branin on [0, 1]^2 failing (NaN) where x0 * x1 < 0.2
pub(crate) fn branin_with_nans(x: &ArrayView2<f64>) -> Array2<f64> {
    x.map_axis(Axis(1), |xi| {
        if xi[0] * xi[1] >= 0.2 {
            branin_forrester(xi.view())
        } else {
            f64::NAN
        }
    })
    .into_shape_with_order((x.nrows(), 1))
    .unwrap()
}

/// Output directory of a test, created empty and removed when dropped
pub(crate) struct TestDir(PathBuf);

impl TestDir {
    /// Directory `name` (unique among the tests) in the temporary directory,
    /// distinct for each test process
    pub(crate) fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("egobox-ego-tests-{}/{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("test directory creation");
        TestDir(path)
    }

    /// Path of the directory, as given to `EgorConfig::outdir`
    pub(crate) fn path(&self) -> &str {
        self.0.to_str().expect("UTF-8 temporary directory")
    }

    /// Path of the file `name` within the directory
    pub(crate) fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
