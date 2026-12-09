use crate::SamplingMethod;
use crate::sobol_direction_numbers::DIRECTION_NUMBERS;
pub use crate::sobol_direction_numbers::SOBOL_MAX_DIM;
use linfa::Float;
use ndarray::{Array2, ArrayBase, Axis, Data, Ix2};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use std::sync::{Arc, RwLock};

#[cfg(feature = "serializable")]
use serde::{Deserialize, Serialize};

/// Number of bits of the generated integers: points are multiples of `2^-32`
const BITS: usize = 32;

type RngRef<R> = Arc<RwLock<R>>;

/// The Sobol' design is the start of a Sobol' low-discrepancy sequence, scrambled by default.
///
/// The `ns` first points of the sequence are drawn in Gray code order with the direction
/// numbers of Joe and Kuo (2008), which give good two-dimensional projections, for up to
/// [`SOBOL_MAX_DIM`] dimensions.
///
/// The sequence is balanced when `ns` is a power of 2: each component then takes exactly
/// one value within each interval `[k/ns, (k+1)/ns)` of its normalized range. With other
/// values of `ns`, this property is lost and a [Latin hypercube](crate::Lhs) is the better choice
/// for a small design.
///
/// Scrambling, a linear matrix scramble followed by a random digital shift
/// (Matoušek, 1998), is drawn from the random generator at each [`SamplingMethod::sample`] call:
/// it keeps the balance of the sequence, moves its first point away from the lower bounds and
/// makes the design reproducible given the generator seed. Without scrambling, the design is
/// the raw sequence, whose first point is the lower bounds.
///
/// References:
/// * I. M. Sobol', "On the distribution of points in a cube and the approximate evaluation of
///   integrals", USSR Comput. Math. Math. Phys. 7(4), 86-112, 1967.
/// * S. Joe and F. Y. Kuo, "Constructing Sobol sequences with better two-dimensional
///   projections", SIAM J. Sci. Comput. 30(5), 2635-2654, 2008. The direction numbers are
///   distributed under the licence reproduced in the README of this crate.
/// * J. Matoušek, "On the L2-discrepancy for anchored boxes", J. Complexity 14(4), 527-556, 1998.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serializable", derive(Serialize, Deserialize))]
pub struct Sobol<F: Float, R: Rng> {
    /// Sampling space definition as a (nx, 2) matrix
    /// The ith row is the [lower_bound, upper_bound] of xi, the ith component of x
    xlimits: Array2<F>,
    /// Whether the sequence is scrambled
    scrambled: bool,
    /// Random generator of the scrambling, used for reproducibility
    rng: RngRef<R>,
}

impl<F: Float> Sobol<F, Xoshiro256Plus> {
    /// Constructor given a design space given a (nx, 2) matrix \[\[lower bound, upper bound\], ...\]
    ///
    /// ```
    /// use egobox_doe::Sobol;
    /// use ndarray::arr2;
    ///
    /// let doe = Sobol::new(&arr2(&[[0.0, 1.0], [5.0, 10.0]]));
    /// ```
    ///
    /// **Panics** if xlimits number of columns is different from 2, or if its number of rows
    /// is greater than [`SOBOL_MAX_DIM`].
    pub fn new(xlimits: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Self {
        Self::new_with_rng(xlimits, Xoshiro256Plus::from_entropy())
    }
}

impl<F: Float, R: Rng> Sobol<F, R> {
    /// Constructor given a design space given a (nx, 2) matrix \[\[lower bound, upper bound\], ...\]
    /// and a random generator for reproducibility
    ///
    /// **Panics** if xlimits number of columns is different from 2, or if its number of rows
    /// is greater than [`SOBOL_MAX_DIM`].
    pub fn new_with_rng(xlimits: &ArrayBase<impl Data<Elem = F>, Ix2>, rng: R) -> Self {
        if xlimits.ncols() != 2 {
            panic!("xlimits must have 2 columns (lower, upper)");
        }
        if xlimits.nrows() > SOBOL_MAX_DIM {
            panic!(
                "Sobol sampling is limited to {SOBOL_MAX_DIM} dimensions, got {}",
                xlimits.nrows()
            );
        }
        Sobol {
            xlimits: xlimits.to_owned(),
            scrambled: true,
            rng: Arc::new(RwLock::new(rng)),
        }
    }

    /// Sets whether the sequence is scrambled (default true)
    pub fn scrambled(mut self, scrambled: bool) -> Self {
        self.scrambled = scrambled;
        self
    }

    /// Set random generator
    pub fn with_rng<R2: Rng>(self, rng: R2) -> Sobol<F, R2> {
        Sobol {
            xlimits: self.xlimits,
            scrambled: self.scrambled,
            rng: Arc::new(RwLock::new(rng)),
        }
    }
}

impl<F: Float, R: Rng> SamplingMethod<F> for Sobol<F, R> {
    fn sampling_space(&self) -> &Array2<F> {
        &self.xlimits
    }

    /// **Panics** if `ns` is greater than `2^32`.
    fn normalized_sample(&self, ns: usize) -> Array2<F> {
        assert!(
            ns as u64 <= 1 << BITS,
            "Sobol sampling is limited to 2^{BITS} points, got {ns}"
        );
        let nx = self.xlimits.nrows();
        let mut doe = Array2::zeros((ns, nx));
        let mut rng = self.rng.write().unwrap();
        for (dim, mut col) in doe.axis_iter_mut(Axis(1)).enumerate() {
            let mut v = direction_numbers(dim);
            let mut x = 0;
            if self.scrambled {
                linear_matrix_scramble(&mut v, &mut *rng);
                x = rng.r#gen::<u32>();
            }
            // points within [0, 1), at the centre of their 2^-32 interval when scrambled
            let offset = if self.scrambled { 0.5 } else { 0. };
            for (i, xi) in col.iter_mut().enumerate() {
                *xi = F::cast((f64::from(x) + offset) / (1u64 << BITS) as f64);
                if i + 1 < ns {
                    // Gray code order: the next point flips the bit of the rightmost zero of i
                    x ^= v[(i as u64).trailing_ones() as usize];
                }
            }
        }
        doe
    }
}

/// Direction numbers `v_k = m_k / 2^(k+1)` of dimension `dim` (from 0) as integers
/// over [`BITS`] bits, following Joe and Kuo (2008)
fn direction_numbers(dim: usize) -> [u32; BITS] {
    let mut v = [0; BITS];
    if dim == 0 {
        // van der Corput sequence: all m_k = 1
        for (k, vk) in v.iter_mut().enumerate() {
            *vk = 1 << (BITS - 1 - k);
        }
        return v;
    }
    let (s, a, m) = DIRECTION_NUMBERS[dim - 1];
    let s = s as usize;
    for k in 0..s {
        v[k] = m[k] << (BITS - 1 - k);
    }
    for k in s..BITS {
        let mut vk = v[k - s] ^ (v[k - s] >> s);
        for i in 1..s {
            if (a >> (s - 1 - i)) & 1 == 1 {
                vk ^= v[k - i];
            }
        }
        v[k] = vk;
    }
    v
}

/// Left multiplies the direction numbers, as bit vectors from the most significant bit,
/// by a random lower triangular binary matrix with unit diagonal: the leading bit of each
/// direction number is kept, hence the balance of the sequence
fn linear_matrix_scramble<R: Rng>(v: &mut [u32; BITS], rng: &mut R) {
    // row p: random bits in columns 0..p, 1 on the diagonal, as a mask from the most significant bit
    let rows: [u32; BITS] = std::array::from_fn(|p| {
        let diagonal = 1 << (BITS - 1 - p);
        (rng.r#gen::<u32>() & (u32::MAX << (BITS - 1 - p))) | diagonal
    });
    for vk in v.iter_mut() {
        *vk = rows.iter().enumerate().fold(0, |scrambled, (p, row)| {
            scrambled | ((row & *vk).count_ones() & 1) << (BITS - 1 - p)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{Array1, arr2, array};

    fn unit_cube(nx: usize) -> Array2<f64> {
        let mut xlimits = Array2::zeros((nx, 2));
        xlimits.column_mut(1).fill(1.);
        xlimits
    }

    /// Each component takes exactly one value within each interval [k/ns, (k+1)/ns)
    fn assert_balanced(doe: &Array2<f64>) {
        let ns = doe.nrows();
        for col in doe.columns() {
            let mut counts = vec![0; ns];
            col.iter()
                .for_each(|&x| counts[(x * ns as f64) as usize] += 1);
            assert!(counts.iter().all(|&c| c == 1), "unbalanced column {col}");
        }
    }

    #[test]
    fn test_sobol_raw() {
        // reference: scipy.stats.qmc.Sobol(d=3, scramble=False).random(8)
        let expected = array![
            [0., 0., 0.],
            [0.5, 0.5, 0.5],
            [0.75, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.375, 0.375, 0.625],
            [0.875, 0.875, 0.125],
            [0.625, 0.125, 0.875],
            [0.125, 0.625, 0.375],
        ];
        let actual = Sobol::new(&unit_cube(3)).scrambled(false).sample(8);
        assert_abs_diff_eq!(expected, actual, epsilon = 1e-12);
    }

    #[test]
    fn test_sobol_raw_bounds() {
        let xlimits = arr2(&[[5., 10.], [0., 1.]]);
        let doe = Sobol::new(&xlimits).scrambled(false).sample(4);
        assert_abs_diff_eq!(
            doe,
            array![[5., 0.], [7.5, 0.5], [8.75, 0.25], [6.25, 0.75]],
            epsilon = 1e-12
        );
    }

    #[test]
    fn test_sobol_balanced() {
        for nx in [1, 2, 10, 100, SOBOL_MAX_DIM] {
            let raw = Sobol::new(&unit_cube(nx)).scrambled(false).sample(256);
            assert_balanced(&raw);
            let scrambled = Sobol::new(&unit_cube(nx))
                .with_rng(Xoshiro256Plus::seed_from_u64(42))
                .sample(256);
            assert_balanced(&scrambled);
        }
    }

    #[test]
    fn test_sobol_scrambled_in_bounds() {
        let xlimits = arr2(&[[5., 10.], [0., 1.], [-3., -2.]]);
        let doe = Sobol::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(100);
        for (col, bounds) in doe.columns().into_iter().zip(xlimits.rows()) {
            assert!(col.iter().all(|&x| bounds[0] < x && x < bounds[1]));
        }
        // the first point is not the lower bounds anymore
        assert!(
            doe.row(0)
                .iter()
                .zip(xlimits.column(0))
                .all(|(x, lb)| x != lb)
        );
    }

    #[test]
    fn test_sobol_reproducible() {
        let sobol = |seed| {
            Sobol::new(&unit_cube(5))
                .with_rng(Xoshiro256Plus::seed_from_u64(seed))
                .sample(16)
        };
        assert_eq!(sobol(42), sobol(42));
        assert_ne!(sobol(42), sobol(43));
        // successive calls draw new scramblings
        let sobol = Sobol::new(&unit_cube(5)).with_rng(Xoshiro256Plus::seed_from_u64(42));
        assert_ne!(sobol.sample(16), sobol.sample(16));
    }

    #[test]
    fn test_sobol_raw_ignores_rng() {
        let sobol = |seed| {
            Sobol::new(&unit_cube(5))
                .scrambled(false)
                .with_rng(Xoshiro256Plus::seed_from_u64(seed))
                .sample(16)
        };
        assert_eq!(sobol(42), sobol(43));
    }

    /// Rank over GF(2) of the given bit vectors
    fn rank(vectors: &[u32]) -> usize {
        // basis indexed by the most significant bit of its vectors
        let mut basis = [0u32; BITS];
        let mut rank = 0;
        for &v in vectors {
            let mut v = v;
            while v != 0 {
                let msb = v.leading_zeros() as usize;
                if basis[msb] == 0 {
                    basis[msb] = v;
                    rank += 1;
                    break;
                }
                v ^= basis[msb];
            }
        }
        rank
    }

    #[test]
    fn test_linear_matrix_scramble_keeps_balance() {
        // 2^m first points are balanced when the m first direction numbers truncated
        // to their m most significant bits are linearly independent
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        for dim in [0, 1, 2, 500, SOBOL_MAX_DIM - 1] {
            let raw = direction_numbers(dim);
            let mut scrambled = raw;
            linear_matrix_scramble(&mut scrambled, &mut rng);
            assert_ne!(raw, scrambled);
            for v in [raw, scrambled] {
                for m in 1..=BITS {
                    let truncated: Vec<u32> = v[..m]
                        .iter()
                        .map(|vk| vk & (u32::MAX << (BITS - m)))
                        .collect();
                    assert_eq!(rank(&truncated), m, "dim {dim}, m {m}");
                }
            }
        }
    }

    #[test]
    fn test_sobol_mean() {
        // the balanced sequence estimates the mean of each component very accurately
        let doe = Sobol::new(&unit_cube(20))
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(1024);
        let mean = doe.mean_axis(Axis(0)).unwrap();
        assert_abs_diff_eq!(mean, Array1::from_elem(20, 0.5), epsilon = 1e-3);
    }

    #[test]
    #[should_panic(expected = "limited to 1111 dimensions")]
    fn test_sobol_too_many_dimensions() {
        Sobol::new(&unit_cube(SOBOL_MAX_DIM + 1));
    }
}
