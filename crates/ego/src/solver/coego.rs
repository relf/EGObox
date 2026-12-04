use egobox_gp::ThetaTuning;
use ndarray::{Array, Array1, Axis, RemoveAxis};

/// Set active components to xcoop using xopt values
/// active may be longer than values
pub(crate) fn set_active_x(xcoop: &mut [f64], active: &[usize], values: &[f64]) {
    std::iter::zip(&active[..values.len()], values).for_each(|(&i, &xi)| xcoop[i] = xi)
}

/// Point made of the `values` of the `active` components, the other ones being taken from
/// `xcoop` (the cooperative point)
pub(crate) fn coop_point(xcoop: &[f64], active: &[usize], values: &[f64]) -> Vec<f64> {
    let mut x = xcoop.to_vec();
    set_active_x(&mut x, active, values);
    x
}

/// Components of `grad`, a gradient wrt all x components, for the active components
/// in the order of `active`, which is the order of the optimized variables.
/// active may contain out of range indices meaning it should be ignored
pub(crate) fn get_active_grad(grad: &[f64], active: &[usize]) -> Vec<f64> {
    active
        .iter()
        .filter(|&&i| i < grad.len())
        .map(|&i| grad[i])
        .collect()
}

/// Remove out of range indices from an activity row: the last row of the activity
/// matrix may be incomplete as n_coop might not divide nx, in which case it is padded
/// with nx, an index meaning to discard the information while keeping rows of the same length.
pub(crate) fn strip(active: &[usize], dim: usize) -> Vec<usize> {
    active.iter().filter(|&&i| i < dim).cloned().collect()
}

/// Theta tunings optimizing only the `active` components (an activity row, see [`strip`])
pub(crate) fn partial_tunings(active: &[usize], theta_tunings: &mut [ThetaTuning<f64>]) {
    theta_tunings.iter_mut().for_each(|theta| {
        *theta = match theta {
            ThetaTuning::Fixed(init) => ThetaTuning::Partial {
                init: init.clone(),
                bounds: Array1::from_vec(vec![ThetaTuning::<f64>::DEFAULT_BOUNDS; init.len()]),
                active: strip(active, init.len()),
            },
            ThetaTuning::Full { init, bounds }
            | ThetaTuning::Partial {
                init,
                bounds,
                active: _,
            } => ThetaTuning::Partial {
                init: init.clone(),
                bounds: bounds.clone(),
                active: strip(active, init.len()),
            },
        };
    });
}

/// Get active components from given ndarray following given axis
/// active may contain out of range indices meaning it should be ignore
pub(crate) fn get_active_x<A, D>(axis: Axis, xcoop: &Array<A, D>, active: &[usize]) -> Array<A, D>
where
    A: Clone,
    D: RemoveAxis,
{
    let size = xcoop.len_of(axis);
    let selection = active
        .iter()
        .filter(|&&i| i < size)
        .cloned()
        .collect::<Vec<usize>>();
    xcoop.select(axis, &selection)
}

#[cfg(test)]
mod tests {
    use ndarray_rand::rand::SeedableRng;
    use rand_xoshiro::Xoshiro256Plus;

    use crate::solver::activity_strategy::ActivityStrategy;
    use crate::solver::activity_strategy::CooperativeActivity;

    #[test]
    fn test_coego_activity_balanced() {
        let dim = 125;
        let ng = 5;
        let strategy = CooperativeActivity::new(ng);
        let mut rng = Xoshiro256Plus::from_entropy();
        let activity = strategy.generate_activity(dim, &mut rng);
        assert_eq!(activity.nrows(), ng);
        let expected_ncols = 25;
        assert_eq!(activity.ncols(), expected_ncols);
        assert!(activity.iter().all(|&v| v < dim))
    }

    #[test]
    fn test_coego_activity() {
        let dim = 123;
        let ng = 5;
        let strategy = CooperativeActivity::new(ng);
        let mut rng = Xoshiro256Plus::from_entropy();
        let activity = strategy.generate_activity(dim, &mut rng);
        assert_eq!(activity.nrows(), ng);
        let expected_ncols = 25;
        assert_eq!(activity.ncols(), expected_ncols);
        assert_eq!(activity[[3, expected_ncols - 1]], dim);
        assert_eq!(activity[[4, expected_ncols - 1]], dim);
        assert!(activity.iter().enumerate().all(|(i, &v)| v < dim
            || i == ng * expected_ncols - 1 // 124
            || i == (ng - 1) * expected_ncols - 1)) // 99
    }
}
