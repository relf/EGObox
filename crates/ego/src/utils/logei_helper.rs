use crate::utils::misc::{norm_cdf, norm_pdf};
use libm::{erfc, exp, expm1, log, log1p};

const INV_SQRT_2: f64 = 0.7071067811865475;
const LOG_2PI_OVER_2: f64 = 0.9189385332046727; // log(2π)/2
const LOG_PI_OVER_2_ALL_OVER_2: f64 = 0.2257913526447274; // log(π/2)/2

// In the negative tail, EI / phi(u) = u^-2 (1 - 3/u^2 + 15/u^4 - ...).
// Evaluating its logarithm directly avoids the overflow in exp(z^2) * erfc(z).
fn negative_tail(u: f64) -> (f64, f64) {
    let inverse_square = (1. / u).powi(2);
    let mut term: f64 = 1.;
    let mut sum = term;
    let mut derivative = 0.;
    for k in 1..64 {
        let next = -term * (2 * k + 1) as f64 * inverse_square;
        // This is an asymptotic series, so stop before terms start growing.
        if next.abs() >= term.abs() {
            break;
        }
        sum += next;
        derivative += -2. * k as f64 * next / u;
        term = next;
        if term.abs() < f64::EPSILON * sum.abs() {
            break;
        }
    }
    (
        -0.5 * u * u - LOG_2PI_OVER_2 - 2. * u.abs().ln() + sum.ln(),
        -u - 2. / u + derivative / sum,
    )
}

fn erfcx(u: f64) -> f64 {
    exp(u * u) * erfc(u)
}

/// `log(1 - exp(x))` for `x <= 0`, accurate on the whole range (-inf when `x` is 0)
pub(crate) fn log1mexp(x: f64) -> f64 {
    let log2 = log(2.0);
    if x > -log2 {
        log(-expm1(x))
    } else {
        log1p(-exp(x))
    }
}

/// Logarithm of the standard normal cumulative distribution function, finite in the
/// negative tail where `norm_cdf` underflows
pub(crate) fn log_norm_cdf(z: f64) -> f64 {
    if z > 0. {
        log1p(-0.5 * erfc(z * INV_SQRT_2))
    } else if z > -20. {
        log(0.5 * erfc(-z * INV_SQRT_2))
    } else {
        // Phi(z) = phi(z) / |z| (1 - 1/z^2 + 3/z^4 - 15/z^6 + ...)
        let inverse_square = (1. / z).powi(2);
        let mut term: f64 = 1.;
        let mut sum = term;
        for k in 1..64 {
            let next = -term * (2 * k - 1) as f64 * inverse_square;
            // asymptotic series: stop before terms start growing
            if next.abs() >= term.abs() {
                break;
            }
            sum += next;
            term = next;
            if term.abs() < f64::EPSILON * sum.abs() {
                break;
            }
        }
        -0.5 * z * z - LOG_2PI_OVER_2 - (-z).ln() + sum.ln()
    }
}

/// `log(h(zu) - h(zl))` where `h(z) = phi(z) + z Phi(z)` is the expected improvement of a
/// standard normal variable below `z`: the log of the expected part of the interval
/// `[zl, zu]` above a standard normal variable, `E[(zu - max(Y, zl))^+]`.
///
/// `zl` may be -inf (`log h(zu)`), -inf is returned unless `zl < zu`.
pub(crate) fn log_h_diff(zl: f64, zu: f64) -> f64 {
    // `!(zl < zu)` also catches NaN
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(zl < zu) {
        return f64::NEG_INFINITY;
    }
    if zl == f64::NEG_INFINITY {
        log_ei_helper(zu)
    } else if zl <= 0. {
        let log_hu = log_ei_helper(zu);
        log_hu + log1mexp((log_ei_helper(zl) - log_hu).min(0.))
    } else {
        // h(z) = z + h(-z): h(zu) - h(zl) = d - s with d = zu - zl and
        // s = h(-zl) - h(-zu) < d / 2, computed without cancellation
        let log_d = (zu - zl).ln();
        let log_s = log_h_diff(-zu, -zl);
        log_d + log1mexp((log_s - log_d).min(0.))
    }
}

pub fn log_ei_helper(u: f64) -> f64 {
    if u <= -10. {
        return negative_tail(u).0;
    }
    if u > -1.0 {
        log(norm_pdf(u) + u * norm_cdf(u))
    } else {
        let log_phi_u = -0.5 * u * u - LOG_2PI_OVER_2;

        let w = log(erfcx(-INV_SQRT_2 * u) * u.abs()) + LOG_PI_OVER_2_ALL_OVER_2;
        let log_term = log1mexp(w);

        log_phi_u + log_term
    }
}

fn log1mexp_prime(w: f64) -> f64 {
    // derivative wrt w: -e^w / (1 - e^w)
    -w.exp() / (1.0 - w.exp())
}

fn w_and_w_prime(u: f64) -> (f64, f64) {
    let z = -INV_SQRT_2 * u;
    let val_erfcx = erfcx(z);
    let erfcx_prime = 2.0 * z * val_erfcx - 2.0 / std::f64::consts::PI.sqrt();

    let w = log(val_erfcx * u.abs()) + LOG_PI_OVER_2_ALL_OVER_2;
    let w_prime = (erfcx_prime * -INV_SQRT_2 / val_erfcx) + 1.0 / u;
    (w, w_prime)
}

fn log1mexp_w_derivative(u: f64) -> f64 {
    let (w, w_prime) = w_and_w_prime(u);
    log1mexp_prime(w) * w_prime
}

pub fn d_log_ei_helper(u: f64) -> f64 {
    if u <= -10. {
        return negative_tail(u).1;
    }
    if u > -1.0 {
        let numerator = norm_cdf(u);
        let denominator = log_ei_helper(u).exp();
        numerator / denominator
    } else {
        let d_log_phi_u = -u;

        let d_log_term = log1mexp_w_derivative(u);

        d_log_phi_u + d_log_term
    }
}

#[cfg(test)]
mod tests {
    use std::iter::zip;

    use approx::assert_abs_diff_eq;
    use ndarray::Array1;

    use crate::utils::{
        d_log_ei_helper, log_ei_helper, log_h_diff, log_norm_cdf, norm_cdf, norm_pdf,
    };

    #[test]
    fn test_log_ei_helper() {
        let vals = [-2.0, -1.0, 0.0, 1.0, 2.0];
        // values from trieste implementation
        let expected = vec![-4.7687836, -2.4851208, -0.9189385, 0.08002624, 0.69738346];
        for (expect, val) in zip(expected, vals) {
            assert_abs_diff_eq!(expect, log_ei_helper(val), epsilon = 1e-6);
        }
    }

    #[test]
    fn test_d_log_ei() {
        let x = Array1::linspace(-10., 10., 100);
        let dfx = x.mapv(d_log_ei_helper);
        let gradfx = x.mapv(|x| finite_diff_log_ei(x, 1e-6));

        assert_abs_diff_eq!(dfx, gradfx, epsilon = 1e-3);
    }

    #[test]
    fn log_ei_negative_tail_remains_finite() {
        // Reference values use mpmath at 80 decimal digits.
        for (u, value, derivative) in [
            (-10., -55.553_122_036_122_35, 10.194383033412553),
            (-40., -808.29856835662, 40.04990665764852),
            (-100., -5010.12957880025, 100.01999400419587),
        ] {
            assert_abs_diff_eq!(log_ei_helper(u), value, epsilon = 1e-11);
            assert_abs_diff_eq!(d_log_ei_helper(u), derivative, epsilon = 1e-10);
        }
        for u in [-10., -30., -40., -100., -1000.] {
            assert!(log_ei_helper(u).is_finite(), "log EI at {u}");
            assert!(d_log_ei_helper(u).is_finite(), "log EI derivative at {u}");
            assert_abs_diff_eq!(
                d_log_ei_helper(u),
                finite_diff_log_ei(u, 1e-4),
                epsilon = 1e-5
            );
        }
    }

    #[test]
    fn test_log_norm_cdf() {
        // Reference values use mpmath at 60 decimal digits.
        for (z, value) in [
            (-50., -1254.8313611394199f64),
            (-30., -454.3212439563432),
            (-20.5, -214.0667289632638),
            (-19.5, -194.0169657774975),
            (-5., -15.064998393988725),
            (0., -std::f64::consts::LN_2),
            (3., -0.0013508099647481938),
            (10., -7.619853024160525e-24),
        ] {
            assert_abs_diff_eq!(log_norm_cdf(z), value, epsilon = 1e-14 * value.abs());
        }
        // continuity at the switch to the asymptotic series
        let eps = 1e-9;
        assert_abs_diff_eq!(
            log_norm_cdf(-20. - eps),
            log_norm_cdf(-20. + eps),
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_log_h_diff() {
        // Reference values use mpmath at 60 decimal digits.
        for (zl, zu, value) in [
            (-40., -39.5, -788.3984583529308f64),
            (-38., -30., -457.724653760598),
            (-12., -8., -37.12236426169263),
            (-3., 1., 0.07967339296584379),
            (-1., -0.999, -8.748014392964825),
            (0.5, 2., 0.27055687871915984),
            (30., 31., 0.),
            (10000., 10000.5, -std::f64::consts::LN_2),
        ] {
            assert_abs_diff_eq!(
                log_h_diff(zl, zu),
                value,
                epsilon = 1e-10 * (1. + value.abs())
            );
        }
        let h = |z: f64| norm_pdf(z) + z * norm_cdf(z);
        assert_abs_diff_eq!(
            log_h_diff(f64::NEG_INFINITY, 0.3),
            h(0.3).ln(),
            epsilon = 1e-14
        );
        assert_eq!(log_h_diff(0.3, 0.3), f64::NEG_INFINITY);
        assert_eq!(log_h_diff(0.5, 0.3), f64::NEG_INFINITY);
        assert_eq!(log_h_diff(f64::NAN, 0.3), f64::NEG_INFINITY);
    }

    fn finite_diff_log_ei(u: f64, eps: f64) -> f64 {
        (log_ei_helper(u + eps) - log_ei_helper(u - eps)) / (2. * eps)
    }
}
