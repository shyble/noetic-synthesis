//! Collapse readings, ported from the JE stage A collapse monitor: per set of embeddings, erank_σ (the
//! entropy rank of the singular values of the **centred** d × d covariance, host-side f64 cyclic
//! Jacobi), the covariance-eigenvalue entropy rank, and the per-dimension standard deviation, absolute
//! and relative to the RMS standard deviation (std_i / √(mean_j var_j)). Training health only: the
//! world model logs these and gates nothing on them (`pass` keeps stage A's thresholds, erank_σ > d/4
//! and every relative std above 0.1, as a reading).

use crate::nn::{covariance, effective_rank_of, effective_rank_of_singular, jacobi};

pub const STD_MIN: f64 = 0.1;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Check {
    pub step: u64,
    pub seed: usize,
    pub erank_sigma: f64,
    pub erank_cov: f64,
    /// Absolute per-dimension standard deviations (reported).
    pub std_min: f64,
    pub std_median: f64,
    /// Relative: std_i / √(mean_j var_j).
    pub rel_std_min: f64,
    /// Dimensions with relative std ≤ 0.1 (the gate needs 0).
    pub dims_below: usize,
    pub jacobi_converged: bool,
    pub pass: bool,
}

/// The statistics of `n × d` embeddings `z` (row-major, f64) of one seed at `step`.
pub fn check(z: &[f64], n: usize, d: usize, step: u64, seed: usize) -> Check {
    let c = covariance(z, n, d);
    let j = jacobi(&c, d);
    let sigma: Vec<f64> = j.eigenvalues.iter().map(|l| l.max(0.0).sqrt()).collect();
    let erank_sigma = effective_rank_of_singular(&sigma);
    let erank_cov = effective_rank_of(&j.eigenvalues);
    let mut std: Vec<f64> = (0..d).map(|i| c[i * d + i].max(0.0).sqrt()).collect();
    std.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rms = (std.iter().map(|s| s * s).sum::<f64>() / d as f64).sqrt();
    let rel_min = if rms > 0.0 { std[0] / rms } else { 0.0 };
    let dims_below = std.iter().filter(|s| rms <= 0.0 || **s / rms <= STD_MIN).count();
    let pass = j.converged && erank_sigma > d as f64 / 4.0 && dims_below == 0;
    Check { step, seed, erank_sigma, erank_cov, std_min: std[0], std_median: std[d / 2], rel_std_min: rel_min, dims_below, jacobi_converged: j.converged, pass }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn gauss(n: usize, d: usize, scale: &dyn Fn(usize) -> f64, seed: u64) -> Vec<f64> {
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut z = Vec::with_capacity(n * d);
        for _ in 0..n {
            for j in 0..d {
                // Box–Muller.
                let (u, v): (f64, f64) = (r.gen_range(1e-12..1.0), r.gen_range(0.0..1.0));
                z.push((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() * scale(j));
            }
        }
        z
    }

    #[test]
    fn healthy_embeddings_pass_and_collapsed_ones_fail() {
        let (n, d) = (1024, 32);
        let ok = check(&gauss(n, d, &|_| 1.0, 1), n, d, 10, 0);
        assert!(ok.pass && ok.erank_sigma > 28.0, "{ok:?}");
        // All variance in 3 directions: erank_σ ≈ 3, far below d/4 = 8.
        let low = check(&gauss(n, d, &|j| if j < 3 { 1.0 } else { 1e-4 }, 2), n, d, 20, 0);
        assert!(!low.pass && low.erank_sigma < 8.0 && low.dims_below == d - 3, "{low:?}");
        // Every dimension's std 0.05: the relative gate passes (scale invariant).
        let small = check(&gauss(n, d, &|_| 0.05, 3), n, d, 30, 0);
        assert!(small.erank_sigma > 28.0 && small.pass && small.std_min < 0.06);
        // One dimension at 1/20 of the others' scale fails it while erank_σ stays high.
        let one = check(&gauss(n, d, &|j| if j == 0 { 0.04 } else { 1.0 }, 4), n, d, 40, 0);
        assert!(one.erank_sigma > 25.0 && !one.pass && one.dims_below == 1, "{one:?}");
    }
}
