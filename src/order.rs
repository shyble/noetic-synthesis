//! A float comparison for sorting and picking scores that never panics.
//!
//! `fcmp(a, b)` is `a.partial_cmp(&b)` whenever that is defined, so every order on inputs without
//! NaN is unchanged (in particular `-0.0` and `0.0` stay equal, unlike `total_cmp`, and so sorts
//! keep their tie order and records stay bit-identical). Where a NaN takes part it ranks above
//! every number and equal to every other NaN, which is a total order, so a sort never panics and
//! one NaN score does not abort a run.

use std::cmp::Ordering;

/// A float type `fcmp` orders.
pub trait Score: PartialOrd + Copy {
    fn is_nan_score(self) -> bool;
}

impl Score for f64 {
    fn is_nan_score(self) -> bool {
        self.is_nan()
    }
}

impl Score for f32 {
    fn is_nan_score(self) -> bool {
        self.is_nan()
    }
}

/// `a.partial_cmp(&b)`, with NaN above every number and equal to every NaN.
pub fn fcmp<T: Score>(a: T, b: T) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| match (a.is_nan_score(), b.is_nan_score()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        _ => Ordering::Less,
    })
}

#[cfg(test)]
mod tests {
    use super::fcmp;
    use std::cmp::Ordering::*;

    /// Identical to `partial_cmp` wherever that is defined (signed zeros, infinities, subnormals).
    #[test]
    fn fcmp_equals_partial_cmp_without_nan() {
        let xs = [f64::NEG_INFINITY, -1e300, -1.5, -f64::MIN_POSITIVE, -5e-324, -0.0, 0.0, 5e-324, 1.0, 1.5, 1e300, f64::INFINITY];
        for &a in &xs {
            for &b in &xs {
                assert_eq!(Some(fcmp(a, b)), a.partial_cmp(&b), "{a} {b}");
                assert_eq!(Some(fcmp(a as f32, b as f32)), (a as f32).partial_cmp(&(b as f32)), "{a} {b} f32");
            }
        }
        assert_eq!(fcmp(-0.0, 0.0), Equal);
        // A sort keeps the tie order of -0.0 and 0.0, as the partial_cmp sort did (total_cmp would not).
        let mut v = vec![(0.0f64, 0), (-0.0, 1), (1.0, 2), (-0.0, 3)];
        let mut w = v.clone();
        v.sort_by(|a, b| fcmp(a.0, b.0));
        w.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), w.iter().map(|x| x.1).collect::<Vec<_>>());
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 1, 3, 2]);
    }

    /// NaN ranks above every number and equal to NaN, and a sort with NaNs does not panic.
    #[test]
    fn fcmp_orders_nan_last_without_panicking() {
        let nan = f64::NAN;
        assert_eq!((fcmp(nan, f64::INFINITY), fcmp(1.0, nan), fcmp(nan, -nan)), (Greater, Less, Equal));
        let mut v: Vec<f64> = (0..200).map(|i| if i % 7 == 0 { nan } else { ((i * 37) % 101) as f64 - 50.0 }).collect();
        v.sort_by(|a, b| fcmp(*a, *b));
        let first_nan = v.iter().position(|x| x.is_nan()).unwrap();
        assert!(v[first_nan..].iter().all(|x| x.is_nan()) && v[..first_nan].windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(v.iter().copied().max_by(|a, b| fcmp(*a, *b)).map(f64::is_nan), Some(true));
    }
}
