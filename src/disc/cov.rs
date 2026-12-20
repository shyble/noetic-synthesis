//! Hit counts per code path (phase-2 condition 6, phase 4 entry item B). Compiled in only with the
//! cargo feature `disc_cov`; without it `cov!` and `cov_t!` expand to nothing, so the default build
//! carries no counter, branch or atomic.
//!
//! - `cov!("name")`: a named site (one static counter, registered on its first hit);
//! - `cov_t!(TABLE, i)`: cell `i` of a fixed table (per primitive, per primitive and mode, per node
//!   kind and mode); every cell of every table is listed in the snapshot, hit or not.
//!
//! Sites that were never hit are not registered; `scripts/rustdisc/hitcounts.py` lists every
//! `cov!("...")` in the sources and reports the ones missing from a snapshot.

#[allow(unused_macros)]
macro_rules! cov {
    ($name:literal) => {
        #[cfg(feature = "cov")]
        {
            static S: $crate::disc::cov::Site = $crate::disc::cov::Site::new($name);
            S.hit();
        }
    };
}
#[allow(unused_imports)]
pub(crate) use cov;

#[allow(unused_macros)]
macro_rules! cov_t {
    ($t:ident, $i:expr) => {
        #[cfg(feature = "cov")]
        {
            $crate::disc::cov::$t.hit($i);
        }
    };
}
#[allow(unused_imports)]
pub(crate) use cov_t;

/// Whether this build counts (feature `disc_cov`).
pub const ENABLED: bool = cfg!(feature = "cov");

#[cfg(feature = "cov")]
mod imp {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::Mutex;

    use super::super::lang::PRIMS;

    pub struct Site { name: &'static str, n: AtomicU64, reg: AtomicBool }
    static REG: Mutex<Vec<&'static Site>> = Mutex::new(Vec::new());

    impl Site {
        pub const fn new(name: &'static str) -> Site { Site { name, n: AtomicU64::new(0), reg: AtomicBool::new(false) } }
        #[inline]
        pub fn hit(&'static self) {
            if !self.reg.load(Relaxed) && !self.reg.swap(true, Relaxed) {
                REG.lock().unwrap().push(self);
            }
            self.n.fetch_add(1, Relaxed);
        }
    }

    pub const NT: usize = 256;
    pub struct Table { pub name: &'static str, pub n: usize, pub label: fn(usize) -> String, cells: [AtomicU64; NT] }
    impl Table {
        pub const fn new(name: &'static str, n: usize, label: fn(usize) -> String) -> Table {
            Table { name, n, label, cells: [const { AtomicU64::new(0) }; NT] }
        }
        #[inline]
        pub fn hit(&self, i: usize) { self.cells[i].fetch_add(1, Relaxed); }
    }

    const MODES: [&str; 3] = ["Interp", "Compiled", "CompiledFc"];
    pub const NODES: [&str; 9] = ["Var", "Const", "Lam_or_Fail", "AppPrim", "AppTok", "ScanVis", "ScanHid", "Table", "Thresh"];
    fn prim(i: usize) -> String { PRIMS.get(i).map_or(format!("#{i}"), |p| p.1.to_string()) }
    fn l_prim_mode(i: usize) -> String { format!("{}/{}", prim(i / 3), MODES[i % 3]) }
    fn l_prim_out(i: usize) -> String { format!("{}/{}", prim(i / 2), if i % 2 == 0 { "value" } else { "fail" }) }
    fn l_node_mode(i: usize) -> String { format!("{}/{}", NODES[i / 3], MODES[i % 3]) }
    fn l_prim(i: usize) -> String { prim(i) }

    /// `eval` of a base-primitive application, per primitive and mode.
    pub static PRIM_EVAL: Table = Table::new("interp.eval.prim_mode", 63 * 3, l_prim_mode);
    /// `apply_prim` / `apply_ho` outcome per primitive (value or failure).
    pub static PRIM_OUT: Table = Table::new("interp.apply.prim_outcome", 63 * 2, l_prim_out);
    /// `eval` per node kind and mode.
    pub static NODE_EVAL: Table = Table::new("interp.eval.node_mode", 9 * 3, l_node_mode);
    /// Vector evaluation in the bank (`vapply` / `_safe`) per base primitive.
    pub static BANK_PRIM: Table = Table::new("bank.vector.prim", 63, l_prim);
    pub static TABLES: [&Table; 4] = [&PRIM_EVAL, &PRIM_OUT, &NODE_EVAL, &BANK_PRIM];

    pub fn snapshot() -> Vec<(String, u64)> {
        let mut out: Vec<(String, u64)> = REG.lock().unwrap().iter().map(|s| (s.name.to_string(), s.n.load(Relaxed))).collect();
        for t in TABLES.iter() {
            for i in 0..t.n {
                out.push((format!("{}:{}", t.name, (t.label)(i)), t.cells[i].load(Relaxed)));
            }
        }
        out.sort();
        out
    }
}

#[cfg(feature = "cov")]
pub use imp::*;

#[cfg(feature = "cov")]
#[inline]
pub fn mode_idx(m: super::interp::Mode) -> usize { m as usize }

/// Every counter as (name, hits); empty when the feature is off.
#[cfg(not(feature = "cov"))]
pub fn snapshot() -> Vec<(String, u64)> { Vec::new() }

/// Write the snapshot as JSON (`{"enabled": bool, "counts": {name: hits}}`).
pub fn write_json(path: &str) -> std::io::Result<()> {
    let m: serde_json::Map<String, serde_json::Value> = snapshot().into_iter().map(|(k, v)| (k, serde_json::json!(v))).collect();
    std::fs::write(path, serde_json::to_string_pretty(&serde_json::json!({"enabled": ENABLED, "counts": m})).unwrap())
}
