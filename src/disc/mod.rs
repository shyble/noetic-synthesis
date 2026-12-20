//! The discovery language of the M2 engine (the Python reference `poc_dm_lang.py` and
//! `m2_lang.py`), ported for the Rust transition (the design notes,
//! phase 2; semantics in the design notes). Separate from the env-task language of
//! `program`: nothing here changes it.
//!
//! - `lit`: Python literals (the text form of trees and values) with an exact `repr`;
//! - `value`: runtime values with Python truthiness, equality and ordering;
//! - `lang`: the 63 primitives, lambda kinds, `Node` and `size`;
//! - `interp`: `eval` (interpreter and compiled modes), `apply_prim`, `apply_ho`, the machines,
//!   entry calls;
//! - `library`: the starter conversion, acquired entries, install order, weights.

pub mod lit;
pub mod value;
pub mod lang;
pub mod interp;
pub mod library;
pub mod pyrt;
pub mod bank;
pub mod search;
pub mod role;
pub mod driver;
pub mod pyj;
pub mod cov;
pub mod guard;
pub mod trace;
pub mod trace2;
pub mod prefix;
pub mod proposer;
pub mod propose;
pub mod bench;
// phase 4 in progress (features disc_pa, disc_pb, disc_m2)
pub mod percept;
pub mod worlds;
pub mod store;
pub mod provisional;
pub mod abstraction;
pub mod m2;
pub mod m2run;
#[cfg(test)]
mod tests;

pub use interp::{call_entry, eval, Env, Mode};
pub use lang::{Node, Prim, Ty};
pub use library::{Entry, Library};
pub use lit::Lit;
pub use value::Value;
