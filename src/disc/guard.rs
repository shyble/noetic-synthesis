//! The type guard (phase 4 condition 9): a counter at every primitive application and token-call
//! boundary, each application classified by the O2 table (spec §9 O2, §11.5).
//!
//! **Type map** (runtime class of a value against a declared M2 value type, `poc_dm_lang.type_of`):
//!
//! | declared | well-typed runtime classes |
//! |---|---|
//! | `int` | `Int` (a bool is ill-typed: `type_of(True) == bool`) |
//! | `bool` | `Bool` |
//! | `str` | `Str` |
//! | `lint` | `LEmpty`, `LInt` (every element a non-bool int) |
//! | `lstr` | `LEmpty`, `LStr` (every element a str) |
//!
//! `LOther` (a list with a bool, a nested list or mixed elements) and `Tuple` (machine outputs) are
//! never well-typed. A return type outside the value types (the L1 `steps` defect) has no class.
//!
//! **Classification** of an application (`Out`):
//! - `WellTyped`: every argument has a well-typed class;
//! - `IllValue`: ill-typed, Python returns a value and Rust returns the same value on every O2 example
//!   of these argument classes;
//! - `IllRaiseCaught`: ill-typed, Python raises an exception that the nearest frame catches (the O2
//!   examples agree: Rust fails where Python raises);
//! - `IllDivergent`: ill-typed, and some O2 example of these classes gives a different result in Rust;
//! - `IllEscape`: ill-typed, and Python raises an exception outside the frame's caught set
//!   (`AttributeError`, `KeyError`: not caught by `_c` or by the bank's `vapply`/`_safe`, caught by
//!   `evaluate` and by a token's `fn`);
//! - `IllUnknown`: ill-typed, argument classes not in the O2 table.
//!
//! The classification is per argument-class tuple and conservative: one divergent or escaping example
//! marks the tuple. **Escapes** are modelled as Python's propagated exception: in compiled mode the
//! exception is left pending (`pending`) and travels out through `_c` frames until a catching frame
//! clears it (a token call, the role stage's `try`); at the bank (`vapply`, `_safe` for the
//! higher-order primitives, lambda banks included) it ends the shape search with an error, as
//! Python's escape from `Bank.add` does. The guard is off by default (one relaxed atomic load per
//! application). `NOETIC_DISC_GUARD=count|strict` or `set_mode` switches it on; strict mode's gate is
//! 0 divergent, escaping or unknown applications (`summary().gate_ok()`).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::lang::{Arg, Prim, Ty};
use super::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cls { Int, Bool, Str, LEmpty, LInt, LStr, LOther, Tuple }

impl Cls {
    pub fn name(self) -> &'static str {
        match self {
            Cls::Int => "int", Cls::Bool => "bool", Cls::Str => "str", Cls::LEmpty => "lempty", Cls::LInt => "lint",
            Cls::LStr => "lstr", Cls::LOther => "lother", Cls::Tuple => "tuple",
        }
    }
    pub fn parse(s: &str) -> Option<Cls> {
        Some(match s {
            "int" => Cls::Int, "bool" => Cls::Bool, "str" => Cls::Str, "lempty" => Cls::LEmpty, "lint" => Cls::LInt,
            "lstr" => Cls::LStr, "lother" => Cls::LOther, "tuple" => Cls::Tuple, _ => return None,
        })
    }
}

/// The runtime class of a value.
pub fn cls(v: &Value) -> Cls {
    match v {
        Value::Int(_) => Cls::Int,
        Value::Bool(_) => Cls::Bool,
        Value::Str(_) => Cls::Str,
        Value::Tuple(_) => Cls::Tuple,
        Value::List(l) => {
            if l.is_empty() { Cls::LEmpty }
            else if l.iter().all(|x| matches!(x, Value::Int(_))) { Cls::LInt }
            else if l.iter().all(|x| matches!(x, Value::Str(_))) { Cls::LStr }
            else { Cls::LOther }
        }
    }
}

/// The type map: is a value of class `c` well-typed for the declared value type `t`?
pub fn well_typed(c: Cls, t: Ty) -> bool {
    matches!((t, c), (Ty::Int, Cls::Int) | (Ty::Bool, Cls::Bool) | (Ty::Str, Cls::Str)
        | (Ty::LInt, Cls::LEmpty | Cls::LInt) | (Ty::LStr, Cls::LEmpty | Cls::LStr))
}

/// Where an application happens (which frame would catch a Python exception raised there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bnd {
    /// `_ev` under `evaluate` (catches TypeError … KeyError, AttributeError).
    Interp = 0,
    /// `_c` in a compiled function (catches TypeError, ValueError, ZeroDivisionError, OverflowError,
    /// IndexError, RecursionError).
    Compiled = 1,
    /// The bank's `vapply` / `_safe` on a first-order primitive (the `_c` set and MemoryError).
    BankVec = 2,
    /// The bank's `_safe(p.fn, (f, …))` on a higher-order primitive.
    BankHo = 3,
    /// A token call (`make_prim`'s `fn`: catches every exception).
    Token = 4,
}
pub const BNDS: [&str; 5] = ["interp", "compiled", "bank_vector", "bank_ho", "token"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out { WellTyped = 0, IllValue = 1, IllRaiseCaught = 2, IllDivergent = 3, IllEscape = 4, IllUnknown = 5 }
pub const OUTS: [&str; 6] = ["well_typed", "ill_typed_python_value", "ill_typed_python_raises_caught", "divergent", "escape", "unknown"];

// ---------------------------------------------------------------------------------------- the O2 table
/// One O2 row: Python's and Rust's results on the cross-type examples of one argument-class tuple.
#[derive(Clone, Debug, Default)]
pub struct Row { pub n: u32, pub value: u32, pub fail: u32, pub divergent: u32, pub raise_caught: u32, pub escape: u32 }

/// The table (from `disc_vec --emit-o2` on the phase 3 cross-type set, vendored at
/// fixtures/o2_table.tsv): `prim \t classes \t n \t value \t fail \t divergent \t raise_caught \t escape`.
pub fn table() -> &'static HashMap<(Prim, Vec<Cls>), Row> {
    static T: OnceLock<HashMap<(Prim, Vec<Cls>), Row>> = OnceLock::new();
    T.get_or_init(|| parse_table(include_str!("fixtures/o2_table.tsv")))
}

pub fn parse_table(text: &str) -> HashMap<(Prim, Vec<Cls>), Row> {
    let mut m = HashMap::new();
    for l in text.lines() {
        if l.starts_with('#') || l.trim().is_empty() { continue; }
        let c: Vec<&str> = l.split('\t').collect();
        let p = Prim::by_name(c[0]).expect("o2 prim");
        let cl: Vec<Cls> = if c[1].is_empty() { vec![] } else { c[1].split(',').map(|s| Cls::parse(s).expect("o2 class")).collect() };
        let n = |i: usize| c[i].parse::<u32>().unwrap();
        m.insert((p, cl), Row { n: n(2), value: n(3), fail: n(4), divergent: n(5), raise_caught: n(6), escape: n(7) });
    }
    m
}

/// The exceptions each frame catches (spec §1, §11.5); the table's `raise_caught` counts the bank's
/// set, `escape` the rest (in the cross-type set: AttributeError only).
pub const CAUGHT_BANK: [&str; 7] = ["TypeError", "ValueError", "ZeroDivisionError", "OverflowError", "IndexError", "RecursionError", "MemoryError"];

// ---------------------------------------------------------------------------------------- state
static MODE: AtomicU8 = AtomicU8::new(0);
const NB: usize = 5;
const NO: usize = 6;
static COUNTS: [AtomicU64; NB * NO] = [const { AtomicU64::new(0) }; NB * NO];
static BY_PRIM: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
static EXAMPLES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static ESCAPES_RAISED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PENDING: Cell<Option<&'static str>> = const { Cell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GMode { Off = 0, Count = 1, Strict = 2 }

pub fn set_mode(m: GMode) { MODE.store(m as u8, Relaxed); }
pub fn mode() -> GMode { match MODE.load(Relaxed) { 0 => GMode::Off, 1 => GMode::Count, _ => GMode::Strict } }
/// `NOETIC_DISC_GUARD=count|strict` (anything else: off). Returns the mode set.
pub fn init_from_env() -> GMode {
    let m = match std::env::var("NOETIC_DISC_GUARD").as_deref() { Ok("count") => GMode::Count, Ok("strict") => GMode::Strict, _ => GMode::Off };
    set_mode(m);
    m
}
#[inline(always)]
pub fn on() -> bool { MODE.load(Relaxed) != 0 }

pub fn reset() {
    for c in COUNTS.iter() { c.store(0, Relaxed); }
    *BY_PRIM.lock().unwrap() = None;
    EXAMPLES.lock().unwrap().clear();
    ESCAPES_RAISED.store(0, Relaxed);
    clear_pending();
}

/// The exception class pending in compiled mode (an escape travelling out through `_c` frames).
pub fn take_pending() -> Option<&'static str> { PENDING.with(|p| p.take()) }
pub fn clear_pending() { PENDING.with(|p| p.set(None)); }
fn set_pending(x: &'static str) { PENDING.with(|p| p.set(Some(x))); }

fn record(b: Bnd, o: Out, what: &dyn Fn() -> String) {
    COUNTS[b as usize * NO + o as usize].fetch_add(1, Relaxed);
    if o != Out::WellTyped {
        let key = format!("{}|{}|{}", BNDS[b as usize], OUTS[o as usize], what());
        *BY_PRIM.lock().unwrap().get_or_insert_with(HashMap::new).entry(key.clone()).or_default() += 1;
        if o as u8 >= Out::IllDivergent as u8 {
            let mut ex = EXAMPLES.lock().unwrap();
            if ex.len() < 50 { ex.push(key); }
        }
    }
}

fn classify_row(row: Option<&Row>, b: Bnd, rust_failed: bool) -> Out {
    let Some(r) = row else { return Out::IllUnknown };
    if r.divergent > 0 { return Out::IllDivergent; }
    if r.escape > 0 {
        return match b { Bnd::Interp | Bnd::Token => Out::IllRaiseCaught, _ => Out::IllEscape };
    }
    if rust_failed && (r.raise_caught > 0 || r.fail > 0) { Out::IllRaiseCaught } else { Out::IllValue }
}

/// A base-primitive application on evaluated arguments (`vals[i]` None in lambda positions). Counts
/// it and returns its class; an escape at `Compiled` is left pending, at the bank the caller turns it
/// into the shape search's error.
pub fn prim_app(p: Prim, vals: &[Option<&Value>], b: Bnd, rust_failed: bool) -> Out {
    let kinds = p.args();
    let mut ok = true;
    let mut cl: Vec<Cls> = Vec::with_capacity(3);
    for (k, v) in kinds.iter().zip(vals) {
        if let (Arg::V(t), Some(v)) = (k, v) {
            let c = cls(v);
            ok &= well_typed(c, *t);
            cl.push(c);
        }
    }
    if ok {
        record(b, Out::WellTyped, &|| String::new());
        return Out::WellTyped;
    }
    let o = classify_row(table().get(&(p, cl.clone())), b, rust_failed);
    record(b, o, &|| format!("{}({})", p.name(), cl.iter().map(|c| c.name()).collect::<Vec<_>>().join(",")));
    if o == Out::IllEscape {
        ESCAPES_RAISED.fetch_add(1, Relaxed);
        if b == Bnd::Compiled { set_pending("AttributeError"); }
    }
    o
}

/// An `ite_*` application (lazy in its branches: `_ev`'s `if`, `_ite`, the bank's `vite`): only the
/// condition is applied. Python and Rust both take its truthiness, defined for every value class, so
/// an ill-typed condition is `IllValue`.
pub fn ite_app(c: &Value, b: Bnd) -> Out {
    let k = cls(c);
    let o = if k == Cls::Bool { Out::WellTyped } else { Out::IllValue };
    record(b, o, &|| format!("ite({})", k.name()));
    o
}

/// A token call (`make_prim`'s `fn`): the arguments against the entry's declared parameter types.
/// Python's `fn` catches every exception, so a token call is never an escape; the applications inside
/// its body are classified on their own.
pub fn token_app(token: &str, params: &[Ty], args: &[Option<Value>]) -> Out {
    let mut ok = true;
    for (t, a) in params.iter().zip(args) {
        if let Some(a) = a { ok &= well_typed(cls(a), *t); }
    }
    let o = if ok { Out::WellTyped } else { Out::IllValue };
    record(Bnd::Token, o, &|| format!("{token}({})", args.iter().map(|a| a.as_ref().map_or("None", |v| cls(v).name())).collect::<Vec<_>>().join(",")));
    o
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub mode: GMode,
    /// counts[boundary][outcome] (`BNDS` × `OUTS`).
    pub counts: [[u64; NO]; NB],
    /// Non-well-typed applications by `boundary|outcome|prim(classes)`.
    pub by_prim: Vec<(String, u64)>,
    pub examples: Vec<String>,
}

impl Summary {
    pub fn total(&self, o: Out) -> u64 { self.counts.iter().map(|r| r[o as usize]).sum() }
    /// Strict mode's gate: no divergent, escaping or unknown application.
    pub fn gate_ok(&self) -> bool { self.total(Out::IllDivergent) + self.total(Out::IllEscape) + self.total(Out::IllUnknown) == 0 }
    pub fn to_json(&self) -> serde_json::Value {
        let mut per = serde_json::Map::new();
        for (bi, b) in BNDS.iter().enumerate() {
            let m: serde_json::Map<String, serde_json::Value> = OUTS.iter().enumerate().map(|(oi, o)| (o.to_string(), serde_json::json!(self.counts[bi][oi]))).collect();
            per.insert(b.to_string(), serde_json::Value::Object(m));
        }
        let tot: serde_json::Map<String, serde_json::Value> = OUTS.iter().enumerate().map(|(oi, o)| (o.to_string(), serde_json::json!(self.counts.iter().map(|r| r[oi]).sum::<u64>()))).collect();
        serde_json::json!({"mode": format!("{:?}", self.mode), "gate_ok": self.gate_ok(), "totals": tot, "by_boundary": per,
                           "ill_typed_by_prim": self.by_prim.iter().map(|(k, v)| serde_json::json!([k, v])).collect::<Vec<_>>(), "examples": self.examples})
    }
}

/// The guard's counts so far (all threads).
pub fn summary() -> Summary {
    let mut counts = [[0u64; NO]; NB];
    for b in 0..NB { for o in 0..NO { counts[b][o] = COUNTS[b * NO + o].load(Relaxed); } }
    let mut by_prim: Vec<(String, u64)> = BY_PRIM.lock().unwrap().as_ref().map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect()).unwrap_or_default();
    by_prim.sort();
    Summary { mode: mode(), counts, by_prim, examples: EXAMPLES.lock().unwrap().clone() }
}
