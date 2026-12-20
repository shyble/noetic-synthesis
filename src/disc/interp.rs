//! The interpreter (spec §3): `eval` in interpreter mode (`poc_dm_lang.evaluate`) or compiled mode
//! (`compile_expr`: no MAXLIST check on intermediate results), `apply_prim` (a primitive's `fn` on
//! evaluated arguments, as the search's vector evaluation calls it), the higher-order primitives
//! over any lambda, the two machines, and calls of library entries (`m2_lang.make_prim`).

use std::rc::Rc;

use super::lang::{state_sym, Arg, Head, LamKind, Node, Prim, Sym, Ty, SYM_A, SYM_H, SYM_S, SYM_SEQ};
use super::library::Library;
use super::value::*;
use super::cov::{cov, cov_t};
use super::guard;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `evaluate`: a list result over MAXLIST fails after every application.
    Interp,
    /// `compile_expr`: no intermediate MAXLIST check.
    Compiled,
    /// The body of an `fc` lambda in compiled mode (spec O11): the bound `_c` shadows the helper, so
    /// every application fails; variables, constants and `ite` (with its lazy branches) evaluate.
    CompiledFc,
}

/// An environment: variables bound to a value or to a failure (Python `None`). Lookup is from the
/// end, so pushed lambda variables shadow outer ones.
#[derive(Clone, Debug, Default)]
pub struct Env {
    pub vars: Vec<(Sym, Option<Value>)>,
}

impl Env {
    pub fn new() -> Env { Env { vars: Vec::with_capacity(8) } }
    pub fn from(vars: Vec<(Sym, Option<Value>)>) -> Env { Env { vars } }
    #[inline]
    pub fn get(&self, k: Sym) -> Option<&Value> {
        for (s, v) in self.vars.iter().rev() {
            if *s == k {
                return v.as_ref();
            }
        }
        None
    }
    pub fn set(&mut self, k: Sym, v: Option<Value>) {
        if let Some(slot) = self.vars.iter_mut().rev().find(|(s, _)| *s == k) {
            slot.1 = v;
        } else {
            self.vars.push((k, v));
        }
    }
}

/// `evaluate(e, env)` (mode Interp) or a compiled function (mode Compiled).
///
/// The common nodes (variables, constants, first-order primitive applications and `ite`) are
/// handled here; the others go to `eval_cold` and higher-order applications to `eval_ho`, which keeps
/// this recursive function's stack frame small.
pub fn eval(lib: &Library, n: &Node, env: &mut Env, mode: Mode) -> Option<Value> {
    let _scope = MemoScope::open(lib);
    ev(lib, n, env, mode)
}

/// The evaluator (`eval` without opening a memo scope).
fn ev(lib: &Library, n: &Node, env: &mut Env, mode: Mode) -> Option<Value> {
    match n {
        Node::Var(k) => { cov_t!(NODE_EVAL, 0 * 3 + mode as usize); env.get(*k).cloned() }
        Node::Const(v) => { cov_t!(NODE_EVAL, 1 * 3 + mode as usize); Some(v.clone()) }
        Node::App(Head::Prim(p), args) => {
            cov_t!(NODE_EVAL, 3 * 3 + mode as usize);
            let p = *p;
            cov_t!(PRIM_EVAL, p as usize * 3 + mode as usize);
            let kinds = p.args();
            if args.len() < kinds.len() {
                cov!("interp.eval.prim.too_few_args");
                return None;
            }
            if mode == Mode::CompiledFc && !matches!(p, Prim::IteI | Prim::IteS) {
                cov!("interp.eval.prim.compiled_fc_shadowed");
                return None;
            }
            match p {
                Prim::IteI | Prim::IteS => {
                    let Some(c) = ev(lib, &args[0], env, mode) else { cov!("interp.eval.ite.cond_failed"); return None };
                    if guard::on() { guard::ite_app(&c, gbnd(mode)); }
                    if c.truthy() { cov!("interp.eval.ite.then"); } else { cov!("interp.eval.ite.else"); }
                    return ev(lib, if c.truthy() { &args[1] } else { &args[2] }, env, mode);
                }
                _ => {}
            }
            let r = if p.is_ho() {
                // a failed value argument fails the node without an application
                eval_ho(lib, p, kinds, args, env, mode)?
            } else {
                macro_rules! arg {
                    ($i:expr) => { match ev(lib, &args[$i], env, mode) { Some(v) => v, None => { cov!("interp.eval.prim.arg_failed"); return None } } };
                }
                match kinds.len() {
                    1 => { let xs = [arg!(0)]; let r = apply_prim(p, &xs); if guard::on() { guard_fo(p, &xs, gbnd(mode), &r); } r }
                    2 => { let a = arg!(0); let xs = [a, arg!(1)]; let r = apply_prim(p, &xs); if guard::on() { guard_fo(p, &xs, gbnd(mode), &r); } r }
                    _ => { let a = arg!(0); let b = arg!(1); let xs = [a, b, arg!(2)]; let r = apply_prim(p, &xs); if guard::on() { guard_fo(p, &xs, gbnd(mode), &r); } r }
                }
            };
            let Some(r) = r else { cov!("interp.eval.prim.application_failed"); return None };
            list_cap(r, mode)
        }
        _ => eval_cold(lib, n, env, mode),
    }
}

/// A higher-order primitive application (`eval`'s `p.is_ho()` branch): None when a value argument
/// fails (no application), else the application's result.
#[inline(never)]
fn eval_ho(lib: &Library, p: Prim, kinds: &[Arg], args: &[Node], env: &mut Env, mode: Mode) -> Option<Option<Value>> {
    cov!("interp.eval.prim.higher_order");
    let mut vals: [Option<Value>; 3] = [None, None, None];
    for (i, k) in kinds.iter().enumerate() {
        if let Arg::V(_) = k {
            let Some(v) = ev(lib, &args[i], env, mode) else { cov!("interp.eval.ho.value_arg_failed"); return None };
            vals[i] = Some(v);
        }
    }
    let mut lam = |i: usize, xs: &[Value]| -> Option<Value> {
        let (Node::Lam(body), Arg::L(kind)) = (&args[i], kinds[i]) else { cov!("interp.eval.ho.lambda_arg_not_lam"); return None };
        let base = env.vars.len();
        for (s, x) in kind.vars().iter().zip(xs) {
            env.vars.push((*s, Some(x.clone())));
        }
        let m = if kind == LamKind::Fc && mode != Mode::Interp { cov!("interp.eval.ho.fc_lambda_compiled_fc"); Mode::CompiledFc } else { mode };
        let r = ev(lib, body, env, m);
        env.vars.truncate(base);
        r
    };
    let r = apply_ho(p, &vals[..kinds.len()], &mut lam);
    if guard::on() { guard::prim_app(p, &[vals[0].as_ref(), vals[1].as_ref(), vals[2].as_ref()][..kinds.len()], gbnd(mode), r.is_none()); }
    Some(r)
}

/// The less frequent nodes of `eval`: lambdas and failures, token calls, the machines, tables and
/// thresholds.
#[inline(never)]
fn eval_cold(lib: &Library, n: &Node, env: &mut Env, mode: Mode) -> Option<Value> {
    match n {
        Node::Var(_) | Node::Const(_) | Node::App(Head::Prim(_), _) => ev(lib, n, env, mode),
        Node::Lam(_) | Node::Fail(_) => { cov_t!(NODE_EVAL, 2 * 3 + mode as usize); None }
        Node::App(Head::Tok(t), args) => {
            cov_t!(NODE_EVAL, 4 * 3 + mode as usize);
            if mode == Mode::CompiledFc {
                cov!("interp.eval.tok.compiled_fc_shadowed");
                return None;
            }
            let e = &lib.entries[*t as usize];
            let k = e.params.len();
            if args.len() < k {
                cov!("interp.eval.tok.too_few_args");
                return None;
            }
            let mut vals: [Option<Value>; 3] = [None, None, None];
            for i in 0..k {
                let Some(v) = ev(lib, &args[i], env, mode) else { cov!("interp.eval.tok.arg_failed"); return None };
                vals[i] = Some(v);
            }
            if mode == Mode::Interp {
                spy_record(*t, &vals[..k]);
            }
            let Some(r) = call_tok(lib, *t, vals, k) else { cov!("interp.eval.tok.call_failed"); return None };
            list_cap(r, mode)
        }
        Node::ScanVis { init, upd } => {
            cov_t!(NODE_EVAL, 5 * 3 + mode as usize);
            let Some(seq) = env.get(SYM_SEQ) else { cov!("interp.eval.scan_vis.no_seq"); return None };
            let seq = seq.clone();
            run_vis(lib, init, upd, &seq, mode)
        }
        Node::ScanHid { init, next, out, table, final_, .. } => {
            cov_t!(NODE_EVAL, 6 * 3 + mode as usize);
            let Some(seq) = env.get(SYM_SEQ) else { cov!("interp.eval.scan_hid.no_seq"); return None };
            let seq = seq.clone();
            run_hid(lib, init, next, out.as_deref(), table, *final_, &seq, mode)
        }
        Node::Table(key, tab) => {
            cov_t!(NODE_EVAL, 7 * 3 + mode as usize);
            let Some(k) = ev(lib, key, env, mode) else { cov!("interp.eval.table.key_failed"); return None };
            let r = tab.iter().find(|(kk, _)| py_eq(kk, &k)).map(|(_, v)| v.clone());
            if r.is_some() { cov!("interp.eval.table.hit"); } else { cov!("interp.eval.table.miss"); }
            r
        }
        Node::Thresh(f, lo, hi, a, b) => {
            cov_t!(NODE_EVAL, 8 * 3 + mode as usize);
            let Some(v) = ev(lib, f, env, mode) else { cov!("interp.eval.thresh.f_failed"); return None };
            let (Some(lo), Some(hi), Some(x)) = (lo.as_int(), hi.as_int(), v.as_int()) else { cov!("interp.eval.thresh.not_int"); return None };
            if hi != lo + 1 && lo <= x && x < hi {
                cov!("interp.eval.thresh.in_gap");
                return None;
            }
            if x <= lo { cov!("interp.eval.thresh.low"); } else { cov!("interp.eval.thresh.high"); }
            ev(lib, if x <= lo { a } else { b }, env, mode)
        }
    }
}

/// The guard's frame for an application in `mode`.
#[inline]
fn gbnd(mode: Mode) -> guard::Bnd {
    if mode == Mode::Interp { guard::Bnd::Interp } else { guard::Bnd::Compiled }
}

/// Count a first-order primitive application with the guard (`xs` its evaluated arguments).
#[inline(never)]
pub fn guard_fo(p: Prim, xs: &[Value], b: guard::Bnd, r: &Option<Value>) -> guard::Out {
    let v: [Option<&Value>; 3] = [xs.first(), xs.get(1), xs.get(2)];
    guard::prim_app(p, &v[..xs.len()], b, r.is_none())
}

#[inline]
fn list_cap(r: Value, mode: Mode) -> Option<Value> {
    if mode == Mode::Interp {
        if let Value::List(l) = &r {
            if l.len() > MAXLIST {
                cov!("interp.list_cap.over_maxlist");
                return None;
            }
        }
    }
    Some(r)
}

thread_local! {
    static SPY: std::cell::RefCell<Option<(u32, Vec<Vec<Option<Value>>>)>> = const { std::cell::RefCell::new(None) };
    /// Whether a spy is installed on this thread.
    static SPY_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Environment buffers reused by entry calls and lambda bodies (no allocation per call).
    static ENV_POOL: std::cell::RefCell<Vec<Vec<(Sym, Option<Value>)>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Spies installed on any thread: while none is, a token call reads no thread-local state.
static SPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a token spy is installed on this thread.
#[inline]
pub fn spy_on() -> bool { SPIES.load(std::sync::atomic::Ordering::Relaxed) != 0 && SPY_ON.with(|s| s.get()) }

#[inline]
fn spy_record(t: u32, args: &[Option<Value>]) {
    if !spy_on() { return; }
    SPY.with(|s| if let Some((tok, calls)) = s.borrow_mut().as_mut() { if *tok == t { calls.push(args.to_vec()); } });
}

/// An empty environment from the pool (its buffer kept from an earlier call).
#[inline]
pub fn env_take() -> Env {
    Env { vars: ENV_POOL.with(|p| p.borrow_mut().pop()).unwrap_or_else(|| Vec::with_capacity(8)) }
}

/// Return an environment's buffer to the pool, its values dropped first.
#[inline]
pub fn env_give(mut e: Env) {
    e.vars.clear();
    ENV_POOL.with(|p| { let mut p = p.borrow_mut(); if p.len() < 256 { p.push(e.vars); } });
}

/// `m2_solve.token_args`'s spy: run `f` while recording the arguments of every application of
/// token `t` that the tree interpreter reaches (Python replaces `PRIMS[t].fn` for one `evaluate`:
/// compiled token bodies call the helper they captured at install and are not seen).
pub fn with_token_spy<R>(t: u32, f: impl FnOnce() -> R) -> (R, Vec<Vec<Option<Value>>>) {
    /// Restores the spy state (and the memo an open scope had) on return and on unwind.
    struct Restore { prev: Option<Option<(u32, Vec<Vec<Option<Value>>>)>>, prev_on: bool, memo: MemoSuspend }
    impl Drop for Restore {
        fn drop(&mut self) {
            SPIES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            SPY_ON.with(|s| s.set(self.prev_on));
            if let Some(p) = self.prev.take() { SPY.with(|s| *s.borrow_mut() = p); }
            let _ = &self.memo;
        }
    }
    let prev = SPY.with(|s| s.borrow_mut().replace((t, Vec::new())));
    let prev_on = SPY_ON.with(|s| s.replace(true));
    SPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // a scope opened before the spy keeps no memo while the spy runs (the spy sees every call)
    let mut g = Restore { prev: Some(prev), prev_on, memo: MemoSuspend::new() };
    let r = f();
    let calls = SPY.with(|s| s.borrow_mut().take()).map(|x| x.1).unwrap_or_default();
    if let Some(p) = g.prev.take() { SPY.with(|s| *s.borrow_mut() = p); }
    drop(g);
    (r, calls)
}

/// Call a library entry with evaluated arguments (`make_prim`'s `fn`, spec §4.2). An argument may
/// be a failure, as when Python calls `fn(*args)` directly with `None`.
pub fn call_entry(lib: &Library, t: u32, args: &[Option<Value>]) -> Option<Value> {
    if args.len() > 3 {
        // more than three arguments (no entry has more parameters): the general form
        return call_entry_slice(lib, t, args);
    }
    let mut a: [Option<Value>; 3] = [None, None, None];
    for (i, x) in args.iter().enumerate() {
        a[i] = x.clone();
    }
    call_entry_owned(lib, t, a, args.len())
}

/// `call_entry` on owned arguments (the first `k` of `args`), which move into the body's environment.
pub fn call_entry_owned(lib: &Library, t: u32, args: [Option<Value>; 3], k: usize) -> Option<Value> {
    let _scope = MemoScope::open(lib);
    call_entry_raw(lib, t, args, k)
}

/// `call_entry_owned` for a caller that applies entries to many argument tuples inside a memo scope
/// it opened (`MemoScope::open`, the bank's growth): a repeated tuple comes from the memo. Outside a
/// usable scope it is `call_entry_owned`.
#[inline]
pub fn call_entry_memo(lib: &Library, t: u32, args: [Option<Value>; 3], k: usize) -> Option<Value> {
    if memo_usable(lib) { call_tok(lib, t, args, k) } else { call_entry_owned(lib, t, args, k) }
}

/// A token application inside an evaluation: from the memo when its scope is usable.
#[inline]
fn call_tok(lib: &Library, t: u32, args: [Option<Value>; 3], k: usize) -> Option<Value> {
    if !lib.heavy.get(t as usize).copied().unwrap_or(false) || !memo_usable(lib) || guard::on() || spy_on() {
        return call_entry_raw(lib, t, args, k);
    }
    let key = MKey::new(t, args, k);
    if let Some(r) = MEMO.with(|m| m.borrow().map.get(&key).cloned()) {
        return r;
    }
    let r = call_entry_raw(lib, t, key.a.clone(), k);
    MEMO.with(|m| { let mut m = m.borrow_mut(); if m.map.len() < MEMO_CAP { m.map.insert(key, r.clone()); } });
    r
}

fn call_entry_raw(lib: &Library, t: u32, args: [Option<Value>; 3], k: usize) -> Option<Value> {
    let e = &lib.entries[t as usize];
    if guard::on() { guard::token_app(&e.token, &e.params, &args[..k]); }
    let mut env = env_take();
    let seq = e.seq_hole.map(|si| if si < k { args[si].clone() } else { None });
    for (i, a) in args.into_iter().take(k).enumerate() {
        env.vars.push((SYM_H[i], a));
    }
    let r = entry_body(lib, e, &mut env, seq);
    env_give(env);
    r
}

fn call_entry_slice(lib: &Library, t: u32, args: &[Option<Value>]) -> Option<Value> {
    let _scope = MemoScope::open(lib);
    let e = &lib.entries[t as usize];
    if guard::on() { guard::token_app(&e.token, &e.params, args); }
    let mut env = env_take();
    for (i, a) in args.iter().enumerate() {
        env.vars.push((SYM_H[i], a.clone()));
    }
    let seq = e.seq_hole.map(|si| args.get(si).cloned().flatten());
    let r = entry_body(lib, e, &mut env, seq);
    env_give(env);
    r
}

/// An entry's body on its bound parameters (`seq`: the sequence hole's argument, when the entry has one).
#[inline]
fn entry_body(lib: &Library, e: &super::library::Entry, env: &mut Env, seq: Option<Option<Value>>) -> Option<Value> {
    let mode = if e.compiled { cov!("interp.call_entry.compiled"); Mode::Compiled } else { cov!("interp.call_entry.interpreted"); Mode::Interp };
    if let Some(sv) = seq {
        cov!("interp.call_entry.seq_hole");
        env.vars.push((SYM_SEQ, sv));
    }
    let r = ev(lib, &e.body, env, mode);
    // make_prim's fn catches every exception: an escape pending from a compiled body ends here
    if guard::on() { guard::clear_pending(); }
    let Some(r) = r else { cov!("interp.call_entry.body_failed"); return None };
    match &r {
        Value::List(l) if l.len() > MAXLIST => { cov!("interp.call_entry.over_maxlist"); None }
        Value::Bool(_) if e.ret == Some(Ty::Int) => { cov!("interp.call_entry.bool_for_int"); None }
        _ => { cov!("interp.call_entry.value"); Some(r) }
    }
}

// --------------------------------------------------------------------------------------- the entry-call memo
/// The memo of entry calls within one evaluation. An entry call is a pure function of the library,
/// the token and the argument values (its body runs in a fresh environment of its parameters), so a
/// repeated call inside one evaluation returns the value of the first. A scope is one evaluation: a
/// public `eval` or `call_entry` called from outside the interpreter; nested calls share it, and the
/// memo is emptied when it closes. The memo is not used while the type guard is on or a token spy is
/// installed (both count every application) or when the build counts code paths (`disc_cov`), so
/// every counter is the same as without it. Keys compare strictly (`Value::same`: int and bool,
/// list and tuple kept apart; a list or tuple argument matches only the same shared value, which the
/// key holds). Only entries whose evaluation costs more than a lookup are kept (`Library::heavy`). At
/// most `MEMO_CAP` calls are kept per scope; beyond that calls are made without being stored.
pub const MEMO_CAP: usize = 1 << 16;

struct Memo {
    depth: u32,
    lib: usize,
    usable: bool,
    map: std::collections::HashMap<MKey, Option<Value>, std::hash::BuildHasherDefault<KeyHash>>,
}

thread_local! {
    static MEMO: std::cell::RefCell<Memo> = std::cell::RefCell::new(Memo { depth: 0, lib: 0, usable: false, map: Default::default() });
    /// The open scope's library and whether its memo is usable (read on every token call).
    static MEMO_LIB: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the open scope's memo serves calls of `lib`.
#[inline]
fn memo_usable(lib: &Library) -> bool { MEMO_LIB.with(|c| c.get()) == lib as *const Library as usize }

/// An open memo scope (the outermost evaluation on this thread), tied to the library it serves;
/// closed on drop.
pub(crate) struct MemoScope<'a> { outer: bool, _lib: std::marker::PhantomData<&'a Library> }

impl<'a> MemoScope<'a> {
    #[inline]
    pub(crate) fn open(lib: &'a Library) -> MemoScope<'a> {
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            m.depth += 1;
            if m.depth > 1 {
                return MemoScope { outer: false, _lib: std::marker::PhantomData };
            }
            m.lib = lib as *const Library as usize;
            m.usable = !super::cov::ENABLED && !guard::on() && !spy_on() && !MEMO_OFF.with(|c| c.get());
            MEMO_LIB.with(|c| c.set(if m.usable { m.lib } else { 0 }));
            MemoScope { outer: true, _lib: std::marker::PhantomData }
        })
    }
}

thread_local! {
    /// The memo-off switch (`with_memo_off`).
    static MEMO_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive: the open scope's memo (if any) is not used; restored on drop (also on unwind).
struct MemoSuspend { lib: usize }
impl MemoSuspend {
    fn new() -> MemoSuspend { MemoSuspend { lib: MEMO_LIB.with(|c| c.replace(0)) } }
}
impl Drop for MemoSuspend {
    fn drop(&mut self) { MEMO_LIB.with(|c| c.set(self.lib)); }
}

/// Run `f` with the entry-call memo off on this thread (scopes opened inside keep no memo, and an
/// open scope's memo is not used): the comparison switch of the memo-on/off tests. Results are the
/// same either way; only time differs.
#[doc(hidden)]
pub fn with_memo_off<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool, #[allow(dead_code)] MemoSuspend);
    impl Drop for Restore { fn drop(&mut self) { MEMO_OFF.with(|c| c.set(self.0)); } }
    let _r = Restore(MEMO_OFF.with(|c| c.replace(true)), MemoSuspend::new());
    f()
}

impl Drop for MemoScope<'_> {
    #[inline]
    fn drop(&mut self) {
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            m.depth -= 1;
            if self.outer {
                MEMO_LIB.with(|c| c.set(0));
                if !m.map.is_empty() {
                    m.map.clear();
                }
            }
        });
    }
}

/// A memo key: the token and its arguments, with the hash computed once.
struct MKey { t: u32, k: u8, a: [Option<Value>; 3], h: u64 }

impl MKey {
    fn new(t: u32, a: [Option<Value>; 3], k: usize) -> MKey {
        let mut h = mix(0x9e37_79b9_7f4a_7c15, t as u64 ^ ((k as u64) << 32));
        for x in a.iter().take(k) {
            h = mix(h, x.as_ref().map_or(0x5bd1_e995, val_hash));
        }
        MKey { t, k: k as u8, a, h }
    }
}

impl PartialEq for MKey {
    fn eq(&self, o: &MKey) -> bool {
        self.h == o.h && self.t == o.t && self.k == o.k
            && self.a.iter().zip(o.a.iter()).take(self.k as usize).all(|(x, y)| match (x, y) {
                (None, None) => true,
                (Some(x), Some(y)) => same_key(x, y),
                _ => false,
            })
    }
}
impl Eq for MKey {}
impl std::hash::Hash for MKey {
    fn hash<H: std::hash::Hasher>(&self, s: &mut H) { s.write_u64(self.h); }
}

/// The hasher of memo keys (the key's own hash, passed through).
#[derive(Default)]
struct KeyHash(u64);
impl std::hash::Hasher for KeyHash {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, b: &[u8]) { for x in b { self.0 = mix(self.0, *x as u64); } }
    fn write_u64(&mut self, x: u64) { self.0 = x; }
}

#[inline]
fn mix(h: u64, x: u64) -> u64 { (h.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95) }

/// A key argument's hash, consistent with `same_key`: ints, bools and strs by value, lists and
/// tuples by their shared storage.
fn val_hash(v: &Value) -> u64 {
    match v {
        Value::Int(i) => mix(1, *i as u64),
        Value::Bool(b) => mix(2, *b as u64),
        Value::Str(s) => s.bytes().fold(mix(3, s.len() as u64), |h, b| mix(h, b as u64)),
        Value::List(l) => mix(4, Rc::as_ptr(l) as usize as u64),
        Value::Tuple(l) => mix(5, Rc::as_ptr(l) as usize as u64),
    }
}

/// Key equality: `Value::same` for ints, bools and strs; a list or tuple equals only the same shared
/// value (equal storage has equal contents, so a match is always `same`; an equal copy elsewhere is a
/// miss, never a wrong hit). The key holds its arguments, so their storage is not reused while kept.
fn same_key(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => Rc::ptr_eq(x, y),
        _ => a.same(b),
    }
}

/// `run_vis`: a visible-state machine over `seq` (spec §3.5).
pub fn run_vis(lib: &Library, init: &[Value], upd: &[(Value, Vec<Node>)], seq: &Value, mode: Mode) -> Option<Value> {
    let Some(items) = seq.elems() else { cov!("interp.run_vis.seq_not_iterable"); return None };
    cov!("interp.run_vis.run");
    let mut st: Rc<Vec<Value>> = Rc::new(init.to_vec());
    let mut out = Vec::with_capacity(items.len());
    let mut env = Env::new();
    for a in items.iter() {
        let Some(row) = dict_get_last_row(upd, a) else { cov!("interp.run_vis.no_row"); return None };
        env.vars.clear();
        for (i, v) in st.iter().enumerate() {
            env.vars.push((state_sym(i), Some(v.clone())));
        }
        let mut new = Vec::with_capacity(row.len());
        for x in row.iter() {
            let Some(v) = ev(lib, x, &mut env, mode) else { cov!("interp.run_vis.update_failed"); return None };
            new.push(v);
        }
        st = Rc::new(new);
        out.push(Value::Tuple(st.clone()));
    }
    Some(Value::list(out))
}

fn dict_get_last_row<'a>(upd: &'a [(Value, Vec<Node>)], a: &Value) -> Option<&'a Vec<Node>> {
    if matches!(a, Value::List(_)) {
        cov!("interp.run_vis.unhashable_action");
        return None;
    }
    upd.iter().rev().find(|(k, _)| py_eq(k, a)).map(|(_, r)| r)
}

/// `run_hid`: a hidden-register (Mealy) machine over `seq` (spec §3.5).
#[allow(clippy::too_many_arguments)]
pub fn run_hid(lib: &Library, init: &Value, next: &Node, out: Option<&Node>, table: &[(Value, Value)], final_: bool,
               seq: &Value, mode: Mode) -> Option<Value> {
    let Some(items) = seq.elems() else { cov!("interp.run_hid.seq_not_iterable"); return None };
    cov!("interp.run_hid.run");
    let mut s = init.clone();
    let mut outs = Vec::with_capacity(items.len());
    let mut env = Env::new();
    for a in items.iter() {
        env.vars.clear();
        env.vars.push((SYM_S, Some(s.clone())));
        env.vars.push((SYM_A, Some(a.clone())));
        let o = match out {
            None => { cov!("interp.run_hid.no_out"); None }
            Some(o) => { cov!("interp.run_hid.out"); Some(ev(lib, o, &mut env, mode)) }
        };
        let Some(s2) = ev(lib, next, &mut env, mode) else { cov!("interp.run_hid.next_failed"); return None };
        let Some(x) = s2.as_int() else { cov!("interp.run_hid.state_not_int"); return None };
        if !(-BIG..=BIG).contains(&x) {
            cov!("interp.run_hid.state_over_big");
            return None;
        }
        let mut o = match o { None => s2.clone(), Some(o) => { let Some(o) = o else { cov!("interp.run_hid.out_failed"); return None }; o } };
        if !table.is_empty() {
            cov!("interp.run_hid.table");
            match dict_get_last(table, &o) {
                Err(()) => { cov!("interp.run_hid.table_unhashable"); return None }
                Ok(None) => { cov!("interp.run_hid.table_miss"); return None }
                Ok(Some(v)) => o = v.clone(),
            }
        }
        outs.push(o);
        s = s2;
    }
    if final_ {
        if items.is_empty() {
            cov!("interp.run_hid.final_empty");
            return None;
        }
        cov!("interp.run_hid.final");
        return outs.pop();
    }
    Some(Value::list(outs))
}

// --------------------------------------------------------------------------------------- primitives
#[inline]
fn cap(v: i128) -> Option<Value> {
    if (-(BIG as i128)..=(BIG as i128)).contains(&v) { Some(Value::Int(v as i64)) } else { cov!("prim.cap.out_of_range"); None }
}

fn floordiv(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    Some(if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q })
}

fn pymod(a: i64, b: i64) -> Option<i64> {
    let r = a.checked_rem(b)?;
    Some(if r != 0 && ((r < 0) != (b < 0)) { r + b } else { r })
}

fn s_cap(s: String) -> Option<Value> {
    if char_len(&s) <= MAXSTR { Some(Value::str(&s)) } else { cov!("prim.s_cap.over_maxstr"); None }
}

fn len_of(v: &Value) -> Option<i64> {
    Some(match v {
        Value::Str(s) => char_len(s) as i64,
        Value::List(l) | Value::Tuple(l) => l.len() as i64,
        _ => return None,
    })
}

fn bool_v(b: bool) -> Option<Value> { Some(Value::Bool(b)) }

fn index(l: &Value, i: &Value) -> Option<Value> {
    let l = l.as_list()?;
    let i = i.as_int()?;
    if 0 <= i && (i as usize) < l.len() { Some(l[i as usize].clone()) } else { None }
}

/// The function of a first-order primitive on evaluated arguments (`p.fn`); `ite_*` here is
/// `p_ite` (strict in both branches, as the vector evaluation uses it).
pub fn apply_prim(p: Prim, a: &[Value]) -> Option<Value> {
    let r = apply_prim_raw(p, a);
    cov_t!(PRIM_OUT, p as usize * 2 + r.is_none() as usize);
    r
}

fn apply_prim_raw(p: Prim, a: &[Value]) -> Option<Value> {
    use Prim::*;
    match p {
        Add => cap(a[0].as_int()? as i128 + a[1].as_int()? as i128),
        Sub => cap(a[0].as_int()? as i128 - a[1].as_int()? as i128),
        Mul => cap(a[0].as_int()? as i128 * a[1].as_int()? as i128),
        Div => {
            let (x, y) = (a[0].as_int()?, a[1].as_int()?);
            if y == 0 { cov!("prim.div.by_zero"); None } else { Some(Value::Int(floordiv(x, y)?)) }
        }
        Mod => {
            let (x, y) = (a[0].as_int()?, a[1].as_int()?);
            if y == 0 { cov!("prim.mod.by_zero"); None } else { Some(Value::Int(pymod(x, y)?)) }
        }
        Neg => Some(Value::Int(a[0].as_int()?.checked_neg()?)),
        Abs => Some(Value::Int(a[0].as_int()?.checked_abs()?)),
        Min2 => Some(if py_cmp(&a[0], &a[1])?.is_le() { a[0].clone() } else { a[1].clone() }),
        Max2 => Some(if py_cmp(&a[0], &a[1])?.is_ge() { a[0].clone() } else { a[1].clone() }),
        Revd => {
            let x = a[0].as_int()?;
            let r: String = x.unsigned_abs().to_string().chars().rev().collect();
            let Ok(r) = r.parse::<i64>() else { cov!("prim.revd.over_i64"); return None };
            Some(Value::Int(if x < 0 { -r } else { r }))
        }
        Dsum => Some(Value::Int(a[0].as_int()?.unsigned_abs().to_string().bytes().map(|d| (d - b'0') as i64).sum())),
        IteI | IteS => Some(if a[0].truthy() { a[1].clone() } else { a[2].clone() }),
        LenS | LenL | LenT => Some(Value::Int(len_of(&a[0])?)),
        Apos => {
            let s = a[0].as_str()?;
            let c = s.chars().next()?;
            match c {
                'a'..='z' => { cov!("prim.apos.lower"); Some(Value::Int(c as i64 - 97)) }
                'A'..='Z' => { cov!("prim.apos.upper"); Some(Value::Int(c as i64 - 65)) }
                _ => { cov!("prim.apos.not_letter"); None }
            }
        }
        CountS => {
            let (s, t) = (a[0].as_str()?, a[1].as_str()?);
            if t.is_empty() { cov!("prim.count_s.empty_needle"); None } else { Some(Value::Int(s.matches(t).count() as i64)) }
        }
        SumL => {
            let mut t: i128 = 0;
            for x in a[0].as_list()?.iter() {
                t += x.as_int()? as i128;
            }
            cap(t)
        }
        MaxL | MinL => {
            let l = a[0].as_list()?;
            let mut it = l.iter();
            let mut best = it.next()?;
            for x in it {
                let o = py_cmp(x, best)?;
                if (p == MaxL && o.is_gt()) || (p == MinL && o.is_lt()) {
                    best = x;
                }
            }
            Some(best.clone())
        }
        HeadL => a[0].as_list()?.first().cloned(),
        LastL => a[0].as_list()?.last().cloned(),
        CountL => Some(Value::Int(a[0].as_list()?.iter().filter(|x| py_eq(x, &a[1])).count() as i64)),
        NthL | NthT => index(&a[0], &a[1]),
        Lt => bool_v(py_cmp(&a[0], &a[1])?.is_lt()),
        Le => bool_v(py_cmp(&a[0], &a[1])?.is_le()),
        EqI | EqS => bool_v(py_eq(&a[0], &a[1])),
        Even => bool_v(pymod(a[0].as_int()?, 2)? == 0),
        Not => bool_v(!a[0].truthy()),
        And => Some(if !a[0].truthy() { a[0].clone() } else { a[1].clone() }),
        Or => Some(if a[0].truthy() { a[0].clone() } else { a[1].clone() }),
        Xor => bool_v(!py_eq(&a[0], &a[1])),
        Vowel => {
            let s = a[0].as_str()?;
            bool_v(s.chars().next().is_some_and(|c| "aeiouAEIOU".contains(c)))
        }
        Has => {
            let (s, t) = (a[0].as_str()?, a[1].as_str()?);
            if t.is_empty() { cov!("prim.has.empty_needle"); None } else { bool_v(s.contains(t)) }
        }
        Cat => {
            let (x, y) = (a[0].as_str()?, a[1].as_str()?);
            if char_len(x) + char_len(y) > MAXSTR { cov!("prim.cat.over_maxstr"); return None; }
            let mut s = String::with_capacity(x.len() + y.len());
            s.push_str(x);
            s.push_str(y);
            Some(Value::str(&s))
        }
        Headc | Tailc | Lastc | Initc => {
            let s = a[0].as_str()?;
            if s.is_empty() { cov!("prim.char_op.empty"); return None; }
            let n = char_len(s);
            let r = match p { Headc => char_slice(s, 0, 1), Tailc => char_slice(s, 1, n), Lastc => char_slice(s, n - 1, n), _ => char_slice(s, 0, n - 1) };
            Some(Value::str(r))
        }
        Revs => Some(Value::str(&a[0].as_str()?.chars().rev().collect::<String>())),
        Sorts => {
            let mut c: Vec<char> = a[0].as_str()?.chars().collect();
            c.sort();
            Some(Value::str(&c.into_iter().collect::<String>()))
        }
        Upper => Some(Value::str(&a[0].as_str()?.to_uppercase())),
        Take | Drop => {
            let (s, k) = (a[0].as_str()?, a[1].as_int()?);
            if !(0..=MAXSTR as i64).contains(&k) { cov!("prim.take_drop.k_out_of_range"); return None; }
            let n = char_len(s);
            let k = (k as usize).min(n);
            Some(Value::str(if p == Take { char_slice(s, 0, k) } else { char_slice(s, k, n) }))
        }
        Replace => {
            let (s, x, y) = (a[0].as_str()?, a[1].as_str()?, a[2].as_str()?);
            if x.is_empty() { cov!("prim.replace.empty_pattern"); None } else { s_cap(s.replace(x, y)) }
        }
        Shift => {
            let s = a[0].as_str()?;
            // Python reads k only at an ASCII letter
            let k26 = if s.chars().any(|c| c.is_ascii_alphabetic()) { cov!("prim.shift.has_letter"); pymod(a[1].as_int()?, 26)? } else { cov!("prim.shift.no_letter"); 0 };
            let r: String = s.chars().map(|c| match c {
                'a'..='z' => (((c as i64 - 97 + k26) % 26) as u8 + 97) as char,
                'A'..='Z' => (((c as i64 - 65 + k26) % 26) as u8 + 65) as char,
                c => c,
            }).collect();
            Some(Value::str(&r))
        }
        Tostr => match &a[0] {
            Value::Int(i) => { cov!("prim.tostr.int"); Some(Value::str(&i.to_string())) }
            Value::Bool(b) => { cov!("prim.tostr.bool"); Some(Value::str(if *b { "True" } else { "False" })) }
            Value::Str(_) => { cov!("prim.tostr.str"); Some(a[0].clone()) }
            v => { cov!("prim.tostr.list_or_tuple"); Some(Value::str(&v.to_lit().py_repr())) }       // str(list) is its repr
        },
        JoinT => {
            let (l, sep) = (a[0].as_list()?, a[1].as_str()?);
            let mut s = String::new();
            for (i, x) in l.iter().enumerate() {
                if i > 0 { s.push_str(sep); }
                s.push_str(x.as_str()?);
            }
            s_cap(s)
        }
        RevL | RevT => {
            let l = a[0].as_list()?;
            Some(Value::list(l.iter().rev().cloned().collect()))
        }
        SortL => {
            let l = a[0].as_list()?;
            let mut v: Vec<Value> = l.as_ref().clone();
            // Python's sorted raises TypeError on incomparable elements: check every element against the
            // first (and every pair the sort compares) before accepting the result
            if v.iter().skip(1).any(|x| py_cmp(&v[0], x).is_none()) { cov!("prim.sort_l.incomparable_first"); return None; }
            let mut bad = false;
            v.sort_by(|x, y| py_cmp(x, y).unwrap_or_else(|| { bad = true; std::cmp::Ordering::Equal }));
            if bad { cov!("prim.sort_l.incomparable_pair"); None } else { Some(Value::list(v)) }
        }
        TakeL | DropL => {
            let (l, k) = (a[0].as_list()?, a[1].as_int()?);
            if k < 0 { cov!("prim.take_drop_l.negative_k"); return None; }
            let k = (k as usize).min(l.len());
            Some(Value::list(if p == TakeL { l[..k].to_vec() } else { l[k..].to_vec() }))
        }
        IterCount | IterFinal | FoldL | MapC | MapL | FilterL | ScanL => { cov!("prim.apply_prim.higher_order_called_first_order"); None }
    }
}

/// A higher-order primitive. `vals[i]` holds the evaluated value arguments (None in lambda
/// positions); `lam(i, xs)` applies the lambda in argument position `i` to its bound values (in the
/// kind's variable order: `v`; `s, a`; `c`).
pub fn apply_ho(p: Prim, vals: &[Option<Value>], lam: &mut dyn FnMut(usize, &[Value]) -> Option<Value>) -> Option<Value> {
    let r = apply_ho_raw(p, vals, lam);
    cov_t!(PRIM_OUT, p as usize * 2 + r.is_none() as usize);
    r
}

fn apply_ho_raw(p: Prim, vals: &[Option<Value>], lam: &mut dyn FnMut(usize, &[Value]) -> Option<Value>) -> Option<Value> {
    use Prim::*;
    match p {
        IterCount | IterFinal => {
            let Some(mut v) = vals[2].clone() else { cov!("ho.iter.no_init"); return None };
            let mut n: i64 = 0;
            loop {
                let Some(c) = lam(1, std::slice::from_ref(&v)) else { cov!("ho.iter.stop_failed"); return None };
                if c.truthy() {
                    cov!("ho.iter.stopped");
                    return Some(if p == IterCount { Value::Int(n) } else { v });
                }
                let Some(nv) = lam(0, std::slice::from_ref(&v)) else { cov!("ho.iter.step_failed"); return None };
                v = nv;
                n += 1;
                if n > MAXITER {
                    cov!("ho.iter.over_maxiter");
                    return None;
                }
                let Some(x) = v.as_int() else { cov!("ho.iter.not_int"); return None };
                if !(-BIG..=BIG).contains(&x) {
                    cov!("ho.iter.over_big");
                    return None;
                }
            }
        }
        FoldL | ScanL => {
            let Some(mut s) = vals[1].clone() else { cov!("ho.fold.no_init"); return None };
            let Some(l) = vals[2].as_ref().and_then(|v| v.elems()) else { cov!("ho.fold.not_iterable"); return None };
            let mut out = Vec::new();
            for a in l.iter() {
                let Some(ns) = lam(0, &[s, a.clone()]) else { cov!("ho.fold.step_failed"); return None };
                s = ns;
                if p == ScanL {
                    out.push(s.clone());
                }
            }
            cov!("ho.fold.done");
            Some(if p == FoldL { s } else { Value::list(out) })
        }
        MapL => {
            let Some(l) = vals[1].as_ref().and_then(|v| v.elems()) else { cov!("ho.map_l.not_iterable"); return None };
            let mut out = Vec::with_capacity(l.len());
            for a in l.iter() {
                let Some(r) = lam(0, std::slice::from_ref(a)) else { cov!("ho.map_l.elem_failed"); return None };
                out.push(r);
            }
            cov!("ho.map_l.done");
            Some(Value::list(out))
        }
        FilterL => {
            let Some(l) = vals[1].as_ref().and_then(|v| v.elems()) else { cov!("ho.filter_l.not_iterable"); return None };
            let mut out = Vec::new();
            for a in l.iter() {
                let Some(r) = lam(0, std::slice::from_ref(a)) else { cov!("ho.filter_l.pred_failed"); return None };
                if r.truthy() {
                    cov!("ho.filter_l.keep");
                    out.push(a.clone());
                } else {
                    cov!("ho.filter_l.drop");
                }
            }
            Some(Value::list(out))
        }
        MapC => {
            let Some(l) = vals[1].as_ref().and_then(|v| v.elems()) else { cov!("ho.map_c.not_iterable"); return None };
            let mut s = String::new();
            for c in l.iter() {
                let Some(r) = lam(0, std::slice::from_ref(c)) else { cov!("ho.map_c.char_failed"); return None };
                let Some(rs) = r.as_str() else { cov!("ho.map_c.not_str"); return None };
                s.push_str(rs);
            }
            s_cap(s)
        }
        _ => { cov!("ho.apply_ho.first_order_called"); None }
    }
}

/// The lambda kind of a primitive's argument position, if any.
pub fn lam_kind(p: Prim, i: usize) -> Option<LamKind> {
    match p.args().get(i) { Some(Arg::L(k)) => Some(*k), _ => None }
}
