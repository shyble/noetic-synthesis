//! The M2 deciding layer (phase 4): `m2_solve.py` at m2v2 8d905d46, ported as it stands, with a v1
//! variant (the v1 + H5 engine's `m2_solve`) and the H7 switch (step 2, off by default).
//!
//! What is here: the solve (`solve`), the probing loop (`live_loop`: first probe, the EIG round,
//! scope probes by mutual information, confirmations at `exception_cover_pick`, the repeat check,
//! the stop rule), design S around the loop (`prov_commit`, `reuse_severity`, `substitutes`,
//! `body_weight`, region abstention, the confidence cap), L3 (`l3_merge`: the carried pool, refits,
//! retention, cap drops) with H7 behind `Cfg::h7`, the answer (`program_answer`, `verify`,
//! `surviving_rivals`, `out_of_range`) and the record. Perception, the pool and the worlds are in
//! `percept` / `worlds`; the library, provisional entries and admission in `store`,
//! `provisional`, `abstraction`; the run sequence in `m2run`.
//!
//! Every iteration order, tie and float accumulation follows spec §13; Python's built-in `sum`
//! is `pyrt::fsum`, `+=` loops stay plain additions.

use std::collections::HashMap;
use std::rc::Rc;

use super::bank::{Bank, BankArgs, Bud, Ex, Lang, NoCb};
use super::driver::show;
use super::interp::{eval, with_token_spy, Env, Mode};
use super::lang::{sym, LamKind, Node, Ty};
use super::library::{lit_eq, tokens_in, Library};
use super::lit::Lit;
use super::pyj::J;
use super::pyrt::{self, fsum, PySet, Random};
use super::propose;
use super::role::{self, LibState};
use super::search::{self, aval_of, enc_steps, env_types, hid_run, input_env, lkey, run_vis_partial, score, vague1, vote, Decoder, Hyp, Round, World};
use super::value::{py_eq, Value};

pub const AGREE: f64 = 0.95;
pub const VERIFY_BITS: f64 = 12.0;
pub const L3_CAP: usize = 300;
pub const TOK_CACHE_CAP: usize = 200000;
/// m2_provisional constants used by the loop.
pub const PHI: f64 = 0.05;
pub const RIVAL_EPS: f64 = 0.01;
pub const SUBSTITUTE_MAX_COST: i64 = 24;
pub const PROVISIONAL_CONF_CAP: f64 = 0.5;

pub type R<T> = Result<T, String>;

// ============================================================================================ configuration
#[derive(Clone, Debug)]
pub struct Cfg {
    pub nodes: i64,
    pub final_mult: f64,
    pub seed: i64,
    pub role_share: f64,
    pub role_max: usize,
    pub scope_probes: bool,
    pub machine_stage: bool,
    pub live: bool,
    /// cfg["provisional"] (False hides provisional entries: the S6 off switch).
    pub provisional: bool,
    /// Case L3 (M2_L3 / cfg l3_carry; default on at 8d905d46).
    pub l3_carry: bool,
    /// Case H7 (step 2): carried programs re-priced against each search's constant set. Off by default.
    pub h7: bool,
    /// The v1 + H5 engine's m2_solve (no design S, no L3, v1 verification and scope votes).
    pub v1: bool,
    /// Plan A3: the LLM proposal stage in every search round of a value-typed world. None (off) by default.
    pub llm: Option<propose::LlmCfg>,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg { nodes: 60000, final_mult: 2.0, seed: 0, role_share: 0.12, role_max: 3000, scope_probes: true, machine_stage: true,
              live: true, provisional: true, l3_carry: true, h7: false, v1: false, llm: None }
    }
}

// ============================================================================================ small helpers
pub fn s(x: &str) -> J { J::Str(x.to_string()) }
pub fn f(x: f64) -> J { J::Float(x) }
pub fn i(x: i64) -> J { J::Int(x) }
pub fn b(x: bool) -> J { J::Bool(x) }
pub fn jd(kv: Vec<(&str, J)>) -> J { J::Dict(kv.into_iter().map(|(k, v)| (s(k), v)).collect()) }
pub fn jl(v: Vec<J>) -> J { J::List(v) }
pub fn opt_s(x: Option<&str>) -> J { x.map_or(J::Null, s) }

/// Python `round(x, n)` (correctly rounded, ties to even on the exact binary value).
pub fn round_n(x: f64, n: usize) -> f64 {
    if !x.is_finite() { return x; }
    let r: f64 = format!("{x:.n$}").parse().unwrap();
    if r == 0.0 && x.is_sign_negative() { -0.0 } else { r }
}

/// Python `max(0.0, x)` (the first maximal: 0.0 unless x > 0.0).
fn max0(x: f64) -> f64 { if x > 0.0 { x } else { 0.0 } }

fn t2(a: &str, b: Lit) -> Lit { Lit::Tuple(vec![Lit::Str(a.into()), b]) }
fn head(e: &Lit) -> Option<&str> { e.head() }
fn kids(e: &Lit) -> &[Lit] { match e { Lit::Tuple(v) => &v[1..], _ => &[] } }

fn canon_v(v: &Value) -> String { pyrt::canon(v) }
fn canon_l(v: &Lit) -> String { pyrt::key_of_lit(v) }

/// `json.dumps(x)` of an input (insertion order).
pub fn dumps_lit(x: &Lit) -> String { J::from_lit(x).dumps() }

/// `_jsonable`: tuples as lists, recursively.
fn jsonable(v: &Value) -> J {
    match v {
        Value::Tuple(t) | Value::List(t) => J::List(t.iter().map(jsonable).collect()),
        o => J::from_lit(&o.to_lit()),
    }
}

/// The value of a JSON-held value (an entry context) as a runtime value.
fn j_value(j: &J) -> Option<Value> { j.to_lit().and_then(|l| Value::from_lit(&l)) }

fn env_of(names: &[String], x: &Lit) -> Env {
    let en = input_env(x);
    Env::from(names.iter().map(|k| (sym(k), en.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone()))).collect())
}

fn full_env(x: &Lit) -> Env { Env::from(input_env(x).into_iter().map(|(k, v)| (sym(&k), Some(v))).collect()) }

/// `world_vtypes(ins, nobs)`.
pub fn world_vtypes(ins: &[Lit], nobs: usize) -> Vec<(String, Ty)> {
    let envs: Vec<Vec<(String, Value)>> = ins.iter().map(input_env).collect();
    let mut vt: Vec<(String, Ty)> = Vec::new();
    for en in &envs[..nobs.max(1).min(envs.len())] {
        for (k, t) in env_types(en) {
            if !vt.iter().any(|(kk, _)| *kk == k) { vt.push((k, t)); }
        }
    }
    vt.retain(|(k, t)| envs.iter().all(|en| en.iter().find(|(kk, _)| kk == k).map_or(true, |(_, v)| super::bank::type_of(v) == Some(*t))));
    vt
}

// ============================================================================================ hypothesis closures
/// What `Hyp.fn` closes over (spec §13.7): the search that built the program.
#[derive(Clone)]
pub enum HFn {
    /// `evaluate(expr, {k: env.get(k) for k in names})` (function shape, role stage).
    Func(Rc<Vec<String>>),
    /// `evaluate(expr, input_env(x))` (an L3 refit with new parameters: `_l3_fn`).
    Env,
    /// `_hid_run(expr, world.seq_of(x), aval)`.
    Hid(Rc<Vec<(Lit, Value)>>),
    /// `_enc_steps(dec, _run_vis_partial(init, upd, world.seq_of(x), k))`.
    Vis(Rc<Decoder>),
}

struct FnEnt {
    _keep: Rc<Ex>,
    f: HFn,
    lit: Lit,
    node: Option<Rc<Node>>,
    vis: Option<Rc<(Vec<Value>, Vec<(Lit, Vec<Node>)>)>>,
}

/// The closures of the hypotheses of one solve, by tree object (a carried program keeps its own).
#[derive(Default)]
pub struct Fns { m: HashMap<*const Ex, FnEnt> }

impl Fns {
    pub fn set(&mut self, lib: &Library, e: &Rc<Ex>, f: HFn) {
        let lit = e.to_lit(lib);
        self.m.insert(Rc::as_ptr(e), FnEnt { _keep: e.clone(), f, lit, node: None, vis: None });
    }
    pub fn get(&self, e: &Rc<Ex>) -> Option<HFn> { self.m.get(&Rc::as_ptr(e)).map(|x| x.f.clone()) }
    pub fn has(&self, e: &Rc<Ex>) -> bool { self.m.contains_key(&Rc::as_ptr(e)) }
    pub fn copy(&mut self, from: &Rc<Ex>, to: &Rc<Ex>, lib: &Library) {
        if let Some(f) = self.get(from) { self.set(lib, to, f); }
    }

    /// `h.predict_input(x)` (None when the program has no closure or fails).
    pub fn predict(&mut self, lib: &Library, w: &World, e: &Rc<Ex>, x: &Lit) -> Option<Value> {
        let ent = self.m.get_mut(&Rc::as_ptr(e))?;
        match &ent.f {
            HFn::Func(names) => {
                let names = names.clone();
                let node = ent.node.get_or_insert_with(|| Rc::new(Node::compile(&ent.lit, lib))).clone();
                eval(lib, &node, &mut env_of(&names, x), Mode::Interp)
            }
            HFn::Env => {
                let node = ent.node.get_or_insert_with(|| Rc::new(Node::compile(&ent.lit, lib))).clone();
                eval(lib, &node, &mut full_env(x), Mode::Interp)
            }
            HFn::Hid(aval) => hid_run(lib, &ent.lit, w.seq_of(x).as_deref(), aval),
            HFn::Vis(dec) => {
                let dec = dec.clone();
                let lit = ent.lit.clone();
                let iu = ent.vis.get_or_insert_with(|| Rc::new(vis_parts(lib, &lit))).clone();
                let sts = run_vis_partial(lib, &iu.0, &iu.1, w.seq_of(x).as_deref(), iu.0.len())?;
                enc_steps(&dec, &sts)
            }
        }
    }
}

/// `("scan_vis", init, upd)` as run_vis_partial's arguments.
fn vis_parts(lib: &Library, e: &Lit) -> (Vec<Value>, Vec<(Lit, Vec<Node>)>) {
    let k = kids(e);
    let init: Vec<Value> = k[0].items().unwrap_or(&[]).iter().filter_map(Value::from_lit).collect();
    let upd = match &k[1] {
        Lit::Dict(d) => d.iter().map(|(a, row)| (a.clone(), row.items().unwrap_or(&[]).iter().map(|r| Node::compile(r, lib)).collect())).collect(),
        _ => vec![],
    };
    (init, upd)
}

/// `L.evaluate(e, input_env(x))` for each x (`_l3_sub`).
fn eval_all(lib: &Library, e: &Lit, ins: &[Lit]) -> Vec<Option<Value>> {
    let node = Node::compile(e, lib);
    ins.iter().map(|x| eval(lib, &node, &mut full_env(x), Mode::Interp)).collect()
}

// ============================================================================================ the solve context
pub struct Ctx<'a> {
    pub lib: &'a Library,
    pub st: &'a LibState,
    pub lang: &'a Lang<'a>,
    /// The installed function entries (`inst.by_token`) as Python's dicts.
    pub by_token: HashMap<String, J>,
    /// Installed function tokens in install order (`inst.tokens`).
    pub tokens: Vec<String>,
    pub base_tokens: Vec<String>,
    pub has_lib: bool,
    pub cfg: Cfg,
    pub log: Vec<String>,
    pub fns: Fns,
    tok_cache: HashMap<String, Rc<Vec<String>>>,
    subs_cache: HashMap<String, Rc<Vec<(f64, String, Lit)>>>,
    bw_cache: HashMap<(String, String), f64>,
    bw_tab: HashMap<String, (Bank<'a>, HashMap<String, f64>)>,
    pub l3: L3State,
    pub h7_log: Vec<J>,
    /// One record per search (outside share, nodes, hypothesis count, sha of the full list as the dumper writes it).
    pub rounds_rec: Vec<J>,
    /// Case H7: this search's leaf prices (the function bank's code-length table over its constant set).
    pub leaf_now: Option<HashMap<String, f64>>,
    /// Case H7: this search's constant set (`harvest_consts`), to price a constant outside it as one more member.
    pub consts_now: Option<Vec<(Ty, Vec<Value>)>>,
    /// Case H7 invariant counter (must stay 0): out-of-harvest constants priced below the cheapest harvested constant
    /// of their type in the same search.
    pub h7_below: i64,
    /// Plan A3: the proposal stage (when `cfg.llm` is set), its client and counts.
    pub llm: Option<propose::Stage>,
    /// Plan A4: the search round (1-based) in which each program (tree repr) first entered the scored set, and the
    /// proposal cache key of the round whose proposals first brought it in (the stage on). Read by no decision.
    pub first_round: HashMap<String, usize>,
    pub llm_key: HashMap<String, String>,
}

impl<'a> Ctx<'a> {
    /// The language of a solve: base primitives and the installed tokens with their weights.
    pub fn lang_of(lib: &'a Library, st: &LibState) -> Lang<'a> {
        let order: Vec<(u32, f64)> = st.tokens.iter().map(|t| (*t, st.weights[t])).collect();
        Lang::new(lib, &order)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(lib: &'a Library, st: &'a LibState, lang: &'a Lang<'a>, by_token: HashMap<String, J>, tokens: Vec<String>, base_tokens: Vec<String>, has_lib: bool, cfg: Cfg) -> Ctx<'a> {
        let on = cfg.l3_carry && !cfg.v1;
        let llm = cfg.llm.as_ref().map(propose::Stage::new);
        Ctx { llm, lib, st, lang, by_token, tokens, base_tokens, has_lib, cfg, log: vec![], fns: Fns::default(), tok_cache: HashMap::new(),
              subs_cache: HashMap::new(), bw_cache: HashMap::new(), bw_tab: HashMap::new(), l3: L3State::new(on), h7_log: vec![], rounds_rec: vec![], leaf_now: None, consts_now: None, h7_below: 0,
              first_round: HashMap::new(), llm_key: HashMap::new() }
    }

    pub fn tree(&self, h: &Hyp) -> Lit { h.expr.to_lit(self.lib) }

    pub fn new_round(&mut self) {
        self.tok_cache.clear();
        self.subs_cache.clear();
    }

    /// `ctx.toks(h)`: the frozenset of installed tokens the tree calls, in CPython set order.
    pub fn toks(&mut self, h: &Hyp) -> Rc<Vec<String>> {
        let e = self.tree(h);
        self.toks_of(&e)
    }

    pub fn toks_of(&mut self, e: &Lit) -> Rc<Vec<String>> {
        let k = e.py_repr();
        if let Some(r) = self.tok_cache.get(&k) { return r.clone(); }
        let mut set: PySet<String> = PySet::new();
        for t in tokens_in(e) {
            if self.by_token.contains_key(&t) { set.add(t.clone(), pyrt::str_hash(&t), &pyrt::str_eq); }
        }
        let r = Rc::new(set.items().cloned().collect::<Vec<_>>());
        if self.tok_cache.len() > TOK_CACHE_CAP { self.tok_cache.clear(); }
        self.tok_cache.insert(k, r.clone());
        r
    }

    fn entry(&self, t: &str) -> &J { &self.by_token[t] }

    fn is_prov(&self, t: &str) -> bool { self.entry(t).get("status").and_then(J::as_str) == Some("provisional") }

    /// `MP.usable(e, base_tokens)`.
    fn usable(&self, t: &str) -> bool {
        if self.base_tokens.iter().any(|b| b == t) { return true; }
        let e = self.entry(t);
        if e.get("status").and_then(J::as_str) != Some("verified") { return false; }
        let pw = e.get("promoted").and_then(|p| p.get("world")).filter(|w| w.truthy());
        match pw {
            Some(J::Str(w)) => !e.get("sources").and_then(J::items).unwrap_or(&[]).iter().any(|x| x.as_str() == Some(w)),
            Some(_) => true,
            None => false,
        }
    }

    pub fn predict(&mut self, w: &World, h: &Hyp, x: &Lit) -> Option<Value> { self.fns.predict(self.lib, w, &h.expr, x) }
}

// ============================================================================================ case L3
#[derive(Clone)]
pub struct PoolEnt {
    pub h: Hyp,
    pub first: i64,
    pub seq: i64,
    pub show: String,
    pub kind: &'static str,
    pub comp: Option<f64>,
    pub last_fresh: Option<i64>,
    /// Case H7: the price (bits) of each constant leaf outside lambdas, as the search that last found the program
    /// fresh priced it, re-priced by every later search (the leaf's repr, its value, the price; one item per occurrence).
    pub prices: Vec<(String, Option<Value>, f64)>,
}

pub struct L3State {
    pub on: bool,
    pub cap: usize,
    pub pool: Vec<(String, PoolEnt)>,
    pub search: i64,
    pub seq: i64,
    pub rounds: Vec<J>,
    pub cap_drops: Vec<J>,
    pub ret_struct: i64,
    pub ret_beh: i64,
    pub violations: Vec<J>,
    pub carry_nodes: i64,
}

impl L3State {
    pub fn new(on: bool) -> L3State {
        L3State { on, cap: L3_CAP, pool: vec![], search: 0, seq: 0, rounds: vec![], cap_drops: vec![], ret_struct: 0, ret_beh: 0, violations: vec![], carry_nodes: 0 }
    }

    pub fn summary(&self) -> Vec<(&'static str, J)> {
        vec![("l3_carry", b(self.on)), ("l3_cap", i(self.cap as i64)), ("l3_searches", jl(self.rounds.clone())),
             ("l3_carry_nodes", i(self.carry_nodes)), ("l3_cap_drops", jl(self.cap_drops.clone())),
             ("l3_n_cap_drops", i(self.cap_drops.len() as i64)),
             ("l3_retention_counter", jd(vec![("struct", i(self.ret_struct)), ("behaviour", i(self.ret_beh))])),
             ("l3_retention_check", if !self.on { J::Null } else { s(if self.violations.is_empty() { "ok" } else { "violated" }) }),
             ("l3_retention_violations", jl(self.violations.iter().take(50).cloned().collect()))]
    }
}

fn p_noisy_of(w: &World, targets: &[Vec<Lit>]) -> (f64, bool) {
    let mut p = if w.noise_cue { 0.5 } else { 0.2 };
    let rep_vary = targets.iter().any(|ts| { let mut c: Vec<String> = ts.iter().map(canon_l).collect(); c.sort(); c.dedup(); c.len() > 1 });
    if rep_vary && 0.9 > p { p = 0.9; }
    (p, rep_vary)
}

/// `_l3_ll`.
fn l3_ll(w: &World, nobs: usize, targets: &[Vec<Lit>], vals: &[Option<Value>], noisy: bool) -> R<f64> {
    let (p, rep_vary) = p_noisy_of(w, targets);
    if noisy {
        let mut res = Vec::new();
        for i in 0..nobs {
            for y in &targets[i] {
                let (Lit::Int(y), Some(v)) = (y, &vals[i]) else { return Err("TypeError: unsupported operand type(s) for -".into()) };
                let v = v.as_int().ok_or("TypeError: unsupported operand type(s) for -")?;
                res.push(y - v);
            }
        }
        return Ok(p.ln() + search::noisy_loglik(&res));
    }
    Ok(if !rep_vary { (1.0 - p).ln() } else { -50.0 })
}

fn is_int(v: &Option<Value>) -> bool { matches!(v, Some(Value::Int(_))) }
fn int_of(v: &Option<Value>) -> i64 { match v { Some(Value::Int(i)) => *i, _ => unreachable!() } }

/// `p == y` for a value and a target.
fn eq_vy(p: &Option<Value>, y: &Lit) -> bool {
    match (p, Value::from_lit(y)) { (Some(a), Some(b)) => py_eq(a, &b), (None, None) => true, _ => false }
}

/// `_l3_fit`.
fn l3_fit(vals: &[Option<Value>], nobs: usize, targets: &[Vec<Lit>], noise_on: bool) -> Option<&'static str> {
    let exact = (0..nobs.min(targets.len())).all(|k| {
        let p = &vals[k];
        p.is_some() && targets[k].iter().all(|y| eq_vy(p, y) && matches!(p, Some(Value::Bool(_))) == matches!(y, Lit::Bool(_)))
    });
    if exact { return Some("exact"); }
    if !noise_on { return None; }
    for k in 0..nobs.min(targets.len()) {
        let p = &vals[k];
        if !is_int(p) { return None; }
        for y in &targets[k] {
            let Lit::Int(y) = y else { return None };
            if (y - int_of(p)).abs() > 4 { return None; }
        }
    }
    Some("noisy")
}

fn tw(t: i64) -> f64 { 1.0 / ((t.abs() + 1) as f64) }

/// `_l3_theta_cost(fv, lo, hi)`.
fn theta_cost(fv: &[Option<Value>], lo: i64, hi: i64) -> Option<(f64, f64)> {
    let allv: Vec<i64> = fv.iter().filter(|v| is_int(v)).map(int_of).collect();
    if allv.is_empty() { return None; }
    let (mn, mx) = (*allv.iter().min().unwrap(), *allv.iter().max().unwrap());
    let zr = fsum((mn..mx).map(tw));
    let zr = if zr == 0.0 { 1.0 } else { zr };
    let mass = fsum((lo..hi).map(tw));
    if mass <= 0.0 { return None; }
    Some((max0(-(mass / zr).log2()), mass))
}

fn l3_kind(e: &Lit) -> &'static str {
    match (head(e), e.items().map(|v| v.len())) {
        (Some("thresh"), Some(6)) => "thresh",
        (Some("table"), Some(3)) => "table",
        _ => "plain",
    }
}

fn label_set(targets: &[Vec<Lit>]) -> std::collections::HashSet<String> { targets.iter().map(|t| canon_l(&t[0])).collect() }

/// `_l3_comp`.
fn l3_comp(lib: &Library, e: &Lit, bits: f64, kind: &str, ins: &[Lit], targets: &[Vec<Lit>]) -> Option<f64> {
    let k = kids(e);
    match kind {
        "thresh" => {
            let (lo, hi) = (k[1].as_i64()?, k[2].as_i64()?);
            theta_cost(&eval_all(lib, &k[0], ins), lo, hi).map(|c| bits - c.0)
        }
        "table" => {
            if !targets.iter().all(|t| t.len() == 1) { return None; }
            let labels = label_set(targets);
            let ents = k[1].items().unwrap_or(&[]);
            let vals: Vec<Value> = ents.iter().filter_map(|p| p.items().and_then(|kv| Value::from_lit(&kv[1]))).collect();
            Some(bits - 2.0 - search::table_bits(&vals, ents.len(), Some(&labels)))
        }
        _ => Some(0.0),
    }
}

trait LitInt { fn as_i64(&self) -> Option<i64>; }
impl LitInt for Lit { fn as_i64(&self) -> Option<i64> { if let Lit::Int(i) = self { Some(*i) } else { None } } }

/// `_l3_refit`: (Hyp, fit) or None when the observations refute it.
fn l3_refit(ctx: &mut Ctx, w: &World, ent: &PoolEnt, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], noise_on: bool) -> R<Option<(Hyp, &'static str)>> {
    let lib = ctx.lib;
    let t = &ent.h;
    if ent.kind == "plain" {
        let vals: Vec<Option<Value>> = ins.iter().map(|x| ctx.fns.predict(lib, w, &t.expr, x)).collect();
        let Some(f) = l3_fit(&vals, nobs, targets, noise_on) else { return Ok(None) };
        let mut c = Hyp::new(t.expr.clone(), t.bits, vals, t.shape, 0);
        c.loglik = if f == "exact" { Some(0.0) } else { None };
        return Ok(Some((c, f)));
    }
    if nobs < 2 || !targets.iter().all(|ts| ts.len() == 1) { return Ok(None); }
    let ys: Vec<&Lit> = targets.iter().map(|ts| &ts[0]).collect();
    let te = ctx.tree(t);
    let k = kids(&te).to_vec();
    if ent.kind == "thresh" {
        let (fe, ae, be) = (&k[0], &k[3], &k[4]);
        let (fv, av, bv) = (eval_all(lib, fe, ins), eval_all(lib, ae, ins), eval_all(lib, be, ins));
        if !(0..nobs).all(|q| is_int(&fv[q])) { return Ok(None); }
        let mut m1: u128 = 0;
        let mut m2: u128 = 0;
        for q in 0..nobs {
            if eq_vy(&av[q], ys[q]) { m1 |= 1 << q; }
            if eq_vy(&bv[q], ys[q]) { m2 |= 1 << q; }
        }
        assert!(nobs < 128, "more than 127 observations");
        let full = (1u128 << nobs) - 1;
        if m1 | m2 != full || m1 == full || m2 == full { return Ok(None); }
        let (a_, b_) = (m1 & !m2, m2 & !m1);
        let ia: Vec<i64> = (0..nobs).filter(|q| a_ >> q & 1 == 1).map(|q| int_of(&fv[q])).collect();
        let ib: Vec<i64> = (0..nobs).filter(|q| b_ >> q & 1 == 1).map(|q| int_of(&fv[q])).collect();
        if ia.is_empty() || ib.is_empty() { return Ok(None); }
        let (lo, hi) = (*ia.iter().max().unwrap(), *ib.iter().min().unwrap());
        if lo >= hi { return Ok(None); }
        let Some((pen, mass)) = theta_cost(&fv, lo, hi) else { return Ok(None) };
        let mut vals = Vec::with_capacity(fv.len());
        let mut dist: Vec<(usize, Vec<(Value, f64)>)> = Vec::new();
        for (q, v) in fv.iter().enumerate() {
            let (a, bb) = (&av[q], &bv[q]);
            match v {
                None | Some(Value::Bool(_)) => vals.push(None),
                Some(Value::Int(v)) => {
                    let v = *v;
                    if v <= lo { vals.push(a.clone()); }
                    else if v >= hi { vals.push(bb.clone()); }
                    else {
                        let pa = fsum((v..hi).map(tw)) / mass;
                        vals.push(None);
                        let mut d = Vec::new();
                        if let Some(a) = a { d.push((a.clone(), pa)); }
                        if let Some(bv) = bb { d.push((bv.clone(), 1.0 - pa)); }
                        if let (Some(a), Some(bv)) = (a, bb) { if canon_v(a) == canon_v(bv) { d = vec![(a.clone(), 1.0)]; } }
                        dist.push((q, d));
                    }
                }
                Some(_) => return Err("TypeError: '<=' not supported between instances".into()),
            }
        }
        let expr = Lit::Tuple(vec![Lit::Str("thresh".into()), fe.clone(), Lit::Int(lo), Lit::Int(hi), ae.clone(), be.clone()]);
        let same = lit_eq(&expr, &te);
        let e_rc = if same { t.expr.clone() } else { Rc::new(Ex::Lit(expr)) };
        if !same { ctx.fns.set(lib, &e_rc, HFn::Env); }
        let mut c = Hyp::new(e_rc, ent.comp.unwrap() + pen, vals, t.shape, 0);
        c.dist = if dist.is_empty() { None } else { Some(dist) };
        c.loglik = Some(0.0);
        return Ok(Some((c, "exact")));
    }
    // table
    let ke = &k[0];
    let kv = eval_all(lib, ke, ins);
    let mut tab: Vec<(String, Value, Lit)> = Vec::new();
    for q in 0..nobs {
        let Some(kq) = &kv[q] else { return Ok(None) };
        let ck = canon_v(kq);
        match tab.iter_mut().find(|e| e.0 == ck) {
            Some(e) => {
                if canon_l(&e.2) != canon_l(ys[q]) { return Ok(None); }
                e.1 = kq.clone();
                e.2 = ys[q].clone();
            }
            None => tab.push((ck, kq.clone(), ys[q].clone())),
        }
    }
    if tab.len() >= nobs || tab.len() > 8 || tab.len() < 2 { return Ok(None); }
    let labels: std::collections::HashSet<String> = ys.iter().map(|y| canon_l(y)).collect();
    let tv: Vec<Value> = tab.iter().filter_map(|e| Value::from_lit(&e.2)).collect();
    let bits = ent.comp.unwrap() + 2.0 + search::table_bits(&tv, tab.len(), Some(&labels));
    let vals: Vec<Option<Value>> = kv.iter().map(|kq| kq.as_ref().and_then(|kq| tab.iter().find(|e| e.0 == canon_v(kq)).and_then(|e| Value::from_lit(&e.2)))).collect();
    let expr = Lit::Tuple(vec![Lit::Str("table".into()), ke.clone(), Lit::Tuple(tab.iter().map(|e| Lit::Tuple(vec![e.1.to_lit(), e.2.clone()])).collect())]);
    let same = lit_eq(&expr, &te);
    let e_rc = if same { t.expr.clone() } else { Rc::new(Ex::Lit(expr)) };
    if !same { ctx.fns.set(lib, &e_rc, HFn::Env); }
    let mut c = Hyp::new(e_rc, bits, vals, t.shape, 0);
    c.loglik = Some(0.0);
    Ok(Some((c, "exact")))
}

fn r9(p: f64) -> f64 { round_n(p, 9) }

/// `_l3_same`.
fn l3_same(lib: &Library, c: &Hyp, h: &Hyp) -> bool {
    if !lit_eq(&c.expr.to_lit(lib), &h.expr.to_lit(lib)) { return false; }
    if c.vals.len() != h.vals.len() || c.vals.iter().zip(&h.vals).any(|(a, b)| search::canon_o(a) != search::canon_o(b)) { return false; }
    if (c.bits - h.bits).abs() > 1e-6 { return false; }
    let (da, db) = (c.dist.clone().unwrap_or_default(), h.dist.clone().unwrap_or_default());
    let ka: std::collections::BTreeSet<usize> = da.iter().map(|x| x.0).collect();
    let kb: std::collections::BTreeSet<usize> = db.iter().map(|x| x.0).collect();
    if ka != kb { return false; }
    for (q, la) in &da {
        let lb = &db.iter().find(|x| x.0 == *q).unwrap().1;
        let fa: Vec<(String, f64)> = la.iter().map(|(v, p)| (canon_v(v), r9(*p))).collect();
        let fb: Vec<(String, f64)> = lb.iter().map(|(v, p)| (canon_v(v), r9(*p))).collect();
        if fa != fb { return false; }
    }
    true
}

/// `_l3_beh`.
fn l3_beh(lib: &Library, h: &Hyp) -> String {
    if h.dist.is_none() { h.vals.iter().map(search::canon_o).collect::<Vec<_>>().join("\u{1}") } else { format!("dist\u{2}{}", h.expr.to_lit(lib).py_repr()) }
}

fn ekey(lib: &Library, h: &Hyp) -> String { h.expr.to_lit(lib).py_repr() }

fn template(h: &Hyp) -> Hyp {
    let mut t = Hyp::new(h.expr.clone(), h.bits, vec![], h.shape, 0);
    t.loglik = Some(0.0);
    t.src = h.src;
    t
}

/// `l3_merge`: refit the carried pool, add the fitting programs absent from the fresh list (switch on), score, then
/// update the pool from the scored set.
#[allow(clippy::too_many_arguments)]
pub fn l3_merge(ctx: &mut Ctx, w: &World, hyps: Vec<Hyp>, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], bud: &mut Bud, fin: bool, noise_on: bool) -> R<(Vec<Hyp>, f64)> {
    if ctx.cfg.v1 {
        return score(hyps, w, nobs, targets);
    }
    let lib = ctx.lib;
    ctx.l3.search += 1;
    let k = ctx.l3.search;
    let fresh_n = bud.nodes;
    let fresh_len = hyps.len() as i64;
    let fresh_keys: std::collections::HashSet<String> = hyps.iter().map(|h| ekey(lib, h)).collect();
    let mut fitting: Vec<(String, Hyp, &'static str, PoolEnt)> = Vec::new();
    let mut refuted = 0i64;
    if ctx.cfg.h7 && !ctx.cfg.v1 { h7_reprice(ctx, k, fin); }
    let pool = ctx.l3.pool.clone();
    for (_key, ent0) in &pool {
        let ent = ent0.clone();
        match l3_refit(ctx, w, &ent, ins, nobs, targets, noise_on)? {
            None => refuted += 1,
            Some((c, fit)) => {
                let nk = ekey(lib, &c);
                if !fitting.iter().any(|x| x.0 == nk) { fitting.push((nk, c, fit, ent)); }
            }
        }
    }
    let n_eval = pool.len() as i64;
    let on = ctx.l3.on;
    let mut carried: Vec<Hyp> = fitting.iter().filter(|x| !fresh_keys.contains(&x.0)).map(|x| x.1.clone()).collect();
    let (hs, p_out) = if on {
        bud.nodes += n_eval;
        for (j, c) in carried.iter_mut().enumerate() { c.node = fresh_n + j as i64 + 1; }
        let mut all = hyps;
        all.extend(carried.iter().cloned());
        score(all, w, nobs, targets)?
    } else {
        score(hyps, w, nobs, targets)?
    };
    // retention
    let mut cand_keys = fresh_keys.clone();
    if on { for x in &fitting { cand_keys.insert(x.0.clone()); } }
    let behs: std::collections::HashSet<String> = hs.iter().map(|h| l3_beh(lib, h)).collect();
    let (mut miss_s, mut miss_b) = (0i64, 0i64);
    for (key, c, _f, ent) in &fitting {
        let ms = !cand_keys.contains(key);
        let mb = !behs.contains(&l3_beh(lib, c));
        miss_s += ms as i64;
        miss_b += mb as i64;
        if on && (ms || mb) {
            ctx.l3.violations.push(jl(vec![i(k), b(fin), s(&ent.show), s(if ms { "tree" } else { "behaviour" })]));
        }
    }
    ctx.l3.ret_struct += miss_s;
    ctx.l3.ret_beh += miss_b;
    let carried_keys: std::collections::HashSet<String> = carried.iter().map(|c| ekey(lib, c)).collect();
    let in_scored: Vec<&Hyp> = if on { hs.iter().filter(|h| carried_keys.contains(&ekey(lib, h))).collect() } else { vec![] };
    // pool update
    let mut cands: Vec<(String, f64, i64, PoolEnt)> = Vec::new();
    for (key, c, fit, ent) in &fitting {
        let mut e2 = ent.clone();
        let ce = c.expr.to_lit(lib);
        if !lit_eq(&ce, &ent.h.expr.to_lit(lib)) {
            e2.h = template(c);
            e2.show = super::driver::prefix(&show(&ce), 200);
        }
        let lw = -c.bits * std::f64::consts::LN_2 + l3_ll(w, nobs, targets, &c.vals, *fit == "noisy")?;
        cands.push((key.clone(), lw, ent.seq, e2));
    }
    let mut not_carriable = 0i64;
    for h in &hs {
        let key = ekey(lib, h);
        let pos = cands.iter().position(|x| x.0 == key);
        if pos.is_some() && !fresh_keys.contains(&key) { continue; }
        if !ctx.fns.has(&h.expr) { not_carriable += 1; continue; }
        let he = h.expr.to_lit(lib);
        let kind = l3_kind(&he);
        if h.dist.is_some() && kind != "thresh" { not_carriable += 1; continue; }
        let lw = -h.bits * std::f64::consts::LN_2 + h.loglik.unwrap();
        let mut ent = match pos {
            Some(p) => cands[p].3.clone(),
            None => {
                let comp = l3_comp(lib, &he, h.bits, kind, ins, targets);
                let mut ent = PoolEnt { h: template(h), first: k, seq: 0, show: super::driver::prefix(&show(&he), 200), kind, comp, last_fresh: None, prices: vec![] };
                let r = if comp.is_some() { l3_refit(ctx, w, &ent, ins, nobs, targets, noise_on)? } else { None };
                if !r.as_ref().is_some_and(|(c, _)| l3_same(lib, c, h)) { not_carriable += 1; continue; }
                ctx.l3.seq += 1;
                ent.seq = ctx.l3.seq;
                ent
            }
        };
        ent.h = template(h);
        ent.last_fresh = Some(k);
        if let Some(leaf) = ctx.leaf_now.as_ref() { ent.prices = if h.shape == "func" { const_prices(ctx.lang, &he, leaf) } else { vec![] }; }
        if kind != "plain" {
            if let Some(c) = l3_comp(lib, &he, h.bits, kind, ins, targets) { ent.comp = Some(c); }
        }
        let seq = ent.seq;
        match pos { Some(p) => cands[p] = (key, lw, seq, ent), None => cands.push((key, lw, seq, ent)) }
    }
    let mut ranked = cands;
    ranked.sort_by(|a, b| crate::order::fcmp(-a.1, -b.1).then(a.2.cmp(&b.2)));
    let cap = ctx.l3.cap;
    for (_, lw, _, ent) in ranked.iter().skip(cap) {
        ctx.l3.cap_drops.push(jl(vec![i(k), b(fin), s(&super::driver::prefix(&ent.show, 160)), f(round_n(*lw, 3))]));
    }
    let n_ranked = ranked.len();
    ctx.l3.pool = ranked.into_iter().take(cap).map(|(key, _, _, e)| (key, e)).collect();
    let tot = bud.nodes;
    let cw = fsum(in_scored.iter().map(|h| h.w));
    if on && !in_scored.is_empty() {
        ctx.log.push(format!("  carried (case L3): {} of {} fitting earlier programs in the scored set (weight {:.3}), {} nodes", in_scored.len(), fitting.len(), cw, n_eval));
    }
    let top: Vec<J> = in_scored.iter().take(3).map(|h| {
        let key = ekey(lib, h);
        let first = fitting.iter().find(|x| x.0 == key).map_or(0, |x| x.3.first);
        jl(vec![s(&super::driver::prefix(&show(&h.expr.to_lit(lib)), 160)), f(round_n(h.w, 6)), i(first)])
    }).collect();
    let n_car = carried.len() as i64;
    ctx.l3.carry_nodes += if on { n_eval } else { 0 };
    ctx.l3.rounds.push(jd(vec![
        ("search", i(k)), ("final", b(fin)), ("n_obs", i(w.obs.len() as i64)), ("fresh", i(fresh_len)),
        ("pool_in", i(n_eval)), ("refuted", i(refuted)), ("fitting", i(fitting.len() as i64)),
        ("dup_fresh", i(fitting.len() as i64 - n_car)), ("carried", i(if on { n_car } else { 0 })),
        ("carried_scored", i(in_scored.len() as i64)), ("carried_w", f(round_n(cw, 6))), ("carried_top", jl(top)),
        ("fresh_nodes", i(fresh_n)), ("carry_nodes", i(if on { n_eval } else { 0 })),
        ("carry_share", f(if on && tot != 0 { round_n(n_eval as f64 / tot as f64, 6) } else { 0.0 })),
        ("cap_drops", i(n_ranked as i64 - ctx.l3.pool.len() as i64)), ("not_carriable", i(not_carriable)),
        ("miss_tree", i(miss_s)), ("miss_behaviour", i(miss_b)), ("pool_out", i(ctx.l3.pool.len() as i64)),
    ]));
    Ok((hs, p_out))
}


// ============================================================================================ one search round
pub struct RoundRes {
    pub hyps: Vec<Hyp>,
    pub p_out: f64,
    pub ins: Vec<Lit>,
    pub nobs: usize,
    pub shapes: Vec<&'static str>,
    pub kind: Option<&'static str>,
    pub last_near: usize,
}

fn set_fns(ctx: &mut Ctx, hs: &[Hyp], f: &HFn) {
    for h in hs {
        ctx.fns.set(ctx.lib, &h.expr, f.clone());
    }
}

/// `search_all` (M2): the role and machine stages, then the POC shapes, the node interleave, and case L3.
pub fn search_round(ctx: &mut Ctx, w: &World, bud: &mut Bud, extra: &[Lit]) -> R<RoundRes> {
    ctx.new_round();
    let (ins, nobs, targets) = w.contexts(extra);
    let kind = w.out_kind();
    let shares = search::shape_shares(w, kind);
    let noise_on = kind == Some("int") && w.noise_allowed();
    let mut last_near = 0;
    let names: Rc<Vec<String>> = Rc::new(world_vtypes(&ins, nobs).into_iter().map(|(k, _)| k).collect());
    let lang: &Lang = ctx.lang;
    let mut rd = Round { lang, log: vec![], ill_typed: 0, levels: vec![] };
    let mut runs: Vec<(String, f64, i64, i64, Vec<Hyp>)> = Vec::new();
    let value_kind = matches!(kind, Some("int" | "str" | "bool" | "lint" | "lstr"));
    // plan A3: proposals cost no nodes and join the hypotheses after every enumerated stage's
    let mut proposed: Vec<Hyp> = Vec::new();
    let llm_before = ctx.llm.as_ref().map_or(0, |l| l.rounds.len());
    if value_kind {
        if let Some(stg) = ctx.llm.as_mut() {
            let vt = world_vtypes(&ins, nobs);
            proposed = propose::proposal_hyps(stg, lang, &ins, nobs, &targets, &vt, kind.unwrap(), &mut rd.log);
            set_fns(ctx, &proposed, &HFn::Func(names.clone()));
        }
    }
    if !ctx.tokens.is_empty() && value_kind {
        let share = ctx.cfg.role_share;
        let mut sub = bud.sub(share);
        let base = bud.nodes;
        sub.base = base;
        let hs = match role::role_hyps(&mut rd, ctx.st, w, &ins, nobs, &targets, kind.unwrap(), &mut sub, ctx.cfg.role_max) {
            Ok(h) => h,
            Err(e) => { rd.log.push(format!("  role stage failed: {e}")); vec![] }
        };
        bud.nodes = base + sub.nodes;
        set_fns(ctx, &hs, &HFn::Func(names.clone()));
        runs.push(("role".into(), share, base, sub.nodes, hs));
    }
    let acts = w.action_alphabet();
    if ctx.cfg.machine_stage && ctx.has_lib && !ctx.st.machines.is_empty() && acts.is_some() {
        let base = bud.nodes;
        let mut dec = None;
        let hs = match role::machine_hyps(&mut rd, ctx.st, w, &ins, nobs, &targets, kind.unwrap_or(""), bud, &mut dec) {
            Ok(h) => h,
            Err(e) => { rd.log.push(format!("  machine stage failed: {e}")); vec![] }
        };
        let aval = Rc::new(aval_of(acts.as_ref().unwrap()));
        for h in &hs {
            let f = if h.shape == "vis" { HFn::Vis(Rc::new(dec.clone().expect("vis machine without decoder"))) } else { HFn::Hid(aval.clone()) };
            ctx.fns.set(ctx.lib, &h.expr, f);
        }
        runs.push(("machine".into(), 0.05, base, bud.nodes - base, hs));
    }
    for k in 0..shares.len() {
        if bud.out() { break; }
        let (shape, share) = shares[k];
        let remaining = fsum(shares[k..].iter().map(|s| s.1));
        let mut sub = bud.sub(if remaining > 0.0 { share / remaining } else { 1.0 });
        let base = bud.nodes;
        sub.base = base;
        let r: R<(Vec<Hyp>, HFn)> = match shape {
            "func" => {
                let out_t = if kind == Some("steps") { Ty::LInt } else { search::kind_ty(kind.unwrap()).unwrap() };
                search::search_func(&mut rd, &ins, nobs, &targets, out_t, &mut sub, noise_on).map(|f| { last_near = f.near; (f.hyps, HFn::Func(names.clone())) })
            }
            "vis" => search::search_vis(&mut rd, w, &ins, nobs, &targets, &mut sub).map(|(h, d)| {
                let f = d.map(|d| HFn::Vis(Rc::new(d))).unwrap_or(HFn::Env);
                (h, f)
            }),
            _ => search::search_hid(&mut rd, w, &ins, nobs, &targets, &mut sub).map(|h| (h, HFn::Hid(Rc::new(aval_of(acts.as_deref().unwrap_or(&[])))))),
        };
        let hs = match r {
            Ok((h, f)) => { set_fns(ctx, &h, &f); h }
            Err(e) => { rd.log.push(format!("  {shape}: failed ({e}); dropped")); vec![] }
        };
        bud.nodes = base + sub.nodes;
        runs.push((shape.into(), share, base, sub.nodes, hs));
    }
    for k in 0..runs.len() {
        let (sk, bn) = (runs[k].1, runs[k].2);
        let others: Vec<(f64, i64)> = runs.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, r)| (r.1, r.3)).collect();
        for h in runs[k].4.iter_mut() {
            let ln = 0.max(h.node - bn);
            let mut gn = ln as f64;
            for &(sj, unj) in &others {
                let x = ln as f64 * sj / sk.max(1e-9);
                gn += if (unj as f64) < x { unj as f64 } else { x };
            }
            h.node = gn as i64;
        }
    }
    let shapes: Vec<&'static str> = shares.iter().map(|s| s.0).collect();
    let tr = super::trace2::active();
    // trace v2: the stage that found each hypothesis, by its index before scoring (`Hyp::uid`); carried ones follow
    let mut stage_of: Vec<&'static str> = Vec::new();
    let mut hyps = Vec::new();
    for r in runs {
        if tr { stage_of.extend(std::iter::repeat_n(match r.0.as_str() { "role" => "role", "machine" => "machine", _ => "enum" }, r.4.len())); }
        hyps.extend(r.4);
    }
    if tr { stage_of.extend(std::iter::repeat_n("llm", proposed.len())); }
    hyps.extend(proposed);
    ctx.log.extend(rd.log.drain(..));
    if ctx.cfg.h7 && !ctx.cfg.v1 {
        // the price table this search's function bank uses (harvest_consts over these targets, the world's variables)
        let out_t = match kind { Some("steps") => Some(Ty::LInt), Some(k) => search::kind_ty(k), None => None };
        ctx.leaf_now = out_t.map(|ot| {
            let vt = world_vtypes(&ins, nobs);
            let consts = search::harvest_consts(&targets, ot);
            ctx.consts_now = Some(consts.clone());
            let tab = Bank::new(ctx.lang, BankArgs { ctx_vals: vt.iter().map(|_| vec![]).collect(), var_types: vt, consts, prims: None, max_entries: 300000, max_str: 120000,
                                                    exclude_ho: false, n: 0, lam_present: vec![LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] }, vec![]);
            tab.leaf_bits(ctx.lib)
        });
        if ctx.leaf_now.is_none() { ctx.consts_now = None; }
    }
    let (hs, p_out) = l3_merge(ctx, w, hyps, &ins, nobs, &targets, bud, !extra.is_empty(), noise_on)?;
    if let Some(stg) = ctx.llm.as_mut() { stg.settle(&hs); }
    let reprs: Vec<String> = hs.iter().map(|h| ctx.tree(h).py_repr()).collect();
    let batch = ctx.llm.as_ref().filter(|l| l.rounds.len() > llm_before).and_then(|l| l.rounds.last().cloned());
    let rno = ctx.rounds_rec.len() + 1;
    let key = batch.as_ref().and_then(|b| b.get("key")).and_then(J::as_str).map(str::to_string);
    for (h, r) in hs.iter().zip(&reprs) {
        if !ctx.first_round.contains_key(r) { ctx.first_round.insert(r.clone(), rno); }
        if let Some(k) = key.as_ref().filter(|_| h.src & propose::SRC_LLM != 0) {
            if !ctx.llm_key.contains_key(r) { ctx.llm_key.insert(r.clone(), k.clone()); }
        }
    }
    if tr { tr_search(ctx, w, &hs, &reprs, &stage_of, &ins, nobs, p_out, batch, !extra.is_empty(), bud.nodes); }
    let full: Vec<J> = hs.iter().zip(&reprs).map(|(h, r)| jl(vec![s(r), s(&pyrt::float_repr(h.bits)), s(&pyrt::float_repr(h.w)),
        s(&format!("[{}]", h.vals.iter().map(|v| v.as_ref().map_or("None".into(), |v| v.to_lit().py_repr())).collect::<Vec<_>>().join(", "))),
        s(&dist_repr(h)), i(h.node), s(h.shape)])).collect();
    let sha = {
        use sha2::Digest;
        let d = sha2::Sha256::digest(J::List(full).dumps().as_bytes());
        d.iter().take(8).map(|x| format!("{x:02x}")).collect::<String>()
    };
    ctx.rounds_rec.push(jd(vec![("n_hyps", i(hs.len() as i64)), ("p_out", s(&pyrt::float_repr(p_out))), ("nodes", i(bud.nodes)), ("hyps_sha", s(&sha)), ("nobs", i(nobs as i64)), ("n_ins", i(ins.len() as i64))]));
    Ok(RoundRes { hyps: hs, p_out, ins, nobs, shapes, kind, last_near })
}

// ============================================================================================ scope probes
/// `entry_mass(hyps, ctx)` in first-touch order.
pub fn entry_mass(ctx: &mut Ctx, hyps: &[Hyp]) -> Vec<(String, f64)> {
    let mut m: Vec<(String, f64)> = Vec::new();
    for h in hyps.iter().take(300) {
        for t in ctx.toks(h).iter() {
            match m.iter_mut().find(|(k, _)| k == t) { Some(e) => e.1 += h.w, None => m.push((t.clone(), 0.0 + h.w)) }
        }
    }
    m
}

fn bump<K: PartialEq + Clone>(m: &mut Vec<(K, f64)>, k: &K, v: f64) {
    match m.iter_mut().find(|(kk, _)| kk == k) { Some(e) => e.1 += v, None => m.push((k.clone(), 0.0 + v)) }
}

/// `mi_indicator(hyps, i, ctx, X, p_out)`.
pub fn mi_indicator(ctx: &mut Ctx, hyps: &[Hyp], i: usize, x: &str, p_out: f64) -> f64 {
    let mut joint: Vec<((u8, String), f64)> = Vec::new();
    for h in hyps.iter().take(300) {
        let g = ctx.toks(h).iter().any(|t| t == x) as u8;
        let d = h.pred(i);
        let mut s = 0.0;
        for (v, p) in &d {
            bump(&mut joint, &(g, canon_v(v)), h.w * p * (1.0 - p_out));
            s += p;
        }
        for u in 0..4 {
            bump(&mut joint, &(g, format!("?{u}")), h.w * max0(1.0 - s) * (1.0 - p_out) / 4.0);
        }
    }
    for u in 0..4 { bump(&mut joint, &(0, format!("?{u}")), p_out / 4.0); }
    let tot = fsum(joint.iter().map(|x| x.1));
    if tot <= 0.0 { return 0.0; }
    let mut pg: Vec<(u8, f64)> = Vec::new();
    let mut po: Vec<(String, f64)> = Vec::new();
    for ((g, o), p) in &joint {
        bump(&mut pg, g, p / tot);
        bump(&mut po, o, p / tot);
    }
    let mut mi = 0.0;
    for ((g, o), p) in &joint {
        let p = p / tot;
        if p > 0.0 {
            let a = pg.iter().find(|x| x.0 == *g).unwrap().1;
            let c = po.iter().find(|x| x.0 == *o).unwrap().1;
            mi += p * (p / (a * c)).log2();
        }
    }
    mi
}

fn nd(a: &Lit, b: &Lit) -> f64 {
    match (a, b) {
        (Lit::Bool(_), _) | (_, Lit::Bool(_)) => if lit_eq(a, b) { 0.0 } else { 1.0 },
        (Lit::Int(x), Lit::Int(y)) => (x - y).abs() as f64,
        (Lit::Str(x), Lit::Str(y)) => {
            let (xc, yc): (Vec<char>, Vec<char>) = (x.chars().collect(), y.chars().collect());
            (xc.len() as f64 - yc.len() as f64).abs() + xc.iter().zip(&yc).filter(|(u, v)| u != v).count() as f64
        }
        (Lit::Str(x), Lit::List(y)) | (Lit::List(y), Lit::Str(x)) => {
            let xc: Vec<Lit> = x.chars().map(|c| Lit::Str(c.to_string())).collect();
            (xc.len() as f64 - y.len() as f64).abs() + xc.iter().zip(y).filter(|(u, v)| !lit_eq(u, v)).count() as f64
        }
        (Lit::List(x), Lit::List(y)) => (x.len() as f64 - y.len() as f64).abs() + x.iter().zip(y).filter(|(u, v)| !lit_eq(u, v)).count() as f64,
        (Lit::Dict(x), Lit::Dict(y)) => {
            let mut keys: Vec<&Lit> = x.iter().map(|(k, _)| k).collect();
            for (k, _) in y { if !keys.iter().any(|q| lit_eq(q, k)) { keys.push(k); } }
            let get = |d: &Vec<(Lit, Lit)>, k: &Lit| d.iter().find(|(q, _)| lit_eq(q, k)).map(|(_, v)| v.clone()).unwrap_or(Lit::None);
            keys.iter().map(|k| nd(&get(x, k), &get(y, k))).sum()
        }
        _ => if lit_eq(a, b) { 0.0 } else { 1.0 },
    }
}

/// `novelty(x, seen)`.
pub fn novelty(x: &Lit, seen: &[Lit]) -> f64 {
    let mut m: Option<f64> = None;
    for s in seen {
        let d = nd(x, s);
        if m.is_none_or(|v| d < v) { m = Some(d); }
    }
    m.unwrap_or(0.0)
}

// ============================================================================================ design S helpers
/// `token_args(expr, tok, x)`: (ran, args).
pub fn token_args(ctx: &Ctx, expr: &Lit, tok: &str, x: &Lit) -> (Option<bool>, Vec<J>) {
    let Some(&t) = ctx.lib.by_token.get(tok) else { return (None, vec![]) };
    let node = Node::compile(expr, ctx.lib);
    let (v, calls) = with_token_spy(t, || eval(ctx.lib, &node, &mut full_env(x), Mode::Interp));
    if v.is_none() && calls.is_empty() { return (None, vec![]); }
    let calls: Vec<J> = calls.iter().map(|a| J::Dict(a.iter().enumerate().map(|(k, v)| (s(super::library::HOLES[k]), v.as_ref().map_or(J::Null, jsonable))).collect())).collect();
    (Some(!calls.is_empty()), calls)
}

pub fn provisional_tokens(ctx: &mut Ctx, h: &Hyp) -> Vec<String> {
    let mut v: Vec<String> = ctx.toks(h).iter().filter(|t| ctx.is_prov(t)).cloned().collect();
    v.sort();
    v
}

/// `open_thresholds(expr)`: (feature, lo, hi) for each open threshold, pre-order.
pub fn open_thresholds(e: &Lit) -> Vec<(Lit, i64, i64)> {
    let mut out = Vec::new();
    fn go(e: &Lit, out: &mut Vec<(Lit, i64, i64)>) {
        let Lit::Tuple(v) = e else { return };
        if v.is_empty() { return; }
        if v[0].as_str() == Some("thresh") {
            if let (Some(Lit::Int(lo)), Some(Lit::Int(hi))) = (v.get(2), v.get(3)) {
                if *hi != lo + 1 { out.push((v[1].clone(), *lo, *hi)); }
            }
        }
        for c in &v[1..] { go(c, out); }
    }
    go(e, &mut out);
    out
}

pub fn in_region(lib: &Library, region: &[(Lit, i64, i64)], x: &Lit) -> bool {
    if region.is_empty() { return false; }
    for (fe, lo, hi) in region {
        let v = eval(lib, &Node::compile(fe, lib), &mut full_env(x), Mode::Interp);
        if let Some(Value::Int(v)) = v { if *lo <= v && v < *hi { return true; } }
    }
    false
}

pub fn unresolved_regions(e: &Lit) -> J {
    jl(open_thresholds(e).into_iter().map(|(fe, lo, hi)| {
        let sf = show(&fe);
        jd(vec![("feature", s(&sf)), ("theta", jl(vec![i(lo), i(hi)])), ("claim", s(&format!("outside {sf} in [{lo},{hi})")))])
    }).collect())
}

const HOLE_NAMES: [&str; 3] = ["h0", "h1", "h2"];

/// `entry_guards(body)`: (path, ite node) for each guard over the entry's holes.
pub fn entry_guards(body: &Lit) -> Vec<(Vec<usize>, Lit)> {
    fn free_ok(e: &Lit) -> bool {
        let Lit::Tuple(v) = e else { return true };
        if v.is_empty() { return true; }
        match v[0].as_str() {
            Some("var") => v.get(1).and_then(|n| n.as_str()).is_some_and(|n| HOLE_NAMES.contains(&n)),
            Some("lam" | "scan_vis" | "scan_hid" | "table") => false,
            _ => v[1..].iter().filter(|c| matches!(c, Lit::Tuple(_))).all(free_ok),
        }
    }
    fn go(e: &Lit, path: &mut Vec<usize>, out: &mut Vec<(Vec<usize>, Lit)>) {
        let Lit::Tuple(v) = e else { return };
        if v.is_empty() { return; }
        if matches!(v[0].as_str(), Some("var" | "const" | "lam" | "scan_vis" | "scan_hid" | "table")) { return; }
        if matches!(v[0].as_str(), Some("ite_i" | "ite_s")) && v.get(1).is_some_and(free_ok) { out.push((path.clone(), e.clone())); }
        for (k, c) in v.iter().enumerate().skip(1) {
            if matches!(c, Lit::Tuple(_)) { path.push(k); go(c, path, out); path.pop(); }
        }
    }
    let mut out = Vec::new();
    go(body, &mut vec![], &mut out);
    out
}

/// `_replace_node(e, node, rep)` by position.
fn replace_at(e: &Lit, path: &[usize], rep: &Lit) -> Lit {
    if path.is_empty() { return rep.clone(); }
    let Lit::Tuple(v) = e else { return e.clone() };
    let mut v = v.clone();
    v[path[0]] = replace_at(&v[path[0]], &path[1..], rep);
    Lit::Tuple(v)
}

/// `ML.expand(e, {tok: body})`.
fn expand_one(lang: &Lang, e: &Lit, tok: &str, body: &Lit, depth: usize) -> R<Lit> {
    if depth > 20 { return Err("RecursionError".into()); }
    fn go(lang: &Lang, x: &Lit, tok: &str, body: &Lit, depth: usize) -> R<Lit> {
        let Lit::Tuple(v) = x else { return Ok(x.clone()) };
        let h = v[0].as_str().unwrap_or("");
        Ok(match h {
            "var" | "const" => x.clone(),
            "lam" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], tok, body, depth)?]),
            "scan_vis" => {
                let Lit::Dict(d) = &v[2] else { return Ok(x.clone()) };
                let mut nd = Vec::new();
                for (a, row) in d { nd.push((a.clone(), Lit::Tuple(row.items().unwrap_or(&[]).iter().map(|r| go(lang, r, tok, body, depth)).collect::<R<_>>()?))); }
                Lit::Tuple(vec![v[0].clone(), v[1].clone(), Lit::Dict(nd)])
            }
            "scan_hid" => Lit::Tuple(vec![v[0].clone(), v[1].clone(), go(lang, &v[2], tok, body, depth)?, if v[3] == Lit::None { Lit::None } else { go(lang, &v[3], tok, body, depth)? }, v[4].clone(), v[5].clone()]),
            "table" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], tok, body, depth)?, v[2].clone()]),
            "thresh" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], tok, body, depth)?, v[2].clone(), v[3].clone(), go(lang, &v[4], tok, body, depth)?, go(lang, &v[5], tok, body, depth)?]),
            _ => {
                let args: Vec<Lit> = v[1..].iter().map(|a| if matches!(a, Lit::Tuple(_)) { go(lang, a, tok, body, depth) } else { Ok(a.clone()) }).collect::<R<_>>()?;
                if h == tok {
                    let b = expand_one(lang, body, tok, body, depth + 1)?;
                    let m: Vec<(String, Lit)> = args.iter().enumerate().map(|(k, a)| (HOLE_NAMES[k.min(2)].to_string(), a.clone())).collect();
                    role::subst(lang, &b, &m)
                } else {
                    let mut o = vec![v[0].clone()];
                    o.extend(args);
                    Lit::Tuple(o)
                }
            }
        })
    }
    go(lang, e, tok, body, depth)
}

/// `_with_body(h_expr, tok, body, x, world)`: canon value at x with tok's body replaced.
fn with_body(ctx: &Ctx, view: bool, expr: &Lit, tok: &str, body: &Lit, x: &Lit) -> Option<String> {
    let comp = expand_one(&ctx.lang, expr, tok, body, 0).ok()?;
    let v = eval(ctx.lib, &Node::compile(&comp, ctx.lib), &mut full_env(x), Mode::Interp)?;
    Some(if view { canon_l(&search::str_view(&v.to_lit())) } else { canon_v(&v) })
}

/// Base primitives that are not higher-order, as production indices of a language (in `PRIMS` order).
fn base_first_order(lang: &Lang) -> Vec<usize> {
    lang.prods.iter().enumerate().filter(|(_, p)| matches!(p.head, super::lang::Head::Prim(_)) && !p.is_ho()).map(|(k, _)| k).collect()
}

fn hole_types(e: &J) -> Vec<(String, Ty)> {
    e.get("params").and_then(J::items).unwrap_or(&[]).iter().enumerate()
        .map(|(k, t)| (HOLE_NAMES[k].to_string(), Ty::parse(t.as_str().unwrap_or("")).unwrap_or(Ty::Int))).collect()
}

fn body_tree(e: &J) -> Lit {
    if let Some(b) = e.get("body_tree") { if let Some(l) = b.tupled().to_lit() { return l; } }
    Lit::parse(e.get("body").and_then(J::as_str).unwrap_or("None")).unwrap_or(Lit::None)
}

fn ctx_key(c: &J) -> String { c.dumps_sorted() }

/// `substitutes(ctx, world, tok, h, ins, nobs)`: [(bits, description, body)], cheapest first.
pub fn substitutes(ctx: &mut Ctx, tok: &str, h: &Hyp, ins: &[Lit], nobs: usize) -> Rc<Vec<(f64, String, Lit)>> {
    let he = ctx.tree(h);
    let key = format!("{tok}\u{1}{nobs}\u{1}{}", he.py_repr());
    if let Some(r) = ctx.subs_cache.get(&key) { return r.clone(); }
    if ctx.subs_cache.len() > TOK_CACHE_CAP { ctx.subs_cache.clear(); }
    let e = ctx.entry(tok).clone();
    let body = body_tree(&e);
    let guards = entry_guards(&body);
    let mut out: Vec<(f64, String, Lit)> = Vec::new();
    if !guards.is_empty() {
        let mut seen: Vec<String> = Vec::new();
        let mut ev: Vec<J> = Vec::new();
        for c in e.get("contexts").and_then(J::items).unwrap_or(&[]) {
            let k = ctx_key(c);
            if !seen.contains(&k) { seen.push(k); ev.push(c.clone()); }
        }
        let mut cand: Vec<J> = Vec::new();
        for (q, x) in ins.iter().enumerate() {
            let (ran, args) = token_args(ctx, &he, tok, x);
            if ran == Some(true) {
                for c in args {
                    let k = ctx_key(&c);
                    if !seen.contains(&k) { seen.push(k); if q < nobs { ev.push(c); } else { cand.push(c); } }
                }
            }
        }
        let ne = ev.len();
        let allc: Vec<J> = ev.into_iter().chain(cand).collect();
        let vt = hole_types(&e);
        let mut prims = base_first_order(&ctx.lang);
        let toks = ctx.tokens.clone();
        for t in &toks {
            if t != tok && ctx.usable(t) {
                if let Some(p) = ctx.lang.by_name.get(t.as_str()) { prims.push(*p); }
            }
        }
        let ctx_vals: Vec<Vec<Option<Value>>> = vt.iter().map(|(k, _)| allc.iter().map(|c| c.get(k).and_then(j_value)).collect()).collect();
        let consts = vec![(Ty::Int, (0..11).map(Value::Int).collect()), (Ty::Str, vec![]), (Ty::Bool, vec![])];
        let lang: &Lang = ctx.lang;
        let mut bank = Bank::new(lang, BankArgs { ctx_vals, var_types: vt.clone(), consts, prims: Some(&prims), max_entries: 20000, max_str: 120000, exclude_ho: false, n: allc.len(), lam_present: vec![] }, vec![]);
        let mut recs: Vec<(f64, String, Lit, Vec<Option<Value>>)> = Vec::new();
        match bank.grow(&mut Bud::new(Some(1_000_000)), SUBSTITUTE_MAX_COST, &mut NoCb) {
            Ok(_) => {
                for &id in bank.seen_recs(Ty::Bool) {
                    let r = &bank.recs[id];
                    let l = r.expr.to_lit(ctx.lib);
                    recs.push((r.bits, show(&l), l, (*r.vec).clone()));
                }
                recs.sort_by(|a, b| crate::order::fcmp(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
            }
            Err(ex) => {
                let n = ex.split(':').next().unwrap_or("Exception").to_string();
                ctx.log.push(format!("  substitutes for {tok}: bank failed ({n})"));
            }
        }
        for (path, g) in &guards {
            let gk = kids(g);
            let gnode = Node::compile(&gk[0], ctx.lib);
            let gv: Vec<Option<bool>> = allc.iter().map(|c| {
                let mut env = Env::from(c.keys().iter().map(|k| (sym(k), c.get(k).and_then(j_value))).collect());
                match eval(ctx.lib, &gnode, &mut env, Mode::Interp) { Some(Value::Bool(b)) => Some(b), _ => None }
            }).collect();
            for (bits, _, rl, rv) in &recs {
                for neg in [false, true] {
                    let vecv: Vec<Option<Value>> = if neg { rv.iter().map(|v| v.as_ref().map(|v| Value::Bool(!v.truthy()))).collect() } else { rv.clone() };
                    let eq = |j: usize| match (&vecv[j], gv[j]) { (None, None) => true, (Some(v), Some(g)) => py_eq(v, &Value::Bool(g)), _ => false };
                    if (0..ne).any(|j| vecv[j].is_none() || gv[j].is_none() || !eq(j)) { continue; }
                    if (0..allc.len()).all(eq) { continue; }
                    let sub = if neg { t2("not", rl.clone()) } else { rl.clone() };
                    let mut gn = g.items().unwrap().to_vec();
                    gn[1] = sub.clone();
                    let nb = replace_at(&body, path, &Lit::Tuple(gn));
                    out.push((round_n(*bits, 2), format!("{} -> {}", show(&gk[0]), show(&sub)), nb));
                }
            }
        }
        out.sort_by(|a, b| crate::order::fcmp(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
    }
    let r = Rc::new(out);
    ctx.subs_cache.insert(key, r.clone());
    r
}

/// `body_weight(ctx, tok, body)`: 2^-bits_of(body) over the entry's holes under the solve's prior.
pub fn body_weight(ctx: &mut Ctx, tok: &str, body: &Lit) -> f64 {
    let k = (tok.to_string(), body.py_repr());
    if let Some(v) = ctx.bw_cache.get(&k) { return *v; }
    if !ctx.bw_tab.contains_key(tok) {
        let vt = hole_types(ctx.entry(tok));
        let consts = vec![(Ty::Int, (0..11).map(Value::Int).collect()), (Ty::Str, vec![]), (Ty::Bool, vec![])];
        let tab = Bank::new(ctx.lang, BankArgs { ctx_vals: vt.iter().map(|_| vec![]).collect(), var_types: vt, consts, prims: None, max_entries: 300000, max_str: 120000,
                                            exclude_ho: false, n: 0, lam_present: vec![LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] }, vec![]);
        let leaf = tab.leaf_bits(ctx.lib);
        ctx.bw_tab.insert(tok.to_string(), (tab, leaf));
    }
    let (tab, leaf) = &ctx.bw_tab[tok];
    let v = 2f64.powf(-role::bits_of(&ctx.lang, body, tab, leaf));
    ctx.bw_cache.insert(k, v);
    v
}

fn separation_weight(we: f64, w_all: &[f64], w_diff: &[f64]) -> f64 {
    let den = we + fsum(w_all.iter().copied());
    if den <= 0.0 { return 0.0; }
    let x = fsum(w_diff.iter().copied()) / den;
    if x < 1.0 { x } else { 1.0 }
}

fn rival_tree(rv: &J) -> Lit {
    match rv { J::Str(t) => Lit::parse(t).unwrap_or(Lit::None), o => o.tupled().to_lit().unwrap_or(Lit::None) }
}

/// The pending design S record of one probe (`prov_commit`'s dict).
pub struct Pend { pub votes: Vec<(String, f64)>, pub tot: f64, pub p_out: f64, pub pred: Option<String>, pub share: f64, pub committed: bool, pub rows: Vec<J> }

fn first_max<T: Clone>(d: &[(T, f64)]) -> Option<(T, f64)> {
    let mut b: Option<(T, f64)> = None;
    for (k, v) in d { if b.as_ref().is_none_or(|x| *v > x.1) { b = Some((k.clone(), *v)); } }
    b
}

fn top_pred(h: &Hyp, i: usize) -> Option<String> {
    let d = h.pred(i);
    first_max(&d).map(|(v, _)| canon_v(&v))
}

fn idx_of(ins: &[Lit], x: &Lit) -> Option<usize> {
    let k = lkey(x);
    ins.iter().rposition(|z| lkey(z) == k)
}

/// `prov_commit(ctx, world, hyps, ins, nobs, x, p_out)`.
pub fn prov_commit(ctx: &mut Ctx, view: bool, hyps: &[Hyp], ins: &[Lit], nobs: usize, x: &Lit, p_out: f64) -> Option<Pend> {
    let h = &hyps[0];
    let toks = provisional_tokens(ctx, h);
    if toks.is_empty() { return None; }
    let i = idx_of(ins, x);
    let (votes, unknown) = match i { Some(i) => vote(hyps, i, Some(300)), None => (vec![], 1.0) };
    let tot = fsum(votes.iter().map(|v| v.1)) + unknown;
    let pred = i.and_then(|i| top_pred(h, i));
    let share = match &pred { Some(p) if tot > 0.0 => votes.iter().find(|v| v.0 == *p).map_or(0.0, |v| v.1) / tot, _ => 0.0 };
    let he = ctx.tree(h);
    let mut rows = Vec::new();
    for t in &toks {
        let e = ctx.entry(t).clone();
        let (ran, args) = token_args(ctx, &he, t, x);
        let (mut rp, mut w_all, mut w_diff) = (vec![], vec![], vec![]);
        for rv in e.get("rivals").and_then(J::items).unwrap_or(&[]) {
            let rb = rival_tree(rv);
            let v = with_body(ctx, view, &he, t, &rb, x);
            let wr = body_weight(ctx, t, &rb);
            w_all.push(wr);
            if let (Some(v), Some(p)) = (&v, &pred) { if v != p { w_diff.push(wr); } }
            rp.push(v.map_or(J::Null, |v| J::Str(v)));
        }
        let (mut differ, mut sub_w) = (vec![], vec![]);
        let gone: Vec<String> = e.get("falsified_subs").and_then(J::items).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
        if ran == Some(true) {
            let subs = substitutes(ctx, t, h, ins, nobs);
            for (_b, desc, body) in subs.iter() {
                if gone.contains(desc) { continue; }
                let v = with_body(ctx, view, &he, t, body, x);
                let ws = body_weight(ctx, t, body);
                w_all.push(ws);
                if let (Some(v), Some(p)) = (&v, &pred) {
                    if v != p { differ.push(s(desc)); w_diff.push(ws); sub_w.push(f(ws)); }
                }
            }
        }
        let we = body_weight(ctx, t, &body_tree(&e));
        let sw = separation_weight(we, &w_all, &w_diff);
        rows.push(jd(vec![("token", s(t)), ("ran", ran.map_or(J::Null, b)), ("args", jl(args.into_iter().take(8).collect())), ("rival_preds", jl(rp)),
                          ("sub_differ", jl(differ)), ("sep_w", f(sw)), ("sub_w", jl(sub_w)), ("w_den", f(we + fsum(w_all.iter().copied())))]));
    }
    let committed = pred.is_some() && share >= AGREE && p_out < 0.2;
    Some(Pend { votes, tot, p_out, pred, share, committed, rows })
}

/// `m_step_bits`.
fn m_step_bits(votes: &[(String, f64)], tot: f64, p_out: f64, y: &str, null: f64) -> f64 {
    let sh = if tot > 0.0 { votes.iter().find(|v| v.0 == y).map_or(0.0, |v| v.1) / tot } else { 0.0 };
    let po = if PHI > p_out { PHI } else { p_out };
    let pm = (1.0 - po) * sh + po * null;
    let a = if pm > 1e-300 { pm } else { 1e-300 };
    let c = if null > 1e-300 { null } else { 1e-300 };
    (a / c).log2()
}

/// Loop statistics (`stats`).
#[derive(Default)]
pub struct Stats {
    pub rounds: i64,
    pub nodes: i64,
    pub conf_events: Vec<J>,
    pub scope_events: Vec<J>,
    pub scope_tested: Vec<String>,
    pub conf_tops: Vec<Option<Hyp>>,
    pub last_round: Option<(Vec<Hyp>, f64, Vec<Lit>, usize)>,
    pub loop_end: Option<String>,
    pub prov_evidence: Option<Vec<J>>,
    pub reuse_severity: Option<Vec<J>>,
    pub used: usize,
    pub budget: usize,
}

fn prov_finish(pend: &Option<Pend>, x: &Lit, y: &str, null: f64, why: &str, st: &mut Stats) {
    let Some(p) = pend else { return };
    let bits = m_step_bits(&p.votes, p.tot, p.p_out, y, null);
    for r in &p.rows {
        st.prov_evidence.get_or_insert_with(Vec::new).push(jd(vec![
            ("token", r.get("token").unwrap().clone()), ("input", s(&dumps_lit(x))), ("pred", opt_s(p.pred.as_deref())), ("outcome", s(y)),
            ("ok", b(p.pred.as_deref() == Some(y))), ("ran", r.get("ran").unwrap().clone()), ("committed", b(p.committed)),
            ("share", f(round_n(p.share, 3))), ("p_out", f(round_n(p.p_out, 3))), ("args", r.get("args").unwrap().clone()),
            ("rival_preds", r.get("rival_preds").unwrap().clone()), ("sub_differ", r.get("sub_differ").unwrap().clone()),
            ("sep_w", r.get("sep_w").unwrap().clone()), ("sub_w", r.get("sub_w").unwrap().clone()), ("w_den", r.get("w_den").unwrap().clone()),
            ("bits", f(round_n(bits, 3))), ("why", s(why))]));
    }
}

/// The world side of the loop: probing, refusals, the schema's first probe and its facts.
pub trait Probing {
    /// `do_probe(x)`: Some(true) observed, Some(false) refused (free), None (harness error or budget).
    fn do_probe(&mut self, ctx: &mut Ctx, w: &mut World, used: &mut usize, x: &Lit) -> Option<bool>;
    fn first_probe(&mut self, examples: &[Lit]) -> Option<Lit>;
    fn rng(&mut self) -> &mut Random;
    fn digest(&mut self) -> String;
}

/// The output a world observation is compared on (`canon(world.v(y))`).
fn ycanon(view: bool, y: &Lit) -> String { if view { canon_l(&search::str_view(y)) } else { canon_l(y) } }

fn view_of(w: &World) -> bool { w.m2 && w.poc_out_kind().is_none() && w.out_kind() == Some("str") }

/// `reuse_severity`.
pub fn reuse_severity(ctx: &mut Ctx, w: &mut World, view: bool, st: &mut Stats, used: &mut usize, budget_n: usize, pr: &mut dyn Probing) {
    if st.loop_end.as_deref() != Some("stopped") { return; }
    let Some((hyps, p_out, ins, nobs)) = st.last_round.clone() else { return };
    let h = &hyps[0];
    let he = ctx.tree(h);
    let reg = open_thresholds(&he);
    for tok in provisional_tokens(ctx, h) {
        if *used >= budget_n { break; }
        let e = ctx.entry(&tok).clone();
        let done = e.get("severity_passed").is_some_and(J::truthy) || st.prov_evidence.as_ref().is_some_and(|ev| ev.iter().any(|v| {
            v.get("token").and_then(J::as_str) == Some(tok.as_str()) && v.get("committed").is_some_and(J::truthy) && v.get("ran").is_some_and(J::truthy)
                && v.get("ok").is_some_and(J::truthy) && v.get("sub_differ").is_some_and(J::truthy)
        }));
        if done { continue; }
        let mut pick: Option<(usize, String, f64)> = None;
        let subs = substitutes(ctx, &tok, h, &ins, nobs);
        'outer: for (bb, desc, body) in subs.iter() {
            for q in nobs..ins.len() {
                let d = h.pred(q);
                if d.is_empty() || in_region(ctx.lib, &reg, &ins[q]) { continue; }
                let a = canon_v(&first_max(&d).unwrap().0);
                let (votes, unknown) = vote(&hyps, q, Some(300));
                let tot = fsum(votes.iter().map(|v| v.1)) + unknown;
                if !(tot > 0.0 && votes.iter().find(|v| v.0 == a).map_or(0.0, |v| v.1) / tot >= AGREE && p_out < 0.2) { continue; }
                if token_args(ctx, &he, &tok, &ins[q]).0 != Some(true) { continue; }
                if let Some(v) = with_body(ctx, view, &he, &tok, body, &ins[q]) {
                    if v != a { pick = Some((q, desc.clone(), *bb)); break 'outer; }
                }
            }
        }
        st.reuse_severity.get_or_insert_with(Vec::new).push(jd(vec![("token", s(&tok)), ("probe", J::Null), ("substitute", J::Null)]));
        let Some((q, desc, bb)) = pick else {
            ctx.log.push(format!("severity on reuse of {tok}: no registered substitute separates at a committed candidate"));
            continue;
        };
        let x = ins[q].clone();
        let pend = prov_commit(ctx, view, &hyps, &ins, nobs, &x, p_out);
        let r = pr.do_probe(ctx, w, used, &x);
        if super::trace2::active() {
            tr_probe(ctx, w, &x, r, "severity", &format!("severity on reuse of {tok} (substitute {desc})"), vec![], Some((&hyps[..], &ins[..])), view);
        }
        let last = st.reuse_severity.as_mut().unwrap().last_mut().unwrap();
        if r != Some(true) {
            last.set("probe", s("not made"));
            break;
        }
        let why = format!("severity on reuse of {tok} (substitute {desc}, {} bits)", pyrt::float_repr(bb));
        if let Some(l) = ctx.log.last_mut() { l.push_str(&format!("   ({why})")); }
        let yraw = w.obs.last().unwrap().1.clone();
        let y = ycanon(view, &yraw);
        let null = vague1(&yraw, &w.obs[..w.obs.len() - 1]);
        prov_finish(&pend, &x, &y, null, &why, st);
        let ok = pend.as_ref().is_some_and(|p| p.pred.as_deref() == Some(y.as_str()));
        let last = st.reuse_severity.as_mut().unwrap().last_mut().unwrap();
        last.set("probe", s(&dumps_lit(&x)));
        last.set("substitute", s(&desc));
        last.set("pred", pend.as_ref().map_or(J::Null, |p| opt_s(p.pred.as_deref())));
        last.set("outcome", s(&y));
        last.set("ok", b(ok));
        if let Some(l) = ctx.log.last_mut() { l.push_str(if ok { " severity holds" } else { " severity FAILED (a committed failure of the entry)" }); }
    }
}

/// `exception_cover_pick(world, ins, nobs, cand_idx)`.
pub fn exception_cover_pick(ctx: &mut Ctx, w: &World, ins: &[Lit], nobs: usize, cand_idx: &[usize], rng: &mut Random) -> usize {
    let seen: Vec<Lit> = w.obs.iter().map(|(x, _)| x.clone()).collect();
    let nov: Vec<(usize, f64)> = cand_idx.iter().map(|&q| (q, novelty(&ins[q], &seen))).collect();
    let mut sv: Vec<f64> = nov.iter().map(|x| x.1).collect();
    sv.sort_by(|a, b| crate::order::fcmp(*a, *b));
    let med = sv[sv.len() / 2];
    let fb: Vec<usize> = nov.iter().filter(|x| x.1 >= med).map(|x| x.0).collect();
    let pick = |rng: &mut Random, v: &[usize]| v[rng.choice_index(v.len()).unwrap()];
    let vt = world_vtypes(ins, nobs);
    if vt.is_empty() { return pick(rng, &fb); }
    let envs: Vec<Vec<(String, Value)>> = ins.iter().map(input_env).collect();
    let ctx_vals: Vec<Vec<Option<Value>>> = vt.iter().map(|(k, _)| envs.iter().map(|en| en.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone())).collect()).collect();
    let flat = Lang::poc(ctx.lib);
    let prims = base_first_order(&flat);
    let consts = vec![(Ty::Int, (0..11).map(Value::Int).collect()), (Ty::Str, vec![]), (Ty::Bool, vec![])];
    let mut bank = Bank::new(&flat, BankArgs { ctx_vals, var_types: vt, consts, prims: Some(&prims), max_entries: 20000, max_str: 120000, exclude_ho: false, n: ins.len(), lam_present: vec![] }, vec![]);
    if bank.grow(&mut Bud::new(Some(30000)), 1_000_000_000, &mut NoCb).is_err() { return pick(rng, &fb); }
    let mut preds: Vec<(f64, Rc<Vec<Option<Value>>>)> = bank.seen_recs(Ty::Bool).iter().map(|&id| (bank.recs[id].bits, bank.recs[id].vec.clone())).collect();
    preds.sort_by(|a, b| crate::order::fcmp(a.0, b.0));
    preds.truncate(3000);
    let nc = cand_idx.len().max(1);
    let mut score: Vec<(usize, f64)> = Vec::new();
    for (bits, vec) in &preds {
        let mut sides: Vec<&Value> = Vec::new();
        for v in vec[..nobs].iter().flatten() { if !sides.iter().any(|x| py_eq(x, v)) { sides.push(v); } }
        if sides.len() == 2 { continue; }
        let hit: Vec<usize> = cand_idx.iter().copied().filter(|&q| vec[q].as_ref().is_some_and(|v| !sides.iter().any(|x| py_eq(x, v)))).collect();
        let need = if 0.1 * nc as f64 > 1.0 { 0.1 * nc as f64 } else { 1.0 };
        if (hit.len() as f64) < need { continue; }
        let wv = 2f64.powf(-bits) * hit.len() as f64 / nc as f64;
        for q in hit { bump(&mut score, &q, wv); }
    }
    if score.is_empty() { return pick(rng, &fb); }
    let top = score.iter().map(|x| x.1).fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    let best: Vec<usize> = cand_idx.iter().copied().filter(|q| score.iter().find(|x| x.0 == *q).map_or(0.0, |x| x.1) >= top * (1.0 - 1e-9)).collect();
    pick(rng, &best)
}

fn votes_share(hyps: &[Hyp], q: usize) -> (Vec<(String, f64)>, f64) {
    let (votes, unknown) = vote(hyps, q, Some(300));
    let tot = fsum(votes.iter().map(|v| v.1)) + unknown;
    (votes, tot)
}

pub struct Loop<'s> {
    pub budget_n: usize,
    pub used: usize,
    pub view: bool,
    pub stats: Stats,
    pub examples: &'s [Lit],
    pub lits: Vec<Lit>,
}

/// `live_loop`.
pub fn live_loop(ctx: &mut Ctx, w: &mut World, lp: &mut Loop, pr: &mut dyn Probing) -> R<()> {
    let v1 = ctx.cfg.v1;
    let mut pending_confirm: Option<(Option<String>, f64, f64, Hyp)> = None;
    let mut pending_scope: Option<J> = None;
    let mut confirmed = 0i64;
    let mut conf_bits = 0.0f64;
    let mut refusals = 0usize;
    let mut repeats = 0usize;
    let mut lit_queue = lp.lits.clone();
    if !v1 { lp.stats.loop_end = Some("budget".into()); }
    // trace v2 only: the rule behind each probe, its alternatives with their scores, and why the loop ended
    let tr = super::trace2::active();
    let mut end = "budget";
    while lp.used < lp.budget_n {
        let mut why = String::new();
        let mut rule = "";
        let mut alts: Vec<J> = Vec::new();
        let mut round: Option<(Vec<Hyp>, f64, Vec<Lit>, usize)> = None;
        let x: Option<Lit>;
        if w.obs.is_empty() {
            let mut xx = pr.first_probe(lp.examples);
            if xx.is_none() { xx = w.pool.first().cloned(); }
            if (xx.is_none() || refusals >= 3) && !lit_queue.is_empty() {
                xx = Some(lit_queue.remove(0));
                why = "literal example".into();
                rule = "literal";
            }
            if xx.is_none() { end = "no first probe"; break; }
            if why.is_empty() { why = "first probe".into(); rule = "first"; }
            x = xx;
        } else {
            let mut bud = Bud::new(Some(ctx.cfg.nodes));
            let rr = search_round(ctx, w, &mut bud, &[])?;
            lp.view = view_of(w);
            lp.stats.rounds += 1;
            lp.stats.nodes += bud.nodes;
            let (hyps, p_out, ins, nobs) = (rr.hyps, rr.p_out, rr.ins, rr.nobs);
            let cand_idx: Vec<usize> = (nobs..ins.len()).collect();
            if !hyps.is_empty() {
                round = Some((hyps.clone(), p_out, ins.clone(), nobs));
                lp.stats.last_round = round.clone();
            }
            pending_scope = None;
            if hyps.is_empty() && rr.last_near > 0 && !w.noise_allowed() && repeats < 2 && w.obs.len() >= 4 && lp.budget_n - lp.used >= 2 {
                x = Some(w.obs[w.obs.len() - 1 - repeats].0.clone());
                repeats += 1;
                why = "repeat check: is the world noisy?".into();
                rule = "repeat";
            } else if hyps.is_empty() || cand_idx.is_empty() {
                let pool_new: Vec<Lit> = if cand_idx.is_empty() { w.pool.clone() } else { cand_idx.iter().map(|&q| ins[q].clone()).collect() };
                x = if pool_new.is_empty() { None } else { let k = pr.rng().choice_index(pool_new.len()).unwrap(); Some(pool_new[k].clone()) };
                why = "no program fits yet; exploring".into();
                rule = "explore";
                if tr { alts = pool_new.iter().map(|z| tr_alt(z, None)).collect(); }
            } else {
                let mut shares = Vec::new();
                for &q in &cand_idx {
                    let (votes, tot) = votes_share(&hyps, q);
                    let mx = votes.iter().map(|v| v.1).fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
                    shares.push(if !votes.is_empty() && tot > 0.0 { mx / tot } else { 0.0 });
                }
                let agree = shares.iter().all(|s| *s >= AGREE) && p_out < 0.2;
                let masses = entry_mass(ctx, &hyps);
                let mut ms = masses.clone();
                ms.sort_by(|a, b| crate::order::fcmp(-a.1, -b.1));
                let rely: Vec<String> = ms.iter().filter(|x| x.1 >= 0.5).map(|x| x.0.clone()).collect();
                let untested: Vec<String> = rely.iter().filter(|t| !lp.stats.scope_tested.contains(t)).cloned().collect();
                let minsh = shares.iter().cloned().fold(f64::INFINITY, |a, b| if b < a { b } else { a });
                let mut line = format!("round {}: {} hypotheses, outside {:.2}, min share {:.2}; best {}", lp.stats.rounds, hyps.len(), p_out, minsh,
                                       super::driver::prefix(&show(&ctx.tree(&hyps[0])), 100));
                if !rely.is_empty() { line += &format!("; relies on {}", Lit::List(rely.iter().take(3).map(|t| Lit::Str(t.clone())).collect()).py_repr()); }
                ctx.log.push(line);
                if ctx.cfg.scope_probes && !untested.is_empty() && lp.budget_n - lp.used >= 2 {
                    let xt = untested[0].clone();
                    let (mut best, mut bm) = (None, -1.0f64);
                    for &q in &cand_idx {
                        let m = mi_indicator(ctx, &hyps, q, &xt, p_out);
                        pr_mi(m);
                        if tr { alts.push(tr_alt(&ins[q], Some(m))); }
                        if m > bm + 1e-12 { best = Some(q); bm = m; }
                    }
                    let mut mode = "mutual information";
                    if bm < 0.02 {
                        let seen: Vec<Lit> = w.obs.iter().map(|(x, _)| x.clone()).collect();
                        let mut defined = Vec::new();
                        for &q in &cand_idx {
                            let mut any = false;
                            for h in hyps.iter().take(50) {
                                if ctx.toks(h).iter().any(|t| *t == xt) && !h.pred(q).is_empty() { any = true; break; }
                            }
                            if any { defined.push(q); }
                        }
                        let pick = if defined.is_empty() { cand_idx.clone() } else { defined };
                        if tr { alts = pick.iter().map(|&q| tr_alt(&ins[q], Some(novelty(&ins[q], &seen)))).collect(); }
                        let mut bq = pick[0];
                        let mut bk = (novelty(&ins[bq], &seen), -(bq as i64));
                        for &q in &pick[1..] {
                            let k = (novelty(&ins[q], &seen), -(q as i64));
                            if k.0 > bk.0 || (k.0 == bk.0 && k.1 > bk.1) { bq = q; bk = k; }
                        }
                        best = Some(bq);
                        mode = "farthest from the evidence";
                    }
                    let bq = best.unwrap();
                    let he: Vec<Lit> = hyps.iter().take(300).map(|h| ctx.tree(h)).collect();
                    let (mut votes, mut votes_any): (Vec<(String, f64)>, Vec<(String, f64)>) = (vec![], vec![]);
                    for (h, e) in hyps.iter().take(300).zip(&he) {
                        if ctx.toks(h).iter().any(|t| *t == xt) {
                            let runs = if v1 { None } else { token_args(ctx, e, &xt, &ins[bq]).0 };
                            for (v, p) in h.pred(bq) {
                                let c = canon_v(&v);
                                bump(&mut votes_any, &c, h.w * p);
                                if runs != Some(false) { bump(&mut votes, &c, h.w * p); }
                            }
                        }
                    }
                    let pred = first_max(&votes).map(|x| x.0);
                    let pred_any = first_max(&votes_any).map(|x| x.0);
                    let xx = ins[bq].clone();
                    lp.stats.scope_tested.push(xt.clone());
                    let mass = masses.iter().find(|m| m.0 == xt).unwrap().1;
                    pending_scope = Some(if v1 {
                        jd(vec![("entry", s(&xt)), ("input", J::from_lit(&xx)), ("pred", opt_s(pred_any.as_deref())), ("mode", s(mode)), ("mi", f(round_n(bm, 3))), ("mass", f(round_n(mass, 3)))])
                    } else {
                        jd(vec![("entry", s(&xt)), ("input", J::from_lit(&xx)), ("pred", opt_s(pred.as_deref())), ("pred_any", opt_s(pred_any.as_deref())),
                                ("mode", s(mode)), ("mi", f(round_n(bm, 3))), ("mass", f(round_n(mass, 3)))])
                    });
                    why = format!("scope check of {xt} ({mode}, {bm:.2} bits)");
                    rule = if mode == "mutual information" { "scope_mi" } else { "scope_novelty" };
                    pending_confirm = None;
                    x = Some(xx);
                } else if agree && pending_confirm.is_none() && confirmed >= 1 && conf_bits >= VERIFY_BITS {
                    ctx.log.push(format!("hypotheses agree and the confirmations were predicted ({conf_bits:.1} bits); stopping after {} probes", lp.used));
                    if !v1 { lp.stats.loop_end = Some("stopped".into()); }
                    end = "stopped";
                    break;
                } else if agree || lp.budget_n - lp.used == 1 {
                    let q = exception_cover_pick(ctx, w, &ins, nobs, &cand_idx, pr.rng());
                    let xx = ins[q].clone();
                    let (votes, tot) = votes_share(&hyps, q);
                    let before = first_max(&votes).unwrap_or((String::new(), 0.0));
                    let bp = if votes.is_empty() { None } else { Some(before.0.clone()) };
                    pending_confirm = Some((bp, if tot > 0.0 { before.1 / tot } else { 0.0 }, p_out, hyps[0].clone()));
                    why = "confirmation".into();
                    rule = "confirm";
                    if tr { alts = cand_idx.iter().map(|&q| tr_alt(&ins[q], None)).collect(); }
                    x = Some(xx);
                } else {
                    let (mut best, mut bh) = (None, -1.0f64);
                    for &q in &cand_idx {
                        let e = search::eig(&hyps, q, p_out);
                        pr_eig(e);
                        if tr { alts.push(tr_alt(&ins[q], Some(e))); }
                        if e > bh + 1e-9 { best = Some(q); bh = e; }
                    }
                    x = Some(ins[best.unwrap()].clone());
                    why = format!("expected information {bh:.2} bits");
                    rule = "eig";
                    pending_confirm = None;
                }
            }
        }
        let Some(x) = x else { end = "no input to probe"; break };
        let pend = if v1 { None } else { round.as_ref().and_then(|r| prov_commit(ctx, lp.view, &r.0, &r.2, r.3, &x, r.1)) };
        let r = pr.do_probe(ctx, w, &mut lp.used, &x);
        if tr { tr_probe(ctx, w, &x, r, rule, &why, std::mem::take(&mut alts), round.as_ref().map(|r| (&r.0[..], &r.2[..])), lp.view); }
        match r {
            Some(false) => {
                refusals += 1;
                if refusals > 40 { end = "refusals"; break; }
                pending_confirm = None;
                pending_scope = None;
                continue;
            }
            None => { end = "probe failed"; break }
            Some(true) => {}
        }
        if let Some(l) = ctx.log.last_mut() { l.push_str(&format!("   ({why})")); }
        let yraw = w.obs.last().unwrap().1.clone();
        let y = ycanon(lp.view, &yraw);
        let prior_obs = &w.obs[..w.obs.len() - 1];
        if pend.is_some() {
            let null = vague1(&yraw, prior_obs);
            prov_finish(&pend, &x, &y, null, &why, &mut lp.stats);
        }
        if let Some(mut ps) = pending_scope.take() {
            let pred = ps.get("pred").and_then(J::as_str).map(str::to_string);
            let ok = if v1 { J::Bool(pred.as_deref() == Some(y.as_str())) } else { pred.as_ref().map_or(J::Null, |p| J::Bool(*p == y)) };
            ps.set("ok", ok.clone());
            if !v1 {
                let pa = ps.get("pred_any").and_then(J::as_str).map(str::to_string);
                ps.set("ok_any", b(pa.as_deref() == Some(y.as_str())));
            }
            let inp = ps.get("input").unwrap().dumps();
            ps.set("input", s(&inp));
            lp.stats.scope_events.push(ps);
            let tail = if v1 {
                if ok.truthy() { " scope holds" } else { " scope FAILED" }
            } else {
                match ok { J::Bool(true) => " scope holds", J::Bool(false) => " scope check missed (the programs using the entry mispredicted; the entry is not refuted)", _ => " scope not exercised" }
            };
            if let Some(l) = ctx.log.last_mut() { l.push_str(tail); }
        }
        if let Some((pred, share, po, top)) = pending_confirm.take() {
            let ok = pred.as_deref() == Some(y.as_str());
            let v = vague1(&yraw, prior_obs);
            let surprise = -(if v > 1e-30 { v } else { 1e-30 }).log2();
            lp.stats.conf_events.push(jd(vec![("input", s(&dumps_lit(&x))), ("pred", opt_s(pred.as_deref())), ("share", f(round_n(share, 3))),
                                             ("p_out", f(round_n(po, 3))), ("ok", b(ok)), ("surprise_bits", f(round_n(surprise, 2)))]));
            lp.stats.conf_tops.push(if ok { Some(top) } else { None });
            if ok {
                confirmed += 1;
                conf_bits += surprise;
                if let Some(l) = ctx.log.last_mut() { l.push_str(&format!(" confirmed ({surprise:.1} bits)")); }
            } else {
                confirmed = 0;
                conf_bits = 0.0;
                if let Some(l) = ctx.log.last_mut() { l.push_str(" confirmation FAILED"); }
            }
        }
    }
    if let Some(c) = super::trace2::cur().filter(|_| tr) {
        super::trace2::step("stop", c, jd(vec![("reason", s(end)), ("probes_used", i(lp.used as i64)), ("budget", i(lp.budget_n as i64)), ("confirmed", i(confirmed)),
                                               ("conf_bits", super::trace2::num(conf_bits))]), c);
    }
    Ok(())
}

thread_local! {
    /// EIG and MI values computed since the last probe (the dumper's comparison fields), as float repr.
    pub static DECISION_VALUES: std::cell::RefCell<(Vec<String>, Vec<String>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}
fn pr_eig(e: f64) { DECISION_VALUES.with(|d| d.borrow_mut().0.push(pyrt::float_repr(e))); }
fn pr_mi(m: f64) { DECISION_VALUES.with(|d| d.borrow_mut().1.push(pyrt::float_repr(m))); }
pub fn take_decision_values() -> (Vec<String>, Vec<String>) { DECISION_VALUES.with(|d| std::mem::take(&mut *d.borrow_mut())) }

// ============================================================================================ trace v2 (A6)
// Writers of the discovery history; called only when `trace2::active()`, and read by no decision.

/// A probe alternative: its input, its score under the rule, and who suggested it (`noetic`; LLM suggestions add `llm`
/// with the model's `hypothesis` text).
fn tr_alt(x: &Lit, score: Option<f64>) -> J { jd(vec![("input", J::from_lit(x)), ("score", score.map_or(J::Null, super::trace2::num)), ("source", s("noetic"))]) }

/// One live hypothesis as the trace holds it: prefix text (null outside the prefix grammar), tree, bits, posterior
/// weight, source, shape, values on the state's contexts and, for a noisy program, its distributions.
fn tr_hyp(ctx: &Ctx, h: &Hyp, repr: &str, source: &str) -> J {
    let num = super::trace2::num;
    let vj = |v: &Option<Value>| v.as_ref().map_or(J::Null, |v| J::from_lit(&v.to_lit()));
    let mut d = jd(vec![("prefix", super::prefix::to_prefix(&ctx.tree(h)).map_or(J::Null, |p| s(&p))), ("tree", s(repr)), ("bits", num(h.bits)), ("w", num(h.w)),
                        ("source", s(source)), ("shape", s(h.shape)), ("vals", jl(h.vals.iter().map(vj).collect()))]);
    if let Some(ds) = &h.dist {
        d.set("dist", jl(ds.iter().map(|(q, ps)| jl(vec![i(*q as i64), jl(ps.iter().map(|(v, p)| jl(vec![J::from_lit(&v.to_lit()), num(*p)])).collect())])).collect()));
    }
    d
}

/// A search round as a step: the state it leads to holds the scored hypotheses; the action holds the proposal batch
/// (cache key, each candidate line with its outcome and reason) when the stage ran.
#[allow(clippy::too_many_arguments)]
fn tr_search(ctx: &Ctx, w: &World, hs: &[Hyp], reprs: &[String], stage_of: &[&'static str], ins: &[Lit], nobs: usize, p_out: f64, batch: Option<J>, fin: bool, nodes: i64) {
    let Some(prev) = super::trace2::cur() else { return };
    let both = propose::SRC_ENUM | propose::SRC_LLM;
    let hyps: Vec<J> = hs.iter().zip(reprs).map(|(h, r)| {
        let src = if h.src & both == both { "both" } else { stage_of.get(h.uid).copied().unwrap_or("carried") };
        tr_hyp(ctx, h, r, src)
    }).collect();
    let id = super::trace2::state_full(&w.obs, ins, nobs, Some(p_out), hyps);
    // the model's reasoning text, when a stage gives one; null otherwise
    let batch = batch.map(|mut b| { if b.get("reasoning").is_none() { b.set("reasoning", J::Null); } b });
    super::trace2::step("search", prev, jd(vec![("proposal", batch.unwrap_or(J::Null)), ("final", b(fin)), ("nodes", i(nodes)), ("n_fresh", i(stage_of.len() as i64)),
                                                ("n_hyps", i(hs.len() as i64))]), id);
    super::trace2::set_cur(id);
}

/// A probe as a step (chosen input, rule, alternatives with their scores, result), then, when it was observed and the
/// round's hypotheses predicted it, the refutation: the hypotheses whose prediction at the input misses the output.
#[allow(clippy::too_many_arguments)]
fn tr_probe(ctx: &Ctx, w: &World, x: &Lit, r: Option<bool>, rule: &str, why: &str, alts: Vec<J>, round: Option<(&[Hyp], &[Lit])>, view: bool) {
    let _ = ctx;
    let Some(cur) = super::trace2::cur() else { return };
    let mut a = jd(vec![("input", J::from_lit(x)), ("rule", s(rule)), ("why", s(why)), ("alternatives", jl(alts))]);
    match r {
        Some(true) => {
            let y = w.obs.last().unwrap().1.clone();
            a.set("result", s("observed"));
            a.set("output", J::from_lit(&y));
            let s1 = super::trace2::state_derived(Some(&w.obs), cur, &[], None);
            super::trace2::step("probe", cur, a, s1);
            super::trace2::set_cur(s1);
            let Some((hyps, ins)) = round else { return };
            if hyps.is_empty() || super::trace2::n_hyps(cur) != Some(hyps.len()) { return; }
            let Some(q) = idx_of(ins, x) else { return };
            let yc = ycanon(view, &y);
            let (mut drop, mut rows) = (Vec::new(), Vec::new());
            for (j, h) in hyps.iter().enumerate() {
                let p = h.pred(q);
                let why = if p.is_empty() { "undefined" } else if !p.iter().any(|(v, _)| canon_v(v) == yc) { "mispredicted" } else { continue };
                drop.push(j);
                rows.push(jd(vec![("i", i(j as i64)), ("why", s(why)), ("pred", top_pred(h, q).map_or(J::Null, |c| s(&c)))]));
            }
            let s2 = super::trace2::state_derived(Some(&w.obs), s1, &drop, None);
            super::trace2::step("refute", s1, jd(vec![("input", J::from_lit(x)), ("output", J::from_lit(&y)), ("dropped", jl(rows)), ("n_before", i(hyps.len() as i64)),
                                                     ("n_after", i((hyps.len() - drop.len()) as i64))]), s2);
            super::trace2::set_cur(s2);
        }
        Some(false) => { a.set("result", s("refused")); super::trace2::step("probe", cur, a, cur); }
        None => { a.set("result", s("failed")); super::trace2::step("probe", cur, a, cur); }
    }
}

/// The executions of the program the answer would admit: its outputs on the world's inputs (observed, pool, tests)
/// and on generated inputs of the same shape; skipped when an earlier program in the file behaved the same on them.
fn tr_execs(ctx: &mut Ctx, w: &World, h: &Hyp, ins: &[Lit], status: &str) {
    if !ctx.fns.has(&h.expr) { return; }
    let Some(t0) = ins.first() else { return };
    let e = ctx.tree(h);
    let lib = ctx.lib;
    let mut run = |x: &Lit| {
        let v = ctx.fns.predict(lib, w, &h.expr, x);
        if super::guard::on() { super::guard::clear_pending(); }
        v.map_or(J::Null, |v| J::from_lit(&v.to_lit()))
    };
    let sig = super::trace2::shape_sig(t0);
    let gen: Vec<(J, J)> = super::trace2::gen_inputs(t0).iter().map(|x| (J::from_lit(x), run(x))).collect();
    let key = format!("{sig}\u{1}{}", jl(gen.iter().map(|r| r.1.clone()).collect()).dumps());
    if !super::trace2::new_behaviour(&key) { return; }
    let mut seen: Vec<String> = Vec::new();
    let mut rows = Vec::new();
    for x in ins {
        let k = lkey(x);
        if seen.contains(&k) { continue; }
        seen.push(k);
        rows.push((J::from_lit(x), run(x)));
    }
    super::trace2::exec(super::prefix::to_prefix(&e).ok().as_deref(), &e.py_repr(), status, &sig, rows, gen);
}

// ============================================================================================ the answer
fn unview(w: &World, view: bool, v: Lit) -> Lit {
    let Lit::Str(st) = &v else { return v };
    if !view { return v; }
    let ys: Vec<&Lit> = w.obs.iter().map(|(_, y)| y).collect();
    let intstr = |x: &str| { let b0 = x.strip_prefix('-').unwrap_or(x); !b0.is_empty() && b0.chars().all(|c| c.is_ascii_digit()) };
    if intstr(st) && ys.iter().any(|y| matches!(y, Lit::Int(_))) && !ys.iter().any(|y| matches!(y, Lit::Str(t) if intstr(t))) {
        if let Ok(n) = st.parse::<i64>() { return Lit::Int(n); }
    }
    if (st == "true" || st == "false") && ys.iter().any(|y| matches!(y, Lit::Bool(_))) { return Lit::Bool(st == "true"); }
    v
}

/// `SV.fallback(world, x)`.
pub fn fallback(w: &World, x: &Lit) -> Lit {
    if w.obs.is_empty() { return Lit::None; }
    let steps = w.out_kind() == Some("steps");
    let mut cnt: Vec<(String, f64)> = Vec::new();
    for (_, y) in &w.obs {
        if steps { for o in y.items().unwrap_or(&[]) { bump(&mut cnt, &canon_l(o), 1.0); } } else { bump(&mut cnt, &canon_l(y), 1.0); }
    }
    let c = J::loads(&first_max(&cnt).unwrap().0).unwrap().to_lit().unwrap();
    if steps {
        let n = w.seq_of(x).map_or(1, |s| if s.is_empty() { 1 } else { s.len() });
        return Lit::List(vec![c; n]);
    }
    c
}

/// `_dominance(world, hyps)`.
fn dominance(ctx: &mut Ctx, w: &World, hyps: &[Hyp]) -> (f64, Vec<Option<String>>) {
    let pool = w.pool.clone();
    let tp: Vec<Option<String>> = pool.iter().map(|x| ctx.predict(w, &hyps[0], x).map(|v| canon_v(&v))).collect();
    let mut dom = 0.0;
    for g in hyps.iter().take(300) {
        let mut same = true;
        for (x, a) in pool.iter().zip(&tp) {
            if let Some(a) = a {
                if let Some(bv) = ctx.predict(w, g, x) { if canon_v(&bv) != *a { same = false; break; } }
            }
        }
        if same { dom += g.w; }
    }
    (dom, tp)
}

/// `verify(world, hyps, p_out, stats)` (8d905d46: information only; v1: the admission check).
fn verify(ctx: &mut Ctx, w: &World, hyps: &[Hyp], p_out: f64, st: &Stats) -> J {
    let evs = &st.conf_events;
    let mut r = jd(vec![("passed", b(false)), ("converged", b(false)), ("bits", f(0.0)), ("confirmations", i(0)), ("why", J::Null)]);
    if hyps.is_empty() { r.set("why", s("no program")); return r; }
    let v1 = ctx.cfg.v1;
    let (dom, tp) = dominance(ctx, w, hyps);
    r.set("converged", b(p_out < 0.2 && dom >= 0.5));
    r.set("dominance", f(round_n(dom, 4)));
    let ok = |e: &J| e.get("ok").is_some_and(J::truthy);
    let out = |mut r: J, why: &str| { r.set("why", s(why)); r };
    if evs.is_empty() || !evs.iter().any(ok) { return out(r, "no confirmation predicted"); }
    if !ok(evs.last().unwrap()) { return out(r, "last confirmation failed"); }
    let last_fail = evs.iter().rposition(|e| !ok(e)).map_or(-1, |p| p as i64);
    let run: Vec<&J> = evs[(last_fail + 1) as usize..].iter().filter(|e| ok(e)).collect();
    r.set("confirmations", i(run.len() as i64));
    let bits_sum = fsum(run.iter().map(|e| e.get("surprise_bits").and_then(J::as_f64).unwrap_or(0.0)));
    r.set("bits", f(round_n(bits_sum, 2)));
    let rb = round_n(bits_sum, 2);
    let exhausted = st.used >= st.budget;
    let budget = format!("probe budget {} ({} of {} probes)", if exhausted { "exhausted" } else { "not exhausted" }, st.used, st.budget);
    let nconf = run.len();
    if run.iter().any(|e| e.get("share").and_then(J::as_f64).unwrap() < AGREE || e.get("p_out").and_then(J::as_f64).unwrap() >= 0.2) {
        return out(r, &if v1 { "confirmation predicted without agreement".to_string() } else {
            format!("confirmation predicted without agreement (in-world evidence {rb:.1} of {VERIFY_BITS:.0} bits from {nconf} confirmation(s); {budget})") });
    }
    if (if v1 { bits_sum } else { rb }) < VERIFY_BITS {
        return out(r, &if v1 { "confirmations not informative (a frequency guess would have made them)".to_string() } else {
            format!("in-world evidence {rb:.1} of {VERIFY_BITS:.0} bits from {nconf} predicted confirmation(s); {budget}") });
    }
    if p_out >= 0.2 { return out(r, "outside share too large"); }
    if dom < 0.5 { return out(r, "final behaviour not dominant"); }
    let Some(top_then) = st.conf_tops[evs.len() - 1].clone() else { return out(r, "no confirming program") };
    let pool = w.pool.clone();
    for (x, a) in pool.iter().zip(&tp) {
        if let Some(a) = a {
            if let Some(bv) = ctx.predict(w, &top_then, x) { if canon_v(&bv) != *a { return out(r, "final program differs from the confirmed one on the pool"); } }
        }
    }
    r.set("passed", b(true));
    out(r, if v1 { "" } else { "in-world check passed (information only; admission is provisional)" })
}

/// `surviving_rivals(world, hyps, p_out)`.
fn surviving_rivals(ctx: &mut Ctx, w: &World, hyps: &[Hyp], p_out: f64) -> Vec<Hyp> {
    let he = ctx.tree(&hyps[0]);
    let reg = open_thresholds(&he);
    let pool = w.pool.clone();
    let mut beh: Vec<(Lit, String)> = Vec::new();
    for x in &pool {
        if let Some(a) = ctx.predict(w, &hyps[0], x) { if !in_region(ctx.lib, &reg, x) { beh.push((x.clone(), canon_v(&a))); } }
    }
    let mut out = Vec::new();
    for g in hyps.iter().take(300).skip(1) {
        if (1.0 - p_out) * g.w < RIVAL_EPS { continue; }
        let mut same = true;
        for (x, a) in &beh {
            if let Some(bv) = ctx.predict(w, g, x) { if canon_v(&bv) != *a { same = false; break; } }
        }
        if !same { out.push(g.clone()); }
    }
    out
}

/// `out_of_range(e, hyps, t, ins, tidx, ctx)`.
fn out_of_range(ctx: &mut Ctx, e: &J, hyps: &[Hyp], t: &str, ins: &[Lit], tidx: &[Option<usize>]) -> J {
    let Some(vr) = e.get("reliability").and_then(|r| r.get("verified_range")).filter(|v| v.truthy()) else { return J::Null };
    let mut h = None;
    for g in hyps.iter().take(50) { if ctx.toks(g).iter().any(|x| x == t) { h = Some(g.clone()); break; } }
    let Some(h) = h else { return J::Null };
    let he = ctx.tree(&h);
    // first application of t outside any binder (ML.walk with bound names)
    let mut app: Option<Lit> = None;
    walk_bound(ctx.lang, &he, false, &mut |node: &Lit, bound: bool| { if app.is_none() && node.head() == Some(t) && !bound { app = Some(node.clone()); } });
    let Some(app) = app else { return J::Null };
    let mut out = false;
    for (k, a) in kids(&app).iter().enumerate() {
        let Some(r) = vr.get(HOLE_NAMES[k.min(2)]).filter(|r| r.truthy()) else { continue };
        if head(a) != Some("var") { continue; }
        let name = kids(a)[0].as_str().unwrap_or("").to_string();
        for j in tidx.iter().flatten() {
            let en = input_env(&ins[*j]);
            let Some((_, v)) = en.iter().find(|(kk, _)| *kk == name) else { continue };
            if let (Some(mn), Some(mx), Value::Int(x)) = (r.get("min").and_then(J::as_f64), r.get("max").and_then(J::as_f64), v) {
                if !(mn <= *x as f64 && (*x as f64) <= mx) { out = true; }
            }
            let len = match v { Value::Str(s0) => Some(s0.chars().count()), Value::List(l) | Value::Tuple(l) => Some(l.len()), _ => None };
            if let (Some(mn), Some(mx), Some(n)) = (r.get("min_len").and_then(J::as_f64), r.get("max_len").and_then(J::as_f64), len) {
                if !(mn <= n as f64 && (n as f64) <= mx) { out = true; }
            }
        }
    }
    b(out)
}

pub struct Answer { pub preds: Vec<Lit>, pub conf: Vec<f64>, pub theory: String, pub extra: Vec<(&'static str, J)>, pub sol: J, pub final_hyps: Vec<Hyp> }

/// `program_answer(world, ctx, tests, goal, kind, cfg, rng, deadline, log, stats)` (no goal: none of the target
/// worlds has one; a goal world is refused).
pub fn program_answer(ctx: &mut Ctx, w: &World, tests: &[Lit], goal: bool, kind: Option<&str>, st: &mut Stats) -> R<Answer> {
    if goal { return Err("goal planning is not ported (no phase 4 target world has a GOAL)".into()); }
    let v1 = ctx.cfg.v1;
    let mut bud = Bud::new(Some((ctx.cfg.nodes as f64 * ctx.cfg.final_mult) as i64));
    let (hyps, p_out, ins, _nobs, shapes) = if !w.obs.is_empty() {
        let r = search_round(ctx, w, &mut bud, tests)?;
        (r.hyps, r.p_out, r.ins, r.nobs, Some(r.shapes))
    } else { (vec![], 1.0, vec![], 0, None) };
    let view = view_of(w);
    let tidx: Vec<Option<usize>> = tests.iter().map(|x| idx_of(&ins, x)).collect();
    let (mut preds, mut conf, mut abst) = (vec![], vec![], vec![]);
    for (x, ti) in tests.iter().zip(&tidx) {
        let (votes, unknown) = match ti { Some(q) if !hyps.is_empty() => vote(&hyps, *q, None), _ => (vec![], 1.0) };
        let tot = fsum(votes.iter().map(|v| v.1)) + unknown;
        if !votes.is_empty() && tot > 0.0 {
            let (k, wv) = first_max(&votes).unwrap();
            preds.push(unview(w, view, J::loads(&k).unwrap().to_lit().unwrap()));
            let c = (1.0 - p_out) * wv / tot;
            let c = if c > 0.01 { c } else { 0.01 };
            conf.push(round_n(if c < 0.99 { c } else { 0.99 }, 3));
            abst.push(false);
        } else {
            let kx = lkey(x);
            let seen = w.obs.iter().find(|(xx, _)| lkey(xx) == kx).map(|(_, y)| y.clone());
            conf.push(if seen.is_some() { 0.5 } else { 0.02 });
            preds.push(seen.unwrap_or_else(|| fallback(w, x)));
            abst.push(true);
        }
    }
    let top_e = hyps.first().map(|h| ctx.tree(h));
    let mut region_abstain = vec![];
    let mut prov_used = vec![];
    if !v1 {
        let region = top_e.as_ref().map_or(vec![], open_thresholds);
        for (k, x) in tests.iter().enumerate() {
            if in_region(ctx.lib, &region, x) { abst[k] = true; preds[k] = Lit::None; conf[k] = 0.02; region_abstain.push(k); }
        }
        prov_used = if hyps.is_empty() { vec![] } else { provisional_tokens(ctx, &hyps[0]) };
        if !prov_used.is_empty() { for c in conf.iter_mut() { if PROVISIONAL_CONF_CAP < *c { *c = PROVISIONAL_CONF_CAP; } } }
    }
    let mut by_node: Vec<&Hyp> = hyps.iter().collect();
    by_node.sort_by_key(|h| h.node);
    let mut firsts: Vec<(String, J)> = Vec::new();
    for h in by_node {
        let vec: Vec<J> = tidx.iter().map(|q| q.and_then(|q| top_pred(h, q)).map_or(J::Null, |c| J::Str(c))).collect();
        let key = J::List(vec).dumps();
        if !firsts.iter().any(|x| x.0 == key) && firsts.len() < 400 { firsts.push((key, jl(vec![i(h.node), J::Null]))); }
    }
    let mut theory = match (&hyps.first(), &top_e) {
        (Some(h), Some(e)) => {
            let mut t = format!("{}: {} (weight {:.2} of {} programs; outside the language {:.2})", h.shape, super::driver::prefix(&show(e), 900), h.w, hyps.len(), p_out);
            if !v1 {
                let region = open_thresholds(e);
                if !region.is_empty() {
                    let claims: Vec<String> = unresolved_regions(e).items().unwrap().iter().map(|u| u.get("claim").unwrap().as_str().unwrap().to_string()).collect();
                    t += &format!("; claimed {} (unresolved region: abstains inside)", claims.join("; "));
                }
                if !prov_used.is_empty() {
                    t += &format!("; rests on provisional entries {} (confidence capped at {})", Lit::List(prov_used.iter().map(|x| Lit::Str(x.clone())).collect()).py_repr(), pyrt::float_repr(PROVISIONAL_CONF_CAP));
                }
            }
            t
        }
        _ => "no program within the search budget explains the observations; predictions are guesses".to_string(),
    };
    let _ = &mut theory;
    let masses = entry_mass(ctx, &hyps);
    let mut scope: Vec<(J, J)> = Vec::new();
    for (t, m) in &masses {
        let e = ctx.entry(t).clone();
        let tested = st.scope_events.iter().rev().find(|ev| ev.get("entry").and_then(J::as_str) == Some(t.as_str())).cloned();
        let oor = out_of_range(ctx, &e, &hyps, t, &ins, &tidx);
        scope.push((s(t), jd(vec![("score", f(round_n((1.0 - p_out) * m, 4))), ("provenance", e.get("provenance").cloned().unwrap_or(J::Null)),
                                   ("tested", b(tested.is_some())), ("purpose_ok", tested.map_or(J::Null, |ev| ev.get("ok").cloned().unwrap_or(J::Null))),
                                   ("out_of_range", oor)])));
    }
    let mut top_used: Vec<String> = if hyps.is_empty() { vec![] } else { ctx.toks(&hyps[0]).to_vec() };
    top_used.sort();
    let chk = verify(ctx, w, &hyps, p_out, st);
    let n_ok = st.conf_events.iter().filter(|e| e.get("ok").is_some_and(J::truthy)).count() as i64;
    let mut uniq: Vec<Lit> = Vec::new();
    for (x, _) in &w.obs { if !uniq.iter().any(|u| lkey(u) == lkey(x)) { uniq.push(x.clone()); } }
    let top_fields = |ctx: &Ctx, sol: &mut J| {
        if let Some(h) = hyps.first() {
            sol.set("expr", J::from_lit(&h.expr.to_lit(ctx.lib)));
            sol.set("shape", s(h.shape));
            sol.set("out_type", opt_s(kind));
            sol.set("vtypes", J::Dict(world_vtypes(&uniq, uniq.len()).into_iter().map(|(k, t)| (s(&k), s(t.name()))).collect()));
            sol.set("inputs", jl(uniq.iter().map(J::from_lit).collect()));
            sol.set("actions", w.action_alphabet().map_or(J::Null, |a| jl(a.iter().map(J::from_lit).collect())));
            sol.set("weight", f(round_n(h.w, 3)));
            sol.set("p_out", f(round_n(p_out, 3)));
        }
    };
    let common = |extra: &mut Vec<(&'static str, J)>| {
        extra.push(("abstain", jl(abst.iter().map(|x| b(*x)).collect())));
        extra.push(("p_out", f(round_n(p_out, 3))));
        extra.push(("n_hyps", i(hyps.len() as i64)));
        extra.push(("shapes", shapes.as_ref().map_or(jl(vec![]), |v| jl(v.iter().map(|x| s(x)).collect()))));
        extra.push(("model_formed", b(!hyps.is_empty())));
        extra.push(("final_nodes", i(bud.nodes)));
        extra.push(("final_cpu", J::Null));
        extra.push(("firsts", J::Dict(firsts.iter().map(|(k, v)| (s(k), v.clone())).collect())));
        extra.push(("goal_read", J::Null));
        extra.push(("best", top_e.as_ref().map_or(J::Null, |e| s(&super::driver::prefix(&show(e), 300)))));
        extra.push(("best_node", hyps.first().map_or(J::Null, |h| i(h.node))));
        extra.push(("used_entries", jl(top_used.iter().map(|x| s(x)).collect())));
        extra.push(("scope", J::Dict(scope.clone())));
        extra.push(("scope_events", jl(st.scope_events.clone())));
        extra.push(("conf_events", jl(st.conf_events.clone())));
    };
    let mut extra: Vec<(&'static str, J)> = Vec::new();
    let sol;
    if v1 {
        let verified = chk.get("passed").is_some_and(J::truthy);
        let why = if verified { J::Null } else { chk.get("why").cloned().unwrap_or(J::Null) };
        let mut so = jd(vec![("verified", b(verified)), ("why_not", why.clone()), ("confirmations", i(n_ok))]);
        top_fields(ctx, &mut so);
        common(&mut extra);
        extra.push(("verified", b(verified)));
        extra.push(("why_not_verified", why));
        extra.push(("view", if view { s("str") } else { J::Null }));
        extra.push(("search_nodes", i(st.nodes + bud.nodes)));
        sol = so;
    } else {
        let why_not = chk.get("why").cloned().unwrap_or(J::Null);
        let converged = chk.get("converged").is_some_and(J::truthy);
        let tier = if converged { s("provisional") } else { J::Null };
        let rivals = if !hyps.is_empty() && converged { surviving_rivals(ctx, w, &hyps, p_out) } else { vec![] };
        let in_world = jd(["passed", "converged", "dominance", "bits", "confirmations", "why"].iter().map(|k| (*k, chk.get(k).cloned().unwrap_or(J::Null))).collect());
        let ur = top_e.as_ref().map_or(jl(vec![]), unresolved_regions);
        let pe = jl(st.prov_evidence.clone().unwrap_or_default());
        let pu = jl(prov_used.iter().map(|x| s(x)).collect());
        let mut so = jd(vec![("verified", b(false)), ("why_not", why_not.clone()), ("confirmations", i(n_ok)), ("tier", tier.clone()), ("in_world", in_world.clone()),
                             ("rivals", jl(rivals.iter().map(|g| J::from_lit(&g.expr.to_lit(ctx.lib))).collect())), ("unresolved_region", ur.clone()),
                             ("prov_evidence", pe.clone()), ("provisional_used", pu.clone())]);
        top_fields(ctx, &mut so);
        common(&mut extra);
        extra.push(("verified", b(false)));
        extra.push(("why_not_verified", why_not));
        extra.push(("tier", tier));
        extra.push(("in_world", in_world));
        extra.push(("n_rivals", i(rivals.len() as i64)));
        extra.push(("rival_weights", jl(rivals.iter().map(|g| f(round_n((1.0 - p_out) * g.w, 4))).collect())));
        extra.push(("unresolved_region", ur));
        extra.push(("region_abstain", jl(region_abstain.iter().map(|k| i(*k as i64)).collect())));
        extra.push(("provisional_used", pu));
        extra.push(("prov_evidence", pe));
        extra.push(("reuse_severity", jl(st.reuse_severity.clone().unwrap_or_default())));
        extra.push(("loop_end", opt_s(st.loop_end.as_deref())));
        extra.push(("view", if view { s("str") } else { J::Null }));
        extra.push(("search_nodes", i(st.nodes + bud.nodes)));
        extra.extend(ctx.l3.summary());
        sol = so;
    }
    if super::trace::active() {
        let progs: Vec<(Lit, f64, f64, &str)> = hyps.iter().map(|h| (h.expr.to_lit(ctx.lib), h.bits, h.w, h.shape)).collect();
        let verified = chk.get("passed").is_some_and(J::truthy);
        let tier = sol.get("tier").and_then(J::as_str).unwrap_or("").to_string();
        super::trace::final_programs(&super::trace::current_world(), verified, &tier, &progs);
    }
    if super::trace2::active() {
        let verified = sol.get("verified").is_some_and(J::truthy);
        let prov = sol.get("tier").and_then(J::as_str) == Some("provisional");
        if let Some(h) = hyps.first().filter(|_| verified || prov) { tr_execs(ctx, w, h, &ins, if verified { "verified" } else { "provisional" }); }
    }
    Ok(Answer { preds, conf, theory, extra, sol, final_hyps: hyps })
}

/// `ML.walk` with whether any name is bound at each node (lambda variables; machine state names).
fn walk_bound(lang: &Lang, e: &Lit, bound: bool, f: &mut dyn FnMut(&Lit, bool)) {
    f(e, bound);
    let Lit::Tuple(v) = e else { return };
    let h = v.first().and_then(|h| h.as_str()).unwrap_or("");
    match h {
        "var" | "const" => {}
        "lam" => if let Some(x) = v.get(1) { walk_bound(lang, x, bound, f) },
        "scan_vis" => if let Some(Lit::Dict(d)) = v.get(2) {
            let nb = v.get(1).and_then(|i| i.items()).is_some_and(|i| !i.is_empty());
            for (_, row) in d { for x in row.items().unwrap_or(&[]) { walk_bound(lang, x, nb, f) } }
        },
        "scan_hid" => {
            if let Some(x) = v.get(2) { walk_bound(lang, x, true, f); }
            if let Some(x) = v.get(3) { if *x != Lit::None { walk_bound(lang, x, true, f); } }
        }
        "table" => if let Some(x) = v.get(1) { walk_bound(lang, x, bound, f) },
        "thresh" => for k in [1, 4, 5] { if let Some(x) = v.get(k) { walk_bound(lang, x, bound, f) } },
        _ => {
            let p = lang.by_name.get(h).map(|p| &lang.prods[*p]);
            for (k, a) in v[1..].iter().enumerate() {
                if !matches!(a, Lit::Tuple(_)) { continue; }
                let lam = p.and_then(|p| p.args.get(k)).is_some_and(|x| matches!(x, super::lang::Arg::L(_)));
                if lam && a.head() == Some("lam") { walk_bound(lang, &a.items().unwrap()[1], true, f); } else { walk_bound(lang, a, bound, f); }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! m2_test.py checks that live in the M2 layer: `test_l1_rule_parts` (count M, open thresholds, entry guards)
    //! and `test_l3_carry` (i)-(vii).
    use super::*;

    fn x() -> Lit { Lit::parse("('var', 'x')").unwrap() }
    fn p(s: &str) -> Lit { Lit::parse(s).unwrap() }

    #[test]
    fn l1_rule_parts() {
        let bm = m_step_bits(&[("5".into(), 0.9)], 1.0, 0.0, "7", 0.01);
        assert!((bm - 0.05f64.log2()).abs() < 1e-9, "count M: a miss with p_out 0 is floored at phi");
        let bm = m_step_bits(&[("7".into(), 1.0)], 1.0, 0.0, "7", 0.01);
        assert!((bm - ((0.95 + 0.05 * 0.01) / 0.01f64).log2()).abs() < 1e-9, "count M: a committed hit");
        let e = p("('thresh', ('var', 'x'), 19, 24, ('const', 1), ('const', 2))");
        let reg = open_thresholds(&e);
        let lib = Library::empty();
        assert_eq!(reg, vec![(x(), 19, 24)]);
        assert!(in_region(&lib, &reg, &Lit::Int(20)) && !in_region(&lib, &reg, &Lit::Int(24)) && !in_region(&lib, &reg, &Lit::Int(18)));
        assert_eq!(flat_theta(&unresolved_regions(&e)), "[19, 24]");
        assert!(open_thresholds(&p("('thresh', ('var', 'x'), 19, 20, ('var', 'x'), ('var', 'x'))")).is_empty(), "a pinned threshold is no region");
        let g = entry_guards(&p("('ite_i', ('even', ('var', 'h0')), ('var', 'h0'), ('const', 1))"));
        assert_eq!(g.len(), 1);
        assert_eq!(kids(&g[0].1)[0], p("('even', ('var', 'h0'))"));
    }

    fn flat_theta(j: &J) -> String { j.items().unwrap()[0].get("theta").unwrap().dumps() }

    struct T { lib: Library, st: LibState }

    fn fixture() -> T {
        T { lib: Library::empty(), st: LibState { tokens: vec![], weights: HashMap::new(), roles: HashMap::new(), corpus: vec![], machines: vec![], role_tokens: None } }
    }

    fn world(obs: &[(i64, i64)]) -> World {
        World { obs: obs.iter().map(|(a, b)| (Lit::Int(*a), Lit::Int(*b))).collect(), pool: (-3..9).map(Lit::Int).collect(), brief: "a number box".into(),
                noise_cue: false, brief_nums: vec![], str_multi_vocab: false, schema_acts: vec![], schema_is_list: false, schema_is_seq: false, m2: true }
    }

    fn hyp(ctx: &mut Ctx, e: &Lit, bits: f64, ins: &[Lit]) -> Hyp {
        let rc = Rc::new(Ex::Lit(e.clone()));
        ctx.fns.set(ctx.lib, &rc, HFn::Env);
        let vals = eval_all(ctx.lib, e, ins);
        Hyp::new(rc, bits, vals, "func", 0)
    }

    fn search(ctx: &mut Ctx, w: &World, fresh: &[(Lit, f64)], nodes: i64) -> (Vec<Hyp>, Bud) {
        let (ins, nobs, targets) = w.contexts(&[]);
        let mut hs = Vec::new();
        for (e, bb) in fresh {
            let h = hyp(ctx, e, *bb, &ins);
            if targets.iter().enumerate().all(|(k, t)| eq_vy(&h.vals[k], &t[0])) { hs.push(h); }
        }
        let mut bud = Bud::new(Some(1000));
        bud.nodes = nodes;
        let (r, _) = l3_merge(ctx, w, hs, &ins, nobs, &targets, &mut bud, false, false).unwrap();
        (r, bud)
    }

    fn shows(ctx: &Ctx, hs: &[Hyp]) -> Vec<String> { hs.iter().map(|h| show(&ctx.tree(h))).collect() }

    fn cfg(on: bool) -> Cfg { Cfg { l3_carry: on, ..Cfg::default() } }

    #[test]
    fn l3_carry() {
        let t = fixture();
        let lang = Ctx::lang_of(&t.lib, &t.st);
        let inc = p("('add', ('var', 'x'), ('const', 1))");
        let dbl = p("('add', ('var', 'x'), ('var', 'x'))");
        let sq = p("('mul', ('var', 'x'), ('var', 'x'))");
        // (i), (ii), (iv)
        let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, cfg(true));
        let mut w = world(&[(1, 2)]);
        search(&mut ctx, &w, &[(inc.clone(), 9.0), (dbl.clone(), 8.0)], 100);
        w.obs.push((Lit::Int(3), Lit::Int(4)));
        let (hs2, bud2) = search(&mut ctx, &w, &[(sq.clone(), 7.0)], 100);
        let sh = shows(&ctx, &hs2);
        let r2 = ctx.l3.rounds.last().unwrap().clone();
        assert!(sh.contains(&show(&inc)) && r2["carried"].as_i64() == Some(1), "L3 (i) {sh:?}");
        assert!(!sh.contains(&show(&dbl)) && r2["refuted"].as_i64() == Some(1), "L3 (ii)");
        assert!(bud2.nodes == 102 && r2["carry_nodes"].as_i64() == Some(2) && r2["fresh_nodes"].as_i64() == Some(100)
                && (r2["carry_share"].as_f64().unwrap() - 2.0 / 102.0).abs() < 1e-6, "L3 (iv)");
        // (iii)
        w.obs.push((Lit::Int(5), Lit::Int(6)));
        let (hs3, _) = search(&mut ctx, &w, &[(inc.clone(), 9.0)], 100);
        let n_inc = shows(&ctx, &hs3).iter().filter(|s| **s == show(&inc)).count();
        let r3 = ctx.l3.rounds.last().unwrap().clone();
        assert!(n_inc == 1 && r3["dup_fresh"].as_i64() == Some(1) && r3["carried"].as_i64() == Some(0) && ctx.l3.pool.len() == 1, "L3 (iii)");
        assert!(ctx.l3.violations.is_empty() && ctx.l3.ret_struct == 0 && ctx.l3.ret_beh == 0, "no retention violation");
        // (v) cap drops
        let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, cfg(true));
        ctx.l3.cap = 1;
        let mut w = world(&[(2, 4)]);
        search(&mut ctx, &w, &[(dbl.clone(), 8.0), (sq.clone(), 7.0), (p("('add', ('var', 'x'), ('const', 2))"), 12.0)], 100);
        assert!(ctx.l3.pool.len() == 1 && ctx.l3.cap_drops.len() == 2 && ctx.l3.pool[0].1.show == show(&sq), "L3 (v)");
        assert!(ctx.l3.cap_drops.iter().all(|d| d.items().unwrap()[0].as_i64() == Some(1)));
        w.obs.push((Lit::Int(3), Lit::Int(9)));
        let (hs5, _) = search(&mut ctx, &w, &[], 100);
        assert_eq!(shows(&ctx, &hs5), vec![show(&sq)]);
        assert!(ctx.l3.violations.is_empty(), "L3 (v): a cap drop is not a retention violation");
        // (vi) threshold refit
        let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, cfg(true));
        let mut w = world(&[(0, 1), (6, 12)]);
        let (ins, nobs, targets) = w.contexts(&[]);
        let th = Lit::Tuple(vec![Lit::Str("thresh".into()), x(), Lit::Int(0), Lit::Int(6), inc.clone(), dbl.clone()]);
        let fv: Vec<Option<Value>> = ins.iter().map(Value::from_lit).collect();
        let (pen, mass) = theta_cost(&fv, 0, 6).unwrap();
        let mut vals = Vec::new();
        let mut dist = Vec::new();
        for (k, v) in ins.iter().enumerate() {
            let Lit::Int(v) = v else { unreachable!() };
            if *v <= 0 { vals.push(Some(Value::Int(v + 1))); } else if *v >= 6 { vals.push(Some(Value::Int(2 * v))); } else {
                vals.push(None);
                let pa = fsum((*v..6).map(tw)) / mass;
                dist.push((k, if v + 1 != 2 * v { vec![(Value::Int(v + 1), pa), (Value::Int(2 * v), 1.0 - pa)] } else { vec![(Value::Int(v + 1), 1.0)] }));
            }
        }
        let rc = Rc::new(Ex::Lit(th.clone()));
        ctx.fns.set(&t.lib, &rc, HFn::Env);
        let mut h = Hyp::new(rc, 5.0 + pen, vals, "func", 0);
        h.dist = Some(dist);
        l3_merge(&mut ctx, &w, vec![h], &ins, nobs, &targets, &mut Bud::new(Some(1000)), false, false).unwrap();
        w.obs.push((Lit::Int(4), Lit::Int(8)));
        let (ins, nobs, targets) = w.contexts(&[]);
        let (hs6, _) = l3_merge(&mut ctx, &w, vec![], &ins, nobs, &targets, &mut Bud::new(Some(1000)), false, false).unwrap();
        let fv: Vec<Option<Value>> = ins.iter().map(Value::from_lit).collect();
        let (pen2, _) = theta_cost(&fv, 0, 4).unwrap();
        assert_eq!(ctx.l3.rounds.len(), 2);
        assert_eq!(ctx.l3.rounds[0]["pool_out"].as_i64(), Some(1));
        assert_eq!(hs6.len(), 1);
        assert_eq!(ctx.tree(&hs6[0]), Lit::Tuple(vec![Lit::Str("thresh".into()), x(), Lit::Int(0), Lit::Int(4), inc.clone(), dbl.clone()]));
        assert!((hs6[0].bits - (5.0 + pen2)).abs() < 1e-9 && pen2 > pen, "L3 (vi) repriced");
        let dk: Vec<usize> = hs6[0].dist.as_ref().unwrap().iter().map(|d| d.0).collect();
        let want: Vec<usize> = ins.iter().enumerate().filter(|(_, v)| matches!(v, Lit::Int(v) if 0 < *v && *v < 4)).map(|(k, _)| k).collect();
        assert_eq!(dk, want);
        // (vii) switch off
        let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, cfg(false));
        let mut w = world(&[(1, 2)]);
        search(&mut ctx, &w, &[(inc.clone(), 9.0), (dbl.clone(), 8.0)], 100);
        w.obs.push((Lit::Int(3), Lit::Int(4)));
        let (hs7, bud7) = search(&mut ctx, &w, &[(sq.clone(), 7.0)], 100);
        assert!(hs7.is_empty() && bud7.nodes == 100 && ctx.l3.ret_struct == 1 && ctx.l3.ret_beh == 1, "L3 (vii)");
        assert!(ctx.l3.summary().iter().find(|(k, _)| *k == "l3_retention_check").unwrap().1.is_null());
        assert!(Cfg::default().l3_carry, "the engine default is on");
    }

    /// The leaf prices of a constant set, as the bank computes them (`-log2(CONST_MASS * w)`, w from `const_weights`).
    fn leaf_of(consts: &[(Ty, Vec<Value>)]) -> HashMap<String, f64> {
        let mut m = HashMap::new();
        for (_, vs) in consts {
            for (v, w) in vs.iter().zip(super::super::bank::const_weights(vs)) {
                m.insert(Lit::Tuple(vec![Lit::Str("const".into()), v.to_lit()]).py_repr(), -(super::super::bank::CONST_MASS * w).log2());
            }
        }
        m
    }

    fn set_consts(ctx: &mut Ctx, ints: &[i64], strs: &[&str]) {
        let c = vec![(Ty::Int, ints.iter().map(|i| Value::Int(*i)).collect()), (Ty::Str, strs.iter().map(|x| Value::str(x)).collect()), (Ty::Bool, vec![])];
        ctx.leaf_now = Some(leaf_of(&c));
        ctx.consts_now = Some(c);
    }

    /// Case H7 (`Cfg::h7`, fix-2): a carried program's constant leaves take the current search's prices; a constant
    /// that left the harvest is priced as a member of the current constant set (n + 1 members, `const_weights` at
    /// CONST_MASS), logged "outside harvest", and the program is kept; the invariant counter stays 0. With the switch
    /// off (the default) the carried program keeps its price.
    #[test]
    fn h7_reprice_carried() {
        assert!(!Cfg::default().h7, "H7 is off by default");
        let t = fixture();
        let lang = Ctx::lang_of(&t.lib, &t.st);
        let l2 = |x: f64| x.log2();
        // int case: `1` is harvested at search 1 ({0, 1, 2}), alone at search 2 ({1}), outside at search 3 ({0, 2})
        let inc = p("('add', ('var', 'x'), ('const', 1))");
        let sq = p("('mul', ('var', 'x'), ('var', 'x'))");
        let c1 = "('const', 1)".to_string();
        let p1 = -l2(0.15 * 0.5 / (1.0 + 0.5 + 1.0 / 3.0)); // 1 in {0, 1, 2} (and, at search 3, in {0, 2, 1})
        let p2 = -l2(0.15);
        for on in [true, false] {
            let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, Cfg { h7: on, ..cfg(true) });
            let mut w = world(&[(1, 2)]);
            set_consts(&mut ctx, &[0, 1, 2], &[]);
            search(&mut ctx, &w, &[(inc.clone(), 9.0)], 100);
            w.obs.push((Lit::Int(3), Lit::Int(4)));
            set_consts(&mut ctx, &[1], &[]);
            let (hs2, _) = search(&mut ctx, &w, &[(sq.clone(), 7.0)], 100);
            let b2 = hs2.iter().find(|h| show(&ctx.tree(h)) == show(&inc)).expect("inc carried").bits;
            w.obs.push((Lit::Int(5), Lit::Int(6)));
            set_consts(&mut ctx, &[0, 2], &[]);
            let (hs3, _) = search(&mut ctx, &w, &[], 100);
            let b3 = hs3.iter().find(|h| show(&ctx.tree(h)) == show(&inc)).expect("inc kept outside the harvest").bits;
            if on {
                assert!((b2 - (9.0 + p2 - p1)).abs() < 1e-12 && (b3 - 9.0).abs() < 1e-12, "repriced: {b2} {b3}");
                assert_eq!(ctx.h7_log.len(), 2);
                assert!(ctx.h7_log[0]["outside_harvest"].items().unwrap().is_empty());
                assert_eq!(ctx.h7_log[1]["outside_harvest"].items().unwrap()[0].as_str(), Some(c1.as_str()));
                let it = &ctx.h7_log[1]["outside_prices"].items().unwrap()[0];
                assert_eq!(it["set_size"].as_i64(), Some(3));
                assert_eq!(it["new"].as_f64(), Some(round_n(p1, 6)));
                assert_eq!(it["below_cheapest"], J::Bool(false));
                assert_eq!(ctx.h7_below, 0);
            } else {
                assert!(b2 == 9.0 && b3 == 9.0 && ctx.h7_log.is_empty(), "switch off: the carried price is kept");
            }
            assert!(ctx.l3.violations.is_empty(), "no retention violation");
        }
        // string case: "a" harvested in {a, b}, then {a, b, c, d}, then outside {b, c, d} (priced as the 4th of
        // {b, c, d, a}: the same price as before, above the harvested 3-set price), then outside an empty set
        let sl = p("('add', ('var', 'x'), ('len_s', ('const', 'a')))");
        let ca = "('const', 'a')".to_string();
        let mut ctx = Ctx::new(&t.lib, &t.st, &lang, HashMap::new(), vec![], vec![], false, Cfg { h7: true, ..cfg(true) });
        let mut w = world(&[(1, 2)]);
        set_consts(&mut ctx, &[0, 1], &["a", "b"]);
        search(&mut ctx, &w, &[(sl.clone(), 12.0)], 100);
        let mut bits = Vec::new();
        for (k, strs) in [vec!["a", "b", "c", "d"], vec!["b", "c", "d"], vec![]].into_iter().enumerate() {
            w.obs.push((Lit::Int(3 + 2 * k as i64), Lit::Int(4 + 2 * k as i64)));
            set_consts(&mut ctx, &[0, 1], &strs);
            let (hs, _) = search(&mut ctx, &w, &[], 100);
            bits.push(hs.iter().find(|h| show(&ctx.tree(h)) == show(&sl)).expect("kept").bits);
        }
        let (q2, q4) = (-l2(0.15 / 2.0), -l2(0.15 / 4.0));
        assert!((bits[0] - (12.0 + q4 - q2)).abs() < 1e-12, "in-harvest: {bits:?}");
        assert!((bits[1] - bits[0]).abs() < 1e-12, "outside: priced as the 4th member of {{b, c, d, a}}: {bits:?}");
        assert!((bits[2] - (12.0 + -l2(0.15) - q2)).abs() < 1e-12, "outside an empty set: {bits:?}");
        let it = &ctx.h7_log[1]["outside_prices"].items().unwrap()[0];
        assert_eq!(it["const"].as_str(), Some(ca.as_str()));
        assert_eq!((it["old"].as_f64(), it["new"].as_f64(), it["set_size"].as_i64()), (Some(round_n(q4, 6)), Some(round_n(q4, 6)), Some(4)));
        assert_eq!(it["cheapest_harvested"].as_f64(), Some(round_n(-l2(0.15 / 3.0), 6)));
        assert!(ctx.h7_log[2]["outside_prices"].items().unwrap()[0]["cheapest_harvested"].is_null());
        assert_eq!(ctx.h7_below, 0, "no out-of-harvest constant below the cheapest harvested one");
        // the invariant check itself: a constant priced below the cheapest harvested one is counted
        let c = vec![(Ty::Int, vec![Value::Int(0)]), (Ty::Str, vec![]), (Ty::Bool, vec![])];
        let (p11, n11, ch) = h7_outside_price(&c, &leaf_of(&c), Some(&Value::Int(11)));
        assert!(n11 == 2 && p11 > ch.unwrap(), "an int outside {{0}} costs more than 0");
    }
}

/// `repr(h.dist)`.
fn dist_repr(h: &Hyp) -> String {
    match &h.dist {
        None => "None".into(),
        Some(d) => format!("{{{}}}", d.iter().map(|(k, l)| format!("{k}: [{}]", l.iter().map(|(v, p)| format!("({}, {})", v.to_lit().py_repr(), pyrt::float_repr(*p))).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(", ")),
    }
}

/// Case H7: (leaf repr, price) for each constant leaf outside lambda bodies whose price the table holds.
fn const_prices(lang: &Lang, e: &Lit, leaf: &HashMap<String, f64>) -> Vec<(String, Option<Value>, f64)> {
    let mut out = Vec::new();
    walk_bound(lang, e, false, &mut |n: &Lit, bound: bool| {
        if !bound && n.head() == Some("const") {
            let r = n.py_repr();
            let v = n.items().and_then(|it| it.get(1)).and_then(Value::from_lit);
            if let Some(p) = leaf.get(&r) { out.push((r, v, *p)); }
        }
    });
    out
}

/// Case H7 fix-2: the price of a constant outside this search's constant set, priced as one more member of it: the
/// constant is added to the set of its type, `const_weights` is recomputed over the n + 1 members at `CONST_MASS`, as
/// the bank does, and its leaf price is taken. Returns (price, n + 1, the cheapest harvested constant of its type in
/// this search's table, if the type has any).
fn h7_outside_price(consts: &[(Ty, Vec<Value>)], leaf: &HashMap<String, f64>, c: Option<&Value>) -> (f64, usize, Option<f64>) {
    let t = c.and_then(super::bank::type_of);
    let cs: Vec<Value> = consts.iter().find(|(ct, _)| t == Some(*ct)).map_or(vec![], |(_, v)| v.clone());
    let cheapest = cs.iter().filter_map(|v| leaf.get(&Lit::Tuple(vec![Lit::Str("const".into()), v.to_lit()]).py_repr()).copied())
        .fold(None, |m: Option<f64>, p| Some(m.map_or(p, |m| m.min(p))));
    let Some(c) = c else { return (-(super::bank::CONST_MASS).log2(), 1, cheapest) };
    let mut set = cs;
    set.push(c.clone());
    let w = *super::bank::const_weights(&set).last().unwrap();
    (-(super::bank::CONST_MASS * w).log2(), set.len(), cheapest)
}

/// Case H7 (step 2, `Cfg::h7`, fix-2): every carried program is re-priced against this search's constant set before it
/// is refitted: each constant leaf takes this search's price; a constant outside this search's table (it left the
/// harvest) is priced as a member of this search's constant set (`h7_outside_price`: n + 1 members) and logged
/// "outside harvest". The program is not retired. A threshold's or table's stored code length without its fitted part
/// moves by the same amount. Invariant (counted in `h7_below`, must stay 0): no out-of-harvest constant is priced below
/// the cheapest harvested constant of its type in the same search.
fn h7_reprice(ctx: &mut Ctx, k: i64, fin: bool) {
    let Some(leaf) = ctx.leaf_now.clone() else { return };
    let consts = ctx.consts_now.clone().unwrap_or_default();
    let mut log = Vec::new();
    let mut below = 0i64;
    for (_, ent) in ctx.l3.pool.iter_mut() {
        if ent.prices.is_empty() { continue; }
        let mut delta = 0.0;
        let mut outside: Vec<String> = Vec::new();
        let mut items: Vec<J> = Vec::new();
        for (r, v, old) in ent.prices.iter_mut() {
            let new = match leaf.get(r.as_str()) {
                Some(p) => *p,
                None => {
                    let (p, n1, cheapest) = h7_outside_price(&consts, &leaf, v.as_ref());
                    let bad = cheapest.is_some_and(|c| p < c);
                    if bad { below += 1; }
                    outside.push(r.clone());
                    items.push(jd(vec![("const", s(r)), ("old", f(round_n(*old, 6))), ("new", f(round_n(p, 6))), ("set_size", i(n1 as i64)),
                                       ("cheapest_harvested", cheapest.map_or(J::Null, |c| f(round_n(c, 6)))), ("below_cheapest", b(bad))]));
                    p
                }
            };
            delta += new - *old;
            *old = new;
        }
        if delta != 0.0 {
            ent.h.bits += delta;
            if ent.kind != "plain" { if let Some(c) = ent.comp.as_mut() { *c += delta; } }
        }
        if delta != 0.0 || !outside.is_empty() {
            log.push(jd(vec![("search", i(k)), ("final", b(fin)), ("program", s(&super::driver::prefix(&ent.show, 160))), ("first", i(ent.first)),
                             ("last_fresh", ent.last_fresh.map_or(J::Null, i)), ("shift_bits", f(round_n(delta, 6))),
                             ("outside_harvest", jl(outside.iter().map(|c| s(c)).collect())), ("outside_prices", jl(items))]));
        }
    }
    ctx.h7_below += below;
    ctx.h7_log.extend(log);
}

#[cfg(test)]
mod llm_tests {
    //! Plan A3 inside a search round: proposals join the enumerated hypotheses in one posterior.
    use super::*;
    use super::super::proposer::{self, Mode as PMode};

    #[test]
    fn proposals_join_the_round_posterior() {
        let lib = Library::empty();
        let st = LibState { tokens: vec![], weights: HashMap::new(), roles: HashMap::new(), corpus: vec![], machines: vec![], role_tokens: None };
        let lang = Ctx::lang_of(&lib, &st);
        let w = World { obs: [(1, 3), (2, 5), (4, 9)].iter().map(|(a, b)| (Lit::Int(*a), Lit::Int(*b))).collect(), pool: (-3..9).map(Lit::Int).collect(),
                        brief: "a number box".into(), noise_cue: false, brief_nums: vec![], str_multi_vocab: false, schema_acts: vec![], schema_is_list: false,
                        schema_is_seq: false, m2: true };
        assert!(Cfg::default().llm.is_none(), "the stage is off by default");
        let off = {
            let mut ctx = Ctx::new(&lib, &st, &lang, HashMap::new(), vec![], vec![], false, Cfg::default());
            assert!(ctx.llm.is_none());
            search_round(&mut ctx, &w, &mut Bud::new(Some(60000)), &[]).unwrap()
        };
        let dir = std::env::temp_dir().join(format!("noetic_m2_llm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lc = propose::LlmCfg::new(dir.clone(), "test-model", PMode::CacheOnly);
        let (ins, nobs, targets) = w.contexts(&[]);
        let shown: Vec<(Lit, Vec<Lit>)> = ins[..nobs].iter().cloned().zip(targets.clone()).collect();
        let prompt = propose::build_prompt(&lang, &world_vtypes(&ins, nobs), &shown, Ty::Int, lc.k, lc.max_entries);
        let stt = lc.settings();
        let key = proposer::cache_key("test-model", &prompt, &stt);
        let raw = serde_json::json!({"content": "(add (mul h0 2) 1)\n(mul h0 h0)\n(sub (mul h0 3) (sub h0 1))\n(add h0 (add h0 1))", "tokens_predicted": 1, "tokens_evaluated": 1}).to_string();
        std::fs::create_dir_all(dir.join("llm_cache")).unwrap();
        std::fs::write(dir.join("llm_cache").join(format!("{key}.json")),
                       serde_json::json!({"key": key, "model_id": "test-model", "prompt": prompt, "settings": stt.canonical(), "response": raw}).to_string()).unwrap();
        let mut ctx = Ctx::new(&lib, &st, &lang, HashMap::new(), vec![], vec![], false, Cfg { llm: Some(lc), ..Cfg::default() });
        let on = search_round(&mut ctx, &w, &mut Bud::new(Some(60000)), &[]).unwrap();
        let stg = ctx.llm.as_ref().unwrap();
        let c = &stg.counts;
        assert_eq!((c.candidates, c.parsed, c.typed, c.fitting, c.drop_unfit), (4, 4, 4, 3, 1));
        assert!(ctx.log.iter().any(|l| l == "  llm: 4 candidates, 4 parsed, 4 typed, 3 fitting"), "{:?}", ctx.log);
        // every class the enumeration found is there once; the proposals' classes are counted as admitted
        let key_of = |h: &Hyp| propose::beh_key(&h.vals);
        let on_keys: Vec<String> = on.hyps.iter().map(key_of).collect();
        let off_keys: Vec<String> = off.hyps.iter().map(key_of).collect();
        for k in &off_keys { assert_eq!(on_keys.iter().filter(|x| *x == k).count(), off_keys.iter().filter(|x| *x == k).count()); }
        assert!(on.hyps.iter().zip(&off.hyps).all(|(a, b)| a.dist.is_some() == b.dist.is_some()));
        assert_eq!(c.admitted, 3);
        let two_x1 = off.hyps.iter().find(|h| h.vals[3..].iter().zip(&ins[3..]).all(|(v, x)| match (v, x) { (Some(Value::Int(y)), Lit::Int(x)) => *y == 2 * x + 1, _ => false }));
        // enumeration finds 2x+1 too: one class, both sources, all three proposals in it
        let h = two_x1.expect("enumeration finds 2x+1");
        let k = on.hyps.iter().find(|g| key_of(g) == key_of(h)).unwrap();
        assert_eq!(k.src, propose::SRC_ENUM | propose::SRC_LLM);
        assert_eq!(c.with_enum, 3);
        assert!(on.hyps.iter().all(|h| ctx.fns.has(&h.expr)), "every hypothesis can predict");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn trace_v2_records_a_round_without_changing_it() {
        let lib = Library::empty();
        let st = LibState { tokens: vec![], weights: HashMap::new(), roles: HashMap::new(), corpus: vec![], machines: vec![], role_tokens: None };
        let lang = Ctx::lang_of(&lib, &st);
        let w = World { obs: [(1, 3), (2, 5), (4, 9)].iter().map(|(a, b)| (Lit::Int(*a), Lit::Int(*b))).collect(), pool: (-3..9).map(Lit::Int).collect(),
                        brief: "a number box".into(), noise_cue: false, brief_nums: vec![], str_multi_vocab: false, schema_acts: vec![], schema_is_list: false,
                        schema_is_seq: false, m2: true };
        let dir = std::env::temp_dir().join(format!("noetic_m2_tr2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lc = propose::LlmCfg::new(dir.clone(), "test-model", PMode::CacheOnly);
        let (ins, nobs, targets) = w.contexts(&[]);
        let shown: Vec<(Lit, Vec<Lit>)> = ins[..nobs].iter().cloned().zip(targets.clone()).collect();
        let prompt = propose::build_prompt(&lang, &world_vtypes(&ins, nobs), &shown, Ty::Int, lc.k, lc.max_entries);
        let stt = lc.settings();
        let key = proposer::cache_key("test-model", &prompt, &stt);
        let raw = serde_json::json!({"content": "(add (mul h0 2) 1)\n(mul h0 h0)\nnot a program", "tokens_predicted": 1, "tokens_evaluated": 1}).to_string();
        std::fs::create_dir_all(dir.join("llm_cache")).unwrap();
        std::fs::write(dir.join("llm_cache").join(format!("{key}.json")),
                       serde_json::json!({"key": key, "model_id": "test-model", "prompt": prompt, "settings": stt.canonical(), "response": raw}).to_string()).unwrap();
        let run = |trace: Option<&str>| {
            if let Some(p) = trace { super::super::trace2::open(p).unwrap(); super::super::trace2::begin_world("w", "h0", J::dict(), &w.obs); }
            let mut ctx = Ctx::new(&lib, &st, &lang, HashMap::new(), vec![], vec![], false, Cfg { llm: Some(lc.clone()), ..Cfg::default() });
            search_round(&mut ctx, &w, &mut Bud::new(Some(60000)), &[]).unwrap();
            super::super::trace2::close();
            (ctx.rounds_rec.clone(), ctx.log.clone(), ctx.first_round.clone(), ctx.llm_key.clone())
        };
        let off = run(None);
        let path = dir.join("t2.jsonl");
        let on = run(Some(path.to_str().unwrap()));
        assert_eq!(off.0, on.0, "the round record is the same with the trace on");
        assert_eq!(off.1, on.1);
        let r = super::super::trace2::read(path.to_str().unwrap()).unwrap();
        assert_eq!(r.steps.len(), 1);
        let sp = &r.steps[0];
        assert_eq!(sp.kind, "search");
        let batch = sp.action.get("proposal").unwrap();
        assert_eq!(batch.get("key").and_then(J::as_str), Some(key.as_str()));
        assert_eq!(batch.get("reasoning"), Some(&J::Null), "room for the model's reasoning");
        let outs: Vec<&str> = batch.get("candidates").unwrap().items().unwrap().iter().map(|c| c.get("outcome").and_then(J::as_str).unwrap()).collect();
        assert_eq!(outs, ["admitted_with_enum", "unfit", "parse"]);
        let nx = r.state(sp.next).unwrap();
        assert_eq!(nx.hyps.len(), on.0[0].get("n_hyps").and_then(J::as_i64).unwrap() as usize);
        assert_eq!(nx.contexts.len(), ins.len());
        let src = |p: &str| nx.hyps.iter().find(|h| h.get("prefix").and_then(J::as_str) == Some(p)).and_then(|h| h.get("source")).and_then(J::as_str).map(str::to_string);
        let two = nx.hyps.iter().find(|h| h.get("source").and_then(J::as_str) == Some("both")).expect("the class both found");
        assert!(two.get("vals").unwrap().items().unwrap().len() == ins.len());
        assert!(src("(mul x x)").is_none(), "an unfit proposal is not a hypothesis");
        // provenance (A4): the class both found came in at round 1 with this round's key
        let tree = two.get("tree").and_then(J::as_str).unwrap();
        assert_eq!(on.2.get(tree), Some(&1));
        assert_eq!(on.3.get(tree), Some(&key));
        assert_eq!(off.2, on.2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
