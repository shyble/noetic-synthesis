//! The frozen search of `poc_dm_solve.py` (phase 3): the world's contexts and output kind, the
//! function shape (`search_func`, `Collector`, `unify`, `cat_terms`, `harvest_consts`), the
//! visible-state machines (`search_vis`, `Decoder`), the hidden-register machines (`search_hid`),
//! the posterior (`score`, `noisy_loglik`, `vague_logp`), votes and one search round
//! (`search_all`, POC and v1 M2 forms). Orders follow spec §11.

use std::collections::HashMap;
use std::rc::Rc;

#[allow(unused_imports)]
use super::cov::cov;
use super::bank::*;
use super::interp::{eval, Env, Mode};
use super::lang::{sym, Arg, Head, LamKind, Node, Prim, Ty};
use super::library::Library;
use super::lit::Lit;
use super::pyrt::{self, canon, fsum, PySet, Random};
use super::value::{py_cmp, py_eq, Value};

pub const PI_OUT: f64 = 0.2;
pub const MAX_HYPS: usize = 4000;

// ============================================================================================ helpers
pub fn lit_val(l: &Lit) -> Option<Value> { Value::from_lit(l) }

/// `canon` of a world value (any JSON value, dicts with sorted keys).
pub fn canon_lit(l: &Lit) -> String { pyrt::key_of_lit(l) }

pub fn canon_o(v: &Option<Value>) -> String { pyrt::canon_opt(v.as_ref()) }

fn isnum_lit(l: &Lit) -> bool { matches!(l, Lit::Int(_)) }

pub fn eq_opt(a: &Option<Value>, b: &Option<Value>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => py_eq(x, y),
        _ => false,
    }
}

fn is_int(v: &Option<Value>) -> bool { matches!(v, Some(Value::Int(_))) }

fn char_len(s: &str) -> usize { s.chars().count() }

fn slice_chars(s: &str, a: usize, b: usize) -> String { s.chars().skip(a).take(b.saturating_sub(a)).collect() }

/// `input_env(x)` as an ordered list of (name, value).
pub fn input_env(x: &Lit) -> Vec<(String, Value)> {
    let mut env = Vec::new();
    match x {
        Lit::Bool(_) => {}
        Lit::Int(i) => env.push(("x".into(), Value::Int(*i))),
        Lit::Str(s) => {
            cov!("search.input_env.blk1");
            env.push(("x".into(), Value::str(s)));
            env.push(("seq".into(), Value::list(pyrt_chars(s))));
            let toks: Vec<Value> = s.replace('-', " ").split_whitespace().map(Value::str).collect();
            if toks.len() > 1 {
                cov!("search.input_env.blk2");
                env.push(("xt".into(), Value::list(toks)));
            }
        }
        Lit::List(l) => {
            cov!("search.input_env.blk3");
            let vals: Vec<Value> = l.iter().filter_map(Value::from_lit).collect();
            if vals.len() == l.len() {
                cov!("search.input_env.blk4");
                if l.iter().all(|v| matches!(v, Lit::Int(_))) {
                    cov!("search.input_env.blk5");
                    env.push(("xs".into(), Value::list(vals.clone())));
                } else if l.iter().all(|v| matches!(v, Lit::Str(_))) {
                    cov!("search.input_env.blk6");
                    env.push(("xt".into(), Value::list(vals.clone())));
                }
                env.push(("seq".into(), Value::list(vals)));
            }
        }
        Lit::Dict(d) => {
            cov!("search.input_env.blk7");
            for (k, v) in d {
                cov!("search.input_env.blk8");
                let ks = match k { Lit::Str(s) => s.clone(), other => py_str(other) };
                let name: String = "f_".to_string() + &ks.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect::<String>();
                match v {
                    Lit::Bool(_) => continue,
                    Lit::Int(i) => env.push((name, Value::Int(*i))),
                    Lit::Str(s) => {
                        cov!("search.input_env.blk9");
                        env.push((name, Value::str(s)));
                        if d.len() == 1 {
                            cov!("search.input_env.blk10");
                            env.push(("key".into(), Value::str(&ks)));
                        }
                    }
                    Lit::List(l) if l.iter().all(|a| matches!(a, Lit::Int(_))) => {
                        cov!("search.input_env.blk11");
                        env.push((name, Value::list(l.iter().filter_map(Value::from_lit).collect())));
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    // a repeated name (a dict key sanitised onto another) keeps its first position and the last value
    let mut out: Vec<(String, Value)> = Vec::new();
    for (k, v) in env {
        cov!("search.input_env.blk12");
        if let Some(slot) = out.iter_mut().find(|(kk, _)| *kk == k) { slot.1 = v; } else { out.push((k, v)); }
    }
    out
}

fn pyrt_chars(s: &str) -> Vec<Value> { s.chars().map(|c| Value::str(&c.to_string())).collect() }

/// `str(x)` for a dict key.
fn py_str(l: &Lit) -> String { match l { Lit::Str(s) => s.clone(), o => o.py_repr() } }

/// `env_types(env)`.
pub fn env_types(env: &[(String, Value)]) -> Vec<(String, Ty)> {
    env.iter().filter(|(k, _)| k != "seq").filter_map(|(k, v)| type_of(v).map(|t| (k.clone(), t))).collect()
}

fn env_get<'a>(env: &'a [(String, Value)], k: &str) -> Option<&'a Value> { env.iter().find(|(kk, _)| kk == k).map(|(_, v)| v) }

// ============================================================================================ hypotheses
#[derive(Clone, Debug)]
pub struct Hyp {
    pub expr: Rc<Ex>,
    pub bits: f64,
    pub vals: Vec<Option<Value>>,
    pub dist: Option<Vec<(usize, Vec<(Value, f64)>)>>,
    pub shape: &'static str,
    pub node: i64,
    pub loglik: Option<f64>,
    pub w: f64,
    pub uid: usize,
    /// Who found it (`propose::SRC_ENUM`, `SRC_LLM`, both after `score` merges a class).
    pub src: u8,
}

impl Hyp {
    pub fn new(expr: Rc<Ex>, bits: f64, vals: Vec<Option<Value>>, shape: &'static str, node: i64) -> Hyp {
        Hyp { expr, bits, vals, dist: None, shape, node, loglik: Some(0.0), w: 0.0, uid: 0, src: super::propose::SRC_ENUM }
    }
    /// `[(world value, p)]` at context i.
    pub fn pred(&self, i: usize) -> Vec<(Value, f64)> {
        if let Some(d) = &self.dist {
            cov!("search.pred.blk1");
            if let Some((_, v)) = d.iter().find(|(j, _)| *j == i) {
                cov!("search.pred.blk2");
                cov!("search.pred.ret1"); return v.clone();
            }
        }
        match &self.vals[i] { None => vec![], Some(v) => vec![(v.clone(), 1.0)] }
    }
}

// ============================================================================================ the world
/// What a search reads from the world: observations, the pool, the schema facts the POC consults.
#[derive(Clone, Debug)]
pub struct World {
    pub obs: Vec<(Lit, Lit)>,
    pub pool: Vec<Lit>,
    pub brief: String,
    pub noise_cue: bool,
    pub brief_nums: Vec<i64>,
    /// `isinstance(schema, StrSchema) and not schema.single and schema.vocab` (`seq_of` of a str is None).
    pub str_multi_vocab: bool,
    /// The schema's own action symbols (`StrSchema.vocab` when single, `ListSchema.elems`), in order.
    pub schema_acts: Vec<Lit>,
    pub schema_is_list: bool,
    pub schema_is_seq: bool,
    /// M2World (string view of mixed outputs).
    pub m2: bool,
}

pub fn lkey(x: &Lit) -> String { pyrt::key_of_lit(x) }

impl World {
    pub fn noise_allowed(&self) -> bool {
        if self.noise_cue {
            cov!("search.noise_allowed.blk1");
            cov!("search.noise_allowed.ret1"); return true;
        }
        let mut seen: HashMap<String, String> = HashMap::new();
        for (x, y) in &self.obs {
            cov!("search.noise_allowed.blk2");
            let k = lkey(x);
            if let Some(s) = seen.get(&k) {
                cov!("search.noise_allowed.blk3");
                if *s != canon_lit(y) {
                    cov!("search.noise_allowed.blk4");
                    cov!("search.noise_allowed.ret2"); return true;
                }
            }
            seen.entry(k).or_insert_with(|| canon_lit(y));
        }
        false
    }

    /// Unique inputs: observed (in order), the pool, then extra; nobs; targets per observed input.
    pub fn contexts(&self, extra: &[Lit]) -> (Vec<Lit>, usize, Vec<Vec<Lit>>) {
        let mut ins = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for x in self.obs.iter().map(|(x, _)| x).chain(self.pool.iter()).chain(extra.iter()) {
            cov!("search.contexts.blk1");
            if seen.insert(lkey(x)) {
                cov!("search.contexts.blk2");
                ins.push(x.clone());
            }
        }
        let nobs = self.obs.iter().map(|(x, _)| lkey(x)).collect::<std::collections::HashSet<_>>().len();
        let mut readings: HashMap<String, Vec<Lit>> = HashMap::new();
        for (x, y) in &self.obs {
            cov!("search.contexts.blk3");
            readings.entry(lkey(x)).or_default().push(y.clone());
        }
        let mut targets: Vec<Vec<Lit>> = ins[..nobs].iter().map(|x| readings.get(&lkey(x)).cloned().unwrap_or_default()).collect();
        if self.m2 && self.mixed() && self.poc_out_kind().is_none() {
            cov!("search.contexts.blk4");
            targets = targets.into_iter().map(|ts| ts.into_iter().map(|y| str_view(&y)).collect()).collect();
        }
        (ins, nobs, targets)
    }

    fn mixed(&self) -> bool {
        let ys: Vec<&Lit> = self.obs.iter().map(|(_, y)| y).collect();
        let kinds: std::collections::HashSet<u8> = ys.iter().map(|y| match y { Lit::Int(_) => 0, Lit::Str(_) => 1, Lit::Bool(_) => 2, _ => 9 }).collect();
        !ys.is_empty() && kinds.len() > 1 && !kinds.contains(&9)
    }

    pub fn seq_of(&self, x: &Lit) -> Option<Vec<Lit>> {
        match x {
            Lit::Str(s) => if self.str_multi_vocab { None } else { Some(s.chars().map(|c| Lit::Str(c.to_string())).collect()) },
            Lit::List(l) if l.iter().all(|v| matches!(v, Lit::Int(_) | Lit::Str(_))) => Some(l.clone()),
            _ => None,
        }
    }

    pub fn action_alphabet(&self) -> Option<Vec<Lit>> {
        let mut acts: Vec<Lit> = self.schema_acts.clone();
        for x in self.obs.iter().map(|(x, _)| x).chain(self.pool.iter()) {
            cov!("search.action_alphabet.blk1");
            if let Some(s) = self.seq_of(x) {
                cov!("search.action_alphabet.blk2");
                for a in s {
                    cov!("search.action_alphabet.blk3");
                    if !acts.iter().any(|b| super::library::lit_eq(b, &a)) {
                        cov!("search.action_alphabet.blk4");
                        acts.push(a);
                    }
                }
            }
        }
        if (1..=12).contains(&acts.len()) { Some(acts) } else { None }
    }

    /// `World.out_kind` (POC): "int", "bool", "str", "steps", "lint", "lstr" or None.
    pub fn poc_out_kind(&self) -> Option<&'static str> {
        let ys: Vec<&Lit> = self.obs.iter().map(|(_, y)| y).collect();
        if ys.is_empty() {
            cov!("search.poc_out_kind.blk1");
            cov!("search.poc_out_kind.ret1"); return None;
        }
        if ys.iter().all(|y| matches!(y, Lit::Bool(_))) { return Some("bool"); }
        if ys.iter().all(|y| matches!(y, Lit::Int(_))) { return Some("int"); }
        if ys.iter().all(|y| matches!(y, Lit::Str(_))) { return Some("str"); }
        if ys.iter().all(|y| matches!(y, Lit::List(_))) {
            cov!("search.poc_out_kind.blk2");
            let ok = self.obs.iter().all(|(x, y)| match (self.seq_of(x), y) { (Some(s), Lit::List(l)) => s.len() == l.len(), _ => false });
            if ok { return Some("steps"); }
            if ys.iter().all(|y| y.items().unwrap().iter().all(|v| matches!(v, Lit::Int(_)))) { return Some("lint"); }
            if ys.iter().all(|y| y.items().unwrap().iter().all(|v| matches!(v, Lit::Str(_)))) { return Some("lstr"); }
        }
        None
    }

    pub fn out_kind(&self) -> Option<&'static str> {
        let k = self.poc_out_kind();
        if self.m2 && k.is_none() && self.mixed() { return Some("str"); }
        k
    }
}

/// `M2World.v`: the string view of an output.
pub fn str_view(y: &Lit) -> Lit {
    match y {
        Lit::Bool(b) => Lit::Str((if *b { "true" } else { "false" }).into()),
        Lit::Str(_) => y.clone(),
        Lit::Int(i) => Lit::Str(i.to_string()),
        o => Lit::Str(o.py_repr()),
    }
}

pub fn kind_ty(k: &str) -> Option<Ty> { Ty::parse(k) }

// ============================================================================================ budgets of a round
/// One search round's context: the language, the log, and the record of what ran.
pub struct Round<'l> {
    pub lang: &'l Lang<'l>,
    pub log: Vec<String>,
    /// Banks' ill-typed value counts (spec §11.5).
    pub ill_typed: usize,
    pub levels: Vec<(String, i64, usize)>,
}

// ============================================================================================ shape: functions
pub fn harvest_consts(targets: &[Vec<Lit>], out: Ty) -> Vec<(Ty, Vec<Value>)> {
    let mut ints: Vec<Value> = (0..11).map(Value::Int).collect();
    ints.push(Value::Int(-1));
    let mut strs: Vec<String> = Vec::new();
    if out == Ty::Str {
        let ys: Vec<&str> = targets.iter().filter_map(|t| t.first().and_then(|y| y.as_str())).collect();
        let mut uniq: Vec<&str> = ys.clone();
        uniq.sort();
        uniq.dedup();
        if uniq.len() <= 6 {
            cov!("search.harvest_consts.blk1");
            strs.extend(uniq.iter().map(|s| s.to_string()));
        }
        let set = pyrt::str_set(ys.iter().copied());
        let mut cnt: Vec<(String, i64)> = Vec::new();
        let bump = |k: String, cnt: &mut Vec<(String, i64)>| {
            if let Some(e) = cnt.iter_mut().find(|(s, _)| *s == k) { e.1 += 1; } else { cnt.push((k, 1)); }
        };
        for y in set.items() {
            cov!("search.harvest_consts.blk2");
            let n = char_len(y);
            for k in 1..5 {
                cov!("search.harvest_consts.blk3");
                if n > k {
                    cov!("search.harvest_consts.blk4");
                    bump(slice_chars(y, n - k, n), &mut cnt);
                    bump(slice_chars(y, 0, k), &mut cnt);
                }
            }
        }
        cnt.sort_by(|a, b| (-a.1, char_len(&a.0)).cmp(&(-b.1, char_len(&b.0))));
        for (s, c) in cnt {
            cov!("search.harvest_consts.blk5");
            if c >= 2 && !strs.contains(&s) && strs.len() < 14 {
                cov!("search.harvest_consts.blk6");
                strs.push(s);
            }
        }
    }
    vec![(Ty::Int, ints), (Ty::Str, strs.iter().map(|s| Value::str(s)).collect()), (Ty::Bool, vec![])]
}

struct Collector<'a> {
    nobs: usize,
    targets: &'a [Vec<Option<Value>>],
    out: Ty,
    noise_on: bool,
    count_near: bool,
    single: bool,
    hyps: Vec<Hyp>,
    near: usize,
}

impl OnNew for Collector<'_> {
    fn on_new(&mut self, bank: &Bank, t: Ty, rid: RecId, _cost: i64, bud: &Bud) -> R<()> {
        if t != self.out || self.hyps.len() >= MAX_HYPS {
            cov!("search.on_new.ret1"); return Ok(());
        }
        let r = &bank.recs[rid];
        let proj = &r.vec[..self.nobs];
        if self.single && proj.iter().zip(self.targets).all(|(p, ts)| eq_opt(p, &ts[0])) {
            cov!("search.on_new.blk1");
            self.hyps.push(Hyp::new(r.expr.clone(), r.bits, (*r.vec).clone(), "func", bud.g()));
            cov!("search.on_new.ret2"); return Ok(());
        }
        if !self.single && proj.iter().zip(self.targets).all(|(p, ts)| ts.iter().all(|y| eq_opt(p, y))) {
            cov!("search.on_new.blk2");
            self.hyps.push(Hyp::new(r.expr.clone(), r.bits, (*r.vec).clone(), "func", bud.g()));
            cov!("search.on_new.ret3"); return Ok(());
        }
        if self.noise_on || self.count_near {
            cov!("search.on_new.blk3");
            for (p, ts) in proj.iter().zip(self.targets) {
                cov!("search.on_new.blk4");
                let p = match p {
                    None | Some(Value::Bool(_)) => return Ok(()),
                    Some(Value::Int(i)) => *i,
                    Some(_) => return Err("TypeError: unsupported operand type(s) for -".into()),
                };
                for y in ts {
                    cov!("search.on_new.blk5");
                    let Some(Value::Int(y)) = y else { return Err("TypeError: unsupported operand type(s) for -".into()) };
                    if (y - p).abs() > 4 {
                        cov!("search.on_new.blk6");
                        cov!("search.on_new.ret4"); return Ok(());
                    }
                }
            }
            self.near += 1;
            if !self.noise_on {
                cov!("search.on_new.blk7");
                cov!("search.on_new.ret5"); return Ok(());
            }
            let mut h = Hyp::new(r.expr.clone(), r.bits, (*r.vec).clone(), "func", bud.g());
            h.loglik = None;
            self.hyps.push(h);
        }
        Ok(())
    }
}

pub struct FuncOut {
    pub hyps: Vec<Hyp>,
    pub near: usize,
}

fn tval(l: &Lit) -> Option<Value> { Value::from_lit(l) }

#[allow(clippy::too_many_arguments)]
pub fn search_func(rd: &mut Round, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], out: Ty, bud: &mut Bud, noise_on: bool) -> R<FuncOut> {
    let lang = rd.lang;
    let envs: Vec<Vec<(String, Value)>> = ins.iter().map(input_env).collect();
    let mut vt: Vec<(String, Ty)> = Vec::new();
    for en in &envs[..nobs.max(1).min(envs.len())] {
        cov!("search.search_func.blk1");
        for (k, t) in env_types(en) {
            cov!("search.search_func.blk2");
            if !vt.iter().any(|(kk, _)| *kk == k) {
                cov!("search.search_func.blk3");
                vt.push((k, t));
            }
        }
    }
    vt.retain(|(k, t)| envs.iter().all(|en| env_get(en, k).map_or(true, |v| type_of(v) == Some(*t))));
    if vt.is_empty() {
        cov!("search.search_func.blk4");
        cov!("search.search_func.ret1"); return Ok(FuncOut { hyps: vec![], near: 0 });
    }
    let consts = harvest_consts(targets, out);
    let get = |en: &[(String, Value)], k: &str| env_get(en, k).cloned();
    let mut ints: Vec<i64> = Vec::new();
    let mut lists: Vec<i64> = Vec::new();
    for en in &envs {
        cov!("search.search_func.blk5");
        for (k, t) in &vt {
            cov!("search.search_func.blk6");
            if *t == Ty::Int {
                if let Some(Value::Int(i)) = get(en, k) { ints.push(i); }
            }
        }
    }
    for en in &envs {
        cov!("search.search_func.blk7");
        for (k, t) in &vt {
            cov!("search.search_func.blk8");
            if *t == Ty::LInt {
                if let Some(Value::List(l)) = get(en, k) {
                    cov!("search.search_func.blk9");
                    for v in l.iter() { if let Value::Int(i) = v { lists.push(*i); } }
                }
            }
        }
    }
    let all: Vec<i64> = std::iter::once(-30).chain(ints.iter().copied()).chain(lists.iter().copied()).collect();
    let lo = (-100).max(*all.iter().min().unwrap());
    let allh: Vec<i64> = std::iter::once(130).chain(ints.iter().copied()).chain(lists.iter().copied()).collect();
    let hi = 300.min(*allh.iter().max().unwrap());
    let has_t = |t: Ty| vt.iter().any(|(_, x)| *x == t);
    fn put<'a>(k: LamKind, b: Bank<'a>, lams: &mut Vec<(LamKind, Bank<'a>)>) {
        if let Some(s) = lams.iter_mut().find(|(kk, _)| *kk == k) { s.1 = b; } else { lams.push((k, b)); }
    }
    // (the lambda banks are built against the round's language; see the lifetime note in Bank)
    let lang_ref: &Lang = lang;
    let mut lams2: Vec<(LamKind, Bank)> = Vec::new();
    if has_t(Ty::Int) {
        cov!("search.put.blk1");
        put(LamKind::Fu, lambda_bank(lang_ref, LamKind::Fu, int_range(lo, hi + 1), default_lambda_consts(), 15000), &mut lams2);
        put(LamKind::Fp, lambda_bank(lang_ref, LamKind::Fp, int_range(lo, hi + 1), default_lambda_consts(), 15000), &mut lams2);
    }
    if has_t(Ty::LInt) {
        cov!("search.put.blk2");
        let mut elems: Vec<i64> = if lists.is_empty() { (0..10).collect() } else { let mut e = lists.clone(); e.sort(); e.dedup(); e };
        if elems.len() > 15 {
            cov!("search.put.blk3");
            elems = (-5..16).collect();
        }
        let (l2, h2) = (lo.min(-30), hi.max(130));
        put(LamKind::Fu, lambda_bank(lang_ref, LamKind::Fu, int_range(l2, h2 + 1), default_lambda_consts(), 15000), &mut lams2);
        put(LamKind::Fp, lambda_bank(lang_ref, LamKind::Fp, int_range(l2, h2 + 1), default_lambda_consts(), 15000), &mut lams2);
        let dom: Vec<Vec<Value>> = (-10..41).flat_map(|s| elems.iter().map(move |a| vec![Value::Int(s), Value::Int(*a)])).collect();
        put(LamKind::Fb, lambda_bank(lang_ref, LamKind::Fb, dom, default_lambda_consts(), 15000), &mut lams2);
    }
    if has_t(Ty::Str) {
        cov!("search.put.blk4");
        let mut chars: Vec<String> = Vec::new();
        for en in &envs {
            cov!("search.put.blk5");
            for (k, t) in &vt {
                cov!("search.put.blk6");
                if *t == Ty::Str {
                    if let Some(Value::Str(s)) = get(en, k) { for c in s.chars() { chars.push(c.to_string()); } }
                }
            }
        }
        chars.extend("abcdefghijklmnopqrstuvwxyz".chars().map(|c| c.to_string()));
        chars.sort();
        chars.dedup();
        let sc: Vec<Value> = consts[1].1.iter().take(6).cloned().collect();
        let dom: Vec<Vec<Value>> = chars.iter().map(|c| vec![Value::str(c)]).collect();
        put(LamKind::Fc, lambda_bank(lang_ref, LamKind::Fc, dom, vec![(Ty::Int, (0..4).map(Value::Int).collect()), (Ty::Str, sc)], 15000), &mut lams2);
    }
    let ctx_vals: Vec<Vec<Option<Value>>> = vt.iter().map(|(k, _)| envs.iter().map(|en| get(en, k)).collect()).collect();
    let ytargets: Vec<Vec<Option<Value>>> = targets.iter().map(|ts| ts.iter().map(tval).collect()).collect();
    let mut col = Collector { nobs, targets: &ytargets, out, noise_on: noise_on && out == Ty::Int, count_near: out == Ty::Int,
                              single: targets.iter().all(|t| t.len() == 1), hyps: vec![], near: 0 };
    let n = ins.len();
    let mut bank = Bank::new(lang_ref, BankArgs { ctx_vals, var_types: vt.clone(), consts, prims: None, max_entries: 300000, max_str: 120000, exclude_ho: false, n, lam_present: vec![] }, lams2);
    if super::trace::active() {
        cov!("search.put.blk7");
        super::trace::round(ins, nobs);
        bank.trace = Some(nobs);
    }
    if !bank.reach.iter().any(|r| r == out.name()) {
        cov!("search.put.blk8");
        cov!("search.put.ret1"); return Ok(FuncOut { hyps: vec![], near: 0 });
    }
    let mut extra: Vec<Hyp> = Vec::new();
    let n0 = bud.g();
    let whole = bud.frac_stop(1.0);
    for &frac in &[0.03, 0.08, 0.2, 0.45, 0.75] {
        cov!("search.put.blk9");
        let stop = whole.map(|w| n0 as f64 + frac * (w - n0 as f64));
        let done = with_stop(bud, stop, |b| bank.grow(b, 1_000_000_000, &mut col))?;
        if matches!(out, Ty::Int | Ty::Str | Ty::Bool) && nobs >= 2 {
            cov!("search.put.blk10");
            let share = if frac == 0.75 || done { 0.25 } else { 0.04 };
            let nb = bud.g();
            let stop = whole.map(|w| nb as f64 + share * (w - n0 as f64));
            match with_stop(bud, stop, |b| unify(&bank, nobs, targets, out, b)) {
                Ok(h) => extra.extend(h),
                Err(e) => rd.log.push(format!("  unifier failed: {e}")),
            }
        }
        if done || bud.out() {
            cov!("search.put.blk11");
            cov!("search.put.brk1"); break;
        }
    }
    rd.ill_typed += bank.ill_typed + bank.lam.iter().map(|(_, b)| b.ill_typed).sum::<usize>();
    let mut hyps = std::mem::take(&mut col.hyps);
    hyps.extend(extra);
    rd.log.push(format!("  func: level {}, {} programs, {} consistent", bank.cur, bank.count, hyps.len()));
    rd.levels.push(("func".into(), bank.cur, bank.count));
    Ok(FuncOut { hyps, near: col.near })
}

/// Run `f` under a `Frac` view whose stop is `stop` (or none).
fn with_stop<T>(bud: &mut Bud, stop: Option<f64>, f: impl FnOnce(&mut Bud) -> T) -> T {
    let pushed = stop.is_some();
    if let Some(s) = stop { bud.stops.push(s); }
    let r = f(bud);
    if pushed { bud.stops.pop(); }
    r
}

pub fn const_bits(v: &Value) -> f64 {
    match v {
        Value::Int(i) => 2.0 + 2.0 * ((i.unsigned_abs() as f64) + 1.0).log2(),
        Value::Bool(b) => 2.0 + 2.0 * ((*b as i64 as f64) + 1.0).log2(),
        Value::Str(s) => 2.0 + 5.0 * char_len(s) as f64,
        o => 2.0 + 5.0 * char_len(&o.to_lit().py_repr()) as f64,
    }
}

pub fn table_bits(values: &[Value], n_entries: usize, labels: Option<&std::collections::HashSet<String>>) -> f64 {
    let mut distinct: Vec<(String, Value)> = Vec::new();
    for v in values {
        cov!("search.table_bits.blk1");
        let c = canon(v);
        if let Some(e) = distinct.iter_mut().find(|(k, _)| *k == c) { e.1 = v.clone(); } else { distinct.push((c, v.clone())); }
    }
    let small = labels.is_some_and(|l| l.len() <= 6);
    let mut b = 0.0;
    for (c, v) in &distinct {
        cov!("search.table_bits.blk2");
        if matches!(v, Value::Str(_)) && small && labels.unwrap().contains(c) {
            cov!("search.table_bits.blk3");
            b += 6.0;
        } else {
            b += if matches!(v, Value::Bool(_)) { 1.0 } else { const_bits(v) };
        }
    }
    b + n_entries as f64 * ((distinct.len() + 1) as f64).log2()
}

type Mask = u128;

struct Masks {
    order: Vec<Mask>,
    map: HashMap<Mask, (Rc<Ex>, f64, Vv)>,
}

impl Masks {
    fn add(&mut self, m: Mask, expr: Rc<Ex>, bits: f64, vec: Vv) {
        if m == 0 {
            cov!("search.add.blk1");
            cov!("search.add.ret1"); return;
        }
        match self.map.get(&m) {
            None => { self.order.push(m); self.map.insert(m, (expr, bits, vec)); }
            Some(old) if bits < old.1 => { self.map.insert(m, (expr, bits, vec)); }
            _ => {}
        }
    }
}

fn cnst(v: Value) -> Rc<Ex> { Rc::new(Ex::Const(v)) }

pub fn unify(bank: &Bank, nobs: usize, targets: &[Vec<Lit>], out: Ty, bud: &mut Bud) -> R<Vec<Hyp>> {
    if nobs < 2 || !targets.iter().all(|t| t.len() == 1) {
        cov!("search.unify.blk1");
        cov!("search.unify.ret1"); return Ok(vec![]);
    }
    assert!(nobs <= 127, "more than 127 observed inputs: the masks would overflow");
    let lib = bank.lang.lib;
    let ys: Vec<Option<Value>> = targets.iter().map(|t| tval(&t[0])).collect();
    let full: Mask = (1u128 << nobs) - 1;
    let mut outh: Vec<Hyp> = Vec::new();
    let terms = bank.by_bits(out, 1500);
    let mut masks = Masks { order: vec![], map: HashMap::new() };
    let pbits = |name: &str, d: f64| bank.lang.by_name.get(name).and_then(|p| bank.bits.get(p)).copied().unwrap_or(d);
    for &r in &terms {
        cov!("search.unify.blk2");
        let rec = &bank.recs[r];
        let mut m: Mask = 0;
        for i in 0..nobs {
            cov!("search.unify.blk3");
            if eq_opt(&rec.vec[i], &ys[i]) { m |= 1 << i; }
        }
        bud.inc();
        masks.add(m, rec.expr.clone(), rec.bits, rec.vec.clone());
    }
    if out == Ty::Int {
        let badd = pbits("add", 5.0);
        for &r in terms.iter().take(300) {
            cov!("search.unify.blk4");
            let rec = &bank.recs[r];
            let v = &rec.vec;
            let mut groups: Vec<(i64, Mask)> = Vec::new();
            for i in 0..nobs {
                cov!("search.unify.blk5");
                if let (Some(Value::Int(a)), Some(Value::Int(y))) = (&v[i], &ys[i]) {
                    cov!("search.unify.blk6");
                    let d = y - a;
                    if let Some(g) = groups.iter_mut().find(|(k, _)| *k == d) { g.1 |= 1 << i; } else { groups.push((d, 1 << i)); }
                } else if is_int(&v[i]) {
                    cov!("search.unify.blk7");
                    cov!("search.unify.ret2"); return Err("TypeError: unsupported operand".into());
                }
            }
            for (d, m) in groups {
                cov!("search.unify.blk8");
                if d == 0 || d.abs() > 1_000_000 {
                    cov!("search.unify.blk9");
                    cov!("search.unify.cont1"); continue;
                }
                bud.inc();
                let vec: Vec<Option<Value>> = v.iter().map(|a| match a {
                    None | Some(Value::Bool(_)) => Ok(None),
                    Some(Value::Int(a)) => Ok(Some(Value::Int(a + d))),
                    Some(_) => Err("TypeError: can only concatenate str".to_string()),
                }).collect::<R<_>>()?;
                let e = Rc::new(Ex::App(Head::Prim(Prim::Add), vec![rec.expr.clone(), cnst(Value::Int(d))]));
                masks.add(m, e, rec.bits + badd + const_bits(&Value::Int(d)), Rc::new(vec));
            }
        }
    }
    if out == Ty::Str {
        let stop = bud.frac_stop(0.4);
        with_stop(bud, stop, |b| cat_terms(bank, &ys, nobs, &mut masks, b, 3000, 60000))?;
    }
    for &m in &masks.order {
        cov!("search.unify.blk10");
        let (expr, bits, vec) = &masks.map[&m];
        if m == full {
            cov!("search.unify.blk11");
            if let Ex::App(Head::Prim(Prim::Add), a) = &**expr {
                cov!("search.unify.blk12");
                if let Some(Ex::Const(c)) = a.get(1).map(|x| &**x) {
                    cov!("search.unify.blk13");
                    let inr = c.as_int().is_some_and(|c| (-1..11).contains(&c));
                    if !inr {
                        cov!("search.unify.blk14");
                        outh.push(Hyp::new(expr.clone(), *bits, (**vec).clone(), "func", bud.g()));
                    }
                }
            }
        }
    }
    let pc = |m: Mask| m.count_ones() as i64;
    let mut top: Vec<Mask> = masks.order.clone();
    top.sort_by(|a, b| (-pc(*a)).cmp(&(-pc(*b))).then(crate::order::fcmp(masks.map[a].1, masks.map[b].1)));
    top.truncate(60);
    let mut bools: Vec<(Mask, RecId)> = Vec::new();
    for r in bank.by_bits(Ty::Bool, 2500) {
        cov!("search.unify.blk15");
        let rec = &bank.recs[r];
        let mut t: Mask = 0;
        let mut ok = true;
        for i in 0..nobs {
            cov!("search.unify.blk16");
            match &rec.vec[i] {
                None => { ok = false; break; }
                Some(b) => if b.truthy() { t |= 1 << i; },
            }
        }
        if ok {
            cov!("search.unify.blk17");
            match bools.iter_mut().find(|(k, _)| *k == t) {
                None => bools.push((t, r)),
                Some(e) => if rec.bits < bank.recs[e.1].bits { e.1 = r; },
            }
        }
    }
    bools.sort_by(|a, b| crate::order::fcmp(bank.recs[a.1].bits, bank.recs[b.1].bits));
    let feats: Vec<RecId> = bank.by_bits(Ty::Int, 150).into_iter().filter(|&r| (0..nobs).all(|i| is_int(&bank.recs[r].vec[i]))).collect();
    let bite = match out { Ty::Int => pbits("ite_i", 5.0), Ty::Str => pbits("ite_s", 5.0), _ => 5.0 };
    let mut pairs: Vec<(f64, Mask, Mask)> = Vec::new();
    for &m1 in &top {
        cov!("search.unify.blk18");
        if m1 == full {
            cov!("search.unify.blk19");
            cov!("search.unify.cont2"); continue;
        }
        for &m2 in &masks.order {
            cov!("search.unify.blk20");
            if m2 != m1 && m2 != full && (m1 | m2) == full {
                cov!("search.unify.blk21");
                let s = masks.map[&m1].1 + masks.map[&m2].1;
                pairs.push((s, m1, m2));
                pairs.push((s, m2, m1));
            }
        }
    }
    pairs.sort_by(|a, b| crate::order::fcmp(a.0, b.0));
    for &(_, m1, m2) in pairs.iter().take(600) {
        cov!("search.unify.blk22");
        let (t1, t2) = (&masks.map[&m1], &masks.map[&m2]);
        let (a_m, b_m) = (m1 & !m2, m2 & !m1);
        if bud.out() {
            cov!("search.unify.blk23");
            cov!("search.unify.brk1"); break;
        }
        bud.inc();
        for &(t, r) in &bools {
            cov!("search.unify.blk24");
            if t & a_m == a_m && t & b_m == 0 {
                cov!("search.unify.blk25");
                bud.inc();
                let rec = &bank.recs[r];
                let vec = vite(&rec.vec, &t1.2, &t2.2);
                let head = match out { Ty::Int => Prim::IteI, Ty::Str => Prim::IteS, _ => break };
                let e = Rc::new(Ex::App(Head::Prim(head), vec![rec.expr.clone(), t1.0.clone(), t2.0.clone()]));
                outh.push(Hyp::new(e, bite + rec.bits + t1.1 + t2.1, vec, "func", bud.g()));
                cov!("search.unify.brk2"); break;
            }
        }
        for &f in &feats {
            cov!("search.unify.blk26");
            let frec = &bank.recs[f];
            let fv = &frec.vec;
            let iv = |i: usize| fv[i].as_ref().unwrap().as_int().unwrap();
            let ia: Vec<i64> = (0..nobs).filter(|i| a_m >> i & 1 == 1).map(iv).collect();
            let ib: Vec<i64> = (0..nobs).filter(|i| b_m >> i & 1 == 1).map(iv).collect();
            if ia.is_empty() || ib.is_empty() {
                cov!("search.unify.blk27");
                cov!("search.unify.cont3"); continue;
            }
            let (lo, hi) = (*ia.iter().max().unwrap(), *ib.iter().min().unwrap());
            if lo >= hi {
                cov!("search.unify.blk28");
                cov!("search.unify.cont4"); continue;
            }
            let allv: Vec<i64> = fv.iter().filter_map(|v| if let Some(Value::Int(i)) = v { Some(*i) } else { None }).collect();
            let tw = |t: i64| 1.0 / ((t.unsigned_abs() as f64) + 1.0);
            let (mn, mx) = (*allv.iter().min().unwrap(), *allv.iter().max().unwrap());
            let zr = { let z = fsum((mn..mx).map(tw)); if z == 0.0 { 1.0 } else { z } };
            let mass = fsum((lo..hi).map(tw));
            let lg = -(mass / zr).log2();
            let tb = 2.0 + frec.bits + t1.1 + t2.1 + if lg > 0.0 { lg } else { 0.0 };
            let mut vals = Vec::with_capacity(fv.len());
            let mut dist: Vec<(usize, Vec<(Value, f64)>)> = Vec::new();
            for (i, v) in fv.iter().enumerate() {
                cov!("search.unify.blk29");
                let (a, b) = (&t1.2[i], &t2.2[i]);
                match v {
                    None | Some(Value::Bool(_)) => vals.push(None),
                    Some(Value::Int(v)) => {
                        cov!("search.unify.blk30");
                        let v = *v;
                        if v <= lo {
                            cov!("search.unify.blk31");
                            vals.push(a.clone());
                        } else if v >= hi {
                            cov!("search.unify.blk32");
                            vals.push(b.clone());
                        } else {
                            let pa = fsum((v..hi).map(tw)) / mass;
                            vals.push(None);
                            let mut d = Vec::new();
                            if let Some(a) = a { d.push((a.clone(), pa)); }
                            if let Some(b) = b { d.push((b.clone(), 1.0 - pa)); }
                            if let (Some(a), Some(b)) = (a, b) {
                                cov!("search.unify.blk33");
                                if canon(a) == canon(b) { d = vec![(a.clone(), 1.0)]; }
                            }
                            dist.push((i, d));
                        }
                    }
                    Some(_) => return Err("TypeError: '<=' not supported".into()),
                }
            }
            bud.inc();
            let e = Ex::Lit(Lit::Tuple(vec![Lit::Str("thresh".into()), frec.expr.to_lit(lib), Lit::Int(lo), Lit::Int(hi), t1.0.to_lit(lib), t2.0.to_lit(lib)]));
            let mut h = Hyp::new(Rc::new(e), tb, vals, "func", bud.g());
            h.dist = if dist.is_empty() { None } else { Some(dist) };
            outh.push(h);
            cov!("search.unify.brk3"); break;
        }
    }
    if matches!(out, Ty::Int | Ty::Str | Ty::Bool) {
        cov!("search.unify.blk34");
        let ycanon: Vec<String> = targets.iter().map(|t| canon_lit(&t[0])).collect();
        let out_labels: std::collections::HashSet<String> = ycanon.iter().cloned().collect();
        for t in [Ty::Int, Ty::Str, Ty::Bool] {
            cov!("search.unify.blk35");
            for r in bank.by_bits(t, 300) {
                cov!("search.unify.blk36");
                bud.inc();
                let rec = &bank.recs[r];
                let kv = &rec.vec;
                let mut tab: Vec<(String, Value, Value)> = Vec::new();
                let mut ok = true;
                for i in 0..nobs {
                    cov!("search.unify.blk37");
                    let Some(k) = &kv[i] else { ok = false; break };
                    let ck = canon(k);
                    if let Some(e) = tab.iter_mut().find(|(c, _, _)| *c == ck) {
                        cov!("search.unify.blk38");
                        if canon(&e.2) != ycanon[i] { ok = false; break; }
                        e.1 = k.clone();
                        e.2 = ys[i].clone().unwrap();
                    } else {
                        tab.push((ck, k.clone(), ys[i].clone().unwrap()));
                    }
                }
                if !ok || tab.len() >= nobs || tab.len() > 8 || tab.len() < 2 {
                    cov!("search.unify.blk39");
                    cov!("search.unify.cont5"); continue;
                }
                let bits = rec.bits + 2.0 + table_bits(&tab.iter().map(|e| e.2.clone()).collect::<Vec<_>>(), tab.len(), Some(&out_labels));
                let vals: Vec<Option<Value>> = kv.iter().map(|k| k.as_ref().and_then(|k| { let c = canon(k); tab.iter().find(|e| e.0 == c).map(|e| e.2.clone()) })).collect();
                let pairs_l: Vec<Lit> = tab.iter().map(|e| Lit::Tuple(vec![e.1.to_lit(), e.2.to_lit()])).collect();
                let e = Ex::Lit(Lit::Tuple(vec![Lit::Str("table".into()), rec.expr.to_lit(lib), Lit::Tuple(pairs_l)]));
                outh.push(Hyp::new(Rc::new(e), bits, vals, "func", bud.g()));
            }
        }
    }
    Ok(outh)
}

fn cat_terms(bank: &Bank, ys: &[Option<Value>], nobs: usize, masks: &mut Masks, bud: &mut Bud, n_prefix: usize, n_index: usize) -> R<()> {
    let mut post: HashMap<(usize, Rc<str>), Vec<RecId>> = HashMap::new();
    for r in bank.by_bits(Ty::Str, n_index) {
        cov!("search.cat_terms.blk1");
        let v = &bank.recs[r].vec;
        for (i, x) in v.iter().enumerate().take(nobs) {
            cov!("search.cat_terms.blk2");
            if let Some(Value::Str(s)) = x { post.entry((i, s.clone())).or_default().push(r); }
        }
    }
    let bcat = bank.lang.by_name.get("cat").and_then(|p| bank.bits.get(p)).copied().unwrap_or(5.0);
    for e in bank.by_bits(Ty::Str, n_prefix) {
        cov!("search.cat_terms.blk3");
        if bud.out() {
            cov!("search.cat_terms.blk4");
            cov!("search.cat_terms.ret1"); return Ok(());
        }
        let erec = &bank.recs[e];
        let v = &erec.vec;
        let mut cnt: Vec<(Mask, RecId)> = Vec::new();
        let mut pos: HashMap<RecId, usize> = HashMap::new();
        for i in 0..nobs {
            cov!("search.cat_terms.blk5");
            if let (Some(Value::Str(a)), Some(Value::Str(y))) = (&v[i], &ys[i]) {
                cov!("search.cat_terms.blk6");
                let (la, ly) = (char_len(a), char_len(y));
                if !a.is_empty() && y.starts_with(&**a) && la < ly {
                    cov!("search.cat_terms.blk7");
                    let rest: Rc<str> = Rc::from(slice_chars(y, la, ly).as_str());
                    if let Some(fs) = post.get(&(i, rest)) {
                        cov!("search.cat_terms.blk8");
                        for &f in fs {
                            cov!("search.cat_terms.blk9");
                            if let Some(&p) = pos.get(&f) { cnt[p].0 |= 1 << i; } else { pos.insert(f, cnt.len()); cnt.push((1 << i, f)); }
                        }
                    }
                }
            }
        }
        for (m, f) in cnt {
            cov!("search.cat_terms.blk10");
            bud.inc();
            let frec = &bank.recs[f];
            let vec: Vec<Option<Value>> = v.iter().zip(frec.vec.iter()).map(|(a, b)| match (a, b) {
                (None, _) | (_, None) => Ok(None),
                (Some(Value::Str(a)), Some(Value::Str(b))) => Ok(if char_len(a) + char_len(b) <= 64 { Some(Value::str(&format!("{a}{b}"))) } else { None }),
                _ => Err("TypeError: unsupported operand for +".to_string()),
            }).collect::<R<_>>()?;
            let ex = Rc::new(Ex::App(Head::Prim(Prim::Cat), vec![erec.expr.clone(), frec.expr.clone()]));
            masks.add(m, ex, bcat + erec.bits + frec.bits, Rc::new(vec));
        }
    }
    Ok(())
}

// ============================================================================================ output decoding
const PAIRS: [(&str, &str); 13] = [("off", "on"), ("0", "1"), ("false", "true"), ("F", "T"), ("no", "yes"), ("dark", "lit"), ("down", "up"),
                                   ("closed", "open"), ("-", "#"), ("o", "x"), ("unlit", "lit"), ("out", "in"), ("low", "high")];

fn is_intstr(v: &str) -> bool {
    let b = v.strip_prefix('-').unwrap_or(v);
    !b.is_empty() && b.chars().all(|c| c.is_ascii_digit())
}

#[derive(Clone, Debug)]
pub enum Col { Int, Bool(Option<String>, Option<String>), Cat(Vec<String>) }

#[derive(Clone, Debug)]
pub struct Decoder {
    pub ok: bool,
    pub mode: &'static str,
    pub k: usize,
    pub ctypes: Vec<Ty>,
    pub sep: Option<String>,
    pub cols: Vec<Col>,
}

impl Decoder {
    pub fn new(elems: &[Lit]) -> Decoder {
        let mut d = Decoder { ok: false, mode: "", k: 0, ctypes: vec![], sep: None, cols: vec![] };
        if elems.is_empty() {
            cov!("search.new.blk1");
            cov!("search.new.ret1"); return d;
        }
        if elems.iter().all(|e| matches!(e, Lit::Bool(_))) {
            cov!("search.new.blk2");
            d.mode = "bool"; d.k = 1; d.ctypes = vec![Ty::Bool]; d.ok = true;
            cov!("search.new.ret2"); return d;
        }
        if elems.iter().all(|e| matches!(e, Lit::Int(_))) {
            cov!("search.new.blk3");
            d.mode = "int"; d.k = 1; d.ctypes = vec![Ty::Int]; d.ok = true;
            cov!("search.new.ret3"); return d;
        }
        let Some(strs) = elems.iter().map(|e| e.as_str()).collect::<Option<Vec<&str>>>() else { return d };
        let mut parts: Option<Vec<Vec<String>>> = None;
        for sep in ["/", ",", " ", ";", "|", ":", "-"] {
            cov!("search.new.blk4");
            let sp: Vec<Vec<String>> = strs.iter().map(|e| e.split(sep).map(|x| x.to_string()).collect()).collect();
            let ks: std::collections::HashSet<usize> = sp.iter().map(|p| p.len()).collect();
            if ks.len() == 1 && *ks.iter().next().unwrap() >= 2 && sp.iter().all(|p| p.iter().all(|x| !x.is_empty())) {
                cov!("search.new.blk5");
                parts = Some(sp);
                d.sep = Some(sep.to_string());
                cov!("search.new.brk1"); break;
            }
        }
        if parts.is_none() {
            cov!("search.new.blk6");
            let lens: std::collections::HashSet<usize> = strs.iter().map(|e| char_len(e)).collect();
            if lens.len() == 1 && *lens.iter().next().unwrap() >= 2 {
                cov!("search.new.blk7");
                parts = Some(strs.iter().map(|e| e.chars().map(|c| c.to_string()).collect()).collect());
                d.sep = Some(String::new());
            }
        }
        let parts = parts.unwrap_or_else(|| { d.sep = None; strs.iter().map(|e| vec![e.to_string()]).collect() });
        d.k = parts[0].len();
        for j in 0..d.k {
            cov!("search.new.blk8");
            let vals: Vec<&String> = parts.iter().map(|p| &p[j]).collect();
            let mut uniq: Vec<String> = Vec::new();
            for v in &vals { if !uniq.contains(v) { uniq.push((*v).clone()); } }
            let all01 = uniq.iter().all(|u| u == "0" || u == "1");
            if uniq.iter().all(|v| is_intstr(v)) && !all01 {
                cov!("search.new.blk9");
                d.cols.push(Col::Int);
                d.ctypes.push(Ty::Int);
            } else if uniq.len() <= 2 {
                cov!("search.new.blk10");
                let (mut zero, mut one) = (None, None);
                for (a, b) in PAIRS {
                    if uniq.iter().all(|u| u == a || u == b) {
                        cov!("search.new.blk11");
                        zero = Some(a.to_string());
                        one = Some(b.to_string());
                        cov!("search.new.brk2"); break;
                    }
                }
                if zero.is_none() && one.is_none() {
                    cov!("search.new.blk12");
                    if uniq.len() == 2 {
                        cov!("search.new.blk13");
                        zero = Some(uniq[0].clone());
                        one = Some(uniq[1].clone());
                    } else if !PAIRS.iter().any(|(_, b)| *b == uniq[0]) {
                        cov!("search.new.blk14");
                        zero = Some(uniq[0].clone());
                    } else {
                        one = Some(uniq[0].clone());
                    }
                }
                d.cols.push(Col::Bool(zero, one));
                d.ctypes.push(Ty::Bool);
            } else {
                d.cols.push(Col::Cat(uniq));
                d.ctypes.push(Ty::Int);
            }
        }
        d.mode = "str";
        d.ok = true;
        d
    }

    pub fn decode(&self, e: &Lit) -> Option<Vec<Value>> {
        if self.mode == "bool" || self.mode == "int" {
            cov!("search.decode.blk1");
            cov!("search.decode.ret1"); return Some(vec![Value::from_lit(e)?]);
        }
        let e = e.as_str()?;
        let p: Vec<String> = match &self.sep {
            Some(s) if !s.is_empty() => e.split(s.as_str()).map(|x| x.to_string()).collect(),
            Some(_) => e.chars().map(|c| c.to_string()).collect(),
            None => vec![e.to_string()],
        };
        if p.len() != self.k {
            cov!("search.decode.blk2");
            cov!("search.decode.ret2"); return None;
        }
        let mut out = Vec::new();
        for (v, c) in p.iter().zip(&self.cols) {
            cov!("search.decode.blk3");
            match c {
                Col::Int => { if !is_intstr(v) { return None; } out.push(Value::Int(v.parse().ok()?)); }
                Col::Bool(z, o) => {
                    cov!("search.decode.blk4");
                    if Some(v) == z.as_ref() { out.push(Value::Bool(false)); } else if Some(v) == o.as_ref() { out.push(Value::Bool(true)); } else { return None; }
                }
                Col::Cat(u) => { out.push(Value::Int(u.iter().position(|x| x == v)? as i64)); }
            }
        }
        Some(out)
    }

    pub fn encode(&self, st: &[Value]) -> Option<Value> {
        if self.mode == "bool" || self.mode == "int" {
            cov!("search.encode.blk1");
            cov!("search.encode.ret1"); return Some(st[0].clone());
        }
        let mut parts: Vec<String> = Vec::new();
        for (v, c) in st.iter().zip(&self.cols) {
            cov!("search.encode.blk2");
            match c {
                Col::Int => match v {
                    Value::Bool(_) => return None,
                    Value::Int(i) => parts.push(i.to_string()),
                    Value::Str(s) => parts.push(s.to_string()),
                    o => parts.push(o.to_lit().py_repr()),
                },
                Col::Bool(z, o) => {
                    cov!("search.encode.blk3");
                    let Value::Bool(b) = v else { return None };
                    let w = if *b { o } else { z };
                    parts.push(w.clone()?);
                }
                Col::Cat(u) => {
                    cov!("search.encode.blk4");
                    let Value::Int(i) = v else { return None };
                    if *i < 0 || *i as usize >= u.len() { return None; }
                    parts.push(u[*i as usize].clone());
                }
            }
        }
        Some(Value::str(&match &self.sep { Some(s) => parts.join(s), None => parts[0].clone() }))
    }
}

// ============================================================================================ visible machines
fn tup(v: &[Value]) -> Value { Value::Tuple(Rc::new(v.to_vec())) }

fn veq(a: &[Value], b: &[Value]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| py_eq(x, y)) }

/// `_run_vis_partial`.
pub fn run_vis_partial(lib: &Library, init: &[Value], upd: &[(Lit, Vec<Node>)], seq: Option<&[Lit]>, k: usize) -> Option<Vec<Vec<Value>>> {
    let seq = seq?;
    let mut st: Vec<Value> = init.to_vec();
    let mut out = Vec::new();
    for a in seq {
        cov!("search.run_vis_partial.blk1");
        let row = &upd.iter().find(|(x, _)| super::library::lit_eq(x, a))?.1;
        let mut env = Env::new();
        for j in 0..k {
            cov!("search.run_vis_partial.blk2");
            env.vars.push((state_sym(j), st.get(j).cloned()));
        }
        let mut new = Vec::with_capacity(row.len());
        for e in row {
            cov!("search.run_vis_partial.blk3");
            new.push(eval(lib, e, &mut env, Mode::Interp)?);
        }
        st = new;
        out.push(st.clone());
    }
    Some(out)
}

fn state_sym(j: usize) -> super::lang::Sym { super::lang::state_sym(j) }

pub fn enc_steps(dec: &Decoder, sts: &[Vec<Value>]) -> Option<Value> {
    let mut out = Vec::new();
    for st in sts {
        cov!("search.enc_steps.blk1");
        out.push(dec.encode(st)?);
    }
    Some(Value::list(out))
}

struct VisCb {
    sigs: Vec<(Vec<usize>, Vec<Value>, Ty)>,
    groups: Vec<Vec<(usize, (Lit, usize))>>,
    open: Vec<bool>,
    found: HashMap<(usize, String), Vec<(RecId, i64)>>,
}

fn fkey(ii: usize, key: &(Lit, usize)) -> (usize, String) { (ii, format!("{}|{}", key.0.py_repr(), key.1)) }

impl OnNew for VisCb {
    fn on_new(&mut self, bank: &Bank, t: Ty, rid: RecId, _: i64, bud: &Bud) -> R<()> {
        let v = &bank.recs[rid].vec;
        for si in 0..self.sigs.len() {
            cov!("search.on_new.blk8");
            if !self.open[si] {
                cov!("search.on_new.blk9");
                cov!("search.on_new.cont1"); continue;
            }
            let (idx, tgt, ct) = &self.sigs[si];
            if *ct != t {
                cov!("search.on_new.blk10");
                cov!("search.on_new.cont2"); continue;
            }
            let hit = idx.iter().zip(tgt).all(|(&i, g)| match &v[i] {
                Some(x) => py_eq(x, g) && std::mem::discriminant(x) == std::mem::discriminant(g),
                None => false,
            });
            if hit {
                cov!("search.on_new.blk11");
                let mut full = true;
                for (ii, key) in &self.groups[si] {
                    cov!("search.on_new.blk12");
                    let fl = self.found.entry(fkey(*ii, key)).or_default();
                    if fl.len() < 6 {
                        cov!("search.on_new.blk13");
                        fl.push((rid, bud.g()));
                    }
                    full = full && fl.len() >= 6;
                }
                if full {
                    cov!("search.on_new.blk14");
                    self.open[si] = false;
                }
            }
        }
        Ok(())
    }
}

fn val_kv(v: &Value) -> KV { kv(v).unwrap() }

pub fn search_vis(rd: &mut Round, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], bud: &mut Bud) -> R<(Vec<Hyp>, Option<Decoder>)> {
    let lang = rd.lang;
    let lib = lang.lib;
    let Some(_acts) = w.action_alphabet() else { return Ok((vec![], None)) };
    let mut elems: Vec<Lit> = Vec::new();
    for ts in targets {
        cov!("search.search_vis.blk1");
        for y in ts {
            cov!("search.search_vis.blk2");
            match y.items() {
                Some(it) => elems.extend(it.iter().cloned()),
                None => return Err("TypeError: object is not iterable".into()),
            }
        }
    }
    let dec = Decoder::new(&elems);
    if !dec.ok || dec.k > 6 {
        cov!("search.search_vis.blk3");
        cov!("search.search_vis.ret1"); return Ok((vec![], None));
    }
    let mut traces: Vec<(Vec<Lit>, Vec<Vec<Value>>)> = Vec::new();
    for (x, ts) in ins[..nobs].iter().zip(targets) {
        cov!("search.search_vis.blk4");
        let seq = w.seq_of(x);
        for y in ts {
            cov!("search.search_vis.blk5");
            let sts: Vec<Option<Vec<Value>>> = y.items().unwrap().iter().map(|e| dec.decode(e)).collect();
            if seq.is_none() || sts.iter().any(|s| s.is_none()) {
                cov!("search.search_vis.blk6");
                cov!("search.search_vis.ret2"); return Ok((vec![], None));
            }
            traces.push((seq.clone().unwrap(), sts.into_iter().map(|s| s.unwrap()).collect()));
        }
    }
    let k = dec.k;
    let ct = dec.ctypes.clone();
    let mk = |n: i64| -> Vec<Value> { ct.iter().map(|t| if *t == Ty::Bool { Value::Bool(false) } else { Value::Int(n) }).collect() };
    let zero = mk(0);
    let mut inits: Vec<(Vec<Value>, f64)> = vec![(zero.clone(), 0.0)];
    if ct.contains(&Ty::Int) {
        cov!("search.search_vis.blk7");
        for &n in w.brief_nums.iter().take(6) {
            cov!("search.search_vis.blk8");
            let st = mk(n);
            if !veq(&st, &zero) && !inits.iter().any(|(i, _)| veq(i, &st)) { inits.push((st, 1.0)); }
        }
        for n in 1..11 {
            cov!("search.search_vis.blk9");
            let st = mk(n);
            if !inits.iter().any(|(i, _)| veq(i, &st)) { inits.push((st, 5.0)); }
        }
    }
    let all_bool = ct.iter().all(|t| *t == Ty::Bool);
    let product = |k: usize| -> Vec<Vec<Value>> {
        (0..(1usize << k)).map(|m| (0..k).map(|j| Value::Bool(m >> (k - 1 - j) & 1 == 1)).collect()).collect()
    };
    if all_bool && k <= 4 {
        cov!("search.search_vis.blk10");
        for b in product(k) {
            cov!("search.search_vis.blk11");
            if !veq(&b, &zero) { inits.push((b, 2.0 + k as f64)); }
        }
    }
    let dom: Vec<Vec<Value>> = if all_bool && k <= 5 {
        cov!("search.search_vis.blk12");
        product(k)
    } else {
        let eq = |a: &Value, b: &Value| py_eq(a, b);
        let mut s1: PySet<Value> = PySet::new();
        for (_, sts) in &traces {
            cov!("search.search_vis.blk13");
            for st in sts { let t = tup(st); let h = pyrt::value_hash(&t).unwrap(); s1.add(t, h, &eq); }
        }
        let mut s2: PySet<Value> = PySet::new();
        for (i, _) in &inits { let t = tup(i); let h = pyrt::value_hash(&t).unwrap(); s2.add(t, h, &eq); }
        let seen = s1.union(&s2, &eq);
        let mut dom: Vec<Vec<Value>> = seen.items().map(|t| match t { Value::Tuple(x) => x.to_vec(), _ => unreachable!() }).collect();
        let mut rng = Random::new(1);
        if k == 1 && ct[0] == Ty::Int {
            for v in -20..61 {
                cov!("search.search_vis.blk14");
                let st = vec![Value::Int(v)];
                if !seen.items().any(|t| py_eq(t, &tup(&st))) { dom.push(st); }
            }
        }
        while dom.len() < 64 {
            cov!("search.search_vis.blk15");
            let st: Vec<Value> = ct.iter().map(|t| if *t == Ty::Bool { Value::Bool(rng.random() < 0.5) } else { Value::Int(rng.randint(-10, 40).unwrap()) }).collect();
            if !dom.iter().any(|d| veq(d, &st)) { dom.push(st); }
        }
        dom
    };
    let mut dindex: HashMap<KV, usize> = HashMap::new();
    for (i, st) in dom.iter().enumerate() { dindex.insert(val_kv(&tup(st)), i); }
    let var_types: Vec<(String, Ty)> = (0..k).map(|j| (format!("s{j}"), ct[j])).collect();
    let ctx_vals: Vec<Vec<Option<Value>>> = (0..k).map(|j| dom.iter().map(|st| Some(st[j].clone())).collect()).collect();
    let mut consts: Vec<(Ty, Vec<Value>)> = vec![(Ty::Bool, vec![Value::Bool(false), Value::Bool(true)])];
    if ct.contains(&Ty::Int) {
        cov!("search.search_vis.blk16");
        let mut c: Vec<Value> = (0..11).map(Value::Int).collect();
        c.extend(w.brief_nums.iter().filter(|&&n| n > 10).take(3).map(|&n| Value::Int(n)));
        consts.push((Ty::Int, c));
    }
    // subproblems per init
    type Subs = Vec<((Lit, usize), Vec<(usize, Value)>)>;
    let mut subs_by_init: Vec<(Vec<Value>, f64, Subs)> = Vec::new();
    for (init, ib) in &inits {
        cov!("search.search_vis.blk17");
        let mut subs: Subs = Vec::new();
        let mut ok = true;
        for (seq, sts) in &traces {
            cov!("search.search_vis.blk18");
            let mut prev = init.clone();
            for (a, st) in seq.iter().zip(sts) {
                cov!("search.search_vis.blk19");
                let Some(&pi) = dindex.get(&val_kv(&tup(&prev))) else { ok = false; break };
                for j in 0..k {
                    cov!("search.search_vis.blk20");
                    let key = (a.clone(), j);
                    let e = match subs.iter_mut().position(|(kk, _)| super::library::lit_eq(&kk.0, &key.0) && kk.1 == j) {
                        Some(p) => p,
                        None => { subs.push((key, vec![])); subs.len() - 1 }
                    };
                    subs[e].1.push((pi, st[j].clone()));
                }
                prev = st.clone();
            }
        }
        for (_, lst) in &subs {
            cov!("search.search_vis.blk21");
            let mut d: Vec<(usize, Value)> = Vec::new();
            for (i, t) in lst {
                cov!("search.search_vis.blk22");
                match d.iter().find(|(j, _)| j == i) {
                    Some((_, t0)) => if !py_eq(t0, t) { ok = false; },
                    None => d.push((*i, t.clone())),
                }
            }
        }
        if ok {
            cov!("search.search_vis.blk23");
            let subs2: Subs = subs.into_iter().map(|(key, lst)| {
                let mut u: Vec<(usize, Value)> = Vec::new();
                for (i, t) in lst { if !u.iter().any(|(j, x)| *j == i && py_eq(x, &t)) { u.push((i, t)); } }
                u.sort_by(|a, b| a.0.cmp(&b.0).then(py_cmp(&a.1, &b.1).unwrap()));
                (key, u)
            }).collect();
            subs_by_init.push((init.clone(), *ib, subs2));
        }
    }
    if subs_by_init.is_empty() {
        cov!("search.search_vis.blk24");
        cov!("search.search_vis.ret3"); return Ok((vec![], None));
    }
    let mut cb = VisCb { sigs: vec![], groups: vec![], open: vec![], found: HashMap::new() };
    let mut sig_ix: HashMap<(Vec<usize>, Vec<KV>, Ty), usize> = HashMap::new();
    for (ii, (_, _, subs)) in subs_by_init.iter().enumerate() {
        cov!("search.search_vis.blk25");
        for (key, lst) in subs {
            cov!("search.search_vis.blk26");
            let idx: Vec<usize> = lst.iter().map(|(i, _)| *i).collect();
            let tg: Vec<Value> = lst.iter().map(|(_, t)| t.clone()).collect();
            let skey = (idx.clone(), tg.iter().map(val_kv).collect::<Vec<_>>(), ct[key.1]);
            let si = *sig_ix.entry(skey).or_insert_with(|| { cb.sigs.push((idx, tg, ct[key.1])); cb.groups.push(vec![]); cb.open.push(true); cb.sigs.len() - 1 });
            cb.groups[si].push((ii, key.clone()));
        }
    }
    let prims: Vec<usize> = lang.prods.iter().enumerate().filter(|(_, p)| !p.is_ho()).map(|(i, _)| i).collect();
    let mut bank = Bank::new(lang, BankArgs { ctx_vals, var_types, consts, prims: Some(&prims), max_entries: 60000, max_str: 120000, exclude_ho: false, n: dom.len(), lam_present: vec![] }, vec![]);
    loop {
        let mut done = false;
        for (ii, (_, _, subs)) in subs_by_init.iter().enumerate() {
            cov!("search.search_vis.blk27");
            if subs.iter().all(|(key, _)| cb.found.get(&fkey(ii, key)).map_or(0, |v| v.len()) >= 3) { done = true; }
        }
        if done && bank.cur >= 14 {
            cov!("search.search_vis.blk28");
            cov!("search.search_vis.brk1"); break;
        }
        let mc = bank.cur + 1;
        if !bank.grow(bud, mc, &mut cb)? {
            cov!("search.search_vis.blk29");
            cov!("search.search_vis.brk2"); break;
        }
        if bank.cur > 80 {
            cov!("search.search_vis.blk30");
            cov!("search.search_vis.brk3"); break;
        }
    }
    rd.ill_typed += bank.ill_typed + bank.lam.iter().map(|(_, b)| b.ill_typed).sum::<usize>();
    let mut hyps = Vec::new();
    for (ii, (init, ib, subs)) in subs_by_init.iter().enumerate() {
        cov!("search.search_vis.blk31");
        if !subs.iter().all(|(key, _)| cb.found.get(&fkey(ii, key)).is_some_and(|v| !v.is_empty())) {
            cov!("search.search_vis.blk32");
            cov!("search.search_vis.cont1"); continue;
        }
        let mut keys: Vec<&(Lit, usize)> = subs.iter().map(|(k, _)| k).collect();
        let kstr = |k: &(Lit, usize)| Lit::Tuple(vec![k.0.clone(), Lit::Int(k.1 as i64)]).py_repr();
        keys.sort_by_key(|a| kstr(a));
        let per: Vec<&Vec<(RecId, i64)>> = keys.iter().map(|k| &cb.found[&fkey(ii, k)]).collect();
        let mut rng = Random::new(7 + ii as i64);
        let mut joints: Vec<Vec<usize>> = vec![vec![0; keys.len()]];
        for _ in 0..40 {
            cov!("search.search_vis.blk33");
            let mut pick = Vec::new();
            for fl in &per {
                cov!("search.search_vis.blk34");
                let ws: Vec<f64> = fl.iter().map(|(r, _)| 2f64.powf(-bank.recs[*r].bits)).collect();
                pick.push(rng.choices_weighted(&ws).unwrap());
            }
            joints.push(pick);
        }
        let mut seen_j: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        for jt in joints {
            cov!("search.search_vis.blk35");
            if !seen_j.insert(jt.clone()) {
                cov!("search.search_vis.blk36");
                cov!("search.search_vis.cont2"); continue;
            }
            let mut upd: Vec<(Lit, Vec<Option<Rc<Ex>>>)> = Vec::new();
            let mut bits = ib + (inits.len() as f64).log2();
            let mut node = 0i64;
            for (key, (&pi, fl)) in keys.iter().zip(jt.iter().zip(&per)) {
                cov!("search.search_vis.blk37");
                let (rid, nd) = fl[pi];
                let rec = &bank.recs[rid];
                let p = match upd.iter().position(|(a, _)| super::library::lit_eq(a, &key.0)) {
                    Some(p) => p,
                    None => { upd.push((key.0.clone(), vec![None; k])); upd.len() - 1 }
                };
                upd[p].1[key.1] = Some(rec.expr.clone());
                bits += rec.bits;
                node = node.max(nd);
            }
            let init_l = Lit::Tuple(init.iter().map(|v| v.to_lit()).collect());
            let upd_l = Lit::Dict(upd.iter().map(|(a, row)| (a.clone(), Lit::Tuple(row.iter().map(|e| e.as_ref().map_or(Lit::None, |e| e.to_lit(lib))).collect()))).collect());
            let upd_n: Vec<(Lit, Vec<Node>)> = upd.iter().map(|(a, row)| (a.clone(), row.iter().map(|e| e.as_ref().map_or(Node::Fail(0), |e| Node::compile(&e.to_lit(lib), lib))).collect())).collect();
            let complete: Vec<bool> = upd.iter().map(|(_, row)| row.iter().all(|e| e.is_some())).collect();
            let upd_ok: Vec<(Lit, Vec<Node>)> = upd_n.into_iter().zip(&complete).filter(|(_, c)| **c).map(|(u, _)| u).collect();
            let vals: Vec<Option<Value>> = ins.iter().map(|x| {
                let s = w.seq_of(x);
                let s = s.as_deref();
                // an action whose row is incomplete fails like a missing row
                if let Some(s) = s { if s.iter().any(|a| upd.iter().zip(&complete).any(|((b, _), c)| !c && super::library::lit_eq(a, b))) { return None; } }
                run_vis_partial(lib, init, &upd_ok, s, k).and_then(|v| enc_steps(&dec, &v))
            }).collect();
            let expr = Ex::Lit(Lit::Tuple(vec![Lit::Str("scan_vis".into()), init_l, upd_l]));
            hyps.push(Hyp::new(Rc::new(expr), bits, vals, "vis", node));
        }
    }
    let ctn: Vec<String> = ct.iter().map(|t| format!("'{}'", t.name())).collect();
    rd.log.push(format!("  vis: {k} components [{}], level {}, {} programs, {} machines", ctn.join(", "), bank.cur, bank.count, hyps.len()));
    rd.levels.push(("vis".into(), bank.cur, bank.count));
    Ok((hyps, Some(dec)))
}

// ============================================================================================ hidden registers
pub fn aval_of(acts: &[Lit]) -> Vec<(Lit, Value)> {
    let numeric = acts.iter().all(|a| matches!(a, Lit::Int(_)));
    acts.iter().enumerate().map(|(i, a)| (a.clone(), if numeric { Value::from_lit(a).unwrap() } else { Value::Int(i as i64) })).collect()
}

fn aval_get<'a>(aval: &'a [(Lit, Value)], a: &Lit) -> Option<&'a Value> {
    aval.iter().find(|(k, _)| super::library::lit_eq(k, a)).map(|(_, v)| v)
}

pub fn hid_run(lib: &Library, expr: &Lit, seq: Option<&[Lit]>, aval: &[(Lit, Value)]) -> Option<Value> {
    let seq = seq?;
    let s: Vec<Value> = seq.iter().map(|a| aval_get(aval, a).cloned()).collect::<Option<_>>()?;
    let node = Node::compile(expr, lib);
    let mut env = Env::new();
    env.vars.push((super::lang::SYM_SEQ, Some(Value::list(s))));
    eval(lib, &node, &mut env, Mode::Interp)
}

fn hid_hyp(lib: &Library, w: &World, expr: Lit, bits: f64, ins: &[Lit], aval: &[(Lit, Value)], node: i64) -> Hyp {
    let vals = ins.iter().map(|x| hid_run(lib, &expr, w.seq_of(x).as_deref(), aval)).collect();
    Hyp::new(Rc::new(Ex::Lit(expr)), bits, vals, "hid", node)
}

pub fn search_hid(rd: &mut Round, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], bud: &mut Bud) -> R<Vec<Hyp>> {
    let lang = rd.lang;
    let lib = lang.lib;
    let Some(acts) = w.action_alphabet() else { return Ok(vec![]) };
    let aval = aval_of(&acts);
    let ys_all: Vec<&Lit> = targets.iter().flatten().collect();
    if ys_all.is_empty() {
        cov!("search.search_hid.blk1");
        cov!("search.search_hid.ret1"); return Ok(vec![]);
    }
    let steps = ys_all.iter().all(|y| matches!(y, Lit::List(_)));
    let mut traces: Vec<(Vec<Value>, Lit)> = Vec::new();
    for (x, ts) in ins[..nobs].iter().zip(targets) {
        cov!("search.search_hid.blk2");
        let Some(seq) = w.seq_of(x) else { return Ok(vec![]) };
        let Some(sv) = seq.iter().map(|a| aval_get(&aval, a).cloned()).collect::<Option<Vec<_>>>() else { return Ok(vec![]) };
        for y in ts {
            cov!("search.search_hid.blk3");
            if steps && y.items().unwrap().len() != seq.len() {
                cov!("search.search_hid.blk4");
                cov!("search.search_hid.ret2"); return Ok(vec![]);
            }
            traces.push((sv.clone(), y.clone()));
        }
    }
    let mut labels: Vec<String> = traces.iter().flat_map(|(_, y)| if steps { y.items().unwrap().iter().map(canon_lit).collect::<Vec<_>>() } else { vec![canon_lit(y)] }).collect();
    labels.sort();
    labels.dedup();
    if labels.len() > 12 {
        cov!("search.search_hid.blk5");
        cov!("search.search_hid.ret3"); return Ok(vec![]);
    }
    let mut a_dom: Vec<i64> = aval.iter().map(|(_, v)| v.as_int().unwrap()).collect();
    a_dom.sort();
    a_dom.dedup();
    let mut cidx: HashMap<(i64, i64), usize> = HashMap::new();
    let mut sv = Vec::new();
    let mut avv = Vec::new();
    for s in -10..41 {
        cov!("search.search_hid.blk6");
        for &a in &a_dom {
            cov!("search.search_hid.blk7");
            cidx.insert((s, a), sv.len());
            sv.push(Some(Value::Int(s)));
            avv.push(Some(Value::Int(a)));
        }
    }
    let n = sv.len();
    let it = |t: &Ty| matches!(t, Ty::Int | Ty::Bool);
    let prims: Vec<usize> = lang.prods.iter().enumerate().filter(|(_, p)| !p.is_ho() && !p.bad_ret && it(&p.ret) && p.args.iter().all(|a| matches!(a, Arg::V(t) if it(t)))).map(|(i, _)| i).collect();
    let consts = vec![(Ty::Int, (0..11).map(Value::Int).collect()), (Ty::Bool, vec![])];
    let mut bank = Bank::new(lang, BankArgs { ctx_vals: vec![sv, avv], var_types: vec![("s".into(), Ty::Int), ("a".into(), Ty::Int)], consts, prims: Some(&prims), max_entries: 40000, max_str: 120000, exclude_ho: false, n, lam_present: vec![] }, vec![]);
    let mut half = bud.sub(0.45);
    bank.grow(&mut half, 1_000_000_000, &mut NoCb)?;
    bud.nodes += half.nodes;
    rd.ill_typed += bank.ill_typed + bank.lam.iter().map(|(_, b)| b.ill_typed).sum::<usize>();
    let mut inits: Vec<i64> = vec![0, 1];
    inits.extend(w.brief_nums.iter().filter(|&&n| (-10..=40).contains(&n) && n != 0 && n != 1).take(3));
    let nexts = bank.by_bits(Ty::Int, usize::MAX);
    let outs_b = bank.by_bits(Ty::Bool, 1500);
    let outs_i = bank.by_bits(Ty::Int, 800);
    let lab_set: std::collections::HashSet<String> = labels.iter().cloned().collect();
    let mode = if steps { "steps" } else { "final" };
    let mut hyps: Vec<Hyp> = Vec::new();
    let mut tried = 0usize;
    for &rn in &nexts {
        cov!("search.search_hid.blk8");
        if bud.out() || hyps.len() >= 200 {
            cov!("search.search_hid.blk9");
            cov!("search.search_hid.brk1"); break;
        }
        let nv = bank.recs[rn].vec.clone();
        for &init in &inits {
            cov!("search.search_hid.blk10");
            bud.inc();
            tried += 1;
            let mut req: Vec<(usize, String)> = Vec::new();
            let mut req_s2: Vec<(Value, String)> = Vec::new();
            let mut ok: Option<bool> = Some(true);
            for (seq, y) in &traces {
                cov!("search.search_hid.blk11");
                let mut s = Value::Int(init);
                for (t, a) in seq.iter().enumerate() {
                    cov!("search.search_hid.blk12");
                    let key = match (&s, a) { (Value::Int(s), Value::Int(a)) => Some((*s, *a)), _ => None };
                    let Some(&ci) = key.and_then(|k| cidx.get(&k)) else { ok = Some(false); break };
                    let s2 = match &nv[ci] { None | Some(Value::Bool(_)) => { ok = Some(false); break } Some(v) => v.clone() };
                    if steps || t == seq.len() - 1 {
                        cov!("search.search_hid.blk13");
                        let lab = canon_lit(if steps { &y.items().unwrap()[t] } else { y });
                        match req.iter().find(|(c, _)| *c == ci) {
                            Some((_, l)) => if *l != lab { ok = None; },
                            None => req.push((ci, lab.clone())),
                        }
                        req_s2.push((s2.clone(), lab));
                    }
                    s = s2;
                }
                if ok != Some(true) {
                    cov!("search.search_hid.blk14");
                    cov!("search.search_hid.brk2"); break;
                }
            }
            if ok == Some(false) {
                cov!("search.search_hid.blk15");
                cov!("search.search_hid.cont1"); continue;
            }
            let rrec = &bank.recs[rn];
            if req_s2.iter().all(|(s2, lab)| canon(s2) == *lab) {
                cov!("search.search_hid.blk16");
                let expr = Lit::Tuple(vec![Lit::Str("scan_hid".into()), Lit::Int(init), rrec.expr.to_lit(lib), Lit::None, Lit::None, Lit::Str(mode.into())]);
                hyps.push(hid_hyp(lib, w, expr, rrec.bits + 3.0, ins, &aval, bud.g()));
                cov!("search.search_hid.cont2"); continue;
            }
            if ok.is_none() {
                cov!("search.search_hid.blk17");
                cov!("search.search_hid.cont3"); continue;
            }
            let cands: Vec<(RecId, Ty)> = outs_b.iter().map(|&r| (r, Ty::Bool)).chain(outs_i.iter().map(|&r| (r, Ty::Int))).collect();
            for (ro, kind) in cands {
                cov!("search.search_hid.blk18");
                bud.inc();
                if bud.g() % 512 == 0 && bud.out() {
                    cov!("search.search_hid.blk19");
                    cov!("search.search_hid.brk3"); break;
                }
                let ov = &bank.recs[ro].vec;
                let mut tab: Vec<(Value, String)> = Vec::new();
                let mut good = true;
                for (ci, lab) in &req {
                    cov!("search.search_hid.blk20");
                    let Some(o) = &ov[*ci] else { good = false; break };
                    match tab.iter().find(|(k, _)| py_eq(k, o)) {
                        Some((_, l)) => if l != lab { good = false; break; },
                        None => tab.push((o.clone(), lab.clone())),
                    }
                }
                if !good || (kind == Ty::Int && tab.len() > 2usize.max(labels.len())) {
                    cov!("search.search_hid.blk21");
                    cov!("search.search_hid.cont4"); continue;
                }
                let tvals: Vec<Value> = tab.iter().map(|(_, l)| pyrt::json_loads_value(l).expect("label")).collect();
                let table = Lit::Tuple(tab.iter().zip(&tvals).map(|((k, _), v)| Lit::Tuple(vec![k.to_lit(), v.to_lit()])).collect());
                let orec = &bank.recs[ro];
                let expr = Lit::Tuple(vec![Lit::Str("scan_hid".into()), Lit::Int(init), rrec.expr.to_lit(lib), orec.expr.to_lit(lib), table, Lit::Str(mode.into())]);
                let bits = rrec.bits + orec.bits + 3.0 + table_bits(&tvals, tab.len(), Some(&lab_set));
                hyps.push(hid_hyp(lib, w, expr, bits, ins, &aval, bud.g()));
                cov!("search.search_hid.brk4"); break;
            }
        }
    }
    rd.log.push(format!("  hid: {} actions, bank level {} ({}), {} next/init tried, {} machines", acts.len(), bank.cur, bank.count, tried, hyps.len()));
    rd.levels.push(("hid".into(), bank.cur, bank.count));
    Ok(hyps)
}

// ============================================================================================ posterior
const NOISE_QS: [f64; 3] = [0.3, 0.6, 1.0];
const NOISE_SIGMAS: [f64; 2] = [0.7, 1.5];

fn lap(r: i64, s: f64) -> f64 {
    let a = (-1.0 / s).exp();
    (1.0 - a) / (1.0 + a) * a.powf(r.unsigned_abs() as f64)
}

pub fn noisy_loglik(resids: &[i64]) -> f64 {
    let mut tot = Vec::new();
    for q in NOISE_QS {
        for s in NOISE_SIGMAS {
            let mut lg = 0.0;
            for &r in resids {
                cov!("search.noisy_loglik.blk1");
                let p = (1.0 - q) * (if r == 0 { 1.0 } else { 0.0 }) + q * lap(r, s);
                if p <= 0.0 {
                    cov!("search.noisy_loglik.blk2");
                    lg = -1e9;
                    cov!("search.noisy_loglik.brk1"); break;
                }
                lg += p.ln();
            }
            tot.push(lg);
        }
    }
    let m = tot.iter().cloned().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    m + (fsum(tot.iter().map(|t| (t - m).exp())) / tot.len() as f64).ln()
}

fn flat_of(o: &Lit) -> Vec<Lit> { match o { Lit::List(l) => l.clone(), x => vec![x.clone()] } }

pub fn vague1(y: &Lit, seen: &[(Lit, Lit)]) -> f64 {
    let outs: Vec<&Lit> = seen.iter().map(|(_, o)| o).collect();
    let flat: Vec<Lit> = outs.iter().flat_map(|o| flat_of(o)).collect();
    let nums: Vec<i64> = flat.iter().filter_map(|v| if let Lit::Int(i) = v { Some(*i) } else { None }).collect();
    let labels: std::collections::HashSet<String> = flat.iter().filter(|v| !isnum_lit(v)).map(canon_lit).collect();
    let chars: std::collections::HashSet<char> = flat.iter().filter_map(|v| v.as_str()).flat_map(|s| s.chars()).collect();
    let one = |v: &Lit| -> f64 {
        if let Lit::Int(_) = v {
            cov!("search.vague1.blk1");
            let spread = if nums.is_empty() { 0 } else { nums.iter().max().unwrap() - nums.iter().min().unwrap() };
            cov!("search.vague1.ret1"); return 1.0 / (2 * spread + 20) as f64;
        }
        if let Lit::Str(s) = v {
            cov!("search.vague1.blk2");
            if labels.contains(&canon_lit(v)) {
                cov!("search.vague1.blk3");
                cov!("search.vague1.ret2"); return 0.5 / (labels.len() + 1) as f64;
            }
            cov!("search.vague1.ret3"); return 0.5 * (1.0 / (chars.len() + 27) as f64).powf((char_len(s) + 1).min(8) as f64);
        }
        1.0 / (labels.len() + 3) as f64
    };
    let kt = |v: &Lit, pool_len: usize, counts: &HashMap<String, usize>| -> f64 {
        let c = counts.get(&canon_lit(v)).copied().unwrap_or(0);
        if c > 0 { c as f64 / (pool_len + 1) as f64 } else { one(v) / (pool_len + 1) as f64 }
    };
    if let Lit::List(yl) = y {
        cov!("search.vague1.blk4");
        let mut counts = HashMap::new();
        for v in &flat { *counts.entry(canon_lit(v)).or_insert(0) += 1; }
        let mut p = 0.3;
        for v in yl.iter().take(12) {
            cov!("search.vague1.blk5");
            p *= 0.5 * one(v) + 0.5 * kt(v, flat.len(), &counts);
        }
        cov!("search.vague1.ret4"); return p.max(1e-30);
    }
    let mut counts = HashMap::new();
    for o in &outs { *counts.entry(canon_lit(o)).or_insert(0) += 1; }
    (0.5 * one(y) + 0.5 * kt(y, outs.len(), &counts)).max(1e-30)
}

pub fn vague_logp(obs: &[(Lit, Lit)]) -> f64 {
    let mut lg = 0.0;
    let mut seen: Vec<(Lit, Lit)> = Vec::new();
    for (x, y) in obs {
        cov!("search.vague_logp.blk1");
        let kx = lkey(x);
        let prev: Vec<&Lit> = seen.iter().filter(|(xx, _)| lkey(xx) == kx).map(|(_, o)| o).collect();
        if let Some(p0) = prev.first() {
            cov!("search.vague_logp.blk2");
            lg += (if canon_lit(y) == canon_lit(p0) { 0.9 } else { 0.1 * vague1(y, &seen) }).ln();
        } else {
            lg += vague1(y, &seen).ln();
        }
        seen.push((x.clone(), y.clone()));
    }
    lg
}

/// `score`: posterior weights, the outside-the-language share; hyps sorted by weight.
pub fn score(hyps: Vec<Hyp>, w: &World, nobs: usize, targets: &[Vec<Lit>]) -> R<(Vec<Hyp>, f64)> {
    let mut p_noisy: f64 = if w.noise_cue { 0.5 } else { 0.2 };
    let rep_vary = targets.iter().any(|ts| ts.iter().map(canon_lit).collect::<std::collections::HashSet<_>>().len() > 1);
    if rep_vary && 0.9 > p_noisy {
        cov!("search.score.blk1");
        p_noisy = 0.9;
    }
    let ln2 = std::f64::consts::LN_2;
    let mut best_order: Vec<String> = Vec::new();
    let mut best: HashMap<String, (f64, Hyp)> = HashMap::new();
    for (uid, mut h) in hyps.into_iter().enumerate() {
        cov!("search.score.blk2");
        h.uid = uid;
        let ll = if h.loglik.is_none() {
            cov!("search.score.blk3");
            let mut res = Vec::new();
            for i in 0..nobs {
                cov!("search.score.blk4");
                let p = match &h.vals[i] { Some(Value::Int(p)) => *p, Some(Value::Bool(b)) => *b as i64, _ => return Err("TypeError: unsupported operand for -".into()) };
                for y in &targets[i] {
                    cov!("search.score.blk5");
                    let Lit::Int(y) = y else { return Err("TypeError: unsupported operand for -".into()) };
                    res.push(y - p);
                }
            }
            p_noisy.ln() + noisy_loglik(&res)
        } else if !rep_vary { (1.0 - p_noisy).ln() } else { -50.0 };
        h.loglik = Some(ll);
        let key = if h.dist.is_none() { h.vals.iter().map(canon_o).collect::<Vec<_>>().join("\u{1}") } else { format!("\u{2}{uid}") };
        let lw = -h.bits * ln2 + ll;
        match best.get_mut(&key) {
            None => { best_order.push(key.clone()); best.insert(key, (lw, h)); }
            Some(old) => {
                cov!("search.score.blk6");
                let src = old.1.src | h.src;
                if lw > old.0 {
                    cov!("search.score.blk7");
                    if old.1.node < h.node { h.node = old.1.node; }
                    *old = (lw, h);
                } else if h.node < old.1.node {
                    cov!("search.score.blk8");
                    old.1.node = h.node;
                }
                old.1.src = src;
            }
        }
    }
    let mut hs: Vec<Hyp> = best_order.iter().map(|k| best.remove(k).unwrap().1).collect();
    if hs.is_empty() {
        cov!("search.score.blk9");
        cov!("search.score.ret1"); return Ok((vec![], 1.0));
    }
    let lws: Vec<f64> = hs.iter().map(|h| -h.bits * ln2 + h.loglik.unwrap()).collect();
    let m = lws.iter().cloned().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    let z = fsum(lws.iter().map(|l| (l - m).exp()));
    let log_lang = m + z.ln();
    for (h, l) in hs.iter_mut().zip(&lws) {
        cov!("search.score.blk10");
        h.w = (l - m).exp() / z;
    }
    let lv = vague_logp(&w.obs);
    let a = PI_OUT.ln() + lv;
    let b = (1.0 - PI_OUT).ln() + log_lang;
    let mm = if b > a { b } else { a };
    let p_out = (a - mm).exp() / ((a - mm).exp() + (b - mm).exp());
    hs.sort_by(|x, y| crate::order::fcmp(-x.w, -y.w));
    Ok((hs, p_out))
}

/// `vote(hyps, i, top)`: canon-keyed votes in insertion order and the unknown mass.
pub fn vote(hyps: &[Hyp], i: usize, top: Option<usize>) -> (Vec<(String, f64)>, f64) {
    let mut votes: Vec<(String, f64)> = Vec::new();
    let mut unknown = 0.0;
    for h in hyps.iter().take(top.unwrap_or(usize::MAX)) {
        cov!("search.vote.blk1");
        let d = h.pred(i);
        let mut s = 0.0;
        for (v, p) in &d {
            cov!("search.vote.blk2");
            let c = canon(v);
            match votes.iter_mut().find(|(k, _)| *k == c) {
                Some(e) => e.1 += h.w * p,
                None => votes.push((c, 0.0 + h.w * p)),
            }
            s += p;
        }
        let r = 1.0 - s;
        unknown += h.w * if r > 0.0 { r } else { 0.0 };
    }
    (votes, unknown)
}

pub fn entropy(ps: &[f64]) -> f64 {
    let t = fsum(ps.iter().copied());
    if t > 0.0 { -fsum(ps.iter().filter(|p| **p > 0.0).map(|p| p / t * (p / t).log2())) } else { 0.0 }
}

pub fn eig(hyps: &[Hyp], i: usize, p_out: f64) -> f64 {
    let (votes, unknown) = vote(hyps, i, Some(300));
    let mut ps: Vec<f64> = votes.iter().map(|(_, v)| v * (1.0 - p_out)).collect();
    for _ in 0..4 { ps.push(unknown * (1.0 - p_out) / 4.0); }
    for _ in 0..4 { ps.push(p_out / 4.0); }
    entropy(&ps)
}

// ============================================================================================ one round
pub fn shape_shares(w: &World, kind: Option<&str>) -> Vec<(&'static str, f64)> {
    let mut shapes: Vec<&'static str> = Vec::new();
    let seqok = w.action_alphabet().is_some();
    match kind {
        Some("int" | "str" | "bool" | "lint" | "lstr") => {
            cov!("search.shape_shares.blk1");
            shapes.push("func");
            if seqok && matches!(kind, Some("int" | "str" | "bool")) { shapes.push("hid"); }
        }
        Some("steps") => {
            cov!("search.shape_shares.blk2");
            if w.obs.iter().all(|(_, y)| y.items().is_some_and(|l| l.iter().all(|e| matches!(e, Lit::Int(_) | Lit::Bool(_))))) && w.schema_is_list {
                cov!("search.shape_shares.blk3");
                shapes.push("func");
            }
            if seqok { shapes.push("vis"); shapes.push("hid"); }
        }
        _ => {}
    }
    let n = shapes.len() as f64;
    shapes.into_iter().map(|s| (s, 1.0 / n)).collect()
}

pub struct RoundOut {
    pub hyps: Vec<Hyp>,
    pub p_out: f64,
    pub ins: Vec<Lit>,
    pub nobs: usize,
    pub shapes: Vec<&'static str>,
    pub kind: Option<&'static str>,
    pub last_near: usize,
    pub runs: Vec<(String, i64, i64)>,
    pub dec: Option<Decoder>,
}

/// A stage run before the shapes (the v1 M2 role and machine stages).
pub type Stage<'a> = dyn FnMut(&mut Round, &[Lit], usize, &[Vec<Lit>], &str, &mut Bud) -> R<Vec<Hyp>> + 'a;

/// `search_all` (POC, or v1 M2 with `m2 = true`: the interleave divides by max(sk, 1e-9), and the
/// role and machine stages run first when given).
pub fn search_all(rd: &mut Round, w: &World, bud: &mut Bud, extra: &[Lit], m2: bool,
                  role: Option<(&mut Stage, f64)>, machine: Option<&mut Stage>) -> RoundOut {
    let (ins, nobs, targets) = w.contexts(extra);
    let kind = w.out_kind();
    let shares = shape_shares(w, kind);
    let noise_on = kind == Some("int") && w.noise_allowed();
    let mut hyps: Vec<Hyp> = Vec::new();
    let mut runs: Vec<(String, f64, i64, i64, Vec<Hyp>)> = Vec::new();
    let mut last_near = 0;
    let mut dec = None;
    if let Some((stage, share)) = role {
        cov!("search.search_all.blk1");
        let mut sub = bud.sub(share);
        let base = bud.nodes;
        sub.base = base;
        let hs = match stage(rd, &ins, nobs, &targets, kind.unwrap_or(""), &mut sub) {
            Ok(h) => h,
            Err(e) => { rd.log.push(format!("  role stage failed: {e}")); vec![] }
        };
        bud.nodes = base + sub.nodes;
        runs.push(("role".into(), share, base, sub.nodes, hs));
    }
    if let Some(stage) = machine {
        cov!("search.search_all.blk2");
        let base = bud.nodes;
        let hs = match stage(rd, &ins, nobs, &targets, kind.unwrap_or(""), bud) {
            Ok(h) => h,
            Err(e) => { rd.log.push(format!("  machine stage failed: {e}")); vec![] }
        };
        runs.push(("machine".into(), 0.05, base, bud.nodes - base, hs));
    }
    for k in 0..shares.len() {
        cov!("search.search_all.blk3");
        if bud.out() {
            cov!("search.search_all.blk4");
            cov!("search.search_all.brk1"); break;
        }
        let (shape, share) = shares[k];
        let remaining = fsum(shares[k..].iter().map(|s| s.1));
        let mut sub = bud.sub(if remaining > 0.0 { share / remaining } else { 1.0 });
        let base = bud.nodes;
        sub.base = base;
        let r: R<Vec<Hyp>> = match shape {
            "func" => {
                cov!("search.search_all.blk5");
                let out_t = if kind == Some("steps") { Ty::LInt } else { kind_ty(kind.unwrap()).unwrap() };
                search_func(rd, &ins, nobs, &targets, out_t, &mut sub, noise_on).map(|f| { last_near = f.near; f.hyps })
            }
            "vis" => search_vis(rd, w, &ins, nobs, &targets, &mut sub).map(|(h, d)| { if d.is_some() { dec = d; } h }),
            _ => search_hid(rd, w, &ins, nobs, &targets, &mut sub),
        };
        let hs = match r {
            Ok(h) => h,
            Err(e) => { rd.log.push(format!("  {shape}: failed ({e}); dropped")); vec![] }
        };
        bud.nodes = base + sub.nodes;
        runs.push((shape.into(), share, base, sub.nodes, hs));
    }
    for k in 0..runs.len() {
        cov!("search.search_all.blk6");
        let sk = runs[k].1;
        let bn = runs[k].2;
        let others: Vec<(f64, i64)> = runs.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, r)| (r.1, r.3)).collect();
        for h in runs[k].4.iter_mut() {
            cov!("search.search_all.blk7");
            let ln = 0.max(h.node - bn);
            let mut gn = ln as f64;
            for &(sj, unj) in &others {
                cov!("search.search_all.blk8");
                let x = ln as f64 * sj / if m2 { sk.max(1e-9) } else { sk };
                gn += if (unj as f64) < x { unj as f64 } else { x };
            }
            h.node = gn as i64;
        }
    }
    let shapes: Vec<&'static str> = shares.iter().map(|s| s.0).collect();
    let run_rec: Vec<(String, i64, i64)> = runs.iter().map(|r| (r.0.clone(), r.2, r.3)).collect();
    for r in runs {
        cov!("search.search_all.blk9");
        hyps.extend(r.4);
    }
    let (hs, p_out) = match score(hyps, w, nobs, &targets) {
        Ok(x) => x,
        Err(e) => panic!("score raised {e} (Python would end the round with an exception)"),
    };
    RoundOut { hyps: hs, p_out, ins, nobs, shapes, kind, last_near, runs: run_rec, dec }
}

pub fn sym_name_of(s: &str) -> super::lang::Sym { sym(s) }
