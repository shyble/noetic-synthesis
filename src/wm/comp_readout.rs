//! Readouts of the composition and decomposition tasks on the held-out worlds (plan B,
//! "Composition and decomposition"). Diagnostics only. Each world's program (`worlds::Case`) is
//! executed step by step on its shown inputs (`exec::run`), so its root's head and children's values
//! are known.
//!
//! - **(a) Composition:** P_comp from the root's head and the E of its children's pairs on a set's
//!   shown inputs X is trained against E′(the node's pairs on X), so it is ranked against a pool of
//!   E′(pairs on the same X): the other worlds' programs and `pool` training classes of the same
//!   input type (each executed on X, with the library its build used), deduplicated by their values
//!   on X, those that give the world's own values removed (`matched`, on the first usable set).
//!   Beside it, the same prediction with the head and no children (`matched_head_only`), and the
//!   earlier reading against task 1's pool (each world's E′(first set's hidden pairs) and the
//!   training classes'; inputs differ from X, so it is no composition target) with task 1's own rank
//!   on the same sets.
//! - **(b) Decomposition:** from E(shown pairs), the root head's rank among the head vocabulary
//!   (operators and library entries; top-1, top-5), and per root child, P_dck's rank of the true
//!   child's E′(pairs) among the world's part pool: the distinct behaviours, on the shown inputs, of
//!   the sub-programs of the training classes (`parts`), the true one put in.
//! - **(c) Whole-program recovery:** a top-down beam over at most `MAX_DEPTH` levels of heads (the
//!   first-order operators and the library and abstraction entries of the newest build's library,
//!   of 1 to `SLOTS` value arguments): at the root the `H_ROOT` best heads from E(shown pairs), at a part the
//!   `H_PART` best from its predicted embedding; each child slot's options are the `K_POOL` nearest
//!   parts of the pool and, while depth is left, assembled parts one level down; every assembled part
//!   is executed on the shown inputs and scored by the cosine of its E′ with the predicted embedding;
//!   the `K_OPT` best are kept. Root candidates (each head with each combination of its slots'
//!   options, by the head's log-probability plus the slots' mean score, and the nearest whole parts)
//!   are checked exactly on the shown pairs in order, at most `budget`; a world is recovered when a
//!   candidate that passes them also gives every hidden pair, counted apart when that candidate is a
//!   whole part of the pool (retrieval) rather than an assembled one.
//!
//! The part pool comes from training data only: the sub-programs (first-order, over h0, library
//! and abstraction calls included) of the training classes whose source is a real world's program
//! (`comp::REAL`: given, library and starter entries, trace, bank), by the number of those classes
//! holding them, then h0 and the ints −20..100. The held-out worlds are in no build (the builder
//! refuses and drops them), so they give no part.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader};

use serde_json::{json, Value as J};

use super::comp::{eval_rows_with, group_files, head_set, is_lib_token, is_real, CompRow, SLOTS};
use super::stream::Tag;
use crate::disc::lang::Ty;
use super::readout::{class_rows, dot, rank, ranks, unit_rows, Loaded};
use std::rc::Rc;
use super::tasks::{sets, task1, Pair, Row1};
use super::train::chunks2;
use super::value::Val;
use super::worlds::Case;
use crate::nn::VarMap;
use crate::disc::interp::{eval, Mode};
use crate::disc::lang::{Arg, Prim};
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::disc::value::Value;

pub const MAX_DEPTH: usize = 3;
pub const H_ROOT: usize = 8;
pub const H_PART: usize = 2;
pub const K_POOL: usize = 4;
pub const K_OPT: usize = 4;
/// Combinations of a part's slot options assembled per head.
pub const COMBOS: usize = 4;

pub fn to_val(v: &Option<Value>) -> Val {
    fn go(v: &Value) -> Val {
        match v {
            Value::Int(i) => Val::Int(*i),
            Value::Bool(b) => Val::Bool(*b),
            Value::Str(s) => Val::Str(s.to_string()),
            Value::List(l) | Value::Tuple(l) => Val::List(l.iter().map(go).collect()),
        }
    }
    v.as_ref().map_or(Val::Fail, go)
}

pub fn to_value(v: &Val) -> Option<Value> {
    match v {
        Val::Int(i) => Some(Value::Int(*i)),
        Val::Bool(b) => Some(Value::Bool(*b)),
        Val::Str(s) => Some(Value::str(s)),
        _ => None,
    }
}

/// A two-layer predictor on the host: relu(x W1 + b1) W2 + b2.
pub struct HostMlp {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    i: usize,
    h: usize,
    o: usize,
}

impl HostMlp {
    pub fn of(m: &VarMap, name: &str) -> HostMlp {
        let g = |n: &str| m.var(&format!("pred.{name}.{n}")).to_vec();
        let s1 = m.var(&format!("pred.{name}.l1")).shape().to_vec();
        let s2 = m.var(&format!("pred.{name}.l2")).shape().to_vec();
        HostMlp { w1: g("l1"), b1: g("l1_b"), w2: g("l2"), b2: g("l2_b"), i: s1[1], h: s1[2], o: s2[2] }
    }
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.i);
        let mut h = self.b1.clone();
        for (k, &xk) in x.iter().enumerate() {
            if xk == 0.0 { continue; }
            let row = &self.w1[k * self.h..(k + 1) * self.h];
            for (a, w) in h.iter_mut().zip(row) { *a += xk * w; }
        }
        let mut o = self.b2.clone();
        for (k, &hk) in h.iter().enumerate() {
            if hk <= 0.0 { continue; }
            let row = &self.w2[k * self.o..(k + 1) * self.o];
            for (a, w) in o.iter_mut().zip(row) { *a += hk * w; }
        }
        o
    }
}

fn unit(v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.into_iter().map(|x| x / n).collect()
}

/// The model's parts on the host: the predictors and the token table.
pub struct Host {
    pub comp: HostMlp,
    pub dh: HostMlp,
    pub dc: Vec<HostMlp>,
    /// The token table, `vocab × d`.
    pub tok: Vec<f32>,
    pub d: usize,
}

impl Host {
    pub fn of(m: &VarMap) -> Host {
        let s = m.var("enc.prog.tok").shape().to_vec();
        Host { comp: HostMlp::of(m, "comp"), dh: HostMlp::of(m, "dh"), dc: (1..=SLOTS).map(|k| HostMlp::of(m, &format!("dc{k}"))).collect(), tok: m.var("enc.prog.tok").to_vec(), d: s[2] }
    }
    pub fn tok(&self, id: u32) -> &[f32] {
        &self.tok[id as usize * self.d..(id as usize + 1) * self.d]
    }
    /// Head logits over the vocabulary from a node embedding (not normalised).
    pub fn logits(&self, e: &[f32]) -> Vec<f32> {
        let q = self.dh.apply(e);
        self.tok.chunks(self.d).map(|t| dot(&q, t)).collect()
    }
    pub fn child(&self, e: &[f32], head: u32, k: usize) -> Vec<f32> {
        let x: Vec<f32> = e.iter().chain(self.tok(head)).copied().collect();
        unit(self.dc[k].apply(&x))
    }
    pub fn compose(&self, head: u32, ch: &[Vec<f32>]) -> Vec<f32> {
        let mut x: Vec<f32> = self.tok(head).to_vec();
        for k in 0..SLOTS {
            match ch.get(k) {
                Some(c) => x.extend_from_slice(c),
                None => x.extend(std::iter::repeat(0.0).take(self.d)),
            }
        }
        unit(self.comp.apply(&x))
    }
}

/// E of each set as the encoder gives it (not normalised): the predictors' input, as in training.
pub fn embed_raw(m: &VarMap, dims: &super::model::Dims, s: &[Vec<Pair>]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chunks(128) {
        let r: Vec<&[Pair]> = c.iter().map(|x| x.as_slice()).collect();
        out.extend(sets(m, dims, &r).untracked().to_vec().chunks(dims.d).map(|x| x.to_vec()));
    }
    out
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// E (or E′) of each set, unit rows.
pub fn embed(m: &VarMap, dims: &super::model::Dims, s: &[Vec<Pair>]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chunks(128) {
        let r: Vec<&[Pair]> = c.iter().map(|x| x.as_slice()).collect();
        out.extend(unit_rows(&sets(m, dims, &r).untracked().to_vec(), dims.d));
    }
    out
}

/// A sub-program of the training classes: its text and how many classes hold it.
#[derive(Clone, Debug)]
pub struct Part {
    pub text: String,
    pub n: usize,
}

fn holes_of(l: &Lit, out: &mut HashSet<String>) -> bool {
    holes_in(l, out, &HashSet::new())
}

/// The holes of `l`; false when the tree holds a lambda or a head that is neither a first-order
/// primitive nor one of `lib_heads` (library and abstraction tokens).
fn holes_in(l: &Lit, out: &mut HashSet<String>, lib_heads: &HashSet<String>) -> bool {
    let Lit::Tuple(v) = l else { return true };
    match v.first().and_then(Lit::as_str) {
        Some("var") => {
            if let Some(Lit::Str(n)) = v.get(1) { out.insert(n.clone()); }
            true
        }
        Some("const") => true,
        Some(h) => (Prim::by_name(h).is_some_and(|p| !p.is_ho()) || lib_heads.contains(h)) && v[1..].iter().all(|c| holes_in(c, out, lib_heads)),
        None => false,
    }
}

/// The library and abstraction entries of `lib` usable as heads: (token, arity) for 1..=`SLOTS`
/// arguments.
pub fn lib_heads(lib: &Library) -> Vec<(String, usize)> {
    lib.entries.iter().filter(|e| is_lib_token(&e.token) && (1..=SLOTS).contains(&e.params.len())).map(|e| (e.token.clone(), e.params.len())).collect()
}

fn subtrees<'a>(l: &'a Lit, out: &mut Vec<&'a Lit>) {
    out.push(l);
    if let Lit::Tuple(v) = l {
        if matches!(v.first().and_then(Lit::as_str), Some("var" | "const" | "lam")) { return; }
        for c in &v[1..] { subtrees(c, out); }
    }
}

/// The parts of the training classes of `l`'s builds over one hole h0 of type `ty` (or none): the
/// first-order sub-programs of at most `max_len` characters (calls of `lib`'s library and
/// abstraction entries included), by the number of classes holding them, counted over the classes
/// of real worlds' programs only (`comp::REAL`); the `n` most held, then h0 and the ints −20..100
/// when not among them.
pub fn parts(l: &Loaded, ty: &str, n: usize, max_len: usize, lib: &Library) -> Vec<Part> {
    let lh: HashSet<String> = lib_heads(lib).into_iter().map(|x| x.0).collect();
    let mut count: HashMap<String, usize> = HashMap::new();
    for m in &l.manifests {
        for f in m.files("classes", "train") {
            let Ok(file) = std::fs::File::open(&f) else { continue };
            for line in BufReader::new(file).lines() {
                let Ok(j) = serde_json::from_str::<J>(&line.unwrap_or_default()) else { continue };
                let (Some(p), Some(sig)) = (j["program"].as_str(), j["sig"].as_array()) else { continue };
                if j["known"].as_bool() == Some(true) || !is_real(j["source"].as_str().unwrap_or("")) { continue; }
                if !j["class"].as_str().is_some_and(|c| l.train_class(c)) { continue; }
                let Ok(lit) = prefix::parse(p) else { continue };
                let mut st = Vec::new();
                subtrees(&lit, &mut st);
                let mut seen = HashSet::new();
                for s in st {
                    let mut hs = HashSet::new();
                    if !holes_in(s, &mut hs, &lh) { continue; }
                    if hs.iter().any(|h| h != "h0") { continue; }
                    if hs.contains("h0") && sig.first().and_then(J::as_str) != Some(ty) { continue; }
                    let Ok(t) = prefix::to_prefix(s) else { continue };
                    if t.len() > max_len || !seen.insert(t.clone()) { continue; }
                    *count.entry(t).or_default() += 1;
                }
            }
        }
    }
    let mut v: Vec<Part> = count.into_iter().map(|(text, n)| Part { text, n }).collect();
    v.sort_by(|a, b| b.n.cmp(&a.n).then(a.text.cmp(&b.text)));
    v.truncate(n);
    let have: HashSet<String> = v.iter().map(|p| p.text.clone()).collect();
    for t in std::iter::once("h0".to_string()).chain((-20..=100).map(|i: i64| i.to_string())) {
        if !have.contains(&t) { v.push(Part { text: t, n: 0 }); }
    }
    v
}

/// A program text run on inputs (one hole each); the values, a failure as `Fail`.
pub fn run_text(lib: &Library, text: &str, xs: &[Value]) -> Option<Vec<Val>> {
    let node = lib.compile(&prefix::parse(text).ok()?);
    Some(xs.iter().map(|x| to_val(&eval(lib, &node, &mut super::exec::hole_env(std::slice::from_ref(x), None), Mode::Interp))).collect())
}

/// The heads the beam assembles, by vocabulary id: first-order operators of 1..=SLOTS value
/// arguments, and `lib`'s library and abstraction entries of 1..=SLOTS arguments that are tokens of
/// the vocabulary.
pub fn beam_heads(l: &Loaded, lib: &Library) -> Vec<(u32, usize)> {
    let lh: HashMap<String, usize> = lib_heads(lib).into_iter().collect();
    l.table.vocab.names().iter().enumerate().filter_map(|(i, n)| {
        if let Some(&a) = lh.get(n) { return Some((i as u32, a)); }
        let p = Prim::by_name(n)?;
        let a = p.args().len();
        (!p.is_ho() && (1..=SLOTS).contains(&a) && p.args().iter().all(|x| matches!(x, Arg::V(_)))).then_some((i as u32, a))
    }).collect()
}

/// The head vocabulary: operators and library and abstraction tokens (`comp::head_set`).
pub fn head_vocab(l: &Loaded) -> Vec<u32> {
    head_set(&l.table.vocab)
}

/// A world's part pool on its shown inputs: the parts with a distinct, not wholly failed behaviour;
/// their texts, values and E′ (unit).
pub struct Pool {
    pub text: Vec<String>,
    pub vals: Vec<Vec<Val>>,
    pub key: Vec<Vec<f32>>,
}

fn pairs_of(xs: &[Vec<Val>], ys: &[Val]) -> Vec<Pair> {
    xs.iter().cloned().zip(ys.iter().cloned()).collect()
}

/// The beam's state for one world.
struct Beam<'a> {
    l: &'a Loaded,
    h: &'a Host,
    lib: &'a Library,
    heads: &'a [(u32, usize)],
    pool: &'a Pool,
    xs: &'a [Value],
    xin: &'a [Vec<Val>],
    executed: usize,
    adj: &'a HeadAdj,
    /// The norm of the world's E: a predicted (unit) embedding is scaled before it is read by the
    /// head and child predictors, whose inputs in training are unnormalised E rows: to the mean
    /// norm of training nodes at its depth and type (`norms`), else to this.
    scale: f32,
    norms: &'a NodeNorms,
}

#[derive(Clone, Debug)]
struct Opt {
    text: String,
    score: f32,
}

impl Beam<'_> {
    fn name(&self, id: u32) -> &str {
        self.l.table.vocab.name(id)
    }
    /// The best heads for an embedding: (id, arity, log-probability over the beam heads), on the
    /// adjusted logits (`HeadAdj`); with `ty`, heads of another output type left out.
    fn top_heads(&self, e: &[f32], n: usize) -> Vec<(u32, usize, f32)> {
        self.top_heads_ty(e, n, None)
    }
    fn top_heads_ty(&self, e: &[f32], n: usize, ty: Option<Ty>) -> Vec<(u32, usize, f32)> {
        let lg = self.adj.apply(&self.h.logits(e), ty);
        let hs: Vec<(u32, usize)> = self.heads.iter().copied().filter(|&(i, _)| lg[i as usize].is_finite()).collect();
        let mx = hs.iter().map(|&(i, _)| lg[i as usize]).fold(f32::MIN, f32::max);
        let z: f32 = hs.iter().map(|&(i, _)| (lg[i as usize] - mx).exp()).sum::<f32>().ln() + mx;
        let mut v: Vec<(u32, usize, f32)> = hs.iter().map(|&(i, a)| (i, a, lg[i as usize] - z)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v.truncate(n);
        v
    }
    fn nearest(&self, q: &[f32], k: usize) -> Vec<Opt> {
        let mut s: Vec<(f32, usize)> = self.pool.key.iter().enumerate().map(|(j, x)| (dot(q, x), j)).collect();
        s.sort_by(|a, b| b.0.total_cmp(&a.0));
        s.into_iter().take(k).map(|(sc, j)| Opt { text: self.pool.text[j].clone(), score: sc }).collect()
    }
    fn assemble(&self, head: u32, ch: &[&Opt]) -> String {
        format!("({} {})", self.name(head), ch.iter().map(|o| o.text.as_str()).collect::<Vec<_>>().join(" "))
    }
    /// Combinations of slot options by their mean score, the best `n`.
    fn combos<'o>(opts: &'o [Vec<Opt>], n: usize) -> Vec<(f32, Vec<&'o Opt>)> {
        let mut out: Vec<(f32, Vec<&Opt>)> = vec![(0.0, Vec::new())];
        for o in opts {
            let mut next = Vec::new();
            for (s, v) in &out {
                for x in o.iter().take(n) {
                    let mut w = v.clone();
                    w.push(x);
                    next.push((s + x.score, w));
                }
            }
            next.sort_by(|a, b| b.0.total_cmp(&a.0));
            next.truncate(n * 4);
            out = next;
        }
        let k = opts.len().max(1) as f32;
        let mut out: Vec<(f32, Vec<&Opt>)> = out.into_iter().map(|(s, v)| (s / k, v)).collect();
        out.truncate(n);
        out
    }
    /// The options of a part with predicted embedding `q` at depth `depth` (its head would be at
    /// depth + 1).
    fn options(&mut self, q: &[f32], depth: usize, ty: Option<Ty>) -> Vec<Opt> {
        let mut out = self.nearest(q, K_POOL);
        if depth < MAX_DEPTH {
            let mut built: Vec<String> = Vec::new();
            let sc = self.norms.get(depth, ty).unwrap_or(self.scale);
            let qs: Vec<f32> = q.iter().map(|x| x * sc).collect();
            for (hd, a, _) in self.top_heads_ty(&qs, H_PART, ty) {
                let hn = self.name(hd).to_string();
                let slots: Vec<Vec<Opt>> = (0..a).map(|k| {
                    let c = self.h.child(&qs, hd, k);
                    self.options(&c, depth + 1, arg_ty(self.lib, &hn, k))
                }).collect();
                for (_, ch) in Self::combos(&slots, COMBOS) {
                    built.push(self.assemble(hd, &ch));
                }
            }
            built.sort();
            built.dedup();
            let mut keep: Vec<(String, Vec<Pair>)> = Vec::new();
            for t in built {
                self.executed += 1;
                let Some(v) = run_text(self.lib, &t, self.xs) else { continue };
                if v.iter().all(|x| *x == Val::Fail) { continue; }
                keep.push((t, pairs_of(self.xin, &v)));
            }
            let keys = embed(&self.l.target, &self.l.header.dims, &keep.iter().map(|x| x.1.clone()).collect::<Vec<_>>());
            out.extend(keep.into_iter().zip(keys).map(|((t, _), k)| Opt { text: t, score: dot(q, &k) }));
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut seen = HashSet::new();
        out.retain(|o| seen.insert(o.text.clone()));
        out.truncate(K_OPT);
        out
    }
}

/// A value's type (a list by its first element; None for an empty list or a failure).
pub fn val_ty(v: &Val) -> Option<Ty> {
    match v {
        Val::Int(_) => Some(Ty::Int),
        Val::Bool(_) => Some(Ty::Bool),
        Val::Str(_) => Some(Ty::Str),
        Val::List(l) => match l.first() { Some(Val::Int(_)) => Some(Ty::LInt), Some(Val::Str(_)) => Some(Ty::LStr), _ => None },
        _ => None,
    }
}

/// The output type of a set of values: the first typed one's.
pub fn out_ty<'a>(vs: impl IntoIterator<Item = &'a Val>) -> Option<Ty> {
    vs.into_iter().find_map(val_ty)
}

/// Read-time head adjustment: the head vocabulary's logits less `tau` times the log of each head's
/// training frequency (add-one smoothed over the head vocabulary), and, given the shown outputs'
/// type, heads of another output type masked (an operator's type is its own, a library entry's
/// its declared return type; a head of unknown type is kept). Heads outside the head vocabulary
/// are masked.
pub struct HeadAdj {
    pub tau: f32,
    /// ln frequency per vocabulary id (0 outside the head vocabulary).
    pub logf: Vec<f32>,
    pub in_set: Vec<bool>,
    pub ret: Vec<Option<Ty>>,
}

impl HeadAdj {
    pub fn new(vocab: &[String], hv: &[u32], counts: &HashMap<u32, f64>, lib: &Library, tau: f32) -> HeadAdj {
        let n: f64 = hv.iter().map(|h| counts.get(h).copied().unwrap_or(0.0)).sum::<f64>() + hv.len() as f64;
        let mut logf = vec![0.0f32; vocab.len()];
        let mut in_set = vec![false; vocab.len()];
        for &h in hv {
            logf[h as usize] = ((counts.get(&h).copied().unwrap_or(0.0) + 1.0) / n).ln() as f32;
            in_set[h as usize] = true;
        }
        let lr: HashMap<&str, Option<Ty>> = lib.entries.iter().map(|e| (e.token.as_str(), e.ret)).collect();
        let ret = vocab.iter().map(|nm| Prim::by_name(nm).map(|p| p.ret()).or_else(|| lr.get(nm.as_str()).copied().flatten())).collect();
        HeadAdj { tau, logf, in_set, ret }
    }
    pub fn with_tau(&self, tau: f32) -> HeadAdj {
        HeadAdj { tau, logf: self.logf.clone(), in_set: self.in_set.clone(), ret: self.ret.clone() }
    }
    /// The adjusted logits over the vocabulary (−∞ where masked).
    pub fn apply(&self, lg: &[f32], ty: Option<Ty>) -> Vec<f32> {
        lg.iter().enumerate().map(|(i, &x)| {
            if !self.in_set[i] { return f32::NEG_INFINITY; }
            if let (Some(t), Some(r)) = (ty, self.ret[i]) { if t != r { return f32::NEG_INFINITY; } }
            x - self.tau * self.logf[i]
        }).collect()
    }
}

/// The heads of the composition rows a run trained on: the checkpoint's counts, or, for a
/// checkpoint that kept none, an estimate from up to `n` training groups per build and kind,
/// drawn as the trainer draws (its real share; the estimate is labelled).
pub fn train_head_counts(l: &Loaded, groups: Option<&std::path::Path>, n: usize) -> (HashMap<u32, f64>, J) {
    let ix: HashMap<&str, u32> = l.table.vocab.names().iter().enumerate().map(|(i, x)| (x.as_str(), i as u32)).collect();
    if let Some(hc) = &l.header.head_counts {
        let m: HashMap<u32, f64> = hc.iter().filter_map(|(k, v)| ix.get(k.as_str()).map(|&i| (i, *v as f64))).collect();
        return (m, json!({"from": "checkpoint", "rows": hc.values().sum::<u64>()}));
    }
    let Some(dir) = groups else { return (HashMap::new(), json!({"from": "none (uniform)"})) };
    let cc = l.header.config.comp.unwrap_or_default();
    let kinds: Vec<(Option<bool>, f64)> = match cc.real_share { Some(p) => vec![(Some(true), p), (Some(false), 1.0 - p)], None => vec![(None, 1.0)] };
    let mut out: HashMap<u32, f64> = HashMap::new();
    let mut drawn = 0usize;
    for (real, share) in kinds {
        let mut rows: Vec<CompRow> = Vec::new();
        for (i, m) in l.manifests.iter().enumerate() {
            let files = group_files(dir, &m.root, "train");
            if files.is_empty() { continue; }
            rows.extend(eval_rows_with(&l.table, &files, Tag { build: i as u16, heldout: false }, n, 20261029 + i as u64, real, cc.drop_trivial));
        }
        drawn += rows.len();
        for r in &rows {
            *out.entry(r.head).or_default() += share / rows.len().max(1) as f64;
        }
    }
    // in rows: the shares times the rows drawn
    for v in out.values_mut() { *v *= drawn as f64; }
    (out, json!({"from": "estimated from training groups (the run kept no head counts)", "rows_sampled": drawn, "real_share": cc.real_share}))
}

/// Reading a2's head adjustment τ: fixed at 0 in advance (SE-1, both reviewers, 31 October). The
/// earlier selection path never found a validation class at read time, so it always returned 0; it
/// is removed, and every reader writes this value into its output. A τ other than 0 comes back only
/// as a new reviewed change through the validation-membership function.
pub const A2_TAU: f32 = 0.0;

/// The record of the group files a reader used (`groups::identity` over the checkpoint's builds;
/// null without them).
pub fn groups_record(l: &Loaded, groups: Option<&std::path::Path>) -> J {
    groups.map_or(J::Null, |g| json!({"dir": g.display().to_string(), "builds": super::groups::identity(g, &l.manifests.iter().map(|m| m.root.clone()).collect::<Vec<_>>())}))
}

/// The record of τ every reader writes beside its a2 figures.
pub fn tau_record() -> J {
    json!({"tau": A2_TAU, "why": "fixed at 0 in advance (SE-1); no selection path"})
}

/// The mean norm of E (as the encoder gives it) over training nodes, by depth below the root (0
/// the root) and output type: the scale a predicted embedding is given before the head and child
/// predictors read it at that depth.
#[derive(Default)]
pub struct NodeNorms {
    pub by: HashMap<(usize, Option<Ty>), (f64, usize)>,
}

impl NodeNorms {
    /// From up to `n` training groups of each build (every node reached on at least two inputs, its
    /// pairs on up to 8 of them).
    pub fn of(l: &Loaded, groups: Option<&std::path::Path>, n: usize) -> NodeNorms {
        let mut out = NodeNorms::default();
        let Some(dir) = groups else { return out };
        let mut sets_: Vec<(usize, Option<Ty>, Vec<Pair>)> = Vec::new();
        for (i, m) in l.manifests.iter().enumerate() {
            let files = group_files(dir, &m.root, "train");
            if files.is_empty() { continue; }
            let tag = Tag { build: i as u16, heldout: false };
            let (gs, _) = super::stream::sample(&files, n, 20261031 + i as u64, |ln, _| super::comp::parse_group(&l.table, ln, tag));
            for g in gs {
                let Some(r) = g.nodes.iter().position(|x| x.root) else { continue };
                let mut depth = vec![usize::MAX; g.nodes.len()];
                depth[r] = 0;
                let mut stack = vec![r];
                while let Some(x) = stack.pop() {
                    for &c in &g.nodes[x].children { depth[c as usize] = depth[x] + 1; stack.push(c as usize); }
                }
                for (j, nd) in g.nodes.iter().enumerate() {
                    if depth[j] == usize::MAX { continue; }
                    let ps: Vec<Pair> = (0..g.inputs.len()).filter_map(|x| nd.vals[x].clone().map(|v| (g.inputs[x].clone(), v))).take(8).collect();
                    if ps.len() < 2 { continue; }
                    let ty = out_ty(ps.iter().map(|p| &p.1));
                    sets_.push((depth[j].min(4), ty, ps));
                }
            }
        }
        let es = embed_raw(&l.vars, &l.header.dims, &sets_.iter().map(|x| x.2.clone()).collect::<Vec<_>>());
        for ((dp, ty, _), e) in sets_.iter().zip(&es) {
            let nn = norm(e) as f64;
            for k in [(*dp, *ty), (*dp, None)] {
                let x = out.by.entry(k).or_insert((0.0, 0));
                x.0 += nn;
                x.1 += 1;
            }
        }
        out
    }
    /// The mean norm at (depth, type), else at the depth.
    pub fn get(&self, depth: usize, ty: Option<Ty>) -> Option<f32> {
        let d = depth.min(4);
        self.by.get(&(d, ty)).or_else(|| self.by.get(&(d, None))).filter(|x| x.1 > 0).map(|x| (x.0 / x.1 as f64) as f32)
    }
    pub fn json(&self) -> J {
        let mut v: Vec<(String, f64, usize)> = self.by.iter().map(|((d, t), (s, n))| (format!("depth {d} {}", t.map_or("any".to_string(), |t| t.name().to_string())), s / *n as f64, *n)).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        json!(v.into_iter().map(|(k, m, n)| (k, json!({"mean_norm": m, "nodes": n}))).collect::<serde_json::Map<_, _>>())
    }
}

/// The type of argument `k` of head `name` (an operator's, or a library entry's parameter).
pub fn arg_ty(lib: &Library, name: &str, k: usize) -> Option<Ty> {
    if let Some(p) = Prim::by_name(name) {
        return match p.args().get(k) { Some(Arg::V(t)) => Some(*t), _ => None };
    }
    lib.entries.iter().find(|e| e.token == name).and_then(|e| e.params.get(k).copied())
}

/// The library each build executed its classes with (`part_libs[i]` for manifest i): the starter and
/// the snapshot its manifest names, read from the dataset store the build lives in (a part under
/// `STORE/parts`). None for a build outside a store or whose sources the store lacks.
pub fn part_libs(l: &Loaded) -> Vec<Option<Rc<Library>>> {
    let mut cache: HashMap<(String, String), Option<Rc<Library>>> = HashMap::new();
    l.manifests.iter().map(|m| {
        let j: J = serde_json::from_str(&std::fs::read_to_string(m.root.join("manifest.json")).ok()?).ok()?;
        let st_sha = j["inputs"]["starter"]["sha256"].as_str()?.to_string();
        let sn_sha = j["inputs"]["snapshot"]["sha256"].as_str().unwrap_or("").to_string();
        cache.entry((st_sha.clone(), sn_sha.clone())).or_insert_with(|| {
            let parts = m.root.parent()?;
            if parts.file_name()? != "parts" { return None; }
            let st = super::store::Store::open(parts.parent()?).ok()?;
            let starter = st.raw_path(&st.find_raw(&st_sha)?);
            let snap = if sn_sha.is_empty() { None } else { Some(st.raw_path(&st.find_raw(&sn_sha)?)) };
            Library::load(starter.to_str()?, snap.as_ref().and_then(|p| p.to_str())).ok().map(Rc::new)
        }).clone()
    }).collect()
}

/// A training class's program: its text, source and the build it came from.
#[derive(Clone, Debug)]
pub struct TrainProg {
    pub text: String,
    pub source: String,
    pub build: usize,
}

/// Up to `n` training classes over one hole of type `ty`, drawn by `seed` from every build's class
/// rows (a class once, in its first build).
pub fn train_programs(l: &Loaded, ty: &str, n: usize, seed: u64) -> Vec<TrainProg> {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    let mut seen = HashSet::new();
    let mut all = Vec::new();
    for (i, m) in l.manifests.iter().enumerate() {
        for f in m.files("classes", "train") {
            let Ok(file) = std::fs::File::open(&f) else { continue };
            for line in BufReader::new(file).lines() {
                let Ok(j) = serde_json::from_str::<J>(&line.unwrap_or_default()) else { continue };
                if j["known"].as_bool() == Some(true) { continue; }
                let (Some(c), Some(p), Some(sig)) = (j["class"].as_str(), j["program"].as_str(), j["sig"].as_array()) else { continue };
                if sig.len() != 1 || sig[0].as_str() != Some(ty) || !seen.insert(c.to_string()) || !l.train_class(c) { continue; }
                all.push(TrainProg { text: p.to_string(), source: j["source"].as_str().unwrap_or("").to_string(), build: i });
            }
        }
    }
    all.shuffle(&mut rand_chacha::ChaCha8Rng::seed_from_u64(seed));
    all.truncate(n);
    all
}

/// The composition pool of one world on its shown inputs `xs` (`xin` as hole lists): every other
/// world's program and every training program run on `xs`, deduplicated by values, those wholly
/// failed or equal to `truth` left out; their E′ (unit) after the truth's E′ at index 0, and counts.
#[allow(clippy::too_many_arguments)]
fn matched_pool(l: &Loaded, libs: &[Option<Rc<Library>>], empty: &Library, worlds: &[(usize, &Lit)], me: usize, train: &[(TrainProg, Option<Lit>)], xs: &[Value], xin: &[Vec<Val>], truth: &[Val]) -> (Vec<Vec<f32>>, J) {
    let key = |v: &[Val]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>();
    let mut seen: HashSet<Vec<String>> = HashSet::new();
    seen.insert(key(truth));
    let (mut vals, mut n) = (Vec::new(), BTreeMap::<&str, usize>::new());
    let mut push = |v: Vec<Val>, n: &mut BTreeMap<&str, usize>, what: &'static str| {
        if v.iter().all(|x| *x == Val::Fail) { *n.entry("failed").or_default() += 1; return; }
        if key(&v) == key(truth) { *n.entry("same_as_truth").or_default() += 1; return; }
        if !seen.insert(key(&v)) { *n.entry("duplicate").or_default() += 1; return; }
        *n.entry(what).or_default() += 1;
        vals.push(v);
    };
    let run = |lib: &Library, lit: &Lit| -> Vec<Val> {
        let node = lib.compile(lit);
        xs.iter().map(|x| to_val(&eval(lib, &node, &mut super::exec::hole_env(std::slice::from_ref(x), None), Mode::Interp))).collect()
    };
    for &(wi, lit) in worlds {
        if wi == me { continue; }
        push(run(empty, lit), &mut n, "worlds");
    }
    for (tp, lit) in train {
        let Some(lit) = lit else { continue };
        let Some(lib) = libs.get(tp.build).cloned().flatten() else { *n.entry("no_library").or_default() += 1; continue };
        push(run(&lib, lit), &mut n, "training_classes");
    }
    let mut sets_: Vec<Vec<Pair>> = vec![pairs_of(xin, truth)];
    sets_.extend(vals.iter().map(|v| pairs_of(xin, v)));
    let keys = embed(&l.target, &l.header.dims, &sets_);
    (keys, json!(n))
}

#[derive(Default)]
struct Acc {
    comp: Vec<usize>,
    matched: Vec<usize>,
    matched_head_only: Vec<usize>,
    matched_pool: Vec<usize>,
    t1: Vec<usize>,
    head: Vec<usize>,
    /// The root head's rank among the operators of the head vocabulary only (an operator root).
    head_ops: Vec<usize>,
    /// The nearest-child baseline: the matched pool ranked by cosine to a root child's own E′ (the
    /// best of the children).
    matched_nearest_child: Vec<usize>,
    /// One level down (a root child that is an inner node): its head's rank over the head
    /// vocabulary read from its true E, from the root's predicted child embedding scaled to the
    /// root's norm, and scaled to the training mean at its depth and type; and its first child's
    /// rank among the part pool from the same three inputs.
    d2_head: [Vec<usize>; 3],
    d2_child: [Vec<usize>; 3],
    /// The root head's rank among the library and abstraction tokens only (a library-token root).
    head_lib: Vec<usize>,
    /// The same three ranks before the adjustment (raw logits, no type mask).
    head_raw: Vec<usize>,
    head_ops_raw: Vec<usize>,
    head_lib_raw: Vec<usize>,
    /// The head vocabulary's predicted top-1 is a library or abstraction token (adjusted).
    top1_lib: usize,
    /// Worlds whose part pool held a part with the world's whole behaviour on the shown inputs
    /// (excluded from the pool), and those whose excluded part also gives the hidden pairs.
    parts_excluded_worlds: usize,
    parts_excluded_also_hidden: usize,
    child: Vec<usize>,
    child_pool: Vec<usize>,
    worlds: usize,
    recovered: usize,
    found_at: Vec<usize>,
    candidates: Vec<usize>,
    passed_shown_only: usize,
    /// Recovered by a whole part of the pool rather than an assembled candidate.
    by_part: usize,
}

/// The three readouts on `cases` (those with a program), with `pool` training classes in the
/// task-1 pool, `n_parts` parts per input type, at most `budget` root candidates per world.
pub fn comp_readout(l: &Loaded, cases: &[Case], pool: usize, n_parts: usize, budget: usize) -> J {
    comp_readout_with(l, cases, pool, n_parts, budget, None)
}

/// As `comp_readout`; with the run's group files (`groups`), the head is read with logit adjustment
/// (`HeadAdj`: the training head frequencies, τ fixed at `A2_TAU`).
pub fn comp_readout_with(l: &Loaded, cases: &[Case], pool: usize, n_parts: usize, budget: usize, groups: Option<&std::path::Path>) -> J {
    let (d, tg, vars) = (&l.header.dims, &l.target, &l.vars);
    let host = Host::of(vars);
    // the newest build's library executes the parts and the candidates (its entries are heads)
    let libs = part_libs(l);
    let lib_rc: Rc<Library> = libs.iter().rev().flatten().next().cloned().unwrap_or_else(|| Rc::new(Library::empty()));
    let lib: &Library = &lib_rc;
    let lib_heads_n = lib_heads(lib).len();
    let heads = beam_heads(l, lib);
    let hv = head_vocab(l);
    let n_ops = hv.iter().filter(|&&i| Prim::by_name(l.table.vocab.name(i)).is_some()).count();
    let n_libtok = hv.iter().filter(|&&i| is_lib_token(l.table.vocab.name(i))).count();
    let (counts, counts_from) = train_head_counts(l, groups, 400);
    let base = HeadAdj::new(l.table.vocab.names(), &hv, &counts, lib, 0.0);
    let (tau, tau_j) = (A2_TAU, tau_record());
    let adj = base.with_tau(tau);
    let norms = NodeNorms::of(l, groups, 300);
    let group_files = groups_record(l, groups);
    let rule_keys = |c: &Case| -> Vec<String> { let mut v = vec![format!("kind:{}", c.kind), "all".to_string()]; v.extend(super::worlds::rule_group(c)); v.extend(c.tags.iter().cloned()); v };
    let mut pool_parts: BTreeMap<String, Vec<Part>> = BTreeMap::new();
    // the matched composition pool: the worlds' programs and training programs per input type
    let world_lits: Vec<Option<Lit>> = cases.iter().map(|c| c.program.as_deref().and_then(|p| prefix::parse(p).ok())).collect();
    let ty_of = |c: &Case| match c.sets[0].0.first().and_then(|p| p.0.first()) { Some(Val::Str(_)) => "str", _ => "int" };
    let mut train_by_ty: BTreeMap<&str, Vec<(TrainProg, Option<Lit>)>> = BTreeMap::new();
    for ty in ["int", "str"] {
        train_by_ty.insert(ty, train_programs(l, ty, pool, 20261029).into_iter().map(|t| { let lit = prefix::parse(&t.text).ok(); (t, lit) }).collect());
    }
    let mut matched_counts: BTreeMap<String, usize> = BTreeMap::new();
    // the task-1 keys: each world's first set, then the training classes
    let train = class_rows(l, "train", pool);
    let first: Vec<Row1> = cases.iter().map(|c| Row1 { class: 0, shown: c.sets[0].0.clone(), hidden: c.sets[0].1.clone() }).collect();
    let all1: Vec<&Row1> = first.iter().chain(train.iter()).collect();
    let mut k1 = Vec::new();
    for c in chunks2(&all1, 64) {
        k1.extend(task1(vars, tg, d, c).tgt_z.to_vec());
    }
    let keys1 = unit_rows(&k1, d.d);
    let n_keys = keys1.len();
    let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
    let mut examples: Vec<J> = Vec::new();
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
    let (mut executed, mut checked) = (0usize, 0usize);
    for (wi, c) in cases.iter().enumerate() {
        let Some(prog) = &c.program else { *skipped.entry("no program".into()).or_default() += 1; continue };
        let Ok(lit) = prefix::parse(prog) else { *skipped.entry("program does not parse".into()).or_default() += 1; continue };
        let Ok(tok) = l.table.vocab.tokens(prog) else { *skipped.entry("program has no tokens".into()).or_default() += 1; continue };
        let node = lib.compile(&lit);
        let root_head = tok.ids[tok.pos[""] as usize];
        let n_ch = (1..=SLOTS + 1).take_while(|k| tok.pos.contains_key(&k.to_string())).count();
        if n_ch == 0 || n_ch > SLOTS { *skipped.entry("root has no children or more than three".into()).or_default() += 1; continue; }
        let ty = match c.sets[0].0[0].0.first() { Some(Val::Str(_)) => "str", _ => "int" };
        let parts_ty = pool_parts.entry(ty.into()).or_insert_with(|| parts(l, ty, n_parts, 80, lib)).clone();
        let keys = rule_keys(c);
        for k in &keys { acc.entry(k.clone()).or_default().worlds += 1; }
        // (a) composition and task 1, every set
        let mut set_rows: Vec<(Vec<Pair>, Vec<Vec<Pair>>)> = Vec::new();
        for (sh, _) in &c.sets {
            let xs: Vec<Value> = sh.iter().filter_map(|p| to_value(&p.0[0])).collect();
            let mut ch: Vec<Vec<Pair>> = vec![Vec::new(); n_ch];
            for (x, p) in xs.iter().zip(sh) {
                let ex = super::exec::run(lib, &node, None, std::slice::from_ref(x));
                for (k, chv) in ch.iter_mut().enumerate() {
                    if let Some(v) = ex.steps.vals.get(&vec![(k + 1) as u8]) {
                        chv.push((p.0.clone(), to_val(&v[0])));
                    }
                }
            }
            if ch.iter().any(|x| x.is_empty()) { continue; }
            set_rows.push((sh.clone(), ch));
        }
        if set_rows.is_empty() { *skipped.entry("a root child never reached".into()).or_default() += 1; continue; }
        // the predictors take E as the encoder gives it (training feeds them unnormalised rows)
        let shown_e = embed_raw(vars, d, &set_rows.iter().map(|x| x.0.clone()).collect::<Vec<_>>());
        let rows1: Vec<Row1> = set_rows.iter().map(|(sh, _)| Row1 { class: 0, shown: sh.clone(), hidden: c.sets[0].1.clone() }).collect();
        let p1: Vec<Vec<f32>> = {
            let r: Vec<&Row1> = rows1.iter().collect();
            let mut v = Vec::new();
            for ch in chunks2(&r, 64) {
                if ch.len() < 2 {
                    // one set: pair it with itself for the batch statistics, keep the first
                    let o = task1(vars, tg, d, &[ch[0], ch[0]]);
                    v.extend(unit_rows(&o.pred_z.to_vec(), d.d).into_iter().take(1));
                } else {
                    v.extend(unit_rows(&task1(vars, tg, d, ch).pred_z.to_vec(), d.d));
                }
            }
            v
        };
        let mut q_first: Option<Vec<f32>> = None;
        for (si, (_, ch)) in set_rows.iter().enumerate() {
            let ce = embed_raw(vars, d, ch);
            let q = host.compose(root_head, &ce);
            if si == 0 { q_first = Some(q.clone()); }
            let rc = rank(&q, &keys1, wi);
            let r1 = rank(&p1[si], &keys1, wi);
            for k in &keys {
                let a = acc.get_mut(k).unwrap();
                a.comp.push(rc);
                a.t1.push(r1);
            }
        }
        // (b) decomposition, on the first usable set; the part pool on its shown inputs
        let (sh, ch) = &set_rows[0];
        let xin: Vec<Vec<Val>> = sh.iter().map(|p| p.0.clone()).collect();
        let xs: Vec<Value> = xin.iter().filter_map(|x| to_value(&x[0])).collect();
        let mut seen: HashMap<Vec<String>, usize> = HashMap::new();
        let (mut ptext, mut pvals) = (Vec::new(), Vec::new());
        let truth_sh: Vec<Val> = sh.iter().map(|p| p.1.clone()).collect();
        let hidden0 = &c.sets[0].1;
        let hx0: Vec<Value> = hidden0.iter().filter_map(|p| to_value(&p.0[0])).collect();
        let (mut excluded, mut excluded_hidden) = (0usize, 0usize);
        for p in &parts_ty {
            let Some(v) = run_text(lib, &p.text, &xs) else { continue };
            if v.iter().all(|x| *x == Val::Fail) { continue; }
            // a part with the world's whole behaviour on the shown inputs is left out (counted)
            if v == truth_sh {
                excluded += 1;
                if run_text(lib, &p.text, &hx0).is_some_and(|w| w.iter().zip(hidden0).all(|(a, q)| *a == q.1)) { excluded_hidden += 1; }
                continue;
            }
            let sig: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
            if seen.contains_key(&sig) { continue; }
            seen.insert(sig, ptext.len());
            ptext.push(p.text.clone());
            pvals.push(v);
        }
        let pkey = embed(tg, d, &pvals.iter().map(|v| pairs_of(&xin, v)).collect::<Vec<_>>());
        let pool_w = Pool { text: ptext, vals: pvals, key: pkey };
        for k in &keys {
            let a = acc.get_mut(k).unwrap();
            a.parts_excluded_worlds += usize::from(excluded > 0);
            a.parts_excluded_also_hidden += usize::from(excluded_hidden > 0);
        }
        // (a') composition against E′ on the same shown inputs
        {
            let tyw = ty_of(c);
            let ws: Vec<(usize, &Lit)> = cases.iter().enumerate().filter(|(j, cj)| ty_of(cj) == tyw && world_lits[*j].is_some()).map(|(j, _)| (j, world_lits[j].as_ref().unwrap())).collect();
            let truth: Vec<Val> = sh.iter().map(|p| p.1.clone()).collect();
            let (mkeys, counts) = matched_pool(l, &libs, &Library::empty(), &ws, wi, &train_by_ty[tyw], &xs, &xin, &truth);
            for (k, v) in counts.as_object().unwrap() { *matched_counts.entry(k.clone()).or_default() += v.as_u64().unwrap_or(0) as usize; }
            let q = q_first.clone().unwrap();
            let q0 = host.compose(root_head, &[]);
            let (r, r0) = (rank(&q, &mkeys, 0), rank(&q0, &mkeys, 0));
            let rc = embed(tg, d, ch).iter().map(|ck| rank(ck, &mkeys, 0)).min().unwrap_or(mkeys.len());
            for k in &keys {
                let a = acc.get_mut(k).unwrap();
                a.matched.push(r);
                a.matched_nearest_child.push(rc);
                a.matched_head_only.push(r0);
                a.matched_pool.push(mkeys.len());
            }
        }
        let e = &shown_e[0];
        let raw = host.logits(e);
        let ty_sh = out_ty(sh.iter().map(|p| &p.1));
        let lg = adj.apply(&raw, ty_sh);
        let is_op = |i: u32| Prim::by_name(l.table.vocab.name(i)).is_some();
        let is_lt = |i: u32| is_lib_token(l.table.vocab.name(i));
        // the rank among the heads of `within`, ties against the truth (a masked truth ranks last)
        let rank_in = |lg: &[f32], within: &dyn Fn(u32) -> bool| 1 + hv.iter().filter(|&&i| within(i) && i != root_head && (lg[i as usize] >= lg[root_head as usize] || !lg[root_head as usize].is_finite())).count();
        let hr = rank_in(&lg, &|_| true);
        let hr_op = is_op(root_head).then(|| rank_in(&lg, &is_op));
        let hr_lib = is_lt(root_head).then(|| rank_in(&lg, &is_lt));
        let hr_raw = rank_in(&raw, &|_| true);
        let hr_op_raw = is_op(root_head).then(|| rank_in(&raw, &is_op));
        let hr_lib_raw = is_lt(root_head).then(|| rank_in(&raw, &is_lt));
        let top1 = *hv.iter().max_by(|a, b| lg[**a as usize].total_cmp(&lg[**b as usize])).unwrap();
        for k in &keys {
            let a = acc.get_mut(k).unwrap();
            if let Some(r) = hr_op { a.head_ops.push(r); }
            if let Some(r) = hr_lib { a.head_lib.push(r); }
            if let Some(r) = hr_op_raw { a.head_ops_raw.push(r); }
            if let Some(r) = hr_lib_raw { a.head_lib_raw.push(r); }
            a.head_raw.push(hr_raw);
            a.top1_lib += usize::from(is_lt(top1));
        }
        for k in &keys { acc.get_mut(k).unwrap().head.push(hr); }
        for (k, chp) in ch.iter().enumerate() {
            let truth_sig: Vec<String> = chp.iter().map(|p| format!("{:?}", p.1)).collect();
            let q = host.child(e, root_head, k);
            let tkey = embed(tg, d, std::slice::from_ref(chp)).remove(0);
            let others: Vec<Vec<f32>> = pool_w.vals.iter().zip(&pool_w.key).filter(|(v, _)| v.len() != chp.len() || v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>() != truth_sig).map(|(_, k)| k.clone()).collect();
            let mut all = vec![tkey];
            all.extend(others);
            let r = rank(&q, &all, 0);
            for kk in &keys {
                let a = acc.get_mut(kk).unwrap();
                a.child.push(r);
                a.child_pool.push(all.len());
            }
        }
        // one level down: each root child that is an inner node with a head in the head vocabulary
        // and a first child reached on the first set's inputs
        for k in 0..n_ch {
            let cp = (k + 1).to_string();
            let Some(&pos) = tok.pos.get(&cp) else { continue };
            let ch_head = tok.ids[pos as usize];
            if !adj.in_set[ch_head as usize] || !tok.pos.contains_key(&format!("{cp}.1")) { continue; }
            let (mut cpairs, mut gpairs) = (Vec::new(), Vec::new());
            for (x, p) in xs.iter().zip(sh) {
                let ex = super::exec::run(lib, &node, None, std::slice::from_ref(x));
                if let Some(v) = ex.steps.vals.get(&vec![(k + 1) as u8]) { cpairs.push((p.0.clone(), to_val(&v[0]))); }
                if let Some(v) = ex.steps.vals.get(&vec![(k + 1) as u8, 1u8]) { gpairs.push((p.0.clone(), to_val(&v[0]))); }
            }
            if cpairs.len() < 2 || gpairs.is_empty() { continue; }
            let cty = out_ty(cpairs.iter().map(|p| &p.1));
            let true_e = embed_raw(vars, d, std::slice::from_ref(&cpairs)).remove(0);
            let q = host.child(e, root_head, k);
            let s_root: Vec<f32> = q.iter().map(|x| x * norm(e)).collect();
            let s_mean: Vec<f32> = q.iter().map(|x| x * norms.get(1, arg_ty(lib, l.table.vocab.name(root_head), k).or(cty)).unwrap_or(norm(e))).collect();
            let gsig: Vec<String> = gpairs.iter().map(|p| format!("{:?}", p.1)).collect();
            let gkey = embed(tg, d, std::slice::from_ref(&gpairs)).remove(0);
            let mut gall = vec![gkey];
            gall.extend(pool_w.vals.iter().zip(&pool_w.key).filter(|(v, _)| v.len() != gpairs.len() || v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>() != gsig).map(|(_, k)| k.clone()));
            for (m, inp) in [&true_e, &s_root, &s_mean].into_iter().enumerate() {
                let lg = adj.apply(&host.logits(inp), cty);
                let hr = 1 + hv.iter().filter(|&&i| i != ch_head && (lg[i as usize] >= lg[ch_head as usize] || !lg[ch_head as usize].is_finite())).count();
                let gq = host.child(inp, ch_head, 0);
                let gr = rank(&gq, &gall, 0);
                for kk in &keys {
                    let a = acc.get_mut(kk).unwrap();
                    a.d2_head[m].push(hr);
                    a.d2_child[m].push(gr);
                }
            }
        }
        // (c) recovery on the first set
        let mut beam = Beam { l, h: &host, lib, heads: &heads, pool: &pool_w, xs: &xs, xin: &xin, executed: 0, adj: &adj, scale: norm(e), norms: &norms };
        let mut cands: Vec<(f32, String, bool)> = Vec::new();
        for (hd, a, lp) in beam.top_heads_ty(e, H_ROOT, ty_sh) {
            let slots: Vec<Vec<Opt>> = (0..a).map(|k| {
                let q = host.child(e, hd, k);
                beam.options(&q, 1, arg_ty(lib, l.table.vocab.name(hd), k))
            }).collect();
            for (s, chs) in Beam::combos(&slots, budget) {
                cands.push((lp + s, beam.assemble(hd, &chs), false));
            }
        }
        let te = embed(tg, d, std::slice::from_ref(sh)).remove(0);
        for o in beam.nearest(&te, K_OPT * 2) {
            cands.push((o.score, o.text, true));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut seen_t = HashSet::new();
        cands.retain(|x| seen_t.insert(x.1.clone()));
        cands.truncate(budget);
        let hidden = &c.sets[0].1;
        let hx: Vec<Value> = hidden.iter().filter_map(|p| to_value(&p.0[0])).collect();
        let (mut found, mut shown_only) = (None, 0usize);
        for (i, (_, t, part)) in cands.iter().enumerate() {
            checked += 1;
            let Some(v) = run_text(lib, t, &xs) else { continue };
            if v.iter().zip(sh).all(|(a, p)| *a == p.1) {
                let ok = run_text(lib, t, &hx).is_some_and(|w| w.iter().zip(hidden).all(|(a, p)| *a == p.1));
                if ok { found = Some((i + 1, t.clone(), *part)); break; }
                shown_only += 1;
            }
        }
        executed += beam.executed;
        for k in &keys {
            let a = acc.get_mut(k).unwrap();
            a.candidates.push(cands.len());
            a.passed_shown_only += shown_only;
            if let Some((i, _, part)) = &found {
                a.recovered += 1;
                a.by_part += usize::from(*part);
                a.found_at.push(*i);
            }
        }
        if examples.len() < 12 || (found.is_some() && examples.len() < 24) {
            // held-out worlds: programs, heads and candidates by their sha256 only
            let id = super::step_flag::text_id;
            examples.push(json!({"world": c.id, "kind": c.kind, "program_sha256": id(prog), "root_head_sha256": id(l.table.vocab.name(root_head)), "head_rank": hr,
                "top_heads_sha256": beam.top_heads_ty(e, 5, ty_sh).iter().map(|x| id(l.table.vocab.name(x.0))).collect::<Vec<_>>(),
                "recovered": found.as_ref().map(|x| json!({"at": x.0, "program_sha256": id(&x.1), "whole_part": x.2})), "first_candidates_sha256": cands.iter().take(3).map(|x| id(&x.1)).collect::<Vec<_>>()}));
        }
    }
    let groups: BTreeMap<String, J> = acc.into_iter().map(|(k, mut a)| {
        let pool_c = if a.child_pool.is_empty() { 0 } else { a.child_pool.iter().sum::<usize>() / a.child_pool.len() };
        let pool_m = if a.matched_pool.is_empty() { 0 } else { a.matched_pool.iter().sum::<usize>() / a.matched_pool.len() };
        let found_med = { a.found_at.sort_unstable(); a.found_at.get(a.found_at.len() / 2).copied() };
        (k, json!({
            "worlds": a.worlds,
            "composition_matched": ranks(&mut a.matched, pool_m.max(1), 10),
            "composition_matched_head_only": ranks(&mut a.matched_head_only, pool_m.max(1), 10),
            "composition_to_behaviour": ranks(&mut a.comp, n_keys, 10),
            "task1_same_sets": ranks(&mut a.t1, n_keys, 10),
            "decomposition_head": ranks(&mut a.head, hv.len(), 5),
            "decomposition_head_among_operators": ranks(&mut a.head_ops, n_ops, 5),
            "decomposition_head_among_library_tokens": ranks(&mut a.head_lib, n_libtok.max(1), 5),
            "composition_nearest_child_baseline": ranks(&mut a.matched_nearest_child, pool_m.max(1), 10),
            "below_root": {"head_from_true_e": ranks(&mut a.d2_head[0], hv.len(), 5), "head_from_prediction_root_norm": ranks(&mut a.d2_head[1], hv.len(), 5), "head_from_prediction_depth_mean": ranks(&mut a.d2_head[2], hv.len(), 5),
                           "first_child_from_true_e": ranks(&mut a.d2_child[0], pool_c.max(1), 10), "first_child_from_prediction_root_norm": ranks(&mut a.d2_child[1], pool_c.max(1), 10), "first_child_from_prediction_depth_mean": ranks(&mut a.d2_child[2], pool_c.max(1), 10)},
            "decomposition_head_unadjusted": ranks(&mut a.head_raw, hv.len(), 5),
            "decomposition_head_among_operators_unadjusted": ranks(&mut a.head_ops_raw, n_ops, 5),
            "decomposition_head_among_library_tokens_unadjusted": ranks(&mut a.head_lib_raw, n_libtok.max(1), 5),
            "decomposition_head_top1_is_library_token": a.top1_lib,
            "decomposition_child": ranks(&mut a.child, pool_c.max(1), 10),
            "recovery": {"recovered": a.recovered, "by_whole_part": a.by_part, "by_assembly": a.recovered - a.by_part, "share": a.recovered as f64 / a.worlds.max(1) as f64, "median_candidate": found_med,
                         "worlds_with_a_whole_behaviour_part_excluded": a.parts_excluded_worlds, "of_them_also_hidden": a.parts_excluded_also_hidden,
                         "mean_candidates": a.candidates.iter().sum::<usize>() as f64 / a.candidates.len().max(1) as f64, "passed_shown_not_hidden": a.passed_shown_only},
        }))
    }).collect();
    json!({
        "checkpoint": {"step": l.header.step, "rows_seen": l.header.rows_seen, "d": d.d, "params": l.vars.count_per_seed()},
        "worlds": cases.len(), "skipped": skipped,
        "matched_pool": {"training_classes_per_type": train_by_ty.iter().map(|(k, v)| (k.to_string(), v.len())).collect::<BTreeMap<_, _>>(),
                         "training_sources": train_by_ty.iter().map(|(k, v)| { let mut m: BTreeMap<String, usize> = BTreeMap::new(); for (t, _) in v { *m.entry(t.source.clone()).or_default() += 1; } (k.to_string(), m) }).collect::<BTreeMap<_, _>>(),
                         "builds_with_library": libs.iter().filter(|x| x.is_some()).count(), "builds": libs.len(), "entries_summed_over_worlds": matched_counts},
        "pool": {"behaviour": n_keys, "training_classes": train.len(), "head_vocab": hv.len(), "beam_heads": heads.len(), "beam_library_heads": heads.iter().filter(|(i, _)| is_lib_token(l.table.vocab.name(*i))).count(), "library_entries_usable": lib_heads_n,
                 "parts_from": "training classes of real worlds' programs (given, library, trace, bank)",
                 "parts": pool_parts.iter().map(|(k, v)| (k.clone(), v.len())).collect::<BTreeMap<_, _>>()},
        "beam": {"max_depth": MAX_DEPTH, "h_root": H_ROOT, "h_part": H_PART, "k_pool": K_POOL, "k_opt": K_OPT, "combos": COMBOS, "budget": budget,
                 "parts_executed_for_scoring": executed, "root_candidates_checked": checked},
        "e_norms": norms.json(), "group_files": group_files, "head_adjustment": {"tau": tau, "choice": tau_j, "counts": counts_from, "type_mask": "heads of another output type than the shown outputs' masked (root)", "library_tokens_in_head_vocab": n_libtok, "operators_in_head_vocab": n_ops},
        "groups": groups,
        "examples": examples,
    })
}

/// The recovery beam of (c) as a proposal arm: its fixed parts (built once per readout, with each
/// part's template, constants abstracted) and, per world, its candidates from the shown pairs alone.
pub struct AsmCtx {
    pub host: Host,
    pub heads: Vec<(u32, usize)>,
    pub adj: HeadAdj,
    pub norms: NodeNorms,
    pub parts: BTreeMap<String, Vec<Part>>,
    pub templates: BTreeMap<String, Vec<String>>,
    pub tau: J,
    /// The group files' identity (`groups::identity`; null without `--groups`).
    pub groups: J,
}

/// The run's group files for the assembly beam (the head adjustment's estimate and the depth
/// norms): required wherever a readout runs the beam from the command line. Without them the depth
/// norms are empty and the beam's scale would fall back to the world's E norm (policy: refused,
/// not defaulted). `what` names the arms that need them.
pub fn require_groups<'a>(groups: Option<&'a std::path::Path>, what: &str) -> Result<&'a std::path::Path, String> {
    let g = groups.ok_or_else(|| format!("{what} need --groups (the encoder run's group files: the beam's depth norms and head counts); without them the beam's scale falls back to the world's E norm"))?;
    if !g.is_dir() { return Err(format!("--groups {}: not a directory", g.display())); }
    Ok(g)
}

/// The depth norms' check after the context is built from group files: every build of the
/// checkpoint has training group files, and the norms are not empty (a groups folder of another
/// run, or one with a build missing, is refused rather than read as no norms). A data version's
/// parts after the checkpoint's builds (moves, composed and expert-iteration rows) are not builds
/// of the checkpoint and need no group files.
pub fn check_norms(l: &Loaded, groups: &std::path::Path, norms: &NodeNorms) -> Result<(), String> {
    for m in l.manifests.iter().take(l.header.builds.len()) {
        if super::comp::group_files(groups, &m.root, "train").is_empty() {
            return Err(format!("--groups {}: no training group files for build {}", groups.display(), m.root.display()));
        }
    }
    if norms.by.is_empty() { return Err(format!("--groups {}: the depth norms are empty", groups.display())); }
    Ok(())
}

/// A readout's `--arms` against the arms it knows: an unknown name is refused (policy: a misspelt
/// arm would otherwise read as no arm).
pub fn check_arms(arms: &[String], known: &[&str]) -> Result<(), String> {
    let bad: Vec<&str> = arms.iter().map(String::as_str).filter(|a| !known.contains(a)).collect();
    if bad.is_empty() { Ok(()) } else { Err(format!("--arms: unknown arm(s) {bad:?}; known: {known:?}")) }
}

/// The beam's fixed parts on checkpoint `l` (with the run's group files for the head adjustment
/// and the depth norms, as `comp_readout_with`), `n_parts` parts per input type.
/// The head adjustment's τ is `A2_TAU`, recorded in `AsmCtx::tau`.
pub fn asm_ctx(l: &Loaded, lib: &Library, groups: Option<&std::path::Path>, n_parts: usize) -> AsmCtx {
    let host = Host::of(&l.vars);
    let heads = beam_heads(l, lib);
    let hv = head_vocab(l);
    let (counts, _) = train_head_counts(l, groups, 400);
    let base = HeadAdj::new(l.table.vocab.names(), &hv, &counts, lib, 0.0);
    let adj = base.with_tau(A2_TAU);
    let norms = NodeNorms::of(l, groups, 300);
    let parts: BTreeMap<String, Vec<Part>> = ["int", "str"].iter().map(|ty| (ty.to_string(), parts(l, ty, n_parts, 80, lib))).collect();
    // the parts' canonical templates (library calls expanded, constants abstracted, commutative
    // arguments sorted: derive::Canon, as the split moves compare templates), for reading a2's leave-out
    let canon = super::derive::Canon::new(lib);
    let templates = parts.iter().map(|(ty, v)| (ty.clone(), v.iter().map(|p| canon_text(&canon, &p.text)).collect())).collect();
    AsmCtx { host, heads, adj, norms, parts, templates, tau: tau_record(), groups: groups_record(l, groups) }
}

/// A world's template leave-out target in the form the assembly context stores its parts'
/// templates (`canon_text`; policy: a plain template cannot be passed where this is asked).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaveTarget(String);

impl LeaveTarget {
    /// The canonical template of `program` (as `AsmCtx::templates` holds them).
    pub fn of(c: &super::derive::Canon, program: &str) -> LeaveTarget { LeaveTarget(canon_text(c, program)) }
    pub fn as_str(&self) -> &str { &self.0 }
}

/// A program text's canonical template (`derive::Canon::text`); its plain template when it does not
/// canonicalise.
pub fn canon_text(c: &super::derive::Canon, t: &str) -> String {
    prefix::parse(t).ok().and_then(|l| c.text(&l)).unwrap_or_else(|| template_text(t))
}

/// A program text's template text (constants abstracted by type; the text itself when it does not
/// parse).
pub fn template_text(t: &str) -> String {
    prefix::parse(t).ok().and_then(|l| prefix::to_prefix(&super::dec_readout::template(&l)).ok()).unwrap_or_else(|| t.to_string())
}

/// Parts left out of the beam's pool for one world. `behaviour` (reading a1): the
/// parts whose values on the shown inputs are the shown outputs, and the nearest whole-part
/// candidates. `template` (reading a2, with a1): also the parts whose template is this one (the
/// world's own program's, constants abstracted). Neither (reading b): the arm as in §14.41.
#[derive(Clone, Debug, Default)]
pub struct LeaveOut {
    pub behaviour: bool,
    pub template: Option<String>,
}

/// One world's beam: the candidates in order, each with whether it is a whole part of the pool; the
/// executions spent before checking (the parts run on the shown inputs to build the world's pool,
/// and the assembled parts run for scoring); the world's pool after the leave-out (texts, values on
/// the shown inputs); the parts left out (by behaviour, by template).
pub struct AsmOut {
    pub cands: Vec<(String, bool)>,
    pub pre: usize,
    pub pool_text: Vec<String>,
    pub pool_vals: Vec<Vec<Val>>,
    pub left_out: (usize, usize),
}

/// The beam's candidates for one world from its shown pairs (input type `ty`), at most `k`, in
/// order (see `AsmOut`), with the parts `lo` names left out of the pool.
pub fn asm_candidates(l: &Loaded, ctx: &AsmCtx, lib: &Library, shown: &[Pair], ty: &str, k: usize, lo: &LeaveOut) -> AsmOut {
    let xin: Vec<Vec<Val>> = shown.iter().map(|p| p.0.clone()).collect();
    let xs: Vec<Value> = xin.iter().filter_map(|x| x.first().and_then(to_value)).collect();
    let mut seen: HashSet<Vec<String>> = HashSet::new();
    let (mut ptext, mut pvals) = (Vec::new(), Vec::new());
    let mut left_out = (0, 0);
    let parts_ty = &ctx.parts[ty];
    for (i, p) in parts_ty.iter().enumerate() {
        let Some(v) = run_text(lib, &p.text, &xs) else { continue };
        if v.iter().all(|x| *x == Val::Fail) { continue; }
        if lo.behaviour && v.len() == shown.len() && v.iter().zip(shown).all(|(a, q)| *a == q.1) {
            left_out.0 += 1;
            continue;
        }
        if lo.template.as_ref().is_some_and(|t| *t == ctx.templates[ty][i]) {
            left_out.1 += 1;
            continue;
        }
        if !seen.insert(v.iter().map(|x| format!("{x:?}")).collect()) { continue; }
        ptext.push(p.text.clone());
        pvals.push(v);
    }
    let (cands, executed, pool_w) = beam_on_pool(l, ctx, lib, shown, k, !lo.behaviour, ptext, pvals);
    let pre = parts_ty.len() + executed;
    AsmOut { cands, pre, pool_text: pool_w.text, pool_vals: pool_w.vals, left_out }
}

/// The beam on a given pool (texts and values on the shown inputs): its candidates, at most `k`,
/// with whether each is a whole part (only with `whole`), and the assembled parts it ran for scoring.
pub fn beam_on_pool(l: &Loaded, ctx: &AsmCtx, lib: &Library, shown: &[Pair], k: usize, whole: bool, ptext: Vec<String>, pvals: Vec<Vec<Val>>) -> (Vec<(String, bool)>, usize, Pool) {
    let (d, tg) = (&l.header.dims, &l.target);
    let xin: Vec<Vec<Val>> = shown.iter().map(|p| p.0.clone()).collect();
    let xs: Vec<Value> = xin.iter().filter_map(|x| x.first().and_then(to_value)).collect();
    let pkey = embed(tg, d, &pvals.iter().map(|v| pairs_of(&xin, v)).collect::<Vec<_>>());
    let pool_w = Pool { text: ptext, vals: pvals, key: pkey };
    let e = embed_raw(&l.vars, d, &[shown.to_vec()]).remove(0);
    let ty_sh = out_ty(shown.iter().map(|p| &p.1));
    let mut beam = Beam { l, h: &ctx.host, lib, heads: &ctx.heads, pool: &pool_w, xs: &xs, xin: &xin, executed: 0, adj: &ctx.adj, scale: norm(&e), norms: &ctx.norms };
    let mut cands: Vec<(f32, String, bool)> = Vec::new();
    for (hd, a, lp) in beam.top_heads_ty(&e, H_ROOT, ty_sh) {
        let slots: Vec<Vec<Opt>> = (0..a).map(|j| {
            let q = ctx.host.child(&e, hd, j);
            beam.options(&q, 1, arg_ty(lib, l.table.vocab.name(hd), j))
        }).collect();
        for (sc, chs) in Beam::combos(&slots, k) {
            cands.push((lp + sc, beam.assemble(hd, &chs), false));
        }
    }
    if whole {
        let te = embed(tg, d, &[shown.to_vec()]).remove(0);
        for o in beam.nearest(&te, K_OPT * 2) {
            cands.push((o.score, o.text, true));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen_t = HashSet::new();
    cands.retain(|x| seen_t.insert(x.1.clone()));
    cands.truncate(k);
    let executed = beam.executed;
    (cands.into_iter().map(|x| (x.1, x.2)).collect(), executed, pool_w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::model::{init_vars, predict, Dims};
    use crate::wm::tokens::Vocab;
    use crate::tensor::Tensor;

    /// OPEN 17: the composition readout's examples carry no held-out program text (the
    /// world's program, the recovered program, the first candidates, the root head): their sha256.
    #[test]
    fn comp_readout_examples_carry_no_rule_text_open17() {
        crate::wm::step_readout::tests::with_fixture(|fx| {
            let j = comp_readout(fx.l, fx.cases, 50, 50, 20);
            let ex = j["examples"].as_array().unwrap();
            assert!(!ex.is_empty(), "the fixture gives examples: {}", j["skipped"]);
            let text = serde_json::to_string(&j).unwrap();
            for c in fx.cases {
                let p = c.program.as_deref().unwrap();
                assert!(!text.contains(p), "{p} written");
            }
            for e in ex {
                assert_eq!(e["program_sha256"].as_str().map(str::len), Some(64));
                assert!(e.get("program").is_none() && e.get("first_candidates").is_none() && e.get("root_head").is_none() && e.get("top_heads").is_none());
                assert!(e["first_candidates_sha256"].as_array().unwrap().iter().all(|h| h.as_str().map(str::len) == Some(64)));
            }
            assert!(j["group_files"].is_null());
        })
    }

    /// OPEN 33, 34: the shared readout checks: an unknown arm and an absent groups folder are
    /// refused.
    #[test]
    fn arms_and_groups_checks_open33_open34() {
        assert!(check_arms(&["asm".to_string(), "asn".to_string()], &["asm"]).unwrap_err().contains("asn"));
        assert!(check_arms(&["asm".to_string()], &["asm"]).is_ok());
        assert!(require_groups(None, "x").is_err());
        assert!(require_groups(Some(std::path::Path::new("/nonexistent/groups")), "x").is_err());
        assert!(require_groups(Some(&std::env::temp_dir()), "x").is_ok());
    }

    /// The host's head logits on `embed_raw` equal the trainer's (`comp::head_logits` on E as the
    /// encoder gives it); on unit rows they differ, since E is not normalised.
    #[test]
    fn host_head_logits_match_training() {
        let v = Vocab::build(&["(add h0 1)", "(mul h0 h0)"]);
        let dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 24, max_t: 16, vocab: v.len() };
        let m = init_vars(&dims, 6);
        let set: Vec<Pair> = (0..5).map(|i| (vec![Val::Int(i)], Val::Int(i * i))).collect();
        let raw = embed_raw(&m, &dims, std::slice::from_ref(&set)).remove(0);
        let e = sets(&m, &dims, &[set.as_slice()]);
        let want = crate::wm::comp::head_logits(&m, &dims, &crate::wm::comp::tok_table(&m), &e, None).to_vec();
        let host = Host::of(&m);
        let got = host.logits(&raw);
        for (a, b) in want.iter().zip(&got) { assert!((a - b).abs() < 1e-3, "{a} {b}"); }
        let unit = embed(&m, &dims, std::slice::from_ref(&set)).remove(0);
        assert!((norm(&raw) - 1.0).abs() > 1e-3 && host.logits(&unit).iter().zip(&want).any(|(a, b)| (a - b).abs() > 1e-3));
    }

    /// Logit adjustment: less tau times the log frequency (add-one smoothed), heads outside the head
    /// vocabulary and of another output type masked; types of values.
    #[test]
    fn head_adjustment() {
        let names: Vec<String> = ["add", "cat", "t_s0001", "var:h0"].iter().map(|s| s.to_string()).collect();
        let hv = [0u32, 1, 2];
        let counts: HashMap<u32, f64> = [(0u32, 97.0), (1, 0.0), (2, 0.0)].into_iter().collect();
        let a = HeadAdj::new(&names, &hv, &counts, &Library::empty(), 1.0);
        let x = a.apply(&[1.0, 1.0, 1.0, 5.0], None);
        assert!((x[0] - (1.0 - (98.0f32 / 100.0).ln())).abs() < 1e-5 && (x[1] - (1.0 - (1.0f32 / 100.0).ln())).abs() < 1e-5);
        assert!(x[3].is_infinite() && x[1] > x[0]);
        let y = a.apply(&[1.0, 1.0, 1.0, 5.0], Some(Ty::Int));
        assert!(y[1].is_infinite() && y[0].is_finite() && y[2].is_finite(), "cat is a string head; the library token's type is unknown");
        let z = a.with_tau(0.0).apply(&[1.0, 2.0, 3.0, 5.0], None);
        assert_eq!(&z[..3], &[1.0, 2.0, 3.0]);
        assert_eq!(out_ty([Val::Fail, Val::List(vec![Val::Str("a".into())])].iter()), Some(Ty::LStr));
    }

    /// The host predictors match the engine's, and the part walk keeps first-order sub-programs
    /// over h0 only.
    #[test]
    fn host_mlp_matches_and_parts_walk() {
        let v = Vocab::build(&["(add h0 1)"]);
        let dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 24, max_t: 16, vocab: v.len() };
        let m = init_vars(&dims, 4);
        let x: Vec<f32> = (0..4 * 16).map(|i| ((i * 37 % 11) as f32 - 5.0) / 7.0).collect();
        let a = predict(&m, &dims, "comp", &Tensor::from_data(x.clone(), vec![1, 1, 64])).to_vec();
        let b = HostMlp::of(&m, "comp").apply(&x);
        for (p, q) in a.iter().zip(&b) { assert!((p - q).abs() < 1e-4, "{p} {q}"); }
        let lit = prefix::parse("(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))").unwrap();
        let mut st = Vec::new();
        subtrees(&lit, &mut st);
        let ok: Vec<String> = st.iter().filter(|s| { let mut h = HashSet::new(); holes_of(s, &mut h) && h.iter().all(|x| x == "h0") }).map(|s| prefix::to_prefix(s).unwrap()).collect();
        assert_eq!(ok, ["(mul h0 3)", "h0", "3"]);
        // a library or abstraction call is a part when its token is a library head
        let lit = prefix::parse("(cat (t_a0229 h0) (lastc h0))").unwrap();
        let lh: HashSet<String> = ["t_a0229".to_string()].into_iter().collect();
        let (mut h1, mut h2) = (HashSet::new(), HashSet::new());
        assert!(!holes_of(&lit, &mut h1) && holes_in(&lit, &mut h2, &lh) && h2.len() == 1);
        let lib = Library::empty();
        assert_eq!(run_text(&lib, "(add (mul h0 3) 1)", &[Value::Int(2), Value::Int(-1)]).unwrap(), vec![Val::Int(7), Val::Int(-2)]);
        assert_eq!(run_text(&lib, "(div h0 0)", &[Value::Int(2)]).unwrap(), vec![Val::Fail]);
    }
}
