//! The frozen enumerator `poc_dm_search.py` (phase 3): the prior and its cost table, budgets and
//! their views, and the bank (bottom-up enumeration by cost level with observational equivalence,
//! type-directed construction, lambda banks over fixed domains). Orders follow spec §11.

use std::collections::HashMap;
use std::rc::Rc;

use super::interp::{apply_ho, apply_prim, call_entry_memo, env_give, env_take, eval, MemoScope, Mode};
use super::lang::{sym, Arg, Head, LamKind, Node, Prim, Ty, PRIMS};
use super::library::Library;
use super::lit::Lit;
use super::pyrt::{self, fsum, PySet};
use super::value::{py_eq, Value};
use super::cov::cov;
use super::guard;
use std::cell::Cell;

pub const VAR_MASS: f64 = 0.25;
pub const CONST_MASS: f64 = 0.15;
pub const UNIT: f64 = 2.0;
pub const MAXITER: i64 = 200;

/// An exception that escapes the bank (Python would end the shape search with it).
pub type Fail = String;
pub type R<T> = Result<T, Fail>;

pub fn ty_idx(t: Ty) -> usize { t as usize }
pub fn lam_ret(k: LamKind) -> Ty { k.ret() }

// ============================================================================================ trees
/// A program tree as the search builds it (shared subtrees; `Lit` only for the hypothesis forms).
#[derive(Debug)]
pub enum Ex {
    Var(Rc<str>),
    Const(Value),
    App(Head, Vec<Rc<Ex>>),
    Lam(Rc<Ex>),
    Lit(Lit),
}

pub fn head_name(lib: &Library, h: Head) -> String {
    match h {
        Head::Prim(p) => p.name().to_string(),
        Head::Tok(t) => lib.entries[t as usize].token.clone(),
    }
}

impl Ex {
    pub fn to_lit(&self, lib: &Library) -> Lit {
        match self {
            Ex::Var(n) => Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.to_string())]),
            Ex::Const(v) => Lit::Tuple(vec![Lit::Str("const".into()), v.to_lit()]),
            Ex::Lam(b) => Lit::Tuple(vec![Lit::Str("lam".into()), b.to_lit(lib)]),
            Ex::App(h, a) => {
                let mut v = vec![Lit::Str(head_name(lib, *h))];
                v.extend(a.iter().map(|x| x.to_lit(lib)));
                Lit::Tuple(v)
            }
            Ex::Lit(l) => l.clone(),
        }
    }
}

// ============================================================================================ productions
#[derive(Clone, Debug)]
pub struct Prod {
    pub head: Head,
    pub name: String,
    pub ret: Ty,
    /// The declared return type's name; an entry may declare a non-value type (the L1 defect:
    /// `steps`), which Python installs and which then raises KeyError where the bank stores it.
    pub ret_name: String,
    pub bad_ret: bool,
    pub args: Vec<Arg>,
}

impl Prod {
    pub fn is_ho(&self) -> bool { self.args.iter().any(|a| matches!(a, Arg::L(_))) }
}

/// What one solve sees: `PRIMS` in insertion order (the 63 primitives, then the installed tokens in
/// install order) and the prior (flat, or the library prior with `mix = 0`).
pub struct Lang<'l> {
    pub lib: &'l Library,
    pub prods: Vec<Prod>,
    pub by_name: HashMap<String, usize>,
    /// Production weights (None: flat prior).
    pub q: Option<Vec<f64>>,
    pub mix: f64,
    pub n_base: usize,
}

impl<'l> Lang<'l> {
    /// The frozen POC language (no tokens, flat prior).
    pub fn poc(lib: &'l Library) -> Lang<'l> { Lang::new(lib, &[]) }

    /// Tokens installed in `order` with their weights (`m2_lang.installed`): the library prior when
    /// any token is installed.
    pub fn new(lib: &'l Library, order: &[(u32, f64)]) -> Lang<'l> {
        let mut prods: Vec<Prod> = PRIMS.iter().map(|(p, n, r, a)| Prod { head: Head::Prim(*p), name: n.to_string(), ret: *r, ret_name: r.name().to_string(), bad_ret: false, args: a.to_vec() }).collect();
        let n_base = prods.len();
        let mut q = vec![1.0; n_base];
        for &(t, w) in order {
            let e = &lib.entries[t as usize];
            prods.push(Prod { head: Head::Tok(t), name: e.token.clone(), ret: e.ret.unwrap_or(Ty::Int), ret_name: e.ret_name.clone(),
                              bad_ret: e.ret.is_none(), args: e.params.iter().map(|t| Arg::V(*t)).collect() });
            q.push(w);
        }
        let by_name = prods.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
        let has_tok = prods.len() > n_base;
        Lang { lib, prods, by_name, q: if has_tok { Some(q) } else { None }, mix: 0.0, n_base }
    }

    pub fn library_bits(&self) -> bool { self.q.is_some() }
}

// ============================================================================================ prior
pub fn cost_of(p: f64) -> i64 { 1.max(pyrt::round_half_even(-(p.max(1e-12)).log2() * UNIT)) }

/// `Prior.table` for one return type: costs per production, the var mass and the const mass.
pub fn prior_table(q: Option<&[f64]>, mix: f64, prims: &[usize], nvars: usize, nconsts: usize) -> (Vec<i64>, f64, f64) {
    let (has_v, has_c) = (nvars > 0, nconsts > 0);
    let pm = 1.0 - (if has_v { VAR_MASS } else { 0.0 }) - (if has_c { CONST_MASS } else { 0.0 });
    let n = prims.len();
    let ws: Vec<f64> = prims.iter().map(|&p| q.map_or(1.0, |q| q[p])).collect();
    let tot = fsum(ws.iter().copied());
    let out = ws.iter().map(|&w| {
        let share = if q.is_none() || tot <= 0.0 { 1.0 / n as f64 } else { (1.0 - mix) * w / tot + mix / n as f64 };
        cost_of(pm * share)
    }).collect();
    (out, if has_v { VAR_MASS / nvars.max(1) as f64 } else { 0.0 }, if has_c { CONST_MASS } else { 0.0 })
}

/// The unrounded costs `-log2(max(pm*share, 1e-12)) * 2` of `prior_table` (for the O6 margin report).
pub fn prior_raw(q: Option<&[f64]>, mix: f64, prims: &[usize], nvars: usize, nconsts: usize) -> Vec<f64> {
    let (has_v, has_c) = (nvars > 0, nconsts > 0);
    let pm = 1.0 - (if has_v { VAR_MASS } else { 0.0 }) - (if has_c { CONST_MASS } else { 0.0 });
    let n = prims.len();
    let ws: Vec<f64> = prims.iter().map(|&p| q.map_or(1.0, |q| q[p])).collect();
    let tot = fsum(ws.iter().copied());
    ws.iter().map(|&w| {
        let share = if q.is_none() || tot <= 0.0 { 1.0 / n as f64 } else { (1.0 - mix) * w / tot + mix / n as f64 };
        -((pm * share).max(1e-12)).log2() * UNIT
    }).collect()
}

/// `const_weights`: ints ∝ 1/(|v|+1), other literals uniform, normalised with the built-in sum.
pub fn const_weights(vals: &[Value]) -> Vec<f64> {
    let ws: Vec<f64> = vals.iter().map(|v| match v {
        Value::Int(i) => 1.0 / ((i.unsigned_abs() as f64) + 1.0),
        _ => 1.0,
    }).collect();
    let z = fsum(ws.iter().copied());
    ws.iter().map(|w| w / z).collect()
}

// ============================================================================================ budgets
/// A node budget (`Budget`, or a `_Shift` view with `base`), with the stops of the `Frac` views that
/// are open on it. CPU limits are not modelled (spec O13).
#[derive(Clone, Debug)]
pub struct Bud {
    pub limit: Option<i64>,
    pub nodes: i64,
    pub base: i64,
    pub stops: Vec<f64>,
}

impl Bud {
    pub fn new(limit: Option<i64>) -> Bud { Bud { limit, nodes: 0, base: 0, stops: vec![] } }
    /// The node count the current view reports (global under a `_Shift`).
    #[inline]
    pub fn g(&self) -> i64 { self.base + self.nodes }
    #[inline]
    pub fn inc(&mut self) { self.nodes += 1; }
    #[inline]
    pub fn out(&self) -> bool {
        if let Some(l) = self.limit {
            if self.nodes >= l {
                return true;
            }
        }
        let g = self.g() as f64;
        self.stops.iter().any(|s| g >= *s)
    }
    /// `Budget.sub(share)` of the underlying budget: a fresh counter.
    pub fn sub(&self, share: f64) -> Bud {
        Bud::new(self.limit.map(|l| 1.max(pyrt::py_int((l - self.nodes) as f64 * share))))
    }
    /// The `n_stop` a `Frac(view, frac)` would get.
    pub fn frac_stop(&self, frac: f64) -> Option<f64> {
        if let Some(&s) = self.stops.last() {
            let g = self.g() as f64;
            return Some(g + (s - g) * frac);
        }
        self.limit.map(|l| self.g() as f64 + (l - self.nodes) as f64 * frac)
    }
}

// ============================================================================================ keys
/// A value as a Python dict key (hash and `==`): ints and bools are one kind.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KV {
    N,
    I(i64),
    S(Rc<str>),
    T(Vec<KV>),
}

pub fn kv(v: &Value) -> R<KV> {
    Ok(match v {
        Value::Int(i) => KV::I(*i),
        Value::Bool(b) => KV::I(*b as i64),
        Value::Str(s) => KV::S(s.clone()),
        Value::Tuple(t) => KV::T(t.iter().map(kv).collect::<R<Vec<_>>>()?),
        Value::List(_) => return Err("TypeError: unhashable type: 'list'".into()),
    })
}

pub fn kv_opt(v: &Option<Value>) -> R<KV> { v.as_ref().map_or(Ok(KV::N), kv) }

/// A pass-through hasher for precomputed u64 keys.
#[derive(Default, Clone, Copy)]
pub struct IdHasher(u64);
impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, b: &[u8]) { for x in b { self.0 = self.0.rotate_left(8) ^ *x as u64; } }
    fn write_u64(&mut self, x: u64) { self.0 = x; }
}
pub type IdHash = std::hash::BuildHasherDefault<IdHasher>;

#[inline]
fn mix(h: u64, x: u64) -> u64 { (h.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95) }

/// A hash of one value consistent with Python `==` (ints and bools alike); Err where Python's
/// `hash` raises (a list, except as the top level of a list bank's entries).
fn val_hash(v: &Value, allow_list: bool) -> R<u64> {
    Ok(match v {
        Value::Int(i) => mix(1, *i as u64),
        Value::Bool(b) => mix(1, *b as u64),
        Value::Str(s) => { let mut h = 2u64; for b in s.bytes() { h = mix(h, b as u64); } mix(h, 0xff) }
        Value::Tuple(t) => { let mut h = 3u64; for x in t.iter() { h = mix(h, val_hash(x, false)?); } mix(h, t.len() as u64) }
        Value::List(l) => {
            if !allow_list { return Err("TypeError: unhashable type: 'list'".into()); }
            let mut h = 3u64; for x in l.iter() { h = mix(h, val_hash(x, false)?); } mix(h, l.len() as u64)
        }
    })
}

fn vec_hash(vec: &[Option<Value>], list_bank: bool) -> R<u64> {
    let mut h = 7u64;
    for v in vec {
        h = mix(h, match v { None => 0x9e37, Some(v) => val_hash(v, list_bank)? });
    }
    Ok(h)
}

/// `list(v)` (a list bank stores list copies; a str becomes its characters).
fn as_list(v: &Value) -> R<Value> {
    Ok(match v {
        Value::List(_) => v.clone(),
        Value::Tuple(t) => Value::List(t.clone()),
        Value::Str(_) => Value::List(v.elems().unwrap()),
        _ => return Err("TypeError: object is not iterable".into()),
    })
}

/// Python `==` on value vectors (tuples with None).
pub fn vec_eq(a: &[Option<Value>], b: &[Option<Value>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| match (x, y) {
        (None, None) => true,
        (Some(x), Some(y)) => py_eq(x, y),
        _ => false,
    })
}

// ============================================================================================ the bank
pub type Vv = Rc<Vec<Option<Value>>>;

#[derive(Debug)]
pub struct Rec {
    pub expr: Rc<Ex>,
    pub bits: f64,
    pub size: usize,
    pub vec: Vv,
}

pub type RecId = usize;

/// The bank's callback for new programs (`on_new`).
pub trait OnNew {
    fn on_new(&mut self, bank: &Bank, t: Ty, rec: RecId, cost: i64, bud: &Bud) -> R<()>;
}

pub struct NoCb;
impl OnNew for NoCb {
    fn on_new(&mut self, _: &Bank, _: Ty, _: RecId, _: i64, _: &Bud) -> R<()> { Ok(()) }
}

struct Leaf {
    cost: i64,
    bits: f64,
    t: Ty,
    expr: Rc<Ex>,
    vec: Vv,
}

enum LamFn {
    /// One-variable lambda with its memo table over the domain, then compiled evaluation on a miss.
    Memo(HashMap<KV, Option<Value>>, Node, LamKind),
    Plain(Node, LamKind),
}

pub struct Bank<'l> {
    pub lang: &'l Lang<'l>,
    pub n: usize,
    pub var_types: Vec<(String, Ty)>,
    pub lam: Vec<(LamKind, Bank<'l>)>,
    pub levels: [HashMap<i64, Vec<RecId>>; 5],
    /// Dedupe table: a hash of the value key (Python `==` classes) to the records with it.
    pub seen: [HashMap<u64, Vec<RecId>, IdHash>; 5],
    pub seen_order: [Vec<RecId>; 5],
    pub recs: Vec<Rec>,
    pub count: usize,
    pub cur: i64,
    pub full: bool,
    pub max_entries: usize,
    pub max_str: usize,
    pub prims: Vec<usize>,
    pub cost: HashMap<usize, i64>,
    pub bits: HashMap<usize, f64>,
    leaf: Vec<Leaf>,
    pub reach: Vec<String>,
    pub dom_values: Option<Vec<Value>>,
    pub dom_index: Option<HashMap<KV, usize>>,
    /// The bound values per domain context of a lambda bank (in the kind's variable order).
    pub dom_ctx: Vec<Vec<Value>>,
    comp_cache: HashMap<RecId, Rc<LamFn>>,
    iter_cache: HashMap<(RecId, RecId, bool), Rc<HashMap<KV, Value>>>,
    /// Values whose runtime type differs from the bank type (spec §11.5: where cross-type
    /// divergences could reach the search).
    pub ill_typed: usize,
    bad_ret_now: bool,
    /// Step 0 trace (src/disc/trace.rs): the number of shown examples when this bank's
    /// values are exported, None otherwise (read only by the exporter).
    pub trace: Option<usize>,
}

fn type_name(t: Ty) -> &'static str { t.name() }

fn val_has_type(v: &Value, t: Ty) -> bool {
    match (t, v) {
        (Ty::Int, Value::Int(_)) | (Ty::Bool, Value::Bool(_)) | (Ty::Str, Value::Str(_)) => true,
        (Ty::LInt, Value::List(l)) => l.iter().all(|x| matches!(x, Value::Int(_))),
        (Ty::LStr, Value::List(l)) => l.iter().all(|x| matches!(x, Value::Str(_))),
        _ => false,
    }
}

/// `type_of` on a value (None for tuples and mixed lists).
pub fn type_of(v: &Value) -> Option<Ty> {
    Some(match v {
        Value::Bool(_) => Ty::Bool,
        Value::Int(_) => Ty::Int,
        Value::Str(_) => Ty::Str,
        Value::List(l) => {
            if l.iter().all(|x| matches!(x, Value::Int(_))) { Ty::LInt } else if l.iter().all(|x| matches!(x, Value::Str(_))) { Ty::LStr } else { return None }
        }
        Value::Tuple(_) => return None,
    })
}

pub struct BankArgs<'a> {
    /// Per variable (in `var_types` order), its value in each context.
    pub ctx_vals: Vec<Vec<Option<Value>>>,
    pub var_types: Vec<(String, Ty)>,
    /// Constants per type, in the dict's order (types as Python inserted them).
    pub consts: Vec<(Ty, Vec<Value>)>,
    pub prims: Option<&'a [usize]>,
    pub max_entries: usize,
    pub max_str: usize,
    pub exclude_ho: bool,
    pub n: usize,
    /// Lambda kinds counted as available without a bank (`lam_banks={k: None ...}` in `code_bits_table`).
    pub lam_present: Vec<LamKind>,
}

impl<'l> Bank<'l> {
    pub fn new(lang: &'l Lang<'l>, a: BankArgs, lam: Vec<(LamKind, Bank<'l>)>) -> Bank<'l> {
        let n = a.n;
        let allowed: Vec<bool> = {
            let mut v = vec![a.prims.is_none(); lang.prods.len()];
            if let Some(ps) = a.prims { for &p in ps { v[p] = true; } }
            if a.exclude_ho { for (i, p) in lang.prods.iter().enumerate() { if p.is_ho() { v[i] = false; } } }
            v
        };
        // reach: {var types} | {const types}, then additions in the fixpoint (spec O12)
        let s1 = pyrt::str_set(a.var_types.iter().map(|(_, t)| type_name(*t)));
        let ctypes: Vec<&str> = a.consts.iter().flat_map(|(_, vs)| vs.iter().filter_map(|v| type_of(v).map(type_name))).collect();
        let s2 = pyrt::str_set(ctypes);
        let mut reach = s1.union(&s2, &pyrt::str_eq);
        let has = |r: &PySet<String>, t: &str| r.items().any(|x| x == t);
        let lam_has = |k: LamKind| lam.iter().any(|(kk, _)| *kk == k);
        let mut usable: Vec<usize> = Vec::new();
        let mut in_usable = vec![false; lang.prods.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for (i, p) in lang.prods.iter().enumerate() {
                if !allowed[i] || in_usable[i] {
                    continue;
                }
                let ok = p.args.iter().all(|x| match x { Arg::L(k) => lam_has(*k) || a.lam_present.contains(k), Arg::V(t) => has(&reach, t.name()) });
                if ok {
                    usable.push(i);
                    in_usable[i] = true;
                    if !has(&reach, &p.ret_name) {
                        reach.add(p.ret_name.clone(), pyrt::str_hash(&p.ret_name), &pyrt::str_eq);
                        changed = true;
                    }
                }
            }
        }
        let reach: Vec<String> = reach.items().cloned().collect();
        let mut cost = HashMap::new();
        let mut bits = HashMap::new();
        let mut leaf = Vec::new();
        for tn in &reach {
            let ps: Vec<usize> = usable.iter().copied().filter(|&p| lang.prods[p].ret_name == *tn).collect();
            let tt = Ty::parse(tn);
            let vs: Vec<usize> = a.var_types.iter().enumerate().filter(|(_, (_, vt))| Some(*vt) == tt).map(|(i, _)| i).collect();
            let cs: &[Value] = a.consts.iter().find(|(ct, _)| Some(*ct) == tt).map_or(&[], |(_, v)| v.as_slice());
            let t = tt.unwrap_or(Ty::Int);
            let (tab, vmass, cmass) = prior_table(lang.q.as_deref(), lang.mix, &ps, vs.len(), cs.len());
            let (ftab, fvmass, fcmass) = prior_table(None, 0.2, &ps, vs.len(), cs.len());
            for (j, &p) in ps.iter().enumerate() {
                cost.insert(p, tab[j]);
                bits.insert(p, if lang.library_bits() { tab[j] as f64 / UNIT } else { ftab[j] as f64 / UNIT });
            }
            for &vi in &vs {
                let vec: Vv = Rc::new(a.ctx_vals[vi].clone());
                leaf.push(Leaf { cost: cost_of(vmass), bits: -fvmass.log2(), t, expr: Rc::new(Ex::Var(Rc::from(a.var_types[vi].0.as_str()))), vec });
            }
            for (c, w) in cs.iter().zip(const_weights(cs)) {
                leaf.push(Leaf { cost: cost_of(cmass * w), bits: -(fcmass * w).log2(), t, expr: Rc::new(Ex::Const(c.clone())), vec: Rc::new(vec![Some(c.clone()); n]) });
            }
        }
        leaf.sort_by_key(|l| l.cost);
        Bank {
            lang, n, var_types: a.var_types, lam,
            levels: Default::default(), seen: Default::default(), seen_order: Default::default(), recs: Vec::new(),
            count: 0, cur: 0, full: false, max_entries: a.max_entries, max_str: a.max_str,
            prims: usable, cost, bits, leaf, reach, dom_values: None, dom_index: None, dom_ctx: vec![],
            comp_cache: HashMap::new(), iter_cache: HashMap::new(), ill_typed: 0, bad_ret_now: false, trace: None,
        }
    }

    /// `{repr(leaf expr): leaf bits}` (later leaves overwrite, as the dict does).
    pub fn leaf_bits(&self, lib: &Library) -> HashMap<String, f64> {
        self.leaf.iter().map(|l| (l.expr.to_lit(lib).py_repr(), l.bits)).collect()
    }

    pub fn lam_bank(&self, k: LamKind) -> Option<&Bank<'l>> { self.lam.iter().find(|(kk, _)| *kk == k).map(|(_, b)| b) }

    /// `seen[t].values()` in insertion order.
    pub fn seen_recs(&self, t: Ty) -> &[RecId] { &self.seen_order[ty_idx(t)] }

    /// Sorted by bits (stable), truncated.
    pub fn by_bits(&self, t: Ty, k: usize) -> Vec<RecId> {
        let mut v: Vec<RecId> = self.seen_order[ty_idx(t)].clone();
        v.sort_by(|a, b| crate::order::fcmp(self.recs[*a].bits, self.recs[*b].bits));
        v.truncate(k);
        v
    }

    // ----------------------------------------------------------------- adding
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, t: Ty, mk: &dyn Fn() -> Rc<Ex>, vec: Vec<Option<Value>>, size: usize, bits: f64, cost: i64, bud: &Bud, cb: &mut dyn OnNew) -> R<()> {
        if vec.iter().all(|v| v.is_none()) {
            cov!("bank.add.all_none");
            return Ok(());
        }
        if self.bad_ret_now {
            cov!("bank.add.bad_return_type");
            return Err("KeyError: a return type outside the value types".into());
        }
        let ti = ty_idx(t);
        let list_bank = matches!(t, Ty::LInt | Ty::LStr);
        let vec: Vec<Option<Value>> = if list_bank {
            vec.iter().map(|v| v.as_ref().map(as_list).transpose()).collect::<R<_>>()?
        } else {
            vec
        };
        let h = vec_hash(&vec, list_bank)?;
        if let Some(ids) = self.seen[ti].get(&h) {
            if let Some(&old) = ids.iter().find(|&&o| vec_eq(&self.recs[o].vec, &vec)) {
                if self.trace.is_some() {
                    super::trace::value(t, cost, bits, old, false, &mk().to_lit(self.lang.lib), None);
                }
                if bits < self.recs[old].bits {
                    cov!("bank.add.dedupe_lower_bits");
                    self.recs[old].bits = bits;
                } else {
                    cov!("bank.add.dedupe_keep");
                }
                return Ok(());
            }
        }
        if self.count >= self.max_entries || (t == Ty::Str && self.seen_order[ti].len() >= self.max_str) {
            cov!("bank.add.full");
            self.full = true;
            return Ok(());
        }
        if vec.iter().flatten().any(|v| !val_has_type(v, t)) {
            cov!("bank.add.ill_typed_value");
            self.ill_typed += 1;
        }
        if list_bank { cov!("bank.add.new_list_bank"); } else { cov!("bank.add.new"); }
        let id = self.recs.len();
        self.recs.push(Rec { expr: mk(), bits, size, vec: Rc::new(vec) });
        if let Some(nobs) = self.trace {
            let r = &self.recs[id];
            super::trace::value(t, cost, bits, id, true, &r.expr.to_lit(self.lang.lib), Some(&r.vec[..nobs.min(r.vec.len())]));
        }
        self.seen[ti].entry(h).or_default().push(id);
        self.seen_order[ti].push(id);
        self.levels[ti].entry(cost).or_default().push(id);
        self.count += 1;
        cb.on_new(self, t, id, cost, bud)
    }

    // ----------------------------------------------------------------- growing
    pub fn grow(&mut self, bud: &mut Bud, max_cost: i64, cb: &mut dyn OnNew) -> R<bool> {
        // one memo scope for the growth: entry calls repeated across candidates and contexts are made once
        let _scope = MemoScope::open(self.lang.lib);
        while self.cur < max_cost {
            if bud.out() || self.full {
                cov!("bank.grow.stop_budget_or_full");
                return Ok(false);
            }
            cov!("bank.grow.level");
            let c = self.cur + 1;
            for li in 0..self.lam.len() {
                let kind = self.lam[li].0;
                let need = c - self.lam_offset(kind);
                if need >= 1 && self.lam[li].1.cur < need {
                    cov!("bank.grow.lambda_bank_grow");
                    if !self.lam[li].1.grow_to(need, bud)? {
                        cov!("bank.grow.lambda_bank_stopped");
                        return Ok(false);
                    }
                }
            }
            if !self.level(c, bud, cb)? {
                return Ok(false);
            }
            self.cur = c;
        }
        Ok(true)
    }

    fn lam_offset(&self, kind: LamKind) -> i64 {
        self.prims.iter().filter(|&&p| self.lang.prods[p].args.contains(&Arg::L(kind)))
            .map(|&p| self.cost[&p] + self.lang.prods[p].args.len() as i64 - 1).min().unwrap_or(1_000_000)
    }

    pub fn grow_to(&mut self, c: i64, bud: &mut Bud) -> R<bool> {
        let _scope = MemoScope::open(self.lang.lib);
        while self.cur < c {
            if bud.out() {
                cov!("bank.grow_to.stop_budget");
                return Ok(false);
            }
            if self.full {
                cov!("bank.grow_to.full_skip");
                self.cur += 1;
                continue;
            }
            cov!("bank.grow_to.level");
            if !self.level(self.cur + 1, bud, &mut NoCb)? {
                return Ok(false);
            }
            self.cur += 1;
        }
        Ok(true)
    }

    fn level(&mut self, c: i64, bud: &mut Bud, cb: &mut dyn OnNew) -> R<bool> {
        for li in 0..self.leaf.len() {
            if self.leaf[li].cost == c {
                cov!("bank.level.leaf");
                bud.inc();
                let (t, bits, vec) = (self.leaf[li].t, self.leaf[li].bits, (*self.leaf[li].vec).clone());
                let e = self.leaf[li].expr.clone();
                self.add(t, &|| e.clone(), vec, 1, bits, c, bud, cb)?;
            }
        }
        for pi in 0..self.prims.len() {
            let p = self.prims[pi];
            let pc = self.cost[&p];
            let rem = c - pc;
            let k = self.lang.prods[p].args.len() as i64;
            if rem < k {
                continue;
            }
            if k == 0 {
                cov!("bank.level.nullary_production");
                return Err("ValueError: a production without arguments".into());
            }
            for split in splits(rem, k) {
                if !self.apply(p, &split, c, bud, cb)? {
                    cov!("bank.level.apply_stopped");
                    return Ok(false);
                }
                if self.full {
                    cov!("bank.level.full");
                    return Ok(true);
                }
            }
        }
        Ok(true)
    }

    fn arg_entries(&self, a: Arg, cost: i64) -> Vec<RecId> {
        match a {
            Arg::L(k) => self.lam_bank(k).and_then(|lb| lb.levels[ty_idx(k.ret())].get(&cost)).cloned().unwrap_or_default(),
            Arg::V(t) => self.levels[ty_idx(t)].get(&cost).cloned().unwrap_or_default(),
        }
    }

    fn apply(&mut self, p: usize, split: &[i64], c: i64, bud: &mut Bud, cb: &mut dyn OnNew) -> R<bool> {
        let prod = self.lang.prods[p].clone();
        let lists: Vec<Vec<RecId>> = prod.args.iter().zip(split).map(|(a, r)| self.arg_entries(*a, *r)).collect();
        if lists.iter().any(|l| l.is_empty()) {
            cov!("bank.apply.empty_arg_list");
            return Ok(true);
        }
        if prod.bad_ret { cov!("bank.apply.bad_return_type_production"); }
        self.bad_ret_now = prod.bad_ret;
        let r = self.apply_inner(&prod, p, &lists, split, c, bud, cb);
        self.bad_ret_now = false;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_inner(&mut self, prod: &Prod, p: usize, lists: &[Vec<RecId>], split: &[i64], c: i64, bud: &mut Bud, cb: &mut dyn OnNew) -> R<bool> {
        if prod.is_ho() {
            return self.apply_ho(prod, lists, c, bud, cb);
        }
        let (ret, pbits) = (prod.ret, self.bits[&p]);
        let comm = matches!(prod.head, Head::Prim(Prim::Add | Prim::Mul | Prim::Min2 | Prim::Max2 | Prim::And | Prim::Or | Prim::Xor | Prim::EqI | Prim::EqS)) && split[0] == split[1];
        const CHECK: i64 = 256;
        let lib = self.lang.lib;
        let head = prod.head;
        // `vapply` (a None argument gives None without a call); with the guard on, an application whose
        // Python exception escapes `vapply` ends the shape search (`esc`), as in Python
        let esc = Cell::new(false);
        let gon = guard::on();
        let vp = |pp: Prim, xs: &[Value]| -> Option<Value> {
            super::cov::cov_t!(BANK_PRIM, pp as usize);
            let r = apply_prim(pp, xs);
            if gon && super::interp::guard_fo(pp, xs, guard::Bnd::BankVec, &r) == guard::Out::IllEscape { esc.set(true); }
            r
        };
        if matches!(head, Head::Tok(_)) { cov!("bank.apply.token_vector"); } else { cov!("bank.apply.prim_vector"); }
        let f1 = |a: &Option<Value>| -> Option<Value> {
            let a = a.as_ref()?;
            match head { Head::Prim(pp) => vp(pp, &[a.clone()]), Head::Tok(t) => call_entry_memo(lib, t, [Some(a.clone()), None, None], 1) }
        };
        let f2 = |a: &Option<Value>, b: &Option<Value>| -> Option<Value> {
            let (a, b) = (a.as_ref()?, b.as_ref()?);
            match head { Head::Prim(pp) => vp(pp, &[a.clone(), b.clone()]), Head::Tok(t) => call_entry_memo(lib, t, [Some(a.clone()), Some(b.clone()), None], 2) }
        };
        let f3 = |a: &Option<Value>, b: &Option<Value>, c: &Option<Value>| -> Option<Value> {
            let (a, b, c) = (a.as_ref()?, b.as_ref()?, c.as_ref()?);
            match head { Head::Prim(pp) => vp(pp, &[a.clone(), b.clone(), c.clone()]), Head::Tok(t) => call_entry_memo(lib, t, [Some(a.clone()), Some(b.clone()), Some(c.clone())], 3) }
        };
        const ESC: &str = "AttributeError: an ill-typed application escapes vapply (type guard)";
        match lists.len() {
            1 => {
                for &r0 in &lists[0] {
                    let v0 = self.recs[r0].vec.clone();
                    let vec: Vec<Option<Value>> = v0.iter().map(f1).collect();
                    if esc.get() { cov!("bank.apply.guard_escape"); return Err(ESC.into()); }
                    bud.inc();
                    let (e0, s0, b0) = (self.recs[r0].expr.clone(), self.recs[r0].size, self.recs[r0].bits);
                    self.add(ret, &|| Rc::new(Ex::App(head, vec![e0.clone()])), vec, 1 + s0, pbits + b0, c, bud, cb)?;
                    if bud.g() % CHECK == 0 && bud.out() {
                        return Ok(false);
                    }
                }
            }
            2 => {
                for (i, &r0) in lists[0].iter().enumerate() {
                    let v0 = self.recs[r0].vec.clone();
                    for (j, &r1) in lists[1].iter().enumerate() {
                        if comm && j < i {
                            cov!("bank.apply.commutative_skip");
                            continue;
                        }
                        bud.inc();
                        let v1 = self.recs[r1].vec.clone();
                        let vec: Vec<Option<Value>> = v0.iter().zip(v1.iter()).map(|(a, b)| f2(a, b)).collect();
                        if esc.get() { cov!("bank.apply.guard_escape"); return Err(ESC.into()); }
                        let (e0, e1) = (self.recs[r0].expr.clone(), self.recs[r1].expr.clone());
                        let size = 1 + self.recs[r0].size + self.recs[r1].size;
                        let bits = pbits + self.recs[r0].bits + self.recs[r1].bits;
                        self.add(ret, &|| Rc::new(Ex::App(head, vec![e0.clone(), e1.clone()])), vec, size, bits, c, bud, cb)?;
                        if bud.g() % CHECK == 0 && (bud.out() || self.full) {
                            return Ok(!bud.out());
                        }
                    }
                }
            }
            _ => {
                let ite = matches!(head, Head::Prim(Prim::IteI | Prim::IteS));
                for &r0 in &lists[0] {
                    for &r1 in &lists[1] {
                        for &r2 in &lists[2] {
                            bud.inc();
                            let (v0, v1, v2) = (self.recs[r0].vec.clone(), self.recs[r1].vec.clone(), self.recs[r2].vec.clone());
                            let vec: Vec<Option<Value>> = if ite {
                                if vec_eq(&v1, &v2) {
                                    cov!("bank.apply.ite_equal_branches");
                                    continue;
                                }
                                cov!("bank.apply.ite");
                                if gon { for c in v0.iter().flatten() { guard::ite_app(c, guard::Bnd::BankVec); } }
                                vite(&v0, &v1, &v2)
                            } else {
                                (0..v0.len()).map(|i| f3(&v0[i], &v1[i], &v2[i])).collect()
                            };
                            if esc.get() { cov!("bank.apply.guard_escape"); return Err(ESC.into()); }
                            let (e0, e1, e2) = (self.recs[r0].expr.clone(), self.recs[r1].expr.clone(), self.recs[r2].expr.clone());
                            let size = 1 + self.recs[r0].size + self.recs[r1].size + self.recs[r2].size;
                            let bits = pbits + self.recs[r0].bits + self.recs[r1].bits + self.recs[r2].bits;
                            self.add(ret, &|| Rc::new(Ex::App(head, vec![e0.clone(), e1.clone(), e2.clone()])), vec, size, bits, c, bud, cb)?;
                            if bud.g() % CHECK == 0 && (bud.out() || self.full) {
                                return Ok(!bud.out());
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    // ----------------------------------------------------------------- higher-order
    fn lam_fn(&mut self, kind: LamKind, rid: RecId) -> Rc<LamFn> {
        let key = rid * 4 + kind as usize;
        if let Some(f) = self.comp_cache.get(&key) {
            return f.clone();
        }
        let lib = self.lang.lib;
        let lb = self.lam_bank(kind).unwrap();
        let rec = &lb.recs[rid];
        let body = Node::compile(&rec.expr.to_lit(lib), lib);
        cov!("bank.lam_fn.compile");
        let f = if kind.vars().len() == 1 && lb.dom_index.is_some() {
            cov!("bank.lam_fn.memo");
            let mut tab = HashMap::new();
            for (d, v) in lb.dom_ctx.iter().zip(rec.vec.iter()) {
                tab.insert(kv(&d[0]).unwrap(), v.clone());
            }
            LamFn::Memo(tab, body, kind)
        } else {
            cov!("bank.lam_fn.plain");
            LamFn::Plain(body, kind)
        };
        let f = Rc::new(f);
        self.comp_cache.insert(key, f.clone());
        f
    }

    fn iter_table(&mut self, rf: RecId, rp: RecId, final_: bool) -> Rc<HashMap<KV, Value>> {
        if let Some(t) = self.iter_cache.get(&(rf, rp, final_)) {
            cov!("bank.iter_table.cached");
            return t.clone();
        }
        cov!("bank.iter_table.build");
        let fu = self.lam_bank(LamKind::Fu).unwrap();
        let fp = self.lam_bank(LamKind::Fp).unwrap();
        let idx = fu.dom_index.as_ref().unwrap();
        let dom = fu.dom_values.as_ref().unwrap();
        let fv = &fu.recs[rf].vec;
        let pv = &fp.recs[rp].vec;
        let nxt: Vec<i64> = fv.iter().map(|v| match v {
            None => -1,
            Some(v) => kv(v).ok().and_then(|k| idx.get(&k)).map_or(-1, |&i| i as i64),
        }).collect();
        let nd = dom.len();
        let mut res: Vec<Option<Value>> = vec![None; nd];
        let mut state = vec![0u8; nd];
        for i0 in 0..nd {
            if state[i0] != 0 {
                continue;
            }
            let mut path = Vec::new();
            let mut i = i0 as i64;
            let val: Option<Value>;
            loop {
                if i < 0 || state[i as usize] == 1 {
                    if i < 0 { cov!("bank.iter_table.out_of_domain"); } else { cov!("bank.iter_table.cycle"); }
                    val = None;
                    break;
                }
                let iu = i as usize;
                if state[iu] == 2 {
                    val = res[iu].clone();
                    break;
                }
                let stop = &pv[iu];
                match stop {
                    None => {
                        state[iu] = 2;
                        res[iu] = None;
                        val = None;
                        break;
                    }
                    Some(s) if s.truthy() => {
                        state[iu] = 2;
                        res[iu] = Some(if !final_ { Value::Int(0) } else { dom[iu].clone() });
                        val = res[iu].clone();
                        break;
                    }
                    _ => {}
                }
                state[iu] = 1;
                path.push(iu);
                i = nxt[iu];
            }
            let mut val = val;
            for &j in path.iter().rev() {
                state[j] = 2;
                match &val {
                    None => res[j] = None,
                    Some(v) => {
                        let nv = if !final_ { Value::Int(v.as_int().unwrap() + 1) } else { v.clone() };
                        res[j] = Some(nv.clone());
                        val = Some(nv);
                    }
                }
            }
        }
        let mut tab = HashMap::new();
        for (i, r) in res.iter().enumerate() {
            if let Some(r) = r {
                if final_ || r.as_int().unwrap() <= MAXITER {
                    tab.insert(kv(&dom[i]).unwrap(), r.clone());
                }
            }
        }
        let t = Rc::new(tab);
        if self.iter_cache.len() < 200000 {
            self.iter_cache.insert((rf, rp, final_), t.clone());
        }
        t
    }

    fn apply_ho(&mut self, prod: &Prod, lists: &[Vec<RecId>], c: i64, bud: &mut Bud, cb: &mut dyn OnNew) -> R<bool> {
        let (ret, pbits) = (prod.ret, self.bits[&self.lang.by_name[&prod.name]]);
        let Head::Prim(p) = prod.head else { unreachable!() };
        const CHECK: i64 = 64;
        let lib = self.lang.lib;
        let lamx = |lb: &Bank, r: RecId| Rc::new(Ex::Lam(lb.recs[r].expr.clone()));
        if matches!(p, Prim::IterCount | Prim::IterFinal) {
            cov!("bank.ho.iter");
            let final_ = p == Prim::IterFinal;
            for &rf in &lists[0] {
                for &rp in &lists[1] {
                    let mut tab: Option<Rc<HashMap<KV, Value>>> = None;
                    for &rx in &lists[2] {
                        bud.inc();
                        if tab.is_none() {
                            tab = Some(self.iter_table(rf, rp, final_));
                        }
                        let t = tab.as_ref().unwrap();
                        let vec: Vec<Option<Value>> = self.recs[rx].vec.iter().map(|v| v.as_ref().and_then(|v| kv(v).ok().and_then(|k| t.get(&k).cloned()))).collect();
                        let (fu, fp) = (self.lam_bank(LamKind::Fu).unwrap(), self.lam_bank(LamKind::Fp).unwrap());
                        let (ef, ep, ex) = (lamx(fu, rf), lamx(fp, rp), self.recs[rx].expr.clone());
                        let size = 1 + fu.recs[rf].size + fp.recs[rp].size + self.recs[rx].size;
                        let bits = pbits + fu.recs[rf].bits + fp.recs[rp].bits + self.recs[rx].bits;
                        self.add(ret, &|| Rc::new(Ex::App(prod.head, vec![ef.clone(), ep.clone(), ex.clone()])), vec, size, bits, c, bud, cb)?;
                        if bud.g() % CHECK == 0 && (bud.out() || self.full) {
                            return Ok(!bud.out());
                        }
                    }
                }
            }
            return Ok(true);
        }
        let Arg::L(kind) = prod.args[0] else { unreachable!() };
        let call = |f: &LamFn, xs: &[Value]| -> Option<Value> {
            match f {
                LamFn::Memo(tab, body, k) => {
                    let Ok(key) = kv(&xs[0]) else { cov!("bank.ho.memo_unhashable"); return None };          // an unhashable argument raises: the context fails
                    if let Some(v) = tab.get(&key) {
                        cov!("bank.ho.memo_hit");
                        return v.clone();
                    }
                    cov!("bank.ho.memo_miss");
                    lam_eval(lib, body, *k, xs)
                }
                LamFn::Plain(body, k) => { cov!("bank.ho.plain_call"); lam_eval(lib, body, *k, xs) }
            }
        };
        // `_safe(p.fn, (f, ...))`: with the guard on, an exception from the compiled lambda that `_c`
        // does not catch (left pending) or an escaping application escapes `_safe` and ends the shape search
        let gon = guard::on();
        let esc = Cell::new(false);
        let ho_ctx = |vals: &[Option<Value>], f: &LamFn| -> Option<Value> {
            if gon { guard::clear_pending(); }
            let r = apply_ho(p, vals, &mut |_, xs| call(f, xs));
            if gon {
                let v: Vec<Option<&Value>> = vals.iter().map(|x| x.as_ref()).collect();
                if guard::prim_app(p, &v, guard::Bnd::BankHo, r.is_none()) == guard::Out::IllEscape || guard::take_pending().is_some() { esc.set(true); }
            }
            r
        };
        const ESC: &str = "AttributeError: an exception escapes _safe in a higher-order application (type guard)";
        if prod.args.len() == 2 {
            for &rf in &lists[0] {
                let f = self.lam_fn(kind, rf);
                for &rx in &lists[1] {
                    bud.inc();
                    cov!("bank.ho.two_arg");
                    let vec: Vec<Option<Value>> = self.recs[rx].vec.iter().map(|v| {
                        let v = v.as_ref()?;
                        ho_ctx(&[None, Some(v.clone())], &f)
                    }).collect();
                    if esc.get() { cov!("bank.ho.guard_escape"); return Err(ESC.into()); }
                    let lb = self.lam_bank(kind).unwrap();
                    let (ef, ex) = (lamx(lb, rf), self.recs[rx].expr.clone());
                    let size = 1 + lb.recs[rf].size + self.recs[rx].size;
                    let bits = pbits + lb.recs[rf].bits + self.recs[rx].bits;
                    self.add(ret, &|| Rc::new(Ex::App(prod.head, vec![ef.clone(), ex.clone()])), vec, size, bits, c, bud, cb)?;
                    if bud.g() % CHECK == 0 && (bud.out() || self.full) {
                        return Ok(!bud.out());
                    }
                }
            }
            return Ok(true);
        }
        for &rf in &lists[0] {
            let f = self.lam_fn(kind, rf);
            for &ri in &lists[1] {
                for &rx in &lists[2] {
                    bud.inc();
                    let (vi, vx) = (self.recs[ri].vec.clone(), self.recs[rx].vec.clone());
                    cov!("bank.ho.three_arg");
                    let vec: Vec<Option<Value>> = vi.iter().zip(vx.iter()).map(|(a, b)| {
                        let (a, b) = (a.as_ref()?, b.as_ref()?);
                        ho_ctx(&[None, Some(a.clone()), Some(b.clone())], &f)
                    }).collect();
                    if esc.get() { cov!("bank.ho.guard_escape"); return Err(ESC.into()); }
                    let lb = self.lam_bank(kind).unwrap();
                    let (ef, ei, ex) = (lamx(lb, rf), self.recs[ri].expr.clone(), self.recs[rx].expr.clone());
                    let size = 1 + lb.recs[rf].size + self.recs[ri].size + self.recs[rx].size;
                    let bits = pbits + lb.recs[rf].bits + self.recs[ri].bits + self.recs[rx].bits;
                    self.add(ret, &|| Rc::new(Ex::App(prod.head, vec![ef.clone(), ei.clone(), ex.clone()])), vec, size, bits, c, bud, cb)?;
                    if bud.g() % CHECK == 0 && (bud.out() || self.full) {
                        return Ok(!bud.out());
                    }
                }
            }
        }
        Ok(true)
    }
}

/// A lambda body under `compile_expr(body, names)`: compiled mode, with O11 for fc bodies.
fn lam_eval(lib: &Library, body: &Node, k: LamKind, xs: &[Value]) -> Option<Value> {
    let mut env = env_take();
    for (s, x) in k.vars().iter().zip(xs) {
        env.vars.push((*s, Some(x.clone())));
    }
    if k == LamKind::Fc { cov!("bank.lam_eval.fc_compiled_fc"); } else { cov!("bank.lam_eval.compiled"); }
    let r = eval(lib, body, &mut env, if k == LamKind::Fc { Mode::CompiledFc } else { Mode::Compiled });
    env_give(env);
    r
}

pub fn vite(c: &[Option<Value>], a: &[Option<Value>], b: &[Option<Value>]) -> Vec<Option<Value>> {
    c.iter().zip(a).zip(b).map(|((cc, aa), bb)| match cc {
        None => None,
        Some(x) => if x.truthy() { aa.clone() } else { bb.clone() },
    }).collect()
}

pub fn splits(rem: i64, k: i64) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    match k {
        1 => out.push(vec![rem]),
        2 => for a in 1..rem { out.push(vec![a, rem - a]) },
        _ => for a in 1..(rem - 1) { for b in 1..(rem - a) { out.push(vec![a, b, rem - a - b]) } },
    }
    out
}

/// `lambda_bank(kind, prior, ...)`: a bank of first-order lambda bodies over a fixed domain.
pub fn lambda_bank<'l>(lang: &'l Lang<'l>, kind: LamKind, dom: Vec<Vec<Value>>, consts: Vec<(Ty, Vec<Value>)>, max_entries: usize) -> Bank<'l> {
    let vars = kind.vars();
    let var_types: Vec<(String, Ty)> = match kind {
        LamKind::Fu | LamKind::Fp => vec![("v".into(), Ty::Int)],
        LamKind::Fb => vec![("s".into(), Ty::Int), ("a".into(), Ty::Int)],
        LamKind::Fc => vec![("c".into(), Ty::Str)],
    };
    let ctx_vals: Vec<Vec<Option<Value>>> = (0..vars.len()).map(|j| dom.iter().map(|d| Some(d[j].clone())).collect()).collect();
    let n = dom.len();
    let mut b = Bank::new(lang, BankArgs { ctx_vals, var_types, consts, prims: None, max_entries, max_str: max_entries, exclude_ho: true, n, lam_present: vec![] }, vec![]);
    if vars.len() == 1 {
        let vals: Vec<Value> = dom.iter().map(|d| d[0].clone()).collect();
        b.dom_index = Some(vals.iter().enumerate().map(|(i, v)| (kv(v).unwrap(), i)).collect());
        b.dom_values = Some(vals);
    }
    b.dom_ctx = dom;
    b
}

pub fn int_range(lo: i64, hi_excl: i64) -> Vec<Vec<Value>> { (lo..hi_excl).map(|v| vec![Value::Int(v)]).collect() }

pub fn default_lambda_consts() -> Vec<(Ty, Vec<Value>)> { vec![(Ty::Int, (0..11).map(Value::Int).collect()), (Ty::Str, vec![])] }

pub fn sym_of(name: &str) -> super::lang::Sym { sym(name) }
