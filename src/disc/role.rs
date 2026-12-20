//! The v1 M2 stages that run inside a search round (`m2_role.py` at 8f847307): the role stage
//! (compositions proposed from entries' roles, checked against the observations) and the machine
//! stage (whole-machine entries under relabellings). Only what `m2_solve.search_all` calls; the rest
//! of the M2 layer is phase 4.

use std::collections::HashMap;
use std::rc::Rc;

#[allow(unused_imports)]
use super::cov::cov;
use super::bank::*;
use super::interp::{eval, Env, Mode};
use super::lang::{sym, Arg, LamKind, Node, Prim, Ty, SYM_SEQ};
use super::library::{free_vars, lit_eq, Library};
use super::lit::Lit;
use super::pyrt::{self, canon, PySet};
use super::search::{canon_lit, enc_steps, env_types, harvest_consts, input_env, run_vis_partial, Decoder, Hyp, Round, World};
use super::value::{py_eq, Value};

/// An entry's role as the library holds it (`e["role"]`) and its name.
#[derive(Clone, Debug, Default)]
pub struct Role {
    pub name: Option<String>,
    pub natural: Vec<(usize, Vec<Lit>)>,
    pub edges: Vec<(String, usize, String)>,
    pub goal_types: Vec<(Vec<String>, String)>,
    pub composes_with: Vec<String>,
}

/// The library state a solve sees (installed order, weights, roles, corpus, machine entries).
pub struct LibState {
    pub tokens: Vec<u32>,
    pub weights: HashMap<u32, f64>,
    pub roles: HashMap<u32, Role>,
    pub corpus: Vec<Lit>,
    pub machines: Vec<u32>,
    /// 8d905d46 (case L1 round 6 R3): only base entries and learned entries on the claim
    /// allow-list (`MP.usable`) take part in role compositions; None = every installed token (v1).
    pub role_tokens: Option<Vec<u32>>,
}

const SMALL_INTS: [i64; 7] = [0, 1, 2, 3, 4, 5, 10];

fn t2(a: &str, b: Lit) -> Lit { Lit::Tuple(vec![Lit::Str(a.into()), b]) }
fn var(n: &str) -> Lit { t2("var", Lit::Str(n.into())) }
fn cst(v: Lit) -> Lit { t2("const", v) }

fn lam_kind_of(lang: &Lang, h: &str, i: usize) -> Option<LamKind> {
    let p = lang.by_name.get(h)?;
    match lang.prods[*p].args.get(i) { Some(Arg::L(k)) => Some(*k), _ => None }
}

/// `ML.walk` (pre-order; lambda bodies in lambda positions entered directly).
pub fn walk(lang: &Lang, e: &Lit, f: &mut dyn FnMut(&Lit)) {
    f(e);
    let Lit::Tuple(v) = e else { return };
    let Some(h) = v.first().and_then(|h| h.as_str()) else { return };
    match h {
        "var" | "const" => {}
        "lam" => if let Some(b) = v.get(1) { walk(lang, b, f) },
        "scan_vis" => if let Some(Lit::Dict(d)) = v.get(2) { for (_, row) in d { for x in row.items().unwrap_or(&[]) { walk(lang, x, f) } } },
        "scan_hid" => {
            cov!("role.walk.blk1");
            if let Some(x) = v.get(2) { walk(lang, x, f); }
            if let Some(x) = v.get(3) { if *x != Lit::None { walk(lang, x, f); } }
        }
        "table" => if let Some(x) = v.get(1) { walk(lang, x, f) },
        "thresh" => for i in [1, 4, 5] { if let Some(x) = v.get(i) { walk(lang, x, f) } },
        _ => for (i, a) in v[1..].iter().enumerate() {
            if !matches!(a, Lit::Tuple(_)) { continue; }
            if lam_kind_of(lang, h, i).is_some() && a.head() == Some("lam") {
                cov!("role.walk.blk2");
                walk(lang, &a.items().unwrap()[1], f);
            } else {
                walk(lang, a, f);
            }
        },
    }
}

/// `ML.subst(e, m)`: variables replaced, lambda-bound and machine-bound names shadowing `m`.
pub fn subst(lang: &Lang, e: &Lit, m: &[(String, Lit)]) -> Lit {
    fn go(lang: &Lang, x: &Lit, m: &[(String, Lit)], bound: &[String]) -> Lit {
        let Lit::Tuple(v) = x else { return x.clone() };
        let h = v.first().and_then(|h| h.as_str()).unwrap_or("");
        match h {
            "var" => {
                cov!("role.go.blk1");
                let n = v[1].as_str().unwrap_or("");
                if !bound.iter().any(|b| b == n) { if let Some((_, t)) = m.iter().find(|(k, _)| k == n) { return t.clone(); } }
                x.clone()
            }
            "const" => x.clone(),
            "lam" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], m, bound)]),
            "scan_vis" => {
                cov!("role.go.blk2");
                let n = v[1].items().map_or(0, |i| i.len());
                let sv: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
                let Lit::Dict(d) = &v[2] else { return x.clone() };
                Lit::Tuple(vec![v[0].clone(), v[1].clone(), Lit::Dict(d.iter().map(|(a, row)| (a.clone(), Lit::Tuple(row.items().unwrap().iter().map(|r| go(lang, r, m, &sv)).collect()))).collect())])
            }
            "scan_hid" => {
                cov!("role.go.blk3");
                let sa = vec!["s".to_string(), "a".to_string()];
                Lit::Tuple(vec![v[0].clone(), v[1].clone(), go(lang, &v[2], m, &sa), if v[3] == Lit::None { Lit::None } else { go(lang, &v[3], m, &sa) }, v[4].clone(), v[5].clone()])
            }
            "table" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], m, bound), v[2].clone()]),
            "thresh" => Lit::Tuple(vec![v[0].clone(), go(lang, &v[1], m, bound), v[2].clone(), v[3].clone(), go(lang, &v[4], m, bound), go(lang, &v[5], m, bound)]),
            _ => {
                cov!("role.go.blk4");
                let mut out = vec![v[0].clone()];
                for (i, a) in v[1..].iter().enumerate() {
                    cov!("role.go.blk5");
                    match (lam_kind_of(lang, h, i), a) {
                        (Some(k), Lit::Tuple(t)) if t.first().and_then(|x| x.as_str()) == Some("lam") => {
                            cov!("role.go.blk6");
                            let mut b = bound.to_vec();
                            for &s in k.vars() { b.push(super::lang::sym_name(s)); }
                            out.push(Lit::Tuple(vec![t[0].clone(), go(lang, &t[1], m, &b)]));
                        }
                        (_, Lit::Tuple(_)) => out.push(go(lang, a, m, bound)),
                        _ => out.push(a.clone()),
                    }
                }
                Lit::Tuple(out)
            }
        }
    }
    go(lang, e, m, &[])
}

fn lit_in(v: &Lit, l: &[Lit]) -> bool { l.iter().any(|x| lit_eq(x, v)) }

/// `natural_constants(lib, token)`.
fn natural_constants(lang: &Lang, lib: &Library, st: &LibState, token: &str) -> Vec<(usize, Vec<Lit>)> {
    let mut out: Vec<(usize, Vec<Lit>)> = Vec::new();
    let mut f = |node: &Lit| {
        if node.head() == Some(token) {
            cov!("role.natural_constants.blk1");
            for (i, a) in node.items().unwrap()[1..].iter().enumerate() {
                cov!("role.natural_constants.blk2");
                if a.head() == Some("const") {
                    cov!("role.natural_constants.blk3");
                    let c = &a.items().unwrap()[1];
                    let slot = match out.iter().position(|(k, _)| *k == i) { Some(p) => p, None => { out.push((i, vec![])); out.len() - 1 } };
                    if !lit_in(c, &out[slot].1) { out[slot].1.push(c.clone()); }
                }
            }
        }
    };
    for p in &st.corpus { walk(lang, p, &mut f); }
    for e in &lib.entries[lib.n_base..] { walk(lang, &e.body_lit, &mut f); }
    out
}

fn get_nat(n: &[(usize, Vec<Lit>)], i: usize) -> Vec<Lit> { n.iter().find(|(k, _)| *k == i).map_or(vec![], |(_, v)| v.clone()) }

struct Cands<'a> {
    lang: &'a Lang<'a>,
    lib: &'a Library,
    st: &'a LibState,
    vt: &'a [(String, Ty)],
    consts_str: &'a [Value],
    brief_nums: &'a [i64],
    seen: std::collections::HashSet<String>,
    out: Vec<Lit>,
    limit: usize,
}

impl Cands<'_> {
    fn fillers(&self, t: &str, natural: &[Lit], lamvars: &[Lit]) -> Vec<Lit> {
        // `v[1] == t` compares a lambda variable's name with the type name (as the frozen code does)
        let mut f: Vec<Lit> = lamvars.iter().filter(|v| v.items().unwrap()[1].as_str() == Some(t)).cloned().collect();
        f.extend(self.vt.iter().filter(|(_, vt)| vt.name() == t).map(|(k, _)| var(k)));
        match t {
            "int" => {
                cov!("role.fillers.blk1");
                f.extend(natural.iter().filter(|c| matches!(c, Lit::Int(_))).map(|c| cst(c.clone())));
                f.extend(SMALL_INTS.iter().map(|c| cst(Lit::Int(*c))));
                f.extend(self.brief_nums.iter().take(4).map(|c| cst(Lit::Int(*c))));
            }
            "str" => {
                cov!("role.fillers.blk2");
                f.extend(natural.iter().filter(|c| matches!(c, Lit::Str(_))).map(|c| cst(c.clone())));
                f.extend(self.consts_str.iter().take(4).map(|c| cst(c.to_lit())));
            }
            "bool" => { f.push(cst(Lit::Bool(true))); f.push(cst(Lit::Bool(false))); }
            _ => {}
        }
        let mut uniq: Vec<Lit> = Vec::new();
        let mut s = std::collections::HashSet::new();
        for x in f {
            cov!("role.fillers.blk3");
            if s.insert(x.py_repr()) { uniq.push(x); }
        }
        uniq
    }

    fn apps(&self, t: u32, lamvars: &[Lit], cap: usize) -> Vec<Lit> {
        let e = &self.lib.entries[t as usize];
        let mut nat = natural_constants(self.lang, self.lib, self.st, &e.token);
        let rn = self.st.roles.get(&t).map(|r| r.natural.clone()).unwrap_or_default();
        for (k, vals) in rn {
            cov!("role.apps.blk1");
            for v in vals {
                cov!("role.apps.blk2");
                let slot = match nat.iter().position(|(kk, _)| *kk == k) { Some(p) => p, None => { nat.push((k, vec![])); nat.len() - 1 } };
                if !lit_in(&v, &nat[slot].1) { nat[slot].1.push(v); }
            }
        }
        let lists: Vec<Vec<Lit>> = e.params.iter().enumerate().map(|(i, t)| { let mut f = self.fillers(t.name(), &get_nat(&nat, i), lamvars); f.truncate(8); f }).collect();
        if lists.iter().any(|l| l.is_empty()) {
            cov!("role.apps.blk3");
            cov!("role.apps.ret1"); return vec![];
        }
        let mut res = Vec::new();
        for combo in product(&lists) {
            cov!("role.apps.blk4");
            let mut v = vec![Lit::Str(e.token.clone())];
            v.extend(combo);
            res.push(Lit::Tuple(v));
            if res.len() >= cap { break; }
        }
        res
    }

    fn push(&mut self, expr: Lit) -> bool {
        let k = expr.py_repr();
        if !self.seen.contains(&k) && free_vars(&expr).iter().all(|v| self.vt.iter().any(|(n, _)| n == v)) {
            cov!("role.push.blk1");
            self.seen.insert(k);
            self.out.push(expr);
        }
        self.out.len() >= self.limit
    }
}

fn product(lists: &[Vec<Lit>]) -> Vec<Vec<Lit>> {
    let mut out: Vec<Vec<Lit>> = vec![vec![]];
    for l in lists {
        cov!("role.product.blk1");
        let mut n = Vec::with_capacity(out.len() * l.len());
        for p in &out { for x in l { let mut q = p.clone(); q.push(x.clone()); n.push(q); } }
        out = n;
    }
    out
}

fn ret_name(lib: &Library, t: u32) -> &str { &lib.entries[t as usize].ret_name }

#[allow(clippy::too_many_arguments)]
fn role_candidates(lang: &Lang, lib: &Library, st: &LibState, vt: &[(String, Ty)], out_type: &str, consts_str: &[Value], brief_nums: &[i64], limit: usize) -> Vec<Lit> {
    let mut ents: Vec<u32> = st.tokens.iter().copied().filter(|t| st.role_tokens.as_ref().map_or(true, |r| r.contains(t))).collect();
    let w = |t: u32| st.weights.get(&t).copied().unwrap_or(0.0);
    ents.sort_by(|a, b| crate::order::fcmp(-w(*a), -w(*b)));
    let mut gt_now: Vec<String> = vt.iter().map(|(_, t)| t.name().to_string()).collect();
    gt_now.sort();
    gt_now.dedup();
    let mut c = Cands { lang, lib, st, vt, consts_str, brief_nums, seen: Default::default(), out: vec![], limit };
    let served = |t: u32| st.roles.get(&t).is_some_and(|r| r.goal_types.iter().any(|g| g.0 == gt_now && g.1 == out_type));
    // 1. direct applications
    let mut direct: Vec<u32> = ents.iter().copied().filter(|&t| ret_name(lib, t) == out_type).collect();
    direct.sort_by(|a, b| (!served(*a)).cmp(&!served(*b)).then_with(|| crate::order::fcmp(-w(*a), -w(*b))));
    for &t in &direct {
        cov!("role.role_candidates.blk1");
        for a in c.apps(t, &[], 80) {
            cov!("role.role_candidates.blk2");
            if c.push(a) { return c.out; }
        }
    }
    // 1b. a unary base primitive around a direct application
    let unary: Vec<&Prod> = lang.prods[..lang.n_base].iter().filter(|q| q.args.len() == 1 && q.ret_name == out_type).collect();
    for &t in &ents {
        cov!("role.role_candidates.blk3");
        for q in &unary {
            cov!("role.role_candidates.blk4");
            if !matches!(q.args[0], Arg::V(a) if a.name() == ret_name(lib, t)) { continue; }
            for a in c.apps(t, &[], 12) {
                cov!("role.role_candidates.blk5");
                if c.push(Lit::Tuple(vec![Lit::Str(q.name.clone()), a])) { return c.out; }
            }
        }
    }
    // 2. recorded edges
    for &t in &ents {
        cov!("role.role_candidates.blk6");
        let edges = st.roles.get(&t).map(|r| r.edges.clone()).unwrap_or_default();
        for (pn, i, mode) in edges {
            cov!("role.role_candidates.blk7");
            let Some(&pi) = lang.by_name.get(&pn) else { continue };
            let p = &lang.prods[pi];
            if p.ret_name != out_type || i >= p.args.len() { continue; }
            let inner: Vec<Lit> = if mode == "lam" {
                cov!("role.role_candidates.blk8");
                let Arg::L(k) = p.args[i] else { continue };
                if ret_name(lib, t) != k.ret().name() { continue; }
                let lv: Vec<Lit> = k.vars().iter().map(|s| var(&super::lang::sym_name(*s))).collect();
                c.apps(t, &lv, 20).into_iter().map(|a| t2("lam", a)).collect()
            } else {
                match p.args[i] { Arg::V(k) if k.name() == ret_name(lib, t) => {}, _ => continue }
                c.apps(t, &[], 20)
            };
            let mut others: Vec<Option<Vec<Lit>>> = Vec::new();
            let mut ok = true;
            for (j, kj) in p.args.iter().enumerate() {
                cov!("role.role_candidates.blk9");
                if j == i { others.push(None); continue; }
                let Arg::V(kt) = kj else { ok = false; break };
                let mut f = c.fillers(kt.name(), &[], &[]);
                f.truncate(4);
                if f.is_empty() { ok = false; break; }
                others.push(Some(f));
            }
            if !ok { continue; }
            for x in inner {
                cov!("role.role_candidates.blk10");
                let lists: Vec<Vec<Lit>> = others.iter().map(|o| o.clone().unwrap_or_else(|| vec![x.clone()])).collect();
                for combo in product(&lists) {
                    cov!("role.role_candidates.blk11");
                    let mut v = vec![Lit::Str(pn.clone())];
                    v.extend(combo);
                    if c.push(Lit::Tuple(v)) { return c.out; }
                }
            }
        }
    }
    // 3. two-entry compositions
    let mut linked: Vec<(u32, PySet<String>)> = Vec::new();
    let add_link = |linked: &mut Vec<(u32, PySet<String>)>, k: u32, v: &str| {
        let p = match linked.iter().position(|(x, _)| *x == k) { Some(p) => p, None => { linked.push((k, PySet::new())); linked.len() - 1 } };
        linked[p].1.add(v.to_string(), pyrt::str_hash(v), &pyrt::str_eq);
    };
    for &t in &ents {
        cov!("role.role_candidates.blk12");
        let r = st.roles.get(&t).cloned().unwrap_or_default();
        for (pn, _, _) in &r.edges {
            cov!("role.role_candidates.blk13");
            if pn.starts_with("t_") {
                cov!("role.role_candidates.blk14");
                if let Some(&k) = lib.by_token.get(pn) { add_link(&mut linked, k, &lib.entries[t as usize].token); }
                else { add_link(&mut linked, u32::MAX - 1, &lib.entries[t as usize].token); }
            }
        }
        for name in &r.composes_with {
            cov!("role.role_candidates.blk15");
            for &o in &ents {
                cov!("role.role_candidates.blk16");
                if st.roles.get(&o).and_then(|r| r.name.as_deref()) == Some(name.as_str()) {
                    cov!("role.role_candidates.blk17");
                    add_link(&mut linked, t, &lib.entries[o as usize].token);
                    add_link(&mut linked, o, &lib.entries[t as usize].token);
                }
            }
        }
    }
    for &x in ents.iter().filter(|&&t| ret_name(lib, t) == out_type) {
        cov!("role.role_candidates.blk18");
        let mut ys: Vec<u32> = linked.iter().find(|(k, _)| *k == x).map(|(_, s)| s.items().filter_map(|tok| lib.by_token.get(tok).copied().filter(|t| st.tokens.contains(t) && st.role_tokens.as_ref().map_or(true, |r| r.contains(t)))).collect()).unwrap_or_default();
        let rest: Vec<u32> = ents.iter().copied().filter(|y| !ys.contains(y)).take(40).collect();
        ys.extend(rest);
        let xe = &lib.entries[x as usize];
        for &y in &ys {
            cov!("role.role_candidates.blk19");
            for (j, tj) in xe.params.iter().enumerate() {
                cov!("role.role_candidates.blk20");
                if ret_name(lib, y) != tj.name() { continue; }
                for yapp in c.apps(y, &[], 6) {
                    cov!("role.role_candidates.blk21");
                    let nat = natural_constants(lang, lib, st, &xe.token);
                    let lists: Vec<Vec<Lit>> = xe.params.iter().enumerate().map(|(k, t)| if k == j { vec![yapp.clone()] } else { let mut f = c.fillers(t.name(), &get_nat(&nat, k), &[]); f.truncate(4); f }).collect();
                    for combo in product(&lists) {
                        cov!("role.role_candidates.blk22");
                        let mut v = vec![Lit::Str(xe.token.clone())];
                        v.extend(combo);
                        if c.push(Lit::Tuple(v)) { return c.out; }
                    }
                }
            }
        }
    }
    c.out
}

/// `ML.bits_of(e, tab, vtypes)` with the code-length table bank.
pub fn bits_of(lang: &Lang, e: &Lit, tab: &Bank, leaf: &HashMap<String, f64>) -> f64 {
    let mut tot = 0.0;
    fn go(lang: &Lang, e: &Lit, bound: &[String], tab: &Bank, leaf: &HashMap<String, f64>, tot: &mut f64) {
        let Lit::Tuple(v) = e else { return };
        let h = v[0].as_str().unwrap_or("");
        match h {
            "var" | "const" => {
                cov!("role.go.blk7");
                if h == "var" && bound.iter().any(|b| Some(b.as_str()) == v[1].as_str()) {
                    cov!("role.go.blk8");
                    *tot += 1.0;
                } else {
                    *tot += leaf.get(&e.py_repr()).copied().unwrap_or(4.0 + if h == "const" { 1.0 } else { 0.0 });
                }
                cov!("role.go.ret1"); return;
            }
            "lam" => { go(lang, &v[1], bound, tab, leaf, tot); return; }
            _ => {}
        }
        *tot += lang.by_name.get(h).and_then(|p| tab.bits.get(p)).copied().unwrap_or(8.0);
        for (i, a) in v[1..].iter().enumerate() {
            cov!("role.go.blk9");
            if !matches!(a, Lit::Tuple(_)) { continue; }
            match lam_kind_of(lang, h, i) {
                Some(k) if a.head() == Some("lam") => {
                    cov!("role.go.blk10");
                    let mut b = bound.to_vec();
                    for &s in k.vars() { b.push(super::lang::sym_name(s)); }
                    go(lang, &a.items().unwrap()[1], &b, tab, leaf, tot);
                }
                _ => go(lang, a, bound, tab, leaf, tot),
            }
        }
    }
    go(lang, e, &[], tab, leaf, &mut tot);
    tot
}

/// `role_hyps`.
#[allow(clippy::too_many_arguments)]
pub fn role_hyps(rd: &mut Round, st: &LibState, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], out_type: &str, bud: &mut Bud, role_max: usize) -> R<Vec<Hyp>> {
    let lang = rd.lang;
    let lib = lang.lib;
    let envs: Vec<Vec<(String, Value)>> = ins.iter().map(input_env).collect();
    let mut vt: Vec<(String, Ty)> = Vec::new();
    for en in &envs[..nobs.max(1).min(envs.len())] {
        cov!("role.role_hyps.blk1");
        for (k, t) in env_types(en) { if !vt.iter().any(|(kk, _)| *kk == k) { vt.push((k, t)); } }
    }
    vt.retain(|(k, t)| envs.iter().all(|en| en.iter().find(|(kk, _)| kk == k).map_or(true, |(_, v)| type_of(v) == Some(*t))));
    if vt.is_empty() {
        cov!("role.role_hyps.blk2");
        cov!("role.role_hyps.ret1"); return Ok(vec![]);
    }
    let out_ty = Ty::parse(out_type).unwrap();
    let consts = harvest_consts(targets, out_ty);
    let cands = role_candidates(lang, lib, st, &vt, out_type, &consts[1].1, &w.brief_nums, role_max);
    let tab = Bank::new(lang, BankArgs { ctx_vals: vt.iter().map(|_| vec![]).collect(), var_types: vt.clone(), consts, prims: None, max_entries: 300000, max_str: 120000,
                                       exclude_ho: false, n: 0, lam_present: vec![LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] }, vec![]);
    let leaf: HashMap<String, f64> = tab.leaf_bits(lib);
    let single = targets.iter().all(|t| t.len() == 1);
    let ys: Vec<Option<Value>> = targets.iter().map(|t| Value::from_lit(&t[0])).collect();
    let syms: Vec<u32> = vt.iter().map(|(k, _)| sym(k)).collect();
    let mut hyps = Vec::new();
    for expr in &cands {
        cov!("role.role_hyps.blk3");
        if bud.out() {
            cov!("role.role_hyps.blk4");
            cov!("role.role_hyps.brk1"); break;
        }
        bud.inc();
        let node = Node::compile(expr, lib);
        let vec: Vec<Option<Value>> = envs.iter().map(|en| {
            let mut env = Env::new();
            for ((k, _), s) in vt.iter().zip(&syms) { env.vars.push((*s, en.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone()))); }
            let r = eval(lib, &node, &mut env, Mode::Compiled);
            // the role stage's `try ... except Exception` catches what a compiled body raises
            if super::guard::on() { super::guard::clear_pending(); }
            r
        }).collect();
        let proj = &vec[..nobs];
        let ok = if single {
            cov!("role.role_hyps.blk5");
            proj.iter().zip(&ys).all(|(p, y)| match (p, y) {
                (Some(a), Some(b)) => py_eq(a, b) && std::mem::discriminant(a) == std::mem::discriminant(b),
                (None, None) => true,
                _ => false,
            })
        } else {
            proj.iter().zip(targets).all(|(p, ts)| ts.iter().all(|y| match (p, Value::from_lit(y)) { (Some(a), Some(b)) => py_eq(a, &b), (None, None) => true, _ => false }))
        };
        if !ok { continue; }
        let b = bits_of(lang, expr, &tab, &leaf);
        hyps.push(Hyp::new(Rc::new(Ex::Lit(expr.clone())), b, vec, "func", bud.g()));
    }
    rd.log.push(format!("  role: {} compositions proposed, {} consistent", cands.len(), hyps.len()));
    Ok(hyps)
}

// ============================================================================================ machines
fn aval(acts: &[Lit]) -> Vec<(Lit, Lit)> {
    let numeric = acts.iter().all(|a| matches!(a, Lit::Int(_)));
    acts.iter().enumerate().map(|(i, a)| (a.clone(), if numeric { a.clone() } else { Lit::Int(i as i64) })).collect()
}

fn get<'a>(m: &'a [(Lit, Lit)], k: &Lit) -> Option<&'a Lit> { m.iter().find(|(a, _)| lit_eq(a, k)).map(|(_, v)| v) }

fn run_hid_lit(lib: &Library, expr: &Lit, seq: Vec<Lit>) -> Option<Value> {
    let node = Node::compile(expr, lib);
    let mut env = Env::new();
    env.vars.push((SYM_SEQ, Some(Value::list(seq.iter().map(|x| Value::from_lit(x)).collect::<Option<Vec<_>>>()?))));
    eval(lib, &node, &mut env, Mode::Interp)
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    // itertools.permutations(range(n)) order (lexicographic)
    let mut out = Vec::new();
    let mut p: Vec<usize> = (0..n).collect();
    loop {
        out.push(p.clone());
        let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| p[i] < p[i + 1]) else { break };
        let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
        p.swap(i, j);
        p[i + 1..].reverse();
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn try_hid(rd: &Round, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], acts: &[Lit], eacts: &[Lit], body: &Lit, perm: Option<&[usize]>, base_bits: f64, node: i64) -> Option<Hyp> {
    let lang = rd.lang;
    let lib = lang.lib;
    let b = body.items().unwrap();
    let (init, nxt, outx, table, mode) = (&b[1], &b[2], &b[3], &b[4], &b[5]);
    let av_w = aval(acts);
    let rb = body.py_repr();
    let selfvals = (eacts.iter().any(|a| matches!(a, Lit::Str(_))) && rb.contains("'eq_s', ('var', 'a')")) || eacts.iter().all(|a| matches!(a, Lit::Int(_)));
    let av_e: Vec<(Lit, Lit)> = if selfvals { eacts.iter().map(|a| (a.clone(), a.clone())).collect() } else { aval(eacts) };
    let perm: Vec<usize> = match perm { Some(p) => p.to_vec(), None => acts.iter().map(|a| eacts.iter().position(|e| lit_eq(e, a)).unwrap()).collect() };
    let pairs: Vec<(Lit, Lit)> = (0..acts.len()).map(|i| (get(&av_w, &acts[i]).unwrap().clone(), get(&av_e, &eacts[perm[i]]).unwrap().clone())).collect();
    let ite = if matches!(pairs.last().unwrap().1, Lit::Str(_)) { "ite_s" } else { "ite_i" };
    let mut amap = cst(pairs.last().unwrap().1.clone());
    for (wv, ev) in pairs[..pairs.len() - 1].iter().rev() {
        cov!("role.try_hid.blk1");
        amap = Lit::Tuple(vec![Lit::Str(ite.into()), Lit::Tuple(vec![Lit::Str("eq_i".into()), var("a"), cst(wv.clone())]), cst(ev.clone()), amap]);
    }
    if pairs.iter().all(|(a, b)| lit_eq(a, b)) {
        cov!("role.try_hid.blk2");
        amap = var("a");
    }
    let m = vec![("a".to_string(), amap)];
    let nxt2 = subst(lang, nxt, &m);
    let out2 = if *outx == Lit::None { Lit::None } else { subst(lang, outx, &m) };
    let steps = mode.as_str() == Some("steps");
    let raw = Lit::Tuple(vec![Lit::Str("scan_hid".into()), init.clone(), nxt2.clone(), out2.clone(), table.clone(), mode.clone()]);
    let mut lab: Vec<(String, Lit)> = Vec::new();
    for (x, ts) in ins[..nobs].iter().zip(targets) {
        cov!("role.try_hid.blk3");
        let seq = w.seq_of(x)?;
        let sv: Vec<Lit> = seq.iter().map(|a| get(&av_w, a).cloned()).collect::<Option<_>>()?;
        let v = run_hid_lit(lib, &raw, sv)?;
        for y in ts {
            cov!("role.try_hid.blk4");
            let (vs, yy): (Vec<Value>, Vec<Lit>) = if steps {
                cov!("role.try_hid.blk5");
                let Lit::List(yl) = y else { return None };
                (v.as_list()?.to_vec(), yl.clone())
            } else { (vec![v.clone()], vec![y.clone()]) };
            if vs.len() != yy.len() { return None; }
            for (a, bb) in vs.iter().zip(&yy) {
                cov!("role.try_hid.blk6");
                let ka = canon(a);
                match lab.iter().find(|(k, _)| *k == ka) { Some((_, l)) => if !lit_eq(l, bb) { return None; }, None => lab.push((ka, bb.clone())) }
            }
        }
    }
    let distinct: std::collections::HashSet<String> = lab.iter().map(|(_, v)| canon_lit(v)).collect();
    if distinct.len() != lab.len() { return None; }
    let table2 = if table.items().is_some_and(|t| !t.is_empty()) {
        cov!("role.try_hid.blk7");
        Lit::Tuple(table.items().unwrap().iter().map(|p| { let kv = p.items().unwrap(); let c = canon_lit(&kv[1]); Lit::Tuple(vec![kv[0].clone(), lab.iter().find(|(k, _)| *k == c).map_or(kv[1].clone(), |(_, v)| v.clone())]) }).collect())
    } else if lab.iter().all(|(k, v)| canon_lit(&Lit::parse_json(k)) == canon_lit(v)) {
        cov!("role.try_hid.blk8");
        table.clone()
    } else {
        Lit::Tuple(lab.iter().map(|(k, v)| Lit::Tuple(vec![Lit::parse_json(k), v.clone()])).collect())
    };
    let expr = Lit::Tuple(vec![Lit::Str("scan_hid".into()), init.clone(), nxt2, out2, table2, mode.clone()]);
    let vals: Vec<Option<Value>> = ins.iter().map(|x| {
        let seq = w.seq_of(x)?;
        let sv: Vec<Lit> = seq.iter().map(|a| get(&av_w, a).cloned()).collect::<Option<_>>()?;
        run_hid_lit(lib, &expr, sv)
    }).collect();
    for (ts, v) in targets.iter().zip(&vals[..nobs]) {
        cov!("role.try_hid.blk9");
        if ts.iter().any(|y| super::search::canon_o(v) != canon_lit(y)) { return None; }
    }
    Some(Hyp::new(Rc::new(Ex::Lit(expr)), base_bits, vals, "hid", node))
}

#[allow(clippy::too_many_arguments)]
fn try_vis(rd: &Round, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], acts: &[Lit], eacts: &[Lit], body: &Lit, perm: &[usize], base_bits: f64, node: i64) -> R<Option<(Hyp, Decoder)>> {
    let lang = rd.lang;
    let lib = lang.lib;
    let b = body.items().unwrap();
    let init = b[1].items().unwrap();
    let Lit::Dict(upd) = &b[2] else { return Ok(None) };
    let k = init.len();
    let elems: Vec<Lit> = targets.iter().flatten().flat_map(|y| y.items().map(|i| i.to_vec()).unwrap_or_default()).collect();
    let dec = Decoder::new(&elems);
    if !dec.ok || dec.k != k { return Ok(None); }
    for sig in permutations(k) {
        cov!("role.try_vis.blk1");
        let ren: Vec<(String, Lit)> = (0..k).map(|j| (format!("s{}", sig[j]), var(&format!("s{j}")))).collect();
        let mut upd2: Vec<(Lit, Vec<Lit>)> = Vec::new();
        for (i, a) in acts.iter().enumerate() {
            cov!("role.try_vis.blk2");
            let Some((_, row)) = upd.iter().find(|(x, _)| lit_eq(x, &eacts[perm[i]])) else { break };
            let row = row.items().unwrap();
            let mut r2 = Vec::new();
            for j in 0..k {
                cov!("role.try_vis.blk3");
                let x = row.get(sig[j]).ok_or("IndexError: tuple index out of range")?;
                r2.push(subst(lang, x, &ren));
            }
            match upd2.iter_mut().find(|(x, _)| lit_eq(x, a)) { Some(e) => e.1 = r2, None => upd2.push((a.clone(), r2)) }
        }
        if upd2.len() != acts.len() { continue; }
        let init2: Vec<Lit> = (0..k).map(|j| init[sig[j]].clone()).collect();
        if init2.iter().zip(&dec.ctypes).any(|(v, t)| matches!(v, Lit::Bool(_)) != (*t == Ty::Bool)) { continue; }
        let iv: Vec<Value> = init2.iter().map(|v| Value::from_lit(v).unwrap()).collect();
        let un: Vec<(Lit, Vec<Node>)> = upd2.iter().map(|(a, r)| (a.clone(), r.iter().map(|e| Node::compile(e, lib)).collect())).collect();
        let vals: Vec<Option<Value>> = ins.iter().map(|x| run_vis_partial(lib, &iv, &un, w.seq_of(x).as_deref(), k).and_then(|v| enc_steps(&dec, &v))).collect();
        if vals[..nobs].iter().zip(targets).all(|(v, ts)| ts.iter().all(|y| super::search::canon_o(v) == canon_lit(y))) {
            cov!("role.try_vis.blk4");
            let expr = Lit::Tuple(vec![Lit::Str("scan_vis".into()), Lit::Tuple(init2), Lit::Dict(upd2.into_iter().map(|(a, r)| (a, Lit::Tuple(r))).collect())]);
            let fact = (1..=k).product::<usize>().max(1) as f64;
            cov!("role.try_vis.ret1"); return Ok(Some((Hyp::new(Rc::new(Ex::Lit(expr)), base_bits + fact.log2(), vals, "vis", node), dec)));
        }
    }
    Ok(None)
}

/// `machine_hyps` (the round budget itself is charged, one node per relabelling).
#[allow(clippy::too_many_arguments)]
pub fn machine_hyps(rd: &mut Round, st: &LibState, w: &World, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], kind: &str, bud: &mut Bud, dec_out: &mut Option<Decoder>) -> R<Vec<Hyp>> {
    let lib = rd.lang.lib;
    let acts = w.action_alphabet().unwrap();
    let mut out = Vec::new();
    for &t in &st.machines {
        cov!("role.machine_hyps.blk1");
        let e = &lib.entries[t as usize];
        let Some(m) = &e.machine else { continue };
        let eacts: Vec<Lit> = m.actions.items().map(|x| x.to_vec()).unwrap_or_default();
        if eacts.is_empty() { continue; }
        let body = &e.body_lit;
        let perms: Vec<Option<Vec<usize>>> = if m.numeric {
            cov!("role.machine_hyps.blk2");
            if !acts.iter().all(|a| matches!(a, Lit::Int(_)) && lit_in(a, &eacts)) { continue; }
            vec![None]
        } else if eacts.len() != acts.len() {
            cov!("role.machine_hyps.blk3");
            cov!("role.machine_hyps.cont1"); continue;
        } else {
            permutations(acts.len()).into_iter().take(120).map(Some).collect()
        };
        let base_bits = 8.0 + (perms.len().max(1) as f64).log2();
        for perm in &perms {
            cov!("role.machine_hyps.blk4");
            bud.inc();
            if bud.out() {
                cov!("role.machine_hyps.blk5");
                cov!("role.machine_hyps.ret1"); return Ok(out);
            }
            let h = match body.head() {
                Some("scan_hid") => try_hid(rd, w, ins, nobs, targets, &acts, &eacts, body, perm.as_deref(), base_bits, bud.g()),
                Some("scan_vis") if kind == "steps" && perm.is_some() => match try_vis(rd, w, ins, nobs, targets, &acts, &eacts, body, perm.as_ref().unwrap(), base_bits, bud.g())? {
                    Some((h, d)) => { *dec_out = Some(d); Some(h) }
                    None => None,
                },
                _ => None,
            };
            if let Some(h) = h { out.push(h); }
        }
    }
    if !st.machines.is_empty() {
        cov!("role.machine_hyps.blk6");
        rd.log.push(format!("  machine stage: {} machine entries, {} fitting relabellings", st.machines.len(), out.len()));
    }
    Ok(out)
}

pub fn prim_of(n: &str) -> Option<Prim> { Prim::by_name(n) }
