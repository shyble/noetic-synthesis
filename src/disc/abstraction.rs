//! Admission of solutions and Stitch-style compression (`m2_abstract.py` at m2v2 8d905d46; with
//! `v1`, the v1 engine's version: no H6 refusal, no provisional path, no closure checks, `ret` stored
//! as `sol["out_type"]`, compression over every learned entry). Python's CPU cap on compression is a
//! clock site: Rust counts no time and never stops on it; the Python dumper flags the admissions
//! where the cap fired, and those are not compared.

use std::collections::{HashMap, HashSet};

use super::pyj::J;
use super::pyrt::Random;
use super::store::{self as st, assert_closed, canon, cst, free_vars, gl, gs, its, key_of, node_count, random_inputs, s, show, subst,
                   tokens_in, tup, var, walk, Lib, Loc, Toks, HOLES, MAX_HOLES, R, VALUE_TYPES, VT};

pub const FRAG_MIN: usize = 3;
pub const FRAG_MAX: usize = 15;
pub const ENTRY_COST: f64 = 1.0;
pub const MIN_ENTRY_SIZE: usize = 4;

/// Undetermined thresholds: name -> {theta, lo, hi}, in order of discovery.
#[derive(Clone, Debug, Default)]
pub struct Und(pub Vec<(String, J)>);
impl Und {
    pub fn get(&self, k: &str) -> Option<&J> { self.0.iter().find(|(a, _)| a == k).map(|(_, v)| v) }
    pub fn is_empty(&self) -> bool { self.0.is_empty() }
}

fn at(e: &J, i: usize) -> &J { static N: J = J::Null; its(e).get(i).unwrap_or(&N) }
fn tokn(e: &J) -> String { gs(e, "token").unwrap_or("").to_string() }
fn req<'a>(d: &'a J, k: &str) -> R<&'a J> { d.get(k).ok_or_else(|| format!("KeyError: '{k}'")) }

// =========================================================================================== normalisation
fn type_with(e: &J, vt: &VT, toks: Option<&Toks>) -> Option<String> {
    let t = st::type_of_expr(e, vt, toks);
    if t.is_none() && st::head(e) == "ite_i" { return Some("int".into()); }
    t
}

/// `normalise(e, vtypes)` (outside a solve: no token registered).
pub fn normalise(e: &J, vtypes: &VT) -> R<J> {
    let vt = VT::lam().with(vtypes);
    Ok(match st::head(e) {
        "var" | "const" => e.clone(),
        "lam" => tup(vec![s("lam"), normalise(at(e, 1), vtypes)?]),
        "thresh" => {
            let (lo, hi) = (at(e, 2).as_i64().ok_or("TypeError: thresh lo")?, at(e, 3).as_i64().ok_or("TypeError: thresh hi")?);
            let theta = if hi > lo + 1 { (lo..hi).min_by_key(|t| (t.abs(), *t)).unwrap() } else { lo };
            let (f, a, b) = (normalise(at(e, 1), vtypes)?, normalise(at(e, 4), vtypes)?, normalise(at(e, 5), vtypes)?);
            let ta = type_with(&a, &vt, None).filter(|x| !x.is_empty()).or_else(|| type_with(&b, &vt, None));
            let th = if hi > lo + 1 { tup(vec![s("tconst"), J::Int(theta), J::Int(lo), J::Int(hi)]) } else { cst(J::Int(theta)) };
            match ta.as_deref() {
                Some("int") => tup(vec![s("ite_i"), tup(vec![s("le"), f, th]), a, b]),
                Some("str") => tup(vec![s("ite_s"), tup(vec![s("le"), f, th]), a, b]),
                _ => tup(vec![s("thresh"), f, J::Int(theta), J::Int(theta + 1), a, b]),
            }
        }
        "table" => tup(vec![s("table"), normalise(at(e, 1), vtypes)?, at(e, 2).clone()]),
        "scan_vis" => {
            let upd = match at(e, 2) {
                J::Dict(d) => J::Dict(d.iter().map(|(a, row)| Ok((a.clone(), tup(its(row).iter().map(|r| normalise(r, vtypes)).collect::<R<_>>()?)))).collect::<R<_>>()?),
                o => o.clone(),
            };
            tup(vec![s("scan_vis"), at(e, 1).clone(), upd])
        }
        "scan_hid" => {
            let out = if at(e, 3).is_null() { J::Null } else { normalise(at(e, 3), vtypes)? };
            tup(vec![s("scan_hid"), at(e, 1).clone(), normalise(at(e, 2), vtypes)?, out, at(e, 4).clone(), at(e, 5).clone()])
        }
        _ => match e {
            J::Tuple(v) => {
                let mut o = vec![v[0].clone()];
                for a in &v[1..] { o.push(if st::is_tuple(a) { normalise(a, vtypes)? } else { a.clone() }); }
                tup(o)
            }
            o => o.clone(),
        },
    })
}

/// `_thresholds_as_vars(e, vtypes)`: marked thresholds -> variables theta0, theta1, ...
pub fn thresholds_as_vars(e: &J) -> (J, Und) {
    fn go(x: &J, found: &mut Und) -> J {
        if !st::is_tuple(x) { return x.clone(); }
        match st::head(x) {
            "tconst" => {
                let name = format!("theta{}", found.0.len());
                found.0.push((name.clone(), J::Dict(vec![(s("theta"), at(x, 1).clone()), (s("lo"), at(x, 2).clone()), (s("hi"), at(x, 3).clone())])));
                var(&name)
            }
            "var" | "const" => x.clone(),
            "scan_vis" => {
                let upd = match at(x, 2) { J::Dict(d) => J::Dict(d.iter().map(|(a, row)| (a.clone(), tup(its(row).iter().map(|r| go(r, found)).collect()))).collect()), o => o.clone() };
                tup(vec![s("scan_vis"), at(x, 1).clone(), upd])
            }
            "scan_hid" => {
                let nx = go(at(x, 2), found);
                let out = if at(x, 3).is_null() { J::Null } else { go(at(x, 3), found) };
                tup(vec![s("scan_hid"), at(x, 1).clone(), nx, out, at(x, 4).clone(), at(x, 5).clone()])
            }
            "table" => tup(vec![s("table"), go(at(x, 1), found), at(x, 2).clone()]),
            _ => {
                let v = its(x);
                let mut o = vec![v[0].clone()];
                for a in &v[1..] { o.push(go(a, found)); }
                tup(o)
            }
        }
    }
    let mut found = Und::default();
    let r = go(e, &mut found);
    (r, found)
}

/// `entry_ret(out_type)`.
pub fn entry_ret(out_type: &J) -> J { if out_type.as_str() == Some("steps") { s("lint") } else { out_type.clone() } }

/// `single`: one application of an existing entry to variables and constants.
pub fn single_use(lib: &Lib, expr: &J) -> bool {
    lib.lookup(st::head(expr)).is_some() && its(expr).iter().skip(1).all(|a| st::is_tuple(a) && matches!(st::head(a), "var" | "const"))
}

// =========================================================================================== matching
fn bget<'a>(b: &'a [(String, J)], k: &str) -> Option<&'a J> { b.iter().find(|(a, _)| a == k).map(|(_, v)| v) }

/// `match(pat, tree, binds, bound)`: true when bound (binds filled in place).
pub fn matches(pat: &J, tree: &J, binds: &mut Vec<(String, J)>, bound: &[String]) -> bool {
    let h = st::head(pat);
    if h == "var" && HOLES.contains(&at(pat, 1).as_str().unwrap_or("")) {
        if st::head(tree) == "lam" { return false; }
        if !bound.is_empty() && free_vars(tree).iter().any(|v| bound.contains(v)) { return false; }
        let hole = at(pat, 1).py_str();
        return match bget(binds, &hole) {
            None => { binds.push((hole, tree.clone())); true }
            Some(old) => old == tree,
        };
    }
    if !st::is_tuple(tree) || st::head(tree) != h || its(tree).len() != its(pat).len() || its(tree).first() != its(pat).first() { return false; }
    if matches!(h, "var" | "const" | "scan_vis" | "scan_hid" | "table" | "thresh") { return pat == tree; }
    if h == "lam" { return matches(at(pat, 1), at(tree, 1), binds, bound); }
    for (i, (a, b)) in its(pat).iter().zip(its(tree)).enumerate().skip(1) {
        if st::is_tuple(a) && st::is_tuple(b) {
            let mut nb = bound.to_vec();
            if let Some(names) = st::lam_names(h, i - 1) { if st::head(a) == "lam" { nb.extend(names.iter().map(|x| x.to_string())); } }
            if !matches(a, b, binds, &nb) { return false; }
        } else if a != b {
            return false;
        }
    }
    true
}

/// `rewrite(tree, entry)`: every outermost instance of the entry's body as an application of its token.
pub fn rewrite(tree: &J, token: &str, pat: &J, n: usize) -> (J, usize) {
    fn go(x: &J, token: &str, pat: &J, n: usize, count: &mut usize) -> J {
        if !st::is_tuple(x) { return x.clone(); }
        let mut b = Vec::new();
        if matches(pat, x, &mut b, &[]) && b.len() == n && (0..n).all(|i| bget(&b, HOLES[i]).is_some()) {
            *count += 1;
            let mut o = vec![s(token)];
            for i in 0..n { o.push(go(bget(&b, HOLES[i]).unwrap(), token, pat, n, count)); }
            return tup(o);
        }
        match st::head(x) {
            "var" | "const" => x.clone(),
            "lam" => tup(vec![s("lam"), go(at(x, 1), token, pat, n, count)]),
            "scan_vis" => {
                let upd = match at(x, 2) { J::Dict(d) => J::Dict(d.iter().map(|(a, row)| (a.clone(), tup(its(row).iter().map(|r| go(r, token, pat, n, count)).collect()))).collect()), o => o.clone() };
                tup(vec![s("scan_vis"), at(x, 1).clone(), upd])
            }
            "scan_hid" => {
                let nx = go(at(x, 2), token, pat, n, count);
                let out = if at(x, 3).is_null() { J::Null } else { go(at(x, 3), token, pat, n, count) };
                tup(vec![s("scan_hid"), at(x, 1).clone(), nx, out, at(x, 4).clone(), at(x, 5).clone()])
            }
            "table" => tup(vec![s("table"), go(at(x, 1), token, pat, n, count), at(x, 2).clone()]),
            "thresh" => tup(vec![s("thresh"), go(at(x, 1), token, pat, n, count), at(x, 2).clone(), at(x, 3).clone(), go(at(x, 4), token, pat, n, count), go(at(x, 5), token, pat, n, count)]),
            _ => {
                let v = its(x);
                let mut o = vec![v[0].clone()];
                for a in &v[1..] { o.push(go(a, token, pat, n, count)); }
                tup(o)
            }
        }
    }
    let mut c = 0;
    let out = go(tree, token, pat, n, &mut c);
    (out, c)
}

// =========================================================================================== anti-unification
/// `structural_size(pat)`: nodes that are not holes.
pub fn structural_size(pat: &J) -> usize {
    let mut n = 0;
    walk(pat, &mut |node, _| {
        if st::head(node) == "lam" { return; }
        if !(st::head(node) == "var" && HOLES.contains(&at(node, 1).as_str().unwrap_or(""))) { n += 1; }
    });
    n
}

fn htypes(params: &[String]) -> VT { VT::holes(params) }

fn side_type(sub: &J, params: &[String], toks: Option<&Toks>) -> Option<String> {
    let vt = VT::holes(params).with(&VT::lam());
    type_with(sub, &vt, toks)
}

fn pair_types(pairs: &[(J, J)], p1: &[String], p2: &[String], toks: Option<&Toks>) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for (u, v) in pairs {
        let t = side_type(u, p1, toks).filter(|x| !x.is_empty()).or_else(|| side_type(v, p2, toks))?;
        if !VALUE_TYPES.contains(&t.as_str()) { return None; }
        out.push(t);
    }
    Some(out)
}

fn hashable_check(v: &Option<J>) -> R<()> {
    match v { Some(J::List(_)) => Err("TypeError: unhashable type: 'list'".into()), Some(J::Dict(_)) => Err("TypeError: unhashable type: 'dict'".into()), _ => Ok(()) }
}

// =========================================================================================== the admitter
#[derive(Clone, Debug)]
pub struct Cand {
    pub kind: &'static str,
    pub pat: J,
    pub vts: Vec<String>,
    pub t: J,
    pub pair: Option<(String, String)>,
    pub fillers: (Vec<J>, Vec<J>),
}

/// `Admitter(lib)`.
pub struct Admitter<'a> {
    pub lib: &'a mut Lib,
    /// `adm.refused` (None, or the refusal dict).
    pub refused: J,
    pub v1: bool,
    acq: HashMap<String, J>,
    ncache: HashMap<(String, String), J>,
    toks: Option<Toks>,
}

impl<'a> Admitter<'a> {
    pub fn new(lib: &'a mut Lib) -> Admitter<'a> {
        let v1 = lib.v1;
        Admitter { lib, refused: J::Null, v1, acq: HashMap::new(), ncache: HashMap::new(), toks: None }
    }

    /// `self.evaluate(tree, env)`: acquired tokens expanded, the base registered (compression's context).
    pub fn evaluate(&self, tree: &J, env: &[(String, Option<J>)]) -> Option<J> {
        let full = st::expand(tree, &self.acq).ok()?;
        st::evaluate(self.elib(), &full, env)
    }

    fn elib(&self) -> &super::library::Library { if self.toks.is_some() { self.lib.base.installed() } else { self.lib.base.bare() } }

    fn normal(&mut self, e: &J) -> R<J> {
        let body = e.get("body_tree").ok_or("KeyError: 'body_tree'")?;
        let k = (tokn(e), body.repr());
        if let Some(v) = self.ncache.get(&k) { return Ok(v.clone()); }
        let b = canon(&st::expand(body, &self.acq)?);
        let vt = VT::lam().with(&htypes(&gl(e, "params")));
        let r = canon(&self.ctx_simplify(&b, &vt)?);
        self.ncache.insert(k, r.clone());
        Ok(r)
    }

    /// `ctx_simplify(e, vtypes, self.evaluate)` (n = 48, tries = 600, Random(97)).
    pub fn ctx_simplify(&self, e: &J, vt: &VT) -> R<J> {
        let mut rng = Random::new(97);
        let fv = free_vars(e);
        let mut names: Vec<String> = fv.iter().filter(|v| vt.get(v).is_some_and(|t| VALUE_TYPES.contains(&t))).cloned().collect();
        names.sort();
        if names.len() != fv.len() { return Ok(e.clone()); }
        let mut pool: Vec<Vec<(String, Option<J>)>> = Vec::new();
        for _ in 0..600 {
            let env: Vec<(String, Option<J>)> = names.iter().map(|v| (v.clone(), random_inputs(vt.get(v).unwrap(), &mut rng, 1, -30, 60).into_iter().next())).collect();
            pool.push(env);
        }
        let holds = |path: &[(J, bool)], env: &[(String, Option<J>)]| path.iter().all(|(c, pol)| match self.evaluate(c, env) { Some(v) => v.truthy() == *pol, None => false });
        fn go(me: &Admitter, x: &J, path: &[(J, bool)], names: &[String], pool: &[Vec<(String, Option<J>)>], holds: &dyn Fn(&[(J, bool)], &[(String, Option<J>)]) -> bool) -> R<J> {
            let h = st::head(x);
            match h {
                "var" | "const" => return Ok(x.clone()),
                "lam" => return Ok(tup(vec![s("lam"), go(me, at(x, 1), &[], names, pool, holds)?])),
                _ => {}
            }
            if matches!(h, "ite_i" | "ite_s") && its(x).len() == 4 {
                let c = at(x, 1);
                if !path.is_empty() && free_vars(c).iter().all(|v| names.contains(v)) {
                    let envs: Vec<&Vec<(String, Option<J>)>> = pool.iter().filter(|env| holds(path, env)).take(48).collect();
                    if envs.len() >= 12 {
                        let vals: Vec<Option<J>> = envs.iter().map(|env| me.evaluate(c, env)).collect();
                        for v in &vals { hashable_check(v)?; }
                        let all = |b: bool| vals.iter().all(|v| v.as_ref().is_some_and(|v| *v == J::Bool(b)));
                        if all(true) { return go(me, at(x, 2), path, names, pool, holds); }
                        if all(false) { return go(me, at(x, 3), path, names, pool, holds); }
                    }
                }
                let c2 = go(me, c, path, names, pool, holds)?;
                if free_vars(&c2).iter().any(|v| !names.contains(v)) {
                    return Ok(tup(vec![s(h), c2, go(me, at(x, 2), path, names, pool, holds)?, go(me, at(x, 3), path, names, pool, holds)?]));
                }
                let mut pt = path.to_vec();
                pt.push((c2.clone(), true));
                let mut pf = path.to_vec();
                pf.push((c2.clone(), false));
                return Ok(tup(vec![s(h), c2, go(me, at(x, 2), &pt, names, pool, holds)?, go(me, at(x, 3), &pf, names, pool, holds)?]));
            }
            if matches!(h, "scan_vis" | "scan_hid" | "table" | "thresh") { return Ok(x.clone()); }
            let v = its(x);
            let mut o = vec![v[0].clone()];
            for (i, a) in v.iter().enumerate().skip(1) {
                if !st::is_tuple(a) { o.push(a.clone()); }
                else if st::lam_names(h, i - 1).is_some() { o.push(go(me, a, &[], names, pool, holds)?); }
                else { o.push(go(me, a, path, names, pool, holds)?); }
            }
            Ok(tup(o))
        }
        go(self, e, &[], &names, &pool, &holds)
    }

    /// `behaviour_equal(x, y, tx, ty, self.evaluate)` (n = 40, Random(4242)).
    pub fn behaviour_equal(&self, x: &J, y: &J, tx: &VT, ty: &VT) -> bool {
        let fx: HashSet<String> = free_vars(x).into_iter().collect();
        let fy: HashSet<String> = free_vars(y).into_iter().collect();
        if fx != fy { return false; }
        let mut types: Vec<(String, String)> = Vec::new();
        for v in &fx {
            let (a, b) = (tx.get(v), ty.get(v));
            match (a, b) { (Some(a), Some(b)) if a == b && VALUE_TYPES.contains(&a) => types.push((v.clone(), a.to_string())), _ => return false }
        }
        types.sort();
        let n = 40;
        let mut rng = Random::new(4242);
        let cols: Vec<(String, Vec<J>)> = types.iter().map(|(v, t)| (v.clone(), random_inputs(t, &mut rng, n, -30, 60))).collect();
        let mut defined = 0;
        for i in 0..n {
            let env: Vec<(String, Option<J>)> = cols.iter().map(|(v, c)| (v.clone(), Some(c[i].clone()))).collect();
            let (a, b) = (self.evaluate(x, &env), self.evaluate(y, &env));
            let same_type = match (&a, &b) { (None, None) => true, (Some(p), Some(q)) => std::mem::discriminant(p) == std::mem::discriminant(q) || (matches!(p, J::Int(_) | J::Big(_)) && matches!(q, J::Int(_) | J::Big(_))), _ => false };
            if a != b || !same_type { return false; }
            if a.is_some() { defined += 1; }
        }
        defined >= n / 2
    }

    /// `lgg(a, b, ta=..., tb=..., evaluate=self.evaluate)`.
    pub fn lgg(&self, a: &J, b: &J, ta: &VT, tb: &VT) -> Option<(J, Vec<(J, J)>)> {
        let mut pairs: Vec<(J, J)> = Vec::new();
        let tx = VT::lam().with(ta);
        let ty = VT::lam().with(tb);
        fn hole_for(x: &J, y: &J, pairs: &mut Vec<(J, J)>) -> Option<J> {
            for (i, (u, v)) in pairs.iter().enumerate() { if u == x && v == y { return Some(var(HOLES[i])); } }
            if pairs.len() >= MAX_HOLES { return None; }
            pairs.push((x.clone(), y.clone()));
            Some(var(HOLES[pairs.len() - 1]))
        }
        fn go(me: &Admitter, x: &J, y: &J, bound: &[String], pairs: &mut Vec<(J, J)>, tx: &VT, ty: &VT) -> Option<J> {
            if x == y && free_vars(x).iter().all(|v| bound.contains(v)) { return Some(x.clone()); }
            let (hx, hy) = (st::head(x), st::head(y));
            if hx == hy && its(x).len() == its(y).len() && its(x).first() == its(y).first() && !matches!(hx, "var" | "const" | "scan_vis" | "scan_hid" | "table" | "thresh") {
                if hx == "lam" { return Some(tup(vec![s("lam"), go(me, at(x, 1), at(y, 1), bound, pairs, tx, ty)?])); }
                let mut args = vec![its(x)[0].clone()];
                for (i, (u, v)) in its(x).iter().zip(its(y)).enumerate().skip(1) {
                    if !st::is_tuple(u) {
                        if u != v { return None; }
                        args.push(u.clone());
                        continue;
                    }
                    let mut nb = bound.to_vec();
                    if let Some(names) = st::lam_names(hx, i - 1) { if st::head(u) == "lam" { nb.extend(names.iter().map(|x| x.to_string())); } }
                    args.push(go(me, u, v, &nb, pairs, tx, ty)?);
                }
                return Some(tup(args));
            }
            if hx == "lam" || hy == "lam" { return None; }
            if !(hx == "var" && hy == "var") && me.behaviour_equal(x, y, tx, ty) {
                let mut m: Vec<(String, J)> = Vec::new();
                for v in free_vars(x) {
                    if HOLES.contains(&v.as_str()) {
                        let hv = hole_for(&var(&v), &var(&v), pairs)?;
                        m.push((v, hv));
                    }
                }
                return Some(if m.is_empty() { x.clone() } else { subst(x, &m) });
            }
            if free_vars(x).iter().chain(free_vars(y).iter()).any(|v| bound.contains(v)) { return None; }
            hole_for(x, y, pairs)
        }
        let r = go(self, a, b, &[], &mut pairs, &tx, &ty)?;
        Some((r, pairs))
    }

    // ------------------------------------------------------------------ admission
    /// `admit(sol, meta, provisional)`: the tokens added. Err carries the Python exception
    /// (the run driver records it as `admission_error`).
    pub fn admit(&mut self, sol: &J, meta: &J, provisional: bool) -> R<Vec<String>> {
        self.refused = J::Null;
        let svt = VT::from_j(sol.get("vtypes"));
        let expr = normalise(req(sol, "expr")?, &svt)?;
        let (expr, mut und) = thresholds_as_vars(&expr);
        let mut expr = canon(&expr);
        let before: HashSet<String> = self.lib.learned.iter().map(tokn).collect();
        let world = req(meta, "world")?.clone();
        if !self.v1 {
            let bad = st::unresolved(self.lib, &expr);
            if !bad.is_empty() {
                let mut causes = Vec::new();
                for (t, c) in &bad {
                    let mut c = c.clone();
                    if let Some(r) = self.lib.removed.get(t) {
                        if r.get("world") == Some(&world) { c = format!("removed in this world ({})", r.get("why").map_or("None".into(), J::py_str)); }
                    }
                    causes.push(format!("calls {t}, {c}"));
                }
                let cause = causes.join("; ");
                self.refused = J::Dict(vec![(s("world"), world.clone()), (s("program"), s(&expr.repr())),
                    (s("calls"), J::List(bad.iter().map(|(t, _)| s(t)).collect())), (s("cause"), s(&cause))]);
                self.lib.log.push(format!("admission refused: {cause}"));
                return Ok(vec![]);
            }
        }
        let bt: HashMap<String, Loc> = tokens_in(&expr).into_iter().filter_map(|t| self.lib.lookup(&t).map(|l| (t, l))).collect();
        let used: Vec<String> = tokens_in(&expr).into_iter().filter(|t| bt.contains_key(t)).collect();
        let shape = req(sol, "shape")?.clone();
        let machine = matches!(shape.as_str(), Some("vis" | "hid"));
        if provisional && !self.v1 {
            if machine { return Ok(vec![]); }
            let out = super::provisional::admit_provisional(self.lib, sol, meta, &expr, &und)?;
            assert_closed(self.lib, "provisional admission")?;
            return Ok(out);
        }
        for t in &used {
            let l = bt[t];
            self.lib.with_mut(l, |e| {
                let uw = e.setdefault("use_worlds", J::list()).items_mut().unwrap();
                if !st::contains(uw, &world) {
                    uw.push(world.clone());
                    let n = uw.len() as i64;
                    e.set("uses", J::Int(n));
                }
            });
        }
        self.role_edges(&expr, sol)?;
        if machine {
            let ent = self.machine_entry(&expr, sol, meta)?;
            self.lib.learned.push(ent);
            self.lib.corpus.push(J::Dict(vec![(s("world"), world.clone()), (s("session"), meta.get("session").cloned().unwrap_or(J::Null)),
                (s("run_index"), meta.get("run_index").cloned().unwrap_or(J::Null)), (s("program"), expr.clone()), (s("vtypes"), J::dict()),
                (s("inputs"), J::list()), (s("out_type"), s("steps")), (s("machine"), J::Bool(true))]));
        } else {
            let mut vt = VT::from_j(Some(req(sol, "vtypes")?));
            for (v, _) in &und.0 { vt.set(v, "int"); }
            let mut ab = st::abstract_vars(&expr, &vt);
            if ab.is_none() && !und.is_empty() {
                let m: Vec<(String, J)> = und.0.iter().map(|(v, d)| (v.clone(), cst(d.get("theta").cloned().unwrap_or(J::Null)))).collect();
                expr = canon(&subst(&expr, &m));
                und = Und::default();
                ab = st::abstract_vars(&expr, &VT::from_j(Some(req(sol, "vtypes")?)));
            }
            let fill: Vec<(String, J)> = und.0.iter().map(|(v, d)| (v.clone(), cst(d.get("theta").cloned().unwrap_or(J::Null)))).collect();
            let mut prog = subst(&expr, &fill);
            let single = single_use(self.lib, &expr);
            if let Some((pat, vts)) = ab.filter(|_| !single && node_count(&expr) >= MIN_ENTRY_SIZE) {
                let i = self.lib.next_id;
                self.lib.next_id += 1;
                let token = format!("t_a{i:04}");
                let ret = if self.v1 { req(sol, "out_type")?.clone() } else { entry_ret(req(sol, "out_type")?) };
                let mut ent = J::Dict(vec![
                    (s("id"), s(&format!("a{i:04}"))), (s("token"), s(&token)), (s("name"), s(&format!("whole program of {}", world.py_str()))),
                    (s("provenance"), s("acquired")), (s("kind"), s("func")), (s("params"), J::List(vts.iter().map(|(_, t)| s(t)).collect())),
                    (s("ret"), ret), (s("body_tree"), pat.clone()), (s("body"), s(&pat.repr())), (s("sources"), J::List(vec![world.clone()])),
                    (s("sessions"), J::List(vec![meta.get("session").cloned().unwrap_or(J::Null)])), (s("derived_from"), st::strs(&used)),
                    (s("learned"), meta.clone()), (s("uses"), J::Int(1)), (s("use_worlds"), J::List(vec![world.clone()])), (s("origin"), s("whole-program")),
                ]);
                let order: Vec<String> = vts.iter().map(|(v, _)| v.clone()).collect();
                scope_and_reliability(&mut ent, sol, &order)?;
                st::finish(&mut ent)?;
                let gt = goal_type(sol);
                ent.get_mut("role").unwrap().get_mut("goal_types").and_then(J::items_mut).ok_or("AttributeError: goal_types")?.push(gt);
                for (k, (v, _)) in vts.iter().enumerate() {
                    if let Some(d) = und.get(v) {
                        let lo = d.get("lo").and_then(J::as_i64).unwrap_or(0);
                        let hi = d.get("hi").and_then(J::as_i64).unwrap_or(0);
                        ent.get_mut("role").unwrap().setdefault("natural", J::dict()).set(&k.to_string(), J::List((lo..hi).map(J::Int).collect()));
                        ent.get_mut("reliability").unwrap().get_mut("verified_range").ok_or("KeyError: 'verified_range'")?
                            .set(HOLES[k], J::Dict(vec![(s("type"), s("int")), (s("undetermined_threshold"), J::List(vec![J::Int(lo), J::Int(hi - 1)]))]));
                    }
                }
                self.lib.learned.push(ent);
                let mut p = vec![s(&token)];
                for (v, _) in &vts { p.push(fill.iter().find(|(a, _)| a == v).map(|x| x.1.clone()).unwrap_or_else(|| var(v))); }
                prog = tup(p);
            }
            self.lib.corpus.push(J::Dict(vec![(s("world"), world.clone()), (s("session"), meta.get("session").cloned().unwrap_or(J::Null)),
                (s("run_index"), meta.get("run_index").cloned().unwrap_or(J::Null)), (s("program"), prog), (s("vtypes"), req(sol, "vtypes")?.clone()),
                (s("inputs"), J::List(its(req(sol, "inputs")?).to_vec())), (s("out_type"), req(sol, "out_type")?.clone())]));
        }
        self.compress()?;
        assert_closed(self.lib, "admission")?;
        let mut out: Vec<String> = self.lib.learned.iter().map(tokn).filter(|t| !before.contains(t)).collect::<HashSet<_>>().into_iter().collect();
        out.sort();
        Ok(out)
    }

    fn role_edges(&mut self, expr: &J, sol: &J) -> R<()> {
        let mut edges: Vec<(String, J)> = Vec::new();
        walk(expr, &mut |node, _| {
            let h = st::head(node);
            if matches!(h, "var" | "const" | "lam" | "table" | "thresh") || h.starts_with("scan") { return; }
            for (i, a) in its(node).iter().skip(1).enumerate() {
                if !st::is_tuple(a) { continue; }
                let child = if st::head(a) == "lam" { at(a, 1) } else { a };
                let ch = st::head(child);
                if st::is_token(ch) {
                    edges.push((ch.to_string(), J::List(vec![s(h), J::Int(i as i64), s(if st::head(a) == "lam" { "lam" } else { "arg" })])));
                }
            }
        });
        for (t, edge) in edges {
            let Some(l) = self.lib.lookup(&t) else { continue };
            self.lib.with_mut(l, |ent| -> R<()> {
                let es = ent.get_mut("role").and_then(|r| r.get_mut("edges")).and_then(J::items_mut).ok_or("KeyError: 'edges'")?;
                if !st::contains(es, &edge) { es.push(edge); }
                Ok(())
            })?;
        }
        let h = st::head(expr).to_string();
        if st::is_token(&h) {
            if let Some(l) = self.lib.lookup(&h) {
                let gt = goal_type(sol);
                self.lib.with_mut(l, |ent| -> R<()> {
                    let g = ent.get_mut("role").and_then(|r| r.get_mut("goal_types")).and_then(J::items_mut).ok_or("KeyError: 'goal_types'")?;
                    if !st::contains(g, &gt) { g.push(gt); }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn machine_entry(&mut self, expr: &J, sol: &J, meta: &J) -> R<J> {
        let i = self.lib.next_id;
        self.lib.next_id += 1;
        let world = req(meta, "world")?.clone();
        let acts = sol.get("actions").cloned().unwrap_or(J::Null);
        let nacts = if acts.truthy() { its(&acts).len() } else { 0 };
        let mut e = J::Dict(vec![
            (s("id"), s(&format!("a{i:04}"))), (s("token"), s(&format!("t_a{i:04}"))), (s("name"), s(&format!("machine of {}", world.py_str()))),
            (s("provenance"), s("acquired")), (s("kind"), s("machine")), (s("params"), J::list()), (s("ret"), req(sol, "out_type")?.clone()),
            (s("body_tree"), expr.clone()), (s("body"), s(&expr.repr())), (s("sources"), J::List(vec![world.clone()])),
            (s("sessions"), J::List(vec![meta.get("session").cloned().unwrap_or(J::Null)])), (s("learned"), meta.clone()), (s("uses"), J::Int(1)),
            (s("use_worlds"), J::List(vec![world.clone()])), (s("origin"), s("whole-machine")),
            (s("machine"), J::Dict(vec![(s("actions"), acts.clone()), (s("shape"), req(sol, "shape")?.clone())])),
            (s("role"), J::Dict(vec![(s("goal_types"), J::List(vec![goal_type(sol)]))])),
            (s("reliability"), J::Dict(vec![(s("worlds"), J::List(vec![world.clone()])), (s("confirmations"), sol.get("confirmations").cloned().unwrap_or(J::Int(0))),
                                            (s("verified_range"), J::Dict(vec![(s("seq_len"), seq_lens(sol))]))])),
            (s("scope"), J::Dict(vec![(s("domain"), J::Dict(vec![(s("actions"), J::Int(nacts as i64))])),
                (s("truth_condition"), s("the machine, under a relabelling of actions and outputs, reproduces the current world's evidence"))])),
        ]);
        st::finish(&mut e)?;
        Ok(e)
    }

    /// `total_dl(lib)`.
    pub fn total_dl(lib: &Lib) -> f64 {
        let a: f64 = lib.learned.iter().map(|e| node_count(e.get("body_tree").unwrap()) as f64 + ENTRY_COST).sum();
        a + lib.corpus.iter().map(|r| node_count(r.get("program").unwrap_or(&J::Null))).sum::<usize>() as f64
    }

    // ------------------------------------------------------------------ compression
    /// `compress()`: the tokens added.
    pub fn compress(&mut self) -> R<Vec<String>> {
        let base_funcs = self.lib.base.entries.borrow().iter().any(st::is_func);
        self.toks = if base_funcs { Some(self.lib.base.toks()) } else { None };
        let mut prov = Vec::new();
        if !self.v1 {
            let all = std::mem::take(&mut self.lib.learned);
            for e in all { if super::provisional::claim_ok(Some(&e)) { self.lib.learned.push(e); } else { prov.push(e); } }
        }
        let r = self.compress_inner();
        self.lib.learned.extend(prov);
        self.toks = None;
        let added = r?;
        assert_closed(self.lib, "compression")?;
        Ok(added)
    }

    fn compress_inner(&mut self) -> R<Vec<String>> {
        let mut added = Vec::new();
        for _ in 0..20 {
            self.acq = self.lib.learned.iter().filter(|e| st::is_func(e)).map(|e| (tokn(e), e.get("body_tree").unwrap().clone())).collect();
            let cands = self.candidates()?;
            let base_dl = Self::total_dl(self.lib);
            let mut best: Option<(f64, Cand)> = None;
            for c in cands {
                let mut trial = self.lib.copy();
                if self.apply(&mut trial, &c, false)?.is_none() { continue; }
                let g = base_dl - Self::total_dl(&trial);
                if g > 1e-9 && best.as_ref().is_none_or(|b| g > b.0) { best = Some((g, c)); }
            }
            let Some((g, c)) = best else { break };
            let snap = self.lib.copy();
            let mut lib = std::mem::replace(self.lib, snap.copy());
            let tok = self.apply(&mut lib, &c, true);
            *self.lib = lib;
            let tok = tok?;
            match tok {
                None => {
                    self.lib.learned = snap.learned;
                    self.lib.corpus = snap.corpus;
                    self.lib.next_id = snap.next_id;
                    self.lib.log.push(format!("compression: {} rejected by the output check", c.kind));
                    break;
                }
                Some(t) => {
                    self.lib.log.push(format!("compression: {} {} {} gain {:.1} nodes", c.kind, t, st::prefix(&show(&c.pat), 100), g));
                    added.push(t);
                }
            }
        }
        Ok(added)
    }

    /// `_subtrees(lib)`: (entry index, subtree, variable types, type).
    fn subtrees(&self) -> Vec<(usize, J, VT, String)> {
        let mut out = Vec::new();
        for (ei, e) in self.lib.learned.iter().enumerate() {
            let body = e.get("body_tree").unwrap();
            let mut vt = VT::holes(&gl(e, "params"));
            if st::head(body) == "scan_vis" {
                for (j, v) in its(at(body, 1)).iter().enumerate() { vt.set(&format!("s{j}"), if matches!(v, J::Bool(_)) { "bool" } else { "int" }); }
            }
            let lam = VT::lam();
            walk(body, &mut |node, bound| {
                let h = st::head(node);
                if matches!(h, "lam" | "var" | "const") || h.starts_with("scan") { return; }
                if !(FRAG_MIN..=FRAG_MAX).contains(&node_count(node)) { return; }
                let mut types = vt.clone();
                for b in bound { let t = lam.get(b).or(vt.get(b)).unwrap_or("int").to_string(); types.set(b, &t); }
                if let Some(t) = type_with(node, &types, self.toks.as_ref()) {
                    if VALUE_TYPES.contains(&t.as_str()) { out.push((ei, node.clone(), types, t)); }
                }
            });
        }
        out
    }

    fn candidates(&mut self) -> R<Vec<Cand>> {
        let subs = self.subtrees();
        let mut cands: Vec<Cand> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut gkeys: Vec<String> = Vec::new();
        let mut groups: HashMap<String, (J, Vec<String>, String, HashSet<String>)> = HashMap::new();
        let mut srcs_cache: HashMap<usize, HashSet<String>> = HashMap::new();
        let mut tsrc = |lib: &Lib, ei: usize| srcs_cache.entry(ei).or_insert_with(|| lib.tsources(&lib.learned[ei])).clone();
        let mut abs: Vec<Option<(J, Vec<(String, String)>)>> = Vec::new();
        for (ei, node, types, t) in &subs {
            let ab = st::abstract_vars(node, types);
            abs.push(ab.clone());
            let Some((pat, vts)) = ab else { continue };
            let k = key_of(&pat);
            if !groups.contains_key(&k) {
                gkeys.push(k.clone());
                groups.insert(k.clone(), (pat, vts.iter().map(|x| x.1.clone()).collect(), t.clone(), HashSet::new()));
            }
            let ws = tsrc(self.lib, *ei);
            groups.get_mut(&k).unwrap().3.extend(ws);
        }
        for k in &gkeys {
            let g = &groups[k];
            if g.3.len() >= 2 && structural_size(&g.0) >= FRAG_MIN {
                cands.push(Cand { kind: "fragment", pat: g.0.clone(), vts: g.1.clone(), t: s(&g.2), pair: None, fillers: (vec![], vec![]) });
                seen.insert(k.clone());
            }
        }
        let mut rkeys: Vec<(String, String)> = Vec::new();
        let mut byroot: HashMap<(String, String), Vec<(usize, J, Vec<String>)>> = HashMap::new();
        for ((ei, node, _, t), ab) in subs.iter().zip(abs.iter()) {
            let Some((pat, vts)) = ab else { continue };
            let key = (st::head(node).to_string(), t.clone());
            if !byroot.contains_key(&key) { rkeys.push(key.clone()); }
            byroot.entry(key).or_default().push((*ei, pat.clone(), vts.iter().map(|x| x.1.clone()).collect()));
        }
        for key in &rkeys {
            let lst: Vec<(usize, J, Vec<String>)> = byroot[key].iter().take(60).cloned().collect();
            for x in 0..lst.len() {
                for y in x + 1..lst.len() {
                    let (e1, p1, v1) = &lst[x];
                    let (e2, p2, v2) = &lst[y];
                    if tsrc(self.lib, *e1) == tsrc(self.lib, *e2) { continue; }
                    let Some((pat, pairs)) = self.lgg(p1, p2, &htypes(v1), &htypes(v2)) else { continue };
                    let nc = node_count(&pat);
                    if structural_size(&pat) < FRAG_MIN || !(FRAG_MIN..=FRAG_MAX).contains(&nc) { continue; }
                    let vts = pair_types(&pairs, v1, v2, self.toks.as_ref());
                    let k = key_of(&pat);
                    let Some(vts) = vts else { continue };
                    if seen.contains(&k) { continue; }
                    seen.insert(k);
                    cands.push(Cand { kind: "fragment", pat, vts, t: s(&key.1), pair: None, fillers: (vec![], vec![]) });
                }
            }
        }
        let fl: Vec<J> = self.lib.learned.iter().filter(|e| st::is_func(e)).cloned().collect();
        for x in 0..fl.len() {
            for y in x + 1..fl.len() {
                let (e1, e2) = (&fl[x], &fl[y]);
                if e1.get("ret") != e2.get("ret") { continue; }
                let b1 = match self.normal(e1) { Ok(b) => b, Err(m) if m.starts_with("RecursionError") => continue, Err(m) => return Err(m) };
                let b2 = match self.normal(e2) { Ok(b) => b, Err(m) if m.starts_with("RecursionError") => continue, Err(m) => return Err(m) };
                let (p1, p2) = (gl(e1, "params"), gl(e2, "params"));
                let Some((pat, pairs)) = self.lgg(&canon(&b1), &canon(&b2), &htypes(&p1), &htypes(&p2)) else { continue };
                if structural_size(&pat) < FRAG_MIN { continue; }
                if let Some(vts) = pair_types(&pairs, &p1, &p2, self.toks.as_ref()) {
                    cands.push(Cand { kind: "merge", pat, vts, t: e1.get("ret").cloned().unwrap_or(J::Null), pair: Some((tokn(e1), tokn(e2))),
                                      fillers: (pairs.iter().map(|p| p.0.clone()).collect(), pairs.iter().map(|p| p.1.clone()).collect()) });
                }
            }
        }
        Ok(cands)
    }

    /// `_apply(lib, cand, check)`.
    fn apply(&self, lib: &mut Lib, c: &Cand, check: bool) -> R<Option<String>> {
        let before = if check { Some(lib.copy()) } else { None };
        let i = lib.next_id;
        lib.next_id += 1;
        let tok = format!("t_a{i:04}");
        let mut ent = J::Dict(vec![(s("id"), s(&format!("a{i:04}"))), (s("token"), s(&tok)), (s("provenance"), s("acquired")), (s("kind"), s("func")),
            (s("params"), st::strs(&c.vts)), (s("ret"), c.t.clone()), (s("body_tree"), c.pat.clone()), (s("body"), s(&c.pat.repr())), (s("origin"), s(c.kind))]);
        let domain = J::Dict(vec![(s("params"), st::strs(&c.vts)), (s("ret"), c.t.clone())]);
        if c.kind == "merge" {
            let (t1, t2) = c.pair.clone().unwrap();
            let e1 = lib.get_tok(&t1).ok_or_else(|| format!("KeyError: '{t1}'"))?;
            let e2 = lib.get_tok(&t2).ok_or_else(|| format!("KeyError: '{t2}'"))?;
            let repl: Vec<(String, Vec<J>)> = vec![(t1.clone(), c.fillers.0.clone()), (t2.clone(), c.fillers.1.clone())];
            let sets = |k: &str| { let mut v: Vec<J> = Vec::new(); for x in its(req(&e1, k).unwrap_or(&J::Null)).iter().chain(its(req(&e2, k).unwrap_or(&J::Null))) { if !st::contains(&v, x) { v.push(x.clone()); } } sorted(v) };
            let mut sess: Vec<J> = Vec::new();
            for x in e1.get("sessions").map(its).unwrap_or(&[]).iter().chain(e2.get("sessions").map(its).unwrap_or(&[])) { let y = s(&x.py_str()); if !st::contains(&sess, &y) { sess.push(y); } }
            let mut df: Vec<J> = Vec::new();
            for x in e1.get("derived_from").map(its).unwrap_or(&[]).iter().chain(e2.get("derived_from").map(its).unwrap_or(&[])) { if !st::contains(&df, x) { df.push(x.clone()); } }
            let r1 = e1.get("role").cloned().unwrap_or(J::dict());
            let r2 = e2.get("role").cloned().unwrap_or(J::dict());
            let uni = |k: &str| -> R<J> { Ok(union(req(&r1, k)?, req(&r2, k)?)) };
            let rel = merge_rel(&e1, &e2, &repl);
            let tc = e1.get("scope").and_then(|x| x.get("truth_condition")).cloned().unwrap_or(J::Null);
            for (k, v) in [("name", s(&format!("merge of {} and {}", e1.get("name").map_or("None".into(), J::py_str), e2.get("name").map_or("None".into(), J::py_str)))),
                           ("sources", J::List(sets("sources"))), ("sessions", J::List(sorted(sess))), ("derived_from", J::List(sorted(df))),
                           ("merged_from", J::List(vec![s(&t1), s(&t2)])), ("use_worlds", J::List(sets("use_worlds"))),
                           ("learned", J::Dict(vec![(s("by"), s("merge")), (s("of"), J::List(vec![e1.get("learned").cloned().unwrap_or(J::Null), e2.get("learned").cloned().unwrap_or(J::Null)]))])),
                           ("role", J::Dict(vec![(s("edges"), uni("edges")?), (s("goal_types"), uni("goal_types")?)])), ("reliability", rel),
                           ("scope", J::Dict(vec![(s("domain"), domain.clone()), (s("truth_condition"), tc)]))] {
                ent.set(k, v);
            }
            let n = its(ent.get("use_worlds").unwrap()).len() as i64;
            ent.set("uses", J::Int(n));
            st::finish(&mut ent)?;
            carry_natural(&mut ent, &e1, &repl[0].1);
            carry_natural(&mut ent, &e2, &repl[1].1);
            lib.learned.retain(|e| { let t = tokn(e); t != t1 && t != t2 });
            for e in lib.learned.iter_mut() {
                let nb = replace_refs(e.get("body_tree").unwrap(), &repl, &tok);
                e.set("body", s(&nb.repr()));
                e.set("body_tree", nb);
            }
            for r in lib.corpus.iter_mut() {
                let np = replace_refs(r.get("program").unwrap(), &repl, &tok);
                r.set("program", np);
            }
            lib.learned.push(ent);
        } else {
            let n = c.vts.len();
            let mut srcs: Vec<J> = Vec::new();
            let mut uw: Vec<J> = Vec::new();
            let addu = |v: &mut Vec<J>, x: J| if !st::contains(v, &x) { v.push(x) };
            for k in 0..lib.learned.len() {
                let (new, cnt) = rewrite(lib.learned[k].get("body_tree").unwrap(), &tok, &c.pat, n);
                if cnt > 0 {
                    for w in lib.tsources(&lib.learned[k]) { addu(&mut srcs, s(&w)); }
                    for w in lib.learned[k].get("use_worlds").map(its).unwrap_or(&[]).to_vec() { addu(&mut uw, w); }
                    let e = &mut lib.learned[k];
                    e.set("body", s(&new.repr()));
                    e.set("body_tree", new);
                    let df = union(e.get("derived_from").unwrap_or(&J::list()), &J::List(vec![s(&tok)]));
                    e.set("derived_from", df);
                }
            }
            for r in lib.corpus.iter_mut() {
                let (new, cnt) = rewrite(r.get("program").unwrap(), &tok, &c.pat, n);
                if cnt > 0 {
                    r.set("program", new);
                    addu(&mut srcs, r.get("world").cloned().unwrap_or(J::Null));
                }
            }
            if srcs.len() < 2 { return Ok(None); }
            let srcs = sorted(srcs);
            let mut all = uw;
            for x in &srcs { addu(&mut all, x.clone()); }
            for (k, v) in [("name", s(&format!("fragment {}", st::prefix(&show(&c.pat), 60)))), ("sources", J::List(srcs.clone())), ("use_worlds", J::List(sorted(all))),
                           ("learned", J::Dict(vec![(s("by"), s("fragment"))])), ("reliability", J::Dict(vec![(s("worlds"), J::List(srcs.clone()))])),
                           ("scope", J::Dict(vec![(s("domain"), domain.clone()), (s("truth_condition"), s("an instantiation of this fragment reproduces the current world's evidence, including probes chosen to separate it from the alternatives"))]))] {
                ent.set(k, v);
            }
            let n = its(ent.get("use_worlds").unwrap()).len() as i64;
            ent.set("uses", J::Int(n));
            st::finish(&mut ent)?;
            lib.learned.push(ent);
        }
        absorb_aliases(lib)?;
        if let Some(b) = before {
            if !self.outputs_kept(lib, &b) { return Ok(None); }
        }
        Ok(Some(tok))
    }

    fn outputs_kept(&self, lib: &Lib, before: &Lib) -> bool {
        let mut old: Vec<(String, J)> = Vec::new();
        for r in &before.corpus {
            let k = J::Tuple(vec![r.get("world").cloned().unwrap_or(J::Null), r.get("run_index").cloned().unwrap_or(J::Null)]).repr();
            match old.iter_mut().find(|(a, _)| *a == k) { Some(e) => e.1 = r.clone(), None => old.push((k, r.clone())) }
        }
        let el = self.elib();
        for r in &lib.corpus {
            if r.get("machine").is_some_and(J::truthy) || !r.get("inputs").is_some_and(J::truthy) { continue; }
            let k = J::Tuple(vec![r.get("world").cloned().unwrap_or(J::Null), r.get("run_index").cloned().unwrap_or(J::Null)]).repr();
            let Some((_, o)) = old.iter().find(|(a, _)| *a == k) else { continue };
            if eval_prog(el, r.get("program").unwrap(), r, lib) != eval_prog(el, o.get("program").unwrap(), o, before) { return false; }
        }
        true
    }
}

fn eval_prog(el: &super::library::Library, prog: &J, rec: &J, lib: &Lib) -> Option<Vec<Option<J>>> {
    let mut acq: HashMap<String, J> = HashMap::new();
    for e in lib.entries() {
        let t = tokn(&e);
        if gs(&e, "provenance") == Some("acquired") { acq.insert(t, e.get("body_tree").unwrap().clone()); } else { acq.remove(&t); }
    }
    let full = st::expand(prog, &acq).ok()?;
    let names: Vec<String> = rec.get("vtypes").map(|v| v.keys().into_iter().map(str::to_string).collect()).unwrap_or_default();
    let mut out = Vec::new();
    for x in rec.get("inputs").map(its).unwrap_or(&[]) {
        let en = super::provisional::input_env(x);
        let env: Vec<(String, Option<J>)> = names.iter().map(|k| (k.clone(), en.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone()))).collect();
        out.push(st::evaluate(el, &full, &env));
    }
    Some(out)
}

/// Python `sorted` of strs (other values ordered by repr).
fn sorted(mut v: Vec<J>) -> Vec<J> {
    v.sort_by(|a, b| match (a, b) { (J::Str(x), J::Str(y)) => x.cmp(y), _ => a.repr().cmp(&b.repr()) });
    v
}

/// `_union(a, b)`.
pub fn union(a: &J, b: &J) -> J {
    let mut out: Vec<J> = its(a).to_vec();
    for x in its(b) { if !st::contains(&out, x) { out.push(x.clone()); } }
    J::List(out)
}

/// `_carry_natural(target, e, args)`.
pub fn carry_natural(target: &mut J, e: &J, args: &[J]) {
    let enat = e.get("role").filter(|r| r.truthy()).and_then(|r| r.get("natural")).filter(|n| n.truthy()).cloned().unwrap_or(J::dict());
    let nat = target.setdefault("role", J::dict()).setdefault("natural", J::dict());
    for (j, a) in args.iter().enumerate() {
        let key = j.to_string();
        let vals = nat.setdefault(&key, J::list()).items_mut().unwrap();
        if st::head(a) == "const" {
            let c = at(a, 1);
            if !st::contains(vals, c) { vals.push(c.clone()); }
        } else if st::head(a) == "var" && HOLES.contains(&at(a, 1).as_str().unwrap_or("")) {
            let hi = HOLES.iter().position(|h| Some(*h) == at(a, 1).as_str()).unwrap();
            for v in enat.get(&hi.to_string()).map(its).unwrap_or(&[]) { if !st::contains(vals, v) { vals.push(v.clone()); } }
        }
        if vals.is_empty() { nat.pop(&key); }
    }
}

/// `_replace_refs(tree, repl, e1, e2, newtok)`.
pub fn replace_refs(tree: &J, repl: &[(String, Vec<J>)], newtok: &str) -> J {
    if !st::is_tuple(tree) { return tree.clone(); }
    let h = st::head(tree);
    if let Some((_, fs)) = repl.iter().find(|(t, _)| t == h) {
        let args: Vec<J> = its(tree)[1..].iter().map(|a| replace_refs(a, repl, newtok)).collect();
        let m: Vec<(String, J)> = args.iter().enumerate().filter(|(i, _)| *i < 3).map(|(i, a)| (HOLES[i].to_string(), a.clone())).collect();
        let mut o = vec![s(newtok)];
        for f in fs { o.push(subst(f, &m)); }
        return tup(o);
    }
    match h {
        "var" | "const" | "table" | "thresh" => tree.clone(),
        "lam" => tup(vec![s("lam"), replace_refs(at(tree, 1), repl, newtok)]),
        "scan_vis" => {
            let upd = match at(tree, 2) { J::Dict(d) => J::Dict(d.iter().map(|(a, row)| (a.clone(), tup(its(row).iter().map(|r| replace_refs(r, repl, newtok)).collect()))).collect()), o => o.clone() };
            tup(vec![s("scan_vis"), at(tree, 1).clone(), upd])
        }
        "scan_hid" => {
            let nx = replace_refs(at(tree, 2), repl, newtok);
            let out = if at(tree, 3).is_null() { J::Null } else { replace_refs(at(tree, 3), repl, newtok) };
            tup(vec![s("scan_hid"), at(tree, 1).clone(), nx, out, at(tree, 4).clone(), at(tree, 5).clone()])
        }
        _ => {
            let v = its(tree);
            let mut o = vec![v[0].clone()];
            for a in &v[1..] { o.push(replace_refs(a, repl, newtok)); }
            tup(o)
        }
    }
}

/// `_absorb_aliases(lib)`.
pub fn absorb_aliases(lib: &mut Lib) -> R<()> {
    loop {
        let mut hit: Option<(usize, usize)> = None;
        for (ei, e) in lib.learned.iter().enumerate() {
            let b = e.get("body_tree").unwrap();
            let h = st::head(b);
            if !st::is_func(e) || !st::is_token(h) { continue; }
            let Some(l) = lib.lookup(h) else { continue };
            if !its(b)[1..].iter().all(|a| st::is_tuple(a) && matches!(st::head(a), "var" | "const")) { continue; }
            let target = lib.get(l);
            if gs(&target, "provenance") != Some("acquired") || tokn(&target) == tokn(e) { continue; }
            let Loc::Learned(ti) = l else { continue };
            hit = Some((ei, ti));
            break;
        }
        let Some((ei, ti)) = hit else { return Ok(()) };
        let e = lib.learned[ei].clone();
        let b = e.get("body_tree").unwrap().clone();
        let ttok = tokn(&lib.learned[ti]);
        let repl = vec![(tokn(&e), its(&b)[1..].to_vec())];
        for (k, o) in lib.learned.iter_mut().enumerate() {
            if k == ei { continue; }
            let nb = replace_refs(o.get("body_tree").unwrap(), &repl, &ttok);
            o.set("body", s(&nb.repr()));
            o.set("body_tree", nb);
        }
        for r in lib.corpus.iter_mut() {
            let np = replace_refs(r.get("program").unwrap(), &repl, &ttok);
            r.set("program", np);
        }
        let t = &mut lib.learned[ti];
        let set_union = |a: &J, b: &J| { let mut v: Vec<J> = Vec::new(); for x in its(a).iter().chain(its(b)) { if !st::contains(&v, x) { v.push(x.clone()); } } J::List(sorted(v)) };
        let uw = set_union(req(t, "use_worlds")?, req(&e, "use_worlds")?);
        let n = its(&uw).len() as i64;
        t.set("use_worlds", uw);
        t.set("uses", J::Int(n));
        let sr = set_union(req(t, "sources")?, req(&e, "sources")?);
        t.set("sources", sr);
        t.setdefault("absorbed", J::list()).items_mut().ok_or("AttributeError: absorbed")?.push(s(&tokn(&e)));
        carry_natural(t, &e, &its(&b)[1..]);
        let rel = t.setdefault("reliability", J::dict());
        rel.setdefault("from", J::dict()).set(&tokn(&e), e.get("reliability").cloned().unwrap_or(J::Null));
        let er = e.get("role").cloned().unwrap_or(J::dict());
        let role = t.get_mut("role").ok_or("KeyError: 'role'")?;
        let gt = union(req(role, "goal_types")?, req(&er, "goal_types")?);
        role.set("goal_types", gt);
        let ed = union(req(role, "edges")?, req(&er, "edges")?);
        role.set("edges", ed);
        lib.learned.remove(ei);
    }
}

fn merge_rel(e1: &J, e2: &J, repl: &[(String, Vec<J>)]) -> J {
    let r1 = e1.get("reliability").cloned().unwrap_or(J::dict());
    let r2 = e2.get("reliability").cloned().unwrap_or(J::dict());
    let mut ws: Vec<J> = Vec::new();
    for x in r1.get("worlds").filter(|w| w.truthy()).map(its).unwrap_or(&[]).iter().chain(r2.get("worlds").filter(|w| w.truthy()).map(its).unwrap_or(&[])) {
        if !st::contains(&ws, x) { ws.push(x.clone()); }
    }
    let conf = |r: &J| r.get("confirmations").filter(|c| c.truthy()).cloned().unwrap_or(J::Int(0));
    J::Dict(vec![
        (s("worlds"), J::List(sorted(ws))),
        (s("confirmations"), st::num_add(&conf(&r1), &conf(&r2)).unwrap_or(J::Null)),
        (s("from"), J::Dict(vec![(s(&tokn(e1)), r1.get("verified_range").cloned().unwrap_or(J::Null)), (s(&tokn(e2)), r2.get("verified_range").cloned().unwrap_or(J::Null))])),
        (s("fillers"), J::Dict(repl.iter().map(|(k, v)| (s(k), J::List(v.iter().map(|f| s(&show(f))).collect()))).collect())),
    ])
}

/// `_goal_type(sol)`.
pub fn goal_type(sol: &J) -> J {
    let mut ts: Vec<String> = sol.get("vtypes").map(|v| match v { J::Dict(d) => d.iter().map(|(_, t)| t.py_str()).collect(), _ => vec![] }).unwrap_or_default();
    ts.sort();
    ts.dedup();
    J::List(vec![st::strs(&ts), sol.get("out_type").cloned().unwrap_or(J::Null), sol.get("shape").cloned().unwrap_or(J::Null)])
}

fn seq_lens(sol: &J) -> J {
    let lens: Vec<i64> = sol.get("inputs").map(its).unwrap_or(&[]).iter().filter_map(|x| match x { J::List(l) => Some(l.len() as i64), J::Str(t) => Some(t.chars().count() as i64), _ => None }).collect();
    if lens.is_empty() { J::Null } else { J::List(vec![J::Int(*lens.iter().min().unwrap()), J::Int(*lens.iter().max().unwrap())]) }
}

/// `_scope_and_reliability(ent, sol, var_order)`.
pub fn scope_and_reliability(ent: &mut J, sol: &J, var_order: &[String]) -> R<()> {
    let envs: Vec<Vec<(String, J)>> = its(req(sol, "inputs")?).iter().map(super::provisional::input_env).collect();
    let params = gl(ent, "params");
    let mut rng = J::dict();
    for (i, v) in var_order.iter().enumerate() {
        let vals: Vec<J> = envs.iter().filter_map(|en| en.iter().find(|(a, _)| a == v).map(|(_, x)| x.clone())).filter(|x| !x.is_null()).collect();
        let t = params.get(i).cloned().ok_or("IndexError: list index out of range")?;
        let n = J::Int(vals.len() as i64);
        let r = if t == "int" && !vals.is_empty() {
            let is: Vec<i64> = vals.iter().filter_map(J::as_i64).collect();
            J::Dict(vec![(s("type"), s(&t)), (s("min"), J::Int(*is.iter().min().unwrap())), (s("max"), J::Int(*is.iter().max().unwrap())), (s("n"), n)])
        } else if matches!(t.as_str(), "str" | "lint" | "lstr") && !vals.is_empty() {
            let lens: Vec<i64> = vals.iter().map(|x| match x { J::Str(q) => q.chars().count() as i64, o => its(o).len() as i64 }).collect();
            J::Dict(vec![(s("type"), s(&t)), (s("min_len"), J::Int(*lens.iter().min().unwrap())), (s("max_len"), J::Int(*lens.iter().max().unwrap())), (s("n"), n)])
        } else {
            J::Dict(vec![(s("type"), s(&t)), (s("n"), n)])
        };
        rng.set(HOLES[i], r);
    }
    let note = if req(sol, "expr")?.repr().contains("thresh") { s("fitted threshold set at the prior mode") } else { J::Null };
    ent.set("reliability", J::Dict(vec![(s("verified_range"), rng), (s("worlds"), J::List(vec![sol.get("world").cloned().unwrap_or(J::Null)])),
        (s("confirmations"), sol.get("confirmations").cloned().unwrap_or(J::Int(0))), (s("note"), note)]));
    ent.set("scope", J::Dict(vec![(s("domain"), J::Dict(vec![(s("params"), st::strs(&params)), (s("ret"), ent.get("ret").cloned().unwrap_or(J::Null))])),
        (s("truth_condition"), s("an instantiation of this program reproduces the current world's evidence, including probes chosen to separate it from the alternatives"))]));
    Ok(())
}

#[cfg(test)]
mod m2_test_port {
    //! The checks of `m2_test.py` (8d905d46) that live in the store, provisional and abstraction
    //! modules, ported one for one (names as in Python). Reference files are vendored in
    //! tests/fixtures/disc/ (`fixture_library.json` is `m2_library.load_fixture()` as `to_json`
    //! dicts, written by the Python reference; Rust cannot execute `m2_fixtures/fixture_library.py`).
    use super::*;
    use crate::disc::provisional as mp;
    use crate::disc::store::{loads_tree, probe_table};

    fn t(x: &str) -> J { loads_tree(&s(x)).unwrap() }
    fn fixture(name: &str) -> String {
        let p = format!("{}/tests/fixtures/disc/{name}", env!("CARGO_MANIFEST_DIR"));
        assert!(std::path::Path::new(&p).exists(), "vendored fixture {p} is missing");
        p
    }
    fn tri(k: i64) -> J { t(&format!("('ite_i', ('eq_i', ('mod', ('var', 'x'), ('const', 3)), ('const', 0)), ('div', ('var', 'x'), ('const', 3)), ('add', ('var', 'x'), ('const', {k})))")) }
    fn sol(expr: J, world: &str, ty: &str, inputs: Option<Vec<J>>) -> J {
        J::Dict(vec![(s("expr"), expr), (s("vtypes"), J::Dict(vec![(s("x"), s(ty))])), (s("shape"), s("func")), (s("out_type"), s(ty)), (s("world"), s(world)),
                     (s("inputs"), J::List(inputs.unwrap_or_else(|| (-5..25).map(J::Int).collect())))])
    }
    fn with(mut d: J, k: &str, v: J) -> J { d.set(k, v); d }
    fn meta(w: &str, i: i64) -> J { J::Dict(vec![(s("world"), s(w)), (s("run_index"), J::Int(i))]) }
    fn admit(lib: &mut Lib, sl: &J, w: &str, i: i64, prov: bool) -> Vec<String> { Admitter::new(lib).admit(sl, &meta(w, i), prov).unwrap() }
    fn words() -> Vec<J> { ["apple", "stone", "i", "by"].iter().map(|w| s(w)).collect() }
    fn claim(lib: &mut Lib) {
        for e in lib.learned.iter_mut() {
            if gs(e, "status") != Some("verified") || !e.get("promoted").is_some_and(J::truthy) {
                e.set("status", s("verified"));
                e.set("promoted", J::Dict(vec![(s("world"), s("wZ"))]));
            }
        }
        Admitter::new(lib).compress().unwrap();
    }
    fn toks(lib: &Lib) -> Vec<String> { lib.learned.iter().map(tokn).collect() }
    fn ent<'a>(lib: &'a Lib, tk: &str) -> &'a J { lib.learned.iter().find(|e| gs(e, "token") == Some(tk)).unwrap() }
    fn num(e: &J, k: &str) -> f64 { e.get(k).and_then(J::as_f64).unwrap_or(0.0) }
    fn wt(lib: &Lib, tk: &str) -> f64 { lib.weights().unwrap().into_iter().find(|(a, _)| a == tk).unwrap().1.as_f64().unwrap() }

    #[allow(clippy::too_many_arguments)]
    fn ev(tok: &str, ok: bool, pred: &str, y: Option<&str>, rp: &[&str], sub: &[&str], ran: bool, committed: bool, bits: f64, sep_w: f64) -> J {
        let outcome = if ok && y.is_none() { pred.to_string() } else { y.unwrap_or("0").to_string() };
        J::Dict(vec![(s("token"), s(tok)), (s("input"), s("7")), (s("pred"), s(pred)), (s("outcome"), s(&outcome)), (s("ok"), J::Bool(ok)),
            (s("ran"), J::Bool(ran)), (s("committed"), J::Bool(committed)), (s("rival_preds"), J::List(rp.iter().map(|x| s(x)).collect())),
            (s("sub_differ"), J::List(sub.iter().map(|x| s(x)).collect())), (s("bits"), J::Float(bits)),
            (s("args"), J::List(vec![J::Dict(vec![(s("h0"), J::Int(7))])])), (s("sep_w"), J::Float(sep_w))])
    }
    fn evd(tok: &str) -> J { ev(tok, true, "11", None, &[], &[], true, true, 7.0, 0.999) }
    fn upd(lib: &mut Lib, evs: Vec<J>, world: &str, ri: i64) -> Vec<J> {
        mp::update(lib, &J::Dict(vec![(s("prov_evidence"), J::List(evs))]), world, ri).unwrap()
    }
    fn prov_lib() -> (Lib, String, String) {
        let mut lib = Lib::empty_base();
        let t1 = admit(&mut lib, &with(sol(tri(4), "wA", "int", None), "rivals", J::List(vec![tri(5)])), "wA", 0, true);
        let wrong = t("('ite_i', ('le', ('var', 'x'), ('const', 9)), ('div', ('var', 'x'), ('const', 3)), ('add', ('var', 'x'), ('const', 4)))");
        let t2 = admit(&mut lib, &with(sol(wrong, "wB", "int", None), "rivals", J::list()), "wB", 1, true);
        assert!(t1.len() == 1 && t2.len() == 1);
        (lib, t1[0].clone(), t2[0].clone())
    }

    #[test]
    fn test_registry_clean() {
        let lib = Lib::load_base_json(&fixture("fixture_library.json"), "fixture").unwrap();
        let (l, st) = lib.install().unwrap();
        assert_eq!(st.tokens.len(), lib.func_entries().len(), "tokens registered during a solve");
        let v = st::evaluate(&l, &t("('t_f0001', ('const', 7))"), &[]);
        assert_eq!(v, Some(J::Int(49)), "token evaluates (square 7)");
        // no global registry: outside an installed library the token is unknown
        assert_eq!(st::evaluate(lib.base.bare(), &t("('t_f0001', ('const', 7))"), &[]), None, "registry restored after the solve");
    }

    #[test]
    fn test_admission_and_merges() {
        let mut lib = Lib::empty_base();
        admit(&mut lib, &sol(tri(4), "wA", "int", None), "wA", 0, false);
        let alt = t("('ite_i', ('le', ('mod', ('var', 'x'), ('const', 3)), ('const', 0)), ('div', ('var', 'x'), ('const', 3)), ('add', ('var', 'x'), ('const', 2)))");
        admit(&mut lib, &sol(alt, "wB", "int", None), "wB", 1, false);
        assert_eq!(lib.learned.len(), 2, "R3: entries verified in-world only (legacy) do not merge");
        claim(&mut lib);
        assert!(lib.learned.len() == 1 && gl(&lib.learned[0], "params").len() == 2, "two sources merge into one parameterised entry");
        let e = &lib.learned[0];
        let srcs: HashSet<String> = gl(e, "sources").into_iter().collect();
        assert!(srcs == ["wA", "wB"].iter().map(|x| x.to_string()).collect() && e.get("uses") == Some(&J::Int(2)), "merged entry keeps both sources");
        let progs: Vec<String> = lib.corpus.iter().map(|r| show(r.get("program").unwrap())).collect();
        assert!(progs.iter().any(|p| p.contains("2)")) && progs.iter().any(|p| p.contains("4)")), "corpus rewritten with fillers {progs:?}");
        let tok = tokn(&lib.learned[0]);
        let pig = t("('ite_s', ('vowel', ('var', 'x')), ('cat', ('var', 'x'), ('const', 'way')), ('cat', ('tailc', ('var', 'x')), ('cat', ('headc', ('var', 'x')), ('const', 'ay'))))");
        admit(&mut lib, &sol(pig, "wC", "str", Some(words())), "wC", 2, false);
        let t2 = toks(&lib).into_iter().find(|x| *x != tok).unwrap();
        let rf = t(&format!("('ite_s', ('vowel', ('var', 'x')), ('cat', ('var', 'x'), ('const', 'yay')), ('{t2}', ('var', 'x')))"));
        admit(&mut lib, &sol(rf, "wD", "str", Some(words())), "wD", 3, false);
        claim(&mut lib);
        let strs: Vec<&J> = lib.learned.iter().filter(|e| gs(e, "ret") == Some("str")).collect();
        assert!(strs.len() == 1 && gl(strs[0], "params").len() == 2, "refinement of an entry (exception branch) merges by context simplification");
        let mut small = Lib::empty_base();
        admit(&mut small, &sol(t("('add', ('var', 'x'), ('const', 4))"), "wE", "int", None), "wE", 0, false);
        assert!(small.learned.is_empty(), "a program of fewer than 4 nodes adds no entry");
    }

    #[test]
    fn test_leakage_and_arms() {
        let mut lib = Lib::load_base_json(&fixture("fixture_library.json"), "fixture").unwrap();
        admit(&mut lib, &sol(tri(4), "wA", "int", None), "wA", 0, false);
        admit(&mut lib, &sol(t("('mul', ('add', ('var', 'x'), ('const', 1)), ('add', ('var', 'x'), ('const', 1)))"), "wB", "int", None), "wB", 1, false);
        let tk = toks(&lib);
        let v = lib.view_excluding("wA").unwrap();
        assert!(v.learned.iter().all(|e| !gl(e, "sources").contains(&"wA".to_string())) && v.learned.len() == lib.learned.len() - 1, "a world's own entries are excluded from its search");
        let d = lib.without(&tk[0]).unwrap();
        let (w_all, w_del) = (lib.weights().unwrap(), d.weights().unwrap());
        assert!(!w_del.iter().any(|(a, _)| *a == tk[0]) && w_del.len() == w_all.len() - 1, "deletion removes the token and renormalises");
        assert_ne!(d.hash().unwrap(), lib.hash().unwrap(), "deletion changes the library hash");
        let dec = lib.with_decoys(3).unwrap();
        assert!(dec.learned.len() == lib.learned.len() && lib.learned.iter().zip(&dec.learned).all(|(a, b)| a.get("params") == b.get("params") && a.get("ret") == b.get("ret"))
            && lib.learned.iter().zip(&dec.learned).all(|(a, b)| (wt(&dec, &tokn(b)) - wt(&lib, &tokn(a))).abs() < 1e-9), "decoys: same number, signatures and weights");
        let bare = lib.base.bare();
        assert!(lib.learned.iter().zip(&dec.learned).all(|(a, b)| probe_table(bare, a).unwrap() != probe_table(bare, b).unwrap()), "decoys differ in behaviour from the entries they replace");
        assert!(dec.base.entries.borrow().iter().all(|e| gs(e, "provenance") == Some("base:fixture")), "base entries are never acquired or decoyed");
    }

    #[test]
    fn test_starter_adapter() {
        let ents = st::starter_entries(&fixture("starter.jsonl")).unwrap();
        assert!(!ents.is_empty() && ents.iter().all(|e| gs(e, "provenance") == Some("base:starter")), "starter loads as base:starter vocabulary");
        let l = crate::disc::library::Library::load(&fixture("starter.jsonl"), None).unwrap();
        assert!(l.report.self_test_failed.is_empty(), "starter self-tests pass through the tokens");
        assert_eq!(ents.len(), 604);
    }

    #[test]
    fn test_l1_design_s() {
        let (mut lib, t1, t2) = prov_lib();
        assert!(lib.corpus.is_empty() && lib.learned.iter().all(|e| gs(e, "status") == Some("provisional"))
            && its(lib.learned[0].get("rivals").unwrap()).len() > 0 && its(lib.learned[0].get("contexts").unwrap()).len() > 0,
            "admission is provisional by default: entries hold rivals and a ledger, no corpus record");
        assert!((wt(&lib, &t1) - 2f64.powi(-4) * lib.prior.get("w0").unwrap().as_f64().unwrap()).abs() < 1e-12, "provisional entries carry the 4-bit prior penalty");
        upd(&mut lib, vec![ev(&t1, true, "11", None, &["12"], &["g -> s"], true, true, 50.0, 0.999)], "wA", 0);
        assert!(gs(ent(&lib, &t1), "status") == Some("provisional") && num(ent(&lib, &t1), "evidence_bits") == 0.0, "no promotion on the source world's evidence");
        upd(&mut lib, vec![ev(&t1, true, "11", None, &["12"], &["g"], false, true, 7.0, 0.999), ev(&t1, true, "11", None, &["12"], &[], true, false, 7.0, 0.999),
                           ev(&t1, true, "11", None, &["11"], &[], true, true, 9.0, 0.999)], "wC", 0);
        assert!(num(ent(&lib, &t1), "evidence_bits") == 0.0 && gs(ent(&lib, &t1), "status") == Some("provisional"),
            "no credit where the entry did not run, where the prediction was not committed, or where nothing disagreed");
        upd(&mut lib, (0..6).map(|_| ev(&t2, true, "11", None, &[], &[], true, true, 9.0, 0.999)).collect(), "wD", 0);
        assert!(gs(ent(&lib, &t2), "status") == Some("provisional") && num(ent(&lib, &t2), "evidence_bits") == 0.0, "S4 (ii): undisputed correct predictions do not promote a wrong entry");
        upd(&mut lib, vec![ev(&t1, true, "11", None, &["12"], &[], true, true, 8.0, 0.999)], "wE", 0);
        upd(&mut lib, vec![ev(&t1, true, "11", None, &["13"], &[], true, true, 8.0, 0.999)], "wF", 0);
        let e1 = ent(&lib, &t1);
        assert!(gs(e1, "status") == Some("provisional") && num(e1, "evidence_bits") == 16.0 && its(e1.get("rivals").unwrap()).is_empty()
            && its(e1.get("falsified_rivals").unwrap()).len() == 1, "rival-separated bits over the bar without a severity success do not promote");
        let out = upd(&mut lib, vec![ev(&t1, true, "11", None, &[], &["g -> s"], true, true, 5.0, 0.999)], "wG", 0);
        let e1 = ent(&lib, &t1);
        assert!(gs(e1, "status") == Some("verified") && e1.get("promoted").unwrap().get("bar") == Some(&J::Float(13.0))
            && lib.corpus.iter().any(|r| gs(r, "world") == Some("wA")) && wt(&lib, &t1) >= 1.0,
            "S4 (i): a correct entry with rival-separating predictions and severity promotes {}", J::List(out).repr());
        // (iii)
        let (mut lib2, a1, a2) = prov_lib();
        let caller = t(&format!("('add', ('{a1}', ('var', 'x')), ('mul', ('var', 'x'), ('const', 2)))"));
        let c = admit(&mut lib2, &with(sol(caller, "wH", "int", None), "rivals", J::list()), "wH", 2, true);
        assert!(!c.is_empty() && gl(ent(&lib2, &c[0]), "provisional_callees") == [a1.clone()], "a program calling a provisional entry is provisional");
        upd(&mut lib2, vec![ev(&a1, false, "11", Some("12"), &[], &[], true, true, 7.0, 0.999)], "wI", 0);
        let left = toks(&lib2);
        assert!(!left.contains(&a1) && !left.contains(&c[0]) && left.contains(&a2), "S4 (iii): one committed failure removes the entry and the entries that call it");
        upd(&mut lib2, vec![ev(&a2, false, "11", Some("3"), &[], &[], true, false, 7.0, 0.999)], "wJ", 0);
        assert!(toks(&lib2).contains(&a2), "an uncommitted miss removes nothing");
        let (mut lib3, b1, b2) = prov_lib();
        for k in 0..mp::K_USES {
            mp::update(&mut lib3, &J::Dict(vec![(s("prov_evidence"), J::list()), (s("provisional_used"), J::List(vec![s(&b1)]))]), &format!("wu{k}"), 3 + k).unwrap();
        }
        assert!(!toks(&lib3).contains(&b1), "expiry after K_USES uses with no rival-separating evidence");
        for k in 0..(mp::N_IDLE - mp::K_USES) { upd(&mut lib3, vec![], &format!("wi{k}"), 0); }
        assert!(!toks(&lib3).contains(&b2), "retirement after N_IDLE worlds unused");
        let mut lib4 = Lib::empty_base();
        for k in 0..(mp::CAP as i64 + 2) {
            admit(&mut lib4, &with(sol(tri(k + 1), &format!("wc{k}"), "int", None), "rivals", J::list()), &format!("wc{k}"), k, true);
            mp::enforce_cap(&mut lib4).unwrap();
        }
        assert!(mp::under_test(&lib4).len() == mp::CAP && gl(&lib4.learned[0], "sources") == ["wc2"], "at most CAP provisional entries; the one unused for longest goes first");
        let mut lib5 = Lib::empty_base();
        admit(&mut lib5, &with(sol(tri(4), "wA", "int", None), "rivals", J::list()), "wA", 0, true);
        admit(&mut lib5, &sol(tri(7), "wB", "int", None), "wB", 1, false);
        assert!(lib5.learned.iter().filter(|e| gs(e, "status") == Some("provisional")).count() == 1
            && lib5.without_provisional().unwrap().unwrap().learned.len() == lib5.learned.len() - 1,
            "provisional entries take no part in compression and are hidden by the off switch");
        let _ = evd;
    }

    #[test]
    fn test_l1_round6() {
        // S4 (iv) and R1, with the prior weights of the entry and its 12 registered substitutes as the
        // Python reference computes them (m2_solve.body_weight, ported in m2.rs; values printed by
        // CPython for this library)
        let (mut lib, _t1, t2) = prov_lib();
        let we = 2.5825038379380463e-14;
        let ws = [2.5825038379380455e-13, 1.2912519189690227e-13, 8.60834612646012e-14, 6.456259594845114e-14, 5.1650076758760925e-14, 4.30417306323006e-14,
                  3.689291197054347e-14, 3.228129797422557e-14, 2.869448708820058e-14, 2.3477307617618606e-14, 5.199229888831929e-12, 4.595513389176046e-13];
        let preds = ["(le h0 0)", "(le h0 1)", "(le h0 2)", "(le h0 3)", "(le h0 4)", "(le h0 5)", "(le h0 6)", "(le h0 7)", "(le h0 8)", "(le h0 10)"];
        let w = (0..preds.len()).map(|j| mp::separation_weight(we, &ws, &[ws[j]])).fold(f64::MIN, f64::max);
        for k in 0..5 {
            let r: Vec<J> = (0..4).map(|i| {
                let j = (4 * k + i) % preds.len();
                ev(&t2, true, "11", None, &[], &[&format!("(le h0 9) -> {}", preds[j])], true, true, 7.0, mp::separation_weight(we, &ws, &[ws[j]]))
            }).collect();
            upd(&mut lib, r, &format!("wiv{k}"), 0);
        }
        let e2 = ent(&lib, &t2);
        let b = mp::bar(&lib);
        assert!(gs(e2, "status") == Some("provisional") && num(e2, "evidence_bits") < 1.0 && 1.0 < b && b <= 140.0 && 0.0 < w && w < 0.05,
            "S4 (iv): a wrong entry correct only where a cheap, unrelated substitute differs does not reach the bar");
        let l0 = &its(e2.get("ledger").unwrap())[0];
        assert!((num(l0, "bits") - 7f64.min(-(1.0 - num(l0, "sep_w")).log2())).abs() < 1e-3 && l0.get("m_bits") == Some(&J::Float(7.0)), "R1: credit is min(M, -log2(1 - w)) per separating prediction");
        let (mut lib3, _b1, b2) = prov_lib();
        upd(&mut lib3, vec![ev(&b2, false, "11", Some("3"), &[], &[], true, false, 7.0, 0.999), ev(&b2, false, "11", Some("3"), &[], &[], false, false, 7.0, 0.999)], "wR2", 0);
        let eb = ent(&lib3, &b2);
        let led = its(eb.get("ledger").unwrap());
        assert!(led.len() == 1 && led[0].get("committed") == Some(&J::Bool(false)) && led[0].get("blame") == Some(&J::Null) && num(eb, "failures") == 0.0,
            "R2: an uncommitted miss where the subterm ran is in the ledger without blame");
        let a = t("{'token': 't_x1', 'sources': ['wA']}");
        let b = t("{'token': 't_x2', 'sources': ['wA'], 'status': 'verified'}");
        let c = t("{'token': 't_x3', 'sources': ['wA'], 'status': 'verified', 'promoted': {'world': 'wA'}}");
        let d = t("{'token': 't_x4', 'sources': ['wA'], 'status': 'verified', 'promoted': {'world': 'wB'}}");
        let bs: HashSet<String> = ["t_s1".to_string()].into_iter().collect();
        assert!(!mp::claim_ok(Some(&a)) && !mp::claim_ok(Some(&b)) && !mp::claim_ok(Some(&c)) && mp::claim_ok(Some(&d))
            && mp::usable(&t("{'token': 't_s1'}"), &bs) && !mp::usable(&a, &bs) && !mp::usable(&b, &bs),
            "R3: status-less and legacy-verified entries are excluded from claims; a cross-world promotion counts");
        let mut lib6 = Lib::empty_base();
        admit(&mut lib6, &sol(tri(4), "wA", "int", None), "wA", 0, false);
        let mut e = lib6.learned[0].clone();
        e.set("token", s("t_nostatus"));
        e.set("status", J::Null);
        lib6.learned.push(e);
        // Python replaces _compress to record what it sees ([[]]); here: nothing is compressed and both stay
        let added = Admitter::new(&mut lib6).compress().unwrap();
        assert!(added.is_empty() && lib6.learned.len() == 2, "R3: compression sees neither a legacy-verified nor a status-less entry");
    }

    #[test]
    fn test_l1_round7() {
        let evw = |tok: &str, d: &[&str]| {
            let mut e = ev(tok, true, "11", None, &[], d, true, true, 7.0, d.len() as f64 / 4.0);
            e.set("sub_w", J::List(d.iter().map(|_| J::Float(1.0)).collect()));
            e.set("w_den", J::Float(4.0));
            e
        };
        let (mut lib, _t1, tok) = prov_lib();
        let (s1, s2) = ("(le h0 9) -> (le h0 3)", "(le h0 9) -> (even h0)");
        upd(&mut lib, vec![evw(&tok, &[s1]), evw(&tok, &[s1])], "wR7a", 0);
        let b1 = num(ent(&lib, &tok), "evidence_bits");
        upd(&mut lib, vec![evw(&tok, &[s1])], "wR7b", 0);
        let e = ent(&lib, &tok);
        let once = (b1 - 7f64.min(-(1.0 - 0.25f64).log2())).abs() < 1e-6 && num(e, "evidence_bits") == b1 && num(e, "separated") == 1.0;
        assert!(once && gl(e, "falsified_subs") == [s1], "R7: a substitute differing at two (and three) committed predictions is credited once");
        upd(&mut lib, vec![evw(&tok, &[s1, s2])], "wR7c", 0);
        let e = ent(&lib, &tok);
        let w: f64 = 1.0 / 3.0;
        assert!((num(e, "evidence_bits") - b1 - 7f64.min(-(1.0 - w).log2())).abs() < 1e-6 && gl(e, "falsified_subs") == [s1, s2],
            "R7: a row with a falsified and a fresh substitute is credited for the fresh one only");
    }

    #[test]
    fn test_l1_rule_parts_entry_ret() {
        assert!(entry_ret(&s("steps")) == s("lint") && entry_ret(&s("int")) == s("int"), "a per-step list world's entry returns lint");
    }

    #[test]
    fn test_l1_entry_return_types() {
        let mut lib = Lib::empty_base();
        admit(&mut lib, &sol(tri(4), "wA", "int", None), "wA", 0, false);
        let pig = t("('ite_s', ('vowel', ('var', 'x')), ('cat', ('var', 'x'), ('const', 'way')), ('cat', ('tailc', ('var', 'x')), ('cat', ('headc', ('var', 'x')), ('const', 'ay'))))");
        admit(&mut lib, &sol(pig, "wC", "str", Some(words())), "wC", 1, false);
        let steps = t("{'expr': ('rev_l', ('sort_l', ('drop_l', ('var', 'xs'), ('const', 1)))), 'vtypes': {'xs': 'lint'}, 'shape': 'func', 'out_type': 'steps', 'world': 'wS', 'inputs': [[3, 1, 2], [5, 4], [1, 2, 3, 4]], 'rivals': []}");
        admit(&mut lib, &steps, "wS", 2, false);
        let st2 = with(with(steps.clone(), "world", s("wT")), "expr", t("('sort_l', ('rev_l', ('take_l', ('var', 'xs'), ('const', 3))))"));
        admit(&mut lib, &st2, "wT", 3, true);
        let frozen = J::loads(&std::fs::read_to_string(fixture("m2_library_FROZEN.json")).unwrap()).unwrap();
        let mut stored: Vec<J> = lib.learned.clone();
        stored.extend(its(frozen.get("learned").unwrap()).iter().cloned());
        let bad: Vec<&J> = stored.iter().filter(|e| st::is_func(e) && (!gs(e, "ret").is_some_and(|r| VALUE_TYPES.contains(&r)) || gl(e, "params").iter().any(|p| !VALUE_TYPES.contains(&p.as_str())))).collect();
        assert!(bad.is_empty() && lib.learned.len() >= 3 && lib.learned.iter().any(|e| gs(e, "ret") == Some("lint")), "every stored entry returns a language value type (no 'steps')");
    }

    #[test]
    fn test_h6_closure() {
        let (mut lib, t1, _t2) = prov_lib();
        assert!(st::closure_violations(&lib).is_empty(), "H6 (3): a library built by admissions is closed under reference");
        upd(&mut lib, vec![ev(&t1, false, "11", Some("12"), &[], &[], true, true, 7.0, 0.999)], "wX", 2);
        assert!(!toks(&lib).contains(&t1) && lib.removed.get(&t1).and_then(|r| r.get("world")) == Some(&s("wX")), "H6: a committed failure removes the entry and records the removal");
        let n0 = lib.learned.len();
        let caller = t(&format!("('ite_i', ('eq_i', ('mod', ('var', 'x'), ('const', 3)), ('const', 0)), ('{t1}', ('var', 'x')), ('add', ('var', 'x'), ('const', 2)))"));
        let mut ad = Admitter::new(&mut lib);
        let got = ad.admit(&with(sol(caller.clone(), "wX", "int", None), "rivals", J::list()), &meta("wX", 2), true).unwrap();
        let refused = ad.refused.clone();
        assert!(got.is_empty() && lib.learned.len() == n0 && gl(&refused, "calls") == [t1.clone()]
            && gs(&refused, "cause") == Some(format!("calls {t1}, removed in this world (committed failure where its subterm ran)").as_str())
            && lib.log.iter().any(|m| m.contains("admission refused")), "H6 (1): a provisional program calling a token removed in this world is refused, with its cause");
        assert!(!lib.learned.iter().any(|e| gl(e, "sources").contains(&"wX".to_string())), "H6 (1): the removed body is never inlined");
        let got = admit(&mut lib, &sol(caller, "wY", "int", None), "wY", 3, false);
        assert!(got.is_empty() && lib.learned.len() == n0 && lib.corpus.is_empty(), "H6 (1): a verified program calling a removed token is refused too, in a later world");
        let mut ad = Admitter::new(&mut lib);
        ad.admit(&sol(t("('add', ('t_a0999', ('var', 'x')), ('const', 1))"), "wY", "int", None), &meta("wY", 3), true).unwrap();
        assert_eq!(gs(&ad.refused, "cause"), Some("calls t_a0999, absent from the library"), "H6 (1): a token never in the library is refused as absent");
        lib.learned[0].set("searchable", J::Bool(false));
        let t2 = tokn(&lib.learned[0]);
        let mut ad = Admitter::new(&mut lib);
        ad.admit(&with(sol(t(&format!("('add', ('{t2}', ('var', 'x')), ('mul', ('var', 'x'), ('const', 2)))")), "wZ", "int", None), "rivals", J::list()),
                 &J::Dict(vec![(s("world"), s("wZ"))]), true).unwrap();
        assert_eq!(gs(&ad.refused, "cause"), Some(format!("calls {t2}, non-searchable").as_str()), "H6 (1): a program calling a non-searchable entry is refused");
        // (2)
        let (mut lib2, a1, _a2) = prov_lib();
        let c = admit(&mut lib2, &with(sol(t(&format!("('add', ('{a1}', ('var', 'x')), ('mul', ('var', 'x'), ('const', 2)))")), "wH", "int", None), "rivals", J::list()), "wH", 2, true);
        upd(&mut lib2, vec![ev(&a1, false, "11", Some("12"), &[], &[], true, true, 7.0, 0.999)], "wI", 3);
        assert!(!c.is_empty() && !toks(&lib2).contains(&a1) && !toks(&lib2).contains(&c[0])
            && lib2.removed.get(&c[0]).and_then(|r| r.get("why")) == Some(&s(&format!("calls removed {a1}"))) && st::closure_violations(&lib2).is_empty(),
            "H6 (2): the removal cascades to callers and records why");
        // (3)
        let mut lib3 = lib2.copy();
        let mut e = J::Dict(vec![(s("id"), s("a0900")), (s("token"), s("t_a0900")), (s("provenance"), s("acquired")), (s("params"), J::List(vec![s("int")])),
                                 (s("ret"), s("int")), (s("body_tree"), t(&format!("('add', ('{a1}', ('var', 'h0')), ('const', 1))")))]);
        st::finish(&mut e).unwrap();
        lib3.learned.push(e);
        let v = st::closure_violations(&lib3);
        let k0 = st::closure_counts();
        let raised = st::assert_closed(&lib3, "test").is_err();
        let k1 = st::closure_counts();
        assert!(J::List(v).repr() == format!("[{{'entry': 't_a0900', 'calls': '{a1}', 'cause': 'removed in wI (committed failure where its subterm ran)'}}]")
            && raised && k1.0 == k0.0 + 1 && k1.1 == k0.1 + 1, "H6 (3): an entry calling a removed token is a closure violation; the check raises and is counted");
        lib3.learned.last_mut().unwrap().set("searchable", J::Bool(false));
        let mut e = J::Dict(vec![(s("id"), s("a0901")), (s("token"), s("t_a0901")), (s("provenance"), s("acquired")), (s("params"), J::List(vec![s("int")])),
                                 (s("ret"), s("int")), (s("body_tree"), t("('add', ('t_a0900', ('var', 'h0')), ('const', 1))"))]);
        st::finish(&mut e).unwrap();
        lib3.learned.push(e);
        assert!(st::closure_violations(&lib3).iter().any(|r| gs(r, "entry") == Some("t_a0901") && gs(r, "cause") == Some("non-searchable")), "H6 (3): a reference to a non-searchable entry is a violation");
    }
}
