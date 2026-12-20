//! The M2 library store (`m2_library.py` at m2v2 8d905d46, and the tree utilities of `m2_lang.py` it
//! needs), ported for phase 4 of the Rust discovery transition. Entries, corpus records and the
//! `removed` ledger are Python's dicts held as `pyj::J` values with their key order, ints and
//! floats, so that saved snapshots and `hash()` are bit-equal to Python (spec O14). Trees are `J`
//! tuples (Python `==` on them is `J`'s `==`). The installed language a solve sees
//! (`library::Library` plus `role::LibState`) is built afresh from the entries at every `install()`,
//! so no compiled node outlives a library change (spec O15).
//!
//! Python's module state is kept as module state here: the H6 closure counters (`closure()`).
//! Python's `PRIMS` registry, which some tree utilities consult for token signatures, is passed in
//! explicitly (`Toks`): outside a solve it holds the base primitives only, during compression the
//! base function entries too.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use sha2::{Digest, Sha256};

use super::interp::{eval, lam_kind, Env, Mode};
use super::lang::{sym, Arg, LamKind, Node, Prim, PRIMS};
use super::library;
use super::lit::Lit;
use super::pyj::{py_round, J};
use super::pyrt::Random;
use super::role::{LibState, Role};
use super::value::Value;

/// A Python exception as `"TypeName: message"`.
pub type R<T> = Result<T, String>;

pub const HOLES: [&str; 3] = ["h0", "h1", "h2"];
pub const MAX_HOLES: usize = 3;
pub const VALUE_TYPES: [&str; 5] = ["int", "bool", "str", "lint", "lstr"];
pub const PROV_WEIGHT_BITS: f64 = 4.0;
pub const COMMUTATIVE: [&str; 9] = ["add", "mul", "min2", "max2", "and", "or", "xor", "eq_i", "eq_s"];
pub const AC: [&str; 7] = ["add", "mul", "and", "or", "xor", "min2", "max2"];

// =========================================================================================== J helpers
pub fn tup(v: Vec<J>) -> J { J::Tuple(v) }
pub fn s(x: &str) -> J { J::str(x) }
pub fn var(n: &str) -> J { tup(vec![s("var"), s(n)]) }
pub fn cst(v: J) -> J { tup(vec![s("const"), v]) }
pub fn strs(v: &[String]) -> J { J::List(v.iter().map(|x| s(x)).collect()) }

/// The head of a tree node (`e[0]` when it is a str), or "".
pub fn head(e: &J) -> &str {
    match e { J::Tuple(v) => v.first().and_then(|h| h.as_str()).unwrap_or(""), _ => "" }
}
pub fn its(e: &J) -> &[J] { e.items().unwrap_or(&[]) }
fn at(e: &J, i: usize) -> &J { static N: J = J::Null; its(e).get(i).unwrap_or(&N) }
pub fn is_tuple(e: &J) -> bool { matches!(e, J::Tuple(_)) }
pub fn is_token(h: &str) -> bool { h.starts_with("t_") }
pub fn gs<'a>(e: &'a J, k: &str) -> Option<&'a str> { e.get(k).and_then(|v| v.as_str()) }
/// `e.get(k, [])` as strs (non-str items by `str()`).
pub fn gl(e: &J, k: &str) -> Vec<String> { e.get(k).map(|v| its(v).iter().map(J::py_str).collect()).unwrap_or_default() }
pub fn contains(l: &[J], x: &J) -> bool { l.iter().any(|y| y == x) }

/// Python arithmetic on numbers (int + int stays int).
pub fn num_add(a: &J, b: &J) -> R<J> {
    match (a, b) {
        (J::Int(_) | J::Bool(_), J::Int(_) | J::Bool(_)) => Ok(J::Int(a.as_i64().unwrap() + b.as_i64().unwrap())),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => Ok(J::Float(x + y)),
            _ => Err(format!("TypeError: unsupported operand type(s) for +: {} and {}", a.repr(), b.repr())),
        },
    }
}
pub fn num_mul(a: &J, b: &J) -> R<J> {
    match (a, b) {
        (J::Int(_) | J::Bool(_), J::Int(_) | J::Bool(_)) => Ok(J::Int(a.as_i64().unwrap() * b.as_i64().unwrap())),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => Ok(J::Float(x * y)),
            _ => Err(format!("TypeError: unsupported operand type(s) for *: {} and {}", a.repr(), b.repr())),
        },
    }
}
/// `round(x, n)`: an int stays the int, a float is rounded.
pub fn round_j(x: &J, n: usize) -> J {
    match x { J::Float(f) => J::Float(py_round(*f, n)), o => o.clone() }
}

// =========================================================================================== closure counters
thread_local! {
    static CLOSURE: Cell<(i64, i64)> = const { Cell::new((0, 0)) };
}
/// `MLB.CLOSURE` as `{"checks", "violations"}`.
pub fn closure() -> J {
    let (c, v) = CLOSURE.with(|x| x.get());
    J::Dict(vec![(s("checks"), J::Int(c)), (s("violations"), J::Int(v))])
}
pub fn closure_counts() -> (i64, i64) { CLOSURE.with(|x| x.get()) }
pub fn closure_reset() { CLOSURE.with(|x| x.set((0, 0))) }

// =========================================================================================== trees (m2_lang)
/// The bound variable names of a base primitive's lambda argument `i` (tokens take no lambdas).
pub fn lam_names(h: &str, i: usize) -> Option<&'static [&'static str]> {
    let p = Prim::by_name(h)?;
    Some(match lam_kind(p, i)? {
        LamKind::Fu | LamKind::Fp => &["v"],
        LamKind::Fb => &["s", "a"],
        LamKind::Fc => &["c"],
    })
}

/// `ML.walk`: pre-order `f(node, bound)` over value subtrees.
pub fn walk(e: &J, f: &mut dyn FnMut(&J, &[String])) { walk_b(e, f, &[]) }

fn walk_b(e: &J, f: &mut dyn FnMut(&J, &[String]), bound: &[String]) {
    f(e, bound);
    let v = its(e);
    match head(e) {
        "var" | "const" => {}
        "lam" => walk_b(at(e, 1), f, bound),
        "scan_vis" => {
            let b: Vec<String> = (0..its(at(e, 1)).len()).map(|i| format!("s{i}")).collect();
            if let J::Dict(d) = at(e, 2) {
                for (_, row) in d {
                    for x in its(row) { walk_b(x, f, &b); }
                }
            }
        }
        "scan_hid" => {
            let b = vec!["s".to_string(), "a".to_string()];
            walk_b(at(e, 2), f, &b);
            if !at(e, 3).is_null() { walk_b(at(e, 3), f, &b); }
        }
        "table" => walk_b(at(e, 1), f, bound),
        "thresh" => for i in [1, 4, 5] { walk_b(at(e, i), f, bound) },
        h => {
            for (i, a) in v.iter().enumerate().skip(1) {
                if !is_tuple(a) { continue; }
                match lam_names(h, i - 1) {
                    Some(names) if head(a) == "lam" => {
                        let mut b = bound.to_vec();
                        b.extend(names.iter().map(|x| x.to_string()));
                        walk_b(at(a, 1), f, &b);
                    }
                    _ => walk_b(a, f, bound),
                }
            }
        }
    }
}

/// `ML.free_vars`: free variable names in order of first occurrence.
pub fn free_vars(e: &J) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    walk(e, &mut |n, b| {
        if head(n) == "var" {
            let nm = at(n, 1).py_str();
            if !b.contains(&nm) && !out.contains(&nm) { out.push(nm); }
        }
    });
    out
}

/// `ML.tokens_in`.
pub fn tokens_in(e: &J) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    walk(e, &mut |n, _| {
        let h = head(n);
        if is_token(h) && !out.iter().any(|x| x == h) { out.push(h.to_string()); }
    });
    out
}

fn mget<'a>(m: &'a [(String, J)], k: &str) -> Option<&'a J> { m.iter().rev().find(|(a, _)| a == k).map(|(_, v)| v) }

/// `ML.subst`: variables replaced by trees; lambda-bound names shadow `m`.
pub fn subst(e: &J, m: &[(String, J)]) -> J {
    fn go(x: &J, m: &[(String, J)], bound: &[String]) -> J {
        let v = its(x);
        match head(x) {
            "var" => {
                let n = at(x, 1).py_str();
                match mget(m, &n) { Some(t) if matches!(at(x, 1), J::Str(_)) && !bound.contains(&n) => t.clone(), _ => x.clone() }
            }
            "const" => x.clone(),
            "lam" => tup(vec![s("lam"), go(at(x, 1), m, bound)]),
            "scan_vis" => {
                let sv: Vec<String> = (0..its(at(x, 1)).len()).map(|i| format!("s{i}")).collect();
                let upd = match at(x, 2) {
                    J::Dict(d) => J::Dict(d.iter().map(|(a, row)| (a.clone(), tup(its(row).iter().map(|r| go(r, m, &sv)).collect()))).collect()),
                    o => o.clone(),
                };
                tup(vec![s("scan_vis"), at(x, 1).clone(), upd])
            }
            "scan_hid" => {
                let sa = vec!["s".to_string(), "a".to_string()];
                let out = if at(x, 3).is_null() { J::Null } else { go(at(x, 3), m, &sa) };
                tup(vec![s("scan_hid"), at(x, 1).clone(), go(at(x, 2), m, &sa), out, at(x, 4).clone(), at(x, 5).clone()])
            }
            "table" => tup(vec![s("table"), go(at(x, 1), m, bound), at(x, 2).clone()]),
            "thresh" => tup(vec![s("thresh"), go(at(x, 1), m, bound), at(x, 2).clone(), at(x, 3).clone(), go(at(x, 4), m, bound), go(at(x, 5), m, bound)]),
            h => {
                let mut out = vec![v[0].clone()];
                for (i, a) in v.iter().enumerate().skip(1) {
                    match lam_names(h, i - 1) {
                        Some(names) if is_tuple(a) && head(a) == "lam" => {
                            let mut b = bound.to_vec();
                            b.extend(names.iter().map(|x| x.to_string()));
                            out.push(tup(vec![s("lam"), go(at(a, 1), m, &b)]));
                        }
                        _ => out.push(if is_tuple(a) { go(a, m, bound) } else { a.clone() }),
                    }
                }
                tup(out)
            }
        }
    }
    go(e, m, &[])
}

/// What `L.PRIMS` holds besides the base primitives: token -> (params, ret).
pub type Toks = HashMap<String, (Vec<String>, J)>;

/// An ordered `{name: type}` (later keys replace in place).
#[derive(Clone, Debug, Default)]
pub struct VT(pub Vec<(String, String)>);
impl VT {
    pub fn get(&self, k: &str) -> Option<&str> { self.0.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str()) }
    pub fn set(&mut self, k: &str, v: &str) {
        match self.0.iter_mut().find(|(a, _)| a == k) { Some(e) => e.1 = v.to_string(), None => self.0.push((k.to_string(), v.to_string())) }
    }
    pub fn from_j(d: Option<&J>) -> VT {
        let mut vt = VT::default();
        if let Some(J::Dict(d)) = d { for (k, v) in d { vt.set(&k.py_str(), &v.py_str()); } }
        vt
    }
    pub fn lam() -> VT { VT(vec![("v".into(), "int".into()), ("s".into(), "int".into()), ("a".into(), "int".into()), ("c".into(), "str".into())]) }
    pub fn with(&self, o: &VT) -> VT { let mut r = self.clone(); for (k, v) in &o.0 { r.set(k, v); } r }
    pub fn holes(params: &[String]) -> VT { VT(params.iter().enumerate().map(|(i, t)| (HOLES[i].to_string(), t.clone())).collect()) }
}

/// `L.type_of(v)`.
pub fn type_of_value(v: &J) -> Option<&'static str> {
    match v {
        J::Bool(_) => Some("bool"),
        J::Int(_) | J::Big(_) => Some("int"),
        J::Str(_) => Some("str"),
        J::List(l) => {
            if l.iter().all(|a| matches!(a, J::Int(_) | J::Big(_))) { Some("lint") }
            else if l.iter().all(|a| matches!(a, J::Str(_))) { Some("lstr") }
            else { None }
        }
        _ => None,
    }
}

/// `ML.type_of_expr(e, vtypes)` with `PRIMS` = the base primitives plus `toks`.
pub fn type_of_expr(e: &J, vt: &VT, toks: Option<&Toks>) -> Option<String> {
    match head(e) {
        "var" => vt.get(&at(e, 1).py_str()).map(str::to_string),
        "const" => type_of_value(at(e, 1)).map(str::to_string),
        "table" => its(at(e, 2)).first().and_then(|p| type_of_value(at(p, 1))).map(str::to_string),
        "thresh" => type_of_expr(at(e, 4), vt, toks).filter(|t| !t.is_empty()).or_else(|| type_of_expr(at(e, 5), vt, toks)),
        "scan_vis" | "scan_hid" | "lam" => None,
        h => {
            if let Some(p) = Prim::by_name(h) { return Some(p.ret().name().to_string()); }
            toks.and_then(|t| t.get(h)).and_then(|(_, r)| r.as_str().map(str::to_string))
        }
    }
}

/// `L.size`.
pub fn node_count(e: &J) -> usize {
    match head(e) {
        "var" | "const" => 1,
        "lam" => node_count(at(e, 1)),
        "scan_vis" => 1 + its(at(e, 1)).len() + match at(e, 2) { J::Dict(d) => d.iter().flat_map(|(_, r)| its(r)).map(node_count).sum(), _ => 0 },
        "scan_hid" => {
            let t = at(e, 4);
            2 + node_count(at(e, 2)) + if at(e, 3).is_null() { 0 } else { node_count(at(e, 3)) } + if t.truthy() { its(t).len() } else { 0 }
        }
        "table" => 1 + node_count(at(e, 1)) + its(at(e, 2)).len(),
        "thresh" => 2 + node_count(at(e, 1)) + node_count(at(e, 4)) + node_count(at(e, 5)),
        _ => match e { J::Tuple(v) => 1 + v[1..].iter().map(node_count).sum::<usize>(), _ => 0 },
    }
}

fn flatten(h: &str, e: &J) -> Vec<J> {
    if is_tuple(e) && head(e) == h && its(e).len() == 3 {
        let mut a = flatten(h, at(e, 1));
        a.extend(flatten(h, at(e, 2)));
        return a;
    }
    vec![e.clone()]
}

/// `ML.canon`.
pub fn canon(e: &J) -> J {
    match head(e) {
        "var" | "const" => e.clone(),
        "lam" => tup(vec![s("lam"), canon(at(e, 1))]),
        "scan_vis" => {
            let mut rows: Vec<(J, J)> = match at(e, 2) { J::Dict(d) => d.clone(), _ => vec![] };
            rows.sort_by(|a, b| a.0.py_str().cmp(&b.0.py_str()));
            tup(vec![s("scan_vis"), at(e, 1).clone(), J::Dict(rows.into_iter().map(|(a, r)| (a, tup(its(&r).iter().map(canon).collect()))).collect())])
        }
        "scan_hid" => {
            let out = if at(e, 3).is_null() { J::Null } else { canon(at(e, 3)) };
            tup(vec![s("scan_hid"), at(e, 1).clone(), canon(at(e, 2)), out, at(e, 4).clone(), at(e, 5).clone()])
        }
        "table" => tup(vec![s("table"), canon(at(e, 1)), at(e, 2).clone()]),
        "thresh" => tup(vec![s("thresh"), canon(at(e, 1)), at(e, 2).clone(), at(e, 3).clone(), canon(at(e, 4)), canon(at(e, 5))]),
        h => {
            let v = its(e);
            if v.is_empty() { return e.clone(); }
            let mut args: Vec<J> = v[1..].iter().map(|a| if is_tuple(a) { canon(a) } else { a.clone() }).collect();
            if (AC.contains(&h) || h == "cat") && args.len() == 2 {
                let mut flat = Vec::new();
                for a in &args { flat.extend(flatten(h, a)); }
                if AC.contains(&h) {
                    let mut keyed: Vec<(String, J)> = flat.into_iter().map(|x| (x.repr(), x)).collect();
                    keyed.sort_by(|a, b| a.0.cmp(&b.0));
                    flat = keyed.into_iter().map(|(_, x)| x).collect();
                }
                let mut out = flat.pop().unwrap();
                while let Some(a) = flat.pop() { out = tup(vec![s(h), a, out]); }
                return out;
            }
            if COMMUTATIVE.contains(&h) && args.len() == 2 && args[1].repr() < args[0].repr() { args.swap(0, 1); }
            let mut o = vec![v[0].clone()];
            o.extend(args);
            tup(o)
        }
    }
}

/// `ML.key_of`.
pub fn key_of(e: &J) -> String { canon(e).repr() }

/// `ML.sha`: sha256 of `json.dumps(obj, sort_keys=True, default=repr)`.
pub fn sha(obj: &J) -> String {
    let d = Sha256::digest(obj.dumps_sorted().as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// `ML.abstract_vars`: free variables -> holes; None past MAX_HOLES or for an unknown type.
pub fn abstract_vars(e: &J, vt: &VT) -> Option<(J, Vec<(String, String)>)> {
    let fv = free_vars(e);
    if fv.len() > MAX_HOLES { return None; }
    let mut types = Vec::new();
    for v in &fv {
        let t = vt.get(v)?;
        if !VALUE_TYPES.contains(&t) { return None; }
        types.push((v.clone(), t.to_string()));
    }
    let m: Vec<(String, J)> = fv.iter().enumerate().map(|(i, v)| (v.clone(), var(HOLES[i]))).collect();
    Some((subst(e, &m), types))
}

/// `ML.expand`: token applications in `by` replaced by their bodies (`by`: token -> body tree).
pub fn expand(e: &J, by: &HashMap<String, J>) -> R<J> { expand_d(e, by, 0) }

fn expand_d(e: &J, by: &HashMap<String, J>, depth: usize) -> R<J> {
    if depth > 20 { return Err("RecursionError: token expansion too deep".into()); }
    fn go(x: &J, by: &HashMap<String, J>, depth: usize) -> R<J> {
        Ok(match head(x) {
            "var" | "const" => x.clone(),
            "lam" => tup(vec![s("lam"), go(at(x, 1), by, depth)?]),
            "scan_vis" => {
                let upd = match at(x, 2) {
                    J::Dict(d) => J::Dict(d.iter().map(|(a, row)| Ok((a.clone(), tup(its(row).iter().map(|r| go(r, by, depth)).collect::<R<_>>()?)))).collect::<R<_>>()?),
                    o => o.clone(),
                };
                tup(vec![s("scan_vis"), at(x, 1).clone(), upd])
            }
            "scan_hid" => {
                let out = if at(x, 3).is_null() { J::Null } else { go(at(x, 3), by, depth)? };
                tup(vec![s("scan_hid"), at(x, 1).clone(), go(at(x, 2), by, depth)?, out, at(x, 4).clone(), at(x, 5).clone()])
            }
            "table" => tup(vec![s("table"), go(at(x, 1), by, depth)?, at(x, 2).clone()]),
            "thresh" => tup(vec![s("thresh"), go(at(x, 1), by, depth)?, at(x, 2).clone(), at(x, 3).clone(), go(at(x, 4), by, depth)?, go(at(x, 5), by, depth)?]),
            h => {
                let v = its(x);
                let args: Vec<J> = v[1..].iter().map(|a| if is_tuple(a) { go(a, by, depth) } else { Ok(a.clone()) }).collect::<R<_>>()?;
                if let Some(body) = by.get(h) {
                    let b = expand_d(body, by, depth + 1)?;
                    let m: Vec<(String, J)> = args.iter().enumerate().filter(|(i, _)| *i < 3).map(|(i, a)| (HOLES[i].to_string(), a.clone())).collect();
                    return Ok(subst(&b, &m));
                }
                let mut o = vec![v[0].clone()];
                o.extend(args);
                tup(o)
            }
        })
    }
    go(e, by, depth)
}

/// `L.show`.
pub fn show(e: &J) -> String {
    match head(e) {
        "var" => at(e, 1).py_str(),
        "const" => at(e, 1).dumps(),
        "lam" => format!("(λ {})", show(at(e, 1))),
        "scan_vis" => {
            let rows: Vec<String> = match at(e, 2) {
                J::Dict(d) => d.iter().map(|(a, row)| format!("{}: [{}]", a.py_str(), its(row).iter().map(show).collect::<Vec<_>>().join(", "))).collect(),
                _ => vec![],
            };
            format!("(scan_vis init={} {})", J::List(its(at(e, 1)).to_vec()).repr(), rows.join("; "))
        }
        "scan_hid" => {
            let o = if at(e, 3).is_null() { "s'".to_string() } else { show(at(e, 3)) };
            let t = if at(e, 4).truthy() { format!(" via {}", dict_of_pairs(at(e, 4)).repr()) } else { String::new() };
            format!("(scan_hid init={} next={} out={}{} {})", at(e, 1).py_str(), show(at(e, 2)), o, t, at(e, 5).py_str())
        }
        "table" => format!("(table {} {})", show(at(e, 1)), dict_of_pairs(at(e, 2)).repr()),
        "thresh" => {
            let (lo, hi) = (at(e, 2), at(e, 3));
            let th = if lo.as_i64().map(|l| l + 1) == hi.as_i64() && hi.as_i64().is_some() { lo.py_str() } else { format!("θ in [{},{})", lo.py_str(), hi.py_str()) };
            format!("(if (le {} {}) {} {})", show(at(e, 1)), th, show(at(e, 4)), show(at(e, 5)))
        }
        h => format!("({} {})", h, its(e)[1..].iter().map(show).collect::<Vec<_>>().join(" ")),
    }
}

/// `dict(pairs)` (the last equal key wins its value, the first keeps its position).
fn dict_of_pairs(p: &J) -> J {
    let mut out: Vec<(J, J)> = Vec::new();
    for kv in its(p) {
        let (k, v) = (at(kv, 0).clone(), at(kv, 1).clone());
        match out.iter_mut().find(|(a, _)| *a == k) { Some(e) => e.1 = v, None => out.push((k, v)) }
    }
    J::Dict(out)
}

/// `s[:n]` by code points.
pub fn prefix(x: &str, n: usize) -> String { x.chars().take(n).collect() }

// =========================================================================================== evaluation
/// `L.evaluate(tree, env)` with the tokens of `lib` registered (an empty library: base primitives only).
pub fn evaluate(lib: &library::Library, tree: &J, env: &[(String, Option<J>)]) -> Option<J> {
    let lit = tree.to_lit()?;
    let node = Node::compile(&lit, lib);
    let mut en = Env::new();
    for (k, v) in env {
        en.set(sym(k), v.as_ref().and_then(|x| x.to_lit()).and_then(|l| Value::from_lit(&l)));
    }
    eval(lib, &node, &mut en, Mode::Interp).map(|v| J::from_lit(&v.to_lit()))
}

/// `L.canon(v)` = `json.dumps(v, sort_keys=True)`.
pub fn vcanon(v: &Option<J>) -> String { v.as_ref().map_or("null".into(), |x| x.dumps_sorted()) }

/// `MLB.random_inputs(t, rng, n, lo, hi)`.
pub fn random_inputs(t: &str, rng: &mut Random, n: usize, lo: i64, hi: i64) -> Vec<J> {
    const AZ: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    const V: &[u8] = b"abcdeiou";
    let mut out = Vec::new();
    for _ in 0..n {
        match t {
            "int" => {
                let v = if rng.random() < 0.8 { rng.randint(lo, hi) } else { rng.randint(-5, 12) };
                out.push(J::Int(v.unwrap()));
            }
            "bool" => out.push(J::Bool(rng.random() < 0.5)),
            "str" => {
                let k = rng.randint(1, 8).unwrap();
                out.push(J::Str((0..k).map(|_| AZ[rng.choice_index(26).unwrap()] as char).collect()));
            }
            "lint" => {
                let k = rng.randint(0, 7).unwrap();
                out.push(J::List((0..k).map(|_| J::Int(rng.randint(-5, 20).unwrap())).collect()));
            }
            "lstr" => {
                let k = rng.randint(1, 4).unwrap();
                out.push(J::List((0..k).map(|_| {
                    let m = rng.randint(1, 4).unwrap();
                    J::Str((0..m).map(|_| V[rng.choice_index(8).unwrap()] as char).collect())
                }).collect()));
            }
            _ => {}
        }
    }
    out
}

/// `MLB.probe_table(e)` (Random(12345), n = 60) with the tokens of `lib` registered.
pub fn probe_table(lib: &library::Library, e: &J) -> R<Vec<Option<J>>> {
    let mut rng = Random::new(12345);
    let n = 60;
    let params = gl(e, "params");
    let cols: Vec<Vec<J>> = params.iter().map(|t| random_inputs(t, &mut rng, n, -30, 60)).collect();
    let body = e.get("body_tree").ok_or("KeyError: 'body_tree'")?;
    let seq_hole = e.get("seq_hole").and_then(|v| v.as_i64());
    let mut out = Vec::new();
    for i in 0..n {
        let mut env: Vec<(String, Option<J>)> = Vec::new();
        for (j, nm) in HOLES[..params.len()].iter().enumerate() {
            env.push((nm.to_string(), Some(cols[j].get(i).cloned().ok_or("IndexError: list index out of range")?)));
        }
        if let Some(sh) = seq_hole {
            let v = env.get(sh as usize).map(|x| x.1.clone()).ok_or("KeyError")?;
            env.push(("seq".into(), v));
        }
        out.push(evaluate(lib, body, &env));
    }
    Ok(out)
}

// =========================================================================================== entries
/// `MLB.searchable(e)`.
pub fn searchable(e: Option<&J>) -> bool { e.is_some_and(|e| !matches!(e.get("searchable"), Some(J::Bool(false)))) }

/// `MLB.entry_hash(e)`.
pub fn entry_hash(e: &J) -> String {
    let d = J::Dict(["token", "provenance", "kind", "params", "ret", "body"].iter().map(|k| (s(k), e.get(k).cloned().unwrap_or(J::Null))).collect());
    sha(&d)
}

/// `L.loads(text)` (ast.literal_eval of a tree repr).
pub fn loads_tree(x: &J) -> R<J> {
    let t = x.as_str().ok_or_else(|| format!("ValueError: malformed node or string: {}", x.repr()))?;
    Lit::parse(t).map(|l| J::from_lit(&l)).map_err(|e| format!("SyntaxError: {e}"))
}

/// `MLB.finish(e)`.
pub fn finish(e: &mut J) -> R<()> {
    if e.get("body_tree").is_none() {
        let t = loads_tree(e.get("body").ok_or("KeyError: 'body'")?)?;
        e.set("body_tree", t);
    }
    e.setdefault("kind", s("func"));
    e.setdefault("uses", J::Int(0));
    e.setdefault("use_worlds", J::list());
    e.setdefault("sources", J::list());
    e.setdefault("derived_from", J::list());
    e.setdefault("role", J::dict());
    let sig = J::List(vec![J::List(its(e.get("params").unwrap_or(&J::Null)).to_vec()), e.get("ret").cloned().unwrap_or(J::Null)]);
    {
        let role = e.get_mut("role").unwrap();
        if !matches!(role, J::Dict(_)) { return Err(format!("AttributeError: '{}' object has no attribute 'setdefault'", role.repr())); }
        role.setdefault("signature", sig);
        role.setdefault("edges", J::list());
        role.setdefault("goal_types", J::list());
    }
    e.setdefault("scope", J::dict());
    e.setdefault("reliability", J::dict());
    if e.get("name").is_none() {
        let id = e.get("id").cloned().ok_or("KeyError: 'id'")?;
        e.set("name", id);
    }
    Ok(())
}

/// `MLB.to_json(e)`.
pub fn to_json(e: &J) -> J {
    let J::Dict(d) = e else { return e.clone() };
    let mut o = J::Dict(d.iter().filter(|(k, _)| k.as_str() != Some("body_tree")).cloned().collect());
    o.set("body", s(&e.get("body_tree").map(J::repr).unwrap_or_default()));
    o
}

fn kind_of(e: &J) -> &str { gs(e, "kind").unwrap_or("func") }
pub fn is_func(e: &J) -> bool { e.get("kind").is_none() || kind_of(e) == "func" }

// =========================================================================================== the base
/// The frozen base entries, shared by every copy of a library (Python's `c.base = self.base`).
pub struct Base {
    pub entries: RefCell<Vec<J>>,
    index: HashMap<String, usize>,
    closed: Vec<(String, String)>,
    base_hash: String,
    /// The base as `library::Entry` values (for `install`).
    rs: OnceCell<Vec<library::Entry>>,
    /// The base function entries registered (`ML.installed(base, ...)`, as compression does).
    installed: OnceCell<library::Library>,
    empty: library::Library,
}

impl Base {
    pub fn new(entries: Vec<J>) -> R<Base> {
        let mut es = Vec::new();
        for e in entries {
            let mut e = e;
            finish(&mut e)?;
            es.push(e);
        }
        let mut index = HashMap::new();
        for (i, e) in es.iter().enumerate() { index.insert(gs(e, "token").unwrap_or("").to_string(), i); }
        let mut closed = Vec::new();
        for e in &es {
            for t in tokens_in(e.get("body_tree").unwrap()) {
                if !searchable(index.get(&t).map(|&i| &es[i])) { closed.push((gs(e, "token").unwrap_or("").to_string(), t)); }
            }
        }
        let mut rows: Vec<String> = es.iter().map(entry_hash).collect();
        rows.sort();
        let base_hash = sha(&J::List(rows.into_iter().map(J::Str).collect()));
        Ok(Base { entries: RefCell::new(es), index, closed, base_hash, rs: OnceCell::new(), installed: OnceCell::new(), empty: library::Library::empty() })
    }

    fn rs(&self) -> &Vec<library::Entry> {
        self.rs.get_or_init(|| self.entries.borrow().iter().map(|e| rs_entry(e).expect("base entry")).collect())
    }

    /// The language with the base function entries registered (compression's evaluation context).
    pub fn installed(&self) -> &library::Library {
        self.installed.get_or_init(|| {
            let mut l = library::Library::empty();
            l.entries = self.rs().iter().filter(|e| e.kind == library::Kind::Func).cloned().collect();
            l.n_base = l.entries.len();
            l.finish();
            l
        })
    }

    /// The base primitives only (no token registered).
    pub fn bare(&self) -> &library::Library { &self.empty }

    /// The base function tokens' signatures (what `PRIMS` holds while the base is registered).
    pub fn toks(&self) -> Toks {
        self.entries.borrow().iter().filter(|e| is_func(e)).map(|e| (gs(e, "token").unwrap_or("").to_string(), (gl(e, "params"), e.get("ret").cloned().unwrap_or(J::Null)))).collect()
    }

    pub fn len(&self) -> usize { self.entries.borrow().len() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

/// A `J` entry as the installed language's `library::Entry` (through `library::learned_entry`).
fn rs_entry(e: &J) -> R<library::Entry> {
    let sj: serde_json::Value = serde_json::from_str(&to_json(e).dumps()).map_err(|x| x.to_string())?;
    library::learned_entry(&sj)
}

// =========================================================================================== the library
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loc { Base(usize), Learned(usize) }

/// `m2_library.Library`. `v1` reproduces the v1 engine's library (no H6 closure checks, no `removed`
/// in snapshots, no provisional weight).
pub struct Lib {
    pub base: Rc<Base>,
    pub learned: Vec<J>,
    pub corpus: Vec<J>,
    pub prior: J,
    pub base_label: J,
    pub next_id: i64,
    pub log: Vec<String>,
    pub removed: J,
    pub v1: bool,
}

pub fn default_prior() -> J {
    J::Dict(vec![(s("starter_mass"), J::Float(0.25 * PRIMS.len() as f64)), (s("w0"), J::Float(1.0)), (s("beta"), J::Float(1.0))])
}

impl Lib {
    /// `Library(base, prior, base_label)`.
    pub fn new(base: Vec<J>, prior: Option<&J>, base_label: J) -> R<Lib> {
        let mut p = default_prior();
        if let Some(J::Dict(d)) = prior { for (k, v) in d { p.set(&k.py_str(), v.clone()); } }
        Ok(Lib { base: Rc::new(Base::new(base)?), learned: vec![], corpus: vec![], prior: p, base_label, next_id: 1, log: vec![], removed: J::dict(), v1: false })
    }

    /// The starter base (`m2_starter_adapter.load_starter()`, label "starter").
    pub fn load_starter(path: &str) -> R<Lib> { Lib::new(starter_entries(path)?, None, s("starter")) }

    /// No base (`base_entries("none")`).
    pub fn empty_base() -> Lib { Lib::new(vec![], None, s("none")).unwrap() }

    /// A base read from a JSON list of entries (`to_json` form), as a Python dumper writes the fixture
    /// library (`load_fixture` executes a Python module, which Rust does not).
    pub fn load_base_json(path: &str, label: &str) -> R<Lib> {
        let d = J::loads(&std::fs::read_to_string(path).map_err(|e| format!("OSError: {path}: {e}"))?)?;
        Lib::new(its(&d).to_vec(), None, s(label))
    }

    /// A new library on the same (shared) base, with nothing learned.
    pub fn fresh(&self) -> Lib {
        Lib { base: self.base.clone(), learned: vec![], corpus: vec![], prior: default_prior(), base_label: self.base_label.clone(), next_id: 1, log: vec![], removed: J::dict(), v1: self.v1 }
    }

    // ------------------------------------------------------------------ views
    /// `entries()` (copies).
    pub fn entries(&self) -> Vec<J> {
        let mut v = self.base.entries.borrow().clone();
        v.extend(self.learned.iter().cloned());
        v
    }

    /// The entry `by_token()[t]` would give.
    pub fn lookup(&self, t: &str) -> Option<Loc> {
        if let Some(i) = self.learned.iter().rposition(|e| gs(e, "token") == Some(t)) { return Some(Loc::Learned(i)); }
        self.base.index.get(t).map(|&i| Loc::Base(i))
    }
    pub fn get(&self, l: Loc) -> J {
        match l { Loc::Base(i) => self.base.entries.borrow()[i].clone(), Loc::Learned(i) => self.learned[i].clone() }
    }
    pub fn get_tok(&self, t: &str) -> Option<J> { self.lookup(t).map(|l| self.get(l)) }
    /// Mutate an entry in place (a base entry is shared by every copy, as in Python).
    pub fn with_mut<T>(&mut self, l: Loc, f: impl FnOnce(&mut J) -> T) -> T {
        match l { Loc::Base(i) => f(&mut self.base.entries.borrow_mut()[i]), Loc::Learned(i) => f(&mut self.learned[i]) }
    }

    /// `by_token()` (copies of the entries).
    pub fn by_token(&self) -> HashMap<String, J> {
        self.entries().into_iter().map(|e| (gs(&e, "token").unwrap_or("").to_string(), e)).collect()
    }

    pub fn func_entries(&self) -> Vec<J> { self.entries().into_iter().filter(is_func).collect() }
    pub fn machine_entries(&self) -> Vec<J> { self.entries().into_iter().filter(|e| gs(e, "kind") == Some("machine")).collect() }

    /// `weights()`: token -> weight in dict order (a Python int or float).
    pub fn weights(&self) -> R<Vec<(String, J)>> {
        let mut w: Vec<(String, J)> = Vec::new();
        let put = |w: &mut Vec<(String, J)>, t: String, v: J| match w.iter_mut().find(|(a, _)| *a == t) { Some(e) => e.1 = v, None => w.push((t, v)) };
        let base = self.base.entries.borrow();
        let nb = base.iter().filter(|e| is_func(e)).count().max(1);
        let sm = self.prior.get("starter_mass").ok_or("KeyError: 'starter_mass'")?.as_f64().ok_or("TypeError: starter_mass")?;
        for e in base.iter().filter(|e| is_func(e)) { put(&mut w, gs(e, "token").unwrap_or("").into(), J::Float(sm / nb as f64)); }
        for e in &self.learned {
            let mut v = match e.get("weight_override") {
                Some(o) if !o.is_null() => o.clone(),
                _ => {
                    let w0 = self.prior.get("w0").ok_or("KeyError: 'w0'")?;
                    let beta = self.prior.get("beta").ok_or("KeyError: 'beta'")?;
                    num_add(w0, &num_mul(beta, e.get("uses").unwrap_or(&J::Int(0)))?)?
                }
            };
            if !self.v1 && gs(e, "status") == Some("provisional") { v = num_mul(&v, &J::Float(2f64.powf(-PROV_WEIGHT_BITS)))?; }
            put(&mut w, gs(e, "token").unwrap_or("").into(), v);
        }
        Ok(w)
    }

    /// `hash()`.
    pub fn hash(&self) -> R<String> {
        let w = self.weights()?;
        let mut rows: Vec<(String, J)> = Vec::new();
        for e in self.entries() {
            let t = gs(&e, "token").unwrap_or("").to_string();
            let wv = w.iter().find(|(a, _)| *a == t).map(|x| x.1.clone()).unwrap_or(J::Float(0.0));
            let row = J::Tuple(vec![s(&t), e.get("provenance").cloned().unwrap_or(J::Null), e.get("kind").cloned().unwrap_or(J::Null),
                J::Tuple(its(e.get("params").unwrap_or(&J::Null)).to_vec()), e.get("ret").cloned().unwrap_or(J::Null),
                s(&e.get("body_tree").map(J::repr).unwrap_or_default()), round_j(&wv, 6)]);
            rows.push((row.dumps_sorted(), row));
        }
        // tuples compare by token first (tokens are distinct); the JSON text breaks remaining ties as Python would
        // only if the token, provenance and kind strings tie, which distinct tokens exclude
        rows.sort_by(|a, b| a.1.items().unwrap()[0].as_str().cmp(&b.1.items().unwrap()[0].as_str()).then_with(|| a.0.cmp(&b.0)));
        Ok(prefix(&sha(&J::List(rows.into_iter().map(|r| r.1).collect())), 16))
    }

    pub fn base_hash(&self) -> String { self.base.base_hash.clone() }

    /// `ordered_func_entries()` (tokens), ValueError on a cycle.
    pub fn ordered_func_tokens(&self) -> R<Vec<String>> {
        let fe = self.func_entries();
        let mut ents: Vec<(String, J)> = Vec::new();
        for e in fe {
            let t = gs(&e, "token").unwrap_or("").to_string();
            match ents.iter_mut().find(|(a, _)| *a == t) { Some(x) => x.1 = e, None => ents.push((t, e)) }
        }
        let idx: HashMap<String, usize> = ents.iter().enumerate().map(|(i, (t, _))| (t.clone(), i)).collect();
        let mut done = HashSet::new();
        let mut out = Vec::new();
        fn visit(t: &str, stack: &mut Vec<String>, ents: &[(String, J)], idx: &HashMap<String, usize>, done: &mut HashSet<String>, out: &mut Vec<String>) -> R<()> {
            if done.contains(t) || !idx.contains_key(t) { return Ok(()); }
            if stack.iter().any(|x| x == t) { return Err(format!("ValueError: cyclic library entry {t}")); }
            stack.push(t.to_string());
            for u in tokens_in(ents[idx[t]].1.get("body_tree").unwrap()) { visit(&u, stack, ents, idx, done, out)?; }
            stack.pop();
            done.insert(t.to_string());
            out.push(t.to_string());
            Ok(())
        }
        for (t, _) in &ents { visit(t, &mut vec![], &ents, &idx, &mut done, &mut out)?; }
        Ok(out)
    }

    /// `size()`.
    pub fn size(&self) -> J {
        let lf = self.learned.iter().filter(|e| is_func(e)).count();
        J::Dict(vec![(s("base"), J::Int(self.base.len() as i64)), (s("learned"), J::Int(self.learned.len() as i64)), (s("learned_func"), J::Int(lf as i64))])
    }

    // ------------------------------------------------------------------ copies
    pub fn copy(&self) -> Lib {
        Lib { base: self.base.clone(), learned: self.learned.clone(), corpus: self.corpus.clone(), prior: self.prior.clone(),
              base_label: self.base_label.clone(), next_id: self.next_id, log: vec![], removed: self.removed.clone(), v1: self.v1 }
    }

    /// `transitive_sources(e, seen)`.
    pub fn transitive_sources(&self, e: &J, seen: &mut HashSet<String>) -> HashSet<String> {
        let mut out: HashSet<String> = gl(e, "sources").into_iter().collect();
        let mut ts = gl(e, "derived_from");
        ts.extend(tokens_in(e.get("body_tree").unwrap_or(&J::Null)));
        for t in ts {
            if seen.contains(&t) { continue; }
            if let Some(l) = self.lookup(&t) {
                let x = self.get(l);
                if gs(&x, "provenance") == Some("acquired") {
                    seen.insert(t.clone());
                    out.extend(self.transitive_sources(&x, seen));
                }
            }
        }
        out
    }
    pub fn tsources(&self, e: &J) -> HashSet<String> { self.transitive_sources(e, &mut HashSet::new()) }

    /// `exclude_world(wid)`: None when nothing is dropped (Python returns the library itself).
    pub fn exclude_world(&self, wid: &str) -> R<Option<Lib>> {
        let drop: Vec<String> = self.learned.iter().filter(|e| self.tsources(e).contains(wid)).map(|e| gs(e, "token").unwrap_or("").to_string()).collect();
        if drop.is_empty() { return Ok(None); }
        let mut c = self.copy();
        for t in &drop { c.drop_tok(t, false)?; }
        c.corpus.retain(|r| r.get("world") != Some(&s(wid)));
        assert_closed(&c, "exclude_world")?;
        Ok(Some(c))
    }

    /// `exclude_world(wid)` as a library (a copy when nothing is dropped).
    pub fn view_excluding(&self, wid: &str) -> R<Lib> { Ok(self.exclude_world(wid)?.unwrap_or_else(|| self.copy())) }

    /// `without_provisional()`: None when there is nothing provisional.
    pub fn without_provisional(&self) -> R<Option<Lib>> {
        let drop: Vec<String> = self.learned.iter().filter(|e| gs(e, "status") == Some("provisional")).map(|e| gs(e, "token").unwrap_or("").to_string()).collect();
        if drop.is_empty() { return Ok(None); }
        let mut c = self.copy();
        let mut gone: HashSet<String> = drop.into_iter().collect();
        let mut changed = true;
        while changed {
            changed = false;
            for e in &c.learned {
                let t = gs(e, "token").unwrap_or("").to_string();
                if !gone.contains(&t) && tokens_in(e.get("body_tree").unwrap()).iter().any(|u| gone.contains(u)) {
                    gone.insert(t);
                    changed = true;
                }
            }
        }
        c.learned.retain(|e| !gone.contains(gs(e, "token").unwrap_or("")));
        assert_closed(&c, "without_provisional")?;
        Ok(Some(c))
    }

    /// `without(token)`: the entry removed, its body inlined into callers.
    pub fn without(&self, token: &str) -> R<Lib> {
        let mut c = self.copy();
        if !c.learned.iter().any(|e| gs(e, "token") == Some(token)) { return Err(format!("KeyError: '{token}'")); }
        c.drop_tok(token, true)?;
        Ok(c)
    }

    fn drop_tok(&mut self, token: &str, inline: bool) -> R<()> {
        let i = self.learned.iter().position(|e| gs(e, "token") == Some(token)).ok_or("StopIteration")?;
        let ent = self.learned[i].clone();
        self.learned.retain(|e| gs(e, "token") != Some(token));
        if inline {
            let by: HashMap<String, J> = [(token.to_string(), ent.get("body_tree").unwrap().clone())].into_iter().collect();
            for u in self.learned.iter_mut() {
                if tokens_in(u.get("body_tree").unwrap()).iter().any(|t| t == token) {
                    let nb = expand(u.get("body_tree").unwrap(), &by)?;
                    u.set("body", s(&nb.repr()));
                    u.set("body_tree", nb);
                }
            }
        }
        Ok(())
    }

    /// `with_decoys(seed)` (outside a solve: no token registered while the decoys are drawn).
    pub fn with_decoys(&self, seed: i64) -> R<Lib> {
        let mut c = self.copy();
        let mut rng = Random::new(seed);
        let w = self.weights()?;
        let mut new = Vec::new();
        for (i, e) in self.learned.iter().enumerate() {
            if !is_func(e) { continue; }
            let Some(mut d) = make_decoy(self.base.bare(), e, &mut rng, 400)? else { continue };
            d.set("id", s(&format!("d{:04}", i + 1)));
            d.set("token", s(&format!("t_d{:04}", i + 1)));
            let t = gs(e, "token").unwrap_or("");
            d.set("weight_override", w.iter().find(|(a, _)| a == t).map(|x| x.1.clone()).ok_or_else(|| format!("KeyError: '{t}'"))?);
            d.set("decoy_of", s(t));
            finish(&mut d)?;
            new.push(d);
        }
        c.learned = new;
        c.corpus = vec![];
        Ok(c)
    }

    // ------------------------------------------------------------------ store
    /// The dict `save` writes.
    pub fn snapshot(&self) -> R<J> {
        let mut d = J::Dict(vec![
            (s("base_label"), self.base_label.clone()),
            (s("base_hash"), s(&self.base_hash())),
            (s("prior"), self.prior.clone()),
            (s("next_id"), J::Int(self.next_id)),
            (s("learned"), J::List(self.learned.iter().map(to_json).collect())),
            (s("corpus"), J::List(self.corpus.iter().map(|r| { let mut r = r.clone(); let p = s(&r.get("program").map(J::repr).unwrap_or_default()); r.set("program", p); r }).collect())),
            (s("hash"), s(&self.hash()?)),
        ]);
        if !self.v1 { d.set("removed", self.removed.clone()); }
        Ok(d)
    }

    /// `save(path)`: `json.dump(..., indent=1, default=repr)`.
    pub fn save(&self, path: &str) -> R<()> {
        std::fs::write(path, self.snapshot()?.dumps_with(false, Some(1))).map_err(|e| format!("OSError: {path}: {e}"))
    }

    /// `load_learned(path, check)`.
    pub fn load_learned(&mut self, path: &str, check: bool) -> R<()> {
        let d = J::loads(&std::fs::read_to_string(path).map_err(|e| format!("OSError: {path}: {e}"))?)?;
        self.load_snapshot(&d, check)
    }

    /// `load_learned` from the parsed dict.
    pub fn load_snapshot(&mut self, d: &J, check: bool) -> R<()> {
        if gs(d, "base_hash") != Some(self.base_hash().as_str()) { return Err("ValueError: saved library was learned on a different base".into()); }
        self.prior = d.get("prior").cloned().ok_or("KeyError: 'prior'")?;
        self.next_id = d.get("next_id").and_then(J::as_i64).ok_or("KeyError: 'next_id'")?;
        let mut learned = Vec::new();
        for e in its(d.get("learned").ok_or("KeyError: 'learned'")?) {
            let mut e = e.clone();
            finish(&mut e)?;
            learned.push(e);
        }
        self.learned = learned;
        let mut corpus = Vec::new();
        for r in its(d.get("corpus").ok_or("KeyError: 'corpus'")?) {
            let mut r = r.clone();
            let p = loads_tree(r.get("program").ok_or("KeyError: 'program'")?)?;
            r.set("program", p);
            corpus.push(r);
        }
        self.corpus = corpus;
        if !self.v1 {
            self.removed = match d.get("removed") { Some(x) if x.truthy() => x.clone(), _ => J::dict() };
            if check { assert_closed(self, "load_learned")?; }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ install
    /// What one solve sees: the installed language (`ML.installed(ordered_func_entries(), weights())`) and
    /// the library state the role and machine stages read. Built afresh from the entries (spec O15).
    pub fn install(&self) -> R<(library::Library, LibState)> {
        let order = self.ordered_func_tokens()?;
        let mut l = library::Library::empty();
        l.entries = self.base.rs().clone();
        l.n_base = l.entries.len();
        for e in &self.learned { l.entries.push(rs_entry(e)?); }
        l.prior = library::Prior {
            starter_mass: self.prior.get("starter_mass").and_then(J::as_f64).unwrap_or(0.0),
            w0: self.prior.get("w0").and_then(J::as_f64).unwrap_or(1.0),
            beta: self.prior.get("beta").and_then(J::as_f64).unwrap_or(1.0),
        };
        if self.v1 { for e in l.entries.iter_mut() { e.status = None; } }
        l.finish();
        let tok_names: Vec<String> = l.install_order.iter().map(|&i| l.entries[i as usize].token.clone()).collect();
        if tok_names != order {
            return Err(format!("RuntimeError: install order differs from ordered_func_entries ({} against {})", tok_names.len(), order.len()));
        }
        let w = self.weights()?;
        let weights: HashMap<u32, f64> = w.iter().filter_map(|(t, v)| Some((*l.by_token.get(t)?, v.as_f64()?))).collect();
        let mut roles = HashMap::new();
        let mut machines = Vec::new();
        for e in self.entries() {
            let t = gs(&e, "token").unwrap_or("");
            let Some(&ix) = l.by_token.get(t) else { continue };
            roles.insert(ix, role_of(&e));
            if gs(&e, "kind") == Some("machine") { machines.push(ix); }
        }
        let corpus: Vec<Lit> = self.corpus.iter().filter_map(|r| r.get("program").and_then(J::to_lit)).collect();
        let tokens = l_tokens(&order, &l);
        let role_tokens = if self.v1 { None } else {
            let bt: HashSet<String> = self.base.entries.borrow().iter().map(|e| gs(e, "token").unwrap_or("").to_string()).collect();
            Some(order.iter().filter(|t| self.get_tok(t).is_some_and(|e| super::provisional::usable(&e, &bt))).map(|t| l.by_token[t]).collect())
        };
        Ok((l, LibState { tokens, weights, roles, corpus, machines, role_tokens }))
    }
}

fn l_tokens(order: &[String], l: &library::Library) -> Vec<u32> { order.iter().map(|t| l.by_token[t]).collect() }

/// An entry's role as `role::Role` (natural, edges, goal types, composes_with, name).
pub fn role_of(e: &J) -> Role {
    let r = e.get("role").cloned().unwrap_or(J::dict());
    let natural = match r.get("natural") {
        Some(J::Dict(d)) => d.iter().filter_map(|(k, v)| Some((k.py_str().parse().ok()?, its(v).iter().filter_map(J::to_lit).collect()))).collect(),
        _ => vec![],
    };
    let edges = r.get("edges").map(|a| its(a).iter().map(|x| (at(x, 0).py_str(), at(x, 1).as_i64().unwrap_or(0) as usize, at(x, 2).as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
    let goal_types = r.get("goal_types").map(|a| its(a).iter().map(|g| (its(at(g, 0)).iter().map(J::py_str).collect(), at(g, 1).as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
    let composes_with = r.get("composes_with").map(|a| its(a).iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    Role { name: gs(e, "name").map(str::to_string), natural, edges, goal_types, composes_with }
}

// =========================================================================================== closure (H6)
/// `MLB.unresolved(lib, expr)`: (token, cause) for every called token without a searchable entry.
pub fn unresolved(lib: &Lib, expr: &J) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for t in tokens_in(expr) {
        let e = lib.get_tok(&t);
        if searchable(e.as_ref()) { continue; }
        let cause = if e.is_some() {
            "non-searchable".to_string()
        } else if let Some(r) = lib.removed.get(&t) {
            format!("removed in {} ({})", r.get("world").map_or("None".into(), J::py_str), r.get("why").map_or("None".into(), J::py_str))
        } else {
            "absent from the library".to_string()
        };
        out.push((t, cause));
    }
    out
}

/// `MLB.closure_violations(lib)`.
pub fn closure_violations(lib: &Lib) -> Vec<J> {
    let row = |e: &str, t: &str, c: &str| J::Dict(vec![(s("entry"), s(e)), (s("calls"), s(t)), (s("cause"), s(c))]);
    let mut out: Vec<J> = lib.base.closed.iter().map(|(e, t)| row(e, t, "absent from the base")).collect();
    for e in &lib.learned {
        for (t, c) in unresolved(lib, e.get("body_tree").unwrap()) { out.push(row(gs(e, "token").unwrap_or(""), &t, &c)); }
    }
    out
}

/// `MLB.assert_closed(lib, where)`: counted; Err("AssertionError: ...") on a violation. A v1 library
/// is not checked (the v1 engine has no case H6).
pub fn assert_closed(lib: &Lib, where_: &str) -> R<()> {
    if lib.v1 { return Ok(()); }
    CLOSURE.with(|c| { let (a, b) = c.get(); c.set((a + 1, b)); });
    let bad = closure_violations(lib);
    if !bad.is_empty() {
        CLOSURE.with(|c| { let (a, b) = c.get(); c.set((a, b + 1)); });
        return Err(format!("AssertionError: library not closed under reference after {where_}: {}", J::List(bad.into_iter().take(5).collect()).repr()));
    }
    Ok(())
}

// =========================================================================================== decoys (poc_dm_dreams)
const WORDS40: [&str; 40] = ["red", "blue", "green", "yes", "no", "on", "off", "up", "down", "big", "small", "hot", "cold", "left", "right",
    "candy", "wait", "ok", "fail", "open", "shut", "tik", "tok", "bip", "bop", "zu", "ka", "mo", "ri", "even",
    "odd", "high", "low", "go", "stop", "ping", "pong", "lit", "dark", "true"];
const AZ: &str = "abcdefghijklmnopqrstuvwxyz";

fn consts_for(t: &str, rng: &mut Random) -> Option<J> {
    match t {
        "int" => {
            let c = [0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 5];
            Some(cst(J::Int(c[rng.choice_index(c.len()).unwrap()])))
        }
        "bool" => Some(cst(J::Bool(rng.random() < 0.5))),
        "str" => {
            let az: Vec<char> = AZ.chars().collect();
            if rng.random() < 0.5 { return Some(cst(J::Str(az[rng.choice_index(26).unwrap()].to_string()))); }
            if rng.random() < 0.5 { return Some(cst(s(WORDS40[rng.choice_index(40).unwrap()]))); }
            let k = rng.randint(1, 3).unwrap();
            Some(cst(J::Str((0..k).map(|_| az[rng.choice_index(26).unwrap()]).collect())))
        }
        _ => None,
    }
}

fn arg_name(a: &Arg) -> &'static str { match a { Arg::V(t) => t.name(), Arg::L(k) => k.name() } }

/// `D.gen_expr(t, size, vtypes, rng, lam_ok, prims=BASE_PRIMS, depth)` (no token registered).
pub fn gen_expr(t: &str, size: i64, vt: &VT, rng: &mut Random, lam_ok: bool, depth: i64) -> Option<J> {
    let vs: Vec<&String> = vt.0.iter().filter(|(_, x)| x == t).map(|(n, _)| n).collect();
    if size <= 1 || depth > 6 {
        if !vs.is_empty() && (rng.random() < 0.75 || !["int", "bool", "str"].contains(&t)) {
            return Some(var(vs[rng.choice_index(vs.len()).unwrap()]));
        }
        if let Some(c) = consts_for(t, rng) { return Some(c); }
        return if vs.is_empty() { None } else { Some(var(vs[rng.choice_index(vs.len()).unwrap()])) };
    }
    let vals: Vec<&str> = vt.0.iter().map(|(_, x)| x.as_str()).collect();
    let have = |a: &str| vals.contains(&a) || ["int", "bool", "str"].contains(&a);
    let mut cands: Vec<Prim> = Vec::new();
    for &(p, _, ret, args) in PRIMS {
        if ret.name() != t { continue; }
        if !lam_ok && p.is_ho() { continue; }
        if args.iter().any(|a| matches!(a, Arg::V(_)) && !have(arg_name(a))) { continue; }
        if args.iter().any(|a| matches!(a, Arg::V(super::lang::Ty::LInt | super::lang::Ty::LStr)) && !vals.contains(&arg_name(a))) { continue; }
        if args.len() as i64 + 1 > size + 1 { continue; }
        cands.push(p);
    }
    if cands.is_empty() { return gen_expr(t, 1, vt, rng, lam_ok, depth + 1); }
    let p = cands[rng.choice_index(cands.len()).unwrap()];
    build(p, size, vt, rng, lam_ok, depth)
}

fn build(p: Prim, size: i64, vt: &VT, rng: &mut Random, lam_ok: bool, depth: i64) -> Option<J> {
    let args = p.args();
    let rem = (args.len() as i64).max(size - 1);
    let parts = rand_split(rem, args.len() as i64, rng);
    let mut out = vec![s(p.name())];
    for (a, sz) in args.iter().zip(parts) {
        match a {
            Arg::L(k) => {
                let bv = VT(k.vars().iter().map(|&x| (super::lang::sym_name(x), "int".to_string())).collect::<Vec<_>>());
                let bv = match k { LamKind::Fc => VT(vec![("c".into(), "str".into())]), _ => bv };
                let body = gen_expr(k.ret().name(), sz.max(1), &bv, rng, false, depth + 1)?;
                out.push(tup(vec![s("lam"), body]));
            }
            Arg::V(t) => out.push(gen_expr(t.name(), sz, vt, rng, lam_ok, depth + 1)?),
        }
    }
    Some(tup(out))
}

fn rand_split(n: i64, k: i64, rng: &mut Random) -> Vec<i64> {
    if k == 1 { return vec![n]; }
    let cuts: Vec<i64> = if n > k - 1 && n > 1 {
        let mut c: Vec<i64> = rng.sample_indices((n - 1) as usize, (k - 1) as usize).unwrap().into_iter().map(|i| i as i64 + 1).collect();
        c.sort();
        c
    } else {
        (1..k).collect()
    };
    let mut lo = vec![0];
    lo.extend(cuts.iter().copied());
    let mut hi = cuts.clone();
    hi.push(n);
    lo.iter().zip(hi.iter()).map(|(a, b)| (b - a).max(1)).collect()
}


/// `D.simplify(e, envs)` (fold_vars=True), evaluated with no token registered.
pub fn simplify(lib: &library::Library, e: &J, envs: &[Vec<(String, Option<J>)>]) -> R<J> {
    let h = head(e);
    if matches!(h, "var" | "const" | "lam") { return Ok(e.clone()); }
    let Some(p) = Prim::by_name(h) else { return Ok(e.clone()) };
    let mut args = Vec::new();
    for (k, a) in p.args().iter().zip(its(e).iter().skip(1)) {
        args.push(if matches!(k, Arg::L(_)) { a.clone() } else { simplify(lib, a, envs)? });
    }
    let mut e2v = vec![s(h)];
    e2v.extend(args.iter().cloned());
    let e2 = tup(e2v);
    let vals: Vec<Option<J>> = envs.iter().map(|en| evaluate(lib, &e2, en)).collect();
    let v = vals.first().ok_or("IndexError: list index out of range")?.clone();
    if let Some(v0) = &v {
        if vals.iter().all(|x| x.as_ref() == Some(v0)) && matches!(v0, J::Int(_) | J::Bool(_) | J::Str(_) | J::Big(_)) {
            return Ok(cst(v0.clone()));
        }
    }
    for (k, a) in p.args().iter().zip(args.iter()) {
        if matches!(k, Arg::L(_)) || *k != Arg::V(p.ret()) { continue; }
        let av: Vec<Option<J>> = envs.iter().map(|en| evaluate(lib, a, en)).collect();
        if av == vals { return Ok(a.clone()); }
    }
    Ok(e2)
}

/// `MLB.make_decoy(e, rng)`.
pub fn make_decoy(lib: &library::Library, e: &J, rng: &mut Random, tries: usize) -> R<Option<J>> {
    let params = gl(e, "params");
    let vt = VT::holes(&params);
    let body0 = e.get("body_tree").ok_or("KeyError: 'body_tree'")?;
    let target = node_count(body0) as i64;
    let rref = probe_table(lib, e)?;
    let ret = e.get("ret").map(J::py_str).unwrap_or_default();
    let vset: HashSet<&str> = vt.0.iter().map(|(n, _)| n.as_str()).collect();
    for _ in 0..tries {
        let off = [-1i64, 0, 0, 1][rng.choice_index(4).unwrap()];
        let sz = (target + off).max(2);
        let Some(body) = gen_expr(&ret, sz, &vt, rng, true, 0) else { continue };
        if type_of_expr(&body, &vt, None).as_deref() != Some(ret.as_str()) { continue; }
        let fv = free_vars(&body);
        if fv.iter().map(|x| x.as_str()).collect::<HashSet<_>>() != vset { continue; }
        let name = format!("decoy of {}", e.get("name").map(J::py_str).unwrap_or_default());
        let mut d = J::Dict(vec![(s("id"), s("decoy")), (s("token"), s("t_decoy")), (s("name"), s(&name)), (s("provenance"), s("decoy")),
            (s("kind"), s("func")), (s("params"), strs(&params)), (s("ret"), e.get("ret").cloned().unwrap_or(J::Null)),
            (s("body_tree"), body.clone()), (s("body"), s(&body.repr()))]);
        let tab = probe_table(lib, &d)?;
        let defined = tab.iter().filter(|v| v.is_some()).count() as f64 / tab.len() as f64;
        let distinct: HashSet<String> = tab.iter().filter(|v| v.is_some()).map(vcanon).collect();
        if defined < 0.6 || distinct.len() < 3 || tab == rref { continue; }
        let cols: Vec<Vec<J>> = params.iter().map(|t| random_inputs(t, &mut Random::new(7), 24, -30, 60)).collect();
        let n = cols.iter().map(|c| c.len()).min().unwrap_or(0);
        let envs: Vec<Vec<(String, Option<J>)>> = if cols.is_empty() { vec![] } else {
            (0..n).map(|i| vt.0.iter().zip(cols.iter()).map(|((nm, _), c)| (nm.clone(), Some(c[i].clone()))).collect()).collect()
        };
        let simp = simplify(lib, &body, &envs)?;
        if (node_count(&simp) as i64) < 2i64.max((0.75 * target as f64) as i64) || head(&simp) == "var" { continue; }
        d.set("body", s(&simp.repr()));
        d.set("body_tree", simp);
        return Ok(Some(d));
    }
    Ok(None)
}

// =========================================================================================== the starter
/// `m2_starter_adapter.load_starter(path)`: the record conversion on Python's dicts; which records are
/// kept (conversion and self-tests) is decided by the gated `library::Library::load`.
pub fn starter_entries(path: &str) -> R<Vec<J>> {
    let kept = library::Library::load(path, None)?;
    let keep: HashSet<String> = kept.entries.iter().map(|e| e.token.clone()).collect();
    let text = std::fs::read_to_string(path).map_err(|e| format!("OSError: {path}: {e}"))?;
    let mut out = Vec::new();
    let mut idx = 0;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        idx += 1;
        if !keep.contains(&format!("t_s{idx:04}")) { continue; }
        let rec = J::loads(line)?;
        out.push(convert(&rec, idx)?);
    }
    Ok(out)
}

fn ssubst(e: &J, param: &J, raw: &J, var: &J) -> R<J> {
    Ok(match e {
        J::Tuple(v) => {
            if v.len() == 2 && v[0].as_str() == Some("param") {
                if let J::Str(n) = &v[1] { return param.get(n).cloned().ok_or_else(|| format!("KeyError: '{n}'")); }
            }
            if v.len() == 3 && v[0].as_str() == Some("rawparam") {
                if let J::Str(n) = &v[1] { return num_add(raw.get(n).ok_or_else(|| format!("KeyError: '{n}'"))?, &v[2]); }
            }
            if v.len() == 2 && v[0].as_str() == Some("var") {
                if let J::Str(n) = &v[1] { if let Some(r) = var.get(n) { return Ok(r.clone()); } }
            }
            J::Tuple(v.iter().map(|x| ssubst(x, param, raw, var)).collect::<R<_>>()?)
        }
        J::Dict(d) => J::Dict(d.iter().map(|(k, x)| Ok((k.clone(), ssubst(x, param, raw, var)?))).collect::<R<_>>()?),
        o => o.clone(),
    })
}

fn dict_set(d: &mut J, k: &str, v: J) { d.set(k, v) }

/// `m2_starter_adapter.convert(rec, idx)` for a record that converts.
pub fn convert(rec: &J, idx: usize) -> R<J> {
    let prog = loads_tree(rec.get("program").ok_or("KeyError: 'program'")?)?;
    let scope = rec.get("scope").cloned().unwrap_or(J::dict());
    let inputs: Vec<J> = scope.get("inputs").map(|v| its(v).to_vec()).unwrap_or_default();
    let params: Vec<J> = rec.get("params").map(|v| its(v).to_vec()).unwrap_or_default();
    let out_t = scope.get("output").and_then(|o| o.get("type")).cloned().unwrap_or(J::Null);
    let mut defaults = J::dict();
    for p in &params { dict_set(&mut defaults, &p.get("name").map(J::py_str).unwrap_or_default(), p.get("default").cloned().unwrap_or(J::Null)); }
    let name = rec.get("name").cloned().ok_or("KeyError: 'name'")?;
    let id = s(&format!("s{idx:04}"));
    let token = s(&format!("t_s{idx:04}"));
    let is_machine = matches!(head(&prog), "scan_vis" | "scan_hid");
    if is_machine {
        let pc = J::Dict(match &defaults { J::Dict(d) => d.iter().map(|(k, v)| (k.clone(), cst(v.clone()))).collect(), _ => vec![] });
        let node = ssubst(&prog, &pc, &defaults, &J::dict())?;
        let vis = head(&node) == "scan_vis";
        let acts = if vis {
            match at(&node, 2) { J::Dict(d) => J::List(d.iter().map(|(k, _)| k.clone()).collect()), _ => J::Null }
        } else {
            let mut a = J::Null;
            'o: for i in &inputs {
                for k in ["choices", "alphabet", "elems", "actions", "values"] {
                    if let Some(v) = i.get(k) {
                        if v.truthy() {
                            a = match v { J::Str(st) => J::List(st.chars().map(|c| J::Str(c.to_string())).collect()), J::List(l) | J::Tuple(l) => J::List(l.clone()),
                                          J::Dict(d) => J::List(d.iter().map(|(k, _)| k.clone()).collect()), o => o.clone() };
                            break 'o;
                        }
                    }
                }
            }
            a
        };
        let seq_t = inputs.iter().find(|i| gs(i, "name") == Some("seq")).and_then(|i| i.get("type").cloned()).unwrap_or(J::Null);
        let e = J::Dict(vec![(s("id"), id), (s("token"), token), (s("name"), name), (s("provenance"), s("base:starter")),
            (s("kind"), s("machine")), (s("params"), J::list()), (s("ret"), out_t), (s("body_tree"), node.clone()), (s("body"), s(&node.repr())),
            (s("machine"), J::Dict(vec![(s("actions"), acts), (s("shape"), s(if vis { "vis" } else { "hid" })), (s("action_values"), s("self")),
                                        (s("numeric"), J::Bool(seq_t.as_str() == Some("lint")))]))]);
        return common(e, rec);
    }
    let mut holes = J::dict();
    let mut types: Vec<String> = Vec::new();
    for (i, inp) in inputs.iter().enumerate() {
        dict_set(&mut holes, &inp.get("name").map(J::py_str).unwrap_or_default(), var(HOLES[i]));
        types.push(inp.get("type").map(J::py_str).unwrap_or_default());
    }
    let mut pmap = J::dict();
    let mut natural: Vec<(usize, Vec<J>)> = Vec::new();
    for p in &params {
        let mut nat = vec![p.get("default").cloned().unwrap_or(J::Null)];
        for k in ["range", "choices"] { if let Some(v) = p.get(k) { if v.truthy() { nat.extend(its(v).iter().cloned()); } } }
        let nat: Vec<J> = nat.iter().enumerate().filter(|(j, v)| !v.is_null() && !contains(&nat[..*j], v)).map(|(_, v)| v.clone()).collect();
        let pn = p.get("name").map(J::py_str).unwrap_or_default();
        let pt = gs(p, "type");
        if types.len() < MAX_HOLES && pt.is_some_and(|t| VALUE_TYPES.contains(&t)) {
            dict_set(&mut pmap, &pn, var(HOLES[types.len()]));
            natural.push((types.len(), nat));
            types.push(pt.unwrap().to_string());
        } else {
            dict_set(&mut pmap, &pn, cst(p.get("default").cloned().unwrap_or(J::Null)));
        }
    }
    let body = ssubst(&prog, &pmap, &defaults, &holes)?;
    let mut pd = J::dict();
    for (i, nat) in &natural { pd.set(HOLES[*i], nat.first().cloned().ok_or("IndexError: list index out of range")?); }
    let mut e = J::Dict(vec![(s("id"), id), (s("token"), token), (s("name"), name), (s("provenance"), s("base:starter")),
        (s("kind"), s("func")), (s("params"), strs(&types)), (s("ret"), out_t), (s("body_tree"), body.clone()), (s("body"), s(&body.repr())),
        (s("param_defaults"), pd)]);
    let names: Vec<String> = inputs.iter().map(|i| i.get("name").map(J::py_str).unwrap_or_default()).collect();
    let ptext = gs(rec, "program").unwrap_or("");
    if names.iter().any(|n| n == "seq") && (ptext.contains("scan_hid") || ptext.contains("scan_vis")) {
        e.set("seq_hole", J::Int(names.iter().position(|n| n == "seq").unwrap() as i64));
    }
    let mut e = common(e, rec)?;
    let nat = J::Dict(natural.into_iter().map(|(k, v)| (s(&k.to_string()), J::List(v))).collect());
    e.get_mut("role").unwrap().set("natural", nat);
    Ok(e)
}

fn common(mut e: J, rec: &J) -> R<J> {
    e.set("category", rec.get("category").cloned().unwrap_or(J::Null));
    let scope = rec.get("scope").cloned().unwrap_or(J::dict());
    let tc = match scope.get("holds_when") { Some(v) if v.truthy() => v.clone(), _ => s("the mechanism reproduces the current world's evidence, checked with probes chosen for it") };
    e.set("scope", J::Dict(vec![(s("domain"), scope.clone()), (s("truth_condition"), tc)]));
    let role = rec.get("role").cloned().unwrap_or(J::dict());
    let g = |k: &str, d: J| role.get(k).cloned().unwrap_or(d);
    e.set("role", J::Dict(vec![(s("purpose"), g("purpose", J::Null)), (s("composes_with"), g("composes_with", J::list())),
        (s("feeds"), g("feeds", J::list())), (s("fed_by"), g("fed_by", J::list())), (s("tags"), g("tags", J::list())),
        (s("author_signature"), g("signature", J::Null))]));
    e.set("self_test", rec.get("self_test").cloned().unwrap_or(J::list()));
    finish(&mut e)?;
    Ok(e)
}

#[cfg(test)]
mod tests {
    //! O14 and O15 (phase 3 review, phase 4 condition 8). Expected values printed by the Python
    //! reference (m2v2 8d905d46, CPython 3.12.4, PYTHONHASHSEED=0) for the same three-entry library.
    use super::*;
    use crate::disc::interp::call_entry;
    use crate::disc::provisional;

    fn three() -> Lib {
        let mut lib = Lib::empty_base();
        for t in [
            r#"{"id": "a0001", "token": "t_a0001", "provenance": "acquired", "kind": "func", "params": ["int"], "ret": "int", "body": "('add', ('var', 'h0'), ('const', 1000))", "uses": 1, "name": "é big", "learned": {"seed": 12345678901234567890, "x": -0.0}}"#,
            r#"{"id": "a0002", "token": "t_a0002", "provenance": "acquired", "kind": "func", "params": ["int"], "ret": "int", "body": "('ite_i', ('le', ('var', 'h0'), ('const', 0)), ('t_a0001', ('var', 'h0')), ('mul', ('var', 'h0'), ('const', 2)))", "uses": 2.0, "status": "provisional"}"#,
            r#"{"id": "a0003", "token": "t_a0003", "provenance": "acquired", "kind": "func", "params": ["int"], "ret": "int", "body": "('ite_i', ('le', ('var', 'h0'), ('const', 0)), ('t_zz', ('var', 'h0')), ('var', 'h0'))", "weight_override": 0.1, "searchable": false}"#,
        ] {
            let mut e = J::loads(t).unwrap();
            finish(&mut e).unwrap();
            lib.learned.push(e);
        }
        lib
    }

    fn calls(lib: &Lib, t: &str) -> Vec<Option<i64>> {
        let (l, _) = lib.install().unwrap();
        let ix = l.by_token[t];
        [-3, 0, 4].iter().map(|&x| call_entry(&l, ix, &[Some(Value::Int(x))]).and_then(|v| v.as_int())).collect()
    }

    #[test]
    fn o14_hash_weights_and_snapshot_equal_python() {
        let lib = three();
        assert_eq!(lib.hash().unwrap(), "08b92116286fde71");
        let w: Vec<String> = lib.weights().unwrap().iter().map(|(t, v)| format!("{t}={}", v.repr())).collect();
        assert_eq!(w, ["t_a0001=2.0", "t_a0002=0.1875", "t_a0003=0.1"]);
        let text = lib.snapshot().unwrap().dumps_with(false, Some(1));
        assert_eq!(text.len(), 1905);
        assert_eq!(sha_text(&text), "ac5bf781d904cbe7639bc748f280cbd84f5d8224180c808434ff80a19ea844d5");
        // a save read back is the same state (ints stay ints, the big int and -0.0 survive)
        let p = std::env::temp_dir().join(format!("o14_{}.json", std::process::id()));
        let p = p.to_str().unwrap();
        lib.save(p).unwrap();
        let mut back = Lib::empty_base();
        back.load_learned(p, false).unwrap();
        assert_eq!(back.snapshot().unwrap().dumps_with(false, Some(1)), text);
        assert_eq!(back.hash().unwrap(), "08b92116286fde71");
        let _ = std::fs::remove_file(p);
    }

    fn sha_text(t: &str) -> String { Sha256::digest(t.as_bytes()).iter().map(|b| format!("{b:02x}")).collect() }

    #[test]
    fn o15_tokens_follow_library_changes() {
        let mut lib = three();
        // install: B calls A (installed earlier), C calls an absent token in a lazy branch
        assert_eq!(lib.ordered_func_tokens().unwrap(), ["t_a0001", "t_a0002", "t_a0003"]);
        assert_eq!(calls(&lib, "t_a0002"), [Some(997), Some(1000), Some(8)]);
        assert_eq!(calls(&lib, "t_a0003"), [None, None, Some(4)]);
        // non-searchable entries are installed but count as absent for reference
        assert_eq!(unresolved(&lib, &loads_tree(&s("('t_a0003', ('var', 'x'))")).unwrap()), [("t_a0003".to_string(), "non-searchable".to_string())]);
        // removal (design S): A and its caller B leave; a fresh install has neither token, C still works
        let mut out = Vec::new();
        provisional::remove(&mut lib, "t_a0001", "test", &mut out, &s("w"), &J::Int(3));
        assert_eq!(J::List(out).repr(), "[{'token': 't_a0001', 'event': 'removed', 'why': 'test'}, {'token': 't_a0002', 'event': 'removed', 'why': 'calls removed t_a0001'}]");
        assert_eq!(lib.removed.repr(), "{'t_a0001': {'why': 'test', 'world': 'w', 'run_index': 3}, 't_a0002': {'why': 'calls removed t_a0001', 'world': 'w', 'run_index': 3}}");
        assert_eq!(lib.hash().unwrap(), "50b10ca95f74ad70");
        let (l, st) = lib.install().unwrap();
        assert!(!l.by_token.contains_key("t_a0001") && !l.by_token.contains_key("t_a0002"));
        assert_eq!(st.tokens.len(), 1);
        assert_eq!(calls(&lib, "t_a0003"), [None, None, Some(4)]);
        let e = assert_closed(&lib, "t").unwrap_err();
        assert_eq!(e, "AssertionError: library not closed under reference after t: [{'entry': 't_a0003', 'calls': 't_zz', 'cause': 'absent from the library'}]");
        // a removed token cited by an admission candidate is reported with its removal
        let u = unresolved(&lib, &loads_tree(&s("('t_a0002', ('var', 'x'))")).unwrap());
        assert_eq!(u[0].1, "removed in w (calls removed t_a0001)");
    }

    #[test]
    fn o15_views_reinstall() {
        let mut lib = three();
        lib.learned[0].set("sources", J::List(vec![s("wA")]));
        // C calls an absent token: any closure check on a view that keeps it raises, as Python's does
        assert!(lib.exclude_world("wA").err().unwrap().starts_with("AssertionError: library not closed under reference after exclude_world"));
        lib.learned.pop();
        // excluding wA drops A and, transitively (B calls A), B; the view installs no learned token
        let v = lib.exclude_world("wA").unwrap().unwrap();
        assert!(v.learned.is_empty() && v.install().unwrap().1.tokens.is_empty());
        assert!(lib.exclude_world("wB").unwrap().is_none());
        // without_provisional drops B (provisional) and keeps A; the view installs A and C only
        let v = lib.without_provisional().unwrap().unwrap();
        let (l, _) = v.install().unwrap();
        assert!(l.by_token.contains_key("t_a0001") && !l.by_token.contains_key("t_a0002"));
        // without(A): A inlined into B; B keeps its function with no token call
        let w = lib.without("t_a0001").unwrap();
        assert_eq!(gs(&w.learned[0], "body"), Some("('ite_i', ('le', ('var', 'h0'), ('const', 0)), ('add', ('var', 'h0'), ('const', 1000)), ('mul', ('var', 'h0'), ('const', 2)))"));
        assert_eq!(calls(&w, "t_a0002"), [Some(997), Some(1000), Some(8)]);
    }
}
