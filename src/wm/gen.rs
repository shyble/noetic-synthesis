//! Program and input generators. The scopes, their samplers and the random well-typed program
//! generator are ported from the JE stage A data code (`emb::rules`, `emb::world`, branch rustemb)
//! without change of behaviour; the `Choice` scope, the typed positions and the sub-tree mutation are
//! new.

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value as SJ;

use crate::disc::lang::{Arg, LamKind, Prim, Ty, PRIMS};
use crate::disc::library::{free_vars, Library};
use crate::disc::lit::Lit;
use crate::disc::trace2;
use crate::disc::value::Value;

// --------------------------------------------------------------------------------------- scopes
#[derive(Clone, Debug)]
pub enum Scope {
    Int { lo: i64, hi: i64 },
    Bool,
    Str { len: (usize, usize), chars: Vec<char>, words: bool },
    LInt { len: (usize, usize), lo: i64, hi: i64, alphabet: Option<Vec<i64>> },
    LStr { len: (usize, usize) },
    /// One of a fixed set of values (a starter parameter's natural values; not in the JE code).
    Choice(Vec<Value>),
}

const WORDS: &[&str] = &["apple", "tree", "stone", "river", "cat", "dog", "sun", "moon", "green", "light", "house", "bird", "road", "fish", "rain",
    "wind", "egg", "ice", "owl", "blue", "red", "star", "sand", "leaf", "hill", "book", "lamp", "door", "milk", "salt"];

fn charset(name: &str) -> Vec<char> {
    let lower: Vec<char> = ('a'..='z').collect();
    let upper: Vec<char> = ('A'..='Z').collect();
    let digits: Vec<char> = ('0'..='9').collect();
    let cat = |v: &[&[char]]| v.iter().flat_map(|x| x.iter().copied()).collect::<Vec<char>>();
    match name {
        "upper" => upper,
        "letters" => cat(&[&lower, &upper]),
        "digits" => digits,
        "lowerdigit" => cat(&[&lower, &digits]),
        "binary" => vec!['0', '1'],
        "dna" => vec!['A', 'C', 'G', 'T'],
        "lowerspace" | "spaced" => cat(&[&lower, &[' ']]),
        "text" | "printable" => cat(&[&lower, &upper, &digits, &[' ', '.', ',', '!', '?']]),
        "punct" => vec!['.', ',', '!', '?', ';', ':', '-'],
        "email" => cat(&[&lower, &['@', '.']]),
        "file" => cat(&[&lower, &['.', '_']]),
        "html" => cat(&[&lower, &['<', '>', '/']]),
        _ => lower,
    }
}

fn pair(v: &SJ) -> Option<(i64, i64)> { Some((v.get(0)?.as_i64()?, v.get(1)?.as_i64()?)) }

impl Scope {
    pub fn default_for(t: Ty) -> Scope {
        match t {
            Ty::Int => Scope::Int { lo: -20, hi: 100 },
            Ty::Bool => Scope::Bool,
            Ty::Str => Scope::Str { len: (0, 8), chars: charset("letters"), words: false },
            Ty::LInt => Scope::LInt { len: (0, 8), lo: -10, hi: 50, alphabet: None },
            Ty::LStr => Scope::LStr { len: (0, 5) },
        }
    }

    /// From a starter scope input (`{"type", "range", "len", "charset", "alphabet", "vocab"}`).
    pub fn from_starter(i: &SJ) -> Option<Scope> {
        let t = Ty::parse(i["type"].as_str()?)?;
        let len = pair(&i["len"]).map(|(a, b)| (a.max(0) as usize, b.max(0) as usize));
        Some(match t {
            Ty::Int => { let (lo, hi) = pair(&i["range"]).unwrap_or((-100, 100)); Scope::Int { lo, hi } }
            Ty::Bool => Scope::Bool,
            Ty::Str => {
                let chars = match &i["alphabet"] {
                    SJ::Array(a) => a.iter().filter_map(|c| c.as_str().and_then(|s| s.chars().next())).collect(),
                    _ => charset(i["charset"].as_str().unwrap_or("lower")),
                };
                Scope::Str { len: len.unwrap_or((0, 8)), chars, words: i["vocab"].is_string() }
            }
            Ty::LInt => {
                let alphabet = i["alphabet"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect::<Vec<_>>());
                let (lo, hi) = pair(&i["range"]).unwrap_or((-10, 50));
                Scope::LInt { len: len.unwrap_or((0, 8)), lo, hi, alphabet }
            }
            Ty::LStr => Scope::LStr { len: len.unwrap_or((0, 5)) },
        })
    }

    pub fn sample(&self, r: &mut ChaCha8Rng) -> Value {
        match self {
            Scope::Int { lo, hi } => {
                // log-spread within wide ranges, so that small values are drawn as well as large ones
                if hi - lo > 1000 && r.gen_bool(0.5) {
                    let span = (hi - lo) as f64;
                    Value::Int(lo + (span.powf(r.gen_range(0.0..1.0)) as i64).min(hi - lo))
                } else {
                    Value::Int(r.gen_range(*lo..=*hi))
                }
            }
            Scope::Bool => Value::Bool(r.gen_bool(0.5)),
            Scope::Str { len, chars, words } => {
                if *words { return Value::str(WORDS[r.gen_range(0..WORDS.len())]); }
                let n = r.gen_range(len.0..=len.1.max(len.0));
                Value::str(&(0..n).map(|_| chars[r.gen_range(0..chars.len().max(1))]).collect::<String>())
            }
            Scope::LInt { len, lo, hi, alphabet } => {
                let n = r.gen_range(len.0..=len.1.max(len.0)).min(40);
                Value::list((0..n).map(|_| Value::Int(match alphabet {
                    Some(a) if !a.is_empty() => a[r.gen_range(0..a.len())],
                    _ => r.gen_range(*lo..=*hi),
                })).collect())
            }
            Scope::LStr { len } => {
                let n = r.gen_range(len.0..=len.1.max(len.0)).min(40);
                Value::list((0..n).map(|_| Value::str(WORDS[r.gen_range(0..WORDS.len())])).collect())
            }
            Scope::Choice(v) => v[r.gen_range(0..v.len())].clone(),
        }
    }
}

// --------------------------------------------------------------------------------------- inputs
fn ty_template(t: Ty) -> Lit {
    match t {
        Ty::Int => Lit::Int(0),
        Ty::Bool => Lit::Bool(false),
        Ty::Str => Lit::Str("s".into()),
        Ty::LInt => Lit::List(vec![Lit::Int(0)]),
        Ty::LStr => Lit::List(vec![Lit::Str("s".into())]),
    }
}

/// The trace v2 generator's template for a signature: the type's value, or a tuple of them.
pub fn template(params: &[Ty]) -> Lit {
    if params.len() == 1 { ty_template(params[0]) } else { Lit::Tuple(params.iter().map(|t| ty_template(*t)).collect()) }
}

/// The hole values of a generated input (a tuple for several holes).
pub fn unpack(x: &Lit, n: usize) -> Option<Vec<Value>> {
    match (n, x) {
        (1, _) => Some(vec![Value::from_lit(x)?]),
        (_, Lit::Tuple(v)) if v.len() == n => v.iter().map(Value::from_lit).collect(),
        (0, _) => Some(vec![]),
        _ => None,
    }
}

/// The fixed probe inputs of a signature: trace v2's generated inputs for its shape (seeded by the
/// shape, so every program of a signature, and A's executions of that shape, meet the same inputs).
pub fn probe_inputs(params: &[Ty]) -> Vec<Vec<Value>> {
    if params.is_empty() { return vec![vec![]]; }
    trace2::gen_inputs(&template(params)).iter().filter_map(|x| unpack(x, params.len())).collect()
}

/// Up to `k` distinct inputs drawn from per-hole scopes.
pub fn scope_inputs(scopes: &[Scope], r: &mut ChaCha8Rng, k: usize) -> Vec<Vec<Value>> {
    let mut out: Vec<Vec<Value>> = Vec::new();
    for _ in 0..k * 4 {
        if out.len() >= k { break; }
        let x: Vec<Value> = scopes.iter().map(|s| s.sample(r)).collect();
        if !out.iter().any(|y| y.iter().zip(&x).all(|(a, b)| a.same(b))) { out.push(x); }
    }
    out
}

// --------------------------------------------------------------------------------------- random programs
pub fn var(n: &str) -> Lit { Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.into())]) }
pub fn cnst(v: Lit) -> Lit { Lit::Tuple(vec![Lit::Str("const".into()), v]) }
pub fn app(h: &str, args: Vec<Lit>) -> Lit { let mut v = vec![Lit::Str(h.into())]; v.extend(args); Lit::Tuple(v) }
pub fn lam(b: Lit) -> Lit { Lit::Tuple(vec![Lit::Str("lam".into()), b]) }

fn rand_leaf(r: &mut ChaCha8Rng, ty: Ty, vars: &[(String, Ty)]) -> Option<Lit> {
    let vs: Vec<&String> = vars.iter().filter(|(_, t)| *t == ty).map(|(n, _)| n).collect();
    if !vs.is_empty() && (r.gen_bool(0.7) || !matches!(ty, Ty::Int | Ty::Str | Ty::Bool)) { return Some(var(vs[r.gen_range(0..vs.len())])); }
    match ty {
        Ty::Int => Some(cnst(Lit::Int([0, 1, 2, 3, 5, 10, -1][r.gen_range(0..7)]))),
        Ty::Str => Some(cnst(Lit::Str(["a", " ", "x", ""][r.gen_range(0..4)].into()))),
        Ty::Bool => Some(cnst(Lit::Bool(r.gen_bool(0.5)))),
        _ => None,
    }
}

fn lam_vars(k: LamKind) -> Vec<(&'static str, Ty)> {
    match k { LamKind::Fu | LamKind::Fp => vec![("v", Ty::Int)], LamKind::Fb => vec![("s", Ty::Int), ("a", Ty::Int)], LamKind::Fc => vec![("c", Ty::Str)] }
}

/// The variables a lambda body of kind `k` may use: the holes, and the lambda's own variables.
fn lam_scope(vars: &[(String, Ty)], k: LamKind) -> Vec<(String, Ty)> {
    let mut lv: Vec<(String, Ty)> = vars.iter().filter(|(n, _)| n.starts_with('h')).cloned().collect();
    for (n, t) in lam_vars(k) { lv.push((n.to_string(), t)); }
    lv
}

/// A random well-typed primitive program of return type `ty` (depth at most `d`).
pub fn rand_prog(r: &mut ChaCha8Rng, ty: Ty, d: usize, vars: &[(String, Ty)]) -> Option<Lit> {
    if d == 0 || r.gen_bool(0.25) { if let Some(l) = rand_leaf(r, ty, vars) { return Some(l); } }
    if d == 0 { return None; }
    let cands: Vec<&(Prim, &str, Ty, &[Arg])> = PRIMS.iter().filter(|p| p.2 == ty && !matches!(p.0, Prim::IterCount | Prim::IterFinal)).collect();
    for _ in 0..8 {
        let p = cands[r.gen_range(0..cands.len())];
        let mut args = Vec::new();
        let mut ok = true;
        for a in p.3.iter() {
            let x = match a {
                Arg::V(t) => rand_prog(r, *t, d - 1, vars),
                Arg::L(k) => rand_prog(r, k.ret(), d.saturating_sub(1).max(1), &lam_scope(vars, *k)).map(lam),
            };
            match x { Some(x) => args.push(x), None => { ok = false; break; } }
        }
        if ok { return Some(app(p.1, args)); }
    }
    rand_leaf(r, ty, vars)
}

pub const RANDOM_SIGS: &[&[Ty]] = &[&[Ty::Int], &[Ty::Int, Ty::Int], &[Ty::LInt], &[Ty::Str], &[Ty::LInt, Ty::Int], &[Ty::Str, Ty::Int], &[Ty::Str, Ty::Str]];
pub const RANDOM_RETS: &[Ty] = &[Ty::Int, Ty::Int, Ty::Bool, Ty::Str, Ty::LInt];

pub fn holes(sig: &[Ty]) -> Vec<(String, Ty)> { sig.iter().enumerate().map(|(i, t)| (format!("h{i}"), *t)).collect() }

/// A random program over a random signature that uses every hole (`emb::world::Gen::random`, with the
/// depth drawn from 2 to 4 instead of fixed at 3).
pub fn random_program(r: &mut ChaCha8Rng) -> Option<(Vec<Ty>, Ty, Lit)> {
    let sig = RANDOM_SIGS[r.gen_range(0..RANDOM_SIGS.len())].to_vec();
    let ret = RANDOM_RETS[r.gen_range(0..RANDOM_RETS.len())];
    let d = r.gen_range(2..=4);
    let body = rand_prog(r, ret, d, &holes(&sig))?;
    let fv = free_vars(&body);
    if (0..sig.len()).any(|i| !fv.contains(&format!("h{i}"))) { return None; }
    Some((sig, ret, body))
}

// --------------------------------------------------------------------------------------- typed positions, mutation
/// A sub-tree with the type its position expects and the variables in scope there.
#[derive(Clone, Debug)]
pub struct Pos { pub path: Vec<u8>, pub ty: Ty, pub vars: Vec<(String, Ty)> }

/// Every sub-tree whose expected type is known: the root, the value arguments of primitive and token
/// applications, and lambda bodies (path to the body). Tables, thresholds and machines are positions
/// themselves but are not entered.
pub fn positions(e: &Lit, ret: Ty, vars: &[(String, Ty)], lib: &Library) -> Vec<Pos> {
    let mut out = Vec::new();
    fn go(e: &Lit, ty: Ty, vars: &[(String, Ty)], lib: &Library, path: &mut Vec<u8>, out: &mut Vec<Pos>) {
        out.push(Pos { path: path.clone(), ty, vars: vars.to_vec() });
        let Lit::Tuple(v) = e else { return };
        let Some(h) = v.first().and_then(|h| h.as_str()) else { return };
        let kinds: Vec<Arg> = if let Some(p) = Prim::by_name(h) {
            p.args().to_vec()
        } else if let Some(&t) = lib.by_token.get(h) {
            lib.entries[t as usize].params.iter().map(|t| Arg::V(*t)).collect()
        } else {
            return;
        };
        for (i, k) in kinds.iter().enumerate() {
            let Some(a) = v.get(i + 1) else { return };
            path.push(i as u8 + 1);
            match k {
                Arg::V(t) => go(a, *t, vars, lib, path, out),
                Arg::L(lk) => if let (Some("lam"), Some(b)) = (a.head(), a.items().and_then(|x| x.get(1))) {
                    path.push(1);
                    go(b, lk.ret(), &lam_scope(vars, *lk), lib, path, out);
                    path.pop();
                },
            }
            path.pop();
        }
    }
    go(e, ret, vars, lib, &mut Vec::new(), &mut out);
    out
}

pub fn get_at<'a>(root: &'a Lit, path: &[u8]) -> Option<&'a Lit> {
    path.iter().try_fold(root, |n, &i| n.items().and_then(|v| v.get(i as usize)))
}

pub fn replace_at(root: &Lit, path: &[u8], new: Lit) -> Lit {
    if path.is_empty() { return new; }
    let Lit::Tuple(v) = root else { return root.clone() };
    let mut w = v.clone();
    w[path[0] as usize] = replace_at(&v[path[0] as usize], &path[1..], new);
    Lit::Tuple(w)
}

/// A typed mutation: one sub-tree below the root replaced by a random well-typed sub-tree of the same
/// type (depth 1 to 3) over the variables in scope there. Returns the new tree and the path replaced.
pub fn mutate(r: &mut ChaCha8Rng, e: &Lit, ret: Ty, sig: &[Ty], lib: &Library) -> Option<(Lit, Vec<u8>)> {
    let ps: Vec<Pos> = positions(e, ret, &holes(sig), lib).into_iter().filter(|p| !p.path.is_empty()).collect();
    if ps.is_empty() { return None; }
    let p = &ps[r.gen_range(0..ps.len())];
    let d = r.gen_range(1..=3);
    let new = rand_prog(r, p.ty, d, &p.vars)?;
    if Some(&new) == get_at(e, &p.path) { return None; }
    Some((replace_at(e, &p.path, new), p.path.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::lang::Node;
    use crate::disc::prefix;
    use rand::SeedableRng;

    #[test]
    fn random_programs_are_typed_and_use_every_hole() {
        let lib = Library::empty();
        let mut r = ChaCha8Rng::seed_from_u64(7);
        let mut n = 0;
        for _ in 0..500 {
            let Some((sig, ret, body)) = random_program(&mut r) else { continue };
            n += 1;
            assert!(prefix::to_prefix(&body).is_ok());
            assert!(!matches!(Node::compile(&body, &lib), Node::Fail(_)));
            for p in positions(&body, ret, &holes(&sig), &lib) { assert!(get_at(&body, &p.path).is_some()); }
        }
        assert!(n > 100, "{n}");
    }

    #[test]
    fn mutation_replaces_one_typed_subtree() {
        let lib = Library::empty();
        let e = prefix::parse("(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))").unwrap();
        let ps = positions(&e, Ty::Int, &holes(&[Ty::Int, Ty::LInt]), &lib);
        let tys: Vec<(String, Ty)> = ps.iter().map(|p| (super::super::exec::path_text(&p.path), p.ty)).collect();
        assert!(tys.contains(&("2.1".into(), Ty::LInt)) && tys.contains(&("2.1.1.1".into(), Ty::Int)) && tys.contains(&("1.1".into(), Ty::Int)));
        let lam_body = ps.iter().find(|p| p.path == [2, 1, 1, 1]).unwrap();
        assert!(lam_body.vars.iter().any(|(n, _)| n == "v"));
        let mut r = ChaCha8Rng::seed_from_u64(3);
        let mut k = 0;
        for _ in 0..50 {
            if let Some((m, path)) = mutate(&mut r, &e, Ty::Int, &[Ty::Int, Ty::LInt], &lib) {
                k += 1;
                assert_ne!(m, e);
                assert_eq!(replace_at(&m, &path, get_at(&e, &path).unwrap().clone()), e);
            }
        }
        assert!(k > 30);
    }

    #[test]
    fn probe_inputs_follow_the_trace_generator() {
        let a = probe_inputs(&[Ty::Int]);
        assert_eq!(a.len(), trace2::N_GEN);
        let b = probe_inputs(&[Ty::Str, Ty::Int]);
        assert!(b.iter().all(|x| x.len() == 2 && x[0].as_str().is_some() && x[1].as_int().is_some()));
        assert_eq!(probe_inputs(&[Ty::Int]).len(), a.len());
    }
}
