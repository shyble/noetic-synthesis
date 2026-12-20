//! Sketch-and-fill: the proposal head writes a constant the tokeniser cannot carry
//! as a typed hole; Noetic fills the holes from the shown pairs by search, and the filled program is
//! a candidate like any other (admitted only by execution on the shown and the hidden pairs).
//!
//! - **Candidates per hole**, from the shown pairs only, by how many pairs give them, then a fixed
//!   tail: ints (inputs, outputs, y − x, x − y, y + x, exact quotients, then round numbers), strings
//!   (outputs, inputs, the affix that turns an input into its output, the outputs' common prefix and
//!   suffix, and `search::harvest_consts`' frequent output prefixes and suffixes, the discovery
//!   search's own constant harvest), lists (inputs, outputs, their sorted forms, the empty list).
//!   A hole stands for a literal the tokeniser cannot carry, so with `lossy_only` a candidate the
//!   literal tokens could write (a small int, a short printable string) is left out.
//! - **Search:** assignments in order of their candidates' rank sum (all first candidates, then
//!   every assignment one step down, ...), each executed on the shown inputs, at most `budget`
//!   executions; the first assignment that gives every shown output is the candidate program. The
//!   discovery code's abstraction matching (`abstraction::matches`) fits a pattern's holes to a
//!   tree, not to values, so it is not used here.

use std::collections::HashMap;

use crate::disc::interp::{eval, Mode};
use crate::disc::lang::Ty;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::search::harvest_consts;
use crate::disc::value::Value;

use super::comp_readout::{to_val, to_value};
use super::dec_gram::{fill_holes, Sketch, SMALL_INT, STR_MAX};
use super::tasks::Pair;
use super::value::Val;

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct FillCfg {
    /// Executions per sketch.
    pub budget: usize,
    /// Candidates kept per hole.
    pub per_hole: usize,
    /// Leave out the candidates the literal tokens could write.
    pub lossy_only: bool,
}

impl Default for FillCfg {
    fn default() -> Self {
        FillCfg { budget: 64, per_hole: 24, lossy_only: true }
    }
}

/// The outcome of filling one sketch.
#[derive(Clone, Debug)]
pub struct Fill {
    /// The first program that gives every shown output (None: no assignment did, within budget).
    pub program: Option<Lit>,
    pub executions: usize,
    /// No assignment fitted and the budget ended before every assignment was tried.
    pub exhausted: bool,
}

/// A program (tree literal) run on single-hole inputs; failures as `Val::Fail`.
pub fn run_lit(lib: &Library, e: &Lit, xs: &[Value]) -> Vec<Val> {
    let node = lib.compile(e);
    xs.iter().map(|x| to_val(&eval(lib, &node, &mut super::exec::hole_env(std::slice::from_ref(x), None), Mode::Interp))).collect()
}

fn carried_str(s: &str) -> bool {
    s.chars().count() <= STR_MAX && s.chars().all(|c| (' '..='~').contains(&c) && c != '?')
}

struct Counter<T> {
    order: Vec<T>,
    n: HashMap<String, (usize, usize)>,
}

impl<T: Clone> Counter<T> {
    fn new() -> Self {
        Counter { order: Vec::new(), n: HashMap::new() }
    }
    fn add(&mut self, key: String, v: T) {
        let k = self.order.len();
        let e = self.n.entry(key).or_insert_with(|| (0, k));
        if e.1 == k {
            self.order.push(v);
        }
        e.0 += 1;
    }
    fn sorted(self, keys: impl Fn(&T) -> String) -> Vec<T> {
        let mut v: Vec<(usize, usize, T)> = self.order.into_iter().map(|x| { let (c, i) = self.n[&keys(&x)]; (c, i, x) }).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        v.into_iter().map(|x| x.2).collect()
    }
}

fn strs_of(v: &Val, out: &mut Vec<String>) {
    match v {
        Val::Str(s) => out.push(s.clone()),
        Val::List(l) => l.iter().for_each(|x| strs_of(x, out)),
        _ => {}
    }
}

fn common_prefix(a: &str, b: &str) -> String {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).map(|x| x.0).collect()
}

/// The ordered candidates for a hole of type `t`, from the shown pairs.
pub fn candidates(shown: &[Pair], t: Ty, cfg: &FillCfg) -> Vec<Lit> {
    let mut out: Vec<Lit> = match t {
        Ty::Int => {
            let mut c: Counter<i64> = Counter::new();
            for (x, y) in shown {
                let ys = if let Val::Int(y) = y { Some(*y) } else { None };
                for xv in x {
                    if let Val::Int(a) = xv {
                        c.add(a.to_string(), *a);
                        if let Some(b) = ys {
                            for v in [b - a, a - b, a + b] { c.add(v.to_string(), v); }
                            if *a != 0 && b % a == 0 { c.add((b / a).to_string(), b / a); }
                            if b != 0 && a % b == 0 { c.add((a / b).to_string(), a / b); }
                        }
                    }
                }
                if let Some(b) = ys { c.add(b.to_string(), b); }
            }
            let mut v = c.sorted(|x| x.to_string());
            for r in [100, 1000, 10000, 100000, 1000000, 128, 256, 1024, -100, -1000, 99, 999, 65, 70, 75, 80, 90, 200, 365, 500] {
                if !v.contains(&r) { v.push(r); }
            }
            v.into_iter().filter(|i| !cfg.lossy_only || !(SMALL_INT.0..=SMALL_INT.1).contains(i)).map(Lit::Int).collect()
        }
        Ty::Str => {
            let mut c: Counter<String> = Counter::new();
            let ys: Vec<String> = shown.iter().filter_map(|p| if let Val::Str(s) = &p.1 { Some(s.clone()) } else { None }).collect();
            for (x, y) in shown {
                if let Val::Str(yy) = y {
                    c.add(yy.clone(), yy.clone());
                    for xv in x {
                        if let Val::Str(xx) = xv {
                            if let Some(s) = yy.strip_prefix(xx.as_str()) { c.add(s.to_string(), s.to_string()); }
                            if let Some(s) = yy.strip_suffix(xx.as_str()) { c.add(s.to_string(), s.to_string()); }
                        }
                    }
                }
                let mut xs = Vec::new();
                for xv in x { strs_of(xv, &mut xs); }
                for s in xs { c.add(s.clone(), s); }
            }
            if let Some(first) = ys.first() {
                let p = ys.iter().fold(first.clone(), |acc, y| common_prefix(&acc, y));
                let rev: Vec<String> = ys.iter().map(|y| y.chars().rev().collect()).collect();
                let s: String = rev.iter().fold(rev[0].clone(), |acc, y| common_prefix(&acc, y)).chars().rev().collect();
                for v in [p, s] { if !v.is_empty() { c.add(v.clone(), v); } }
            }
            let targets: Vec<Vec<Lit>> = ys.iter().map(|y| vec![Lit::Str(y.clone())]).collect();
            for (ty, vals) in harvest_consts(&targets, Ty::Str) {
                if ty == Ty::Str {
                    for v in vals { if let Some(s) = v.as_str() { c.add(s.to_string(), s.to_string()); } }
                }
            }
            c.add(String::new(), String::new());
            c.sorted(|x| x.clone()).into_iter().filter(|s| !cfg.lossy_only || !carried_str(s)).map(Lit::Str).collect()
        }
        Ty::LInt | Ty::LStr => {
            let mut c: Counter<Vec<Val>> = Counter::new();
            let want_int = t == Ty::LInt;
            let fits = |l: &[Val]| l.iter().all(|v| if want_int { matches!(v, Val::Int(_)) } else { matches!(v, Val::Str(_)) });
            for (x, y) in shown {
                for v in x.iter().chain(std::iter::once(y)) {
                    if let Val::List(l) = v {
                        if fits(l) {
                            c.add(format!("{l:?}"), l.clone());
                            let mut s = l.clone();
                            s.sort_by_key(|v| format!("{v:?}"));
                            if want_int { s.sort_by_key(|v| if let Val::Int(i) = v { *i } else { 0 }); }
                            c.add(format!("{s:?}"), s);
                        }
                    }
                }
            }
            c.add("[]".into(), Vec::new());
            c.sorted(|l| format!("{l:?}")).into_iter().map(|l| Lit::List(l.iter().map(|v| match v { Val::Int(i) => Lit::Int(*i), Val::Str(s) => Lit::Str(s.clone()), _ => Lit::None }).collect())).collect()
        }
        Ty::Bool => vec![Lit::Bool(true), Lit::Bool(false)],
    };
    out.truncate(cfg.per_hole);
    out
}

/// The index tuples over lists of `lens`, by rank sum (then in order), at most `cap`.
pub fn by_rank_sum(lens: &[usize], cap: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if lens.iter().any(|&n| n == 0) {
        return out;
    }
    let max_sum: usize = lens.iter().map(|n| n - 1).sum();
    fn go(lens: &[usize], k: usize, left: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>, cap: usize) {
        if out.len() >= cap { return; }
        if k == lens.len() {
            if left == 0 { out.push(cur.clone()); }
            return;
        }
        let rest: usize = lens[k + 1..].iter().map(|n| n - 1).sum();
        for i in 0..lens[k].min(left + 1) {
            if left - i > rest { continue; }
            cur.push(i);
            go(lens, k + 1, left - i, cur, out, cap);
            cur.pop();
        }
    }
    for s in 0..=max_sum {
        go(lens, 0, s, &mut Vec::new(), &mut out, cap);
        if out.len() >= cap { break; }
    }
    out
}

/// Fill `sk`'s holes from `shown`: the first assignment (by rank sum) that gives every shown output.
/// Only that first fitting assignment is returned; later ones are not tried.
pub fn fill(lib: &Library, sk: &Sketch, shown: &[Pair], cfg: &FillCfg) -> Fill {
    fill_with(lib, sk, shown, cfg, &[])
}

/// As `fill`, with `first[k]` (when given) put first among hole k's candidates (a retrieved
/// program's own constant, for copy-and-fill).
pub fn fill_with(lib: &Library, sk: &Sketch, shown: &[Pair], cfg: &FillCfg, first: &[Option<Lit>]) -> Fill {
    let xs: Vec<Value> = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let ok = |vals: &[Val]| vals.len() == shown.len() && vals.iter().zip(shown).all(|(a, p)| *a == p.1);
    if sk.holes.is_empty() {
        let v = run_lit(lib, &sk.lit, &xs);
        return Fill { program: ok(&v).then(|| sk.lit.clone()), executions: 1, exhausted: false };
    }
    let lists: Vec<Vec<Lit>> = sk.holes.iter().enumerate().map(|(k, t)| {
        let mut c = candidates(shown, *t, cfg);
        if let Some(Some(f)) = first.get(k) {
            c.retain(|x| x != f);
            c.insert(0, f.clone());
            c.truncate(cfg.per_hole.max(1));
        }
        c
    }).collect();
    let lens: Vec<usize> = lists.iter().map(|l| l.len()).collect();
    let space: f64 = lens.iter().map(|&n| n as f64).product();
    let mut executions = 0;
    for ix in by_rank_sum(&lens, cfg.budget) {
        let vals: Vec<Lit> = ix.iter().zip(&lists).map(|(&i, l)| l[i].clone()).collect();
        let p = fill_holes(&sk.lit, &vals);
        executions += 1;
        if ok(&run_lit(lib, &p, &xs)) {
            return Fill { program: Some(p), executions, exhausted: false };
        }
    }
    Fill { program: None, executions, exhausted: space > executions as f64 }
}

/// Which shown pairs a sketch satisfies after fill: the first assignment (by rank sum, `first[k]`
/// first among hole k's candidates) that gives every shown output, else the assignment that gives
/// the most (the earliest among ties), within `cfg.budget` executions; per shown pair, whether it
/// gives that pair's output, and the executions used.
pub fn fill_bits(lib: &Library, sk: &Sketch, shown: &[Pair], cfg: &FillCfg, first: &[Option<Lit>]) -> (Vec<bool>, usize) {
    let xs: Vec<Value> = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let bits = |vals: &[Val]| -> Vec<bool> { shown.iter().enumerate().map(|(i, p)| vals.get(i).is_some_and(|a| *a == p.1)).collect() };
    if sk.holes.is_empty() {
        return (bits(&run_lit(lib, &sk.lit, &xs)), 1);
    }
    let lists: Vec<Vec<Lit>> = sk.holes.iter().enumerate().map(|(k, t)| {
        let mut c = candidates(shown, *t, cfg);
        if let Some(Some(f)) = first.get(k) {
            c.retain(|x| x != f);
            c.insert(0, f.clone());
            c.truncate(cfg.per_hole.max(1));
        }
        c
    }).collect();
    let lens: Vec<usize> = lists.iter().map(|l| l.len()).collect();
    let (mut best, mut best_n, mut executions) = (vec![false; shown.len()], 0usize, 0usize);
    for ix in by_rank_sum(&lens, cfg.budget) {
        let vals: Vec<Lit> = ix.iter().zip(&lists).map(|(&i, l)| l[i].clone()).collect();
        let b = bits(&run_lit(lib, &fill_holes(&sk.lit, &vals), &xs));
        executions += 1;
        let n = b.iter().filter(|x| **x).count();
        if n > best_n {
            best_n = n;
            best = b;
            if n == shown.len() { break; }
        }
    }
    (best, executions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::prefix;

    fn ip(x: i64, y: i64) -> Pair { (vec![Val::Int(x)], Val::Int(y)) }
    fn sp(x: &str, y: &str) -> Pair { (vec![Val::Str(x.into())], Val::Str(y.into())) }

    #[test]
    fn rank_sum_order() {
        assert_eq!(by_rank_sum(&[2, 3], 100), vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![0, 2], vec![1, 1], vec![1, 2]]);
        assert_eq!(by_rank_sum(&[3], 2), vec![vec![0], vec![1]]);
        assert!(by_rank_sum(&[2, 0], 10).is_empty());
    }

    #[test]
    fn holes_are_filled_from_the_shown_values() {
        let lib = Library::empty();
        let cfg = FillCfg::default();
        // an int the tokeniser cannot carry
        let sk = Sketch { lit: prefix::parse("(add h0 __hole0)").unwrap(), holes: vec![Ty::Int] };
        let shown: Vec<Pair> = (1..6).map(|x| ip(x, x + 1000)).collect();
        let f = fill(&lib, &sk, &shown, &cfg);
        assert_eq!(prefix::to_prefix(f.program.as_ref().unwrap()).unwrap(), "(add h0 1000)");
        assert!(f.executions >= 1 && f.executions <= cfg.budget);
        // a long affix and a second hole
        let sk = Sketch { lit: prefix::parse("(cat (cat __hole0 h0) __hole1)").unwrap(), holes: vec![Ty::Str, Ty::Str] };
        let shown: Vec<Pair> = ["ab", "xyz", "q"].iter().map(|x| sp(x, &format!("prefix-long-{x}-suffixlong"))).collect();
        let f = fill(&lib, &sk, &shown, &FillCfg { budget: 4000, ..cfg });
        assert_eq!(prefix::to_prefix(f.program.as_ref().unwrap()).unwrap(), "(cat (cat \"prefix-long-\" h0) \"-suffixlong\")");
        // no assignment fits: no program, the executions within the budget
        let sk = Sketch { lit: prefix::parse("(mul h0 __hole0)").unwrap(), holes: vec![Ty::Int] };
        let shown = vec![ip(2, 7), ip(3, 9)];
        let f = fill(&lib, &sk, &shown, &cfg);
        assert!(f.program.is_none() && f.executions <= cfg.budget && !f.exhausted);
        let f = fill(&lib, &sk, &shown, &FillCfg { budget: 3, ..cfg });
        assert!(f.program.is_none() && f.executions == 3 && f.exhausted);
        // a given first candidate is tried first
        let sk = Sketch { lit: prefix::parse("(add h0 __hole0)").unwrap(), holes: vec![Ty::Int] };
        let f = fill_with(&lib, &sk, &[ip(1, 6), ip(2, 7)], &FillCfg { lossy_only: false, ..cfg }, &[Some(Lit::Int(5))]);
        assert_eq!((prefix::to_prefix(f.program.as_ref().unwrap()).unwrap().as_str(), f.executions), ("(add h0 5)", 1));
        // a sketch without holes is executed once
        let sk = Sketch { lit: prefix::parse("(add h0 1)").unwrap(), holes: vec![] };
        let f = fill(&lib, &sk, &[ip(1, 2), ip(5, 6)], &cfg);
        assert!(f.program.is_some() && f.executions == 1);
        // which shown pairs a sketch satisfies after fill
        let sk = Sketch { lit: prefix::parse("(add h0 __hole0)").unwrap(), holes: vec![Ty::Int] };
        let (b, n) = fill_bits(&lib, &sk, &[ip(1, 6), ip(2, 7), ip(3, 3)], &FillCfg { lossy_only: false, ..cfg }, &[Some(Lit::Int(5))]);
        assert_eq!(b, vec![true, true, false]);
        assert!(n > 1 && n <= cfg.budget, "no assignment fits all three: the budget or the candidates end ({n})");
        let (b, n) = fill_bits(&lib, &Sketch { lit: prefix::parse("(add h0 1)").unwrap(), holes: vec![] }, &[ip(1, 2), ip(5, 7)], &cfg, &[]);
        assert_eq!((b, n), (vec![true, false], 1));
        // the lossy-only candidates leave out what the literal tokens carry
        assert!(candidates(&[sp("a", "ab")], Ty::Str, &cfg).iter().all(|l| l.as_str().map_or(true, |s| !carried_str(s))));
        assert!(candidates(&[ip(3, 4)], Ty::Int, &cfg).iter().all(|l| matches!(l, Lit::Int(i) if !(SMALL_INT.0..=SMALL_INT.1).contains(i))));
    }
}
