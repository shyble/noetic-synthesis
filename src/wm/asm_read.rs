//! The honest assembly reading: the model-free control beam over the same
//! part pool as the assembly beam, and the structural bins of a verified hit. Diagnostics only;
//! candidates are admitted only by execution on the shown and the hidden pairs.
//!
//! - **No-model beam** (`nm_candidates`): the world's part pool after the reading's leave-out, in
//!   cost order: a candidate is a whole part (only where the reading keeps whole parts) or one head
//!   of the assembly beam's head set applied to pool parts; its cost is its node count. Within a
//!   cost, whole parts first, then heads in vocabulary order, then the parts' size split and the
//!   pool's order (the parts' class counts). Only heads whose return type is the shown outputs' type
//!   (or unknown) and parts whose value type fits the slot (or a slot of unknown type) are
//!   proposed. No model score enters its order.
//! - **Bins** (`hit_bin`): `retrieved` (the hit is a whole part: its behaviour class is a class of
//!   the copy + fill pool, or its text is a part of the pool), `filled` (its template, constants
//!   abstracted, is a pool program's or a part's), `whole_part_exists` (neither, but a single pool
//!   program or part verifies the world alone), `assembled` (none of these, and it combines at least
//!   two disjoint non-trivial parts, each a proper sub-program that is not a leaf), `one_part` (the
//!   rest: a new behaviour built around a single non-trivial part).

use std::collections::{HashMap, HashSet};

use crate::disc::lang::{Prim, Ty};
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;

use super::comp_readout::{arg_ty, out_ty, template_text};
use super::value::Val;

/// A program's node count (a variable or a constant is one node).
pub fn nodes(l: &Lit) -> usize {
    match l {
        Lit::Tuple(v) => match v.first().and_then(Lit::as_str) {
            Some("var" | "const") | None => 1,
            Some(_) => 1 + v[1..].iter().map(nodes).sum::<usize>(),
        },
        _ => 1,
    }
}

fn leaf(l: &Lit) -> bool {
    match l {
        Lit::Tuple(v) => matches!(v.first().and_then(Lit::as_str), Some("var" | "const") | None),
        _ => true,
    }
}

/// The most disjoint non-leaf sub-programs a node's subtree holds (itself counted when nothing
/// below gives more).
fn disjoint(l: &Lit) -> usize {
    if leaf(l) { return 0; }
    let Lit::Tuple(v) = l else { return 0 };
    v[1..].iter().map(disjoint).sum::<usize>().max(1)
}

/// The most disjoint non-trivial proper parts of a program: non-leaf proper sub-programs, none
/// inside another.
pub fn parts_combined(l: &Lit) -> usize {
    let Lit::Tuple(v) = l else { return 0 };
    if leaf(l) { return 0; }
    v[1..].iter().map(disjoint).sum()
}

/// The copy + fill pool of one input type as the bins read it: class ids, template texts and the
/// part texts and templates of the assembly pool.
pub struct BinPool {
    pub classes: HashSet<String>,
    pub templates: HashSet<String>,
    pub part_texts: HashSet<String>,
}

/// A verified hit's bin (see the module notes). `class` is the hit's behaviour class id (None when
/// undefined on the probes); `whole` whether a single pool program or part verifies the world.
/// `bp.templates` and the hit are compared by canonical template (`derive::Canon`).
pub fn hit_bin(bp: &BinPool, canon: &super::derive::Canon, hit: &Lit, class: Option<&str>, whole: bool) -> &'static str {
    let t = prefix::to_prefix(hit).unwrap_or_default();
    if class.is_some_and(|c| bp.classes.contains(c)) || bp.part_texts.contains(&t) { return "retrieved"; }
    if bp.templates.contains(&canon.text(hit).unwrap_or_else(|| template_text(&t))) { return "filled"; }
    if whole { return "whole_part_exists"; }
    if parts_combined(hit) >= 2 { "assembled" } else { "one_part" }
}

/// The return type of a head of the beam's head set (an operator's, or a library entry's declared
/// one).
pub fn head_ret(lib: &Library, name: &str) -> Option<Ty> {
    Prim::by_name(name).map(|p| p.ret()).or_else(|| lib.entries.iter().find(|e| e.token == name).and_then(|e| e.ret))
}

/// A pool part as the no-model beam reads it.
#[derive(Clone, Debug)]
pub struct NmPart {
    pub text: String,
    pub ty: Option<Ty>,
    pub size: usize,
}

/// The pool's parts with their value types and sizes; with `by_template`, the first part of each
/// template only.
pub fn nm_parts(texts: &[String], vals: &[Vec<Val>], by_template: bool) -> Vec<NmPart> {
    let mut seen = HashSet::new();
    texts.iter().zip(vals).filter_map(|(t, v)| {
        if by_template && !seen.insert(template_text(t)) { return None; }
        let size = prefix::parse(t).map(|l| nodes(&l)).unwrap_or(1);
        Some(NmPart { text: t.clone(), ty: out_ty(v.iter()), size })
    }).collect()
}

/// The size splits of `total` into `a` positive parts, in lexicographic order.
fn splits(total: usize, a: usize) -> Vec<Vec<usize>> {
    if a == 0 { return if total == 0 { vec![vec![]] } else { vec![] }; }
    if total < a { return vec![]; }
    let mut out = Vec::new();
    for first in 1..=total - (a - 1) {
        for mut rest in splits(total - first, a - 1) {
            rest.insert(0, first);
            out.push(rest);
        }
    }
    out
}

/// The no-model beam's first `n_max` candidates in cost order (see the module notes), costs up to
/// `max_cost`. `heads` are (name, arity) in vocabulary order; `whole` keeps whole parts as
/// candidates; `by_template` keeps the first candidate of each template only.
pub fn nm_candidates(lib: &Library, heads: &[(String, usize)], parts: &[NmPart], ty_out: Option<Ty>, whole: bool, by_template: bool, n_max: usize, max_cost: usize) -> Vec<String> {
    let mut by: HashMap<(Option<Ty>, usize), Vec<usize>> = HashMap::new();
    let mut any: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, p) in parts.iter().enumerate() {
        by.entry((p.ty, p.size)).or_default().push(i);
        any.entry(p.size).or_default().push(i);
    }
    let slot_ty: Vec<Vec<Option<Ty>>> = heads.iter().map(|(h, a)| (0..*a).map(|k| arg_ty(lib, h, k)).collect()).collect();
    let rets: Vec<Option<Ty>> = heads.iter().map(|(h, _)| head_ret(lib, h)).collect();
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |t: String, out: &mut Vec<String>| {
        let key = if by_template { template_text(&t) } else { t.clone() };
        if seen.insert(key) { out.push(t); }
        out.len() >= n_max
    };
    for cost in 1..=max_cost {
        if whole {
            for p in parts.iter().filter(|p| p.size == cost && (ty_out.is_none() || p.ty == ty_out)) {
                if push(p.text.clone(), &mut out) { return out; }
            }
        }
        for (hi, (h, a)) in heads.iter().enumerate() {
            if let (Some(r), Some(t)) = (rets[hi], ty_out) { if r != t { continue; } }
            for sp in splits(cost.saturating_sub(1), *a) {
                let lists: Vec<&[usize]> = sp.iter().enumerate().map(|(k, &s)| {
                    match slot_ty[hi][k] {
                        Some(t) => by.get(&(Some(t), s)).map_or(&[][..], |v| v.as_slice()),
                        None => any.get(&s).map_or(&[][..], |v| v.as_slice()),
                    }
                }).collect();
                if lists.iter().any(|l| l.is_empty()) { continue; }
                let mut idx = vec![0usize; *a];
                'tuples: loop {
                    let t = format!("({} {})", h, idx.iter().enumerate().map(|(k, &j)| parts[lists[k][j]].text.as_str()).collect::<Vec<_>>().join(" "));
                    if push(t, &mut out) { return out; }
                    // the next index tuple, the last slot fastest
                    let mut k = *a;
                    loop {
                        if k == 0 { break 'tuples; }
                        k -= 1;
                        idx[k] += 1;
                        if idx[k] < lists[k].len() { continue 'tuples; }
                        idx[k] = 0;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(t: &str) -> Lit {
        prefix::parse(t).unwrap()
    }

    #[test]
    fn node_counts_and_parts() {
        assert_eq!(nodes(&p("h0")), 1);
        assert_eq!(nodes(&p("(add h0 3)")), 3);
        assert_eq!(parts_combined(&p("(add h0 3)")), 0);
        assert_eq!(parts_combined(&p("(mul (add h0 3) 2)")), 1);
        assert_eq!(parts_combined(&p("(add (mul h0 2) (sub h0 1))")), 2);
        assert_eq!(parts_combined(&p("(neg (add (mul h0 2) (sub h0 1)))")), 2);
    }

    #[test]
    fn size_splits() {
        assert_eq!(splits(3, 2), vec![vec![1, 2], vec![2, 1]]);
        assert_eq!(splits(1, 2), Vec::<Vec<usize>>::new());
        assert_eq!(splits(0, 0), vec![Vec::<usize>::new()]);
    }

    #[test]
    fn cost_order_and_template_dedup() {
        let lib = Library::empty();
        let texts: Vec<String> = ["h0", "1", "2", "(add h0 1)"].iter().map(|s| s.to_string()).collect();
        let vals: Vec<Vec<Val>> = vec![vec![Val::Int(5)], vec![Val::Int(1)], vec![Val::Int(2)], vec![Val::Int(6)]];
        let heads = vec![("add".to_string(), 2), ("neg".to_string(), 1)];
        let parts = nm_parts(&texts, &vals, false);
        let c = nm_candidates(&lib, &heads, &parts, Some(Ty::Int), true, false, 8, 6);
        assert_eq!(&c[..4], &["h0", "1", "2", "(neg h0)"]);
        assert!(c.iter().position(|x| x == "(add h0 h0)").unwrap() < c.iter().position(|x| x == "(add (add h0 1) h0)").unwrap_or(usize::MAX));
        let pt = nm_parts(&texts, &vals, true);
        assert_eq!(pt.len(), 3);
        let ct = nm_candidates(&lib, &heads, &pt, Some(Ty::Int), false, true, 50, 5);
        assert!(ct.contains(&"(add h0 1)".to_string()) && !ct.contains(&"(add h0 2)".to_string()));
    }
}
