//! Bank-guided part scoring. Diagnostics only; proposing side.
//!
//! - **World bank** (`world_bank`): the enumerator's bank (`dec_readout::make_bank`: bottom-up by
//!   cost with observational equivalence on the shown inputs, constants from the shown outputs,
//!   lambda banks) grown from the shown inputs until a node cap, every value of every type kept in
//!   the order it appeared (the plain cost order), with its program and the node count at which it
//!   appeared. One cap for the training worlds' banks and the held-out banks (`BankCfg::cap`, 20,000
//!   nodes); the decoder readout's S arm runs its own cap (`ReadCfg::s_nodes`, 3,000,000 by default).
//! - **Labels** (`solution_keys`): a bank value is positive when its values on the shown inputs are
//!   those of a sub-program of the world's solution (a non-leaf subtree over h0 outside lambdas,
//!   the root included). Only training worlds' labels train the head; a held-out world's are read
//!   only to report ranks and reachability.
//! - **Scoring head** (`ScoreHead`): an MLP on the frozen encoder's embeddings, [E(shown pairs),
//!   E′(input → value pairs), their product] (each unit) → hidden → two logits; its score is the
//!   positive logit less the negative. It orders bank values; it never admits a candidate.

use std::cell::RefCell;
use std::collections::HashSet;

use crate::nn::{linear_b, relu, Module, VarBuilder, VarMap};
use crate::disc::bank::{Bank, Bud, OnNew, RecId, R};
use crate::disc::lang::Ty;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::disc::value::Value;
use crate::tensor::Tensor;

use super::comp_readout::{to_val, to_value};
use super::dec_fill::run_lit;
use super::tasks::Pair;
use super::value::Val;

/// One value of a world's bank.
#[derive(Clone, Debug)]
pub struct BankVal {
    pub text: String,
    pub ty: Ty,
    pub vals: Vec<Val>,
    /// The bank's node count when the value appeared.
    pub node: i64,
}

struct Collect {
    got: Vec<(Ty, RecId, i64)>,
}

impl OnNew for Collect {
    fn on_new(&mut self, _bank: &Bank, t: Ty, rec: RecId, _cost: i64, bud: &Bud) -> R<()> {
        self.got.push((t, rec, bud.g()));
        Ok(())
    }
}

/// A value vector's key (label matching).
pub fn vkey(v: &[Val]) -> String {
    format!("{v:?}")
}

/// The world's bank grown from `bank` (made by `make_bank` on the shown inputs) until `cap` nodes:
/// its values in the order they appeared, and the nodes spent.
pub fn world_bank(mut bank: Bank, lib: &Library, cap: i64) -> (Vec<BankVal>, i64) {
    let mut col = Collect { got: Vec::new() };
    let mut bud = Bud::new(Some(cap));
    let _ = bank.grow(&mut bud, 1_000_000_000, &mut col);
    let out = col.got.iter().filter_map(|&(t, r, node)| {
        let rec = &bank.recs[r];
        let text = prefix::to_prefix(&rec.expr.to_lit(lib)).ok()?;
        Some(BankVal { text, ty: t, vals: rec.vec.iter().map(to_val).collect(), node })
    }).collect();
    (out, bud.g())
}

fn free_vars(l: &Lit, bound: bool, out: &mut HashSet<String>) -> bool {
    let Lit::Tuple(v) = l else { return true };
    match v.first().and_then(Lit::as_str) {
        Some("var") => {
            if let Some(Lit::Str(n)) = v.get(1) { out.insert(n.clone()); }
            true
        }
        Some("const") => true,
        Some("lam") => { let _ = bound; false }
        Some(_) => v[1..].iter().all(|c| free_vars(c, bound, out)),
        None => false,
    }
}

fn subtrees<'a>(l: &'a Lit, out: &mut Vec<&'a Lit>) {
    out.push(l);
    if let Lit::Tuple(v) = l {
        if matches!(v.first().and_then(Lit::as_str), Some("var" | "const" | "lam")) { return; }
        for c in &v[1..] { subtrees(c, out); }
    }
}

fn is_leaf(l: &Lit) -> bool {
    match l {
        Lit::Tuple(v) => matches!(v.first().and_then(Lit::as_str), Some("var" | "const") | None),
        _ => true,
    }
}

/// The value keys on `xs` of a solution's sub-programs: non-leaf subtrees whose only variable is
/// h0 and that hold no lambda (the root included), not wholly failing; (all keys, the root's key).
pub fn solution_keys(lib: &Library, prog: &Lit, xs: &[Value]) -> (HashSet<String>, Option<String>) {
    let mut st = Vec::new();
    subtrees(prog, &mut st);
    let mut keys = HashSet::new();
    let mut root = None;
    for (i, s) in st.iter().enumerate() {
        if is_leaf(s) { continue; }
        let mut fv = HashSet::new();
        if !free_vars(s, false, &mut fv) || fv.iter().any(|v| v != "h0") { continue; }
        let v = run_lit(lib, s, xs);
        if v.iter().all(|x| *x == Val::Fail) { continue; }
        let k = vkey(&v);
        if i == 0 { root = Some(k.clone()); }
        keys.insert(k);
    }
    (keys, root)
}

/// The shown inputs as values.
pub fn shown_xs(shown: &[Pair]) -> Vec<Value> {
    shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect()
}

/// The scoring head's widths.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct HeadDims {
    pub d: usize,
    pub hidden: usize,
}

/// The head's vars (`bs.`) from `root`.
pub fn init_head(hd: &HeadDims, root: u64) -> VarMap {
    let map = RefCell::new(VarMap::new());
    {
        let vb = VarBuilder::init(&map, 1, root).pp("bs");
        linear_b(3 * hd.d, hd.hidden, "l1", "l1_b", &vb).unwrap();
        linear_b(hd.hidden, hd.hidden, "l2", "l2_b", &vb).unwrap();
        linear_b(hd.hidden, 2, "l3", "l3_b", &vb).unwrap();
    }
    map.into_inner()
}

/// The head's logits `[1, N, 2]` on features `[1, N, 3d]`.
pub fn head_logits(m: &VarMap, hd: &HeadDims, x: &Tensor) -> Tensor {
    let vb = VarBuilder::from_varmap(m).pp("bs");
    let h = relu(&linear_b(3 * hd.d, hd.hidden, "l1", "l1_b", &vb).unwrap().forward(x));
    let h = relu(&linear_b(hd.hidden, hd.hidden, "l2", "l2_b", &vb).unwrap().forward(&h));
    linear_b(hd.hidden, 2, "l3", "l3_b", &vb).unwrap().forward(&h)
}

/// One row's features: the world's unit E, the value's unit E′ and their product.
pub fn feats(ew: &[f32], ev: &[f32], out: &mut Vec<f32>) {
    out.extend_from_slice(ew);
    out.extend_from_slice(ev);
    out.extend(ew.iter().zip(ev).map(|(a, b)| a * b));
}

/// Scores (positive less negative logit) of rows given as features, in chunks.
pub fn scores(m: &VarMap, hd: &HeadDims, x: &[f32]) -> Vec<f32> {
    let w = 3 * hd.d;
    let n = x.len() / w;
    let mut out = Vec::with_capacity(n);
    for ch in x.chunks(w * 4096) {
        let k = ch.len() / w;
        let t = Tensor::from_data(ch.to_vec(), vec![1, k, w]).to(crate::tensor::default_device());
        let lg = head_logits(m, hd, &t).untracked().to_vec();
        out.extend((0..k).map(|i| lg[2 * i + 1] - lg[2 * i]));
    }
    out
}

/// Ranks (0-based) of the positive entries of `labels` in the order `order` (indices, best
/// first): the first positive's rank and every positive's rank.
pub fn pos_ranks(order: &[usize], labels: &[bool]) -> Vec<usize> {
    order.iter().enumerate().filter(|(_, &i)| labels[i]).map(|(r, _)| r).collect()
}

/// Area under the ROC curve of scores against labels (ties counted half).
pub fn auc(scores: &[f32], labels: &[bool]) -> Option<f64> {
    let mut v: Vec<(f32, bool)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (np, nn) = (labels.iter().filter(|x| **x).count(), labels.iter().filter(|x| !**x).count());
    if np == 0 || nn == 0 { return None; }
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j].0 == v[i].0 { j += 1; }
        let r = (i + j + 1) as f64 / 2.0;
        rank_sum += r * v[i..j].iter().filter(|x| x.1).count() as f64;
        i = j;
    }
    Some((rank_sum - (np * (np + 1)) as f64 / 2.0) / (np * nn) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_and_ranks() {
        assert_eq!(auc(&[0.1, 0.9, 0.5], &[false, true, false]), Some(1.0));
        assert_eq!(auc(&[0.9, 0.1], &[false, true]), Some(0.0));
        assert_eq!(pos_ranks(&[2, 0, 1], &[true, false, true]), vec![0, 1]);
    }

    #[test]
    fn solution_parts_on_inputs() {
        let lib = Library::empty();
        let p = prefix::parse("(add (mul h0 2) 3)").unwrap();
        let xs = vec![Value::Int(1), Value::Int(4)];
        let (k, r) = solution_keys(&lib, &p, &xs);
        assert_eq!(k.len(), 2);
        assert_eq!(r, Some(vkey(&[Val::Int(5), Val::Int(11)])));
        assert!(k.contains(&vkey(&[Val::Int(2), Val::Int(8)])));
    }
}
