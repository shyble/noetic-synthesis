//! Training tasks 1–3 of the world model, all in representation space: every target is
//! an embedding from the EMA copy of the encoders (`enc.` vars), detached; every loss is
//! 2 − 2·cos(prediction, target), the JE stage A predictive loss.
//!
//! - **Task 1, hidden examples:** P1(E(shown pairs)) against E′(hidden pairs).
//! - **Task 2, performing:** the program encoded with the hole values injected at their variable
//!   tokens; at each reached node, P2([P at the node's head token, P pooled]) against V′ of the node's
//!   value (a failed node is the failure value; a node inside a lambda is the mean of V′ over its
//!   calls, the first `VS_MAX`).
//! - **Task 3, masked sub-tree:** P3([P(masked program) at the mask, P pooled, E(behaviour)]) against
//!   P′(the sub-tree) pooled.
//!
//! - **Examples ↔ program (contrastive):** the heads' views of E(shown pairs) and of P(the class's
//!   program) pooled, both online, scored by cosine over the temperature; the masked group InfoNCE
//!   of the engine, symmetric (examples to programs and back, averaged), with the batch's other rows
//!   as negatives, except rows whose program is the same text (the same class, or one text on
//!   several input types): those are masked, neither positive nor negative, since their keys are the
//!   same embedding. A class holds one program text (the builder writes its representative only),
//!   so a class has no second text to take as a positive.
//!
//! Against collapse, each task adds VICReg's variance hinge (γ = 1) and covariance term on an online
//! embedding of its batch: E(shown), V(hole values), P(masked program) pooled.

use rand::seq::SliceRandom;
use rand::Rng;

use super::model::{nce_head, pair_tokens, predict, prog_enc, rows, set_enc, value_enc, Dims, ProgBatch, HOLES};
use super::value::{features, Val, VAL_DIM};
use crate::nn::{l2_normalize, masked_group_info_nce, vicreg_covariance, vicreg_variance, VarMap};
use crate::tensor::{default_device, BoolTensor, IntTensor, Tensor};

/// Values per lambda node in a task-2 target.
pub const VS_MAX: usize = 8;
const L2_EPS: f64 = 1e-6;

/// A program of the table: tokens, depths, and the hole variables' token positions.
#[derive(Clone, Debug)]
pub struct Prog {
    pub ids: Vec<u32>,
    pub depth: Vec<u8>,
    /// (position, hole index) of every h0/h1/h2 token.
    pub holes: Vec<(u16, u8)>,
}

/// An (input, output) pair: the hole values and the output.
pub type Pair = (Vec<Val>, Val);

#[derive(Clone, Debug)]
pub struct Row1 {
    pub class: u32,
    pub shown: Vec<Pair>,
    pub hidden: Vec<Pair>,
}

#[derive(Clone, Debug)]
pub struct Node2 {
    pub pos: u16,
    pub root: bool,
    /// One value, or the first `VS_MAX` of a lambda node's calls.
    pub vals: Vec<Val>,
}

#[derive(Clone, Debug)]
pub struct Row2 {
    pub class: u32,
    pub input: Vec<Val>,
    pub nodes: Vec<Node2>,
}

#[derive(Clone, Debug)]
pub struct Row3 {
    pub class: u32,
    pub masked: Prog,
    pub mask_pos: u16,
    pub target: Prog,
    pub behaviour: Vec<Pair>,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Weights {
    pub t1: f64,
    pub t2: f64,
    pub t3: f64,
    pub var: f64,
    pub cov: f64,
    /// The examples ↔ program contrastive loss (0: off; runs before it read as 0).
    #[serde(default)]
    pub nce: f64,
}

impl Default for Weights {
    fn default() -> Self {
        // VICReg's 25 : 25 : 1 with the predictive loss in the invariance's place.
        Weights { t1: 1.0, t2: 1.0, t3: 1.0, var: 1.0, cov: 0.04, nce: 0.0 }
    }
}

/// Values gathered for one V pass; `ix` is the row of each pushed value.
#[derive(Default)]
struct Bank {
    feats: Vec<f32>,
    n: usize,
}

impl Bank {
    fn push(&mut self, v: &Val) -> i64 {
        features(v, &mut self.feats);
        self.n += 1;
        self.n as i64 - 1
    }
    fn encode(&self, m: &VarMap, dims: &Dims) -> Tensor {
        assert!(self.n > 0);
        value_enc(m, dims, &Tensor::from_data(self.feats.clone(), vec![1, self.n, VAL_DIM]).to(default_device()))
    }
}

/// B sets of pairs as E's input: the pair tokens, `t` and the padding mask.
pub(crate) fn sets(m: &VarMap, dims: &Dims, sets: &[&[Pair]]) -> Tensor {
    let t = sets.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
    let mut bank = Bank::default();
    let (mut idx, mut pres, mut pad) = (Vec::new(), Vec::new(), Vec::new());
    for s in sets {
        for j in 0..t {
            match s.get(j) {
                Some((h, y)) => {
                    for k in 0..HOLES {
                        idx.push(h.get(k).map_or(-1, |v| bank.push(v)));
                        pres.push(h.len().min(HOLES).gt(&k) as u8 as f32);
                    }
                    idx.push(bank.push(y));
                    pad.push(false);
                }
                None => {
                    idx.extend([-1; HOLES + 1]);
                    pres.extend([0.0; HOLES]);
                    pad.push(true);
                }
            }
        }
    }
    let n = bank.n as i64;
    let idx = idx.into_iter().map(|i| if i < 0 { n } else { i }).collect();
    let tok = pair_tokens(dims, &bank.encode(m, dims), idx, pres);
    set_enc(m, dims, &tok, t, Some(&BoolTensor::from_data(pad, vec![1, sets.len(), t])))
}

/// Per row, 2 − 2·cos `[1, N]`.
pub(crate) fn cos_loss(pred: &Tensor, tgt: &Tensor) -> Tensor {
    let n = pred.shape()[1];
    let c = (l2_normalize(pred, 2, L2_EPS) * l2_normalize(tgt, 2, L2_EPS)).sum_dim(2).reshape([1, n]);
    c.mul_scalar(-2.0).add_scalar(2.0)
}

/// (variance hinge, covariance term) of `z` `[1, N, d]`, each `[1]`.
pub(crate) fn vc(z: &Tensor) -> (Tensor, Tensor) {
    (vicreg_variance(z, 1.0, 1e-4), vicreg_covariance(z))
}

/// One task's losses on one batch, each `[1]`, and the per-row predictive losses (host).
pub struct TaskLoss {
    pub pred: Tensor,
    pub var: Tensor,
    pub cov: Tensor,
    pub per_row: Vec<f64>,
    /// Task 2: whether each row is a root node.
    pub root: Vec<bool>,
    /// Per row, the loss against the target of row (i + N/2) mod N of the batch: the level a
    /// prediction that ignores its own row would reach (a reading only).
    pub per_row_shifted: Vec<f64>,
    /// The predictions and their targets `[1, N, d]`, untracked (for the readouts).
    pub pred_z: Tensor,
    pub tgt_z: Tensor,
}

fn finish(pred: Tensor, tgt: Tensor, z: &Tensor, root: Vec<bool>) -> TaskLoss {
    let per = cos_loss(&pred, &tgt);
    let per_row = per.clone().untracked().to_vec_f64();
    let n = per_row.len();
    let shifted = rows(&tgt, (0..n).map(|i| ((i + n / 2) % n) as i64).collect());
    let per_row_shifted = cos_loss(&pred.clone().untracked(), &shifted).untracked().to_vec_f64();
    let (var, cov) = vc(z);
    TaskLoss { pred: per.sum_dim(1).reshape([1]).div_scalar(n as f64), var, cov, per_row, root, per_row_shifted, pred_z: pred.untracked(), tgt_z: tgt.untracked() }
}

pub fn task1(m: &VarMap, target: &VarMap, dims: &Dims, batch: &[&Row1]) -> TaskLoss {
    let shown: Vec<&[Pair]> = batch.iter().map(|r| r.shown.as_slice()).collect();
    let hidden: Vec<&[Pair]> = batch.iter().map(|r| r.hidden.as_slice()).collect();
    let e = sets(m, dims, &shown);
    let tgt = sets(target, dims, &hidden).detach();
    let pred = predict(m, dims, "t1", &e);
    finish(pred, tgt, &e, Vec::new())
}

/// Task 2 with up to `k` nodes per row (the root first, the rest drawn by `rng`).
pub fn task2<R: Rng>(m: &VarMap, target: &VarMap, dims: &Dims, table: &[Prog], batch: &[&Row2], k: usize, rng: &mut R) -> TaskLoss {
    let progs: Vec<&Prog> = batch.iter().map(|r| &table[r.class as usize]).collect();
    let pb = ProgBatch::new(&progs.iter().map(|p| (p.ids.as_slice(), p.depth.as_slice())).collect::<Vec<_>>());
    let t = pb.t;
    // the hole values, injected at their variable tokens
    let mut bank = Bank::default();
    let mut inj_ix = vec![-1i64; batch.len() * t];
    for (b, (r, p)) in batch.iter().zip(&progs).enumerate() {
        let ix: Vec<i64> = r.input.iter().take(HOLES).map(|v| bank.push(v)).collect();
        for &(pos, h) in &p.holes {
            if let Some(&i) = ix.get(h as usize) {
                inj_ix[b * t + pos as usize] = i;
            }
        }
    }
    let vin = bank.encode(m, dims);
    let n = bank.n as i64;
    let zero = Tensor::zeros(vec![1, 1, dims.d]).to(vin.device());
    let inj = rows(&Tensor::cat(vec![vin.clone(), zero], 1), inj_ix.into_iter().map(|i| if i < 0 { n } else { i }).collect());
    let (h, pooled) = prog_enc(m, dims, &pb, Some(&inj));
    // the nodes and their targets
    let (mut at, mut row_of, mut root) = (Vec::new(), Vec::new(), Vec::new());
    let mut tbank = Bank::default();
    let (mut tix, mut tw) = (Vec::new(), Vec::new());
    for (b, r) in batch.iter().enumerate() {
        let mut pick: Vec<usize> = (0..r.nodes.len()).filter(|&i| !r.nodes[i].root).collect();
        pick.shuffle(rng);
        pick.truncate(k.saturating_sub(1));
        if let Some(i) = r.nodes.iter().position(|x| x.root) {
            pick.insert(0, i);
        }
        for i in pick {
            let nd = &r.nodes[i];
            at.push((b * t + nd.pos as usize) as i64);
            row_of.push(b as i64);
            root.push(nd.root);
            let c = nd.vals.len().clamp(1, VS_MAX);
            for j in 0..VS_MAX {
                tix.push(tbank.push(&nd.vals[j % nd.vals.len()]));
                tw.push(if j < c { 1.0 / c as f32 } else { 0.0 });
            }
        }
    }
    let nn = at.len();
    let x = Tensor::cat(vec![rows(&h, at), rows(&pooled, row_of)], 2);
    let pred = predict(m, dims, "t2", &x);
    let tv = tbank.encode(target, dims);
    let w = Tensor::from_data(tw, vec![1, nn, VS_MAX, 1]).to(tv.device()).expand([1, nn, VS_MAX, dims.d]);
    let tgt = (rows(&tv, tix).reshape([1, nn, VS_MAX, dims.d]) * w).sum_dim(2).reshape([1, nn, dims.d]).detach();
    finish(pred, tgt, &vin, root)
}

pub fn task3(m: &VarMap, target: &VarMap, dims: &Dims, batch: &[&Row3]) -> TaskLoss {
    let pb = ProgBatch::new(&batch.iter().map(|r| (r.masked.ids.as_slice(), r.masked.depth.as_slice())).collect::<Vec<_>>());
    let (h, pooled) = prog_enc(m, dims, &pb, None);
    let at: Vec<i64> = batch.iter().enumerate().map(|(b, r)| (b * pb.t + r.mask_pos as usize) as i64).collect();
    let beh: Vec<&[Pair]> = batch.iter().map(|r| r.behaviour.as_slice()).collect();
    let e = sets(m, dims, &beh);
    let x = Tensor::cat(vec![rows(&h, at), pooled.clone(), e], 2);
    let pred = predict(m, dims, "t3", &x);
    let tb = ProgBatch::new(&batch.iter().map(|r| (r.target.ids.as_slice(), r.target.depth.as_slice())).collect::<Vec<_>>());
    let tgt = prog_enc(target, dims, &tb, None).1.detach();
    finish(pred, tgt, &pooled, Vec::new())
}

/// The contrastive view of B example sets: the set head on E(sets) `[1, B, d]`, L2-normalised.
pub fn nce_sets(m: &VarMap, dims: &Dims, s: &[&[Pair]]) -> Tensor {
    l2_normalize(&nce_head(m, dims, "set", &sets(m, dims, s)), 2, L2_EPS)
}

/// Programs per length group when P encodes a contrastive batch.
const NCE_GROUP: usize = 16;

/// The contrastive view of B programs: the program head on P pooled `[1, B, d]`, L2-normalised.
/// The programs are encoded in groups of `NCE_GROUP` by length (each padded to its group's longest,
/// not the batch's; the pool is masked, so the embeddings are the same), then put back in order.
pub fn nce_progs(m: &VarMap, dims: &Dims, progs: &[&Prog]) -> Tensor {
    let mut by_len: Vec<usize> = (0..progs.len()).collect();
    by_len.sort_by_key(|&i| (progs[i].ids.len(), i));
    let pooled: Vec<Tensor> = by_len.chunks(NCE_GROUP).map(|g| {
        let pb = ProgBatch::new(&g.iter().map(|&i| (progs[i].ids.as_slice(), progs[i].depth.as_slice())).collect::<Vec<_>>());
        prog_enc(m, dims, &pb, None).1
    }).collect();
    let mut at = vec![0i64; progs.len()];
    for (k, &i) in by_len.iter().enumerate() {
        at[i] = k as i64;
    }
    let z = rows(&Tensor::cat(pooled, 1), at);
    l2_normalize(&nce_head(m, dims, "prog", &z), 2, L2_EPS)
}

/// The contrastive loss on one batch.
pub struct NceLoss {
    /// The symmetric masked group InfoNCE `[1]`.
    pub loss: Tensor,
    /// The share of rows whose own program scores above every unmasked other in the batch, examples
    /// to programs (a reading only).
    pub top1: f64,
    pub n: usize,
}

/// The masks of a batch's programs: entry (i, j) is a candidate unless j ≠ i and the two rows have
/// the same program text (row-major `n × n`).
pub fn nce_valid(progs: &[&Prog]) -> Vec<bool> {
    let n = progs.len();
    (0..n * n).map(|k| { let (i, j) = (k / n, k % n); i == j || progs[i].ids != progs[j].ids }).collect()
}

/// Examples ↔ program on task-1 rows: each row's shown pairs against its class's program, temperature
/// `tau` (fixed).
pub fn task_nce(m: &VarMap, dims: &Dims, table: &[Prog], batch: &[&Row1], tau: f64) -> NceLoss {
    let n = batch.len();
    let shown: Vec<&[Pair]> = batch.iter().map(|r| r.shown.as_slice()).collect();
    let progs: Vec<&Prog> = batch.iter().map(|r| &table[r.class as usize]).collect();
    let ze = nce_sets(m, dims, &shown);
    let zp = nce_progs(m, dims, &progs);
    let logits = ze.matmul(zp.swap_dims(1, 2)).div_scalar(tau);
    let valid = nce_valid(&progs);
    let vt = BoolTensor::from_data(valid.clone(), vec![1, n, n]);
    let tg = IntTensor::from_data((0..n as i64).collect(), vec![1, n]);
    let a = masked_group_info_nce(logits.clone(), &tg, &vt, None);
    let b = masked_group_info_nce(logits.clone().swap_dims(1, 2), &tg, &vt, None);
    let sc = logits.untracked().to_vec();
    let top1 = (0..n).filter(|&i| (0..n).all(|j| j == i || !valid[i * n + j] || sc[i * n + j] < sc[i * n + i])).count() as f64 / n.max(1) as f64;
    NceLoss { loss: (a + b).div_scalar(2.0).reshape([1]), top1, n }
}

/// The EMA embeddings the targets are made of, for the collapse readings (host, row-major `n × d`):
/// task 1 E′(hidden sets), task 2 V′(node values), task 3 P′(sub-trees) pooled.
pub fn target_embeddings(target: &VarMap, dims: &Dims, t1: &[&Row1], t2_vals: &[&Val], t3: &[&Row3]) -> [Vec<f64>; 3] {
    let mut out: [Vec<f64>; 3] = Default::default();
    for c in t1.chunks(64) {
        let hidden: Vec<&[Pair]> = c.iter().map(|r| r.hidden.as_slice()).collect();
        out[0].extend(sets(target, dims, &hidden).untracked().to_vec_f64());
    }
    for c in t2_vals.chunks(1024) {
        let mut b = Bank::default();
        c.iter().for_each(|v| {
            b.push(v);
        });
        out[1].extend(b.encode(target, dims).untracked().to_vec_f64());
    }
    for c in t3.chunks(64) {
        let tb = ProgBatch::new(&c.iter().map(|r| (r.target.ids.as_slice(), r.target.depth.as_slice())).collect::<Vec<_>>());
        out[2].extend(prog_enc(target, dims, &tb, None).1.untracked().to_vec_f64());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups, TargetEma, TauSchedule};
    use crate::wm::model::{encoder_vars, init_vars};
    use crate::wm::tokens::Vocab;
    use rand::SeedableRng;

    fn prog(v: &Vocab, src: &str) -> (Prog, std::collections::HashMap<String, u16>) {
        let t = v.tokens(src).unwrap();
        let holes = t.ids.iter().enumerate().filter_map(|(i, &id)| v.name(id).strip_prefix("var:h").and_then(|h| h.parse::<u8>().ok()).map(|h| (i as u16, h))).collect();
        (Prog { ids: t.ids, depth: t.depth, holes }, t.pos)
    }

    /// The contrastive loss on a toy family: rows of one program text mask each other, the loss
    /// falls from about ln(classes) and the in-batch top-1 rises, and only the heads and the encoders
    /// it reads get gradients.
    #[test]
    fn contrastive_examples_to_program_trains_and_masks_same_text() {
        let srcs = ["(add h0 h1)", "(mul h0 h1)", "(sub h0 h1)", "(add (mul h0 2) h1)", "(add h0 h1)"];
        let v = Vocab::build(&srcs);
        let dims = Dims { d: 32, heads: 2, set_layers: 1, prog_layers: 1, ffn: 64, pred_hidden: 64, max_t: 16, vocab: v.len() };
        let table: Vec<Prog> = srcs.iter().map(|s| prog(&v, s).0).collect();
        let valid = nce_valid(&table.iter().collect::<Vec<_>>());
        // encoded in length groups, the views are those of one padded batch, in the batch's order
        {
            let m0 = init_vars(&dims, 4);
            let many: Vec<&Prog> = (0..40).map(|i| &table[(i * 7) % 5]).collect();
            let pb = ProgBatch::new(&many.iter().map(|p| (p.ids.as_slice(), p.depth.as_slice())).collect::<Vec<_>>());
            let one = l2_normalize(&nce_head(&m0, &dims, "prog", &prog_enc(&m0, &dims, &pb, None).1), 2, L2_EPS).to_vec();
            let grouped = nce_progs(&m0, &dims, &many).to_vec();
            assert!(one.iter().zip(&grouped).all(|(a, b)| (a - b).abs() < 1e-4));
        }
        assert!(!valid[4] && !valid[4 * 5] && valid[1] && valid[4 * 5 + 4], "one text on two classes: masked, not a negative");
        let f = |c: usize, a: i64, b: i64| match c { 1 => a * b, 2 => a - b, 3 => 2 * a + b, _ => a + b };
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut pairs = |c: usize, n: usize| -> Vec<Pair> { (0..n).map(|_| { let (a, b) = (r.gen_range(-9..10), r.gen_range(-9..10)); (vec![Val::Int(a), Val::Int(b)], Val::Int(f(c, a, b))) }).collect() };
        let rows: Vec<Row1> = (0..16).map(|i| Row1 { class: (i % 4) as u32, shown: pairs(i % 4, 6), hidden: pairs(i % 4, 2) }).collect();
        let b: Vec<&Row1> = rows.iter().collect();
        let mut vars = init_vars(&dims, 4);
        let mut opt = Adam::new(AdamConfig { lr: 2e-3, ..AdamConfig::default() }, ParamGroups::new(&vars), &vars);
        let start = task_nce(&vars, &dims, &table, &b, 0.1);
        let l0 = start.loss.to_vec_f64()[0];
        assert!(l0.is_finite() && l0 > 0.0);
        for k in 0..80 {
            let lifted = vars.lifted();
            let o = task_nce(&lifted, &dims, &table, &b, 0.1);
            let g = o.loss.sum().backward();
            let grads = lifted.grads(&g);
            if k == 0 {
                for (n, gr) in vars.names().iter().zip(&grads) {
                    let used = n.starts_with("nce.") || n.starts_with("enc.set.") || n.starts_with("enc.val.") || (n.starts_with("enc.prog.") && !n.ends_with(".inj"));
                    assert_eq!(gr.is_some(), used, "{n}");
                }
            }
            opt.step(&mut vars, grads, 1.0);
        }
        let end = task_nce(&vars, &dims, &table, &b, 0.1);
        let l1 = end.loss.to_vec_f64()[0];
        assert!(l1 < 0.5 * l0, "{l0} -> {l1}");
        assert!(end.top1 > start.top1 && end.top1 >= 0.9, "{} -> {}", start.top1, end.top1);
    }

    /// The three tasks on a toy family train together: every loss falls, targets stay detached.
    #[test]
    fn tasks_train_together_and_losses_fall() {
        let srcs = ["(add h0 h1)", "(mul h0 h1)", "(sub h0 h1)", "(add (mul h0 2) h1)"];
        let v = Vocab::build(&srcs);
        let dims = Dims { d: 32, heads: 2, set_layers: 1, prog_layers: 2, ffn: 64, pred_hidden: 64, max_t: 16, vocab: v.len() };
        let table: Vec<Prog> = srcs.iter().map(|s| prog(&v, s).0).collect();
        let f = |c: usize, a: i64, b: i64| match c { 0 => a + b, 1 => a * b, 2 => a - b, _ => 2 * a + b };
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut pairs = |c: usize, n: usize| -> Vec<Pair> { (0..n).map(|_| { let (a, b) = (r.gen_range(-9..10), r.gen_range(-9..10)); (vec![Val::Int(a), Val::Int(b)], Val::Int(f(c, a, b))) }).collect() };
        let r1: Vec<Row1> = (0..16).map(|i| Row1 { class: (i % 4) as u32, shown: pairs(i % 4, 6), hidden: pairs(i % 4, 6) }).collect();
        let r3: Vec<Row3> = (0..4).map(|c| {
            let (masked, _) = prog(&v, &srcs[c].replacen("h0", crate::wm::tokens::MASK, 1));
            let mask_pos = masked.ids.iter().position(|&i| v.name(i) == crate::wm::tokens::MASK).unwrap() as u16;
            Row3 { class: c as u32, mask_pos, masked, target: prog(&v, "h0").0, behaviour: pairs(c, 8) }
        }).collect();
        let r2: Vec<Row2> = (0..32).map(|i| {
            let c = i % 4;
            let (a, b) = ((i as i64 % 7) - 3, (i as i64 % 5) - 2);
            let pos = prog(&v, srcs[c]).1;
            let mut nodes = vec![Node2 { pos: pos[""], root: true, vals: vec![Val::Int(f(c, a, b))] }, Node2 { pos: pos["2"], root: false, vals: vec![Val::Int(b)] }];
            if c == 3 { nodes.push(Node2 { pos: pos["1"], root: false, vals: vec![Val::Int(2 * a)] }); }
            Row2 { class: c as u32, input: vec![Val::Int(a), Val::Int(b)], nodes }
        }).collect();
        let mut vars = init_vars(&dims, 11);
        let mut ema = TargetEma::new(&encoder_vars(&vars), TauSchedule::Constant(0.99));
        let mut opt = Adam::new(AdamConfig { lr: 1e-3, ..AdamConfig::default() }, ParamGroups::new(&vars), &vars);
        let (b1, b2, b3): (Vec<&Row1>, Vec<&Row2>, Vec<&Row3>) = (r1.iter().collect(), r2.iter().collect(), r3.iter().collect());
        let w = Weights::default();
        let eval = |vars: &VarMap, ema: &TargetEma| -> [f64; 3] {
            let tg = ema.target();
            let mut rr = rand_chacha::ChaCha8Rng::seed_from_u64(1);
            [task1(vars, &tg, &dims, &b1).pred.to_vec_f64()[0], task2(vars, &tg, &dims, &table, &b2, 4, &mut rr).pred.to_vec_f64()[0], task3(vars, &tg, &dims, &b3).pred.to_vec_f64()[0]]
        };
        let start = eval(&vars, &ema);
        for _ in 0..60 {
            let lifted = vars.lifted();
            let tg = ema.target();
            let (l1, l2, l3) = (task1(&lifted, &tg, &dims, &b1), task2(&lifted, &tg, &dims, &table, &b2, 4, &mut r), task3(&lifted, &tg, &dims, &b3));
            assert_eq!(l2.root.iter().filter(|x| **x).count(), 32);
            let mut loss = l1.pred.clone().mul_scalar(w.t1) + l2.pred.clone().mul_scalar(w.t2) + l3.pred.clone().mul_scalar(w.t3);
            for l in [&l1, &l2, &l3] {
                loss = loss + l.var.clone().mul_scalar(w.var) + l.cov.clone().mul_scalar(w.cov);
            }
            let g = loss.sum().backward();
            opt.step(&mut vars, lifted.grads(&g), 1.0);
            ema.update(&encoder_vars(&vars));
        }
        let end = eval(&vars, &ema);
        for k in 0..3 {
            assert!(end[k] < start[k] && end[k].is_finite(), "task {}: {} -> {}", k + 1, start[k], end[k]);
        }
        let vals: Vec<&Val> = r2.iter().flat_map(|r| r.nodes.iter().flat_map(|n| n.vals.iter())).collect();
        let z = target_embeddings(&ema.target(), &dims, &b1, &vals, &b3);
        assert_eq!(z[0].len(), 16 * 32);
        assert_eq!(z[1].len(), vals.len() * 32);
        assert_eq!(z[2].len(), 4 * 32);
    }
}
