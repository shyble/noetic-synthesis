//! The world model's encoders and predictors on the engine. One seed slot (the
//! engine's seed axis is 1 throughout).
//!
//! - **Value encoder** V (`enc.val`): the `VAL_DIM` features of a typed value → 2d → d, ReLU.
//! - **Example-set encoder** E (`enc.set`), the JE stage A set encoder: a token per (input, output)
//!   pair, [V(h0), V(h1), V(h2), V(output), the three holes' presence] projected to d; pre-norm
//!   blocks of non-causal attention without positions and a d → ffn → d feed-forward; a final norm;
//!   the masked mean pool; a projection to d.
//! - **Program encoder** P (`enc.prog`): token, depth and position embeddings summed, plus (task 2)
//!   the hole values injected at their variable tokens through a projection of V; pre-norm
//!   bidirectional blocks; a final norm. It returns the per-token outputs and their masked mean pool
//!   projected to d.
//! - **State encoder**: E over a state's examples (a stub until tasks 4–5 add probes and hypotheses).
//! - **Predictors** (`pred.t1`, `pred.t2`, `pred.t3`): k·d → `pred_hidden` → d, ReLU.
//! - **Contrastive heads** (`nce.set`, `nce.prog`): d → d linear maps on E and on P pooled.
//!
//! The EMA target is a `TargetEma` of the `enc.` vars.

use std::cell::RefCell;

use super::value::VAL_DIM;
use crate::nn::{attention, embedding, layer_norm, linear, linear_b, masked_mean_pool, relu, AttentionConfig, EmbeddingMode, Module, VarBuilder, VarMap};
use crate::tensor::{BoolTensor, IntTensor, Tensor};

/// The holes a program reads (h0, h1, h2).
pub const HOLES: usize = 3;
/// A pair token's width: three holes, the output, and the holes' presence flags.
pub fn pair_width(d: usize) -> usize {
    (HOLES + 1) * d + HOLES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Dims {
    pub d: usize,
    pub heads: usize,
    pub set_layers: usize,
    pub prog_layers: usize,
    pub ffn: usize,
    pub pred_hidden: usize,
    /// The longest program in tokens (position embeddings).
    pub max_t: usize,
    pub vocab: usize,
}

impl Dims {
    /// The development size: 5,642,176 + 192·V parameters for a vocabulary of V tokens
    /// (`init_vars`, the composition and contrastive variables included).
    pub fn dev(vocab: usize) -> Dims {
        Dims { d: 192, heads: 4, set_layers: 2, prog_layers: 4, ffn: 768, pred_hidden: 512, max_t: 160, vocab }
    }
}

/// The predictors' input widths, in multiples of d: task 1 E(shown); task 2 [P at the node, P pooled];
/// task 3 [P at the mask, P pooled, E(behaviour)]; composition [T(head), E(child) × 3]; decomposition
/// E(node) for the head, [E(node), T(head)] per child slot (`comp`).
pub const PRED_IN: &[(&str, usize)] = &[("t1", 1), ("t2", 2), ("t3", 3), ("comp", 4), ("dh", 1), ("dc1", 2), ("dc2", 2), ("dc3", 2)];

pub(crate) fn blocks_init(dims: &Dims, layers: usize, vb: &VarBuilder) {
    for l in 0..layers {
        let b = vb.pp(&format!("l{l}"));
        layer_norm(dims.d, "ln1", &b).unwrap();
        attention(AttentionConfig::non_causal(dims.d, dims.heads), &b.pp("att")).unwrap();
        layer_norm(dims.d, "ln2", &b).unwrap();
        linear_b(dims.d, dims.ffn, "f1", "f1_b", &b).unwrap();
        linear_b(dims.ffn, dims.d, "f2", "f2_b", &b).unwrap();
    }
    layer_norm(dims.d, "lnf", vb).unwrap();
}

/// Every var of the model from `root`, on the thread's default device.
pub fn init_vars(dims: &Dims, root: u64) -> VarMap {
    let map = RefCell::new(VarMap::new());
    {
        let vb = VarBuilder::init(&map, 1, root);
        let d = dims.d;
        let v = vb.pp("enc").pp("val");
        linear_b(VAL_DIM, 2 * d, "l1", "l1_b", &v).unwrap();
        linear_b(2 * d, d, "l2", "l2_b", &v).unwrap();
        let s = vb.pp("enc").pp("set");
        linear_b(pair_width(d), d, "in", "in_b", &s).unwrap();
        blocks_init(dims, dims.set_layers, &s);
        linear_b(d, d, "out", "out_b", &s).unwrap();
        let p = vb.pp("enc").pp("prog");
        embedding(dims.vocab, d, "tok", EmbeddingMode::Gather, &p).unwrap();
        embedding(super::tokens::MAX_DEPTH, d, "dep", EmbeddingMode::Gather, &p).unwrap();
        embedding(dims.max_t, d, "pos", EmbeddingMode::Gather, &p).unwrap();
        linear(d, d, "inj", &p).unwrap();
        blocks_init(dims, dims.prog_layers, &p);
        linear_b(d, d, "out", "out_b", &p).unwrap();
        for &(name, k) in PRED_IN {
            let q = vb.pp("pred").pp(name);
            linear_b(k * d, dims.pred_hidden, "l1", "l1_b", &q).unwrap();
            linear_b(dims.pred_hidden, d, "l2", "l2_b", &q).unwrap();
        }
        for side in NCE_HEADS {
            linear_b(d, d, "out", "out_b", &vb.pp("nce").pp(side)).unwrap();
        }
    }
    map.into_inner()
}

/// The contrastive heads (`nce.set`, `nce.prog`): a linear d → d map on E(shown pairs) and on P
/// pooled, the paired views of the examples ↔ program objective (`tasks::task_nce`). Appended last,
/// so the other vars initialise as before; outside `enc.`, so the EMA target does not hold them.
pub const NCE_HEADS: [&str; 2] = ["set", "prog"];

/// Adds the contrastive heads to `m` when it lacks them (a checkpoint from before the heads), drawn
/// as `init_vars(dims, seed)` draws them; the names added.
pub fn add_missing_heads(m: &mut VarMap, dims: &Dims, seed: u64) -> Vec<String> {
    let fresh = init_vars(dims, seed);
    let mut added = Vec::new();
    for (n, x) in fresh.iter().filter(|(n, _)| n.starts_with("nce.")) {
        if m.get(n).is_none() {
            m.insert(n, x.clone()).unwrap();
            added.push(n.to_string());
        }
    }
    added
}

/// Head `side` of the contrastive objective on `x` `[1, N, d]`; `[1, N, d]`.
pub fn nce_head(m: &VarMap, dims: &Dims, side: &str, x: &Tensor) -> Tensor {
    let vb = VarBuilder::from_varmap(m).pp("nce").pp(side);
    linear_b(dims.d, dims.d, "out", "out_b", &vb).unwrap().forward(x)
}

/// The `enc.` vars (the EMA target's domain).
pub fn encoder_vars(m: &VarMap) -> VarMap {
    let mut o = VarMap::new();
    for (n, x) in m.iter().filter(|(n, _)| n.starts_with("enc.")) {
        o.insert(n, x.clone()).unwrap();
    }
    o
}

pub(crate) fn blocks(dims: &Dims, layers: usize, vb: &VarBuilder, mut h: Tensor, t: usize, pad: Option<&BoolTensor>) -> Tensor {
    for l in 0..layers {
        let b = vb.pp(&format!("l{l}"));
        let a = attention(AttentionConfig::non_causal(dims.d, dims.heads), &b.pp("att")).unwrap();
        let x = layer_norm(dims.d, "ln1", &b).unwrap().forward(&h);
        h = h + a.forward_with(&x, t, pad);
        let x = layer_norm(dims.d, "ln2", &b).unwrap().forward(&h);
        let f = linear_b(dims.ffn, dims.d, "f2", "f2_b", &b).unwrap().forward(&relu(&linear_b(dims.d, dims.ffn, "f1", "f1_b", &b).unwrap().forward(&x)));
        h = h + f;
    }
    layer_norm(dims.d, "lnf", vb).unwrap().forward(&h)
}

/// V: features `[1, N, VAL_DIM]` → `[1, N, d]`.
pub fn value_enc(m: &VarMap, dims: &Dims, feats: &Tensor) -> Tensor {
    let vb = VarBuilder::from_varmap(m).pp("enc").pp("val");
    let h = relu(&linear_b(VAL_DIM, 2 * dims.d, "l1", "l1_b", &vb).unwrap().forward(feats));
    linear_b(2 * dims.d, dims.d, "l2", "l2_b", &vb).unwrap().forward(&h)
}

/// Pair tokens `[1, B·t, pair_width]` from value embeddings `[1, N, d]`: `idx` (B·t·4 entries, per
/// pair the three holes and the output) indexes the rows, `N` (one past the end) reading zeros;
/// `present` (B·t·3) flags the holes.
pub fn pair_tokens(dims: &Dims, vals: &Tensor, idx: Vec<i64>, present: Vec<f32>) -> Tensor {
    let n = vals.shape()[1];
    let bt = idx.len() / (HOLES + 1);
    let zero = Tensor::zeros(vec![1, 1, dims.d]).to(vals.device());
    let table = Tensor::cat(vec![vals.clone(), zero], 1);
    debug_assert!(idx.iter().all(|&i| (i as usize) <= n));
    let rows = table.select(1, IntTensor::from_data(idx, vec![bt * (HOLES + 1)])).reshape([1, bt, (HOLES + 1) * dims.d]);
    let flags = Tensor::from_data(present, vec![1, bt, HOLES]).to(vals.device());
    Tensor::cat(vec![rows, flags], 2)
}

/// E over B sets of up to `t` pairs: tokens `[1, B·t, pair_width]`, the key padding mask `[1, B, t]`
/// (true = no pair); `[1, B, d]`.
pub fn set_enc(m: &VarMap, dims: &Dims, tokens: &Tensor, t: usize, pad: Option<&BoolTensor>) -> Tensor {
    let vb = VarBuilder::from_varmap(m).pp("enc").pp("set");
    let h = linear_b(pair_width(dims.d), dims.d, "in", "in_b", &vb).unwrap().forward(tokens);
    let h = blocks(dims, dims.set_layers, &vb, h, t, pad);
    let pooled = masked_mean_pool(&h, t, pad);
    linear_b(dims.d, dims.d, "out", "out_b", &vb).unwrap().forward(&pooled)
}

/// E with its per-pair outputs: the blocks' outputs after the final norm `[1, B·t, d]` (the tokens
/// the masked mean pool reads; padded slots as the blocks leave them) and the pooled embedding
/// `[1, B, d]`, which is `set_enc`'s output to the bit. Read by the generative proposal head
/// (`dec_model`); `set_enc` itself is unchanged.
pub fn set_enc_pairs(m: &VarMap, dims: &Dims, tokens: &Tensor, t: usize, pad: Option<&BoolTensor>) -> (Tensor, Tensor) {
    let vb = VarBuilder::from_varmap(m).pp("enc").pp("set");
    let h = linear_b(pair_width(dims.d), dims.d, "in", "in_b", &vb).unwrap().forward(tokens);
    let h = blocks(dims, dims.set_layers, &vb, h, t, pad);
    let pooled = masked_mean_pool(&h, t, pad);
    let pooled = linear_b(dims.d, dims.d, "out", "out_b", &vb).unwrap().forward(&pooled);
    (h, pooled)
}

/// The state encoder (stub): E over the state's examples.
pub fn state_enc(m: &VarMap, dims: &Dims, tokens: &Tensor, t: usize, pad: Option<&BoolTensor>) -> Tensor {
    set_enc(m, dims, tokens, t, pad)
}

/// A batch of programs: B sequences padded to `t` tokens.
pub struct ProgBatch {
    pub ids: IntTensor,
    pub depth: IntTensor,
    pub pos: IntTensor,
    pub pad: BoolTensor,
    pub t: usize,
    pub b: usize,
}

impl ProgBatch {
    /// From (ids, depths) per program, each at most `max_t` long.
    pub fn new(progs: &[(&[u32], &[u8])]) -> ProgBatch {
        let b = progs.len();
        let t = progs.iter().map(|p| p.0.len()).max().unwrap_or(1).max(1);
        let (mut ids, mut dep, mut pos, mut pad) = (Vec::with_capacity(b * t), Vec::with_capacity(b * t), Vec::with_capacity(b * t), Vec::with_capacity(b * t));
        for (i, d) in progs {
            for j in 0..t {
                let ok = j < i.len();
                ids.push(if ok { i[j] as i64 } else { 0 });
                dep.push(if ok { d[j] as i64 } else { 0 });
                pos.push(j as i64);
                pad.push(!ok);
            }
        }
        ProgBatch { ids: IntTensor::from_data(ids, vec![1, b * t]), depth: IntTensor::from_data(dep, vec![1, b * t]), pos: IntTensor::from_data(pos, vec![1, b * t]), pad: BoolTensor::from_data(pad, vec![1, b, t]), t, b }
    }
}

/// P: per-token outputs `[1, B·t, d]` and the pooled embedding `[1, B, d]`. `inj` `[1, B·t, d]`, when
/// given, adds the injected value embeddings (zero rows where none) through `enc.prog.inj`.
pub fn prog_enc(m: &VarMap, dims: &Dims, p: &ProgBatch, inj: Option<&Tensor>) -> (Tensor, Tensor) {
    let vb = VarBuilder::from_varmap(m).pp("enc").pp("prog");
    let d = dims.d;
    let mut h = embedding(dims.vocab, d, "tok", EmbeddingMode::Gather, &vb).unwrap().forward(&p.ids)
        + embedding(super::tokens::MAX_DEPTH, d, "dep", EmbeddingMode::Gather, &vb).unwrap().forward(&p.depth)
        + embedding(dims.max_t, d, "pos", EmbeddingMode::Gather, &vb).unwrap().forward(&p.pos);
    if let Some(x) = inj {
        h = h + linear(d, d, "inj", &vb).unwrap().forward(x);
    }
    let h = blocks(dims, dims.prog_layers, &vb, h, p.t, Some(&p.pad));
    let pooled = masked_mean_pool(&h, p.t, Some(&p.pad));
    let pooled = linear_b(d, d, "out", "out_b", &vb).unwrap().forward(&pooled);
    (h, pooled)
}

/// Predictor `name` on `x` `[1, N, k·d]`; `[1, N, d]`.
pub fn predict(m: &VarMap, dims: &Dims, name: &str, x: &Tensor) -> Tensor {
    let k = PRED_IN.iter().find(|p| p.0 == name).expect("a predictor").1;
    let vb = VarBuilder::from_varmap(m).pp("pred").pp(name);
    let h = relu(&linear_b(k * dims.d, dims.pred_hidden, "l1", "l1_b", &vb).unwrap().forward(x));
    linear_b(dims.pred_hidden, dims.d, "l2", "l2_b", &vb).unwrap().forward(&h)
}

/// Rows `idx` of `x` `[1, N, d]` as `[1, idx.len(), d]`.
pub fn rows(x: &Tensor, idx: Vec<i64>) -> Tensor {
    let n = idx.len();
    let d = x.shape()[2];
    x.clone().select(1, IntTensor::from_data(idx, vec![n])).reshape([1, n, d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::tokens::Vocab;
    use crate::wm::value::{features, Val};

    fn small(vocab: usize) -> Dims {
        Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 2, ffn: 32, pred_hidden: 32, max_t: 24, vocab }
    }

    /// OPEN 19: `Dims::dev`'s parameter count is the one its comment states.
    #[test]
    fn dev_dims_parameter_count() {
        for v in [100usize, 799] { assert_eq!(init_vars(&Dims::dev(v), 1).count_per_seed(), 5_642_176 + 192 * v, "V = {v}"); }
    }

    #[test]
    fn encoders_shapes_padding_and_set_order() {
        let v = Vocab::build(&["(add h0 (mul h1 2))"]);
        let dims = small(v.len());
        let m = init_vars(&dims, 7);
        assert!(m.count_per_seed() > 1000);
        // V
        let mut f = Vec::new();
        for x in [Val::Int(3), Val::Int(4), Val::Int(11), Val::Str("ab".into())] {
            features(&x, &mut f);
        }
        let ve = value_enc(&m, &dims, &Tensor::from_data(f, vec![1, 4, VAL_DIM]));
        assert_eq!(ve.shape(), &[1, 4, 16]);
        // E: two sets of up to 2 pairs (h0 -> out); the second set has one pair and a padded slot.
        let n = 4i64;
        let idx = vec![0, n, n, 2, 1, n, n, 3, 1, n, n, 3, n, n, n, n];
        let pres = vec![1., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0.];
        let tok = pair_tokens(&dims, &ve, idx, pres);
        assert_eq!(tok.shape(), &[1, 4, pair_width(16)]);
        let pad = BoolTensor::from_data(vec![false, false, false, true], vec![1, 2, 2]);
        let e = set_enc(&m, &dims, &tok, 2, Some(&pad)).to_vec_f64();
        // the same pairs in the other order give the same set embedding (no positions)
        let idx2 = vec![1, n, n, 3, 0, n, n, 2, 1, n, n, 3, n, n, n, n];
        let e2 = set_enc(&m, &dims, &pair_tokens(&dims, &ve, idx2, vec![1., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0.]), 2, Some(&pad)).to_vec_f64();
        for (a, b) in e.iter().zip(&e2) {
            assert!((a - b).abs() < 1e-5);
        }
        // P: per-token outputs and pooled; a padded batch gives the same pooled value for the short one
        let a = v.tokens("(add h0 (mul h1 2))").unwrap();
        let b = v.tokens("(mul h1 2)").unwrap();
        let pb = ProgBatch::new(&[(&a.ids, &a.depth), (&b.ids, &b.depth)]);
        let (h, pooled) = prog_enc(&m, &dims, &pb, None);
        assert_eq!(h.shape(), &[1, 2 * a.ids.len(), 16]);
        assert_eq!(pooled.shape(), &[1, 2, 16]);
        let (_, alone) = prog_enc(&m, &dims, &ProgBatch::new(&[(&b.ids, &b.depth)]), None);
        let (p2, p1) = (pooled.to_vec_f64(), alone.to_vec_f64());
        for j in 0..16 {
            assert!((p2[16 + j] - p1[j]).abs() < 1e-4, "padding leaks into the pool");
        }
        let at = rows(&h, vec![0, 5]);
        assert_eq!(at.shape(), &[1, 2, 16]);
        assert_eq!(predict(&m, &dims, "t2", &Tensor::cat(vec![at.clone(), at], 2)).shape(), &[1, 2, 16]);
        assert!(encoder_vars(&m).iter().all(|(n, _)| n.starts_with("enc.")));
        // a map without the contrastive heads takes them as initialised, after its own vars
        let mut old = VarMap::new();
        for (n, x) in m.iter().filter(|(n, _)| !n.starts_with("nce.")) {
            old.insert(n, x.clone()).unwrap();
        }
        assert_eq!(add_missing_heads(&mut old, &dims, 7), ["nce.set.out", "nce.set.out_b", "nce.prog.out", "nce.prog.out_b"]);
        assert_eq!(old.names(), m.names());
        assert_eq!(old.var("nce.prog.out").to_vec(), m.var("nce.prog.out").to_vec());
        assert!(add_missing_heads(&mut old, &dims, 7).is_empty());
    }
}
