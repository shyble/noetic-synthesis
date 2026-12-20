//! The generative proposal head: a prefix-LM decoder over the frozen example-set
//! encoder. A proposer only: its samples are candidates that Noetic executes and verifies, and its
//! log-probability only orders them.
//!
//! - **Conditioning:** E's per-pair outputs (`model::set_enc_pairs`, after its final norm) and its
//!   pooled embedding, each projected from the encoder's d to the decoder's (`dec.in_pair`,
//!   `dec.in_pool`), with a segment embedding (`dec.pe` rows 0 and 1).
//! - **Sequence:** the pair tokens, the pooled token, `<bos>`, then the program's tokens
//!   (`dec_gram`), each program input the token embedding (`dec.tok`), its position from `<bos>`
//!   (`dec.pe` row 2 + j) and the kind of slot the next token fills (`dec.slot`). Pre-norm blocks of
//!   causal attention and a feed-forward (`dec.l{i}`), a final norm, a linear head over the decoder
//!   vocabulary (`dec.head`). The engine has no prefix mask, so the prefix is causal too: the pair
//!   tokens are already E's contextualised outputs, and the pooled token, last in the prefix, reads
//!   them all. Padding goes after each sequence, where causal attention never reads it.
//! - **Grammar:** the type mask (`dec_gram::State`) is applied to the logits in training (an
//!   additive −1e9) and in decoding, so the loss and the samples range over well-typed programs only.
//! - **Vars:** all under `dec.`, in their own map, never in the encoder's (`enc.`) or its EMA target.
//!   The encoder's map is read untracked, so no gradient reaches it (the frozen probe).
//! - **Decoding:** the prefix is read once into per-block KV caches, then one token per step; beam
//!   search reorders the caches by parent. Sampling draws at a temperature.

use std::cell::RefCell;

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use super::dec_gram::{DecVocab, State, N_SLOT_IDS};
use super::model::{pair_tokens, set_enc_pairs, value_enc, Dims, HOLES};
use super::tasks::Pair;
use super::value::{features, VAL_DIM};
use crate::nn::{attention, embedding, layer_norm, linear_b, relu, AttentionConfig, EmbeddingMode, KvCache, Module, VarBuilder, VarMap};
use crate::disc::lang::Ty;
use crate::tensor::{default_device, log_softmax, BoolTensor, IntTensor, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DecDims {
    pub d: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn: usize,
    /// The longest program in decoder tokens.
    pub max_len: usize,
    /// The decoder vocabulary (`<bos>` is one more embedding row, never predicted).
    pub vocab: usize,
    /// The encoder's width.
    pub d_enc: usize,
    /// Retrieved programs in the prefix, at most (0: the probe decoder, no retrieval segments).
    #[serde(default)]
    pub ret_m: usize,
    /// Tokens of one retrieved program, at most (its position embeddings).
    #[serde(default)]
    pub ret_len: usize,
}

impl DecDims {
    pub fn probe(vocab: usize, d_enc: usize) -> DecDims {
        DecDims { d: 192, heads: 4, layers: 3, ffn: 768, max_len: 128, vocab, d_enc, ret_m: 0, ret_len: 0 }
    }
    pub fn bos(&self) -> u32 {
        self.vocab as u32
    }
}

const PE_PAIR: i64 = 0;
const PE_POOL: i64 = 1;
const PE_PROG: i64 = 2;

pub fn init_dec_vars(dd: &DecDims, seed: u64) -> VarMap {
    let map = RefCell::new(VarMap::new());
    {
        let vb = VarBuilder::init(&map, 1, seed).pp("dec");
        linear_b(dd.d_enc, dd.d, "in_pair", "in_pair_b", &vb).unwrap();
        linear_b(dd.d_enc, dd.d, "in_pool", "in_pool_b", &vb).unwrap();
        embedding(dd.vocab + 1, dd.d, "tok", EmbeddingMode::Gather, &vb).unwrap();
        embedding(PE_PROG as usize + dd.max_len + 1, dd.d, "pe", EmbeddingMode::Gather, &vb).unwrap();
        embedding(N_SLOT_IDS, dd.d, "slot", EmbeddingMode::Gather, &vb).unwrap();
        for l in 0..dd.layers {
            let b = vb.pp(&format!("l{l}"));
            layer_norm(dd.d, "ln1", &b).unwrap();
            attention(AttentionConfig::causal(dd.d, dd.heads), &b.pp("att")).unwrap();
            layer_norm(dd.d, "ln2", &b).unwrap();
            linear_b(dd.d, dd.ffn, "f1", "f1_b", &b).unwrap();
            linear_b(dd.ffn, dd.d, "f2", "f2_b", &b).unwrap();
        }
        layer_norm(dd.d, "lnf", &vb).unwrap();
        linear_b(dd.d, dd.vocab, "head", "head_b", &vb).unwrap();
        if dd.ret_m > 0 {
            embedding(dd.ret_len, dd.d, "rpe", EmbeddingMode::Gather, &vb).unwrap();
            embedding(dd.ret_m, dd.d, "rseg", EmbeddingMode::Gather, &vb).unwrap();
            linear_b(N_FEAT, dd.d, "rfeat", "rfeat_b", &vb).unwrap();
        }
    }
    map.into_inner()
}

/// The execution feature of a retrieved program: per shown pair (in the prefix's order, up to
/// `FEAT_PAIRS`), whether the program after fill gives its output; then the share of shown pairs
/// it gives, whether it gives them all, and whether it has holes.
pub const FEAT_PAIRS: usize = 8;
pub const N_FEAT: usize = FEAT_PAIRS + 3;

/// A retrieved program in the prefix: its template's decoder tokens (every constant a hole) and
/// slots, and its execution feature.
#[derive(Clone, Debug, PartialEq)]
pub struct RetItem {
    pub ids: Vec<u32>,
    pub slots: Vec<u8>,
    pub feat: Vec<f32>,
}

impl RetItem {
    /// The feature from the per-pair bits and whether the template has holes.
    pub fn feature(bits: &[bool], holes: bool) -> Vec<f32> {
        let mut f = vec![0.0f32; N_FEAT];
        for (i, b) in bits.iter().take(FEAT_PAIRS).enumerate() { f[i] = f32::from(u8::from(*b)); }
        let n = bits.iter().filter(|b| **b).count();
        f[FEAT_PAIRS] = n as f32 / bits.len().max(1) as f32;
        f[FEAT_PAIRS + 1] = f32::from(u8::from(!bits.is_empty() && n == bits.len()));
        f[FEAT_PAIRS + 2] = f32::from(u8::from(holes));
        f
    }
    /// Prefix positions it takes: its feature token and its tokens.
    pub fn width(&self) -> usize {
        1 + self.ids.len()
    }
}

/// The conditioning of B example sets: E's per-pair outputs `[1, B·t, d_enc]` and pooled
/// `[1, B, d_enc]` (untracked), `t` and each set's pair count; with the retrieval-conditioned
/// decoder, each set's retrieved programs (`ret`, empty: none).
#[derive(Clone)]
pub struct Cond {
    pub pairs: Tensor,
    pub pooled: Tensor,
    pub t: usize,
    pub n: Vec<usize>,
    pub ret: Vec<Vec<RetItem>>,
}

impl Cond {
    /// The same shapes, zero: the zeroed-conditioning control (retrieved programs kept).
    pub fn zeroed(&self) -> Cond {
        Cond { pairs: self.pairs.zeros_like(), pooled: self.pooled.zeros_like(), t: self.t, n: self.n.clone(), ret: self.ret.clone() }
    }
    /// The same examples with these retrieved programs (one list per set).
    pub fn with_ret(mut self, ret: Vec<Vec<RetItem>>) -> Cond {
        assert_eq!(ret.len(), self.n.len());
        self.ret = ret;
        self
    }
    /// Retrieval prefix positions of set i.
    pub fn r(&self, i: usize) -> usize {
        self.ret.get(i).map_or(0, |v| v.iter().map(RetItem::width).sum())
    }
    pub fn b(&self) -> usize {
        self.n.len()
    }
}

/// The frozen encoder's conditioning of `sets` (as `tasks::sets` builds E's input).
pub fn cond(enc: &VarMap, ed: &Dims, sets: &[&[Pair]]) -> Cond {
    let t = sets.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
    let mut feats: Vec<f32> = Vec::new();
    let mut nv = 0i64;
    let mut push = |v: &super::value::Val, f: &mut Vec<f32>| { features(v, f); nv += 1; nv - 1 };
    let (mut idx, mut pres, mut pad) = (Vec::new(), Vec::new(), Vec::new());
    for s in sets {
        for j in 0..t {
            match s.get(j) {
                Some((h, y)) => {
                    for k in 0..HOLES {
                        idx.push(h.get(k).map_or(-1, |v| push(v, &mut feats)));
                        pres.push(h.len().min(HOLES).gt(&k) as u8 as f32);
                    }
                    idx.push(push(y, &mut feats));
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
    let n = feats.len() / VAL_DIM;
    let vals = value_enc(enc, ed, &Tensor::from_data(feats, vec![1, n, VAL_DIM]).to(default_device()));
    let idx = idx.into_iter().map(|i| if i < 0 { n as i64 } else { i }).collect();
    let tok = pair_tokens(ed, &vals, idx, pres);
    let (h, pooled) = set_enc_pairs(enc, ed, &tok, t, Some(&BoolTensor::from_data(pad, vec![1, sets.len(), t])));
    Cond { pairs: h.untracked(), pooled: pooled.untracked(), t, n: sets.iter().map(|s| s.len()).collect(), ret: Vec::new() }
}

fn vb(m: &VarMap) -> VarBuilder<'_> {
    VarBuilder::from_varmap(m).pp("dec")
}

fn emb(m: &VarMap, dd: &DecDims, name: &str, rows: usize, ids: Vec<i64>) -> Tensor {
    let n = ids.len();
    embedding(rows, dd.d, name, EmbeddingMode::Gather, &vb(m)).unwrap().forward(&IntTensor::from_data(ids, vec![1, n]))
}

fn pe(m: &VarMap, dd: &DecDims, ids: Vec<i64>) -> Tensor {
    emb(m, dd, "pe", PE_PROG as usize + dd.max_len + 1, ids)
}

/// The projected prefix: pair tokens `[1, B·t, d]` and pooled tokens `[1, B, d]`, segments added.
fn prefix(m: &VarMap, dd: &DecDims, c: &Cond) -> (Tensor, Tensor) {
    let v = vb(m);
    let bt = c.pairs.shape()[1];
    let pp = linear_b(dd.d_enc, dd.d, "in_pair", "in_pair_b", &v).unwrap().forward(&c.pairs) + pe(m, dd, vec![PE_PAIR; bt]);
    let po = linear_b(dd.d_enc, dd.d, "in_pool", "in_pool_b", &v).unwrap().forward(&c.pooled) + pe(m, dd, vec![PE_POOL; c.b()]);
    (pp, po)
}

/// Program inputs: tokens, positions from `<bos>`, and next-slot ids, `[1, N, d]`.
fn prog_in(m: &VarMap, dd: &DecDims, toks: Vec<i64>, pos: Vec<i64>, slots: Vec<i64>) -> Tensor {
    emb(m, dd, "tok", dd.vocab + 1, toks) + pe(m, dd, pos.into_iter().map(|p| PE_PROG + p).collect()) + emb(m, dd, "slot", N_SLOT_IDS, slots)
}

/// The retrieval prefix of every set, in order (`[1, ΣR, d]`, None when no set has one): per
/// retrieved program m, its feature token (`dec.rfeat` of the feature, plus `dec.rseg` row m),
/// then its tokens (`dec.tok`, `dec.rpe` by position, `dec.rseg` row m, `dec.slot`).
fn ret_in(m: &VarMap, dd: &DecDims, c: &Cond) -> Option<Tensor> {
    if c.ret.iter().all(|r| r.is_empty()) { return None; }
    assert!(dd.ret_m > 0, "retrieved programs given to a decoder without retrieval segments");
    let (mut feats, mut seg_f) = (Vec::new(), Vec::new());
    let (mut toks, mut pos, mut seg_t, mut slots) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // the order of positions: for each set, for each item, its feature then its tokens
    let mut order: Vec<(bool, usize)> = Vec::new();
    for r in &c.ret {
        for (mi, it) in r.iter().enumerate().take(dd.ret_m) {
            order.push((true, seg_f.len()));
            feats.extend_from_slice(&it.feat);
            seg_f.push(mi as i64);
            for (j, (&id, &sl)) in it.ids.iter().zip(&it.slots).enumerate().take(dd.ret_len) {
                order.push((false, toks.len()));
                toks.push(id as i64);
                pos.push(j as i64);
                seg_t.push(mi as i64);
                slots.push(sl as i64);
            }
        }
    }
    let v = vb(m);
    let nf = seg_f.len();
    let ft = linear_b(N_FEAT, dd.d, "rfeat", "rfeat_b", &v).unwrap().forward(&Tensor::from_data(feats, vec![1, nf, N_FEAT]).to(default_device()))
        + emb(m, dd, "rseg", dd.ret_m, seg_f);
    let nt = toks.len();
    let mut parts = vec![ft];
    if nt > 0 {
        parts.push(emb(m, dd, "tok", dd.vocab + 1, toks) + emb(m, dd, "rpe", dd.ret_len, pos) + emb(m, dd, "rseg", dd.ret_m, seg_t) + emb(m, dd, "slot", N_SLOT_IDS, slots));
    }
    let table = Tensor::cat(parts, 1);
    let idx: Vec<i64> = order.iter().map(|&(f, i)| if f { i as i64 } else { (nf + i) as i64 }).collect();
    let n = idx.len();
    Some(table.select(1, IntTensor::from_data(idx, vec![n])).reshape([1, n, dd.d]))
}

/// Residual dropout while training: probability and the step's seed.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub p: f64,
    pub seed: u64,
}

/// An inverted-dropout mask like `x` (0 or 1/(1 − p) per element), drawn on the host by a
/// SplitMix64 stream from `seed`.
fn drop_mask(x: &Tensor, p: f64, seed: u64) -> Tensor {
    let n: usize = x.shape().iter().product();
    let keep = (1.0 / (1.0 - p)) as f32;
    let thr = (p * (1u64 << 32) as f64) as u64;
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut r = z;
        r = (r ^ (r >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        r = (r ^ (r >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        r ^= r >> 31;
        for half in [r & 0xffff_ffff, r >> 32] {
            if v.len() < n { v.push(if half < thr { 0.0 } else { keep }); }
        }
    }
    Tensor::from_data(v, x.shape().to_vec()).to(x.device())
}

fn dropped(x: Tensor, d: Option<Drop>, k: u64) -> Tensor {
    match d {
        Some(d) if d.p > 0.0 => { let m = drop_mask(&x, d.p, d.seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ k); x * m }
        _ => x,
    }
}

fn block_parts<'a>(m: &'a VarMap, _dd: &DecDims, l: usize) -> VarBuilder<'a> {
    vb(m).pp(&format!("l{l}"))
}

fn ffn(dd: &DecDims, b: &VarBuilder, h: &Tensor) -> Tensor {
    let x = layer_norm(dd.d, "ln2", b).unwrap().forward(h);
    linear_b(dd.ffn, dd.d, "f2", "f2_b", b).unwrap().forward(&relu(&linear_b(dd.d, dd.ffn, "f1", "f1_b", b).unwrap().forward(&x)))
}

/// The blocks over B sequences of `t` positions (causal), then the final norm; with `drop`, the
/// input and each block's attention and feed-forward outputs are dropped out.
fn trunk(m: &VarMap, dd: &DecDims, h: Tensor, t: usize, drop: Option<Drop>) -> Tensor {
    let mut h = dropped(h, drop, 0);
    for l in 0..dd.layers {
        let b = block_parts(m, dd, l);
        let a = attention(AttentionConfig::causal(dd.d, dd.heads), &b.pp("att")).unwrap();
        let x = layer_norm(dd.d, "ln1", &b).unwrap().forward(&h);
        h = h + dropped(a.forward(&x, t), drop, 1 + 2 * l as u64);
        let f = ffn(dd, &b, &h);
        h = h + dropped(f, drop, 2 + 2 * l as u64);
    }
    layer_norm(dd.d, "lnf", &vb(m)).unwrap().forward(&h)
}

/// As `trunk`, reading `t` more positions of each sequence after the cached ones.
fn trunk_cached(m: &VarMap, dd: &DecDims, mut h: Tensor, t: usize, caches: &mut [KvCache]) -> Tensor {
    for (l, cache) in caches.iter_mut().enumerate().take(dd.layers) {
        let b = block_parts(m, dd, l);
        let a = attention(AttentionConfig::causal(dd.d, dd.heads), &b.pp("att")).unwrap();
        let x = layer_norm(dd.d, "ln1", &b).unwrap().forward(&h);
        h = h + a.forward_cached(&x, t, cache);
        h = h.clone() + ffn(dd, &b, &h);
    }
    layer_norm(dd.d, "lnf", &vb(m)).unwrap().forward(&h)
}

fn head(m: &VarMap, dd: &DecDims, x: &Tensor) -> Tensor {
    linear_b(dd.d, dd.vocab, "head", "head_b", &vb(m)).unwrap().forward(x)
}

/// One teacher-forced target: the program's tokens and slots (`dec_gram::linearise`), the input
/// holes' types and the result type.
#[derive(Clone, Debug)]
pub struct Target {
    pub ids: Vec<u32>,
    pub slots: Vec<u8>,
    pub sig: Vec<Ty>,
    pub ret: Ty,
}

/// The grammar's allowed tokens before each of `t`'s tokens.
pub fn masks(v: &DecVocab, dd: &DecDims, t: &Target) -> Vec<Vec<bool>> {
    let mut st = State::new(&t.sig, t.ret, dd.max_len);
    t.ids.iter().map(|&id| {
        let m = st.mask(v);
        st.push(v.kind(id));
        m
    }).collect()
}

/// Teacher forcing: the masked logits `[1, N, V]` at every target position of every row (rows in
/// order, N = the targets' total length), from conditioning `c` (one set per row).
pub fn tf_logits(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, rows: &[&Target]) -> Tensor {
    tf_logits_d(m, dd, v, c, rows, None)
}

/// As `tf_logits`, with dropout while training. A set's retrieved programs (`c.ret`) come after
/// its pooled token and before `<bos>`.
pub fn tf_logits_d(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, rows: &[&Target], drop: Option<Drop>) -> Tensor {
    assert_eq!(c.b(), rows.len());
    let b = rows.len();
    let (pp, po) = prefix(m, dd, c);
    let rt = ret_in(m, dd, c);
    let n_ret = rt.as_ref().map_or(0, |x| x.shape()[1]);
    let rlen: Vec<usize> = (0..b).map(|i| c.r(i)).collect();
    // program inputs: <bos> then the targets but the last
    let (mut toks, mut pos, mut slots) = (Vec::new(), Vec::new(), Vec::new());
    for r in rows {
        for j in 0..r.ids.len() {
            toks.push(if j == 0 { dd.bos() as i64 } else { r.ids[j - 1] as i64 });
            pos.push(j as i64);
            slots.push(r.slots[j] as i64);
        }
    }
    let n_prog = toks.len();
    let xi = prog_in(m, dd, toks, pos, slots);
    let d = dd.d;
    let zero = Tensor::zeros(vec![1, 1, d]).to(xi.device());
    let mut parts = vec![pp, po];
    if let Some(r) = rt { parts.push(r); }
    parts.push(xi);
    parts.push(zero);
    let table = Tensor::cat(parts, 1);
    let (base_po, base_ret) = (b * c.t, b * c.t + b);
    let (base_prog, z) = (base_ret + n_ret, base_ret + n_ret + n_prog);
    let len: Vec<usize> = rows.iter().enumerate().map(|(i, r)| c.n[i] + 1 + rlen[i] + r.ids.len()).collect();
    let tt = *len.iter().max().unwrap();
    let mut idx = Vec::with_capacity(b * tt);
    let mut out_pos = Vec::new();
    let (mut off, mut roff) = (0usize, 0usize);
    for (i, r) in rows.iter().enumerate() {
        let (n, rl) = (c.n[i], rlen[i]);
        for p in 0..tt {
            idx.push(if p < n { (i * c.t + p) as i64 } else if p == n { (base_po + i) as i64 } else if p <= n + rl { (base_ret + roff + p - n - 1) as i64 } else if p < len[i] { (base_prog + off + p - n - 1 - rl) as i64 } else { z as i64 });
        }
        for j in 0..r.ids.len() {
            out_pos.push((i * tt + n + 1 + rl + j) as i64);
        }
        off += r.ids.len();
        roff += rl;
    }
    let h = table.select(1, IntTensor::from_data(idx, vec![b * tt])).reshape([1, b * tt, d]);
    let h = trunk(m, dd, h, tt, drop);
    let nt = out_pos.len();
    let at = h.select(1, IntTensor::from_data(out_pos, vec![nt])).reshape([1, nt, d]);
    let logits = head(m, dd, &at);
    let mut add = Vec::with_capacity(nt * dd.vocab);
    for r in rows {
        for mk in masks(v, dd, r) {
            add.extend(mk.iter().map(|&ok| if ok { 0.0f32 } else { -1e9 }));
        }
    }
    logits + Tensor::from_data(add, vec![1, nt, dd.vocab]).to(default_device())
}

/// The teacher-forced loss (mean cross-entropy over target tokens, `[1]`) with the host's counts.
pub struct TfOut {
    pub loss: Tensor,
    pub tokens: usize,
    pub correct: usize,
    pub rows: usize,
    pub exact: usize,
}

pub fn tf_loss(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, rows: &[&Target]) -> TfOut {
    tf_loss_d(m, dd, v, c, rows, None)
}

pub fn tf_loss_d(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, rows: &[&Target], drop: Option<Drop>) -> TfOut {
    let logits = tf_logits_d(m, dd, v, c, rows, drop);
    let nt = logits.shape()[1];
    let tgt: Vec<i64> = rows.iter().flat_map(|r| r.ids.iter().map(|&x| x as i64)).collect();
    let lp = log_softmax(logits.clone().reshape([1, 1, nt, dd.vocab]), 3).reshape([1, nt, dd.vocab]);
    let onehot = IntTensor::from_data(tgt.clone(), vec![1, nt]).one_hot_float(dd.vocab, lp.dtype(), lp.device());
    let loss = -(lp * onehot).sum_dim(2).mean_dim(1).reshape([1]);
    let am = logits.untracked().argmax(2).to_vec();
    let (mut correct, mut exact, mut at) = (0, 0, 0);
    for r in rows {
        let ok = (0..r.ids.len()).filter(|j| am[at + j] == r.ids[*j] as i64).count();
        correct += ok;
        exact += usize::from(ok == r.ids.len());
        at += r.ids.len();
    }
    TfOut { loss, tokens: nt, correct, rows: rows.len(), exact }
}

// ------------------------------------------------------------------------------------- decoding

/// A finished proposal: its tokens and log-probability (under the mask).
#[derive(Clone, Debug)]
pub struct Proposal {
    pub ids: Vec<u32>,
    pub logp: f64,
}

/// Read one world's prefix (`c` holds one set) into fresh caches; the last position's output.
fn prefill(m: &VarMap, dd: &DecDims, c: &Cond, slot0: usize, caches: &mut Vec<KvCache>) -> Tensor {
    assert_eq!(c.b(), 1);
    let (pp, po) = prefix(m, dd, c);
    let n = c.n[0];
    let pp = pp.slice([0..1, 0..n, 0..dd.d]);
    let bos = prog_in(m, dd, vec![dd.bos() as i64], vec![0], vec![slot0 as i64]);
    let r = c.r(0);
    let mut parts = vec![pp, po];
    if let Some(rt) = ret_in(m, dd, c) { parts.push(rt); }
    parts.push(bos);
    let x = Tensor::cat(parts, 1);
    caches.clear();
    caches.extend((0..dd.layers).map(|_| KvCache::new()));
    let h = trunk_cached(m, dd, x, n + r + 2, caches);
    h.slice([0..1, n + r + 1..n + r + 2, 0..dd.d])
}

/// Reorder (and replicate) the caches' sequences: new sequence i is old `parents[i]`.
fn reorder(caches: &mut [KvCache], heads: usize, parents: &[usize]) {
    let idx: Vec<i64> = parents.iter().flat_map(|&p| (0..heads).map(move |h| (p * heads + h) as i64)).collect();
    let n = idx.len();
    for c in caches.iter_mut() {
        let (k, v) = c.get().map(|(k, v)| (k.clone(), v.clone())).expect("a filled cache");
        let it = IntTensor::from_data(idx.clone(), vec![n]);
        let (k, v) = (k.select(0, it.clone()), v.select(0, it));
        c.reset();
        c.append(k, v).unwrap();
    }
}

/// Host-side masked log-probabilities of logits `[1, S, V]` under each state's mask.
fn masked_logp(logits: &Tensor, states: &[State], v: &DecVocab, temp: f64) -> Vec<Vec<f64>> {
    let x = logits.to_vec_f64();
    let nv = v.len();
    states.iter().enumerate().map(|(s, st)| {
        let row = &x[s * nv..(s + 1) * nv];
        if st.done() { return vec![f64::NEG_INFINITY; nv]; }
        let mk = st.mask(v);
        let mx = row.iter().zip(&mk).filter(|x| *x.1).map(|x| *x.0 / temp).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = row.iter().zip(&mk).filter(|x| *x.1).map(|x| (*x.0 / temp - mx).exp()).sum();
        let lz = mx + z.ln();
        row.iter().zip(&mk).map(|(&l, &ok)| if ok { l / temp - lz } else { f64::NEG_INFINITY }).collect()
    }).collect()
}

fn step_in(m: &VarMap, dd: &DecDims, states: &[State], last: &[u32]) -> Tensor {
    let toks: Vec<i64> = last.iter().map(|&x| x as i64).collect();
    let pos: Vec<i64> = states.iter().map(|s| s.len.min(dd.max_len) as i64).collect();
    let slots: Vec<i64> = states.iter().map(|s| s.slot().map_or(0, |x| x.id()) as i64).collect();
    let n = toks.len();
    prog_in(m, dd, toks, pos, slots).reshape([1, n, dd.d])
}

/// Beam search of width `k` for one world (`c` holds one set): the finished programs, best first
/// (at most `k`, distinct token sequences).
pub fn beam(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, sig: &[Ty], ret: Ty, k: usize) -> Vec<Proposal> {
    let st0 = State::new(sig, ret, dd.max_len);
    let mut caches = Vec::new();
    let h = prefill(m, dd, c, st0.slot().unwrap().id(), &mut caches);
    let mut logits = head(m, dd, &h);
    let mut beams: Vec<(State, Vec<u32>, f64)> = vec![(st0, Vec::new(), 0.0)];
    let mut done: Vec<Proposal> = Vec::new();
    for _ in 0..dd.max_len {
        let states: Vec<State> = beams.iter().map(|b| b.0.clone()).collect();
        let lp = masked_logp(&logits, &states, v, 1.0);
        let mut cand: Vec<(f64, usize, u32)> = Vec::new();
        for (bi, row) in lp.iter().enumerate() {
            for (j, &l) in row.iter().enumerate() {
                if l.is_finite() { cand.push((beams[bi].2 + l, bi, j as u32)); }
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut next: Vec<(State, Vec<u32>, f64)> = Vec::new();
        let mut parents = Vec::new();
        for (score, bi, j) in cand {
            if next.len() >= k { break; }
            let mut st = beams[bi].0.clone();
            st.push(v.kind(j));
            let mut ids = beams[bi].1.clone();
            ids.push(j);
            if st.done() {
                done.push(Proposal { ids, logp: score });
            } else {
                next.push((st, ids, score));
                parents.push(bi);
            }
        }
        // logp only falls: stop once k are finished and no live beam can pass the k-th
        done.sort_by(|a, b| b.logp.total_cmp(&a.logp));
        done.truncate(k);
        if next.is_empty() || (done.len() >= k && next[0].2 <= done[k - 1].logp) { break; }
        reorder(&mut caches, dd.heads, &parents);
        let last: Vec<u32> = next.iter().map(|b| *b.1.last().unwrap()).collect();
        let states: Vec<State> = next.iter().map(|b| b.0.clone()).collect();
        let x = step_in(m, dd, &states, &last);
        let h = trunk_cached(m, dd, x, 1, &mut caches);
        logits = head(m, dd, &h);
        beams = next;
    }
    done.sort_by(|a, b| b.logp.total_cmp(&a.logp));
    done.truncate(k);
    done
}

/// `n` samples at temperature `temp` for one world (`c` holds one set), in draw order (not
/// deduplicated); each with its log-probability at temperature 1.
pub fn sample(m: &VarMap, dd: &DecDims, v: &DecVocab, c: &Cond, sig: &[Ty], ret: Ty, n: usize, temp: f64, rng: &mut ChaCha8Rng) -> Vec<Proposal> {
    let st0 = State::new(sig, ret, dd.max_len);
    let mut caches = Vec::new();
    let h = prefill(m, dd, c, st0.slot().unwrap().id(), &mut caches);
    reorder(&mut caches, dd.heads, &vec![0; n]);
    let mut logits = head(m, dd, &h).select(1, IntTensor::from_data(vec![0; n], vec![n])).reshape([1, n, dd.vocab]);
    let mut states: Vec<State> = vec![st0; n];
    let mut ids: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut lp: Vec<f64> = vec![0.0; n];
    for _ in 0..dd.max_len {
        if states.iter().all(|s| s.done()) { break; }
        let p1 = masked_logp(&logits, &states, v, 1.0);
        let pt = if temp == 1.0 { p1.clone() } else { masked_logp(&logits, &states, v, temp) };
        let mut last = Vec::with_capacity(n);
        for s in 0..n {
            if states[s].done() { last.push(dd.bos()); continue; }
            let u: f64 = rng.gen();
            let mut acc = 0.0;
            let mut pick = None;
            for (j, &l) in pt[s].iter().enumerate() {
                if !l.is_finite() { continue; }
                acc += l.exp();
                pick = Some(j);
                if acc >= u { break; }
            }
            let j = pick.expect("an allowed token") as u32;
            lp[s] += p1[s][j as usize];
            states[s].push(v.kind(j));
            ids[s].push(j);
            last.push(j);
        }
        let x = step_in(m, dd, &states, &last);
        let h = trunk_cached(m, dd, x, 1, &mut caches);
        logits = head(m, dd, &h);
    }
    ids.into_iter().zip(lp).zip(states).filter(|(_, s)| s.done()).map(|((ids, logp), _)| Proposal { ids, logp }).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups};
    use crate::disc::prefix;
    use crate::wm::dec_gram::{linearise, linearise_with, sketch, TokSig};
    use crate::wm::model::{encoder_vars, init_vars};
    use crate::wm::tokens::Vocab;
    use crate::wm::value::Val;
    use rand::SeedableRng;

    pub(crate) fn tiny() -> (Dims, VarMap, DecVocab, DecDims) {
        let enc_v = Vocab::build(&["(add (mul h0 3) 1)", "(cat h0 \"ab\")", "(t_s0002 h0 h0)"]);
        let ed = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 24, vocab: enc_v.len() };
        let enc = init_vars(&ed, 3);
        let v = DecVocab::new(&enc_v, &[TokSig { token: "t_s0002".into(), params: vec!["int".into(), "int".into()], ret: "int".into() }]);
        let dd = DecDims { d: 16, heads: 2, layers: 2, ffn: 32, max_len: 24, vocab: v.len(), d_enc: 16, ret_m: 0, ret_len: 0 };
        (ed, enc, v, dd)
    }

    fn ip(x: i64, y: i64) -> Pair { (vec![Val::Int(x)], Val::Int(y)) }

    fn target(v: &DecVocab, dd: &DecDims, p: &str) -> Target {
        let s = linearise(v, &prefix::parse(p).unwrap(), &[Ty::Int], Ty::Int, dd.max_len, false).unwrap();
        Target { ids: s.ids, slots: s.slots, sig: vec![Ty::Int], ret: Ty::Int }
    }

    #[test]
    fn set_enc_pairs_pools_as_set_enc() {
        let (ed, enc, _, _) = tiny();
        let sets: Vec<Vec<Pair>> = vec![vec![ip(1, 2), ip(3, 4), ip(5, 6)], vec![ip(2, 9)]];
        let r: Vec<&[Pair]> = sets.iter().map(|s| s.as_slice()).collect();
        let c = cond(&enc, &ed, &r);
        let e = crate::wm::tasks::sets(&enc, &ed, &r).to_vec();
        let p = c.pooled.to_vec();
        assert_eq!(c.pairs.shape(), &[1, 6, 16]);
        for (a, b) in e.iter().zip(&p) { assert_eq!(a.to_bits(), b.to_bits()); }
    }

    /// Cached decoding gives teacher forcing's logits; a training step moves the decoder only.
    #[test]
    fn cached_decoding_matches_teacher_forcing_and_the_encoder_stays_frozen() {
        let (ed, enc, v, dd) = tiny();
        let mut dec = init_dec_vars(&dd, 11);
        assert!(dec.iter().all(|(n, _)| n.starts_with("dec.")));
        assert!(encoder_vars(&dec).is_empty(), "no decoder var in the EMA target's domain");
        let shown = vec![ip(1, 4), ip(2, 7), ip(5, 16)];
        let c = cond(&enc, &ed, &[shown.as_slice()]);
        let t = target(&v, &dd, "(add (mul h0 3) 1)");
        let lg = tf_logits(&dec, &dd, &v, &c, &[&t]).to_vec();
        // the same positions step by step through the caches
        let st0 = State::new(&[Ty::Int], Ty::Int, dd.max_len);
        let mut caches = Vec::new();
        let h = prefill(&dec, &dd, &c, st0.slot().unwrap().id(), &mut caches);
        let mut l = head(&dec, &dd, &h).to_vec();
        let mut st = st0;
        let nv = dd.vocab;
        for (j, &id) in t.ids.iter().enumerate() {
            let mk = st.mask(&v);
            for x in 0..nv {
                if mk[x] { assert!((l[x] - lg[j * nv + x]).abs() < 1e-3, "position {j} token {x}: {} vs {}", l[x], lg[j * nv + x]); }
            }
            st.push(v.kind(id));
            if st.done() { break; }
            let x = step_in(&dec, &dd, std::slice::from_ref(&st), &[id]);
            l = head(&dec, &dd, &trunk_cached(&dec, &dd, x, 1, &mut caches)).to_vec();
        }
        // a padded batch gives each row its own logits
        let t2 = target(&v, &dd, "(t_s0002 h0 h0)");
        let shown2 = vec![ip(3, 6)];
        let c2 = cond(&enc, &ed, &[shown.as_slice(), shown2.as_slice()]);
        let both = tf_logits(&dec, &dd, &v, &c2, &[&t, &t2]).to_vec();
        for (a, b) in lg.iter().zip(&both) { assert!((a - b).abs() < 1e-3); }
        let alone2 = tf_logits(&dec, &dd, &v, &cond(&enc, &ed, &[shown2.as_slice()]), &[&t2]).to_vec();
        for (a, b) in alone2.iter().zip(&both[lg.len()..]) { assert!((a - b).abs() < 1e-3); }
        // one step: the decoder moves, the encoder does not; the loss is finite
        let enc_before: Vec<Vec<f32>> = enc.iter().map(|(_, x)| x.to_vec()).collect();
        let dec_before = dec.var("dec.head").to_vec();
        let mut opt = Adam::new(AdamConfig { lr: 1e-2, ..AdamConfig::default() }, ParamGroups::new(&dec), &dec);
        let lifted = dec.lifted();
        let o = tf_loss(&lifted, &dd, &v, &c2, &[&t, &t2]);
        assert!(o.loss.clone().untracked().to_vec()[0].is_finite());
        assert_eq!(o.tokens, t.ids.len() + t2.ids.len());
        let g = o.loss.sum().backward();
        opt.step(&mut dec, lifted.grads(&g), 1.0);
        assert_ne!(dec.var("dec.head").to_vec(), dec_before);
        let enc_after: Vec<Vec<f32>> = enc.iter().map(|(_, x)| x.to_vec()).collect();
        assert_eq!(enc_before, enc_after);
    }

    /// With retrieved programs in the prefix, cached decoding gives teacher forcing's logits, a
    /// padded batch of rows with different retrievals gives each row its own, and dropout changes
    /// the training logits only.
    #[test]
    fn retrieval_prefix_decodes_as_teacher_forcing() {
        let (ed, enc, v, dd0) = tiny();
        let dd = DecDims { ret_m: 2, ret_len: 12, ..dd0 };
        let dec = init_dec_vars(&dd, 13);
        let shown = vec![ip(1, 4), ip(2, 7), ip(5, 16)];
        let seq = |p: &str| linearise_with(&v, &prefix::parse(p).unwrap(), &[Ty::Int], Ty::Int, dd.ret_len, false, true).unwrap();
        let r1 = seq("(add (mul h0 3) 1)");
        assert!(r1.ids.iter().any(|&i| matches!(v.kind(i), crate::wm::dec_gram::Kind::Hole(Ty::Int))), "constants as holes");
        let item = |s: &crate::wm::dec_gram::Seq, bits: &[bool]| RetItem { ids: s.ids.clone(), slots: s.slots.clone(), feat: RetItem::feature(bits, !s.holes.is_empty()) };
        let its = vec![item(&r1, &[true, true, false]), item(&seq("(t_s0002 h0 h0)"), &[false, false, false])];
        let c = cond(&enc, &ed, &[shown.as_slice()]).with_ret(vec![its.clone()]);
        assert_eq!(c.r(0), its.iter().map(RetItem::width).sum::<usize>());
        let t = target(&v, &dd, "(add (mul h0 3) 1)");
        let lg = tf_logits(&dec, &dd, &v, &c, &[&t]).to_vec();
        let st0 = State::new(&[Ty::Int], Ty::Int, dd.max_len);
        let mut caches = Vec::new();
        let h = prefill(&dec, &dd, &c, st0.slot().unwrap().id(), &mut caches);
        let mut l = head(&dec, &dd, &h).to_vec();
        let mut st = st0;
        let nv = dd.vocab;
        for (j, &id) in t.ids.iter().enumerate() {
            let mk = st.mask(&v);
            for x in 0..nv {
                if mk[x] { assert!((l[x] - lg[j * nv + x]).abs() < 1e-3, "position {j} token {x}"); }
            }
            st.push(v.kind(id));
            if st.done() { break; }
            let x = step_in(&dec, &dd, std::slice::from_ref(&st), &[id]);
            l = head(&dec, &dd, &trunk_cached(&dec, &dd, x, 1, &mut caches)).to_vec();
        }
        // the retrieval changes the logits
        let plain = tf_logits(&dec, &dd, &v, &cond(&enc, &ed, &[shown.as_slice()]), &[&t]).to_vec();
        assert!(plain.iter().zip(&lg).any(|(a, b)| (a - b).abs() > 1e-4));
        // a batch: one row with two retrieved programs, one with none
        let shown2 = vec![ip(3, 6)];
        let t2 = target(&v, &dd, "(t_s0002 h0 h0)");
        let c2 = cond(&enc, &ed, &[shown.as_slice(), shown2.as_slice()]).with_ret(vec![its, vec![]]);
        let both = tf_logits(&dec, &dd, &v, &c2, &[&t, &t2]).to_vec();
        for (a, b) in lg.iter().zip(&both) { assert!((a - b).abs() < 1e-3); }
        let alone2 = tf_logits(&dec, &dd, &v, &cond(&enc, &ed, &[shown2.as_slice()]), &[&t2]).to_vec();
        for (a, b) in alone2.iter().zip(&both[lg.len()..]) { assert!((a - b).abs() < 1e-3); }
        // dropout: other logits while training, the same ones without
        let dr = tf_logits_d(&dec, &dd, &v, &c, &[&t], Some(Drop { p: 0.1, seed: 3 })).to_vec();
        assert!(dr.iter().zip(&lg).any(|(a, b)| (a - b).abs() > 1e-4));
        let nd = tf_logits_d(&dec, &dd, &v, &c, &[&t], Some(Drop { p: 0.0, seed: 3 })).to_vec();
        assert_eq!(nd, lg);
        // the zeroed control keeps the retrieved programs
        assert_eq!(c.zeroed().ret, c.ret);
    }

    /// Beam and samples are complete, well-formed programs; a short training run makes the beam's
    /// best the trained program.
    #[test]
    fn beam_and_samples_are_programs() {
        let (ed, enc, v, dd) = tiny();
        let mut dec = init_dec_vars(&dd, 5);
        let shown = vec![ip(1, 4), ip(2, 7), ip(5, 16)];
        let c = cond(&enc, &ed, &[shown.as_slice()]);
        let t = target(&v, &dd, "(add (mul h0 3) 1)");
        let mut opt = Adam::new(AdamConfig { lr: 3e-3, ..AdamConfig::default() }, ParamGroups::new(&dec), &dec);
        for _ in 0..60 {
            let lifted = dec.lifted();
            let o = tf_loss(&lifted, &dd, &v, &c, &[&t]);
            let g = o.loss.sum().backward();
            opt.step(&mut dec, lifted.grads(&g), 1.0);
        }
        let b = beam(&dec, &dd, &v, &c, &[Ty::Int], Ty::Int, 4);
        assert!(!b.is_empty() && b.len() <= 4);
        assert_eq!(b[0].ids, t.ids, "the trained program first");
        for w in b.windows(2) { assert!(w[0].logp >= w[1].logp); }
        let mut r = ChaCha8Rng::seed_from_u64(1);
        let s = sample(&dec, &dd, &v, &c, &[Ty::Int], Ty::Int, 16, 1.0, &mut r);
        assert!(!s.is_empty());
        for p in b.iter().chain(&s) {
            let sk = sketch(&v, &p.ids).unwrap();
            assert!(prefix::to_prefix(&sk.lit).is_ok());
            assert!(p.logp <= 1e-9);
        }
    }
}
