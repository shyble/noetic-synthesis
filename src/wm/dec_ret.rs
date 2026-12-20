//! Retrieval for the retrieval-conditioned proposal arm: the decoder reads the
//! shown pairs and up to M retrieved training programs. A proposer only: retrieved programs are
//! context, never evidence; candidates are admitted by execution alone.
//!
//! - **Pool:** the copy + fill pool (`dec_readout::copy_pool`): every real worlds' class of one hole
//!   of the input type in the builds' train split, plus the same generated classes drawn by the
//!   same seed. It is fixed before any readout. An entry is kept when the encoder reads its program
//!   (for its JE key) and the grammar writes its template within `ret_len` tokens.
//! - **Ranking:** by the cosine of the JE heads, the shown pairs' set embedding against each pool
//!   program's embedding (as `copy_je` ranks); the shown pairs only.
//! - **Item:** the program's template, every int, string and list constant a typed hole
//!   (`dec_gram::linearise_with`), and its execution feature: which shown pairs it satisfies after
//!   fill (`dec_fill::fill_bits`, its own constants tried first). Pool programs keep their training
//!   constants; only the holes are refilled from the shown pairs.
//! - **Training draw:** the `top` nearest, the target's own class left out except with probability
//!   `own_p`; each dropped with probability `drop`; M drawn uniformly from 0 to `m`; the first M
//!   kept. **Readout:** the `m` nearest, none left out.

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use super::dec_fill::{fill_bits, FillCfg};
use super::dec_gram::{infer_ty, linearise_with, DecVocab, Sketch};
use super::dec_model::{Cond, DecDims, RetItem};
use super::dec_readout::{abstract_consts, copy_pool_src};
use super::model::{nce_head, Dims};
use super::readout::{unit_rows, Loaded};
use super::stream::prog_of;
use super::tasks::{nce_progs, Pair, Prog};
use crate::nn::{l2_normalize, VarMap};
use crate::disc::lang::Ty;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::tensor::{default_device, Tensor};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct RetCfg {
    /// Retrieved programs at most (the decoder's `ret_m`).
    pub m: usize,
    /// Candidates drawn before the drops (training).
    pub top: usize,
    /// Probability of dropping each candidate (training).
    pub drop: f64,
    /// Probability of keeping the target's own class among the candidates (training).
    pub own_p: f64,
    /// The fill of the execution feature.
    pub feat: FillCfg,
    /// Generated classes per input type in the pool (as the copy pool's).
    pub n_gen: usize,
    pub seed: u64,
}

impl Default for RetCfg {
    fn default() -> Self {
        RetCfg { m: 4, top: 6, drop: 0.25, own_p: 0.1, feat: FillCfg { budget: 32, per_hole: 24, lossy_only: false }, n_gen: 20000, seed: 20261030 }
    }
}

/// A pool program: its tree, text, table class, template item (feature unset) and sketch.
pub struct RetEntry {
    pub lit: Lit,
    pub text: String,
    pub class: Option<u32>,
    pub ids: Vec<u32>,
    pub slots: Vec<u8>,
    pub sketch: Sketch,
    pub orig: Vec<Option<Lit>>,
}

/// One input type's pool: its entries and their JE keys (unit rows, and `[1, d, P]` on the device).
pub struct RetPool {
    pub ty: Ty,
    pub entries: Vec<RetEntry>,
    pub keys_t: Option<Tensor>,
    pub copy_pool_size: usize,
}

/// The pools for int and str inputs.
pub fn pools(l: &Loaded, dv: &DecVocab, dd: &DecDims, cfg: &RetCfg) -> Vec<RetPool> {
    pools_excluding(l, dv, dd, cfg, |_, _, _| false)
}

/// As `pools`, leaving out every class `skip(class id, source, class index)` names (the decoder's
/// validation classes, so a retrieval run can select on them). `copy_pool_size` counts the copy
/// pool before both the leave-out and the decoder's own refusals.
pub fn pools_excluding(l: &Loaded, dv: &DecVocab, dd: &DecDims, cfg: &RetCfg, skip: impl Fn(&str, &str, Option<u32>) -> bool) -> Vec<RetPool> {
    let ed = &l.header.dims;
    ["int", "str"].iter().map(|ty| {
        let t = Ty::parse(ty).unwrap();
        let (lits, texts, _, ids, srcs) = copy_pool_src(l, ty, cfg.n_gen, cfg.seed);
        let n0 = lits.len();
        let mut entries = Vec::new();
        let mut progs: Vec<Prog> = Vec::new();
        for (((lit, text), id), src) in lits.into_iter().zip(texts).zip(ids).zip(srcs) {
            if skip(&id, &src, l.table.class_index(&id)) { continue; }
            let Some(k) = l.table.vocab.tokens(&text).ok().filter(|k| k.ids.len() <= ed.max_t) else { continue };
            let Some(ret) = infer_ty(dv, &lit, &[t]) else { continue };
            let Ok(seq) = linearise_with(dv, &lit, &[t], ret, dd.ret_len.max(1), false, true) else { continue };
            let (sketch, orig) = abstract_consts(&lit);
            progs.push(prog_of(&l.table.vocab, &k));
            entries.push(RetEntry { lit, text, class: l.table.class_index(&id), ids: seq.ids, slots: seq.slots, sketch, orig });
        }
        let keys_t = (!progs.is_empty()).then(|| {
            let mut kk: Vec<f32> = Vec::with_capacity(progs.len() * ed.d);
            for ch in progs.chunks(256) {
                let pr: Vec<&Prog> = ch.iter().collect();
                for k in unit_rows(&nce_progs(&l.vars, ed, &pr).untracked().to_vec(), ed.d) { kk.extend(k); }
            }
            Tensor::from_data(kk, vec![1, progs.len(), ed.d]).to(default_device()).swap_dims(1, 2)
        });
        RetPool { ty: t, entries, keys_t, copy_pool_size: n0 }
    }).collect()
}

/// The JE queries of a conditioning's sets (`[B, d]` rows, unit), from its pooled embeddings.
pub fn queries(enc: &VarMap, ed: &Dims, c: &Cond) -> Vec<Vec<f32>> {
    unit_rows(&l2_normalize(&nce_head(enc, ed, "set", &c.pooled), 2, 1e-6).untracked().to_vec(), ed.d)
}

/// The scores of `qs` against a pool's keys, one row of P per query.
pub fn scores(p: &RetPool, qs: &[&[f32]]) -> Vec<Vec<f32>> {
    let Some(kt) = &p.keys_t else { return vec![Vec::new(); qs.len()] };
    let d = qs.first().map_or(0, |q| q.len());
    let n = p.entries.len();
    let flat: Vec<f32> = qs.iter().flat_map(|q| q.iter().copied()).collect();
    let s = Tensor::from_data(flat, vec![1, qs.len(), d]).to(default_device()).matmul(kt.clone()).untracked().to_vec();
    s.chunks(n).map(|x| x.to_vec()).collect()
}

/// The `n` best entries by score (ties to the earlier entry), leaving out class `skip`.
pub fn top_n(p: &RetPool, sc: &[f32], n: usize, skip: Option<u32>) -> Vec<usize> {
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(n + 1);
    for (i, &s) in sc.iter().enumerate() {
        if skip.is_some() && p.entries[i].class == skip { continue; }
        if best.len() == n && best.last().is_some_and(|b| s <= b.0) { continue; }
        let at = best.iter().position(|b| s > b.0).unwrap_or(best.len());
        best.insert(at, (s, i));
        best.truncate(n);
    }
    best.into_iter().map(|b| b.1).collect()
}

/// The items of entries `ix` for shown pairs `shown`: template tokens and execution feature; and
/// the feature's executions.
pub fn items(p: &RetPool, lib: &Library, ix: &[usize], shown: &[Pair], cfg: &RetCfg) -> (Vec<RetItem>, usize) {
    let mut ex = 0;
    let v = ix.iter().map(|&i| {
        let e = &p.entries[i];
        let (bits, n) = fill_bits(lib, &e.sketch, shown, &cfg.feat, &e.orig);
        ex += n;
        RetItem { ids: e.ids.clone(), slots: e.slots.clone(), feat: RetItem::feature(&bits, !e.sketch.holes.is_empty()) }
    }).collect();
    (v, ex)
}

/// The training draw from ranked candidates: each dropped with probability `drop`, M uniform in
/// 0..=m, the first M kept.
pub fn train_pick(cand: &[usize], cfg: &RetCfg, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let kept: Vec<usize> = cand.iter().copied().filter(|_| rng.gen::<f64>() >= cfg.drop).collect();
    let m = rng.gen_range(0..=cfg.m);
    kept.into_iter().take(m).collect()
}

/// The pool of an input type.
pub fn pool_of(pools: &[RetPool], t: Ty) -> Option<&RetPool> {
    pools.iter().find(|p| p.ty == t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(classes: &[Option<u32>]) -> RetPool {
        let e = |c: Option<u32>| RetEntry { lit: Lit::Int(0), text: String::new(), class: c, ids: vec![], slots: vec![], sketch: Sketch { lit: Lit::Int(0), holes: vec![] }, orig: vec![] };
        RetPool { ty: Ty::Int, entries: classes.iter().map(|&c| e(c)).collect(), keys_t: None, copy_pool_size: classes.len() }
    }

    #[test]
    fn top_n_skips_the_own_class_and_orders_by_score() {
        let p = pool(&[Some(1), Some(2), Some(3), None, Some(5)]);
        let sc = [0.1, 0.9, 0.5, 0.9, 0.7];
        assert_eq!(top_n(&p, &sc, 3, None), vec![1, 3, 4]);
        assert_eq!(top_n(&p, &sc, 3, Some(2)), vec![3, 4, 2]);
        assert_eq!(top_n(&p, &sc, 9, Some(9)).len(), 5);
        let mut r = <ChaCha8Rng as rand::SeedableRng>::seed_from_u64(3);
        let cfg = RetCfg::default();
        for _ in 0..50 {
            let k = train_pick(&[7, 8, 9, 10, 11, 12], &cfg, &mut r);
            assert!(k.len() <= cfg.m);
            assert!(k.windows(2).all(|w| w[0] < w[1]), "kept in rank order");
        }
    }
}
