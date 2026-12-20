//! The stepwise policy: a small head on the frozen encoder that chooses the next
//! token of an episode (`step_env`). Proposing side only: its probabilities order and sample
//! candidates; Noetic's execution and checks decide every outcome, and no policy value enters
//! admission.
//!
//! - **Reads** (all from the frozen encoder, untracked): E of the shown pairs (unit), and per bank or
//!   built value E′ of its input → value pairs on the shown inputs (the EMA target, unit, as the
//!   bank scoring reads parts) and P′ of its program (the EMA target's program encoder, pooled,
//!   unit; zero when the encoder cannot read it), the share of shown outputs it gives, its type.
//!   With `mask_values` (the control) every executed value is hidden from the policy: E′ and the
//!   share are zero, the programs remain.
//! - **State:** [E, mean E′ of the built values, the last built E′ and P′, E ⊙ last E′, steps and
//!   values built (scaled), the output type, the pending decision] → MLP → h.
//! - **Heads:** top logits (STOP, PICK, each operator) from h; the bank pointer q_b(h) · k(item) and
//!   the slot pointer q_s([h, operator, slot]) · k(item) over the built values, scaled by 1/√H.
//!   Logits of a position fill the whole token layout; the environment's mask (−1e9 where refused)
//!   is applied identically in sampling, in training and to the reference (`nn::rl`'s convention).

use std::cell::RefCell;
use std::collections::HashMap;

use rand_chacha::ChaCha20Rng;

use super::comp_readout::embed;
use super::model::{prog_enc, ProgBatch};
use super::readout::Loaded;
use super::step_env::{Built, Episode, Layout, Pending, World};
use super::tasks::Pair;
use crate::nn::rl::sample_categorical;
use crate::nn::{linear_b, relu, Module, VarBuilder, VarMap};
use crate::disc::lang::Ty;
use crate::tensor::{default_device, IntTensor, Tensor};

pub const MASK_FILL: f32 = -1e9;

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct PolDims {
    pub d: usize,
    pub hidden: usize,
    pub layout: Layout,
    pub a_max: usize,
}

impl PolDims {
    pub fn fs(&self) -> usize { 5 * self.d + 2 + 5 + 3 }
    pub fn fk(&self) -> usize { 3 * self.d + 1 + 5 + 2 }
    pub fn fq(&self) -> usize { self.hidden + self.layout.n_ops + self.a_max }
}

fn lin(vb: &VarBuilder, i: usize, o: usize, n: &str) -> crate::nn::Linear {
    linear_b(i, o, n, &format!("{n}_b"), vb).unwrap()
}

/// The policy's vars (`sp.`) from `seed`.
pub fn init_policy(pd: &PolDims, seed: u64) -> VarMap {
    let map = RefCell::new(VarMap::new());
    {
        let vb = VarBuilder::init(&map, 1, seed).pp("sp");
        let h = pd.hidden;
        lin(&vb, pd.fs(), h, "s1");
        lin(&vb, h, h, "s2");
        lin(&vb, h, pd.layout.n_top(), "top");
        lin(&vb, pd.fk(), h, "k1");
        lin(&vb, h, h, "k2");
        lin(&vb, h, h, "qb");
        lin(&vb, pd.fq(), h, "qs");
    }
    map.into_inner()
}

fn ty_hot(t: Option<Ty>, out: &mut Vec<f32>) {
    for x in Ty::ALL { out.push(f32::from(t == Some(x))); }
}

/// The encoder reads of one world, cached by program text.
pub struct Reads<'a> {
    pub l: &'a Loaded,
    pub shown: Vec<Pair>,
    pub ew: Vec<f32>,
    ev: RefCell<HashMap<String, Vec<f32>>>,
    pv: RefCell<HashMap<String, Vec<f32>>>,
    /// Bank items, compact: per item [E′ (masked), P′, share (masked), type, 0, 0] (`2d + 8`); the
    /// product block E ⊙ E′ is rebuilt by `bank_full`. The value caches hold built values only.
    bank_c: Vec<f32>,
    bank_ix: HashMap<String, usize>,
    pub mask_values: bool,
    /// Encoder forward passes (embedded sets and programs), for the wall-clock disclosure.
    pub forwards: RefCell<usize>,
    /// The bank items' full features, built once per world (`bank_cached`).
    bank_f: std::cell::OnceCell<Vec<f32>>,
}

impl<'a> Reads<'a> {
    pub fn new(l: &'a Loaded, w: &World, pd: &PolDims, mask_values: bool) -> Reads<'a> {
        let ew = embed(&l.vars, &l.header.dims, &[w.shown.clone()]).remove(0);
        let r = Reads { l, shown: w.shown.clone(), ew, ev: RefCell::new(HashMap::new()), pv: RefCell::new(HashMap::new()), bank_c: Vec::new(), bank_ix: HashMap::new(), mask_values, forwards: RefCell::new(1), bank_f: std::cell::OnceCell::new() };
        let items: Vec<Built> = w.bank.iter().enumerate().map(|(j, b)| Built { text: b.text.clone(), ty: Some(b.ty), vals: b.vals.clone(), bank: Some(j), args: Vec::new() }).collect();
        let d = l.header.dims.d;
        let mut c = Vec::with_capacity(items.len() * (2 * d + 8));
        for ch in items.chunks(1024) {
            r.prefetch(ch);
            for it in ch {
                let mut f = Vec::with_capacity(pd.fk());
                r.item(w, it, false, 0, pd, &mut f);
                c.extend_from_slice(&f[..2 * d]);
                c.extend_from_slice(&f[3 * d..]);
            }
            r.ev.borrow_mut().clear();
            r.pv.borrow_mut().clear();
        }
        let bank_ix = items.iter().enumerate().map(|(j, b)| (b.text.clone(), j)).collect();
        Reads { bank_c: c, bank_ix, ..r }
    }

    /// The bank items' full features `[N * fk]` (the product block rebuilt).
    pub fn bank_full(&self) -> Vec<f32> {
        let d = self.l.header.dims.d;
        let c = 2 * d + 8;
        let n = self.bank_c.len() / c.max(1);
        let mut out = Vec::with_capacity(n * (3 * d + 8));
        for x in self.bank_c.chunks(c) {
            out.extend_from_slice(&x[..2 * d]);
            out.extend(self.ew.iter().zip(&x[..d]).map(|(a, e)| a * e));
            out.extend_from_slice(&x[2 * d..]);
        }
        out
    }

    /// `bank_full`, built once per world.
    pub fn bank_cached(&self) -> &[f32] { self.bank_f.get_or_init(|| self.bank_full()) }

    /// Bytes this world's reads hold.
    pub fn bytes(&self) -> usize { 4 * self.bank_c.len() }

    /// Embeds the values and programs of `items` not read yet, in batches.
    pub fn prefetch(&self, items: &[Built]) {
        let d = self.l.header.dims.d;
        let new_v: Vec<&Built> = { let c = self.ev.borrow(); let mut s = std::collections::HashSet::new(); items.iter().filter(|b| !c.contains_key(&b.text) && !self.bank_ix.contains_key(&b.text) && s.insert(b.text.clone())).collect() };
        if !new_v.is_empty() {
            let sets: Vec<Vec<Pair>> = new_v.iter().map(|b| self.shown.iter().map(|p| p.0.clone()).zip(b.vals.iter().cloned()).collect()).collect();
            let e = embed(&self.l.target, &self.l.header.dims, &sets);
            *self.forwards.borrow_mut() += sets.len().div_ceil(128);
            let mut c = self.ev.borrow_mut();
            for (b, x) in new_v.iter().zip(e) { c.insert(b.text.clone(), x); }
        }
        let new_p: Vec<&Built> = { let c = self.pv.borrow(); let mut s = std::collections::HashSet::new(); items.iter().filter(|b| !c.contains_key(&b.text) && !self.bank_ix.contains_key(&b.text) && s.insert(b.text.clone())).collect() };
        if !new_p.is_empty() {
            let vocab = &self.l.table.vocab;
            let max_t = self.l.header.dims.max_t;
            let toks: Vec<Option<super::tokens::Tokens>> = new_p.iter().map(|b| vocab.tokens(&b.text).ok().filter(|t| !t.ids.is_empty() && t.ids.len() <= max_t)).collect();
            let ok: Vec<usize> = (0..toks.len()).filter(|&i| toks[i].is_some()).collect();
            let mut out = vec![vec![0f32; d]; toks.len()];
            for ch in ok.chunks(256) {
                let pb = ProgBatch::new(&ch.iter().map(|&i| { let t = toks[i].as_ref().unwrap(); (t.ids.as_slice(), t.depth.as_slice()) }).collect::<Vec<_>>());
                let (_, pooled) = prog_enc(&self.l.target, &self.l.header.dims, &pb, None);
                *self.forwards.borrow_mut() += 1;
                let v = pooled.untracked().to_vec();
                for (k, &i) in ch.iter().enumerate() {
                    let row = &v[k * d..(k + 1) * d];
                    let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    out[i] = row.iter().map(|x| x / n).collect();
                }
            }
            let mut c = self.pv.borrow_mut();
            for (b, x) in new_p.iter().zip(out) { c.insert(b.text.clone(), x); }
        }
    }

    /// E′ (unit) of each item's pairs on the shown inputs, read through the cache (a lookahead's
    /// scoring; the forward passes are counted as the policy's reads are).
    pub fn value_ev(&self, items: &[Built]) -> Vec<Vec<f32>> {
        self.prefetch(items);
        items.iter().map(|b| self.ev_of(&b.text)).collect()
    }

    fn bank_slice(&self, t: &str, k: usize) -> Option<Vec<f32>> {
        let d = self.l.header.dims.d;
        let j = *self.bank_ix.get(t)?;
        let c = 2 * d + 8;
        Some(self.bank_c[j * c + k * d..j * c + (k + 1) * d].to_vec())
    }
    // a bank value's E′ is kept masked (E′·mv); the item and state features multiply by mv again
    fn ev_of(&self, t: &str) -> Vec<f32> { self.ev.borrow().get(t).cloned().or_else(|| self.bank_slice(t, 0)).unwrap_or_else(|| vec![0.0; self.l.header.dims.d]) }
    fn pv_of(&self, t: &str) -> Vec<f32> { self.pv.borrow().get(t).cloned().or_else(|| self.bank_slice(t, 1)).unwrap_or_else(|| vec![0.0; self.l.header.dims.d]) }

    /// One item's features (`fk`).
    fn item(&self, w: &World, b: &Built, built: bool, idx: usize, pd: &PolDims, out: &mut Vec<f32>) {
        let mv = if self.mask_values { 0.0 } else { 1.0 };
        let ev = self.ev_of(&b.text);
        out.extend(ev.iter().map(|x| x * mv));
        out.extend(self.pv_of(&b.text));
        out.extend(self.ew.iter().zip(&ev).map(|(a, x)| a * x * mv));
        let share = b.vals.iter().zip(&w.shown).filter(|(v, p)| **v == p.1).count() as f32 / w.shown.len().max(1) as f32;
        out.push(share * mv);
        ty_hot(b.ty, out);
        out.push(f32::from(built));
        out.push(idx as f32 / pd.layout.b_max.max(1) as f32);
    }

    /// The state features (`fs`), the operator-and-slot one-hot (`n_ops + a_max`) and the built
    /// items' features (`b_max * fk`, zero padded) of an episode's pending decision.
    pub fn position(&self, w: &World, ep: &Episode, pd: &PolDims) -> Pos {
        let d = self.l.header.dims.d;
        let mv = if self.mask_values { 0.0 } else { 1.0 };
        let mut s = Vec::with_capacity(pd.fs());
        s.extend_from_slice(&self.ew);
        let evs: Vec<Vec<f32>> = ep.built.iter().map(|b| self.ev_of(&b.text)).collect();
        let mut mean = vec![0f32; d];
        for e in &evs { for (m, x) in mean.iter_mut().zip(e) { *m += x / evs.len() as f32; } }
        s.extend(mean.iter().map(|x| x * mv));
        let last = evs.last().cloned().unwrap_or_else(|| vec![0.0; d]);
        s.extend(last.iter().map(|x| x * mv));
        s.extend(ep.built.last().map(|b| self.pv_of(&b.text)).unwrap_or_else(|| vec![0.0; d]));
        s.extend(self.ew.iter().zip(&last).map(|(a, x)| a * x * mv));
        s.push(ep.steps as f32 / w.cfg.steps.max(1) as f32);
        s.push(ep.built.len() as f32 / pd.layout.b_max.max(1) as f32);
        ty_hot(Some(w.ty_out), &mut s);
        let mut os = vec![0f32; pd.layout.n_ops + pd.a_max];
        match &ep.pending {
            Pending::Top => s.extend([1.0, 0.0, 0.0]),
            Pending::Bank => s.extend([0.0, 1.0, 0.0]),
            Pending::Slot { op, args } => {
                s.extend([0.0, 0.0, 1.0]);
                os[*op] = 1.0;
                os[pd.layout.n_ops + args.len().min(pd.a_max - 1)] = 1.0;
            }
        }
        let mut bf = Vec::with_capacity(pd.layout.b_max * pd.fk());
        for (i, b) in ep.built.iter().enumerate().take(pd.layout.b_max) { self.item(w, b, true, i, pd, &mut bf); }
        bf.resize(pd.layout.b_max * pd.fk(), 0.0);
        let mask = ep.mask(w);
        Pos { s, os, bf, mask, token: 0 }
    }
}

/// One decision as recorded for training: its features, mask and the token taken.
#[derive(Clone, Debug)]
pub struct Pos {
    pub s: Vec<f32>,
    pub os: Vec<f32>,
    pub bf: Vec<f32>,
    pub mask: Vec<bool>,
    pub token: u32,
}

fn t3(v: Vec<f32>, a: usize, b: usize) -> Tensor {
    Tensor::from_data(v, vec![1, a, b]).to(default_device())
}

/// The raw logits `[1, P, V]` of positions `ps` of one world (bank features `bank`, `n_bank`
/// items), on the policy `m`.
pub fn logits(m: &VarMap, pd: &PolDims, bank: &[f32], n_bank: usize, ps: &[&Pos]) -> Tensor {
    let kb = bank_keys(m, pd, bank, n_bank);
    logits_kb(m, pd, kb.as_ref(), n_bank, ps)
}

/// The bank items' pointer keys `[1, N, H]` on the policy `m` (None for an empty bank): computed
/// once per rollout, the policy being fixed within it.
pub fn bank_keys(m: &VarMap, pd: &PolDims, bank: &[f32], n_bank: usize) -> Option<Tensor> {
    if n_bank == 0 { return None; }
    let h = pd.hidden;
    let vb = VarBuilder::from_varmap(m).pp("sp");
    Some(lin(&vb, h, h, "k2").forward(&relu(&lin(&vb, pd.fk(), h, "k1").forward(&t3(bank.to_vec(), n_bank, pd.fk())))))
}

/// `logits` with the bank keys given (`bank_keys`).
pub fn logits_kb(m: &VarMap, pd: &PolDims, kb: Option<&Tensor>, n_bank: usize, ps: &[&Pos]) -> Tensor {
    let p = ps.len();
    let h = pd.hidden;
    let lay = pd.layout;
    let vb = VarBuilder::from_varmap(m).pp("sp");
    let s = t3(ps.iter().flat_map(|x| x.s.iter().copied()).collect(), p, pd.fs());
    let hs = relu(&lin(&vb, h, h, "s2").forward(&relu(&lin(&vb, pd.fs(), h, "s1").forward(&s))));
    let top = lin(&vb, h, lay.n_top(), "top").forward(&hs);
    let key = |x: &Tensor| lin(&vb, h, h, "k2").forward(&relu(&lin(&vb, pd.fk(), h, "k1").forward(x)));
    let scale = 1.0 / (h as f64).sqrt();
    let mut parts = vec![top];
    if let (true, Some(kb)) = (n_bank > 0, kb) {
        let qb = lin(&vb, h, h, "qb").forward(&hs);
        parts.push(qb.matmul(kb.clone().swap_dims(1, 2)).mul_scalar(scale));
    }
    if lay.bank_max > n_bank { parts.push(Tensor::zeros(vec![1, p, lay.bank_max - n_bank]).to(default_device())); }
    let kc = key(&t3(ps.iter().flat_map(|x| x.bf.iter().copied()).collect(), p * lay.b_max, pd.fk())).reshape([p, lay.b_max, h]);
    let q_in = Tensor::cat(vec![hs, t3(ps.iter().flat_map(|x| x.os.iter().copied()).collect(), p, lay.n_ops + pd.a_max)], 2);
    let qs = lin(&vb, pd.fq(), h, "qs").forward(&q_in).reshape([p, 1, h]);
    parts.push(qs.matmul(kc.swap_dims(1, 2)).mul_scalar(scale).reshape([1, p, lay.b_max]));
    Tensor::cat(parts, 2)
}

/// The additive mask `[1, P, V]` of positions (0 allowed, −1e9 refused).
pub fn mask_tensor(ps: &[&Pos], width: usize) -> Tensor {
    let mut v = Vec::with_capacity(ps.len() * width);
    for p in ps { v.extend(p.mask.iter().map(|&a| if a { 0.0 } else { MASK_FILL })); }
    t3(v, ps.len(), width)
}

/// Who chooses the tokens of a rollout.
#[derive(Clone, Copy)]
pub enum Chooser<'a> {
    Policy(&'a VarMap),
    /// Uniform over the allowed tokens (the no-model search's uniform variant).
    Uniform,
    /// The policy, with a lookahead choosing each operator application when the policy's sampled
    /// tokens complete one (`step_look`; PICKs and the top decisions stay the policy's).
    Look(&'a VarMap, &'a super::step_look::Look<'a>),
}

/// One episode of a rollout: its tokens' positions (recorded when asked), the episode and the
/// executions its steps added on the world.
pub struct Traj {
    pub ep: Episode,
    pub pos: Vec<Pos>,
    pub step_execs: usize,
    /// The execution keys its steps touched (`World::take_touched`), for re-charging in draw order.
    pub keys: Vec<String>,
}

/// `n` episodes on world `w` in lockstep, tokens drawn at temperature `temp` from the chooser
/// (the environment's mask on every draw); positions recorded with `record`.
#[allow(clippy::too_many_arguments)]
pub fn rollout(w: &World, r: Option<&Reads>, pd: &PolDims, who: Chooser, n: usize, temp: f64, rng: &mut ChaCha20Rng, record: bool) -> Vec<Traj> {
    use rand::Rng;
    let mut ts: Vec<Traj> = (0..n).map(|_| Traj { ep: Episode::new(), pos: Vec::new(), step_execs: 0, keys: Vec::new() }).collect();
    let width = pd.layout.width();
    let n_bank = w.bank.len();
    // the bank's features once per world and its keys once per rollout (the policy is fixed here)
    let kb = match (who, r) {
        (Chooser::Policy(m), Some(r)) | (Chooser::Look(m, _), Some(r)) => bank_keys(m, pd, r.bank_cached(), n_bank),
        _ => None,
    };
    loop {
        let act: Vec<usize> = (0..n).filter(|&i| ts[i].ep.end.is_none()).collect();
        if act.is_empty() { break; }
        // the uniform search reads no features: its positions carry the masks only
        let ps: Vec<Pos> = act.iter().map(|&i| match r {
            Some(r) => r.position(w, &ts[i].ep, pd),
            None => Pos { s: Vec::new(), os: Vec::new(), bf: Vec::new(), mask: ts[i].ep.mask(w), token: 0 },
        }).collect();
        let toks: Vec<u32> = match (who, r) {
            (Chooser::Uniform, _) | (_, None) => ps.iter().map(|p| {
                let ok: Vec<usize> = (0..width).filter(|&k| p.mask[k]).collect();
                ok[rng.gen_range(0..ok.len())] as u32
            }).collect(),
            (Chooser::Policy(m), Some(_)) | (Chooser::Look(m, _), Some(_)) => {
                let refs: Vec<&Pos> = ps.iter().collect();
                let lg = logits_kb(m, pd, kb.as_ref(), n_bank, &refs).untracked();
                let mk = mask_tensor(&refs, width);
                let t: IntTensor = sample_categorical(&lg, temp, Some(&mk), rng);
                t.to_vec().into_iter().map(|x| x as u32).collect()
            }
        };
        let mut new_items = Vec::new();
        for (k, &i) in act.iter().enumerate() {
            let before = w.spent().total();
            let tr = &mut ts[i];
            let _ = w.take_touched();
            let res = match (who, r) {
                (Chooser::Look(m, lk), Some(r)) if lk.completes(w, &tr.ep) => {
                    let (op, args) = lk.choose(w, r, pd, m, &tr.ep, toks[k]);
                    tr.ep.substitute(w, toks[k], op, &args)
                }
                _ => tr.ep.step(w, toks[k]),
            };
            if res.is_err() { tr.ep.end = Some(super::step_env::End::Stop); }
            tr.step_execs += w.spent().total() - before;
            tr.keys.extend(w.take_touched());
            if let Some(b) = tr.ep.built.last() { new_items.push(b.clone()); }
            if record { let mut p = ps[k].clone(); p.token = toks[k]; tr.pos.push(p); }
        }
        if let Some(r) = r { r.prefetch(&new_items); }
    }
    ts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rl::{reference_kl, tempered_logits, token_log_probs};

    /// The logits fill the layout, refused tokens get no probability under the mask, and the
    /// reference KL of a policy to itself is zero with the shared mask.
    #[test]
    fn logits_layout_and_mask() {
        let lay = Layout { n_ops: 3, bank_max: 7, b_max: 4 };
        let pd = PolDims { d: 8, hidden: 16, layout: lay, a_max: 2 };
        let m = init_policy(&pd, 3);
        let mk = |tok: u32, allowed: &[usize]| {
            let mut mask = vec![false; lay.width()];
            for &a in allowed { mask[a] = true; }
            Pos { s: (0..pd.fs()).map(|i| (i % 5) as f32 / 5.0).collect(), os: vec![0.0; 5], bf: (0..lay.b_max * pd.fk()).map(|i| (i % 3) as f32 / 3.0).collect(), mask, token: tok }
        };
        let ps = [mk(0, &[0, 1]), mk(lay.bank(2), &[lay.bank(0) as usize, lay.bank(2) as usize])];
        let refs: Vec<&Pos> = ps.iter().collect();
        let bank: Vec<f32> = (0..5 * pd.fk()).map(|i| (i % 7) as f32 / 7.0).collect();
        let lg = logits(&m, &pd, &bank, 5, &refs);
        assert_eq!(lg.shape(), &[1, 2, lay.width()]);
        let mask = mask_tensor(&refs, lay.width());
        let p = tempered_logits(lg.clone().reshape([1, 1, 2, lay.width()]), 1.0, Some(&mask.clone().reshape([1, 1, 2, lay.width()])));
        let lp = token_log_probs(p.clone(), &IntTensor::from_data(vec![0, lay.bank(2) as i64], vec![1, 1, 2])).to_vec();
        assert!(lp.iter().all(|x| x.is_finite() && *x <= 0.0));
        let probs: Vec<f32> = crate::tensor::softmax(p, 3).to_vec();
        let w = lay.width();
        let off: f32 = (0..w).filter(|&k| k != 0 && k != 1).map(|k| probs[k]).sum();
        assert!(off < 1e-6);
        let kl = reference_kl(lg.clone().reshape([1, 1, 2, w]), &lg.reshape([1, 1, 2, w]), 0.7, Some(&mask.reshape([1, 1, 2, w])), None, crate::nn::rl::TokenReduction::TokenMean).to_vec()[0];
        assert!(kl.abs() < 1e-6, "{kl}");
    }
}
