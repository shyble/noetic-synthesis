//! Task 5, the next decision: from a state of a
//! library run's trace (the examples seen, the live hypotheses with their weights), predict
//!
//! - the representation of the experiment Noetic chose (`pred.t5c`: the state → V′ of the chosen input);
//! - the expected information gain of every recorded alternative (`pred.t5g`: [state, V(input)] → bits);
//! - the gain the answer realised (`pred.t5r`: [state, V(chosen), V(answer)] → bits), the hypotheses'
//!   posterior entropy before the probe less the entropy after its refutation, the weights renormalised
//!   over the hypotheses that survive;
//! - the next state's representation (`pred.t5n`: [state, V(chosen), V(answer)] → the EMA state of the
//!   state after the refutation).
//!
//! The state: [E(observed pairs), the weight-averaged P(hypothesis) over its top `K_HYP` hypotheses]
//! (2d). Rows are the `eig` probes with at least two alternatives and an observed answer. Hypothesis
//! programs have their input variables renamed to holes (a dict input's fields sorted, as the builder
//! does for trace programs). The split is the builder's world split (a hash of the world id).
//!
//! Training follows the plan's two stages: the heads on frozen encoders, then all of it jointly (task 5
//! alone, with the variance and covariance terms on the state; the EMA target follows the encoders).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use super::model::Dims;
use super::stream::prog_of;
use super::tasks::{cos_loss, sets, vc, Pair, Prog};
use super::tokens::Vocab;
use super::value::{features, Val, VAL_DIM};
use crate::nn::{linear_b, relu, Module, VarBuilder, VarMap};
use crate::disc::library::free_vars;
use crate::disc::lit::Lit;
use crate::disc::prefix::{parse, to_prefix};
use crate::disc::pyj::J;
use crate::disc::trace2::{Run, State};
use crate::tensor::{default_device, Tensor};

/// Hypotheses per state at most (the heaviest).
pub const K_HYP: usize = 8;
/// Alternatives per probe at most (the chosen one always kept).
pub const K_ALT: usize = 48;
const OBS_MAX: usize = 32;

#[derive(Clone, Debug)]
pub struct Hs {
    pub progs: Vec<Prog>,
    pub w: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Row5 {
    pub world: String,
    pub obs: Vec<Pair>,
    pub hyps: Hs,
    pub alts: Vec<Vec<Val>>,
    pub scores: Vec<f32>,
    pub chosen: usize,
    pub answer: Val,
    pub gain: f32,
    pub next_obs: Vec<Pair>,
    pub next_hyps: Hs,
}

/// The holes of one input: a dict's fields sorted by name, else the value itself.
fn holes(x: &J) -> Vec<Val> {
    let s = serde_json::from_str::<serde_json::Value>(&x.dumps()).unwrap_or(serde_json::Value::Null);
    match &s {
        serde_json::Value::Object(m) => {
            let mut k: Vec<&String> = m.keys().collect();
            k.sort();
            k.into_iter().take(3).map(|n| Val::from_json(&m[n])).collect()
        }
        v => vec![Val::from_json(v)],
    }
}

fn val(x: &J) -> Val { Val::from_json(&serde_json::from_str::<serde_json::Value>(&x.dumps()).unwrap_or(serde_json::Value::Null)) }

fn rename(e: &Lit, m: &HashMap<String, String>) -> Lit {
    match e {
        Lit::Tuple(v) if v.len() == 2 && v[0].as_str() == Some("var") => match v[1].as_str().and_then(|n| m.get(n)) {
            Some(h) => Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(h.as_str().into())]),
            None => e.clone(),
        },
        Lit::Tuple(v) => Lit::Tuple(v.iter().map(|x| rename(x, m)).collect()),
        _ => e.clone(),
    }
}

/// A hypothesis's program with its free variables as holes (sorted names), as tokens.
fn hyp_prog(vocab: &Vocab, prefix: &str, max_t: usize) -> Option<Prog> {
    let t = parse(prefix).ok()?;
    let mut fv: Vec<String> = free_vars(&t).into_iter().collect();
    fv.sort();
    if fv.len() > 3 { return None; }
    let m: HashMap<String, String> = fv.iter().enumerate().map(|(i, n)| (n.clone(), format!("h{i}"))).collect();
    let tk = vocab.tokens(&to_prefix(&rename(&t, &m)).ok()?).ok()?;
    (tk.ids.len() <= max_t).then(|| prog_of(vocab, &tk))
}

/// The posterior entropy (bits) of weights renormalised.
pub fn entropy(w: &[f64]) -> f64 {
    let s: f64 = w.iter().filter(|x| x.is_finite() && **x > 0.0).sum();
    if s <= 0.0 { return 0.0; }
    -w.iter().filter(|x| x.is_finite() && **x > 0.0).map(|x| { let p = x / s; p * p.log2() }).sum::<f64>()
}

fn weights(st: &State) -> Vec<f64> { st.hyps.iter().map(|h| h.get("w").and_then(J::as_f64).unwrap_or(0.0)).collect() }

fn state_parts(vocab: &Vocab, st: &State, max_t: usize) -> (Vec<Pair>, Hs) {
    let obs: Vec<Pair> = st.obs.iter().rev().take(OBS_MAX).rev().map(|(x, y)| (holes(x), val(y))).collect();
    let mut hs: Vec<(f64, &J)> = st.hyps.iter().map(|h| (h.get("w").and_then(J::as_f64).unwrap_or(0.0), h)).collect();
    hs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let (mut progs, mut w) = (Vec::new(), Vec::new());
    for (wi, h) in hs.into_iter().take(K_HYP) {
        if let Some(p) = h.get("prefix").and_then(J::as_str).and_then(|p| hyp_prog(vocab, p, max_t)) {
            progs.push(p);
            w.push(wi as f32);
        }
    }
    let s: f32 = w.iter().sum();
    if s > 0.0 { w.iter_mut().for_each(|x| *x /= s); }
    (obs, Hs { progs, w })
}

/// Counts of a trace's probe steps by why they were kept or not.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Counts {
    pub probes: usize,
    pub rows: usize,
    pub not_eig: usize,
    pub few_alternatives: usize,
    pub not_observed: usize,
    pub chosen_not_listed: usize,
    pub no_obs: usize,
}

/// The task-5 rows of one trace.
pub fn rows(run: &Run, vocab: &Vocab, max_t: usize, c: &mut Counts) -> Vec<Row5> {
    let mut out = Vec::new();
    for (si, s) in run.steps.iter().enumerate() {
        if s.kind != "probe" { continue; }
        c.probes += 1;
        let a = &s.action;
        if a.get("rule").and_then(J::as_str) != Some("eig") { c.not_eig += 1; continue; }
        if a.get("result").and_then(J::as_str) != Some("observed") { c.not_observed += 1; continue; }
        let alts: Vec<&J> = a.get("alternatives").and_then(J::items).map(|v| v.iter().collect()).unwrap_or_default();
        if alts.len() < 2 { c.few_alternatives += 1; continue; }
        let input = a.get("input").cloned().unwrap_or(J::Null);
        let key = input.dumps();
        let Some(ci) = alts.iter().position(|x| x.get("input").map(|i| i.dumps()) == Some(key.clone())) else { c.chosen_not_listed += 1; continue };
        let (Some(before), Some(after_probe)) = (run.state(s.state), run.state(s.next)) else { continue };
        // the refutation that follows this probe, if any
        let after = run.steps[si + 1..].iter().find(|t| t.world == s.world && t.kind == "refute" && t.state == s.next).and_then(|t| run.state(t.next)).unwrap_or(after_probe);
        let (obs, hyps) = state_parts(vocab, before, max_t);
        if obs.is_empty() { c.no_obs += 1; continue; }
        let (next_obs, next_hyps) = state_parts(vocab, after, max_t);
        // keep the chosen alternative and the first others, up to K_ALT
        let mut idx: Vec<usize> = (0..alts.len()).filter(|&i| i != ci).take(K_ALT - 1).collect();
        idx.insert(0, ci);
        out.push(Row5 {
            world: s.world.clone(),
            obs,
            hyps,
            alts: idx.iter().map(|&i| holes(alts[i].get("input").unwrap_or(&J::Null))).collect(),
            scores: idx.iter().map(|&i| alts[i].get("score").and_then(J::as_f64).unwrap_or(0.0) as f32).collect(),
            chosen: 0,
            answer: val(a.get("output").unwrap_or(&J::Null)),
            gain: (entropy(&weights(before)) - entropy(&weights(after))) as f32,
            next_obs,
            next_hyps,
        });
        c.rows += 1;
    }
    out
}

/// The worlds of `rows`.
pub fn worlds(rows: &[Row5]) -> BTreeSet<String> { rows.iter().map(|r| r.world.clone()).collect() }

// --------------------------------------------------------------------------------------- the model
/// The heads: name, input width in d, output width (in d, 0 for one scalar).
pub const HEADS: [(&str, usize, usize); 4] = [("t5c", 2, 1), ("t5g", 3, 0), ("t5r", 4, 0), ("t5n", 4, 2)];

/// The heads' vars (`pred.t5*`) for `dims`, from `seed`.
pub fn init_heads(dims: &Dims, seed: u64) -> VarMap {
    let map = RefCell::new(VarMap::new());
    {
        let vb = VarBuilder::init(&map, 1, seed);
        for (name, k, o) in HEADS {
            let q = vb.pp("pred").pp(name);
            linear_b(k * dims.d, dims.pred_hidden, "l1", "l1_b", &q).unwrap();
            linear_b(dims.pred_hidden, if o == 0 { 1 } else { o * dims.d }, "l2", "l2_b", &q).unwrap();
        }
    }
    map.into_inner()
}

/// Dropout on the heads' hidden layers while training: the probability, the seed and the step (the
/// call index of each head's mask).
#[derive(Clone, Copy, Debug, Default)]
pub struct Drop5 {
    pub p: f64,
    pub seed: u64,
    pub step: u64,
}

fn head(m: &VarMap, dims: &Dims, name: &str, x: &Tensor, drop: Option<Drop5>) -> Tensor {
    let (_, k, o) = HEADS.iter().find(|h| h.0 == name).copied().expect("a head");
    let vb = VarBuilder::from_varmap(m).pp("pred").pp(name);
    let mut h = relu(&linear_b(k * dims.d, dims.pred_hidden, "l1", "l1_b", &vb).unwrap().forward(x));
    if let Some(dr) = drop.filter(|d| d.p > 0.0) {
        h = crate::nn::Dropout::new(dr.p, dr.seed, name).forward_at(&h, true, dr.step);
    }
    linear_b(dims.pred_hidden, if o == 0 { 1 } else { o * dims.d }, "l2", "l2_b", &vb).unwrap().forward(&h)
}

/// V of each input: the mean over its holes `[1, N, d]`.
fn inputs_enc(m: &VarMap, dims: &Dims, xs: &[&[Val]]) -> Tensor {
    let total: usize = xs.iter().map(|x| x.len().max(1)).sum();
    let mut f = Vec::with_capacity(total * VAL_DIM);
    let mut w = vec![0f32; xs.len() * total];
    let mut j = 0;
    for (i, x) in xs.iter().enumerate() {
        let n = x.len().max(1);
        for k in 0..n {
            features(x.get(k).unwrap_or(&Val::None), &mut f);
            w[i * total + j] = 1.0 / n as f32;
            j += 1;
        }
    }
    let v = super::model::value_enc(m, dims, &Tensor::from_data(f, vec![1, total, VAL_DIM]).to(default_device()));
    Tensor::from_data(w, vec![1, xs.len(), total]).to(default_device()).matmul(v)
}

/// The states `[1, B, 2d]`: E(observations) and the weighted mean of P(hypotheses) (zero without any).
pub fn state_enc(m: &VarMap, dims: &Dims, parts: &[(&[Pair], &Hs)]) -> Tensor {
    let e = sets(m, dims, &parts.iter().map(|p| p.0).collect::<Vec<_>>());
    let all: Vec<&Prog> = parts.iter().flat_map(|p| p.1.progs.iter()).collect();
    let b = parts.len();
    let h = if all.is_empty() {
        Tensor::zeros(vec![1, b, dims.d]).to(default_device())
    } else {
        let pb = super::model::ProgBatch::new(&all.iter().map(|p| (p.ids.as_slice(), p.depth.as_slice())).collect::<Vec<_>>());
        let (_, pooled) = super::model::prog_enc(m, dims, &pb, None);
        let mut w = vec![0f32; b * all.len()];
        let mut j = 0;
        for (i, p) in parts.iter().enumerate() {
            for x in &p.1.w {
                w[i * all.len() + j] = *x;
                j += 1;
            }
        }
        Tensor::from_data(w, vec![1, b, all.len()]).to(default_device()).matmul(pooled)
    };
    Tensor::cat(vec![e, h], 2)
}

/// One batch's losses and readings.
pub struct Loss5 {
    pub total: Tensor,
    pub parts: [f64; 6],
    /// Per row: predicted chosen-input embedding `[d]` (unit), alternatives' target embeddings, predicted
    /// and recorded gains per alternative, predicted and realised gain.
    pub reads: Vec<Read5>,
}

#[derive(Clone, Debug)]
pub struct Read5 {
    pub alt_cos: Vec<f32>,
    pub g_pred: Vec<f32>,
    pub g_true: Vec<f32>,
    pub r_pred: f32,
    pub r_true: f32,
    pub next_loss: f32,
}

/// Task 5 on a batch; `vars` the online model (its encoders frozen or not by the caller), `target` the
/// EMA encoders.
/// `drop`: dropout on the heads (training only; None when reading).
pub fn task5(vars: &VarMap, target: &VarMap, dims: &Dims, batch: &[&Row5], w_var: f64, drop: Option<Drop5>) -> Loss5 {
    let d = dims.d;
    let b = batch.len();
    let s = state_enc(vars, dims, &batch.iter().map(|r| (r.obs.as_slice(), &r.hyps)).collect::<Vec<_>>());
    // chosen experiment
    let pc = head(vars, dims, "t5c", &s, drop);
    let alts: Vec<&[Val]> = batch.iter().flat_map(|r| r.alts.iter().map(|a| a.as_slice())).collect();
    let va_t = inputs_enc(target, dims, &alts).detach();
    let chosen_rows: Vec<i64> = { let mut o = 0; batch.iter().map(|r| { let i = o + r.chosen; o += r.alts.len(); i as i64 }).collect() };
    let tc = super::model::rows(&va_t, chosen_rows);
    let lc = cos_loss(&pc, &tc).sum_dim(1).reshape([1]).div_scalar(b as f64);
    // expected gain of every alternative
    let va = inputs_enc(vars, dims, &alts);
    let srep: Vec<i64> = batch.iter().enumerate().flat_map(|(i, r)| std::iter::repeat(i as i64).take(r.alts.len())).collect();
    let n_alt = srep.len();
    let s_alt = s.clone().select(1, crate::tensor::IntTensor::from_data(srep, vec![n_alt])).reshape([1, n_alt, 2 * d]);
    let pg = head(vars, dims, "t5g", &Tensor::cat(vec![s_alt, va.clone()], 2), drop).reshape([1, n_alt]);
    let g_true: Vec<f32> = batch.iter().flat_map(|r| r.scores.iter().copied()).collect();
    let lg = crate::nn::mse(pg.clone(), &Tensor::from_data(g_true.clone(), vec![1, n_alt]).to(default_device()));
    // realised gain and next state
    let vchosen = super::model::rows(&va, { let mut o = 0; batch.iter().map(|r| { let i = o + r.chosen; o += r.alts.len(); i as i64 }).collect() });
    let ans: Vec<Vec<Val>> = batch.iter().map(|r| vec![r.answer.clone()]).collect();
    let vans = inputs_enc(vars, dims, &ans.iter().map(|a| a.as_slice()).collect::<Vec<_>>());
    let x = Tensor::cat(vec![s.clone(), vchosen, vans], 2);
    let pr = head(vars, dims, "t5r", &x, drop).reshape([1, b]);
    let r_true: Vec<f32> = batch.iter().map(|r| r.gain).collect();
    let lr = crate::nn::mse(pr.clone(), &Tensor::from_data(r_true.clone(), vec![1, b]).to(default_device()));
    let pn = head(vars, dims, "t5n", &x, drop);
    let tn = state_enc(target, dims, &batch.iter().map(|r| (r.next_obs.as_slice(), &r.next_hyps)).collect::<Vec<_>>()).detach();
    let ln_rows = cos_loss(&pn, &tn);
    let ln = ln_rows.clone().sum_dim(1).reshape([1]).div_scalar(b as f64);
    let (var, cov) = if b >= 2 { vc(&s) } else { (Tensor::zeros(vec![1]).to(default_device()), Tensor::zeros(vec![1]).to(default_device())) };
    let total = lc.clone() + ln.clone() + lg.clone().mul_scalar(0.1) + lr.clone().mul_scalar(0.1) + var.clone().mul_scalar(w_var) + cov.clone().mul_scalar(w_var * 0.04);
    let host = |t: &Tensor| t.clone().untracked().to_vec_f64()[0];
    let parts = [host(&lc), host(&ln), host(&lg), host(&lr), host(&var), host(&cov)];
    // readings: cos of the chosen-input prediction with each alternative's target embedding
    let pcu = pc.untracked().to_vec();
    let vat = va_t.to_vec();
    let pgv = pg.untracked().to_vec();
    let prv = pr.untracked().to_vec();
    let lnv = ln_rows.untracked().to_vec();
    let mut reads = Vec::with_capacity(b);
    let mut o = 0;
    for (i, r) in batch.iter().enumerate() {
        let q = &pcu[i * d..(i + 1) * d];
        let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let alt_cos = (0..r.alts.len()).map(|j| {
            let k = &vat[(o + j) * d..(o + j + 1) * d];
            let kn = k.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (qn * kn)
        }).collect();
        reads.push(Read5 { alt_cos, g_pred: pgv[o..o + r.alts.len()].to_vec(), g_true: r.scores.clone(), r_pred: prv[i], r_true: r.gain, next_loss: lnv[i] });
        o += r.alts.len();
    }
    Loss5 { total, parts, reads }
}

// --------------------------------------------------------------------------------------- readouts
fn ranks_avg(v: &[f32]) -> Vec<f64> {
    let mut ix: Vec<usize> = (0..v.len()).collect();
    ix.sort_by(|a, b| v[*a].partial_cmp(&v[*b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < ix.len() {
        let mut j = i;
        while j + 1 < ix.len() && v[ix[j + 1]] == v[ix[i]] { j += 1; }
        for k in i..=j { r[ix[k]] = (i + j) as f64 / 2.0; }
        i = j + 1;
    }
    r
}

/// Spearman's rank correlation (average ranks for ties); None when either side is constant.
pub fn spearman(a: &[f32], b: &[f32]) -> Option<f64> {
    let (ra, rb) = (ranks_avg(a), ranks_avg(b));
    let n = ra.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in ra.iter().zip(&rb) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    (saa > 0.0 && sbb > 0.0).then(|| sab / (saa * sbb).sqrt())
}

/// The readouts over rows' readings: agreement with the chosen experiment (exact, and up to ties in
/// the recorded gain) against chance, the mean Spearman of predicted and recorded gains over states
/// whose recorded gains vary, the realised-gain error against predicting `mean_gain`, and the
/// next-state loss.
pub fn readout(reads: &[Read5], mean_gain: f64) -> serde_json::Value {
    let n = reads.len().max(1) as f64;
    let mut top1 = 0.0;
    let mut tied = 0.0;
    let (mut chance, mut chance_tied) = (0.0, 0.0);
    let mut sp = Vec::new();
    let (mut mae, mut mae0, mut nl) = (0.0, 0.0, 0.0);
    for r in reads {
        let k = r.alt_cos.len() as f64;
        let best = (0..r.alt_cos.len()).max_by(|a, b| r.alt_cos[*a].partial_cmp(&r.alt_cos[*b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
        if best == 0 { top1 += 1.0; }
        let mx = r.g_true.iter().cloned().fold(f32::MIN, f32::max);
        let n_max = r.g_true.iter().filter(|x| (**x - mx).abs() <= 1e-9 * mx.abs().max(1.0)).count() as f64;
        if (r.g_true[best] - mx).abs() <= 1e-9 * mx.abs().max(1.0) { tied += 1.0; }
        chance += 1.0 / k;
        chance_tied += n_max / k;
        if let Some(s) = spearman(&r.g_pred, &r.g_true) { sp.push(s); }
        mae += (r.r_pred - r.r_true).abs() as f64;
        mae0 += (mean_gain - r.r_true as f64).abs();
        nl += r.next_loss as f64;
    }
    let spm = if sp.is_empty() { f64::NAN } else { sp.iter().sum::<f64>() / sp.len() as f64 };
    serde_json::json!({
        "rows": reads.len(),
        "chosen_top1": top1 / n, "chosen_top1_chance": chance / n,
        "chosen_top1_up_to_ties": tied / n, "chosen_top1_up_to_ties_chance": chance_tied / n,
        "eig_spearman_mean": spm, "eig_states_with_varying_gain": sp.len(),
        "realised_gain_mae_bits": mae / n, "realised_gain_mae_bits_mean_baseline": mae0 / n,
        "next_state_loss": nl / n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probe with its alternatives and refutation gives one row: the chosen input first, the
    /// realised gain from the weights before and after, the next state after the refutation; the
    /// heads train on it.
    #[test]
    fn rows_from_a_trace_and_a_step() {
        use crate::disc::trace2 as t2;
        let p = std::env::temp_dir().join(format!("wm_task5_test_{}.jsonl", std::process::id())).to_str().unwrap().to_string();
        t2::open(&p).unwrap();
        let o1 = vec![(Lit::Int(1), Lit::Int(2))];
        t2::begin_world("w", "h", J::Dict(vec![]), &o1);
        let s0 = t2::cur().unwrap();
        let hyp = |pre: &str, w: f64| J::Dict(vec![(J::str("prefix"), J::str(pre)), (J::str("tree"), J::str("")), (J::str("w"), J::Float(w))]);
        let s1 = t2::state_full(&o1, &[Lit::Int(1)], 1, None, vec![hyp("(add x 1)", 0.5), hyp("(mul x 2)", 0.5)]);
        t2::step("search", s0, J::Dict(vec![]), s1);
        let o2 = vec![(Lit::Int(1), Lit::Int(2)), (Lit::Int(3), Lit::Int(4))];
        let s2 = t2::state_derived(Some(&o2), s1, &[], None);
        let alt = |x: i64, sc: f64| J::Dict(vec![(J::str("input"), J::Int(x)), (J::str("score"), J::Float(sc)), (J::str("source"), J::str("noetic"))]);
        t2::step("probe", s1, J::Dict(vec![(J::str("input"), J::Int(3)), (J::str("rule"), J::str("eig")), (J::str("alternatives"), J::List(vec![alt(5, 0.5), alt(3, 1.0)])),
                                           (J::str("result"), J::str("observed")), (J::str("output"), J::Int(4))]), s2);
        let s3 = t2::state_derived(Some(&o2), s2, &[1], None);
        t2::step("refute", s2, J::Dict(vec![]), s3);
        t2::close();
        let run = t2::read(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        let v = Vocab::build(&["(add h0 1)", "(mul h0 2)"]);
        let mut c = Counts::default();
        let rs = rows(&run, &v, 64, &mut c);
        assert_eq!((c.probes, c.rows), (1, 1));
        let r = &rs[0];
        assert_eq!((r.chosen, r.scores.clone(), r.obs.len(), r.next_obs.len()), (0, vec![1.0, 0.5], 1, 2));
        assert!((r.gain - 1.0).abs() < 1e-6, "one bit: two equal hypotheses to one");
        assert_eq!((r.hyps.progs.len(), r.next_hyps.progs.len()), (2, 1));
        // the heads on a tiny model: a step runs and the readout counts the row
        let dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 64, vocab: v.len() };
        let mut m = super::super::model::init_vars(&dims, 1);
        for (n, t) in init_heads(&dims, 2).iter() { m.insert(n, t.clone()).unwrap(); }
        let tg = super::super::model::encoder_vars(&m);
        let l = task5(&m.lifted(), &tg, &dims, &[r, r], 1.0, Some(Drop5 { p: 0.1, seed: 3, step: 0 }));
        assert!(l.total.clone().untracked().to_vec_f64()[0].is_finite());
        assert_eq!(readout(&l.reads, 1.0)["rows"], 2);
    }

    #[test]
    fn entropy_and_spearman() {
        assert!((entropy(&[1.0, 1.0]) - 1.0).abs() < 1e-12);
        assert!((entropy(&[2.0, 2.0, 0.0, 4.0]) - 1.5).abs() < 1e-12);
        assert_eq!(entropy(&[]), 0.0);
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]).unwrap() - 1.0).abs() < 1e-12);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]).unwrap() + 1.0).abs() < 1e-12);
        assert!(spearman(&[1.0, 1.0], &[1.0, 2.0]).is_none());
        let r = readout(&[Read5 { alt_cos: vec![0.9, 0.1], g_pred: vec![1.0, 0.0], g_true: vec![2.0, 1.0], r_pred: 1.0, r_true: 1.5, next_loss: 0.2 }], 1.0);
        assert_eq!(r["chosen_top1"], 1.0);
        assert_eq!(r["chosen_top1_chance"], 0.5);
        assert_eq!(r["realised_gain_mae_bits"], 0.5);
    }
}
