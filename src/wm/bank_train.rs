//! The bank scoring head's rows, trainer and validation table (the design, step 2; `bank_score`).
//!
//! - **Rows** from the training worlds only: each world's first `sets` example sets, each set's
//!   bank from its shown inputs at the node cap; every positive (a value of a sub-program of the
//!   world's solution on those inputs) and `neg` negatives drawn uniformly from the rest of the bank
//!   (the bank is in cost order, so the draw follows the bank's spread over costs). Worlds whose id
//!   hashes to 0 mod `val_mod` are the validation worlds (their rows only evaluate).
//! - **Training:** the head on the frozen encoder's embeddings (E of the shown pairs, E′ of the
//!   input → value pairs, from the encoder's EMA target as the assembly beam reads parts), weighted
//!   cross-entropy with the two classes weighted equally, Adam; an evaluation every `eval_every`
//!   steps on the validation rows (loss, AUC); keep-best on the validation loss, early stop after
//!   `patience` evaluations without a gain, or at the step or time budget.
//! - **Validation table** with the best head: on each validation world's first set, its whole bank
//!   scored, the ranks of the positives under the head's order and under the plain cost order.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::bank_score::{auc, feats, head_logits, init_head, pos_ranks, scores, shown_xs, solution_keys, vkey, world_bank, BankVal, HeadDims};
use super::ckpt;
use super::comp_readout::embed;
use super::dec_readout::make_bank;
use super::readout::Loaded;
use super::tasks::Pair;
use super::value::Val;
use super::worlds::Case;
use crate::nn::{masked_cross_entropy, Adam, AdamConfig, Optimizer, ParamGroups, VarMap};
use crate::disc::bank::Lang;
use crate::disc::lang::Ty;
use crate::disc::library::Library;
use crate::disc::prefix;
use crate::tensor::{default_device, IntTensor, Tensor};

pub const FORMAT: &str = "noetic-wm-bank-head";

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BankCfg {
    /// The bank's node cap (the same for training banks, held-out banks and the S arm).
    pub cap: i64,
    pub sets: usize,
    pub neg: usize,
    pub hidden: usize,
    pub lr: f64,
    pub batch: usize,
    pub steps: usize,
    pub minutes: f64,
    pub eval_every: usize,
    pub patience: usize,
    pub val_mod: u64,
    pub seed: u64,
}

impl Default for BankCfg {
    fn default() -> Self {
        BankCfg { cap: 20000, sets: 4, neg: 48, hidden: 512, lr: 1e-3, batch: 256, steps: 20000, minutes: 45.0, eval_every: 250, patience: 8, val_mod: 7, seed: 20261030 }
    }
}

fn hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
    h
}

fn median_u(mut v: Vec<u64>) -> Option<u64> {
    v.sort();
    v.get(v.len() / 2).copied()
}

pub fn is_val(id: &str, m: u64) -> bool {
    m > 0 && hash(id) % m == 0
}

fn ty_of(v: &Val) -> Option<Ty> {
    match v {
        Val::Int(_) => Some(Ty::Int),
        Val::Str(_) => Some(Ty::Str),
        Val::Bool(_) => Some(Ty::Bool),
        _ => None,
    }
}

/// A set's input and output types (one hole).
pub fn set_types(shown: &[Pair]) -> Option<(Ty, Ty)> {
    let p = shown.first()?;
    Some((ty_of(p.0.first()?)?, ty_of(&p.1)?))
}

/// The value's pairs on the shown inputs (what E′ reads).
pub fn value_pairs(shown: &[Pair], vals: &[Val]) -> Vec<Pair> {
    shown.iter().map(|p| p.0.clone()).zip(vals.iter().cloned()).collect()
}

/// One set's bank, labels and reachability.
pub struct SetBank {
    pub bank: Vec<BankVal>,
    pub nodes: i64,
    pub labels: Vec<bool>,
    /// Sub-program keys of the solution, how many of them are in the bank, and whether the root is.
    pub parts: usize,
    pub parts_in_bank: usize,
    pub root_in_bank: bool,
}

/// The bank of `shown` at `cap`, labelled against `program` (None: unlabelled).
pub fn set_bank(lang: &Lang, lib: &Library, shown: &[Pair], program: Option<&str>, cap: i64) -> Option<SetBank> {
    let (ti, to) = set_types(shown)?;
    let (bank, nodes) = world_bank(make_bank(lang, shown, ti, to), lib, cap);
    let (keys, root) = match program.and_then(|p| prefix::parse(p).ok()) {
        Some(p) => solution_keys(lib, &p, &shown_xs(shown)),
        None => (HashSet::new(), None),
    };
    let bk: Vec<String> = bank.iter().map(|b| vkey(&b.vals)).collect();
    let labels: Vec<bool> = bk.iter().map(|k| keys.contains(k)).collect();
    let present: HashSet<&String> = bk.iter().filter(|k| keys.contains(*k)).collect();
    Some(SetBank { nodes, parts: keys.len(), parts_in_bank: present.len(), root_in_bank: root.is_some_and(|r| present.contains(&r)), bank, labels })
}

/// Ranking readings of one scored bank: the positives' ranks under the head's order and under the
/// plain cost order (the bank's), and the share of positives in the first M of each.
pub fn rank_reading(sc: &[f32], labels: &[bool], ms: &[usize]) -> J {
    let n = sc.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
    let cost: Vec<usize> = (0..n).collect();
    let (rs, rc) = (pos_ranks(&order, labels), pos_ranks(&cost, labels));
    let np = rs.len();
    let within = |r: &[usize], m: usize| r.iter().filter(|&&x| x < m).count();
    json!({
        "bank": n, "positives": np,
        "first_rank_score": rs.first(), "first_rank_cost": rc.first(),
        "last_rank_score": rs.last(), "last_rank_cost": rc.last(),
        "in_top": ms.iter().map(|&m| (m.to_string(), json!({"score": within(&rs, m), "cost": within(&rc, m)}))).collect::<BTreeMap<_, _>>(),
        "auc": auc(sc, labels),
    })
}

/// Summary over rank readings: medians of the first and last positive ranks (score, cost), the
/// positives within each M (summed), and the sets with every positive within M.
pub fn rank_summary(rs: &[J], ms: &[usize]) -> J {
    let med = |k: &str| {
        let mut v: Vec<f64> = rs.iter().filter_map(|r| r[k].as_f64()).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        if v.is_empty() { J::Null } else { json!(v[v.len() / 2]) }
    };
    let pos: u64 = rs.iter().filter_map(|r| r["positives"].as_u64()).sum();
    let mut top = BTreeMap::new();
    for &m in ms {
        let k = m.to_string();
        let s: u64 = rs.iter().filter_map(|r| r["in_top"][&k]["score"].as_u64()).sum();
        let c: u64 = rs.iter().filter_map(|r| r["in_top"][&k]["cost"].as_u64()).sum();
        let alls = rs.iter().filter(|r| r["positives"].as_u64() > Some(0) && r["in_top"][&k]["score"] == r["positives"]).count();
        let allc = rs.iter().filter(|r| r["positives"].as_u64() > Some(0) && r["in_top"][&k]["cost"] == r["positives"]).count();
        top.insert(k, json!({"positives_score": s, "positives_cost": c, "sets_all_score": alls, "sets_all_cost": allc}));
    }
    let mut au: Vec<f64> = rs.iter().filter_map(|r| r["auc"].as_f64()).collect();
    au.sort_by(|a, b| a.total_cmp(b));
    json!({"sets": rs.len(), "sets_with_positives": rs.iter().filter(|r| r["positives"].as_u64() > Some(0)).count(), "positives": pos,
           "median_first_rank_score": med("first_rank_score"), "median_first_rank_cost": med("first_rank_cost"),
           "median_last_rank_score": med("last_rank_score"), "median_last_rank_cost": med("last_rank_cost"),
           "in_top": top, "median_auc": au.get(au.len() / 2)})
}

/// The unit E of each set and E′ of each value set, through the frozen encoder.
fn world_e(l: &Loaded, shown: &[Vec<Pair>]) -> Vec<Vec<f32>> {
    embed(&l.vars, &l.header.dims, shown)
}

fn value_e(l: &Loaded, sets: &[Vec<Pair>]) -> Vec<Vec<f32>> {
    embed(&l.target, &l.header.dims, sets)
}

/// The head's scores of a whole bank for one set (embedded in chunks).
pub fn score_bank(l: &Loaded, head: &VarMap, hd: &HeadDims, shown: &[Pair], ew: &[f32], bank: &[BankVal]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bank.len());
    for ch in bank.chunks(2048) {
        let ps: Vec<Vec<Pair>> = ch.iter().map(|b| value_pairs(shown, &b.vals)).collect();
        let ev = value_e(l, &ps);
        let mut x = Vec::with_capacity(ev.len() * 3 * hd.d);
        for v in &ev { feats(ew, v, &mut x); }
        out.extend(scores(head, hd, &x));
    }
    out
}

struct Row {
    set: usize,
    ev: Vec<f32>,
    pos: bool,
}

fn loss_of(head: &VarMap, hd: &HeadDims, set_e: &[Vec<f32>], rows: &[&Row], wpos: f32, wneg: f32) -> Tensor {
    let b = rows.len();
    let mut x = Vec::with_capacity(b * 3 * hd.d);
    for r in rows { feats(&set_e[r.set], &r.ev, &mut x); }
    let t = Tensor::from_data(x, vec![1, b, 3 * hd.d]).to(default_device());
    let lg = head_logits(head, hd, &t).reshape([1, b, 1, 2]);
    let ids = IntTensor::from_data(rows.iter().map(|r| i64::from(r.pos)).collect(), vec![1, b, 1]);
    let w = Tensor::from_data(rows.iter().map(|r| if r.pos { wpos } else { wneg }).collect(), vec![1, b, 1]).to(default_device());
    masked_cross_entropy(lg, &ids, &w)
}

/// Builds the rows, trains the head and writes `out/` (header.json, head.bin, log.jsonl); returns
/// the header.
pub fn train(l: &Loaded, lang: &Lang, lib: &Library, cases: &[Case], out: &Path, cfg: &BankCfg) -> Result<J, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(out.join("log.jsonl")).map_err(|e| e.to_string())?;
    let mut line = |v: J| { use std::io::Write as _; let _ = writeln!(log, "{v}"); eprintln!("{v}"); };
    let t0 = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let (mut shown_sets, mut set_val) = (Vec::new(), Vec::new());
    let mut rows: Vec<Row> = Vec::new();
    let mut stats: Vec<J> = Vec::new();
    // validation worlds' first sets, kept for the table: (set index, bank)
    let mut val_full: Vec<(usize, SetBank)> = Vec::new();
    for c in cases {
        let val = is_val(&c.id, cfg.val_mod);
        for (si, (sh, _)) in c.sets.iter().take(cfg.sets).enumerate() {
            let Some(sb) = set_bank(lang, lib, sh, c.program.as_deref(), cfg.cap) else { continue };
            let set = shown_sets.len();
            shown_sets.push(sh.clone());
            set_val.push(val);
            let pos: Vec<usize> = (0..sb.bank.len()).filter(|&i| sb.labels[i]).collect();
            let mut neg: Vec<usize> = (0..sb.bank.len()).filter(|&i| !sb.labels[i]).collect();
            neg.shuffle(&mut rng);
            neg.truncate(cfg.neg);
            let ps: Vec<Vec<Pair>> = pos.iter().chain(&neg).map(|&i| value_pairs(sh, &sb.bank[i].vals)).collect();
            let ev = value_e(l, &ps);
            for (k, e) in ev.into_iter().enumerate() { rows.push(Row { set, ev: e, pos: k < pos.len() }); }
            stats.push(json!({"world": c.id, "set": si, "val": val, "bank": sb.bank.len(), "nodes": sb.nodes, "positives": pos.len(), "parts": sb.parts, "parts_in_bank": sb.parts_in_bank, "root_in_bank": sb.root_in_bank}));
            if val && si == 0 { val_full.push((set, sb)); }
        }
        if stats.len() % 100 == 0 { line(json!({"event": "rows", "sets": stats.len(), "rows": rows.len(), "elapsed_s": t0.elapsed().as_secs_f64()})); }
    }
    let set_e = world_e(l, &shown_sets);
    let (tr, va): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| !set_val[r.set]);
    let npos = tr.iter().filter(|r| r.pos).count().max(1);
    let nneg = tr.iter().filter(|r| !r.pos).count().max(1);
    let (wpos, wneg) = (0.5 * tr.len() as f32 / npos as f32, 0.5 * tr.len() as f32 / nneg as f32);
    let reach = |v: bool| {
        let s: Vec<&J> = stats.iter().filter(|j| j["val"].as_bool() == Some(v)).collect();
        json!({"sets": s.len(), "all_parts_in_bank": s.iter().filter(|j| j["parts"].as_u64() > Some(0) && j["parts"] == j["parts_in_bank"]).count(),
               "root_in_bank": s.iter().filter(|j| j["root_in_bank"].as_bool() == Some(true)).count(),
               "with_positives": s.iter().filter(|j| j["positives"].as_u64() > Some(0)).count(),
               "median_bank": median_u(s.iter().filter_map(|j| j["bank"].as_u64()).collect()),
               "median_nodes": median_u(s.iter().filter_map(|j| j["nodes"].as_u64()).collect())})
    };
    let data = json!({"rows_train": tr.len(), "rows_val": va.len(), "positives_train": npos, "negatives_train": nneg, "train_sets": reach(false), "val_sets": reach(true), "secs": t0.elapsed().as_secs_f64()});
    line(json!({"event": "data", "data": data}));
    let hd = HeadDims { d: l.header.dims.d, hidden: cfg.hidden };
    let mut head = init_head(&hd, cfg.seed);
    let mut opt = Adam::new(AdamConfig { lr: cfg.lr, ..AdamConfig::default() }, ParamGroups::new(&head), &head);
    let eval = |head: &VarMap| -> (f64, Option<f64>) {
        let (mut sum, mut n) = (0.0, 0usize);
        let mut sc = Vec::new();
        for ch in va.chunks(1024) {
            sum += loss_of(head, &hd, &set_e, ch, wpos, wneg).untracked().to_vec_f64()[0] * ch.len() as f64;
            n += ch.len();
            let mut x = Vec::new();
            for r in ch { feats(&set_e[r.set], &r.ev, &mut x); }
            sc.extend(scores(head, &hd, &x));
        }
        let lab: Vec<bool> = va.iter().map(|r| r.pos).collect();
        (sum / n.max(1) as f64, auc(&sc, &lab))
    };
    let mut best: Option<(f64, usize, usize)> = None;
    let mut best_vars: Option<VarMap> = None;
    let mut step = 0usize;
    let mut stop = "steps";
    while step < cfg.steps {
        if t0.elapsed().as_secs_f64() > cfg.minutes * 60.0 { stop = "minutes"; break; }
        if out.join("STOP").exists() { stop = "stop_file"; let _ = std::fs::remove_file(out.join("STOP")); break; }
        let b: Vec<&Row> = (0..cfg.batch).map(|_| tr[rng.gen_range(0..tr.len())]).collect();
        let lifted = head.lifted();
        let loss = loss_of(&lifted, &hd, &set_e, &b, wpos, wneg);
        let lv = loss.clone().untracked().to_vec_f64()[0];
        let g = loss.sum().backward();
        let warm = ((step + 1) as f64 / 200.0).min(1.0);
        opt.step(&mut head, lifted.grads(&g), warm);
        step += 1;
        if step % cfg.eval_every == 0 {
            let (vl, va_auc) = eval(&head);
            match best {
                Some((b, _, _)) if vl >= b => { if let Some(x) = best.as_mut() { x.2 += 1; } }
                _ => { best = Some((vl, step, 0)); best_vars = Some(head.clone()); }
            }
            line(json!({"event": "eval", "step": step, "train_loss": lv, "val_loss": vl, "val_auc": va_auc, "best": best, "elapsed_s": t0.elapsed().as_secs_f64()}));
            if best.is_some_and(|b| b.2 >= cfg.patience) { stop = "early_stop"; break; }
        }
    }
    let head = best_vars.unwrap_or(head);
    // the validation table: every validation world's first set, its whole bank scored
    let ms = [10usize, 100, 500, 1500, 5000];
    let mut table = Vec::new();
    for (set, sb) in &val_full {
        let sc = score_bank(l, &head, &hd, &shown_sets[*set], &set_e[*set], &sb.bank);
        table.push(rank_reading(&sc, &sb.labels, &ms));
    }
    let summary = rank_summary(&table, &ms);
    line(json!({"event": "validation_table", "summary": summary}));
    let named = ckpt::named(&head);
    let recs = ckpt::write_bin(&out.join("head.bin"), &named)?;
    let h = json!({"format": FORMAT, "dims": hd, "cfg": cfg, "enc_step": l.header.step, "enc_dims": l.header.dims, "steps": step, "stop": stop, "best": best, "data": data,
                   "validation_table": summary, "vars": recs, "secs": t0.elapsed().as_secs_f64(),
                   "disclosures": {"rows": "training worlds only; negatives drawn uniformly from the rest of each bank; pass-6 banks not used", "split": "validation worlds: id hash 0 mod val_mod", "embeddings": "E from the encoder (unit), E′ from its EMA target (unit), as the assembly beam reads them"}});
    std::fs::write(out.join("header.json"), serde_json::to_string_pretty(&h).unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(out.join("sets.json"), serde_json::to_string(&stats).unwrap()).map_err(|e| e.to_string())?;
    Ok(h)
}

/// A trained head: its dims, cap and vars.
pub struct LoadedHead {
    pub dims: HeadDims,
    pub cap: i64,
    pub vars: VarMap,
    pub header: J,
}

pub fn load_head(dir: &Path) -> Result<LoadedHead, String> {
    let h: J = serde_json::from_str(&std::fs::read_to_string(dir.join("header.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if h["format"] != FORMAT { return Err(format!("{}: not a bank head", dir.display())); }
    let dims: HeadDims = serde_json::from_value(h["dims"].clone()).map_err(|e| e.to_string())?;
    let recs: Vec<ckpt::TensorRec> = serde_json::from_value(h["vars"].clone()).map_err(|e| e.to_string())?;
    let vars = ckpt::varmap(ckpt::read_bin(&dir.join("head.bin"), &recs)?);
    let cap = h["cfg"]["cap"].as_i64().ok_or("no cap")?;
    Ok(LoadedHead { dims, cap, vars, header: h })
}

/// Bank statistics on training worlds at several caps (choosing the cap before any held-out read):
/// per cap, the sets read, the median bank size and nodes, the sets with every solution part in
/// the bank, with the root in it, and with a positive; seconds.
pub fn probe(lang: &Lang, lib: &Library, cases: &[Case], caps: &[i64]) -> J {
    let mut out = BTreeMap::new();
    for &cap in caps {
        let t0 = Instant::now();
        let mut s = Vec::new();
        for c in cases {
            let Some((sh, _)) = c.sets.first() else { continue };
            let Some(sb) = set_bank(lang, lib, sh, c.program.as_deref(), cap) else { continue };
            s.push((sb.bank.len(), sb.nodes, sb.parts > 0 && sb.parts == sb.parts_in_bank, sb.root_in_bank, sb.labels.iter().any(|x| *x)));
        }
        let mut b: Vec<usize> = s.iter().map(|x| x.0).collect();
        b.sort();
        out.insert(cap.to_string(), json!({"sets": s.len(), "median_bank": b.get(b.len() / 2), "max_bank": b.last(), "all_parts_in_bank": s.iter().filter(|x| x.2).count(), "root_in_bank": s.iter().filter(|x| x.3).count(), "with_positive": s.iter().filter(|x| x.4).count(), "secs": t0.elapsed().as_secs_f64()}));
    }
    json!(out)
}
