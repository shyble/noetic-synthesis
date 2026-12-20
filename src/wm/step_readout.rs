//! The stepwise proposals' readout on the held-out worlds. Diagnostics only: a
//! world is solved by an arm when one of its candidates, executed by Noetic, gives every shown and
//! every hidden output; the policy's probabilities only order and sample candidates.
//!
//! Each world's first example set (the readout's seed, as `wm_dec_readout`). Arms, each on its own
//! copy of the world (`World::fresh`: no proposer reuses another's executions), the bank's nodes
//! counted as every stepwise arm's first executions:
//! - `pol_ws`, `pol_rl`: the warm-start and post-RL policies, episodes sampled at the policy's
//!   temperature until K distinct candidates; filled results, and `_unf` (matched by the steps
//!   alone, a diagnostic);
//! - `pol_mask`: the policy with executed values masked from its state: only a policy trained with
//!   `mask_values` (`wm_step_readout --mask`; any other policy is refused there);
//! - `search_cost`, `search_unif`: the no-model stepwise search through the same interface, pool,
//!   fill and step budget, in cost order and uniform over the allowed tokens;
//! - `asm_a2`, `asm_a2_fill`, `nm_a2`, `nm_a2_fill`: reading a2 and its no-model beam (§14.42);
//! - at matched executions: every stepwise arm within `asm_a2_fill@K`'s executions
//!   (`X@exec(asm_a2_fill@K)`), and the searches within each policy's (`search_*@exec(pol_*@K)`).
//!
//! Groups: all, tier (T, N, none; never pooled), tier × behaviour (`beh:fresh` primary), kind, and
//! for Tier N the post-RL template check (`rl_match`: the world's template is the canonical template
//! of a program verified during RL). Bins of every hit (`asm_read::hit_bin`) against the training
//! rows (the copy + fill pool: real, composed, expert-iteration, generated) plus the programs
//! verified in RL rollouts, a hit binned "filled" also when its canonical template (`derive::Canon`)
//! is a row's, the nearest template's source labelled (`rl` for a rollout's). Paired
//! comparisons fixed in advance: McNemar's exact test and the 5-world margin.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufRead, BufReader, Write as _};
use std::time::Instant;

use serde_json::{json, Value as J};

use super::asm_read::{hit_bin, BinPool};
use super::comp_readout::{AsmCtx, LeaveTarget};
// reading a2's arms keep their own leave-out (`dec_readout`, constants abstracted); the stepwise
// arms' bank leaves out the world's canonical template, a stricter leave-out
use super::dec_readout::{a2_arms, a2_fill_within, class_id, copy_pool_src, skeleton, template, train_index, world_behaviour, Outcome, TemplateIndex};
use super::derive::Canon;
use super::readout::Loaded;
use super::step_env::{Candidate, EnvCfg, Op, World};
use super::step_policy::{Chooser, Reads};
use super::step_split::{family, Split};
use super::step_train::{first_k, propose, propose_cost, within, LoadedPolicy};
use super::worlds::Case;
use crate::disc::bank::Lang;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;

#[derive(Clone, Debug, serde::Serialize)]
pub struct StepReadCfg {
    pub ks: Vec<usize>,
    pub draw_factor: usize,
    pub group: usize,
    pub copy_pool: usize,
    pub asm_parts: usize,
    pub asm_fill_mult: usize,
    pub seed: u64,
    pub arms: Vec<String>,
    /// The cost-order search's most trees per world.
    pub search_trees: usize,
    /// a2 filled extended: the beam drawn for this many times K candidates.
    pub a2_ext: usize,
    #[serde(skip)]
    pub groups: Option<std::path::PathBuf>,
    #[serde(skip)]
    pub progress: Option<std::path::PathBuf>,
    /// The lookahead arms (`step_look`): (base name, m), read with the warm-start policy; each arm
    /// is named `{base}_m{m}`. Empty: none (the readout as before).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub la: Vec<(String, usize)>,
    /// λ of the lookahead arms (None: the best-scored candidate; see `step_look`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub la_lam: Option<f64>,
    /// The retrieval-solvable flag (`step_flag`), computed before any arm.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flag: bool,
    /// Where the flag and the strata's sizes are written before the arms are read.
    #[serde(skip)]
    pub flag_out: Option<std::path::PathBuf>,
    /// The Tier N sub-tree leakage count of the training worlds (`step_flag::tier_n_leaks`).
    #[serde(skip)]
    pub leak: Option<J>,
    /// The executions-to-solve censoring budget per world, executions after the shared bank, fixed
    /// before any arm runs (SE-6, Q1): every arm of the measure and the cost-order search are read
    /// within the bank's nodes plus this; required with the flag and the cost-order search.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ets_budget: Option<usize>,
    /// The allowed training worlds' programs (the per-world leak flag reads them with the class
    /// pool and the RL-verified programs); required with the flag (None is refused there, policy).
    #[serde(skip)]
    pub train_programs: Option<Vec<String>>,
}

impl Default for StepReadCfg {
    fn default() -> Self {
        StepReadCfg { ks: vec![100], draw_factor: 8, group: 16, copy_pool: 20000, asm_parts: 1500, asm_fill_mult: 4, seed: 20261030, search_trees: 200_000, a2_ext: 10,
                      arms: ["pol_ws", "pol_rl", "pol_mask", "search_cost", "search_unif", "a2"].iter().map(|s| s.to_string()).collect(), groups: None, progress: None,
                      la: Vec::new(), la_lam: None, flag: false, flag_out: None, leak: None, train_programs: None, ets_budget: None }
    }
}

/// The arms the stepwise readout knows (`--arms`; the lookahead arms come by `--la`).
pub const ARMS: [&str; 6] = ["pol_ws", "pol_rl", "pol_mask", "search_cost", "search_unif", "a2"];

/// The readout's configuration from the command line (`wm_step_readout`; see its notes), the
/// per-world rows going to OUT.worlds.jsonl and the flags to OUT.flag.json. `--seed` seeds the
/// proposers' draws and pools (every `crate::rng::derive(cfg.seed, ..)` stream; O8b); absent, the
/// default. `--tau` is refused: reading a2's head adjustment is fixed at 0 (SE-1).
pub fn cfg_from_args(a: &[String], out: &std::path::Path) -> Result<StepReadCfg, String> {
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    if a.iter().any(|x| x == "--tau") { return Err("--tau is refused: reading a2's head adjustment is fixed at 0 (SE-1)".into()); }
    let d0 = StepReadCfg::default();
    let u = |k: &str, v: usize| -> Result<usize, String> { arg(k).map_or(Ok(v), |x| x.parse::<usize>().map_err(|e| format!("{k} {x}: {e}"))) };
    let la = match arg("--la") {
        None => Vec::new(),
        Some(x) => x.split(',').map(|t| {
            let (b, m) = t.split_once(':').ok_or_else(|| format!("--la {t}: base:m"))?;
            Ok((b.to_string(), m.parse().map_err(|e| format!("--la {t}: {e}"))?))
        }).collect::<Result<Vec<_>, String>>()?,
    };
    let cfg = StepReadCfg {
        ks: match arg("--ks") { Some(x) => x.split(',').map(|k| k.parse().map_err(|e| format!("--ks {x}: {e}"))).collect::<Result<_, String>>()?, None => d0.ks },
        draw_factor: u("--draw-factor", d0.draw_factor)?, group: u("--group", d0.group)?, copy_pool: u("--copy-pool", d0.copy_pool)?,
        asm_parts: u("--asm-parts", d0.asm_parts)?, asm_fill_mult: u("--asm-fill-mult", d0.asm_fill_mult)?,
        seed: match arg("--seed") { Some(x) => x.parse().map_err(|e| format!("--seed {x}: {e}"))?, None => d0.seed },
        search_trees: u("--search-trees", d0.search_trees)?, a2_ext: u("--a2-ext", d0.a2_ext)?,
        arms: arg("--arms").map(|x| x.split(',').map(str::to_string).collect()).unwrap_or(d0.arms),
        groups: arg("--groups").map(std::path::PathBuf::from), progress: Some(std::path::PathBuf::from(format!("{}.worlds.jsonl", out.display()))),
        flag: a.iter().any(|x| x == "--flag" || x == "--la"),
        la,
        la_lam: match arg("--la-lam") { Some(x) => Some(x.parse().map_err(|e| format!("--la-lam {x}: {e}"))?), None => None },
        flag_out: Some(std::path::PathBuf::from(format!("{}.flag.json", out.display()))),
        leak: None,
        train_programs: None,
        ets_budget: match arg("--ets-budget") { Some(x) => Some(x.parse().map_err(|e| format!("--ets-budget {x}: {e}"))?), None => None },
    };
    super::comp_readout::check_arms(&cfg.arms, &ARMS)?;
    // reading a2's beam needs the run's group files (its depth norms): refused without them
    if cfg.arms.iter().any(|x| x == "a2") { super::comp_readout::require_groups(cfg.groups.as_deref(), "reading a2's arms (--arms a2)")?; }
    Ok(cfg)
}

/// McNemar's exact test (two-sided) on paired solved flags: (A only, B only, p).
pub fn mcnemar(a: &[bool], b: &[bool]) -> (usize, usize, f64) {
    let ab = a.iter().zip(b).filter(|(x, y)| **x && !**y).count();
    let ba = a.iter().zip(b).filter(|(x, y)| !**x && **y).count();
    let n = ab + ba;
    if n == 0 { return (ab, ba, 1.0); }
    let k = ab.min(ba);
    // P(X ≤ k), X ~ Bin(n, 1/2), in logs
    let lf: Vec<f64> = (0..=n).scan(0.0, |s, i| { if i > 0 { *s += (i as f64).ln(); } Some(*s) }).collect();
    let tail: f64 = (0..=k).map(|i| (lf[n] - lf[i] - lf[n - i] - n as f64 * std::f64::consts::LN_2).exp()).sum();
    (ab, ba, (2.0 * tail).min(1.0))
}

/// A template-clustered paired test: worlds resampled by cluster (their template) with
/// replacement, `n` times from `seed`; the statistic is solved(A) − solved(B). Returns the
/// observed difference, the 95% percentile interval and the two-sided p (twice the smaller share of
/// resampled differences at or beyond 0 on either side, at most 1), and the cluster count.
pub fn cluster_bootstrap(a: &[bool], b: &[bool], clusters: &[String], n: usize, seed: u64) -> (i64, (f64, f64), f64, usize) {
    use rand::Rng;
    let mut by: BTreeMap<&str, (i64, i64)> = BTreeMap::new();
    for ((x, y), c) in a.iter().zip(b).zip(clusters) {
        let e = by.entry(c.as_str()).or_default();
        e.0 += i64::from(*x);
        e.1 += i64::from(*y);
    }
    let d: Vec<i64> = by.values().map(|(x, y)| x - y).collect();
    let obs: i64 = d.iter().sum();
    let k = d.len();
    if k == 0 { return (0, (0.0, 0.0), 1.0, 0); }
    let mut rng = crate::rng::derive(seed, "cluster_bootstrap");
    let mut bs: Vec<i64> = (0..n).map(|_| (0..k).map(|_| d[rng.gen_range(0..k)]).sum()).collect();
    bs.sort();
    let q = |f: f64| bs[((f * (n - 1) as f64).round() as usize).min(n - 1)] as f64;
    let le = bs.iter().filter(|&&x| x <= 0).count() as f64 / n as f64;
    let ge = bs.iter().filter(|&&x| x >= 0).count() as f64 / n as f64;
    (obs, (q(0.025), q(0.975)), (2.0 * le.min(ge)).min(1.0), k)
}

/// The template-clustered bootstrap of a mean over worlds (`n` resamples from `seed`): the mean and
/// its 95% percentile interval.
pub fn cluster_bootstrap_mean(v: &[f64], clusters: &[String], n: usize, seed: u64) -> (f64, (f64, f64)) {
    use rand::Rng;
    let mut by: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for (x, c) in v.iter().zip(clusters) { let e = by.entry(c.as_str()).or_default(); e.0 += x; e.1 += 1; }
    let cl: Vec<(f64, usize)> = by.into_values().collect();
    if cl.is_empty() { return (0.0, (0.0, 0.0)); }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let mut rng = crate::rng::derive(seed, "cluster_bootstrap_mean");
    let mut bs: Vec<f64> = (0..n).map(|_| { let (mut s, mut m) = (0.0, 0usize); for _ in 0..cl.len() { let c = cl[rng.gen_range(0..cl.len())]; s += c.0; m += c.1; } s / m.max(1) as f64 }).collect();
    bs.sort_by(f64::total_cmp);
    let q = |f: f64| bs[((f * (n - 1) as f64).round() as usize).min(n - 1)];
    (mean, (q(0.025), q(0.975)))
}

/// The b0 rule's share: b0 at or above this share of the oracle's gain means no trained head.
pub const B0_RULE: f64 = 0.8;

/// The primary measure's report per group and arm (SE-6, Q1): worlds, templates, the
/// geometric-mean ratio of executions to solve (arm over cost order) on executions after the
/// shared bank (primary) and with the bank (a disclosure), each with its clustered 95% interval
/// (over templates), worlds solved within the common budget and censored at it per arm (and how
/// many of those lists ended short of it), and for the oracle arms the margin for building a
/// trained head (ratio ≤ 0.7, the interval's upper end below 0 in logs, no fewer worlds solved)
/// and b0's share of the oracle's gain, both read after the bank, the with-bank figures beside.
fn ets_report(g: &BTreeMap<String, BTreeMap<String, Vec<EtsRow>>>, la: &[(String, usize)], seed: u64, evidence: &str) -> J {
    let mut out = serde_json::Map::new();
    for (k, arms) in g.iter().filter(|(k, _)| k.starts_with("tier:")) {
        let mut a_j = serde_json::Map::new();
        let mut gains: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for (x, v) in arms {
            let cl: Vec<String> = v.iter().map(|r| r.cluster.clone()).collect();
            let t: BTreeSet<&str> = cl.iter().map(|s| s.as_str()).collect();
            let (m, ci) = cluster_bootstrap_mean(&v.iter().map(|r| r.after_bank).collect::<Vec<_>>(), &cl, 10_000, seed);
            let (mb, cib) = cluster_bootstrap_mean(&v.iter().map(|r| r.with_bank).collect::<Vec<_>>(), &cl, 10_000, seed);
            let (sx, sc) = (v.iter().filter(|r| r.solved_arm).count(), v.iter().filter(|r| r.solved_cost_order).count());
            gains.insert(x.clone(), (-m, -mb));
            let mut j = json!({"worlds": v.len(), "templates": t.len(), "geo_ratio_after_bank": m.exp(), "log_ratio_after_bank_ci95": [ci.0, ci.1],
                               "disclosure_geo_ratio_with_bank": mb.exp(), "disclosure_log_ratio_with_bank_ci95": [cib.0, cib.1],
                               "solved_arm": sx, "solved_cost_order": sc, "censored_arm": v.len() - sx, "censored_cost_order": v.len() - sc,
                               "censored_short_list_arm": v.iter().filter(|r| r.short_arm).count(), "censored_short_list_cost_order": v.iter().filter(|r| r.short_cost_order).count()});
            if x.starts_with("la_oracle") {
                j["margin_for_trained_head"] = json!(m.exp() <= 0.7 && ci.1 < 0.0 && sx >= sc);
                j["disclosure_margin_with_bank"] = json!(mb.exp() <= 0.7 && cib.1 < 0.0 && sx >= sc);
            }
            a_j.insert(x.clone(), j);
        }
        for (b, m) in la.iter().filter(|(b, _)| b == "la_b0") {
            let b0 = la_name(b, *m);
            for (ob, om) in la.iter().filter(|(b, _)| b == "la_oracle") {
                let o = la_name(ob, *om);
                if let (Some(gb), Some(go)) = (gains.get(&b0), gains.get(&o)) {
                    let share = if go.0 > 0.0 { Some(gb.0 / go.0) } else { None };
                    let share_wb = if go.1 > 0.0 { Some(gb.1 / go.1) } else { None };
                    // the b0 rule, evaluated (read after the bank): b0 reaching B0_RULE of the
                    // oracle's gain means no trained head is built; undefined without an oracle gain
                    a_j.insert(format!("{b0}_share_of_{o}_gain"), json!({"after_bank": share, "disclosure_with_bank": share_wb, "no_trained_head_if_at_least": B0_RULE,
                                                                          "no_trained_head": share.map(|x| x >= B0_RULE), "disclosure_no_trained_head_with_bank": share_wb.map(|x| x >= B0_RULE)}));
                }
            }
        }
        out.insert(k.clone(), J::Object(a_j));
    }
    json!({"groups": out, "evidence_reading": evidence, "label": "dev reading: comp3 encoder",
           "definition": "executions to the first solving candidate, every candidate counted, the bank's nodes first; every arm and the cost-order search censored at one budget per world fixed before any arm (the bank's nodes plus ets_budget); per-world log ratio arm/cost order on executions after the shared bank (primary; the bank's nodes are identical for every arm here, bank_cost) and with the bank (disclosure), bootstrap over templates (10,000); the margin (0.7) and the b0 rule (0.8) read after the bank"})
}

/// RL-verified programs (`rl_verified.jsonl` lines).
pub fn read_verified(path: &std::path::Path) -> Result<Vec<J>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(BufReader::new(f).lines().map_while(Result::ok).filter_map(|l| serde_json::from_str(&l).ok()).collect())
}

/// A stepwise arm's outcome from its candidates in order, `pre` executions first (the bank).
fn outcome(c: &[&Candidate], ex: usize, pre: usize, unfilled: bool, secs: f64) -> Outcome {
    let mut o = Outcome { candidates: c.len(), secs, executions: ex + pre, ..Default::default() };
    let mut cum = pre;
    let mut seen_consistent = false;
    for (i, x) in c.iter().enumerate() {
        cum += x.execs;
        let (shown, hidden) = if unfilled { (x.matched, x.matched && x.hidden) } else { (x.shown, x.shown && x.hidden) };
        if shown {
            o.consistent += 1;
            if !hidden { o.overfit += 1; }
            if !seen_consistent { seen_consistent = true; o.first_consistent_solves = hidden; }
        }
        if hidden && !o.solved {
            o.solved = true;
            o.steps_app2 = Some(x.app2);
            o.hit = x.program.as_ref().and_then(|p| prefix::to_prefix(p).ok());
            o.hit_rank = Some(i + 1);
            o.executions_to_hit = Some(cum);
        }
    }
    o
}

/// Reading a2's template leave-out target for a world's program: its canonical template
/// (`comp_readout::canon_text`, as the assembly context stores its parts' templates and compares
/// them by equality), so that a template whose canonical form reorders commutative arguments is
/// left out too.
pub fn a2_leave_target(cn: &Canon, program: Option<&str>) -> Option<LeaveTarget> {
    program.map(|p| LeaveTarget::of(cn, p))
}

/// A world's cluster (its canonical template): the split's template of a held-out world, the
/// canonical template of a validation world's program; refused otherwise (no fallback key).
pub fn world_cluster(split: &Split, cn: &Canon, c: &Case) -> Result<String, String> {
    if let Some(t) = split.json["heldout"][&c.id]["template"].as_str() { return Ok(t.to_string()); }
    if split.validation.contains(&c.id) {
        return c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p)).ok_or_else(|| format!("validation world {} has no canonical template", c.id));
    }
    Err(format!("world {} has no template in the split", c.id))
}

/// The arms of a row as written: each hit's text replaced by its `text_id`
/// (`hit_sha256`), the rest as the outcome serialises.
pub fn arms_ids(arms: &BTreeMap<String, Outcome>) -> J {
    let mut j = json!(arms);
    if let Some(m) = j.as_object_mut() {
        for o in m.values_mut() {
            if let Some(h) = o.as_object_mut().and_then(|x| x.remove("hit")) {
                o["hit_sha256"] = h.as_str().map_or(J::Null, |t| json!(super::step_flag::text_id(t)));
            }
        }
    }
    j
}

pub use super::step_flag::flag_pool;

/// The bank's cost shared by every stepwise arm of a world (its nodes, charged first): the one
/// source of the bank charge (Q1).
pub fn bank_cost(w: &World) -> usize { w.bank_nodes.max(0) as usize }

/// An arm's charge check (policy, SE-10): its candidates' executions sum to its world's count.
pub fn check_charge(arm: &str, cands: &[Candidate], w: &World) -> Result<(), String> {
    let (sum, spent) = (cands.iter().map(|x| x.execs).sum::<usize>(), w.spent().total());
    if sum != spent { return Err(format!("{arm}: the candidates' executions sum to {sum}, the world counted {spent}")); }
    Ok(())
}

/// Two arms' solved flags paired by world id (SE-11): the worlds both read, in id order, with
/// their clusters; a world without a cluster is refused (policy: no empty cluster key).
#[allow(clippy::type_complexity)]
pub fn paired(a: &BTreeMap<String, bool>, b: &BTreeMap<String, bool>, clusters: &BTreeMap<String, String>) -> Result<(Vec<bool>, Vec<bool>, Vec<String>), String> {
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    for (w, x) in a {
        let Some(y) = b.get(w) else { continue };
        out.0.push(*x);
        out.1.push(*y);
        out.2.push(clusters.get(w).cloned().ok_or_else(|| format!("world {w} has no cluster"))?);
    }
    Ok(out)
}

/// One world's executions-to-solve reading of one arm against the cost-order search (SE-6, Q1).
#[derive(Clone, Debug)]
struct EtsRow {
    /// Log ratio arm / cost order on executions after the shared bank (the primary reading).
    after_bank: f64,
    /// The same with the bank's nodes counted (a disclosure).
    with_bank: f64,
    solved_arm: bool,
    solved_cost_order: bool,
    /// The arm's (cost order's) list ended before the budget without a hit.
    short_arm: bool,
    short_cost_order: bool,
    cluster: String,
}

/// A lookahead arm's name.
pub fn la_name(base: &str, m: usize) -> String { format!("{base}_m{m}") }

/// Per-arm sums of a group for the lookahead section: worlds solved, executions, encoder forward
/// passes, wall-clock, and the hits' credit on application steps apart from picks.
#[derive(Default, serde::Serialize)]
struct ArmSum {
    worlds: usize,
    solved: usize,
    executions: usize,
    forwards: usize,
    secs: f64,
    /// Hits whose episode took a substituted application; hits built by PICKs alone; the hits'
    /// applications, PICKs and substituted applications.
    hits_with_substituted_app: usize,
    hits_pick_only: usize,
    hit_apps: usize,
    hit_picks: usize,
    hit_substituted: usize,
    decisions: usize,
    changed: usize,
    /// Worlds solved (shown and hidden pairs) by a hit that also equals the rule on the whole domain.
    solved_domain: usize,
}

/// `outcome` with the executions to the hit counted over every candidate of the list before it
/// (duplicates and episodes without an output included), the bank's `pre` first.
fn outcome_all(c: &[&Candidate], ex: usize, pre: usize, unfilled: bool, secs: f64, all: &[Candidate]) -> Outcome {
    let mut o = outcome(c, ex, pre, unfilled, secs);
    if o.solved { o.executions_to_hit = hit_execs(all, pre, unfilled); }
    o
}

/// The executions until the first solving candidate of a list (every candidate counted), `pre`
/// first; None when none solves.
pub fn hit_execs(all: &[Candidate], pre: usize, unfilled: bool) -> Option<usize> {
    let mut cum = pre;
    for x in all {
        cum += x.execs;
        if if unfilled { x.solved_unfilled() } else { x.solved() } { return Some(cum); }
    }
    None
}

#[derive(Default)]
struct Agg {
    worlds: usize,
    solved: BTreeMap<String, usize>,
    executions: BTreeMap<String, usize>,
    overfit_only: BTreeMap<String, usize>,
    bins: BTreeMap<String, BTreeMap<String, usize>>,
    /// Each arm's solved flag per world id.
    flags: BTreeMap<String, BTreeMap<String, bool>>,
    /// Each world's template (the cluster of the template-clustered test).
    clusters: BTreeMap<String, String>,
}

/// The readout (see the module notes). `policies`: (arm name, policy, read with values masked).
#[allow(clippy::too_many_arguments)]
pub fn readout(l: &Loaded, lang: &Lang, lib: &Library, ops: &[Op], env: EnvCfg, cases: &[Case], split: &Split, policies: &[(String, &LoadedPolicy, bool)], verified: &[J], cfg: &StepReadCfg) -> Result<J, String> {
    let t_all = Instant::now();
    let has = |a: &str| cfg.arms.iter().any(|x| x == a);
    super::comp_readout::check_arms(&cfg.arms, &ARMS)?;
    if cfg.flag && has("search_cost") && cfg.ets_budget.is_none() {
        return Err("--ets-budget: the executions-to-solve censoring budget (executions after the bank) must be fixed before the run".into());
    }
    let ix = train_index(l);
    let cn = Canon::new(lib);
    // the training rows and the RL-verified programs, per input type, with sources
    let mut bin_pools: BTreeMap<String, BinPool> = BTreeMap::new();
    let mut tix: BTreeMap<String, TemplateIndex> = BTreeMap::new();
    let mut comp_skel: HashSet<String> = HashSet::new();
    let mut rl_skel: HashSet<String> = HashSet::new();
    let mut whole_lits: BTreeMap<String, Vec<Lit>> = BTreeMap::new();
    let mut canon_rows: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    let rl_progs: Vec<(Lit, Option<String>)> = verified.iter().filter_map(|v| Some((prefix::parse(v["program"].as_str()?).ok()?, v["class"].as_str().map(str::to_string)))).collect();
    let asm: Option<AsmCtx> = has("a2").then(|| super::comp_readout::asm_ctx(l, lib, cfg.groups.as_deref(), cfg.asm_parts));
    if let (Some(a), Some(g)) = (&asm, cfg.groups.as_deref()) { super::comp_readout::check_norms(l, g, &a.norms)?; }
    for ty in ["int", "str"] {
        let (mut lits, _, _, ids, mut srcs) = copy_pool_src(l, ty, cfg.copy_pool, cfg.seed);
        comp_skel.extend(lits.iter().zip(&srcs).filter(|(_, s)| *s == "composed").map(|(x, _)| skeleton(x)));
        whole_lits.insert(ty.to_string(), lits.clone());
        let mut classes: HashSet<String> = ids.into_iter().collect();
        let mut templates: HashSet<String> = lits.iter().filter_map(|x| prefix::to_prefix(&template(x)).ok()).collect();
        let mut part_texts = HashSet::new();
        if let Some(a) = &asm {
            part_texts.extend(a.parts[ty].iter().map(|x| x.text.clone()));
            templates.extend(a.templates[ty].iter().cloned());
        }
        for (p, c) in &rl_progs {
            lits.push(p.clone());
            srcs.push("rl".into());
            if let Some(c) = c { classes.insert(c.clone()); }
            if let Ok(t) = prefix::to_prefix(&template(p)) { templates.insert(t); }
            rl_skel.insert(skeleton(p));
        }
        canon_rows.insert(ty.to_string(), lits.iter().filter_map(|x| cn.text(x)).collect::<HashSet<String>>());
        tix.insert(ty.to_string(), TemplateIndex::with_sources(&lits, &srcs));
        bin_pools.insert(ty.to_string(), BinPool { classes, templates, part_texts });
    }
    // the Tier N post-RL template check
    let rl_canon: BTreeSet<String> = rl_progs.iter().filter_map(|(p, _)| cn.text(p)).collect();
    let tier_n_hit: BTreeSet<String> = rl_canon.intersection(&split.tier_n).cloned().collect();
    // the worlds (their banks) once, then the per-world flags before any arm (`step_flag`)
    let bases: Vec<Option<World>> = cases.iter().map(|c| {
        let (sh, hi) = &c.sets[0];
        // the world's own program's canonical template: its bank values are left out
        let own = c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p));
        World::new(lang, lib, ops, env, sh, hi, own.as_deref().map(|t| (&cn, t)))
    }).collect();
    let mut wflags: BTreeMap<String, super::step_flag::WorldFlags> = BTreeMap::new();
    let mut doms: BTreeMap<String, (Vec<crate::disc::value::Value>, Vec<super::value::Val>)> = BTreeMap::new();
    let mut flag_j = J::Null;
    if cfg.flag {
        // the flag's pool, unsampled (SE-3): every training class of each input type and the
        // RL-verified programs, with their classes; its size by source is recorded
        let (flag_pool, pool_sizes) = flag_pool(|ty, n| { let (a, _, _, ids, srcs) = copy_pool_src(l, ty, n, cfg.seed); (a, ids, srcs) }, &rl_progs);
        // the per-world leak flag's set: the held-out canonical templates that a training program
        // (allowed training worlds, the unsampled class pool, the RL-verified programs) holds as a
        // sub-tree
        let targets = super::step_flag::leak_targets(&cn, cases);
        let train_programs = cfg.train_programs.as_ref().ok_or("the flag needs the allowed training worlds' programs (the per-world leak flag's source)")?;
        let train_lits: Vec<Lit> = train_programs.iter().map(|p| prefix::parse(p).map_err(|e| format!("a training program does not parse: {e}"))).collect::<Result<_, String>>()?;
        let leaked = super::step_flag::held_subtrees(&cn, train_lits.iter().chain(flag_pool.values().flat_map(|v| v.0.iter())), &targets);
        let (h, fcfg) = super::step_flag::rule_hash(&json!({"seed": cfg.seed, "rl_verified_programs": rl_progs.len(), "asm_parts": cfg.asm_parts, "env": env, "pool_sizes": pool_sizes, "training_world_programs": train_lits.len()}))?;
        let mut strata: BTreeMap<String, usize> = BTreeMap::new();
        let mut ev_templates: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        // the training parts' texts per input type (as the "retrieved" bin reads them), built
        // for the flag whether or not a2 runs
        let part_texts: BTreeMap<String, HashSet<String>> = ["int", "str"].iter().map(|ty| (ty.to_string(), match &asm {
            Some(a) => a.parts[*ty].iter().map(|x| x.text.clone()).collect(),
            None => super::comp_readout::parts(l, ty, cfg.asm_parts, 80, lib).into_iter().map(|x| x.text).collect(),
        })).collect();
        for (c, b) in cases.iter().zip(&bases) {
            let Some(w) = b else { continue };
            let d = super::step_flag::domain(lib, c);
            let (fp, fc) = &flag_pool[w.ty_in.name()];
            let f = super::step_flag::world_flags(lib, &cn, fc, &part_texts[w.ty_in.name()], fp, &leaked, w, c, d.as_ref());
            let tier = split.tier(&c.id).to_string();
            let beh = world_behaviour(l, lib, c, w.ty_in, w.ty_out);
            let yn = |x: bool| if x { "yes" } else { "no" };
            let mut ks = vec![format!("tier:{tier}|beh:{beh}|retr:{}", yn(f.retrievable)), format!("tier:{tier}|beh:{beh}|enum:{}", yn(f.enumerable)),
                              format!("tier:{tier}|beh:{beh}|reach:{}", yn(f.reachable)), format!("tier:{tier}|beh:{beh}|leak:{}", yn(f.leaked)), format!("tier:{tier}|beh:{beh}|ev:{}", yn(f.evidence()))];
            if let Some(r) = f.retrievable_dom { ks.push(format!("tier:{tier}|beh:{beh}|retr_dom:{}", yn(r))); }
            for k in ks { *strata.entry(k).or_default() += 1; }
            if f.evidence() { ev_templates.entry(format!("tier:{tier}|beh:{beh}")).or_default().insert(world_cluster(split, &cn, c)?); }
            if let Some(d) = d { doms.insert(c.id.clone(), d); }
            wflags.insert(c.id.clone(), f);
        }
        let ev = "tier:N|beh:fresh|ev:yes";
        let (nw, nt) = (strata.get(ev).copied().unwrap_or(0), ev_templates.get("tier:N|beh:fresh").map_or(0, |s| s.len()));
        let read = nw >= super::step_flag::FLOOR_WORLDS && nt >= super::step_flag::FLOOR_TEMPLATES;
        let verdict = if read { "read".to_string() } else { format!("not read (underpowered: {nw} worlds, {nt} templates)") };
        let mde = super::step_flag::mde_discordant();
        eprintln!("flags {h}: evidence stratum {ev}: {nw} worlds, {nt} templates ({verdict}); solved@K MDE {mde} one-directional discordant worlds; strata {strata:?}");
        flag_j = json!({"rule_sha256": h, "rule": fcfg, "strata": strata, "evidence_stratum": ev, "evidence_worlds": nw, "evidence_templates": nt, "evidence_reading": verdict,
                        "evidence_templates_by_group": ev_templates.iter().map(|(k, v)| (k.clone(), v.len())).collect::<BTreeMap<_, _>>(),
                        "mde": {"solved_at_k_discordant_worlds": mde, "executions_to_solve": "the clustered interval's half-width, reported with the primary measure"},
                        "tier_n_subtree_leakage": cfg.leak.clone().unwrap_or(J::Null),
                        "pool_sizes": pool_sizes, "leaked_worlds": wflags.values().filter(|f| f.leaked).count(),
                        "worlds": wflags.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<String, J>>()});
        if let Some(p) = &cfg.flag_out { std::fs::write(p, serde_json::to_string_pretty(&flag_j).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", p.display()))?; }
    }
    let host = (!cfg.la.is_empty()).then(|| super::comp_readout::Host::of(&l.vars));
    let mut la_groups: BTreeMap<String, BTreeMap<String, ArmSum>> = BTreeMap::new();
    let mut retrieved_cost2_unflagged = 0usize;
    #[allow(clippy::type_complexity)]
    let mut ets_groups: BTreeMap<String, BTreeMap<String, Vec<EtsRow>>> = BTreeMap::new();
    let nm_heads: Vec<(String, usize)> = asm.as_ref().map(|a| { let mut h = a.heads.clone(); h.sort(); h.into_iter().map(|(i, n)| (l.table.vocab.name(i).to_string(), n)).collect() }).unwrap_or_default();
    let ks: Vec<(usize, usize)> = cfg.ks.iter().map(|&k| (k, 0)).collect();
    let kmax = cfg.ks.iter().copied().max().unwrap_or(100);
    let mut groups: BTreeMap<String, Agg> = BTreeMap::new();
    let mut rows = Vec::new();
    let mut skipped: BTreeMap<&str, usize> = BTreeMap::new();
    let mut pd_ref = None;
    for (wi, c) in cases.iter().enumerate() {
        let (sh, hi) = &c.sets[0];
        let Some(base) = &bases[wi] else { *skipped.entry("types").or_default() += 1; continue };
        let tier = split.tier(&c.id).to_string();
        let beh = world_behaviour(l, lib, c, base.ty_in, base.ty_out);
        let wt = world_cluster(split, &cn, c)?;
        let rl_match = tier_n_hit.contains(&wt);
        let mut keys = vec!["all".to_string(), format!("tier:{tier}"), format!("tier:{tier}|beh:{beh}"), format!("kind:{}", c.kind), format!("tier:{tier}|kind:{}", c.kind)];
        if tier == "N" { keys.push(format!("tier:N|beh:{beh}|rl_match:{}", if rl_match { "yes" } else { "no" })); }
        let wf = wflags.get(&c.id);
        let retr = wf.map(|f| f.retrievable);
        if let Some(f) = wf {
            let yn = |x: bool| if x { "yes" } else { "no" };
            keys.push(format!("tier:{tier}|retr:{}", yn(f.retrievable)));
            keys.push(format!("tier:{tier}|beh:{beh}|retr:{}", yn(f.retrievable)));
            keys.push(format!("tier:{tier}|beh:{beh}|enum:{}", yn(f.enumerable)));
            keys.push(format!("tier:{tier}|beh:{beh}|reach:{}", yn(f.reachable)));
            keys.push(format!("tier:{tier}|beh:{beh}|leak:{}", yn(f.leaked)));
            keys.push(format!("tier:{tier}|beh:{beh}|ev:{}", yn(f.evidence())));
            keys.push(format!("tier:{tier}|ev:{}", yn(f.evidence())));
            if let Some(r) = f.retrievable_dom { keys.push(format!("tier:{tier}|beh:{beh}|retr_dom:{}", yn(r))); }
        }
        let mut arms: BTreeMap<String, Outcome> = BTreeMap::new();
        let mut search_j = serde_json::Map::new();
        let mut a2_ext_j = serde_json::Map::new();
        let pre = bank_cost(base);
        let ets_b = cfg.ets_budget.unwrap_or(0);
        // reading a2's leave-out target, once per world: every a2 call site below reads this one
        // (O1; its hash is written into the row)
        let a2_target = a2_leave_target(&cn, c.program.as_deref());
        // reading a2 first: its executions set the matched budgets
        if let Some(ctx) = &asm {
            arms.extend(a2_arms(l, ctx, lib, sh, hi, &ix, base.ty_in, base.ty_out, &ks, &env.fill, &nm_heads, a2_target.as_ref(), cfg.asm_fill_mult));
        }
        let a2_budget = |k: usize, arms: &BTreeMap<String, Outcome>| arms.get(&format!("asm_a2_fill@{k}")).map(|o| o.executions);
        // worlds where a2 filled's executions are at or below the bank's nodes (a stepwise arm
        // cut to them gets no step)
        let a2_at_or_below_bank: Vec<usize> = ks.iter().filter_map(|&(k, _)| a2_budget(k, &arms).filter(|&b| b <= pre).map(|_| k)).collect();
        let need = ks.iter().filter_map(|&(k, _)| a2_budget(k, &arms)).max().unwrap_or(0);
        let mut lists: BTreeMap<String, (Vec<Candidate>, f64, usize)> = BTreeMap::new();
        // the lookahead arms first (on the warm-start policy, its random stream): the warm-start
        // policy's own list is then drawn at least to their executions, for the matched readings
        let mut la_j = serde_json::Map::new();
        let mut la_spent = 0usize;
        if let Some((_, p, masked)) = policies.iter().find(|x| x.0 == "pol_ws") {
            for (base_n, m) in &cfg.la {
                let name = la_name(base_n, *m);
                let lc = super::step_look::LookCfg::of(base_n, *m, cfg.la_lam).ok_or_else(|| format!("lookahead arm {base_n}"))?;
                let w = base.fresh();
                let t0 = Instant::now();
                let r = Reads::new(l, &w, &p.dims, *masked);
                let lk = super::step_look::Look::new(l, &r, &w, lc, host.as_ref());
                let mut rng = crate::rng::derive(cfg.seed, &format!("pol_ws:{}", c.id));
                let cands = propose(&w, Some(&r), &p.dims, Chooser::Look(&p.vars, &lk), kmax, kmax * cfg.draw_factor * 4, cfg.group, p.cfg.temp, &mut rng, need.max(ets_b));
                check_charge(&name, &cands, &w)?;
                let spent: usize = cands.iter().map(|x| x.execs).sum();
                la_spent = la_spent.max(spent);
                let fw = *r.forwards.borrow() + *lk.forwards.borrow();
                let lo = lk.look_only.borrow().len();
                la_j.insert(name.clone(), json!({"decisions": *lk.decisions.borrow(), "changed": *lk.changed.borrow(), "scored": *lk.scored.borrow(), "forwards_policy": *r.forwards.borrow(), "forwards_look": *lk.forwards.borrow(), "counts": w.spent(),
                                                 "chosen_steps_only": {"list_executions": spent + pre, "lookahead_only_executions": lo, "executions_less_lookahead_only": spent + pre - lo.min(spent),
                                                                       "label": "diagnostic: not an achievable arm (a lower bound on the oracle's executions counting its chosen steps only); never in the margin or the 80% rule"}}));
                lists.insert(name, (cands, t0.elapsed().as_secs_f64(), fw));
            }
        }
        for (name, p, masked) in policies {
            if !has(name) { continue; }
            let w = base.fresh();
            let t0 = Instant::now();
            let r = Reads::new(l, &w, &p.dims, *masked);
            let mut rng = crate::rng::derive(cfg.seed, &format!("{name}:{}", c.id));
            let min_ex = if name == "pol_ws" { need.max(la_spent).max(ets_b) } else { need.max(ets_b) };
            let cands = propose(&w, Some(&r), &p.dims, Chooser::Policy(&p.vars), kmax, kmax * cfg.draw_factor * 4, cfg.group, p.cfg.temp, &mut rng, min_ex);
            check_charge(name, &cands, &w)?;
            let fw = *r.forwards.borrow();
            lists.insert(name.clone(), (cands, t0.elapsed().as_secs_f64(), fw));
            pd_ref = Some(p.dims);
        }
        let pol_total = lists.values().map(|(c, _, _)| c.iter().map(|x| x.execs).sum::<usize>()).max().unwrap_or(0) + pre;
        if has("search_cost") {
            let w = base.fresh();
            let t0 = Instant::now();
            let budget = pol_total.max(need).saturating_sub(pre).max(ets_b);
            let cands = propose_cost(&w, kmax, cfg.search_trees, budget);
            check_charge("search_cost", &cands, &w)?;
            let spent: usize = cands.iter().map(|x| x.execs).sum();
            search_j.insert("search_cost".into(), json!({"trees": cands.len(), "budget": budget, "spent": spent, "budget_reached": spent >= budget}));
            lists.insert("search_cost".into(), (cands, t0.elapsed().as_secs_f64(), 0));
        }
        if has("search_unif") {
            if let Some(pd) = pd_ref {
                let w = base.fresh();
                let t0 = Instant::now();
                let budget = pol_total.max(need).saturating_sub(pre).max(ets_b);
                let mut rng = crate::rng::derive(cfg.seed, &format!("unif:{}", c.id));
                let cands = propose(&w, None, &pd, Chooser::Uniform, kmax, kmax * cfg.draw_factor * 40, cfg.group, 1.0, &mut rng, budget);
                check_charge("search_unif", &cands, &w)?;
                let spent: usize = cands.iter().map(|x| x.execs).sum();
                search_j.insert("search_unif".into(), json!({"episodes": cands.len(), "budget": budget, "spent": spent, "budget_reached": spent >= budget}));
                lists.insert("search_unif".into(), (cands, t0.elapsed().as_secs_f64(), 0));
            }
        }
        // the enumerator's own candidates: the bank values left out as equal to the shown outputs,
        // checked on the hidden pairs in the bank's order (`enum_bank`; the bank's nodes first)
        if cfg.flag {
            let w = base.fresh();
            let t0 = Instant::now();
            let mut cands = Vec::new();
            for b in &w.enumerated {
                let Ok(p) = prefix::parse(&b.text) else { continue };
                let before = w.spent().total();
                let h = w.verify_hidden(&p);
                cands.push(Candidate { key: Some(b.text.clone()), program: Some(p), matched: true, shown: true, hidden: h, execs: w.spent().total() - before, ..Default::default() });
            }
            check_charge("enum_bank", &cands, &w)?;
            lists.insert("enum_bank".into(), (cands, t0.elapsed().as_secs_f64(), 0));
        }
        for (name, (cands, secs, fw)) in &lists {
            for &(k, _) in &ks {
                let (fk, ex) = first_k(cands, k);
                let mut o = outcome_all(&fk, ex, pre, false, *secs, cands);
                o.draws = *fw;
                arms.insert(format!("{name}@{k}"), o);
                arms.insert(format!("{name}_unf@{k}"), outcome_all(&fk, ex, pre, true, *secs, cands));
                if let Some(b) = a2_budget(k, &arms) {
                    // a diagnostic: the steps alone within a2 filled's executions (the bank's nodes
                    // reported apart, not charged)
                    let (wk, ex) = within(cands, b);
                    let mut o = outcome_all(&wk, ex, 0, false, 0.0, cands);
                    o.executions = ex;
                    arms.insert(format!("{name}_steps@exec(asm_a2_fill@{k})"), o);
                }
            }
        }
        // the bar's comparison arm: a2 filled drawn for more candidates within each policy's total
        // executions at K (bank nodes included on the policy side)
        if let Some(ctx) = &asm {
            for &(k, _) in &ks {
                for pol in lists.keys().filter(|n| n.starts_with("pol_")).cloned().collect::<Vec<_>>() {
                    let Some(b) = arms.get(&format!("{pol}@{k}")).map(|o| o.executions) else { continue };
                    let (o, bound) = a2_fill_within(l, ctx, lib, sh, hi, &ix, base.ty_in, b, k, cfg.a2_ext, &env.fill, a2_target.as_ref());
                    a2_ext_j.insert(format!("{pol}@{k}"), json!({"budget": b, "executions": o.executions, "budget_bound": bound}));
                    arms.insert(format!("asm_a2_fill@exec({pol}@{k})"), o);
                }
            }
        }
        // the lookahead arms at matched executions: a2 filled extended, the cost-order search and
        // the warm-start policy alone, each within the arm's executions at K
        for &(k, _) in &ks {
            for (base_n, m) in &cfg.la {
                let x = la_name(base_n, *m);
                let Some(b) = arms.get(&format!("{x}@{k}")).map(|o| o.executions) else { continue };
                if let Some(ctx) = &asm {
                    let (o, bound) = a2_fill_within(l, ctx, lib, sh, hi, &ix, base.ty_in, b, k, cfg.a2_ext, &env.fill, a2_target.as_ref());
                    a2_ext_j.insert(format!("{x}@{k}"), json!({"budget": b, "executions": o.executions, "budget_bound": bound}));
                    arms.insert(format!("asm_a2_fill@exec({x}@{k})"), o);
                }
                for s in ["search_cost", "pol_ws"] {
                    if let Some((cands, _, _)) = lists.get(s) {
                        let (wk, ex) = within(cands, b.saturating_sub(pre));
                        let spent: usize = cands.iter().map(|y| y.execs).sum();
                        let mut o = outcome_all(&wk, ex, pre, false, 0.0, cands);
                        // a list that ends before the budget is read whole (named in the row)
                        if spent + pre < b { la_j.entry(format!("short:{s}@exec({x}@{k})")).or_insert(json!({"budget": b, "list_executions": spent + pre})); }
                        o.draws = 0;
                        arms.insert(format!("{s}@exec({x}@{k})"), o);
                    }
                }
            }
        }
        for &(k, _) in &ks {
            for pol in lists.keys().filter(|n| n.starts_with("pol_")).cloned().collect::<Vec<_>>() {
                let Some(b) = arms.get(&format!("{pol}@{k}")).map(|o| o.executions) else { continue };
                for s in ["search_cost", "search_unif"] {
                    if let Some((cands, _, _)) = lists.get(s) {
                        let (wk, ex) = within(cands, b.saturating_sub(pre));
                        arms.insert(format!("{s}@exec({pol}@{k})"), outcome_all(&wk, ex, pre, false, 0.0, cands));
                    }
                }
            }
        }
        // the primary measure (plan 2026-10-31, second review round; SE-6, Q1): executions to
        // solve, every candidate's executions counted, against the cost-order search, every arm
        // censored at one budget per world fixed before any arm runs (the bank's nodes plus
        // `ets_budget`); the primary ratio on executions after the shared bank, the with-bank
        // ratio beside it
        let mut ets_j = serde_json::Map::new();
        if cfg.flag {
            if let Some((cc, _, _)) = lists.get("search_cost") {
                let b = pre + ets_b;
                let list_ex = |l: &[Candidate]| pre + l.iter().map(|y| y.execs).sum::<usize>();
                let ec = hit_execs(cc, pre, false).filter(|&e| e <= b);
                let tc = ec.unwrap_or(b);
                let xs: Vec<String> = cfg.la.iter().map(|(b, m)| la_name(b, *m)).chain(["pol_ws".to_string()]).collect();
                for x in xs {
                    let Some((xc, _, _)) = lists.get(&x) else { continue };
                    let ex = hit_execs(xc, pre, false).filter(|&e| e <= b);
                    let tx = ex.unwrap_or(b);
                    let lr = |a: usize, c: usize| ((a.max(1)) as f64 / (c.max(1)) as f64).ln();
                    ets_j.insert(x.clone(), json!({"budget": b, "budget_after_bank": ets_b, "bank": pre, "arm": tx, "cost_order": tc, "solved_arm": ex.is_some(), "solved_cost_order": ec.is_some(),
                                                   "censored_arm": ex.is_none(), "censored_cost_order": ec.is_none(),
                                                   "short_arm": ex.is_none() && list_ex(xc) < b, "short_cost_order": ec.is_none() && list_ex(cc) < b,
                                                   "log_ratio_after_bank": lr(tx - pre, tc - pre), "log_ratio_with_bank": lr(tx, tc)}));
                }
            }
        }
        // the lookahead arms' credit on application steps (the first solving candidate at K)
        for (base_n, m) in &cfg.la {
            let x = la_name(base_n, *m);
            let Some((cands, _, _)) = lists.get(&x) else { continue };
            for &(k, _) in &ks {
                let (fk, _) = first_k(cands, k);
                if let Some(h) = fk.iter().find(|y| y.solved()) {
                    la_j.insert(format!("{x}@{k}:hit"), json!({"apps": h.apps, "picks": h.picks, "substituted": h.substituted}));
                }
            }
        }
        // bins of every hit
        let ty = base.ty_in.name();
        let mut whole: Option<bool> = None;
        // with the flag, the whole-pool check per world, apart from any arm (the bins read the same
        // value as before)
        if let Some(f) = wf { whole = Some(f.by_pool); }
        let mut dom_hits = serde_json::Map::new();
        for o in arms.values_mut() {
            let Some(h) = o.hit.clone() else { continue };
            let Ok(hl) = prefix::parse(&h) else { continue };
            let wl = *whole.get_or_insert_with(|| whole_lits[ty].iter().any(|p| { let v = super::dec_fill::run_lit(lib, p, &base.xs); base.shown_match(&v) && base.verify_hidden(p) }));
            let cid = class_id(lib, &hl, &[base.ty_in], base.ty_out);
            // canonical first: a hit whose canonical template is a training row's or a rollout's is
            // "filled" (after the class and part checks of `hit_bin`'s "retrieved")
            let mut bin = hit_bin(&bin_pools[ty], &cn, &hl, cid.as_deref(), wl);
            if bin != "retrieved" && cn.text(&hl).is_some_and(|t| canon_rows[ty].contains(&t)) { bin = "filled"; }
            // a stepwise hit with no application over two or more built values is bank-picked
            if bin == "assembled" && o.steps_app2 == Some(false) { bin = "bank_picked"; }
            if bin == "retrieved" && retr == Some(false) && super::asm_read::nodes(&hl) <= super::step_flag::COST_MAX { retrieved_cost2_unflagged += 1; }
            o.asm_bin = Some(bin.to_string());
            if let Some(d) = doms.get(&c.id) { dom_hits.insert(super::step_flag::text_id(&h), json!(super::step_flag::equals_on_domain(lib, &hl, d))); }
            if bin == "assembled" {
                let s = skeleton(&hl);
                o.skeleton = Some(if comp_skel.contains(&s) { "seen" } else if rl_skel.contains(&s) { "seen_rl" } else { "new" }.into());
            }
            let (d, src) = tix.get_mut(ty).unwrap().nearest_src(&hl);
            o.pool_edit = Some(d);
            o.pool_src = Some(src);
        }
        if let Some(wh) = whole { keys.push(format!("tier:{tier}|beh:{beh}|whole:{}", if wh { "yes" } else { "no" })); }
        if cfg.flag || !cfg.la.is_empty() {
            for k in &keys {
                let g = la_groups.entry(k.clone()).or_default();
                for (name, o) in &arms {
                    let s = g.entry(name.clone()).or_default();
                    s.worlds += 1;
                    s.solved += usize::from(o.solved);
                    s.executions += o.executions;
                    s.forwards += o.draws;
                    s.secs += o.secs;
                    s.solved_domain += usize::from(o.solved && o.hit.as_ref().and_then(|h| dom_hits.get(&super::step_flag::text_id(h))).and_then(J::as_bool) == Some(true));
                    if let Some(h) = name.split_once('@').and_then(|(x, kk)| la_j.get(&format!("{x}@{kk}:hit"))) {
                        if o.solved && !name.contains("_unf") && !name.contains("_steps") {
                            let n = |f: &str| h[f].as_u64().unwrap_or(0) as usize;
                            s.hits_with_substituted_app += usize::from(n("substituted") > 0);
                            s.hits_pick_only += usize::from(n("apps") == 0);
                            s.hit_apps += n("apps");
                            s.hit_picks += n("picks");
                            s.hit_substituted += n("substituted");
                        }
                    }
                    if let Some(x) = name.strip_suffix(&format!("@{}", kmax)).and_then(|x| la_j.get(x)) {
                        s.decisions += x["decisions"].as_u64().unwrap_or(0) as usize;
                        s.changed += x["changed"].as_u64().unwrap_or(0) as usize;
                    }
                }
            }
        }
        for k in &keys {
            let a = groups.entry(k.clone()).or_default();
            a.worlds += 1;
            for (name, o) in &arms {
                *a.solved.entry(name.clone()).or_default() += usize::from(o.solved);
                *a.executions.entry(name.clone()).or_default() += o.executions;
                *a.overfit_only.entry(name.clone()).or_default() += usize::from(!o.solved && o.consistent > 0);
                a.flags.entry(name.clone()).or_default().insert(c.id.clone(), o.solved);
                a.clusters.insert(c.id.clone(), wt.clone());
                if let Some(b) = &o.asm_bin {
                    let lab = format!("{b}{}|{}", o.skeleton.as_ref().map(|s| format!(":{s}")).unwrap_or_default(), o.pool_src.clone().unwrap_or_default());
                    *a.bins.entry(name.clone()).or_default().entry(lab).or_default() += 1;
                }
            }
        }
        let mut row = json!({"world": c.id, "kind": c.kind, "family": family(c), "tier": tier, "behaviour": beh, "template_sha256": super::step_flag::text_id(&wt), "rl_match": rl_match,
                         "bank": base.bank.len(), "bank_nodes": base.bank_nodes, "left_out": [base.left_out.0, base.left_out.1],
                         "a2_budget_at_or_below_bank_nodes_at_k": a2_at_or_below_bank, "searches": search_j, "a2_extended": a2_ext_j, "arms": arms_ids(&arms)});
        if let Some(r) = retr { row["retrieval_solvable"] = json!(r); }
        if let Some(a) = &asm {
            row["a2_tau"] = json!(a.adj.tau);
            row["a2_leave_target_sha256"] = json!(a2_target.as_ref().map(|t| super::step_flag::text_id(t.as_str())));
        }
        if cfg.flag {
            row["flags"] = json!(wf);
            row["hits_equal_rule_on_domain"] = J::Object(dom_hits.clone());
        }
        if !la_j.is_empty() { row["lookahead"] = J::Object(la_j); }
        if !ets_j.is_empty() {
            for k in &keys {
                let g = ets_groups.entry(k.clone()).or_default();
                for (x, v) in &ets_j {
                    let f = |k: &str| v[k].as_f64().ok_or_else(|| format!("{x}: {k}"));
                    g.entry(x.clone()).or_default().push(EtsRow { after_bank: f("log_ratio_after_bank")?, with_bank: f("log_ratio_with_bank")?, solved_arm: v["solved_arm"] == true, solved_cost_order: v["solved_cost_order"] == true,
                                                                  short_arm: v["short_arm"] == true, short_cost_order: v["short_cost_order"] == true, cluster: wt.clone() });
                }
            }
            row["executions_to_solve"] = J::Object(ets_j);
        }
        if let Some(p) = &cfg.progress {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) { let _ = writeln!(f, "{row}"); }
        }
        rows.push(row);
        eprintln!("world {}/{} {} ({:.0}s)", wi + 1, cases.len(), c.id, t_all.elapsed().as_secs_f64());
    }
    // the comparisons fixed in advance
    let mut pairs: Vec<(String, String)> = Vec::new();
    for &k in &cfg.ks {
        // the bar: the policy at K against a2 filled extended to its executions
        pairs.push((format!("pol_rl@{k}"), format!("asm_a2_fill@exec(pol_rl@{k})")));
        pairs.push((format!("pol_ws@{k}"), format!("asm_a2_fill@exec(pol_ws@{k})")));
        // diagnostics: the steps alone within a2 filled's executions, the bank apart
        pairs.push((format!("pol_rl_steps@exec(asm_a2_fill@{k})"), format!("asm_a2_fill@{k}")));
        pairs.push((format!("pol_rl@{k}"), format!("search_cost@exec(pol_rl@{k})")));
        pairs.push((format!("pol_rl@{k}"), format!("search_unif@exec(pol_rl@{k})")));
        pairs.push((format!("pol_rl@{k}"), format!("pol_mask@{k}")));
        pairs.push((format!("pol_rl@{k}"), format!("pol_ws@{k}")));
        pairs.push((format!("pol_ws@{k}"), format!("search_cost@exec(pol_ws@{k})")));
        pairs.push((format!("pol_ws_steps@exec(asm_a2_fill@{k})"), format!("nm_a2_fill@exec(asm_a2_fill@{k})")));
        // the lookahead arms: the policy alone, and at matched executions the policy alone, the
        // cost-order search and a2 filled
        for (base_n, m) in &cfg.la {
            let x = la_name(base_n, *m);
            pairs.push((format!("{x}@{k}"), format!("pol_ws@{k}")));
            pairs.push((format!("{x}@{k}"), format!("pol_ws@exec({x}@{k})")));
            pairs.push((format!("{x}@{k}"), format!("search_cost@exec({x}@{k})")));
            pairs.push((format!("{x}@{k}"), format!("asm_a2_fill@exec({x}@{k})")));
        }
    }
    let clustered = cfg.flag || !cfg.la.is_empty();
    let mut groups_j: BTreeMap<String, J> = BTreeMap::new();
    for (g, a) in &groups {
        // tiers are never pooled: the pooled groups are diagnostics without comparisons
        let pooled = !g.starts_with("tier:");
        let mut cmp: Vec<J> = Vec::new();
        for (x, y) in pairs.iter().filter(|_| !pooled) {
            let (Some(ax), Some(ay)) = (a.flags.get(x), a.flags.get(y)) else { continue };
            let (fx, fy, cl) = paired(ax, ay, &a.clusters)?;
            let (fx, fy) = (&fx, &fy);
            let (ab, ba, p) = mcnemar(fx, fy);
            let (sx, sy) = (fx.iter().filter(|v| **v).count(), fy.iter().filter(|v| **v).count());
            let mut j = json!({"a": x, "b": y, "solved_a": sx, "solved_b": sy, "a_only": ab, "b_only": ba, "mcnemar_p": p, "margin_5": sx >= sy + 5, "paired_worlds": fx.len(),
                               "executions_a": a.executions.get(x), "executions_b": a.executions.get(y)});
            // the template-clustered paired test, beside McNemar (with the new arms or the flag)
            if clustered {
                let (d, ci, p, k) = cluster_bootstrap(fx, fy, &cl, 10_000, cfg.seed);
                j["cluster_bootstrap"] = json!({"clusters": k, "diff": d, "ci95": [ci.0, ci.1], "p": p, "resamples": 10_000, "cluster": "the world's template"});
            }
            cmp.push(j);
        }
        groups_j.insert(g.clone(), json!({"diagnostic_pooled": pooled, "worlds": a.worlds, "solved": a.solved, "executions": a.executions, "overfit_only_worlds": a.overfit_only, "bins": a.bins, "comparisons": cmp}));
    }
    let mut extra = serde_json::Map::new();
    // reading a2's head adjustment τ (fixed at 0 in advance, SE-1)
    if let Some(a) = &asm {
        extra.insert("a2_head_adjustment".into(), a.tau.clone());
        extra.insert("a2_groups".into(), a.groups.clone());
    }
    if cfg.flag {
        let mut f = flag_j.clone();
        f["retrieved_cost2_hits_in_unflagged_worlds"] = json!(retrieved_cost2_unflagged);
        extra.insert("retrieval_flag".into(), f);
    }
    if cfg.flag {
        extra.insert("executions_to_solve".into(), ets_report(&ets_groups, &cfg.la, cfg.seed, flag_j["evidence_reading"].as_str().unwrap_or("")));
    }
    if clustered {
        extra.insert("arm_sums".into(), json!({"groups": &la_groups, "note": "per arm and group: worlds solved on the shown and hidden pairs, solved by a hit that also equals the rule on the whole domain (solved_domain), executions, forward passes (a2: its samples), wall-clock, and the lookahead arms' credit on application steps apart from picks"}));
        // the warm-start policy's checkpoint: its stage, the kept step or update and its validation
        if let Some((_, p, _)) = policies.iter().find(|x| x.0 == "pol_ws") {
            let x = &p.header["extra"];
            extra.insert("pol_ws_checkpoint".into(), json!({"stage": p.header["stage"], "best_update": x["best_update"], "best": x["best"], "best_rule": "warm start: [validation loss, step, ...] at the kept step; RL: best_update",
                                                            "steps": x["steps"], "validation_at_k": x["validation_at_k"], "split_sha256": p.header["split_sha256"]}));
        }
    }
    if !cfg.la.is_empty() {
        extra.insert("lookahead".into(), json!({"lam": cfg.la_lam, "arms": cfg.la.iter().map(|(b, m)| la_name(b, *m)).collect::<Vec<_>>(),
            "label": "dev reading: comp3 encoder (evidence only with the v006 encoder trained from scratch)",
            "disclosures": {"forwards": "policy reads' encoder batches plus the lookahead's (E′ of the shown pairs; E of fillers for b0); a2's `draws` are its samples, not forward passes",
                            "oracle": "every candidate application executed on the shown inputs and counted in the world's executions (same caching rule); PICKs unchanged",
                            "b0": "the composition predictor's predicted E′ for (operator, fillers' E); only the chosen application executed",
                            "static": "the mean of the fillers' own E′ cos to the shown pairs' E′; no action-conditioned prediction",
                            "matched": "X@exec(Y@K) reads X's list within Y's executions at K; pol_ws's list drawn at least to the lookahead arms' executions (its first K unchanged)"}}));
    }
    let mut out = json!({
        "cfg": cfg, "env": env, "split_sha256": split.sha256, "enc_step": l.header.step,
        "policies": policies.iter().map(|(n, p, m)| json!({"arm": n, "stage": p.header["stage"], "split_sha256": p.header["split_sha256"], "values_masked_at_read": m, "trained_with_values_masked": p.cfg.mask_values})).collect::<Vec<_>>(),
        "tier_n_template_check": {"rl_verified_programs": rl_progs.len(), "canonical_templates": rl_canon.len(), "tier_n_templates_hit_sha256": tier_n_hit.iter().map(|t| super::step_flag::text_id(t)).collect::<Vec<_>>(), "tier_n_worlds_hit": rows.iter().filter(|r| r["rl_match"] == true).map(|r| r["world"].clone()).collect::<Vec<_>>()},
        "primary_group": "tier:N|beh:fresh|rl_match:no", "primary_group_pooled_over_rl_match": "tier:N|beh:fresh", "skipped": skipped, "groups": groups_j, "worlds": rows.len(), "secs": t_all.elapsed().as_secs_f64(),
        "disclosures": {"executions": "every application's first execution on the shown inputs, every fill's executions (a template once per world), every final check; the bank's nodes first; each arm on its own copy of the world",
                        "bank": "the enumerator's bank at the node cap from the shown inputs, values equal to the shown outputs and of the world's own template left out (reading a2's leave-outs)",
                        "admission": "verification on the shown and hidden pairs only; no policy value enters it",
                        "bar": "the policy at K (bank nodes included) against a2 filled drawn for more candidates within the policy's executions; X_steps@exec(asm_a2_fill@K) reads the steps alone within a2 filled's executions (bank apart), a diagnostic",
                        "a2_executions": "reading a2's filled candidates count their fill executions; a2 does not count its hidden checks, the stepwise arms do",
                        "rollout_executions": "candidates of a lockstep group charged in draw order for the executions they first touched"},
        "rows": rows,
    });
    for (k, v) in extra { out[k] = v; }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use super::super::comp_readout::canon_text;
    use crate::disc::lang::Ty;

    /// With the lookahead arms and the flag off, the configuration serialises as before (the
    /// result's cfg, and with it the old arms' readout, is unchanged).
    #[test]
    fn cfg_unchanged_with_new_arms_off() {
        let j = serde_json::to_value(StepReadCfg::default()).unwrap();
        let keys: Vec<&str> = j.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, ["a2_ext", "arms", "asm_fill_mult", "asm_parts", "copy_pool", "draw_factor", "group", "ks", "search_trees", "seed"]);
        let on = StepReadCfg { la: vec![("la_b0".into(), 4)], flag: true, ..StepReadCfg::default() };
        let j = serde_json::to_value(on).unwrap();
        assert!(j["la"].is_array() && j["flag"] == true && j.get("la_lam").is_none());
        assert_eq!(la_name("la_oracle", 16), "la_oracle_m16");
    }

    /// Reading a2's leave-out target is the world's canonical template, the form the assembly
    /// context stores its parts' templates in and compares by equality: on a commutative-template
    /// world a part with the world's template (arguments in another order, other constants) equals
    /// the target and is left out, which the plain template did not catch.
    #[test]
    fn a2_leave_out_is_canonical() {
        let lib = Library::empty();
        let cn = Canon::new(&lib);
        let world = "(add h0 7)";
        let part = "(add 3 h0)";
        let t = a2_leave_target(&cn, Some(world)).unwrap();
        assert_eq!(t.as_str(), canon_text(&cn, part), "the part's stored template equals the target");
        let plain = super::super::comp_readout::template_text(world);
        assert_ne!(plain, canon_text(&cn, part), "the plain template misses the reordered part");
        assert_eq!(a2_leave_target(&cn, None), None);
    }

    /// The tiny fixture's parts (a random encoder and policy, no dataset): three held-out Tier N
    /// worlds (a commutative-template one, a composed one, and one whose pairs the identity passes
    /// while it is wrong on the rule's domain).
    pub(crate) struct Fx<'a> {
        pub l: &'a Loaded,
        pub lang: &'a Lang<'a>,
        pub lib: &'a Library,
        pub ops: &'a [Op],
        pub env: EnvCfg,
        pub cases: &'a [Case],
        pub split: &'a Split,
        pub pol: &'a LoadedPolicy,
        pub pd: crate::wm::step_policy::PolDims,
    }

    pub(crate) fn with_fixture<R>(f: impl FnOnce(&Fx) -> R) -> R {
        use crate::wm::model::{init_vars, Dims};
        use crate::wm::step_env::ops_of;
        use crate::wm::step_policy::{init_policy, PolDims};
        use crate::wm::step_train::StepCfg;
        use crate::wm::tokens::Vocab;
        use crate::wm::value::Val;
        use rand::SeedableRng;
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let progs = ["(add h0 7)", "(mul h0 h0)", "(sub h0 1)", "(neg h0)"];
        let v = Vocab::build(&progs);
        let dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 24, max_t: 16, vocab: v.len() };
        let rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let rs = serde_json::to_value(crate::wm::stream::RngState::of(&rng)).unwrap();
        let sp = json!({"files": [], "order": [], "next_file": 0, "open": [], "per_epoch": null, "counts": crate::wm::stream::Counts::default(), "rng": rs});
        let header: crate::wm::train::Header = serde_json::from_value(json!({"format": "x", "version": 1, "step": 1, "rows_seen": 0, "rows": [0, 0, 0], "stage": 0, "warm_from": 0,
            "dims": dims, "config": crate::wm::train::Config::dev(), "builds": [], "vocab": v.names(), "streams": [sp, sp, sp], "rng": rs, "adam_t": 0, "ema_step": 0,
            "vars": [], "target": [], "adam": []})).unwrap();
        let mut table = crate::wm::stream::Table::new(dims.max_t);
        table.vocab = v.clone();
        let l = Loaded { header, vars: init_vars(&dims, 3), target: init_vars(&dims, 3), table, manifests: Vec::new() };
        let ops = ops_of(&lib, &[("add".into(), 2), ("mul".into(), 2), ("sub".into(), 2), ("neg".into(), 1)]);
        let env = EnvCfg { cap: 300, bank_max: 64, steps: 4, ..EnvCfg::default() };
        let pd = PolDims { d: dims.d, hidden: 16, layout: env.layout(ops.len()), a_max: 2 };
        let op_j: Vec<J> = ops.iter().map(|o| json!([o.name, o.args.len()])).collect();
        let pol = LoadedPolicy { dims: pd, cfg: StepCfg { env, ..StepCfg::default() }, vars: init_policy(&pd, 5),
            header: json!({"stage": "warm", "split_sha256": "x", "enc_step": 1, "enc_dims": dims, "ops": op_j, "extra": {"best": [1.0, 10, 0]}}), bin_sha256: "x".into(), loaded_from: "fixture".into() };
        let case = |id: &str, prog: &str, f: fn(i64) -> i64| Case { id: id.into(), kind: "source".into(), fresh: Some(true), steps: vec![(crate::wm::given::Fam::AbsDiff, vec![crate::wm::given::P::I(0)])], nm: false, program: Some(prog.into()),
            sets: vec![((1..=8).map(|x| (vec![Val::Int(x)], Val::Int(f(x)))).collect(), (20..=27).map(|x| (vec![Val::Int(x)], Val::Int(f(x)))).collect())], overlap: None, tags: Vec::new() };
        // the third world's pairs are all positive: the identity passes them (enumerable) but is
        // wrong on the rule's domain (|x| over -50..50)
        let cases = vec![case("w/add7", "(add h0 7)", |x| x + 7), case("w/sq1", "(add (mul h0 h0) 1)", |x| x * x + 1), case("w/abs", "(abs (sub h0 0))", |x| x.abs())];
        let split = Split { sha256: "x".into(), tier_n: Default::default(), tier_t: Default::default(), heldout: [("w/add7".to_string(), "N".to_string()), ("w/sq1".to_string(), "N".to_string()), ("w/abs".to_string(), "N".to_string())].into_iter().collect(),
                            allowed: Default::default(), validation: Default::default(),
                            json: json!({"heldout": {"w/add7": {"template": "(add h0 K_int)"}, "w/sq1": {"template": "(add (mul h0 h0) K_int)"}, "w/abs": {"template": "(abs (sub h0 K_int))"}}}) };
        f(&Fx { l: &l, lang: &lang, lib: &lib, ops: &ops, env, cases: &cases, split: &split, pol: &pol, pd })
    }

    /// The fixture's readout configuration (K = 20).
    fn fx_cfg() -> StepReadCfg {
        StepReadCfg { ks: vec![20], copy_pool: 0, asm_parts: 50, search_trees: 5000, arms: ["pol_ws", "search_cost", "a2"].iter().map(|s| s.to_string()).collect(),
                      la: vec![("la_oracle".into(), 4), ("la_static".into(), 4)], flag: true, ets_budget: Some(300), train_programs: Some(Vec::new()), ..StepReadCfg::default() }
    }

    /// pol_ws@K as `first_k` over the draws the readout makes for a world (its own fresh world and
    /// the `pol_ws:{id}` stream of `seed`): (executions with the bank, solved, candidates, the
    /// list, the world's spent executions).
    fn pol_ws_at(fx: &Fx, ci: usize, seed: u64, k: usize, need: usize) -> (usize, bool, usize) {
        let cands = pol_ws_list(fx, ci, seed, k, need);
        let (fk, ex) = first_k(&cands, k);
        (ex + fx_world(fx, ci).bank_nodes.max(0) as usize, fk.iter().any(|x| x.solved()), fk.len())
    }

    /// The fixture's world `ci` as the readout builds it (its own canonical template left out).
    fn fx_world<'a>(fx: &'a Fx, ci: usize) -> World<'a> {
        let cn = Canon::new(fx.lib);
        let c = &fx.cases[ci];
        World::new(fx.lang, fx.lib, fx.ops, fx.env, &c.sets[0].0, &c.sets[0].1, c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p)).as_deref().map(|t| (&cn, t))).unwrap()
    }

    /// pol_ws's whole candidate list as the readout draws it for world `ci` (drawn to at least
    /// `need` executions).
    fn pol_ws_list(fx: &Fx, ci: usize, seed: u64, k: usize, need: usize) -> Vec<Candidate> {
        let c = &fx.cases[ci];
        let w = fx_world(fx, ci).fresh();
        let rd = Reads::new(fx.l, &w, &fx.pd, false);
        let mut rng = crate::rng::derive(seed, &format!("pol_ws:{}", c.id));
        let cands = propose(&w, Some(&rd), &fx.pd, Chooser::Policy(&fx.pol.vars), k, k * StepReadCfg::default().draw_factor * 4, StepReadCfg::default().group, fx.pol.cfg.temp, &mut rng, need);
        // the charge: every candidate's executions sum to the world's spent executions
        assert_eq!(cands.iter().map(|x| x.execs).sum::<usize>(), w.spent().total());
        cands
    }

    /// End to end on the tiny fixture: the readout's arms read their candidate lists as `first_k`
    /// and the lockstep charge give them (executions = the first K distinct candidates' charged
    /// executions + the bank's nodes; solved = a first-K candidate solved), the new arms run with
    /// their executions counted, and reading a2 never hits with the world's own canonical template
    /// on a commutative-template world.
    #[test]
    fn readout_end_to_end_on_a_tiny_fixture() {
        with_fixture(|fx| {
        let (l, lib) = (fx.l, fx.lib);
        let cfg = fx_cfg();
        let pols = vec![("pol_ws".to_string(), fx.pol, false)];
        let j = readout(l, fx.lang, lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
        let cn = Canon::new(lib);
        for (ci, r) in j["rows"].as_array().unwrap().iter().enumerate() {
            let arms = r["arms"].as_object().unwrap();
            let pre = r["bank_nodes"].as_i64().unwrap() as usize;
            let need = arms.get("asm_a2_fill@20").map(|o| o["executions"].as_u64().unwrap() as usize).unwrap_or(0);
            // (the readout draws pol_ws further, to the lookahead arms' executions; its first K is the same)
            let (ex, solved, n) = pol_ws_at(fx, ci, cfg.seed, 20, need);
            let o = &arms["pol_ws@20"];
            assert_eq!(o["executions"].as_u64().unwrap() as usize, ex);
            assert_eq!(o["solved"].as_bool().unwrap(), solved);
            assert_eq!(o["candidates"].as_u64().unwrap() as usize, n);
            // the lookahead arms ran, counted, with the bank charged
            for x in ["la_oracle_m4@20", "la_static_m4@20"] { assert!(arms[x]["executions"].as_u64().unwrap() as usize >= pre, "{x}"); }
            assert!(r["flags"]["reachable"].is_boolean() && r["retrieval_solvable"].is_boolean());
            // every stepwise arm's executions to the hit count every candidate before it
            if let Some(x) = r["executions_to_solve"].as_object() { assert!(x.contains_key("pol_ws") && x.contains_key("la_oracle_m4")); }
        }
        // reading a2's pool on the commutative-template world: a part of the world's template with
        // its arguments in another order and another constant is left out with the canonical target
        // (as the readout passes it), and was kept with the plain template
        let mut ctx = super::super::comp_readout::asm_ctx(l, lib, None, 50);
        let part = "(add 3 h0)";
        ctx.parts.get_mut("int").unwrap().push(super::super::comp_readout::Part { text: part.into(), n: 1 });
        ctx.templates.get_mut("int").unwrap().push(canon_text(&cn, part));
        let sh = &fx.cases[0].sets[0].0;
        let lo = |t: Option<String>| super::super::comp_readout::LeaveOut { behaviour: true, template: t };
        let fixed = super::super::comp_readout::asm_candidates(l, &ctx, lib, sh, "int", 50, &lo(a2_leave_target(&cn, Some("(add h0 7)")).map(|t| t.as_str().to_string())));
        assert!(fixed.left_out.1 >= 1 && !fixed.pool_text.iter().any(|t| t == part), "{:?}", fixed.left_out);
        let plain = super::super::comp_readout::asm_candidates(l, &ctx, lib, sh, "int", 50, &lo(Some(super::super::comp_readout::template_text("(add h0 7)"))));
        assert!(plain.pool_text.iter().any(|t| t == part), "the plain template kept the world's own template");
        // the enumerable world: flagged on its pairs, not on its domain; enum_bank solves it on the
        // pairs with a hit that is wrong on the domain
        let ab = &j["rows"][2];
        assert_eq!((ab["flags"]["enumerable"].as_bool(), ab["flags"]["enumerable_dom"].as_bool(), ab["flags"]["evidence"].as_bool()), (Some(true), Some(false), None));
        assert_eq!(ab["arms"]["enum_bank@20"]["solved"], true);
        let h = ab["arms"]["enum_bank@20"]["hit_sha256"].as_str().unwrap();
        assert_eq!(ab["hits_equal_rule_on_domain"][h], false, "{h}");
        assert!(j["retrieval_flag"]["rule_sha256"].as_str().is_some_and(|h| h.len() == 64));
        assert!(j["groups"]["tier:N"]["comparisons"].as_array().unwrap().iter().any(|c| c.get("cluster_bootstrap").is_some()));
        assert_eq!(j["pol_ws_checkpoint"]["stage"], "warm");
        })
    }

    /// O1 (SE-2): every a2 call site of the readout reads one leave-out target per world, of the
    /// `LeaveTarget` type (a plain template does not compile there); the row records its hash, which
    /// is the world's canonical template's (`canon_text`).
    #[test]
    fn a2_leave_target_is_canonical_at_every_call_site_o1() {
        with_fixture(|fx| {
            let cfg = StepReadCfg { la: vec![("la_static".into(), 4)], ..fx_cfg() };
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            let cn = Canon::new(fx.lib);
            for (r, c) in j["rows"].as_array().unwrap().iter().zip(fx.cases) {
                let want = super::super::step_flag::text_id(&canon_text(&cn, c.program.as_deref().unwrap()));
                assert_eq!(r["a2_leave_target_sha256"].as_str(), Some(want.as_str()), "{}", c.id);
                // the three call sites ran: a2 at K, a2 filled within pol_ws's and the lookahead arm's executions
                for k in ["asm_a2_fill@20", "asm_a2_fill@exec(pol_ws@20)", "asm_a2_fill@exec(la_static_m4@20)"] { assert!(r["arms"].get(k).is_some(), "{k}"); }
            }
        })
    }

    /// SE-1: reading a2's head adjustment τ is fixed at 0: the context holds 0, every row and the
    /// result's head-adjustment record say 0, and `--tau` is refused.
    #[test]
    fn a2_tau_is_fixed_at_zero_in_rows_and_output_se1() {
        with_fixture(|fx| {
            let ctx = super::super::comp_readout::asm_ctx(fx.l, fx.lib, None, 50);
            assert_eq!(ctx.adj.tau, 0.0);
            assert_eq!(ctx.tau["tau"], 0.0);
            let cfg = StepReadCfg { la: Vec::new(), arms: vec!["a2".into()], ..fx_cfg() };
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &[], &[], &cfg).unwrap();
            assert_eq!(j["a2_head_adjustment"]["tau"], 0.0);
            for r in j["rows"].as_array().unwrap() { assert_eq!(r["a2_tau"], 0.0, "{}", r["world"]); }
        });
        let a: Vec<String> = ["x", "--tau", "0.5"].iter().map(|s| s.to_string()).collect();
        assert!(cfg_from_args(&a, std::path::Path::new("o")).is_err());
    }

    /// O8b: `--seed` reaches the proposers' draws: with `--seed 7` the readout's pol_ws@K is the
    /// one drawn from the stream of seed 7.
    #[test]
    fn seed_reaches_the_proposers_o8b() {
        let a: Vec<String> = ["x", "--seed", "7", "--arms", "pol_ws"].iter().map(|s| s.to_string()).collect();
        let c7 = cfg_from_args(&a, std::path::Path::new("o")).unwrap();
        assert_eq!(c7.seed, 7);
        let d: Vec<String> = ["x", "--arms", "pol_ws"].iter().map(|s| s.to_string()).collect();
        assert_eq!(cfg_from_args(&d, std::path::Path::new("o")).unwrap().seed, StepReadCfg::default().seed);
        with_fixture(|fx| {
            let cfg = StepReadCfg { arms: vec!["pol_ws".into()], la: Vec::new(), flag: false, seed: c7.seed, ..fx_cfg() };
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            let mut differs = 0;
            for (ci, r) in j["rows"].as_array().unwrap().iter().enumerate() {
                let (ex, solved, n) = pol_ws_at(fx, ci, 7, 20, 0);
                let o = &r["arms"]["pol_ws@20"];
                assert_eq!((o["executions"].as_u64().unwrap() as usize, o["solved"].as_bool().unwrap(), o["candidates"].as_u64().unwrap() as usize), (ex, solved, n));
                // the default seed's stream draws another list here: the check above can tell
                // the seeds apart (it would not pass with the default seed's draws)
                let lw = |seed: u64| pol_ws_list(fx, ci, seed, 20, 0).iter().map(|x| (x.key.clone(), x.execs)).collect::<Vec<_>>();
                differs += usize::from(lw(7) != lw(StepReadCfg::default().seed));
            }
            assert!(differs > 0, "seed 7 and the default seed draw the same lists on every world");
        })
    }

    /// O8a: a2 filled within a budget reports the budget bound when it stops the reading (spent,
    /// or the next template would overshoot it), and not when the templates run out under it; its
    /// executions never exceed the budget.
    #[test]
    fn a2_fill_within_budget_bound_o8a() {
        use super::super::dec_readout::a2_fill_within;
        with_fixture(|fx| {
            let mut ctx = super::super::comp_readout::asm_ctx(fx.l, fx.lib, None, 50);
            let cn = Canon::new(fx.lib);
            for p in ["(add 3 h0)", "(mul h0 h0)", "(sub h0 1)", "(add h0 h0)", "(neg h0)"] {
                ctx.parts.get_mut("int").unwrap().push(super::super::comp_readout::Part { text: p.into(), n: 1 });
                ctx.templates.get_mut("int").unwrap().push(canon_text(&cn, p));
            }
            let c = &fx.cases[1];
            let (sh, hi) = &c.sets[0];
            let ix = train_index(fx.l);
            let t = a2_leave_target(&cn, c.program.as_deref());
            let run = |b: usize| a2_fill_within(fx.l, &ctx, fx.lib, sh, hi, &ix, Ty::Int, b, 20, 10, &fx.env.fill, t.as_ref());
            // the templates run out under a large budget: not bound
            let (all, bound) = run(1_000_000);
            assert!(!bound && all.executions < 1_000_000, "{}", all.executions);
            let (zero, _) = run(0);
            let pre = zero.executions;
            assert!(all.executions > pre, "at least one template filled: {} against {pre}", all.executions);
            // one execution short of the whole reading: the last template would overshoot it
            let (o, bound) = run(all.executions - 1);
            assert!(bound && o.executions <= all.executions - 1 && o.executions < all.executions, "{} {bound}", o.executions);
            // spent: the budget is the pool's executions
            let (o, bound) = run(pre);
            assert!(bound && o.executions == pre);
        })
    }

    /// SE-3: the retrieval flag's pool asks its source for every class (no generated cap) and
    /// records its size per type and source.
    #[test]
    fn flag_pool_is_unsampled_se3() {
        let asked = std::cell::RefCell::new(Vec::new());
        let get = |ty: &str, n: usize| {
            asked.borrow_mut().push(n);
            let k = if ty == "int" { 30 } else { 0 };
            let lits: Vec<Lit> = (0..k + 2).map(|i| prefix::parse(&format!("(add h0 {i})")).unwrap()).collect();
            let srcs: Vec<String> = (0..k + 2).map(|i| if i < 2 { "real" } else { "generated" }.to_string()).collect();
            (lits, (0..k + 2).map(|i| format!("c{i}")).collect(), srcs)
        };
        let rl = vec![(prefix::parse("(neg h0)").unwrap(), Some("crl".to_string()))];
        let (pool, sizes) = flag_pool(get, &rl);
        assert!(asked.borrow().iter().all(|&n| n == usize::MAX), "{:?}", asked.borrow());
        assert_eq!(pool["int"].0.len(), 33);
        assert!(pool["int"].1.contains("c31") && pool["int"].1.contains("crl"));
        assert_eq!(sizes["int"], [("generated".to_string(), 30), ("real".to_string(), 2), ("rl".to_string(), 1)].into_iter().collect::<BTreeMap<_, _>>());
    }

    /// SE-5: a held-out world whose canonical template a training program holds as a sub-tree is
    /// flagged leaked and leaves the evidence stratum; the others are not flagged.
    #[test]
    fn leaked_world_leaves_the_evidence_stratum_se5() {
        with_fixture(|fx| {
            let out = std::env::temp_dir().join(format!("se5_flag_{}.json", std::process::id()));
            let cfg = StepReadCfg { arms: vec!["search_cost".into()], la: Vec::new(), train_programs: Some(vec!["(neg (add (mul h0 h0) 4))".into()]), flag_out: Some(out.clone()), ..fx_cfg() };
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &[], &[], &cfg).unwrap();
            let rows = j["rows"].as_array().unwrap();
            let by: BTreeMap<&str, &J> = rows.iter().map(|r| (r["world"].as_str().unwrap(), r)).collect();
            assert_eq!(by["w/sq1"]["flags"]["leaked"], true);
            assert_eq!((by["w/add7"]["flags"]["leaked"].as_bool(), by["w/abs"]["flags"]["leaked"].as_bool()), (Some(false), Some(false)));
            let f: J = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
            let _ = std::fs::remove_file(&out);
            assert_eq!(f["leaked_worlds"], 1);
            assert_eq!(f["strata"]["tier:N|beh:fresh|leak:yes"], 1);
            assert!(f["strata"].get("tier:N|beh:fresh|ev:yes").is_none_or(|v| v.as_u64().unwrap() <= 2));
            let wf: super::super::step_flag::WorldFlags = super::super::step_flag::WorldFlags { leaked: true, reachable: true, ..Default::default() };
            assert!(!wf.evidence(), "a leaked world is never evidence");
        })
    }

    /// SE-7: the rows, the per-world progress file and the flag file carry no rule text:
    /// no world's program, template or canonical template, no hit's text, no operator of a
    /// linearisation refusal; calls and hits by their sha256.
    #[test]
    fn rows_and_flag_file_carry_no_rule_text_se7() {
        with_fixture(|fx| {
            let base = std::env::temp_dir().join(format!("se7_{}", std::process::id()));
            let (flag, prog) = (base.with_extension("flag.json"), base.with_extension("worlds.jsonl"));
            let _ = std::fs::remove_file(&prog);
            let cfg = StepReadCfg { flag_out: Some(flag.clone()), progress: Some(prog.clone()), ..fx_cfg() };
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            let texts = [serde_json::to_string(&j["rows"]).unwrap(), std::fs::read_to_string(&flag).unwrap(), std::fs::read_to_string(&prog).unwrap(), serde_json::to_string(&j["tier_n_template_check"]).unwrap()];
            let _ = (std::fs::remove_file(&flag), std::fs::remove_file(&prog));
            let cn = Canon::new(fx.lib);
            let mut forbidden: Vec<String> = Vec::new();
            for c in fx.cases {
                let p = c.program.clone().unwrap();
                forbidden.push(canon_text(&cn, &p));
                forbidden.push(super::super::comp_readout::template_text(&p));
                forbidden.push(fx.split.json["heldout"][&c.id]["template"].as_str().unwrap().to_string());
                forbidden.push(p);
            }
            forbidden.push("is not an operator".into());
            for t in &texts {
                for f in &forbidden { assert!(!t.contains(f.as_str()), "{f:?} written"); }
                assert!(!t.contains("\"hit\":"), "a hit's text written");
            }
            let mut hits = 0;
            for r in j["rows"].as_array().unwrap() {
                for o in r["arms"].as_object().unwrap().values() {
                    if let Some(h) = o.get("hit_sha256").and_then(J::as_str) { hits += 1; assert_eq!(h.len(), 64); }
                }
                for c in r["flags"]["by_call"].as_array().unwrap() { assert_eq!(c.as_str().unwrap().len(), 64); }
                assert_eq!(r["template_sha256"].as_str().map(str::len), Some(64));
            }
            assert!(hits > 0, "the fixture has hits");
            let ab = j["rows"].as_array().unwrap().iter().find(|r| r["world"] == "w/abs").unwrap();
            assert_eq!(ab["flags"]["reach_refused"], "a head not in the action space");
        })
    }

    /// SE-6: every arm of the executions-to-solve measure and the cost-order search are censored
    /// at one budget per world (the bank's nodes plus `ets_budget`), and each arm's lists reach it
    /// or are counted short; the measure is refused without a budget fixed in advance.
    #[test]
    fn common_censoring_budget_se6() {
        with_fixture(|fx| {
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let none = StepReadCfg { ets_budget: None, ..fx_cfg() };
            assert!(readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &none).is_err());
            let cfg = fx_cfg();
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            for r in j["rows"].as_array().unwrap() {
                let pre = r["bank_nodes"].as_u64().unwrap();
                let e = r["executions_to_solve"].as_object().unwrap();
                assert!(e.len() >= 3, "{e:?}");
                for (x, v) in e {
                    assert_eq!(v["budget"].as_u64(), Some(pre + 300), "{x}: one budget for every arm");
                    for (s, t) in [("solved_arm", "arm"), ("solved_cost_order", "cost_order")] {
                        let at = v[t].as_u64().unwrap();
                        assert!(at <= pre + 300);
                        if v[s] == false { assert_eq!(at, pre + 300, "{x}: censored at the budget"); }
                    }
                    assert_eq!(v["censored_arm"], v["solved_arm"] == false);
                }
            }
            let g = &j["executions_to_solve"]["groups"]["tier:N"]["pol_ws"];
            assert_eq!(g["censored_arm"].as_u64().unwrap() + g["solved_arm"].as_u64().unwrap(), g["worlds"].as_u64().unwrap());
        })
    }

    /// Q1: the margin for a trained head and b0's share read executions after the shared bank; the
    /// with-bank figures (pulled toward 1 by the bank) are a disclosure beside them.
    #[test]
    fn margin_reads_executions_after_the_bank_q1() {
        // per world: the oracle's 10 executions after a 1,000-node bank against the cost order's
        // 100: 0.1 after the bank, about 0.92 with it
        let row = |c: &str, after: f64, with: f64| EtsRow { after_bank: after, with_bank: with, solved_arm: true, solved_cost_order: true, short_arm: false, short_cost_order: false, cluster: c.into() };
        let (a, w) = ((10f64 / 100.0).ln(), (1010f64 / 1100.0).ln());
        let (ba, bw) = ((50f64 / 100.0).ln(), (1050f64 / 1100.0).ln());
        let mut arms = BTreeMap::new();
        arms.insert("la_oracle_m4".to_string(), (0..6).map(|i| row(&format!("t{i}"), a, w)).collect::<Vec<_>>());
        arms.insert("la_b0_m4".to_string(), (0..6).map(|i| row(&format!("t{i}"), ba, bw)).collect::<Vec<_>>());
        let g: BTreeMap<String, BTreeMap<String, Vec<EtsRow>>> = [("tier:N".to_string(), arms)].into_iter().collect();
        let la = vec![("la_oracle".to_string(), 4), ("la_b0".to_string(), 4)];
        let j = ets_report(&g, &la, 1, "x");
        let o = &j["groups"]["tier:N"]["la_oracle_m4"];
        assert_eq!((o["margin_for_trained_head"].as_bool(), o["disclosure_margin_with_bank"].as_bool()), (Some(true), Some(false)));
        assert!((o["geo_ratio_after_bank"].as_f64().unwrap() - 0.1).abs() < 1e-9);
        let sh = &j["groups"]["tier:N"]["la_b0_m4_share_of_la_oracle_m4_gain"];
        assert!((sh["after_bank"].as_f64().unwrap() - (ba / a)).abs() < 1e-9, "{sh}");
        assert_eq!(sh["no_trained_head"], false, "b0's share {} is below the rule", ba / a);
        assert!(j["definition"].as_str().unwrap().contains("after the bank"));
    }

    /// SE-10: an arm whose candidates' executions do not sum to its world's count stops
    /// the readout.
    #[test]
    fn check_charge_refuses_a_mismatch_se10() {
        with_fixture(|fx| {
            let c = &fx.cases[0];
            let w = World::new(fx.lang, fx.lib, fx.ops, fx.env, &c.sets[0].0, &c.sets[0].1, None).unwrap();
            let cands = super::super::step_train::propose_cost(&w, 5, 200, 0);
            assert!(check_charge("search_cost", &cands, &w).is_ok());
            let mut bad = cands.clone();
            bad[0].execs += 1;
            assert!(check_charge("search_cost", &bad, &w).is_err());
        })
    }

    /// SE-11: comparisons pair two arms' flags by world id, not by position, when an arm is
    /// missing on a world.
    #[test]
    fn comparisons_pair_by_world_id_se11() {
        let m = |v: &[(&str, bool)]| v.iter().map(|(k, x)| (k.to_string(), *x)).collect::<BTreeMap<_, _>>();
        let a = m(&[("w1", true), ("w2", false), ("w3", true)]);
        let b = m(&[("w2", true), ("w3", false)]);
        let cl = [("w1", "t1"), ("w2", "t2"), ("w3", "t3")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let (x, y, c) = paired(&a, &b, &cl).unwrap();
        assert_eq!((x, y, c), (vec![false, true], vec![true, false], vec!["t2".to_string(), "t3".to_string()]));
    }

    /// SE-11: the cost-order search's and the enumerator's arms at K have exact known
    /// answers on the fixture: the search's list recomputed from its recorded budget, and
    /// enum_bank's executions the bank's nodes plus one final check per distinct enumerated value.
    #[test]
    fn search_cost_and_enum_bank_known_answers_se11() {
        with_fixture(|fx| {
            let cfg = fx_cfg();
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            let cn = Canon::new(fx.lib);
            for (c, r) in fx.cases.iter().zip(j["rows"].as_array().unwrap()) {
                let own = c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p));
                let w0 = World::new(fx.lang, fx.lib, fx.ops, fx.env, &c.sets[0].0, &c.sets[0].1, own.as_deref().map(|t| (&cn, t))).unwrap();
                let pre = bank_cost(&w0);
                let w = w0.fresh();
                let budget = r["searches"]["search_cost"]["budget"].as_u64().unwrap() as usize;
                let cands = super::super::step_train::propose_cost(&w, 20, cfg.search_trees, budget);
                let (fk, ex) = first_k(&cands, 20);
                let o = &r["arms"]["search_cost@20"];
                assert_eq!((o["executions"].as_u64().unwrap() as usize, o["solved"].as_bool().unwrap(), o["candidates"].as_u64().unwrap() as usize), (ex + pre, fk.iter().any(|x| x.solved()), fk.len()), "{}", c.id);
                let distinct: BTreeSet<&str> = w0.enumerated.iter().map(|b| b.text.as_str()).collect();
                let e = &r["arms"]["enum_bank@20"];
                assert_eq!(e["executions"].as_u64().unwrap() as usize, pre + distinct.len().min(20), "{}", c.id);
                assert_eq!(e["candidates"].as_u64().unwrap() as usize, distinct.len().min(20));
            }
        })
    }

    /// Executions to the hit count duplicate and no-output candidates before it (N5).
    #[test]
    fn hit_execs_counts_every_candidate() {
        let mk = |k: Option<&str>, e: usize, ok: bool| Candidate { key: k.map(str::to_string), execs: e, shown: ok, hidden: ok, ..Default::default() };
        let all = vec![mk(Some("a"), 3, false), mk(Some("a"), 4, false), mk(None, 5, false), mk(Some("b"), 2, true)];
        let (fk, ex) = first_k(&all, 10);
        let o = outcome_all(&fk, ex, 100, false, 0.0, &all);
        assert_eq!((o.solved, o.executions_to_hit, o.executions), (true, Some(114), 114));
        assert_eq!(outcome(&fk, ex, 100, false, 0.0).executions_to_hit, Some(105), "the distinct-only count it replaces");
        assert_eq!(hit_execs(&all[..3], 0, false), None);
        let (m, ci) = cluster_bootstrap_mean(&[1.0, 1.0, -1.0], &["a".into(), "a".into(), "b".into()], 500, 3);
        assert!((m - 1.0 / 3.0).abs() < 1e-9 && ci.0 <= ci.1);
    }

    #[test]
    fn cluster_bootstrap_counts_templates() {
        let a = [true, true, true, true, false, false];
        let b = [false, false, false, false, false, false];
        let cl: Vec<String> = ["t1", "t1", "t1", "t1", "t2", "t3"].iter().map(|s| s.to_string()).collect();
        let (d, ci, p, k) = cluster_bootstrap(&a, &b, &cl, 2000, 7);
        assert_eq!((d, k), (4, 3));
        assert!(ci.0 >= 0.0 && ci.1 <= 12.0);
        // one template carries the whole difference: the clustered p is far from McNemar's 0.125
        assert!(p > 0.2, "{p}");
        let spread: Vec<String> = (0..6).map(|i| format!("t{i}")).collect();
        let a6 = [true; 6];
        let (_, _, q, _) = cluster_bootstrap(&a6, &b, &spread, 2000, 7);
        assert!(q < 0.01, "{q}");
    }

    #[test]
    fn mcnemar_exact() {
        let a = [true, true, true, true, true, true, false, false];
        let b = [false, false, false, false, false, false, false, false];
        let (ab, ba, p) = mcnemar(&a, &b);
        assert_eq!((ab, ba), (6, 0));
        assert!((p - 2.0 / 64.0).abs() < 1e-12);
        assert_eq!(mcnemar(&a, &a).2, 1.0);
        let (_, _, q) = mcnemar(&[true, false], &[false, true]);
        assert!((q - 1.0).abs() < 1e-12);
    }

    /// Q1 end to end: the readout's own executions-to-solve rows on the fixture, recomputed from
    /// the lists the readout draws (pol_ws to a2 filled's executions and the budget, the cost-order
    /// search at its recorded budget): every world's censored executions and
    /// `log_ratio_after_bank = ln((tx − pre) / (tc − pre))`, and the group's geometric mean.
    #[test]
    fn after_bank_ratio_end_to_end_q1() {
        with_fixture(|fx| {
            let cfg = StepReadCfg { la: Vec::new(), ..fx_cfg() };
            let pols = vec![("pol_ws".to_string(), fx.pol, false)];
            let j = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &pols, &[], &cfg).unwrap();
            let ets_b = cfg.ets_budget.unwrap();
            let mut logs = Vec::new();
            for (ci, r) in j["rows"].as_array().unwrap().iter().enumerate() {
                let w0 = fx_world(fx, ci);
                let pre = bank_cost(&w0);
                assert_eq!(r["bank_nodes"].as_i64().unwrap() as usize, pre);
                let b = pre + ets_b;
                let need = r["arms"]["asm_a2_fill@20"]["executions"].as_u64().unwrap() as usize;
                let xc = pol_ws_list(fx, ci, cfg.seed, 20, need.max(ets_b));
                let budget = r["searches"]["search_cost"]["budget"].as_u64().unwrap() as usize;
                let cc = super::super::step_train::propose_cost(&w0.fresh(), 20, cfg.search_trees, budget);
                let first = |l: &[Candidate]| { let mut cum = pre; for x in l { cum += x.execs; if x.solved() { return Some(cum); } } None };
                let (ex, ec) = (first(&xc).filter(|&e| e <= b), first(&cc).filter(|&e| e <= b));
                let (tx, tc) = (ex.unwrap_or(b), ec.unwrap_or(b));
                let want = ((tx - pre).max(1) as f64 / (tc - pre).max(1) as f64).ln();
                let v = &r["executions_to_solve"]["pol_ws"];
                assert_eq!((v["arm"].as_u64().unwrap() as usize, v["cost_order"].as_u64().unwrap() as usize, v["bank"].as_u64().unwrap() as usize), (tx, tc, pre), "{ci}");
                assert_eq!((v["solved_arm"].as_bool(), v["solved_cost_order"].as_bool()), (Some(ex.is_some()), Some(ec.is_some())));
                assert!((v["log_ratio_after_bank"].as_f64().unwrap() - want).abs() < 1e-12, "{ci}: {v} against {want}");
                let wb = (tx.max(1) as f64 / tc.max(1) as f64).ln();
                assert!((v["log_ratio_with_bank"].as_f64().unwrap() - wb).abs() < 1e-12);
                logs.push(want);
            }
            let g = &j["executions_to_solve"]["groups"]["tier:N"]["pol_ws"];
            let mean = logs.iter().sum::<f64>() / logs.len() as f64;
            assert!((g["geo_ratio_after_bank"].as_f64().unwrap() - mean.exp()).abs() < 1e-9, "{g}");
        })
    }

    /// OPEN 26: the b0 rule is evaluated: b0's share of the oracle's gain at or above `B0_RULE`
    /// gives `no_trained_head` true, below it false, with no oracle gain undefined.
    #[test]
    fn b0_rule_is_evaluated_open26() {
        let row = |c: &str, after: f64| EtsRow { after_bank: after, with_bank: after / 2.0, solved_arm: true, solved_cost_order: true, short_arm: false, short_cost_order: false, cluster: c.into() };
        let la = vec![("la_oracle".to_string(), 4), ("la_b0".to_string(), 4)];
        let rep = |o: f64, b0: f64| {
            let mut arms = BTreeMap::new();
            arms.insert("la_oracle_m4".to_string(), (0..4).map(|i| row(&format!("t{i}"), o)).collect::<Vec<_>>());
            arms.insert("la_b0_m4".to_string(), (0..4).map(|i| row(&format!("t{i}"), b0)).collect::<Vec<_>>());
            let g: BTreeMap<String, BTreeMap<String, Vec<EtsRow>>> = [("tier:N".to_string(), arms)].into_iter().collect();
            ets_report(&g, &la, 1, "x")["groups"]["tier:N"]["la_b0_m4_share_of_la_oracle_m4_gain"].clone()
        };
        assert_eq!(rep(-1.0, -0.9)["no_trained_head"], true);
        assert_eq!(rep(-1.0, -0.8)["no_trained_head"], true);
        assert_eq!(rep(-1.0, -0.5)["no_trained_head"], false);
        assert!(rep(0.5, -0.5)["no_trained_head"].is_null(), "no oracle gain: undefined");
    }

    /// OPEN 33 (sibling in the stepwise readout): an unknown `--arms` name is refused, on the
    /// command line and in the readout.
    #[test]
    fn unknown_arm_is_refused_open33() {
        let a: Vec<String> = ["x", "--arms", "pol_ws,serch_cost"].iter().map(|s| s.to_string()).collect();
        assert!(cfg_from_args(&a, std::path::Path::new("o")).unwrap_err().contains("serch_cost"));
        with_fixture(|fx| {
            let cfg = StepReadCfg { arms: vec!["pol_ws".into(), "a3".into()], ..fx_cfg() };
            assert!(readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &[], &[], &cfg).unwrap_err().contains("a3"));
        })
    }

    /// OPEN 34: reading a2 without the run's group files is refused (the beam's scale would fall
    /// back to the world's E norm), and a groups folder that gives no depth norms is refused.
    #[test]
    fn a2_without_groups_is_refused_open34() {
        let a: Vec<String> = ["x", "--arms", "pol_ws,a2"].iter().map(|s| s.to_string()).collect();
        assert!(cfg_from_args(&a, std::path::Path::new("o")).unwrap_err().contains("--groups"));
        let dir = std::env::temp_dir().join(format!("open34_groups_{}", std::process::id()));
        let missing: Vec<String> = ["x", "--arms", "a2", "--groups", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
        assert!(cfg_from_args(&missing, std::path::Path::new("o")).is_err(), "not a directory");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(cfg_from_args(&missing, std::path::Path::new("o")).is_ok());
        with_fixture(|fx| {
            let cfg = StepReadCfg { arms: vec!["a2".into()], la: Vec::new(), groups: Some(dir.clone()), ..fx_cfg() };
            let e = readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &[], &[], &cfg).unwrap_err();
            assert!(e.contains("depth norms are empty"), "{e}");
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// policy: the flag without the allowed training worlds' programs is refused (the leak flag
    /// would read none).
    #[test]
    fn flag_without_training_programs_is_refused() {
        with_fixture(|fx| {
            let cfg = StepReadCfg { arms: vec!["search_cost".into()], la: Vec::new(), train_programs: None, ..fx_cfg() };
            assert!(readout(fx.l, fx.lang, fx.lib, fx.ops, fx.env, fx.cases, fx.split, &[], &[], &cfg).unwrap_err().contains("training worlds' programs"));
        })
    }

    /// SE-10: a paired world without a cluster is refused, not given an empty key.
    #[test]
    fn paired_refuses_a_world_without_a_cluster_se10() {
        let m = |v: &[(&str, bool)]| v.iter().map(|(k, x)| (k.to_string(), *x)).collect::<BTreeMap<_, _>>();
        let a = m(&[("w1", true), ("w2", false)]);
        let cl = [("w1", "t1")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert!(paired(&a, &a, &cl).unwrap_err().contains("w2"));
    }
}
