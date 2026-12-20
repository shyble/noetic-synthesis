//! The stepwise policy's warm start and RL post-training. Proposing side only:
//! every reward is Noetic's verification; nothing the policy outputs enters admission.
//!
//! - **Worlds:** the split's allowed training worlds (`step_split`; Tier N worlds never), the
//!   validation slice only for evaluation and tuning; the held-out worlds are never read here.
//!   Each world's first `sets` example sets, a world per set (`step_env::World`).
//! - **Warm start:** each world's program linearised bottom-up (`step_env::linearise`, every prefix
//!   executed), teacher forcing on every decision: the mean negative log-probability of the token
//!   taken under the environment's mask; keep-best on the validation worlds' loss, early stop.
//!   With `class_rows`, also training classes (real and composed, training split, canonical
//!   template not a Tier N template) run on an allowed world's inputs as extra worlds.
//! - **RL:** per update, `batch` worlds from the curriculum stage (easy to hard by the program's
//!   nodes), `group` episodes each at temperature `temp`; reward 1 for a candidate verified on the
//!   shown and hidden pairs (filled results), less `len_coef` × (steps + fill holes) on successes
//!   only; optional partial credit on the hidden pairs only (above the best constant output,
//!   capped, first stage only, only in a group with no success); a success's reward divided by the number of
//!   the group's samples with its behaviour class; group-relative advantages (MeanOnly) and the
//!   policy-gradient loss with TokenMean; the exact KL to the warm start (`nn::rl::reference_kl`)
//!   at the sampling temperature with the same mask, coefficient `kl`. Logged per update: reward,
//!   successes, entropy, KL, distinct behaviours per 100 samples, the overfit count (shown pass,
//!   hidden fail). Every verified program is kept (`rl_verified.jsonl`) for the readout's bins and
//!   the Tier N template check. Validation success at K before RL and at every evaluation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::{ChaCha20Rng, ChaCha8Rng};
use serde_json::{json, Value as J};

use super::asm_read::nodes;
use super::ckpt;
use super::comp_readout::{beam_heads, to_value};
use super::dec_fill::run_lit;
use super::dec_readout::{class_id, copy_pool_src};
use super::derive::Canon;
use super::readout::Loaded;
use super::step_env::{finish, linearise, replay, Candidate, EnvCfg, Op, World};
use super::step_policy::{init_policy, logits, mask_tensor, rollout, Chooser, PolDims, Pos, Reads};
use super::step_split::Split;
use super::tasks::Pair;
use super::value::Val;
use super::worlds::Case;
use crate::nn::rl::{categorical_entropy, group_advantages, policy_gradient_loss, reference_kl, tempered_logits, token_log_probs, GroupNorm, TokenReduction};
use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups, VarMap};
use crate::disc::bank::Lang;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::tensor::{IntTensor, Tensor};

pub const FORMAT: &str = "noetic-wm-step-policy";

/// The action space's heads: the assembly beam's head set by name, in vocabulary order.
pub fn heads_of(l: &Loaded, lib: &Library) -> Vec<(String, usize)> {
    let mut h = beam_heads(l, lib);
    h.sort();
    h.into_iter().map(|(i, n)| (l.table.vocab.name(i).to_string(), n)).collect()
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StepCfg {
    pub env: EnvCfg,
    pub hidden: usize,
    pub sets: usize,
    /// Training-class rows per input type (int and str each up to this many).
    pub class_rows: usize,
    /// Leave out of training the worlds whose program holds a Tier N canonical template as a
    /// sub-tree (`step_flag::holds_tier_n_subtree`; counted in the data report either way).
    #[serde(default)]
    pub exclude_tier_n_subtrees: bool,
    pub lr: f64,
    pub ws_batch: usize,
    pub ws_steps: usize,
    pub eval_every: usize,
    pub patience: usize,
    pub minutes: f64,
    pub rl_updates: usize,
    pub batch: usize,
    pub group: usize,
    pub temp: f64,
    pub kl: f64,
    pub len_coef: f64,
    pub partial: bool,
    pub partial_cap: f64,
    /// Curriculum stages: the most program nodes per stage (the last stage takes every world).
    pub stages: Vec<usize>,
    pub stage_updates: usize,
    pub eval_k: usize,
    pub draw_factor: usize,
    pub mask_values: bool,
    pub cache_worlds: usize,
    pub seed: u64,
    /// Decoupled weight decay (AdamW) of the policy's training, both stages.
    #[serde(default)]
    pub wd: f64,
}

impl Default for StepCfg {
    fn default() -> Self {
        StepCfg { env: EnvCfg::default(), hidden: 256, sets: 1, class_rows: 0, exclude_tier_n_subtrees: false, lr: 3e-4, ws_batch: 16, ws_steps: 4000, eval_every: 200, patience: 8, minutes: 120.0,
                  rl_updates: 600, batch: 8, group: 16, temp: 1.0, kl: 0.02, len_coef: 0.01, partial: false, partial_cap: 0.3, stages: vec![5, 9], stage_updates: 150,
                  eval_k: 100, draw_factor: 8, mask_values: false, cache_worlds: 600, seed: 20261031, wd: 0.0 }
    }
}

impl StepCfg {
    /// The config without the budgets a resume may change (minutes, steps, updates).
    pub fn ident(&self) -> StepCfg {
        StepCfg { minutes: 0.0, ws_steps: 0, rl_updates: 0, ..self.clone() }
    }
    pub fn check(&self) -> Result<(), String> {
        if self.group == 0 || self.stage_updates == 0 || self.batch == 0 || self.ws_batch == 0 { return Err("group, batch, ws_batch and stage_updates must be at least 1".into()); }
        if self.cache_worlds < self.batch.max(self.ws_batch) { return Err(format!("cache_worlds {} below the batch ({})", self.cache_worlds, self.batch.max(self.ws_batch))); }
        let worst = 1.0 - self.len_coef * (2 * self.env.steps + 8) as f64;
        if self.partial && worst <= self.partial_cap { return Err(format!("a success's reward can fall to {worst:.3}, not above the partial credit cap {}", self.partial_cap)); }
        if !(0.0..=1.0).contains(&self.kl) { return Err("kl".into()); }
        Ok(())
    }
}

/// A world of the training side: its id, program and pairs.
#[derive(Clone, Debug)]
pub struct TrainWorld {
    pub id: String,
    pub source: String,
    pub program: String,
    pub shown: Vec<Pair>,
    pub hidden: Vec<Pair>,
    pub nodes: usize,
    pub val: bool,
}

/// The training side's worlds from the training manifest's cases: allowed worlds' first `sets`
/// sets (validation worlds marked); with `class_rows`, training classes on allowed worlds' inputs.
pub fn train_worlds(l: &Loaded, lib: &Library, cases: &[Case], split: &Split, cfg: &StepCfg) -> (Vec<TrainWorld>, J) {
    let mut out = Vec::new();
    let mut skipped: BTreeMap<&str, usize> = BTreeMap::new();
    let mut leaks: BTreeMap<&str, usize> = BTreeMap::new();
    let cn0 = Canon::new(lib);
    for c in cases {
        if !split.allowed.contains(&c.id) { *skipped.entry("not allowed by the split").or_default() += 1; continue; }
        let Some(p) = c.program.clone() else { *skipped.entry("no program").or_default() += 1; continue };
        if super::step_flag::holds_tier_n_subtree(&cn0, &p, &split.tier_n) {
            *leaks.entry("holding_a_tier_n_subtree").or_default() += 1;
            if cfg.exclude_tier_n_subtrees { *skipped.entry("holds a Tier N sub-tree").or_default() += 1; continue; }
        }
        let n = prefix::parse(&p).map(|x| nodes(&x)).unwrap_or(usize::MAX);
        for (si, (sh, hi)) in c.sets.iter().take(cfg.sets).enumerate() {
            out.push(TrainWorld { id: format!("{}#{si}", c.id), source: "world".into(), program: p.clone(), shown: sh.clone(), hidden: hi.clone(), nodes: n, val: split.validation.contains(&c.id) });
        }
    }
    let mut classes = 0usize;
    let mut class_drops: BTreeMap<&str, usize> = BTreeMap::new();
    if cfg.class_rows > 0 {
        let cn = Canon::new(lib);
        // the validation worlds' canonical templates: no class row of theirs trains
        let val_canon: HashSet<String> = out.iter().filter(|w| w.val).filter_map(|w| prefix::parse(&w.program).ok().and_then(|p| cn.text(&p))).collect();
        let pools: Vec<ClassPool> = ["int", "str"].iter().map(|ty| { let (lits, texts, _, _, srcs) = copy_pool_src(l, ty, 0, cfg.seed); ClassPool { ty: ty.to_string(), lits, texts, srcs } }).collect();
        let base: Vec<&TrainWorld> = out.iter().filter(|w| !w.val && w.source == "world").collect();
        let extra = class_rows(lib, split, &val_canon, &base, &pools, cfg.class_rows, &mut class_drops);
        classes = extra.len();
        out.extend(extra);
    }
    let j = json!({"worlds": out.iter().filter(|w| w.source == "world").count(), "validation": out.iter().filter(|w| w.val).count(), "class_rows": classes, "class_drops": class_drops, "skipped": skipped, "tier_n_subtree": leaks, "tier_n_subtree_excluded": cfg.exclude_tier_n_subtrees});
    (out, j)
}

/// One input type's training classes for class rows: programs, texts and sources, in the copy
/// pool's order.
pub struct ClassPool {
    pub ty: String,
    pub lits: Vec<Lit>,
    pub texts: Vec<String>,
    pub srcs: Vec<String>,
}

/// Class rows: training classes (real and composed) on training worlds' inputs, at most `cap` per
/// input type (one type filling its cap leaves the other its own share; O8c). A class whose
/// canonical template is a Tier N or a validation world's template, or that holds a Tier N
/// canonical sub-tree of at least `step_flag::LEAK_MIN` nodes, does not train.
pub fn class_rows(lib: &Library, split: &Split, val_canon: &HashSet<String>, base: &[&TrainWorld], pools: &[ClassPool], cap: usize, class_drops: &mut BTreeMap<&'static str, usize>) -> Vec<TrainWorld> {
    let cn = Canon::new(lib);
    let mut extra = Vec::new();
    for pool in pools {
        let ty = pool.ty.as_str();
        let hosts: Vec<&&TrainWorld> = base.iter().filter(|w| super::bank_train::set_types(&w.shown).is_some_and(|t| t.0.name() == ty)).collect();
        if hosts.is_empty() { continue; }
        let before = extra.len();
        for (i, (lit, t)) in pool.lits.iter().zip(&pool.texts).enumerate() {
            if extra.len() - before >= cap { break; }
            if !matches!(pool.srcs[i].as_str(), "real" | "composed") { continue; }
            let ct = cn.text(lit);
            if ct.as_ref().is_some_and(|x| split.tier_n.contains(x)) { *class_drops.entry("tier_n_template").or_default() += 1; continue; }
            if ct.as_ref().is_some_and(|x| val_canon.contains(x)) { *class_drops.entry("a validation world's template").or_default() += 1; continue; }
            // a class (composed included) holding a Tier N canonical sub-tree never trains (SE-5)
            if super::step_flag::holds_tier_n_subtree(&cn, t, &split.tier_n) { *class_drops.entry("holds a Tier N sub-tree").or_default() += 1; continue; }
            let h = hosts[i % hosts.len()];
            let xs: Vec<_> = h.shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
            let hx: Vec<_> = h.hidden.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
            let (ys, hy) = (run_lit(lib, lit, &xs), run_lit(lib, lit, &hx));
            if ys.iter().chain(&hy).any(|v| matches!(v, Val::Fail | Val::None | Val::List(_))) { *class_drops.entry("undefined or list output").or_default() += 1; continue; }
            if ys.iter().all(|v| *v == ys[0]) { *class_drops.entry("constant on the shown inputs").or_default() += 1; continue; }
            let pair = |a: &[Pair], b: Vec<Val>| a.iter().map(|p| p.0.clone()).zip(b).collect::<Vec<Pair>>();
            extra.push(TrainWorld { id: format!("class:{i}:{ty}@{}", h.id), source: pool.srcs[i].clone(), program: t.clone(), shown: pair(&h.shown, ys), hidden: pair(&h.hidden, hy), nodes: nodes(lit), val: false });
        }
    }
    extra
}

/// A training world's environment, its own program's canonical template left out of the bank as
/// on the held-out worlds (the same bank rule on both sides).
pub fn train_world<'a>(lang: &Lang, lib: &'a Library, ops: &'a [Op], env: EnvCfg, tw: &TrainWorld) -> Option<World<'a>> {
    let cn = Canon::new(lib);
    let own = prefix::parse(&tw.program).ok().and_then(|p| cn.text(&p));
    World::new(lang, lib, ops, env, &tw.shown, &tw.hidden, own.as_deref().map(|t| (&cn, t)))
}

/// Built worlds and their encoder reads, kept up to a number of worlds.
pub struct Cache<'a> {
    pub worlds: HashMap<usize, World<'a>>,
    reads: HashMap<usize, Reads<'a>>,
    order: Vec<usize>,
    cap: usize,
    /// Worlds of the batch in hand: never evicted until unpinned.
    pinned: HashSet<usize>,
    /// Worlds whose environment cannot be built (tried once).
    failed: HashSet<usize>,
}

impl<'a> Cache<'a> {
    pub fn new(cap: usize) -> Cache<'a> { Cache { worlds: HashMap::new(), reads: HashMap::new(), order: Vec::new(), cap, pinned: HashSet::new(), failed: HashSet::new() } }
    /// Keeps a world built elsewhere (the warm start's linearisation) while there is room.
    pub fn insert(&mut self, i: usize, w: World<'a>, r: Reads<'a>) {
        if self.order.len() >= self.cap || self.worlds.contains_key(&i) { return; }
        self.worlds.insert(i, w);
        self.reads.insert(i, r);
        self.order.push(i);
    }
    /// Bytes the cached reads hold.
    pub fn bytes(&self) -> usize { self.reads.values().map(|r| r.bytes()).sum() }
    pub fn pin(&mut self, ids: &[usize]) { self.pinned.extend(ids.iter().copied()); }
    pub fn unpin(&mut self) { self.pinned.clear(); }
    #[allow(clippy::too_many_arguments)]
    pub fn get(&mut self, i: usize, tw: &TrainWorld, l: &'a Loaded, lang: &Lang, lib: &'a Library, ops: &'a [Op], env: EnvCfg, pd: &PolDims, mask_values: bool) -> Option<(&World<'a>, &Reads<'a>)> {
        if self.worlds.contains_key(&i) {
            // refresh on a hit: the newest use is evicted last
            if let Some(k) = self.order.iter().position(|x| *x == i) { let x = self.order.remove(k); self.order.push(x); }
        } else {
            if self.failed.contains(&i) { return None; }
            let Some(w) = train_world(lang, lib, ops, env, tw) else { self.failed.insert(i); return None };
            let r = Reads::new(l, &w, pd, mask_values);
            if self.order.len() >= self.cap {
                // the oldest world not pinned by the batch in hand (the cache grows past its cap
                // only when every world is pinned)
                if let Some(k) = self.order.iter().position(|x| !self.pinned.contains(x)) {
                    let old = self.order.remove(k);
                    self.worlds.remove(&old);
                    self.reads.remove(&old);
                }
            }
            self.worlds.insert(i, w);
            self.reads.insert(i, r);
            self.order.push(i);
        }
        Some((&self.worlds[&i], &self.reads[&i]))
    }
}

/// The positions of an episode's tokens, re-read with `r` (teacher forcing rows).
pub fn positions(w: &World, r: &Reads, pd: &PolDims, toks: &[u32]) -> Vec<Pos> {
    let mut ep = super::step_env::Episode::new();
    let mut out = Vec::new();
    for &t in toks {
        if ep.end.is_some() { break; }
        let mut p = r.position(w, &ep, pd);
        p.token = t;
        out.push(p);
        if ep.step(w, t).is_err() { break; }
        if let Some(b) = ep.built.last() { r.prefetch(std::slice::from_ref(b)); }
    }
    out
}

/// One group of positions on one world for a loss.
pub struct Group<'p> {
    pub bank: Vec<f32>,
    pub n_bank: usize,
    pub pos: Vec<&'p Pos>,
    /// Per position weight (an advantage, or 1 for teacher forcing).
    pub w: Vec<f32>,
}

/// The logits `[1, 1, P, V]`, the additive mask, tokens and weights of groups.
fn stack(m: &VarMap, pd: &PolDims, gs: &[Group]) -> (Tensor, Tensor, IntTensor, Tensor) {
    let width = pd.layout.width();
    let mut lg = Vec::new();
    let mut mk = Vec::new();
    let (mut toks, mut ws) = (Vec::new(), Vec::new());
    for g in gs {
        lg.push(logits(m, pd, &g.bank, g.n_bank, &g.pos));
        mk.push(mask_tensor(&g.pos, width));
        toks.extend(g.pos.iter().map(|p| p.token as i64));
        ws.extend(g.w.iter().copied());
    }
    let p = toks.len();
    (Tensor::cat(lg, 1).reshape([1, 1, p, width]), Tensor::cat(mk, 1).reshape([1, 1, p, width]), IntTensor::from_data(toks, vec![1, 1, p]),
     Tensor::from_data(ws, vec![1, 1, p]).to(crate::tensor::default_device()))
}

/// Proposals of one world: episodes drawn in groups of `group` until `k` distinct candidates (by
/// their key) or `cap` episodes; every episode's candidate in draw order with the executions it
/// added (steps, fill and checks).
#[allow(clippy::too_many_arguments)]
pub fn propose(w: &World, r: Option<&Reads>, pd: &PolDims, who: Chooser, k: usize, cap: usize, group: usize, temp: f64, rng: &mut ChaCha20Rng, min_execs: usize) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let mut keys = HashSet::new();
    let mut charged: HashSet<String> = HashSet::new();
    let mut drawn = 0;
    let mut spent = 0usize;
    while (keys.len() < k || spent < min_execs) && drawn < cap {
        let n = group.min(cap - drawn);
        let ts = rollout(w, r, pd, who, n, temp, rng, false);
        drawn += n;
        // finish every episode, then charge each candidate in draw order for the executions its
        // steps, fill and checks touched first (a lockstep group's shared executions go to the
        // earliest candidate that needs them)
        let _ = w.take_touched();
        for t in ts {
            let mut c = finish(w, &t.ep, w.spent());
            let mut ks = t.keys;
            ks.extend(w.take_touched());
            c.execs = w.charge(&ks, &mut charged);
            spent += c.execs;
            if let Some(key) = &c.key { keys.insert(key.clone()); }
            out.push(c);
        }
    }
    out
}

/// The no-model search in cost order through the same environment: candidates in order with
/// their executions, until `k` distinct candidates and `min_execs` executions (or `cap` trees).
pub fn propose_cost(w: &World, k: usize, cap: usize, min_execs: usize) -> Vec<Candidate> {
    let trees = super::step_env::cost_order(w, cap);
    let mut out = Vec::new();
    let mut keys = HashSet::new();
    let mut spent = 0usize;
    for t in trees {
        if keys.len() >= k && spent >= min_execs { break; }
        let b0 = w.spent();
        let ep = replay(w, &t);
        let step = w.spent().total() - b0.total();
        let mut c = finish(w, &ep, w.spent());
        c.execs += step;
        let _ = w.take_touched();
        spent += c.execs;
        if let Some(key) = &c.key { keys.insert(key.clone()); }
        out.push(c);
    }
    out
}

/// The first `k` distinct candidates of a draw sequence (by key), with the executions to reach
/// them; and those within `budget` executions.
pub fn first_k(c: &[Candidate], k: usize) -> (Vec<&Candidate>, usize) {
    let mut keys = HashSet::new();
    let mut ex = 0;
    let mut out = Vec::new();
    for x in c {
        if keys.len() >= k { break; }
        ex += x.execs;
        if let Some(key) = &x.key { if keys.insert(key.clone()) { out.push(x); } }
    }
    (out, ex)
}

pub fn within(c: &[Candidate], budget: usize) -> (Vec<&Candidate>, usize) {
    let mut ex = 0;
    let mut keys = HashSet::new();
    let mut out = Vec::new();
    for x in c {
        if ex + x.execs > budget { break; }
        ex += x.execs;
        if let Some(key) = &x.key { if keys.insert(key.clone()) { out.push(x); } }
    }
    (out, ex)
}

/// Validation at K: per world, solved (filled), solved unfilled, overfit-only; and the totals.
#[allow(clippy::too_many_arguments)]
fn validate<'a>(m: &VarMap, pd: &PolDims, tws: &[TrainWorld], idx: &[usize], cache: &mut Cache<'a>, l: &'a Loaded, lang: &Lang, lib: &'a Library, ops: &'a [Op], cfg: &StepCfg, seed: u64) -> J {
    let (mut solved, mut unf, mut overfit, mut worlds, mut execs) = (0, 0, 0, 0, 0usize);
    for &i in idx {
        let mut rng = crate::rng::derive(seed, &format!("val:{}", tws[i].id));
        let Some((w0, r)) = cache.get(i, &tws[i], l, lang, lib, ops, cfg.env, pd, cfg.mask_values) else { continue };
        // a fresh copy: every validation counts its own executions
        let w = &w0.fresh();
        let c = propose(w, Some(r), pd, Chooser::Policy(m), cfg.eval_k, cfg.eval_k * cfg.draw_factor, cfg.group, cfg.temp, &mut rng, 0);
        let (ks, ex) = first_k(&c, cfg.eval_k);
        worlds += 1;
        execs += ex;
        let s = ks.iter().any(|x| x.solved());
        solved += usize::from(s);
        unf += usize::from(ks.iter().any(|x| x.solved_unfilled()));
        overfit += usize::from(!s && ks.iter().any(|x| x.overfit()));
    }
    json!({"worlds": worlds, "k": cfg.eval_k, "solved": solved, "solved_unfilled": unf, "overfit_only_worlds": overfit, "executions": execs})
}

fn header_json(pd: &PolDims, cfg: &StepCfg, ops: &[Op], split: &Split, l: &Loaded, stage: &str, extra: J) -> J {
    json!({"format": FORMAT, "dims": pd, "cfg": cfg, "stage": stage, "ops": ops.iter().map(|o| json!([o.name, o.args.len()])).collect::<Vec<_>>(),
           "split_sha256": split.sha256, "enc_step": l.header.step, "enc_dims": l.header.dims, "extra": extra,
           // The engine (rev and sampler stream version): a policy's sampled rollouts are reproduced
           // at its recorded engine.
           "engine": crate::engine_info::Engine::this_build(),
           "disclosures": {"proposing_side": "the policy orders and samples candidates; Noetic's execution and verification decide; no policy value enters admission",
                           "worlds": "allowed training worlds of the split only (Tier N excluded); validation worlds only evaluate; held-out worlds never read"}})
}

/// Moves a written staging directory into `dir`: the old directory renamed aside first, the
/// staging directory renamed in, the old one removed best-effort (no delete before the rename, so
/// a file a reader holds open does not fail the commit on hosts that refuse deleting it).
fn commit_dir(dir: &Path) -> Result<(), String> {
    let old = dir.with_extension("old");
    let _ = std::fs::remove_dir_all(&old);
    if dir.exists() { std::fs::rename(dir, &old).map_err(|e| format!("{}: {e}", dir.display()))?; }
    std::fs::rename(ckpt::staging(dir), dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

/// Writes a policy checkpoint into `dir` atomically (a staging directory renamed into place).
fn save(dir: &Path, m: &VarMap, h: &J) -> Result<(), String> {
    let st = ckpt::staging(dir);
    let _ = std::fs::remove_dir_all(&st);
    std::fs::create_dir_all(&st).map_err(|e| e.to_string())?;
    let recs = ckpt::write_bin(&st.join("policy.bin"), &ckpt::named(m))?;
    let mut h = h.clone();
    h["vars"] = json!(recs);
    std::fs::write(st.join("header.json"), serde_json::to_string_pretty(&h).unwrap()).map_err(|e| e.to_string())?;
    commit_dir(dir)
}

/// A run's resume state: the current vars, the kept-best vars, the optimiser's moments and the
/// loop state (step, keep-best and patience), written atomically to `dir`.
fn save_resume(dir: &Path, m: &VarMap, best: &VarMap, opt: &Adam, state: J) -> Result<(), String> {
    let st = ckpt::staging(dir);
    let _ = std::fs::remove_dir_all(&st);
    std::fs::create_dir_all(&st).map_err(|e| e.to_string())?;
    let rm = ckpt::write_bin(&st.join("policy.bin"), &ckpt::named(m))?;
    let rb = ckpt::write_bin(&st.join("best.bin"), &ckpt::named(best))?;
    let (mm, vv, t) = opt.state();
    let names: Vec<String> = (0..mm.len()).map(|i| format!("m{i}")).chain((0..vv.len()).map(|i| format!("v{i}"))).collect();
    let ts: Vec<(&str, &Tensor)> = names.iter().map(|n| n.as_str()).zip(mm.iter().chain(vv.iter())).collect();
    let ro = ckpt::write_bin(&st.join("opt.bin"), &ts)?;
    std::fs::write(st.join("state.json"), serde_json::to_string_pretty(&json!({"state": state, "t": t, "steps": opt.steps(), "n": mm.len(), "vars": rm, "best": rb, "opt": ro})).unwrap()).map_err(|e| e.to_string())?;
    commit_dir(dir)
}

struct Resume {
    m: VarMap,
    best: VarMap,
    mm: Vec<Tensor>,
    vv: Vec<Tensor>,
    t: u64,
    /// Adam's per-var step counts: those saved, or, in a resume state written before the per-var
    /// counts, the global count `t` for every var (`ckpt::adam_steps`).
    steps: Vec<u64>,
    state: J,
}

fn load_resume(dir: &Path) -> Result<Option<Resume>, String> {
    let Ok(text) = std::fs::read_to_string(dir.join("state.json")) else { return Ok(None) };
    let j: J = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let recs = |k: &str| -> Result<Vec<ckpt::TensorRec>, String> { serde_json::from_value(j[k].clone()).map_err(|e| e.to_string()) };
    let m = ckpt::varmap(ckpt::read_bin(&dir.join("policy.bin"), &recs("vars")?)?);
    let best = ckpt::varmap(ckpt::read_bin(&dir.join("best.bin"), &recs("best")?)?);
    let o = ckpt::read_bin(&dir.join("opt.bin"), &recs("opt")?)?;
    let n = j["n"].as_u64().unwrap_or(0) as usize;
    let (mm, vv): (Vec<_>, Vec<_>) = o.into_iter().map(|x| x.1).enumerate().partition(|(i, _)| *i < n);
    let t = j["t"].as_u64().unwrap_or(0);
    let saved: Option<Vec<u64>> = match j.get("steps") {
        None => None,
        Some(x) => Some(serde_json::from_value(x.clone()).map_err(|e| format!("{}: Adam step counts: {e}", dir.display()))?),
    };
    let names: Vec<String> = (0..n).map(|i| format!("m{i}")).collect();
    let steps = ckpt::adam_steps(&names, &names, saved.as_deref(), t)?;
    Ok(Some(Resume { m, best, mm: mm.into_iter().map(|x| x.1).collect(), vv: vv.into_iter().map(|x| x.1).collect(), t, steps, state: j["state"].clone() }))
}

/// A group's rewards, from Noetic's verdicts only: a success (shown and hidden
/// pairs pass, filled results) earns 1 less `len_coef` × (steps + fill holes), at least above the
/// partial-credit cap, divided by the number of the group's successes of its behaviour class;
/// with `partial` and no success in the group, a failure earns its hidden-pairs share above the
/// best constant output (`hidden`), capped; else 0.
pub fn rewards(cands: &[Candidate], cls: &[Option<String>], cfg: &StepCfg, partial: bool, hidden: &mut dyn FnMut(&Candidate) -> f64) -> Vec<f64> {
    let mut count: HashMap<&str, usize> = HashMap::new();
    for (c, k) in cands.iter().zip(cls) { if c.solved() { *count.entry(k.as_deref().unwrap_or("")).or_default() += 1; } }
    let none = count.is_empty();
    cands.iter().zip(cls).map(|(c, k)| {
        if c.solved() {
            let base = (1.0 - cfg.len_coef * (c.steps + c.holes) as f64).max(cfg.partial_cap + 1e-3);
            base / count[k.as_deref().unwrap_or("")] as f64
        } else if partial && none {
            hidden(c).clamp(0.0, cfg.partial_cap)
        } else { 0.0 }
    }).collect()
}

/// Keep-best on the validation slice: more worlds solved, then fewer executions; saved to `out/best`.
#[allow(clippy::too_many_arguments)]
fn keep_best(best: &mut Option<(usize, usize, usize)>, v: &J, u: usize, m: &VarMap, pd: &PolDims, cfg: &StepCfg, ops: &[Op], split: &Split, l: &Loaded, out: &Path, log: &mut Log, init_sha: &str) {
    let (s, e) = (v["solved"].as_u64().unwrap_or(0) as usize, v["executions"].as_u64().unwrap_or(u64::MAX) as usize);
    if best.is_none_or(|b| s > b.0 || (s == b.0 && e < b.1)) {
        *best = Some((s, e, u));
        let h = header_json(pd, cfg, ops, split, l, "rl", json!({"best_update": u, "validation_at_k": v, "init_policy_sha256": init_sha, "is_the_warm_start": u == 0}));
        if let Err(e) = save(&out.join("best"), m, &h) { log.line(json!({"event": "save_failed", "update": u, "error": e})); }
    }
}

/// A saved policy.
pub struct LoadedPolicy {
    pub dims: PolDims,
    pub cfg: StepCfg,
    pub vars: VarMap,
    pub header: J,
    /// The hash of the policy's tensors file (`policy.bin`): its identity in the lineage checks.
    pub bin_sha256: String,
    /// The directory the policy was read from (a run's `best/` or `policy/`, or the one named).
    pub loaded_from: String,
}

/// A saved policy: `dir` itself when it holds a header, else a run directory's one policy (`best/`,
/// the RL kept-best, or `policy/`, the final one). A run directory holding both is refused: name
/// the one to read (O4: no silent preference). `LoadedPolicy::loaded_from` says which was read.
pub fn load_policy(dir: &Path) -> Result<LoadedPolicy, String> {
    let (bdir, pdir) = (dir.join("best"), dir.join("policy"));
    let dir: &Path = if dir.join("header.json").exists() { dir } else {
        match (bdir.join("header.json").exists(), pdir.join("header.json").exists()) {
            (true, true) => return Err(format!("{}: holds both best/ and policy/; name the one to read", dir.display())),
            (true, false) => &bdir,
            (false, true) => &pdir,
            (false, false) => return Err(format!("{}: no policy (header.json, best/ or policy/)", dir.display())),
        }
    };
    let h: J = serde_json::from_str(&std::fs::read_to_string(dir.join("header.json")).map_err(|e| format!("{}: {e}", dir.display()))?).map_err(|e| e.to_string())?;
    if h["format"] != FORMAT { return Err(format!("{}: not a step policy", dir.display())); }
    let dims: PolDims = serde_json::from_value(h["dims"].clone()).map_err(|e| e.to_string())?;
    let cfg: StepCfg = serde_json::from_value(h["cfg"].clone()).map_err(|e| e.to_string())?;
    let recs: Vec<ckpt::TensorRec> = serde_json::from_value(h["vars"].clone()).map_err(|e| e.to_string())?;
    let vars = ckpt::varmap(ckpt::read_bin(&dir.join("policy.bin"), &recs)?);
    let bin_sha256 = super::store::file_sha(&dir.join("policy.bin"))?;
    Ok(LoadedPolicy { dims, cfg, vars, header: h, bin_sha256, loaded_from: dir.display().to_string() })
}

/// The RL policy's lineage (N6, O4, HARN-8): an RL stage; its recorded start, when the run recorded
/// it, is the warm-start policy `ws`; and its update is recorded and is not 0 (a kept-best at
/// update 0 is the warm start itself, never read as "pol_rl"). Returns the lineage record.
pub fn rl_lineage(rl: &LoadedPolicy, ws: Option<&LoadedPolicy>) -> Result<J, String> {
    if rl.header["stage"] != "rl" { return Err(format!("{}: not an RL policy (stage {})", rl.loaded_from, rl.header["stage"])); }
    let x = &rl.header["extra"];
    let update = ["best_update", "update", "updates"].iter().find_map(|k| x[*k].as_u64().map(|u| (*k, u)));
    let Some((kind, u)) = update else { return Err(format!("{}: the RL policy records no update", rl.loaded_from)) };
    if u == 0 || x["is_the_warm_start"] == true { return Err(format!("{}: the RL policy is at update 0 ({kind}): the warm start itself, refused as pol_rl", rl.loaded_from)); }
    let init = x["init_policy_sha256"].as_str();
    if let (Some(i), Some(w)) = (init, ws) { if i != w.bin_sha256 { return Err("--rl did not start from the --ws policy".into()); } }
    Ok(json!({"policy_sha256": rl.bin_sha256, "loaded_from": rl.loaded_from, "stage": rl.header["stage"], kind: u,
              "start_is_ws": init.map(|i| ws.is_some_and(|w| w.bin_sha256 == i)), "start_recorded": init.is_some()}))
}

/// The policy's operators must be the action space's (by name and arity, in order).
/// The policy was trained on this encoder: its recorded encoder step and dimensions are `l`'s.
pub fn check_encoder(p: &LoadedPolicy, l: &Loaded) -> Result<(), String> {
    if p.header["enc_step"].as_u64() != Some(l.header.step) || p.header["enc_dims"] != serde_json::to_value(l.header.dims).unwrap_or(J::Null) {
        return Err(format!("the policy was trained on another encoder (step {} against {})", p.header["enc_step"], l.header.step));
    }
    Ok(())
}

pub fn check_ops(p: &LoadedPolicy, ops: &[Op]) -> Result<(), String> {
    let want: Vec<J> = ops.iter().map(|o| json!([o.name, o.args.len()])).collect();
    if p.header["ops"].as_array() != Some(&want) {
        let have = p.header["ops"].as_array().cloned().unwrap_or_default();
        let first = have.iter().zip(&want).position(|(a, b)| a != b);
        return Err(format!("the policy's operators differ from this encoder's action space ({} against {}, first difference at {first:?}: {:?} against {:?})", have.len(), want.len(),
                           first.and_then(|i| have.get(i)), first.and_then(|i| want.get(i))));
    }
    Ok(())
}

struct Log(std::fs::File);
impl Log {
    fn line(&mut self, v: J) { let _ = writeln!(self.0, "{v}"); eprintln!("{v}"); }
}

fn open_log(out: &Path, name: &str) -> Result<Log, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    Ok(Log(std::fs::OpenOptions::new().create(true).append(true).open(out.join(name)).map_err(|e| e.to_string())?))
}

/// The warm start: linearised rows, teacher forcing, keep-best on validation loss. Writes
/// `out/` (policy/ with header.json and policy.bin, warm.jsonl, linearise.json, resume/: the
/// vars, keep-best vars, optimiser moments, step and patience, saved at every evaluation; a run
/// in a directory with resume/ continues from it, its draws reseeded from the step).
#[allow(clippy::too_many_arguments)]
pub fn warm_start<'a>(l: &'a Loaded, lang: &Lang, lib: &'a Library, ops: &'a [Op], tws: &[TrainWorld], split: &Split, out: &Path, cfg: &StepCfg, data: J) -> Result<J, String> {
    cfg.check()?;
    let t0 = Instant::now();
    let mut log = open_log(out, "warm.jsonl")?;
    let pd = PolDims { d: l.header.dims.d, hidden: cfg.hidden, layout: cfg.env.layout(ops.len()), a_max: ops.iter().map(|o| o.args.len()).max().unwrap_or(1).max(1) };
    let mut cache: Cache<'a> = Cache::new(cfg.cache_worlds);
    // linearise every world's program (the worlds and their reads kept while the cache has room)
    let mut rows: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_src: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    for (i, tw) in tws.iter().enumerate() {
        let Some(w) = train_world(lang, lib, ops, cfg.env, tw) else { *why.entry("world types".into()).or_default() += 1; continue };
        let r = prefix::parse(&tw.program).map_err(|e| e).and_then(|p| linearise(&w, &p));
        let e = by_src.entry(tw.source.clone()).or_default();
        e[1] += 1;
        match r {
            Ok(ep) => {
                e[0] += 1;
                rows.push((i, ep.tokens));
                // keep the world (a fresh copy: the linearisation's executions are not counted) and
                // its reads, while the cache has room
                let wf = w.fresh();
                let rd = Reads::new(l, &wf, &pd, cfg.mask_values);
                cache.insert(i, wf, rd);
            }
            Err(x) => { *why.entry(x.split(':').next().unwrap_or("").chars().take(60).collect()).or_default() += 1; }
        }
        if (i + 1) % 100 == 0 { log.line(json!({"event": "linearise", "worlds": i + 1, "rows": rows.len(), "cached_mb": cache.bytes() / (1 << 20), "elapsed_s": t0.elapsed().as_secs_f64()})); }
    }
    let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
    for r in &rows { *hist.entry(r.1.len()).or_default() += 1; }
    let lin = json!({"rows": rows.len(), "by_source": by_src, "refused": why, "tokens_hist": hist});
    std::fs::write(out.join("linearise.json"), serde_json::to_string_pretty(&lin).unwrap()).map_err(|e| e.to_string())?;
    log.line(json!({"event": "linearised", "summary": lin}));
    let (tr, va): (Vec<&(usize, Vec<u32>)>, Vec<&(usize, Vec<u32>)>) = rows.iter().partition(|r| !tws[r.0].val);
    if tr.is_empty() { return Err("no training rows".into()); }
    let mut m = init_policy(&pd, cfg.seed);
    let mut opt = Adam::new(AdamConfig { lr: cfg.lr, decoupled_decay: cfg.wd, ..AdamConfig::default() }, ParamGroups::new(&m), &m);
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let loss_of = |m: &VarMap, batch: &[&(usize, Vec<u32>)], cache: &mut Cache<'a>| -> Option<Tensor> {
        let mut held: Vec<(usize, Vec<Pos>)> = Vec::new();
        for (i, toks) in batch.iter().map(|x| (x.0, &x.1)) {
            let (w, r) = cache.get(i, &tws[i], l, lang, lib, ops, cfg.env, &pd, cfg.mask_values)?;
            held.push((i, positions(w, r, &pd, toks)));
        }
        let gs: Vec<Group> = held.iter().map(|(i, ps)| { let r = &cache.reads[i]; Group { bank: r.bank_full(), n_bank: cache.worlds[i].bank.len(), pos: ps.iter().collect(), w: vec![1.0; ps.len()] } }).collect();
        let (lg, mk, tk, ws) = stack(m, &pd, &gs);
        let lp = token_log_probs(tempered_logits(lg, 1.0, Some(&mk)), &tk);
        Some(policy_gradient_loss(lp, &ws, None, TokenReduction::TokenMean))
    };
    let eval = |m: &VarMap, cache: &mut Cache<'a>| -> f64 {
        let (mut s, mut n) = (0.0, 0usize);
        for ch in va.chunks(cfg.ws_batch.max(1)) {
            cache.pin(&ch.iter().map(|x| x.0).collect::<Vec<_>>());
            let r = loss_of(m, ch, cache);
            cache.unpin();
            if let Some(x) = r { s += x.untracked().to_vec_f64()[0] * ch.len() as f64; n += ch.len(); }
        }
        if n == 0 { f64::NAN } else { s / n as f64 }
    };
    let mut best: Option<(f64, usize, usize)> = None;
    let mut best_m = m.clone();
    let mut stop = "steps";
    let mut step = 0;
    let rdir = out.join("resume");
    let ident = super::build::sha_hex(serde_json::to_string(&json!({"cfg": cfg.ident(), "worlds": tws.iter().map(|w| &w.id).collect::<Vec<_>>(), "split": split.sha256})).unwrap().as_bytes());
    if let Some(r) = load_resume(&rdir)? {
        if r.state["ident"].as_str().is_some_and(|x| x != ident) { return Err("resume/ belongs to another run (config or worlds differ)".into()); }
        m = r.m;
        best_m = r.best;
        ckpt::restore_adam(&mut opt, r.mm, r.vv, r.t, r.steps)?;
        step = r.state["step"].as_u64().unwrap_or(0) as usize;
        best = serde_json::from_value(r.state["best"].clone()).ok();
        rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ step as u64);
        log.line(json!({"event": "resumed", "step": step, "best": best}));
    }
    while step < cfg.ws_steps {
        if t0.elapsed().as_secs_f64() > cfg.minutes * 60.0 { stop = "minutes"; break; }
        if out.join("STOP").exists() { stop = "stop_file"; let _ = std::fs::remove_file(out.join("STOP")); break; }
        let b: Vec<&(usize, Vec<u32>)> = (0..cfg.ws_batch).map(|_| tr[rng.gen_range(0..tr.len())]).collect();
        cache.pin(&b.iter().map(|x| x.0).collect::<Vec<_>>());
        let lifted = m.lifted();
        let lo = loss_of(&lifted, &b, &mut cache);
        cache.unpin();
        let Some(loss) = lo else { step += 1; continue };
        let lv = loss.clone().untracked().to_vec_f64()[0];
        let g = loss.sum().backward();
        opt.step(&mut m, lifted.grads(&g), ((step + 1) as f64 / 100.0).min(1.0));
        step += 1;
        let scheduled = step % cfg.eval_every == 0;
        if scheduled || step == cfg.ws_steps {
            let vl = if va.is_empty() { lv } else { eval(&m, &mut cache) };
            // a non-finite loss is never better; patience counts scheduled evaluations only
            let better = vl.is_finite() && best.is_none_or(|b| vl < b.0);
            if better { best = Some((vl, step, 0)); best_m = m.clone(); } else if scheduled { if let Some(x) = best.as_mut() { x.2 += 1; } }
            log.line(json!({"event": "eval", "step": step, "train_loss": lv, "val_loss": vl, "best": best, "elapsed_s": t0.elapsed().as_secs_f64()}));
            if let Err(e) = save_resume(&rdir, &m, &best_m, &opt, json!({"ident": ident, "step": step, "best": best})) { log.line(json!({"event": "save_failed", "step": step, "error": e})); }
            if best.is_some_and(|b| b.2 >= cfg.patience) { stop = "early_stop"; break; }
        }
    }
    if step % cfg.eval_every != 0 {
        if let Err(e) = save_resume(&rdir, &m, &best_m, &opt, json!({"ident": ident, "step": step, "best": best})) { log.line(json!({"event": "save_failed", "step": step, "error": e})); }
    }
    let val_idx: Vec<usize> = (0..tws.len()).filter(|&i| tws[i].val && tws[i].source == "world").collect();
    let val_k = validate(&best_m, &pd, tws, &val_idx, &mut cache, l, lang, lib, ops, cfg, cfg.seed ^ 0x77);
    log.line(json!({"event": "validation_at_k", "warm_start": val_k}));
    let h = header_json(&pd, cfg, ops, split, l, "warm", json!({"steps": step, "stop": stop, "best": best, "linearise": lin, "data": data, "validation_at_k": val_k, "secs": t0.elapsed().as_secs_f64()}));
    save(&out.join("policy"), &best_m, &h)?;
    Ok(h)
}

/// RL post-training from the warm start `init` (its reference stays frozen). Writes `out/`
/// (policy/ of the last update, rl.jsonl, rl_verified.jsonl, ckpt_NNNNN/ and resume/ at every
/// evaluation; a run in a directory with resume/ continues from it, draws reseeded).
#[allow(clippy::too_many_arguments)]
pub fn rl<'a>(l: &'a Loaded, lang: &Lang, lib: &'a Library, ops: &'a [Op], tws: &[TrainWorld], split: &Split, init: &LoadedPolicy, out: &Path, cfg: &StepCfg, data: J) -> Result<J, String> {
    cfg.check()?;
    check_ops(init, ops)?;
    if init.header["split_sha256"].as_str() != Some(split.sha256.as_str()) { return Err("the warm start was trained on another split".into()); }
    check_encoder(init, l)?;
    let t0 = Instant::now();
    let pd = init.dims;
    let reference = init.vars.clone();
    let mut m = init.vars.clone();
    let mut opt = Adam::new(AdamConfig { lr: cfg.lr, decoupled_decay: cfg.wd, ..AdamConfig::default() }, ParamGroups::new(&m), &m);
    let mut log = open_log(out, "rl.jsonl")?;
    let mut vlog = open_log(out, "rl_verified.jsonl")?;
    let mut cache: Cache<'a> = Cache::new(cfg.cache_worlds);
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x5151);
    let mut srng = crate::rng::derive(cfg.seed, "rl-sampling");
    let train_idx: Vec<usize> = (0..tws.len()).filter(|&i| !tws[i].val && tws[i].source == "world").collect();
    let val_idx: Vec<usize> = (0..tws.len()).filter(|&i| tws[i].val && tws[i].source == "world").collect();
    let stage_pool = |s: usize| -> Vec<usize> {
        match cfg.stages.get(s) { Some(&mx) => train_idx.iter().copied().filter(|&i| tws[i].nodes <= mx).collect(), None => train_idx.clone() }
    };
    let n_stages = cfg.stages.len() + 1;
    let rdir = out.join("resume");
    // a resume must continue the same run: the warm start, the config and the worlds
    let ident = super::build::sha_hex(serde_json::to_string(&json!({"init": init.header["extra"], "init_split": init.header["split_sha256"], "cfg": cfg.ident(), "worlds": tws.iter().map(|w| &w.id).collect::<Vec<_>>()})).unwrap().as_bytes());
    let mut evals: Vec<J>;
    let (mut tot_overfit, mut tot_samples, mut tot_success) = (0usize, 0usize, 0usize);
    let mut verified: BTreeSet<(String, String)> = BTreeSet::new();
    let mut stop = "updates";
    let mut u = 0;
    let mut last_val = 0;
    // keep-best on the validation slice: (solved, executions, update)
    let mut best_rl: Option<(usize, usize, usize)> = None;
    if let Some(r) = load_resume(&rdir)? {
        if r.state["ident"].as_str().is_some_and(|x| x != ident) { return Err("resume/ belongs to another run (warm start, config or worlds differ)".into()); }
        best_rl = serde_json::from_value(r.state["best"].clone()).ok();
        m = r.m;
        ckpt::restore_adam(&mut opt, r.mm, r.vv, r.t, r.steps)?;
        u = r.state["update"].as_u64().unwrap_or(0) as usize;
        last_val = u;
        evals = r.state["evals"].as_array().cloned().unwrap_or_default();
        let g = |k: &str| r.state["totals"][k].as_u64().unwrap_or(0) as usize;
        (tot_overfit, tot_samples, tot_success) = (g("overfit"), g("samples"), g("successes"));
        if let Ok(f) = std::fs::File::open(out.join("rl_verified.jsonl")) {
            use std::io::BufRead as _;
            for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<J>(&line) { if let (Some(w), Some(p)) = (v["world"].as_str(), v["program"].as_str()) { verified.insert((w.into(), p.into())); } }
            }
        }
        rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x5151 ^ u as u64);
        srng = crate::rng::derive(cfg.seed ^ u as u64, "rl-sampling");
        log.line(json!({"event": "resumed", "update": u}));
    } else {
        let before = validate(&m, &pd, tws, &val_idx, &mut cache, l, lang, lib, ops, cfg, cfg.seed ^ 0x77);
        log.line(json!({"event": "validation_before_rl", "validation_at_k": before}));
        keep_best(&mut best_rl, &before, 0, &m, &pd, cfg, ops, split, l, out, &mut log, &init.bin_sha256);
        evals = vec![json!({"update": 0, "validation_at_k": before})];
    }
    while u < cfg.rl_updates {
        if t0.elapsed().as_secs_f64() > cfg.minutes * 60.0 { stop = "minutes"; break; }
        if out.join("STOP").exists() { stop = "stop_file"; let _ = std::fs::remove_file(out.join("STOP")); break; }
        let stage = (u / cfg.stage_updates.max(1)).min(n_stages - 1);
        let mut pool = stage_pool(stage);
        if pool.is_empty() { pool = train_idx.clone(); }
        pool.shuffle(&mut rng);
        let picks: Vec<usize> = pool.into_iter().take(cfg.batch).collect();
        cache.pin(&picks);
        // rollouts, rewards (Noetic's verification only)
        let mut groups: Vec<(usize, Vec<Pos>, Vec<f32>)> = Vec::new();
        let (mut rsum, mut succ, mut ovf, mut nsamp) = (0.0, 0usize, 0usize, 0usize);
        let mut classes_seen: HashSet<String> = HashSet::new();
        for &i in &picks {
            let Some((w, r)) = cache.get(i, &tws[i], l, lang, lib, ops, cfg.env, &pd, cfg.mask_values) else { continue };
            let ts = rollout(w, Some(r), &pd, Chooser::Policy(&m), cfg.group, cfg.temp, &mut srng, true);
            let cands: Vec<Candidate> = ts.iter().map(|t| finish(w, &t.ep, w.spent())).collect();
            let cls: Vec<Option<String>> = cands.iter().map(|c| c.program.as_ref().map(|p| class_id(lib, p, &[w.ty_in], w.ty_out).unwrap_or_else(|| prefix::to_prefix(p).unwrap_or_default()))).collect();
            for (c, k) in cands.iter().zip(&cls) {
                nsamp += 1;
                if let Some(k) = k { classes_seen.insert(k.clone()); }
                ovf += usize::from(c.overfit());
                if c.solved() {
                    succ += 1;
                    let t = prefix::to_prefix(c.program.as_ref().unwrap()).unwrap_or_default();
                    if verified.insert((tws[i].id.clone(), t.clone())) {
                        vlog.line(json!({"world": tws[i].id, "program": t, "class": k, "update": u, "steps": c.steps, "holes": c.holes}));
                    }
                }
            }
            let partial_on = cfg.partial && stage == 0;
            let rew = rewards(&cands, &cls, cfg, partial_on, &mut |c: &Candidate| c.program.as_ref().map_or(0.0, |p| w.hidden_share(p)));
            rsum += rew.iter().sum::<f64>();
            let adv = group_advantages(&rew, rew.len(), GroupNorm::MeanOnly).map_err(|e| format!("world {}: the group advantages: {}", tws[i].id, e.message()))?;
            let mut ps = Vec::new();
            let mut aw = Vec::new();
            for (t, a) in ts.into_iter().zip(adv) {
                aw.extend(std::iter::repeat(a as f32).take(t.pos.len()));
                ps.extend(t.pos);
            }
            groups.push((i, ps, aw));
        }
        if groups.is_empty() { cache.unpin(); u += 1; continue; }
        let gs: Vec<Group> = groups.iter().map(|(i, ps, aw)| Group { bank: cache.reads[i].bank_full(), n_bank: cache.worlds[i].bank.len(), pos: ps.iter().collect(), w: aw.clone() }).collect();
        let lifted = m.lifted();
        let (lg, mk, tk, ws) = stack(&lifted, &pd, &gs);
        let (rlg, _, _, _) = stack(&reference, &pd, &gs);
        let rlg = rlg.untracked();
        let lp = token_log_probs(tempered_logits(lg.clone(), cfg.temp, Some(&mk)), &tk);
        let pg = policy_gradient_loss(lp, &ws, None, TokenReduction::TokenMean);
        let kl = reference_kl(lg.clone(), &rlg, cfg.temp, Some(&mk), None, TokenReduction::TokenMean);
        let ent = categorical_entropy(tempered_logits(lg.untracked(), cfg.temp, Some(&mk)), None, TokenReduction::TokenMean).to_vec_f64()[0];
        let klv = kl.clone().untracked().to_vec_f64()[0];
        let pgv = pg.clone().untracked().to_vec_f64()[0];
        if !(pgv.is_finite() && klv.is_finite()) {
            log.line(json!({"event": "skipped_update", "update": u + 1, "pg_loss": pgv, "kl": klv}));
            drop(gs);
            cache.unpin();
            u += 1;
            continue;
        }
        let loss = pg + kl.mul_scalar(cfg.kl);
        let g = loss.sum().backward();
        opt.step(&mut m, lifted.grads(&g), 1.0);
        drop(gs);
        cache.unpin();
        u += 1;
        tot_overfit += ovf;
        tot_samples += nsamp;
        tot_success += succ;
        log.line(json!({"event": "update", "update": u, "stage": stage, "worlds": groups.len(), "samples": nsamp, "mean_reward": rsum / nsamp.max(1) as f64, "successes": succ,
                        "overfit": ovf, "distinct_behaviours_per_100": 100.0 * classes_seen.len() as f64 / nsamp.max(1) as f64, "entropy": ent, "kl": klv, "pg_loss": pgv, "elapsed_s": t0.elapsed().as_secs_f64()}));
        if u % cfg.eval_every == 0 || u == cfg.rl_updates {
            let v = validate(&m, &pd, tws, &val_idx, &mut cache, l, lang, lib, ops, cfg, cfg.seed ^ 0x77);
            keep_best(&mut best_rl, &v, u, &m, &pd, cfg, ops, split, l, out, &mut log, &init.bin_sha256);
            log.line(json!({"event": "validation", "update": u, "validation_at_k": v, "best": best_rl}));
            evals.push(json!({"update": u, "validation_at_k": v}));
            last_val = u;
            let h = header_json(&pd, cfg, ops, split, l, "rl", json!({"update": u, "init_policy_sha256": init.bin_sha256}));
            if let Err(e) = save(&out.join(format!("ckpt_{u:05}")), &m, &h) { log.line(json!({"event": "save_failed", "update": u, "error": e})); }
            if let Err(e) = save_resume(&rdir, &m, &reference, &opt, json!({"ident": ident, "update": u, "evals": evals, "best": best_rl, "totals": {"overfit": tot_overfit, "samples": tot_samples, "successes": tot_success}})) { log.line(json!({"event": "save_failed", "update": u, "error": e})); }
        }
    }
    // a validation on exit (STOP, time or updates) when the last one was earlier
    if last_val != u {
        let v = validate(&m, &pd, tws, &val_idx, &mut cache, l, lang, lib, ops, cfg, cfg.seed ^ 0x77);
        keep_best(&mut best_rl, &v, u, &m, &pd, cfg, ops, split, l, out, &mut log, &init.bin_sha256);
        log.line(json!({"event": "validation", "update": u, "validation_at_k": v, "best": best_rl, "on_exit": true}));
        evals.push(json!({"update": u, "validation_at_k": v, "on_exit": true}));
        if let Err(e) = save_resume(&rdir, &m, &reference, &opt, json!({"ident": ident, "update": u, "evals": evals, "best": best_rl, "totals": {"overfit": tot_overfit, "samples": tot_samples, "successes": tot_success}})) { log.line(json!({"event": "save_failed", "update": u, "error": e})); }
    }
    let h = header_json(&pd, cfg, ops, split, l, "rl", json!({"updates": u, "stop": stop, "init": init.header["extra"].clone(), "init_policy_sha256": init.bin_sha256, "data": data, "evals": evals,
        "best": best_rl, "totals": {"samples": tot_samples, "successes": tot_success, "overfit": tot_overfit, "verified_programs": verified.len()}, "secs": t0.elapsed().as_secs_f64()}));
    save(&out.join("policy"), &m, &h)?;
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adam's per-var step counts survive the resume state (EN-3); a resume state written before
    /// the per-var counts (no "steps") gives every var the global count.
    #[test]
    fn resume_state_keeps_adam_per_var_steps_en3() {
        let mut vm = VarMap::new();
        vm.insert("a".to_string(), Tensor::from_data(vec![1.0, 2.0], vec![2])).unwrap();
        vm.insert("b".to_string(), Tensor::from_data(vec![3.0], vec![1])).unwrap();
        let mut opt = Adam::new(AdamConfig::default(), ParamGroups::new(&vm), &vm);
        let (m, v, _) = opt.state();
        let (m, v) = (m.to_vec(), v.to_vec());
        opt.try_set_state(m, v, 6, vec![6, 2]).unwrap();
        let dir = std::env::temp_dir().join(format!("wm_step_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        save_resume(&dir, &vm, &vm, &opt, json!({"step": 6})).unwrap();
        let r = load_resume(&dir).unwrap().unwrap();
        assert_eq!((r.t, r.steps.clone()), (6, vec![6, 2]));
        let mut back = Adam::new(AdamConfig::default(), ParamGroups::new(&vm), &vm);
        ckpt::restore_adam(&mut back, r.mm, r.vv, r.t, r.steps).unwrap();
        assert_eq!(back.steps(), &[6, 2]);
        let p = dir.join("state.json");
        let mut j: J = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        j.as_object_mut().unwrap().remove("steps");
        std::fs::write(&p, j.to_string()).unwrap();
        assert_eq!(load_resume(&dir).unwrap().unwrap().steps, vec![6, 6]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// N6: a policy is read only on the encoder it was trained on (step and dimensions), and RL
    /// refuses a warm start of another encoder before it writes anything; the readout's RL
    /// lineage refuses a start other than --ws and a policy at update 0 (O4).
    #[test]
    fn check_encoder_and_the_refused_rl_start_n6() {
        super::super::step_readout::tests::with_fixture(|fx| {
            assert!(check_encoder(fx.pol, fx.l).is_ok());
            let copy = |h: J, sha: &str| LoadedPolicy { dims: fx.pol.dims, cfg: fx.pol.cfg.clone(), vars: fx.pol.vars.clone(), header: h, bin_sha256: sha.into(), loaded_from: "t".into() };
            let mut h = fx.pol.header.clone();
            h["enc_step"] = json!(2);
            let other_step = copy(h, "y");
            assert!(check_encoder(&other_step, fx.l).is_err());
            let mut h = fx.pol.header.clone();
            h["enc_dims"]["d"] = json!(32);
            assert!(check_encoder(&copy(h, "y"), fx.l).is_err(), "other dimensions");
            let out = std::env::temp_dir().join(format!("n6_rl_{}", std::process::id()));
            let e = rl(fx.l, fx.lang, fx.lib, fx.ops, &[], fx.split, &other_step, &out, &fx.pol.cfg, J::Null).err().unwrap();
            assert!(e.contains("another encoder"), "{e}");
            assert!(!out.exists(), "refused before writing");
            // the RL lineage: from --ws, at update 3, accepted; from another start, or at update 0, refused
            let rl_h = |extra: J| { let mut h = fx.pol.header.clone(); h["stage"] = json!("rl"); h["extra"] = extra; h };
            let ok = copy(rl_h(json!({"best_update": 3, "init_policy_sha256": "x", "is_the_warm_start": false})), "r");
            assert_eq!(rl_lineage(&ok, Some(fx.pol)).unwrap()["start_is_ws"], true);
            assert!(rl_lineage(&copy(rl_h(json!({"best_update": 3, "init_policy_sha256": "z"})), "r"), Some(fx.pol)).is_err(), "another start");
            assert!(rl_lineage(&copy(rl_h(json!({"best_update": 0, "init_policy_sha256": "x", "is_the_warm_start": true})), "r"), Some(fx.pol)).is_err(), "update 0");
            assert!(rl_lineage(&copy(rl_h(json!({"updates": 0, "init_policy_sha256": "x"})), "r"), Some(fx.pol)).is_err(), "a final policy of no update");
            assert!(rl_lineage(&copy(rl_h(json!({"init_policy_sha256": "x"})), "r"), Some(fx.pol)).is_err(), "no update recorded");
            assert!(rl_lineage(fx.pol, Some(fx.pol)).is_err(), "a warm-start policy as pol_rl");
        })
    }

    /// A saved policy's header records the engine it was trained with: its rev and its sampler
    /// stream version (engine 0.10.0: version 2), so its sampled rollouts are reproduced at that engine.
    #[test]
    fn a_policy_header_records_the_engine_and_its_sampler_stream() {
        super::super::step_readout::tests::with_fixture(|fx| {
            let h = header_json(&fx.pd, &fx.pol.cfg, fx.ops, fx.split, fx.l, "warm", J::Null);
            let e = &h["engine"];
            let b = crate::engine_info::Engine::this_build();
            assert_eq!(e["rev"], json!(b.rev), "{e}");
            assert_eq!(e["sampler_stream"], json!(crate::rng::SAMPLER_STREAM_VERSION), "{e}");
        })
    }

    /// O4 (SE-10): a run directory holding both best/ and policy/ is refused; one of them, or a
    /// policy directory itself, loads and says which it was.
    #[test]
    fn load_policy_refuses_an_ambiguous_run_directory_o4() {
        let d = std::env::temp_dir().join(format!("o4_pol_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for sub in ["best", "policy"] { std::fs::create_dir_all(d.join(sub)).unwrap(); std::fs::write(d.join(sub).join("header.json"), "{}").unwrap(); }
        let e = load_policy(&d).err().unwrap();
        assert!(e.contains("both best/ and policy/"), "{e}");
        std::fs::remove_dir_all(d.join("best")).unwrap();
        // the remaining one is read (its header is not a policy's here: the refusal names it)
        let e = load_policy(&d).err().unwrap();
        assert!(e.contains("policy") && e.contains("not a step policy"), "{e}");
        std::fs::remove_dir_all(d.join("policy")).unwrap();
        assert!(load_policy(&d).err().unwrap().contains("no policy"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// SE-5: a class row (composed included) holding a Tier N canonical sub-tree never trains;
    /// one that does not hold it does.
    #[test]
    fn class_rows_holding_a_tier_n_subtree_never_train_se5() {
        let lib = Library::empty();
        let cn = Canon::new(&lib);
        let sh: Vec<Pair> = (1..=6).map(|x| (vec![Val::Int(x)], Val::Int(x))).collect();
        let host = TrainWorld { id: "wi".into(), source: "world".into(), program: "h0".into(), shown: sh.clone(), hidden: sh, nodes: 1, val: false };
        let ps = ["(neg (add (mul h0 h0) 3))", "(neg (add h0 h0))"];
        let pool = ClassPool { ty: "int".into(), lits: ps.iter().map(|p| prefix::parse(p).unwrap()).collect(), texts: ps.iter().map(|p| p.to_string()).collect(), srcs: vec!["composed".into(), "real".into()] };
        let tier_n: BTreeSet<String> = [cn.text(&prefix::parse("(add (mul h0 h0) 9)").unwrap()).unwrap()].into_iter().collect();
        let split = Split { sha256: "x".into(), tier_n, tier_t: Default::default(), heldout: Default::default(), allowed: Default::default(), validation: Default::default(), json: J::Null };
        let mut drops = BTreeMap::new();
        let rows = class_rows(&lib, &split, &HashSet::new(), &[&host], &[pool], 10, &mut drops);
        assert_eq!(rows.iter().map(|r| r.program.as_str()).collect::<Vec<_>>(), ["(neg (add h0 h0))"]);
        assert_eq!(drops.get("holds a Tier N sub-tree"), Some(&1));
    }

    /// O8c: the class-row cap is per input type: int classes filling their cap leave str classes
    /// their own share.
    #[test]
    fn class_rows_cap_is_per_input_type_o8c() {
        let lib = Library::empty();
        let w = |id: &str, sh: Vec<Pair>| TrainWorld { id: id.into(), source: "world".into(), program: "h0".into(), shown: sh.clone(), hidden: sh, nodes: 1, val: false };
        let wi = w("wi", (1..=6).map(|x| (vec![Val::Int(x)], Val::Int(x))).collect());
        let ws = w("ws", ["ab", "cde", "f", "ghij", "kl", "mnopq"].iter().map(|x| (vec![Val::Str(x.to_string())], Val::Str(x.to_string()))).collect());
        let pool = |ty: &str, ps: &[&str]| ClassPool { ty: ty.into(), lits: ps.iter().map(|p| prefix::parse(p).unwrap()).collect(), texts: ps.iter().map(|p| p.to_string()).collect(), srcs: vec!["real".into(); ps.len()] };
        let pools = vec![pool("int", &["(neg h0)", "(add h0 1)", "(mul h0 h0)", "(sub h0 3)"]), pool("str", &["(upper h0)", "(revs h0)", "(cat h0 h0)", "(tailc h0)"])];
        let split = Split { sha256: "x".into(), tier_n: Default::default(), tier_t: Default::default(), heldout: Default::default(), allowed: Default::default(), validation: Default::default(), json: J::Null };
        let mut drops = BTreeMap::new();
        let rows = class_rows(&lib, &split, &HashSet::new(), &[&wi, &ws], &pools, 2, &mut drops);
        let by = |ty: &str| rows.iter().filter(|r| r.id.contains(&format!(":{ty}@"))).count();
        assert_eq!((by("int"), by("str")), (2, 2), "{:?} {drops:?}", rows.iter().map(|r| &r.id).collect::<Vec<_>>());
    }

    /// A success's reward stays above the partial credit cap, so partial credit never beats one.
    #[test]
    fn reward_rules() {
        let mut c = StepCfg { partial: true, ..StepCfg::default() };
        assert!(c.check().is_ok());
        c.len_coef = 0.05;
        assert!(c.check().is_err(), "a long success could fall below the cap");
        // the group shares: two successes of one class get half each; advantages centre on the mean
        let rew = [0.5, 0.5, 1.0, 0.0];
        let adv = group_advantages(&rew, 4, GroupNorm::MeanOnly).unwrap();
        assert!((adv.iter().sum::<f64>()).abs() < 1e-12 && adv[3] < 0.0 && adv[2] > adv[0]);
        let same = group_advantages(&[0.0; 4], 4, GroupNorm::MeanOnly).unwrap();
        assert!(same.iter().all(|&x| x == 0.0), "all failures: no gradient");
    }

    /// The no-model search in cost order solves a two-part world through the environment, with
    /// its executions counted per candidate.
    #[test]
    fn cost_order_search_solves() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = super::super::step_env::ops_of(&lib, &[("add".into(), 2), ("mul".into(), 2), ("neg".into(), 1)]);
        let shown: Vec<Pair> = (1..=8).map(|x| (vec![Val::Int(x)], Val::Int(x * x - 7))).collect();
        let hidden: Vec<Pair> = (20..=27).map(|x| (vec![Val::Int(x)], Val::Int(x * x - 7))).collect();
        let cfg = EnvCfg { cap: 300, bank_max: 64, steps: 5, ..EnvCfg::default() };
        let cn = Canon::new(&lib);
        let canon = cn.text(&prefix::parse("(sub (mul h0 h0) 7)").unwrap()).unwrap();
        let w = World::new(&lang, &lib, &ops, cfg, &shown, &hidden, Some((&cn, canon.as_str()))).unwrap();
        let c = propose_cost(&w, 100_000, 20_000, 0);
        let first = c.iter().position(|x| x.solved());
        assert!(first.is_some(), "{} candidates", c.len());
        assert_eq!(c.iter().map(|x| x.execs).sum::<usize>(), w.spent().total());
    }

    fn cand(solved: bool, steps: usize, holes: usize) -> Candidate {
        Candidate { key: Some(format!("{solved}{steps}")), shown: solved, hidden: solved, steps, holes, ..Default::default() }
    }

    /// Successes share by behaviour class, the length term counts holes and applies to successes
    /// only, partial credit only in a group with no success and never above a success.
    #[test]
    fn reward_sharing_and_partial() {
        let cfg = StepCfg { len_coef: 0.01, partial_cap: 0.3, ..StepCfg::default() };
        let c = vec![cand(true, 3, 1), cand(true, 3, 0), cand(true, 5, 0), cand(false, 2, 0)];
        let cls = vec![Some("a".into()), Some("a".into()), Some("b".into()), Some("c".into())];
        let r = rewards(&c, &cls, &cfg, true, &mut |_| 0.9);
        assert!((r[0] - 0.96 / 2.0).abs() < 1e-12 && (r[1] - 0.97 / 2.0).abs() < 1e-12 && (r[2] - 0.95).abs() < 1e-12);
        assert_eq!(r[3], 0.0, "no partial credit in a group with a success");
        let f = vec![cand(false, 2, 0), cand(false, 2, 0)];
        let r = rewards(&f, &[None, None], &cfg, true, &mut |_| 0.9);
        assert_eq!(r, vec![0.3, 0.3], "capped");
        let r = rewards(&f, &[None, None], &cfg, false, &mut |_| 0.9);
        assert_eq!(r, vec![0.0, 0.0]);
    }

    /// The RL loss raises the log-probability of a positively advantaged token and lowers a
    /// negatively advantaged one, with the reference KL in the loss (the gradient path).
    #[test]
    fn rl_update_moves_toward_advantage() {
        use super::super::step_env::Layout;
        let lay = Layout { n_ops: 2, bank_max: 4, b_max: 3 };
        let pd = PolDims { d: 6, hidden: 12, layout: lay, a_max: 2 };
        let reference = init_policy(&pd, 5);
        let mut m = reference.clone();
        let mut mask = vec![false; lay.width()];
        for k in [0usize, 1, 2] { mask[k] = true; }
        let mk = |tok: u32| Pos { s: (0..pd.fs()).map(|i| ((i * 7) % 11) as f32 / 11.0).collect(), os: vec![0.0; 4], bf: vec![0.1; lay.b_max * pd.fk()], mask: mask.clone(), token: tok };
        let ps = [mk(1), mk(2)];
        let bank: Vec<f32> = (0..2 * pd.fk()).map(|i| (i % 5) as f32 / 5.0).collect();
        let lp_of = |m: &VarMap| -> Vec<f32> {
            let g = Group { bank: bank.clone(), n_bank: 2, pos: ps.iter().collect(), w: vec![1.0, -1.0] };
            let (lg, mk, tk, _) = stack(m, &pd, std::slice::from_ref(&g));
            token_log_probs(tempered_logits(lg, 1.0, Some(&mk)), &tk).to_vec()
        };
        let before = lp_of(&m);
        let mut opt = Adam::new(AdamConfig { lr: 1e-2, ..AdamConfig::default() }, ParamGroups::new(&m), &m);
        for _ in 0..5 {
            let g = Group { bank: bank.clone(), n_bank: 2, pos: ps.iter().collect(), w: vec![1.0, -1.0] };
            let lifted = m.lifted();
            let (lg, mk, tk, ws) = stack(&lifted, &pd, std::slice::from_ref(&g));
            let (rlg, _, _, _) = stack(&reference, &pd, std::slice::from_ref(&g));
            let lp = token_log_probs(tempered_logits(lg.clone(), 1.0, Some(&mk)), &tk);
            let pg = policy_gradient_loss(lp, &ws, None, TokenReduction::TokenMean);
            let kl = reference_kl(lg, &rlg.untracked(), 1.0, Some(&mk), None, TokenReduction::TokenMean);
            let loss = pg + kl.mul_scalar(0.02);
            let gr = loss.sum().backward();
            opt.step(&mut m, lifted.grads(&gr), 1.0);
        }
        let after = lp_of(&m);
        assert!(after[0] > before[0] && after[1] < before[1], "{before:?} {after:?}");
    }

    #[test]
    fn first_k_and_within() {
        let mk = |k: &str, e: usize| Candidate { key: Some(k.into()), execs: e, ..Default::default() };
        let c = vec![mk("a", 3), mk("a", 0), mk("b", 5), Candidate { key: None, execs: 1, ..Default::default() }, mk("c", 2)];
        let (ks, ex) = first_k(&c, 2);
        assert_eq!(ks.len(), 2);
        assert_eq!(ex, 8);
        let (w, e) = within(&c, 9);
        assert_eq!(w.len(), 2);
        assert_eq!(e, 9);
    }
}
