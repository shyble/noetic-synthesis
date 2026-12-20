//! The world model's trainer for tasks 1–3: one long run over a growing set of
//! builds. One model, the three tasks summed with their weights at every step, Adam with a linear
//! warm-up, the EMA target (`TargetEma` of the `enc.` vars, a constant τ, since the run is
//! open-ended). Training rows stream from every build's training shards (`stream`), in batches binned
//! by length.
//!
//! - **Growing data:** with a watched directory, every `watch_minutes` the trainer looks for builds
//!   (subdirectories with a manifest; the builder writes it last) it has not taken in, checks a
//!   sample of their shards, adds their classes to the table (new vocabulary rows to the model) and
//!   their shards to the streams, and logs the build.
//! - **Growing model:** at each stage's rows seen (`grow::Stage`), the model widens and deepens by
//!   `grow::grow`, which keeps its function; Adam restarts from zero moments with the warm-up. The
//!   loss on a fixed probe batch before and after is logged.
//! - **Evaluation:** fixed rows of each build and split (the builder's evaluation files; a reservoir
//!   sample of the shards for older builds): each task's loss (task 2 also at the root and the inner
//!   nodes), the loss against another row's target, and the collapse readings of the EMA embeddings
//!   the targets are made of; with the rows seen, as JSON lines. Diagnostics only: nothing is
//!   compared or gated. A build's evaluation rows are sampled when it is taken in, by the split as
//!   the table holds it then: classes a later part holds out (the split moves, the design) are
//!   dropped from training from the start, but are measured only in the readouts, not here.
//! - **Checkpoints** (`ckpt`) at fixed intervals, before each widening and at the end, all kept
//!   (or the newest `keep_ckpts`; a failed periodic or best save is logged and the run goes on): the
//!   vars, the target, Adam's state, the streams' positions, the builds, the vocabulary and the
//!   generator. `resume` continues from the newest. A `STOP` file in the run directory ends the run
//!   at the next step, with a checkpoint.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::ckpt;
use super::grow::{grow, grown, Stage};
use super::model::{encoder_vars, init_vars, Dims};
use super::monitor::{check, Check};
use super::stream::{sample, Added, Counts, Manifest, RngState, Stream, StreamPos, Table, Tag};
use super::tasks::{target_embeddings, task1, task2, task3, task_nce, NceLoss, Row1, Row2, Row3, TaskLoss, Weights};
use super::comp::{draw_with, evaluate_comp_with, eval_rows_val, eval_rows_with, group_files, head_set, is_lib_token, is_real, parse_group_of, task_comp_with, CompCfg, CompEval, CompLoss, CompRow, Group, HeadOpts};
use super::value::Val;
use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups, TargetEma, TauSchedule, VarMap};
use crate::tensor::{default_device, Tensor};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    /// The starting dims (the vocabulary comes from the builds).
    pub dims: Dims,
    pub seed: u64,
    pub lr: f64,
    pub warmup: u64,
    pub tau: f64,
    pub weights: Weights,
    pub batch1: usize,
    pub batch2: usize,
    /// Nodes per task-2 row (the root and up to this many minus one others).
    pub nodes2: usize,
    pub batch3: usize,
    pub buffer: usize,
    /// Evaluation rows per task, split and build.
    pub eval_rows: usize,
    /// Shards read at once per stream.
    pub mix: usize,
    /// Batches binned by program length (tasks 2 and 3).
    pub bucket: bool,
    /// The growing stages, by rows seen (none: a fixed model).
    pub stages: Vec<Stage>,
    /// With a ratio r, a stage is reached by the data instead of the rows seen: when the distinct
    /// training tokens of the live builds (`distinct_tokens`) reach r times the parameters of the
    /// model the stage would make.
    #[serde(default)]
    pub grow_tokens: Option<f64>,
    /// Shards per build whose sha256 is checked when it is taken in (beside the class shards and the
    /// evaluation files); `usize::MAX` checks all.
    pub verify_shards: usize,
    pub max_steps: u64,
    /// This session's training minutes.
    pub minutes: f64,
    pub eval_minutes: f64,
    pub ckpt_minutes: f64,
    /// Minutes between looks at the watched directory.
    pub watch_minutes: f64,
    /// The composition and decomposition tasks (`comp`), on the builds' grouped executions.
    #[serde(default)]
    pub comp: Option<CompCfg>,
    /// The contrastive loss's fixed temperature and its batch (task-1 rows of their own draw).
    #[serde(default = "nce_tau_default")]
    pub nce_tau: f64,
    #[serde(default = "batch_nce_default")]
    pub batch_nce: usize,
    /// The dataset versions the run has read (store, version, sha256), in the order taken.
    #[serde(default)]
    pub data: Vec<serde_json::Value>,
    /// The run ends at this step of the run (not of the session), so a resumed run keeps its total.
    #[serde(default)]
    pub until_step: Option<u64>,
    /// Periodic checkpoints kept: after each one written, all but the newest N `ckpt_*` are removed
    /// (`best/` is apart and kept).
    #[serde(default)]
    pub keep_ckpts: Option<usize>,
    /// The validation share of the real training classes (`stream::val_class`, the decoder's split;
    /// 0: none): those classes train in no task, and with keep-best the composition loss on their
    /// groups (`comp_val_real`) picks `best/` and counts patience (keep-best and patience are refused
    /// without it, `check_selection`).
    #[serde(default)]
    pub val_share: f64,
    /// Keep-best and patience start at this step: before it no evaluation is a best or counts
    /// toward patience, and a best from before it is dropped at the first evaluation after it. The
    /// embedding losses are measured against a moving target that starts near collapse, so early
    /// losses are low and not comparable with later ones. A resume takes this call's value when it
    /// gives one.
    #[serde(default)]
    pub best_from: Option<u64>,
    /// At the first periodic checkpoint at or past each multiple of N steps, a copy `keep_NNNNNNN/`
    /// that pruning leaves (for choosing a checkpoint afterwards by a validation readout). A resume
    /// takes this call's value when it gives one.
    #[serde(default)]
    pub keep_every: Option<u64>,
}

fn nce_tau_default() -> f64 {
    0.1
}
fn batch_nce_default() -> usize {
    64
}

impl Config {
    pub fn dev() -> Config {
        Config { dims: Dims::dev(0), seed: 20261104, lr: 3e-4, warmup: 200, tau: 0.996, weights: Weights::default(), batch1: 32, batch2: 32, nodes2: 8, batch3: 32, buffer: 20_000, eval_rows: 512,
                 mix: 4, bucket: true, stages: Vec::new(), grow_tokens: None, verify_shards: 4, max_steps: u64::MAX, minutes: 25.0, eval_minutes: 5.0, ckpt_minutes: 10.0, watch_minutes: 2.0, comp: None,
                 nce_tau: nce_tau_default(), batch_nce: batch_nce_default(), data: Vec::new(), until_step: None, keep_ckpts: None, val_share: 0.0, best_from: None, keep_every: None }
    }
}

/// The run's data: builds to start with, and a directory watched for more; `from`, a checkpoint of
/// another run to start this one from (its model, builds, data position and config, with this call's
/// session fields and growth rule).
#[derive(Clone, Debug, Default)]
pub struct Data {
    pub builds: Vec<PathBuf>,
    pub watch: Option<PathBuf>,
    pub from: Option<PathBuf>,
    /// The grouped executions (`groups`), one subdirectory per build by its directory name; with
    /// `Config::comp`, the composition and decomposition tasks train on them.
    pub groups: Option<PathBuf>,
    /// Dataset versions (`store`: a version directory, its store the parent): their parts are the
    /// builds, after their hashes check. With a checkpoint (`resume` or `from`), the versions' first
    /// parts must be the checkpoint's builds (the same manifests), which they replace; the rest are
    /// taken in as new builds.
    pub versions: Vec<PathBuf>,
    /// A store whose newest version is taken at every look (its new parts as new builds).
    pub watch_store: Option<PathBuf>,
}

/// The parts of the versions at `dirs`, in order and each once, and their records.
fn version_parts(dirs: &[PathBuf]) -> Result<(Vec<PathBuf>, Vec<serde_json::Value>), String> {
    let (mut parts, mut recs) = (Vec::new(), Vec::new());
    for d in dirs {
        let root = d.parent().ok_or_else(|| format!("{}: not a version directory", d.display()))?;
        let st = super::store::Store::open(root)?;
        let v = st.load(&d.file_name().unwrap().to_string_lossy())?;
        for p in st.part_dirs(&v)? {
            if !parts.contains(&p) { parts.push(p); }
        }
        recs.push(json!({"store": root.display().to_string(), "version": v.name, "sha256": v.sha256, "parts": v.parts.len()}));
    }
    Ok((parts, recs))
}

/// A row's tokens: the encoders' input positions. Task 1: its pairs (one token each); task 2: its
/// program's tokens; task 3: the masked program, the target sub-tree and the behaviour's pairs.
pub fn tokens1(r: &Row1) -> usize {
    r.shown.len() + r.hidden.len()
}
pub fn tokens2(r: &Row2, progs: &[super::tasks::Prog]) -> usize {
    progs[r.class as usize].ids.len()
}
pub fn tokens3(r: &Row3) -> usize {
    r.masked.ids.len() + r.target.ids.len() + r.behaviour.len()
}

/// One build's share of the distinct training tokens.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BuildTokens {
    pub build: usize,
    pub live: bool,
    pub train_rows: [u64; 3],
    /// Mean tokens per training row of each task (the build's training evaluation rows, a uniform
    /// sample).
    pub mean_tokens: [f64; 3],
    pub train_classes: usize,
    /// Its training classes no earlier live build lists.
    pub new_classes: usize,
    pub tokens: f64,
    pub distinct_tokens: f64,
}

/// The distinct training tokens of the live builds (a build is live while its training shards are
/// there: no RETIRED file): each live build's training tokens (rows × mean tokens per row, per task),
/// counted for the share of its training classes that no earlier live build lists. Rows of a class
/// in two builds are other draws of the same behaviour; they are counted once.
fn distinct_tokens(bl: &Builds, t: &Table) -> (f64, Vec<BuildTokens>) {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut total = 0.0;
    for (i, (p, m)) in bl.paths.iter().zip(&bl.manifests).enumerate() {
        let live = !p.join("RETIRED").exists();
        let e = &bl.evals[i].0;
        let mt = [mean(&e.t1.iter().map(|r| tokens1(r) as f64).collect::<Vec<_>>()), mean(&e.t2.iter().map(|r| tokens2(r, &t.progs) as f64).collect::<Vec<_>>()), mean(&e.t3.iter().map(|r| tokens3(r) as f64).collect::<Vec<_>>())];
        let rows = [m.rows("task1", "train") as u64, m.rows("task2", "train") as u64, m.rows("task3", "train") as u64];
        let tokens: f64 = (0..3).map(|k| if mt[k].is_finite() { rows[k] as f64 * mt[k] } else { 0.0 }).sum();
        let listed: &[u32] = t.build_train.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let listed: Vec<u32> = listed.iter().copied().filter(|c| !t.heldout[*c as usize]).collect();
        let new = if live { listed.iter().filter(|c| seen.insert(**c)).count() } else { 0 };
        let dt = if live && !listed.is_empty() { tokens * new as f64 / listed.len() as f64 } else { 0.0 };
        total += dt;
        out.push(BuildTokens { build: i, live, train_rows: rows, mean_tokens: mt, train_classes: listed.len(), new_classes: new, tokens, distinct_tokens: dt });
    }
    (total, out)
}

/// Fixed evaluation rows of one split.
pub struct EvalSet {
    pub t1: Vec<Row1>,
    pub t2: Vec<Row2>,
    pub t3: Vec<Row3>,
    pub counts: [Counts; 3],
}

/// The evaluation rows of build `b`'s `split`: its evaluation files, or a reservoir sample of its shards.
pub fn eval_set(m: &Manifest, t: &Table, b: u16, split: &str, n: usize, seed: u64) -> EvalSet {
    let tag = Tag { build: b, heldout: split == "heldout" };
    let files = |task: &str| m.eval_file(task, split).map(|f| vec![f]).unwrap_or_else(|| m.files(task, split));
    let (t1, c1) = sample(&files("task1"), n, seed, |l, _| t.parse1(l, tag));
    let (t2, c2) = sample(&files("task2"), n, seed + 1, |l, u| t.parse2(l, tag, u));
    let (t3, c3) = sample(&files("task3"), n, seed + 2, |l, _| t.parse3(l, tag));
    EvalSet { t1, t2, t3, counts: [c1, c2, c3] }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SplitLoss {
    pub t1: f64,
    pub t2: f64,
    pub t2_root: f64,
    pub t2_inner: f64,
    pub t3: f64,
    /// Each task's loss against another row's target in the same batch (`TaskLoss::per_row_shifted`).
    pub shifted: [f64; 3],
    /// The contrastive loss on the task-1 rows in batches of `batch_nce`, and its in-batch top-1
    /// (NaN for a model without the heads).
    pub nce: f64,
    pub nce_top1: f64,
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// `v` in chunks of `b` rows, a last chunk of one row joined to the one before (the collapse terms
/// and the shifted loss need two rows).
pub fn chunks2<T>(v: &[T], b: usize) -> Vec<&[T]> {
    let mut out: Vec<&[T]> = v.chunks(b.max(2)).collect();
    if out.len() >= 2 && out.last().unwrap().len() == 1 {
        out.pop();
        let n = out.len() - 1;
        out[n] = &v[n * b.max(2)..];
    }
    out
}

/// Each task's mean predictive loss over the set's rows (task 2 over its nodes), untaped.
pub fn evaluate(cfg: &Config, d: &Dims, vars: &VarMap, target: &VarMap, table: &Table, e: &EvalSet) -> SplitLoss {
    let (mut l1, mut l2, mut l3, mut root, mut inner) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sh: [Vec<f64>; 3] = Default::default();
    for c in chunks2(&e.t1, cfg.batch1) {
        let o = task1(vars, target, d, &c.iter().collect::<Vec<_>>());
        sh[0].extend(o.per_row_shifted);
        l1.extend(o.per_row);
    }
    let mut r = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0xe7a1);
    for c in chunks2(&e.t2, cfg.batch2) {
        let o = task2(vars, target, d, &table.progs, &c.iter().collect::<Vec<_>>(), cfg.nodes2, &mut r);
        for (x, is_root) in o.per_row.iter().zip(&o.root) {
            if *is_root { root.push(*x) } else { inner.push(*x) }
        }
        sh[1].extend(o.per_row_shifted);
        l2.extend(o.per_row);
    }
    for c in chunks2(&e.t3, cfg.batch3) {
        let o = task3(vars, target, d, &c.iter().collect::<Vec<_>>());
        sh[2].extend(o.per_row_shifted);
        l3.extend(o.per_row);
    }
    let (mut nl, mut nt) = (Vec::new(), Vec::new());
    if vars.get("nce.set.out").is_some() {
        for c in chunks2(&e.t1, cfg.batch_nce) {
            let o = task_nce(vars, d, &table.progs, &c.iter().collect::<Vec<_>>(), cfg.nce_tau);
            nl.push(o.loss.untracked().to_vec_f64()[0]);
            nt.push(o.top1);
        }
    }
    SplitLoss { t1: mean(&l1), t2: mean(&l2), t2_root: mean(&root), t2_inner: mean(&inner), t3: mean(&l3), shifted: [mean(&sh[0]), mean(&sh[1]), mean(&sh[2])], nce: mean(&nl), nce_top1: mean(&nt) }
}

/// The collapse readings of the EMA embeddings behind each task's targets, on the evaluation rows of
/// `sets`.
pub fn readings(d: &Dims, target: &VarMap, sets: &[&EvalSet], step: u64) -> [Check; 3] {
    let t1: Vec<&Row1> = sets.iter().flat_map(|e| e.t1.iter()).take(2048).collect();
    let t3: Vec<&Row3> = sets.iter().flat_map(|e| e.t3.iter()).take(2048).collect();
    let vals: Vec<&Val> = sets.iter().flat_map(|e| e.t2.iter().flat_map(|r| r.nodes.iter().map(|n| &n.vals[0]))).take(4096).collect();
    let z = target_embeddings(target, d, &t1, &vals, &t3);
    let c = |k: usize| check(&z[k], z[k].len() / d.d, d.d, step, 0);
    [c(0), c(1), c(2)]
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct EvalPoint {
    pub step: u64,
    pub rows_seen: u64,
    pub elapsed_s: f64,
    pub d: usize,
    /// The first build's losses.
    pub train: SplitLoss,
    pub heldout: SplitLoss,
    pub readings: [Check; 3],
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Summary {
    pub params: usize,
    pub steps: u64,
    pub rows_seen: u64,
    /// This session's training seconds, evaluations excluded.
    pub seconds: f64,
    pub eval_seconds: f64,
    pub steps_per_second: f64,
    /// Rows per second per task (task 2 counts its nodes, as in B3); `rows_per_second_total` counts
    /// every task's rows (task 2 by row).
    pub rows_per_second: [f64; 3],
    pub rows_per_second_total: f64,
    pub evals: Vec<EvalPoint>,
    pub streams: [Counts; 3],
    pub builds: Vec<String>,
    pub classes: usize,
    pub classes_too_long: usize,
    pub vocab: usize,
    pub dims: Dims,
}

/// What a checkpoint's header holds beside its tensors.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Header {
    pub format: String,
    pub version: i64,
    pub step: u64,
    pub rows_seen: u64,
    pub rows: [u64; 3],
    pub stage: usize,
    pub warm_from: u64,
    pub dims: Dims,
    pub config: Config,
    pub builds: Vec<String>,
    pub vocab: Vec<String>,
    pub streams: [StreamPos; 3],
    /// The composition stream's position.
    #[serde(default)]
    pub comp_stream: Option<StreamPos>,
    /// The stream of real worlds' groups (`CompCfg::real_share`).
    #[serde(default)]
    pub comp_stream_real: Option<StreamPos>,
    /// The heads of the composition and decomposition rows drawn in training, by token: the
    /// frequencies that read-time logit adjustment divides out (none before they were kept).
    #[serde(default)]
    pub head_counts: Option<BTreeMap<String, u64>>,
    /// The best keep-best loss so far and its step (`CompCfg::keep_best`): the validation classes'
    /// composition loss (`check_selection` refuses keep-best without a validation share).
    #[serde(default)]
    pub best: Option<(f64, u64)>,
    /// Evaluations since the best (the patience count, kept across a resume).
    #[serde(default)]
    pub since_best: usize,
    pub rng: RngState,
    pub adam_t: u64,
    /// Adam's per-var step counts (`Adam::steps`), in `vars`' order; none in checkpoints written
    /// before the engine's per-var counts, whose vars resume at `adam_t` (`ckpt::adam_steps`).
    #[serde(default)]
    pub adam_steps: Option<Vec<u64>>,
    pub ema_step: u64,
    pub vars: Vec<ckpt::TensorRec>,
    pub target: Vec<ckpt::TensorRec>,
    pub adam: Vec<ckpt::TensorRec>,
}

fn line(f: &mut std::fs::File, v: serde_json::Value) {
    writeln!(f, "{v}").unwrap();
    f.flush().unwrap();
}

/// The length bin of a task-2 or task-3 row (8 tokens a bin) and task 1's (one bin).
fn bin2(r: &Row2) -> usize {
    r.nodes.iter().map(|n| n.pos as usize).max().unwrap_or(0) / 8
}
fn bin3(r: &Row3) -> usize {
    r.masked.ids.len().max(r.target.ids.len()) / 8
}
fn bin0<R>(_: &R) -> usize {
    0
}

/// The builds under `dir` with a manifest, by name (a name ending in `.tmp` is a build in progress).
pub fn builds_in(dir: &Path) -> Vec<PathBuf> {
    let done = |p: &PathBuf| p.join("manifest.json").exists() && !p.extension().is_some_and(|x| x == "tmp");
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).filter(done).collect()).unwrap_or_default();
    v.sort();
    v
}

/// The model's training state.
struct Model {
    dims: Dims,
    vars: VarMap,
    ema: TargetEma,
    opt: Adam,
}

impl Model {
    fn adam(cfg: &Config, vars: &VarMap) -> Adam {
        Adam::new(AdamConfig { lr: cfg.lr, ..AdamConfig::default() }, ParamGroups::new(vars), vars)
    }

    /// Grow to `to` (a widening, deeper blocks, or new vocabulary rows); `fresh_opt` restarts Adam,
    /// otherwise its moments are kept, with zero rows for new vocabulary.
    fn grow(&mut self, cfg: &Config, to: Dims, seed: u64, fresh_opt: bool) {
        let vars = grow(&self.vars, &self.dims, &to, seed, "");
        let target = grow(&self.ema.target(), &self.dims, &to, seed, "enc.");
        let mut opt = Model::adam(cfg, &vars);
        if !fresh_opt {
            let (m, v, t) = self.opt.state();
            let pad = |x: &Tensor, want: &[usize]| -> Tensor {
                if x.shape() == want { return x.clone(); }
                let mut h = x.to_vec();
                h.resize(want.iter().product(), 0.0);
                Tensor::from_data(h, want.to_vec()).to(default_device())
            };
            let shapes: Vec<Vec<usize>> = vars.tensors().iter().map(|t| t.shape().to_vec()).collect();
            let idx: Vec<usize> = vars.names().iter().map(|n| self.vars.index_of(n).expect("a vocabulary growth keeps the vars")).collect();
            let steps = idx.iter().map(|&i| self.opt.steps()[i]).collect();
            opt.set_state_with_steps(idx.iter().zip(&shapes).map(|(&i, s)| pad(&m[i], s)).collect(), idx.iter().zip(&shapes).map(|(&i, s)| pad(&v[i], s)).collect(), t, steps);
        }
        self.ema = TargetEma::new(&target, TauSchedule::Constant(cfg.tau));
        self.vars = vars;
        self.opt = opt;
        self.dims = to;
    }
}

/// Adam over `vars`, resumed from a checkpoint's vars `old`, its Adam tensors `mv` (the first
/// moments of `old`'s vars, then the second), its global count `t` and per-var counts `saved` (none
/// in a checkpoint written before them; `ckpt::adam_steps`): a var the checkpoint holds gets its
/// moments and step count, a var added since (no saved state) zero moments and its own count 0.
fn resume_adam(cfg: &Config, vars: &VarMap, old: &VarMap, mv: &[(String, Tensor)], t: u64, saved: Option<&[u64]>) -> Result<Adam, String> {
    let n = old.len();
    if mv.len() != 2 * n {
        return Err(format!("the checkpoint holds {} Adam tensors for {n} vars", mv.len()));
    }
    let mut opt = Model::adam(cfg, vars);
    let by: std::collections::HashMap<&str, (&Tensor, &Tensor)> = old.names().iter().enumerate().map(|(i, nm)| (nm.as_str(), (&mv[i].1, &mv[n + i].1))).collect();
    let (m, v): (Vec<Tensor>, Vec<Tensor>) = vars.names().iter().zip(vars.tensors()).map(|(nm, t)| by.get(nm.as_str()).map_or_else(|| (t.zeros_like(), t.zeros_like()), |(a, b)| ((*a).clone(), (*b).clone()))).unzip();
    let steps = ckpt::adam_steps(vars.names(), old.names(), saved, t)?;
    ckpt::restore_adam(&mut opt, m, v, t, steps)?;
    Ok(opt)
}

/// The run directory for `name` under the repository's `runs/<group>`.
pub fn run_dir(group: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("runs").join(group).join(name)
}

struct Builds {
    paths: Vec<PathBuf>,
    manifests: Vec<Manifest>,
    evals: Vec<(EvalSet, EvalSet)>,
    /// Per build, the composition evaluation rows (train, held out); empty without groups. With
    /// `CompCfg::real_share`, of generated classes, and `comp_evals_real` of real worlds' classes.
    comp_evals: Vec<(Vec<CompRow>, Vec<CompRow>)>,
    comp_evals_real: Vec<(Vec<CompRow>, Vec<CompRow>)>,
    /// Per build, the validation classes' composition rows (`Config::val_share`).
    comp_evals_val: Vec<Vec<CompRow>>,
}

/// The grouped executions of the build just taken in (index `i`): its training groups to the
/// composition stream, its evaluation rows; the training group files added.
fn take_groups(cfg: &Config, data: &Data, i: usize, table: &Rc<RefCell<Table>>, b: &mut Builds, s: &mut dyn AddFiles) -> usize {
    let (Some(cc), Some(dir)) = (&cfg.comp, &data.groups) else {
        b.comp_evals.push((Vec::new(), Vec::new()));
        b.comp_evals_real.push((Vec::new(), Vec::new()));
        b.comp_evals_val.push(Vec::new());
        return 0;
    };
    let p = &b.paths[i];
    let tr = group_files(dir, p, "train");
    let n = tr.len();
    s.add(tr.into_iter().map(|f| (f, Tag { build: i as u16, heldout: false })).collect());
    let t = table.borrow();
    let ev = |split: &str, k: u64, real: Option<bool>| eval_rows_with(&t, &group_files(dir, p, split), Tag { build: i as u16, heldout: split == "heldout" }, cc.eval_groups, cfg.seed + k + 100 * i as u64, real, cc.drop_trivial);
    b.comp_evals_val.push(if cfg.val_share > 0.0 { eval_rows_val(&t, &group_files(dir, p, "train"), Tag { build: i as u16, heldout: false }, cc.eval_groups, cfg.seed + 70 + 100 * i as u64, cc.drop_trivial) } else { Vec::new() });
    if cc.real_share.is_some() {
        b.comp_evals.push((ev("train", 30, Some(false)), ev("heldout", 40, Some(false))));
        b.comp_evals_real.push((ev("train", 50, Some(true)), ev("heldout", 60, Some(true))));
    } else {
        b.comp_evals.push((ev("train", 30, None), ev("heldout", 40, None)));
        b.comp_evals_real.push((Vec::new(), Vec::new()));
    }
    n
}

/// The composition rows drawn by source (shares, since the last call and in all) and the heads'
/// counts (the balance's): the since-last counts are reset.
fn mix_json(drawn: &mut [BTreeMap<String, u64>; 2], head_n: &HashMap<u32, u64>, t: &Table, real_passes: Option<u64>) -> J {
    let share = |m: &BTreeMap<String, u64>| {
        let n = m.values().sum::<u64>().max(1) as f64;
        let real: u64 = m.iter().filter(|(k, _)| is_real(k)).map(|(_, v)| *v).sum();
        json!({"rows": m.values().sum::<u64>(), "by_source": m, "share_by_source": m.iter().map(|(k, v)| (k.clone(), *v as f64 / n)).collect::<BTreeMap<_, _>>(), "real_share": real as f64 / n})
    };
    let mut top: Vec<(&u32, &u64)> = head_n.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let top: Vec<J> = top.into_iter().take(12).map(|(h, n)| json!([t.vocab.name(*h), n])).collect();
    let lib_rows: u64 = head_n.iter().filter(|(h, _)| is_lib_token(t.vocab.name(**h))).map(|(_, n)| *n).sum();
    let out = json!({"since_last_eval": share(&drawn[1]), "total": share(&drawn[0]), "heads": {"distinct": head_n.len(), "library_token_rows": lib_rows, "top": top}, "real_stream_passes": real_passes});
    drawn[1].clear();
    out
}

/// Take build `p` in: check it, add its classes and shards; what it added.
fn take_in(cfg: &Config, p: &Path, table: &Rc<RefCell<Table>>, b: &mut Builds, streams: &mut [&mut dyn AddFiles; 3]) -> Result<(Added, usize), String> {
    let m = Manifest::open(p)?;
    let i = b.paths.len() as u16;
    let checked = m.verify_sample(cfg.verify_shards, cfg.seed ^ i as u64)?;
    let added = table.borrow_mut().add(&m, i)?;
    for (k, task) in ["task1", "task2", "task3"].iter().enumerate() {
        streams[k].add(m.files(task, "train").into_iter().map(|f| (f, Tag { build: i, heldout: false })).collect());
    }
    let t = table.borrow();
    let ev = (eval_set(&m, &t, i, "train", cfg.eval_rows, cfg.seed + 10 + 100 * i as u64), eval_set(&m, &t, i, "heldout", cfg.eval_rows, cfg.seed + 20 + 100 * i as u64));
    b.paths.push(p.to_path_buf());
    b.manifests.push(m);
    b.evals.push(ev);
    Ok((added, checked))
}

/// A stream that can take more files (the three task streams, whatever their row type).
trait AddFiles {
    fn add(&mut self, f: Vec<(PathBuf, Tag)>);
}

/// A stream not yet made: its files are kept until it is.
struct Pending<'a, R> {
    files: Vec<(PathBuf, Tag)>,
    s: Option<Stream<'a, R>>,
}

impl<R> AddFiles for Pending<'_, R> {
    fn add(&mut self, f: Vec<(PathBuf, Tag)>) {
        match &mut self.s {
            Some(s) => s.add_files(f),
            None => self.files.extend(f),
        }
    }
}

/// Train under `cfg` on `data`; logs, checkpoints and the summary go to `out`. With `resume`, the run
/// continues from the newest checkpoint in `out`: its model, builds, data position and config (this
/// call's session fields — minutes, steps, the evaluation, checkpoint and watch intervals — apply).
pub fn run(mut cfg: Config, data: &Data, out: &Path, resume: bool) -> Result<Summary, String> {
    let t_load = Instant::now();
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(out.join("STOP"));
    if resume && data.from.is_some() {
        return Err("resume continues this run; from starts a new one".into());
    }
    let from_ckpt: Option<PathBuf> = if resume {
        Some(ckpt::latest(out).ok_or_else(|| format!("{}: no checkpoint to resume from", out.display()))?)
    } else {
        data.from.clone()
    };
    if !resume && out.join("log.jsonl").exists() {
        return Err(format!("{}: a run is there; resume it or choose another name", out.display()));
    }
    let header: Option<Header> = if let Some(c) = &from_ckpt {
        let c = c.clone();
        let h: Header = serde_json::from_str(&std::fs::read_to_string(c.join("header.json")).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", c.display()))?;
        if h.format != ckpt::FORMAT {
            return Err(format!("{}: not a world-model checkpoint", c.display()));
        }
        let session = (cfg.max_steps, cfg.minutes, cfg.eval_minutes, cfg.ckpt_minutes, cfg.watch_minutes, cfg.until_step, cfg.keep_ckpts);
        let (best_from, keep_every) = (cfg.best_from, cfg.keep_every);
        let rule = (cfg.stages.clone(), cfg.grow_tokens, cfg.weights.nce, cfg.nce_tau, cfg.batch_nce, cfg.comp);
        cfg = h.config.clone();
        // a resume takes this call's patience and real-pass cap when it gives them (`--comp` with them)
        if let (true, Some(c), Some(i)) = (resume, cfg.comp.as_mut(), rule.5) {
            if i.patience.is_some() { c.patience = i.patience; }
            if i.max_real_passes.is_some() { c.max_real_passes = i.max_real_passes; }
        }
        (cfg.max_steps, cfg.minutes, cfg.eval_minutes, cfg.ckpt_minutes, cfg.watch_minutes, cfg.until_step, cfg.keep_ckpts) = session;
        if best_from.is_some() { cfg.best_from = best_from; }
        if keep_every.is_some() { cfg.keep_every = keep_every; }
        // a new run from another run's checkpoint takes this call's growth rule, contrastive loss and
        // composition tasks
        if !resume {
            (cfg.stages, cfg.grow_tokens, cfg.weights.nce, cfg.nce_tau, cfg.batch_nce, cfg.comp) = rule;
        }
        Some(h)
    } else {
        None
    };
    check_selection(&cfg)?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(out.join("log.jsonl")).map_err(|e| e.to_string())?;
    let table = Rc::new(RefCell::new(Table::new(cfg.dims.max_t)));
    table.borrow_mut().val_share = cfg.val_share;
    let (t1, t2, t3) = (table.clone(), table.clone(), table.clone());
    let mut p1: Pending<Row1> = Pending { files: Vec::new(), s: None };
    let mut p2: Pending<Row2> = Pending { files: Vec::new(), s: None };
    let mut p3: Pending<Row3> = Pending { files: Vec::new(), s: None };
    let mut bl = Builds { paths: Vec::new(), manifests: Vec::new(), evals: Vec::new(), comp_evals: Vec::new(), comp_evals_real: Vec::new(), comp_evals_val: Vec::new() };
    let tg_ = table.clone();
    let mut pg: Pending<Group> = Pending { files: Vec::new(), s: None };
    let (vparts, vrecs) = version_parts(&data.versions)?;
    for r in &vrecs {
        line(&mut log, json!({"data_version": r}));
    }
    cfg.data.extend(vrecs);
    // a checkpoint's builds switched to the versions' parts: (old path, new path)
    let mut moved: Vec<(String, String)> = Vec::new();
    let mut extra_parts: Vec<PathBuf> = Vec::new();
    let start: Vec<PathBuf> = match &header {
        Some(h) if !vparts.is_empty() => {
            if vparts.len() < h.builds.len() {
                return Err(format!("the versions have {} parts; the checkpoint reads {} builds", vparts.len(), h.builds.len()));
            }
            for (old, new) in h.builds.iter().zip(&vparts) {
                // the same store part by its store-relative path (parts never change), else the
                // manifests where the checkpoint read them
                if !super::stream::same_part(old, &new.display().to_string()) {
                    let (a, b) = (super::store::file_sha(&Path::new(old).join("manifest.json"))?, super::store::file_sha(&new.join("manifest.json"))?);
                    if a != b {
                        return Err(format!("{}: not the checkpoint's build {old}", new.display()));
                    }
                }
                moved.push((old.clone(), new.display().to_string()));
            }
            extra_parts = vparts[h.builds.len()..].to_vec();
            line(&mut log, json!({"switch": {"builds": moved.len(), "new_parts": extra_parts.len()}}));
            vparts[..h.builds.len()].to_vec()
        }
        Some(h) => h.builds.iter().map(PathBuf::from).collect(),
        None => {
            let mut v = data.builds.clone();
            v.extend(vparts.iter().filter(|p| !v.contains(p)).cloned().collect::<Vec<_>>());
            if let Some(w) = &data.watch {
                v.extend(builds_in(w).into_iter().filter(|p| !data.builds.contains(p)));
            }
            v
        }
    };
    if start.is_empty() {
        return Err("no build to train on".into());
    }
    for p in &start {
        let (a, checked) = take_in(&cfg, p, &table, &mut bl, &mut [&mut p1, &mut p2, &mut p3])?;
        let g = take_groups(&cfg, data, bl.paths.len() - 1, &table, &mut bl, &mut pg);
        line(&mut log, json!({"build": {"index": bl.paths.len() - 1, "path": p.display().to_string(), "added": a, "files_checked": checked, "data_commit": bl.manifests.last().unwrap().code_commit, "at_start": true, "group_files": g,
            "comp_eval_rows": [bl.comp_evals.last().unwrap().0.len(), bl.comp_evals.last().unwrap().1.len()]}}));
    }
    let bin_t1: fn(&Row1) -> usize = bin0;
    let (k2, k3): (fn(&Row2) -> usize, fn(&Row3) -> usize) = if cfg.bucket { (bin2, bin3) } else { (bin0, bin0) };
    let mut s1 = Stream::new(std::mem::take(&mut p1.files), cfg.buffer, cfg.mix, cfg.seed + 1, bin_t1, Box::new(move |l: &str, g: Tag, _: &mut u64| t1.borrow().parse1(l, g)));
    let mut s2 = Stream::new(std::mem::take(&mut p2.files), cfg.buffer, cfg.mix, cfg.seed + 2, k2, Box::new(move |l: &str, g: Tag, u: &mut u64| t2.borrow().parse2(l, g, u)));
    let mut s3 = Stream::new(std::mem::take(&mut p3.files), cfg.buffer, cfg.mix, cfg.seed + 3, k3, Box::new(move |l: &str, g: Tag, _: &mut u64| t3.borrow().parse3(l, g)));
    let cc = cfg.comp.unwrap_or_default();
    // the composition streams: all groups, or with a real share the generated classes' groups and,
    // apart, the real worlds' classes' (the same files, each line kept by its class's source)
    let split_real = cc.real_share.is_some();
    let tg_r = table.clone();
    let mut s4r: Option<Stream<Group>> = (cfg.comp.is_some() && split_real && !pg.files.is_empty())
        .then(|| Stream::new(pg.files.clone(), cc.buffer, cfg.mix, cfg.seed + 5, bin0, Box::new(move |l: &str, g: Tag, _: &mut u64| parse_group_of(&tg_r.borrow(), l, g, Some(true)))));
    let mut s4: Option<Stream<Group>> = (cfg.comp.is_some() && !pg.files.is_empty())
        .then(|| Stream::new(std::mem::take(&mut pg.files), cc.buffer, cfg.mix, cfg.seed + 4, bin0, Box::new(move |l: &str, g: Tag, _: &mut u64| parse_group_of(&tg_.borrow(), l, g, split_real.then_some(false)))));
    // rows drawn by source (all, and since the last evaluation) and heads drawn (the balance's counts)
    let mut drawn: [BTreeMap<String, u64>; 2] = Default::default();
    let mut head_n: HashMap<u32, u64> = HashMap::new();
    let mut best: Option<(f64, u64)> = None;
    let mut since_best = 0usize;
    let mut hset: (usize, Vec<u32>) = (0, Vec::new());
    let vocab_now = || table.borrow().vocab.len();
    let (mut step, mut rows_seen, mut rows, mut stage, mut warm_from);
    let mut rng;
    let mut md = match &header {
        None => {
            let dims = Dims { vocab: vocab_now(), ..cfg.dims };
            let vars = init_vars(&dims, cfg.seed);
            let ema = TargetEma::new(&encoder_vars(&vars), TauSchedule::Constant(cfg.tau));
            let opt = Model::adam(&cfg, &vars);
            (step, rows_seen, rows, stage, warm_from) = (0u64, 0u64, [0u64; 3], 0usize, 0u64);
            rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x2b);
            std::fs::write(out.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
            Model { dims, vars, ema, opt }
        }
        Some(h) => {
            let c = from_ckpt.clone().unwrap();
            let names: Vec<String> = table.borrow().vocab.names().to_vec();
            if names != h.vocab {
                return Err("the builds give another vocabulary than the checkpoint's".into());
            }
            let old = ckpt::varmap(ckpt::read_bin(&c.join("vars.bin"), &h.vars)?);
            let target = ckpt::varmap(ckpt::read_bin(&c.join("target.bin"), &h.target)?);
            // vars the checkpoint lacks (the contrastive heads or the composition predictors, added
            // since) are drawn fresh, with zero moments
            let vars = if init_vars(&h.dims, 0).names().iter().all(|n| old.get(n).is_some()) { old.clone() } else { grow(&old, &h.dims, &h.dims, cfg.seed ^ 0xc0de, "") };
            let added: Vec<String> = vars.names().iter().filter(|nm| old.get(nm).is_none()).cloned().collect();
            let mv = ckpt::read_bin(&c.join("adam.bin"), &h.adam)?;
            let opt = resume_adam(&cfg, &vars, &old, &mv, h.adam_t, h.adam_steps.as_deref())?;
            let relocate = |p: &StreamPos| -> StreamPos {
                let mut p = p.clone();
                for f in p.files.iter_mut() {
                    if let Some((o, n)) = moved.iter().find(|(o, _)| f.starts_with(&format!("{o}/"))) {
                        *f = format!("{n}{}", &f[o.len()..]);
                    }
                }
                p
            };
            s1.restore(&relocate(&h.streams[0]))?;
            s2.restore(&relocate(&h.streams[1]))?;
            s3.restore(&relocate(&h.streams[2]))?;
            if let (Some(s), Some(p)) = (s4.as_mut(), &h.comp_stream) {
                if resume { s.restore(p)?; }
            }
            if let (Some(s), Some(p)) = (s4r.as_mut(), &h.comp_stream_real) {
                if resume { s.restore(p)?; }
            }
            if resume {
                if let Some(hc) = &h.head_counts {
                    let ix: HashMap<&str, u32> = h.vocab.iter().enumerate().map(|(i, n)| (n.as_str(), i as u32)).collect();
                    head_n = hc.iter().filter_map(|(n, c)| ix.get(n.as_str()).map(|&i| (i, *c))).collect();
                }
                best = h.best;
                since_best = h.since_best;
            }
            (step, rows_seen, rows, stage, warm_from) = (h.step, h.rows_seen, h.rows, h.stage, h.warm_from);
            // new contrastive heads with the contrastive loss on: the warm-up again
            if added.iter().any(|nm| nm.starts_with("nce.")) && cfg.weights.nce > 0.0 {
                warm_from = step;
            }
            if !added.is_empty() {
                line(&mut log, json!({"heads_added": {"vars": added, "step": step, "warm_up_again": warm_from == step}}));
            }
            rng = h.rng.rng()?;
            line(&mut log, json!({"resume": {"from": if resume { c.file_name().unwrap().to_string_lossy().to_string() } else { c.display().to_string() }, "new_run": !resume, "step": step, "rows_seen": rows_seen, "d": h.dims.d, "stage": stage}}));
            if !resume {
                std::fs::write(out.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
            }
            Model { dims: h.dims, vars, ema: TargetEma::new(&target, TauSchedule::Constant(cfg.tau)), opt }
        }
    };
    p1.s = Some(s1);
    p2.s = Some(s2);
    p3.s = Some(s3);
    std::fs::write(out.join("vocab.json"), serde_json::to_string(&table.borrow().vocab).unwrap()).unwrap();
    let too_long = || table.borrow().fits.iter().filter(|f| !**f).count();
    line(&mut log, json!({"start": {"params": md.vars.count_per_seed(), "dims": md.dims, "vocab": vocab_now(), "classes": table.borrow().len(), "classes_too_long": too_long(), "builds": bl.paths.len(), "load_s": t_load.elapsed().as_secs_f64(), "step": step, "rows_seen": rows_seen,
        "eval_rows": bl.evals.iter().map(|(a, b)| json!({"train": [a.t1.len(), a.t2.len(), a.t3.len()], "heldout": [b.t1.len(), b.t2.len(), b.t3.len()]})).collect::<Vec<_>>(), "config": cfg}}));
    let data_seen = RefCell::new(cfg.data.clone());
    let save = |md: &Model, step: u64, rows_seen: u64, rows: [u64; 3], stage: usize, warm_from: u64, rng: &ChaCha8Rng, streams: [StreamPos; 3], comp_stream: [Option<StreamPos>; 2], why: &str, log: &mut std::fs::File, paths: &[PathBuf], heads: (&HashMap<u32, u64>, Option<(f64, u64)>, usize)| -> Result<(), String> {
        let dir = out.join(match why { "best" => "best".to_string(), "keep" => format!("keep_{step:07}"), _ => format!("ckpt_{step:07}") });
        let tmp = ckpt::staging(&dir);
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
        let vars = ckpt::write_bin(&tmp.join("vars.bin"), &ckpt::named(&md.vars))?;
        let tg = md.ema.target();
        let target = ckpt::write_bin(&tmp.join("target.bin"), &ckpt::named(&tg))?;
        let (m, v, t) = md.opt.state();
        let mv: Vec<(&str, &Tensor)> = md.vars.names().iter().map(String::as_str).zip(m.iter()).chain(md.vars.names().iter().map(String::as_str).zip(v.iter())).collect();
        let adam = ckpt::write_bin(&tmp.join("adam.bin"), &mv)?;
        let names: Vec<String> = table.borrow().vocab.names().to_vec();
        let h = Header { format: ckpt::FORMAT.into(), version: ckpt::VERSION, step, rows_seen, rows, stage, warm_from, dims: md.dims, config: Config { data: data_seen.borrow().clone(), ..cfg.clone() }, builds: paths.iter().map(|p| p.display().to_string()).collect(), vocab: names.clone(), streams, comp_stream: comp_stream[0].clone(), comp_stream_real: comp_stream[1].clone(),
            head_counts: (!heads.0.is_empty()).then(|| heads.0.iter().map(|(h, n)| (names[*h as usize].clone(), *n)).collect()), best: heads.1, since_best: heads.2, rng: RngState::of(rng), adam_t: t, adam_steps: Some(md.opt.steps().to_vec()), ema_step: md.ema.step(), vars, target, adam };
        std::fs::write(tmp.join("header.json"), serde_json::to_string(&h).unwrap()).map_err(|e| e.to_string())?;
        ckpt::commit(&dir)?;
        line(log, json!({"ckpt": {"step": step, "rows_seen": rows_seen, "why": why}}));
        if let (Some(n), true) = (cfg.keep_ckpts, why != "best") {
            let removed = ckpt::prune(out, n);
            if !removed.is_empty() {
                line(log, json!({"ckpt_removed": removed}));
            }
        }
        Ok(())
    };
    let t0 = Instant::now();
    let mut evals = Vec::new();
    let (mut last_eval, mut last_ckpt, mut last_watch) = (0.0f64, 0.0f64, 0.0f64);
    let mut sess_rows = [0u64; 4];
    let sess_step0 = step;
    let mut eval_s = 0.0f64;
    let (mut win_t, mut win_step, mut win_rows) = (0.0f64, step, rows_seen);
    let (mut last_trigger, mut token_ready, mut last_logged) = (0.0f64, false, (0u64, 0usize));
    let mut next_params: (Dims, usize) = (md.dims, 0);
    let eval_now = |md: &Model, step: u64, rows_seen: u64, bl: &Builds, log: &mut std::fs::File, evals: &mut Vec<EvalPoint>, eval_s: &mut f64, mix: J| -> Option<f64> {
        let te = Instant::now();
        let tg = md.ema.target();
        let tb = table.borrow();
        let per: Vec<(SplitLoss, SplitLoss)> = bl.evals.iter().map(|(a, b)| (evaluate(&cfg, &md.dims, &md.vars, &tg, &tb, a), evaluate(&cfg, &md.dims, &md.vars, &tg, &tb, b))).collect();
        let sets: Vec<&EvalSet> = bl.evals.iter().flat_map(|(a, b)| [a, b]).collect();
        let rd = readings(&md.dims, &tg, &sets, step);
        let hs = head_set(&tb.vocab);
        let set = cc.balance.then_some(hs.as_slice());
        // the held-out real rows' composition loss over the builds (mean over rows)
        let mut hr = (0.0f64, 0usize);
        let mut vr = (0.0f64, 0usize);
        let comp: Vec<J> = bl.comp_evals.iter().zip(&bl.comp_evals_real).zip(&bl.comp_evals_val).enumerate().filter(|(_, (((a, b), (c, d)), v))| !a.is_empty() || !b.is_empty() || !c.is_empty() || !d.is_empty() || !v.is_empty()).map(|(i, (((a, b), (c, d)), v))| {
            let e = |r: &[CompRow]| if r.len() >= 2 { Some(evaluate_comp_with(&md.vars, &tg, &md.dims, r, cc.batch, set)) } else { None::<CompEval> };
            let ev = e(v);
            if let Some(x) = &ev { if x.comp.is_finite() { vr.0 += x.comp * x.rows as f64; vr.1 += x.rows; } }
            if cc.real_share.is_some() {
                let ed = e(d);
                if let Some(x) = &ed { if x.comp.is_finite() { hr.0 += x.comp * x.rows as f64; hr.1 += x.rows; } }
                json!({"build": i, "train": e(a), "heldout": e(b), "train_real": e(c), "heldout_real": ed, "val_real": ev})
            } else {
                json!({"build": i, "train": e(a), "heldout": e(b)})
            }
        }).collect();
        let p = EvalPoint { step, rows_seen, elapsed_s: t0.elapsed().as_secs_f64(), d: md.dims.d, train: per[0].0.clone(), heldout: per[0].1.clone(), readings: rd.clone() };
        line(log, json!({"eval": {"step": step, "rows_seen": rows_seen, "elapsed_s": p.elapsed_s, "d": md.dims.d, "params": md.vars.count_per_seed(),
            "builds": per.iter().enumerate().map(|(i, (a, b))| json!({"build": i, "train": a, "heldout": b})).collect::<Vec<_>>(), "readings": rd, "comp": comp, "comp_mix": mix,
            "comp_heldout_real": (hr.1 > 0).then(|| json!({"comp": hr.0 / hr.1 as f64, "rows": hr.1})),
            "comp_val_real": (vr.1 > 0).then(|| json!({"comp": vr.0 / vr.1 as f64, "rows": vr.1}))}}));
        evals.push(p);
        *eval_s += te.elapsed().as_secs_f64();
        // the loss keep-best reads: the validation classes' (never the held-out rows'; `check_selection`)
        if cfg.val_share > 0.0 { (vr.1 > 0).then(|| vr.0 / vr.1 as f64) } else { None }
    };
    // the probe batch of a widening: the first build's first training evaluation rows
    let probe = |md: &Model, bl: &Builds| -> [f64; 3] {
        let tg = md.ema.target();
        let e = &bl.evals[0].0;
        let mut r = ChaCha8Rng::seed_from_u64(7);
        let tb = table.borrow();
        let m = |v: &[f64]| mean(v);
        [m(&task1(&md.vars, &tg, &md.dims, &e.t1.iter().take(32).collect::<Vec<_>>()).per_row),
         m(&task2(&md.vars, &tg, &md.dims, &tb.progs, &e.t2.iter().take(32).collect::<Vec<_>>(), cfg.nodes2, &mut r).per_row),
         m(&task3(&md.vars, &tg, &md.dims, &e.t3.iter().take(32).collect::<Vec<_>>()).per_row)]
    };
    let hr0 = eval_now(&md, step, rows_seen, &bl, &mut log, &mut evals, &mut eval_s, mix_json(&mut drawn, &head_n, &table.borrow(), s4r.as_ref().map(|s| s.counts.epochs)));
    let bf = cfg.best_from.unwrap_or(0);
    if let (true, Some(x), None, true) = (cc.keep_best, hr0, best, step >= bf) {
        best = Some((x, step));
    }
    let mut why_end = "time";
    loop {
        let el = t0.elapsed().as_secs_f64();
        if step - sess_step0 >= cfg.max_steps || cfg.until_step.is_some_and(|u| step >= u) {
            why_end = "steps";
            break;
        }
        if el >= cfg.minutes * 60.0 {
            break;
        }
        if step % 10 == 0 && out.join("STOP").exists() {
            why_end = "stop file";
            break;
        }
        // new builds in the watched directory, new parts of the watched store's newest version, and
        // the versions' parts beyond a checkpoint's builds (at the first step)
        if data.watch.is_some() || data.watch_store.is_some() || !extra_parts.is_empty() {
            if el - last_watch >= cfg.watch_minutes * 60.0 || !extra_parts.is_empty() {
                last_watch = el;
                let mut new: Vec<PathBuf> = std::mem::take(&mut extra_parts);
                if let Some(w) = &data.watch {
                    new.extend(builds_in(w));
                }
                if let Some(ws) = &data.watch_store {
                    let latest = super::store::Store::open(ws).ok().and_then(|st| st.latest().map(|v| ws.join(v)));
                    if let Some(vd) = latest {
                        match version_parts(&[vd.clone()]) {
                            Ok((ps, recs)) => {
                                if ps.iter().any(|p| !bl.paths.contains(p)) {
                                    line(&mut log, json!({"data_version": recs[0], "step": step}));
                                    data_seen.borrow_mut().extend(recs);
                                }
                                new.extend(ps);
                            }
                            Err(e) => line(&mut log, json!({"data_version_refused": {"version": vd.display().to_string(), "why": e, "step": step}})),
                        }
                    }
                }
                let mut seen = std::collections::HashSet::new();
                let new: Vec<PathBuf> = new.into_iter().filter(|p| !bl.paths.contains(p) && seen.insert(p.clone())).collect();
                for p in new {
                    let v0 = vocab_now();
                    match take_in(&cfg, &p, &table, &mut bl, &mut [&mut p1, &mut p2, &mut p3]) {
                        Ok((a, checked)) => {
                            let mut pg2: Pending<Group> = Pending { files: Vec::new(), s: None };
                            take_groups(&cfg, data, bl.paths.len() - 1, &table, &mut bl, &mut pg2);
                            if let Some(s) = s4r.as_mut() {
                                s.add_files(pg2.files.clone());
                            }
                            if let Some(s) = s4.as_mut() {
                                s.add_files(pg2.files);
                            }
                            if vocab_now() > v0 {
                                let to = Dims { vocab: vocab_now(), ..md.dims };
                                md.grow(&cfg, to, cfg.seed ^ step, false);
                            }
                            line(&mut log, json!({"build": {"index": bl.paths.len() - 1, "path": p.display().to_string(), "added": a, "files_checked": checked, "data_commit": bl.manifests.last().unwrap().code_commit, "step": step, "rows_seen": rows_seen}}));
                        }
                        Err(e) => line(&mut log, json!({"build_refused": {"path": p.display().to_string(), "why": e, "step": step}})),
                    }
                }
            }
        }
        let (s1, s2, s3) = (p1.s.as_mut().unwrap(), p2.s.as_mut().unwrap(), p3.s.as_mut().unwrap());
        let (b1, b2, b3) = (s1.batch(cfg.batch1), s2.batch(cfg.batch2), s3.batch(cfg.batch3));
        let lifted = md.vars.lifted();
        let tg = md.ema.target();
        let w = cfg.weights;
        let l: [TaskLoss; 3] = {
            let tb = table.borrow();
            [
                task1(&lifted, &tg, &md.dims, &b1.iter().collect::<Vec<_>>()),
                task2(&lifted, &tg, &md.dims, &tb.progs, &b2.iter().collect::<Vec<_>>(), cfg.nodes2, &mut rng),
                task3(&lifted, &tg, &md.dims, &b3.iter().collect::<Vec<_>>()),
            ]
        };
        let lc: Option<CompLoss> = match s4.as_mut() {
            None => None,
            Some(s) => {
                let mut rs: Vec<CompRow> = Vec::with_capacity(cc.batch);
                while rs.len() < cc.batch {
                    // a real worlds' class with the real share's probability
                    let from_real = match (cc.real_share, s4r.as_mut()) {
                        (Some(p), Some(_)) => rand::Rng::gen_bool(&mut rng, p.clamp(0.0, 1.0)),
                        _ => false,
                    };
                    let g = if from_real { s4r.as_mut().unwrap().next() } else { s.next() };
                    if let Some(r) = draw_with(&g, &mut rng, cc.root_p, cc.drop_trivial) {
                        rs.push(r);
                    }
                }
                {
                    let tb = table.borrow();
                    for r in &rs {
                        let src = tb.source[r.class as usize].clone();
                        for d in drawn.iter_mut() {
                            *d.entry(src.clone()).or_default() += 1;
                        }
                    }
                }
                for r in &rs {
                    *head_n.entry(r.head).or_default() += 1;
                }
                let ho = if cc.balance {
                    if hset.0 != vocab_now() {
                        hset = (vocab_now(), head_set(&table.borrow().vocab));
                    }
                    // plain: every row of the head vocabulary weighs 1 (the others 0, in the loss)
                    Some(if cc.head_plain { vec![1.0f32; rs.len()] } else { rs.iter().map(|r| 1.0 / (head_n[&r.head] as f32).sqrt()).collect::<Vec<f32>>() })
                } else {
                    None
                };
                Some(task_comp_with(&lifted, &tg, &md.dims, &rs.iter().collect::<Vec<_>>(), ho.as_ref().map(|w| HeadOpts { set: &hset.1, weight: w, per_batch: cc.head_plain })))
            }
        };
        let nce: Option<NceLoss> = (w.nce > 0.0).then(|| {
            let bn = s1.batch(cfg.batch_nce);
            task_nce(&lifted, &md.dims, &table.borrow().progs, &bn.iter().collect::<Vec<_>>(), cfg.nce_tau)
        });
        let n = [b1.len() as u64, b2.len() as u64, b3.len() as u64];
        for k in 0..3 {
            rows[k] += n[k];
        }
        rows_seen += n.iter().sum::<u64>();
        sess_rows[0] += n[0];
        sess_rows[1] += l[1].per_row.len() as u64;
        sess_rows[2] += n[2];
        sess_rows[3] += n.iter().sum::<u64>();
        let mut loss = l[0].pred.clone().mul_scalar(w.t1) + l[1].pred.clone().mul_scalar(w.t2) + l[2].pred.clone().mul_scalar(w.t3);
        for x in &l {
            loss = loss + x.var.clone().mul_scalar(w.var) + x.cov.clone().mul_scalar(w.cov);
        }
        if let Some(c) = &lc {
            let cw = cc.weights;
            loss = loss + c.comp.clone().mul_scalar(cw.comp) + c.head.clone().mul_scalar(cw.head) + c.child.clone().mul_scalar(cw.child);
        }
        if let Some(x) = &nce {
            loss = loss + x.loss.clone().mul_scalar(w.nce);
        }
        let total = loss.clone().untracked().to_vec_f64()[0];
        if !total.is_finite() {
            return Err(format!("step {step}: the loss is {total}"));
        }
        let g = loss.sum().backward();
        let scale = ((step - warm_from + 1) as f64 / cfg.warmup.max(1) as f64).min(1.0);
        md.opt.step(&mut md.vars, lifted.grads(&g), scale);
        md.ema.update(&encoder_vars(&md.vars));
        step += 1;
        if step % 25 == 0 || step == sess_step0 + 1 {
            let v = |x: &TaskLoss| [x.pred.clone().untracked().to_vec_f64()[0], x.var.clone().untracked().to_vec_f64()[0], x.cov.clone().untracked().to_vec_f64()[0]];
            let tr = t0.elapsed().as_secs_f64() - eval_s;
            let dt = (tr - win_t).max(1e-9);
            line(&mut log, json!({"step": step, "rows_seen": rows_seen, "loss": total, "t1": v(&l[0]), "t2": v(&l[1]), "t3": v(&l[2]), "nce": nce.as_ref().map(|x| [x.loss.clone().untracked().to_vec_f64()[0], x.top1]), "lr_scale": scale, "elapsed_s": t0.elapsed().as_secs_f64(),
                "steps_per_s": (step - win_step) as f64 / dt, "rows_per_s": (rows_seen - win_rows) as f64 / dt, "d": md.dims.d,
                "comp": lc.as_ref().map(|c| [c.comp.clone().untracked().to_vec_f64()[0], c.head.clone().untracked().to_vec_f64()[0], c.child.clone().untracked().to_vec_f64()[0]])}));
            (win_t, win_step, win_rows) = (tr, step, rows_seen);
        }
        // the data's trigger, at the start and at each look at the watched directory
        if let Some(r) = cfg.grow_tokens {
            if step == sess_step0 + 1 || last_watch > last_trigger {
                last_trigger = last_watch.max(1e-9);
                token_ready = false;
                if stage < cfg.stages.len() {
                    let next = grown(&md.dims, &cfg.stages[stage]);
                    if next_params.0 != next {
                        next_params = (next, init_vars(&next, 0).count_per_seed());
                    }
                    let (u, per) = distinct_tokens(&bl, &table.borrow());
                    token_ready = u >= r * next_params.1 as f64;
                    let now = (u.round() as u64, next_params.1);
                    if now != last_logged {
                        last_logged = now;
                        line(&mut log, json!({"grow_check": {"step": step, "rows_seen": rows_seen, "stage": stage, "params": md.vars.count_per_seed(), "next_params": next_params.1, "ratio": r,
                            "distinct_tokens": u, "needed": r * next_params.1 as f64, "tokens_per_param_now": u / md.vars.count_per_seed() as f64, "widen": token_ready, "builds": per}}));
                    }
                }
            }
        }
        // a stage reached: checkpoint, grow, restart Adam with its warm-up
        while stage < cfg.stages.len() && (if cfg.grow_tokens.is_some() { std::mem::take(&mut token_ready) } else { rows_seen >= cfg.stages[stage].rows }) {
            let st = cfg.stages[stage];
            let pos = [p1.s.as_ref().unwrap().pos(), p2.s.as_ref().unwrap().pos(), p3.s.as_ref().unwrap().pos()];
            save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos, [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], "before a widening", &mut log, &bl.paths, (&head_n, best, since_best))?;
            let before = probe(&md, &bl);
            let (from, p0) = (md.dims, md.vars.count_per_seed());
            md.grow(&cfg, grown(&md.dims, &st), cfg.seed ^ (0x5747 + stage as u64), true);
            let after = probe(&md, &bl);
            stage += 1;
            warm_from = step;
            line(&mut log, json!({"widen": {"stage": stage, "step": step, "rows_seen": rows_seen, "rule": st, "from": from, "to": md.dims, "params": [p0, md.vars.count_per_seed()], "probe_loss_before": before, "probe_loss_after": after}}));
        }
        let el = t0.elapsed().as_secs_f64();
        if el - last_eval >= cfg.eval_minutes * 60.0 {
            let hr = eval_now(&md, step, rows_seen, &bl, &mut log, &mut evals, &mut eval_s, mix_json(&mut drawn, &head_n, &table.borrow(), s4r.as_ref().map(|s| s.counts.epochs)));
            last_eval = t0.elapsed().as_secs_f64();
            if let (true, Some(x), true) = (cc.keep_best, hr, step >= bf) {
                // a best from before `best_from` is not compared with
                if best.is_some_and(|b| b.1 < bf) {
                    line(&mut log, json!({"best_dropped": {"step": best.unwrap().1, "best_from": bf}}));
                    best = None;
                    since_best = 0;
                }
                if best.is_none_or(|b| x < b.0) {
                    best = Some((x, step));
                    since_best = 0;
                    let pos = [p1.s.as_ref().unwrap().pos(), p2.s.as_ref().unwrap().pos(), p3.s.as_ref().unwrap().pos()];
                    if let Err(e) = save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos, [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], "best", &mut log, &bl.paths, (&head_n, best, since_best)) {
                        line(&mut log, json!({"ckpt_failed": {"step": step, "why": "best", "error": e}}));
                    }
                } else {
                    since_best += 1;
                    line(&mut log, json!({"best": {"step": best.unwrap().1, if cfg.val_share > 0.0 { "comp_val_real" } else { "comp_heldout_real" }: best.unwrap().0, "evals_since": since_best}}));
                    if cc.patience.is_some_and(|p| since_best >= p) {
                        why_end = "patience";
                        break;
                    }
                }
            }
        }
        if let (Some(m), Some(s)) = (cc.max_real_passes, s4r.as_ref()) {
            if s.counts.epochs >= m {
                why_end = "real passes";
                break;
            }
        }
        if el - last_ckpt >= cfg.ckpt_minutes * 60.0 {
            let pos = [p1.s.as_ref().unwrap().pos(), p2.s.as_ref().unwrap().pos(), p3.s.as_ref().unwrap().pos()];
            if let Err(e) = save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos.clone(), [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], "interval", &mut log, &bl.paths, (&head_n, best, since_best)) {
                line(&mut log, json!({"ckpt_failed": {"step": step, "why": "interval", "error": e}}));
            }
            // a kept copy at the first periodic checkpoint past each multiple of keep_every
            if let Some(n) = cfg.keep_every.filter(|n| *n > 0) {
                let have = std::fs::read_dir(out).map(|rd| rd.filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|x| x.strip_prefix("keep_")).and_then(|x| x.parse::<u64>().ok())).any(|k| k / n == step / n)).unwrap_or(false);
                if step >= n && !have {
                    if let Err(e) = save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos, [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], "keep", &mut log, &bl.paths, (&head_n, best, since_best)) {
                        line(&mut log, json!({"ckpt_failed": {"step": step, "why": "keep", "error": e}}));
                    }
                }
            }
            last_ckpt = t0.elapsed().as_secs_f64();
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let eval_in_wall = eval_s;
    if evals.last().map(|e| e.step) != Some(step) {
        let hr = eval_now(&md, step, rows_seen, &bl, &mut log, &mut evals, &mut eval_s, mix_json(&mut drawn, &head_n, &table.borrow(), s4r.as_ref().map(|s| s.counts.epochs)));
        if let (true, Some(x), true) = (cc.keep_best, hr, step >= bf) {
            if best.is_none_or(|b| x < b.0 || b.1 < bf) {
                best = Some((x, step));
                since_best = 0;
                let pos = [p1.s.as_ref().unwrap().pos(), p2.s.as_ref().unwrap().pos(), p3.s.as_ref().unwrap().pos()];
                if let Err(e) = save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos, [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], "best", &mut log, &bl.paths, (&head_n, best, since_best)) {
                    line(&mut log, json!({"ckpt_failed": {"step": step, "why": "best", "error": e}}));
                }
            }
        }
    }
    let pos = [p1.s.as_ref().unwrap().pos(), p2.s.as_ref().unwrap().pos(), p3.s.as_ref().unwrap().pos()];
    save(&md, step, rows_seen, rows, stage, warm_from, &rng, pos, [s4.as_ref().map(|s| s.pos()), s4r.as_ref().map(|s| s.pos())], why_end, &mut log, &bl.paths, (&head_n, best, since_best))?;
    // Rates over the training time less the evaluations'.
    let train_s = wall - eval_in_wall;
    let s = Summary {
        params: md.vars.count_per_seed(),
        steps: step,
        rows_seen,
        seconds: train_s,
        eval_seconds: eval_s,
        steps_per_second: (step - sess_step0) as f64 / train_s,
        rows_per_second: [sess_rows[0] as f64 / train_s, sess_rows[1] as f64 / train_s, sess_rows[2] as f64 / train_s],
        rows_per_second_total: sess_rows[3] as f64 / train_s,
        evals,
        streams: [p1.s.as_ref().unwrap().counts, p2.s.as_ref().unwrap().counts, p3.s.as_ref().unwrap().counts],
        builds: bl.paths.iter().map(|p| p.display().to_string()).collect(),
        classes: table.borrow().len(),
        classes_too_long: too_long(),
        vocab: vocab_now(),
        dims: md.dims,
    };
    line(&mut log, json!({"end": {"why": why_end, "step": step, "rows_seen": rows_seen}}));
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&s).unwrap()).unwrap();
    Ok(s)
}

/// Keep-best and patience select on the validation classes only: without a validation share
/// (`Config::val_share`) they would read the held-out rows, so the run is refused.
pub fn check_selection(cfg: &Config) -> Result<(), String> {
    match &cfg.comp {
        Some(c) if (c.keep_best || c.patience.is_some()) && !(cfg.val_share > 0.0) => {
            Err("--keep-best and --patience need --val-share: without a validation share they would select on the held-out rows".into())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    /// EN-3: a var added at resume (no saved Adam state) gets its own step count, 0, not the
    /// checkpoint's global count; the saved vars keep their per-var counts, and a checkpoint
    /// written before the per-var counts gives its own vars the global count.
    #[test]
    fn resumed_adam_gives_added_vars_their_own_step_count_en3() {
        use super::{resume_adam, Config};
        use crate::nn::VarMap;
        use crate::tensor::Tensor;
        let var = |x: f32, n: usize| Tensor::from_data(vec![x; n], vec![n]);
        let mut old = VarMap::new();
        old.insert("a".to_string(), var(1.0, 2)).unwrap();
        old.insert("b".to_string(), var(2.0, 3)).unwrap();
        let mut vars = old.clone();
        vars.insert("c".to_string(), var(3.0, 2)).unwrap();
        let mv: Vec<(String, Tensor)> = vec![("a".into(), var(0.1, 2)), ("b".into(), var(0.2, 3)), ("a".into(), var(0.01, 2)), ("b".into(), var(0.02, 3))];
        let cfg = Config::dev();
        let opt = resume_adam(&cfg, &vars, &old, &mv, 10, Some(&[10, 4])).unwrap();
        assert_eq!(opt.steps(), &[10, 4, 0]);
        assert_eq!(opt.state().2, 10);
        assert_eq!(opt.state().0[2].to_vec(), vec![0.0; 2], "the added var's moments are zero");
        let old_format = resume_adam(&cfg, &vars, &old, &mv, 10, None).unwrap();
        assert_eq!(old_format.steps(), &[10, 10, 0]);
        assert!(resume_adam(&cfg, &vars, &old, &mv, 10, Some(&[10])).is_err(), "a count per saved var");
        assert!(resume_adam(&cfg, &vars, &old, &mv, 3, Some(&[10, 4])).is_err(), "no count above the global one");
    }

    /// Keep-best or patience without a validation share is refused, before any data is read; with
    /// a share, or with neither, the run goes ahead.
    #[test]
    fn selection_without_a_validation_share_is_refused() {
        use super::{check_selection, run, Config, Data};
        use crate::wm::comp::CompCfg;
        let with = |keep_best: bool, patience: Option<usize>, val_share: f64| {
            let mut c = Config::dev();
            c.comp = Some(CompCfg { keep_best, patience, ..CompCfg::default() });
            c.val_share = val_share;
            c
        };
        assert!(check_selection(&with(true, None, 0.0)).is_err());
        assert!(check_selection(&with(false, Some(3), 0.0)).is_err());
        assert!(check_selection(&with(true, Some(3), 0.0)).is_err());
        assert!(check_selection(&with(true, Some(3), 0.05)).is_ok());
        assert!(check_selection(&with(false, None, 0.0)).is_ok());
        assert!(check_selection(&Config::dev()).is_ok());
        let out = std::env::temp_dir().join(format!("wm_sel_refused_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let e = run(with(true, None, 0.0), &Data::default(), &out, false).err().unwrap();
        assert!(e.contains("--val-share"), "{e}");
        assert!(!out.join("log.jsonl").exists(), "refused before the log is opened");
        let _ = std::fs::remove_dir_all(&out);
    }

    use super::*;
    use crate::wm::build::{build, Config as BuildConfig};

    /// A growing run on two small builds: the first at the start, a widening at its stage with the
    /// probe loss kept, a checkpoint at the end; resumed, it continues its step count and takes in
    /// the second build from the watched directory.
    #[test]
    fn chunks_never_end_on_one_row() {
        let v: Vec<u32> = (0..65).collect();
        assert_eq!(chunks2(&v, 32).iter().map(|c| c.len()).collect::<Vec<_>>(), [32, 33]);
        assert_eq!(chunks2(&v[..64], 32).iter().map(|c| c.len()).collect::<Vec<_>>(), [32, 32]);
        assert_eq!(chunks2(&v[..1], 32).iter().map(|c| c.len()).collect::<Vec<_>>(), [1]);
        assert_eq!(chunks2(&v[..34], 32).iter().map(|c| c.len()).collect::<Vec<_>>(), [32, 2]);
    }

    fn cfg_base() -> Config {
        let mut cfg = Config::dev();
        cfg.dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 64, pred_hidden: 32, max_t: 160, vocab: 0 };
        (cfg.batch1, cfg.batch2, cfg.batch3, cfg.buffer, cfg.eval_rows) = (8, 8, 8, 200, 16);
        cfg.stages = vec![Stage { rows: 100, width: 2, prog_layers: 1, set_layers: 0 }];
        (cfg.max_steps, cfg.minutes, cfg.eval_minutes, cfg.ckpt_minutes, cfg.watch_minutes) = (12, 10.0, 100.0, 100.0, 0.0);
        cfg
    }
    fn s2_cfg(c: &Config) -> Config {
        Config { max_steps: 5, ..c.clone() }
    }

    #[test]
    fn growing_run_takes_builds_widens_and_resumes() {
        let root = std::env::temp_dir().join(format!("wm_grow_run_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let data_dir = root.join("data");
        let mk = |name: &str, seed: u64| {
            let mut c = BuildConfig::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), data_dir.join(name).to_str().unwrap());
            c.exec_target = 3000;
            c.t1_sets = 2;
            c.gen_seed = seed;
            build(&c).unwrap();
        };
        mk("b0", 1);
        let mut cfg = cfg_base();
        let data = Data { builds: Vec::new(), watch: Some(data_dir.clone()), from: None, ..Data::default() };
        let out = root.join("run");
        let s = run(cfg.clone(), &data, &out, false).unwrap();
        assert_eq!((s.steps, s.dims.d, s.dims.prog_layers, s.builds.len()), (12, 32, 2, 1));
        let log = std::fs::read_to_string(out.join("log.jsonl")).unwrap();
        let widen: serde_json::Value = log.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).find_map(|j| j.get("widen").cloned()).unwrap();
        for k in 0..3 {
            let (a, b) = (widen["probe_loss_before"][k].as_f64().unwrap(), widen["probe_loss_after"][k].as_f64().unwrap());
            assert!((a - b).abs() < 1e-3, "task {}: {a} -> {b}", k + 1);
        }
        assert!(run(cfg.clone(), &data, &out, false).is_err(), "a second fresh start over the run is refused");
        mk("b1", 2);
        cfg.max_steps = 5;
        let s2 = run(cfg, &data, &out, true).unwrap();
        assert_eq!((s2.steps, s2.dims.d, s2.builds.len()), (17, 32, 2));
        let log = std::fs::read_to_string(out.join("log.jsonl")).unwrap();
        assert!(log.contains("\"resume\"") && log.lines().any(|l| l.contains("\"build\"") && l.contains("\"index\":1")));
        assert!(s2.rows_seen > s.rows_seen);
        // new runs from the width-16 checkpoint, the stage keyed to the data: a ratio the data cannot
        // reach keeps the width, a small one widens at the first check
        let first = std::fs::read_dir(&out).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("ckpt_")).min().unwrap();
        let mut c3 = s2_cfg(&cfg_base());
        c3.grow_tokens = Some(1e12);
        let from = Data { from: Some(first.clone()), ..data.clone() };
        let s3 = run(c3.clone(), &from, &root.join("run3"), false).unwrap();
        assert_eq!((s3.dims.d, s3.builds.len()), (16, 2));
        let log3 = std::fs::read_to_string(root.join("run3/log.jsonl")).unwrap();
        let chk: serde_json::Value = log3.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).find_map(|j| j.get("grow_check").cloned()).unwrap();
        assert!(chk["distinct_tokens"].as_f64().unwrap() > 0.0 && chk["widen"] == false && chk["next_params"].as_u64().unwrap() > chk["params"].as_u64().unwrap());
        assert!(run(c3.clone(), &Data { from: Some(first.clone()), ..data.clone() }, &root.join("run3"), true).is_err(), "resume and from together are refused");
        c3.grow_tokens = Some(1e-9);
        let s4 = run(c3.clone(), &from, &root.join("run4"), false).unwrap();
        assert_eq!(s4.dims.d, 32);
        // with the contrastive loss: its train and evaluation readings are logged and finite
        let mut c5 = c3;
        (c5.grow_tokens, c5.weights.nce, c5.batch_nce) = (Some(1e12), 0.5, 8);
        let s5 = run(c5, &from, &root.join("run5"), false).unwrap();
        let last = s5.evals.last().unwrap();
        assert!(last.heldout.nce.is_finite() && last.train.nce.is_finite() && (0.0..=1.0).contains(&last.train.nce_top1));
        let log5 = std::fs::read_to_string(root.join("run5/log.jsonl")).unwrap();
        assert!(log5.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).any(|j| j["nce"][0].as_f64().is_some_and(f64::is_finite)));
        // the run switched to a dataset version of its builds (linked in), resumed; then resumed again
        let st = crate::wm::store::Store::open(&root.join("store")).unwrap();
        let parts = vec![st.import_build(&data_dir.join("b0")).unwrap(), st.import_build(&data_dir.join("b1")).unwrap()];
        let v = st.commit(None, parts).unwrap();
        let ver = Data { versions: vec![root.join("store").join(&v.name)], ..Data::default() };
        let mut c6 = cfg_base();
        c6.max_steps = 3;
        let s6 = run(c6.clone(), &ver, &out, true).unwrap();
        assert_eq!((s6.steps, s6.builds.len()), (20, 2));
        assert!(s6.builds.iter().all(|b| b.contains("parts")));
        let log = std::fs::read_to_string(out.join("log.jsonl")).unwrap();
        assert!(log.contains("\"switch\"") && log.contains("\"data_version\""));
        let s7 = run(c6.clone(), &Data::default(), &out, true).unwrap();
        assert_eq!(s7.steps, 23);
        // a version whose part does not check is refused
        std::fs::write(st.part_dir("p001").join("known.json"), "{}").unwrap();
        assert!(run(c6, &ver, &out, true).unwrap_err().contains("does not check"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
