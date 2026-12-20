//! The generative proposal head's trainer: teacher forcing on the frozen
//! encoder of a world-model checkpoint.
//!
//! - **Encoder:** a world-model run's newest checkpoint, or a checkpoint directory itself
//!   (`readout::load_on`), its builds read from a dataset version when one is given, read untracked; its
//!   vars are never written. The decoder's vars (`dec.`) are fresh, or resumed from the newest
//!   decoder checkpoint in the output directory.
//! - **Rows:** task-1 rows of the checkpoint's builds' training split: each class's program (the
//!   row's own text) as decoder tokens (`dec_gram::linearise`, its signature from the table, its
//!   result type from the row), its shown and hidden pairs as one pool. Two streams over the same
//!   files, each line kept by its class's source: real worlds' programs (`comp::REAL`: given,
//!   library and starter entries, trace, bank) and the random and mutated programs; each row of a
//!   step is real with probability `real_share` (the mix of rows, not a loss weight).
//! - **Shown pairs:** resampled at every step: a random subset of the row's pool, of a size drawn
//!   in `shown_min..=shown_max`, in a random order (the readout keeps the manifest's order).
//! - **Evaluations:** every `eval_every` steps, teacher-forced token accuracy and exact match (every
//!   token the argmax under the mask) on the builds' evaluation rows, train and held-out split, real
//!   and generated apart, with each row's first `shown_max` shown pairs.
//! - **Stopping:** a `STOP` file in the output directory ends the run after an evaluation and a
//!   checkpoint (the file is removed); the same command resumes it.
//! - **Checkpoints:** `ckpt_NNNNNNN/` with `header.json` (`DecHeader`), `dec.bin` and `adam.bin`
//!   (Adam's moments as `m:NAME` and `v:NAME`), written to a staging directory and renamed; the newest
//!   `KEEP_CKPTS` are kept (`best/` apart). A failed periodic or best save is logged and the run goes
//!   on. A resume restores the generator and the streams' positions, but a stream refills its buffer
//!   from its position (the rows buffered at the save are skipped), so a resumed run is not
//!   bit-identical to an unbroken one.
//! - **Early stopping:** only the scheduled evaluations count toward patience (not the one at a stop,
//!   nor the repeated one at the resume step); a non-finite evaluation loss counts as no improvement,
//!   and a non-finite training loss ends the run (`diverged`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::ckpt;
use super::comp::is_real;
use super::comp_readout::part_libs;
use super::dec_gram::{lib_sigs, linearise, ty_of_sig, DecVocab, TokSig};
use super::dec_model::{cond, init_dec_vars, tf_loss, tf_loss_d, Cond, DecDims, Drop, RetItem, Target, FEAT_PAIRS};
use super::dec_ret::{items, pools_excluding, queries, scores, top_n, train_pick, RetCfg, RetPool};
use crate::disc::library::Library;
use std::rc::Rc;
use super::model::Dims;
use super::readout::{load_on, Loaded};
use super::stream::{Stream, StreamPos, Table, Tag};
use super::tasks::Pair;
use super::value::{holes, Val};
use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups, VarMap};
use crate::disc::lang::Ty;
use crate::disc::prefix;

pub const FORMAT: &str = "noetic-wm-dec-ckpt";

/// Periodic decoder checkpoints kept (`best/` apart).
pub const KEEP_CKPTS: usize = 3;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DecCfg {
    pub seed: u64,
    pub lr: f64,
    pub warmup: u64,
    /// Steps of the run (the learning rate decays linearly to 10% over them); None: constant.
    pub steps: Option<u64>,
    pub minutes: f64,
    pub batch: usize,
    pub real_share: f64,
    pub shown_min: usize,
    pub shown_max: usize,
    pub eval_every: u64,
    pub eval_rows: usize,
    pub ckpt_minutes: f64,
    pub buffer: usize,
    pub mix: usize,
    /// Every string constant as a hole (default: only those the tokeniser cannot carry).
    pub all_str_holes: bool,
    /// The retrieval-conditioned decoder: retrieval settings (None: the probe).
    #[serde(default)]
    pub ret: Option<RetCfg>,
    /// Residual dropout while training.
    #[serde(default)]
    pub dropout: f64,
    /// Keep the checkpoint of the lowest validation loss as `best/`, and end the run after this
    /// many evaluations without a lower one (0: no early stop); both need `val_share`
    /// (`check_selection`).
    #[serde(default)]
    pub keep_best: bool,
    #[serde(default)]
    pub patience: usize,
    /// The share of a step's rows drawn from the composed classes, taken from the
    /// generated rows' share (0: none, as before).
    #[serde(default)]
    pub composed_share: f64,
    /// A validation split of the real training classes (the design: the store's held-out real
    /// rows lost their training neighbours to the split moves): this share of them, by a hash of the
    /// class id, trains in no stream; up to `eval_rows` of their rows (the training evaluation
    /// files', then the training shards') are the evaluation set `val_real`, and keep-best and
    /// patience read its loss (0: none; keep-best and patience are then refused). With retrieval,
    /// these classes are left out of the pools (`ret_pool_skips`).
    #[serde(default)]
    pub val_share: f64,
}

impl Default for DecCfg {
    fn default() -> Self {
        DecCfg { seed: 20261029, lr: 3e-4, warmup: 200, steps: None, minutes: 60.0, batch: 32, real_share: 0.5, shown_min: 6, shown_max: 8, eval_every: 500, eval_rows: 512, ckpt_minutes: 10.0, buffer: 20000, mix: 4, all_str_holes: false, ret: None, dropout: 0.0, keep_best: false, patience: 0, composed_share: 0.0, val_share: 0.0 }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DecHeader {
    pub format: String,
    pub step: u64,
    pub rows_seen: u64,
    pub real_rows: u64,
    /// Rows drawn from the composed classes.
    #[serde(default)]
    pub composed_rows: u64,
    pub dims: DecDims,
    pub cfg: DecCfg,
    /// The encoder: the world-model run as given, its step, dims and builds, and the dataset version.
    pub enc_run: String,
    pub enc_data: Option<String>,
    pub enc_step: u64,
    pub enc_dims: Dims,
    pub enc_builds: Vec<String>,
    pub vocab: Vec<String>,
    pub lib: Vec<TokSig>,
    /// The real and the generated stream's positions (empty: none saved).
    pub streams: Vec<StreamPos>,
    /// The lowest held-out real loss so far and its step (keep-best), and evaluations since.
    #[serde(default)]
    pub best: Option<(f64, u64, usize)>,
    /// The evaluation set keep-best reads (`heldout_real` or `val_real`).
    #[serde(default)]
    pub best_key: Option<String>,
    /// The training generator at the save (none in older checkpoints).
    #[serde(default)]
    pub rng: Option<super::stream::RngState>,
    pub adam_t: u64,
    /// Adam's per-var step counts (`Adam::steps`), in `vars`' order; none in checkpoints written
    /// before the engine's per-var counts, whose vars resume at `adam_t` (`ckpt::adam_steps`).
    #[serde(default)]
    pub adam_steps: Option<Vec<u64>>,
    pub vars: Vec<ckpt::TensorRec>,
    pub adam: Vec<ckpt::TensorRec>,
}

/// One training row: the target and the pool of pairs the shown subset is drawn from.
#[derive(Clone, Debug)]
pub struct DecRow {
    pub class: u32,
    pub target: Target,
    pub pairs: Vec<Pair>,
    pub n_shown: usize,
}

/// A class source's row kind: `real` (a real world's program, `comp::REAL`, or an expert-iteration
/// program, the design), `composed`, or `generated` (random and mutated).
pub fn row_kind(source: &str) -> &'static str {
    if is_real(source) || source == "ei" { "real" } else if source == "composed" { "composed" } else { "generated" }
}

/// Parses task-1 lines into decoder rows, counting the programs the grammar cannot write by reason.
pub struct Parser<'a> {
    pub table: &'a Table,
    pub v: &'a DecVocab,
    pub max_len: usize,
    pub all_str_holes: bool,
    pub refused: RefCell<BTreeMap<String, u64>>,
    /// `DecCfg::val_share`: real training classes under it are kind `val`, in no other kind.
    pub val_share: f64,
    /// Classes read in no kind (the composed classes that hold a validation class's program).
    pub excluded: std::collections::HashSet<u32>,
}

/// The composed training classes whose program holds a validation class's program (`val_class`) as
/// a sub-tree of at least `min_len` tokens (a contiguous token run in prefix order): a lower bound
/// on the composed rows built from validation classes (a part spliced around another's h0, the
/// outer part of `seq`, is not found this way). Composed rows do not record their parts.
pub fn composed_holding_val(t: &Table, val_share: f64, min_len: usize) -> Vec<u32> {
    let ids = t.class_ids();
    let val: std::collections::HashSet<&[u32]> = (0..t.len()).filter(|&i| !t.heldout[i] && row_kind(&t.source[i]) == "real" && val_class(&ids[i], val_share))
        .map(|i| t.progs[i].ids.as_slice()).filter(|x| x.len() >= min_len).collect();
    let lens: std::collections::BTreeSet<usize> = val.iter().map(|x| x.len()).collect();
    (0..t.len()).filter(|&i| !t.heldout[i] && t.source[i] == "composed").filter(|&i| {
        let p = &t.progs[i].ids;
        lens.iter().any(|&n| n <= p.len() && p.windows(n).any(|w| val.contains(w)))
    }).map(|i| i as u32).collect()
}

pub use super::stream::val_class;

/// A refusal's reason, without its particulars beyond the token or form.
fn reason(e: &str) -> String {
    let w: Vec<&str> = e.split_whitespace().collect();
    match w.as_slice() {
        ["no", "decoder", "token", t, ..] => format!("no decoder token {}", if t.starts_with("t_") { "t_*" } else { t }),
        ["special", "form", f, ..] => format!("special form {f}"),
        ["constant", ..] => "constant of no value type".into(),
        [_, "at", _, "longer", ..] | [_, "at", _, _, "longer", ..] => "longer than max_len".into(),
        _ if e.contains("longer than") => "longer than max_len".into(),
        _ if e.contains("does not fill") => "ill-typed".into(),
        _ => e.chars().take(40).collect(),
    }
}

impl Parser<'_> {
    /// A task-1 line as a row, when the class is the build's (as `Table::parse1` reads it) and, with
    /// `real`, its source is (or is not) a real world's program.
    pub fn row(&self, line: &str, tag: Tag, real: Option<bool>) -> Option<DecRow> {
        self.row_of(line, tag, real.map(|r| if r { "real" } else { "generated" }))
    }

    /// The row kind of class `i` (id `id`) on a shard of split `heldout`: `row_kind`, or `val` for a
    /// real training class in the validation share.
    fn kind_of(&self, i: usize, id: &str, heldout: bool) -> &'static str {
        let k = row_kind(&self.table.source[i]);
        if k == "real" && !heldout && val_class(id, self.val_share) { "val" } else { k }
    }

    /// As `row`, with `kind` the row kind wanted (`row_kind`, or `val`).
    pub fn row_of(&self, line: &str, tag: Tag, kind: Option<&str>) -> Option<DecRow> {
        #[derive(serde::Deserialize)]
        struct Raw {
            class: String,
            shown: Vec<(J, J)>,
            hidden: Vec<(J, J)>,
            program: String,
            ret: Option<String>,
        }
        let t = self.table;
        // the class's build, split and source from the line's leading id, before parsing it
        if let Some(id) = line.strip_prefix("{\"class\":\"").and_then(|x| x.get(..16)) {
            let i = t.class_index(id)? as usize;
            if self.excluded.contains(&(i as u32)) { return None; }
            if t.owner[i] != tag.build || t.heldout[i] != tag.heldout || kind.is_some_and(|k| self.kind_of(i, id, tag.heldout) != k) {
                return None;
            }
        }
        let r: Raw = serde_json::from_str(line).ok()?;
        let c = t.class_index(&r.class)?;
        if self.excluded.contains(&c) { return None; }
        let i = c as usize;
        if t.owner[i] != tag.build || !t.fits[i] || t.heldout[i] != tag.heldout || r.shown.is_empty() {
            return None;
        }
        if let Some(want) = kind {
            if self.kind_of(i, &r.class, tag.heldout) != want { return None; }
        }
        let sig = ty_of_sig(&t.sig[i])?;
        let lit = prefix::parse(&r.program).ok()?;
        let ret = r.ret.as_deref().and_then(Ty::parse).or_else(|| super::dec_gram::infer_ty(self.v, &lit, &sig))?;
        let s = match linearise(self.v, &lit, &sig, ret, self.max_len, self.all_str_holes) {
            Ok(s) => s,
            Err(e) => {
                *self.refused.borrow_mut().entry(reason(&e)).or_default() += 1;
                return None;
            }
        };
        let pairs: Vec<Pair> = r.shown.iter().chain(&r.hidden).map(|(x, y)| (holes(x, &t.sig[i]), Val::from_json(y))).collect();
        Some(DecRow { class: c, target: Target { ids: s.ids, slots: s.slots, sig, ret }, pairs, n_shown: r.shown.len() })
    }
}

/// The decoder vocabulary of an encoder checkpoint: its vocabulary and its newest build's library.
pub fn vocab_of(l: &Loaded) -> DecVocab {
    let lib = part_libs(l).into_iter().rev().flatten().next();
    let sigs = lib.map(|lib| lib_sigs(&lib, &l.table.vocab)).unwrap_or_default();
    DecVocab::new(&l.table.vocab, &sigs)
}

/// A decoder checkpoint: header, vars, vocabulary.
pub struct LoadedDec {
    pub header: DecHeader,
    pub vars: VarMap,
    pub vocab: DecVocab,
    pub dir: PathBuf,
}

/// The decoder checkpoint `dir` itself (one with `header.json`) or the newest under it.
pub fn load_dec(dir: &Path) -> Result<LoadedDec, String> {
    let c = if dir.join("header.json").exists() { dir.to_path_buf() } else { ckpt::latest(dir).ok_or_else(|| format!("{}: no decoder checkpoint", dir.display()))? };
    let header: DecHeader = serde_json::from_str(&std::fs::read_to_string(c.join("header.json")).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", c.display()))?;
    if header.format != FORMAT {
        return Err(format!("{}: not a decoder checkpoint", c.display()));
    }
    let vars = ckpt::varmap(ckpt::read_bin(&c.join("dec.bin"), &header.vars)?);
    let vocab = DecVocab::from_names(&header.vocab, &header.lib)?;
    Ok(LoadedDec { header, vars, vocab, dir: c })
}

fn line(f: &mut std::fs::File, v: J) {
    writeln!(f, "{v}").unwrap();
    f.flush().unwrap();
}

/// Save a decoder checkpoint under `out`.
pub fn save(out: &Path, h: &DecHeader, vars: &VarMap, opt: &Adam) -> Result<PathBuf, String> {
    save_as(&out.join(format!("ckpt_{:07}", h.step)), h, vars, opt)
}

/// Save a decoder checkpoint as directory `dir`.
pub fn save_as(dir: &Path, h: &DecHeader, vars: &VarMap, opt: &Adam) -> Result<PathBuf, String> {
    let dir = dir.to_path_buf();
    let st = ckpt::staging(&dir);
    let _ = std::fs::remove_dir_all(&st);
    std::fs::create_dir_all(&st).map_err(|e| e.to_string())?;
    let mut h = h.clone();
    h.vars = ckpt::write_bin(&st.join("dec.bin"), &ckpt::named(vars))?;
    let (m, v, t) = opt.state();
    let names: Vec<String> = vars.names().iter().map(|n| format!("m:{n}")).chain(vars.names().iter().map(|n| format!("v:{n}"))).collect();
    let ts: Vec<(&str, &crate::tensor::Tensor)> = names.iter().map(|s| s.as_str()).zip(m.iter().chain(v.iter())).collect();
    h.adam = ckpt::write_bin(&st.join("adam.bin"), &ts)?;
    h.adam_t = t;
    h.adam_steps = Some(opt.steps().to_vec());
    std::fs::write(st.join("header.json"), serde_json::to_string_pretty(&h).unwrap()).map_err(|e| e.to_string())?;
    ckpt::commit(&dir)?;
    Ok(dir)
}

/// The decoder's start: resumed from the newest checkpoint under `out` (vars, Adam, header), or
/// fresh from `seed`.
pub fn start(out: &Path, dd: &DecDims, seed: u64, lr: f64) -> Result<(VarMap, Adam, Option<DecHeader>), String> {
    if let Some(c) = ckpt::latest(out) {
        let l = load_dec(&c)?;
        if l.header.dims != *dd {
            return Err(format!("{}: the checkpoint's dims differ", c.display()));
        }
        let mut opt = Adam::new(AdamConfig { lr, ..AdamConfig::default() }, ParamGroups::new(&l.vars), &l.vars);
        let a = ckpt::read_bin(&c.join("adam.bin"), &l.header.adam)?;
        let n = l.vars.len();
        let (m, v): (Vec<_>, Vec<_>) = (a[..n].iter().map(|x| x.1.clone()).collect(), a[n..].iter().map(|x| x.1.clone()).collect());
        let steps = ckpt::adam_steps(l.vars.names(), l.vars.names(), l.header.adam_steps.as_deref(), l.header.adam_t)?;
        ckpt::restore_adam(&mut opt, m, v, l.header.adam_t, steps).map_err(|e| format!("{}: {e}", c.display()))?;
        return Ok((l.vars, opt, Some(l.header)));
    }
    let vars = init_dec_vars(dd, seed);
    let opt = Adam::new(AdamConfig { lr, ..AdamConfig::default() }, ParamGroups::new(&vars), &vars);
    Ok((vars, opt, None))
}

fn shown_subset(r: &DecRow, lo: usize, hi: usize, rng: &mut ChaCha8Rng) -> Vec<Pair> {
    let n = rng.gen_range(lo.min(hi)..=hi).min(r.pairs.len()).max(1);
    let mut p = r.pairs.clone();
    p.shuffle(rng);
    p.truncate(n);
    p
}

/// The retrieval of a batch: per row, its retrieved programs from the row's shown
/// pairs, and the execution feature's executions. With `rng` the training draw (the own class left
/// out except with probability `own_p`, drops, M uniform); without, the `m` nearest, the own class
/// left out. A row of more than one input hole, or of no pool's type, gets none.
#[allow(clippy::too_many_arguments)]
pub fn batch_ret(enc: &VarMap, ed: &Dims, pools: &[RetPool], lib: &Library, rc: &RetCfg, c: &Cond, sets: &[Vec<Pair>], rows: &[(&Target, u32)], mut rng: Option<&mut ChaCha8Rng>) -> (Vec<Vec<RetItem>>, usize) {
    let qs = queries(enc, ed, c);
    let mut out: Vec<Vec<RetItem>> = vec![Vec::new(); rows.len()];
    let mut ex = 0;
    for p in pools {
        let at: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].0.sig.len() == 1 && rows[i].0.sig[0] == p.ty).collect();
        if at.is_empty() || p.entries.is_empty() { continue; }
        let sc = scores(p, &at.iter().map(|&i| qs[i].as_slice()).collect::<Vec<_>>());
        for (k, &i) in at.iter().enumerate() {
            let own = rows[i].1;
            let pick = match rng.as_deref_mut() {
                Some(r) => {
                    let skip = (r.gen::<f64>() >= rc.own_p).then_some(own);
                    let cand = top_n(p, &sc[k], rc.top, skip);
                    train_pick(&cand, rc, r)
                }
                None => top_n(p, &sc[k], rc.m, Some(own)),
            };
            let (it, n) = items(p, lib, &pick, &sets[i], rc);
            ex += n;
            out[i] = it;
        }
    }
    (out, ex)
}

/// The retrieval side of a run: pools, the library that runs the features, the settings.
pub struct RetSide<'a> {
    pub pools: &'a [RetPool],
    pub lib: &'a Library,
    pub cfg: &'a RetCfg,
}

/// Teacher-forced accuracy on fixed rows (each row's first `shown` pairs).
pub fn evaluate(enc: &VarMap, ed: &Dims, dec: &VarMap, dd: &DecDims, v: &DecVocab, rows: &[DecRow], shown: usize) -> J {
    evaluate_r(enc, ed, dec, dd, v, rows, shown, None)
}

/// The retrieved programs of fixed evaluation rows (each row's first `shown` pairs; the readout's
/// draw: the `m` nearest, the row's own class left out), computed once.
pub fn eval_items(enc: &VarMap, ed: &Dims, rows: &[DecRow], shown: usize, rs: &RetSide) -> Vec<Vec<RetItem>> {
    let mut out = Vec::with_capacity(rows.len());
    for ch in rows.chunks(32) {
        let sets: Vec<Vec<Pair>> = ch.iter().map(|r| r.pairs[..r.n_shown.min(shown).max(1)].to_vec()).collect();
        let sr: Vec<&[Pair]> = sets.iter().map(|s| s.as_slice()).collect();
        let c = cond(enc, ed, &sr);
        let tr: Vec<(&Target, u32)> = ch.iter().map(|r| (&r.target, r.class)).collect();
        out.extend(batch_ret(enc, ed, rs.pools, rs.lib, rs.cfg, &c, &sets, &tr, None).0);
    }
    out
}

/// As `evaluate`, with each row's retrieved programs (`eval_items`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_r(enc: &VarMap, ed: &Dims, dec: &VarMap, dd: &DecDims, v: &DecVocab, rows: &[DecRow], shown: usize, ret: Option<&[Vec<RetItem>]>) -> J {
    if rows.is_empty() {
        return json!({"rows": 0});
    }
    let (mut tok, mut ok, mut ex, mut loss, mut nb) = (0usize, 0usize, 0usize, 0.0f64, 0usize);
    let (mut m_sum, mut fit_all) = (0usize, 0usize);
    for (ci, ch) in rows.chunks(32).enumerate() {
        let sets: Vec<Vec<Pair>> = ch.iter().map(|r| r.pairs[..r.n_shown.min(shown).max(1)].to_vec()).collect();
        let sr: Vec<&[Pair]> = sets.iter().map(|s| s.as_slice()).collect();
        let mut c = cond(enc, ed, &sr);
        if let Some(all) = ret {
            let items: Vec<Vec<RetItem>> = all[ci * 32..(ci * 32 + ch.len()).min(all.len())].to_vec();
            m_sum += items.iter().map(|x| x.len()).sum::<usize>();
            fit_all += items.iter().filter(|x| x.iter().any(|it| it.feat[FEAT_PAIRS + 1] > 0.5)).count();
            c = c.with_ret(items);
        }
        let ts: Vec<&Target> = ch.iter().map(|r| &r.target).collect();
        let o = tf_loss(dec, dd, v, &c, &ts);
        loss += o.loss.untracked().to_vec_f64()[0] * o.tokens as f64;
        tok += o.tokens;
        ok += o.correct;
        ex += o.exact;
        nb += o.rows;
    }
    let mut j = json!({"rows": nb, "tokens": tok, "loss": loss / tok.max(1) as f64, "token_accuracy": ok as f64 / tok.max(1) as f64, "exact_match": ex as f64 / nb.max(1) as f64});
    if ret.is_some() {
        j["retrieved_mean"] = json!(m_sum as f64 / nb.max(1) as f64);
        j["rows_with_a_retrieved_program_fitting_every_shown_pair"] = json!(fit_all as f64 / nb.max(1) as f64);
    }
    j
}

/// The streams' positions a checkpoint keeps (the composed stream's only when it is read).
fn positions<A, B, C>(a: &Stream<'_, A>, b: &Stream<'_, B>, c: &Stream<'_, C>, composed: f64) -> Vec<StreamPos> {
    if composed > 0.0 { vec![a.pos(), b.pos(), c.pos()] } else { vec![a.pos(), b.pos()] }
}

/// Keep-best and patience select on the validation classes only: without a validation share
/// (`DecCfg::val_share`) they would read the held-out rows, so the run is refused.
pub fn check_selection(cfg: &DecCfg) -> Result<(), String> {
    if (cfg.keep_best || cfg.patience > 0) && !(cfg.val_share > 0.0) {
        return Err("--keep-best and --patience need --val-share: without a validation share they would select on the held-out rows".into());
    }
    Ok(())
}

/// Whether the retrieval pools leave out a copy-pool class (`id`, its pool source `src`, its
/// table index `c`): a validation class (a real or expert-iteration class under `val_share`, as
/// `Parser::kind_of` marks it `val`), or a composed class holding one (`held`).
pub fn ret_pool_skips(id: &str, src: &str, c: Option<u32>, val_share: f64, held: &std::collections::HashSet<u32>) -> bool {
    // the copy pool labels its real classes "real" (`copy_pool_src`); a table source is mapped by `row_kind`
    let real = src == "real" || row_kind(src) == "real";
    (real && val_class(id, val_share)) || c.is_some_and(|c| held.contains(&c))
}

/// The run: `enc_run` (a world-model run directory), `data` (a dataset version, optional), into `out`.
pub fn train(enc_run: &Path, data: Option<&Path>, out: &Path, dd_in: DecDims, cfg: DecCfg) -> Result<J, String> {
    check_selection(&cfg)?;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let l = load_on(enc_run, data)?;
    let (ed, enc) = (l.header.dims, &l.vars);
    let v = vocab_of(&l);
    let dd = DecDims { vocab: v.len(), d_enc: ed.d, ret_m: cfg.ret.map_or(0, |r| r.m), ret_len: if cfg.ret.is_some() { dd_in.ret_len.max(1) } else { 0 }, ..dd_in };
    // the retrieval pools and the library that runs the execution feature (the newest build's)
    let lib_rc: Rc<Library> = part_libs(&l).into_iter().rev().flatten().next().unwrap_or_else(|| Rc::new(Library::empty()));
    // the composed classes holding a validation class's program train in no stream
    let composed_val = if cfg.val_share > 0.0 && cfg.composed_share > 0.0 { composed_holding_val(&l.table, cfg.val_share, 3) } else { Vec::new() };
    // the retrieval pools hold the training classes but the validation ones (and the composed
    // classes holding one), so selection on the validation classes never retrieves them
    let held: std::collections::HashSet<u32> = composed_val.iter().copied().collect();
    let pools_v: Vec<RetPool> = cfg.ret.as_ref().map(|rc| pools_excluding(&l, &v, &dd, rc, |id, src, c| ret_pool_skips(id, src, c, cfg.val_share, &held))).unwrap_or_default();
    let rside = cfg.ret.as_ref().map(|rc| RetSide { pools: &pools_v, lib: &lib_rc, cfg: rc });
    let (mut dec, mut opt, resumed) = start(out, &dd, cfg.seed, cfg.lr)?;
    let best_key = if cfg.val_share > 0.0 { "val_real" } else { "heldout_real" };
    if let Some(h) = &resumed {
        if h.vocab != v.names {
            return Err("the resumed decoder's vocabulary is not this encoder's".into());
        }
        let same = |a: &DecCfg, b: &DecCfg| a.val_share == b.val_share && serde_json::to_string(&a.ret).ok() == serde_json::to_string(&b.ret).ok() && a.composed_share == b.composed_share && a.real_share == b.real_share;
        if !same(&h.cfg, &cfg) || h.best_key.as_deref().is_some_and(|k| k != best_key) {
            return Err("the resumed decoder was trained under another validation, retrieval or row mix; use a fresh --out".into());
        }
    }
    let mut parser = Parser { table: &l.table, v: &v, max_len: dd.max_len, all_str_holes: cfg.all_str_holes, refused: RefCell::new(BTreeMap::new()), val_share: cfg.val_share, excluded: Default::default() };
    parser.excluded = composed_val.iter().copied().collect();
    let parser = parser;
    let files: Vec<(PathBuf, Tag)> = l.manifests.iter().enumerate().flat_map(|(i, m)| m.files("task1", "train").into_iter().map(move |f| (f, Tag { build: i as u16, heldout: false }))).collect();
    let bin = |r: &DecRow| r.target.ids.len() / 8;
    let pr = &parser;
    let mut s_real = Stream::new(files.clone(), cfg.buffer, cfg.mix, cfg.seed + 1, bin, Box::new(move |x: &str, t: Tag, _: &mut u64| pr.row(x, t, Some(true))));
    let mut s_gen = Stream::new(files.clone(), cfg.buffer, cfg.mix, cfg.seed + 2, bin, Box::new(move |x: &str, t: Tag, _: &mut u64| pr.row(x, t, Some(false))));
    // the composed classes' rows, only in the parts that hold them (without a composed share the
    // stream is never read; it takes every file, as a stream needs one)
    let comp_files: Vec<(PathBuf, Tag)> = if cfg.composed_share > 0.0 {
        files.iter().filter(|(_, t)| l.table.source.iter().zip(&l.table.owner).any(|(s, o)| *o == t.build && s == "composed")).cloned().collect()
    } else { files.clone() };
    if cfg.composed_share > 0.0 && comp_files.is_empty() {
        return Err("--composed-share without composed classes in the version".into());
    }
    let mut s_comp = Stream::new(comp_files, cfg.buffer, cfg.mix, cfg.seed + 3, bin, Box::new(move |x: &str, t: Tag, _: &mut u64| pr.row_of(x, t, Some("composed"))));
    let (mut step, mut rows_seen, mut real_rows, mut composed_rows) = (0u64, 0u64, 0u64, 0u64);
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    if let Some(h) = &resumed {
        match h.streams.as_slice() {
            [a, b] => { s_real.restore(a)?; s_gen.restore(b)?; }
            [a, b, c] => { s_real.restore(a)?; s_gen.restore(b)?; s_comp.restore(c)?; }
            _ => {}
        }
        step = h.step;
        rows_seen = h.rows_seen;
        real_rows = h.real_rows;
        composed_rows = h.composed_rows;
        rng = match &h.rng { Some(r) => r.rng()?, None => ChaCha8Rng::seed_from_u64(cfg.seed ^ step.wrapping_mul(0x9e37_79b9_7f4a_7c15)) };
    }
    // evaluation rows: the builds' evaluation files, real and generated apart
    let mut evals: BTreeMap<String, Vec<DecRow>> = BTreeMap::new();
    for (i, m) in l.manifests.iter().enumerate() {
        for split in ["train", "heldout"] {
            let Some(f) = m.eval_file("task1", split) else { continue };
            let Ok(file) = std::fs::File::open(&f) else { continue };
            let tag = Tag { build: i as u16, heldout: split == "heldout" };
            for ln in BufReader::new(file).lines().map_while(Result::ok) {
                for k in ["real", "generated", "composed", "val"] {
                    if let Some(r) = parser.row_of(&ln, tag, Some(k)) {
                        let e = evals.entry(format!("{split}_{k}")).or_default();
                        if e.len() < cfg.eval_rows { e.push(r); }
                    }
                }
            }
        }
    }
    // the validation rows: up to `eval_rows`, rows of one class at most 4 (so the set spans classes)
    if cfg.val_share > 0.0 {
        // the training evaluation files first, then the training shards; a line read twice (an
        // evaluation row is also a shard row) counts once
        evals.remove("train_val");
        let mut e: Vec<DecRow> = Vec::new();
        let mut per: BTreeMap<String, usize> = BTreeMap::new();
        let mut seen_lines: std::collections::HashSet<[u8; 32]> = Default::default();
        let eval_files: Vec<(PathBuf, Tag)> = l.manifests.iter().enumerate().filter_map(|(i, m)| m.eval_file("task1", "train").map(|f| (f, Tag { build: i as u16, heldout: false }))).collect();
        'files: for (f, tag) in eval_files.iter().chain(files.iter()) {
            if e.len() >= cfg.eval_rows { break; }
            let Ok(file) = std::fs::File::open(f) else { continue };
            for ln in BufReader::new(file).lines().map_while(Result::ok) {
                let Some(id) = ln.strip_prefix("{\"class\":\"").and_then(|x| x.get(..16)) else { continue };
                if !val_class(id, cfg.val_share) || per.get(id).is_some_and(|n| *n >= 4) { continue; }
                if !seen_lines.insert(super::build::sha_bytes(ln.as_bytes())) { continue; }
                if let Some(r) = parser.row_of(&ln, *tag, Some("val")) {
                    *per.entry(id.to_string()).or_default() += 1;
                    e.push(r);
                    if e.len() >= cfg.eval_rows { break 'files; }
                }
            }
        }
        if e.is_empty() {
            return Err("--val-share: no validation rows".into());
        }
        evals.insert("val_real".into(), e);
    }
    let ev_items: BTreeMap<String, Vec<Vec<RetItem>>> = match &rside {
        Some(rs) => evals.iter().map(|(k, r)| (k.clone(), eval_items(enc, &ed, r, cfg.shown_max, rs))).collect(),
        None => BTreeMap::new(),
    };
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(out.join("log.jsonl")).map_err(|e| e.to_string())?;
    let enc_desc = json!({"run": enc_run.display().to_string(), "step": l.header.step, "d": ed.d, "params": enc.count_per_seed(), "data": data.map(|d| d.display().to_string())});
    line(&mut log, json!({"event": if resumed.is_some() { "resume" } else { "start" }, "step": step, "encoder": enc_desc, "decoder": {"dims": dd, "params": dec.count_per_seed()}, "cfg": cfg,
        "vocab": {"tokens": v.len(), "library_tokens": v.lib.len()}, "eval_rows": evals.iter().map(|(k, r)| (k.clone(), r.len())).collect::<BTreeMap<_, _>>(),
        "validation": {"share": cfg.val_share, "best_on": best_key, "composed_classes_holding_a_validation_program_excluded": composed_val.len()}}));
    let t0 = Instant::now();
    let mut last_ckpt = Instant::now();
    let header = |step: u64, rows_seen: u64, real_rows: u64, composed_rows: u64, s: Vec<StreamPos>| DecHeader {
        format: FORMAT.into(), step, rows_seen, real_rows, composed_rows, dims: dd, cfg: cfg.clone(), enc_run: enc_run.display().to_string(), enc_data: data.map(|d| d.display().to_string()),
        enc_step: l.header.step, enc_dims: ed, enc_builds: l.header.builds.clone(), vocab: v.names.clone(), lib: v.lib.clone(), streams: s, best: None, best_key: Some(best_key.to_string()), rng: None, adam_t: 0, adam_steps: None, vars: vec![], adam: vec![],
    };
    let mut last = json!({});
    let mut best: Option<(f64, u64, usize)> = resumed.as_ref().and_then(|h| h.best);
    let mut patience_out = false;
    let mut diverged = false;
    // the step a resumed run starts at: its evaluation was the one before the stop
    let resume_step = resumed.as_ref().map(|h| h.step);
    let mut ret_execs = 0usize;
    if !pools_v.is_empty() {
        line(&mut log, json!({"event": "retrieval_pools", "pools": pools_v.iter().map(|p| json!({"type": p.ty.name(), "copy_pool": p.copy_pool_size, "kept": p.entries.len()})).collect::<Vec<_>>(), "cfg": cfg.ret}));
    }
    let (mut acc_tok, mut acc_ok, mut acc_loss, mut acc_n) = (0usize, 0usize, 0.0f64, 0usize);
    loop {
        // a STOP file in the run directory: checkpoint and exit (a resumed run continues from it)
        let stop_file = out.join("STOP").exists();
        let mut stop = stop_file || diverged || cfg.steps.is_some_and(|s| step >= s) || t0.elapsed().as_secs_f64() > cfg.minutes * 60.0;
        // a scheduled evaluation counts toward patience; the one at the resume step repeats the
        // evaluation before the stop and is skipped (a stop's own evaluation is read, not counted)
        let scheduled = step % cfg.eval_every == 0 && resume_step != Some(step);
        if scheduled || stop {
            let ev: BTreeMap<String, J> = evals.iter().map(|(k, r)| (k.clone(), evaluate_r(enc, &ed, &dec, &dd, &v, r, cfg.shown_max, ev_items.get(k).map(|x| x.as_slice())))).collect();
            // keep-best on the held-out real loss (or the validation rows'); a non-finite loss
            // (written as null) is no improvement
            let hl = ev.get(best_key).filter(|e| e["rows"].as_u64().unwrap_or(0) > 0).map(|e| e["loss"].as_f64().unwrap_or(f64::NAN));
            let mut improved = false;
            if let (true, true, Some(hl)) = (cfg.keep_best, scheduled, hl) {
                match best {
                    Some((b, _, _)) if !hl.is_finite() || hl >= b => { if let Some(x) = best.as_mut() { x.2 += 1; } }
                    None if !hl.is_finite() => {}
                    _ => { best = Some((hl, step, 0)); improved = true; }
                }
            }
            if improved {
                match save_as(&out.join("best"), &DecHeader { best, rng: Some(super::stream::RngState::of(&rng)), ..header(step, rows_seen, real_rows, composed_rows, positions(&s_real, &s_gen, &s_comp, cfg.composed_share)) }, &dec, &opt) {
                    Ok(d) => line(&mut log, json!({"event": "best", "step": step, "on": best_key, "loss": hl, "dir": d.display().to_string()})),
                    Err(e) => line(&mut log, json!({"event": "best_save_failed", "step": step, "why": e})),
                }
            }
            patience_out = cfg.patience > 0 && best.is_some_and(|b| b.2 >= cfg.patience);
            stop |= patience_out;
            last = json!({"event": "eval", "step": step, "best": best, "retrieval_executions": ret_execs, "rows_seen": rows_seen, "real_rows": real_rows, "composed_rows": composed_rows, "elapsed_s": t0.elapsed().as_secs_f64(), "eval": ev,
                "train_window": {"loss": acc_loss / acc_n.max(1) as f64, "token_accuracy": acc_ok as f64 / acc_tok.max(1) as f64},
                "refused_programs": parser.refused.borrow().clone(), "streams": {"real": s_real.counts, "generated": s_gen.counts, "composed": s_comp.counts}});
            if stop && !ev_items.is_empty() {
                // controls at the run's end: no retrieved programs, and each row given the
                // retrieval of the next row with the same signature
                let mut ctl: BTreeMap<String, J> = BTreeMap::new();
                for (k, r) in &evals {
                    let Some(it) = ev_items.get(k) else { continue };
                    let none: Vec<Vec<RetItem>> = vec![Vec::new(); it.len()];
                    let rot: Vec<Vec<RetItem>> = (0..r.len()).map(|i| {
                        (1..r.len()).map(|d| (i + d) % r.len()).find(|&j| r[j].target.sig == r[i].target.sig).map_or_else(Vec::new, |j| it[j].clone())
                    }).collect();
                    ctl.insert(format!("{k}_no_retrieval"), evaluate_r(enc, &ed, &dec, &dd, &v, r, cfg.shown_max, Some(&none)));
                    ctl.insert(format!("{k}_other_rows_retrieval"), evaluate_r(enc, &ed, &dec, &dd, &v, r, cfg.shown_max, Some(&rot)));
                }
                last["controls"] = json!(ctl);
            }
            line(&mut log, last.clone());
            println!("{last}");
            acc_tok = 0; acc_ok = 0; acc_loss = 0.0; acc_n = 0;
        }
        if (stop && !diverged) || last_ckpt.elapsed().as_secs_f64() > cfg.ckpt_minutes * 60.0 {
            match save(out, &DecHeader { best, rng: Some(super::stream::RngState::of(&rng)), ..header(step, rows_seen, real_rows, composed_rows, positions(&s_real, &s_gen, &s_comp, cfg.composed_share)) }, &dec, &opt) {
                Ok(d) => {
                    line(&mut log, json!({"event": "ckpt", "step": step, "dir": d.display().to_string()}));
                    let removed = ckpt::prune(out, KEEP_CKPTS);
                    if !removed.is_empty() { line(&mut log, json!({"event": "ckpt_removed", "dirs": removed})); }
                }
                Err(e) => line(&mut log, json!({"event": "ckpt_save_failed", "step": step, "why": e})),
            }
            last_ckpt = Instant::now();
        }
        if stop {
            if stop_file {
                let _ = std::fs::remove_file(out.join("STOP"));
                line(&mut log, json!({"event": "stopped", "step": step}));
            }
            if patience_out {
                line(&mut log, json!({"event": "early_stop", "step": step, "best": best}));
            }
            if diverged {
                line(&mut log, json!({"event": "diverged", "step": step, "best": best}));
            }
            break;
        }
        let mut rows = Vec::with_capacity(cfg.batch);
        for _ in 0..cfg.batch {
            let x = rng.gen::<f64>();
            let real = x < cfg.real_share;
            let comp = !real && x < cfg.real_share + cfg.composed_share;
            real_rows += u64::from(real);
            composed_rows += u64::from(comp);
            rows.push(if real { s_real.next() } else if comp { s_comp.next() } else { s_gen.next() });
        }
        rows_seen += rows.len() as u64;
        let sets: Vec<Vec<Pair>> = rows.iter().map(|r| shown_subset(r, cfg.shown_min, cfg.shown_max, &mut rng)).collect();
        let sr: Vec<&[Pair]> = sets.iter().map(|s| s.as_slice()).collect();
        let mut c = cond(enc, &ed, &sr);
        if let Some(rs) = &rside {
            let tr: Vec<(&Target, u32)> = rows.iter().map(|r| (&r.target, r.class)).collect();
            let (items, n) = batch_ret(enc, &ed, rs.pools, rs.lib, rs.cfg, &c, &sets, &tr, Some(&mut rng));
            ret_execs += n;
            c = c.with_ret(items);
        }
        let lifted = dec.lifted();
        let ts: Vec<&Target> = rows.iter().map(|r| &r.target).collect();
        let drop = (cfg.dropout > 0.0).then_some(Drop { p: cfg.dropout, seed: cfg.seed ^ step });
        let o = tf_loss_d(&lifted, &dd, &v, &c, &ts, drop);
        let lv = o.loss.clone().untracked().to_vec_f64()[0];
        if !lv.is_finite() {
            // no update from a non-finite loss; the run ends at the next turn (best/ kept)
            diverged = true;
            continue;
        }
        acc_loss += lv; acc_n += 1; acc_tok += o.tokens; acc_ok += o.correct;
        let g = o.loss.sum().backward();
        let warm = ((step + 1) as f64 / cfg.warmup.max(1) as f64).min(1.0);
        let decay = cfg.steps.map_or(1.0, |s| 1.0 - 0.9 * (step as f64 / s.max(1) as f64).min(1.0));
        opt.step(&mut dec, lifted.grads(&g), warm * decay);
        step += 1;
        if step % 50 == 0 {
            line(&mut log, json!({"step": step, "loss": lv, "token_accuracy": o.correct as f64 / o.tokens.max(1) as f64, "lr_scale": warm * decay, "elapsed_s": t0.elapsed().as_secs_f64()}));
        }
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::dec_model::tests::tiny;

    /// The validation share takes about its share of class ids, the same ones every time, none at 0.
    #[test]
    fn val_share_is_a_fixed_share() {
        let ids: Vec<String> = (0..20000u64).map(|i| format!("{:016x}", i.wrapping_mul(0x2545_f491_4f6c_dd1d))).collect();
        let n = ids.iter().filter(|id| val_class(id, 0.05)).count();
        assert!((800..1200).contains(&n), "{n}");
        assert!(ids.iter().all(|id| val_class(id, 0.05) == val_class(id, 0.05) && !val_class(id, 0.0)));
        assert!(!val_class("not hex", 0.5));
    }
    use crate::wm::model::encoder_vars;

    /// A decoder checkpoint saves and resumes exactly; without one the decoder starts fresh; the
    /// header's vocabulary rebuilds.
    #[test]
    fn checkpoints_resume_and_fresh_start() {
        let (_, enc, v, dd) = tiny();
        let out = std::env::temp_dir().join(format!("wm_dec_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        let (vars, opt, h) = start(&out, &dd, 9, 1e-3).unwrap();
        assert!(h.is_none());
        assert_eq!(vars.names(), init_dec_vars(&dd, 9).names());
        assert!(encoder_vars(&vars).is_empty() && vars.iter().all(|(n, _)| n.starts_with("dec.")));
        assert!(enc.iter().all(|(n, _)| !n.starts_with("dec.")), "the encoder's map holds no decoder var");
        let ed = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 24, vocab: 1 };
        let hd = DecHeader { format: FORMAT.into(), step: 7, rows_seen: 70, real_rows: 30, composed_rows: 0, best_key: None, rng: None, dims: dd, cfg: DecCfg::default(), enc_run: "runs/x".into(), enc_data: None, enc_step: 3, enc_dims: ed, enc_builds: vec![],
            vocab: v.names.clone(), lib: v.lib.clone(), streams: vec![], best: None, adam_t: 0, adam_steps: None, vars: vec![], adam: vec![] };
        save(&out, &hd, &vars, &opt).unwrap();
        let (back, _, h) = start(&out, &dd, 1, 1e-3).unwrap();
        assert_eq!(h.unwrap().step, 7);
        for (a, b) in vars.iter().zip(back.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_vec(), b.1.to_vec());
        }
        let l = load_dec(&out).unwrap();
        assert_eq!(l.vocab.names, v.names);
        assert_eq!(l.vocab.kinds, v.kinds);
        let mut wrong = dd;
        wrong.layers += 1;
        assert!(start(&out, &wrong, 1, 1e-3).is_err());
        std::fs::remove_dir_all(&out).unwrap();
    }

    /// Adam's per-var step counts survive a save and resume (EN-3); a checkpoint written before
    /// the per-var counts (no `adam_steps` in its header) resumes every var at the global count.
    #[test]
    fn decoder_resume_keeps_adam_per_var_steps_en3() {
        let (_, _, v, dd) = tiny();
        let out = std::env::temp_dir().join(format!("wm_dec_steps_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        let (vars, mut opt, _) = start(&out, &dd, 9, 1e-3).unwrap();
        let n = vars.len();
        assert!(n >= 2);
        let steps: Vec<u64> = (0..n as u64).map(|i| 5 - i % 3).collect();
        let (m, vv, _) = opt.state();
        let (m, vv) = (m.to_vec(), vv.to_vec());
        opt.try_set_state(m, vv, 5, steps.clone()).unwrap();
        let ed = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 24, vocab: 1 };
        let hd = DecHeader { format: FORMAT.into(), step: 7, rows_seen: 70, real_rows: 30, composed_rows: 0, best_key: None, rng: None, dims: dd, cfg: DecCfg::default(), enc_run: "runs/x".into(), enc_data: None, enc_step: 3, enc_dims: ed, enc_builds: vec![],
            vocab: v.names.clone(), lib: v.lib.clone(), streams: vec![], best: None, adam_t: 0, adam_steps: None, vars: vec![], adam: vec![] };
        let dir = save(&out, &hd, &vars, &opt).unwrap();
        let (_, back, _) = start(&out, &dd, 1, 1e-3).unwrap();
        assert_eq!(back.steps(), steps.as_slice());
        assert_eq!(back.state().2, 5);
        // the header of a checkpoint written before the per-var counts
        let p = dir.join("header.json");
        let mut j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        j.as_object_mut().unwrap().remove("adam_steps");
        std::fs::write(&p, j.to_string()).unwrap();
        let (_, old, _) = start(&out, &dd, 1, 1e-3).unwrap();
        assert_eq!(old.steps(), vec![5; n].as_slice());
        std::fs::remove_dir_all(&out).unwrap();
    }

    /// Keep-best or patience without a validation share is refused before anything is read.
    #[test]
    fn selection_without_a_validation_share_is_refused() {
        let with = |keep_best: bool, patience: usize, val_share: f64| DecCfg { keep_best, patience, val_share, ..DecCfg::default() };
        assert!(check_selection(&with(true, 0, 0.0)).is_err());
        assert!(check_selection(&with(false, 4, 0.0)).is_err());
        assert!(check_selection(&with(true, 4, 0.05)).is_ok());
        assert!(check_selection(&with(false, 0, 0.0)).is_ok() && check_selection(&DecCfg::default()).is_ok());
        let out = std::env::temp_dir().join(format!("wm_dec_sel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let e = train(Path::new("no-such-run"), None, &out, tiny().3, with(true, 4, 0.0)).unwrap_err();
        assert!(e.contains("--val-share"), "{e}");
        assert!(!out.exists(), "refused before the output folder is made");
    }

    /// With retrieval, the pools leave out exactly the validation classes (real or expert-iteration
    /// ones under the share) and the composed classes that hold one; nothing at share 0.
    #[test]
    fn retrieval_pools_leave_out_the_validation_classes() {
        let ids: Vec<String> = (0..4000u64).map(|i| format!("{:016x}", i.wrapping_mul(0x2545_f491_4f6c_dd1d))).collect();
        let none = std::collections::HashSet::new();
        for src in ["real", "given", "library", "trace", "bank", "ei"] {
            let n = ids.iter().filter(|id| ret_pool_skips(id, src, None, 0.1, &none)).count();
            assert_eq!(n, ids.iter().filter(|id| val_class(id, 0.1)).count(), "{src}");
            assert!(n > 0 && ids.iter().all(|id| !ret_pool_skips(id, src, None, 0.0, &none)));
        }
        for src in ["generated", "composed", "mutated"] {
            assert!(ids.iter().all(|id| !ret_pool_skips(id, src, Some(1), 0.1, &none)), "{src}");
        }
        let held: std::collections::HashSet<u32> = [7].into_iter().collect();
        let gen_id = ids.iter().find(|id| !val_class(id, 0.1)).unwrap();
        assert!(ret_pool_skips(gen_id, "composed", Some(7), 0.1, &held) && !ret_pool_skips(gen_id, "composed", Some(8), 0.1, &held));
    }

    #[test]
    fn refusal_reasons() {
        assert_eq!(reason("no decoder token t_s0099"), "no decoder token t_*");
        assert_eq!(reason("special form table"), "special form table");
        assert_eq!(reason("add at Val(Int): longer than 128"), "longer than max_len");
    }
}
