//! Readouts of a world-model checkpoint on held-out data: its predictions, made in
//! embedding space, turned into checkable answers by retrieval, the usual evaluation of
//! joint-embedding models. Diagnostics only.
//!
//! - **Examples → behaviour (task 1):** per held-out class, P1(E(shown pairs)) of one of its task-1
//!   rows ranks a pool of classes by cosine against each one's E′(hidden pairs).
//! - **Examples → program (task 3, the whole program masked):** P3 at a lone `_mask` token, with the
//!   shown pairs as the behaviour, ranks the pool by cosine against each class's P′(its cheapest
//!   program, the class representative).
//! - The pool: every held-out class with a task-1 row, and as many training classes (at least
//!   `min_pool` in all); the rank of the true class, top-1 and top-10, the median, and chance.
//! - **Program and input → output (task 2):** per held-out task-2 row, P2 at the root ranks the
//!   true output's V′ against 99 other rows' outputs of the same type (distinct values); top-1,
//!   top-5, chance 1%.
//! - Examples: held-out classes with their shown pairs, the true program and the top 5 distinct
//!   program texts retrieved (a text on several input types is one entry, with its types; ranks stay
//!   by class).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::ckpt;
use super::model::Dims;
use super::stream::{prog_of, sample, Manifest, Table, Tag};
use super::tasks::{task1, task2, task3, Pair, Row1, Row2, Row3};
use super::train::{chunks2, Header};
use super::value::Val;
use crate::nn::VarMap;

/// A checkpoint's model and the table of its builds.
pub struct Loaded {
    pub header: Header,
    pub vars: VarMap,
    pub target: VarMap,
    pub table: Table,
    pub manifests: Vec<Manifest>,
}

impl Loaded {
    /// Whether class `id` is a training class of the table (no part holds it out; the design's
    /// moves hold training classes of earlier parts out).
    pub fn train_class(&self, id: &str) -> bool {
        self.table.class_index(id).is_some_and(|c| !self.table.heldout[c as usize])
    }
}

/// The newest checkpoint of the run at `run`.
pub fn load(run: &Path) -> Result<Loaded, String> {
    load_on(run, None)
}

/// As `load`; with `version` (a dataset version directory), the checkpoint's builds are read from
/// the version's parts: its first parts must have the builds' manifests (sha256), in order. The
/// version's later parts are read after them as further builds (`manifests` is then longer than
/// `header.builds`).
pub fn load_on(run: &Path, version: Option<&Path>) -> Result<Loaded, String> {
    // a checkpoint directory itself (for example a run's `best/`), or the run's newest checkpoint
    let c = if run.join("header.json").exists() { run.to_path_buf() } else { ckpt::latest(run).ok_or_else(|| format!("{}: no checkpoint", run.display()))? };
    let mut header: Header = serde_json::from_str(&std::fs::read_to_string(c.join("header.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut extra: Vec<std::path::PathBuf> = Vec::new();
    if let Some(vd) = version {
        let st = super::store::Store::open(vd.parent().ok_or("a version directory")?)?;
        let v = st.load(&vd.file_name().unwrap().to_string_lossy())?;
        let parts = st.part_dirs(&v)?;
        if parts.len() < header.builds.len() {
            return Err(format!("{}: {} parts for {} builds", v.name, parts.len(), header.builds.len()));
        }
        // the builds' manifests where the checkpoint read them (a part is the same file, linked)
        // (or the same store part by its store-relative path, from any root)
        for (i, b) in header.builds.iter().enumerate() {
            if super::stream::same_part(b, &parts[i].display().to_string()) { continue; }
            if super::store::file_sha(&Path::new(b).join("manifest.json"))? != v.parts[i].manifest_sha256 {
                return Err(format!("{}: part {} is not the checkpoint's build {}", v.name, v.parts[i].name, header.builds[i]));
            }
        }
        extra = parts[header.builds.len()..].to_vec();
        header.builds = parts[..header.builds.len()].iter().map(|p| p.display().to_string()).collect();
        header.config.data.push(serde_json::json!({"version": v.name, "sha256": v.sha256, "read_by": "readout", "parts_after_the_encoders_builds": extra.len()}));
    }
    let mut table = Table::new(header.dims.max_t);
    let mut manifests = Vec::new();
    for (i, b) in header.builds.iter().enumerate() {
        let m = Manifest::open(Path::new(b))?;
        table.add(&m, i as u16)?;
        manifests.push(m);
    }
    if table.vocab.names() != header.vocab.as_slice() {
        return Err("the builds give another vocabulary than the checkpoint's".into());
    }
    // a version's parts after the encoder's builds (the design: split moves, composed and expert
    // iteration rows) are read after them, as further builds; they must not grow the vocabulary
    for (k, p) in extra.iter().enumerate() {
        let m = Manifest::open(p)?;
        table.add(&m, (header.builds.len() + k) as u16)?;
        manifests.push(m);
    }
    if table.vocab.names() != header.vocab.as_slice() {
        return Err("a part after the encoder's builds adds tokens the encoder cannot read".into());
    }
    let vars = ckpt::varmap(ckpt::read_bin(&c.join("vars.bin"), &header.vars)?);
    let target = ckpt::varmap(ckpt::read_bin(&c.join("target.bin"), &header.target)?);
    Ok(Loaded { header, vars, target, table, manifests })
}

pub fn unit_rows(z: &[f32], d: usize) -> Vec<Vec<f32>> {
    z.chunks(d).map(|r| {
        let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        r.iter().map(|x| x / n).collect()
    }).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The 1-based rank of candidate `truth` for query `q` among `keys` (ties counted against it).
pub fn rank(q: &[f32], keys: &[Vec<f32>], truth: usize) -> usize {
    let s = dot(q, &keys[truth]);
    1 + keys.iter().enumerate().filter(|(j, k)| *j != truth && dot(q, k) >= s).count()
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Ranks {
    pub queries: usize,
    pub pool: usize,
    pub k: usize,
    pub top1: f64,
    pub top_k: f64,
    pub median_rank: f64,
    pub chance_top1: f64,
    pub chance_top_k: f64,
    pub chance_median_rank: f64,
}

pub fn ranks(r: &mut [usize], pool: usize, k: usize) -> Ranks {
    r.sort_unstable();
    let n = r.len().max(1) as f64;
    let at = |k: usize| r.iter().filter(|x| **x <= k).count() as f64 / n;
    let med = if r.is_empty() { f64::NAN } else if r.len() % 2 == 1 { r[r.len() / 2] as f64 } else { (r[r.len() / 2 - 1] + r[r.len() / 2]) as f64 / 2.0 };
    Ranks { queries: r.len(), pool, k, top1: at(1), top_k: at(k), median_rank: med, chance_top1: 1.0 / pool as f64, chance_top_k: k as f64 / pool as f64, chance_median_rank: (pool as f64 + 1.0) / 2.0 }
}

pub fn text(v: &Val) -> String {
    match v {
        Val::Int(i) => i.to_string(),
        Val::Bool(b) => b.to_string(),
        Val::Str(s) => format!("{s:?}"),
        Val::List(l) => format!("[{}]", l.iter().map(text).collect::<Vec<_>>().join(", ")),
        Val::Fail => "fail".into(),
        Val::None => "none".into(),
    }
}

pub fn kind(v: &Val) -> &'static str {
    match v {
        Val::Int(_) => "int",
        Val::Bool(_) => "bool",
        Val::Str(_) => "str",
        Val::List(_) => "list",
        Val::Fail => "fail",
        Val::None => "none",
    }
}

/// A class's type as text: `int,int -> int`.
fn sig_text(j: &J) -> String {
    let sig: Vec<&str> = j["sig"].as_array().map(|a| a.iter().filter_map(J::as_str).collect()).unwrap_or_default();
    format!("{} -> {}", sig.join(","), j["ret"].as_str().unwrap_or("?"))
}

/// The first `n` distinct texts of a ranked list (`sc` sorted by score, best first), each with every
/// candidate of that text among the ranked ones above the `n`-th text (the best first). Ranks stay by
/// class; only the shown list merges a program text over its input types.
fn distinct_top(sc: &[(f32, usize)], n: usize, text: impl Fn(usize) -> String) -> Vec<Vec<usize>> {
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    for &(_, j) in sc {
        let t = text(j);
        if let Some(x) = out.iter_mut().find(|x| x.0 == t) {
            x.1.push(j);
        } else if out.len() < n {
            out.push((t, vec![j]));
        } else {
            break;
        }
    }
    out.into_iter().map(|x| x.1).collect()
}

fn pair_text(p: &Pair) -> String {
    format!("({}) -> {}", p.0.iter().map(text).collect::<Vec<_>>().join(", "), text(&p.1))
}

/// One task-1 row per class of `split`, the first of each class in the builds' shards, at most `cap`
/// (a retired shard is skipped).
pub fn class_rows(l: &Loaded, split: &str, cap: usize) -> Vec<Row1> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (i, m) in l.manifests.iter().enumerate() {
        let tag = Tag { build: i as u16, heldout: split == "heldout" };
        for f in m.files("task1", split) {
            let Ok(file) = std::fs::File::open(&f) else { continue };
            for line in BufReader::new(file).lines() {
                if out.len() >= cap { return out; }
                if let Some(r) = l.table.parse1(&line.unwrap(), tag) {
                    if seen.insert(r.class) { out.push(r); }
                }
            }
        }
    }
    out
}

/// The validation retrieval readout (the design, checkpoint choice for a run trained with a
/// validation share): queries are one task-1 row of each validation class (real training classes
/// under `stream::val_class` at `share`, up to `n_val`), from the parts' training evaluation files
/// and then, newest part first, their training shards; the pool is those classes and as many other
/// training classes (one row each, from the training evaluation files) to `min_pool` in all.
/// Examples → behaviour (P1 against E′ of each pool class's hidden pairs) and examples → program
/// by the contrastive heads, top-1 and top-10. The held-out worlds are not read. The rows are
/// chosen by the table and the files alone, so every checkpoint of a run is read on the same ones.
pub fn val_readout(l: &Loaded, share: f64, n_val: usize, min_pool: usize) -> J {
    let (d, t, tg, vars) = (&l.header.dims, &l.table, &l.target, &l.vars);
    let ids = t.class_ids();
    let is_val = |c: u32| !t.heldout[c as usize] && super::comp::is_real(&t.source[c as usize]) && super::stream::val_class(&ids[c as usize], share);
    let (mut val, mut other): (Vec<Row1>, Vec<Row1>) = (Vec::new(), Vec::new());
    let mut seen = HashSet::new();
    let mut files: Vec<(std::path::PathBuf, Tag, bool)> = l.manifests.iter().enumerate().filter_map(|(i, m)| m.eval_file("task1", "train").map(|f| (f, Tag { build: i as u16, heldout: false }, true))).collect();
    for (i, m) in l.manifests.iter().enumerate().rev() {
        files.extend(m.files("task1", "train").into_iter().map(|f| (f, Tag { build: i as u16, heldout: false }, false)));
    }
    for (f, tag, eval) in &files {
        if val.len() >= n_val && (other.len() + val.len() >= min_pool || !eval) { if !eval { break; } continue; }
        let Ok(file) = std::fs::File::open(f) else { continue };
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let Some(r) = t.parse1(&line, *tag) else { continue };
            if !seen.insert(r.class) { continue; }
            if is_val(r.class) {
                if val.len() < n_val { val.push(r); }
            } else if *eval && val.len() + other.len() < min_pool.max(n_val * 2) {
                other.push(r);
            }
        }
    }
    let nv = val.len();
    other.truncate(min_pool.saturating_sub(nv));
    let pool: Vec<&Row1> = val.iter().chain(other.iter()).collect();
    let b = 64;
    let (mut q1, mut k1) = (Vec::new(), Vec::new());
    for c in chunks2(&pool, b) {
        let o = task1(vars, tg, d, c);
        q1.extend(o.pred_z.to_vec());
        k1.extend(o.tgt_z.to_vec());
    }
    let (q1, k1) = (unit_rows(&q1, d.d), unit_rows(&k1, d.d));
    let mut r1: Vec<usize> = (0..nv).map(|i| rank(&q1[i], &k1, i)).collect();
    let heads = vars.get("nce.set.out").is_some();
    let mut rn: Vec<usize> = Vec::new();
    if heads {
        let (mut qn, mut kn) = (Vec::new(), Vec::new());
        let shown: Vec<&[Pair]> = pool.iter().map(|r| r.shown.as_slice()).collect();
        for c in chunks2(&shown, b) { qn.extend(super::tasks::nce_sets(vars, d, c).untracked().to_vec()); }
        let kp: Vec<&super::tasks::Prog> = pool.iter().map(|r| &t.progs[r.class as usize]).collect();
        for c in chunks2(&kp, b) { kn.extend(super::tasks::nce_progs(vars, d, c).untracked().to_vec()); }
        let (qn, kn) = (unit_rows(&qn, d.d), unit_rows(&kn, d.d));
        rn = (0..nv).map(|i| rank(&qn[i], &kn, i)).collect();
    }
    json!({
        "checkpoint": {"step": l.header.step, "params": l.vars.count_per_seed()},
        "val_share": share, "val_classes": nv, "pool": pool.len(),
        "examples_to_behaviour": ranks(&mut r1, pool.len(), 10),
        "examples_to_program_nce": if heads { json!(ranks(&mut rn, pool.len(), 10)) } else { J::Null },
    })
}

/// Every readout on the newest checkpoint of `run`; `examples` held-out classes shown in text.
pub fn readout(run: &Path, min_pool: usize, examples: usize, seed: u64) -> Result<J, String> {
    let l = load(run)?;
    let (d, t, tg, vars): (&Dims, &Table, &VarMap, &VarMap) = (&l.header.dims, &l.table, &l.target, &l.vars);
    let b = 64;
    // one task-1 row per class: every held-out class, then as many training classes
    let first_rows = |split: &str, cap: usize| class_rows(&l, split, cap);
    let held = first_rows("heldout", usize::MAX);
    let train = first_rows("train", held.len().max(min_pool.saturating_sub(held.len())));
    let pool: Vec<&Row1> = held.iter().chain(train.iter()).collect();
    // task 1: queries and keys
    let (mut q1, mut k1) = (Vec::new(), Vec::new());
    for c in chunks2(&pool, b) {
        let o = task1(vars, tg, d, c);
        q1.extend(o.pred_z.to_vec());
        k1.extend(o.tgt_z.to_vec());
    }
    let (q1, k1) = (unit_rows(&q1, d.d), unit_rows(&k1, d.d));
    // task 3 with the whole program masked: queries from the shown pairs, keys the class programs
    let mask = prog_of(&t.vocab, &t.vocab.tokens(super::tokens::MASK).unwrap());
    let rows3: Vec<Row3> = pool.iter().map(|r| Row3 { class: r.class, masked: mask.clone(), mask_pos: 0, target: t.progs[r.class as usize].clone(), behaviour: r.shown.clone() }).collect();
    let (mut q3, mut k3) = (Vec::new(), Vec::new());
    for c in chunks2(&rows3, b) {
        let o = task3(vars, tg, d, &c.iter().collect::<Vec<_>>());
        q3.extend(o.pred_z.to_vec());
        k3.extend(o.tgt_z.to_vec());
    }
    let (q3, k3) = (unit_rows(&q3, d.d), unit_rows(&k3, d.d));
    let nh = held.len();
    let mut r1: Vec<usize> = (0..nh).map(|i| rank(&q1[i], &k1, i)).collect();
    let mut r3: Vec<usize> = (0..nh).map(|i| rank(&q3[i], &k3, i)).collect();
    let n_pool = pool.len();
    // task 2: held-out rows, the root's prediction against 99 other outputs of the same type
    let mut rows2: Vec<Row2> = Vec::new();
    for (i, m) in l.manifests.iter().enumerate() {
        let tag = Tag { build: i as u16, heldout: true };
        rows2.extend(sample(&m.files("task2", "heldout"), 4000, seed, |line, u| t.parse2(line, tag, u)).0);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut q2, mut k2, mut outs) = (Vec::new(), Vec::new(), Vec::new());
    for c in chunks2(&rows2, b) {
        let o = task2(vars, tg, d, &t.progs, &c.iter().collect::<Vec<_>>(), 1, &mut rng);
        q2.extend(o.pred_z.to_vec());
        k2.extend(o.tgt_z.to_vec());
        outs.extend(c.iter().map(|r| r.nodes.iter().find(|n| n.root).map(|n| n.vals[0].clone()).unwrap()));
    }
    let (q2, k2) = (unit_rows(&q2, d.d), unit_rows(&k2, d.d));
    let mut by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, v) in outs.iter().enumerate() {
        by.entry(kind(v)).or_default().push(i);
    }
    let mut r2 = Vec::new();
    let mut per_kind: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for i in 0..outs.len() {
        let mut others: Vec<usize> = by[kind(&outs[i])].clone();
        others.shuffle(&mut rng);
        let mut vals_seen = HashSet::from([text(&outs[i])]);
        let mut cand = vec![i];
        for j in others {
            if cand.len() == 100 { break; }
            if vals_seen.insert(text(&outs[j])) { cand.push(j); }
        }
        if cand.len() < 100 { continue; }
        let keys: Vec<Vec<f32>> = cand.iter().map(|&j| k2[j].clone()).collect();
        let rk = rank(&q2[i], &keys, 0);
        r2.push(rk);
        per_kind.entry(kind(&outs[i])).or_default().push(rk);
    }
    // examples: held-out classes in text, with the top 5 programs retrieved from their shown pairs
    let mut prog_text: HashMap<u32, String> = HashMap::new();
    let mut prog_ty: HashMap<u32, String> = HashMap::new();
    let mut prog_src: HashMap<u32, String> = HashMap::new();
    let wanted: HashSet<u32> = pool.iter().map(|r| r.class).collect();
    for m in &l.manifests {
        for split in ["train", "heldout"] {
            for f in m.files("classes", split) {
                for line in BufReader::new(std::fs::File::open(&f).unwrap()).lines() {
                    let j: J = serde_json::from_str(&line.unwrap()).unwrap();
                    if let Some(c) = t.class_index(j["class"].as_str().unwrap()) {
                        if wanted.contains(&c) {
                            prog_text.entry(c).or_insert_with(|| j["program"].as_str().unwrap().to_string());
                            prog_ty.entry(c).or_insert_with(|| sig_text(&j));
                            prog_src.entry(c).or_insert_with(|| j["source"].as_str().unwrap_or("").to_string());
                        }
                    }
                }
            }
        }
    }
    let mut pick: Vec<usize> = (0..nh).collect();
    pick.shuffle(&mut ChaCha8Rng::seed_from_u64(seed ^ 5));
    let ex: Vec<J> = pick.into_iter().take(examples).map(|i| {
        let mut sc: Vec<(f32, usize)> = k3.iter().enumerate().map(|(j, k)| (dot(&q3[i], k), j)).collect();
        sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let c = held[i].class;
        let top = distinct_top(&sc, 5, |j| prog_text.get(&pool[j].class).cloned().unwrap_or_default());
        json!({"class_rank_task1": r1[i], "program_rank_task3": r3[i], "shown": held[i].shown.iter().map(pair_text).collect::<Vec<_>>(),
               "true_program": prog_text.get(&c), "true_type": prog_ty.get(&c),
               "top5": top.iter().map(|js| {
                   let j = js[0];
                   let types: Vec<&String> = js.iter().filter_map(|j| prog_ty.get(&pool[*j].class)).collect();
                   json!({"program": prog_text.get(&pool[j].class), "types": types, "cos": sc.iter().find(|x| x.1 == j).unwrap().0, "held_out": js.iter().any(|j| *j < nh), "true": js.contains(&i)})
               }).collect::<Vec<_>>()})
    }).collect();
    // the held-out queries' ranks by their class's source (given programs apart)
    let mut by_src: BTreeMap<String, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for i in 0..nh {
        let e = by_src.entry(prog_src.get(&held[i].class).cloned().unwrap_or_default()).or_default();
        e.0.push(r1[i]);
        e.1.push(r3[i]);
    }
    let by_source: BTreeMap<String, J> = by_src.into_iter().map(|(k, (mut a, mut b))| (k, json!({"task1": ranks(&mut a, n_pool, 10), "task3": ranks(&mut b, n_pool, 10)}))).collect();
    let r2_all = ranks(&mut r2, 100, 5);
    let kinds: BTreeMap<&str, Ranks> = per_kind.into_iter().map(|(k, mut v)| (k, ranks(&mut v, 100, 5))).collect();
    Ok(json!({
        "checkpoint": {"step": l.header.step, "rows_seen": l.header.rows_seen, "d": d.d, "builds": l.header.builds, "data": l.header.config.data},
        "pool": {"heldout_classes": nh, "train_classes": train.len()},
        "task1_examples_to_behaviour": ranks(&mut r1, n_pool, 10),
        "task3_examples_to_program": ranks(&mut r3, n_pool, 10),
        "by_source": by_source,
        "task2_root_value": {"rows": rows2.len(), "ranked": r2_all, "by_output_type": kinds, "pool": "the true output and 99 distinct other outputs of its type"},
        "examples": ex,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_count_ties_against_the_truth() {
        let keys = unit_rows(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0], 2);
        // query along x: candidates 0 and 3 tie at the top, 2 next
        assert_eq!(rank(&keys[0], &keys, 0), 2);
        assert_eq!(rank(&keys[0], &keys, 2), 3);
        assert_eq!(rank(&keys[1], &keys, 1), 1);
        // the shown top list merges equal texts and keeps the best score's order
        let sc = [(0.9, 0), (0.8, 1), (0.7, 2), (0.6, 3), (0.5, 4)];
        let names = ["h0", "h0", "(neg h0)", "h0", "(abs h0)"];
        assert_eq!(distinct_top(&sc, 2, |j| names[j].to_string()), vec![vec![0, 1, 3], vec![2]]);
        assert_eq!(distinct_top(&sc, 3, |j| names[j].to_string()), vec![vec![0, 1, 3], vec![2], vec![4]]);
        let r = ranks(&mut [1, 3, 12, 2], 20, 10);
        assert_eq!((r.top1, r.top_k, r.median_rank, r.chance_top_k), (0.25, 0.75, 2.5, 0.5));
    }
}
