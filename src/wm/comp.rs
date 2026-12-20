//! Composition and decomposition: every node of a program
//! is a head (an operator or a library entry) over its children, and the step-level executions give
//! each node's and each child's values on the same inputs. In representation space, as tasks 1–3
//! (every target an EMA embedding, detached; every embedding loss 2 − 2·cos):
//!
//! - **Composition:** P_comp([T(head), E(child 1), E(child 2), E(child 3)]) against E′(the node's
//!   pairs), where T is the program encoder's token table (detached) and an absent child is zero.
//! - **Decomposition:** from E(the node's pairs), the head as a classification over the vocabulary
//!   (logits against T, detached: a tied classifier that leaves the program encoder alone), and per
//!   child slot k, P_dck([E(node), T(true head)]) against E′(child k's pairs).
//!
//! With `CompCfg::real_share`, rows are drawn by the source of their class: that share from the
//! classes of real worlds' programs (`REAL`: given, library and starter entries, trace, bank), the
//! rest from random and mutated programs. With `CompCfg::balance`, the head is classified over the
//! head vocabulary only (`head_set`: the operators and the library and abstraction tokens) and its
//! cross-entropy weighted per row by the inverse square root of the head's count among the rows
//! drawn so far (normalised over the batch).
//!
//! A row is one node of a group (`groups`): its pairs are (the program's hole values, the node's
//! value) on up to `SHOWN_C` of the class's inputs where it was reached; each child's pairs are on the
//! same inputs, where it was reached. Nodes inside a lambda have no rows and are no children; a node
//! with a lambda child, or with more than `SLOTS` children, has no row.

use std::collections::HashMap;

use rand::seq::SliceRandom;
use rand::Rng;
use serde_json::Value as J;

use super::model::{predict, rows, Dims};
use super::stream::{Table, Tag};
use super::tasks::{cos_loss, sets, Pair};
use super::value::{holes, Val};
use crate::nn::{cross_entropy, masked_cross_entropy, VarMap};
use crate::tensor::{IntTensor, Tensor};

pub const SLOTS: usize = 3;

/// The sources of real worlds' programs (the starter's entries are source `library`).
pub const REAL: [&str; 4] = ["given", "library", "trace", "bank"];

pub fn is_real(source: &str) -> bool {
    REAL.contains(&source)
}

/// A library or abstraction token (`t_s0097`, `t_a0229`; older runs `t_0012`).
pub fn is_lib_token(n: &str) -> bool {
    n.len() > 3 && n.starts_with("t_") && n[2..].trim_start_matches(|c: char| c.is_ascii_alphabetic()).chars().all(|c| c.is_ascii_digit()) && n[2..].chars().any(|c| c.is_ascii_digit())
}

/// The head vocabulary: the operators and the library and abstraction tokens, by vocabulary id.
pub fn head_set(v: &super::tokens::Vocab) -> Vec<u32> {
    v.names().iter().enumerate().filter(|(_, n)| crate::disc::lang::Prim::by_name(n).is_some() || is_lib_token(n)).map(|(i, _)| i as u32).collect()
}

/// The class id of a group line, read without parsing the line.
pub fn line_class(line: &str) -> Option<&str> {
    let i = line.find("\"class\":\"")? + 9;
    let j = line[i..].find('"')?;
    Some(&line[i..i + j])
}
pub const SHOWN_C: usize = 8;

#[derive(Clone, Debug)]
pub struct GNode {
    /// The head token (vocabulary id).
    pub head: u32,
    /// Per input, the value (None where not reached).
    pub vals: Vec<Option<Val>>,
    /// The children's node indices, in argument order (empty for a leaf).
    pub children: Vec<u16>,
    /// Whether the node can be a row: an inner node with every child recorded, at most `SLOTS`.
    pub eligible: bool,
    pub root: bool,
    /// A trivial row (`trivial_node`): a bare library call, or the class's own library token as head.
    pub trivial: bool,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub class: u32,
    pub inputs: Vec<Vec<Val>>,
    pub nodes: Vec<GNode>,
}

/// The child paths of `p` (dot-joined, "" the root).
pub fn child_path(p: &str, k: usize) -> String {
    if p.is_empty() { k.to_string() } else { format!("{p}.{k}") }
}

/// A group's nodes from per-input values by path; `head_of` and `in_tree` read the program's tokens.
pub fn group_nodes(paths: &[String], vals: Vec<Vec<Option<Val>>>, head_of: impl Fn(&str) -> Option<u32>, in_tree: impl Fn(&str) -> bool) -> Vec<GNode> {
    let ix: HashMap<&str, usize> = paths.iter().enumerate().map(|(i, p)| (p.as_str(), i)).collect();
    let mut out = Vec::with_capacity(paths.len());
    for (i, (p, v)) in paths.iter().zip(vals).enumerate() {
        let _ = i;
        let mut children = Vec::new();
        let mut ok = true;
        for k in 1..=SLOTS + 1 {
            let c = child_path(p, k);
            if !in_tree(&c) { break; }
            match ix.get(c.as_str()) {
                Some(&j) if k <= SLOTS => children.push(j as u16),
                _ => ok = false,
            }
        }
        let head = head_of(p).unwrap_or(0);
        out.push(GNode { head, vals: v, eligible: ok && !children.is_empty(), children, root: p.is_empty(), trivial: false });
    }
    out
}

/// Whether node `i` of `nodes` is a trivial row: its head a library or abstraction token over leaves
/// only (holes and constants: a bare call, `(t_s0300 h0)`), or its head one of the class's own
/// library tokens (`own`).
/// Its composition is then the token's own behaviour, read off the head alone.
pub fn trivial_node(nodes: &[GNode], i: usize, name: impl Fn(u32) -> String, own: &[String]) -> bool {
    let nd = &nodes[i];
    if nd.children.is_empty() { return false; }
    let h = name(nd.head);
    if !is_lib_token(&h) { return false; }
    own.iter().any(|t| *t == h) || nd.children.iter().all(|&c| nodes[c as usize].children.is_empty())
}

/// A group line of build `tag.build` and its split; None when the class is another build's or split's,
/// or a training class in the table's validation share.
pub fn parse_group(t: &Table, line: &str, tag: Tag) -> Option<Group> {
    parse_group_v(t, line, tag, false)
}

/// As `parse_group`; with `val`, only the training classes in the table's validation share.
pub fn parse_group_v(t: &Table, line: &str, tag: Tag, val: bool) -> Option<Group> {
    #[derive(serde::Deserialize)]
    struct Ex {
        input: J,
        v: serde_json::Map<String, J>,
    }
    #[derive(serde::Deserialize)]
    struct Raw {
        class: String,
        execs: Vec<Ex>,
    }
    let r: Raw = serde_json::from_str(line).ok()?;
    let c = t.class_index(&r.class)?;
    let ci = c as usize;
    if t.owner[ci] != tag.build || t.heldout[ci] != tag.heldout || r.execs.is_empty() || (!tag.heldout && t.is_val(c) != val) {
        return None;
    }
    let mut paths: Vec<String> = r.execs.iter().flat_map(|e| e.v.keys().cloned()).collect();
    paths.sort();
    paths.dedup();
    let vals: Vec<Vec<Option<Val>>> = paths.iter().map(|p| r.execs.iter().map(|e| e.v.get(p).map(Val::from_json)).collect()).collect();
    let prog = &t.progs[ci];
    let mut nodes = group_nodes(&paths, vals, |p| t.pos(c, p).and_then(|q| prog.ids.get(q as usize).copied()), |p| t.pos(c, p).is_some());
    let own = t.own_tokens.get(ci).map(Vec::as_slice).unwrap_or(&[]);
    for i in 0..nodes.len() {
        if nodes[i].eligible {
            nodes[i].trivial = trivial_node(&nodes, i, |h| t.vocab.name(h).to_string(), own);
        }
    }
    let inputs = r.execs.iter().map(|e| holes(&e.input, &t.sig[ci])).collect();
    Some(Group { class: c, inputs, nodes })
}

/// The eligible nodes (rows) and the trivial ones among them in the group files `files` (each
/// with its build's tag), by split, source kind (real or generated) and place (root or inner).
pub fn count_trivial(t: &Table, files: &[(std::path::PathBuf, Tag)]) -> J {
    use std::io::BufRead;
    let mut m: std::collections::BTreeMap<String, [u64; 3]> = Default::default();
    for (f, tag) in files {
        let Ok(file) = std::fs::File::open(f) else { continue };
        for line in std::io::BufReader::new(file).lines() {
            let Ok(line) = line else { continue };
            let Some(g) = parse_group(t, &line, *tag) else { continue };
            let real = if is_real(&t.source[g.class as usize]) { "real" } else { "generated" };
            let split = if tag.heldout { "heldout" } else { "train" };
            for n in g.nodes.iter().filter(|n| n.eligible) {
                let place = if n.root { "root" } else { "inner" };
                for k in [format!("{split}"), format!("{split}|{real}"), format!("{split}|{real}|{place}")] {
                    let e = m.entry(k).or_default();
                    e[0] += 1;
                    e[1] += u64::from(n.trivial);
                }
            }
            let e = m.entry(format!("groups|{}", if tag.heldout { "heldout" } else { "train" })).or_default();
            e[2] += 1;
        }
    }
    serde_json::json!(m.into_iter().map(|(k, v)| (k, serde_json::json!({"rows": v[0], "trivial": v[1], "after": v[0] - v[1], "groups": v[2]}))).collect::<serde_json::Map<_, _>>())
}

/// One composition and decomposition row.
#[derive(Clone, Debug)]
pub struct CompRow {
    pub class: u32,
    pub head: u32,
    pub root: bool,
    pub node: Vec<Pair>,
    pub children: Vec<Vec<Pair>>,
}

/// The row of node `i` of `g` on up to `n` of the inputs where it was reached (in `order`), if every
/// child was reached on one of them.
pub fn row_at(g: &Group, i: usize, order: &[usize], n: usize) -> Option<CompRow> {
    let nd = &g.nodes[i];
    if !nd.eligible { return None; }
    let at: Vec<usize> = order.iter().copied().filter(|&x| nd.vals[x].is_some()).take(n).collect();
    if at.len() < 2 { return None; }
    let node: Vec<Pair> = at.iter().map(|&x| (g.inputs[x].clone(), nd.vals[x].clone().unwrap())).collect();
    let mut children = Vec::with_capacity(nd.children.len());
    for &c in &nd.children {
        let cv = &g.nodes[c as usize].vals;
        let ps: Vec<Pair> = at.iter().filter_map(|&x| cv[x].clone().map(|v| (g.inputs[x].clone(), v))).collect();
        if ps.is_empty() { return None; }
        children.push(ps);
    }
    Some(CompRow { class: g.class, head: nd.head, root: nd.root, node, children })
}

/// A random row of `g`: the root with probability `root_p` when it has one, else a random eligible node.
pub fn draw<R: Rng>(g: &Group, rng: &mut R, root_p: f64) -> Option<CompRow> {
    draw_with(g, rng, root_p, false)
}

/// As `draw`; with `skip_trivial`, trivial nodes (`GNode::trivial`) are no rows.
pub fn draw_with<R: Rng>(g: &Group, rng: &mut R, root_p: f64, skip_trivial: bool) -> Option<CompRow> {
    let mut order: Vec<usize> = (0..g.inputs.len()).collect();
    order.shuffle(rng);
    let mut cand: Vec<usize> = (0..g.nodes.len()).filter(|&i| g.nodes[i].eligible && !(skip_trivial && g.nodes[i].trivial)).collect();
    if cand.is_empty() { return None; }
    if let Some(r) = cand.iter().position(|&i| g.nodes[i].root) {
        if rng.gen_bool(root_p) {
            if let Some(x) = row_at(g, cand[r], &order, SHOWN_C) { return Some(x); }
        }
    }
    cand.shuffle(rng);
    cand.into_iter().find_map(|i| row_at(g, i, &order, SHOWN_C))
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompWeights {
    pub comp: f64,
    pub head: f64,
    pub child: f64,
}

impl Default for CompWeights {
    fn default() -> Self {
        CompWeights { comp: 1.0, head: 0.2, child: 1.0 }
    }
}

/// The trainer's settings of the two tasks (`train::Config::comp`).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompCfg {
    pub weights: CompWeights,
    /// Rows per step (one node of each of as many groups).
    pub batch: usize,
    /// The share of rows taken at the root when it has one.
    pub root_p: f64,
    /// Groups buffered by the stream.
    pub buffer: usize,
    /// Evaluation groups per build and split.
    pub eval_groups: usize,
    /// The share of rows drawn from real worlds' programs (`REAL`); None: groups as they come.
    #[serde(default)]
    pub real_share: Option<f64>,
    /// The head over the head vocabulary, its loss weighted by inverse square-root head frequency
    /// (or, with `head_plain`, unweighted).
    #[serde(default)]
    pub balance: bool,
    /// The head loss unweighted: plain cross-entropy over the rows whose head is in the head
    /// vocabulary, summed and divided by the batch size (the frequency prior is corrected at read
    /// time by logit adjustment, from the head counts the checkpoint keeps).
    #[serde(default)]
    pub head_plain: bool,
    /// Trivial rows (`trivial_node`) are not drawn.
    #[serde(default)]
    pub drop_trivial: bool,
    /// At each evaluation, the checkpoint with the lowest held-out-real composition loss (the
    /// builds' held-out real rows, mean over rows) is kept as `best/`.
    #[serde(default)]
    pub keep_best: bool,
    /// Stop after this many evaluations without a new best (with `keep_best`).
    #[serde(default)]
    pub patience: Option<usize>,
    /// Stop when the real stream has passed over the real training groups this many times.
    #[serde(default)]
    pub max_real_passes: Option<u64>,
}

impl Default for CompCfg {
    fn default() -> Self {
        CompCfg { weights: CompWeights::default(), batch: 32, root_p: 0.25, buffer: 4000, eval_groups: 256, real_share: None, balance: false, head_plain: false, drop_trivial: false, keep_best: false, patience: None, max_real_passes: None }
    }
}

/// The group shards of build `build` under `dir` (`dir/<the build's directory name>`), by split.
pub fn group_files(dir: &std::path::Path, build: &std::path::Path, split: &str) -> Vec<std::path::PathBuf> {
    let Some(name) = build.file_name() else { return Vec::new() };
    let g = dir.join(name);
    super::groups::open(&g).map(|m| m.shards.iter().filter(|s| s.split == split).map(|s| g.join(&s.file)).collect()).unwrap_or_default()
}

/// A group line of a class whose source is real (`real` true) or generated, else None.
pub fn parse_group_of(t: &Table, line: &str, tag: Tag, real: Option<bool>) -> Option<Group> {
    if let Some(want) = real {
        let c = t.class_index(line_class(line)?)?;
        if is_real(&t.source[c as usize]) != want { return None; }
    }
    parse_group(t, line, tag)
}

/// Fixed evaluation rows of the validation classes among a training split's groups: `n` groups
/// sampled by `seed`, one row each.
pub fn eval_rows_val(t: &Table, files: &[std::path::PathBuf], tag: Tag, n: usize, seed: u64, skip_trivial: bool) -> Vec<CompRow> {
    use rand::SeedableRng;
    let (g, _) = super::stream::sample(files, n, seed, |l, _| {
        let c = t.class_index(line_class(l)?)?;
        if !t.is_val(c) { return None; }
        parse_group_v(t, l, tag, true)
    });
    let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xc0);
    g.iter().filter_map(|x| draw_with(x, &mut r, 0.25, skip_trivial)).collect()
}

/// Fixed evaluation rows of a split: `n` groups sampled by `seed`, one row each; with `real`, of
/// real or of generated classes only.
pub fn eval_rows(t: &Table, files: &[std::path::PathBuf], tag: Tag, n: usize, seed: u64, real: Option<bool>) -> Vec<CompRow> {
    eval_rows_with(t, files, tag, n, seed, real, false)
}

/// As `eval_rows`; with `skip_trivial`, no trivial rows.
pub fn eval_rows_with(t: &Table, files: &[std::path::PathBuf], tag: Tag, n: usize, seed: u64, real: Option<bool>, skip_trivial: bool) -> Vec<CompRow> {
    use rand::SeedableRng;
    let (g, _) = super::stream::sample(files, n, seed, |l, _| parse_group_of(t, l, tag, real));
    let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xc0);
    g.iter().filter_map(|x| draw_with(x, &mut r, 0.25, skip_trivial)).collect()
}

/// The losses of one batch, each `[1]`, and per-row readings (host).
pub struct CompLoss {
    pub comp: Tensor,
    pub head: Tensor,
    pub child: Tensor,
    pub comp_rows: Vec<f64>,
    pub comp_shifted: Vec<f64>,
    pub child_rows: Vec<f64>,
    /// The true head's 1-based rank among the vocabulary, per row.
    pub head_rank: Vec<usize>,
}

/// The token table, detached `[1, V, d]`.
pub fn tok_table(m: &VarMap) -> Tensor {
    m.var("enc.prog.tok").clone().detach()
}

/// The composition prediction from head ids and per-row child embeddings: `ch` `[1, C, d]` with
/// `slot[b][k]` the row of child k of row b in `ch` (None absent); `[1, B, d]`.
pub fn compose(m: &VarMap, dims: &Dims, tok: &Tensor, heads: &[u32], ch: &Tensor, slot: &[[Option<usize>; SLOTS]]) -> Tensor {
    let b = heads.len();
    let c = ch.shape()[1];
    let zero = Tensor::zeros(vec![1, 1, dims.d]).to(ch.device());
    let table = Tensor::cat(vec![ch.clone(), zero], 1);
    let idx: Vec<i64> = slot.iter().flat_map(|s| s.iter().map(|x| x.map_or(c as i64, |i| i as i64))).collect();
    let s = rows(&table, idx).reshape([1, b, SLOTS * dims.d]);
    let h = rows(tok, heads.iter().map(|&x| x as i64).collect());
    predict(m, dims, "comp", &Tensor::cat(vec![h, s], 2))
}

/// The head logits from node embeddings `e` `[1, B, d]`: `[1, B, V]` (or `[1, B, H]` against the
/// rows `heads` of the token table).
pub fn head_logits(m: &VarMap, dims: &Dims, tok: &Tensor, e: &Tensor, heads: Option<&[u32]>) -> Tensor {
    let t = match heads { Some(h) => rows(tok, h.iter().map(|&x| x as i64).collect()), None => tok.clone() };
    predict(m, dims, "dh", e).matmul(t.transpose())
}

/// The head options of a batch: the head vocabulary (ids) and per-row weights of the head loss
/// (a row whose head is outside the vocabulary has weight 0).
pub struct HeadOpts<'a> {
    pub set: &'a [u32],
    pub weight: &'a [f32],
    /// The weighted sum divided by the batch size (true), or by the sum of the weights (false).
    pub per_batch: bool,
}

/// Child slot k's prediction from node embeddings and head ids (one per row).
pub fn child_pred(m: &VarMap, dims: &Dims, tok: &Tensor, e: &Tensor, heads: &[u32], k: usize) -> Tensor {
    let h = rows(tok, heads.iter().map(|&x| x as i64).collect());
    predict(m, dims, &format!("dc{}", k + 1), &Tensor::cat(vec![e.clone(), h], 2))
}

/// The 1-based rank of `truth` in each row of `logits` (`b × v`, host), ties against it.
pub fn ranks_of(logits: &[f32], v: usize, truth: &[u32]) -> Vec<usize> {
    logits.chunks(v).zip(truth).map(|(r, &t)| {
        let s = r[t as usize];
        1 + r.iter().enumerate().filter(|(j, x)| *j != t as usize && **x >= s).count()
    }).collect()
}

pub fn task_comp(m: &VarMap, target: &VarMap, dims: &Dims, batch: &[&CompRow]) -> CompLoss {
    task_comp_with(m, target, dims, batch, None)
}

pub fn task_comp_with(m: &VarMap, target: &VarMap, dims: &Dims, batch: &[&CompRow], ho: Option<HeadOpts>) -> CompLoss {
    let b = batch.len();
    let node: Vec<&[Pair]> = batch.iter().map(|r| r.node.as_slice()).collect();
    let e = sets(m, dims, &node);
    let tgt = sets(target, dims, &node).detach();
    let mut chs: Vec<&[Pair]> = Vec::new();
    let mut slot = vec![[None; SLOTS]; b];
    let mut by_slot: [Vec<(usize, usize)>; SLOTS] = Default::default();
    for (i, r) in batch.iter().enumerate() {
        for (k, c) in r.children.iter().enumerate().take(SLOTS) {
            slot[i][k] = Some(chs.len());
            by_slot[k].push((i, chs.len()));
            chs.push(c.as_slice());
        }
    }
    let ech = sets(m, dims, &chs);
    let tch = sets(target, dims, &chs).detach();
    let tok = tok_table(m);
    let heads: Vec<u32> = batch.iter().map(|r| r.head).collect();
    // composition
    let pred = compose(m, dims, &tok, &heads, &ech, &slot);
    let per = cos_loss(&pred, &tgt);
    let comp_rows = per.clone().untracked().to_vec_f64();
    let shifted = rows(&tgt, (0..b).map(|i| ((i + b / 2) % b) as i64).collect());
    let comp_shifted = cos_loss(&pred.clone().untracked(), &shifted).untracked().to_vec_f64();
    let comp = per.sum_dim(1).reshape([1]).div_scalar(b as f64);
    // decomposition: the head
    let logits = head_logits(m, dims, &tok, &e, ho.as_ref().map(|h| h.set));
    let v = logits.shape()[2];
    let head = match &ho {
        None => {
            let ids = IntTensor::from_data(heads.iter().map(|&x| x as i64).collect(), vec![1, b, 1]);
            cross_entropy(logits.clone().reshape([1, b, 1, v]), &ids)
        }
        Some(h) => {
            // targets as positions in the head vocabulary; weight 0 for a head outside it
            let at: HashMap<u32, usize> = h.set.iter().enumerate().map(|(i, &x)| (x, i)).collect();
            let ids = IntTensor::from_data(heads.iter().map(|x| at.get(x).copied().unwrap_or(0) as i64).collect(), vec![1, b, 1]);
            let w: Vec<f32> = heads.iter().zip(h.weight).map(|(x, &w)| if at.contains_key(x) { w } else { 0.0 }).collect();
            let wt = Tensor::from_data(w.clone(), vec![1, b, 1]).to(logits.device());
            let ce = masked_cross_entropy(logits.clone().reshape([1, b, 1, v]), &ids, &wt);
            if h.per_batch {
                // the engine divides by the weights' sum (at least 1): undo it, divide by the batch
                let sw: f64 = w.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
                ce.mul_scalar(sw / b as f64)
            } else {
                ce
            }
        }
    };
    let head_rank = match &ho {
        None => ranks_of(&logits.untracked().to_vec(), v, &heads),
        Some(h) => {
            let lg = logits.untracked().to_vec();
            heads.iter().enumerate().map(|(i, x)| match h.set.iter().position(|y| y == x) {
                Some(p) => ranks_of(&lg[i * v..(i + 1) * v], v, &[p as u32])[0],
                None => v + 1,
            }).collect()
        }
    };
    // decomposition: the children
    let mut child_rows = Vec::new();
    let mut child: Option<Tensor> = None;
    for (k, s) in by_slot.iter().enumerate() {
        if s.is_empty() { continue; }
        let ek = rows(&e, s.iter().map(|x| x.0 as i64).collect());
        let hk: Vec<u32> = s.iter().map(|x| heads[x.0]).collect();
        let pk = child_pred(m, dims, &tok, &ek, &hk, k);
        let lk = cos_loss(&pk, &rows(&tch, s.iter().map(|x| x.1 as i64).collect()));
        child_rows.extend(lk.clone().untracked().to_vec_f64());
        let sk = lk.sum_dim(1).reshape([1]);
        child = Some(match child { Some(c) => c + sk, None => sk });
    }
    let child = child.expect("a row has a child").div_scalar(chs.len() as f64);
    CompLoss { comp, head, child, comp_rows, comp_shifted, child_rows, head_rank }
}

/// The readings of fixed rows: each loss's mean, the composition loss against another row's target,
/// the head's top-1 and top-5 (over the vocabulary), split at the root and inner nodes.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CompEval {
    pub rows: usize,
    pub comp: f64,
    pub comp_root: f64,
    pub comp_shifted: f64,
    pub head_ce: f64,
    pub head_top1: f64,
    pub head_top5: f64,
    pub child: f64,
}

pub fn evaluate_comp(m: &VarMap, target: &VarMap, dims: &Dims, r: &[CompRow], batch: usize) -> CompEval {
    evaluate_comp_with(m, target, dims, r, batch, None)
}

/// As `evaluate_comp`; with a head vocabulary, the head over it (unweighted).
pub fn evaluate_comp_with(m: &VarMap, target: &VarMap, dims: &Dims, r: &[CompRow], batch: usize, set: Option<&[u32]>) -> CompEval {
    let (mut comp, mut root, mut sh, mut ce, mut ranks, mut child) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in super::train::chunks2(r, batch) {
        if c.len() < 2 { continue; }
        let ones = vec![1.0f32; c.len()];
        let o = task_comp_with(m, target, dims, &c.iter().collect::<Vec<_>>(), set.map(|s| HeadOpts { set: s, weight: &ones, per_batch: false }));
        for (x, row) in o.comp_rows.iter().zip(c) {
            if row.root { root.push(*x); }
        }
        comp.extend(o.comp_rows);
        sh.extend(o.comp_shifted);
        ce.push((o.head.untracked().to_vec_f64()[0], c.len()));
        ranks.extend(o.head_rank);
        child.extend(o.child_rows);
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let n = ranks.len().max(1) as f64;
    CompEval {
        rows: ranks.len(),
        comp: mean(&comp),
        comp_root: mean(&root),
        comp_shifted: mean(&sh),
        head_ce: ce.iter().map(|(x, k)| x * *k as f64).sum::<f64>() / ce.iter().map(|x| x.1).sum::<usize>().max(1) as f64,
        head_top1: ranks.iter().filter(|x| **x <= 1).count() as f64 / n,
        head_top5: ranks.iter().filter(|x| **x <= 5).count() as f64 / n,
        child: mean(&child),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Adam, AdamConfig, Optimizer, ParamGroups, TargetEma, TauSchedule};
    use crate::wm::model::{encoder_vars, init_vars};
    use crate::wm::tokens::Vocab;
    use rand::SeedableRng;

    /// Nodes from paths: children in order, a lambda child (in the tree, never recorded) or a fourth
    /// child makes a node ineligible, leaves are not eligible.
    #[test]
    fn group_nodes_children_and_eligibility() {
        let v = Vocab::build(&["(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))"]);
        let t = v.tokens("(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))").unwrap();
        // recorded outside lambdas: "", 1, 1.1, 1.2, 2, 2.1, 2.1.2 (2.1.1 is the lambda)
        let paths: Vec<String> = ["", "1", "1.1", "1.2", "2", "2.1", "2.1.2"].iter().map(|s| s.to_string()).collect();
        let vals = vec![vec![Some(Val::Int(1))]; paths.len()];
        let n = group_nodes(&paths, vals, |p| t.pos.get(p).map(|&q| t.ids[q as usize]), |p| t.pos.contains_key(p));
        let at = |p: &str| &n[paths.iter().position(|x| x == p).unwrap()];
        assert!(at("").eligible && at("").root && at("").children == vec![1, 4]);
        assert!(at("1").eligible && at("1").children == vec![2, 3]);
        assert_eq!(v.name(at("1").head), "mul");
        assert!(!at("1.1").eligible && at("1.1").children.is_empty());
        assert!(at("2").eligible, "sum_l over a recorded child");
        assert!(!at("2.1").eligible, "map_l has a lambda child");
    }

    /// Composition and decomposition on a toy family train: the three losses fall, the head is learned.
    #[test]
    fn comp_and_dec_losses_fall() {
        let srcs = ["(add h0 h1)", "(mul h0 h1)", "(sub h0 h1)", "(max2 h0 h1)"];
        let v = Vocab::build(&srcs);
        let heads: Vec<u32> = srcs.iter().map(|s| v.tokens(s).unwrap().ids[0]).collect();
        let dims = Dims { d: 32, heads: 2, set_layers: 1, prog_layers: 1, ffn: 64, pred_hidden: 64, max_t: 16, vocab: v.len() };
        let f = |c: usize, a: i64, b: i64| match c { 0 => a + b, 1 => a * b, 2 => a - b, _ => a.max(b) };
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let rows_: Vec<CompRow> = (0..32).map(|i| {
            let c = i % 4;
            let xs: Vec<(i64, i64)> = (0..6).map(|_| (r.gen_range(-9..10), r.gen_range(-9..10))).collect();
            let inp = |&(a, b): &(i64, i64)| vec![Val::Int(a), Val::Int(b)];
            CompRow { class: 0, head: heads[c], root: true, node: xs.iter().map(|x| (inp(x), Val::Int(f(c, x.0, x.1)))).collect(),
                      children: vec![xs.iter().map(|x| (inp(x), Val::Int(x.0))).collect(), xs.iter().map(|x| (inp(x), Val::Int(x.1))).collect()] }
        }).collect();
        let mut vars = init_vars(&dims, 5);
        let mut ema = TargetEma::new(&encoder_vars(&vars), TauSchedule::Constant(0.99));
        let mut opt = Adam::new(AdamConfig { lr: 2e-3, ..AdamConfig::default() }, ParamGroups::new(&vars), &vars);
        let b: Vec<&CompRow> = rows_.iter().collect();
        let read = |vars: &VarMap, ema: &TargetEma| {
            let o = task_comp(vars, &ema.target(), &dims, &b);
            [o.comp.to_vec_f64()[0], o.head.to_vec_f64()[0], o.child.to_vec_f64()[0]]
        };
        let start = read(&vars, &ema);
        for _ in 0..80 {
            let lifted = vars.lifted();
            let o = task_comp(&lifted, &ema.target(), &dims, &b);
            let loss = o.comp + o.head + o.child;
            let g = loss.sum().backward();
            opt.step(&mut vars, lifted.grads(&g), 1.0);
            ema.update(&encoder_vars(&vars));
        }
        let end = read(&vars, &ema);
        for k in 0..3 {
            assert!(end[k] < start[k] && end[k].is_finite(), "loss {k}: {} -> {}", start[k], end[k]);
        }
        let e = evaluate_comp(&vars, &ema.target(), &dims, &rows_, 16);
        assert_eq!(e.rows, 32);
        assert!(e.head_top1 > 0.9, "head top-1 {}", e.head_top1);
        // the token table is detached: the decomposition's gradient leaves it alone
        let lifted = vars.lifted();
        let o = task_comp(&lifted, &ema.target(), &dims, &b);
        let g = o.head.sum().backward();
        let gr = lifted.grads(&g);
        let ix = vars.index_of("enc.prog.tok").unwrap();
        assert!(gr[ix].as_ref().map_or(true, |t| t.to_vec().iter().all(|x| *x == 0.0)));
    }

    /// The head vocabulary keeps operators and library and abstraction tokens; the balanced head
    /// loss is the weighted mean over the rows whose head is in it, and a row outside it has no
    /// weight and a rank past the vocabulary; a group line's class is read without parsing.
    #[test]
    fn head_set_weights_and_line_class() {
        assert!(is_lib_token("t_s0097") && is_lib_token("t_a0229") && is_lib_token("t_0012"));
        assert!(!is_lib_token("t_") && !is_lib_token("take") && !is_lib_token("t_sx") && !is_lib_token("tooth"));
        let srcs = ["(add h0 1)", "(t_a0229 h0)", "(mul h0 h1)", "(cat h0 \"ab\")"];
        let v = Vocab::build(&srcs);
        let hs = head_set(&v);
        let names: Vec<&str> = hs.iter().map(|&i| v.name(i)).collect();
        assert!(names.contains(&"add") && names.contains(&"t_a0229") && names.contains(&"cat") && !names.contains(&"var:h0") && !names.contains(&"i:1"));
        assert_eq!(line_class(r#"{"class":"00ab12cd34ef5678","execs":[]}"#), Some("00ab12cd34ef5678"));
        let dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 16, vocab: v.len() };
        let m = init_vars(&dims, 9);
        let tg = encoder_vars(&m);
        let row = |head: u32, a: i64| CompRow { class: 0, head, root: true, node: (0..4).map(|i| (vec![Val::Int(i)], Val::Int(i * a))).collect(), children: vec![(0..4).map(|i| (vec![Val::Int(i)], Val::Int(i))).collect()] };
        let h_add = v.tokens("(add h0 1)").unwrap().ids[0];
        let h_lib = v.tokens("(t_a0229 h0)").unwrap().ids[0];
        let h_out = v.tokens("(add h0 1)").unwrap().ids[2];
        let rs = [row(h_add, 2), row(h_lib, 3), row(h_out, 5)];
        let b: Vec<&CompRow> = rs.iter().collect();
        let ones = [1.0f32, 1.0, 1.0];
        let a = task_comp_with(&m, &tg, &dims, &b, Some(HeadOpts { set: &hs, weight: &ones, per_batch: false }));
        assert_eq!(a.head_rank[2], hs.len() + 1, "a head outside the vocabulary");
        assert!(a.head_rank[..2].iter().all(|r| *r <= hs.len()));
        // the per-row CE from the logits over the head vocabulary
        let tok = tok_table(&m);
        let node: Vec<&[Pair]> = b.iter().map(|r| r.node.as_slice()).collect();
        let lg = head_logits(&m, &dims, &tok, &sets(&m, &dims, &node), Some(&hs)).to_vec();
        let k = hs.len();
        let ce = |i: usize, t: u32| { let r = &lg[i * k..(i + 1) * k]; let mx = r.iter().cloned().fold(f32::MIN, f32::max); let z: f32 = r.iter().map(|x| (x - mx).exp()).sum::<f32>().ln() + mx; (z - r[hs.iter().position(|&x| x == t).unwrap()]) as f64 };
        let (c0, c1) = (ce(0, h_add), ce(1, h_lib));
        assert!((a.head.to_vec_f64()[0] - (c0 + c1) / 2.0).abs() < 1e-4);
        let w = [3.0f32, 1.0, 7.0];
        let o = task_comp_with(&m, &tg, &dims, &b, Some(HeadOpts { set: &hs, weight: &w, per_batch: false }));
        assert!((o.head.to_vec_f64()[0] - (3.0 * c0 + c1) / 4.0).abs() < 1e-4);
        // the plain loss: the rows in the head vocabulary summed, divided by the batch size
        let p = task_comp_with(&m, &tg, &dims, &b, Some(HeadOpts { set: &hs, weight: &ones, per_batch: true }));
        assert!((p.head.to_vec_f64()[0] - (c0 + c1) / 3.0).abs() < 1e-4);
        let small = [0.1f32, 0.1, 0.1];
        let q = task_comp_with(&m, &tg, &dims, &b, Some(HeadOpts { set: &hs, weight: &small, per_batch: true }));
        assert!((q.head.to_vec_f64()[0] - 0.1 * (c0 + c1) / 3.0).abs() < 1e-4, "no floor at 1 under the batch divisor");
    }

    /// With a real share and the balanced head, rows come from the real worlds' classes at about
    /// that share, the shares and head counts are logged at each evaluation, the real rows are
    /// evaluated apart, and the real stream's position is kept in the checkpoint.
    #[test]
    fn run_with_real_share_and_balanced_head() {
        use crate::wm::build::{build, Config as BuildConfig};
        use crate::wm::train::{run, Config, Data};
        let root = std::env::temp_dir().join(format!("wm_comp_mix_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut c = BuildConfig::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), root.join("data/b0").to_str().unwrap());
        // the starter's entries (real) and random and mutated programs (generated)
        c.exec_target = 6000;
        c.class_target = 1000;
        c.t1_sets = 2;
        build(&c).unwrap();
        crate::wm::groups::group_build(&root.join("data/b0"), &root.join("groups/b0"), 8, 2).unwrap();
        let mut cfg = Config::dev();
        cfg.dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 160, vocab: 0 };
        (cfg.batch1, cfg.batch2, cfg.batch3, cfg.buffer, cfg.eval_rows) = (8, 8, 8, 200, 16);
        (cfg.max_steps, cfg.minutes, cfg.eval_minutes, cfg.ckpt_minutes, cfg.watch_minutes) = (40, 10.0, 100.0, 100.0, 100.0);
        cfg.comp = Some(CompCfg { batch: 8, buffer: 100, eval_groups: 16, real_share: Some(0.5), balance: true, head_plain: true, drop_trivial: true, keep_best: true, ..CompCfg::default() });
        // keep-best selects on validation classes only (`train::check_selection`)
        cfg.val_share = 0.5;
        cfg.eval_minutes = 0.0;
        let data = Data { builds: vec![root.join("data/b0")], groups: Some(root.join("groups")), ..Data::default() };
        let out = root.join("run");
        run(cfg, &data, &out, false).unwrap();
        let log = std::fs::read_to_string(out.join("log.jsonl")).unwrap();
        let js: Vec<J> = log.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        let ev = js.iter().rev().find_map(|j| j.get("eval")).unwrap();
        let mix = &ev["comp_mix"]["total"];
        assert_eq!(mix["rows"].as_u64().unwrap(), 320);
        let r = mix["real_share"].as_f64().unwrap();
        assert!((0.38..0.62).contains(&r), "real share {r}");
        assert!(ev["comp_mix"]["heads"]["distinct"].as_u64().unwrap() > 3);
        let ce = &ev["comp"][0];
        assert!(ce["train_real"]["rows"].as_u64().unwrap() > 0 && ce["train"]["rows"].as_u64().unwrap() > 0);
        let ck = crate::wm::ckpt::latest(&out).unwrap();
        let h: J = serde_json::from_str(&std::fs::read_to_string(ck.join("header.json")).unwrap()).unwrap();
        assert!(h["comp_stream_real"].is_object() && h["config"]["comp"]["real_share"] == 0.5);
        // the heads drawn are kept (one count per row), and the best checkpoint by validation loss
        let hc: u64 = h["head_counts"].as_object().unwrap().values().map(|x| x.as_u64().unwrap()).sum();
        assert_eq!(hc, 320);
        let b: J = serde_json::from_str(&std::fs::read_to_string(out.join("best/header.json")).unwrap()).unwrap();
        let best = b["best"].as_array().unwrap();
        let lows: Vec<f64> = js.iter().filter_map(|j| j["eval"]["comp_val_real"]["comp"].as_f64()).collect();
        assert!(!lows.is_empty() && (best[0].as_f64().unwrap() - lows.iter().cloned().fold(f64::MAX, f64::min)).abs() < 1e-9);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A short run with the two tasks on a small build's groups: their losses are logged at every
    /// step line and their evaluations at every evaluation; a resumed run keeps its composition stream.
    #[test]
    fn run_with_comp_tasks_and_resume() {
        use crate::wm::build::{build, Config as BuildConfig};
        use crate::wm::train::{run, Config, Data};
        let root = std::env::temp_dir().join(format!("wm_comp_run_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut c = BuildConfig::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), root.join("data/b0").to_str().unwrap());
        c.exec_target = 3000;
        c.t1_sets = 2;
        build(&c).unwrap();
        crate::wm::groups::group_build(&root.join("data/b0"), &root.join("groups/b0"), 8, 2).unwrap();
        let mut cfg = Config::dev();
        cfg.dims = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 1, ffn: 32, pred_hidden: 32, max_t: 160, vocab: 0 };
        (cfg.batch1, cfg.batch2, cfg.batch3, cfg.buffer, cfg.eval_rows) = (8, 8, 8, 200, 16);
        (cfg.max_steps, cfg.minutes, cfg.eval_minutes, cfg.ckpt_minutes, cfg.watch_minutes) = (6, 10.0, 100.0, 100.0, 100.0);
        cfg.comp = Some(CompCfg { batch: 8, buffer: 100, eval_groups: 16, ..CompCfg::default() });
        let data = Data { builds: vec![root.join("data/b0")], groups: Some(root.join("groups")), ..Data::default() };
        let out = root.join("run");
        let s = run(cfg.clone(), &data, &out, false).unwrap();
        assert_eq!(s.steps, 6);
        let log = std::fs::read_to_string(out.join("log.jsonl")).unwrap();
        let js: Vec<J> = log.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        let step1 = js.iter().find(|j| j.get("step").is_some() && j.get("loss").is_some()).unwrap();
        assert!(step1["comp"].as_array().is_some_and(|a| a.len() == 3 && a.iter().all(|x| x.as_f64().unwrap().is_finite())));
        let ev = js.iter().rev().find_map(|j| j.get("eval")).unwrap();
        let ce = &ev["comp"][0];
        assert!(ce["heldout"]["rows"].as_u64().unwrap() > 0 && ce["train"]["comp"].as_f64().unwrap().is_finite());
        let s2 = run(Config { max_steps: 3, ..cfg }, &data, &out, true).unwrap();
        assert_eq!(s2.steps, 9);
        let ck = crate::wm::ckpt::latest(&out).unwrap();
        let h: J = serde_json::from_str(&std::fs::read_to_string(ck.join("header.json")).unwrap()).unwrap();
        assert!(h["comp_stream"].is_object() && h["config"]["comp"]["batch"] == 8);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Trivial rows: a library token over leaves only, or the class's own token as head; not a
    /// library token over a computed child, nor an operator over holes.
    #[test]
    fn trivial_nodes() {
        let v = Vocab::build(&["(t_s0300 h0)", "(t_s0300 (add h0 1))", "(add h0 h1)", "(t_s0300 h0 3)"]);
        let name = |h: u32| v.name(h).to_string();
        let mk = |src: &str| {
            let t = v.tokens(src).unwrap();
            let paths: Vec<String> = { let mut p: Vec<String> = t.pos.keys().cloned().collect(); p.sort(); p };
            let vals = vec![vec![Some(Val::Int(1))]; paths.len()];
            (group_nodes(&paths, vals, |p| t.pos.get(p).map(|&q| t.ids[q as usize]), |p| t.pos.contains_key(p)), paths)
        };
        let (n, p) = mk("(t_s0300 h0)");
        let r = p.iter().position(|x| x.is_empty()).unwrap();
        assert!(trivial_node(&n, r, name, &[]));
        let (n, p) = mk("(t_s0300 (add h0 1))");
        let r = p.iter().position(|x| x.is_empty()).unwrap();
        assert!(!trivial_node(&n, r, name, &[]));
        assert!(trivial_node(&n, r, name, &["t_s0300".to_string()]), "the class's own token");
        let (n, p) = mk("(t_s0300 h0 3)");
        let r = p.iter().position(|x| x.is_empty()).unwrap();
        assert!(trivial_node(&n, r, name, &[]), "a hole and a constant");
        let (n, p) = mk("(add h0 h1)");
        let r = p.iter().position(|x| x.is_empty()).unwrap();
        assert!(!trivial_node(&n, r, name, &[]));
    }

    /// A drawn row: the node's pairs on reached inputs, each child's on the same inputs.
    #[test]
    fn draw_rows_from_a_group() {
        let g = Group { class: 0, inputs: (0..5).map(|i| vec![Val::Int(i)]).collect(), nodes: vec![
            GNode { head: 7, vals: (0..5).map(|i| Some(Val::Int(2 * i))).collect(), children: vec![1, 2], eligible: true, root: true, trivial: false },
            GNode { head: 8, vals: (0..5).map(|i| Some(Val::Int(i))).collect(), children: vec![], eligible: false, root: false, trivial: false },
            GNode { head: 9, vals: (0..5).map(|i| if i % 2 == 0 { Some(Val::Int(i)) } else { None }).collect(), children: vec![], eligible: false, root: false, trivial: false },
        ] };
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let x = draw(&g, &mut r, 0.5).unwrap();
        assert_eq!((x.head, x.node.len(), x.children.len()), (7, 5, 2));
        assert_eq!(x.children[1].len(), 3);
        for (inp, y) in &x.node {
            let Val::Int(i) = inp[0] else { panic!() };
            assert_eq!(*y, Val::Int(2 * i));
        }
    }
}
