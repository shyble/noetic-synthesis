//! The generative proposal head's readout on the held-out worlds. Diagnostics only.
//!
//! Each world's first example set: its 8 shown pairs (in the manifest's order) are what every arm
//! sees; its 8 hidden pairs are only for verification. A world is **solved** by an arm at K when one
//! of the arm's K distinct candidates, executed by Noetic, gives every shown output and every hidden
//! output. The decoder's log-probability orders candidates and never admits one.
//!
//! - **D** (the decoder on the world's shown pairs): beam search for K = 10; temperature sampling for
//!   the larger K, one draw sequence per seed, its first K distinct token sequences. A sketch's holes
//!   are filled from the shown pairs (`dec_fill`); a sketch counts as one candidate.
//! - **D_zero, D_shuf:** the same decoder, with the same sampling seeds, with zeroed conditioning,
//!   and with the shown pairs of a world of another family with the same input and output types
//!   (chosen by a hash of the seed and the world id).
//! - **S** (the enumerator): the frozen bank (`disc::bank`, the search's bottom-up enumeration by
//!   cost with observational equivalence on the shown inputs, its lambda banks and constants as the
//!   search builds them, the decoder's library tokens installed with the library's weights); its
//!   first K programs of the output type in cost order.
//! - **Copy baselines,** over a pool of every real worlds' class (`comp::REAL`) of one hole of the
//!   world's input type, plus `copy_pool` generated classes: `copy_je` (JE retrieval: the K pool
//!   programs nearest to the shown pairs by the contrastive heads' cosine), `copy_je_fill` (the same
//!   K programs with their constants as typed holes, filled from the shown pairs at the decoder's
//!   fill budget, the program's own constant tried first), `copy_beh` (model-free: the pool ranked
//!   by how many shown outputs each program gives).
//! - **Plan:** `ks` on every world (sampling with `seeds` seeds above K = 10); with `fresh_k`, that
//!   K also on the fresh worlds only, for every arm, with `fresh_seeds` seeds.
//! - Per K: S, D, their union, D only, S only (per seed for sampling, and the mean). Per arm: the
//!   overfit candidates (they give the shown outputs, not the hidden ones) and the worlds where only
//!   such candidates were found, whether the first shown-consistent candidate in the arm's order is
//!   a solution, executions, draws, fill budgets exhausted and wall-clock; S is also read at D's
//!   executions.
//! - Groups: all, by kind, `rule:overlap` and `rule:fresh` (a world whose family, parameters and
//!   kind, a surface as its source, are a world of the training manifest or a bank world of the
//!   checkpoint's builds: the definition of `worlds::rule_key` on the composition branch).
//! - **Novelty** of every hit, constants abstracted: an exact copy (its text is a training class's
//!   program), the same template with new constants (recall), a single library token applied to
//!   inputs and constants, a novel composition of known parts (the root's children are each a leaf
//!   or a training sub-program's template), or a novel structure. And its **behaviour class**: the
//!   builder's class key (outputs on the signature's probe inputs) looked up among the builds'
//!   training classes, held-out classes, or neither.
//! - **Grammar reachability:** whether the grammar writes each world's program at all, by kind and
//!   family.
//! - **Leakage checks:** library tokens whose provenance names a held-out world or its rule; bank and
//!   trace classes acquired on a held-out world or on a world of the same rule.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::rc::Rc;
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::build::sha_hex;
use super::comp::{is_lib_token, is_real};
use super::asm_read::{hit_bin, nm_candidates, nm_parts, BinPool};
use super::bank_train::{load_head, rank_reading, score_bank, set_bank, LoadedHead};
use super::comp_readout::{asm_candidates, beam_on_pool, embed as embed_unit, part_libs, template_text, to_value, LeaveOut, LeaveTarget};
use super::dec_ret::{items as ret_items, pool_of, pools as ret_pools_of, queries, scores, top_n, RetPool};
use super::dec_fill::{fill, fill_with, run_lit, FillCfg};
use super::dec_gram::{linearise, sketch, DecVocab, Sketch, HOLE_VAR};
use super::dec_model::{beam, cond, sample, Cond, DecDims, Proposal, RetItem};
use super::dec_train::LoadedDec;
use super::readout::{unit_rows, Loaded};
use super::stream::prog_of;
use super::tasks::{nce_progs, nce_sets, Pair, Prog};
use super::value::Val;
use super::worlds::{manifest_ids, Case};
use crate::nn::VarMap;
use crate::disc::bank::{default_lambda_consts, int_range, lambda_bank, Bank, BankArgs, Bud, Lang, OnNew, RecId, R};
use crate::disc::interp::{eval, Mode};
use crate::disc::lang::{LamKind, Ty};
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::disc::pyj::J as PJ;
use crate::disc::search::harvest_consts;
use crate::disc::value::Value;

#[derive(Clone, Debug, serde::Serialize)]
pub struct ReadCfg {
    pub ks: Vec<usize>,
    pub seeds: usize,
    /// A K read on the fresh worlds only (every arm), with `fresh_seeds` sampling seeds.
    pub fresh_k: Option<usize>,
    pub fresh_seeds: usize,
    pub temp: f64,
    pub fill: FillCfg,
    /// Generated classes per input type in the copy pool, beside every real worlds' class.
    pub copy_pool: usize,
    /// The enumerator's node cap per world.
    pub s_nodes: i64,
    /// Samples drawn per seed, at most, as a multiple of the K drawn for.
    pub draw_factor: usize,
    pub arms: Vec<String>,
    pub seed: u64,
    /// A file each world's result is appended to as it is read (JSON lines), so a stopped readout
    /// keeps the worlds it finished.
    #[serde(skip)]
    pub progress: Option<std::path::PathBuf>,
    /// The encoder run's group files (the assembly arm's head adjustment and depth norms).
    #[serde(default)]
    pub groups: Option<std::path::PathBuf>,
    /// The assembly arm's parts per input type.
    #[serde(default)]
    pub asm_parts: usize,
    /// The filled assembly arm draws this many times K candidates from the beam, keeps the first
    /// of each template and reads the first K.
    #[serde(default)]
    pub asm_fill_mult: usize,
    /// The bank scoring head (`bank_train`) the bank-guided arms read; its node cap is the banks'.
    #[serde(default)]
    pub bank_head: Option<std::path::PathBuf>,
    /// The bank-guided beam's pool: the first `bank_m` bank values in the head's order (or the cost
    /// order for the control).
    #[serde(default)]
    pub bank_m: usize,
    /// Reading a1 drawn for `asm_ext` × K candidates, for the matched-executions comparison.
    #[serde(default)]
    pub asm_ext: usize,
    /// Keep every verified candidate's program per world (`verified` in the world rows): the
    /// expert-iteration rows' source on training worlds.
    pub collect_verified: bool,
}

thread_local! {
    /// The programs verified (shown and hidden pairs) on the world being read, when collected.
    static VERIFIED: std::cell::RefCell<Option<BTreeSet<String>>> = const { std::cell::RefCell::new(None) };
}

pub const ARMS: [&str; 7] = ["d", "zero", "shuf", "s", "copy_je", "copy_je_fill", "copy_beh"];

impl Default for ReadCfg {
    fn default() -> Self {
        ReadCfg { ks: vec![10, 100], seeds: 3, fresh_k: None, fresh_seeds: 1, temp: 1.0, fill: FillCfg::default(), copy_pool: 20000, s_nodes: 3_000_000, draw_factor: 8, arms: ARMS.iter().map(|s| s.to_string()).collect(), seed: 20261030, progress: None, groups: None, asm_parts: 1500, asm_fill_mult: 4, bank_head: None, bank_m: 1500, asm_ext: 10, collect_verified: false }
    }
}

impl ReadCfg {
    /// The reviewed plan: K = 10 by beam and K = 100 with 3 seeds on every world; K = 1000 with one
    /// seed on the fresh worlds, every arm.
    pub fn plan() -> ReadCfg {
        ReadCfg { ks: vec![10, 100], seeds: 3, fresh_k: Some(1000), fresh_seeds: 1, ..ReadCfg::default() }
    }
    /// The (K, seeds) read on a world (seeds 0 for the beam).
    fn ks_of(&self, fresh: bool) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = self.ks.iter().map(|&k| (k, if k == 10 { 0 } else { self.seeds })).collect();
        if let (true, Some(k)) = (fresh, self.fresh_k) {
            if !self.ks.contains(&k) { v.push((k, if k == 10 { 0 } else { self.fresh_seeds })); }
        }
        v
    }
}

/// A world id's rule: (family, parameters, kind), a surface's kind read as its source's.
/// `gen/affine.sur.3,2.s1000001` → (affine, 3,2, src). As `worlds::rule_key` on the composition
/// branch (the two readouts' overlap groups agree).
pub fn rule_key(id: &str) -> Option<(String, String, String)> {
    let b = id.strip_prefix("world:").unwrap_or(id);
    let b = b.strip_prefix("gen/")?;
    let parts: Vec<&str> = b.split('.').collect();
    if parts.len() < 4 || !parts[parts.len() - 1].starts_with('s') { return None; }
    let kind = if parts[1] == "sur" { "src" } else { parts[1] };
    Some((parts[0].to_string(), parts[2..parts.len() - 1].join("."), kind.to_string()))
}

/// The bank worlds the builds' manifests name (`derived.banks[].world`).
pub fn manifest_bank_worlds(l: &Loaded) -> Vec<String> {
    l.manifests.iter().filter_map(|mf| std::fs::read_to_string(mf.root.join("manifest.json")).ok())
        .filter_map(|t| serde_json::from_str::<J>(&t).ok())
        .flat_map(|j| j["derived"]["banks"].as_array().cloned().unwrap_or_default().into_iter().filter_map(|b| b["world"].as_str().map(str::to_string)))
        .collect()
}

fn hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
    h
}

fn is_leaf(l: &Lit) -> bool {
    match l {
        Lit::Tuple(v) => matches!(v.first().and_then(Lit::as_str), Some("var" | "const")),
        _ => true,
    }
}

fn subtrees<'a>(l: &'a Lit, out: &mut Vec<&'a Lit>) {
    out.push(l);
    if let Lit::Tuple(v) = l {
        if matches!(v.first().and_then(Lit::as_str), Some("var" | "const")) { return; }
        for c in &v[1..] { subtrees(c, out); }
    }
}

fn var(n: &str) -> Lit {
    Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.into())])
}

fn const_ty(c: &Lit) -> Option<Ty> {
    match c {
        Lit::Int(_) => Some(Ty::Int),
        Lit::Str(_) => Some(Ty::Str),
        Lit::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Lit::Int(_))) => Some(Ty::LInt),
        Lit::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Lit::Str(_))) => Some(Ty::LStr),
        _ => None,
    }
}

/// `l` with every int, string and list constant replaced: `f(type, constant)` gives the stand-in.
fn map_consts(l: &Lit, f: &mut dyn FnMut(Ty, &Lit) -> Lit) -> Lit {
    match l {
        Lit::Tuple(v) => match (v.first().and_then(Lit::as_str), v.as_slice()) {
            (Some("var"), _) => l.clone(),
            (Some("const"), [_, c]) => const_ty(c).map_or_else(|| l.clone(), |t| f(t, c)),
            (Some("lam"), [h, b]) => Lit::Tuple(vec![h.clone(), map_consts(b, f)]),
            (Some(_), _) => {
                let mut o = vec![v[0].clone()];
                o.extend(v[1..].iter().map(|c| map_consts(c, f)));
                Lit::Tuple(o)
            }
            _ => l.clone(),
        },
        c => const_ty(c).map_or_else(|| l.clone(), |t| f(t, c)),
    }
}

/// The template of a program: its constants (ints, strings, lists) abstracted by type (`K_int`, ...).
pub fn template(l: &Lit) -> Lit {
    map_consts(l, &mut |t, _| var(&format!("K_{}", t.name())))
}

/// A program's constants as typed holes (`__holeK`), with the constants in order.
pub fn abstract_consts(l: &Lit) -> (Sketch, Vec<Option<Lit>>) {
    let (mut holes, mut orig) = (Vec::new(), Vec::new());
    let lit = map_consts(l, &mut |t, c| {
        holes.push(t);
        orig.push(Some(c.clone()));
        var(&format!("{HOLE_VAR}{}", holes.len() - 1))
    });
    (Sketch { lit, holes }, orig)
}

fn text(l: &Lit) -> Option<String> {
    prefix::to_prefix(l).ok()
}

/// The training side: every training class's canonical program text and template, the template
/// hashes of its sub-programs, and the real worlds' classes acquired on generated worlds.
pub struct TrainIndex {
    pub texts: HashSet<String>,
    pub templates: HashSet<u64>,
    pub parts: HashSet<u64>,
    /// (world id, source) of each bank or trace class's families.
    pub real_worlds: Vec<(String, String)>,
    pub classes: usize,
    /// The source of the first training class of each template hash (the design's source labels).
    pub template_src: HashMap<u64, String>,
}

impl TrainIndex {
    pub fn add(&mut self, lit: &Lit) {
        self.classes += 1;
        if let Some(t) = text(lit) { self.texts.insert(t); }
        if let Some(t) = text(&template(lit)) { self.templates.insert(hash(&t)); }
        let tl = template(lit);
        let mut st = Vec::new();
        subtrees(&tl, &mut st);
        for s in st.iter().skip(1) {
            if let Some(t) = text(s) { self.parts.insert(hash(&t)); }
        }
    }
}

pub fn train_index(l: &Loaded) -> TrainIndex {
    let mut ix = TrainIndex { texts: HashSet::new(), templates: HashSet::new(), parts: HashSet::new(), real_worlds: Vec::new(), classes: 0, template_src: HashMap::new() };
    for m in &l.manifests {
        for f in m.files("classes", "train") {
            let Ok(file) = std::fs::File::open(&f) else { continue };
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                let Ok(j) = serde_json::from_str::<J>(&line) else { continue };
                let Some(p) = j["program"].as_str() else { continue };
                if !j["class"].as_str().is_some_and(|c| l.train_class(c)) { continue; }
                let Ok(lit) = prefix::parse(p) else { continue };
                ix.add(&lit);
                if let Ok(t) = prefix::to_prefix(&template(&lit)) {
                    ix.template_src.entry(hash(&t)).or_insert_with(|| j["source"].as_str().unwrap_or("").to_string());
                }
                let src = j["source"].as_str().unwrap_or("");
                if matches!(src, "bank" | "trace") {
                    for fam in j["families"].as_array().into_iter().flatten().filter_map(J::as_str) {
                        if let Some(w) = fam.strip_prefix("world:") { ix.real_worlds.push((w.to_string(), src.to_string())); }
                    }
                }
            }
        }
    }
    ix
}

/// The novelty bin of a verified hit, constants abstracted.
pub fn novelty(ix: &TrainIndex, hit: &Lit) -> &'static str {
    if text(hit).is_some_and(|t| ix.texts.contains(&t)) {
        return "exact_copy";
    }
    if text(&template(hit)).is_some_and(|t| ix.templates.contains(&hash(&t))) {
        return "same_template_new_constants";
    }
    let Lit::Tuple(v) = hit else { return "novel_structure" };
    let head = v.first().and_then(Lit::as_str).unwrap_or("");
    if is_lib_token(head) && v[1..].iter().all(is_leaf) {
        return "single_library_token";
    }
    if !is_leaf(hit) && v[1..].iter().all(|c| is_leaf(c) || text(&template(c)).is_some_and(|t| ix.parts.contains(&hash(&t)))) {
        return "novel_composition";
    }
    "novel_structure"
}

/// Recall bins: a hit that copies a training program or its template.
pub fn is_recall(bin: &str) -> bool {
    matches!(bin, "exact_copy" | "same_template_new_constants")
}

fn vkey(v: &Option<Value>) -> String {
    v.as_ref().map_or("~".into(), |x| PJ::from_lit(&x.to_lit()).dumps())
}

/// The builder's behaviour-class id of a program over inputs `sig` with result `ret` (as
/// `build::Pool::add` keys a generated candidate: its outputs on the signature's probe inputs);
/// None when it is defined on fewer than 4 of them.
pub fn class_id(lib: &Library, l: &Lit, sig: &[Ty], ret: Ty) -> Option<String> {
    let probes = super::gen::probe_inputs(sig);
    let node = lib.compile(l);
    let outs: Vec<Option<Value>> = probes.iter().map(|a| eval(lib, &node, &mut super::exec::hole_env(a, None), Mode::Interp)).collect();
    if outs.iter().filter(|o| o.is_some()).count() < 4.min(probes.len()) { return None; }
    let key = format!("{}>{}:{}", sig.iter().map(|t| t.name()).collect::<Vec<_>>().join(","), ret.name(), outs.iter().map(vkey).collect::<Vec<_>>().join("|"));
    Some(sha_hex(key.as_bytes())[..16].to_string())
}

/// A hit's behaviour class among the builds' classes: `training_class`, `heldout_class`, `new`, or
/// `undefined_on_probes`.
fn behaviour_class(l: &Loaded, lib: &Library, hit: &Lit, sig: &[Ty], ret: Ty) -> &'static str {
    match class_id(lib, hit, sig, ret) {
        None => "undefined_on_probes",
        Some(id) => match l.table.class_index(&id) {
            Some(c) if l.table.heldout[c as usize] => "heldout_class",
            Some(_) => "training_class",
            None => "new",
        },
    }
}

/// The largest template edit distance binned as a structural edit of a retrieved program.
pub const EDIT_MAX: usize = 3;

/// A template's preorder atoms (heads, variables, constant types, literals), interned.
fn atoms(l: &Lit, intern: &mut HashMap<String, u32>) -> Vec<u32> {
    let t = text(&template(l)).unwrap_or_default();
    t.replace(['(', ')'], " ").split_whitespace().map(|a| { let n = intern.len() as u32; *intern.entry(a.to_string()).or_insert(n) }).collect()
}

/// Edit distance (insert, delete, substitute one atom) between preorder atom sequences: a node
/// edit count on the templates; at most `bound + 1` is returned once it exceeds `bound`.
pub fn atom_edit(a: &[u32], b: &[u32], bound: usize) -> usize {
    if a.len().abs_diff(b.len()) > bound { return bound + 1; }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        cur[0] = i + 1;
        let mut lo = cur[0];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
            lo = lo.min(cur[j + 1]);
        }
        if lo > bound { return bound + 1; }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()].min(bound + 1)
}

/// The templates of a copy pool, by atom length, for nearest-template distances.
pub struct TemplateIndex {
    intern: HashMap<String, u32>,
    by_len: BTreeMap<usize, Vec<Vec<u32>>>,
    hashes: HashSet<u64>,
    /// The source of the first pool program of each atom sequence and template hash.
    src_atoms: HashMap<Vec<u32>, String>,
    src_hash: HashMap<u64, String>,
}

impl TemplateIndex {
    pub fn new(lits: &[Lit]) -> TemplateIndex {
        Self::with_sources(lits, &[])
    }

    /// As `new`, each program labelled by its source (`srcs[i]`, "" when absent).
    pub fn with_sources(lits: &[Lit], srcs: &[String]) -> TemplateIndex {
        let mut ix = TemplateIndex { intern: HashMap::new(), by_len: BTreeMap::new(), hashes: HashSet::new(), src_atoms: HashMap::new(), src_hash: HashMap::new() };
        let mut seen = HashSet::new();
        for (i, l) in lits.iter().enumerate() {
            let a = atoms(l, &mut ix.intern);
            let src = srcs.get(i).cloned().unwrap_or_default();
            if let Some(t) = text(&template(l)) { let h = hash(&t); ix.hashes.insert(h); ix.src_hash.entry(h).or_insert_with(|| src.clone()); }
            ix.src_atoms.entry(a.clone()).or_insert(src);
            if seen.insert(a.clone()) { ix.by_len.entry(a.len()).or_default().push(a); }
        }
        ix
    }

    /// As `nearest`, with the source of the nearest template (the first found at that distance).
    pub fn nearest_src(&mut self, l: &Lit) -> (usize, String) {
        if let Some(h) = text(&template(l)).map(|t| hash(&t)).filter(|h| self.hashes.contains(h)) { return (0, self.src_hash.get(&h).cloned().unwrap_or_default()); }
        let a = atoms(l, &mut self.intern);
        let mut best = a.len().max(1) + 64;
        let mut src = String::new();
        let mut lens: Vec<usize> = self.by_len.keys().copied().collect();
        lens.sort_by_key(|&n| n.abs_diff(a.len()));
        'outer: for n in lens {
            if n.abs_diff(a.len()) >= best { break; }
            for b in &self.by_len[&n] {
                let d = atom_edit(&a, b, best.saturating_sub(1));
                if d < best { best = d; src = self.src_atoms.get(b).cloned().unwrap_or_default(); }
                if best <= 1 { break 'outer; }
            }
        }
        (best, src)
    }
    /// The template edit distance of `l` to the nearest pool template.
    pub fn nearest(&mut self, l: &Lit) -> usize {
        if text(&template(l)).is_some_and(|t| self.hashes.contains(&hash(&t))) { return 0; }
        let a = atoms(l, &mut self.intern);
        let mut best = a.len().max(1) + 64;
        let mut lens: Vec<usize> = self.by_len.keys().copied().collect();
        lens.sort_by_key(|&n| n.abs_diff(a.len()));
        for n in lens {
            if n.abs_diff(a.len()) >= best { break; }
            for b in &self.by_len[&n] {
                best = best.min(atom_edit(&a, b, best.saturating_sub(1)));
                if best <= 1 { return best; }
            }
        }
        best
    }
}

/// A hit's bin against retrieved programs `ret`: copy, fill, structural edit (k), novel structure.
pub fn ret_bin(hit: &Lit, ret: &[&Lit]) -> (&'static str, usize) {
    let ht = text(hit);
    if ret.iter().any(|r| text(r) == ht) { return ("copy", 0); }
    let tt = text(&template(hit));
    if ret.iter().any(|r| text(&template(r)) == tt) { return ("fill", 0); }
    let mut intern = HashMap::new();
    let a = atoms(hit, &mut intern);
    let k = ret.iter().map(|r| atom_edit(&a, &atoms(r, &mut intern), 64)).min().unwrap_or(65).max(1);
    (if k <= EDIT_MAX { "structural_edit" } else { "novel_structure" }, k)
}

/// The candidates of `list` within `budget` executions, `base` spent first.
fn prefix_by_exec(list: &[Checked], budget: usize, base: usize) -> Vec<Checked> {
    let mut used = base;
    list.iter().take_while(|c| { used += c.execs; used <= budget }).cloned().collect()
}

/// A world's behaviour group: its program's class key on the signature's probe inputs (as the
/// builder keys classes) is a training class (`train`), or in no training class (`fresh`: a
/// held-out class or no class of the builds), or the key is undefined (`undefined`: the program
/// does not parse or is defined on fewer than 4 probe inputs).
pub fn world_behaviour(l: &Loaded, lib: &Library, c: &Case, ty_in: Ty, ty_out: Ty) -> &'static str {
    let Some(p) = c.program.as_deref().and_then(|p| prefix::parse(p).ok()) else { return "undefined" };
    match behaviour_class(l, lib, &p, &[ty_in], ty_out) {
        "training_class" => "train",
        "undefined_on_probes" => "undefined",
        _ => "fresh",
    }
}

/// The behaviour and moved-classes groups of the encoder readouts (as this readout's): per case,
/// `beh:fresh|train|undefined` (`world_behaviour`, with the newest part's library) and, when a part
/// of `l` has a moves file, `moved:yes|no` (a world behind the split moves), each also crossed with
/// the case's rule group (`mark_overlap` first). The counts per group.
pub fn mark_behaviour(l: &Loaded, cases: &mut [Case]) -> BTreeMap<String, usize> {
    let libs = part_libs(l);
    let lib_rc: Rc<Library> = libs.iter().rev().flatten().next().cloned().unwrap_or_else(|| Rc::new(Library::empty()));
    let moved_worlds: HashSet<String> = l.manifests.iter().filter_map(|m| std::fs::read_to_string(m.root.join("moves.json")).ok())
        .filter_map(|t| serde_json::from_str::<J>(&t).ok()).flat_map(|j| j["worlds"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default()).collect();
    let mut n: BTreeMap<String, usize> = BTreeMap::new();
    for c in cases.iter_mut() {
        let tys = c.sets.first().and_then(|(sh, _)| sh.first()).and_then(|p| Some((ty_of(p.0.first()?)?, ty_of(&p.1)?)));
        let beh = match tys { Some((a, b)) => world_behaviour(l, &lib_rc, c, a, b), None => "undefined" };
        let rule = super::worlds::rule_group(c);
        let mut t = vec![format!("beh:{beh}")];
        if let Some(r) = &rule { t.push(format!("{r}|beh:{beh}")); }
        if !moved_worlds.is_empty() {
            let mv = if moved_worlds.contains(&c.id) { "yes" } else { "no" };
            t.push(format!("moved:{mv}"));
            t.push(format!("beh:{beh}|moved:{mv}"));
            if let Some(r) = &rule { t.push(format!("{r}|moved:{mv}")); }
        }
        for k in &t { *n.entry(k.clone()).or_default() += 1; }
        c.tags = t;
    }
    n
}

/// One arm's outcome on one world at one K.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Outcome {
    pub candidates: usize,
    pub solved: bool,
    /// The first solution in the arm's order, its 1-based rank, novelty and behaviour class.
    pub hit: Option<String>,
    pub hit_rank: Option<usize>,
    pub novelty: Option<String>,
    pub behaviour_class: Option<String>,
    /// Candidates giving the shown outputs, and of those, not the hidden ones.
    pub consistent: usize,
    pub overfit: usize,
    /// The first shown-consistent candidate in order is a solution.
    pub first_consistent_solves: bool,
    pub executions: usize,
    pub executions_to_hit: Option<usize>,
    /// Sketches whose fill budget ended before every assignment was tried (none fitting).
    pub fill_exhausted: usize,
    /// Samples drawn (sampling arms).
    pub draws: usize,
    pub secs: f64,
    /// A retrieval-conditioned hit against the arm's retrieved programs: `copy` (a retrieved
    /// program's text), `fill` (its template), `structural_edit` (template edit distance 1 to
    /// `EDIT_MAX`) or `novel_structure`; the distance; whether its behaviour class is a retrieved
    /// program's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ret_bin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ret_edit: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_in_retrieved: Option<bool>,
    /// A hit's template edit distance to the nearest program of the whole copy + fill pool.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_edit: Option<usize>,
    /// The source of that nearest training template (real, composed, ei, generated; the design).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_src: Option<String>,
    /// An assembled hit's skeleton (its root operator and its children's heads, constants
    /// abstracted): `seen` when a composed training row has it, else `new`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skeleton: Option<String>,
    /// An assembly or no-model hit's bin (`asm_read::hit_bin`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asm_bin: Option<String>,
    /// A stepwise hit: whether its value was built by an application over two or
    /// more distinct built values (else "bank_picked" where it would bin as assembled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps_app2: Option<bool>,
}

/// A candidate checked: its program (filled), shown and hidden verdicts and executions.
#[derive(Clone, Debug)]
struct Checked {
    program: Option<Lit>,
    shown: bool,
    hidden: bool,
    execs: usize,
    exhausted: bool,
}

struct World<'a> {
    lib: &'a Library,
    shown: &'a [Pair],
    hidden: &'a [Pair],
    xs: Vec<Value>,
    hx: Vec<Value>,
}

/// Whether program `p` gives every output of `pairs` on their inputs (`xs`, the pairs' first
/// inputs as values): the readouts' check of a candidate on shown or hidden pairs, and the demo
/// API's verdict (`wm::serve`), one definition.
pub fn passes(lib: &Library, p: &Lit, xs: &[Value], pairs: &[Pair]) -> bool {
    let v = run_lit(lib, p, xs);
    v.len() == pairs.len() && v.iter().zip(pairs).all(|(a, q)| *a == q.1)
}

impl World<'_> {
    fn shown_ok(&self, p: &Lit) -> bool {
        passes(self.lib, p, &self.xs, self.shown)
    }
    fn hidden_ok(&self, p: &Lit) -> bool {
        passes(self.lib, p, &self.hx, self.hidden)
    }
    fn check(&self, p: &Lit) -> Checked {
        let shown = self.shown_ok(p);
        Checked { program: Some(p.clone()), shown, hidden: shown && self.hidden_ok(p), execs: 1, exhausted: false }
    }
}

/// Outcome of an ordered candidate list.
fn outcome(ix: &TrainIndex, checked: &[Checked], secs: f64) -> Outcome {
    let mut o = Outcome { candidates: checked.len(), secs, ..Default::default() };
    let mut seen_consistent = false;
    for (i, c) in checked.iter().enumerate() {
        o.executions += c.execs;
        o.fill_exhausted += usize::from(c.exhausted);
        if c.shown {
            o.consistent += 1;
            if !c.hidden { o.overfit += 1; }
            if !seen_consistent {
                seen_consistent = true;
                o.first_consistent_solves = c.hidden;
            }
        }
        if c.shown && c.hidden {
            if let Some(t) = c.program.as_ref().and_then(text) {
                VERIFIED.with(|v| { if let Some(s) = v.borrow_mut().as_mut() { s.insert(t); } });
            }
        }
        if c.shown && c.hidden && !o.solved {
            o.solved = true;
            let p = c.program.as_ref().unwrap();
            o.hit = text(p);
            o.hit_rank = Some(i + 1);
            o.novelty = Some(novelty(ix, p).to_string());
            o.executions_to_hit = Some(o.executions);
        }
    }
    o
}

/// The decoder's candidates for one world, checked (with a cache of sketches already checked).
fn check_props(dv: &DecVocab, w: &World, props: &[Proposal], fc: &FillCfg, cache: &mut HashMap<Vec<u32>, Checked>) -> Vec<Checked> {
    props.iter().map(|p| {
        cache.entry(p.ids.clone()).or_insert_with(|| {
            let Ok(sk) = sketch(dv, &p.ids) else { return Checked { program: None, shown: false, hidden: false, execs: 0, exhausted: false } };
            let f = fill(w.lib, &sk, w.shown, fc);
            let hidden = f.program.as_ref().is_some_and(|q| w.hidden_ok(q));
            Checked { shown: f.program.is_some(), hidden, program: f.program, execs: f.executions, exhausted: f.exhausted }
        }).clone()
    }).collect()
}

/// The first `k` distinct proposals of a draw sequence, best log-probability first.
fn distinct(props: &[Proposal], k: usize) -> Vec<Proposal> {
    let mut seen = HashSet::new();
    let mut out: Vec<Proposal> = props.iter().filter(|p| seen.insert(p.ids.clone())).take(k).cloned().collect();
    out.sort_by(|a, b| b.logp.total_cmp(&a.logp));
    out
}

/// The draws needed for the first `k` distinct of a draw sequence.
fn draws_to(props: &[Proposal], k: usize) -> usize {
    let mut seen = HashSet::new();
    for (i, p) in props.iter().enumerate() {
        seen.insert(p.ids.clone());
        if seen.len() >= k { return i + 1; }
    }
    props.len()
}

/// Samples for one world until `k` distinct token sequences or `cap` draws.
#[allow(clippy::too_many_arguments)]
fn draws(m: &VarMap, dd: &DecDims, dv: &DecVocab, c: &Cond, sig: &[Ty], ret: Ty, k: usize, cap: usize, temp: f64, rng: &mut ChaCha8Rng) -> Vec<Proposal> {
    let mut all: Vec<Proposal> = Vec::new();
    let mut seen = HashSet::new();
    let mut drawn = 0;
    while seen.len() < k && drawn < cap {
        let n = (2 * (k - seen.len())).clamp(16, 512).min(cap - drawn);
        let s = sample(m, dd, dv, c, sig, ret, n, temp, rng);
        drawn += n;
        for p in s {
            seen.insert(p.ids.clone());
            all.push(p);
        }
    }
    all
}

/// The copy pool of one input type: every real worlds' class of one hole of type `ty` (train split)
/// and up to `n_gen` generated ones drawn by `seed`; programs, texts, whether real.
pub fn copy_pool(l: &Loaded, ty: &str, n_gen: usize, seed: u64) -> (Vec<Lit>, Vec<String>, Vec<bool>) {
    let (a, b, c, _) = copy_pool_ids(l, ty, n_gen, seed);
    (a, b, c)
}

/// As `copy_pool`, with each program's class id.
pub fn copy_pool_ids(l: &Loaded, ty: &str, n_gen: usize, seed: u64) -> (Vec<Lit>, Vec<String>, Vec<bool>, Vec<String>) {
    let (a, b, c, d, _) = copy_pool_src(l, ty, n_gen, seed);
    (a, b, c, d)
}

/// As `copy_pool_ids`, with each program's source. Only training classes (no part holds them
/// out); the derived parts' composed and expert-iteration classes join the real
/// ones whole, after them; the generated ones are sampled.
pub fn copy_pool_src(l: &Loaded, ty: &str, n_gen: usize, seed: u64) -> (Vec<Lit>, Vec<String>, Vec<bool>, Vec<String>, Vec<String>) {
    let mut seen = HashSet::new();
    let (mut real, mut gen): (Vec<(Lit, String, String)>, Vec<(Lit, String, String)>) = (Vec::new(), Vec::new());
    let mut derived: Vec<(Lit, String, String, String)> = Vec::new();
    for m in &l.manifests {
        for f in m.files("classes", "train") {
            let Ok(file) = std::fs::File::open(&f) else { continue };
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                let Ok(j) = serde_json::from_str::<J>(&line) else { continue };
                if j["known"].as_bool() == Some(true) { continue; }
                let (Some(c), Some(p), Some(sig)) = (j["class"].as_str(), j["program"].as_str(), j["sig"].as_array()) else { continue };
                if sig.len() != 1 || sig[0].as_str() != Some(ty) || !seen.insert(c.to_string()) || !l.train_class(c) { continue; }
                let Ok(lit) = prefix::parse(p) else { continue };
                let src = j["source"].as_str().unwrap_or("");
                if is_real(src) { real.push((lit, p.to_string(), c.to_string())); }
                else if matches!(src, "composed" | "ei") { derived.push((lit, p.to_string(), c.to_string(), src.to_string())); }
                else { gen.push((lit, p.to_string(), c.to_string())); }
            }
        }
    }
    gen.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    gen.truncate(n_gen);
    let n_real = real.len();
    let (mut lits, mut texts, mut ids, mut srcs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (a, b, c) in real {
        lits.push(a);
        texts.push(b);
        ids.push(c);
        srcs.push("real".to_string());
    }
    for (a, b, c, d) in derived {
        lits.push(a);
        texts.push(b);
        ids.push(c);
        srcs.push(d);
    }
    for (a, b, c) in gen {
        lits.push(a);
        texts.push(b);
        ids.push(c);
        srcs.push("generated".to_string());
    }
    let is_r = (0..lits.len()).map(|i| i < n_real).collect();
    (lits, texts, is_r, ids, srcs)
}

// ------------------------------------------------------------------------------------- the enumerator

/// The enumerator's library tokens: the decoder vocabulary's, in the library's install order, with
/// the library's weights.
pub fn lang_order(dv: &DecVocab, lib: &Library) -> Vec<(u32, f64)> {
    let w: HashMap<String, f64> = lib.weights().into_iter().collect();
    let dec_toks: HashSet<&str> = dv.lib.iter().map(|s| s.token.as_str()).collect();
    lib.install_order.iter().filter(|&&t| dec_toks.contains(lib.entries[t as usize].token.as_str())).filter_map(|&t| w.get(&lib.entries[t as usize].token).map(|x| (t, *x))).collect()
}

struct FirstK<'a> {
    out: Ty,
    hits: Vec<(Lit, i64)>,
    need_k: usize,
    need_nodes: i64,
    lib: &'a Library,
}

impl OnNew for FirstK<'_> {
    fn on_new(&mut self, bank: &Bank, t: Ty, rec: RecId, _cost: i64, bud: &Bud) -> R<()> {
        if t == self.out && self.hits.len() < self.need_k {
            self.hits.push((bank.recs[rec].expr.to_lit(self.lib), bud.g()));
        }
        if self.hits.len() >= self.need_k && bud.g() >= self.need_nodes {
            return Err("enough".into());
        }
        Ok(())
    }
}

/// The enumerator's programs of type `out` over h0 (`ty`) on the shown inputs, in cost order, each
/// with the bank's node count when it appeared; at least `k` (and `nodes` nodes) unless the cap or
/// the bank ends first.
pub fn enumerate(lang: &Lang, lib: &Library, shown: &[Pair], ty: Ty, out: Ty, k: usize, nodes: i64, cap: i64) -> (Vec<(Lit, i64)>, i64) {
    let mut bank = make_bank(lang, shown, ty, out);
    let mut col = FirstK { out, hits: Vec::new(), need_k: k, need_nodes: nodes, lib };
    let mut bud = Bud::new(Some(cap));
    if bank.reach.iter().any(|r| r == out.name()) {
        let _ = bank.grow(&mut bud, 1_000_000_000, &mut col);
    }
    (col.hits, bud.g())
}

/// The enumerator's bank over h0 (`ty`) on the shown inputs, before growing: the constants harvested
/// from the shown outputs (of type `out`), lambda banks over the inputs' range or characters.
pub fn make_bank<'l>(lang: &'l Lang<'l>, shown: &[Pair], ty: Ty, out: Ty) -> Bank<'l> {
    let xs: Vec<Value> = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let targets: Vec<Vec<Lit>> = shown.iter().filter_map(|p| to_value(&p.1).map(|v| vec![v.to_lit()])).collect();
    let consts = harvest_consts(&targets, out);
    let ints: Vec<i64> = xs.iter().filter_map(|v| if let Value::Int(i) = v { Some(*i) } else { None }).collect();
    let lo = (-100i64).max(*ints.iter().chain([-30].iter()).min().unwrap());
    let hi = 300i64.min(*ints.iter().chain([130].iter()).max().unwrap());
    let mut lams: Vec<(LamKind, Bank)> = Vec::new();
    if ty == Ty::Int {
        lams.push((LamKind::Fu, lambda_bank(lang, LamKind::Fu, int_range(lo, hi + 1), default_lambda_consts(), 15000)));
        lams.push((LamKind::Fp, lambda_bank(lang, LamKind::Fp, int_range(lo, hi + 1), default_lambda_consts(), 15000)));
    }
    if ty == Ty::Str {
        let mut chars: Vec<String> = xs.iter().filter_map(|v| v.as_str()).flat_map(|s| s.chars().map(|c| c.to_string()).collect::<Vec<_>>()).collect();
        chars.extend("abcdefghijklmnopqrstuvwxyz".chars().map(|c| c.to_string()));
        chars.sort();
        chars.dedup();
        let sc: Vec<Value> = consts[1].1.iter().take(6).cloned().collect();
        let dom: Vec<Vec<Value>> = chars.iter().map(|c| vec![Value::str(c)]).collect();
        lams.push((LamKind::Fc, lambda_bank(lang, LamKind::Fc, dom, vec![(Ty::Int, (0..4).map(Value::Int).collect()), (Ty::Str, sc)], 15000)));
    }
    let n = xs.len();
    Bank::new(lang, BankArgs { ctx_vals: vec![xs.iter().cloned().map(Some).collect()], var_types: vec![("h0".into(), ty)], consts, prims: None, max_entries: 300000, max_str: 120000, exclude_ho: false, n, lam_present: vec![] }, lams)
}

// ------------------------------------------------------------------------------------- the assembly readings

/// One world's assembly readings.
struct AsmWorld<'a> {
    l: &'a Loaded,
    ctx: &'a super::comp_readout::AsmCtx,
    lib: &'a Library,
    w: &'a World<'a>,
    ix: &'a TrainIndex,
    ty_in: Ty,
    ty_out: Ty,
    ks: &'a [(usize, usize)],
    kmax: usize,
    fill: &'a FillCfg,
    readings: &'a [&'a str],
    heads: &'a [(String, usize)],
    /// The world's own program's canonical template (reading a2's leave-out).
    target: Option<&'a LeaveTarget>,
    asm_mult: usize,
}

/// A candidate text with its constants as typed holes, filled from the shown pairs (its own
/// constants first), checked.
fn fill_check(lib: &Library, w: &World, t: &str, fc: &FillCfg) -> Checked {
    let Ok(p) = prefix::parse(t) else { return Checked { program: None, shown: false, hidden: false, execs: 1, exhausted: false } };
    let (sk, orig) = abstract_consts(&p);
    let f = fill_with(lib, &sk, w.shown, fc, &orig);
    let hidden = f.program.as_ref().is_some_and(|q| w.hidden_ok(q));
    Checked { shown: f.program.is_some(), hidden, program: f.program, execs: f.executions, exhausted: f.exhausted }
}

fn check_text(w: &World, t: &str) -> Checked {
    prefix::parse(t).map_or(Checked { program: None, shown: false, hidden: false, execs: 1, exhausted: false }, |p| w.check(&p))
}

/// The first templates of a candidate list, at most `k`.
fn first_templates(c: &[(String, bool)], k: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    c.iter().filter(|x| seen.insert(template_text(&x.0))).take(k).map(|x| x.0.clone()).collect()
}

/// The candidates of a stream checked in order until `budget` executions (`base` spent first) and at
/// least `k` candidates.
fn check_until(stream: &[String], k: usize, budget: usize, base: usize, f: &mut dyn FnMut(&str) -> Checked) -> Vec<Checked> {
    let mut used = base;
    let mut out = Vec::new();
    for t in stream {
        if out.len() >= k && used >= budget { break; }
        let c = f(t);
        used += c.execs;
        out.push(c);
    }
    out
}

/// Per reading T: asm_T (the beam), asm_T_fill (its first K templates, constants filled), nm_T
/// (the no-model beam over the same pool, by text) and nm_T_fill (by template, filled), each at
/// every K, and nm_T@exec(asm_T@K), nm_T_fill@exec(asm_T_fill@K) at the beam's executions.
fn asm_arms(arms: &mut BTreeMap<String, Outcome>, export: &mut BTreeMap<String, (Vec<Checked>, usize)>, a: AsmWorld) -> BTreeMap<String, J> {
    let mut left = BTreeMap::new();
    let w = a.w;
    let fc = FillCfg { lossy_only: false, ..*a.fill };
    let ty_sh = Some(a.ty_out);
    let n_pool = a.ctx.parts[a.ty_in.name()].len();
    for &tier in a.readings {
        let lo = match tier {
            "b" => LeaveOut::default(),
            "a1" => LeaveOut { behaviour: true, template: None },
            _ => LeaveOut { behaviour: true, template: a.target.map(|t| t.as_str().to_string()) },
        };
        let t0 = Instant::now();
        let ao = asm_candidates(a.l, a.ctx, a.lib, w.shown, a.ty_in.name(), a.kmax, &lo);
        let checked: Vec<Checked> = ao.cands.iter().map(|(t, _)| check_text(w, t)).collect();
        let secs = t0.elapsed().as_secs_f64();
        let name = format!("asm_{tier}");
        for &(k, _) in a.ks {
            let ch: Vec<Checked> = checked.iter().take(k).cloned().collect();
            let mut o = outcome(a.ix, &ch, secs);
            o.executions += ao.pre;
            o.executions_to_hit = o.executions_to_hit.map(|x| x + ao.pre);
            arms.insert(format!("{name}@{k}"), o);
        }
        // filled: the beam drawn for asm_mult × K, the first K templates, constants as holes
        let t1 = Instant::now();
        let af = asm_candidates(a.l, a.ctx, a.lib, w.shown, a.ty_in.name(), a.kmax * a.asm_mult.max(1), &lo);
        let ft = first_templates(&af.cands, a.kmax);
        let checked_f: Vec<Checked> = ft.iter().map(|t| fill_check(a.lib, w, t, &fc)).collect();
        let secs_f = t1.elapsed().as_secs_f64();
        export.insert(format!("{name}_fill"), (checked_f.clone(), af.pre));
        for &(k, _) in a.ks {
            let ch: Vec<Checked> = checked_f.iter().take(k).cloned().collect();
            let mut o = outcome(a.ix, &ch, secs_f);
            o.executions += af.pre;
            o.executions_to_hit = o.executions_to_hit.map(|x| x + af.pre);
            arms.insert(format!("{name}_fill@{k}"), o);
        }
        // the no-model beam over the same pool (whole parts kept only in reading b)
        let whole = !lo.behaviour;
        let need = |pre: &str| a.ks.iter().filter_map(|&(k, _)| arms.get(&format!("{pre}@{k}")).map(|o| o.executions)).max().unwrap_or(0);
        let budget = need(&name);
        let budget_f = need(&format!("{name}_fill"));
        let t2 = Instant::now();
        let parts = nm_parts(&ao.pool_text, &ao.pool_vals, false);
        let n_max = a.kmax.max(budget.saturating_sub(n_pool)) + 1;
        let stream = nm_candidates(a.lib, a.heads, &parts, ty_sh, whole, false, n_max, 24);
        let nm = check_until(&stream, a.kmax, budget, n_pool, &mut |t| check_text(w, t));
        let secs_n = t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        let parts_t = nm_parts(&ao.pool_text, &ao.pool_vals, true);
        let stream_t = nm_candidates(a.lib, a.heads, &parts_t, ty_sh, whole, true, 20000, 24);
        let nmf = check_until(&stream_t, a.kmax, budget_f, n_pool, &mut |t| fill_check(a.lib, w, t, &fc));
        let secs_nf = t3.elapsed().as_secs_f64();
        for (nn, list, secs, against) in [(format!("nm_{tier}"), &nm, secs_n, name.clone()), (format!("nm_{tier}_fill"), &nmf, secs_nf, format!("{name}_fill"))] {
            for &(k, _) in a.ks {
                let ch: Vec<Checked> = list.iter().take(k).cloned().collect();
                let mut o = outcome(a.ix, &ch, secs);
                o.executions += n_pool;
                o.executions_to_hit = o.executions_to_hit.map(|x| x + n_pool);
                arms.insert(format!("{nn}@{k}"), o);
                if let Some(ex) = arms.get(&format!("{against}@{k}")).map(|o| o.executions) {
                    let ch = prefix_by_exec(list, ex, n_pool);
                    let mut o = outcome(a.ix, &ch, 0.0);
                    o.executions = n_pool + ch.iter().map(|c| c.execs).sum::<usize>();
                    o.executions_to_hit = o.executions_to_hit.map(|x| x + n_pool);
                    arms.insert(format!("{nn}@exec({against}@{k})"), o);
                }
            }
        }
        // the no-model controls' executions against the budgets they are matched to: short when the
        // candidate stream ended (the fill stream is capped at 20,000 templates) before the budget
        let used = |l: &[Checked]| n_pool + l.iter().map(|c| c.execs).sum::<usize>();
        left.insert(tier.to_string(), json!({"by_behaviour": ao.left_out.0, "by_template": ao.left_out.1, "pool": ao.pool_text.len(), "nm_stream": stream.len(), "nm_fill_stream": stream_t.len(),
            "nm_executions": used(&nm), "nm_budget": budget, "nm_short": used(&nm) < budget, "nm_fill_executions": used(&nmf), "nm_fill_budget": budget_f, "nm_fill_short": used(&nmf) < budget_f}));
    }
    left
}

// ------------------------------------------------------------------------------------- the bank-guided arms

/// One world's bank-guided readings.
struct BankWorld<'a> {
    l: &'a Loaded,
    ctx: &'a super::comp_readout::AsmCtx,
    lib: &'a Library,
    lang: &'a Lang<'a>,
    w: &'a World<'a>,
    ix: &'a TrainIndex,
    ks: &'a [(usize, usize)],
    kmax: usize,
    fill: &'a FillCfg,
    head: &'a LoadedHead,
    m: usize,
    ext: usize,
    mult: usize,
    /// The world's own program: read only for the ranks and reachability it reports.
    program: Option<&'a str>,
}

/// The world's bank from its shown inputs at the head's cap, scored; the beam (reading a1's
/// leave-out: no value equal to the shown outputs, no whole-part candidate) on the first M values
/// in the head's order (bank_s), the bank's leaves first and then the head's order (bank_sl, the
/// leaf fix of the design) and in the cost order (bank_c), each unfilled and filled; the bank's
/// nodes are every bank arm's first executions. Reading a1 drawn for ext × K candidates gives
/// asm_a1x (and its filled variant), read within the bank arms' executions. Returns the world's
/// bank reading (size, nodes, reachability, ranks).
fn bank_arms(arms: &mut BTreeMap<String, Outcome>, a: BankWorld) -> J {
    let w = a.w;
    let fc = FillCfg { lossy_only: false, ..*a.fill };
    let t0 = Instant::now();
    let Some(sb) = set_bank(a.lang, a.lib, w.shown, a.program, a.head.cap) else { return J::Null };
    let bank_secs = t0.elapsed().as_secs_f64();
    let ew = embed_unit(&a.l.vars, &a.l.header.dims, &[w.shown.to_vec()]).remove(0);
    let sc = score_bank(a.l, &a.head.vars, &a.head.dims, w.shown, &ew, &sb.bank);
    let ranks = rank_reading(&sc, &sb.labels, &[10, 100, 500, a.m, 5000]);
    let nodes = sb.nodes.max(0) as usize;
    // the pool candidates: not wholly failing, not the shown outputs (a1), distinct values
    let ok: Vec<usize> = (0..sb.bank.len()).filter(|&i| {
        let v = &sb.bank[i].vals;
        !v.iter().all(|x| *x == Val::Fail) && !(v.len() == w.shown.len() && v.iter().zip(w.shown).all(|(x, q)| *x == q.1))
    }).collect();
    let mut by_score = ok.clone();
    by_score.sort_by(|&x, &y| sc[y].total_cmp(&sc[x]).then(x.cmp(&y)));
    // the leaf fix: the bank's leaves (h0, the constants) first in the bank's
    // order whatever their score, then the scored values, within the same M
    let leaf_of = |i: usize| prefix::parse(&sb.bank[i].text).map(|l| is_leaf(&l)).unwrap_or(false);
    let leaves: Vec<usize> = ok.iter().copied().filter(|&i| leaf_of(i)).collect();
    let by_score_leaves: Vec<usize> = leaves.iter().copied().chain(by_score.iter().copied().filter(|&i| !leaf_of(i))).collect();
    let mut out_j = json!({"bank": sb.bank.len(), "nodes": sb.nodes, "parts": sb.parts, "parts_in_bank": sb.parts_in_bank, "root_in_bank": sb.root_in_bank,
        "reachable": sb.parts > 0 && sb.parts == sb.parts_in_bank, "ranks": ranks, "bank_secs": bank_secs, "leaves": leaves.len(),
        "leaves_in_bank_s_pool": by_score.iter().take(a.m).filter(|&&i| leaf_of(i)).count()});
    let mut budgets: BTreeMap<String, usize> = BTreeMap::new();
    for (name, order) in [("bank_s", &by_score), ("bank_sl", &by_score_leaves), ("bank_c", &ok)] {
        let pool: Vec<usize> = order.iter().copied().take(a.m).collect();
        let pos_in_pool = pool.iter().filter(|&&i| sb.labels[i]).count();
        out_j[format!("{name}_positives_in_pool")] = json!(pos_in_pool);
        let texts: Vec<String> = pool.iter().map(|&i| sb.bank[i].text.clone()).collect();
        let vals: Vec<Vec<Val>> = pool.iter().map(|&i| sb.bank[i].vals.clone()).collect();
        let t1 = Instant::now();
        let (cands, executed, _) = beam_on_pool(a.l, a.ctx, a.lib, w.shown, a.kmax * a.mult.max(1), false, texts, vals);
        let pre = nodes + executed;
        let checked: Vec<Checked> = cands.iter().take(a.kmax).map(|(t, _)| check_text(w, t)).collect();
        let secs = t1.elapsed().as_secs_f64() + bank_secs;
        let ft = first_templates(&cands, a.kmax);
        let checked_f: Vec<Checked> = ft.iter().map(|t| fill_check(a.lib, w, t, &fc)).collect();
        for &(k, _) in a.ks {
            for (nn, list) in [(name.to_string(), &checked), (format!("{name}_fill"), &checked_f)] {
                let ch: Vec<Checked> = list.iter().take(k).cloned().collect();
                let mut o = outcome(a.ix, &ch, secs);
                o.executions += pre;
                o.executions_to_hit = o.executions_to_hit.map(|x| x + pre);
                budgets.insert(format!("{nn}@{k}"), o.executions);
                arms.insert(format!("{nn}@{k}"), o);
            }
        }
    }
    // reading a1 extended, within the bank arms' executions
    let lo = LeaveOut { behaviour: true, template: None };
    let ty_in = set_types_of(w.shown).map(|x| x.0).unwrap_or(Ty::Int);
    let ao = asm_candidates(a.l, a.ctx, a.lib, w.shown, ty_in.name(), a.kmax * a.ext.max(1), &lo);
    let checked: Vec<Checked> = ao.cands.iter().map(|(t, _)| check_text(w, t)).collect();
    let ft = first_templates(&ao.cands, a.kmax * a.ext.max(1));
    let mut used = ao.pre;
    let budget_f = budgets.iter().filter(|(k, _)| k.contains("_fill@")).map(|(_, v)| *v).max().unwrap_or(0);
    let mut checked_f = Vec::new();
    for t in &ft {
        if used >= budget_f { break; }
        let c = fill_check(a.lib, w, t, &fc);
        used += c.execs;
        checked_f.push(c);
    }
    for &(k, _) in a.ks {
        for (src, list, against) in [("asm_a1x", &checked, "bank_s"), ("asm_a1x", &checked, "bank_sl"), ("asm_a1x", &checked, "bank_c"), ("asm_a1x_fill", &checked_f, "bank_s_fill"), ("asm_a1x_fill", &checked_f, "bank_sl_fill"), ("asm_a1x_fill", &checked_f, "bank_c_fill")] {
            let Some(&ex) = budgets.get(&format!("{against}@{k}")) else { continue };
            let ch = prefix_by_exec(list, ex, ao.pre);
            let mut o = outcome(a.ix, &ch, 0.0);
            o.executions = ao.pre + ch.iter().map(|c| c.execs).sum::<usize>();
            o.executions_to_hit = o.executions_to_hit.map(|x| x + ao.pre);
            arms.insert(format!("{src}@exec({against}@{k})"), o);
        }
    }
    out_j["a1x_candidates"] = json!(ao.cands.len());
    out_j
}

fn set_types_of(shown: &[Pair]) -> Option<(Ty, Ty)> {
    super::bank_train::set_types(shown)
}

// ------------------------------------------------------------------------------------- the portfolio

/// The combined reading: copy + fill (CF), the assembly beam's reading a1
/// filled (asm) and the decoder (D, per seed) as one proposer at K candidates, the split fixed
/// before the run: `thirds` takes the first ⌈K/3⌉ of CF, then ⌊K/3⌋ of asm, then the rest of D;
/// `rr` interleaves their ranks (CF, asm, D, CF, ...) to K. A source's executions before its
/// candidates (the beam's pool and scoring) count once when any of its candidates is read. Each
/// solved world is also attributed to every source whose candidates in the portfolio solve it
/// (`port_T_from_S`).
fn portfolio(arms: &mut BTreeMap<String, Outcome>, src: &BTreeMap<String, (Vec<Checked>, usize)>, ix: &TrainIndex, ks: &[(usize, usize)]) {
    let (Some(cf), Some(asm)) = (src.get("CF"), src.get("asm_a1_fill")) else { return };
    for &(k, seeds) in ks {
        let dkeys: Vec<String> = if seeds == 0 { vec![format!("D@{k}")] } else { (0..seeds).map(|s| format!("D@{k}/s{s}")).collect() };
        for dk in dkeys {
            let Some(d) = src.get(&dk) else { continue };
            let tag = &dk["D".len()..];
            let parts = [("CF", cf), ("asm", asm), ("D", d)];
            let thirds = [k.div_ceil(3), k / 3, k - k.div_ceil(3) - k / 3];
            let mut take_th: Vec<(usize, usize)> = Vec::new();
            for (si, n) in thirds.iter().enumerate() {
                for r in 0..(*n).min(parts[si].1 .0.len()) { take_th.push((si, r)); }
            }
            let mut take_rr: Vec<(usize, usize)> = Vec::new();
            let mut r = 0;
            while take_rr.len() < k && parts.iter().any(|p| r < p.1 .0.len()) {
                for si in 0..3 {
                    if take_rr.len() < k && r < parts[si].1 .0.len() { take_rr.push((si, r)); }
                }
                r += 1;
            }
            for (name, take) in [("port_thirds", &take_th), ("port_rr", &take_rr)] {
                let ch: Vec<Checked> = take.iter().map(|&(si, r)| parts[si].1 .0[r].clone()).collect();
                let mut o = outcome(ix, &ch, 0.0);
                let pre: usize = (0..3).filter(|si| take.iter().any(|x| x.0 == *si)).map(|si| parts[si].1 .1).sum();
                o.executions += pre;
                o.executions_to_hit = o.executions_to_hit.map(|x| x + pre);
                arms.insert(format!("{name}{tag}"), o);
                for (si, (sname, _)) in parts.iter().enumerate() {
                    let solved = take.iter().any(|&(s2, r)| s2 == si && { let c = &parts[si].1 .0[r]; c.shown && c.hidden });
                    arms.insert(format!("{name}_from_{sname}{tag}"), Outcome { solved, ..Default::default() });
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- the readout

#[derive(Default)]
struct Agg {
    worlds: usize,
    solved: BTreeMap<String, usize>,
    overfit_candidates: BTreeMap<String, usize>,
    overfit_only_worlds: BTreeMap<String, usize>,
    first_consistent_solves: BTreeMap<String, usize>,
    executions: BTreeMap<String, usize>,
    draws: BTreeMap<String, usize>,
    fill_exhausted: BTreeMap<String, usize>,
    secs: BTreeMap<String, f64>,
    novelty: BTreeMap<String, BTreeMap<String, usize>>,
    recall_hits: BTreeMap<String, usize>,
    behaviour_class: BTreeMap<String, BTreeMap<String, usize>>,
    ret_bin: BTreeMap<String, BTreeMap<String, usize>>,
    ret_edit: BTreeMap<String, BTreeMap<String, usize>>,
    pool_edit: BTreeMap<String, BTreeMap<String, usize>>,
    class_in_retrieved: BTreeMap<String, usize>,
    asm_bin: BTreeMap<String, BTreeMap<String, usize>>,
    match_src: BTreeMap<String, BTreeMap<String, usize>>,
    skeleton: BTreeMap<String, BTreeMap<String, usize>>,
}

fn dist_key(d: usize) -> String {
    if d > 8 { ">8".into() } else { d.to_string() }
}

fn add_arm(a: &mut Agg, key: &str, o: &Outcome) {
    *a.solved.entry(key.into()).or_default() += usize::from(o.solved);
    *a.overfit_candidates.entry(key.into()).or_default() += o.overfit;
    *a.overfit_only_worlds.entry(key.into()).or_default() += usize::from(!o.solved && o.consistent > 0);
    *a.first_consistent_solves.entry(key.into()).or_default() += usize::from(o.first_consistent_solves);
    *a.executions.entry(key.into()).or_default() += o.executions;
    *a.draws.entry(key.into()).or_default() += o.draws;
    *a.fill_exhausted.entry(key.into()).or_default() += o.fill_exhausted;
    *a.secs.entry(key.into()).or_default() += o.secs;
    if let Some(n) = &o.novelty {
        *a.novelty.entry(key.into()).or_default().entry(n.clone()).or_default() += 1;
        *a.recall_hits.entry(key.into()).or_default() += usize::from(is_recall(n));
    }
    if let Some(b) = &o.behaviour_class {
        *a.behaviour_class.entry(key.into()).or_default().entry(b.clone()).or_default() += 1;
    }
    if let Some(b) = &o.ret_bin {
        *a.ret_bin.entry(key.into()).or_default().entry(b.clone()).or_default() += 1;
    }
    if let Some(d) = o.ret_edit {
        *a.ret_edit.entry(key.into()).or_default().entry(dist_key(d)).or_default() += 1;
    }
    if let Some(d) = o.pool_edit {
        *a.pool_edit.entry(key.into()).or_default().entry(dist_key(d)).or_default() += 1;
    }
    if let Some(b) = &o.asm_bin {
        *a.asm_bin.entry(key.into()).or_default().entry(b.clone()).or_default() += 1;
    }
    if let Some(c) = o.class_in_retrieved {
        *a.class_in_retrieved.entry(key.into()).or_default() += usize::from(c);
    }
    if let Some(s) = &o.pool_src {
        let bin = o.asm_bin.as_ref().or(o.novelty.as_ref()).cloned().unwrap_or_else(|| "hit".into());
        *a.match_src.entry(key.into()).or_default().entry(format!("{bin}|{}", if s.is_empty() { "?" } else { s })).or_default() += 1;
    }
    if let Some(s) = &o.skeleton {
        *a.skeleton.entry(key.into()).or_default().entry(s.clone()).or_default() += 1;
    }
}

/// A program's skeleton: its template's root operator and its children's heads (a variable's name,
/// a constant's type), e.g. `(add mul t_s0008)`.
pub fn skeleton(l: &Lit) -> String {
    let t = template(l);
    let head = |x: &Lit| -> String {
        match x {
            Lit::Tuple(v) => match (v.first().and_then(Lit::as_str), v.get(1).and_then(Lit::as_str)) {
                (Some("var"), Some(n)) => n.to_string(),
                (Some(h), _) => h.to_string(),
                _ => "?".into(),
            },
            _ => "K".into(),
        }
    };
    match &t {
        Lit::Tuple(v) if !matches!(v.first().and_then(Lit::as_str), Some("var" | "const") | None) => {
            format!("({})", std::iter::once(head(&t)).chain(v[1..].iter().map(head)).collect::<Vec<_>>().join(" "))
        }
        _ => head(&t),
    }
}

fn ty_of(v: &Val) -> Option<Ty> {
    match v {
        Val::Int(_) => Some(Ty::Int),
        Val::Str(_) => Some(Ty::Str),
        Val::Bool(_) => Some(Ty::Bool),
        _ => None,
    }
}

fn family(c: &Case) -> String {
    c.steps.iter().map(|s| s.0.name()).collect::<Vec<_>>().join("+")
}

/// The D_shuf partner of each world: a world of another family with the same input and output
/// types, chosen by a hash of the seed and the world id (None when there is none).
pub fn shuffle_partners(cases: &[Case], types: &[Option<(Ty, Ty)>], seed: u64) -> Vec<Option<usize>> {
    (0..cases.len()).map(|i| {
        let t = types[i]?;
        let f = family(&cases[i]);
        let cand: Vec<usize> = (0..cases.len()).filter(|&j| j != i && types[j] == Some(t) && family(&cases[j]) != f).collect();
        (!cand.is_empty()).then(|| cand[(hash(&format!("{seed}:{}", cases[i].id)) % cand.len() as u64) as usize])
    }).collect()
}

/// Per-pool data: programs, texts, real flags and (with the heads) the program embeddings.
struct Pool {
    srcs: Vec<String>,
    lits: Vec<Lit>,
    real: Vec<bool>,
    keys: Vec<Vec<f32>>,
    ids: Vec<String>,
}

/// The readout of decoder `d` (on encoder checkpoint `l`) on `cases`; `train_manifest` names the
/// training worlds for the overlap groups.
pub fn readout(d: &LoadedDec, l: &Loaded, cases: &[Case], train_manifest: &str, cfg: &ReadCfg) -> Result<J, String> {
    let (ed, enc) = (&l.header.dims, &l.vars);
    let (dd, dec, dv) = (&d.header.dims, &d.vars, &d.vocab);
    if d.header.enc_dims != *ed || d.header.enc_step != l.header.step {
        return Err(format!("the decoder was trained on the encoder at step {} (d {}), this one is at step {} (d {})", d.header.enc_step, d.header.enc_dims.d, l.header.step, ed.d));
    }
    if dd.d_enc != ed.d {
        return Err("the decoder's encoder width differs".into());
    }
    let has = |a: &str| cfg.arms.iter().any(|x| x == a);
    // the library that executes every candidate: the newest build's
    let libs = part_libs(l);
    let lib_rc: Rc<Library> = libs.iter().rev().flatten().next().cloned().unwrap_or_else(|| Rc::new(Library::empty()));
    let lib: &Library = &lib_rc;
    // the enumerator's language: the primitives and the decoder's library tokens, by the library's weights
    let dec_toks: HashSet<&str> = dv.lib.iter().map(|s| s.token.as_str()).collect();
    let order = lang_order(dv, lib);
    let lang = Lang::new(lib, &order);
    // overlap: the training manifest's worlds and the builds' bank worlds (as the composition branch)
    let banks = manifest_bank_worlds(l);
    let rules: HashSet<(String, String, String)> = manifest_ids(train_manifest)?.iter().chain(&banks).filter_map(|x| rule_key(x)).collect();
    let ix = train_index(l);
    let held_ids: HashSet<&str> = cases.iter().map(|c| c.id.as_str()).collect();
    let held_rules: HashSet<(String, String, String)> = cases.iter().filter_map(|c| rule_key(&c.id)).collect();
    let real_rules: HashSet<(String, String, String)> = ix.real_worlds.iter().filter_map(|(w, _)| rule_key(w)).collect();
    let overlap_by_classes = cases.iter().filter(|c| rule_key(&c.id).is_some_and(|k| rules.contains(&k) || real_rules.contains(&k))).count();
    // the copy pools per input type, with the contrastive heads' program embeddings
    let heads = enc.get("nce.set.out").is_some();
    let mut pools: BTreeMap<&str, Pool> = BTreeMap::new();
    for ty in ["int", "str"] {
        let (lits, texts, real, ids, srcs) = copy_pool_src(l, ty, cfg.copy_pool, cfg.seed);
        let mut keys = Vec::new();
        if heads && (has("copy_je") || has("copy_je_fill")) {
            // a program the encoder cannot read (longer than its positions) gets a zero key
            let progs: Vec<Option<Prog>> = texts.iter().map(|t| l.table.vocab.tokens(t).ok().filter(|k| k.ids.len() <= ed.max_t).map(|k| prog_of(&l.table.vocab, &k))).collect();
            let ok: Vec<usize> = (0..progs.len()).filter(|&i| progs[i].is_some()).collect();
            let mut kk = vec![vec![0.0f32; ed.d]; progs.len()];
            for ch in ok.chunks(256) {
                let pr: Vec<&Prog> = ch.iter().map(|&i| progs[i].as_ref().unwrap()).collect();
                for (&i, k) in ch.iter().zip(unit_rows(&nce_progs(enc, ed, &pr).untracked().to_vec(), ed.d)) { kk[i] = k; }
            }
            keys = kk;
        }
        pools.insert(ty, Pool { srcs, lits, real, keys, ids });
    }
    // the class-key self-check: the builder's ids recomputed for training classes of the pools
    let mut key_check = (0usize, 0usize);
    for (ty, p) in &pools {
        let t = Ty::parse(ty).unwrap();
        for (i, lit) in p.lits.iter().enumerate().step_by((p.lits.len() / 100).max(1)) {
            let _ = i;
            let ret = super::dec_gram::infer_ty(dv, lit, &[t]);
            if let Some(r) = ret {
                key_check.1 += 1;
                key_check.0 += usize::from(class_id(lib, lit, &[t], r).and_then(|id| l.table.class_index(&id)).is_some());
            }
        }
    }
    let types: Vec<Option<(Ty, Ty)>> = cases.iter().map(|c| { let p = c.sets[0].0.first()?; Some((ty_of(p.0.first()?)?, ty_of(&p.1)?)) }).collect();
    let shuf = shuffle_partners(cases, &types, cfg.seed);
    // grammar reachability of every world's program
    let mut reach: BTreeMap<String, BTreeMap<String, [usize; 2]>> = BTreeMap::new();
    let mut reach_w: Vec<Result<(), String>> = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let r = match (types[i], c.program.as_deref().map(prefix::parse)) {
            (Some((a, b)), Some(Ok(lit))) => linearise(dv, &lit, &[a], b, dd.max_len, d.header.cfg.all_str_holes).map(|_| ()),
            (None, _) => Err("input or output type".into()),
            (_, None) => Err("no program".into()),
            (_, Some(Err(e))) => Err(e),
        };
        for (g, k) in [("all", "all".to_string()), ("kind", c.kind.clone()), ("family", family(c))] {
            let e = reach.entry(g.into()).or_default().entry(k).or_default();
            e[0] += usize::from(r.is_ok());
            e[1] += 1;
        }
        reach_w.push(r);
    }
    // the retrieval-conditioned arms' pools (the copy + fill pool's programs the decoder can read)
    let rcfg = d.header.cfg.ret;
    let want_r = has("r") || has("r_wrong") || has("r_noex");
    if want_r && (dd.ret_m == 0 || rcfg.is_none()) {
        return Err("the retrieval-conditioned arms need a decoder trained with retrieval (--ret)".into());
    }
    let rpools: Vec<RetPool> = if want_r { ret_pools_of(l, dv, dd, rcfg.as_ref().unwrap()) } else { Vec::new() };
    // the assembly beam (wm-comp's recovery beam) as an arm
    // the readings of §14.42: b (as §14.41), a1 (behaviour leave-out), a2 (a1 and template leave-out)
    let readings: Vec<&str> = [("asm", "b"), ("asm_a1", "a1"), ("asm_a2", "a2")].iter().filter(|x| has(x.0)).map(|x| x.1).collect();
    let bank_head: Option<LoadedHead> = if has("bank") { Some(load_head(cfg.bank_head.as_deref().ok_or("the bank arms need --bank-head")?)?) } else { None };
    let asm = (!readings.is_empty() || bank_head.is_some()).then(|| super::comp_readout::asm_ctx(l, lib, cfg.groups.as_deref(), cfg.asm_parts));
    // the no-model beam's heads: the assembly beam's, by name, in vocabulary order
    let nm_heads: Vec<(String, usize)> = asm.as_ref().map(|a| { let mut h = a.heads.clone(); h.sort(); h.into_iter().map(|(i, n)| (l.table.vocab.name(i).to_string(), n)).collect() }).unwrap_or_default();
    // templates compare canonically (derive::Canon: library calls expanded, constants abstracted,
    // commutative arguments sorted) in reading a2's leave-out and in the bins
    let canon = super::derive::Canon::new(lib);
    // the bins' pools: the copy + fill pool's class ids and templates, the assembly parts' texts and templates
    let bin_pools: BTreeMap<String, BinPool> = pools.iter().map(|(ty, p)| {
        let mut templates: HashSet<String> = p.lits.iter().filter_map(|x| canon.text(x).or_else(|| text(&template(x)))).collect();
        let mut part_texts = HashSet::new();
        if let Some(a) = &asm {
            part_texts.extend(a.parts[*ty].iter().map(|x| x.text.clone()));
            templates.extend(a.templates[*ty].iter().cloned());
        }
        (ty.to_string(), BinPool { classes: p.ids.iter().cloned().collect(), templates, part_texts })
    }).collect();
    // every hit's nearest template in the whole copy + fill pool
    let mut tix: BTreeMap<String, TemplateIndex> = pools.iter().map(|(ty, p)| (ty.to_string(), TemplateIndex::with_sources(&p.lits, &p.srcs))).collect();
    // the composed training rows' skeletons
    let comp_skel: HashSet<String> = pools.values().flat_map(|p| p.lits.iter().zip(&p.srcs).filter(|(_, s)| *s == "composed").map(|(x, _)| skeleton(x))).collect();
    // the worlds behind the split moves (the moves part's moves.json), for the "moved classes" group
    let moved_worlds: HashSet<String> = l.manifests.iter().filter_map(|m| std::fs::read_to_string(m.root.join("moves.json")).ok())
        .filter_map(|t| serde_json::from_str::<J>(&t).ok()).flat_map(|j| j["worlds"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default()).collect();
    let mut pool_edit_cache: HashMap<(String, String), (usize, String)> = HashMap::new();
    let mut groups: BTreeMap<String, Agg> = BTreeMap::new();
    let mut worlds_out: Vec<J> = Vec::new();
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
    let mut bclass_cache: HashMap<String, &'static str> = HashMap::new();
    let t_all = Instant::now();
    for (wi, c) in cases.iter().enumerate() {
        if cfg.collect_verified { VERIFIED.with(|v| *v.borrow_mut() = Some(BTreeSet::new())); }
        let Some((ty_in, ty_out)) = types[wi] else { *skipped.entry("input or output type".into()).or_default() += 1; continue };
        let (sh, hi) = &c.sets[0];
        let xs: Vec<Value> = sh.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
        let hx: Vec<Value> = hi.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
        let w = World { lib, shown: sh, hidden: hi, xs, hx };
        let rk = rule_key(&c.id);
        let overlap = rk.as_ref().is_some_and(|k| rules.contains(k));
        let ks_w = cfg.ks_of(!overlap);
        let kmax = ks_w.iter().map(|x| x.0).max().unwrap_or(10);
        let rule = if overlap { "overlap" } else { "fresh" };
        // the world's own behaviour class, recomputed on the class probe inputs
        let beh = world_behaviour(l, lib, c, ty_in, ty_out);
        let mut keys = vec!["all".to_string(), format!("kind:{}", c.kind), format!("rule:{rule}"), format!("kind:{}|rule:{rule}", c.kind), format!("beh:{beh}"), format!("rule:{rule}|beh:{beh}"), format!("beh:{beh}|kind:{}", c.kind)];
        if !moved_worlds.is_empty() {
            let mv = if moved_worlds.contains(&c.id) { "yes" } else { "no" };
            keys.extend([format!("moved:{mv}"), format!("rule:{rule}|moved:{mv}"), format!("beh:{beh}|moved:{mv}")]);
        }
        let mut arms: BTreeMap<String, Outcome> = BTreeMap::new();
        let sig = [ty_in];
        let c_real = cond(enc, ed, &[sh.as_slice()]);
        // retrieval: the m nearest pool programs to this world's shown pairs, and to the D_shuf
        // partner's (the wrong world: another family, the same types), each with its execution
        // feature on the shown pairs it was retrieved for
        let mut ret_ix: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        let mut ret_ex: BTreeMap<&str, usize> = BTreeMap::new();
        let mut ret_true: Option<Vec<RetItem>> = None;
        let mut ret_wrong: Option<Vec<RetItem>> = None;
        let rpool = pool_of(&rpools, ty_in);
        if let (true, Some(rp), Some(rc)) = (want_r, rpool, rcfg.as_ref()) {
            let q = queries(enc, ed, &c_real).remove(0);
            let ixs = top_n(rp, &scores(rp, &[q.as_slice()])[0], rc.m, None);
            let (it, ex) = ret_items(rp, lib, &ixs, sh, rc);
            for a in ["R", "R_noex"] { ret_ix.insert(a, ixs.clone()); ret_ex.insert(a, ex); }
            ret_true = Some(it);
            if let (true, Some(j)) = (has("r_wrong"), shuf[wi]) {
                let psh = cases[j].sets[0].0.as_slice();
                let qp = queries(enc, ed, &cond(enc, ed, &[psh])).remove(0);
                let ixp = top_n(rp, &scores(rp, &[qp.as_slice()])[0], rc.m, None);
                let (itp, exp) = ret_items(rp, lib, &ixp, psh, rc);
                ret_ix.insert("R_wrong", ixp);
                ret_ex.insert("R_wrong", exp);
                ret_wrong = Some(itp);
            }
        }
        let conds: Vec<(&str, Option<Cond>)> = vec![
            ("D", has("d").then(|| c_real.clone())),
            ("D_zero", has("zero").then(|| c_real.zeroed())),
            ("D_shuf", if has("shuf") { shuf[wi].map(|j| cond(enc, ed, &[cases[j].sets[0].0.as_slice()])) } else { None }),
            ("R", if has("r") { ret_true.clone().map(|it| c_real.clone().with_ret(vec![it])) } else { None }),
            ("R_wrong", ret_wrong.clone().map(|it| c_real.clone().with_ret(vec![it]))),
            ("R_noex", if has("r_noex") { ret_true.clone().map(|it| c_real.clone().with_ret(vec![it]).zeroed()) } else { None }),
        ];
        // checked candidate lists of D and R, for the matched-executions readings
        let mut lists: BTreeMap<String, Vec<Checked>> = BTreeMap::new();
        // the portfolio's sources: checked lists in each source's order, with executions spent before them
        let mut port_lists: BTreeMap<String, (Vec<Checked>, usize)> = BTreeMap::new();
        for (name, cnd) in &conds {
            let Some(cnd) = cnd else { continue };
            let mut cache = HashMap::new();
            if ks_w.iter().any(|x| x.0 == 10) {
                let t0 = Instant::now();
                let props = beam(dec, dd, dv, cnd, &sig, ty_out, 10);
                let ch = check_props(dv, &w, &props, &cfg.fill, &mut cache);
                arms.insert(format!("{name}@10"), outcome(&ix, &ch, t0.elapsed().as_secs_f64()));
                if matches!(*name, "D" | "R") { lists.insert(format!("{name}@10"), ch); }
            }
            let big: Vec<(usize, usize)> = ks_w.iter().copied().filter(|x| x.0 > 10).collect();
            let n_seeds = big.iter().map(|x| x.1).max().unwrap_or(0);
            for s in 0..n_seeds {
                let ks_s: Vec<usize> = big.iter().filter(|x| x.1 > s).map(|x| x.0).collect();
                let kd = *ks_s.iter().max().unwrap();
                let t0 = Instant::now();
                // the same seed for every conditioning
                let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ (s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (wi as u64));
                let all = draws(dec, dd, dv, cnd, &sig, ty_out, kd, kd * cfg.draw_factor, cfg.temp, &mut rng);
                let draw_secs = t0.elapsed().as_secs_f64();
                for &k in &ks_s {
                    let t1 = Instant::now();
                    let props = distinct(&all, k);
                    let ch = check_props(dv, &w, &props, &cfg.fill, &mut cache);
                    let n_draw = draws_to(&all, k);
                    let mut o = outcome(&ix, &ch, draw_secs * n_draw as f64 / all.len().max(1) as f64 + t1.elapsed().as_secs_f64());
                    o.draws = n_draw;
                    arms.insert(format!("{name}@{k}/s{s}"), o);
                    if matches!(*name, "D" | "R") { lists.insert(format!("{name}@{k}/s{s}"), ch); }
                }
            }
        }
        // the retrieval's execution features count as the arm's executions (once per world)
        for (a, ex) in &ret_ex {
            for (k, o) in arms.iter_mut() {
                if k.split('@').next() == Some(*a) {
                    o.executions += ex;
                    o.executions_to_hit = o.executions_to_hit.map(|x| x + ex);
                }
            }
        }
        if has("s") {
            let t0 = Instant::now();
            let need_nodes = arms.iter().filter(|(k, _)| k.starts_with("D@")).map(|(_, o)| o.executions as i64).max().unwrap_or(0);
            let (hits, nodes) = enumerate(&lang, lib, sh, ty_in, ty_out, kmax, need_nodes, cfg.s_nodes);
            let secs = t0.elapsed().as_secs_f64();
            let checked: Vec<(Checked, i64)> = hits.iter().map(|(p, at)| { let mut c = w.check(p); c.execs = 0; (c, *at) }).collect();
            for &(k, _) in &ks_w {
                let ch: Vec<Checked> = checked.iter().take(k).map(|x| x.0.clone()).collect();
                let mut o = outcome(&ix, &ch, secs * ch.len() as f64 / checked.len().max(1) as f64);
                o.executions = checked.get(k.min(checked.len()).saturating_sub(1)).map_or(nodes as usize, |x| x.1 as usize);
                o.executions_to_hit = o.hit_rank.map(|r| checked[r - 1].1 as usize);
                arms.insert(format!("S@{k}"), o);
            }
            // S at the decoder's executions (per decoder arm at each K)
            let dkeys: Vec<(String, usize)> = arms.iter().filter(|(k, _)| k.starts_with("D@")).map(|(k, o)| (k.clone(), o.executions)).collect();
            for (k, ex) in dkeys {
                let ch: Vec<Checked> = checked.iter().take_while(|x| x.1 <= ex as i64).map(|x| x.0.clone()).collect();
                let mut o = outcome(&ix, &ch, 0.0);
                o.executions = ex;
                arms.insert(format!("S@exec({k})"), o);
            }
        }
        let pool = &pools[ty_in.name()];
        if heads && (has("copy_je") || has("copy_je_fill")) {
            let t0 = Instant::now();
            let q = unit_rows(&nce_sets(enc, ed, &[sh.as_slice()]).untracked().to_vec(), ed.d).remove(0);
            let mut sc: Vec<(f32, usize)> = pool.keys.iter().enumerate().map(|(i, k)| (k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>(), i)).collect();
            sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let top: Vec<usize> = sc.iter().take(kmax).map(|x| x.1).collect();
            let rank_secs = t0.elapsed().as_secs_f64();
            if has("copy_je") {
                let t1 = Instant::now();
                let checked: Vec<Checked> = top.iter().map(|&i| w.check(&pool.lits[i])).collect();
                let secs = rank_secs + t1.elapsed().as_secs_f64();
                for &(k, _) in &ks_w {
                    let ch: Vec<Checked> = checked.iter().take(k).cloned().collect();
                    arms.insert(format!("copy_je@{k}"), outcome(&ix, &ch, secs * ch.len() as f64 / checked.len().max(1) as f64));
                }
            }
            if has("copy_je_fill") {
                let t1 = Instant::now();
                let fc = FillCfg { lossy_only: false, ..cfg.fill };
                let checked: Vec<Checked> = top.iter().map(|&i| {
                    let (sk, orig) = abstract_consts(&pool.lits[i]);
                    let f = fill_with(lib, &sk, sh, &fc, &orig);
                    let hidden = f.program.as_ref().is_some_and(|p| w.hidden_ok(p));
                    Checked { shown: f.program.is_some(), hidden, program: f.program, execs: f.executions, exhausted: f.exhausted }
                }).collect();
                let secs = rank_secs + t1.elapsed().as_secs_f64();
                for &(k, _) in &ks_w {
                    let ch: Vec<Checked> = checked.iter().take(k).cloned().collect();
                    arms.insert(format!("copy_je_fill@{k}"), outcome(&ix, &ch, secs * ch.len() as f64 / checked.len().max(1) as f64));
                }
                port_lists.insert("CF".into(), (checked.clone(), 0));
                // matched executions: copy + fill within each D and R reading's executions, and
                // D and R (their longest list) within copy + fill's at K = 100
                let dr: Vec<(String, usize)> = arms.iter().filter(|(k, _)| (k.starts_with("D@") || k.starts_with("R@")) && !k.contains("exec(")).map(|(k, o)| (k.clone(), o.executions)).collect();
                for (k, ex) in dr {
                    let ch = prefix_by_exec(&checked, ex, 0);
                    let mut o = outcome(&ix, &ch, 0.0);
                    o.executions = ch.iter().map(|c| c.execs).sum();
                    arms.insert(format!("copy_je_fill@exec({k})"), o);
                }
                if let Some(cf100) = arms.get("copy_je_fill@100").map(|o| o.executions) {
                    for (k, list) in &lists {
                        let Some((a, rest)) = k.split_once('@') else { continue };
                        if !(rest.starts_with("1000") || rest.starts_with("100/")) { continue; }
                        let base = ret_ex.get(a).copied().unwrap_or(0);
                        let ch = prefix_by_exec(list, cf100, base);
                        let mut o = outcome(&ix, &ch, 0.0);
                        o.executions = base + ch.iter().map(|c| c.execs).sum::<usize>();
                        arms.insert(format!("{a}@exec(copy_je_fill@100)/{rest}"), o);
                    }
                }
            }
        }
        if has("copy_beh") {
            // model-free: every pool program on the shown inputs, ranked by the shown outputs it gives
            let t0 = Instant::now();
            let mut sc: Vec<(usize, usize)> = pool.lits.iter().enumerate().map(|(i, p)| {
                let v = run_lit(lib, p, &w.xs);
                (v.iter().zip(sh.iter()).filter(|(a, q)| **a == q.1).count(), i)
            }).collect();
            sc.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let n_pool = sc.len();
            let checked: Vec<Checked> = sc.iter().take(kmax).map(|&(_, i)| w.check(&pool.lits[i])).collect();
            let secs = t0.elapsed().as_secs_f64();
            for &(k, _) in &ks_w {
                let ch: Vec<Checked> = checked.iter().take(k).cloned().collect();
                let mut o = outcome(&ix, &ch, secs);
                // the ranking ran every pool program once on the shown inputs
                o.executions = n_pool;
                arms.insert(format!("copy_beh@{k}"), o);
            }
        }
        let mut asm_left = BTreeMap::new();
        let mut bank_j = J::Null;
        if let (Some(ctx), Some(bh)) = (&asm, &bank_head) {
            bank_j = bank_arms(&mut arms, BankWorld { l, ctx, lib, lang: &lang, w: &w, ix: &ix, ks: &ks_w, kmax, fill: &cfg.fill, head: bh, m: cfg.bank_m, ext: cfg.asm_ext, mult: cfg.asm_fill_mult, program: c.program.as_deref() });
        }
        // reading a2's leave-out target, once per world (the one canonical form, `LeaveTarget`)
        let a2_target = c.program.as_deref().map(|p| LeaveTarget::of(&canon, p));
        if let Some(ctx) = &asm {
            asm_left = asm_arms(&mut arms, &mut port_lists, AsmWorld { l, ctx, lib, w: &w, ix: &ix, ty_in, ty_out, ks: &ks_w, kmax, fill: &cfg.fill, readings: &readings, heads: &nm_heads, target: a2_target.as_ref(), asm_mult: cfg.asm_fill_mult });
        }
        if has("port") {
            for (k, list) in lists.iter().filter(|(k, _)| k.starts_with("D@")) { port_lists.insert(k.clone(), (list.clone(), 0)); }
            portfolio(&mut arms, &port_lists, &ix, &ks_w);
        }
        // every hit's behaviour class among the builds' classes, its bin against the arm's
        // retrieved programs, and its nearest template in the whole copy + fill pool
        let mut whole_part: Option<bool> = None;
        for (name, o) in arms.iter_mut() {
            let Some(h) = o.hit.clone() else { continue };
            let b = *bclass_cache.entry(h.clone()).or_insert_with(|| prefix::parse(&h).map_or("undefined_on_probes", |p| behaviour_class(l, lib, &p, &sig, ty_out)));
            o.behaviour_class = Some(b.to_string());
            let Ok(hl) = prefix::parse(&h) else { continue };
            let arm = name.split('@').next().unwrap_or("");
            if let (Some(rix), Some(rp)) = (ret_ix.get(arm), rpool) {
                let rl: Vec<&Lit> = rix.iter().map(|&i| &rp.entries[i].lit).collect();
                let (bin, k) = ret_bin(&hl, &rl);
                o.ret_bin = Some(bin.to_string());
                o.ret_edit = Some(k);
                let hc = class_id(lib, &hl, &sig, ty_out).and_then(|id| l.table.class_index(&id));
                o.class_in_retrieved = Some(hc.is_some() && rix.iter().any(|&i| rp.entries[i].class == hc));
            }
            if let Some(t) = tix.get_mut(ty_in.name()) {
                let (d, src) = pool_edit_cache.entry((ty_in.name().to_string(), h.clone())).or_insert_with(|| t.nearest_src(&hl)).clone();
                o.pool_edit = Some(d);
                o.pool_src = Some(src);
            }
            if arm.starts_with("asm_") || arm.starts_with("nm_") || arm.starts_with("bank_") {
                let whole = *whole_part.get_or_insert_with(|| {
                    pool.lits.iter().any(|p| w.shown_ok(p) && w.hidden_ok(p))
                        || asm.as_ref().is_some_and(|a| a.parts[ty_in.name()].iter().any(|p| prefix::parse(&p.text).is_ok_and(|q| w.shown_ok(&q) && w.hidden_ok(&q))))
                });
                let cid = class_id(lib, &hl, &sig, ty_out);
                let bin = hit_bin(&bin_pools[ty_in.name()], &canon, &hl, cid.as_deref(), whole);
                o.asm_bin = Some(bin.to_string());
                if bin == "assembled" { o.skeleton = Some(if comp_skel.contains(&skeleton(&hl)) { "seen" } else { "new" }.into()); }
            }
        }
        for k in &keys {
            let a = groups.entry(k.clone()).or_default();
            a.worlds += 1;
            for (name, o) in &arms { add_arm(a, name, o); }
            // union and only, per K (and per seed for sampling)
            for (name, _) in arms.iter().filter(|(n, _)| n.starts_with("D@")) {
                let kk: String = name["D@".len()..].split('/').next().unwrap().to_string();
                if let Some(s) = arms.get(&format!("S@{kk}")) {
                    let dd_ = arms[name].solved;
                    let tag = &name["D".len()..];
                    *a.solved.entry(format!("S∪D{tag}")).or_default() += usize::from(dd_ || s.solved);
                    *a.solved.entry(format!("D_only{tag}")).or_default() += usize::from(dd_ && !s.solved);
                    *a.solved.entry(format!("S_only{tag}")).or_default() += usize::from(!dd_ && s.solved);
                }
            }
        }
        for k in &keys {
            let a = groups.get_mut(k).unwrap();
            for (name, o) in arms.iter().filter(|(n, _)| (n.starts_with("asm_") || n.starts_with("nm_") || n.starts_with("bank_")) && !n.contains("exec(")) {
                let Some((arm, kk)) = name.split_once('@') else { continue };
                let Some(cf) = arms.get(&format!("copy_je_fill@{kk}")) else { continue };
                *a.solved.entry(format!("{arm}∪CF@{kk}")).or_default() += usize::from(o.solved || cf.solved);
                *a.solved.entry(format!("{arm}_onlyCF@{kk}")).or_default() += usize::from(o.solved && !cf.solved);
            }
            for pre in ["D", "R"] {
                for (name, o) in arms.iter().filter(|(n, _)| n.starts_with(&format!("{pre}@")) && !n.contains("exec(")) {
                    let kk = name[pre.len() + 1..].split('/').next().unwrap();
                    let Some(cf) = arms.get(&format!("copy_je_fill@{kk}")) else { continue };
                    let tag = &name[pre.len()..];
                    *a.solved.entry(format!("{pre}∪CF{tag}")).or_default() += usize::from(o.solved || cf.solved);
                    *a.solved.entry(format!("{pre}_onlyCF{tag}")).or_default() += usize::from(o.solved && !cf.solved);
                    *a.solved.entry(format!("CF_only{pre}{tag}")).or_default() += usize::from(!o.solved && cf.solved);
                }
            }
        }
        let verified: Option<Vec<String>> = VERIFIED.with(|v| v.borrow_mut().take().map(|s| s.into_iter().collect()));
        worlds_out.push(json!({"verified": verified, "world": c.id, "retrieved": ret_ix.iter().map(|(a, v)| (a.to_string(), v.iter().map(|&i| rpool.map_or(String::new(), |p| p.entries[i].text.clone())).collect::<Vec<_>>())).collect::<BTreeMap<_, _>>(), "kind": c.kind, "family": family(c), "overlap": overlap, "behaviour": beh, "types": [ty_in.name(), ty_out.name()], "program": c.program,
            "grammar_expresses_program": reach_w[wi].is_ok(), "grammar_refusal": reach_w[wi].as_ref().err(),
            "shuffled_from": shuf[wi].map(|j| cases[j].id.clone()), "ks": ks_w, "a2_tau": asm.as_ref().map(|a| a.adj.tau),
            "bank_or_trace_rule_match": rk.as_ref().is_some_and(|k| real_rules.contains(k)), "asm_pool": asm_left, "bank": bank_j, "arms": arms}));
        if let Some(p) = &cfg.progress {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                let _ = writeln!(f, "{}", worlds_out.last().unwrap());
            }
        }
        eprintln!("world {}/{} {} ({:.0}s)", wi + 1, cases.len(), c.id, t_all.elapsed().as_secs_f64());
    }
    // the means over seeds of the sampled arms
    let mean_seeds = |m: &BTreeMap<String, usize>| -> BTreeMap<String, J> {
        let mut acc: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for (k, v) in m {
            if let Some((base, s)) = k.rsplit_once("/s") {
                if s.parse::<usize>().is_ok() {
                    let e = acc.entry(base.to_string()).or_default();
                    e.0 += *v as f64;
                    e.1 += 1;
                }
            }
        }
        acc.into_iter().map(|(k, (s, n))| (k, json!({"mean": s / n as f64, "seeds": n}))).collect()
    };
    let gj: BTreeMap<String, J> = groups.iter().map(|(k, a)| (k.clone(), json!({
        "worlds": a.worlds, "solved": a.solved, "solved_mean_over_seeds": mean_seeds(&a.solved),
        "overfit_candidates": a.overfit_candidates, "overfit_only_worlds": a.overfit_only_worlds, "first_consistent_solves": a.first_consistent_solves,
        "executions": a.executions, "draws": a.draws, "fill_exhausted_sketches": a.fill_exhausted, "secs": a.secs,
        "novelty_of_hits": a.novelty, "recall_hits": a.recall_hits, "behaviour_class_of_hits": a.behaviour_class,
        "retrieval_bins_of_hits": a.ret_bin, "assembly_bins_of_hits": a.asm_bin, "nearest_training_template_source_of_hits": a.match_src, "assembled_hit_skeletons": a.skeleton, "edit_to_retrieved_of_hits": a.ret_edit, "edit_to_pool_of_hits": a.pool_edit, "hit_class_among_retrieved": a.class_in_retrieved,
    }))).collect();
    // leakage: library tokens whose provenance names a held-out world or its rule; real classes on held-out rules
    let lib_leak: Vec<J> = lib.entries.iter().filter(|e| dec_toks.contains(e.token.as_str())).filter_map(|e| {
        let p = &e.provenance;
        let by_id = held_ids.iter().any(|h| p.contains(h));
        let by_rule = p.split(|ch: char| ch.is_whitespace() || ch == ',' || ch == ';' || ch == '"').filter_map(rule_key).any(|k| held_rules.contains(&k));
        (by_id || by_rule).then(|| json!({"token": e.token, "provenance": p, "held_out_id": by_id, "held_out_rule": by_rule}))
    }).collect();
    let real_on_held_id = ix.real_worlds.iter().filter(|(w, _)| held_ids.contains(w.as_str())).count();
    let real_on_held_rule: BTreeMap<String, usize> = ix.real_worlds.iter().filter(|(w, _)| rule_key(w).is_some_and(|k| held_rules.contains(&k))).fold(BTreeMap::new(), |mut m, (_, s)| { *m.entry(s.clone()).or_default() += 1; m });
    let table = solved_table(&gj);
    let bank_ranks: BTreeMap<String, J> = ["all", "fresh", "beh_fresh"].iter().map(|g| {
        let v: Vec<J> = worlds_out.iter().filter(|x| !x["bank"].is_null() && match *g { "fresh" => x["overlap"] == json!(false), "beh_fresh" => x["behaviour"] == json!("fresh"), _ => true }).map(|x| x["bank"]["ranks"].clone()).collect();
        (g.to_string(), super::bank_train::rank_summary(&v, &[10, 100, 500, cfg.bank_m, 5000]))
    }).collect();
    Ok(json!({
        "table": table,
        "decoder": {"dir": d.dir.display().to_string(), "step": d.header.step, "rows_seen": d.header.rows_seen, "real_rows": d.header.real_rows, "dims": dd, "vocab": dv.len(), "library_tokens": dv.lib.len(), "params": dec.count_per_seed()},
        "encoder": {"step": l.header.step, "d": ed.d, "params": enc.count_per_seed()},
        "cfg": cfg, "worlds": cases.len(), "skipped": skipped,
        "overlap": {"rule": "family, parameters and kind (a surface as its source) of a world of the training manifest or a bank world the builds' manifests name", "worlds_overlapping": cases.iter().filter(|c| rule_key(&c.id).is_some_and(|k| rules.contains(&k))).count(),
                    "with_real_classes_families": overlap_by_classes, "bank_worlds_in_manifests": banks.len()},
        "grammar_reachability": reach,
        "copy_pool": pools.iter().map(|(k, v)| (k.to_string(), json!({"programs": v.lits.len(), "real": v.real.iter().filter(|x| **x).count()}))).collect::<BTreeMap<_, _>>(), "contrastive_heads": heads,
        "class_key_self_check": {"training_classes_recomputed": key_check.1, "found_by_recomputed_key": key_check.0, "note": "keys recomputed with the newest build's library; a class keyed under an earlier library may differ"},
        "enumerator": {"library_tokens": order.len(), "node_cap": cfg.s_nodes},
        "retrieval": {"cfg": rcfg, "pools": rpools.iter().map(|p| json!({"type": p.ty.name(), "copy_pool": p.copy_pool_size, "readable": p.entries.len()})).collect::<Vec<_>>()},
        "assembly": asm.as_ref().map(|a| json!({"tau": a.tau, "parts": a.parts.iter().map(|(k, v)| (k.clone(), v.len())).collect::<BTreeMap<_, _>>(), "heads": a.heads.len()})),
        "bank_head": bank_head.as_ref().map(|h| json!({"dir": cfg.bank_head, "cap": h.cap, "dims": h.dims, "validation_table": h.header["validation_table"], "steps": h.header["steps"], "best": h.header["best"]})),
        "bank_ranks": bank_ranks,
        "train_index": {"classes": ix.classes, "distinct_programs": ix.texts.len(), "templates": ix.templates.len(), "parts": ix.parts.len()},
        "leakage": {"library_tokens_naming_held_out": lib_leak, "real_classes_on_held_out_world_ids": real_on_held_id, "real_classes_on_held_out_rules_by_source": real_on_held_rule},
        "disclosures": {
            "admission": "verified solution: executed on the shown and the hidden pairs; the decoder's log-probability orders candidates only",
            "fill": "a sketch's holes: only the first assignment (by rank sum) that gives every shown output is tried, at most fill.budget executions; fill_exhausted_sketches counts sketches whose budget ended before every assignment was tried",
            "executions": "a decoder, copy_je or copy_je_fill execution is one program run on the shown inputs; copy_beh's ranking runs every pool program once; the enumerator's executions are bank nodes, which reuse their sub-programs' values; the decoder's forward passes are not counted; wall-clock is on this readout's device for every arm; draws counts the samples drawn for a sampled arm's K",
            "seeds": "D, D_zero and D_shuf draw with the same seed per world and seed index; a sampled arm's K is the first K distinct token sequences of its draws",
            "fresh_k": "the K given as fresh_k is read on the rule:fresh worlds only, with fresh_seeds seeds (one seed: a single draw sequence, no spread over seeds)",
            "pair_order": "the shown pairs in the manifest's order at read time; training draws each step's shown subset in a random order",
            "behaviour_class": "a hit's outputs on its signature's probe inputs keyed as the builder keys classes, looked up among the builds' classes",
            "retrieval": "R reads the shown pairs and the m nearest copy + fill pool programs to them by the JE heads' cosine (pool programs the encoder and the grammar can read), each as its template with every constant a hole and its execution feature: which shown pairs it gives after fill (its own constants first, the feature's fill budget); the feature's executions count once per world in every R reading. R_wrong takes the retrieval (programs and features) of the D_shuf partner's shown pairs; R_noex zeroes the example tokens and keeps the true retrieval and its features. Hit bins against the arm's retrieved programs: copy (a retrieved text), fill (a retrieved template), structural_edit (template edit distance 1..EDIT_MAX on preorder atoms), novel_structure (more); edit_to_pool is the same distance to the nearest template of the whole copy + fill pool; hit_class_among_retrieved counts hits whose behaviour class is a retrieved program's",
            "matched_executions": "copy_je_fill@exec(X): copy + fill's candidates in its order within X's executions on the world; X@exec(copy_je_fill@100)/K: X's candidates (its K-list in its order, R's feature executions spent first) within copy + fill@100's executions",
            "assembly": "asm_T: wm-comp's recovery beam from the shown pairs (heads from E, slots from the part pool and assembled parts one level down, up to 3 levels); its first K candidates of the largest K read; executions are the parts run to build the world's pool, the assembled parts run for scoring and the candidates checked. Readings: b leaves nothing out; a1 leaves out the parts whose values on the shown inputs are the shown outputs and the nearest whole-part candidates; a2 also the parts whose template (constants abstracted) is the world's own program's. asm_T_fill: the beam drawn for asm_fill_mult × K candidates, the first of each template kept, the first K templates read, each candidate's constants as typed holes filled from the shown pairs (its own constants first) within fill.budget executions, lossy_only off as copy + fill. nm_T: the no-model beam (asm_read: whole parts where the reading keeps them, then one head of the beam's head set over pool parts, by node count; heads in vocabulary order; parts in the pool's order), distinct texts; nm_T_fill: the same over the pool's first part per template, distinct templates, filled as asm_T_fill; both count the pool's parts run as their first executions; nm_T@exec(asm_T@K) is the no-model list within the beam's executions on the world. Bins (asm_read::hit_bin): retrieved (the hit's behaviour class is a copy + fill pool class, or its text a pool part), filled (its template a pool program's or part's), whole_part_exists (neither, but a single copy + fill pool program or assembly part verifies the world alone), assembled (none of these, and at least two disjoint non-leaf proper sub-programs), one_part (the rest)",
            "bank": "bank_s / bank_c: the world's bank from its shown inputs (the enumerator's bank: bottom-up by cost, observational equivalence on the shown inputs, constants from the shown outputs) grown to the head's node cap; its values scored by the bank head (the frozen encoder's E of the shown pairs and E′ of each input → value pair set); the assembly beam with reading a1's leave-out on the first bank_m values, not wholly failing and not the shown outputs, in the head's order (bank_s), the bank's leaves (h0, the constants) first in the bank's order whatever their score and then the head's order within the same bank_m (bank_sl), or the bank's cost order (bank_c); candidates and filled templates as asm_T and asm_T_fill; the bank's nodes count as each bank arm's first executions, the head's forward passes are not counted. asm_a1x: reading a1 drawn for asm_ext × K candidates (its filled templates checked until the largest filled bank arm's executions), read within each bank arm's executions on the world (exec(...)). Per world: bank size, nodes, the solution's sub-program values (non-leaf, over h0, no lambda, root included) present in the bank (reachable: all of them), and the ranks of those values under the head's order and the cost order; the world's program is read only for these",
            "portfolio": "port_thirds / port_rr: copy + fill, the assembly beam's reading a1 filled, and D (per seed) as one proposer at K candidates, the split fixed before the run: thirds takes the first ceil(K/3) copy + fill candidates, then floor(K/3) of the beam's, then the rest from D; rr interleaves the three by rank to K; candidates are not deduplicated across sources; the beam's pool and scoring executions count once when any of its candidates is read; port_T_from_S marks the worlds whose solution in the portfolio came from source S (every source that found one); the union of the three arms at full K, after the fact, is an oracle bound only",
            "behaviour_groups": "beh:fresh holds the worlds whose own program's class key, recomputed on the class probe inputs with the newest build's library, is in no training class (a held-out class or none); beh:train those whose key is a training class; beh:undefined those whose program does not parse or is defined on fewer than 4 probe inputs",
        },
        "groups": gj,
        "per_world": worlds_out,
        "wording": "verified solution; proposal hit rate.",
        "secs": t_all.elapsed().as_secs_f64(),
    }))
}

/// Solved worlds and executions per arm and group, a sampled arm as its mean over seeds (with the
/// seeds' solved counts): `{group: {arm: {solved, executions, seeds?}}}` for the main groups.
pub fn solved_table(groups: &BTreeMap<String, J>) -> J {
    let mut out = serde_json::Map::new();
    for (g, a) in groups {
        if !(g == "all" || g.starts_with("rule:") || g.starts_with("beh:")) { continue; }
        let mut acc: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        let ex = &a["executions"];
        for (k, v) in a["solved"].as_object().into_iter().flatten() {
            let base = match k.rsplit_once("/s") { Some((b, s)) if s.parse::<usize>().is_ok() && !k.contains("exec(") => b.to_string(), _ => k.clone() };
            let e = acc.entry(base).or_default();
            e.0.push(v.as_f64().unwrap_or(0.0));
            if let Some(x) = ex[k].as_f64() { e.1.push(x); }
        }
        let rows: serde_json::Map<String, J> = acc.into_iter().map(|(k, (s, e))| {
            let m = |v: &[f64]| if v.is_empty() { J::Null } else { json!(v.iter().sum::<f64>() / v.len() as f64) };
            let mut r = json!({"solved": m(&s), "executions": m(&e)});
            if s.len() > 1 { r["seeds"] = json!(s); }
            (k, r)
        }).collect();
        out.insert(g.clone(), J::Object(rows));
    }
    J::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::worlds::cases;

    #[test]
    fn rule_keys() {
        let k = |s: &str| rule_key(s).map(|(a, b, c)| format!("{a}|{b}|{c}"));
        assert_eq!(k("gen/affine.sur.3,2.s1000001").as_deref(), Some("affine|3,2|src"));
        assert_eq!(k("world:gen/clamp+mod.nm.5,41_8.s4").as_deref(), Some("clamp+mod|5,41_8|nm"));
        assert_eq!(k("worlds/w02_word_box"), None);
    }

    fn ix(texts: &[&str]) -> TrainIndex {
        let mut i = TrainIndex { texts: HashSet::new(), templates: HashSet::new(), parts: HashSet::new(), real_worlds: vec![], classes: 0, template_src: HashMap::new() };
        for t in texts { i.add(&prefix::parse(t).unwrap()); }
        i
    }

    #[test]
    fn novelty_bins_abstract_constants() {
        let i = ix(&["(add (mul h0 3) 1)", "(revs (upper h0))"]);
        let b = |t: &str| novelty(&i, &prefix::parse(t).unwrap());
        assert_eq!(b("(add (mul h0 3) 1)"), "exact_copy");
        assert_eq!(b("(add (mul h0 4) -7)"), "same_template_new_constants");
        assert!(is_recall(b("(add (mul h0 4) -7)")));
        assert_eq!(b("(t_s0158 h0 3)"), "single_library_token");
        // a known part under new constants, composed anew
        assert_eq!(b("(sub (mul h0 4) 7)"), "novel_composition");
        assert_eq!(b("(cat (upper h0) h0)"), "novel_composition");
        assert_eq!(b("(sub (div h0 4) 7)"), "novel_structure");
        // templates and holes from constants
        assert_eq!(prefix::to_prefix(&template(&prefix::parse("(cat h0 \"ab\")").unwrap())).unwrap(), "(cat h0 K_str)");
        let (sk, orig) = abstract_consts(&prefix::parse("(add (mul h0 3) (sum_l [1 2]))").unwrap());
        assert_eq!(prefix::to_prefix(&sk.lit).unwrap(), "(add (mul h0 __hole0) (sum_l __hole1))");
        assert_eq!(sk.holes, [Ty::Int, Ty::LInt]);
        assert_eq!(orig[0], Some(Lit::Int(3)));
    }

    /// Hits against retrieved programs: copy, fill, structural edit by template node edits, novel
    /// structure; the nearest pool template; matched-executions prefixes.
    #[test]
    fn retrieval_bins_and_edit_distances() {
        let p = |t: &str| prefix::parse(t).unwrap();
        let (a, b) = (p("(add (mul h0 3) 1)"), p("(cat h0 \"ab\")"));
        let r = [&a, &b];
        assert_eq!(ret_bin(&p("(add (mul h0 3) 1)"), &r), ("copy", 0));
        assert_eq!(ret_bin(&p("(add (mul h0 7) 200)"), &r), ("fill", 0));
        assert_eq!(ret_bin(&p("(sub (mul h0 7) 2)"), &r), ("structural_edit", 1));
        assert_eq!(ret_bin(&p("(add (div (mul h0 3) 2) 1)"), &r), ("structural_edit", 2));
        assert_eq!(ret_bin(&p("(revs (upper (lower (revs (upper h0)))))"), &r).0, "novel_structure");
        assert_eq!(atom_edit(&[1, 2, 3], &[1, 3], 5), 1);
        assert_eq!(atom_edit(&[1, 2, 3, 4, 5, 6], &[7], 2), 3);
        let mut t = TemplateIndex::new(&[a.clone(), b.clone()]);
        assert_eq!(t.nearest(&p("(add (mul h0 9) 4)")), 0);
        assert_eq!(t.nearest(&p("(sub (mul h0 9) 4)")), 1);
        let ck = |e: usize| Checked { program: None, shown: false, hidden: false, execs: e, exhausted: false };
        let l = vec![ck(3), ck(4), ck(5)];
        assert_eq!(prefix_by_exec(&l, 7, 0).len(), 2);
        assert_eq!(prefix_by_exec(&l, 7, 1).len(), 1);
        assert_eq!(prefix_by_exec(&l, 2, 0).len(), 0);
    }

    /// Outcomes count a solve once, at its rank, the overfit candidates, and the first consistent one.
    #[test]
    fn outcome_counting() {
        let i = ix(&["(add h0 1)"]);
        let p = |t: &str| Some(prefix::parse(t).unwrap());
        let ch = vec![
            Checked { program: None, shown: false, hidden: false, execs: 3, exhausted: true },
            Checked { program: p("(mul h0 2)"), shown: true, hidden: false, execs: 1, exhausted: false },
            Checked { program: p("(add h0 1)"), shown: true, hidden: true, execs: 2, exhausted: false },
            Checked { program: p("(add 1 h0)"), shown: true, hidden: true, execs: 1, exhausted: false },
        ];
        let o = outcome(&i, &ch, 0.5);
        assert!(o.solved && !o.first_consistent_solves);
        assert_eq!((o.candidates, o.consistent, o.overfit, o.hit_rank, o.executions, o.executions_to_hit), (4, 3, 1, Some(3), 7, Some(6)));
        assert_eq!(o.hit.as_deref(), Some("(add h0 1)"));
        assert_eq!(o.novelty.as_deref(), Some("exact_copy"));
        assert_eq!(o.fill_exhausted, 1);
        let o = outcome(&i, &ch[..2], 0.0);
        assert!(!o.solved && o.overfit == 1 && o.hit.is_none());
        // distinct proposals: the first k distinct of the draws, best first
        let pr = |ids: &[u32], lp: f64| Proposal { ids: ids.to_vec(), logp: lp };
        let ps = [pr(&[1], -3.0), pr(&[2], -1.0), pr(&[1], -3.0), pr(&[3], -0.5)];
        let d = distinct(&ps, 2);
        assert_eq!(d.iter().map(|p| p.ids[0]).collect::<Vec<_>>(), [2, 1]);
        assert_eq!((draws_to(&ps, 2), draws_to(&ps, 3), draws_to(&ps, 9)), (2, 4, 4));
        // the plan: K = 1000 on fresh worlds only, one seed
        let c = ReadCfg::plan();
        assert_eq!(c.ks_of(false), vec![(10, 0), (100, 3)]);
        assert_eq!(c.ks_of(true), vec![(10, 0), (100, 3), (1000, 1)]);
    }

    /// The enumerator's first programs come in cost order, of the output type, and a world's
    /// program is among them when cheap; worlds read from a manifest.
    #[test]
    fn enumerator_first_k() {
        let p = std::env::temp_dir().join(format!("dec_manifest_{}.tsv", std::process::id()));
        std::fs::write(&p, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\tfresh\ngen/affine.src.2,0.s1000000\taffine\tsrc\tsource\t2,0\t1000000\theldout\ttrue\n").unwrap();
        let (cs, _) = cases(p.to_str().unwrap(), &HashSet::new(), None, 1, 7).unwrap();
        let _ = std::fs::remove_file(&p);
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let (sh, hi) = &cs[0].sets[0];
        let (hits, nodes) = enumerate(&lang, &lib, sh, Ty::Int, Ty::Int, 100, 0, 200_000);
        assert!(hits.len() == 100 && nodes > 0);
        for w in hits.windows(2) { assert!(w[0].1 <= w[1].1); }
        let hx: Vec<Value> = hi.iter().filter_map(|q| q.0.first().and_then(to_value)).collect();
        let xs: Vec<Value> = sh.iter().filter_map(|q| q.0.first().and_then(to_value)).collect();
        let w = World { lib: &lib, shown: sh, hidden: hi, xs: xs.clone(), hx };
        let solved = hits.iter().any(|(p, _)| run_lit(&lib, p, &xs).iter().zip(sh.iter()).all(|(a, q)| *a == q.1) && w.hidden_ok(p));
        assert!(solved, "{:?} within 100 programs ({} hits, {nodes} nodes): {:?}", cs[0].program, hits.len(), hits.iter().take(40).map(|h| prefix::to_prefix(&h.0).unwrap()).collect::<Vec<_>>());
    }

    /// D_shuf's partner is a world of another family with the same input and output types.
    #[test]
    fn shuffle_partners_differ_in_family() {
        let p = std::env::temp_dir().join(format!("dec_shuf_{}.tsv", std::process::id()));
        let rows = ["gen/affine.src.2,0.s1\taffine\tsrc\tsource\t2,0\t1\theldout\ttrue", "gen/affine.src.3,1.s2\taffine\tsrc\tsource\t3,1\t2\theldout\ttrue", "gen/mod.src.6.s3\tmod\tsrc\tsource\t6\t3\theldout\ttrue"];
        std::fs::write(&p, format!("id\tfamily\tkind\tgroup\tparams\tseed\tsplit\tfresh\n{}\n", rows.join("\n"))).unwrap();
        let (cs, _) = cases(p.to_str().unwrap(), &HashSet::new(), None, 1, 7).unwrap();
        let _ = std::fs::remove_file(&p);
        let types = vec![Some((Ty::Int, Ty::Int)); 3];
        let s = shuffle_partners(&cs, &types, 1);
        assert_eq!(s, vec![Some(2), Some(2), s[2]]);
        assert!(matches!(s[2], Some(0) | Some(1)));
        assert_eq!(shuffle_partners(&cs, &[Some((Ty::Int, Ty::Int)), Some((Ty::Int, Ty::Int)), Some((Ty::Str, Ty::Str))], 1), vec![None, None, None]);
    }
}

/// Reading a2 (and its filled variant and no-model beams, the design) on one world, as the
/// readout's assembly arms read it: arms `asm_a2@K`, `asm_a2_fill@K`, `nm_a2@K`, `nm_a2_fill@K` and
/// the no-model beams at the beam's executions. For the stepwise readout.
#[allow(clippy::too_many_arguments)]
pub fn a2_arms(l: &Loaded, ctx: &super::comp_readout::AsmCtx, lib: &Library, shown: &[Pair], hidden: &[Pair], ix: &TrainIndex, ty_in: Ty, ty_out: Ty, ks: &[(usize, usize)], fill: &FillCfg, heads: &[(String, usize)], target: Option<&LeaveTarget>, asm_mult: usize) -> BTreeMap<String, Outcome> {
    let xs: Vec<Value> = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let hx: Vec<Value> = hidden.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let w = World { lib, shown, hidden, xs, hx };
    let kmax = ks.iter().map(|x| x.0).max().unwrap_or(10);
    let mut arms = BTreeMap::new();
    let mut export = BTreeMap::new();
    asm_arms(&mut arms, &mut export, AsmWorld { l, ctx, lib, w: &w, ix, ty_in, ty_out, ks, kmax, fill, readings: &["a2"], heads, target, asm_mult });
    arms
}

/// Reading a2 filled drawn for more candidates (the beam for `kmax` × `mult` candidates, its
/// distinct templates filled in order) and read within `budget` executions, the beam's pool and
/// scoring executions first: the comparison arm extended to another arm's total executions, as
/// reading a1 extended was. Returns the outcome and whether the budget was reached.
#[allow(clippy::too_many_arguments)]
pub fn a2_fill_within(l: &Loaded, ctx: &super::comp_readout::AsmCtx, lib: &Library, shown: &[Pair], hidden: &[Pair], ix: &TrainIndex, ty_in: Ty, budget: usize, kmax: usize, mult: usize, fill: &FillCfg, target: Option<&LeaveTarget>) -> (Outcome, bool) {
    let xs: Vec<Value> = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let hx: Vec<Value> = hidden.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
    let w = World { lib, shown, hidden, xs, hx };
    let fc = FillCfg { lossy_only: false, ..*fill };
    let lo = LeaveOut { behaviour: true, template: target.map(|t| t.as_str().to_string()) };
    let ao = asm_candidates(l, ctx, lib, shown, ty_in.name(), kmax * mult.max(1), &lo);
    let ft = first_templates(&ao.cands, kmax * mult.max(1));
    let mut used = ao.pre;
    let mut checked = Vec::new();
    // the budget binds when it stops the reading (spent, or the next template would overshoot it);
    // running out of templates under the budget does not
    let mut bound = false;
    for t in &ft {
        if used >= budget { bound = true; break; }
        let c = fill_check(lib, &w, t, &fc);
        if used + c.execs > budget { bound = true; break; }
        used += c.execs;
        checked.push(c);
    }
    let mut o = outcome(ix, &checked, 0.0);
    o.executions = used;
    o.executions_to_hit = o.executions_to_hit.map(|x| x + ao.pre);
    (o, bound)
}
