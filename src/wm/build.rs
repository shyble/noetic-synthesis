//! The B1 build: candidate programs from four sources, deduplicated by behaviour, split, executed with
//! step values, written as task records in hashed JSON-lines shards with a manifest.
//!
//! Sources: `library` (function entries), `trace` (the programs of trace v2 `exec` lines, their input
//! variable renamed to a hole), `random` (random well-typed programs) and `mutation` (one typed
//! sub-tree of a library body replaced); the last two fill the execution target (or the class
//! target) in about equal shares. A behaviour class is the outputs on the signature's fixed probe inputs
//! (`gen::probe_inputs`); its representative is the cheapest member (node count, then
//! library, trace, mutation, random, then the text), with a count of members per source. A program
//! defined on fewer than 4 probe inputs is its own class (library, trace) or rejected (random,
//! mutation); random and mutated programs constant on the probes are rejected.
//!
//! Split, fixed by `split_seed`: a held-out share of the starter families (each category's function
//! entries, shuffled), and of the worlds (acquired entries and traces) by a hash of each world's id,
//! so a world keeps its side in every build as the library grows; a mutation carries its
//! parent's family; a class of random programs only is held out by a hash of its behaviour. A class is
//! held out when any member's family or world is, so no behaviour of a held-out family reaches training.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as SJ};
use sha2::{Digest, Sha256};

use super::exec::{self, path_text};
use super::gen::{self, Scope};
use super::given;
use super::read::{self, LibEntry};
use crate::disc::interp::{call_entry, eval, Mode};
use crate::disc::lang::{Node, Ty};
use crate::disc::library::{free_vars, Library};
use crate::disc::lit::Lit;
use crate::disc::prefix::to_prefix;
use crate::disc::pyj::J;
use crate::disc::value::Value;

pub const FORMAT: &str = "noetic-wm-data";
pub const VERSION: i64 = 1;
/// The mask token of task 3 (a variable name no program uses).
pub const MASK: &str = "_mask";
const MIN_DEFINED: usize = 4;
const SHOWN_MAX: usize = 8;
const HIDDEN_MAX: usize = 8;

#[derive(Clone, Debug)]
pub struct Config {
    pub starter: String,
    pub snapshot: Option<String>,
    pub traces: Vec<String>,
    pub out: String,
    /// Executions to reach (library and trace programs first; random and mutated fill the rest).
    pub exec_target: usize,
    /// With a class target (> 0), random and mutated programs are drawn until the classes reach it
    /// instead.
    pub class_target: usize,
    /// Task-1 example sets per class (each from fresh inputs, with its own shown/hidden split).
    pub t1_sets: usize,
    /// Task-3 rows per class at most: every eligible sub-tree masked in turn, in path order.
    pub masks_max: usize,
    /// Whole-program task-3 rows (the root masked) per sub-tree row: `root_share / (1 - root_share)`
    /// of them per class, at least one, at most one per task-1 set.
    pub root_share: f64,
    /// The world generator's training manifest: its families (and the pairs it composes) as given
    /// programs (`given`), B data only.
    pub given_train: Option<String>,
    /// The held-out manifest: given classes with a held-out world's behaviour are dropped.
    pub given_heldout: Option<String>,
    /// Parameter settings per family and per pair at most.
    pub given_n: usize,
    /// Scope-drawn inputs per program, beside the probe inputs.
    pub k_scope: usize,
    pub gen_seed: u64,
    pub split_seed: u64,
    pub task_seed: u64,
    pub family_heldout: f64,
    pub world_heldout: f64,
    /// One in `random_heldout_mod` random-only classes is held out.
    pub random_heldout_mod: u64,
    pub shard_rows: usize,
    /// Search-bank files (JSON lines, gzipped when the name ends in `.gz`): passive behaviour data.
    pub banks: Vec<String>,
    /// New classes a bank file may give a build at most (its lines are read in cost order).
    pub bank_per_file: usize,
    /// An incremental build: what the earlier parts hold.
    pub known: Option<Known>,
}

impl Config {
    pub fn new(starter: &str, out: &str) -> Config {
        Config { starter: starter.into(), snapshot: None, traces: vec![], out: out.into(), exec_target: 100_000, class_target: 0, t1_sets: 16, masks_max: 64, root_share: 0.25, given_train: None, given_heldout: None, given_n: 64, k_scope: 16,
                 gen_seed: 20261101, split_seed: 20261102, task_seed: 20261103, family_heldout: 0.1, world_heldout: 0.2, random_heldout_mod: 10, shard_rows: 20_000, banks: vec![], bank_per_file: 200, known: None }
    }
    /// Whole-program task-3 rows for a class with `n_sub` sub-tree rows: about `root_share` of its
    /// task-3 rows, at least 1 (0 with a zero share).
    pub fn root_rows(&self, n_sub: usize) -> usize {
        if self.root_share <= 0.0 { return 0; }
        ((n_sub as f64 * self.root_share / (1.0 - self.root_share)).round() as usize).max(1)
    }
}

// --------------------------------------------------------------------------------------- values
pub fn val_json(v: &Value) -> SJ {
    match v {
        Value::Int(i) => json!(i),
        Value::Bool(b) => json!(b),
        Value::Str(s) => json!(s.as_ref()),
        Value::List(l) | Value::Tuple(l) => SJ::Array(l.iter().map(val_json).collect()),
    }
}
fn oval(v: &Option<Value>) -> SJ { v.as_ref().map_or(SJ::Null, val_json) }
fn args_json(a: &[Value]) -> SJ { SJ::Array(a.iter().map(val_json).collect()) }
/// A canonical text of an output, keeping int, bool, str and list apart.
fn vkey(v: &Option<Value>) -> String { v.as_ref().map_or("~".into(), |x| J::from_lit(&x.to_lit()).dumps()) }

pub fn sha_hex(b: &[u8]) -> String { Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect() }
/// The sha256 of `b`, as bytes.
pub fn sha_bytes(b: &[u8]) -> [u8; 32] { Sha256::digest(b).into() }

fn ty_of(v: &Value) -> Option<Ty> {
    Some(match v {
        Value::Int(_) => Ty::Int,
        Value::Bool(_) => Ty::Bool,
        Value::Str(_) => Ty::Str,
        Value::List(l) => match l.first() { None | Some(Value::Int(_)) => Ty::LInt, Some(Value::Str(_)) => Ty::LStr, _ => return None },
        Value::Tuple(_) => return None,
    })
}

fn tys(t: &[Ty]) -> SJ { SJ::Array(t.iter().map(|t| json!(t.name())).collect()) }

// --------------------------------------------------------------------------------------- candidates
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Src { Library, Trace, Given, Bank, Mutation, Random, Composed, Ei }

impl Src {
    pub fn name(self) -> &'static str { match self { Src::Library => "library", Src::Trace => "trace", Src::Given => "given", Src::Bank => "bank", Src::Mutation => "mutation", Src::Random => "random", Src::Composed => "composed", Src::Ei => "ei" } }
    /// The builder's sources (`Composed` and `Ei` are the data round's derived parts', the design).
    pub const ALL: [Src; 6] = [Src::Library, Src::Trace, Src::Given, Src::Bank, Src::Mutation, Src::Random];
}

/// What earlier parts of a dataset version already hold (`store`): their classes (behaviour ids),
/// the trace and search-bank files they derived rows from (by sha256), and the library entries
/// (`entry_key`). A build with it skips those files and entries, and writes no rows for a class
/// it already holds; such a class gets a class row only when this build holds it out (so the
/// trainer holds it out from then on, as a later build's hold-out did before).
#[derive(Clone, Debug, Default)]
pub struct Known {
    pub classes: HashSet<String>,
    pub traces: HashSet<String>,
    pub entries: HashSet<String>,
    pub banks: HashSet<String>,
}

/// A library entry's identity across snapshots: sha256 of its token, its tree in prefix form and its
/// signature.
pub fn entry_key(e: &LibEntry) -> String {
    sha_hex(format!("{}\n{}\n{:?}->{:?}", e.token, to_prefix(&e.tree).unwrap_or_default(), e.params, e.ret).as_bytes())
}

#[derive(Clone, Debug)]
pub enum Extra { Scopes(Vec<Scope>), Inputs(Vec<Vec<Value>>) }

#[derive(Clone, Debug)]
pub struct Cand {
    pub src: Src,
    pub tree: Lit,
    pub text: String,
    pub sig: Vec<Ty>,
    pub ret: Ty,
    pub node: Node,
    pub size: usize,
    /// The library entry whose body this is (run in the entry's mode, output by `call_entry`).
    pub entry: Option<u32>,
    pub token: Option<String>,
    /// `fam:<token>` (a starter family), `world:<id>` (an acquired entry or a trace), or none (random).
    pub family: Option<String>,
    /// A mutation's parent token and the path it replaced.
    pub parent: Option<(String, String)>,
    pub extra: Extra,
}

impl Cand {
    fn cost(&self) -> (usize, Src, &str) { (self.size, self.src, &self.text) }
}

pub fn make(lib: &Library, src: Src, tree: Lit, sig: Vec<Ty>, ret: Ty, entry: Option<u32>) -> Option<Cand> {
    let text = to_prefix(&tree).ok()?;
    let node = match entry { Some(t) => lib.entries[t as usize].body.clone(), None => lib.compile(&tree) };
    if matches!(node, Node::Fail(_)) { return None; }
    let size = node.size();
    Some(Cand { src, tree, text, sig, ret, node, size, entry, token: None, family: None, parent: None, extra: Extra::Scopes(vec![]) })
}

fn outputs(lib: &Library, c: &Cand, inputs: &[Vec<Value>]) -> Vec<Option<Value>> {
    inputs.iter().map(|a| match c.entry {
        Some(t) => { let a: Vec<Option<Value>> = a.iter().cloned().map(Some).collect(); call_entry(lib, t, &a) }
        None => eval(lib, &c.node, &mut exec::hole_env(a, None), Mode::Interp),
    }).collect()
}

/// The library's function entries as candidates (machines and entries without a value signature skipped).
pub fn library_cands(lr: &read::LibRead) -> (Vec<Cand>, BTreeMap<String, usize>) {
    let mut out = Vec::new();
    let mut skip: BTreeMap<String, usize> = BTreeMap::new();
    for e in &lr.entries {
        let Some(ret) = e.ret.filter(|_| !e.machine) else { *skip.entry("machine or no value return".into()).or_default() += 1; continue };
        let Some(mut c) = make(&lr.lib, Src::Library, e.tree.clone(), e.params.clone(), ret, Some(e.ix)) else { *skip.entry("outside the prefix grammar".into()).or_default() += 1; continue };
        c.token = Some(e.token.clone());
        c.family = Some(family_of(e));
        c.extra = Extra::Scopes(entry_scopes(&lr.lib, e));
        out.push(c);
    }
    (out, skip)
}

fn family_of(e: &LibEntry) -> String {
    if e.tier == "base" { return format!("fam:{}", e.token); }
    match e.discovery.as_ref().and_then(|d| d["world"].as_str()) {
        Some(w) => format!("world:{w}"),
        None => format!("fam:{}", e.token),
    }
}

/// Per-hole scopes of an entry: the starter scope of each declared input, a parameter's natural
/// values for its hole, the type's default otherwise.
fn entry_scopes(lib: &Library, e: &LibEntry) -> Vec<Scope> {
    let ent = &lib.entries[e.ix as usize];
    e.params.iter().enumerate().map(|(i, t)| {
        if let Some((_, nat)) = ent.natural.iter().find(|(h, _)| *h == i) {
            let vs: Vec<Value> = nat.iter().filter_map(Value::from_lit).collect();
            if !vs.is_empty() { return Scope::Choice(vs); }
        }
        e.scope.get(i).and_then(Scope::from_starter).filter(|s| scope_ty(s) == Some(*t)).unwrap_or_else(|| Scope::default_for(*t))
    }).collect()
}

fn scope_ty(s: &Scope) -> Option<Ty> {
    Some(match s { Scope::Int { .. } => Ty::Int, Scope::Bool => Ty::Bool, Scope::Str { .. } => Ty::Str, Scope::LInt { .. } => Ty::LInt, Scope::LStr { .. } => Ty::LStr, Scope::Choice(v) => ty_of(v.first()?)? })
}

fn rename_vars(e: &Lit, m: &HashMap<String, String>) -> Lit {
    match e {
        Lit::Tuple(v) if v.len() == 2 && v[0].as_str() == Some("var") => match v[1].as_str().and_then(|n| m.get(n)) { Some(h) => gen::var(h), None => e.clone() },
        Lit::Tuple(v) => Lit::Tuple(v.iter().map(|x| rename_vars(x, m)).collect()),
        _ => e.clone(),
    }
}

/// The programs of a trace's `exec` lines, one per program, with their inputs (the world's and the
/// generated rows). The input variable `x` (or a dict input's fields, sorted) become holes.
pub fn trace_cands(lib: &Library, run: &crate::disc::trace2::Run, skip: &mut BTreeMap<String, usize>) -> Vec<Cand> {
    let mut by: BTreeMap<(String, String), Vec<(J, J)>> = BTreeMap::new();
    for e in &run.execs { by.entry((e.world.clone(), e.tree.clone())).or_default().push((e.input.clone(), e.output.clone())); }
    let mut out = Vec::new();
    for ((world, tree), rows) in by {
        let mut bad = |why: &str| *skip.entry(why.into()).or_default() += 1;
        let Ok(t) = Lit::parse(&tree) else { bad("trace tree unreadable"); continue };
        let first = rows[0].0.to_lit();
        let names: Vec<String> = match &first { Some(Lit::Dict(d)) => d.iter().filter_map(|(k, _)| k.as_str().map(str::to_string)).collect(), _ => vec!["x".into()] };
        let fv = free_vars(&t);
        if names.len() > 3 || fv.iter().any(|v| !names.contains(v)) { bad("trace program inputs not mappable to holes"); continue }
        let mut sorted = names.clone();
        sorted.sort();
        let m: HashMap<String, String> = sorted.iter().enumerate().map(|(i, n)| (n.clone(), format!("h{i}"))).collect();
        let hole_args = |x: &J| -> Option<Vec<Value>> {
            match x.to_lit()? {
                Lit::Dict(d) => sorted.iter().map(|n| d.iter().find(|(k, _)| k.as_str() == Some(n)).and_then(|(_, v)| Value::from_lit(v))).collect(),
                l => Some(vec![Value::from_lit(&l)?]),
            }
        };
        let inputs: Vec<Vec<Value>> = rows.iter().filter_map(|(x, _)| hole_args(x)).collect();
        let Some(sig) = inputs.first().and_then(|a| a.iter().map(ty_of).collect::<Option<Vec<Ty>>>()) else { bad("trace input types outside the value types"); continue };
        let Some(ret) = rows.iter().find_map(|(_, y)| y.to_lit().and_then(|l| Value::from_lit(&l)).and_then(|v| ty_of(&v))) else { bad("trace outputs all failed"); continue };
        let Some(mut c) = make(lib, Src::Trace, rename_vars(&t, &m), sig, ret, None) else { bad("trace program does not compile"); continue };
        // the re-execution must give the outputs the trace recorded
        let outs = outputs(lib, &c, &inputs);
        let rec: Vec<String> = rows.iter().map(|(_, y)| y.dumps()).collect();
        if outs.iter().zip(&rec).any(|(o, r)| o.as_ref().map_or("null".into(), |v| J::from_lit(&v.to_lit()).dumps()) != *r) { bad("trace re-execution differs from the record"); continue }
        c.family = Some(format!("world:{world}"));
        c.extra = Extra::Inputs(inputs);
        out.push(c);
    }
    out
}

/// A text file's contents; a name ending in `.gz` is read through the system's `gzip -dc`.
pub fn read_text(p: &str) -> Result<String, String> {
    if p.ends_with(".gz") {
        let o = std::process::Command::new("gzip").arg("-dc").arg(p).output().map_err(|e| format!("{p}: gzip: {e}"))?;
        if !o.status.success() { return Err(format!("{p}: gzip: {}", String::from_utf8_lossy(&o.stderr).trim())); }
        String::from_utf8(o.stdout).map_err(|e| format!("{p}: {e}"))
    } else {
        std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))
    }
}

/// The candidates of a search-bank file (a world's search bank, gzipped JSON lines) and its world.
/// The first line is the header: `world` (its id), `inputs` (the world's observed inputs, each a
/// value or a dict of named values), and the search's counts (`nobs`, `contexts`, `classes`,
/// `kept`, `cap`, `search`, `searches`). Each further line is one behaviour class the search kept:
/// `p` (its cheapest program in prefix form over the input variable `x`, or a dict input's field
/// names), `t` (the output type), `bits` (its cost) and `v` (its values on the header's inputs, in
/// order; null where undefined). The input variables become holes (`x` is h0; a dict's fields, sorted,
/// h0, h1, h2), the input types come from the header's first input. Each line joins the pool as
/// source `bank`, its world as its family and the observed inputs as its extra inputs, in the file's
/// order (by cost); it must re-execute to its values. A line that does not read, compile or
/// re-execute is skipped and counted.
pub fn bank_cands(lib: &Library, p: &str, skip: &mut BTreeMap<String, usize>) -> Result<(Vec<Cand>, String, SJ), String> {
    let text = read_text(p)?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: SJ = serde_json::from_str(lines.next().ok_or_else(|| format!("{p}: empty"))?).map_err(|e| format!("{p}: header: {e}"))?;
    let world = head["world"].as_str().ok_or_else(|| format!("{p}: the header names no world"))?.to_string();
    let raw_inputs: Vec<J> = head["inputs"].as_array().ok_or_else(|| format!("{p}: the header has no inputs"))?.iter().map(|v| J::loads(&v.to_string())).collect::<Result<_, _>>()?;
    // the input variables: x, or a dict input's fields (sorted), as holes
    let names: Vec<String> = match raw_inputs.first().and_then(J::to_lit) {
        Some(Lit::Dict(d)) => { let mut n: Vec<String> = d.iter().filter_map(|(k, _)| k.as_str().map(str::to_string)).collect(); n.sort(); n }
        _ => vec!["x".into()],
    };
    if names.len() > 3 { return Err(format!("{p}: {} input fields", names.len())); }
    let holes: HashMap<String, String> = names.iter().enumerate().map(|(i, n)| (n.clone(), format!("h{i}"))).collect();
    let args = |x: &J| -> Option<Vec<Value>> {
        match x.to_lit()? {
            Lit::Dict(d) => names.iter().map(|n| d.iter().find(|(k, _)| k.as_str() == Some(n)).and_then(|(_, v)| Value::from_lit(v))).collect(),
            l => Some(vec![Value::from_lit(&l)?]),
        }
    };
    let inputs: Vec<Vec<Value>> = raw_inputs.iter().map(args).collect::<Option<_>>().ok_or_else(|| format!("{p}: inputs outside the value types"))?;
    let sig: Vec<Ty> = inputs.first().and_then(|a| a.iter().map(ty_of).collect()).ok_or_else(|| format!("{p}: no input types"))?;
    let mut out = Vec::new();
    for line in lines {
        let mut bad = |why: &str| *skip.entry(why.into()).or_default() += 1;
        let Ok(j) = serde_json::from_str::<SJ>(line) else { bad("bank line unreadable"); continue };
        let (Some(prog), Some(ret)) = (j["p"].as_str(), j["t"].as_str().and_then(Ty::parse)) else { bad("bank line without a program or a type"); continue };
        let Ok(tree) = crate::disc::prefix::parse(prog) else { bad("bank program unreadable"); continue };
        if free_vars(&tree).iter().any(|v| !holes.contains_key(v)) { bad("bank program reads a variable outside the inputs"); continue }
        let vals: Option<Vec<Option<Value>>> = j["v"].as_array().map(|a| a.iter().map(|v| if v.is_null() { None } else { J::loads(&v.to_string()).ok().and_then(|x| x.to_lit()).and_then(|l| Value::from_lit(&l)) }).collect());
        let Some(vals) = vals.filter(|v| v.len() == inputs.len()) else { bad("bank values missing or not one per input"); continue };
        let Some(mut c) = make(lib, Src::Bank, rename_vars(&tree, &holes), sig.clone(), ret, None) else { bad("bank program does not compile"); continue };
        if outputs(lib, &c, &inputs).iter().zip(&vals).any(|(o, r)| vkey(o) != vkey(r)) { bad("bank re-execution differs from its values"); continue }
        c.family = Some(format!("world:{world}"));
        c.extra = Extra::Inputs(inputs.clone());
        out.push(c);
    }
    Ok((out, world, head))
}

// --------------------------------------------------------------------------------------- classes
#[derive(Clone, Debug)]
pub struct Class {
    pub id: String,
    pub rep: Cand,
    pub members: BTreeMap<Src, usize>,
    pub tokens: BTreeSet<String>,
    pub families: BTreeSet<String>,
    /// The families and worlds of the members that are not search-bank candidates.
    pub own_families: BTreeSet<String>,
    pub heldout: bool,
    /// A class an earlier part holds (`Known`).
    pub known: bool,
}

pub struct Pool {
    pub classes: Vec<Class>,
    by_key: HashMap<String, usize>,
    probes: HashMap<Vec<Ty>, Vec<Vec<Value>>>,
    pub rejected: BTreeMap<String, usize>,
    pub candidates: BTreeMap<Src, usize>,
    pub projected: usize,
    pub projected_by: BTreeMap<Src, usize>,
    k_scope: usize,
    known: HashSet<String>,
    /// Classes an earlier part holds, by the source of the candidate that found them.
    pub known_hits: BTreeMap<Src, usize>,
}

impl Pool {
    /// Rebuild the key index after classes were removed (keys are recomputed from the representatives' probe outputs).
    fn reindex(&mut self) {
        let keep: std::collections::HashSet<String> = self.classes.iter().map(|k| k.id.clone()).collect();
        self.by_key.retain(|key, _| keep.contains(&sha_hex(key.as_bytes())[..16]));
        let pos: HashMap<String, usize> = self.classes.iter().enumerate().map(|(i, k)| (k.id.clone(), i)).collect();
        for (key, i) in self.by_key.iter_mut() { *i = pos[&sha_hex(key.as_bytes())[..16]]; }
    }

    /// Drop the classes with ids in `ids`; how many were dropped.
    pub fn drop_ids(&mut self, ids: &std::collections::HashSet<String>) -> usize {
        let n = self.classes.len();
        self.classes.retain(|k| !ids.contains(&k.id));
        self.reindex();
        n - self.classes.len()
    }

    pub fn new(k_scope: usize) -> Pool {
        Pool { classes: vec![], by_key: HashMap::new(), probes: HashMap::new(), rejected: BTreeMap::new(), candidates: BTreeMap::new(), projected: 0, projected_by: BTreeMap::new(), k_scope, known: HashSet::new(), known_hits: BTreeMap::new() }
    }

    /// The classes earlier parts hold: found again, they take no rows.
    pub fn with_known(mut self, k: HashSet<String>) -> Pool {
        self.known = k;
        self
    }

    /// Classes new to this build.
    pub fn new_classes(&self) -> usize {
        self.classes.iter().filter(|k| !k.known).count()
    }

    pub fn probes(&mut self, sig: &[Ty]) -> &Vec<Vec<Value>> { self.probes.entry(sig.to_vec()).or_insert_with(|| gen::probe_inputs(sig)) }

    fn reject(&mut self, src: Src, why: &str) { *self.rejected.entry(format!("{}: {why}", src.name())).or_default() += 1; }

    /// Add a candidate to its behaviour class; false when it is rejected.
    pub fn add(&mut self, lib: &Library, c: Cand) -> bool {
        *self.candidates.entry(c.src).or_default() += 1;
        let probes = self.probes(&c.sig).clone();
        let outs = outputs(lib, &c, &probes);
        let defined: Vec<String> = outs.iter().filter(|o| o.is_some()).map(vkey).collect();
        // a bank keeps every behaviour its search met, constants among them: judged as generated programs
        let natural = matches!(c.src, Src::Library | Src::Trace);
        let key = if defined.len() < MIN_DEFINED.min(probes.len()) {
            if !natural { self.reject(c.src, "defined on fewer than 4 probe inputs"); return false; }
            format!("own:{}:{}", c.src.name(), c.text)
        } else {
            if !natural && defined.iter().all(|d| *d == defined[0]) { self.reject(c.src, "constant on the probe inputs"); return false; }
            format!("{}>{}:{}", c.sig.iter().map(|t| t.name()).collect::<Vec<_>>().join(","), c.ret.name(), outs.iter().map(vkey).collect::<Vec<_>>().join("|"))
        };
        let n_extra = match &c.extra { Extra::Inputs(v) => v.len(), Extra::Scopes(_) => self.k_scope };
        match self.by_key.get(&key) {
            Some(&i) => {
                let k = &mut self.classes[i];
                *k.members.entry(c.src).or_default() += 1;
                if let Some(t) = &c.token { k.tokens.insert(t.clone()); }
                if let Some(f) = &c.family { k.families.insert(f.clone()); if c.src != Src::Bank { k.own_families.insert(f.clone()); } }
                if c.cost() < k.rep.cost() { k.rep = c; }
            }
            None => {
                let id = sha_hex(key.as_bytes())[..16].to_string();
                let known = self.known.contains(&id);
                if known { *self.known_hits.entry(c.src).or_default() += 1; }
                let mut k = Class { id, rep: c.clone(), members: BTreeMap::new(), tokens: BTreeSet::new(), families: BTreeSet::new(), own_families: BTreeSet::new(), heldout: false, known };
                k.members.insert(c.src, 1);
                if let Some(t) = &c.token { k.tokens.insert(t.clone()); }
                if let Some(f) = &c.family { k.families.insert(f.clone()); if c.src != Src::Bank { k.own_families.insert(f.clone()); } }
                self.by_key.insert(key, self.classes.len());
                self.classes.push(k);
                if !known {
                    self.projected += probes.len() + n_extra;
                    *self.projected_by.entry(c.src).or_default() += probes.len() + n_extra;
                }
            }
        }
        true
    }
}

// --------------------------------------------------------------------------------------- split
#[derive(Clone, Debug, Default)]
pub struct Split {
    pub families: BTreeSet<String>,
    pub worlds: BTreeSet<String>,
    pub per_category: BTreeMap<String, (usize, usize)>,
}

fn round_half_even(x: f64) -> usize {
    let f = x.floor();
    let d = x - f;
    (if d > 0.5 || (d == 0.5 && f as i64 % 2 == 1) { f + 1.0 } else { f }) as usize
}

/// The held-out starter families (per category, `frac` of its function entries after a seeded
/// shuffle of the token-sorted list) and worlds (each with probability `wfrac`, by sha256 of the
/// seed and its id).
pub fn split(entries: &[LibEntry], worlds: &BTreeSet<String>, seed: u64, frac: f64, wfrac: f64) -> Split {
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let mut bycat: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for e in entries.iter().filter(|e| e.tier == "base" && !e.machine && e.ret.is_some()) { bycat.entry(e.category.as_str()).or_default().push(&e.token); }
    let mut s = Split::default();
    for (cat, mut toks) in bycat {
        toks.sort();
        toks.shuffle(&mut r);
        let k = round_half_even(frac * toks.len() as f64);
        s.per_category.insert(cat.to_string(), (k, toks.len()));
        s.families.extend(toks[..k].iter().map(|t| format!("fam:{t}")));
    }
    for w in worlds {
        let h = Sha256::digest(format!("{seed}:world:{w}").as_bytes());
        if u64::from_le_bytes(h[..8].try_into().unwrap()) % 1_000_000 < (wfrac * 1_000_000.0) as u64 {
            s.worlds.insert(format!("world:{w}"));
        }
    }
    s
}

pub fn assign(classes: &mut [Class], s: &Split, seed: u64, modulo: u64) {
    assign_with(classes, s, seed, modulo, None)
}

/// As `assign`; with `final_rules` (the class ids of the held-out worlds' final rules), a class
/// with search-bank members is held out only when a family or world of its other members is, or
/// when it is a held-out world's final rule: a bank's world alone no longer holds a class out, so
/// sub-program behaviours that held-out and training worlds' searches share stay in training.
pub fn assign_with(classes: &mut [Class], s: &Split, seed: u64, modulo: u64, final_rules: Option<&HashSet<String>>) {
    for k in classes.iter_mut() {
        if let (Some(fr), true) = (final_rules, k.members.contains_key(&Src::Bank)) {
            k.heldout = fr.contains(&k.id) || k.own_families.iter().any(|f| s.families.contains(f) || s.worlds.contains(f));
            continue;
        }
        k.heldout = if k.families.is_empty() {
            let h = Sha256::digest(format!("{seed}:{}", k.id).as_bytes());
            u64::from_le_bytes(h[..8].try_into().unwrap()) % modulo == 0
        } else {
            k.families.iter().any(|f| s.families.contains(f) || s.worlds.contains(f))
        };
    }
}

// --------------------------------------------------------------------------------------- shards
/// Buckets per task and split: a row goes to a seeded random bucket; at the end each bucket is
/// shuffled and the buckets are cut into shards in turn, so every shard holds rows of many classes in
/// a random order. The first `EVAL_ROWS` rows of each task and split, a uniform sample, are also
/// written as its evaluation file.
const BUCKETS: usize = 32;
const BUCKET_FLUSH: usize = 1 << 18;
pub const EVAL_ROWS: usize = 512;

pub struct Shards {
    dir: String,
    rows: usize,
    rng: ChaCha8Rng,
    /// Per `task/split`: the buckets' unflushed bytes and whether each bucket file exists.
    buckets: BTreeMap<String, Vec<(Vec<u8>, bool)>>,
}

/// A file written with its running hash: `(writer, hash, rows, bytes, file name)`.
type Out = (std::io::BufWriter<std::fs::File>, Sha256, usize, usize, String);

impl Shards {
    pub fn new(dir: &str, rows: usize, seed: u64) -> Shards {
        std::fs::create_dir_all(format!("{dir}/tmp")).expect("shard dir");
        Shards { dir: dir.into(), rows, rng: ChaCha8Rng::seed_from_u64(seed), buckets: BTreeMap::new() }
    }

    fn tmp(&self, kind: &str, b: usize) -> String { format!("{}/tmp/{}.{b:02}", self.dir, kind.replace('/', ".")) }

    fn flush(&mut self, kind: &str, b: usize) {
        let path = self.tmp(kind, b);
        let (buf, made) = &mut self.buckets.get_mut(kind).unwrap()[b];
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).expect("bucket open");
        f.write_all(buf).expect("bucket write");
        buf.clear();
        *made = true;
    }

    /// Add a row of `task` and `split` to a random bucket.
    pub fn put(&mut self, task: &str, split: &str, row: &SJ) {
        let kind = format!("{task}/{split}");
        let b = self.rng.gen_range(0..BUCKETS);
        let bs = self.buckets.entry(kind.clone()).or_insert_with(|| vec![(Vec::new(), false); BUCKETS]);
        serde_json::to_writer(&mut bs[b].0, row).unwrap();
        bs[b].0.push(b'\n');
        if bs[b].0.len() >= BUCKET_FLUSH { self.flush(&kind, b); }
    }

    fn open(&self, sub: &str, file: String) -> Out {
        let w = std::io::BufWriter::new(std::fs::File::create(format!("{}/{sub}{file}", self.dir)).expect("shard create"));
        (w, Sha256::new(), 0, 0, file)
    }

    fn close(o: Out, task: &str, split: &str) -> SJ {
        let (mut w, h, n, bytes, file) = o;
        w.flush().expect("shard flush");
        json!({"file": file, "task": task, "split": split, "rows": n, "bytes": bytes, "sha256": h.finalize().iter().map(|x| format!("{x:02x}")).collect::<String>()})
    }

    fn write(o: &mut Out, line: &[u8]) {
        o.0.write_all(line).expect("shard write");
        o.0.write_all(b"\n").expect("shard write");
        o.1.update(line);
        o.1.update(b"\n");
        o.2 += 1;
        o.3 += line.len() + 1;
    }

    /// Shuffle every bucket and write the shards and evaluation files; (shards, evaluation files).
    pub fn finish(mut self, eval_dir: &str) -> (Vec<SJ>, Vec<SJ>) {
        std::fs::create_dir_all(eval_dir).expect("eval dir");
        let (mut done, mut evals) = (Vec::new(), Vec::new());
        let kinds: Vec<String> = self.buckets.keys().cloned().collect();
        for kind in kinds {
            let (task, split) = kind.split_once('/').map(|(a, b)| (a.to_string(), b.to_string())).unwrap();
            let mut idx = 0usize;
            let mut cur: Option<Out> = None;
            let ev_file = format!("{task}.{split}.jsonl");
            let mut ev = (std::io::BufWriter::new(std::fs::File::create(format!("{eval_dir}/{ev_file}")).expect("eval create")), Sha256::new(), 0, 0, ev_file);
            for b in 0..BUCKETS {
                let (buf, made) = std::mem::take(&mut self.buckets.get_mut(&kind).unwrap()[b]);
                let mut all = if made { std::fs::read(self.tmp(&kind, b)).expect("bucket read") } else { Vec::new() };
                all.extend_from_slice(&buf);
                if made { std::fs::remove_file(self.tmp(&kind, b)).expect("bucket remove"); }
                let mut lines: Vec<&[u8]> = all.split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
                lines.shuffle(&mut self.rng);
                for l in lines {
                    if ev.2 < EVAL_ROWS { Self::write(&mut ev, l); }
                    if cur.as_ref().is_some_and(|o| o.2 >= self.rows) { done.push(Self::close(cur.take().unwrap(), &task, &split)); }
                    let o = cur.get_or_insert_with(|| { idx += 1; self.open("", format!("{task}.{split}.{:04}.jsonl", idx - 1)) });
                    Self::write(o, l);
                }
            }
            if let Some(o) = cur { done.push(Self::close(o, &task, &split)); }
            evals.push(Self::close(ev, &task, &split));
        }
        let _ = std::fs::remove_dir(format!("{}/tmp", self.dir));
        done.sort_by(|a, b| a["file"].as_str().cmp(&b["file"].as_str()));
        (done, evals)
    }
}

// --------------------------------------------------------------------------------------- records
fn steps_json(s: &exec::Steps) -> SJ {
    SJ::Array(s.vals.iter().map(|(p, vs)| {
        if s.in_lam.contains(p) { json!({"p": path_text(p), "vs": vs.iter().map(oval).collect::<Vec<_>>()}) } else { json!({"p": path_text(p), "v": oval(&vs[0])}) }
    }).collect())
}

fn put(sh: &mut Shards, rows: &mut BTreeMap<String, usize>, task: &str, split: &str, j: &SJ) {
    sh.put(task, split, j);
    *rows.entry(format!("{task}/{split}")).or_default() += 1;
}

fn rows_json(rows: &[(&Vec<Value>, &Option<Value>)]) -> SJ { SJ::Array(rows.iter().map(|(a, o)| json!([args_json(a), oval(o)])).collect()) }

pub struct Counts {
    pub executions: BTreeMap<Src, usize>,
    pub classes: BTreeMap<Src, usize>,
    pub rows: BTreeMap<String, usize>,
    pub walker_mismatch: usize,
    /// Classes with more eligible sub-trees than `masks_max`.
    pub masks_capped: usize,
    /// Classes an earlier part holds that this build holds out (a class row only).
    pub known_heldout: usize,
}

/// Execute every class representative and write tasks 1–3 and the class list.
pub fn write_records(lib: &Library, pool: &mut Pool, cfg: &Config, sh: &mut Shards) -> Counts {
    let mut c = Counts { executions: BTreeMap::new(), classes: BTreeMap::new(), rows: BTreeMap::new(), walker_mismatch: 0, masks_capped: 0, known_heldout: 0 };
    for i in 0..pool.classes.len() {
        let k = pool.classes[i].clone();
        let split = if k.heldout { "heldout" } else { "train" };
        if k.known {
            // held by an earlier part: no rows; a class row when this build holds it out
            if k.heldout {
                let members: BTreeMap<&str, usize> = k.members.iter().map(|(s, n)| (s.name(), *n)).collect();
                put(sh, &mut c.rows, "classes", split, &json!({"class": k.id, "split": split, "source": k.rep.src.name(), "program": k.rep.text, "size": k.rep.size, "sig": tys(&k.rep.sig), "ret": k.rep.ret.name(),
                    "members": members, "families": k.families, "executions": 0, "known": true}));
                c.known_heldout += 1;
            }
            continue;
        }
        let rep = &k.rep;
        let mut r = ChaCha8Rng::seed_from_u64(cfg.task_seed ^ u64::from_str_radix(&k.id, 16).unwrap());
        let mut inputs: Vec<Vec<Value>> = pool.probes(&rep.sig).clone();
        let n_probe = inputs.len();
        let extra = match &rep.extra { Extra::Inputs(v) => v.clone(), Extra::Scopes(s) if !s.is_empty() || rep.sig.is_empty() => gen::scope_inputs(s, &mut r, cfg.k_scope),
                                       Extra::Scopes(_) => gen::scope_inputs(&rep.sig.iter().map(|t| Scope::default_for(*t)).collect::<Vec<_>>(), &mut r, cfg.k_scope) };
        for x in extra { if !inputs.iter().any(|y| y.len() == x.len() && y.iter().zip(&x).all(|(a, b)| a.same(b))) { inputs.push(x); } }
        let head = json!({"class": k.id, "source": rep.src.name(), "program": rep.text, "sig": tys(&rep.sig), "ret": rep.ret.name()});
        let mut outs: Vec<Option<Value>> = Vec::with_capacity(inputs.len());
        for (j, a) in inputs.iter().enumerate() {
            let x = exec::run(lib, &rep.node, rep.entry, a);
            if !x.agrees { c.walker_mismatch += 1; }
            let mut row = head.clone();
            row["id"] = json!(format!("t2:{}:{j}", k.id));
            row["origin"] = json!(if j < n_probe { "probe" } else { "scope" });
            row["input"] = args_json(a);
            row["steps"] = steps_json(&x.steps);
            row["output"] = oval(&x.output);
            put(sh, &mut c.rows, "task2", split, &row);
            outs.push(x.output);
        }
        *c.executions.entry(rep.src).or_default() += inputs.len();
        *c.classes.entry(rep.src).or_default() += 1;
        // task 1: `t1_sets` example sets; the first from these executions, each other from the probe
        // inputs and fresh scope draws of its own seed; each set shuffled into its own shown/hidden
        // split; a set equal to an earlier one is skipped
        let fresh: Vec<Scope> = match &rep.extra { Extra::Scopes(s) if !s.is_empty() => s.clone(), _ => rep.sig.iter().map(|t| Scope::default_for(*t)).collect() };
        let mut sets_seen: HashSet<String> = HashSet::new();
        let mut shown_sets: Vec<SJ> = Vec::new();
        for si in 0..cfg.t1_sets {
            let mut rs = ChaCha8Rng::seed_from_u64(cfg.task_seed ^ u64::from_str_radix(&k.id, 16).unwrap() ^ (si as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (ins, os) = if si == 0 { (inputs.clone(), outs.clone()) } else {
                let mut ins: Vec<Vec<Value>> = inputs[..n_probe].to_vec();
                let mut os: Vec<Option<Value>> = outs[..n_probe].to_vec();
                let new: Vec<Vec<Value>> = gen::scope_inputs(&fresh, &mut rs, SHOWN_MAX + HIDDEN_MAX).into_iter().filter(|x| !ins.iter().any(|y| y.len() == x.len() && y.iter().zip(x).all(|(a, b)| a.same(b)))).collect();
                os.extend(outputs(lib, rep, &new));
                ins.extend(new);
                (ins, os)
            };
            let mut def: Vec<(&Vec<Value>, &Option<Value>)> = ins.iter().zip(&os).filter(|(_, o)| o.is_some()).collect();
            if def.len() < 2 { continue; }
            def.shuffle(if si == 0 { &mut r } else { &mut rs });
            let ns = def.len().div_ceil(2).min(SHOWN_MAX);
            let (shown, hidden) = (rows_json(&def[..ns]), rows_json(&def[ns..def.len().min(ns + HIDDEN_MAX)]));
            if !sets_seen.insert(format!("{shown}{hidden}")) { continue; }
            shown_sets.push(shown.clone());
            let mut row = head.clone();
            row["id"] = json!(format!("t1:{}:{si}", k.id));
            row["shown"] = shown;
            row["hidden"] = hidden;
            put(sh, &mut c.rows, "task1", split, &row);
        }
        // task 3: every eligible sub-tree below the root masked in turn (path order, at most
        // `masks_max`), with the behaviour on the probe inputs
        let ps: Vec<gen::Pos> = gen::positions(&rep.tree, rep.ret, &gen::holes(&rep.sig), lib).into_iter().filter(|p| !p.path.is_empty()).collect();
        if ps.len() > cfg.masks_max { c.masks_capped += 1; }
        let beh: Vec<(&Vec<Value>, &Option<Value>)> = inputs[..n_probe].iter().zip(&outs[..n_probe]).collect();
        for (m, p) in ps.iter().take(cfg.masks_max).enumerate() {
            let Some(target) = gen::get_at(&rep.tree, &p.path).and_then(|t| to_prefix(t).ok()) else { continue };
            let Ok(masked) = to_prefix(&gen::replace_at(&rep.tree, &p.path, gen::var(MASK))) else { continue };
            let mut row = head.clone();
            row["id"] = json!(format!("t3:{}:{m}", k.id));
            row["masked"] = json!(masked);
            row["path"] = json!(path_text(&p.path));
            row["target"] = json!(target);
            row["target_ty"] = json!(p.ty.name());
            row["behaviour"] = rows_json(&beh);
            put(sh, &mut c.rows, "task3", split, &row);
        }
        // task 3 with the whole program masked (path "", the program view from the examples view):
        // one row per task-1 set's shown pairs, the first `root_rows(n)` sets for n sub-tree rows
        let n_sub = ps.len().min(cfg.masks_max);
        if let (Ok(masked), Ok(target)) = (to_prefix(&gen::var(MASK)), to_prefix(&rep.tree)) {
            for (m, shown) in shown_sets.iter().take(cfg.root_rows(n_sub)).enumerate() {
                let mut row = head.clone();
                row["id"] = json!(format!("t3r:{}:{m}", k.id));
                row["masked"] = json!(masked);
                row["path"] = json!("");
                row["target"] = json!(target);
                row["target_ty"] = json!(rep.ret.name());
                row["behaviour"] = shown.clone();
                put(sh, &mut c.rows, "task3", split, &row);
                *c.rows.entry(format!("task3_root/{split}")).or_default() += 1;
            }
        }
        let members: BTreeMap<&str, usize> = k.members.iter().map(|(s, n)| (s.name(), *n)).collect();
        let row = json!({"class": k.id, "split": split, "source": rep.src.name(), "program": rep.text, "size": rep.size, "sig": tys(&rep.sig), "ret": rep.ret.name(),
                         "token": rep.token, "parent": rep.parent.as_ref().map(|(t, p)| json!({"token": t, "path": p})), "members": members,
                         "tokens": k.tokens, "families": k.families, "executions": inputs.len()});
        put(sh, &mut c.rows, "classes", split, &row);
    }
    c
}

/// Task 1 from the traces' worlds: each world's observations (its last state's), shown and hidden.
pub fn world_records(runs: &[crate::disc::trace2::Run], s: &Split, cfg: &Config, sh: &mut Shards, rows: &mut BTreeMap<String, usize>) -> usize {
    let mut n = 0;
    for run in runs {
        let mut last: BTreeMap<&str, &crate::disc::trace2::State> = BTreeMap::new();
        for st in &run.states { last.insert(&st.world, st); }
        for (w, st) in last {
            if st.obs.len() < 2 { continue; }
            let split = if s.worlds.contains(&format!("world:{w}")) { "heldout" } else { "train" };
            let mut obs: Vec<SJ> = st.obs.iter().map(|(x, y)| json!([serde_json::from_str::<SJ>(&x.dumps()).unwrap(), serde_json::from_str::<SJ>(&y.dumps()).unwrap()])).collect();
            let mut r = ChaCha8Rng::seed_from_u64(cfg.task_seed ^ u64::from_str_radix(&sha_hex(w.as_bytes())[..16], 16).unwrap());
            obs.shuffle(&mut r);
            let ns = obs.len().div_ceil(2).min(SHOWN_MAX);
            let row = json!({"id": format!("t1w:{w}"), "source": "world", "world": w, "input_form": "world", "shown": obs[..ns], "hidden": obs[ns..obs.len().min(ns + HIDDEN_MAX)]});
            sh.put("task1", split, &row);
            *rows.entry(format!("task1/{split}")).or_default() += 1;
            n += 1;
        }
    }
    n
}

// --------------------------------------------------------------------------------------- given programs
/// The generator's training families and composed pairs as given programs, into the pool; each is
/// named `given/<families>.<parameters>` as a world, for the world split.
fn given_cands(lib: &Library, pool: &mut Pool, manifest: &str, cfg: &Config, worlds: &mut BTreeSet<String>) -> Result<SJ, String> {
    let ws = given::read_manifest(manifest)?;
    let pairs = given::pairs(&ws);
    let set = given::settings(&pairs, cfg.given_n, cfg.gen_seed ^ 0x61);
    let (mut added, mut refused) = (0usize, BTreeMap::<String, usize>::new());
    for steps in &set {
        let word = steps[0].0.word();
        let ty = if word { Ty::Str } else { Ty::Int };
        let Ok(tree) = crate::disc::prefix::parse(&given::program(steps)) else { *refused.entry("does not parse".into()).or_default() += 1; continue };
        let Some(mut c) = make(lib, Src::Given, tree, vec![ty], ty, None) else { *refused.entry("does not compile".into()).or_default() += 1; continue };
        let n = given::name(steps);
        c.family = Some(format!("world:{n}"));
        let (lo, hi) = steps[0].0.domain(&steps[0].1);
        c.extra = Extra::Scopes(vec![if word { Scope::Choice(given::domain_inputs(steps)) } else { Scope::Int { lo, hi } }]);
        worlds.insert(n);
        if pool.add(lib, c) { added += 1; }
    }
    Ok(json!({"manifest": base_name(manifest), "manifest_sha256": file_sha(manifest), "families": given::FAMS.len(), "families_skipped": [],
              "pairs": pairs.iter().map(|(a, b)| format!("{}+{}", a.name(), b.name())).collect::<Vec<_>>(), "settings": set.len(), "added": added, "refused": refused}))
}

/// Drop every class with a given member whose outputs equal a held-out world's rule (source, surface
/// or near miss) on every probe input where the class is defined; the count, and how many of them had
/// other members too.
fn drop_heldout_collisions(lib: &Library, pool: &mut Pool, manifest: &str) -> Result<SJ, String> {
    let ws = given::read_manifest(manifest)?;
    let mut held: Vec<(Ty, Vec<Option<Value>>, String)> = Vec::new();
    for w in &ws {
        let ty = if w.steps[0].0.word() { Ty::Str } else { Ty::Int };
        let probes = pool.probes(&[ty]).clone();
        held.push((ty, probes.iter().map(|a| given::oracle(&w.steps, w.kind == "nm", &a[0])).collect(), w.id.clone()));
    }
    let mut drop: Vec<usize> = Vec::new();
    let mut with_others = 0;
    for (i, k) in pool.classes.iter().enumerate() {
        if !k.members.contains_key(&Src::Given) || k.rep.sig.len() != 1 { continue; }
        let probes = pool.probes.get(&k.rep.sig).cloned().unwrap_or_default();
        let outs = outputs(lib, &k.rep, &probes);
        let hit = held.iter().any(|(ty, ho, _)| *ty == k.rep.sig[0] && outs.iter().zip(ho).all(|(o, h)| match (o, h) { (None, _) => true, (Some(a), Some(b)) => a.same(b), _ => false }));
        if hit {
            drop.push(i);
            if k.members.len() > 1 { with_others += 1; }
        }
    }
    let n = drop.len();
    for i in drop.into_iter().rev() { pool.classes.remove(i); }
    pool.reindex();
    Ok(json!({"heldout_worlds": ws.len(), "dropped": n, "dropped_with_other_members": with_others}))
}

/// The behaviour class ids of the final rules of the generator worlds among `worlds` (ids, with or
/// without `world:`; others are skipped): each world's rule on the probe inputs of its input type,
/// keyed as `Pool::add` keys a class.
pub fn world_rule_class_ids<'a>(worlds: impl IntoIterator<Item = &'a String>) -> HashSet<String> {
    let mut out = HashSet::new();
    for w in worlds {
        let id = w.strip_prefix("world:").unwrap_or(w);
        let Some((steps, kind, _)) = given::parse_id(id) else { continue };
        let ty = if steps[0].0.word() { Ty::Str } else { Ty::Int };
        let outs: Vec<Option<Value>> = gen::probe_inputs(&[ty]).iter().map(|a| given::oracle(&steps, kind == "nm", &a[0])).collect();
        let Some(ret) = outs.iter().flatten().find_map(ty_of) else { continue };
        if outs.iter().filter(|o| o.is_some()).count() < MIN_DEFINED { continue; }
        let key = format!("{}>{}:{}", ty.name(), ret.name(), outs.iter().map(vkey).collect::<Vec<_>>().join("|"));
        out.insert(sha_hex(key.as_bytes())[..16].to_string());
    }
    out
}

/// The behaviour class ids of the generator's held-out worlds (`manifest`): each world's rule on
/// the probe inputs of its input type, keyed as `Pool::add` keys a class (worlds defined on fewer
/// than 4 probe inputs have no class id).
pub fn heldout_class_ids(manifest: &str) -> Result<HashSet<String>, String> {
    let mut out = HashSet::new();
    for w in given::read_manifest(manifest)? {
        let ty = if w.steps[0].0.word() { Ty::Str } else { Ty::Int };
        let outs: Vec<Option<Value>> = gen::probe_inputs(&[ty]).iter().map(|a| given::oracle(&w.steps, w.kind == "nm", &a[0])).collect();
        let Some(ret) = outs.iter().flatten().find_map(ty_of) else { continue };
        if outs.iter().filter(|o| o.is_some()).count() < MIN_DEFINED { continue; }
        let key = format!("{}>{}:{}", ty.name(), ret.name(), outs.iter().map(vkey).collect::<Vec<_>>().join("|"));
        out.insert(sha_hex(key.as_bytes())[..16].to_string());
    }
    Ok(out)
}

/// A training build never takes in a held-out generator world: the build is refused when a world
/// of its library entries or traces is one (`given::heldout_world`: a seed of at least 1,000,000, or
/// an id of the held-out manifest), or when the training manifest of the given programs lists a
/// held-out id or seed or marks a row held out.
fn refuse_heldout_worlds(cfg: &Config, worlds: &BTreeSet<String>) -> Result<(), String> {
    let held: std::collections::HashSet<String> = match &cfg.given_heldout {
        Some(h) => given::manifest_ids(h)?.0.into_iter().collect(),
        None => Default::default(),
    };
    if let Some(w) = worlds.iter().find(|w| given::heldout_world(w, &held)) {
        return Err(format!("held-out world {w} in the training data"));
    }
    if let Some(t) = &cfg.given_train {
        let (ids, any_held) = given::manifest_ids(t)?;
        if any_held {
            return Err(format!("{t}: the training manifest marks a row held out"));
        }
        if let Some(w) = ids.iter().find(|w| given::heldout_world(w, &held)) {
            return Err(format!("{t}: held-out world {w} in the training manifest"));
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------------------- the build
fn file_sha(p: &str) -> String { sha_hex(&std::fs::read(p).unwrap_or_default()) }
fn base_name(p: &str) -> String { std::path::Path::new(p).file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default() }

pub fn git(args: &[&str]) -> String {
    std::process::Command::new("git").args(args).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

pub fn build(cfg: &Config) -> Result<SJ, String> {
    let t0 = std::time::Instant::now();
    let lr = read::read_library(&cfg.starter, cfg.snapshot.as_deref())?;
    let lib = &lr.lib;
    let known = cfg.known.clone().unwrap_or_default();
    let mut pool = Pool::new(cfg.k_scope).with_known(known.classes.clone());
    let (lc, lskip) = library_cands(&lr);
    let parents: Vec<Cand> = lc.iter().filter(|c| lib.entries[c.entry.unwrap() as usize].seq_hole.is_none()).cloned().collect();
    // an incremental build: the entries, traces and banks earlier parts derived rows from are skipped
    let keys: HashMap<String, String> = lr.entries.iter().map(|e| (e.token.clone(), entry_key(e))).collect();
    let mut derived_entries: Vec<String> = Vec::new();
    let mut skipped_known: BTreeMap<&str, usize> = BTreeMap::new();
    for c in lc {
        let k = &keys[c.token.as_ref().unwrap()];
        if known.entries.contains(k) { *skipped_known.entry("library entries").or_default() += 1; continue; }
        derived_entries.push(k.clone());
        pool.add(lib, c);
    }
    let mut derived_traces: Vec<String> = Vec::new();
    let mut tskip = BTreeMap::new();
    let mut runs = Vec::new();
    let mut worlds: BTreeSet<String> = lr.entries.iter().filter_map(|e| e.discovery.as_ref().and_then(|d| d["world"].as_str()).map(str::to_string)).collect();
    let mut refused: Vec<SJ> = Vec::new();
    for p in &cfg.traces {
        let sha = file_sha(p);
        if known.traces.contains(&sha) { *skipped_known.entry("trace files").or_default() += 1; continue; }
        // a trace that does not read (for example one still being written) is left out and named
        let run = match read::read_trace(p) {
            Ok(r) => r,
            Err(e) => {
                refused.push(json!({"file": base_name(p), "why": e}));
                continue;
            }
        };
        for c in trace_cands(lib, &run, &mut tskip) { pool.add(lib, c); }
        worlds.extend(run.worlds.iter().filter_map(|w| w.get("world").and_then(J::as_str).map(str::to_string)));
        runs.push(run);
        derived_traces.push(sha);
    }
    let mut derived_banks: Vec<SJ> = Vec::new();
    let mut bskip: BTreeMap<String, usize> = BTreeMap::new();
    for p in &cfg.banks {
        let sha = file_sha(p);
        if known.banks.contains(&sha) { *skipped_known.entry("bank files").or_default() += 1; continue; }
        match bank_cands(lib, p, &mut bskip) {
            Ok((cs, w, head)) => {
                // in the file's order (by cost), until the file has given `bank_per_file` new classes
                let (n, before) = (cs.len(), pool.new_classes());
                let mut taken = 0;
                for c in cs {
                    if pool.new_classes() - before >= cfg.bank_per_file { break; }
                    pool.add(lib, c);
                    taken += 1;
                }
                worlds.insert(w.clone());
                derived_banks.push(json!({"file": base_name(p), "sha256": sha, "world": w, "kept_by_search": head["kept"], "candidates": n, "read": taken, "new_classes": pool.new_classes() - before}));
            }
            Err(e) => refused.push(json!({"file": base_name(p), "why": e})),
        }
    }
    let given = match &cfg.given_train {
        Some(t) => Some(given_cands(lib, &mut pool, t, cfg, &mut worlds)?),
        None => None,
    };
    refuse_heldout_worlds(cfg, &worlds)?;
    let n_natural = pool.projected;
    // random and mutated programs, whichever has fewer projected executions, until the total reaches the target
    let mut r = ChaCha8Rng::seed_from_u64(cfg.gen_seed);
    let mut draws = 0usize;
    let max_draws = 200 * cfg.exec_target.max(40 * cfg.class_target).max(1000);
    let more = |p: &Pool| if cfg.class_target > 0 { p.new_classes() < cfg.class_target } else { p.projected < cfg.exec_target };
    while more(&pool) && draws < max_draws {
        draws += 1;
        let pb = |s: Src| pool.projected_by.get(&s).copied().unwrap_or(0);
        let c = if pb(Src::Random) <= pb(Src::Mutation) {
            gen::random_program(&mut r).and_then(|(sig, ret, t)| make(lib, Src::Random, t, sig, ret, None))
        } else {
            let p = &parents[r.gen_range(0..parents.len())];
            gen::mutate(&mut r, &p.tree, p.ret, &p.sig, lib).and_then(|(t, path)| {
                let mut c = make(lib, Src::Mutation, t, p.sig.clone(), p.ret, None)?;
                c.parent = Some((p.token.clone().unwrap_or_default(), path_text(&path)));
                c.family = p.family.clone();
                c.extra = p.extra.clone();
                Some(c)
            })
        };
        match c { Some(c) => { pool.add(lib, c); } None => *pool.rejected.entry("draw: no well-typed program".into()).or_default() += 1 }
    }
    let given = match (given, &cfg.given_heldout) {
        (Some(mut g), Some(h)) => {
            g["heldout_collisions"] = drop_heldout_collisions(lib, &mut pool, h)?;
            Some(g)
        }
        (g, _) => g,
    };
    // a class of any source that is exactly a held-out generator world's behaviour is dropped
    let heldout_behaviour = match &cfg.given_heldout {
        Some(h) => {
            let ids = heldout_class_ids(h)?;
            let before = pool.classes.len();
            pool.classes.retain(|k| !ids.contains(&k.id));
            pool.reindex();
            json!({"heldout_behaviour_classes": ids.len(), "dropped": before - pool.classes.len()})
        }
        None => SJ::Null,
    };
    let s = split(&lr.entries, &worlds, cfg.split_seed, cfg.family_heldout, cfg.world_heldout);
    let final_rules = world_rule_class_ids(s.worlds.iter());
    assign_with(&mut pool.classes, &s, cfg.split_seed, cfg.random_heldout_mod, Some(&final_rules));
    let bank_split = {
        let b: Vec<&Class> = pool.classes.iter().filter(|k| k.members.contains_key(&Src::Bank)).collect();
        // the worlds each class's bank members came from, by side (classes new to the version)
        let median = |held: bool| -> SJ {
            let mut v: Vec<usize> = b.iter().filter(|k| !k.known && k.heldout == held).map(|k| k.families.iter().filter(|f| f.starts_with("world:")).count()).collect();
            v.sort_unstable();
            json!({"classes": v.len(), "median_member_worlds": v.get(v.len() / 2), "mean_member_worlds": v.iter().sum::<usize>() as f64 / v.len().max(1) as f64})
        };
        json!({"classes_with_bank_members": b.len(), "heldout": b.iter().filter(|k| k.heldout).count(), "heldout_final_rules": b.iter().filter(|k| final_rules.contains(&k.id)).count(), "heldout_world_final_rules": final_rules.len(),
               "new_train": median(false), "new_heldout": median(true)})
    };
    let mut sh = Shards::new(&format!("{}/shards", cfg.out), cfg.shard_rows, cfg.task_seed ^ 0x5a5a);
    let mut counts = write_records(lib, &mut pool, cfg, &mut sh);
    let n_world = world_records(&runs, &s, cfg, &mut sh, &mut counts.rows);
    let (shards, evals) = sh.finish(&format!("{}/eval", cfg.out));
    let bytes: usize = shards.iter().map(|d| d["bytes"].as_u64().unwrap_or(0) as usize).sum();
    let name = |m: &BTreeMap<Src, usize>| -> SJ { Src::ALL.iter().map(|s| (s.name().to_string(), json!(m.get(s).copied().unwrap_or(0)))).collect::<serde_json::Map<_, _>>().into() };
    let members: BTreeMap<Src, usize> = pool.classes.iter().flat_map(|k| k.members.iter()).fold(BTreeMap::new(), |mut m, (s, n)| { *m.entry(*s).or_default() += n; m });
    let held = pool.classes.iter().filter(|k| k.heldout).count();
    let manifest = json!({
        "format": FORMAT, "version": VERSION,
        "code_commit": git(&["rev-parse", "HEAD"]), "code_dirty": !git(&["status", "--porcelain", "--untracked-files=no"]).is_empty(),
        "inputs": {
            "starter": {"file": base_name(&cfg.starter), "sha256": file_sha(&cfg.starter)},
            "snapshot": cfg.snapshot.as_ref().map(|p| json!({"file": base_name(p), "sha256": file_sha(p)})),
            "traces": cfg.traces.iter().map(|p| json!({"file": base_name(p), "sha256": file_sha(p)})).collect::<Vec<_>>(),
            "banks": cfg.banks.iter().map(|p| json!({"file": base_name(p), "sha256": file_sha(p)})).collect::<Vec<_>>(),
            "traces_refused": refused,
            "given": given,
            "heldout_behaviour": heldout_behaviour,
            "library_hash_entries": lr.entries.len(), "library_base": lib.n_base,
        },
        "seeds": {"gen": cfg.gen_seed, "split": cfg.split_seed, "task": cfg.task_seed, "probe_inputs": crate::disc::trace2::GEN_SEED},
        "config": {"exec_target": cfg.exec_target, "class_target": cfg.class_target, "k_scope": cfg.k_scope, "min_defined": MIN_DEFINED, "shown_max": SHOWN_MAX, "hidden_max": HIDDEN_MAX, "t1_sets": cfg.t1_sets, "masks_max": cfg.masks_max, "root_share": cfg.root_share, "masks_capped": counts.masks_capped, "mask_token": MASK, "shard_rows": cfg.shard_rows},
        "sources": {
            "candidates": name(&pool.candidates), "members": name(&members),
            "classes_by_representative": name(&counts.classes), "executions": name(&counts.executions),
            "projected_natural": n_natural, "random_and_mutation_draws": draws,
            "skipped": {"library": lskip, "trace": tskip}, "rejected": pool.rejected,
        },
        "classes": {"total": pool.classes.len(), "train": pool.classes.len() - held, "heldout": held},
        "incremental": {
            "rule": "with what earlier parts hold: their trace and bank files (sha256) and library entries (entry_key) are skipped, and a class they hold takes no rows (a class row only when this build holds it out)",
            "known": {"classes": known.classes.len(), "traces": known.traces.len(), "entries": known.entries.len(), "banks": known.banks.len()},
            "skipped": skipped_known, "known_classes_found": name(&pool.known_hits), "known_classes_held_out_here": counts.known_heldout,
            "new_classes": pool.new_classes(), "skipped_banks": bskip,
        },
        "derived": {"traces": derived_traces, "entries": derived_entries, "banks": derived_banks},
        "executions": counts.executions.values().sum::<usize>(),
        "walker_root_mismatches": counts.walker_mismatch,
        "world_task1_records": n_world,
        "rows": counts.rows,
        "split": {
            "rule": "a class is held out when any member's family or world is held out (a world by sha256(split seed, world id)); a class of random programs only by sha256(split seed, class id) mod the modulus; a class with search-bank members only when a family or world of its other members is, or when it is a held-out world's final rule (a bank's world alone holds nothing out)",
            "bank_classes": bank_split,
            "family_fraction": cfg.family_heldout, "world_fraction": cfg.world_heldout, "random_modulus": cfg.random_heldout_mod,
            "heldout_families": s.families, "heldout_worlds": s.worlds,
            "per_category": s.per_category.iter().map(|(c, (k, n))| (c.clone(), json!({"heldout": k, "of": n}))).collect::<serde_json::Map<_, _>>(),
        },
        "shards": shards, "bytes": bytes,
        "eval": {"rule": "the first rows of each task and split in the shuffled order (a uniform sample), also in the shards", "rows_max": EVAL_ROWS, "files": evals},
        "build_seconds": t0.elapsed().as_secs_f64(),
        "formats": {
            "task1": "shown and hidden [input, output] pairs; input is the list of hole values (input_form world: the world's own input); up to t1_sets rows per class, id t1:<class>:<set>",
            "task2": "one execution: input, steps (p: path of tuple indices from the root, dot-joined, \"\" the root; v the value, or vs one value per lambda call; null where it failed; absent where never reached), output",
            "task3": "masked: the program with one sub-tree replaced by the variable _mask; path, target (its prefix text) and target_ty; behaviour: [input, output] on the probe inputs; one row per eligible sub-tree, at most masks_max (id t3:<class>:<m>); and the whole program masked (masked _mask, path \"\", target the program, behaviour the shown pairs of a task-1 set), about root_share of a class's task-3 rows, at least one, one per task-1 set at most (id t3r:<class>:<set>; counted again under task3_root)",
            "classes": "one row per behaviour class: representative, members per source, library tokens, families, split",
        },
    });
    std::fs::write(format!("{}/manifest.json", cfg.out), serde_json::to_string_pretty(&manifest).unwrap()).map_err(|e| e.to_string())?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_build_is_split_and_hashed() {
        let out = std::env::temp_dir().join(format!("wm_build_test_{}", std::process::id()));
        let out = out.to_str().unwrap().to_string();
        let mut cfg = Config::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), &out);
        cfg.snapshot = Some(format!("{}/tests/fixtures/disc/m2_library_FROZEN.json", env!("CARGO_MANIFEST_DIR")));
        cfg.exec_target = 25_000;
        cfg.shard_rows = 4_000;
        // a trace that does not read is left out and named, not the build refused
        let bad = format!("{out}_bad_trace.jsonl");
        std::fs::write(&bad, "{\"t\": \"header\", \"format\": \"noetic-disc-trace\", \"version\": 3}\n{\"t\": \"sta").unwrap();
        cfg.traces = vec![bad.clone()];
        let m = build(&cfg).unwrap();
        assert_eq!(m["inputs"]["traces_refused"].as_array().unwrap().len(), 1);
        assert_eq!(m["walker_root_mismatches"], 0);
        let ex = &m["sources"]["executions"];
        assert!(ex["library"].as_u64().unwrap() > 10_000 && ex["random"].as_u64().unwrap() > 0 && ex["mutation"].as_u64().unwrap() > 0, "{ex}");
        assert!(m["classes"]["heldout"].as_u64().unwrap() > 0);
        // whole-program task-3 rows, about a quarter of task 3, every one at the root
        let rows = &m["rows"];
        let (root, all) = (rows["task3_root/train"].as_u64().unwrap() as f64, rows["task3/train"].as_u64().unwrap() as f64);
        assert!(root / all > 0.15 && root / all < 0.4, "{root} of {all}");
        assert_eq!(cfg.root_rows(0), 1);
        assert_eq!(cfg.root_rows(12), 4);
        // every shard's hash is the file's
        for s in m["shards"].as_array().unwrap() {
            let b = std::fs::read(format!("{out}/shards/{}", s["file"].as_str().unwrap())).unwrap();
            assert_eq!(sha_hex(&b), s["sha256"].as_str().unwrap());
            assert_eq!(b.iter().filter(|&&c| c == b'\n').count() as u64, s["rows"].as_u64().unwrap());
        }
        // no held-out family's class in the training shards
        let held: BTreeSet<String> = m["split"]["heldout_families"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        for s in m["shards"].as_array().unwrap().iter().filter(|s| s["task"] == "classes" && s["split"] == "train") {
            for l in std::fs::read_to_string(format!("{out}/shards/{}", s["file"].as_str().unwrap())).unwrap().lines() {
                let j: SJ = serde_json::from_str(l).unwrap();
                assert!(j["families"].as_array().unwrap().iter().all(|f| !held.contains(f.as_str().unwrap())));
            }
        }
        // the evaluation files are hashed, and rows of task 2 are spread over the shards in a mixed class order
        for e in m["eval"]["files"].as_array().unwrap() {
            let b = std::fs::read(format!("{out}/eval/{}", e["file"].as_str().unwrap())).unwrap();
            assert_eq!(sha_hex(&b), e["sha256"].as_str().unwrap());
            assert!(e["rows"].as_u64().unwrap() as usize <= EVAL_ROWS);
        }
        let first = m["shards"].as_array().unwrap().iter().find(|s| s["task"] == "task2" && s["split"] == "train").unwrap();
        let cls: Vec<String> = std::fs::read_to_string(format!("{out}/shards/{}", first["file"].as_str().unwrap())).unwrap().lines().take(200)
            .map(|l| serde_json::from_str::<SJ>(l).unwrap()["class"].as_str().unwrap().to_string()).collect();
        let runs = cls.windows(2).filter(|w| w[0] == w[1]).count();
        assert!(runs < 40, "{runs} of 199 neighbours share a class");
        // the same config gives the same shards
        let out2 = format!("{out}_b");
        let m2 = build(&Config { out: out2.clone(), ..cfg }).unwrap();
        let hs = |m: &SJ| m["shards"].as_array().unwrap().iter().map(|s| s["sha256"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(hs(&m), hs(&m2));
        let _ = std::fs::remove_dir_all(&out);
        let _ = std::fs::remove_dir_all(&out2);
        let _ = std::fs::remove_file(&bad);
    }

    /// Given programs: every family and the manifest's pairs join the pool as their own source, and a
    /// class with a held-out world's behaviour is dropped.
    #[test]
    fn given_programs_and_heldout_collisions() {
        let d = std::env::temp_dir().join(format!("wm_given_test_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let head = "id\tfamily\tkind\tgroup\tparams\tseed\n";
        std::fs::write(d.join("train.tsv"), format!("{head}gen/affine+mod.src.3,-2_7.s1\taffine+mod\tsrc\tcomposition\t3,-2_7\t1\n")).unwrap();
        std::fs::write(d.join("heldout.tsv"), format!("{head}gen/affine.src.3,-2.s1000000\taffine\tsrc\tsource\t3,-2\t1000000\ngen/rev.nm.~.s1000001\trev\tnm\tnear miss\t~\t1000001\n")).unwrap();
        let out = d.join("b").to_str().unwrap().to_string();
        let mut cfg = Config::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), &out);
        cfg.exec_target = 3_000;
        cfg.given_train = Some(d.join("train.tsv").to_str().unwrap().into());
        cfg.given_heldout = Some(d.join("heldout.tsv").to_str().unwrap().into());
        cfg.given_n = 400;
        let m = build(&cfg).unwrap();
        let g = &m["inputs"]["given"];
        assert_eq!(g["pairs"], json!(["affine+mod"]));
        assert!(g["added"].as_u64().unwrap() > 300, "{g}");
        // affine 3,-2 is in the grid, so its class is dropped; the near miss of rev is no given rule
        assert!(g["heldout_collisions"]["dropped"].as_u64().unwrap() >= 1, "{g}");
        // no class of any source is exactly a held-out world's behaviour
        let hb = &m["inputs"]["heldout_behaviour"];
        assert!(hb["heldout_behaviour_classes"].as_u64().unwrap() >= 1 && hb["dropped"].as_u64().is_some(), "{hb}");
        let ids = heldout_class_ids(cfg.given_heldout.as_deref().unwrap()).unwrap();
        for f in std::fs::read_dir(format!("{out}/shards")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_str().unwrap().contains("classes.")) {
            for l in std::fs::read_to_string(f).unwrap().lines() {
                assert!(!ids.contains(serde_json::from_str::<SJ>(l).unwrap()["class"].as_str().unwrap()));
            }
        }
        let given: Vec<SJ> = std::fs::read_dir(format!("{out}/shards")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_str().unwrap().contains("classes."))
            .flat_map(|p| std::fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str::<SJ>(l).unwrap()).collect::<Vec<_>>())
            .filter(|j| j["members"]["given"].as_u64().is_some()).collect();
        assert!(!given.is_empty());
        assert!(given.iter().all(|j| j["program"] != "(add (mul 3 h0) -2)"));
        assert!(given.iter().all(|j| j["families"].as_array().unwrap().iter().any(|f| f.as_str().unwrap().starts_with("world:given/"))));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The training builder refuses held-out generator worlds: a seed of at least 1,000,000 or an id
    /// of the held-out manifest, in the given programs' training manifest or among the worlds of the
    /// library and the traces.
    #[test]
    fn training_build_refuses_heldout_worlds() {
        let d = std::env::temp_dir().join(format!("wm_refuse_test_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let head = "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\n";
        std::fs::write(d.join("heldout.tsv"), format!("{head}gen/mod.src.7.s12\tmod\tsrc\tsource\t7\t12\theldout\n")).unwrap();
        let starter = format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR"));
        let cfg_with = |train: &str| {
            std::fs::write(d.join("train.tsv"), format!("{head}{train}")).unwrap();
            let mut c = Config::new(&starter, d.join("b").to_str().unwrap());
            c.exec_target = 500;
            c.given_n = 4;
            c.given_train = Some(d.join("train.tsv").to_str().unwrap().into());
            c.given_heldout = Some(d.join("heldout.tsv").to_str().unwrap().into());
            c
        };
        let ok = cfg_with("gen/affine.src.3,1.s5\taffine\tsrc\tsource\t3,1\t5\ttrain\n");
        assert!(refuse_heldout_worlds(&ok, &BTreeSet::from(["gen/affine.src.3,1.s5".to_string(), "w01_number_box".to_string()])).is_ok());
        // a held-out seed or id among the worlds of the library and the traces
        for w in ["gen/affine.src.3,1.s1000000", "gen/rev.nm.~.s1000041", "gen/mod.src.7.s12", "world:gen/mod.src.7.s12"] {
            let e = refuse_heldout_worlds(&ok, &BTreeSet::from([w.to_string()])).unwrap_err();
            assert!(e.contains("held-out world"), "{w}: {e}");
        }
        // in the training manifest: a held-out seed, a held-out id, a row marked held out; the build refuses
        for row in ["gen/affine.src.3,1.s1000003\taffine\tsrc\tsource\t3,1\t1000003\ttrain\n", "gen/mod.src.7.s12\tmod\tsrc\tsource\t7\t12\ttrain\n",
                    "gen/affine.src.3,1.s5\taffine\tsrc\tsource\t3,1\t5\theldout\n"] {
            let e = build(&cfg_with(row)).unwrap_err();
            assert!(e.contains("held"), "{row}: {e}");
        }
        assert!(given::parse_id("gen/affine+mod.src.3,-2_7.s1000001").is_some_and(|(st, k, s)| st.len() == 2 && k == "src" && s == 1_000_001));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The bank rule: a class held by a held-out world's bank alone stays in training unless it is
    /// that world's final rule; another member's held-out family still holds it out.
    #[test]
    fn bank_classes_split_by_final_rule() {
        let lib = Library::empty();
        let w = "gen/affine.src.3,1.s10".to_string();
        let mut s = Split::default();
        s.worlds.insert(format!("world:{w}"));
        let fr = world_rule_class_ids([format!("world:{w}")].iter());
        assert_eq!(fr.len(), 1);
        let mut pool = Pool::new(16);
        let mk = |text: &str, src: Src, fam: &str| {
            let mut c = make(&lib, src, crate::disc::prefix::parse(text).unwrap(), vec![Ty::Int], Ty::Int, None).unwrap();
            c.family = Some(fam.to_string());
            c
        };
        let wf = format!("world:{w}");
        // the world's rule 3x + 1, a shared sub-program 3x, and 3x held by a held-out given world too
        assert!(pool.add(&lib, mk("(add (mul h0 3) 1)", Src::Bank, &wf)));
        assert!(pool.add(&lib, mk("(mul h0 3)", Src::Bank, &wf)));
        assert!(pool.add(&lib, mk("(sub h0 7)", Src::Bank, &wf)));
        assert!(pool.add(&lib, mk("(sub h0 7)", Src::Given, "world:given/x")));
        s.worlds.insert("world:given/x".into());
        assert!(fr.contains(&pool.classes[0].id), "the rule's class id is the pool's");
        let mut old = pool.classes.clone();
        assign(&mut old, &s, 1, 10);
        assert!(old.iter().all(|k| k.heldout));
        assign_with(&mut pool.classes, &s, 1, 10, Some(&fr));
        assert_eq!(pool.classes.iter().map(|k| k.heldout).collect::<Vec<_>>(), [true, false, true]);
    }

    /// Real search-bank files (the first 300 classes of an int world's and a string world's bank): the
    /// header gives the world and the inputs, `x` becomes h0, every line re-executes to its values or
    /// is counted; in a build the bank's classes are source `bank` under the world's family, at most
    /// `bank_per_file` new classes a file, and constant ones are rejected.
    #[test]
    fn search_bank_files_read_and_build() {
        let fx = |n: &str| format!("{}/tests/fixtures/disc/{n}", env!("CARGO_MANIFEST_DIR"));
        let lr = read::read_library(&fx("starter.jsonl"), None).unwrap();
        for (f, world, ty, min_ok) in [("bank_0000_head300.jsonl.gz", "gen/tri.src.3,2.s10", Ty::Int, 250), ("bank_0005_head300.jsonl.gz", "gen/plural.src.~.s138", Ty::Str, 250)] {
            let mut skip = BTreeMap::new();
            let (cs, w, head) = bank_cands(&lr.lib, &fx(f), &mut skip).unwrap();
            assert_eq!((w.as_str(), head["nobs"].as_u64().is_some()), (world, true));
            assert!(cs.len() >= min_ok && cs.len() + skip.values().sum::<usize>() == 300, "{f}: {} read, skipped {skip:?}", cs.len());
            assert!(cs.iter().all(|c| c.src == Src::Bank && c.sig == [ty] && c.family.as_deref() == Some(&format!("world:{world}")[..])));
            assert!(cs.iter().all(|c| c.text.contains("h0") || !c.text.contains('x')), "x becomes h0");
            // a value that differs from the program's is counted, not kept
            let text = read_text(&fx(f)).unwrap();
            let mut ls: Vec<String> = text.lines().map(str::to_string).collect();
            let mut j: SJ = serde_json::from_str(&ls[1]).unwrap();
            j["v"][0] = if ty == Ty::Int { json!(123456) } else { json!("zz") };
            ls[1] = j.to_string();
            let bad = std::env::temp_dir().join(format!("wm_bank_{}_{f}.jsonl", std::process::id()));
            std::fs::write(&bad, ls[..20].join("\n")).unwrap();
            let mut skip2 = BTreeMap::new();
            let (cs2, _, _) = bank_cands(&lr.lib, bad.to_str().unwrap(), &mut skip2).unwrap();
            assert!(skip2.get("bank re-execution differs from its values").copied().unwrap_or(0) >= 1 && cs2.len() < 19);
            let _ = std::fs::remove_file(&bad);
        }
        let out = std::env::temp_dir().join(format!("wm_bank_build_{}", std::process::id()));
        let mut cfg = Config::new(&fx("starter.jsonl"), out.to_str().unwrap());
        (cfg.exec_target, cfg.t1_sets, cfg.bank_per_file) = (500, 2, 40);
        cfg.banks = vec![fx("bank_0000_head300.jsonl.gz"), fx("bank_0005_head300.jsonl.gz")];
        let m = build(&cfg).unwrap();
        let banks = m["derived"]["banks"].as_array().unwrap();
        assert_eq!(banks.len(), 2);
        assert!(banks.iter().all(|b| b["new_classes"].as_u64().unwrap() <= 40 && b["new_classes"].as_u64().unwrap() >= 20), "{banks:?}");
        assert!(m["sources"]["rejected"]["bank: constant on the probe inputs"].as_u64().unwrap() > 0);
        assert!(m["sources"]["classes_by_representative"]["bank"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn round_half_even_matches_python() {
        assert_eq!([0.5, 1.5, 2.5, 3.4, 3.6].map(round_half_even), [0, 2, 2, 3, 4]);
    }
}
