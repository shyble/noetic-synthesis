//! The data round's store: parts derived from a parent version, never from new raw
//! sources. Diagnostics only; proposing side (no model score enters any choice here).
//!
//! - **The parent's classes** (`version_classes`): every class row of the version's parts in part
//!   order, a class owned by the part that lists it first and held out when any part holds it out
//!   (as `stream::Table` reads them).
//! - **Canonical template** (`Canon::text`): library and abstraction calls expanded into their bodies
//!   (machine and sequence entries kept as calls), constants abstracted by type (`dec_readout::
//!   template`), the arguments of commutative operators sorted by their text.
//! - **The split moves** (`moves`): a training class of one input hole moves to held out when (i) its
//!   canonical template is a held-out world's final rule's, or (ii) copy + fill of its template
//!   verifies a held-out world on its shown and hidden pairs (the readout's first example set). For
//!   (ii) the training classes are grouped by input type, result type and template (constants
//!   abstracted, no expansion); the template is filled from the shown pairs with each distinct
//!   member's own constants first (as the copy + fill baseline fills every pool program from its
//!   own constants), and every member is also run as it is; when any verifies a world, every class
//!   of the group moves. (Before the review of 30 October only the group's shortest program was
//!   filled, and composed classes were not read by (ii); v006 was derived that way.) The composed
//!   and expert-iteration classes pass (i) as filters in `compose` and `derive_ei`, and (ii) on the
//!   derived pool (`pool_fill_hits`): a class whose template group's copy + fill verifies a held-out
//!   world is dropped, and counted. The moves are a
//!   part of class rows only (split held out, `known`): read after the parent's parts, they hold
//!   the classes out from then on.
//! - **Composed rows** (`compose`): compositions of two or three real training classes (given,
//!   library, trace, bank) of one input hole, after the moves, under an operator mix fixed here:
//!   `seq` (one program into every h0 of another: the world generator's own composition), `slot`
//!   (one program into a typed sub-tree of another that is not h0 and not the root), `arg` (a
//!   first-order operator of two value arguments over two programs) and `three` (a first-order
//!   operator of three value arguments over three programs), each pair in both orders where the
//!   types allow. A composition is type-checked by compilation, executed on the probe inputs,
//!   deduplicated by behaviour (the builder's class key) and kept only when it is defined on 4
//!   probes, not constant there, no part's behaviour class, no class the parent holds (either
//!   split), and passes the three filters: its class is no held-out world's (probe inputs), its
//!   canonical template is no held-out final rule's, and no two of its parts' families are a pair
//!   only held-out composition worlds compose (a never-composed pair). Each drop is counted. One in
//!   ten composed classes (by a hash of its id) is held out, the composed rows' own diagnostic.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};

use super::build::{self, make, Config, Extra, Pool, Shards, Src};
use super::dec_fill::{fill_with, run_lit, FillCfg};
use super::dec_readout::{abstract_consts, class_id, template};
use super::gen::{self, Scope};
use super::given::{self, Fam};
use super::store::{Store, Version};
use super::stream::{Manifest, Table};
use super::tasks::Pair;
use super::tokens::Vocab;
use super::value::Val;
use super::worlds::{cases, manifest_pairs, Case};
use crate::disc::lang::{Arg, Ty, PRIMS};
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::disc::value::Value;

/// Operators whose two arguments commute.
pub const COMMUTATIVE: [&str; 9] = ["add", "mul", "min2", "max2", "eq_i", "and", "or", "xor", "eq_s"];

fn read_json(p: &Path) -> Result<J, String> {
    serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))
}

// --------------------------------------------------------------------------------------- canonical templates
/// Canonical templates over one library.
pub struct Canon<'a> {
    lib: &'a Library,
    ix: HashMap<&'a str, usize>,
}

fn subst_holes(body: &Lit, args: &[Lit]) -> Lit {
    let Lit::Tuple(v) = body else { return body.clone() };
    match v.first().and_then(Lit::as_str) {
        Some("var") => match v.get(1).and_then(Lit::as_str).and_then(|n| n.strip_prefix('h')).and_then(|k| k.parse::<usize>().ok()) {
            Some(k) if k < args.len() => args[k].clone(),
            _ => body.clone(),
        },
        Some("const") => body.clone(),
        _ => Lit::Tuple(v.iter().map(|x| subst_holes(x, args)).collect()),
    }
}

fn sort_comm(l: &Lit) -> Lit {
    let Lit::Tuple(v) = l else { return l.clone() };
    match v.first().and_then(Lit::as_str) {
        Some("var" | "const") | None => l.clone(),
        Some(h) => {
            let mut kids: Vec<Lit> = v[1..].iter().map(sort_comm).collect();
            if COMMUTATIVE.contains(&h) && kids.len() == 2 {
                kids.sort_by_key(|k| prefix::to_prefix(k).unwrap_or_default());
            }
            let mut o = vec![v[0].clone()];
            o.extend(kids);
            Lit::Tuple(o)
        }
    }
}

impl<'a> Canon<'a> {
    pub fn new(lib: &'a Library) -> Canon<'a> {
        let ix = lib.entries.iter().enumerate().filter(|(_, e)| e.machine.is_none() && e.seq_hole.is_none() && e.body_lit != Lit::None).map(|(i, e)| (e.token.as_str(), i)).collect();
        Canon { lib, ix }
    }

    /// `l` with every library and abstraction call replaced by its body, the call's arguments for
    /// the body's holes (at most 8 levels).
    pub fn expand(&self, l: &Lit, depth: usize) -> Lit {
        let Lit::Tuple(v) = l else { return l.clone() };
        match v.first().and_then(Lit::as_str) {
            Some("var" | "const") | None => l.clone(),
            Some("lam") => Lit::Tuple(v.iter().enumerate().map(|(i, x)| if i == 0 { x.clone() } else { self.expand(x, depth) }).collect()),
            Some(h) => {
                let args: Vec<Lit> = v[1..].iter().map(|a| self.expand(a, depth)).collect();
                if depth < 8 {
                    if let Some(&i) = self.ix.get(h) {
                        let e = &self.lib.entries[i];
                        if e.params.len() == args.len() {
                            return self.expand(&subst_holes(&e.body_lit, &args), depth + 1);
                        }
                    }
                }
                let mut o = vec![v[0].clone()];
                o.extend(args);
                Lit::Tuple(o)
            }
        }
    }

    /// The canonical template's text: library calls expanded, constants abstracted, commutative
    /// arguments sorted.
    pub fn text(&self, l: &Lit) -> Option<String> {
        prefix::to_prefix(&sort_comm(&template(&self.expand(l, 0)))).ok()
    }

    /// The canonical text with constants kept: library calls expanded, commutative arguments sorted.
    pub fn text_keep(&self, l: &Lit) -> Option<String> {
        prefix::to_prefix(&sort_comm(&self.expand(l, 0))).ok()
    }
}

// --------------------------------------------------------------------------------------- the parent's classes
#[derive(Clone, Debug)]
pub struct VClass {
    pub id: String,
    pub program: String,
    pub sig: Vec<String>,
    pub ret: String,
    pub source: String,
    pub families: Vec<String>,
    pub heldout: bool,
}

/// Every class of version `v` (see the module notes), in the order the parts bring them.
pub fn version_classes(st: &Store, v: &Version) -> Result<Vec<VClass>, String> {
    let mut out: Vec<VClass> = Vec::new();
    let mut ix: HashMap<String, usize> = HashMap::new();
    for d in st.part_dirs(v)? {
        let m = Manifest::open(&d)?;
        for split in ["train", "heldout"] {
            for f in m.files("classes", split) {
                for line in BufReader::new(std::fs::File::open(&f).map_err(|e| format!("{}: {e}", f.display()))?).lines() {
                    let j: J = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", f.display()))?;
                    let id = j["class"].as_str().unwrap_or_default().to_string();
                    let held = split == "heldout";
                    if let Some(&i) = ix.get(&id) {
                        out[i].heldout |= held;
                        continue;
                    }
                    let strs = |k: &str| j[k].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                    ix.insert(id.clone(), out.len());
                    out.push(VClass { id, program: j["program"].as_str().unwrap_or_default().into(), sig: strs("sig"), ret: j["ret"].as_str().unwrap_or_default().into(),
                                      source: j["source"].as_str().unwrap_or_default().into(), families: strs("families"), heldout: held });
                }
            }
        }
    }
    Ok(out)
}

/// The generator families a class's family and world names point at (`world:gen/...`,
/// `world:given/...`).
pub fn class_fams(families: &[String]) -> BTreeSet<Fam> {
    let mut out = BTreeSet::new();
    for f in families {
        let id = f.strip_prefix("world:").unwrap_or(f);
        if let Some((steps, _, _)) = given::parse_id(id) {
            out.extend(steps.iter().map(|s| s.0));
        } else if let Some(rest) = id.strip_prefix("given/") {
            let fams = rest.split('.').next().unwrap_or("");
            out.extend(fams.split('+').filter_map(Fam::of));
        }
    }
    out
}

// --------------------------------------------------------------------------------------- the held-out worlds
fn val_ty(v: &Val) -> Option<Ty> {
    match v {
        Val::Int(_) => Some(Ty::Int),
        Val::Str(_) => Some(Ty::Str),
        Val::Bool(_) => Some(Ty::Bool),
        _ => None,
    }
}

/// A held-out world as the moves and filters read it.
pub struct HeldWorld {
    pub id: String,
    pub kind: String,
    pub ty_in: Ty,
    pub ty_out: Ty,
    pub canon: Option<String>,
    pub shown: Vec<Pair>,
    pub hidden: Vec<Pair>,
    pub xs: Vec<Value>,
    pub hx: Vec<Value>,
}

impl HeldWorld {
    fn of(c: &Case, cn: &Canon) -> Option<HeldWorld> {
        let (sh, hi) = c.sets.first()?;
        let p = sh.first()?;
        let (ty_in, ty_out) = (val_ty(p.0.first()?)?, val_ty(&p.1)?);
        let to = |ps: &[Pair]| ps.iter().filter_map(|p| p.0.first().and_then(super::comp_readout::to_value)).collect::<Vec<Value>>();
        let canon = c.program.as_deref().and_then(|t| prefix::parse(t).ok()).and_then(|l| cn.text(&l));
        Some(HeldWorld { id: c.id.clone(), kind: c.kind.clone(), ty_in, ty_out, canon, xs: to(sh), hx: to(hi), shown: sh.clone(), hidden: hi.clone() })
    }

    /// Whether program `p` gives every shown and hidden output.
    pub fn verifies(&self, lib: &Library, p: &Lit) -> bool {
        let ok = |xs: &[Value], ps: &[Pair]| { let v = run_lit(lib, p, xs); v.len() == ps.len() && v.iter().zip(ps).all(|(a, q)| *a == q.1) };
        ok(&self.xs, &self.shown) && ok(&self.hx, &self.hidden)
    }
}

/// The readout's held-out worlds (`cases` with one example set and the readout's seed), and the
/// pairs only held-out composition worlds compose.
pub fn held_worlds(heldout: &str, train: &str, seed: u64, cn: &Canon) -> Result<(Vec<HeldWorld>, HashSet<(Fam, Fam)>), String> {
    let tp = manifest_pairs(train)?;
    let (cs, _) = cases(heldout, &tp, None, 1, seed)?;
    let mut new_pairs = HashSet::new();
    for c in &cs {
        if let [(a, _), (b, _)] = c.steps[..] {
            if !tp.contains(&(a, b)) { new_pairs.insert((a, b)); }
        }
    }
    Ok((cs.iter().filter_map(|c| HeldWorld::of(c, cn)).collect(), new_pairs))
}

// --------------------------------------------------------------------------------------- the moves
/// The moves' result: per moved class, the criteria and the worlds behind them.
pub struct Moves {
    pub moved: BTreeMap<String, (bool, bool, BTreeSet<String>)>,
    pub report: J,
}

/// The split moves of version `v`'s training classes against the held-out worlds (see the module
/// notes); copy + fill at `fill` (lossy_only off, as the readout's copy + fill), on `threads`
/// workers, each with its own copy of the library at `lib_paths` (starter, snapshot).
pub fn moves(lib: &Library, lib_paths: (&str, Option<&str>), classes: &[VClass], worlds: &[HeldWorld], fill: FillCfg, threads: usize) -> Moves {
    let cn = Canon::new(lib);
    let canons: HashMap<&str, Vec<&str>> = worlds.iter().filter_map(|w| w.canon.as_deref().map(|c| (c, w.id.as_str()))).fold(HashMap::new(), |mut m, (c, id)| { m.entry(c).or_default().push(id); m });
    let mut moved: BTreeMap<String, (bool, bool, BTreeSet<String>)> = BTreeMap::new();
    let one: Vec<usize> = (0..classes.len()).filter(|&i| { let c = &classes[i]; !c.heldout && c.sig.len() == 1 && (c.sig[0] == "int" || c.sig[0] == "str") }).collect();
    // (i) canonical template
    let mut canon_fail = 0usize;
    for &i in &one {
        let c = &classes[i];
        let Ok(l) = prefix::parse(&c.program) else { canon_fail += 1; continue };
        let Some(t) = cn.text(&l) else { canon_fail += 1; continue };
        if let Some(ws) = canons.get(t.as_str()) {
            let e = moved.entry(c.id.clone()).or_insert((false, false, BTreeSet::new()));
            e.0 = true;
            e.2.extend(ws.iter().map(|s| s.to_string()));
        }
    }
    // (ii) copy + fill of the template: groups by input type, result type and template
    let progs: Vec<(String, String, String)> = one.iter().map(|&i| (classes[i].sig[0].clone(), classes[i].ret.clone(), classes[i].program.clone())).collect();
    let t0 = std::time::Instant::now();
    let (glist0, res0) = fill_groups(lib_paths, &progs, worlds, fill, threads);
    let glist: Vec<((String, String, String), Vec<usize>)> = glist0.into_iter().map(|(k, v)| (k, v.into_iter().map(|j| one[j]).collect())).collect();
    let res = res0;
    let mut execs = 0usize;
    let mut groups_moved = 0usize;
    for ((_, members), (hits, ex)) in glist.iter().zip(&res) {
        execs += ex;
        if hits.is_empty() { continue; }
        groups_moved += 1;
        for &i in members {
            let e = moved.entry(classes[i].id.clone()).or_insert((false, false, BTreeSet::new()));
            e.1 = true;
            e.2.extend(hits.iter().map(|&w| worlds[w].id.clone()));
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    // the report: counts by criterion and source, worlds behind the moves, families losing every template
    let src: HashMap<&str, &str> = classes.iter().map(|c| (c.id.as_str(), c.source.as_str())).collect();
    let mut by: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for (id, (a, b, _)) in &moved {
        let crit = match (a, b) { (true, true) => "both", (true, false) => "template", _ => "fill" };
        *by.entry(crit.into()).or_default().entry(src[id.as_str()].to_string()).or_default() += 1;
        *by.entry("all".into()).or_default().entry(src[id.as_str()].to_string()).or_default() += 1;
    }
    let mut per_world: BTreeMap<String, usize> = BTreeMap::new();
    for (_, (_, _, ws)) in &moved { for w in ws { *per_world.entry(w.clone()).or_default() += 1; } }
    // per family and template: its classes and how many moved; a family loses a template when
    // every class of it among the family's classes moved
    let mut fam_t: BTreeMap<Fam, BTreeMap<String, (usize, usize)>> = BTreeMap::new();
    for &i in &one {
        let c = &classes[i];
        let Ok(l) = prefix::parse(&c.program) else { continue };
        let Ok(t) = prefix::to_prefix(&template(&l)) else { continue };
        let m = usize::from(moved.contains_key(&c.id));
        for f in class_fams(&c.families) {
            let e = fam_t.entry(f).or_default().entry(t.clone()).or_default();
            e.0 += 1;
            e.1 += m;
        }
    }
    let mut fams_j = serde_json::Map::new();
    let mut lose_all = Vec::new();
    for (f, ts) in &fam_t {
        let kept = ts.values().filter(|x| x.1 < x.0).count();
        let (n, nm): (usize, usize) = ts.values().fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
        fams_j.insert(f.name().into(), json!({"templates": ts.len(), "templates_kept": kept, "classes": n, "classes_moved": nm}));
        if kept == 0 && !ts.is_empty() { lose_all.push(f.name()); }
    }
    let report = json!({
        "rule": "a training class of one input hole (int or str) moves to held out when (i) its canonical template (library calls expanded, constants abstracted, commutative arguments sorted) is a held-out world's final rule's, or (ii) copy + fill of its template (classes grouped by input type, result type and template; the template filled from the shown pairs with each distinct member's own constants first, lossy_only off, and every member run as it is) verifies a held-out world on the readout's first example set (8 shown and 8 hidden pairs); with (ii) every class of the group moves",
        "fill": fill, "classes_read": one.len(), "canonical_template_failed": canon_fail, "template_groups": glist.len(), "groups_moved_by_fill": groups_moved,
        "executions_fill_check": execs, "secs": secs,
        "moved": moved.len(), "moved_by": by,
        "worlds": worlds.len(), "worlds_with_a_final_rule_template": canons.values().map(|v| v.len()).sum::<usize>(),
        "worlds_behind_moves": per_world.len(), "moved_classes_per_world": per_world,
        "families": fams_j, "families_losing_every_template": lose_all,
    });
    Moves { moved, report }
}

/// Criterion (ii) on programs `progs` (input type, result type, program text): grouped by those
/// types and template (constants abstracted, no expansion), each group's template filled from each
/// held-out world's shown pairs with each distinct member's own constants first, and every member run
/// as it is, on `threads` workers (each loads the library at `lib_paths`); per group (key, member
/// indices into `progs`, members sorted shortest first) the worlds verified on their shown and
/// hidden pairs and the executions.
/// Criterion (ii) on a derived pool's classes of one input hole (int or str): the ids of the classes
/// in a template group whose copy + fill verifies a held-out world (`fill_groups`), and the worlds.
pub fn pool_fill_hits(lib_paths: (&str, Option<&str>), pool: &Pool, worlds: &[HeldWorld], fill: FillCfg, threads: usize) -> (HashSet<String>, BTreeSet<String>, usize) {
    let one: Vec<usize> = (0..pool.classes.len()).filter(|&i| { let r = &pool.classes[i].rep; r.sig.len() == 1 && matches!(r.sig[0], Ty::Int | Ty::Str) }).collect();
    let progs: Vec<(String, String, String)> = one.iter().map(|&i| { let r = &pool.classes[i].rep; (r.sig[0].name().to_string(), r.ret.name().to_string(), r.text.clone()) }).collect();
    let (glist, res) = fill_groups(lib_paths, &progs, worlds, fill, threads);
    let (mut ids, mut ws, mut ex) = (HashSet::new(), BTreeSet::new(), 0usize);
    for ((_, members), (hits, e)) in glist.iter().zip(&res) {
        ex += e;
        if hits.is_empty() { continue; }
        for &j in members { ids.insert(pool.classes[one[j]].id.clone()); }
        for &w in hits { ws.insert(worlds[w].id.clone()); }
    }
    (ids, ws, ex)
}

pub fn fill_groups(lib_paths: (&str, Option<&str>), progs: &[(String, String, String)], worlds: &[HeldWorld], fill: FillCfg, threads: usize) -> (Vec<((String, String, String), Vec<usize>)>, Vec<(Vec<usize>, usize)>) {
    let mut groups: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for (j, (ti, tr, prog)) in progs.iter().enumerate() {
        let Ok(l) = prefix::parse(prog) else { continue };
        let Ok(t) = prefix::to_prefix(&template(&l)) else { continue };
        groups.entry((ti.clone(), tr.clone(), t)).or_default().push(j);
    }
    let glist: Vec<((String, String, String), Vec<usize>)> = groups.into_iter().map(|(k, mut v)| { v.sort_by_key(|&j| (progs[j].2.len(), j)); (k, v) }).collect();
    // the library and the worlds' values are not shared between threads: each worker loads its own
    let wp: Vec<(Ty, Ty, Vec<Pair>, Vec<Pair>)> = worlds.iter().map(|w| (w.ty_in, w.ty_out, w.shown.clone(), w.hidden.clone())).collect();
    let workers = threads.max(1).min(glist.len().max(1));
    let mut res: Vec<(Vec<usize>, usize)> = vec![(Vec::new(), 0); glist.len()];
    let (glist_r, wp_r) = (&glist, &wp);
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..workers).map(|k| sc.spawn(move || {
            let lib = Library::load(lib_paths.0, lib_paths.1).expect("the parent's library");
            let ws: Vec<(Ty, Ty, &[Pair], &[Pair], Vec<Value>, Vec<Value>)> = wp_r.iter().map(|(a, b, sh, hi)| {
                let to = |ps: &[Pair]| ps.iter().filter_map(|p| p.0.first().and_then(super::comp_readout::to_value)).collect::<Vec<Value>>();
                (*a, *b, sh.as_slice(), hi.as_slice(), to(sh), to(hi))
            }).collect();
            let verifies = |p: &Lit, w: &(Ty, Ty, &[Pair], &[Pair], Vec<Value>, Vec<Value>)| {
                let ok = |xs: &[Value], ps: &[Pair]| { let v = run_lit(&lib, p, xs); v.len() == ps.len() && v.iter().zip(ps).all(|(a, q)| *a == q.1) };
                ok(&w.4, w.2) && ok(&w.5, w.3)
            };
            let mut out = Vec::new();
            for g in (k..glist_r.len()).step_by(workers) {
                let (key, members) = &glist_r[g];
                let (Some(ti), Some(tr)) = (Ty::parse(&key.0), Ty::parse(&key.1)) else { continue };
                let lits: Vec<Lit> = members.iter().filter_map(|&i| prefix::parse(&progs[i].2).ok()).collect();
                if lits.is_empty() { continue; }
                // the template filled with each distinct member's own constants first (as the
                // readout's copy + fill fills every pool program from its own constants)
                let mut fills: Vec<(super::dec_gram::Sketch, Vec<Option<Lit>>)> = Vec::new();
                let mut seen_c: HashSet<String> = HashSet::new();
                for l in &lits {
                    let (sk, orig) = abstract_consts(l);
                    if seen_c.insert(format!("{orig:?}")) { fills.push((sk, orig)); }
                }
                let mut hits = Vec::new();
                let mut ex = 0usize;
                for (wi, w) in ws.iter().enumerate() {
                    if w.0 != ti || w.1 != tr { continue; }
                    let mut hit = false;
                    for (sk, orig) in &fills {
                        if hit || sk.holes.is_empty() { break; }
                        let f = fill_with(&lib, sk, w.2, &fill, orig);
                        ex += f.executions;
                        hit = f.program.as_ref().is_some_and(|p| { ex += 1; verifies(p, w) });
                    }
                    if !hit {
                        for p in &lits {
                            ex += 1;
                            if verifies(p, w) { hit = true; break; }
                        }
                    }
                    if hit { hits.push(wi); }
                }
                out.push((g, hits, ex));
            }
            out
        })).collect();
        for h in hs {
            for (g, hits, ex) in h.join().expect("moves worker") { res[g] = (hits, ex); }
        }
    });
    (glist, res)
}

// --------------------------------------------------------------------------------------- composition
/// The operator mix (weights of seq, slot, arg, three).
pub const OP_MIX: [(&str, f64); 4] = [("seq", 0.15), ("slot", 0.35), ("arg", 0.35), ("three", 0.15)];

struct Comp {
    id: String,
    lit: Lit,
    ty_in: Ty,
    ret: Ty,
    fams: BTreeSet<Fam>,
    source: String,
}

fn pick_op(r: &mut ChaCha8Rng) -> &'static str {
    let x: f64 = r.gen();
    let mut acc = 0.0;
    for (op, w) in OP_MIX {
        acc += w;
        if x < acc { return op; }
    }
    OP_MIX[OP_MIX.len() - 1].0
}

fn first_order(arity: usize) -> Vec<(&'static str, Vec<Ty>, Ty)> {
    PRIMS.iter().filter_map(|(p, n, ret, args)| {
        if p.is_ho() || args.len() != arity { return None; }
        let ts: Vec<Ty> = args.iter().map(|a| match a { Arg::V(t) => Some(*t), _ => None }).collect::<Option<_>>()?;
        Some((*n, ts, *ret))
    }).collect()
}

fn subst_h0(e: &Lit, a: &Lit) -> Lit {
    let Lit::Tuple(v) = e else { return e.clone() };
    match v.first().and_then(Lit::as_str) {
        Some("var") if v.get(1).and_then(Lit::as_str) == Some("h0") => a.clone(),
        Some("var" | "const") => e.clone(),
        _ => Lit::Tuple(v.iter().map(|x| subst_h0(x, a)).collect()),
    }
}

/// The composed part's settings.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ComposeCfg {
    /// Composed classes to reach.
    pub target: usize,
    pub seed: u64,
    /// Encoder tokens of a component at most, and of a composition.
    pub part_tokens: usize,
    pub comp_tokens: usize,
    pub max_draws: usize,
}

/// The composed classes as a build pool (rows not yet written) and the report.
#[allow(clippy::too_many_arguments)]
pub fn compose(lib: &Library, vocab: &Vocab, classes: &[VClass], skip: &HashSet<String>, worlds: &[HeldWorld], new_pairs: &HashSet<(Fam, Fam)>, held_ids: &HashSet<String>, cfg: &ComposeCfg, k_scope: usize) -> (Pool, J) {
    let cn = Canon::new(lib);
    let held_canon: HashSet<&str> = worlds.iter().filter_map(|w| w.canon.as_deref()).collect();
    let all_ids: HashSet<&str> = classes.iter().map(|c| c.id.as_str()).collect();
    let unk: HashSet<u32> = ["<unk_tok>", "<unk_op>", "<unk_var>"].iter().filter_map(|n| vocab.names().iter().position(|x| x == n).map(|i| i as u32)).collect();
    let ntok = |t: &str| vocab.tokens(t).ok().filter(|k| !k.ids.iter().any(|i| unk.contains(i))).map(|k| k.ids.len());
    // the components: real training classes of one input hole after the moves, re-keyed under this library
    let mut comps: Vec<Comp> = Vec::new();
    let mut comp_drop: BTreeMap<&str, usize> = BTreeMap::new();
    for c in classes {
        if c.heldout || skip.contains(&c.id) || !super::comp::is_real(&c.source) || c.sig.len() != 1 { continue; }
        let (Some(ti), Some(tr)) = (Ty::parse(&c.sig[0]), Ty::parse(&c.ret)) else { continue };
        if !matches!(ti, Ty::Int | Ty::Str) { continue; }
        let Ok(lit) = prefix::parse(&c.program) else { *comp_drop.entry("does not parse").or_default() += 1; continue };
        if ntok(&c.program).is_none_or(|n| n > cfg.part_tokens) { *comp_drop.entry("tokens").or_default() += 1; continue; }
        if class_id(lib, &lit, &[ti], tr).as_deref() != Some(c.id.as_str()) { *comp_drop.entry("class key differs under the newest library").or_default() += 1; continue; }
        comps.push(Comp { id: c.id.clone(), lit, ty_in: ti, ret: tr, fams: class_fams(&c.families), source: c.source.clone() });
    }
    let mut by_type: HashMap<(Ty, Ty), Vec<usize>> = HashMap::new();
    let mut by_in: HashMap<Ty, Vec<usize>> = HashMap::new();
    for (i, c) in comps.iter().enumerate() {
        by_type.entry((c.ty_in, c.ret)).or_default().push(i);
        by_in.entry(c.ty_in).or_default().push(i);
    }
    let ops2 = first_order(2);
    let ops3 = first_order(3);
    let mut r = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut pool = Pool::new(k_scope).with_known(all_ids.iter().map(|s| s.to_string()).collect());
    let mut drops: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut made: BTreeMap<String, usize> = BTreeMap::new();
    let mut rep_op: HashMap<String, (String, Vec<usize>)> = HashMap::new();
    let mut draws = 0usize;
    let pick = |r: &mut ChaCha8Rng, v: &[usize]| -> Option<usize> { (!v.is_empty()).then(|| v[r.gen_range(0..v.len())]) };
    while pool.new_classes() < cfg.target && draws < cfg.max_draws {
        draws += 1;
        let op = pick_op(&mut r);
        // candidates: (composition, input type, result type, parts)
        let mut cands: Vec<(Lit, Ty, Ty, Vec<usize>)> = Vec::new();
        let ti = if r.gen_bool(0.5) { Ty::Int } else { Ty::Str };
        let Some(a) = by_in.get(&ti).and_then(|v| pick(&mut r, v)) else { continue };
        match op {
            "seq" => {
                // a into every h0 of b (b reads a's result), and b into a where the types allow
                if let Some(b) = by_in.get(&comps[a].ret).and_then(|v| pick(&mut r, v)) {
                    cands.push((subst_h0(&comps[b].lit, &comps[a].lit), ti, comps[b].ret, vec![a, b]));
                    if comps[a].ty_in == comps[b].ret && comps[b].ty_in == ti {
                        cands.push((subst_h0(&comps[a].lit, &comps[b].lit), comps[b].ty_in, comps[a].ret, vec![b, a]));
                    }
                }
            }
            "slot" => {
                // a into a typed sub-tree of b that is not h0 and not the root (b of a's input type); and b into a
                if let Some(b) = by_in.get(&ti).and_then(|v| pick(&mut r, v)) {
                    for (x, y) in [(a, b), (b, a)] {
                        let ps: Vec<gen::Pos> = gen::positions(&comps[y].lit, comps[y].ret, &gen::holes(&[ti]), lib).into_iter()
                            .filter(|p| !p.path.is_empty() && p.vars.len() == 1 && p.ty == comps[x].ret && gen::get_at(&comps[y].lit, &p.path).is_some_and(|n| n.items().and_then(|v| v.get(1)).and_then(Lit::as_str) != Some("h0"))).collect();
                        if ps.is_empty() { continue; }
                        let p = &ps[r.gen_range(0..ps.len())];
                        cands.push((gen::replace_at(&comps[y].lit, &p.path, comps[x].lit.clone()), ti, comps[y].ret, vec![x, y]));
                    }
                }
            }
            "arg" => {
                let fit: Vec<&(&str, Vec<Ty>, Ty)> = ops2.iter().filter(|o| o.1[0] == comps[a].ret || o.1[1] == comps[a].ret).collect();
                if fit.is_empty() { continue; }
                let o = fit[r.gen_range(0..fit.len())];
                let first = o.1[0] == comps[a].ret && (o.1[1] != comps[a].ret || r.gen_bool(0.5));
                let other_ty = if first { o.1[1] } else { o.1[0] };
                if let Some(b) = by_type.get(&(ti, other_ty)).and_then(|v| pick(&mut r, v)) {
                    let (x, y) = if first { (a, b) } else { (b, a) };
                    cands.push((gen::app(o.0, vec![comps[x].lit.clone(), comps[y].lit.clone()]), ti, o.2, vec![x, y]));
                    if o.1[0] == o.1[1] {
                        cands.push((gen::app(o.0, vec![comps[y].lit.clone(), comps[x].lit.clone()]), ti, o.2, vec![y, x]));
                    }
                }
            }
            _ => {
                let fit: Vec<&(&str, Vec<Ty>, Ty)> = ops3.iter().filter(|o| o.1.iter().all(|t| by_type.get(&(ti, *t)).is_some_and(|v| !v.is_empty()))).collect();
                if fit.is_empty() { continue; }
                let o = fit[r.gen_range(0..fit.len())];
                let ps: Vec<usize> = o.1.iter().filter_map(|t| pick(&mut r, &by_type[&(ti, *t)])).collect();
                if ps.len() != 3 { continue; }
                cands.push((gen::app(o.0, ps.iter().map(|&i| comps[i].lit.clone()).collect()), ti, o.2, ps.clone()));
                if o.1[1] == o.1[2] {
                    cands.push((gen::app(o.0, vec![comps[ps[0]].lit.clone(), comps[ps[2]].lit.clone(), comps[ps[1]].lit.clone()]), ti, o.2, vec![ps[0], ps[2], ps[1]]));
                }
            }
        }
        for (lit, tin, ret, parts) in cands {
            let d = drops.entry(op.to_string()).or_default();
            let mut drop = |why: &str| *d.entry(why.to_string()).or_default() += 1;
            let Ok(text) = prefix::to_prefix(&lit) else { drop("does not print"); continue };
            if ntok(&text).is_none_or(|n| n > cfg.comp_tokens) { drop("tokens"); continue; }
            let Some(id) = class_id(lib, &lit, &[tin], ret) else { drop("defined on fewer than 4 probe inputs"); continue };
            if all_ids.contains(id.as_str()) { drop("a class the parent holds"); continue; }
            if parts.iter().any(|&p| comps[p].id == id) { drop("trivial: a part's behaviour"); continue; }
            if held_ids.contains(&id) { drop("a held-out world's behaviour class"); continue; }
            if cn.text(&lit).is_some_and(|t| held_canon.contains(t.as_str())) { drop("a held-out final rule's canonical template"); continue; }
            let never = parts.iter().enumerate().any(|(i, &p)| parts.iter().skip(i + 1).any(|&q| comps[p].fams.iter().any(|fa| comps[q].fams.iter().any(|fb| new_pairs.contains(&(*fa, *fb)) || new_pairs.contains(&(*fb, *fa))))));
            if never { drop("a never-composed pair"); continue; }
            let Some(mut c) = make(lib, Src::Composed, lit, vec![tin], ret, None) else { drop("does not compile"); continue };
            c.extra = Extra::Scopes(vec![Scope::default_for(tin)]);
            let n0 = pool.classes.len();
            if !pool.add(lib, c) { drop("rejected by the builder (constant or undefined on the probes)"); continue; }
            if pool.classes.len() > n0 {
                *made.entry(op.to_string()).or_default() += 1;
                rep_op.insert(id.clone(), (op.to_string(), parts.clone()));
            } else {
                drop("a composed class already made (members counted)");
            }
        }
    }
    // the composed classes' own held-out tenth
    for k in pool.classes.iter_mut() {
        let h = Sha256::digest(format!("{}:composed:{}", cfg.seed, k.id).as_bytes());
        k.heldout = u64::from_le_bytes(h[..8].try_into().unwrap()) % 10 == 0;
        if let Some((op, parts)) = rep_op.get(&k.id) {
            k.families.insert(format!("op:{op}"));
            for &p in parts { k.families.extend(comps[p].fams.iter().map(|f| format!("fam:{}", f.name()))); }
        }
    }
    let mut part_src: BTreeMap<String, usize> = BTreeMap::new();
    for (op, parts) in rep_op.values() {
        let _ = op;
        for &p in parts { *part_src.entry(comps[p].source.clone()).or_default() += 1; }
    }
    let n = pool.classes.len();
    let report = json!({
        "rule": "compositions of two or three real training classes (given, library, trace, bank) of one input hole after the moves; seq: one program into every h0 of another (the world generator's own composition); slot: one program into a typed sub-tree of another that is not h0 and not the root; arg: a first-order operator of two value arguments over two programs; three: a first-order operator of three value arguments; both orders where the types allow; kept when defined on 4 probe inputs, not constant there, not a part's class, not a class of the parent, and through the filters (no held-out world's class on the probe inputs, no held-out final rule's canonical template, no never-composed family pair); one in ten held out by a hash of the class id",
        "cfg": cfg, "operator_mix_weights": OP_MIX.iter().map(|(o, w)| (o.to_string(), json!(w))).collect::<serde_json::Map<_, _>>(),
        "components": comps.len(), "components_dropped": comp_drop, "draws": draws,
        "classes": n, "heldout": pool.classes.iter().filter(|k| k.heldout).count(),
        "operator_mix_made": made, "dropped": drops, "parts_by_source": part_src,
        "never_composed_pairs": new_pairs.iter().map(|(a, b)| format!("{}+{}", a.name(), b.name())).collect::<BTreeSet<_>>(),
        "first_order_operators": {"two": ops2.iter().map(|o| o.0).collect::<Vec<_>>(), "three": ops3.iter().map(|o| o.0).collect::<Vec<_>>()},
    });
    (pool, report)
}

// --------------------------------------------------------------------------------------- the parts
/// The newest part's manifest inputs (starter and snapshot): a derived part names the same library,
/// so the library every reader takes from the newest part is the parent's.
fn parent_inputs(st: &Store, v: &Version) -> Result<J, String> {
    let last = st.part_dirs(v)?.last().cloned().ok_or("a version without parts")?;
    let m = read_json(&last.join("manifest.json"))?;
    Ok(json!({"starter": m["inputs"]["starter"], "snapshot": m["inputs"]["snapshot"], "traces": [], "banks": [], "library_hash_entries": m["inputs"]["library_hash_entries"], "library_base": m["inputs"]["library_base"]}))
}

/// The library of version `v`'s newest part.
pub fn parent_library(st: &Store, v: &Version) -> Result<(Library, String, Option<String>), String> {
    let inp = parent_inputs(st, v)?;
    let raw = |k: &str| inp[k]["sha256"].as_str().and_then(|s| st.find_raw(s)).map(|r| st.raw_path(&r).to_string_lossy().to_string());
    let starter = raw("starter").ok_or("the newest part's starter is not in the store")?;
    let snap = raw("snapshot");
    Ok((Library::load(&starter, snap.as_deref())?, starter, snap))
}

/// Write a derived part's manifest into `dir`.
#[allow(clippy::too_many_arguments)]
fn write_manifest(dir: &Path, inputs: J, kind: &str, report: J, rows: &BTreeMap<String, usize>, classes: (usize, usize), by_src: J, shards: Vec<J>, evals: Vec<J>, seed: u64) -> Result<(), String> {
    let bytes: u64 = shards.iter().map(|d| d["bytes"].as_u64().unwrap_or(0)).sum();
    let m = json!({
        "format": build::FORMAT, "version": build::VERSION,
        "code_commit": build::git(&["rev-parse", "HEAD"]), "code_dirty": !build::git(&["status", "--porcelain", "--untracked-files=no"]).is_empty(),
        "inputs": inputs,
        "seeds": {"gen": seed},
        "derived": {"kind": kind, "traces": [], "entries": [], "banks": [], "report": report},
        "classes": {"total": classes.0 + classes.1, "train": classes.0, "heldout": classes.1},
        "sources": {"classes_by_representative": by_src},
        "rows": rows, "shards": shards, "bytes": bytes,
        "eval": {"rule": "the first rows of each task and split in the shuffled order (a uniform sample), also in the shards", "rows_max": build::EVAL_ROWS, "files": evals},
    });
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&m).unwrap()).map_err(|e| e.to_string())
}

/// The moves as a part: one held-out class row per moved class (`known`), and the per-world
/// moves file the readout's "moved classes" group reads (`moves.json`).
pub fn write_moves_part(dir: &Path, inputs: J, classes: &[VClass], mv: &Moves, seed: u64) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut sh = Shards::new(&dir.join("shards").to_string_lossy(), 20_000, seed ^ 0x5a5a);
    let ix: HashMap<&str, &VClass> = classes.iter().map(|c| (c.id.as_str(), c)).collect();
    let mut rows: BTreeMap<String, usize> = BTreeMap::new();
    for (id, (a, b, ws)) in &mv.moved {
        let c = ix[id.as_str()];
        let crit: Vec<&str> = [(*a, "template"), (*b, "fill")].iter().filter(|x| x.0).map(|x| x.1).collect();
        sh.put("classes", "heldout", &json!({"class": id, "split": "heldout", "source": c.source, "program": c.program, "sig": c.sig, "ret": c.ret, "families": c.families,
                                             "members": {}, "executions": 0, "known": true, "moved": crit, "worlds": ws}));
        *rows.entry("classes/heldout".into()).or_default() += 1;
    }
    let (shards, evals) = sh.finish(&dir.join("eval").to_string_lossy());
    let mut per_world: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (id, (_, _, ws)) in &mv.moved { for w in ws { per_world.entry(w.as_str()).or_default().push(id.as_str()); } }
    std::fs::write(dir.join("moves.json"), serde_json::to_string(&json!({"report": mv.report, "worlds": per_world})).unwrap()).map_err(|e| e.to_string())?;
    write_manifest(dir, inputs, "moves", mv.report.clone(), &rows, (0, mv.moved.len()), json!({}), shards, evals, seed)
}

/// The composed rows as a part (tasks 1–3 and class rows through the builder's `write_records`).
pub fn write_composed_part(dir: &Path, inputs: J, lib: &Library, starter: &str, pool: Pool, report: J, seed: u64) -> Result<(), String> {
    write_pool_part(dir, inputs, lib, starter, pool, report, seed, "composed")
}

/// A pool of derived classes (`kind`: composed, ei) as a part.
#[allow(clippy::too_many_arguments)]
pub fn write_pool_part(dir: &Path, inputs: J, lib: &Library, starter: &str, mut pool: Pool, report: J, seed: u64, kind: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let cfg = Config { gen_seed: seed, ..Config::new(starter, &dir.to_string_lossy()) };
    let mut sh = Shards::new(&dir.join("shards").to_string_lossy(), cfg.shard_rows, cfg.task_seed ^ 0x5a5a);
    let counts = build::write_records(lib, &mut pool, &cfg, &mut sh);
    let (shards, evals) = sh.finish(&dir.join("eval").to_string_lossy());
    let held = pool.classes.iter().filter(|k| k.heldout).count();
    let mut report = report;
    report["executions"] = json!(counts.executions.values().sum::<usize>());
    report["walker_root_mismatches"] = json!(counts.walker_mismatch);
    report["task_config"] = json!({"t1_sets": cfg.t1_sets, "masks_max": cfg.masks_max, "root_share": cfg.root_share, "k_scope": cfg.k_scope, "task_seed": cfg.task_seed});
    write_manifest(dir, inputs, kind, report, &counts.rows, (pool.classes.len() - held, held), json!({kind: pool.classes.len()}), shards, evals, seed)
}

/// The data round's store from version `parent`: the moves part and the composed
/// part; commits `parent` + moves + composed (the full store) and `parent` + moves (the ablation
/// without composed rows). Returns the report.
#[allow(clippy::too_many_arguments)]
pub fn derive_v006(st: &Store, parent: &Version, heldout: &str, train: &str, seed: u64, fill: FillCfg, threads: usize, ccfg: &ComposeCfg) -> Result<J, String> {
    let t0 = std::time::Instant::now();
    let (lib, starter, snap) = parent_library(st, parent)?;
    let inputs = parent_inputs(st, parent)?;
    let cn = Canon::new(&lib);
    let (worlds, new_pairs) = held_worlds(heldout, train, seed, &cn)?;
    let classes = version_classes(st, parent)?;
    let mv = moves(&lib, (&starter, snap.as_deref()), &classes, &worlds, fill, threads);
    eprintln!("moves: {} classes ({:.0} s)", mv.moved.len(), t0.elapsed().as_secs_f64());
    let p_moves = st.derived_part(|d| write_moves_part(d, inputs.clone(), &classes, &mv, seed))?;
    // the vocabulary the encoder reads: the parent's parts' tables
    let mut table = Table::new(160);
    for (i, d) in st.part_dirs(parent)?.iter().enumerate() { table.add(&Manifest::open(d)?, i as u16)?; }
    let skip: HashSet<String> = mv.moved.keys().cloned().collect();
    let held_ids = build::heldout_class_ids(heldout)?;
    let (mut pool, mut creport) = compose(&lib, &table.vocab, &classes, &skip, &worlds, &new_pairs, &held_ids, ccfg, Config::new("", "").k_scope);
    // criterion (ii) on the composed classes too (criterion (i) is a filter in `compose`)
    let (ids, ws, ex) = pool_fill_hits((&starter, snap.as_deref()), &pool, &worlds, fill, threads);
    let n_drop = pool.drop_ids(&ids);
    creport["dropped_by_fill"] = json!({"rule": "criterion (ii): copy + fill of the composed class's template (each distinct member's constants first) verifies a held-out world", "classes": n_drop, "worlds": ws, "executions": ex});
    eprintln!("composed: {} classes, {} dropped by fill ({:.0} s)", pool.classes.len(), n_drop, t0.elapsed().as_secs_f64());
    let p_comp = st.derived_part(|d| write_composed_part(d, inputs.clone(), &lib, &starter, pool, creport.clone(), seed))?;
    let full = st.commit(Some(parent), vec![p_moves.clone(), p_comp.clone()])?;
    let abl = st.commit(Some(parent), vec![p_moves.clone()])?;
    let sha = super::store::file_sha(Path::new(heldout))?;
    Ok(json!({"parent": parent.name, "full": {"version": full.name, "sha256": full.sha256, "parts": [p_moves.name, p_comp.name]},
              "ablation_without_composed": {"version": abl.name, "sha256": abl.sha256, "parts": [p_moves.name]},
              "heldout_manifest_sha256": sha, "heldout_manifest_in_store": st.find_raw(&sha).is_some(), "seed": seed,
              "moves": mv.report, "composed": creport, "secs": t0.elapsed().as_secs_f64(), "parts": [p_moves, p_comp]}))
}

// --------------------------------------------------------------------------------------- expert iteration
/// The expert-iteration settings.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EiCfg {
    /// Programs kept per world at most (shortest first, distinct classes).
    pub per_world: usize,
    /// Criterion (ii)'s copy + fill on the kept classes, and its workers.
    pub fill: FillCfg,
    pub threads: usize,
    /// Expert-iteration classes at most, as a share of the version's real training classes.
    pub max_share: f64,
    pub round: usize,
}

/// An expert-iteration part on version `parent` from readouts on training worlds that kept every
/// verified program (`wm_dec_readout --collect-verified`, files `readouts`): the training worlds
/// of manifest `train` whose rule is a held-out world's (the overlap worlds) or whose final rule's
/// canonical template is a held-out final rule's are left out; each kept program is verified again
/// here on the world's shown and hidden pairs (the readout's first example set, `seed`); classes
/// the parent holds, held-out worlds' behaviour classes and held-out final rules' canonical
/// templates are dropped; at most `per_world` per world, shortest first (node count, then text),
/// distinct classes; at most `max_share` of the parent's real training classes, shortest first.
/// Commits `parent` + the part.
pub fn derive_ei(st: &Store, parent: &Version, readouts: &[String], heldout: &str, train: &str, seed: u64, cfg: &EiCfg) -> Result<J, String> {
    let t0 = std::time::Instant::now();
    let (lib, starter, snap) = parent_library(st, parent)?;
    let inputs = parent_inputs(st, parent)?;
    let cn = Canon::new(&lib);
    let (held, _) = held_worlds(heldout, train, seed, &cn)?;
    let held_canon: HashSet<&str> = held.iter().filter_map(|w| w.canon.as_deref()).collect();
    let held_rules: HashSet<(String, String, String)> = held.iter().filter_map(|w| super::worlds::rule_key(&w.id)).collect();
    let held_ids = build::heldout_class_ids(heldout)?;
    let tp = manifest_pairs(train)?;
    let (tcases, _) = cases(train, &tp, None, 1, seed)?;
    let mut excluded: BTreeMap<&str, usize> = BTreeMap::new();
    let mut allowed: HashMap<String, HeldWorld> = HashMap::new();
    for c in &tcases {
        let Some(w) = HeldWorld::of(c, &cn) else { *excluded.entry("no types").or_default() += 1; continue };
        if super::worlds::rule_key(&c.id).is_some_and(|k| held_rules.contains(&k)) { *excluded.entry("overlap: a held-out world's rule").or_default() += 1; continue; }
        if w.canon.as_deref().is_some_and(|t| held_canon.contains(t)) { *excluded.entry("near-final: a held-out final rule's canonical template").or_default() += 1; continue; }
        allowed.insert(c.id.clone(), w);
    }
    let classes = version_classes(st, parent)?;
    let all_ids: HashSet<&str> = classes.iter().map(|c| c.id.as_str()).collect();
    let n_real = classes.iter().filter(|c| !c.heldout && super::comp::is_real(&c.source)).count();
    let cap = (cfg.max_share * n_real as f64).floor() as usize;
    let mut drops: BTreeMap<&str, usize> = BTreeMap::new();
    let mut per_world: BTreeMap<String, Vec<(usize, String, Lit, String, Ty, Ty)>> = BTreeMap::new();
    let mut read_worlds = 0usize;
    for f in readouts {
        for line in BufReader::new(std::fs::File::open(f).map_err(|e| format!("{f}: {e}"))?).lines() {
            let j: J = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| format!("{f}: {e}"))?;
            let Some(id) = j["world"].as_str() else { continue };
            read_worlds += 1;
            let Some(w) = allowed.get(id) else { continue };
            for t in j["verified"].as_array().into_iter().flatten().filter_map(|x| x.as_str()) {
                let Ok(l) = prefix::parse(t) else { *drops.entry("does not parse").or_default() += 1; continue };
                if !w.verifies(&lib, &l) { *drops.entry("not verified again").or_default() += 1; continue; }
                let Some(cid) = class_id(&lib, &l, &[w.ty_in], w.ty_out) else { *drops.entry("defined on fewer than 4 probe inputs").or_default() += 1; continue };
                if all_ids.contains(cid.as_str()) { *drops.entry("a class the parent holds").or_default() += 1; continue; }
                if held_ids.contains(&cid) { *drops.entry("a held-out world's behaviour class").or_default() += 1; continue; }
                if cn.text(&l).is_some_and(|x| held_canon.contains(x.as_str())) { *drops.entry("a held-out final rule's canonical template").or_default() += 1; continue; }
                per_world.entry(id.to_string()).or_default().push((super::asm_read::nodes(&l), t.to_string(), l, cid, w.ty_in, w.ty_out));
            }
        }
    }
    // per world: shortest first, distinct classes, at most per_world
    let mut kept: Vec<(usize, String, Lit, String, Ty, Ty, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (wid, mut v) in per_world {
        v.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut n = 0;
        for (sz, t, l, cid, ti, to) in v {
            if n >= cfg.per_world { *drops.entry("more than per_world on the world").or_default() += 1; continue; }
            if !seen.insert(cid.clone()) { *drops.entry("a class kept already").or_default() += 1; continue; }
            kept.push((sz, t, l, cid, ti, to, wid.clone()));
            n += 1;
        }
    }
    kept.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    if kept.len() > cap { *drops.entry("over the share of real training classes").or_default() += kept.len() - cap; kept.truncate(cap); }
    let mut pool = Pool::new(Config::new("", "").k_scope).with_known(all_ids.iter().map(|s| s.to_string()).collect());
    let mut worlds_with = BTreeSet::new();
    for (_, _, l, _, ti, to, wid) in &kept {
        let Some(mut c) = make(&lib, Src::Ei, l.clone(), vec![*ti], *to, None) else { *drops.entry("does not compile").or_default() += 1; continue };
        c.extra = Extra::Scopes(vec![Scope::default_for(*ti)]);
        c.family = Some(format!("world:{wid}"));
        if pool.add(&lib, c) { worlds_with.insert(wid.clone()); } else { *drops.entry("rejected by the builder").or_default() += 1; }
    }
    // criterion (ii) on the expert-iteration classes (criterion (i) is a filter above)
    let (ids, fws, fex) = pool_fill_hits((&starter, snap.as_deref()), &pool, &held, cfg.fill, cfg.threads);
    let n_fill = pool.drop_ids(&ids);
    let report = json!({
        "dropped_by_fill": {"rule": "criterion (ii): copy + fill of the class's template (each distinct member's constants first) verifies a held-out world", "classes": n_fill, "worlds": fws, "executions": fex},
        "rule": "programs verified on training worlds by the readout (arms as read), verified again on the world's shown and hidden pairs; training worlds whose rule is a held-out world's (overlap) or whose final rule's canonical template is a held-out final rule's are left out; classes the parent holds, held-out behaviour classes and held-out final rules' canonical templates dropped; at most per_world per world (shortest first, distinct classes); at most max_share of the parent's real training classes",
        "cfg": cfg, "readouts": readouts, "worlds_read": read_worlds, "training_worlds": tcases.len(), "training_worlds_left_out": excluded, "training_worlds_allowed": allowed.len(),
        "real_training_classes": n_real, "cap": cap, "kept": pool.classes.len(), "worlds_with_rows": worlds_with.len(), "dropped": drops,
    });
    let n = pool.classes.len();
    let part = st.derived_part(|d| write_pool_part(d, inputs.clone(), &lib, &starter, pool, report.clone(), seed ^ cfg.round as u64, "ei"))?;
    let v = st.commit(Some(parent), vec![part.clone()])?;
    Ok(json!({"parent": parent.name, "version": v.name, "sha256": v.sha256, "part": part, "classes": n, "report": report, "secs": t0.elapsed().as_secs_f64()}))
}

/// The parts of version `v` after its first `n` (the parts an encoder's builds do not name).
pub fn extra_parts(st: &Store, v: &Version, n: usize) -> Result<Vec<std::path::PathBuf>, String> {
    Ok(st.part_dirs(v)?.into_iter().skip(n).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_templates_sort_commutative_arguments() {
        let lib = Library::empty();
        let cn = Canon::new(&lib);
        let a = cn.text(&prefix::parse("(add 3 (mul h0 2))").unwrap()).unwrap();
        let b = cn.text(&prefix::parse("(add (mul 7 h0) 5)").unwrap()).unwrap();
        assert_eq!(a, b);
        let c = cn.text(&prefix::parse("(sub 3 (mul h0 2))").unwrap()).unwrap();
        let d = cn.text(&prefix::parse("(sub (mul h0 2) 3)").unwrap()).unwrap();
        assert_ne!(c, d);
    }

    #[test]
    fn holes_substitute_at_once() {
        let body = prefix::parse("(add h0 (mul h1 h0))").unwrap();
        let args = vec![prefix::parse("(neg h0)").unwrap(), prefix::parse("3").unwrap()];
        assert_eq!(prefix::to_prefix(&subst_holes(&body, &args)).unwrap(), "(add (neg h0) (mul 3 (neg h0)))");
        let s = subst_h0(&prefix::parse("(cat h0 h0)").unwrap(), &prefix::parse("(revs h0)").unwrap());
        assert_eq!(prefix::to_prefix(&s).unwrap(), "(cat (revs h0) (revs h0))");
    }

    /// A small store derived: the moves part holds classes out (as the trainer's table reads it),
    /// the composed part's classes are new to the parent and none is a held-out world's behaviour;
    /// both versions commit after the parent and verify.
    #[test]
    fn derived_store_moves_and_composes() {
        let root = std::env::temp_dir().join(format!("wm_derive_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let b0 = root.join("b0");
        let mut c = Config::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), b0.to_str().unwrap());
        c.exec_target = 3000;
        c.class_target = 400;
        c.t1_sets = 2;
        build::build(&c).unwrap();
        let st = Store::open(&root.join("store")).unwrap();
        st.ingest("starter", Path::new(&c.starter)).unwrap();
        let p0 = st.import_build(&b0).unwrap();
        let v1 = st.commit(None, vec![p0]).unwrap();
        let held = root.join("heldout.tsv");
        std::fs::write(&held, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\ngen/affine.src.3,1.s1000000\taffine\tsrc\tsource\t3,1\t1000000\theldout\ngen/mod.src.7.s1000001\tmod\tsrc\tsource\t7\t1000001\theldout\ngen/rev.src.~.s1000002\trev\tsrc\tsource\t~\t1000002\theldout\n").unwrap();
        let train = root.join("train.tsv");
        std::fs::write(&train, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\ngen/tri.src.3,1.s5\ttri\tsrc\tsource\t3,1\t5\ttrain\n").unwrap();
        let cc = ComposeCfg { target: 40, seed: 3, part_tokens: 60, comp_tokens: 120, max_draws: 20_000 };
        let fill = FillCfg { budget: 64, lossy_only: false, ..Default::default() };
        let j = derive_v006(&st, &v1, held.to_str().unwrap(), train.to_str().unwrap(), 9, fill, 2, &cc).unwrap();
        assert_eq!((j["full"]["version"].as_str(), j["ablation_without_composed"]["version"].as_str()), (Some("v002"), Some("v003")));
        let full = st.load("v002").unwrap();
        assert_eq!(full.parts.len(), 3);
        assert_eq!(st.load("v003").unwrap().parts.len(), 2);
        assert!(st.verify("v002").is_ok() && st.verify("v003").is_ok());
        let mut t = Table::new(160);
        for (i, d) in st.part_dirs(&full).unwrap().iter().enumerate() { t.add(&Manifest::open(d).unwrap(), i as u16).unwrap(); }
        eprintln!("{}", serde_json::to_string(&json!({"moves": j["moves"]["moved_by"], "composed": j["composed"]["operator_mix_made"], "dropped": j["composed"]["dropped"], "components": j["composed"]["components"]})).unwrap());
        let vc = version_classes(&st, &full).unwrap();
        let before: HashMap<String, bool> = version_classes(&st, &v1).unwrap().into_iter().map(|c| (c.id, c.heldout)).collect();
        let n_moved = j["moves"]["moved"].as_u64().unwrap() as usize;
        // criterion (ii) also read the composed classes: dropped ones are counted, none is left verifying
        assert!(j["composed"]["dropped_by_fill"]["classes"].is_u64());
        let now_held = vc.iter().filter(|c| before.get(&c.id) == Some(&false) && c.heldout).count();
        assert_eq!(now_held, n_moved);
        for c in vc.iter().filter(|c| before.get(&c.id) == Some(&false) && c.heldout) {
            assert!(t.heldout[t.class_index(&c.id).unwrap() as usize], "a moved class is held out in the table");
        }
        let held_ids = build::heldout_class_ids(held.to_str().unwrap()).unwrap();
        let composed: Vec<&VClass> = vc.iter().filter(|c| c.source == "composed").collect();
        assert!(!composed.is_empty(), "{}", j["composed"]);
        assert!(composed.iter().all(|c| !before.contains_key(&c.id) && !held_ids.contains(&c.id)));
        assert_eq!(j["composed"]["classes"].as_u64().unwrap() as usize, composed.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A class with a held-out final rule's canonical template moves by (i); a class whose program
    /// verifies a held-out world as it is moves by (ii), with every class of its template group.
    #[test]
    fn moves_by_template_and_by_fill() {
        let starter = format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR"));
        let lib = Library::load(&starter, None).unwrap();
        let root = std::env::temp_dir().join(format!("wm_moves_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let held = root.join("heldout.tsv");
        std::fs::write(&held, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\ngen/affine.src.3,1.s1000000\taffine\tsrc\tsource\t3,1\t1000000\theldout\ngen/affine.src.4,0.s1000001\taffine\tsrc\tsource\t4,0\t1000001\theldout\n").unwrap();
        let train = root.join("train.tsv");
        std::fs::write(&train, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\n").unwrap();
        let cn = Canon::new(&lib);
        let (ws, _) = held_worlds(held.to_str().unwrap(), train.to_str().unwrap(), 9, &cn).unwrap();
        assert_eq!(ws.len(), 2);
        let vc = |id: &str, p: &str| VClass { id: id.into(), program: p.into(), sig: vec!["int".into()], ret: "int".into(), source: "random".into(), families: vec![], heldout: false };
        let classes = vec![vc("a", "(add 9 (mul h0 5))"), vc("b", "(mul h0 4)"), vc("c", "(mul h0 11)"), vc("d", "(sub h0 3)")];
        let mv = moves(&lib, (&starter, None), &classes, &ws, FillCfg { budget: 64, lossy_only: false, ..Default::default() }, 2);
        assert!(mv.moved["a"].0, "the affine template");
        assert!(mv.moved["b"].1 && mv.moved["c"].1, "(mul h0 4) is affine 4,0; its template group moves");
        assert!(!mv.moved.contains_key("d"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn families_of_classes() {
        let f = class_fams(&["world:gen/affine+rev.src.3,2_~.s5".to_string(), "world:given/tri.3,4".to_string(), "fam:t_s0001".to_string()]);
        assert!(f.contains(&Fam::Affine) && f.contains(&Fam::Rev) && f.contains(&Fam::Tri) && f.len() == 3);
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// The moves' cost on a sample of a real store's classes (`NOETIC_WM_STORE`, `NOETIC_WM_HELD`,
    /// `NOETIC_WM_TRAIN`); ignored by default.
    #[test]
    #[ignore]
    fn moves_cost_sample() {
        let st = Store::open(Path::new(&std::env::var("NOETIC_WM_STORE").unwrap())).unwrap();
        let v = st.load("v005").unwrap();
        let (lib, starter, snap) = parent_library(&st, &v).unwrap();
        let cn = Canon::new(&lib);
        let (ws, _) = held_worlds(&std::env::var("NOETIC_WM_HELD").unwrap(), &std::env::var("NOETIC_WM_TRAIN").unwrap(), 20261107, &cn).unwrap();
        let all = version_classes(&st, &v).unwrap();
        let n: usize = std::env::var("NOETIC_WM_SAMPLE").ok().and_then(|x| x.parse().ok()).unwrap_or(2000);
        let step = (all.len() / n).max(1);
        let sample: Vec<VClass> = all.iter().step_by(step).cloned().collect();
        let t = std::time::Instant::now();
        let mv = moves(&lib, (&starter, snap.as_deref()), &sample, &ws, FillCfg { budget: 256, lossy_only: false, ..Default::default() }, 4);
        eprintln!("classes {} of {} sampled {}, groups {}, moved {}, executions {}, secs {:.1}", sample.len(), all.len(), step, mv.report["template_groups"], mv.moved.len(), mv.report["executions_fill_check"], t.elapsed().as_secs_f64());
    }
}
