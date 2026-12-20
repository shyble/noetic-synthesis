//! The M2 solve and run sequence (phase 4): `m2_solve.solve`, `m2_run.run_sequence` and the recorded runs'
//! driver (`H4/det.py`, vendored at scripts/rustdisc/oracle/det.py: `seq` and `trace` modes, arms on, off, v1),
//! over `m2` (the deciding layer), `percept` and `worlds` (perception, pool, harness), `store`, `provisional`
//! and `abstraction` (library, design S ledger, admission). Clock values (`wall`, `cpu`, `final_cpu`, `peak_mb`,
//! the session id, `firsts` CPU) are not reproduced: they are written as in Python's form but are not compared.

use std::collections::HashMap;

use super::abstraction::Admitter;
use super::library::Library;
use super::lit::Lit;
use super::m2::{self, b, f, i, jd, jl, opt_s, s, Cfg, Ctx, Loop, Probing, Stats};
use super::percept::{self, Schema};
use super::provisional;
use super::pyj::J;
use super::pyrt::Random;
use super::role::LibState;
use super::search::World;
use super::store::{self, Lib};
use super::worlds::{Harness, Info, Probe};

pub type R<T> = Result<T, String>;

// ============================================================================================ world facts
fn is_word(c: char) -> bool { c.is_alphanumeric() || c == '_' }

const NOISE_WORDS: [&str; 16] = ["nois", "imperfect", "random", "vary", "varies", "slightly off", "approximat", "error", "unreliable",
                                 "fluctuat", "jitter", "inexact", "imprecise", "uncertain", "wobbl", "drift"];

/// `NOISE_CUE.search(brief)` (`\b(...)` with re.I).
pub fn noise_cue(brief: &str) -> bool {
    let low: Vec<char> = brief.chars().flat_map(|c| c.to_lowercase()).collect();
    let orig: Vec<char> = brief.chars().collect();
    if low.len() != orig.len() { return NOISE_WORDS.iter().any(|w| brief.to_lowercase().contains(w)); }
    for k in 0..low.len() {
        if k > 0 && is_word(orig[k - 1]) { continue; }
        if !is_word(orig[k]) { continue; }
        for w in NOISE_WORDS {
            let wc: Vec<char> = w.chars().collect();
            if low.len() >= k + wc.len() && low[k..k + wc.len()] == wc[..] { return true; }
        }
    }
    false
}

/// `sorted({int(v) for v in re.findall(r"(?<![\w.-])(-?\d+)(?!\w|\.\d)", brief) if abs(int(v)) <= 1000})`.
pub fn brief_nums(brief: &str) -> Vec<i64> {
    let c: Vec<char> = brief.chars().collect();
    let mut out: Vec<i64> = Vec::new();
    let mut k = 0;
    while k < c.len() {
        let before_ok = k == 0 || !(is_word(c[k - 1]) || c[k - 1] == '.' || c[k - 1] == '-');
        let start = k;
        let mut j = k;
        if c[j] == '-' { j += 1; }
        let d0 = j;
        while j < c.len() && c[j].is_ascii_digit() { j += 1; }
        if before_ok && j > d0 {
            let after_ok = !(j < c.len() && (is_word(c[j]) || (c[j] == '.' && j + 1 < c.len() && c[j + 1].is_ascii_digit())));
            if after_ok {
                let t: String = c[start..j].iter().collect();
                if let Ok(v) = t.parse::<i64>() { if v.abs() <= 1000 && !out.contains(&v) { out.push(v); } }
                k = j;
                continue;
            }
        }
        k += 1;
    }
    out.sort();
    out
}

fn make_world(schema: &Schema, brief: &str, pool: Vec<Lit>) -> World {
    World { obs: vec![], pool, brief: brief.to_string(), noise_cue: noise_cue(brief), brief_nums: brief_nums(brief),
            str_multi_vocab: schema.str_multi_vocab(), schema_acts: schema.schema_acts(), schema_is_list: schema.schema_is_list(),
            schema_is_seq: schema.is_seq(), m2: true }
}

fn refresh_facts(w: &mut World, schema: &Schema) {
    w.str_multi_vocab = schema.str_multi_vocab();
    w.schema_acts = schema.schema_acts();
    w.schema_is_list = schema.schema_is_list();
    w.schema_is_seq = schema.is_seq();
}

// ============================================================================================ the probing side
/// What the comparison reads per probe (as the dumper records it).
pub struct ProbeRec { pub input: Lit, pub result: (String, J), pub rng: Option<String>, pub eig: Vec<String>, pub mi: Vec<String> }

pub struct Side<'h> {
    pub h: &'h mut Harness,
    pub schema: Schema,
    pub rng: Random,
    pub pool_made: bool,
    pub probes: Vec<ProbeRec>,
}

impl Probing for Side<'_> {
    fn do_probe(&mut self, ctx: &mut Ctx, w: &mut World, used: &mut usize, x: &Lit) -> Option<bool> {
        let r = self.h.probe(x);
        let (ev, mi) = m2::take_decision_values();
        let res = match &r { Probe::Ok(y) => J::from_lit(y), Probe::Invalid(m) | Probe::Budget(m) | Probe::Error(m) => s(m) };
        self.probes.push(ProbeRec { input: x.clone(), result: (r.tag().to_string(), res), rng: self.pool_made.then(|| self.rng.digest()), eig: ev, mi });
        let xs = m2::dumps_lit(x);
        match r {
            Probe::Invalid(msg) => {
                let _ = percept::learn_refusal(&mut self.schema, x, &msg);
                refresh_facts(w, &self.schema);
                let k = percept::key(x);
                w.pool.retain(|p| percept::key(p) != k);
                ctx.log.push(format!("probe {xs} refused (free)"));
                Some(false)
            }
            Probe::Ok(y) => {
                *used += 1;
                let ys = super::driver::prefix(&J::from_lit(&y).dumps(), 120);
                w.obs.push((x.clone(), y));
                ctx.log.push(format!("probe {xs} -> {ys}"));
                Some(true)
            }
            other => {
                let m = match &other { Probe::Budget(m) | Probe::Error(m) => m.clone(), _ => String::new() };
                ctx.log.push(format!("probe {xs}: {} {}", other.tag(), super::driver::prefix(&m, 80)));
                None
            }
        }
    }
    fn first_probe(&mut self, examples: &[Lit]) -> Option<Lit> { self.schema.first_probe(examples).ok().flatten() }
    fn rng(&mut self) -> &mut Random { &mut self.rng }
    fn digest(&mut self) -> String { self.rng.digest() }
}

// ============================================================================================ the solve
pub struct Solved {
    pub rec: J,
    pub sol: J,
    pub log: Vec<String>,
    pub probes: Vec<ProbeRec>,
    pub perception: J,
    pub pool: Vec<Lit>,
    pub rng_after_pool: String,
    pub rng_end: String,
    pub h7: Vec<J>,
    /// Case H7 invariant counter of this solve (out-of-harvest constants priced below the cheapest harvested one).
    pub h7_below: i64,
    pub rounds: Vec<J>,
    /// Plan A3: the proposal stage's summary (null when the stage is off).
    pub llm: J,
    /// Plan A4: the provenance of the answer's program (world, round, source, proposal key); null without one.
    pub found: J,
}

/// `Hyp::src` as the provenance's source: role, machine and carried programs count as enumerated.
pub fn src_name(src: u8) -> &'static str {
    let (e, l) = (src & super::propose::SRC_ENUM != 0, src & super::propose::SRC_LLM != 0);
    match (e, l) { (true, true) => "both", (false, true) => "llm", _ => "enum" }
}

fn session_id(path: &str) -> String {
    let stem = std::path::Path::new(path).file_stem().and_then(|x| x.to_str()).unwrap_or("").to_string();
    format!("rust-{stem}")
}

/// `m2_solve.solve(world_path, lib, cfg, world_id)`.
pub fn solve(world_path: &str, lib: Option<&Lib>, cfg: &Cfg, world_id: &str) -> R<Solved> {
    let lib_np;
    let lib = match lib {
        Some(l) if !cfg.provisional && !cfg.v1 => { lib_np = l.without_provisional()?; Some(lib_np.as_ref().unwrap_or(l)) }
        o => o,
    };
    let mut h = Harness::new(false);
    let info: Info = h.start(world_path)?;
    let size_j = lib.map(|l| l.size());
    let mut log = vec![format!("session {}: {}; budget {}; library {}", info.sid, info.title, info.budget, size_j.as_ref().map_or("off".to_string(), J::repr))];
    let mut buffered: Vec<(Lit, Lit)> = Vec::new();
    let mut used = 0usize;
    let (schema, template, examples) = {
        let mut obs = |x: Lit, y: Lit| { used += 1; buffered.push((x, y)); };
        percept::perceive(&info, &mut h, &mut log, &mut obs)
    };
    let perception = jd(vec![("class", s(schema.class_name())), ("describe", s(&schema.describe())), ("t_class", s(template.class_name())),
                             ("examples", jl(examples.iter().map(J::from_lit).collect()))]);
    log.push(format!("schema: {}", schema.describe()));
    let mut rng = Random::new(cfg.seed);
    let mut pool = percept::make_pool(&schema, &template, &examples, &mut rng, 48);
    let rng_after_pool = rng.digest();
    let lits = percept::literal_examples(&info);
    if pool.is_empty() && !lits.is_empty() {
        pool = lits.clone();
        log.push("perception: no candidate inputs from the reader; probing the literal examples".into());
    }
    let mut w = make_world(&schema, &info.brief, pool.clone());
    for (x, y) in buffered { w.obs.push((x, y)); }
    let budget_n = info.budget as usize;
    // the installed library (or the frozen POC language)
    let (ilib, st, by_token, tokens, base_tokens, has_lib) = match lib {
        Some(l) => {
            let (il, st) = l.install()?;
            let order = l.ordered_func_tokens()?;
            let bt = l.by_token();
            let by: HashMap<String, J> = order.iter().map(|t| (t.clone(), bt[t].clone())).collect();
            let base: Vec<String> = l.base.entries.borrow().iter().filter_map(|e| store::gs(e, "token").map(str::to_string)).collect();
            (il, st, by, order, base, true)
        }
        None => (Library::empty(), LibState { tokens: vec![], weights: HashMap::new(), roles: HashMap::new(), corpus: vec![], machines: vec![], role_tokens: None }, HashMap::new(), vec![], vec![], false),
    };
    let lang = Ctx::lang_of(&ilib, &st);
    let mut ctx = Ctx::new(&ilib, &st, &lang, by_token, tokens, base_tokens, has_lib, cfg.clone());
    ctx.log = log;
    let mut rec = jd(vec![("world", s(world_id)), ("seed", i(cfg.seed)), ("schema", s(&super::driver::prefix(&schema.describe(), 120))), ("pool", i(pool.len() as i64)),
                          ("library_hash", match lib { Some(l) => s(&l.hash()?), None => s("off") }),
                          ("library_size", size_j.unwrap_or_else(|| jd(vec![("base", i(0)), ("learned", i(0))])))]);
    if super::trace2::active() {
        let lh = rec.get("library_hash").and_then(J::as_str).unwrap_or("off").to_string();
        super::trace2::begin_world(world_id, &lh, jd(vec![("seed", i(cfg.seed)), ("budget", i(budget_n as i64)), ("llm", b(cfg.llm.is_some()))]), &w.obs);
    }
    let mut side = Side { h: &mut h, schema, rng, pool_made: true, probes: vec![] };
    let mut lp = Loop { budget_n, used, view: false, stats: Stats::default(), examples: &examples, lits };
    if cfg.live {
        if let Err(e) = m2::live_loop(&mut ctx, &mut w, &mut lp, &mut side) {
            ctx.log.push(format!("probing stopped by an internal error: {e}"));
        } else if !cfg.v1 {
            let view = lp.view;
            m2::reuse_severity(&mut ctx, &mut w, view, &mut lp.stats, &mut lp.used, budget_n, &mut side);
        }
    } else {
        return Err("replay mode is not ported (no phase 4 target uses it)".into());
    }
    lp.stats.used = lp.used;
    lp.stats.budget = budget_n;
    lp.stats.last_round = None;
    let (tests, goal) = side.h.test();
    let kind = w.out_kind();
    rec.set("out_kind", s(kind.unwrap_or("None")));
    rec.set("probes", i(lp.used as i64));
    rec.set("budget", i(budget_n as i64));
    rec.set("has_goal", b(goal.is_some()));
    let ans = m2::program_answer(&mut ctx, &w, &tests, goal.is_some(), kind, &mut lp.stats);
    let found = match ans.as_ref().ok().and_then(|a| a.final_hyps.first()) {
        Some(h) => {
            let r = ctx.tree(h).py_repr();
            let src = src_name(h.src);
            let key = if src == "enum" { J::Null } else { ctx.llm_key.get(&r).map_or(J::Null, |k| s(k)) };
            jd(vec![("world", s(world_id)), ("round", ctx.first_round.get(&r).map_or(J::Null, |n| i(*n as i64))), ("source", s(src)), ("proposal_key", key)])
        }
        None => J::Null,
    };
    let (preds, conf, theory, extra, mut sol) = match ans {
        Ok(a) => (a.preds, a.conf, a.theory, a.extra, a.sol),
        Err(e) => {
            ctx.log.push(format!("answer by fallback after an internal error: {e}"));
            let preds: Vec<Lit> = tests.iter().map(|x| m2::fallback(&w, x)).collect();
            let n = tests.len();
            (preds, vec![0.02; n], "internal error; fallback guesses".to_string(), vec![("abstain", jl(vec![b(true); n]))], jd(vec![("verified", b(false))]))
        }
    };
    let res = side.h.answer(&super::driver::prefix(&theory, 1500), &preds, &conf, None);
    rec.set("score", s(&res.prediction_score));
    rec.set("correct", i(res.correct.iter().filter(|x| **x).count() as i64));
    rec.set("n_tests", i(res.correct.len() as i64));
    rec.set("brier", f(res.brier));
    rec.set("goal", match &res.goal { None => J::Null, Some((_, r)) => s(if *r { "REACHED" } else { "not reached" }) });
    rec.set("wall", J::Null);
    rec.set("cpu", J::Null);
    rec.set("preds", jl(preds.iter().map(J::from_lit).collect()));
    rec.set("conf", jl(conf.iter().map(|c| f(*c)).collect()));
    rec.set("per_test", jl(res.correct.iter().map(|x| b(*x)).collect()));
    rec.set("theory", s(&super::driver::prefix(&theory, 300)));
    rec.set("rounds", i(lp.stats.rounds));
    rec.set("session", s(&info.sid));
    rec.set("world_sha256", s(&side.h.world_sha256));
    for (k, v) in extra { rec.set(k, v); }
    rec.set("ceiling_hits", J::dict());
    rec.set("void", b(false));
    sol.set("world", s(world_id));
    sol.set("session", s(&info.sid));
    let mut log = std::mem::take(&mut ctx.log);
    log.push(res.text.trim().to_string());
    let rng_end = side.rng.digest();
    let probes = std::mem::take(&mut side.probes);
    let _ = session_id;
    Ok(Solved { rec, sol, log, probes, perception, pool, rng_after_pool, rng_end, h7: std::mem::take(&mut ctx.h7_log), h7_below: ctx.h7_below, rounds: std::mem::take(&mut ctx.rounds_rec),
              llm: ctx.llm.as_ref().map_or(J::Null, |l| l.summary()), found })
}

// ============================================================================================ provenance (A4)
fn learned_mut<'l>(lib: &'l mut Lib, tok: &str) -> Option<&'l mut J> {
    let i = lib.learned.iter().rposition(|e| e.get("token").and_then(J::as_str) == Some(tok))?;
    Some(&mut lib.learned[i])
}

/// Each admitted entry's `discovery` field: the solve's provenance (world, round, source, proposal key), the run index
/// and the tier it entered at. No decision and no hash reads it; an entry without it has unknown provenance.
fn stamp_found(lib: &mut Lib, toks: &[String], found: &J, run_index: i64, status: &str) {
    for t in toks {
        let Some(e) = learned_mut(lib, t) else { continue };
        let mut d = if found.is_null() { jd(vec![("world", J::Null), ("round", J::Null), ("source", J::Null), ("proposal_key", J::Null)]) } else { found.clone() };
        d.set("run_index", i(run_index));
        d.set("status", s(status));
        e.set("discovery", d);
    }
}

/// A promotion adds `discovery.promoted` (the world and run index of the promoting solve).
fn stamp_promoted(lib: &mut Lib, events: &[J], world: &str, run_index: i64) {
    for ev in events.iter().filter(|e| e.get("event").and_then(J::as_str) == Some("promoted")) {
        let Some(t) = ev.get("token").and_then(J::as_str).map(str::to_string) else { continue };
        let Some(e) = learned_mut(lib, &t) else { continue };
        e.setdefault("discovery", J::dict()).set("promoted", jd(vec![("world", s(world)), ("run_index", i(run_index))]));
    }
}

/// Trace v2: library events as steps (admit, promote, retire; other ledger events as `ledger`), each leading to the
/// state with the library hash after its batch.
fn tr_library(lib: &Lib, events: &[J], refused: Option<&J>) -> R<()> {
    if !super::trace2::active() { return Ok(()); }
    let Some(mut cur) = super::trace2::cur() else { return Ok(()) };
    let mut evs: Vec<J> = events.to_vec();
    if let Some(r) = refused.filter(|r| !r.is_null()) { evs.push(jd(vec![("event", s("admission refused")), ("why", r.clone())])); }
    if evs.is_empty() { return Ok(()); }
    let before = super::trace2::lib_hash();
    let after = lib.hash()?;
    for ev in evs {
        let kind = match ev.get("event").and_then(J::as_str) { Some("admitted" | "admission refused") => "admit", Some("promoted") => "promote", Some("removed") => "retire", _ => "ledger" };
        let mut a = ev.clone();
        a.set("library_hash_before", s(&before));
        a.set("library_hash_after", s(&after));
        let next = super::trace2::state_derived(None, cur, &[], Some(&after));
        super::trace2::step(kind, cur, a, next);
        super::trace2::set_cur(next);
        cur = next;
    }
    Ok(())
}

// ============================================================================================ the run sequence
/// `world_id(path)`: the path relative to the discovery directory, without ".py".
pub fn world_id(path: &str) -> String { path.strip_suffix(".py").unwrap_or(path).to_string() }

pub struct RunOut { pub rows: Vec<J>, pub solves: Vec<Solved>, pub lib: Option<Lib>, pub steps: Vec<J> }

/// `m2_run.run_sequence(worlds, arm, "starter", cfg)` as `det.py seq` runs it: `grows` for starter_growth, the
/// library continued from a snapshot when given.
pub fn run_sequence(worlds: &[String], grows: bool, mut lib: Lib, cfg: &Cfg, freeze: &J) -> R<RunOut> {
    let mut out = RunOut { rows: vec![], solves: vec![], lib: None, steps: vec![] };
    let arm = if grows { "starter_growth" } else { "starter" };
    for (ix, wp) in worlds.iter().enumerate() {
        let wid = world_id(wp);
        let (c0, v0) = store::closure_counts();
        let view = lib.view_excluding(&wid)?;
        let sv = solve(wp, Some(&view), cfg, &wid)?;
        let mut row = jd(vec![("phase", s("sequence")), ("tag", J::Null), ("arm", s(arm)), ("base", s("starter")), ("order", J::Null), ("index", i(ix as i64)), ("freeze", freeze.clone())]);
        if let J::Dict(d) = &sv.rec { for (k, v) in d { row.set(k.as_str().unwrap(), v.clone()); } }
        row.set("library_hash", s(&view.hash()?));
        row.set("library_size", view.size());
        row.set("admitted", jl(vec![]));
        let mut events: Vec<J> = vec![];
        if grows && !cfg.v1 {
            events = provisional::update(&mut lib, &sv.sol, &wid, ix as i64)?;
            stamp_promoted(&mut lib, &events, &wid, ix as i64);
            tr_library(&lib, &events, None)?;
            let events_j: Vec<J> = events.clone();
            out.steps.push(jd(vec![("event", s("update")), ("world", s(&wid)), ("result", jl(events_j)), ("after", lib.snapshot()?)]));
            row.set("provisional_events", jl(events.clone()));
        }
        let verified = sv.sol.get("verified").is_some_and(J::truthy);
        let prov_tier = sv.sol.get("tier").and_then(J::as_str) == Some("provisional");
        if grows && (verified || (!cfg.v1 && prov_tier)) {
            let meta = jd(vec![("world", s(&wid)), ("session", sv.rec.get("session").cloned().unwrap_or(J::Null)), ("run_index", i(ix as i64)),
                               ("library_hash", row.get("library_hash").unwrap().clone()), ("freeze", freeze.clone())]);
            let r = (|| -> R<()> {
                let mut adm = Admitter::new(&mut lib);
                let toks = adm.admit(&sv.sol, &meta, !verified && !cfg.v1)?;
                let refused = adm.refused.clone();
                drop(adm);
                stamp_found(&mut lib, &toks, &sv.found, ix as i64, if verified { "verified" } else { "provisional" });
                row.set("admitted", jl(toks.iter().map(|t| s(t)).collect()));
                if !cfg.v1 {
                    row.set("admitted_status", s(if verified { "verified" } else { "provisional" }));
                    if let Some(rf) = Some(refused.clone()).filter(|x| !x.is_null()) {
                        row.set("admission_refused", rf);
                        row.set("admitted_status", s("refused"));
                    }
                    let cap: Vec<J> = provisional::enforce_cap(&mut lib)?;
                    if super::trace2::active() {
                        let adm: Vec<J> = toks.iter().map(|t| jd(vec![("token", s(t)), ("event", s("admitted"))])).chain(cap.iter().cloned()).collect();
                        tr_library(&lib, &adm, Some(&refused))?;
                    }
                    events.extend(cap.into_iter());
                    row.set("provisional_events", jl(events.clone()));
                }
                Ok(())
            })();
            out.steps.push(jd(vec![("event", s("admit")), ("world", s(&wid)), ("result", row.get("admitted").cloned().unwrap()), ("error", r.as_ref().err().map_or(J::Null, |e| s(e))), ("after", lib.snapshot()?)]));
            if let Err(e) = r { row.set("admission_error", s(&e)); }
        }
        if grows && !cfg.v1 && events.iter().any(|ev| ev.get("event").and_then(J::as_str) == Some("promoted")) {
            Admitter::new(&mut lib).compress()?;
        }
        if !cfg.v1 {
            store::assert_closed(&lib, "world end")?;
            let (c1, v1) = store::closure_counts();
            row.set("closure_checks", i(c1 - c0));
            row.set("closure_violations", i(v1 - v0));
        }
        row.set("ceiling_hits", J::dict());
        row.set("void", b(false));
        row.set("library_hash_after", s(&lib.hash()?));
        row.set("library_size_after", lib.size());
        row.set("peak_mb", J::Null);
        out.rows.push(row);
        out.solves.push(sv);
    }
    out.lib = Some(lib);
    Ok(out)
}

/// `det.py` `trace` mode: one world on the world-excluded view of a snapshot, then S admission into a copy.
pub fn trace_one(world: &str, lib: &Lib, cfg: &Cfg) -> R<(J, Solved)> {
    let wid = world_id(world);
    let view = lib.view_excluding(&wid)?;
    let sv = solve(world, Some(&view), cfg, &wid)?;
    let mut rec = sv.rec.clone();
    rec.set("library_hash", s(&view.hash()?));
    let mut adm_j = vec![];
    let verified = sv.sol.get("verified").is_some_and(J::truthy);
    if sv.sol.get("tier").and_then(J::as_str) == Some("provisional") || verified {
        let mut lib2 = lib.copy();
        let meta = jd(vec![("world", s(&wid)), ("session", sv.rec.get("session").cloned().unwrap_or(J::Null)), ("run_index", i(0))]);
        let toks = Admitter::new(&mut lib2).admit(&sv.sol, &meta, !verified)?;
        let bt = lib2.by_token();
        for t in toks {
            let e = &bt[&t];
            adm_j.push(jd(vec![("token", s(&t)), ("status", e.get("status").cloned().unwrap_or(J::Null)), ("body", e.get("body").cloned().unwrap_or(J::Null))]));
        }
    }
    rec.set("admitted", jl(adm_j));
    rec.set("ceiling_hits", J::dict());
    rec.set("void", b(false));
    Ok((rec, sv))
}

pub fn cfg_for(arm: &str, seed: i64, l3: bool) -> Cfg {
    Cfg { seed, provisional: arm == "on", l3_carry: l3, v1: arm == "v1", ..Cfg::default() }
}

#[allow(unused)]
fn unused(_: f64) -> J { opt_s(None) }

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::store::loads_tree;

    #[test]
    fn provenance_is_stamped_and_kept() {
        let mut lib = Lib::empty_base();
        let tri = "('ite_i', ('eq_i', ('mod', ('var', 'x'), ('const', 3)), ('const', 0)), ('div', ('var', 'x'), ('const', 3)), ('add', ('var', 'x'), ('const', 4)))";
        let sol = jd(vec![("expr", loads_tree(&s(tri)).unwrap()), ("vtypes", jd(vec![("x", s("int"))])), ("shape", s("func")), ("out_type", s("int")), ("world", s("wA")),
                          ("inputs", jl((-5..25).map(i).collect()))]);
        let toks = Admitter::new(&mut lib).admit(&sol, &jd(vec![("world", s("wA")), ("run_index", i(0))]), true).unwrap();
        assert_eq!(toks.len(), 1);
        let h0 = lib.hash().unwrap();
        let found = jd(vec![("world", s("wA")), ("round", i(3)), ("source", s("both")), ("proposal_key", s("k1"))]);
        stamp_found(&mut lib, &toks, &found, 0, "provisional");
        stamp_promoted(&mut lib, &[jd(vec![("token", s(&toks[0])), ("event", s("promoted"))])], "wB", 1);
        assert_eq!(lib.hash().unwrap(), h0, "the provenance is outside the hash");
        let d = lib.learned[0].get("discovery").unwrap().clone();
        assert_eq!(d.get("source").and_then(J::as_str), Some("both"));
        assert_eq!(d.get("proposal_key").and_then(J::as_str), Some("k1"));
        assert_eq!(d.get("round").and_then(J::as_i64), Some(3));
        assert_eq!(d.get("status").and_then(J::as_str), Some("provisional"));
        assert_eq!(d.get("promoted").and_then(|p| p.get("world")).and_then(J::as_str), Some("wB"));
        // saved and loaded, the field stays; an entry saved without it loads with it absent (unknown)
        let mut l2 = lib.fresh();
        l2.load_snapshot(&lib.snapshot().unwrap(), true).unwrap();
        assert_eq!(l2.learned[0].get("discovery"), Some(&d));
        let mut old = lib.snapshot().unwrap();
        if let Some(J::List(v)) = old.get_mut("learned") { v[0].pop("discovery"); }
        let mut l3 = lib.fresh();
        l3.load_snapshot(&old, true).unwrap();
        assert!(l3.learned[0].get("discovery").is_none());
        assert_eq!(l3.hash().unwrap(), h0);
        assert_eq!((src_name(1), src_name(2), src_name(3)), ("enum", "llm", "both"));
    }
}
