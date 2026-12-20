//! Trace v2 of the discovery search: the discovery history (plan A, A6; the format is described in
//! the design notes in this repository). It extends the phase 4 trace (`trace`) with the
//! decision history of each world run: an ordered list of steps (state, action, next state) and the executions
//! of the program the run would admit. Off by default: a driver opens it when `NOETIC_DISC_TRACE2=<path>`
//! names a file (`open_from_env`), or a caller opens it with `open(path)`. Writing reads the search's
//! hypotheses, probes and library events only; no decision reads the sink, so records are identical with the
//! switch on and off.
//!
//! JSON lines, one object per line, each with a kind `t`: `header` (format and version), `world` (a solve
//! begins), `state`, `step` and `exec`. A state is written once and named by its id; a step names its state
//! and its next state by id. A state either carries its hypotheses in full or derives them from an earlier
//! state (`from`, minus the indices in `drop`); `read` resolves both into full states.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::Write;

use super::lit::Lit;
use super::pyj::J;
use super::pyrt::Random;

pub const FORMAT: &str = "noetic-disc-trace";
/// Version 3 stores each distinct hypothesis once per world (`hyp` lines); `read` also reads version 2.
pub const VERSION: i64 = 3;
pub const ENV: &str = "NOETIC_DISC_TRACE2";
/// Generated inputs per executed program, and the generator's base seed.
pub const N_GEN: usize = 16;
pub const GEN_SEED: i64 = 20261028;

struct Sink {
    w: std::io::BufWriter<std::fs::File>,
    world: String,
    lib_hash: String,
    next_id: i64,
    step: i64,
    cur: Option<i64>,
    /// Hypothesis count of each state written (a refutation's indices must name the right list).
    n_hyps: HashMap<i64, usize>,
    /// The observations of the last state written (a library state keeps them).
    last_obs: J,
    /// Behaviour classes already executed (signature and outputs on the generated inputs).
    seen_beh: HashSet<String>,
    /// Hypotheses written in this world (`hyp_key`).
    seen_hyp: HashSet<String>,
}

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

fn line(k: &mut Sink, j: &J) {
    let mut t = j.dumps();
    t.push('\n');
    k.w.write_all(t.as_bytes()).expect("trace v2 write");
}

fn jd(kv: Vec<(&str, J)>) -> J { J::Dict(kv.into_iter().map(|(k, v)| (J::str(k), v)).collect()) }

/// A float for the file (non-finite values as null).
pub fn num(x: f64) -> J { if x.is_finite() { J::Float(x) } else { J::Null } }

/// Open the trace file (truncating it) and write the header.
pub fn open(path: &str) -> std::io::Result<()> {
    let w = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut k = Sink { w, world: String::new(), lib_hash: String::new(), next_id: 0, step: 0, cur: None, n_hyps: HashMap::new(), last_obs: J::List(vec![]), seen_beh: HashSet::new(), seen_hyp: HashSet::new() };
    line(&mut k, &jd(vec![("t", J::str("header")), ("format", J::str(FORMAT)), ("version", J::Int(VERSION)), ("n_gen", J::Int(N_GEN as i64)), ("gen_seed", J::Int(GEN_SEED))]));
    SINK.with(|s| *s.borrow_mut() = Some(k));
    Ok(())
}

/// Open the sink named by `NOETIC_DISC_TRACE2`, if set.
pub fn open_from_env() -> std::io::Result<bool> {
    match std::env::var(ENV) {
        Ok(p) if !p.is_empty() => open(&p).map(|_| true),
        _ => Ok(false),
    }
}

pub fn close() {
    SINK.with(|s| if let Some(mut k) = s.borrow_mut().take() { let _ = k.w.flush(); });
}

pub fn active() -> bool { SINK.with(|s| s.borrow().is_some()) }

fn with<T>(f: impl FnOnce(&mut Sink) -> T) -> Option<T> { SINK.with(|s| s.borrow_mut().as_mut().map(f)) }

/// The state the next action starts from.
pub fn cur() -> Option<i64> { with(|k| k.cur).flatten() }
pub fn set_cur(id: i64) { with(|k| k.cur = Some(id)); }
pub fn n_hyps(id: i64) -> Option<usize> { with(|k| k.n_hyps.get(&id).copied()).flatten() }
pub fn lib_hash() -> String { with(|k| k.lib_hash.clone()).unwrap_or_default() }
/// The library hash the next library step starts from (a driver that admits onto a later library than the solve's).
pub fn set_lib_hash(h: &str) { with(|k| k.lib_hash = h.to_string()); }

/// A solve begins: the world line and its initial state (the observations perception made, no hypotheses).
pub fn begin_world(world: &str, library_hash: &str, info: J, obs: &[(Lit, Lit)]) {
    let Some(()) = with(|k| {
        k.world = world.to_string();
        k.lib_hash = library_hash.to_string();
        k.step = 0;
        k.seen_hyp.clear();
        let mut j = jd(vec![("t", J::str("world")), ("world", J::str(world)), ("library_hash", J::str(library_hash))]);
        if let J::Dict(d) = info { for (a, b) in d { if let Some(a) = a.as_str() { j.set(a, b); } } }
        line(k, &j);
    }) else { return };
    let s0 = state_full(obs, &[], 0, None, vec![]);
    set_cur(s0);
}

pub fn obs_j(obs: &[(Lit, Lit)]) -> J { J::List(obs.iter().map(|(x, y)| J::List(vec![J::from_lit(x), J::from_lit(y)])).collect()) }

/// A state with its hypotheses in full: the contexts their values are on (the first `nobs` observed), the
/// outside-the-language mass, and one record per hypothesis.
pub fn state_full(obs: &[(Lit, Lit)], contexts: &[Lit], nobs: usize, p_out: Option<f64>, hyps: Vec<J>) -> i64 {
    with(|k| {
        let id = k.next_id;
        k.next_id += 1;
        k.n_hyps.insert(id, hyps.len());
        k.last_obs = obs_j(obs);
        let hyps: Vec<J> = hyps.into_iter().map(|h| intern_hyp(k, h)).collect();
        let j = jd(vec![("t", J::str("state")), ("id", J::Int(id)), ("world", J::str(&k.world)), ("library_hash", J::str(&k.lib_hash)), ("obs", k.last_obs.clone()),
                        ("contexts", J::List(contexts.iter().map(J::from_lit).collect())), ("nobs", J::Int(nobs as i64)), ("p_out", p_out.map_or(J::Null, num)), ("hyps", J::List(hyps))]);
        line(k, &j);
        id
    }).unwrap_or(-1)
}

/// The key of a hypothesis's program: sha256 of its prefix text (of its tree when it has none), 16 hex digits.
pub fn hyp_key(prefix: Option<&str>, tree: &str) -> String {
    use sha2::Digest;
    let t = match prefix { Some(p) => format!("p:{p}"), None => format!("t:{tree}") };
    sha2::Sha256::digest(t.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// A state's hypothesis as written: its program (prefix and tree) goes once per world into a `hyp` line, and the
/// state keeps the key `h` with what varies (bits, weight, source, shape, values, distributions).
fn intern_hyp(k: &mut Sink, h: J) -> J {
    let J::Dict(d) = h else { return h };
    let prefix = d.iter().find(|(a, _)| a.as_str() == Some("prefix")).map(|x| x.1.clone()).unwrap_or(J::Null);
    let tree = d.iter().find(|(a, _)| a.as_str() == Some("tree")).map(|x| x.1.clone()).unwrap_or(J::Null);
    let key = hyp_key(prefix.as_str(), tree.as_str().unwrap_or(""));
    if k.seen_hyp.insert(key.clone()) {
        let j = jd(vec![("t", J::str("hyp")), ("world", J::str(&k.world)), ("h", J::str(&key)), ("prefix", prefix), ("tree", tree)]);
        line(k, &j);
    }
    let mut out = vec![(J::str("h"), J::str(&key))];
    out.extend(d.into_iter().filter(|(a, _)| !matches!(a.as_str(), Some("prefix" | "tree"))));
    J::Dict(out)
}

/// A state's hypothesis as the reader gives it: the `hyp` line's prefix and tree back in place of `h`.
fn resolve_hyp(progs: &HashMap<(String, String), (J, J)>, world: &str, h: &J) -> Result<J, String> {
    let Some(key) = h.get("h").and_then(J::as_str) else { return Ok(h.clone()) };
    let (p, t) = progs.get(&(world.to_string(), key.to_string())).ok_or_else(|| format!("unknown hypothesis {key}"))?;
    let J::Dict(d) = h else { unreachable!() };
    let mut out = vec![(J::str("prefix"), p.clone()), (J::str("tree"), t.clone())];
    out.extend(d.iter().filter(|(a, _)| a.as_str() != Some("h")).cloned());
    Ok(J::Dict(out))
}

/// A state whose hypotheses are those of `from` without the indices in `drop` (same contexts and outside
/// mass); `obs` None keeps the last state's observations, `library_hash` replaces the current one when given.
pub fn state_derived(obs: Option<&[(Lit, Lit)]>, from: i64, drop: &[usize], library_hash: Option<&str>) -> i64 {
    with(|k| {
        if let Some(h) = library_hash { k.lib_hash = h.to_string(); }
        let id = k.next_id;
        k.next_id += 1;
        let n = k.n_hyps.get(&from).copied().unwrap_or(0);
        k.n_hyps.insert(id, n.saturating_sub(drop.len()));
        if let Some(o) = obs { k.last_obs = obs_j(o); }
        let j = jd(vec![("t", J::str("state")), ("id", J::Int(id)), ("world", J::str(&k.world)), ("library_hash", J::str(&k.lib_hash)), ("obs", k.last_obs.clone()),
                        ("from", J::Int(from)), ("drop", J::List(drop.iter().map(|&i| J::Int(i as i64)).collect()))]);
        line(k, &j);
        id
    }).unwrap_or(-1)
}

/// One step: the action of `kind` taken in `state`, leading to `next`.
pub fn step(kind: &str, state: i64, action: J, next: i64) {
    with(|k| {
        let i = k.step;
        k.step += 1;
        let j = jd(vec![("t", J::str("step")), ("world", J::str(&k.world)), ("i", J::Int(i)), ("kind", J::str(kind)), ("state", J::Int(state)), ("next", J::Int(next)), ("action", action)]);
        line(k, &j);
    });
}

/// Whether a behaviour class is new to this file (and mark it seen).
pub fn new_behaviour(key: &str) -> bool { with(|k| k.seen_beh.insert(key.to_string())).unwrap_or(false) }

/// The executions of one program: its rows on the world's inputs and on the generated inputs.
pub fn exec(program: Option<&str>, tree: &str, status: &str, sig: &str, world_rows: Vec<(J, J)>, gen_rows: Vec<(J, J)>) {
    with(|k| {
        let rows = |v: Vec<(J, J)>| J::List(v.into_iter().map(|(x, y)| J::List(vec![x, y])).collect());
        let j = jd(vec![("t", J::str("exec")), ("world", J::str(&k.world)), ("program", program.map_or(J::Null, J::str)), ("tree", J::str(tree)), ("status", J::str(status)),
                        ("sig", J::str(sig)), ("world_rows", rows(world_rows)), ("gen_rows", rows(gen_rows))]);
        line(k, &j);
    });
}

// ------------------------------------------------------------------ generated inputs
/// The shape of an input, as the generator's key: equal shapes get the same generated inputs.
pub fn shape_sig(x: &Lit) -> String {
    match x {
        Lit::None => "n".into(),
        Lit::Bool(_) => "b".into(),
        Lit::Int(_) => "i".into(),
        Lit::Str(s) => if s.contains(' ') { "w".into() } else { "s".into() },
        Lit::List(v) => format!("[{}]", v.first().map_or("i".to_string(), shape_sig)),
        Lit::Tuple(v) => format!("({})", v.iter().map(shape_sig).collect::<Vec<_>>().join(",")),
        Lit::Dict(d) => format!("{{{}}}", d.iter().map(|(a, b)| format!("{}:{}", a.py_repr(), shape_sig(b))).collect::<Vec<_>>().join(",")),
    }
}

fn fnv(s: &str) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x0100_0000_01b3); }
    (h >> 2) as i64
}

fn word(r: &mut Random) -> String {
    let n = r.randint(1, 7).unwrap() as usize;
    (0..n).map(|_| (b'a' + r.randbelow(26) as u8) as char).collect()
}

fn gen1(t: &Lit, r: &mut Random) -> Lit {
    match t {
        Lit::None => Lit::None,
        Lit::Bool(_) => Lit::Bool(r.randbelow(2) == 1),
        Lit::Int(_) => Lit::Int(r.randint(-10, 100).unwrap()),
        Lit::Str(s) if s.contains(' ') => { let n = r.randint(1, 3).unwrap(); Lit::Str((0..n).map(|_| word(r)).collect::<Vec<_>>().join(" ")) }
        Lit::Str(_) => Lit::Str(word(r)),
        Lit::List(v) => {
            let el = v.first().cloned().unwrap_or(Lit::Int(0));
            let n = r.randint(0, 6).unwrap();
            Lit::List((0..n).map(|_| gen1(&el, r)).collect())
        }
        Lit::Tuple(v) => Lit::Tuple(v.iter().map(|x| gen1(x, r)).collect()),
        Lit::Dict(d) => Lit::Dict(d.iter().map(|(a, b)| (a.clone(), gen1(b, r))).collect()),
    }
}

/// `N_GEN` distinct inputs shaped like `template` (ints in -10..=100, lowercase words of 1 to 7 letters, lists
/// of 0 to 6 elements), from a generator seeded by the shape: the same shape always gives the same inputs.
pub fn gen_inputs(template: &Lit) -> Vec<Lit> {
    let sig = shape_sig(template);
    let mut r = Random::new(GEN_SEED ^ fnv(&sig));
    let mut out: Vec<Lit> = Vec::new();
    for _ in 0..N_GEN * 4 {
        if out.len() >= N_GEN { break; }
        let x = gen1(template, &mut r);
        if !out.contains(&x) { out.push(x); }
    }
    out
}

// ------------------------------------------------------------------ reader (tools and tests)
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub id: i64,
    pub world: String,
    pub library_hash: String,
    /// (input, output) pairs in order.
    pub obs: Vec<(J, J)>,
    pub contexts: Vec<J>,
    pub nobs: usize,
    pub p_out: Option<f64>,
    /// One record per live hypothesis: `prefix`, `tree`, `bits`, `w`, `source`, `shape`, `vals` (and `dist`).
    pub hyps: Vec<J>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step { pub world: String, pub i: i64, pub kind: String, pub state: i64, pub next: i64, pub action: J }

#[derive(Debug, Clone, PartialEq)]
pub struct Exec { pub world: String, pub program: Option<String>, pub tree: String, pub status: String, pub origin: String, pub input: J, pub output: J }

#[derive(Debug)]
pub struct Run {
    pub header: J,
    pub worlds: Vec<J>,
    /// Every state, resolved, by id (ids are 0, 1, ... in file order).
    pub states: Vec<State>,
    pub steps: Vec<Step>,
    pub execs: Vec<Exec>,
}

impl Run {
    pub fn state(&self, id: i64) -> Option<&State> { usize::try_from(id).ok().and_then(|i| self.states.get(i)) }
}

fn pairs(j: Option<&J>) -> Vec<(J, J)> {
    j.and_then(J::items).unwrap_or(&[]).iter().map(|p| { let v = p.items().unwrap_or(&[]); (v.first().cloned().unwrap_or(J::Null), v.get(1).cloned().unwrap_or(J::Null)) }).collect()
}

pub fn read(path: &str) -> Result<Run, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut run = Run { header: J::Null, worlds: vec![], states: vec![], steps: vec![], execs: vec![] };
    let mut progs: HashMap<(String, String), (J, J)> = HashMap::new();
    for (n, l) in text.lines().enumerate() {
        if l.is_empty() { continue; }
        let j = J::loads(l).map_err(|e| format!("line {}: {e}", n + 1))?;
        let gs = |k: &str| j.get(k).and_then(J::as_str).unwrap_or("").to_string();
        let gi = |k: &str| j.get(k).and_then(J::as_i64).ok_or_else(|| format!("line {}: no {k}", n + 1));
        match j.get("t").and_then(J::as_str) {
            Some("header") => {
                if j.get("format").and_then(J::as_str) != Some(FORMAT) || !matches!(j.get("version").and_then(J::as_i64), Some(2 | 3)) { return Err("not a trace v2 or v3 file".into()); }
                run.header = j.clone();
            }
            Some("world") => run.worlds.push(j.clone()),
            Some("hyp") => { progs.insert((gs("world"), gs("h")), (j.get("prefix").cloned().unwrap_or(J::Null), j.get("tree").cloned().unwrap_or(J::Null))); }
            Some("state") => {
                let id = gi("id")?;
                if id != run.states.len() as i64 { return Err(format!("line {}: state ids out of order", n + 1)); }
                let (contexts, nobs, p_out, hyps) = match j.get("hyps") {
                    Some(h) => {
                        let hs = h.items().unwrap_or(&[]).iter().map(|x| resolve_hyp(&progs, &gs("world"), x)).collect::<Result<Vec<J>, String>>().map_err(|e| format!("line {}: {e}", n + 1))?;
                        (j.get("contexts").and_then(J::items).unwrap_or(&[]).to_vec(), gi("nobs")? as usize, j.get("p_out").and_then(J::as_f64), hs)
                    }
                    None => {
                        let from = run.state(gi("from")?).ok_or_else(|| format!("line {}: unknown from", n + 1))?;
                        let drop: HashSet<i64> = j.get("drop").and_then(J::items).unwrap_or(&[]).iter().filter_map(J::as_i64).collect();
                        let hs = from.hyps.iter().enumerate().filter(|(i, _)| !drop.contains(&(*i as i64))).map(|(_, h)| h.clone()).collect();
                        (from.contexts.clone(), from.nobs, from.p_out, hs)
                    }
                };
                run.states.push(State { id, world: gs("world"), library_hash: gs("library_hash"), obs: pairs(j.get("obs")), contexts, nobs, p_out, hyps });
            }
            Some("step") => run.steps.push(Step { world: gs("world"), i: gi("i")?, kind: gs("kind"), state: gi("state")?, next: gi("next")?, action: j.get("action").cloned().unwrap_or(J::Null) }),
            Some("exec") => {
                for (origin, key) in [("world", "world_rows"), ("gen", "gen_rows")] {
                    for (x, y) in pairs(j.get(key)) {
                        run.execs.push(Exec { world: gs("world"), program: j.get("program").and_then(J::as_str).map(str::to_string), tree: gs("tree"), status: gs("status"),
                                              origin: origin.into(), input: x, output: y });
                    }
                }
            }
            o => return Err(format!("line {}: unknown kind {o:?}", n + 1)),
        }
    }
    if run.header.is_null() { return Err("no header".into()); }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hyp(p: &str, w: f64) -> J { jd(vec![("prefix", J::str(p)), ("tree", J::str(p)), ("bits", J::Float(3.0)), ("w", J::Float(w)), ("source", J::str("enum")), ("shape", J::str("func")), ("vals", J::List(vec![J::Int(1), J::Null]))]) }

    #[test]
    fn trace2_round_trip() {
        let p = std::env::temp_dir().join(format!("ndtr2_test_{}.jsonl", std::process::id()));
        let p = p.to_str().unwrap().to_string();
        assert!(!active());
        open(&p).unwrap();
        let o1 = vec![(Lit::Int(1), Lit::Int(2))];
        begin_world("w", "abc", jd(vec![("budget", J::Int(5))]), &o1);
        let s0 = cur().unwrap();
        let ctx = [Lit::Int(1), Lit::Int(7)];
        let s1 = state_full(&o1, &ctx, 1, Some(0.25), vec![hyp("(add x 1)", 0.6), hyp("(mul x 2)", 0.4)]);
        step("search", s0, jd(vec![("proposal", J::Null)]), s1);
        let o2 = vec![(Lit::Int(1), Lit::Int(2)), (Lit::Int(7), Lit::Int(8))];
        let s2 = state_derived(Some(&o2), s1, &[], None);
        step("probe", s1, jd(vec![("input", J::Int(7)), ("alternatives", J::List(vec![]))]), s2);
        let s3 = state_derived(Some(&o2), s2, &[1], None);
        assert_eq!(n_hyps(s3), Some(1));
        step("refute", s2, jd(vec![("dropped", J::List(vec![J::Int(1)]))]), s3);
        let s4 = state_derived(None, s3, &[], Some("def"));
        step("admit", s3, jd(vec![("token", J::str("t_a0001"))]), s4);
        assert!(new_behaviour("k"));
        assert!(!new_behaviour("k"));
        exec(Some("(add x 1)"), "('add', ('var', 'x'), ('const', 1))", "provisional", "i", vec![(J::Int(1), J::Int(2))], vec![(J::Int(3), J::Int(4)), (J::Int(5), J::Null)]);
        // the same programs in a later state of the world are not written again
        let s5 = state_full(&o2, &ctx, 2, Some(0.1), vec![hyp("(add x 1)", 0.9), hyp("(mul x 2)", 0.1)]);
        step("search", s4, jd(vec![("proposal", J::Null)]), s5);
        close();
        let text = std::fs::read_to_string(&p).unwrap();
        assert_eq!(text.lines().filter(|l| l.contains("\"t\": \"hyp\"")).count(), 2);
        let r = read(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(r.state(s5).unwrap().hyps[0], hyp("(add x 1)", 0.9), "resolved in the version 2 form");
        assert_eq!(r.header.get("version").and_then(J::as_i64), Some(3));
        assert_eq!(r.worlds.len(), 1);
        assert_eq!(r.states.len(), 6);
        assert_eq!(r.steps.iter().map(|s| s.kind.as_str()).collect::<Vec<_>>(), ["search", "probe", "refute", "admit", "search"]);
        assert!(r.steps.iter().all(|s| s.world == "w"));
        // next states are reconstructed from the references
        let st = |i: usize| r.state(r.steps[i].next).unwrap();
        assert_eq!(st(0).hyps.len(), 2);
        assert_eq!(st(0).p_out, Some(0.25));
        assert_eq!(st(1).obs.len(), 2);
        assert_eq!(st(1).hyps, st(0).hyps);
        assert_eq!(st(1).contexts, vec![J::Int(1), J::Int(7)]);
        assert_eq!(st(2).hyps.len(), 1);
        assert_eq!(st(2).hyps[0].get("prefix").and_then(J::as_str), Some("(add x 1)"));
        assert_eq!(st(3).library_hash, "def");
        assert_eq!(st(3).obs.len(), 2, "a library state keeps the observations");
        assert_eq!(r.state(s0).unwrap().library_hash, "abc");
        assert_eq!(r.execs.len(), 3);
        assert_eq!(r.execs.iter().filter(|e| e.origin == "gen").count(), 2);
        assert_eq!(r.execs[2].output, J::Null);
    }

    #[test]
    fn generated_inputs_are_seeded_by_shape() {
        let t = Lit::Dict(vec![(Lit::Str("a".into()), Lit::Int(3)), (Lit::Str("b".into()), Lit::Str("hello world".into()))]);
        let a = gen_inputs(&t);
        let b = gen_inputs(&Lit::Dict(vec![(Lit::Str("a".into()), Lit::Int(-40)), (Lit::Str("b".into()), Lit::Str("x y".into()))]));
        assert_eq!(a.len(), N_GEN);
        assert_eq!(a, b, "the same shape gives the same inputs");
        assert_ne!(gen_inputs(&Lit::Int(0)), gen_inputs(&Lit::Str("s".into())));
        assert!(gen_inputs(&Lit::List(vec![Lit::Int(1)])).iter().all(|x| matches!(x, Lit::List(v) if v.len() <= 6)));
    }
}
