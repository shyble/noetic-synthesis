//! The LLM proposal stage (plan A, A3): once per search round the proposer is asked for k programs,
//! built from what the search sees (the operator list, the library entries for the world's types,
//! worked examples of the syntax, the observations so far: never the test inputs or any expected
//! output beyond the observations). Each reply line is parsed (`prefix::parse`), its inputs renamed
//! from h0 h1 ... to the world's variables, type-checked strictly (`type_check`: every argument has
//! its declared type under the guard's type map, the result is the world's output type), evaluated on
//! the round's contexts as the role stage evaluates, and kept when it fits the observations. A kept
//! proposal is priced by `role::bits_of` under the same code-length table as the role stage and
//! enters the round's hypotheses like an enumerated one; `score` merges equal behaviour into one class
//! and records both sources (`Hyp::src`). The stage spends no nodes; its calls are counted by the
//! client (`proposer::Stats`). Off unless `m2::Cfg::llm` is set.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::bank::{type_of, Bank, BankArgs, Ex, Lang};
use super::interp::{eval, Env, Mode};
use super::lang::{sym, Arg, Head, LamKind, Node, Ty};
use super::lit::Lit;
use super::pyj::J;
use super::proposer::{self, Client, Settings};
use super::role::{bits_of, subst};
use super::search::{canon_o, harvest_consts, input_env, Hyp};
use super::value::{py_eq, Value};
use super::{guard, prefix};

/// `Hyp::src` bits: found by enumeration (every stage but this one), proposed by the LLM.
pub const SRC_ENUM: u8 = 1;
pub const SRC_LLM: u8 = 2;

#[derive(Clone, Debug)]
pub struct LlmCfg {
    /// The run directory; the cache is `<run_dir>/llm_cache`.
    pub run_dir: PathBuf,
    pub model_id: String,
    pub mode: proposer::Mode,
    /// Candidates asked for per round.
    pub k: usize,
    /// Library entry lines shown at most.
    pub max_entries: usize,
    pub n_predict: u32,
    pub seed: u64,
}

impl LlmCfg {
    pub fn new(run_dir: PathBuf, model_id: &str, mode: proposer::Mode) -> LlmCfg {
        LlmCfg { run_dir, model_id: model_id.to_string(), mode, k: 8, max_entries: 40, n_predict: 400, seed: 1 }
    }
    pub fn settings(&self) -> Settings { Settings { n_predict: self.n_predict, seed: self.seed, stop: vec!["<|im_end|>".into()], ..Settings::default() } }
}

/// Counts over a solve. Candidates = parsed + drop_parse + drop_repeat; parsed = typed + drop_type;
/// typed = fitting + drop_unfit; admitted counts fitting proposals whose class is in the scored posterior,
/// with_enum those whose class enumeration also found.
#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub rounds: u64,
    pub calls_failed: u64,
    pub candidates: u64,
    pub parsed: u64,
    pub typed: u64,
    pub fitting: u64,
    pub admitted: u64,
    pub with_enum: u64,
    pub drop_parse: u64,
    pub drop_repeat: u64,
    pub drop_type: u64,
    pub drop_unfit: u64,
}

pub struct Stage {
    pub cfg: LlmCfg,
    pub client: Client,
    pub counts: Counts,
    /// One record per round: the prompt's cache key and each candidate's outcome.
    pub rounds: Vec<J>,
    pub wall: Duration,
    /// This round's fitting proposals (candidate index, behaviour key), settled after scoring.
    pending: Vec<(usize, String)>,
}

impl Stage {
    pub fn new(cfg: &LlmCfg) -> Stage {
        let client = Client::from_env(&cfg.run_dir, &cfg.model_id, cfg.mode);
        Stage { cfg: cfg.clone(), client, counts: Counts::default(), rounds: vec![], wall: Duration::ZERO, pending: vec![] }
    }

    /// After `score`: which fitting proposals are in the posterior, and whether enumeration found the same class.
    pub fn settle(&mut self, scored: &[Hyp]) {
        let by: HashMap<String, u8> = scored.iter().filter(|h| h.dist.is_none()).map(|h| (beh_key(&h.vals), h.src)).collect();
        let Some(J::Dict(rec)) = self.rounds.last_mut() else { return };
        let Some((_, J::List(cands))) = rec.iter_mut().find(|(k, _)| k.as_str() == Some("candidates")) else { return };
        for (ci, key) in self.pending.drain(..) {
            let Some(src) = by.get(&key) else { continue };
            self.counts.admitted += 1;
            let both = src & SRC_ENUM != 0;
            if both { self.counts.with_enum += 1; }
            cands[ci].set("outcome", J::str(if both { "admitted_with_enum" } else { "admitted" }));
        }
    }

    /// The solve's summary for the record.
    pub fn summary(&self) -> J {
        let c = &self.counts;
        let s = &self.client.stats;
        let n = |x: u64| J::Int(x as i64);
        J::Dict(vec![
            (J::str("rounds"), n(c.rounds)), (J::str("candidates"), n(c.candidates)), (J::str("parsed"), n(c.parsed)), (J::str("typed"), n(c.typed)),
            (J::str("fitting"), n(c.fitting)), (J::str("admitted"), n(c.admitted)), (J::str("admitted_with_enum"), n(c.with_enum)),
            (J::str("dropped"), J::Dict(vec![(J::str("parse"), n(c.drop_parse)), (J::str("repeat"), n(c.drop_repeat)), (J::str("ill_typed"), n(c.drop_type)), (J::str("unfit"), n(c.drop_unfit))])),
            (J::str("calls"), J::Dict(vec![(J::str("requests"), n(s.requests)), (J::str("cache_hits"), n(s.cache_hits)), (J::str("server_calls"), n(s.server_calls)),
                                           (J::str("failed"), n(c.calls_failed)), (J::str("tokens_predicted"), J::Int(s.tokens_predicted)), (J::str("tokens_evaluated"), J::Int(s.tokens_evaluated)),
                                           (J::str("server_wall_ms"), J::Int(s.server_wall.as_millis() as i64))])),
            (J::str("stage_wall_ms"), J::Int(self.wall.as_millis() as i64)),
            (J::str("per_round"), J::List(self.rounds.clone())),
        ])
    }
}

/// `score`'s class key: the value vector on the round's contexts.
pub fn beh_key(vals: &[Option<Value>]) -> String { vals.iter().map(canon_o).collect::<Vec<_>>().join("\u{1}") }

// ============================================================================================ the prompt
/// What a world variable is, for the prompt.
fn var_doc(name: &str, ty: Ty) -> String {
    match name {
        "x" => "the input".into(),
        "xs" => "the input list".into(),
        "xt" if ty == Ty::LStr => "the input's words (split at spaces and hyphens), or the input list of strings".into(),
        "key" => "the name of the input's only field".into(),
        n if n.starts_with("f_") => format!("the input's field {:?}", &n[2..]),
        n => n.into(),
    }
}

fn hole(i: usize) -> String { format!("h{i}") }

const WORKED: &str = "\
Input h0 (int). 2 -> 5, 4 -> 9, 10 -> 21. Program: (add (mul h0 2) 1)
Input h0 (int). 1 -> 1, 3 -> 9, 0 -> -3. Program: (add (mul h0 4) -3)
Input h0 (int). 3 -> 3, 15 -> 5, 12 -> 2. Program: (ite_i (lt h0 10) h0 (sub h0 10))
Input h0 (str). \"abc\" -> \"cba\", \"hello\" -> \"olleh\". Program: (revs h0)
Input h0 (str). \"dog\" -> \"dogs\", \"box\" -> \"boxs\". Program: (cat h0 \"s\")
Input h0 (lint). [1, 2, 3] -> 6, [5] -> 5. Program: (fold_l (lam (add s a)) 0 h0)
Input h0 (lint). [1, 2, 3] -> [2, 4, 6]. Program: (map_l (lam (mul v 2)) h0)
Inputs h0 (str), h1 (int). \"abcd\", 2 -> \"ab\". Program: (take h0 h1)
";

/// The library's function entries for these types (parameters among the inputs' and output's types, the
/// result one of them), by prior weight then install order, at most `max`.
pub fn entry_lines(lang: &Lang, vt: &[(String, Ty)], out: Ty, max: usize) -> Vec<String> {
    let mut tys: Vec<Ty> = vt.iter().map(|(_, t)| *t).collect();
    tys.push(out);
    let mut picked: Vec<(f64, usize, String)> = Vec::new();
    for (i, p) in lang.prods.iter().enumerate().skip(lang.n_base) {
        let Head::Tok(t) = p.head else { continue };
        if p.bad_ret || !tys.contains(&p.ret) || !p.args.iter().all(|a| matches!(a, Arg::V(t) if tys.contains(t))) { continue; }
        let Ok(line) = prefix::entry_line(&lang.lib.entries[t as usize]) else { continue };
        let w = lang.q.as_ref().map_or(1.0, |q| q[i]);
        picked.push((w, i, line));
    }
    picked.sort_by(|a, b| crate::order::fcmp(b.0, a.0).then(a.1.cmp(&b.1)));
    picked.into_iter().take(max).map(|x| x.2).collect()
}

fn show_lit(l: &Lit) -> String { J::from_lit(l).dumps() }

/// The prompt. `shown` holds only observed inputs with their observed outputs (the round's first `nobs`
/// contexts and their targets); test inputs and unobserved contexts never reach it.
pub fn build_prompt(lang: &Lang, vt: &[(String, Ty)], shown: &[(Lit, Vec<Lit>)], out: Ty, k: usize, max_entries: usize) -> String {
    let mut p = String::new();
    p.push_str("<|im_start|>system\nYou write programs in a small prefix language. A program is one expression. Every application is written \
                in parentheses: (op arg ...). The inputs are the names h0, h1, ... Constants: integers (3, -2), strings in double quotes \
                (\"ab\"), true, false, lists ([1 2 3], [\"a\" \"b\"]). A constant is never in parentheses: write -2, not \
                (-2) or (- 2); subtraction is (sub a b). Use only the operators and functions listed below.\n");
    p.push_str("Operators (name argument-types -> result-type):\n");
    p.push_str(&prefix::operator_list());
    p.push_str("A lambda argument is written (lam BODY) and its variables are fixed: fu and fp bind v (the element), fb binds s (the running value) \
                and a (the element), fc binds c (a character).\n");
    let lines = entry_lines(lang, vt, out, max_entries);
    if !lines.is_empty() {
        p.push_str("Library functions, used like operators (name argument-types -> result-type = definition, where h0 h1 h2 are the function's own arguments):\n");
        for l in &lines { p.push_str(l); p.push('\n'); }
    }
    p.push_str("Worked examples of the form:\n");
    p.push_str(WORKED);
    p.push_str("<|im_end|>\n<|im_start|>user\nInputs: ");
    let ins: Vec<String> = vt.iter().enumerate().map(|(i, (n, t))| format!("{} = {} ({})", hole(i), var_doc(n, *t), t.name())).collect();
    p.push_str(&ins.join("; "));
    let _ = write!(p, ".\nOutput type: {}.\nObservations so far (input -> output):\n", out.name());
    for (x, ys) in shown {
        for y in ys { let _ = writeln!(p, "{} -> {}", show_lit(x), show_lit(y)); }
    }
    let _ = write!(p, "Write {k} different candidate programs that give exactly these outputs on every observation, one program per line, \
                       program text only: no numbering, no explanation.<|im_end|>\n<|im_start|>assistant\n");
    p
}

// ============================================================================================ strict typing
#[derive(Clone, Copy, Debug, PartialEq)]
enum T { V(Ty), LEmpty }

fn fits(t: T, want: Ty) -> bool {
    match t { T::V(x) => x == want, T::LEmpty => matches!(want, Ty::LInt | Ty::LStr) }
}

fn const_t(c: &Lit) -> Result<T, String> {
    Ok(match c {
        Lit::Int(_) => T::V(Ty::Int),
        Lit::Bool(_) => T::V(Ty::Bool),
        Lit::Str(_) => T::V(Ty::Str),
        Lit::List(l) if l.is_empty() => T::LEmpty,
        Lit::List(l) if l.iter().all(|x| matches!(x, Lit::Int(_))) => T::V(Ty::LInt),
        Lit::List(l) if l.iter().all(|x| matches!(x, Lit::Str(_))) => T::V(Ty::LStr),
        o => return Err(format!("constant {} has no value type", o.py_repr())),
    })
}

fn tc(lang: &Lang, e: &Lit, vars: &[(String, Ty)]) -> Result<T, String> {
    let Some(v) = e.items().filter(|_| matches!(e, Lit::Tuple(_))) else { return Err("not a tree node".into()) };
    let h = v.first().and_then(Lit::as_str).ok_or("a node without a head")?;
    match h {
        "var" => {
            let n = v.get(1).and_then(Lit::as_str).ok_or("malformed var")?;
            vars.iter().rev().find(|(k, _)| k == n).map(|(_, t)| T::V(*t)).ok_or_else(|| format!("unbound variable {n}"))
        }
        "const" => const_t(v.get(1).ok_or("malformed const")?),
        "thresh" => {
            let [_, f, lo, hi, a, b] = v else { return Err("malformed thresh".into()) };
            if !fits(tc(lang, f, vars)?, Ty::Int) || !matches!((lo, hi), (Lit::Int(_), Lit::Int(_))) { return Err("thresh needs an int expression and int bounds".into()); }
            let (ta, tb) = (tc(lang, a, vars)?, tc(lang, b, vars)?);
            if ta != tb { return Err("thresh branches differ in type".into()); }
            Ok(ta)
        }
        "table" => {
            let [_, key, pairs] = v else { return Err("malformed table".into()) };
            let tk = tc(lang, key, vars)?;
            let mut tv = None;
            for pr in pairs.items().ok_or("malformed pairs")? {
                let [a, b] = pr.items().ok_or("malformed pair")? else { return Err("malformed pair".into()) };
                if const_t(a)? != tk { return Err("table key of the wrong type".into()); }
                let t = const_t(b)?;
                if tv.is_some_and(|x| x != t) { return Err("table values differ in type".into()); }
                tv = Some(t);
            }
            tv.ok_or_else(|| "empty table".into())
        }
        "lam" | "scan_vis" | "scan_hid" => Err(format!("{h} is not a value-typed function program here")),
        _ => {
            let pi = *lang.by_name.get(h).ok_or_else(|| format!("unknown operator {h}"))?;
            let pd = &lang.prods[pi];
            if pd.bad_ret { return Err(format!("{h} has no value type")); }
            if v.len() - 1 != pd.args.len() { return Err(format!("{h} takes {} arguments, given {}", pd.args.len(), v.len() - 1)); }
            for (i, (a, k)) in v[1..].iter().zip(&pd.args).enumerate() {
                match k {
                    Arg::V(t) => {
                        let ta = tc(lang, a, vars)?;
                        if !fits(ta, *t) { return Err(format!("{h} argument {i}: {} where {} is declared", tname(ta), t.name())); }
                    }
                    Arg::L(lk) => {
                        let body = match a { Lit::Tuple(t) if t.len() == 2 && t[0].as_str() == Some("lam") => &t[1], _ => return Err(format!("{h} argument {i} must be (lam ...)")) };
                        let mut inner = vars.to_vec();
                        for (n, t) in lam_vars(*lk) { inner.push((n.into(), t)); }
                        let tb = tc(lang, body, &inner)?;
                        if !fits(tb, lk.ret()) { return Err(format!("{h} lambda {}: body {} where {} is declared", lk.name(), tname(tb), lk.ret().name())); }
                    }
                }
            }
            Ok(T::V(pd.ret))
        }
    }
}

fn tname(t: T) -> &'static str { match t { T::V(x) => x.name(), T::LEmpty => "[]" } }

fn lam_vars(k: LamKind) -> Vec<(&'static str, Ty)> {
    match k { LamKind::Fu | LamKind::Fp => vec![("v", Ty::Int)], LamKind::Fb => vec![("s", Ty::Int), ("a", Ty::Int)], LamKind::Fc => vec![("c", Ty::Str)] }
}

/// Strict typing of a proposal over the world's variables: every application's arguments have their
/// declared types (the guard's type map: a bool is not an int), exact arities, lambdas only in lambda
/// positions, and the result is `out`.
pub fn type_check(lang: &Lang, e: &Lit, vt: &[(String, Ty)], out: Ty) -> Result<(), String> {
    let t = tc(lang, e, vt)?;
    if fits(t, out) { Ok(()) } else { Err(format!("result {} where {} is wanted", tname(t), out.name())) }
}

// ============================================================================================ the stage
/// One reply line as program text: list markers, numbering, a `Program:` label and code quotes removed.
pub fn clean_line(l: &str) -> Option<&str> {
    let mut s = l.trim();
    if s.is_empty() || s.starts_with("```") { return None; }
    for m in ["- ", "* ", "• "] { if let Some(r) = s.strip_prefix(m) { s = r.trim_start(); } }
    let d = s.bytes().take_while(u8::is_ascii_digit).count();
    if d > 0 && matches!(s.as_bytes().get(d), Some(b'.' | b')' | b':')) { s = s[d + 1..].trim_start(); }
    if let Some(r) = s.strip_prefix("Program:") { s = r.trim_start(); }
    let s = s.trim_matches('`').trim();
    (!s.is_empty()).then_some(s)
}

fn fit_obs(vec: &[Option<Value>], nobs: usize, targets: &[Vec<Lit>]) -> bool {
    // the role stage's check (role_hyps)
    let single = targets.iter().all(|t| t.len() == 1);
    let proj = &vec[..nobs];
    if single {
        let ys: Vec<Option<Value>> = targets.iter().map(|t| Value::from_lit(&t[0])).collect();
        proj.iter().zip(&ys).all(|(p, y)| match (p, y) {
            (Some(a), Some(b)) => py_eq(a, b) && std::mem::discriminant(a) == std::mem::discriminant(b),
            (None, None) => true,
            _ => false,
        })
    } else {
        proj.iter().zip(targets).all(|(p, ts)| ts.iter().all(|y| match (p, Value::from_lit(y)) { (Some(a), Some(b)) => py_eq(a, &b), (None, None) => true, _ => false }))
    }
}

fn cand(text: &str, outcome: &str, why: Option<&str>) -> J {
    let mut d = vec![(J::str("text"), J::str(text)), (J::str("outcome"), J::str(outcome))];
    if let Some(w) = why { d.push((J::str("why"), J::str(w))); }
    J::Dict(d)
}

/// One round of the stage: ask, parse, type, evaluate on every context, keep the fitting ones priced by
/// `bits_of`. `vt` are the world's variables (`world_vtypes`); only `ins[..nobs]` and `targets` are shown.
#[allow(clippy::too_many_arguments)]
pub fn proposal_hyps<'l>(stg: &mut Stage, lang: &'l Lang<'l>, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], vt: &[(String, Ty)], out_type: &str, log: &mut Vec<String>) -> Vec<Hyp> {
    let t0 = Instant::now();
    let out = stg.round(lang, ins, nobs, targets, vt, out_type, log);
    stg.wall += t0.elapsed();
    out
}

impl Stage {
    #[allow(clippy::too_many_arguments)]
    fn round<'l>(&mut self, lang: &'l Lang<'l>, ins: &[Lit], nobs: usize, targets: &[Vec<Lit>], vt: &[(String, Ty)], out_type: &str, log: &mut Vec<String>) -> Vec<Hyp> {
        self.pending.clear();
        let Some(out_ty) = Ty::parse(out_type) else { return vec![] };
        if vt.is_empty() || nobs == 0 { return vec![]; }
        self.counts.rounds += 1;
        let shown: Vec<(Lit, Vec<Lit>)> = ins[..nobs].iter().cloned().zip(targets.iter().cloned()).collect();
        let prompt = build_prompt(lang, vt, &shown, out_ty, self.cfg.k, self.cfg.max_entries);
        let st = self.cfg.settings();
        let c = match self.client.complete(&prompt, &st) {
            Ok(c) => c,
            Err(e) => {
                self.counts.calls_failed += 1;
                log.push(format!("  llm: call failed ({e})"));
                self.rounds.push(J::Dict(vec![(J::str("key"), J::str(&proposer::cache_key(&self.cfg.model_id, &prompt, &st))), (J::str("error"), J::str(&e))]));
                return vec![];
            }
        };
        let lib = lang.lib;
        let holes: Vec<(String, Lit)> = vt.iter().enumerate().map(|(i, (n, _))| (hole(i), Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.clone())]))).collect();
        let envs: Vec<Vec<(String, Value)>> = ins.iter().map(input_env).collect();
        let syms: Vec<u32> = vt.iter().map(|(k, _)| sym(k)).collect();
        // the role stage's code-length table: the same prices as if enumeration had found the program
        let tab = Bank::new(lang, BankArgs { ctx_vals: vt.iter().map(|_| vec![]).collect(), var_types: vt.to_vec(), consts: harvest_consts(targets, out_ty), prims: None,
                                             max_entries: 300000, max_str: 120000, exclude_ho: false, n: 0, lam_present: vec![LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] }, vec![]);
        let leaf = tab.leaf_bits(lib);
        let mut cands: Vec<J> = Vec::new();
        let mut seen: Vec<Lit> = Vec::new();
        let mut hyps = Vec::new();
        let (mut n_c, mut n_p, mut n_t, mut n_f) = (0u64, 0u64, 0u64, 0u64);
        for line in c.content.lines().filter_map(clean_line).take(2 * self.cfg.k.max(1)) {
            n_c += 1;
            let parsed = match prefix::parse(line) {
                Ok(e) => e,
                Err(e) => { self.counts.drop_parse += 1; cands.push(cand(line, "parse", Some(&e))); continue; }
            };
            let expr = subst(lang, &parsed, &holes);
            if seen.iter().any(|s| *s == expr) { self.counts.drop_repeat += 1; cands.push(cand(line, "repeat", None)); continue; }
            seen.push(expr.clone());
            n_p += 1;
            if let Err(e) = type_check(lang, &expr, vt, out_ty) { self.counts.drop_type += 1; cands.push(cand(line, "ill_typed", Some(&e))); continue; }
            n_t += 1;
            let node = Node::compile(&expr, lib);
            let vec: Vec<Option<Value>> = envs.iter().map(|en| {
                let mut env = Env::new();
                for ((k, _), s) in vt.iter().zip(&syms) { env.vars.push((*s, en.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone()))); }
                let r = eval(lib, &node, &mut env, Mode::Compiled);
                if guard::on() { guard::clear_pending(); }
                r
            }).collect();
            let typed_out = vec[..nobs].iter().all(|v| v.as_ref().is_none_or(|v| type_of(v).is_none_or(|t| t == out_ty) && guard::well_typed(guard::cls(v), out_ty)));
            if !typed_out || !fit_obs(&vec, nobs, targets) { self.counts.drop_unfit += 1; cands.push(cand(line, "unfit", None)); continue; }
            n_f += 1;
            let b = bits_of(lang, &expr, &tab, &leaf);
            self.pending.push((cands.len(), beh_key(&vec)));
            let mut cj = cand(line, "fitting", None);
            cj.set("bits", J::str(&super::pyrt::float_repr(b)));
            cj.set("program", J::str(&expr.py_repr()));
            cands.push(cj);
            let mut h = Hyp::new(Rc::new(Ex::Lit(expr)), b, vec, "func", 0);
            h.src = SRC_LLM;
            hyps.push(h);
        }
        self.counts.candidates += n_c;
        self.counts.parsed += n_p;
        self.counts.typed += n_t;
        self.counts.fitting += n_f;
        log.push(format!("  llm: {n_c} candidates, {n_p} parsed, {n_t} typed, {n_f} fitting"));
        self.rounds.push(J::Dict(vec![(J::str("key"), J::str(&c.key)), (J::str("from_cache"), J::Bool(c.from_cache)), (J::str("candidates"), J::List(cands))]));
        hyps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::library::Library;
    use crate::disc::search::{score, World};

    const MODEL: &str = "test-model";

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("noetic_propose_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A cache entry as the client stores it, so the stage replays it cache-only (no socket).
    fn put(dir: &std::path::Path, prompt: &str, st: &Settings, content: &str) {
        let key = proposer::cache_key(MODEL, prompt, st);
        let raw = serde_json::json!({"content": content, "tokens_predicted": 30, "tokens_evaluated": 900}).to_string();
        let rec = serde_json::json!({"key": key, "model_id": MODEL, "prompt": prompt, "settings": st.canonical(), "response": raw});
        std::fs::create_dir_all(dir.join("llm_cache")).unwrap();
        std::fs::write(dir.join("llm_cache").join(format!("{key}.json")), rec.to_string()).unwrap();
    }

    fn ints(v: &[Option<Value>]) -> Vec<Option<i64>> { v.iter().map(|x| match x { Some(Value::Int(i)) => Some(*i), _ => None }).collect() }

    fn var(n: &str) -> Lit { Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.into())]) }

    /// Observed 3 -> 7 and 5 -> 11; 777 is a test input (a context beyond nobs) whose output is never shown.
    fn round_inputs() -> (Vec<Lit>, usize, Vec<Vec<Lit>>, Vec<(String, Ty)>) {
        (vec![Lit::Int(3), Lit::Int(5), Lit::Int(777)], 2, vec![vec![Lit::Int(7)], vec![Lit::Int(11)]], vec![("x".into(), Ty::Int)])
    }

    fn shown_prompt(lang: &Lang, cfg: &LlmCfg) -> String {
        let (ins, nobs, targets, vt) = round_inputs();
        let shown: Vec<(Lit, Vec<Lit>)> = ins[..nobs].iter().cloned().zip(targets).collect();
        build_prompt(lang, &vt, &shown, Ty::Int, cfg.k, cfg.max_entries)
    }

    fn world(obs: &[(i64, i64)]) -> World {
        World { obs: obs.iter().map(|(a, b)| (Lit::Int(*a), Lit::Int(*b))).collect(), pool: vec![], brief: String::new(), noise_cue: false, brief_nums: vec![],
                str_multi_vocab: false, schema_acts: vec![], schema_is_list: false, schema_is_seq: false, m2: true }
    }

    #[test]
    fn the_prompt_shows_no_held_out_data() {
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let dir = tmpdir("heldout");
        let cfg = LlmCfg::new(dir.clone(), MODEL, proposer::Mode::CacheOnly);
        let p = shown_prompt(&lang, &cfg);
        assert!(p.contains("3 -> 7\n5 -> 11\n") && p.contains("h0 = the input (int)") && p.contains("Output type: int."), "{p}");
        assert!(!p.contains("777") && !p.contains("1555"), "a test input or its output reached the prompt");
        // the stage's own request is exactly this prompt: it hits the entry stored under it, with 777 among its contexts
        put(&dir, &p, &cfg.settings(), "(add (mul h0 2) 1)");
        let mut stg = Stage::new(&cfg);
        let (ins, nobs, targets, vt) = round_inputs();
        let hs = proposal_hyps(&mut stg, &lang, &ins, nobs, &targets, &vt, "int", &mut vec![]);
        assert_eq!((stg.client.stats.requests, stg.client.stats.cache_hits, stg.client.stats.server_calls, stg.counts.calls_failed), (1, 1, 0, 0));
        assert_eq!(hs.len(), 1);
        // a miss in cache-only mode is a failed call, counted, with no hypotheses
        let (ins2, targets2) = (vec![Lit::Int(3), Lit::Int(6)], vec![vec![Lit::Int(7)], vec![Lit::Int(13)]]);
        let mut log = vec![];
        assert!(proposal_hyps(&mut stg, &lang, &ins2, 2, &targets2, &vt, "int", &mut log).is_empty());
        assert_eq!((stg.counts.calls_failed, stg.client.stats.requests), (1, 2));
        assert!(log[0].contains("cache miss"), "{log:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_proposal_is_parsed_typed_fitted_and_priced_by_bits_of() {
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let dir = tmpdir("price");
        let cfg = LlmCfg::new(dir.clone(), MODEL, proposer::Mode::CacheOnly);
        put(&dir, &shown_prompt(&lang, &cfg), &cfg.settings(), "(add (mul h0 2) 1)\n");
        let mut stg = Stage::new(&cfg);
        let (ins, nobs, targets, vt) = round_inputs();
        let hs = proposal_hyps(&mut stg, &lang, &ins, nobs, &targets, &vt, "int", &mut vec![]);
        assert_eq!(hs.len(), 1);
        let h = &hs[0];
        let want = Lit::Tuple(vec![Lit::Str("add".into()), Lit::Tuple(vec![Lit::Str("mul".into()), var("x"), Lit::Tuple(vec![Lit::Str("const".into()), Lit::Int(2)])]),
                                   Lit::Tuple(vec![Lit::Str("const".into()), Lit::Int(1)])]);
        assert_eq!(h.expr.to_lit(&lib), want, "h0 renamed to the world's variable");
        assert_eq!(ints(&h.vals), vec![Some(7), Some(11), Some(1555)], "evaluated on every context of the round");
        assert_eq!((h.src, h.shape, h.node), (SRC_LLM, "func", 0));
        // the role stage's code-length table over this round's constants
        let tab = Bank::new(&lang, BankArgs { ctx_vals: vec![vec![]], var_types: vt.clone(), consts: harvest_consts(&targets, Ty::Int), prims: None, max_entries: 300000,
                                              max_str: 120000, exclude_ho: false, n: 0, lam_present: vec![LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] }, vec![]);
        let b = bits_of(&lang, &want, &tab, &tab.leaf_bits(&lib));
        assert!(b > 0.0 && h.bits == b, "priced {} where bits_of gives {b}", h.bits);
        let c = &stg.counts;
        assert_eq!((c.candidates, c.parsed, c.typed, c.fitting), (1, 1, 1, 1));
        // scored alone it is the whole posterior
        let (scored, _) = score(hs.clone(), &world(&[(3, 7), (5, 11)]), nobs, &targets).unwrap();
        stg.settle(&scored);
        assert_eq!((stg.counts.admitted, stg.counts.with_enum), (1, 0));
        assert_eq!(stg.rounds[0]["candidates"].items().unwrap()[0]["outcome"].as_str(), Some("admitted"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_duplicate_of_an_enumerated_hypothesis_is_one_class_with_both_sources() {
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let dir = tmpdir("dedupe");
        let cfg = LlmCfg::new(dir.clone(), MODEL, proposer::Mode::CacheOnly);
        // a different tree with the same behaviour as the enumerated one: x + x + 1
        put(&dir, &shown_prompt(&lang, &cfg), &cfg.settings(), "(add (add h0 h0) 1)");
        let mut stg = Stage::new(&cfg);
        let (ins, nobs, targets, vt) = round_inputs();
        let prop = proposal_hyps(&mut stg, &lang, &ins, nobs, &targets, &vt, "int", &mut vec![]);
        let e = Lit::Tuple(vec![Lit::Str("add".into()), Lit::Tuple(vec![Lit::Str("mul".into()), var("x"), Lit::Tuple(vec![Lit::Str("const".into()), Lit::Int(2)])]),
                                Lit::Tuple(vec![Lit::Str("const".into()), Lit::Int(1)])]);
        let enumerated = Hyp::new(Rc::new(Ex::Lit(e.clone())), prop[0].bits - 1.0, vec![Some(Value::Int(7)), Some(Value::Int(11)), Some(Value::Int(1555))], "func", 40);
        let other = Hyp::new(Rc::new(Ex::Lit(var("x"))), 3.0, vec![Some(Value::Int(3)), Some(Value::Int(5)), Some(Value::Int(777))], "func", 2);
        let mut hyps = vec![enumerated, other];
        hyps.extend(prop);
        let (scored, _) = score(hyps, &world(&[(3, 7), (5, 11)]), nobs, &targets).unwrap();
        assert_eq!(scored.len(), 2, "equal behaviour is one class");
        let k = scored.iter().find(|h| ints(&h.vals)[2] == Some(1555)).unwrap();
        assert_eq!(k.src, SRC_ENUM | SRC_LLM, "both sources recorded");
        assert_eq!(k.expr.to_lit(&lib), e, "the cheaper tree is kept, as between two enumerated ones");
        assert_eq!(k.node, 0, "the class keeps the earlier node");
        assert_eq!(scored.iter().find(|h| ints(&h.vals)[2] == Some(777)).unwrap().src, SRC_ENUM);
        stg.settle(&scored);
        assert_eq!((stg.counts.admitted, stg.counts.with_enum), (1, 1));
        assert_eq!(stg.rounds[0]["candidates"].items().unwrap()[0]["outcome"].as_str(), Some("admitted_with_enum"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_lines_are_dropped_with_their_reasons() {
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let dir = tmpdir("drops");
        let cfg = LlmCfg::new(dir.clone(), MODEL, proposer::Mode::CacheOnly);
        let reply = "```\n1. (add (mul h0 2) 1)\nadd h0 1\n(add h0\n- (len_s h0)\n(add h1 1)\n(add h0 1 2)\n(map_l (mul v 2) h0)\n(even h0)\n(add h0 1)\nProgram: `(add (mul h0 2) 1)`\n(sub (mul 2 x) -1)\n```\n";
        put(&dir, &shown_prompt(&lang, &cfg), &cfg.settings(), reply);
        let mut stg = Stage::new(&cfg);
        let (ins, nobs, targets, vt) = round_inputs();
        let mut log = vec![];
        let hs = proposal_hyps(&mut stg, &lang, &ins, nobs, &targets, &vt, "int", &mut log);
        let outs: Vec<(String, String)> = stg.rounds[0]["candidates"].items().unwrap().iter()
            .map(|c| (c["text"].as_str().unwrap().to_string(), c["outcome"].as_str().unwrap().to_string())).collect();
        let want = [("(add (mul h0 2) 1)", "fitting"), ("add h0 1", "parse"), ("(add h0", "parse"), ("(len_s h0)", "ill_typed"), ("(add h1 1)", "ill_typed"),
                    ("(add h0 1 2)", "ill_typed"), ("(map_l (mul v 2) h0)", "ill_typed"), ("(even h0)", "ill_typed"), ("(add h0 1)", "unfit"),
                    ("(add (mul h0 2) 1)", "repeat"), ("(sub (mul 2 x) -1)", "fitting")];
        assert_eq!(outs, want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>());
        let why: Vec<&str> = stg.rounds[0]["candidates"].items().unwrap().iter().filter_map(|c| c.get("why").and_then(J::as_str)).collect();
        assert!(why.iter().any(|w| w.contains("unbound variable h1")) && why.iter().any(|w| w.contains("takes 2 arguments")) && why.iter().any(|w| w.contains("result bool")), "{why:?}");
        let c = &stg.counts;
        assert_eq!((c.candidates, c.parsed, c.typed, c.fitting), (11, 8, 3, 2));
        assert_eq!((c.drop_parse, c.drop_repeat, c.drop_type, c.drop_unfit), (2, 1, 5, 1));
        assert_eq!(hs.len(), 2);
        assert_eq!(log, vec!["  llm: 11 candidates, 8 parsed, 3 typed, 2 fitting".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn strict_typing() {
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let vt = vec![("xs".to_string(), Ty::LInt)];
        let ok = |s: &str, out: Ty| type_check(&lang, &prefix::parse(s).unwrap(), &vt, out);
        assert!(ok("(fold_l (lam (add s a)) 0 xs)", Ty::Int).is_ok());
        assert!(ok("(map_l (lam (mul v v)) xs)", Ty::LInt).is_ok());
        assert!(ok("(filter_l (lam (even v)) xs)", Ty::LInt).is_ok());
        assert!(ok("(take_l [] 1)", Ty::LInt).is_ok(), "an empty list constant is a list of either kind");
        assert!(ok("(map_l (lam (even v)) xs)", Ty::LInt).unwrap_err().contains("lambda fu"));
        assert!(ok("(add true 1)", Ty::Int).is_err(), "a bool is not an int");
        assert!(ok("(len_l xs)", Ty::Bool).unwrap_err().contains("result int"));
        assert!(ok("(thresh (len_l xs) 2 3 1 0)", Ty::Int).is_ok());
        assert!(ok("(thresh (len_l xs) 2 3 1 false)", Ty::Int).is_err());
        assert!(ok("(table (len_l xs) (pairs (1 \"a\") (2 \"b\")))", Ty::Str).is_ok());
        assert!(ok("(scan_hid 0 s none none \"final\")", Ty::Int).is_err());
        assert!(ok("(t_x1 xs)", Ty::Int).unwrap_err().contains("unknown operator"));
    }

    #[test]
    fn reply_lines_are_cleaned() {
        assert_eq!(clean_line("  3. (add h0 1) "), Some("(add h0 1)"));
        assert_eq!(clean_line("- `(revs h0)`"), Some("(revs h0)"));
        assert_eq!(clean_line("Program: (revs h0)"), Some("(revs h0)"));
        assert_eq!(clean_line("```lisp"), None);
        assert_eq!(clean_line("   "), None);
    }
}
