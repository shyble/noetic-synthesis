//! The stepwise environment of the design Proposing side only: Noetic executes every step and
//! decides every outcome; nothing here admits a candidate.
//!
//! - **World:** a world's shown pairs, its enumerated bank (`bank_score::world_bank` from the shown
//!   inputs at the node cap, the same cap for training and held-out worlds), kept in the bank's cost
//!   order, wholly failing values dropped and, with `leave_out_outputs`, the values equal to the
//!   shown outputs (reading a1's leave-out), and with a leave-out template the values of that
//!   template (reading a2's); at most `bank_max` values (fixed, the same for every world). The
//!   hidden pairs are private to the world: they enter only the final checks
//!   (`verify_hidden`, `hidden_share`), never a state.
//! - **State** (`Episode`): the values built so far (each a program and its values on the shown
//!   inputs, executed by Noetic), the steps taken and the pending decision.
//! - **Actions** (one token per decision, layout `Layout`): at the top, STOP, PICK (then a pointer
//!   over the bank) or an operator (then one pointer per slot over the values built, typed). A PICK
//!   and an operator application are one step each; an application is executed on the shown inputs
//!   and its values return into the state. The episode ends when a built value gives every shown
//!   output (matched), when the step budget is spent, or at STOP (give up building).
//! - **End** (`finish`): a matched program is checked on the hidden pairs. Otherwise the last built
//!   value of the output type, when it has constants, is filled by Noetic's search (its constants as
//!   typed holes, its own constants first, `dec_fill::fill_with`) and, when the fill fits the shown
//!   pairs, checked on the hidden pairs. The unfilled outcome is the matched case only.
//! - **Executions** (`Counts`, per world, the same caching rule for every proposer): each
//!   application's first execution on the shown inputs, each fill's executions (a template filled
//!   once per world), each final check (once per program); bank-building nodes are counted apart
//!   (`bank_nodes`) and added by the readout.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::disc::bank::Lang;
use crate::disc::lang::Ty;
use crate::disc::library::Library;
use crate::disc::lit::Lit;
use crate::disc::prefix;
use crate::disc::value::Value;

use super::asm_read::head_ret;
use super::bank_score::{vkey, world_bank, BankVal};
use super::comp_readout::{arg_ty, out_ty, to_value};
use super::derive::Canon;
use super::dec_fill::{fill_with, run_lit, FillCfg};
use super::dec_readout::{abstract_consts, make_bank};
use super::tasks::Pair;
use super::value::Val;

/// An operator of the action space: a head of the assembly beam's head set (operators over values
/// and library heads), its slots' types and its result's (None: unknown, any type allowed).
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub name: String,
    pub args: Vec<Option<Ty>>,
    pub ret: Option<Ty>,
}

/// The operators from (name, arity) heads.
pub fn ops_of(lib: &Library, heads: &[(String, usize)]) -> Vec<Op> {
    heads.iter().map(|(h, a)| Op { name: h.clone(), args: (0..*a).map(|k| arg_ty(lib, h, k)).collect(), ret: head_ret(lib, h) }).collect()
}

/// The token layout: `0` STOP, `1` PICK, `2 + o` operator o; `n_top + j` bank value j;
/// `n_top + bank_max + b` built value b.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Layout {
    pub n_ops: usize,
    pub bank_max: usize,
    pub b_max: usize,
}

pub const STOP: u32 = 0;
pub const PICK: u32 = 1;

impl Layout {
    pub fn n_top(&self) -> usize { 2 + self.n_ops }
    pub fn width(&self) -> usize { self.n_top() + self.bank_max + self.b_max }
    pub fn op(&self, o: usize) -> u32 { (2 + o) as u32 }
    pub fn bank(&self, j: usize) -> u32 { (self.n_top() + j) as u32 }
    pub fn built(&self, b: usize) -> u32 { (self.n_top() + self.bank_max + b) as u32 }
    /// The operator a token names (the inverse of `op`); None for any other token.
    pub fn op_of(&self, t: usize) -> Option<usize> { t.checked_sub(2).filter(|&o| o < self.n_ops) }
    /// The bank value a token names (the inverse of `bank`).
    pub fn bank_of(&self, t: usize) -> Option<usize> { (self.n_top()..self.n_top() + self.bank_max).contains(&t).then(|| t - self.n_top()) }
    /// The built value a token names (the inverse of `built`).
    pub fn built_of(&self, t: usize) -> Option<usize> { (self.n_top() + self.bank_max..self.width()).contains(&t).then(|| t - self.n_top() - self.bank_max) }
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct EnvCfg {
    /// The bank's node cap (the same for training banks, held-out banks and the search).
    pub cap: i64,
    pub bank_max: usize,
    /// Steps per episode (PICKs and applications); also the most values built.
    pub steps: usize,
    pub leave_out_outputs: bool,
    pub fill: FillCfg,
}

impl Default for EnvCfg {
    fn default() -> Self {
        EnvCfg { cap: 20000, bank_max: 4096, steps: 6, leave_out_outputs: true, fill: FillCfg { budget: 256, per_hole: 24, lossy_only: false } }
    }
}

impl EnvCfg {
    pub fn layout(&self, n_ops: usize) -> Layout {
        Layout { n_ops, bank_max: self.bank_max, b_max: self.steps }
    }
}

/// Executions spent on a world (see the module notes).
#[derive(Clone, Copy, Debug, Default, serde::Serialize, PartialEq, Eq)]
pub struct Counts {
    pub step: usize,
    pub fill: usize,
    pub check: usize,
}

impl Counts {
    pub fn total(&self) -> usize { self.step + self.fill + self.check }
}

/// One world of the environment.
pub struct World<'a> {
    pub lib: &'a Library,
    pub ops: &'a [Op],
    pub layout: Layout,
    pub cfg: EnvCfg,
    pub shown: Vec<Pair>,
    pub xs: Vec<Value>,
    pub ty_in: Ty,
    pub ty_out: Ty,
    pub bank: Vec<BankVal>,
    pub bank_nodes: i64,
    /// Bank values left out before the bank's cap (equal to the shown outputs; of the leave-out template).
    pub left_out: (usize, usize),
    /// The enumeration's values equal to the shown outputs, in the bank's order (what plain
    /// enumeration found consistent within the bank's nodes, the whole output scanned, past the
    /// bank's cap too: the `enum_bank` arm and flag). `left_out.0` counts those before the cap.
    pub enumerated: Vec<BankVal>,
    hidden: Vec<Pair>,
    hx: Vec<Value>,
    exec: RefCell<HashMap<String, Vec<Val>>>,
    fills: RefCell<HashMap<String, Option<Lit>>>,
    checks: RefCell<HashMap<String, bool>>,
    pub counts: RefCell<Counts>,
    /// Every execution key touched (a hit or a miss) since the last `take_touched`, and each key's
    /// cost when it was first executed: candidates are re-charged in their draw order from these.
    touched: RefCell<Vec<String>>,
    costs: RefCell<HashMap<String, usize>>,
}

fn types(shown: &[Pair]) -> Option<(Ty, Ty)> {
    super::bank_train::set_types(shown)
}

impl<'a> World<'a> {
    /// The world of `shown` / `hidden` (None when the types are not one int or string input and an
    /// int, string or bool output); `leave_template` is a canonical template (`derive::Canon::text`:
    /// library calls expanded, constants abstracted, commutative arguments sorted) whose bank values
    /// out (reading a2's).
    #[allow(clippy::too_many_arguments)]
    pub fn new(lang: &Lang, lib: &'a Library, ops: &'a [Op], cfg: EnvCfg, shown: &[Pair], hidden: &[Pair], leave_template: Option<(&Canon, &str)>) -> Option<World<'a>> {
        let (ty_in, ty_out) = types(shown)?;
        let (raw, nodes) = world_bank(make_bank(lang, shown, ty_in, ty_out), lib, cfg.cap);
        let mut seen = HashSet::new();
        let mut left_out = (0, 0);
        let mut enumerated = Vec::new();
        let mut bank = Vec::new();
        // the whole enumeration output is scanned for values equal to the shown outputs (SE-4: what
        // plain enumeration found within the bank's nodes, past the bank's cap too); the bank
        // itself stops at `bank_max`
        for b in raw {
            if b.vals.iter().all(|x| *x == Val::Fail) { continue; }
            let equal = cfg.leave_out_outputs && b.vals.len() == shown.len() && b.vals.iter().zip(shown).all(|(v, p)| *v == p.1);
            if bank.len() >= cfg.bank_max {
                if equal { enumerated.push(b); }
                continue;
            }
            if equal { left_out.0 += 1; enumerated.push(b); continue; }
            if let Some((cn, t)) = leave_template {
                if prefix::parse(&b.text).ok().and_then(|l| cn.text(&l)).is_some_and(|x| x == t) { left_out.1 += 1; continue; }
            }
            if !seen.insert(vkey(&b.vals)) { continue; }
            bank.push(b);
        }
        let xs = shown.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
        let hx = hidden.iter().filter_map(|p| p.0.first().and_then(to_value)).collect();
        Some(World { lib, ops, layout: cfg.layout(ops.len()), cfg, shown: shown.to_vec(), xs, ty_in, ty_out, bank, bank_nodes: nodes, left_out, enumerated, hidden: hidden.to_vec(), hx,
                     exec: RefCell::new(HashMap::new()), fills: RefCell::new(HashMap::new()), checks: RefCell::new(HashMap::new()), counts: RefCell::new(Counts::default()), touched: RefCell::new(Vec::new()), costs: RefCell::new(HashMap::new()) })
    }

    /// The same world (bank and pairs) with empty caches and counts: another proposer's copy, so
    /// that no proposer reuses another's executions.
    pub fn fresh(&self) -> World<'a> {
        World { lib: self.lib, ops: self.ops, layout: self.layout, cfg: self.cfg, shown: self.shown.clone(), xs: self.xs.clone(), ty_in: self.ty_in, ty_out: self.ty_out, bank: self.bank.clone(),
                bank_nodes: self.bank_nodes, left_out: self.left_out, enumerated: self.enumerated.clone(), hidden: self.hidden.clone(), hx: self.hx.clone(), exec: RefCell::new(HashMap::new()), fills: RefCell::new(HashMap::new()),
                checks: RefCell::new(HashMap::new()), counts: RefCell::new(Counts::default()), touched: RefCell::new(Vec::new()), costs: RefCell::new(HashMap::new()) }
    }

    /// A program's values on the shown inputs (Noetic's execution; counted once per program).
    pub fn run(&self, text: &str, lit: &Lit) -> Vec<Val> {
        self.touch(format!("s:{text}"), 1);
        if let Some(v) = self.exec.borrow().get(text) { return v.clone(); }
        let v = run_lit(self.lib, lit, &self.xs);
        self.counts.borrow_mut().step += 1;
        self.exec.borrow_mut().insert(text.to_string(), v.clone());
        v
    }

    pub fn shown_match(&self, vals: &[Val]) -> bool {
        vals.len() == self.shown.len() && vals.iter().zip(&self.shown).all(|(a, p)| *a == p.1)
    }

    /// Whether `p` gives every hidden output (a final check, counted once per program).
    pub fn verify_hidden(&self, p: &Lit) -> bool {
        let t = prefix::to_prefix(p).unwrap_or_default();
        self.touch(format!("c:{t}"), 1);
        if let Some(&b) = self.checks.borrow().get(&t) { return b; }
        let v = run_lit(self.lib, p, &self.hx);
        let ok = v.len() == self.hidden.len() && v.iter().zip(&self.hidden).all(|(a, q)| *a == q.1);
        self.counts.borrow_mut().check += 1;
        self.checks.borrow_mut().insert(t, ok);
        ok
    }

    /// Partial credit, on the hidden pairs only: the share of hidden outputs `p`
    /// gives, less the share the best constant output gives, at least 0 (a final check, counted).
    pub fn hidden_share(&self, p: &Lit) -> f64 {
        let v = run_lit(self.lib, p, &self.hx);
        self.counts.borrow_mut().check += 1;
        let n = self.hidden.len().max(1) as f64;
        let got = v.iter().zip(&self.hidden).filter(|(a, q)| **a == q.1).count() as f64 / n;
        let mut freq: HashMap<String, usize> = HashMap::new();
        for q in &self.hidden { *freq.entry(format!("{:?}", q.1)).or_default() += 1; }
        let best = freq.values().copied().max().unwrap_or(0) as f64 / n;
        (got - best).max(0.0)
    }

    /// Fills `p`'s constants from the shown pairs (its own constants first); a template is filled
    /// once per world. Returns the fitted program and the holes.
    pub fn fill(&self, p: &Lit) -> (Option<Lit>, usize) {
        let (sk, orig) = abstract_consts(p);
        let holes = sk.holes.len();
        let key = prefix::to_prefix(&sk.lit).unwrap_or_default();
        if let Some(f) = self.fills.borrow().get(&key) { self.touch(format!("f:{key}"), 0); return (f.clone(), holes); }
        let f = fill_with(self.lib, &sk, &self.shown, &self.cfg.fill, &orig);
        self.touch(format!("f:{key}"), f.executions);
        self.counts.borrow_mut().fill += f.executions;
        self.fills.borrow_mut().insert(key, f.program.clone());
        (f.program, holes)
    }

    /// Records a touched key; `cost` is kept the first time (a hit passes any value).
    fn touch(&self, key: String, cost: usize) {
        self.costs.borrow_mut().entry(key.clone()).or_insert(cost);
        self.touched.borrow_mut().push(key);
    }

    /// The keys touched since the last call.
    pub fn take_touched(&self) -> Vec<String> { std::mem::take(&mut *self.touched.borrow_mut()) }

    /// Executions of `keys` not charged yet (`charged` updated): a candidate's executions re-charged
    /// in draw order, whichever episode of a lockstep group ran them first.
    pub fn charge(&self, keys: &[String], charged: &mut HashSet<String>) -> usize {
        let c = self.costs.borrow();
        keys.iter().filter(|k| charged.insert((*k).clone())).map(|k| c.get(k).copied().unwrap_or(0)).sum()
    }

    /// The executions spent so far on the world.
    pub fn spent(&self) -> Counts { *self.counts.borrow() }

    /// Whether a value of type `have` fits a slot of type `want` (None: any).
    fn fits(want: Option<Ty>, have: Option<Ty>) -> bool {
        want.is_none() || want == have
    }
}

/// A value built in an episode.
#[derive(Clone, Debug)]
pub struct Built {
    pub text: String,
    pub ty: Option<Ty>,
    pub vals: Vec<Val>,
    /// The bank index when PICKed.
    pub bank: Option<usize>,
    /// The built values an application took (empty for a PICK).
    pub args: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Pending {
    Top,
    Bank,
    Slot { op: usize, args: Vec<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum End {
    Matched,
    Stop,
    Budget,
}

/// One episode's state: what the policy reads (no hidden value is ever held here).
#[derive(Clone, Debug)]
pub struct Episode {
    pub built: Vec<Built>,
    pub pending: Pending,
    pub steps: usize,
    pub tokens: Vec<u32>,
    pub end: Option<End>,
    /// Applications a lookahead chose in place of the policy's sampled one (`substitute`).
    pub substituted: usize,
}

impl Default for Episode {
    fn default() -> Self { Episode::new() }
}

impl Episode {
    pub fn new() -> Episode {
        Episode { built: Vec::new(), pending: Pending::Top, steps: 0, tokens: Vec::new(), end: None, substituted: 0 }
    }

    fn slot_ok(_w: &World, b: &Built, want: Option<Ty>) -> bool {
        World::fits(want, b.ty) && !b.vals.iter().all(|x| *x == Val::Fail)
    }

    /// The allowed tokens at the pending decision (all false once ended).
    pub fn mask(&self, w: &World) -> Vec<bool> {
        let lay = w.layout;
        let mut m = vec![false; lay.width()];
        if self.end.is_some() { return m; }
        let room = self.steps < w.cfg.steps && self.built.len() < lay.b_max;
        match &self.pending {
            Pending::Top => {
                m[STOP as usize] = true;
                m[PICK as usize] = room && !w.bank.is_empty();
                for (o, op) in w.ops.iter().enumerate() {
                    m[lay.op(o) as usize] = room && op.args.iter().all(|&t| self.built.iter().any(|b| Self::slot_ok(w, b, t)));
                }
            }
            Pending::Bank => for j in 0..w.bank.len() { m[lay.bank(j) as usize] = true; },
            Pending::Slot { op, args } => {
                let want = w.ops[*op].args[args.len()];
                for (b, x) in self.built.iter().enumerate() { m[lay.built(b) as usize] = Self::slot_ok(w, x, want); }
            }
        }
        m
    }

    fn push(&mut self, w: &World, b: Built) {
        let matched = w.shown_match(&b.vals);
        self.built.push(b);
        self.steps += 1;
        if matched { self.end = Some(End::Matched); } else if self.steps >= w.cfg.steps { self.end = Some(End::Budget); }
    }

    /// Takes token `t` (it must be allowed by `mask`).
    pub fn step(&mut self, w: &World, t: u32) -> Result<(), String> {
        let m = self.mask(w);
        if !m.get(t as usize).copied().unwrap_or(false) { return Err(format!("token {t} is not allowed at {:?}", self.pending)); }
        self.tokens.push(t);
        let lay = w.layout;
        let t = t as usize;
        match self.pending.clone() {
            Pending::Top => {
                if t == STOP as usize { self.end = Some(End::Stop); }
                else if t == PICK as usize { self.pending = Pending::Bank; }
                else { self.pending = Pending::Slot { op: lay.op_of(t).ok_or_else(|| format!("token {t} is not an operator"))?, args: Vec::new() }; }
            }
            Pending::Bank => {
                let j = lay.bank_of(t).ok_or_else(|| format!("token {t} is not a bank value"))?;
                let v = &w.bank[j];
                self.pending = Pending::Top;
                self.push(w, Built { text: v.text.clone(), ty: Some(v.ty), vals: v.vals.clone(), bank: Some(j), args: Vec::new() });
            }
            Pending::Slot { op, mut args } => {
                args.push(lay.built_of(t).ok_or_else(|| format!("token {t} is not a built value"))?);
                if args.len() < w.ops[op].args.len() {
                    self.pending = Pending::Slot { op, args };
                } else {
                    self.pending = Pending::Top;
                    let o = &w.ops[op];
                    let text = format!("({} {})", o.name, args.iter().map(|&b| self.built[b].text.as_str()).collect::<Vec<_>>().join(" "));
                    let lit = prefix::parse(&text)?;
                    let vals = w.run(&text, &lit);
                    let ty = o.ret.or_else(|| out_ty(vals.iter()));
                    self.push(w, Built { text, ty, vals, bank: None, args: args.clone() });
                }
            }
        }
        Ok(())
    }

    /// At a pending slot decision whose token `last` would complete the application, takes the
    /// application (`op`, `args`) in its place (a lookahead's choice): the partial application's
    /// tokens are withdrawn and the substitute is stepped from the top (executed by Noetic as any
    /// application). Counted in `substituted` when it differs from the completed one.
    pub fn substitute(&mut self, w: &World, last: u32, op: usize, args: &[usize]) -> Result<(), String> {
        let Pending::Slot { op: op0, args: a0 } = self.pending.clone() else { return Err("not at a slot decision".into()) };
        let lay = w.layout;
        let mut full = a0.clone();
        // a token that is not a built value never equals the completed application
        full.push(lay.built_of(last as usize).unwrap_or(usize::MAX));
        if op0 == op && full == args { return self.step(w, last); }
        // the substitute is checked on a copy first (the mask at every token), so a refused one
        // leaves the episode as it was
        let mut e = self.clone();
        e.tokens.truncate(e.tokens.len() - (1 + a0.len()));
        e.pending = Pending::Top;
        if !e.mask(w)[lay.op(op) as usize] || args.len() != w.ops[op].args.len() { return Err("the substitute is not allowed".into()); }
        let mut probe = e.clone();
        probe.pending = Pending::Slot { op, args: Vec::new() };
        for &b in args {
            if !probe.mask(w).get(lay.built(b) as usize).copied().unwrap_or(false) { return Err("a substitute's slot is not allowed".into()); }
            if let Pending::Slot { args: a, .. } = &mut probe.pending { a.push(b); }
            if probe.pending.clone() == (Pending::Slot { op, args: args.to_vec() }) { break; }
        }
        e.step(w, lay.op(op))?;
        for &b in args { e.step(w, lay.built(b))?; }
        e.substituted += 1;
        *self = e;
        Ok(())
    }
}

/// An episode's candidate after `finish`.
#[derive(Clone, Debug, Default)]
pub struct Candidate {
    /// The candidate's key before fill (its text), None when the episode built nothing of the
    /// output type.
    pub key: Option<String>,
    /// The program checked (filled when it was filled).
    pub program: Option<Lit>,
    pub matched: bool,
    pub filled: bool,
    pub shown: bool,
    pub hidden: bool,
    pub holes: usize,
    pub steps: usize,
    /// Executions this episode added on the world (fill and checks included).
    pub execs: usize,
    /// The candidate's value was built by an application over two or more distinct built values
    /// somewhere below it (else it is a bank value, or applications over one value each).
    pub app2: bool,
    /// The episode's applications and PICKs, and the applications a lookahead substituted (the
    /// readout's credit on application steps, apart from picks).
    pub apps: usize,
    pub picks: usize,
    pub substituted: usize,
}

impl Candidate {
    /// Solved unfilled: matched by the steps and verified on the hidden pairs.
    pub fn solved_unfilled(&self) -> bool { self.matched && self.hidden }
    /// Solved (filled results): shown and hidden pass after Noetic's fill.
    pub fn solved(&self) -> bool { self.shown && self.hidden }
    pub fn overfit(&self) -> bool { self.shown && !self.hidden }
}

/// Ends an episode (STOP, budget or matched) and runs Noetic's final steps: see the module notes.
/// `before` is the world's spent executions when the episode began.
fn app2(ep: &Episode, b: usize) -> bool {
    let x = &ep.built[b];
    let mut d = x.args.clone();
    d.sort();
    d.dedup();
    d.len() >= 2 || x.args.iter().any(|&a| a < b && app2(ep, a))
}

pub fn finish(w: &World, ep: &Episode, before: Counts) -> Candidate {
    let mut c = Candidate { steps: ep.steps, ..Default::default() };
    let src = if ep.end == Some(End::Matched) { ep.built.len().checked_sub(1) } else { ep.built.iter().rposition(|b| b.ty == Some(w.ty_out)) };
    c.app2 = src.is_some_and(|b| app2(ep, b));
    c.apps = ep.built.iter().filter(|b| b.bank.is_none()).count();
    c.picks = ep.built.len() - c.apps;
    c.substituted = ep.substituted;
    if ep.end == Some(End::Matched) {
        let b = ep.built.last().unwrap();
        if let Ok(p) = prefix::parse(&b.text) {
            c.key = Some(b.text.clone());
            c.matched = true;
            c.shown = true;
            c.hidden = w.verify_hidden(&p);
            c.program = Some(p);
        }
    } else if let Some(b) = ep.built.iter().rev().find(|b| b.ty == Some(w.ty_out)) {
        if let Ok(p) = prefix::parse(&b.text) {
            c.key = Some(b.text.clone());
            let (sk, _) = abstract_consts(&p);
            if !sk.holes.is_empty() {
                let (f, holes) = w.fill(&p);
                c.holes = holes;
                if let Some(q) = f {
                    c.filled = true;
                    c.shown = true;
                    c.hidden = w.verify_hidden(&q);
                    c.program = Some(q);
                }
            }
            if c.program.is_none() { c.program = Some(p); }
        }
    }
    let now = w.spent();
    c.execs = now.total() - before.total();
    c
}

fn is_leaf(l: &Lit) -> bool {
    match l {
        Lit::Tuple(v) => matches!(v.first().and_then(Lit::as_str), Some("var" | "const") | None),
        _ => true,
    }
}

fn const_ty(l: &Lit) -> Option<Ty> {
    let (sk, _) = abstract_consts(l);
    sk.holes.first().copied().filter(|_| sk.holes.len() == 1 && is_leaf(l))
}

/// A training program as the steps that build it bottom-up (the warm start's rows, the design):
/// top-down, a sub-program whose values on the shown inputs are a bank value's is PICKed (an
/// earlier built value of the same text is reused); a constant not in the bank is stood in by the
/// bank's first constant of its type (Noetic's fill sets it); any other node is an operator over
/// its children, built first. The episode ends matched, or by STOP after the root. Every step runs
/// in the environment (every prefix executed). Err names why a program has no steps here.
pub fn linearise(w: &World, program: &Lit) -> Result<Episode, String> {
    let mut ep = Episode::new();
    let mut by_val: HashMap<String, usize> = HashMap::new();
    for (j, b) in w.bank.iter().enumerate() { by_val.entry(vkey(&b.vals)).or_insert(j); }
    let lay = w.layout;
    fn go(w: &World, ep: &mut Episode, by_val: &HashMap<String, usize>, lay: Layout, n: &Lit, root: bool) -> Result<usize, String> {
        if ep.end == Some(End::Matched) { return Ok(ep.built.len() - 1); }
        let text = prefix::to_prefix(n)?;
        if let Some(b) = ep.built.iter().position(|b| b.text == text) { return Ok(b); }
        let vals = run_lit(w.lib, n, &w.xs);
        if !root || !w.cfg.leave_out_outputs {
            if let Some(&j) = by_val.get(&vkey(&vals)) {
                if ep.end == Some(End::Matched) { return Ok(ep.built.len() - 1); }
                if ep.end.is_some() { return Err("budget".into()); }
                if let Some(b) = ep.built.iter().position(|b| b.bank == Some(j)) { return Ok(b); }
                ep.step(w, PICK).map_err(|_| "budget".to_string())?;
                ep.step(w, lay.bank(j))?;
                return Ok(ep.built.len() - 1);
            }
        }
        if is_leaf(n) {
            let t = const_ty(n).ok_or_else(|| "a leaf not in the bank".to_string())?;
            let j = w.bank.iter().position(|b| prefix::parse(&b.text).is_ok_and(|l| is_leaf(&l) && const_ty(&l) == Some(t))).ok_or("no bank constant of the type")?;
            if let Some(b) = ep.built.iter().position(|b| b.bank == Some(j)) { return Ok(b); }
            ep.step(w, PICK).map_err(|_| "budget".to_string())?;
            ep.step(w, lay.bank(j))?;
            return Ok(ep.built.len() - 1);
        }
        let Lit::Tuple(v) = n else { return Err("not a node".into()) };
        let head = v[0].as_str().ok_or("no head")?;
        if head == "lam" { return Err("a lambda outside the bank".into()); }
        let o = w.ops.iter().position(|o| o.name == head && o.args.len() == v.len() - 1).ok_or_else(|| format!("head {head} is not an operator of the action space"))?;
        let mut kids = Vec::new();
        for c in &v[1..] {
            kids.push(go(w, ep, by_val, lay, c, false)?);
            // a sub-program already gives the shown outputs: the episode is a matched one
            if ep.end == Some(End::Matched) { return Ok(ep.built.len() - 1); }
        }
        if ep.end.is_some() { return Err("budget".into()); }
        ep.step(w, lay.op(o)).map_err(|_| "budget or slot type".to_string())?;
        for k in kids { ep.step(w, lay.built(k)).map_err(|e| format!("slot: {e}"))?; }
        Ok(ep.built.len() - 1)
    }
    go(w, &mut ep, &by_val, lay, program, true)?;
    if ep.end.is_none() { ep.step(w, STOP)?; }
    Ok(ep)
}

/// The no-model stepwise search in cost order: candidate trees over the bank (the
/// same pool and interface) by their node count (a bank value or an application is one step; a
/// value built twice is built once, so a tree's steps are at most its nodes), then by the sum of
/// its leaves' bank ranks (the bank's cost order), then by shape; for each leaf tuple every
/// operator assignment in turn (round-robin over operators), typed. Each tree is the token
/// sequence that builds it, run through the environment like any proposer's episode; no model
/// enters the order. Returns at most `n_max` sequences.
pub fn cost_order(w: &World, n_max: usize) -> Vec<Vec<u32>> {
    #[derive(Clone, Debug)]
    enum Sh { L, N(usize, Vec<Sh>) }
    fn leaves(s: &Sh) -> usize { match s { Sh::L => 1, Sh::N(_, k) => k.iter().map(leaves).sum() } }
    fn opn(s: &Sh) -> usize { match s { Sh::L => 0, Sh::N(_, k) => 1 + k.iter().map(opn).sum::<usize>() } }
    // shapes of n nodes over the operators' arities
    let mut arities: Vec<usize> = w.ops.iter().map(|o| o.args.len()).filter(|&a| a > 0).collect();
    arities.sort();
    arities.dedup();
    let mut by_n: Vec<Vec<Sh>> = vec![Vec::new(), vec![Sh::L]];
    for n in 2..=w.cfg.steps {
        let mut v = Vec::new();
        for &a in &arities {
            for sp in splits(n - 1, a) {
                let mut combos: Vec<Vec<Sh>> = vec![vec![]];
                for &m in &sp {
                    let mut next = Vec::new();
                    for c in &combos { for sh in &by_n[m] { let mut x = c.clone(); x.push(sh.clone()); next.push(x); } }
                    combos = next;
                }
                v.extend(combos.into_iter().map(|k| Sh::N(a, k)));
            }
        }
        by_n.push(v);
    }
    let nb = w.bank.len();
    let lay = w.layout;
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if nb == 0 { return out; }
    // fills a shape with leaf ranks and operators; returns the tree's (text, type) or None when a
    // slot's type does not fit
    fn build(w: &World, s: &Sh, lv: &[usize], ov: &[usize], li: &mut usize, oi: &mut usize, toks: &mut Vec<(String, Option<usize>, Vec<String>)>) -> Option<(String, Option<Ty>)> {
        match s {
            Sh::L => {
                let j = lv[*li];
                *li += 1;
                let b = &w.bank[j];
                if !toks.iter().any(|t| t.0 == b.text) { toks.push((b.text.clone(), Some(j), Vec::new())); }
                Some((b.text.clone(), Some(b.ty)))
            }
            Sh::N(_, kids) => {
                let o = &w.ops[ov[*oi]];
                *oi += 1;
                let mut args = Vec::new();
                for (k, c) in kids.iter().enumerate() {
                    let (t, ty) = build(w, c, lv, ov, li, oi, toks)?;
                    if !World::fits(o.args[k], ty) { return None; }
                    args.push(t);
                }
                let text = format!("({} {})", o.name, args.join(" "));
                if !toks.iter().any(|t| t.0 == text) { toks.push((text.clone(), None, args)); }
                Some((text, o.ret))
            }
        }
    }
    fn op_slots(s: &Sh, out: &mut Vec<usize>) { if let Sh::N(a, k) = s { out.push(*a); for c in k { op_slots(c, out); } } }
    for n in 1..=w.cfg.steps {
        let shapes = &by_n[n];
        let max_r = shapes.iter().map(|s| leaves(s) * (nb - 1)).max().unwrap_or(0);
        for r in 0..=max_r {
            for sh in shapes {
                let k = leaves(sh);
                if r > k * (nb - 1) { continue; }
                let mut slots = Vec::new();
                op_slots(sh, &mut slots);
                let lists: Vec<Vec<usize>> = slots.iter().map(|&a| (0..w.ops.len()).filter(|&o| w.ops[o].args.len() == a).collect()).collect();
                if lists.iter().any(|l| l.is_empty()) || opn(sh) != slots.len() { continue; }
                // leaf rank tuples summing to r, in lexicographic order
                let mut lv = vec![0usize; k];
                let mut comps: Vec<Vec<usize>> = Vec::new();
                fn comp(i: usize, left: usize, nb: usize, lv: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
                    if i + 1 == lv.len() { if left < nb { lv[i] = left; out.push(lv.clone()); } return; }
                    for x in 0..=left.min(nb - 1) { lv[i] = x; comp(i + 1, left - x, nb, lv, out); }
                }
                comp(0, r, nb, &mut lv, &mut comps);
                for leaf in comps {
                    let mut oi_idx = vec![0usize; slots.len()];
                    'ops: loop {
                        let ov: Vec<usize> = oi_idx.iter().enumerate().map(|(q, &x)| lists[q][x]).collect();
                        let mut toks = Vec::new();
                        if let Some((text, ty)) = build(w, sh, &leaf, &ov, &mut 0, &mut 0, &mut toks) {
                            let fits = ty.is_none_or(|t| t == w.ty_out);
                            if fits && toks.len() <= w.cfg.steps && seen.insert(text.clone()) {
                                let mut seq = Vec::new();
                                let ix: HashMap<String, usize> = toks.iter().enumerate().map(|(i, t)| (t.0.clone(), i)).collect();
                                for (t, bank, args) in &toks {
                                    match bank {
                                        Some(j) => { seq.push(PICK); seq.push(lay.bank(*j)); }
                                        None => {
                                            let head = t[1..].split(' ').next().unwrap_or("");
                                            let o = w.ops.iter().position(|o| o.name == head && o.args.len() == args.len()).unwrap();
                                            seq.push(lay.op(o));
                                            seq.extend(args.iter().map(|x| lay.built(ix[x])));
                                        }
                                    }
                                }
                                seq.push(STOP);
                                out.push(seq);
                                if out.len() >= n_max { return out; }
                            }
                        }
                        let mut q = slots.len();
                        loop {
                            if q == 0 { break 'ops; }
                            q -= 1;
                            oi_idx[q] += 1;
                            if oi_idx[q] < lists[q].len() { continue 'ops; }
                            oi_idx[q] = 0;
                        }
                    }
                }
            }
        }
    }
    out
}

fn splits(total: usize, a: usize) -> Vec<Vec<usize>> {
    if a == 0 { return if total == 0 { vec![vec![]] } else { vec![] }; }
    if total < a { return vec![]; }
    let mut out = Vec::new();
    for first in 1..=total - (a - 1) {
        for mut rest in splits(total - first, a - 1) {
            rest.insert(0, first);
            out.push(rest);
        }
    }
    out
}

/// Replays a token sequence as an episode (a token the mask refuses ends it as STOP; a sequence
/// that runs out ends it as STOP).
pub fn replay(w: &World, toks: &[u32]) -> Episode {
    let mut ep = Episode::new();
    for &t in toks {
        if ep.end.is_some() { break; }
        if ep.step(w, t).is_err() { ep.end = Some(End::Stop); break; }
    }
    if ep.end.is_none() { ep.end = Some(End::Stop); }
    ep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_of<'a>(lang: &'a Lang<'a>, lib: &'a Library, ops: &'a [Op], f: impl Fn(i64) -> i64, hidden_f: impl Fn(i64) -> i64) -> World<'a> {
        let shown: Vec<Pair> = (1..=8).map(|x| (vec![Val::Int(x)], Val::Int(f(x)))).collect();
        let hidden: Vec<Pair> = (20..=27).map(|x| (vec![Val::Int(x)], Val::Int(hidden_f(x)))).collect();
        let cfg = EnvCfg { cap: 300, bank_max: 64, steps: 5, ..EnvCfg::default() };
        World::new(lang, lib, ops, cfg, &shown, &hidden, None).unwrap()
    }

    /// SE-11: token decoding lives in `Layout` alone (its inverses round-trip every token class
    /// and refuse the others), and the environment and the lookahead decode through it, not by
    /// the layout's offsets written out.
    #[test]
    fn tokens_decode_through_the_layout_se11() {
        let lay = Layout { n_ops: 3, bank_max: 5, b_max: 4 };
        for o in 0..3 { assert_eq!(lay.op_of(lay.op(o) as usize), Some(o)); }
        for j in 0..5 { assert_eq!(lay.bank_of(lay.bank(j) as usize), Some(j)); }
        for b in 0..4 { assert_eq!(lay.built_of(lay.built(b) as usize), Some(b)); }
        for t in 0..lay.width() + 2 {
            let n = [lay.op_of(t).is_some(), lay.bank_of(t).is_some(), lay.built_of(t).is_some()].iter().filter(|x| **x).count();
            assert_eq!(n, usize::from((2..lay.width()).contains(&t)), "token {t}");
        }
        for (f, src) in [("step_env.rs", include_str!("step_env.rs")), ("step_look.rs", include_str!("step_look.rs"))] {
            for pat in ["t - 2", "- lay.n_top()", "wrapping_sub(lay.n_top()"] {
                let n = src.lines().filter(|l| !l.contains("for pat in") && l.contains(pat)).count();
                assert_eq!(n, 0, "{f} decodes a token by the layout's offsets: {pat:?}");
            }
        }
    }

    fn ops(lib: &Library) -> Vec<Op> {
        ops_of(lib, &[("add".into(), 2), ("mul".into(), 2), ("neg".into(), 1)])
    }

    /// Two worlds that differ only in their hidden pairs give the same states, masks and built
    /// values at every step: no hidden value enters the state.
    #[test]
    fn hidden_values_never_in_state() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops(&lib);
        let a = world_of(&lang, &lib, &ops, |x| 3 * x * x + 1, |x| 3 * x * x + 1);
        let b = world_of(&lang, &lib, &ops, |x| 3 * x * x + 1, |x| -777 * x);
        assert_eq!(a.bank.iter().map(|v| &v.text).collect::<Vec<_>>(), b.bank.iter().map(|v| &v.text).collect::<Vec<_>>());
        let p = prefix::parse("(add (mul (mul h0 h0) 3) 1)").unwrap();
        let (ea, eb) = (linearise(&a, &p), linearise(&b, &p));
        let (ea, eb) = (ea.unwrap(), eb.unwrap());
        assert_eq!(ea.tokens, eb.tokens);
        for (x, y) in ea.built.iter().zip(&eb.built) {
            assert_eq!(x.vals, y.vals);
            assert_eq!(x.vals.len(), 8);
        }
        let (ca, cb) = (finish(&a, &ea, Counts::default()), finish(&b, &eb, Counts::default()));
        assert!(ca.solved() && cb.overfit(), "the hidden pairs decide only the final check");
    }

    /// SE-4: the enumerable values are read from the whole enumeration output, not only up to the
    /// bank's cap: with a cap of one value, x * x (enumerated after the identity) is still found.
    #[test]
    fn enumerable_scans_the_whole_enumeration_se4() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops(&lib);
        let shown: Vec<Pair> = (1..=8).map(|x| (vec![Val::Int(x)], Val::Int(x * x))).collect();
        let hidden: Vec<Pair> = (20..=27).map(|x| (vec![Val::Int(x)], Val::Int(x * x))).collect();
        let full = World::new(&lang, &lib, &ops, EnvCfg { cap: 300, bank_max: 64, steps: 5, ..EnvCfg::default() }, &shown, &hidden, None).unwrap();
        let one = World::new(&lang, &lib, &ops, EnvCfg { cap: 300, bank_max: 1, steps: 5, ..EnvCfg::default() }, &shown, &hidden, None).unwrap();
        assert_eq!(one.bank.len(), 1);
        assert!(!full.enumerated.is_empty(), "x * x is enumerated");
        assert!(!one.enumerated.is_empty() && one.left_out.0 == 0, "found past the cap: {} values, {} before it", one.enumerated.len(), one.left_out.0);
        assert!(one.enumerated.len() >= full.enumerated.len(), "{} against {}", one.enumerated.len(), full.enumerated.len());
        assert_eq!(one.bank_nodes, full.bank_nodes, "the same enumeration charged");
    }

    /// Executions: an application runs once per world (cached), a final check once per program,
    /// a fill's executions once per template; PICKs cost nothing.
    #[test]
    fn execution_counting() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops(&lib);
        let w = world_of(&lang, &lib, &ops, |x| x * x + 5, |x| x * x + 5);
        let lay = w.layout;
        let h0 = w.bank.iter().position(|b| b.text == "h0").unwrap();
        let toks = vec![PICK, lay.bank(h0), lay.op(1), lay.built(0), lay.built(0)];
        let e1 = replay(&w, &toks);
        assert_eq!(w.spent(), Counts { step: 1, fill: 0, check: 0 });
        let _ = replay(&w, &toks);
        assert_eq!(w.spent().step, 1, "cached");
        let c0 = w.spent();
        let cand = finish(&w, &e1, c0);
        assert_eq!(cand.key.as_deref(), Some("(mul h0 h0)"));
        assert!(!cand.shown && cand.execs == 0, "no constants: no fill, no check");
        // a program with a constant is filled once per template, checked once per program
        let five = w.bank.iter().position(|b| b.text == "5");
        let c = w.bank.iter().position(|b| prefix::parse(&b.text).is_ok_and(|l| is_leaf(&l) && const_ty(&l) == Some(Ty::Int))).unwrap();
        let k = five.unwrap_or(c);
        let toks2 = vec![PICK, lay.bank(h0), lay.op(1), lay.built(0), lay.built(0), PICK, lay.bank(k), lay.op(0), lay.built(1), lay.built(2)];
        let e2 = replay(&w, &toks2);
        let before = w.spent();
        let c2 = finish(&w, &e2, before);
        assert!(c2.solved(), "{c2:?}");
        assert_eq!(c2.execs, w.spent().total() - before.total());
        let again = finish(&w, &e2, w.spent());
        assert_eq!(again.execs, 0, "fill and check cached");
        assert!(c2.matched == five.is_some());
    }

    #[test]
    fn masks_and_budget() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops(&lib);
        let w = world_of(&lang, &lib, &ops, |x| 2 * x + 1, |x| 2 * x + 1);
        let ep = Episode::new();
        let m = ep.mask(&w);
        assert!(m[STOP as usize] && m[PICK as usize] && !m[w.layout.op(0) as usize], "no operator before a value is built");
        assert!(!w.bank.iter().any(|b| w.shown_match(&b.vals)), "values equal to the shown outputs are left out");
        let toks: Vec<u32> = (0..5).flat_map(|_| [PICK, w.layout.bank(0)]).collect();
        let e = replay(&w, &toks);
        assert_eq!(e.end, Some(End::Budget));
        assert_eq!(e.steps, 5);
        let co = cost_order(&w, 50);
        assert!(!co.is_empty() && co.iter().all(|t| *t.last().unwrap() == STOP));
    }
}
