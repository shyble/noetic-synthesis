//! One-step lookahead arms of the stepwise readout (step 1 of the step-effect predictor, plan
//! 2026-10-31; no training, no new weights). Proposing side only: a lookahead only orders which
//! operator application an episode takes next; Noetic executes every step taken and decides every
//! outcome, and no lookahead value enters admission.
//!
//! The warm-start policy samples every token as it does alone. When its sampled tokens would
//! complete an operator application a* (the operator and its slot fillers), the lookahead reads the
//! candidate applications at that state (the operator and fillers jointly) and takes the one with
//! the best score in a*'s place (`Episode::substitute`); PICKs and the top decisions (STOP, PICK,
//! apply) stay the policy's. Candidates: the top `m` applications by the policy's joint
//! log-probability (a beam over the operator and slot pointers, `Order::Policy`) or the first `m`
//! in cost order (`Order::Cost`: result nodes, then the leaves' bank ranks, then operator and slot
//! order, as `step_env::cost_order`), always with a*, without applications whose value the episode
//! has already built. Scores (higher is closer), each against E′ of the shown pairs (the EMA target,
//! unit):
//! - `Score::Oracle`: every candidate executed for real on the shown inputs (`World::run`: counted
//!   in `Counts` under the same caching rule as every step), cos of its E′; the upper bound;
//! - `Score::B0`: the composition predictor (`Host::compose`) on the operator's token and the slot
//!   fillers' E (the online encoder, as given; the predictor's training input), cos of its
//!   predicted E′; no candidate executed (only the chosen one, as a step);
//! - `Score::Static`: the mean over the distinct fillers of cos of their own E′ (no
//!   action-conditioned prediction); no candidate executed.
//!
//! λ: with `lam = None` the best-scored candidate is taken (ties in candidate order); with
//! `lam = Some(x)` a* is replaced only when x · (best score − a*'s score) > 1, so `Some(0.0)` is the
//! policy alone (no candidate is read).

use std::cell::RefCell;
use std::collections::HashMap;

use super::comp::SLOTS;
use super::comp_readout::{embed, embed_raw, Host};
use super::readout::Loaded;
use super::step_env::{Built, Episode, Pending, World};
use super::step_policy::{logits, PolDims, Pos, Reads};
use super::tasks::Pair;
use crate::nn::VarMap;
use crate::disc::prefix;
use crate::wm::value::Val;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Score {
    Oracle,
    B0,
    Static,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Order {
    Policy,
    Cost,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct LookCfg {
    pub score: Score,
    pub order: Order,
    pub m: usize,
    pub lam: Option<f64>,
}

impl LookCfg {
    /// An arm's lookahead from its base name (`la_oracle`, `la_oracle_cost`, `la_b0`, `la_static`).
    pub fn of(base: &str, m: usize, lam: Option<f64>) -> Option<LookCfg> {
        let (score, order) = match base {
            "la_oracle" => (Score::Oracle, Order::Policy),
            "la_oracle_cost" => (Score::Oracle, Order::Cost),
            "la_b0" => (Score::B0, Order::Policy),
            "la_static" => (Score::Static, Order::Policy),
            _ => return None,
        };
        Some(LookCfg { score, order, m, lam })
    }
}

/// An application: operator index and slot fillers (built-value indices).
pub type App = (usize, Vec<usize>);

/// The encoder reads a lookahead uses: E′ (unit) of values' pairs on the shown inputs, and E (as
/// the encoder gives it) of sets of pairs.
pub type EvFn<'a> = Box<dyn Fn(&[Built]) -> Vec<Vec<f32>> + 'a>;
pub type RawFn<'a> = Box<dyn Fn(&[Vec<Pair>]) -> Vec<Vec<f32>> + 'a>;

/// One world's lookahead (its caches and counters).
pub struct Look<'a> {
    pub cfg: LookCfg,
    ev: EvFn<'a>,
    raw_fn: RawFn<'a>,
    host: Option<&'a Host>,
    shown: Vec<Pair>,
    /// E′ of the shown pairs (unit).
    pub es: Vec<f32>,
    head_id: Vec<Option<u32>>,
    raw: RefCell<HashMap<String, Vec<f32>>>,
    /// Encoder forward passes of the lookahead (E′ of the shown pairs, E of fillers for b0;
    /// candidates' E′ go through the policy's reads and are counted there).
    pub forwards: RefCell<usize>,
    /// Application decisions read, and those where the lookahead took another application.
    pub decisions: RefCell<usize>,
    pub changed: RefCell<usize>,
    /// Candidate applications scored.
    pub scored: RefCell<usize>,
    /// Applications first executed by the oracle's scoring and not taken at that decision: the
    /// lookahead-only executions (a diagnostic: the oracle's cost counting its chosen steps only
    /// is its executions less these, a lower bound, and not an achievable arm).
    pub look_only: RefCell<std::collections::HashSet<String>>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

fn log_softmax_over(v: &[f32], ok: &[usize]) -> Vec<(usize, f32)> {
    let mx = ok.iter().map(|&i| v[i]).fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = ok.iter().map(|&i| (v[i] - mx).exp()).sum::<f32>().ln() + mx;
    ok.iter().map(|&i| (i, v[i] - z)).collect()
}

impl<'a> Look<'a> {
    /// A world's lookahead on the frozen encoder `l`; candidates' E′ through the policy's reads `r`.
    pub fn new(l: &'a Loaded, r: &'a Reads<'a>, w: &World, cfg: LookCfg, host: Option<&'a Host>) -> Look<'a> {
        let es = embed(&l.target, &l.header.dims, &[w.shown.clone()]).remove(0);
        let ids: HashMap<&str, u32> = l.table.vocab.names().iter().enumerate().map(|(i, n)| (n.as_str(), i as u32)).collect();
        let head_id = w.ops.iter().map(|o| ids.get(o.name.as_str()).copied()).collect();
        Look::with(w, cfg, es, head_id, host, Box::new(move |b: &[Built]| r.value_ev(b)), Box::new(move |s: &[Vec<Pair>]| embed_raw(&l.vars, &l.header.dims, s)))
    }

    /// A lookahead from its parts: E′ of the shown pairs, each operator's token id, and the reads.
    pub fn with(w: &World, cfg: LookCfg, es: Vec<f32>, head_id: Vec<Option<u32>>, host: Option<&'a Host>, ev: EvFn<'a>, raw_fn: RawFn<'a>) -> Look<'a> {
        Look { cfg, ev, raw_fn, host, shown: w.shown.clone(), es, head_id, raw: RefCell::new(HashMap::new()), forwards: RefCell::new(1), decisions: RefCell::new(0), changed: RefCell::new(0), scored: RefCell::new(0), look_only: RefCell::new(std::collections::HashSet::new()) }
    }

    /// Whether the episode's pending decision is an application's last slot.
    pub fn completes(&self, w: &World, ep: &Episode) -> bool {
        matches!(&ep.pending, Pending::Slot { op, args } if args.len() + 1 == w.ops[*op].args.len())
    }

    fn text(w: &World, ep: &Episode, a: &App) -> String {
        format!("({} {})", w.ops[a.0].name, a.1.iter().map(|&b| ep.built[b].text.as_str()).collect::<Vec<_>>().join(" "))
    }

    /// The allowed fillers of each slot of operator `op` at the episode's state.
    fn slot_sets(w: &World, top: &Episode, op: usize) -> Vec<Vec<usize>> {
        let lay = w.layout;
        (0..w.ops[op].args.len()).map(|k| {
            let mut e = top.clone();
            e.pending = Pending::Slot { op, args: vec![0; k] };
            let m = e.mask(w);
            (0..top.built.len()).filter(|&b| m[lay.built(b) as usize]).collect()
        }).collect()
    }

    /// The top `m` applications by the policy's joint log-probability (a beam).
    fn by_policy(&self, w: &World, r: &Reads, pd: &PolDims, m: &VarMap, top: &Episode) -> Vec<App> {
        let lay = w.layout;
        let pos = |e: &Episode| -> Pos { r.position(w, e, pd) };
        let p0 = pos(top);
        let lg = logits(m, pd, &[], 0, &[&p0]).untracked().to_vec();
        let ops_ok: Vec<usize> = (0..w.ops.len()).filter(|&o| p0.mask[lay.op(o) as usize]).map(|o| lay.op(o) as usize).collect();
        if ops_ok.is_empty() { return Vec::new(); }
        let mut hyps: Vec<(usize, Vec<usize>, f32)> = log_softmax_over(&lg, &ops_ok).into_iter().filter_map(|(t, lp)| Some((lay.op_of(t)?, Vec::new(), lp))).collect();
        let key = |h: &(usize, Vec<usize>, f32)| h.2;
        hyps.sort_by(|a, b| key(b).total_cmp(&key(a)).then(a.0.cmp(&b.0)));
        hyps.truncate(self.cfg.m);
        loop {
            let open: Vec<usize> = (0..hyps.len()).filter(|&i| hyps[i].1.len() < w.ops[hyps[i].0].args.len()).collect();
            if open.is_empty() { break; }
            let eps: Vec<Episode> = open.iter().map(|&i| { let mut e = top.clone(); e.pending = Pending::Slot { op: hyps[i].0, args: hyps[i].1.clone() }; e }).collect();
            let ps: Vec<Pos> = eps.iter().map(pos).collect();
            let refs: Vec<&Pos> = ps.iter().collect();
            let v = logits(m, pd, &[], 0, &refs).untracked().to_vec();
            let width = lay.width();
            let mut next: Vec<(usize, Vec<usize>, f32)> = (0..hyps.len()).filter(|i| !open.contains(i)).map(|i| hyps[i].clone()).collect();
            for (q, &i) in open.iter().enumerate() {
                let row = &v[q * width..(q + 1) * width];
                let ok: Vec<usize> = (0..top.built.len()).map(|b| lay.built(b) as usize).filter(|&t| ps[q].mask[t]).collect();
                for (t, lp) in log_softmax_over(row, &ok) {
                    let Some(b) = lay.built_of(t) else { continue };
                    let mut a = hyps[i].1.clone();
                    a.push(b);
                    next.push((hyps[i].0, a, hyps[i].2 + lp));
                }
            }
            next.sort_by(|a, b| key(b).total_cmp(&key(a)).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            next.truncate(self.cfg.m);
            hyps = next;
        }
        hyps.into_iter().map(|(o, a, _)| (o, a)).collect()
    }

    /// The first `m` applications in cost order (no model).
    pub fn by_cost(&self, w: &World, top: &Episode) -> Vec<App> {
        let lay = w.layout;
        let mask = top.mask(w);
        // each built value's (nodes, sum of leaf bank ranks), as the cost-order search counts them
        let mut cost: Vec<(usize, usize)> = Vec::new();
        for b in &top.built {
            cost.push(match b.bank { Some(j) => (1, j), None => b.args.iter().fold((1, 0), |acc, &a| (acc.0 + cost[a].0, acc.1 + cost[a].1)) });
        }
        let mut all: Vec<((usize, usize), App)> = Vec::new();
        for o in 0..w.ops.len() {
            if !mask[lay.op(o) as usize] { continue; }
            let sets = Self::slot_sets(w, top, o);
            let mut tuples: Vec<Vec<usize>> = vec![Vec::new()];
            for s in &sets {
                tuples = tuples.into_iter().flat_map(|t| s.iter().map(move |&b| { let mut x = t.clone(); x.push(b); x })).collect();
            }
            for t in tuples {
                let c = t.iter().fold((1, 0), |acc, &a| (acc.0 + cost[a].0, acc.1 + cost[a].1));
                all.push((c, (o, t)));
            }
        }
        all.sort_by(|a, b| a.0.cmp(&b.0).then(a.1 .0.cmp(&b.1 .0)).then(a.1 .1.cmp(&b.1 .1)));
        all.into_iter().take(self.cfg.m).map(|x| x.1).collect()
    }

    fn raw_e(&self, items: &[&Built]) -> Vec<Vec<f32>> {
        let new: Vec<&Built> = { let c = self.raw.borrow(); let mut s = std::collections::HashSet::new(); items.iter().copied().filter(|b| !c.contains_key(&b.text) && s.insert(b.text.clone())).collect() };
        if !new.is_empty() {
            let sets: Vec<Vec<Pair>> = new.iter().map(|b| self.shown.iter().map(|p| p.0.clone()).zip(b.vals.iter().cloned()).collect()).collect();
            let e = (self.raw_fn)(&sets);
            *self.forwards.borrow_mut() += sets.len().div_ceil(128);
            let mut c = self.raw.borrow_mut();
            for (b, x) in new.iter().zip(e) { c.insert(b.text.clone(), x); }
        }
        let c = self.raw.borrow();
        items.iter().map(|b| c[&b.text].clone()).collect()
    }

    /// The candidates' scores (None: not scorable, below every scored one).
    fn scores(&self, w: &World, ep: &Episode, cands: &[App]) -> Vec<Option<f32>> {
        *self.scored.borrow_mut() += cands.len();
        match self.cfg.score {
            Score::Oracle => {
                let mut items = Vec::new();
                let mut ix = Vec::new();
                for a in cands {
                    let t = Self::text(w, ep, a);
                    let Ok(lit) = prefix::parse(&t) else { ix.push(None); continue };
                    let before = w.spent().step;
                    let vals = w.run(&t, &lit);
                    if w.spent().step > before { self.look_only.borrow_mut().insert(t.clone()); }
                    if vals.iter().all(|x| *x == Val::Fail) { ix.push(None); continue; }
                    ix.push(Some(items.len()));
                    items.push(Built { text: t, ty: None, vals, bank: None, args: a.1.clone() });
                }
                let ev = (self.ev)(&items);
                ix.into_iter().map(|i| i.map(|i| dot(&ev[i], &self.es))).collect()
            }
            Score::B0 => {
                let host = self.host.expect("b0 needs the composition predictor");
                cands.iter().map(|a| {
                    let id = self.head_id[a.0]?;
                    if a.1.len() > SLOTS { return None; }
                    let ch: Vec<&Built> = a.1.iter().map(|&b| &ep.built[b]).collect();
                    let e = self.raw_e(&ch);
                    Some(dot(&host.compose(id, &e), &self.es))
                }).collect()
            }
            Score::Static => cands.iter().map(|a| {
                let mut d = a.1.clone();
                d.sort();
                d.dedup();
                let items: Vec<Built> = d.iter().map(|&b| ep.built[b].clone()).collect();
                let ev = (self.ev)(&items);
                Some(ev.iter().map(|e| dot(e, &self.es)).sum::<f32>() / ev.len().max(1) as f32)
            }).collect(),
        }
    }

    /// The policy's completed application a* at a completing slot decision whose token is `last`.
    pub fn star(w: &World, ep: &Episode, last: u32) -> App {
        let Pending::Slot { op, args } = &ep.pending else { unreachable!() };
        let lay = w.layout;
        let mut star = args.clone();
        star.push(lay.built_of(last as usize).expect("a completing slot's token is a built value"));
        (*op, star)
    }

    /// The application to take at a completing slot decision whose sampled token is `last`.
    pub fn choose(&self, w: &World, r: &Reads, pd: &PolDims, m: &VarMap, ep: &Episode, last: u32) -> App {
        let star = Self::star(w, ep, last);
        if self.cfg.lam == Some(0.0) { return star; }
        let mut top = ep.clone();
        top.pending = Pending::Top;
        let cands = match self.cfg.order { Order::Policy => self.by_policy(w, r, pd, m, &top), Order::Cost => self.by_cost(w, &top) };
        self.pick(w, ep, star, cands)
    }

    /// The choice among `cands` (a* added) by the scores and λ (see the module notes).
    pub fn pick(&self, w: &World, ep: &Episode, star: App, mut cands: Vec<App>) -> App {
        if self.cfg.lam == Some(0.0) { return star; }
        *self.decisions.borrow_mut() += 1;
        let built: std::collections::HashSet<&str> = ep.built.iter().map(|b| b.text.as_str()).collect();
        cands.retain(|a| *a == star || !built.contains(Self::text(w, ep, a).as_str()));
        if !cands.contains(&star) { cands.push(star.clone()); }
        let sc = self.scores(w, ep, &cands);
        let s_star = sc[cands.iter().position(|a| *a == star).unwrap()];
        let mut best: Option<(usize, f32)> = None;
        for (i, s) in sc.iter().enumerate() {
            if let Some(s) = *s { if best.is_none_or(|b| s > b.1) { best = Some((i, s)); } }
        }
        let Some((bi, bs)) = best else { self.taken(w, ep, &star); return star };
        let take = match self.cfg.lam {
            None => true,
            Some(x) => x as f32 * (bs - s_star.unwrap_or(f32::NEG_INFINITY)) > 1.0,
        };
        if !take || cands[bi] == star { self.taken(w, ep, &star); return star; }
        *self.changed.borrow_mut() += 1;
        self.taken(w, ep, &cands[bi]);
        cands[bi].clone()
    }

    /// The application taken at a decision is a step, not lookahead only.
    fn taken(&self, w: &World, ep: &Episode, a: &App) {
        self.look_only.borrow_mut().remove(&Self::text(w, ep, a));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::bank::Lang;
    use crate::disc::library::Library;
    use crate::wm::step_env::{ops_of, replay, EnvCfg, Op, PICK};

    fn world<'a>(lang: &'a Lang<'a>, lib: &'a Library, ops: &'a [Op]) -> World<'a> {
        let shown: Vec<Pair> = (1..=8).map(|x| (vec![Val::Int(x)], Val::Int(x * x + 5))).collect();
        let hidden: Vec<Pair> = (20..=27).map(|x| (vec![Val::Int(x)], Val::Int(x * x + 5))).collect();
        let cfg = EnvCfg { cap: 300, bank_max: 64, steps: 5, ..EnvCfg::default() };
        World::new(lang, lib, ops, cfg, &shown, &hidden, None).unwrap()
    }

    /// A fake E′: the share of shown outputs a value gives, and its complement (unit).
    fn fake_ev<'a>(w: &World) -> EvFn<'a> {
        let ys: Vec<Val> = w.shown.iter().map(|p| p.1.clone()).collect();
        Box::new(move |b: &[Built]| b.iter().map(|x| {
            let s = x.vals.iter().zip(&ys).filter(|(a, y)| a == y).count() as f32 / ys.len() as f32;
            let n = (s * s + (1.0 - s) * (1.0 - s)).sqrt().max(1e-6);
            vec![s / n, (1.0 - s) / n]
        }).collect())
    }

    fn look<'a>(w: &World, score: Score, lam: Option<f64>) -> Look<'a> {
        let cfg = LookCfg { score, order: Order::Cost, m: 6, lam };
        Look::with(w, cfg, vec![1.0, 0.0], vec![None; w.ops.len()], None, fake_ev(w), Box::new(|s: &[Vec<Pair>]| s.iter().map(|_| vec![0.0, 0.0]).collect()))
    }

    /// The oracle executes and charges every candidate it reads; the static control executes none;
    /// Q1 diagnostic: the oracle's scoring executes three candidate applications; the one taken is
    /// a step, the other two are lookahead-only executions.
    #[test]
    fn oracle_lookahead_only_executions_q1() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops_of(&lib, &[("add".into(), 2), ("mul".into(), 2), ("neg".into(), 1)]);
        let w = world(&lang, &lib, &ops);
        let lay = w.layout;
        let h0 = w.bank.iter().position(|b| b.text == "h0").unwrap();
        let mut ep = replay(&w, &[PICK, lay.bank(h0)]);
        ep.end = None;
        ep.step(&w, lay.op(2)).unwrap();
        let star = Look::star(&w, &ep, lay.built(0));
        let mut top = ep.clone();
        top.pending = Pending::Top;
        let o = look(&w, Score::Oracle, None);
        let cands = o.by_cost(&w, &top);
        let base = w.spent();
        let ch = o.pick(&w, &ep, star, cands);
        assert_eq!(w.spent().step - base.step, 3);
        let lo = o.look_only.borrow();
        assert_eq!(lo.len(), 2, "{lo:?}");
        assert!(!lo.contains(&Look::text(&w, &ep, &ch)), "the taken application is a step");
    }

    /// λ = 0 reads nothing and keeps the policy's application; a substitute is stepped as an
    /// application (executed, counted) and an equal one is the plain step.
    #[test]
    fn counts_and_lambda_zero() {
        let lib = Library::empty();
        let lang = Lang::new(&lib, &[]);
        let ops = ops_of(&lib, &[("add".into(), 2), ("mul".into(), 2), ("neg".into(), 1)]);
        let w = world(&lang, &lib, &ops);
        let lay = w.layout;
        let h0 = w.bank.iter().position(|b| b.text == "h0").unwrap();
        // h0 built, then the policy's tokens for (neg h0) up to its last slot
        let ep0 = replay(&w, &[PICK, lay.bank(h0)]);
        let mut ep = ep0.clone();
        ep.end = None;
        ep.step(&w, lay.op(2)).unwrap();
        let last = lay.built(0);
        let star = Look::star(&w, &ep, last);
        assert_eq!(star, (2, vec![0]));
        let base = w.spent();
        // static: no execution
        let st = look(&w, Score::Static, None);
        let mut top = ep.clone();
        top.pending = Pending::Top;
        let cands = st.by_cost(&w, &top);
        assert!(cands.len() == 3 && cands.contains(&(1, vec![0, 0])), "{cands:?}");
        let _ = st.pick(&w, &ep, star.clone(), cands.clone());
        assert_eq!(w.spent(), base, "the static control executes nothing");
        // λ = 0: the policy's application, nothing read
        let z = look(&w, Score::Oracle, Some(0.0));
        assert_eq!(z.pick(&w, &ep, star.clone(), cands.clone()), star);
        assert_eq!((w.spent(), *z.decisions.borrow(), *z.scored.borrow()), (base, 0, 0));
        // the oracle: every candidate executed once (cached), counted
        let o = look(&w, Score::Oracle, None);
        let _ = w.take_touched();
        let ch = o.pick(&w, &ep, star.clone(), cands.clone());
        assert_eq!(w.spent().step - base.step, 3, "each candidate application executed");
        assert_eq!(w.take_touched().len(), 3);
        let again = o.pick(&w, &ep, star.clone(), cands.clone());
        assert_eq!((again.clone(), w.spent().step - base.step), (ch.clone(), 3), "cached: no second charge");
        // the substitute is executed as a step (cached here) and equals stepping its tokens
        let mut a = ep.clone();
        a.substitute(&w, last, ch.0, &ch.1).unwrap();
        let mut b = ep0.clone();
        b.end = None;
        b.step(&w, lay.op(ch.0)).unwrap();
        for &x in &ch.1 { b.step(&w, lay.built(x)).unwrap(); }
        assert_eq!(a.built.last().unwrap().text, b.built.last().unwrap().text);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.substituted, usize::from(ch != star));
        let mut c = ep.clone();
        c.substitute(&w, last, star.0, &star.1).unwrap();
        let mut d = ep.clone();
        d.step(&w, last).unwrap();
        assert_eq!((c.tokens.clone(), c.substituted, c.built.len()), (d.tokens.clone(), 0, d.built.len()));
        // a refused substitute leaves the episode as it was
        let mut e = ep.clone();
        assert!(e.substitute(&w, last, 0, &[5, 0]).is_err());
        assert_eq!((e.tokens.clone(), e.pending.clone()), (ep.tokens.clone(), ep.pending.clone()));
    }
}
