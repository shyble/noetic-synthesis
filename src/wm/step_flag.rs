//! The per-world flags of the stepwise readout (the design; the step-effect predictor's bar, plan
//! 2026-10-31 second review round): one module, its source and configuration hashed into the
//! result, every flag computed per held-out world apart from any arm and fixed (with the strata's
//! sizes and the minimum detectable effect) before the arms are read.
//!
//! - **Retrieval-solvable** (`retrievable`): a program of the readout's whole copy pool, unsampled
//!   (every training class of the input type: real, composed, expert-iteration and generated, plus
//!   the RL-verified programs; its size by source in the flag file) passes every shown and hidden
//!   pair as it stands (no fill), or a library call of cost at most `COST_MAX` (nodes, as
//!   `asm_read::nodes` counts them: `h0`, or one unary head over `h0`: every first-order base
//!   primitive of one value argument and every library function entry of one parameter of the
//!   world's input type) that is in that pool's classes (its behaviour class,
//!   `dec_readout::class_id`) or is a sub-program of a training program (the
//!   assembly parts' texts, `comp_readout::parts`, the bin's `part_texts`) does: the "retrieved"
//!   bin's rule restricted to cost ≤ 2.
//! - **Enumerable**: a value of the enumeration equal to the shown outputs (`World::enumerated`,
//!   what plain enumeration found within the bank's nodes, its whole output scanned) passes the
//!   hidden pairs (the `enum_bank` arm reads the same values in the bank's order).
//! - **Stepwise-reachable**: the world's program linearises in the action space (`linearise`: the
//!   readout's bank at the cap, its operators, at most `steps` steps); one decomposition, so a lower
//!   bound on reachability.
//! - **Domain-correct**: the same checks against the world's rule on its whole domain
//!   (`given::domain_inputs`), and per hit (`equals_on_domain`).
//! - **Tier N sub-tree leakage**: training worlds whose program holds a Tier N canonical template
//!   as a sub-tree of at least `LEAK_MIN` nodes (`tier_n_leaks`; counted, and excluded from
//!   training with `StepCfg::exclude_tier_n_subtrees`; class rows holding one never train).
//!   Per held-out world (`leaked`): its canonical template is a sub-tree of at least `LEAK_MIN`
//!   nodes of a training program (the allowed training worlds', the unsampled class pool's or an
//!   RL-verified one: what the encoder or the policy may have seen; `held_subtrees`).
//!
//! The evidence stratum is Tier N, behaviour-fresh, neither retrievable nor enumerable nor
//! leaked, reachable; below `FLOOR_WORLDS` worlds or `FLOOR_TEMPLATES` templates it is not read
//! (underpowered). No rule's text is written: calls are recorded by `text_id`, refusals
//! by their kind (`refusal_kind`).

use std::collections::{BTreeSet, HashSet};

use serde_json::{json, Value as J};

use super::comp_readout::to_value;
use super::dec_fill::run_lit;
use super::dec_readout::class_id;
use super::tasks::Pair;
use crate::disc::lang::{Arg, Prim, Ty, PRIMS};
use crate::disc::library::{Kind, Library};
use crate::disc::lit::Lit;
use crate::disc::prefix;

/// The largest cost (nodes) of a retrieval call.
pub const COST_MAX: usize = 2;
/// The smallest Tier N sub-tree (nodes) counted as leakage.
pub const LEAK_MIN: usize = 3;
/// The evidence stratum's floor.
pub const FLOOR_WORLDS: usize = 25;
pub const FLOOR_TEMPLATES: usize = 15;

/// This rule's source text, hashed into the result.
pub const SOURCE: &str = include_str!("step_flag.rs");

/// The code outside this module that the flags depend on (HARN-4): (file, the item's first line as
/// written). Each item's source is hashed into the rule with this module's: the enumeration scan
/// and the bank (`World::new`, `world_bank`, `make_bank`), reachability (`linearise`), the class
/// pool (`copy_pool_src`), the behaviour class (`class_id`), the training parts (`parts`), the
/// canonical template (`Canon::text`), execution (`run_lit`, `to_value`) and the domain
/// (`domain_inputs`). The pool and the leak targets themselves live here (`flag_pool`,
/// `leak_targets`). Only the named bodies are hashed, not the functions they call: a change in a
/// callee (for example `Canon::expand`, `template`, `sort_comm`) leaves the hash unchanged.
pub const DEPS: &[(&str, &str, &str)] = &[
    ("step_env.rs", include_str!("step_env.rs"), "    pub fn new(lang: &Lang"),
    ("step_env.rs", include_str!("step_env.rs"), "pub fn linearise(w: &World"),
    ("bank_score.rs", include_str!("bank_score.rs"), "pub fn world_bank("),
    ("dec_readout.rs", include_str!("dec_readout.rs"), "pub fn make_bank<"),
    ("dec_readout.rs", include_str!("dec_readout.rs"), "pub fn copy_pool_src("),
    ("dec_readout.rs", include_str!("dec_readout.rs"), "pub fn class_id("),
    ("comp_readout.rs", include_str!("comp_readout.rs"), "pub fn parts(l: &Loaded"),
    ("comp_readout.rs", include_str!("comp_readout.rs"), "pub fn to_value("),
    ("derive.rs", include_str!("derive.rs"), "    pub fn text(&self, l: &Lit)"),
    ("dec_fill.rs", include_str!("dec_fill.rs"), "pub fn run_lit("),
    ("given.rs", include_str!("given.rs"), "pub fn domain_inputs("),
];

/// The source of the item of `src` whose first line starts with `start` (indentation included):
/// from that line to the first closing brace at its indentation. None when the item is not found
/// once, or does not close.
pub fn item_source<'a>(src: &'a str, start: &str) -> Option<&'a str> {
    let pat = format!("\n{start}");
    let mut at = src.match_indices(&pat).map(|(i, _)| i + 1);
    let i = at.next()?;
    if at.next().is_some() { return None; }
    let indent: String = start.chars().take_while(|c| *c == ' ').collect();
    let close = format!("\n{indent}}}\n");
    let j = src[i..].find(&close)?;
    Some(&src[i..i + j + close.len()])
}

/// The sources the rule hash covers, this module's first; an error names a dependency that is not
/// found (renamed or moved: the list must follow it).
pub fn rule_sources() -> Result<Vec<(String, &'static str)>, String> {
    let mut out = vec![("step_flag.rs".to_string(), SOURCE)];
    for (f, src, start) in DEPS {
        let s = item_source(src, start).ok_or_else(|| format!("the flag's dependency {f}: `{}` is not found once", start.trim()))?;
        out.push((format!("{f}: {}", start.trim()), s));
    }
    Ok(out)
}

/// The hash of the flag's sources and configuration.
pub fn rule_hash_of(sources: &[(String, &str)], cfg: &J) -> String {
    let mut text = String::new();
    for (name, s) in sources { text.push_str(&format!("== {name}\n{s}\n")); }
    super::build::sha_hex(format!("{text}\n{cfg}").as_bytes())
}

/// The rule's identity: the hash of its sources (`rule_sources`) and configuration.
pub fn rule_hash(pool_cfg: &J) -> Result<(String, J), String> {
    let cfg = json!({"cost_max": COST_MAX, "leak_min": LEAK_MIN, "floor": [FLOOR_WORLDS, FLOOR_TEMPLATES], "class_pool": "every training class of the input type, unsampled (copy_pool_src at no generated cap), and the RL-verified classes", "part_texts": "comp_readout::parts at asm_parts, built for the flag whether or not a2 runs",
                     "enumerable": "the whole enumeration output", "leak_sources": "allowed training worlds, the unsampled class pool, the RL-verified programs",
                     "pool": pool_cfg, "evidence_stratum": "tier N, behaviour-fresh, not retrievable, not enumerable, not leaked, reachable"});
    let src = rule_sources()?;
    let mut cfg = cfg;
    cfg["sources"] = json!(src.iter().map(|(n, s)| (n.clone(), text_id(s))).collect::<std::collections::BTreeMap<_, _>>());
    Ok((rule_hash_of(&src, &cfg), cfg))
}

/// The retrieval flag's pool per input type, unsampled (SE-3, HARN-4): every training class
/// `get(ty, usize::MAX)` gives (programs, class ids, sources), then the RL-verified programs and
/// their classes; with its size per type and source.
#[allow(clippy::type_complexity)]
pub fn flag_pool(get: impl Fn(&str, usize) -> (Vec<Lit>, Vec<String>, Vec<String>), rl_progs: &[(Lit, Option<String>)]) -> (std::collections::BTreeMap<String, (Vec<Lit>, HashSet<String>)>, std::collections::BTreeMap<String, std::collections::BTreeMap<String, usize>>) {
    let mut pool = std::collections::BTreeMap::new();
    let mut sizes: std::collections::BTreeMap<String, std::collections::BTreeMap<String, usize>> = std::collections::BTreeMap::new();
    for ty in ["int", "str"] {
        let (mut lits, ids, srcs) = get(ty, usize::MAX);
        let sz = sizes.entry(ty.to_string()).or_default();
        for x in &srcs { *sz.entry(x.clone()).or_default() += 1; }
        let mut classes: HashSet<String> = ids.into_iter().collect();
        for (p, c) in rl_progs {
            lits.push(p.clone());
            if let Some(c) = c { classes.insert(c.clone()); }
        }
        sz.insert("rl".into(), rl_progs.len());
        pool.insert(ty.to_string(), (lits, classes));
    }
    (pool, sizes)
}

/// The per-world leak flag's target set: the held-out worlds' canonical templates (a world whose
/// program does not parse or canonicalise has none).
pub fn leak_targets(cn: &super::derive::Canon, cases: &[super::worlds::Case]) -> BTreeSet<String> {
    cases.iter().filter_map(|c| c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p))).collect()
}

/// A held-out text's identity in rows and flag files (policy: a rule's text is never written; its
/// sha256 is).
pub fn text_id(s: &str) -> String { super::build::sha_hex(s.as_bytes()) }

/// The candidate retrieval calls of cost ≤ `COST_MAX` over input type `ty_in`, in a fixed order.
pub fn calls(lib: &Library, ty_in: Ty) -> Vec<String> {
    let mut out = vec!["h0".to_string()];
    for p in PRIMS {
        let pr: Prim = p.0;
        if pr.is_ho() { continue; }
        if pr.args().len() == 1 && pr.args()[0] == Arg::V(ty_in) { out.push(format!("({} h0)", pr.name())); }
    }
    let mut seen: HashSet<String> = out.iter().cloned().collect();
    for e in &lib.entries {
        if e.kind == Kind::Func && e.params.len() == 1 && e.params[0] == ty_in {
            let t = format!("({} h0)", e.token);
            if seen.insert(t.clone()) { out.push(t); }
        }
    }
    out
}

fn passes(lib: &Library, p: &crate::disc::lit::Lit, pairs: &[Pair]) -> bool {
    let xs: Vec<_> = pairs.iter().filter_map(|q| q.0.first().and_then(to_value)).collect();
    if xs.len() != pairs.len() || xs.is_empty() { return false; }
    let v = run_lit(lib, p, &xs);
    v.len() == pairs.len() && v.iter().zip(pairs).all(|(a, q)| *a == q.1)
}

/// The flag of one world: (retrieval-solvable, the calls that make it so).
pub fn flag(lib: &Library, classes: &HashSet<String>, shown: &[Pair], hidden: &[Pair], ty_in: Ty, ty_out: Ty) -> (bool, Vec<String>) {
    flag_with(lib, classes, &HashSet::new(), shown, hidden, ty_in, ty_out)
}

/// `flag` with the training parts' texts: a call that is a part of a training program retrieves too
/// (as the "retrieved" bin reads `BinPool::part_texts`).
pub fn flag_with(lib: &Library, classes: &HashSet<String>, part_texts: &HashSet<String>, shown: &[Pair], hidden: &[Pair], ty_in: Ty, ty_out: Ty) -> (bool, Vec<String>) {
    let mut by: Vec<String> = Vec::new();
    for t in calls(lib, ty_in) {
        let Ok(p) = prefix::parse(&t) else { continue };
        if super::asm_read::nodes(&p) > COST_MAX { continue; }
        if !passes(lib, &p, shown) || !passes(lib, &p, hidden) { continue; }
        if part_texts.contains(&t) || class_id(lib, &p, &[ty_in], ty_out).is_some_and(|c| classes.contains(&c)) { by.push(t); }
    }
    (!by.is_empty(), by)
}

/// A world's whole domain (`given::domain_inputs`) and its rule's values there (its program run by
/// Noetic); None when the world has no program or no generator steps.
pub fn domain(lib: &Library, c: &super::worlds::Case) -> Option<(Vec<crate::disc::value::Value>, Vec<super::value::Val>)> {
    if c.steps.is_empty() { return None; }
    let p = prefix::parse(c.program.as_deref()?).ok()?;
    let dom = super::given::domain_inputs(&c.steps);
    if dom.is_empty() { return None; }
    let v = run_lit(lib, &p, &dom);
    Some((dom, v))
}

/// Whether `p` equals the world's rule on its whole domain.
pub fn equals_on_domain(lib: &Library, p: &crate::disc::lit::Lit, d: &(Vec<crate::disc::value::Value>, Vec<super::value::Val>)) -> bool {
    run_lit(lib, p, &d.0) == d.1
}


type Dom = (Vec<crate::disc::value::Value>, Vec<super::value::Val>);

/// One world's flags (see the module notes).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct WorldFlags {
    pub retrievable: bool,
    /// The calls of cost ≤ `COST_MAX` that retrieve (their `text_id`s, policy), and whether a whole
    /// copy-pool program does.
    pub by_call: Vec<String>,
    pub by_pool: bool,
    pub enumerable: bool,
    /// Enumeration values consistent with the shown pairs (the whole output).
    pub enumerated: usize,
    pub reachable: bool,
    /// Why the world's program does not linearise: its kind only (`refusal_kind`), no operator.
    pub reach_refused: Option<String>,
    /// The world's canonical template is a training program's sub-tree (see the module notes).
    pub leaked: bool,
    /// The same on the world's whole domain (None: no domain).
    pub retrievable_dom: Option<bool>,
    pub enumerable_dom: Option<bool>,
}

impl WorldFlags {
    pub fn evidence(&self) -> bool { !self.retrievable && !self.enumerable && !self.leaked && self.reachable }
}

/// A linearisation refusal's kind, with no operator or value of the rule in it.
pub fn refusal_kind(e: &str) -> String {
    const FIXED: [&str; 9] = ["budget", "not a node", "no head", "a lambda outside the bank", "a leaf not in the bank", "no bank constant of the type", "budget or slot type", "no program", "not at a slot decision"];
    if FIXED.contains(&e) { return e.to_string(); }
    if e.starts_with("head ") && e.ends_with(" is not an operator of the action space") { return "a head not in the action space".into(); }
    if e.starts_with("slot: ") { return "slot".into(); }
    if e.starts_with("token ") { return "a token not allowed".into(); }
    "other".into()
}

/// The flags of a world (`w`: the readout's world; its copies only are executed on). `pool`: the
/// unsampled copy pool; `leaked`: the held-out canonical templates found as training sub-trees
/// (`held_subtrees`).
#[allow(clippy::too_many_arguments)]
pub fn world_flags(lib: &Library, cn: &super::derive::Canon, classes: &HashSet<String>, part_texts: &HashSet<String>, pool: &[crate::disc::lit::Lit], leaked: &BTreeSet<String>, w: &super::step_env::World, c: &super::worlds::Case, dom: Option<&Dom>) -> WorldFlags {
    let (sh, hi) = &c.sets[0];
    let (_, by_call) = flag_with(lib, classes, part_texts, sh, hi, w.ty_in, w.ty_out);
    let shown_ok = |p: &crate::disc::lit::Lit| { let v = run_lit(lib, p, &w.xs); w.shown_match(&v) };
    let pool_hits: Vec<&crate::disc::lit::Lit> = pool.iter().filter(|p| shown_ok(p) && passes(lib, p, hi)).collect();
    let enum_hits: Vec<crate::disc::lit::Lit> = w.enumerated.iter().filter_map(|b| prefix::parse(&b.text).ok()).filter(|p| passes(lib, p, hi)).collect();
    let reach = match c.program.as_deref().map(prefix::parse) {
        Some(Ok(p)) => super::step_env::linearise(&w.fresh(), &p).map(|_| ()),
        _ => Err("no program".into()),
    };
    let own = c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|p| cn.text(&p));
    let mut f = WorldFlags { retrievable: !by_call.is_empty() || !pool_hits.is_empty(), by_pool: !pool_hits.is_empty(), enumerable: !enum_hits.is_empty(), enumerated: w.enumerated.len(),
                             reachable: reach.is_ok(), reach_refused: reach.err().map(|e| refusal_kind(&e)), by_call: by_call.iter().map(|t| text_id(t)).collect(),
                             leaked: own.is_some_and(|t| leaked.contains(&t)), ..Default::default() };
    if let Some(d) = dom {
        let calls_dom = by_call.iter().any(|t| prefix::parse(t).is_ok_and(|p| equals_on_domain(lib, &p, d)));
        f.retrievable_dom = Some(calls_dom || pool_hits.iter().any(|p| equals_on_domain(lib, p, d)));
        f.enumerable_dom = Some(enum_hits.iter().any(|p| equals_on_domain(lib, p, d)));
    }
    f
}

/// A program's sub-trees of at least `LEAK_MIN` nodes (itself included), as canonical templates:
/// the one sub-tree rule of every leakage check here.
fn subtree_templates(cn: &super::derive::Canon, p: &crate::disc::lit::Lit) -> Vec<String> {
    fn subs<'a>(l: &'a crate::disc::lit::Lit, out: &mut Vec<&'a crate::disc::lit::Lit>) {
        out.push(l);
        if let crate::disc::lit::Lit::Tuple(v) = l {
            if matches!(v.first().and_then(crate::disc::lit::Lit::as_str), Some("var" | "const" | "lam")) { return; }
            for c in &v[1..] { subs(c, out); }
        }
    }
    let mut st = Vec::new();
    subs(p, &mut st);
    st.into_iter().filter(|s| super::asm_read::nodes(s) >= LEAK_MIN).filter_map(|s| cn.text(s)).collect()
}

/// Whether `program` holds a Tier N canonical template as a sub-tree of at least `LEAK_MIN` nodes.
pub fn holds_tier_n_subtree(cn: &super::derive::Canon, program: &str, tier_n: &BTreeSet<String>) -> bool {
    let Ok(p) = prefix::parse(program) else { return false };
    subtree_templates(cn, &p).iter().any(|t| tier_n.contains(t))
}

/// The templates of `targets` that some program of `programs` holds as a sub-tree of at least
/// `LEAK_MIN` nodes (the per-world leak flag's set).
pub fn held_subtrees<'a>(cn: &super::derive::Canon, programs: impl IntoIterator<Item = &'a crate::disc::lit::Lit>, targets: &BTreeSet<String>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if targets.is_empty() { return out; }
    for p in programs {
        for t in subtree_templates(cn, p) { if targets.contains(&t) { out.insert(t); } }
    }
    out
}

/// The training worlds (allowed by the split) whose program holds a Tier N canonical sub-tree.
pub fn tier_n_leaks(cn: &super::derive::Canon, train: &[super::worlds::Case], split: &super::step_split::Split) -> J {
    let allowed: Vec<&super::worlds::Case> = train.iter().filter(|c| split.allowed.contains(&c.id)).collect();
    let hit: Vec<&str> = allowed.iter().filter(|c| c.program.as_deref().is_some_and(|p| holds_tier_n_subtree(cn, p, &split.tier_n))).map(|c| c.id.as_str()).collect();
    json!({"allowed_training_worlds": allowed.len(), "holding_a_tier_n_subtree": hit.len(), "min_nodes": LEAK_MIN,
           "in_validation": hit.iter().filter(|id| split.validation.contains(**id)).count(), "worlds": hit})
}

/// The smallest number of one-directional discordant worlds McNemar's exact test (two-sided)
/// finds at p < 0.05: the solved@K minimum detectable effect.
pub fn mde_discordant() -> usize {
    (1..100).find(|&d| 2.0 * 0.5f64.powi(d as i32) < 0.05).unwrap_or(100)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::value::Val;

    #[test]
    fn flag_marks_a_training_class_call() {
        let lib = Library::empty();
        let shown: Vec<Pair> = [12, 305, 7, 40].iter().map(|&x: &i64| (vec![Val::Int(x)], Val::Int(-x))).collect();
        let hidden: Vec<Pair> = [91, 18].iter().map(|&x: &i64| (vec![Val::Int(x)], Val::Int(-x))).collect();
        let neg = prefix::parse("(neg h0)").unwrap();
        let c = class_id(&lib, &neg, &[Ty::Int], Ty::Int).unwrap();
        let (f, by) = flag(&lib, &[c.clone()].into_iter().collect(), &shown, &hidden, Ty::Int, Ty::Int);
        assert!(f && by == vec!["(neg h0)".to_string()]);
        // not a training class: not flagged
        let (f, _) = flag(&lib, &HashSet::new(), &shown, &hidden, Ty::Int, Ty::Int);
        assert!(!f);
        // a hidden pair the call misses: not flagged
        let mut bad = hidden.clone();
        bad[0].1 = Val::Int(5);
        let (f, _) = flag(&lib, &[c].into_iter().collect(), &shown, &bad, Ty::Int, Ty::Int);
        assert!(!f);
        assert!(calls(&lib, Ty::Int).iter().all(|t| prefix::parse(t).is_ok_and(|p| super::super::asm_read::nodes(&p) <= COST_MAX)));
        assert_eq!(rule_hash(&json!({})).unwrap().0.len(), 64);
    }

    /// N3: a two-step world F+G whose F is a Tier N template holds it as a sub-tree (other
    /// constants, commutative arguments reordered); a sub-tree below `LEAK_MIN` nodes, or of
    /// another template, does not count.
    #[test]
    fn holds_tier_n_subtree_on_a_two_step_world_n3() {
        let lib = Library::empty();
        let cn = super::super::derive::Canon::new(&lib);
        let f = prefix::parse("(add (mul h0 h0) 3)").unwrap();
        let tier_n: std::collections::BTreeSet<String> = [cn.text(&f).unwrap()].into_iter().collect();
        assert!(holds_tier_n_subtree(&cn, "(neg (add 5 (mul h0 h0)))", &tier_n), "F inside G");
        assert!(holds_tier_n_subtree(&cn, "(add (mul h0 h0) 9)", &tier_n), "F itself");
        assert!(!holds_tier_n_subtree(&cn, "(neg (add (mul h0 h0) h0))", &tier_n), "another template");
        let small: std::collections::BTreeSet<String> = [cn.text(&prefix::parse("(neg h0)").unwrap()).unwrap()].into_iter().collect();
        assert!(!holds_tier_n_subtree(&cn, "(add (neg h0) 1)", &small), "a sub-tree below LEAK_MIN nodes");
    }

    /// HARN-4: the rule hash covers the flag's code outside this module (the enumeration scan, the
    /// bank, reachability, the class pool, the behaviour class, the parts): every dependency is
    /// found and hashed, and a change to any one of them changes the hash.
    #[test]
    fn rule_hash_covers_the_flag_dependencies_harn4() {
        let src = rule_sources().unwrap();
        assert_eq!(src.len(), DEPS.len() + 1);
        for name in ["pub fn new(lang: &Lang", "pub fn linearise(w: &World", "pub fn world_bank(", "pub fn make_bank<", "pub fn copy_pool_src(", "pub fn class_id(", "pub fn parts(l: &Loaded",
                     "pub fn to_value(", "pub fn text(&self, l: &Lit)", "pub fn run_lit(", "pub fn domain_inputs("] {
            let (_, s) = src.iter().find(|(n, _)| n.contains(name)).unwrap_or_else(|| panic!("{name} not hashed"));
            assert!(s.contains(name.trim()) && s.trim_end().ends_with('}'), "{name}");
        }
        // the scan's own line is in the hashed text
        assert!(src.iter().any(|(_, s)| s.contains("if equal { enumerated.push(b); }")));
        let cfg = json!({"x": 1});
        let h = rule_hash_of(&src, &cfg);
        for i in 0..src.len() {
            let mut changed = src.clone();
            let edited = format!("{} ", changed[i].1);
            changed[i].1 = Box::leak(edited.into_boxed_str());
            assert_ne!(rule_hash_of(&changed, &cfg), h, "{}", src[i].0);
        }
        let (rh, rcfg) = rule_hash(&cfg).unwrap();
        assert_eq!(rcfg["sources"].as_object().unwrap().len(), DEPS.len() + 1);
        assert_eq!(rh.len(), 64);
        // an item not found is an error, not an empty source
        assert!(item_source("fn a() {\n}\n", "pub fn b(").is_none());
        assert_eq!(item_source("x\npub fn b() {\n    1\n}\nfn c() {}\n", "pub fn b("), Some("pub fn b() {\n    1\n}\n"));
    }
}
