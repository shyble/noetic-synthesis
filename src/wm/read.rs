//! Readers for the world model's sources: a library (the starter, plus the acquired entries of a saved
//! library with their discovery provenance) and trace files (version 2 or 3; a version 3 state reads as a
//! version 2 one) as (state, action, next state) steps.

use std::collections::BTreeMap;

use serde_json::Value as SJ;

use crate::disc::lang::Ty;
use crate::disc::library::{Kind, Library};
use crate::disc::lit::Lit;
use crate::disc::prefix::to_prefix;
use crate::disc::trace2::{self, Run, State, Step};

/// One library entry as the world model reads it.
#[derive(Clone, Debug)]
pub struct LibEntry {
    /// Index into `Library::entries`.
    pub ix: u32,
    pub token: String,
    pub name: String,
    /// The starter record's category (base entries), else empty.
    pub category: String,
    pub machine: bool,
    pub params: Vec<Ty>,
    pub ret: Option<Ty>,
    /// The body over the holes h0..h2, as a tree and as canonical prefix text (None outside the prefix grammar).
    pub tree: Lit,
    pub program: Option<String>,
    /// The prior weight `Library::weights` gives (function entries; machines None).
    pub weight: Option<f64>,
    /// `base:starter` or `acquired`.
    pub provenance: String,
    /// `base`, `verified` or `provisional`.
    pub tier: String,
    /// The `discovery` field of an acquired entry (plan A, A4), when present.
    pub discovery: Option<SJ>,
    /// The starter record's scope inputs (for the generated inputs of base entries).
    pub scope: Vec<SJ>,
}

pub struct LibRead {
    pub lib: Library,
    pub entries: Vec<LibEntry>,
}

/// Read the starter (`starter.jsonl`) and, when given, a saved library (`learned`, with `discovery`).
pub fn read_library(starter: &str, snapshot: Option<&str>) -> Result<LibRead, String> {
    let lib = Library::load(starter, snapshot)?;
    let text = std::fs::read_to_string(starter).map_err(|e| format!("{starter}: {e}"))?;
    let recs: BTreeMap<String, SJ> = text.lines().filter(|l| !l.trim().is_empty()).enumerate()
        .map(|(i, l)| Ok((format!("t_s{:04}", i + 1), serde_json::from_str(l).map_err(|e| format!("{starter}: {e}"))?)))
        .collect::<Result<_, String>>()?;
    let mut disc: BTreeMap<String, SJ> = BTreeMap::new();
    if let Some(p) = snapshot {
        let d: SJ = serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?).map_err(|e| e.to_string())?;
        for le in d["learned"].as_array().cloned().unwrap_or_default() {
            if let (Some(t), Some(x)) = (le["token"].as_str(), le.get("discovery")) { disc.insert(t.to_string(), x.clone()); }
        }
    }
    let weights: BTreeMap<String, f64> = lib.weights().into_iter().collect();
    let entries = lib.entries.iter().enumerate().map(|(i, e)| {
        let rec = recs.get(&e.token).filter(|_| i < lib.n_base);
        let tier = if i < lib.n_base { "base" } else if e.status.as_deref() == Some("provisional") { "provisional" } else { "verified" };
        LibEntry {
            ix: i as u32,
            token: e.token.clone(),
            name: e.name.clone(),
            category: rec.and_then(|r| r["category"].as_str()).unwrap_or("").to_string(),
            machine: e.kind == Kind::Machine,
            params: e.params.clone(),
            ret: e.ret,
            tree: e.body_lit.clone(),
            program: to_prefix(&e.body_lit).ok(),
            weight: weights.get(&e.token).copied(),
            provenance: e.provenance.clone(),
            tier: tier.to_string(),
            discovery: disc.get(&e.token).cloned(),
            scope: rec.and_then(|r| r["scope"]["inputs"].as_array()).cloned().unwrap_or_default(),
        }
    }).collect();
    Ok(LibRead { lib, entries })
}

/// One step of a trace: the state the action was taken in, the action, and the state it led to.
pub struct Transition<'a> {
    pub state: &'a State,
    pub step: &'a Step,
    pub next: &'a State,
}

pub fn read_trace(path: &str) -> Result<Run, String> { trace2::read(path) }

/// The steps of a run in file order, with both states resolved.
pub fn transitions(run: &Run) -> impl Iterator<Item = Transition<'_>> {
    run.steps.iter().filter_map(move |s| Some(Transition { state: run.state(s.state)?, step: s, next: run.state(s.next)? }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::pyj::J;

    pub fn fixture(f: &str) -> String { format!("{}/tests/fixtures/disc/{f}", env!("CARGO_MANIFEST_DIR")) }

    #[test]
    fn library_reader_gives_types_weights_and_provenance() {
        let r = read_library(&fixture("starter.jsonl"), Some(&fixture("m2_library_FROZEN.json"))).unwrap();
        assert_eq!(r.entries.len(), r.lib.entries.len());
        let base: Vec<&LibEntry> = r.entries.iter().filter(|e| e.tier == "base").collect();
        assert_eq!(base.len(), r.lib.n_base);
        assert!(base.iter().all(|e| !e.category.is_empty() && e.provenance == "base:starter"));
        let f = base.iter().find(|e| !e.machine).unwrap();
        assert!(f.weight.unwrap() > 0.0 && f.program.is_some() && !f.scope.is_empty());
        assert!(base.iter().filter(|e| e.machine).all(|e| e.weight.is_none()));
        let acq: Vec<&LibEntry> = r.entries.iter().filter(|e| e.tier != "base").collect();
        assert_eq!(acq.len(), r.lib.entries.len() - r.lib.n_base);
        assert!(acq.iter().all(|e| e.provenance == "acquired" && e.weight.is_some()));
    }

    #[test]
    fn trace_reader_gives_transitions() {
        let p = std::env::temp_dir().join(format!("wm_read_test_{}.jsonl", std::process::id()));
        let p = p.to_str().unwrap().to_string();
        trace2::open(&p).unwrap();
        let o1 = vec![(Lit::Int(1), Lit::Int(2))];
        trace2::begin_world("w", "h", J::Dict(vec![]), &o1);
        let s0 = trace2::cur().unwrap();
        let s1 = trace2::state_full(&o1, &[Lit::Int(1)], 1, None, vec![J::Dict(vec![(J::str("prefix"), J::str("(add h0 1)"))])]);
        trace2::step("search", s0, J::Dict(vec![]), s1);
        let s2 = trace2::state_derived(None, s1, &[0], None);
        trace2::step("refute", s1, J::Dict(vec![]), s2);
        trace2::close();
        let run = read_trace(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        let ts: Vec<Transition> = transitions(&run).collect();
        assert_eq!(ts.len(), 2);
        assert_eq!((ts[0].state.hyps.len(), ts[0].next.hyps.len()), (0, 1));
        assert_eq!((ts[1].state.hyps.len(), ts[1].next.hyps.len()), (1, 0));
        assert_eq!(ts[1].step.kind, "refute");
    }
}
