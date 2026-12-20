//! The template split of the stepwise proposals, fixed before any training.
//!
//! - **Templates:** every held-out world's final-rule program as its canonical template
//!   (`derive::Canon`: library calls expanded, constants abstracted, commutative arguments sorted).
//! - **Strata:** a template's stratum is the smallest `family|kind` among the held-out worlds that
//!   have it. Within each stratum (in key order) the templates, sorted, are shuffled by a stream
//!   seeded from the split seed and the stratum key; the first half (an odd count's extra template
//!   to a half chosen by the same stream) is Tier T, the rest Tier N.
//! - **Tier T:** training worlds with these templates may be used (new settings of trained
//!   templates; no construction evidence). **Tier N:** training worlds whose canonical template is a
//!   Tier N template, or whose rule (family, parameters, kind) is a Tier N world's, are excluded from
//!   the warm start and RL; the only group for a construction claim.
//! - **Validation:** about `val_share` of the allowed training worlds, drawn by a seeded shuffle,
//!   for validation and tuning; the held-out worlds are never used for either.
//! - The file carries its inputs' hashes and its own sha256 over the rest of the file; the trainer
//!   and the readout refuse a file whose hash does not match.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::build::sha_hex;
use super::derive::Canon;
use super::worlds::{rule_key, Case};
use crate::disc::prefix;

pub const FORMAT: &str = "noetic-wm-step-split";

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
    h
}

/// A world's family (its steps' families joined by `+`).
pub fn family(c: &Case) -> String {
    c.steps.iter().map(|s| s.0.name()).collect::<Vec<_>>().join("+")
}

fn canon_of(cn: &Canon, c: &Case) -> Option<String> {
    c.program.as_deref().and_then(|p| prefix::parse(p).ok()).and_then(|l| cn.text(&l))
}

fn has_types(c: &Case) -> bool {
    super::bank_train::set_types(c.sets.first().map(|s| s.0.as_slice()).unwrap_or(&[])).is_some()
}

/// The split's content (without its hash): see the module notes. `inputs` names the manifests and
/// the library the split read (with their hashes).
pub fn split(held: &[Case], train: &[Case], cn: &Canon, seed: u64, val_share: f64, inputs: J) -> J {
    // every held-out template with its stratum
    let mut tmpl_strata: BTreeMap<String, String> = BTreeMap::new();
    let mut world_t: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut world_s: BTreeMap<String, String> = BTreeMap::new();
    for c in held {
        let st = format!("{}|{}", family(c), c.kind);
        let t = canon_of(cn, c);
        if let Some(t) = &t {
            let e = tmpl_strata.entry(t.clone()).or_insert_with(|| st.clone());
            if st < *e { *e = st.clone(); }
        }
        world_t.insert(c.id.clone(), t);
        world_s.insert(c.id.clone(), st);
    }
    let mut strata: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (t, s) in &tmpl_strata { strata.entry(s.clone()).or_default().push(t.clone()); }
    let (mut tier_t, mut tier_n): (BTreeSet<String>, BTreeSet<String>) = (BTreeSet::new(), BTreeSet::new());
    let mut strata_j = BTreeMap::new();
    for (s, ts) in &strata {
        let mut v = ts.clone();
        v.sort();
        let mut r = ChaCha8Rng::seed_from_u64(seed ^ fnv(s));
        v.shuffle(&mut r);
        let n_t = v.len() / 2 + usize::from(v.len() % 2 == 1 && r.gen_bool(0.5));
        tier_t.extend(v[..n_t].iter().cloned());
        tier_n.extend(v[n_t..].iter().cloned());
        strata_j.insert(s.clone(), json!({"templates": v.len(), "tier_t": n_t, "tier_n": v.len() - n_t}));
    }
    let mut held_j = BTreeMap::new();
    let mut n_rules: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut held_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for c in held {
        let t = world_t[&c.id].clone();
        let tier = match &t {
            Some(x) if tier_n.contains(x) => "N",
            Some(x) if tier_t.contains(x) => "T",
            _ => "none",
        };
        if tier == "N" { if let Some(k) = rule_key(&c.id) { n_rules.insert(k); } }
        *held_counts.entry(tier).or_default() += 1;
        held_j.insert(c.id.clone(), json!({"tier": tier, "template": t, "stratum": world_s[&c.id]}));
    }
    let mut excluded: BTreeMap<String, &str> = BTreeMap::new();
    let mut allowed: Vec<String> = Vec::new();
    let mut tier_of_train: BTreeMap<&str, usize> = BTreeMap::new();
    let mut train_canon: BTreeMap<String, String> = BTreeMap::new();
    for c in train {
        let t = canon_of(cn, c);
        train_canon.insert(c.id.clone(), t.clone().unwrap_or_else(|| format!("world:{}", c.id)));
        if t.as_ref().is_some_and(|x| tier_n.contains(x)) { excluded.insert(c.id.clone(), "tier_n_template"); continue; }
        if rule_key(&c.id).is_some_and(|k| n_rules.contains(&k)) { excluded.insert(c.id.clone(), "tier_n_rule"); continue; }
        if !has_types(c) { excluded.insert(c.id.clone(), "no_types"); continue; }
        *tier_of_train.entry(if t.as_ref().is_some_and(|x| tier_t.contains(x)) { "tier_t_template" } else { "no_heldout_template" }).or_default() += 1;
        allowed.push(c.id.clone());
    }
    allowed.sort();
    let mut shuf = allowed.clone();
    shuf.shuffle(&mut ChaCha8Rng::seed_from_u64(seed ^ 0x5a5a_5a5a));
    let n_val = ((allowed.len() as f64) * val_share).round() as usize;
    let mut val_random: Vec<String> = shuf[..n_val.min(shuf.len())].to_vec();
    val_random.sort();
    // the validation slice by canonical template: whole templates drawn at random until the share
    // is reached, so no validation world has a training world of its template
    let mut groups: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for id in &allowed { groups.entry(train_canon[id].as_str()).or_default().push(id.clone()); }
    let mut keys: Vec<&str> = groups.keys().copied().collect();
    keys.shuffle(&mut ChaCha8Rng::seed_from_u64(seed ^ 0x7e7e_7e7e));
    let mut val: Vec<String> = Vec::new();
    let mut val_templates = 0usize;
    for k in keys {
        if val.len() >= n_val { break; }
        val.extend(groups[k].iter().cloned());
        val_templates += 1;
    }
    val.sort();
    let random_shared = val_random.iter().filter(|id| allowed.iter().any(|o| o != *id && !val_random.contains(o) && train_canon[o] == train_canon[*id])).count();
    let mut ex_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for r in excluded.values() { *ex_counts.entry(r).or_default() += 1; }
    json!({
        "format": FORMAT, "seed": seed, "val_share": val_share, "inputs": inputs,
        "rule": "held-out final-rule canonical templates split at random within each family|kind stratum into two halves; Tier N training worlds (template or rule) excluded from the warm start and RL",
        "strata": strata_j, "tier_t": tier_t, "tier_n": tier_n,
        "heldout": held_j,
        "train": {"allowed": allowed, "validation": val, "validation_rule": "whole canonical templates drawn at random until the share is reached", "validation_random": val_random, "excluded": excluded},
        "counts": {"heldout_templates": tmpl_strata.len(), "tier_t_templates": tier_t.len(), "tier_n_templates": tier_n.len(), "heldout_worlds": held_counts,
                   "training_worlds": train.len(), "training_excluded": ex_counts, "training_allowed": allowed.len(), "allowed_by_template": tier_of_train,
                   "validation": val.len(), "validation_templates": val_templates, "rl_and_warm_start": allowed.len() - val.len(),
                   "validation_random": val_random.len(), "validation_random_with_a_training_world_of_its_template": random_shared},
    })
}

/// The split's hash: sha256 of its compact JSON without the `sha256` field.
pub fn hash_of(j: &J) -> String {
    let mut c = j.clone();
    if let Some(o) = c.as_object_mut() { o.remove("sha256"); }
    sha_hex(serde_json::to_string(&c).unwrap().as_bytes())
}

/// Writes the split with its hash; refuses to overwrite a different split.
pub fn write(path: &Path, mut j: J) -> Result<String, String> {
    let h = hash_of(&j);
    j["sha256"] = json!(h);
    if let Ok(old) = load(path) {
        if old.sha256 != h { return Err(format!("{}: a different split is there already ({}); remove it first", path.display(), old.sha256)); }
    }
    std::fs::write(path, serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
    Ok(h)
}

/// The library a part executes with: its manifest's starter and snapshot hashes.
pub fn lib_inputs(part_root: &Path) -> J {
    let j: J = std::fs::read_to_string(part_root.join("manifest.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
    json!({"starter": j["inputs"]["starter"]["sha256"], "snapshot": j["inputs"]["snapshot"]["sha256"]})
}

/// Refuses a run whose library or manifest differs from the split's: `lib` from `lib_inputs` of the
/// newest part the run reads, `manifest` the worlds file and `which` its role (`train` or
/// `heldout`).
pub fn check_inputs(s: &Split, lib: &J, manifest: &str, which: &str) -> Result<(), String> {
    if s.json["inputs"]["library"] != *lib { return Err(format!("the split read another library ({} against {lib})", s.json["inputs"]["library"])); }
    let h = sha_hex(&std::fs::read(manifest).map_err(|e| format!("{manifest}: {e}"))?);
    if s.json["inputs"][format!("{which}_manifest_sha256")].as_str() != Some(h.as_str()) { return Err(format!("{manifest} is not the split's {which} manifest")); }
    Ok(())
}

/// A split read back, its hash checked.
#[derive(Clone, Debug)]
pub struct Split {
    pub sha256: String,
    pub tier_n: BTreeSet<String>,
    pub tier_t: BTreeSet<String>,
    /// Held-out world → tier (T, N or none).
    pub heldout: BTreeMap<String, String>,
    pub allowed: BTreeSet<String>,
    pub validation: BTreeSet<String>,
    pub json: J,
}

impl Split {
    /// Allowed for the warm start and RL (allowed, not validation).
    pub fn trains(&self, id: &str) -> bool {
        self.allowed.contains(id) && !self.validation.contains(id)
    }
    pub fn tier(&self, id: &str) -> &str {
        self.heldout.get(id).map_or("none", |s| s.as_str())
    }
}

pub fn load(path: &Path) -> Result<Split, String> {
    let j: J = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
    if j["format"] != FORMAT { return Err(format!("{}: not a step split", path.display())); }
    let h = hash_of(&j);
    if j["sha256"].as_str() != Some(h.as_str()) { return Err(format!("{}: the hash does not match its content", path.display())); }
    let set = |v: &J| -> BTreeSet<String> { v.as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect() };
    let heldout = j["heldout"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v["tier"].as_str().unwrap_or("none").to_string())).collect()).unwrap_or_default();
    Ok(Split { sha256: h, tier_n: set(&j["tier_n"]), tier_t: set(&j["tier_t"]), heldout, allowed: set(&j["train"]["allowed"]), validation: set(&j["train"]["validation"]), json: j })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::library::Library;
    use crate::wm::given::{parse_id, program_of};

    fn case(id: &str) -> Case {
        let (steps, kind, _) = parse_id(id).unwrap();
        let program = program_of(&steps, kind == "nm");
        let sets = vec![(vec![(vec![super::super::value::Val::Int(1)], super::super::value::Val::Int(2))], vec![])];
        Case { id: id.into(), kind: if kind == "nm" { "near_miss".into() } else { "source".into() }, fresh: None, steps, nm: false, program, sets, overlap: None, tags: Vec::new() }
    }

    fn worlds() -> (Vec<Case>, Vec<Case>) {
        let held: Vec<Case> = ["gen/affine.src.-2,8.s1000000", "gen/affine.src.3,-8.s1000001", "gen/affine.src.5,1.s1000002", "gen/affine.src.7,2.s1000003"].iter().map(|x| case(x)).collect();
        let train: Vec<Case> = ["gen/affine.src.4,4.s2", "gen/affine.src.-2,8.s3", "gen/affine.src.9,9.s4"].iter().map(|x| case(x)).collect();
        (held, train)
    }

    /// The same inputs give the same split and hash; another seed may move templates but keeps the
    /// halves' sizes; Tier N training worlds are excluded.
    #[test]
    fn split_is_deterministic() {
        let lib = Library::empty();
        let cn = Canon::new(&lib);
        let (held, train) = worlds();
        let a = split(&held, &train, &cn, 7, 0.1, json!({}));
        let b = split(&held, &train, &cn, 7, 0.1, json!({}));
        assert_eq!(hash_of(&a), hash_of(&b));
        let c = split(&held, &train, &cn, 8, 0.1, json!({}));
        let nt = |j: &J| j["counts"]["tier_t_templates"].as_u64().unwrap() + j["counts"]["tier_n_templates"].as_u64().unwrap();
        assert_eq!(nt(&a), nt(&c));
        let n = a["tier_n"].as_array().unwrap().len();
        let t = a["tier_t"].as_array().unwrap().len();
        assert!(n.abs_diff(t) <= 1, "halves {t} {n}");
        // every training world is allowed or excluded, never both
        let allowed = a["train"]["allowed"].as_array().unwrap().len();
        let excl = a["train"]["excluded"].as_object().unwrap().len();
        assert_eq!(allowed + excl, train.len());
        // a training world with a Tier N world's rule is excluded
        for (id, v) in a["heldout"].as_object().unwrap() {
            if v["tier"] == "N" && id.contains("-2,8") { assert!(a["train"]["excluded"]["gen/affine.src.-2,8.s3"].is_string()); }
        }
    }

    #[test]
    fn written_split_checks_its_hash() {
        let lib = Library::empty();
        let cn = Canon::new(&lib);
        let (held, train) = worlds();
        let dir = std::env::temp_dir().join(format!("wm_step_split_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("split.json");
        let _ = std::fs::remove_file(&p);
        let h = write(&p, split(&held, &train, &cn, 7, 0.1, json!({}))).unwrap();
        let s = load(&p).unwrap();
        assert_eq!(s.sha256, h);
        assert!(write(&p, split(&held, &train, &cn, 99, 0.1, json!({"other": 1}))).is_err());
        let mut j: J = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        j["seed"] = json!(8);
        std::fs::write(&p, j.to_string()).unwrap();
        assert!(load(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
