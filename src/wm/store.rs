//! The world model's dataset store: raw sources kept once, and versioned datasets built
//! from them, so that experiments name a version instead of a build directory.
//!
//! - **Raw sources** (`raw/<kind>/<sha16>-<name>`, read-only copies, listed in `raw/index.jsonl`):
//!   the starter library, library snapshots, traces, search banks, the generator's training and
//!   held-out manifests. Each is kept by its content hash and never derived again.
//! - **Parts** (`parts/pNNN/`): one builder output each (`build`), its manifest, shards and
//!   evaluation files with their sha256, and `known.json`: the classes it holds and the trace files,
//!   bank files and library entries it derived rows from. A part is written once and never changed.
//! - **Versions** (`vNNN/version.json`): an ordered list of parts (by the sha256 of their manifests
//!   and known files), the raw sources they derive from (by hash), the counts per task, split and
//!   source, and the version's own sha256 over the rest of the file. A new version is its parent's
//!   parts plus new ones: an incremental part skips the files and entries the earlier parts derived
//!   rows from and writes no rows for a class they hold (`build::Known`), and its random and
//!   mutated programs come from a new seed. Nothing is copied: a version references its parts.
//! - **Splits:** the builder's, unchanged (starter families by a seeded shuffle per category, worlds
//!   by sha256 of the split seed and the world id, random-only classes by their id); the
//!   generator's held-out worlds are never in a version (`check_heldout`).
//!
//! The trainer, task 5 and the readouts take a version (`--data`): its parts are its builds.
//! Diagnostics only; no path of the store is written into code.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value as J};

use super::build::{self, entry_key, sha_hex, Known};
use super::given;
use super::read;
use super::stream::Manifest;

pub const FORMAT: &str = "noetic-wm-dataset";
pub const VERSION: i64 = 1;

/// A raw source in the store.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RawRec {
    /// starter, snapshot, trace, bank, given_train, given_heldout.
    pub kind: String,
    pub sha256: String,
    /// The source's file name where it was found.
    pub name: String,
    pub bytes: u64,
    /// The copy's path in the store, relative to its root.
    pub path: String,
}

/// A part of a version.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PartRec {
    pub name: String,
    pub manifest_sha256: String,
    pub known_sha256: String,
    /// "imported" (an earlier build, linked in) or "built" (an incremental build in the store).
    pub how: String,
    pub gen_seed: u64,
    pub code_commit: String,
    pub bytes: u64,
    /// Classes with rows in this part.
    pub classes: u64,
    pub rows: BTreeMap<String, u64>,
    /// Classes by the source of their representative.
    pub sources: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Version {
    pub format: String,
    pub version: i64,
    pub name: String,
    pub parent: Option<String>,
    pub parts: Vec<PartRec>,
    /// The raw sources the parts derive from that the store holds, by hash.
    pub raw: Vec<RawRec>,
    /// Hashes the parts name that the store does not hold (sources gone before the store kept them).
    pub raw_missing: Vec<String>,
    pub counts: J,
    pub split: J,
    /// Rows not written as shards, and the slots for later row kinds.
    pub slots: J,
    /// sha256 of the file's canonical JSON with this field empty.
    pub sha256: String,
}

impl Version {
    fn digest(&self) -> String {
        let mut v = self.clone();
        v.sha256 = String::new();
        sha_hex(serde_json::to_string(&v).unwrap().as_bytes())
    }
}

pub fn file_sha(p: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|x| format!("{x:02x}")).collect())
}

fn read_json(p: &Path) -> Result<J, String> {
    serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))
}

fn link_tree(from: &Path, to: &Path) -> Result<u64, String> {
    std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
    let mut n = 0;
    for e in std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if src.is_dir() {
            n += link_tree(&src, &dst)?;
        } else {
            std::fs::hard_link(&src, &dst).map_err(|e| format!("{} -> {}: {e}", src.display(), dst.display()))?;
            n += 1;
        }
    }
    Ok(n)
}

fn set_readonly(p: &Path) {
    if let Ok(m) = std::fs::metadata(p) {
        let mut perm = m.permissions();
        perm.set_readonly(true);
        let _ = std::fs::set_permissions(p, perm);
    }
}

pub struct Store {
    pub root: PathBuf,
}

impl Store {
    pub fn open(root: &Path) -> Result<Store, String> {
        for d in ["raw", "parts"] {
            std::fs::create_dir_all(root.join(d)).map_err(|e| format!("{}: {e}", root.display()))?;
        }
        Ok(Store { root: root.to_path_buf() })
    }

    pub fn raw_index(&self) -> Vec<RawRec> {
        let Ok(f) = std::fs::File::open(self.root.join("raw/index.jsonl")) else { return Vec::new() };
        BufReader::new(f).lines().map_while(Result::ok).filter_map(|l| serde_json::from_str(&l).ok()).collect()
    }

    pub fn find_raw(&self, sha: &str) -> Option<RawRec> {
        self.raw_index().into_iter().find(|r| r.sha256 == sha)
    }

    pub fn raw_path(&self, r: &RawRec) -> PathBuf {
        self.root.join(&r.path)
    }

    /// Keep a copy of `p` as a raw source of `kind` (once per content hash).
    pub fn ingest(&self, kind: &str, p: &Path) -> Result<RawRec, String> {
        let sha = file_sha(p)?;
        if let Some(r) = self.find_raw(&sha) {
            return Ok(r);
        }
        let name = p.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
        let rel = format!("raw/{kind}/{}-{name}", &sha[..16]);
        let dst = self.root.join(&rel);
        std::fs::create_dir_all(dst.parent().unwrap()).map_err(|e| e.to_string())?;
        let tmp = dst.with_extension("tmp");
        std::fs::copy(p, &tmp).map_err(|e| format!("{}: {e}", p.display()))?;
        if file_sha(&tmp)? != sha {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: changed while it was copied", p.display()));
        }
        std::fs::rename(&tmp, &dst).map_err(|e| e.to_string())?;
        set_readonly(&dst);
        let r = RawRec { kind: kind.into(), sha256: sha, name, bytes: std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0), path: rel };
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.root.join("raw/index.jsonl")).map_err(|e| e.to_string())?;
        writeln!(f, "{}", serde_json::to_string(&r).unwrap()).map_err(|e| e.to_string())?;
        Ok(r)
    }

    pub fn versions(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.root).map(|r| r.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.len() == 4 && n.starts_with('v') && n[1..].chars().all(|c| c.is_ascii_digit())).filter(|n| self.root.join(n).join("version.json").exists()).collect()).unwrap_or_default();
        v.sort();
        v
    }

    pub fn latest(&self) -> Option<String> {
        self.versions().pop()
    }

    /// Version `name` (`vNNN`, or a path to a version directory under the store), its own hash checked.
    pub fn load(&self, name: &str) -> Result<Version, String> {
        let n = Path::new(name).file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_else(|| name.to_string());
        let v: Version = serde_json::from_value(read_json(&self.root.join(&n).join("version.json"))?).map_err(|e| format!("{n}: {e}"))?;
        if v.format != FORMAT {
            return Err(format!("{n}: not a world-model dataset version"));
        }
        if v.digest() != v.sha256 {
            return Err(format!("{n}: the version file's hash does not check"));
        }
        Ok(v)
    }

    pub fn part_dir(&self, part: &str) -> PathBuf {
        self.root.join("parts").join(part)
    }

    /// The build directories of version `v`, after checking each part's manifest and known file
    /// against the version (the shards are checked by the trainer's sample, or by `verify`).
    pub fn part_dirs(&self, v: &Version) -> Result<Vec<PathBuf>, String> {
        v.parts.iter().map(|p| {
            let d = self.part_dir(&p.name);
            if file_sha(&d.join("manifest.json"))? != p.manifest_sha256 {
                return Err(format!("{}: part {}'s manifest does not check", v.name, p.name));
            }
            if file_sha(&d.join("known.json"))? != p.known_sha256 {
                return Err(format!("{}: part {}'s known file does not check", v.name, p.name));
            }
            Ok(d)
        }).collect()
    }

    /// Every check of version `name`: the version's hash, each part's manifest and known file, every
    /// shard and evaluation file (`Manifest::verify`; a retired shard is named, not checked), and every
    /// raw source the version lists.
    pub fn verify(&self, name: &str) -> Result<J, String> {
        let v = self.load(name)?;
        let dirs = self.part_dirs(&v)?;
        let mut files = 0;
        for d in &dirs {
            let m = Manifest::open(d)?;
            m.verify()?;
            files += m.shards.len() + m.evals.len();
        }
        for r in &v.raw {
            if file_sha(&self.raw_path(r))? != r.sha256 {
                return Err(format!("{}: raw source {} does not check", v.name, r.path));
            }
        }
        Ok(json!({"version": v.name, "sha256": v.sha256, "parts": v.parts.len(), "files_checked": files, "raw_checked": v.raw.len(), "raw_missing": v.raw_missing.len()}))
    }

    /// The union of what version `v`'s parts hold.
    pub fn known(&self, v: Option<&Version>) -> Result<Known, String> {
        let mut k = Known::default();
        for p in v.map(|v| v.parts.as_slice()).unwrap_or(&[]) {
            let j = read_json(&self.part_dir(&p.name).join("known.json"))?;
            let set = |key: &str| -> HashSet<String> { j[key].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default() };
            k.classes.extend(set("classes"));
            k.traces.extend(set("traces"));
            k.entries.extend(set("entries"));
            k.banks.extend(set("banks"));
        }
        Ok(k)
    }

    fn next_part(&self) -> String {
        let n = std::fs::read_dir(self.root.join("parts")).map(|r| r.filter_map(|e| e.ok()).filter(|e| !e.file_name().to_string_lossy().ends_with(".tmp")).count()).unwrap_or(0);
        format!("p{n:03}")
    }

    /// Write the part's known file and its record.
    fn seal(&self, part: &str, how: &str, entries: Option<Vec<String>>) -> Result<PartRec, String> {
        let d = self.part_dir(part);
        let m = read_json(&d.join("manifest.json"))?;
        let man = Manifest::open(&d)?;
        let mut classes: Vec<String> = Vec::new();
        let mut with_rows = 0u64;
        for f in man.files("classes", "train").into_iter().chain(man.files("classes", "heldout")) {
            for l in BufReader::new(std::fs::File::open(&f).map_err(|e| e.to_string())?).lines() {
                let j: J = serde_json::from_str(&l.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                classes.push(j["class"].as_str().unwrap_or_default().to_string());
                with_rows += u64::from(j["known"] != json!(true));
            }
        }
        let refused: HashSet<String> = m["inputs"]["traces_refused"].as_array().map(|a| a.iter().filter_map(|x| x["file"].as_str().map(str::to_string)).collect()).unwrap_or_default();
        let traces: Vec<String> = match m["derived"]["traces"].as_array() {
            Some(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            None => m["inputs"]["traces"].as_array().map(|a| a.iter().filter(|t| !refused.contains(t["file"].as_str().unwrap_or(""))).filter_map(|t| t["sha256"].as_str().map(str::to_string)).collect()).unwrap_or_default(),
        };
        let entries: Vec<String> = match (entries, m["derived"]["entries"].as_array()) {
            (Some(e), _) => e,
            (None, Some(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            (None, None) => Vec::new(),
        };
        let banks: Vec<String> = m["derived"]["banks"].as_array().map(|a| a.iter().filter_map(|b| b["sha256"].as_str().map(str::to_string)).collect()).unwrap_or_default();
        let known = json!({"part": part, "classes": classes, "traces": traces, "entries": entries, "banks": banks});
        std::fs::write(d.join("known.json"), serde_json::to_string(&known).unwrap()).map_err(|e| e.to_string())?;
        let num = |x: &J| -> BTreeMap<String, u64> { x.as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0))).collect()).unwrap_or_default() };
        Ok(PartRec {
            name: part.into(), manifest_sha256: file_sha(&d.join("manifest.json"))?, known_sha256: file_sha(&d.join("known.json"))?, how: how.into(),
            gen_seed: m["seeds"]["gen"].as_u64().unwrap_or(0), code_commit: m["code_commit"].as_str().unwrap_or_default().into(), bytes: m["bytes"].as_u64().unwrap_or(0),
            classes: with_rows, rows: num(&m["rows"]), sources: num(&m["sources"]["classes_by_representative"]),
        })
    }

    /// Link an earlier build directory in as a part (hard links: no copy). Its library entry keys
    /// come from its manifest, or from its snapshot when the store holds it (with `starter`).
    pub fn import_build(&self, dir: &Path) -> Result<PartRec, String> {
        let m = read_json(&dir.join("manifest.json"))?;
        if m["format"] != json!(build::FORMAT) {
            return Err(format!("{}: not a world-model build", dir.display()));
        }
        if dir.join("RETIRED").exists() {
            return Err(format!("{}: a retired build (its training shards are gone)", dir.display()));
        }
        let part = self.next_part();
        let tmp = self.part_dir(&format!("{part}.tmp"));
        let _ = std::fs::remove_dir_all(&tmp);
        link_tree(dir, &tmp)?;
        let entries = if m["derived"]["entries"].is_array() {
            None
        } else {
            let raw = |key: &str| m["inputs"][key]["sha256"].as_str().and_then(|s| self.find_raw(s)).map(|r| self.raw_path(&r));
            match (raw("starter"), raw("snapshot")) {
                (Some(st), snap) => Some(read::read_library(st.to_str().unwrap(), snap.as_ref().and_then(|p| p.to_str()))?.entries.iter().map(entry_key).collect()),
                _ => Some(Vec::new()),
            }
        };
        std::fs::rename(&tmp, self.part_dir(&part)).map_err(|e| e.to_string())?;
        self.seal(&part, "imported", entries)
    }

    /// Build an incremental part on top of version `parent` (`cfg.out` and `cfg.known` are set here).
    pub fn build_part(&self, mut cfg: build::Config, parent: Option<&Version>) -> Result<PartRec, String> {
        cfg.known = Some(self.known(parent)?);
        let part = self.next_part();
        let tmp = self.part_dir(&format!("{part}.tmp"));
        let _ = std::fs::remove_dir_all(&tmp);
        cfg.out = tmp.to_string_lossy().to_string();
        build::build(&cfg)?;
        std::fs::rename(&tmp, self.part_dir(&part)).map_err(|e| e.to_string())?;
        self.seal(&part, "built", None)
    }

    /// A part derived from earlier parts: `write` fills the new part's directory
    /// (its manifest, shards and evaluation files); the part is sealed as "derived".
    pub fn derived_part(&self, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<PartRec, String> {
        let part = self.next_part();
        let tmp = self.part_dir(&format!("{part}.tmp"));
        let _ = std::fs::remove_dir_all(&tmp);
        write(&tmp)?;
        std::fs::rename(&tmp, self.part_dir(&part)).map_err(|e| e.to_string())?;
        self.seal(&part, "derived", Some(Vec::new()))
    }

    /// A new version: `parent`'s parts and `parts` after them.
    pub fn commit(&self, parent: Option<&Version>, parts: Vec<PartRec>) -> Result<Version, String> {
        self.commit_with(parent, parts, None, None)
    }

    /// `commit` with the version's split and slots stated by the caller (a store of another domain,
    /// whose parts follow their own split rule); `None` keeps the program-world text.
    pub fn commit_with(&self, parent: Option<&Version>, parts: Vec<PartRec>, split: Option<J>, slots: Option<J>) -> Result<Version, String> {
        let mut all: Vec<PartRec> = parent.map(|v| v.parts.clone()).unwrap_or_default();
        all.extend(parts);
        let n = self.versions().last().map(|v| v[1..].parse::<usize>().unwrap() + 1).unwrap_or(1);
        let name = format!("v{n:03}");
        // the raw sources the parts derive from: each part's manifest inputs
        let mut want: BTreeMap<String, String> = BTreeMap::new();
        for p in &all {
            let m = read_json(&self.part_dir(&p.name).join("manifest.json"))?;
            let i = &m["inputs"];
            for k in ["starter", "snapshot"] {
                if let Some(s) = i[k]["sha256"].as_str() { want.insert(s.into(), k.into()); }
            }
            for (k, key) in [("traces", "trace"), ("banks", "bank")] {
                for t in i[k].as_array().into_iter().flatten() {
                    if let Some(s) = t["sha256"].as_str() { want.insert(s.into(), key.into()); }
                }
            }
            if let Some(s) = i["given"]["manifest_sha256"].as_str() { want.insert(s.into(), "given_train".into()); }
        }
        let index: BTreeMap<String, RawRec> = self.raw_index().into_iter().map(|r| (r.sha256.clone(), r)).collect();
        let raw: Vec<RawRec> = want.keys().filter_map(|s| index.get(s).cloned()).collect();
        let raw_missing: Vec<String> = want.keys().filter(|s| !index.contains_key(*s)).cloned().collect();
        let mut rows: BTreeMap<String, u64> = BTreeMap::new();
        let mut sources: BTreeMap<String, u64> = BTreeMap::new();
        for p in &all {
            for (k, x) in &p.rows { *rows.entry(k.clone()).or_default() += x; }
            for (k, x) in &p.sources { *sources.entry(k.clone()).or_default() += x; }
        }
        let classes: u64 = all.iter().map(|p| p.classes).sum();
        let bytes: u64 = all.iter().map(|p| p.bytes).sum();
        let mut v = Version {
            format: FORMAT.into(), version: VERSION, name: name.clone(), parent: parent.map(|v| v.name.clone()), parts: all, raw, raw_missing,
            counts: json!({"classes_with_rows": classes, "rows": rows, "classes_by_source": sources, "bytes": bytes,
                           "note": "a class two imported parts both hold has rows in both; the trainer keeps the first part's (one class per behaviour)"}),
            split: split.unwrap_or_else(|| json!({"rule": "the builder's: starter families by a seeded shuffle per category (10%), worlds by sha256(split seed, world id) (20%), random-only classes by sha256(split seed, class id) mod 10; a class is held out when any member's family or world is; in a part built since v005, a class with search-bank members only when a family or world of its other members is, or when it is a held-out world's final rule",
                          "split_seed": 20261102, "generator_heldout": "the generator's held-out worlds (seed at least 1,000,000, or an id of its held-out manifest) are refused by the builder and checked by check_heldout"})),
            slots: slots.unwrap_or_else(|| json!({"task5": "rows derived at read time from the version's raw traces (wm_task5 --data)", "composition": "reserved: composition and decomposition rows (not yet built)"})),
            sha256: String::new(),
        };
        v.sha256 = v.digest();
        let d = self.root.join(&name);
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        std::fs::write(d.join("version.json.tmp"), serde_json::to_string_pretty(&v).unwrap()).map_err(|e| e.to_string())?;
        std::fs::rename(d.join("version.json.tmp"), d.join("version.json")).map_err(|e| e.to_string())?;
        Ok(v)
    }

    /// The generator's held-out worlds are in no part of version `name`: no class row names one as
    /// its family (a world of the held-out manifest, or a seed of at least 1,000,000), no given class
    /// has one's behaviour on the probe inputs, and no part's manifest lists one among its worlds.
    /// The classes of other sources that are a held-out world's behaviour by chance are counted (the
    /// builder drops them from every source since the store began; imported builds may hold some).
    pub fn check_heldout(&self, name: &str, heldout_manifest: &str) -> Result<J, String> {
        let v = self.load(name)?;
        let held: HashSet<String> = given::manifest_ids(heldout_manifest)?.0.into_iter().collect();
        let ids = build::heldout_class_ids(heldout_manifest)?;
        let (mut rows, mut by_chance) = (0u64, 0u64);
        for d in self.part_dirs(&v)? {
            let m = Manifest::open(&d)?;
            let mj = read_json(&d.join("manifest.json"))?;
            if let Some(w) = mj["split"]["heldout_worlds"].as_array().into_iter().flatten().filter_map(|w| w.as_str()).find(|w| given::heldout_world(w, &held)) {
                return Err(format!("{}: part {} lists the held-out world {w}", v.name, d.display()));
            }
            for f in m.files("classes", "train").into_iter().chain(m.files("classes", "heldout")) {
                for l in BufReader::new(std::fs::File::open(&f).map_err(|e| e.to_string())?).lines() {
                    let j: J = serde_json::from_str(&l.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                    rows += 1;
                    if let Some(w) = j["families"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).find(|w| given::heldout_world(w, &held)) {
                        return Err(format!("{}: class {} has the held-out world {w}", v.name, j["class"]));
                    }
                    if j["class"].as_str().is_some_and(|c| ids.contains(c)) {
                        if j["members"]["given"].as_u64().is_some() {
                            return Err(format!("{}: given class {} has a held-out world's behaviour", v.name, j["class"]));
                        }
                        by_chance += 1;
                    }
                }
            }
        }
        Ok(json!({"version": v.name, "heldout_worlds": held.len(), "heldout_behaviour_classes": ids.len(), "class_rows_checked": rows, "other_classes_with_a_heldout_behaviour": by_chance}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(out: &Path, seed: u64) -> build::Config {
        let mut c = build::Config::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), out.to_str().unwrap());
        c.exec_target = 3000;
        c.class_target = 150;
        c.t1_sets = 2;
        c.gen_seed = seed;
        c
    }

    fn class_ids(d: &Path) -> Vec<(String, bool)> {
        let m = Manifest::open(d).unwrap();
        m.files("classes", "train").into_iter().chain(m.files("classes", "heldout")).flat_map(|f| std::fs::read_to_string(f).unwrap().lines().map(|l| {
            let j: J = serde_json::from_str(l).unwrap();
            (j["class"].as_str().unwrap().to_string(), j["known"] == json!(true))
        }).collect::<Vec<_>>()).collect()
    }

    /// An imported build and an incremental part on it: the import links (no copy), the part holds
    /// only classes new to the version (a known class at most as a held-out class row), every hash
    /// checks, a changed shard or version file is refused, and the generator's held-out worlds are
    /// in no part.
    #[test]
    fn versions_import_increment_verify_and_hold_out() {
        let root = std::env::temp_dir().join(format!("wm_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let b0 = root.join("b0");
        build::build(&small(&b0, 1)).unwrap();
        let st = Store::open(&root.join("store")).unwrap();
        let starter = st.ingest("starter", Path::new(&small(&b0, 1).starter)).unwrap();
        assert_eq!(st.ingest("starter", Path::new(&small(&b0, 1).starter)).unwrap(), starter, "one copy per content");
        assert!(std::fs::metadata(st.raw_path(&starter)).unwrap().permissions().readonly());
        let p0 = st.import_build(&b0).unwrap();
        let v1 = st.commit(None, vec![p0]).unwrap();
        assert_eq!((v1.name.as_str(), v1.parts.len(), v1.raw.len()), ("v001", 1, 1));
        // The link count is read through a Unix-only API; elsewhere the import still runs, unchecked here.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let shard = Manifest::open(&b0).unwrap().files("task2", "train")[0].clone();
            assert!(std::fs::metadata(&shard).unwrap().nlink() >= 2, "imported by a hard link");
        }
        // the increment: a new seed, only new classes
        let mut c = small(Path::new(""), 2);
        c.starter = st.raw_path(&starter).to_string_lossy().to_string();
        let p1 = st.build_part(c, Some(&v1)).unwrap();
        let v2 = st.commit(Some(&v1), vec![p1.clone()]).unwrap();
        assert_eq!((v2.name.as_str(), v2.parts.len(), v2.parent.as_deref()), ("v002", 2, Some("v001")));
        let first: HashSet<String> = class_ids(&st.part_dir("p000")).into_iter().map(|x| x.0).collect();
        let second = class_ids(&st.part_dir("p001"));
        let m1 = read_json(&st.part_dir("p001").join("manifest.json")).unwrap();
        assert!(m1["incremental"]["skipped"]["library entries"].as_u64().unwrap() > 50, "{}", m1["incremental"]);
        assert!(second.iter().filter(|(_, k)| !k).all(|(id, _)| !first.contains(id)), "a class with rows in two parts");
        assert!(second.iter().filter(|(_, k)| *k).all(|(id, _)| first.contains(id)));
        assert!(p1.classes >= 150, "{}", p1.classes);
        assert_eq!(st.known(Some(&v2)).unwrap().classes.len(), first.len() + second.iter().filter(|(_, k)| !k).count());
        assert_eq!(st.verify("v002").unwrap()["parts"], 2);
        assert_eq!(st.part_dirs(&st.load("v002").unwrap()).unwrap(), vec![st.part_dir("p000"), st.part_dir("p001")]);
        // the generator's held-out worlds: in no part; a class naming one is refused
        let held = root.join("heldout.tsv");
        std::fs::write(&held, "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\ngen/affine.src.3,1.s1000000\taffine\tsrc\tsource\t3,1\t1000000\theldout\n").unwrap();
        let ok = st.check_heldout("v002", held.to_str().unwrap()).unwrap();
        assert!(ok["class_rows_checked"].as_u64().unwrap() > 300 && ok["heldout_behaviour_classes"] == 1, "{ok}");
        // a changed shard, a changed version file
        let f = Manifest::open(&st.part_dir("p001")).unwrap().files("task1", "train")[0].clone();
        let body = std::fs::read_to_string(&f).unwrap();
        std::fs::write(&f, body.replacen('1', "2", 1)).unwrap();
        assert!(st.verify("v002").is_err());
        std::fs::write(&f, body).unwrap();
        assert!(st.verify("v002").is_ok());
        let vf = root.join("store/v002/version.json");
        let text = std::fs::read_to_string(&vf).unwrap();
        std::fs::write(&vf, text.replacen("\"v001\"", "\"v000\"", 1)).unwrap();
        assert!(st.load("v002").is_err(), "the version file's hash");
        std::fs::write(&vf, &text).unwrap();
        // a part whose class names a held-out world is refused
        let cls = Manifest::open(&st.part_dir("p001")).unwrap().files("classes", "train")[0].clone();
        let orig = std::fs::read_to_string(&cls).unwrap();
        let mut j: J = serde_json::from_str(orig.lines().next().unwrap()).unwrap();
        j["families"] = json!(["world:gen/affine.src.3,1.s1000000"]);
        std::fs::write(&cls, format!("{j}\n{}", orig.lines().skip(1).map(|l| format!("{l}\n")).collect::<String>())).unwrap();
        assert!(st.check_heldout("v002", held.to_str().unwrap()).unwrap_err().contains("held-out world"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
