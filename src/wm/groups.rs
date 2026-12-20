//! Executions grouped by class, the data of the composition and decomposition tasks (plan B,
//! "Composition and decomposition"). A build's task-2 rows are one execution each, shuffled over the
//! shards; this groups them by class: each class's first `max_exec` executions, every one as its
//! input and the value of every sub-tree outside a lambda (`v` steps; the `vs` steps of nodes inside
//! a lambda are left out). Two passes: the rows are spread by class hash over bucket files, then each
//! bucket is grouped in memory and written as one shard. The build is read only; the groups go to
//! another directory, with a `groups.json` listing the shards.
//!
//! A group line: `{"class": id, "execs": [{"input": [...], "v": {path: value, ...}}, ...]}`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde_json::{json, Value as J};

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct GroupShard {
    pub file: String,
    pub split: String,
    pub groups: usize,
    pub execs: usize,
    /// The shard file's sha256 (policy; empty in manifests written before it was recorded).
    #[serde(default)]
    pub sha256: String,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct GroupManifest {
    pub format: String,
    pub build: String,
    pub max_exec: usize,
    pub shards: Vec<GroupShard>,
    /// Task-2 files named in the build's manifest that were gone (retired) when read.
    pub gone: usize,
}

pub const FORMAT: &str = "noetic-wm-groups";

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// One task-2 line as a compact execution: (class, `{"input", "v"}`).
fn compact(line: &str) -> Option<(String, J)> {
    let j: J = serde_json::from_str(line).ok()?;
    let class = j["class"].as_str()?.to_string();
    let mut v = serde_json::Map::new();
    for s in j["steps"].as_array()? {
        if let (Some(p), Some(x)) = (s["p"].as_str(), s.get("v")) {
            v.insert(p.to_string(), x.clone());
        }
    }
    Some((class, json!({"input": j["input"], "v": v})))
}

/// Group build `build`'s task-2 rows (both splits) into `out`.
pub fn group_build(build: &Path, out: &Path, max_exec: usize, buckets: usize) -> Result<GroupManifest, String> {
    let m = super::stream::Manifest::open(build)?;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut gm = GroupManifest { format: FORMAT.into(), build: build.display().to_string(), max_exec, ..Default::default() };
    for split in ["train", "heldout"] {
        let tmp: Vec<std::path::PathBuf> = (0..buckets).map(|b| out.join(format!("bucket.{split}.{b:04}.tmp"))).collect();
        {
            let mut ws: Vec<BufWriter<File>> = tmp.iter().map(|p| File::create(p).map(|f| BufWriter::with_capacity(1 << 20, f)).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
            for f in m.files("task2", split) {
                let Ok(file) = File::open(&f) else {
                    gm.gone += 1;
                    continue;
                };
                for line in BufReader::with_capacity(1 << 20, file).lines() {
                    let line = line.map_err(|e| e.to_string())?;
                    let Some((class, x)) = compact(&line) else { continue };
                    let b = (fnv(&class) % buckets as u64) as usize;
                    writeln!(ws[b], "{}", json!({"class": class, "x": x})).map_err(|e| e.to_string())?;
                }
            }
            for w in &mut ws {
                w.flush().map_err(|e| e.to_string())?;
            }
        }
        for (b, p) in tmp.iter().enumerate() {
            let mut by: HashMap<String, Vec<J>> = HashMap::new();
            let mut order: Vec<String> = Vec::new();
            for line in BufReader::new(File::open(p).map_err(|e| e.to_string())?).lines() {
                let mut j: J = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                let class = j["class"].as_str().unwrap_or("").to_string();
                let e = by.entry(class.clone()).or_insert_with(|| {
                    order.push(class);
                    Vec::new()
                });
                if e.len() < max_exec {
                    e.push(j["x"].take());
                }
            }
            let name = format!("groups.{split}.{b:04}.jsonl");
            let mut w = BufWriter::new(File::create(out.join(&name)).map_err(|e| e.to_string())?);
            let mut sh = GroupShard { file: name, split: split.into(), ..Default::default() };
            for c in order {
                let ex = by.remove(&c).unwrap();
                sh.groups += 1;
                sh.execs += ex.len();
                writeln!(w, "{}", json!({"class": c, "execs": ex})).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
            drop(w);
            sh.sha256 = super::store::file_sha(&out.join(&sh.file))?;
            std::fs::remove_file(p).map_err(|e| e.to_string())?;
            gm.shards.push(sh);
        }
    }
    std::fs::write(out.join("groups.json"), serde_json::to_string_pretty(&gm).unwrap()).map_err(|e| e.to_string())?;
    Ok(gm)
}

/// Every shard of `dir`'s manifest checked against its recorded sha256: an error names a shard
/// whose file differs or that has no recorded hash.
pub fn verify(dir: &Path) -> Result<GroupManifest, String> {
    let gm = open(dir).ok_or_else(|| format!("{}: no groups.json", dir.display()))?;
    for s in &gm.shards {
        if s.sha256.is_empty() { return Err(format!("{}: shard {} has no recorded sha256", dir.display(), s.file)); }
        let h = super::store::file_sha(&dir.join(&s.file))?;
        if h != s.sha256 { return Err(format!("{}: shard {} has sha256 {h}, the manifest records {}", dir.display(), s.file, s.sha256)); }
    }
    Ok(gm)
}

/// The identity of the group files a reader uses (`--groups DIR`, one sub-folder per build):
/// per build, its `groups.json` sha256 (null when absent) and whether every shard records its own.
pub fn identity(dir: &Path, builds: &[std::path::PathBuf]) -> J {
    let mut out = serde_json::Map::new();
    for b in builds {
        let Some(name) = b.file_name() else { continue };
        let g = dir.join(name);
        let m = super::store::file_sha(&g.join("groups.json")).ok();
        let hashed = open(&g).map(|gm| gm.shards.iter().all(|s| !s.sha256.is_empty()));
        out.insert(name.to_string_lossy().to_string(), json!({"groups_json_sha256": m, "shards_hashed": hashed}));
    }
    J::Object(out)
}

/// The group manifest of `dir`, if there is one.
pub fn open(dir: &Path) -> Option<GroupManifest> {
    serde_json::from_str(&std::fs::read_to_string(dir.join("groups.json")).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::build::{build, Config as BuildConfig};

    /// A small build's task-2 rows grouped: every class once per split, at most `max_exec`
    /// executions, only `v` steps, the executions all counted.
    #[test]
    fn groups_of_a_build() {
        let root = std::env::temp_dir().join(format!("wm_groups_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut c = BuildConfig::new(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), root.join("b").to_str().unwrap());
        c.exec_target = 3000;
        c.t1_sets = 2;
        build(&c).unwrap();
        let gm = group_build(&root.join("b"), &root.join("g"), 6, 4).unwrap();
        let m = crate::wm::stream::Manifest::open(&root.join("b")).unwrap();
        assert_eq!(gm.shards.len(), 8);
        let mut seen = std::collections::HashSet::new();
        let mut execs = 0;
        for s in &gm.shards {
            for l in BufReader::new(File::open(root.join("g").join(&s.file)).unwrap()).lines() {
                let j: J = serde_json::from_str(&l.unwrap()).unwrap();
                assert!(seen.insert((s.split.clone(), j["class"].as_str().unwrap().to_string())), "a class twice in a split");
                let ex = j["execs"].as_array().unwrap();
                assert!(!ex.is_empty() && ex.len() <= 6);
                execs += ex.len();
                assert!(ex.iter().all(|e| e["v"].is_object() && e["v"].get("").is_some()));
            }
        }
        assert_eq!(execs, gm.shards.iter().map(|s| s.execs).sum::<usize>());
        assert!(execs <= m.rows("task2", "train") + m.rows("task2", "heldout") && execs > 0);
        assert!(open(&root.join("g")).is_some());
        // policy (OPEN 22): every shard records its sha256, and a changed shard fails the check
        assert!(gm.shards.iter().all(|s| s.sha256.len() == 64));
        assert!(verify(&root.join("g")).is_ok());
        let f = root.join("g").join(&gm.shards[0].file);
        std::fs::write(&f, format!("{}\n", std::fs::read_to_string(&f).unwrap())).unwrap();
        assert!(verify(&root.join("g")).unwrap_err().contains(&gm.shards[0].file));
        let id = identity(&root, &[root.join("g")]);
        assert_eq!(id["g"]["shards_hashed"], true);
        assert_eq!(id["g"]["groups_json_sha256"].as_str().map(str::len), Some(64));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
