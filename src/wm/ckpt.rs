//! Binary checkpoints of the world model: one directory per checkpoint, a JSON header
//! (`header.json`, written by the trainer) beside raw little-endian f32 files: `vars.bin`,
//! `target.bin` (the EMA target), `adam_m.bin` and `adam_v.bin` (Adam's moments, by var). Each file's
//! tensors are listed in the header by name, shape and offset (in values). A checkpoint is written
//! into a temporary directory and renamed when complete, so a stopped run never leaves half of one.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::nn::VarMap;
use crate::tensor::{default_device, Tensor};

pub const FORMAT: &str = "noetic-wm-ckpt";
pub const VERSION: i64 = 1;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TensorRec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: u64,
}

/// Write `ts` to `path` as raw little-endian f32; their records.
pub fn write_bin(path: &Path, ts: &[(&str, &Tensor)]) -> Result<Vec<TensorRec>, String> {
    let mut f = BufWriter::with_capacity(1 << 22, std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut recs = Vec::with_capacity(ts.len());
    let mut off = 0u64;
    for (name, t) in ts {
        let v = t.to_vec();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        recs.push(TensorRec { name: name.to_string(), shape: t.shape().to_vec(), offset: off });
        off += v.len() as u64;
    }
    f.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(recs)
}

/// The tensors of `recs` from `path`, on the thread's default device.
pub fn read_bin(path: &Path, recs: &[TensorRec]) -> Result<Vec<(String, Tensor)>, String> {
    let mut b = Vec::new();
    std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("{}: {e}", path.display()))?;
    recs.iter().map(|r| {
        let n: usize = r.shape.iter().product();
        let (a, z) = (4 * r.offset as usize, 4 * (r.offset as usize + n));
        let s = b.get(a..z).ok_or_else(|| format!("{}: {} runs past the end", path.display(), r.name))?;
        let v: Vec<f32> = s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok((r.name.clone(), Tensor::from_data(v, r.shape.clone()).to(default_device())))
    }).collect()
}

pub fn varmap(ts: Vec<(String, Tensor)>) -> VarMap {
    let mut m = VarMap::new();
    for (n, t) in ts {
        m.insert(n, t).expect("distinct names");
    }
    m
}

pub fn named(m: &VarMap) -> Vec<(&str, &Tensor)> {
    m.iter().collect()
}

/// The Adam step counts (the engine's per-var bias-correction counts, `Adam::steps`) to restore
/// for the vars `names`, from a checkpoint whose Adam state covers `saved_names` and holds the
/// global count `t` and, when it was written with them, the per-var counts `saved` (in
/// `saved_names`' order). A var the checkpoint lacks (added at resume, with zero moments) starts
/// at 0. A checkpoint written before per-var counts (`saved` is `None`) still loads: each of its
/// vars gets the global count `t`, the rule of the single count it was trained under.
pub fn adam_steps(names: &[String], saved_names: &[String], saved: Option<&[u64]>, t: u64) -> Result<Vec<u64>, String> {
    if let Some(s) = saved {
        if s.len() != saved_names.len() {
            return Err(format!("the checkpoint holds {} Adam step counts for {} vars", s.len(), saved_names.len()));
        }
    }
    let at: std::collections::HashMap<&str, usize> = saved_names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
    Ok(names.iter().map(|n| match (at.get(n.as_str()), saved) {
        (None, _) => 0,
        (Some(&i), Some(s)) => s[i],
        (Some(_), None) => t,
    }).collect())
}

/// Restores Adam's moments, global count and per-var counts; a mismatch (count, shape, dtype, a
/// var's count above the global one) is an error that leaves the optimizer unchanged.
pub fn restore_adam(opt: &mut crate::nn::Adam, m: Vec<Tensor>, v: Vec<Tensor>, t: u64, steps: Vec<u64>) -> Result<(), String> {
    opt.try_set_state(m, v, t, steps)
}

/// The temporary directory of checkpoint `dir`; `commit` renames it into place.
pub fn staging(dir: &Path) -> PathBuf {
    dir.with_extension("tmp")
}

/// Puts a complete staging directory in place of `dir`: the old `dir` is renamed aside first (an
/// open handle in it then fails the rename, not a delete half done), the staging directory renamed
/// in, and the old one deleted as far as it can be. On an error the old `dir` is put back.
pub fn commit(dir: &Path) -> Result<(), String> {
    let old = dir.with_extension("old");
    let _ = std::fs::remove_dir_all(&old);
    let had = dir.exists();
    if had {
        std::fs::rename(dir, &old).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    if let Err(e) = std::fs::rename(staging(dir), dir) {
        if had { let _ = std::fs::rename(&old, dir); }
        return Err(format!("{}: {e}", dir.display()));
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

/// The newest complete checkpoint under `run` (by step).
pub fn latest(run: &Path) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(run).ok()?.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("ckpt_") && !n.ends_with(".tmp") && !n.ends_with(".old")) && p.join("header.json").exists())
        .collect();
    v.sort();
    v.pop()
}

/// Removes all but the newest `keep` complete `ckpt_*` checkpoints under `run` (by step; `best/`
/// and staging directories are left alone); the names removed.
pub fn prune(run: &Path, keep: usize) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(run) else { return Vec::new() };
    let mut v: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("ckpt_") && !n.ends_with(".tmp") && !n.ends_with(".old")) && p.join("header.json").exists())
        .collect();
    v.sort();
    let n = v.len().saturating_sub(keep.max(1));
    v.into_iter().take(n).filter(|p| std::fs::remove_dir_all(p).is_ok()).filter_map(|p| p.file_name().map(|x| x.to_string_lossy().to_string())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_round_trip_exactly() {
        let d = std::env::temp_dir().join(format!("wm_ckpt_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let a = Tensor::from_data(vec![1.5, -0.0, f32::MIN_POSITIVE, 3.25e-7, 7.0, -2.0], vec![1, 2, 3]);
        let b = Tensor::from_data(vec![0.1; 4], vec![1, 1, 4]);
        let recs = write_bin(&d.join("x.bin"), &[("a", &a), ("b", &b)]).unwrap();
        assert_eq!(recs[1].offset, 6);
        let back = read_bin(&d.join("x.bin"), &recs).unwrap();
        assert_eq!(back[0].1.to_vec().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), a.to_vec().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(back[1].1.shape(), &[1, 1, 4]);
        std::fs::create_dir_all(d.join("ckpt_0000002.tmp")).unwrap();
        std::fs::write(d.join("ckpt_0000002.tmp/header.json"), "{}").unwrap();
        assert!(latest(&d).is_none());
        commit(&d.join("ckpt_0000002")).unwrap();
        assert_eq!(latest(&d).unwrap(), d.join("ckpt_0000002"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Pruning keeps the newest checkpoints by step and leaves `best/` and staging directories.
    #[test]
    fn prune_keeps_the_newest() {
        let d = std::env::temp_dir().join(format!("wm_ckpt_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for n in ["ckpt_0000003", "ckpt_0000001", "ckpt_0000002", "best", "ckpt_0000004.tmp"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
            std::fs::write(d.join(n).join("header.json"), "{}").unwrap();
        }
        assert_eq!(prune(&d, 2), ["ckpt_0000001"]);
        assert!(d.join("ckpt_0000004.tmp").exists() && d.join("best").exists() && d.join("ckpt_0000002").exists());
        assert_eq!(latest(&d).unwrap(), d.join("ckpt_0000003"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
