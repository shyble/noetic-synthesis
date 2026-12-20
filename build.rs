// Records how Cargo resolved `noetic-tensor` (when the `neural` feature is enabled):
// NOETIC_ENGINE_SOURCE, NOETIC_ENGINE_REV, NOETIC_ENGINE_DIRTY, NOETIC_ENGINE_DIR.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.lock");
    engine_source();
}

fn git_in(dir: &std::path::Path, args: &[&str]) -> Option<String> {
    std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn engine_source() {
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let lock = std::fs::read_to_string(root.join("Cargo.lock")).unwrap_or_default();
    let mut source = None;
    let mut found = false;
    for block in lock.split("[[package]]") {
        if block.lines().any(|l| l.trim() == "name = \"noetic-tensor\"") {
            found = true;
            source = block
                .lines()
                .find_map(|l| l.trim().strip_prefix("source = \"").map(|s| s.trim_end_matches('"').to_string()));
        }
    }
    let (kind, rev, dir) = match (found, source) {
        (false, _) => ("unknown", "unknown".to_string(), None),
        (true, Some(s)) if s.starts_with("git+") => {
            let rev = s.rsplit('#').next().unwrap_or("unknown").to_string();
            ("git", rev.clone(), git_checkout(&rev))
        }
        (true, Some(_)) => ("unknown", "unknown".to_string(), None),
        (true, None) => {
            let dir = patch_path(&root);
            let rev = dir.as_ref().and_then(|d| git_in(d, &["rev-parse", "HEAD"])).unwrap_or_else(|| "unknown".into());
            ("path", rev, dir)
        }
    };
    let dirty = match &dir {
        Some(d) => match git_in(
            d,
            &["status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)target", ":(exclude).cargo-ok"],
        ) {
            Some(s) => if s.is_empty() { "false" } else { "true" },
            None => "unknown",
        },
        None => "unknown",
    };
    println!("cargo:rustc-env=NOETIC_ENGINE_SOURCE={kind}");
    println!("cargo:rustc-env=NOETIC_ENGINE_REV={rev}");
    println!("cargo:rustc-env=NOETIC_ENGINE_DIRTY={dirty}");
    println!("cargo:rustc-env=NOETIC_ENGINE_DIR={}", dir.as_ref().map_or(String::new(), |d| d.display().to_string()));
}

fn git_checkout(rev: &str) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|h| std::path::PathBuf::from(h).join(".cargo"))
        })?;
    let short = rev.get(..7)?;
    let root = home.join("git/checkouts");
    let mut hits: Vec<std::path::PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with("noetic-tensor-")))
        .map(|e| e.path().join(short))
        .filter(|p| p.exists())
        .collect();
    hits.sort();
    hits.into_iter().next()
}

fn patch_path(root: &std::path::Path) -> Option<std::path::PathBuf> {
    let text = std::fs::read_to_string(root.join(".cargo/config.toml"))
        .or_else(|_| std::fs::read_to_string(root.join(".cargo/config")))
        .ok()?;
    let mut in_patch = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_patch = t.starts_with("[patch.") && t.contains("noetic-tensor");
        } else if in_patch && t.starts_with("noetic-tensor") {
            let after = t.split("path").nth(1)?.split('=').nth(1)?.trim();
            let q = after.strip_prefix('"')?.split('"').next()?;
            return Some(std::path::PathBuf::from(q));
        }
    }
    None
}
