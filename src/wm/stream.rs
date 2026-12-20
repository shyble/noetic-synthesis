//! The data path of the world model's trainer: B1's shards streamed line by line.
//!
//! - `Manifest`: a build's manifest, its shards and evaluation files by task and split, and their
//!   sha256 check (a seeded sample of the shards at startup, every shard on demand).
//! - `Table`: the program table over every build of the run. A class is its behaviour hash, so the
//!   same behaviour in two builds is one class, owned by the build that brought it first (another
//!   build's rows of it are dropped). The vocabulary: the first build's training programs, extended
//!   by each later build's. Each program's tokens, hole types, and its node positions in one dense
//!   table (interned paths, per class a sorted run of (path, position)). A class held out in any
//!   build stays held out; its training rows are dropped from then on. Task rows repeat their program
//!   text; it is skipped while parsing, so the repetition stays on disk only.
//! - `Stream`: an endless shuffled stream of one task's parsed rows: the shards in a seeded order per
//!   epoch, `mix` of them read at once (each line from a random open one), into a buffer of rows
//!   binned by a length key; a batch is drawn from one bin (and its neighbours when short), so its
//!   rows pad to about the same length. Its position (file order, the open files and their lines
//!   read, the generator) is saved with a checkpoint; a resumed stream refills its buffer from there,
//!   so the rows that were buffered at the save are skipped for that epoch.
//! - `sample`: a fixed reservoir sample of a split, for a build without evaluation files.
//!
//! A row whose class program is longer than the encoder's `max_t`, or whose masked program or
//! sub-tree is, is dropped and counted; so is a task-2 step whose path has no token (none expected).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value as J;

use super::tasks::{Node2, Pair, Prog, Row1, Row2, Row3, VS_MAX};
use super::tokens::{Tokens, Vocab, MASK};
use super::value::{holes, Val};

#[derive(Clone, Debug, serde::Deserialize)]
pub struct ShardInfo {
    pub file: String,
    pub rows: usize,
    pub sha256: String,
    pub split: String,
    pub task: String,
}

pub struct Manifest {
    pub root: PathBuf,
    pub dir: PathBuf,
    pub shards: Vec<ShardInfo>,
    /// The builder's evaluation files (absent in builds before B4).
    pub evals: Vec<ShardInfo>,
    pub code_commit: String,
    /// Training shards removed under the run's disk cap (named in the build's `RETIRED` file).
    pub retired: std::collections::HashSet<String>,
}

impl Manifest {
    pub fn open(build: &Path) -> Result<Manifest, String> {
        let p = build.join("manifest.json");
        let j: J = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))?;
        if j["format"] != "noetic-wm-data" {
            return Err(format!("{}: not a world-model data manifest", p.display()));
        }
        let shards = serde_json::from_value(j["shards"].clone()).map_err(|e| format!("shards: {e}"))?;
        let evals = if j["eval"]["files"].is_array() { serde_json::from_value(j["eval"]["files"].clone()).map_err(|e| format!("eval: {e}"))? } else { Vec::new() };
        let retired = std::fs::read_to_string(build.join("RETIRED")).unwrap_or_default().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        Ok(Manifest { root: build.to_path_buf(), dir: build.join("shards"), shards, evals, code_commit: j["code_commit"].as_str().unwrap_or("").to_string(), retired })
    }

    fn check(&self, dir: &Path, s: &ShardInfo) -> Result<(), String> {
        let got = super::build::sha_hex(&std::fs::read(dir.join(&s.file)).map_err(|e| format!("{}: {e}", s.file))?);
        if got != s.sha256 {
            return Err(format!("{}: sha256 {got}, the manifest has {}", s.file, s.sha256));
        }
        Ok(())
    }

    /// Every shard's and evaluation file's sha256 against the manifest.
    pub fn verify(&self) -> Result<(), String> {
        self.verify_sample(usize::MAX, 0).map(|_| ())
    }

    /// The class shards, the evaluation files and `n` shards drawn by `seed` (retired ones left out);
    /// the files checked.
    pub fn verify_sample(&self, n: usize, seed: u64) -> Result<usize, String> {
        let mut rest: Vec<&ShardInfo> = self.shards.iter().filter(|s| s.task != "classes" && !self.retired.contains(&s.file)).collect();
        rest.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
        let mut k = 0;
        for s in self.shards.iter().filter(|s| s.task == "classes").chain(rest.into_iter().take(n)) {
            self.check(&self.dir, s)?;
            k += 1;
        }
        for s in &self.evals {
            self.check(&self.root.join("eval"), s)?;
            k += 1;
        }
        Ok(k)
    }

    /// Every shard of `task` and `split` named in the manifest, retired ones included (a stream keeps
    /// its file list fixed and skips a file that is gone when it comes to open it).
    pub fn files(&self, task: &str, split: &str) -> Vec<PathBuf> {
        self.shards.iter().filter(|s| s.task == task && s.split == split).map(|s| self.dir.join(&s.file)).collect()
    }

    /// The evaluation file of `task` and `split`, if the build wrote one.
    pub fn eval_file(&self, task: &str, split: &str) -> Option<PathBuf> {
        self.evals.iter().find(|s| s.task == task && s.split == split).map(|s| self.root.join("eval").join(&s.file))
    }

    pub fn rows(&self, task: &str, split: &str) -> usize {
        self.shards.iter().filter(|s| s.task == task && s.split == split).map(|s| s.rows).sum()
    }
}

/// The hole variables' token positions in `t`.
pub fn prog_of(v: &Vocab, t: &Tokens) -> Prog {
    let holes = t.ids.iter().enumerate().filter_map(|(i, &id)| v.name(id).strip_prefix("var:h").and_then(|h| h.parse::<u8>().ok()).map(|h| (i as u16, h))).collect();
    Prog { ids: t.ids.clone(), depth: t.depth.clone(), holes }
}

#[derive(serde::Deserialize)]
struct RawClass {
    class: String,
    program: String,
    sig: Vec<String>,
    split: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    tokens: Vec<String>,
}

/// Where a shard's rows come from: its build in the run and its split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Tag {
    pub build: u16,
    pub heldout: bool,
}

/// What a build added to the table.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Added {
    pub classes: usize,
    /// Classes another build brought first.
    pub known: usize,
    /// Known training classes this build holds out (held out from now on).
    pub to_heldout: usize,
    pub vocab_added: usize,
    pub too_long: usize,
}

/// Whether class `id` falls in a validation share `p` (a mix of its hex id, so the split is apart
/// from the table's keys).
pub fn val_class(id: &str, p: f64) -> bool {
    let Ok(x) = u64::from_str_radix(id.get(..16).unwrap_or(id), 16) else { return false };
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    p > 0.0 && ((z >> 11) as f64 / (1u64 << 53) as f64) < p
}

fn class_key(id: &str) -> Option<u64> {
    u64::from_str_radix(id, 16).ok()
}

pub struct Table {
    pub vocab: Vocab,
    pub max_t: usize,
    pub progs: Vec<Prog>,
    pub sig: Vec<Vec<String>>,
    /// Whether the class fits `max_t`.
    pub fits: Vec<bool>,
    pub heldout: Vec<bool>,
    /// The build that brought each class.
    pub owner: Vec<u16>,
    /// Each class's source in the build that brought it (its representative's: random, mutation,
    /// given, library, trace, bank).
    pub source: Vec<String>,
    /// Each class's own library and abstraction tokens (the entries among its members).
    pub own_tokens: Vec<Vec<String>>,
    /// Per build, the classes its training split lists (brought by it or by an earlier build).
    pub build_train: Vec<Vec<u32>>,
    /// The validation share of the real training classes (`val_class`; 0: none): such a class's
    /// training rows are read by no training stream or training evaluation (`val`).
    pub val_share: f64,
    pub val: Vec<bool>,
    by_id: HashMap<u64, u32>,
    path_ix: HashMap<String, u32>,
    /// Per class, (path, head position) sorted by path: class c's run is `nodes[off[c]..off[c + 1]]`.
    nodes: Vec<(u32, u16)>,
    off: Vec<u32>,
}

impl Table {
    pub fn new(max_t: usize) -> Table {
        Table { vocab: Vocab::build::<&str>(&[]), max_t, progs: Vec::new(), sig: Vec::new(), fits: Vec::new(), heldout: Vec::new(), owner: Vec::new(), source: Vec::new(), own_tokens: Vec::new(), build_train: Vec::new(), val_share: 0.0, val: Vec::new(), by_id: HashMap::new(), path_ix: HashMap::new(), nodes: Vec::new(), off: vec![0] }
    }

    /// A table of one build.
    pub fn load(m: &Manifest, max_t: usize) -> Result<Table, String> {
        let mut t = Table::new(max_t);
        t.add(m, 0)?;
        Ok(t)
    }

    /// Add build `build`'s classes (both splits).
    pub fn add(&mut self, m: &Manifest, build: u16) -> Result<Added, String> {
        let mut raw: Vec<RawClass> = Vec::new();
        for split in ["train", "heldout"] {
            for f in m.files("classes", split) {
                for line in BufReader::new(File::open(&f).map_err(|e| format!("{}: {e}", f.display()))?).lines() {
                    raw.push(serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", f.display()))?);
                }
            }
        }
        let mut a = Added::default();
        let key = |r: &RawClass| class_key(&r.class).ok_or_else(|| format!("class id {:?} is not hex", r.class));
        let mut fresh = Vec::new();
        let mut listed: Vec<u32> = Vec::new();
        for r in raw {
            let k = key(&r)?;
            match self.by_id.get(&k) {
                Some(&c) => {
                    a.known += 1;
                    if r.split == "train" {
                        listed.push(c);
                    }
                    if r.split == "heldout" && !self.heldout[c as usize] {
                        self.heldout[c as usize] = true;
                        a.to_heldout += 1;
                    }
                }
                None => fresh.push((k, r)),
            }
        }
        let train: Vec<&str> = fresh.iter().filter(|(_, r)| r.split == "train").map(|(_, r)| r.program.as_str()).collect();
        a.vocab_added = self.vocab.extend(&train);
        for (k, r) in fresh {
            let tok = self.vocab.tokens(&r.program).map_err(|e| format!("class {}: {e}", r.class))?;
            self.by_id.insert(k, self.progs.len() as u32);
            let fits = tok.ids.len() <= self.max_t;
            a.too_long += usize::from(!fits);
            self.fits.push(fits);
            let mut run: Vec<(u32, u16)> = tok.pos.iter().map(|(p, &pos)| {
                let n = self.path_ix.len() as u32;
                (*self.path_ix.entry(p.clone()).or_insert(n), pos)
            }).collect();
            run.sort_unstable();
            self.nodes.extend(run);
            self.off.push(self.nodes.len() as u32);
            self.progs.push(prog_of(&self.vocab, &tok));
            self.sig.push(r.sig);
            self.heldout.push(r.split == "heldout");
            self.val.push(r.split == "train" && super::comp::is_real(&r.source) && val_class(&r.class, self.val_share));
            self.owner.push(build);
            self.source.push(r.source);
            self.own_tokens.push(r.tokens);
            if r.split == "train" {
                listed.push(self.progs.len() as u32 - 1);
            }
            a.classes += 1;
        }
        let b = build as usize;
        if self.build_train.len() <= b {
            self.build_train.resize(b + 1, Vec::new());
        }
        self.build_train[b] = listed;
        Ok(a)
    }

    pub fn len(&self) -> usize {
        self.progs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.progs.is_empty()
    }

    /// Every class's id (16 hex digits) by table index.
    pub fn class_ids(&self) -> Vec<String> {
        let mut v = vec![String::new(); self.progs.len()];
        for (k, &c) in &self.by_id { v[c as usize] = format!("{k:016x}"); }
        v
    }

    /// The table index of class `id`.
    pub fn class_index(&self, id: &str) -> Option<u32> {
        self.by_id.get(&class_key(id)?).copied()
    }

    /// The head position of node `path` of class `c`.
    pub fn pos(&self, c: u32, path: &str) -> Option<u16> {
        let p = *self.path_ix.get(path)?;
        let run = &self.nodes[self.off[c as usize] as usize..self.off[c as usize + 1] as usize];
        run.binary_search_by_key(&p, |x| x.0).ok().map(|i| run[i].1)
    }

    /// A row's class, when this build owns it, it fits, and its split is the shard's.
    fn class(&self, id: &str, tag: Tag) -> Option<u32> {
        let c = *self.by_id.get(&class_key(id)?)?;
        let i = c as usize;
        (self.owner[i] == tag.build && self.fits[i] && self.heldout[i] == tag.heldout && !(self.is_val(c) && !tag.heldout)).then_some(c)
    }

    /// Whether class `c` is in the validation share (`val_share`).
    pub fn is_val(&self, c: u32) -> bool {
        self.val.get(c as usize).copied().unwrap_or(false)
    }

    fn pairs(&self, c: u32, ps: &[(J, J)]) -> Vec<Pair> {
        ps.iter().map(|(i, o)| (holes(i, &self.sig[c as usize]), Val::from_json(o))).collect()
    }

    pub fn parse1(&self, line: &str, tag: Tag) -> Option<Row1> {
        #[derive(serde::Deserialize)]
        struct Raw {
            class: String,
            shown: Vec<(J, J)>,
            hidden: Vec<(J, J)>,
        }
        let r: Raw = serde_json::from_str(line).ok()?;
        let c = self.class(&r.class, tag)?;
        (!r.shown.is_empty() && !r.hidden.is_empty()).then(|| Row1 { class: c, shown: self.pairs(c, &r.shown), hidden: self.pairs(c, &r.hidden) })
    }

    /// Task 2; `unaligned` counts steps whose path has no token.
    pub fn parse2(&self, line: &str, tag: Tag, unaligned: &mut u64) -> Option<Row2> {
        #[derive(serde::Deserialize)]
        struct Raw {
            class: String,
            input: J,
            steps: Vec<serde_json::Map<String, J>>,
        }
        let r: Raw = serde_json::from_str(line).ok()?;
        let c = self.class(&r.class, tag)?;
        let mut nodes = Vec::with_capacity(r.steps.len());
        for s in &r.steps {
            let Some(p) = s.get("p").and_then(J::as_str) else { continue };
            let Some(pos) = self.pos(c, p) else {
                *unaligned += 1;
                continue;
            };
            let vals = match (s.get("v"), s.get("vs")) {
                (Some(v), _) => vec![Val::from_json(v)],
                (None, Some(J::Array(vs))) if !vs.is_empty() => vs.iter().take(VS_MAX).map(Val::from_json).collect(),
                _ => continue,
            };
            nodes.push(Node2 { pos, root: p.is_empty(), vals });
        }
        (!nodes.is_empty()).then(|| Row2 { class: c, input: holes(&r.input, &self.sig[c as usize]), nodes })
    }

    pub fn parse3(&self, line: &str, tag: Tag) -> Option<Row3> {
        #[derive(serde::Deserialize)]
        struct Raw {
            class: String,
            masked: String,
            path: String,
            target: String,
            behaviour: Vec<(J, J)>,
        }
        let r: Raw = serde_json::from_str(line).ok()?;
        let c = self.class(&r.class, tag)?;
        let m = self.vocab.tokens(&r.masked).ok()?;
        let tg = self.vocab.tokens(&r.target).ok()?;
        if m.ids.len() > self.max_t || tg.ids.len() > self.max_t || r.behaviour.is_empty() {
            return None;
        }
        let mask_pos = *m.pos.get(&r.path)?;
        debug_assert_eq!(self.vocab.name(m.ids[mask_pos as usize]), MASK);
        Some(Row3 { class: c, masked: prog_of(&self.vocab, &m), mask_pos, target: prog_of(&self.vocab, &tg), behaviour: self.pairs(c, &r.behaviour) })
    }
}

/// Counters of a stream or a sample.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Counts {
    pub lines: u64,
    pub dropped: u64,
    pub unaligned: u64,
    pub epochs: u64,
    /// Files skipped because they were gone (retired under the disk cap) when their turn came.
    #[serde(default)]
    pub gone: u64,
}

/// A generator's state: its seed, stream and word position (as text: JSON has no u128).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RngState {
    seed: String,
    stream: u64,
    word_pos: String,
}

impl RngState {
    pub fn of(r: &ChaCha8Rng) -> RngState {
        RngState { seed: r.get_seed().iter().map(|b| format!("{b:02x}")).collect(), stream: r.get_stream(), word_pos: r.get_word_pos().to_string() }
    }
    pub fn rng(&self) -> Result<ChaCha8Rng, String> {
        let b: Vec<u8> = (0..32).map(|i| u8::from_str_radix(self.seed.get(2 * i..2 * i + 2).unwrap_or("zz"), 16)).collect::<Result<_, _>>().map_err(|e| format!("rng seed: {e}"))?;
        let mut r = ChaCha8Rng::from_seed(b.try_into().unwrap());
        r.set_stream(self.stream);
        r.set_word_pos(self.word_pos.parse().map_err(|e| format!("rng position: {e}"))?);
        Ok(r)
    }
}

/// A stream's saved position.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StreamPos {
    pub files: Vec<String>,
    pub order: Vec<usize>,
    pub next_file: usize,
    /// The open files: (file index, lines read).
    pub open: Vec<(usize, u64)>,
    pub per_epoch: Option<u64>,
    pub counts: Counts,
    pub rng: RngState,
}

type Parse<'a, R> = Box<dyn FnMut(&str, Tag, &mut u64) -> Option<R> + 'a>;

struct Reader {
    file: usize,
    lines: u64,
    it: std::io::Lines<BufReader<File>>,
}

/// An endless shuffled stream of parsed rows from tagged files.
pub struct Stream<'a, R> {
    files: Vec<(PathBuf, Tag)>,
    order: Vec<usize>,
    next_file: usize,
    open: Vec<Reader>,
    /// Files read at once.
    mix: usize,
    /// Buffered rows by length bin.
    bins: Vec<Vec<R>>,
    held: usize,
    cap: usize,
    key: fn(&R) -> usize,
    rng: ChaCha8Rng,
    parse: Parse<'a, R>,
    /// Rows parsed in the first epoch, once it has ended.
    per_epoch: Option<u64>,
    pub counts: Counts,
}

fn open_lines(f: &Path) -> std::io::Lines<BufReader<File>> {
    BufReader::with_capacity(1 << 20, File::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()))).lines()
}

impl<'a, R> Stream<'a, R> {
    /// `key` bins a row by length (a constant key turns the binning off).
    pub fn new(files: Vec<(PathBuf, Tag)>, cap: usize, mix: usize, seed: u64, key: fn(&R) -> usize, parse: Parse<'a, R>) -> Stream<'a, R> {
        assert!(!files.is_empty() && cap > 0 && mix > 0);
        let mut s = Stream { order: Vec::new(), next_file: 0, open: Vec::new(), mix, bins: Vec::new(), held: 0, cap, key, rng: ChaCha8Rng::seed_from_u64(seed), parse, per_epoch: None, counts: Counts::default(), files };
        s.new_epoch();
        s
    }

    fn new_epoch(&mut self) {
        self.order = (0..self.files.len()).collect();
        self.order.shuffle(&mut self.rng);
        self.next_file = 0;
    }

    /// Add files (a new build's): they join this epoch, at random places among its unread files.
    pub fn add_files(&mut self, files: Vec<(PathBuf, Tag)>) {
        let n = self.files.len();
        self.files.extend(files);
        self.order.extend(n..self.files.len());
        let rest = &mut self.order[self.next_file..];
        rest.shuffle(&mut self.rng);
        // a stream that could hold a whole epoch must read again
        self.per_epoch = None;
    }

    /// The next raw line and its tag, from a random open file, opening files in the epoch's order.
    fn line(&mut self) -> (String, Tag) {
        let mut empty_passes = 0;
        loop {
            while self.open.len() < self.mix && self.next_file < self.order.len() {
                let f = self.order[self.next_file];
                self.next_file += 1;
                if !self.files[f].0.exists() {
                    self.counts.gone += 1;
                    continue;
                }
                self.open.push(Reader { file: f, lines: 0, it: open_lines(&self.files[f].0) });
            }
            if self.open.is_empty() {
                self.counts.epochs += 1;
                empty_passes += 1;
                assert!(empty_passes < 3, "the shards hold no lines");
                if self.per_epoch.is_none() {
                    let n = self.counts.lines - self.counts.dropped;
                    assert!(n > 0, "every row is dropped");
                    self.per_epoch = Some(n);
                }
                self.new_epoch();
                continue;
            }
            let i = self.rng.gen_range(0..self.open.len());
            match self.open[i].it.next() {
                Some(l) => {
                    self.open[i].lines += 1;
                    return (l.expect("a shard line"), self.files[self.open[i].file].1);
                }
                None => {
                    self.open.swap_remove(i);
                }
            }
        }
    }

    fn fill(&mut self) {
        while self.held < self.cap {
            // A stream smaller than the buffer: hold one epoch's rows.
            if self.per_epoch.is_some_and(|n| self.held as u64 >= n) {
                break;
            }
            let (l, tag) = self.line();
            self.counts.lines += 1;
            match (self.parse)(&l, tag, &mut self.counts.unaligned) {
                Some(r) => {
                    let b = (self.key)(&r);
                    if self.bins.len() <= b {
                        self.bins.resize_with(b + 1, Vec::new);
                    }
                    self.bins[b].push(r);
                    self.held += 1;
                }
                None => self.counts.dropped += 1,
            }
        }
    }

    fn draw(&mut self, b: usize) -> R {
        let i = self.rng.gen_range(0..self.bins[b].len());
        self.held -= 1;
        self.bins[b].swap_remove(i)
    }

    /// The next row: a uniform draw from the buffer, refilled from the shards.
    pub fn next(&mut self) -> R {
        self.batch(1).pop().unwrap()
    }

    /// `n` rows: the bin of a uniform draw from the buffer, then the nearest bins when it runs short.
    pub fn batch(&mut self, n: usize) -> Vec<R> {
        if self.held < self.cap {
            self.fill();
        }
        assert!(self.held > 0, "no rows");
        let mut j = self.rng.gen_range(0..self.held);
        let mut b0 = 0;
        while j >= self.bins[b0].len() {
            j -= self.bins[b0].len();
            b0 += 1;
        }
        let mut out = Vec::with_capacity(n);
        for d in 0..self.bins.len() {
            for b in [b0.checked_sub(d), (d > 0).then_some(b0 + d)].into_iter().flatten() {
                while out.len() < n && b < self.bins.len() && !self.bins[b].is_empty() {
                    out.push(self.draw(b));
                }
            }
            if out.len() == n {
                break;
            }
        }
        // a buffer smaller than the batch: take rows again after a refill
        while out.len() < n {
            self.fill();
            let mut more = self.batch(n - out.len());
            out.append(&mut more);
        }
        out
    }

    pub fn take(&mut self, n: usize) -> Vec<R> {
        (0..n).map(|_| self.next()).collect()
    }

    pub fn pos(&self) -> StreamPos {
        StreamPos {
            files: self.files.iter().map(|(p, _)| p.display().to_string()).collect(),
            order: self.order.clone(),
            next_file: self.next_file,
            open: self.open.iter().map(|r| (r.file, r.lines)).collect(),
            per_epoch: self.per_epoch,
            counts: self.counts,
            rng: RngState::of(&self.rng),
        }
    }

    /// Continue from a saved position (the same files, in the same order; compared by `rel_key`, so
    /// a position saved on another machine or under another root holds).
    pub fn restore(&mut self, p: &StreamPos) -> Result<(), String> {
        let names: Vec<String> = self.files.iter().map(|(p, _)| rel_key(&p.display().to_string())).collect();
        let saved: Vec<String> = p.files.iter().map(|f| rel_key(f)).collect();
        if names != saved {
            return Err("the saved stream is over other files".into());
        }
        self.order = p.order.clone();
        self.next_file = p.next_file;
        self.open = p.open.iter().filter(|&&(f, _)| self.files[f].0.exists()).map(|&(f, n)| {
            let mut it = open_lines(&self.files[f].0);
            for _ in 0..n {
                it.next();
            }
            Reader { file: f, lines: n, it }
        }).collect();
        self.per_epoch = p.per_epoch;
        self.counts = p.counts;
        self.rng = p.rng.rng()?;
        self.bins.clear();
        self.held = 0;
        Ok(())
    }
}

/// A path's machine-independent key: separators as `/`; from the last `parts/` component on when
/// it has one (a dataset store's part: `parts/p007/shards/x`), else its last two components (a
/// group shard: `p007/groups.train.0000.jsonl`).
pub fn rel_key(p: &str) -> String {
    let n = p.replace('\\', "/");
    let c: Vec<&str> = n.split('/').filter(|x| !x.is_empty()).collect();
    match c.iter().rposition(|x| *x == "parts") {
        Some(i) if i + 1 < c.len() => c[i..].join("/"),
        _ => c[c.len().saturating_sub(2)..].join("/"),
    }
}

/// Whether two build paths name the same store part (`parts/pNNN`, any root and separator).
pub fn same_part(a: &str, b: &str) -> bool {
    let (x, y) = (rel_key(a), rel_key(b));
    x.starts_with("parts/") && x == y
}

/// A seeded reservoir sample of `n` parsed rows over all of `files`.
pub fn sample<R>(files: &[PathBuf], n: usize, seed: u64, mut parse: impl FnMut(&str, &mut u64) -> Option<R>) -> (Vec<R>, Counts) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out: Vec<R> = Vec::with_capacity(n);
    let mut c = Counts::default();
    let mut seen = 0usize;
    for f in files {
        for l in BufReader::new(File::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()))).lines() {
            c.lines += 1;
            let Some(r) = parse(&l.expect("a shard line"), &mut c.unaligned) else {
                c.dropped += 1;
                continue;
            };
            seen += 1;
            if out.len() < n {
                out.push(r);
            } else {
                let j = rng.gen_range(0..seen);
                if j < n {
                    out[j] = r;
                }
            }
        }
    }
    (out, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wm_stream_{name}_{}", std::process::id()));
        std::fs::create_dir_all(d.join("shards")).unwrap();
        d
    }

    /// Shard files with a manifest at `d`.
    fn write_build(d: &Path, files: &[(&str, String)]) -> Manifest {
        let mut shards = Vec::new();
        for (f, body) in files {
            std::fs::write(d.join("shards").join(f), body).unwrap();
            let p: Vec<&str> = f.split('.').collect();
            shards.push(serde_json::json!({"file": f, "rows": body.lines().count(), "sha256": crate::wm::build::sha_hex(body.as_bytes()), "split": p[1], "task": p[0]}));
        }
        std::fs::write(d.join("manifest.json"), serde_json::json!({"format": "noetic-wm-data", "shards": shards, "code_commit": "x"}).to_string()).unwrap();
        Manifest::open(d).unwrap()
    }

    const TR: Tag = Tag { build: 0, heldout: false };

    /// Paths compare by their store-relative form, whatever the root and separator, and a stream
    /// position saved under one root (with the other separator) continues under another.
    #[test]
    fn positions_move_between_roots() {
        assert_eq!(rel_key("C:\\Users\\u\\data\\parts\\p007\\shards\\x.jsonl"), "parts/p007/shards/x.jsonl");
        assert_eq!(rel_key("/a/b/groups_v004/p003/groups.train.0001.jsonl"), "p003/groups.train.0001.jsonl");
        assert!(same_part("C:/Users/u/noetic-wm-data/parts/p005", "/home/x/wm_data/parts/p005/"));
        assert!(!same_part("/s/parts/p005", "/s/parts/p006") && !same_part("/a/build_000", "/b/build_000"));
        let base = std::env::temp_dir().join(format!("wm_stream_roots_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let files = |root: &str| -> Vec<(PathBuf, Tag)> {
            let d = base.join(root).join("parts/p000/shards");
            std::fs::create_dir_all(&d).unwrap();
            (0..3).map(|k| {
                let f = d.join(format!("t.{k}.jsonl"));
                std::fs::write(&f, (0..20).map(|i| format!("{}\n", 100 * k + i)).collect::<String>()).unwrap();
                (f, TR)
            }).collect()
        };
        let parse = || -> Parse<u32> { Box::new(|l: &str, _: Tag, _: &mut u64| l.parse().ok()) };
        let mut a = Stream::new(files("one"), 5, 2, 9, |_: &u32| 0, parse());
        a.take(13);
        let mut pos = a.pos();
        for f in pos.files.iter_mut() {
            *f = f.replace('/', "\\");
        }
        let mut b = Stream::new(files("two"), 5, 2, 1, |_: &u32| 0, parse());
        b.restore(&pos).unwrap();
        // the position holds the buffered rows' file offsets, not the buffer: compare a fresh restore
        let mut c = Stream::new(files("one"), 5, 2, 1, |_: &u32| 0, parse());
        c.restore(&a.pos()).unwrap();
        assert_eq!(b.take(30), c.take(30));
        let mut d = Stream::new(files("one")[..2].to_vec(), 5, 2, 1, |_: &u32| 0, parse());
        assert!(d.restore(&a.pos()).is_err());
        std::fs::remove_dir_all(&base).unwrap();
    }
    const HO: Tag = Tag { build: 0, heldout: true };

    /// A two-class build: the table, every task's parse, alignment, and the stream's cycling.
    #[test]
    fn table_rows_and_stream() {
        let d = tmp("t");
        let t2a = "{\"class\":\"a\",\"program\":\"(add h0 (mul h1 2))\",\"input\":[1,2],\"steps\":[{\"p\":\"\",\"v\":5},{\"p\":\"1\",\"v\":1},{\"p\":\"2\",\"v\":4},{\"p\":\"2.1\",\"v\":2},{\"p\":\"2.2\",\"v\":2}]}\n";
        let t2b = "{\"class\":\"b\",\"input\":[[1,5]],\"steps\":[{\"p\":\"\",\"v\":8},{\"p\":\"1\",\"v\":[2,6]},{\"p\":\"1.1.1\",\"vs\":[2,6]},{\"p\":\"1.1.1.1\",\"vs\":[1,5]},{\"p\":\"1.1.1.2\",\"vs\":[1,1]},{\"p\":\"1.2\",\"v\":null}]}\n";
        let m = write_build(&d, &[
            ("classes.train.0000.jsonl", "{\"class\":\"a\",\"program\":\"(add h0 (mul h1 2))\",\"sig\":[\"int\",\"int\"],\"split\":\"train\",\"x\":1}\n".into()),
            ("classes.heldout.0000.jsonl", "{\"class\":\"b\",\"program\":\"(sum_l (map_l (lam (add v 1)) h0))\",\"sig\":[\"lint\"],\"split\":\"heldout\"}\n".into()),
            ("task1.train.0000.jsonl", "{\"class\":\"a\",\"program\":\"(add h0 (mul h1 2))\",\"shown\":[[[1,2],5]],\"hidden\":[[[0,1],2],[[2,2],6]]}\n".into()),
            ("task2.train.0000.jsonl", format!("{t2a}{t2a}")),
            ("task2.heldout.0000.jsonl", t2b.into()),
            ("task3.train.0000.jsonl", "{\"class\":\"a\",\"masked\":\"(add h0 _mask)\",\"path\":\"2\",\"target\":\"(mul h1 2)\",\"target_ty\":\"int\",\"behaviour\":[[[1,2],5]]}\n".into()),
        ]);
        m.verify().unwrap();
        let t = Table::load(&m, 32).unwrap();
        assert_eq!(t.len(), 2);
        assert!(t.heldout[1] && !t.heldout[0]);
        let r1 = t.parse1(&std::fs::read_to_string(m.files("task1", "train")[0].clone()).unwrap(), TR).unwrap();
        assert_eq!(r1.shown[0], (vec![Val::Int(1), Val::Int(2)], Val::Int(5)));
        let mut un = 0;
        let r2 = t.parse2(t2b, HO, &mut un).unwrap();
        assert_eq!(un, 0);
        assert_eq!(r2.input, vec![Val::List(vec![Val::Int(1), Val::Int(5)])]);
        let n: Vec<(u16, bool, usize)> = r2.nodes.iter().map(|x| (x.pos, x.root, x.vals.len())).collect();
        assert_eq!(n, [(0, true, 1), (1, false, 1), (3, false, 2), (4, false, 2), (5, false, 2), (6, false, 1)]);
        assert_eq!(r2.nodes[5].vals, vec![Val::Fail]);
        // a held-out class's row read as a training row is dropped
        assert!(t.parse2(t2b, TR, &mut un).is_none());
        // the hole h0 of class b reads its value at its token
        assert_eq!(t.progs[1].holes, vec![(6, 0)]);
        let r3 = t.parse3(&std::fs::read_to_string(m.files("task3", "train")[0].clone()).unwrap(), TR).unwrap();
        assert_eq!(t.vocab.name(r3.masked.ids[r3.mask_pos as usize]), MASK);
        assert_eq!(r3.target.ids.len(), 3);
        // the whole program masked: a lone mask token at the root, the program as the target
        let r3r = t.parse3("{\"class\":\"a\",\"masked\":\"_mask\",\"path\":\"\",\"target\":\"(add h0 (mul h1 2))\",\"target_ty\":\"int\",\"behaviour\":[[[1,2],5]]}", TR).unwrap();
        assert_eq!((r3r.mask_pos, r3r.masked.ids.len(), r3r.target.ids.len()), (0, 1, 5));
        assert_eq!(r3r.target.ids, t.progs[0].ids);
        // a class longer than max_t drops its rows
        let short = Table::load(&m, 4).unwrap();
        assert!(short.parse2(t2a, TR, &mut un).is_none());
        // the stream cycles: five draws from a two-row shard, counted epochs
        let tr = &t;
        let files = |task: &str| m.files(task, "train").into_iter().map(|f| (f, TR)).collect::<Vec<_>>();
        let mut s = Stream::new(files("task2"), 4, 2, 1, |_: &Row2| 0, Box::new(move |l: &str, g: Tag, u: &mut u64| tr.parse2(l, g, u)));
        let rows = s.take(5);
        assert!(rows.iter().all(|r| r.class == 0 && r.nodes.len() == 5));
        assert!(s.counts.epochs >= 2);
        let (smp, c) = sample(&m.files("task2", "train"), 1, 3, |l, u| t.parse2(l, TR, u));
        assert_eq!((smp.len(), c.lines, c.dropped), (1, 2, 0));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Two builds: one class per behaviour (the first build's), a later hold-out sticks, the
    /// vocabulary grows; the readers mix shards, batches come from one length bin, and a restored
    /// stream reads on from where it was saved.
    #[test]
    fn builds_mixing_bins_and_resume() {
        let (d0, d1) = (tmp("b0"), tmp("b1"));
        let cls = |id: &str, p: &str, split: &str| format!("{{\"class\":\"{id}\",\"program\":\"{p}\",\"sig\":[\"int\",\"int\"],\"split\":\"{split}\"}}\n");
        let t2 = |id: &str, k: usize| (0..k).map(|i| format!("{{\"class\":\"{id}\",\"input\":[{i},1],\"steps\":[{{\"p\":\"\",\"v\":{i}}}]}}\n")).collect::<String>();
        let m0 = write_build(&d0, &[
            ("classes.train.0000.jsonl", cls("0a", "(add h0 h1)", "train") + &cls("0b", "(add (mul h0 (sub h1 (add h0 (mul h1 h0)))) h1)", "train")),
            ("task2.train.0000.jsonl", t2("0a", 50)), ("task2.train.0001.jsonl", t2("0b", 50)), ("task2.train.0002.jsonl", t2("0a", 50)),
        ]);
        let m1 = write_build(&d1, &[
            ("classes.train.0000.jsonl", cls("0a", "(add h1 h0)", "train") + &cls("1c", "(t_q01 h0 h1)", "train")),
            ("classes.heldout.0000.jsonl", cls("0b", "(sub h0 h1)", "heldout")),
            ("task2.train.0000.jsonl", t2("0a", 5) + &t2("1c", 5)),
        ]);
        let mut t = Table::load(&m0, 64).unwrap();
        let a = t.add(&m1, 1).unwrap();
        assert_eq!((a.classes, a.known, a.to_heldout, a.vocab_added), (1, 2, 1, 1));
        assert_eq!(t.owner, vec![0, 0, 1]);
        let mut un = 0;
        let row = |id: &str| format!("{{\"class\":\"{id}\",\"input\":[1,1],\"steps\":[{{\"p\":\"\",\"v\":1}}]}}");
        // build 1's row of class 0a is the other build's class; 0b is now held out
        assert!(t.parse2(&row("0a"), Tag { build: 1, heldout: false }, &mut un).is_none());
        assert!(t.parse2(&row("0a"), TR, &mut un).is_some());
        assert!(t.parse2(&row("0b"), TR, &mut un).is_none());
        assert!(t.parse2(&row("1c"), Tag { build: 1, heldout: false }, &mut un).is_some());
        assert_eq!((t.pos(1, "1.2.1"), t.pos(1, "1.2.2"), t.pos(1, "3")), (Some(4), Some(5), None));
        // mixing: the first rows come from more than one of the open shards
        let tr = &t;
        let files: Vec<(PathBuf, Tag)> = m0.files("task2", "train").into_iter().map(|f| (f, TR)).collect();
        let parse = || Box::new(move |l: &str, g: Tag, u: &mut u64| tr.parse2(l, g, u));
        let key = |r: &Row2| r.class as usize;
        let mut s = Stream::new(files.clone(), 40, 3, 5, key, parse());
        let b = s.batch(8);
        assert!(b.iter().all(|r| r.class == b[0].class), "a batch from one bin");
        let mut first = Vec::new();
        let mut s2 = Stream::new(files.clone(), 1, 3, 5, |_: &Row2| 0, parse());
        for _ in 0..20 {
            first.push(s2.line().0);
        }
        let srcs: std::collections::BTreeSet<&str> = first.iter().map(|l| if l.contains("0b") { "b" } else { "a" }).collect();
        assert_eq!(srcs.len(), 2);
        // resume: the restored stream reads the same lines next
        let p = s2.pos();
        let mut s3 = Stream::new(files, 1, 3, 99, |_: &Row2| 0, parse());
        s3.restore(&p).unwrap();
        for _ in 0..60 {
            assert_eq!(s2.line(), s3.line());
        }
        // a shard retired under the disk cap: left out of the check, skipped by the streams, and a
        // stream saved with it open restores without it
        let p = s3.pos();
        std::fs::remove_file(d0.join("shards/task2.train.0001.jsonl")).unwrap();
        std::fs::write(d0.join("RETIRED"), "task2.train.0001.jsonl\n").unwrap();
        let r0 = Manifest::open(&d0).unwrap();
        assert!(r0.retired.contains("task2.train.0001.jsonl"));
        assert_eq!(r0.verify_sample(usize::MAX, 0).unwrap(), 3);
        let mut s4 = Stream::new(r0.files("task2", "train").into_iter().map(|f| (f, TR)).collect(), 1, 3, 5, |_: &Row2| 0, parse());
        s4.restore(&p).unwrap();
        assert!(s4.take(300).iter().all(|r| r.class == 0), "a retired shard's row");
        assert!(s4.counts.gone >= 1);
        std::fs::remove_dir_all(&d0).unwrap();
        std::fs::remove_dir_all(&d1).unwrap();
    }
}
