//! Given programs: the world generator's training families written as
//! discovery-language programs, their parameters as constants, so the world model sees the rules the
//! generated worlds are made of. They never enter a Noetic library.
//!
//! - `program`: a family's source rule (or a two-step composition, left to right) as prefix text over
//!   `h0`; every family of the generator is expressible, the plural and past-tense exception tables as
//!   chains of `ite_s`.
//! - `settings`: parameter settings drawn from the generator's source ranges only (its `draw` with the
//!   near miss off), the whole grid when it is small, else a seeded sample; compositions only for the
//!   pairs a training manifest composes.
//! - `oracle`: the generator's rule on one value (source or near miss), written here as a reference:
//!   the tests check every program against it, and the build checks no given class has the behaviour
//!   of a held-out world.
//! - `read_manifest`: (families, kind, parameters) of each world of a generator manifest.

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::disc::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Fam {
    Affine, Tri, Toll, DTax, Qr, Parity, Mod, Clamp, DRev, DCount, AbsDiff,
    Echo, Pig, Rev, Rot, Devowel, Affix, Double, Cap, Plural, Past,
}

pub const FAMS: [Fam; 21] = [Fam::Affine, Fam::Tri, Fam::Toll, Fam::DTax, Fam::Qr, Fam::Parity, Fam::Mod, Fam::Clamp, Fam::DRev, Fam::DCount, Fam::AbsDiff,
                             Fam::Echo, Fam::Pig, Fam::Rev, Fam::Rot, Fam::Devowel, Fam::Affix, Fam::Double, Fam::Cap, Fam::Plural, Fam::Past];

/// A parameter: a whole number or letters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum P { I(i64), S(String) }

impl P {
    fn i(&self) -> i64 { match self { P::I(v) => *v, P::S(_) => 0 } }
    fn s(&self) -> &str { match self { P::S(s) => s, P::I(_) => "" } }
    pub fn text(&self) -> String { match self { P::I(v) => v.to_string(), P::S(s) => s.clone() } }
    fn parse(t: &str) -> P { t.parse::<i64>().map(P::I).unwrap_or_else(|_| P::S(t.to_string())) }
}

impl Fam {
    pub fn name(self) -> &'static str {
        match self {
            Fam::Affine => "affine", Fam::Tri => "tri", Fam::Toll => "toll", Fam::DTax => "dtax", Fam::Qr => "qr", Fam::Parity => "parity",
            Fam::Mod => "mod", Fam::Clamp => "clamp", Fam::DRev => "drev", Fam::DCount => "dcount", Fam::AbsDiff => "absdiff",
            Fam::Echo => "echo", Fam::Pig => "pig", Fam::Rev => "rev", Fam::Rot => "rot", Fam::Devowel => "devowel", Fam::Affix => "affix",
            Fam::Double => "double", Fam::Cap => "cap", Fam::Plural => "plural", Fam::Past => "past",
        }
    }
    pub fn of(n: &str) -> Option<Fam> { FAMS.iter().copied().find(|f| f.name() == n) }
    pub fn word(self) -> bool { self as u8 >= Fam::Echo as u8 }

    /// The allowed inputs as a first step: (lo, hi) for a number, (min, max letters) for a word.
    pub fn domain(self, p: &[P]) -> (i64, i64) {
        match self {
            Fam::Affine | Fam::AbsDiff => (-50, 50),
            Fam::Tri => (1, 90),
            Fam::Toll => (0, 100),
            Fam::DTax | Fam::Qr => (0, 99),
            Fam::Parity => (-30, 30),
            Fam::Mod => (0, 150),
            Fam::Clamp => (-60, 60),
            Fam::DRev | Fam::DCount => (0, p[0].i()),
            Fam::Rot => (2, 12),
            _ => (1, 12),
        }
    }

    /// Every source setting of the generator's ranges (its `draw` with the near miss off).
    pub fn grid(self) -> Vec<Vec<P>> {
        let i = P::I;
        let r = |lo: i64, hi: i64| (lo..=hi).collect::<Vec<i64>>();
        let s = |v: &[&str]| v.iter().map(|x| P::S(x.to_string())).collect::<Vec<P>>();
        let mut out = Vec::new();
        match self {
            Fam::Affine => for a in [2, 3, 4, 5, 6, 7, -2, -3] { for b in r(-9, 9) { out.push(vec![i(a), i(b)]); } },
            Fam::Tri => for b in r(1, 9) { out.push(vec![i(3), i(b)]); },
            Fam::Toll => for a in r(10, 60) { for b in r(5, 40) { out.push(vec![i(2), i(a), i(b)]); } },
            Fam::DTax => for a in r(2, 9) { out.push(vec![i(a)]); },
            Fam::Qr => for a in r(3, 12) { out.push(vec![i(a)]); },
            Fam::Parity => for a in r(1, 4) { for b in r(-5, 5) { for c in r(1, 4) { for d in r(-5, 5) { if a != c || b != d { out.push(vec![i(a), i(b), i(c), i(d)]); } } } } },
            Fam::Mod => for a in r(3, 13) { out.push(vec![i(a)]); },
            Fam::Clamp => for lo in r(-20, 10) { for w in r(10, 50) { out.push(vec![i(lo), i(lo + w)]); } },
            Fam::DRev => for a in [999, 9999] { out.push(vec![i(a)]); },
            Fam::DCount => for a in [999, 9999, 99999] { out.push(vec![i(a)]); },
            Fam::AbsDiff => for a in r(-10, 40) { out.push(vec![i(a)]); },
            Fam::Echo => for a in s(&["n", "m", "r", "l", "s", "t"]) { for b in s(&["o", "a", "e", "i", "u"]) { out.push(vec![a.clone(), b]); } },
            Fam::Pig => for a in s(&["way", "yay", "hay", "ay", "nay"]) { out.push(vec![a]); },
            Fam::Rot => for a in r(1, 4) { out.push(vec![i(a)]); },
            Fam::Devowel => for a in r(0, 1) { out.push(vec![i(a)]); },
            Fam::Affix => for a in r(0, 1) { for t in s(&["re", "un", "ly", "ed", "ka", "zo", "s", "x", "pre", "ish", "ful", "mo"]) { out.push(vec![i(a), t]); } },
            Fam::Double | Fam::Cap => for a in r(1, 3) { out.push(vec![i(a)]); },
            Fam::Rev | Fam::Plural | Fam::Past => out.push(vec![]),
        }
        out
    }

    /// The source rule over the expression `x` (prefix text); with `up`, `x` can hold capitals (an
    /// earlier capitalising step), which the rule's vowel test does not count as vowels.
    pub fn rule(self, p: &[P], x: &str, up: bool) -> String {
        let v = |c: String| if up { format!("(and (vowel {c}) (not (eq_s {c} (upper {c}))))") } else { format!("(vowel {c})") };
        let q = |k: usize| p[k].i();
        let lit = |s: &str| format!("{s:?}");
        match self {
            Fam::Affine => format!("(add (mul {} {x}) {})", q(0), q(1)),
            Fam::Tri => format!("(ite_i (eq_i (mod {x} {}) 0) (div {x} {}) (add {x} {}))", q(0), q(0), q(1)),
            Fam::Toll => format!("(ite_i (le {x} {}) (mul {} {x}) (add {x} {}))", q(1), q(0), q(2)),
            Fam::DTax => format!("(sub {x} (mul {} (dsum {x})))", q(0)),
            Fam::Qr => format!("(mul (mod {x} {}) (div {x} {}))", q(0), q(0)),
            Fam::Parity => format!("(ite_i (even {x}) (add (mul {} {x}) {}) (add (mul {} {x}) {}))", q(0), q(1), q(2), q(3)),
            Fam::Mod => format!("(mod {x} {})", q(0)),
            Fam::Clamp => format!("(min2 (max2 {x} {}) {})", q(0), q(1)),
            Fam::DRev => format!("(revd {x})"),
            Fam::DCount => format!("(len_s (tostr (abs {x})))"),
            Fam::AbsDiff => format!("(abs (sub {x} {}))", q(0)),
            Fam::Echo => format!("(ite_s {} (cat {x} {}) (cat {x} (cat (lastc {x}) {})))", v(format!("(lastc {x})")), lit(p[0].s()), lit(p[1].s())),
            Fam::Pig => format!("(ite_s {} (cat {x} {}) (cat (tailc {x}) (cat (headc {x}) \"ay\")))", v(format!("(headc {x})")), lit(p[0].s())),
            Fam::Rev => format!("(revs {x})"),
            Fam::Rot => { let k = format!("(mod {} (len_s {x}))", q(0)); format!("(cat (drop {x} {k}) (take {x} {k}))") }
            Fam::Devowel => {
                let mut e = x.to_string();
                for v in ["a", "e", "i", "o", "u"].iter().chain(if q(0) == 1 { &["y"][..] } else { &[][..] }) { e = format!("(replace {e} {} \"\")", lit(v)); }
                e
            }
            Fam::Affix => if q(0) == 0 { format!("(cat {} {x})", lit(p[1].s())) } else { format!("(cat {x} {})", lit(p[1].s())) },
            Fam::Double => { let mut e = format!("(lastc {x})"); for _ in 1..q(0) { e = format!("(cat {e} (lastc {x}))"); } format!("(cat {x} {e})") }
            Fam::Cap => format!("(cat (upper (take {x} {})) (drop {x} {}))", q(0), q(0)),
            Fam::Plural | Fam::Past => {
                let (exc, tail): (&[(&str, &str)], String) = if self == Fam::Plural {
                    let two = format!("(drop {x} (max2 0 (sub (len_s {x}) 2)))");
                    let last = format!("(lastc {x})");
                    let ends = format!("(or (or (eq_s {last} \"s\") (eq_s {last} \"x\")) (or (eq_s {last} \"z\") (or (eq_s {two} \"ch\") (eq_s {two} \"sh\"))))");
                    (&PLURAL_EXC, format!("(ite_s {ends} (cat {x} \"es\") {})", cons_y(x, "ies", "s", &v)))
                } else {
                    (&PAST_EXC, format!("(ite_s (eq_s (lastc {x}) \"e\") (cat {x} \"d\") {})", cons_y(x, "ied", "ed", &v)))
                };
                exc.iter().rev().fold(tail, |e, (a, b)| format!("(ite_s (eq_s {x} {}) {} {e})", lit(a), lit(b)))
            }
        }
    }
}

impl Fam {
    /// The near miss's rule over `x` (prefix text), as the generator's near-miss case of `oracle_step`
    /// has it; a family without a near-miss case (tri, toll: their near misses are parameters outside
    /// the source ranges) gives its source rule. None for the first-vowel deletion (devowel), which the
    /// language writes only as a chain over positions too long for the model's programs.
    pub fn rule_nm(self, p: &[P], x: &str, up: bool) -> Option<String> {
        let v = |c: String| if up { format!("(and (vowel {c}) (not (eq_s {c} (upper {c}))))") } else { format!("(vowel {c})") };
        let q = |k: usize| p[k].i();
        let lit = |s: &str| format!("{s:?}");
        Some(match self {
            Fam::Tri | Fam::Toll => self.rule(p, x, up),
            Fam::Affine => format!("(add (mul {} (abs {x})) {})", q(0), q(1)),
            Fam::DTax => format!("(sub {x} (mul {} (mod {x} 10)))", q(0)),
            Fam::Qr => format!("(add (mod {x} {}) (div {x} {}))", q(0), q(0)),
            Fam::Parity => format!("(ite_i (eq_i (mod {x} 3) 0) (add (mul {} {x}) {}) (add (mul {} {x}) {}))", q(0), q(1), q(2), q(3)),
            Fam::Mod => format!("(add (mod (sub {x} 1) {}) 1)", q(0)),
            Fam::Clamp => format!("(ite_i (lt {} {x}) {} (max2 {x} {}))", q(1), q(0), q(0)),
            // the first digit moved to the end (inputs from 0), by the digit count
            // (a first step's inputs are from 0; a later step's are signed: the digits of the absolute
            // value, the sign kept)
            Fam::DRev => {
                let y = if x == "h0" { x.to_string() } else { format!("(abs {x})") };
                let mut e = format!("(add (mul (mod {y} 100000) 10) (div {y} 100000))");
                for k in (1..=4).rev() {
                    let t = 10i64.pow(k);
                    e = format!("(ite_i (lt {y} {}) (add (mul (mod {y} {}) 10) (div {y} {})) {e})", t * 10, t, t);
                }
                let r = format!("(ite_i (lt {y} 10) {y} {e})");
                if x == "h0" { r } else { format!("(ite_i (lt {x} 0) (neg {r}) {r})") }
            }
            Fam::DCount => format!("(len_s (replace (tostr (abs {x})) \"0\" \"\"))"),
            Fam::AbsDiff => format!("(ite_i (lt {x} {}) (mul 2 (sub {} {x})) (abs (sub {x} {})))", q(0), q(0), q(0)),
            Fam::Echo => format!("(ite_s {} (cat {x} {}) (cat {x} (cat (headc {x}) {})))", v(format!("(headc {x})")), lit(p[0].s()), lit(p[1].s())),
            Fam::Pig => format!("(cat (tailc {x}) (cat (headc {x}) \"ay\"))"),
            Fam::Rev => format!("(cat (headc {x}) (revs (tailc {x})))"),
            Fam::Rot => { let n = format!("(len_s {x})"); let k = format!("(mod (sub {n} (mod {} {n})) {n})", q(0)); format!("(cat (drop {x} {k}) (take {x} {k}))") }
            Fam::Devowel => return None,
            Fam::Affix => if q(0) == 0 { format!("(cat (headc {x}) (cat {} (tailc {x})))", lit(p[1].s())) } else { format!("(cat (initc {x}) (cat {} (lastc {x})))", lit(p[1].s())) },
            Fam::Double => { let mut e = format!("(headc {x})"); for _ in 1..q(0) { e = format!("(cat {e} (headc {x}))"); } format!("(cat {e} {x})") }
            Fam::Cap => { let k = format!("(max2 0 (sub (len_s {x}) {}))", q(0)); format!("(cat (take {x} {k}) (upper (drop {x} {k})))") }
            Fam::Plural | Fam::Past => {
                let (exc, tail): (&[(&str, &str)], String) = if self == Fam::Plural {
                    let two = format!("(drop {x} (max2 0 (sub (len_s {x}) 2)))");
                    let last = format!("(lastc {x})");
                    let ends = format!("(or (or (eq_s {last} \"s\") (eq_s {last} \"x\")) (or (eq_s {last} \"z\") (or (eq_s {two} \"ch\") (eq_s {two} \"sh\"))))");
                    (&PLURAL_EXC, format!("(ite_s {ends} (cat {x} \"es\") (cat {x} \"s\"))"))
                } else {
                    (&PAST_EXC, format!("(ite_s (eq_s (lastc {x}) \"e\") (cat {x} \"d\") (cat {x} \"ed\"))"))
                };
                exc.iter().rev().fold(tail, |e, (a, b)| format!("(ite_s (eq_s {x} {}) {} {e})", lit(a), lit(b)))
            }
        })
    }
}

/// A world's program: the steps' rules composed left to right, with `nm` the last step's near miss
/// (None when that near miss has no program).
pub fn program_of(steps: &[(Fam, Vec<P>)], nm: bool) -> Option<String> {
    let mut x = "h0".to_string();
    for (i, (f, p)) in steps.iter().enumerate() {
        let up = steps[..i].iter().any(|(g, _)| *g == Fam::Cap);
        let last_nm = nm && i + 1 == steps.len();
        let r = if last_nm { f.rule_nm(p, &x, up)? } else { f.rule(p, &x, up) };
        // a later word step that fails on the empty word (an earlier step can give one) is guarded:
        // the rule gives the empty word (the affix near miss: its affix)
        let fails = matches!(f, Fam::Echo | Fam::Pig | Fam::Rot | Fam::Double | Fam::Plural | Fam::Past) || (last_nm && matches!(f, Fam::Rev | Fam::Affix));
        x = if i > 0 && fails {
            let empty = if last_nm && *f == Fam::Affix { format!("{:?}", p[1].s()) } else { "\"\"".to_string() };
            format!("(ite_s (eq_s {x} \"\") {empty} {r})")
        } else { r };
    }
    Some(x)
}

/// A consonant then y (two letters at least): drop the y and add `y_end`; else add `end`.
fn cons_y(x: &str, y_end: &str, end: &str, v: &dyn Fn(String) -> String) -> String {
    format!("(ite_s (le (len_s {x}) 1) (cat {x} {end:?}) (ite_s (and (eq_s (lastc {x}) \"y\") (not {})) (cat (initc {x}) {y_end:?}) (cat {x} {end:?})))", v(format!("(lastc (initc {x}))")))
}

/// The steps' rules composed left to right, as prefix text over `h0`.
/// A later word step whose program fails on the empty word (an earlier step can give one; the rule
/// gives the empty word) is guarded.
pub fn program(steps: &[(Fam, Vec<P>)]) -> String {
    steps.iter().enumerate().fold("h0".to_string(), |x, (i, (f, p))| {
        let guard = i > 0 && matches!(f, Fam::Echo | Fam::Pig | Fam::Rot | Fam::Double | Fam::Plural | Fam::Past);
        let up = steps[..i].iter().any(|(g, _)| *g == Fam::Cap);
        if guard { format!("(ite_s (eq_s {x} \"\") \"\" {})", f.rule(p, &x, up)) } else { f.rule(p, &x, up) }
    })
}

/// The world-id-like name of a given program: `given/<families>.<parameters>`.
pub fn name(steps: &[(Fam, Vec<P>)]) -> String {
    let fams: Vec<&str> = steps.iter().map(|(f, _)| f.name()).collect();
    let ps: Vec<String> = steps.iter().map(|(_, p)| if p.is_empty() { "~".into() } else { p.iter().map(P::text).collect::<Vec<_>>().join(",") }).collect();
    format!("given/{}.{}", fams.join("+"), ps.join("_"))
}

/// Up to `n` settings of each family and of each composed pair, seeded; the whole grid when it has at
/// most `n` (a pair: `n` draws of its two grids).
pub fn settings(pairs: &[(Fam, Fam)], n: usize, seed: u64) -> Vec<Vec<(Fam, Vec<P>)>> {
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::new();
    for f in FAMS {
        let mut g = f.grid();
        if g.len() > n { g.shuffle(&mut r); g.truncate(n); }
        out.extend(g.into_iter().map(|p| vec![(f, p)]));
    }
    for &(a, b) in pairs {
        let (ga, gb) = (a.grid(), b.grid());
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..n * 4 {
            if seen.len() >= n.min(ga.len() * gb.len()) { break; }
            let s = vec![(a, ga.choose(&mut r).unwrap().clone()), (b, gb.choose(&mut r).unwrap().clone())];
            if seen.insert(name(&s)) { out.push(s); }
        }
    }
    out
}

/// One world of a manifest: its steps (family and parameters) and kind (`src`, `sur` or `nm`).
#[derive(Clone, Debug)]
pub struct World { pub id: String, pub steps: Vec<(Fam, Vec<P>)>, pub kind: String }

/// The worlds of a generator manifest (tab-separated: id, family, kind, group, params, ...).
pub fn read_manifest(path: &str) -> Result<Vec<World>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (n, l) in text.lines().enumerate().skip(1) {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() < 5 { continue; }
        let fams: Vec<Fam> = c[1].split('+').map(|f| Fam::of(f).ok_or_else(|| format!("{path}:{}: family {f}", n + 1))).collect::<Result<_, _>>()?;
        let ps: Vec<Vec<P>> = c[4].split('_').map(|s| if s == "~" { vec![] } else { s.split(',').map(P::parse).collect() }).collect();
        if ps.len() != fams.len() { return Err(format!("{path}:{}: {} steps, {} parameter groups", n + 1, fams.len(), ps.len())); }
        out.push(World { id: c[0].to_string(), steps: fams.into_iter().zip(ps).collect(), kind: c[2].to_string() });
    }
    Ok(out)
}

/// The first seed of the generator's held-out worlds: a world id `gen/<...>.s<seed>` with a seed
/// at least this is held out.
pub const HELDOUT_SEED: u64 = 1_000_000;

/// The seed of a generator world id (`gen/<families>.<kind>.<parameters>.s<seed>`).
pub fn id_seed(id: &str) -> Option<u64> {
    id.strip_prefix("gen/")?.rsplit_once(".s").and_then(|(_, s)| s.parse().ok())
}

/// Whether `id` names a held-out generator world: a seed at least `HELDOUT_SEED`, or listed in the
/// held-out manifest's ids `held`.
pub fn heldout_world(id: &str, held: &std::collections::HashSet<String>) -> bool {
    let id = id.strip_prefix("world:").unwrap_or(id);
    held.contains(id) || id_seed(id).is_some_and(|s| s >= HELDOUT_SEED)
}

/// The ids of a generator manifest (its first column), and whether any row is marked held out (its
/// `split` column).
pub fn manifest_ids(path: &str) -> Result<(Vec<String>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let split_col = head.iter().position(|c| *c == "split");
    let mut ids = Vec::new();
    let mut any_held = false;
    for l in lines {
        let c: Vec<&str> = l.split('\t').collect();
        if c.is_empty() || c[0].trim().is_empty() { continue; }
        ids.push(c[0].trim().to_string());
        any_held |= split_col.and_then(|k| c.get(k)).is_some_and(|v| *v == "heldout");
    }
    Ok((ids, any_held))
}

/// The world generator's parts of a world id: (families, kind, parameters, seed), the parameter
/// groups `_`-separated and `~` an empty one.
pub fn parse_id(id: &str) -> Option<(Vec<(Fam, Vec<P>)>, String, u64)> {
    let rest = id.strip_prefix("gen/")?;
    let (body, seed) = rest.rsplit_once(".s")?;
    let seed: u64 = seed.parse().ok()?;
    let (fams, rest) = body.split_once('.')?;
    let (kind, params) = rest.split_once('.')?;
    let fams: Vec<Fam> = fams.split('+').map(Fam::of).collect::<Option<_>>()?;
    let ps: Vec<Vec<P>> = params.split('_').map(|s| if s == "~" { vec![] } else { s.split(',').map(P::parse).collect() }).collect();
    if ps.len() != fams.len() { return None; }
    Some((fams.into_iter().zip(ps).collect(), kind.to_string(), seed))
}

/// The composed pairs of a manifest, in first appearance.
pub fn pairs(ws: &[World]) -> Vec<(Fam, Fam)> {
    let mut out: Vec<(Fam, Fam)> = Vec::new();
    for w in ws {
        if let [(a, _), (b, _)] = w.steps[..] { if !out.contains(&(a, b)) { out.push((a, b)); } }
    }
    out
}

// --------------------------------------------------------------------------------------- the reference
/// The English exception tables (as the generator has them).
pub const PLURAL_EXC: [(&str, &str); 14] = [("child", "children"), ("man", "men"), ("woman", "women"), ("mouse", "mice"), ("goose", "geese"), ("tooth", "teeth"),
    ("foot", "feet"), ("person", "people"), ("sheep", "sheep"), ("fish", "fish"), ("deer", "deer"), ("ox", "oxen"), ("leaf", "leaves"), ("knife", "knives")];
pub const PAST_EXC: [(&str, &str); 16] = [("go", "went"), ("eat", "ate"), ("see", "saw"), ("run", "ran"), ("take", "took"), ("make", "made"), ("come", "came"),
    ("give", "gave"), ("write", "wrote"), ("sing", "sang"), ("have", "had"), ("do", "did"), ("swim", "swam"), ("drink", "drank"), ("think", "thought"), ("buy", "bought")];

/// The words the generator's tests are drawn from.
pub const WORDS: &[&str] = &[
    "a", "i", "ox", "go", "do", "be", "an", "up", "at", "it", "sky", "egg", "ice", "oak", "eat", "see", "run", "buy", "cry", "try", "fly", "day", "toy", "box",
    "bus", "fox", "man", "art", "tea", "zoo", "cat", "dog", "pen", "sun", "key", "ant", "elf", "owl", "arm", "ink", "stop", "play", "jump", "walk", "help", "talk",
    "cook", "open", "call", "look", "wish", "dish", "kiss", "buzz", "fizz", "city", "baby", "lady", "copy", "bake", "love", "hope", "tree", "take", "make", "come",
    "give", "sing", "swim", "fish", "deer", "foot", "leaf", "idea", "area", "echo", "zero", "piano", "radio", "table", "zebra", "stone", "river", "cloud", "brick",
    "quiz", "child", "woman", "mouse", "goose", "tooth", "sheep", "knife", "write", "drink", "think", "smile", "dance", "carry", "study", "party", "story", "watch",
    "church", "glass", "brush", "match", "apple", "orange", "island", "uncle", "eagle", "olive", "person", "garden", "window", "rabbit", "summer", "monkey",
    "valley", "turkey", "pencil", "candle", "button", "finish", "listen", "travel", "answer", "umbrella", "elephant", "mountain", "computer", "dinosaur",
    "butterfly", "adventure", "chocolate", "basketball", "strawberry", "imagination", "grandmother",
];

fn dsum(x: i64) -> i64 { x.unsigned_abs().to_string().chars().map(|c| c as i64 - '0' as i64).sum() }

/// The generator's rule of one step on one value (`nm` its near-miss case).
pub fn oracle_step(f: Fam, p: &[P], nm: bool, x: &Value) -> Option<Value> {
    if !f.word() {
        let x = x.as_int()?;
        let q = |k: usize| p[k].i();
        let y = match f {
            Fam::Affine => q(0).checked_mul(if nm { x.abs() } else { x })?.checked_add(q(1))?,
            Fam::Tri => if x.rem_euclid(q(0)) == 0 { x.div_euclid(q(0)) } else { x + q(1) },
            Fam::Toll => if x <= q(1) { q(0) * x } else { x + q(2) },
            Fam::DTax => x - q(0) * if nm { x.rem_euclid(10) } else { dsum(x) },
            Fam::Qr => if nm { x.rem_euclid(q(0)) + x.div_euclid(q(0)) } else { x.rem_euclid(q(0)) * x.div_euclid(q(0)) },
            Fam::Parity => { let first = if nm { x.rem_euclid(3) == 0 } else { x.rem_euclid(2) == 0 }; if first { q(0) * x + q(1) } else { q(2) * x + q(3) } }
            Fam::Mod => if nm { (x - 1).rem_euclid(q(0)) + 1 } else { x.rem_euclid(q(0)) },
            Fam::Clamp => if x < q(0) { q(0) } else if x > q(1) { if nm { q(0) } else { q(1) } } else { x },
            Fam::DRev => {
                let d: Vec<char> = x.unsigned_abs().to_string().chars().collect();
                let t: String = if nm { d[1..].iter().chain(&d[..1]).collect() } else { d.iter().rev().collect() };
                let t = t.parse::<i64>().ok()?;
                if x < 0 { -t } else { t }
            }
            Fam::DCount => { let d = x.unsigned_abs().to_string(); if nm { d.chars().filter(|c| *c != '0').count() as i64 } else { d.len() as i64 } }
            Fam::AbsDiff => if nm && x < q(0) { 2 * (q(0) - x) } else { (x - q(0)).abs() },
            _ => return None,
        };
        return Some(Value::Int(y));
    }
    let w = x.as_str()?;
    let c: Vec<char> = w.chars().collect();
    let n = c.len();
    let vowel = |ch: char| "aeiou".contains(ch);
    let s = |v: &[char]| v.iter().collect::<String>();
    if n == 0 && f != Fam::Affix { return Some(Value::str("")); }
    let out = match f {
        Fam::Echo => { let at = if nm { c[0] } else { c[n - 1] }; if vowel(at) { format!("{w}{}", p[0].s()) } else { format!("{w}{at}{}", p[1].s()) } }
        Fam::Pig => if !nm && vowel(c[0]) { format!("{w}{}", p[0].s()) } else { format!("{}{}ay", s(&c[1..]), c[0]) },
        Fam::Rev => if nm { format!("{}{}", c[0], s(&c[1..]).chars().rev().collect::<String>()) } else { c.iter().rev().collect() },
        Fam::Rot => { let k = (p[0].i() as usize) % n; let k = if nm { (n - k) % n } else { k }; format!("{}{}", s(&c[k..]), s(&c[..k])) }
        Fam::Devowel => {
            let gone = |ch: char| vowel(ch) || (p[0].i() == 1 && ch == 'y');
            if nm { match c.iter().position(|ch| gone(*ch)) { Some(i) => format!("{}{}", s(&c[..i]), s(&c[i + 1..])), None => w.to_string() } } else { c.iter().filter(|ch| !gone(**ch)).collect() }
        }
        Fam::Affix => {
            let t = p[1].s();
            match (p[0].i(), nm) {
                (0, false) => format!("{t}{w}"),
                (_, false) => format!("{w}{t}"),
                _ if n == 0 => t.to_string(),
                (0, true) => format!("{}{t}{}", c[0], s(&c[1..])),
                (_, true) => format!("{}{t}{}", s(&c[..n - 1]), c[n - 1]),
            }
        }
        Fam::Double => { let k = p[0].i() as usize; if nm { format!("{}{w}", c[0].to_string().repeat(k)) } else { format!("{w}{}", c[n - 1].to_string().repeat(k)) } }
        Fam::Cap => {
            let k = (p[0].i() as usize).min(n);
            let up = |v: &[char]| v.iter().flat_map(|ch| ch.to_uppercase()).collect::<String>();
            if nm { format!("{}{}", s(&c[..n - k]), up(&c[n - k..])) } else { format!("{}{}", up(&c[..k]), s(&c[k..])) }
        }
        Fam::Plural => {
            if let Some((_, pl)) = PLURAL_EXC.iter().find(|(a, _)| *a == w) { pl.to_string() }
            else if ["s", "x", "z", "ch", "sh"].iter().any(|e| w.ends_with(e)) { format!("{w}es") }
            else if !nm && n >= 2 && c[n - 1] == 'y' && !vowel(c[n - 2]) { format!("{}ies", s(&c[..n - 1])) }
            else { format!("{w}s") }
        }
        Fam::Past => {
            if let Some((_, pt)) = PAST_EXC.iter().find(|(a, _)| *a == w) { pt.to_string() }
            else if c[n - 1] == 'e' { format!("{w}d") }
            else if !nm && n >= 2 && c[n - 1] == 'y' && !vowel(c[n - 2]) { format!("{}ied", s(&c[..n - 1])) }
            else { format!("{w}ed") }
        }
        _ => return None,
    };
    Some(Value::str(&out))
}

/// A world's rule on one value: the steps left to right, the near miss on the last step.
pub fn oracle(steps: &[(Fam, Vec<P>)], nm: bool, x: &Value) -> Option<Value> {
    let mut v = x.clone();
    for (i, (f, p)) in steps.iter().enumerate() {
        v = oracle_step(*f, p, nm && i + 1 == steps.len(), &v)?;
    }
    Some(v)
}

/// The inputs a world of these steps allows: its first step's numbers, or the generator's words of
/// its allowed lengths.
pub fn domain_inputs(steps: &[(Fam, Vec<P>)]) -> Vec<Value> {
    let (f, p) = &steps[0];
    let (lo, hi) = f.domain(p);
    if f.word() {
        WORDS.iter().filter(|w| (lo as usize..=hi as usize).contains(&w.chars().count())).map(|w| Value::str(w)).collect()
    } else {
        (lo..=hi.min(lo + 400)).map(Value::Int).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::interp::{eval, Mode};
    use crate::disc::library::Library;
    use crate::wm::exec::hole_env;

    /// Every family's program, and a sample of every pair's, equals the generator's rule on its whole
    /// allowed input range (numbers) or word list (words).
    #[test]
    fn programs_equal_the_rules() {
        let lib = Library::load(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), None).unwrap();
        let mut all_pairs: Vec<(Fam, Fam)> = Vec::new();
        for a in FAMS { for b in FAMS { if a.word() == b.word() { all_pairs.push((a, b)); } } }
        let set = settings(&all_pairs, 6, 7);
        assert!(set.len() > 21 * 3);
        let mut checked = 0;
        for steps in &set {
            let text = program(steps);
            let tree = crate::disc::prefix::parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let node = lib.compile(&tree);
            for x in domain_inputs(steps) {
                let want = oracle(steps, false, &x);
                let got = eval(&lib, &node, &mut hole_env(&[x.clone()], None), Mode::Interp);
                let same = match (&want, &got) { (Some(a), Some(b)) => a.same(b), (None, _) => true, _ => false };
                assert!(same, "{} on {x:?}: rule {want:?}, program {got:?} ({text})", name(steps));
                checked += 1;
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    /// Every near miss with a program equals the generator's near-miss rule, alone and as the last
    /// step of a pair, on the whole allowed range (numbers) or word list (words).
    #[test]
    fn near_miss_programs_equal_the_rules() {
        let lib = Library::load(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), None).unwrap();
        let mut all_pairs: Vec<(Fam, Fam)> = Vec::new();
        for a in FAMS { for b in FAMS { if a.word() == b.word() { all_pairs.push((a, b)); } } }
        let mut set = settings(&all_pairs, 4, 11);
        // near-miss parameters outside the source ranges, as the held-out manifest has them
        set.extend([vec![(Fam::Tri, vec![P::I(2), P::I(6)])], vec![(Fam::Toll, vec![P::I(3), P::I(17), P::I(40)])], vec![(Fam::DCount, vec![P::I(99999)])], vec![(Fam::DRev, vec![P::I(9999)])]]);
        let (mut checked, mut none) = (0, 0);
        for steps in &set {
            let Some(text) = program_of(steps, true) else { none += 1; assert_eq!(steps.last().unwrap().0, Fam::Devowel); continue };
            let tree = crate::disc::prefix::parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let node = lib.compile(&tree);
            for x in domain_inputs(steps) {
                let want = oracle(steps, true, &x);
                let got = eval(&lib, &node, &mut hole_env(&[x.clone()], None), Mode::Interp);
                let same = match (&want, &got) { (Some(a), Some(b)) => a.same(b), (None, _) => true, _ => false };
                assert!(same, "{} near miss on {x:?}: rule {want:?}, program {got:?} ({text})", name(steps));
                checked += 1;
            }
            // the source program is the old one
            assert_eq!(program_of(steps, false).unwrap(), program(steps));
        }
        assert!(checked > 5_000 && none > 0, "{checked} {none}");
    }

    #[test]
    fn manifests_and_names() {
        let p = std::env::temp_dir().join(format!("given_manifest_{}.tsv", std::process::id()));
        std::fs::write(&p, "id\tfamily\tkind\tgroup\tparams\tseed\n gen/affine+mod.src.3,-2_7.s100\taffine+mod\tsrc\tcomposition\t3,-2_7\t100\ngen/rev.nm.~.s4\trev\tnm\tnear miss\t~\t4\n").unwrap();
        let ws = read_manifest(p.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(ws.len(), 2);
        assert_eq!(name(&ws[0].steps), "given/affine+mod.3,-2_7");
        assert_eq!(pairs(&ws), vec![(Fam::Affine, Fam::Mod)]);
        assert!(oracle(&ws[0].steps, false, &Value::Int(4)).unwrap().same(&Value::Int(3)));
        assert!(oracle(&ws[1].steps, true, &Value::str("abc")).unwrap().same(&Value::str("acb")));
    }
}
