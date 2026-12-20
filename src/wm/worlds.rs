//! The held-out-worlds readout: a checkpoint's three readouts on the world generator's
//! worlds, built in memory and never written into training data. Diagnostics only.
//!
//! - **The worlds:** each manifest row's id is parsed into its steps (families and parameters) and kind
//!   (`given::parse_id`, checked against the row's family and parameter columns); the rule is the
//!   generator's (`given::oracle`), the near miss on the last step; the program is
//!   `given::program_of` (a near miss written as a program; none for the first-vowel deletion).
//! - **Example sets:** `sets` seeded draws over the first step's domain (`given::domain_inputs`), each
//!   of `SHOWN` shown and `HIDDEN` hidden pairs with distinct inputs where the rule is defined.
//! - **Readouts**, as `readout`: examples → behaviour (P1 of each set's shown pairs ranks every pool
//!   entry's E′(hidden pairs); a world's key is its first set), examples → program (P3 at a lone mask
//!   with the shown pairs ranks each entry's P′(program)), and program and input → output (P2 at the
//!   root against the true output and 99 distinct other outputs of its type among the worlds' rows).
//!   With the contrastive heads, also examples → program by the heads' cosine
//!   (`examples_to_program_nce`): each set's shown pairs, through E and the set head, rank the same
//!   pool's programs through P and the program head (the online encoders, as trained).
//!   The pool: the worlds and `pool` training classes of the checkpoint's builds.
//! - **Kinds:** source (surfaces merged: a surface differs from its source only in wording, which B
//!   never sees, so its rule and rows are a source's), near miss, a composition of a pair the
//!   training manifest composes, a composition of a never-composed pair (and the near misses of
//!   compositions apart); and by the manifest's fresh column.

use std::collections::{BTreeMap, HashSet};

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value as J};

use super::given::{self, Fam, P};
use super::readout::{class_rows, kind, rank, ranks, text, unit_rows, Loaded};
use super::stream::prog_of;
use super::tasks::{nce_progs, nce_sets, task1, task2, task3, Node2, Pair, Prog, Row1, Row2, Row3};
use super::train::chunks2;
use super::value::Val;
use crate::disc::value::Value;

pub const SHOWN: usize = 8;
pub const HIDDEN: usize = 8;

/// One world of a manifest, with its example sets.
#[derive(Clone, Debug)]
pub struct Case {
    pub id: String,
    /// source, near_miss, composition_training_pair, composition_new_pair (`_near_miss` appended for
    /// a composition's near miss).
    pub kind: String,
    pub fresh: Option<bool>,
    pub steps: Vec<(Fam, Vec<P>)>,
    pub nm: bool,
    pub program: Option<String>,
    /// (shown, hidden) per set.
    pub sets: Vec<(Vec<Pair>, Vec<Pair>)>,
    /// The world's rule (family, parameters and kind) is a training or bank world's (`mark_overlap`);
    /// None before it is marked.
    pub overlap: Option<bool>,
    /// Further groups the readouts report the case in (`dec_readout::mark_behaviour`: behaviour and
    /// moved-classes groups); empty when unmarked.
    pub tags: Vec<String>,
}

/// A world id's rule: (family, parameters, kind), a surface's kind read as its source's (a surface
/// differs from its source only in wording). `gen/affine.sur.3,2.s1000001` → (affine, 3,2, src).
pub fn rule_key(id: &str) -> Option<(String, String, String)> {
    let b = id.strip_prefix("world:").unwrap_or(id);
    let b = b.strip_prefix("gen/")?;
    let parts: Vec<&str> = b.split('.').collect();
    if parts.len() < 4 || !parts[parts.len() - 1].starts_with('s') { return None; }
    let kind = if parts[1] == "sur" { "src" } else { parts[1] };
    Some((parts[0].to_string(), parts[2..parts.len() - 1].join("."), kind.to_string()))
}

/// The rules of the training manifest's worlds and of `others` (for example the bank worlds of a
/// checkpoint's builds).
pub fn train_rules(train_manifest: &str, others: &[String]) -> Result<HashSet<(String, String, String)>, String> {
    Ok(manifest_ids(train_manifest)?.iter().chain(others).filter_map(|w| rule_key(w)).collect())
}

/// Mark each case's overlap with `rules`; the number marked overlapping.
pub fn mark_overlap(cases: &mut [Case], rules: &HashSet<(String, String, String)>) -> usize {
    let mut n = 0;
    for c in cases.iter_mut() {
        let o = rule_key(&c.id).is_some_and(|k| rules.contains(&k));
        n += usize::from(o);
        c.overlap = Some(o);
    }
    n
}

/// The rule group of a case: `rule:overlap` (its family, parameters and kind are a training or bank
/// world's), `rule:fresh`, or none when unmarked.
pub fn rule_group(c: &Case) -> Option<String> {
    c.overlap.map(|o| format!("rule:{}", if o { "overlap" } else { "fresh" }))
}

fn val(v: &Value) -> Val {
    match v {
        Value::Int(i) => Val::Int(*i),
        Value::Bool(b) => Val::Bool(*b),
        Value::Str(s) => Val::Str(s.to_string()),
        _ => Val::None,
    }
}

/// A manifest's rows as (column name → value) maps.
fn rows(path: &str) -> Result<Vec<BTreeMap<String, String>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let head: Vec<String> = lines.next().unwrap_or("").split('\t').map(|s| s.trim().to_string()).collect();
    Ok(lines.filter(|l| !l.trim().is_empty()).map(|l| head.iter().cloned().zip(l.split('\t').map(|s| s.trim().to_string())).collect()).collect())
}

/// The composed pairs of a manifest.
pub fn manifest_pairs(path: &str) -> Result<HashSet<(Fam, Fam)>, String> {
    Ok(given::pairs(&given::read_manifest(path)?).into_iter().collect())
}

/// The ids of a manifest.
pub fn manifest_ids(path: &str) -> Result<Vec<String>, String> {
    Ok(rows(path)?.into_iter().filter_map(|r| r.get("id").cloned()).collect())
}

/// The worlds of `manifest` (those in `only`, when given) with `sets` example sets each, drawn from
/// `seed` and the world id; `train_pairs` the pairs training composes. Refused rows are counted by
/// reason.
pub fn cases(manifest: &str, train_pairs: &HashSet<(Fam, Fam)>, only: Option<&HashSet<String>>, sets: usize, seed: u64) -> Result<(Vec<Case>, BTreeMap<String, usize>), String> {
    let mut out = Vec::new();
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows(manifest)? {
        let id = r.get("id").cloned().unwrap_or_default();
        if only.is_some_and(|o| !o.contains(&id)) { continue; }
        let Some((steps, k, _seed)) = given::parse_id(&id) else { *refused.entry("id does not parse".into()).or_default() += 1; continue };
        // the id and the columns agree
        let fams: Vec<&str> = steps.iter().map(|s| s.0.name()).collect();
        if r.get("family").is_some_and(|f| *f != fams.join("+")) || r.get("kind").is_some_and(|x| *x != k) {
            return Err(format!("{manifest}: {id}: the id and the family or kind column differ"));
        }
        let nm = k == "nm";
        let group = r.get("group").cloned().unwrap_or_default();
        let kind = match (group.as_str(), &steps[..]) {
            ("composition", [(a, _), (b, _)]) => format!("composition_{}{}", if train_pairs.contains(&(*a, *b)) { "training_pair" } else { "new_pair" }, if nm { "_near_miss" } else { "" }),
            ("near_miss", _) => "near_miss".into(),
            ("source" | "surface", _) => "source".into(),
            (g, _) => { *refused.entry(format!("group {g}")).or_default() += 1; continue }
        };
        let fresh = r.get("fresh").and_then(|f| match f.as_str() { "true" => Some(true), "false" => Some(false), _ => None });
        let domain = given::domain_inputs(&steps);
        let mut h: u64 = 0xcbf29ce484222325;
        for b in id.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
        let mut set_list = Vec::new();
        for s in 0..sets {
            let mut xs = domain.clone();
            xs.shuffle(&mut ChaCha8Rng::seed_from_u64(seed ^ h ^ (s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let pairs: Vec<Pair> = xs.iter().filter_map(|x| given::oracle(&steps, nm, x).map(|y| (vec![val(x)], val(&y)))).take(SHOWN + HIDDEN).collect();
            if pairs.len() < SHOWN + 2 { break; }
            let (a, b) = pairs.split_at(SHOWN);
            set_list.push((a.to_vec(), b.to_vec()));
        }
        if set_list.is_empty() { *refused.entry("too few defined inputs".into()).or_default() += 1; continue; }
        let program = given::program_of(&steps, nm);
        out.push(Case { id, kind, fresh, steps, nm, program, sets: set_list, overlap: None, tags: Vec::new() });
    }
    Ok((out, refused))
}

#[derive(Default)]
struct Acc {
    t1: Vec<usize>,
    t3: Vec<usize>,
    nce: Vec<usize>,
    t2: Vec<usize>,
    worlds: usize,
    with_program: usize,
}

/// The readouts on `cases`, with `pool` training classes of the checkpoint `l`.
pub fn readout_cases(l: &Loaded, cases: &[Case], pool: usize, seed: u64) -> J {
    let (d, t, tg, vars) = (&l.header.dims, &l.table, &l.target, &l.vars);
    let b = 64;
    let mask = prog_of(&t.vocab, &t.vocab.tokens(super::tokens::MASK).unwrap());
    // the worlds' programs as the model reads them (a program longer than the position table has none)
    let progs: Vec<Option<Prog>> = cases.iter().map(|c| c.program.as_ref().and_then(|p| t.vocab.tokens(p).ok()).filter(|k| k.ids.len() <= d.max_t).map(|k| prog_of(&t.vocab, &k))).collect();
    let too_long = cases.iter().zip(&progs).filter(|(c, p)| c.program.is_some() && p.is_none()).count();
    let train = class_rows(l, "train", pool);
    // task 1: every set of every world a query; keys: each world's first set, each training class
    let mut r1rows: Vec<Row1> = Vec::new();
    let mut owner: Vec<usize> = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        for (sh, hi) in &c.sets {
            r1rows.push(Row1 { class: 0, shown: sh.clone(), hidden: hi.clone() });
            owner.push(i);
        }
    }
    let first: Vec<usize> = (0..cases.len()).map(|i| owner.iter().position(|o| *o == i).unwrap()).collect();
    let all1: Vec<&Row1> = r1rows.iter().chain(train.iter()).collect();
    let (mut q1, mut k1) = (Vec::new(), Vec::new());
    for c in chunks2(&all1, b) {
        let o = task1(vars, tg, d, c);
        q1.extend(o.pred_z.to_vec());
        k1.extend(o.tgt_z.to_vec());
    }
    let (q1, k1) = (unit_rows(&q1, d.d), unit_rows(&k1, d.d));
    let keys1: Vec<Vec<f32>> = first.iter().map(|&j| k1[j].clone()).chain(k1[r1rows.len()..].iter().cloned()).collect();
    let pool1 = keys1.len();
    // task 3: the worlds with a program, the training classes; queries every set's shown pairs
    let with: Vec<usize> = (0..cases.len()).filter(|&i| progs[i].is_some()).collect();
    let slot: BTreeMap<usize, usize> = with.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut r3rows: Vec<Row3> = Vec::new();
    let mut owner3: Vec<usize> = Vec::new();
    for &i in &with {
        for (sh, _) in &cases[i].sets {
            r3rows.push(Row3 { class: 0, masked: mask.clone(), mask_pos: 0, target: progs[i].clone().unwrap(), behaviour: sh.clone() });
            owner3.push(i);
        }
    }
    let n3w = r3rows.len();
    r3rows.extend(train.iter().map(|r| Row3 { class: r.class, masked: mask.clone(), mask_pos: 0, target: t.progs[r.class as usize].clone(), behaviour: r.shown.clone() }));
    let (mut q3, mut k3) = (Vec::new(), Vec::new());
    for c in chunks2(&r3rows, b) {
        let o = task3(vars, tg, d, &c.iter().collect::<Vec<_>>());
        q3.extend(o.pred_z.to_vec());
        k3.extend(o.tgt_z.to_vec());
    }
    let (q3, k3) = (unit_rows(&q3, d.d), unit_rows(&k3, d.d));
    let first3: Vec<usize> = with.iter().map(|i| owner3.iter().position(|o| o == i).unwrap()).collect();
    let keys3: Vec<Vec<f32>> = first3.iter().map(|&j| k3[j].clone()).chain(k3[n3w..].iter().cloned()).collect();
    let pool3 = keys3.len();
    // examples → program by the contrastive heads: the same queries and pool as task 3's
    let heads = vars.get("nce.set.out").is_some();
    let (mut qn, mut kn) = (Vec::new(), Vec::new());
    if heads {
        let shown: Vec<&[Pair]> = r3rows.iter().map(|r| r.behaviour.as_slice()).collect();
        for c in chunks2(&shown, b) {
            qn.extend(nce_sets(vars, d, c).untracked().to_vec());
        }
        let kp: Vec<&Prog> = with.iter().map(|&i| progs[i].as_ref().unwrap()).chain(train.iter().map(|r| &t.progs[r.class as usize])).collect();
        for c in chunks2(&kp, b) {
            kn.extend(nce_progs(vars, d, c).untracked().to_vec());
        }
    }
    let (qn, kn) = (unit_rows(&qn, d.d), unit_rows(&kn, d.d));
    // task 2: the first set's hidden pairs of each world with a program, at the root
    let mut table: Vec<Prog> = t.progs.clone();
    let base = table.len() as u32;
    for &i in &with { table.push(progs[i].clone().unwrap()); }
    let mut r2rows: Vec<Row2> = Vec::new();
    let mut owner2: Vec<usize> = Vec::new();
    for &i in &with {
        for (x, y) in &cases[i].sets[0].1 {
            r2rows.push(Row2 { class: base + slot[&i] as u32, input: x.clone(), nodes: vec![Node2 { pos: 0, root: true, vals: vec![y.clone()] }] });
            owner2.push(i);
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut q2, mut k2) = (Vec::new(), Vec::new());
    for c in chunks2(&r2rows, b) {
        let o = task2(vars, tg, d, &table, &c.iter().collect::<Vec<_>>(), 1, &mut rng);
        q2.extend(o.pred_z.to_vec());
        k2.extend(o.tgt_z.to_vec());
    }
    let (q2, k2) = (unit_rows(&q2, d.d), unit_rows(&k2, d.d));
    let outs: Vec<&Val> = r2rows.iter().map(|r| &r.nodes[0].vals[0]).collect();
    let mut by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, v) in outs.iter().enumerate() { by.entry(kind(v)).or_default().push(i); }
    // the ranks, gathered by kind, by fresh, and by both
    let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
    let keys_of = |c: &Case| -> Vec<String> {
        let f = match c.fresh { Some(true) => "fresh", Some(false) => "not_fresh", None => "fresh_unknown" };
        let mut v = vec!["all".into(), format!("kind:{}", c.kind), format!("fresh:{f}"), format!("kind:{}|{f}", c.kind)];
        v.extend(rule_group(c));
        v.extend(c.tags.iter().cloned());
        v
    };
    for (i, c) in cases.iter().enumerate() {
        for k in keys_of(c) {
            let a = acc.entry(k).or_default();
            a.worlds += 1;
            a.with_program += usize::from(progs[i].is_some());
        }
    }
    for (j, &i) in owner.iter().enumerate() {
        let rk = rank(&q1[j], &keys1, i);
        for k in keys_of(&cases[i]) { acc.get_mut(&k).unwrap().t1.push(rk); }
    }
    for (j, &i) in owner3.iter().enumerate() {
        let rk = rank(&q3[j], &keys3, slot[&i]);
        for k in keys_of(&cases[i]) { acc.get_mut(&k).unwrap().t3.push(rk); }
    }
    if heads {
        for (j, &i) in owner3.iter().enumerate() {
            let rk = rank(&qn[j], &kn, slot[&i]);
            for k in keys_of(&cases[i]) { acc.get_mut(&k).unwrap().nce.push(rk); }
        }
    }
    for (j, &i) in owner2.iter().enumerate() {
        let mut others = by[kind(outs[j])].clone();
        others.shuffle(&mut rng);
        let mut seen = HashSet::from([text(outs[j])]);
        let mut cand = vec![j];
        for o in others {
            if cand.len() == 100 { break; }
            if seen.insert(text(outs[o])) { cand.push(o); }
        }
        if cand.len() < 100 { continue; }
        let keys: Vec<Vec<f32>> = cand.iter().map(|&o| k2[o].clone()).collect();
        let rk = rank(&q2[j], &keys, 0);
        for k in keys_of(&cases[i]) { acc.get_mut(&k).unwrap().t2.push(rk); }
    }
    let groups: BTreeMap<String, J> = acc.into_iter().map(|(k, mut a)| (k, json!({
        "worlds": a.worlds, "with_program": a.with_program,
        "examples_to_behaviour": ranks(&mut a.t1, pool1, 10),
        "examples_to_program": ranks(&mut a.t3, pool3, 10),
        "examples_to_program_nce": if heads { json!(ranks(&mut a.nce, pool3, 10)) } else { J::Null },
        "output_vs_99": ranks(&mut a.t2, 100, 5),
    }))).collect();
    json!({
        "checkpoint": {"step": l.header.step, "rows_seen": l.header.rows_seen, "d": d.d, "params": l.vars.count_per_seed(), "data": l.header.config.data},
        "worlds": cases.len(), "sets_per_world": cases.iter().map(|c| c.sets.len()).max().unwrap_or(0),
        "no_program": cases.iter().filter(|c| c.program.is_none()).count(), "program_too_long": too_long,
        "pool": {"behaviour": pool1, "program": pool3, "training_classes": train.len()},
        "surfaces": "merged with sources: a surface world differs from its source only in wording, which the world model never sees",
        "groups": groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A world's rule: a surface is its source's, the seed is not part of it.
    #[test]
    fn rule_keys_and_overlap() {
        let k = |s: &str| rule_key(s).map(|(a, b, c)| format!("{a}|{b}|{c}"));
        assert_eq!(k("gen/affine.sur.3,2.s1000001").as_deref(), Some("affine|3,2|src"));
        assert_eq!(k("world:gen/clamp+mod.nm.5,41_8.s4").as_deref(), Some("clamp+mod|5,41_8|nm"));
        assert_eq!(k("gen/rev.src.~.s12").as_deref(), Some("rev|~|src"));
        assert_eq!(k("worlds/w02_word_box"), None);
        let rules: HashSet<_> = [rule_key("gen/affine.src.3,2.s5").unwrap()].into_iter().collect();
        let case = |id: &str| Case { id: id.into(), kind: "source".into(), fresh: None, steps: vec![], nm: false, program: None, sets: vec![], overlap: None, tags: vec![] };
        let mut cs = vec![case("gen/affine.sur.3,2.s1000001"), case("gen/affine.src.3,3.s1000002"), case("gen/affine.nm.3,2.s1000003")];
        assert_eq!(mark_overlap(&mut cs, &rules), 1);
        assert_eq!(cs.iter().map(|c| rule_group(c).unwrap()).collect::<Vec<_>>(), ["rule:overlap", "rule:fresh", "rule:fresh"]);
    }

    /// Cases from a small manifest: the kinds, the merged surfaces, the near miss's program and the
    /// example sets, alike on a second call.
    #[test]
    fn cases_from_a_manifest() {
        let p = std::env::temp_dir().join(format!("worlds_manifest_{}.tsv", std::process::id()));
        let head = "id\tfamily\tkind\tgroup\tparams\tseed\tsplit\tfresh\n";
        let body = ["gen/affine.src.3,1.s1000000\taffine\tsrc\tsource\t3,1\t1000000\theldout\ttrue", "gen/affine.sur.3,2.s1000001\taffine\tsur\tsurface\t3,2\t1000001\theldout\tfalse",
                    "gen/mod.nm.6.s1000002\tmod\tnm\tnear_miss\t6\t1000002\theldout\ttrue", "gen/affine+mod.src.3,-2_7.s1000003\taffine+mod\tsrc\tcomposition\t3,-2_7\t1000003\theldout\ttrue",
                    "gen/clamp+mod.nm.5,41_8.s1000004\tclamp+mod\tnm\tcomposition\t5,41_8\t1000004\theldout\ttrue", "gen/devowel.nm.1.s1000005\tdevowel\tnm\tnear_miss\t1\t1000005\theldout\tfalse"];
        std::fs::write(&p, format!("{head}{}\n", body.join("\n"))).unwrap();
        let pairs = HashSet::from([(Fam::Affine, Fam::Mod)]);
        let (c, refused) = cases(p.to_str().unwrap(), &pairs, None, 3, 7).unwrap();
        let (c2, _) = cases(p.to_str().unwrap(), &pairs, None, 3, 7).unwrap();
        let _ = std::fs::remove_file(&p);
        assert!(refused.is_empty());
        let kinds: Vec<&str> = c.iter().map(|x| x.kind.as_str()).collect();
        assert_eq!(kinds, ["source", "source", "near_miss", "composition_training_pair", "composition_new_pair_near_miss", "near_miss"]);
        assert_eq!(c[2].program.as_deref(), Some("(add (mod (sub h0 1) 6) 1)"));
        assert!(c[5].program.is_none());
        for (a, b) in c.iter().zip(&c2) {
            assert_eq!(a.sets.len(), 3);
            assert_eq!(format!("{:?}", a.sets), format!("{:?}", b.sets));
            let (sh, hi) = &a.sets[0];
            assert_eq!((sh.len(), hi.len()), (SHOWN, HIDDEN));
            let xs: HashSet<String> = sh.iter().chain(hi).map(|p| format!("{:?}", p.0)).collect();
            assert_eq!(xs.len(), SHOWN + HIDDEN, "distinct inputs");
        }
        // the near miss: x = 6 gives 6, where the source gives 0
        assert!(c[2].sets.iter().flat_map(|s| s.0.iter().chain(&s.1)).all(|(x, y)| match (&x[0], y) { (Val::Int(x), Val::Int(y)) => *y == (x - 1).rem_euclid(6) + 1, _ => false }));
    }
}
