//! The M2 harness and its worlds (phase 4, piece A): a port of `m2_harness.py` (start, probe,
//! test, answer with discover.py's scoring) and of every world in the reference's `worlds/` (11)
//! and `m2_devworlds/` (46) (m2v2 commit 8d905d46).
//!
//! The world text constants come from `worlds_gen.rs`, generated from the Python modules by
//! scripts/rustdisc/gen_worlds.py (with the sha256 of each world file's bytes); validate,
//! respond, truth and goal_ok are written here by hand. Validation messages are the Python ones
//! character for character (learn_refusal and refine_from_message parse them). The session id
//! carries a UTC timestamp (Python uses local time); it is not compared.
//!
//! Values cross the harness as `json.loads(json.dumps(x))` (tuples become lists, dict keys
//! strings), as in Python. A value json.dumps cannot write (a dict with a tuple key) panics here;
//! Python raises TypeError out of `probe`. Solver inputs are JSON values, so it cannot occur.

use super::lit::Lit;
use super::percept::{dumps, loads, py_eq};
use super::pyrt::{float_repr, fsum_opt};
use sha2::{Digest, Sha256};

pub enum VKind {
    /// INT_V of make_devworlds.py: lo, hi
    Int(i64, i64),
    /// LIST_V: nlo, nhi, lo, hi
    List(i64, i64, i64, i64),
    /// WORD_V: nlo, nhi
    Word(i64, i64),
    /// a hand-written world (worlds/)
    Own,
}

pub struct WorldDef {
    /// "worlds/<stem>" or "m2_devworlds/<stem>"
    pub id: &'static str,
    pub title: &'static str,
    pub level: i64,
    pub brief: &'static str,
    pub probe_help: &'static str,
    pub budget: i64,
    pub answer: &'static str,
    /// TESTS as JSON
    pub tests: &'static str,
    pub goal: Option<&'static str>,
    pub noisy: bool,
    pub has_truth: bool,
    pub sha256: &'static str,
    pub v: VKind,
}

include!("worlds_gen.rs");

pub fn world(id: &str) -> Option<&'static WorldDef> { WORLDS.iter().find(|w| w.id == id) }

/// An exception raised by a world function: ValueError (its message) or another type.
#[derive(Clone, Debug, PartialEq)]
pub enum WErr {
    Value(String),
    Other(&'static str, String),
}

type WR<T> = Result<T, WErr>;

fn idx_err() -> WErr { WErr::Other("IndexError", "string index out of range".into()) }

// ============================================================================================ Python str helpers
fn is_title(c: char) -> bool {
    matches!(c as u32, 0x1c5 | 0x1c8 | 0x1cb | 0x1f2 | 0x1f88..=0x1f8f | 0x1f98..=0x1f9f | 0x1fa8..=0x1faf | 0x1fbc | 0x1fcc | 0x1ffc)
}
/// `str.isalpha()` (approximated by Unicode Alphabetic minus Nl; exact on ASCII and Latin-1).
fn isalpha(s: &str) -> bool { !s.is_empty() && s.chars().all(|c| c.is_alphabetic() && !c.is_numeric()) }
/// `str.islower()`.
fn islower(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_uppercase() || is_title(c) {
            return false;
        }
        if c.is_lowercase() {
            cased = true;
        }
    }
    cased
}
fn first(s: &str) -> WR<char> { s.chars().next().ok_or_else(idx_err) }
fn last(s: &str) -> WR<char> { s.chars().last().ok_or_else(idx_err) }
fn tail(s: &str) -> String { s.chars().skip(1).collect() }
fn rev(s: &str) -> String { s.chars().rev().collect() }
fn vowel(c: char) -> bool { "aeiou".contains(c) }
fn int(x: &Lit) -> i64 {
    match x {
        Lit::Int(i) => *i,
        Lit::Bool(b) => *b as i64,
        _ => unreachable!("validated int"),
    }
}
fn ints(x: &Lit) -> Vec<i64> { x.items().unwrap().iter().map(int).collect() }
fn s(x: &Lit) -> &str { x.as_str().unwrap() }
fn li(v: Vec<i64>) -> Lit { Lit::List(v.into_iter().map(Lit::Int).collect()) }
fn st(v: String) -> Lit { Lit::Str(v) }

// ============================================================================================ development helpers
fn tri(x: i64, k: i64) -> i64 { if x.rem_euclid(3) == 0 { x.div_euclid(3) } else { x + k } }
fn toll(x: i64, t: i64, k: i64) -> i64 { if x <= t { 2 * x } else { x + k } }
fn pig(w: &str, vs: &str) -> WR<String> {
    Ok(if vowel(first(w)?) { format!("{w}{vs}") } else { format!("{}{}ay", tail(w), first(w)?) })
}
fn echo(w: &str, a: &str, b: &str) -> WR<String> {
    Ok(if vowel(last(w)?) { format!("{w}{a}") } else { format!("{w}{}{b}", last(w)?) })
}
fn dsum(x: i64) -> i64 { x.unsigned_abs().to_string().chars().map(|c| c as i64 - '0' as i64).sum() }
fn dtax(x: i64, k: i64) -> i64 { x - k * dsum(x) }
fn qr(x: i64, k: i64) -> i64 { x.rem_euclid(k) * x.div_euclid(k) }

fn dev_respond(stem: &str, x: &Lit) -> WR<Lit> {
    let count = |mut x: i64, cond: &dyn Fn(i64) -> bool, step: &dyn Fn(i64) -> i64| {
        let mut n = 0;
        while cond(x) {
            x = step(x);
            n += 1;
        }
        n
    };
    Ok(match stem {
        "f1_s1" => Lit::Int(tri(int(x), 4)),
        "f1_s2" => Lit::Int(tri(int(x), 2)),
        "f1_n1" => li(ints(x).iter().map(|&v| tri(v, 4)).collect()),
        "f1_n2" => Lit::Int(tri(tri(int(x), 4), 4)),
        "f1_n3" => Lit::Int(ints(x).iter().map(|&v| tri(v, 4)).sum()),
        "f1_m1" => li(ints(x).iter().map(|&v| if v.rem_euclid(4) == 0 { v.div_euclid(4) } else { v + 4 }).collect()),
        "f1_m2" => {
            let f = |v: i64| if v.rem_euclid(3) == 0 { v.div_euclid(3) } else { 2 * v };
            Lit::Int(f(f(int(x))))
        }
        "f3_s2" => Lit::Int(toll(int(x), 20, 20)),
        "f3_n1" => li(ints(x).iter().map(|&v| toll(v, 37, 37)).collect()),
        "f3_n2" => Lit::Int(count(int(x), &|x| x <= 100, &|x| toll(x, 20, 20))),
        "f3_n3" => Lit::Int(ints(x).iter().map(|&v| toll(v, 37, 37)).sum()),
        "f3_m1" => li(ints(x).iter().map(|&v| if v <= 20 { 3 * v } else { v + 20 }).collect()),
        "f3_m2" => Lit::Int(count(int(x), &|x| x <= 100, &|x| if x <= 20 { 2 * x + 1 } else { x + 20 })),
        "f2_s2" => st(pig(s(x), "yay")?),
        "f2_n1" => st(pig(&rev(s(x)), "way")?),
        "f2_n2" => st(pig(&pig(s(x), "way")?, "way")?),
        "f2_n3" => st(pig(s(x), "way")?.to_uppercase()),
        "f2_m1" => st(format!("{}{}ay", tail(s(x)), first(s(x))?)),
        "f2_m2" => st(format!("{}{}", s(x), if vowel(first(s(x))?) { "way" } else { "ay" })),
        "f4_s1" => st(echo(s(x), "n", "o")?),
        "f4_s2" => st(echo(s(x), "m", "e")?),
        "f4_n1" => st(echo(&echo(s(x), "n", "o")?, "n", "o")?),
        "f4_n2" => st(echo(&rev(s(x)), "n", "o")?),
        "f4_n3" => st(echo(&tail(s(x)), "n", "o")?),
        "f4_m1" => {
            let w = s(x);
            st(if vowel(first(w)?) { format!("{w}n") } else { format!("{w}{}o", first(w)?) })
        }
        "f4_m2" => {
            let f = |w: &str| -> WR<String> { Ok(if vowel(last(w)?) { format!("{w}n") } else { format!("{w}o") }) };
            st(f(&f(s(x))?)?)
        }
        "f6_s1" => Lit::Int(dtax(int(x), 2)),
        "f6_s2" => Lit::Int(dtax(int(x), 3)),
        "f6_n1" => li(ints(x).iter().map(|&v| dtax(v, 2)).collect()),
        "f6_n2" => Lit::Int(count(int(x), &|x| x >= 10, &|x| dtax(x, 2))),
        "f6_n3" => Lit::Int(ints(x).iter().map(|&v| dtax(v, 3)).sum()),
        "f6_m1" => li(ints(x).iter().map(|&v| v - 2 * v.rem_euclid(10)).collect()),
        "f6_m2" => Lit::Int(count(int(x), &|x| x >= 10, &|x| x - dsum(x) - 1)),
        "f7_s1" => Lit::Int(qr(int(x), 10)),
        "f7_s2" => Lit::Int(qr(int(x), 7)),
        "f7_n1" => li(ints(x).iter().map(|&v| qr(v, 10)).collect()),
        "f7_n2" => Lit::Int(count(int(x), &|x| x >= 10, &|x| qr(x, 10))),
        "f7_n3" => Lit::Int(ints(x).iter().map(|&v| qr(v, 7)).sum()),
        "f7_m1" => li(ints(x).iter().map(|&v| v.rem_euclid(10) + v.div_euclid(10)).collect()),
        "f7_m2" => Lit::Int(ints(x).iter().map(|&v| v.rem_euclid(7) + v.div_euclid(7)).sum()),
        "f5_s2" => Lit::Int(5 * int(x) + 1),
        "f5_n1" => li(ints(x).iter().map(|&v| 3 * v - 2).collect()),
        "f5_n2" => Lit::Int(ints(x).iter().map(|&v| 3 * v - 2).sum()),
        "f5_n3" => {
            let x = int(x);
            if x <= 1 { Lit::Int(0) } else { Lit::Int(count(x, &|x| x <= 500, &|x| 3 * x - 2)) }
        }
        "f5_m1" => li(ints(x).iter().map(|&v| v * v - 2).collect()),
        "f5_m2" => li(ints(x).iter().map(|&v| if v.rem_euclid(2) == 0 { 3 * v - 2 } else { v }).collect()),
        other => panic!("no respond for development world {other}"),
    })
}

// ============================================================================================ worlds/
const A1_DIGITS: [&str; 6] = ["zu", "ka", "ri", "mo", "te", "lan"];

fn a1_number(tok: &str) -> Option<i128> {
    let parts: Vec<&str> = tok.split('-').collect();
    if parts.iter().any(|p| !A1_DIGITS.contains(p)) {
        return None;
    }
    let mut v: i128 = 0;
    for p in parts {
        v = v * 6 + A1_DIGITS.iter().position(|d| *d == p).unwrap() as i128;
    }
    Some(v)
}

fn a1_say(v: i128) -> String {
    if v < 0 {
        return format!("nem {}", a1_say(-v));
    }
    let mut ds = Vec::new();
    let mut v = v;
    loop {
        ds.push(A1_DIGITS[v.rem_euclid(6) as usize]);
        v = v.div_euclid(6);
        if v == 0 {
            break;
        }
    }
    ds.reverse();
    ds.join("-")
}

fn a1_value(x: &str) -> Option<i128> {
    let t = super::percept::split_ws(x);
    if t.len() == 1 {
        return a1_number(&t[0]);
    }
    if t.len() == 3 && ["vek", "dro", "sul"].contains(&t[1].as_str()) {
        if let (Some(a), Some(b)) = (a1_number(&t[0]), a1_number(&t[2])) {
            return Some(match t[1].as_str() {
                "vek" => a + b,
                "dro" => a * b,
                _ => a - b,
            });
        }
    }
    None
}

const A2_OWNERS: [(&str, &str); 3] = [("my", "sa"), ("your", "wo"), ("that one's", "ki")];
const A2_ITEMS: [(&str, &str); 5] = [("head", "dhul"), ("hand", "pema"), ("eye", "ri"), ("foot", "tonk"), ("stone", "ok")];
const A2_PLURAL: [(&str, &str); 5] = [("head", "heads"), ("hand", "hands"), ("eye", "eyes"), ("foot", "feet"), ("stone", "stones")];

fn a2_word(owner: &str, item: &str, two: bool) -> String {
    let p = A2_OWNERS.iter().find(|(o, _)| *o == owner).unwrap().1;
    let s = A2_ITEMS.iter().find(|(i, _)| *i == item).unwrap().1;
    let mut w = if vowel(s.chars().next().unwrap()) { format!("{}-{s}", &p[..1]) } else { format!("{p}-{s}") };
    if two {
        w.push_str(if vowel(s.chars().last().unwrap()) { "-n" } else { "-en" });
    }
    w
}

fn a2_all_words() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (o, _) in A2_OWNERS {
        for (i, _) in A2_ITEMS {
            for two in [false, true] {
                let pl = A2_PLURAL.iter().find(|(a, _)| *a == i).unwrap().1;
                let v = if two { format!("{o} two {pl}") } else { format!("{o} {i}") };
                let k = a2_word(o, i, two);
                match out.iter_mut().find(|(a, _)| *a == k) {
                    Some(slot) => slot.1 = v,
                    None => out.push((k, v)),
                }
            }
        }
    }
    out
}

fn a2_parse_thing(t: &str) -> Option<(&'static str, &'static str, bool)> {
    let mut owners: Vec<&'static str> = A2_OWNERS.iter().map(|(o, _)| *o).collect();
    owners.sort_by_key(|o| std::cmp::Reverse(o.chars().count()));
    // sorted(key=len, reverse=True) keeps the original order of ties; no two owners tie in length
    for o in owners {
        let pre = format!("{o} ");
        if let Some(rest) = t.strip_prefix(&pre) {
            if rest.starts_with("two ") {
                for (i, pl) in A2_PLURAL {
                    if rest == format!("two {pl}") {
                        return Some((o, i, true));
                    }
                }
            } else if let Some((i, _)) = A2_ITEMS.iter().find(|(i, _)| *i == rest) {
                return Some((o, i, false));
            }
        }
    }
    None
}

fn dict_get<'a>(x: &'a Lit, k: &str) -> Option<&'a Lit> {
    match x {
        Lit::Dict(d) => d.iter().rev().find(|(a, _)| matches!(a, Lit::Str(s) if s == k)).map(|(_, v)| v),
        _ => None,
    }
}

fn lamps3(x: &str) -> Vec<Lit> {
    let (mut l, mut m, mut r) = (false, false, false);
    let mut out = Vec::new();
    for b in x.chars() {
        if b == 'A' {
            l = !l;
        } else if b == 'B' {
            m = !m;
            if l {
                r = !r;
            }
        } else {
            std::mem::swap(&mut l, &mut r);
        }
        out.push(Lit::Str([l, m, r].iter().map(|v| if *v { '1' } else { '0' }).collect()));
    }
    out
}

fn counter(x: &str) -> Vec<Lit> {
    let mut v: i64 = 1;
    let mut out = Vec::new();
    for b in x.chars() {
        if b == 'D' {
            v *= 2;
        } else if b == 'S' {
            v -= 3;
        } else {
            let r: i64 = rev(&v.unsigned_abs().to_string()).parse().unwrap();
            v = if v < 0 { -r } else { r };
        }
        out.push(Lit::Int(v));
    }
    out
}

fn lamps2(x: &str) -> Vec<Lit> {
    let (mut left, mut right) = (false, false);
    let mut out = Vec::new();
    for b in x.chars() {
        if b == 'A' {
            left = !left;
        } else if left {
            right = !right;
        } else {
            left = !left;
        }
        out.push(Lit::Str(format!("{}/{}", if left { "on" } else { "off" }, if right { "on" } else { "off" })));
    }
    out
}

fn noisy_off(x: i64, k: i64) -> i64 {
    let d = Sha256::digest(format!("noisy|{x}|{k}").as_bytes());
    let m = d.iter().fold(0u32, |r, b| (r * 256 + *b as u32) % 10);
    [0, 0, 0, 0, 0, 0, 1, -1, 2, -2][m as usize]
}

fn int_range(x: &Lit, lo: i64, hi: i64) -> bool { matches!(x, Lit::Int(v) if lo <= *v && *v <= hi) }

fn press_ok(x: &Lit, n: usize, set: &str) -> bool {
    matches!(x, Lit::Str(s) if (1..=n).contains(&s.chars().count()) && s.chars().all(|c| set.contains(c)))
}

// ============================================================================================ world functions
/// `w.validate(x)`.
pub fn validate(w: &WorldDef, x: &Lit) -> WR<()> {
    let bad = |m: &str| Err(WErr::Value(m.to_string()));
    match w.v {
        VKind::Int(lo, hi) => if int_range(x, lo, hi) { Ok(()) } else { bad(&format!("a whole number from {lo} to {hi}")) },
        VKind::List(nlo, nhi, lo, hi) => match x {
            Lit::List(v) if nlo <= v.len() as i64 && v.len() as i64 <= nhi && v.iter().all(|e| int_range(e, lo, hi)) => Ok(()),
            _ => bad(&format!("a list of {nlo} to {nhi} whole numbers from {lo} to {hi}")),
        },
        VKind::Word(nlo, nhi) => match x {
            Lit::Str(s) if nlo <= s.chars().count() as i64 && s.chars().count() as i64 <= nhi && isalpha(s) && islower(s) => Ok(()),
            _ => bad(&format!("one lowercase word of letters a-z, {nlo} to {nhi} letters")),
        },
        VKind::Own => match w.id.rsplit('/').next().unwrap() {
            "a1_alien_calculator" => match x {
                Lit::Str(s) if (1..=40).contains(&s.chars().count()) => Ok(()),
                _ => bad("a phrase of up to 40 characters"),
            },
            "a2_alien_words" => {
                let ok1 = match x {
                    Lit::Dict(d) => d.len() == 1 && d.iter().any(|(k, _)| matches!(k, Lit::Str(s) if s == "say" || s == "ask")) && matches!(d[0].1, Lit::Str(_)),
                    _ => false,
                };
                if !ok1 {
                    return bad("a JSON object {\"say\": \"<alien word>\"} or {\"ask\": \"<thing>\"}");
                }
                if let Some(a) = dict_get(x, "ask") {
                    if a2_parse_thing(a.as_str().unwrap()).is_none() {
                        return bad("a thing written as owner (my, your, that one's) and an item, e.g. \"your two hands\"");
                    }
                }
                Ok(())
            }
            "h01_threshold" => if int_range(x, 0, 100) { Ok(()) } else { bad("a whole number from 0 to 100") },
            "h02_alien_process" => if int_range(x, 1, 60) { Ok(()) } else { bad("a whole number from 1 to 60") },
            "h03_three_lamps" => if press_ok(x, 10, "ABC") { Ok(()) } else { bad("a string of 1 to 10 presses using A, B and C") },
            "h04_noisy" => if int_range(x, -50, 50) { Ok(()) } else { bad("a whole number from -50 to 50") },
            "h05_counter_goal" => if press_ok(x, 12, "DSR") { Ok(()) } else { bad("a string of 1 to 12 presses using D, S and R") },
            "h06_vending" => match x {
                Lit::List(v) if (1..=10).contains(&v.len()) && v.iter().all(|c| matches!(c, Lit::Int(1 | 2 | 5))) => Ok(()),
                _ => bad("a list of 1 to 10 coins, each 1, 2 or 5"),
            },
            "w01_number_box" => if int_range(x, -100, 100) { Ok(()) } else { bad("a whole number from -100 to 100") },
            "w02_word_box" => match x {
                Lit::Str(s) if (1..=12).contains(&s.chars().count()) && s.is_ascii() && isalpha(s) && islower(s) => Ok(()),
                _ => bad("a lowercase word of letters a-z, 1 to 12 letters"),
            },
            "w03_two_lamps" => if press_ok(x, 8, "AB") { Ok(()) } else { bad("a string of 1 to 8 presses using A and B") },
            other => panic!("no validate for world {other}"),
        },
    }
}

/// `w.respond(x)` (or `respond(x, k)` for a noisy world).
pub fn respond(w: &WorldDef, x: &Lit, k: i64) -> WR<Lit> {
    let (dir, stem) = w.id.split_once('/').unwrap();
    if dir == "m2_devworlds" {
        return dev_respond(stem, x);
    }
    Ok(match stem {
        "a1_alien_calculator" => st(match a1_value(s(x)) {
            None => "?".into(),
            Some(v) => a1_say(v),
        }),
        "a2_alien_words" => {
            if let Some(say) = dict_get(x, "say") {
                let all = a2_all_words();
                st(all.iter().find(|(a, _)| a == s(say)).map_or("nothing".into(), |(_, v)| v.clone()))
            } else {
                let (o, i, two) = a2_parse_thing(s(dict_get(x, "ask").unwrap())).unwrap();
                st(a2_word(o, i, two))
            }
        }
        "h01_threshold" => {
            let x = int(x);
            Lit::Int(if x <= 37 { 2 * x } else { x + 37 })
        }
        "h02_alien_process" => {
            let mut x = int(x);
            let mut n = 0;
            while x >= 5 {
                x = if x.rem_euclid(2) == 0 { x.div_euclid(2) } else { x + 3 };
                n += 1;
            }
            Lit::Int(n)
        }
        "h03_three_lamps" => Lit::List(lamps3(s(x))),
        "h04_noisy" => Lit::Int(5 * int(x) + 3 + noisy_off(int(x), k)),
        "h05_counter_goal" => Lit::List(counter(s(x))),
        "h06_vending" => {
            let (mut credit, mut prev, mut out) = (0i64, None::<i64>, Vec::new());
            for c in ints(x) {
                credit += if c == 5 && prev == Some(2) { 6 } else { c };
                if credit >= 7 {
                    credit -= 7;
                    out.push(st("candy".into()));
                } else {
                    out.push(st("wait".into()));
                }
                prev = Some(c);
            }
            Lit::List(out)
        }
        "w01_number_box" => Lit::Int(3 * int(x) - 2),
        "w02_word_box" => {
            let x = s(x);
            st(if vowel(first(x)?) { format!("{x}way") } else { format!("{}{}ay", tail(x), first(x)?) })
        }
        "w03_two_lamps" => Lit::List(lamps2(s(x))),
        other => panic!("no respond for world {other}"),
    })
}

/// `w.truth(x)` where the world has one (h04), else None.
pub fn truth_fn(w: &WorldDef, x: &Lit) -> Option<WR<Lit>> {
    if !w.has_truth {
        return None;
    }
    assert_eq!(w.id, "worlds/h04_noisy");
    Some(Ok(Lit::Int(5 * int(x) + 3)))
}

/// `w.truth(x) if hasattr(w, "truth") else w.respond(x)`.
pub fn truth(w: &WorldDef, x: &Lit) -> WR<Lit> { truth_fn(w, x).unwrap_or_else(|| respond(w, x, 0)) }

/// `w.goal_ok(x, out)` (worlds with a GOAL).
pub fn goal_ok(w: &WorldDef, x: &Lit, out: &Lit) -> WR<bool> {
    let last_is = |v: Lit| -> WR<bool> {
        let l = out.items().ok_or_else(|| WErr::Other("TypeError", "not subscriptable".into()))?;
        Ok(py_eq(l.last().ok_or_else(|| WErr::Other("IndexError", "list index out of range".into()))?, &v))
    };
    let len = || x.as_str().map_or(0, |s| s.chars().count());
    match w.id {
        "worlds/a1_alien_calculator" => Ok(a1_value(s(x)) == Some(100)),
        "worlds/h03_three_lamps" => Ok(len() <= 2 && last_is(st("001".into()))?),
        "worlds/h05_counter_goal" => Ok(len() <= 10 && last_is(Lit::Int(91))?),
        "worlds/w03_two_lamps" => Ok(len() <= 4 && last_is(st("on/on".into()))?),
        other => panic!("no goal_ok for world {other}"),
    }
}

// ============================================================================================ the harness
pub struct Info {
    pub sid: String,
    pub title: String,
    pub brief: String,
    pub probe_help: String,
    pub budget: i64,
    pub has_goal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Probe {
    Ok(Lit),
    Invalid(String),
    Budget(String),
    Error(String),
}

impl Probe {
    /// The tag Python returns as r[0].
    pub fn tag(&self) -> &'static str {
        match self {
            Probe::Ok(_) => "ok",
            Probe::Invalid(_) => "invalid",
            Probe::Budget(_) => "budget",
            Probe::Error(_) => "error",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AnswerResult {
    pub theory: String,
    pub predictions: Vec<Lit>,
    pub correct: Vec<bool>,
    pub prediction_score: String,
    pub probes_used: usize,
    pub confidence: Vec<f64>,
    pub brier: f64,
    /// (claimed goal or None, reached) where the world has a GOAL
    pub goal: Option<(Lit, bool)>,
    pub goal_error: Option<String>,
    /// discover.py's answer text
    pub text: String,
}

/// `json.loads(json.dumps(x))`.
pub fn normalise(x: &Lit) -> Lit {
    let d = dumps(x).unwrap_or_else(|e| panic!("json.dumps raised {}: {}", e.ty, e.msg));
    loads(&d).unwrap()
}

fn jd(x: &Lit) -> String { dumps(x).unwrap() }

/// `round(x, 4)` for a float (correctly rounded, ties to even on the exact value, as Python's).
pub fn round4(x: f64) -> f64 { format!("{x:.4}").parse().unwrap() }

/// A path component that marks a blind or test path in development: `runs`, or any folder whose
/// name starts with `worlds_` (every blind, hard and test world folder; the development worlds
/// live in `worlds` and `m2_devworlds`, which do not match).
pub fn blind_component(p: &str) -> bool {
    p == "runs" || p.starts_with("worlds_")
}

pub struct Harness {
    pub allow_blind: bool,
    pub w: Option<&'static WorldDef>,
    pub path: String,
    pub sid: String,
    pub world_sha256: String,
    pub budget: i64,
    probes: Vec<(Lit, Lit)>,
    phase: &'static str,
    pub result: Option<AnswerResult>,
}

impl Default for Harness {
    fn default() -> Self { Harness::new(false) }
}

fn abspath(p: &str) -> String {
    let full = if p.starts_with('/') { p.to_string() } else { format!("{}/{p}", std::env::current_dir().unwrap().display()) };
    let mut parts: Vec<&str> = Vec::new();
    for c in full.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            c => parts.push(c),
        }
    }
    format!("/{}", parts.join("/"))
}

fn utc_stamp() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let (days, sod) = (t.div_euclid(86400), t.rem_euclid(86400));
    // civil from days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{y:04}{m:02}{d:02}-{:02}{:02}{:02}", sod / 3600, sod % 3600 / 60, sod % 60)
}

impl Harness {
    pub fn new(allow_blind: bool) -> Harness {
        Harness { allow_blind, w: None, path: String::new(), sid: String::new(), world_sha256: String::new(), budget: 0, probes: vec![], phase: "none", result: None }
    }

    /// `start(world, solver)`: the world by its path (".../worlds/<stem>.py" or
    /// ".../m2_devworlds/<stem>.py"); Err where Python exits (a blind path) or fails to load.
    pub fn start(&mut self, path: &str) -> Result<Info, String> {
        let path = abspath(path);
        if !self.allow_blind && path.split('/').any(blind_component) {
            return Err(format!("refusing a blind or test path in development: {path}"));
        }
        let parts: Vec<&str> = path.split('/').collect();
        let n = parts.len();
        let stem = parts[n - 1].strip_suffix(".py").unwrap_or(parts[n - 1]);
        let id = format!("{}/{stem}", parts[n.saturating_sub(2)]);
        let w = world(&id).ok_or_else(|| format!("no world {id} ({path})"))?;
        self.w = Some(w);
        self.path = path.clone();
        self.sid = format!("{}-{stem}", utc_stamp());
        self.world_sha256 = w.sha256.to_string();
        self.budget = w.budget;
        self.probes.clear();
        self.phase = "probing";
        self.result = None;
        Ok(Info {
            sid: self.sid.clone(),
            title: w.title.into(),
            brief: w.brief.into(),
            probe_help: w.probe_help.into(),
            budget: w.budget,
            has_goal: w.goal.is_some_and(|g| !g.is_empty()),
        })
    }

    pub fn world(&self) -> &'static WorldDef { self.w.expect("harness not started") }

    pub fn probe(&mut self, x: &Lit) -> Probe {
        let w = self.world();
        if self.phase != "probing" {
            return Probe::Error("probing is closed for this session (test was called)".into());
        }
        if self.probes.len() as i64 >= self.budget {
            return Probe::Budget("budget used up; call test".into());
        }
        let x = normalise(x);
        match validate(w, &x) {
            Err(WErr::Value(m)) => return Probe::Invalid(m),
            Err(WErr::Other(t, m)) => return Probe::Invalid(format!("world raised an error: {t}: {m}")),
            Ok(()) => {}
        }
        let k = if w.noisy { self.probes.iter().filter(|(p, _)| py_eq(p, &x)).count() as i64 } else { 0 };
        let y = match respond(w, &x, k) {
            Ok(y) => y,
            Err(WErr::Value(m)) => return Probe::Invalid(format!("world raised an error: ValueError: {m}")),
            Err(WErr::Other(t, m)) => return Probe::Invalid(format!("world raised an error: {t}: {m}")),
        };
        let y = normalise(&y);
        self.probes.push((x, y.clone()));
        Probe::Ok(y)
    }

    /// The test inputs and the goal text.
    pub fn test(&mut self) -> (Vec<Lit>, Option<Lit>) {
        self.phase = "testing";
        let w = self.world();
        let t = loads(w.tests).unwrap();
        (t.items().unwrap().iter().map(normalise).collect(), w.goal.map(|g| Lit::Str(g.into())))
    }

    /// discover.py's scoring (the full result is also kept in `self.result`).
    pub fn answer(&mut self, theory: &str, preds: &[Lit], conf: &[f64], goal: Option<&Lit>) -> AnswerResult {
        let w = self.world();
        let tests = loads(w.tests).unwrap();
        let tests = tests.items().unwrap().to_vec();
        let truth_v: Vec<Lit> = tests.iter().map(|x| normalise(&truth(w, x).unwrap_or_else(|e| panic!("truth raised {e:?}")))).collect();
        let preds = normalise(&Lit::List(preds.to_vec())).items().unwrap().to_vec();
        let hits: Vec<bool> = preds.iter().zip(&truth_v).map(|(p, t)| py_eq(p, t)).collect();
        let nh = hits.iter().filter(|h| **h).count();
        let score = format!("{nh}/{}", hits.len());
        let probes_used = self.probes.len();
        let sq: Vec<f64> = conf.iter().zip(&hits).map(|(c, h)| (c - if *h { 1.0 } else { 0.0 }).powf(2.0)).collect();
        let brier = round4(fsum_opt(sq).unwrap_or(0.0) / hits.len().max(1) as f64);
        let mut goal_res = None;
        let mut goal_error = None;
        if w.goal.is_some_and(|g| !g.is_empty()) {
            match goal {
                None => goal_res = Some((Lit::None, false)),
                Some(g) => {
                    let g = normalise(g);
                    let r = validate(w, &g).and_then(|_| {
                        let out = truth(w, &g)?;
                        goal_ok(w, &g, &out)
                    });
                    let ok = match r {
                        Ok(b) => b,
                        Err(WErr::Value(m)) => {
                            goal_error = Some(m);
                            false
                        }
                        Err(WErr::Other(t, m)) => {
                            goal_error = Some(format!("{t}: {m}"));
                            false
                        }
                    };
                    goal_res = Some((g, ok));
                }
            }
        }
        self.phase = "answered";
        let mut lines = vec![format!(
            "predictions: {score} correct  ({probes_used} probes used); Brier score {} (0 is perfect calibration)",
            float_repr(brier)
        )];
        for (i, ((x, p), ok)) in tests.iter().zip(&preds).zip(&hits).enumerate() {
            lines.push(format!("  {}. {}: predicted {}  {}", i + 1, jd(x), jd(p), if *ok { "ok" } else { "WRONG" }));
        }
        if let Some((g, ok)) = &goal_res {
            lines.push(format!("goal: {} with {}", if *ok { "REACHED" } else { "not reached" }, jd(g)));
        }
        let res = AnswerResult {
            theory: theory.to_string(),
            predictions: preds,
            correct: hits,
            prediction_score: score,
            probes_used,
            confidence: conf.to_vec(),
            brier,
            goal: goal_res,
            goal_error,
            text: lines.join("\n") + "\n",
        };
        self.result = Some(res.clone());
        res
    }

    /// The received evidence (input, output) in probe order.
    pub fn probes(&self) -> Vec<(Lit, Lit)> { self.probes.clone() }
}

#[cfg(test)]
mod blind_guard_tests {
    use super::*;

    /// Every blind, hard and test folder, and `runs`, is refused in development; the development
    /// folders are not (the guard needs no folder's exact name).
    #[test]
    fn the_guard_refuses_every_worlds_prefixed_folder_and_runs() {
        for f in ["worlds_blind", "worlds_hard", "worlds_d1", "worlds_dev", "worlds_x", "worlds_", "runs"] {
            assert!(blind_component(f), "{f}");
            let e = Harness::new(false).start(&format!("/r/{f}/w01.py")).err().unwrap();
            assert!(e.starts_with("refusing a blind or test path"), "{f}: {e}");
            let e = Harness::new(false).start(&format!("/r/{f}/sub/w01.py")).err().unwrap();
            assert!(e.starts_with("refusing a blind or test path"), "{f}: {e}");
        }
        for f in ["worlds", "m2_devworlds", "my_worlds", "worldsx", "run"] {
            assert!(!blind_component(f), "{f}");
        }
        // With blind paths allowed the guard does not apply (the world is then looked up).
        let e = Harness::new(true).start("/r/worlds_blind/w01.py").err().unwrap();
        assert!(!e.starts_with("refusing"), "{e}");
    }
}
