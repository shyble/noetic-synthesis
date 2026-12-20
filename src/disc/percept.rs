//! Perception for the M2 solver (phase 4, piece A): a port of the Python reference
//! `noetic_v1_perceive.py` in full (text readers, every schema class, `infer_schema`,
//! `free_validate`, `learn_refusal`, `refine_from_message`) and, from `poc_dm_solve.py`,
//! `TemplateSchema`, `perceive`, `candidate_inputs`, `make_pool`, `_ok` and `replay_probes`; from
//! `m2_solve.py`, `literal_examples` (m2v2 commit 8d905d46).
//!
//! Exactness notes (the audit list is in the design notes):
//! - regular expressions run on `pyre`, a backtracking engine with sre's semantics; character
//!   tests that are plain string operations in Python (`str.split`, `in`, `replace`) are written
//!   directly;
//! - the sets whose iteration order reaches an output (`StrSchema.candidates`, `ListSchema`,
//!   `DictSchema` and `RecordSchema` candidates, the `chars` and `invalid` sets shown in field
//!   reprs, the difference iterated by `StrSchema.widen`) are `pyrt::PySet` tables with
//!   CPython's str hashes under PYTHONHASHSEED=0 and CPython's union, intersection and difference
//!   algorithms; sets used only for membership are plain Rust sets;
//! - a Python exception raised inside a function is an `Err(PyErr)` carrying the exception type
//!   and message, raised at the same point (after the same random draws) so callers' `except`
//!   paths and log lines are reproduced;
//! - JSON follows CPython's `json` module (the C scanner for `raw_decode`, the C encoder for
//!   `dumps`, `sort_keys` raising on keys that do not compare). Floats and ints outside i64 are not
//!   representable in `Lit`; meeting one panics (none occurs in the worlds in scope).

pub mod pyre;

use super::lit::{write_str_repr, Lit};
use super::pyrt::{int_hash, str_eq, str_hash, tuple_hash, PySet, Random};
use super::worlds::{Harness, Info, Probe};
use pyre::Re;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

// ============================================================================================ errors
/// A Python exception: its type name and `str(e)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PyErr {
    pub ty: &'static str,
    pub msg: String,
}

impl PyErr {
    pub fn new(ty: &'static str, msg: &str) -> PyErr { PyErr { ty, msg: msg.to_string() } }
    pub fn index() -> PyErr { PyErr::new("IndexError", "list index out of range") }
    pub fn choice() -> PyErr { PyErr::new("IndexError", "Cannot choose from an empty sequence") }
    pub fn randrange(a: i64, b: i64) -> PyErr { PyErr::new("ValueError", &format!("empty range in randrange({a}, {b})")) }
}

pub type R<T> = Result<T, PyErr>;

fn randint(rng: &mut Random, a: i64, b: i64) -> R<i64> { rng.randint(a, b).ok_or_else(|| PyErr::randrange(a, b + 1)) }
fn choice<'a, T>(rng: &mut Random, v: &'a [T]) -> R<&'a T> { rng.choice(v).ok_or_else(PyErr::choice) }

// ============================================================================================ Python values
pub fn type_name(v: &Lit) -> &'static str {
    match v {
        Lit::None => "NoneType",
        Lit::Bool(_) => "bool",
        Lit::Int(_) => "int",
        Lit::Str(_) => "str",
        Lit::Tuple(_) => "tuple",
        Lit::List(_) => "list",
        Lit::Dict(_) => "dict",
    }
}

fn num(v: &Lit) -> Option<i64> {
    match v {
        Lit::Int(i) => Some(*i),
        Lit::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

fn is_int(v: &Lit) -> bool { matches!(v, Lit::Int(_)) }
/// `isinstance(v, int)` (bools included).
fn is_intb(v: &Lit) -> bool { matches!(v, Lit::Int(_) | Lit::Bool(_)) }

/// Python `==` (1 == True, a list never equals a tuple, dicts as mappings).
pub fn py_eq(a: &Lit, b: &Lit) -> bool {
    match (a, b) {
        (Lit::None, Lit::None) => true,
        (Lit::Str(x), Lit::Str(y)) => x == y,
        (Lit::List(x), Lit::List(y)) | (Lit::Tuple(x), Lit::Tuple(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Lit::Dict(x), Lit::Dict(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.iter().any(|(k2, v2)| py_eq(k, k2) && py_eq(v, v2)))
        }
        _ => match (num(a), num(b)) {
            (Some(p), Some(q)) => p == q,
            _ => false,
        },
    }
}

/// `x in v` for a list.
pub fn py_in(v: &[Lit], x: &Lit) -> bool { v.iter().any(|e| py_eq(e, x)) }

/// `hash(v)` (TypeError for a list or dict).
pub fn py_hash(v: &Lit) -> R<i64> {
    Ok(match v {
        Lit::None => 4238894112,
        Lit::Bool(b) => *b as i64,
        Lit::Int(i) => int_hash(*i),
        Lit::Str(s) => str_hash(s),
        Lit::Tuple(t) => tuple_hash(&t.iter().map(py_hash).collect::<R<Vec<_>>>()?),
        Lit::List(_) | Lit::Dict(_) => return Err(PyErr::new("TypeError", &format!("unhashable type: '{}'", type_name(v)))),
    })
}

/// `str(v)`.
pub fn py_str(v: &Lit) -> String {
    match v {
        Lit::Str(s) => s.clone(),
        o => o.py_repr(),
    }
}

fn repr_str(s: &str) -> String {
    let mut o = String::new();
    write_str_repr(s, &mut o);
    o
}

fn repr_strs(v: &[String]) -> String { Lit::List(v.iter().map(|s| Lit::Str(s.clone())).collect()).py_repr() }
fn repr_lits(v: &[Lit]) -> String { Lit::List(v.to_vec()).py_repr() }

fn chars(s: &str) -> Vec<char> { s.chars().collect() }
fn clen(s: &str) -> usize { s.chars().count() }

/// `str.split()` (Python whitespace).
pub fn split_ws(s: &str) -> Vec<String> { s.split(pyre::is_space).filter(|w| !w.is_empty()).map(String::from).collect() }
/// `str.strip()`.
pub fn strip(s: &str) -> &str { s.trim_matches(pyre::is_space) }

/// `int(s)` for a str (whitespace around, a sign, digits with single underscores between them);
/// None where Python raises ValueError. A value outside i64 panics (Python's big ints).
pub fn py_int(s: &str) -> Option<i64> {
    let t = strip(s);
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if d.is_empty() || d.starts_with('_') || d.ends_with('_') || d.contains("__") || !d.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return None;
    }
    let digits: String = d.chars().filter(|c| *c != '_').collect();
    let v: i128 = digits.parse().unwrap_or_else(|_| panic!("int({s:?}) is outside i64"));
    let v = if neg { -v } else { v };
    Some(i64::try_from(v).unwrap_or_else(|_| panic!("int({s:?}) is outside i64")))
}

// ============================================================================================ JSON
/// `json.dumps(v)` (default separators, ensure_ascii; `sort_keys` as CPython's C encoder: the
/// items are sorted first, which raises TypeError on keys that do not compare, then each key must
/// be a str, int, bool or None).
pub fn dumps_with(v: &Lit, sort: bool) -> R<String> {
    let mut s = String::new();
    write_json(v, sort, &mut s)?;
    Ok(s)
}

pub fn dumps(v: &Lit) -> R<String> { dumps_with(v, false) }

fn write_json(v: &Lit, sort: bool, out: &mut String) -> R<()> {
    match v {
        Lit::None => out.push_str("null"),
        Lit::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Lit::Int(i) => out.push_str(&i.to_string()),
        Lit::Str(s) => super::pyj::json_str(s, out),
        Lit::List(l) | Lit::Tuple(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(x, sort, out)?;
            }
            out.push(']');
        }
        Lit::Dict(d) => {
            let mut items: Vec<&(Lit, Lit)> = d.iter().collect();
            if sort && items.len() > 1 {
                let all_str = items.iter().all(|(k, _)| matches!(k, Lit::Str(_)));
                let all_num = items.iter().all(|(k, _)| is_intb(k));
                if all_str {
                    items.sort_by(|a, b| a.0.as_str().cmp(&b.0.as_str()));
                } else if all_num {
                    items.sort_by_key(|a| num(&a.0));
                } else {
                    let t: Vec<&str> = items.iter().map(|(k, _)| type_name(k)).collect();
                    return Err(PyErr::new("TypeError", &format!("'<' not supported between instances of {:?}", t)));
                }
            }
            out.push('{');
            for (i, (k, x)) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let ks = match k {
                    Lit::Str(s) => s.clone(),
                    Lit::Int(i) => i.to_string(),
                    Lit::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
                    Lit::None => "null".to_string(),
                    o => return Err(PyErr::new("TypeError", &format!("keys must be str, int, float, bool or None, not {}", type_name(o)))),
                };
                super::pyj::json_str(&ks, out);
                out.push_str(": ");
                write_json(x, sort, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// `P.key(v)`: `json.dumps(v, sort_keys=True)`.
pub fn key_r(v: &Lit) -> R<String> { dumps_with(v, true) }

/// `P.key(v)`; panics where Python raises (a dict whose keys do not sort or are not JSON keys),
/// which cannot happen for JSON-derived inputs.
pub fn key(v: &Lit) -> String { key_r(v).unwrap_or_else(|e| panic!("P.key raised {}: {}", e.ty, e.msg)) }

fn json_ws(s: &[char], mut i: usize) -> usize {
    while i < s.len() && matches!(s[i], ' ' | '\t' | '\n' | '\r') {
        i += 1;
    }
    i
}

fn scan_once(s: &[char], i: usize) -> Result<(Lit, usize), ()> {
    let c = *s.get(i).ok_or(())?;
    let lit = |w: &str| s.len() >= i + w.len() && s[i..i + w.len()].iter().copied().eq(w.chars());
    match c {
        '"' => scan_string(s, i + 1).map(|(v, e)| (Lit::Str(v), e)),
        '{' => {
            let mut d: Vec<(Lit, Lit)> = Vec::new();
            let mut j = json_ws(s, i + 1);
            if s.get(j) == Some(&'}') {
                return Ok((Lit::Dict(d), j + 1));
            }
            loop {
                if s.get(j) != Some(&'"') {
                    return Err(());
                }
                let (k, e) = scan_string(s, j + 1)?;
                j = json_ws(s, e);
                if s.get(j) != Some(&':') {
                    return Err(());
                }
                j = json_ws(s, j + 1);
                let (v, e) = scan_once(s, j)?;
                let k = Lit::Str(k);
                match d.iter_mut().find(|(a, _)| *a == k) {
                    Some(slot) => slot.1 = v,
                    None => d.push((k, v)),
                }
                j = json_ws(s, e);
                match s.get(j) {
                    Some('}') => return Ok((Lit::Dict(d), j + 1)),
                    Some(',') => j = json_ws(s, j + 1),
                    _ => return Err(()),
                }
            }
        }
        '[' => {
            let mut v = Vec::new();
            let mut j = json_ws(s, i + 1);
            if s.get(j) == Some(&']') {
                return Ok((Lit::List(v), j + 1));
            }
            loop {
                let (x, e) = scan_once(s, j)?;
                v.push(x);
                j = json_ws(s, e);
                match s.get(j) {
                    Some(']') => return Ok((Lit::List(v), j + 1)),
                    Some(',') => j = json_ws(s, j + 1),
                    _ => return Err(()),
                }
            }
        }
        'n' if lit("null") => Ok((Lit::None, i + 4)),
        't' if lit("true") => Ok((Lit::Bool(true), i + 4)),
        'f' if lit("false") => Ok((Lit::Bool(false), i + 5)),
        'N' if lit("NaN") => panic!("json: NaN is not representable as a Lit"),
        'I' if lit("Infinity") => panic!("json: Infinity is not representable as a Lit"),
        '-' if s.len() >= i + 9 && s[i + 1..i + 9].iter().copied().eq("Infinity".chars()) => panic!("json: -Infinity is not representable"),
        _ => {
            let mut j = i;
            if s[j] == '-' {
                j += 1;
            }
            match s.get(j) {
                Some('1'..='9') => {
                    while s.get(j).is_some_and(|c| c.is_ascii_digit()) {
                        j += 1;
                    }
                }
                Some('0') => j += 1,
                _ => return Err(()),
            }
            let mut float = false;
            if s.get(j) == Some(&'.') && s.get(j + 1).is_some_and(|c| c.is_ascii_digit()) {
                float = true;
            }
            if !float && matches!(s.get(j), Some('e' | 'E')) {
                let mut k = j + 1;
                if matches!(s.get(k), Some('+' | '-')) {
                    k += 1;
                }
                if s.get(k).is_some_and(|c| c.is_ascii_digit()) {
                    float = true;
                }
            }
            assert!(!float, "json: a float in a world text is not representable as a Lit");
            let t: String = s[i..j].iter().collect();
            Ok((Lit::Int(t.parse().unwrap_or_else(|_| panic!("json: int {t} outside i64"))), j))
        }
    }
}

fn scan_string(s: &[char], mut i: usize) -> Result<(String, usize), ()> {
    let mut out = String::new();
    loop {
        let c = *s.get(i).ok_or(())?;
        i += 1;
        match c {
            '"' => return Ok((out, i)),
            '\\' => {
                let e = *s.get(i).ok_or(())?;
                i += 1;
                match e {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex = |i: usize| -> Result<u32, ()> {
                            if i + 4 > s.len() {
                                return Err(());
                            }
                            let h: String = s[i..i + 4].iter().collect();
                            if !h.chars().all(|c| c.is_ascii_hexdigit()) {
                                return Err(());
                            }
                            u32::from_str_radix(&h, 16).map_err(|_| ())
                        };
                        let mut u = hex(i)?;
                        i += 4;
                        if (0xd800..0xdc00).contains(&u) && s.get(i) == Some(&'\\') && s.get(i + 1) == Some(&'u') {
                            let u2 = hex(i + 2)?;
                            if (0xdc00..0xe000).contains(&u2) {
                                u = 0x10000 + (((u - 0xd800) << 10) | (u2 - 0xdc00));
                                i += 6;
                            }
                        }
                        out.push(char::from_u32(u).expect("json: a lone surrogate is not representable"));
                    }
                    _ => return Err(()),
                }
            }
            c if (c as u32) < 0x20 => return Err(()),
            c => out.push(c),
        }
    }
}

/// `json.JSONDecoder().raw_decode(text, i)` on a char slice (Err where Python raises
/// JSONDecodeError).
pub fn raw_decode(s: &[char], i: usize) -> Result<(Lit, usize), ()> { scan_once(s, i) }

/// `json.loads(s)`.
pub fn loads(s: &str) -> Result<Lit, ()> {
    let c = chars(s);
    let i = json_ws(&c, 0);
    let (v, e) = scan_once(&c, i)?;
    if json_ws(&c, e) != c.len() {
        return Err(());
    }
    Ok(v)
}

// ============================================================================================ sets
/// `set(items)`.
fn sset<I: IntoIterator<Item = String>>(it: I) -> PySet<String> {
    let mut s = PySet::new();
    for x in it {
        let h = str_hash(&x);
        s.add(x, h, &str_eq);
    }
    s
}

fn sadd(s: &mut PySet<String>, x: String) {
    let h = str_hash(&x);
    s.add(x, h, &str_eq);
}

fn shas(s: &PySet<String>, x: &str) -> bool { s.items().any(|k| k == x) }

fn char_set(s: &str) -> PySet<String> { sset(s.chars().map(|c| c.to_string())) }

/// `a & b` (set_intersection: iterate the smaller, the other one when sizes tie, adding hits).
fn sand(a: &PySet<String>, b: &PySet<String>) -> PySet<String> {
    let (big, small) = if b.len() > a.len() { (b, a) } else { (a, b) };
    sset(small.items().filter(|k| shas(big, k)).cloned())
}

/// Iteration order of `a - b` (set_difference: a copy of `a` with `b`'s keys discarded when
/// len(a) >> 2 > len(b), otherwise `a`'s keys not in `b` added to a new set in `a`'s order).
fn sdiff_order(a: &PySet<String>, b_len: usize, b_has: &dyn Fn(&str) -> bool) -> Vec<String> {
    if (a.len() >> 2) > b_len {
        let mut c = PySet::new();
        c.merge(a, &str_eq);
        c.items().filter(|k| !b_has(k)).cloned().collect()
    } else {
        sset(a.items().filter(|k| !b_has(k)).cloned()).items().cloned().collect()
    }
}

fn repr_set(s: &PySet<String>) -> String {
    if s.is_empty() {
        return "set()".into();
    }
    let v: Vec<String> = s.items().map(|k| repr_str(k)).collect();
    format!("{{{}}}", v.join(", "))
}

/// The `invalid` set of a schema (CPython table order for its repr, a hash set for lookups).
#[derive(Clone, Default)]
pub struct KeySet {
    order: PySet<String>,
    has: HashSet<String>,
}

impl KeySet {
    pub fn add(&mut self, k: String) {
        if self.has.insert(k.clone()) {
            sadd(&mut self.order, k);
        }
    }
    pub fn contains(&self, k: &str) -> bool { self.has.contains(k) }
    pub fn len(&self) -> usize { self.has.len() }
    pub fn is_empty(&self) -> bool { self.has.is_empty() }
    pub fn repr(&self) -> String { repr_set(&self.order) }
    pub fn sorted(&self) -> Vec<String> {
        let mut v: Vec<String> = self.has.iter().cloned().collect();
        v.sort();
        v
    }
}

// ============================================================================================ regexes
pub const UNIT: &str = r"(?:letters?|characters?|chars?|presses|press|coins?|items?|elements?|symbols?|words?|steps?|moves?|tokens?|numbers?|digits?|actions?|entries|values?|beads?|notes?|cards?|keys?|commands?|inputs?|instructions?|signals?|pulses?|turns?|clicks?|taps?|pushes|blocks?|pieces?|stones?|balls?|marbles?|bits?|glyphs?|syllables?|sounds?|tones?|colou?rs?|weights?|cups?|levers?|pulls?|flips?|rolls?|throws?)";

const FILLER: &[&str] = &["each", "either", "only", "using", "use", "are", "is", "the", "a", "an", "of", "with", "from", "one", "any",
    "be", "can", "like", "such", "as", "its", "their", "his", "her", "our"];
const NUMBER_WORDS: &[(&str, i64)] = &[("zero", 0), ("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6),
    ("seven", 7), ("eight", 8), ("nine", 9), ("ten", 10), ("eleven", 11), ("twelve", 12), ("thirteen", 13), ("fourteen", 14),
    ("fifteen", 15), ("sixteen", 16), ("seventeen", 17), ("eighteen", 18), ("nineteen", 19), ("twenty", 20), ("thirty", 30),
    ("forty", 40), ("fifty", 50), ("sixty", 60), ("seventy", 70), ("eighty", 80), ("ninety", 90)];

/// Every pattern perception uses, as written in the Python reference (raw strings), with its
/// flag. Index: see `rx`.
fn patterns() -> Vec<(String, bool)> {
    vec![
        (r"e\.g\.,?\s*(-?\d+)(?![\w.])".into(), false),                                                   // 0 find_examples
        (r"(?:number|integer|value|amount|reading)s?\b[^.;]*?\bfrom (-?\d+) (?:to|through|up to) (-?\d+)".into(), true), // 1
        (r"(?:number|integer|value|amount)s?\b[^.;]*?\bbetween (-?\d+) and (-?\d+)".into(), true),     // 2
        (format!(r"\bfrom (-?\d+) to (-?\d+)(?! {UNIT})"), true),                                       // 3
        (format!(r"\bbetween (-?\d+) and (-?\d+)(?! {UNIT})"), true),                                   // 4
        (r"(-?\d+)\s*(?:\.\.|–)\s*(-?\d+)".into(), true),                                               // 5
        (format!(r"(\d+) (?:to|-|–) (\d+) (?:\w+ )?({UNIT})"), true),                                   // 6 length_range
        (format!(r"(?:up to|at most|no more than|maximum of|max(?:imum)?) (\d+) (?:\w+ )?({UNIT})"), true), // 7
        (format!(r"(\d+) ({UNIT}) or (?:fewer|less)"), true),                                           // 8
        (r"\b([a-zA-Z0-9])\s*(?:-|–)\s*([a-zA-Z0-9])\b|\b([a-zA-Z])\s+to\s+([a-zA-Z])\b".into(), false), // 9 char_classes
        (r"\bdigits?\b".into(), false),                                                                 // 10
        (r#"[.;:()\x00\"\[\]{}]"#.into(), false),                                                         // 11 token_lists split
        (r",?\s+(?:and|or)\s+".into(), false),                                                          // 12 token_lists sub
        (r"-?\d+".into(), false),                                                                       // 13 ints
        (r"[a-z]+".into(), false),                                                                      // 14 words_to_number
        (r"\[[^\]]*\]|\{[^}]*\}".into(), false),                                                        // 15 strip_json
        (r"\s*-?\d+(?:\s*[^\w\s-]?\s*-?\d+)+\s*".into(), false),                                        // 16 numeric template
        (r"\b(string|word|phrase|sequence|letters?|presses|text)\b".into(), true),                      // 17
        (r"[^\w']+".into(), false),                                                                     // 18 words of examples
        (r"hyphen".into(), true),                                                                       // 19
        (r"\bspaces?\b".into(), true),                                                                  // 20
    ]
}

fn rx(i: usize) -> &'static Re {
    static RX: OnceLock<Vec<Re>> = OnceLock::new();
    &RX.get_or_init(|| patterns().iter().map(|(p, f)| Re::new(p, *f)).collect())[i]
}

// ============================================================================================ text readers
pub fn is_placeholder(v: &Lit) -> bool {
    match v {
        Lit::Str(s) => {
            let c = chars(s);
            c.len() >= 2 && c[0] == '<' && c[c.len() - 1] == '>'
        }
        _ => false,
    }
}

/// JSON objects and lists embedded in the text, quoted strings outside them, and bare numbers
/// after 'e.g.'.
pub fn find_examples(text: &str) -> Vec<Lit> {
    let s = chars(text);
    let mut out = Vec::new();
    let mut covered: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if s[i] == '{' || s[i] == '[' {
            if let Ok((v, end)) = raw_decode(&s, i) {
                out.push(v);
                covered.push((i, end));
                i = end;
                continue;
            }
        }
        i += 1;
    }
    // re.finditer(r'"([^"\n]*)"', text)
    let mut p = 0;
    while p < s.len() {
        if s[p] == '"' {
            let mut j = p + 1;
            while j < s.len() && s[j] != '"' && s[j] != '\n' {
                j += 1;
            }
            if j < s.len() && s[j] == '"' {
                if !covered.iter().any(|&(a, b)| a <= p && p < b) {
                    out.push(Lit::Str(s[p + 1..j].iter().collect()));
                }
                p = j + 1;
                continue;
            }
        }
        p += 1;
    }
    for m in rx(0).finditer(text) {
        out.push(Lit::Int(py_int(&m.group(1).unwrap()).unwrap()));
    }
    out
}

fn int_of(m: &pyre::M, g: usize) -> i64 { py_int(&m.group(g).unwrap()).unwrap() }

/// (lo, hi) of a stated number range, or None.
pub fn number_range(text: &str) -> Option<(i64, i64)> {
    for p in 1..=5 {
        if let Some(m) = rx(p).search(text) {
            let (lo, hi) = (int_of(&m, 1), int_of(&m, 2));
            return Some((lo.min(hi), lo.max(hi)));
        }
    }
    None
}

/// (lo, hi, unit) of a stated length limit, or None.
pub fn length_range(text: &str) -> Option<(i64, i64, String)> {
    if let Some(m) = rx(6).search(text) {
        return Some((int_of(&m, 1), int_of(&m, 2), m.group(3).unwrap().to_lowercase()));
    }
    if let Some(m) = rx(7).search(text) {
        return Some((1, int_of(&m, 1), m.group(2).unwrap().to_lowercase()));
    }
    if let Some(m) = rx(8).search(text) {
        return Some((1, int_of(&m, 1), m.group(2).unwrap().to_lowercase()));
    }
    None
}

fn char_range(a: char, b: char) -> PySet<String> { sset((a as u32..=b as u32).map(|c| char::from_u32(c).unwrap().to_string())) }

/// Characters named by ranges like a-z or by class words; None if nothing is said.
pub fn char_classes(text: &str) -> Option<PySet<String>> {
    let mut cs: PySet<String> = PySet::new();
    for m in rx(9).finditer(text) {
        if m.group(1).is_none() {
            let (a, b) = (m.group(3).unwrap().chars().next().unwrap(), m.group(4).unwrap().chars().next().unwrap());
            if ((a.is_lowercase() && b.is_lowercase()) || (a.is_uppercase() && b.is_uppercase())) && a < b {
                cs.merge(&char_range(a, b), &str_eq);
            }
            continue;
        }
        let (a, b) = (m.group(1).unwrap().chars().next().unwrap(), m.group(2).unwrap().chars().next().unwrap());
        if ((a.is_lowercase() && b.is_lowercase()) || (a.is_uppercase() && b.is_uppercase()) || (a.is_ascii_digit() && b.is_ascii_digit()))
            && a < b
        {
            cs.merge(&char_range(a, b), &str_eq);
        }
    }
    let t = text.to_lowercase();
    if t.contains("lowercase") || t.contains("lower-case") {
        cs.merge(&char_set("abcdefghijklmnopqrstuvwxyz"), &str_eq);
    }
    if t.contains("uppercase") || t.contains("capital") {
        cs.merge(&char_set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), &str_eq);
    }
    if rx(10).is_match(&t) && cs.is_empty() {
        cs.merge(&char_set("0123456789"), &str_eq);
    }
    if cs.is_empty() { None } else { Some(cs) }
}

/// Comma lists of short tokens, e.g. 'using A, B and C' -> ['A','B','C'].
pub fn token_lists(text: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let t = text.replace("e.g.", "\x00").replace("i.e.", "\x00");
    for seg in rx(11).split(&t) {
        let seg = rx(12).sub_lit(strip(&seg), ", ", 0);
        let items: Vec<String> = seg.split(',').map(|s| strip(s).to_string()).filter(|s| !s.is_empty()).collect();
        if items.len() < 2 {
            continue;
        }
        let mut cleaned: Vec<Vec<String>> = Vec::new();
        for s in &items {
            let mut words = split_ws(s);
            while words.len() > 1 && FILLER.contains(&words[0].to_lowercase().as_str()) {
                words.remove(0);
            }
            cleaned.push(words);
        }
        let n = cleaned.len();
        let others: &[Vec<String>] = if n > 2 { &cleaned[1..n - 1] } else { &cleaned[1..] };
        let m = if others.is_empty() { 1 } else { 1.max(others.iter().map(|w| w.len()).max().unwrap()) };
        let m = m.min(3);
        let c0 = &cleaned[0];
        cleaned[0] = c0[c0.len().saturating_sub(m)..].to_vec();
        if n > 2 && cleaned[n - 1].len() > m.max(2) {
            cleaned[n - 1].truncate(m);
        }
        let toks: Vec<String> = cleaned.iter().filter(|w| !w.is_empty()).map(|w| w.join(" ")).collect();
        if toks.len() >= 2 && toks.iter().all(|x| clen(x) <= 24) {
            out.push(toks);
        }
    }
    out
}

/// `as_number(tok)`.
pub fn as_number(tok: &str) -> Option<i64> { py_int(tok) }

/// 'one hundred and five' -> 105; digits pass through; None if the text names no number.
pub fn words_to_number(text: &str) -> Option<i64> {
    let t = text.to_lowercase().replace('-', " ");
    if let Some(m) = rx(13).search(&t) {
        return Some(int_of(&m, 0));
    }
    let (mut total, mut cur, mut seen) = (0i64, 0i64, false);
    for w in rx(14).findall0(&t) {
        if let Some(&(_, v)) = NUMBER_WORDS.iter().find(|(k, _)| *k == w) {
            cur += v;
            seen = true;
        } else if w == "hundred" && seen {
            cur = cur.max(1) * 100;
        } else if w == "thousand" && seen {
            total += cur.max(1) * 1000;
            cur = 0;
        } else if w == "and" && seen {
            continue;
        } else if seen {
            break;
        }
    }
    if seen { Some(total + cur) } else { None }
}

// ============================================================================================ schemas
#[derive(Clone, Default)]
pub struct Base {
    /// canonical keys of probes the harness refused
    pub invalid: KeySet,
    /// probes the harness accepted (never appended to by the reference)
    pub valid_seen: Vec<Lit>,
}

#[derive(Clone)]
pub struct IntSchema {
    pub b: Base,
    pub lo: i64,
    pub hi: i64,
    pub stated: bool,
}

#[derive(Clone)]
pub struct StrSchema {
    pub b: Base,
    pub vocab: Vec<String>,
    pub chars: Option<PySet<String>>,
    pub seps: Vec<String>,
    pub minlen: i64,
    pub maxlen: i64,
    pub unit: String,
    pub examples: Vec<String>,
    pub single: bool,
    pub is_seq: bool,
}

#[derive(Clone)]
pub struct ListSchema {
    pub b: Base,
    pub elems: Vec<Lit>,
    pub minlen: i64,
    pub maxlen: i64,
    pub is_seq: bool,
    pub numeric: bool,
}

#[derive(Clone)]
pub struct DictSchema {
    pub b: Base,
    pub variants: Vec<(Lit, Vec<Lit>)>,
    pub lists: Vec<Vec<String>>,
    pub pool: Vec<(Lit, Vec<Lit>)>,
    pub extra: Vec<String>,
    pub reuse: Vec<Lit>,
}

/// A record field: ("int", lo, hi) with lo/hi ints (a bool can enter through `widen`, as in
/// Python) or ("choice", tokens).
#[derive(Clone, Debug)]
pub enum Field {
    Int(Lit, Lit),
    Choice(Vec<String>),
}

#[derive(Clone)]
pub struct RecordSchema {
    pub b: Base,
    pub fields: Vec<(String, Field)>,
    pub examples: Vec<Lit>,
}

#[derive(Clone)]
pub struct NumTemplateSchema {
    pub b: Base,
    pub template: String,
    pub nslots: i64,
    pub lo: i64,
    pub hi: i64,
    pub examples: Vec<String>,
}

#[derive(Clone)]
pub struct TemplateSchema {
    pub b: Base,
    pub examples: Vec<Lit>,
    pub lists: Vec<Vec<String>>,
}

#[derive(Clone)]
pub enum Schema {
    Int(IntSchema),
    Str(StrSchema),
    List(ListSchema),
    Dict(DictSchema),
    Record(RecordSchema),
    NumTemplate(NumTemplateSchema),
    Template(TemplateSchema),
}

fn pow_gt(base: usize, e: i64, lim: i64) -> bool {
    // len(v) ** e > lim (e >= 0; Python big ints)
    let mut acc: u128 = 1;
    for _ in 0..e.max(0) {
        acc = acc.saturating_mul(base as u128);
        if acc > u64::MAX as u128 {
            break;
        }
    }
    (acc as i128) > lim as i128
}

/// `itertools.product(items, repeat=l)` as index vectors, in order.
fn product_idx(n: usize, l: usize, f: &mut dyn FnMut(&[usize])) {
    if l > 0 && n == 0 {
        return;
    }
    let mut idx = vec![0usize; l];
    loop {
        f(&idx);
        let mut k = l;
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < n {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// `s[:n]` with Python's negative-index rule.
fn py_prefix(s: &str, n: i64) -> String {
    let c = chars(s);
    let len = c.len() as i64;
    let e = if n < 0 { (len + n).max(0) } else { n.min(len) };
    c[..e as usize].iter().collect()
}

fn rep_str(s: &str, n: i64) -> String { if n <= 0 { String::new() } else { s.repeat(n as usize) } }
fn rep_lit(v: &Lit, n: i64) -> Vec<Lit> { if n <= 0 { vec![] } else { vec![v.clone(); n as usize] } }

fn lookup<'a>(d: &'a [(Lit, Vec<Lit>)], k: &Lit) -> Option<&'a Vec<Lit>> { d.iter().find(|(a, _)| py_eq(a, k)).map(|(_, v)| v) }

fn setdefault<'a>(d: &'a mut Vec<(Lit, Vec<Lit>)>, k: &Lit) -> &'a mut Vec<Lit> {
    match d.iter().position(|(a, _)| py_eq(a, k)) {
        Some(i) => &mut d[i].1,
        None => {
            d.push((k.clone(), Vec::new()));
            &mut d.last_mut().unwrap().1
        }
    }
}

fn dict_repr(d: &[(Lit, Vec<Lit>)]) -> String { Lit::Dict(d.iter().map(|(k, v)| (k.clone(), Lit::List(v.clone()))).collect()).py_repr() }

impl StrSchema {
    pub fn new(vocab: Vec<String>, minlen: i64, maxlen: i64, seps: Vec<String>, unit: &str, examples: &[Lit]) -> StrSchema {
        let chars = if vocab.is_empty() {
            None
        } else {
            Some(char_set(&vocab.concat()).union(&char_set(&seps.concat()), &str_eq))
        };
        let single = vocab.iter().all(|t| clen(t) == 1) && seps.is_empty();
        let is_seq = single && (1..=8).contains(&vocab.len());
        StrSchema {
            b: Base::default(),
            vocab,
            chars,
            seps,
            minlen,
            maxlen,
            unit: unit.to_string(),
            examples: examples.iter().filter_map(|e| e.as_str().map(String::from)).collect(),
            single,
            is_seq,
        }
    }

    pub fn tokens(&self, x: &str) -> Vec<String> {
        if self.single {
            return x.chars().map(|c| c.to_string()).collect();
        }
        let set: Vec<char> = if self.seps.is_empty() { vec![' '] } else { self.seps.concat().chars().collect() };
        x.split(|c| set.contains(&c)).filter(|t| !t.is_empty()).map(String::from).collect()
    }

    pub fn length_of(&self, x: &str) -> i64 { if self.unit == "chars" { clen(x) as i64 } else { self.tokens(x).len() as i64 } }

    fn chars_has(&self, c: &str) -> bool { self.chars.as_ref().is_some_and(|s| shas(s, c)) }

    fn check(&self, x: &Lit) -> bool {
        let Lit::Str(x) = x else { return false };
        let l = self.length_of(x);
        if !(self.minlen <= l && l <= self.maxlen) {
            return false;
        }
        if self.chars.is_some() && self.single && x.chars().any(|c| !self.chars_has(&c.to_string())) {
            return false;
        }
        true
    }

    fn rand(&self, rng: &mut Random, l: i64) -> R<String> {
        if self.single {
            let mut s = String::new();
            for _ in 0..l.max(0) {
                s.push_str(choice(rng, &self.vocab)?);
            }
            return Ok(s);
        }
        let words = 1.max(l.min(4));
        let k = randint(rng, 1, words)?;
        let mut out = Vec::new();
        for _ in 0..k {
            out.push(choice(rng, &self.vocab)?.clone());
        }
        let mut s = out[0].clone();
        let sp = if self.seps.is_empty() { vec![" ".to_string()] } else { self.seps.clone() };
        for w in &out[1..] {
            s.push_str(choice(rng, &sp)?);
            s.push_str(w);
        }
        Ok(s)
    }

    fn candidates(&self, b: &Base, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        if self.vocab.is_empty() {
            return Ok(self.examples.iter().map(|e| Lit::Str(e.clone())).collect());
        }
        let mut cands: PySet<String> = PySet::new();
        if self.is_seq {
            for l in self.minlen..=self.maxlen {
                if l < 0 {
                    return Err(PyErr::new("ValueError", "repeat argument cannot be negative"));
                }
                if pow_gt(self.vocab.len(), l, n.div_euclid(2)) {
                    break;
                }
                let mut comp = PySet::new();
                product_idx(self.vocab.len(), l as usize, &mut |ix| sadd(&mut comp, ix.iter().map(|&i| self.vocab[i].as_str()).collect()));
                cands.merge(&comp, &str_eq);
            }
            let mut tries = 0;
            while (cands.len() as i64) < n && tries < 20 * n {
                tries += 1;
                let l = if rng.random() < 0.5 { self.maxlen } else { randint(rng, self.minlen, self.maxlen)? };
                let s = self.rand(rng, l)?;
                sadd(&mut cands, s);
            }
        } else {
            cands.merge(&sset(self.examples.iter().cloned()), &str_eq);
            let mut tries = 0;
            if !self.single && !self.examples.is_empty() {
                let sepc: Vec<char> = self.seps.concat().chars().collect();
                while (cands.len() as i64) < n.div_euclid(2) && tries < 10 * n {
                    tries += 1;
                    let ex = choice(rng, &self.examples)?.clone();
                    // re.sub(r"[^\s" + re.escape(seps) + r"]+", lambda m: rng.choice(vocab), ex)
                    let c = chars(&ex);
                    let mut s = String::new();
                    let mut i = 0;
                    while i < c.len() {
                        let tok = |ch: char| !(pyre::is_space(ch) || sepc.contains(&ch));
                        if tok(c[i]) {
                            while i < c.len() && tok(c[i]) {
                                i += 1;
                            }
                            s.push_str(choice(rng, &self.vocab)?);
                        } else {
                            s.push(c[i]);
                            i += 1;
                        }
                    }
                    sadd(&mut cands, s);
                }
            }
            while (cands.len() as i64) < n && tries < 20 * n {
                tries += 1;
                let l = if self.unit == "chars" && self.single {
                    if rng.random() < 0.8 { randint(rng, self.minlen, self.maxlen.min(9))? } else { randint(rng, self.minlen, self.maxlen)? }
                } else {
                    randint(rng, 1, 4)?
                };
                let s = self.rand(rng, l)?;
                sadd(&mut cands, s);
            }
        }
        Ok(cands.items().map(|c| Lit::Str(c.clone())).filter(|c| !b.invalid.contains(&key(c)) && self.check(c)).collect())
    }

    fn widen(&mut self, x: &Lit) {
        let Lit::Str(x) = x else { return };
        if self.unit == "chars" {
            self.maxlen = self.maxlen.max(clen(x) as i64);
            self.minlen = self.minlen.min(clen(x) as i64);
        }
        if self.single && self.chars.is_some() {
            let xs = char_set(x);
            let ch = self.chars.as_ref().unwrap();
            let d = sdiff_order(&xs, ch.len(), &|k| shas(ch, k));
            if !d.is_empty() {
                for c in d {
                    self.vocab.push(c);
                }
                self.chars.as_mut().unwrap().merge(&xs, &str_eq);
                self.is_seq = (1..=8).contains(&self.vocab.len());
            }
        }
    }

    pub fn describe(&self) -> String {
        let v = if self.single { self.vocab.concat() } else { self.vocab.join(",") };
        let sep = if self.seps.is_empty() { String::new() } else { format!(" sep {}", repr_str(&self.seps.concat())) };
        format!("string over {{{v}}}{sep} length {}..{} {}", self.minlen, self.maxlen, self.unit)
    }
}

impl ListSchema {
    pub fn new(elems: Vec<Lit>, minlen: i64, maxlen: i64) -> ListSchema {
        let is_seq = (1..=8).contains(&elems.len());
        let numeric = elems.iter().all(is_intb);
        ListSchema { b: Base::default(), elems, minlen, maxlen, is_seq, numeric }
    }

    fn check(&self, x: &Lit) -> bool {
        let Lit::List(x) = x else { return false };
        let l = x.len() as i64;
        self.minlen <= l && l <= self.maxlen && x.iter().all(|e| py_in(&self.elems, e))
    }

    fn candidates(&self, b: &Base, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let mut cands: PySet<String> = PySet::new();
        for l in self.minlen..=self.maxlen {
            if l < 0 {
                return Err(PyErr::new("ValueError", "repeat argument cannot be negative"));
            }
            if pow_gt(self.elems.len(), l, n.div_euclid(2)) {
                break;
            }
            let mut comp = PySet::new();
            product_idx(self.elems.len(), l as usize, &mut |ix| sadd(&mut comp, key(&Lit::List(ix.iter().map(|&i| self.elems[i].clone()).collect()))));
            cands.merge(&comp, &str_eq);
        }
        let mut tries = 0;
        while (cands.len() as i64) < n && tries < 20 * n {
            tries += 1;
            let l = if rng.random() < 0.5 { self.maxlen } else { randint(rng, self.minlen, self.maxlen)? };
            let mut v = Vec::new();
            for _ in 0..l.max(0) {
                v.push(choice(rng, &self.elems)?.clone());
            }
            sadd(&mut cands, key(&Lit::List(v)));
        }
        Ok(cands.items().map(|k| loads(k).unwrap()).filter(|c| !b.invalid.contains(&key(c)) && self.check(c)).collect())
    }

    fn widen(&mut self, x: &Lit) {
        if let Lit::List(x) = x {
            self.maxlen = self.maxlen.max(x.len() as i64);
            self.minlen = self.minlen.min(x.len() as i64);
            for e in x {
                if !py_in(&self.elems, e) && matches!(e, Lit::Int(_) | Lit::Str(_)) {
                    self.elems.push(e.clone());
                }
            }
            self.is_seq = (1..=8).contains(&self.elems.len());
        }
    }

    fn expected_invalid(&self) -> R<Vec<(String, Lit)>> {
        let mut t = vec![("not-a-list".to_string(), Lit::Str("?".into()))];
        if self.minlen >= 1 {
            t.push(("empty".into(), Lit::List(vec![])));
        }
        let e0 = self.elems.first().ok_or_else(PyErr::index)?;
        t.push(("too long".into(), Lit::List(rep_lit(e0, self.maxlen + 1))));
        if self.numeric {
            let vals: Vec<i64> = self.elems.iter().map(|e| num(e).unwrap()).collect();
            let (mn, mx) = (*vals.iter().min().unwrap(), *vals.iter().max().unwrap());
            let mut bad = (mx + 1..).find(|v| !vals.contains(v)).unwrap();
            for v in mn..mx {
                if !vals.contains(&v) {
                    bad = v;
                    break;
                }
            }
            t.push(("element outside the set".into(), Lit::List(vec![Lit::Int(bad)])));
        } else {
            t.push(("element outside the set".into(), Lit::List(vec![Lit::Str("?".into())])));
        }
        Ok(t)
    }
}

impl DictSchema {
    fn check(&self, x: &Lit) -> bool {
        match x {
            Lit::Dict(d) => d.len() == 1 && lookup(&self.variants, &d[0].0).is_some(),
            _ => false,
        }
    }

    /// Replace a listed token in s by another member of its list.
    fn subst(&self, s: &str, rng: &mut Random) -> R<String> {
        let order = rng.sample_indices(self.lists.len(), self.lists.len()).unwrap();
        let c = chars(s);
        let find = |t: &str| -> Option<usize> {
            let tc = chars(t);
            if tc.len() > c.len() {
                return None;
            }
            (0..=c.len() - tc.len()).find(|&i| {
                c[i..i + tc.len()] == tc[..]
                    && (i == 0 || !pyre::is_word(c[i - 1]))
                    && (i + tc.len() == c.len() || !pyre::is_word(c[i + tc.len()]))
            })
        };
        for li in order {
            let lst = &self.lists[li];
            let hits: Vec<&String> = lst.iter().filter(|t| find(t).is_some()).collect();
            if !hits.is_empty() {
                let t = (*choice(rng, &hits)?).clone();
                let u = choice(rng, lst)?.clone();
                assert!(!u.contains('\\'), "re.sub replacement with a backslash is not modelled");
                let i = find(&t).unwrap();
                let tl = clen(&t);
                let mut out: String = c[..i].iter().collect();
                out.push_str(&u);
                out.extend(&c[i + tl..]);
                return Ok(out);
            }
        }
        Ok(s.to_string())
    }

    fn candidates(&self, b: &Base, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let mut cands: PySet<String> = PySet::new();
        let keys: Vec<Lit> = self.variants.iter().map(|(k, _)| k.clone()).collect();
        let mut tries = 0;
        while (cands.len() as i64) < n && tries < 30 * n {
            tries += 1;
            let k = choice(rng, &keys)?.clone();
            let pk = lookup(&self.pool, &k).cloned().unwrap_or_default();
            let mut all: Vec<Lit> = pk.clone();
            all.extend(self.extra.iter().map(|e| Lit::Str(e.clone())));
            all.extend(self.reuse.iter().cloned());
            let mut base = if !all.is_empty() { choice(rng, &all)?.clone() } else { Lit::Str(String::new()) };
            if let Lit::Str(s) = &base {
                let mut s = s.clone();
                for _ in 0..randint(rng, 0, 2)? {
                    s = self.subst(&s, rng)?;
                }
                base = Lit::Str(s);
            }
            sadd(&mut cands, key_r(&Lit::Dict(vec![(k, base)]))?);
        }
        Ok(cands.items().map(|k| loads(k).unwrap()).filter(|c| !b.invalid.contains(&key(c)) && self.check(c)).collect())
    }
}

impl RecordSchema {
    fn check(&self, x: &Lit) -> bool {
        let Lit::Dict(d) = x else { return false };
        // set(x) != set(self.fields)
        let same = d.iter().all(|(k, _)| self.fields.iter().any(|(f, _)| py_eq(k, &Lit::Str(f.clone()))))
            && self.fields.iter().all(|(f, _)| d.iter().any(|(k, _)| py_eq(k, &Lit::Str(f.clone()))));
        if !same {
            return false;
        }
        for (k, f) in &self.fields {
            let v = &d.iter().rev().find(|(a, _)| py_eq(a, &Lit::Str(k.clone()))).unwrap().1;
            match f {
                Field::Int(lo, hi) => {
                    if !(is_int(v) && num(lo).unwrap() <= num(v).unwrap() && num(v).unwrap() <= num(hi).unwrap()) {
                        return false;
                    }
                }
                Field::Choice(c) => {
                    if !c.iter().any(|t| py_eq(v, &Lit::Str(t.clone()))) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn values(f: &Field) -> Vec<Lit> {
        match f {
            Field::Int(lo, hi) => (num(lo).unwrap()..=num(hi).unwrap()).map(Lit::Int).collect(),
            Field::Choice(c) => c.iter().map(|t| Lit::Str(t.clone())).collect(),
        }
    }

    fn candidates(&self, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let spaces: Vec<Vec<Lit>> = self.fields.iter().map(|(_, f)| Self::values(f)).collect();
        let mut total: u128 = 1;
        for sp in &spaces {
            total = total.saturating_mul(sp.len() as u128);
        }
        if total <= n.max(2000) as u128 {
            let mut out = Vec::new();
            let mut idx = vec![0usize; spaces.len()];
            if spaces.iter().any(|s| s.is_empty()) {
                return Ok(out);
            }
            loop {
                out.push(Lit::Dict(self.fields.iter().zip(&idx).zip(&spaces).map(|(((k, _), &i), sp)| (Lit::Str(k.clone()), sp[i].clone())).collect()));
                let mut k = spaces.len();
                loop {
                    if k == 0 {
                        return Ok(out);
                    }
                    k -= 1;
                    idx[k] += 1;
                    if idx[k] < spaces[k].len() {
                        break;
                    }
                    idx[k] = 0;
                }
            }
        }
        let mut out: PySet<String> = PySet::new();
        let mut tries = 0;
        while (out.len() as i64) < n && tries < 20 * n {
            tries += 1;
            let mut d = Vec::new();
            for ((k, f), sp) in self.fields.iter().zip(&spaces) {
                let r = rng.random();
                let v = match f {
                    Field::Int(lo, hi) if r >= 0.7 => Lit::Int(randint(rng, num(lo).unwrap().max(-12), num(hi).unwrap().min(12))?),
                    _ => choice(rng, sp)?.clone(),
                };
                d.push((Lit::Str(k.clone()), v));
            }
            sadd(&mut out, key(&Lit::Dict(d)));
        }
        Ok(out.items().map(|k| loads(k).unwrap()).collect())
    }

    fn expected_invalid(&self) -> R<Vec<(String, Lit)>> {
        let base = match self.examples.first() {
            Some(e) => e.clone(),
            None => self.candidates(&mut Random::new(0), 1)?.into_iter().next().ok_or_else(PyErr::index)?,
        };
        let mut t = vec![("not-an-object".to_string(), Lit::Int(7)), ("missing fields".to_string(), Lit::Dict(vec![]))];
        let with = |k: &str, v: i64| -> Lit {
            let Lit::Dict(mut d) = base.clone() else { unreachable!() };
            match d.iter_mut().find(|(a, _)| py_eq(a, &Lit::Str(k.into()))) {
                Some(slot) => slot.1 = Lit::Int(v),
                None => d.push((Lit::Str(k.into()), Lit::Int(v))),
            }
            Lit::Dict(d)
        };
        for (k, f) in &self.fields {
            if let Field::Int(lo, hi) = f {
                t.push((format!("field {k} above its range"), with(k, num(hi).unwrap() + 1)));
                t.push((format!("field {k} below its range"), with(k, num(lo).unwrap() - 1)));
            }
        }
        Ok(t)
    }

    fn widen(&mut self, x: &Lit) {
        if let Lit::Dict(d) = x {
            for (k, v) in d {
                let Lit::Str(k) = k else { continue };
                if let Some((_, f)) = self.fields.iter_mut().find(|(a, _)| a == k) {
                    if let Field::Int(lo, hi) = f {
                        if is_intb(v) {
                            let nlo = if num(v).unwrap() < num(lo).unwrap() { v.clone() } else { lo.clone() };
                            let nhi = if num(v).unwrap() > num(hi).unwrap() { v.clone() } else { hi.clone() };
                            *f = Field::Int(nlo, nhi);
                        }
                    }
                }
            }
        }
    }

    pub fn describe(&self) -> String {
        let parts: Vec<String> = self
            .fields
            .iter()
            .map(|(k, f)| match f {
                Field::Int(lo, hi) => format!("{k}: {}..{}", lo.py_repr(), hi.py_repr()),
                Field::Choice(c) => format!("{k}: one of {}", repr_strs(c)),
            })
            .collect();
        format!("object {{{}}}", parts.join(", "))
    }
}

impl NumTemplateSchema {
    fn ints(x: &Lit) -> Vec<i64> {
        match x {
            Lit::Str(s) => rx(13).findall0(s).iter().map(|v| py_int(v).unwrap()).collect(),
            _ => vec![],
        }
    }

    pub fn make(&self, vals: &[i64]) -> String {
        let parts: Vec<&str> = self.template.split('\x01').collect();
        let mut out = parts[0].to_string();
        for (v, p) in vals.iter().zip(&parts[1..]) {
            out.push_str(&v.to_string());
            out.push_str(p);
        }
        out
    }

    fn check(&self, x: &Lit) -> bool {
        let v = Self::ints(x);
        matches!(x, Lit::Str(_)) && v.len() as i64 == self.nslots && v.iter().all(|&i| self.lo <= i && i <= self.hi)
    }

    fn candidates(&self, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let base = (self.hi - self.lo + 1) as i128;
        let mut total: i128 = 1;
        let mut big = false;
        for _ in 0..self.nslots.max(0) {
            total = match total.checked_mul(base) {
                Some(t) if t.abs() < 1 << 100 => t,
                _ => {
                    big = true;
                    break;
                }
            };
        }
        if !big && total <= n.max(2000) as i128 {
            let width = (self.hi - self.lo + 1).max(0) as usize;
            let mut out = Vec::new();
            product_idx(width, self.nslots.max(0) as usize, &mut |ix| {
                let vals: Vec<i64> = ix.iter().map(|&i| self.lo + i as i64).collect();
                out.push(Lit::Str(self.make(&vals)));
            });
            return Ok(out);
        }
        let mut out = BTreeSet::new();
        while (out.len() as i64) < n {
            let mut vals = Vec::new();
            for _ in 0..self.nslots {
                vals.push(randint(rng, self.lo, self.hi)?);
            }
            out.insert(self.make(&vals));
        }
        Ok(out.into_iter().map(Lit::Str).collect())
    }
}

impl TemplateSchema {
    pub fn new(examples: &[Lit], lists: &[Vec<String>]) -> TemplateSchema {
        TemplateSchema {
            b: Base::default(),
            examples: examples.iter().filter(|e| !matches!(e, Lit::None) && !is_placeholder(e)).cloned().collect(),
            lists: lists.iter().filter(|l| l.len() >= 2).cloned().collect(),
        }
    }

    fn vary(&self, v: &Lit, rng: &mut Random) -> Lit {
        match v {
            Lit::Bool(b) => {
                if rng.random() < 0.3 { Lit::Bool(!b) } else { v.clone() }
            }
            Lit::Int(i) => {
                if rng.random() < 0.8 {
                    Lit::Int(i + rng.choice(&[-3i64, -2, -1, 1, 2, 3, 5, 10, -10]).unwrap())
                } else {
                    Lit::Int(rng.randint(-20, 50).unwrap())
                }
            }
            Lit::Str(s) => {
                let order = rng.sample_indices(self.lists.len(), self.lists.len()).unwrap();
                for li in order {
                    let l = &self.lists[li];
                    let hits: Vec<&String> = l.iter().filter(|t| s.contains(t.as_str())).collect();
                    if !hits.is_empty() {
                        let t = (*rng.choice(&hits).unwrap()).clone();
                        let u = rng.choice(l).unwrap().clone();
                        return Lit::Str(s.replacen(&t, &u, 1));
                    }
                }
                if !s.is_empty() && rng.random() < 0.5 {
                    let c = chars(s);
                    let i = rng.randrange(0, c.len() as i64).unwrap() as usize;
                    let ch = *rng.choice(&c).unwrap();
                    let mut o: String = c[..i].iter().collect();
                    o.push(ch);
                    o.extend(&c[i + 1..]);
                    return Lit::Str(o);
                }
                v.clone()
            }
            Lit::List(w0) => {
                let mut w = w0.clone();
                let r = rng.random();
                if r < 0.3 && !w.is_empty() {
                    let i = rng.randrange(0, w.len() as i64).unwrap() as usize;
                    w.remove(i);
                } else if r < 0.6 && !w.is_empty() {
                    let i = rng.randrange(0, w.len() as i64 + 1).unwrap() as usize;
                    let x = rng.choice(&w).unwrap().clone();
                    w.insert(i, x);
                } else if !w.is_empty() {
                    let i = rng.randrange(0, w.len() as i64).unwrap() as usize;
                    w[i] = self.vary(&w[i], rng);
                }
                Lit::List(w)
            }
            Lit::Dict(d) => {
                let mut w = d.clone();
                if !w.is_empty() {
                    let i = rng.choice_index(w.len()).unwrap();
                    w[i].1 = self.vary(&w[i].1, rng);
                }
                Lit::Dict(w)
            }
            _ => v.clone(),
        }
    }

    fn candidates(&self, b: &Base, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let mut out: Vec<Lit> = Vec::new();
        let mut seen = HashSet::new();
        if self.examples.is_empty() {
            return Ok(vec![]);
        }
        for e in &self.examples {
            if seen.insert(key_r(e)?) {
                out.push(e.clone());
            }
        }
        let mut tries = 0;
        while (out.len() as i64) < n && tries < 30 * n {
            tries += 1;
            let mut src = self.examples.clone();
            src.extend(out[out.len().saturating_sub(5)..].iter().cloned());
            let mut v = rng.choice(&src).unwrap().clone();
            for _ in 0..rng.randint(1, 3).unwrap() {
                v = self.vary(&v, rng);
            }
            if seen.insert(key_r(&v)?) {
                out.push(v);
            }
        }
        let mut r = Vec::new();
        for c in out {
            if !b.invalid.contains(&key_r(&c)?) {
                r.push(c);
            }
        }
        Ok(r)
    }
}

impl Schema {
    pub fn base(&self) -> &Base {
        match self {
            Schema::Int(s) => &s.b,
            Schema::Str(s) => &s.b,
            Schema::List(s) => &s.b,
            Schema::Dict(s) => &s.b,
            Schema::Record(s) => &s.b,
            Schema::NumTemplate(s) => &s.b,
            Schema::Template(s) => &s.b,
        }
    }

    pub fn base_mut(&mut self) -> &mut Base {
        match self {
            Schema::Int(s) => &mut s.b,
            Schema::Str(s) => &mut s.b,
            Schema::List(s) => &mut s.b,
            Schema::Dict(s) => &mut s.b,
            Schema::Record(s) => &mut s.b,
            Schema::NumTemplate(s) => &mut s.b,
            Schema::Template(s) => &mut s.b,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Schema::Int(_) => "int",
            Schema::Str(_) => "str",
            Schema::List(_) => "list",
            Schema::Dict(_) => "dict",
            Schema::Record(_) => "record",
            Schema::NumTemplate(_) => "numstr",
            Schema::Template(_) => "template",
        }
    }

    /// The Python class name.
    pub fn class_name(&self) -> &'static str {
        match self {
            Schema::Int(_) => "IntSchema",
            Schema::Str(_) => "StrSchema",
            Schema::List(_) => "ListSchema",
            Schema::Dict(_) => "DictSchema",
            Schema::Record(_) => "RecordSchema",
            Schema::NumTemplate(_) => "NumTemplateSchema",
            Schema::Template(_) => "TemplateSchema",
        }
    }

    /// `getattr(schema, "is_seq", False)`.
    pub fn is_seq(&self) -> bool {
        match self {
            Schema::Str(s) => s.is_seq,
            Schema::List(s) => s.is_seq,
            _ => false,
        }
    }

    /// `isinstance(schema, StrSchema) and not schema.single and schema.vocab` (World.seq_of).
    pub fn str_multi_vocab(&self) -> bool { matches!(self, Schema::Str(s) if !s.single && !s.vocab.is_empty()) }

    /// World.action_alphabet's start: StrSchema.vocab when single and non-empty, ListSchema.elems.
    pub fn schema_acts(&self) -> Vec<Lit> {
        match self {
            Schema::Str(s) if s.single && !s.vocab.is_empty() => s.vocab.iter().map(|v| Lit::Str(v.clone())).collect(),
            Schema::List(s) => s.elems.clone(),
            _ => vec![],
        }
    }

    pub fn schema_is_list(&self) -> bool { matches!(self, Schema::List(_)) }

    pub fn check(&self, x: &Lit) -> bool {
        match self {
            Schema::Int(s) => matches!(x, Lit::Int(v) if s.lo <= *v && *v <= s.hi),
            Schema::Str(s) => s.check(x),
            Schema::List(s) => s.check(x),
            Schema::Dict(s) => s.check(x),
            Schema::Record(s) => s.check(x),
            Schema::NumTemplate(s) => s.check(x),
            Schema::Template(_) => true,
        }
    }

    /// `schema.ok(x)`: `key(x) not in invalid and check(x)`; Err where `key` raises.
    pub fn ok_r(&self, x: &Lit) -> Result<bool, ()> {
        let k = key_r(x).map_err(|_| ())?;
        Ok(!self.base().invalid.contains(&k) && self.check(x))
    }

    /// `poc_dm_solve._ok(schema, x)`: `ok`, false where it raises.
    pub fn ok(&self, x: &Lit) -> bool { self.ok_r(x).unwrap_or(false) }

    /// `schema.symbols(x)`.
    pub fn symbols(&self, x: &Lit) -> Option<Vec<Lit>> {
        let list_of = |x: &Lit| match x {
            Lit::Str(s) => Some(s.chars().map(|c| Lit::Str(c.to_string())).collect()),
            Lit::List(v) | Lit::Tuple(v) => Some(v.clone()),
            Lit::Dict(d) => Some(d.iter().map(|(k, _)| k.clone()).collect()),
            _ => None,
        };
        match self {
            Schema::Str(s) => if s.is_seq { list_of(x) } else { None },
            Schema::List(_) => list_of(x),
            Schema::Template(_) => if matches!(x, Lit::List(_) | Lit::Str(_)) { list_of(x) } else { None },
            _ => None,
        }
    }

    pub fn candidates_e(&self, rng: &mut Random, n: i64) -> R<Vec<Lit>> {
        let b = self.base();
        match self {
            Schema::Int(s) => {
                if s.hi - s.lo + 1 <= n.max(2001) {
                    return Ok((s.lo..=s.hi).map(Lit::Int).collect());
                }
                let mut vals: BTreeSet<i64> = [s.lo, s.hi, if s.lo <= 0 && 0 <= s.hi { 0 } else { s.lo }].into_iter().collect();
                while (vals.len() as i64) < n {
                    let r = rng.random();
                    if r < 0.4 {
                        vals.insert(randint(rng, s.lo.max(-50), s.hi.min(50))?);
                    } else {
                        vals.insert(randint(rng, s.lo, s.hi)?);
                    }
                }
                Ok(vals.into_iter().map(Lit::Int).collect())
            }
            Schema::Str(s) => s.candidates(b, rng, n),
            Schema::List(s) => s.candidates(b, rng, n),
            Schema::Dict(s) => s.candidates(b, rng, n),
            Schema::Record(s) => s.candidates(rng, n),
            Schema::NumTemplate(s) => s.candidates(rng, n),
            Schema::Template(s) => s.candidates(b, rng, n),
        }
    }

    /// `schema.candidates(rng, n)`; Err where Python raises (the draws made before it are made).
    pub fn candidates(&self, rng: &mut Random, n: i64) -> Result<Vec<Lit>, ()> { self.candidates_e(rng, n).map_err(|_| ()) }

    fn base_first_probe(&self, examples: &[Lit]) -> R<Option<Lit>> {
        for e in examples {
            if self.ok_r(e).map_err(|_| PyErr::new("TypeError", "key"))? {
                return Ok(Some(e.clone()));
            }
        }
        let c = self.candidates_e(&mut Random::new(0), 1)?;
        Ok(c.into_iter().next())
    }

    pub fn first_probe_e(&self, examples: &[Lit]) -> R<Option<Lit>> {
        match self {
            Schema::Int(s) => {
                for e in examples {
                    if self.ok_r(e).map_err(|_| PyErr::new("TypeError", "key"))? {
                        return Ok(Some(e.clone()));
                    }
                }
                Ok(Some(Lit::Int(if !(s.lo <= 1 && 1 <= s.hi) { 0.max(s.lo).min(s.hi) } else { 1 })))
            }
            Schema::Str(s) => {
                if s.is_seq {
                    let x: String = (0..s.maxlen.max(0) as usize).map(|i| s.vocab[i % s.vocab.len()].as_str()).collect();
                    let x = Lit::Str(x);
                    if self.ok(&x) {
                        return Ok(Some(x));
                    }
                }
                self.base_first_probe(examples)
            }
            Schema::List(s) => {
                if s.maxlen > 0 && s.elems.is_empty() {
                    return Err(PyErr::new("ZeroDivisionError", "integer modulo by zero"));
                }
                let x = Lit::List((0..s.maxlen.max(0) as usize).map(|i| s.elems[i % s.elems.len()].clone()).collect());
                if self.ok(&x) { Ok(Some(x)) } else { self.base_first_probe(examples) }
            }
            Schema::Dict(_) => {
                for e in examples {
                    if matches!(e, Lit::Dict(_)) && self.ok_r(e).map_err(|_| PyErr::new("TypeError", "key"))? {
                        return Ok(Some(e.clone()));
                    }
                }
                self.base_first_probe(examples)
            }
            Schema::Record(s) => {
                for e in &s.examples {
                    if self.ok_r(e).map_err(|_| PyErr::new("TypeError", "key"))? {
                        return Ok(Some(e.clone()));
                    }
                }
                Ok(Some(self.candidates_e(&mut Random::new(0), 1)?.into_iter().next().ok_or_else(PyErr::index)?))
            }
            _ => self.base_first_probe(examples),
        }
    }

    /// `schema.first_probe(examples)`; Err where Python raises.
    pub fn first_probe(&self, examples: &[Lit]) -> Result<Option<Lit>, ()> { self.first_probe_e(examples).map_err(|_| ()) }

    /// `schema.expected_invalid()`: (what, probe) pairs.
    pub fn expected_invalid(&self) -> R<Vec<(String, Lit)>> {
        let s7 = |s: &str| (s.to_string(), Lit::Int(7));
        Ok(match self {
            Schema::Int(s) => vec![
                ("not-a-number".into(), Lit::Str("?".into())),
                ("below the range".into(), Lit::Int(s.lo - 1)),
                ("above the range".into(), Lit::Int(s.hi + 1)),
            ],
            Schema::Str(s) => {
                let mut t = vec![s7("not-a-string")];
                if s.minlen >= 1 {
                    t.push(("empty".into(), Lit::Str(String::new())));
                }
                if s.unit == "chars" && !s.vocab.is_empty() {
                    t.push(("too long".into(), Lit::Str(py_prefix(&rep_str(&s.vocab[0], s.maxlen + 1), s.maxlen + 1))));
                }
                if s.single && s.chars.as_ref().is_some_and(|c| !c.is_empty()) {
                    for c in "DZQXzq?1#".chars() {
                        if !s.chars_has(&c.to_string()) {
                            t.push(("outside the alphabet".into(), Lit::Str(rep_str(&c.to_string(), 1.max(s.minlen)))));
                            break;
                        }
                    }
                }
                t
            }
            Schema::List(s) => s.expected_invalid()?,
            Schema::Dict(s) => {
                let k = s.variants.first().ok_or_else(|| PyErr::new("StopIteration", ""))?.0.clone();
                vec![
                    s7("not-an-object"),
                    ("empty object".into(), Lit::Dict(vec![])),
                    ("unknown key".into(), Lit::Dict(vec![(Lit::Str("zzq".into()), Lit::Str("x".into()))])),
                    ("wrong field type".into(), Lit::Dict(vec![(k, Lit::Int(7))])),
                ]
            }
            Schema::Record(s) => s.expected_invalid()?,
            Schema::NumTemplate(s) => vec![
                s7("not-a-string"),
                ("above the range".into(), Lit::Str(s.make(&vec![s.hi + 1; s.nslots.max(0) as usize]))),
                ("below the range".into(), Lit::Str(s.make(&vec![s.lo - 1; s.nslots.max(0) as usize]))),
            ],
            Schema::Template(_) => vec![],
        })
    }

    /// `schema.widen(x)`.
    pub fn widen(&mut self, x: &Lit) {
        match self {
            Schema::Int(s) => {
                if let Lit::Int(v) = x {
                    s.lo = s.lo.min(*v);
                    s.hi = s.hi.max(*v);
                }
            }
            Schema::Str(s) => s.widen(x),
            Schema::List(s) => s.widen(x),
            Schema::Dict(s) => {
                if let Lit::Dict(d) = x {
                    if d.len() == 1 {
                        let (k, v) = &d[0];
                        setdefault(&mut s.variants, k).push(v.clone());
                        setdefault(&mut s.pool, k).push(v.clone());
                    }
                }
            }
            Schema::Record(s) => s.widen(x),
            _ => {}
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Schema::Int(s) => format!("integer {}..{}", s.lo, s.hi),
            Schema::Str(s) => s.describe(),
            Schema::List(s) => format!("list of {} length {}..{}", repr_lits(&s.elems), s.minlen, s.maxlen),
            Schema::Dict(s) => format!("object with one of keys {}", repr_lits(&s.variants.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>())),
            Schema::Record(s) => s.describe(),
            Schema::NumTemplate(s) => format!("template {} with {} integers {}..{}", repr_str(&s.template), s.nslots, s.lo, s.hi),
            Schema::Template(s) => format!("template from {} literal examples", s.examples.len()),
        }
    }

    /// `{k: repr(v) for k, v in sorted(vars(schema).items())}` (the oracle dumps' "fields").
    pub fn fields_repr(&self) -> Vec<(String, String)> {
        let b = self.base();
        let bl = |v: bool| (if v { "True" } else { "False" }).to_string();
        let mut f: Vec<(String, String)> = vec![("invalid".into(), b.invalid.repr()), ("valid_seen".into(), repr_lits(&b.valid_seen))];
        match self {
            Schema::Int(s) => {
                f.push(("lo".into(), s.lo.to_string()));
                f.push(("hi".into(), s.hi.to_string()));
                f.push(("stated".into(), bl(s.stated)));
            }
            Schema::Str(s) => {
                f.push(("vocab".into(), repr_strs(&s.vocab)));
                f.push(("chars".into(), s.chars.as_ref().map_or("None".into(), repr_set)));
                f.push(("seps".into(), repr_strs(&s.seps)));
                f.push(("minlen".into(), s.minlen.to_string()));
                f.push(("maxlen".into(), s.maxlen.to_string()));
                f.push(("unit".into(), repr_str(&s.unit)));
                f.push(("examples".into(), repr_strs(&s.examples)));
                f.push(("single".into(), bl(s.single)));
                f.push(("is_seq".into(), bl(s.is_seq)));
            }
            Schema::List(s) => {
                f.push(("elems".into(), repr_lits(&s.elems)));
                f.push(("minlen".into(), s.minlen.to_string()));
                f.push(("maxlen".into(), s.maxlen.to_string()));
                f.push(("is_seq".into(), bl(s.is_seq)));
                f.push(("numeric".into(), bl(s.numeric)));
            }
            Schema::Dict(s) => {
                f.push(("variants".into(), dict_repr(&s.variants)));
                f.push(("lists".into(), Lit::List(s.lists.iter().map(|l| Lit::List(l.iter().map(|t| Lit::Str(t.clone())).collect())).collect()).py_repr()));
                f.push(("pool".into(), dict_repr(&s.pool)));
                f.push(("extra".into(), repr_strs(&s.extra)));
                f.push(("reuse".into(), repr_lits(&s.reuse)));
            }
            Schema::Record(s) => {
                let d: Vec<(Lit, Lit)> = s
                    .fields
                    .iter()
                    .map(|(k, f)| {
                        let v = match f {
                            Field::Int(lo, hi) => Lit::Tuple(vec![Lit::Str("int".into()), lo.clone(), hi.clone()]),
                            Field::Choice(c) => Lit::Tuple(vec![Lit::Str("choice".into()), Lit::List(c.iter().map(|t| Lit::Str(t.clone())).collect())]),
                        };
                        (Lit::Str(k.clone()), v)
                    })
                    .collect();
                f.push(("fields".into(), Lit::Dict(d).py_repr()));
                f.push(("examples".into(), repr_lits(&s.examples)));
            }
            Schema::NumTemplate(s) => {
                f.push(("template".into(), repr_str(&s.template)));
                f.push(("nslots".into(), s.nslots.to_string()));
                f.push(("lo".into(), s.lo.to_string()));
                f.push(("hi".into(), s.hi.to_string()));
                f.push(("examples".into(), repr_strs(&s.examples)));
            }
            Schema::Template(s) => {
                f.push(("examples".into(), repr_lits(&s.examples)));
                f.push(("lists".into(), Lit::List(s.lists.iter().map(|l| Lit::List(l.iter().map(|t| Lit::Str(t.clone())).collect())).collect()).py_repr()));
            }
        }
        f.sort();
        f
    }
}

// ============================================================================================ the reader
fn starts_char_letter(u: &str) -> bool { u.starts_with("char") || u.starts_with("letter") }

/// The narrowest schema consistent with the text and its examples, with the examples.
pub fn infer_schema(brief: &str, probe_help: &str) -> R<(Schema, Vec<Lit>)> {
    let ex_help: Vec<Lit> = find_examples(probe_help).into_iter().filter(|v| !is_placeholder(v)).collect();
    let ex_brief: Vec<Lit> = find_examples(brief).into_iter().filter(|v| !is_placeholder(v)).collect();
    let mut examples = ex_help.clone();
    examples.extend(ex_brief.iter().filter(|e| !py_in(&ex_help, e)).cloned());
    let text = format!("{probe_help} . {brief}");
    let strip_json = |t: &str| rx(15).sub_lit(t, " ", 0);
    let mut lists = token_lists(&strip_json(probe_help));
    lists.extend(token_lists(&strip_json(brief)));
    let lr = length_range(probe_help).or_else(|| length_range(brief));

    let dicts: Vec<&Vec<(Lit, Lit)>> = examples.iter().filter_map(|e| if let Lit::Dict(d) = e { Some(d) } else { None }).collect();
    if !dicts.is_empty() && (dicts.iter().any(|e| e.len() >= 2) || dicts.iter().all(|e| e.iter().any(|(_, v)| is_int(v)))) {
        let nr = number_range(probe_help).or_else(|| number_range(brief)).unwrap_or((-10, 10));
        let mut fields: Vec<(String, Field)> = Vec::new();
        for e in &dicts {
            for (k, v) in e.iter() {
                let Lit::Str(k) = k else { unreachable!("JSON keys are strs") };
                let pos = fields.iter().position(|(a, _)| a == k);
                if let Lit::Int(v) = v {
                    let f = Field::Int(Lit::Int(nr.0.min(*v)), Lit::Int(nr.1.max(*v)));
                    match pos {
                        Some(i) => fields[i].1 = f,
                        None => fields.push((k.clone(), f)),
                    }
                } else if let (Lit::Str(v), None) = (v, pos) {
                    let l = lists.iter().find(|l| l.contains(v)).cloned().unwrap_or_else(|| vec![v.clone()]);
                    fields.push((k.clone(), Field::Choice(l)));
                }
            }
        }
        let exs: Vec<Lit> = dicts.iter().map(|d| Lit::Dict((*d).clone())).collect();
        return Ok((Schema::Record(RecordSchema { b: Base::default(), fields, examples: exs }), examples));
    }

    if !dicts.is_empty() {
        let mut variants: Vec<(Lit, Vec<Lit>)> = Vec::new();
        for e in &examples {
            if let Lit::Dict(d) = e {
                for (k, v) in d {
                    setdefault(&mut variants, k).push(v.clone());
                }
            }
        }
        let mut all = find_examples(brief);
        all.extend(find_examples(probe_help));
        for e in &all {
            if let Lit::Dict(d) = e {
                for (k, _) in d {
                    setdefault(&mut variants, k);
                }
            }
        }
        let strs: Vec<String> = examples.iter().filter_map(|e| e.as_str().map(String::from)).collect();
        let s = DictSchema {
            b: Base::default(),
            pool: variants.clone(),
            variants,
            lists: lists.iter().filter(|l| l.len() >= 2).cloned().collect(),
            extra: strs.iter().filter(|e| !is_placeholder(&Lit::Str((*e).clone()))).cloned().collect(),
            reuse: vec![],
        };
        return Ok((Schema::Dict(s), examples));
    }

    let lst_ex: Vec<&Vec<Lit>> = examples.iter().filter_map(|e| if let Lit::List(v) = e { Some(v) } else { None }).collect();
    if !lst_ex.is_empty() {
        let seen: Vec<Lit> = lst_ex.iter().flat_map(|e| e.iter().cloned()).collect();
        let numeric = seen.iter().all(is_int);
        let mut elems: Option<Vec<Lit>> = None;
        for l in &lists {
            let vals: Vec<Lit> = if numeric {
                l.iter().filter_map(|t| as_number(t)).map(Lit::Int).collect()
            } else {
                l.iter().map(|t| Lit::Str(t.clone())).collect()
            };
            if vals.len() >= 2 {
                // set(seen) <= set(vals)
                for s in &seen {
                    py_hash(s)?;
                }
                if seen.iter().all(|s| py_in(&vals, s)) && elems.as_ref().map_or(true, |e| vals.len() < e.len()) {
                    elems = Some(vals);
                }
            }
        }
        let elems = match elems {
            Some(e) => e,
            None => {
                let nr = if numeric { number_range(&text) } else { None };
                match nr {
                    Some((a, b)) if b - a <= 2000 => (a..=b).map(Lit::Int).collect(),
                    _ => {
                        let mut set: PySet<Lit> = PySet::new();
                        for s in &seen {
                            let h = py_hash(s)?;
                            set.add(s.clone(), h, &py_eq);
                        }
                        let mut v: Vec<Lit> = set.items().cloned().collect();
                        v.sort_by_key(py_str);
                        v
                    }
                }
            }
        };
        let (lo, hi) = match &lr {
            Some(r) => (r.0, r.1),
            None => (1, lst_ex.iter().map(|e| e.len() as i64).max().unwrap() + 4),
        };
        return Ok((Schema::List(ListSchema::new(elems, lo, hi)), examples));
    }

    let nr = number_range(probe_help).or_else(|| if !ex_help.iter().any(|e| matches!(e, Lit::Str(_))) { number_range(brief) } else { None });
    let str_ex: Vec<String> = examples.iter().filter_map(|e| e.as_str().map(String::from)).collect();
    let int_ex = examples.iter().any(is_int);
    if (nr.is_some() || int_ex) && str_ex.is_empty() {
        return Ok((
            match nr {
                Some((a, b)) => Schema::Int(IntSchema { b: Base::default(), lo: a, hi: b, stated: true }),
                None => Schema::Int(IntSchema { b: Base::default(), lo: -100, hi: 100, stated: false }),
            },
            examples,
        ));
    }
    if !str_ex.is_empty() && str_ex.iter().all(|e| rx(16).fullmatch(e).is_some()) {
        let e0 = &str_ex[0];
        let k = rx(13).findall0(e0).len() as i64;
        let nr = number_range(probe_help).or_else(|| number_range(brief)).unwrap_or((-100, 100));
        let s = NumTemplateSchema { b: Base::default(), template: rx(13).sub_lit(e0, "\x01", 0), nslots: k, lo: nr.0, hi: nr.1, examples: str_ex.clone() };
        return Ok((Schema::NumTemplate(s), examples));
    }
    if !str_ex.is_empty() || rx(17).is_match(&text) {
        let ex_chars: BTreeSet<char> = str_ex.iter().flat_map(|e| e.chars()).collect();
        let classes = char_classes(probe_help).or_else(|| char_classes(brief));
        let mut vocab: Vec<String> = vec![];
        let mut seps: Vec<String> = vec![];
        let mut unit = "chars".to_string();
        let mut best: Option<&Vec<String>> = None;
        for l in &lists {
            if l.iter().all(|t| clen(t) == 1) {
                if !str_ex.is_empty() && ex_chars.iter().all(|c| l.contains(&c.to_string())) && best.map_or(true, |b| l.len() < b.len()) {
                    best = Some(l);
                }
            } else {
                let words: Vec<String> = str_ex.iter().flat_map(|e| rx(18).split(e)).filter(|w| !w.is_empty()).collect();
                if !words.is_empty() && words.iter().all(|w| l.contains(w)) && best.map_or(true, |b| l.len() > b.len()) {
                    best = Some(l);
                }
            }
        }
        if let Some(b) = best {
            vocab = b.clone();
            if !b.iter().all(|t| clen(t) == 1) {
                let sc: BTreeSet<char> = str_ex.iter().flat_map(|e| e.chars()).filter(|c| !(c.is_alphanumeric() || *c == '\'')).collect();
                seps = sc.iter().map(|c| c.to_string()).collect();
                if seps.is_empty() {
                    seps = vec![" ".into()];
                }
                if rx(19).is_match(&text) && !seps.iter().any(|s| s == "-") {
                    seps.push("-".into());
                }
                if rx(20).is_match(&text) && !seps.iter().any(|s| s == " ") {
                    seps.push(" ".into());
                }
                unit = match &lr {
                    Some(r) if starts_char_letter(&r.2) => "chars".into(),
                    Some(_) => "tokens".into(),
                    None => "chars".into(),
                };
            }
        } else if let Some(cl) = &classes {
            let mut all: BTreeSet<String> = cl.items().cloned().collect();
            all.extend(ex_chars.iter().map(|c| c.to_string()));
            vocab = all.into_iter().collect();
        } else if !ex_chars.is_empty() {
            vocab = ex_chars.iter().map(|c| c.to_string()).collect();
        }
        let (lo, hi) = match &lr {
            Some(r) => (r.0, r.1),
            None => (1, str_ex.iter().map(|e| clen(e) as i64).chain([8]).max().unwrap() + 4),
        };
        if unit == "chars" && lr.as_ref().is_some_and(|r| !starts_char_letter(&r.2)) && !vocab.is_empty() && !vocab.iter().all(|t| clen(t) == 1) {
            unit = "tokens".into();
        }
        let ex: Vec<Lit> = str_ex.iter().map(|e| Lit::Str(e.clone())).collect();
        return Ok((Schema::Str(StrSchema::new(vocab, lo, hi, seps, &unit, &ex)), examples));
    }
    Ok((
        match nr {
            Some((a, b)) => Schema::Int(IntSchema { b: Base::default(), lo: a, hi: b, stated: true }),
            None => Schema::Int(IntSchema { b: Base::default(), lo: -100, hi: 100, stated: false }),
        },
        examples,
    ))
}

fn first_n(s: &str, n: usize) -> String { s.chars().take(n).collect() }

/// Confirm the schema's boundaries with probes it predicts to be invalid (free when refused).
pub fn free_validate(h: &mut Harness, schema: &mut Schema, log: &mut Vec<String>, observe: &mut dyn FnMut(Lit, Lit)) -> R<()> {
    for (what, probe) in schema.expected_invalid()? {
        let r = h.probe(&probe);
        let pj = dumps(&probe)?;
        match r {
            Probe::Invalid(msg) => {
                schema.base_mut().invalid.add(key_r(&probe)?);
                log.push(format!("free validation: {what} {pj} refused (not counted): {msg}"));
                refine_from_message(schema, &msg);
            }
            Probe::Ok(y) => {
                log.push(format!("free validation: {what} {pj} was ACCEPTED (counted); schema widened"));
                schema.widen(&probe);
                observe(probe.clone(), y);
                if what.starts_with("not-") {
                    break;
                }
            }
            Probe::Budget(m) => {
                log.push(format!("free validation: {what} {pj}: budget {}", first_n(&m, 80)));
                break;
            }
            Probe::Error(m) => log.push(format!("free validation: {what} {pj}: error {}", first_n(&m, 80))),
        }
    }
    Ok(())
}

/// A refusal message often restates the format; tighten the schema with any range or length it gives.
pub fn refine_from_message(schema: &mut Schema, msg: &str) {
    if let Schema::Int(s) = schema {
        if let Some(nr) = number_range(msg) {
            if (nr.0 as i128) >= s.lo as i128 - 1_000_000_000 {
                s.lo = nr.0;
                s.hi = nr.1;
            }
        }
    }
    if let Schema::Str(s) = schema {
        if s.single && s.chars.as_ref().is_some_and(|c| !c.is_empty()) {
            if let Some(cc) = char_classes(msg) {
                let ch = s.chars.as_ref().unwrap();
                let minus = ch.items().any(|k| !shas(&cc, k));
                let inter = ch.items().any(|k| shas(&cc, k));
                if minus && inter {
                    s.vocab.retain(|t| shas(&cc, t));
                    let n = sand(ch, &cc);
                    s.chars = Some(n);
                }
            }
        }
    }
    let lr = || length_range(msg).filter(|lr| lr.1 >= 1);
    match schema {
        Schema::List(s) => {
            if let Some(lr) = lr() {
                s.minlen = lr.0;
                s.maxlen = lr.1;
            }
        }
        Schema::Str(s) => {
            if let Some(lr) = lr() {
                if s.unit == "chars" || !starts_char_letter(&lr.2) {
                    s.minlen = lr.0;
                    s.maxlen = lr.1;
                }
            }
        }
        _ => {}
    }
}

/// A refused probe within the length bounds whose symbols were never seen in an accepted probe
/// makes those symbols suspects; they are dropped from the alphabet. Err where Python raises
/// (callers ignore it, as they catch the exception).
pub fn learn_refusal(schema: &mut Schema, x: &Lit, msg: &str) -> Result<(), ()> {
    let k = key_r(x).map_err(|_| ())?;
    schema.base_mut().invalid.add(k);
    refine_from_message(schema, msg);
    let vs = schema.base().valid_seen.clone();
    match (schema, x) {
        (Schema::Str(s), Lit::Str(xs)) if s.single && s.minlen <= clen(xs) as i64 && clen(xs) as i64 <= s.maxlen => {
            let seen: HashSet<char> = vs.iter().filter_map(|v| v.as_str()).flat_map(|v| v.chars()).collect();
            let sus: HashSet<String> = xs.chars().filter(|c| !seen.contains(c)).map(|c| c.to_string()).collect();
            if !sus.is_empty() && s.vocab.iter().any(|t| !sus.contains(t)) {
                s.vocab.retain(|t| !sus.contains(t));
                s.chars = Some(sset(s.vocab.iter().cloned()));
            }
        }
        (Schema::List(s), Lit::List(xl)) if s.minlen <= xl.len() as i64 && xl.len() as i64 <= s.maxlen => {
            let mut seen = HashSet::new();
            for v in &vs {
                if let Lit::List(l) = v {
                    for e in l {
                        seen.insert(dumps(e).map_err(|_| ())?);
                    }
                }
            }
            let mut sus = HashSet::new();
            for e in xl {
                let d = dumps(e).map_err(|_| ())?;
                if !seen.contains(&d) {
                    sus.insert(d);
                }
            }
            if !sus.is_empty() && sus.len() < s.elems.len() {
                let mut keep = Vec::new();
                for e in &s.elems {
                    if !sus.contains(&dumps(e).map_err(|_| ())?) {
                        keep.push(e.clone());
                    }
                }
                s.elems = keep;
            }
        }
        _ => {}
    }
    Ok(())
}

// ============================================================================================ poc_dm_solve / m2_solve
/// v1's typed reader with crash safety and a template generator from literal examples
/// (`poc_dm_solve.perceive`, which `m2_solve.perceive` calls). Returns (schema, template, examples).
pub fn perceive(info: &Info, h: &mut Harness, log: &mut Vec<String>, observe: &mut dyn FnMut(Lit, Lit)) -> (Schema, Schema, Vec<Lit>) {
    let (brief, help) = (info.brief.as_str(), info.probe_help.as_str());
    let mut examples: Vec<Lit> = find_examples(help).into_iter().chain(find_examples(brief)).filter(|v| !is_placeholder(v)).collect();
    let mut lists = token_lists(help);
    lists.extend(token_lists(brief));
    let mut schema = match infer_schema(brief, help) {
        Ok((s, ex2)) => {
            if !ex2.is_empty() {
                examples = ex2;
            }
            s
        }
        Err(e) => {
            log.push(format!("perception: v1 reader failed ({}: {}); template schema", e.ty, first_n(&e.msg, 80)));
            Schema::Template(TemplateSchema::new(&examples, &lists))
        }
    };
    let template = Schema::Template(TemplateSchema::new(&examples, &lists));
    if let Err(e) = free_validate(h, &mut schema, log, observe) {
        log.push(format!("perception: free validation failed ({}); continuing", e.ty));
    }
    (schema, template, examples)
}

/// `poc_dm_solve.candidate_inputs(schema, template, rng, n)`.
pub fn candidate_inputs(schema: &Schema, template: &Schema, rng: &mut Random, n: i64) -> Vec<Lit> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut srcs = Vec::new();
    if let Ok(c) = schema.candidates_e(rng, n) {
        srcs.push(c);
    }
    if let Ok(c) = template.candidates_e(rng, n.div_euclid(2)) {
        srcs.push(c);
    }
    let is_tpl = matches!(schema, Schema::Template(_));
    for src in srcs {
        for c in src {
            match schema.ok_r(&c) {
                Err(()) => continue,
                Ok(false) if !is_tpl && !matches!(schema.kind(), "dict" | "record") => continue,
                _ => {}
            }
            if seen.insert(key(&c)) {
                out.push(c);
            }
        }
    }
    out
}

pub const POOL_N: i64 = 48;

/// `poc_dm_solve.make_pool(schema, template, examples, rng, n)`: a fixed pool of edges, literal
/// examples, templated variants and random draws, stratified by size.
pub fn make_pool(schema: &Schema, template: &Schema, examples: &[Lit], rng: &mut Random, n: i64) -> Vec<Lit> {
    let cands0 = candidate_inputs(schema, template, rng, 6 * n);
    let edges: Vec<Lit> = match schema {
        Schema::Int(s) => [s.lo, s.hi, 0, 1, -1, (s.lo + s.hi).div_euclid(2)].into_iter().filter(|v| s.lo <= *v && *v <= s.hi).map(Lit::Int).collect(),
        Schema::Str(s) if !s.vocab.is_empty() && s.single => {
            let v = &s.vocab;
            let (lo, hi) = (1.max(s.minlen), s.maxlen);
            let picks: Vec<String> = if v.len() <= 6 {
                v.clone()
            } else {
                let mut ix = rng.sample_indices(v.len(), 6).unwrap();
                ix.sort();
                ix.iter().map(|&i| v[i].clone()).collect()
            };
            let mut e: Vec<Lit> = picks.iter().map(|c| Lit::Str(rep_str(c, lo))).collect();
            e.extend(picks.iter().take(3).map(|c| Lit::Str(rep_str(c, hi))));
            e.push(Lit::Str((0..hi.max(0) as usize).map(|i| v[i % v.len()].as_str()).collect()));
            e
        }
        Schema::List(s) if !s.elems.is_empty() => {
            let ev = &s.elems;
            let (lo, hi) = (1.max(s.minlen), s.maxlen);
            let picks: Vec<Lit> = if ev.len() <= 6 { ev.clone() } else { ev[..3].iter().chain(&ev[ev.len() - 3..]).cloned().collect() };
            let mut e: Vec<Lit> = picks.iter().map(|x| Lit::List(rep_lit(x, lo))).collect();
            e.extend(picks.iter().take(3).map(|x| Lit::List(rep_lit(x, hi))));
            e.push(Lit::List((0..hi.max(0) as usize).map(|i| ev[i % ev.len()].clone()).collect()));
            e
        }
        _ => vec![],
    };
    let exs: Vec<Lit> = examples.iter().filter(|e| schema.ok(e)).cloned().collect();
    let mut pool = Vec::new();
    let mut seen = HashSet::new();
    for c in exs.iter().chain(&edges) {
        let k = key(c);
        if !seen.contains(&k) && !matches!(c, Lit::None) && schema.ok(c) {
            seen.insert(k);
            pool.push(c.clone());
        }
    }
    let mut cands = cands0;
    rng.shuffle(&mut cands);
    let mut buckets: HashMap<usize, Vec<Lit>> = HashMap::new();
    for c in cands {
        buckets.entry(clen(&key(&c)) / 3).or_default().push(c);
    }
    let mut keys: Vec<usize> = buckets.keys().copied().collect();
    keys.sort();
    let mut order = Vec::new();
    while keys.iter().any(|k| !buckets[k].is_empty()) {
        for k in &keys {
            if let Some(x) = buckets.get_mut(k).unwrap().pop() {
                order.push(x);
            }
        }
    }
    let edge_part = pool;
    let mut rest = Vec::new();
    for c in order {
        if (edge_part.len() + rest.len()) as i64 >= n {
            break;
        }
        let k = key(&c);
        if seen.insert(k) {
            rest.push(c);
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < edge_part.len() || j < rest.len() {
        if i < edge_part.len() {
            out.push(edge_part[i].clone());
            i += 1;
        }
        for _ in 0..2 {
            if j < rest.len() {
                out.push(rest[j].clone());
                j += 1;
            }
        }
    }
    out.truncate((n.max(0) as usize).max(edge_part.len()));
    out
}

/// `poc_dm_solve.replay_probes(schema, pool, examples, rng, n)`: the schema's first probe, then
/// the pool in its order (unique by key). `rng` and `n` are unused, as in Python.
pub fn replay_probes(schema: &Schema, pool: &[Lit], examples: &[Lit], _rng: &mut Random, _n: i64) -> Vec<Lit> {
    let fp = schema.first_probe_e(examples).unwrap_or(None);
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for x in fp.iter().chain(pool) {
        if seen.insert(key(x)) {
            out.push(x.clone());
        }
    }
    out
}

/// `m2_solve.literal_examples(info)`.
pub fn literal_examples(info: &Info) -> Vec<Lit> {
    let mut out: Vec<Lit> = Vec::new();
    for text in [&info.probe_help, &info.brief] {
        for v in find_examples(text) {
            if !is_placeholder(&v) && !py_in(&out, &v) {
                out.push(v);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values printed by CPython 3.12.4 with PYTHONHASHSEED=0.
    #[test]
    fn readers_match_python() {
        assert_eq!(number_range("numbers from 1 to 12 letters"), Some((1, 12)));
        assert_eq!(number_range("pick from 1 to 12 letters"), Some((1, 1)));
        assert_eq!(length_range("a string of 1 to 10 presses using A, B and C"), Some((1, 10, "presses".into())));
        assert_eq!(token_lists("a string of 1 to 10 presses using A, B and C, e.g. \"ABCA\""), vec![vec!["A".to_string(), "B".into(), "C".into()]]);
        assert_eq!(words_to_number("one hundred and five"), Some(105));
        assert_eq!(key(&Lit::Dict(vec![(Lit::Str("b".into()), Lit::Int(1)), (Lit::Str("a".into()), Lit::List(vec![]))])), "{\"a\": [], \"b\": 1}");
        assert!(key_r(&Lit::Dict(vec![(Lit::Str("b".into()), Lit::Int(1)), (Lit::Int(1), Lit::Int(2))])).is_err());
    }
}
