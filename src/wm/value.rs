//! Typed values as the world model reads them: the values of the data shards (ints,
//! strings, bools, lists, failures) and their fixed-length features, the value encoder's input.
//! Digit- and character-level summaries, kept small: the encoder learns everything past them.
//!
//! Features (`VAL_DIM` = 180): the kind (6: failed, none, bool, int, str, list); an int block (19:
//! sign, signed log, small-value flags, divisibility, the low 10 bits of |x|); the bool (1); a str
//! block (79: length, a case-folded character bag, the first four and last two characters); a list
//! block (75: length, element kinds, int statistics and order, the first four ints, the character
//! bag of its strings, the inner lengths).

use serde_json::Value as J;

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    /// A failed evaluation (JSON null in the shards).
    Fail,
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<Val>),
}

impl Val {
    pub fn from_json(j: &J) -> Val {
        match j {
            J::Null => Val::Fail,
            J::Bool(b) => Val::Bool(*b),
            J::Number(n) => Val::Int(n.as_i64().unwrap_or_else(|| n.as_f64().map_or(0, |f| f.clamp(i64::MIN as f64, i64::MAX as f64) as i64))),
            J::String(s) => Val::Str(s.clone()),
            J::Array(a) => Val::List(a.iter().map(Val::from_json).collect()),
            J::Object(_) => Val::None,
        }
    }
}

const N_KIND: usize = 6;
const INT_DIM: usize = 19;
const CHAR_BAG: usize = 39;
const CHAR_POS: usize = 6;
const STR_DIM: usize = 3 + CHAR_BAG + 1 + 6 * CHAR_POS;
const LIST_DIM: usize = 2 + 4 + 5 + 3 + 4 * 5 + CHAR_BAG + 2;
pub const VAL_DIM: usize = N_KIND + INT_DIM + 1 + STR_DIM + LIST_DIM;

/// sign(x)·ln(1 + |x|) / 15: about ±1 at |x| = 3·10⁶.
fn slog(x: f64) -> f32 {
    (x.signum() * (1.0 + x.abs()).ln() / 15.0) as f32
}

fn int_block(x: i64, o: &mut [f32]) {
    let a = x.unsigned_abs();
    o[0] = (x.signum()) as f32;
    o[1] = slog(x as f64);
    o[2] = (x == 0) as u8 as f32;
    o[3] = (a == 1) as u8 as f32;
    o[4] = (a < 10) as u8 as f32;
    o[5] = (a < 100) as u8 as f32;
    o[6] = (a % 2 == 0) as u8 as f32;
    o[7] = (a % 3 == 0) as u8 as f32;
    o[8] = (a % 5 == 0) as u8 as f32;
    for b in 0..10 {
        o[9 + b] = ((a >> b) & 1) as f32;
    }
}

/// The character bag slot: 26 letters (case-folded), 10 digits, space, punctuation, other.
fn char_slot(c: char) -> usize {
    match c {
        'a'..='z' => c as usize - 'a' as usize,
        'A'..='Z' => c as usize - 'A' as usize,
        '0'..='9' => 26 + c as usize - '0' as usize,
        ' ' => 36,
        c if c.is_ascii_punctuation() => 37,
        _ => 38,
    }
}

fn char_bag<'a>(chars: impl Iterator<Item = char>, o: &mut [f32]) -> usize {
    let mut n = 0;
    for c in chars {
        o[char_slot(c)] += 1.0;
        n += 1;
    }
    if n > 0 {
        o.iter_mut().for_each(|x| *x /= n as f32);
    }
    n
}

fn char_pos(c: Option<char>, o: &mut [f32]) {
    if let Some(c) = c {
        o[0] = 1.0;
        o[1] = if c.is_ascii_alphabetic() { (char_slot(c) + 1) as f32 / 26.0 } else { 0.0 };
        o[2] = c.is_uppercase() as u8 as f32;
        o[3] = if c.is_ascii_digit() { (c as u8 - b'0' + 1) as f32 / 10.0 } else { 0.0 };
        o[4] = (c == ' ') as u8 as f32;
        o[5] = c.is_ascii_punctuation() as u8 as f32;
    }
}

fn str_block(s: &str, o: &mut [f32]) {
    let n = s.chars().count();
    o[0] = ((1.0 + n as f64).ln() / 4.0) as f32;
    o[1] = (n == 0) as u8 as f32;
    o[2] = (n == 1) as u8 as f32;
    char_bag(s.chars(), &mut o[3..3 + CHAR_BAG]);
    let up = s.chars().filter(|c| c.is_uppercase()).count();
    o[3 + CHAR_BAG] = if n > 0 { up as f32 / n as f32 } else { 0.0 };
    let base = 4 + CHAR_BAG;
    let first: Vec<char> = s.chars().take(4).collect();
    for k in 0..4 {
        char_pos(first.get(k).copied(), &mut o[base + k * CHAR_POS..base + (k + 1) * CHAR_POS]);
    }
    let last: Vec<char> = s.chars().rev().take(2).collect();
    for k in 0..2 {
        char_pos(if n > 4 { last.get(k).copied() } else { None }, &mut o[base + (4 + k) * CHAR_POS..base + (5 + k) * CHAR_POS]);
    }
}

fn list_block(l: &[Val], o: &mut [f32]) {
    let n = l.len();
    o[0] = ((1.0 + n as f64).ln() / 4.0) as f32;
    o[1] = (n == 0) as u8 as f32;
    if n == 0 {
        return;
    }
    let ints: Vec<i64> = l.iter().filter_map(|v| if let Val::Int(x) = v { Some(*x) } else { None }).collect();
    let kinds = [ints.len(), l.iter().filter(|v| matches!(v, Val::Str(_))).count(), l.iter().filter(|v| matches!(v, Val::List(_))).count(), l.iter().filter(|v| matches!(v, Val::Bool(_))).count()];
    for (k, c) in kinds.iter().enumerate() {
        o[2 + k] = *c as f32 / n as f32;
    }
    if !ints.is_empty() {
        let (mn, mx) = (*ints.iter().min().unwrap(), *ints.iter().max().unwrap());
        let mean = ints.iter().map(|&x| x as f64).sum::<f64>() / ints.len() as f64;
        for (k, x) in [mn as f64, mx as f64, mean, ints[0] as f64, *ints.last().unwrap() as f64].iter().enumerate() {
            o[6 + k] = slog(*x);
        }
        o[11] = ints.windows(2).all(|w| w[0] <= w[1]) as u8 as f32;
        o[12] = ints.windows(2).all(|w| w[0] >= w[1]) as u8 as f32;
        let mut s = ints.clone();
        s.sort_unstable();
        s.dedup();
        o[13] = (s.len() == ints.len()) as u8 as f32;
        for (k, &x) in ints.iter().take(4).enumerate() {
            let b = 14 + 5 * k;
            o[b] = 1.0;
            o[b + 1] = x.signum() as f32;
            o[b + 2] = slog(x as f64);
            o[b + 3] = (x == 0) as u8 as f32;
            o[b + 4] = (x % 2 == 0) as u8 as f32;
        }
    }
    let strs: Vec<&str> = l.iter().filter_map(|v| if let Val::Str(s) = v { Some(s.as_str()) } else { None }).collect();
    let b = 34;
    if !strs.is_empty() {
        char_bag(strs.iter().flat_map(|s| s.chars()), &mut o[b..b + CHAR_BAG]);
        let ml = strs.iter().map(|s| s.chars().count()).sum::<usize>() as f64 / strs.len() as f64;
        o[b + CHAR_BAG] = ((1.0 + ml).ln() / 4.0) as f32;
    }
    let inner: Vec<usize> = l.iter().filter_map(|v| if let Val::List(x) = v { Some(x.len()) } else { None }).collect();
    if !inner.is_empty() {
        o[b + CHAR_BAG + 1] = ((1.0 + inner.iter().sum::<usize>() as f64 / inner.len() as f64).ln() / 4.0) as f32;
    }
}

/// Append the `VAL_DIM` features of `v` to `out`.
pub fn features(v: &Val, out: &mut Vec<f32>) {
    let at = out.len();
    out.resize(at + VAL_DIM, 0.0);
    let o = &mut out[at..];
    let (ib, bb, sb, lb) = (N_KIND, N_KIND + INT_DIM, N_KIND + INT_DIM + 1, N_KIND + INT_DIM + 1 + STR_DIM);
    match v {
        Val::Fail => o[0] = 1.0,
        Val::None => o[1] = 1.0,
        Val::Bool(b) => {
            o[2] = 1.0;
            o[bb] = *b as u8 as f32;
        }
        Val::Int(x) => {
            o[3] = 1.0;
            int_block(*x, &mut o[ib..ib + INT_DIM]);
        }
        Val::Str(s) => {
            o[4] = 1.0;
            str_block(s, &mut o[sb..sb + STR_DIM]);
        }
        Val::List(l) => {
            o[5] = 1.0;
            list_block(l, &mut o[lb..lb + LIST_DIM]);
        }
    }
}

/// The hole values of an input as the shards write it: the list of hole values, or (the world input
/// form) the world's own input. `sig` names the holes' types (`int`, `str`, `bool`, `lint`, `lstr`).
pub fn holes(input: &J, sig: &[String]) -> Vec<Val> {
    let fits = |v: &J, t: &str| if t.starts_with('l') { v.is_array() } else { !v.is_array() };
    match input {
        J::Array(a) if a.len() == sig.len() && a.iter().zip(sig).all(|(v, t)| fits(v, t)) => a.iter().map(Val::from_json).collect(),
        x => vec![Val::from_json(x)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: &Val) -> Vec<f32> {
        let mut o = Vec::new();
        features(v, &mut o);
        o
    }

    #[test]
    fn features_are_fixed_length_and_distinguish_values() {
        assert_eq!(VAL_DIM, 180);
        let vals = [Val::Fail, Val::None, Val::Bool(true), Val::Bool(false), Val::Int(0), Val::Int(7), Val::Int(-7), Val::Int(1 << 40), Val::Str(String::new()), Val::Str("Way".into()), Val::Str("way".into()), Val::List(vec![]), Val::List(vec![Val::Int(1), Val::Int(2)]), Val::List(vec![Val::Int(2), Val::Int(1)]), Val::List(vec![Val::Str("ab".into())])];
        let fs: Vec<Vec<f32>> = vals.iter().map(f).collect();
        for (i, a) in fs.iter().enumerate() {
            assert_eq!(a.len(), VAL_DIM);
            assert!(a.iter().all(|x| x.is_finite() && x.abs() <= 3.0), "{:?}", vals[i]);
            for (j, b) in fs.iter().enumerate().skip(i + 1) {
                assert_ne!(a, b, "{:?} and {:?} share features", vals[i], vals[j]);
            }
        }
    }

    #[test]
    fn holes_read_both_input_forms() {
        let sig = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let j = |s: &str| serde_json::from_str::<J>(s).unwrap();
        assert_eq!(holes(&j("[3, 4]"), &sig(&["int", "int"])), vec![Val::Int(3), Val::Int(4)]);
        assert_eq!(holes(&j("[[1, 2]]"), &sig(&["lint"])), vec![Val::List(vec![Val::Int(1), Val::Int(2)])]);
        // the world's own input: a list where the one hole is a list
        assert_eq!(holes(&j("[5]"), &sig(&["lint"])), vec![Val::List(vec![Val::Int(5)])]);
        assert_eq!(holes(&j("\"ab\""), &sig(&["str"])), vec![Val::Str("ab".into())]);
        assert_eq!(holes(&j("null"), &sig(&["int"])), vec![Val::Fail]);
    }
}
