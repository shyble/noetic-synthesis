//! Runtime values of the discovery language with Python's truthiness, equality and ordering
//! (spec §1). Failure is `Option::None`, never a value.

use std::cmp::Ordering;
use std::rc::Rc;

use super::lit::Lit;

#[derive(Clone, Debug)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Str(Rc<str>),
    List(Rc<Vec<Value>>),
    Tuple(Rc<Vec<Value>>),
}

pub const BIG: i64 = 1_000_000_000;
pub const MAXSTR: usize = 64;
pub const MAXLIST: usize = 40;
pub const MAXITER: i64 = 200;

thread_local! {
    /// The empty str and the one-character ASCII strs, shared (no allocation for the commonest
    /// string results; a str's value is its content, so sharing is not observable).
    static SMALL_STRS: Vec<Rc<str>> = (0..=128u32).map(|i| if i == 128 { Rc::from("") } else { Rc::from((i as u8 as char).to_string().as_str()) }).collect();
}

/// A str value's storage: shared for the empty str and one ASCII character.
#[inline]
pub fn rc_str(s: &str) -> Rc<str> {
    let b = s.as_bytes();
    match b.len() {
        0 => SMALL_STRS.with(|t| t[128].clone()),
        1 if b[0] < 128 => SMALL_STRS.with(|t| t[b[0] as usize].clone()),
        _ => Rc::from(s),
    }
}

impl Value {
    #[inline]
    pub fn str(s: &str) -> Value { Value::Str(rc_str(s)) }
    pub fn list(v: Vec<Value>) -> Value { Value::List(Rc::new(v)) }

    /// Python `int` view: ints, and bools as 0/1 (bool is a subclass of int).
    #[inline]
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_list(&self) -> Option<&Rc<Vec<Value>>> {
        if let Value::List(l) = self { Some(l) } else { None }
    }

    /// Python truthiness.
    #[inline]
    pub fn truthy(&self) -> bool {
        match self {
            Value::Int(i) => *i != 0,
            Value::Bool(b) => *b,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) | Value::Tuple(l) => !l.is_empty(),
        }
    }

    /// The elements of an iterable (list, tuple, or the characters of a str).
    pub fn elems(&self) -> Option<Rc<Vec<Value>>> {
        match self {
            Value::List(l) | Value::Tuple(l) => Some(l.clone()),
            Value::Str(s) => Some(Rc::new(chars(s).map(|c| Value::Str(c)).collect())),
            _ => None,
        }
    }

    /// Strict structural equality with Python's type distinctions kept (int ≠ bool, list ≠ tuple):
    /// the harness's comparison of results.
    pub fn same(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.same(y))
            }
            _ => false,
        }
    }

    pub fn from_lit(l: &Lit) -> Option<Value> {
        Some(match l {
            Lit::None | Lit::Dict(_) => return None,
            Lit::Bool(b) => Value::Bool(*b),
            Lit::Int(i) => Value::Int(*i),
            Lit::Str(s) => Value::str(s),
            Lit::Tuple(v) => Value::Tuple(Rc::new(v.iter().map(Value::from_lit).collect::<Option<Vec<_>>>()?)),
            Lit::List(v) => Value::List(Rc::new(v.iter().map(Value::from_lit).collect::<Option<Vec<_>>>()?)),
        })
    }

    pub fn to_lit(&self) -> Lit {
        match self {
            Value::Int(i) => Lit::Int(*i),
            Value::Bool(b) => Lit::Bool(*b),
            Value::Str(s) => Lit::Str(s.to_string()),
            Value::List(v) => Lit::List(v.iter().map(|x| x.to_lit()).collect()),
            Value::Tuple(v) => Lit::Tuple(v.iter().map(|x| x.to_lit()).collect()),
        }
    }
}

/// Python `==` (bool and int compare numerically; lists and tuples never equal each other).
pub fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| py_eq(p, q))
        }
        _ => match (a.as_int(), b.as_int()) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

/// Python ordering (`<`); None where Python raises TypeError.
pub fn py_cmp(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Some(x.as_ref().cmp(y.as_ref())),
        (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                if !py_eq(p, q) {
                    return py_cmp(p, q);
                }
            }
            Some(x.len().cmp(&y.len()))
        }
        _ => Some(a.as_int()?.cmp(&b.as_int()?)),
    }
}

/// Python dict key lookup with the last equal key winning (`dict(pairs)`); unhashable keys fail.
pub fn dict_get_last<'a>(pairs: &'a [(Value, Value)], k: &Value) -> Result<Option<&'a Value>, ()> {
    if matches!(k, Value::List(_)) {
        return Err(());
    }
    Ok(pairs.iter().rev().find(|(kk, _)| py_eq(kk, k)).map(|(_, v)| v))
}

/// The characters of a str as one-character strs.
pub fn chars(s: &str) -> impl Iterator<Item = Rc<str>> + '_ {
    s.char_indices().map(move |(i, c)| rc_str(&s[i..i + c.len_utf8()]))
}

#[inline]
pub fn char_len(s: &str) -> usize {
    if s.is_ascii() { s.len() } else { s.chars().count() }
}

/// `s[a:b]` by code point (a, b already clamped to 0..=len).
pub fn char_slice(s: &str, a: usize, b: usize) -> &str {
    if s.is_ascii() {
        return &s[a.min(s.len())..b.min(s.len())];
    }
    let idx = |k: usize| s.char_indices().nth(k).map(|(i, _)| i).unwrap_or(s.len());
    let (x, y) = (idx(a), idx(b));
    if x >= y { "" } else { &s[x..y] }
}
