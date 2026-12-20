//! Python literals: the text form of every discovery tree, value and environment (`repr` and
//! `ast.literal_eval` in the Python reference). The parser accepts what `repr` writes (and the
//! literal forms `literal_eval` takes for these types); `py_repr` writes exactly what Python's
//! `repr` writes, which the repr-keyed canonical forms of the M2 layer depend on (spec §6.6).

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lit {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Tuple(Vec<Lit>),
    List(Vec<Lit>),
    Dict(Vec<(Lit, Lit)>),
}

impl Lit {
    pub fn as_str(&self) -> Option<&str> {
        if let Lit::Str(s) = self { Some(s) } else { None }
    }
    pub fn items(&self) -> Option<&[Lit]> {
        match self {
            Lit::Tuple(v) | Lit::List(v) => Some(v),
            _ => None,
        }
    }
    /// The head of a tree node: the first element of a tuple when it is a str.
    pub fn head(&self) -> Option<&str> {
        match self {
            Lit::Tuple(v) => v.first().and_then(|h| h.as_str()),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Result<Lit, String> {
        let mut p = Parser { s: s.as_bytes(), src: s, i: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("trailing text at {}", p.i));
        }
        Ok(v)
    }

    /// Python `repr`.
    pub fn py_repr(&self) -> String {
        let mut out = String::new();
        self.write_repr(&mut out);
        out
    }

    pub fn write_repr(&self, out: &mut String) {
        match self {
            Lit::None => out.push_str("None"),
            Lit::Bool(true) => out.push_str("True"),
            Lit::Bool(false) => out.push_str("False"),
            Lit::Int(i) => { let _ = write!(out, "{i}"); }
            Lit::Str(s) => write_str_repr(s, out),
            Lit::Tuple(v) => {
                out.push('(');
                for (k, x) in v.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    x.write_repr(out);
                }
                if v.len() == 1 { out.push(','); }
                out.push(')');
            }
            Lit::List(v) => {
                out.push('[');
                for (k, x) in v.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    x.write_repr(out);
                }
                out.push(']');
            }
            Lit::Dict(v) => {
                out.push('{');
                for (k, (a, b)) in v.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    a.write_repr(out);
                    out.push_str(": ");
                    b.write_repr(out);
                }
                out.push('}');
            }
        }
    }
}

/// Python's `str.__repr__`: single quotes unless the string holds `'` and no `"`; `\\`, the quote,
/// `\t \n \r` escaped; other non-printable characters as `\xhh`, `\uhhhh`, `\Uhhhhhhhh`. Printable
/// non-ASCII characters are written as they are (spec O3: Python's `isprintable` is approximated by
/// "not a control character").
pub fn write_str_repr(s: &str, out: &mut String) {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == q => { out.push('\\'); out.push(c); }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => { let _ = write!(out, "\\x{:02x}", c as u32); }
            c if (0x80..0xa0).contains(&(c as u32)) => { let _ = write!(out, "\\x{:02x}", c as u32); }
            c => out.push(c),
        }
    }
    out.push(q);
}

struct Parser<'a> {
    s: &'a [u8],
    src: &'a str,
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> { self.s.get(self.i).copied() }
    fn err<T>(&self, m: &str) -> Result<T, String> { Err(format!("{m} at {}", self.i)) }

    fn value(&mut self) -> Result<Lit, String> {
        self.ws();
        match self.peek() {
            None => self.err("unexpected end"),
            Some(b'(') => {
                self.i += 1;
                let (items, trailing) = self.seq(b')')?;
                if items.len() == 1 && !trailing {
                    Ok(items.into_iter().next().unwrap())
                } else {
                    Ok(Lit::Tuple(items))
                }
            }
            Some(b'[') => {
                self.i += 1;
                Ok(Lit::List(self.seq(b']')?.0))
            }
            Some(b'{') => {
                self.i += 1;
                let mut out = Vec::new();
                loop {
                    self.ws();
                    if self.peek() == Some(b'}') { self.i += 1; break; }
                    let k = self.value()?;
                    self.ws();
                    if self.peek() != Some(b':') { return self.err("expected ':'"); }
                    self.i += 1;
                    let v = self.value()?;
                    out.push((k, v));
                    self.ws();
                    match self.peek() {
                        Some(b',') => { self.i += 1; }
                        Some(b'}') => { self.i += 1; break; }
                        _ => return self.err("expected ',' or '}'"),
                    }
                }
                Ok(Lit::Dict(out))
            }
            Some(b'\'') | Some(b'"') => self.string(),
            Some(c) if c == b'-' || c == b'+' || c.is_ascii_digit() => {
                let st = self.i;
                self.i += 1;
                while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'_') { self.i += 1; }
                let t: String = self.src[st..self.i].chars().filter(|&c| c != '_').collect();
                t.parse::<i64>().map(Lit::Int).map_err(|e| format!("bad int {t}: {e}"))
            }
            Some(_) => {
                for (w, v) in [("True", Lit::Bool(true)), ("False", Lit::Bool(false)), ("None", Lit::None)] {
                    if self.src[self.i..].starts_with(w) {
                        self.i += w.len();
                        return Ok(v);
                    }
                }
                self.err("unexpected character")
            }
        }
    }

    /// Items up to `close`; returns whether a trailing comma was seen.
    fn seq(&mut self, close: u8) -> Result<(Vec<Lit>, bool), String> {
        let mut out = Vec::new();
        let mut trailing = false;
        loop {
            self.ws();
            if self.peek() == Some(close) { self.i += 1; break; }
            out.push(self.value()?);
            trailing = false;
            self.ws();
            match self.peek() {
                Some(b',') => { self.i += 1; trailing = true; }
                Some(c) if c == close => { self.i += 1; break; }
                _ => return self.err("expected ',' or a closing bracket"),
            }
        }
        Ok((out, trailing))
    }

    fn string(&mut self) -> Result<Lit, String> {
        let q = self.s[self.i];
        self.i += 1;
        let mut out = String::new();
        loop {
            let rest = &self.src[self.i..];
            let mut it = rest.char_indices();
            let Some((_, c)) = it.next() else { return self.err("unterminated string") };
            if c as u32 == q as u32 {
                self.i += 1;
                break;
            }
            if c != '\\' {
                out.push(c);
                self.i += c.len_utf8();
                continue;
            }
            self.i += 1;
            let Some(e) = self.src[self.i..].chars().next() else { return self.err("bad escape") };
            self.i += e.len_utf8();
            match e {
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'a' => out.push('\x07'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'v' => out.push('\x0b'),
                '\n' => {}
                'x' | 'u' | 'U' => {
                    let n = match e { 'x' => 2, 'u' => 4, _ => 8 };
                    let h = self.src.get(self.i..self.i + n).ok_or("short escape")?;
                    let v = u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                    out.push(char::from_u32(v).ok_or("bad code point")?);
                    self.i += n;
                }
                '0'..='7' => {
                    let mut v = e as u32 - '0' as u32;
                    for _ in 0..2 {
                        match self.peek() {
                            Some(d @ b'0'..=b'7') => { v = v * 8 + (d - b'0') as u32; self.i += 1; }
                            _ => break,
                        }
                    }
                    out.push(char::from_u32(v).ok_or("bad octal")?);
                }
                other => { out.push('\\'); out.push(other); }
            }
        }
        Ok(Lit::Str(out))
    }
}

impl Lit {
    /// `json.loads(s)` as a literal (arrays as lists, objects as dicts).
    pub fn parse_json(s: &str) -> Lit { from_json(&serde_json::from_str(s).unwrap_or_else(|e| panic!("json {s}: {e}"))) }
}

/// Spec O1 and O3, checked loudly where world inputs are built: every int has |v| < 10^18 and every
/// str is ASCII (the domain the phase 2 gate covers).
pub fn assert_input_domain(v: &Lit) {
    match v {
        Lit::Int(i) => assert!(i.unsigned_abs() < 1_000_000_000_000_000_000, "input int {i} outside |v| < 10^18 (spec O1)"),
        Lit::Str(s) => assert!(s.is_ascii(), "input str {s:?} is not ASCII (spec O3)"),
        Lit::List(x) | Lit::Tuple(x) => x.iter().for_each(assert_input_domain),
        Lit::Dict(d) => d.iter().for_each(|(k, x)| { assert_input_domain(k); assert_input_domain(x) }),
        Lit::None | Lit::Bool(_) => {}
    }
}

/// A JSON value (serde_json) as a literal: arrays as lists, objects as dicts (keys as str). Fails
/// loudly (panics) on a number that is not an i64: the discovery language has no floats, and a
/// silent None would hide a bad input.
pub fn from_json(v: &serde_json::Value) -> Lit {
    use serde_json::Value as J;
    match v {
        J::Null => Lit::None,
        J::Bool(b) => Lit::Bool(*b),
        J::Number(n) => Lit::Int(n.as_i64().unwrap_or_else(|| panic!("from_json: {n} is not an i64"))),
        J::String(s) => Lit::Str(s.clone()),
        J::Array(a) => Lit::List(a.iter().map(from_json).collect()),
        J::Object(o) => Lit::Dict(o.iter().map(|(k, v)| (Lit::Str(k.clone()), from_json(v))).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for s in [
            "('ite_s', ('vowel', ('var', 'x')), ('cat', ('var', 'x'), ('const', 'way')), ('const', \"it's\"))",
            "('scan_vis', (False, True, 0), {'A': (('not', ('var', 's0')),), 1: ()})",
            "('scan_hid', -3, ('var', 's'), None, ((True, 'candy'), (False, 'wait')), 'steps')",
            "[]", "()", "(1,)", "{}", "'a\\\\b\\n\\t\\x00'", "-17", "[['a'], [1, 2]]",
        ] {
            let l = Lit::parse(s).unwrap();
            assert_eq!(l.py_repr(), s, "{s}");
        }
        assert_eq!(Lit::parse("(5)").unwrap(), Lit::Int(5));
        assert_eq!(Lit::parse("\"a'b\"").unwrap().py_repr(), "\"a'b\"");
        assert_eq!(Lit::Str("a'b\"".into()).py_repr(), "'a\\'b\"'");
    }
}
