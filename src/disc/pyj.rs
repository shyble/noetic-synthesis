//! Python data as the M2 layer holds it in dicts, records and saved files (spec O14): `None`,
//! bools, ints (i64, or a big int kept as its decimal text), floats, strs, lists, tuples and
//! dicts in insertion order. `loads` is `json.loads` (object order kept, a repeated key keeps its
//! first position and takes the last value, ints stay ints, floats as Python parses them, `NaN`
//! and `Infinity` accepted); `dumps` is `json.dumps` with the default separators and
//! `ensure_ascii` (tuples as arrays, `sort_keys` and `indent` as options); `repr` is Python's.
//! serde_json is not used on this path: it sorts object keys and reads every number as a float
//! or an i64 (O14).

use super::lit::{write_str_repr, Lit};
use super::pyrt::float_repr;

#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    /// An int outside i64, as Python's decimal text (sign included).
    Big(String),
    Float(f64),
    Str(String),
    List(Vec<J>),
    Tuple(Vec<J>),
    Dict(Vec<(J, J)>),
}

impl PartialEq for J {
    /// Python `==` on these values: 1 == 1.0 == True, a list never equals a tuple, dicts compare
    /// as mappings (order ignored).
    fn eq(&self, o: &J) -> bool {
        use J::*;
        match (self, o) {
            (Null, Null) => true,
            (Str(a), Str(b)) => a == b,
            (Big(a), Big(b)) => a == b,
            (List(a), List(b)) | (Tuple(a), Tuple(b)) => a == b,
            (Dict(a), Dict(b)) => a.len() == b.len() && a.iter().all(|(k, v)| b.iter().any(|(k2, v2)| k == k2 && v == v2)),
            _ => match (self.num(), o.num()) { (Some(x), Some(y)) => x == y, _ => false },
        }
    }
}

impl J {
    fn num(&self) -> Option<f64> {
        match self { J::Bool(b) => Some(*b as i64 as f64), J::Int(i) => Some(*i as f64), J::Float(f) => Some(*f), _ => None }
    }

    pub fn str(s: &str) -> J { J::Str(s.to_string()) }

    pub fn dict() -> J { J::Dict(Vec::new()) }

    pub fn as_str(&self) -> Option<&str> { if let J::Str(s) = self { Some(s) } else { None } }

    pub fn as_i64(&self) -> Option<i64> { match self { J::Int(i) => Some(*i), J::Bool(b) => Some(*b as i64), _ => None } }

    pub fn as_f64(&self) -> Option<f64> { self.num() }

    pub fn as_bool(&self) -> Option<bool> { if let J::Bool(b) = self { Some(*b) } else { None } }

    pub fn items(&self) -> Option<&[J]> { match self { J::List(v) | J::Tuple(v) => Some(v), _ => None } }

    pub fn items_mut(&mut self) -> Option<&mut Vec<J>> { match self { J::List(v) | J::Tuple(v) => Some(v), _ => None } }

    pub fn is_null(&self) -> bool { matches!(self, J::Null) }

    /// Python truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Int(i) => *i != 0,
            J::Big(_) => true,
            J::Float(f) => *f != 0.0,
            J::Str(s) => !s.is_empty(),
            J::List(v) | J::Tuple(v) => !v.is_empty(),
            J::Dict(d) => !d.is_empty(),
        }
    }

    /// `d.get(key)` for a str key.
    pub fn get(&self, key: &str) -> Option<&J> {
        match self { J::Dict(d) => d.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v), _ => None }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut J> {
        match self { J::Dict(d) => d.iter_mut().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v), _ => None }
    }

    /// `d.get(key)` treating a missing key and None alike.
    pub fn get_nn(&self, key: &str) -> Option<&J> { self.get(key).filter(|v| !v.is_null()) }

    /// `d[key] = v` (an existing key keeps its position).
    pub fn set(&mut self, key: &str, v: J) {
        let J::Dict(d) = self else { panic!("set on a non-dict") };
        match d.iter_mut().find(|(k, _)| k.as_str() == Some(key)) {
            Some(e) => e.1 = v,
            None => d.push((J::str(key), v)),
        }
    }

    /// `d.pop(key, None)`.
    pub fn pop(&mut self, key: &str) -> Option<J> {
        let J::Dict(d) = self else { return None };
        let i = d.iter().position(|(k, _)| k.as_str() == Some(key))?;
        Some(d.remove(i).1)
    }

    /// `d.setdefault(key, v)`.
    pub fn setdefault(&mut self, key: &str, v: J) -> &mut J {
        if self.get(key).is_none() {
            self.set(key, v);
        }
        self.get_mut(key).unwrap()
    }

    pub fn keys(&self) -> Vec<&str> {
        match self { J::Dict(d) => d.iter().filter_map(|(k, _)| k.as_str()).collect(), _ => vec![] }
    }

    pub fn from_lit(l: &Lit) -> J {
        match l {
            Lit::None => J::Null,
            Lit::Bool(b) => J::Bool(*b),
            Lit::Int(i) => J::Int(*i),
            Lit::Str(s) => J::Str(s.clone()),
            Lit::Tuple(v) => J::Tuple(v.iter().map(J::from_lit).collect()),
            Lit::List(v) => J::List(v.iter().map(J::from_lit).collect()),
            Lit::Dict(d) => J::Dict(d.iter().map(|(k, v)| (J::from_lit(k), J::from_lit(v))).collect()),
        }
    }

    /// As a literal; None when a float or a big int is inside.
    pub fn to_lit(&self) -> Option<Lit> {
        Some(match self {
            J::Null => Lit::None,
            J::Bool(b) => Lit::Bool(*b),
            J::Int(i) => Lit::Int(*i),
            J::Big(_) | J::Float(_) => return None,
            J::Str(s) => Lit::Str(s.clone()),
            J::Tuple(v) => Lit::Tuple(v.iter().map(J::to_lit).collect::<Option<_>>()?),
            J::List(v) => Lit::List(v.iter().map(J::to_lit).collect::<Option<_>>()?),
            J::Dict(d) => Lit::Dict(d.iter().map(|(k, v)| Some((k.to_lit()?, v.to_lit()?))).collect::<Option<_>>()?),
        })
    }

    /// Lists made tuples, recursively (`L.loads` of a JSON tree: a stored body as a tree).
    pub fn tupled(&self) -> J {
        match self {
            J::List(v) | J::Tuple(v) => J::Tuple(v.iter().map(J::tupled).collect()),
            o => o.clone(),
        }
    }

    // ------------------------------------------------------------------ repr
    pub fn repr(&self) -> String {
        let mut s = String::new();
        self.write_repr(&mut s);
        s
    }

    pub fn write_repr(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("None"),
            J::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            J::Int(i) => out.push_str(&i.to_string()),
            J::Big(s) => out.push_str(s),
            J::Float(f) => out.push_str(&float_repr(*f)),
            J::Str(s) => write_str_repr(s, out),
            J::Tuple(v) => {
                out.push('(');
                for (k, x) in v.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    x.write_repr(out);
                }
                if v.len() == 1 { out.push(','); }
                out.push(')');
            }
            J::List(v) => {
                out.push('[');
                for (k, x) in v.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    x.write_repr(out);
                }
                out.push(']');
            }
            J::Dict(d) => {
                out.push('{');
                for (k, (a, b)) in d.iter().enumerate() {
                    if k > 0 { out.push_str(", "); }
                    a.write_repr(out);
                    out.push_str(": ");
                    b.write_repr(out);
                }
                out.push('}');
            }
        }
    }

    // ------------------------------------------------------------------ json.dumps
    /// `json.dumps(self)` (separators ", " and ": ", ensure_ascii).
    pub fn dumps(&self) -> String { self.dumps_with(false, None) }

    /// `json.dumps(self, sort_keys=True)`.
    pub fn dumps_sorted(&self) -> String { self.dumps_with(true, None) }

    /// `json.dumps(self, sort_keys=..., indent=...)` (with an indent the item separator is ",").
    pub fn dumps_with(&self, sort_keys: bool, indent: Option<usize>) -> String {
        let mut s = String::new();
        self.write_json(&mut s, sort_keys, indent, 0);
        s
    }

    fn write_json(&self, out: &mut String, sk: bool, ind: Option<usize>, lvl: usize) {
        let nl = |out: &mut String, l: usize| if let Some(n) = ind { out.push('\n'); out.push_str(&" ".repeat(n * l)); };
        let sep = if ind.is_some() { "," } else { ", " };
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Int(i) => out.push_str(&i.to_string()),
            J::Big(s) => out.push_str(s),
            J::Float(f) => out.push_str(&json_float(*f)),
            J::Str(s) => json_str(s, out),
            J::List(v) | J::Tuple(v) => {
                if v.is_empty() { out.push_str("[]"); return; }
                out.push('[');
                for (k, x) in v.iter().enumerate() {
                    if k > 0 { out.push_str(sep); }
                    nl(out, lvl + 1);
                    x.write_json(out, sk, ind, lvl + 1);
                }
                nl(out, lvl);
                out.push(']');
            }
            J::Dict(d) => {
                if d.is_empty() { out.push_str("{}"); return; }
                let mut items: Vec<&(J, J)> = d.iter().collect();
                if sk {
                    items.sort_by(|a, b| key_cmp(&a.0, &b.0));
                }
                out.push('{');
                for (k, (a, b)) in items.iter().enumerate() {
                    if k > 0 { out.push_str(sep); }
                    nl(out, lvl + 1);
                    json_str(&json_key(a), out);
                    out.push_str(": ");
                    b.write_json(out, sk, ind, lvl + 1);
                }
                nl(out, lvl);
                out.push('}');
            }
        }
    }

    // ------------------------------------------------------------------ json.loads
    /// `json.loads(s)`.
    pub fn loads(s: &str) -> Result<J, String> {
        let mut p = P { s: s.as_bytes(), i: 0 };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("json: trailing text at {}", p.i));
        }
        Ok(v)
    }
}

/// `sorted(d.items())` order of keys (strs by code point, numbers by value; Python raises on a mix).
fn key_cmp(a: &J, b: &J) -> std::cmp::Ordering {
    match (a, b) {
        (J::Str(x), J::Str(y)) => x.cmp(y),
        _ => match (a.num(), b.num()) {
            (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            _ => json_key(a).cmp(&json_key(b)),
        },
    }
}

/// How `json.dumps` writes a dict key.
fn json_key(k: &J) -> String {
    match k {
        J::Str(s) => s.clone(),
        J::Int(i) => i.to_string(),
        J::Big(s) => s.clone(),
        J::Float(f) => json_float(*f),
        J::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
        J::Null => "null".to_string(),
        o => o.repr(),
    }
}

/// `float.__repr__` with JSON's names for the non-finite values.
pub fn json_float(f: f64) -> String {
    if f.is_nan() { "NaN".into() } else if f.is_infinite() { if f > 0.0 { "Infinity".into() } else { "-Infinity".into() } } else { float_repr(f) }
}

/// `json.dumps` of a str with ensure_ascii (everything outside ' '..'~' escaped).
pub fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let u = c as u32;
                if u > 0xffff {
                    let v = u - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff)));
                } else {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct P<'a> { s: &'a [u8], i: usize }

impl P<'_> {
    fn ws(&mut self) { while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') { self.i += 1; } }

    fn lit(&mut self, w: &str) -> bool {
        if self.s[self.i..].starts_with(w.as_bytes()) { self.i += w.len(); true } else { false }
    }

    fn value(&mut self) -> Result<J, String> {
        let Some(&c) = self.s.get(self.i) else { return Err("json: unexpected end".into()) };
        match c {
            b'{' => {
                self.i += 1;
                let mut d: Vec<(J, J)> = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') { self.i += 1; return Ok(J::Dict(d)); }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if !self.lit(":") { return Err(format!("json: ':' expected at {}", self.i)); }
                    self.ws();
                    let v = self.value()?;
                    match d.iter_mut().find(|(kk, _)| kk.as_str() == Some(&k)) {
                        Some(e) => e.1 = v,
                        None => d.push((J::Str(k), v)),
                    }
                    self.ws();
                    if self.lit(",") { continue; }
                    if self.lit("}") { return Ok(J::Dict(d)); }
                    return Err(format!("json: ',' or '}}' expected at {}", self.i));
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') { self.i += 1; return Ok(J::List(v)); }
                loop {
                    self.ws();
                    v.push(self.value()?);
                    self.ws();
                    if self.lit(",") { continue; }
                    if self.lit("]") { return Ok(J::List(v)); }
                    return Err(format!("json: ',' or ']' expected at {}", self.i));
                }
            }
            b'"' => Ok(J::Str(self.string()?)),
            b't' if self.lit("true") => Ok(J::Bool(true)),
            b'f' if self.lit("false") => Ok(J::Bool(false)),
            b'n' if self.lit("null") => Ok(J::Null),
            b'N' if self.lit("NaN") => Ok(J::Float(f64::NAN)),
            b'I' if self.lit("Infinity") => Ok(J::Float(f64::INFINITY)),
            b'-' if self.lit("-Infinity") => Ok(J::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    fn number(&mut self) -> Result<J, String> {
        let st = self.i;
        if self.s.get(self.i) == Some(&b'-') { self.i += 1; }
        let d0 = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        if self.i == d0 { return Err(format!("json: bad value at {st}")); }
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.') {
            float = true;
            self.i += 1;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            float = true;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) { self.i += 1; }
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        }
        let t = std::str::from_utf8(&self.s[st..self.i]).unwrap();
        if float {
            return t.parse::<f64>().map(J::Float).map_err(|e| format!("json: {t}: {e}"));
        }
        Ok(match t.parse::<i64>() { Ok(i) => J::Int(i), Err(_) => J::Big(t.to_string()) })
    }

    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.i) != Some(&b'"') { return Err(format!("json: string expected at {}", self.i)); }
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(&c) = self.s.get(self.i) else { return Err("json: unterminated string".into()) };
            match c {
                b'"' => { self.i += 1; return Ok(out); }
                b'\\' => {
                    let e = *self.s.get(self.i + 1).ok_or("json: bad escape")?;
                    self.i += 2;
                    match e {
                        b'"' => out.push('"'), b'\\' => out.push('\\'), b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'), b'f' => out.push('\u{c}'), b'n' => out.push('\n'),
                        b'r' => out.push('\r'), b't' => out.push('\t'),
                        b'u' => {
                            let h = |p: &P, at: usize| -> Result<u32, String> {
                                let t = p.s.get(at..at + 4).ok_or("json: short \\u")?;
                                u32::from_str_radix(std::str::from_utf8(t).unwrap(), 16).map_err(|e| e.to_string())
                            };
                            let mut u = h(self, self.i)?;
                            self.i += 4;
                            if (0xd800..0xdc00).contains(&u) && self.s.get(self.i..self.i + 2) == Some(b"\\u") {
                                let lo = h(self, self.i + 2)?;
                                if (0xdc00..0xe000).contains(&lo) {
                                    u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                                    self.i += 6;
                                }
                            }
                            out.push(char::from_u32(u).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err("json: bad escape".into()),
                    }
                }
                _ => {
                    let st = self.i;
                    while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' { self.i += 1; }
                    out.push_str(std::str::from_utf8(&self.s[st..self.i]).map_err(|e| e.to_string())?);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ phase 4 (store) helpers
/// Python `round(x, n)` for a float (correctly rounded, ties to even on the exact binary value).
pub fn py_round(x: f64, n: usize) -> f64 {
    if !x.is_finite() { return x; }
    format!("{:.*}", n, x).parse::<f64>().unwrap_or(x)
}

impl J {
    /// Python `str(self)`: a str as it is, anything else as its repr.
    pub fn py_str(&self) -> String { match self { J::Str(s) => s.clone(), o => o.repr() } }

    pub fn list() -> J { J::List(Vec::new()) }

    /// The oracle's tagged JSON (scripts/rustdisc/dump_m2.py `enc`): tuples `{"$t": [...]}`, dicts with a
    /// non-str key `{"$d": [[k, v], ...]}`.
    pub fn to_tagged(&self) -> J {
        match self {
            J::Tuple(v) => J::Dict(vec![(J::str("$t"), J::List(v.iter().map(J::to_tagged).collect()))]),
            J::List(v) => J::List(v.iter().map(J::to_tagged).collect()),
            J::Dict(d) => {
                if d.iter().all(|(k, _)| matches!(k, J::Str(_))) {
                    J::Dict(d.iter().map(|(k, v)| (k.clone(), v.to_tagged())).collect())
                } else {
                    J::Dict(vec![(J::str("$d"), J::List(d.iter().map(|(k, v)| J::List(vec![k.to_tagged(), v.to_tagged()])).collect()))])
                }
            }
            o => o.clone(),
        }
    }

    /// The inverse of `to_tagged`. A set or an object (`$set`, `$repr`) has no `J` form: Err.
    pub fn from_tagged(&self) -> Result<J, String> {
        Ok(match self {
            J::List(v) => J::List(v.iter().map(J::from_tagged).collect::<Result<_, _>>()?),
            J::Dict(d) if d.len() == 1 && d[0].0.as_str() == Some("$t") => {
                J::Tuple(d[0].1.items().ok_or("bad $t")?.iter().map(J::from_tagged).collect::<Result<_, _>>()?)
            }
            J::Dict(d) if d.len() == 1 && d[0].0.as_str() == Some("$d") => {
                let mut out: Vec<(J, J)> = Vec::new();
                for kv in d[0].1.items().ok_or("bad $d")? {
                    let p = kv.items().ok_or("bad $d pair")?;
                    let (k, v) = (p[0].from_tagged()?, p[1].from_tagged()?);
                    match out.iter_mut().find(|(k2, _)| *k2 == k) { Some(e) => e.1 = v, None => out.push((k, v)) }
                }
                J::Dict(out)
            }
            J::Dict(d) if d.len() == 1 && matches!(d[0].0.as_str(), Some("$set") | Some("$repr")) => {
                return Err(format!("tagged {} has no J form", d[0].0.repr()));
            }
            J::Dict(d) => J::Dict(d.iter().map(|(k, v)| Ok((k.clone(), v.from_tagged()?))).collect::<Result<_, String>>()?),
            o => o.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip_keeps_order_ints_and_floats() {
        let s = r#"{"b": 1, "a": [1.5, 2, -0.0, 1e-07, 123456789012345678901234567890], "c": {"z": null, "y": true}, "d": "é\"x"}"#;
        let j = J::loads(s).unwrap();
        assert_eq!(j.keys(), ["b", "a", "c", "d"]);
        assert_eq!(j.dumps(), s.replace("é", "\\u00e9"));
        assert_eq!(j.dumps_sorted(), r#"{"a": [1.5, 2, -0.0, 1e-07, 123456789012345678901234567890], "b": 1, "c": {"y": true, "z": null}, "d": "\u00e9\"x"}"#);
        assert_eq!(J::loads("{\"a\": 1, \"a\": 2}").unwrap().dumps(), "{\"a\": 2}");
        assert_eq!(J::loads("[0.1, 100.0, 1e+16, 3.14]").unwrap().dumps(), "[0.1, 100.0, 1e+16, 3.14]");
        assert_eq!(J::loads("[1, [2, 3]]").unwrap().dumps_with(false, Some(1)), "[\n 1,\n [\n  2,\n  3\n ]\n]");
        assert_eq!(J::loads("[1, [\"x\"]]").unwrap().tupled().repr(), "(1, ('x',))");
    }
}

static NULL: J = J::Null;

impl std::ops::Index<&str> for J {
    type Output = J;
    /// `d[key]` as a read that gives None (null) for a missing key or a non-dict.
    fn index(&self, k: &str) -> &J { self.get(k).unwrap_or(&NULL) }
}
