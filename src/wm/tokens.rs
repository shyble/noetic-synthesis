//! Programs as token sequences for the program encoder. The tree literal (`prefix::parse`
//! of the program text) is written in pre-order: one token per node head (a primitive, a library token
//! as its own entry, `lam`, a variable name, the mask `_mask`), then its children; constants as value
//! tokens (small ints as their own entries, larger ones by sign and digit count, strings by their
//! first characters, lists and tuples bracketed). Each token carries its node depth. Every tree node
//! with a path (the tuple indices from the root, as the execution steps address them) maps to the
//! position of its head token, so per-token outputs can be read at the nodes.
//!
//! The vocabulary: the fixed value tokens and reserved heads, every primitive, and the variable names
//! and library tokens of the training programs (later builds' appended); anything else reads as its
//! unknown class.

use std::collections::{BTreeSet, HashMap};

use crate::disc::lang::PRIMS;
use crate::disc::lit::Lit;
use crate::disc::prefix;

pub const MASK: &str = "_mask";
pub const MAX_DEPTH: usize = 32;
const SMALL_INT: (i64, i64) = (-16, 64);
const STR_CHARS: usize = 8;
const LIST_ITEMS: usize = 12;

const SPECIALS: &[&str] = &["<pad>", "<unk_tok>", "<unk_op>", "<unk_var>", MASK, "lam", "table", "thresh", "scan_vis", "scan_hid", "pairs", "init", "on", "tuple", "(", ")", "[", "]", "{", "}", "…", "none", "true", "false", "s<", "s>", "c:?"];

/// One program as tokens: ids, depths, and the head position of every node with a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<u32>,
    pub depth: Vec<u8>,
    /// Path text ("" the root, "1.2" ...) -> head token position.
    pub pos: HashMap<String, u16>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Vocab {
    names: Vec<String>,
    #[serde(skip)]
    ix: HashMap<String, u32>,
}

/// The token text of a tree node's head, before vocabulary lookup.
enum Head<'a> {
    Var(&'a str),
    Op(&'a str),
}

impl Vocab {
    /// The fixed entries plus the variable names and heads of `programs` (prefix texts).
    pub fn build<S: AsRef<str>>(programs: &[S]) -> Vocab {
        let mut names: Vec<String> = SPECIALS.iter().map(|s| s.to_string()).collect();
        for i in SMALL_INT.0..=SMALL_INT.1 {
            names.push(format!("i:{i}"));
        }
        for sign in ["+", "-"] {
            for dg in 1..=19 {
                names.push(format!("i:{sign}{dg}d"));
            }
        }
        for c in (0x20u8..0x7f).map(|b| b as char) {
            names.push(format!("c:{c}"));
        }
        for n in 0..=STR_CHARS + 1 {
            names.push(format!("slen:{n}"));
        }
        for (_, name, _, _) in PRIMS {
            names.push(name.to_string());
        }
        let mut v = Vocab { names: Vec::new(), ix: HashMap::new() };
        for n in names {
            v.push_name(n);
        }
        v.extend(programs);
        v
    }

    fn push_name(&mut self, n: String) -> bool {
        if self.ix.contains_key(&n) {
            return false;
        }
        self.ix.insert(n.clone(), self.names.len() as u32);
        self.names.push(n);
        true
    }

    /// Append the variable names and heads of `programs` that are not entries yet (sorted), keeping
    /// every existing id; the number added.
    pub fn extend<S: AsRef<str>>(&mut self, programs: &[S]) -> usize {
        let mut seen = BTreeSet::new();
        for p in programs {
            if let Ok(l) = prefix::parse(p.as_ref()) {
                heads(&l, &mut seen);
            }
        }
        seen.into_iter().map(|n| self.push_name(n) as usize).sum()
    }

    /// Rebuild the index after deserialising.
    pub fn reindexed(mut self) -> Vocab {
        self.ix = self.names.iter().enumerate().map(|(i, n)| (n.clone(), i as u32)).collect();
        self
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn name(&self, id: u32) -> &str {
        &self.names[id as usize]
    }
    fn get(&self, s: &str) -> u32 {
        self.ix[s]
    }
    fn head(&self, h: Head) -> u32 {
        match h {
            Head::Var(n) => self.ix.get(&format!("var:{n}")).copied().unwrap_or_else(|| if n == MASK { self.get(MASK) } else { self.get("<unk_var>") }),
            Head::Op(n) => self.ix.get(n).copied().unwrap_or_else(|| if n.starts_with("t_") { self.get("<unk_tok>") } else { self.get("<unk_op>") }),
        }
    }

    /// The tokens of `program` (prefix text).
    pub fn tokens(&self, program: &str) -> Result<Tokens, String> {
        let l = prefix::parse(program)?;
        let mut t = Tokens { ids: Vec::new(), depth: Vec::new(), pos: HashMap::new() };
        let mut path = Vec::new();
        self.node(&l, &mut path, 0, &mut t);
        Ok(t)
    }

    fn push(&self, t: &mut Tokens, id: u32, depth: usize) {
        t.ids.push(id);
        t.depth.push(depth.min(MAX_DEPTH - 1) as u8);
    }

    fn node(&self, e: &Lit, path: &mut Vec<usize>, depth: usize, t: &mut Tokens) {
        let Lit::Tuple(v) = e else { return self.value(e, depth, t) };
        let Some(h) = v.first().and_then(Lit::as_str) else { return self.value(e, depth, t) };
        let key = path.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(".");
        t.pos.entry(key).or_insert(t.ids.len().min(u16::MAX as usize) as u16);
        match (h, v.as_slice()) {
            ("var", [_, Lit::Str(n)]) => self.push(t, self.head(Head::Var(n)), depth),
            ("const", [_, c]) => self.value(c, depth, t),
            ("lam", [_, b]) => {
                self.push(t, self.get("lam"), depth);
                self.child(b, 1, path, depth, t);
            }
            ("table", [_, k, p]) => {
                self.push(t, self.get("table"), depth);
                self.child(k, 1, path, depth, t);
                self.value(p, depth + 1, t);
            }
            ("thresh", [_, f, lo, hi, a, b]) => {
                self.push(t, self.get("thresh"), depth);
                self.child(f, 1, path, depth, t);
                self.value(lo, depth + 1, t);
                self.value(hi, depth + 1, t);
                self.child(a, 4, path, depth, t);
                self.child(b, 5, path, depth, t);
            }
            ("scan_vis" | "scan_hid", rest) => {
                // Machines are evaluated whole: their parts are written as values, without paths.
                self.push(t, self.get(h), depth);
                for x in &rest[1..] {
                    self.value(x, depth + 1, t);
                }
            }
            (op, rest) => {
                self.push(t, self.head(Head::Op(op)), depth);
                for (i, x) in rest.iter().enumerate().skip(1) {
                    self.child(x, i, path, depth, t);
                }
            }
        }
    }

    fn child(&self, e: &Lit, i: usize, path: &mut Vec<usize>, depth: usize, t: &mut Tokens) {
        path.push(i);
        self.node(e, path, depth + 1, t);
        path.pop();
    }

    fn value(&self, c: &Lit, depth: usize, t: &mut Tokens) {
        match c {
            Lit::None => self.push(t, self.get("none"), depth),
            Lit::Bool(b) => self.push(t, self.get(if *b { "true" } else { "false" }), depth),
            Lit::Int(x) => {
                let id = if (SMALL_INT.0..=SMALL_INT.1).contains(x) {
                    self.get(&format!("i:{x}"))
                } else {
                    self.get(&format!("i:{}{}d", if *x < 0 { "-" } else { "+" }, x.unsigned_abs().to_string().len()))
                };
                self.push(t, id, depth);
            }
            Lit::Str(s) => {
                let n = s.chars().count();
                self.push(t, self.get("s<"), depth);
                self.push(t, self.get(&format!("slen:{}", n.min(STR_CHARS + 1))), depth);
                for ch in s.chars().take(STR_CHARS) {
                    self.push(t, self.ix.get(&format!("c:{ch}")).copied().unwrap_or_else(|| self.get("c:?")), depth);
                }
                self.push(t, self.get("s>"), depth);
            }
            Lit::List(v) | Lit::Tuple(v) => {
                let (o, cl) = if matches!(c, Lit::List(_)) { ("[", "]") } else { ("(", ")") };
                self.push(t, self.get(o), depth);
                for x in v.iter().take(LIST_ITEMS) {
                    match x {
                        // A tree node inside a value (a machine's rows): its head and children, no paths.
                        Lit::Tuple(w) if w.first().and_then(Lit::as_str).is_some() => {
                            let mut p = Vec::new();
                            let mut sub = Tokens { ids: Vec::new(), depth: Vec::new(), pos: HashMap::new() };
                            self.node(x, &mut p, depth + 1, &mut sub);
                            t.ids.extend(sub.ids);
                            t.depth.extend(sub.depth);
                        }
                        _ => self.value(x, depth + 1, t),
                    }
                }
                if v.len() > LIST_ITEMS {
                    self.push(t, self.get("…"), depth);
                }
                self.push(t, self.get(cl), depth);
            }
            Lit::Dict(v) => {
                self.push(t, self.get("{"), depth);
                for (k, x) in v.iter().take(LIST_ITEMS) {
                    self.value(k, depth + 1, t);
                    self.value(x, depth + 1, t);
                }
                self.push(t, self.get("}"), depth);
            }
        }
    }
}

/// The variable names (as `var:NAME`) and the application heads of a tree.
fn heads(e: &Lit, out: &mut BTreeSet<String>) {
    match e {
        Lit::Tuple(v) => {
            match (v.first().and_then(Lit::as_str), v.as_slice()) {
                (Some("var"), [_, Lit::Str(n)]) if n != MASK => {
                    out.insert(format!("var:{n}"));
                }
                (Some("const"), _) => {}
                (Some(h), _) if !SPECIALS.contains(&h) && h != "var" => {
                    out.insert(h.to_string());
                }
                _ => {}
            }
            for x in v.iter().skip(1) {
                heads(x, out);
            }
        }
        Lit::List(v) => v.iter().for_each(|x| heads(x, out)),
        Lit::Dict(v) => v.iter().for_each(|(_, x)| heads(x, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_paths_point_at_their_head_tokens() {
        let v = Vocab::build(&["(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))", "(t_s0002 h0 h1)"]);
        let t = v.tokens("(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))").unwrap();
        let names: Vec<&str> = t.ids.iter().map(|&i| v.name(i)).collect();
        assert_eq!(names, ["add", "mul", "var:h0", "i:3", "sum_l", "map_l", "lam", "add", "var:v", "i:1", "var:h1"]);
        assert_eq!(t.depth, [0, 1, 2, 2, 1, 2, 3, 4, 5, 5, 3]);
        // the step paths of exec::tests::step_values_by_path
        for (p, at) in [("", 0), ("1", 1), ("1.1", 2), ("2", 4), ("2.1", 5), ("2.1.1", 6), ("2.1.1.1", 7), ("2.1.1.1.1", 8), ("2.1.2", 10)] {
            assert_eq!(t.pos[p], at, "path {p}");
        }
        // a library token is its own entry; an unseen one is the unknown token; the mask has its own
        let t = v.tokens("(t_s0002 h0 _mask)").unwrap();
        assert_eq!(t.ids.iter().map(|&i| v.name(i)).collect::<Vec<_>>(), ["t_s0002", "var:h0", MASK]);
        assert_eq!(v.name(v.tokens("(t_s9999 h0)").unwrap().ids[0]), "<unk_tok>");
        let t = v.tokens("(cat \"hello world\" [1 200 -3000])").unwrap();
        let names: Vec<&str> = t.ids.iter().map(|&i| v.name(i)).collect();
        assert_eq!(names, ["cat", "s<", "slen:9", "c:h", "c:e", "c:l", "c:l", "c:o", "c: ", "c:w", "c:o", "s>", "[", "i:1", "i:+3d", "i:-4d", "]"]);
        let back = serde_json::from_str::<Vocab>(&serde_json::to_string(&v).unwrap()).unwrap().reindexed();
        assert_eq!(back, v);
    }
}
