//! The generative proposal head's token grammar: programs as typed prefix token
//! sequences, the decode-time mask that keeps every sample a well-typed program, and sketches with
//! typed constant holes (sketch-and-fill).
//!
//! - **Vocabulary:** the program encoder's entries from the training builds (`tokens::Vocab`) that
//!   the grammar can type: the primitives, the library and abstraction tokens of the newest build's
//!   library with value parameters and a value result, the input holes `var:h0..h2`, the lambda
//!   variables `var:v var:s var:a var:c`, `lam`, the ints the tokeniser carries exactly (`i:-16` ..
//!   `i:64`), `true` and `false`, and the string literal tokens (`s<`, `slen:0..8`, `c:` printable
//!   ASCII, `s>`). The unknown classes (`<unk_*>`), the lossy entries (`i:+3d`, `slen:9`, `c:?`, `…`),
//!   the special forms (`table`, `thresh`, the machines) and every other entry are left out, so they
//!   are masked. Four typed holes are added: `?int`, `?str`, `?lint`, `?lstr`.
//! - **Sketch:** a literal the tokeniser cannot carry (an int outside −16..64, a string longer than
//!   eight characters or with a character outside printable ASCII, any list constant) is written as
//!   the hole of its type; Noetic fills it from the shown values (`dec_fill`).
//! - **Grammar state:** a stack of pending slots (a value of a type, a lambda of a kind, a string's
//!   length, characters, its close), each with the lambda variables in scope. At every step only the
//!   tokens that fill the top slot with the right type are allowed, and only while the program can
//!   still be completed within `max_len` tokens, so every sample parses, type-checks and ends.

use std::collections::HashMap;

use crate::disc::lang::{Arg, LamKind, Prim, Ty};
use crate::disc::library::Library;
use crate::disc::lit::Lit;

use super::tokens::Vocab;

pub const SMALL_INT: (i64, i64) = (-16, 64);
pub const STR_MAX: usize = 8;
pub const HOLE_TYS: [Ty; 4] = [Ty::Int, Ty::Str, Ty::LInt, Ty::LStr];
/// The prefix of a hole's variable in a sketch (`__hole0`, ...).
pub const HOLE_VAR: &str = "__hole";

pub fn hole_name(t: Ty) -> String {
    format!("?{}", t.name())
}

/// The lambda variables, their scope bits and types.
pub const LAM_VARS: [(&str, u8, Ty); 4] = [("v", 1, Ty::Int), ("s", 2, Ty::Int), ("a", 4, Ty::Int), ("c", 8, Ty::Str)];

pub fn lam_bits(k: LamKind) -> u8 {
    match k {
        LamKind::Fu | LamKind::Fp => 1,
        LamKind::Fb => 2 | 4,
        LamKind::Fc => 8,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// A primitive or a library token: its result and arguments.
    App { ret: Ty, args: Vec<Arg> },
    /// An input hole h_i (typed by the program's signature).
    Input(usize),
    /// A lambda variable (its scope bit and type).
    LamVar(u8, Ty),
    Lam,
    Int(i64),
    Bool(bool),
    StrOpen,
    StrLen(usize),
    Char(char),
    StrClose,
    Hole(Ty),
}

/// A library token's type, kept in the decoder's header.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TokSig {
    pub token: String,
    pub params: Vec<String>,
    pub ret: String,
}

#[derive(Clone, Debug)]
pub struct DecVocab {
    pub names: Vec<String>,
    pub kinds: Vec<Kind>,
    ix: HashMap<String, u32>,
    /// The library tokens' types, as read from the library.
    pub lib: Vec<TokSig>,
}

/// The typed library tokens of `lib` that are entries of `vocab`: function entries whose parameters
/// and result are value types.
pub fn lib_sigs(lib: &Library, vocab: &Vocab) -> Vec<TokSig> {
    let have: std::collections::HashSet<&str> = vocab.names().iter().map(|s| s.as_str()).collect();
    let mut out = Vec::new();
    for e in &lib.entries {
        if !have.contains(e.token.as_str()) || e.machine.is_some() || Prim::by_name(&e.token).is_some() { continue; }
        let Some(ret) = e.ret else { continue };
        out.push(TokSig { token: e.token.clone(), params: e.params.iter().map(|t| t.name().to_string()).collect(), ret: ret.name().to_string() });
    }
    out.sort_by(|a, b| a.token.cmp(&b.token));
    out.dedup_by(|a, b| a.token == b.token);
    out
}

/// The grammar's kind of a vocabulary entry (None: the entry is masked).
fn kind_of(n: &str, sigs: &HashMap<&str, &TokSig>) -> Option<Kind> {
    if let Some(t) = n.strip_prefix('?') {
        return Ty::parse(t).filter(|t| HOLE_TYS.contains(t)).map(Kind::Hole);
    }
    if let Some(p) = Prim::by_name(n) {
        return Some(Kind::App { ret: p.ret(), args: p.args().to_vec() });
    }
    if let Some(s) = sigs.get(n) {
        let args: Option<Vec<Arg>> = s.params.iter().map(|t| Ty::parse(t).map(Arg::V)).collect();
        return Some(Kind::App { ret: Ty::parse(&s.ret)?, args: args? });
    }
    if let Some(v) = n.strip_prefix("var:") {
        return match v {
            "h0" => Some(Kind::Input(0)),
            "h1" => Some(Kind::Input(1)),
            "h2" => Some(Kind::Input(2)),
            _ => LAM_VARS.iter().find(|x| x.0 == v).map(|x| Kind::LamVar(x.1, x.2)),
        };
    }
    if let Some(i) = n.strip_prefix("i:") {
        return i.parse::<i64>().ok().filter(|x| (SMALL_INT.0..=SMALL_INT.1).contains(x)).map(Kind::Int);
    }
    if let Some(l) = n.strip_prefix("slen:") {
        return l.parse::<usize>().ok().filter(|x| *x <= STR_MAX).map(Kind::StrLen);
    }
    if let Some(c) = n.strip_prefix("c:") {
        let mut it = c.chars();
        return match (it.next(), it.next()) {
            (Some(ch), None) if n != "c:?" => Some(Kind::Char(ch)),
            _ => None,
        };
    }
    match n {
        "lam" => Some(Kind::Lam),
        "true" => Some(Kind::Bool(true)),
        "false" => Some(Kind::Bool(false)),
        "s<" => Some(Kind::StrOpen),
        "s>" => Some(Kind::StrClose),
        _ => None,
    }
}

impl DecVocab {
    /// From the encoder's vocabulary and the library tokens' types: the encoder entries the grammar
    /// types (in the encoder's order), then the holes.
    pub fn new(enc: &Vocab, lib: &[TokSig]) -> DecVocab {
        let sigs: HashMap<&str, &TokSig> = lib.iter().map(|s| (s.token.as_str(), s)).collect();
        let mut names: Vec<String> = enc.names().iter().filter(|n| kind_of(n, &sigs).is_some()).cloned().collect();
        names.extend(HOLE_TYS.iter().map(|t| hole_name(*t)));
        DecVocab::from_names(&names, lib).expect("typed names")
    }

    /// From a saved list of names (a decoder checkpoint's) and the library tokens' types.
    pub fn from_names(names: &[String], lib: &[TokSig]) -> Result<DecVocab, String> {
        let sigs: HashMap<&str, &TokSig> = lib.iter().map(|s| (s.token.as_str(), s)).collect();
        let kinds: Vec<Kind> = names.iter().map(|n| kind_of(n, &sigs).ok_or_else(|| format!("{n} is no decoder token"))).collect::<Result<_, _>>()?;
        let ix = names.iter().enumerate().map(|(i, n)| (n.clone(), i as u32)).collect();
        Ok(DecVocab { names: names.to_vec(), kinds, ix, lib: lib.to_vec() })
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
    pub fn id(&self, n: &str) -> Option<u32> {
        self.ix.get(n).copied()
    }
    pub fn name(&self, i: u32) -> &str {
        &self.names[i as usize]
    }
    pub fn kind(&self, i: u32) -> &Kind {
        &self.kinds[i as usize]
    }
    /// Whether `c` is a character the string literal tokens carry.
    pub fn has_char(&self, c: char) -> bool {
        self.ix.contains_key(&format!("c:{c}"))
    }
}

/// A pending slot of the grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Val(Ty),
    Lam(LamKind),
    StrLen,
    Char,
    StrClose,
}

/// The slot kinds, for the decoder's slot embedding: 0 is "no slot" (prefix and padding).
pub const N_SLOT_IDS: usize = 13;

impl Slot {
    pub fn id(self) -> usize {
        1 + match self {
            Slot::Val(t) => t as usize,
            Slot::Lam(k) => 5 + k as usize,
            Slot::StrLen => 9,
            Slot::Char => 10,
            Slot::StrClose => 11,
        }
    }
    fn min_len(self) -> usize {
        match self {
            Slot::Lam(_) => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    slot: Slot,
    scope: u8,
}

/// The decode state of one program.
#[derive(Clone, Debug)]
pub struct State {
    stack: Vec<Frame>,
    /// The input holes' types.
    pub sig: Vec<Ty>,
    pub len: usize,
    pending: usize,
    pub max_len: usize,
}

fn args_min(args: &[Arg]) -> usize {
    args.iter().map(|a| match a { Arg::V(_) => 1, Arg::L(_) => 2 }).sum()
}

impl State {
    pub fn new(sig: &[Ty], ret: Ty, max_len: usize) -> State {
        State { stack: vec![Frame { slot: Slot::Val(ret), scope: 0 }], sig: sig.to_vec(), len: 0, pending: 1, max_len }
    }
    pub fn done(&self) -> bool {
        self.stack.is_empty()
    }
    /// The slot the next token fills.
    pub fn slot(&self) -> Option<Slot> {
        self.stack.last().map(|f| f.slot)
    }

    /// The minimum length the token adds to the pending slots, when it fills the top slot.
    fn extra(&self, k: &Kind) -> Option<usize> {
        let f = self.stack.last()?;
        match (f.slot, k) {
            (Slot::Val(t), Kind::App { ret, args }) if *ret == t => Some(args_min(args)),
            (Slot::Val(t), Kind::Input(i)) if self.sig.get(*i) == Some(&t) => Some(0),
            (Slot::Val(t), Kind::LamVar(b, vt)) if *vt == t && f.scope & b != 0 => Some(0),
            (Slot::Val(Ty::Int), Kind::Int(_)) => Some(0),
            (Slot::Val(Ty::Bool), Kind::Bool(_)) => Some(0),
            (Slot::Val(Ty::Str), Kind::StrOpen) => Some(2),
            (Slot::Val(t), Kind::Hole(h)) if *h == t => Some(0),
            (Slot::Lam(_), Kind::Lam) => Some(1),
            (Slot::StrLen, Kind::StrLen(n)) => Some(*n),
            (Slot::Char, Kind::Char(_)) => Some(0),
            (Slot::StrClose, Kind::StrClose) => Some(0),
            _ => None,
        }
    }

    /// Whether token kind `k` may come next.
    pub fn allows(&self, k: &Kind) -> bool {
        let Some(f) = self.stack.last() else { return false };
        match self.extra(k) {
            Some(e) => self.len + 1 + self.pending - f.slot.min_len() + e <= self.max_len,
            None => false,
        }
    }

    /// The allowed tokens of `v`, as a mask.
    pub fn mask(&self, v: &DecVocab) -> Vec<bool> {
        v.kinds.iter().map(|k| self.allows(k)).collect()
    }

    /// Take token kind `k` (which must be allowed).
    pub fn push(&mut self, k: &Kind) {
        debug_assert!(self.allows(k));
        let f = self.stack.pop().expect("a pending slot");
        self.pending -= f.slot.min_len();
        self.len += 1;
        let put = |s: Slot, scope: u8, st: &mut Vec<Frame>, p: &mut usize| {
            *p += s.min_len();
            st.push(Frame { slot: s, scope });
        };
        match k {
            Kind::App { args, .. } => {
                for a in args.iter().rev() {
                    let s = match a { Arg::V(t) => Slot::Val(*t), Arg::L(lk) => Slot::Lam(*lk) };
                    put(s, f.scope, &mut self.stack, &mut self.pending);
                }
            }
            Kind::Lam => {
                let Slot::Lam(lk) = f.slot else { unreachable!() };
                put(Slot::Val(lk.ret()), f.scope | lam_bits(lk), &mut self.stack, &mut self.pending);
            }
            Kind::StrOpen => {
                put(Slot::StrClose, f.scope, &mut self.stack, &mut self.pending);
                put(Slot::StrLen, f.scope, &mut self.stack, &mut self.pending);
            }
            Kind::StrLen(n) => {
                for _ in 0..*n {
                    put(Slot::Char, f.scope, &mut self.stack, &mut self.pending);
                }
            }
            _ => {}
        }
    }
}

/// A signature's types (None when one is not a value type).
pub fn ty_of_sig(sig: &[String]) -> Option<Vec<Ty>> {
    sig.iter().map(|s| Ty::parse(s)).collect()
}

/// The type of a value-typed expression, read from its head (None when the head is not typed here).
pub fn infer_ty(v: &DecVocab, e: &Lit, sig: &[Ty]) -> Option<Ty> {
    let Lit::Tuple(x) = e else { return const_ty(e) };
    match (x.first().and_then(Lit::as_str), x.as_slice()) {
        (Some("var"), [_, Lit::Str(n)]) => match v.kind(v.id(&format!("var:{n}"))?) {
            Kind::Input(i) => sig.get(*i).copied(),
            Kind::LamVar(_, t) => Some(*t),
            _ => None,
        },
        (Some("const"), [_, c]) => const_ty(c),
        (Some(h), _) => match v.kind(v.id(h)?) {
            Kind::App { ret, .. } => Some(*ret),
            _ => None,
        },
        _ => None,
    }
}

fn const_ty(c: &Lit) -> Option<Ty> {
    match c {
        Lit::Int(_) => Some(Ty::Int),
        Lit::Bool(_) => Some(Ty::Bool),
        Lit::Str(_) => Some(Ty::Str),
        Lit::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Lit::Int(_))) => Some(Ty::LInt),
        Lit::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Lit::Str(_))) => Some(Ty::LStr),
        _ => None,
    }
}

/// A program's decoder tokens with the slot each fills; `all_str_holes` writes every string as a hole.
#[derive(Clone, Debug, PartialEq)]
pub struct Seq {
    pub ids: Vec<u32>,
    pub slots: Vec<u8>,
    /// The holes, by type, in order.
    pub holes: Vec<Ty>,
}

/// The token sequence of `e` (a tree literal) as a value of type `ret` over inputs of types `sig`,
/// following the grammar; Err names what the grammar cannot write.
pub fn linearise(v: &DecVocab, e: &Lit, sig: &[Ty], ret: Ty, max_len: usize, all_str_holes: bool) -> Result<Seq, String> {
    linearise_with(v, e, sig, ret, max_len, all_str_holes, false)
}

/// As `linearise`, with every int, string and list constant written as the hole of its type
/// (`all_holes`): a retrieved program's template for the retrieval-conditioned decoder.
pub fn linearise_with(v: &DecVocab, e: &Lit, sig: &[Ty], ret: Ty, max_len: usize, all_str_holes: bool, all_holes: bool) -> Result<Seq, String> {
    let mut st = State::new(sig, ret, max_len);
    let mut out = Seq { ids: Vec::new(), slots: Vec::new(), holes: Vec::new() };
    let mut w = Writer { v, st: &mut st, out: &mut out, all_str_holes: all_str_holes || all_holes, all_holes };
    w.node(e)?;
    if !st.done() {
        return Err("incomplete".into());
    }
    Ok(out)
}

struct Writer<'a> {
    v: &'a DecVocab,
    st: &'a mut State,
    out: &'a mut Seq,
    all_str_holes: bool,
    all_holes: bool,
}

impl Writer<'_> {
    fn tok(&mut self, name: &str) -> Result<(), String> {
        let id = self.v.id(name).ok_or_else(|| format!("no decoder token {name}"))?;
        let k = self.v.kind(id);
        if !self.st.allows(k) {
            return Err(match self.st.slot() {
                Some(s) if self.st.extra(k).is_some() => format!("{name} at {s:?}: longer than {}", self.st.max_len),
                s => format!("{name} does not fill {s:?}"),
            });
        }
        self.out.slots.push(self.st.slot().unwrap().id() as u8);
        self.st.push(k);
        self.out.ids.push(id);
        Ok(())
    }

    fn hole(&mut self, t: Ty) -> Result<(), String> {
        self.out.holes.push(t);
        self.tok(&hole_name(t))
    }

    fn node(&mut self, e: &Lit) -> Result<(), String> {
        let Lit::Tuple(x) = e else { return self.value(e) };
        match (x.first().and_then(Lit::as_str), x.as_slice()) {
            (Some("var"), [_, Lit::Str(n)]) => self.tok(&format!("var:{n}")),
            (Some("const"), [_, c]) => self.value(c),
            (Some("lam"), [_, b]) => {
                self.tok("lam")?;
                self.node(b)
            }
            (Some(h @ ("table" | "thresh" | "scan_vis" | "scan_hid" | "tuple")), _) => Err(format!("special form {h}")),
            (Some(h), rest) => {
                self.tok(h)?;
                for c in &rest[1..] {
                    // a lambda argument must be written (lam ...)
                    if matches!(self.st.slot(), Some(Slot::Lam(_))) && c.head() != Some("lam") {
                        return Err(format!("{h}: a lambda argument without lam"));
                    }
                    self.node(c)?;
                }
                Ok(())
            }
            _ => Err("a node without a head".into()),
        }
    }

    fn value(&mut self, c: &Lit) -> Result<(), String> {
        let slot = self.st.slot().ok_or("a value after the end")?;
        match (slot, c) {
            (Slot::Val(Ty::Int), Lit::Int(i)) => {
                if !self.all_holes && (SMALL_INT.0..=SMALL_INT.1).contains(i) { self.tok(&format!("i:{i}")) } else { self.hole(Ty::Int) }
            }
            (Slot::Val(Ty::Bool), Lit::Bool(b)) => self.tok(if *b { "true" } else { "false" }),
            (Slot::Val(Ty::Str), Lit::Str(s)) => {
                let n = s.chars().count();
                if self.all_str_holes || n > STR_MAX || !s.chars().all(|ch| self.v.has_char(ch)) {
                    return self.hole(Ty::Str);
                }
                self.tok("s<")?;
                self.tok(&format!("slen:{n}"))?;
                for ch in s.chars() {
                    self.tok(&format!("c:{ch}"))?;
                }
                self.tok("s>")
            }
            (Slot::Val(Ty::LInt), Lit::List(l)) if l.iter().all(|x| matches!(x, Lit::Int(_))) => self.hole(Ty::LInt),
            (Slot::Val(Ty::LStr), Lit::List(l)) if l.iter().all(|x| matches!(x, Lit::Str(_))) => self.hole(Ty::LStr),
            (s, c) => Err(format!("constant {} does not fill {s:?}", c.py_repr())),
        }
    }
}

/// A sketch: the tree with each hole as the variable `__holeK`, and the holes' types.
#[derive(Clone, Debug, PartialEq)]
pub struct Sketch {
    pub lit: Lit,
    pub holes: Vec<Ty>,
}

fn var(n: &str) -> Lit {
    Lit::Tuple(vec![Lit::Str("var".into()), Lit::Str(n.into())])
}
fn cst(c: Lit) -> Lit {
    Lit::Tuple(vec![Lit::Str("const".into()), c])
}

/// The sketch of a complete token sequence (one the grammar accepts).
pub fn sketch(v: &DecVocab, ids: &[u32]) -> Result<Sketch, String> {
    let mut at = 0usize;
    let mut holes = Vec::new();
    let lit = read(v, ids, &mut at, &mut holes)?;
    if at != ids.len() {
        return Err("tokens after the end".into());
    }
    Ok(Sketch { lit, holes })
}

fn read(v: &DecVocab, ids: &[u32], at: &mut usize, holes: &mut Vec<Ty>) -> Result<Lit, String> {
    let id = *ids.get(*at).ok_or("the sequence ends early")?;
    *at += 1;
    Ok(match v.kind(id) {
        Kind::App { args, .. } => {
            let mut x = vec![Lit::Str(v.name(id).to_string())];
            for _ in args {
                x.push(read(v, ids, at, holes)?);
            }
            Lit::Tuple(x)
        }
        Kind::Lam => Lit::Tuple(vec![Lit::Str("lam".into()), read(v, ids, at, holes)?]),
        Kind::Input(_) | Kind::LamVar(..) => var(&v.name(id)["var:".len()..]),
        Kind::Int(i) => cst(Lit::Int(*i)),
        Kind::Bool(b) => cst(Lit::Bool(*b)),
        Kind::StrOpen => {
            let lid = *ids.get(*at).ok_or("the string ends early")?;
            *at += 1;
            let Kind::StrLen(n) = v.kind(lid) else { return Err("a string without its length".into()) };
            let mut s = String::new();
            for _ in 0..*n {
                let cid = *ids.get(*at).ok_or("the string ends early")?;
                *at += 1;
                let Kind::Char(ch) = v.kind(cid) else { return Err("a string's character".into()) };
                s.push(*ch);
            }
            let cl = *ids.get(*at).ok_or("the string ends early")?;
            *at += 1;
            if *v.kind(cl) != Kind::StrClose {
                return Err("a string without its close".into());
            }
            cst(Lit::Str(s))
        }
        Kind::Hole(t) => {
            holes.push(*t);
            var(&format!("{HOLE_VAR}{}", holes.len() - 1))
        }
        k => return Err(format!("{k:?} where a value is read")),
    })
}

/// `e` with hole `__holeK` replaced by the constant `vals[K]`.
pub fn fill_holes(e: &Lit, vals: &[Lit]) -> Lit {
    match e {
        Lit::Tuple(x) => {
            if let (Some("var"), [_, Lit::Str(n)]) = (x.first().and_then(Lit::as_str), x.as_slice()) {
                if let Some(k) = n.strip_prefix(HOLE_VAR).and_then(|k| k.parse::<usize>().ok()) {
                    if let Some(c) = vals.get(k) {
                        return cst(c.clone());
                    }
                }
                return e.clone();
            }
            Lit::Tuple(x.iter().map(|c| fill_holes(c, vals)).collect())
        }
        o => o.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::prefix;
    use rand::{Rng, SeedableRng};

    fn vocab() -> DecVocab {
        let enc = Vocab::build(&["(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))", "(t_s0002 h0 h1)", "(fold_l (lam (add s a)) 0 h0)", "(map_c (lam (upper c)) h0)"]);
        DecVocab::new(&enc, &[TokSig { token: "t_s0002".into(), params: vec!["int".into(), "int".into()], ret: "int".into() }])
    }

    #[test]
    fn vocabulary_masks_unknown_and_lossy_entries() {
        let v = vocab();
        for n in ["<unk_tok>", "<unk_op>", "<unk_var>", "<pad>", "_mask", "table", "thresh", "scan_vis", "i:+3d", "slen:9", "c:?", "…", "none"] {
            assert!(v.id(n).is_none(), "{n} is masked");
        }
        for n in ["add", "map_l", "t_s0002", "var:h0", "var:v", "lam", "i:-16", "i:64", "true", "s<", "slen:8", "c:a", "s>", "?int", "?str", "?lint", "?lstr"] {
            assert!(v.id(n).is_some(), "{n} is a token");
        }
    }

    #[test]
    fn programs_round_trip_through_tokens_and_sketches() {
        let v = vocab();
        let cases: &[(&str, &[Ty], Ty)] = &[
            ("(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))", &[Ty::Int, Ty::LInt], Ty::Int),
            ("(t_s0002 h0 h1)", &[Ty::Int, Ty::Int], Ty::Int),
            ("(fold_l (lam (add s a)) 0 h0)", &[Ty::LInt], Ty::Int),
            ("(cat h0 \"ab c\")", &[Ty::Str], Ty::Str),
            ("(map_c (lam (upper c)) h0)", &[Ty::Str], Ty::Str),
            ("(ite_s (eq_s h0 \"\") \"\" (cat h0 \"y\"))", &[Ty::Str], Ty::Str),
        ];
        for (p, sig, ret) in cases {
            let lit = prefix::parse(p).unwrap();
            assert_eq!(infer_ty(&v, &lit, sig), Some(*ret), "{p}");
            let s = linearise(&v, &lit, sig, *ret, 128, false).unwrap();
            assert!(s.holes.is_empty());
            let sk = sketch(&v, &s.ids).unwrap();
            assert_eq!(prefix::to_prefix(&sk.lit).unwrap(), *p);
            // the grammar accepts the sequence token by token, and ends there
            let mut st = State::new(sig, *ret, 128);
            for (&id, &sl) in s.ids.iter().zip(&s.slots) {
                assert_eq!(st.slot().unwrap().id() as u8, sl);
                assert!(st.mask(&v)[id as usize], "{p}: {} allowed", v.name(id));
                st.push(v.kind(id));
            }
            assert!(st.done());
        }
        // literals the tokeniser cannot carry become typed holes, filled back in order
        let p = "(add (mul h0 1000) (cat_len \"abcdefghijk\"))";
        assert!(linearise(&v, &prefix::parse(p).unwrap(), &[Ty::Int], Ty::Int, 128, false).is_err(), "unknown operator");
        let p = "(add (mul h0 1000) (len_s (cat \"abcdefghijk\" \"é\")))";
        let s = linearise(&v, &prefix::parse(p).unwrap(), &[Ty::Int], Ty::Int, 128, false).unwrap();
        assert_eq!(s.holes, [Ty::Int, Ty::Str, Ty::Str]);
        let sk = sketch(&v, &s.ids).unwrap();
        assert_eq!(prefix::to_prefix(&sk.lit).unwrap(), "(add (mul h0 __hole0) (len_s (cat __hole1 __hole2)))");
        let filled = fill_holes(&sk.lit, &[Lit::Int(1000), Lit::Str("abcdefghijk".into()), Lit::Str("é".into())]);
        assert_eq!(prefix::to_prefix(&filled).unwrap(), p);
        let s = linearise(&v, &prefix::parse("(sum_l [1 2 300])").unwrap(), &[], Ty::Int, 128, false).unwrap();
        assert_eq!(s.holes, [Ty::LInt]);
        // every string a hole on request
        let s = linearise(&v, &prefix::parse("(cat h0 \"y\")").unwrap(), &[Ty::Str], Ty::Str, 128, true).unwrap();
        assert_eq!(s.holes, [Ty::Str]);
        // ill-typed and unsupported programs are refused
        for (p, sig) in [("(add h0 \"a\")", vec![Ty::Int]), ("(add h1 1)", vec![Ty::Int]), ("(add v 1)", vec![Ty::Int]), ("(table h0 (pairs (1 2)))", vec![Ty::Int])] {
            assert!(linearise(&v, &prefix::parse(p).unwrap(), &sig, Ty::Int, 128, false).is_err(), "{p}");
        }
        // too long for max_len
        assert!(linearise(&v, &prefix::parse("(add (add h0 1) 2)").unwrap(), &[Ty::Int], Ty::Int, 4, false).is_err());
    }

    /// Random walks under the mask always end within max_len and give a sketch that parses and
    /// type-checks under the discovery language's strict checker.
    #[test]
    fn masked_random_walks_are_well_typed_programs() {
        use crate::disc::bank::Lang;
        use crate::disc::propose::type_check;
        let v = vocab();
        let lib = Library::empty();
        let lang = Lang::poc(&lib);
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut n_holes = 0;
        for i in 0..400 {
            let (sig, ret) = match i % 4 { 0 => (vec![Ty::Int], Ty::Int), 1 => (vec![Ty::Str], Ty::Str), 2 => (vec![Ty::LInt, Ty::Int], Ty::Bool), _ => (vec![Ty::Str], Ty::LInt) };
            let max_len = 6 + i % 40;
            let mut st = State::new(&sig, ret, max_len);
            let mut ids = Vec::new();
            while !st.done() {
                let m = st.mask(&v);
                // no library token here: the empty library's language cannot type it
                let ok: Vec<u32> = (0..v.len() as u32).filter(|&j| m[j as usize] && v.name(j) != "t_s0002").collect();
                assert!(!ok.is_empty(), "a dead end");
                let j = ok[r.gen_range(0..ok.len())];
                st.push(v.kind(j));
                ids.push(j);
                assert!(st.len <= max_len);
            }
            let sk = sketch(&v, &ids).unwrap();
            n_holes += sk.holes.len();
            // holes typed by their constants
            let vals: Vec<Lit> = sk.holes.iter().map(|t| match t { Ty::Int => Lit::Int(1000), Ty::Str => Lit::Str("abcdefghij".into()), Ty::LInt => Lit::List(vec![Lit::Int(1)]), _ => Lit::List(vec![Lit::Str("a".into())]) }).collect();
            let full = fill_holes(&sk.lit, &vals);
            let text = prefix::to_prefix(&full).unwrap();
            let back = prefix::parse(&text).unwrap();
            let vt: Vec<(String, Ty)> = sig.iter().enumerate().map(|(k, t)| (format!("h{k}"), *t)).collect();
            type_check(&lang, &back, &vt, ret).unwrap_or_else(|e| panic!("{text}: {e}"));
        }
        assert!(n_holes > 0);
    }
}
