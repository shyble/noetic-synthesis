//! The discovery language's productions, trees and node count (spec §2, §3, §3.6): the 63 base
//! primitives in `_PRIMS` order, the lambda kinds, and `Node`, compiled from the Python tree
//! literal with the same dispatch as the reference interpreter `_ev`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::lit::Lit;
use super::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty { Int, Bool, Str, LInt, LStr }

impl Ty {
    pub const ALL: [Ty; 5] = [Ty::Int, Ty::Bool, Ty::Str, Ty::LInt, Ty::LStr];
    pub fn name(self) -> &'static str {
        match self { Ty::Int => "int", Ty::Bool => "bool", Ty::Str => "str", Ty::LInt => "lint", Ty::LStr => "lstr" }
    }
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s { "int" => Ty::Int, "bool" => Ty::Bool, "str" => Ty::Str, "lint" => Ty::LInt, "lstr" => Ty::LStr, _ => return None })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LamKind { Fu, Fp, Fb, Fc }

impl LamKind {
    /// The bound variables, in argument order.
    pub fn vars(self) -> &'static [Sym] {
        match self { LamKind::Fu | LamKind::Fp => &[SYM_V], LamKind::Fb => &[SYM_S, SYM_A], LamKind::Fc => &[SYM_C] }
    }
    pub fn ret(self) -> Ty {
        match self { LamKind::Fu | LamKind::Fb => Ty::Int, LamKind::Fp => Ty::Bool, LamKind::Fc => Ty::Str }
    }
    pub fn name(self) -> &'static str {
        match self { LamKind::Fu => "fu", LamKind::Fp => "fp", LamKind::Fb => "fb", LamKind::Fc => "fc" }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arg { V(Ty), L(LamKind) }

macro_rules! prims {
    ($( $id:ident $name:literal $ret:ident [ $($a:expr),* ] ; )*) => {
        /// The base primitives, in `_PRIMS` (= `PRIM_NAMES`) order.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Prim { $($id),* }
        pub const PRIMS: &[(Prim, &str, Ty, &[Arg])] = &[ $( (Prim::$id, $name, Ty::$ret, &[$($a),*]) ),* ];
    };
}

use Arg::{L, V};
const I: Arg = V(Ty::Int);
const B: Arg = V(Ty::Bool);
const S: Arg = V(Ty::Str);
const LI: Arg = V(Ty::LInt);
const LS: Arg = V(Ty::LStr);
const FU: Arg = L(LamKind::Fu);
const FP: Arg = L(LamKind::Fp);
const FB: Arg = L(LamKind::Fb);
const FC: Arg = L(LamKind::Fc);

prims! {
    Add "add" Int [I, I]; Sub "sub" Int [I, I]; Mul "mul" Int [I, I]; Div "div" Int [I, I]; Mod "mod" Int [I, I];
    Neg "neg" Int [I]; Abs "abs" Int [I]; Min2 "min2" Int [I, I]; Max2 "max2" Int [I, I]; Revd "revd" Int [I];
    Dsum "dsum" Int [I]; IteI "ite_i" Int [B, I, I]; LenS "len_s" Int [S]; Apos "apos" Int [S];
    CountS "count_s" Int [S, S]; LenL "len_l" Int [LI]; SumL "sum_l" Int [LI]; MaxL "max_l" Int [LI];
    MinL "min_l" Int [LI]; HeadL "head_l" Int [LI]; LastL "last_l" Int [LI]; CountL "count_l" Int [LI, I];
    NthL "nth_l" Int [LI, I]; LenT "len_t" Int [LS]; IterCount "iter_count" Int [FU, FP, I];
    IterFinal "iter_final" Int [FU, FP, I]; FoldL "fold_l" Int [FB, I, LI];
    Lt "lt" Bool [I, I]; Le "le" Bool [I, I]; EqI "eq_i" Bool [I, I]; Even "even" Bool [I]; Not "not" Bool [B];
    And "and" Bool [B, B]; Or "or" Bool [B, B]; Xor "xor" Bool [B, B]; EqS "eq_s" Bool [S, S];
    Vowel "vowel" Bool [S]; Has "has" Bool [S, S];
    Cat "cat" Str [S, S]; Headc "headc" Str [S]; Tailc "tailc" Str [S]; Lastc "lastc" Str [S];
    Initc "initc" Str [S]; Revs "revs" Str [S]; Sorts "sorts" Str [S]; Upper "upper" Str [S];
    Take "take" Str [S, I]; Drop "drop" Str [S, I]; Replace "replace" Str [S, S, S]; IteS "ite_s" Str [B, S, S];
    Shift "shift" Str [S, I]; Tostr "tostr" Str [I]; MapC "map_c" Str [FC, S]; JoinT "join_t" Str [LS, S];
    NthT "nth_t" Str [LS, I];
    MapL "map_l" LInt [FU, LI]; FilterL "filter_l" LInt [FP, LI]; RevL "rev_l" LInt [LI]; SortL "sort_l" LInt [LI];
    ScanL "scan_l" LInt [FB, I, LI]; TakeL "take_l" LInt [LI, I]; DropL "drop_l" LInt [LI, I];
    RevT "rev_t" LStr [LS];
}

impl Prim {
    #[inline]
    pub fn info(self) -> &'static (Prim, &'static str, Ty, &'static [Arg]) { &PRIMS[self as usize] }
    pub fn name(self) -> &'static str { self.info().1 }
    pub fn ret(self) -> Ty { self.info().2 }
    pub fn args(self) -> &'static [Arg] { self.info().3 }
    pub fn is_ho(self) -> bool { self.args().iter().any(|a| matches!(a, Arg::L(_))) }
    pub fn by_name(n: &str) -> Option<Prim> {
        static M: OnceLock<HashMap<&'static str, Prim>> = OnceLock::new();
        M.get_or_init(|| PRIMS.iter().map(|p| (p.1, p.0)).collect()).get(n).copied()
    }
}

// --------------------------------------------------------------------------------------- symbols
pub type Sym = u32;
pub const SYM_V: Sym = 0;
pub const SYM_S: Sym = 1;
pub const SYM_A: Sym = 2;
pub const SYM_C: Sym = 3;
pub const SYM_SEQ: Sym = 4;
pub const SYM_H: [Sym; 3] = [5, 6, 7];
const SYM_S0: Sym = 8;
const N_STATE_PRE: u32 = 16;

struct Interner { by_name: HashMap<String, Sym>, names: Vec<String> }

fn interner() -> &'static Mutex<Interner> {
    static I: OnceLock<Mutex<Interner>> = OnceLock::new();
    I.get_or_init(|| {
        let mut it = Interner { by_name: HashMap::new(), names: Vec::new() };
        let mut pre: Vec<String> = ["v", "s", "a", "c", "seq", "h0", "h1", "h2"].iter().map(|s| s.to_string()).collect();
        pre.extend((0..N_STATE_PRE).map(|i| format!("s{i}")));
        for n in pre {
            let k = it.names.len() as Sym;
            it.by_name.insert(n.clone(), k);
            it.names.push(n);
        }
        Mutex::new(it)
    })
}

pub fn sym(name: &str) -> Sym {
    let mut it = interner().lock().unwrap();
    if let Some(&k) = it.by_name.get(name) {
        return k;
    }
    let k = it.names.len() as Sym;
    it.by_name.insert(name.to_string(), k);
    it.names.push(name.to_string());
    k
}

pub fn sym_name(k: Sym) -> String { interner().lock().unwrap().names[k as usize].clone() }

/// The state variable `s{i}` of a visible machine.
#[inline]
pub fn state_sym(i: usize) -> Sym {
    if (i as u32) < N_STATE_PRE { SYM_S0 + i as u32 } else { sym(&format!("s{i}")) }
}

// --------------------------------------------------------------------------------------- trees
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head { Prim(Prim), Tok(u32) }

#[derive(Clone, Debug)]
pub enum Node {
    Var(Sym),
    Const(Value),
    /// A lambda argument (only in a lambda-kind position of an application).
    Lam(Box<Node>),
    /// An application; every argument is kept (size counts them), evaluation reads the first
    /// `arity` (spec §3.1).
    App(Head, Vec<Node>),
    ScanVis { init: Vec<Value>, upd: Vec<(Value, Vec<Node>)> },
    ScanHid { init: Value, next: Box<Node>, out: Option<Box<Node>>, table: Vec<(Value, Value)>, table_len: usize, final_: bool },
    Table(Box<Node>, Vec<(Value, Value)>),
    Thresh(Box<Node>, Value, Value, Box<Node>, Box<Node>),
    /// Evaluation always fails (an unknown head, a malformed node, a `None` constant). Keeps the
    /// node count Python's `size` would give where it is defined.
    Fail(usize),
}

/// What a token head resolves to when compiling (the installed library).
pub trait Tokens {
    fn token(&self, name: &str) -> Option<(u32, usize)>;
    /// The token's argument types (and return type), for the type checker.
    fn token_sig(&self, _ix: u32) -> Option<(&[Ty], Ty)> { None }
}

pub struct NoTokens;
impl Tokens for NoTokens { fn token(&self, _: &str) -> Option<(u32, usize)> { None } }

impl Node {
    /// Compile a Python tree literal (spec §3.1 dispatch order).
    pub fn compile(l: &Lit, toks: &dyn Tokens) -> Node {
        let Lit::Tuple(v) = l else { return Node::Fail(lit_size(l)) };
        let Some(h) = v.first().and_then(|h| h.as_str()) else { return Node::Fail(lit_size(l)) };
        let fail = || Node::Fail(lit_size(l));
        match h {
            "var" => match v.get(1) {
                Some(Lit::Str(n)) => Node::Var(sym(n)),
                _ => fail(),
            },
            "const" => match v.get(1).and_then(Value::from_lit) {
                Some(x) => Node::Const(x),
                None => Node::Fail(1),
            },
            "scan_vis" => {
                let (Some(init), Some(Lit::Dict(upd))) = (v.get(1).and_then(|x| x.items()), v.get(2)) else { return fail() };
                let Some(init) = init.iter().map(Value::from_lit).collect::<Option<Vec<_>>>() else { return fail() };
                let mut rows = Vec::new();
                for (k, row) in upd {
                    let (Some(k), Some(row)) = (Value::from_lit(k), row.items()) else { return fail() };
                    rows.push((k, row.iter().map(|x| Node::compile(x, toks)).collect()));
                }
                Node::ScanVis { init, upd: rows }
            }
            "scan_hid" => {
                if v.len() != 6 { return fail(); }
                let Some(init) = Value::from_lit(&v[1]) else { return fail() };
                let next = Box::new(Node::compile(&v[2], toks));
                let out = if v[3] == Lit::None { None } else { Some(Box::new(Node::compile(&v[3], toks))) };
                let (table, table_len) = match &v[4] {
                    Lit::None => (vec![], 0),
                    t => match t.items().map(pairs) {
                        Some(Some(p)) => { let n = p.len(); (p, n) }
                        _ => return fail(),
                    },
                };
                let final_ = v[5].as_str() == Some("final");
                Node::ScanHid { init, next, out, table, table_len, final_ }
            }
            "table" => {
                let (Some(k), Some(Some(tab))) = (v.get(1), v.get(2).and_then(|t| t.items()).map(pairs)) else { return fail() };
                Node::Table(Box::new(Node::compile(k, toks)), tab)
            }
            "thresh" => {
                if v.len() != 6 { return fail(); }
                let (Some(lo), Some(hi)) = (Value::from_lit(&v[2]), Value::from_lit(&v[3])) else { return fail() };
                Node::Thresh(Box::new(Node::compile(&v[1], toks)), lo, hi,
                             Box::new(Node::compile(&v[4], toks)), Box::new(Node::compile(&v[5], toks)))
            }
            _ => {
                let head = if let Some(p) = Prim::by_name(h) {
                    Head::Prim(p)
                } else if let Some((t, _)) = toks.token(h) {
                    Head::Tok(t)
                } else {
                    return fail();
                };
                let kinds: Option<&[Arg]> = match head { Head::Prim(p) => Some(p.args()), Head::Tok(_) => None };
                let args = v[1..].iter().enumerate().map(|(i, a)| {
                    match kinds.and_then(|k| k.get(i)) {
                        Some(Arg::L(_)) => match a {
                            Lit::Tuple(t) if t.len() >= 2 && t[0].as_str() == Some("lam") => Node::Lam(Box::new(Node::compile(&t[1], toks))),
                            _ => Node::Lam(Box::new(Node::Fail(lit_size(a)))),
                        },
                        _ => Node::compile(a, toks),
                    }
                }).collect();
                Node::App(head, args)
            }
        }
    }

    /// `poc_dm_lang.size` (spec §3.6).
    pub fn size(&self) -> usize {
        match self {
            Node::Var(_) | Node::Const(_) => 1,
            Node::Lam(b) => b.size(),
            Node::App(_, a) => 1 + a.iter().map(|x| x.size()).sum::<usize>(),
            Node::ScanVis { init, upd } => 1 + init.len() + upd.iter().flat_map(|(_, r)| r.iter()).map(|x| x.size()).sum::<usize>(),
            Node::ScanHid { next, out, table_len, .. } => 2 + next.size() + out.as_ref().map_or(0, |o| o.size()) + table_len,
            Node::Table(k, t) => 1 + k.size() + t.len(),
            Node::Thresh(f, _, _, a, b) => 2 + f.size() + a.size() + b.size(),
            Node::Fail(n) => *n,
        }
    }
}

fn pairs(items: &[Lit]) -> Option<Vec<(Value, Value)>> {
    items.iter().map(|p| match p.items() {
        Some([k, v]) => Some((Value::from_lit(k)?, Value::from_lit(v)?)),
        _ => None,
    }).collect()
}

/// `size` on a raw literal tree, where it is defined (for nodes that compile to `Fail`).
pub fn lit_size(l: &Lit) -> usize {
    let Lit::Tuple(v) = l else { return 0 };
    match v.first().and_then(|h| h.as_str()) {
        Some("var") | Some("const") => 1,
        Some("lam") => v.get(1).map_or(0, lit_size),
        Some(_) => 1 + v[1..].iter().map(lit_size).sum::<usize>(),
        None => 0,
    }
}
