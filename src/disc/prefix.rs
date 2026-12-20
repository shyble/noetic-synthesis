//! The prefix surface syntax of the discovery language (plan A, A2): the form an LLM reads and
//! writes, translated deterministically both ways to the tree literal (`Lit`) the engine compiles.
//! `to_prefix` writes the one canonical text of a tree; `parse` reads canonical text (and the few
//! aliases below) back to the identical tree. Purely syntactic: heads, arities and types are not
//! checked here (that is the type guard's job when a proposal is compiled).
//!
//! ```text
//! Grammar (prefix form of Noetic's program language)
//!
//! expr  := NAME                         a variable: h0 h1 h2 (inputs), v (fu/fp lambdas),
//!                                       s a (fb lambdas: state, element), c (fc lambdas),
//!                                       s0 s1 ... (machine state), x, ...
//!        | INT | STR | true | false     a constant: 3  -2  "way"  true
//!        | [value ...]                  a list constant: [1 2 3]  ["a" "b"]  []
//!        | (OP expr ...)                an application of a primitive or a library token:
//!                                       (add (mul h0 3) -2)   (t_s0158 h0)
//!        | (lam expr)                   a lambda, only where an operator takes one; its
//!                                       variables are fixed by the operator (see the list):
//!                                       (map_l (lam (mul v v)) h0)
//!                                       (fold_l (lam (add s a)) 0 h0)
//!        | (table expr (pairs (value value) ...))
//!                                       lookup: the value paired with expr's value
//!        | (thresh expr LO HI expr1 expr2)
//!                                       expr1 when expr <= LO, expr2 when expr >= HI
//!        | (scan_vis (init value ...) (on KEY expr ...) ...)
//!                                       visible machine over seq: state s0 s1 ...; on each
//!                                       action KEY the state becomes the row's exprs
//!        | (scan_hid INIT NEXT OUT TABLE MODE)
//!                                       hidden machine over seq: state s, input a; NEXT is the
//!                                       next state, OUT the output expr or none, TABLE none or
//!                                       (pairs ...), MODE "steps" or "final"
//!        | (tuple value ...)            a tuple constant
//!        | (var STR) | (const value)    explicit forms (a variable name that is not a NAME;
//!                                       (const none))
//! value := INT | STR | true | false | none | [value ...] | (tuple value ...)
//! NAME  := [A-Za-z_][A-Za-z0-9_]*, not true, false or none
//! INT   := -?[0-9]+
//! STR   := "..." with \" \\ \n \t \r \uXXXX escapes
//! ```
//! Aliases accepted on reading only: `λ` for `lam`. Whitespace (spaces, tabs, newlines) separates
//! items; nothing else is allowed between them.

use std::fmt::Write as _;

use super::lang::{Arg, LamKind, PRIMS};
use super::lit::Lit;

const RESERVED_HEADS: &[&str] = &["var", "const", "lam", "λ", "tuple", "table", "thresh", "scan_vis", "scan_hid", "pairs", "init", "on"];

fn is_name(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_')
        && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        && !matches!(s, "true" | "false" | "none")
}

// --------------------------------------------------------------------------------------- Lit → prefix

/// The canonical prefix text of a tree. Err names the first node outside the grammar.
pub fn to_prefix(e: &Lit) -> Result<String, String> {
    let mut out = String::new();
    expr(e, &mut out)?;
    Ok(out)
}

fn bad<T>(what: &str, e: &Lit) -> Result<T, String> { Err(format!("{what}: {}", e.py_repr())) }

fn expr(e: &Lit, out: &mut String) -> Result<(), String> {
    let Lit::Tuple(v) = e else { return bad("not a tree node", e) };
    let Some(h) = v.first().and_then(Lit::as_str) else { return bad("a node without a str head", e) };
    match h {
        "var" => match v.as_slice() {
            [_, Lit::Str(n)] if is_name(n) => out.push_str(n),
            [_, Lit::Str(n)] => { out.push_str("(var "); write_str(n, out); out.push(')'); }
            _ => return bad("malformed var", e),
        },
        "const" => match v.as_slice() {
            [_, Lit::None] => out.push_str("(const none)"),
            [_, c] => value(c, out)?,
            _ => return bad("malformed const", e),
        },
        "lam" => match v.as_slice() {
            [_, b] => { out.push_str("(lam "); expr(b, out)?; out.push(')'); }
            _ => return bad("malformed lam", e),
        },
        "table" => match v.as_slice() {
            [_, k, t] => { out.push_str("(table "); expr(k, out)?; out.push(' '); pairs(t, out)?; out.push(')'); }
            _ => return bad("malformed table", e),
        },
        "thresh" => match v.as_slice() {
            [_, f, lo, hi, a, b] => {
                out.push_str("(thresh ");
                expr(f, out)?;
                for x in [lo, hi] { out.push(' '); value(x, out)?; }
                for x in [a, b] { out.push(' '); expr(x, out)?; }
                out.push(')');
            }
            _ => return bad("malformed thresh", e),
        },
        "scan_vis" => match v.as_slice() {
            [_, Lit::Tuple(init), Lit::Dict(rows)] => {
                out.push_str("(scan_vis (init");
                for x in init { out.push(' '); value(x, out)?; }
                out.push(')');
                for (k, row) in rows {
                    let Lit::Tuple(row) = row else { return bad("a scan_vis row that is not a tuple", e) };
                    out.push_str(" (on ");
                    value(k, out)?;
                    for x in row { out.push(' '); expr(x, out)?; }
                    out.push(')');
                }
                out.push(')');
            }
            _ => return bad("malformed scan_vis", e),
        },
        "scan_hid" => match v.as_slice() {
            [_, init, next, o, t, mode] => {
                out.push_str("(scan_hid ");
                value(init, out)?;
                out.push(' ');
                expr(next, out)?;
                out.push(' ');
                if *o == Lit::None { out.push_str("none") } else { expr(o, out)? }
                out.push(' ');
                if *t == Lit::None { out.push_str("none") } else { pairs(t, out)? }
                out.push(' ');
                value(mode, out)?;
                out.push(')');
            }
            _ => return bad("malformed scan_hid", e),
        },
        _ => {
            if !is_name(h) || RESERVED_HEADS.contains(&h) {
                return bad("a head that is not a NAME", e);
            }
            out.push('(');
            out.push_str(h);
            for a in &v[1..] { out.push(' '); expr(a, out)?; }
            out.push(')');
        }
    }
    Ok(())
}

fn pairs(t: &Lit, out: &mut String) -> Result<(), String> {
    let Lit::Tuple(ps) = t else { return bad("pairs that are not a tuple", t) };
    out.push_str("(pairs");
    for p in ps {
        let Lit::Tuple(kv) = p else { return bad("a pair that is not a tuple", p) };
        let [k, x] = kv.as_slice() else { return bad("a pair that is not two items", p) };
        out.push_str(" (");
        value(k, out)?;
        out.push(' ');
        value(x, out)?;
        out.push(')');
    }
    out.push(')');
    Ok(())
}

fn value(c: &Lit, out: &mut String) -> Result<(), String> {
    match c {
        Lit::None => out.push_str("none"),
        Lit::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Lit::Int(i) => { let _ = write!(out, "{i}"); }
        Lit::Str(s) => write_str(s, out),
        Lit::List(v) => {
            out.push('[');
            for (k, x) in v.iter().enumerate() {
                if k > 0 { out.push(' '); }
                value(x, out)?;
            }
            out.push(']');
        }
        Lit::Tuple(v) => {
            out.push_str("(tuple");
            for x in v { out.push(' '); value(x, out)?; }
            out.push(')');
        }
        Lit::Dict(_) => return bad("a dict value", c),
    }
    Ok(())
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || (0x7f..0xa0).contains(&(c as u32)) => { let _ = write!(out, "\\u{:04x}", c as u32); }
            c => out.push(c),
        }
    }
    out.push('"');
}

// --------------------------------------------------------------------------------------- prefix → Lit

#[derive(Clone, Debug, PartialEq)]
enum Tok { Open, Close, LOpen, LClose, Str(String), Atom(String) }

fn lex(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let mut out = Vec::new();
    let mut it = src.char_indices().peekable();
    while let Some(&(i, c)) = it.peek() {
        match c {
            c if c.is_whitespace() => { it.next(); }
            '(' => { it.next(); out.push((Tok::Open, i)); }
            ')' => { it.next(); out.push((Tok::Close, i)); }
            '[' => { it.next(); out.push((Tok::LOpen, i)); }
            ']' => { it.next(); out.push((Tok::LClose, i)); }
            '"' => {
                it.next();
                let mut s = String::new();
                loop {
                    let Some((j, c)) = it.next() else { return Err(format!("unterminated string at {i}")) };
                    match c {
                        '"' => break,
                        '\\' => match it.next() {
                            Some((_, '"')) => s.push('"'),
                            Some((_, '\\')) => s.push('\\'),
                            Some((_, 'n')) => s.push('\n'),
                            Some((_, 't')) => s.push('\t'),
                            Some((_, 'r')) => s.push('\r'),
                            Some((_, 'u')) => {
                                let h: String = (0..4).filter_map(|_| it.next().map(|x| x.1)).collect();
                                let cp = u32::from_str_radix(&h, 16).ok().filter(|_| h.len() == 4).and_then(char::from_u32);
                                s.push(cp.ok_or_else(|| format!("bad \\u escape at {j}"))?);
                            }
                            _ => return Err(format!("bad escape at {j}")),
                        },
                        c => s.push(c),
                    }
                }
                out.push((Tok::Str(s), i));
            }
            _ => {
                let mut a = String::new();
                while let Some(&(_, c)) = it.peek() {
                    if c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '"') { break; }
                    a.push(c);
                    it.next();
                }
                out.push((Tok::Atom(a), i));
            }
        }
    }
    Ok(out)
}

struct P { t: Vec<(Tok, usize)>, i: usize, end: usize }

impl P {
    fn pos(&self) -> usize { self.t.get(self.i).map_or(self.end, |x| x.1) }
    fn err<T>(&self, m: &str) -> Result<T, String> { Err(format!("{m} at {}", self.pos())) }
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i).map(|x| &x.0) }
    fn next(&mut self) -> Option<Tok> { let x = self.t.get(self.i).map(|x| x.0.clone()); self.i += 1; x }
    fn close(&mut self) -> Result<(), String> {
        if self.peek() == Some(&Tok::Close) { self.i += 1; Ok(()) } else { self.err("expected ')'") }
    }
    fn at_close(&self) -> bool { self.peek() == Some(&Tok::Close) }
    fn head(&mut self, want: &str) -> Result<(), String> {
        match self.next() {
            Some(Tok::Open) => {}
            _ => { self.i -= 1; return self.err(&format!("expected ({want}")); }
        }
        match self.next() {
            Some(Tok::Atom(a)) if a == want => Ok(()),
            _ => { self.i -= 1; self.err(&format!("expected ({want}")) }
        }
    }

    fn expr(&mut self) -> Result<Lit, String> {
        let c = |x: Lit| Lit::Tuple(vec![s("const"), x]);
        match self.next() {
            None => self.err("unexpected end"),
            Some(Tok::Close) | Some(Tok::LClose) => { self.i -= 1; self.err("unexpected closing bracket") }
            Some(Tok::Str(x)) => Ok(c(Lit::Str(x))),
            Some(Tok::LOpen) => { let l = self.list_rest()?; Ok(c(l)) }
            Some(Tok::Atom(a)) => match atom_value(&a) {
                Some(Lit::None) => { self.i -= 1; self.err("none is only a machine slot; write (const none)") }
                Some(v) => Ok(c(v)),
                None if is_name(&a) => Ok(Lit::Tuple(vec![s("var"), Lit::Str(a)])),
                None => { self.i -= 1; self.err(&format!("bad atom {a:?}")) }
            },
            Some(Tok::Open) => {
                let h = match self.next() {
                    Some(Tok::Atom(h)) => h,
                    _ => { self.i -= 1; return self.err("expected an operator after '('"); }
                };
                let r = match h.as_str() {
                    "var" => match self.next() {
                        Some(Tok::Str(n)) => Lit::Tuple(vec![s("var"), Lit::Str(n)]),
                        _ => { self.i -= 1; return self.err("expected a string after var"); }
                    },
                    "const" => { let v = self.value()?; c(v) }
                    "lam" | "λ" => { let b = self.expr()?; Lit::Tuple(vec![s("lam"), b]) }
                    "tuple" => c(self.tuple_rest()?),
                    "table" => { let k = self.expr()?; let t = self.pairs()?; Lit::Tuple(vec![s("table"), k, t]) }
                    "thresh" => {
                        let f = self.expr()?;
                        let (lo, hi) = (self.value()?, self.value()?);
                        let (a, b) = (self.expr()?, self.expr()?);
                        Lit::Tuple(vec![s("thresh"), f, lo, hi, a, b])
                    }
                    "scan_vis" => {
                        self.head("init")?;
                        let mut init = Vec::new();
                        while !self.at_close() { init.push(self.value()?); }
                        self.close()?;
                        let mut rows = Vec::new();
                        while !self.at_close() {
                            self.head("on")?;
                            let k = self.value()?;
                            let mut row = Vec::new();
                            while !self.at_close() { row.push(self.expr()?); }
                            self.close()?;
                            rows.push((k, Lit::Tuple(row)));
                        }
                        Lit::Tuple(vec![s("scan_vis"), Lit::Tuple(init), Lit::Dict(rows)])
                    }
                    "scan_hid" => {
                        let init = self.value()?;
                        let next = self.expr()?;
                        let o = if self.peek() == Some(&Tok::Atom("none".into())) { self.i += 1; Lit::None } else { self.expr()? };
                        let t = if self.peek() == Some(&Tok::Atom("none".into())) { self.i += 1; Lit::None } else { self.pairs()? };
                        let mode = self.value()?;
                        Lit::Tuple(vec![s("scan_hid"), init, next, o, t, mode])
                    }
                    h if RESERVED_HEADS.contains(&h) || !is_name(h) => { self.i -= 1; return self.err(&format!("{h:?} is not an operator here")); }
                    _ => {
                        let mut v = vec![Lit::Str(h)];
                        while !self.at_close() { v.push(self.expr()?); }
                        Lit::Tuple(v)
                    }
                };
                self.close()?;
                Ok(r)
            }
        }
    }

    fn pairs(&mut self) -> Result<Lit, String> {
        self.head("pairs")?;
        let mut ps = Vec::new();
        while !self.at_close() {
            if self.next() != Some(Tok::Open) { self.i -= 1; return self.err("expected a pair (KEY VALUE)"); }
            let (k, v) = (self.value()?, self.value()?);
            self.close()?;
            ps.push(Lit::Tuple(vec![k, v]));
        }
        self.close()?;
        Ok(Lit::Tuple(ps))
    }

    fn value(&mut self) -> Result<Lit, String> {
        match self.next() {
            Some(Tok::Str(x)) => Ok(Lit::Str(x)),
            Some(Tok::LOpen) => self.list_rest(),
            Some(Tok::Atom(a)) => match atom_value(&a) {
                Some(v) => Ok(v),
                None => { self.i -= 1; self.err(&format!("expected a value, found {a:?}")) }
            },
            Some(Tok::Open) => {
                if self.next() != Some(Tok::Atom("tuple".into())) { self.i -= 1; return self.err("expected a value (a tuple is (tuple ...))"); }
                let t = self.tuple_rest()?;
                self.close()?;
                Ok(t)
            }
            _ => { self.i -= 1; self.err("expected a value") }
        }
    }

    fn tuple_rest(&mut self) -> Result<Lit, String> {
        let mut v = Vec::new();
        while !self.at_close() { v.push(self.value()?); }
        Ok(Lit::Tuple(v))
    }

    fn list_rest(&mut self) -> Result<Lit, String> {
        let mut v = Vec::new();
        while self.peek() != Some(&Tok::LClose) {
            if self.peek().is_none() { return self.err("unterminated list"); }
            v.push(self.value()?);
        }
        self.i += 1;
        Ok(Lit::List(v))
    }
}

fn s(x: &str) -> Lit { Lit::Str(x.to_string()) }

fn atom_value(a: &str) -> Option<Lit> {
    match a {
        "true" => Some(Lit::Bool(true)),
        "false" => Some(Lit::Bool(false)),
        "none" => Some(Lit::None),
        _ => {
            let d = a.strip_prefix('-').unwrap_or(a);
            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) { a.parse::<i64>().ok().map(Lit::Int) } else { None }
        }
    }
}

/// One expression in prefix form as a tree literal. Err gives the reason and the byte offset.
pub fn parse(src: &str) -> Result<Lit, String> {
    let mut p = P { t: lex(src)?, i: 0, end: src.len() };
    let e = p.expr()?;
    if p.i < p.t.len() {
        return p.err("trailing text");
    }
    Ok(e)
}

// --------------------------------------------------------------------------------------- prompt text

/// The lambda kinds as the prompt describes them.
pub fn lam_kind_doc(k: LamKind) -> &'static str {
    match k {
        LamKind::Fu => "(lam INT-expr over v)",
        LamKind::Fp => "(lam BOOL-expr over v)",
        LamKind::Fb => "(lam INT-expr over s a)",
        LamKind::Fc => "(lam STR-expr over c)",
    }
}

/// One line per primitive, `name arg-types -> ret`, a lambda argument written as its kind, e.g.
/// `fold_l fb int lint -> int`; then one line per lambda kind. For prompts.
pub fn operator_list() -> String {
    let mut out = String::new();
    for (_, name, ret, args) in PRIMS {
        out.push_str(name);
        for a in *args {
            out.push(' ');
            out.push_str(match a { Arg::V(t) => t.name(), Arg::L(k) => k.name() });
        }
        let _ = writeln!(out, " -> {}", ret.name());
    }
    for k in [LamKind::Fu, LamKind::Fp, LamKind::Fb, LamKind::Fc] {
        let _ = writeln!(out, "{} = {}", k.name(), lam_kind_doc(k));
    }
    out
}

/// A library entry's line for prompts: `token arg-types -> ret = body` (the body in prefix form;
/// holes h0 h1 h2 are the arguments).
pub fn entry_line(e: &super::library::Entry) -> Result<String, String> {
    let mut out = e.token.clone();
    for t in &e.params { out.push(' '); out.push_str(t.name()); }
    let _ = write!(out, " -> {} = {}", e.ret_name, to_prefix(&e.body_lit)?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(py: &str) -> String {
        let l = Lit::parse(py).unwrap();
        let p = to_prefix(&l).unwrap_or_else(|e| panic!("{py}: {e}"));
        let back = parse(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        assert_eq!(back, l, "{py} -> {p}");
        assert_eq!(to_prefix(&back).unwrap(), p);
        p
    }

    #[test]
    fn canonical_forms() {
        assert_eq!(rt("('add', ('mul', ('var', 'x'), ('const', 3)), ('const', -2))"), "(add (mul x 3) -2)");
        assert_eq!(rt("('ite_s', ('vowel', ('var', 'h0')), ('cat', ('var', 'h0'), ('const', 'way')), ('const', \"it's\"))"),
                   "(ite_s (vowel h0) (cat h0 \"way\") \"it's\")");
        assert_eq!(rt("('fold_l', ('lam', ('add', ('var', 's'), ('var', 'a'))), ('const', 0), ('var', 'xs'))"), "(fold_l (lam (add s a)) 0 xs)");
        assert_eq!(rt("('t_s0158', ('var', 'h0'))"), "(t_s0158 h0)");
        assert_eq!(rt("('eq_i', ('const', True), ('const', [1, 2]))"), "(eq_i true [1 2])");
        assert_eq!(rt("('const', None)"), "(const none)");
        assert_eq!(rt("('const', (1, 'a'))"), "(tuple 1 \"a\")");
        assert_eq!(rt("('const', [(1,), []])"), "[(tuple 1) []]");
        assert_eq!(rt("('var', 'a b')"), "(var \"a b\")");
        assert_eq!(rt("('var', 'true')"), "(var \"true\")");
        assert_eq!(rt("('const', 'q\"\\\\\\n\\x01')"), "\"q\\\"\\\\\\n\\u0001\"");
        assert_eq!(rt("('thresh', ('var', 'x'), 37, 38, ('mul', ('const', 2), ('var', 'x')), ('add', ('var', 'x'), ('const', 37)))"),
                   "(thresh x 37 38 (mul 2 x) (add x 37))");
        assert_eq!(rt("('table', ('var', 'x'), ((1, 'a'), (2, 'b')))"), "(table x (pairs (1 \"a\") (2 \"b\")))");
        assert_eq!(rt("('scan_vis', (False, True, 0), {'A': (('not', ('var', 's0')), ('var', 's1'), ('var', 's2')), 1: ()})"),
                   "(scan_vis (init false true 0) (on \"A\" (not s0) s1 s2) (on 1))");
        assert_eq!(rt("('scan_hid', -3, ('var', 's'), None, ((True, 'candy'), (False, 'wait')), 'steps')"),
                   "(scan_hid -3 s none (pairs (true \"candy\") (false \"wait\")) \"steps\")");
        assert_eq!(rt("('scan_hid', 0, ('mod', ('add', ('var', 's'), ('var', 'a')), ('const', 7)), ('le', ('const', 7), ('var', 'a')), None, 'final')"),
                   "(scan_hid 0 (mod (add s a) 7) (le 7 a) none \"final\")");
        assert_eq!(rt("('scan_hid', 0, ('var', 's'), None, (), 'steps')"), "(scan_hid 0 s none (pairs) \"steps\")");
        assert_eq!(rt("('add', ('const', 1))"), "(add 1)");
    }

    #[test]
    fn reading() {
        let want = Lit::parse("('map_l', ('lam', ('mul', ('var', 'v'), ('var', 'v'))), ('var', 'h0'))").unwrap();
        assert_eq!(parse(" ( map_l\n\t(λ (mul v v))  h0 ) ").unwrap(), want);
        assert_eq!(parse("(const 5)").unwrap(), Lit::parse("('const', 5)").unwrap());
        assert_eq!(parse("(var \"h0\")").unwrap(), Lit::parse("('var', 'h0')").unwrap());
        for bad in ["", "(add 1", "(add 1))", "none", "(lam)", "(1 2)", "(on 1)", "(pairs)", "(add 1.5)", "\"abc", "(table x ((1 2)))",
                    "(scan_hid 0 s none none)", "(scan_vis (on 1))", "[1 x]", "(thresh x a 1 2 3)", "(add (tuple x))", "1 2"] {
            assert!(parse(bad).is_err(), "{bad:?} parsed");
        }
        assert!(to_prefix(&Lit::parse("('pairs', ('var', 'x'))").unwrap()).is_err());
        assert!(to_prefix(&Lit::parse("('add', 1)").unwrap()).is_err());
        assert!(to_prefix(&Lit::parse("('const', {1: 2})").unwrap()).is_err());
    }

    #[test]
    fn operator_list_covers_every_primitive() {
        let t = operator_list();
        assert_eq!(t.lines().count(), PRIMS.len() + 4);
        assert!(t.contains("fold_l fb int lint -> int\n"), "{t}");
        assert!(t.contains("map_c fc str -> str\n"));
    }
}
