//! A small backtracking regular-expression engine with the matching semantics of CPython's `re`
//! (sre) for the patterns that perception uses (no crates). sre is a backtracking matcher: at each
//! start position, alternatives are tried left to right, greedy quantifiers try the longest run
//! first and give back one item at a time, lazy ones the shortest first; lookarounds are atomic.
//! This engine compiles a pattern to the same kind of program (split, jump, save) and runs it by
//! depth-first backtracking in that priority order, so `search`, `finditer`, `fullmatch`, `sub`
//! and `split` return what Python returns, captures included.
//!
//! Supported syntax (all that the perception patterns use): literals, `.`, escapes (`\d \w \s \D
//! \W \S \b \B`, `\xHH`, `\n \t \r \f \v`, escaped punctuation), classes `[...]` / `[^...]` with
//! ranges and escapes, groups `(...)`, `(?:...)`, lookarounds `(?=...)`, `(?!...)`, `(?<=...)`,
//! `(?<!...)` (fixed width), alternation, quantifiers `? * + {m} {m,} {m,n}` and their lazy forms.
//! Character classes follow Python's str patterns: `\w` is `isalnum()` or `_`, `\s` is
//! `str.isspace()`, `\d` is a decimal digit. Non-ASCII decimal digits (category Nd outside ASCII)
//! are not recognised by `\d` here; the texts and messages in scope are ASCII apart from `–`
//! (U+2013), which only appears as a literal. `re.I` folds both sides with the simple lowercase
//! mapping (identical to sre's for these texts).

#[derive(Clone, Debug)]
enum CItem {
    Ch(char),
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Char(char),
    Any,
    Class(Vec<CItem>, bool),
    Bound(bool),
    Group(Box<Ast>, Option<usize>),
    Look(Box<Ast>, bool, bool),
    Cat(Vec<Ast>),
    Alt(Vec<Ast>),
    Rep(Box<Ast>, usize, Option<usize>, bool),
}

#[derive(Clone, Debug)]
enum Inst {
    Char(char),
    Any,
    Class(Vec<CItem>, bool),
    Split(usize, usize),
    Jmp(usize),
    Save(usize),
    Bound(bool),
    Look(Vec<Inst>, bool, Option<usize>),
    Match,
}

pub struct Re {
    prog: Vec<Inst>,
    ngroups: usize,
    icase: bool,
}

/// A match: char-index spans of group 0 and the capture groups.
#[derive(Clone, Debug)]
pub struct M {
    pub start: usize,
    pub end: usize,
    caps: Vec<Option<usize>>,
    text: Vec<char>,
}

impl M {
    pub fn group(&self, i: usize) -> Option<String> {
        if i == 0 {
            return Some(self.text[self.start..self.end].iter().collect());
        }
        match (self.caps.get(2 * i).copied().flatten(), self.caps.get(2 * i + 1).copied().flatten()) {
            (Some(a), Some(b)) => Some(self.text[a..b].iter().collect()),
            _ => None,
        }
    }
}

pub fn is_word(c: char) -> bool { c == '_' || c.is_alphanumeric() }
pub fn is_space(c: char) -> bool { c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) }
pub fn is_digit(c: char) -> bool { c.is_ascii_digit() }

fn fold(c: char) -> char {
    let mut l = c.to_lowercase();
    match (l.next(), l.next()) {
        (Some(x), None) => x,
        _ => c,
    }
}

fn upper(c: char) -> char {
    let mut l = c.to_uppercase();
    match (l.next(), l.next()) {
        (Some(x), None) => x,
        _ => c,
    }
}

fn citem(it: &CItem, c: char) -> bool {
    match it {
        CItem::Ch(x) => *x == c,
        CItem::Range(a, b) => *a <= c && c <= *b,
        CItem::Digit(n) => is_digit(c) != *n,
        CItem::Word(n) => is_word(c) != *n,
        CItem::Space(n) => is_space(c) != *n,
    }
}

struct Parser<'a> {
    p: &'a [char],
    i: usize,
    ngroups: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> { self.p.get(self.i).copied() }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn alt(&mut self) -> Ast {
        let mut alts = vec![self.cat()];
        while self.eat('|') {
            alts.push(self.cat());
        }
        if alts.len() == 1 { alts.pop().unwrap() } else { Ast::Alt(alts) }
    }
    fn cat(&mut self) -> Ast {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let a = self.atom();
            items.push(self.quant(a));
        }
        match items.len() {
            0 => Ast::Empty,
            1 => items.pop().unwrap(),
            _ => Ast::Cat(items),
        }
    }
    fn num(&mut self) -> Option<usize> {
        let s = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if s == self.i { None } else { self.p[s..self.i].iter().collect::<String>().parse().ok() }
    }
    fn quant(&mut self, a: Ast) -> Ast {
        let (min, max) = match self.peek() {
            Some('?') => { self.i += 1; (0, Some(1)) }
            Some('*') => { self.i += 1; (0, None) }
            Some('+') => { self.i += 1; (1, None) }
            Some('{') => {
                let save = self.i;
                self.i += 1;
                let m = self.num();
                let r = if self.eat('}') {
                    m.map(|m| (m, Some(m)))
                } else if self.eat(',') {
                    let n = self.num();
                    if self.eat('}') { Some((m.unwrap_or(0), n)) } else { None }
                } else {
                    None
                };
                match r {
                    Some(r) => r,
                    None => {
                        self.i = save;
                        return a;
                    }
                }
            }
            _ => return a,
        };
        let greedy = !self.eat('?');
        Ast::Rep(Box::new(a), min, max, greedy)
    }
    fn escape(&mut self) -> Result<CItem, Ast> {
        let c = self.p[self.i];
        self.i += 1;
        Ok(match c {
            'd' => CItem::Digit(false),
            'D' => CItem::Digit(true),
            'w' => CItem::Word(false),
            'W' => CItem::Word(true),
            's' => CItem::Space(false),
            'S' => CItem::Space(true),
            'b' => return Err(Ast::Bound(true)),
            'B' => return Err(Ast::Bound(false)),
            'n' => CItem::Ch('\n'),
            't' => CItem::Ch('\t'),
            'r' => CItem::Ch('\r'),
            'f' => CItem::Ch('\u{c}'),
            'v' => CItem::Ch('\u{b}'),
            'x' => {
                let h: String = self.p[self.i..self.i + 2].iter().collect();
                self.i += 2;
                CItem::Ch(char::from_u32(u32::from_str_radix(&h, 16).expect("pyre: bad \\x escape")).unwrap())
            }
            c if c.is_ascii_alphanumeric() => panic!("pyre: unsupported escape \\{c}"),
            c => CItem::Ch(c),
        })
    }
    fn atom(&mut self) -> Ast {
        let c = self.p[self.i];
        self.i += 1;
        match c {
            '.' => Ast::Any,
            '^' | '$' => panic!("pyre: anchors are not supported"),
            '\\' => match self.escape() {
                Ok(CItem::Ch(x)) => Ast::Char(x),
                Ok(it) => Ast::Class(vec![it], false),
                Err(a) => a,
            },
            '[' => {
                let neg = self.eat('^');
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    let c = self.peek().expect("pyre: unterminated class");
                    if c == ']' && !first {
                        self.i += 1;
                        break;
                    }
                    first = false;
                    self.i += 1;
                    let it = if c == '\\' {
                        match self.escape() {
                            Ok(it) => it,
                            Err(Ast::Bound(true)) => CItem::Ch('\u{8}'),
                            Err(_) => panic!("pyre: bad class escape"),
                        }
                    } else {
                        CItem::Ch(c)
                    };
                    if let CItem::Ch(lo) = it {
                        if self.peek() == Some('-') && self.p.get(self.i + 1).is_some_and(|&n| n != ']') {
                            self.i += 1;
                            let n = self.p[self.i];
                            self.i += 1;
                            let hi = if n == '\\' {
                                match self.escape() {
                                    Ok(CItem::Ch(h)) => h,
                                    _ => panic!("pyre: bad range"),
                                }
                            } else {
                                n
                            };
                            items.push(CItem::Range(lo, hi));
                            continue;
                        }
                    }
                    items.push(it);
                }
                Ast::Class(items, neg)
            }
            '(' => {
                let a = if self.eat('?') {
                    if self.eat(':') {
                        Ast::Group(Box::new(self.alt()), None)
                    } else if self.eat('!') {
                        Ast::Look(Box::new(self.alt()), true, false)
                    } else if self.eat('=') {
                        Ast::Look(Box::new(self.alt()), false, false)
                    } else if self.eat('<') {
                        let neg = if self.eat('!') { true } else { assert!(self.eat('=')); false };
                        Ast::Look(Box::new(self.alt()), neg, true)
                    } else {
                        panic!("pyre: unsupported group")
                    }
                } else {
                    self.ngroups += 1;
                    let g = self.ngroups;
                    Ast::Group(Box::new(self.alt()), Some(g))
                };
                assert!(self.eat(')'), "pyre: unbalanced parenthesis");
                a
            }
            c => Ast::Char(c),
        }
    }
}

fn width(a: &Ast) -> usize {
    match a {
        Ast::Empty | Ast::Bound(_) | Ast::Look(..) => 0,
        Ast::Char(_) | Ast::Any | Ast::Class(..) => 1,
        Ast::Group(x, _) => width(x),
        Ast::Cat(v) => v.iter().map(width).sum(),
        Ast::Alt(v) => {
            let w = width(&v[0]);
            assert!(v.iter().all(|x| width(x) == w), "pyre: lookbehind needs a fixed width");
            w
        }
        Ast::Rep(x, mn, mx, _) => {
            assert_eq!(Some(*mn), *mx, "pyre: lookbehind needs a fixed width");
            width(x) * mn
        }
    }
}

fn compile(a: &Ast, icase: bool, out: &mut Vec<Inst>) {
    match a {
        Ast::Empty => {}
        Ast::Char(c) => out.push(Inst::Char(if icase { fold(*c) } else { *c })),
        Ast::Any => out.push(Inst::Any),
        Ast::Class(v, n) => out.push(Inst::Class(v.clone(), *n)),
        Ast::Bound(b) => out.push(Inst::Bound(*b)),
        Ast::Group(x, g) => {
            if let Some(g) = g {
                out.push(Inst::Save(2 * g));
            }
            compile(x, icase, out);
            if let Some(g) = g {
                out.push(Inst::Save(2 * g + 1));
            }
        }
        Ast::Look(x, neg, behind) => {
            let mut sub = Vec::new();
            compile(x, icase, &mut sub);
            sub.push(Inst::Match);
            out.push(Inst::Look(sub, *neg, if *behind { Some(width(x)) } else { None }));
        }
        Ast::Cat(v) => v.iter().for_each(|x| compile(x, icase, out)),
        Ast::Alt(v) => {
            let mut jumps = Vec::new();
            for (k, x) in v.iter().enumerate() {
                if k + 1 < v.len() {
                    let sp = out.len();
                    out.push(Inst::Split(sp + 1, 0));
                    compile(x, icase, out);
                    jumps.push(out.len());
                    out.push(Inst::Jmp(0));
                    let next = out.len();
                    out[sp] = Inst::Split(sp + 1, next);
                } else {
                    compile(x, icase, out);
                }
            }
            let end = out.len();
            for j in jumps {
                out[j] = Inst::Jmp(end);
            }
        }
        Ast::Rep(x, mn, mx, greedy) => {
            for _ in 0..*mn {
                compile(x, icase, out);
            }
            match mx {
                None => {
                    let sp = out.len();
                    out.push(Inst::Split(0, 0));
                    compile(x, icase, out);
                    out.push(Inst::Jmp(sp));
                    let end = out.len();
                    out[sp] = if *greedy { Inst::Split(sp + 1, end) } else { Inst::Split(end, sp + 1) };
                }
                Some(m) => {
                    let mut splits = Vec::new();
                    for _ in *mn..*m {
                        splits.push(out.len());
                        out.push(Inst::Split(0, 0));
                        compile(x, icase, out);
                    }
                    let end = out.len();
                    for sp in splits {
                        out[sp] = if *greedy { Inst::Split(sp + 1, end) } else { Inst::Split(end, sp + 1) };
                    }
                }
            }
        }
    }
}

impl Re {
    pub fn new(pat: &str, icase: bool) -> Re {
        let p: Vec<char> = pat.chars().collect();
        let mut ps = Parser { p: &p, i: 0, ngroups: 0 };
        let ast = ps.alt();
        assert!(ps.i == p.len(), "pyre: trailing pattern text in {pat:?}");
        let mut prog = Vec::new();
        compile(&ast, icase, &mut prog);
        prog.push(Inst::Match);
        Re { prog, ngroups: ps.ngroups, icase }
    }

    fn class(&self, items: &[CItem], neg: bool, c: char) -> bool {
        let hit = items.iter().any(|it| citem(it, c))
            || (self.icase && (items.iter().any(|it| citem(it, fold(c))) || items.iter().any(|it| citem(it, upper(c)))));
        hit != neg
    }

    fn run(&self, prog: &[Inst], mut pc: usize, mut pos: usize, s: &[char], caps: &mut Vec<Option<usize>>, full: bool) -> Option<usize> {
        loop {
            match &prog[pc] {
                Inst::Char(c) => {
                    let ch = *s.get(pos)?;
                    if (if self.icase { fold(ch) } else { ch }) != *c {
                        return None;
                    }
                    pos += 1;
                    pc += 1;
                }
                Inst::Any => {
                    if *s.get(pos)? == '\n' {
                        return None;
                    }
                    pos += 1;
                    pc += 1;
                }
                Inst::Class(items, neg) => {
                    let ch = *s.get(pos)?;
                    if !self.class(items, *neg, ch) {
                        return None;
                    }
                    pos += 1;
                    pc += 1;
                }
                Inst::Bound(b) => {
                    let a = pos > 0 && is_word(s[pos - 1]);
                    let z = pos < s.len() && is_word(s[pos]);
                    if (a != z) != *b {
                        return None;
                    }
                    pc += 1;
                }
                Inst::Split(a, b) => {
                    if let Some(e) = self.run(prog, *a, pos, s, caps, full) {
                        return Some(e);
                    }
                    pc = *b;
                }
                Inst::Jmp(a) => pc = *a,
                Inst::Save(n) => {
                    let old = caps[*n];
                    caps[*n] = Some(pos);
                    if let Some(e) = self.run(prog, pc + 1, pos, s, caps, full) {
                        return Some(e);
                    }
                    caps[*n] = old;
                    return None;
                }
                Inst::Look(sub, neg, behind) => {
                    let ok = match behind {
                        Some(w) => pos >= *w && {
                            let st = pos - w;
                            let mut c2 = caps.clone();
                            self.run(sub, 0, st, &s[..pos], &mut c2, true).is_some()
                        },
                        None => {
                            let mut c2 = caps.clone();
                            self.run(sub, 0, pos, s, &mut c2, false).is_some()
                        }
                    };
                    if ok == *neg {
                        return None;
                    }
                    pc += 1;
                }
                Inst::Match => {
                    if full && pos != s.len() {
                        return None;
                    }
                    return Some(pos);
                }
            }
        }
    }

    fn at(&self, s: &[char], start: usize, full: bool) -> Option<M> {
        let mut caps = vec![None; 2 * (self.ngroups + 1)];
        let e = self.run(&self.prog, 0, start, s, &mut caps, full)?;
        Some(M { start, end: e, caps, text: s.to_vec() })
    }

    /// `re.search` from char index `from`.
    pub fn search_at(&self, s: &[char], from: usize) -> Option<M> {
        (from..=s.len()).find_map(|i| self.at(s, i, false))
    }

    pub fn search(&self, s: &str) -> Option<M> {
        let c: Vec<char> = s.chars().collect();
        self.search_at(&c, 0)
    }

    pub fn is_match(&self, s: &str) -> bool { self.search(s).is_some() }

    pub fn fullmatch(&self, s: &str) -> Option<M> {
        let c: Vec<char> = s.chars().collect();
        self.at(&c, 0, true)
    }

    /// `re.finditer` (no pattern in scope matches the empty string; an empty match advances one char).
    pub fn finditer(&self, s: &str) -> Vec<M> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i <= c.len() {
            match self.search_at(&c, i) {
                Some(m) => {
                    i = if m.end == m.start { m.end + 1 } else { m.end };
                    out.push(m);
                }
                None => break,
            }
        }
        out
    }

    /// `re.findall` for a pattern without groups (the whole match).
    pub fn findall0(&self, s: &str) -> Vec<String> { self.finditer(s).iter().map(|m| m.group(0).unwrap()).collect() }

    /// `re.sub(pattern, f, s, count)` (count 0 = all) with a function replacement.
    pub fn sub_fn(&self, s: &str, count: usize, f: &mut dyn FnMut(&M) -> String) -> String {
        let c: Vec<char> = s.chars().collect();
        let mut out = String::new();
        let mut last = 0;
        let mut n = 0;
        for m in self.finditer(s) {
            if count > 0 && n >= count {
                break;
            }
            out.extend(&c[last..m.start]);
            out.push_str(&f(&m));
            last = m.end;
            n += 1;
        }
        out.extend(&c[last..]);
        out
    }

    /// `re.sub` with a literal replacement (one without backslashes; panics otherwise, since
    /// Python would process its escapes).
    pub fn sub_lit(&self, s: &str, repl: &str, count: usize) -> String {
        assert!(!repl.contains('\\'), "pyre: replacement template with a backslash is not supported");
        self.sub_fn(s, count, &mut |_| repl.to_string())
    }

    /// `re.split` for a pattern without groups.
    pub fn split(&self, s: &str) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        let mut last = 0;
        for m in self.finditer(s) {
            out.push(c[last..m.start].iter().collect());
            last = m.end;
        }
        out.push(c[last..].iter().collect());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values printed by CPython 3.12.4.
    #[test]
    fn backtracking_matches_python() {
        let unit = r"(?:letters?|characters?)";
        let r = Re::new(&(String::from(r"\bfrom (-?\d+) to (-?\d+)(?! ") + unit + ")"), true);
        let m = r.search("numbers from 1 to 12 letters").unwrap();
        assert_eq!((m.group(1).unwrap(), m.group(2).unwrap()), ("1".to_string(), "1".to_string()));
        let r = Re::new(r"(?:number|integer)s?\b[^.;]*?\bfrom (-?\d+) (?:to|through|up to) (-?\d+)", true);
        let m = r.search("A Number taken from -5 up to 7.").unwrap();
        assert_eq!((m.group(1).unwrap(), m.group(2).unwrap()), ("-5".to_string(), "7".to_string()));
        let r = Re::new(r"\s*-?\d+(?:\s*[^\w\s-]?\s*-?\d+)+\s*", false);
        assert!(r.fullmatch("3 5").is_some() && r.fullmatch("12,7").is_some() && r.fullmatch("1-2").is_some());
        assert!(r.fullmatch("12").is_some() && r.fullmatch("a1 2").is_none());
        let r = Re::new(r",?\s+(?:and|or)\s+", false);
        assert_eq!(r.sub_lit("A, B and C or D", ", ", 0), "A, B, C, D");
        let r = Re::new(r"[^\w']+", false);
        assert_eq!(r.split("ka vek-ri's!"), ["ka", "vek", "ri's", ""]);
        let r = Re::new(r"(?<!\w)ab(?!\w)", false);
        assert_eq!(r.search("xab ab").unwrap().start, 4);
        let r = Re::new(r#"[.;:()\x00\"\[\]{}]"#, false);
        assert_eq!(r.split("a.b[c]"), ["a", "b", "c", ""]);
    }
}
