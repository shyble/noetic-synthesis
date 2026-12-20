//! Library entries (spec §4): the starter conversion (`m2_starter_adapter.convert` and its
//! self-test filter), acquired entries from a snapshot (`m2_library_FROZEN.json`), the install order,
//! the compiled-or-interpreted choice of `m2_lang._compile`, and the frozen prior's weights (§5).

use std::collections::{HashMap, HashSet};

use serde_json::Value as J;

use super::interp::call_entry;
use super::lang::{Head, Node, Prim, Tokens, Ty};
use super::lit::{from_json, Lit};
use super::value::{py_eq, Value};

pub const HOLES: [&str; 3] = ["h0", "h1", "h2"];
pub const VALUE_TYPES: [&str; 5] = ["int", "bool", "str", "lint", "lstr"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind { Func, Machine }

#[derive(Clone, Debug)]
pub struct MachineMeta {
    pub actions: Lit,
    pub shape: String,
    pub numeric: bool,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub token: String,
    pub name: String,
    pub provenance: String,
    pub kind: Kind,
    pub params: Vec<Ty>,
    /// The declared return type name (machine entries may declare `lstate`, `lbool`).
    pub ret_name: String,
    pub ret: Option<Ty>,
    pub body_lit: Lit,
    pub body: Node,
    pub seq_hole: Option<usize>,
    /// Python evaluates the body through `compile_expr` (true) or `evaluate` (false).
    pub compiled: bool,
    pub param_defaults: Vec<(usize, Lit)>,
    /// Natural values per hole index (role.natural).
    pub natural: Vec<(usize, Vec<Lit>)>,
    pub machine: Option<MachineMeta>,
    pub uses: i64,
    pub status: Option<String>,
    pub weight_override: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Prior { pub starter_mass: f64, pub w0: f64, pub beta: f64 }

impl Default for Prior {
    fn default() -> Prior { Prior { starter_mass: 0.25 * super::lang::PRIMS.len() as f64, w0: 1.0, beta: 1.0 } }
}

#[derive(Debug, Default)]
pub struct Report {
    pub records: usize,
    pub skipped: Vec<(String, String)>,
    pub self_test_failed: Vec<String>,
    pub self_test_cases: usize,
}

pub struct Library {
    /// Base entries first (starter, in record order), then acquired entries.
    pub entries: Vec<Entry>,
    pub n_base: usize,
    pub by_token: HashMap<String, u32>,
    /// Function entries in install order (`ordered_func_entries`).
    pub install_order: Vec<u32>,
    pub prior: Prior,
    pub report: Report,
    /// Per entry: whether a call costs more than a memo lookup (`heavy_entries`); the interpreter's
    /// memo of entry calls keeps only these. Set by `finish`; an entry beyond it is not kept.
    pub heavy: Vec<bool>,
}

impl Tokens for Library {
    fn token(&self, name: &str) -> Option<(u32, usize)> {
        let &t = self.by_token.get(name)?;
        let e = &self.entries[t as usize];
        (e.kind == Kind::Func).then_some((t, e.params.len()))
    }
    fn token_sig(&self, ix: u32) -> Option<(&[Ty], Ty)> {
        let e = &self.entries[ix as usize];
        Some((&e.params, e.ret?))
    }
}

// --------------------------------------------------------------------------------------- Lit helpers
fn tup(items: Vec<Lit>) -> Lit { Lit::Tuple(items) }
fn s(x: &str) -> Lit { Lit::Str(x.to_string()) }

/// Python `==` on JSON-like literals (bool and int compare numerically).
pub fn lit_eq(a: &Lit, b: &Lit) -> bool {
    match (a, b) {
        (Lit::Int(x), Lit::Bool(y)) | (Lit::Bool(y), Lit::Int(x)) => *x == *y as i64,
        (Lit::List(x), Lit::List(y)) | (Lit::Tuple(x), Lit::Tuple(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| lit_eq(p, q)),
        _ => a == b,
    }
}

fn jget<'a>(o: &'a J, k: &str) -> Option<&'a J> { o.as_object().and_then(|m| m.get(k)) }
fn jstr<'a>(o: &'a J, k: &str) -> Option<&'a str> { jget(o, k).and_then(|v| v.as_str()) }
fn jtruthy(v: Option<&J>) -> bool {
    match v {
        None | Some(J::Null) => false,
        Some(J::Bool(b)) => *b,
        Some(J::Number(n)) => n.as_f64() != Some(0.0),
        Some(J::String(s)) => !s.is_empty(),
        Some(J::Array(a)) => !a.is_empty(),
        Some(J::Object(o)) => !o.is_empty(),
    }
}

struct Subst<'a> {
    param: &'a [(String, Lit)],
    raw: &'a [(String, Lit)],
    var: &'a [(String, Lit)],
}

fn lookup<'a>(m: &'a [(String, Lit)], k: &str) -> Option<&'a Lit> { m.iter().find(|(n, _)| n == k).map(|(_, v)| v) }

/// `m2_starter_adapter._subst`: every tuple and dict value is walked; lists are not (spec §4.1, O5).
fn subst(e: &Lit, m: &Subst) -> Result<Lit, String> {
    match e {
        Lit::Tuple(v) => {
            if v.len() == 2 && v[0] == s("param") {
                if let Lit::Str(n) = &v[1] {
                    return lookup(m.param, n).cloned().ok_or_else(|| format!("KeyError: {n}"));
                }
            }
            if v.len() == 3 && v[0] == s("rawparam") {
                if let Lit::Str(n) = &v[1] {
                    let d = lookup(m.raw, n).ok_or_else(|| format!("KeyError: {n}"))?;
                    return match (d, &v[2]) {
                        (Lit::Int(a), Lit::Int(b)) => Ok(Lit::Int(a + b)),
                        _ => Err("TypeError: rawparam".into()),
                    };
                }
            }
            if v.len() == 2 && v[0] == s("var") {
                if let Lit::Str(n) = &v[1] {
                    if let Some(r) = lookup(m.var, n) {
                        return Ok(r.clone());
                    }
                }
            }
            Ok(Lit::Tuple(v.iter().map(|x| subst(x, m)).collect::<Result<_, _>>()?))
        }
        Lit::Dict(d) => Ok(Lit::Dict(d.iter().map(|(k, v)| Ok((k.clone(), subst(v, m)?))).collect::<Result<_, String>>()?)),
        _ => Ok(e.clone()),
    }
}

/// `m2_lang.free_vars` (lambda variables of a primitive's lambda argument and machine state
/// variables are bound).
pub fn free_vars(e: &Lit) -> Vec<String> {
    let mut out = Vec::new();
    fn go(e: &Lit, bound: &HashSet<String>, out: &mut Vec<String>) {
        let Lit::Tuple(v) = e else { return };
        let Some(h) = v.first().and_then(|h| h.as_str()) else {
            for a in &v[1..] { go(a, bound, out); }
            return;
        };
        match h {
            "var" => {
                if let Some(Lit::Str(n)) = v.get(1) {
                    if !bound.contains(n) && !out.contains(n) { out.push(n.clone()); }
                }
            }
            "const" => {}
            "lam" => { if let Some(b) = v.get(1) { go(b, bound, out); } }
            "scan_vis" => {
                let n = v.get(1).and_then(|i| i.items()).map_or(0, |i| i.len());
                let b: HashSet<String> = (0..n).map(|i| format!("s{i}")).collect();
                if let Some(Lit::Dict(d)) = v.get(2) {
                    for (_, row) in d { for x in row.items().unwrap_or(&[]) { go(x, &b, out); } }
                }
            }
            "scan_hid" => {
                let b: HashSet<String> = ["s", "a"].iter().map(|x| x.to_string()).collect();
                if let Some(x) = v.get(2) { go(x, &b, out); }
                if let Some(x) = v.get(3) { if *x != Lit::None { go(x, &b, out); } }
            }
            "table" => { if let Some(x) = v.get(1) { go(x, bound, out); } }
            "thresh" => { for i in [1, 4, 5] { if let Some(x) = v.get(i) { go(x, bound, out); } } }
            _ => {
                let p = Prim::by_name(h);
                for (i, a) in v[1..].iter().enumerate() {
                    if !matches!(a, Lit::Tuple(_)) { continue; }
                    let lk = p.and_then(|p| super::interp::lam_kind(p, i));
                    match (lk, a.head()) {
                        (Some(k), Some("lam")) => {
                            let mut b = bound.clone();
                            for &sv in k.vars() { b.insert(super::lang::sym_name(sv)); }
                            if let Lit::Tuple(t) = a { if let Some(body) = t.get(1) { go(body, &b, out); } }
                        }
                        _ => go(a, bound, out),
                    }
                }
            }
        }
    }
    go(e, &HashSet::new(), &mut out);
    out
}

/// Does `m2_lang._compile` use `compile_expr` for this body? (spec §4.2)
fn py_compilable(e: &Lit, installed: &dyn Fn(&str) -> bool) -> bool {
    let Lit::Tuple(v) = e else { return false };
    let Some(h) = v.first().and_then(|h| h.as_str()) else { return false };
    match h {
        "var" => matches!(v.get(1), Some(Lit::Str(n)) if !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')),
        "const" => v.len() >= 2,
        "lam" => false,
        _ => {
            let kinds: Vec<Option<super::lang::LamKind>> = if let Some(p) = Prim::by_name(h) {
                (0..p.args().len()).map(|i| super::interp::lam_kind(p, i)).collect()
            } else if installed(h) {
                vec![None; v.len() - 1]
            } else {
                return false;
            };
            if h == "ite_i" || h == "ite_s" {
                return v.len() == 4 && v[1..].iter().all(|x| py_compilable(x, installed));
            }
            v[1..].iter().zip(kinds.iter()).all(|(a, k)| match k {
                Some(_) => match a { Lit::Tuple(t) if t.len() >= 2 => py_compilable(&t[1], installed), _ => false },
                None => py_compilable(a, installed),
            })
        }
    }
}

/// Which entries' calls cost more than a memo lookup: an estimated evaluation cost (nodes, plus the
/// cost of the entries a body calls, a higher-order primitive counted as `HO_COST`) of at least
/// `HEAVY_COST`. Only a speed choice: the memo gives the same values for any entry.
pub fn heavy_entries(lib: &Library) -> Vec<bool> {
    const HEAVY_COST: usize = 24;
    const HO_COST: usize = 64;
    fn cost(n: &Node, c: &[Option<usize>]) -> usize {
        match n {
            Node::Var(_) | Node::Const(_) | Node::Fail(_) => 1,
            Node::Lam(b) => cost(b, c),
            Node::App(Head::Prim(p), a) => 1 + if p.is_ho() { HO_COST } else { 0 } + a.iter().map(|x| cost(x, c)).sum::<usize>(),
            Node::App(Head::Tok(t), a) => 1 + c.get(*t as usize).copied().flatten().unwrap_or(HO_COST) + a.iter().map(|x| cost(x, c)).sum::<usize>(),
            other => HO_COST + other.size(),
        }
    }
    let n = lib.entries.len();
    let mut c: Vec<Option<usize>> = vec![None; n];
    // dependencies first (the install order), then any entry outside it
    for i in lib.install_order.iter().map(|&i| i as usize).chain(0..n) {
        if i < n && c[i].is_none() {
            c[i] = Some(cost(&lib.entries[i].body, &c));
        }
    }
    c.into_iter().map(|x| x.unwrap_or(HO_COST) >= HEAVY_COST).collect()
}

impl Library {
    pub fn empty() -> Library {
        Library { entries: vec![], n_base: 0, by_token: HashMap::new(), install_order: vec![], prior: Prior::default(), report: Report::default(), heavy: vec![] }
    }

    /// The starter (`m2_starter/starter.jsonl`) as base entries, plus the acquired entries of a
    /// snapshot (`m2_library_FROZEN.json`) when given.
    pub fn load(starter_jsonl: &str, snapshot: Option<&str>) -> Result<Library, String> {
        let text = std::fs::read_to_string(starter_jsonl).map_err(|e| format!("{starter_jsonl}: {e}"))?;
        let mut lib = Library::empty();
        let recs: Vec<J> = text.lines().map(str::trim).filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        lib.report.records = recs.len();
        let mut base = Vec::new();
        for (i, rec) in recs.iter().enumerate() {
            let idx = i + 1;
            let name = jstr(rec, "name").unwrap_or("").to_string();
            match convert(rec, idx) {
                Ok(e) => base.push((e, rec)),
                Err(why) => lib.report.skipped.push((name, why)),
            }
        }
        // self-tests run through the entry (no tokens are installed while the starter loads)
        let mut kept = Vec::new();
        for (e, rec) in base {
            let mut probe = Library::empty();
            match self_test_ok(&mut probe, &e, rec) {
                Some(n) => { lib.report.self_test_cases += n; kept.push(e); }
                None => lib.report.self_test_failed.push(e.name.clone()),
            }
        }
        lib.n_base = kept.len();
        lib.entries = kept;
        if let Some(path) = snapshot {
            let d: J = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| e.to_string())?;
            if let Some(p) = jget(&d, "prior") {
                lib.prior = Prior {
                    starter_mass: jget(p, "starter_mass").and_then(|v| v.as_f64()).unwrap_or(lib.prior.starter_mass),
                    w0: jget(p, "w0").and_then(|v| v.as_f64()).unwrap_or(1.0),
                    beta: jget(p, "beta").and_then(|v| v.as_f64()).unwrap_or(1.0),
                };
            }
            for le in jget(&d, "learned").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
                lib.entries.push(learned_entry(&le)?);
            }
        }
        lib.finish();
        Ok(lib)
    }

    /// Token map, install order, compiled flags, then the bodies compiled against the tokens.
    pub fn finish(&mut self) {
        self.by_token = self.entries.iter().enumerate().map(|(i, e)| (e.token.clone(), i as u32)).collect();
        // ordered_func_entries: DFS in entries order, dependencies first
        let funcs: HashMap<&str, usize> = self.entries.iter().enumerate().filter(|(_, e)| e.kind == Kind::Func).map(|(i, e)| (e.token.as_str(), i)).collect();
        let mut done = HashSet::new();
        let mut order = Vec::new();
        fn visit(i: usize, ents: &[Entry], funcs: &HashMap<&str, usize>, done: &mut HashSet<usize>, order: &mut Vec<u32>, depth: usize) {
            if done.contains(&i) || depth > 64 { return; }
            for t in tokens_in(&ents[i].body_lit) {
                if let Some(&j) = funcs.get(t.as_str()) { visit(j, ents, funcs, done, order, depth + 1); }
            }
            done.insert(i);
            order.push(i as u32);
        }
        for i in 0..self.entries.len() {
            if self.entries[i].kind == Kind::Func { visit(i, &self.entries, &funcs, &mut done, &mut order, 0); }
        }
        self.install_order = order.clone();
        let mut installed: HashSet<String> = HashSet::new();
        for &i in &order {
            let e = &self.entries[i as usize];
            let rep = e.body_lit.py_repr();
            let comp = e.seq_hole.is_none() && !rep.contains("('var', 'c')") && py_compilable(&e.body_lit, &|h| installed.contains(h));
            installed.insert(e.token.clone());
            self.entries[i as usize].compiled = comp;
        }
        let bodies: Vec<Node> = self.entries.iter().map(|e| Node::compile(&e.body_lit, self)).collect();
        for (e, b) in self.entries.iter_mut().zip(bodies) { e.body = b; }
        self.heavy = heavy_entries(self);
    }

    /// `Library.weights()` (spec §5), for function entries.
    pub fn weights(&self) -> Vec<(String, f64)> {
        let nb = self.entries[..self.n_base].iter().filter(|e| e.kind == Kind::Func).count().max(1);
        let mut out = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            if e.kind != Kind::Func { continue; }
            let w = if i < self.n_base {
                self.prior.starter_mass / nb as f64
            } else {
                let mut w = e.weight_override.unwrap_or(self.prior.w0 + self.prior.beta * e.uses as f64);
                if e.status.as_deref() == Some("provisional") { w *= 0.0625; }
                w
            };
            out.push((e.token.clone(), w));
        }
        out
    }

    pub fn compile(&self, l: &Lit) -> Node { Node::compile(l, self) }

    /// Acquired entries from their saved JSON (`to_json`), appended after the base, then installed.
    pub fn add_learned(&mut self, learned: &[J]) -> Result<(), String> {
        for le in learned {
            self.entries.push(learned_entry(le)?);
        }
        self.finish();
        Ok(())
    }
}

/// The tokens a tree calls (`m2_lang.tokens_in`, first-occurrence order).
pub fn tokens_in(e: &Lit) -> Vec<String> {
    let mut out = Vec::new();
    fn go(e: &Lit, out: &mut Vec<String>) {
        match e {
            Lit::Tuple(v) => {
                if let Some(h) = v.first().and_then(|h| h.as_str()) {
                    if h.starts_with("t_") && !out.iter().any(|x| x == h) { out.push(h.to_string()); }
                }
                for x in v { go(x, out); }
            }
            Lit::Dict(d) => for (_, x) in d { go(x, out); },
            Lit::List(v) => for x in v { go(x, out); },
            _ => {}
        }
    }
    go(e, &mut out);
    out
}

fn ty_list(v: Option<&J>) -> Result<Vec<Ty>, String> {
    v.and_then(|x| x.as_array()).map(|a| a.iter().map(|t| t.as_str().and_then(Ty::parse).ok_or("bad param type".to_string())).collect())
        .unwrap_or(Ok(vec![]))
}

pub fn learned_entry(le: &J) -> Result<Entry, String> {
    let body = Lit::parse(jstr(le, "body").ok_or("learned entry without body")?)?;
    let kind = if jstr(le, "kind").unwrap_or("func") == "func" { Kind::Func } else { Kind::Machine };
    let ret_name = jstr(le, "ret").unwrap_or("").to_string();
    Ok(Entry {
        token: jstr(le, "token").ok_or("learned entry without token")?.to_string(),
        name: jstr(le, "name").unwrap_or("").to_string(),
        provenance: jstr(le, "provenance").unwrap_or("acquired").to_string(),
        kind,
        params: ty_list(jget(le, "params"))?,
        ret: Ty::parse(&ret_name),
        ret_name,
        body_lit: body,
        body: Node::Fail(0),
        seq_hole: jget(le, "seq_hole").and_then(|v| v.as_u64()).map(|v| v as usize),
        compiled: false,
        param_defaults: jget(le, "param_defaults").and_then(|v| v.as_object()).map(|o| o.iter().filter_map(|(k, v)| Some((k.strip_prefix('h')?.parse().ok()?, from_json(v)))).collect()).unwrap_or_default(),
        natural: jget(le, "role").and_then(|r| jget(r, "natural")).and_then(|v| v.as_object())
            .map(|o| o.iter().filter_map(|(k, v)| Some((k.parse().ok()?, v.as_array()?.iter().map(from_json).collect()))).collect()).unwrap_or_default(),
        machine: jget(le, "machine").filter(|m| m.is_object()).map(|m| MachineMeta {
            actions: jget(m, "actions").map(from_json).unwrap_or(Lit::List(vec![])),
            shape: jstr(m, "shape").unwrap_or("").to_string(),
            numeric: jtruthy(jget(m, "numeric")),
        }),
        uses: jget(le, "uses").and_then(|v| v.as_i64()).unwrap_or(0),
        status: jstr(le, "status").map(str::to_string),
        weight_override: jget(le, "weight_override").and_then(|v| v.as_f64()),
    })
}

/// `m2_starter_adapter.convert(rec, idx)`; Err carries the skip reason.
pub fn convert(rec: &J, idx: usize) -> Result<Entry, String> {
    let prog_text = jstr(rec, "program").ok_or("no program")?;
    let prog = Lit::parse(prog_text)?;
    let empty = vec![];
    let scope = jget(rec, "scope");
    let inputs: &Vec<J> = scope.and_then(|s| jget(s, "inputs")).and_then(|v| v.as_array()).unwrap_or(&empty);
    let params: &Vec<J> = jget(rec, "params").and_then(|v| v.as_array()).unwrap_or(&empty);
    let out_t = scope.and_then(|s| jget(s, "output")).and_then(|o| jstr(o, "type")).unwrap_or("").to_string();
    let defaults: Vec<(String, Lit)> = params.iter().map(|p| (jstr(p, "name").unwrap_or("").to_string(), jget(p, "default").map(from_json).unwrap_or(Lit::None))).collect();
    let name = jstr(rec, "name").unwrap_or("").to_string();
    let token = format!("t_s{idx:04}");
    let mut e = Entry {
        token, name, provenance: "base:starter".into(), kind: Kind::Func, params: vec![], ret: Ty::parse(&out_t), ret_name: out_t.clone(),
        body_lit: Lit::None, body: Node::Fail(0), seq_hole: None, compiled: false, param_defaults: vec![], natural: vec![],
        machine: None, uses: 0, status: None, weight_override: None,
    };
    let is_machine = matches!(prog.head(), Some("scan_vis") | Some("scan_hid"));
    if is_machine {
        let pc: Vec<(String, Lit)> = defaults.iter().map(|(n, v)| (n.clone(), tup(vec![s("const"), v.clone()]))).collect();
        let body = subst(&prog, &Subst { param: &pc, raw: &defaults, var: &[] })?;
        let vis = body.head() == Some("scan_vis");
        let acts = if vis {
            match &body { Lit::Tuple(v) => match v.get(2) { Some(Lit::Dict(d)) => Lit::List(d.iter().map(|(k, _)| k.clone()).collect()), _ => return Err("scan_vis without a dict".into()) }, _ => unreachable!() }
        } else {
            let mut a = Lit::None;
            'o: for i in inputs {
                for k in ["choices", "alphabet", "elems", "actions", "values"] {
                    if jtruthy(jget(i, k)) {
                        a = match from_json(jget(i, k).unwrap()) { Lit::List(v) => Lit::List(v), Lit::Str(st) => Lit::List(st.chars().map(|c| Lit::Str(c.to_string())).collect()), o => o };
                        break 'o;
                    }
                }
            }
            a
        };
        let seq_t = inputs.iter().find(|i| jstr(i, "name") == Some("seq")).and_then(|i| jstr(i, "type"));
        e.kind = Kind::Machine;
        e.body_lit = body;
        e.machine = Some(MachineMeta { actions: acts, shape: if vis { "vis" } else { "hid" }.into(), numeric: seq_t == Some("lint") });
        return Ok(e);
    }
    if inputs.iter().any(|i| !jstr(i, "type").is_some_and(|t| VALUE_TYPES.contains(&t))) {
        return Err("input type outside the POC value types".into());
    }
    if !VALUE_TYPES.contains(&out_t.as_str()) {
        return Err("output type outside the POC value types".into());
    }
    if inputs.len() > 3 {
        return Err("more than 3 inputs".into());
    }
    let mut holes = Vec::new();
    let mut types: Vec<Ty> = Vec::new();
    for (i, inp) in inputs.iter().enumerate() {
        holes.push((jstr(inp, "name").unwrap_or("").to_string(), tup(vec![s("var"), s(HOLES[i])])));
        types.push(Ty::parse(jstr(inp, "type").unwrap()).unwrap());
    }
    let mut pmap = Vec::new();
    let mut natural: Vec<(usize, Vec<Lit>)> = Vec::new();
    for p in params {
        let mut nat: Vec<Lit> = vec![jget(p, "default").map(from_json).unwrap_or(Lit::None)];
        for k in ["range", "choices"] {
            if let Some(J::Array(a)) = jget(p, k) { nat.extend(a.iter().map(from_json)); }
        }
        let nat: Vec<Lit> = nat.iter().enumerate().filter(|(j, v)| **v != Lit::None && !nat[..*j].iter().any(|u| lit_eq(u, v))).map(|(_, v)| v.clone()).collect();
        let pname = jstr(p, "name").unwrap_or("").to_string();
        let pty = jstr(p, "type").and_then(Ty::parse);
        match pty {
            Some(t) if types.len() < 3 => {
                pmap.push((pname, tup(vec![s("var"), s(HOLES[types.len()])])));
                natural.push((types.len(), nat));
                types.push(t);
            }
            _ => {
                let d = jget(p, "default").map(from_json).unwrap_or(Lit::None);
                pmap.push((pname, tup(vec![s("const"), d])));
            }
        }
    }
    let body = subst(&prog, &Subst { param: &pmap, raw: &defaults, var: &holes })?;
    let fv = free_vars(&body);
    if fv.iter().any(|v| !HOLES[..types.len()].contains(&v.as_str())) {
        return Err("free variables outside the declared inputs".into());
    }
    let mut pd = Vec::new();
    for (i, nat) in &natural {
        pd.push((*i, nat.first().cloned().ok_or("IndexError: natural")?));
    }
    let names: Vec<&str> = inputs.iter().map(|i| jstr(i, "name").unwrap_or("")).collect();
    if names.contains(&"seq") && (prog_text.contains("scan_hid") || prog_text.contains("scan_vis")) {
        e.seq_hole = names.iter().position(|n| *n == "seq");
    }
    e.params = types;
    e.body_lit = body;
    e.param_defaults = pd;
    e.natural = natural;
    Ok(e)
}

/// `self_test_ok`: every self-test through the entry (parameters at their defaults, or rebuilt with
/// the test's values). Returns the number of cases run, or None on a failure.
fn self_test_ok(scratch: &mut Library, e: &Entry, rec: &J) -> Option<usize> {
    if e.kind != Kind::Func {
        return Some(0);
    }
    let names: Vec<String> = jget(rec, "scope").and_then(|s| jget(s, "inputs")).and_then(|v| v.as_array())
        .map(|a| a.iter().map(|i| jstr(i, "name").unwrap_or("").to_string()).collect()).unwrap_or_default();
    let tests = jget(rec, "self_test").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut n = 0;
    for t in &tests {
        let e2 = if jtruthy(jget(t, "params")) {
            let mut r2 = rec.clone();
            let tp = jget(t, "params").unwrap().as_object().unwrap().clone();
            if let Some(J::Array(ps)) = r2.get_mut("params") {
                for p in ps.iter_mut() {
                    let pn = p.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    if let Some(v) = tp.get(&pn) { p["default"] = v.clone(); }
                }
            }
            convert(&r2, 0).ok()?
        } else {
            e.clone()
        };
        let mut env: Vec<Option<Value>> = vec![None; e2.params.len().max(names.len())];
        for (i, nm) in names.iter().enumerate() {
            if i < env.len() {
                env[i] = jget(t, "inputs").and_then(|x| jget(x, nm)).map(from_json).and_then(|l| Value::from_lit(&l));
            }
        }
        for (h, v) in &e2.param_defaults { env[*h] = Value::from_lit(v); }
        // a one-entry library holding e2 (the starter has no token calls)
        scratch.entries = vec![e2.clone()];
        scratch.n_base = 1;
        scratch.finish();
        let got = call_entry(scratch, 0, &env[..e2.params.len()]);
        let want = jget(t, "output").map(from_json).unwrap_or(Lit::None);
        let ok = match (&got, Value::from_lit(&want)) {
            (None, None) => want == Lit::None,
            (Some(g), Some(w)) => py_eq(g, &w) && std::mem::discriminant(g) == std::mem::discriminant(&w),
            _ => false,
        };
        if !ok {
            return None;
        }
        n += 1;
    }
    Some(n)
}
