//! Executions with step-level values: the value of every sub-tree during evaluation, addressed by its
//! path in the tree. A walker beside `interp::eval`, not a hook in it, so the engine is untouched: it
//! follows `eval`'s order for applications of primitives and tokens (arguments left to right, the
//! first failure stops, `ite` evaluates only the branch taken, lambdas bind as `apply_ho` calls them,
//! the compiled `fc` mode, the MAXLIST cap), and hands every other node (tables, thresholds,
//! machines) to `eval` whole, recording its value only. Its root value is checked against `eval`'s
//! (`tests::walker_root_equals_eval`, and every build counts mismatches).
//!
//! A path is the list of tuple indices from the root of the tree literal: argument k of an
//! application is index k (1-based, after the head), a lambda's body is index 1 of `('lam', body)`.
//! `prefix::parse` of the program text gives the same literal. A node outside every lambda has one
//! value (`Some(None)` when it failed); a node inside a lambda has one value per call, in call order.
//! Nodes that evaluation never reached (the branch not taken, arguments after a failure) are absent.

use std::collections::BTreeMap;

use crate::disc::interp::{apply_ho, apply_prim, call_entry, eval, Env, Mode};
use crate::disc::lang::{Arg, Head, LamKind, Node, Prim, SYM_H, SYM_SEQ};
use crate::disc::library::Library;
use crate::disc::value::{Value, MAXLIST};

/// The values one evaluation gave each sub-tree.
#[derive(Debug, Default, Clone)]
pub struct Steps {
    /// Path -> values (one, or one per lambda call).
    pub vals: BTreeMap<Vec<u8>, Vec<Option<Value>>>,
    /// Paths inside a lambda.
    pub in_lam: std::collections::BTreeSet<Vec<u8>>,
}

struct Walker<'a> {
    lib: &'a Library,
    path: Vec<u8>,
    lam: usize,
    out: Steps,
}

#[inline]
fn cap(r: Value, mode: Mode) -> Option<Value> {
    match &r { Value::List(l) if mode == Mode::Interp && l.len() > MAXLIST => None, _ => Some(r) }
}

impl<'a> Walker<'a> {
    fn child(&mut self, i: usize, n: &Node, env: &mut Env, mode: Mode) -> Option<Value> {
        self.path.push(i as u8);
        let r = self.ev(n, env, mode);
        self.path.pop();
        r
    }

    fn ev(&mut self, n: &Node, env: &mut Env, mode: Mode) -> Option<Value> {
        let r = match n {
            Node::App(Head::Prim(p), args) => self.prim(*p, args, env, mode),
            Node::App(Head::Tok(t), args) => {
                let k = self.lib.entries[*t as usize].params.len();
                if mode == Mode::CompiledFc || args.len() < k { None } else {
                    let mut vals: Vec<Option<Value>> = Vec::with_capacity(k);
                    let mut ok = true;
                    for (i, a) in args[..k].iter().enumerate() {
                        match self.child(i + 1, a, env, mode) { Some(v) => vals.push(Some(v)), None => { ok = false; break; } }
                    }
                    if ok { call_entry(self.lib, *t, &vals).and_then(|r| cap(r, mode)) } else { None }
                }
            }
            _ => eval(self.lib, n, env, mode),
        };
        let path = self.path.clone();
        if self.lam > 0 { self.out.in_lam.insert(path.clone()); }
        self.out.vals.entry(path).or_default().push(r.clone());
        r
    }

    fn prim(&mut self, p: Prim, args: &[Node], env: &mut Env, mode: Mode) -> Option<Value> {
        let kinds = p.args();
        if args.len() < kinds.len() { return None; }
        if mode == Mode::CompiledFc && !matches!(p, Prim::IteI | Prim::IteS) { return None; }
        if matches!(p, Prim::IteI | Prim::IteS) {
            let c = self.child(1, &args[0], env, mode)?;
            let b = if c.truthy() { 2 } else { 3 };
            return self.child(b, &args[b - 1], env, mode);
        }
        if p.is_ho() {
            let mut vals: [Option<Value>; 3] = [None, None, None];
            for (i, k) in kinds.iter().enumerate() {
                if let Arg::V(_) = k { vals[i] = Some(self.child(i + 1, &args[i], env, mode)?); }
            }
            let mut lam = |i: usize, xs: &[Value]| -> Option<Value> {
                let (Node::Lam(body), Arg::L(kind)) = (&args[i], kinds[i]) else { return None };
                let base = env.vars.len();
                for (s, x) in kind.vars().iter().zip(xs) { env.vars.push((*s, Some(x.clone()))); }
                let m = if kind == LamKind::Fc && mode != Mode::Interp { Mode::CompiledFc } else { mode };
                self.path.push(i as u8 + 1);
                self.path.push(1);
                self.lam += 1;
                let r = self.ev(body, env, m);
                self.lam -= 1;
                self.path.truncate(self.path.len() - 2);
                env.vars.truncate(base);
                r
            };
            return apply_ho(p, &vals[..kinds.len()], &mut lam).and_then(|r| cap(r, mode));
        }
        let mut xs: Vec<Value> = Vec::with_capacity(kinds.len());
        for i in 0..kinds.len() { xs.push(self.child(i + 1, &args[i], env, mode)?); }
        apply_prim(p, &xs).and_then(|r| cap(r, mode))
    }
}

/// Evaluate `n` in `env` and `mode`, recording every sub-tree's values.
pub fn eval_steps(lib: &Library, n: &Node, env: &mut Env, mode: Mode) -> (Option<Value>, Steps) {
    let mut w = Walker { lib, path: Vec::new(), lam: 0, out: Steps::default() };
    let r = w.ev(n, env, mode);
    (r, w.out)
}

/// The environment of a call with `args` bound to the holes h0..h2 (and `seq` to the hole `seq_hole`).
pub fn hole_env(args: &[Value], seq_hole: Option<usize>) -> Env {
    let mut env = Env::new();
    for (i, a) in args.iter().enumerate() { env.vars.push((SYM_H[i], Some(a.clone()))); }
    if let Some(si) = seq_hole { env.vars.push((SYM_SEQ, args.get(si).cloned())); }
    env
}

/// One execution: the output, the step values, and whether the walker's root agreed with `eval`.
pub struct Exec {
    pub output: Option<Value>,
    pub steps: Steps,
    pub agrees: bool,
}

fn same(a: &Option<Value>, b: &Option<Value>) -> bool {
    match (a, b) { (None, None) => true, (Some(x), Some(y)) => x.same(y), _ => false }
}

/// Run a program over the holes. For a library entry (`entry` Some), the body is evaluated in the
/// entry's own mode and the output is `call_entry`'s (its result checks included); otherwise the tree
/// is evaluated in interpreter mode, as the search evaluates a hypothesis.
pub fn run(lib: &Library, node: &Node, entry: Option<u32>, args: &[Value]) -> Exec {
    let (mode, seq_hole) = match entry {
        Some(t) => { let e = &lib.entries[t as usize]; (if e.compiled { Mode::Compiled } else { Mode::Interp }, e.seq_hole) }
        None => (Mode::Interp, None),
    };
    let (root, steps) = eval_steps(lib, node, &mut hole_env(args, seq_hole), mode);
    let plain = eval(lib, node, &mut hole_env(args, seq_hole), mode);
    let agrees = same(&root, &plain);
    let output = match entry {
        Some(t) => { let a: Vec<Option<Value>> = args.iter().cloned().map(Some).collect(); call_entry(lib, t, &a) }
        None => root,
    };
    Exec { output, steps, agrees }
}

/// A path as text: indices joined by dots, the root as "".
pub fn path_text(p: &[u8]) -> String { p.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(".") }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::lit::Lit;
    use crate::disc::prefix;

    fn node(lib: &Library, src: &str) -> Node { lib.compile(&prefix::parse(src).unwrap()) }

    #[test]
    fn step_values_by_path() {
        let lib = Library::empty();
        let n = node(&lib, "(add (mul h0 3) (sum_l (map_l (lam (add v 1)) h1)))");
        let x = run(&lib, &n, None, &[Value::Int(2), Value::list(vec![Value::Int(1), Value::Int(5)])]);
        assert!(x.agrees);
        assert_eq!(x.output.as_ref().and_then(Value::as_int), Some(6 + 8));
        let v = |p: &[u8]| x.steps.vals[p].iter().map(|v| v.as_ref().and_then(Value::as_int)).collect::<Vec<_>>();
        assert_eq!(v(&[1]), [Some(6)]);
        assert_eq!(v(&[1, 1]), [Some(2)]);
        assert_eq!(v(&[2]), [Some(8)]);
        // the lambda body, once per element
        assert_eq!(v(&[2, 1, 1, 1]), [Some(2), Some(6)]);
        assert!(x.steps.in_lam.contains(&vec![2, 1, 1, 1]) && !x.steps.in_lam.contains(&vec![2, 1]));
        assert_eq!(path_text(&[2, 1, 1, 1]), "2.1.1.1");
    }

    #[test]
    fn untaken_branch_and_failure() {
        let lib = Library::empty();
        let n = node(&lib, "(ite_i (lt h0 0) (neg h0) (div h0 0))");
        let x = run(&lib, &n, None, &[Value::Int(5)]);
        assert!(x.agrees && x.output.is_none());
        assert!(!x.steps.vals.contains_key(&vec![2]), "the branch not taken is absent");
        assert!(x.steps.vals[&vec![3]][0].is_none());
        assert_eq!(x.steps.vals[&vec![3, 1]][0].as_ref().and_then(Value::as_int), Some(5));
        // a failed first argument stops the second
        let n = node(&lib, "(add (div h0 0) (mul h0 2))");
        let x = run(&lib, &n, None, &[Value::Int(5)]);
        assert!(x.agrees && !x.steps.vals.contains_key(&vec![2]));
    }

    #[test]
    fn walker_root_equals_eval() {
        // every starter function entry on its probe inputs, in the entry's own mode
        let r = super::super::read::read_library(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), None).unwrap();
        let mut n = 0;
        for e in r.entries.iter().filter(|e| !e.machine) {
            let t = super::super::gen::template(&e.params);
            for x in crate::disc::trace2::gen_inputs(&t) {
                let args = super::super::gen::unpack(&x, e.params.len()).unwrap();
                let ex = run(&r.lib, &r.lib.entries[e.ix as usize].body, Some(e.ix), &args);
                assert!(ex.agrees, "{}: walker differs from eval on {}", e.token, x.py_repr());
                n += 1;
            }
        }
        assert!(n > 5000, "{n}");
        let _ = Lit::None;
    }

    /// The walker's executions (root value, every step value, agreement with eval) are the same
    /// with the entry-call memo on and off, over every starter function entry on its probe inputs.
    #[test]
    fn walker_steps_equal_with_the_memo_on_and_off() {
        use crate::disc::interp::with_memo_off;
        let r = super::super::read::read_library(&format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR")), None).unwrap();
        let all = || {
            let mut out = String::new();
            for e in r.entries.iter().filter(|e| !e.machine) {
                let t = super::super::gen::template(&e.params);
                for x in crate::disc::trace2::gen_inputs(&t) {
                    let args = super::super::gen::unpack(&x, e.params.len()).unwrap();
                    let ex = run(&r.lib, &r.lib.entries[e.ix as usize].body, Some(e.ix), &args);
                    out.push_str(&format!("{} {:?} {} {:?}\n", e.token, ex.output.as_ref().map(|v| v.to_lit().py_repr()), ex.agrees,
                        ex.steps.vals.iter().map(|(p, vs)| (path_text(p), vs.iter().map(|v| v.as_ref().map(|v| v.to_lit().py_repr())).collect::<Vec<_>>())).collect::<Vec<_>>()));
                }
            }
            out
        };
        let on = all();
        assert!(on.len() > 100_000, "{}", on.len());
        assert_eq!(on, with_memo_off(all));
    }
}
