//! Unit tests of the discovery interpreter against values computed by the Python reference
//! (`poc_dm_lang.evaluate`). The full differential gate is `src/bin/disc_diff.rs`; the library and
//! fixture tests read the reference files vendored in tests/fixtures/disc/ and always run.

use super::interp::{eval, Env, Mode};
use super::lang::sym;
use super::library::Library;
use super::lit::Lit;
use super::value::Value;

fn run(lib: &Library, prog: &str, env: &str) -> String {
    let n = lib.compile(&Lit::parse(prog).unwrap());
    let Lit::Dict(ev) = Lit::parse(env).unwrap() else { panic!() };
    let mut env = Env::from(ev.iter().map(|(k, v)| (sym(k.as_str().unwrap()), Value::from_lit(v))).collect());
    eval(lib, &n, &mut env, Mode::Interp).map_or("None".into(), |v| v.to_lit().py_repr())
}

#[test]
fn reference_values() {
    let lib = Library::empty();
    // (program, env, Python's output)
    let cases = [
        ("('sub', ('mul', ('const', 3), ('var', 'x')), ('const', 2))", "{'x': 7}", "19"),
        ("('div', ('const', -7), ('const', 2))", "{}", "-4"),
        ("('mod', ('const', -7), ('const', 3))", "{}", "2"),
        ("('mod', ('const', 7), ('const', -3))", "{}", "-2"),
        ("('div', ('var', 'x'), ('const', 0))", "{'x': 1}", "None"),
        ("('mul', ('var', 'x'), ('var', 'x'))", "{'x': 31623}", "None"),
        ("('revd', ('const', -120))", "{}", "-21"),
        ("('neg', ('const', 2000000000))", "{}", "-2000000000"),
        ("('iter_count', ('lam', ('ite_i', ('even', ('var', 'v')), ('div', ('var', 'v'), ('const', 2)), ('add', ('var', 'v'), ('const', 3)))), ('lam', ('lt', ('var', 'v'), ('const', 5))), ('var', 'x'))", "{'x': 6}", "1"),
        ("('ite_s', ('vowel', ('var', 'x')), ('cat', ('var', 'x'), ('const', 'way')), ('cat', ('cat', ('tailc', ('var', 'x')), ('headc', ('var', 'x'))), ('const', 'ay')))", "{'x': 'table'}", "'abletay'"),
        ("('fold_l', ('lam', ('add', ('var', 's'), ('var', 'a'))), ('const', 0), ('var', 'xs'))", "{'xs': [1, 2, 5]}", "8"),
        ("('scan_l', ('lam', ('add', ('var', 's'), ('var', 'a'))), ('const', 0), ('var', 'xs'))", "{'xs': [1, 2, 5]}", "[1, 3, 8]"),
        ("('thresh', ('var', 'x'), 37, 38, ('mul', ('const', 2), ('var', 'x')), ('add', ('var', 'x'), ('const', 37)))", "{'x': 38}", "75"),
        ("('thresh', ('var', 'x'), 30, 40, ('const', 1), ('const', 2))", "{'x': 35}", "None"),
        ("('scan_vis', (False, False, False), {'A': (('not', ('var', 's0')), ('var', 's1'), ('var', 's2')), 'B': (('var', 's0'), ('not', ('var', 's1')), ('xor', ('var', 's2'), ('var', 's0'))), 'C': (('var', 's2'), ('var', 's1'), ('var', 's0'))})", "{'seq': ['A', 'B', 'C', 'B']}",
         "[(True, False, False), (True, True, True), (True, True, True), (True, False, False)]"),
        ("('scan_hid', 0, ('mod', ('add', ('var', 's'), ('var', 'a')), ('const', 7)), ('le', ('const', 7), ('add', ('var', 's'), ('var', 'a'))), ((True, 'candy'), (False, 'wait')), 'steps')", "{'seq': [2, 5, 1, 5]}", "['wait', 'candy', 'wait', 'wait']"),
        ("('scan_vis', (1,), {'D': (('mul', ('const', 2), ('var', 's0')),), 'S': (('sub', ('var', 's0'), ('const', 3)),), 'R': (('revd', ('var', 's0')),)})", "{'seq': ['D', 'D', 'D', 'D', 'R']}", "[(2,), (4,), (8,), (16,), (61,)]"),
        ("('cat', ('var', 'x'), ('var', 'x'))", "{'x': 'abcdefghijklmnopqrstuvwxyzabcdef'}", "'abcdefghijklmnopqrstuvwxyzabcdefabcdefghijklmnopqrstuvwxyzabcdef'"),
        ("('cat', ('var', 'x'), ('const', '!'))", "{'x': 'abcdefghijklmnopqrstuvwxyzabcdefabcdefghijklmnopqrstuvwxyzabcdef'}", "None"),
        ("('rev_l', ('var', 'xs'))", "{'xs': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}", "None"),
        ("('len_l', ('var', 'xs'))", "{'xs': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}", "41"),
        ("('shift', ('const', 'Az-y'), ('const', -27))", "{}", "'Zy-x'"),
        ("('count_s', ('const', 'aaaa'), ('const', 'aa'))", "{}", "2"),
        ("('table', ('var', 'x'), ((1, 'a'), (2, 'b'), (1, 'c')))", "{'x': 1}", "'a'"),
        ("('ite_i', ('var', 'b'), ('const', 1), ('div', ('const', 1), ('const', 0)))", "{'b': True}", "1"),
        ("('and', ('const', False), ('var', 'missing'))", "{}", "None"),
        ("('vowel', ('const', ''))", "{}", "False"),
        ("('add', ('const', 1))", "{}", "None"),
        ("('add', ('const', 1), ('const', 2), ('var', 'nope'))", "{}", "3"),
        ("('map_c', ('lam', ('cat', ('var', 'c'), ('var', 'c'))), ('var', 'x'))", "{'x': 'ab'}", "'aabb'"),
    ];
    for (p, e, want) in cases {
        assert_eq!(run(&lib, p, e), want, "{p} on {e}");
    }
}

/// The reference files the fixture tests need, vendored in tests/fixtures/disc/ (copied from the
/// frozen tree 8d905d46: `m2_starter/starter.jsonl` and `m2_library_FROZEN.json`, checked by sha256
/// below) so the tests always run; a missing or altered file fails loudly.
fn fixture(name: &str) -> String {
    let p = format!("{}/tests/fixtures/disc/{name}", env!("CARGO_MANIFEST_DIR"));
    assert!(std::path::Path::new(&p).exists(), "vendored fixture {p} is missing");
    p
}

fn sha256_hex(path: &str) -> String {
    use sha2::{Digest, Sha256};
    let b = std::fs::read(path).unwrap();
    Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect()
}

fn reference_lib() -> Library {
    let (st, fr) = (fixture("starter.jsonl"), fixture("m2_library_FROZEN.json"));
    assert_eq!(sha256_hex(&st), "ac036f3e375cba9f3b4f230ade6d102b5d44b94f5fddc8b94945c5f8886732c2", "vendored starter.jsonl differs from the frozen one");
    assert_eq!(sha256_hex(&fr), "a4258e2cea776c927a37e8e5461f011c4b2aa36b7ed8178a5ef5af69f6886921", "vendored m2_library_FROZEN.json differs from the frozen one");
    Library::load(&st, Some(&fr)).unwrap()
}

#[test]
fn starter_library_loads_like_python() {
    let lib = reference_lib();
    assert_eq!(lib.report.records, 633);
    assert_eq!(lib.n_base, 604);
    assert_eq!(lib.entries.len(), 610);
    assert_eq!(lib.report.skipped.len(), 29);
    assert!(lib.report.self_test_failed.is_empty());
    let func = lib.entries[..604].iter().filter(|e| e.kind == super::library::Kind::Func).count();
    assert_eq!(func, 556);
    // a learned entry calling starter tokens, through its token
    let out = run(&lib, "('t_a0001', ('var', 'x'))", "{'x': 9}");
    assert_eq!(out, "3");
}

/// Stored phase 2 triples (300, from the starter-body, machine, results and fuzz sets), evaluated in
/// interpreter mode against Python's outputs.
#[test]
fn stored_triples_fixture() {
    let lib = reference_lib();
    let text = include_str!("fixtures/triples.tsv");
    let mut n = 0;
    for line in text.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(run(&lib, c[0], c[1]), c[2], "{line}");
        assert_eq!(lib.compile(&Lit::parse(c[0]).unwrap()).size().to_string(), c[3], "size {line}");
        n += 1;
    }
    assert_eq!(n, 300);
}

/// Stored POC search rounds (7 worlds, replay final searches recorded from Python): every
/// hypothesis (expression, bits, weight, values, node, shape), the outside share and the nodes.
#[test]
fn stored_search_rounds_fixture() {
    use super::bank::{Bud, Lang};
    use super::pyrt::float_repr;
    use super::search::{search_all, Round, World};
    let lib = Library::empty();
    let lang = Lang::poc(&lib);
    let lit = |s: &serde_json::Value| Lit::parse(s.as_str().unwrap()).unwrap();
    let mut n = 0;
    for line in include_str!("fixtures/search_rounds.jsonl").lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let (inp, out) = (&r["in"], &r["out"]);
        let w = World {
            obs: lit(&inp["obs"]).items().unwrap().iter().map(|p| { let t = p.items().unwrap(); (t[0].clone(), t[1].clone()) }).collect(),
            pool: lit(&inp["pool"]).items().unwrap().to_vec(), brief: inp["brief"].as_str().unwrap().into(),
            noise_cue: inp["noise_cue"].as_bool().unwrap(), brief_nums: inp["brief_nums"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
            str_multi_vocab: inp["smv"].as_bool().unwrap(), schema_acts: lit(&inp["acts"]).items().unwrap().to_vec(),
            schema_is_list: inp["is_list"].as_bool().unwrap(), schema_is_seq: inp["is_seq"].as_bool().unwrap(), m2: false,
        };
        let extra = lit(&inp["extra"]).items().unwrap().to_vec();
        let mut bud = Bud::new(inp["limit"].as_i64());
        let mut rd = Round { lang: &lang, log: vec![], ill_typed: 0, levels: vec![] };
        let res = search_all(&mut rd, &w, &mut bud, &extra, false, None, None);
        let ph = out["hyps"].as_array().unwrap();
        assert_eq!(ph.len(), res.hyps.len(), "{}", r["world"]);
        for (p, h) in ph.iter().zip(&res.hyps) {
            assert_eq!(p[0].as_str().unwrap(), h.expr.to_lit(&lib).py_repr());
            assert_eq!(p[1].as_str().unwrap(), float_repr(h.bits));
            assert_eq!(p[2].as_str().unwrap(), float_repr(h.w));
            assert_eq!(p[5].as_i64().unwrap(), h.node);
            assert_eq!(p[6].as_str().unwrap(), h.shape);
        }
        assert_eq!(out["p_out"].as_str().unwrap(), float_repr(res.p_out));
        assert_eq!(out["nodes"].as_i64().unwrap(), bud.nodes);
        n += 1;
    }
    assert_eq!(n, 7);
}

/// Stored library rounds (role and machine stages) from `tests/fixtures/disc/v1_rounds.jsonl`,
/// each with the library state it saw (learned entries, install order, weights, roles, corpus,
/// machine entries). Checked like the base rounds: install order and weights, every hypothesis,
/// the outside share, the nodes and the log.
#[test]
fn stored_v1_library_rounds_fixture() {
    use super::bank::{Bud, Lang};
    use super::lit::from_json;
    use super::pyrt::float_repr;
    use super::role::{machine_hyps, role_hyps, LibState, Role};
    use super::search::{search_all, Round, Stage, World};
    use serde_json::Value as J;
    use std::collections::HashMap;
    let starter = fixture("starter.jsonl");
    let lit = |s: &J| Lit::parse(s.as_str().unwrap()).unwrap();
    let mut libs: HashMap<u64, (Library, LibState)> = HashMap::new();
    let (mut n, mut role_hits, mut mach_hits) = (0, 0, 0);
    for line in std::fs::read_to_string(fixture("v1_rounds.jsonl")).unwrap().lines() {
        let r: J = serde_json::from_str(line).unwrap();
        if let Some(d) = r.get("lib") {
            let mut l = Library::load(&starter, None).unwrap();
            l.add_learned(d["learned"].as_array().unwrap()).unwrap();
            assert!(!d["learned"].as_array().unwrap().is_empty());
            let tok = |s: &J| l.by_token[s.as_str().unwrap()];
            let tokens: Vec<u32> = d["tokens"].as_array().unwrap().iter().map(tok).collect();
            assert_eq!(l.install_order, tokens, "install order");
            let weights: HashMap<u32, f64> = d["weights"].as_object().unwrap().iter().map(|(k, v)| (l.by_token[k], v.as_str().unwrap().parse::<f64>().unwrap())).collect();
            let rw: HashMap<String, f64> = l.weights().into_iter().collect();
            for t in &tokens { assert_eq!(rw.get(&l.entries[*t as usize].token), weights.get(t), "weight of {}", l.entries[*t as usize].token); }
            let mut roles = HashMap::new();
            for (k, v) in d["roles"].as_object().unwrap() {
                let Some(&t) = l.by_token.get(k) else { continue };
                let natural = v["natural"].as_object().map(|o| o.iter().map(|(i, vs)| (i.parse().unwrap(), vs.as_array().unwrap().iter().map(from_json).collect())).collect()).unwrap_or_default();
                let edges = v["edges"].as_array().map(|a| a.iter().map(|e| (e[0].as_str().unwrap().to_string(), e[1].as_u64().unwrap() as usize, e[2].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                let goal_types = v["goal_types"].as_array().map(|a| a.iter().map(|g| (g[0].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect(), g[1].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                let composes_with = v["composes_with"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                roles.insert(t, Role { name: v["name"].as_str().map(str::to_string), natural, edges, goal_types, composes_with });
            }
            let corpus: Vec<Lit> = d["corpus"].as_array().unwrap().iter().map(lit).collect();
            let machines: Vec<u32> = d["machines"].as_array().unwrap().iter().map(tok).collect();
            libs.insert(d["lib_id"].as_u64().unwrap(), (l, LibState { tokens, weights, roles, corpus, machines, role_tokens: None }));
            continue;
        }
        let (inp, out) = (&r["in"], &r["out"]);
        let (lib, st) = &libs[&inp["lib_id"].as_u64().unwrap()];
        let w = World {
            obs: lit(&inp["obs"]).items().unwrap().iter().map(|p| { let t = p.items().unwrap(); (t[0].clone(), t[1].clone()) }).collect(),
            pool: lit(&inp["pool"]).items().unwrap().to_vec(), brief: inp["brief"].as_str().unwrap().into(),
            noise_cue: inp["noise_cue"].as_bool().unwrap(), brief_nums: inp["brief_nums"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
            str_multi_vocab: inp["smv"].as_bool().unwrap(), schema_acts: lit(&inp["acts"]).items().unwrap().to_vec(),
            schema_is_list: inp["is_list"].as_bool().unwrap(), schema_is_seq: inp["is_seq"].as_bool().unwrap(), m2: true,
        };
        let extra = lit(&inp["extra"]).items().unwrap().to_vec();
        let lang = Lang::new(lib, &st.tokens.iter().map(|t| (*t, st.weights[t])).collect::<Vec<_>>());
        let mut bud = Bud::new(inp["limit"].as_i64());
        bud.nodes = inp["nodes0"].as_i64().unwrap();
        let mut rd = Round { lang: &lang, log: vec![], ill_typed: 0, levels: vec![] };
        let (role_share, role_max) = (inp["role_share"].as_f64().unwrap(), inp["role_max"].as_u64().unwrap() as usize);
        let kind = w.out_kind();
        let mut role_f = |rd: &mut Round, ins: &[Lit], nobs: usize, tg: &[Vec<Lit>], kind: &str, b: &mut Bud| role_hyps(rd, st, &w, ins, nobs, tg, kind, b, role_max);
        let mut dec = None;
        let mut mach_f = |rd: &mut Round, ins: &[Lit], nobs: usize, tg: &[Vec<Lit>], kind: &str, b: &mut Bud| machine_hyps(rd, st, &w, ins, nobs, tg, kind, b, &mut dec);
        let use_role = !st.tokens.is_empty() && matches!(kind, Some("int" | "str" | "bool" | "lint" | "lstr"));
        let use_mach = inp["machine_stage"].as_bool().unwrap() && !st.machines.is_empty() && w.action_alphabet().is_some();
        let role: Option<(&mut Stage, f64)> = if use_role { Some((&mut role_f, role_share)) } else { None };
        let mach: Option<&mut Stage> = if use_mach { Some(&mut mach_f) } else { None };
        let res = search_all(&mut rd, &w, &mut bud, &extra, true, role, mach);
        let src = r["src"].as_str().unwrap();
        let ph = out["hyps"].as_array().unwrap();
        assert_eq!(ph.len(), res.hyps.len(), "{src}");
        for (p, h) in ph.iter().zip(&res.hyps) {
            assert_eq!(p[0].as_str().unwrap(), h.expr.to_lit(lib).py_repr(), "{src}");
            assert_eq!(p[1].as_str().unwrap(), float_repr(h.bits), "{src}");
            assert_eq!(p[2].as_str().unwrap(), float_repr(h.w), "{src}");
            assert_eq!(p[5].as_i64().unwrap(), h.node, "{src}");
            assert_eq!(p[6].as_str().unwrap(), h.shape, "{src}");
        }
        assert_eq!(out["p_out"].as_str().unwrap(), float_repr(res.p_out), "{src}");
        assert_eq!(out["nodes"].as_i64().unwrap(), bud.nodes, "{src}");
        let plog: Vec<&str> = out["log"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
        assert_eq!(plog, rd.log.iter().map(String::as_str).collect::<Vec<_>>(), "{src}");
        role_hits += plog.iter().any(|l| l.contains("role:") && !l.ends_with(" 0 consistent")) as usize;
        mach_hits += plog.iter().any(|l| l.contains("machine stage:") && !l.ends_with(" 0 fitting relabellings")) as usize;
        n += 1;
    }
    assert_eq!(n, 4);
    assert_eq!((role_hits, mach_hits), (2, 2), "the fixture covers role and machine hypotheses");
}

/// The type guard's classification (condition 9) on O2 cases: an AttributeError that `_c` and the
/// bank do not catch is an escape there and caught under `evaluate`; a divergent class tuple, a
/// Python value Rust equals, and a well-typed application. Calls `prim_app` directly (the global
/// mode stays off, so other tests are not affected).
#[test]
fn type_guard_classification() {
    use super::guard::{prim_app, Bnd, Out};
    use super::lang::Prim;
    let (i, s) = (Value::Int(3), Value::str("ab"));
    let l = Value::list(vec![Value::Int(1), Value::Int(2)]);
    assert_eq!(prim_app(Prim::Add, &[Some(&i), Some(&i)], Bnd::BankVec, false), Out::WellTyped);
    assert_eq!(prim_app(Prim::CountS, &[Some(&i), Some(&i)], Bnd::BankVec, true), Out::IllEscape);
    assert_eq!(prim_app(Prim::CountS, &[Some(&i), Some(&i)], Bnd::Compiled, true), Out::IllEscape);
    assert_eq!(prim_app(Prim::CountS, &[Some(&i), Some(&i)], Bnd::Interp, true), Out::IllRaiseCaught);
    assert_eq!(prim_app(Prim::Mod, &[Some(&s), Some(&l)], Bnd::Interp, true), Out::IllDivergent);
    assert_eq!(prim_app(Prim::Tostr, &[Some(&s)], Bnd::Interp, false), Out::IllValue);
    assert!(super::guard::take_pending().is_some(), "the compiled escape is left pending");
    assert!(super::guard::take_pending().is_none());
}

/// The prefix surface syntax (plan A, A2) round-trips every tree the engine loads or the fixtures
/// record: the body of every loaded library entry (starter base entries and the frozen snapshot's
/// acquired entries), every tree-valued string in the stored libraries and rounds (learned bodies,
/// corpora, hypotheses) and every stored triple's program. Lit → prefix → Lit is the identity, and
/// prefix → Lit → prefix gives the same text.
#[test]
fn prefix_round_trips_every_stored_tree() {
    use super::prefix::{entry_line, parse, to_prefix};
    use serde_json::Value as J;
    use std::collections::BTreeSet;
    let check = |l: &Lit, src: &str| {
        let p = to_prefix(l).unwrap_or_else(|e| panic!("{src}: {e}"));
        let back = parse(&p).unwrap_or_else(|e| panic!("{src}: {p}: {e}"));
        assert_eq!(&back, l, "{src}: {p}");
        assert_eq!(to_prefix(&back).unwrap(), p, "{src}");
    };
    let lib = reference_lib();
    let mut machines = 0;
    for e in &lib.entries {
        check(&e.body_lit, &e.token);
        entry_line(e).unwrap();
        machines += (e.kind == super::library::Kind::Machine) as usize;
    }
    assert_eq!((lib.entries.len(), machines), (610, 48));
    fn walk(v: &serde_json::Value, out: &mut BTreeSet<String>) {
        match v {
            J::String(s) if s.starts_with("('") => { out.insert(s.clone()); }
            J::Array(a) => a.iter().for_each(|x| walk(x, out)),
            J::Object(o) => o.values().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut texts = BTreeSet::new();
    for line in std::fs::read_to_string(fixture("v1_rounds.jsonl")).unwrap().lines() {
        walk(&serde_json::from_str(line).unwrap(), &mut texts);
    }
    for f in ["fixture_library.json", "m2_library_FROZEN.json"] {
        walk(&serde_json::from_str(&std::fs::read_to_string(fixture(f)).unwrap()).unwrap(), &mut texts);
    }
    for line in include_str!("fixtures/search_rounds.jsonl").lines() {
        walk(&serde_json::from_str(line).unwrap(), &mut texts);
    }
    for line in include_str!("fixtures/triples.tsv").lines() {
        texts.insert(line.split('\t').next().unwrap().to_string());
    }
    let mut n = 0;
    for t in &texts {
        let Ok(l) = Lit::parse(t) else { continue };
        if l.head().is_none() { continue; }
        check(&l, t);
        n += 1;
    }
    assert_eq!(n, 375);
}

/// A panic inside a token spy leaves no spy installed on the thread.
#[test]
fn token_spy_restores_its_state_after_a_panic() {
    let r = std::panic::catch_unwind(|| super::interp::with_token_spy(1, || -> u32 { panic!("inside the spy") }));
    assert!(r.is_err());
    assert!(!super::interp::spy_on(), "the spy flag is restored");
}
