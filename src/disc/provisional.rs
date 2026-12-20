//! Case L1 design S (`m2_provisional.py` at m2v2 8d905d46): provisional entries, their ledger, promotion
//! from committed predictions in other worlds, removal, expiry, retirement and the cap. Entries and
//! the solution `sol` are Python's dicts as `pyj::J` (see `store`).

use std::collections::HashSet;

use super::abstraction::{self as A, Und};
use super::pyj::J;
use super::store::{self as st, assert_closed, canon, cst, free_vars, gl, gs, its, round_j, s, subst, tokens_in, var, Lib, HOLES, R, VT};

pub const PHI: f64 = 0.05;
pub const BAR_BITS: f64 = 12.0;
pub const RIVAL_EPS: f64 = 0.01;
pub const PROV_WEIGHT_BITS: f64 = st::PROV_WEIGHT_BITS;
pub const CAP: usize = 20;
pub const K_USES: i64 = 5;
pub const N_IDLE: i64 = 10;
pub const SUBSTITUTE_MAX_COST: i64 = 24;
pub const MAX_FAILURES: i64 = 1;
pub const PROVISIONAL_CONF_CAP: f64 = 0.5;
/// `m2_solve.AGREE` (the agreement gate a committed prediction needs; used by the solve, kept here
/// with the other design S constants).
pub const AGREE: f64 = 0.95;

fn tok(e: &J) -> String { gs(e, "token").unwrap_or("").to_string() }
fn req<'a>(d: &'a J, k: &str) -> R<&'a J> { d.get(k).ok_or_else(|| format!("KeyError: '{k}'")) }
fn num(d: &J, k: &str) -> f64 { d.get(k).and_then(J::as_f64).unwrap_or(0.0) }

pub fn is_prov(e: Option<&J>) -> bool { e.is_some_and(|e| gs(e, "status") == Some("provisional")) }

/// `claim_ok(e)`: verified, with a promotion record from a world other than its sources.
pub fn claim_ok(e: Option<&J>) -> bool {
    let Some(e) = e else { return false };
    if gs(e, "status") != Some("verified") { return false; }
    let pw = e.get("promoted").filter(|p| p.truthy()).and_then(|p| p.get("world")).cloned().unwrap_or(J::Null);
    let srcs: Vec<J> = e.get("sources").filter(|x| x.truthy()).map(|x| its(x).to_vec()).unwrap_or_default();
    pw.truthy() && !st::contains(&srcs, &pw)
}

/// `usable(e, base_tokens)`.
pub fn usable(e: &J, base_tokens: &HashSet<String>) -> bool {
    gs(e, "token").is_some_and(|t| base_tokens.contains(t)) || claim_ok(Some(e))
}

/// `separation_weight(w_entry, w_all, w_differ)` (built-in `sum`: Neumaier).
pub fn separation_weight(w_entry: f64, w_all: &[f64], w_differ: &[f64]) -> f64 {
    let den = w_entry + super::pyrt::fsum(w_all.iter().copied());
    if den <= 0.0 { 0.0 } else { (super::pyrt::fsum(w_differ.iter().copied()) / den).min(1.0) }
}

/// `separation_cap(w)`.
pub fn separation_cap(w: f64) -> f64 { if w >= 1.0 { f64::INFINITY } else { -(1.0 - w).log2() } }

pub fn under_test(lib: &Lib) -> Vec<usize> { (0..lib.learned.len()).filter(|&i| is_prov(Some(&lib.learned[i]))).collect() }

pub fn bar(lib: &Lib) -> f64 { BAR_BITS + (under_test(lib).len().max(1) as f64).log2() }

/// `_jsonable(v)`: tuples and lists as lists, recursively.
pub fn jsonable(v: &J) -> J {
    match v { J::Tuple(x) | J::List(x) => J::List(x.iter().map(jsonable).collect()), o => o.clone() }
}

/// `D.input_env(x)` on `J` values (names in insertion order).
pub fn input_env(x: &J) -> Vec<(String, J)> {
    let mut env: Vec<(String, J)> = Vec::new();
    let put = |env: &mut Vec<(String, J)>, k: &str, v: J| match env.iter_mut().find(|(a, _)| a == k) { Some(e) => e.1 = v, None => env.push((k.to_string(), v)) };
    let is_int = |v: &J| matches!(v, J::Int(_) | J::Big(_));
    match x {
        J::Bool(_) => {}
        J::Int(_) | J::Big(_) => put(&mut env, "x", x.clone()),
        J::Str(t) => {
            put(&mut env, "x", x.clone());
            put(&mut env, "seq", J::List(t.chars().map(|c| J::Str(c.to_string())).collect()));
            let toks: Vec<J> = t.replace('-', " ").split_whitespace().map(J::str).collect();
            if toks.len() > 1 { put(&mut env, "xt", J::List(toks)); }
        }
        J::List(l) => {
            if l.iter().all(is_int) { put(&mut env, "xs", J::List(l.clone())); }
            else if l.iter().all(|v| matches!(v, J::Str(_))) { put(&mut env, "xt", J::List(l.clone())); }
            put(&mut env, "seq", J::List(l.clone()));
        }
        J::Dict(d) => {
            for (k, v) in d {
                let name = format!("f_{}", k.py_str().chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect::<String>());
                match v {
                    J::Bool(_) => continue,
                    J::Int(_) | J::Big(_) => put(&mut env, &name, v.clone()),
                    J::Str(_) => {
                        put(&mut env, &name, v.clone());
                        if d.len() == 1 { put(&mut env, "key", s(&k.py_str())); }
                    }
                    J::List(a) if a.iter().all(is_int) => put(&mut env, &name, J::List(a.clone())),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    env
}

fn env_get<'a>(env: &'a [(String, J)], k: &str) -> Option<&'a J> { env.iter().find(|(a, _)| a == k).map(|(_, v)| v) }

/// `source_contexts(sol, vts, undetermined)`.
pub fn source_contexts(sol: &J, vts: &[(String, String)], und: &Und) -> Vec<J> {
    let mut out = Vec::new();
    for x in sol.get("inputs").map(its).unwrap_or(&[]) {
        let env = input_env(x);
        let mut c = J::dict();
        for (k, (v, _)) in vts.iter().enumerate() {
            if let Some(d) = und.get(v) {
                c.set(HOLES[k], d.get("theta").cloned().unwrap_or(J::Null));
            } else if let Some(x) = env_get(&env, v) {
                c.set(HOLES[k], jsonable(x));
            }
        }
        if c.keys().len() == vts.len() { out.push(c); }
    }
    out
}

/// `init_fields(ent, rivals, contexts, run_index)`.
pub fn init_fields(ent: &mut J, rivals: Vec<J>, contexts: Vec<J>, run_index: &J) {
    for (k, v) in [("status", s("provisional")), ("rivals", J::List(rivals)), ("ledger", J::list()), ("evidence_bits", J::Float(0.0)),
                   ("separated", J::Int(0)), ("severity_passed", J::Bool(false)), ("failures", J::Int(0)), ("falsified_rivals", J::list()),
                   ("falsified_subs", J::list()), ("reuse_worlds", J::list()), ("uses_since_sep", J::Int(0)), ("idle", J::Int(0)),
                   ("last_used", run_index.clone()), ("admitted_index", run_index.clone()), ("contexts", J::List(contexts))] {
        ent.set(k, v);
    }
    ent.set("uses", J::Int(0));
    let sc = ent.setdefault("scope", J::dict());
    sc.set("verified", J::Bool(false));
}

/// `admit_provisional(adm, lib, sol, meta, expr, undetermined)`: the new tokens.
pub fn admit_provisional(lib: &mut Lib, sol: &J, meta: &J, expr: &J, und: &Und) -> R<Vec<String>> {
    let world = req(meta, "world")?.clone();
    let mut vt = VT::from_j(Some(req(sol, "vtypes")?));
    for (v, _) in und.0.iter() { vt.set(v, "int"); }
    let Some((pat, vts)) = st::abstract_vars(expr, &vt) else { return Ok(vec![]) };
    let used: Vec<String> = tokens_in(expr).into_iter().filter(|t| lib.lookup(t).is_some()).collect();
    if A::single_use(lib, expr) || st::node_count(expr) < A::MIN_ENTRY_SIZE { return Ok(vec![]); }
    let holes: Vec<(String, J)> = vts.iter().enumerate().map(|(i, (v, _))| (v.clone(), var(HOLES[i]))).collect();
    let svt = VT::from_j(sol.get("vtypes"));
    let mut rivals: Vec<J> = Vec::new();
    for r in sol.get("rivals").map(its).unwrap_or(&[]) {
        let rr = match (|| -> R<J> {
            let rr = A::normalise(r, &svt)?;
            let (rr, und_r) = A::thresholds_as_vars(&rr);
            let m: Vec<(String, J)> = und_r.0.iter().map(|(v, d)| (v.clone(), cst(d.get("theta").cloned().unwrap_or(J::Null)))).collect();
            Ok(canon(&subst(&subst(&rr, &m), &holes)))
        })() { Ok(x) => x, Err(_) => continue };
        if !free_vars(&rr).iter().all(|v| HOLES.contains(&v.as_str())) { continue; }
        let sr = s(&rr.repr());
        if !st::contains(&rivals, &sr) { rivals.push(sr); }
    }
    let i = lib.next_id;
    lib.next_id += 1;
    let token = format!("t_a{i:04}");
    let mut ent = J::Dict(vec![
        (s("id"), s(&format!("a{i:04}"))), (s("token"), s(&token)), (s("name"), s(&format!("provisional whole program of {}", world.py_str()))),
        (s("provenance"), s("acquired")), (s("kind"), s("func")), (s("params"), J::List(vts.iter().map(|(_, t)| s(t)).collect())),
        (s("ret"), A::entry_ret(req(sol, "out_type")?)), (s("body_tree"), pat.clone()), (s("body"), s(&pat.repr())), (s("sources"), J::List(vec![world.clone()])),
        (s("sessions"), J::List(vec![meta.get("session").cloned().unwrap_or(J::Null)])), (s("derived_from"), st::strs(&used)),
        (s("learned"), meta.clone()), (s("use_worlds"), J::list()), (s("origin"), s("whole-program")),
        (s("unresolved_region"), sol.get("unresolved_region").filter(|x| x.truthy()).cloned().unwrap_or(J::list())),
        (s("in_world"), sol.get("in_world").cloned().unwrap_or(J::Null)),
    ]);
    let order: Vec<String> = vts.iter().map(|(v, _)| v.clone()).collect();
    A::scope_and_reliability(&mut ent, sol, &order)?;
    let ri = meta.get("run_index").cloned().unwrap_or(J::Int(0));
    init_fields(&mut ent, rivals, source_contexts(sol, &vts, und), &ri);
    let pc: Vec<String> = used.iter().filter(|t| is_prov(lib.get_tok(t).as_ref())).cloned().collect();
    ent.set("provisional_callees", st::strs(&pc));
    st::finish(&mut ent)?;
    for (k, (v, _)) in vts.iter().enumerate() {
        if let Some(d) = und.get(v) {
            let lo = d.get("lo").and_then(J::as_i64).unwrap_or(0);
            let hi = d.get("hi").and_then(J::as_i64).unwrap_or(0);
            let role = ent.get_mut("role").unwrap();
            role.setdefault("natural", J::dict()).set(&k.to_string(), J::List((lo..hi).map(J::Int).collect()));
        }
    }
    let mut prog = vec![s(&token)];
    for (v, _) in &vts { prog.push(match und.get(v) { Some(d) => cst(d.get("theta").cloned().unwrap_or(J::Null)), None => var(v) }); }
    ent.set("pending_corpus", J::Dict(vec![
        (s("world"), world.clone()), (s("session"), meta.get("session").cloned().unwrap_or(J::Null)),
        (s("run_index"), meta.get("run_index").cloned().unwrap_or(J::Null)), (s("program"), s(&J::Tuple(prog).repr())),
        (s("vtypes"), req(sol, "vtypes")?.clone()), (s("inputs"), J::List(its(req(sol, "inputs")?).to_vec())), (s("out_type"), req(sol, "out_type")?.clone()),
    ]));
    lib.learned.push(ent);
    Ok(vec![token])
}

fn event(t: &str, ev: &str) -> J { J::Dict(vec![(s("token"), s(t)), (s("event"), s(ev))]) }

/// `_remove(lib, token, why, out, world, run_index)`.
pub fn remove(lib: &mut Lib, token: &str, why: &str, out: &mut Vec<J>, world: &J, run_index: &J) {
    let mut gone: HashSet<String> = [token.to_string()].into_iter().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for e in &lib.learned {
            let t = tok(e);
            if !gone.contains(&t) && tokens_in(e.get("body_tree").unwrap()).iter().any(|u| gone.contains(u)) {
                gone.insert(t);
                changed = true;
            }
        }
    }
    if !matches!(lib.removed, J::Dict(_)) { lib.removed = J::dict(); }
    let mut g: Vec<&String> = gone.iter().collect();
    g.sort();
    for t in g {
        let w = if t == token { why.to_string() } else { format!("calls removed {token}") };
        let mut o = event(t, "removed");
        o.set("why", s(&w));
        out.push(o);
        lib.removed.set(t, J::Dict(vec![(s("why"), s(&w)), (s("world"), world.clone()), (s("run_index"), run_index.clone())]));
    }
    lib.learned.retain(|e| !gone.contains(&tok(e)));
    lib.corpus.retain(|r| !tokens_in(r.get("program").unwrap_or(&J::Null)).iter().any(|u| gone.contains(u)));
}

fn f(x: &J) -> f64 { x.as_f64().unwrap_or(0.0) }
fn ge(a: &J, b: f64) -> bool { a.as_f64().is_some_and(|x| x >= b) }

/// `update(lib, sol, world, run_index)`: the events.
pub fn update(lib: &mut Lib, sol: &J, world: &str, run_index: i64) -> R<Vec<J>> {
    let wj = s(world);
    let mut out: Vec<J> = Vec::new();
    let bt = |lib: &Lib, t: &str| lib.learned.iter().rposition(|e| gs(e, "token") == Some(t));
    let mut used_here: Vec<String> = Vec::new();
    let mut credited: HashSet<String> = HashSet::new();
    let in_src = |e: &J| gl(e, "sources").iter().any(|x| x == world);
    for ev in sol.get("prov_evidence").map(its).unwrap_or(&[]) {
        let t = req(ev, "token")?.py_str();
        let Some(i) = bt(lib, &t) else { continue };
        if !is_prov(Some(&lib.learned[i])) || in_src(&lib.learned[i]) { continue; }
        if !used_here.contains(&t) { used_here.push(t.clone()); }
        let ran = matches!(ev.get("ran"), Some(J::Bool(true)));
        let committed = ev.get("committed").is_some_and(J::truthy);
        let e = &mut lib.learned[i];
        if ran && !committed && !ev.get("ok").is_some_and(J::truthy) {
            let row = J::Dict(vec![(s("world"), wj.clone()), (s("probe"), req(ev, "input")?.clone()), (s("prediction"), req(ev, "pred")?.clone()),
                (s("outcome"), req(ev, "outcome")?.clone()), (s("ok"), J::Bool(false)), (s("committed"), J::Bool(false)), (s("blame"), J::Null),
                (s("why"), s("uncommitted miss: logged without blame")), (s("share"), ev.get("share").cloned().unwrap_or(J::Null)),
                (s("p_out"), ev.get("p_out").cloned().unwrap_or(J::Null)), (s("bits"), J::Null)]);
            e.get_mut("ledger").ok_or("KeyError: 'ledger'")?.items_mut().ok_or("AttributeError: append")?.push(row);
            let mut o = event(&t, "uncommitted miss (no blame)");
            o.set("probe", req(ev, "input")?.clone());
            out.push(o);
        }
        if !ran || !committed { continue; }
        let sub_all: Vec<J> = ev.get("sub_differ").map(|x| its(x).to_vec()).unwrap_or_default();
        let row = J::Dict(vec![(s("world"), wj.clone()), (s("probe"), req(ev, "input")?.clone()), (s("prediction"), req(ev, "pred")?.clone()),
            (s("outcome"), req(ev, "outcome")?.clone()), (s("ok"), req(ev, "ok")?.clone()), (s("why"), ev.get("why").cloned().unwrap_or(J::Null)),
            (s("rival_preds"), ev.get("rival_preds").cloned().unwrap_or(J::Null)), (s("substitutes_differ"), J::List(sub_all.iter().take(5).cloned().collect())),
            (s("bits"), J::Null)]);
        let led = e.get_mut("ledger").ok_or("KeyError: 'ledger'")?.items_mut().ok_or("AttributeError: append")?;
        led.push(row);
        let li = led.len() - 1;
        for c in ev.get("args").map(its).unwrap_or(&[]) {
            let ctx = e.get_mut("contexts").ok_or("KeyError: 'contexts'")?.items_mut().ok_or("AttributeError")?;
            if !st::contains(ctx, c) { ctx.push(c.clone()); }
        }
        if !req(ev, "ok")?.truthy() {
            let fl = e.get("failures").cloned().unwrap_or(J::Int(0));
            e.set("failures", st::num_add(&fl, &J::Int(1))?);
            let mut o = event(&t, "failure");
            o.set("probe", req(ev, "input")?.clone());
            out.push(o);
            continue;
        }
        let rp: Vec<J> = ev.get("rival_preds").filter(|x| x.truthy()).map(|x| its(x).to_vec()).unwrap_or_default();
        let pred = req(ev, "pred")?;
        let sep_r = rp.iter().any(|p| !p.is_null() && p != pred);
        let fs: Vec<J> = e.setdefault("falsified_subs", J::list()).items().unwrap_or(&[]).to_vec();
        let sub_w: Vec<J> = match ev.get("sub_w") { Some(x) if x.truthy() => its(x).to_vec(), _ => vec![J::Null; sub_all.len()] };
        let sep_s: Vec<J> = sub_all.iter().filter(|d| !st::contains(&fs, d)).cloned().collect();
        let mut w = match ev.get("sep_w") { None | Some(J::Null) => 0.0, Some(x) => f(x) };
        let gone: Vec<&J> = sub_all.iter().zip(sub_w.iter()).filter(|(d, _)| st::contains(&fs, d)).map(|(_, wt)| wt).collect();
        if !gone.is_empty() {
            let den = ev.get("w_den").cloned().unwrap_or(J::Null);
            let all_some = gone.iter().all(|x| !x.is_null());
            let sg = || super::pyrt::fsum(gone.iter().map(|x| f(x)));
            if den.truthy() && all_some && f(&den) - sg() > 0.0 {
                let d = f(&den);
                w = ((w * d - sg()) / (d - sg())).max(0.0);
            } else if sep_s.is_empty() && !sep_r {
                w = 0.0;
            }
        }
        let bits = req(ev, "bits")?.clone();
        let sep = sep_r || !sep_s.is_empty();
        let credit = if sep { let cap = separation_cap(w); if cap < f(&bits) { J::Float(cap) } else { bits.clone() } } else { J::Float(0.0) };
        {
            let led = e.get_mut("ledger").unwrap().items_mut().unwrap();
            let row = &mut led[li];
            row.set("m_bits", bits.clone());
            row.set("sep_w", J::Float(super::pyj::py_round(w, 6)));
            row.set("committed", J::Bool(true));
            if sep { row.set("bits", round_j(&credit, 4)); }
        }
        if sep {
            let eb = e.get("evidence_bits").cloned().ok_or("KeyError: 'evidence_bits'")?;
            e.set("evidence_bits", st::num_add(&eb, &credit)?);
            let sp = e.get("separated").cloned().ok_or("KeyError: 'separated'")?;
            e.set("separated", st::num_add(&sp, &J::Int(1))?);
            credited.insert(t.clone());
            if !sep_s.is_empty() {
                e.set("severity_passed", J::Bool(true));
                e.get_mut("falsified_subs").unwrap().items_mut().unwrap().extend(sep_s.iter().cloned());
            }
            let by = format!("{}{}", if sep_r { "rival " } else { "" }, if sep_s.is_empty() { "" } else { "substitute" });
            out.push(J::Dict(vec![(s("token"), s(&t)), (s("event"), s("credited")), (s("bits"), round_j(&credit, 2)), (s("m_bits"), round_j(&bits, 2)),
                                  (s("sep_w"), J::Float(super::pyj::py_round(w, 4))), (s("by"), s(&by))]));
        }
        let outcome = req(ev, "outcome")?.clone();
        let rivals: Vec<J> = e.get("rivals").map(|x| its(x).to_vec()).ok_or("KeyError: 'rivals'")?;
        let mut keep = Vec::new();
        for (k, rv) in rivals.into_iter().enumerate() {
            let p = rp.get(k).cloned().unwrap_or(J::Null);
            if !p.is_null() && p != outcome {
                e.get_mut("falsified_rivals").ok_or("KeyError: 'falsified_rivals'")?.items_mut().unwrap().push(J::Dict(vec![
                    (s("rival"), rv), (s("world"), wj.clone()), (s("probe"), req(ev, "input")?.clone()), (s("predicted"), p)]));
                out.push(event(&t, "rival falsified"));
            } else {
                keep.push(rv);
            }
        }
        e.set("rivals", J::List(keep));
    }
    for t in sol.get("provisional_used").map(its).unwrap_or(&[]) {
        let t = t.py_str();
        if let Some(i) = bt(lib, &t) {
            if is_prov(Some(&lib.learned[i])) && !in_src(&lib.learned[i]) && !used_here.contains(&t) { used_here.push(t); }
        }
    }
    let ri = J::Int(run_index);
    for t in &used_here {
        let i = bt(lib, t).unwrap();
        let e = &mut lib.learned[i];
        let rw = e.get_mut("reuse_worlds").ok_or("KeyError: 'reuse_worlds'")?.items_mut().ok_or("AttributeError")?;
        if !st::contains(rw, &wj) {
            rw.push(wj.clone());
            let v = if credited.contains(t) { J::Int(0) } else { st::num_add(&e.get("uses_since_sep").cloned().unwrap_or(J::Int(0)), &J::Int(1))? };
            e.set("uses_since_sep", v);
        }
        e.set("last_used", ri.clone());
        e.set("idle", J::Int(0));
    }
    for i in under_test(lib) {
        let e = &mut lib.learned[i];
        if !used_here.contains(&tok(e)) && !in_src(e) {
            let v = st::num_add(&e.get("idle").cloned().unwrap_or(J::Int(0)), &J::Int(1))?;
            e.set("idle", v);
        }
    }
    let toks: Vec<String> = under_test(lib).into_iter().map(|i| tok(&lib.learned[i])).collect();
    for t in toks {
        let Some(i) = lib.learned.iter().position(|x| tok(x) == t) else { continue };
        let e = &lib.learned[i];
        let g = |k: &str| e.get(k).cloned().unwrap_or(J::Int(0));
        if ge(&g("failures"), MAX_FAILURES as f64) {
            remove(lib, &t, "committed failure where its subterm ran", &mut out, &wj, &ri);
        } else if ge(&g("uses_since_sep"), K_USES as f64) {
            remove(lib, &t, &format!("expired: {K_USES} uses with no rival-separating evidence"), &mut out, &wj, &ri);
        } else if ge(&g("idle"), N_IDLE as f64) {
            remove(lib, &t, &format!("retired: {N_IDLE} worlds unused"), &mut out, &wj, &ri);
        }
    }
    let b = bar(lib);
    for i in under_test(lib) {
        let callees = tokens_in(lib.learned[i].get("body_tree").unwrap()).into_iter()
            .any(|t| is_prov(lib.learned.iter().rev().find(|x| gs(x, "token") == Some(t.as_str()))));
        let e = &lib.learned[i];
        if ge(&e.get("evidence_bits").cloned().unwrap_or(J::Null), b) && e.get("severity_passed").is_some_and(J::truthy) && !callees {
            let t = tok(e);
            let eb = e.get("evidence_bits").cloned().unwrap();
            let e = &mut lib.learned[i];
            e.set("status", s("verified"));
            e.get_mut("scope").ok_or("KeyError: 'scope'")?.set("verified", J::Bool(true));
            e.set("promoted", J::Dict(vec![(s("world"), wj.clone()), (s("bar"), J::Float(super::pyj::py_round(b, 2))), (s("bits"), round_j(&eb, 2))]));
            let pc = e.pop("pending_corpus");
            let rw: Vec<J> = e.get("reuse_worlds").map(|x| its(x).to_vec()).unwrap_or_default();
            e.set("uses", J::Int(rw.len().max(1) as i64));
            e.set("use_worlds", J::List(rw));
            if let Some(mut pc) = pc.filter(|x| !x.is_null()) {
                let p = st::loads_tree(pc.get("program").ok_or("KeyError: 'program'")?)?;
                pc.set("program", p);
                lib.corpus.push(pc);
            }
            out.push(J::Dict(vec![(s("token"), s(&t)), (s("event"), s("promoted")), (s("bar"), J::Float(super::pyj::py_round(b, 2))), (s("bits"), round_j(&eb, 2))]));
        }
    }
    assert_closed(lib, "ledger update")?;
    Ok(out)
}

/// `enforce_cap(lib)`.
pub fn enforce_cap(lib: &mut Lib) -> R<Vec<J>> {
    let mut out = Vec::new();
    while under_test(lib).len() > CAP {
        let mut best: Option<(f64, String)> = None;
        for i in under_test(lib) {
            let e = &lib.learned[i];
            let k = (num(e, "last_used"), tok(e));
            if best.as_ref().is_none_or(|b| k.0 < b.0 || (k.0 == b.0 && k.1 < b.1)) { best = Some(k); }
        }
        let t = best.unwrap().1;
        remove(lib, &t, &format!("retired: cap {CAP}"), &mut out, &J::Null, &J::Null);
    }
    assert_closed(lib, "cap")?;
    Ok(out)
}

/// `mark_provisional(lib, token, rivals, contexts, run_index)`.
pub fn mark_provisional(lib: &mut Lib, token: &str, rivals: Vec<J>, contexts: Vec<J>, run_index: i64) -> R<()> {
    let i = lib.learned.iter().position(|x| gs(x, "token") == Some(token)).ok_or("StopIteration")?;
    let e = &mut lib.learned[i];
    init_fields(e, rivals, contexts, &J::Int(run_index));
    e.set("use_worlds", J::list());
    Ok(())
}
