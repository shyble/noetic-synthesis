//! The thin run-level driver for the phase 3 gate: the answer step of `program_answer` (POC and
//! v1 M2) from a final search round (weighted vote, confidence, abstention and fallback, the best
//! program's `show`, the entries it uses), and `show` itself. The probing loop, perception, goals
//! and the M2 deciding layer are not here (phase 4).

use super::lit::Lit;
use super::pyrt::{self, canon, fsum};
use super::search::{canon_lit, lkey, vote, Hyp, World};
use super::value::Value;

fn json_dumps_lit(l: &Lit) -> String { pyrt::key_of_lit(l) }

/// `L.show(e)`.
pub fn show(e: &Lit) -> String {
    let Lit::Tuple(v) = e else { return e.py_repr() };
    let h = v[0].as_str().unwrap_or("");
    match h {
        "var" => v[1].as_str().unwrap_or("").to_string(),
        "const" => json_dumps_lit(&v[1]),
        "lam" => format!("(λ {})", show(&v[1])),
        "scan_vis" => {
            let init = Lit::List(v[1].items().unwrap().to_vec()).py_repr();
            let Lit::Dict(d) = &v[2] else { return String::new() };
            let rows: Vec<String> = d.iter().map(|(a, row)| format!("{}: [{}]", py_str(a), row.items().unwrap().iter().map(show).collect::<Vec<_>>().join(", "))).collect();
            format!("(scan_vis init={init} {})", rows.join("; "))
        }
        "scan_hid" => {
            let o = if v[3] == Lit::None { "s'".to_string() } else { show(&v[3]) };
            let t = match v[4].items() { Some(t) if !t.is_empty() => format!(" via {}", dict_repr(t)), _ => String::new() };
            format!("(scan_hid init={} next={} out={o}{t} {})", py_str(&v[1]), show(&v[2]), py_str(&v[5]))
        }
        "table" => format!("(table {} {})", show(&v[1]), dict_repr(v[2].items().unwrap())),
        "thresh" => {
            let (lo, hi) = (v[2].clone(), v[3].clone());
            let th = match (&lo, &hi) {
                (Lit::Int(l), Lit::Int(h)) if *h == l + 1 => format!("{l}"),
                _ => format!("θ in [{},{})", py_str(&lo), py_str(&hi)),
            };
            format!("(if (le {} {th}) {} {})", show(&v[1]), show(&v[4]), show(&v[5]))
        }
        _ => format!("({h} {})", v[1..].iter().map(show).collect::<Vec<_>>().join(" ")),
    }
}

/// `str(x)` (a str is itself; everything else its repr).
fn py_str(l: &Lit) -> String { match l { Lit::Str(s) => s.clone(), o => o.py_repr() } }

/// `repr(dict(pairs))`: equal keys (Python `==`) merge, the first position and the last value kept.
fn dict_repr(pairs: &[Lit]) -> String {
    let mut d: Vec<(Lit, Lit)> = Vec::new();
    for p in pairs {
        let kv = p.items().unwrap();
        match d.iter_mut().find(|(k, _)| super::library::lit_eq(k, &kv[0])) {
            Some(e) => e.1 = kv[1].clone(),
            None => d.push((kv[0].clone(), kv[1].clone())),
        }
    }
    Lit::Dict(d).py_repr()
}

/// `M2World.unview`.
fn unview(w: &World, v: Lit) -> Lit {
    let Lit::Str(s) = &v else { return v };
    let ys: Vec<&Lit> = w.obs.iter().map(|(_, y)| y).collect();
    let intstr = |x: &str| { let b = x.strip_prefix('-').unwrap_or(x); !b.is_empty() && b.chars().all(|c| c.is_ascii_digit()) };
    if intstr(s) && ys.iter().any(|y| matches!(y, Lit::Int(_))) && !ys.iter().any(|y| matches!(y, Lit::Str(t) if intstr(t))) {
        return Lit::Int(s.parse().unwrap());
    }
    if (s == "true" || s == "false") && ys.iter().any(|y| matches!(y, Lit::Bool(_))) {
        return Lit::Bool(s == "true");
    }
    v
}

/// `fallback(world, x)`.
fn fallback(w: &World, x: &Lit) -> Lit {
    if w.obs.is_empty() {
        return Lit::None;
    }
    let steps = w.out_kind() == Some("steps");
    let mut cnt: Vec<(String, usize)> = Vec::new();
    let mut bump = |c: String| match cnt.iter_mut().find(|(k, _)| *k == c) { Some(e) => e.1 += 1, None => cnt.push((c, 1)) };
    for (_, y) in &w.obs {
        if steps { for o in y.items().unwrap() { bump(canon_lit(o)); } } else { bump(canon_lit(y)); }
    }
    let mut best = 0;
    for (i, (_, c)) in cnt.iter().enumerate() { if *c > cnt[best].1 { best = i; } }
    let c = Lit::parse_json(&cnt[best].0);
    if steps {
        let n = w.seq_of(x).map_or(1, |s| if s.is_empty() { 1 } else { s.len() });
        return Lit::List(vec![c; n]);
    }
    c
}

/// Python `round(x, 3)` (correctly rounded on the exact binary value).
pub fn round3(x: f64) -> f64 { format!("{x:.3}").parse().unwrap() }

pub struct Answer {
    pub preds: Vec<Lit>,
    pub conf: Vec<f64>,
    pub abstain: Vec<bool>,
}

/// The answer step of `program_answer` (`m2`: the string view is undone).
pub fn answer(w: &World, hyps: &[Hyp], p_out: f64, ins: &[Lit], tests: &[Lit], m2: bool) -> Answer {
    let keys: Vec<String> = ins.iter().map(lkey).collect();
    let mut a = Answer { preds: vec![], conf: vec![], abstain: vec![] };
    for x in tests {
        let kx = lkey(x);
        let i = keys.iter().position(|k| *k == kx);
        let (votes, unknown) = match i { Some(i) if !hyps.is_empty() => vote(hyps, i, None), _ => (vec![], 1.0) };
        let tot = fsum(votes.iter().map(|v| v.1)) + unknown;
        if !votes.is_empty() && tot > 0.0 {
            let mut b = 0;
            for (j, v) in votes.iter().enumerate() { if v.1 > votes[b].1 { b = j; } }
            let (k, wv) = &votes[b];
            let p = Lit::parse_json(k);
            a.preds.push(if m2 { unview(w, p) } else { p });
            let c = (1.0 - p_out) * wv / tot;
            let c = if c > 0.01 { c } else { 0.01 };
            let c = if c < 0.99 { c } else { 0.99 };
            a.conf.push(round3(c));
            a.abstain.push(false);
        } else {
            let seen: Vec<&Lit> = w.obs.iter().filter(|(xx, _)| lkey(xx) == kx).map(|(_, y)| y).collect();
            a.preds.push(seen.first().map_or_else(|| fallback(w, x), |y| (*y).clone()));
            a.conf.push(if seen.is_empty() { 0.02 } else { 0.5 });
            a.abstain.push(true);
        }
    }
    a
}

/// The first `n` characters (Python `s[:n]`).
pub fn prefix(s: &str, n: usize) -> String { s.chars().take(n).collect() }

pub fn canon_value(v: &Value) -> String { canon(v) }
