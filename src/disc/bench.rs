//! The fixed speed benchmark of the discovery interpreter and search (training-side inputs only:
//! the vendored test fixtures, the hand-written development worlds and a synthetic grid-like
//! library). Each workload returns its outputs as one canonical text, so that a speed change can be
//! checked bit for bit by the text's sha256 (`disc_bench`, and the pins in `tests`):
//!
//! - `interp`: the 300 stored interpreter triples (program, environment) evaluated `reps` times;
//! - `rounds`: the 7 stored POC search rounds and the 4 stored v1 + H5 library rounds (role and
//!   machine stages) replayed: every hypothesis (expression, bits, weight, values, node, shape), the
//!   outside share, the nodes spent and the round log;
//! - `grid`: a grid-like library (accessor entries over an int state, heads calling heads, an
//!   `iter_count` scan) and policy programs with repeated sub-expressions, evaluated on generated
//!   states in interpreter mode, the way grid policies run each tick;
//! - `m2` (features disc_m2, disc_pa, disc_pb): an M2 run sequence over fixed development worlds from
//!   the starter library (the records, solutions, logs, probes and the library after each world;
//!   session timestamps masked).
//!
//! Nothing here reads a held-out, blind or sealed world: the harness refuses those paths and the
//! fixtures are the ones the tests read.

use std::fmt::Write as _;

use super::bank::{Bud, Lang};
use super::interp::{eval, Env, Mode};
use super::lang::{sym, Ty, SYM_H};
use super::library::{Entry, Kind, Library};
use super::lit::Lit;
use super::prefix;
use super::pyrt::float_repr;
use super::value::Value;

/// The vendored fixtures' folder under `root` (the repository).
pub fn fixture_dir(root: &str) -> String { format!("{root}/tests/fixtures/disc") }

fn read(path: &str) -> Result<String, String> { std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}")) }

fn val_repr(v: &Option<Value>) -> String { v.as_ref().map_or("None".into(), |v| v.to_lit().py_repr()) }

/// The stored interpreter triples, evaluated `reps` times (the output text holds the last pass; every
/// pass must give it, which the workload checks).
pub fn interp(root: &str, reps: usize) -> Result<String, String> {
    let text = read(&format!("{root}/src/disc/fixtures/triples.tsv"))?;
    let fx = fixture_dir(root);
    let lib = Library::load(&format!("{fx}/starter.jsonl"), Some(&format!("{fx}/m2_library_FROZEN.json")))?;
    let mut cases = Vec::new();
    for line in text.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        let n = lib.compile(&Lit::parse(c[0])?);
        let Lit::Dict(ev) = Lit::parse(c[1])? else { return Err(format!("not a dict: {}", c[1])) };
        let env: Vec<_> = ev.iter().map(|(k, v)| (sym(k.as_str().unwrap_or("")), Value::from_lit(v))).collect();
        cases.push((n, env));
    }
    let mut first = String::new();
    for r in 0..reps.max(1) {
        let mut out = String::new();
        for (n, env) in &cases {
            let mut e = Env::from(env.clone());
            let v = eval(&lib, n, &mut e, Mode::Interp);
            out.push_str(&val_repr(&v));
            out.push('\n');
        }
        if r == 0 { first = out; } else if out != first { return Err(format!("interp pass {r} differs from pass 0")); }
    }
    Ok(first)
}

fn world_of(inp: &serde_json::Value, m2: bool) -> Result<super::search::World, String> {
    let lit = |s: &serde_json::Value| Lit::parse(s.as_str().unwrap_or(""));
    let pairs = lit(&inp["obs"])?;
    Ok(super::search::World {
        obs: pairs.items().unwrap_or(&[]).iter().map(|p| { let t = p.items().unwrap_or(&[]); (t[0].clone(), t[1].clone()) }).collect(),
        pool: lit(&inp["pool"])?.items().unwrap_or(&[]).to_vec(),
        brief: inp["brief"].as_str().unwrap_or("").into(),
        noise_cue: inp["noise_cue"].as_bool().unwrap_or(false),
        brief_nums: inp["brief_nums"].as_array().map(|a| a.iter().filter_map(|v| v.as_i64()).collect()).unwrap_or_default(),
        str_multi_vocab: inp["smv"].as_bool().unwrap_or(false),
        schema_acts: lit(&inp["acts"])?.items().unwrap_or(&[]).to_vec(),
        schema_is_list: inp["is_list"].as_bool().unwrap_or(false),
        schema_is_seq: inp["is_seq"].as_bool().unwrap_or(false),
        m2,
    })
}

fn round_text(out: &mut String, lib: &Library, res: &super::search::RoundOut, nodes: i64, log: &[String]) {
    for h in &res.hyps {
        let _ = writeln!(out, "hyp {} | {} | {} | {} | {} | [{}]", h.expr.to_lit(lib).py_repr(), float_repr(h.bits), float_repr(h.w), h.node, h.shape,
                         h.vals.iter().map(val_repr).collect::<Vec<_>>().join(", "));
    }
    let _ = writeln!(out, "p_out {} nodes {nodes}", float_repr(res.p_out));
    for l in log { let _ = writeln!(out, "log {l}"); }
}

/// The stored POC and v1 + H5 search rounds replayed (as `tests::stored_search_rounds_fixture` and
/// `stored_v1_library_rounds_fixture` read them).
pub fn rounds(root: &str) -> Result<String, String> {
    use super::role::{machine_hyps, role_hyps, LibState, Role};
    use super::search::{search_all, Round, Stage};
    use serde_json::Value as J;
    use std::collections::HashMap;
    let mut out = String::new();
    // the POC rounds
    let lib0 = Library::empty();
    let lang0 = Lang::poc(&lib0);
    for line in read(&format!("{root}/src/disc/fixtures/search_rounds.jsonl"))?.lines() {
        let r: J = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let inp = &r["in"];
        let w = world_of(inp, false)?;
        let extra = Lit::parse(inp["extra"].as_str().unwrap_or("[]"))?.items().unwrap_or(&[]).to_vec();
        let mut bud = Bud::new(inp["limit"].as_i64());
        let mut rd = Round { lang: &lang0, log: vec![], ill_typed: 0, levels: vec![] };
        let res = search_all(&mut rd, &w, &mut bud, &extra, false, None, None);
        let _ = writeln!(out, "poc {}", r["world"]);
        round_text(&mut out, &lib0, &res, bud.nodes, &rd.log);
    }
    // the v1 + H5 library rounds
    let fx = fixture_dir(root);
    let starter = format!("{fx}/starter.jsonl");
    let lit = |s: &J| Lit::parse(s.as_str().unwrap_or(""));
    let mut libs: HashMap<u64, (Library, LibState)> = HashMap::new();
    for line in read(&format!("{fx}/v1_rounds.jsonl"))?.lines() {
        let r: J = serde_json::from_str(line).map_err(|e| e.to_string())?;
        if let Some(d) = r.get("lib") {
            let mut l = Library::load(&starter, None)?;
            l.add_learned(d["learned"].as_array().ok_or("learned")?)?;
            let tok = |s: &J| l.by_token[s.as_str().unwrap_or("")];
            let tokens: Vec<u32> = d["tokens"].as_array().ok_or("tokens")?.iter().map(tok).collect();
            let weights: HashMap<u32, f64> = d["weights"].as_object().ok_or("weights")?.iter()
                .map(|(k, v)| (l.by_token[k], v.as_str().unwrap_or("").parse::<f64>().unwrap_or(f64::NAN))).collect();
            let mut roles = HashMap::new();
            for (k, v) in d["roles"].as_object().ok_or("roles")? {
                let Some(&t) = l.by_token.get(k) else { continue };
                let natural = v["natural"].as_object().map(|o| o.iter().map(|(i, vs)| (i.parse().unwrap_or(0), vs.as_array().map(|a| a.iter().map(super::lit::from_json).collect()).unwrap_or_default())).collect()).unwrap_or_default();
                let edges = v["edges"].as_array().map(|a| a.iter().map(|e| (e[0].as_str().unwrap_or("").to_string(), e[1].as_u64().unwrap_or(0) as usize, e[2].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                let goal_types = v["goal_types"].as_array().map(|a| a.iter().map(|g| (g[0].as_array().map(|x| x.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default(), g[1].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                let composes_with = v["composes_with"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                roles.insert(t, Role { name: v["name"].as_str().map(str::to_string), natural, edges, goal_types, composes_with });
            }
            let corpus: Vec<Lit> = d["corpus"].as_array().ok_or("corpus")?.iter().map(lit).collect::<Result<_, _>>()?;
            let machines: Vec<u32> = d["machines"].as_array().ok_or("machines")?.iter().map(tok).collect();
            libs.insert(d["lib_id"].as_u64().unwrap_or(0), (l, LibState { tokens, weights, roles, corpus, machines, role_tokens: None }));
            continue;
        }
        let inp = &r["in"];
        let (lib, st) = libs.get(&inp["lib_id"].as_u64().unwrap_or(0)).ok_or("lib_id")?;
        let w = world_of(inp, true)?;
        let extra = lit(&inp["extra"])?.items().unwrap_or(&[]).to_vec();
        let lang = Lang::new(lib, &st.tokens.iter().map(|t| (*t, st.weights[t])).collect::<Vec<_>>());
        let mut bud = Bud::new(inp["limit"].as_i64());
        bud.nodes = inp["nodes0"].as_i64().unwrap_or(0);
        let mut rd = Round { lang: &lang, log: vec![], ill_typed: 0, levels: vec![] };
        let (role_share, role_max) = (inp["role_share"].as_f64().unwrap_or(0.0), inp["role_max"].as_u64().unwrap_or(0) as usize);
        let kind = w.out_kind();
        let mut role_f = |rd: &mut Round, ins: &[Lit], nobs: usize, tg: &[Vec<Lit>], kind: &str, b: &mut Bud| role_hyps(rd, st, &w, ins, nobs, tg, kind, b, role_max);
        let mut dec = None;
        let mut mach_f = |rd: &mut Round, ins: &[Lit], nobs: usize, tg: &[Vec<Lit>], kind: &str, b: &mut Bud| machine_hyps(rd, st, &w, ins, nobs, tg, kind, b, &mut dec);
        let use_role = !st.tokens.is_empty() && matches!(kind, Some("int" | "str" | "bool" | "lint" | "lstr"));
        let use_mach = inp["machine_stage"].as_bool().unwrap_or(false) && !st.machines.is_empty() && w.action_alphabet().is_some();
        let role: Option<(&mut Stage, f64)> = if use_role { Some((&mut role_f, role_share)) } else { None };
        let mach: Option<&mut Stage> = if use_mach { Some(&mut mach_f) } else { None };
        let res = search_all(&mut rd, &w, &mut bud, &extra, true, role, mach);
        let _ = writeln!(out, "v1 {}", r["src"]);
        round_text(&mut out, lib, &res, bud.nodes, &rd.log);
    }
    Ok(out)
}

// ============================================================================================ grid-like
/// The grid-like library: (token, params, return, body). h0 of the state accessors is the state, a
/// `lint` of 32: x, y, heading, carry, block colours 4..8, zone x 8..12, zone y 12..16, goal 16, 17,
/// the view 18, registers 28, 29.
const GRID_ENTRIES: &[(&str, &[Ty], Ty, &str)] = &[
    ("b_x", &[Ty::LInt], Ty::Int, "(nth_l h0 0)"),
    ("b_y", &[Ty::LInt], Ty::Int, "(nth_l h0 1)"),
    ("b_hd", &[Ty::LInt], Ty::Int, "(nth_l h0 2)"),
    ("b_carry", &[Ty::LInt], Ty::Int, "(nth_l h0 3)"),
    ("b_gx", &[Ty::LInt], Ty::Int, "(nth_l h0 16)"),
    ("b_gy", &[Ty::LInt], Ty::Int, "(nth_l h0 17)"),
    ("b_view", &[Ty::LInt], Ty::Int, "(nth_l h0 18)"),
    ("b_mem", &[Ty::LInt, Ty::Int], Ty::Int, "(nth_l h0 (add 28 h1))"),
    ("b_bcol", &[Ty::LInt, Ty::Int], Ty::Int, "(nth_l h0 (add 4 h1))"),
    ("b_zx", &[Ty::LInt, Ty::Int], Ty::Int, "(nth_l h0 (add 8 h1))"),
    ("b_zy", &[Ty::LInt, Ty::Int], Ty::Int, "(nth_l h0 (add 12 h1))"),
    ("b_dx", &[Ty::Int], Ty::Int, "(table h0 (pairs (0 0) (1 1) (2 0) (3 -1)))"),
    ("b_dy", &[Ty::Int], Ty::Int, "(table h0 (pairs (0 -1) (1 0) (2 1) (3 0)))"),
    ("b_cell", &[Ty::LStr, Ty::Int, Ty::Int], Ty::Str,
     "(ite_s (or (or (lt h1 0) (lt h2 0)) (or (le (len_l h0) h2) (le 12 h1))) \"#\" (headc (drop (nth_l h0 h2) h1)))"),
    ("b_tcode", &[Ty::Str], Ty::Int, "(table h0 (pairs (\".\" 0) (\"#\" 1) (\"G\" 2) (\"a\" 3) (\"b\" 4) (\"x\" 12)))"),
    ("b_sgn", &[Ty::Int], Ty::Int, "(ite_i (lt 0 h0) 1 (ite_i (lt h0 0) -1 0))"),
    ("b_off", &[Ty::Int, Ty::Int], Ty::Int, "(ite_i (or (lt 12 (abs h0)) (lt 12 (abs h1))) 9999 (add (mul h0 32) h1))"),
    ("b_oa", &[Ty::Int], Ty::Int, "(div (add h0 16) 32)"),
    ("b_or", &[Ty::Int], Ty::Int, "(sub h0 (mul 32 (b_oa h0)))"),
    ("b_ex", &[Ty::LInt, Ty::Int], Ty::Int, "(add (b_x h0) (add (mul (b_oa h1) (b_dx (b_hd h0))) (mul (b_or h1) (b_dx (mod (add (b_hd h0) 1) 4)))))"),
    ("b_ey", &[Ty::LInt, Ty::Int], Ty::Int, "(add (b_y h0) (add (mul (b_oa h1) (b_dy (b_hd h0))) (mul (b_or h1) (b_dy (mod (add (b_hd h0) 1) 4)))))"),
    ("b_vw", &[Ty::LStr, Ty::LInt, Ty::Int], Ty::Int,
     "(ite_i (eq_i h2 9999) 1 (ite_i (and (lt 0 (b_view h1)) (or (lt (div (sub (b_view h1) 1) 2) (abs (b_oa h2))) (lt (div (sub (b_view h1) 1) 2) (abs (b_or h2))))) 7 (b_tcode (b_cell h0 (b_ex h1 h2) (b_ey h1 h2)))))"),
    ("b_freec", &[Ty::Int], Ty::Bool, "(and (not (eq_i h0 1)) (and (not (eq_i h0 12)) (and (not (eq_i h0 7)) (lt h0 8))))"),
    ("b_free", &[Ty::LStr, Ty::LInt, Ty::Int], Ty::Bool, "(b_freec (b_vw h0 h1 h2))"),
    ("b_ahead", &[Ty::LStr, Ty::LInt], Ty::Int, "(iter_count (lam (add v 1)) (lam (or (le 12 v) (not (b_free h0 h1 (b_off (add v 1) 0))))) 0)"),
    ("b_placed", &[Ty::LStr, Ty::LInt, Ty::Int], Ty::Bool,
     "(eq_i 1 (ite_i (or (lt h2 0) (lt 3 h2)) 1 (ite_i (eq_i (b_bcol h1 h2) 0) 1 (ite_i (and (eq_i (b_zx h1 h2) (b_x h1)) (eq_i (b_zy h1 h2) (b_y h1))) 1 0))))"),
    ("b_dir", &[Ty::LInt, Ty::Int, Ty::Int], Ty::Int,
     "(ite_i (or (lt h1 0) (lt h2 0)) 5 (ite_i (and (eq_i h1 (b_x h0)) (eq_i h2 (b_y h0))) 4 (ite_i (lt 0 (add (mul (sub h1 (b_x h0)) (b_dx (b_hd h0))) (mul (sub h2 (b_y h0)) (b_dy (b_hd h0))))) 0 (ite_i (lt 0 (add (mul (sub h1 (b_x h0)) (b_dx (mod (add (b_hd h0) 1) 4))) (mul (sub h2 (b_y h0)) (b_dy (mod (add (b_hd h0) 1) 4))))) 1 (ite_i (lt (add (mul (sub h1 (b_x h0)) (b_dx (mod (add (b_hd h0) 1) 4))) (mul (sub h2 (b_y h0)) (b_dy (mod (add (b_hd h0) 1) 4)))) 0) 3 2)))))"),
    ("b_go", &[Ty::Int], Ty::Int, "(ite_i (eq_i h0 0) 0 (ite_i (or (eq_i h0 1) (eq_i h0 2)) 2 (ite_i (eq_i h0 3) 1 6)))"),
];

/// Policy programs over h0 (terrain rows) and h1 (state): the action and a register, with the
/// repeated sub-expressions the grid policies have.
const GRID_PROGRAMS: &[&str] = &[
    "(ite_i (not (b_placed h0 h1 0)) (b_go (b_dir h1 (b_zx h1 0) (b_zy h1 0))) (ite_i (not (b_placed h0 h1 1)) (b_go (b_dir h1 (b_zx h1 1) (b_zy h1 1))) (ite_i (b_free h0 h1 (b_off 1 0)) 0 (ite_i (not (b_placed h0 h1 0)) 1 2))))",
    "(ite_i (lt 0 (b_ahead h0 h1)) (ite_i (b_free h0 h1 (b_off 1 1)) (ite_i (not (b_placed h0 h1 0)) 0 (ite_i (not (b_placed h0 h1 1)) 1 2)) (b_go (b_dir h1 (b_gx h1) (b_gy h1)))) (ite_i (not (b_placed h0 h1 0)) 3 (ite_i (not (b_placed h0 h1 1)) 1 2)))",
    "(mod (add (b_mem h1 0) (add (b_sgn (sub (b_gx h1) (b_x h1))) (ite_i (not (b_placed h0 h1 0)) 0 (ite_i (not (b_placed h0 h1 1)) 1 2)))) 16)",
    "(ite_i (and (b_free h0 h1 (b_off 1 0)) (b_free h0 h1 (b_off 1 0))) (b_go (b_dir h1 (b_gx h1) (b_gy h1))) (ite_i (b_free h0 h1 (b_off 0 1)) 1 (ite_i (b_free h0 h1 (b_off 0 -1)) 3 2)))",
];

/// The terrain (12 rows of 12).
const GRID_ROWS: &[&str] = &[
    "############", "#....#.....#", "#.a..#..G..#", "#....#.....#", "#..........#", "#.##..x..b.#",
    "#..........#", "#....##....#", "#.b..#.....#", "#....#..a..#", "#.....x....#", "############",
];

fn grid_entry(token: &str, params: &[Ty], ret: Ty, body: &str) -> Result<Entry, String> {
    Ok(Entry {
        token: token.to_string(), name: token.to_string(), provenance: "bench".to_string(), kind: Kind::Func,
        params: params.to_vec(), ret_name: ret.name().to_string(), ret: Some(ret), body_lit: prefix::parse(body).map_err(|e| format!("{token}: {e}"))?,
        body: super::lang::Node::Fail(0), seq_hole: None, compiled: false, param_defaults: vec![], natural: vec![], machine: None, uses: 0,
        status: None, weight_override: None,
    })
}

/// The grid-like library.
pub fn grid_library() -> Result<Library, String> {
    let mut lib = Library::empty();
    for (t, ps, r, b) in GRID_ENTRIES {
        lib.entries.push(grid_entry(t, ps, *r, b)?);
    }
    lib.n_base = 0;
    lib.finish();
    Ok(lib)
}

/// `n` generated states (a fixed linear congruential stream), each program evaluated on each.
pub fn grid(n: usize) -> Result<String, String> {
    let lib = grid_library()?;
    let progs: Vec<_> = GRID_PROGRAMS.iter().map(|p| prefix::parse(p).map(|l| lib.compile(&l))).collect::<Result<_, _>>()?;
    let rows = Value::list(GRID_ROWS.iter().map(|r| Value::str(r)).collect());
    let mut x: u64 = 0x2026_1102;
    let mut next = |m: u64| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((x >> 33) % m) as i64 };
    let mut out = String::new();
    let mut h: u64 = 0;
    for k in 0..n {
        let mut st = [0i64; 32];
        st[0] = 1 + next(10);
        st[1] = 1 + next(10);
        st[2] = next(4);
        st[3] = next(3);
        for c in 0..4 { st[4 + c] = next(3); st[8 + c] = 1 + next(10); st[12 + c] = 1 + next(10); }
        st[16] = 1 + next(10);
        st[17] = 1 + next(10);
        st[18] = [0, 0, 5, 7][next(4) as usize];
        st[28] = next(16);
        st[29] = next(16);
        let sx = Value::list(st.iter().map(|&v| Value::Int(v)).collect());
        for p in &progs {
            let mut env = Env::from(vec![(SYM_H[0], Some(rows.clone())), (SYM_H[1], Some(sx.clone()))]);
            let r = eval(&lib, p, &mut env, Mode::Interp);
            let code = match &r { Some(Value::Int(i)) => *i as u64, Some(Value::Bool(b)) => 100 + *b as u64, Some(_) => 200, None => 300 };
            h = h.rotate_left(7) ^ code.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if k < 64 { let _ = writeln!(out, "{k} {}", val_repr(&r)); }
        }
    }
    let _ = writeln!(out, "mix {h:016x}");
    Ok(out)
}

// ============================================================================================ M2 sequence
/// The development worlds of the M2 workload (the hand-written `worlds` and `m2_devworlds` sets; no
/// blind, hard or test world).
pub const M2_WORLDS: &[&str] = &[
    "worlds/h01_threshold", "worlds/w01_number_box", "m2_devworlds/f1_n1", "m2_devworlds/f2_n1", "m2_devworlds/f1_s1",
    "worlds/h03_three_lamps", "m2_devworlds/f3_n1", "m2_devworlds/f4_s1",
];

/// An M2 run sequence (arm `on`, seed 0, the library growing) over `worlds` from the vendored
/// starter: every row, record, solution, log, probe and the final library, with the session ids
/// (timestamps) masked.
pub fn m2(root: &str, worlds: &[&str]) -> Result<String, String> {
    use super::m2run::{cfg_for, run_sequence};
    use super::pyj::J;
    use super::store::{self, Lib};
    store::closure_reset();
    let base = Lib::load_starter(&format!("{}/starter.jsonl", fixture_dir(root)))?;
    let paths: Vec<String> = worlds.iter().map(|w| format!("/bench/{w}.py")).collect();
    let cfg = cfg_for("on", 0, true);
    let r = run_sequence(&paths, true, base, &cfg, &J::str("bench"))?;
    let mut out = String::new();
    for row in &r.rows { let _ = writeln!(out, "row {}", row.dumps_sorted()); }
    for sv in &r.solves {
        let _ = writeln!(out, "rec {}", sv.rec.dumps_sorted());
        let _ = writeln!(out, "sol {}", sv.sol.dumps_sorted());
        for l in &sv.log { let _ = writeln!(out, "log {l}"); }
        for p in &sv.probes { let _ = writeln!(out, "probe {} {} {} {:?} {:?} {:?}", p.input.py_repr(), p.result.0, p.result.1.dumps(), p.rng, p.eig, p.mi); }
        for rd in &sv.rounds { let _ = writeln!(out, "round {}", rd.dumps_sorted()); }
        let _ = writeln!(out, "rng {} {} found {}", sv.rng_after_pool, sv.rng_end, sv.found.dumps_sorted());
    }
    if let Some(l) = &r.lib { let _ = writeln!(out, "lib {}", l.snapshot()?.dumps_sorted()); }
    // the session ids carry the clock: masked wherever they appear
    let mut sids: Vec<String> = r.solves.iter().filter_map(|s| s.rec.get("session").and_then(J::as_str).map(str::to_string)).collect();
    sids.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for s in sids { out = out.replace(&s, "<session>"); }
    Ok(out)
}

/// sha256 of a workload's text.
pub fn digest(s: &str) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// The benchmark's outputs pinned to the hashes recorded on main (7cbf570e) before any speed
/// change: a speed change must leave every one of them unchanged.
#[cfg(test)]
mod tests {
    use super::*;

    use super::super::interp::with_memo_off;

    const ROOT: &str = env!("CARGO_MANIFEST_DIR");
    const ROUNDS_SHA: &str = "8d907847c32d5ad656d4df7afebcbab94041c09e9de06ce0f4404b80ae80b7bb";

    /// A token spy installed inside an open memo scope sees every nested token call: the second
    /// call of a costly entry with the same arguments is evaluated again, not served from the memo.
    #[test]
    fn spy_inside_an_open_scope_records_nested_calls() {
        use super::super::interp::{with_token_spy, MemoScope};
        // h_big is interpreted (a table is not compilable), costly, and calls l_small twice
        let mut lib = Library::empty();
        lib.entries.push(grid_entry("l_small", &[Ty::Int], Ty::Int, "(add h0 1)").unwrap());
        lib.entries.push(grid_entry("h_big", &[Ty::Int], Ty::Int,
            "(add (table h0 (pairs (0 5) (1 6))) (add (l_small h0) (add (l_small (add h0 1)) (mul (add h0 2) (add (add h0 3) (add (add h0 4) (add h0 5)))))))").unwrap());
        lib.finish();
        let (small, big) = (lib.by_token["l_small"], lib.by_token["h_big"] as usize);
        assert!(lib.heavy[big] && !lib.entries[big].compiled, "h_big must be an interpreted memo entry for this test");
        let p = lib.compile(&prefix::parse("(add (h_big 1) (h_big 1))").unwrap());
        let _scope = MemoScope::open(&lib);
        let (r, calls) = with_token_spy(small, || eval(&lib, &p, &mut Env::new(), Mode::Interp));
        assert!(r.is_some());
        assert_eq!(calls.len(), 4, "both h_big calls reach l_small twice each");
    }

    #[test]
    fn interp_outputs_unchanged() {
        assert_eq!(digest(&interp(ROOT, 2).unwrap()), "e4fa7f5710401bfd24a6d6ac858a2b008ea8509cac55f98cc34a3a3cd88bd0ef");
    }

    #[test]
    fn grid_outputs_unchanged() {
        assert_eq!(digest(&grid(20000).unwrap()), "786f54ab7b14f1b28cdb689c65c671510c2046f45b0252f79220303c4931d534");
    }

    /// The entry-call memo changes no value: the grid programs (repeated entry calls with shared
    /// arguments) give the same outputs with the memo off (a token spy installed turns it off).
    #[test]
    fn grid_outputs_equal_with_the_memo_off() {
        let off = with_memo_off(|| grid(3000).unwrap());
        assert_eq!(off, grid(3000).unwrap());
    }

    /// The stored search rounds with the memo off give the pinned outputs too (the bank's memo
    /// scope is the one that changes their time).
    #[test]
    fn search_round_outputs_equal_with_the_memo_off() {
        assert_eq!(digest(&with_memo_off(|| rounds(ROOT).unwrap())), ROUNDS_SHA);
    }

    /// The M2 sequence over all 8 development worlds, memo on and memo off, against the hash
    /// recorded at 7cbf570e on this platform family (development machine; slow: about 10 CPU
    /// minutes, run with --ignored).
        #[test]
    #[ignore]
    fn m2_all_dev_worlds_equal_with_the_memo_on_and_off() {
        let on = digest(&m2(ROOT, M2_WORLDS).unwrap());
        let off = digest(&with_memo_off(|| m2(ROOT, M2_WORLDS).unwrap()));
        assert_eq!(on, off);
        if cfg!(target_os = "macos") { assert_eq!(on, "c5a08a3a7ec648b33a301d28901392fd40664c9de310371220a4abd5a56401d2"); }
    }

    #[test]
    fn search_round_outputs_unchanged() {
        assert_eq!(digest(&rounds(ROOT).unwrap()), ROUNDS_SHA);
    }

        #[test]
    fn m2_sequence_outputs_unchanged() {
        assert_eq!(digest(&m2(ROOT, &["worlds/w01_number_box"]).unwrap()), "1942d8241ed9dceb5822f0292f89a2a1574f144653a8e1f7d5c961bd86c6eac5");
    }
}
