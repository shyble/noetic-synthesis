//! Step 0 of phase 4: the trace and pool export for the program-embedding track
//! (the design notes in this repository). Behind a switch that is off by default: when a sink is
//! open (`open(path)`, or the environment variable `NOETIC_DISC_TRACE=<path>` read once by the
//! drivers), the function-shape search writes every value its bank admits or merges in each round
//! (expression, cost level, bits, type, values on the shown examples, observational-equivalence
//! class) and the drivers write the final programs of each solve. Writing reads the bank only; no
//! search decision reads the sink, so records are identical with the switch on and off.

use std::cell::RefCell;
use std::io::Write;

use super::lang::Ty;
use super::lit::Lit;
use super::value::Value;

pub const MAGIC: &[u8; 4] = b"NDTR";
pub const VERSION: u32 = 1;

const T_ROUND: u8 = 1;
const T_VALUE: u8 = 2;
const T_FINAL: u8 = 3;

struct Sink {
    w: std::io::BufWriter<std::fs::File>,
    round: u32,
    world: String,
}

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

/// Open the trace file (truncating it) and write the header.
pub fn open(path: &str) -> std::io::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    SINK.with(|s| *s.borrow_mut() = Some(Sink { w, round: 0, world: String::new() }));
    Ok(())
}

/// Open the sink named by `NOETIC_DISC_TRACE`, if set.
pub fn open_from_env() -> std::io::Result<bool> {
    match std::env::var("NOETIC_DISC_TRACE") {
        Ok(p) if !p.is_empty() => open(&p).map(|_| true),
        _ => Ok(false),
    }
}

pub fn close() {
    SINK.with(|s| if let Some(mut k) = s.borrow_mut().take() { let _ = k.w.flush(); });
}

pub fn current_world() -> String { SINK.with(|s| s.borrow().as_ref().map_or(String::new(), |k| k.world.clone())) }

pub fn active() -> bool { SINK.with(|s| s.borrow().is_some()) }

/// The world the following rounds belong to (a solve).
pub fn set_world(world: &str) {
    SINK.with(|s| if let Some(k) = s.borrow_mut().as_mut() { k.world = world.to_string(); k.round = 0; });
}

fn put_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u32).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}

fn emit(buf: &[u8]) {
    SINK.with(|s| if let Some(k) = s.borrow_mut().as_mut() { k.w.write_all(buf).expect("trace write"); });
}

/// A round header: the shown examples (observed inputs, as Python reprs) and the context count.
pub fn round(ins: &[Lit], nobs: usize) {
    if !active() { return; }
    let (world, r) = SINK.with(|s| { let mut b = s.borrow_mut(); let k = b.as_mut().unwrap(); k.round += 1; (k.world.clone(), k.round) });
    let mut b = vec![T_ROUND];
    put_str(&mut b, &world);
    b.extend_from_slice(&r.to_le_bytes());
    b.extend_from_slice(&(nobs as u32).to_le_bytes());
    b.extend_from_slice(&(ins.len() as u32).to_le_bytes());
    for x in &ins[..nobs.min(ins.len())] {
        put_str(&mut b, &x.py_repr());
    }
    emit(&b);
}

fn ty_code(t: Ty) -> u8 {
    match t { Ty::Int => 0, Ty::Bool => 1, Ty::Str => 2, Ty::LInt => 3, Ty::LStr => 4 }
}

/// One bank value: `rep` is true for a value the bank admits (its own class) and false for a
/// program merged into an existing class (observationally equivalent on every context).
#[allow(clippy::too_many_arguments)]
pub fn value(t: Ty, cost: i64, bits: f64, class: usize, rep: bool, expr: &Lit, shown: Option<&[Option<Value>]>) {
    let mut b = vec![T_VALUE, ty_code(t), rep as u8];
    b.extend_from_slice(&(cost as i32).to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b.extend_from_slice(&(class as u32).to_le_bytes());
    put_str(&mut b, &expr.py_repr());
    if rep {
        let sv = shown.unwrap_or(&[]);
        b.extend_from_slice(&(sv.len() as u32).to_le_bytes());
        for v in sv {
            put_str(&mut b, &v.as_ref().map_or("None".to_string(), |v| v.to_lit().py_repr()));
        }
    }
    emit(&b);
}

/// The final programs of one solve: `verified`, the tier, and every program in the answer's
/// hypothesis set (expression, bits, posterior weight, shape) in rank order.
pub fn final_programs(world: &str, verified: bool, tier: &str, progs: &[(Lit, f64, f64, &str)]) {
    if !active() { return; }
    let mut b = vec![T_FINAL];
    put_str(&mut b, world);
    b.push(verified as u8);
    put_str(&mut b, tier);
    b.extend_from_slice(&(progs.len() as u32).to_le_bytes());
    for (e, bits, w, shape) in progs {
        put_str(&mut b, &e.py_repr());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(&w.to_le_bytes());
        put_str(&mut b, shape);
    }
    emit(&b);
}

// ------------------------------------------------------------------ reader (tests and tools)
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Round { world: String, round: u32, nobs: u32, n_ctx: u32, shown: Vec<String> },
    Value { ty: u8, rep: bool, cost: i32, bits: f64, class: u32, expr: String, shown: Vec<String> },
    Final { world: String, verified: bool, tier: String, progs: Vec<(String, f64, f64, String)> },
}

pub fn read(path: &str) -> Result<Vec<Item>, String> {
    let d = std::fs::read(path).map_err(|e| e.to_string())?;
    if d.len() < 8 || &d[..4] != MAGIC { return Err("not a trace file".into()); }
    let mut i = 8;
    let u32_ = |d: &[u8], i: &mut usize| { let v = u32::from_le_bytes(d[*i..*i + 4].try_into().unwrap()); *i += 4; v };
    let f64_ = |d: &[u8], i: &mut usize| { let v = f64::from_le_bytes(d[*i..*i + 8].try_into().unwrap()); *i += 8; v };
    let s_ = |d: &[u8], i: &mut usize| { let n = u32::from_le_bytes(d[*i..*i + 4].try_into().unwrap()) as usize; *i += 4; let s = String::from_utf8(d[*i..*i + n].to_vec()).unwrap(); *i += n; s };
    let mut out = Vec::new();
    while i < d.len() {
        let tag = d[i];
        i += 1;
        match tag {
            T_ROUND => {
                let world = s_(&d, &mut i);
                let (round, nobs, n_ctx) = (u32_(&d, &mut i), u32_(&d, &mut i), u32_(&d, &mut i));
                let shown = (0..nobs).map(|_| s_(&d, &mut i)).collect();
                out.push(Item::Round { world, round, nobs, n_ctx, shown });
            }
            T_VALUE => {
                let (ty, rep) = (d[i], d[i + 1] != 0);
                i += 2;
                let cost = u32_(&d, &mut i) as i32;
                let bits = f64_(&d, &mut i);
                let class = u32_(&d, &mut i);
                let expr = s_(&d, &mut i);
                let shown = if rep { let n = u32_(&d, &mut i); (0..n).map(|_| s_(&d, &mut i)).collect() } else { vec![] };
                out.push(Item::Value { ty, rep, cost, bits, class, expr, shown });
            }
            T_FINAL => {
                let world = s_(&d, &mut i);
                let verified = d[i] != 0;
                i += 1;
                let tier = s_(&d, &mut i);
                let n = u32_(&d, &mut i);
                let progs = (0..n).map(|_| { let e = s_(&d, &mut i); let b = f64_(&d, &mut i); let w = f64_(&d, &mut i); let s = s_(&d, &mut i); (e, b, w, s) }).collect();
                out.push(Item::Final { world, verified, tier, progs });
            }
            t => return Err(format!("bad tag {t} at {}", i - 1)),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_round_trip() {
        let p = std::env::temp_dir().join(format!("ndtr_test_{}.ndtr", std::process::id()));
        let p = p.to_str().unwrap().to_string();
        assert!(!active());
        open(&p).unwrap();
        set_world("w");
        round(&[Lit::Str("ab".into()), Lit::Int(3)], 1);
        let e = Lit::parse("('len_s', ('var', 'x'))").unwrap();
        value(Ty::Int, 5, 2.5, 0, true, &e, Some(&[Some(Value::Int(2))]));
        value(Ty::Int, 7, 3.5, 0, false, &e, None);
        final_programs("w", false, "provisional", &[(e.clone(), 2.5, 0.9, "func")]);
        close();
        let items = read(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(items.len(), 4);
        assert_eq!(items[0], Item::Round { world: "w".into(), round: 1, nobs: 1, n_ctx: 2, shown: vec!["'ab'".into()] });
        assert_eq!(items[1], Item::Value { ty: 0, rep: true, cost: 5, bits: 2.5, class: 0, expr: e.py_repr(), shown: vec!["2".into()] });
        assert!(matches!(&items[2], Item::Value { rep: false, cost: 7, .. }));
        assert!(matches!(&items[3], Item::Final { verified: false, .. }));
    }
}
