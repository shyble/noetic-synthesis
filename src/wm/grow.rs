//! Growing the world model during the run: widening, deepening and new vocabulary rows,
//! each carrying the trained weights over.
//!
//! **Widening** by an integer factor k, Net2Net-style: every hidden axis (the residual streams of
//! width d, the value encoder's 2d, the feed-forward and predictor hidden layers) becomes k
//! concatenated copies of itself. A weight's columns on a widened axis are copied k times; its rows on
//! a widened axis are split among the k copies by random fractions that sum to 1 per entry, so the
//! products are the old ones exactly while the copies' weights differ (their gradients differ, which
//! breaks the symmetry). A layer norm sees k copies of the same vector, with the old mean and
//! variance, and its scale and bias are copied; attention keeps the head width and takes k times the
//! heads (head j a copy of head j mod H), so every score is the old one. Every embedding of the
//! widened model is its old embedding repeated k times, and every cosine loss is unchanged. The
//! variance hinge is unchanged; the covariance term rises, since the copies are correlated, and
//! pushes them apart.
//!
//! **Deepening** appends blocks after the last one, before the final norm, with the attention output
//! and the second feed-forward layer (weight and bias) zero: a new block adds zero to the residual
//! stream, so the function is unchanged until it trains.
//!
//! **New vocabulary rows** (a later build's tokens) are drawn as at initialisation; the old rows are
//! kept.
//!
//! The fractions and the fresh vars come from one seed, so the online vars and the EMA target grow
//! alike.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::model::{init_vars, Dims, HOLES, PRED_IN};
use super::value::VAL_DIM;
use crate::nn::VarMap;
use crate::tensor::{default_device, Tensor};

/// A stage of the growing run: at `rows` training rows seen, the width × `width`, `prog_layers` and
/// `set_layers` more blocks.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Stage {
    pub rows: u64,
    pub width: usize,
    pub prog_layers: usize,
    pub set_layers: usize,
}

/// The default stages: about 100k, 1M and 10M rows; width ×2 at the first two, one more block in each
/// encoder at each, two more program blocks at the third.
pub fn default_stages() -> Vec<Stage> {
    vec![
        Stage { rows: 100_000, width: 2, prog_layers: 1, set_layers: 1 },
        Stage { rows: 1_000_000, width: 2, prog_layers: 1, set_layers: 1 },
        Stage { rows: 10_000_000, width: 1, prog_layers: 2, set_layers: 1 },
    ]
}

/// The dims after stage `s`.
pub fn grown(d: &Dims, s: &Stage) -> Dims {
    let k = s.width.max(1);
    Dims { d: d.d * k, heads: d.heads * k, ffn: d.ffn * k, pred_hidden: d.pred_hidden * k, set_layers: d.set_layers + s.set_layers, prog_layers: d.prog_layers + s.prog_layers, ..*d }
}

/// A segment of a weight's axis: kept as it is, or a hidden axis that is widened.
#[derive(Clone, Copy, Debug)]
enum Seg {
    Fixed(usize),
    Wide(usize),
}

fn total(s: &[Seg]) -> usize {
    s.iter().map(|x| match x { Seg::Fixed(n) | Seg::Wide(n) => *n }).sum()
}

/// The (rows, columns) segments of var `name` (shape `[1, rows, cols]`) under `d`.
fn layout(name: &str, rows: usize, d: &Dims) -> (Vec<Seg>, Vec<Seg>) {
    use Seg::{Fixed, Wide};
    let leaf = name.rsplit('.').next().unwrap();
    let w = d.d;
    let bias = |n: usize| (vec![Fixed(1)], vec![Wide(n)]);
    match (name, leaf) {
        ("enc.val.l1", _) => (vec![Fixed(VAL_DIM)], vec![Wide(2 * w)]),
        ("enc.val.l1_b", _) => bias(2 * w),
        ("enc.val.l2", _) => (vec![Wide(2 * w)], vec![Wide(w)]),
        ("enc.set.in", _) => (vec![Wide(w); HOLES + 1].into_iter().chain([Fixed(HOLES)]).collect(), vec![Wide(w)]),
        ("enc.prog.tok" | "enc.prog.dep" | "enc.prog.pos", _) => (vec![Fixed(rows)], vec![Wide(w)]),
        (_, "f1") => (vec![Wide(w)], vec![Wide(d.ffn)]),
        (_, "f1_b") => bias(d.ffn),
        (_, "f2") => (vec![Wide(d.ffn)], vec![Wide(w)]),
        (n, "l1") if n.starts_with("pred.") => {
            let k = PRED_IN.iter().find(|p| n == format!("pred.{}.l1", p.0)).expect("a predictor").1;
            (vec![Wide(w); k], vec![Wide(d.pred_hidden)])
        }
        (n, "l1_b") if n.starts_with("pred.") => bias(d.pred_hidden),
        (n, "l2") if n.starts_with("pred.") => (vec![Wide(d.pred_hidden)], vec![Wide(w)]),
        // the d → d maps (attention, injection, the encoders' output projections)
        (_, "wq" | "wk" | "wv" | "wo" | "inj" | "out") => (vec![Wide(w)], vec![Wide(w)]),
        // biases of width d and the layer norms' scales and biases
        _ if rows == 1 => bias(w),
        _ => panic!("no growth layout for var {name:?}"),
    }
}

/// Fractions k per entry that sum to 1, each between 1/(3k) and 3/k.
fn fractions(r: &mut ChaCha8Rng, k: usize) -> Vec<f32> {
    let u: Vec<f32> = (0..k).map(|_| r.gen_range(0.5f32..1.5)).collect();
    let s: f32 = u.iter().sum();
    u.into_iter().map(|x| x / s).collect()
}

/// `w` (`rows × cols`, row-major) widened by `k` under the segments.
fn widen(w: &[f32], rows: &[Seg], cols: &[Seg], k: usize, r: &mut ChaCha8Rng) -> (Vec<f32>, usize, usize) {
    let (nr, nc) = (total(rows), total(cols));
    assert_eq!(w.len(), nr * nc);
    // new column j' reads old column cmap[j']
    let mut cmap = Vec::new();
    let mut base = 0;
    for s in cols {
        match *s {
            Seg::Fixed(n) => cmap.extend(base..base + n),
            Seg::Wide(n) => (0..k).for_each(|_| cmap.extend(base..base + n)),
        }
        base += match *s { Seg::Fixed(n) | Seg::Wide(n) => n };
    }
    let mut out = Vec::with_capacity(nr * k * cmap.len());
    let mut base = 0;
    let mut new_rows = 0;
    for s in rows {
        match *s {
            Seg::Fixed(n) => {
                for i in base..base + n {
                    out.extend(cmap.iter().map(|&j| w[i * nc + j]));
                }
                new_rows += n;
                base += n;
            }
            Seg::Wide(n) => {
                // fractions per (old row, new column), one per copy of the row; copy c's rows come c-th
                let m = cmap.len();
                let at = out.len();
                out.resize(at + k * n * m, 0.0);
                for i in 0..n {
                    for (jj, &j) in cmap.iter().enumerate() {
                        let x = w[(base + i) * nc + j];
                        for (c, f) in fractions(r, k).into_iter().enumerate() {
                            out[at + (c * n + i) * m + jj] = x * f;
                        }
                    }
                }
                new_rows += n * k;
                base += n;
            }
        }
    }
    (out, new_rows, cmap.len())
}

fn name_seed(seed: u64, name: &str) -> u64 {
    name.bytes().fold(seed ^ 0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// The vars of `old` (under `from`) grown to `to`: widened by `to.d / from.d`, with the new blocks
/// as identities and new vocabulary rows fresh. `only` keeps the vars whose names start with it (the
/// EMA target's `enc.`). Every fraction and fresh var comes from `seed`.
pub fn grow(old: &VarMap, from: &Dims, to: &Dims, seed: u64, only: &str) -> VarMap {
    assert!(to.d % from.d == 0 && to.heads * from.d == from.heads * to.d, "widening is by an integer factor, with the head width kept");
    let k = to.d / from.d;
    assert!(to.ffn == from.ffn * k && to.pred_hidden == from.pred_hidden * k && to.vocab >= from.vocab && to.max_t == from.max_t);
    let fresh = init_vars(to, seed);
    let mut out = VarMap::new();
    for (name, f) in fresh.iter().filter(|(n, _)| n.starts_with(only)) {
        let t = match old.get(name) {
            Some(o) => {
                let sh = o.shape();
                let (rs, cs) = layout(name, sh[1], from);
                let mut r = ChaCha8Rng::seed_from_u64(name_seed(seed, name));
                let (mut w, nr, nc) = widen(&o.to_vec(), &rs, &cs, k, &mut r);
                let want = f.shape();
                if name == "enc.prog.tok" && want[1] > nr {
                    // new vocabulary rows, as initialised
                    let fv = f.to_vec();
                    w.extend_from_slice(&fv[nr * nc..]);
                }
                assert_eq!([1, w.len() / nc, nc], [want[0], want[1], want[2]], "var {name}");
                Tensor::from_data(w, want.to_vec()).to(default_device())
            }
            None => {
                // a new block: the identity
                let leaf = name.rsplit('.').next().unwrap();
                if matches!(leaf, "wo" | "f2" | "f2_b") { f.zeros_like() } else { f.clone() }
            }
        };
        out.insert(name, t).unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wm::model::{encoder_vars, prog_enc, ProgBatch};
    use crate::wm::tasks::{task1, task2, task3, Node2, Pair, Prog, Row1, Row2, Row3};
    use crate::wm::tokens::{Vocab, MASK};
    use crate::wm::value::Val;

    fn prog(v: &Vocab, src: &str) -> (Prog, std::collections::HashMap<String, u16>) {
        let t = v.tokens(src).unwrap();
        (crate::wm::stream::prog_of(v, &t), t.pos)
    }

    /// Widening and deepening keep every task's loss and the embeddings (repeated k times); new
    /// vocabulary rows leave the old tokens' embeddings alone.
    #[test]
    fn growth_preserves_the_function() {
        let srcs = ["(add h0 h1)", "(mul h0 (add h1 3))", "(sum_l (map_l (lam (add v 1)) h0))"];
        let v = Vocab::build(&srcs);
        let from = Dims { d: 16, heads: 2, set_layers: 1, prog_layers: 2, ffn: 64, pred_hidden: 32, max_t: 24, vocab: v.len() };
        let mut vars = init_vars(&from, 3);
        // trained-looking vars: no zero biases or unit norms
        let names: Vec<String> = vars.names().to_vec();
        let mut r = ChaCha8Rng::seed_from_u64(9);
        for n in &names {
            let t = vars.var(n);
            let x: Vec<f32> = t.to_vec().iter().map(|a| a + r.gen_range(-0.2f32..0.2)).collect();
            vars.set(n, Tensor::from_data(x, t.shape().to_vec()).to(default_device())).unwrap();
        }
        let target = encoder_vars(&vars);
        let ints = |a: &[i64]| a.iter().map(|&x| Val::Int(x)).collect::<Vec<_>>();
        let pairs: Vec<Pair> = (0..5).map(|i| (ints(&[i, 2 * i - 3]), Val::Int(3 * i - 3))).collect();
        let r1: Vec<Row1> = (0..4).map(|i| Row1 { class: 0, shown: pairs[i..i + 2].to_vec(), hidden: pairs[(i + 2) % 5..(i + 2) % 5 + 1].to_vec() }).collect();
        let table: Vec<Prog> = srcs.iter().map(|s| prog(&v, s).0).collect();
        let pos = prog(&v, srcs[1]).1;
        let r2: Vec<Row2> = (0..4).map(|i| Row2 { class: 1, input: ints(&[i, i + 1]), nodes: vec![Node2 { pos: pos[""], root: true, vals: ints(&[i * (i + 4)]) }, Node2 { pos: pos["2"], root: false, vals: ints(&[i + 4]) }] }).collect();
        let (masked, mpos) = prog(&v, &format!("(mul h0 {MASK})"));
        let r3: Vec<Row3> = (0..4).map(|_| Row3 { class: 1, mask_pos: mpos["2"], masked: masked.clone(), target: prog(&v, "(add h1 3)").0, behaviour: pairs.clone() }).collect();
        let losses = |vars: &VarMap, target: &VarMap, d: &Dims| -> [Vec<f64>; 3] {
            let mut rr = ChaCha8Rng::seed_from_u64(1);
            [task1(vars, target, d, &r1.iter().collect::<Vec<_>>()).per_row, task2(vars, target, d, &table, &r2.iter().collect::<Vec<_>>(), 2, &mut rr).per_row, task3(vars, target, d, &r3.iter().collect::<Vec<_>>()).per_row]
        };
        let before = losses(&vars, &target, &from);
        let to = Dims { vocab: v.len() + 3, ..grown(&from, &Stage { rows: 0, width: 2, prog_layers: 1, set_layers: 1 }) };
        let (gv, gt) = (grow(&vars, &from, &to, 17, ""), grow(&target, &from, &to, 17, "enc."));
        assert_eq!(gt.names(), encoder_vars(&gv).names());
        let after = losses(&gv, &gt, &to);
        for k in 0..3 {
            for (a, b) in before[k].iter().zip(&after[k]) {
                assert!((a - b).abs() < 1e-4, "task {}: {a} -> {b}", k + 1);
            }
        }
        // the pooled program embedding is the old one, twice
        let t = v.tokens(srcs[2]).unwrap();
        let pb = ProgBatch::new(&[(&t.ids, &t.depth)]);
        let (e0, e1) = (prog_enc(&vars, &from, &pb, None).1.to_vec(), prog_enc(&gv, &to, &pb, None).1.to_vec());
        for j in 0..16 {
            assert!((e0[j] - e1[j]).abs() < 1e-4 && (e0[j] - e1[16 + j]).abs() < 1e-4);
        }
        // the copies' weights differ, and a new block's output projection is zero
        let wq = gv.var("enc.prog.l0.att.wq").to_vec();
        assert!((0..32).any(|j| (wq[j] - wq[16 * 32 + j]).abs() > 1e-6));
        assert!(gv.var("enc.prog.l2.att.wo").to_vec().iter().all(|x| *x == 0.0));
        assert_eq!(gv.var("enc.prog.tok").shape(), &[1, v.len() + 3, 32]);
    }
}
