//! Pure symbolic program synthesis from input-output examples (zero ML dependencies).
//!
//! Runs the behaviour-deduplicated enumeration bank, unification/constant filling, and MDL
//! posterior scoring over the base primitives (with an empty library), then verifies the
//! discovered program on an unseen input.
//!
//! Run:
//!   cargo run --release --example pure_search

use noetic_synthesis::disc::bank::{Bud, Lang};
use noetic_synthesis::disc::driver::show;
use noetic_synthesis::disc::prefix;
use noetic_synthesis::disc::search::{search_all, sym_name_of, Round, World};
use noetic_synthesis::{eval, Env, Library, Lit, Mode, Value};

fn synth_affine() -> (String, Value) {
    let lib = Library::empty();
    let lang = Lang::poc(&lib);

    // Observations of f(x) = 3*x + 2
    let obs = vec![
        (Lit::Int(0), Lit::Int(2)),
        (Lit::Int(1), Lit::Int(5)),
        (Lit::Int(2), Lit::Int(8)),
        (Lit::Int(4), Lit::Int(14)),
        (Lit::Int(-1), Lit::Int(-1)),
    ];
    let world = World {
        obs,
        pool: vec![Lit::Int(10), Lit::Int(-3), Lit::Int(7)],
        brief: "affine function of one integer".into(),
        noise_cue: false,
        brief_nums: vec![],
        str_multi_vocab: false,
        schema_acts: vec![],
        schema_is_list: false,
        schema_is_seq: false,
        m2: false,
    };

    let mut rd = Round { lang: &lang, log: vec![], ill_typed: 0, levels: vec![] };
    let mut bud = Bud::new(Some(250_000));
    let out = search_all(&mut rd, &world, &mut bud, &[], false, None, None);

    let best = out.hyps.first().expect("expected at least one consistent hypothesis");
    let expr_lit = best.expr.to_lit(&lib);
    let expr_text = prefix::to_prefix(&expr_lit).unwrap_or_else(|_| show(&expr_lit));

    // Verify exact execution on an unseen input x = 10 -> 32
    let compiled = lib.compile(&expr_lit);
    let mut env = Env::from(vec![(sym_name_of("x"), Some(Value::Int(10)))]);
    let val = eval(&lib, &compiled, &mut env, Mode::Interp).expect("evaluate synthesized program");
    (expr_text, val)
}

fn main() {
    let (expr, val) = synth_affine();
    println!("Synthesized program: {expr}");
    println!("Verified on unseen input x = 10 -> {val:?}");

    // Also demonstrate direct prefix parsing & execution
    let lib = Library::empty();
    let ast = prefix::parse("(map_l (lam (add (mul v 2) 1)) h0)").expect("parse prefix program");
    let node = lib.compile(&ast);
    let mut env = Env::from(vec![(
        sym_name_of("h0"),
        Some(Value::list(vec![Value::Int(1), Value::Int(2), Value::Int(3)])),
    )]);
    let res = eval(&lib, &node, &mut env, Mode::Interp).expect("eval list transform");
    println!("Direct prefix eval on [1, 2, 3] -> {res:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_and_verifies_affine_function() {
        let (expr, val) = synth_affine();
        assert_eq!(val.as_int(), Some(32), "program {expr} should evaluate to 32 at x=10");
    }
}
