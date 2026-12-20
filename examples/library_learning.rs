//! Interactive world probing, verification, and library growth (pure symbolic core).
//!
//! Solves a synthetic benchmark world from the built-in registry using expected-information-gain
//! probing, MDL hypothesis scoring, and hidden-test verification.
//!
//! Run:
//!   cargo run --release --example library_learning

use noetic_synthesis::disc::m2::Cfg;
use noetic_synthesis::disc::m2run::solve;
use noetic_synthesis::disc::store::Lib;

fn starter_path() -> String {
    format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR"))
}

fn solve_world(world_id: &str) -> (i64, i64, String) {
    let lib = Lib::load_starter(&starter_path()).expect("load starter library");
    let mut cfg = Cfg::default();
    cfg.seed = 42;
    cfg.live = true;
    let solved = solve(world_id, Some(&lib), &cfg, world_id).expect("solve world");
    let correct = solved.rec.get("correct").and_then(|v| v.as_i64()).unwrap_or(0);
    let n_tests = solved.rec.get("n_tests").and_then(|v| v.as_i64()).unwrap_or(0);
    let theory = solved
        .rec
        .get("theory")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    (correct, n_tests, theory)
}

fn main() {
    let world_id = "worlds/w01_number_box";
    let (correct, n_tests, theory) = solve_world(world_id);
    println!("World:   {world_id}");
    println!("Score:   {correct}/{n_tests} hidden tests passed");
    println!("Program: {theory}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_number_box_world_from_probes() {
        let (correct, n_tests, theory) = solve_world("worlds/w01_number_box");
        assert!(n_tests > 0, "expected hidden tests");
        assert_eq!(correct, n_tests, "expected all hidden tests to pass (got {correct}/{n_tests}: {theory})");
    }
}
