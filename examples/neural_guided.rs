//! Transformer-guided synthesis world model (requires `--features neural`).
//!
//! Builds a small synthetic store of typed programs and executions, trains a compact
//! joint-embedding (JE) transformer encoder with an EMA target on `noetic-tensor`, and verifies
//! deterministic training on the reference CPU.
//!
//! Run:
//!   cargo run --release --features neural --example neural_guided

use std::path::PathBuf;

use noetic_synthesis::wm::build::{build, Config as BuildConfig};
use noetic_synthesis::wm::model::Dims;
use noetic_synthesis::wm::train::{run, Config as TrainConfig, Data};

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn starter_path() -> String {
    format!("{}/tests/fixtures/disc/starter.jsonl", env!("CARGO_MANIFEST_DIR"))
}

fn train_tiny_je_world_model(tag: &str) -> (u64, usize, f64) {
    let root = std::env::temp_dir().join(format!("noetic_synth_neural_ex_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _guard = Cleanup(root.clone());

    let data_dir = root.join("data/b0");
    let mut bcfg = BuildConfig::new(&starter_path(), data_dir.to_str().unwrap());
    bcfg.exec_target = 2_000;
    bcfg.t1_sets = 2;
    bcfg.gen_seed = 7;
    build(&bcfg).expect("build synthetic program store");

    let mut cfg = TrainConfig::dev();
    cfg.dims = Dims {
        d: 16,
        heads: 2,
        set_layers: 1,
        prog_layers: 1,
        ffn: 64,
        pred_hidden: 32,
        max_t: 160,
        vocab: 0,
    };
    cfg.seed = 11;
    cfg.batch1 = 8;
    cfg.batch2 = 8;
    cfg.batch3 = 8;
    cfg.buffer = 128;
    cfg.eval_rows = 16;
    cfg.stages = vec![];
    cfg.max_steps = 8;
    cfg.minutes = 5.0;
    cfg.eval_minutes = 60.0;
    cfg.ckpt_minutes = 60.0;
    cfg.watch_minutes = 0.0;

    let data = Data {
        builds: vec![data_dir],
        watch: None,
        from: None,
        ..Data::default()
    };
    let out_dir = root.join("run");
    let state = run(cfg, &data, &out_dir, false).expect("train tiny JE encoder");
    let last_eval = state.evals.last().expect("at least one eval reading");
    (state.steps, state.dims.vocab, last_eval.train.t1)
}

fn main() {
    let (steps, vocab, t1_loss) = train_tiny_je_world_model("main");
    println!("Engine:  {}", noetic_synthesis::engine_info::Engine::this_build().line());
    println!("Trained: {steps} steps, vocab = {vocab} tokens, task-1 train loss = {t1_loss:.4}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_je_world_model_trains_deterministically() {
        let (steps1, vocab1, loss1) = train_tiny_je_world_model("t1");
        let (steps2, vocab2, loss2) = train_tiny_je_world_model("t2");
        assert_eq!((steps1, steps2, vocab1), (8, 8, vocab2));
        assert!(vocab1 > 0 && loss1.is_finite());
        assert_eq!(loss1.to_bits(), loss2.to_bits(), "reference CPU training should be bit-identical");
    }
}
