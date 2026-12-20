# noetic-synthesis

**Execution-verified typed program synthesis with library learning and optional transformer-guided neural proposals.**

`noetic-synthesis` is a Rust library built around one rule — **weights propose, programs decide**:

- **Pure symbolic program search (`disc`, default build — zero ML dependencies).** A typed functional language (`int`, `bool`, `str`, `list<int>`, `list<str>`), deterministic interpreter, MDL description-length cost model, behaviour-deduplicated enumeration bank, unification and constant filling, Bayesian posterior scoring, expected-information-gain (EIG) probing, and a growing library with provisional admission, promotion, and anti-unification abstraction.
- **Transformer-guided neural synthesis (`wm`, `--features neural`, built on [`noetic-tensor`](https://github.com/shyble/noetic-tensor)).** A joint-embedding (JE) transformer encoder with an EMA target over examples, programs, and execution states; composition and decomposition predictors; a grammar-constrained autoregressive decoder with constant filling; an assembly beam over training parts; bank part scoring; a stepwise pointer policy with imitation and RL post-training; and one-step lookahead. Neural outputs only add and order candidates — exact execution and verification decide every outcome and compute every RL reward.
- **Pluggable language interface (`language::Language`).** Implement parse, size, canonicalization, tree tokenization with depths, and execution to plug in custom DSLs.

## Quick start

Pure symbolic synthesis (CPU only, no tensor engine required):

```sh
cargo run --release --example pure_search
cargo run --release --example library_learning
cargo run --release --example custom_dsl
```

Transformer-guided synthesis (enables `noetic-tensor`; add `metal` on macOS or `cuda` for NVIDIA GPUs):

```sh
cargo run --release --features neural --example neural_guided
```

## Features

| Feature | What it enables |
|---|---|
| *(default)* | Pure symbolic program search, library learning, synthetic benchmark worlds, `Language` trait, and dataset generation (`wm::{read, exec, gen, build, given}`) |
| `neural` | Transformer-guided world model (`noetic-tensor` JE encoder, EMA target, grammar-constrained decoder, assembly beam, bank part scoring, stepwise policy & RL, lookahead) and `language::DiscLang` |
| `metal` | `neural` + Apple Metal GPU backend (`noetic-tensor/metal`, macOS) |
| `cuda` | `neural` + NVIDIA CUDA GPU backend (`noetic-tensor/cuda`) |
| `cov` | Optional per-path hit-count instrumentation in `disc` (zero cost when off) |

## Module layout

- `disc`: typed AST (`lang`, `lit`, `value`), interpreter (`interp`, `prefix`), MDL pricing (`role`), enumeration & search (`bank`, `search`, `driver`, `m2`, `m2run`, `percept`), library & abstraction (`library`, `store`, `provisional`, `abstraction`), synthetic task families (`worlds`), optional LLM proposer client (`propose`, `proposer`), and execution traces (`trace`, `trace2`).
- `language`: `Language` trait (`Consts`, `Token`, `LangError`) and `DiscLang` (`neural`).
- `wm`: program dataset pipeline (`read`, `exec`, `gen`, `given`, `build`) and neural synthesis modules (`model`, `tasks`, `train`, `grow`, `comp`, `dec_*`, `asm_read`, `bank_*`, `step_*`, `readout`).

## Testing

```sh
# Pure symbolic synthesis + examples
cargo test --release

# Full suite including transformer-guided neural synthesis
cargo test --release --features neural
```

## License

Dual-licensed under MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)).
