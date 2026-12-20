//! Joint-embedding (JE) world model and transformer-guided program synthesis.
//!
//! Data preparation modules (always available, zero ML dependencies):
//! - `read`: library entries and trace v2 files;
//! - `exec`: program execution recording the value of every sub-tree by path;
//! - `gen`: scopes, input generators, random well-typed programs, and typed mutations;
//! - `given`: synthetic training task families as programs;
//! - `build`: behaviour classes, deduplication, dataset splits, task 1–3 records, and shards.
//!
//! Neural modules (`feature = "neural"`, built on `noetic-tensor`):
//! - `value`, `tokens`, `model`, `tasks`, `monitor`, `stream`, `train`, `ckpt`, `grow`, `store`:
//!   the JE transformer encoder, EMA target, collapse diagnostics, staged growth, and trainer;
//! - `groups`, `comp`, `comp_readout`, `readout`, `worlds`, `task5`: composition/decomposition
//!   predictors and held-out evaluation harnesses;
//! - `dec_gram`, `dec_fill`, `dec_model`, `dec_train`, `dec_readout`, `dec_ret`, `asm_read`,
//!   `bank_score`, `bank_train`, `derive`: grammar-constrained autoregressive decoder, constant
//!   filling, assembly beam, bank part scoring, and derived splits;
//! - `step_split`, `step_env`, `step_policy`, `step_train`, `step_readout`, `step_look`,
//!   `step_flag`: stepwise synthesis environment, pointer policy, imitation/RL post-training, and
//!   one-step lookahead.

pub mod read;
pub mod exec;
pub mod gen;
pub mod build;
pub mod given;

#[cfg(feature = "neural")]
pub mod value;
#[cfg(feature = "neural")]
pub mod tokens;
#[cfg(feature = "neural")]
pub mod model;
#[cfg(feature = "neural")]
pub mod tasks;
#[cfg(feature = "neural")]
pub mod monitor;
#[cfg(feature = "neural")]
pub mod stream;
#[cfg(feature = "neural")]
pub mod train;
#[cfg(feature = "neural")]
pub mod ckpt;
#[cfg(feature = "neural")]
pub mod grow;
#[cfg(feature = "neural")]
pub mod readout;
#[cfg(feature = "neural")]
pub mod task5;
#[cfg(feature = "neural")]
pub mod worlds;
#[cfg(feature = "neural")]
pub mod groups;
#[cfg(feature = "neural")]
pub mod comp;
#[cfg(feature = "neural")]
pub mod comp_readout;
#[cfg(feature = "neural")]
pub mod store;
#[cfg(feature = "neural")]
pub mod dec_gram;
#[cfg(feature = "neural")]
pub mod dec_fill;
#[cfg(feature = "neural")]
pub mod dec_model;
#[cfg(feature = "neural")]
pub mod dec_train;
#[cfg(feature = "neural")]
pub mod dec_readout;
#[cfg(feature = "neural")]
pub mod dec_ret;
#[cfg(feature = "neural")]
pub mod asm_read;
#[cfg(feature = "neural")]
pub mod bank_score;
#[cfg(feature = "neural")]
pub mod bank_train;
#[cfg(feature = "neural")]
pub mod derive;
#[cfg(feature = "neural")]
pub mod step_split;
#[cfg(feature = "neural")]
pub mod step_env;
#[cfg(feature = "neural")]
pub mod step_policy;
#[cfg(feature = "neural")]
pub mod step_train;
#[cfg(feature = "neural")]
pub mod step_readout;
#[cfg(feature = "neural")]
pub mod step_look;
#[cfg(feature = "neural")]
pub mod step_flag;
