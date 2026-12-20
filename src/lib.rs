//! **Noetic Synthesis**: execution-verified typed program synthesis with library learning and
//! optional transformer-guided neural proposals.
//!
//! The framework follows a single separation of responsibilities — **weights propose, programs
//! decide**:
//!
//! - [`disc`]: the pure symbolic core (always built, zero ML dependencies). Defines a typed
//!   functional language (`int`, `bool`, `str`, `list<int>`, `list<str>`), a deterministic
//!   interpreter, MDL description-length pricing, behaviour-deduplicated enumeration banks,
//!   unification/constant filling, Bayesian posterior scoring, expected-information-gain probing,
//!   a growing library with provisional admission and anti-unification abstraction, and synthetic
//!   benchmark task families.
//! - [`language`]: a pluggable [`Language`] interface (parse, size, canonicalization, tree tokens
//!   with depths, execution) so custom DSLs can share canonicalization, data generation, and
//!   encoding machinery.
//! - [`wm`]: data generation (`read`, `exec`, `gen`, `build`, `given`, always built) and, behind
//!   the `neural` feature on top of `noetic-tensor`, the transformer-guided synthesis stack: a
//!   joint-embedding (JE) encoder with EMA target, composition and decomposition predictors, a
//!   grammar-constrained autoregressive decoder with constant filling, an assembly beam, bank part
//!   scoring, a stepwise policy with imitation and RL post-training, and one-step lookahead.

pub mod order;
pub mod language;
pub mod disc;
pub mod wm;

#[cfg(feature = "neural")]
pub mod engine_info;
#[cfg(feature = "neural")]
pub use engine::{nn, rng, tensor};

pub use disc::{call_entry, eval, Entry, Env, Library, Lit, Mode, Node, Prim, Ty, Value};
pub use language::{Consts, LangError, Language, Token};
