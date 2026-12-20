//! Engine provenance recorded in neural policy checkpoints (`noetic-tensor` rev and sampler stream
//! version).

use serde::{Deserialize, Serialize};

/// How `noetic-tensor` was resolved by Cargo at build time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Engine {
    pub source: String,
    pub rev: String,
    pub dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler_stream: Option<u32>,
}

impl Engine {
    /// Engine provenance for the current build (populated by `build.rs`).
    pub fn this_build() -> Self {
        let dirty = match env!("NOETIC_ENGINE_DIRTY") {
            "false" => Some(false),
            "true" => Some(true),
            _ => None,
        };
        Engine {
            source: env!("NOETIC_ENGINE_SOURCE").into(),
            rev: env!("NOETIC_ENGINE_REV").into(),
            dirty,
            sampler_stream: Some(crate::rng::SAMPLER_STREAM_VERSION),
        }
    }

    /// One-line summary of the resolved engine.
    pub fn line(&self) -> String {
        let state = match self.dirty {
            Some(false) => "clean",
            Some(true) => "dirty",
            None => "dirty?",
        };
        let stream = self
            .sampler_stream
            .map_or(String::new(), |v| format!(", sampler stream {v}"));
        format!("noetic-tensor {} ({}, {state}{stream})", self.rev, self.source)
    }
}
