//! Music + SFX generation DTOs: the streaming [`MusicChunk`] and the
//! [`MusicError`] enum.
//!
//! Canonical definitions; `blazen-audio-music` re-exports them
//! (`pub use blazen_media_types::{MusicChunk, MusicError}`) alongside the
//! `MusicBackend` capability trait that produces them.

use std::io;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One emission from a streaming music backend.
///
/// Each chunk carries a slice of 32-bit float PCM samples at the
/// backend's expected output sample rate, an `is_final` flag, and an
/// optional measured per-chunk latency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MusicChunk {
    /// 32-bit float PCM samples in [-1, 1] at the backend's expected
    /// output sample rate (matches the `sample_rate` field on the
    /// `GeneratedAudio` returned by the non-streaming `generate_music`
    /// call).
    pub samples: Vec<f32>,
    /// `true` when this is the final chunk emitted for the
    /// generation call; `false` for intermediate chunks.
    pub is_final: bool,
    /// Optional latency-from-call-start in seconds for this chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_seconds: Option<f32>,
}

/// Errors raised by music + SFX generation backends.
#[derive(Debug, Error)]
pub enum MusicError {
    /// The crate was compiled without the engine feature for this backend
    /// (e.g. `musicgen`), so the underlying candle inference stack is not
    /// linked in.
    #[error(
        "blazen-audio-music was built without the engine feature for this backend -- \
         rebuild with the appropriate feature flag (e.g. `--features musicgen`) \
         to enable on-device music or SFX generation"
    )]
    EngineNotAvailable,

    /// The model the caller requested is a known scaffold (e.g. `MusicGen`,
    /// `AudioGen`, Stable Audio) but is not yet implemented in this crate's
    /// supported candle-transformers release. Carries a detailed message
    /// including upstream tracking links.
    #[error("{0}")]
    NotYetImplemented(String),

    /// The Hugging Face Hub fetch failed (offline, 404, auth, network, etc.).
    #[error("hf-hub fetch failed for {repo}: {source}")]
    HfHub {
        /// Repo identifier (e.g. `facebook/musicgen-small`).
        repo: String,
        /// Underlying error from `hf-hub`.
        #[source]
        source: io::Error,
    },

    /// Local filesystem error (cache directory, weight file, etc.).
    #[error("io error: {0}")]
    Io(#[from] io::Error),

    /// Candle returned an inference / tensor error.
    #[error("candle error: {0}")]
    Candle(String),

    /// The caller-supplied request was structurally invalid (e.g. empty
    /// prompt, zero duration, NaN/Inf in conditioning tensors, …).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Catch-all for unexpected runtime conditions.
    #[error("{0}")]
    Other(String),
}

impl MusicError {
    /// Convenience constructor for [`Self::NotYetImplemented`].
    #[must_use]
    pub fn not_yet_implemented(message: impl Into<String>) -> Self {
        Self::NotYetImplemented(message.into())
    }

    /// Convenience constructor for [`Self::InvalidInput`].
    #[must_use]
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    /// Convenience constructor for [`Self::Other`].
    #[must_use]
    pub fn other(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }
}

// Lives here (next to the now-foreign `MusicError`) rather than in
// `blazen-audio-music` because, once `MusicError` moved into this leaf
// crate, `impl From<candle_core::Error> for MusicError` in the home crate
// would be an orphan-rule violation (both `From` and `MusicError` foreign).
// Gated on the leaf's `candle` feature, which the home crate enables via
// `blazen-media-types/candle` from its `musicgen` / `stable-audio` graphs.
#[cfg(feature = "candle")]
impl From<candle_core::Error> for MusicError {
    fn from(err: candle_core::Error) -> Self {
        Self::Candle(err.to_string())
    }
}
