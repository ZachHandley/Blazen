//! Multi-backend voice-conversion surface for Blazen.
//!
//! This crate provides one capability trait —
//! [`VoiceConversionBackend`] — that extends
//! [`blazen_audio::AudioBackend`] with methods for converting a source
//! utterance into the voice of a registered target speaker. The trait
//! covers file-based conversion plus a streaming variant for low-latency
//! real-time use cases, and exposes a small voice-management surface
//! (`list_target_voices` / `register_target_voice`).
//!
//! Backends live under [`backends`] and are gated by Cargo features:
//!
//! - [`backends::rvc`] — the complete Retrieval-based Voice Conversion
//!   engine: RMVPE F0 extractor, `HuBERT`/`ContentVec` content encoder,
//!   kNN feature-retrieval index, NSF-HiFiGAN generator, end-to-end
//!   decoding pipeline, and on-disk voice-profile loader. Gated by the
//!   `rvc` feature flag.
//!
//! # Feature flags
//!
//! | Feature | Default | Description                                   |
//! |---------|---------|-----------------------------------------------|
//! | `rvc`   | no      | Compiles the [`backends::rvc`] module tree.   |

#![deny(missing_docs)]

pub mod backends;
mod error;
mod traits;

pub use error::VcError;
pub use traits::{TargetVoice, VoiceConversionBackend};

#[cfg(feature = "rvc")]
pub use backends::rvc::RvcBackend;

/// Re-exports of the most common public items for downstream callers
/// (the language-binding crates in particular).
pub mod prelude {
    pub use crate::{TargetVoice, VcError, VoiceConversionBackend};

    #[cfg(feature = "rvc")]
    pub use crate::RvcBackend;
}
