//! Retrieval-based Voice Conversion (RVC) backend.
//!
//! Complete, native implementation: the [`f0`] RMVPE pitch extractor,
//! the [`content`] (`HuBERT`/`ContentVec`) encoder, the [`retrieval`]
//! kNN feature index, the [`generator`] NSF-HiFiGAN network, the
//! end-to-end [`pipeline`] decoder, and the on-disk [`weights`]
//! voice-profile loader. [`pipeline::RvcBackend`] composes them into the
//! [`crate::VoiceConversionBackend`] surface.

pub mod content;
pub mod f0;
mod feature_extractor;
pub mod generator;
mod hubert;
mod hubert_encoder;
pub mod pipeline;
pub mod retrieval;
pub mod weights;

pub use pipeline::RvcBackend;
