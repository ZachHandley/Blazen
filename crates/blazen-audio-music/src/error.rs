//! Error type for the music + SFX generation surface.
//!
//! The canonical [`MusicError`] definition (with its inherent
//! constructors and the feature-gated `From<candle_core::Error>` impl) now
//! lives in the `blazen-media-types` leaf crate, so both this crate and
//! `blazen-llm-core` can depend on the type without forming a cycle. It is
//! re-exported here unchanged so the public API and all internal
//! `crate::error::MusicError` paths keep working.
//!
//! Bridge layers in `blazen-llm` are responsible for converting these into
//! the broader `BlazenError` type at the trait boundary.

pub use blazen_media_types::MusicError;
