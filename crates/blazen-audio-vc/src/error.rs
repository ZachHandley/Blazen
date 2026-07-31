//! Error type for the
//! [`VoiceConversionBackend`](crate::VoiceConversionBackend) trait surface
//! and backend implementations.
//!
//! The canonical [`VcError`] definition now lives in the
//! `blazen-media-types` leaf crate (so both this crate and
//! `blazen-llm-core` can depend on the type without forming a cycle). It is
//! re-exported here unchanged so the public API and all internal
//! `crate::error::VcError` paths keep working.
//!
//! The `From<VcError> for AudioError` conversion lives in `blazen-audio`
//! (where `AudioError` is the local type): once `VcError` became foreign,
//! keeping that impl here would be an orphan-rule violation.

pub use blazen_media_types::VcError;
