//! Capability-agnostic error type for audio backends.

use thiserror::Error;

/// Errors that can be returned by any [`AudioBackend`](crate::AudioBackend).
///
/// Each variant is intentionally generic so per-engine crates can map their
/// engine-specific failures (e.g. whisper.cpp `WhisperError`, candle
/// `candle_core::Error`, openai `reqwest::Error`) into one of these without
/// leaking engine types into the shared surface.
#[derive(Debug, Error)]
pub enum AudioError {
    /// The backend was used before [`AudioBackend::load`](crate::AudioBackend::load)
    /// completed successfully.
    #[error("backend not loaded: {0}")]
    NotLoaded(String),

    /// The caller-supplied request was structurally invalid (e.g. empty
    /// text for a TTS request, zero-length audio for a transcription).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// The capability requested (e.g. voice cloning, music generation,
    /// streaming transcription) is not supported by this backend.
    #[error("capability not supported: {0}")]
    Unsupported(String),

    /// A backend-internal failure (engine-specific). The wrapped string
    /// should already be human-readable.
    #[error("backend error: {0}")]
    Backend(String),

    /// An I/O failure while reading or writing audio bytes / files.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// A `serde_json` failure while encoding or decoding request /
    /// response payloads (the `parameters` field is a `serde_json::Value`).
    #[error("serde: {0}")]
    Serde(#[from] serde_json::Error),
}

// `VcError` (voice-conversion error) lives in the `blazen-media-types` leaf
// crate. This conversion lets `blazen-audio-vc` upcast a `VcError` into the
// shared `AudioError` with `?` / `.into()`. It lives here (rather than in
// `blazen-audio-vc`) because `AudioError` is local to this crate — once
// `VcError` became foreign, keeping the impl in `blazen-audio-vc` would be an
// orphan-rule violation.
impl From<blazen_media_types::VcError> for AudioError {
    fn from(err: blazen_media_types::VcError) -> Self {
        use blazen_media_types::VcError as E;
        match err {
            E::EngineNotAvailable(msg) => Self::Backend(format!("vc engine: {msg}")),
            E::ModelLoad(msg) => Self::Backend(format!("vc model load: {msg}")),
            E::Conversion(msg) => Self::Backend(format!("vc convert: {msg}")),
            E::VoiceNotFound(msg) => Self::InvalidInput(format!("target voice: {msg}")),
            E::Unsupported(msg) => Self::Unsupported(msg),
            E::Io(e) => Self::Io(e),
        }
    }
}
