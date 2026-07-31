//! # blazen-audio-stt
//!
//! Multi-backend speech-to-text engine crate for Blazen. Sibling to
//! `blazen-audio-tts`, `blazen-audio-music`, and `blazen-audio-codec`;
//! all four share the capability-agnostic vocabulary defined in
//! [`blazen_audio`].
//!
//! ## Surface shape
//!
//! - [`SttBackend`]: capability trait extending [`blazen_audio::AudioBackend`]
//!   that every STT engine implements.
//! - [`SttBackendHandle<B>`]: typed wrapper for Rust callers; monomorphizes
//!   on the concrete backend.
//! - [`DynSttProvider`]: erased wrapper (`Box<dyn SttBackend>`) for FFI
//!   / language-binding boundaries that cannot carry generics. See
//!   `Appendix B` of the PR-AUDIO plan for the dual-shape rationale.
//! - [`SttOptions`]: cross-backend options (model id, language hint,
//!   sample rate, device, diarization toggle).
//! - [`SttError`]: capability-agnostic error type; flattens engine-native
//!   failures into one of a small set of variants and implements
//!   `From<SttError> for blazen_audio::AudioError`.
//! - [`TranscriptionResult`] / [`TranscriptionSegment`]: result types.
//! - [`StreamingTranscript`]: per-chunk emission from the streaming
//!   `SttBackend::stream` surface.
//!
//! ## Backends
//!
//! Each backend lives in [`backends`] under its own feature gate:
//!
//! | Backend     | Feature       | Notes                                          |
//! |-------------|---------------|------------------------------------------------|
//! | whisper.cpp | `whispercpp`  | Local CPU/GPU via the `whisper-rs` bindings.   |
//! | candle      | `candle`      | Pure-Rust Whisper via `candle-transformers`.   |
//!
//! Platform-specific acceleration for the whisper.cpp backend (`cuda`,
//! `metal`, `coreml`) is exposed as opt-in no-op alias features —
//! consumers wanting GPU acceleration must add `whisper-rs` as a direct
//! dependency in their binary crate. See this crate's `Cargo.toml`
//! comments for the rationale.

#![deny(missing_docs)]

pub mod backends;
pub mod error;
mod model_impl;
pub mod options;
pub mod provider;
pub mod traits;

pub use error::SttError;
pub use options::SttOptions;
pub use provider::{DynSttProvider, SttBackendHandle};
pub use traits::{StreamingTranscript, SttBackend, TranscriptionResult, TranscriptionSegment};

/// Pick the candle inference device for the Whisper backends, honouring
/// the compiled accelerator features and the `BLAZEN_FORCE_CPU` escape
/// hatch.
///
/// Order: CUDA (when the `candle-cuda` feature is on and a driver is
/// present) → Metal (when `candle-metal` is on, macOS) → CPU. With no
/// accelerator feature compiled this is always `Device::Cpu`. Shared by
/// the blocking `candle` backend and the `whisper-streaming` backend.
#[cfg(feature = "candle")]
pub(crate) fn pick_device() -> candle_core::Device {
    use candle_core::Device;
    if std::env::var_os("BLAZEN_FORCE_CPU").is_some() {
        return Device::Cpu;
    }
    // CUDA is never present on macOS; probing it there dlopens libcuda via
    // cudarc's dynamic-loading, which PANICS (rather than returning Err)
    // when the driver is absent — aborting `--all-features` builds on Mac.
    // Gate the probe off macOS so selection falls through to Metal/CPU.
    #[cfg(all(not(target_os = "macos"), feature = "candle-cuda"))]
    if let Ok(dev) = Device::cuda_if_available(0)
        && dev.is_cuda()
    {
        return dev;
    }
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    if let Ok(dev) = Device::new_metal(0) {
        return dev;
    }
    Device::Cpu
}

/// Best-effort report of the compute device the candle Whisper backend
/// will select, for `ModelManager` pool accounting via
/// [`blazen_llm_core::traits::LocalModel::device`].
///
/// Mirrors [`pick_device`]'s order (CUDA → Metal → CPU) and honours
/// `BLAZEN_FORCE_CPU`. Returns `Device::Cpu` when no accelerator feature
/// is compiled or no GPU is present.
pub(crate) fn metadata_device() -> blazen_llm_core::device::Device {
    use blazen_llm_core::device::Device;
    if std::env::var_os("BLAZEN_FORCE_CPU").is_some() {
        return Device::Cpu;
    }
    // See `pick_device`: skip the CUDA probe on macOS (never available there,
    // and cudarc's dynamic-loading panics when libcuda is absent).
    #[cfg(all(not(target_os = "macos"), feature = "candle-cuda"))]
    {
        if candle_core::Device::cuda_if_available(0).is_ok_and(|d| d.is_cuda()) {
            return Device::Cuda(0);
        }
    }
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    {
        if candle_core::Device::new_metal(0).is_ok() {
            return Device::Metal;
        }
    }
    Device::Cpu
}

#[cfg(feature = "candle")]
pub use backends::candle::{
    CandleWhisperBackend, CandleWhisperConfig, WhisperModel as CandleWhisperModel, WhisperTask,
};

#[cfg(feature = "whisper-streaming")]
pub use backends::whisper_streaming::{WhisperStreamingBackend, WhisperStreamingConfig};

#[cfg(feature = "faster-whisper")]
pub use backends::faster_whisper::{FasterWhisperBackend, FasterWhisperConfig};
