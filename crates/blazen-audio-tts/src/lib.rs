//! Multi-backend text-to-speech surface for Blazen.
//!
//! This crate provides one capability trait — [`TtsBackend`] — that
//! extends [`blazen_audio::AudioBackend`] with synthesis and voice-
//! management methods, plus a small set of concrete backends under
//! [`backends`]:
//!
//! - [`backends::anytts::AnyTtsBackend`] — fully local engine via
//!   [`any-tts`](https://crates.io/crates/any-tts) (Kokoro-82M,
//!   `VibeVoice`, Qwen3-TTS). Gated by the `anytts` feature flag.
//! - [`backends::openai::OpenAiTtsBackend`] — HTTP client for
//!   OpenAI-compatible TTS servers (`/v1/audio/speech` + the de-facto
//!   `/v1/voices/*` extension surface). Gated by the `openai` feature
//!   flag (enabled by default).
//! - [`backends::piper::PiperBackend`] — reserved slot for a future
//!   Piper-ONNX backend; every method currently returns
//!   [`TtsError::Unsupported`] pending Wave 22 of the PR-AUDIO
//!   restructure.
//!
//! Two provider wrappers compose backends with the same surface:
//!
//! - [`TtsBackendHandle<B>`] — monomorphized over a concrete backend, used
//!   when the backend choice is fixed at compile time.
//! - [`DynTtsProvider`] — type-erased `Arc<dyn TtsBackend>`, used by
//!   the manager / pipeline layer.
//!
//! # Feature flags
//!
//! | Feature   | Default | Description                                       |
//! |-----------|---------|---------------------------------------------------|
//! | `openai`  | yes     | Builds [`backends::openai::OpenAiTtsBackend`].    |
//! | `anytts`  | no      | Builds [`backends::anytts::AnyTtsBackend`].       |
//! | `bark`    | no      | Builds [`backends::bark::BarkBackend`] (Suno-AI   |
//! |           |         | Bark: 3-stage AR transformer + EnCodec).          |
//! | `engine`  | no      | **Deprecated** alias for `anytts`; will be       |
//! |           |         | removed one release after the multi-backend      |
//! |           |         | restructure ships.                               |

#![deny(missing_docs)]

pub mod backends;
mod clone;
mod error;
mod model_impl;
mod options;
mod provider;
mod traits;

pub use clone::{PROVIDER_ID as VOICE_CLONE_PROVIDER_ID, VOICE_DIR_ENV, VoiceCloneProvider};
pub use error::TtsError;
pub use options::{TtsModel, TtsOptions};
pub use provider::{DynTtsProvider, TtsBackendHandle};
pub use traits::TtsBackend;

/// Best-effort report of the compute device the candle backends in this
/// crate (Bark, Spark) will select, for `ModelManager` pool
/// accounting via [`blazen_llm_core::traits::LocalModel::device`].
///
/// Mirrors the per-backend `pick_device` order (CUDA → Metal → CPU) and
/// honours `BLAZEN_FORCE_CPU`. Returns `Device::Cpu` when no accelerator
/// feature is compiled or no GPU is present (and for the pure-HTTP
/// `openai` backend, which has no local weights), so default builds
/// report CPU exactly as before.
pub(crate) fn metadata_device() -> blazen_llm_core::device::Device {
    use blazen_llm_core::device::Device;
    if std::env::var_os("BLAZEN_FORCE_CPU").is_some() {
        return Device::Cpu;
    }
    // Skip the CUDA probe on macOS: CUDA is never present there and cudarc's
    // dynamic-loading PANICS (rather than returning Err) when libcuda can't be
    // dlopened, which would abort `--all-features` builds on Mac.
    #[cfg(all(
        not(target_os = "macos"),
        any(feature = "bark-cuda", feature = "spark-cuda")
    ))]
    {
        if candle_core::Device::cuda_if_available(0).is_ok_and(|d| d.is_cuda()) {
            return Device::Cuda(0);
        }
    }
    #[cfg(all(
        target_os = "macos",
        any(feature = "bark-metal", feature = "spark-metal")
    ))]
    {
        if candle_core::Device::new_metal(0).is_ok() {
            return Device::Metal;
        }
    }
    Device::Cpu
}

// Re-exports of common backend types so callers don't have to dig
// through `backends::*` for the most-used names.

#[cfg(feature = "anytts")]
pub use backends::AnyTtsBackend;

#[cfg(feature = "bark")]
pub use backends::{BARK_BACKEND_ID_PREFIX, BarkBackend, BarkConfig};

#[cfg(feature = "openai")]
pub use backends::{
    DEFAULT_MODEL, DEFAULT_RESPONSE_FORMAT, DEFAULT_VOICE, OpenAiTtsBackend, OpenAiTtsConfig,
    OpenAiTtsSpeechRequest, OpenAiTtsSpeechResponse,
};

pub use backends::PiperBackend;
