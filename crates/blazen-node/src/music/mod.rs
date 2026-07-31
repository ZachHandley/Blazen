// Product names (MusicGen, AudioGen, Stable Audio, EnCodec, Hugging Face,
// ...) are referenced frequently in these binding docs. Wrapping every
// mention in backticks produces noisy code reviews without aiding
// readability — match the convention used by the sibling
// `blazen-audio-music` crate.
#![allow(clippy::doc_markdown)]

//! Music + SFX generation bindings (MusicGen, AudioGen).
//!
//! Exposes one `#[napi]` class per backend
//! ([`musicgen::JsMusicgenBackend`], [`audiogen::JsAudioGenBackend`])
//! plus a unified
//! [`model::JsMusicModel`] aggregator with `.musicgen()` / `.audioGen()`
//! factories. Each class exposes identical
//! `generateMusic` / `generateSfx` / `streamGenerateMusic` /
//! `streamGenerateSfx` methods so callers can swap backends without
//! changing call sites.
//!
//! Chunked streaming returns plain `Float32Array` slices of 32-bit float
//! PCM samples in `[-1, 1]` at the backend's native sample rate; the
//! non-streaming `generate*` methods return a [`chunk::JsMusicResult`]
//! carrying the encoded bytes plus container/sample-rate/channel metadata.

use napi::Unknown;
use napi::threadsafe_function::ThreadsafeFunction;

pub mod audiogen;
pub mod chunk;
pub mod model;
pub mod musicgen;

pub use audiogen::{JsAudioGenBackend, JsAudioGenOptions};
pub use chunk::{JsMusicChunk, JsMusicResult};
pub use model::JsMusicModel;
pub use musicgen::{JsMusicgenBackend, JsMusicgenOptions, JsMusicgenVariant};

/// `ThreadsafeFunction` alias for the music streaming callback.
///
/// Each invocation receives a [`JsMusicChunk`] carrying a `Float32Array`
/// of PCM samples plus an `isFinal` flag and optional measured latency.
/// `CalleeHandled = false` (no error-first callback convention);
/// `Weak = true` so the registered handler does not prevent Node.js from
/// exiting.
pub(crate) type StreamMusicChunkCallbackTsfn =
    ThreadsafeFunction<JsMusicChunk, Unknown<'static>, JsMusicChunk, napi::Status, false, true>;
