//! Bridge between [`blazen_audio_stt::DynSttProvider`] and the
//! [`Transcription`](blazen_llm_core::compute::traits::Transcription)
//! trait.
//!
//! The bridging `impl`s (`ComputeProvider`, `Transcription`,
//! `LocalModel`) now live in the owning `blazen-audio-stt` crate
//! (`src/model_impl.rs`) so that the foreign compute traits are
//! implemented on the local `DynSttProvider` type without violating
//! Rust's orphan rule. Nothing remains to implement here.
