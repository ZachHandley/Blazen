//! Bridge between [`blazen_audio_tts::DynTtsProvider`] and the
//! [`AudioGeneration`](blazen_llm_core::compute::traits::AudioGeneration)
//! trait.
//!
//! The bridging `impl`s (`ComputeProvider`, `AudioGeneration`,
//! `LocalModel`) now live in the owning `blazen-audio-tts` crate
//! (`src/model_impl.rs`) so that the foreign compute traits are
//! implemented on the local `DynTtsProvider` type without violating
//! Rust's orphan rule. Nothing remains to implement here.
