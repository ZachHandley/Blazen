//! Bridge between [`blazen_audio_music::DynMusicProvider`] and the
//! [`AudioGeneration`](blazen_llm_core::compute::traits::AudioGeneration)
//! trait.
//!
//! The bridging `impl`s (`ComputeProvider`, `AudioGeneration`,
//! `LocalModel`) now live in the owning `blazen-audio-music` crate
//! (`src/model_impl.rs`) so that the foreign compute traits are
//! implemented on the local `MusicBackend` (via the
//! `DynMusicProvider = Arc<dyn MusicBackend>` alias) without violating
//! Rust's orphan rule. Nothing remains to implement here.
