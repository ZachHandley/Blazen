//! Bridge between [`blazen_audio_codec::DynCodecProvider`] and the
//! [`Codec`](blazen_llm_core::compute::traits::Codec) capability trait.
//!
//! The bridging `impl`s (`ComputeProvider`, `Codec`, `LocalModel`) now
//! live in the owning `blazen-audio-codec` crate (`src/model_impl.rs`) so
//! that the foreign compute traits are implemented on the local
//! `DynCodecProvider` type without violating Rust's orphan rule. Nothing
//! remains to implement here.
