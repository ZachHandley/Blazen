//! Bridge between [`blazen_embed::EmbedModel`] and
//! [`crate::EmbeddingModel`].
//!
//! The trait impl that used to live here (`EmbeddingModel for EmbedModel`)
//! violated the orphan rule once the traits moved into `blazen-llm-core`:
//! both the trait and the `EmbedModel` type are foreign to this facade crate.
//! It now lives in `blazen-embed` itself (the type's owning crate), in
//! `blazen-embed/src/model_impl.rs`. Nothing facade-local remains here.
