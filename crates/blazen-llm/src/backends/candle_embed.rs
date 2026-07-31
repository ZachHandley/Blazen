//! Bridge between [`blazen_embed_candle::CandleEmbedModel`] and
//! [`crate::EmbeddingModel`].
//!
//! The trait impls that used to live here (`EmbeddingModel` and `LocalModel`
//! for `CandleEmbedModel`) violated the orphan rule once the traits moved
//! into `blazen-llm-core`: both the traits and the `CandleEmbedModel` type are
//! foreign to this facade crate. They now live in `blazen-embed-candle`
//! itself (the type's owning crate), in
//! `blazen-embed-candle/src/model_impl.rs`. Nothing facade-local remains here.
