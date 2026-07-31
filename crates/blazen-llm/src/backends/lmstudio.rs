//! LM Studio backend bridge.
//!
//! The `Model` / `LocalModel` trait impls for `LmStudioProvider` live in
//! the engine crate (`blazen-llm-lmstudio`'s `model_impl` module), not
//! here: both the traits (`blazen-llm-core`) and the provider type
//! (`blazen-llm-lmstudio`) are foreign to this facade, so implementing
//! them here would violate the orphan rule once `blazen-llm` no longer
//! owns the traits. This module is intentionally empty — the `lmstudio`
//! Cargo feature simply pulls in `blazen-llm-lmstudio`, which carries
//! the impls.
