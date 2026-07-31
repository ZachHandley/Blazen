//! TGI backend bridge.
//!
//! The `Model` / `LocalModel` trait impls for `TgiProvider` live in the
//! engine crate (`blazen-llm-tgi`'s `model_impl` module), not here:
//! both the traits (`blazen-llm-core`) and the provider type
//! (`blazen-llm-tgi`) are foreign to this facade, so implementing them
//! here would violate the orphan rule once `blazen-llm` no longer owns
//! the traits. This module is intentionally empty — the `tgi` Cargo
//! feature simply pulls in `blazen-llm-tgi`, which carries the impls.
