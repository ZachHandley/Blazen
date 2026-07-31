//! vLLM backend bridge.
//!
//! The `Model` / `LocalModel` trait impls for `VllmProvider` live in the
//! engine crate (`blazen-llm-vllm`'s `model_impl` module), not here:
//! both the traits (`blazen-llm-core`) and the provider type
//! (`blazen-llm-vllm`) are foreign to this facade, so implementing them
//! here would violate the orphan rule once `blazen-llm` no longer owns
//! the traits. This module is intentionally empty — the `vllm` Cargo
//! feature simply pulls in `blazen-llm-vllm`, which carries the impls.
