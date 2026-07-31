//! `llama.cpp` HTTP-server backend bridge.
//!
//! The Blazen trait impls ([`Model`](blazen_llm_core::traits::Model) +
//! [`EmbeddingModel`](blazen_llm_core::traits::EmbeddingModel) +
//! [`LocalModel`](blazen_llm_core::traits::LocalModel)) for
//! [`blazen_llm_llamacpp_server::LlamacppServerProvider`] now live inside
//! the `blazen-llm-llamacpp-server` engine crate (`src/model_impl.rs`)
//! so they no longer violate the orphan rule against `blazen-llm-core`.
//! This facade module is intentionally empty — it remains only so the
//! `backends/mod.rs` `mod llamacpp_server;` declaration keeps resolving.
