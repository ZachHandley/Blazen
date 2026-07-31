//! Ollama backend bridge.
//!
//! The Blazen trait impls ([`Model`](blazen_llm_core::traits::Model) +
//! [`LocalModel`](blazen_llm_core::traits::LocalModel)) for
//! [`blazen_llm_ollama::OllamaProvider`] now live inside the
//! `blazen-llm-ollama` engine crate (`src/model_impl.rs`) so they no
//! longer violate the orphan rule against `blazen-llm-core`. This facade
//! module is intentionally empty — it remains only so the
//! `backends/mod.rs` `mod ollama;` declaration keeps resolving.
