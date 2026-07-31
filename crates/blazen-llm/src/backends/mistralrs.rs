//! The core trait impls for `blazen_llm_mistralrs::MistralRsProvider`
//! (`Model`, `BaseProvider`, `LLMProvider`, `LocalModel`) have moved into the
//! `blazen-llm-mistralrs` crate's `model_impl` module so they satisfy the
//! orphan rule (the type is foreign to this facade). The facade re-exports the
//! provider via `pub use blazen_llm_mistralrs::MistralRsProvider`, which now
//! carries those impls.
