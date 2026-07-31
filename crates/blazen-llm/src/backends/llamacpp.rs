//! Core-trait impls for [`blazen_llm_llamacpp::LlamaCppProvider`] used to live
//! here, but implementing foreign core traits for that foreign type violates
//! the orphan rule. They now live in the `blazen-llm-llamacpp` crate
//! (`src/model_impl.rs`), which owns the type.
//!
//! The facade re-export `pub use blazen_llm_llamacpp::LlamaCppProvider`
//! (in `backends/mod.rs`) carries those impls through unchanged.
