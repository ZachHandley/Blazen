//! Provider wrappers for LLM completion models and compute providers.

pub mod anthropic;
pub mod api_protocol;
pub mod azure;
pub mod base;
pub mod bedrock;
pub mod capability_providers;
pub mod config;
pub mod custom;
pub mod decorators;
pub mod defaults;
pub mod fal;
pub mod funcs;
pub mod gemini;
/// Generated `m.add_class::<…>()` registration for the OpenAI-compatible
/// provider classes (emitted by `blazen-provider-codegen`).
pub mod generated_register;
pub mod middleware;
pub mod model;
pub mod oai_compat;
pub mod openai;
pub mod openai_compat;
pub mod openai_embedding;
pub mod options;
pub mod provider_meta;

#[cfg(feature = "llamacpp")]
pub mod llamacpp;

#[cfg(feature = "candle-llm")]
pub mod candle_llm;

#[cfg(feature = "candle-embed")]
pub mod candle_embed;

#[cfg(feature = "mistralrs")]
pub mod mistralrs;

#[cfg(feature = "whispercpp")]
pub mod whispercpp;

#[cfg(feature = "tts")]
pub mod tts;

#[cfg(feature = "diffusion")]
pub mod diffusion;

#[cfg(all(feature = "embed", not(target_env = "musl")))]
pub mod fastembed;

#[cfg(feature = "tract")]
pub mod tract;

pub use decorators::{PyCachedModel, PyFallbackModel, PyRetryModel};
pub use middleware::{PyCacheMiddleware, PyMiddleware, PyMiddlewareStack, PyRetryMiddleware};
pub use model::PyModel;
pub use provider_meta::{PyBaseProviderAbc, PyCapabilityKind, PyProviderMetadata};
