//! Core data types for LLM request/response modelling.
//!
//! These types are provider-agnostic. Each provider implementation is
//! responsible for converting between these types and its wire format.

pub mod cache_control;
pub mod cache_handle;
mod dialect;
mod message;
mod model;
pub mod provider_options;
mod tool;
mod tool_output;
mod usage;

pub use cache_control::CachePolicy;
pub use cache_handle::{CacheCreateRequest, CacheHandle};
pub use dialect::{Dialects, MessageDialect, StreamDialect, ToolDialect};
pub use message::{
    AudioContent, ChatMessage, ContentPart, FileContent, ImageContent, ImageSource, MediaSource,
    MessageContent, Role, VideoContent,
};
pub use model::{
    Artifact, Citation, EmbeddingResponse, FinishReason, ModelRequest, ModelResponse,
    ReasoningConfig, ReasoningEffort, ReasoningTrace, ResponseFormat, StreamChunk,
    StructuredResponse,
};
pub use tool::{ToolCall, ToolDefinition};
pub use tool_output::{LlmPayload, ProviderId, ToolOutput};
pub use usage::{Modality, RequestTiming, TokenUsage};
