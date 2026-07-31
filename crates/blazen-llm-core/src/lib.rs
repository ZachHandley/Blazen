//! # `Blazen` LLM Core
//!
//! Core LLM primitives shared by the `blazen-llm` facade and the
//! `blazen-provider-*` provider crates: traits, HTTP clients, content
//! handling, pricing, token counting, and the bespoke wire providers
//! (`OpenAI`, Anthropic, Gemini, Azure, fal.ai) plus the generic
//! OpenAI-compatible base.
//!
//! This crate carries no cycle back to `blazen-llm`; provider crates depend
//! on it directly. The higher-level orchestration (agent loop, batching,
//! caching, middleware, fallback, summarization, local-inference backends)
//! lives in the `blazen-llm` facade.
//!
//! ## Feature flags
//!
//! | Feature | Description |
//! |---------|-------------|
//! | `reqwest` | Enables the native HTTP client (for non-WASM targets) |
//! | `tiktoken` | Enables exact BPE token counting |
//! | `content-detect` | Magic-number file-type detection for the content store |
//! | `tsify` | `Tsify` derives for WASM type generation |
//! | `pyo3-serde` | `pythonize`/`pyo3` conversions for the Python binding |

pub mod artifacts;
pub mod clock;
pub mod compute;
pub mod content;
pub mod device;
pub mod error;
pub mod events;
pub mod http;
#[cfg(all(feature = "reqwest", not(target_arch = "wasm32")))]
mod http_reqwest;
pub mod keys;
pub use keys::{
    KeyResolver, KeySource, clear_key_resolvers, current_place, install_key_resolvers,
    push_key_resolver, resolve_api_key, set_current_place,
};
pub(crate) mod sleep;
#[cfg(all(feature = "reqwest", not(target_arch = "wasm32")))]
pub use http_reqwest::ReqwestHttpClient;
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
mod http_fetch;
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
pub use http_fetch::FetchHttpClient;
#[cfg(all(target_arch = "wasm32", target_os = "wasi"))]
pub mod http_napi_wasi;

/// Returns the platform-appropriate default HTTP client.
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[must_use]
pub fn default_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    FetchHttpClient::new().into_arc()
}

/// Returns the platform-appropriate default HTTP client.
#[cfg(all(not(target_arch = "wasm32"), feature = "reqwest"))]
#[must_use]
pub fn default_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    ReqwestHttpClient::new().into_arc()
}

/// Returns the platform-appropriate default HTTP client.
///
/// On wasi, this is a [`http_napi_wasi::LazyHttpClient`] proxy that forwards
/// to whatever client the host registered via
/// [`http_napi_wasi::register_default`] (typically the napi
/// `setDefaultHttpClient` binding wrapping `globalThis.fetch`).
#[cfg(all(target_arch = "wasm32", target_os = "wasi"))]
#[must_use]
pub fn default_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    http_napi_wasi::LazyHttpClient::new().into_arc()
}

/// Returns a streaming-safe default HTTP client.
///
/// Unlike [`default_http_client`], this client imposes no total request
/// deadline (`request_timeout: None`), so a long streaming response is never
/// aborted mid-flight. A 100s per-read idle timeout (`read_timeout`) is kept
/// as a stall safety net, alongside the usual 10s connect timeout. Intended
/// for providers fronted by a gateway that severs *idle* connections (e.g.
/// `AtlasCloud`), where the streaming-completion path must stay alive past the
/// gateway's idle-cut window.
///
/// On the WASM `fetch` backend, which honours neither `request_timeout` nor
/// `read_timeout`, this falls back to the normal [`default_http_client`].
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
#[must_use]
pub fn default_streaming_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    default_http_client()
}

/// Returns a streaming-safe default HTTP client. See the native variant for
/// the full contract.
#[cfg(all(not(target_arch = "wasm32"), feature = "reqwest"))]
#[must_use]
pub fn default_streaming_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    use std::time::Duration;
    let config = http::HttpClientConfig {
        request_timeout: None,
        connect_timeout: Some(Duration::from_secs(10)),
        read_timeout: Some(Duration::from_secs(100)),
        user_agent: None,
    };
    ReqwestHttpClient::with_config(config).into_arc()
}

/// Returns a streaming-safe default HTTP client. See the native variant for
/// the full contract. On wasi the host-registered fetch client cannot honour
/// `read_timeout`, so this falls back to the normal [`default_http_client`].
#[cfg(all(target_arch = "wasm32", target_os = "wasi"))]
#[must_use]
pub fn default_streaming_http_client() -> std::sync::Arc<dyn http::HttpClient> {
    default_http_client()
}

pub mod media;
pub mod pricing;
pub mod pricing_fetcher;
pub mod providers;
pub mod quantization;
pub mod retry;
pub mod tokens;
pub mod traits;
pub mod typed_tool;
pub mod types;
pub mod usage_recording;

pub use providers::base::LlmProviderDefaults;
pub use providers::capabilities::{
    BackgroundRemovalProvider, CodecProvider, EmbeddingProvider, ImageGenProvider, LLMProvider,
    MusicProvider, SttProvider, ThreeDProvider, TtsProvider, VcProvider, VideoProvider,
};
pub use providers::custom::{ApiProtocol, CustomProvider, CustomProviderHandle};
#[cfg(any(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    feature = "reqwest",
    target_os = "wasi"
))]
pub use providers::custom::{lm_studio, ollama, openai_compat};
pub use providers::defaults::{
    AudioMusicProviderDefaults, AudioSpeechProviderDefaults, BackgroundRemovalProviderDefaults,
    BaseProviderDefaults, BeforeBackgroundRemovalRequestHook, BeforeImageRequestHook,
    BeforeModelRequestHook, BeforeMusicRequestHook, BeforeRequestHook, BeforeSpeechRequestHook,
    BeforeThreeDRequestHook, BeforeTranscriptionRequestHook, BeforeUpscaleRequestHook,
    BeforeVideoRequestHook, BeforeVoiceCloneRequestHook, EmbeddingProviderDefaults,
    ImageGenerationProviderDefaults, ImageUpscaleProviderDefaults, ProviderDefaults,
    ThreeDProviderDefaults, TranscriptionProviderDefaults, VideoProviderDefaults,
    VoiceCloningProviderDefaults,
};
pub use providers::factory::{
    FallbackPolicy, LocalModelFactory, LocalModelProbe, NoLocalModels, build_model,
};
pub use providers::root::{BaseProvider, CapabilityKind, ProviderMetadata};

// Re-export primary types at crate root for ergonomic imports.
pub use artifacts::extract_inline_artifacts;
pub use clock::{AdvancingClock, Clock, FixedClock, SystemClock, render_now_rfc3339};
pub use compute::{
    // Audio
    AudioGeneration,
    AudioResult,
    // Background removal
    BackgroundRemoval,
    BackgroundRemovalRequest,
    CaptionRequest,
    CaptionResult,
    // Core compute
    ComputeProvider,
    ComputeRequest,
    ComputeResult,
    DepthRequest,
    DepthResult,
    // Image
    ImageAnalysis,
    ImageEditRequest,
    ImageEditType,
    ImageGeneration,
    ImageModel,
    ImageRequest,
    ImageResult,
    JobHandle,
    JobStatus,
    MusicRequest,
    // Image analysis
    SegmentationMask,
    SegmentationPoint,
    SegmentationRequest,
    SegmentationResult,
    SpeechRequest,
    // 3D
    ThreeDGeneration,
    ThreeDRequest,
    ThreeDResult,
    // Transcription
    Transcription,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionSegment,
    UpscaleRequest,
    // Video
    VideoEdit,
    VideoEditRequest,
    VideoEditType,
    VideoGeneration,
    VideoRequest,
    VideoResult,
};
pub use device::{Device, Pool};
#[allow(deprecated)]
pub use error::LlmError;
pub use error::{BlazenError, ComputeErrorKind, MediaErrorKind, ModelErrorKind};
pub use events::{StreamChunkEvent, StreamCompleteEvent};
pub use media::{
    Generated3DModel, GeneratedAudio, GeneratedImage, GeneratedVideo, MediaOutput, MediaType,
};
// Streaming music chunk type, used by `MusicProvider::stream_generate_*` in
// `providers/capabilities.rs` (gated on `audio-music`). Re-exported at the
// crate root so `crate::MusicChunk` resolves, matching the pre-split
// `blazen-llm` facade re-export. Canonical type now lives in the
// `blazen-media-types` leaf crate (also re-exported by `blazen-audio-music`).
#[cfg(feature = "audio-music")]
pub use blazen_media_types::MusicChunk;
pub use pricing::{PricingEntry, compute_cost, lookup_pricing, register_pricing};
pub use pricing_fetcher::{
    DEFAULT_MODEL_PRICING_URL_BASE, DEFAULT_PRICING_URL, fetch_one_from_url, refresh_from_url,
};
#[cfg(any(
    all(not(target_arch = "wasm32"), feature = "reqwest"),
    target_arch = "wasm32"
))]
pub use pricing_fetcher::{
    fetch_one_default, fetch_one_default_with_url_base, refresh_default, refresh_default_with_url,
};
pub use quantization::Quantization;
pub use retry::{RetryConfig, RetryModel};
#[cfg(feature = "tiktoken")]
pub use tokens::TiktokenCounter;
pub use tokens::{EstimateCounter, TokenCounter};
pub use traits::{
    AdapterHandle, AdapterMountStrategy, AdapterOptions, AdapterStatus, AdapterTransport,
    EmbeddingModel, LocalModel, Model, ModelCapabilities, ModelInfo, ModelPricing, ModelRegistry,
    ProviderCapabilities, ProviderConfig, ProviderInfo, StructuredOutput, Tool,
};
pub use typed_tool::{TypedTool, typed_tool_simple};
pub use types::{
    Artifact, AudioContent, ChatMessage, Citation, ContentPart, EmbeddingResponse, FileContent,
    FinishReason, ImageContent, ImageSource, LlmPayload, MediaSource, MessageContent, ModelRequest,
    ModelResponse, ProviderId, ReasoningConfig, ReasoningEffort, ReasoningTrace, RequestTiming,
    ResponseFormat, Role, StreamChunk, StructuredResponse, TokenUsage, ToolCall, ToolDefinition,
    ToolOutput, VideoContent,
};
pub use usage_recording::{
    NoopUsageEmitter, UsageEmitter, UsageRecordingEmbeddingModel, UsageRecordingModel,
};
