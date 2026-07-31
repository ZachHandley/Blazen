//! # `Blazen` LLM
//!
//! Thin facade over [`blazen_llm_core`] (the cycle-free core: traits, HTTP,
//! content, pricing, token counting, and the bespoke wire providers) plus the
//! generated `blazen-provider-*` wrappers, with the higher-level orchestration
//! (agent loop, batching, caching, middleware, fallback, summarization,
//! local-inference backends) layered on top.
//!
//! Every public path that existed before the core split still resolves
//! identically: the core modules are re-exported here under their original
//! names, so `blazen_llm::error::BlazenError`, `blazen_llm::types::ModelRequest`,
//! `blazen_llm::providers::groq::GroqProvider`,
//! `blazen_llm::default_streaming_http_client`, etc. all continue to work.
//!
//! ## Feature flags
//!
//! | Feature | Description |
//! |---------|-------------|
//! | `reqwest` | Enables the native HTTP client (for non-WASM targets) |
//! | `tiktoken` | Enables exact BPE token counting |
//!
//! All providers are always compiled -- no feature flags needed.
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use blazen_llm::{Model, ModelRequest, ChatMessage};
//! use blazen_llm::providers::openai::OpenAiProvider;
//!
//! # async fn example() -> Result<(), blazen_llm::BlazenError> {
//! let model = OpenAiProvider::new("sk-...");
//! let request = ModelRequest::new(vec![
//!     ChatMessage::user("What is 2 + 2?"),
//! ]);
//! let response = model.complete(request).await?;
//! println!("{}", response.content.unwrap_or_default());
//! # Ok(())
//! # }
//! ```
//!
//! ## Multi-provider support
//!
//! Use [`providers::openai_compat::OpenAiCompatProvider`] to connect to any
//! OpenAI-compatible service:
//!
//! ```rust,no_run
//! use blazen_llm::providers::groq::GroqProvider;
//! use blazen_llm::providers::openrouter::OpenRouterProvider;
//! use blazen_llm::providers::together::TogetherProvider;
//!
//! # fn example() {
//! // Groq (fast inference)
//! let groq = GroqProvider::new("gsk-...");
//!
//! // OpenRouter (400+ models)
//! let openrouter = OpenRouterProvider::new("sk-or-...");
//!
//! // Together AI
//! let together = TogetherProvider::new("...");
//! # }
//! ```

// ---------------------------------------------------------------------------
// Core module re-exports.
//
// Each core module is re-exported here under its ORIGINAL name so existing
// `blazen_llm::<module>::...` paths resolve unchanged, and so the facade's own
// modules (agent / batch / cache / backends / providers::concrete / ...) keep
// resolving their `crate::<module>::...` references through these re-exports
// without a `crate::` -> `blazen_llm_core::` sweep.
// ---------------------------------------------------------------------------
pub use blazen_llm_core::artifacts;
pub use blazen_llm_core::clock;
pub use blazen_llm_core::compute;
pub use blazen_llm_core::content;
pub use blazen_llm_core::device;
pub use blazen_llm_core::error;
pub use blazen_llm_core::events;
pub use blazen_llm_core::http;
pub use blazen_llm_core::keys;
pub use blazen_llm_core::media;
pub use blazen_llm_core::pricing;
pub use blazen_llm_core::pricing_fetcher;
pub use blazen_llm_core::quantization;
pub use blazen_llm_core::retry;
pub use blazen_llm_core::tokens;
pub use blazen_llm_core::traits;
pub use blazen_llm_core::typed_tool;
pub use blazen_llm_core::types;
pub use blazen_llm_core::usage_recording;

#[cfg(all(target_arch = "wasm32", target_os = "wasi"))]
pub use blazen_llm_core::http_napi_wasi;

// keys helpers (matched the pre-split crate-root surface).
pub use blazen_llm_core::keys::{
    KeyResolver, KeySource, clear_key_resolvers, current_place, install_key_resolvers,
    push_key_resolver, resolve_api_key, set_current_place,
};

// HTTP-client constructors + the cfg-gated concrete client types.
#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
pub use blazen_llm_core::FetchHttpClient;
#[cfg(all(feature = "reqwest", not(target_arch = "wasm32")))]
pub use blazen_llm_core::ReqwestHttpClient;
// `default_http_client` / `default_streaming_http_client` exist only where a
// concrete client backend is compiled in: any wasm target (browser Fetch or
// WASI) or a native build with the `reqwest` feature. Re-export under the same
// union so a native, no-`reqwest` consumer (e.g. a control-plane-only subtree)
// doesn't hit an unresolved import for a `cfg`-configured-out item.
#[cfg(any(target_arch = "wasm32", feature = "reqwest"))]
pub use blazen_llm_core::{default_http_client, default_streaming_http_client};

// ---------------------------------------------------------------------------
// Facade-owned modules (orchestration layered on top of core).
// ---------------------------------------------------------------------------
pub mod agent;
pub mod batch;
pub mod builtin_tools;
pub mod cache;
pub mod chat_window;
pub mod fallback;
pub mod middleware;
pub mod providers;
pub mod summarization;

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

// ---------------------------------------------------------------------------
// Crate-root re-exports for ergonomic imports.
// Items that originated in core are sourced from `blazen_llm_core`; the agent /
// batch / builtin_tools / cache / chat_window / fallback / middleware /
// summarization items come from the facade-owned modules above.
// ---------------------------------------------------------------------------
pub use agent::{
    AgentConfig, AgentEvent, AgentResult, FINISH_WORKFLOW_TOOL_NAME, finish_workflow_tool,
    run_agent, run_agent_with_callback,
};
pub use batch::{BatchConfig, BatchResult, complete_batch};
pub use builtin_tools::{CURRENT_TIME_TOOL_NAME, CurrentTimeTool, current_time_system_note};
pub use cache::{CacheConfig, CacheStrategy, CachedModel};
pub use chat_window::ChatWindow;
pub use fallback::FallbackModel;
pub use middleware::{CacheMiddleware, Middleware, MiddlewareStack, RetryMiddleware};
pub use summarization::{SummarizationConfig, compact, summarize_messages};

pub use blazen_llm_core::artifacts::extract_inline_artifacts;
pub use blazen_llm_core::clock::{
    AdvancingClock, Clock, FixedClock, SystemClock, render_now_rfc3339,
};
pub use blazen_llm_core::compute::{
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
pub use blazen_llm_core::device::{Device, Pool};
#[allow(deprecated)]
pub use blazen_llm_core::error::LlmError;
pub use blazen_llm_core::error::{BlazenError, ComputeErrorKind, MediaErrorKind, ModelErrorKind};
pub use blazen_llm_core::events::{StreamChunkEvent, StreamCompleteEvent};
pub use blazen_llm_core::media::{
    Generated3DModel, GeneratedAudio, GeneratedImage, GeneratedVideo, MediaOutput, MediaType,
};
pub use blazen_llm_core::pricing::{PricingEntry, compute_cost, lookup_pricing, register_pricing};
pub use blazen_llm_core::pricing_fetcher::{
    DEFAULT_MODEL_PRICING_URL_BASE, DEFAULT_PRICING_URL, fetch_one_from_url, refresh_from_url,
};
#[cfg(any(
    all(not(target_arch = "wasm32"), feature = "reqwest"),
    target_arch = "wasm32"
))]
pub use blazen_llm_core::pricing_fetcher::{
    fetch_one_default, fetch_one_default_with_url_base, refresh_default, refresh_default_with_url,
};
pub use blazen_llm_core::quantization::Quantization;
pub use blazen_llm_core::retry::{RetryConfig, RetryModel};
#[cfg(feature = "tiktoken")]
pub use blazen_llm_core::tokens::TiktokenCounter;
pub use blazen_llm_core::tokens::{EstimateCounter, TokenCounter};
pub use blazen_llm_core::traits::{
    AdapterHandle, AdapterMountStrategy, AdapterOptions, AdapterStatus, AdapterTransport,
    EmbeddingModel, LocalModel, Model, ModelCapabilities, ModelInfo, ModelPricing, ModelRegistry,
    ProviderCapabilities, ProviderConfig, ProviderInfo, StructuredOutput, Tool,
};
pub use blazen_llm_core::typed_tool::{TypedTool, typed_tool_simple};
pub use blazen_llm_core::types::{
    Artifact, AudioContent, ChatMessage, Citation, ContentPart, EmbeddingResponse, FileContent,
    FinishReason, ImageContent, ImageSource, LlmPayload, MediaSource, MessageContent, ModelRequest,
    ModelResponse, ProviderId, ReasoningConfig, ReasoningEffort, ReasoningTrace, RequestTiming,
    ResponseFormat, Role, StreamChunk, StructuredResponse, TokenUsage, ToolCall, ToolDefinition,
    ToolOutput, VideoContent,
};
pub use blazen_llm_core::usage_recording::{
    NoopUsageEmitter, UsageEmitter, UsageRecordingEmbeddingModel, UsageRecordingModel,
};

// ---------------------------------------------------------------------------
// Local inference backends (gated behind feature flags)
// ---------------------------------------------------------------------------

mod backends;

#[cfg(feature = "embed")]
pub use blazen_embed::{EmbedError, EmbedModel, EmbedOptions, EmbedResponse};

#[cfg(feature = "mistralrs")]
pub use blazen_llm_mistralrs::{
    ChatMessageInput, ChatRole, InferenceChunk, InferenceChunkStream, InferenceImage,
    InferenceImageSource, InferenceResult, InferenceToolCall, InferenceUsage, MistralRsError,
    MistralRsOptions, MistralRsProvider, MountedAdapter,
};

#[cfg(feature = "candle-embed")]
pub use blazen_embed_candle::{CandleEmbedError, CandleEmbedModel, CandleEmbedOptions};

#[cfg(feature = "audio-stt")]
pub use blazen_audio_stt::{DynSttProvider, SttBackendHandle, SttError, SttOptions};

// Backwards-compat aliases for the pre-PR-AUDIO names. The bindings still
// reference these — they will be migrated to the canonical
// `WhisperCppBackend` / `WhisperCppOptions` / `SttError` names in a
// follow-up sweep.
#[cfg(feature = "audio-stt-whispercpp")]
pub use crate::compat::whisper::WhisperCppProvider;
#[cfg(feature = "audio-stt-whispercpp")]
pub use blazen_audio_stt::SttError as WhisperError;
#[cfg(feature = "audio-stt-whispercpp")]
pub use blazen_audio_stt::backends::whispercpp::{
    WhisperCppOptions as WhisperOptions, WhisperModel,
};

#[cfg(feature = "audio-stt-faster-whisper")]
pub use blazen_audio_stt::backends::faster_whisper::{FasterWhisperBackend, FasterWhisperConfig};

/// Backwards-compatibility shims for legacy crate names that were
/// dissolved in the PR-AUDIO restructure. Slated for removal in two
/// releases — new code should reach for the canonical types directly.
#[cfg(feature = "audio-stt-whispercpp")]
pub mod compat;

#[cfg(feature = "diffusion")]
pub use blazen_image_diffusion::{
    DiffusionError, DiffusionOptions, DiffusionProvider, DiffusionScheduler,
};

#[cfg(feature = "candle-llm")]
pub use backends::candle_llm::CandleLlmModel;
#[cfg(feature = "candle-llm")]
pub use blazen_llm_candle::{
    CandleInferenceResult, CandleLlmError, CandleLlmOptions, CandleLlmProvider,
};

#[cfg(feature = "llamacpp")]
pub use blazen_llm_llamacpp::{
    ChatMessageInput as LlamaCppChatMessageInput, ChatRole as LlamaCppChatRole,
    InferenceChunk as LlamaCppInferenceChunk, InferenceChunkStream as LlamaCppInferenceChunkStream,
    InferenceResult as LlamaCppInferenceResult, InferenceUsage as LlamaCppInferenceUsage,
    LlamaCppError, LlamaCppOptions, LlamaCppProvider,
};

#[cfg(feature = "audio-tts")]
pub use blazen_audio_tts::{DynTtsProvider, TtsBackendHandle, TtsError, TtsModel, TtsOptions};

#[cfg(feature = "audio-tts-anytts")]
pub use blazen_audio_tts::AnyTtsBackend;

#[cfg(feature = "audio-tts-spark")]
pub use blazen_audio_tts::backends::spark::{SparkTtsBackend, SparkTtsConfig};

#[cfg(feature = "audio-music")]
pub use blazen_audio::{AudioFormat as AudioMusicFormat, GeneratedAudio as MusicGeneratedAudio};
#[cfg(feature = "audio-music-audiogen")]
pub use blazen_audio_music::backends::audiogen::{
    AUDIOGEN_FRAME_RATE, AUDIOGEN_MAX_DURATION_HARD_LIMIT, AUDIOGEN_SAMPLE_RATE, AudioGenBackend,
    AudioGenConfig,
};
#[cfg(feature = "audio-music-musicgen")]
pub use blazen_audio_music::backends::musicgen::{
    MUSICGEN_MAX_DURATION_HARD_LIMIT, MusicgenBackend, MusicgenConfig, MusicgenVariant,
};
#[cfg(feature = "audio-music")]
pub use blazen_audio_music::{
    DynMusicProvider, MusicBackend, MusicBackendHandle, MusicChunk, MusicError,
};

#[cfg(feature = "audio-codec")]
pub use blazen_audio_codec::{CodecBackendHandle, CodecError, DynCodecProvider};

#[cfg(feature = "audio-vc-rvc")]
pub use blazen_audio_vc::RvcBackend;
#[cfg(feature = "audio-vc")]
pub use blazen_audio_vc::{TargetVoice, VcError, VoiceConversionBackend};
