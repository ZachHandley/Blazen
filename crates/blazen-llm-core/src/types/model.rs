//! Completion request/response types, structured output, embeddings, and streaming.

use serde::{Deserialize, Serialize};

use crate::media::{GeneratedAudio, GeneratedImage, GeneratedVideo};

use super::cache_control::CachePolicy;
use super::dialect::Dialects;
use super::message::ChatMessage;
use super::tool::{ToolCall, ToolDefinition};
use super::usage::{RequestTiming, TokenUsage};

// ---------------------------------------------------------------------------
// Reasoning trace
// ---------------------------------------------------------------------------

/// Chain-of-thought / extended-thinking trace from a model that exposes one.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ReasoningTrace {
    /// Plain-text rendering of the reasoning content.
    pub text: String,
    /// Provider-specific signature/redaction handle, if any (Anthropic).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    /// Whether the trace was redacted by the provider.
    pub redacted: bool,
    /// Reasoning effort level if the provider exposes one ("low"/"medium"/"high"/"max"/...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

// ---------------------------------------------------------------------------
// Reasoning configuration (request side)
// ---------------------------------------------------------------------------

/// Provider-agnostic reasoning effort level.
///
/// Maps to `OpenAI` o-series `reasoning_effort` (`"minimal"`/`"low"`/`"medium"`/`"high"`).
/// Providers that do not expose a discrete effort knob may translate this to an
/// approximate `budget_tokens` instead (see [`ReasoningConfig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    /// Smallest amount of reasoning the provider supports.
    Minimal,
    /// Low reasoning effort.
    Low,
    /// Medium reasoning effort.
    Medium,
    /// High reasoning effort.
    High,
}

/// Provider-agnostic knobs to ENABLE model reasoning / extended thinking on a
/// request.
///
/// This is a CANONICAL representation; each provider's body builder translates
/// the populated fields into that provider's wire form:
///
/// - [`effort`](Self::effort) maps to `OpenAI` o-series `reasoning_effort`.
/// - [`budget_tokens`](Self::budget_tokens) maps to Anthropic
///   `thinking.budget_tokens` and Gemini `thinkingConfig.thinkingBudget`.
/// - [`enabled`](Self::enabled) is an explicit on/off switch; `None` means
///   "use the provider default" (do not force reasoning on or off).
///
/// A provider only consults the fields it understands and ignores the rest.
/// The [`Default`] impl leaves every field `None`, meaning "no reasoning
/// configuration was requested".
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ReasoningConfig {
    /// Reasoning effort level (maps to `OpenAI` o-series `reasoning_effort`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// Thinking-token budget (maps to Anthropic `thinking.budget_tokens` and
    /// Gemini `thinkingConfig.thinkingBudget`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    /// Explicit on/off switch for reasoning. `None` = provider default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

/// A web/document citation backing a model statement.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct Citation {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    /// Byte offsets in the response text that this citation backs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<usize>,
    /// Optional document id (for retrieval-augmented citations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_id: Option<String>,
    /// Provider-specific extra fields preserved as JSON.
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// A typed artifact extracted from or returned by a model.
///
/// SVG / code blocks / markdown documents / mermaid diagrams / latex / html
/// can be returned inline as text by an LLM. The artifact surface lets
/// providers (or post-processors) lift them into typed values that callers
/// can dispatch on without re-parsing the assistant content string.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Artifact {
    Svg {
        content: String,
        title: Option<String>,
    },
    CodeBlock {
        language: Option<String>,
        content: String,
        filename: Option<String>,
    },
    Markdown {
        content: String,
    },
    Mermaid {
        content: String,
    },
    Html {
        content: String,
    },
    Latex {
        content: String,
    },
    Json {
        content: serde_json::Value,
    },
    /// Escape hatch: unknown artifact kind.
    Custom {
        #[serde(rename = "name")]
        kind: String,
        content: String,
        #[serde(default)]
        metadata: serde_json::Value,
    },
}

/// Normalized finish reason across providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Safety,
    EndTurn,
    StopSequence,
    MaxTokens,
    Error,
    /// Provider returned a value not in the canonical set.
    Other(String),
}

impl FinishReason {
    /// Map a provider-specific finish-reason string into the canonical enum.
    ///
    /// Recognizes both `OpenAI` (`"stop"`, `"length"`, `"tool_calls"`, `"content_filter"`,
    /// `"function_call"`), Anthropic (`"end_turn"`, `"stop_sequence"`, `"max_tokens"`,
    /// `"tool_use"`), and Gemini (`"STOP"`, `"MAX_TOKENS"`, `"SAFETY"`, `"RECITATION"`)
    /// variants. Unknown values fall through to [`FinishReason::Other`].
    #[must_use]
    pub fn from_provider_string(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "stop" => Self::Stop,
            "length" => Self::Length,
            "tool_calls" | "tool_use" | "function_call" => Self::ToolCalls,
            "content_filter" => Self::ContentFilter,
            "safety" | "recitation" => Self::Safety,
            "end_turn" => Self::EndTurn,
            "stop_sequence" => Self::StopSequence,
            "max_tokens" => Self::MaxTokens,
            "error" => Self::Error,
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Typed response-format hint passed to providers that support structured output.
///
/// The on-the-wire JSON shape (returned by `From<ResponseFormat> for serde_json::Value`)
/// matches `OpenAI`'s chat completions `response_format` field. The existing
/// `ModelRequest::response_format: Option<serde_json::Value>` keeps
/// raw JSON for backwards compatibility; the typed enum is opt-in.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Plain text — no structural constraint.
    Text,
    /// JSON object mode (any valid JSON object).
    JsonObject,
    /// JSON Schema mode with a named schema.
    JsonSchema {
        name: String,
        schema: serde_json::Value,
        #[serde(default)]
        strict: bool,
    },
}

impl ResponseFormat {
    /// Build a [`ResponseFormat::JsonSchema`] from a Rust type that implements
    /// [`schemars::JsonSchema`]. The schema name is derived from the type name.
    #[must_use]
    pub fn json_schema<T: schemars::JsonSchema>() -> Self {
        let schema = schemars::schema_for!(T);
        Self::JsonSchema {
            name: std::any::type_name::<T>()
                .split("::")
                .last()
                .unwrap_or("Schema")
                .to_owned(),
            schema: serde_json::to_value(&schema).unwrap_or(serde_json::Value::Null),
            strict: true,
        }
    }
}

impl From<ResponseFormat> for serde_json::Value {
    fn from(rf: ResponseFormat) -> Self {
        serde_json::to_value(rf).unwrap_or(serde_json::Value::Null)
    }
}

// ---------------------------------------------------------------------------
// Completion request
// ---------------------------------------------------------------------------

/// A provider-agnostic request for a chat completion.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ModelRequest {
    /// The conversation history.
    pub messages: Vec<ChatMessage>,
    /// Tools available for the model to invoke.
    pub tools: Vec<ToolDefinition>,
    /// Sampling temperature (0.0 = deterministic, 2.0 = very random).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Nucleus sampling parameter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// A JSON Schema that the model's output should conform to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    /// Override the provider's default model for this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Output modalities to request (e.g., \["text"\], \["image", "text"\]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    /// Image generation configuration (model-specific).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_config: Option<serde_json::Value>,
    /// Audio output configuration (voice, format, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_config: Option<serde_json::Value>,
    /// Provider-agnostic tool-choice directive.
    ///
    /// Holds a CANONICAL value (not provider wire form); each provider's body
    /// builder translates it to that provider's `tool_choice` representation.
    ///
    /// Accepted canonical values:
    /// - `"auto"` — the model decides whether to call a tool.
    /// - `"required"` (alias `"any"`) — the model must call some tool.
    /// - `"none"` — the model must not call a tool.
    /// - `{"name": "<tool>"}` — force the named tool.
    ///
    /// As an escape hatch, a full provider-shaped object (any object carrying a
    /// `"type"` key) is passed through to the wire unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Prompt-caching policy. Defaults to [`CachePolicy::Auto`] (caching on where supported).
    #[serde(default)]
    pub cache: CachePolicy,
    /// Provider-agnostic reasoning / extended-thinking configuration.
    ///
    /// `None` means no reasoning configuration was requested; each provider's
    /// body builder translates a populated [`ReasoningConfig`] into its wire
    /// form (see that type for the per-provider mapping).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    /// Per-request override of the wire [`Dialects`] used to recover native
    /// tool calls / reasoning from the response.
    ///
    /// Each unset kind inherits from the provider default (then [`Auto`]).
    /// Callers rarely need this — the provider default handles known-quirky
    /// gateways — but it lets a caller force or disable a dialect per call.
    ///
    /// [`Auto`]: crate::types::ToolDialect::Auto
    #[serde(default, skip_serializing_if = "Dialects::is_empty")]
    pub dialects: Dialects,
}

impl ModelRequest {
    /// Create a new request from a list of messages.
    #[must_use]
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            response_format: None,
            model: None,
            modalities: None,
            image_config: None,
            audio_config: None,
            tool_choice: None,
            cache: CachePolicy::default(),
            reasoning: None,
            dialects: Dialects::default(),
        }
    }

    /// Add tools that the model may invoke.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Set the sampling temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set the maximum number of tokens to generate.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set the nucleus sampling parameter.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Set a JSON Schema for structured output.
    #[must_use]
    pub fn with_response_format(mut self, schema: serde_json::Value) -> Self {
        self.response_format = Some(schema);
        self
    }

    /// Override the default model for this request.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set output modalities (e.g., `["text"]`, `["image", "text"]`).
    #[must_use]
    pub fn with_modalities(mut self, modalities: Vec<String>) -> Self {
        self.modalities = Some(modalities);
        self
    }

    /// Set image generation configuration (model-specific).
    #[must_use]
    pub fn with_image_config(mut self, config: serde_json::Value) -> Self {
        self.image_config = Some(config);
        self
    }

    /// Set audio output configuration (voice, format, etc.).
    #[must_use]
    pub fn with_audio_config(mut self, config: serde_json::Value) -> Self {
        self.audio_config = Some(config);
        self
    }

    /// Set the provider-agnostic tool-choice directive.
    ///
    /// `value` is the CANONICAL representation; see
    /// [`ModelRequest::tool_choice`] for the accepted forms. Each provider's
    /// body builder translates it to that provider's wire form.
    #[must_use]
    pub fn with_tool_choice(mut self, value: serde_json::Value) -> Self {
        self.tool_choice = Some(value);
        self
    }

    /// Set the prompt-caching policy for this request.
    ///
    /// Defaults to [`CachePolicy::Auto`] (caching enabled where the provider
    /// supports it); pass [`CachePolicy::Off`] to disable it for this request.
    #[must_use]
    pub fn cache(mut self, policy: CachePolicy) -> Self {
        self.cache = policy;
        self
    }

    /// Enable / configure model reasoning (extended thinking) for this request.
    ///
    /// The supplied [`ReasoningConfig`] is the CANONICAL representation; each
    /// provider's body builder translates the populated fields into that
    /// provider's wire form (see [`ReasoningConfig`] for the mapping).
    #[must_use]
    pub fn with_reasoning(mut self, cfg: ReasoningConfig) -> Self {
        self.reasoning = Some(cfg);
        self
    }

    /// Override the wire [`Dialects`] for this request.
    ///
    /// Each unset kind still inherits from the provider default. Use this to
    /// force a specific dialect (skip auto-detection) or disable recovery.
    #[must_use]
    pub fn with_dialects(mut self, dialects: Dialects) -> Self {
        self.dialects = dialects;
        self
    }

    /// Resolve every [`crate::types::ImageSource::Handle`] in this request
    /// against the supplied content store, in place.
    ///
    /// Walks every message's `content`, every multimodal tool-result
    /// payload, and every assistant tool-call argument. For each `Handle`
    /// source found, calls [`crate::content::ContentStore::resolve`] and
    /// replaces the source with the wire-renderable variant the store
    /// returns. Sources that are already wire-renderable (`Url`, `Base64`,
    /// `File`, `ProviderFile`) are left alone.
    ///
    /// Call this before dispatching the request to a provider when the
    /// agent runner has a content store wired in. Without this step, any
    /// `Handle`-backed multimodal content is dropped at the per-provider
    /// serializer with a warning.
    ///
    /// Returns the number of handles successfully resolved. Errors abort
    /// the walk — partial in-place mutation may have occurred. Callers
    /// that need transactional resolution should clone the request first.
    ///
    /// # Errors
    ///
    /// Returns the first error returned by
    /// [`ContentStore::resolve`](crate::content::ContentStore::resolve).
    pub async fn resolve_handles_with(
        &mut self,
        store: &dyn crate::content::ContentStore,
    ) -> Result<usize, crate::error::BlazenError> {
        let mut resolved = 0usize;
        for msg in &mut self.messages {
            resolved += resolve_message_content(&mut msg.content, store).await?;
            if let Some(tool_result) = msg.tool_result.as_mut()
                && let Some(payload) = tool_result.llm_override.as_mut()
            {
                resolved += resolve_payload(payload, store).await?;
            }
        }
        Ok(resolved)
    }
}

/// Walk a [`MessageContent`] and resolve any `ImageSource::Handle` sources
/// in place. Returns the number of handles resolved.
async fn resolve_message_content(
    content: &mut crate::types::MessageContent,
    store: &dyn crate::content::ContentStore,
) -> Result<usize, crate::error::BlazenError> {
    use crate::types::{ContentPart, MessageContent};
    let mut resolved = 0usize;
    match content {
        MessageContent::Text(_) => {}
        MessageContent::Image(img) => {
            resolved += resolve_image_source(&mut img.source, store).await?;
        }
        MessageContent::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text { .. } => {}
                    ContentPart::Image(img) => {
                        resolved += resolve_image_source(&mut img.source, store).await?;
                    }
                    ContentPart::Audio(a) => {
                        resolved += resolve_image_source(&mut a.source, store).await?;
                    }
                    ContentPart::Video(v) => {
                        resolved += resolve_image_source(&mut v.source, store).await?;
                    }
                    ContentPart::File(f) => {
                        resolved += resolve_image_source(&mut f.source, store).await?;
                    }
                }
            }
        }
    }
    Ok(resolved)
}

/// Resolve any `Handle` sources inside a tool-result payload.
async fn resolve_payload(
    payload: &mut crate::types::LlmPayload,
    store: &dyn crate::content::ContentStore,
) -> Result<usize, crate::error::BlazenError> {
    use crate::types::{ContentPart, LlmPayload};
    let mut resolved = 0usize;
    if let LlmPayload::Parts { parts } = payload {
        for part in parts {
            match part {
                ContentPart::Text { .. } => {}
                ContentPart::Image(img) => {
                    resolved += resolve_image_source(&mut img.source, store).await?;
                }
                ContentPart::Audio(a) => {
                    resolved += resolve_image_source(&mut a.source, store).await?;
                }
                ContentPart::Video(v) => {
                    resolved += resolve_image_source(&mut v.source, store).await?;
                }
                ContentPart::File(f) => {
                    resolved += resolve_image_source(&mut f.source, store).await?;
                }
            }
        }
    }
    Ok(resolved)
}

/// If `source` is `ImageSource::Handle`, replace it with whatever the
/// store resolves it to. Returns 1 if a resolution happened, 0 otherwise.
async fn resolve_image_source(
    source: &mut crate::types::ImageSource,
    store: &dyn crate::content::ContentStore,
) -> Result<usize, crate::error::BlazenError> {
    use crate::types::ImageSource;
    if let ImageSource::Handle { handle } = source {
        let resolved = store.resolve(handle).await?;
        *source = resolved;
        Ok(1)
    } else {
        Ok(0)
    }
}

// ---------------------------------------------------------------------------
// Completion response
// ---------------------------------------------------------------------------

/// The result of a non-streaming chat completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct ModelResponse {
    /// The text content of the assistant's reply, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool invocations requested by the model.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// Chain-of-thought / extended-thinking trace, if exposed by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningTrace>,
    #[serde(default)]
    pub citations: Vec<Citation>,
    #[serde(default)]
    pub artifacts: Vec<Artifact>,
    /// Token usage statistics, if provided by the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// The model that produced this response.
    pub model: String,
    /// The reason the model stopped generating (e.g. "stop", "`tool_use`").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Estimated cost for this request in USD, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Request timing breakdown, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<RequestTiming>,
    /// Generated images (for multimodal models).
    #[serde(default)]
    pub images: Vec<GeneratedImage>,
    /// Generated audio (for TTS or multimodal models).
    #[serde(default)]
    pub audio: Vec<GeneratedAudio>,
    /// Generated videos (for video generation models).
    #[serde(default)]
    pub videos: Vec<GeneratedVideo>,
    /// Provider-specific metadata.
    #[serde(default)]
    pub metadata: serde_json::Value,
    /// The wire [`Dialects`] actually applied when assembling this response.
    ///
    /// Reports which native dialect (if any) was detected and recovered — e.g.
    /// `tool = Some(Moonshot)` when kimi native tool tokens were parsed out of
    /// `content`. Empty (all-`None`) when nothing was recovered (the common
    /// case: the provider returned structured fields directly).
    #[serde(default, skip_serializing_if = "Dialects::is_empty")]
    pub dialects: Dialects,
}

impl ModelResponse {
    /// Lazily map the raw `finish_reason` string into a normalized [`FinishReason`].
    ///
    /// Returns `None` if the response carries no finish reason.
    #[must_use]
    pub fn finish_reason_normalized(&self) -> Option<FinishReason> {
        self.finish_reason
            .as_deref()
            .map(FinishReason::from_provider_string)
    }
}

// ---------------------------------------------------------------------------
// Structured response
// ---------------------------------------------------------------------------

/// Response from structured output extraction, preserving metadata.
#[derive(Debug, Clone)]
pub struct StructuredResponse<T> {
    /// The extracted structured data.
    pub data: T,
    /// Token usage statistics.
    pub usage: Option<TokenUsage>,
    /// The model that produced this response.
    pub model: String,
    /// Estimated cost in USD.
    pub cost: Option<f64>,
    /// Request timing.
    pub timing: Option<RequestTiming>,
    /// Provider-specific metadata.
    pub metadata: serde_json::Value,
    /// Chain-of-thought / extended-thinking trace, if exposed by the provider.
    pub reasoning: Option<ReasoningTrace>,
    /// Citations backing the model's response.
    pub citations: Vec<Citation>,
    /// Typed artifacts extracted from or returned by the model.
    pub artifacts: Vec<Artifact>,
}

// ---------------------------------------------------------------------------
// Embedding response
// ---------------------------------------------------------------------------

/// Response from an embedding operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct EmbeddingResponse {
    /// The embedding vectors.
    pub embeddings: Vec<Vec<f32>>,
    /// The model used.
    pub model: String,
    /// Token usage statistics.
    pub usage: Option<TokenUsage>,
    /// Estimated cost in USD.
    pub cost: Option<f64>,
    /// Request timing.
    pub timing: Option<RequestTiming>,
    /// Provider-specific metadata.
    pub metadata: serde_json::Value,
}

// ---------------------------------------------------------------------------
// Streaming types
// ---------------------------------------------------------------------------

/// A single chunk from a streaming completion response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct StreamChunk {
    /// Incremental text content, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<String>,
    /// Tool invocations completed in this chunk.
    pub tool_calls: Vec<ToolCall>,
    /// Present in the final chunk to indicate why generation stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Reasoning text delta (Anthropic thinking, R1 `reasoning_content`, o-series).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_delta: Option<String>,
    /// Citations completed in this chunk.
    pub citations: Vec<Citation>,
    /// Artifacts completed in this chunk.
    pub artifacts: Vec<Artifact>,
    /// Token usage, present on the final chunk when the provider emits a usage
    /// summary (e.g. `OpenAI`/`DeepSeek` with `stream_options.include_usage`).
    /// Includes prompt-cache hit/write counts when the provider reports them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

#[cfg(test)]
mod finish_reason_tests {
    use super::*;

    #[test]
    fn from_provider_string_handles_anthropic_end_turn() {
        assert_eq!(
            FinishReason::from_provider_string("end_turn"),
            FinishReason::EndTurn
        );
    }

    #[test]
    fn from_provider_string_handles_gemini_uppercase_stop() {
        assert_eq!(
            FinishReason::from_provider_string("STOP"),
            FinishReason::Stop
        );
    }

    #[test]
    fn from_provider_string_normalizes_tool_call_aliases() {
        assert_eq!(
            FinishReason::from_provider_string("tool_calls"),
            FinishReason::ToolCalls
        );
        assert_eq!(
            FinishReason::from_provider_string("tool_use"),
            FinishReason::ToolCalls
        );
        assert_eq!(
            FinishReason::from_provider_string("function_call"),
            FinishReason::ToolCalls
        );
    }

    #[test]
    fn unknown_value_falls_through_to_other() {
        let result = FinishReason::from_provider_string("xyz_unknown");
        assert!(matches!(result, FinishReason::Other(s) if s == "xyz_unknown"));
    }
}

#[cfg(test)]
mod response_format_tests {
    use super::*;

    #[test]
    fn text_serializes_with_type_tag() {
        let rf = ResponseFormat::Text;
        let v: serde_json::Value = rf.into();
        assert_eq!(v["type"], "text");
    }

    #[test]
    fn json_object_serializes_with_type_tag() {
        let rf = ResponseFormat::JsonObject;
        let v: serde_json::Value = rf.into();
        assert_eq!(v["type"], "json_object");
    }

    #[test]
    fn json_schema_round_trip() {
        let rf = ResponseFormat::JsonSchema {
            name: "MyType".into(),
            schema: serde_json::json!({"type":"object"}),
            strict: true,
        };
        let v: serde_json::Value = rf.into();
        assert_eq!(v["type"], "json_schema");
        assert_eq!(v["name"], "MyType");
        assert_eq!(v["strict"], true);
    }
}

#[cfg(test)]
mod reasoning_config_tests {
    use super::*;

    #[test]
    fn default_config_is_all_none() {
        let cfg = ReasoningConfig::default();
        assert_eq!(cfg.effort, None);
        assert_eq!(cfg.budget_tokens, None);
        assert_eq!(cfg.enabled, None);
    }

    #[test]
    fn effort_serializes_snake_case() {
        let v = serde_json::to_value(ReasoningEffort::Minimal).unwrap();
        assert_eq!(v, serde_json::json!("minimal"));
        let v = serde_json::to_value(ReasoningEffort::High).unwrap();
        assert_eq!(v, serde_json::json!("high"));
    }

    #[test]
    fn config_round_trips_through_json() {
        let cfg = ReasoningConfig {
            effort: Some(ReasoningEffort::Medium),
            budget_tokens: Some(2048),
            enabled: Some(true),
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: ReasoningConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    fn empty_config_skips_all_fields() {
        let cfg = ReasoningConfig::default();
        let v = serde_json::to_value(&cfg).unwrap();
        assert_eq!(v, serde_json::json!({}));
    }

    #[test]
    fn request_omits_reasoning_when_none() {
        let req = ModelRequest::new(vec![ChatMessage::user("hi")]);
        assert!(req.reasoning.is_none());
        let v = serde_json::to_value(&req).unwrap();
        assert!(v.get("reasoning").is_none());
    }

    #[test]
    fn with_reasoning_builder_sets_field() {
        let cfg = ReasoningConfig {
            effort: Some(ReasoningEffort::Low),
            ..Default::default()
        };
        let req = ModelRequest::new(vec![ChatMessage::user("hi")]).with_reasoning(cfg.clone());
        assert_eq!(req.reasoning, Some(cfg));
    }
}

#[cfg(test)]
mod resolve_handles_tests {
    use super::*;
    use crate::content::{
        ContentBody, ContentHint, ContentKind, ContentStore, InMemoryContentStore,
    };
    use crate::types::{ChatMessage, ContentPart, ImageContent, ImageSource, MessageContent};

    #[tokio::test]
    async fn handle_in_user_image_part_is_resolved_to_url() {
        let store = InMemoryContentStore::new();
        let handle = store
            .put(
                ContentBody::Url {
                    url: "https://example.com/cat.png".into(),
                },
                ContentHint::default().with_kind(ContentKind::Image),
            )
            .await
            .unwrap();

        let msg = ChatMessage {
            role: crate::types::Role::User,
            content: MessageContent::Parts(vec![ContentPart::Image(ImageContent {
                source: ImageSource::Handle {
                    handle: handle.clone(),
                },
                media_type: Some("image/png".into()),
            })]),
            tool_call_id: None,
            name: None,
            tool_calls: Vec::new(),
            tool_result: None,
        };
        let mut req = ModelRequest::new(vec![msg]);

        let n = req.resolve_handles_with(&store).await.unwrap();
        assert_eq!(n, 1);

        let MessageContent::Parts(parts) = &req.messages[0].content else {
            panic!("expected Parts content")
        };
        let ContentPart::Image(img) = &parts[0] else {
            panic!("expected image part")
        };
        match &img.source {
            ImageSource::Url { url } => assert_eq!(url, "https://example.com/cat.png"),
            other => panic!("expected resolved URL, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn no_handles_returns_zero() {
        let store = InMemoryContentStore::new();
        let mut req = ModelRequest::new(vec![ChatMessage::user("plain text")]);
        assert_eq!(req.resolve_handles_with(&store).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn handle_in_tool_result_payload_is_resolved() {
        use crate::types::{LlmPayload, ToolOutput};
        let store = InMemoryContentStore::new();
        let handle = store
            .put(
                ContentBody::Bytes {
                    data: vec![1u8, 2, 3],
                },
                ContentHint::default().with_kind(ContentKind::Image),
            )
            .await
            .unwrap();

        let tool_msg = ChatMessage::tool_result(
            "call_1",
            "render",
            ToolOutput::with_override(
                serde_json::json!({}),
                LlmPayload::Parts {
                    parts: vec![ContentPart::Image(ImageContent {
                        source: ImageSource::Handle {
                            handle: handle.clone(),
                        },
                        media_type: Some("image/png".into()),
                    })],
                },
            ),
        );
        let mut req = ModelRequest::new(vec![tool_msg]);

        let n = req.resolve_handles_with(&store).await.unwrap();
        assert_eq!(n, 1);

        let payload = req.messages[0]
            .tool_result
            .as_ref()
            .unwrap()
            .llm_override
            .as_ref()
            .unwrap();
        let LlmPayload::Parts { parts } = payload else {
            panic!("expected Parts payload")
        };
        let ContentPart::Image(img) = &parts[0] else {
            panic!("expected image")
        };
        // InMemoryContentStore stores bytes and returns base64 on resolve.
        assert!(matches!(img.source, ImageSource::Base64 { .. }));
    }
}
