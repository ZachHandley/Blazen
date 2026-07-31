//! LLM completion + embedding wire format for the UniFFI bindings.
//!
//! Wave D deleted the central `Model` / `EmbeddingModel` opaques — per-engine
//! concrete provider classes in [`crate::concrete::llm`] (`OpenAiProvider`,
//! `AnthropicProvider`, …) are the surviving dispatch surface. This module
//! now exposes only the value-record wire types and their conversions to
//! the upstream `blazen_llm` domain types.
//!
//! ## Wire-format shape
//!
//! Upstream `blazen_llm` carries rich enum-shaped types
//! (`MessageContent::{Text, Image, Parts}`, `ContentPart::{Text, Image, Audio,
//! Video, File}`, `ImageSource::{Url, Base64, File, ProviderFile, Handle}`)
//! that don't translate cleanly to the lowest-common-denominator FFI of UDL.
//! This module flattens that down to:
//!
//! - [`ChatMessage`] — `role: String`, `content: String` (text), plus an
//!   optional [`Media`] list for multimodal inputs (URL or base64 only).
//! - [`Tool`] / [`ToolCall`] — JSON-Schema parameters and arguments as
//!   strings on the wire (foreign callers marshal to/from their native JSON
//!   type just outside this module).
//! - [`ModelResponse`] — `content` is always a `String` (empty when the
//!   provider returned no text); `finish_reason` is also a plain `String`
//!   (`""` when the provider didn't report one).
//! - [`TokenUsage`] — every counter is `u64` to keep the binding ergonomic
//!   (Swift / Kotlin / Ruby don't have a u32 type at all). Upstream `u32`
//!   values widen losslessly.
//! - [`EmbeddingResponse::embeddings`] — `Vec<Vec<f64>>`. UniFFI doesn't
//!   expose `f32` cleanly; upstream `f32` vectors widen losslessly.

use blazen_llm::types::{
    AudioContent as CoreAudioContent, ChatMessage as CoreChatMessage,
    ContentPart as CoreContentPart, EmbeddingResponse as CoreEmbeddingResponse,
    ImageContent as CoreImageContent, ImageSource as CoreImageSource,
    MessageContent as CoreMessageContent, Role as CoreRole, TokenUsage as CoreTokenUsage,
    ToolCall as CoreToolCall, ToolDefinition as CoreToolDefinition,
    VideoContent as CoreVideoContent,
};
use blazen_llm::{ModelRequest as CoreModelRequest, ModelResponse as CoreModelResponse};

use crate::errors::BlazenError;

// ---------------------------------------------------------------------------
// Wire-format records
// ---------------------------------------------------------------------------

/// Multimodal media attached to a [`ChatMessage`].
///
/// `kind` selects the part type and is one of `"image"`, `"audio"`, `"video"`.
/// `mime_type` is the IANA MIME (`"image/png"`, `"audio/mp3"`, ...).
/// `data_base64` carries the raw bytes base64-encoded; for URL-backed media,
/// set `data_base64` to the empty string and put the URL in `mime_type` is
/// **not** correct — instead, callers wanting URL inputs should base64-encode
/// the fetched bytes. (URL passthrough is intentionally elided here to keep
/// the FFI surface single-shape; providers that need URL fidelity can be
/// reached via `providers.rs`.)
#[derive(Debug, Clone, uniffi::Record)]
pub struct Media {
    pub kind: String,
    pub mime_type: String,
    pub data_base64: String,
}

/// A single message in a chat conversation.
///
/// `role` is one of `"system"`, `"user"`, `"assistant"`, `"tool"`.
/// `content` is the text payload (empty string when the message carries only
/// tool calls or media). Multimodal media attaches via [`media_parts`].
#[derive(Debug, Clone, uniffi::Record)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub media_parts: Vec<Media>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

/// A tool invocation requested by the model.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments object. Foreign callers parse this with their
    /// native JSON library to access the tool's input parameters.
    pub arguments_json: String,
}

/// A tool that the model may invoke during a completion.
#[derive(Debug, Clone, uniffi::Record)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// JSON Schema describing the tool's input parameters. Stored as a string
    /// on the wire; foreign callers serialize their native schema dict/struct
    /// to JSON just before constructing the [`Tool`].
    pub parameters_json: String,
}

/// Token usage statistics for a completion or embedding request.
///
/// Every counter is `u64` for FFI uniformity. Upstream `u32` values widen
/// losslessly. Zero means either "the provider didn't report this counter"
/// or "the counter is genuinely zero" — the wire format does not distinguish.
#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub cached_input_tokens: u64,
    pub cache_creation_tokens: u64,
    pub reasoning_tokens: u64,
}

/// Prompt/context caching policy for a [`ModelRequest`].
///
/// Mirrors `blazen_llm::types::CachePolicy`. `Auto` (the default) lets each
/// provider cache its stable prefix natively; `Off` disables caching where the
/// provider allows; `Explicit` pins a number of cache breakpoints; `Handle`
/// references a provider-managed cache by id. When the request's `cache` field
/// is `None`, the conversion treats it as `Auto`.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum CachePolicy {
    /// Provider chooses the best breakpoints automatically (on by default).
    Auto,
    /// Disable prompt caching for this request.
    Off,
    /// Explicit cache breakpoints requested by the caller.
    Explicit { breakpoints: u8 },
    /// Reference a provider-managed cache by id.
    Handle { id: String },
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self::Auto
    }
}

impl From<CachePolicy> for blazen_llm::types::CachePolicy {
    fn from(p: CachePolicy) -> Self {
        match p {
            CachePolicy::Auto => Self::Auto,
            CachePolicy::Off => Self::Off,
            CachePolicy::Explicit { breakpoints } => Self::Explicit { breakpoints },
            CachePolicy::Handle { id } => Self::Handle { id },
        }
    }
}

impl From<blazen_llm::types::CachePolicy> for CachePolicy {
    fn from(p: blazen_llm::types::CachePolicy) -> Self {
        match p {
            blazen_llm::types::CachePolicy::Auto => Self::Auto,
            blazen_llm::types::CachePolicy::Off => Self::Off,
            blazen_llm::types::CachePolicy::Explicit { breakpoints } => {
                Self::Explicit { breakpoints }
            }
            blazen_llm::types::CachePolicy::Handle { id } => Self::Handle { id },
        }
    }
}

/// Reasoning-effort level for a [`ReasoningConfig`].
///
/// Mirrors `blazen_llm::types::ReasoningEffort`. Providers that expose a
/// discrete effort knob (e.g. `OpenAI` o-series `reasoning_effort`) consume
/// this directly; providers that only take a token budget may translate it to
/// an approximate `budget_tokens` instead.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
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

impl From<ReasoningEffort> for blazen_llm::types::ReasoningEffort {
    fn from(e: ReasoningEffort) -> Self {
        match e {
            ReasoningEffort::Minimal => Self::Minimal,
            ReasoningEffort::Low => Self::Low,
            ReasoningEffort::Medium => Self::Medium,
            ReasoningEffort::High => Self::High,
        }
    }
}

impl From<blazen_llm::types::ReasoningEffort> for ReasoningEffort {
    fn from(e: blazen_llm::types::ReasoningEffort) -> Self {
        match e {
            blazen_llm::types::ReasoningEffort::Minimal => Self::Minimal,
            blazen_llm::types::ReasoningEffort::Low => Self::Low,
            blazen_llm::types::ReasoningEffort::Medium => Self::Medium,
            blazen_llm::types::ReasoningEffort::High => Self::High,
        }
    }
}

/// Request-side knobs to ENABLE model reasoning / extended thinking.
///
/// Mirrors `blazen_llm::types::ReasoningConfig`. This is the REQUEST-side
/// enable config (do not confuse it with the RESPONSE-side reasoning trace).
/// Each provider's body builder translates the populated fields into that
/// provider's wire form:
///
/// - `effort` maps to `OpenAI` o-series `reasoning_effort`.
/// - `budget_tokens` maps to Anthropic `thinking.budget_tokens` and Gemini
///   `thinkingConfig.thinkingBudget`.
/// - `enabled` is an explicit on/off switch; `None` means "use the provider
///   default" (do not force reasoning on or off).
///
/// A provider only consults the fields it understands and ignores the rest.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ReasoningConfig {
    /// Reasoning effort level (maps to `OpenAI` o-series `reasoning_effort`).
    pub effort: Option<ReasoningEffort>,
    /// Thinking-token budget (maps to Anthropic `thinking.budget_tokens` and
    /// Gemini `thinkingConfig.thinkingBudget`).
    pub budget_tokens: Option<u32>,
    /// Explicit on/off switch for reasoning. `None` = provider default.
    pub enabled: Option<bool>,
}

impl From<ReasoningConfig> for blazen_llm::types::ReasoningConfig {
    fn from(c: ReasoningConfig) -> Self {
        Self {
            effort: c.effort.map(Into::into),
            budget_tokens: c.budget_tokens,
            enabled: c.enabled,
        }
    }
}

impl From<blazen_llm::types::ReasoningConfig> for ReasoningConfig {
    fn from(c: blazen_llm::types::ReasoningConfig) -> Self {
        Self {
            effort: c.effort.map(Into::into),
            budget_tokens: c.budget_tokens,
            enabled: c.enabled,
        }
    }
}

/// How a model encodes TOOL CALLS in its output when a gateway leaks the
/// native control tokens as text instead of the structured `tool_calls` field.
///
/// Mirrors `blazen_llm::types::ToolDialect`. `Auto` (the default) detects the
/// dialect and recovers tool calls only when the structured field is empty and
/// a known marker parses — so it is a no-op for well-behaved providers.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum ToolDialect {
    /// Detect the dialect from the content and recover if any tool call parses.
    Auto,
    /// Disable native tool-call recovery.
    None,
    /// The provider returns structured OpenAI `tool_calls`; no recovery.
    OpenAiStructured,
    /// Hermes / Qwen `<tool_call>{…}</tool_call>`.
    Hermes,
    /// Moonshot / Kimi `<|tool_calls_section_begin|>…`.
    Moonshot,
    /// DeepSeek V3 / R1 fullwidth-token calls.
    DeepSeek,
    /// Mistral `[TOOL_CALLS]` + JSON array.
    Mistral,
    /// Llama 3.1 `<|python_tag|>{…}`.
    Llama,
    /// GPT-OSS / OpenAI Harmony `<|channel|>commentary…<|call|>`.
    Harmony,
}

impl From<ToolDialect> for blazen_llm::types::ToolDialect {
    fn from(d: ToolDialect) -> Self {
        match d {
            ToolDialect::Auto => Self::Auto,
            ToolDialect::None => Self::None,
            ToolDialect::OpenAiStructured => Self::OpenAiStructured,
            ToolDialect::Hermes => Self::Hermes,
            ToolDialect::Moonshot => Self::Moonshot,
            ToolDialect::DeepSeek => Self::DeepSeek,
            ToolDialect::Mistral => Self::Mistral,
            ToolDialect::Llama => Self::Llama,
            ToolDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<blazen_llm::types::ToolDialect> for ToolDialect {
    fn from(d: blazen_llm::types::ToolDialect) -> Self {
        use blazen_llm::types::ToolDialect as C;
        match d {
            C::Auto => Self::Auto,
            C::None => Self::None,
            C::OpenAiStructured => Self::OpenAiStructured,
            C::Hermes => Self::Hermes,
            C::Moonshot => Self::Moonshot,
            C::DeepSeek => Self::DeepSeek,
            C::Mistral => Self::Mistral,
            C::Llama => Self::Llama,
            C::Harmony => Self::Harmony,
        }
    }
}

/// How a model encodes REASONING / message channels when a gateway leaks the
/// native tokens as text instead of the structured reasoning field.
///
/// Mirrors `blazen_llm::types::MessageDialect`. `Auto` recovers only when the
/// structured reasoning is absent and a known marker parses.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum MessageDialect {
    /// Detect and recover reasoning/channels if present.
    Auto,
    /// Disable native message recovery.
    None,
    /// `<think>…</think>` reasoning tags (DeepSeek-R1 / QwQ / Qwen3 family).
    ThinkTags,
    /// GPT-OSS / Harmony `analysis`/`final` channels.
    Harmony,
}

impl From<MessageDialect> for blazen_llm::types::MessageDialect {
    fn from(d: MessageDialect) -> Self {
        match d {
            MessageDialect::Auto => Self::Auto,
            MessageDialect::None => Self::None,
            MessageDialect::ThinkTags => Self::ThinkTags,
            MessageDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<blazen_llm::types::MessageDialect> for MessageDialect {
    fn from(d: blazen_llm::types::MessageDialect) -> Self {
        use blazen_llm::types::MessageDialect as C;
        match d {
            C::Auto => Self::Auto,
            C::None => Self::None,
            C::ThinkTags => Self::ThinkTags,
            C::Harmony => Self::Harmony,
        }
    }
}

/// Streaming turn-framing tokens (stream start / stop).
///
/// Mirrors `blazen_llm::types::StreamDialect`. `stop_token` (the model's in-band
/// turn terminator, e.g. Moonshot `<|tool_calls_section_end|>`) ends streamed
/// accumulation and is sent to the model as a `stop` sequence.
#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct StreamDialect {
    /// Token that opens the model's turn / tool section in streamed content.
    pub start_token: Option<String>,
    /// Token that ends the model's turn in streamed content.
    pub stop_token: Option<String>,
}

impl From<StreamDialect> for blazen_llm::types::StreamDialect {
    fn from(d: StreamDialect) -> Self {
        Self {
            start_token: d.start_token,
            stop_token: d.stop_token,
        }
    }
}

impl From<blazen_llm::types::StreamDialect> for StreamDialect {
    fn from(d: blazen_llm::types::StreamDialect) -> Self {
        Self {
            start_token: d.start_token,
            stop_token: d.stop_token,
        }
    }
}

/// Per-kind wire [`ToolDialect`] / [`MessageDialect`] / [`StreamDialect`] selectors.
///
/// Mirrors `blazen_llm::types::Dialects`. Each field `None` = inherit (fall
/// back to the provider default, then `Auto`). On a request this overrides the
/// provider default per call; on a response it reports what was detected.
#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct Dialects {
    /// Tool-call encoding. `None` = inherit.
    pub tool: Option<ToolDialect>,
    /// Reasoning / message-channel encoding. `None` = inherit.
    pub message: Option<MessageDialect>,
    /// Streaming turn-framing tokens. `None` = inherit.
    pub stream: Option<StreamDialect>,
}

impl From<Dialects> for blazen_llm::types::Dialects {
    fn from(d: Dialects) -> Self {
        Self {
            tool: d.tool.map(Into::into),
            message: d.message.map(Into::into),
            stream: d.stream.map(Into::into),
        }
    }
}

impl From<blazen_llm::types::Dialects> for Dialects {
    fn from(d: blazen_llm::types::Dialects) -> Self {
        Self {
            tool: d.tool.map(Into::into),
            message: d.message.map(Into::into),
            stream: d.stream.map(Into::into),
        }
    }
}

/// A provider-agnostic chat completion request.
///
/// `system`, when set, is prepended as a `Role::System` message — equivalent
/// to building the message list with a leading system entry. Provided as a
/// convenience because most foreign callers think of the system prompt as a
/// request-level field, not a message.
#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct ModelRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Tool>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub top_p: Option<f64>,
    /// Optional model identifier to use for this request, overriding the
    /// provider's default model.
    pub model: Option<String>,
    /// Optional JSON Schema (encoded as a string) constraining the model's
    /// output. Passed through to upstream's `response_format` slot.
    pub response_format_json: Option<String>,
    /// Optional system prompt, prepended as a `system`-role message.
    pub system: Option<String>,
    /// Prompt/context caching policy. `None` is treated as
    /// [`CachePolicy::Auto`] (the default-on behavior), so existing callers
    /// that don't set this field keep working unchanged.
    pub cache: Option<CachePolicy>,
    /// Request-side reasoning / extended-thinking enable config. `None` leaves
    /// reasoning at the provider default. This is the REQUEST-side knob, not the
    /// RESPONSE-side reasoning trace.
    pub reasoning: Option<ReasoningConfig>,
    /// Per-request override of the wire [`Dialects`] used to recover native
    /// tool calls / reasoning from the response. `None` inherits the provider
    /// default (then `Auto`). Callers rarely need this.
    pub dialects: Option<Dialects>,
}

/// The result of a non-streaming chat completion.
///
/// `content` is the empty string when the provider returned no text (e.g.
/// the model emitted only tool calls). `finish_reason` is the empty string
/// when the provider didn't report one.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ModelResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
    pub model: String,
    pub usage: TokenUsage,
    /// The wire [`Dialects`] actually applied when assembling this response —
    /// reports which native dialect (if any) was detected and recovered.
    pub dialects: Dialects,
}

/// Response from an embedding model.
///
/// `embeddings[i]` is the vector for the `i`-th input string. Vectors are
/// `f64` for FFI uniformity (UniFFI doesn't expose `f32`); upstream `f32`
/// values widen losslessly.
#[derive(Debug, Clone, uniffi::Record)]
pub struct EmbeddingResponse {
    pub embeddings: Vec<Vec<f64>>,
    pub model: String,
    pub usage: TokenUsage,
}

// ---------------------------------------------------------------------------
// Conversions: wire-format <-> blazen_llm internal types
// ---------------------------------------------------------------------------

impl From<CoreTokenUsage> for TokenUsage {
    fn from(u: CoreTokenUsage) -> Self {
        Self {
            prompt_tokens: u64::from(u.prompt_tokens),
            completion_tokens: u64::from(u.completion_tokens),
            total_tokens: u64::from(u.total_tokens),
            cached_input_tokens: u64::from(u.cached_input_tokens),
            cache_creation_tokens: u64::from(u.cache_creation_tokens),
            reasoning_tokens: u64::from(u.reasoning_tokens),
        }
    }
}

impl From<CoreToolCall> for ToolCall {
    fn from(call: CoreToolCall) -> Self {
        Self {
            id: call.id,
            name: call.name,
            arguments_json: call.arguments.to_string(),
        }
    }
}

impl TryFrom<ToolCall> for CoreToolCall {
    type Error = BlazenError;
    fn try_from(call: ToolCall) -> Result<Self, Self::Error> {
        let arguments = if call.arguments_json.is_empty() {
            serde_json::Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_str(&call.arguments_json)?
        };
        Ok(Self {
            id: call.id,
            name: call.name,
            arguments,
        })
    }
}

/// Name a JSON value's kind for an error message.
fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string (is it double-encoded?)",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

impl From<CoreToolDefinition> for Tool {
    fn from(def: CoreToolDefinition) -> Self {
        Self {
            name: def.name,
            description: def.description,
            parameters_json: def.parameters.to_string(),
        }
    }
}

impl TryFrom<Tool> for CoreToolDefinition {
    type Error = BlazenError;
    fn try_from(tool: Tool) -> Result<Self, Self::Error> {
        // Well-formed JSON is necessary but not sufficient: every provider
        // requires `parameters` to be a JSON-Schema *object*. Checking the
        // top-level shape here turns the two mistakes foreign callers
        // actually make — handing over a bare properties array, or a schema
        // that was stringified twice — into a named local error instead of
        // an opaque provider 400 several hops later.
        //
        // Deliberately shallow: this validates the schema's envelope, not
        // the schema itself. Full JSON-Schema validation is a separate,
        // larger piece of work.
        let parameters = if tool.parameters_json.is_empty() {
            serde_json::Value::Object(serde_json::Map::new())
        } else {
            let parsed: serde_json::Value = serde_json::from_str(&tool.parameters_json)?;
            match parsed {
                // `null` round-trips from a `CoreToolDefinition` whose
                // `parameters` were never set; treat it as "no parameters".
                serde_json::Value::Null => serde_json::Value::Object(serde_json::Map::new()),
                serde_json::Value::Object(map) => {
                    if let Some(ty) = map.get("type").and_then(serde_json::Value::as_str)
                        && ty != "object"
                    {
                        return Err(BlazenError::Validation {
                            message: format!(
                                "tool '{}': parameters_json must describe an object schema, \
                                 got \"type\": \"{ty}\"",
                                tool.name
                            ),
                        });
                    }
                    serde_json::Value::Object(map)
                }
                other => {
                    return Err(BlazenError::Validation {
                        message: format!(
                            "tool '{}': parameters_json must be a JSON-Schema object, got {}",
                            tool.name,
                            json_kind(&other),
                        ),
                    });
                }
            }
        };
        Ok(Self {
            name: tool.name,
            description: tool.description,
            parameters,
        })
    }
}

/// Render a wire [`Media`] entry as an upstream [`CoreContentPart`].
///
/// Unknown `kind` strings collapse to an image part by default — this matches
/// the most permissive provider behaviour (image inputs are the widest-
/// supported modality) and avoids a hard error in callers that fat-finger
/// the kind string.
fn media_to_part(media: Media) -> CoreContentPart {
    let source = CoreImageSource::Base64 {
        data: media.data_base64,
    };
    let media_type = if media.mime_type.is_empty() {
        None
    } else {
        Some(media.mime_type.clone())
    };
    match media.kind.as_str() {
        "audio" => CoreContentPart::Audio(CoreAudioContent {
            source,
            media_type,
            duration_seconds: None,
        }),
        "video" => CoreContentPart::Video(CoreVideoContent {
            source,
            media_type,
            duration_seconds: None,
        }),
        _ => CoreContentPart::Image(CoreImageContent { source, media_type }),
    }
}

/// Render an upstream [`CoreContentPart`] back as a wire [`Media`] entry.
///
/// URL-backed sources are base64-of-the-URL-bytes is wrong, so we serialise
/// the source enum to JSON in `data_base64` when the source isn't already a
/// raw base64 payload. This preserves round-tripping for outbound responses
/// at the cost of foreign callers needing to inspect the prefix —
/// providers that emit multimodal output are rare today, so this is a
/// pragmatic loss.
fn part_to_media(part: &CoreContentPart) -> Option<Media> {
    let (kind, media_type, source) = match part {
        CoreContentPart::Image(img) => ("image", img.media_type.clone(), &img.source),
        CoreContentPart::Audio(a) => ("audio", a.media_type.clone(), &a.source),
        CoreContentPart::Video(v) => ("video", v.media_type.clone(), &v.source),
        CoreContentPart::Text { .. } | CoreContentPart::File(_) => return None,
    };
    let data_base64 = match source {
        CoreImageSource::Base64 { data } => data.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    Some(Media {
        kind: kind.to_owned(),
        mime_type: media_type.unwrap_or_default(),
        data_base64,
    })
}

fn role_from_str(role: &str) -> CoreRole {
    match role {
        "system" => CoreRole::System,
        "assistant" => CoreRole::Assistant,
        "tool" => CoreRole::Tool,
        _ => CoreRole::User,
    }
}

fn role_to_str(role: &CoreRole) -> &'static str {
    match role {
        CoreRole::System => "system",
        CoreRole::User => "user",
        CoreRole::Assistant => "assistant",
        CoreRole::Tool => "tool",
    }
}

impl TryFrom<ChatMessage> for CoreChatMessage {
    type Error = BlazenError;
    fn try_from(msg: ChatMessage) -> Result<Self, Self::Error> {
        let role = role_from_str(&msg.role);
        let content = if msg.media_parts.is_empty() {
            CoreMessageContent::Text(msg.content)
        } else {
            let mut parts = Vec::with_capacity(1 + msg.media_parts.len());
            if !msg.content.is_empty() {
                parts.push(CoreContentPart::Text { text: msg.content });
            }
            for media in msg.media_parts {
                parts.push(media_to_part(media));
            }
            CoreMessageContent::Parts(parts)
        };
        let tool_calls = msg
            .tool_calls
            .into_iter()
            .map(CoreToolCall::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            role,
            content,
            tool_call_id: msg.tool_call_id,
            name: msg.name,
            tool_calls,
            tool_result: None,
        })
    }
}

impl From<CoreChatMessage> for ChatMessage {
    fn from(msg: CoreChatMessage) -> Self {
        let role = role_to_str(&msg.role).to_owned();
        let (content, media_parts) = match msg.content {
            CoreMessageContent::Text(s) => (s, Vec::new()),
            CoreMessageContent::Image(img) => (
                String::new(),
                part_to_media(&CoreContentPart::Image(img))
                    .map(|m| vec![m])
                    .unwrap_or_default(),
            ),
            CoreMessageContent::Parts(parts) => {
                let mut text = String::new();
                let mut media = Vec::new();
                for part in parts {
                    match &part {
                        CoreContentPart::Text { text: t } => {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                        _ => {
                            if let Some(m) = part_to_media(&part) {
                                media.push(m);
                            }
                        }
                    }
                }
                (text, media)
            }
        };
        Self {
            role,
            content,
            media_parts,
            tool_calls: msg.tool_calls.into_iter().map(ToolCall::from).collect(),
            tool_call_id: msg.tool_call_id,
            name: msg.name,
        }
    }
}

impl TryFrom<ModelRequest> for CoreModelRequest {
    type Error = BlazenError;
    fn try_from(req: ModelRequest) -> Result<Self, Self::Error> {
        let mut messages: Vec<CoreChatMessage> = Vec::with_capacity(req.messages.len() + 1);
        if let Some(system) = req.system
            && !system.is_empty()
        {
            messages.push(CoreChatMessage::system(system));
        }
        for m in req.messages {
            messages.push(CoreChatMessage::try_from(m)?);
        }
        let tools = req
            .tools
            .into_iter()
            .map(CoreToolDefinition::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let response_format = match req.response_format_json {
            Some(s) if !s.is_empty() => Some(serde_json::from_str(&s)?),
            _ => None,
        };
        // f64 -> f32 narrowing is fine for sampling params (callers think in
        // 0.0-2.0 / 0.0-1.0 ranges); the cast preserves enough precision.
        Ok(Self {
            messages,
            tools,
            temperature: req.temperature.map(|t| t as f32),
            max_tokens: req.max_tokens,
            top_p: req.top_p.map(|p| p as f32),
            response_format,
            model: req.model,
            modalities: None,
            image_config: None,
            audio_config: None,
            tool_choice: None,
            // `None` -> `CachePolicy::Auto` (the default-on caching behavior).
            cache: req.cache.map(Into::into).unwrap_or_default(),
            // Request-side reasoning enable config; `None` leaves it unset so
            // the provider default applies.
            reasoning: req.reasoning.map(Into::into),
            // Per-request dialect override; `None` inherits the provider default.
            dialects: req.dialects.map(Into::into).unwrap_or_default(),
            ..Default::default()
        })
    }
}

impl From<CoreModelResponse> for ModelResponse {
    fn from(resp: CoreModelResponse) -> Self {
        Self {
            content: resp.content.unwrap_or_default(),
            tool_calls: resp.tool_calls.into_iter().map(ToolCall::from).collect(),
            finish_reason: resp.finish_reason.unwrap_or_default(),
            model: resp.model,
            usage: resp.usage.map(TokenUsage::from).unwrap_or_default(),
            dialects: resp.dialects.into(),
        }
    }
}

impl From<CoreModelRequest> for ModelRequest {
    fn from(req: CoreModelRequest) -> Self {
        // Preserve the message list verbatim — any leading system entry is just
        // another `CoreChatMessage::system`, and the forward `TryFrom` re-prepends
        // `system: Option<String>` on its own. Round-tripping the list keeps the
        // adapter symmetric without splitting/joining the system slot.
        let messages = req.messages.into_iter().map(ChatMessage::from).collect();
        let tools = req.tools.into_iter().map(Tool::from).collect();
        Self {
            messages,
            tools,
            temperature: req.temperature.map(f64::from),
            max_tokens: req.max_tokens,
            top_p: req.top_p.map(f64::from),
            model: req.model,
            response_format_json: req.response_format.as_ref().map(ToString::to_string),
            system: None,
            cache: Some(req.cache.into()),
            reasoning: req.reasoning.map(Into::into),
            dialects: Some(req.dialects.into()),
        }
    }
}

impl TryFrom<ModelResponse> for CoreModelResponse {
    type Error = BlazenError;
    fn try_from(resp: ModelResponse) -> Result<Self, Self::Error> {
        let tool_calls = resp
            .tool_calls
            .into_iter()
            .map(CoreToolCall::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let content = if resp.content.is_empty() {
            None
        } else {
            Some(resp.content)
        };
        let finish_reason = if resp.finish_reason.is_empty() {
            None
        } else {
            Some(resp.finish_reason)
        };
        // u64 -> u32 narrowing: the wire format widened these for FFI uniformity.
        // Saturate at u32::MAX on overflow rather than fail — token counts past
        // 4 billion mean a misreporting provider, not data we want to error on.
        let usage = Some(CoreTokenUsage {
            prompt_tokens: u32::try_from(resp.usage.prompt_tokens).unwrap_or(u32::MAX),
            completion_tokens: u32::try_from(resp.usage.completion_tokens).unwrap_or(u32::MAX),
            total_tokens: u32::try_from(resp.usage.total_tokens).unwrap_or(u32::MAX),
            reasoning_tokens: u32::try_from(resp.usage.reasoning_tokens).unwrap_or(u32::MAX),
            cached_input_tokens: u32::try_from(resp.usage.cached_input_tokens).unwrap_or(u32::MAX),
            cache_creation_tokens: u32::try_from(resp.usage.cache_creation_tokens)
                .unwrap_or(u32::MAX),
            audio_input_tokens: 0,
            audio_output_tokens: 0,
        });
        Ok(Self {
            content,
            tool_calls,
            reasoning: None,
            citations: Vec::new(),
            artifacts: Vec::new(),
            usage,
            model: resp.model,
            finish_reason,
            cost: None,
            timing: None,
            images: Vec::new(),
            audio: Vec::new(),
            videos: Vec::new(),
            metadata: serde_json::Value::Null,
            dialects: resp.dialects.into(),
        })
    }
}

impl From<CoreEmbeddingResponse> for EmbeddingResponse {
    fn from(resp: CoreEmbeddingResponse) -> Self {
        let embeddings = resp
            .embeddings
            .into_iter()
            .map(|v| v.into_iter().map(f64::from).collect())
            .collect();
        Self {
            embeddings,
            model: resp.model,
            usage: resp.usage.map(TokenUsage::from).unwrap_or_default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(parameters_json: &str) -> Tool {
        Tool {
            name: "get_weather".to_owned(),
            description: "Look up the weather".to_owned(),
            parameters_json: parameters_json.to_owned(),
        }
    }

    #[test]
    fn object_schema_is_accepted() {
        let def = CoreToolDefinition::try_from(tool(
            r#"{"type":"object","properties":{"city":{"type":"string"}}}"#,
        ))
        .expect("an object schema is valid");
        assert_eq!(def.name, "get_weather");
        assert_eq!(def.parameters["properties"]["city"]["type"], "string");
    }

    /// A schema with no explicit `type` is still an object schema.
    #[test]
    fn untyped_object_schema_is_accepted() {
        let def = CoreToolDefinition::try_from(tool(r#"{"properties":{}}"#)).expect("valid");
        assert!(def.parameters.is_object());
    }

    /// Empty and `null` both mean "this tool takes no parameters" and must
    /// keep round-tripping from `From<CoreToolDefinition> for Tool`.
    #[test]
    fn empty_and_null_become_an_empty_object() {
        for src in ["", "null"] {
            let def = CoreToolDefinition::try_from(tool(src)).expect("valid");
            assert_eq!(def.parameters, serde_json::json!({}));
        }
        let round_tripped = Tool::from(CoreToolDefinition {
            name: "t".to_owned(),
            description: String::new(),
            parameters: serde_json::Value::Null,
        });
        assert!(CoreToolDefinition::try_from(round_tripped).is_ok());
    }

    /// Well-formed JSON that is not an object schema is the gap this check
    /// closes — previously it sailed through to an opaque provider 400.
    #[test]
    fn non_object_schema_is_rejected() {
        for src in [r#"[{"city":"string"}]"#, "42", r#""{\"type\":\"object\"}""#] {
            let err = CoreToolDefinition::try_from(tool(src))
                .expect_err("a non-object schema must be rejected");
            assert!(
                matches!(&err, BlazenError::Validation { message } if message.contains("get_weather")),
                "expected a named validation error, got {err:?}"
            );
        }
    }

    /// An object that declares a non-object `type` is equally wrong.
    #[test]
    fn wrong_declared_type_is_rejected() {
        let err = CoreToolDefinition::try_from(tool(r#"{"type":"array","items":{}}"#))
            .expect_err("type must be object");
        assert!(
            matches!(&err, BlazenError::Validation { message } if message.contains("\"type\": \"array\"")),
            "expected the declared type in the message, got {err:?}"
        );
    }

    /// Malformed JSON keeps failing at the parse step, not the shape step.
    #[test]
    fn malformed_json_still_fails() {
        assert!(CoreToolDefinition::try_from(tool("{not json")).is_err());
    }
}
