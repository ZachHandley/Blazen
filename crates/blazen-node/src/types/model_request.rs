//! Typed mirrors of [`blazen_llm::ModelRequest`],
//! [`blazen_llm::StructuredResponse`], [`blazen_llm::types::MessageContent`],
//! and [`blazen_llm::types::FileContent`].
//!
//! Adds plain-data shapes for callers who want to construct request
//! envelopes outside the [`crate::providers::JsModel`] factory
//! methods, plus the file-content variant the existing
//! [`crate::types::message`] module did not surface.

use napi_derive::napi;

use blazen_llm::ModelRequest as RustModelRequest;
use blazen_llm::types::{
    ChatMessage as RustChatMessage, Dialects as RustDialects, FileContent as RustFileContent,
    MessageDialect as RustMessageDialect, ReasoningConfig as RustReasoningConfig,
    ReasoningEffort as RustReasoningEffort, ToolDefinition as RustToolDefinition,
    ToolDialect as RustToolDialect,
};

use super::artifact::JsArtifact;
use super::citation::JsCitation;
use super::message::{JsContentPart, JsImageSource, rust_source_to_js};
use super::reasoning::JsReasoningTrace;
use crate::generated::{JsRequestTiming, JsTokenUsage, JsToolDefinition};

// ---------------------------------------------------------------------------
// JsFileContent
// ---------------------------------------------------------------------------

/// File / document content (PDF, generic file, etc.) for multimodal
/// messages. Mirrors [`blazen_llm::types::FileContent`].
#[napi(object, js_name = "FileContent")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JsFileContent {
    /// The source of the file data.
    pub source: JsImageSource,
    /// The MIME type of the file (e.g. `"application/pdf"`).
    #[napi(js_name = "mediaType")]
    pub media_type: String,
    /// An optional filename for display purposes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
}

impl From<&RustFileContent> for JsFileContent {
    fn from(f: &RustFileContent) -> Self {
        Self {
            source: rust_source_to_js(&f.source),
            media_type: f.media_type.clone(),
            filename: f.filename.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// JsMessageContent
// ---------------------------------------------------------------------------

/// Tagged-union mirror of [`blazen_llm::types::MessageContent`].
///
/// `kind` is one of:
/// - `"text"` -- `text` is populated with the string content.
/// - `"image"` -- `image` is populated with the [`JsContentPart`] image.
/// - `"parts"` -- `parts` is populated with the multi-part content list.
#[napi(object, js_name = "MessageContent")]
pub struct JsMessageContent {
    /// Discriminant: `"text"`, `"image"`, or `"parts"`.
    pub kind: String,
    /// Plain text body. Required for `kind: "text"`.
    pub text: Option<String>,
    /// Single image content. Required for `kind: "image"`.
    pub image: Option<JsContentPart>,
    /// Multi-part content. Required for `kind: "parts"`.
    pub parts: Option<Vec<JsContentPart>>,
}

// ---------------------------------------------------------------------------
// JsReasoningEffort / JsReasoningConfig (REQUEST side)
// ---------------------------------------------------------------------------

/// Reasoning effort level for a request.
///
/// Mirrors [`blazen_llm::types::ReasoningEffort`]. Maps to the `OpenAI`
/// o-series `reasoning_effort` knob; providers without a discrete effort knob
/// may translate this to an approximate token budget instead.
#[napi(string_enum, js_name = "ReasoningEffort")]
pub enum JsReasoningEffort {
    /// Smallest amount of reasoning the provider supports.
    #[napi(value = "minimal")]
    Minimal,
    /// Low reasoning effort.
    #[napi(value = "low")]
    Low,
    /// Medium reasoning effort.
    #[napi(value = "medium")]
    Medium,
    /// High reasoning effort.
    #[napi(value = "high")]
    High,
}

impl From<JsReasoningEffort> for RustReasoningEffort {
    fn from(e: JsReasoningEffort) -> Self {
        match e {
            JsReasoningEffort::Minimal => Self::Minimal,
            JsReasoningEffort::Low => Self::Low,
            JsReasoningEffort::Medium => Self::Medium,
            JsReasoningEffort::High => Self::High,
        }
    }
}

/// Provider-agnostic knobs to ENABLE model reasoning / extended thinking on a
/// request (the REQUEST-side counterpart of the response `ReasoningTrace`).
///
/// Mirrors [`blazen_llm::types::ReasoningConfig`]. Each provider's body
/// builder translates the populated fields into that provider's wire form:
///
/// - `effort` maps to `OpenAI` o-series `reasoning_effort`.
/// - `budgetTokens` maps to Anthropic `thinking.budget_tokens` and Gemini
///   `thinkingConfig.thinkingBudget`.
/// - `enabled` is an explicit on/off switch; omit it (or pass `null`) to use
///   the provider default.
///
/// All fields are optional; an empty config requests no reasoning changes.
#[napi(object, js_name = "ReasoningConfig")]
pub struct JsReasoningConfig {
    /// Reasoning effort level (maps to `OpenAI` o-series `reasoning_effort`).
    pub effort: Option<JsReasoningEffort>,
    /// Thinking-token budget (maps to Anthropic `thinking.budget_tokens` and
    /// Gemini `thinkingConfig.thinkingBudget`).
    #[napi(js_name = "budgetTokens")]
    pub budget_tokens: Option<u32>,
    /// Explicit on/off switch for reasoning. `null` / `undefined` = provider
    /// default.
    pub enabled: Option<bool>,
}

impl From<JsReasoningConfig> for RustReasoningConfig {
    fn from(c: JsReasoningConfig) -> Self {
        Self {
            effort: c.effort.map(Into::into),
            budget_tokens: c.budget_tokens,
            enabled: c.enabled,
        }
    }
}

// ---------------------------------------------------------------------------
// JsToolDialect / JsMessageDialect / JsDialects (wire dialects)
// ---------------------------------------------------------------------------

/// How a model encodes **tool calls** in its output.
///
/// Mirrors [`blazen_llm::types::ToolDialect`]. Only consulted when the
/// structured `OpenAI` `tool_calls` array comes back empty; a turn that already
/// returns structured tool calls is never touched.
#[napi(string_enum, js_name = "ToolDialect")]
pub enum JsToolDialect {
    /// Detect the dialect from the content's marker tokens and recover tool
    /// calls if any are found (the safe default).
    #[napi(value = "auto")]
    Auto,
    /// Disable native tool-call recovery entirely (trust the structured field).
    #[napi(value = "none")]
    None,
    /// The provider correctly returns structured `OpenAI` `tool_calls`; no native
    /// recovery is attempted.
    #[napi(value = "open_ai_structured")]
    OpenAiStructured,
    /// Hermes / Qwen2.5 / Qwen3 style: `<tool_call>{"name","arguments"}</tool_call>`.
    #[napi(value = "hermes")]
    Hermes,
    /// Moonshot / Kimi K2 style: `<|tool_calls_section_begin|>…functions.NAME:IDX…`.
    #[napi(value = "moonshot")]
    Moonshot,
    /// `DeepSeek` V3 / R1 style: `<｜tool▁calls▁begin｜>…<｜tool▁sep｜>…` (fullwidth tokens).
    #[napi(value = "deep_seek")]
    DeepSeek,
    /// Mistral style: `[TOOL_CALLS]` + a JSON array of `{"name","arguments"}`.
    #[napi(value = "mistral")]
    Mistral,
    /// Llama 3.1 style: `<|python_tag|>{"name","parameters"}`.
    #[napi(value = "llama")]
    Llama,
    /// GPT-OSS / `OpenAI` Harmony style: `<|channel|>commentary to=functions.NAME…<|call|>`.
    #[napi(value = "harmony")]
    Harmony,
}

impl From<JsToolDialect> for RustToolDialect {
    fn from(d: JsToolDialect) -> Self {
        match d {
            JsToolDialect::Auto => Self::Auto,
            JsToolDialect::None => Self::None,
            JsToolDialect::OpenAiStructured => Self::OpenAiStructured,
            JsToolDialect::Hermes => Self::Hermes,
            JsToolDialect::Moonshot => Self::Moonshot,
            JsToolDialect::DeepSeek => Self::DeepSeek,
            JsToolDialect::Mistral => Self::Mistral,
            JsToolDialect::Llama => Self::Llama,
            JsToolDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<RustToolDialect> for JsToolDialect {
    fn from(d: RustToolDialect) -> Self {
        match d {
            RustToolDialect::Auto => Self::Auto,
            RustToolDialect::None => Self::None,
            RustToolDialect::OpenAiStructured => Self::OpenAiStructured,
            RustToolDialect::Hermes => Self::Hermes,
            RustToolDialect::Moonshot => Self::Moonshot,
            RustToolDialect::DeepSeek => Self::DeepSeek,
            RustToolDialect::Mistral => Self::Mistral,
            RustToolDialect::Llama => Self::Llama,
            RustToolDialect::Harmony => Self::Harmony,
        }
    }
}

/// How a model encodes **reasoning / message channels** in its output.
///
/// Mirrors [`blazen_llm::types::MessageDialect`]. Only consulted when the
/// structured `reasoning` trace is absent; a response that already carries
/// structured reasoning is never touched.
#[napi(string_enum, js_name = "MessageDialect")]
pub enum JsMessageDialect {
    /// Detect and recover reasoning/channels from marker tokens if present.
    #[napi(value = "auto")]
    Auto,
    /// Disable native message recovery entirely.
    #[napi(value = "none")]
    None,
    /// `DeepSeek`-R1 / `QwQ` / Qwen3 style `<think>…</think>` reasoning tags.
    #[napi(value = "think_tags")]
    ThinkTags,
    /// GPT-OSS / `OpenAI` Harmony channels: `analysis` → reasoning, `final` →
    /// content, `commentary` → tool calls.
    #[napi(value = "harmony")]
    Harmony,
}

impl From<JsMessageDialect> for RustMessageDialect {
    fn from(d: JsMessageDialect) -> Self {
        match d {
            JsMessageDialect::Auto => Self::Auto,
            JsMessageDialect::None => Self::None,
            JsMessageDialect::ThinkTags => Self::ThinkTags,
            JsMessageDialect::Harmony => Self::Harmony,
        }
    }
}

impl From<RustMessageDialect> for JsMessageDialect {
    fn from(d: RustMessageDialect) -> Self {
        match d {
            RustMessageDialect::Auto => Self::Auto,
            RustMessageDialect::None => Self::None,
            RustMessageDialect::ThinkTags => Self::ThinkTags,
            RustMessageDialect::Harmony => Self::Harmony,
        }
    }
}

/// Streaming turn-framing tokens (stream start / stop).
///
/// Mirrors [`blazen_llm::types::StreamDialect`]. `stopToken` (the model's
/// in-band turn terminator, e.g. Moonshot `<|tool_calls_section_end|>`) ends
/// streamed accumulation and is sent to the model as a `stop` sequence.
#[napi(object, js_name = "StreamDialect")]
pub struct JsStreamDialect {
    /// Token that opens the model's turn / tool section in streamed content.
    pub start_token: Option<String>,
    /// Token that ends the model's turn in streamed content.
    pub stop_token: Option<String>,
}

impl From<JsStreamDialect> for blazen_llm::types::StreamDialect {
    fn from(d: JsStreamDialect) -> Self {
        Self {
            start_token: d.start_token,
            stop_token: d.stop_token,
        }
    }
}

impl From<blazen_llm::types::StreamDialect> for JsStreamDialect {
    fn from(d: blazen_llm::types::StreamDialect) -> Self {
        Self {
            start_token: d.start_token,
            stop_token: d.stop_token,
        }
    }
}

/// A bundle of per-kind wire-[dialect](JsToolDialect) selectors.
///
/// Mirrors [`blazen_llm::types::Dialects`]. Each field is `null` /
/// `undefined` = "inherit" (fall back to the provider default, then to
/// `auto`). On a [`JsModelRequest`] this is the per-call override; on a
/// response it reports the dialect that was actually applied/detected.
#[napi(object, js_name = "Dialects")]
pub struct JsDialects {
    /// Tool-call encoding. `null` / `undefined` = inherit.
    pub tool: Option<JsToolDialect>,
    /// Reasoning / message-channel encoding. `null` / `undefined` = inherit.
    pub message: Option<JsMessageDialect>,
    /// Streaming turn-framing tokens. `null` / `undefined` = inherit.
    pub stream: Option<JsStreamDialect>,
}

impl From<JsDialects> for RustDialects {
    fn from(d: JsDialects) -> Self {
        Self {
            tool: d.tool.map(Into::into),
            message: d.message.map(Into::into),
            stream: d.stream.map(Into::into),
        }
    }
}

impl From<RustDialects> for JsDialects {
    fn from(d: RustDialects) -> Self {
        Self {
            tool: d.tool.map(Into::into),
            message: d.message.map(Into::into),
            stream: d.stream.map(Into::into),
        }
    }
}

// ---------------------------------------------------------------------------
// JsModelRequest
// ---------------------------------------------------------------------------

/// Provider-agnostic request for a chat completion.
///
/// Mirrors [`blazen_llm::ModelRequest`]. Most callers reach for the
/// [`crate::providers::JsModel`] factory + per-call options
/// path; this typed shape exists for callers who need to build a request
/// envelope explicitly (e.g. forwarding the same request through multiple
/// middleware layers).
#[napi(object, js_name = "ModelRequest")]
pub struct JsModelRequest {
    /// The conversation history as JSON-serialized `ChatMessage` values.
    ///
    /// Each entry must round-trip through `serde_json` into a Rust
    /// [`blazen_llm::ChatMessage`]. Use the `ChatMessage` class to build
    /// these in JS.
    pub messages: Vec<serde_json::Value>,
    /// Tools available for the model to invoke.
    pub tools: Option<Vec<JsToolDefinition>>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Maximum number of tokens to generate.
    #[napi(js_name = "maxTokens")]
    pub max_tokens: Option<u32>,
    /// Nucleus sampling parameter.
    #[napi(js_name = "topP")]
    pub top_p: Option<f64>,
    /// JSON-encoded response format hint (raw, matching the `OpenAI` shape
    /// or the typed [`crate::types::JsResponseFormat`] when serialized).
    #[napi(js_name = "responseFormat")]
    pub response_format: Option<serde_json::Value>,
    /// Override the provider's default model for this request.
    pub model: Option<String>,
    /// Output modalities (e.g., `["text"]`, `["image", "text"]`).
    pub modalities: Option<Vec<String>>,
    /// Image generation configuration (model-specific).
    #[napi(js_name = "imageConfig")]
    pub image_config: Option<serde_json::Value>,
    /// Audio output configuration (voice, format, etc.).
    #[napi(js_name = "audioConfig")]
    pub audio_config: Option<serde_json::Value>,
    /// Provider-agnostic reasoning / extended-thinking configuration to ENABLE
    /// on this request. `null` / `undefined` means no reasoning configuration
    /// was requested (use the provider default). Each provider's body builder
    /// translates a populated [`JsReasoningConfig`] into its wire form.
    pub reasoning: Option<JsReasoningConfig>,
    /// Per-request override of the wire **dialects** (how the model encodes tool
    /// calls / message channels) to recover from native output. `null` /
    /// `undefined` means inherit the provider default (which itself defaults to
    /// `auto` detection). See [`JsDialects`].
    pub dialects: Option<JsDialects>,
}

impl JsModelRequest {
    /// Convert this typed request envelope into the core
    /// [`blazen_llm::ModelRequest`].
    ///
    /// `messages` are deserialized from their JSON-serialized `ChatMessage`
    /// form, `tools` are mapped through their generated `From` impl, and the
    /// REQUEST-side [`reasoning`](Self::reasoning) config is wired into
    /// `core.reasoning` and the [`dialects`](Self::dialects) override into
    /// `core.dialects` (an unset bundle becomes the default all-inherit
    /// `Dialects`).
    ///
    /// # Errors
    ///
    /// Returns an error if any `messages` entry fails to deserialize into a
    /// [`blazen_llm::ChatMessage`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_core(self) -> napi::Result<RustModelRequest> {
        let messages = self
            .messages
            .into_iter()
            .map(|m| {
                serde_json::from_value::<RustChatMessage>(m).map_err(|e| {
                    napi::Error::from_reason(format!("invalid ChatMessage in request: {e}"))
                })
            })
            .collect::<napi::Result<Vec<_>>>()?;

        let mut core = RustModelRequest::new(messages);
        if let Some(tools) = self.tools {
            core.tools = tools.into_iter().map(RustToolDefinition::from).collect();
        }
        core.temperature = self.temperature.map(|t| t as f32);
        core.max_tokens = self.max_tokens;
        core.top_p = self.top_p.map(|t| t as f32);
        core.response_format = self.response_format;
        core.model = self.model;
        core.modalities = self.modalities;
        core.image_config = self.image_config;
        core.audio_config = self.audio_config;
        core.reasoning = self.reasoning.map(Into::into);
        core.dialects = self.dialects.map(Into::into).unwrap_or_default();
        Ok(core)
    }
}

// ---------------------------------------------------------------------------
// JsStructuredResponse
// ---------------------------------------------------------------------------

/// Result of a structured-output extraction call.
///
/// Mirrors [`blazen_llm::types::StructuredResponse`]. The extracted typed
/// data is exposed as `data: serde_json::Value` for JS interop -- callers
/// can `JSON.parse` further or pass it through a typed Zod/io-ts schema.
#[napi(object, js_name = "StructuredResponse")]
pub struct JsStructuredResponse {
    /// The extracted structured data.
    pub data: serde_json::Value,
    /// Token usage statistics.
    pub usage: Option<JsTokenUsage>,
    /// The model that produced this response.
    pub model: String,
    /// Estimated cost in USD.
    pub cost: Option<f64>,
    /// Request timing.
    pub timing: Option<JsRequestTiming>,
    /// Provider-specific metadata.
    pub metadata: serde_json::Value,
    /// Chain-of-thought / extended-thinking trace, if exposed by the provider.
    pub reasoning: Option<JsReasoningTrace>,
    /// Citations backing the model's response.
    pub citations: Vec<JsCitation>,
    /// Typed artifacts extracted from or returned by the model.
    pub artifacts: Vec<JsArtifact>,
}

impl<T: serde::Serialize> From<blazen_llm::types::StructuredResponse<T>> for JsStructuredResponse {
    fn from(r: blazen_llm::types::StructuredResponse<T>) -> Self {
        Self {
            data: serde_json::to_value(&r.data).unwrap_or(serde_json::Value::Null),
            usage: r.usage.map(Into::into),
            model: r.model,
            cost: r.cost,
            timing: r.timing.map(Into::into),
            metadata: r.metadata,
            reasoning: r.reasoning.as_ref().map(JsReasoningTrace::from),
            citations: r.citations.iter().map(JsCitation::from).collect(),
            artifacts: r.artifacts.iter().map(JsArtifact::from).collect(),
        }
    }
}
