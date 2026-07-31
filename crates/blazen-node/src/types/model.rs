//! Completion response and options types, plus the `build_response` helper.

use napi_derive::napi;

use blazen_llm::types::ModelResponse;

use super::artifact::JsArtifact;
use super::citation::JsCitation;
use super::model_request::JsDialects;
use super::reasoning::JsReasoningTrace;
use crate::generated::{
    JsGeneratedAudio, JsGeneratedImage, JsGeneratedVideo, JsRequestTiming, JsTokenUsage,
    JsToolCall, JsToolDefinition,
};

/// The result of a chat completion.
#[napi(object)]
pub struct JsModelResponse {
    pub content: Option<String>,
    #[napi(js_name = "toolCalls")]
    pub tool_calls: Vec<JsToolCall>,
    pub usage: Option<JsTokenUsage>,
    pub model: String,
    #[napi(js_name = "finishReason")]
    pub finish_reason: Option<String>,
    pub cost: Option<f64>,
    pub timing: Option<JsRequestTiming>,
    pub images: Vec<JsGeneratedImage>,
    pub audio: Vec<JsGeneratedAudio>,
    pub videos: Vec<JsGeneratedVideo>,
    pub reasoning: Option<JsReasoningTrace>,
    pub citations: Vec<JsCitation>,
    pub artifacts: Vec<JsArtifact>,
    pub metadata: serde_json::Value,
    /// The wire **dialects** actually applied/detected for this response (how
    /// the model encoded tool calls / message channels). See [`JsDialects`].
    pub dialects: JsDialects,
}

/// Options for a chat completion request.
#[napi(object)]
pub struct JsModelOptions {
    pub temperature: Option<f64>,
    #[napi(js_name = "maxTokens")]
    pub max_tokens: Option<i64>,
    #[napi(js_name = "topP")]
    pub top_p: Option<f64>,
    pub model: Option<String>,
    pub tools: Option<Vec<JsToolDefinition>>,
    /// JSON Schema for structured output / response format.
    #[napi(js_name = "responseFormat")]
    pub response_format: Option<serde_json::Value>,
    /// Prompt-caching policy for the request. Accepts either a
    /// [`CachePolicy`](crate::cache::JsCachePolicy) instance (via
    /// `CachePolicy.auto()` / `.off()` / `.explicit(n)` / `.handle(id)`) or a
    /// plain tagged object such as `{ kind: "explicit", breakpoints: 2 }` /
    /// `{ kind: "handle", id: "cachedContents/abc" }`. Defaults to
    /// `CachePolicy.auto()` (caching on where the provider supports it) when
    /// omitted. See [`crate::cache::js_value_to_cache_policy`].
    pub cache: Option<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Helper: build a JsModelResponse from the internal type
// ---------------------------------------------------------------------------

pub(crate) fn build_response(response: ModelResponse) -> JsModelResponse {
    JsModelResponse {
        content: response.content,
        tool_calls: response.tool_calls.into_iter().map(Into::into).collect(),
        usage: response.usage.map(Into::into),
        model: response.model,
        finish_reason: response.finish_reason,
        cost: response.cost,
        timing: response.timing.map(Into::into),
        images: response.images.into_iter().map(Into::into).collect(),
        audio: response.audio.into_iter().map(Into::into).collect(),
        videos: response.videos.into_iter().map(Into::into).collect(),
        reasoning: response.reasoning.as_ref().map(JsReasoningTrace::from),
        citations: response.citations.iter().map(JsCitation::from).collect(),
        artifacts: response.artifacts.iter().map(JsArtifact::from).collect(),
        metadata: response.metadata,
        dialects: response.dialects.into(),
    }
}
