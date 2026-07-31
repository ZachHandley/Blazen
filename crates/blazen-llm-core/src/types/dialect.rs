//! Wire **dialects** — how a model encodes tool calls and message channels when
//! a gateway does not use the structured `OpenAI` fields.
//!
//! The one universal wire format is the structured `OpenAI` JSON (`tool_calls`
//! array, `reasoning_content`). But many OpenAI-compatible gateways that don't
//! run server-side output parsing leak the model's **native** control tokens as
//! plain text into `content` instead — e.g. `AtlasCloud` serving
//! `moonshotai/kimi-k2.6` emits `<|tool_calls_section_begin|>…` as text, and the
//! DeepSeek-R1 / Qwen3 family emit `<think>…</think>` reasoning inline. Each
//! model family bakes its own tokens into its chat template; there is no single
//! native format.
//!
//! A [`Dialect`](ToolDialect) tells Blazen which of those native encodings a
//! response may be in, so it can recover the structured fields. The whole
//! industry converges on the same shape — a registry of per-format parsers,
//! auto-selected (vLLM `ToolParserManager` / `ReasoningParserManager`, `SGLang`,
//! llama.cpp `common_chat`). Blazen mirrors that: [`Dialects`] is a bundle of
//! per-kind dialect selectors, each defaulting to [`Auto`](ToolDialect::Auto)
//! (detect-and-recover). It is set once on the provider (so callers never have
//! to think about it) and overridable per-request via
//! [`ModelRequest::with_dialects`](crate::types::ModelRequest::with_dialects);
//! the dialect actually applied is surfaced on
//! [`ModelResponse::dialects`](crate::types::ModelResponse).
//!
//! Adding a new kind (e.g. an image-encoding dialect) is a three-step recipe:
//! add the per-kind enum here, add a field to [`Dialects`], and add a recover
//! function in `providers::dialect_recover`.

use serde::{Deserialize, Serialize};

/// How a model encodes **tool calls** in its output.
///
/// Only consulted when the structured `OpenAI` `tool_calls` array comes back
/// empty; a turn that already returns structured tool calls is never touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum ToolDialect {
    /// Detect the dialect from the content's marker tokens and recover tool
    /// calls if any are found. The safe default: a no-op unless structured tool
    /// calls are absent *and* a known native marker actually parses.
    #[default]
    Auto,
    /// Disable native tool-call recovery entirely (trust the structured field).
    None,
    /// The provider correctly returns structured `OpenAI` `tool_calls`; no native
    /// recovery is attempted. (Equivalent to [`None`](Self::None) in effect,
    /// but names the intent.)
    OpenAiStructured,
    /// Hermes / Qwen2.5 / Qwen3 style: `<tool_call>{"name","arguments"}</tool_call>`.
    Hermes,
    /// Moonshot / Kimi K2 style: `<|tool_calls_section_begin|>…functions.NAME:IDX…`.
    Moonshot,
    /// `DeepSeek` V3 / R1 style: `<｜tool▁calls▁begin｜>…<｜tool▁sep｜>…` (fullwidth tokens).
    DeepSeek,
    /// Mistral style: `[TOOL_CALLS]` + a JSON array of `{"name","arguments"}`.
    Mistral,
    /// Llama 3.1 style: `<|python_tag|>{"name","parameters"}`.
    Llama,
    /// GPT-OSS / `OpenAI` Harmony style: `<|channel|>commentary to=functions.NAME…<|call|>`.
    Harmony,
}

/// How a model encodes **reasoning / message channels** in its output.
///
/// Only consulted when the structured `reasoning` trace is absent; a response
/// that already carries structured reasoning is never touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum MessageDialect {
    /// Detect and recover reasoning/channels from marker tokens if present.
    /// No-op unless structured reasoning is absent and a known marker parses.
    #[default]
    Auto,
    /// Disable native message recovery entirely.
    None,
    /// DeepSeek-R1 / `QwQ` / Qwen3 style `<think>…</think>` reasoning tags (also
    /// the `<thinking>` / `<reasoning>` aliases), including the implicit-open
    /// case where only the closing tag appears.
    ThinkTags,
    /// GPT-OSS / `OpenAI` Harmony channels: `analysis` → reasoning, `final` →
    /// content, `commentary` → tool calls.
    Harmony,
}

/// Streaming **framing** — the tokens that bound a turn in *streamed* content.
///
/// Some OpenAI-compatible gateways (e.g. `AtlasCloud` serving Moonshot Kimi)
/// stream a model's native tool-call/turn markers as plain `content` and keep
/// the connection alive with comment/keep-alive lines, dropping or delaying the
/// `data: [DONE]` sentinel — so a completion that has actually finished keeps
/// the accumulation loop awaiting bytes forever. Naming the turn's **stop
/// token** here lets Blazen (a) end accumulation the moment it appears in the
/// streamed content and (b) send it to the model as a `stop` sequence so the
/// server halts there. A `start_token` names the opening marker for symmetry.
///
/// `None` on either field = inherit (provider default, else derive from the
/// [`tool`](Dialects::tool) dialect's known terminal). Set the fields directly
/// on a provider (via codegen) or per request for a novel model.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct StreamDialect {
    /// Token that opens the model's turn / tool section in streamed content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_token: Option<String>,
    /// Token that ends the model's turn in streamed content. Its appearance
    /// ends SSE accumulation, and it is sent to the model as a `stop` sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_token: Option<String>,
}

/// A bundle of per-kind [dialect](ToolDialect) selectors.
///
/// Each field is `None` = "inherit" (fall back to the provider default, then to
/// [`Auto`](ToolDialect::Auto)). On a [`ModelRequest`](crate::types::ModelRequest)
/// this is the per-call override; on a
/// [`ModelResponse`](crate::types::ModelResponse) it reports the dialect that
/// was actually applied/detected. On a provider it is the default that requests
/// inherit from.
///
/// This is the extension seam for the framework: a new dialect kind is one more
/// field here (`tool`, `message`, `stream`, …).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct Dialects {
    /// Tool-call encoding. `None` = inherit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<ToolDialect>,
    /// Reasoning / message-channel encoding. `None` = inherit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<MessageDialect>,
    /// Streaming turn-framing tokens (stream start/stop). `None` = inherit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<StreamDialect>,
}

impl Dialects {
    /// Construct an empty (all-inherit) bundle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tool: None,
            message: None,
            stream: None,
        }
    }

    /// Set the tool dialect.
    #[must_use]
    pub const fn with_tool(mut self, dialect: ToolDialect) -> Self {
        self.tool = Some(dialect);
        self
    }

    /// Set the message dialect.
    #[must_use]
    pub const fn with_message(mut self, dialect: MessageDialect) -> Self {
        self.message = Some(dialect);
        self
    }

    /// Set the streaming turn-framing tokens (start/stop).
    #[must_use]
    pub fn with_stream(mut self, stream: StreamDialect) -> Self {
        self.stream = Some(stream);
        self
    }

    /// `true` when nothing is set (every kind inherits) — used to skip
    /// serialization so an unset bundle doesn't emit `{}` on the wire.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tool.is_none() && self.message.is_none() && self.stream.is_none()
    }

    /// Fill any unset kind from `fallback`, returning the merged bundle.
    ///
    /// Used to resolve a request's overrides against a provider's defaults:
    /// `request.dialects.or(provider_default)`.
    #[must_use]
    pub fn or(self, fallback: Self) -> Self {
        Self {
            tool: self.tool.or(fallback.tool),
            message: self.message.or(fallback.message),
            stream: self.stream.or(fallback.stream),
        }
    }

    /// The effective tool dialect (set value, else [`Auto`](ToolDialect::Auto)).
    #[must_use]
    pub fn tool(&self) -> ToolDialect {
        self.tool.unwrap_or_default()
    }

    /// The effective message dialect (set value, else [`Auto`](MessageDialect::Auto)).
    #[must_use]
    pub fn message(&self) -> MessageDialect {
        self.message.unwrap_or_default()
    }

    /// The effective stream **stop** token (turn terminator), if configured —
    /// ends SSE accumulation and is sent to the model as a `stop` sequence.
    #[must_use]
    pub fn stream_stop_token(&self) -> Option<&str> {
        self.stream.as_ref().and_then(|s| s.stop_token.as_deref())
    }

    /// The effective stream **start** token, if configured.
    #[must_use]
    pub fn stream_start_token(&self) -> Option<&str> {
        self.stream.as_ref().and_then(|s| s.start_token.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_empty_and_inherits_to_auto() {
        let d = Dialects::default();
        assert!(d.is_empty());
        assert_eq!(d.tool(), ToolDialect::Auto);
        assert_eq!(d.message(), MessageDialect::Auto);
    }

    #[test]
    fn or_fills_from_fallback_but_request_wins() {
        let request = Dialects::new().with_tool(ToolDialect::Moonshot);
        let provider = Dialects::new()
            .with_tool(ToolDialect::Hermes)
            .with_message(MessageDialect::ThinkTags);
        let merged = request.or(provider);
        // request override wins for tool; provider default fills message.
        assert_eq!(merged.tool(), ToolDialect::Moonshot);
        assert_eq!(merged.message(), MessageDialect::ThinkTags);
    }

    #[test]
    fn serde_round_trips_snake_case() {
        let d = Dialects::new()
            .with_tool(ToolDialect::DeepSeek)
            .with_message(MessageDialect::Harmony);
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(json, r#"{"tool":"deep_seek","message":"harmony"}"#);
        let back: Dialects = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn empty_bundle_serializes_without_fields() {
        let json = serde_json::to_string(&Dialects::default()).unwrap();
        assert_eq!(json, "{}");
    }
}
