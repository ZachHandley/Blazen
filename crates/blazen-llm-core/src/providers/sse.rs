//! Shared SSE (Server-Sent Events) parser for OpenAI-compatible streaming
//! responses.
//!
//! The `OpenAI` SSE protocol sends lines of the form `data: <json>` separated
//! by blank lines. The special value `data: [DONE]` signals the end of the
//! stream. This parser is reused by the OpenAI-compatible provider, the Azure
//! provider, and as a building block for the Gemini provider.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use tracing::warn;

use crate::error::BlazenError;
use crate::http::ByteStream;
use crate::types::{StreamChunk, TokenUsage, ToolCall};

// ---------------------------------------------------------------------------
// Wire types (deserialization only -- not part of public API)
// ---------------------------------------------------------------------------

/// Null-tolerant deserializer for sequence/map fields that carry
/// `#[serde(default)]`.
///
/// Plain `#[serde(default)]` only covers a *missing* field; if the provider
/// emits an explicit JSON `null` (e.g. `"tool_calls": null`, `"choices": null`,
/// `"citations": null`) serde still tries to deserialize `null` as the target
/// `Vec`/map and fails with `invalid type: null, expected a sequence`. Routing
/// the field through `Option::<T>::deserialize` maps `null -> None ->
/// T::default()`, while a present non-null value deserializes normally. Combined
/// with `#[serde(default)]` (which handles the *missing* case, since
/// `deserialize_with` only fires when the field is present) this covers all
/// three wire shapes: missing, explicit null, and a real value.
pub(crate) fn null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiResponse {
    pub choices: Vec<OaiChoice>,
    pub model: String,
    pub usage: Option<OaiUsage>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiChoice {
    pub message: OaiMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiMessage {
    pub content: Option<String>,
    #[serde(default, deserialize_with = "null_default")]
    pub tool_calls: Vec<OaiToolCall>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default, deserialize_with = "null_default")]
    pub citations: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiToolCall {
    pub id: String,
    pub function: OaiFunction,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Deserialize)]
#[allow(clippy::struct_field_names)]
pub(crate) struct OaiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(default)]
    pub completion_tokens_details: Option<OaiCompletionTokensDetails>,
    /// Nested prompt-token breakdown. `OpenAI`, `OpenRouter`, and Fal report
    /// prompt-cache hits (and, for some, cache writes) here.
    #[serde(default)]
    pub prompt_tokens_details: Option<OaiPromptTokensDetails>,
    /// `DeepSeek` routes through the `OpenAI` format but reports cache hits at
    /// the top level rather than inside `prompt_tokens_details`.
    #[serde(default)]
    pub prompt_cache_hit_tokens: u32,
    /// `DeepSeek` cache-miss counterpart to `prompt_cache_hit_tokens`. Present
    /// in the wire format and parsed for completeness; `TokenUsage` has no
    /// dedicated cache-miss counter, so it is not mapped (the miss count is
    /// `prompt_tokens - cached_input_tokens`).
    #[serde(default)]
    #[allow(dead_code)]
    pub prompt_cache_miss_tokens: u32,
    /// `AWS` Bedrock (Mantle `OpenAI`-compat endpoint) prompt-cache read counter.
    /// Bedrock surfaces cached-prompt reads in the native Converse vocabulary
    /// (`cacheReadInputTokens`, camelCase) even when serving the `OpenAI` Chat
    /// Completions wire format. Parsed as an additive fallback so the
    /// `cached_input_tokens` mapping still resolves on Bedrock when the standard
    /// `prompt_tokens_details.cached_tokens` field is absent.
    #[serde(default, alias = "cacheReadInputTokens")]
    pub cache_read_input_tokens: u32,
    /// AWS Bedrock (Mantle) prompt-cache write counter (`cacheWriteInputTokens`,
    /// camelCase). Mapped to `cache_creation_tokens` as a fallback when the
    /// OpenAI-shaped `prompt_tokens_details.cache_write_tokens` is absent.
    #[serde(default, alias = "cacheWriteInputTokens")]
    pub cache_write_input_tokens: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct OaiCompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub(crate) struct OaiPromptTokensDetails {
    /// Prompt tokens served from the provider's automatic prompt cache.
    #[serde(default)]
    pub cached_tokens: u32,
    /// Prompt tokens written to the cache. `OpenRouter`/Fal report writes here;
    /// 0 on providers that do not surface a separate write counter.
    #[serde(default)]
    pub cache_write_tokens: u32,
}

impl OaiUsage {
    /// Maps the parsed wire usage into Blazen's [`TokenUsage`], resolving cache
    /// tokens across the three reporting conventions seen on `OpenAI`-format
    /// providers:
    /// - `prompt_tokens_details.cached_tokens` (`OpenAI`, `OpenRouter`, Fal),
    /// - `prompt_cache_hit_tokens` (`DeepSeek`, top level),
    /// - `cacheReadInputTokens` (`AWS` Bedrock / Mantle, top level, camelCase),
    /// - `prompt_tokens_details.cache_write_tokens` (`OpenRouter`/Fal) or
    ///   `cacheWriteInputTokens` (Bedrock) for cache writes.
    ///
    /// Note on Bedrock: the Mantle endpoint excludes cached tokens from
    /// `inputTokens`/`prompt_tokens`, so `prompt_tokens` is propagated exactly
    /// as reported (cached reads are recorded separately in
    /// `cached_input_tokens`) — they are never re-added, avoiding double-count.
    pub fn to_token_usage(&self) -> TokenUsage {
        let details_cached = self
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |d| d.cached_tokens);
        let cached_input_tokens = if details_cached > 0 {
            details_cached
        } else if self.prompt_cache_hit_tokens > 0 {
            // DeepSeek (top-level) fallback when the nested details are absent.
            self.prompt_cache_hit_tokens
        } else {
            // AWS Bedrock (Mantle) reports reads via camelCase `cacheReadInputTokens`.
            self.cache_read_input_tokens
        };
        let details_cache_write = self
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |d| d.cache_write_tokens);
        let cache_creation_tokens = if details_cache_write > 0 {
            details_cache_write
        } else {
            // AWS Bedrock (Mantle) reports writes via `cacheWriteInputTokens`.
            self.cache_write_input_tokens
        };

        TokenUsage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
            reasoning_tokens: self
                .completion_tokens_details
                .as_ref()
                .map_or(0, |d| d.reasoning_tokens),
            cached_input_tokens,
            cache_creation_tokens,
            ..Default::default()
        }
    }
}

// Streaming wire types

#[derive(Debug, Deserialize)]
pub(crate) struct OaiStreamChunk {
    #[serde(default, deserialize_with = "null_default")]
    pub choices: Vec<OaiStreamChoice>,
    /// Model id echoed back by the provider; captured by
    /// [`accumulate_oai_stream`] for cost lookup and the response's `model`.
    pub model: Option<String>,
    /// Final usage chunk. Emitted when `stream_options.include_usage` is set on
    /// the request (`OpenAI`, `DeepSeek`, most compat providers); this chunk has
    /// an empty `choices` array and carries cache tokens too.
    #[serde(default)]
    pub usage: Option<OaiUsage>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiStreamChoice {
    pub delta: OaiStreamDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiStreamDelta {
    pub content: Option<String>,
    #[serde(default, deserialize_with = "null_default")]
    pub tool_calls: Vec<OaiStreamToolCall>,
    /// Reasoning tokens (`DeepSeek` R1 / Moonshot Kimi etc.). Accumulated by
    /// [`accumulate_oai_stream`]; not surfaced on the per-chunk [`StreamChunk`].
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Reasoning tokens (Grok). Accumulated by [`accumulate_oai_stream`].
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Citations (Perplexity). Accumulated by [`accumulate_oai_stream`].
    #[serde(default, deserialize_with = "null_default")]
    pub citations: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiStreamToolCall {
    /// Identifies which tool call a fragment belongs to. OpenAI-compatible
    /// providers stream a tool call's `arguments` as partial JSON across many
    /// chunks, with only the first fragment carrying `id`/`name`; the `index`
    /// stitches the fragments back together (see [`accumulate_oai_stream`]).
    pub index: Option<u32>,
    pub id: Option<String>,
    pub function: Option<OaiStreamFunction>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OaiStreamFunction {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

// ---------------------------------------------------------------------------
// SSE stream parser
// ---------------------------------------------------------------------------

/// Parses an SSE byte stream from an OpenAI-compatible API into
/// [`StreamChunk`]s.
///
/// The protocol sends lines of the form `data: <json>` separated by blank
/// lines. The special value `data: [DONE]` signals the end of the stream.
pub(crate) struct SseParser {
    inner: ByteStream,
    buffer: Vec<u8>,
}

impl SseParser {
    pub fn new(inner: ByteStream) -> Self {
        Self {
            inner,
            buffer: Vec::new(),
        }
    }
}

impl Stream for SseParser {
    type Item = Result<StreamChunk, BlazenError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        loop {
            // Try to extract a complete SSE event from the buffer.
            if let Some(chunk) = parse_next_event(&mut this.buffer) {
                return Poll::Ready(Some(chunk));
            }

            // Need more data from the underlying byte stream.
            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    // Append raw bytes; `parse_next_event` decodes whole lines,
                    // so a multi-byte char split across chunks isn't corrupted.
                    this.buffer.extend_from_slice(&bytes);
                    // Loop back to try parsing again.
                }
                Poll::Ready(Some(Err(e))) => {
                    return Poll::Ready(Some(Err(BlazenError::stream_error(e.to_string()))));
                }
                Poll::Ready(None) => {
                    // Stream ended. If there's leftover data, try one more parse.
                    if !this.buffer.is_empty()
                        && let Some(chunk) = parse_next_event(&mut this.buffer)
                    {
                        return Poll::Ready(Some(chunk));
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    return Poll::Pending;
                }
            }
        }
    }
}

/// Try to extract the next SSE event from the buffer.
///
/// Returns `Some` if a complete event was found (including `[DONE]` which
/// maps to a final chunk with `finish_reason: "stop"`). Returns `None` if
/// more data is needed.
pub(crate) fn parse_next_event(buffer: &mut Vec<u8>) -> Option<Result<StreamChunk, BlazenError>> {
    loop {
        // Look for a complete line. Splitting on the `\n` byte (0x0A) is
        // UTF-8-safe; decode only the complete line so a partial multi-byte
        // char stays buffered as raw bytes until its continuation chunk arrives.
        let newline_pos = buffer.iter().position(|&b| b == b'\n')?;
        let line_bytes: Vec<u8> = buffer.drain(..=newline_pos).collect();
        let line = String::from_utf8_lossy(&line_bytes[..line_bytes.len() - 1]);
        let line = line.trim();

        // Skip empty lines and comment lines.
        if line.is_empty() || line.starts_with(':') {
            continue;
        }

        if let Some(data) = line.strip_prefix("data: ") {
            let data = data.trim();

            if data == "[DONE]" {
                // Signal end of stream.
                return Some(Ok(StreamChunk {
                    delta: None,
                    tool_calls: Vec::new(),
                    finish_reason: Some("stop".to_owned()),
                    ..Default::default()
                }));
            }

            match serde_json::from_str::<OaiStreamChunk>(data) {
                Ok(chunk) => {
                    let usage = chunk.usage.as_ref().map(OaiUsage::to_token_usage);

                    let Some(choice) = chunk.choices.into_iter().next() else {
                        // Final usage-only chunk (empty `choices`, populated
                        // `usage`) when `stream_options.include_usage` is set.
                        // Surface the usage (incl. cache tokens) so callers can
                        // accumulate it; skip if there is nothing to report.
                        if let Some(usage) = usage {
                            return Some(Ok(StreamChunk {
                                usage: Some(usage),
                                ..Default::default()
                            }));
                        }
                        continue; // No choice and no usage in this chunk, skip.
                    };

                    let tool_calls: Vec<ToolCall> = choice
                        .delta
                        .tool_calls
                        .into_iter()
                        .filter_map(|tc| {
                            let func = tc.function?;
                            let name = func.name?;
                            let args_str = func.arguments.unwrap_or_default();
                            let args =
                                serde_json::from_str(&args_str).unwrap_or(serde_json::Value::Null);
                            Some(ToolCall {
                                id: tc.id.unwrap_or_default(),
                                name,
                                arguments: args,
                            })
                        })
                        .collect();

                    return Some(Ok(StreamChunk {
                        delta: choice.delta.content,
                        tool_calls,
                        finish_reason: choice.finish_reason,
                        usage,
                        ..Default::default()
                    }));
                }
                Err(e) => {
                    warn!(error = %e, data, "failed to parse OpenAI SSE chunk");
                    return Some(Err(BlazenError::stream_error(format!(
                        "failed to parse SSE chunk: {e}"
                    ))));
                }
            }
        }

        // Lines that don't start with "data:" are ignored (e.g. "event:", "id:").
    }
}

// ---------------------------------------------------------------------------
// Streaming-accumulated completion
// ---------------------------------------------------------------------------

/// A fully-assembled completion gathered from an OpenAI-compatible SSE stream.
///
/// Mirrors the fields `OpenAiCompatProvider::complete` reads off a buffered
/// [`OaiResponse`], so a *streamed* request can satisfy the non-streaming
/// `complete()` contract. The reason to stream-under-`complete` is purely to
/// keep the connection emitting bytes continuously: a gateway (e.g. Cloudflare
/// in front of Atlas Cloud) cuts an *idle* connection at ~120s, which kills a
/// long non-streaming reasoning completion that sends nothing until it is fully
/// done. Streaming the same request keeps bytes flowing, so the cut never fires.
pub(crate) struct StreamedCompletion {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub reasoning_content: Option<String>,
    pub reasoning: Option<String>,
    pub citations: Vec<serde_json::Value>,
    pub finish_reason: Option<String>,
    pub usage: Option<OaiUsage>,
    pub model: String,
}

/// Per-tool-call fragment accumulator, keyed by the wire `index`.
#[derive(Default)]
struct ToolCallParts {
    id: String,
    name: String,
    arguments: String,
}

/// Consume an OpenAI-compatible SSE byte stream and accumulate every delta into
/// a single [`StreamedCompletion`].
///
/// Unlike [`SseParser`] (which maps each chunk independently and therefore
/// cannot reconstruct a tool call whose `arguments` are split across chunks),
/// this merges across the whole stream: text and reasoning deltas are
/// concatenated, and tool-call fragments are stitched back together by `index`
/// — keeping `id`/`name` from the first fragment that carries them and
/// appending every `arguments` slice — then each tool call's assembled argument
/// string is parsed as JSON exactly once at the end.
// Cohesive single-pass SSE folder: the line-drain, delta-merge, and tool-call
// stitch steps share the same accumulators and reading loop, so splitting it
// would only scatter that shared state across helpers.
#[allow(clippy::too_many_lines)]
pub(crate) async fn accumulate_oai_stream(
    mut byte_stream: ByteStream,
    stop_tokens: &[&str],
) -> Result<StreamedCompletion, BlazenError> {
    // Raw byte buffer. reqwest's `bytes_stream()` cuts the body at arbitrary
    // byte offsets — routinely mid-UTF-8-char. Decoding each chunk with
    // `from_utf8_lossy` would replace a char split across a boundary with U+FFFD
    // on both sides, destroying it. Buffer bytes; decode only complete lines.
    let mut buffer: Vec<u8> = Vec::new();
    let mut content = String::new();
    let mut reasoning_content = String::new();
    let mut reasoning = String::new();
    let mut citations: Vec<serde_json::Value> = Vec::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<OaiUsage> = None;
    let mut model = String::new();
    // BTreeMap keeps tool calls in ascending `index` order (their call order).
    let mut tool_parts: BTreeMap<u32, ToolCallParts> = BTreeMap::new();
    let mut next_implicit_index: u32 = 0;

    'outer: loop {
        // Drain every complete SSE line currently buffered. Splitting on the
        // `\n` byte (0x0A) is UTF-8-safe: 0x0A never appears inside a multi-byte
        // sequence, so a line boundary never falls mid-character. Decode the
        // complete line only; a partial trailing char stays in `buffer` as raw
        // bytes until its continuation chunk arrives.
        while let Some(newline_pos) = buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buffer.drain(..=newline_pos).collect();
            let line = String::from_utf8_lossy(&line_bytes[..line_bytes.len() - 1]);
            let line = line.trim();

            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data) = line.strip_prefix("data: ") else {
                continue; // ignore "event:", "id:", etc.
            };
            let data = data.trim();
            if data == "[DONE]" {
                break 'outer;
            }

            let chunk: OaiStreamChunk = match serde_json::from_str(data) {
                Ok(c) => c,
                Err(e) => {
                    warn!(error = %e, data, "failed to parse OpenAI SSE chunk");
                    return Err(BlazenError::stream_error(format!(
                        "failed to parse SSE chunk: {e}"
                    )));
                }
            };

            if let Some(m) = chunk.model
                && !m.is_empty()
            {
                model = m;
            }
            if let Some(u) = chunk.usage {
                usage = Some(u);
            }

            let Some(choice) = chunk.choices.into_iter().next() else {
                continue;
            };
            if let Some(reason) = choice.finish_reason {
                finish_reason = Some(reason);
            }
            let delta = choice.delta;
            if let Some(c) = delta.content {
                content.push_str(&c);
            }
            if let Some(r) = delta.reasoning_content {
                reasoning_content.push_str(&r);
            }
            if let Some(r) = delta.reasoning {
                reasoning.push_str(&r);
            }
            citations.extend(delta.citations);

            for tc in delta.tool_calls {
                let index = tc.index.unwrap_or(next_implicit_index);
                next_implicit_index = next_implicit_index.max(index.saturating_add(1));
                let parts = tool_parts.entry(index).or_default();
                if let Some(id) = tc.id
                    && !id.is_empty()
                {
                    parts.id = id;
                }
                if let Some(func) = tc.function {
                    if let Some(name) = func.name
                        && !name.is_empty()
                    {
                        parts.name = name;
                    }
                    if let Some(args) = func.arguments {
                        parts.arguments.push_str(&args);
                    }
                }
            }
        }

        // End accumulation once the dialect's stream stop token (the model's
        // in-band turn terminator, e.g. Moonshot `<|tool_calls_section_end|>`)
        // has landed in the accumulated content. Some gateways (e.g. AtlasCloud
        // serving kimi) keep the SSE connection alive with periodic keep-alive
        // lines and drop or delay the trailing `data: [DONE]`, so a completion
        // that has already finished keeps this loop awaiting keep-alive bytes
        // forever (read_timeout is idle-only and never fires while they trickle).
        // Breaking on the stop token ends that hang. `stop_tokens` is empty for
        // providers with no configured stream dialect, so a well-behaved stream
        // still reads through to `[DONE]` and keeps its trailing usage chunk.
        // (We intentionally do NOT break on `finish_reason`: a provider may send
        // a trailing usage-only chunk AFTER the finish_reason chunk, in a later
        // frame, which an eager break would drop.)
        if stop_tokens
            .iter()
            .any(|t| !t.is_empty() && content.contains(t))
        {
            break 'outer;
        }

        // Need more bytes from the wire. Append raw bytes so a multi-byte char
        // split across a chunk boundary is reassembled before it is decoded.
        match byte_stream.next().await {
            Some(Ok(bytes)) => buffer.extend_from_slice(&bytes),
            Some(Err(e)) => return Err(BlazenError::stream_error(e.to_string())),
            None => {
                // Stream ended without an explicit `[DONE]`. Flush a final line
                // that lacks a trailing newline, then stop.
                if buffer.iter().any(|&b| !b.is_ascii_whitespace()) && buffer.last() != Some(&b'\n')
                {
                    buffer.push(b'\n');
                    continue;
                }
                break;
            }
        }
    }

    let tool_calls = tool_parts
        .into_values()
        .filter(|p| !p.name.is_empty())
        .map(|p| {
            let arguments = if p.arguments.trim().is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::from_str(&p.arguments).unwrap_or(serde_json::Value::Null)
            };
            ToolCall {
                id: p.id,
                name: p.name,
                arguments,
            }
        })
        .collect();

    Ok(StreamedCompletion {
        content: (!content.is_empty()).then_some(content),
        tool_calls,
        reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        citations,
        finish_reason,
        usage,
        model,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sse_text_delta() {
        let mut buf = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}],\"model\":\"gpt-4o\"}\n\n".to_owned().into_bytes();

        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert_eq!(result.delta.as_deref(), Some("Hello"));
        assert!(result.finish_reason.is_none());
    }

    #[test]
    fn parse_sse_done() {
        let mut buf = "data: [DONE]\n\n".to_owned().into_bytes();

        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert!(result.delta.is_none());
        assert_eq!(result.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn parse_sse_skips_empty_lines() {
        let mut buf = "\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}],\"model\":\"gpt-4o\"}\n\n".to_owned().into_bytes();

        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert_eq!(result.delta.as_deref(), Some("Hi"));
    }

    #[test]
    fn parse_sse_incomplete_returns_none() {
        let mut buf = "data: {\"choices\"".to_owned().into_bytes();

        // No newline yet, so we can't extract a complete line.
        let result = parse_next_event(&mut buf);
        assert!(result.is_none());
    }

    #[test]
    fn parse_sse_with_finish_reason() {
        let mut buf = "data: {\"choices\":[{\"delta\":{\"content\":null},\"finish_reason\":\"stop\"}],\"model\":\"gpt-4o\"}\n\n".to_owned().into_bytes();

        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert!(result.delta.is_none());
        assert_eq!(result.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn oai_usage_maps_prompt_tokens_details_cached() {
        // OpenAI / OpenRouter / Fal report cache hits inside
        // `prompt_tokens_details`, and writes via `cache_write_tokens`.
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": { "cached_tokens": 80, "cache_write_tokens": 5 }
        }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        let mapped = usage.to_token_usage();
        assert_eq!(mapped.prompt_tokens, 100);
        assert_eq!(mapped.completion_tokens, 20);
        assert_eq!(mapped.total_tokens, 120);
        assert_eq!(mapped.cached_input_tokens, 80);
        assert_eq!(mapped.cache_creation_tokens, 5);
    }

    #[test]
    fn oai_usage_maps_deepseek_top_level_cache_hits() {
        // DeepSeek routes through the OpenAI format but reports cache hits at
        // the top level (no prompt_tokens_details).
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_cache_hit_tokens": 64,
            "prompt_cache_miss_tokens": 36
        }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        let mapped = usage.to_token_usage();
        assert_eq!(mapped.cached_input_tokens, 64);
        // No write counter on DeepSeek.
        assert_eq!(mapped.cache_creation_tokens, 0);
    }

    #[test]
    fn oai_usage_maps_bedrock_camelcase_cache_tokens() {
        // AWS Bedrock's Mantle OpenAI-compat endpoint reports prompt-cache
        // reads/writes in the native Converse vocabulary (camelCase) at the top
        // level rather than via `prompt_tokens_details`. NOTE: Bedrock excludes
        // cached tokens from `prompt_tokens`, so it is propagated verbatim and
        // the cached reads land in `cached_input_tokens` (no double counting).
        let json = r#"{
            "prompt_tokens": 20,
            "completion_tokens": 30,
            "total_tokens": 50,
            "cacheReadInputTokens": 1024,
            "cacheWriteInputTokens": 256
        }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        let mapped = usage.to_token_usage();
        assert_eq!(mapped.prompt_tokens, 20);
        assert_eq!(mapped.cached_input_tokens, 1024);
        assert_eq!(mapped.cache_creation_tokens, 256);
    }

    #[test]
    fn oai_usage_prompt_details_takes_precedence_over_bedrock_camelcase() {
        // When both the OpenAI-shaped nested details and the Bedrock camelCase
        // fields are present, the nested details win (mapping contract order).
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": { "cached_tokens": 80, "cache_write_tokens": 8 },
            "cacheReadInputTokens": 1024,
            "cacheWriteInputTokens": 256
        }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        let mapped = usage.to_token_usage();
        assert_eq!(mapped.cached_input_tokens, 80);
        assert_eq!(mapped.cache_creation_tokens, 8);
    }

    #[test]
    fn oai_usage_details_cached_takes_precedence_over_deepseek_field() {
        // When both are present, the nested details win (matches the mapping
        // contract: details first, DeepSeek top-level as fallback).
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": { "cached_tokens": 80 },
            "prompt_cache_hit_tokens": 64
        }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        assert_eq!(usage.to_token_usage().cached_input_tokens, 80);
    }

    #[test]
    fn oai_usage_no_cache_fields_maps_zero() {
        let json = r#"{ "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }"#;
        let usage: OaiUsage = serde_json::from_str(json).unwrap();
        let mapped = usage.to_token_usage();
        assert_eq!(mapped.cached_input_tokens, 0);
        assert_eq!(mapped.cache_creation_tokens, 0);
    }

    #[test]
    fn parse_sse_final_usage_only_chunk() {
        // OpenAI/DeepSeek emit a trailing chunk with empty `choices` and a
        // populated `usage` object (incl. cache tokens) when
        // stream_options.include_usage is set.
        let mut buf = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n".to_owned().into_bytes();
        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert!(result.delta.is_none());
        assert!(result.tool_calls.is_empty());
        let usage = result.usage.expect("final chunk should carry usage");
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.cached_input_tokens, 80);
    }

    fn byte_stream_from(frames: Vec<&'static str>) -> crate::http::ByteStream {
        use futures_util::StreamExt;
        let items: Vec<Result<bytes::Bytes, Box<dyn std::error::Error + Send + Sync>>> = frames
            .into_iter()
            .map(|s| Ok(bytes::Bytes::from_static(s.as_bytes())))
            .collect();
        futures_util::stream::iter(items).boxed()
    }

    /// Like [`byte_stream_from`] but takes RAW byte frames, so a test can split
    /// a multi-byte UTF-8 char (or a multi-byte marker token) across chunk
    /// boundaries exactly as reqwest's `bytes_stream()` does at arbitrary offsets.
    fn byte_stream_from_raw(frames: Vec<&'static [u8]>) -> crate::http::ByteStream {
        use futures_util::StreamExt;
        let items: Vec<Result<bytes::Bytes, Box<dyn std::error::Error + Send + Sync>>> = frames
            .into_iter()
            .map(|b| Ok(bytes::Bytes::from_static(b)))
            .collect();
        futures_util::stream::iter(items).boxed()
    }

    #[tokio::test]
    async fn accumulate_reassembles_multibyte_char_split_across_chunks() {
        // "café": the é (0xC3 0xA9) is split across two byte-chunks — exactly
        // what reqwest's bytes_stream() does at an arbitrary boundary. The old
        // per-chunk `from_utf8_lossy` produced "caf\u{FFFD}\u{FFFD}"; the fix
        // must reconstruct "café" verbatim.
        let stream = byte_stream_from_raw(vec![
            b"data: {\"choices\":[{\"delta\":{\"content\":\"caf\xc3",
            b"\xa9\"}}]}\n\ndata: [DONE]\n\n",
        ]);
        let result = accumulate_oai_stream(stream, &[]).await.unwrap();
        assert_eq!(result.content.as_deref(), Some("café"));
    }

    #[tokio::test]
    async fn accumulate_reassembles_deepseek_marker_split_mid_token() {
        // The DeepSeek section-begin marker is multi-byte (｜ = EF BD 9C,
        // ▁ = E2 96 81). Splitting inside `｜` must not corrupt the token, so
        // downstream dialect recovery can still find it.
        let stream = byte_stream_from_raw(vec![
            b"data: {\"choices\":[{\"delta\":{\"content\":\"<\xef\xbd",
            b"\x9ctool\xe2\x96\x81calls...\"}}]}\n\ndata: [DONE]\n\n",
        ]);
        let result = accumulate_oai_stream(stream, &[]).await.unwrap();
        assert_eq!(result.content.as_deref(), Some("<｜tool▁calls..."));
    }

    #[tokio::test]
    async fn accumulate_ends_on_stop_token() {
        // A keep-alive gateway (AtlasCloud/kimi) streams the model's turn
        // terminator in `content` but never sends `[DONE]` and never closes —
        // `stream::pending()` models the endless keep-alive after the terminal
        // chunk. Without the stop-token break this hangs forever; with it,
        // accumulation returns the instant the terminator lands. (If the break
        // regressed, this test would hang rather than fail — the terminal chunk
        // is fully buffered, so the break fires before `pending()` is polled.)
        let head: Vec<Result<bytes::Bytes, Box<dyn std::error::Error + Send + Sync>>> =
            vec![Ok(bytes::Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hi <|tool_calls_section_end|>\"}}],\"model\":\"kimi\"}\n\n",
            ))];
        let stream = futures_util::stream::iter(head)
            .chain(futures_util::stream::pending())
            .boxed();

        let result = accumulate_oai_stream(stream, &["<|tool_calls_section_end|>"])
            .await
            .expect("stop token must end accumulation, not hang");
        assert!(result.content.as_deref().unwrap_or_default().contains("hi"));
    }

    #[tokio::test]
    async fn accumulate_surfaces_mid_stream_cut_as_stream_error() {
        // A streamed `complete()` whose SSE connection is severed mid-flight:
        // one valid partial `data:` frame, then a transport error from the wire.
        // `accumulate_oai_stream` must surface it as `Model(Stream)` (the shape
        // `BlazenError::is_retryable` keys on to retry / fail over the request).
        use futures_util::StreamExt;
        let items: Vec<Result<bytes::Bytes, Box<dyn std::error::Error + Send + Sync>>> = vec![
            Ok(bytes::Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}],\"model\":\"kimi\"}\n\n",
            )),
            Err("connection reset by peer".into()),
        ];
        let stream = futures_util::stream::iter(items).boxed();

        let Err(err) = accumulate_oai_stream(stream, &[]).await else {
            panic!("mid-stream transport cut must be an error");
        };
        assert!(
            matches!(
                err,
                BlazenError::Model(crate::error::ModelErrorKind::Stream(_))
            ),
            "expected Model(Stream), got {err:?}"
        );
        assert!(err.is_retryable(), "mid-stream cut must be retryable");
    }

    #[tokio::test]
    async fn accumulate_reassembles_fragmented_tool_call_args() {
        // One tool call whose `arguments` JSON is split across 3 chunks; only
        // the first fragment carries `id` + `name` (the OpenAI/Atlas wire shape
        // that the per-chunk `SseParser` cannot reconstruct).
        let stream = byte_stream_from(vec![
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"pa\"}}]},\"finish_reason\":null}],\"model\":\"kimi\"}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"src/\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ffi.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        ]);

        let result = accumulate_oai_stream(stream, &[]).await.unwrap();

        assert_eq!(result.tool_calls.len(), 1);
        let tc = &result.tool_calls[0];
        assert_eq!(tc.id, "call_1");
        assert_eq!(tc.name, "read_file");
        assert_eq!(tc.arguments["path"], "src/ffi.rs");
        assert_eq!(result.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(result.model, "kimi");
    }

    #[tokio::test]
    async fn accumulate_concatenates_content_and_reasoning_and_usage() {
        // Mirrors the live Atlas shape: a `role` delta, streamed
        // `reasoning_content`, streamed `content`, then a final usage-only chunk.
        let stream = byte_stream_from(vec![
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}],\"model\":\"kimi\"}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think \"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"harder\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":8,\"total_tokens\":20}}\n\n",
            "data: [DONE]\n\n",
        ]);

        let result = accumulate_oai_stream(stream, &[]).await.unwrap();

        assert_eq!(result.content.as_deref(), Some("Hello world"));
        assert_eq!(result.reasoning_content.as_deref(), Some("think harder"));
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.finish_reason.as_deref(), Some("stop"));
        let usage = result.usage.expect("final chunk carries usage");
        assert_eq!(usage.total_tokens, 20);
    }

    #[test]
    fn parse_sse_explicit_null_sequences_parse_to_empty() {
        // Regression: some providers/flows emit explicit JSON `null` for
        // sequence fields (`"choices": null`, `"tool_calls": null`,
        // `"citations": null`) instead of omitting them. Plain
        // `#[serde(default)]` rejects null with
        // "invalid type: null, expected a sequence"; `null_default` must map
        // null -> empty Vec so the stream keeps parsing.

        // Top-level `choices: null` -> empty -> usage-only / skipped chunk path.
        let mut buf = "data: {\"choices\":null,\"model\":\"gpt-4o\",\"usage\":null}\n\n"
            .to_owned()
            .into_bytes();
        let result = parse_next_event(&mut buf);
        // No choices and no usage -> the event is skipped and (since the buffer
        // is now empty) `None` is returned; crucially it is NOT an Err.
        assert!(
            result.is_none() || result.as_ref().unwrap().is_ok(),
            "explicit null choices must not error"
        );

        // Per-delta `tool_calls: null` and `citations: null` must parse to empty.
        let mut buf = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\",\"tool_calls\":null,\"citations\":null},\"finish_reason\":null}],\"model\":\"gpt-4o\"}\n\n".to_owned().into_bytes();
        let result = parse_next_event(&mut buf)
            .expect("event present")
            .expect("explicit null tool_calls/citations must not error");
        assert_eq!(result.delta.as_deref(), Some("hi"));
        assert!(result.tool_calls.is_empty());
    }

    #[test]
    fn oai_stream_chunk_null_choices_deserializes() {
        // Direct struct-level pin: `"choices": null` -> empty Vec (not Err).
        let chunk: OaiStreamChunk =
            serde_json::from_str(r#"{"choices":null,"model":"m"}"#).expect("null choices ok");
        assert!(chunk.choices.is_empty());
        assert_eq!(chunk.model.as_deref(), Some("m"));
    }

    #[test]
    fn oai_stream_delta_null_value_and_missing_all_parse() {
        // All three wire shapes for the sequence fields must work:
        // (1) explicit null -> empty
        let null_delta: OaiStreamDelta =
            serde_json::from_str(r#"{"content":"x","tool_calls":null,"citations":null}"#)
                .expect("null sequences ok");
        assert!(null_delta.tool_calls.is_empty());
        assert!(null_delta.citations.is_empty());
        assert_eq!(null_delta.content.as_deref(), Some("x"));

        // (2) missing -> default empty (the original `#[serde(default)]` case)
        let missing_delta: OaiStreamDelta =
            serde_json::from_str(r#"{"content":"x"}"#).expect("missing sequences ok");
        assert!(missing_delta.tool_calls.is_empty());
        assert!(missing_delta.citations.is_empty());

        // (3) present value -> deserialized normally (no regression)
        let value_delta: OaiStreamDelta = serde_json::from_str(
            r#"{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{}"}}],"citations":["src"]}"#,
        )
        .expect("present sequences ok");
        assert_eq!(value_delta.tool_calls.len(), 1);
        assert_eq!(value_delta.tool_calls[0].id.as_deref(), Some("c1"));
        assert_eq!(value_delta.citations.len(), 1);
    }

    #[test]
    fn oai_message_null_sequences_deserialize() {
        // Non-streaming message path: `tool_calls`/`citations` null -> empty.
        let msg: OaiMessage =
            serde_json::from_str(r#"{"content":"hi","tool_calls":null,"citations":null}"#)
                .expect("null sequences ok");
        assert!(msg.tool_calls.is_empty());
        assert!(msg.citations.is_empty());
        assert_eq!(msg.content.as_deref(), Some("hi"));
    }

    #[test]
    fn parse_sse_tool_call() {
        let mut buf = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_123\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"NYC\\\"}\"}}]},\"finish_reason\":null}],\"model\":\"gpt-4o\"}\n\n".to_owned().into_bytes();

        let result = parse_next_event(&mut buf).unwrap().unwrap();
        assert!(result.delta.is_none());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].id, "call_123");
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(result.tool_calls[0].arguments["city"], "NYC");
    }
}
