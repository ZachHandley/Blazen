//! Recover structured tool calls / reasoning from a model's **native** control
//! tokens when a gateway leaks them as plain text into `content`.
//!
//! See [`crate::types::dialect`] for the framework. This module is the parser
//! registry: one parser per [`ToolDialect`] / [`MessageDialect`], plus an
//! [`Auto`](ToolDialect::Auto) detector that dispatches by the content's marker
//! tokens. Mirrors vLLM's `ToolParserManager` / `ReasoningParserManager`.
//!
//! Everything here is pure string work and multibyte-safe (byte slices are
//! taken only at marker boundaries, so `DeepSeek`'s fullwidth `｜`/`▁` and the
//! harmony tokens are handled correctly).

use crate::types::{MessageDialect, ReasoningTrace, ToolCall, ToolDialect};

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Recover tool calls from native tokens in `content` per `dialect`.
///
/// No-op (returns the inputs unchanged, applied `None`) unless `existing` is
/// empty, the dialect permits recovery, and a parser actually yields ≥1 call.
/// On success returns the content with the token span excised, the decoded
/// calls, and the dialect that matched.
pub(crate) fn recover_tool_calls(
    content: Option<String>,
    existing: Vec<ToolCall>,
    dialect: ToolDialect,
) -> (Option<String>, Vec<ToolCall>, Option<ToolDialect>) {
    // Only fill a gap: never override structured tool calls.
    if !existing.is_empty() || matches!(dialect, ToolDialect::None | ToolDialect::OpenAiStructured)
    {
        return (content, existing, None);
    }
    let Some(text) = content.as_deref() else {
        return (content, existing, None);
    };

    // Auto tries every parser (most distinctive markers first); an explicit
    // dialect tries only itself. None/OpenAiStructured already returned above.
    let candidates: Vec<ToolDialect> = match dialect {
        ToolDialect::Auto => vec![
            ToolDialect::Moonshot,
            ToolDialect::DeepSeek,
            ToolDialect::Harmony,
            ToolDialect::Mistral,
            ToolDialect::Hermes,
            ToolDialect::Llama,
        ],
        explicit => vec![explicit],
    };

    for cand in candidates {
        let parsed = match cand {
            ToolDialect::Moonshot => parse_moonshot(text),
            ToolDialect::DeepSeek => parse_deepseek(text),
            ToolDialect::Harmony => parse_harmony_tools(text),
            ToolDialect::Mistral => parse_mistral(text),
            ToolDialect::Hermes => parse_hermes(text),
            ToolDialect::Llama => parse_llama(text),
            _ => None,
        };
        if let Some((region, calls)) = parsed
            && !calls.is_empty()
        {
            let cleaned = splice_out(text, region.0, region.1);
            return (cleaned, calls, Some(cand));
        }
    }
    (content, existing, None)
}

/// Recover reasoning from native tokens in `content` per `dialect`.
///
/// No-op unless `existing_reasoning` is absent, the dialect permits recovery,
/// and a parser actually extracts reasoning text. On success returns the
/// content with reasoning stripped, the reasoning trace, and the matched
/// dialect.
pub(crate) fn recover_message(
    content: Option<String>,
    existing_reasoning: Option<ReasoningTrace>,
    dialect: MessageDialect,
) -> (
    Option<String>,
    Option<ReasoningTrace>,
    Option<MessageDialect>,
) {
    if existing_reasoning.is_some() || matches!(dialect, MessageDialect::None) {
        return (content, existing_reasoning, None);
    }
    let Some(text) = content.as_deref() else {
        return (content, existing_reasoning, None);
    };

    let candidates: Vec<MessageDialect> = match dialect {
        MessageDialect::Auto => vec![MessageDialect::Harmony, MessageDialect::ThinkTags],
        MessageDialect::ThinkTags => vec![MessageDialect::ThinkTags],
        MessageDialect::Harmony => vec![MessageDialect::Harmony],
        MessageDialect::None => return (content, existing_reasoning, None),
    };

    for cand in candidates {
        let parsed = match cand {
            MessageDialect::Harmony => parse_harmony_message(text),
            MessageDialect::ThinkTags => parse_think_tags(text),
            _ => None,
        };
        if let Some((new_content, reasoning_text)) = parsed
            && !reasoning_text.trim().is_empty()
        {
            return (
                new_content,
                Some(ReasoningTrace {
                    text: reasoning_text,
                    signature: None,
                    redacted: false,
                    effort: None,
                }),
                Some(cand),
            );
        }
    }
    (content, existing_reasoning, None)
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Trim surrounding whitespace; collapse an empty result to `None`.
fn normalize_content(s: String) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else if trimmed.len() == s.len() {
        Some(s)
    } else {
        Some(trimmed.to_string())
    }
}

/// Remove `content[start..end]`, returning the trimmed remainder (`None` if empty).
fn splice_out(content: &str, start: usize, end: usize) -> Option<String> {
    let mut s = String::with_capacity(content.len());
    s.push_str(&content[..start]);
    s.push_str(&content[end..]);
    normalize_content(s)
}

/// Parse the first JSON value out of `s`, returning it and the byte offset just
/// past it (so callers can continue scanning). Skips leading whitespace.
fn first_json_value(s: &str) -> Option<(serde_json::Value, usize)> {
    let mut stream = serde_json::Deserializer::from_str(s).into_iter::<serde_json::Value>();
    match stream.next() {
        Some(Ok(v)) => Some((v, stream.byte_offset())),
        _ => None,
    }
}

/// If `raw` is empty → `Null`; if it parses as JSON → that value; if it's a
/// JSON string that itself parses as JSON → the inner value; else `Null`.
fn parse_args(raw: &str) -> serde_json::Value {
    let raw = raw.trim();
    if raw.is_empty() {
        return serde_json::Value::Null;
    }
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(serde_json::Value::String(s)) => {
            serde_json::from_str::<serde_json::Value>(&s).unwrap_or(serde_json::Value::String(s))
        }
        Ok(v) => v,
        Err(_) => serde_json::Value::Null,
    }
}

/// Normalize a `serde_json::Value` argument object (re-parse a stringified JSON).
fn normalize_args_value(v: Option<&serde_json::Value>) -> serde_json::Value {
    match v {
        Some(serde_json::Value::String(s)) => serde_json::from_str::<serde_json::Value>(s)
            .unwrap_or(serde_json::Value::String(s.clone())),
        Some(other) => other.clone(),
        None => serde_json::Value::Null,
    }
}

/// Pull `name` + (`arguments` | `parameters`) out of a JSON call object.
fn name_and_args(obj: &serde_json::Value) -> Option<(String, serde_json::Value)> {
    let name = obj.get("name")?.as_str()?.to_string();
    if name.is_empty() {
        return None;
    }
    let args = obj.get("arguments").or_else(|| obj.get("parameters"));
    Some((name, normalize_args_value(args)))
}

/// Strip a ```json … ``` (or bare ``` … ```) fence, returning the inner text.
fn strip_code_fence(s: &str) -> &str {
    let s = s.trim();
    let after_open = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```"))
        .map(str::trim_start);
    match after_open {
        Some(inner) => inner.strip_suffix("```").unwrap_or(inner).trim(),
        None => s,
    }
}

// ---------------------------------------------------------------------------
// Tool parsers — each returns ((region_start, region_end), calls)
// ---------------------------------------------------------------------------

type ToolParse = Option<((usize, usize), Vec<ToolCall>)>;

const MOONSHOT_SECTION_BEGIN: &str = "<|tool_calls_section_begin|>";
const MOONSHOT_SECTION_END: &str = "<|tool_calls_section_end|>";
const MOONSHOT_CALL_BEGIN: &str = "<|tool_call_begin|>";
const MOONSHOT_ARG_BEGIN: &str = "<|tool_call_argument_begin|>";
const MOONSHOT_CALL_END: &str = "<|tool_call_end|>";

fn parse_moonshot(content: &str) -> ToolParse {
    let section_start = content.find(MOONSHOT_SECTION_BEGIN)?;
    let inner_start = section_start + MOONSHOT_SECTION_BEGIN.len();
    let (inner, region_end) = match content[inner_start..].rfind(MOONSHOT_SECTION_END) {
        Some(rel) => {
            let abs = inner_start + rel;
            (&content[inner_start..abs], abs + MOONSHOT_SECTION_END.len())
        }
        None => (&content[inner_start..], content.len()),
    };

    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_begin) = inner[cursor..].find(MOONSHOT_CALL_BEGIN) {
        let block_start = cursor + rel_begin + MOONSHOT_CALL_BEGIN.len();
        let block_end = inner[block_start..]
            .find(MOONSHOT_CALL_END)
            .map_or(inner.len(), |rel| block_start + rel);
        let block = &inner[block_start..block_end];
        if let Some(split) = block.find(MOONSHOT_ARG_BEGIN) {
            let id_token = block[..split].trim();
            let args_raw = &block[split + MOONSHOT_ARG_BEGIN.len()..];
            if !id_token.is_empty() {
                calls.push(ToolCall {
                    id: id_token.to_string(),
                    name: moonshot_name(id_token),
                    arguments: parse_args(args_raw),
                });
            }
        }
        cursor = if block_end < inner.len() {
            block_end + MOONSHOT_CALL_END.len()
        } else {
            inner.len()
        };
    }
    Some(((section_start, region_end), calls))
}

/// `functions.NAME:IDX` → `NAME` (tolerant of a missing prefix / index).
fn moonshot_name(id_token: &str) -> String {
    let without_prefix = id_token.strip_prefix("functions.").unwrap_or(id_token);
    match without_prefix.rfind(':') {
        Some(pos) => without_prefix[..pos].to_string(),
        None => without_prefix.to_string(),
    }
}

const DS_SECTION_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_SECTION_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

fn parse_deepseek(content: &str) -> ToolParse {
    let section_start = content.find(DS_SECTION_BEGIN)?;
    let inner_start = section_start + DS_SECTION_BEGIN.len();
    let (inner, region_end) = match content[inner_start..].rfind(DS_SECTION_END) {
        Some(rel) => {
            let abs = inner_start + rel;
            (&content[inner_start..abs], abs + DS_SECTION_END.len())
        }
        None => (&content[inner_start..], content.len()),
    };

    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_begin) = inner[cursor..].find(DS_CALL_BEGIN) {
        let block_start = cursor + rel_begin + DS_CALL_BEGIN.len();
        let block_end = inner[block_start..]
            .find(DS_CALL_END)
            .map_or(inner.len(), |rel| block_start + rel);
        let block = &inner[block_start..block_end];
        if let Some((name, args)) = deepseek_call(block) {
            calls.push(ToolCall {
                id: format!("call_{}", calls.len()),
                name,
                arguments: args,
            });
        }
        cursor = if block_end < inner.len() {
            block_end + DS_CALL_END.len()
        } else {
            inner.len()
        };
    }
    Some(((section_start, region_end), calls))
}

fn deepseek_call(block: &str) -> Option<(String, serde_json::Value)> {
    let sep = block.find(DS_SEP)?;
    let before = block[..sep].trim();
    let after = &block[sep + DS_SEP.len()..];
    if before == "function" {
        // Classic V3/R1: function<sep>NAME\n```json\n{args}\n```
        let (name, rest) = after.split_once('\n').unwrap_or((after, ""));
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        Some((name.to_string(), parse_args(strip_code_fence(rest))))
    } else {
        // V3.1+: NAME<sep>{args}  (no `function`, no fence)
        if before.is_empty() {
            return None;
        }
        Some((before.to_string(), parse_args(strip_code_fence(after))))
    }
}

const HERMES_OPEN: &str = "<tool_call>";
const HERMES_CLOSE: &str = "</tool_call>";

fn parse_hermes(content: &str) -> ToolParse {
    let first = content.find(HERMES_OPEN)?;
    let mut calls = Vec::new();
    let mut cursor = first;
    let mut region_end = first;
    while let Some(rel_open) = content[cursor..].find(HERMES_OPEN) {
        let open = cursor + rel_open;
        let body_start = open + HERMES_OPEN.len();
        let (body, next) = match content[body_start..].find(HERMES_CLOSE) {
            Some(rel) => {
                let close = body_start + rel;
                (&content[body_start..close], close + HERMES_CLOSE.len())
            }
            None => (&content[body_start..], content.len()),
        };
        if let Ok(obj) = serde_json::from_str::<serde_json::Value>(body.trim())
            && let Some((name, args)) = name_and_args(&obj)
        {
            calls.push(ToolCall {
                id: format!("call_{}", calls.len()),
                name,
                arguments: args,
            });
        }
        region_end = next;
        cursor = next;
    }
    Some(((first, region_end), calls))
}

const MISTRAL_MARKER: &str = "[TOOL_CALLS]";

fn parse_mistral(content: &str) -> ToolParse {
    let marker = content.find(MISTRAL_MARKER)?;
    let after = marker + MISTRAL_MARKER.len();
    let array_rel = content[after..].find('[')?;
    let array_start = after + array_rel;
    let (value, consumed) = first_json_value(&content[array_start..])?;
    let region_end = array_start + consumed;
    let serde_json::Value::Array(items) = value else {
        return None;
    };
    let mut calls = Vec::new();
    for item in &items {
        if let Some((name, args)) = name_and_args(item) {
            let id = item
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| format!("call_{}", calls.len()), ToString::to_string);
            calls.push(ToolCall {
                id,
                name,
                arguments: args,
            });
        }
    }
    Some(((marker, region_end), calls))
}

const LLAMA_PYTHON_TAG: &str = "<|python_tag|>";
const LLAMA_EOM: &str = "<|eom_id|>";
const LLAMA_EOT: &str = "<|eot_id|>";

fn parse_llama(content: &str) -> ToolParse {
    let tag = content.find(LLAMA_PYTHON_TAG)?;
    let body_start = tag + LLAMA_PYTHON_TAG.len();
    // Bound the JSON scan at the first terminator, if any.
    let term = [LLAMA_EOM, LLAMA_EOT]
        .iter()
        .filter_map(|t| {
            content[body_start..]
                .find(t)
                .map(|rel| (body_start + rel, t.len()))
        })
        .min_by_key(|&(pos, _)| pos);
    let (scan_end, region_end) = match term {
        Some((pos, len)) => (pos, pos + len),
        None => (content.len(), content.len()),
    };

    let mut calls = Vec::new();
    let mut window = &content[body_start..scan_end];
    // Parse one-or-more consecutive JSON objects (parallel calls may be `;`-separated).
    loop {
        let trimmed_offset = window.len() - window.trim_start_matches([' ', '\n', '\t', ';']).len();
        window = &window[trimmed_offset..];
        if window.is_empty() {
            break;
        }
        let Some((value, consumed)) = first_json_value(window) else {
            break;
        };
        if let Some((name, args)) = name_and_args(&value) {
            calls.push(ToolCall {
                id: format!("call_{}", calls.len()),
                name,
                arguments: args,
            });
        }
        window = &window[consumed..];
    }
    Some(((tag, region_end), calls))
}

const HARMONY_MESSAGE: &str = "<|message|>";
const HARMONY_CALL: &str = "<|call|>";
const HARMONY_RECIPIENT: &str = "to=functions.";
const HARMONY_CHANNEL: &str = "<|channel|>";
const HARMONY_START: &str = "<|start|>";

fn parse_harmony_tools(content: &str) -> ToolParse {
    if !content.contains(HARMONY_CALL) {
        return None;
    }
    let mut calls = Vec::new();
    let mut region_start = content.len();
    let mut region_end = 0usize;
    let mut cursor = 0usize;
    while let Some(rel) = content[cursor..].find(HARMONY_RECIPIENT) {
        let recip = cursor + rel;
        let name_start = recip + HARMONY_RECIPIENT.len();
        let name_end = content[name_start..]
            .find(|c: char| c.is_whitespace() || c == '<')
            .map_or(content.len(), |r| name_start + r);
        let name = content[name_start..name_end].trim();

        let Some(msg_rel) = content[name_end..].find(HARMONY_MESSAGE) else {
            break;
        };
        let args_start = name_end + msg_rel + HARMONY_MESSAGE.len();
        let (args_end, next) = match content[args_start..].find(HARMONY_CALL) {
            Some(r) => (args_start + r, args_start + r + HARMONY_CALL.len()),
            None => (content.len(), content.len()),
        };
        if !name.is_empty() {
            // Region starts at the enclosing message header — the earliest of
            // the <|start|> / <|channel|> markers preceding the recipient.
            let seg_start = [
                content[..recip].rfind(HARMONY_START),
                content[..recip].rfind(HARMONY_CHANNEL),
            ]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(recip);
            region_start = region_start.min(seg_start);
            region_end = region_end.max(next);
            calls.push(ToolCall {
                id: format!("call_{}", calls.len()),
                name: name.to_string(),
                arguments: parse_args(&content[args_start..args_end]),
            });
        }
        cursor = next;
    }
    if calls.is_empty() {
        return None;
    }
    Some(((region_start, region_end), calls))
}

// ---------------------------------------------------------------------------
// Message parsers — each returns (cleaned_content, reasoning_text)
// ---------------------------------------------------------------------------

/// (open, close) tag pairs recognised by the think-tag parser, in priority order.
const THINK_TAGS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<reasoning>", "</reasoning>"),
];

fn parse_think_tags(content: &str) -> Option<(Option<String>, String)> {
    // Find the earliest closing tag among the recognised aliases.
    let (open_tag, close_tag, close_pos) = THINK_TAGS
        .iter()
        .filter_map(|&(o, c)| content.find(c).map(|pos| (o, c, pos)))
        .min_by_key(|&(_, _, pos)| pos)?;

    let close_end = close_pos + close_tag.len();
    // Reasoning is everything before the close, minus an explicit open tag if present.
    let (reasoning, content_prefix) = match content[..close_pos].find(open_tag) {
        Some(open_pos) => (
            content[open_pos + open_tag.len()..close_pos]
                .trim()
                .to_string(),
            content[..open_pos].to_string(),
        ),
        // Implicit open (chat template injected the open tag into the prompt):
        // everything before the close is reasoning.
        None => (content[..close_pos].trim().to_string(), String::new()),
    };

    let mut rest = content_prefix;
    rest.push_str(&content[close_end..]);
    Some((normalize_content(rest), reasoning))
}

fn parse_harmony_message(content: &str) -> Option<(Option<String>, String)> {
    if !content.contains(HARMONY_CHANNEL) {
        return None;
    }
    let mut reasoning = String::new();
    let mut final_content = String::new();
    let mut saw_channel = false;

    let mut cursor = 0usize;
    while let Some(rel) = content[cursor..].find(HARMONY_CHANNEL) {
        let chan_start = cursor + rel + HARMONY_CHANNEL.len();
        // Channel name runs to <|message|>; take the first whitespace-delimited word.
        let Some(msg_rel) = content[chan_start..].find(HARMONY_MESSAGE) else {
            break;
        };
        let header = &content[chan_start..chan_start + msg_rel];
        let channel = header.split_whitespace().next().unwrap_or("").trim();
        let body_start = chan_start + msg_rel + HARMONY_MESSAGE.len();
        let body_end = [
            HARMONY_CALL,
            "<|end|>",
            "<|return|>",
            HARMONY_START,
            HARMONY_CHANNEL,
        ]
        .iter()
        .filter_map(|t| content[body_start..].find(t).map(|r| body_start + r))
        .min()
        .unwrap_or(content.len());
        let body = content[body_start..body_end].trim();
        match channel {
            "analysis" => {
                saw_channel = true;
                if !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(body);
            }
            "final" => {
                saw_channel = true;
                if !final_content.is_empty() {
                    final_content.push('\n');
                }
                final_content.push_str(body);
            }
            // `commentary` (tool calls) and anything else: ignore for message split.
            _ => {}
        }
        cursor = body_end;
    }

    if !saw_channel || reasoning.trim().is_empty() {
        return None;
    }
    let content_out = if final_content.trim().is_empty() {
        None
    } else {
        Some(final_content.trim().to_string())
    };
    Some((content_out, reasoning))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(
        dialect: ToolDialect,
        content: &str,
    ) -> (Option<String>, Vec<ToolCall>, Option<ToolDialect>) {
        recover_tool_calls(Some(content.to_string()), Vec::new(), dialect)
    }

    // --- Moonshot ---
    #[test]
    fn moonshot_single() {
        let c = "<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:24<|tool_call_argument_begin|>{\"path\":\"a.rs\"}<|tool_call_end|><|tool_calls_section_end|>";
        let (content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::Moonshot));
        assert_eq!(content, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "functions.read_file:24");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
    }

    #[test]
    fn moonshot_multi_with_prose() {
        let c = "Reading files.<|tool_calls_section_begin|><|tool_call_begin|>functions.a:0<|tool_call_argument_begin|>{\"x\":1}<|tool_call_end|><|tool_call_begin|>functions.b:1<|tool_call_argument_begin|>{\"y\":2}<|tool_call_end|><|tool_calls_section_end|>";
        let (content, calls, _) = tool(ToolDialect::Auto, c);
        assert_eq!(content.as_deref(), Some("Reading files."));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].arguments["y"], 2);
    }

    // --- DeepSeek ---
    #[test]
    fn deepseek_classic_with_fence() {
        let c = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\":\"Paris\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (_content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::DeepSeek));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
    }

    #[test]
    fn deepseek_v31_no_fence() {
        let c = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{\"tz\":\"UTC\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (_content, calls, _) = tool(ToolDialect::Auto, c);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments["tz"], "UTC");
    }

    // --- Hermes ---
    #[test]
    fn hermes_two_calls() {
        let c = "<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {\"y\": 2}}\n</tool_call>";
        let (content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::Hermes));
        assert_eq!(content, None);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].arguments["y"], 2);
    }

    // --- Mistral ---
    #[test]
    fn mistral_array() {
        let c = "[TOOL_CALLS][{\"name\": \"a\", \"arguments\": {\"x\": 1}}, {\"name\": \"b\", \"arguments\": {}}]";
        let (_content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::Mistral));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
    }

    // --- Llama ---
    #[test]
    fn llama_python_tag() {
        let c = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}<|eom_id|>";
        let (_content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::Llama));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
    }

    // --- Harmony (tools) ---
    #[test]
    fn harmony_tool_call() {
        let c = "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"SF\"}<|call|>";
        let (content, calls, applied) = tool(ToolDialect::Auto, c);
        assert_eq!(applied, Some(ToolDialect::Harmony));
        assert_eq!(content, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "SF");
    }

    // --- Guards ---
    #[test]
    fn noop_when_structured_present() {
        let existing = vec![ToolCall {
            id: "1".into(),
            name: "x".into(),
            arguments: serde_json::Value::Null,
        }];
        let (_c, calls, applied) = recover_tool_calls(
            Some("<|tool_calls_section_begin|>...".into()),
            existing,
            ToolDialect::Auto,
        );
        assert_eq!(applied, None);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn noop_when_no_marker() {
        let (content, calls, applied) = tool(ToolDialect::Auto, "just a normal reply");
        assert_eq!(content.as_deref(), Some("just a normal reply"));
        assert!(calls.is_empty());
        assert_eq!(applied, None);
    }

    #[test]
    fn none_dialect_disables() {
        let (_c, calls, applied) = tool(
            ToolDialect::None,
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.a:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
        );
        assert!(calls.is_empty());
        assert_eq!(applied, None);
    }

    // --- Message: think tags ---
    fn msg(
        dialect: MessageDialect,
        content: &str,
    ) -> (
        Option<String>,
        Option<ReasoningTrace>,
        Option<MessageDialect>,
    ) {
        recover_message(Some(content.to_string()), None, dialect)
    }

    #[test]
    fn think_tags_both() {
        let (content, reasoning, applied) = msg(
            MessageDialect::Auto,
            "<think>\nlet me think\n</think>\n\nThe answer is 4.",
        );
        assert_eq!(applied, Some(MessageDialect::ThinkTags));
        assert_eq!(content.as_deref(), Some("The answer is 4."));
        assert_eq!(reasoning.unwrap().text, "let me think");
    }

    #[test]
    fn think_tags_implicit_open() {
        let (content, reasoning, applied) = msg(
            MessageDialect::Auto,
            "reasoning here.</think>The answer is 4.",
        );
        assert_eq!(applied, Some(MessageDialect::ThinkTags));
        assert_eq!(content.as_deref(), Some("The answer is 4."));
        assert_eq!(reasoning.unwrap().text, "reasoning here.");
    }

    #[test]
    fn think_tags_none_present() {
        let (content, reasoning, applied) = msg(MessageDialect::Auto, "just an answer");
        assert_eq!(content.as_deref(), Some("just an answer"));
        assert!(reasoning.is_none());
        assert_eq!(applied, None);
    }

    // --- Message: harmony channels ---
    #[test]
    fn harmony_analysis_final() {
        let c = "<|start|>assistant<|channel|>analysis<|message|>thinking about it<|end|><|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>";
        let (content, reasoning, applied) = msg(MessageDialect::Auto, c);
        assert_eq!(applied, Some(MessageDialect::Harmony));
        assert_eq!(content.as_deref(), Some("2 + 2 = 4."));
        assert_eq!(reasoning.unwrap().text, "thinking about it");
    }

    #[test]
    fn message_noop_when_reasoning_present() {
        let existing = ReasoningTrace {
            text: "already".into(),
            signature: None,
            redacted: false,
            effort: None,
        };
        let (_c, reasoning, applied) = recover_message(
            Some("x</think>y".into()),
            Some(existing),
            MessageDialect::Auto,
        );
        assert_eq!(applied, None);
        assert_eq!(reasoning.unwrap().text, "already");
    }
}
