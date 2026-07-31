//! LLM-based conversation summarization for long-running chats.
//!
//! [`ChatWindow`](crate::chat_window::ChatWindow) keeps a conversation under a
//! token budget by *dropping* the oldest messages. For long-running bots that
//! loses context. This module instead *summarizes* the dropped prefix into a
//! single compact message via an LLM call, so the salient facts survive.
//!
//! * [`summarize_messages`] renders a slice of messages into a transcript,
//!   asks the model to summarize it, and returns a single system message.
//! * [`compact`] is the higher-level helper: it keeps the most recent
//!   messages verbatim, summarizes the older prefix, and preserves any leading
//!   system message at the front of the conversation.

use crate::error::BlazenError;
use crate::traits::Model;
use crate::types::{ChatMessage, ModelRequest, Role};

/// Default instruction prepended to the transcript when no custom
/// [`SummarizationConfig::prompt`] is supplied.
const DEFAULT_PROMPT: &str = "Summarize the following conversation so far, \
preserving key facts, decisions, names, and unresolved questions. Be concise.";

/// Config for summarizing older conversation history.
#[derive(Debug, Clone)]
pub struct SummarizationConfig {
    /// Number of most-recent messages to keep verbatim (not summarized).
    pub keep_recent: usize,
    /// Max tokens for the generated summary.
    pub max_summary_tokens: u32,
    /// Optional custom summarization instruction (overrides the default).
    pub prompt: Option<String>,
}

impl Default for SummarizationConfig {
    fn default() -> Self {
        Self {
            keep_recent: 4,
            max_summary_tokens: 512,
            prompt: None,
        }
    }
}

/// Render a single message as a `role: text` line, returning `None` for
/// messages that carry no text content (e.g. an image-only message).
fn render_message(message: &ChatMessage) -> Option<String> {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    message
        .content
        .text_content()
        .map(|text| format!("{role}: {text}"))
}

/// Render a slice of messages into a newline-separated transcript, skipping
/// any messages that have no extractable text content.
fn render_transcript(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .filter_map(render_message)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Summarize a slice of conversation messages into a single compact message.
///
/// Renders `messages` into a `role: text` transcript, prepends the default
/// (or [`SummarizationConfig::prompt`]) instruction, and asks `model` to
/// produce a concise summary. The result is returned as a single
/// [`ChatMessage::system`] message carrying the summary text.
///
/// The request's `max_tokens` is set to
/// [`SummarizationConfig::max_summary_tokens`].
///
/// # Errors
///
/// Propagates any [`BlazenError`] from the underlying `model.complete` call,
/// and returns [`BlazenError::no_content`] if the model produces no text.
pub async fn summarize_messages(
    model: &dyn Model,
    messages: &[ChatMessage],
    config: &SummarizationConfig,
) -> Result<ChatMessage, BlazenError> {
    let instruction = config.prompt.as_deref().unwrap_or(DEFAULT_PROMPT);
    let transcript = render_transcript(messages);
    let prompt = format!("{instruction}\n\n{transcript}");

    let request = ModelRequest::new(vec![ChatMessage::user(prompt)])
        .with_max_tokens(config.max_summary_tokens);

    let response = model.complete(request).await?;
    let summary = response.content.ok_or_else(BlazenError::no_content)?;
    Ok(ChatMessage::system(summary))
}

/// Compact a conversation by summarizing its older prefix while keeping the
/// most recent messages verbatim.
///
/// * If `messages.len() <= config.keep_recent`, the messages are returned
///   unchanged and **no model call is made**.
/// * Otherwise the messages are split into an older prefix and the last
///   [`SummarizationConfig::keep_recent`] messages. The older prefix is
///   summarized via [`summarize_messages`], and the result is
///   `[summary, ...recent]`.
/// * A leading system message (`messages[0]` with [`Role::System`]) is
///   preserved at the front and excluded from the summary, yielding
///   `[system, summary, ...recent]`.
///
/// # Errors
///
/// Propagates any [`BlazenError`] from [`summarize_messages`].
pub async fn compact(
    model: &dyn Model,
    messages: &[ChatMessage],
    config: &SummarizationConfig,
) -> Result<Vec<ChatMessage>, BlazenError> {
    if messages.len() <= config.keep_recent {
        return Ok(messages.to_vec());
    }

    let split = messages.len() - config.keep_recent;
    let recent = &messages[split..];

    // Preserve a leading system message: keep it verbatim at the front and
    // exclude it from the summarized prefix.
    let has_leading_system = messages.first().is_some_and(|m| m.role == Role::System);

    let older = if has_leading_system {
        &messages[1..split]
    } else {
        &messages[..split]
    };

    // If the only older message was the leading system message, there is
    // nothing to summarize — keep the system message and the recent tail.
    if older.is_empty() {
        let mut out = Vec::with_capacity(1 + recent.len());
        if has_leading_system {
            out.push(messages[0].clone());
        }
        out.extend_from_slice(recent);
        return Ok(out);
    }

    let summary = summarize_messages(model, older, config).await?;

    let mut out = Vec::with_capacity(usize::from(has_leading_system) + 1 + recent.len());
    if has_leading_system {
        out.push(messages[0].clone());
    }
    out.push(summary);
    out.extend_from_slice(recent);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use futures_util::Stream;

    use super::*;
    use crate::types::{ModelResponse, StreamChunk};

    /// Tiny mock that returns a canned `SUMMARY` completion and records how
    /// many times `complete` was invoked.
    struct MockModel {
        id: String,
        calls: AtomicUsize,
    }

    impl MockModel {
        fn new() -> Self {
            Self {
                id: "mock-summarizer".to_owned(),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl Model for MockModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        async fn complete(&self, _request: ModelRequest) -> Result<ModelResponse, BlazenError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ModelResponse {
                content: Some("SUMMARY".to_owned()),
                tool_calls: vec![],
                reasoning: None,
                citations: vec![],
                artifacts: vec![],
                usage: None,
                model: "mock-summarizer".to_owned(),
                finish_reason: Some("stop".to_owned()),
                cost: None,
                timing: None,
                images: vec![],
                audio: vec![],
                videos: vec![],
                metadata: serde_json::Value::Null,
                dialects: crate::types::Dialects::default(),
            })
        }

        async fn stream(
            &self,
            _request: ModelRequest,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
        {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }

    #[tokio::test]
    async fn compact_below_keep_recent_returns_unchanged_without_model_call() {
        let model = Arc::new(MockModel::new());
        let config = SummarizationConfig {
            keep_recent: 4,
            ..Default::default()
        };
        let messages = vec![
            ChatMessage::user("one"),
            ChatMessage::assistant("two"),
            ChatMessage::user("three"),
        ];

        let out = compact(model.as_ref(), &messages, &config).await.unwrap();

        assert_eq!(out.len(), 3);
        assert_eq!(model.calls(), 0, "no model call expected below keep_recent");
        assert_eq!(out[0].content.text_content().as_deref(), Some("one"));
        assert_eq!(out[2].content.text_content().as_deref(), Some("three"));
    }

    #[tokio::test]
    async fn compact_many_returns_summary_plus_recent() {
        let model = Arc::new(MockModel::new());
        let config = SummarizationConfig {
            keep_recent: 2,
            ..Default::default()
        };
        let messages = vec![
            ChatMessage::user("m1"),
            ChatMessage::assistant("m2"),
            ChatMessage::user("m3"),
            ChatMessage::assistant("m4"),
            ChatMessage::user("m5"),
        ];

        let out = compact(model.as_ref(), &messages, &config).await.unwrap();

        // [summary, m4, m5]
        assert_eq!(out.len(), 3);
        assert_eq!(model.calls(), 1);
        assert_eq!(out[0].role, Role::System);
        assert_eq!(out[0].content.text_content().as_deref(), Some("SUMMARY"));
        assert_eq!(out[1].content.text_content().as_deref(), Some("m4"));
        assert_eq!(out[2].content.text_content().as_deref(), Some("m5"));
    }

    #[tokio::test]
    async fn compact_preserves_leading_system_message() {
        let model = Arc::new(MockModel::new());
        let config = SummarizationConfig {
            keep_recent: 2,
            ..Default::default()
        };
        let messages = vec![
            ChatMessage::system("you are a helpful bot"),
            ChatMessage::user("m1"),
            ChatMessage::assistant("m2"),
            ChatMessage::user("m3"),
            ChatMessage::assistant("m4"),
            ChatMessage::user("m5"),
        ];

        let out = compact(model.as_ref(), &messages, &config).await.unwrap();

        // [system, summary, m4, m5]
        assert_eq!(out.len(), 4);
        assert_eq!(model.calls(), 1);
        assert_eq!(out[0].role, Role::System);
        assert_eq!(
            out[0].content.text_content().as_deref(),
            Some("you are a helpful bot")
        );
        assert_eq!(out[1].role, Role::System);
        assert_eq!(out[1].content.text_content().as_deref(), Some("SUMMARY"));
        assert_eq!(out[2].content.text_content().as_deref(), Some("m4"));
        assert_eq!(out[3].content.text_content().as_deref(), Some("m5"));
    }

    #[tokio::test]
    async fn summarize_messages_returns_model_summary_text() {
        let model = Arc::new(MockModel::new());
        let config = SummarizationConfig::default();
        let messages = vec![
            ChatMessage::user("what's the capital of France?"),
            ChatMessage::assistant("Paris."),
        ];

        let summary = summarize_messages(model.as_ref(), &messages, &config)
            .await
            .unwrap();

        assert_eq!(summary.role, Role::System);
        assert_eq!(summary.content.text_content().as_deref(), Some("SUMMARY"));
        assert_eq!(model.calls(), 1);
    }
}
