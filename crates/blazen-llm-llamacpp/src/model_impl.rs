//! Bridge between [`crate::LlamaCppProvider`] and the
//! [`blazen_llm_core`] trait hierarchy.
//!
//! This module implements the core `Model`, `BaseProvider`, `LLMProvider`,
//! and `LocalModel` traits for `LlamaCppProvider`, mapping Blazen's
//! provider-agnostic request/response types to and from the llama.cpp
//! engine's own types.
//!
//! These impls live in this crate (rather than the `blazen-llm` facade)
//! because `LlamaCppProvider` is owned here: implementing foreign core
//! traits for a local type is legal, whereas the facade would violate the
//! orphan rule.
//!
//! When the upstream `engine` feature is enabled, inference runs locally via
//! llama.cpp. Without it, the `infer`/`infer_stream` methods on the provider
//! return an error, which is propagated as
//! [`blazen_llm_core::error::BlazenError::Provider`].
//!
//! # Limitations
//!
//! - **No tool calling**: llama.cpp does not natively support structured
//!   tool-call extraction. `tool_calls` in the response will always be empty.
//! - **No vision**: Image content parts are silently dropped -- llama.cpp
//!   text pipelines do not consume them.
//! - **No reasoning trace**: The provider does not expose chain-of-thought
//!   content separately from the main response.

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;

use blazen_llm_core::error::BlazenError;
use blazen_llm_core::types::{
    ChatMessage, ContentPart, Dialects, ModelRequest, ModelResponse, Role, StreamChunk,
};

use crate::{ChatMessageInput, ChatRole, LlamaCppProvider, MountedAdapter};

// ---------------------------------------------------------------------------
// Message conversion
// ---------------------------------------------------------------------------

/// Convert a Blazen [`Role`] into a llama.cpp [`ChatRole`].
const fn to_chat_role(role: &Role) -> ChatRole {
    match role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    }
}

/// Build a single [`ChatMessageInput`] from a Blazen [`ChatMessage`],
/// concatenating all text parts. Non-text parts (images, audio, video, files)
/// are silently dropped -- llama.cpp text pipelines do not consume them.
fn convert_message(msg: &ChatMessage) -> ChatMessageInput {
    let role = to_chat_role(&msg.role);

    // Fast path: plain text content.
    if let Some(text) = msg.content.as_text() {
        return ChatMessageInput::new(role, text);
    }

    // Walk all content parts, collecting text only.
    let parts = msg.content.as_parts();
    let mut text_segments: Vec<String> = Vec::new();
    for part in &parts {
        if let ContentPart::Text { text } = part {
            text_segments.push(text.clone());
        }
        // Images, audio, video, and files are silently dropped.
    }

    ChatMessageInput::new(role, text_segments.join("\n"))
}

/// Convert Blazen messages into the [`ChatMessageInput`] list expected by
/// [`LlamaCppProvider::infer`].
fn convert_messages(messages: &[ChatMessage]) -> Vec<ChatMessageInput> {
    messages.iter().map(convert_message).collect()
}

// ---------------------------------------------------------------------------
// Model implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl blazen_llm_core::traits::Model for LlamaCppProvider {
    fn model_id(&self) -> &str {
        LlamaCppProvider::model_id(self)
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        let messages = convert_messages(&request.messages);

        let result = self
            .infer(messages)
            .await
            .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))?;

        let usage = Some(blazen_llm_core::types::TokenUsage {
            prompt_tokens: result.usage.prompt_tokens,
            completion_tokens: result.usage.completion_tokens,
            total_tokens: result.usage.total_tokens,
            ..Default::default()
        });

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let total_ms = (f64::from(result.usage.total_time_sec) * 1000.0) as u64;
        let timing = Some(blazen_llm_core::types::RequestTiming {
            queue_ms: None,
            execution_ms: Some(total_ms),
            total_ms: Some(total_ms),
        });

        Ok(ModelResponse {
            content: result.content,
            tool_calls: Vec::new(),
            reasoning: None,
            citations: Vec::new(),
            artifacts: Vec::new(),
            usage,
            model: result.model,
            finish_reason: Some(result.finish_reason),
            cost: None,
            timing,
            images: Vec::new(),
            audio: Vec::new(),
            videos: Vec::new(),
            metadata: serde_json::Value::Null,
            dialects: Dialects::default(),
        })
    }

    async fn stream(
        &self,
        request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        use futures_util::StreamExt;

        let messages = convert_messages(&request.messages);

        let engine_stream = self
            .infer_stream(messages)
            .await
            .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))?;

        let mapped = engine_stream.map(|chunk_result| {
            chunk_result
                .map(|chunk| StreamChunk {
                    delta: chunk.delta,
                    tool_calls: Vec::new(),
                    finish_reason: chunk.finish_reason,
                    reasoning_delta: None,
                    citations: Vec::new(),
                    artifacts: Vec::new(),
                    usage: None,
                })
                .map_err(|e| BlazenError::stream_error(e.to_string()))
        });

        Ok(Box::pin(mapped))
    }
}

// ---------------------------------------------------------------------------
// Provider-hierarchy bridge (BaseProvider + LLMProvider)
// ---------------------------------------------------------------------------

impl blazen_llm_core::providers::root::BaseProvider for LlamaCppProvider {
    fn metadata(&self) -> &blazen_llm_core::providers::root::ProviderMetadata {
        static META: std::sync::LazyLock<blazen_llm_core::providers::root::ProviderMetadata> =
            std::sync::LazyLock::new(|| {
                blazen_llm_core::providers::root::ProviderMetadata::new(
                    "llamacpp",
                    blazen_llm_core::providers::root::CapabilityKind::Llm,
                )
            });
        &META
    }
}

#[async_trait]
impl blazen_llm_core::providers::capabilities::LLMProvider for LlamaCppProvider {
    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        <Self as blazen_llm_core::traits::Model>::complete(self, request).await
    }
    async fn stream(
        &self,
        request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        <Self as blazen_llm_core::traits::Model>::stream(self, request).await
    }
    fn model_id(&self) -> &str {
        <Self as blazen_llm_core::traits::Model>::model_id(self)
    }
}

// ---------------------------------------------------------------------------
// LocalModel implementation
// ---------------------------------------------------------------------------

/// `LocalModel` bridge: gives callers explicit `load`/`unload` control over
/// the underlying llama.cpp engine while preserving the existing lazy
/// auto-load-on-first-inference behavior provided by
/// [`LlamaCppProvider::infer`] and [`LlamaCppProvider::infer_stream`].
///
/// The impl forwards to the inherent methods on [`LlamaCppProvider`] and
/// wraps [`crate::LlamaCppError`] into
/// [`blazen_llm_core::error::BlazenError::Provider`] via
/// [`blazen_llm_core::error::BlazenError::provider`]. We do the conversion
/// inline here rather than via a `From` impl.
///
/// Without the upstream `engine` feature, the inherent `load`,
/// `unload`, and `is_loaded` methods on [`LlamaCppProvider`] are stubs
/// that return [`crate::LlamaCppError::EngineNotAvailable`]
/// (for `load`), succeed as no-ops (for `unload`), or return `false`
/// (for `is_loaded`). This mirrors the behavior of `infer` /
/// `infer_stream` and lets downstream crates depend on `LocalModel`
/// without unconditionally pulling in the llama.cpp runtime.
#[async_trait]
impl blazen_llm_core::traits::LocalModel for LlamaCppProvider {
    async fn load(&self) -> Result<(), BlazenError> {
        LlamaCppProvider::load(self)
            .await
            .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))
    }

    async fn unload(&self) -> Result<(), BlazenError> {
        LlamaCppProvider::unload(self)
            .await
            .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))
    }

    async fn is_loaded(&self) -> bool {
        LlamaCppProvider::is_loaded(self).await
    }

    fn device(&self) -> blazen_llm_core::device::Device {
        LlamaCppProvider::device_str(self)
            .and_then(|s| blazen_llm_core::device::Device::parse(s).ok())
            .unwrap_or(blazen_llm_core::device::Device::Cpu)
    }

    async fn load_adapter(
        &self,
        adapter_dir: &std::path::Path,
        options: blazen_llm_core::AdapterOptions,
    ) -> Result<blazen_llm_core::AdapterHandle, BlazenError> {
        let adapter_file = resolve_adapter_file(adapter_dir)?;
        let memory_bytes = adapter_on_disk_bytes(&adapter_file);

        let mounted =
            LlamaCppProvider::load_adapter(self, &adapter_file, options.adapter_id, options.scale)
                .await
                .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))?;

        Ok(blazen_llm_core::AdapterHandle {
            adapter_id: mounted.adapter_id,
            memory_bytes,
            mount_strategy: blazen_llm_core::AdapterMountStrategy::Attached,
        })
    }

    async fn unload_adapter(
        &self,
        handle: &blazen_llm_core::AdapterHandle,
    ) -> Result<(), BlazenError> {
        LlamaCppProvider::unload_adapter(self, &handle.adapter_id)
            .await
            .map_err(|e| BlazenError::provider("llamacpp", e.to_string()))
    }

    async fn list_adapters(&self) -> Vec<blazen_llm_core::AdapterStatus> {
        LlamaCppProvider::list_adapters(self)
            .await
            .into_iter()
            .map(|m: MountedAdapter| {
                let memory_bytes = adapter_on_disk_bytes(&m.source_path);
                blazen_llm_core::AdapterStatus {
                    adapter_id: m.adapter_id,
                    scale: m.scale,
                    source_dir: m.source_path,
                    memory_bytes,
                }
            })
            .collect()
    }
}

/// Resolve a caller-supplied adapter directory or file path into the GGUF
/// `LoRA` file llama.cpp's `lora_adapter_init` expects.
///
/// The PEFT canonical layout (`adapter_model.safetensors` +
/// `adapter_config.json`) is NOT consumed directly by llama.cpp — the
/// adapter must be converted to GGUF first via llama.cpp's
/// `convert_lora_to_gguf.py`. This helper accepts:
///
/// 1. A direct path to a GGUF/bin file -> passed through.
/// 2. A directory containing `adapter_model.gguf` -> selected.
/// 3. A directory containing `lora.bin` -> selected.
/// 4. A directory containing only `adapter_model.safetensors` -> rejected
///    with a clear error explaining the required conversion.
fn resolve_adapter_file(path: &std::path::Path) -> Result<std::path::PathBuf, BlazenError> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        return Err(BlazenError::provider(
            "llamacpp",
            format!(
                "adapter path does not exist or is not a file/directory: {}",
                path.display()
            ),
        ));
    }
    for candidate in ["adapter_model.gguf", "lora.bin"] {
        let candidate_path = path.join(candidate);
        if candidate_path.is_file() {
            return Ok(candidate_path);
        }
    }
    if path.join("adapter_model.safetensors").is_file() {
        return Err(BlazenError::provider(
            "llamacpp",
            format!(
                "adapter directory {} contains PEFT safetensors weights, but llama.cpp \
                 requires GGUF format. Convert the adapter via llama.cpp's \
                 `convert_lora_to_gguf.py` and place the result at \
                 `{}/adapter_model.gguf`.",
                path.display(),
                path.display()
            ),
        ));
    }
    Err(BlazenError::provider(
        "llamacpp",
        format!(
            "adapter directory {} contains no llama.cpp-compatible adapter file \
             (looked for `adapter_model.gguf`, `lora.bin`)",
            path.display()
        ),
    ))
}

/// Estimate an adapter's memory footprint by stat-ing the GGUF file on
/// disk. Returns `0` on any I/O error — the manager-level orchestrator
/// already validated the directory before calling `load_adapter`.
fn adapter_on_disk_bytes(adapter_file: &std::path::Path) -> u64 {
    std::fs::metadata(adapter_file).map_or(0, |m| m.len())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use blazen_llm_core::types::{ChatMessage, MessageContent, Role};

    /// Plain text messages pass through as text-only `ChatMessageInput`s.
    #[test]
    fn convert_text_only_message() {
        let msg = ChatMessage::user("hello world");
        let converted = convert_message(&msg);
        assert_eq!(converted.role, ChatRole::User);
        assert_eq!(converted.text, "hello world");
    }

    /// Role mappings are correct.
    #[test]
    fn role_mapping() {
        assert_eq!(to_chat_role(&Role::System), ChatRole::System);
        assert_eq!(to_chat_role(&Role::User), ChatRole::User);
        assert_eq!(to_chat_role(&Role::Assistant), ChatRole::Assistant);
        assert_eq!(to_chat_role(&Role::Tool), ChatRole::Tool);
    }

    /// Multi-part messages with text + non-text content keep only the text.
    #[test]
    fn convert_mixed_content_drops_non_text() {
        use blazen_llm_core::types::AudioContent;

        let msg = ChatMessage::user_parts(vec![
            ContentPart::Text {
                text: "hello".into(),
            },
            ContentPart::Audio(AudioContent::from_url("https://a.com/c.mp3")),
            ContentPart::Text {
                text: "world".into(),
            },
        ]);
        let converted = convert_message(&msg);
        assert_eq!(converted.text, "hello\nworld");
    }

    /// System messages are converted correctly.
    #[test]
    fn convert_system_message() {
        let msg = ChatMessage::system("you are helpful");
        let converted = convert_message(&msg);
        assert_eq!(converted.role, ChatRole::System);
        assert_eq!(converted.text, "you are helpful");
    }

    /// A conversation with multiple messages preserves order and roles.
    #[test]
    fn convert_conversation_preserves_order() {
        let messages = vec![
            ChatMessage::system("be concise"),
            ChatMessage::user("hello"),
            ChatMessage {
                role: Role::Assistant,
                content: MessageContent::Text("hi there".into()),
                tool_call_id: None,
                name: None,
                tool_calls: Vec::new(),
                tool_result: None,
            },
        ];
        let converted = convert_messages(&messages);
        assert_eq!(converted.len(), 3);
        assert_eq!(converted[0].role, ChatRole::System);
        assert_eq!(converted[1].role, ChatRole::User);
        assert_eq!(converted[2].role, ChatRole::Assistant);
        assert_eq!(converted[2].text, "hi there");
    }

    /// Empty message list produces empty output.
    #[test]
    fn convert_empty_messages() {
        let converted = convert_messages(&[]);
        assert!(converted.is_empty());
    }
}
