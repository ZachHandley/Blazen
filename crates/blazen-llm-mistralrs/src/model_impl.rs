//! Bridge between [`MistralRsProvider`] and the core
//! [`blazen_llm_core::traits::Model`] / [`blazen_llm_core::traits::LocalModel`]
//! traits.
//!
//! This module implements the core LLM traits for `MistralRsProvider`,
//! mapping Blazen's provider-agnostic request/response types to and from the
//! mistral.rs engine's own types. It lives in this crate (which owns
//! `MistralRsProvider`) so the impls satisfy the orphan rule: the foreign
//! traits come from `blazen-llm-core`, but the type is local.
//!
//! When the upstream `engine` feature is enabled, inference runs locally via
//! the mistral.rs runtime. Without it, the `infer`/`infer_stream` methods on
//! the provider return an error, which is propagated as
//! [`BlazenError::Unsupported`](blazen_llm_core::error::BlazenError).
//!
//! # Vision / multimodal
//!
//! Vision messages are supported when the provider is constructed with
//! [`MistralRsOptions::vision`](crate::MistralRsOptions) set to `true`. Image
//! content parts in a [`ModelRequest`](blazen_llm_core::types::ModelRequest)
//! are translated into [`InferenceImage`] values:
//!
//! - [`ImageSource::File`](blazen_llm_core::types::ImageSource::File) is passed
//!   through as a local path; the engine decodes it via `image::open`.
//! - [`ImageSource::Base64`](blazen_llm_core::types::ImageSource::Base64) is
//!   decoded inside this bridge and passed as raw bytes.
//! - [`ImageSource::Url`](blazen_llm_core::types::ImageSource::Url) is **not**
//!   supported -- the bridge never fetches network resources. Callers must
//!   materialise URL images into bytes or files before sending.

use std::pin::Pin;

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use futures_util::Stream;

use blazen_llm_core::error::BlazenError;
use blazen_llm_core::types::{
    ChatMessage, ContentPart, Dialects, ImageContent, ImageSource, ModelRequest, ModelResponse,
    Role, StreamChunk,
};

use crate::{
    ChatMessageInput, ChatRole, InferenceImage, InferenceImageSource, MistralRsProvider,
    MountedAdapter,
};

// ---------------------------------------------------------------------------
// Message conversion
// ---------------------------------------------------------------------------

/// Convert a Blazen [`Role`] into a mistral.rs [`ChatRole`].
const fn to_chat_role(role: &Role) -> ChatRole {
    match role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    }
}

/// Convert a Blazen [`ImageContent`] into an [`InferenceImage`] for the
/// mistral.rs backend.
///
/// URL sources are rejected with [`BlazenError::Unsupported`] because the
/// bridge does not perform network fetches -- callers should resolve URLs
/// into bytes or a file path before constructing the request.
fn convert_image(img: &ImageContent) -> Result<InferenceImage, BlazenError> {
    match &img.source {
        ImageSource::File { path } => Ok(InferenceImage {
            source: InferenceImageSource::Path(path.clone()),
        }),
        ImageSource::Base64 { data } => {
            let bytes = BASE64_STANDARD.decode(data.as_bytes()).map_err(|e| {
                BlazenError::unsupported(format!(
                    "mistralrs backend could not decode base64 image data: {e}"
                ))
            })?;
            Ok(InferenceImage {
                source: InferenceImageSource::Bytes(bytes),
            })
        }
        ImageSource::Url { .. } => Err(BlazenError::unsupported(
            "mistralrs backend does not fetch image URLs -- \
             pass an ImageSource::File or ImageSource::Base64 instead",
        )),
        ImageSource::ProviderFile { provider, id } => {
            tracing::warn!(
                target: "blazen::content",
                provider = ?provider,
                id = %id,
                "mistralrs: ProviderFile not supported by local inference backend; dropped. \
                 Provider file references describe remote, cloud-hosted assets, but mistralrs \
                 runs entirely on-device and cannot resolve them. Materialise the image into \
                 ImageSource::File or ImageSource::Base64 before sending."
            );
            Err(BlazenError::unsupported(
                "mistralrs backend does not support ImageSource::ProviderFile -- \
                 local inference cannot resolve remote provider file references; \
                 pass an ImageSource::File or ImageSource::Base64 instead",
            ))
        }
        ImageSource::Handle { handle } => {
            tracing::warn!(
                target: "blazen::content",
                handle = ?handle,
                "mistralrs: ContentHandle not supported by local inference backend; dropped. \
                 Content handles point at externally-stored bytes that the local engine \
                 cannot dereference. Resolve the handle to ImageSource::File or \
                 ImageSource::Base64 before sending."
            );
            Err(BlazenError::unsupported(
                "mistralrs backend does not support ImageSource::Handle -- \
                 local inference cannot dereference external content handles; \
                 pass an ImageSource::File or ImageSource::Base64 instead",
            ))
        }
        // `ImageSource` is `#[non_exhaustive]`; across the crate boundary we
        // must handle variants added upstream after this code was written.
        _ => Err(BlazenError::unsupported(
            "mistralrs backend does not support this image source variant -- \
             pass an ImageSource::File or ImageSource::Base64 instead",
        )),
    }
}

/// Build a single [`ChatMessageInput`] from a Blazen [`ChatMessage`],
/// concatenating all text parts and extracting image attachments.
///
/// Non-text, non-image parts (audio, video, files) are silently dropped --
/// mistral.rs text/vision pipelines do not consume them.
fn convert_message(msg: &ChatMessage) -> Result<ChatMessageInput, BlazenError> {
    let role = to_chat_role(&msg.role);

    // Fast path: plain text content.
    if let Some(text) = msg.content.as_text() {
        return Ok(ChatMessageInput::text(role, text));
    }

    // Walk all content parts, collecting text and images.
    let parts = msg.content.as_parts();
    let mut text_segments: Vec<String> = Vec::new();
    let mut images: Vec<InferenceImage> = Vec::new();
    for part in &parts {
        match part {
            ContentPart::Text { text } => text_segments.push(text.clone()),
            ContentPart::Image(img) => images.push(convert_image(img)?),
            // Audio, video, and files are not supported by mistral.rs
            // chat pipelines (audio is a separate pipeline category).
            ContentPart::Audio(_) | ContentPart::Video(_) | ContentPart::File(_) => {}
        }
    }

    let text = text_segments.join("\n");
    Ok(if images.is_empty() {
        ChatMessageInput::text(role, text)
    } else {
        ChatMessageInput::with_images(role, text, images)
    })
}

/// Convert Blazen messages into the [`ChatMessageInput`] list expected by
/// [`MistralRsProvider::infer`].
fn convert_messages(messages: &[ChatMessage]) -> Result<Vec<ChatMessageInput>, BlazenError> {
    messages.iter().map(convert_message).collect()
}

// ---------------------------------------------------------------------------
// Model implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl blazen_llm_core::traits::Model for MistralRsProvider {
    fn model_id(&self) -> &str {
        MistralRsProvider::model_id(self)
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        let messages = convert_messages(&request.messages)?;

        let result = self
            .infer(messages)
            .await
            .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))?;

        let tool_calls: Vec<blazen_llm_core::types::ToolCall> = result
            .tool_calls
            .into_iter()
            .map(|tc| {
                let arguments = serde_json::from_str(&tc.arguments)
                    .unwrap_or_else(|_| serde_json::Value::String(tc.arguments.clone()));
                blazen_llm_core::types::ToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments,
                }
            })
            .collect();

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

        let reasoning =
            result
                .reasoning_content
                .map(|text| blazen_llm_core::types::ReasoningTrace {
                    text,
                    signature: None,
                    redacted: false,
                    effort: None,
                });

        Ok(ModelResponse {
            content: result.content,
            tool_calls,
            reasoning,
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

        let messages = convert_messages(&request.messages)?;

        let engine_stream = self
            .infer_stream(messages)
            .await
            .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))?;

        let mapped = engine_stream.map(|chunk_result| {
            chunk_result
                .map(|chunk| {
                    let tool_calls: Vec<blazen_llm_core::types::ToolCall> = chunk
                        .tool_calls
                        .into_iter()
                        .map(|tc| {
                            let arguments =
                                serde_json::from_str(&tc.arguments).unwrap_or_else(|_| {
                                    serde_json::Value::String(tc.arguments.clone())
                                });
                            blazen_llm_core::types::ToolCall {
                                id: tc.id,
                                name: tc.name,
                                arguments,
                            }
                        })
                        .collect();

                    StreamChunk {
                        delta: chunk.delta,
                        tool_calls,
                        finish_reason: chunk.finish_reason,
                        reasoning_delta: chunk.reasoning_delta,
                        citations: Vec::new(),
                        artifacts: Vec::new(),
                        usage: None,
                    }
                })
                .map_err(|e| BlazenError::stream_error(e.to_string()))
        });

        Ok(Box::pin(mapped))
    }
}

// ---------------------------------------------------------------------------
// Provider-hierarchy bridge (BaseProvider + LLMProvider)
// ---------------------------------------------------------------------------

impl blazen_llm_core::providers::root::BaseProvider for MistralRsProvider {
    fn metadata(&self) -> &blazen_llm_core::providers::root::ProviderMetadata {
        static META: std::sync::LazyLock<blazen_llm_core::providers::root::ProviderMetadata> =
            std::sync::LazyLock::new(|| {
                blazen_llm_core::providers::root::ProviderMetadata::new(
                    "mistralrs",
                    blazen_llm_core::providers::root::CapabilityKind::Llm,
                )
            });
        &META
    }
}

#[async_trait]
impl blazen_llm_core::providers::capabilities::LLMProvider for MistralRsProvider {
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
/// the underlying mistral.rs engine while preserving the existing lazy
/// auto-load-on-first-inference behavior provided by
/// [`MistralRsProvider::infer`] and [`MistralRsProvider::infer_stream`].
///
/// The impl forwards to the inherent methods on [`MistralRsProvider`] and
/// wraps [`crate::MistralRsError`] into
/// [`BlazenError::Provider`](blazen_llm_core::error::BlazenError) via
/// [`BlazenError::provider`]. The conversion is done inline here rather than
/// via a `From` impl because neither crate may host that impl without a
/// dependency cycle.
///
/// Without the upstream `engine` feature, the inherent `load`,
/// `unload`, and `is_loaded` methods on [`MistralRsProvider`] are stubs
/// that return [`MistralRsError::EngineNotAvailable`](crate::MistralRsError)
/// (for `load`), succeed as no-ops (for `unload`), or return `false` (for
/// `is_loaded`). This mirrors the behavior of `infer` / `infer_stream`
/// and lets downstream crates depend on `LocalModel` without
/// unconditionally pulling in the heavy mistral.rs runtime.
#[async_trait]
impl blazen_llm_core::traits::LocalModel for MistralRsProvider {
    async fn load(&self) -> Result<(), BlazenError> {
        MistralRsProvider::load(self)
            .await
            .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))
    }

    async fn unload(&self) -> Result<(), BlazenError> {
        MistralRsProvider::unload(self)
            .await
            .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))
    }

    async fn is_loaded(&self) -> bool {
        MistralRsProvider::is_loaded(self).await
    }

    fn device(&self) -> blazen_llm_core::device::Device {
        self.options()
            .base
            .device
            .as_deref()
            .and_then(|s| blazen_llm_core::device::Device::parse(s).ok())
            .unwrap_or(blazen_llm_core::device::Device::Cpu)
    }

    async fn load_adapter(
        &self,
        adapter_dir: &std::path::Path,
        options: blazen_llm_core::traits::AdapterOptions,
    ) -> Result<blazen_llm_core::traits::AdapterHandle, BlazenError> {
        let mounted =
            MistralRsProvider::load_adapter(self, adapter_dir, options.adapter_id, options.scale)
                .await
                .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))?;

        let memory_bytes = adapter_on_disk_bytes(adapter_dir);

        Ok(blazen_llm_core::traits::AdapterHandle {
            adapter_id: mounted.adapter_id,
            memory_bytes,
            mount_strategy: blazen_llm_core::traits::AdapterMountStrategy::Rebuilt,
        })
    }

    async fn unload_adapter(
        &self,
        handle: &blazen_llm_core::traits::AdapterHandle,
    ) -> Result<(), BlazenError> {
        MistralRsProvider::unload_adapter(self, &handle.adapter_id)
            .await
            .map_err(|e| BlazenError::provider("mistralrs", e.to_string()))
    }

    async fn list_adapters(&self) -> Vec<blazen_llm_core::traits::AdapterStatus> {
        MistralRsProvider::list_adapters(self)
            .await
            .into_iter()
            .map(|m: MountedAdapter| {
                let memory_bytes = adapter_on_disk_bytes(&m.adapter_dir);
                blazen_llm_core::traits::AdapterStatus {
                    adapter_id: m.adapter_id,
                    scale: m.scale,
                    source_dir: m.adapter_dir,
                    memory_bytes,
                }
            })
            .collect()
    }
}

/// Estimate an adapter's memory footprint by summing the canonical PEFT
/// layout files on disk: `adapter_model.safetensors` (required) +
/// `adapter_config.json` (required) + `tokenizer.json` (optional).
/// Returns `0` on any I/O error -- the manager-level orchestrator has
/// already validated the directory before calling `load_adapter`, so a
/// missing file at this point is the engine rebuild's problem to report.
fn adapter_on_disk_bytes(adapter_dir: &std::path::Path) -> u64 {
    let mut total: u64 = 0;
    for name in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer.json",
    ] {
        if let Ok(meta) = std::fs::metadata(adapter_dir.join(name)) {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use blazen_llm_core::types::{ChatMessage, ImageContent, ImageSource, MessageContent};

    /// Plain text messages pass through as text-only `ChatMessageInput`s.
    #[test]
    fn convert_text_only_message() {
        let msg = ChatMessage::user("hello world");
        let converted = convert_message(&msg).expect("text conversion should succeed");
        assert_eq!(converted.role, ChatRole::User);
        assert_eq!(converted.text, "hello world");
        assert!(converted.images.is_empty());
    }

    /// A single image content message (no surrounding text) translates
    /// into a `ChatMessageInput` with empty text and one image.
    #[test]
    fn convert_single_image_message_file_source() {
        let msg = ChatMessage {
            role: Role::User,
            content: MessageContent::Image(ImageContent {
                source: ImageSource::File {
                    path: std::path::PathBuf::from("/tmp/pic.png"),
                },
                media_type: None,
            }),
            tool_call_id: None,
            name: None,
            tool_calls: Vec::new(),
            tool_result: None,
        };
        let converted = convert_message(&msg).expect("file image conversion should succeed");
        assert_eq!(converted.role, ChatRole::User);
        assert_eq!(converted.text, "");
        assert_eq!(converted.images.len(), 1);
        assert!(matches!(
            &converted.images[0].source,
            InferenceImageSource::Path(p) if p == std::path::Path::new("/tmp/pic.png")
        ));
    }

    /// A user message containing text + a file-sourced image produces a
    /// multimodal `ChatMessageInput` with both parts attached.
    #[test]
    fn convert_mixed_text_and_file_image() {
        use std::path::PathBuf;

        let msg = ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "describe this".into(),
                },
                ContentPart::Image(ImageContent {
                    source: ImageSource::File {
                        path: PathBuf::from("/tmp/cat.png"),
                    },
                    media_type: Some("image/png".into()),
                }),
            ]),
            tool_call_id: None,
            name: None,
            tool_calls: Vec::new(),
            tool_result: None,
        };
        let converted = convert_message(&msg).expect("mixed conversion should succeed");
        assert_eq!(converted.text, "describe this");
        assert_eq!(converted.images.len(), 1);
        assert!(matches!(
            &converted.images[0].source,
            InferenceImageSource::Path(p) if p == std::path::Path::new("/tmp/cat.png")
        ));
    }

    /// Base64 images are decoded on the bridge side and passed to the
    /// engine as raw bytes.
    #[test]
    fn convert_base64_image_decodes_to_bytes() {
        // "hello" as base64 (non-image payload is fine for this unit
        // test -- actual decoding happens inside the engine layer).
        let b64 = BASE64_STANDARD.encode(b"hello");
        let msg = ChatMessage::user_image_base64("what", b64, "image/png");
        let converted = convert_message(&msg).expect("b64 conversion should succeed");
        assert_eq!(converted.text, "what");
        assert_eq!(converted.images.len(), 1);
        match &converted.images[0].source {
            InferenceImageSource::Bytes(bytes) => assert_eq!(bytes, b"hello"),
            InferenceImageSource::Path(_) => panic!("expected bytes, got path"),
        }
    }

    /// URL image sources are rejected -- the mistralrs backend does not
    /// perform network fetches.
    #[test]
    fn convert_url_image_returns_unsupported() {
        let msg =
            ChatMessage::user_image_url("what", "https://example.com/img.png", Some("image/png"));
        let err = convert_message(&msg).expect_err("URL source should be unsupported");
        assert!(
            matches!(err, BlazenError::Unsupported { .. }),
            "expected Unsupported, got {err:?}"
        );
    }

    /// Malformed base64 produces a clean `Unsupported` error rather than
    /// a panic.
    #[test]
    fn convert_bad_base64_returns_unsupported() {
        let msg = ChatMessage::user_image_base64("what", "!!!not-base64!!!", "image/png");
        let err = convert_message(&msg).expect_err("bad b64 should fail");
        assert!(matches!(err, BlazenError::Unsupported { .. }));
    }

    /// Multi-message conversations round-trip: text system + mixed user
    /// become the right sequence of `ChatMessageInput`s.
    #[test]
    fn convert_conversation_preserves_order_and_roles() {
        let b64 = BASE64_STANDARD.encode(b"fake-png");
        let messages = vec![
            ChatMessage::system("you are a vision assistant"),
            ChatMessage::user_image_base64("what is this", b64, "image/png"),
        ];
        let converted = convert_messages(&messages).expect("conversation should convert");
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].role, ChatRole::System);
        assert_eq!(converted[0].text, "you are a vision assistant");
        assert!(converted[0].images.is_empty());
        assert_eq!(converted[1].role, ChatRole::User);
        assert_eq!(converted[1].text, "what is this");
        assert_eq!(converted[1].images.len(), 1);
    }

    /// Audio / video / file parts are silently dropped; only text and
    /// images reach the engine.
    #[test]
    fn convert_drops_unsupported_content_parts() {
        use blazen_llm_core::types::{AudioContent, VideoContent};

        let msg = ChatMessage::user_parts(vec![
            ContentPart::Text {
                text: "hello".into(),
            },
            ContentPart::Audio(AudioContent::from_url("https://a.com/c.mp3")),
            ContentPart::Video(VideoContent::from_url("https://v.com/c.mp4")),
        ]);
        let converted = convert_message(&msg).expect("drop should succeed");
        assert_eq!(converted.text, "hello");
        assert!(converted.images.is_empty());
    }
}
