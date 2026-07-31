//! `macro_rules!` generator for the OpenAI-compatible cloud LLM provider
//! Node/NAPI wrappers (Groq, `OpenRouter`, Together, Mistral, `DeepSeek`,
//! Fireworks, Perplexity, xAI, Cohere).
//!
//! This mirrors the WASM `impl_compat_provider!` pattern
//! (`crates/blazen-wasm-sdk/src/providers/compat_providers.rs`): each provider
//! collapses to a single `impl_napi_provider! { … }` invocation that expands to
//! the full `Js<Name>Provider` struct + `#[napi]` impl (factory `create`,
//! `modelId` getter, `complete`, `completeWithOptions`, `stream`,
//! `streamWithOptions`, and — for the `embedding` arm — a static
//! `embeddingModel` factory).
//!
//! ## Per-provider macro parameters (for downstream codegen, e.g.
//! `BlazenProviders`):
//!
//! | param        | meaning                                          | example                                        |
//! |--------------|--------------------------------------------------|------------------------------------------------|
//! | `struct`     | generated Rust wrapper ident                     | `JsGroqProvider`                               |
//! | `wraps`      | concrete `blazen_llm` provider path              | `blazen_llm::providers::groq::GroqProvider`    |
//! | `js_name`    | JS/TS class name (drives `index.d.ts`)           | `"GroqProvider"`                               |
//! | `mod_doc`    | module-level `//!` doc text (cosmetic, not in TS)| `"JavaScript bindings for the Groq provider."` |
//! | `struct_doc` | class `JSDoc` (verbatim into `index.d.ts`)       | `"A Groq chat completion provider (...)."`     |
//! | `create_doc` | `create()` `JSDoc`                               | `"Create a new Groq provider."`                |
//! | `embedding`  | (optional block) embedding-model factory params  | see the `embedding { … }` arm below            |
//!
//! The optional `embedding { … }` block additionally needs:
//! | param          | meaning                                       | example                                         |
//! |----------------|-----------------------------------------------|-------------------------------------------------|
//! | `env_provider` | provider key for `embedding_from_options`     | `"together"`                                     |
//! | `doc1`         | first `JSDoc` line of `embeddingModel`        | `"Build a Together AI embedding model ..."`      |
//! | `doc2`         | trailing `JSDoc` line (rendered after a blank)| "Defaults to `togethercomputer/...` (768 ...)."  |

/// Generate a NAPI provider class wrapping a concrete
/// `blazen_llm::providers::*::*Provider` type.
///
/// Two arms:
/// * plain chat-only provider, and
/// * chat provider **with** a static `embeddingModel(...)` factory (Together,
///   Fireworks, Cohere) — pass the trailing `embedding { … }` block.
///
/// The expansion reproduces the previous hand-written wrappers byte-for-byte,
/// including the exact `#[allow(...)]` set, the method source order, and the
/// `JSDoc` text that flows into `index.d.ts`.
macro_rules! impl_napi_provider {
    // ---- chat-only provider -------------------------------------------------
    (
        struct $wrapper:ident,
        wraps $rust_provider:path,
        js_name $js_name:literal,
        mod_doc $_mod_doc:literal,
        struct_doc $struct_doc:literal,
        create_doc $create_doc:literal $(,)?
    ) => {
        $crate::providers::_macro::impl_napi_provider! {
            @emit
            struct $wrapper,
            wraps $rust_provider,
            js_name $js_name,
            struct_doc $struct_doc,
            create_doc $create_doc,
            embedding_fn { }
        }
    };

    // ---- chat provider + static embeddingModel() factory --------------------
    (
        struct $wrapper:ident,
        wraps $rust_provider:path,
        js_name $js_name:literal,
        mod_doc $_mod_doc:literal,
        struct_doc $struct_doc:literal,
        create_doc $create_doc:literal,
        embedding {
            env_provider $env_provider:literal,
            doc1 $embed_doc1:literal,
            doc2 $embed_doc2:literal $(,)?
        } $(,)?
    ) => {
        $crate::providers::_macro::impl_napi_provider! {
            @emit
            struct $wrapper,
            wraps $rust_provider,
            js_name $js_name,
            struct_doc $struct_doc,
            create_doc $create_doc,
            embedding_fn {
                #[doc = $embed_doc1]
                #[doc = ""]
                #[doc = $embed_doc2]
                #[napi(js_name = "embeddingModel")]
                pub fn embedding_model(
                    options: Option<$crate::generated::JsProviderOptions>,
                ) -> ::napi::bindgen_prelude::Result<
                    $crate::providers::embedding_models::JsOpenAiCompatEmbeddingModel,
                > {
                    let opts: ::blazen_llm::types::provider_options::ProviderOptions =
                        options.map(Into::into).unwrap_or_default();
                    Ok($crate::providers::embedding_models::JsOpenAiCompatEmbeddingModel::wrap(
                        ::std::sync::Arc::new(
                            ::blazen_llm::providers::openai_compat::OpenAiCompatEmbeddingModel::embedding_from_options(
                                $env_provider,
                                opts,
                            )
                            .map_err($crate::error::blazen_error_to_napi)?,
                        ),
                    ))
                }
            }
        }
    };

    // ---- internal: single source of truth for the generated impl ------------
    (
        @emit
        struct $wrapper:ident,
        wraps $rust_provider:path,
        js_name $js_name:literal,
        struct_doc $struct_doc:literal,
        create_doc $create_doc:literal,
        embedding_fn { $($embedding_fn:tt)* }
    ) => {
        #[doc = $struct_doc]
        #[napi(js_name = $js_name)]
        pub struct $wrapper {
            inner: ::std::sync::Arc<$rust_provider>,
        }

        #[napi]
        #[allow(
            clippy::must_use_candidate,
            clippy::missing_errors_doc,
            clippy::needless_pass_by_value,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        impl $wrapper {
            #[doc = $create_doc]
            #[napi(factory)]
            pub fn create(
                options: Option<$crate::generated::JsProviderOptions>,
            ) -> ::napi::bindgen_prelude::Result<Self> {
                let opts: ::blazen_llm::types::provider_options::ProviderOptions =
                    options.map(Into::into).unwrap_or_default();
                Ok(Self {
                    inner: ::std::sync::Arc::new(
                        <$rust_provider>::from_options(opts)
                            .map_err($crate::error::blazen_error_to_napi)?,
                    ),
                })
            }

            /// Get the model ID.
            #[napi(js_name = "modelId", getter)]
            pub fn model_id(&self) -> String {
                ::blazen_llm::Model::model_id(&*self.inner).to_owned()
            }

            $($embedding_fn)*

            /// Perform a chat completion.
            #[napi]
            pub async fn complete(
                &self,
                messages: Vec<&$crate::types::JsChatMessage>,
            ) -> ::napi::bindgen_prelude::Result<$crate::types::JsModelResponse> {
                let chat_messages: Vec<::blazen_llm::types::ChatMessage> =
                    messages.iter().map(|m| m.inner.clone()).collect();
                let request = ::blazen_llm::types::ModelRequest::new(chat_messages);
                let response = ::blazen_llm::Model::complete(&*self.inner, request)
                    .await
                    .map_err($crate::error::llm_error_to_napi)?;
                Ok($crate::types::build_response(response))
            }

            /// Perform a chat completion with additional options.
            #[napi(js_name = "completeWithOptions")]
            pub async fn complete_with_options(
                &self,
                messages: Vec<&$crate::types::JsChatMessage>,
                options: $crate::types::JsModelOptions,
            ) -> ::napi::bindgen_prelude::Result<$crate::types::JsModelResponse> {
                let chat_messages: Vec<::blazen_llm::types::ChatMessage> =
                    messages.iter().map(|m| m.inner.clone()).collect();
                let mut request = ::blazen_llm::types::ModelRequest::new(chat_messages);
                if let Some(temp) = options.temperature {
                    request.temperature = Some(temp as f32);
                }
                if let Some(max) = options.max_tokens {
                    request.max_tokens = Some(max as u32);
                }
                if let Some(top_p) = options.top_p {
                    request.top_p = Some(top_p as f32);
                }
                if let Some(model) = options.model {
                    request.model = Some(model);
                }
                if let Some(tools) = options.tools {
                    request.tools = tools
                        .into_iter()
                        .map(|t| ::blazen_llm::types::ToolDefinition {
                            name: t.name,
                            description: t.description,
                            parameters: t.parameters,
                        })
                        .collect();
                }
                if let Some(fmt) = options.response_format {
                    request = request.with_response_format(fmt);
                }
                let response = ::blazen_llm::Model::complete(&*self.inner, request)
                    .await
                    .map_err($crate::error::llm_error_to_napi)?;
                Ok($crate::types::build_response(response))
            }

            /// Stream a chat completion.
            #[napi]
            pub async fn stream(
                &self,
                messages: Vec<&$crate::types::JsChatMessage>,
                on_chunk: $crate::providers::model::StreamChunkCallbackTsfn,
            ) -> ::napi::bindgen_prelude::Result<()> {
                let chat_messages: Vec<::blazen_llm::types::ChatMessage> =
                    messages.iter().map(|m| m.inner.clone()).collect();
                let request = ::blazen_llm::types::ModelRequest::new(chat_messages);
                let stream = ::blazen_llm::Model::stream(&*self.inner, request)
                    .await
                    .map_err($crate::error::llm_error_to_napi)?;
                let mut stream = ::std::pin::pin!(stream);
                while let Some(result) = ::tokio_stream::StreamExt::next(&mut stream).await {
                    match result {
                        Ok(chunk) => {
                            on_chunk.call(
                                $crate::types::build_stream_chunk(chunk),
                                ::napi::threadsafe_function::ThreadsafeFunctionCallMode::Blocking,
                            );
                        }
                        Err(e) => return Err(::napi::Error::from_reason(e.to_string())),
                    }
                }
                Ok(())
            }

            /// Stream a chat completion with additional options.
            #[napi(js_name = "streamWithOptions")]
            pub async fn stream_with_options(
                &self,
                messages: Vec<&$crate::types::JsChatMessage>,
                on_chunk: $crate::providers::model::StreamChunkCallbackTsfn,
                options: $crate::types::JsModelOptions,
            ) -> ::napi::bindgen_prelude::Result<()> {
                let chat_messages: Vec<::blazen_llm::types::ChatMessage> =
                    messages.iter().map(|m| m.inner.clone()).collect();
                let mut request = ::blazen_llm::types::ModelRequest::new(chat_messages);
                if let Some(temp) = options.temperature {
                    request.temperature = Some(temp as f32);
                }
                if let Some(max) = options.max_tokens {
                    request.max_tokens = Some(max as u32);
                }
                if let Some(top_p) = options.top_p {
                    request.top_p = Some(top_p as f32);
                }
                if let Some(model) = options.model {
                    request.model = Some(model);
                }
                if let Some(tools) = options.tools {
                    request.tools = tools
                        .into_iter()
                        .map(|t| ::blazen_llm::types::ToolDefinition {
                            name: t.name,
                            description: t.description,
                            parameters: t.parameters,
                        })
                        .collect();
                }
                if let Some(fmt) = options.response_format {
                    request = request.with_response_format(fmt);
                }
                let stream = ::blazen_llm::Model::stream(&*self.inner, request)
                    .await
                    .map_err($crate::error::llm_error_to_napi)?;
                let mut stream = ::std::pin::pin!(stream);
                while let Some(result) = ::tokio_stream::StreamExt::next(&mut stream).await {
                    match result {
                        Ok(chunk) => {
                            on_chunk.call(
                                $crate::types::build_stream_chunk(chunk),
                                ::napi::threadsafe_function::ThreadsafeFunctionCallMode::Blocking,
                            );
                        }
                        Err(e) => return Err(::napi::Error::from_reason(e.to_string())),
                    }
                }
                Ok(())
            }
        }
    };
}

pub(crate) use impl_napi_provider;
