//! Per-engine LLM `#[uniffi::Object]` providers.
//!
//! Each `<Engine>Provider` here is a thin UniFFI-exported wrapper around
//! the matching canonical concrete provider in
//! [`blazen_llm::providers`]. Foreign bindgen (Go / Swift / Kotlin /
//! Ruby) emits a real class per engine — `OpenAiProvider`,
//! `AnthropicProvider`, `GeminiProvider`, `AzureOpenAiProvider`,
//! `BedrockProvider`, `MistralProvider`, `FireworksProvider`,
//! `DeepSeekProvider`, `PerplexityProvider`, `TogetherProvider`,
//! `GroqProvider`, `OpenRouterProvider`, `CohereProvider`,
//! `XaiProvider`, `ZaiProvider`, `FalLlmProvider` — rather than overloading the central
//! `Model` opaque factory in [`crate::llm`].
//!
//! Completion routes through
//! [`blazen_llm::providers::capabilities::LLMProvider::complete`] using
//! the wire-format [`crate::llm::ModelRequest`] / [`crate::llm::ModelResponse`]
//! conversions defined in [`crate::llm`].
//!
//! ## Naming
//!
//! `blazen_llm::providers::fal::FalProvider` is the LLM-capable
//! Fal client; the per-capability concretes (`FalTtsProvider`,
//! `FalSttProvider`, `FalMusicProvider`, `FalVcProvider`,
//! `FalImageGenProvider`, ...) wrap the same upstream type for their
//! respective capability surfaces. The uniffi LLM wrapper here is named
//! [`FalLlmProvider`] to disambiguate at the binding-surface layer.

#![allow(unused_imports)]

use std::sync::Arc;

use crate::errors::BlazenError;
use crate::llm::{ModelRequest, ModelResponse};

// ---------------------------------------------------------------------------
// `impl_uniffi_provider!` — one macro, one invocation per engine
// ---------------------------------------------------------------------------
//
// Mirrors the WASM SDK's `impl_compat_provider!`
// (`crates/blazen-wasm-sdk/src/providers/compat_providers.rs`): every
// per-engine LLM wrapper collapses to a single `impl_uniffi_provider! { … }`
// invocation that expands to ALL of the engine's repeated blocks:
//
//   1. the `#[derive(uniffi::Object)]` struct (+ struct doc)
//   2. the `#[uniffi::export(async_runtime = "tokio")]` impl carrying the
//      caller-supplied `new` constructor verbatim + the generated `complete`
//   3. the `#[uniffi::export]` blocking impl (`complete_blocking`)
//   4. the `BaseProvider` + `LlmProvider` capability-trait impls
//   5. the per-engine `<stem>_complete_streaming` (+ `_blocking`) exports
//   6. `as_model()` (capability-erasing accessor)
//   7. the exported `to_model()` constructor
//   8. the exported `as_llm_provider()` upcast
//
// PROVEN (uniffi 0.31.1, this workspace): `#[uniffi::export]` emitted from a
// `macro_rules!` body DOES register in the UniFFI metadata — the
// `UNIFFI_META_* / uniffi_blazen_uniffi_checksum_* / _fn_*` symbols all appear
// in the compiled artefact, identical to the hand-written form. (The macro
// expands *in this binding crate*, which is the only requirement — uniffi
// metadata is collected per-crate from post-`macro_rules!`-expansion tokens.)
//
// ── Per-engine macro parameters (the entire codegen spec) ──────────────────
//   $(#[cfg(...)])?      optional cfg gate (e.g. `#[cfg(feature = "llamacpp")]`)
//   name        = Ident  the wrapper/binding type name (e.g. `GroqProvider`)
//   inner       = Type   the wrapped concrete `Arc<inner>` type
//                        (e.g. `blazen_llm::providers::groq::GroqProvider`)
//   provider_id = Literal the stable id string (e.g. `"groq"`)
//   stream_fn   = Ident  the async streaming export name
//                        (e.g. `groq_provider_complete_streaming`).
//   stream_fn_blocking
//               = Ident  the blocking streaming export name
//                        (e.g. `groq_provider_complete_streaming_blocking`).
//                        Both passed explicitly (rather than concatenated from a
//                        stem) so the macro needs no `paste`/ident-concat crate,
//                        and because the stem is NOT a pure function of `name`
//                        (e.g. `LmStudioProvider` → `lm_studio_provider_*`,
//                        `MistralRsProvider` → `mistralrs_provider_*`,
//                        `CandleLlmProvider` → `candle_provider_*`).
//   stream_doc / stream_doc_blocking / to_model_doc / as_llm_provider_doc /
//   struct_doc  = { ... } doc-comment blocks (`/// …` lines) for each exported
//                        item. Passed verbatim — and they MUST match the prior
//                        hand-written text exactly, because uniffi 0.31 folds the
//                        docstring into the per-function metadata checksum, so any
//                        wording change shows up as a bindings drift. (`to_model`
//                        + `as_llm_provider` differ for OpenAI vs the rest; the
//                        stream docs embed the engine type + stream-fn name.)
//   new         = item   the FULL `#[uniffi::constructor]` `new` fn, verbatim —
//                        the only genuinely engine-specific *logic* (signature +
//                        body differ across cloud / azure / bedrock / fal /
//                        openai-compat / ollama / local backends). Kept verbatim
//                        so the generated FFI surface is byte-identical.
macro_rules! impl_uniffi_provider {
    (
        $(#[$cfg:meta])*
        name = $wrapper:ident,
        inner = $inner:ty,
        provider_id = $pid:literal,
        stream_fn = $stream_fn:ident,
        stream_fn_blocking = $stream_fn_blocking:ident,
        stream_doc = { $(#[$stream_doc:meta])* },
        stream_doc_blocking = { $(#[$stream_doc_blocking:meta])* },
        to_model_doc = { $(#[$to_model_doc:meta])* },
        as_llm_provider_doc = { $(#[$as_llm_doc:meta])* },
        struct_doc = { $(#[$struct_attr:meta])* },
        new = { $new_fn:item }
    ) => {
        $(#[$cfg])*
        $(#[$struct_attr])*
        #[derive(uniffi::Object)]
        pub struct $wrapper {
            inner: Arc<$inner>,
        }

        $(#[$cfg])*
        #[uniffi::export(async_runtime = "tokio")]
        impl $wrapper {
            $new_fn

            /// Perform a non-streaming chat / completion request.
            pub async fn complete(
                self: Arc<Self>,
                request: ModelRequest,
            ) -> Result<ModelResponse, BlazenError> {
                use blazen_llm::providers::capabilities::LLMProvider as _;
                let core_req: blazen_llm::types::ModelRequest = request.try_into()?;
                let core_res = self.inner.complete(core_req).await?;
                Ok(core_res.into())
            }
        }

        $(#[$cfg])*
        #[uniffi::export]
        impl $wrapper {
            /// Synchronous variant of [`complete`](Self::complete).
            pub fn complete_blocking(
                self: Arc<Self>,
                request: ModelRequest,
            ) -> Result<ModelResponse, BlazenError> {
                let this = Arc::clone(&self);
                crate::runtime::runtime().block_on(async move { this.complete(request).await })
            }
        }

        $(#[$cfg])*
        #[async_trait::async_trait]
        impl crate::concrete::bases::BaseProvider for $wrapper {
            fn provider_id(&self) -> String {
                $pid.to_string()
            }
            fn capability(&self) -> crate::concrete::bases::CapabilityKind {
                crate::concrete::bases::CapabilityKind::Llm
            }
        }

        $(#[$cfg])*
        #[async_trait::async_trait]
        impl crate::concrete::bases::LlmProvider for $wrapper {
            fn provider_id(&self) -> String {
                $pid.to_string()
            }
            fn capability(&self) -> crate::concrete::bases::CapabilityKind {
                crate::concrete::bases::CapabilityKind::Llm
            }

            async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
                use blazen_llm::providers::capabilities::LLMProvider as _;
                let core_req: blazen_llm::types::ModelRequest = request.try_into()?;
                let core_res = self.inner.complete(core_req).await?;
                Ok(core_res.into())
            }
        }

        $(#[$cfg])*
        $(#[$stream_doc])*
        #[uniffi::export(async_runtime = "tokio")]
        pub async fn $stream_fn(
            provider: Arc<$wrapper>,
            request: ModelRequest,
            sink: Arc<dyn crate::streaming::CompletionStreamSink>,
        ) -> Result<(), BlazenError> {
            drive_provider_stream(provider.inner.as_ref(), request, sink).await
        }

        $(#[$cfg])*
        $(#[$stream_doc_blocking])*
        #[uniffi::export]
        pub fn $stream_fn_blocking(
            provider: Arc<$wrapper>,
            request: ModelRequest,
            sink: Arc<dyn crate::streaming::CompletionStreamSink>,
        ) -> Result<(), BlazenError> {
            crate::runtime::runtime().block_on($stream_fn(provider, request, sink))
        }

        $(#[$cfg])*
        impl $wrapper {
            /// Erase the wrapped provider to `Arc<dyn blazen_llm::Model>` for
            /// registration in the unified [`UniffiModelManager`] registry.
            ///
            /// `pub` (not `pub(crate)`) so the cabi layer
            /// (`blazen-cabi`'s `BlazenLlmProvider`) can carry the real
            /// `Arc<dyn Model>` — which streams — alongside the
            /// capability-erased completion trait, enabling by-name
            /// streaming through the C-ABI `ModelManager`.
            pub fn as_model(&self) -> Arc<dyn blazen_llm::Model> {
                Arc::clone(&self.inner) as Arc<dyn blazen_llm::Model>
            }
        }

        $(#[$cfg])*
        #[uniffi::export]
        impl $wrapper {
            $(#[$to_model_doc])*
            #[must_use]
            pub fn to_model(&self) -> Arc<crate::manager::UniffiModel> {
                crate::manager::UniffiModel::from_inner(self.as_model())
            }
        }

        $(#[$cfg])*
        #[uniffi::export]
        impl $wrapper {
            $(#[$as_llm_doc])*
            #[must_use]
            pub fn as_llm_provider(
                self: std::sync::Arc<Self>,
            ) -> std::sync::Arc<dyn crate::concrete::bases::LlmProvider> {
                self
            }
        }
    };
}
// ---------------------------------------------------------------------------
// Per-engine providers — one `impl_uniffi_provider!` invocation each.
// ---------------------------------------------------------------------------
//
// Every block below was hand-written ~7× per engine before; it is now a
// single macro invocation. The only engine-specific code is the `new`
// constructor (kept verbatim) + the struct doc + the id/stream-fn names +
// the exact doc strings (uniffi 0.31 hashes docstrings into the checksum,
// so they are passed verbatim to keep the generated bindings byte-identical).

impl_uniffi_provider! {
    name = OpenAiProvider,
    inner = blazen_llm::providers::openai::OpenAiProvider,
    provider_id = "openai",
    stream_fn = openai_provider_complete_streaming,
    stream_fn_blocking = openai_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`OpenAiProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`openai_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration with
        /// [`UniffiModelManager::register_model`].
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object, so it can be passed to `Bot`/`Agent`/`ContinualAgent`/
        /// `CacheManager` constructors from foreign bindings (Go/Swift/Kotlin/
        /// Ruby), which — unlike native Rust — do not synthesize the implicit
        /// upcast.
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::openai::OpenAiProvider`].
    },
    new = {
        /// Construct a new OpenAI provider.
        ///
        /// `api_key` — bearer token. `model` overrides the provider's
        /// default chat model when `Some`. `base_url` overrides the official
        /// `https://api.openai.com/v1` endpoint (for proxies / local
        /// OpenAI-compatible servers).
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, model: Option<String>, base_url: Option<String>) -> Arc<Self> {
            let mut inner = blazen_llm::providers::openai::OpenAiProvider::new(api_key);
            if let Some(m) = model {
                inner = inner.with_model(m);
            }
            if let Some(url) = base_url {
                inner = inner.with_base_url(url);
            }
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = AnthropicProvider,
    inner = blazen_llm::providers::anthropic::AnthropicProvider,
    provider_id = "anthropic",
    stream_fn = anthropic_provider_complete_streaming,
    stream_fn_blocking = anthropic_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`AnthropicProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`anthropic_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::anthropic::AnthropicProvider`].
    },
    new = {
        /// Construct a new Anthropic provider.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, model: Option<String>, base_url: Option<String>) -> Arc<Self> {
            let mut inner = blazen_llm::providers::anthropic::AnthropicProvider::new(api_key);
            if let Some(m) = model {
                inner = inner.with_model(m);
            }
            if let Some(url) = base_url {
                inner = inner.with_base_url(url);
            }
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = GeminiProvider,
    inner = blazen_llm::providers::gemini::GeminiProvider,
    provider_id = "gemini",
    stream_fn = gemini_provider_complete_streaming,
    stream_fn_blocking = gemini_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`GeminiProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`gemini_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::gemini::GeminiProvider`].
    },
    new = {
        /// Construct a new Gemini provider.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, model: Option<String>, base_url: Option<String>) -> Arc<Self> {
            let mut inner = blazen_llm::providers::gemini::GeminiProvider::new(api_key);
            if let Some(m) = model {
                inner = inner.with_model(m);
            }
            if let Some(url) = base_url {
                inner = inner.with_base_url(url);
            }
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = AzureOpenAiProvider,
    inner = blazen_llm::providers::azure::AzureOpenAiProvider,
    provider_id = "azure-openai",
    stream_fn = azure_openai_provider_complete_streaming,
    stream_fn_blocking = azure_openai_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`AzureOpenAiProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`azure_openai_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::azure::AzureOpenAiProvider`].
        ///
        /// Azure determines the underlying model from the `deployment_name`
        /// (and the URL from `resource_name` + `deployment_name`), so this
        /// concrete intentionally does NOT expose a separate `model` argument.
    },
    new = {
        /// Construct a new Azure OpenAI provider.
        ///
        /// `resource_name` is the Azure resource (e.g. `"my-resource"`) that
        /// forms part of the URL host (`<resource>.openai.azure.com`).
        /// `deployment_name` is the Azure deployment id — this doubles as
        /// the model selector (Azure routes by deployment, not model name).
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, resource_name: String, deployment_name: String) -> Arc<Self> {
            let inner = blazen_llm::providers::azure::AzureOpenAiProvider::new(
                api_key,
                resource_name,
                deployment_name,
            );
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = BedrockProvider,
    inner = blazen_llm::providers::bedrock::BedrockProvider,
    provider_id = "bedrock",
    stream_fn = bedrock_provider_complete_streaming,
    stream_fn_blocking = bedrock_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`BedrockProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`bedrock_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::bedrock::BedrockProvider`].
    },
    new = {
        /// Construct a new Bedrock provider.
        ///
        /// `region` is the AWS region (e.g. `"us-east-1"`).
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, region: String, model: Option<String>) -> Arc<Self> {
            let mut inner = blazen_llm::providers::bedrock::BedrockProvider::new(api_key, region);
            if let Some(m) = model {
                inner = inner.with_model(m);
            }
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = FalLlmProvider,
    inner = blazen_llm::providers::fal::FalProvider,
    provider_id = "fal",
    stream_fn = fal_llm_provider_complete_streaming,
    stream_fn_blocking = fal_llm_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`FalLlmProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`fal_llm_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::fal::FalProvider`].
        ///
        /// Named `FalLlmProvider` (not `FalProvider`) at the binding-surface
        /// layer to disambiguate from the per-capability `FalTtsProvider` /
        /// `FalSttProvider` / `FalMusicProvider` / `FalVcProvider` /
        /// `FalImageGenProvider` concretes. The Rust-side upstream type retains
        /// its original name (`blazen_llm::providers::fal::FalProvider`).
        ///
        /// `base_url` overrides the queue base URL
        /// (default `https://queue.fal.run`) — used for proxies / staging
        /// environments.
    },
    new = {
        /// Construct a new fal.ai LLM provider.
        ///
        /// `model` is the underlying LLM model id sent in the request body
        /// (e.g. `"anthropic/claude-sonnet-4.5"`, `"openai/gpt-4o"`).
        /// `base_url` overrides the default queue URL.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(api_key: String, model: Option<String>, base_url: Option<String>) -> Arc<Self> {
            let mut inner = blazen_llm::providers::fal::FalProvider::new(api_key);
            if let Some(m) = model {
                inner = inner.with_llm_model(m);
            }
            if let Some(url) = base_url {
                inner = inner.with_base_url(url);
            }
            Arc::new(Self {
                inner: Arc::new(inner),
            })
        }
    }
}

impl_uniffi_provider! {
    name = OpenAiCompatProvider,
    inner = blazen_llm::providers::openai_compat::OpenAiCompatProvider,
    provider_id = "openai-compat",
    stream_fn = openai_compat_provider_complete_streaming,
    stream_fn_blocking = openai_compat_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`OpenAiCompatProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`openai_compat_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::providers::openai_compat::OpenAiCompatProvider`].
        ///
        /// Targets any service that speaks the official OpenAI Chat Completions
        /// wire format (vLLM, llama-server, local proxies, ...) using
        /// `Authorization: Bearer <api_key>` auth.
    },
    new = {
        /// Construct a new OpenAI-compatible provider.
        ///
        /// `provider_name` is the logical id reported by the provider.
        /// `base_url` is the server root (e.g. `http://localhost:8000/v1`).
        /// `api_key` is the bearer token. `model` is the default chat model.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(
            provider_name: String,
            base_url: String,
            api_key: String,
            model: String,
        ) -> Arc<Self> {
            let config = blazen_llm::providers::openai_compat::OpenAiCompatConfig {
                provider_name,
                base_url,
                api_key,
                default_model: model,
                auth_method: blazen_llm::providers::openai_compat::AuthMethod::Bearer,
                extra_headers: Vec::new(),
                query_params: Vec::new(),
                supports_model_listing: false,
            };
            let provider = blazen_llm::providers::openai_compat::OpenAiCompatProvider::new(config);
            Arc::new(Self {
                inner: Arc::new(provider),
            })
        }
    }
}

impl_uniffi_provider! {
    name = OllamaProvider,
    inner = blazen_llm::CustomProviderHandle,
    provider_id = "ollama",
    stream_fn = ollama_provider_complete_streaming,
    stream_fn_blocking = ollama_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`OllamaProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`ollama_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping an Ollama server via
        /// [`blazen_llm::CustomProviderHandle`] (built by [`blazen_llm::ollama`]).
    },
    new = {
        /// Construct a new Ollama provider targeting
        /// `http://{host}:{port}/v1`.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(host: String, port: u16, model: String) -> Arc<Self> {
            let provider = blazen_llm::ollama(host, port, model);
            Arc::new(Self {
                inner: Arc::new(provider),
            })
        }
    }
}

impl_uniffi_provider! {
    name = LmStudioProvider,
    inner = blazen_llm::CustomProviderHandle,
    provider_id = "lm-studio",
    stream_fn = lm_studio_provider_complete_streaming,
    stream_fn_blocking = lm_studio_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`LmStudioProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`lm_studio_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping an LM Studio server via
        /// [`blazen_llm::CustomProviderHandle`] (built by
        /// [`blazen_llm::lm_studio`]).
    },
    new = {
        /// Construct a new LM Studio provider targeting
        /// `http://{host}:{port}/v1`.
        #[uniffi::constructor]
        #[must_use]
        pub fn new(host: String, port: u16, model: String) -> Arc<Self> {
            let provider = blazen_llm::lm_studio(host, port, model);
            Arc::new(Self {
                inner: Arc::new(provider),
            })
        }
    }
}

impl_uniffi_provider! {
    #[cfg(feature = "mistralrs")]
    name = MistralRsProvider,
    inner = blazen_llm::MistralRsProvider,
    provider_id = "mistralrs",
    stream_fn = mistralrs_provider_complete_streaming,
    stream_fn_blocking = mistralrs_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`MistralRsProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`mistralrs_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::MistralRsProvider`].
    },
    new = {
        /// Construct a local mistral.rs chat-completion provider.
        ///
        /// `model_id` is a `HuggingFace` repo id or local GGUF path. The
        /// optional `device`/`quantization` strings follow Blazen's parser
        /// format (`"cpu"`, `"cuda:0"`, `"metal"`, `"q4_k_m"`, ...). Set
        /// `vision = true` for multimodal models (LLaVA / Qwen2-VL).
        #[uniffi::constructor]
        pub fn new(
            model_id: String,
            device: Option<String>,
            quantization: Option<String>,
            context_length: Option<u32>,
            vision: bool,
        ) -> Result<Arc<Self>, BlazenError> {
            let opts = blazen_llm::MistralRsOptions {
                base: blazen_local_llm::LocalLlmOptions {
                    model_id: Some(model_id),
                    quantization,
                    device,
                    context_length: context_length.map(|c| c as usize),
                    ..blazen_local_llm::LocalLlmOptions::default()
                },
                max_batch_size: None,
                chat_template: None,
                vision,
            };
            let provider = blazen_llm::MistralRsProvider::from_options(opts).map_err(|e| {
                BlazenError::Provider {
                    kind: "MistralRsInit".into(),
                    message: e.to_string(),
                    provider: Some("mistralrs".into()),
                    status: None,
                    endpoint: None,
                    request_id: None,
                    detail: None,
                    retry_after_ms: None,
                }
            })?;
            Ok(Arc::new(Self {
                inner: Arc::new(provider),
            }))
        }
    }
}

impl_uniffi_provider! {
    #[cfg(feature = "llamacpp")]
    name = LlamaCppProvider,
    inner = blazen_llm::LlamaCppProvider,
    provider_id = "llamacpp",
    stream_fn = llamacpp_provider_complete_streaming,
    stream_fn_blocking = llamacpp_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`LlamaCppProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`llamacpp_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::LlamaCppProvider`].
    },
    new = {
        /// Construct a local llama.cpp chat-completion provider.
        ///
        /// `model_path` is either a local GGUF file path or a `HuggingFace`
        /// repo id; `n_gpu_layers` offloads the given number of layers to the
        /// GPU when the device supports it.
        #[uniffi::constructor]
        pub fn new(
            model_path: String,
            device: Option<String>,
            quantization: Option<String>,
            context_length: Option<u32>,
            n_gpu_layers: Option<u32>,
        ) -> Result<Arc<Self>, BlazenError> {
            let opts = blazen_llm::LlamaCppOptions {
                base: blazen_local_llm::LocalLlmOptions {
                    model_id: Some(model_path),
                    device,
                    quantization,
                    context_length: context_length.map(|c| c as usize),
                    ..blazen_local_llm::LocalLlmOptions::default()
                },
                n_gpu_layers,
            };
            let provider = crate::runtime::runtime()
                .block_on(async { blazen_llm::LlamaCppProvider::from_options(opts).await })
                .map_err(|e| BlazenError::Provider {
                    kind: "LlamaCppInit".into(),
                    message: e.to_string(),
                    provider: Some("llamacpp".into()),
                    status: None,
                    endpoint: None,
                    request_id: None,
                    detail: None,
                    retry_after_ms: None,
                })?;
            Ok(Arc::new(Self {
                inner: Arc::new(provider),
            }))
        }
    }
}

impl_uniffi_provider! {
    #[cfg(feature = "candle-llm")]
    name = CandleLlmProvider,
    inner = blazen_llm::CandleLlmModel,
    provider_id = "candle",
    stream_fn = candle_provider_complete_streaming,
    stream_fn_blocking = candle_provider_complete_streaming_blocking,
    stream_doc = {
        /// Stream a chat / completion from [`CandleLlmProvider`] into `sink`.
    },
    stream_doc_blocking = {
        /// Synchronous variant of [`candle_provider_complete_streaming`].
    },
    to_model_doc = {
        /// Box this provider into a [`UniffiModel`] for registration.
    },
    as_llm_provider_doc = {
        /// Upcast this concrete provider to the capability-erased `LlmProvider`
        /// trait object for `Bot`/`Agent`/`ContinualAgent`/`CacheManager`
        /// constructors from foreign bindings (Go/Swift/Kotlin/Ruby).
    },
    struct_doc = {
        /// Concrete LLM provider wrapping
        /// [`blazen_llm::CandleLlmProvider`] through the
        /// [`blazen_llm::CandleLlmModel`] trait bridge.
    },
    new = {
        /// Construct a local candle chat-completion provider.
        ///
        /// `model_id` is a `HuggingFace` repo id; `revision` pins a specific
        /// branch / tag / commit. The optional `device`/`quantization`
        /// strings follow Blazen's parser format.
        #[uniffi::constructor]
        pub fn new(
            model_id: String,
            device: Option<String>,
            quantization: Option<String>,
            revision: Option<String>,
            context_length: Option<u32>,
        ) -> Result<Arc<Self>, BlazenError> {
            let opts = blazen_llm::CandleLlmOptions {
                base: blazen_local_llm::LocalLlmOptions {
                    model_id: Some(model_id),
                    device,
                    quantization,
                    revision,
                    context_length: context_length.map(|c| c as usize),
                    ..blazen_local_llm::LocalLlmOptions::default()
                },
                force_safetensors: false,
            };
            let provider = blazen_llm::CandleLlmProvider::from_options(opts).map_err(|e| {
                BlazenError::Provider {
                    kind: "CandleLlmInit".into(),
                    message: e.to_string(),
                    provider: Some("candle".into()),
                    status: None,
                    endpoint: None,
                    request_id: None,
                    detail: None,
                    retry_after_ms: None,
                }
            })?;
            let bridge = blazen_llm::CandleLlmModel::new(provider);
            Ok(Arc::new(Self {
                inner: Arc::new(bridge),
            }))
        }
    }
}

// The OpenAI-compatible engine invocations (Groq, Together, Mistral, DeepSeek,
// Fireworks, Perplexity, xAI, Cohere, Z.AI, OpenRouter) are generated by
// `blazen-provider-codegen` and live in `generated_llm.rs` (regenerate with
// `stamp-providers --bindings ../Blazen`). The `impl_uniffi_provider!` macro,
// the bespoke engine invocations above, and the `drive_provider_stream` helper
// below all stay hand-written here.
include!("generated_llm.rs");

// ---------------------------------------------------------------------------
// Per-engine streaming free functions
// ---------------------------------------------------------------------------
//
// Each engine gets a `<engine>_complete_streaming` (+ `_blocking`) free
// function mirroring the central
// [`crate::streaming::complete_streaming`]. The polymorphic
// [`crate::concrete::bases::LlmProvider`] trait still only declares
// `complete` (non-streaming) — UniFFI cannot export generic functions and
// cannot dispatch `dyn` over an async-streaming trait method ergonomically
// across all four foreign languages, so streaming is exposed as a thin
// per-engine free function over the shared
// [`crate::streaming::drive_completion_stream`] helper instead. Each
// function converts the wire-format [`ModelRequest`], starts the engine's
// `stream()` (surfacing a failed *start* both to the caller and the sink),
// then delegates the drive loop to the shared helper.
//
// The two per-engine streaming exports are now emitted by
// `impl_uniffi_provider!` (proven to register in the UniFFI metadata under
// uniffi 0.31.1); only the shared `drive_provider_stream` helper below stays
// hand-written, since it is an ordinary (non-exported) async fn.

use crate::streaming::{CompletionStreamSink, clone_error, drive_completion_stream};

/// Shared drive loop for every per-engine async streaming export emitted by
/// `impl_uniffi_provider!`. An ordinary (non-exported) helper: it converts the
/// wire-format request, starts the engine's `stream()` (surfacing a failed
/// *start* to both caller and sink), then delegates to the central drive loop.
async fn drive_provider_stream<P>(
    inner: &P,
    request: ModelRequest,
    sink: Arc<dyn CompletionStreamSink>,
) -> Result<(), BlazenError>
where
    P: blazen_llm::providers::capabilities::LLMProvider + ?Sized,
{
    let core_request: blazen_llm::types::ModelRequest = match request.try_into() {
        Ok(r) => r,
        Err(err) => {
            let _ = sink.on_error(clone_error(&err)).await;
            return Err(err);
        }
    };
    let stream = match inner.stream(core_request).await {
        Ok(s) => s,
        Err(err) => {
            // Surface a failed start both to the caller (return Err) and to
            // the sink, matching the central `complete_streaming` contract.
            let wire_err = BlazenError::from(err);
            let _ = sink.on_error(clone_error(&wire_err)).await;
            return Err(wire_err);
        }
    };
    drive_completion_stream(stream, sink).await
}
