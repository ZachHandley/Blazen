//! Provider-managed cache-handle lifecycle for the UniFFI bindings.
//!
//! Some providers (Gemini `cachedContents/{id}`, Moonshot legacy) expose
//! *explicit* managed prompt caches: you create a named cache from a large
//! context, receive a handle/id with a TTL, and reference it on later requests
//! via [`crate::llm::CachePolicy::Handle`]. The core surface for this lives on
//! [`blazen_llm::traits::Model`] (`supports_cache_handles`, `create_cache`,
//! `get_cache`, `delete_cache`, `list_caches`).
//!
//! Rather than bolt four lifecycle methods onto every per-engine provider
//! class, this module exposes a single [`CacheManager`] object that wraps any
//! `Arc<dyn LlmProvider>` (via [`UniffiLlmAdapter::into_core_model`]) and
//! forwards into the core `Model` cache API. Providers without explicit-cache
//! support surface the core "unsupported" error (or an empty list, for
//! [`CacheManager::list`]) unchanged.

use std::sync::Arc;

use blazen_llm::traits::Model as CoreModel;
use blazen_llm::types::cache_handle::{
    CacheCreateRequest as CoreCacheCreateRequest, CacheHandle as CoreCacheHandle,
};

use crate::concrete::bases::LlmProvider;
use crate::errors::{BlazenError, BlazenResult};
use crate::llm::ChatMessage;
use crate::llm_adapter::UniffiLlmAdapter;
use crate::runtime::runtime;

// ---------------------------------------------------------------------------
// Wire records mirroring the core cache types
// ---------------------------------------------------------------------------

/// A handle to a provider-managed cached context (e.g. Gemini
/// `cachedContents/{id}`).
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheHandle`]. Reference the
/// `id` on later completion requests via [`crate::llm::CachePolicy::Handle`].
#[derive(Debug, Clone, uniffi::Record)]
pub struct CacheHandle {
    /// Provider resource id/name (e.g. `"cachedContents/abc123"`).
    pub id: String,
    /// Model the cache is bound to.
    pub model: String,
    /// Tokens stored in the cache, if reported by the provider.
    pub token_count: Option<u32>,
    /// RFC3339 expiry timestamp, if reported by the provider.
    pub expire_time: Option<String>,
}

impl From<CoreCacheHandle> for CacheHandle {
    fn from(h: CoreCacheHandle) -> Self {
        Self {
            id: h.id,
            model: h.model,
            token_count: h.token_count,
            expire_time: h.expire_time,
        }
    }
}

impl From<CacheHandle> for CoreCacheHandle {
    fn from(h: CacheHandle) -> Self {
        Self {
            id: h.id,
            model: h.model,
            token_count: h.token_count,
            expire_time: h.expire_time,
        }
    }
}

/// Request to create a provider-managed cache.
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheCreateRequest`]. `messages`
/// reuse the UniFFI [`ChatMessage`] record and are converted into core
/// `ChatMessage`s via the existing `TryFrom` bridge.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CacheCreateRequest {
    /// Model to bind the cache to.
    pub model: String,
    /// Messages/content to cache.
    pub messages: Vec<ChatMessage>,
    /// Optional system instruction to cache.
    pub system: Option<String>,
    /// TTL in seconds (provider default when `None`).
    pub ttl_seconds: Option<u64>,
    /// Optional human-friendly display name.
    pub display_name: Option<String>,
}

impl TryFrom<CacheCreateRequest> for CoreCacheCreateRequest {
    type Error = BlazenError;

    fn try_from(req: CacheCreateRequest) -> Result<Self, Self::Error> {
        let messages = req
            .messages
            .into_iter()
            .map(blazen_llm::types::ChatMessage::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            model: req.model,
            messages,
            system: req.system,
            ttl_seconds: req.ttl_seconds,
            display_name: req.display_name,
        })
    }
}

// ---------------------------------------------------------------------------
// CacheManager opaque handle
// ---------------------------------------------------------------------------

/// Lifecycle manager for provider-managed (explicit) prompt caches.
///
/// Construct via [`CacheManager::new`] with any per-engine LLM provider class
/// (`GeminiProvider`, `OpenAiProvider`, ...) or a custom `LlmProvider` impl.
/// Call [`supports`](Self::supports) first to check whether the wrapped
/// provider exposes explicit caches; providers that don't will surface an
/// "unsupported" error from [`create`](Self::create) / [`get`](Self::get) /
/// [`delete`](Self::delete) and an empty list from [`list`](Self::list).
///
/// Each async method has a `*_blocking` sibling that drives the shared Tokio
/// runtime to completion, matching the `Agent::run` / `Agent::run_blocking`
/// precedent for Go / Ruby callers.
#[derive(uniffi::Object)]
pub struct CacheManager {
    model: Arc<dyn CoreModel>,
}

#[uniffi::export]
impl CacheManager {
    /// Build a cache manager over the given LLM provider.
    #[uniffi::constructor]
    #[must_use]
    pub fn new(provider: Arc<dyn LlmProvider>) -> Arc<Self> {
        let model = UniffiLlmAdapter::into_core_model(provider);
        Arc::new(Self { model })
    }

    /// Whether the wrapped provider supports explicit managed caches
    /// (create/get/delete handles). Returns `false` for providers that cache
    /// only automatically or not at all.
    #[must_use]
    pub fn supports(&self) -> bool {
        self.model.supports_cache_handles()
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl CacheManager {
    /// Create a provider-managed cache from the given context.
    ///
    /// Returns the [`CacheHandle`] whose `id` can be referenced on later
    /// completion requests. Errors if the provider does not support explicit
    /// caches.
    pub async fn create(&self, request: CacheCreateRequest) -> BlazenResult<CacheHandle> {
        let core_request = CoreCacheCreateRequest::try_from(request)?;
        let handle = self
            .model
            .create_cache(core_request)
            .await
            .map_err(BlazenError::from)?;
        Ok(CacheHandle::from(handle))
    }

    /// Fetch a managed cache by id. Returns `None` when no cache with that id
    /// exists; errors if the provider does not support explicit caches.
    pub async fn get(&self, id: String) -> BlazenResult<Option<CacheHandle>> {
        let handle = self.model.get_cache(&id).await.map_err(BlazenError::from)?;
        Ok(handle.map(CacheHandle::from))
    }

    /// Delete a managed cache by id. Errors if the provider does not support
    /// explicit caches.
    pub async fn delete(&self, id: String) -> BlazenResult<()> {
        self.model
            .delete_cache(&id)
            .await
            .map_err(BlazenError::from)
    }

    /// List the managed caches the provider currently holds. Returns an empty
    /// list (not an error) for providers without explicit-cache support.
    pub async fn list(&self) -> BlazenResult<Vec<CacheHandle>> {
        let handles = self.model.list_caches().await.map_err(BlazenError::from)?;
        Ok(handles.into_iter().map(CacheHandle::from).collect())
    }
}

#[uniffi::export]
impl CacheManager {
    /// Synchronous variant of [`create`](Self::create) — blocks the current
    /// thread on the shared Tokio runtime.
    pub fn create_blocking(
        self: Arc<Self>,
        request: CacheCreateRequest,
    ) -> BlazenResult<CacheHandle> {
        let this = Arc::clone(&self);
        runtime().block_on(async move { this.create(request).await })
    }

    /// Synchronous variant of [`get`](Self::get).
    pub fn get_blocking(self: Arc<Self>, id: String) -> BlazenResult<Option<CacheHandle>> {
        let this = Arc::clone(&self);
        runtime().block_on(async move { this.get(id).await })
    }

    /// Synchronous variant of [`delete`](Self::delete).
    pub fn delete_blocking(self: Arc<Self>, id: String) -> BlazenResult<()> {
        let this = Arc::clone(&self);
        runtime().block_on(async move { this.delete(id).await })
    }

    /// Synchronous variant of [`list`](Self::list).
    pub fn list_blocking(self: Arc<Self>) -> BlazenResult<Vec<CacheHandle>> {
        let this = Arc::clone(&self);
        runtime().block_on(async move { this.list().await })
    }
}
