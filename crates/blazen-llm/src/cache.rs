//! Smart caching layer for [`Model`] with content-based hashing.
//!
//! [`CachedModel`] is a decorator that wraps any [`Model`]
//! and caches non-streaming responses keyed on a hash of the full request
//! (messages, parameters, tools, and model). Repeated identical requests are
//! served from memory without hitting the underlying provider.
//!
//! # Example
//!
//! ```rust,ignore
//! use std::sync::Arc;
//! use blazen_llm::cache::{CachedModel, CacheConfig, CacheStrategy};
//!
//! let inner = /* any Model */;
//! let model = CachedModel::new(inner, CacheConfig::default());
//! // First call hits the provider:
//! let r1 = model.complete(request.clone()).await?;
//! // Second identical call is served from cache:
//! let r2 = model.complete(request).await?;
//! ```
//!
//! Streaming requests are **never** cached and always delegate directly to the
//! inner model.
//!
//! # Relationship to provider prompt caching ([`CachePolicy`])
//!
//! This decorator is **local exact-match response memoization** — it is a
//! distinct concept from provider-side prompt/context caching. The latter is
//! controlled per-request by
//! [`ModelRequest::cache`](crate::types::ModelRequest::cache) /
//! [`CachePolicy`](crate::types::CachePolicy), which providers apply
//! server-side (Anthropic ephemeral breakpoints, OpenAI/Gemini automatic
//! prefix caching, etc.). [`CachedModel`] forwards the request — including its
//! `cache` field — unchanged to the inner model on a cache miss, so provider
//! prompt caching continues to work underneath this decorator. The two layers
//! are complementary: [`CachedModel`] avoids a provider round-trip entirely for
//! a repeated identical request, while [`CachePolicy`] reduces the cost/latency
//! of round-trips that do happen.
//!
//! `request.cache` is deliberately **excluded** from the cache key: the
//! [`CachePolicy`] only affects how the provider bills/serves a request, not
//! the response content, so two otherwise-identical requests that differ only
//! in `cache` should still share a memoized response.
//!
//! # Eviction
//!
//! When the cache exceeds [`CacheConfig::max_entries`], the oldest entry (by
//! insertion time) is evicted before inserting the new one. Entries that have
//! exceeded their TTL are treated as misses and lazily removed on the next
//! lookup.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::error::BlazenError;
use crate::traits::Model;
use crate::types::{ModelRequest, ModelResponse, StreamChunk};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Determines how cache keys are computed and whether provider-specific
/// optimisations are applied.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum CacheStrategy {
    /// No caching -- all requests pass through to the inner model.
    None,
    /// Hash the full request (messages + parameters) for exact-match
    /// response caching.  This is the default strategy.
    #[default]
    ContentHash,
    /// Behaves identically to [`ContentHash`](Self::ContentHash) for the
    /// purposes of this decorator: it performs local, exact-match response
    /// memoization keyed on a hash of the request.
    ///
    /// This variant does **not** itself drive any Anthropic-specific
    /// server-side prompt caching. Provider-side prompt/context caching
    /// (Anthropic ephemeral breakpoints, OpenAI/DeepSeek/Gemini automatic
    /// prefix caching, etc.) is controlled per-request via
    /// [`ModelRequest::cache`](crate::types::ModelRequest::cache) /
    /// [`CachePolicy`](crate::types::CachePolicy), not by this strategy.
    /// Set `CachePolicy::Auto` (the default) on the request to let the
    /// provider cache its stable prefix.
    ///
    /// Retained as a named variant for backwards compatibility; prefer
    /// [`ContentHash`](Self::ContentHash) for new code.
    AnthropicEphemeral,
    /// Behaves identically to [`ContentHash`](Self::ContentHash): local,
    /// exact-match response memoization.
    ///
    /// This is *not* the request-level prompt-caching auto mode — for
    /// provider-side prompt caching see
    /// [`ModelRequest::cache`](crate::types::ModelRequest::cache) /
    /// [`CachePolicy::Auto`](crate::types::CachePolicy::Auto).
    Auto,
}

/// Configuration for the response cache.
///
/// TTL is expressed as u64 seconds for cross-language binding compatibility
/// (Python, Node, WASM). It is converted to [`Duration`] internally at the
/// call sites.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
pub struct CacheConfig {
    /// The caching strategy to use.
    #[serde(default)]
    pub strategy: CacheStrategy,
    /// How long a cached response remains valid, in seconds.
    #[serde(default = "default_ttl_seconds")]
    pub ttl_seconds: u64,
    /// Maximum number of entries to keep in the cache. When exceeded, the
    /// oldest entry is evicted.
    #[serde(default = "default_max_entries")]
    pub max_entries: usize,
}

fn default_ttl_seconds() -> u64 {
    5 * 60
}
fn default_max_entries() -> usize {
    1000
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            strategy: CacheStrategy::default(),
            ttl_seconds: default_ttl_seconds(),
            max_entries: default_max_entries(),
        }
    }
}

// ---------------------------------------------------------------------------
// Cache internals
// ---------------------------------------------------------------------------

/// A cached response together with its insertion timestamp.
struct CacheEntry {
    response: ModelResponse,
    created_at: Instant,
}

// ---------------------------------------------------------------------------
// CachedModel
// ---------------------------------------------------------------------------

/// A [`Model`] decorator that caches non-streaming responses.
///
/// See the [module-level documentation](self) for usage examples.
pub struct CachedModel {
    inner: Arc<dyn Model>,
    config: CacheConfig,
    cache: Arc<RwLock<HashMap<u64, CacheEntry>>>,
}

impl CachedModel {
    /// Wrap `inner` with the given cache configuration.
    pub fn new(inner: impl Model + 'static, config: CacheConfig) -> Self {
        Self {
            inner: Arc::new(inner),
            config,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Wrap an already-`Arc`'d model.
    pub fn from_arc(inner: Arc<dyn Model>, config: CacheConfig) -> Self {
        Self {
            inner,
            config,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Returns the number of entries currently in the cache.
    ///
    /// # Panics
    ///
    /// Panics if the internal `RwLock` is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.read().expect("cache lock poisoned").len()
    }

    /// Returns `true` if the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove all entries from the cache.
    ///
    /// # Panics
    ///
    /// Panics if the internal `RwLock` is poisoned.
    pub fn clear(&self) {
        self.cache.write().expect("cache lock poisoned").clear();
    }

    /// Whether the configured strategy actually caches responses.
    fn caching_enabled(&self) -> bool {
        !matches!(self.config.strategy, CacheStrategy::None)
    }

    /// Compute a deterministic cache key from a [`ModelRequest`].
    ///
    /// The key is a 64-bit hash of the model id, serialised messages,
    /// temperature, max tokens, top-p, tools, and response format.  This is
    /// *not* cryptographic -- it is only used as a cache key where collisions
    /// are acceptable (they would simply cause a cache miss/overwrite).
    fn cache_key(&self, request: &ModelRequest) -> u64 {
        let mut hasher = DefaultHasher::new();

        // Model identifier (from the provider, or the request-level override).
        if let Some(ref model) = request.model {
            model.hash(&mut hasher);
        } else {
            self.inner.model_id().hash(&mut hasher);
        }

        // Messages -- serialise to canonical JSON for a stable representation.
        if let Ok(json) = serde_json::to_string(&request.messages) {
            json.hash(&mut hasher);
        }

        // Sampling parameters.
        if let Some(t) = request.temperature {
            t.to_bits().hash(&mut hasher);
        }
        if let Some(m) = request.max_tokens {
            m.hash(&mut hasher);
        }
        if let Some(p) = request.top_p {
            p.to_bits().hash(&mut hasher);
        }

        // Tools -- serialise definitions so different tool sets produce
        // different keys.
        if !request.tools.is_empty()
            && let Ok(json) = serde_json::to_string(&request.tools)
        {
            json.hash(&mut hasher);
        }

        // Response format / JSON schema constraint.
        if let Some(ref fmt) = request.response_format
            && let Ok(json) = serde_json::to_string(fmt)
        {
            json.hash(&mut hasher);
        }

        // Modalities.
        if let Some(ref mods) = request.modalities {
            mods.hash(&mut hasher);
        }

        // NOTE: `request.cache` ([`CachePolicy`]) is intentionally *not*
        // hashed. It controls provider-side prompt caching (billing/latency),
        // not the response content, so requests differing only in `cache`
        // should share a memoized response. See the module docs.
        hasher.finish()
    }

    /// Look up a non-expired entry under `key`.
    fn get_cached(&self, key: u64) -> Option<ModelResponse> {
        let cache = self.cache.read().expect("cache lock poisoned");
        let entry = cache.get(&key)?;

        if entry.created_at.elapsed() > Duration::from_secs(self.config.ttl_seconds) {
            // Expired -- the caller will remove it after acquiring a write lock.
            return None;
        }

        Some(entry.response.clone())
    }

    /// Insert `response` under `key`, evicting the oldest entry if the cache
    /// is at capacity.
    fn insert(&self, key: u64, response: ModelResponse) {
        let mut cache = self.cache.write().expect("cache lock poisoned");

        // Evict oldest if at capacity.
        if cache.len() >= self.config.max_entries
            && !cache.contains_key(&key)
            && let Some((&oldest_key, _)) = cache.iter().min_by_key(|(_, e)| e.created_at)
        {
            cache.remove(&oldest_key);
        }

        cache.insert(
            key,
            CacheEntry {
                response,
                created_at: Instant::now(),
            },
        );
    }
}

#[async_trait]
impl Model for CachedModel {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        // If caching is disabled, pass through immediately.
        if !self.caching_enabled() {
            return self.inner.complete(request).await;
        }

        let key = self.cache_key(&request);

        // Check cache (read lock).
        if let Some(cached) = self.get_cached(key) {
            tracing::debug!(key, "cache hit");
            return Ok(cached);
        }

        // Cache miss -- call the inner model.
        let response = self.inner.complete(request).await?;

        // Store on success.
        self.insert(key, response.clone());

        Ok(response)
    }

    async fn stream(
        &self,
        request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        // Streaming is not cacheable; always delegate.
        self.inner.stream(request).await
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;

    use super::*;
    use crate::types::{CachePolicy, ChatMessage};

    // -- Mock model ----------------------------------------------------------

    /// A mock [`Model`] that counts invocations, records the most recent
    /// request's [`CachePolicy`], and returns pre-configured responses.
    struct MockModel {
        id: String,
        responses: Vec<ModelResponse>,
        call_count: AtomicUsize,
        last_cache_policy: std::sync::Mutex<Option<CachePolicy>>,
    }

    impl MockModel {
        fn new(id: &str, responses: Vec<ModelResponse>) -> Self {
            Self {
                id: id.to_owned(),
                responses,
                call_count: AtomicUsize::new(0),
                last_cache_policy: std::sync::Mutex::new(None),
            }
        }

        fn calls(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }

        fn last_cache_policy(&self) -> Option<CachePolicy> {
            self.last_cache_policy.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl Model for MockModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
            *self.last_cache_policy.lock().unwrap() = Some(request.cache.clone());
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            let idx = idx.min(self.responses.len().saturating_sub(1));
            Ok(self.responses[idx].clone())
        }

        async fn stream(
            &self,
            _request: ModelRequest,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
        {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            let stream = futures_util::stream::empty();
            Ok(Box::pin(stream))
        }
    }

    // -- Helpers -------------------------------------------------------------

    fn ok_response(content: &str) -> ModelResponse {
        ModelResponse {
            content: Some(content.to_owned()),
            tool_calls: vec![],
            reasoning: None,
            citations: vec![],
            artifacts: vec![],
            usage: None,
            model: "mock".to_owned(),
            finish_reason: Some("stop".to_owned()),
            cost: None,
            timing: None,
            images: vec![],
            audio: vec![],
            videos: vec![],
            metadata: serde_json::Value::Null,
            dialects: crate::types::Dialects::default(),
        }
    }

    fn simple_request() -> ModelRequest {
        ModelRequest::new(vec![ChatMessage::user("hello")])
    }

    // -- Tests ---------------------------------------------------------------

    #[tokio::test]
    async fn test_cache_hit() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("first"), ok_response("second")],
        ));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        let r1 = model.complete(simple_request()).await.unwrap();
        let r2 = model.complete(simple_request()).await.unwrap();

        // Both should return the same cached response.
        assert_eq!(r1.content.as_deref(), Some("first"));
        assert_eq!(r2.content.as_deref(), Some("first"));
        // The inner model should only have been called once.
        assert_eq!(mock.calls(), 1);
    }

    #[tokio::test]
    async fn test_cache_miss_different_params() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("cold"), ok_response("hot")],
        ));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        let req_cold = ModelRequest::new(vec![ChatMessage::user("hello")]).with_temperature(0.0);
        let req_hot = ModelRequest::new(vec![ChatMessage::user("hello")]).with_temperature(1.5);

        let r1 = model.complete(req_cold).await.unwrap();
        let r2 = model.complete(req_hot).await.unwrap();

        assert_eq!(r1.content.as_deref(), Some("cold"));
        assert_eq!(r2.content.as_deref(), Some("hot"));
        // Different temperatures produce different cache keys.
        assert_eq!(mock.calls(), 2);
    }

    #[tokio::test]
    async fn test_cache_expiry() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("first"), ok_response("second")],
        ));
        let model = CachedModel::from_arc(
            mock.clone(),
            CacheConfig {
                strategy: CacheStrategy::ContentHash,
                ttl_seconds: 0, // immediate expiry
                max_entries: 1000,
            },
        );

        let r1 = model.complete(simple_request()).await.unwrap();
        assert_eq!(r1.content.as_deref(), Some("first"));

        // The entry was inserted but with TTL=0 it should be expired
        // by the time the next call checks.
        let r2 = model.complete(simple_request()).await.unwrap();
        assert_eq!(r2.content.as_deref(), Some("second"));
        // Both calls hit the inner model.
        assert_eq!(mock.calls(), 2);
    }

    #[tokio::test]
    async fn test_cache_eviction() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("a"), ok_response("b"), ok_response("a-again")],
        ));
        let model = CachedModel::from_arc(
            mock.clone(),
            CacheConfig {
                strategy: CacheStrategy::ContentHash,
                ttl_seconds: 300,
                max_entries: 1, // only one entry allowed
            },
        );

        // First request caches "a".
        let req_a = ModelRequest::new(vec![ChatMessage::user("alpha")]);
        let r1 = model.complete(req_a.clone()).await.unwrap();
        assert_eq!(r1.content.as_deref(), Some("a"));
        assert_eq!(model.len(), 1);

        // Second request with different content evicts "a", caches "b".
        let req_b = ModelRequest::new(vec![ChatMessage::user("bravo")]);
        let r2 = model.complete(req_b).await.unwrap();
        assert_eq!(r2.content.as_deref(), Some("b"));
        assert_eq!(model.len(), 1);

        // Re-request "a" -- it was evicted so the inner model is called again.
        let r3 = model.complete(req_a).await.unwrap();
        assert_eq!(r3.content.as_deref(), Some("a-again"));
        assert_eq!(mock.calls(), 3);
    }

    #[tokio::test]
    async fn test_stream_not_cached() {
        let mock = Arc::new(MockModel::new("test-model", vec![ok_response("x")]));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        // Streaming always delegates, even if called twice.
        let _s1 = model.stream(simple_request()).await.unwrap();
        let _s2 = model.stream(simple_request()).await.unwrap();

        assert_eq!(mock.calls(), 2);
        // And the cache should remain empty.
        assert!(model.is_empty());
    }

    #[tokio::test]
    async fn test_strategy_none_disables_caching() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("first"), ok_response("second")],
        ));
        let model = CachedModel::from_arc(
            mock.clone(),
            CacheConfig {
                strategy: CacheStrategy::None,
                ttl_seconds: 300,
                max_entries: 1000,
            },
        );

        let r1 = model.complete(simple_request()).await.unwrap();
        let r2 = model.complete(simple_request()).await.unwrap();

        assert_eq!(r1.content.as_deref(), Some("first"));
        assert_eq!(r2.content.as_deref(), Some("second"));
        assert_eq!(mock.calls(), 2);
    }

    #[tokio::test]
    async fn test_cache_policy_excluded_from_key() {
        // Two requests identical except for their CachePolicy must share a
        // memoized response: the policy affects provider-side caching, not the
        // response content, so it is deliberately excluded from the cache key.
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("first"), ok_response("second")],
        ));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        let req_auto = ModelRequest::new(vec![ChatMessage::user("hello")]).cache(CachePolicy::Auto);
        let req_off = ModelRequest::new(vec![ChatMessage::user("hello")]).cache(CachePolicy::Off);

        let r1 = model.complete(req_auto).await.unwrap();
        let r2 = model.complete(req_off).await.unwrap();

        // Second call served from cache despite a different CachePolicy.
        assert_eq!(r1.content.as_deref(), Some("first"));
        assert_eq!(r2.content.as_deref(), Some("first"));
        assert_eq!(mock.calls(), 1);
    }

    #[tokio::test]
    async fn test_cache_policy_passes_through_to_inner() {
        // On a cache miss the request — including its CachePolicy — must reach
        // the inner model unchanged so provider prompt caching still applies.
        let mock = Arc::new(MockModel::new("test-model", vec![ok_response("x")]));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        let req = ModelRequest::new(vec![ChatMessage::user("hello")])
            .cache(CachePolicy::Explicit { breakpoints: 2 });
        let _ = model.complete(req).await.unwrap();

        assert_eq!(
            mock.last_cache_policy(),
            Some(CachePolicy::Explicit { breakpoints: 2 })
        );
    }

    #[tokio::test]
    async fn test_anthropic_ephemeral_strategy_memoizes_like_content_hash() {
        // The AnthropicEphemeral strategy is documented as behaving identically
        // to ContentHash for local memoization. Verify it caches the response.
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("first"), ok_response("second")],
        ));
        let model = CachedModel::from_arc(
            mock.clone(),
            CacheConfig {
                strategy: CacheStrategy::AnthropicEphemeral,
                ttl_seconds: 300,
                max_entries: 1000,
            },
        );

        let r1 = model.complete(simple_request()).await.unwrap();
        let r2 = model.complete(simple_request()).await.unwrap();

        assert_eq!(r1.content.as_deref(), Some("first"));
        assert_eq!(r2.content.as_deref(), Some("first"));
        assert_eq!(mock.calls(), 1);
    }

    #[tokio::test]
    async fn test_different_messages_produce_different_keys() {
        let mock = Arc::new(MockModel::new(
            "test-model",
            vec![ok_response("hello-resp"), ok_response("goodbye-resp")],
        ));
        let model = CachedModel::from_arc(mock.clone(), CacheConfig::default());

        let req1 = ModelRequest::new(vec![ChatMessage::user("hello")]);
        let req2 = ModelRequest::new(vec![ChatMessage::user("goodbye")]);

        let r1 = model.complete(req1).await.unwrap();
        let r2 = model.complete(req2).await.unwrap();

        assert_eq!(r1.content.as_deref(), Some("hello-resp"));
        assert_eq!(r2.content.as_deref(), Some("goodbye-resp"));
        assert_eq!(mock.calls(), 2);
    }
}
