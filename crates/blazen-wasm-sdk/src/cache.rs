//! Prompt-caching surface for the WASM SDK.
//!
//! Two pieces, mirroring the UniFFI bindings
//! (`crates/blazen-uniffi/src/cache.rs`) and the core LLM types:
//!
//! - [`CachePolicy`] — a JS-friendly handle to
//!   [`blazen_llm::types::CachePolicy`] with static factory methods
//!   (`CachePolicy.auto()`, `.off()`, `.explicit(n)`, `.handle(id)`). Each
//!   factory returns the serde-tagged JS value that
//!   [`Model.completeWithOptions`](crate::model::WasmModel) accepts under the
//!   `cache` option (absent → `Auto`).
//! - [`CacheManager`] — a lifecycle manager over a [`WasmModel`]'s inner
//!   `Arc<dyn Model>` exposing `supports()` / `create()` / `get()` /
//!   `delete()` / `list()` for providers with *explicit* managed caches
//!   (Gemini `cachedContents/{id}`, Moonshot legacy). Providers without
//!   explicit-cache support surface the core "unsupported" error (or an empty
//!   list, for [`CacheManager::list`]) unchanged.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use blazen_llm::traits::Model;
use blazen_llm::types::CachePolicy as CoreCachePolicy;
use blazen_llm::types::cache_handle::{
    CacheCreateRequest as CoreCacheCreateRequest, CacheHandle as CoreCacheHandle,
};
use tsify_next::Tsify;

use crate::chat_message::js_messages_to_vec;
use crate::model::WasmModel;

// ---------------------------------------------------------------------------
// CachePolicy — JS-friendly factory class
// ---------------------------------------------------------------------------

/// How a provider should apply prompt/context caching for a request.
///
/// Construct one of the four policies via the static factories and pass the
/// result as the `cache` option to
/// [`Model.completeWithOptions`](crate::model::WasmModel):
///
/// ```js
/// import { Model, CachePolicy } from '@blazen-dev/wasm';
///
/// const model = Model.anthropic();
/// await model.completeWithOptions(messages, { cache: CachePolicy.off() });
/// await model.completeWithOptions(messages, { cache: CachePolicy.explicit(2) });
/// await model.completeWithOptions(messages, { cache: CachePolicy.handle('cachedContents/abc') });
/// ```
///
/// Each factory returns the serde-tagged value matching
/// [`blazen_llm::types::CachePolicy`] (`"auto"`, `"off"`,
/// `{ explicit: { breakpoints } }`, `{ handle: { id } }`). Omitting the `cache`
/// option entirely is equivalent to [`CachePolicy.auto`](CachePolicy::auto).
#[wasm_bindgen(js_name = "CachePolicy")]
pub struct CachePolicy;

#[wasm_bindgen(js_class = "CachePolicy")]
impl CachePolicy {
    /// Provider chooses the best cache breakpoints automatically (the
    /// default). Equivalent to omitting the `cache` option.
    ///
    /// # Errors
    ///
    /// Rejects if serialising the policy to a JS value fails (never expected
    /// for this fixed shape).
    #[wasm_bindgen(js_name = "auto")]
    pub fn auto() -> Result<JsValue, JsValue> {
        policy_to_js(&CoreCachePolicy::Auto)
    }

    /// Disable prompt caching for this request where the provider allows it.
    ///
    /// # Errors
    ///
    /// Rejects if serialising the policy to a JS value fails.
    #[wasm_bindgen(js_name = "off")]
    pub fn off() -> Result<JsValue, JsValue> {
        policy_to_js(&CoreCachePolicy::Off)
    }

    /// Request explicit cache breakpoints (count placed at the end of the
    /// stable prefix; providers cap this, e.g. Anthropic allows 4). Providers
    /// without explicit-breakpoint support treat this as
    /// [`auto`](Self::auto).
    ///
    /// # Errors
    ///
    /// Rejects if serialising the policy to a JS value fails.
    #[wasm_bindgen(js_name = "explicit")]
    pub fn explicit(breakpoints: u8) -> Result<JsValue, JsValue> {
        policy_to_js(&CoreCachePolicy::Explicit { breakpoints })
    }

    /// Reference a provider-managed cache by id (e.g. a Gemini
    /// `cachedContents/{id}` resource created via
    /// [`CacheManager.create`](CacheManager::create)). Providers without
    /// managed caches treat this as [`auto`](Self::auto).
    ///
    /// # Errors
    ///
    /// Rejects if serialising the policy to a JS value fails.
    #[wasm_bindgen(js_name = "handle")]
    pub fn handle(id: String) -> Result<JsValue, JsValue> {
        policy_to_js(&CoreCachePolicy::Handle { id })
    }
}

/// Serialise a [`CoreCachePolicy`] to its serde-tagged JS value using the
/// SDK-wide "maps as objects" convention so it round-trips cleanly through
/// `JSON.stringify` and back into `ModelRequest.cache`.
fn policy_to_js(policy: &CoreCachePolicy) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    policy
        .serialize(&serializer)
        .map_err(|e| JsValue::from_str(&format!("CachePolicy serialize failed: {e}")))
}

// ---------------------------------------------------------------------------
// Wire records mirroring the core cache types
// ---------------------------------------------------------------------------

/// A handle to a provider-managed cached context (e.g. Gemini
/// `cachedContents/{id}`).
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheHandle`]. Reference the
/// `id` on later completion requests via [`CachePolicy.handle`](CachePolicy::handle).
#[derive(Debug, Clone, Serialize, Deserialize, Tsify)]
#[tsify(into_wasm_abi, from_wasm_abi)]
#[serde(rename_all = "camelCase")]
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

/// Request to create a provider-managed cache.
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheCreateRequest`]. Pass a
/// plain JS object with `model` (string), `messages` (array of `ChatMessage`),
/// and optional `system` (string), `ttlSeconds` (number), and `displayName`
/// (string) to [`CacheManager.create`](CacheManager::create).
#[wasm_bindgen(typescript_custom_section)]
const TS_CACHE_CREATE_REQUEST: &str = r#"
/**
 * Request to create a provider-managed cache.
 *
 * Passed to `CacheManager.create`. `messages` reuse the same JS shape accepted
 * everywhere else in the SDK (instances of `ChatMessage` or plain
 * `{ role, content }` objects).
 */
export interface CacheCreateRequest {
    /** Model to bind the cache to. */
    model: string;
    /** Messages / content to cache. */
    messages: ChatMessage[];
    /** Optional system instruction to cache. */
    system?: string;
    /** TTL in seconds (provider default when omitted). */
    ttlSeconds?: number;
    /** Optional human-friendly display name. */
    displayName?: string;
}
"#;

// ---------------------------------------------------------------------------
// CacheManager
// ---------------------------------------------------------------------------

/// Lifecycle manager for provider-managed (explicit) prompt caches.
///
/// Construct via [`CacheManager::new`] with any [`Model`](crate::model::WasmModel).
/// Call [`supports`](Self::supports) first to check whether the wrapped
/// provider exposes explicit caches; providers that don't will surface an
/// "unsupported" error from [`create`](Self::create) / [`get`](Self::get) /
/// [`delete`](Self::delete) and an empty list from [`list`](Self::list).
#[wasm_bindgen(js_name = "CacheManager")]
pub struct CacheManager {
    model: Arc<dyn Model>,
}

#[wasm_bindgen(js_class = "CacheManager")]
impl CacheManager {
    /// Build a cache manager over the given [`Model`](crate::model::WasmModel).
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new(model: &WasmModel) -> CacheManager {
        Self {
            model: model.inner_arc(),
        }
    }

    /// Whether the wrapped provider supports explicit managed caches
    /// (create/get/delete handles). Returns `false` for providers that cache
    /// only automatically or not at all.
    #[wasm_bindgen(js_name = "supports")]
    #[must_use]
    pub fn supports(&self) -> bool {
        self.model.supports_cache_handles()
    }

    /// Create a provider-managed cache from the given context.
    ///
    /// Resolves with the [`CacheHandle`] whose `id` can be referenced on later
    /// completion requests via [`CachePolicy.handle`](CachePolicy::handle).
    /// Rejects if the provider does not support explicit caches.
    ///
    /// `request` is a plain `CacheCreateRequest`-shaped JS object.
    #[wasm_bindgen(js_name = "create")]
    pub fn create(&self, request: JsValue) -> js_sys::Promise {
        let model = Arc::clone(&self.model);
        future_to_promise(async move {
            let core_request = parse_cache_create_request(&request)?;
            let handle = model
                .create_cache(core_request)
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let wire = CacheHandle::from(handle);
            serde_wasm_bindgen::to_value(&wire).map_err(|e| JsValue::from_str(&e.to_string()))
        })
    }

    /// Fetch a managed cache by id.
    ///
    /// Resolves with the [`CacheHandle`] or `undefined` when no cache with that
    /// id exists. Rejects if the provider does not support explicit caches.
    #[wasm_bindgen(js_name = "get")]
    pub fn get(&self, id: String) -> js_sys::Promise {
        let model = Arc::clone(&self.model);
        future_to_promise(async move {
            let handle = model
                .get_cache(&id)
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            match handle {
                Some(h) => serde_wasm_bindgen::to_value(&CacheHandle::from(h))
                    .map_err(|e| JsValue::from_str(&e.to_string())),
                None => Ok(JsValue::UNDEFINED),
            }
        })
    }

    /// Delete a managed cache by id.
    ///
    /// Resolves with `undefined`. Rejects if the provider does not support
    /// explicit caches.
    #[wasm_bindgen(js_name = "delete")]
    pub fn delete(&self, id: String) -> js_sys::Promise {
        let model = Arc::clone(&self.model);
        future_to_promise(async move {
            model
                .delete_cache(&id)
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            Ok(JsValue::UNDEFINED)
        })
    }

    /// List the managed caches the provider currently holds.
    ///
    /// Resolves with an array of [`CacheHandle`] (empty — not an error — for
    /// providers without explicit-cache support).
    #[wasm_bindgen(js_name = "list")]
    pub fn list(&self) -> js_sys::Promise {
        let model = Arc::clone(&self.model);
        future_to_promise(async move {
            let handles = model
                .list_caches()
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let wire: Vec<CacheHandle> = handles.into_iter().map(CacheHandle::from).collect();
            serde_wasm_bindgen::to_value(&wire).map_err(|e| JsValue::from_str(&e.to_string()))
        })
    }
}

/// Parse a `CacheCreateRequest`-shaped JS object into the core
/// [`CoreCacheCreateRequest`]. The `messages` array reuses the SDK-wide
/// [`js_messages_to_vec`] parser so the same JS message shape works everywhere.
fn parse_cache_create_request(request: &JsValue) -> Result<CoreCacheCreateRequest, JsValue> {
    let model = js_sys::Reflect::get(request, &JsValue::from_str("model"))
        .ok()
        .and_then(|v| v.as_string())
        .ok_or_else(|| JsValue::from_str("CacheCreateRequest missing 'model'"))?;

    let messages_js = js_sys::Reflect::get(request, &JsValue::from_str("messages"))
        .map_err(|e| JsValue::from_str(&format!("CacheCreateRequest missing 'messages': {e:?}")))?;
    let messages = js_messages_to_vec(&messages_js)?;

    let system = js_sys::Reflect::get(request, &JsValue::from_str("system"))
        .ok()
        .and_then(|v| v.as_string());

    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let ttl_seconds = js_sys::Reflect::get(request, &JsValue::from_str("ttlSeconds"))
        .ok()
        .and_then(|v| v.as_f64())
        .map(|n| n as u64);

    let display_name = js_sys::Reflect::get(request, &JsValue::from_str("displayName"))
        .ok()
        .and_then(|v| v.as_string());

    Ok(CoreCacheCreateRequest {
        model,
        messages,
        system,
        ttl_seconds,
        display_name,
    })
}
