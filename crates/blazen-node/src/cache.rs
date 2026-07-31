//! Prompt-caching surface for the Node binding.
//!
//! Exposes two things:
//!
//! - [`JsCachePolicy`] — a napi class mirroring the core
//!   [`blazen_llm::types::CachePolicy`] enum. napi-rs cannot express a
//!   data-carrying enum directly, so the policy is surfaced as a class with
//!   static factory methods (`CachePolicy.auto()`, `.off()`,
//!   `.explicit(breakpoints)`, `.handle(id)`) plus a `kind` discriminator
//!   getter, matching the established [`JsApiProtocol`](crate::providers::api_protocol)
//!   pattern. It is accepted on a model request via the optional `cache`
//!   field on [`JsModelOptions`](crate::types::JsModelOptions).
//!
//! - [`JsCacheManager`] — an opaque handle that wraps any [`Model`] and
//!   forwards into the core provider-managed (explicit) cache lifecycle
//!   (`supports_cache_handles`, `create_cache`, `get_cache`, `delete_cache`,
//!   `list_caches`). Construct it from a [`JsModel`] handle. Providers without
//!   explicit-cache support surface the core "unsupported" error (or an empty
//!   list for [`JsCacheManager::list`]) unchanged.

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use blazen_llm::Model;
use blazen_llm::types::CachePolicy;
use blazen_llm::types::cache_handle::{
    CacheCreateRequest as CoreCacheCreateRequest, CacheHandle as CoreCacheHandle,
};

use crate::error::blazen_error_to_napi;
use crate::providers::JsModel;
use crate::providers::model::arc_from_js_model;
use crate::types::JsChatMessage;

// ---------------------------------------------------------------------------
// JsCachePolicy
// ---------------------------------------------------------------------------

/// How a provider should apply prompt/context caching for a request.
///
/// Mirrors [`blazen_llm::types::CachePolicy`]. Construct one with a static
/// factory method:
///
/// ```javascript
/// import { CachePolicy } from "blazen";
///
/// CachePolicy.auto();              // provider picks breakpoints (default)
/// CachePolicy.off();               // disable caching
/// CachePolicy.explicit(2);         // place 2 explicit breakpoints
/// CachePolicy.handle("cachedContents/abc123"); // reference a managed cache
/// ```
#[napi(js_name = "CachePolicy")]
#[derive(Clone)]
pub struct JsCachePolicy {
    pub(crate) inner: CachePolicy,
}

#[napi]
#[allow(clippy::must_use_candidate)]
impl JsCachePolicy {
    /// Let the provider choose the best breakpoints automatically (the
    /// default; caching on where supported).
    #[napi(factory)]
    pub fn auto() -> Self {
        Self {
            inner: CachePolicy::Auto,
        }
    }

    /// Disable prompt caching for the request where the provider allows.
    #[napi(factory)]
    pub fn off() -> Self {
        Self {
            inner: CachePolicy::Off,
        }
    }

    /// Request `breakpoints` explicit cache breakpoints at the end of the
    /// stable prefix. Providers cap this (e.g. Anthropic allows 4); providers
    /// without explicit-breakpoint support treat it as [`Self::auto`].
    #[napi(factory)]
    pub fn explicit(breakpoints: u8) -> Self {
        Self {
            inner: CachePolicy::Explicit { breakpoints },
        }
    }

    /// Reference a provider-managed cache by id (e.g. a Gemini
    /// `cachedContents/{id}` resource created via [`JsCacheManager::create`]).
    /// Providers without managed caches treat it as [`Self::auto`].
    #[napi(factory)]
    pub fn handle(id: String) -> Self {
        Self {
            inner: CachePolicy::Handle { id },
        }
    }

    /// Discriminator string: `"auto"`, `"off"`, `"explicit"`, or `"handle"`.
    #[napi(getter)]
    pub fn kind(&self) -> &'static str {
        match &self.inner {
            CachePolicy::Auto => "auto",
            CachePolicy::Off => "off",
            CachePolicy::Explicit { .. } => "explicit",
            CachePolicy::Handle { .. } => "handle",
        }
    }

    /// Number of explicit breakpoints, when `kind == "explicit"`; otherwise
    /// `null`.
    #[napi(getter)]
    pub fn breakpoints(&self) -> Option<u8> {
        match &self.inner {
            CachePolicy::Explicit { breakpoints } => Some(*breakpoints),
            _ => None,
        }
    }

    /// Managed-cache id, when `kind == "handle"`; otherwise `null`.
    #[napi(getter)]
    pub fn id(&self) -> Option<String> {
        match &self.inner {
            CachePolicy::Handle { id } => Some(id.clone()),
            _ => None,
        }
    }
}

impl From<&JsCachePolicy> for CachePolicy {
    fn from(p: &JsCachePolicy) -> Self {
        p.inner.clone()
    }
}

/// Parse the `cache` option on a model request into a core [`CachePolicy`].
///
/// Accepts the tagged plain-object shape produced for JS callers:
/// `{ kind: "auto" | "off" | "explicit" | "handle", breakpoints?, id? }`.
/// `null` / `undefined` (i.e. the field omitted) maps to
/// [`CachePolicy::Auto`]. An unknown or malformed value is a hard error so
/// typos surface instead of silently defaulting.
///
/// # Errors
///
/// Returns a `napi::Error` if `value` is present but not a recognized tagged
/// object (missing/unknown `kind`, or a missing required `breakpoints` / `id`).
pub fn js_value_to_cache_policy(value: Option<serde_json::Value>) -> Result<CachePolicy> {
    let Some(value) = value else {
        return Ok(CachePolicy::Auto);
    };
    if value.is_null() {
        return Ok(CachePolicy::Auto);
    }

    let obj = value.as_object().ok_or_else(|| {
        napi::Error::from_reason(
            "cache policy must be a tagged object like { kind: \"auto\" } \
             or a CachePolicy.* instance",
        )
    })?;
    let kind = obj
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            napi::Error::from_reason("cache policy object is missing a string `kind` field")
        })?;

    match kind {
        "auto" => Ok(CachePolicy::Auto),
        "off" => Ok(CachePolicy::Off),
        "explicit" => {
            let breakpoints = obj
                .get("breakpoints")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    napi::Error::from_reason(
                        "cache policy { kind: \"explicit\" } requires a numeric `breakpoints` field",
                    )
                })?;
            let breakpoints = u8::try_from(breakpoints).map_err(|_| {
                napi::Error::from_reason("cache policy `breakpoints` must fit in a u8 (0-255)")
            })?;
            Ok(CachePolicy::Explicit { breakpoints })
        }
        "handle" => {
            let id = obj
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    napi::Error::from_reason(
                        "cache policy { kind: \"handle\" } requires a string `id` field",
                    )
                })?;
            Ok(CachePolicy::Handle { id: id.to_owned() })
        }
        other => Err(napi::Error::from_reason(format!(
            "unknown cache policy kind: {other:?} (expected auto | off | explicit | handle)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// JsCacheHandle / JsCacheCreateRequest wire records
// ---------------------------------------------------------------------------

/// A handle to a provider-managed cached context (e.g. a Gemini
/// `cachedContents/{id}` resource).
///
/// Mirrors [`blazen_llm::types::cache_handle::CacheHandle`]. Reference the
/// `id` on later completion requests via [`JsCachePolicy::handle`].
#[napi(object, js_name = "CacheHandle")]
pub struct JsCacheHandle {
    /// Provider resource id/name (e.g. `"cachedContents/abc123"`).
    pub id: String,
    /// Model the cache is bound to.
    pub model: String,
    /// Tokens stored in the cache, if reported by the provider.
    #[napi(js_name = "tokenCount")]
    pub token_count: Option<u32>,
    /// RFC3339 expiry timestamp, if reported by the provider.
    #[napi(js_name = "expireTime")]
    pub expire_time: Option<String>,
}

impl From<CoreCacheHandle> for JsCacheHandle {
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
/// Mirrors [`blazen_llm::types::cache_handle::CacheCreateRequest`].
#[napi(object, js_name = "CacheCreateRequest")]
pub struct JsCacheCreateRequest {
    /// Model to bind the cache to.
    pub model: String,
    /// Optional system instruction to cache.
    pub system: Option<String>,
    /// TTL in seconds (provider default when omitted).
    #[napi(js_name = "ttlSeconds")]
    pub ttl_seconds: Option<i64>,
    /// Optional human-friendly display name.
    #[napi(js_name = "displayName")]
    pub display_name: Option<String>,
}

// ---------------------------------------------------------------------------
// JsCacheManager
// ---------------------------------------------------------------------------

/// Lifecycle manager for provider-managed (explicit) prompt caches.
///
/// Construct via [`JsCacheManager::new`] with any [`Model`] handle (a provider
/// factory result like `Model.gemini(...)`, or a custom model). Call
/// [`supports`](Self::supports) first to check whether the wrapped provider
/// exposes explicit caches; providers that don't will surface an "unsupported"
/// error from [`create`](Self::create) / [`get`](Self::get) /
/// [`delete`](Self::delete) and an empty list from [`list`](Self::list).
///
/// ```javascript
/// import { Model, CacheManager, ChatMessage } from "blazen";
///
/// const model = Model.gemini({ apiKey: "..." });
/// const caches = new CacheManager(model);
/// if (await caches.supports()) {
///   const handle = await caches.create(
///     { model: "gemini-2.5-flash", ttlSeconds: 3600 },
///     [ChatMessage.user("a very large reusable context")],
///   );
///   // reference it later via CachePolicy.handle(handle.id)
/// }
/// ```
#[napi(js_name = "CacheManager")]
pub struct JsCacheManager {
    model: Arc<dyn Model>,
}

#[napi]
#[allow(clippy::must_use_candidate, clippy::missing_errors_doc)]
impl JsCacheManager {
    /// Build a cache manager over the given model handle.
    #[napi(constructor)]
    pub fn new(model: &JsModel) -> Result<Self> {
        Ok(Self {
            model: arc_from_js_model(model)?,
        })
    }

    /// Whether the wrapped provider supports explicit managed caches
    /// (create/get/delete handles). Returns `false` for providers that cache
    /// only automatically or not at all.
    #[napi]
    pub fn supports(&self) -> bool {
        self.model.supports_cache_handles()
    }

    /// Create a provider-managed cache from the given context.
    ///
    /// Returns the [`JsCacheHandle`] whose `id` can be referenced on later
    /// completion requests via [`JsCachePolicy::handle`]. Errors if the
    /// provider does not support explicit caches.
    #[napi]
    #[allow(clippy::cast_sign_loss, clippy::needless_pass_by_value)]
    pub async fn create(
        &self,
        request: JsCacheCreateRequest,
        messages: Vec<&JsChatMessage>,
    ) -> Result<JsCacheHandle> {
        let core_request = CoreCacheCreateRequest {
            model: request.model,
            messages: messages.iter().map(|m| m.inner.clone()).collect(),
            system: request.system,
            ttl_seconds: request.ttl_seconds.map(|v| v as u64),
            display_name: request.display_name,
        };
        let handle = self
            .model
            .create_cache(core_request)
            .await
            .map_err(blazen_error_to_napi)?;
        Ok(JsCacheHandle::from(handle))
    }

    /// Fetch a managed cache by id. Returns `null` when no cache with that id
    /// exists; errors if the provider does not support explicit caches.
    #[napi]
    pub async fn get(&self, id: String) -> Result<Option<JsCacheHandle>> {
        let handle = self
            .model
            .get_cache(&id)
            .await
            .map_err(blazen_error_to_napi)?;
        Ok(handle.map(JsCacheHandle::from))
    }

    /// Delete a managed cache by id. Errors if the provider does not support
    /// explicit caches.
    #[napi]
    pub async fn delete(&self, id: String) -> Result<()> {
        self.model
            .delete_cache(&id)
            .await
            .map_err(blazen_error_to_napi)
    }

    /// List the managed caches the provider currently holds. Returns an empty
    /// list (not an error) for providers without explicit-cache support.
    #[napi]
    pub async fn list(&self) -> Result<Vec<JsCacheHandle>> {
        let handles = self
            .model
            .list_caches()
            .await
            .map_err(blazen_error_to_napi)?;
        Ok(handles.into_iter().map(JsCacheHandle::from).collect())
    }
}
