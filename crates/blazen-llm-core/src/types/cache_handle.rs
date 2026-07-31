//! Provider-managed (explicit) prompt-cache handles.
//!
//! Most providers cache prompts automatically with no caller-visible handle.
//! Some (e.g. Gemini `cachedContents/{id}`, Moonshot legacy) expose *explicit*
//! managed caches: you create a named cache from a large context, receive a
//! handle/id with a TTL, and reference it on later requests. These types model
//! that explicit surface; see the `create_cache` / `get_cache` / `delete_cache`
//! / `list_caches` methods on [`Model`](crate::traits::Model).

use serde::{Deserialize, Serialize};

use super::message::ChatMessage;

/// A handle to a provider-managed cached context (e.g. Gemini
/// `cachedContents/{id}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheHandle {
    /// Provider resource id/name (e.g. `"cachedContents/abc123"`).
    pub id: String,
    /// Model the cache is bound to.
    pub model: String,
    /// Tokens stored in the cache, if reported.
    pub token_count: Option<u32>,
    /// RFC3339 expiry timestamp, if reported.
    pub expire_time: Option<String>,
}

/// Request to create a provider-managed cache.
#[derive(Debug, Clone, Default)]
pub struct CacheCreateRequest {
    /// Model to bind the cache to.
    pub model: String,
    /// Messages/content to cache.
    pub messages: Vec<ChatMessage>,
    /// Optional system instruction to cache.
    pub system: Option<String>,
    /// TTL in seconds (provider default if `None`).
    pub ttl_seconds: Option<u64>,
    /// Optional human-friendly display name.
    pub display_name: Option<String>,
}
