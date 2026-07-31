//! Prompt-caching policy for a model request.
use serde::{Deserialize, Serialize};

/// How a provider should apply prompt/context caching for a request.
///
/// `Auto` (the default) lets each provider cache its stable prefix using its
/// native mechanism (Anthropic ephemeral breakpoints, OpenAI/DeepSeek/Gemini
/// automatic caching, etc.). `Off` disables caching where the provider allows.
/// `Explicit` lets advanced callers pin exact cache breakpoints (provider must
/// support it; otherwise treated as `Auto`). `Handle` references a
/// provider-managed cache created via [`Model::create_cache`](crate::traits::Model::create_cache)
/// (e.g. a Gemini `cachedContents/{id}` resource); providers that don't support
/// managed caches treat it as `Auto`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "tsify", derive(tsify_next::Tsify))]
#[cfg_attr(feature = "tsify", tsify(into_wasm_abi, from_wasm_abi))]
#[serde(rename_all = "snake_case")]
pub enum CachePolicy {
    /// Provider chooses the best breakpoints automatically (on by default).
    #[default]
    Auto,
    /// Disable prompt caching for this request.
    Off,
    /// Explicit cache breakpoints requested by the caller (count = number of
    /// breakpoints to place at the end of the stable prefix; providers cap this,
    /// e.g. Anthropic allows 4).
    Explicit { breakpoints: u8 },
    /// Reference a provider-managed cache by id (e.g. Gemini
    /// `cachedContents/{id}`). Providers without managed caches treat this as
    /// [`CachePolicy::Auto`].
    Handle { id: String },
}
