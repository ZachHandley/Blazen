//! Unified error types for all Blazen LLM and compute operations.

use std::time::Duration;

/// Maximum bytes retained on `BlazenError::ProviderHttp.raw_body`.
/// Anything larger is truncated; a " ... [truncated N bytes]" marker
/// is appended. Prevents a 20 MB HTML error page from turning
/// `BlazenError` into a memory-bloat vector.
pub const PROVIDER_ERROR_BODY_CAP: usize = 4 * 1024;

/// The unified error type for all Blazen LLM and compute operations.
#[derive(Debug, thiserror::Error)]
pub enum BlazenError {
    // ---- Shared (applies to completions, compute, media, tools) ----
    #[error("authentication failed: {message}")]
    Auth { message: String },

    #[error("rate limited{}", retry_after_ms.map(|ms| format!(": retry after {ms}ms")).unwrap_or_default())]
    RateLimit { retry_after_ms: Option<u64> },

    #[error("timed out after {elapsed_ms}ms")]
    Timeout { elapsed_ms: u64 },

    #[error("{provider} error: {message}")]
    Provider {
        provider: String,
        message: String,
        status_code: Option<u16>,
    },

    /// Upstream HTTP provider returned a non-success response.
    ///
    /// Populated for !2xx responses from real HTTP calls (fal, `OpenRouter`,
    /// `OpenAI`, Anthropic, Gemini, Azure, groq, etc). Do NOT use for:
    /// - Auth failures (use `Auth`)
    /// - Rate-limit where the provider sent a clean `Retry-After` and no body (use `RateLimit`)
    /// - Network/transport failures (keep `Request`)
    /// - Subclass/custom-provider dispatch (keep `Provider`)
    ///
    /// The payload is boxed to keep `BlazenError` under `clippy::result_large_err`'s
    /// 128-byte threshold; access via the `Box<ProviderHttpDetails>` tuple field.
    #[error("{} HTTP {} at {}: {}",
        _0.provider, _0.status, _0.endpoint,
        crate::providers::format_provider_http_tail(
            _0.detail.as_deref(), &_0.raw_body, _0.request_id.as_deref()
        )
    )]
    ProviderHttp(Box<ProviderHttpDetails>),

    #[error("invalid input: {message}")]
    Validation {
        field: Option<String>,
        message: String,
    },

    #[error("content policy violation: {message}")]
    ContentPolicy { message: String },

    #[error("unsupported: {message}")]
    Unsupported { message: String },

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("request failed: {message}")]
    Request {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },

    // ---- LLM completion-specific ----
    #[error("completion error: {0}")]
    Model(ModelErrorKind),

    // ---- Compute job-specific ----
    #[error("compute error: {0}")]
    Compute(ComputeErrorKind),

    // ---- Media-specific ----
    #[error("media error: {0}")]
    Media(MediaErrorKind),

    // ---- Tool-specific ----
    #[error("tool error: {message}")]
    Tool {
        name: Option<String>,
        message: String,
    },

    /// Caller-side error captured from a binding (Node / Python / WASM /
    /// `UniFFI` / cabi). Carries an opaque type-erased handle to the *original*
    /// caller error value so the binding's error-conversion path can downcast
    /// and re-throw it, preserving class identity and custom properties where
    /// the FFI mechanism allows.
    ///
    /// - Node: `source` holds a `napi::bindgen_prelude::Reference<Unknown<'static>>`.
    /// - Python: `source` holds a `pyo3::Py<pyo3::PyAny>`.
    /// - WASM: `source` holds a `send_wrapper::SendWrapper<wasm_bindgen::JsValue>`.
    /// - `UniFFI` / cabi: `source` holds a binding-specific struct carrying
    ///   `name` / `message` / `properties_json` for structural re-raise.
    ///
    /// `name` is the optional tool / source name. `message` is a fallback
    /// string used by `Display` and by callers that don't downcast the source.
    #[error("caller error{name_in_paren}: {message}", name_in_paren = name.as_deref().map(|n| format!(" in `{n}`")).unwrap_or_default())]
    CallerError {
        name: Option<String>,
        message: String,
        /// Type-erased original caller-side error value. `None` when no
        /// binding-side handle was attached (internal callers). Wrapped in
        /// [`CallerErrorSource`] (a thin `std::error::Error`-implementing
        /// newtype around `Box<dyn Any + Send + Sync>`) so that thiserror's
        /// auto-`#[source]` detection on the literal field name `source`
        /// can find a compatible trait impl. Downcasting goes through the
        /// newtype's `Deref<Target = dyn Any + Send + Sync>` impl, so
        /// `source.as_ref().unwrap().downcast_ref::<T>()` works as-is.
        #[source]
        source: Option<CallerErrorSource>,
    },
}

/// Opaque, type-erased caller-side error payload for
/// [`BlazenError::CallerError`].
///
/// This is a transparent newtype over `Box<dyn Any + Send + Sync>`. It
/// exists for one reason: thiserror auto-treats fields named `source` as
/// `#[source]` and requires the field type to implement `std::error::Error`.
/// `dyn Any` does not, so we wrap it in a type that does.
///
/// `Deref<Target = dyn Any + Send + Sync>` is implemented so callers can
/// downcast the inner value directly:
///
/// ```ignore
/// if let BlazenError::CallerError { source: Some(s), .. } = &err {
///     if let Some(orig) = s.downcast_ref::<MyError>() { /* ... */ }
/// }
/// ```
pub struct CallerErrorSource(pub Box<dyn std::any::Any + Send + Sync>);

impl std::fmt::Debug for CallerErrorSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CallerErrorSource")
            .field(&"<opaque>")
            .finish()
    }
}

impl std::fmt::Display for CallerErrorSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<opaque caller error>")
    }
}

impl std::error::Error for CallerErrorSource {}

impl std::ops::Deref for CallerErrorSource {
    type Target = dyn std::any::Any + Send + Sync;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

/// Structured payload for [`BlazenError::ProviderHttp`].
///
/// Carries enough HTTP context that a caller can decide retry/fail/report
/// without string-matching the error message. Boxed from the enum variant
/// to keep `BlazenError` under `clippy::result_large_err`'s 128-byte
/// threshold (~138 bytes inline -> 16 bytes boxed).
#[derive(Debug)]
pub struct ProviderHttpDetails {
    /// Provider identifier (e.g. `"fal"`, `"openrouter"`). `Cow` so that
    /// compile-time literals AND runtime `String`s (openai-compat wrappers)
    /// fit without leaking.
    pub provider: std::borrow::Cow<'static, str>,
    /// Full URL of the request that failed. Callers should keep PII out of
    /// URLs — we do not sanitize.
    pub endpoint: String,
    /// HTTP status code.
    pub status: u16,
    /// Provider-supplied request/trace id, looked up as
    /// `x-fal-request-id`, `x-request-id`, `request-id` in that order.
    pub request_id: Option<String>,
    /// Human-readable detail extracted from a JSON error body, if the
    /// body was JSON and matched one of the known shapes.
    pub detail: Option<String>,
    /// Raw response body, capped at `PROVIDER_ERROR_BODY_CAP` bytes.
    /// Longer bodies end with `" ... [truncated N bytes]"`.
    pub raw_body: String,
    /// Parsed from the `Retry-After` response header, when present.
    /// Populated on any status (not just 429) so callers can honor a
    /// `503 + Retry-After`.
    pub retry_after_ms: Option<u64>,
}

/// LLM completion-specific error variants.
#[derive(Debug, thiserror::Error)]
pub enum ModelErrorKind {
    #[error("model returned no content")]
    NoContent,
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid response: {0}")]
    InvalidResponse(String),
    #[error("stream error: {0}")]
    Stream(String),
}

/// Compute job-specific error variants.
#[derive(Debug, thiserror::Error)]
pub enum ComputeErrorKind {
    #[error("job failed: {message}")]
    JobFailed {
        message: String,
        error_type: Option<String>,
        retryable: bool,
    },
    #[error("job cancelled")]
    Cancelled,
    #[error("quota exceeded: {message}")]
    QuotaExceeded { message: String },
}

/// Media-specific error variants.
#[derive(Debug, thiserror::Error)]
pub enum MediaErrorKind {
    #[error("invalid media: {message}")]
    Invalid {
        media_type: Option<String>,
        message: String,
    },
    #[error("media too large: {size_bytes} bytes (max {max_bytes})")]
    TooLarge { size_bytes: u64, max_bytes: u64 },
}

/// Phrases that signal provider balance/quota exhaustion in an error body or
/// message. Matched case-insensitively as substrings.
///
/// Kept narrow on purpose: each phrase is specific to "out of money / out of
/// allowance" so a generic 4xx (bad key, validation) is never misread as
/// exhaustion. Covers the observed real-world shapes:
/// - z.ai: "Insufficient balance or no resource package. Please recharge."
/// - Stripe-style / RFC `402`: "payment required"
/// - `OpenAI` / Anthropic billing: `insufficient_quota`, "billing", "credit balance"
/// - generic coding-plan exhaustion: "out of credits", "quota exceeded"
const QUOTA_EXHAUSTION_PHRASES: &[&str] = &[
    "insufficient balance",
    "insufficient_quota",
    "insufficient quota",
    "out of credits",
    "out of credit",
    "no credits",
    "credit balance",
    "quota exceeded",
    "quota exhausted",
    "exceeded your current quota",
    "please recharge",
    "recharge",
    "payment required",
    "billing hard limit",
    "no resource package",
];

/// True when `text` (case-insensitively) contains any
/// [`QUOTA_EXHAUSTION_PHRASES`] entry. `None` text is never a match.
fn quota_phrase_present(text: Option<&str>) -> bool {
    let Some(text) = text else { return false };
    let lower = text.to_ascii_lowercase();
    QUOTA_EXHAUSTION_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
}

impl BlazenError {
    /// Whether this error is likely transient and the request could be retried.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            // Timeouts are NON-retryable: a request/generation that already
            // exceeded the deadline will just time out again on a re-run,
            // producing a retry storm. (Real reqwest timeouts route to
            // `Timeout`, not `Request`, via `http_reqwest::classify_reqwest_error`.)
            //
            // `Request` (transport errors: connection reset/refused, body
            // decode, DNS) IS retryable — those are genuinely transient and no
            // longer carry timeouts. `RateLimit`, 5xx, and 429 stay retryable.
            // A mid-stream `Model(Stream)` cut (SSE connection reset / truncated
            // body / broken chunk during a streamed `complete()`) is likewise
            // transient — re-issuing the whole streamed request recovers it.
            // Only `Stream` is retryable among `Model` kinds — `NoContent`,
            // `ModelNotFound`, and `InvalidResponse` reproduce on a re-run.
            Self::RateLimit { .. }
            | Self::Request { .. }
            | Self::Model(ModelErrorKind::Stream(_)) => true,
            Self::Provider { status_code, .. } => status_code.is_none_or(|code| code >= 500),
            Self::ProviderHttp(d) => d.status >= 500 || d.status == 429,
            Self::Compute(ComputeErrorKind::JobFailed { retryable, .. }) => *retryable,
            // CallerError is non-retryable — caller-side errors are user-originated
            // and not the framework's to retry. Folds into the wildcard below.
            _ => false,
        }
    }

    /// Whether this error should cause a [`FallbackModel`]-style chain to
    /// advance to the *next* provider.
    ///
    /// This is a SUPERSET of [`is_retryable`](Self::is_retryable):
    ///
    /// - Everything [`is_retryable`](Self::is_retryable) returns `true` for is
    ///   also fallback-eligible (a transient failure on provider A is worth a
    ///   try on provider B).
    /// - PLUS provider *exhaustion* — out of credits / quota exhausted /
    ///   insufficient balance / payment required (see [`is_quota_exhausted`]).
    ///   Exhaustion is deliberately NOT retryable (retrying the *same*
    ///   exhausted provider just burns attempts), but it IS the canonical
    ///   reason to fail over to a different provider with its own balance.
    ///
    /// Genuinely terminal errors stay non-eligible: a 401/403 bad key, a 400
    /// validation error, a content-policy refusal, or a `Timeout` (kept
    /// non-eligible so an already-blown-deadline request does not storm the
    /// fallback chain) all short-circuit instead of failing over.
    #[must_use]
    pub fn is_fallback_eligible(&self) -> bool {
        self.is_retryable() || self.is_quota_exhausted()
    }

    /// Whether this error signals that the provider is out of usable balance:
    /// out of credits, quota exhausted, insufficient balance, or payment
    /// required.
    ///
    /// Detected two ways so a provider that signals exhaustion via a non-429
    /// status (`AtlasCloud` coding-plan returns 402/403/400 for "points
    /// exhausted") is still caught:
    ///
    /// 1. By HTTP status: `402 Payment Required` (and `429`, already retryable)
    ///    on a `ProviderHttp` / `Provider` error.
    /// 2. By body/message text: the provider's error `detail` / `raw_body` /
    ///    `message` contains an exhaustion phrase ("insufficient balance",
    ///    "out of credits", "quota", "recharge", "payment required", etc.) —
    ///    even when the status is 403/400/200.
    ///
    /// It deliberately does NOT match on status `403`/`400` alone, so generic
    /// auth failures and bad-request validation errors are not misclassified
    /// as exhaustion.
    #[must_use]
    pub fn is_quota_exhausted(&self) -> bool {
        match self {
            // z.ai sends out-of-balance as `429 + body`, which the
            // openai-compat layer collapses to `RateLimit`. RateLimit is
            // already retryable (hence fallback-eligible) — folds into the
            // wildcard below; listed here only for documentation.
            Self::ProviderHttp(d) => {
                d.status == 402
                    || quota_phrase_present(d.detail.as_deref())
                    || quota_phrase_present(Some(&d.raw_body))
            }
            Self::Provider {
                status_code,
                message,
                ..
            } => *status_code == Some(402) || quota_phrase_present(Some(message)),
            Self::Compute(ComputeErrorKind::QuotaExceeded { .. }) => true,
            _ => false,
        }
    }

    // Convenience constructors

    pub fn auth(message: impl Into<String>) -> Self {
        Self::Auth {
            message: message.into(),
        }
    }

    #[must_use]
    pub fn timeout(elapsed_ms: u64) -> Self {
        Self::Timeout { elapsed_ms }
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn timeout_from_duration(elapsed: Duration) -> Self {
        let ms = elapsed.as_millis();
        Self::Timeout {
            elapsed_ms: if ms > u128::from(u64::MAX) {
                u64::MAX
            } else {
                ms as u64
            },
        }
    }

    pub fn request(message: impl Into<String>) -> Self {
        Self::Request {
            message: message.into(),
            source: None,
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported {
            message: message.into(),
        }
    }

    /// Internal-state error suitable for invariants that should not happen
    /// in correct callers (e.g. mutex poisoning, missing-but-expected
    /// records). Maps to a `Request` variant under the hood.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::Request {
            message: format!("internal: {}", message.into()),
            source: None,
        }
    }

    pub fn provider(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Provider {
            provider: provider.into(),
            message: message.into(),
            status_code: None,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn provider_http(
        provider: impl Into<std::borrow::Cow<'static, str>>,
        endpoint: impl Into<String>,
        status: u16,
        request_id: Option<String>,
        detail: Option<String>,
        raw_body: impl Into<String>,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Self::ProviderHttp(Box::new(ProviderHttpDetails {
            provider: provider.into(),
            endpoint: endpoint.into(),
            status,
            request_id,
            detail,
            raw_body: raw_body.into(),
            retry_after_ms,
        }))
    }

    pub fn validation(message: impl Into<String>) -> Self {
        Self::Validation {
            field: None,
            message: message.into(),
        }
    }

    pub fn tool_error(message: impl Into<String>) -> Self {
        Self::Tool {
            name: None,
            message: message.into(),
        }
    }

    /// Build a [`BlazenError::CallerError`] from a caller-side opaque source.
    ///
    /// The `source` is boxed as `dyn Any + Send + Sync` and round-tripped back
    /// to the binding's error-conversion path, which downcasts it to re-throw
    /// the original caller error. See the `CallerError` variant docs.
    pub fn caller_error<E>(message: impl Into<String>, source: E) -> Self
    where
        E: std::any::Any + Send + Sync + 'static,
    {
        Self::CallerError {
            name: None,
            message: message.into(),
            source: Some(CallerErrorSource(Box::new(source))),
        }
    }

    /// Builder: attach a tool/source name to a [`BlazenError::CallerError`].
    /// Panics with `debug_assert!` if called on any other variant — callers
    /// should chain immediately after `caller_error(...)`.
    #[must_use]
    pub fn with_caller_name(mut self, name: impl Into<String>) -> Self {
        if let Self::CallerError { name: slot, .. } = &mut self {
            *slot = Some(name.into());
        } else {
            debug_assert!(false, "with_caller_name called on non-CallerError variant");
        }
        self
    }

    #[must_use]
    pub fn no_content() -> Self {
        Self::Model(ModelErrorKind::NoContent)
    }

    pub fn model_not_found(model: impl Into<String>) -> Self {
        Self::Model(ModelErrorKind::ModelNotFound(model.into()))
    }

    pub fn invalid_response(message: impl Into<String>) -> Self {
        Self::Model(ModelErrorKind::InvalidResponse(message.into()))
    }

    pub fn stream_error(message: impl Into<String>) -> Self {
        Self::Model(ModelErrorKind::Stream(message.into()))
    }

    pub fn job_failed(message: impl Into<String>) -> Self {
        Self::Compute(ComputeErrorKind::JobFailed {
            message: message.into(),
            error_type: None,
            retryable: false,
        })
    }

    #[must_use]
    pub fn cancelled() -> Self {
        Self::Compute(ComputeErrorKind::Cancelled)
    }
}

impl From<serde_json::Error> for BlazenError {
    fn from(e: serde_json::Error) -> Self {
        Self::Serialization(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// blazen-3d capability-trait errors
// ---------------------------------------------------------------------------
//
// The four post-proc capability traits in `blazen-3d` (`Texturizer3dBackend`
// / `Rigger3dBackend` / `Refiner3dBackend` / `Animator3dBackend`) each
// return a parallel error enum with the same variant set
// (`Io` / `EngineNotAvailable` / `InvalidInput` / `Backend` / `Unsupported`).
// The `From` impls below let providers in `crates/blazen-llm/src/providers/`
// delegate to those backends with `?` and surface a `BlazenError` with a
// stage-tagged message that callers can match on.

#[cfg(feature = "threed")]
impl From<blazen_media_types::Texturizer3dError> for BlazenError {
    fn from(err: blazen_media_types::Texturizer3dError) -> Self {
        use blazen_media_types::Texturizer3dError as E;
        match err {
            E::Io(e) => Self::provider("compat-3d", format!("texturize io: {e}")),
            E::EngineNotAvailable(s) => {
                Self::unsupported(format!("texturize engine not available: {s}"))
            }
            E::InvalidInput(s) => Self::validation(format!("invalid texturize input: {s}")),
            E::Backend(s) => Self::provider("compat-3d", format!("texturize backend: {s}")),
            E::Unsupported(s) => {
                Self::unsupported(format!("texturize capability not supported: {s}"))
            }
        }
    }
}

#[cfg(feature = "threed")]
impl From<blazen_media_types::Rigger3dError> for BlazenError {
    fn from(err: blazen_media_types::Rigger3dError) -> Self {
        use blazen_media_types::Rigger3dError as E;
        match err {
            E::Io(e) => Self::provider("compat-3d", format!("rig io: {e}")),
            E::EngineNotAvailable(s) => Self::unsupported(format!("rig engine not available: {s}")),
            E::InvalidInput(s) => Self::validation(format!("invalid rig input: {s}")),
            E::Backend(s) => Self::provider("compat-3d", format!("rig backend: {s}")),
            E::Unsupported(s) => Self::unsupported(format!("rig capability not supported: {s}")),
        }
    }
}

#[cfg(feature = "threed")]
impl From<blazen_media_types::Refiner3dError> for BlazenError {
    fn from(err: blazen_media_types::Refiner3dError) -> Self {
        use blazen_media_types::Refiner3dError as E;
        match err {
            E::Io(e) => Self::provider("compat-3d", format!("refine io: {e}")),
            E::EngineNotAvailable(s) => {
                Self::unsupported(format!("refine engine not available: {s}"))
            }
            E::InvalidInput(s) => Self::validation(format!("invalid refine input: {s}")),
            E::Backend(s) => Self::provider("compat-3d", format!("refine backend: {s}")),
            E::Unsupported(s) => Self::unsupported(format!("refine capability not supported: {s}")),
        }
    }
}

#[cfg(feature = "threed")]
impl From<blazen_media_types::Animator3dError> for BlazenError {
    fn from(err: blazen_media_types::Animator3dError) -> Self {
        use blazen_media_types::Animator3dError as E;
        match err {
            E::Io(e) => Self::provider("compat-3d", format!("animate io: {e}")),
            E::EngineNotAvailable(s) => {
                Self::unsupported(format!("animate engine not available: {s}"))
            }
            E::InvalidInput(s) => Self::validation(format!("invalid animate input: {s}")),
            E::Backend(s) => Self::provider("compat-3d", format!("animate backend: {s}")),
            E::Unsupported(s) => {
                Self::unsupported(format!("animate capability not supported: {s}"))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// blazen-audio-music / blazen-audio-vc capability-trait errors
// ---------------------------------------------------------------------------
//
// The `MusicProvider` / `VcProvider` capability traits in
// `crates/blazen-llm/src/providers/capabilities.rs` delegate their streaming
// methods to the underlying `MusicBackend::stream_generate_*` /
// `VoiceConversionBackend::stream_convert` backends, whose stream items carry
// `MusicError` / `VcError`. These `From` impls let the concrete providers map
// both the outer call error and the per-item stream error into `BlazenError`
// with `?` / `Result::map_err`. The mapping mirrors the private
// `to_blazen_error` helper in `crate::backends::audio_music`.

#[cfg(feature = "audio-music")]
impl From<blazen_media_types::MusicError> for BlazenError {
    fn from(err: blazen_media_types::MusicError) -> Self {
        use blazen_media_types::MusicError as E;
        match err {
            E::EngineNotAvailable | E::NotYetImplemented(_) => Self::unsupported(err.to_string()),
            E::InvalidInput(msg) => Self::validation(msg),
            other => Self::provider("music", other.to_string()),
        }
    }
}

#[cfg(feature = "audio-vc")]
impl From<blazen_media_types::VcError> for BlazenError {
    fn from(err: blazen_media_types::VcError) -> Self {
        use blazen_media_types::VcError as E;
        match err {
            E::EngineNotAvailable(_) | E::Unsupported(_) => Self::unsupported(err.to_string()),
            E::VoiceNotFound(_) => Self::validation(err.to_string()),
            other => Self::provider("vc", other.to_string()),
        }
    }
}

/// Backwards-compatible alias.
#[deprecated(note = "use BlazenError instead")]
pub type LlmError = BlazenError;

/// Backwards-compatible alias.
#[deprecated(note = "use BlazenError instead")]
pub type ComputeError = BlazenError;

/// Result type alias for Blazen operations.
pub type Result<T, E = BlazenError> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blazen_error_stays_under_size_threshold() {
        // `clippy::result_large_err` defaults to a 128-byte threshold; the
        // existing variants are boxed accordingly (see comment near line 95).
        // Catch regressions if a new variant inflates the enum.
        assert!(
            std::mem::size_of::<BlazenError>() <= 128,
            "BlazenError grew to {} bytes; box the offending variant",
            std::mem::size_of::<BlazenError>()
        );
    }

    #[test]
    fn caller_error_constructor_stores_source() {
        struct Marker(u32);
        let err = BlazenError::caller_error("boom", Marker(42));
        match err {
            BlazenError::CallerError {
                ref source,
                ref message,
                ..
            } => {
                assert_eq!(message, "boom");
                let downcast = source.as_ref().unwrap().downcast_ref::<Marker>().unwrap();
                assert_eq!(downcast.0, 42);
            }
            _ => panic!("expected CallerError variant"),
        }
    }

    #[test]
    fn caller_error_is_not_retryable() {
        let err = BlazenError::caller_error("x", 0u8);
        assert!(!err.is_retryable());
    }

    #[test]
    fn timeout_is_not_retryable() {
        // A request/generation that already blew the deadline will just time
        // out again; retrying causes the retry storm this fix targets.
        assert!(!BlazenError::timeout(0).is_retryable());
        assert!(!BlazenError::timeout(60_000).is_retryable());
        assert!(!BlazenError::timeout_from_duration(Duration::from_mins(2)).is_retryable());
    }

    #[test]
    fn stream_model_error_is_retryable_and_fallback_eligible() {
        // A mid-stream transport cut surfaces as `Model(Stream)`. Re-issuing the
        // whole streamed `complete()` request recovers it, so it must retry AND
        // be eligible to fail over to the next model in the chain.
        let err = BlazenError::stream_error("connection reset by peer");
        assert!(err.is_retryable());
        assert!(err.is_fallback_eligible());
    }

    #[test]
    fn non_stream_model_errors_stay_terminal() {
        // Only `Stream` is transient among `Model` kinds — these three reproduce
        // deterministically on a re-run, so retrying/failing over just burns
        // attempts. Guards against widening the arm to all `Model(_)`.
        for err in [
            BlazenError::no_content(),
            BlazenError::model_not_found("gpt-x"),
            BlazenError::invalid_response("garbage json"),
        ] {
            assert!(!err.is_retryable(), "{err} must not be retryable");
            assert!(
                !err.is_fallback_eligible(),
                "{err} must not be fallback-eligible"
            );
        }
    }

    #[test]
    fn rate_limit_is_retryable() {
        assert!(
            BlazenError::RateLimit {
                retry_after_ms: None
            }
            .is_retryable()
        );
        assert!(
            BlazenError::RateLimit {
                retry_after_ms: Some(1_000)
            }
            .is_retryable()
        );
    }

    #[test]
    fn request_stays_retryable() {
        // Transient transport errors (connection reset/refused, body decode)
        // remain retryable — real timeouts now route to `Timeout` instead.
        assert!(BlazenError::request("connection reset by peer").is_retryable());
    }

    #[test]
    fn provider_5xx_is_retryable_4xx_is_not() {
        assert!(
            BlazenError::Provider {
                provider: "openai".into(),
                message: "service unavailable".into(),
                status_code: Some(503),
            }
            .is_retryable()
        );
        assert!(
            !BlazenError::Provider {
                provider: "openai".into(),
                message: "bad request".into(),
                status_code: Some(400),
            }
            .is_retryable()
        );
    }

    #[test]
    fn provider_http_503_and_429_are_retryable() {
        let http_503 =
            BlazenError::provider_http("openai", "https://api/x", 503, None, None, "", None);
        assert!(http_503.is_retryable());

        let http_429 =
            BlazenError::provider_http("openai", "https://api/x", 429, None, None, "", None);
        assert!(http_429.is_retryable());

        let http_400 =
            BlazenError::provider_http("openai", "https://api/x", 400, None, None, "", None);
        assert!(!http_400.is_retryable());
    }

    // -- quota-exhaustion / fallback-eligibility --------------------------

    #[test]
    fn zai_429_insufficient_balance_triggers_fallover() {
        // z.ai's out-of-balance response is HTTP 429; the openai-compat layer
        // collapses 429 to `RateLimit`, which is already retryable AND
        // fallback-eligible. (Also exercise the ProviderHttp 429 shape.)
        let rate_limit = BlazenError::RateLimit {
            retry_after_ms: None,
        };
        assert!(rate_limit.is_retryable());
        assert!(rate_limit.is_fallback_eligible());

        let body = r#"{"error":{"code":"1113","message":"Insufficient balance or no resource package. Please recharge."}}"#;
        let http_429 = BlazenError::provider_http(
            "zai",
            "https://api/x",
            429,
            None,
            Some("Insufficient balance or no resource package. Please recharge.".to_owned()),
            body,
            None,
        );
        assert!(http_429.is_retryable(), "429 stays retryable");
        assert!(http_429.is_fallback_eligible());
        assert!(http_429.is_quota_exhausted(), "body signals exhaustion");
    }

    #[test]
    fn http_402_payment_required_triggers_fallover() {
        let http_402 =
            BlazenError::provider_http("atlas", "https://api/x", 402, None, None, "", None);
        // 402 is NOT generically retryable (retrying the same broke provider
        // is pointless)...
        assert!(!http_402.is_retryable());
        // ...but it IS quota-exhaustion, hence fallback-eligible.
        assert!(http_402.is_quota_exhausted());
        assert!(http_402.is_fallback_eligible());
    }

    #[test]
    fn atlas_403_body_signaled_exhaustion_triggers_fallover() {
        // AtlasCloud coding-plan "points exhausted" can arrive as a 403/400
        // with the reason in the body. Status alone (403) is NOT retryable and
        // is NOT exhaustion, but the body phrase makes it fallback-eligible.
        let body = r#"{"code":403,"msg":"coding plan: out of credits, please recharge"}"#;
        let http_403 = BlazenError::provider_http(
            "atlas",
            "https://api/x",
            403,
            None,
            Some("coding plan: out of credits, please recharge".to_owned()),
            body,
            None,
        );
        assert!(!http_403.is_retryable(), "403 must not storm-retry");
        assert!(http_403.is_quota_exhausted(), "body phrase detected");
        assert!(http_403.is_fallback_eligible());

        // Same shape on the subclass `Provider` variant (200+error-body path).
        let prov = BlazenError::Provider {
            provider: "atlas".into(),
            message: "quota exceeded for coding plan".into(),
            status_code: Some(200),
        };
        assert!(!prov.is_retryable());
        assert!(prov.is_quota_exhausted());
        assert!(prov.is_fallback_eligible());
    }

    #[test]
    fn bad_key_and_validation_do_not_fallover_or_storm() {
        // A plain 401 bad key.
        let http_401 = BlazenError::provider_http(
            "atlas",
            "https://api/x",
            401,
            None,
            Some("invalid api key".to_owned()),
            r#"{"error":{"message":"invalid api key"}}"#,
            None,
        );
        assert!(!http_401.is_retryable());
        assert!(!http_401.is_quota_exhausted());
        assert!(!http_401.is_fallback_eligible());

        // A plain 403 auth/permission failure (no exhaustion phrase).
        let http_403 = BlazenError::provider_http(
            "atlas",
            "https://api/x",
            403,
            None,
            Some("model not allowed on this plan".to_owned()),
            r#"{"code":403,"msg":"model not allowed on this plan"}"#,
            None,
        );
        assert!(!http_403.is_retryable());
        assert!(!http_403.is_quota_exhausted());
        assert!(!http_403.is_fallback_eligible());

        // A 400 validation error.
        let http_400 = BlazenError::provider_http(
            "atlas",
            "https://api/x",
            400,
            None,
            Some("invalid `temperature`".to_owned()),
            r#"{"error":{"message":"invalid `temperature`"}}"#,
            None,
        );
        assert!(!http_400.is_retryable());
        assert!(!http_400.is_quota_exhausted());
        assert!(!http_400.is_fallback_eligible());

        // The Auth variant itself.
        let auth = BlazenError::auth("bad key");
        assert!(!auth.is_fallback_eligible());

        // A Validation variant.
        let validation = BlazenError::validation("missing field");
        assert!(!validation.is_fallback_eligible());
    }

    #[test]
    fn timeout_is_neither_retryable_nor_fallback_eligible() {
        // Keep the retry-storm fix: a blown deadline must not storm-retry the
        // same provider NOR fail over (re-running just times out again).
        let t = BlazenError::timeout(60_000);
        assert!(!t.is_retryable());
        assert!(!t.is_quota_exhausted());
        assert!(!t.is_fallback_eligible());
    }

    #[test]
    fn compute_quota_exceeded_is_exhaustion() {
        let q = BlazenError::Compute(ComputeErrorKind::QuotaExceeded {
            message: "monthly quota used".into(),
        });
        assert!(q.is_quota_exhausted());
        assert!(q.is_fallback_eligible());
    }

    #[test]
    fn quota_phrase_present_is_case_insensitive_and_specific() {
        assert!(quota_phrase_present(Some("INSUFFICIENT BALANCE")));
        assert!(quota_phrase_present(Some("Please Recharge your account")));
        assert!(quota_phrase_present(Some("Payment Required")));
        // Must not match generic errors.
        assert!(!quota_phrase_present(Some("invalid api key")));
        assert!(!quota_phrase_present(Some(
            "model not allowed on this plan"
        )));
        assert!(!quota_phrase_present(None));
    }
}
