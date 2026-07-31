//! Provider fallback wrapper that tries multiple [`Model`] providers
//! in order.
//!
//! When the primary provider fails with a *fallback-eligible* error the
//! [`FallbackModel`] automatically forwards the request to the next provider
//! in line. Fallback-eligible means either a retryable transient failure
//! (rate limit, 5xx, transient transport) OR provider *exhaustion* (out of
//! credits / quota exhausted / insufficient balance / payment required) — so
//! an Atlas-primary that runs out of points fails over to a z.ai-fallback with
//! its own balance. See [`BlazenError::is_fallback_eligible`].
//!
//! Genuinely terminal errors (authentication, validation, content policy, and
//! timeouts) short-circuit immediately so that broken credentials are not
//! masked by a fallback attempt and an already-blown deadline does not storm
//! the chain.
//!
//! # Example
//!
//! ```rust,ignore
//! use std::sync::Arc;
//! use blazen_llm::fallback::FallbackModel;
//!
//! let model = FallbackModel::new(vec![
//!     Arc::new(primary_provider),
//!     Arc::new(backup_provider),
//! ]);
//! let response = model.complete(request).await?;
//! ```

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;

use crate::error::BlazenError;
use crate::traits::Model;
use crate::types::{ModelRequest, ModelResponse, StreamChunk};

/// A [`Model`] that tries multiple providers in order, falling back
/// on retryable failures.
pub struct FallbackModel {
    providers: Vec<Arc<dyn Model>>,
}

impl FallbackModel {
    /// Create a new `FallbackModel` from one or more providers.
    ///
    /// # Panics
    ///
    /// Panics if `providers` is empty.
    #[must_use]
    pub fn new(providers: Vec<Arc<dyn Model>>) -> Self {
        assert!(
            !providers.is_empty(),
            "FallbackModel requires at least one provider"
        );
        Self { providers }
    }
}

#[async_trait]
impl Model for FallbackModel {
    fn model_id(&self) -> &str {
        // Always report the primary provider's model id.
        self.providers[0].model_id()
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, BlazenError> {
        let last_idx = self.providers.len() - 1;
        let mut last_error: Option<BlazenError> = None;

        for (i, provider) in self.providers.iter().enumerate() {
            let req = request.clone();
            match provider.complete(req).await {
                Ok(response) => return Ok(response),
                Err(err) => {
                    if !err.is_fallback_eligible() {
                        return Err(err);
                    }

                    if i < last_idx {
                        let next = &self.providers[i + 1];
                        tracing::info!(
                            "fallback: provider {} failed, trying {}",
                            provider.model_id(),
                            next.model_id(),
                        );
                    }

                    last_error = Some(err);
                }
            }
        }

        // All providers exhausted -- return the last error.
        Err(last_error.expect("at least one provider must be present"))
    }

    async fn stream(
        &self,
        request: ModelRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
    {
        let last_idx = self.providers.len() - 1;
        let mut last_error: Option<BlazenError> = None;

        for (i, provider) in self.providers.iter().enumerate() {
            let req = request.clone();
            match provider.stream(req).await {
                Ok(stream) => return Ok(stream),
                Err(err) => {
                    if !err.is_fallback_eligible() {
                        return Err(err);
                    }

                    if i < last_idx {
                        let next = &self.providers[i + 1];
                        tracing::info!(
                            "fallback: provider {} failed, trying {}",
                            provider.model_id(),
                            next.model_id(),
                        );
                    }

                    last_error = Some(err);
                }
            }
        }

        Err(last_error.expect("at least one provider must be present"))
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
    use crate::error::BlazenError;
    use crate::types::{ModelRequest, ModelResponse};

    // -- Mock provider -------------------------------------------------------

    /// A mock [`Model`] with a configurable sequence of results and
    /// an invocation counter.
    struct MockModel {
        id: String,
        results: Vec<Result<ModelResponse, BlazenError>>,
        call_count: AtomicUsize,
    }

    impl MockModel {
        fn new(id: &str, results: Vec<Result<ModelResponse, BlazenError>>) -> Self {
            Self {
                id: id.to_owned(),
                results,
                call_count: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl Model for MockModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        async fn complete(&self, _request: ModelRequest) -> Result<ModelResponse, BlazenError> {
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            let idx = idx.min(self.results.len() - 1);

            // We need to produce owned values; manually reconstruct.
            match &self.results[idx] {
                Ok(resp) => Ok(resp.clone()),
                Err(e) => Err(clone_error(e)),
            }
        }

        async fn stream(
            &self,
            _request: ModelRequest,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BlazenError>> + Send>>, BlazenError>
        {
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            let idx = idx.min(self.results.len() - 1);

            match &self.results[idx] {
                Ok(_) => {
                    let stream = futures_util::stream::empty();
                    Ok(Box::pin(stream))
                }
                Err(e) => Err(clone_error(e)),
            }
        }
    }

    // -- Helpers --------------------------------------------------------------

    /// Produce a new `BlazenError` mimicking the shape of `err`.
    fn clone_error(err: &BlazenError) -> BlazenError {
        match err {
            BlazenError::RateLimit { retry_after_ms } => BlazenError::RateLimit {
                retry_after_ms: *retry_after_ms,
            },
            BlazenError::Auth { message } => BlazenError::Auth {
                message: message.clone(),
            },
            BlazenError::Timeout { elapsed_ms } => BlazenError::Timeout {
                elapsed_ms: *elapsed_ms,
            },
            BlazenError::Provider {
                provider,
                message,
                status_code,
            } => BlazenError::Provider {
                provider: provider.clone(),
                message: message.clone(),
                status_code: *status_code,
            },
            BlazenError::Validation { field, message } => BlazenError::Validation {
                field: field.clone(),
                message: message.clone(),
            },
            BlazenError::Request { message, .. } => BlazenError::Request {
                message: message.clone(),
                source: None,
            },
            BlazenError::ProviderHttp(d) => {
                BlazenError::ProviderHttp(Box::new(crate::error::ProviderHttpDetails {
                    provider: d.provider.clone(),
                    endpoint: d.endpoint.clone(),
                    status: d.status,
                    request_id: d.request_id.clone(),
                    detail: d.detail.clone(),
                    raw_body: d.raw_body.clone(),
                    retry_after_ms: d.retry_after_ms,
                }))
            }
            other => BlazenError::Provider {
                provider: "mock".into(),
                message: format!("{other}"),
                status_code: None,
            },
        }
    }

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
        ModelRequest::new(vec![crate::types::ChatMessage::user("hello")])
    }

    // -- Tests ----------------------------------------------------------------

    #[tokio::test]
    async fn test_uses_first_provider_on_success() {
        let primary = Arc::new(MockModel::new(
            "primary",
            vec![Ok(ok_response("primary-answer"))],
        ));
        let secondary = Arc::new(MockModel::new(
            "secondary",
            vec![Ok(ok_response("secondary-answer"))],
        ));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let resp = fallback.complete(simple_request()).await.unwrap();

        assert_eq!(resp.content.as_deref(), Some("primary-answer"));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 0);
    }

    #[tokio::test]
    async fn test_falls_back_on_retryable_error() {
        let primary = Arc::new(MockModel::new(
            "primary",
            vec![Err(BlazenError::RateLimit {
                retry_after_ms: Some(1000),
            })],
        ));
        let secondary = Arc::new(MockModel::new(
            "secondary",
            vec![Ok(ok_response("secondary-answer"))],
        ));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let resp = fallback.complete(simple_request()).await.unwrap();

        assert_eq!(resp.content.as_deref(), Some("secondary-answer"));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 1);
    }

    #[tokio::test]
    async fn test_falls_over_on_quota_exhaustion() {
        // An Atlas-primary that runs out of points (402 / body-signaled) must
        // fail over to the z.ai-style fallback even though exhaustion is NOT
        // generically retryable.
        let primary = Arc::new(MockModel::new(
            "atlas",
            vec![Err(BlazenError::provider_http(
                "atlas",
                "https://api/x",
                402,
                None,
                None,
                "",
                None,
            ))],
        ));
        let secondary = Arc::new(MockModel::new("zai", vec![Ok(ok_response("zai-answer"))]));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let resp = fallback.complete(simple_request()).await.unwrap();

        assert_eq!(resp.content.as_deref(), Some("zai-answer"));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 1);
    }

    #[tokio::test]
    async fn test_falls_over_on_body_signaled_exhaustion() {
        // 403 with an exhaustion phrase in the body still fails over.
        let primary = Arc::new(MockModel::new(
            "atlas",
            vec![Err(BlazenError::provider_http(
                "atlas",
                "https://api/x",
                403,
                None,
                Some("coding plan: out of credits, please recharge".to_owned()),
                r#"{"code":403,"msg":"out of credits, please recharge"}"#,
                None,
            ))],
        ));
        let secondary = Arc::new(MockModel::new("zai", vec![Ok(ok_response("zai-answer"))]));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let resp = fallback.complete(simple_request()).await.unwrap();

        assert_eq!(resp.content.as_deref(), Some("zai-answer"));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 1);
    }

    #[tokio::test]
    async fn test_no_fallover_on_terminal_403() {
        // A plain 403 permission/auth failure (no exhaustion phrase) is
        // terminal and must NOT fail over — that would mask a real config bug.
        let primary = Arc::new(MockModel::new(
            "atlas",
            vec![Err(BlazenError::provider_http(
                "atlas",
                "https://api/x",
                403,
                None,
                Some("model not allowed on this plan".to_owned()),
                r#"{"code":403,"msg":"model not allowed on this plan"}"#,
                None,
            ))],
        ));
        let secondary = Arc::new(MockModel::new("zai", vec![Ok(ok_response("zai-answer"))]));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let result = fallback.complete(simple_request()).await;

        assert!(result.is_err());
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 0); // never reached
    }

    #[tokio::test]
    async fn test_no_fallback_on_auth_error() {
        let primary = Arc::new(MockModel::new(
            "primary",
            vec![Err(BlazenError::auth("bad api key"))],
        ));
        let secondary = Arc::new(MockModel::new(
            "secondary",
            vec![Ok(ok_response("secondary-answer"))],
        ));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let result = fallback.complete(simple_request()).await;

        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), BlazenError::Auth { .. }));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 0); // never reached
    }

    #[tokio::test]
    async fn test_all_providers_fail() {
        let primary = Arc::new(MockModel::new(
            "primary",
            vec![Err(BlazenError::RateLimit {
                retry_after_ms: None,
            })],
        ));
        let secondary = Arc::new(MockModel::new(
            "secondary",
            vec![Err(BlazenError::Timeout { elapsed_ms: 5000 })],
        ));

        let fallback = FallbackModel::new(vec![primary.clone(), secondary.clone()]);
        let result = fallback.complete(simple_request()).await;

        assert!(result.is_err());
        // Should return the *last* error (timeout from secondary).
        assert!(matches!(result.unwrap_err(), BlazenError::Timeout { .. }));
        assert_eq!(primary.calls(), 1);
        assert_eq!(secondary.calls(), 1);
    }

    #[tokio::test]
    async fn test_model_id_returns_primary() {
        let primary = Arc::new(MockModel::new("gpt-4o", vec![Ok(ok_response("x"))]));
        let secondary = Arc::new(MockModel::new("claude-opus", vec![Ok(ok_response("y"))]));

        let fallback = FallbackModel::new(vec![primary, secondary]);
        assert_eq!(fallback.model_id(), "gpt-4o");
    }
}
