//! `EmbeddingModel` bridge for [`EmbedModel`].
//!
//! Implements [`blazen_llm_core::traits::EmbeddingModel`] for this crate's
//! local [`EmbedModel`] type. The error mapping is done inline because
//! `blazen-embed` does not depend on `blazen-llm` (the dependency edge runs
//! the other way), so no `From` impl is possible.

use async_trait::async_trait;
use blazen_llm_core::error::BlazenError;
use blazen_llm_core::types::EmbeddingResponse;

use crate::EmbedModel;

#[async_trait]
impl blazen_llm_core::traits::EmbeddingModel for EmbedModel {
    fn model_id(&self) -> &str {
        self.inner().model_id()
    }

    fn dimensions(&self) -> usize {
        self.inner().dimensions()
    }

    async fn embed(&self, texts: &[String]) -> Result<EmbeddingResponse, BlazenError> {
        let resp = self
            .inner()
            .embed(texts)
            .await
            .map_err(|e| BlazenError::provider("embed", e.to_string()))?;

        Ok(EmbeddingResponse {
            embeddings: resp.embeddings,
            model: resp.model,
            usage: None,
            cost: None,
            timing: None,
            metadata: serde_json::Value::Null,
        })
    }
}
