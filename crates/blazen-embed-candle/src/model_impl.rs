//! Trait bridges for [`CandleEmbedModel`].
//!
//! Implements [`blazen_llm_core::traits::EmbeddingModel`] and
//! [`blazen_llm_core::traits::LocalModel`] for this crate's local
//! [`CandleEmbedModel`] type.
//!
//! Error mapping is done inline (no `From` impls): `blazen-embed-candle` does
//! not depend on `blazen-llm`/`blazen-llm-core` for its error type, and the
//! dependency edge runs from the facade into this crate, so a `From`
//! conversion is impossible here.
//!
//! Without the upstream `engine` feature, the inherent `load`, `unload`, and
//! `is_loaded` methods on [`CandleEmbedModel`] are stubs that return
//! `EngineNotAvailable` (for `load`), succeed as no-ops (for `unload`), or
//! return `false` (for `is_loaded`).

use async_trait::async_trait;
use blazen_llm_core::error::BlazenError;
use blazen_llm_core::types::EmbeddingResponse;

use crate::CandleEmbedModel;

#[async_trait]
impl blazen_llm_core::traits::EmbeddingModel for CandleEmbedModel {
    fn model_id(&self) -> &str {
        CandleEmbedModel::model_id(self)
    }

    fn dimensions(&self) -> usize {
        CandleEmbedModel::dimensions(self)
    }

    async fn embed(&self, texts: &[String]) -> Result<EmbeddingResponse, BlazenError> {
        let resp = CandleEmbedModel::embed(self, texts)
            .await
            .map_err(|e| BlazenError::provider("candle-embed", e.to_string()))?;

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

#[async_trait]
impl blazen_llm_core::traits::LocalModel for CandleEmbedModel {
    async fn load(&self) -> Result<(), BlazenError> {
        CandleEmbedModel::load(self)
            .await
            .map_err(|e| BlazenError::provider("candle-embed", e.to_string()))
    }

    async fn unload(&self) -> Result<(), BlazenError> {
        CandleEmbedModel::unload(self)
            .await
            .map_err(|e| BlazenError::provider("candle-embed", e.to_string()))
    }

    async fn is_loaded(&self) -> bool {
        CandleEmbedModel::is_loaded(self).await
    }

    fn device(&self) -> blazen_llm_core::device::Device {
        CandleEmbedModel::device_str(self)
            .and_then(|s| blazen_llm_core::device::Device::parse(s).ok())
            .unwrap_or(blazen_llm_core::device::Device::Cpu)
    }

    async fn load_adapter(
        &self,
        _adapter_dir: &std::path::Path,
        _options: blazen_llm_core::AdapterOptions,
    ) -> Result<blazen_llm_core::AdapterHandle, BlazenError> {
        Err(BlazenError::unsupported(
            "embedding models do not support LoRA adapters in this backend",
        ))
    }
}
