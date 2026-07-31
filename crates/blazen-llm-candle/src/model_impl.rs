//! `LocalModel` bridge for [`CandleLlmProvider`].
//!
//! Implements [`blazen_llm_core::traits::LocalModel`] for this crate's local
//! [`CandleLlmProvider`] type, giving callers explicit `load`/`unload` control
//! over the underlying candle engine while preserving the existing lazy
//! auto-load-on-first-inference behavior provided by
//! [`CandleLlmProvider::infer`] and [`CandleLlmProvider::infer_stream`].
//!
//! The impl forwards to the inherent methods on [`CandleLlmProvider`] and
//! wraps [`crate::CandleLlmError`] into [`BlazenError::Provider`] via
//! [`BlazenError::provider`]. The error mapping is done inline (no `From`
//! impl): the dependency edge runs from the facade into this crate, and this
//! crate depends on `blazen-llm-core` (not `blazen-llm`), so a `From`
//! conversion living here is the only legal place for it.
//!
//! Without the upstream `engine` feature, the inherent `load`, `unload`, and
//! `is_loaded` methods on [`CandleLlmProvider`] are stubs that return
//! [`crate::CandleLlmError::EngineNotAvailable`] (for `load`), succeed as
//! no-ops (for `unload`), or return `false` (for `is_loaded`). This mirrors
//! the behavior of `infer` / `infer_stream` and lets downstream crates depend
//! on `LocalModel` without unconditionally pulling in the heavy candle
//! runtime.

use async_trait::async_trait;
use blazen_llm_core::error::BlazenError;

use crate::CandleLlmProvider;

#[async_trait]
impl blazen_llm_core::traits::LocalModel for CandleLlmProvider {
    async fn load(&self) -> Result<(), BlazenError> {
        CandleLlmProvider::load(self)
            .await
            .map_err(|e| BlazenError::provider("candle-llm", e.to_string()))
    }

    async fn unload(&self) -> Result<(), BlazenError> {
        CandleLlmProvider::unload(self)
            .await
            .map_err(|e| BlazenError::provider("candle-llm", e.to_string()))
    }

    async fn is_loaded(&self) -> bool {
        CandleLlmProvider::is_loaded(self).await
    }

    fn device(&self) -> blazen_llm_core::device::Device {
        CandleLlmProvider::device_str(self)
            .and_then(|s| blazen_llm_core::device::Device::parse(s).ok())
            .unwrap_or(blazen_llm_core::device::Device::Cpu)
    }

    async fn load_adapter(
        &self,
        adapter_dir: &std::path::Path,
        options: blazen_llm_core::AdapterOptions,
    ) -> Result<blazen_llm_core::AdapterHandle, BlazenError> {
        let mounted =
            CandleLlmProvider::load_adapter(self, adapter_dir, options.adapter_id, options.scale)
                .await
                .map_err(|e| BlazenError::provider("candle-llm", e.to_string()))?;

        let memory_bytes = candle_adapter_on_disk_bytes(adapter_dir);

        Ok(blazen_llm_core::AdapterHandle {
            adapter_id: mounted.adapter_id,
            memory_bytes,
            mount_strategy: blazen_llm_core::AdapterMountStrategy::Rebuilt,
        })
    }

    async fn unload_adapter(
        &self,
        handle: &blazen_llm_core::AdapterHandle,
    ) -> Result<(), BlazenError> {
        CandleLlmProvider::unload_adapter(self, &handle.adapter_id)
            .await
            .map_err(|e| BlazenError::provider("candle-llm", e.to_string()))
    }

    async fn list_adapters(&self) -> Vec<blazen_llm_core::AdapterStatus> {
        CandleLlmProvider::list_adapters(self)
            .await
            .into_iter()
            .map(|m| {
                let memory_bytes = candle_adapter_on_disk_bytes(&m.adapter_dir);
                blazen_llm_core::AdapterStatus {
                    adapter_id: m.adapter_id,
                    scale: m.scale,
                    source_dir: m.adapter_dir,
                    memory_bytes,
                }
            })
            .collect()
    }
}

/// Estimate an adapter's memory footprint by summing PEFT canonical files on
/// disk. Returns `0` on any I/O error so the manager's pool accounting
/// degrades gracefully.
fn candle_adapter_on_disk_bytes(adapter_dir: &std::path::Path) -> u64 {
    let mut total: u64 = 0;
    for name in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer.json",
    ] {
        if let Ok(meta) = std::fs::metadata(adapter_dir.join(name)) {
            total = total.saturating_add(meta.len());
        }
    }
    total
}
