//! Shared candle [`Device`] resolution for the candle backend engines.
//!
//! Both the GGUF engine ([`crate::provider`]) and the safetensors engine
//! ([`crate::safetensors_engine`]) need to map the caller's device string
//! onto a candle [`Device`]. The two paths previously carried byte-identical
//! copies of this logic; this module is the single source of truth so the
//! engines stay behavior-compatible by construction.
//!
//! The whole module is gated behind the `engine` feature because
//! `candle_core` (and thus [`Device`]) is only linked with that feature.

use candle_core::Device;

use crate::provider::CandleLlmError;

/// Resolve the candle [`Device`] from the user's device string.
///
/// Accepts `"cpu"` (the default when `None`), `"cuda"` / `"cuda:<n>"`, and
/// `"metal"`. Any other value yields [`CandleLlmError::InvalidOptions`].
///
/// # Errors
///
/// - [`CandleLlmError::ModelLoad`] if the CUDA driver is unavailable or a
///   CUDA/Metal device fails to open.
/// - [`CandleLlmError::InvalidOptions`] for an unsupported device string.
pub(crate) fn resolve_device(device_str: Option<&str>) -> Result<Device, CandleLlmError> {
    match device_str.unwrap_or("cpu") {
        "cpu" => Ok(Device::Cpu),
        s if s.starts_with("cuda") => {
            let ordinal = s
                .strip_prefix("cuda:")
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
            if !blazen_net::cuda_driver_available() {
                return Err(CandleLlmError::ModelLoad(
                    "CUDA driver not available on this host".to_string(),
                ));
            }
            Device::new_cuda(ordinal)
                .map_err(|e| CandleLlmError::ModelLoad(format!("CUDA device error: {e}")))
        }
        "metal" => Device::new_metal(0)
            .map_err(|e| CandleLlmError::ModelLoad(format!("Metal device error: {e}"))),
        other => Err(CandleLlmError::InvalidOptions(format!(
            "unsupported device: {other}"
        ))),
    }
}
