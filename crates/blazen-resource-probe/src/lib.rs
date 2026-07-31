//! Cross-platform GPU / CPU / RAM probing for Blazen workers.
//!
//! The probe produces a [`ProbedResources`] snapshot every interval; workers
//! use the latest snapshot to source the real `AdmissionSnapshot`
//! (`vram_free_mb`, `in_flight_vram_mb`) that the control-plane scheduler
//! consumes. Backends degrade gracefully — a missing NVML, absent
//! `rocm-smi` binary, or non-Darwin platform returns an empty GPU vector
//! rather than failing the whole snapshot.
//!
//! Backends:
//! - `backend_nvml` — NVIDIA via NVML (feature-gated `nvml`, Linux + Windows).
//! - `backend_rocm` — AMD `ROCm` via `rocm-smi --json` shell-out (Linux).
//! - `backend_macos` — Apple Metal via `system_profiler SPDisplaysDataType
//!   -json` shell-out (macOS).
//! - `backend_sysinfo` — CPU + RAM via `sysinfo` (all platforms).

pub mod backend_macos;
pub mod backend_nvml;
pub mod backend_rocm;
pub mod backend_sysinfo;
pub mod probe;
pub mod types;

pub use probe::{Probe, ProbeConfig, ProbeHandle};
pub use types::{GpuInfo, GpuVendor, ProbeError, ProbedResources};

/// Probe every backend once and merge the results. The CPU+RAM probe is
/// always run; GPU backends run if their platform/feature conditions hold.
#[must_use = "the returned snapshot is the whole point of calling probe_once"]
pub async fn probe_once() -> ProbedResources {
    let cpu = backend_sysinfo::probe_cpu_ram();
    let total_ram_mb = cpu.total_ram_mb;

    let mut gpus = Vec::new();

    #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "nvml"))]
    {
        if let Ok(nvml_gpus) = backend_nvml::probe().await {
            gpus.extend(nvml_gpus);
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(rocm_gpus) = backend_rocm::probe().await {
            gpus.extend(rocm_gpus);
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(metal_gpus) = backend_macos::probe().await {
            gpus.extend(metal_gpus);
        }
    }

    // A unified-memory accelerator (Apple Silicon) shares the system RAM
    // pool; the discrete-VRAM probe reports 0 for it. Make `total_vram_mb()`
    // honest by treating the shared pool as the accelerator's VRAM — for any
    // GPU that came back with 0 total VRAM, adopt total system RAM so the
    // sum reflects the memory the accelerator can actually address.
    let unified_memory = backend_macos::is_unified_memory(&gpus);
    if unified_memory {
        for gpu in &mut gpus {
            if gpu.total_vram_mb == 0 {
                gpu.total_vram_mb = total_ram_mb;
            }
        }
    }

    ProbedResources {
        gpus,
        cpu_cores: cpu.cpu_cores,
        free_cpu_cores: cpu.free_cpu_cores,
        total_ram_mb,
        free_ram_mb: cpu.free_ram_mb,
        unified_memory,
        last_probed_at: chrono::Utc::now(),
    }
}
