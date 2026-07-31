use sysinfo::System;

const BYTES_PER_MB: u64 = 1024 * 1024;

/// Result of the CPU+RAM probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuRamProbe {
    /// Logical (SMT) cores, matching what tokio sees.
    pub cpu_cores: u32,
    /// Estimated free logical cores. `None` when global CPU usage could not
    /// be sampled meaningfully yet — see [`probe_cpu_ram`].
    pub free_cpu_cores: Option<f32>,
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
}

/// Synchronous CPU+RAM probe — sysinfo's refresh is non-blocking but
/// allocates; we still keep this sync because callers run it from inside
/// `probe_once()` which is itself an async wrapper.
///
/// Cores are *logical* cores (matching what tokio sees); free RAM uses
/// sysinfo's "available" number which excludes reclaimable cache (the more
/// honest figure).
///
/// `free_cpu_cores` is derived from sysinfo's global CPU usage
/// (`global_cpu_usage()`, a 0..100 percentage): a single fresh `System` has
/// no prior sample to diff against, so we take two refreshes separated by
/// [`sysinfo::MINIMUM_CPU_UPDATE_INTERVAL`] and read the second. Even then,
/// the very first reading on some platforms comes back `0.0` as a cold-start
/// artifact (no delta yet). We treat a `0.0` reading as *unknown* rather than
/// "all cores free", returning `None` — an honest "not yet sampled" instead of
/// an over-optimistic full-idle claim. Subsequent probes (the driver loop
/// re-runs this every interval) report a real figure.
#[must_use]
pub fn probe_cpu_ram() -> CpuRamProbe {
    let mut sys = System::new();
    sys.refresh_memory();

    // Two CPU refreshes separated by the minimum interval give sysinfo a
    // usage delta to compute against; a single refresh yields a meaningless
    // instantaneous 0.
    sys.refresh_cpu_usage();
    std::thread::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);
    sys.refresh_cpu_usage();
    // Ensure the core count reflects the enumerated CPU list.
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());

    let cpu_cores = u32::try_from(sys.cpus().len()).unwrap_or(u32::MAX);
    let total_ram_mb = sys.total_memory() / BYTES_PER_MB;
    let free_ram_mb = sys.available_memory() / BYTES_PER_MB;

    // global_cpu_usage() is a 0..100 percentage of aggregate utilization.
    let usage_pct = sys.global_cpu_usage();
    let free_cpu_cores = if usage_pct > 0.0 && cpu_cores > 0 {
        let idle_frac = (1.0 - usage_pct / 100.0).clamp(0.0, 1.0);
        // Core counts fit in u16 on any real host, so this widening to f32
        // is lossless (no >2^23 mantissa overflow).
        let cores_f32 = f32::from(u16::try_from(cpu_cores).unwrap_or(u16::MAX));
        Some(cores_f32 * idle_frac)
    } else {
        // Usage unavailable / cold-start 0.0 artifact — unknown, not zero.
        None
    };

    CpuRamProbe {
        cpu_cores,
        free_cpu_cores,
        total_ram_mb,
        free_ram_mb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_and_ram_probed_on_all_platforms() {
        let probe = probe_cpu_ram();
        assert!(probe.cpu_cores > 0, "expected at least one logical CPU");
        assert!(probe.total_ram_mb > 0, "expected non-zero total RAM");
        assert!(
            probe.free_ram_mb <= probe.total_ram_mb,
            "free RAM cannot exceed total"
        );
        // free_cpu_cores is either unknown (None) or a sane fraction of the
        // core count — never negative, never more than the physical total.
        if let Some(free) = probe.free_cpu_cores {
            assert!(free >= 0.0, "free cores cannot be negative");
            let total = f32::from(u16::try_from(probe.cpu_cores).unwrap_or(u16::MAX));
            assert!(
                free <= total + f32::EPSILON,
                "free cores cannot exceed total cores"
            );
        }
    }
}
