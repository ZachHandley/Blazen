//! OTLP + Prometheus exporter for terminal run metrics.
//!
//! See the [module docs](super) for the wiring overview. The public type is
//! [`MetricsExporter`]; call [`MetricsExporter::init`] once at server
//! startup to install the OTLP span layer (and, optionally, the Prometheus
//! `/metrics` listener), then call [`MetricsExporter::export`] for every
//! terminal [`RunMetricsSummary`].

use std::sync::Once;

use metrics::{counter, histogram};

use crate::server::metrics_store::{RunMetricsSummary, RunOutcome};

/// Environment variable that overrides the OTLP collector endpoint.
pub const OTLP_ENDPOINT_ENV: &str = "BLAZEN_OTLP_ENDPOINT";

/// Default OTLP/HTTP endpoint — the production `ZLogging` collector, reached
/// through Traefik TLS termination. Override with [`OTLP_ENDPOINT_ENV`].
pub const DEFAULT_OTLP_ENDPOINT: &str = "https://logs.blackleafdigital.com/v1/traces";

/// Service name reported to the OTLP backend for control-plane run metrics.
const SERVICE_NAME: &str = "blazen-controlplane";

/// Ensures the OTLP layer is installed at most once per process — repeated
/// [`MetricsExporter::init`] calls are idempotent.
static OTLP_INIT: Once = Once::new();

/// Configuration for [`MetricsExporter`].
#[derive(Debug, Clone)]
pub struct MetricsExporterConfig {
    /// OTLP collector endpoint. Defaults to the `ZLogging` endpoint
    /// ([`DEFAULT_OTLP_ENDPOINT`]) unless [`OTLP_ENDPOINT_ENV`] is set.
    pub otlp_endpoint: String,
    /// Whether to install the OTLP tracing layer on [`MetricsExporter::init`].
    pub enable_otlp: bool,
    /// If `Some(port)`, start the Prometheus `/metrics` listener on that
    /// port during [`MetricsExporter::init`]. Independent of `enable_otlp`.
    pub prometheus_port: Option<u16>,
}

impl Default for MetricsExporterConfig {
    fn default() -> Self {
        Self {
            otlp_endpoint: resolve_endpoint(std::env::var(OTLP_ENDPOINT_ENV).ok()),
            enable_otlp: true,
            prometheus_port: None,
        }
    }
}

/// Resolve the OTLP endpoint from an optional override (typically the
/// [`OTLP_ENDPOINT_ENV`] value): a non-empty override wins, otherwise fall
/// back to [`DEFAULT_OTLP_ENDPOINT`]. Split out so it is unit-testable
/// without mutating process environment.
fn resolve_endpoint(override_value: Option<String>) -> String {
    override_value
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_OTLP_ENDPOINT.to_string())
}

/// Pushes terminal [`RunMetricsSummary`] records to OTLP (as `run.metrics`
/// spans) and Prometheus (histograms + an outcome counter).
///
/// Construct via [`MetricsExporter::init`] (installs the export layers) or
/// [`MetricsExporter::no_init`] (assumes the layers are already installed —
/// useful when the host owns subscriber/recorder setup).
#[derive(Debug, Clone)]
pub struct MetricsExporter {
    config: MetricsExporterConfig,
}

impl MetricsExporter {
    /// Install the OTLP layer (when `config.enable_otlp`) and the Prometheus
    /// listener (when `config.prometheus_port` is set), then return an
    /// exporter ready to [`export`](Self::export) summaries.
    ///
    /// OTLP installation is idempotent across the process (guarded by a
    /// [`Once`]); calling `init` again with a different endpoint logs a
    /// warning and keeps the first endpoint. Both the OTLP and Prometheus
    /// installers are best-effort: a failure is logged via [`tracing`] and
    /// the exporter is still returned (so the control plane never fails to
    /// boot just because a collector is unreachable).
    #[must_use]
    pub fn init(config: MetricsExporterConfig) -> Self {
        if config.enable_otlp {
            let endpoint = config.otlp_endpoint.clone();
            OTLP_INIT.call_once(|| {
                let otlp_config = blazen_telemetry::OtlpConfig::new(endpoint, SERVICE_NAME);
                if let Err(err) = blazen_telemetry::init_otlp(otlp_config) {
                    tracing::warn!(
                        error = %err,
                        "blazen-controlplane: OTLP exporter init failed; run metrics will not export to the collector"
                    );
                }
            });
        }

        if let Some(port) = config.prometheus_port
            && let Err(err) = blazen_telemetry::init_prometheus(port)
        {
            tracing::warn!(
                error = %err,
                port,
                "blazen-controlplane: Prometheus listener init failed; run metrics will not be scrapeable"
            );
        }

        Self { config }
    }

    /// Build an exporter without installing any layer. Use when the host
    /// process already installed the OTLP subscriber and Prometheus recorder
    /// (e.g. a binding that owns global telemetry setup).
    #[must_use]
    pub fn no_init(config: MetricsExporterConfig) -> Self {
        Self { config }
    }

    /// The OTLP endpoint this exporter was configured with.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.config.otlp_endpoint
    }

    /// Push one terminal run summary to both sinks.
    ///
    /// Emits a `run.metrics` [`tracing`] span (exported to OTLP by the
    /// installed layer) and records Prometheus histograms / counter via the
    /// global `metrics` recorder. Cheap and synchronous; the actual OTLP
    /// network export is batched asynchronously by the `OTel` SDK.
    #[allow(clippy::cast_precision_loss)]
    pub fn export(&self, summary: &RunMetricsSummary) {
        let outcome_label = summary.outcome.map_or("unknown", outcome_label);
        let modality_label = summary.modality.as_ref().map_or("unknown", modality_label);
        let duration_secs = summary.wall_clock_ms.map_or(0.0, |ms| ms as f64 / 1000.0);
        let cost = summary.cost_usd.unwrap_or(0.0);

        // 1. OTLP span. The span name `run.metrics` plus dual-keyed
        //    attributes (raw `blazen.*` + `gen_ai.*` aliases) make the
        //    record eval-grade for Phoenix / Arize / SigNoz ingest.
        tracing::info_span!(
            "run.metrics",
            run_id = %summary.run_id,
            outcome = outcome_label,
            status = outcome_label,
            "blazen.run.modality" = modality_label,
            "blazen.run.prompt_tokens" = summary.prompt_tokens,
            "blazen.run.completion_tokens" = summary.completion_tokens,
            "blazen.run.total_tokens" = summary.total_tokens,
            "blazen.run.tokens_per_second" = summary.tokens_per_second,
            "blazen.run.cost_usd" = cost,
            "blazen.run.wall_clock_ms" = summary.wall_clock_ms.unwrap_or(0),
            "blazen.run.provider_calls" = summary.provider_calls,
            // gen_ai.* aliases for eval backends.
            "gen_ai.usage.input_tokens" = summary.prompt_tokens,
            "gen_ai.usage.output_tokens" = summary.completion_tokens,
            "gen_ai.usage.total_tokens" = summary.total_tokens,
            duration_ms = summary.wall_clock_ms.unwrap_or(0),
        )
        .in_scope(|| {
            // Entering and immediately leaving closes the span so the OTLP
            // batch exporter ships it. The body intentionally does nothing.
        });

        // 2. Prometheus. Histograms for duration + tokens, counter for the
        //    terminal outcome, labelled by outcome where useful.
        histogram!("blazen_run_duration_seconds", "outcome" => outcome_label.to_string())
            .record(duration_secs);
        histogram!("blazen_run_total_tokens").record(summary.total_tokens as f64);
        histogram!("blazen_run_prompt_tokens").record(summary.prompt_tokens as f64);
        histogram!("blazen_run_completion_tokens").record(summary.completion_tokens as f64);
        histogram!("blazen_run_tokens_per_second", "modality" => modality_label.to_string())
            .record(summary.tokens_per_second);
        if summary.cost_usd.is_some() {
            histogram!("blazen_run_cost_usd").record(cost);
        }
        counter!("blazen_run_outcomes_total", "outcome" => outcome_label.to_string()).increment(1);
        counter!("blazen_run_tokens_total", "type" => "prompt").increment(summary.prompt_tokens);
        counter!("blazen_run_tokens_total", "type" => "completion")
            .increment(summary.completion_tokens);
    }
}

/// Stable, lower-case label for a [`RunOutcome`], used on both the OTLP span
/// `outcome` attribute and the Prometheus `outcome` metric label.
fn outcome_label(outcome: RunOutcome) -> &'static str {
    match outcome {
        RunOutcome::Completed => "completed",
        RunOutcome::Failed => "failed",
        RunOutcome::Cancelled => "cancelled",
        RunOutcome::Aborted => "aborted",
    }
}

/// Stable, bounded label for a [`blazen_events::Modality`], used on both the
/// OTLP span `blazen.run.modality` attribute and the Prometheus `modality`
/// metric label. `Custom(_)` collapses to the constant `"custom"` — its
/// user-supplied payload is deliberately dropped so it can never blow up
/// Prometheus label cardinality. Runs with no usage recorded yet (no
/// modality) map to `"unknown"` at the call site.
fn modality_label(modality: &blazen_events::Modality) -> &'static str {
    use blazen_events::Modality;
    match modality {
        Modality::Llm => "llm",
        Modality::Embedding => "embedding",
        Modality::ImageGen => "image_gen",
        Modality::AudioTts => "audio_tts",
        Modality::AudioStt => "audio_stt",
        Modality::Video => "video",
        Modality::ThreeD => "three_d",
        Modality::BackgroundRemoval => "background_removal",
        Modality::Custom(_) => "custom",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn resolve_endpoint_falls_back_to_zlogging() {
        assert_eq!(resolve_endpoint(None), DEFAULT_OTLP_ENDPOINT);
        assert_eq!(resolve_endpoint(Some(String::new())), DEFAULT_OTLP_ENDPOINT);
    }

    #[test]
    fn resolve_endpoint_honors_override() {
        assert_eq!(
            resolve_endpoint(Some("http://localhost:4318/v1/traces".to_string())),
            "http://localhost:4318/v1/traces"
        );
    }

    #[test]
    fn export_does_not_panic_without_installed_layers() {
        // No OTLP layer, no Prometheus recorder installed: export must be a
        // no-op that never panics (tracing + metrics macros degrade
        // gracefully to the no-op global recorder / dispatcher).
        let exporter = MetricsExporter::no_init(MetricsExporterConfig {
            otlp_endpoint: DEFAULT_OTLP_ENDPOINT.to_string(),
            enable_otlp: false,
            prometheus_port: None,
        });
        let summary = RunMetricsSummary::new(
            Uuid::new_v4(),
            1000,
            1000,
            2000,
            Some(0.01),
            Some(RunOutcome::Completed),
            Some(2000),
            3,
            Some(blazen_events::Modality::Llm),
        );
        exporter.export(&summary);
        // Also exercise the cost-absent + unknown-outcome + unknown-modality path.
        let bare = RunMetricsSummary::new(Uuid::new_v4(), 0, 0, 0, None, None, None, 0, None);
        exporter.export(&bare);
        // And a Custom modality to exercise the cardinality-safe collapse.
        let custom = RunMetricsSummary::new(
            Uuid::new_v4(),
            0,
            0,
            0,
            None,
            Some(RunOutcome::Completed),
            Some(1000),
            1,
            Some(blazen_events::Modality::Custom("my-modality".to_string())),
        );
        exporter.export(&custom);
    }

    #[test]
    fn outcome_labels_are_stable() {
        assert_eq!(outcome_label(RunOutcome::Completed), "completed");
        assert_eq!(outcome_label(RunOutcome::Failed), "failed");
        assert_eq!(outcome_label(RunOutcome::Cancelled), "cancelled");
        assert_eq!(outcome_label(RunOutcome::Aborted), "aborted");
    }

    #[test]
    fn modality_labels_are_stable_and_bounded() {
        use blazen_events::Modality;
        assert_eq!(modality_label(&Modality::Llm), "llm");
        assert_eq!(modality_label(&Modality::Embedding), "embedding");
        assert_eq!(modality_label(&Modality::ImageGen), "image_gen");
        assert_eq!(modality_label(&Modality::AudioTts), "audio_tts");
        assert_eq!(modality_label(&Modality::AudioStt), "audio_stt");
        assert_eq!(modality_label(&Modality::Video), "video");
        assert_eq!(modality_label(&Modality::ThreeD), "three_d");
        assert_eq!(
            modality_label(&Modality::BackgroundRemoval),
            "background_removal"
        );
        // Custom collapses to a constant — its payload must never reach the
        // Prometheus label (cardinality protection).
        assert_eq!(
            modality_label(&Modality::Custom("anything".into())),
            "custom"
        );
        assert_eq!(modality_label(&Modality::Custom(String::new())), "custom");
    }
}
