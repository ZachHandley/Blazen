//! Control-plane telemetry: push run metrics out to OTLP + Prometheus.
//!
//! The control plane accumulates per-run usage into a
//! [`crate::server::metrics_store::MetricsStore`]. When a run terminates and
//! its [`RunMetricsSummary`](crate::server::metrics_store::RunMetricsSummary)
//! is materialized, the [`MetricsExporter`] in this module fans that summary
//! out to two sinks:
//!
//! 1. **OTLP** — a `run.metrics` span carrying token / cost / throughput /
//!    outcome attributes (under both raw `blazen.*` keys and the
//!    `gen_ai.*` / `OpenInference` aliases eval backends expect) is emitted
//!    via [`tracing`]. The span is exported by the OTLP layer that
//!    [`MetricsExporter::init`] installs once via `blazen_telemetry::init_otlp`
//!    against the `ZLogging` collector (overridable with `BLAZEN_OTLP_ENDPOINT`).
//! 2. **Prometheus** — duration / token histograms and an outcome counter
//!    are recorded into the global `metrics` recorder, scrapeable from the
//!    `/metrics` endpoint that `blazen_telemetry::init_prometheus` exposes.
//!
//! The exporter holds no background poll loop: it reacts synchronously when
//! [`MetricsExporter::export`] is called from the metrics-store wiring on
//! `record_outcome`.

mod otlp;

pub use otlp::{DEFAULT_OTLP_ENDPOINT, MetricsExporter, MetricsExporterConfig, OTLP_ENDPOINT_ENV};
