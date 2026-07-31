//! Pluggable usage-metrics store for the control plane.
//!
//! As `UsageEvent`s flow in from workers (relayed over the bidi
//! `WorkerSession` stream as `event_type = "blazen::UsageEvent"` frames),
//! the control plane records them against the originating run via a
//! [`MetricsStore`]. When a run reaches a terminal state the queue records
//! the [`RunOutcome`] plus the measured wall-clock, and downstream
//! consumers (HTTP `/runs/{id}/metrics`, the OTLP exporter, cost rollups)
//! read back a [`RunMetricsSummary`].
//!
//! The default implementation, [`MemoryMetricsStore`], is a
//! [`dashmap`]-backed in-process accumulator — the right choice for a
//! single-node control plane. The Valkey-backed implementation
//! ([`super::valkey_metrics_store::ValkeyMetricsStore`], behind the
//! `metrics-store-valkey` feature) shares the durable accumulation across
//! horizontally-scaled control-plane replicas.
//!
//! All fallible methods return [`crate::error::ControlPlaneError`] so call
//! sites can `?`-propagate alongside the rest of the server stack.

use std::collections::HashMap;
use std::fmt::Debug;

use async_trait::async_trait;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::ControlPlaneError;

/// A single provider-call usage record, recorded against a run.
///
/// This is the control-plane-internal shape of a `blazen-events`
/// `UsageEvent` after it crosses the `WorkerSession` boundary. It carries
/// exactly the fields the store needs to accumulate a
/// [`RunMetricsSummary`] and to feed the telemetry exporter — the full
/// modality-specific `UsageEvent` (image counts, audio seconds, …) is not
/// retained here; only token / latency / cost aggregates are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageEventMetric {
    /// The run this usage belongs to.
    pub run_id: Uuid,
    /// The provider that served the call (e.g. `"openai"`, `"anthropic"`).
    pub provider: String,
    /// The model identifier (e.g. `"gpt-4o-mini"`).
    pub model: String,
    /// The kind of provider call this usage record describes (LLM, image,
    /// audio, …). Carried through so terminal run metrics can be tagged by
    /// modality even though only token aggregates are retained.
    pub modality: blazen_events::Modality,
    /// Prompt / input tokens billed.
    pub prompt_tokens: u32,
    /// Completion / output tokens billed.
    pub completion_tokens: u32,
    /// Total tokens billed (typically `prompt + completion`).
    pub total_tokens: u32,
    /// Wall-clock latency of the provider call in milliseconds.
    pub latency_ms: u64,
    /// Cost in USD as reported (or computed) for this call, if known.
    pub cost_usd: Option<f64>,
    /// Milliseconds since the Unix epoch when the call completed.
    pub timestamp_ms: u64,
}

impl UsageEventMetric {
    /// Build a metric from a `blazen-events` [`UsageEvent`].
    ///
    /// Stamps `timestamp_ms` with the current wall-clock time (the
    /// `UsageEvent` itself carries only a relative `latency_ms`).
    #[must_use]
    pub fn from_usage_event(event: &blazen_events::UsageEvent) -> Self {
        Self {
            run_id: event.run_id,
            provider: event.provider.clone(),
            model: event.model.clone(),
            modality: event.modality.clone(),
            prompt_tokens: event.prompt_tokens,
            completion_tokens: event.completion_tokens,
            total_tokens: event.total_tokens,
            latency_ms: event.latency_ms,
            cost_usd: event.cost_usd,
            timestamp_ms: now_ms(),
        }
    }
}

/// Terminal disposition of a run, recorded via
/// [`MetricsStore::record_outcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunOutcome {
    /// The run finished successfully.
    Completed,
    /// The run finished with an error.
    Failed,
    /// The run was cancelled by an operator / submitter.
    Cancelled,
    /// The run was aborted by the control plane (e.g. orphaned after the
    /// owning worker session dropped).
    Aborted,
}

/// Aggregated view of a run's resource usage, returned by
/// [`MetricsStore::get_run_metrics`].
///
/// `tokens_per_second` is a derived field — it is computed from
/// `total_tokens` and `wall_clock_ms` at construction (see
/// [`RunMetricsSummary::new`]); it is not stored independently and is
/// recomputed whenever the summary is materialized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunMetricsSummary {
    /// The run these metrics describe.
    pub run_id: Uuid,
    /// Total prompt tokens summed across every provider call.
    pub prompt_tokens: u64,
    /// Total completion tokens summed across every provider call.
    pub completion_tokens: u64,
    /// Total tokens summed across every provider call.
    pub total_tokens: u64,
    /// Throughput: `total_tokens / (wall_clock_ms / 1000)`. `0.0` when the
    /// wall-clock is zero or not yet recorded.
    pub tokens_per_second: f64,
    /// Total cost in USD summed across every provider call that reported a
    /// cost. `None` when no call reported a cost.
    pub cost_usd: Option<f64>,
    /// Terminal disposition of the run, once known.
    pub outcome: Option<RunOutcome>,
    /// Measured end-to-end wall-clock of the run in milliseconds, recorded
    /// alongside the outcome. `None` until the run terminates.
    pub wall_clock_ms: Option<u64>,
    /// Number of provider calls recorded against the run.
    pub provider_calls: u64,
    /// The modality of the run's usage, taken from the first usage event
    /// recorded against it (first-seen wins). `None` until any usage is
    /// recorded. LLM runs carry `Some(Modality::Llm)`; non-LLM runs (image,
    /// audio, video, 3D, …) read `tokens_per_second = 0` but remain
    /// identifiable by this tag.
    pub modality: Option<blazen_events::Modality>,
}

impl RunMetricsSummary {
    /// Materialize a summary from raw accumulator fields, computing the
    /// derived `tokens_per_second`.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    pub fn new(
        run_id: Uuid,
        prompt_tokens: u64,
        completion_tokens: u64,
        total_tokens: u64,
        cost_usd: Option<f64>,
        outcome: Option<RunOutcome>,
        wall_clock_ms: Option<u64>,
        provider_calls: u64,
        modality: Option<blazen_events::Modality>,
    ) -> Self {
        let tokens_per_second = match wall_clock_ms {
            Some(ms) if ms > 0 => total_tokens as f64 / (ms as f64 / 1000.0),
            _ => 0.0,
        };
        Self {
            run_id,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            tokens_per_second,
            cost_usd,
            outcome,
            wall_clock_ms,
            provider_calls,
            modality,
        }
    }
}

/// Pluggable backend for run-scoped usage metrics.
///
/// Implementations must be cheap to clone (or wrapped in `Arc` by the
/// caller) and safe to share across the server's task graph. All three
/// methods are idempotent-friendly: recording the same usage twice
/// double-counts (the caller is expected to dedupe upstream), but recording
/// an outcome twice simply overwrites the prior outcome.
#[async_trait]
pub trait MetricsStore: Send + Sync + Debug {
    /// Record a single provider-call usage record against `run_id`.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError`] if the backing store rejects the write.
    async fn record_usage(
        &self,
        run_id: Uuid,
        usage: &UsageEventMetric,
    ) -> Result<(), ControlPlaneError>;

    /// Record the terminal [`RunOutcome`] and the measured end-to-end
    /// wall-clock (milliseconds) for `run_id`.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError`] if the backing store rejects the write.
    async fn record_outcome(
        &self,
        run_id: Uuid,
        outcome: RunOutcome,
        wall_clock_ms: u64,
    ) -> Result<(), ControlPlaneError>;

    /// Read back the aggregated [`RunMetricsSummary`] for `run_id`, or
    /// `None` if no usage or outcome has been recorded for it.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError`] if the backing store read fails.
    async fn get_run_metrics(
        &self,
        run_id: Uuid,
    ) -> Result<Option<RunMetricsSummary>, ControlPlaneError>;
}

/// Per-run accumulator held inside [`MemoryMetricsStore`].
#[derive(Debug, Default, Clone)]
struct RunAccumulator {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    cost_usd: Option<f64>,
    provider_calls: u64,
    outcome: Option<RunOutcome>,
    wall_clock_ms: Option<u64>,
    /// Modality of the first usage event seen for this run (first-seen wins).
    modality: Option<blazen_events::Modality>,
}

impl RunAccumulator {
    fn summary(&self, run_id: Uuid) -> RunMetricsSummary {
        RunMetricsSummary::new(
            run_id,
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens,
            self.cost_usd,
            self.outcome,
            self.wall_clock_ms,
            self.provider_calls,
            self.modality.clone(),
        )
    }
}

/// In-process, [`DashMap`]-backed [`MetricsStore`]. The default
/// implementation for a single-node control plane.
///
/// Cloning shares the underlying map (it is `Arc`-backed by `DashMap`), so
/// every clone observes the same accumulated metrics.
#[derive(Debug, Default, Clone)]
pub struct MemoryMetricsStore {
    runs: std::sync::Arc<DashMap<Uuid, RunAccumulator>>,
}

impl MemoryMetricsStore {
    /// Construct an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshot every run's current summary. Intended for admin / debug
    /// endpoints; not part of the [`MetricsStore`] trait.
    #[must_use]
    pub fn snapshot_all(&self) -> HashMap<Uuid, RunMetricsSummary> {
        self.runs
            .iter()
            .map(|entry| (*entry.key(), entry.value().summary(*entry.key())))
            .collect()
    }
}

#[async_trait]
impl MetricsStore for MemoryMetricsStore {
    async fn record_usage(
        &self,
        run_id: Uuid,
        usage: &UsageEventMetric,
    ) -> Result<(), ControlPlaneError> {
        let mut acc = self.runs.entry(run_id).or_default();
        acc.prompt_tokens += u64::from(usage.prompt_tokens);
        acc.completion_tokens += u64::from(usage.completion_tokens);
        acc.total_tokens += u64::from(usage.total_tokens);
        if let Some(cost) = usage.cost_usd {
            acc.cost_usd = Some(acc.cost_usd.unwrap_or(0.0) + cost);
        }
        acc.provider_calls += 1;
        if acc.modality.is_none() {
            acc.modality = Some(usage.modality.clone());
        }
        Ok(())
    }

    async fn record_outcome(
        &self,
        run_id: Uuid,
        outcome: RunOutcome,
        wall_clock_ms: u64,
    ) -> Result<(), ControlPlaneError> {
        let mut acc = self.runs.entry(run_id).or_default();
        acc.outcome = Some(outcome);
        acc.wall_clock_ms = Some(wall_clock_ms);
        Ok(())
    }

    async fn get_run_metrics(
        &self,
        run_id: Uuid,
    ) -> Result<Option<RunMetricsSummary>, ControlPlaneError> {
        Ok(self.runs.get(&run_id).map(|acc| acc.summary(run_id)))
    }
}

/// Milliseconds since the Unix epoch. Saturates to `0` if the system clock
/// is set before 1970 (it never is in practice).
#[must_use]
pub(crate) fn now_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(run_id: Uuid, prompt: u32, completion: u32, cost: Option<f64>) -> UsageEventMetric {
        UsageEventMetric {
            run_id,
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            modality: blazen_events::Modality::Llm,
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            latency_ms: 100,
            cost_usd: cost,
            timestamp_ms: now_ms(),
        }
    }

    #[tokio::test]
    async fn record_usage_accumulates_across_calls() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();

        store
            .record_usage(run_id, &usage(run_id, 100, 50, Some(0.001)))
            .await
            .unwrap();
        store
            .record_usage(run_id, &usage(run_id, 200, 80, Some(0.002)))
            .await
            .unwrap();

        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.prompt_tokens, 300);
        assert_eq!(summary.completion_tokens, 130);
        assert_eq!(summary.total_tokens, 430);
        assert_eq!(summary.provider_calls, 2);
        assert_eq!(summary.cost_usd, Some(0.003));
        // No outcome yet → no wall-clock → zero throughput.
        assert_eq!(summary.wall_clock_ms, None);
        assert!((summary.tokens_per_second - 0.0).abs() < f64::EPSILON);
        assert_eq!(summary.outcome, None);
    }

    #[tokio::test]
    async fn record_usage_tags_first_seen_modality() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();

        // First usage stamps the modality; a later differing modality does
        // not overwrite it (first-seen wins).
        let mut first = usage(run_id, 10, 10, None);
        first.modality = blazen_events::Modality::ImageGen;
        store.record_usage(run_id, &first).await.unwrap();

        let mut second = usage(run_id, 20, 20, None);
        second.modality = blazen_events::Modality::Llm;
        store.record_usage(run_id, &second).await.unwrap();

        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.modality, Some(blazen_events::Modality::ImageGen));
    }

    #[tokio::test]
    async fn record_outcome_sets_wall_clock_and_throughput() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();

        store
            .record_usage(run_id, &usage(run_id, 1000, 1000, Some(0.05)))
            .await
            .unwrap();
        // 2000 total tokens over 2000 ms = 1000 tok/s.
        store
            .record_outcome(run_id, RunOutcome::Completed, 2000)
            .await
            .unwrap();

        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.total_tokens, 2000);
        assert_eq!(summary.wall_clock_ms, Some(2000));
        assert_eq!(summary.outcome, Some(RunOutcome::Completed));
        assert!((summary.tokens_per_second - 1000.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn outcome_before_usage_is_ok() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();

        store
            .record_outcome(run_id, RunOutcome::Failed, 500)
            .await
            .unwrap();
        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.outcome, Some(RunOutcome::Failed));
        assert_eq!(summary.total_tokens, 0);
        assert_eq!(summary.provider_calls, 0);
        assert!((summary.tokens_per_second - 0.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn record_outcome_overwrites() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();

        store
            .record_outcome(run_id, RunOutcome::Completed, 1000)
            .await
            .unwrap();
        store
            .record_outcome(run_id, RunOutcome::Aborted, 1500)
            .await
            .unwrap();

        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.outcome, Some(RunOutcome::Aborted));
        assert_eq!(summary.wall_clock_ms, Some(1500));
    }

    #[tokio::test]
    async fn unknown_run_returns_none() {
        let store = MemoryMetricsStore::new();
        assert!(
            store
                .get_run_metrics(Uuid::new_v4())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn cost_none_when_no_call_reports_cost() {
        let store = MemoryMetricsStore::new();
        let run_id = Uuid::new_v4();
        store
            .record_usage(run_id, &usage(run_id, 10, 10, None))
            .await
            .unwrap();
        let summary = store.get_run_metrics(run_id).await.unwrap().unwrap();
        assert_eq!(summary.cost_usd, None);
    }

    #[tokio::test]
    async fn snapshot_all_returns_every_run() {
        let store = MemoryMetricsStore::new();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        store.record_usage(a, &usage(a, 1, 1, None)).await.unwrap();
        store.record_usage(b, &usage(b, 2, 2, None)).await.unwrap();
        let all = store.snapshot_all();
        assert_eq!(all.len(), 2);
        assert!(all.contains_key(&a));
        assert!(all.contains_key(&b));
    }

    #[test]
    fn summary_tokens_per_second_zero_wall_clock() {
        let s = RunMetricsSummary::new(Uuid::new_v4(), 10, 10, 20, None, None, Some(0), 1, None);
        assert!((s.tokens_per_second - 0.0).abs() < f64::EPSILON);
    }

    /// `MetricsStore` must be object-safe so the server can hold an
    /// `Arc<dyn MetricsStore>`.
    #[test]
    fn metrics_store_is_object_safe() {
        let _: std::sync::Arc<dyn MetricsStore> = std::sync::Arc::new(MemoryMetricsStore::new());
    }
}
