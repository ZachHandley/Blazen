//! Valkey-backed [`MetricsStore`].
//!
//! Mirrors the connection / error conventions of
//! [`super::valkey_store::ValkeyAssignmentStore`]: a shared, cheaply
//! cloneable [`redis::aio::ConnectionManager`] multiplexed over a single
//! reconnecting connection, with every `redis` error funnelled through a
//! [`ControlPlaneError::Transport`] mapper.
//!
//! Each run accumulates into one Redis hash under the
//! `blazen:cp:metrics:{run_id}` key. Token / call / cost counters are bumped
//! atomically with `HINCRBY` / `HINCRBYFLOAT` so concurrent
//! [`MetricsStore::record_usage`] calls from multiple control-plane replicas
//! compose correctly without a read-modify-write race. The terminal outcome
//! and wall-clock are written with `HSET`.
//!
//! | Hash field | Type | Operation |
//! |------------|------|-----------|
//! | `prompt_tokens` | int | `HINCRBY` |
//! | `completion_tokens` | int | `HINCRBY` |
//! | `total_tokens` | int | `HINCRBY` |
//! | `provider_calls` | int | `HINCRBY` |
//! | `cost_usd` | float | `HINCRBYFLOAT` (only when the call reported a cost) |
//! | `has_cost` | int (0/1) | `HSET` (tracks whether any call reported a cost) |
//! | `outcome` | string | `HSET` (`completed`/`failed`/`cancelled`/`aborted`) |
//! | `wall_clock_ms` | int | `HSET` |
//! | `modality` | string | `HSETNX` (serde-JSON of the first-seen `Modality`; set-if-absent = first-seen wins, race-free) |
//!
//! `tokens_per_second` is never stored — it is recomputed by
//! [`RunMetricsSummary::new`] when the hash is read back.

use std::time::Duration;

use async_trait::async_trait;
use redis::AsyncCommands;
use uuid::Uuid;

use crate::error::ControlPlaneError;

use super::metrics_store::{MetricsStore, RunMetricsSummary, RunOutcome, UsageEventMetric};

/// Key prefix for per-run metrics hashes. Shares the `blazen:cp:` namespace
/// used by [`super::valkey_store::ValkeyAssignmentStore`].
const PREFIX: &str = "blazen:cp:metrics:";

/// Default TTL applied to a run's metrics hash once a terminal outcome is
/// recorded, so completed-run metrics self-evict. One day — long enough for
/// cost rollups and dashboards to read them back, short enough not to leak
/// the keyspace. Override via [`ValkeyMetricsStore::with_terminal_ttl`].
const DEFAULT_TERMINAL_TTL: Duration = Duration::from_hours(24);

const F_PROMPT: &str = "prompt_tokens";
const F_COMPLETION: &str = "completion_tokens";
const F_TOTAL: &str = "total_tokens";
const F_CALLS: &str = "provider_calls";
const F_COST: &str = "cost_usd";
const F_HAS_COST: &str = "has_cost";
const F_OUTCOME: &str = "outcome";
const F_WALL_CLOCK: &str = "wall_clock_ms";
const F_MODALITY: &str = "modality";

/// Map a [`redis::RedisError`] into the project's transport variant.
/// Matches the helper in [`super::valkey_store`] so the `redis` type never
/// leaks into the public error surface.
fn redis_err(stage: &'static str, err: &redis::RedisError) -> ControlPlaneError {
    ControlPlaneError::Transport(format!("valkey {stage}: {err}"))
}

fn outcome_to_str(outcome: RunOutcome) -> &'static str {
    match outcome {
        RunOutcome::Completed => "completed",
        RunOutcome::Failed => "failed",
        RunOutcome::Cancelled => "cancelled",
        RunOutcome::Aborted => "aborted",
    }
}

fn outcome_from_str(raw: &str) -> Option<RunOutcome> {
    match raw {
        "completed" => Some(RunOutcome::Completed),
        "failed" => Some(RunOutcome::Failed),
        "cancelled" => Some(RunOutcome::Cancelled),
        "aborted" => Some(RunOutcome::Aborted),
        _ => None,
    }
}

/// Serialize a [`blazen_events::Modality`] to its stored hash-field string.
/// Uses serde-JSON so the `Custom(String)` payload round-trips intact (the
/// public `/runs/{id}/metrics` read sees the real modality; only the
/// Prometheus/OTLP label collapses `Custom` to `"custom"`). Serialization of
/// this small enum never fails; the fallback keeps the call site infallible.
fn modality_to_str(modality: &blazen_events::Modality) -> String {
    serde_json::to_string(modality).unwrap_or_else(|_| "\"Llm\"".to_string())
}

/// Parse a stored modality hash-field string back into a
/// [`blazen_events::Modality`]. Returns `None` for a missing / malformed
/// field so an old run recorded before this field existed reads back as
/// `modality: None`.
fn modality_from_str(raw: &str) -> Option<blazen_events::Modality> {
    serde_json::from_str(raw).ok()
}

/// [`MetricsStore`] implementation backed by Valkey / Redis.
///
/// Cloning is cheap: the underlying [`redis::aio::ConnectionManager`]
/// multiplexes a single connection and reconnects automatically on drop.
#[derive(Clone, Debug)]
pub struct ValkeyMetricsStore {
    conn: redis::aio::ConnectionManager,
    /// TTL applied to a run's hash when a terminal outcome is recorded.
    /// `None` keeps metrics until explicitly deleted.
    terminal_ttl: Option<Duration>,
}

impl ValkeyMetricsStore {
    /// Open a fresh [`redis::aio::ConnectionManager`] against `url` (form
    /// `redis://host:port/db` or `rediss://...`). Applies the default
    /// one-day terminal TTL; use [`ValkeyMetricsStore::with_terminal_ttl`]
    /// to override.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError::Transport`] on any connect or handshake
    /// failure.
    pub async fn new(url: &str) -> Result<Self, ControlPlaneError> {
        Self::with_terminal_ttl(url, Some(DEFAULT_TERMINAL_TTL)).await
    }

    /// Open with an explicit terminal TTL. Pass `None` to keep completed-run
    /// metrics until they are explicitly deleted.
    ///
    /// # Errors
    /// Returns [`ControlPlaneError::Transport`] on any connect or handshake
    /// failure.
    pub async fn with_terminal_ttl(
        url: &str,
        terminal_ttl: Option<Duration>,
    ) -> Result<Self, ControlPlaneError> {
        let client = redis::Client::open(url).map_err(|e| redis_err("open", &e))?;
        let conn = redis::aio::ConnectionManager::new(client)
            .await
            .map_err(|e| redis_err("connect", &e))?;
        Ok(Self { conn, terminal_ttl })
    }

    fn key(run_id: Uuid) -> String {
        format!("{PREFIX}{run_id}")
    }
}

#[async_trait]
impl MetricsStore for ValkeyMetricsStore {
    async fn record_usage(
        &self,
        run_id: Uuid,
        usage: &UsageEventMetric,
    ) -> Result<(), ControlPlaneError> {
        let mut conn = self.conn.clone();
        let key = Self::key(run_id);

        let _p: i64 = conn
            .hincr(&key, F_PROMPT, i64::from(usage.prompt_tokens))
            .await
            .map_err(|e| redis_err("hincrby prompt", &e))?;
        let _c: i64 = conn
            .hincr(&key, F_COMPLETION, i64::from(usage.completion_tokens))
            .await
            .map_err(|e| redis_err("hincrby completion", &e))?;
        let _t: i64 = conn
            .hincr(&key, F_TOTAL, i64::from(usage.total_tokens))
            .await
            .map_err(|e| redis_err("hincrby total", &e))?;
        let _n: i64 = conn
            .hincr(&key, F_CALLS, 1_i64)
            .await
            .map_err(|e| redis_err("hincrby calls", &e))?;

        // First-seen modality wins, race-free: HSETNX sets the field only if
        // it is absent, so concurrent replicas never clobber each other.
        let _set: bool = conn
            .hset_nx(&key, F_MODALITY, modality_to_str(&usage.modality))
            .await
            .map_err(|e| redis_err("hsetnx modality", &e))?;

        if let Some(cost) = usage.cost_usd {
            let _cost: f64 = conn
                .hincr(&key, F_COST, cost)
                .await
                .map_err(|e| redis_err("hincrbyfloat cost", &e))?;
            let () = conn
                .hset(&key, F_HAS_COST, 1_i64)
                .await
                .map_err(|e| redis_err("hset has_cost", &e))?;
        }
        Ok(())
    }

    async fn record_outcome(
        &self,
        run_id: Uuid,
        outcome: RunOutcome,
        wall_clock_ms: u64,
    ) -> Result<(), ControlPlaneError> {
        let mut conn = self.conn.clone();
        let key = Self::key(run_id);

        let () = conn
            .hset(&key, F_OUTCOME, outcome_to_str(outcome))
            .await
            .map_err(|e| redis_err("hset outcome", &e))?;
        let () = conn
            .hset(&key, F_WALL_CLOCK, wall_clock_ms)
            .await
            .map_err(|e| redis_err("hset wall_clock", &e))?;

        if let Some(ttl) = self.terminal_ttl {
            let secs = ttl.as_secs().max(1);
            let _set: bool = conn
                .expire(&key, i64::try_from(secs).unwrap_or(i64::MAX))
                .await
                .map_err(|e| redis_err("expire metrics", &e))?;
        }
        Ok(())
    }

    async fn get_run_metrics(
        &self,
        run_id: Uuid,
    ) -> Result<Option<RunMetricsSummary>, ControlPlaneError> {
        let mut conn = self.conn.clone();
        let key = Self::key(run_id);

        let fields: std::collections::HashMap<String, String> = conn
            .hgetall(&key)
            .await
            .map_err(|e| redis_err("hgetall metrics", &e))?;
        if fields.is_empty() {
            return Ok(None);
        }

        let get_u64 = |name: &str| fields.get(name).and_then(|v| v.parse::<u64>().ok());

        let prompt_tokens = get_u64(F_PROMPT).unwrap_or(0);
        let completion_tokens = get_u64(F_COMPLETION).unwrap_or(0);
        let total_tokens = get_u64(F_TOTAL).unwrap_or(0);
        let provider_calls = get_u64(F_CALLS).unwrap_or(0);
        let wall_clock_ms = get_u64(F_WALL_CLOCK);
        let outcome = fields.get(F_OUTCOME).and_then(|s| outcome_from_str(s));
        let modality = fields.get(F_MODALITY).and_then(|s| modality_from_str(s));
        let cost_usd = if fields.get(F_HAS_COST).is_some_and(|v| v == "1") {
            fields.get(F_COST).and_then(|v| v.parse::<f64>().ok())
        } else {
            None
        };

        Ok(Some(RunMetricsSummary::new(
            run_id,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost_usd,
            outcome,
            wall_clock_ms,
            provider_calls,
            modality,
        )))
    }
}

#[cfg(test)]
mod tests {
    //! Round-trip tests against a real Valkey / Redis instance.
    //!
    //! These **compile** unconditionally (so workspace `clippy --tests`
    //! covers them) but **skip at runtime** unless `BLAZEN_TEST_VALKEY_URL`
    //! is set. To exercise locally:
    //!
    //! ```bash
    //! docker run --rm -p 6379:6379 -d valkey/valkey:latest
    //! BLAZEN_TEST_VALKEY_URL=redis://127.0.0.1:6379/ \
    //!   cargo nextest run -p blazen-controlplane \
    //!   --features valkey-store,metrics-store-valkey --lib
    //! ```

    use super::*;

    use crate::server::metrics_store::now_ms;

    fn valkey_url() -> Option<String> {
        match std::env::var("BLAZEN_TEST_VALKEY_URL") {
            Ok(url) if !url.is_empty() => Some(url),
            _ => {
                eprintln!(
                    "skipping valkey_metrics_store test: set BLAZEN_TEST_VALKEY_URL=redis://… to run"
                );
                None
            }
        }
    }

    async fn fresh_store() -> Option<ValkeyMetricsStore> {
        let url = valkey_url()?;
        Some(
            ValkeyMetricsStore::new(&url)
                .await
                .expect("connect to valkey"),
        )
    }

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

    #[test]
    fn modality_serde_round_trips_including_custom() {
        use blazen_events::Modality;
        for m in [
            Modality::Llm,
            Modality::Embedding,
            Modality::ImageGen,
            Modality::Video,
            Modality::ThreeD,
            Modality::Custom("my-modality".to_string()),
        ] {
            let s = modality_to_str(&m);
            assert_eq!(modality_from_str(&s), Some(m));
        }
        // A field written before this migration (or corrupt) reads back None.
        assert_eq!(modality_from_str("not json"), None);
    }

    #[tokio::test]
    async fn usage_accumulates_and_outcome_round_trips() {
        let Some(store) = fresh_store().await else {
            return;
        };
        let run_id = Uuid::new_v4();

        store
            .record_usage(run_id, &usage(run_id, 100, 50, Some(0.001)))
            .await
            .expect("record 1");
        store
            .record_usage(run_id, &usage(run_id, 900, 950, Some(0.004)))
            .await
            .expect("record 2");
        store
            .record_outcome(run_id, RunOutcome::Completed, 2000)
            .await
            .expect("record outcome");

        let summary = store
            .get_run_metrics(run_id)
            .await
            .expect("get")
            .expect("Some");
        assert_eq!(summary.prompt_tokens, 1000);
        assert_eq!(summary.completion_tokens, 1000);
        assert_eq!(summary.total_tokens, 2000);
        assert_eq!(summary.provider_calls, 2);
        assert_eq!(summary.outcome, Some(RunOutcome::Completed));
        assert_eq!(summary.wall_clock_ms, Some(2000));
        assert_eq!(summary.modality, Some(blazen_events::Modality::Llm));
        assert!((summary.tokens_per_second - 1000.0).abs() < 1e-6);
        let cost = summary.cost_usd.expect("cost present");
        assert!((cost - 0.005).abs() < 1e-9, "cost was {cost}");

        // Clean up.
        let mut conn = store.conn.clone();
        let _: i64 = conn.del(ValkeyMetricsStore::key(run_id)).await.unwrap();
    }

    #[tokio::test]
    async fn unknown_run_returns_none() {
        let Some(store) = fresh_store().await else {
            return;
        };
        let missing = store
            .get_run_metrics(Uuid::new_v4())
            .await
            .expect("get missing");
        assert!(missing.is_none());
    }

    #[tokio::test]
    async fn no_cost_reported_yields_none() {
        let Some(store) = fresh_store().await else {
            return;
        };
        let run_id = Uuid::new_v4();
        store
            .record_usage(run_id, &usage(run_id, 10, 10, None))
            .await
            .expect("record");
        let summary = store
            .get_run_metrics(run_id)
            .await
            .expect("get")
            .expect("Some");
        assert_eq!(summary.cost_usd, None);

        let mut conn = store.conn.clone();
        let _: i64 = conn.del(ValkeyMetricsStore::key(run_id)).await.unwrap();
    }
}
