//! Core event loop that drives workflow execution.
//!
//! This module contains the runtime loop that receives events, routes them to
//! registered step handlers, and manages pause/resume, checkpointing, and
//! telemetry history.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use blazen_events::{
    AnyEvent, DynamicEvent, Event, EventEnvelope, InputRequestEvent, ProgressEvent, ProgressKind,
    StopEvent,
};
use chrono::Utc;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::runtime::{Instant, JoinSet};

use tracing::Instrument;

use crate::builder::InputHandlerFn;
use crate::context::Context;
use crate::error::WorkflowError;
use crate::handler::WorkflowControl;
use crate::session_ref::{
    RefLifetime, SERIALIZED_SESSION_REFS_META_KEY, SessionPausePolicy, SessionRefRegistry,
};
use crate::snapshot::{SNAPSHOT_VERSION, WorkflowSnapshot};
use crate::step::{
    JoinStrategy, ParallelSubWorkflowsStep, StepKind, StepOutput, StepRegistration,
    SubPipelineStep, SubWorkflowStep,
};

// ---------------------------------------------------------------------------
// Checkpoint configuration (persist feature)
// ---------------------------------------------------------------------------

/// Internal configuration for the checkpoint system, passed from the builder
/// to the event loop.
#[cfg(feature = "persist")]
pub(crate) struct CheckpointConfig {
    pub(crate) store: Option<Arc<dyn blazen_persist::CheckpointStore>>,
    pub(crate) after_step: bool,
}

/// Save a checkpoint of the current workflow state to the configured store.
///
/// This is a best-effort operation: errors are logged but do not propagate.
#[cfg(feature = "persist")]
async fn save_checkpoint(
    store: &dyn blazen_persist::CheckpointStore,
    ctx: &Context,
    workflow_name: &str,
    run_id: Uuid,
    #[cfg(feature = "telemetry")] history_buffer: &[blazen_telemetry::HistoryEvent],
) {
    let context_state = ctx.snapshot_state().await;
    let collected_events = ctx.snapshot_collected().await;
    let metadata = ctx.snapshot_metadata().await;

    #[cfg(feature = "telemetry")]
    let history = history_buffer.to_vec();

    let snapshot = WorkflowSnapshot {
        version: SNAPSHOT_VERSION,
        workflow_name: workflow_name.to_owned(),
        run_id,
        timestamp: Utc::now(),
        context_state,
        collected_events,
        // Auto-checkpoints capture an empty pending-events queue: the mpsc
        // mailbox is owned by the loop and cannot be peeked non-destructively,
        // and dispatch is spawn-not-await (handlers run in a JoinSet) so this
        // checkpoint fires AHEAD of the handler that emits the next event.
        // Re-drive a run resumed from such a checkpoint by supplying a
        // re-entry event to `Workflow::resume_from_with_entry` (see A3).
        pending_events: Vec::new(),
        metadata,
        #[cfg(feature = "telemetry")]
        history,
    };

    let checkpoint: blazen_persist::WorkflowCheckpoint = snapshot.into();
    if let Err(e) = store.save(&checkpoint).await {
        tracing::warn!(
            run_id = %run_id,
            error = %e,
            "auto-checkpoint failed (best-effort)"
        );
    } else {
        tracing::debug!(run_id = %run_id, "auto-checkpoint saved");
    }
}

// ---------------------------------------------------------------------------
// Live (persistent / always-on) configuration
// ---------------------------------------------------------------------------

/// A parsed cron schedule plus the timezone its fields are evaluated in.
///
/// Held behind an `Option` on [`LiveConfig`]. `croner::Cron` derives
/// `Clone + Debug` (verified against croner 3.0.1 source: `Cron` is
/// `#[derive(Debug, Clone, PartialEq, PartialOrd, Hash)]`) and
/// `chrono_tz::Tz` is `Clone + Copy + Debug`, so this struct derives both —
/// no `Arc` wrapping is required for `LiveConfig`'s `Clone`/`Debug`.
#[derive(Clone, Debug)]
pub(crate) struct TickCron {
    /// Parsed cron expression used to compute the next occurrence.
    pub schedule: croner::Cron,
    /// Timezone the cron fields are evaluated against.
    pub tz: chrono_tz::Tz,
}

/// Configuration for persistent / always-on ("live") workflows.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveConfig {
    /// Drop+warn on events with no registered handler instead of terminating with `NoHandler`.
    pub lenient_routing: bool,
    /// Cap on retained in-memory history events (ring-trim) for unbounded runs.
    pub max_history: Option<usize>,
    /// Shut the loop down after this much wall-time with no event processed.
    pub idle_timeout: Option<std::time::Duration>,
    /// Abort the run once accumulated LLM cost (USD) exceeds this ceiling.
    /// Checked between processed events (soft cap).
    pub cost_budget_usd: Option<f64>,
    /// Self-emit a [`blazen_events::TickEvent`] (`source: "interval"`) every
    /// fixed wall-clock interval.
    pub tick_interval: Option<std::time::Duration>,
    /// Self-emit a [`blazen_events::TickEvent`] (`source: "cron"`) on a cron
    /// schedule evaluated in the configured timezone. Boxed because
    /// `croner::Cron` is large (~hundreds of bytes of parsed schedule); keeping
    /// it inline would bloat every `Workflow`/`LiveConfig` embedder.
    pub tick_cron: Option<Box<TickCron>>,
}

/// "Now" as epoch milliseconds, sourced from the injected [`blazen_llm::Clock`]
/// when present (so deterministic/test clocks drive tick timing) and otherwise
/// from the system wall clock.
fn tick_now_ms(tick_clock: Option<&std::sync::Arc<dyn blazen_llm::Clock>>) -> i64 {
    tick_clock.map_or_else(|| Utc::now().timestamp_millis(), |c| c.now_epoch_ms())
}

/// Compute the [`Duration`] to sleep until the soonest configured tick fires.
///
/// Considers the interval source (`last_tick + interval`) and the cron source
/// (the next occurrence strictly after "now" in the cron's timezone) and
/// returns the nearer of the two. Returns `None` when neither source is
/// configured — the caller disables the tick arm in that case.
fn next_tick_sleep(
    live: &LiveConfig,
    last_tick: Instant,
    tick_clock: Option<&std::sync::Arc<dyn blazen_llm::Clock>>,
) -> Option<Duration> {
    let mut soonest: Option<Duration> = None;

    // Interval source: due at `last_tick + interval`, relative to a monotonic
    // `Instant`, so it is immune to wall-clock jumps.
    if let Some(interval) = live.tick_interval {
        let due = interval.saturating_sub(last_tick.elapsed());
        soonest = Some(due);
    }

    // Cron source: compute the next occurrence strictly after "now" (in the
    // cron timezone), then convert the gap to a Duration-from-now. Uses the
    // injected clock's epoch-ms so the cron and interval sources share one
    // notion of "now".
    if let Some(tick_cron) = &live.tick_cron {
        let now_ms = tick_now_ms(tick_clock);
        let now_in_tz: chrono::DateTime<chrono_tz::Tz> =
            chrono::DateTime::<Utc>::from_timestamp_millis(now_ms)
                .unwrap_or_else(Utc::now)
                .with_timezone(&tick_cron.tz);
        if let Ok(next) = tick_cron.schedule.find_next_occurrence(&now_in_tz, false) {
            let delta_ms = next.timestamp_millis() - now_ms;
            // Clamp negatives to zero (fire immediately) in the rare case the
            // computed occurrence is not strictly in the future.
            let cron_due = Duration::from_millis(u64::try_from(delta_ms.max(0)).unwrap_or(0));
            soonest = Some(match soonest {
                Some(existing) => existing.min(cron_due),
                None => cron_due,
            });
        }
    }

    soonest
}

// ---------------------------------------------------------------------------
// Event loop
// ---------------------------------------------------------------------------

/// Core event loop that drives workflow execution.
///
/// Runs in a spawned task. Receives events from the channel, routes them to
/// matching step handlers, and injects step outputs back into the channel.
/// Terminates when a [`StopEvent`] arrives, the timeout elapses, or a pause
/// signal is received.
///
/// This wrapper ensures that a `"blazen::StreamEnd"` sentinel is always sent
/// through the broadcast stream when the event loop exits, regardless of the
/// exit path. This allows stream consumers to detect completion.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) async fn event_loop(
    event_rx: mpsc::UnboundedReceiver<EventEnvelope>,
    event_tx: mpsc::UnboundedSender<EventEnvelope>,
    registry: HashMap<String, Vec<StepKind>>,
    ctx: Context,
    result_tx: oneshot::Sender<Result<Box<dyn AnyEvent>, WorkflowError>>,
    timeout: Option<Duration>,
    control_rx: mpsc::UnboundedReceiver<WorkflowControl>,
    workflow_name: String,
    run_id: Uuid,
    input_handler: Option<InputHandlerFn>,
    auto_publish_events: bool,
    live: LiveConfig,
    #[cfg(feature = "persist")] checkpoint_config: CheckpointConfig,
    #[cfg(feature = "telemetry")] history_tx: Option<
        mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
    tick_clock: Option<std::sync::Arc<dyn blazen_llm::Clock>>,
) {
    let stream_ctx = ctx.clone();
    let span = tracing::info_span!(
        "workflow.run",
        workflow_name = %workflow_name,
        run_id = %run_id,
    );
    event_loop_inner(
        event_rx,
        event_tx,
        registry,
        ctx,
        result_tx,
        timeout,
        control_rx,
        workflow_name,
        run_id,
        input_handler,
        auto_publish_events,
        live,
        #[cfg(feature = "persist")]
        checkpoint_config,
        #[cfg(feature = "telemetry")]
        history_tx,
        tick_clock,
    )
    .instrument(span)
    .await;
    stream_ctx.signal_stream_end().await;
}

/// Record a telemetry history event: send it through the channel for external
/// consumers AND push a clone into the local buffer so snapshots capture the
/// full history without draining the channel.
#[cfg(feature = "telemetry")]
fn emit_history(
    tx: Option<&mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>>,
    buffer: &mut Vec<blazen_telemetry::HistoryEvent>,
    max_history: Option<usize>,
    event: blazen_telemetry::HistoryEvent,
) {
    if let Some(tx) = tx {
        let _ = tx.send(event.clone());
    }
    buffer.push(event);

    // Live-mode ring-trim: bound the in-memory history buffer so an
    // always-on run does not grow it without limit. Drain the oldest
    // overflow once the buffer exceeds the configured cap.
    if let Some(cap) = max_history
        && buffer.len() > cap
    {
        let overflow = buffer.len() - cap;
        buffer.drain(0..overflow);
    }
}

/// Inner event loop implementation. See [`event_loop`] for the public wrapper
/// that guarantees stream-end signaling.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn event_loop_inner(
    mut event_rx: mpsc::UnboundedReceiver<EventEnvelope>,
    event_tx: mpsc::UnboundedSender<EventEnvelope>,
    registry: HashMap<String, Vec<StepKind>>,
    ctx: Context,
    result_tx: oneshot::Sender<Result<Box<dyn AnyEvent>, WorkflowError>>,
    timeout: Option<Duration>,
    mut control_rx: mpsc::UnboundedReceiver<WorkflowControl>,
    workflow_name: String,
    run_id: Uuid,
    input_handler: Option<InputHandlerFn>,
    auto_publish_events: bool,
    live: LiveConfig,
    #[cfg(feature = "persist")] checkpoint_config: CheckpointConfig,
    #[cfg(feature = "telemetry")] history_tx: Option<
        mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
    tick_clock: Option<std::sync::Arc<dyn blazen_llm::Clock>>,
) {
    let start = Instant::now();

    // Wall-clock marker for the idle-timeout safeguard. Updated to "now"
    // every time an event is actually processed; the idle arm fires when
    // `live.idle_timeout` elapses with no intervening activity.
    let mut last_activity = Instant::now();

    // Local buffer that mirrors every history event sent through `history_tx`.
    // `build_snapshot_in_place` clones this buffer into the snapshot so callers
    // get the full history without draining the channel.
    #[cfg(feature = "telemetry")]
    let mut history_buffer: Vec<blazen_telemetry::HistoryEvent> = Vec::new();

    // Emit WorkflowStarted history event.
    #[cfg(feature = "telemetry")]
    emit_history(
        history_tx.as_ref(),
        &mut history_buffer,
        live.max_history,
        blazen_telemetry::HistoryEvent {
            timestamp: Utc::now(),
            sequence: 0,
            kind: blazen_telemetry::HistoryEventKind::WorkflowStarted {
                input: serde_json::json!({}),
            },
        },
    );

    // Channel for step errors -- steps run in spawned tasks and report
    // failures back here so the event loop can terminate.
    let (error_tx, mut error_rx) = mpsc::unbounded_channel::<WorkflowError>();

    // Track in-flight step tasks so we can wait for them during pause.
    let mut in_flight: JoinSet<()> = JoinSet::new();

    // Counter for in-flight tasks (used for logging/diagnostics).
    let in_flight_count = Arc::new(AtomicUsize::new(0));

    // Cumulative count of steps that have completed successfully so far.
    // Used as the `current` field on the typed `ProgressEvent { kind:
    // ProgressKind::Workflow }` emitted after each step completion when
    // `auto_publish_events` is enabled. Total is unknown for dynamic
    // event-driven workflows, so the emitted progress always carries
    // `total: None` and `percent: None`.
    let completed_steps = Arc::new(AtomicU32::new(0));

    // When `true`, the event dispatch arm is disabled so the loop only
    // listens for control commands (pause/resume/snapshot/abort/input).
    let mut parked = false;

    // ---- Interval/cron tick state ---------------------------------------
    // Monotonic tick counter carried on every self-emitted `TickEvent`.
    let mut tick_seq: u64 = 0;
    // Wall-clock marker for the interval tick. The next interval tick is due
    // at `last_tick + interval`. Tracked off the timer (not off dispatch) so a
    // long pause queues at most one tick per wake rather than a catch-up burst.
    let mut last_tick = Instant::now();
    // Whether either tick source is configured; when neither is set the tick
    // arm is fully disabled (its `if` guard is false).
    let tick_enabled = live.tick_interval.is_some() || live.tick_cron.is_some();

    // Helper closure for auto-publishing lifecycle events to the broadcast stream.
    let publish_lifecycle = |ctx: &Context,
                             kind: &str,
                             step_name: Option<&str>,
                             event_type_str: Option<&str>,
                             duration_ms: Option<u64>,
                             error: Option<&str>| {
        let ctx = ctx.clone();
        let kind = kind.to_owned();
        let step_name = step_name.map(ToOwned::to_owned);
        let event_type_str = event_type_str.map(ToOwned::to_owned);
        let error = error.map(ToOwned::to_owned);
        async move {
            let mut data = serde_json::Map::new();
            data.insert("kind".into(), serde_json::Value::String(kind));
            if let Some(s) = step_name {
                data.insert("step_name".into(), serde_json::Value::String(s));
            }
            if let Some(e) = event_type_str {
                data.insert("event_type".into(), serde_json::Value::String(e));
            }
            if let Some(d) = duration_ms {
                data.insert("duration_ms".into(), serde_json::Value::Number(d.into()));
            }
            if let Some(e) = error {
                data.insert("error".into(), serde_json::Value::String(e));
            }
            ctx.write_event_to_stream(DynamicEvent::from_json(
                "blazen::lifecycle",
                serde_json::Value::Object(data),
            ))
            .await;
        }
    };

    loop {
        // Calculate remaining time for timeout.
        let recv_result = if let Some(timeout_dur) = timeout {
            let remaining = timeout_dur.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                #[cfg(feature = "telemetry")]
                emit_history(
                    history_tx.as_ref(),
                    &mut history_buffer,
                    live.max_history,
                    blazen_telemetry::HistoryEvent {
                        timestamp: Utc::now(),
                        sequence: 0,
                        kind: blazen_telemetry::HistoryEventKind::WorkflowTimedOut {
                            elapsed_ms: u64::try_from(start.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                        },
                    },
                );
                let _ = result_tx.send(Err(WorkflowError::Timeout {
                    elapsed: start.elapsed(),
                }));
                return;
            }
            // Select between event channel, error channel, timeout, and control.
            // Control is checked last (lowest priority) so the loop processes
            // all ready events/errors before honouring a control command.
            tokio::select! {
                biased;

                err = error_rx.recv() => {
                    if let Some(workflow_err) = err {
                        #[cfg(feature = "telemetry")]
                        emit_history(
                            history_tx.as_ref(),
                            &mut history_buffer,
                            live.max_history,
                            blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::WorkflowFailed {
                                    error: workflow_err.to_string(),
                                    duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                                },
                            },
                        );
                        let _ = result_tx.send(Err(workflow_err));
                        return;
                    }
                    continue;
                }
                maybe_envelope = event_rx.recv(), if !parked => {
                    maybe_envelope.ok_or(())
                }
                () = crate::runtime::sleep(remaining) => {
                    #[cfg(feature = "telemetry")]
                    emit_history(
                        history_tx.as_ref(),
                        &mut history_buffer,
                        live.max_history,
                        blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::WorkflowTimedOut {
                                elapsed_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                            },
                        },
                    );
                    let _ = result_tx.send(Err(WorkflowError::Timeout {
                        elapsed: start.elapsed(),
                    }));
                    return;
                }
                // Idle-timeout safeguard: fire when no event has been processed
                // for `live.idle_timeout`. Guarded so the arm is inert when no
                // idle timeout is configured.
                () = crate::runtime::sleep(
                    live.idle_timeout
                        .map(|d| d.saturating_sub(last_activity.elapsed()))
                        .unwrap_or_default(),
                ), if live.idle_timeout.is_some() => {
                    let idle = live.idle_timeout.expect("guarded by is_some()");
                    tracing::info!(?idle, "workflow idle-timed-out (live mode)");
                    let _ = result_tx.send(Err(WorkflowError::IdleTimeout { idle }));
                    return;
                }
                // Interval/cron tick arm. Sleeps until the soonest configured
                // tick is due, then self-emits a `TickEvent` into the routing
                // queue. NOT gated by `if !parked`: while parked the
                // event-dispatch arm is off, so a pushed tick simply queues in
                // the mpsc channel (un-dispatched) until resume — mirroring
                // `WorkflowControl::Emit`'s "does not unpark" semantics. Because
                // `last_tick` advances off the timer (not off dispatch), at most
                // one interval tick is queued per wake during a long pause; we do
                // NOT loop emitting catch-up ticks.
                () = crate::runtime::sleep(
                    next_tick_sleep(&live, last_tick, tick_clock.as_ref()).unwrap_or_default(),
                ), if tick_enabled => {
                    let now_ms = tick_now_ms(tick_clock.as_ref());
                    // Source label: an interval that has come due wins; otherwise
                    // the cron occurrence fired.
                    let source = if live
                        .tick_interval
                        .is_some_and(|i| last_tick.elapsed() >= i)
                    {
                        "interval"
                    } else {
                        "cron"
                    };
                    let tick = blazen_events::TickEvent {
                        seq: tick_seq,
                        epoch_ms: now_ms,
                        source: source.to_string(),
                    };
                    let envelope =
                        EventEnvelope::new(Box::new(tick), Some("__tick".to_string()));
                    let _ = event_tx.send(envelope);
                    tick_seq += 1;
                    last_tick = Instant::now();
                    continue;
                }
                // Control channel -- lowest priority so events are drained first.
                Some(control) = control_rx.recv() => {
                    match control {
                        WorkflowControl::Pause => {
                            parked = true;
                            #[cfg(feature = "telemetry")]
                            emit_history(
                                history_tx.as_ref(),
                                &mut history_buffer,
                                live.max_history,
                                blazen_telemetry::HistoryEvent {
                                    timestamp: Utc::now(),
                                    sequence: 0,
                                    kind: blazen_telemetry::HistoryEventKind::WorkflowPaused {
                                        reason: blazen_telemetry::PauseReason::Manual,
                                        pending_count: 0,
                                    },
                                },
                            );
                            continue;
                        }
                        WorkflowControl::Resume => {
                            parked = false;
                            continue;
                        }
                        WorkflowControl::Snapshot { reply } => {
                            let snap = build_snapshot_in_place(
                                &ctx,
                                &workflow_name,
                                run_id,
                                #[cfg(feature = "telemetry")]
                                &history_buffer,
                            ).await;
                            let _ = reply.send(snap);
                            continue;
                        }
                        WorkflowControl::Abort => {
                            let _ = result_tx.send(Err(WorkflowError::Paused));
                            return;
                        }
                        WorkflowControl::InputResponse(response) => {
                            parked = false;
                            let envelope = EventEnvelope::new(
                                Box::new(response),
                                Some("__human_input".into()),
                            );
                            let _ = event_tx.send(envelope);
                            continue;
                        }
                        WorkflowControl::Emit(envelope) => {
                            // Inject into the routing queue. Do NOT touch `parked`
                            // (an unsolicited signal must respect an explicit pause()).
                            let _ = event_tx.send(envelope);
                            continue;
                        }
                    }
                }
            }
        } else {
            // No timeout -- select between events, errors, and control.
            // Control is checked last so the loop drains ready events first.
            tokio::select! {
                biased;

                err = error_rx.recv() => {
                    if let Some(workflow_err) = err {
                        #[cfg(feature = "telemetry")]
                        emit_history(
                            history_tx.as_ref(),
                            &mut history_buffer,
                            live.max_history,
                            blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::WorkflowFailed {
                                    error: workflow_err.to_string(),
                                    duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                                },
                            },
                        );
                        let _ = result_tx.send(Err(workflow_err));
                        return;
                    }
                    continue;
                }
                maybe_envelope = event_rx.recv(), if !parked => {
                    maybe_envelope.ok_or(())
                }
                // Idle-timeout safeguard: fire when no event has been processed
                // for `live.idle_timeout`. Guarded so the arm is inert when no
                // idle timeout is configured.
                () = crate::runtime::sleep(
                    live.idle_timeout
                        .map(|d| d.saturating_sub(last_activity.elapsed()))
                        .unwrap_or_default(),
                ), if live.idle_timeout.is_some() => {
                    let idle = live.idle_timeout.expect("guarded by is_some()");
                    tracing::info!(?idle, "workflow idle-timed-out (live mode)");
                    let _ = result_tx.send(Err(WorkflowError::IdleTimeout { idle }));
                    return;
                }
                // Interval/cron tick arm. Sleeps until the soonest configured
                // tick is due, then self-emits a `TickEvent` into the routing
                // queue. NOT gated by `if !parked`: while parked the
                // event-dispatch arm is off, so a pushed tick simply queues in
                // the mpsc channel (un-dispatched) until resume — mirroring
                // `WorkflowControl::Emit`'s "does not unpark" semantics. Because
                // `last_tick` advances off the timer (not off dispatch), at most
                // one interval tick is queued per wake during a long pause; we do
                // NOT loop emitting catch-up ticks.
                () = crate::runtime::sleep(
                    next_tick_sleep(&live, last_tick, tick_clock.as_ref()).unwrap_or_default(),
                ), if tick_enabled => {
                    let now_ms = tick_now_ms(tick_clock.as_ref());
                    // Source label: an interval that has come due wins; otherwise
                    // the cron occurrence fired.
                    let source = if live
                        .tick_interval
                        .is_some_and(|i| last_tick.elapsed() >= i)
                    {
                        "interval"
                    } else {
                        "cron"
                    };
                    let tick = blazen_events::TickEvent {
                        seq: tick_seq,
                        epoch_ms: now_ms,
                        source: source.to_string(),
                    };
                    let envelope =
                        EventEnvelope::new(Box::new(tick), Some("__tick".to_string()));
                    let _ = event_tx.send(envelope);
                    tick_seq += 1;
                    last_tick = Instant::now();
                    continue;
                }
                // Control channel -- lowest priority.
                Some(control) = control_rx.recv() => {
                    match control {
                        WorkflowControl::Pause => {
                            parked = true;
                            #[cfg(feature = "telemetry")]
                            emit_history(
                                history_tx.as_ref(),
                                &mut history_buffer,
                                live.max_history,
                                blazen_telemetry::HistoryEvent {
                                    timestamp: Utc::now(),
                                    sequence: 0,
                                    kind: blazen_telemetry::HistoryEventKind::WorkflowPaused {
                                        reason: blazen_telemetry::PauseReason::Manual,
                                        pending_count: 0,
                                    },
                                },
                            );
                            continue;
                        }
                        WorkflowControl::Resume => {
                            parked = false;
                            continue;
                        }
                        WorkflowControl::Snapshot { reply } => {
                            let snap = build_snapshot_in_place(
                                &ctx,
                                &workflow_name,
                                run_id,
                                #[cfg(feature = "telemetry")]
                                &history_buffer,
                            ).await;
                            let _ = reply.send(snap);
                            continue;
                        }
                        WorkflowControl::Abort => {
                            let _ = result_tx.send(Err(WorkflowError::Paused));
                            return;
                        }
                        WorkflowControl::InputResponse(response) => {
                            parked = false;
                            let envelope = EventEnvelope::new(
                                Box::new(response),
                                Some("__human_input".into()),
                            );
                            let _ = event_tx.send(envelope);
                            continue;
                        }
                        WorkflowControl::Emit(envelope) => {
                            // Inject into the routing queue. Do NOT touch `parked`
                            // (an unsolicited signal must respect an explicit pause()).
                            let _ = event_tx.send(envelope);
                            continue;
                        }
                    }
                }
            }
        };

        let Ok(envelope) = recv_result else {
            let _ = result_tx.send(Err(WorkflowError::ChannelClosed));
            return;
        };

        // An envelope was successfully received and is about to be processed:
        // reset the idle-timeout clock.
        last_activity = Instant::now();

        let event = envelope.event;
        let event_type = event.event_type_id();

        // Emit EventReceived history event.
        #[cfg(feature = "telemetry")]
        emit_history(
            history_tx.as_ref(),
            &mut history_buffer,
            live.max_history,
            blazen_telemetry::HistoryEvent {
                timestamp: Utc::now(),
                sequence: 0,
                kind: blazen_telemetry::HistoryEventKind::EventReceived {
                    event_type: event_type.to_string(),
                    source_step: envelope.source_step.clone(),
                },
            },
        );

        // Auto-publish event_routed lifecycle event.
        if auto_publish_events {
            publish_lifecycle(&ctx, "event_routed", None, Some(event_type), None, None).await;
        }

        {
            let _event_span = tracing::debug_span!(
                "workflow.event",
                event_type = %event_type,
                source_step = ?envelope.source_step,
            )
            .entered();

            tracing::debug!(
                event_type,
                source_step = ?envelope.source_step,
                "event loop received event"
            );
        }

        // Check for StopEvent -- terminates the loop.
        if event_type == StopEvent::event_type() {
            tracing::info!("workflow completed via StopEvent");

            // Emit WorkflowCompleted history event.
            #[cfg(feature = "telemetry")]
            emit_history(
                history_tx.as_ref(),
                &mut history_buffer,
                live.max_history,
                blazen_telemetry::HistoryEvent {
                    timestamp: Utc::now(),
                    sequence: 0,
                    kind: blazen_telemetry::HistoryEventKind::WorkflowCompleted {
                        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    },
                },
            );

            // If this is a DynamicEvent (e.g. reinjected after resume),
            // reconstruct a real StopEvent so callers can downcast.
            let final_event: Box<dyn AnyEvent> =
                if event.as_any().downcast_ref::<StopEvent>().is_some() {
                    event
                } else if let Some(dynamic) = event.as_any().downcast_ref::<DynamicEvent>() {
                    // DynamicEvent carries the original StopEvent payload. Use
                    // to_json() so native-backed events materialize their JSON.
                    match serde_json::from_value::<StopEvent>(blazen_events::Event::to_json(
                        dynamic,
                    )) {
                        Ok(stop) => Box::new(stop),
                        Err(_) => {
                            // Fallback: wrap the materialized payload as the result.
                            Box::new(StopEvent {
                                result: blazen_events::Event::to_json(dynamic),
                            })
                        }
                    }
                } else {
                    // Unknown wrapper -- use to_json() as a best-effort.
                    let json = event.to_json();
                    Box::new(StopEvent {
                        result: json.get("result").cloned().unwrap_or(json),
                    })
                };
            let _ = result_tx.send(Ok(final_event));
            return;
        }

        // Check for InputRequestEvent -- triggers HITL pause or callback.
        if event_type == InputRequestEvent::event_type() {
            let request = if let Some(req) = event.as_any().downcast_ref::<InputRequestEvent>() {
                req.clone()
            } else if let Some(dynamic) = event.as_any().downcast_ref::<DynamicEvent>() {
                if let Ok(req) = serde_json::from_value::<InputRequestEvent>(
                    blazen_events::Event::to_json(dynamic),
                ) {
                    req
                } else {
                    let _ = result_tx.send(Err(WorkflowError::Context(
                        "failed to deserialize InputRequestEvent from DynamicEvent".into(),
                    )));
                    return;
                }
            } else {
                let _ = result_tx.send(Err(WorkflowError::Context(
                    "InputRequestEvent type mismatch".into(),
                )));
                return;
            };

            // Emit InputRequested history event.
            #[cfg(feature = "telemetry")]
            emit_history(
                history_tx.as_ref(),
                &mut history_buffer,
                live.max_history,
                blazen_telemetry::HistoryEvent {
                    timestamp: Utc::now(),
                    sequence: 0,
                    kind: blazen_telemetry::HistoryEventKind::InputRequested {
                        request_id: request.request_id.clone(),
                        prompt: request.prompt.clone(),
                    },
                },
            );

            // If an input handler callback is registered, call it inline.
            if let Some(ref handler) = input_handler {
                match handler(request).await {
                    Ok(response) => {
                        let envelope =
                            EventEnvelope::new(Box::new(response), Some("__input_handler".into()));
                        let _ = event_tx.send(envelope);
                        continue;
                    }
                    Err(e) => {
                        let _ = result_tx.send(Err(e));
                        return;
                    }
                }
            }

            // Emit WorkflowPaused history event (input required).
            #[cfg(feature = "telemetry")]
            emit_history(
                history_tx.as_ref(),
                &mut history_buffer,
                live.max_history,
                blazen_telemetry::HistoryEvent {
                    timestamp: Utc::now(),
                    sequence: 0,
                    kind: blazen_telemetry::HistoryEventKind::WorkflowPaused {
                        reason: blazen_telemetry::PauseReason::InputRequired,
                        pending_count: 0,
                    },
                },
            );

            // No callback -- park the loop and let the handler deliver
            // the response via WorkflowControl::InputResponse.
            ctx.set_metadata(
                "__input_request",
                serde_json::to_value(&request)
                    .expect("InputRequestEvent serialization should never fail"),
            )
            .await;
            parked = true;
            continue;
        }

        // Look up step handlers for this event type.
        let Some(handlers) = registry.get(event_type) else {
            // Live mode: drop unroutable events with a warning instead of
            // terminating the whole loop. A persistent bot routinely sees
            // event types it has no handler for and must keep running.
            if live.lenient_routing {
                tracing::warn!(event_type, "no handler for event (live mode); dropping");
                continue;
            }
            tracing::warn!(event_type, "no handler registered for event type");
            #[cfg(feature = "telemetry")]
            emit_history(
                history_tx.as_ref(),
                &mut history_buffer,
                live.max_history,
                blazen_telemetry::HistoryEvent {
                    timestamp: Utc::now(),
                    sequence: 0,
                    kind: blazen_telemetry::HistoryEventKind::WorkflowFailed {
                        error: format!("no handler registered for event type: {event_type}"),
                        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    },
                },
            );
            let _ = result_tx.send(Err(WorkflowError::NoHandler {
                event_type: event_type.to_owned(),
            }));
            return;
        };
        let handlers = handlers.clone();

        // Also push the event into the fan-in accumulator. Skipped in live
        // mode: a persistent bot never fans-in via `collect_events`, and the
        // accumulator is unbounded, so retaining every routed event would leak
        // memory for the lifetime of the run.
        if !live.lenient_routing {
            ctx.push_collected(&*event).await;
        }

        // Dispatch to each matching handler, tracking in-flight tasks.
        dispatch_to_handlers(
            &handlers,
            &*event,
            &ctx,
            &event_tx,
            &error_tx,
            &mut in_flight,
            &in_flight_count,
            &completed_steps,
            run_id,
            auto_publish_events,
            #[cfg(feature = "telemetry")]
            history_tx.as_ref(),
        );

        // Auto-checkpoint after dispatching step handlers (best-effort).
        #[cfg(feature = "persist")]
        if checkpoint_config.after_step
            && let Some(ref store) = checkpoint_config.store
        {
            save_checkpoint(
                &**store,
                &ctx,
                &workflow_name,
                run_id,
                #[cfg(feature = "telemetry")]
                &history_buffer,
            )
            .await;
        }

        // Cost-budget enforcement (soft cap): checked once per processed
        // event, after the event has been routed to its handlers. Steps
        // accumulate cost into the shared `Context` accumulator via
        // `emit_usage`, so the running total reflects all completed work.
        if let Some(ceiling) = live.cost_budget_usd {
            let spent = ctx.accumulated_cost_usd();
            if spent > ceiling {
                tracing::info!(spent, ceiling, "workflow cost budget exceeded");
                let _ = result_tx.send(Err(WorkflowError::CostBudgetExceeded { spent, ceiling }));
                return;
            }
        }
    }
}

/// Build a snapshot from the current context state without draining
/// channels or waiting for in-flight steps. The event loop continues
/// running after this returns.
///
/// Enforces the [`SessionPausePolicy`] configured on the context:
/// - **`HardError`**: returns an error if any live session refs exist.
/// - **`PickleOrSerialize`**: attempts to serialize entries that opted
///   in via
///   [`crate::SessionRefRegistry::insert_serializable`], stashing the
///   captured bytes under
///   [`crate::session_ref::SERIALIZED_SESSION_REFS_META_KEY`] in
///   snapshot metadata. Non-serializable entries fall through to the
///   same drop-and-warn path as `PickleOrError`.
/// - **`WarnDrop`** / **`PickleOrError`** (without a pickler): logs a
///   warning and stores the dropped keys in snapshot metadata under
///   `"__blazen_dropped_session_refs"`.
///
/// The `history_buffer` (telemetry feature only) is cloned into the
/// snapshot so callers receive the full event history. The buffer itself
/// is not drained — the event loop keeps accumulating.
async fn build_snapshot_in_place(
    ctx: &Context,
    workflow_name: &str,
    run_id: Uuid,
    #[cfg(feature = "telemetry")] history_buffer: &[blazen_telemetry::HistoryEvent],
) -> Result<WorkflowSnapshot, WorkflowError> {
    let context_state = ctx.snapshot_state().await;
    let collected_events = ctx.snapshot_collected().await;
    let mut metadata = ctx.snapshot_metadata().await;

    apply_session_pause_policy(ctx, &mut metadata).await?;

    // ---------------------------------------------------------------
    // Build the snapshot
    // ---------------------------------------------------------------
    #[cfg(feature = "telemetry")]
    let history = history_buffer.to_vec();

    Ok(WorkflowSnapshot {
        version: SNAPSHOT_VERSION,
        workflow_name: workflow_name.to_owned(),
        run_id,
        timestamp: Utc::now(),
        context_state,
        collected_events,
        // Empty for the same reason as the auto-checkpoint path: the mpsc
        // mailbox cannot be peeked non-destructively. Re-drive a run resumed
        // from this snapshot by supplying a re-entry event to
        // `Workflow::resume_from_with_entry` (see A3).
        pending_events: Vec::new(),
        metadata,
        #[cfg(feature = "telemetry")]
        history,
    })
}

/// Walk the registry and remove every entry whose [`RefLifetime`] is
/// [`RefLifetime::UntilSnapshot`]. Called before any
/// [`SessionPausePolicy`] processing so ephemeral refs are guaranteed
/// not to reach the snapshot walker.
async fn purge_until_snapshot_refs(registry: &SessionRefRegistry) {
    let keys = registry.keys().await;
    for key in keys {
        if registry.lifetime_of(key).await == Some(RefLifetime::UntilSnapshot) {
            registry.remove(key).await;
            tracing::debug!(
                key = %key,
                "purged UntilSnapshot session ref before snapshot walk"
            );
        }
    }
}

/// Apply the configured [`SessionPausePolicy`] to the live session-ref
/// registry, mutating `metadata` to reflect the outcome.
///
/// See [`build_snapshot_in_place`] for the list of policies handled and
/// their semantics. Returns
/// [`WorkflowError::SessionRefsNotSerializable`] when the policy is
/// [`SessionPausePolicy::HardError`] and live refs are present.
///
/// Per-ref [`RefLifetime`] policies are applied here as well: every
/// entry marked [`RefLifetime::UntilSnapshot`] is purged from the
/// registry **before** the configured pause policy runs, regardless
/// of which policy is active. This guarantees ephemeral refs never
/// reach the snapshot walker (so e.g. `HardError` does not trip on
/// them) and never cross a pause boundary.
async fn apply_session_pause_policy(
    ctx: &Context,
    metadata: &mut HashMap<String, serde_json::Value>,
) -> Result<(), WorkflowError> {
    let policy = ctx.session_pause_policy().await;
    let registry = ctx.session_refs_arc().await;

    // Purge `UntilSnapshot` lifetime refs unconditionally — they are
    // ephemeral and must not survive into the snapshot regardless of
    // the configured pause policy.
    purge_until_snapshot_refs(&registry).await;

    if registry.is_empty().await {
        return Ok(());
    }

    match policy {
        SessionPausePolicy::HardError => {
            let keys: Vec<String> = registry
                .keys()
                .await
                .iter()
                .map(std::string::ToString::to_string)
                .collect();
            Err(WorkflowError::SessionRefsNotSerializable { keys })
        }
        SessionPausePolicy::WarnDrop => {
            let keys = registry.keys().await;
            if !keys.is_empty() {
                let key_strs: Vec<String> =
                    keys.iter().map(std::string::ToString::to_string).collect();
                tracing::warn!(
                    count = keys.len(),
                    keys = ?key_strs,
                    "dropping live session refs from snapshot (WarnDrop policy)"
                );
                metadata.insert(
                    "__blazen_dropped_session_refs".to_owned(),
                    serde_json::to_value(&key_strs).unwrap_or_default(),
                );
            }
            Ok(())
        }
        SessionPausePolicy::PickleOrError => {
            // Without a binding-provided pickle hook, behave like WarnDrop.
            // Future: add a session_pickler callback to WorkflowBuilder.
            let keys = registry.keys().await;
            if !keys.is_empty() {
                let key_strs: Vec<String> =
                    keys.iter().map(std::string::ToString::to_string).collect();
                tracing::warn!(
                    count = keys.len(),
                    keys = ?key_strs,
                    "dropping live session refs from snapshot \
                     (PickleOrError policy, no pickler registered)"
                );
                metadata.insert(
                    "__blazen_dropped_session_refs".to_owned(),
                    serde_json::to_value(&key_strs).unwrap_or_default(),
                );
            }
            Ok(())
        }
        SessionPausePolicy::PickleOrSerialize => {
            apply_pickle_or_serialize_policy(&registry, metadata).await;
            Ok(())
        }
    }
}

/// Walk the sidecar of serializable entries for the
/// [`SessionPausePolicy::PickleOrSerialize`] policy, capturing each
/// one's binary representation into snapshot metadata and recording
/// any non-serializable keys under the existing dropped-refs field.
async fn apply_pickle_or_serialize_policy(
    registry: &SessionRefRegistry,
    metadata: &mut HashMap<String, serde_json::Value>,
) {
    let all_keys = registry.keys().await;
    let serializable = registry.serializable_entries().await;
    let mut captured: HashMap<String, serde_json::Value> =
        HashMap::with_capacity(serializable.len());

    for (key, entry) in &serializable {
        let type_tag = entry.blazen_type_tag();
        match entry.blazen_serialize() {
            Ok(bytes) => {
                let mut record = serde_json::Map::with_capacity(2);
                record.insert(
                    "type_tag".to_owned(),
                    serde_json::Value::String(type_tag.to_owned()),
                );
                // Use `serde_bytes` via a `BytesWrapper` so the
                // payload round-trips cleanly through both JSON
                // (array of numbers) and MessagePack (raw bin8)
                // without pulling in a base64 dependency.
                record.insert(
                    "data".to_owned(),
                    serde_json::to_value(crate::value::BytesWrapper(bytes))
                        .unwrap_or(serde_json::Value::Null),
                );
                captured.insert(key.to_string(), serde_json::Value::Object(record));
            }
            Err(err) => {
                tracing::warn!(
                    key = %key,
                    type_tag = %type_tag,
                    error = %err,
                    "session ref serialization failed; dropping entry from snapshot"
                );
            }
        }
    }

    if !captured.is_empty() {
        metadata.insert(
            SERIALIZED_SESSION_REFS_META_KEY.to_owned(),
            serde_json::to_value(&captured).unwrap_or_default(),
        );
    }

    // Record any non-serializable keys under the existing dropped-refs
    // metadata field so the resume side can surface a clear error if
    // someone tries to use them.
    let dropped: Vec<String> = all_keys
        .iter()
        .filter(|k| !captured.contains_key(&k.to_string()))
        .map(std::string::ToString::to_string)
        .collect();

    if !dropped.is_empty() {
        tracing::warn!(
            count = dropped.len(),
            keys = ?dropped,
            "dropping live session refs from snapshot \
             (PickleOrSerialize policy, entries did not \
              implement SessionRefSerializable)"
        );
        metadata.insert(
            "__blazen_dropped_session_refs".to_owned(),
            serde_json::to_value(&dropped).unwrap_or_default(),
        );
    }
}

/// Spawn step handler tasks for each matching step kind.
///
/// Each spawned task is added to the `in_flight` [`JoinSet`] so the event
/// loop can wait for all of them to complete during a pause.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_to_handlers(
    handlers: &[StepKind],
    event: &dyn AnyEvent,
    ctx: &Context,
    event_tx: &mpsc::UnboundedSender<EventEnvelope>,
    error_tx: &mpsc::UnboundedSender<WorkflowError>,
    in_flight: &mut JoinSet<()>,
    in_flight_count: &Arc<AtomicUsize>,
    completed_steps: &Arc<AtomicU32>,
    run_id: Uuid,
    auto_publish_events: bool,
    #[cfg(feature = "telemetry")] history_tx: Option<
        &mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
) {
    for kind in handlers {
        match kind {
            StepKind::Regular(step) => dispatch_regular_step(
                step,
                event,
                ctx,
                event_tx,
                error_tx,
                in_flight,
                in_flight_count,
                completed_steps,
                run_id,
                auto_publish_events,
                #[cfg(feature = "telemetry")]
                history_tx,
            ),
            StepKind::SubWorkflow(step) => dispatch_subworkflow_step(
                step.clone(),
                event,
                ctx,
                event_tx,
                error_tx,
                in_flight,
                in_flight_count,
                completed_steps,
                run_id,
                auto_publish_events,
                #[cfg(feature = "telemetry")]
                history_tx,
            ),
            StepKind::ParallelSubWorkflows(step) => dispatch_parallel_subworkflows_step(
                step.clone(),
                event,
                ctx,
                event_tx,
                error_tx,
                in_flight,
                in_flight_count,
                completed_steps,
                run_id,
                auto_publish_events,
                #[cfg(feature = "telemetry")]
                history_tx,
            ),
            StepKind::SubPipeline(step) => dispatch_subpipeline_step(
                step.clone(),
                event,
                ctx,
                event_tx,
                error_tx,
                in_flight,
                in_flight_count,
                completed_steps,
                run_id,
                auto_publish_events,
                #[cfg(feature = "telemetry")]
                history_tx,
            ),
        }
    }
}

/// Spawn one regular handler-backed step.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_regular_step(
    step: &StepRegistration,
    event: &dyn AnyEvent,
    ctx: &Context,
    event_tx: &mpsc::UnboundedSender<EventEnvelope>,
    error_tx: &mpsc::UnboundedSender<WorkflowError>,
    in_flight: &mut JoinSet<()>,
    in_flight_count: &Arc<AtomicUsize>,
    completed_steps: &Arc<AtomicU32>,
    run_id: Uuid,
    auto_publish_events: bool,
    #[cfg(feature = "telemetry")] history_tx: Option<
        &mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
) {
    // The original loop body operated on a single `step`; keep it as-is by
    // wrapping in a single-iteration "for" so the existing diff stays minimal.
    for step in std::iter::once(step) {
        let event_clone = event.clone_boxed();
        let step_retry = step.retry_config.clone();
        let ctx_clone = ctx.clone().with_step_retry(step_retry);
        let handler = step.handler.clone();
        let step_name = step.name.clone();
        let event_tx_clone = event_tx.clone();
        let error_tx_clone = error_tx.clone();
        let counter = Arc::clone(in_flight_count);
        let progress_counter = Arc::clone(completed_steps);
        let event_type = event.event_type_id().to_owned();
        let semaphore = step.semaphore.clone();
        let step_timeout = step.timeout;

        // Emit StepDispatched history event.
        #[cfg(feature = "telemetry")]
        let htx = history_tx.cloned();
        #[cfg(feature = "telemetry")]
        if let Some(ref tx) = htx {
            let _ = tx.send(blazen_telemetry::HistoryEvent {
                timestamp: Utc::now(),
                sequence: 0,
                kind: blazen_telemetry::HistoryEventKind::StepDispatched {
                    step_name: step_name.clone(),
                    event_type: event_type.clone(),
                },
            });
        }

        // Auto-publish step_started lifecycle event.
        let stream_ctx = if auto_publish_events {
            Some(ctx.clone())
        } else {
            None
        };

        counter.fetch_add(1, Ordering::Relaxed);

        let step_span = tracing::info_span!(
            "workflow.step",
            step_name = %step_name,
            event_type = %event_type,
            otel.status_code = tracing::field::Empty,
            duration_ms = tracing::field::Empty,
        );
        let step_span_clone = step_span.clone();

        in_flight.spawn(
            async move {
                // Acquire a concurrency permit if bounded. The permit is held
                // for the lifetime of this handler invocation.
                let _permit = match semaphore {
                    Some(ref sem) => Some(sem.acquire().await.expect("semaphore closed")),
                    None => None,
                };

                // Auto-publish step_started.
                if let Some(ref sctx) = stream_ctx {
                    let mut data = serde_json::Map::new();
                    data.insert(
                        "kind".into(),
                        serde_json::Value::String("step_started".into()),
                    );
                    data.insert(
                        "step_name".into(),
                        serde_json::Value::String(step_name.clone()),
                    );
                    data.insert(
                        "event_type".into(),
                        serde_json::Value::String(event_type.clone()),
                    );
                    sctx.write_event_to_stream(DynamicEvent::from_json(
                        "blazen::lifecycle",
                        serde_json::Value::Object(data),
                    ))
                    .await;
                }

                let start = Instant::now();
                let handler_fut = handler(event_clone, ctx_clone);
                let handler_outcome = if let Some(d) = step_timeout {
                    let Ok(inner) = crate::runtime::timeout(d, handler_fut).await else {
                        let elapsed_ms = u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
                        // Emit StepFailed history event.
                        #[cfg(feature = "telemetry")]
                        if let Some(ref tx) = htx {
                            let _ = tx.send(blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::StepFailed {
                                    step_name: step_name.clone(),
                                    error: format!(
                                        "step '{step_name}' timed out after {elapsed_ms}ms"
                                    ),
                                    duration_ms: u64::try_from(start.elapsed().as_millis())
                                        .unwrap_or(u64::MAX),
                                },
                            });
                        }
                        let _ = error_tx_clone.send(WorkflowError::StepTimeout {
                            step_name: step_name.clone(),
                            elapsed_ms,
                        });
                        counter.fetch_sub(1, Ordering::Relaxed);
                        return;
                    };
                    inner
                } else {
                    handler_fut.await
                };
                match handler_outcome {
                    Ok(StepOutput::Single(output_event)) => {
                        let duration =
                            u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                        step_span_clone.record("duration_ms", duration);
                        step_span_clone.record("otel.status_code", "OK");

                        // Emit StepCompleted history event.
                        #[cfg(feature = "telemetry")]
                        if let Some(ref tx) = htx {
                            let output_type = output_event.event_type_id().to_owned();
                            let _ = tx.send(blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                    step_name: step_name.clone(),
                                    duration_ms: duration,
                                    output_type,
                                },
                            });
                        }

                        // Auto-publish step_completed.
                        if let Some(ref sctx) = stream_ctx {
                            let mut data = serde_json::Map::new();
                            data.insert(
                                "kind".into(),
                                serde_json::Value::String("step_completed".into()),
                            );
                            data.insert(
                                "step_name".into(),
                                serde_json::Value::String(step_name.clone()),
                            );
                            data.insert(
                                "duration_ms".into(),
                                serde_json::Value::Number(duration.into()),
                            );
                            sctx.write_event_to_stream(DynamicEvent::from_json(
                                "blazen::lifecycle",
                                serde_json::Value::Object(data),
                            ))
                            .await;

                            emit_workflow_progress(sctx, &progress_counter, &step_name, run_id)
                                .await;
                        }

                        let envelope = EventEnvelope::new(output_event, Some(step_name));
                        let _ = event_tx_clone.send(envelope);
                    }
                    Ok(StepOutput::Multiple(events)) => {
                        let duration =
                            u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                        step_span_clone.record("duration_ms", duration);
                        step_span_clone.record("otel.status_code", "OK");

                        // Emit StepCompleted history event.
                        #[cfg(feature = "telemetry")]
                        if let Some(ref tx) = htx {
                            let _ = tx.send(blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                    step_name: step_name.clone(),
                                    duration_ms: duration,
                                    output_type: "Multiple".to_owned(),
                                },
                            });
                        }

                        // Auto-publish step_completed.
                        if let Some(ref sctx) = stream_ctx {
                            let mut data = serde_json::Map::new();
                            data.insert(
                                "kind".into(),
                                serde_json::Value::String("step_completed".into()),
                            );
                            data.insert(
                                "step_name".into(),
                                serde_json::Value::String(step_name.clone()),
                            );
                            data.insert(
                                "duration_ms".into(),
                                serde_json::Value::Number(duration.into()),
                            );
                            sctx.write_event_to_stream(DynamicEvent::from_json(
                                "blazen::lifecycle",
                                serde_json::Value::Object(data),
                            ))
                            .await;

                            emit_workflow_progress(sctx, &progress_counter, &step_name, run_id)
                                .await;
                        }

                        for e in events {
                            let envelope = EventEnvelope::new(e, Some(step_name.clone()));
                            let _ = event_tx_clone.send(envelope);
                        }
                    }
                    Ok(StepOutput::None) => {
                        let duration =
                            u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                        step_span_clone.record("duration_ms", duration);
                        step_span_clone.record("otel.status_code", "OK");

                        // Emit StepCompleted history event.
                        #[cfg(feature = "telemetry")]
                        if let Some(ref tx) = htx {
                            let _ = tx.send(blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                    step_name: step_name.clone(),
                                    duration_ms: duration,
                                    output_type: "None".to_owned(),
                                },
                            });
                        }

                        // Auto-publish step_completed.
                        if let Some(ref sctx) = stream_ctx {
                            let mut data = serde_json::Map::new();
                            data.insert(
                                "kind".into(),
                                serde_json::Value::String("step_completed".into()),
                            );
                            data.insert(
                                "step_name".into(),
                                serde_json::Value::String(step_name.clone()),
                            );
                            data.insert(
                                "duration_ms".into(),
                                serde_json::Value::Number(duration.into()),
                            );
                            sctx.write_event_to_stream(DynamicEvent::from_json(
                                "blazen::lifecycle",
                                serde_json::Value::Object(data),
                            ))
                            .await;

                            emit_workflow_progress(sctx, &progress_counter, &step_name, run_id)
                                .await;
                        }

                        // Side-effect only step -- nothing to route.
                    }
                    Err(err) => {
                        let duration =
                            u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                        step_span_clone.record("duration_ms", duration);
                        step_span_clone.record("otel.status_code", "ERROR");

                        let err_str = err.to_string();

                        // Emit StepFailed history event.
                        #[cfg(feature = "telemetry")]
                        if let Some(ref tx) = htx {
                            let _ = tx.send(blazen_telemetry::HistoryEvent {
                                timestamp: Utc::now(),
                                sequence: 0,
                                kind: blazen_telemetry::HistoryEventKind::StepFailed {
                                    step_name: step_name.clone(),
                                    error: err_str.clone(),
                                    duration_ms: duration,
                                },
                            });
                        }

                        // Auto-publish step_failed.
                        if let Some(ref sctx) = stream_ctx {
                            let mut data = serde_json::Map::new();
                            data.insert(
                                "kind".into(),
                                serde_json::Value::String("step_failed".into()),
                            );
                            data.insert(
                                "step_name".into(),
                                serde_json::Value::String(step_name.clone()),
                            );
                            data.insert(
                                "duration_ms".into(),
                                serde_json::Value::Number(duration.into()),
                            );
                            data.insert("error".into(), serde_json::Value::String(err_str));
                            sctx.write_event_to_stream(DynamicEvent::from_json(
                                "blazen::lifecycle",
                                serde_json::Value::Object(data),
                            ))
                            .await;
                        }

                        tracing::error!(
                            step = %step_name,
                            error = %err,
                            "step failed"
                        );
                        let _ = error_tx_clone.send(WorkflowError::StepFailed {
                            step_name,
                            source: Box::new(err),
                        });
                    }
                }
                counter.fetch_sub(1, Ordering::Relaxed);
            }
            .instrument(step_span),
        );
    }
}

// ---------------------------------------------------------------------------
// Sub-workflow dispatch
// ---------------------------------------------------------------------------

/// Run one sub-workflow step. Honors `step.timeout` (wall-clock for the
/// entire child run) and `step.retry_config` (retry the child run on
/// failure with the resolved backoff). Emits the mapped output event on
/// success or a [`WorkflowError::SubWorkflowFailed`] on terminal failure.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_subworkflow_step(
    step: SubWorkflowStep,
    event: &dyn AnyEvent,
    ctx: &Context,
    event_tx: &mpsc::UnboundedSender<EventEnvelope>,
    error_tx: &mpsc::UnboundedSender<WorkflowError>,
    in_flight: &mut JoinSet<()>,
    in_flight_count: &Arc<AtomicUsize>,
    completed_steps: &Arc<AtomicU32>,
    run_id: Uuid,
    auto_publish_events: bool,
    #[cfg(feature = "telemetry")] history_tx: Option<
        &mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
) {
    let event_clone = event.clone_boxed();
    let event_type = event.event_type_id().to_owned();
    let ctx_clone = ctx.clone();
    let event_tx_clone = event_tx.clone();
    let error_tx_clone = error_tx.clone();
    let counter = Arc::clone(in_flight_count);
    let progress_counter = Arc::clone(completed_steps);
    let stream_ctx = if auto_publish_events {
        Some(ctx.clone())
    } else {
        None
    };

    #[cfg(feature = "telemetry")]
    let htx = history_tx.cloned();

    #[cfg(feature = "telemetry")]
    if let Some(ref tx) = htx {
        let _ = tx.send(blazen_telemetry::HistoryEvent {
            timestamp: Utc::now(),
            sequence: 0,
            kind: blazen_telemetry::HistoryEventKind::StepDispatched {
                step_name: step.name.clone(),
                event_type: event_type.clone(),
            },
        });
    }

    counter.fetch_add(1, Ordering::Relaxed);

    let step_span = tracing::info_span!(
        "workflow.subworkflow",
        step_name = %step.name,
        event_type = %event_type,
        otel.status_code = tracing::field::Empty,
        duration_ms = tracing::field::Empty,
    );
    let step_span_clone = step_span.clone();

    in_flight.spawn(
        async move {
            // step_started lifecycle event.
            if let Some(ref sctx) = stream_ctx {
                publish_lifecycle_event(
                    sctx,
                    "step_started",
                    Some(&step.name),
                    Some(&event_type),
                    None,
                    None,
                )
                .await;
            }

            let start = Instant::now();
            let outcome = run_subworkflow_with_retry(&step, &*event_clone, &ctx_clone).await;
            let duration = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            step_span_clone.record("duration_ms", duration);

            match outcome {
                Ok(output) => {
                    step_span_clone.record("otel.status_code", "OK");

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let output_type = output.event_type_id().to_owned();
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                step_name: step.name.clone(),
                                duration_ms: duration,
                                output_type,
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_completed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            None,
                        )
                        .await;

                        emit_workflow_progress(sctx, &progress_counter, &step.name, run_id).await;
                    }

                    let envelope = EventEnvelope::new(output, Some(step.name.clone()));
                    let _ = event_tx_clone.send(envelope);
                }
                Err(err) => {
                    step_span_clone.record("otel.status_code", "ERROR");
                    let err_str = err.to_string();

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepFailed {
                                step_name: step.name.clone(),
                                error: err_str.clone(),
                                duration_ms: duration,
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_failed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            Some(&err_str),
                        )
                        .await;
                    }

                    tracing::error!(
                        step = %step.name,
                        error = %err,
                        "sub-workflow step failed"
                    );
                    let _ = error_tx_clone.send(WorkflowError::SubWorkflowFailed {
                        step_name: step.name.clone(),
                        message: err_str,
                    });
                }
            }
            counter.fetch_sub(1, Ordering::Relaxed);
        }
        .instrument(step_span),
    );
}

// ---------------------------------------------------------------------------
// Sub-pipeline dispatch (trait-object child runner)
// ---------------------------------------------------------------------------

/// Run one sub-pipeline step. The child is any
/// [`SubExecutable`](crate::sub_executable::SubExecutable) (typically a
/// `blazen_pipeline::Pipeline` or another `Workflow` wrapped via the
/// blanket impl). Honors `step.timeout` and `step.retry_config` the same
/// way as [`dispatch_subworkflow_step`]; on terminal failure emits a
/// [`WorkflowError::SubWorkflowFailed`] tagged with the parent step name
/// so existing error-handling paths apply uniformly.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_subpipeline_step(
    step: SubPipelineStep,
    event: &dyn AnyEvent,
    ctx: &Context,
    event_tx: &mpsc::UnboundedSender<EventEnvelope>,
    error_tx: &mpsc::UnboundedSender<WorkflowError>,
    in_flight: &mut JoinSet<()>,
    in_flight_count: &Arc<AtomicUsize>,
    completed_steps: &Arc<AtomicU32>,
    run_id: Uuid,
    auto_publish_events: bool,
    #[cfg(feature = "telemetry")] history_tx: Option<
        &mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
) {
    let event_clone = event.clone_boxed();
    let event_type = event.event_type_id().to_owned();
    let ctx_clone = ctx.clone();
    let event_tx_clone = event_tx.clone();
    let error_tx_clone = error_tx.clone();
    let counter = Arc::clone(in_flight_count);
    let progress_counter = Arc::clone(completed_steps);
    let stream_ctx = if auto_publish_events {
        Some(ctx.clone())
    } else {
        None
    };

    #[cfg(feature = "telemetry")]
    let htx = history_tx.cloned();

    #[cfg(feature = "telemetry")]
    if let Some(ref tx) = htx {
        let _ = tx.send(blazen_telemetry::HistoryEvent {
            timestamp: Utc::now(),
            sequence: 0,
            kind: blazen_telemetry::HistoryEventKind::StepDispatched {
                step_name: step.name.clone(),
                event_type: event_type.clone(),
            },
        });
    }

    counter.fetch_add(1, Ordering::Relaxed);

    let step_span = tracing::info_span!(
        "workflow.subpipeline",
        step_name = %step.name,
        event_type = %event_type,
        otel.status_code = tracing::field::Empty,
        duration_ms = tracing::field::Empty,
    );
    let step_span_clone = step_span.clone();

    in_flight.spawn(
        async move {
            if let Some(ref sctx) = stream_ctx {
                publish_lifecycle_event(
                    sctx,
                    "step_started",
                    Some(&step.name),
                    Some(&event_type),
                    None,
                    None,
                )
                .await;
            }

            let start = Instant::now();
            let outcome = run_subpipeline_with_retry(&step, &*event_clone, &ctx_clone).await;
            let duration = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            step_span_clone.record("duration_ms", duration);

            match outcome {
                Ok(output) => {
                    step_span_clone.record("otel.status_code", "OK");

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let output_type = output.event_type_id().to_owned();
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                step_name: step.name.clone(),
                                duration_ms: duration,
                                output_type,
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_completed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            None,
                        )
                        .await;

                        emit_workflow_progress(sctx, &progress_counter, &step.name, run_id).await;
                    }

                    let envelope = EventEnvelope::new(output, Some(step.name.clone()));
                    let _ = event_tx_clone.send(envelope);
                }
                Err(err) => {
                    step_span_clone.record("otel.status_code", "ERROR");
                    let err_str = err.to_string();

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepFailed {
                                step_name: step.name.clone(),
                                error: err_str.clone(),
                                duration_ms: duration,
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_failed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            Some(&err_str),
                        )
                        .await;
                    }

                    tracing::error!(
                        step = %step.name,
                        error = %err,
                        "sub-pipeline step failed"
                    );
                    let _ = error_tx_clone.send(WorkflowError::SubWorkflowFailed {
                        step_name: step.name.clone(),
                        message: err_str,
                    });
                }
            }
            counter.fetch_sub(1, Ordering::Relaxed);
        }
        .instrument(step_span),
    );
}

/// Run one sub-pipeline step once with timeout applied.
async fn run_subpipeline_once(
    step: &SubPipelineStep,
    event: &dyn AnyEvent,
    ctx: &Context,
) -> Result<Box<dyn AnyEvent>, WorkflowError> {
    let input_json = (step.input_mapper)(event);

    let exec_fut = step.executable.execute(input_json, ctx.clone());
    let result_json = if let Some(d) = step.timeout {
        if let Ok(r) = crate::runtime::timeout(d, exec_fut).await {
            r?
        } else {
            let elapsed_ms = u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
            return Err(WorkflowError::StepTimeout {
                step_name: step.name.clone(),
                elapsed_ms,
            });
        }
    } else {
        exec_fut.await?
    };

    Ok((step.output_mapper)(result_json))
}

/// Run a sub-pipeline step with the resolved retry configuration applied.
async fn run_subpipeline_with_retry(
    step: &SubPipelineStep,
    event: &dyn AnyEvent,
    ctx: &Context,
) -> Result<Box<dyn AnyEvent>, WorkflowError> {
    let stack = ctx.retry_stack();
    let resolved = blazen_llm::retry::resolve_retry(
        None,
        step.retry_config.as_ref(),
        stack.workflow.as_ref(),
        stack.pipeline.as_ref(),
        stack.provider.as_ref(),
    );

    let max_retries = resolved.max_retries;
    let mut last_err: Option<WorkflowError> = None;

    for attempt in 0..=max_retries {
        match run_subpipeline_once(step, event, ctx).await {
            Ok(out) => return Ok(out),
            Err(err) => {
                // Only loop on retryable failures. Without this, a
                // non-retryable error (e.g. a generation Timeout) is looped
                // `max_retries + 1` times here AND again under the
                // provider-level `RetryModel`, multiplying into a retry
                // storm. Gate on retryability and break out immediately on a
                // terminal error so we surface it without burning attempts.
                let retryable = workflow_error_is_retryable(&err);
                tracing::warn!(
                    step = %step.name,
                    attempt = attempt + 1,
                    max_attempts = max_retries + 1,
                    retryable,
                    error = %err,
                    "sub-pipeline attempt failed"
                );
                last_err = Some(err);
                if !retryable {
                    break;
                }
                if attempt < max_retries {
                    let delay = compute_retry_delay(&resolved, attempt);
                    crate::runtime::sleep(delay).await;
                }
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        WorkflowError::Context("sub-pipeline retry loop exited without result".to_owned())
    }))
}

/// Fan out into multiple parallel sub-workflows and join via the
/// configured [`JoinStrategy`]. On success, emits one event per branch
/// produced by each branch's [`SubWorkflowStep::output_mapper`]. On
/// failure, emits a [`WorkflowError::SubWorkflowFailed`] naming the
/// outer step (the parent fan-out node).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_parallel_subworkflows_step(
    step: ParallelSubWorkflowsStep,
    event: &dyn AnyEvent,
    ctx: &Context,
    event_tx: &mpsc::UnboundedSender<EventEnvelope>,
    error_tx: &mpsc::UnboundedSender<WorkflowError>,
    in_flight: &mut JoinSet<()>,
    in_flight_count: &Arc<AtomicUsize>,
    completed_steps: &Arc<AtomicU32>,
    run_id: Uuid,
    auto_publish_events: bool,
    #[cfg(feature = "telemetry")] history_tx: Option<
        &mpsc::UnboundedSender<blazen_telemetry::HistoryEvent>,
    >,
) {
    let event_clone = event.clone_boxed();
    let event_type = event.event_type_id().to_owned();
    let ctx_clone = ctx.clone();
    let event_tx_clone = event_tx.clone();
    let error_tx_clone = error_tx.clone();
    let counter = Arc::clone(in_flight_count);
    let progress_counter = Arc::clone(completed_steps);
    let stream_ctx = if auto_publish_events {
        Some(ctx.clone())
    } else {
        None
    };

    #[cfg(feature = "telemetry")]
    let htx = history_tx.cloned();

    #[cfg(feature = "telemetry")]
    if let Some(ref tx) = htx {
        let _ = tx.send(blazen_telemetry::HistoryEvent {
            timestamp: Utc::now(),
            sequence: 0,
            kind: blazen_telemetry::HistoryEventKind::StepDispatched {
                step_name: step.name.clone(),
                event_type: event_type.clone(),
            },
        });
    }

    counter.fetch_add(1, Ordering::Relaxed);

    let step_span = tracing::info_span!(
        "workflow.parallel_subworkflows",
        step_name = %step.name,
        event_type = %event_type,
        join_strategy = ?step.join_strategy,
        branch_count = step.branches.len(),
        otel.status_code = tracing::field::Empty,
        duration_ms = tracing::field::Empty,
    );
    let step_span_clone = step_span.clone();

    in_flight.spawn(
        async move {
            if let Some(ref sctx) = stream_ctx {
                publish_lifecycle_event(
                    sctx,
                    "step_started",
                    Some(&step.name),
                    Some(&event_type),
                    None,
                    None,
                )
                .await;
            }

            let start = Instant::now();
            let outcome = run_parallel_subworkflows(&step, &*event_clone, &ctx_clone).await;
            let duration = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            step_span_clone.record("duration_ms", duration);

            match outcome {
                Ok(outputs) => {
                    step_span_clone.record("otel.status_code", "OK");

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepCompleted {
                                step_name: step.name.clone(),
                                duration_ms: duration,
                                output_type: "ParallelSubWorkflows".to_owned(),
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_completed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            None,
                        )
                        .await;

                        emit_workflow_progress(sctx, &progress_counter, &step.name, run_id).await;
                    }

                    for output in outputs {
                        let envelope = EventEnvelope::new(output, Some(step.name.clone()));
                        let _ = event_tx_clone.send(envelope);
                    }
                }
                Err(err) => {
                    step_span_clone.record("otel.status_code", "ERROR");
                    let err_str = err.to_string();

                    #[cfg(feature = "telemetry")]
                    if let Some(ref tx) = htx {
                        let _ = tx.send(blazen_telemetry::HistoryEvent {
                            timestamp: Utc::now(),
                            sequence: 0,
                            kind: blazen_telemetry::HistoryEventKind::StepFailed {
                                step_name: step.name.clone(),
                                error: err_str.clone(),
                                duration_ms: duration,
                            },
                        });
                    }

                    if let Some(ref sctx) = stream_ctx {
                        publish_lifecycle_event(
                            sctx,
                            "step_failed",
                            Some(&step.name),
                            None,
                            Some(duration),
                            Some(&err_str),
                        )
                        .await;
                    }

                    tracing::error!(
                        step = %step.name,
                        error = %err,
                        "parallel sub-workflows step failed"
                    );
                    let _ = error_tx_clone.send(WorkflowError::SubWorkflowFailed {
                        step_name: step.name.clone(),
                        message: err_str,
                    });
                }
            }
            counter.fetch_sub(1, Ordering::Relaxed);
        }
        .instrument(step_span),
    );
}

/// Run a single sub-workflow once with the configured timeout applied.
///
/// Returns the mapped output event on success, or a `WorkflowError`
/// describing the underlying failure (timeout, child error, channel
/// closed, etc.).
async fn run_subworkflow_once(
    step: &SubWorkflowStep,
    event: &dyn AnyEvent,
) -> Result<Box<dyn AnyEvent>, WorkflowError> {
    // 1. Map parent event → child input JSON.
    let input_json = (step.input_mapper)(event);

    // 2. Run the child workflow.
    let handler = step.workflow.run(input_json).await?;

    // 3. Await completion, optionally with a wall-clock timeout that
    //    spans the whole child run.
    let wf_result = if let Some(d) = step.timeout {
        if let Ok(r) = crate::runtime::timeout(d, handler.result()).await {
            r?
        } else {
            let elapsed_ms = u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
            return Err(WorkflowError::StepTimeout {
                step_name: step.name.clone(),
                elapsed_ms,
            });
        }
    } else {
        handler.result().await?
    };

    // 4. Extract the terminal `StopEvent.result` JSON and pass it through
    //    the user-supplied output mapper to produce the parent step's
    //    emitted event.
    let result_json = if let Some(stop) = wf_result
        .event
        .as_any()
        .downcast_ref::<blazen_events::StopEvent>()
    {
        stop.result.clone()
    } else {
        // Non-StopEvent terminal — fall back to the type-erased
        // `to_json()` so the caller still sees a usable payload.
        wf_result.event.to_json()
    };

    Ok((step.output_mapper)(result_json))
}

/// Run a sub-workflow step with the resolved retry configuration applied.
///
/// Resolution precedence: per-step `retry_config` → workflow → pipeline →
/// provider. When a retry config is in effect, failures are retried up to
/// `max_retries` times with the configured exponential backoff.
async fn run_subworkflow_with_retry(
    step: &SubWorkflowStep,
    event: &dyn AnyEvent,
    ctx: &Context,
) -> Result<Box<dyn AnyEvent>, WorkflowError> {
    let stack = ctx.retry_stack();
    let resolved = blazen_llm::retry::resolve_retry(
        None,
        step.retry_config.as_ref(),
        stack.workflow.as_ref(),
        stack.pipeline.as_ref(),
        stack.provider.as_ref(),
    );

    let max_retries = resolved.max_retries;
    let mut last_err: Option<WorkflowError> = None;

    for attempt in 0..=max_retries {
        match run_subworkflow_once(step, event).await {
            Ok(out) => return Ok(out),
            Err(err) => {
                // Only loop on retryable failures. Without this, a
                // non-retryable error (e.g. a generation Timeout) is looped
                // `max_retries + 1` times here AND again under the
                // provider-level `RetryModel`, multiplying into a retry
                // storm. Gate on retryability and break out immediately on a
                // terminal error so we surface it without burning attempts.
                let retryable = workflow_error_is_retryable(&err);
                tracing::warn!(
                    step = %step.name,
                    attempt = attempt + 1,
                    max_attempts = max_retries + 1,
                    retryable,
                    error = %err,
                    "sub-workflow attempt failed"
                );
                last_err = Some(err);
                if !retryable {
                    break;
                }
                if attempt < max_retries {
                    let delay = compute_retry_delay(&resolved, attempt);
                    crate::runtime::sleep(delay).await;
                }
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        WorkflowError::Context("sub-workflow retry loop exited without result".to_owned())
    }))
}

/// Run every branch of a [`ParallelSubWorkflowsStep`] concurrently and
/// join via the configured [`JoinStrategy`].
///
/// `WaitAll` waits for every branch and collects their mapped outputs in
/// branch order. `FirstCompletes` resolves with a single output as soon
/// as any branch completes successfully and aborts the rest.
async fn run_parallel_subworkflows(
    step: &ParallelSubWorkflowsStep,
    event: &dyn AnyEvent,
    ctx: &Context,
) -> Result<Vec<Box<dyn AnyEvent>>, WorkflowError> {
    /// Per-branch outcome carried back from each spawned task: the
    /// branch's index in the original `branches` vec (so `WaitAll` can
    /// re-sort outputs into source order), its name (for error
    /// messages), and the [`run_subworkflow_with_retry`] result.
    type BranchOutcome = (usize, String, Result<Box<dyn AnyEvent>, WorkflowError>);

    let mut set: JoinSet<BranchOutcome> = JoinSet::new();

    for (idx, branch) in step.branches.iter().enumerate() {
        let branch_clone = branch.clone();
        let event_clone = event.clone_boxed();
        let ctx_clone = ctx.clone();
        let branch_name = branch.name.clone();
        set.spawn(async move {
            let res = run_subworkflow_with_retry(&branch_clone, &*event_clone, &ctx_clone).await;
            (idx, branch_name, res)
        });
    }

    match step.join_strategy {
        JoinStrategy::WaitAll => {
            let mut collected: Vec<(usize, Box<dyn AnyEvent>)> =
                Vec::with_capacity(step.branches.len());
            while let Some(joined) = set.join_next().await {
                let (idx, branch_name, res) = joined.map_err(|e| {
                    WorkflowError::Context(format!("parallel sub-workflow branch join failed: {e}"))
                })?;
                match res {
                    Ok(out) => collected.push((idx, out)),
                    Err(err) => {
                        // Abort the remaining branches before bubbling up.
                        set.abort_all();
                        return Err(WorkflowError::SubWorkflowFailed {
                            step_name: format!("{}::{}", step.name, branch_name),
                            message: err.to_string(),
                        });
                    }
                }
            }
            collected.sort_by_key(|(idx, _)| *idx);
            Ok(collected.into_iter().map(|(_, e)| e).collect())
        }
        JoinStrategy::FirstCompletes => {
            // Resolve as soon as the first successful branch completes.
            // Track the most recent error so we can surface it if every
            // branch fails before any succeeds.
            let mut last_err: Option<(String, WorkflowError)> = None;
            while let Some(joined) = set.join_next().await {
                let (_, branch_name, res) = joined.map_err(|e| {
                    WorkflowError::Context(format!("parallel sub-workflow branch join failed: {e}"))
                })?;
                match res {
                    Ok(out) => {
                        // Abort the remaining branches before returning.
                        set.abort_all();
                        return Ok(vec![out]);
                    }
                    Err(err) => {
                        last_err = Some((branch_name, err));
                    }
                }
            }
            let (branch_name, err) = last_err.unwrap_or_else(|| {
                (
                    String::new(),
                    WorkflowError::Context("parallel sub-workflow had no branches".to_owned()),
                )
            });
            Err(WorkflowError::SubWorkflowFailed {
                step_name: format!("{}::{}", step.name, branch_name),
                message: err.to_string(),
            })
        }
    }
}

/// Decide whether a failed sub-pipeline / sub-workflow attempt should be
/// retried by the core retry loops.
///
/// These loops sit ON TOP OF provider-level retries (`blazen-llm`'s
/// `RetryModel`, which already loops with backoff and consults
/// [`BlazenError::is_retryable`]). Retrying on ANY error here multiplied
/// failures: a single non-retryable error (e.g. a generation `Timeout`)
/// would be looped `max_retries + 1` times at the provider layer AND again
/// at each core layer, producing a retry storm. So we gate on retryability
/// and reach the inner [`BlazenError`] wherever the failure carries one.
///
/// The decision defers to [`BlazenError::is_retryable`] when an inner
/// `BlazenError` is reachable (via `StepFailed { source }` or the
/// `anyhow`-backed `Other` variant). Workflow-level timeouts mirror
/// `BlazenError::Timeout` and are treated as NON-retryable: a run that
/// already blew its deadline will just blow it again. Everything else
/// defaults to non-retryable — retries are opt-in by retryability, not the
/// default.
fn workflow_error_is_retryable(err: &WorkflowError) -> bool {
    // Reach the inner BlazenError if this WorkflowError wraps one.
    if let Some(inner) = blazen_error_from_workflow_error(err) {
        return inner.is_retryable();
    }
    match err {
        // Timeouts (per-step, whole-workflow, idle) are non-retryable:
        // mirrors `BlazenError::Timeout`. Re-running just re-times-out.
        WorkflowError::Timeout { .. }
        | WorkflowError::IdleTimeout { .. }
        | WorkflowError::StepTimeout { .. }
        // Caller/definition/structural errors are deterministic — retrying
        // cannot change the outcome.
        | WorkflowError::EventDowncastFailed { .. }
        | WorkflowError::NoHandler { .. }
        | WorkflowError::ValidationFailed(_)
        | WorkflowError::UnknownStep { .. }
        | WorkflowError::CostBudgetExceeded { .. }
        | WorkflowError::ChannelClosed
        | WorkflowError::Serialization(_)
        | WorkflowError::BinarySerialization(_)
        | WorkflowError::SnapshotVersionMismatch { .. }
        | WorkflowError::SessionRefsNotSerializable { .. }
        // Control-flow signals — never an error to retry.
        | WorkflowError::Paused
        | WorkflowError::InputRequired { .. }
        | WorkflowError::Context(_) => false,
        // Opaque failures with no recoverable `BlazenError` (a plain step
        // error, a failed sub-workflow, or an `anyhow` error) are exactly what
        // a step's configured `retry_config` is meant to retry — preserve the
        // pre-gating retry behavior here. The retry-storm fix targets only
        // *timeouts*: a real generation timeout arrives as `BlazenError::Timeout`
        // (caught by the `is_retryable()` downcast above, returning false) or as
        // one of the `*Timeout` variants above, so it never reaches this arm.
        WorkflowError::StepFailed { .. }
        | WorkflowError::SubWorkflowFailed { .. }
        | WorkflowError::Other(_) => true,
    }
}

/// Walk a [`WorkflowError`] to find an inner [`BlazenError`], if any.
///
/// A step failure boxes its source into `StepFailed { source }`, and
/// `?`-converted errors land in `Other(anyhow::Error)`; in both cases the
/// original error may be a `BlazenError` carrying real retryability
/// information. We downcast through both to recover it.
fn blazen_error_from_workflow_error(err: &WorkflowError) -> Option<&blazen_llm::BlazenError> {
    match err {
        WorkflowError::StepFailed { source, .. } => {
            source.downcast_ref::<blazen_llm::BlazenError>()
        }
        WorkflowError::Other(e) => e.downcast_ref::<blazen_llm::BlazenError>(),
        _ => None,
    }
}

/// Mirror of the private `RetryModel::compute_delay` so
/// sub-workflow retries honor the same exponential backoff /
/// max-delay / jitter semantics without depending on private
/// internals of `blazen-llm`. The jitter source is a cheap LCG
/// seeded from the system clock so we don't pull in `rand` (which
/// would gate the wasm build behind a feature).
fn compute_retry_delay(cfg: &blazen_llm::retry::RetryConfig, attempt: u32) -> Duration {
    let initial = Duration::from_millis(cfg.initial_delay_ms);
    let max = Duration::from_millis(cfg.max_delay_ms);
    // Saturating shift to avoid overflow on very large attempts.
    let factor = 1u64.checked_shl(attempt).unwrap_or(u64::MAX);
    let millis = u64::try_from(
        initial
            .as_millis()
            .saturating_mul(u128::from(factor))
            .min(u128::from(u64::MAX)),
    )
    .unwrap_or(u64::MAX);
    let mut delay = Duration::from_millis(millis).min(max);

    if cfg.jitter {
        let nanos = u128::from(u64::try_from(delay.as_nanos()).unwrap_or(u64::MAX));
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        // Random factor in [0, 50); subtract 25 to land in [-25, 24].
        let mixed = seed.wrapping_mul(2_862_933_555_777_941_757) % 50;
        // `mixed` is at most 49, well within `i128::MAX`, so the
        // try_from cannot fail in practice.
        let pct = i128::try_from(mixed).unwrap_or(0) - 25;
        let nanos_i = i128::try_from(nanos).unwrap_or(i128::MAX);
        let jitter_nanos = nanos_i.saturating_mul(pct) / 100;
        let new_nanos = nanos_i.saturating_add(jitter_nanos).max(0);
        let clamped = u64::try_from(new_nanos.min(i128::from(u64::MAX))).unwrap_or(u64::MAX);
        delay = Duration::from_nanos(clamped);
    }

    delay
}

/// Helper: emit a typed `ProgressEvent { kind: ProgressKind::Workflow }`
/// to the broadcast stream. Called after each step completes when
/// `auto_publish_events` is enabled. Total is unknown for dynamic
/// event-driven workflows so the emitted progress always carries
/// `total: None` and `percent: None`.
async fn emit_workflow_progress(
    ctx: &Context,
    counter: &Arc<AtomicU32>,
    step_name: &str,
    run_id: Uuid,
) {
    // `fetch_add` returns the *previous* value; add 1 for the post-increment.
    let prev = counter.fetch_add(1, Ordering::Relaxed);
    let current = prev.saturating_add(1);
    let progress = ProgressEvent {
        kind: ProgressKind::Workflow,
        current,
        total: None,
        percent: None,
        label: step_name.to_owned(),
        run_id,
    };
    ctx.write_event_to_stream(progress).await;
}

/// Helper: emit a `blazen::lifecycle` `DynamicEvent` to the broadcast
/// stream. Matches the closure inline-defined in the regular dispatch
/// path so sub-workflow steps publish identical lifecycle envelopes.
async fn publish_lifecycle_event(
    ctx: &Context,
    kind: &str,
    step_name: Option<&str>,
    event_type_str: Option<&str>,
    duration_ms: Option<u64>,
    error: Option<&str>,
) {
    let mut data = serde_json::Map::new();
    data.insert("kind".into(), serde_json::Value::String(kind.to_owned()));
    if let Some(s) = step_name {
        data.insert("step_name".into(), serde_json::Value::String(s.to_owned()));
    }
    if let Some(e) = event_type_str {
        data.insert("event_type".into(), serde_json::Value::String(e.to_owned()));
    }
    if let Some(d) = duration_ms {
        data.insert("duration_ms".into(), serde_json::Value::Number(d.into()));
    }
    if let Some(e) = error {
        data.insert("error".into(), serde_json::Value::String(e.to_owned()));
    }
    ctx.write_event_to_stream(DynamicEvent::from_json(
        "blazen::lifecycle",
        serde_json::Value::Object(data),
    ))
    .await;
}

#[cfg(test)]
mod retry_gate_tests {
    use super::{blazen_error_from_workflow_error, workflow_error_is_retryable};
    use crate::error::WorkflowError;

    #[test]
    fn workflow_timeouts_are_not_retryable() {
        assert!(!workflow_error_is_retryable(&WorkflowError::StepTimeout {
            step_name: "s".to_owned(),
            elapsed_ms: 1000,
        }));
        assert!(!workflow_error_is_retryable(&WorkflowError::Timeout {
            elapsed: std::time::Duration::from_secs(1),
        }));
        assert!(!workflow_error_is_retryable(&WorkflowError::IdleTimeout {
            idle: std::time::Duration::from_secs(1),
        }));
    }

    #[test]
    fn structural_errors_are_not_retryable() {
        assert!(!workflow_error_is_retryable(
            &WorkflowError::ValidationFailed("bad".to_owned())
        ));
        assert!(!workflow_error_is_retryable(&WorkflowError::NoHandler {
            event_type: "x".to_owned(),
        }));
        assert!(!workflow_error_is_retryable(&WorkflowError::ChannelClosed));
    }

    #[test]
    fn inner_blazen_timeout_via_step_failed_is_not_retryable() {
        // A non-retryable generation Timeout boxed into a StepFailed source
        // must NOT be looped — this is the exact retry-storm case Wave 1's
        // `BlazenError::is_retryable() == false` for timeouts targets.
        let inner = blazen_llm::BlazenError::timeout(1234);
        assert!(!inner.is_retryable());
        let err = WorkflowError::StepFailed {
            step_name: "s".to_owned(),
            source: Box::new(inner),
        };
        // The inner BlazenError is reachable...
        assert!(blazen_error_from_workflow_error(&err).is_some());
        // ...and the loop would NOT retry it.
        assert!(!workflow_error_is_retryable(&err));
    }

    #[test]
    fn inner_blazen_retryable_via_step_failed_is_retryable() {
        // A genuinely transient transport error stays retryable so we don't
        // regress legitimate retries.
        let inner = blazen_llm::BlazenError::request("connection reset");
        assert!(inner.is_retryable());
        let err = WorkflowError::StepFailed {
            step_name: "s".to_owned(),
            source: Box::new(inner),
        };
        assert!(workflow_error_is_retryable(&err));
    }

    #[test]
    fn inner_blazen_via_other_anyhow_is_unwrapped() {
        let inner = blazen_llm::BlazenError::timeout(50);
        let err = WorkflowError::Other(anyhow::Error::new(inner));
        assert!(blazen_error_from_workflow_error(&err).is_some());
        assert!(!workflow_error_is_retryable(&err));

        let retryable = WorkflowError::Other(anyhow::Error::new(blazen_llm::BlazenError::request(
            "reset",
        )));
        assert!(workflow_error_is_retryable(&retryable));
    }

    #[test]
    fn step_failed_with_non_blazen_source_defaults_retryable() {
        // An opaque step failure (no recoverable `BlazenError`) is what a
        // configured `retry_config` is meant to retry, so it stays retryable.
        // Only timeouts (which arrive as `BlazenError::Timeout` or a `*Timeout`
        // variant) are gated out.
        let err = WorkflowError::StepFailed {
            step_name: "s".to_owned(),
            source: "opaque".into(),
        };
        assert!(blazen_error_from_workflow_error(&err).is_none());
        assert!(workflow_error_is_retryable(&err));
    }
}
