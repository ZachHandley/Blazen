//! [`WorkflowHandler`] -- the handle returned after starting a workflow.
//!
//! Provides three consumption modes:
//!
//! 1. **Await the final result** -- via [`WorkflowHandler::result`].
//! 2. **Stream intermediate events** -- via [`WorkflowHandler::stream_events`]
//!    which subscribes to the broadcast channel that steps can publish to.
//! 3. **Control the workflow** -- via [`WorkflowHandler::pause`],
//!    [`WorkflowHandler::resume_in_place`], [`WorkflowHandler::snapshot`],
//!    [`WorkflowHandler::respond_to_input`], and [`WorkflowHandler::abort`].
//!
//! Modes 1 and 2 are composable: you can subscribe a stream first, then await
//! the final result. Mode 3 can be used alongside modes 1 and 2.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use crate::runtime::JoinHandle;
#[cfg(not(target_arch = "wasm32"))]
use crate::runtime::timeout;
use blazen_events::{AnyEvent, Event, EventEnvelope, InputResponseEvent, UsageEvent};
use blazen_llm::types::TokenUsage;
use tokio::sync::{Mutex, broadcast, mpsc, oneshot};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;

use crate::error::WorkflowError;
use crate::session_ref::SessionRefRegistry;
use crate::snapshot::WorkflowSnapshot;

/// Running aggregate of token usage and cost for a workflow run.
///
/// Updated incrementally by an accumulator task that subscribes to the
/// workflow's broadcast stream and folds each emitted
/// [`UsageEvent`](blazen_events::UsageEvent) into the running totals.
/// Exposed via [`WorkflowHandler::usage_total`] / [`WorkflowHandler::cost_total_usd`]
/// during the run and surfaced on [`WorkflowResult`] once the run completes.
#[derive(Debug, Default, Clone)]
pub(crate) struct UsageTotals {
    pub usage: TokenUsage,
    pub cost_usd: f64,
}

/// The result of a completed workflow run.
///
/// Owns the terminal event AND the session-ref registry that backs any
/// `__blazen_session_ref__` markers carried by the event payload, so markers
/// remain resolvable for as long as the caller holds the result. Also
/// surfaces aggregated token usage and cost summed from every
/// [`UsageEvent`](blazen_events::UsageEvent) emitted on the workflow's
/// broadcast stream during the run.
#[derive(Debug)]
pub struct WorkflowResult {
    pub event: Box<dyn AnyEvent>,
    pub session_refs: Arc<SessionRefRegistry>,
    /// Total token usage aggregated across all LLM/embed/image/audio calls
    /// during this workflow run, summed from emitted
    /// [`UsageEvent`](blazen_events::UsageEvent)s.
    pub usage_total: TokenUsage,
    /// Total cost in USD across the workflow run.
    pub cost_total_usd: f64,
}

/// Commands sent from the handler to the event loop via the control channel.
pub(crate) enum WorkflowControl {
    /// Park the event loop. Events stop being dispatched to steps but
    /// the loop stays alive and responsive to further control commands.
    Pause,
    /// Resume a parked event loop.
    Resume,
    /// Capture a [`WorkflowSnapshot`] without stopping the loop.
    /// The snapshot is sent back via the enclosed oneshot.
    Snapshot {
        reply: oneshot::Sender<Result<WorkflowSnapshot, WorkflowError>>,
    },
    /// Tear down the event loop. The loop exits and the spawned task completes.
    Abort,
    /// Deliver a human-in-the-loop response to a workflow that auto-parked
    /// on an [`InputRequestEvent`]. The loop unparks and injects the response
    /// as a routable event.
    InputResponse(InputResponseEvent),
    /// Inject an externally-supplied event into the running loop's queue,
    /// routed through the normal step registry. Does NOT unpark.
    Emit(EventEnvelope),
}

/// Handle to a running workflow.
///
/// Created by [`Workflow::run`](crate::Workflow::run) or
/// [`Workflow::run_with_event`](crate::Workflow::run_with_event).
pub struct WorkflowHandler {
    /// Receives the final result (or error) when the workflow completes.
    result_rx: Option<oneshot::Receiver<Result<Box<dyn AnyEvent>, WorkflowError>>>,
    /// Sender side of the broadcast channel -- kept alive so we can create
    /// new subscriber receivers via `subscribe()`.
    stream_tx: broadcast::Sender<Box<dyn AnyEvent>>,
    /// Control channel to the event loop (pause/resume/snapshot/abort/input).
    control_tx: mpsc::UnboundedSender<WorkflowControl>,
    /// Handle to the spawned event loop task.
    event_loop_handle: Option<JoinHandle<()>>,
    /// The unique run identifier minted for this workflow run (or adopted
    /// from a snapshot on resume). Exposed via [`WorkflowHandler::run_id`] so
    /// callers can locate this run's checkpoint in a
    /// [`CheckpointStore`](blazen_persist::CheckpointStore).
    run_id: uuid::Uuid,
    /// Live session-ref registry for this run.
    session_refs: Arc<SessionRefRegistry>,
    /// Running aggregate of token usage and cost. Updated by the
    /// accumulator task spawned in [`WorkflowHandler::new`].
    usage_totals: Arc<Mutex<UsageTotals>>,
    /// Handle to the accumulator task that drains the broadcast stream
    /// and folds [`UsageEvent`]s into `usage_totals`. Awaited inside
    /// [`WorkflowHandler::result`] so the totals reach a steady state
    /// before they are surfaced on [`WorkflowResult`].
    usage_accumulator_handle: Option<JoinHandle<()>>,
    /// Receives history events from the event loop (requires `telemetry` feature).
    #[cfg(feature = "telemetry")]
    history_rx: Option<mpsc::UnboundedReceiver<blazen_telemetry::HistoryEvent>>,
    /// Pre-subscribed receiver created BEFORE the event loop was spawned.
    /// The first binding wrapping this handler should call
    /// [`take_initial_stream`](Self::take_initial_stream) to consume it; that
    /// guarantees events published by the very first step land on a live
    /// receiver. Subsequent subscribers use [`stream_events`](Self::stream_events)
    /// which subscribes from the current point in time.
    initial_stream_rx: Option<broadcast::Receiver<Box<dyn AnyEvent>>>,
}

impl WorkflowHandler {
    /// Create a new handler (crate-internal).
    ///
    /// Spawns an internal accumulator task that subscribes to `stream_tx`,
    /// downcasts every published event, and folds any
    /// [`UsageEvent`](blazen_events::UsageEvent) into a shared
    /// [`UsageTotals`]. The task exits naturally when every sender clone
    /// of `stream_tx` is dropped (i.e. when the workflow has completed
    /// and its `Context` has been released).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        result_rx: oneshot::Receiver<Result<Box<dyn AnyEvent>, WorkflowError>>,
        stream_tx: broadcast::Sender<Box<dyn AnyEvent>>,
        // Both receivers are pre-subscribed by the caller (Workflow::run) BEFORE
        // the event loop is spawned. This is the only race-free way to capture
        // events from the very first step, because `tokio::sync::broadcast`
        // does not buffer for late subscribers.
        mut accumulator_rx: broadcast::Receiver<Box<dyn AnyEvent>>,
        initial_stream_rx: broadcast::Receiver<Box<dyn AnyEvent>>,
        control_tx: mpsc::UnboundedSender<WorkflowControl>,
        event_loop_handle: JoinHandle<()>,
        run_id: uuid::Uuid,
        session_refs: Arc<SessionRefRegistry>,
        #[cfg(feature = "telemetry")] history_rx: Option<
            mpsc::UnboundedReceiver<blazen_telemetry::HistoryEvent>,
        >,
    ) -> Self {
        let usage_totals = Arc::new(Mutex::new(UsageTotals::default()));
        let totals_for_task = Arc::clone(&usage_totals);
        let accumulator_handle = crate::runtime::spawn(async move {
            loop {
                match accumulator_rx.recv().await {
                    Ok(boxed) => {
                        if let Some(usage) = boxed.as_any().downcast_ref::<UsageEvent>() {
                            let mut totals = totals_for_task.lock().await;
                            totals.usage.add(&TokenUsage {
                                prompt_tokens: usage.prompt_tokens,
                                completion_tokens: usage.completion_tokens,
                                total_tokens: usage.total_tokens,
                                reasoning_tokens: usage.reasoning_tokens,
                                cached_input_tokens: usage.cached_input_tokens,
                                cache_creation_tokens: 0,
                                audio_input_tokens: usage.audio_input_tokens,
                                audio_output_tokens: usage.audio_output_tokens,
                            });
                            if let Some(cost) = usage.cost_usd {
                                totals.cost_usd += cost;
                            }
                        }
                    }
                    // Lagged: best-effort accumulator, just keep going.
                    // We deliberately swallow lag rather than fail the
                    // workflow because the broadcast buffer is sized for
                    // user-facing streams, not for guaranteed delivery.
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    // Closed: every sender clone has been dropped, the
                    // workflow is fully torn down.
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        Self {
            result_rx: Some(result_rx),
            stream_tx,
            control_tx,
            event_loop_handle: Some(event_loop_handle),
            run_id,
            session_refs,
            usage_totals,
            usage_accumulator_handle: Some(accumulator_handle),
            #[cfg(feature = "telemetry")]
            history_rx,
            initial_stream_rx: Some(initial_stream_rx),
        }
    }

    /// Consume the pre-subscribed initial event stream.
    ///
    /// Returns `Some(stream)` on the first call and `None` on subsequent
    /// calls. The returned stream was subscribed BEFORE the event loop was
    /// spawned, so it never misses events published by the very first step.
    ///
    /// Bindings that wrap this handler should call this exactly once at
    /// construction time and hand the returned stream out the first time the
    /// user requests `stream_events()`. For additional concurrent subscribers
    /// (or for re-subscribing after the first stream is exhausted) use
    /// [`stream_events`](Self::stream_events), which subscribes from the
    /// current point in time.
    pub fn take_initial_stream(
        &mut self,
    ) -> Option<impl tokio_stream::Stream<Item = Box<dyn AnyEvent>> + Send + Unpin + use<>> {
        self.initial_stream_rx
            .take()
            .map(|rx| BroadcastStream::new(rx).filter_map(std::result::Result::ok))
    }

    /// Snapshot the current aggregated [`TokenUsage`] for this run.
    ///
    /// Safe to call at any point during or after the run; reads through a
    /// `tokio::sync::Mutex` so callers see a consistent view of the
    /// accumulator's state at the moment of the call. After
    /// [`result`](Self::result) has returned, the value matches the
    /// `usage_total` field on the returned [`WorkflowResult`].
    pub async fn usage_total(&self) -> TokenUsage {
        let totals = self.usage_totals.lock().await;
        totals.usage.clone()
    }

    /// Snapshot the current aggregated cost in USD for this run.
    ///
    /// Sums [`UsageEvent::cost_usd`](blazen_events::UsageEvent::cost_usd)
    /// across every emitted usage event; events with `cost_usd == None`
    /// contribute zero. After [`result`](Self::result) has returned, the
    /// value matches the `cost_total_usd` field on the returned
    /// [`WorkflowResult`].
    pub async fn cost_total_usd(&self) -> f64 {
        let totals = self.usage_totals.lock().await;
        totals.cost_usd
    }

    /// Get a clone of the session-ref registry handle.
    ///
    /// Bindings call this after [`result`](Self::result) to resolve any
    /// `__blazen_session_ref__` markers carried by the final event,
    /// ensuring identity-preserving access to live Python / JS objects
    /// passed via event payloads.
    #[must_use]
    pub fn session_refs(&self) -> Arc<SessionRefRegistry> {
        Arc::clone(&self.session_refs)
    }

    /// The unique run identifier for this workflow run.
    ///
    /// Minted when the workflow was started via [`Workflow::run`](crate::Workflow::run)
    /// (and friends), or adopted from the resumed snapshot's `run_id` when the
    /// handler was produced by [`Workflow::resume`](crate::Workflow::resume) /
    /// `Workflow::resume_from` (persist feature). This matches the `run_id`
    /// stored in the context metadata and, when a checkpoint store is
    /// configured, the key under which this run's `WorkflowCheckpoint` is
    /// persisted — so `store.load(&handler.run_id())` returns this run's
    /// checkpoint.
    #[must_use]
    pub fn run_id(&self) -> uuid::Uuid {
        self.run_id
    }

    /// Take the result receiver out of the handler so a supervisor can
    /// await the terminal event WITHOUT consuming the handler.
    ///
    /// This leaves the control / stream / usage surface of the handler
    /// live, so a supervisor (e.g. the pipeline executor) can keep the
    /// `WorkflowHandler` alive in an [`Arc`] and forward
    /// [`pause`](Self::pause) / [`resume_in_place`](Self::resume_in_place) /
    /// [`snapshot`](Self::snapshot) / [`respond_to_input`](Self::respond_to_input)
    /// to the running workflow while awaiting its result on the returned
    /// receiver.
    ///
    /// Returns `None` if the receiver was already taken (e.g. by a prior
    /// call to this method or by [`result`](Self::result)).
    ///
    /// Note: a supervisor that drives the result via the returned receiver
    /// bypasses the cleanup chain that [`result`](Self::result) performs
    /// (event-loop join + broadcast drain). When the supervisor drops the
    /// `Arc<WorkflowHandler>`, the handler's [`Drop`] sends `Abort` to tear
    /// down the inner event loop, which is correct once the terminal event
    /// has already arrived.
    pub fn take_result_rx(
        &mut self,
    ) -> Option<oneshot::Receiver<Result<Box<dyn AnyEvent>, WorkflowError>>> {
        self.result_rx.take()
    }

    /// Await the final workflow result.
    ///
    /// Consumes the handler. Returns the terminal event (typically a
    /// [`StopEvent`](blazen_events::StopEvent)) or a [`WorkflowError`].
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop task
    /// was dropped before sending a result.
    ///
    /// # Panics
    ///
    /// Panics if `result()` was already called on this handler (the result
    /// receiver can only be consumed once).
    pub async fn result(mut self) -> Result<WorkflowResult, WorkflowError> {
        let rx = self
            .result_rx
            .take()
            .expect("result() called after result was already consumed");
        let event = rx.await.unwrap_or(Err(WorkflowError::ChannelClosed))?;

        // The cleanup chain below (event-loop join + broadcast drop +
        // usage-accumulator drain) is meaningful on native — it keeps tokio
        // task lifecycle deterministic for napi-rs / Node.js shutdown — but
        // on wasm32 it deadlocks workerd: each await needs a JS event-loop
        // turn to poll the spawn_local'd futures, but a single
        // wasm-bindgen export call doesn't yield to the host between
        // sequential awaits. Workerd then trips its "code had hung"
        // detector before the chain can complete.
        //
        // Skipping the chain on wasm32 is safe: spawn_local'd tasks are
        // garbage-collected with the `WebAssembly.Instance`, there's no
        // tokio runtime to keep alive, and the JS-binding caller is
        // expected to drop the handler immediately after `result()`.
        // The workerd request resolves cleanly because the result event
        // is already on the oneshot before this function is awaited from
        // the wasm-sdk's `WasmWorkflow::run` (which yields_to_js after
        // dispatching, see `crates/blazen-wasm-sdk/src/handler.rs`).
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Wait for the event loop task to fully exit so there are no
            // orphaned Tokio tasks keeping runtimes alive (critical for
            // napi-rs / Node.js).
            if let Some(handle) = self.event_loop_handle.take() {
                let _ = handle.await;
            }

            // Drop our owned sender clone so the accumulator task observes
            // a closed broadcast channel once every other sender (held by
            // the event loop's Context clones) has also been released.
            // This must happen BEFORE we await the accumulator handle,
            // otherwise the task would hang waiting for further events
            // that can never arrive.
            let (drained_stream_tx, _) = broadcast::channel::<Box<dyn AnyEvent>>(1);
            let owned_sender = std::mem::replace(&mut self.stream_tx, drained_stream_tx);
            drop(owned_sender);

            // Drain the accumulator with a 50 ms timeout. Every step task
            // has completed by this point, so anything relevant is already
            // buffered. We do NOT wait for the broadcast channel's senders
            // to fully drop because `Context` clones may stay alive in
            // binding-side wrappers (e.g. napi-rs `JsContext`) until the
            // host GC reclaims them, which is unpredictable.
            if let Some(mut handle) = self.usage_accumulator_handle.take()
                && timeout(Duration::from_millis(50), &mut handle)
                    .await
                    .is_err()
            {
                handle.abort();
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Drop the event-loop handle without awaiting; on wasm32 there's
            // no tokio runtime to keep alive and `spawn_local`'d / our
            // microtask-driven tasks complete on their own once their last
            // ready signal lands.
            self.event_loop_handle.take();

            // Explicitly abort the accumulator. On native we let the
            // broadcast close naturally (every `Sender` clone drops once
            // the event loop's `Context` releases), but on wasi/Workers a
            // step handler's `JsContext` clone can outlive the event loop
            // until JS GC reclaims it — which may be never within the
            // request lifetime. Without this abort, the accumulator's
            // `recv().await` stays Pending forever, leaving a permanently-
            // queued task that re-schedules a microtask drain on every
            // tick and trips workerd's "code had hung" detector on the
            // next request handled by the same isolate.
            if let Some(handle) = self.usage_accumulator_handle.take() {
                handle.abort();
            }
        }

        let totals = self.usage_totals.lock().await.clone();
        let session_refs = Arc::clone(&self.session_refs);
        Ok(WorkflowResult {
            event,
            session_refs,
            usage_total: totals.usage,
            cost_total_usd: totals.cost_usd,
        })
    }

    /// Subscribe to intermediate events published by steps via
    /// [`Context::write_event_to_stream`](crate::Context::write_event_to_stream).
    ///
    /// Each call returns a fresh stream starting from the current point in
    /// time (events published before the subscription are not replayed).
    ///
    /// This method borrows `&self` so you can subscribe one or more streams
    /// and still later call [`result`](Self::result) (or `.await` the handler).
    pub fn stream_events(
        &self,
    ) -> impl tokio_stream::Stream<Item = Box<dyn AnyEvent>> + Send + Unpin + use<> {
        let rx = self.stream_tx.subscribe();
        BroadcastStream::new(rx).filter_map(std::result::Result::ok)
    }

    /// Park the event loop in place.
    ///
    /// The loop stops dispatching events to steps but stays alive and
    /// responsive to [`resume_in_place`](Self::resume_in_place),
    /// [`snapshot`](Self::snapshot), [`respond_to_input`](Self::respond_to_input),
    /// and [`abort`](Self::abort) calls.
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn pause(&self) -> Result<(), WorkflowError> {
        self.control_tx
            .send(WorkflowControl::Pause)
            .map_err(|_| WorkflowError::ChannelClosed)
    }

    /// Resume a parked event loop.
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn resume_in_place(&self) -> Result<(), WorkflowError> {
        self.control_tx
            .send(WorkflowControl::Resume)
            .map_err(|_| WorkflowError::ChannelClosed)
    }

    /// Capture a [`WorkflowSnapshot`] without stopping the loop.
    ///
    /// For a quiescent snapshot (no in-flight steps), call [`pause`](Self::pause)
    /// first, then `snapshot()`, then optionally [`resume_in_place`](Self::resume_in_place)
    /// or [`abort`](Self::abort).
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub async fn snapshot(&self) -> Result<WorkflowSnapshot, WorkflowError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.control_tx
            .send(WorkflowControl::Snapshot { reply: reply_tx })
            .map_err(|_| WorkflowError::ChannelClosed)?;
        reply_rx.await.unwrap_or(Err(WorkflowError::ChannelClosed))
    }

    /// Deliver a human-in-the-loop response to a workflow that auto-parked
    /// on an [`InputRequestEvent`].
    ///
    /// The event loop unparks and injects the response as a routable event.
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn respond_to_input(&self, response: InputResponseEvent) -> Result<(), WorkflowError> {
        self.control_tx
            .send(WorkflowControl::InputResponse(response))
            .map_err(|_| WorkflowError::ChannelClosed)
    }

    /// Inject an external event into the running workflow (Temporal-signal style).
    ///
    /// Routed through the step registry exactly like a step output. Does not
    /// unpark a paused loop -- an explicit [`pause`](Self::pause) is respected.
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn emit<E>(&self, event: E) -> Result<(), WorkflowError>
    where
        E: Event + serde::Serialize,
    {
        self.emit_boxed(Box::new(event))
    }

    /// Type-erased variant for binding shims that already hold a boxed event.
    ///
    /// Routed through the step registry exactly like a step output. Does not
    /// unpark a paused loop -- an explicit [`pause`](Self::pause) is respected.
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn emit_boxed(&self, event: Box<dyn AnyEvent>) -> Result<(), WorkflowError> {
        let envelope = EventEnvelope::new(event, Some("__external".to_owned()));
        self.control_tx
            .send(WorkflowControl::Emit(envelope))
            .map_err(|_| WorkflowError::ChannelClosed)
    }

    /// Tear down the event loop.
    ///
    /// After this call the loop exits and any pending [`result`](Self::result)
    /// will resolve with [`WorkflowError::ChannelClosed`].
    ///
    /// # Errors
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has already exited.
    pub fn abort(&self) -> Result<(), WorkflowError> {
        self.control_tx
            .send(WorkflowControl::Abort)
            .map_err(|_| WorkflowError::ChannelClosed)
    }

    /// Collect the workflow execution history after the workflow completes.
    ///
    /// This method drains all history events from the internal channel and
    /// returns a [`WorkflowHistory`](blazen_telemetry::WorkflowHistory)
    /// with properly sequenced events.
    ///
    /// Should be called **after** [`result()`](Self::result) or
    /// [`pause()`](Self::pause) to ensure all history events have been
    /// emitted by the event loop.
    ///
    /// Returns `None` if history collection was not enabled on the
    /// [`WorkflowBuilder`](crate::WorkflowBuilder) or if the history
    /// receiver was already consumed.
    ///
    /// Requires the `telemetry` feature.
    #[cfg(feature = "telemetry")]
    pub fn collect_history(
        &mut self,
        run_id: uuid::Uuid,
        workflow_name: String,
    ) -> Option<blazen_telemetry::WorkflowHistory> {
        let mut rx = self.history_rx.take()?;
        let mut history = blazen_telemetry::WorkflowHistory::new(run_id, workflow_name);

        // Drain all events from the channel (the sender side is dropped
        // when the event loop exits, so try_recv will eventually return
        // Empty or Disconnected).
        while let Ok(mut event) = rx.try_recv() {
            event.sequence = history.events.len() as u64;
            history.events.push(event);
        }

        Some(history)
    }
}

impl Drop for WorkflowHandler {
    fn drop(&mut self) {
        // Best-effort abort so the spawned event-loop task doesn't leak.
        // Ignore errors — the loop may have already exited.
        let _ = self.control_tx.send(WorkflowControl::Abort);
    }
}
