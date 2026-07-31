//! The [`ContinualAgent`] keystone for the UniFFI bindings.
//!
//! Wraps upstream [`blazen_core::continual_agent::ContinualAgent`] so foreign
//! callers (Go, Swift, Kotlin, Ruby) get the same persistent, event-driven
//! agent the Rust API exposes: a long-lived agent that subscribes to an
//! arbitrary set of event types, reacts to each either with a full LLM + tool
//! agentic turn (the default) or with a caller-supplied custom reaction,
//! remembers the conversation across turns, and can self-wake on an interval or
//! cron schedule.
//!
//! ## Shape
//!
//! Mirroring [`BotBuilder`](crate::bot::BotBuilder), all configuration is
//! supplied up front to the [`new`](ContinualAgent::new) constructor (UniFFI
//! objects are shared `Arc` handles, so a fluent interior-mutability chain is
//! awkward), and a separate async [`build`](ContinualAgent::build) wires the
//! live workflow and starts its loop.
//!
//! The declarative shape lives in the plain [`BotConfig`] / [`TimeConfig`] /
//! [`TickConfig`] records; the live pieces (model, tools, optional context
//! provider, custom reactions) are supplied as constructor arguments and
//! assembled into the core `ContinualAgentParts` at build time.
//!
//! ## Foreign callback surfaces
//!
//! - **Tools** are registered exactly as [`Bot`](crate::bot::Bot) /
//!   [`Agent`](crate::agent::Agent) do: a `Vec<Tool>` of definitions plus a
//!   single foreign-implementable [`ToolHandler`](crate::agent::ToolHandler)
//!   dispatcher, materialised via
//!   [`build_core_tools`](crate::agent::build_core_tools).
//! - **Per-turn context** is supplied via the foreign-implementable
//!   [`ContextProvider`] trait (flat, async, String-JSON in/out), bridged into
//!   the core [`blazen_core::ContextProvider`] by [`ContextProviderAdapter`].
//! - **Custom reactions** reuse the foreign-implementable
//!   [`StepHandler`](crate::workflow::StepHandler) trait — one per custom-reacted
//!   event type — adapted into the core `Reaction::Custom(StepFn)` form by the
//!   same wire-event bridge the workflow surface uses.
//!
//! ## Streaming replies
//!
//! [`responses`](ContinualAgent::responses) follows the same foreign-sink
//! pattern as [`Bot::responses`](crate::bot::Bot::responses): it consumes the
//! core agent's response stream on the shared Tokio runtime, marshals each
//! [`BotResponse`](blazen_core::bot::BotResponse) into the wire [`Event`] record
//! (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`), invokes
//! [`WorkflowEventSink::on_event`] per reply, and fires
//! [`WorkflowEventSink::on_close`] exactly once when the stream ends.

use std::collections::HashMap;
use std::sync::Arc;

use blazen_core::continual_agent::{
    BotConfig as CoreBotConfig, ContextProvider as CoreContextProvider,
    ContinualAgent as CoreContinualAgent, ContinualAgentParts as CoreContinualAgentParts,
    Reaction as CoreReaction, TickConfig as CoreTickConfig, TimeConfig as CoreTimeConfig,
    clock_from_time_config,
};
use blazen_core::{
    Context as CoreContext, StepFn as CoreStepFn, StepOutput as CoreStepOutput,
    WorkflowError as CoreWorkflowError, WorkflowSnapshot,
};
use blazen_events::{AnyEvent, DynamicEvent};

use tokio_stream::StreamExt;

use crate::agent::{ToolHandler, build_core_tools};
use crate::concrete::bases::LlmProvider;
use crate::errors::{BlazenError, BlazenResult};
use crate::llm::Tool;
use crate::llm_adapter::UniffiLlmAdapter;
use crate::workflow::{Event, StepHandler, StepOutput, WorkflowEventSink, any_event_to_wire};

// ---------------------------------------------------------------------------
// Records: declarative configuration
// ---------------------------------------------------------------------------

/// Time-injection policy for a [`ContinualAgent`].
///
/// When [`enabled`](Self::enabled) is `true`, a "current time" note is prepended
/// to the system prompt each turn and a current-time tool is added, rendered in
/// [`timezone`](Self::timezone). Setting [`fixed_epoch_ms`](Self::fixed_epoch_ms)
/// freezes the clock at a specific instant (for deterministic tests).
#[derive(Debug, Clone, uniffi::Record)]
pub struct TimeConfig {
    /// Prepend the current-time note and register the time tool each turn.
    pub enabled: bool,
    /// IANA timezone the time is rendered in (e.g. `"UTC"`).
    pub timezone: String,
    /// When set, freeze the clock at this epoch-ms (for tests).
    pub fixed_epoch_ms: Option<i64>,
}

/// Self-wake tick policy: drive a periodic tick on an interval and/or cron
/// schedule.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TickConfig {
    /// Fixed wall-clock interval, in milliseconds.
    pub interval_ms: Option<u64>,
    /// Cron expression evaluated in the tick timezone.
    pub cron: Option<String>,
    /// Evaluate the cron schedule in [`TimeConfig::timezone`] (otherwise UTC).
    pub use_time_timezone: bool,
}

/// Declarative configuration for a [`ContinualAgent`].
///
/// Plain, serializable data: it carries no live handles (those are supplied to
/// [`ContinualAgent::new`]) so it round-trips cleanly through a snapshot.
#[derive(Debug, Clone, uniffi::Record)]
pub struct BotConfig {
    /// Base system prompt prepended to every agentic turn.
    pub system_prompt: Option<String>,
    /// Cap on agentic tool-call rounds per turn.
    pub max_iterations: u32,
    /// Conversation-memory `ChatWindow` token budget.
    pub history_tokens: u64,
    /// Shut the loop down after this much idle wall-time (milliseconds).
    pub idle_timeout_ms: Option<u64>,
    /// Abort once accumulated LLM cost exceeds this USD ceiling.
    pub cost_budget_usd: Option<f64>,
    /// Compact (summarize) the older history prefix before each turn.
    pub summarize: bool,
    /// Time-injection policy.
    pub time: TimeConfig,
    /// Self-wake tick policy.
    pub tick: TickConfig,
    /// Event type identifiers this agent subscribes to. Each is dispatched as
    /// an agentic turn unless a custom reaction is registered for it.
    pub subscriptions: Vec<String>,
    /// When `true`, surface intermediate agent-step events on the response
    /// stream during each turn.
    pub stream_agent_events: bool,
}

impl From<TimeConfig> for CoreTimeConfig {
    fn from(t: TimeConfig) -> Self {
        Self {
            enabled: t.enabled,
            timezone: t.timezone,
            fixed_epoch_ms: t.fixed_epoch_ms,
        }
    }
}

impl From<TickConfig> for CoreTickConfig {
    fn from(t: TickConfig) -> Self {
        Self {
            interval_ms: t.interval_ms,
            cron: t.cron,
            use_time_timezone: t.use_time_timezone,
        }
    }
}

impl BotConfig {
    /// Build the core [`blazen_core::continual_agent::BotConfig`] from this wire
    /// record.
    fn to_core(&self) -> CoreBotConfig {
        CoreBotConfig {
            system_prompt: self.system_prompt.clone(),
            max_iterations: self.max_iterations,
            history_tokens: self.history_tokens,
            idle_timeout_ms: self.idle_timeout_ms,
            cost_budget_usd: self.cost_budget_usd,
            summarize: self.summarize,
            time: self.time.clone().into(),
            tick: self.tick.clone().into(),
            subscriptions: self.subscriptions.clone(),
            stream_agent_events: self.stream_agent_events,
        }
    }
}

// ---------------------------------------------------------------------------
// Foreign-implementable per-turn context provider
// ---------------------------------------------------------------------------

/// Foreign-language per-turn context hook for a [`ContinualAgent`].
///
/// `provide` is invoked once at the start of each agentic turn with the
/// triggering event marshalled as a JSON string (the event's `to_json` payload).
/// The returned string is injected into the turn's system prompt — return an
/// empty string to inject nothing.
///
/// ## Async story
///
/// `provide` is `async` on the Rust side. UniFFI exposes this as:
/// - Go: blocking function, safe to call from goroutines
/// - Swift: `async` method
/// - Kotlin: `suspend fun` method
/// - Ruby: blocking method (wrap in `Async { ... }` for fiber concurrency)
#[uniffi::export(with_foreign)]
#[async_trait::async_trait]
pub trait ContextProvider: Send + Sync {
    /// Produce the per-turn context string for the JSON-encoded `event_json`.
    async fn provide(&self, event_json: String) -> String;
}

/// Bridges a foreign [`ContextProvider`] into the core
/// [`blazen_core::ContextProvider`] trait. The core trait hands us a borrowed
/// `Context` + `&dyn AnyEvent`; we serialise the event to a JSON string, call
/// the foreign provider, and return its String.
struct ContextProviderAdapter {
    inner: Arc<dyn ContextProvider>,
}

impl CoreContextProvider for ContextProviderAdapter {
    fn provide<'a>(
        &'a self,
        _ctx: &'a CoreContext,
        event: &'a dyn AnyEvent,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = String> + Send + 'a>> {
        let event_json = event.to_json().to_string();
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.provide(event_json).await })
    }
}

// ---------------------------------------------------------------------------
// Custom reaction bridge: foreign StepHandler -> core Reaction::Custom(StepFn)
// ---------------------------------------------------------------------------

/// Adapt a foreign [`StepHandler`] into a core [`StepFn`](blazen_core::StepFn).
///
/// Mirrors `crate::workflow::build_step_registration`'s handler closure: each
/// invocation marshals the incoming `dyn AnyEvent` into the wire [`Event`],
/// calls the foreign handler, and converts the returned [`StepOutput`] back into
/// the core form. Errors surface as a `StepFailed` carrying the step name.
fn step_handler_to_step_fn(type_id: String, handler: Arc<dyn StepHandler>) -> CoreStepFn {
    Arc::new(move |event: Box<dyn AnyEvent>, _ctx: CoreContext| {
        let handler = Arc::clone(&handler);
        let step_name = format!("custom_{type_id}");
        Box::pin(async move {
            let wire = any_event_to_wire(&*event);
            let out = handler
                .invoke(wire)
                .await
                .map_err(|e| CoreWorkflowError::StepFailed {
                    step_name: step_name.clone(),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
            Ok(wire_step_output_to_core(out))
        })
    })
}

/// Convert the wire-format [`StepOutput`] to `blazen-core`'s native form.
///
/// A local copy of the workflow-surface conversion: the workflow module's
/// version is private, and the wire→core event bridge it needs lives there too.
fn wire_step_output_to_core(out: StepOutput) -> CoreStepOutput {
    match out {
        StepOutput::None => CoreStepOutput::None,
        StepOutput::Single { event } => CoreStepOutput::Single(wire_event_to_any(event)),
        StepOutput::Multiple { events } => {
            CoreStepOutput::Multiple(events.into_iter().map(wire_event_to_any).collect())
        }
    }
}

/// Convert a wire-format [`Event`] into a `Box<dyn AnyEvent>` for the blazen
/// event queue. Custom-reaction outputs are arbitrary foreign event types, so
/// every event is wrapped in a [`DynamicEvent`] carrying its JSON payload.
fn wire_event_to_any(ev: Event) -> Box<dyn AnyEvent> {
    let parsed: serde_json::Value = serde_json::from_str(&ev.data_json)
        .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new()));
    Box::new(DynamicEvent::from_json(ev.event_type, parsed))
}

// ---------------------------------------------------------------------------
// ContinualAgent
// ---------------------------------------------------------------------------

/// A persistent, always-on, event-driven agent.
///
/// Configure it via [`new`](Self::new) (all knobs up front), [`build`](Self::build)
/// it into a running agent, then drive it with [`send`](Self::send) /
/// [`emit_event`](Self::emit_event), consume replies via
/// [`responses`](Self::responses), [`snapshot`](Self::snapshot) it, and tear it
/// down with [`shutdown`](Self::shutdown). A captured snapshot can be replayed
/// into a fresh running agent with [`resume`](Self::resume).
#[derive(uniffi::Object)]
pub struct ContinualAgent {
    /// `None` until [`build`](Self::build) (or [`resume`](Self::resume)) wires
    /// the live core agent. Held behind an async mutex so the async methods can
    /// borrow it across `.await`.
    inner: tokio::sync::Mutex<Option<CoreContinualAgent>>,
    // --- captured live configuration (consumed by `build`) ------------------
    config: BotConfig,
    provider: Arc<dyn LlmProvider>,
    tools: Vec<Tool>,
    tool_handler: Arc<dyn ToolHandler>,
    context_provider: Option<Arc<dyn ContextProvider>>,
    reactions: HashMap<String, Arc<dyn StepHandler>>,
}

impl ContinualAgent {
    /// Assemble the core `ContinualAgentParts` from the captured live config.
    fn build_parts(&self) -> BlazenResult<CoreContinualAgentParts> {
        let core_model = UniffiLlmAdapter::into_core_model(Arc::clone(&self.provider));
        let core_tools = build_core_tools(&self.tools, &self.tool_handler)?;
        let clock = clock_from_time_config(&self.config.time.clone().into());

        let context_provider = self.context_provider.as_ref().map(|cp| {
            Arc::new(ContextProviderAdapter {
                inner: Arc::clone(cp),
            }) as Arc<dyn CoreContextProvider>
        });

        let reactions = self
            .reactions
            .iter()
            .map(|(type_id, handler)| {
                let step_fn = step_handler_to_step_fn(type_id.clone(), Arc::clone(handler));
                (type_id.clone(), CoreReaction::Custom(step_fn))
            })
            .collect::<HashMap<String, CoreReaction>>();

        Ok(CoreContinualAgentParts {
            model: core_model,
            clock,
            tools: core_tools,
            context_provider,
            reactions,
        })
    }

    /// Borrow the built core agent, erroring if [`build`](Self::build) /
    /// [`resume`](Self::resume) has not run yet.
    async fn with_inner<T>(
        &self,
        f: impl FnOnce(&CoreContinualAgent) -> Result<T, BlazenError>,
    ) -> BlazenResult<T> {
        let guard = self.inner.lock().await;
        let agent = guard.as_ref().ok_or(BlazenError::Validation {
            message: "ContinualAgent has not been built yet — call build() first".into(),
        })?;
        f(agent)
    }
}

#[uniffi::export]
impl ContinualAgent {
    /// Configure a [`ContinualAgent`] with all knobs supplied up front.
    ///
    /// - `config`: the declarative [`BotConfig`] (prompt, iteration cap, history
    ///   budget, subscriptions, time/tick policy).
    /// - `provider`: the LLM provider to drive (any per-engine class like
    ///   `OpenAiProvider`, `AnthropicProvider`, etc., or a custom `LlmProvider`).
    /// - `tools`: the tools every agentic turn may invoke. The names embedded in
    ///   each [`Tool`] must match the names `tool_handler` dispatches on.
    /// - `tool_handler`: the foreign-language executor for tool calls.
    /// - `context_provider`: optional per-turn context hook injected into the
    ///   system prompt.
    /// - `reactions`: a map of event-type → foreign [`StepHandler`]. Each entry
    ///   replaces the default agentic turn for that subscribed event type with a
    ///   caller-supplied custom reaction.
    ///
    /// The agent is not running yet — call [`build`](Self::build) to wire the
    /// live workflow and start its loop.
    #[uniffi::constructor]
    #[must_use]
    pub fn new(
        config: BotConfig,
        provider: Arc<dyn LlmProvider>,
        tools: Vec<Tool>,
        tool_handler: Arc<dyn ToolHandler>,
        context_provider: Option<Arc<dyn ContextProvider>>,
        reactions: HashMap<String, Arc<dyn StepHandler>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: tokio::sync::Mutex::new(None),
            config,
            provider,
            tools,
            tool_handler,
            context_provider,
            reactions,
        })
    }

    /// Send a plain text message into the agent, driving one agentic turn.
    ///
    /// Non-blocking: the turn runs on the agent's event loop; its reply arrives
    /// on the [`responses`](Self::responses) stream.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent has not been built yet, or if its
    /// event loop has already exited (after [`shutdown`](Self::shutdown), an
    /// idle timeout, or a cost-budget breach).
    pub fn send(&self, text: String) -> BlazenResult<()> {
        let guard = self.inner.blocking_lock();
        let agent = guard.as_ref().ok_or(BlazenError::Validation {
            message: "ContinualAgent has not been built yet — call build() first".into(),
        })?;
        agent.send(text).map_err(BlazenError::from)
    }

    /// Emit an arbitrary event into the agent's loop.
    ///
    /// `event_type` names the event class (must appear in
    /// [`BotConfig::subscriptions`] to be reacted to) and `payload_json` is its
    /// JSON-encoded payload.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent has not been built yet, if
    /// `payload_json` is not valid JSON, or if the event loop has already
    /// exited.
    pub fn emit_event(&self, event_type: String, payload_json: String) -> BlazenResult<()> {
        let payload: serde_json::Value = serde_json::from_str(&payload_json)?;
        let event = DynamicEvent::from_json(event_type, payload);
        let guard = self.inner.blocking_lock();
        let agent = guard.as_ref().ok_or(BlazenError::Validation {
            message: "ContinualAgent has not been built yet — call build() first".into(),
        })?;
        agent.emit(event).map_err(BlazenError::from)
    }

    /// Shut the agent down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) / [`emit_event`](Self::emit_event) will
    /// fail.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent has not been built yet or the event
    /// loop has already exited.
    pub fn shutdown(&self) -> BlazenResult<()> {
        let guard = self.inner.blocking_lock();
        let agent = guard.as_ref().ok_or(BlazenError::Validation {
            message: "ContinualAgent has not been built yet — call build() first".into(),
        })?;
        agent.shutdown().map_err(BlazenError::from)
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl ContinualAgent {
    /// Build the agent: wire the live workflow and start its event loop.
    ///
    /// Assembles the live model, tools, clock, context provider, and custom
    /// reactions from the captured configuration and starts the core agent. The
    /// running agent is stored internally; subsequent calls to
    /// [`send`](Self::send) / [`responses`](Self::responses) / etc. drive it.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if a tool definition is malformed, the tick cron
    /// expression is invalid, or the underlying workflow fails to build or
    /// start.
    pub async fn build(self: Arc<Self>) -> BlazenResult<()> {
        let parts = self.build_parts()?;
        let core = CoreContinualAgent::build(self.config.to_core(), parts)
            .await
            .map_err(BlazenError::from)?;
        *self.inner.lock().await = Some(core);
        Ok(())
    }

    /// Resume the agent from a previously captured [`snapshot`](Self::snapshot),
    /// rebuilding the same steps and live configuration against the restored
    /// state, and start its loop.
    ///
    /// The configuration captured by [`new`](Self::new) must match the
    /// configuration the snapshot was taken under (same subscriptions, tools,
    /// reactions). `snapshot_json` is the JSON string produced by
    /// [`snapshot`](Self::snapshot).
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent was already built, `snapshot_json`
    /// is malformed, or the steps cannot be rebuilt.
    pub async fn resume(self: Arc<Self>, snapshot_json: String) -> BlazenResult<()> {
        {
            let guard = self.inner.lock().await;
            if guard.is_some() {
                return Err(BlazenError::Validation {
                    message: "ContinualAgent is already built — resume() requires a fresh agent"
                        .into(),
                });
            }
        }
        let snapshot = WorkflowSnapshot::from_json(&snapshot_json).map_err(BlazenError::from)?;
        let parts = self.build_parts()?;
        let core = CoreContinualAgent::resume(self.config.to_core(), parts, snapshot)
            .await
            .map_err(BlazenError::from)?;
        *self.inner.lock().await = Some(core);
        Ok(())
    }

    /// Capture a resumable snapshot of the agent's current state, encoded as a
    /// JSON string, without stopping the loop. Feed the result back to a fresh
    /// agent's [`resume`](Self::resume).
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent has not been built yet or the event
    /// loop has already exited.
    pub async fn snapshot(self: Arc<Self>) -> BlazenResult<String> {
        let guard = self.inner.lock().await;
        let agent = guard.as_ref().ok_or(BlazenError::Validation {
            message: "ContinualAgent has not been built yet — call build() first".into(),
        })?;
        let snap = agent.snapshot().await.map_err(BlazenError::from)?;
        snap.to_json().map_err(BlazenError::from)
    }

    /// Stream the agent's [`BotResponse`](blazen_core::bot::BotResponse) replies
    /// to `sink` until the agent shuts down.
    ///
    /// Returns immediately; the pump runs on the shared Tokio runtime. Each
    /// reply is marshalled into the wire [`Event`] record
    /// (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`) and
    /// delivered via [`WorkflowEventSink::on_event`]. Exactly one
    /// [`WorkflowEventSink::on_close`] fires when the stream ends.
    ///
    /// Each call subscribes from the current point in time (replies emitted
    /// before the call are not replayed), so subscribe before sending the first
    /// message to avoid missing its reply.
    ///
    /// # Errors
    ///
    /// Returns [`BlazenError`] if the agent has not been built yet.
    pub async fn responses(self: Arc<Self>, sink: Arc<dyn WorkflowEventSink>) -> BlazenResult<()> {
        let mut stream = self.with_inner(|agent| Ok(agent.responses())).await?;
        tokio::spawn(async move {
            while let Some(response) = stream.next().await {
                sink.on_event(bot_response_to_wire(&response.text));
            }
            sink.on_close();
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Marshal a core `BotResponse`'s text into the wire [`Event`] record, matching
/// the `{ event_type, data_json }` shape used across the UniFFI surface (and
/// identical to [`crate::bot`]'s `bot_response_to_wire`).
fn bot_response_to_wire(text: &str) -> Event {
    Event {
        event_type: "blazen::BotResponse".to_owned(),
        data_json: serde_json::json!({ "text": text }).to_string(),
    }
}
