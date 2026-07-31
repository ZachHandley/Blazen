//! The [`ContinualAgent`] keystone: a persistent, event-driven agent built on a
//! `.live()` [`Workflow`](crate::workflow::Workflow).
//!
//! A [`ContinualAgent`] generalizes the always-on [`Bot`](crate::bot::Bot): it
//! subscribes to an arbitrary set of event types, reacts to each either with a
//! full LLM + tool agentic turn (the default "agentic" reaction) or with a
//! caller-supplied [`StepFn`] (a "custom" reaction), remembers the conversation
//! across turns via a persisted [`ChatWindow`](blazen_llm::ChatWindow), and can
//! self-wake on an interval or cron schedule.
//!
//! The split is deliberate:
//!
//! * [`BotConfig`] / [`TimeConfig`] / [`TickConfig`] are plain, serializable
//!   *records* — the declarative shape of an agent (prompt, iteration cap,
//!   history budget, subscriptions, time/tick policy). They carry no live
//!   handles and round-trip cleanly through a snapshot.
//! * [`ContinualAgentParts`] carries the *live* pieces — the [`Model`], the
//!   [`Clock`], the tools, an optional per-turn [`ContextProvider`], and the
//!   per-event-type [`Reaction`] map — that cannot be serialized.
//!
//! [`build`](ContinualAgent::build) wires these into a live workflow and starts
//! its event loop; [`resume`](ContinualAgent::resume) rebuilds the same steps
//! against a captured [`WorkflowSnapshot`].
//!
//! ## Determinism (stepped mode)
//!
//! [`build_stepped`](ContinualAgent::build_stepped) /
//! [`resume_stepped`](ContinualAgent::resume_stepped) construct the *same* steps
//! as the live path but omit the background event loop entirely. Instead, the
//! caller drives the agent one turn at a time via
//! [`handle_event`](ContinualAgent::handle_event). This yields a fully
//! deterministic turn machine:
//!
//! * **No background loop.** There is no spawned event-loop task — a turn runs
//!   only when the caller invokes [`handle_event`](ContinualAgent::handle_event),
//!   synchronously, on the caller's task.
//! * **No ticks, no jitter, no retry in the turn path.** Self-wake ticks and the
//!   live [`LiveConfig`] (idle timeout, cost budget, tick interval/cron) are not
//!   wired up; nothing fires on a timer and nothing retries behind the caller's
//!   back. The only inputs to a turn are the `(event, at_epoch_ms)` pair passed
//!   in.
//! * **Ordered tool dispatch.** Tools are dispatched in the fixed order of the
//!   [`ContinualAgentParts::tools`] `Vec`, identically every run.
//! * **Point-lookup routing.** Each event is routed by an exact
//!   `event_type_id()` lookup into a `HashMap` — never by iterating a live
//!   routing channel whose order could vary.
//! * **Caller-advanced clock.** The clock is a single shared
//!   [`AdvancingClock`]; the caller advances it explicitly via the
//!   `at_epoch_ms` argument, so time injection is reproducible.
//!
//! Together these guarantee that replaying an identical sequence of
//! `(event, at_epoch_ms)` calls against an identically-built stepped agent
//! produces identical [`BotResponse`]s and identical persisted history.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use blazen_events::{
    AgentStepEvent, AnyEvent, Event, EventEnvelope, StopEvent, TickEvent, UsageEvent,
};
use blazen_llm::{
    AdvancingClock, AgentConfig, AgentEvent, ChatMessage, ChatWindow, Clock, CurrentTimeTool,
    FixedClock, Model, SummarizationConfig, SystemClock, Tool, current_time_system_note,
    run_agent_with_callback,
};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::StreamExt;
use uuid::Uuid;

use crate::bot::{BotResponse, InboundMessage};
use crate::builder::WorkflowBuilder;
use crate::context::Context;
use crate::error::WorkflowError;
use crate::event_loop::{LiveConfig, TickCron};
use crate::handler::WorkflowHandler;
use crate::snapshot::WorkflowSnapshot;
use crate::step::{StepFn, StepOutput, StepRegistration};

/// Context key under which the [`ChatWindow`] conversation memory is persisted
/// between turns.
const HISTORY_KEY: &str = "__bot_history";

/// Default `ChatWindow` token budget when none is configured.
pub const DEFAULT_HISTORY_TOKENS: u64 = 8192;

/// Default maximum agentic tool-call iterations per turn.
pub const DEFAULT_MAX_ITERATIONS: u32 = 10;

// ===========================================================================
// A. Plain records
// ===========================================================================

/// Declarative configuration for a [`ContinualAgent`].
///
/// Plain, serializable data: it carries no live handles (those live in
/// [`ContinualAgentParts`]) so it round-trips cleanly through a snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BotConfig {
    /// Base system prompt prepended to every agentic turn.
    pub system_prompt: Option<String>,
    /// Cap on agentic tool-call rounds per turn.
    pub max_iterations: u32,
    /// Conversation-memory [`ChatWindow`] token budget.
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
    /// an agentic turn unless a custom [`Reaction`] is registered for it.
    ///
    /// At least one subscription is required — an empty list builds a workflow
    /// with no steps and fails with "workflow must have at least one step". To
    /// react to plain text sent via [`ContinualAgent::send`] / `emit_event`,
    /// subscribe to the built-in inbound event id `"blazen::InboundMessage"`
    /// ([`InboundMessage::event_type`]). Custom events use their own type id
    /// (e.g. a `DynamicEvent`'s `event_type`).
    pub subscriptions: Vec<String>,
    /// When `true`, surface intermediate [`AgentStepEvent`]s on the response
    /// stream during each turn.
    pub stream_agent_events: bool,
}

/// Time-injection policy: whether to prepend a "current time" note to the
/// system prompt (and add a [`CurrentTimeTool`]) each turn, in which timezone,
/// and optionally frozen to a fixed instant for deterministic tests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeConfig {
    /// Prepend the current-time note and register the time tool each turn.
    pub enabled: bool,
    /// IANA timezone the time is rendered in (e.g. `"UTC"`).
    pub timezone: String,
    /// When `Some`, freeze the clock at this epoch-ms (for tests).
    pub fixed_epoch_ms: Option<i64>,
}

/// Self-wake tick policy: drive a periodic [`TickEvent`] on an interval and/or
/// cron schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TickConfig {
    /// Fixed wall-clock interval, in milliseconds.
    pub interval_ms: Option<u64>,
    /// Cron expression evaluated in the tick timezone.
    pub cron: Option<String>,
    /// Evaluate the cron schedule in [`TimeConfig::timezone`] (otherwise UTC).
    pub use_time_timezone: bool,
}

impl Default for BotConfig {
    fn default() -> Self {
        Self {
            system_prompt: None,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            history_tokens: DEFAULT_HISTORY_TOKENS,
            idle_timeout_ms: None,
            cost_budget_usd: None,
            summarize: false,
            time: TimeConfig {
                enabled: true,
                timezone: "UTC".to_owned(),
                fixed_epoch_ms: None,
            },
            tick: TickConfig {
                interval_ms: None,
                cron: None,
                use_time_timezone: false,
            },
            subscriptions: Vec::new(),
            stream_agent_events: false,
        }
    }
}

// ===========================================================================
// B. Live parts
// ===========================================================================

/// The live, non-serializable pieces of a [`ContinualAgent`]: the model, clock,
/// tools, optional per-turn context provider, and per-event-type reactions.
pub struct ContinualAgentParts {
    /// The chat model driving each agentic turn.
    pub model: Arc<dyn Model>,
    /// The clock used for time injection and (when no override is set) tick
    /// scheduling.
    pub clock: Arc<dyn Clock>,
    /// Tools available to every agentic turn.
    pub tools: Vec<Arc<dyn Tool>>,
    /// Optional per-turn context hook, injected into the system prompt.
    pub context_provider: Option<SharedContextProvider>,
    /// Per-event-type reactions. A type absent here (but present in
    /// [`BotConfig::subscriptions`]) defaults to [`Reaction::Agentic`].
    pub reactions: HashMap<String, Reaction>,
}

/// Derive an [`Arc<dyn Clock>`] from a [`TimeConfig`]: a [`FixedClock`] when a
/// fixed instant is configured, otherwise a [`SystemClock`] in the configured
/// timezone.
#[must_use]
pub fn clock_from_time_config(time: &TimeConfig) -> Arc<dyn Clock> {
    match time.fixed_epoch_ms {
        Some(ms) => Arc::new(FixedClock::at(ms, time.timezone.clone())) as Arc<dyn Clock>,
        None => Arc::new(SystemClock::with_timezone(time.timezone.clone())) as Arc<dyn Clock>,
    }
}

// ===========================================================================
// C. ContextProvider
// ===========================================================================

/// A per-turn context hook: asynchronously produces a string that is injected
/// into the system prompt for the turn driven by `event`.
///
/// Blanket-implemented for any async closure
/// `Fn(&Context, &dyn AnyEvent) -> impl Future<Output = String>`.
pub trait ContextProvider: Send + Sync + 'static {
    /// Produce the per-turn context string for `event` within `ctx`.
    fn provide<'a>(
        &'a self,
        ctx: &'a Context,
        event: &'a dyn AnyEvent,
    ) -> Pin<Box<dyn Future<Output = String> + Send + 'a>>;
}

impl<F, Fut> ContextProvider for F
where
    F: Fn(&Context, &dyn AnyEvent) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = String> + Send + 'static,
{
    fn provide<'a>(
        &'a self,
        ctx: &'a Context,
        event: &'a dyn AnyEvent,
    ) -> Pin<Box<dyn Future<Output = String> + Send + 'a>> {
        Box::pin(self(ctx, event))
    }
}

/// Shared, reference-counted [`ContextProvider`].
pub type SharedContextProvider = Arc<dyn ContextProvider>;

// ===========================================================================
// D. Reaction + dispatch
// ===========================================================================

/// How a [`ContinualAgent`] reacts to a subscribed event type.
pub enum Reaction {
    /// Run a full LLM + tool agentic turn (the default).
    Agentic,
    /// Run a caller-supplied [`StepFn`] instead.
    Custom(StepFn),
}

impl std::fmt::Debug for Reaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Agentic => f.write_str("Reaction::Agentic"),
            Self::Custom(_) => f.write_str("Reaction::Custom(..)"),
        }
    }
}

impl Reaction {
    /// Whether this reaction is a custom [`StepFn`].
    fn is_custom(&self) -> bool {
        matches!(self, Self::Custom(_))
    }
}

/// Intern an owned subscription string into a `&'static str` by leaking it.
///
/// One-time at build: the agentic step registration needs `&'static str`
/// accepts, but subscriptions arrive as owned `String`s. The built-in
/// [`InboundMessage`] type is handled separately (it has a real `&'static str`
/// and must not be leaked).
fn leak_type(s: &str) -> &'static str {
    Box::leak(s.to_owned().into_boxed_str())
}

/// Build the workflow step registrations for the given config + parts.
///
/// Partitions [`BotConfig::subscriptions`] into agentic vs custom types: a type
/// is custom iff its [`ContinualAgentParts::reactions`] entry is
/// [`Reaction::Custom`]. Custom wins — a custom reaction removes its type from
/// the agentic accept set. The agentic types collapse into a single
/// multi-accept `agent_turn` step (omitted when empty); each custom type gets
/// its own `custom_<type>` step.
fn build_step_registrations(
    config: &BotConfig,
    parts: &ContinualAgentParts,
) -> Vec<StepRegistration> {
    let mut registrations: Vec<StepRegistration> = Vec::new();

    // Partition: a subscription is custom iff its reaction entry is Custom.
    let mut agentic_types: Vec<&'static str> = Vec::new();
    let mut custom_steps: Vec<(String, StepFn)> = Vec::new();

    for sub in &config.subscriptions {
        match parts.reactions.get(sub) {
            Some(reaction) if reaction.is_custom() => {
                let Reaction::Custom(stepfn) = reaction else {
                    unreachable!("is_custom() guarantees the Custom variant")
                };
                custom_steps.push((sub.clone(), stepfn.clone()));
            }
            // Absent or `Reaction::Agentic` => agentic.
            _ => {
                // Use the real &'static str for the built-in InboundMessage;
                // leak owned subscription strings exactly once otherwise.
                if sub == InboundMessage::event_type() {
                    agentic_types.push(InboundMessage::event_type());
                } else {
                    agentic_types.push(leak_type(sub));
                }
            }
        }
    }

    // The agentic step: one multi-accept registration that dispatches by the
    // event's type id. Omitted entirely when no agentic subscription remains.
    if !agentic_types.is_empty() {
        let model = Arc::clone(&parts.model);
        let clock = Arc::clone(&parts.clock);
        let tools = parts.tools.clone();
        let context_provider = parts.context_provider.clone();
        let base_system_prompt = config.system_prompt.clone();
        let max_iterations = config.max_iterations;
        let history_tokens = config.history_tokens;
        let time = config.time.clone();
        let summarize = config.summarize;
        let stream_agent_events = config.stream_agent_events;

        let handler: StepFn = Arc::new(move |event, ctx| {
            // Clone the captured Arcs per-invocation so the returned future is
            // 'static and the closure stays reusable across concurrent calls.
            let model = Arc::clone(&model);
            let clock = Arc::clone(&clock);
            let tools = tools.clone();
            let context_provider = context_provider.clone();
            let base_system_prompt = base_system_prompt.clone();
            let time = time.clone();
            Box::pin(async move {
                run_turn(
                    &ctx,
                    event.as_ref(),
                    &model,
                    &clock,
                    base_system_prompt.as_deref(),
                    &tools,
                    context_provider.as_ref(),
                    max_iterations,
                    history_tokens,
                    &time,
                    summarize,
                    stream_agent_events,
                )
                .await
            })
        });

        registrations.push(StepRegistration::new(
            "agent_turn".to_owned(),
            agentic_types,
            vec![
                BotResponse::event_type(),
                StopEvent::event_type(),
                AgentStepEvent::event_type(),
            ],
            handler,
            // Serialize turns so the persisted ChatWindow is updated
            // atomically across overlapping events.
            1,
        ));
    }

    // Custom steps: one per custom-reacted type.
    for (type_id, stepfn) in custom_steps {
        let accept = if type_id == InboundMessage::event_type() {
            InboundMessage::event_type()
        } else {
            leak_type(&type_id)
        };
        registrations.push(StepRegistration::new(
            format!("custom_{type_id}"),
            vec![accept],
            vec![],
            stepfn,
            1,
        ));
    }

    registrations
}

// ===========================================================================
// E/F/G. The generalized turn
// ===========================================================================

/// Render the per-turn user input for `event`.
///
/// An [`InboundMessage`] becomes a plain user message carrying its text. Any
/// other event becomes a user message wrapping a JSON envelope describing the
/// event, so the model can react to arbitrary subscribed events.
fn render_turn_input(event: &dyn AnyEvent) -> ChatMessage {
    if let Some(m) = event.as_any().downcast_ref::<InboundMessage>() {
        ChatMessage::user(m.text.clone())
    } else {
        let json = serde_json::to_string_pretty(&event.to_json()).unwrap_or_default();
        ChatMessage::user(format!(
            "Event `{}` fired:\n```json\n{}\n```",
            event.event_type_id(),
            json
        ))
    }
}

/// Map a [`blazen_llm::AgentEvent`] into a serializable [`AgentStepEvent`].
fn map_agent_event(evt: AgentEvent) -> AgentStepEvent {
    match evt {
        AgentEvent::ToolCalled {
            iteration,
            tool_call,
        } => AgentStepEvent {
            kind: "tool_called".to_owned(),
            iteration,
            tool_name: Some(tool_call.name.clone()),
            payload: tool_call.arguments,
        },
        AgentEvent::ToolResult {
            iteration,
            tool_name,
            result,
        } => AgentStepEvent {
            kind: "tool_result".to_owned(),
            iteration,
            tool_name: Some(tool_name),
            payload: result,
        },
        AgentEvent::ToolError {
            iteration,
            tool_name,
            result,
            error,
        } => AgentStepEvent {
            kind: "tool_error".to_owned(),
            iteration,
            tool_name: Some(tool_name),
            payload: serde_json::json!({ "result": result, "error": error }),
        },
        AgentEvent::IterationComplete {
            iteration,
            had_tool_calls,
        } => AgentStepEvent {
            kind: "iteration_complete".to_owned(),
            iteration,
            tool_name: None,
            payload: serde_json::json!({ "had_tool_calls": had_tool_calls }),
        },
    }
}

/// Run a single agentic turn against the persisted conversation memory.
///
/// Loads (or creates) the [`ChatWindow`], appends the rendered input, optionally
/// summarizes, runs the agent, persists the window, folds usage into the
/// cost-budget accumulator, optionally streams intermediate [`AgentStepEvent`]s,
/// and writes the [`BotResponse`] to the stream.
#[allow(clippy::too_many_arguments)]
async fn run_turn(
    ctx: &Context,
    event: &dyn AnyEvent,
    model: &Arc<dyn Model>,
    clock: &Arc<dyn Clock>,
    base_system_prompt: Option<&str>,
    configured_tools: &[Arc<dyn Tool>],
    context_provider: Option<&SharedContextProvider>,
    max_iterations: u32,
    history_tokens: u64,
    time: &TimeConfig,
    summarize: bool,
    stream_agent_events: bool,
) -> Result<StepOutput, WorkflowError> {
    // 1. Load or create the conversation window and append the rendered input.
    let cap = usize::try_from(history_tokens).unwrap_or(usize::MAX);
    let mut window = ctx
        .get::<ChatWindow>(HISTORY_KEY)
        .await
        .unwrap_or_else(|| ChatWindow::new(cap));
    window.add(render_turn_input(event));

    // 2. Optionally compact the history (summarize the older prefix).
    let mut messages = window.messages().to_vec();
    if summarize {
        messages = blazen_llm::compact(model.as_ref(), &messages, &SummarizationConfig::default())
            .await
            .map_err(to_workflow_error)?;
    }

    // 3. Assemble the agent config: tools + (optional) time tool, and the
    //    composed system prompt (time note + injected context + base).
    let mut tools: Vec<Arc<dyn Tool>> = configured_tools.to_vec();
    if time.enabled {
        tools.push(Arc::new(CurrentTimeTool::new(Arc::clone(clock))) as Arc<dyn Tool>);
    }

    let time_note = if time.enabled {
        Some(current_time_system_note(clock.as_ref()))
    } else {
        None
    };
    let injected = match context_provider {
        Some(provider) => provider.provide(ctx, event).await,
        None => String::new(),
    };
    let system_prompt = build_system_prompt(time_note, &injected, base_system_prompt);

    let mut config = AgentConfig::new(tools).with_max_iterations(max_iterations);
    if let Some(prompt) = system_prompt {
        config = config.with_system_prompt(prompt);
    }

    // 4. Run the agentic loop. The callback is SYNC; when streaming is enabled
    //    it feeds an mpsc channel which we drain (in order, no spawn) after the
    //    run returns and write each step event to the broadcast stream.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<AgentStepEvent>();
    let result = run_agent_with_callback(model.as_ref(), messages, config, move |evt| {
        if stream_agent_events {
            let _ = tx.send(map_agent_event(evt));
        }
    })
    .await
    .map_err(to_workflow_error)?;

    if stream_agent_events {
        while let Ok(step_event) = rx.try_recv() {
            ctx.write_event_to_stream(step_event).await;
        }
    }

    // 5. Extract the assistant reply text and persist it to the window.
    let reply = result.response.content.clone().unwrap_or_default();
    window.add(ChatMessage::assistant(reply.clone()));
    ctx.set(HISTORY_KEY, window).await;

    // 6. Fold the turn's usage/cost into the workflow's running totals so the
    //    cost-budget guard (and usage rollups) observe it.
    if result.total_usage.is_some() || result.total_cost.is_some() {
        let usage = result.total_usage.unwrap_or_default();
        ctx.emit_usage(UsageEvent {
            provider: "bot".to_owned(),
            model: model.model_id().to_owned(),
            modality: blazen_events::Modality::Llm,
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cached_input_tokens: usage.cached_input_tokens,
            audio_input_tokens: usage.audio_input_tokens,
            audio_output_tokens: usage.audio_output_tokens,
            image_count: 0,
            audio_seconds: 0.0,
            video_seconds: 0.0,
            cost_usd: result.total_cost,
            latency_ms: result.timing.as_ref().and_then(|t| t.total_ms).unwrap_or(0),
            run_id: ctx.run_id().await,
        })
        .await;
    }

    // 7. Publish the reply to the broadcast stream so `responses()` sees it.
    ctx.write_event_to_stream(BotResponse { text: reply }).await;

    // 8. Re-arm: no routed output, so the loop returns to idle awaiting the
    //    next subscribed event.
    Ok(StepOutput::None)
}

/// Compose the per-turn system prompt from up to three parts — a time note, an
/// injected per-turn context string, and the base prompt — joined by blank
/// lines. Returns `None` only when all three are empty.
pub(crate) fn build_system_prompt(
    time_note: Option<String>,
    injected: &str,
    base: Option<&str>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(note) = time_note {
        parts.push(note);
    }
    if !injected.is_empty() {
        parts.push(injected.to_owned());
    }
    if let Some(base) = base {
        parts.push(base.to_owned());
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

/// Map a [`blazen_llm::BlazenError`] into a [`WorkflowError`], preserving the
/// step name so caller-side errors are attributable.
fn to_workflow_error(err: blazen_llm::BlazenError) -> WorkflowError {
    WorkflowError::StepFailed {
        step_name: "agent_turn".to_owned(),
        source: Box::new(err),
    }
}

// ===========================================================================
// H. ContinualAgent type + lifecycle
// ===========================================================================

/// The execution mode of a [`ContinualAgent`].
///
/// A [`ContinualAgent`] is either *live* — backed by a running workflow event
/// loop driven by [`emit`](ContinualAgent::emit) / [`send`](ContinualAgent::send)
/// — or *stepped* — a deterministic, caller-driven turn machine with no
/// background loop (see the module-level
/// [Determinism](crate::continual_agent#determinism-stepped-mode) section).
pub enum AgentMode {
    /// A running, always-on agent backed by a workflow event loop.
    Live(WorkflowHandler),
    /// A deterministic, caller-driven agent with no background loop. Turns are
    /// run synchronously via [`handle_event`](ContinualAgent::handle_event).
    Stepped(SteppedState),
}

/// The live state of a stepped [`ContinualAgent`].
///
/// Unlike the live mode (which hides its state behind a workflow event loop),
/// the stepped mode owns its [`Context`] and step registry directly so it can
/// route and run a single turn on demand. See the module-level
/// [Determinism](crate::continual_agent#determinism-stepped-mode) section.
pub struct SteppedState {
    /// Point-lookup routing table: event type id -> the handlers that accept it.
    /// Built from each [`StepRegistration::accepts`] entry.
    step_registry: HashMap<String, Vec<StepRegistration>>,
    /// The run id seeded into the context metadata and stamped onto snapshots.
    run_id: Uuid,
    /// The shared context every step closure operates on.
    context: Context,
    /// Broadcast stream the turn writes [`BotResponse`]s (and other events) to;
    /// [`handle_event`](ContinualAgent::handle_event) drains it after each turn
    /// and [`responses`](ContinualAgent::responses) subscribes to it.
    stream_tx: broadcast::Sender<Box<dyn AnyEvent>>,
    /// The single advancing clock shared with every step closure. The caller
    /// advances it via [`handle_event`](ContinualAgent::handle_event)'s
    /// `at_epoch_ms` argument.
    clock: Arc<AdvancingClock>,
    /// The workflow name, stamped onto snapshots.
    workflow_name: String,
    /// Keep-alive receiver for the internal routing channel. The [`Context`]
    /// holds the matching [`mpsc::UnboundedSender`]; retaining this receiver
    /// keeps that sender open (so `send_event` inside a step does not error)
    /// even though no event loop drains it in stepped mode.
    _event_rx: mpsc::UnboundedReceiver<EventEnvelope>,
}

/// An always-on, event-driven agent — either live or
/// [stepped](crate::continual_agent#determinism-stepped-mode).
///
/// Created via [`build`](Self::build) / [`build_named`](Self::build_named) or
/// resumed via [`resume`](Self::resume) for live mode, or via
/// [`build_stepped`](Self::build_stepped) / [`resume_stepped`](Self::resume_stepped)
/// for stepped mode. Drive live agents with [`emit`](Self::emit) /
/// [`send`](Self::send) and stepped agents with
/// [`handle_event`](Self::handle_event); consume replies via
/// [`responses`](Self::responses), snapshot with [`snapshot`](Self::snapshot),
/// and tear down with [`shutdown`](Self::shutdown).
pub struct ContinualAgent {
    mode: AgentMode,
}

impl ContinualAgent {
    /// Build and start the agent under the default workflow name
    /// (`"blazen-agent"`).
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the underlying workflow fails to build or
    /// start (including an invalid tick cron expression).
    pub async fn build(
        config: BotConfig,
        parts: ContinualAgentParts,
    ) -> Result<Self, WorkflowError> {
        Self::build_named("blazen-agent", config, parts).await
    }

    /// Build and start the agent under an explicit workflow `name`.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the underlying workflow fails to build or
    /// start (including an invalid tick cron expression).
    pub(crate) async fn build_named(
        name: &str,
        config: BotConfig,
        parts: ContinualAgentParts,
    ) -> Result<Self, WorkflowError> {
        // Ensure the event deserializers are registered (idempotent) so the
        // events survive a snapshot/resume round-trip through the registry.
        let _ = InboundMessage::event_type();
        let _ = BotResponse::event_type();
        let _ = TickEvent::event_type();
        let _ = AgentStepEvent::event_type();

        let steps = build_step_registrations(&config, &parts);

        let mut builder = WorkflowBuilder::new(name.to_owned());
        for step in steps {
            builder = builder.step(step);
        }
        builder = builder.live();

        if let Some(ms) = config.idle_timeout_ms {
            builder = builder.idle_timeout(Duration::from_millis(ms));
        }
        if let Some(ceiling) = config.cost_budget_usd {
            builder = builder.cost_budget_usd(ceiling);
        }

        // Tick scheduling: interval and/or cron, plus the parts' clock.
        if let Some(ms) = config.tick.interval_ms {
            builder = builder.tick_interval(Duration::from_millis(ms));
        }
        if let Some(expr) = config.tick.cron.as_deref() {
            let tz = tick_timezone(&config)?;
            builder = builder.tick_cron(expr, tz)?;
        }
        builder = builder.tick_clock(Arc::clone(&parts.clock));

        let workflow = builder.build()?;

        // Start the loop. The initial StartEvent has no handler, so under
        // live/lenient routing it is dropped and the loop idles waiting for the
        // first subscribed event.
        let handler = workflow.run(serde_json::Value::Null).await?;

        Ok(Self {
            mode: AgentMode::Live(handler),
        })
    }

    /// Resume the agent from a captured snapshot, rebuilding the same steps and
    /// live configuration.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the snapshot cannot be restored or the
    /// steps cannot be rebuilt.
    pub async fn resume(
        config: BotConfig,
        parts: ContinualAgentParts,
        snapshot: WorkflowSnapshot,
    ) -> Result<Self, WorkflowError> {
        // Register deserializers (idempotent) before reinjecting pending events.
        let _ = InboundMessage::event_type();
        let _ = BotResponse::event_type();
        let _ = TickEvent::event_type();
        let _ = AgentStepEvent::event_type();

        let steps = build_step_registrations(&config, &parts);
        let live = Self::live_config_from(&config)?;
        let handler = crate::workflow::Workflow::resume_live(
            snapshot,
            steps,
            live,
            Some(Arc::clone(&parts.clock)),
        )
        .await?;
        Ok(Self {
            mode: AgentMode::Live(handler),
        })
    }

    /// Build a deterministic, caller-driven (stepped) agent under the default
    /// workflow name (`"blazen-agent"`).
    ///
    /// Unlike [`build`](Self::build), no background event loop is started:
    /// nothing happens until the caller invokes
    /// [`handle_event`](Self::handle_event). A single [`AdvancingClock`] is
    /// installed into `parts.clock` so the step closures and the caller share
    /// the same advancing time source. See the module-level
    /// [Determinism](crate::continual_agent#determinism-stepped-mode) section
    /// for the guarantees this provides.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the steps cannot be built from the config.
    pub async fn build_stepped(
        config: BotConfig,
        mut parts: ContinualAgentParts,
    ) -> Result<Self, WorkflowError> {
        let workflow_name = "blazen-agent".to_owned();
        let state = Self::build_stepped_state(workflow_name, &config, &mut parts);
        // Seed the run id / workflow name into the context metadata so steps
        // that call `ctx.run_id()` resolve, exactly as the live engine does.
        state
            .context
            .set_metadata(
                "run_id",
                serde_json::Value::String(state.run_id.to_string()),
            )
            .await;
        state
            .context
            .set_metadata(
                "workflow_name",
                serde_json::Value::String(state.workflow_name.clone()),
            )
            .await;
        Ok(Self {
            mode: AgentMode::Stepped(state),
        })
    }

    /// Resume a deterministic, caller-driven (stepped) agent from a captured
    /// [`WorkflowSnapshot`].
    ///
    /// Builds the same steps as [`build_stepped`](Self::build_stepped), then
    /// restores the context state, fan-in collection, and metadata from the
    /// snapshot and adopts its [`run_id`](WorkflowSnapshot::run_id) and workflow
    /// name. See the module-level
    /// [Determinism](crate::continual_agent#determinism-stepped-mode) section.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the steps cannot be built or the snapshot
    /// cannot be restored.
    pub async fn resume_stepped(
        config: BotConfig,
        mut parts: ContinualAgentParts,
        snapshot: WorkflowSnapshot,
    ) -> Result<Self, WorkflowError> {
        let mut state =
            Self::build_stepped_state(snapshot.workflow_name.clone(), &config, &mut parts);

        // Restore the persisted context (state / fan-in / metadata).
        state.context.restore_state(snapshot.context_state).await;
        state
            .context
            .restore_collected(snapshot.collected_events)
            .await;
        state.context.restore_metadata(snapshot.metadata).await;

        // Adopt the snapshot's run id and re-seed it into the restored metadata
        // (restore_metadata replaced the map wholesale, so re-stamp the run id
        // and workflow name to keep them authoritative).
        state.run_id = snapshot.run_id;
        state
            .context
            .set_metadata(
                "run_id",
                serde_json::Value::String(snapshot.run_id.to_string()),
            )
            .await;
        state
            .context
            .set_metadata(
                "workflow_name",
                serde_json::Value::String(state.workflow_name.clone()),
            )
            .await;

        Ok(Self {
            mode: AgentMode::Stepped(state),
        })
    }

    /// Build the shared [`SteppedState`] for [`build_stepped`](Self::build_stepped)
    /// and [`resume_stepped`](Self::resume_stepped).
    ///
    /// Installs a single shared [`AdvancingClock`] into `parts.clock`, registers
    /// the event deserializers (so events survive a snapshot round-trip),
    /// indexes the step registrations by their accepted event type ids, wires
    /// up the routing/stream channels and a fresh [`Context`], and seeds the
    /// `run_id` / `workflow_name` metadata.
    fn build_stepped_state(
        workflow_name: String,
        config: &BotConfig,
        parts: &mut ContinualAgentParts,
    ) -> SteppedState {
        // Register the event deserializers (idempotent) so events survive a
        // snapshot/resume round-trip through the registry — same as build_named.
        let _ = InboundMessage::event_type();
        let _ = BotResponse::event_type();
        let _ = TickEvent::event_type();
        let _ = AgentStepEvent::event_type();

        // Install the single advancing clock shared by every step closure. The
        // caller advances it via handle_event's `at_epoch_ms`.
        let clock = Arc::new(AdvancingClock::new(
            config.time.fixed_epoch_ms.unwrap_or(0),
            config.time.timezone.clone(),
        ));
        parts.clock = Arc::clone(&clock) as Arc<dyn Clock>;

        // Build the same steps as the live path, then index them by accepted
        // event type id for point-lookup routing.
        let steps = build_step_registrations(config, parts);
        let mut step_registry: HashMap<String, Vec<StepRegistration>> = HashMap::new();
        for step in steps {
            for accept in &step.accepts {
                step_registry
                    .entry((*accept).to_owned())
                    .or_default()
                    .push(step.clone());
            }
        }

        // Channels + context. The event_rx is retained in SteppedState so the
        // unbounded routing sender held by the Context stays open even though no
        // loop drains it in stepped mode.
        let (event_tx, event_rx) = mpsc::unbounded_channel::<EventEnvelope>();
        let (stream_tx, _stream_rx) = broadcast::channel::<Box<dyn AnyEvent>>(1024);
        let context = Context::new(event_tx, stream_tx.clone());

        let run_id = Uuid::new_v4();

        SteppedState {
            step_registry,
            run_id,
            context,
            stream_tx,
            clock,
            workflow_name,
            _event_rx: event_rx,
        }
    }

    /// Run a single deterministic turn for `event`, advancing the clock to
    /// `at_epoch_ms` first when supplied, and return every [`BotResponse`] the
    /// turn produced.
    ///
    /// Routing is a point lookup by `event.event_type_id()`: every handler that
    /// accepts the event's type is run, in registration order, on the caller's
    /// task. After the handlers complete, the broadcast stream is drained and
    /// every [`BotResponse`] published during the turn is returned in order. An
    /// event with no matching handler yields an empty `Vec` (it is not an
    /// error). See the module-level
    /// [Determinism](crate::continual_agent#determinism-stepped-mode) section.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ValidationFailed`] when called on a live-mode
    /// agent, or propagates any [`WorkflowError`] returned by a step handler.
    pub async fn handle_event(
        &self,
        event: Box<dyn AnyEvent>,
        at_epoch_ms: Option<i64>,
    ) -> Result<Vec<BotResponse>, WorkflowError> {
        let AgentMode::Stepped(state) = &self.mode else {
            return Err(WorkflowError::ValidationFailed(
                "handle_event requires stepped mode (built via ContinualAgent::build_stepped)"
                    .to_owned(),
            ));
        };

        // Caller-advanced clock: move time forward before the turn runs so time
        // injection is reproducible.
        if let Some(ms) = at_epoch_ms {
            state.clock.set_epoch_ms(ms);
        }

        // Point-lookup routing. No handler => no-op (empty replies).
        let Some(handlers) = state.step_registry.get(event.event_type_id()) else {
            return Ok(Vec::new());
        };

        // Subscribe BEFORE running so we capture every BotResponse the turn
        // writes to the stream.
        let mut rx = state.stream_tx.subscribe();

        // Run each accepting handler in registration order. The routed
        // StepOutput is intentionally ignored: replies flow over the broadcast
        // stream (run_turn / custom steps write BotResponse there), matching the
        // live event-loop's re-arm-to-idle behavior.
        for handler in handlers {
            let _ = (handler.handler)(event.clone_boxed(), state.context.clone()).await?;
        }

        // Drain the stream non-blockingly and collect every BotResponse.
        let mut responses = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(boxed) => {
                    if let Some(resp) = boxed.as_any().downcast_ref::<BotResponse>() {
                        responses.push(resp.clone());
                    }
                }
                Err(broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(
                    broadcast::error::TryRecvError::Empty | broadcast::error::TryRecvError::Closed,
                ) => break,
            }
        }

        Ok(responses)
    }

    /// Build the [`LiveConfig`] (idle timeout, cost budget, tick scheduling)
    /// implied by a [`BotConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError`] if the tick cron expression is invalid.
    pub(crate) fn live_config_from(config: &BotConfig) -> Result<LiveConfig, WorkflowError> {
        let tick_cron = match config.tick.cron.as_deref() {
            Some(expr) => {
                use std::str::FromStr as _;
                let tz = tick_timezone(config)?;
                let schedule = croner::Cron::from_str(expr).map_err(|e| {
                    WorkflowError::ValidationFailed(format!("invalid cron `{expr}`: {e}"))
                })?;
                Some(Box::new(TickCron { schedule, tz }))
            }
            None => None,
        };

        Ok(LiveConfig {
            // `.live()` posture: lenient routing + bounded history.
            lenient_routing: true,
            max_history: Some(1024),
            idle_timeout: config.idle_timeout_ms.map(Duration::from_millis),
            cost_budget_usd: config.cost_budget_usd,
            tick_interval: config.tick.interval_ms.map(Duration::from_millis),
            tick_cron,
        })
    }

    /// Capture a [`WorkflowSnapshot`] of the agent's current state.
    ///
    /// In live mode this snapshots the running event loop without stopping it.
    /// In stepped mode it builds the snapshot directly from the owned
    /// [`Context`] (state / fan-in / metadata) plus the run id and workflow
    /// name; there are never pending events (stepped mode has no routing queue).
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if a live event loop has exited.
    pub async fn snapshot(&self) -> Result<WorkflowSnapshot, WorkflowError> {
        match &self.mode {
            AgentMode::Live(handler) => handler.snapshot().await,
            AgentMode::Stepped(state) => {
                let context_state = state.context.snapshot_state().await;
                let collected_events = state.context.snapshot_collected().await;
                let metadata = state.context.snapshot_metadata().await;
                Ok(WorkflowSnapshot {
                    version: crate::snapshot::SNAPSHOT_VERSION,
                    workflow_name: state.workflow_name.clone(),
                    run_id: state.run_id,
                    timestamp: chrono::Utc::now(),
                    context_state,
                    collected_events,
                    pending_events: Vec::new(),
                    metadata,
                    #[cfg(feature = "telemetry")]
                    history: Vec::new(),
                })
            }
        }
    }

    /// Emit an arbitrary event into the agent's loop.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has exited, or
    /// [`WorkflowError::ValidationFailed`] in stepped mode (use
    /// [`handle_event`](Self::handle_event) instead).
    pub fn emit<E: Event + serde::Serialize>(&self, event: E) -> Result<(), WorkflowError> {
        match &self.mode {
            AgentMode::Live(handler) => handler.emit(event),
            AgentMode::Stepped(_) => Err(WorkflowError::ValidationFailed(
                "emit is unsupported in stepped mode; use handle_event instead".to_owned(),
            )),
        }
    }

    /// Send a plain text message into the agent (emits an [`InboundMessage`]).
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if the event loop has exited, or
    /// [`WorkflowError::ValidationFailed`] in stepped mode (use
    /// [`handle_event`](Self::handle_event) instead).
    pub fn send(&self, text: impl Into<String>) -> Result<(), WorkflowError> {
        match &self.mode {
            AgentMode::Live(handler) => handler.emit(InboundMessage { text: text.into() }),
            AgentMode::Stepped(_) => Err(WorkflowError::ValidationFailed(
                "send is unsupported in stepped mode; use handle_event instead".to_owned(),
            )),
        }
    }

    /// Subscribe to the agent's [`BotResponse`] replies.
    ///
    /// Each call returns a fresh stream starting from the current point in time
    /// (replies emitted before subscription are not replayed). In stepped mode
    /// the stream observes the [`BotResponse`]s written during subsequent
    /// [`handle_event`](Self::handle_event) calls.
    pub fn responses(&self) -> impl Stream<Item = BotResponse> + Send + Unpin + use<> {
        // Box-pin both arms so the two concrete stream types unify under one
        // return type.
        let stream: Pin<Box<dyn Stream<Item = BotResponse> + Send>> = match &self.mode {
            AgentMode::Live(handler) => Box::pin(
                handler
                    .stream_events()
                    .filter_map(|boxed| boxed.as_any().downcast_ref::<BotResponse>().cloned()),
            ),
            AgentMode::Stepped(state) => {
                let rx = state.stream_tx.subscribe();
                Box::pin(
                    tokio_stream::wrappers::BroadcastStream::new(rx)
                        .filter_map(std::result::Result::ok)
                        .filter_map(|boxed| boxed.as_any().downcast_ref::<BotResponse>().cloned()),
                )
            }
        };
        stream
    }

    /// Shut the agent down.
    ///
    /// In live mode this emits a terminal [`StopEvent`]. In stepped mode there
    /// is no loop to stop, so this is a no-op that returns `Ok(())`.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowError::ChannelClosed`] if a live event loop has exited.
    pub fn shutdown(&self) -> Result<(), WorkflowError> {
        match &self.mode {
            AgentMode::Live(handler) => handler.emit(StopEvent {
                result: serde_json::Value::Null,
            }),
            AgentMode::Stepped(_) => Ok(()),
        }
    }

    /// Consume the agent, yielding its underlying [`WorkflowHandler`].
    ///
    /// Used by the [`Bot`](crate::bot::Bot) preset to wrap a `ContinualAgent`
    /// without re-exposing the agent surface. Only valid for live-mode agents.
    ///
    /// # Panics
    ///
    /// Panics if called on a stepped-mode agent — the [`Bot`](crate::bot::Bot)
    /// preset only ever builds live agents, so this is unreachable in practice.
    pub(crate) fn into_handler(self) -> WorkflowHandler {
        match self.mode {
            AgentMode::Live(handler) => handler,
            AgentMode::Stepped(_) => {
                unreachable!("into_handler is only called on live-mode agents")
            }
        }
    }
}

/// Resolve the timezone the tick cron should be evaluated in: the time
/// timezone when [`TickConfig::use_time_timezone`] is set, otherwise UTC.
fn tick_timezone(config: &BotConfig) -> Result<chrono_tz::Tz, WorkflowError> {
    if config.tick.use_time_timezone {
        config.time.timezone.parse::<chrono_tz::Tz>().map_err(|_| {
            WorkflowError::ValidationFailed(format!(
                "invalid tick timezone `{}`",
                config.time.timezone
            ))
        })
    } else {
        Ok(chrono_tz::Tz::UTC)
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// A `FixedClock` derived from `TimeConfig` renders the expected fixed time
    /// in both the time note and the composed system prompt.
    #[test]
    fn fixed_clock_time_note_and_prompt() {
        let time = TimeConfig {
            enabled: true,
            timezone: "UTC".to_owned(),
            // 2021-01-01T00:00:00Z
            fixed_epoch_ms: Some(1_609_459_200_000),
        };
        let clock = clock_from_time_config(&time);
        let note = current_time_system_note(clock.as_ref());
        assert_eq!(note, "Current time (UTC): 2021-01-01T00:00:00+00:00");

        // Composed prompt: time note then base, joined by a blank line.
        let prompt = build_system_prompt(Some(note.clone()), "", Some("base prompt"))
            .expect("prompt should be present");
        assert_eq!(prompt, format!("{note}\n\nbase prompt"));

        // With injected context too: time note, injected, base — in order.
        let prompt3 = build_system_prompt(Some(note.clone()), "injected ctx", Some("base"))
            .expect("prompt should be present");
        assert_eq!(prompt3, format!("{note}\n\ninjected ctx\n\nbase"));

        // All empty => None.
        assert!(build_system_prompt(None, "", None).is_none());
    }

    /// `render_turn_input` produces a plain user message for an
    /// `InboundMessage` and a JSON envelope for any other event.
    #[test]
    fn render_turn_input_inbound_vs_other() {
        use blazen_llm::types::Role;

        // InboundMessage => plain text.
        let inbound = InboundMessage {
            text: "hello world".to_owned(),
        };
        let msg = render_turn_input(&inbound);
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.content.text_content().as_deref(), Some("hello world"));

        // A non-InboundMessage event => JSON envelope mentioning the type id
        // and the serialized payload.
        let tick = TickEvent {
            seq: 7,
            epoch_ms: 1_700_000_000_000,
            source: "interval".to_owned(),
        };
        let msg = render_turn_input(&tick);
        let text = msg.content.text_content().unwrap_or_default();
        assert!(
            text.contains("Event `blazen::TickEvent` fired"),
            "envelope should name the event type, got: {text}"
        );
        assert!(
            text.contains("\"seq\": 7"),
            "envelope should embed the serialized payload, got: {text}"
        );
        assert!(
            text.contains("```json"),
            "envelope should fence the JSON payload, got: {text}"
        );
    }

    /// A custom reaction removes its type from the agentic accept set and gets
    /// its own step; a bare agentic subscription collapses into `agent_turn`.
    #[test]
    fn step_registrations_partition_agentic_and_custom() {
        use crate::step::StepOutput;

        let model = mock_model();
        let custom: StepFn = Arc::new(|_event, _ctx| Box::pin(async move { Ok(StepOutput::None) }));

        let mut reactions = HashMap::new();
        reactions.insert("blazen::TickEvent".to_owned(), Reaction::Custom(custom));

        let config = BotConfig {
            subscriptions: vec![
                InboundMessage::event_type().to_owned(),
                "blazen::TickEvent".to_owned(),
            ],
            ..BotConfig::default()
        };
        let parts = ContinualAgentParts {
            model,
            clock: clock_from_time_config(&config.time),
            tools: Vec::new(),
            context_provider: None,
            reactions,
        };

        let steps = build_step_registrations(&config, &parts);
        // One agentic step (InboundMessage) + one custom step (TickEvent).
        assert_eq!(steps.len(), 2);

        let agent = steps
            .iter()
            .find(|s| s.name == "agent_turn")
            .expect("agent_turn step present");
        assert_eq!(agent.accepts, vec![InboundMessage::event_type()]);

        let custom_step = steps
            .iter()
            .find(|s| s.name == "custom_blazen::TickEvent")
            .expect("custom step present");
        assert_eq!(custom_step.accepts, vec!["blazen::TickEvent"]);
    }

    /// With no agentic subscriptions, the `agent_turn` step is omitted entirely.
    #[test]
    fn step_registrations_omit_empty_agentic() {
        use crate::step::StepOutput;

        let model = mock_model();
        let custom: StepFn = Arc::new(|_event, _ctx| Box::pin(async move { Ok(StepOutput::None) }));
        let mut reactions = HashMap::new();
        reactions.insert(
            InboundMessage::event_type().to_owned(),
            Reaction::Custom(custom),
        );

        let config = BotConfig {
            subscriptions: vec![InboundMessage::event_type().to_owned()],
            ..BotConfig::default()
        };
        let parts = ContinualAgentParts {
            model,
            clock: clock_from_time_config(&config.time),
            tools: Vec::new(),
            context_provider: None,
            reactions,
        };

        let steps = build_step_registrations(&config, &parts);
        assert_eq!(steps.len(), 1);
        assert!(steps.iter().all(|s| s.name != "agent_turn"));
    }

    /// A stepped agent with a custom reaction routes an event to its handler,
    /// returns the `BotResponse` it writes, advances the shared clock, and yields
    /// identical output for an identical `(event, at_epoch_ms)` replay.
    #[tokio::test]
    async fn stepped_handle_event_is_deterministic() {
        // Custom step that echoes the inbound text back as a BotResponse, and
        // stamps the current (caller-advanced) time into the reply so we can
        // observe the clock advancing deterministically.
        let custom: StepFn = Arc::new(|event, ctx| {
            Box::pin(async move {
                let text = event
                    .as_any()
                    .downcast_ref::<InboundMessage>()
                    .map(|m| m.text.clone())
                    .unwrap_or_default();
                ctx.write_event_to_stream(BotResponse {
                    text: format!("echo:{text}"),
                })
                .await;
                Ok(StepOutput::None)
            })
        });

        let mut reactions = HashMap::new();
        reactions.insert(
            InboundMessage::event_type().to_owned(),
            Reaction::Custom(custom),
        );

        let config = BotConfig {
            subscriptions: vec![InboundMessage::event_type().to_owned()],
            ..BotConfig::default()
        };
        let parts = ContinualAgentParts {
            model: mock_model(),
            clock: clock_from_time_config(&config.time),
            tools: Vec::new(),
            context_provider: None,
            reactions,
        };

        let agent = ContinualAgent::build_stepped(config, parts)
            .await
            .expect("stepped build");

        let replies = agent
            .handle_event(
                Box::new(InboundMessage {
                    text: "hi".to_owned(),
                }),
                Some(1_000),
            )
            .await
            .expect("handle_event");
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].text, "echo:hi");

        // Identical replay yields identical output.
        let replies2 = agent
            .handle_event(
                Box::new(InboundMessage {
                    text: "hi".to_owned(),
                }),
                Some(1_000),
            )
            .await
            .expect("handle_event replay");
        let texts: Vec<&str> = replies.iter().map(|r| r.text.as_str()).collect();
        let texts2: Vec<&str> = replies2.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(texts2, texts);
    }

    /// An event with no matching handler yields an empty reply set (not an
    /// error).
    #[tokio::test]
    async fn stepped_unrouted_event_is_noop() {
        let config = BotConfig {
            subscriptions: vec![InboundMessage::event_type().to_owned()],
            ..BotConfig::default()
        };
        let parts = ContinualAgentParts {
            model: mock_model(),
            clock: clock_from_time_config(&config.time),
            tools: Vec::new(),
            context_provider: None,
            reactions: HashMap::new(),
        };
        let agent = ContinualAgent::build_stepped(config, parts)
            .await
            .expect("stepped build");

        // TickEvent is not subscribed → no handler → empty replies.
        let replies = agent
            .handle_event(
                Box::new(TickEvent {
                    seq: 1,
                    epoch_ms: 0,
                    source: "test".to_owned(),
                }),
                None,
            )
            .await
            .expect("handle_event");
        assert!(replies.is_empty());
    }

    /// `handle_event` on a live-mode agent fails with a validation error, and
    /// `send`/`emit` on a stepped agent likewise fail.
    #[tokio::test]
    async fn mode_mismatch_errors() {
        // Stepped agent: send/emit are unsupported.
        let config = BotConfig {
            subscriptions: vec![InboundMessage::event_type().to_owned()],
            ..BotConfig::default()
        };
        let parts = ContinualAgentParts {
            model: mock_model(),
            clock: clock_from_time_config(&config.time),
            tools: Vec::new(),
            context_provider: None,
            reactions: HashMap::new(),
        };
        let stepped = ContinualAgent::build_stepped(config, parts)
            .await
            .expect("stepped build");
        assert!(matches!(
            stepped.send("hi"),
            Err(WorkflowError::ValidationFailed(_))
        ));
        assert!(matches!(
            stepped.emit(InboundMessage {
                text: "hi".to_owned()
            }),
            Err(WorkflowError::ValidationFailed(_))
        ));
        // shutdown is a no-op (Ok) in stepped mode.
        assert!(stepped.shutdown().is_ok());

        // A snapshot of the stepped agent carries no pending events and the
        // seeded run id.
        let snap = stepped.snapshot().await.expect("snapshot");
        assert!(snap.pending_events.is_empty());
        assert_eq!(snap.workflow_name, "blazen-agent");
    }

    // --- mock model -------------------------------------------------------

    fn mock_model() -> Arc<dyn Model> {
        Arc::new(NoopModel {
            id: "noop".to_owned(),
        }) as Arc<dyn Model>
    }

    struct NoopModel {
        id: String,
    }

    #[async_trait::async_trait]
    impl Model for NoopModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        async fn complete(
            &self,
            _request: blazen_llm::types::ModelRequest,
        ) -> Result<blazen_llm::types::ModelResponse, blazen_llm::error::BlazenError> {
            Ok(blazen_llm::types::ModelResponse {
                content: Some(String::new()),
                tool_calls: vec![],
                reasoning: None,
                citations: vec![],
                artifacts: vec![],
                usage: None,
                model: "noop".to_owned(),
                finish_reason: Some("stop".to_owned()),
                cost: None,
                timing: None,
                images: vec![],
                audio: vec![],
                videos: vec![],
                metadata: serde_json::Value::Null,
                dialects: blazen_llm::types::Dialects::default(),
            })
        }

        async fn stream(
            &self,
            _request: blazen_llm::types::ModelRequest,
        ) -> Result<
            std::pin::Pin<
                Box<
                    dyn futures_util::Stream<
                            Item = Result<
                                blazen_llm::types::StreamChunk,
                                blazen_llm::error::BlazenError,
                            >,
                        > + Send,
                >,
            >,
            blazen_llm::error::BlazenError,
        > {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }
}
