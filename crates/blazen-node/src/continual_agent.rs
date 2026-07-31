//! Always-on, event-driven [`ContinualAgent`](blazen_core::ContinualAgent)
//! bindings.
//!
//! A [`JsContinualAgent`] generalizes the [`Bot`](crate::bot::JsBot): it
//! subscribes to an arbitrary set of event types, reacts to each either with a
//! full LLM + tool agentic turn (the default) or with a caller-supplied custom
//! reaction, remembers the conversation across turns, and can self-wake on an
//! interval or cron schedule.
//!
//! ## Shape
//!
//! Construction mirrors the rest of the binding's idiom: a static async
//! [`create`](JsContinualAgent::create) wires the live core agent and starts
//! its loop, yielding a [`JsContinualAgent`].
//!
//! - [`JsBotConfig`] is a plain `#[napi(object)]` record carrying the
//!   declarative shape (prompt, iteration cap, history budget, subscriptions,
//!   time/tick policy). All fields are optional; omitted fields fall back to
//!   the core [`blazen_core::BotConfig`] defaults via [`JsBotConfig::to_core`].
//! - [`JsContinualAgentOptions`] carries the live pieces — tools (bridged
//!   exactly as the agent loop does via [`JsToolWrapper`]), an optional
//!   per-turn `contextProvider` JS callback, and a `reactions` map of custom
//!   per-event-type JS handlers.
//!
//! ## Streaming replies
//!
//! [`responses`](JsContinualAgent::responses) follows the same
//! `ThreadsafeFunction` fire-and-forget pattern as
//! [`Bot::responses`](crate::bot::JsBot::responses): it pumps the core
//! [`ContinualAgent::responses`](blazen_core::ContinualAgent::responses) stream
//! on the shared runtime and invokes the JS callback with a [`JsBotResponse`]
//! per reply.

use std::collections::HashMap;
use std::sync::Arc;

use napi::Status;
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use tokio_stream::StreamExt;

use blazen_core::context::Context;
use blazen_core::continual_agent::clock_from_time_config;
use blazen_core::runtime;
use blazen_core::snapshot::WorkflowSnapshot;
use blazen_core::step::{StepFn, StepOutput};
use blazen_core::{
    BotConfig as CoreBotConfig, ContextProvider as CoreContextProvider, ContinualAgent,
    ContinualAgentParts, Reaction, SharedContextProvider, TickConfig as CoreTickConfig,
    TimeConfig as CoreTimeConfig,
};
use blazen_events::{AnyEvent, DynamicEvent};

use crate::agent::{JsToolDef, JsToolWrapper, ToolHandlerTsfn};
use crate::bot::JsBotResponse;
use crate::error::workflow_error_to_napi;
use crate::providers::JsModel;
use crate::providers::model::arc_from_js_model;

// ---------------------------------------------------------------------------
// Plain config records
// ---------------------------------------------------------------------------

/// Time-injection policy for a [`JsContinualAgent`].
///
/// Mirrors [`blazen_core::TimeConfig`]. All fields are optional; omitted
/// fields fall back to the core defaults (`enabled = true`,
/// `timezone = "UTC"`, no fixed clock).
#[napi(object, js_name = "TimeConfig")]
#[derive(Default)]
pub struct JsTimeConfig {
    /// Prepend the current-time note and register the time tool each turn.
    /// Defaults to `true`.
    pub enabled: Option<bool>,
    /// IANA timezone the time is rendered in (e.g. `"UTC"`). Defaults to
    /// `"UTC"`.
    pub timezone: Option<String>,
    /// When set, freeze the clock at this epoch-ms (for deterministic tests).
    #[napi(js_name = "fixedEpochMs")]
    pub fixed_epoch_ms: Option<i64>,
}

impl JsTimeConfig {
    fn to_core(&self) -> CoreTimeConfig {
        let defaults = CoreTimeConfig {
            enabled: true,
            timezone: "UTC".to_owned(),
            fixed_epoch_ms: None,
        };
        CoreTimeConfig {
            enabled: self.enabled.unwrap_or(defaults.enabled),
            timezone: self.timezone.clone().unwrap_or(defaults.timezone),
            fixed_epoch_ms: self.fixed_epoch_ms,
        }
    }
}

/// Self-wake tick policy for a [`JsContinualAgent`].
///
/// Mirrors [`blazen_core::TickConfig`]. Drives a periodic tick on a fixed
/// interval and/or a cron schedule.
#[napi(object, js_name = "TickConfig")]
#[derive(Default)]
pub struct JsTickConfig {
    /// Fixed wall-clock interval, in milliseconds.
    #[napi(js_name = "intervalMs")]
    pub interval_ms: Option<i64>,
    /// Cron expression evaluated in the tick timezone.
    pub cron: Option<String>,
    /// Evaluate the cron schedule in [`JsTimeConfig::timezone`] (otherwise
    /// UTC). Defaults to `false`.
    #[napi(js_name = "useTimeTimezone")]
    pub use_time_timezone: Option<bool>,
}

impl JsTickConfig {
    #[allow(clippy::cast_sign_loss)]
    fn to_core(&self) -> CoreTickConfig {
        CoreTickConfig {
            interval_ms: self.interval_ms.map(|ms| ms.max(0) as u64),
            cron: self.cron.clone(),
            use_time_timezone: self.use_time_timezone.unwrap_or(false),
        }
    }
}

/// Declarative configuration for a [`JsContinualAgent`].
///
/// Mirrors [`blazen_core::BotConfig`] as a plain JS object. Every field is
/// optional; omitted fields fall back to the core defaults via
/// [`JsBotConfig::to_core`] (system prompt none, `maxIterations = 10`,
/// `historyTokens = 8192`, no idle timeout / cost budget, no summarization,
/// time injection enabled in UTC, no tick, no subscriptions, agent events not
/// streamed).
#[napi(object, js_name = "BotConfig")]
#[derive(Default)]
pub struct JsBotConfig {
    /// Base system prompt prepended to every agentic turn.
    #[napi(js_name = "systemPrompt")]
    pub system_prompt: Option<String>,
    /// Cap on agentic tool-call rounds per turn. Defaults to 10.
    #[napi(js_name = "maxIterations")]
    pub max_iterations: Option<u32>,
    /// Conversation-memory window token budget. Defaults to 8192.
    #[napi(js_name = "historyTokens")]
    pub history_tokens: Option<i64>,
    /// Shut the loop down after this much idle wall-time (milliseconds).
    #[napi(js_name = "idleTimeoutMs")]
    pub idle_timeout_ms: Option<i64>,
    /// Abort once accumulated LLM cost exceeds this USD ceiling.
    #[napi(js_name = "costBudgetUsd")]
    pub cost_budget_usd: Option<f64>,
    /// Compact (summarize) the older history prefix before each turn.
    /// Defaults to `false`.
    pub summarize: Option<bool>,
    /// Time-injection policy.
    pub time: Option<JsTimeConfig>,
    /// Self-wake tick policy.
    pub tick: Option<JsTickConfig>,
    /// Event type identifiers this agent subscribes to. Each is dispatched as
    /// an agentic turn unless a custom reaction is registered for it in
    /// [`JsContinualAgentOptions::reactions`].
    pub subscriptions: Option<Vec<String>>,
    /// When `true`, surface intermediate agent step events on the response
    /// stream during each turn. Defaults to `false`.
    #[napi(js_name = "streamAgentEvents")]
    pub stream_agent_events: Option<bool>,
}

impl JsBotConfig {
    /// Convert into the core [`blazen_core::BotConfig`], applying core defaults
    /// for any omitted field.
    #[allow(clippy::cast_sign_loss)]
    fn to_core(&self) -> CoreBotConfig {
        let defaults = CoreBotConfig::default();
        CoreBotConfig {
            system_prompt: self.system_prompt.clone(),
            max_iterations: self.max_iterations.unwrap_or(defaults.max_iterations),
            history_tokens: self
                .history_tokens
                .map_or(defaults.history_tokens, |t| t.max(0) as u64),
            idle_timeout_ms: self.idle_timeout_ms.map(|ms| ms.max(0) as u64),
            cost_budget_usd: self.cost_budget_usd,
            summarize: self.summarize.unwrap_or(defaults.summarize),
            time: self
                .time
                .as_ref()
                .map_or(defaults.time, JsTimeConfig::to_core),
            tick: self
                .tick
                .as_ref()
                .map_or(defaults.tick, JsTickConfig::to_core),
            subscriptions: self.subscriptions.clone().unwrap_or(defaults.subscriptions),
            stream_agent_events: self
                .stream_agent_events
                .unwrap_or(defaults.stream_agent_events),
        }
    }
}

// ---------------------------------------------------------------------------
// ThreadsafeFunction aliases
// ---------------------------------------------------------------------------

/// Per-turn context provider callback: receives the serialized event JSON
/// string and returns the per-turn context string (or a Promise thereof).
///
/// `CalleeHandled = false` (no error-first convention); `Weak = true` so it
/// does not keep Node.js alive.
type ContextProviderTsfn = ThreadsafeFunction<String, Promise<String>, String, Status, false, true>;

/// Custom reaction callback: receives the serialized event JSON string and
/// returns nothing meaningful. Fire-and-forget — its return value is ignored
/// and any exception it raises does not abort the loop.
///
/// `CalleeHandled = false`; `Weak = true`.
type ReactionTsfn = ThreadsafeFunction<String, Unknown<'static>, String, Status, false, true>;

/// Stream callback for [`responses`](JsContinualAgent::responses): receives a
/// typed [`JsBotResponse`]. Mirrors the `Bot` binding's
/// `BotResponseCallbackTsfn`.
type BotResponseCallbackTsfn =
    ThreadsafeFunction<JsBotResponse, Unknown<'static>, JsBotResponse, Status, false, true>;

// ---------------------------------------------------------------------------
// ContextProvider bridge
// ---------------------------------------------------------------------------

/// A [`ContextProvider`](blazen_core::ContextProvider) backed by a JS callback.
///
/// The `provide` impl marshals the event to its JSON string via
/// [`AnyEvent::to_json`], calls the JS callback, awaits the resolved string,
/// and injects it into the per-turn system prompt. A failing callback (sync
/// throw or async rejection) degrades gracefully to an empty context string so
/// a single bad turn does not poison the loop.
struct JsContextProvider {
    callback: Arc<ContextProviderTsfn>,
}

impl CoreContextProvider for JsContextProvider {
    fn provide<'a>(
        &'a self,
        _ctx: &'a Context,
        event: &'a dyn AnyEvent,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = String> + Send + 'a>> {
        let callback = Arc::clone(&self.callback);
        let event_json = serde_json::to_string(&event.to_json()).unwrap_or_default();
        Box::pin(async move {
            let Ok(promise) = callback.call_async(event_json).await else {
                return String::new();
            };
            promise.await.unwrap_or_default()
        })
    }
}

// ---------------------------------------------------------------------------
// Custom reaction bridge
// ---------------------------------------------------------------------------

/// Build a [`Reaction::Custom`] [`StepFn`] from a JS reaction callback.
///
/// The step renders the incoming event to its JSON string and fires the JS
/// callback (non-blocking, fire-and-forget). It performs a side-effect only
/// and re-arms the loop by returning [`StepOutput::None`], matching the core
/// custom-reaction contract.
fn custom_reaction_stepfn(callback: Arc<ReactionTsfn>) -> StepFn {
    Arc::new(move |event, _ctx| {
        let callback = Arc::clone(&callback);
        Box::pin(async move {
            let event_json = serde_json::to_string(&event.to_json()).unwrap_or_default();
            let _ = callback.call(event_json, ThreadsafeFunctionCallMode::NonBlocking);
            Ok(StepOutput::None)
        })
    })
}

// ---------------------------------------------------------------------------
// Live options
// ---------------------------------------------------------------------------

/// Live, non-serializable options for a [`JsContinualAgent`].
///
/// JS-callback-valued fields (`toolHandler`, `contextProvider`, `reactions`)
/// cannot live on a `#[napi(object)]` record (those require bidirectional
/// conversion, which a `ThreadsafeFunction` lacks). They are therefore passed
/// as direct optional parameters to [`create`](JsContinualAgent::create) /
/// [`resume`](JsContinualAgent::resume) and assembled here.
struct ContinualAgentLiveOptions {
    tools: Option<Vec<JsToolDef>>,
    tool_handler: Option<ToolHandlerTsfn>,
    context_provider: Option<ContextProviderTsfn>,
    reactions: Option<HashMap<String, ReactionTsfn>>,
}

impl ContinualAgentLiveOptions {
    /// Assemble the live [`ContinualAgentParts`] from these options plus the
    /// already-resolved model and the core config (whose `time` policy drives
    /// the clock).
    fn into_parts(
        self,
        model: Arc<dyn blazen_llm::Model>,
        config: &CoreBotConfig,
    ) -> ContinualAgentParts {
        // Tools: bridge each JsToolDef through the shared JsToolWrapper using
        // the single JS tool handler, exactly as the agent loop and Bot do.
        let tools = match (self.tools, self.tool_handler) {
            (Some(defs), Some(handler)) if !defs.is_empty() => {
                JsToolWrapper::build_tools(defs, &Arc::new(handler))
            }
            _ => Vec::new(),
        };

        // Context provider: wrap the JS callback as a SharedContextProvider.
        let context_provider: Option<SharedContextProvider> = self.context_provider.map(|cb| {
            Arc::new(JsContextProvider {
                callback: Arc::new(cb),
            }) as SharedContextProvider
        });

        // Reactions: each JS handler becomes a Reaction::Custom StepFn.
        // Subscriptions absent here remain agentic (handled by the core).
        let reactions: HashMap<String, Reaction> = self
            .reactions
            .unwrap_or_default()
            .into_iter()
            .map(|(type_id, cb)| {
                (
                    type_id,
                    Reaction::Custom(custom_reaction_stepfn(Arc::new(cb))),
                )
            })
            .collect();

        ContinualAgentParts {
            model,
            clock: clock_from_time_config(&config.time),
            tools,
            context_provider,
            reactions,
        }
    }
}

// ---------------------------------------------------------------------------
// JsContinualAgent
// ---------------------------------------------------------------------------

/// A running, always-on, event-driven agent.
///
/// Created via [`create`](Self::create) or resumed via [`resume`](Self::resume).
/// Drive it with [`send`](Self::send) / [`emitEvent`](Self::emit_event),
/// consume replies via [`responses`](Self::responses), snapshot it with
/// [`snapshot`](Self::snapshot), and tear it down with
/// [`shutdown`](Self::shutdown).
///
/// ```javascript
/// import { Model, ContinualAgent } from "blazen";
///
/// const model = Model.openai({ apiKey: "sk-..." });
/// const agent = await ContinualAgent.create(
///   model,
///   {
///     systemPrompt: "You are a helpful assistant.",
///     subscriptions: ["blazen::InboundMessage", "blazen::TickEvent"],
///     tick: { intervalMs: 60000 },
///   },
///   undefined, // tools
///   undefined, // toolHandler
///   async (eventJson) => `Context for: ${eventJson}`, // contextProvider
///   { "blazen::TickEvent": (eventJson) => console.log("tick", eventJson) }, // reactions
/// );
///
/// agent.responses((response) => console.log(response.text));
/// agent.send("Hello!");
/// ```
#[napi(js_name = "ContinualAgent")]
pub struct JsContinualAgent {
    inner: Arc<ContinualAgent>,
}

#[napi]
#[allow(
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::too_many_arguments,
    // napi-exported methods must take owned parameters across the FFI
    // boundary; clippy's `&str` suggestion does not apply to `#[napi]` args.
    clippy::needless_pass_by_value
)]
impl JsContinualAgent {
    /// Build and start a continual agent, wiring its live workflow and event
    /// loop.
    ///
    /// `model` is the chat model driving each agentic turn; `config` is the
    /// declarative [`JsBotConfig`]. The remaining optional parameters carry the
    /// live pieces: `tools` (definitions) dispatched through the single
    /// `toolHandler` `(toolName, args) => result`; `contextProvider`
    /// `(eventJson) => string | Promise<string>` injected into the per-turn
    /// system prompt; and `reactions`, a
    /// `Record<string, (eventJson) => void>` of custom per-event-type handlers
    /// (subscribed types absent here default to a full agentic turn).
    #[napi(factory)]
    pub async fn create(
        model: &JsModel,
        config: JsBotConfig,
        tools: Option<Vec<JsToolDef>>,
        #[napi(
            ts_arg_type = "((toolName: string, args: any) => any | Promise<any>) | undefined | null"
        )]
        tool_handler: Option<ToolHandlerTsfn>,
        #[napi(
            ts_arg_type = "((eventJson: string) => string | Promise<string>) | undefined | null"
        )]
        context_provider: Option<ContextProviderTsfn>,
        #[napi(ts_arg_type = "Record<string, (eventJson: string) => void> | undefined | null")]
        reactions: Option<HashMap<String, ReactionTsfn>>,
    ) -> Result<JsContinualAgent> {
        let core_config = config.to_core();
        let model = arc_from_js_model(model)?;
        let parts = ContinualAgentLiveOptions {
            tools,
            tool_handler,
            context_provider,
            reactions,
        }
        .into_parts(model, &core_config);

        let agent = ContinualAgent::build(core_config, parts)
            .await
            .map_err(workflow_error_to_napi)?;
        Ok(JsContinualAgent {
            inner: Arc::new(agent),
        })
    }

    /// Resume a continual agent from a captured snapshot (the `Buffer` returned
    /// by [`snapshot`](Self::snapshot)), rebuilding the same steps and live
    /// configuration.
    ///
    /// `config` and the live parameters must match the original agent's shape
    /// so the rebuilt steps line up with the persisted state.
    #[napi(factory)]
    pub async fn resume(
        model: &JsModel,
        config: JsBotConfig,
        snapshot: Buffer,
        tools: Option<Vec<JsToolDef>>,
        #[napi(
            ts_arg_type = "((toolName: string, args: any) => any | Promise<any>) | undefined | null"
        )]
        tool_handler: Option<ToolHandlerTsfn>,
        #[napi(
            ts_arg_type = "((eventJson: string) => string | Promise<string>) | undefined | null"
        )]
        context_provider: Option<ContextProviderTsfn>,
        #[napi(ts_arg_type = "Record<string, (eventJson: string) => void> | undefined | null")]
        reactions: Option<HashMap<String, ReactionTsfn>>,
    ) -> Result<JsContinualAgent> {
        let core_config = config.to_core();
        let model = arc_from_js_model(model)?;
        let parts = ContinualAgentLiveOptions {
            tools,
            tool_handler,
            context_provider,
            reactions,
        }
        .into_parts(model, &core_config);

        let json = std::str::from_utf8(snapshot.as_ref()).map_err(|e| {
            napi::Error::new(
                Status::GenericFailure,
                format!("invalid snapshot bytes: {e}"),
            )
        })?;
        let snapshot = WorkflowSnapshot::from_json(json).map_err(workflow_error_to_napi)?;

        let agent = ContinualAgent::resume(core_config, parts, snapshot)
            .await
            .map_err(workflow_error_to_napi)?;
        Ok(JsContinualAgent {
            inner: Arc::new(agent),
        })
    }

    /// Send a plain text message into the agent (emits an `InboundMessage`),
    /// driving one agentic turn. Throws if the agent's loop has already exited.
    #[napi]
    pub fn send(&self, text: String) -> Result<()> {
        self.inner.send(text).map_err(workflow_error_to_napi)
    }

    /// Emit an arbitrary typed event into the agent's loop.
    ///
    /// `eventType` is the event type identifier (e.g. `"blazen::TickEvent"` or
    /// a custom type) and `payloadJson` is its JSON payload as a string. The
    /// event is dispatched to a custom reaction registered for `eventType`, or
    /// to a full agentic turn when the type is a bare subscription.
    #[napi(js_name = "emitEvent")]
    pub fn emit_event(&self, event_type: String, payload_json: String) -> Result<()> {
        let payload: serde_json::Value = serde_json::from_str(&payload_json).map_err(|e| {
            napi::Error::new(
                Status::GenericFailure,
                format!("invalid payloadJson for `{event_type}`: {e}"),
            )
        })?;
        let event = DynamicEvent::from_json(event_type, payload);
        self.inner.emit(event).map_err(workflow_error_to_napi)
    }

    /// Stream the agent's replies to `onResponse` until it shuts down.
    ///
    /// Returns immediately; the pump runs on the shared runtime, invoking the
    /// callback with a [`JsBotResponse`] per reply. Each call subscribes from
    /// the current point in time (replies emitted before the call are not
    /// replayed), so subscribe before sending the first message to avoid
    /// missing its reply.
    #[napi(
        js_name = "responses",
        ts_args_type = "onResponse: (response: BotResponse) => void"
    )]
    pub fn responses(&self, on_response: BotResponseCallbackTsfn) {
        let inner = Arc::clone(&self.inner);
        let on_response = Arc::new(on_response);
        runtime::spawn(async move {
            let mut stream = inner.responses();
            while let Some(response) = stream.next().await {
                let _ = on_response.call(
                    JsBotResponse::from(&response),
                    ThreadsafeFunctionCallMode::NonBlocking,
                );
            }
        });
    }

    /// Capture a serializable snapshot of the agent's current state (including
    /// its persisted conversation memory) as a `Buffer`, without stopping the
    /// loop. Feed it back to [`resume`](Self::resume) to restore the agent.
    #[napi]
    pub async fn snapshot(&self) -> Result<Buffer> {
        let snap = self
            .inner
            .snapshot()
            .await
            .map_err(workflow_error_to_napi)?;
        let json = snap.to_json().map_err(workflow_error_to_napi)?;
        Ok(Buffer::from(json.into_bytes()))
    }

    /// Shut the agent down by emitting a terminal stop event. After this,
    /// [`send`](Self::send) / [`emitEvent`](Self::emit_event) will throw.
    #[napi]
    pub fn shutdown(&self) -> Result<()> {
        self.inner.shutdown().map_err(workflow_error_to_napi)
    }
}
