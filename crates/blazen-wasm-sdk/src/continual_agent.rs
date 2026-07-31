//! Always-on, event-driven [`ContinualAgent`] for the WASM SDK.
//!
//! Wraps upstream [`blazen_core::continual_agent::ContinualAgent`] so JS/TS
//! callers get the same persistent, subscription-driven agent the Rust + UniFFI
//! APIs expose (`crates/blazen-uniffi/src/continual_agent.rs`): build it via the
//! async [`ContinualAgent.create`](ContinualAgent::create) factory, drive it
//! with [`send`](ContinualAgent::send) / [`emitEvent`](ContinualAgent::emit_event),
//! consume replies via [`nextResponse`](ContinualAgent::next_response), snapshot
//! it with [`snapshot`](ContinualAgent::snapshot), resume it via
//! [`ContinualAgent.resume`](ContinualAgent::resume), and tear it down with
//! [`shutdown`](ContinualAgent::shutdown).
//!
//! ## Why the agent runs under WASM
//!
//! [`ContinualAgent::build`] internally calls `workflow.run(..)`, which spawns
//! the always-on event loop through `blazen_core::runtime::spawn`. On
//! `wasm32-unknown-unknown` that maps to [`wasm_bindgen_futures::spawn_local`]
//! (see `crates/blazen-core/src/runtime.rs`), so no Tokio runtime is required and
//! the loop drives itself off the JS microtask queue. `send` / `emitEvent` /
//! `shutdown` are non-async control-channel emits and `responses()` is an owned
//! broadcast subscription, so the whole surface is WASM-safe.
//!
//! ## `!Send` JS callbacks under a `Send + Sync` core
//!
//! The core [`ContextProvider`] and [`Reaction::Custom`] [`StepFn`] both require
//! `Send + Sync + 'static`, but the JS functions backing them
//! ([`js_sys::Function`]) are `!Send`. We reuse the exact single-threaded-wasm
//! shim the rest of this crate relies on: a [`JsCallback`] newtype with
//! `unsafe impl Send + Sync` (vacuously safe — wasm32 has no other thread to
//! observe the wrapped function) and the [`crate::agent::SendFuture`] wrapper
//! that makes the resulting `!Send` futures satisfy the `Send` bound the
//! workflow event loop expects.
//!
//! ## Streaming replies — the pull model
//!
//! wasm-bindgen has no stable `Symbol.asyncIterator` bridge, so — exactly like
//! [`Bot::next_response`](crate::bot::Bot) and
//! [`WorkflowHandler.nextEvent`](crate::handler::WasmWorkflowHandler::next_event)
//! — replies are surfaced via a pull method
//! [`nextResponse`](ContinualAgent::next_response) returning
//! `Promise<string | undefined>` (`undefined` once the agent shuts down). JS
//! callers wrap it in a two-line async generator to get the consumer-facing
//! `responses()` name:
//!
//! ```js
//! async function* responses(agent) {
//!   for (;;) {
//!     const text = await agent.nextResponse();
//!     if (text === undefined) return;
//!     yield text;
//!   }
//! }
//! ```

use std::collections::HashMap;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use blazen_core::continual_agent::{
    BotConfig as CoreBotConfig, ContextProvider, ContinualAgent as CoreContinualAgent,
    ContinualAgentParts, Reaction, TickConfig, TimeConfig, clock_from_time_config,
};
use blazen_core::{Context, WorkflowSnapshot};
use blazen_events::{AnyEvent, DynamicEvent};
use blazen_core::bot::BotResponse;
use blazen_core::step::{StepFn, StepOutput};

use crate::agent::{SendFuture, parse_js_tools};
use crate::handler::yield_to_js;
use crate::model::WasmModel;

/// Owned, type-erased reply stream sourced from
/// [`blazen_core::continual_agent::ContinualAgent::responses`]. Boxed + pinned
/// so it can live inside the [`ContinualAgent`] across `await` points.
type ResponseStream = Pin<Box<dyn Stream<Item = BotResponse> + 'static>>;

/// Newtype wrapping a [`js_sys::Function`] so it can satisfy the `Send + Sync`
/// bounds the core [`ContextProvider`] / [`StepFn`] traits require.
///
/// Wasm32 is single-threaded, so the `Send + Sync` impls are vacuously safe —
/// there is no other thread that could observe the wrapped JS function. This is
/// the same shim used in [`crate::handler`] and [`crate::agent::JsTool`].
struct JsCallback(js_sys::Function);

// SAFETY: wasm32 is single-threaded; no other thread exists to observe the
// wrapped JS function, so Send/Sync are vacuously satisfied.
unsafe impl Send for JsCallback {}
// SAFETY: see above.
unsafe impl Sync for JsCallback {}

// ---------------------------------------------------------------------------
// BotConfig parsing
// ---------------------------------------------------------------------------

/// Parse a core [`BotConfig`](CoreBotConfig) from a plain JS object.
///
/// Accepted object shape (all fields optional; omitted fields keep the core
/// default):
///
/// - `systemPrompt` (string) — base prompt prepended to every agentic turn.
/// - `maxIterations` (number) — cap on tool-call rounds per turn (default 10).
/// - `historyTokens` (number) — conversation-memory token budget (default 8192).
/// - `idleTimeoutMs` (number) — shut down after this many ms idle.
/// - `costBudgetUsd` (number) — abort once accumulated LLM cost exceeds this.
/// - `summarize` (boolean) — LLM-summarise history before each turn.
/// - `streamAgentEvents` (boolean) — surface intermediate agent-step events.
/// - `subscriptions` (string[]) — event type ids this agent subscribes to.
/// - `time` (object) — time-injection policy:
///   - `enabled` (boolean, default true)
///   - `timezone` (string, default `"UTC"`)
///   - `fixedEpochMs` (number) — freeze the clock at this epoch-ms (tests).
/// - `tick` (object) — self-wake tick policy:
///   - `intervalMs` (number) — fixed wall-clock interval.
///   - `cron` (string) — cron expression.
///   - `useTimeTimezone` (boolean, default false).
fn parse_bot_config(config_js: &JsValue) -> CoreBotConfig {
    let mut config = CoreBotConfig::default();
    if !config_js.is_object() {
        return config;
    }

    if let Some(prompt) = reflect_string(config_js, "systemPrompt") {
        config.system_prompt = Some(prompt);
    }
    if let Some(n) = reflect_f64(config_js, "maxIterations") {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            config.max_iterations = n as u32;
        }
    }
    if let Some(n) = reflect_f64(config_js, "historyTokens") {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            config.history_tokens = n as u64;
        }
    }
    if let Some(ms) = reflect_f64(config_js, "idleTimeoutMs") {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            config.idle_timeout_ms = Some(ms as u64);
        }
    }
    if let Some(ceiling) = reflect_f64(config_js, "costBudgetUsd") {
        config.cost_budget_usd = Some(ceiling);
    }
    if let Some(enabled) = reflect_bool(config_js, "summarize") {
        config.summarize = enabled;
    }
    if let Some(enabled) = reflect_bool(config_js, "streamAgentEvents") {
        config.stream_agent_events = enabled;
    }
    if let Some(subs) = reflect_string_array(config_js, "subscriptions") {
        config.subscriptions = subs;
    }

    config.time = parse_time_config(&reflect_value(config_js, "time"), config.time);
    config.tick = parse_tick_config(&reflect_value(config_js, "tick"), config.tick);

    config
}

/// Parse the nested `time` object, falling back to `base` for omitted fields.
fn parse_time_config(time_js: &JsValue, base: TimeConfig) -> TimeConfig {
    let mut time = base;
    if !time_js.is_object() {
        return time;
    }
    if let Some(enabled) = reflect_bool(time_js, "enabled") {
        time.enabled = enabled;
    }
    if let Some(tz) = reflect_string(time_js, "timezone") {
        time.timezone = tz;
    }
    if let Some(ms) = reflect_f64(time_js, "fixedEpochMs") {
        #[allow(clippy::cast_possible_truncation)]
        {
            time.fixed_epoch_ms = Some(ms as i64);
        }
    }
    time
}

/// Parse the nested `tick` object, falling back to `base` for omitted fields.
fn parse_tick_config(tick_js: &JsValue, base: TickConfig) -> TickConfig {
    let mut tick = base;
    if !tick_js.is_object() {
        return tick;
    }
    if let Some(ms) = reflect_f64(tick_js, "intervalMs") {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            tick.interval_ms = Some(ms as u64);
        }
    }
    if let Some(expr) = reflect_string(tick_js, "cron") {
        tick.cron = Some(expr);
    }
    if let Some(enabled) = reflect_bool(tick_js, "useTimeTimezone") {
        tick.use_time_timezone = enabled;
    }
    tick
}

// ---------------------------------------------------------------------------
// ContextProvider bridge
// ---------------------------------------------------------------------------

/// A [`ContextProvider`] backed by a JS function `(eventJson: string) => string |
/// Promise<string>`.
///
/// The per-turn `event` is rendered to its JSON envelope (`{ event_type, data }`)
/// and passed to the JS function as a single JSON string argument. The function's
/// (possibly async) string return value becomes the injected context.
struct JsContextProvider {
    func: JsCallback,
}

impl ContextProvider for JsContextProvider {
    fn provide<'a>(
        &'a self,
        _ctx: &'a Context,
        event: &'a dyn AnyEvent,
    ) -> Pin<Box<dyn std::future::Future<Output = String> + Send + 'a>> {
        let envelope = serde_json::json!({
            "event_type": event.event_type_id(),
            "data": event.to_json(),
        });
        let arg = JsValue::from_str(&serde_json::to_string(&envelope).unwrap_or_default());
        // SAFETY: WASM is single-threaded, so the `!Send` JS-call future is
        // safe to expose as `Send` — there is no other thread to observe it.
        Box::pin(SendFuture(async move {
            call_js_string(&self.func.0, arg).await
        }))
    }
}

// ---------------------------------------------------------------------------
// Custom reaction bridge
// ---------------------------------------------------------------------------

/// Build a [`Reaction::Custom`] [`StepFn`] backed by a JS function
/// `(eventJson: string) => string | Promise<string>`.
///
/// The triggering event is rendered to its JSON envelope and passed to the JS
/// function; the resolved string is published to the response stream as a
/// [`BotResponse`] so it surfaces on [`nextResponse`](ContinualAgent::next_response),
/// matching how the built-in agentic reaction surfaces its reply.
fn custom_reaction_from_js(func: js_sys::Function) -> Reaction {
    let callback = JsCallback(func);
    let stepfn: StepFn = Arc::new(move |event: Box<dyn AnyEvent>, ctx: Context| {
        let envelope = serde_json::json!({
            "event_type": event.event_type_id(),
            "data": event.to_json(),
        });
        let arg = JsValue::from_str(&serde_json::to_string(&envelope).unwrap_or_default());
        // Clone the callback's inner function so the returned future owns it and
        // stays reusable across concurrent invocations.
        let func = callback.0.clone();
        // SAFETY: WASM is single-threaded; the `!Send` future is vacuously
        // `Send`. The workflow event loop requires the StepFn future to be Send.
        Box::pin(SendFuture(async move {
            let text = call_js_string(&func, arg).await;
            ctx.write_event_to_stream(BotResponse { text }).await;
            Ok(StepOutput::None)
        }))
    });
    Reaction::Custom(stepfn)
}

/// Parse the optional `reactions` object (`{ [eventType]: (eventJson) => string
/// | Promise<string> }`) into a [`Reaction::Custom`] map.
///
/// # Errors
///
/// Returns a `JsValue` error string if any value is not a function.
fn parse_js_reactions(reactions: &JsValue) -> Result<HashMap<String, Reaction>, JsValue> {
    let mut map = HashMap::new();
    if !reactions.is_object() {
        return Ok(map);
    }
    let entries = js_sys::Object::entries(&js_sys::Object::from(reactions.clone()));
    for entry in entries.iter() {
        let pair = js_sys::Array::from(&entry);
        let key = pair
            .get(0)
            .as_string()
            .ok_or_else(|| JsValue::from_str("reaction key must be a string event type"))?;
        let func: js_sys::Function = pair.get(1).dyn_into().map_err(|_| {
            JsValue::from_str(&format!("reaction `{key}` value is not a function"))
        })?;
        map.insert(key, custom_reaction_from_js(func));
    }
    Ok(map)
}

/// Call a JS function with a single string argument and resolve its result to a
/// `String`. Awaits the result if it is a `Promise`; non-string and rejected
/// results collapse to an empty string so a misbehaving callback never aborts
/// the turn.
async fn call_js_string(func: &js_sys::Function, arg: JsValue) -> String {
    let result = match func.call1(&JsValue::NULL, &arg) {
        Ok(v) => v,
        Err(_) => return String::new(),
    };
    let resolved = if result.has_type::<js_sys::Promise>() {
        let promise: js_sys::Promise = result.unchecked_into();
        match wasm_bindgen_futures::JsFuture::from(promise).await {
            Ok(v) => v,
            Err(_) => return String::new(),
        }
    } else {
        result
    };
    resolved.as_string().unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Parts assembly
// ---------------------------------------------------------------------------

/// Assemble [`ContinualAgentParts`] from a model, tools, and the `options` bag.
///
/// `options` may carry:
/// - `contextProvider` (function `(eventJson: string) => string | Promise<string>`)
///   — injected into the system prompt each turn.
/// - `reactions` (object `{ [eventType]: (eventJson) => string | Promise<string> }`)
///   — per-event-type custom reactions (replace the default agentic turn).
///
/// # Errors
///
/// Returns a `JsValue` error string if a tool definition is malformed or a
/// reaction value is not a function.
fn build_parts(
    model: &WasmModel,
    config: &CoreBotConfig,
    tools: &JsValue,
    options: &JsValue,
) -> Result<ContinualAgentParts, JsValue> {
    let tool_impls = if !tools.is_undefined() && !tools.is_null() {
        parse_js_tools(tools)?
    } else {
        Vec::new()
    };

    let mut context_provider = None;
    let mut reactions = HashMap::new();
    if options.is_object() {
        if let Ok(cp) = js_sys::Reflect::get(options, &JsValue::from_str("contextProvider")) {
            if let Ok(func) = cp.dyn_into::<js_sys::Function>() {
                context_provider =
                    Some(Arc::new(JsContextProvider { func: JsCallback(func) })
                        as Arc<dyn ContextProvider>);
            }
        }
        let reactions_js = reflect_value(options, "reactions");
        reactions = parse_js_reactions(&reactions_js)?;
    }

    Ok(ContinualAgentParts {
        model: model.inner_arc(),
        clock: clock_from_time_config(&config.time),
        tools: tool_impls,
        context_provider,
        reactions,
    })
}

// ---------------------------------------------------------------------------
// ContinualAgent
// ---------------------------------------------------------------------------

/// A running, always-on, event-driven agent.
///
/// Created via the async [`ContinualAgent.create`](Self::create) factory or
/// resumed via [`ContinualAgent.resume`](Self::resume). Drive it with
/// [`send`](Self::send) / [`emitEvent`](Self::emit_event), consume replies via
/// [`nextResponse`](Self::next_response), snapshot it with
/// [`snapshot`](Self::snapshot), and tear it down with
/// [`shutdown`](Self::shutdown).
///
/// `Rc<RefCell<…>>` (not `Arc<Mutex<…>>`) because wasm32 is single-threaded —
/// the core agent isn't `Send` once it crosses the wasm-bindgen boundary.
#[wasm_bindgen(js_name = "ContinualAgent")]
pub struct ContinualAgent {
    inner: Rc<CoreContinualAgent>,
    /// Lazily-built reply subscription. Subscribed on first
    /// [`next_response`](Self::next_response) so the same receiver is reused
    /// across calls (re-subscribing would drop interleaved replies).
    stream: Rc<std::cell::RefCell<Option<ResponseStream>>>,
}

#[wasm_bindgen(js_class = "ContinualAgent")]
impl ContinualAgent {
    /// Build and start an always-on continual agent.
    ///
    /// `model` is any [`Model`](crate::model::WasmModel) (a hosted provider or a
    /// `Model.fromJsHandler` local model). `config` is a plain JS object — see
    /// [`parse_bot_config`] for the accepted `BotConfig` shape (subscriptions,
    /// system prompt, time/tick policy, budgets, …). `tools` is an optional
    /// array of tool-definition objects in the same shape
    /// [`runAgent`](crate::agent::run_agent) accepts. `options` is an optional
    /// object carrying the live `contextProvider` / `reactions` callbacks — see
    /// [`build_parts`].
    ///
    /// Resolves with the running [`ContinualAgent`]. Subscribe (call
    /// [`nextResponse`](Self::next_response) once or hold its Promise) before the
    /// first [`send`](Self::send) / [`emitEvent`](Self::emit_event) to avoid
    /// missing that turn's reply.
    ///
    /// # Errors
    ///
    /// Rejects with a stringified error if a tool/reaction definition is
    /// malformed or the underlying workflow fails to build / start (including an
    /// invalid tick cron expression).
    #[wasm_bindgen(js_name = "create")]
    pub async fn create(
        model: &WasmModel,
        config_js: JsValue,
        tools: JsValue,
        options: JsValue,
    ) -> Result<ContinualAgent, JsValue> {
        let config = parse_bot_config(&config_js);
        let parts = build_parts(model, &config, &tools, &options)?;

        let core = CoreContinualAgent::build(config, parts)
            .await
            .map_err(|e| JsValue::from_str(&format!("agent build failed: {e}")))?;

        Ok(Self {
            inner: Rc::new(core),
            stream: Rc::new(std::cell::RefCell::new(None)),
        })
    }

    /// Resume a continual agent from a previously-captured snapshot.
    ///
    /// `snapshot` is the plain JS object returned by
    /// [`snapshot`](Self::snapshot) (a serialised
    /// [`WorkflowSnapshot`](blazen_core::WorkflowSnapshot)). `config`, `tools`,
    /// and `options` rebuild the same live steps the original agent ran with —
    /// they must match the original configuration for the conversation memory to
    /// resume coherently.
    ///
    /// # Errors
    ///
    /// Rejects if the snapshot can't be deserialised, a tool/reaction definition
    /// is malformed, or the steps can't be rebuilt.
    #[wasm_bindgen(js_name = "resume")]
    pub async fn resume(
        model: &WasmModel,
        config_js: JsValue,
        snapshot: JsValue,
        tools: JsValue,
        options: JsValue,
    ) -> Result<ContinualAgent, JsValue> {
        let config = parse_bot_config(&config_js);
        let parts = build_parts(model, &config, &tools, &options)?;

        let snapshot: WorkflowSnapshot = serde_wasm_bindgen::from_value(snapshot)
            .map_err(|e| JsValue::from_str(&format!("snapshot deserialize failed: {e}")))?;

        let core = CoreContinualAgent::resume(config, parts, snapshot)
            .await
            .map_err(|e| JsValue::from_str(&format!("agent resume failed: {e}")))?;

        Ok(Self {
            inner: Rc::new(core),
            stream: Rc::new(std::cell::RefCell::new(None)),
        })
    }

    /// Send a plain text message into the agent (emits an inbound message),
    /// driving one agentic turn.
    ///
    /// Synchronous and non-blocking: the turn runs on the agent's event loop and
    /// its reply arrives on [`nextResponse`](Self::next_response).
    ///
    /// # Errors
    ///
    /// Rejects if the agent's event loop has already exited (e.g. after
    /// [`shutdown`](Self::shutdown), an idle timeout, or a cost-budget breach).
    #[wasm_bindgen(js_name = "send")]
    pub fn send(&self, text: String) -> Result<(), JsValue> {
        self.inner
            .send(text)
            .map_err(|e| JsValue::from_str(&format!("send failed: {e}")))
    }

    /// Emit an arbitrary subscribed event into the agent's loop.
    ///
    /// `eventType` is the event type id (must appear in the config's
    /// `subscriptions` to be routed). `payloadJson` is a JSON string carrying the
    /// event payload; it is wrapped in a
    /// [`DynamicEvent`](blazen_events::DynamicEvent) tagged with `eventType` and
    /// dispatched as an agentic turn (or the custom reaction registered for that
    /// type).
    ///
    /// # Errors
    ///
    /// Rejects if `payloadJson` is not valid JSON, or the agent's event loop has
    /// already exited.
    #[wasm_bindgen(js_name = "emitEvent")]
    pub fn emit_event(&self, event_type: String, payload_json: String) -> Result<(), JsValue> {
        let data: serde_json::Value = serde_json::from_str(&payload_json)
            .map_err(|e| JsValue::from_str(&format!("invalid payloadJson: {e}")))?;
        self.inner
            .emit(DynamicEvent::from_json(event_type, data))
            .map_err(|e| JsValue::from_str(&format!("emitEvent failed: {e}")))
    }

    /// Pull the next reply from the agent, resolving with its text.
    ///
    /// Resolves with `undefined` once the agent shuts down (the reply stream
    /// closes). JS callers wrap repeated calls in an async generator to get an
    /// `AsyncIterable` `responses()` — see the module docs and
    /// [`Bot::next_response`](crate::bot::Bot).
    ///
    /// # Errors
    ///
    /// Currently infallible on the happy path; returns a `Result` for parity
    /// with the other pull-style methods.
    #[wasm_bindgen(js_name = "nextResponse")]
    pub async fn next_response(&self) -> Result<JsValue, JsValue> {
        // Give the spawn_local'd event loop a chance to make progress before we
        // park on the broadcast stream (workerd — see `yield_to_js`).
        yield_to_js().await;

        // Subscribe on first use. Each subscription starts "from now", so the
        // first call should happen before the first `send` to catch its reply.
        if self.stream.borrow().is_none() {
            let stream: ResponseStream = Box::pin(self.inner.responses());
            *self.stream.borrow_mut() = Some(stream);
        }

        // Take the stream out of its slot to avoid holding a `RefCell` borrow
        // across `next().await` (clippy `await_holding_refcell_ref`). Single-
        // threaded wasm guarantees no concurrent observer of the empty slot.
        let mut stream = self
            .stream
            .borrow_mut()
            .take()
            .ok_or_else(|| JsValue::from_str("response stream slot was unexpectedly empty"))?;

        let next = stream.next().await;

        *self.stream.borrow_mut() = Some(stream);

        match next {
            Some(response) => Ok(JsValue::from_str(&response.text)),
            None => Ok(JsValue::UNDEFINED),
        }
    }

    /// Capture a snapshot of the agent's current state **without** stopping the
    /// loop, serialised to a plain JS object.
    ///
    /// JS callers can persist the returned object and feed it back to
    /// [`ContinualAgent.resume`](Self::resume) to restore the agent with its
    /// conversation memory intact.
    ///
    /// # Errors
    ///
    /// Rejects if the event loop has exited or marshalling fails.
    #[wasm_bindgen(js_name = "snapshot")]
    pub async fn snapshot(&self) -> Result<JsValue, JsValue> {
        // Yield first so the spawn_local'd event loop can service the snapshot
        // control message. See `yield_to_js` for the workerd-specific reasoning.
        yield_to_js().await;

        let snapshot = self
            .inner
            .snapshot()
            .await
            .map_err(|e| JsValue::from_str(&format!("snapshot failed: {e}")))?;

        // Maps marshal as plain objects (not `Map` instances) so the result
        // round-trips cleanly through `JSON.stringify` and back into `resume`.
        let serializer =
            serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
        snapshot
            .serialize(&serializer)
            .map_err(|e| JsValue::from_str(&format!("marshal failed: {e}")))
    }

    /// Shut the agent down: terminate the live event loop.
    ///
    /// After this, [`send`](Self::send) / [`emitEvent`](Self::emit_event) fail
    /// and [`nextResponse`](Self::next_response) resolves with `undefined` once
    /// the stream drains.
    ///
    /// # Errors
    ///
    /// Rejects if the event loop has already exited.
    #[wasm_bindgen(js_name = "shutdown")]
    pub fn shutdown(&self) -> Result<(), JsValue> {
        self.inner
            .shutdown()
            .map_err(|e| JsValue::from_str(&format!("shutdown failed: {e}")))
    }
}

// ---------------------------------------------------------------------------
// JS object reflection helpers
// ---------------------------------------------------------------------------

/// Read an optional string field off a JS object.
fn reflect_string(obj: &JsValue, key: &str) -> Option<String> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_string())
}

/// Read an optional number field off a JS object.
fn reflect_f64(obj: &JsValue, key: &str) -> Option<f64> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.as_f64())
}

/// Read an optional boolean field off a JS object. Returns `None` when the key
/// is absent or `undefined` so the caller's default is preserved.
fn reflect_bool(obj: &JsValue, key: &str) -> Option<bool> {
    match js_sys::Reflect::get(obj, &JsValue::from_str(key)) {
        Ok(v) if v.is_undefined() || v.is_null() => None,
        Ok(v) => Some(v.is_truthy()),
        Err(_) => None,
    }
}

/// Read a raw field value off a JS object, collapsing a missing key to
/// `JsValue::UNDEFINED`.
fn reflect_value(obj: &JsValue, key: &str) -> JsValue {
    js_sys::Reflect::get(obj, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
}

/// Read an optional array-of-strings field off a JS object.
fn reflect_string_array(obj: &JsValue, key: &str) -> Option<Vec<String>> {
    let value = js_sys::Reflect::get(obj, &JsValue::from_str(key)).ok()?;
    if !js_sys::Array::is_array(&value) {
        return None;
    }
    let arr = js_sys::Array::from(&value);
    Some(arr.iter().filter_map(|v| v.as_string()).collect())
}
